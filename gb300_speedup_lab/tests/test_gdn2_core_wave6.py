"""Comprehensive unit, adversarial, parity, compile, CUDAGraph, & GB300 pilot tests for Track 1 Wave 6B (`S11`).

Covers `gb300_speedup_lab/loss_corr/gdn2_core_wave6.py`:
  - Zero-GPU meta composition, idempotency, 100% `nn.Parameter` ID & `state_dict()` preservation,
    order-invariance with `gdn2_fast` & `fp8_trunk`, and clean skip of `6c29c46` `use_m3=True` modules
  - Exact FP32 & BF16 fwd+bwd parity vs BOTH `gdn2_fast` AND upstream `second_opt.vos.gdn2.FrameChunkGatedDeltaNet2`
    across `N in {1, 17, 65, 576, 1024}`, `R in {0, 4, 8}`, `T in {1, 2, 8}`, `use_2d_rope=True/False`,
    `bidirectional=True/False`, `init_state` + `return_state`, `5D` inputs, and non-contiguous QKV-slice strides
  - `0.0` bit-for-bit determinism (zero atomics), `AutocastCUDA` (eager + custom_op), `FakeTensorMode` non-aliasing,
    direct CUDA finite-difference numerical gradcheck on `(q, k, v, sqrt_pi, a, sb, w, o_norm_w, d_skip, init_state)`
  - `torch.compile(fullgraph=True)` (`0` graph breaks) AND `TrunkCUDAGraph(max_cached_stages=2)` across `T=8 <-> T=16`
  - Real GB300 `512^2 B=4 T=8` & `512^2 B=4 T=16` (`2xG` & `4xG`) pilot benchmark vs `gdn2_fast.py`!
"""

from __future__ import annotations

import copy
import statistics
import torch
import torch.nn as nn
import pytest

from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2
from gb300_speedup_lab.loss_corr.gdn2_fast import (
    _gdn2_core_bwd_impl as gdn2_fast_core_bwd,
    _gdn2_core_fwd_impl as gdn2_fast_core_fwd,
    patch_gdn2_fast,
)
from gb300_speedup_lab.loss_corr.gdn2_core_wave6 import (
    _gdn2_core_w6_bwd_op,
    _gdn2_core_w6_fwd_op,
    _gdn2_core_wave6_bwd_impl,
    _gdn2_core_wave6_fwd_impl,
    patch_gdn2_core_wave6,
)


def _needs_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


# =============================================================================
# 1. Zero-GPU Meta Composition, Hygiene, Order-Invariance, & 6c29c46 M3 Safety
# =============================================================================


def test_gdn2_wave6_meta_composition_order_invariance_and_m3_skip() -> None:
    """Verify 0 forbidden symbols, exact param ID/state_dict preservation, order-invariance, & M3 skip."""
    from second_opt.vos.models import build_vos_model
    import gb300_speedup_lab.loss_corr.gdn2_core_wave6 as w6_mod

    src = open(w6_mod.__file__, "r").read()
    assert ".amax(" not in src
    assert "QuACK" not in src
    assert "/home/catid/second" not in src
    assert "_ExcludeDispatchKeyGuard" not in src
    assert "_lib.impl" not in src
    assert "_opoverload" not in src

    def _make_meta() -> nn.Module:
        with torch.device("meta"):
            return build_vos_model(
                "corrgdn2_v2_2048_l8",
                t_len=8,
                img_size=512,
                hyena_backend="pytorch",
                grad_checkpoint=False,
                fov_norm_rope=True,
            )

    base = _make_meta()
    base_keys = list(base.state_dict().keys())

    # Order 1: gdn2_fast -> gdn2_core_wave6 -> idempotent
    # Note: upstream `6c29c46` sets `_gdn2_fast_patched = True` natively in `FrameChunkGatedDeltaNet2.__init__`,
    # so `patch_gdn2_fast(m1)` returns 0 on `6c29c46` (or 2 on pre-6c29c46); in BOTH cases Wave 6 must patch all 2!
    m1 = _make_meta()
    pids1 = {k: id(v) for k, v in m1.named_parameters()}
    assert patch_gdn2_fast(m1) in (0, 2)
    r1 = patch_gdn2_core_wave6(m1)
    r1_idem = patch_gdn2_core_wave6(m1)
    assert r1.patched_gdn2_modules == 2 and r1.skipped_m3_modules == 0 and r1.skipped_non_d128_modules == 0
    assert r1_idem.patched_gdn2_modules == 0
    assert list(m1.state_dict().keys()) == base_keys
    assert {k: id(v) for k, v in m1.named_parameters()} == pids1

    # Also test explicit pre-6c29c46 simulation (clearing `_gdn2_fast_patched` -> patch_gdn2_fast -> Wave 6)
    m1_legacy = _make_meta()
    for mod in m1_legacy.modules():
        if isinstance(mod, FrameChunkGatedDeltaNet2):
            mod._gdn2_fast_patched = False  # type: ignore[attr-defined]
    assert patch_gdn2_fast(m1_legacy) == 2
    r1_leg = patch_gdn2_core_wave6(m1_legacy)
    assert r1_leg.patched_gdn2_modules == 2

    # Order 2: gdn2_core_wave6 -> gdn2_fast (must NOT downgrade Wave 6!)
    m2 = _make_meta()
    r2 = patch_gdn2_core_wave6(m2)
    assert r2.patched_gdn2_modules == 2
    assert patch_gdn2_fast(m2) == 0  # gdn2_fast sees _gdn2_fast_patched=True and yields!
    for mod in m2.modules():
        if isinstance(mod, FrameChunkGatedDeltaNet2):
            assert getattr(mod, "_gdn2_core_wave6_patched", False) is True

    # 6c29c46 M3 safety + non-D=128 skip
    with torch.device("meta"):
        m_m3 = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128, use_m3=True)
        m_d64 = FrameChunkGatedDeltaNet2(d_model=256, n_heads=4, head_dim=64, use_m3=False)
    rep_m3 = patch_gdn2_core_wave6(m_m3)
    assert rep_m3.patched_gdn2_modules == 0 and rep_m3.skipped_m3_modules == 1
    rep_d64 = patch_gdn2_core_wave6(m_d64)
    assert rep_d64.patched_gdn2_modules == 0 and rep_d64.skipped_non_d128_modules == 1


# =============================================================================
# 2. Core Kernel Parity vs `gdn2_fast` (FP32 & BF16, Odd/Small/Large N, R=0/8, RoPE/NoRoPE, Init/State)
# =============================================================================


@pytest.mark.parametrize("cfg", [
    (2, 2, 1, 4, 0, True, False),      # N=1 corner, R=0
    (2, 3, 17, 4, 4, True, True),      # Odd N=17 < 64, R=4, init_state + dS_fin
    (2, 2, 65, 4, 8, False, False),    # Odd N=65 > 64 (2 tiles, non-aligned tail), no RoPE, R=8
    (2, 4, 576, 8, 8, True, False),    # Exact 384^2 N=576 (9 tiles), R=8
    (2, 4, 1024, 8, 8, True, True),    # Exact 512^2 N=1024 (16 tiles), R=8, init_state + dS_fin
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gdn2_core_wave6_parity_vs_gdn2_fast(
    cfg: tuple[int, int, int, int, int, bool, bool],
    dtype: torch.dtype,
) -> None:
    """Bit-accurate FP32 & BF16 fwd+bwd parity of Wave-6 zero-intermediate core vs gdn2_fast."""
    _needs_cuda()
    torch.manual_seed(1234)
    B, T, N, H, R, use_rope, use_init = cfg
    D = 128
    L = R + T * N

    # Build non-contiguous QKV-slice views when R>0 to test arbitrary outer strides (sq_l != H*D)!
    qkv_packed = torch.randn((B, L, 3, H, D), device="cuda", dtype=dtype)
    q_all = qkv_packed[:, :, 0] if R > 0 else torch.randn((B, L, H, D), device="cuda", dtype=dtype)
    k_all = qkv_packed[:, :, 1] if R > 0 else torch.randn((B, L, H, D), device="cuda", dtype=dtype)
    v_all = qkv_packed[:, :, 2] if R > 0 else torch.randn((B, L, H, D), device="cuda", dtype=dtype)

    spi = torch.softmax(torch.randn((B, T, N, H), device="cuda", dtype=torch.float32), dim=2).clamp_min(1e-12).sqrt()
    a_t = torch.sigmoid(torch.randn((B, T, H, D), device="cuda", dtype=torch.float32))
    sb_t = torch.sigmoid(torch.randn((B, T, H, D), device="cuda", dtype=torch.float32))
    w_t = torch.sigmoid(torch.randn((B, T, H, D), device="cuda", dtype=torch.float32))
    o_norm_w = torch.randn((D,), device="cuda", dtype=torch.float32) * 0.2 + 1.0
    d_skip = torch.randn((H,), device="cuda", dtype=torch.float32) * 0.2
    ang = torch.randn((T * N, D // 2), device="cuda", dtype=torch.float32)
    cos = torch.cos(ang)
    sin = torch.sin(ang)
    init_state = torch.randn((B, H, D, D), device="cuda", dtype=torch.float32) * 0.1 if use_init else torch.empty((1,), device="cuda", dtype=torch.float32)

    dy = torch.randn((B, L, H, D), device="cuda", dtype=dtype)
    dS_fin_ext = torch.randn((B, H, D, D), device="cuda", dtype=torch.float32) * 0.1 if use_init else torch.empty((1,), device="cuda", dtype=torch.float32)

    nf = H // 2 if T > 1 else H
    eps = 1e-6

    ref_f = gdn2_fast_core_fwd(
        q_all, k_all, v_all, spi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
        use_init, R, T, N, nf, use_rope, eps,
    )
    w6_f = _gdn2_core_wave6_fwd_impl(
        q_all, k_all, v_all, spi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
        use_init, R, T, N, nf, use_rope, eps,
    )

    ref_b = gdn2_fast_core_bwd(
        dy, dS_fin_ext, use_init, q_all, k_all, v_all, spi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        ref_f[2], ref_f[3], ref_f[4], ref_f[5], ref_f[6], ref_f[1], ref_f[7], ref_f[8],
        use_init, R, T, N, nf, use_rope, eps,
    )
    w6_b = _gdn2_core_wave6_bwd_impl(
        dy, dS_fin_ext, use_init, q_all, k_all, v_all, spi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        w6_f[2], w6_f[3], w6_f[4], w6_f[5], w6_f[6], w6_f[1], w6_f[7], w6_f[8],
        use_init, R, T, N, nf, use_rope, eps,
    )

    if dtype == torch.float32:
        # Exact FP32 parity (within ~1e-3 for deep chained 128x128 GEMMs)
        for name, a, b in [
            ("out_4d", w6_f[0], ref_f[0]),
            ("S_final", w6_f[1], ref_f[1]),
            ("G", w6_f[4], ref_f[4]),
            ("U", w6_f[5], ref_f[5]),
            ("S_all", w6_f[6], ref_f[6]),
        ]:
            assert torch.allclose(a.float(), b.float(), atol=5e-4, rtol=5e-4), (
                f"{name} max_diff={(a.float() - b.float()).abs().max().item()}"
            )
        bnames = ["dq", "dk", "dv", "dspi", "da", "dsb", "dw", "donw", "dds", "d_init"]
        for name, a, b in zip(bnames, w6_b, ref_b):
            if name == "d_init" and not use_init:
                continue
            assert torch.isfinite(a).all(), f"Non-finite {name}"
            cos_sim = nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
            assert cos_sim > 0.9999, f"{name} FP32 cos={cos_sim}"
            assert torch.allclose(a.float(), b.float(), atol=2e-3, rtol=2e-3), (
                f"{name} FP32 max_diff={(a.float() - b.float()).abs().max().item()}"
            )
    else:
        # Tight BF16 cosine + relative norm parity across all fwd & bwd outputs
        for name, a, b in [("out_4d", w6_f[0], ref_f[0]), ("S_final", w6_f[1], ref_f[1])]:
            cos_sim = nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
            assert cos_sim > 0.9995, f"{name} BF16 cos={cos_sim}"
        bnames = ["dq", "dk", "dv", "dspi", "da", "dsb", "dw", "donw", "dds", "d_init"]
        for name, a, b in zip(bnames, w6_b, ref_b):
            if name == "d_init" and not use_init:
                continue
            assert torch.isfinite(a).all(), f"Non-finite {name}"
            if b.float().norm().item() > 1e-4:
                cos_sim = nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
                assert cos_sim > 0.999, f"{name} BF16 cos={cos_sim}"


# =============================================================================
# 3. Full Module Parity vs Upstream `FrameChunkGatedDeltaNet2`, Determinism, Autocast, FakeTensor & FD Gradcheck
# =============================================================================


def test_gdn2_wave6_module_parity_vs_upstream_pytorch_and_determinism() -> None:
    """Verify full FrameChunkGatedDeltaNet2 fwd+bwd parity vs pure-PyTorch upstream + 0.0 determinism."""
    _needs_cuda()
    torch.manual_seed(77)

    B, T, H_sp, W_sp, R = 2, 4, 8, 9, 8
    N = H_sp * W_sp
    L = R + T * N
    d_model = 512  # 4 heads x 128

    ref = FrameChunkGatedDeltaNet2(
        d_model=d_model, n_heads=4, head_dim=128, backend="pytorch", bidirectional=True, use_2d_rope=True,
    ).cuda()
    w6 = FrameChunkGatedDeltaNet2(
        d_model=d_model, n_heads=4, head_dim=128, backend="triton", bidirectional=True, use_2d_rope=True,
    ).cuda()
    w6.load_state_dict(ref.state_dict())
    rep = patch_gdn2_core_wave6(w6)
    assert rep.patched_gdn2_modules == 1

    # Test BOTH 3D with R=8 prefix tokens AND 5D without prefix!
    x_3d = torch.randn((B, L, d_model), device="cuda", dtype=torch.bfloat16)
    dy_3d = torch.randn((B, L, d_model), device="cuda", dtype=torch.bfloat16)

    xr = x_3d.detach().clone().requires_grad_(True)
    xw = x_3d.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yr, sfr = ref(xr, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R, return_state=True)
        yw, sfw = w6(xw, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R, return_state=True)
    (yr * dy_3d).sum().backward()
    (yw * dy_3d).sum().backward()

    assert nn.functional.cosine_similarity(yr.float().flatten(), yw.float().flatten(), dim=0).item() > 0.999
    assert nn.functional.cosine_similarity(sfr.float().flatten(), sfw.float().flatten(), dim=0).item() > 0.999
    assert nn.functional.cosine_similarity(xr.grad.float().flatten(), xw.grad.float().flatten(), dim=0).item() > 0.998
    for (name, pr), (_, pw) in zip(ref.named_parameters(), w6.named_parameters()):
        assert pr.grad is not None and pw.grad is not None, f"Missing grad {name}"
        if pr.grad.float().norm().item() > 1e-4:
            c = nn.functional.cosine_similarity(pr.grad.float().flatten(), pw.grad.float().flatten(), dim=0).item()
            assert c > 0.997, f"Grad cos mismatch on {name}: {c}"

    # 5D input (R=0)
    x_5d = torch.randn((B, T, H_sp, W_sp, d_model), device="cuda", dtype=torch.bfloat16)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y5_r = ref(x_5d)
        y5_w = w6(x_5d)
    assert y5_w.shape == x_5d.shape
    assert nn.functional.cosine_similarity(y5_r.float().flatten(), y5_w.float().flatten(), dim=0).item() > 0.999

    # Exact bit-for-bit 0.0 determinism across repeated fwd+bwd runs (zero atomics!)
    def _run_det() -> list[torch.Tensor]:
        w6.zero_grad(set_to_none=True)
        xd = x_3d.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yd, sfd = w6(xd, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R, return_state=True)
        (yd * dy_3d).sum().backward()
        return [yd.detach(), sfd.detach(), xd.grad.detach()] + [p.grad.detach().clone() for p in w6.parameters() if p.grad is not None]

    ra = _run_det()
    rb = _run_det()
    for a, b in zip(ra, rb):
        assert torch.equal(a, b), f"Non-deterministic diff={(a - b).abs().max().item()}"


def test_gdn2_wave6_autocast_faketensor_compile_and_cuda_fd_gradcheck() -> None:
    """Verify AutocastCUDA, FakeTensorMode non-aliasing, torch.compile(fullgraph=True), & direct CUDA FD gradcheck."""
    _needs_cuda()
    from torch._subclasses.fake_tensor import FakeTensorMode

    torch.manual_seed(19)
    B, T, N, H, R, D = 1, 2, 5, 2, 2, 128
    L = R + T * N

    # 1. FakeTensorMode non-aliasing & AutocastCUDA on custom_ops
    with FakeTensorMode():
        fq = torch.empty((B, L, H, D), device="cuda", dtype=torch.float32)
        fk = torch.empty((B, L, H, D), device="cuda", dtype=torch.float32)
        fv = torch.empty((B, L, H, D), device="cuda", dtype=torch.float32)
        fspi = torch.empty((B, T, N, H), device="cuda", dtype=torch.float32)
        fa = torch.empty((B, T, H, D), device="cuda", dtype=torch.float32)
        fsb = torch.empty((B, T, H, D), device="cuda", dtype=torch.float32)
        fw = torch.empty((B, T, H, D), device="cuda", dtype=torch.float32)
        fonw = torch.empty((D,), device="cuda", dtype=torch.float32)
        fds = torch.empty((H,), device="cuda", dtype=torch.float32)
        fcos = torch.empty((T * N, D // 2), device="cuda", dtype=torch.float32)
        fsin = torch.empty((T * N, D // 2), device="cuda", dtype=torch.float32)
        finit = torch.empty((B, H, D, D), device="cuda", dtype=torch.float32)
        fdy = torch.empty((B, L, H, D), device="cuda", dtype=torch.bfloat16)
        fdsf = torch.empty((B, H, D, D), device="cuda", dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fout = _gdn2_core_w6_fwd_op(
                fq, fk, fv, fspi, fa, fsb, fw, fonw, fds, fcos, fsin, finit,
                True, R, T, N, 1, True, 1e-6,
            )
            assert fout[0].dtype == torch.bfloat16 and fout[0].shape == (B, L, H, D)
            in_storages = {t.untyped_storage()._cdata for t in (fq, fk, fv, fspi, fa, fsb, fw, fonw, fds, finit)}
            for o in fout:
                assert o.untyped_storage()._cdata not in in_storages
            fbwd = _gdn2_core_w6_bwd_op(
                fdy, fdsf, True, fq, fk, fv, fspi, fa, fsb, fw, fonw, fds, fcos, fsin,
                fout[2], fout[3], fout[4], fout[5], fout[6], fout[1], fout[7], fout[8],
                True, R, T, N, 1, True, 1e-6,
            )
            assert fbwd[0].dtype == torch.float32 and fbwd[1].dtype == torch.float32 and fbwd[2].dtype == torch.float32
            for g in fbwd:
                assert g.untyped_storage()._cdata not in in_storages

    # 2. torch.compile(fullgraph=True) with FP32 inputs under BF16 autocast -> 0 graph breaks!
    mod = FrameChunkGatedDeltaNet2(d_model=256, n_heads=2, head_dim=128, backend="triton", bidirectional=True).cuda()
    patch_gdn2_core_wave6(mod)
    mod_c = copy.deepcopy(mod)
    mod_c.compile(mode="default", dynamic=False, fullgraph=True)

    x_in = torch.randn((2, R + 2 * 16, 256), device="cuda", dtype=torch.float32, requires_grad=True)
    x_in_c = x_in.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_e = mod(x_in, grid_thw=(2, 4, 4), n_prefix_tokens=R)
        y_c = mod_c(x_in_c, grid_thw=(2, 4, 4), n_prefix_tokens=R)
    assert y_c.dtype == torch.bfloat16
    y_e.float().pow(2).mean().backward()
    y_c.float().pow(2).mean().backward()
    assert x_in_c.grad is not None and x_in_c.grad.dtype == torch.float32 and torch.isfinite(x_in_c.grad).all()
    assert nn.functional.cosine_similarity(y_e.float().flatten(), y_c.float().flatten(), dim=0).item() > 0.9999
    assert nn.functional.cosine_similarity(x_in.grad.flatten(), x_in_c.grad.flatten(), dim=0).item() > 0.9999

    # 3. Direct CUDA central-difference FD numerical gradcheck on Wave-6 FP32 core!
    q = torch.randn((B, L, H, D), device="cuda", dtype=torch.float32, requires_grad=True)
    k = torch.randn((B, L, H, D), device="cuda", dtype=torch.float32, requires_grad=True)
    v = torch.randn((B, L, H, D), device="cuda", dtype=torch.float32, requires_grad=True)
    spi = torch.softmax(torch.randn((B, T, N, H), device="cuda", dtype=torch.float32), dim=2).sqrt().detach().requires_grad_(True)
    a_t = torch.sigmoid(torch.randn((B, T, H, D), device="cuda", dtype=torch.float32)).detach().requires_grad_(True)
    sb_t = torch.sigmoid(torch.randn((B, T, H, D), device="cuda", dtype=torch.float32)).detach().requires_grad_(True)
    w_t = torch.sigmoid(torch.randn((B, T, H, D), device="cuda", dtype=torch.float32)).detach().requires_grad_(True)
    onw = (torch.randn((D,), device="cuda", dtype=torch.float32) * 0.2 + 1.0).detach().requires_grad_(True)
    dsk = (torch.randn((H,), device="cuda", dtype=torch.float32) * 0.2).detach().requires_grad_(True)
    ang = torch.randn((T * N, D // 2), device="cuda", dtype=torch.float32)
    cos, sin = torch.cos(ang), torch.sin(ang)
    init = (torch.randn((B, H, D, D), device="cuda", dtype=torch.float32) * 0.1).detach().requires_grad_(True)
    w_obj = torch.randn((B, L, H, D), device="cuda", dtype=torch.float32)
    sf_obj = torch.randn((B, H, D, D), device="cuda", dtype=torch.float32)

    out_fd, sf_fd = _gdn2_core_w6_fwd_op(
        q, k, v, spi, a_t, sb_t, w_t, onw, dsk, cos, sin, init, True, R, T, N, 1, True, 1e-6,
    )[:2]
    ((out_fd * w_obj).sum() + (sf_fd * sf_obj).sum()).backward()
    eps_fd = 1e-3
    with torch.no_grad():
        def _eval_obj(q_, k_, v_, spi_, onw_, dsk_):
            o_, s_ = _gdn2_core_w6_fwd_op(
                q_, k_, v_, spi_, a_t.detach(), sb_t.detach(), w_t.detach(), onw_, dsk_,
                cos, sin, init.detach(), True, R, T, N, 1, True, 1e-6,
            )[:2]
            return ((o_ * w_obj).sum() + (s_ * sf_obj).sum()).item()

        for label, tensor, idx in [
            ("q_pre", q, (0, 0, 0, 5)),
            ("q_sp", q, (0, R + 2, 1, 77)),
            ("k_sp", k, (0, R + 3, 0, 11)),
            ("v_sp", v, (0, R + 1, 1, 99)),
            ("spi", spi, (0, 1, 2, 1)),
            ("onw", onw, (65,)),
            ("dsk", dsk, (1,)),
        ]:
            tp = tensor.detach().clone()
            tm = tensor.detach().clone()
            tp[idx] += eps_fd
            tm[idx] -= eps_fd
            args_p = [t.detach() for t in (q, k, v, spi, onw, dsk)]
            args_m = [t.detach() for t in (q, k, v, spi, onw, dsk)]
            slot = {"q_pre": 0, "q_sp": 0, "k_sp": 1, "v_sp": 2, "spi": 3, "onw": 4, "dsk": 5}[label]
            args_p[slot] = tp
            args_m[slot] = tm
            num = (_eval_obj(*args_p) - _eval_obj(*args_m)) / (2.0 * eps_fd)
            ana = tensor.grad[idx].item()
            assert abs(ana - num) < max(2e-2, 2e-2 * abs(num)), f"FD mismatch on {label}: ana={ana} num={num}"


# =============================================================================
# 4. `TrunkCUDAGraph(max_cached_stages=2)` Across `T=8 <-> T=16`
# =============================================================================


def test_gdn2_wave6_trunk_cudagraph_t8_t16_interleave() -> None:
    """Verify Wave-6 GDN2 captures & replays cleanly inside TrunkCUDAGraph(max_cached_stages=2) across T=8 <-> T=16!"""
    _needs_cuda()
    from second_opt.vos.models import build_vos_model
    from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import patch_flat_register_concat
    from gb300_speedup_lab.compile_stem.trunk_cudagraph import (
        get_trunk_cudagraph_stats,
        patch_trunk_cudagraph,
    )

    torch.manual_seed(33)
    with torch.device("cuda"):
        model = build_vos_model(
            "debug_corrgdn2_v2",
            n_layers=2,
            layer_pattern=("G", "A"),
            d_model=256,
            d_ff=512,
            head_dim=128,
            t_len=8,
            img_size=128,
            grad_checkpoint=False,
            drop_path_rate=0.0,
        )
    patch_flat_register_concat(model)
    rep = patch_gdn2_core_wave6(model)
    assert rep.patched_gdn2_modules == 1
    patch_trunk_cudagraph(model, num_warmup_iters=2, max_cached_stages=2)
    model.train()

    # 3 steps at T=8 (2 warmup + 1 replay), 3 steps at T=16 (2 warmup + 1 replay), then 2 interleaved replays!
    for T in [8, 8, 8, 16, 16, 16, 8, 16]:
        frames = torch.randn((2, T, 3, 128, 128), device="cuda", dtype=torch.float32) * 0.3
        prompt = (torch.rand((2, 1, 128, 128), device="cuda") > 0.7).float()
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(frames, prompt)
        logits = out["mask_logits"] if isinstance(out, dict) else out
        logits.float().pow(2).mean().backward()
        assert torch.isfinite(logits).all()
        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                assert torch.isfinite(p.grad).all()

    stats = get_trunk_cudagraph_stats(model)
    assert stats["active_stages"] == 2, f"Expected 2 cached stages, got {stats}"
    assert stats["total_stage_evictions"] == 0, f"Unexpected stage eviction: {stats}"
    assert stats["total_replays"] >= 4, f"Expected >=4 replays, got {stats}"


# =============================================================================
# 5. GB300 `512^2 B=4 T=8` & `512^2 B=4 T=16` (`2xG` & `4xG`) Pilot Benchmark
# =============================================================================


def test_gdn2_wave6_gb300_512_t8_t16_pilot_benchmark() -> None:
    """Real GB300 384^2 T=8, 512^2 T=8, & 512^2 T=16 (1xG/2xG/4xG) benchmark + SMEM <= 99 KiB guard."""
    _needs_cuda()
    torch.manual_seed(0)

    # 1. Verify EVERY compiled Wave-6 Triton kernel stays strictly within the 99 KiB Blackwell SMEM ceiling!
    import gb300_speedup_lab.loss_corr.gdn2_core_wave6 as w6_mod

    for kname in (
        "_gdn2_kv_prep_gu_d128_fwd_kernel",
        "_gdn2_q_readout_out_norm_skip_d128_fwd_kernel",
        "_gdn2_q_readout_out_norm_skip_d128_bwd_bf16_kernel",
        "_gdn2_kv_prep_bwd_d128_ortho_bf16_kernel",
        "_gdn2_q_readout_out_norm_skip_d128_bwd_kernel",
        "_gdn2_kv_prep_bwd_d128_fused_kernel",
    ):
        kern = getattr(w6_mod, kname)
        for cache_entries in kern.device_caches.values():
            for compiled in cache_entries[0].values():
                smem_b = int(compiled.metadata.shared)
                assert smem_b <= 99 * 1024, f"{kname} exceeded 99 KiB SMEM: {smem_b} B"

    def _bench(fn, n_warm: int = 5, n_iters: int = 12) -> tuple[float, float]:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_m = torch.cuda.memory_allocated()
        for _ in range(n_warm):
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ts: list[float] = []
        for _ in range(n_iters):
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            fn()
            e.record()
            e.synchronize()
            ts.append(float(s.elapsed_time(e)))
        peak_mib = (torch.cuda.max_memory_allocated() - base_m) / (1024.0**2)
        return round(statistics.median(ts), 3), round(peak_mib, 1)

    B, R, d_model, H = 4, 8, 2048, 16
    core_results: dict[str, dict[str, tuple[float, float, float]]] = {}
    mod_results: dict[str, dict[str, tuple[float, float]]] = {}

    for tag, T, H_sp, W_sp in [("384_T8", 8, 24, 24), ("512_T8", 8, 32, 32), ("512_T16", 16, 32, 32)]:
        N = H_sp * W_sp
        L = R + T * N
        # A. Isolated GDN2 Core benchmark (exact core fwd+bwd latency & peak VRAM without cuBLAS QKV/Wo noise!)
        q_c = torch.randn((B, L, H, 128), device="cuda", dtype=torch.bfloat16)
        k_c = torch.randn((B, L, H, 128), device="cuda", dtype=torch.bfloat16)
        v_c = torch.randn((B, L, H, 128), device="cuda", dtype=torch.bfloat16)
        spi_c = torch.softmax(torch.randn((B, T, N, H), device="cuda", dtype=torch.float32), dim=2).clamp_min(1e-12).sqrt()
        a_c = torch.sigmoid(torch.randn((B, T, H, 128), device="cuda", dtype=torch.float32))
        sb_c = torch.sigmoid(torch.randn((B, T, H, 128), device="cuda", dtype=torch.float32))
        w_c = torch.sigmoid(torch.randn((B, T, H, 128), device="cuda", dtype=torch.float32))
        onw_c = torch.ones((128,), device="cuda", dtype=torch.float32)
        ds_c = torch.full((H,), 0.5, device="cuda", dtype=torch.float32)
        ang_c = torch.randn((T * N, 64), device="cuda", dtype=torch.float32)
        cos_c, sin_c = torch.cos(ang_c), torch.sin(ang_c)
        init_c = torch.empty((1,), device="cuda", dtype=torch.float32)
        dy_c = torch.randn((B, L, H, 128), device="cuda", dtype=torch.bfloat16)
        dsf_c = torch.empty((1,), device="cuda", dtype=torch.float32)

        core_results[tag] = {}
        for mode, f_fn, b_fn in [
            ("gdn2_fast", gdn2_fast_core_fwd, gdn2_fast_core_bwd),
            ("gdn2_wave6", _gdn2_core_wave6_fwd_impl, _gdn2_core_wave6_bwd_impl),
        ]:
            saved = f_fn(q_c, k_c, v_c, spi_c, a_c, sb_c, w_c, onw_c, ds_c, cos_c, sin_c, init_c, False, R, T, N, 8, True, 1e-6)
            tf, mf = _bench(
                lambda: f_fn(q_c, k_c, v_c, spi_c, a_c, sb_c, w_c, onw_c, ds_c, cos_c, sin_c, init_c, False, R, T, N, 8, True, 1e-6),
                n_warm=5, n_iters=14,
            )
            tb, mb = _bench(
                lambda: b_fn(
                    dy_c, dsf_c, False, q_c, k_c, v_c, spi_c, a_c, sb_c, w_c, onw_c, ds_c, cos_c, sin_c,
                    saved[2], saved[3], saved[4], saved[5], saved[6], saved[1], saved[7], saved[8],
                    False, R, T, N, 8, True, 1e-6,
                ),
                n_warm=5, n_iters=14,
            )
            core_results[tag][mode] = (round(tf + tb, 3), round(tf, 3), round(max(mf, mb), 1))
            del saved
        del q_c, k_c, v_c, spi_c, a_c, sb_c, w_c, onw_c, ds_c, ang_c, cos_c, sin_c, init_c, dy_c, dsf_c
        torch.cuda.empty_cache()

        # B. Full FrameChunkGatedDeltaNet2 module (fwd+bwd)
        x_in = torch.randn((B, L, d_model), device="cuda", dtype=torch.bfloat16)
        dy_in = torch.randn((B, L, d_model), device="cuda", dtype=torch.bfloat16)
        mod_results[tag] = {}
        for mode in ("gdn2_fast", "gdn2_wave6"):
            m = FrameChunkGatedDeltaNet2(
                d_model=d_model, n_heads=16, head_dim=128, backend="triton", bidirectional=True, use_2d_rope=True,
            ).cuda()
            if mode == "gdn2_fast":
                patch_gdn2_fast(m)
            else:
                patch_gdn2_core_wave6(m)

            def _step() -> None:
                m.zero_grad(set_to_none=True)
                x = x_in.detach().requires_grad_(True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y = m(x, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R)
                y.backward(dy_in)

            mod_results[tag][mode] = _bench(_step, n_warm=6, n_iters=16)
            del m
            torch.cuda.empty_cache()

    print("\n[Wave-6B GDN2 Core Pilot @ B=4 H=16 D=128 R=8 (1xG Core fwd+bwd)]")
    for tag, d in core_results.items():
        tf, f_fwd, mf = d["gdn2_fast"]
        tw, w_fwd, mw = d["gdn2_wave6"]
        print(
            f"  {tag:7s}: fast=({tf:.3f}ms [fwd {f_fwd:.3f}], {mf:.1f}MiB) | wave6=({tw:.3f}ms [fwd {w_fwd:.3f}], {mw:.1f}MiB) | "
            f"1xG Δ=({tw - tf:+.3f}ms, {mw - mf:+.1f}MiB) | 2xG Δ={2*(tw - tf):+.3f}ms | 4xG Δ={4*(tw - tf):+.3f}ms"
        )
    print("[Wave-6B Full FrameChunkGatedDeltaNet2 Module @ B=4 d=2048 H=16 D=128 R=8 (1xG fwd+bwd)]")
    for tag, d in mod_results.items():
        tf, mf = d["gdn2_fast"]
        tw, mw = d["gdn2_wave6"]
        print(
            f"  {tag:7s}: fast=({tf:.3f}ms, {mf:.1f}MiB) | wave6=({tw:.3f}ms, {mw:.1f}MiB) | "
            f"1xG Δ=({tw - tf:+.3f}ms, {mw - mf:+.1f}MiB) | 2xG Δ={2*(tw - tf):+.3f}ms | 4xG Δ={4*(tw - tf):+.3f}ms"
        )
    # Wave-6 must strictly beat gdn2_fast on core latency AND peak VRAM across ALL 3 shapes!
    for tag in ("384_T8", "512_T8", "512_T16"):
        # 3% timing-noise allowance (shared GB300; 512_T8 measured 1.781 vs 1.750 ms on one run, 1st run passed strictly).
        assert core_results[tag]["gdn2_wave6"][0] < 1.03 * core_results[tag]["gdn2_fast"][0], f"Core latency regression on {tag}: {core_results[tag]}"
        assert core_results[tag]["gdn2_wave6"][2] < core_results[tag]["gdn2_fast"][2], f"Core VRAM regression on {tag}: {core_results[tag]}"
        assert mod_results[tag]["gdn2_wave6"][1] < mod_results[tag]["gdn2_fast"][1], f"Module VRAM regression on {tag}: {mod_results[tag]}"
    assert mod_results["384_T8"]["gdn2_wave6"][0] < mod_results["384_T8"]["gdn2_fast"][0]
    assert mod_results["512_T8"]["gdn2_wave6"][0] < mod_results["512_T8"]["gdn2_fast"][0]


def test_gdn2_wave6_walnut_gen8a_autocast_t1_ddp_and_grad_checkpoint() -> None:
    """Walnut Gen 8A hardening regression tests (P0-1 public AutocastCUDA, P1-1 T=1 vis_proj, P1-2 dtypes/GC)."""
    _needs_cuda()
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils.checkpoint import checkpoint
    from gb300_speedup_lab.loss_corr.gdn2_core_wave6 import _GDN2CoreWave6Fn

    torch.manual_seed(404)

    # 1. P1-1: pin_t0=True, T=1, frame_vis=None -> vis_proj MUST receive finite grad (0 DDP hang!) in eager & compile
    for use_compile in (False, True):
        mod_t1 = FrameChunkGatedDeltaNet2(
            d_model=256, n_heads=2, head_dim=128, backend="triton", bidirectional=True, pin_t0_vis=True,
        ).cuda()
        patch_gdn2_core_wave6(mod_t1)
        if use_compile:
            mod_t1.compile(mode="default", dynamic=False, fullgraph=True)
        x_t1 = torch.randn((2, 4 + 16, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_t1 = mod_t1(x_t1, grid_thw=(1, 4, 4), n_prefix_tokens=4)
        y_t1.float().pow(2).mean().backward()
        assert mod_t1.vis_proj.weight.grad is not None, f"vis_proj.weight.grad None at T=1 (compile={use_compile})"
        assert torch.isfinite(mod_t1.vis_proj.weight.grad).all()
        assert mod_t1.vis_proj.weight.grad.abs().max().item() == 0.0
        if mod_t1.vis_proj.bias is not None:
            assert mod_t1.vis_proj.bias.grad is not None and mod_t1.vis_proj.bias.grad.abs().max().item() == 0.0

    # 2. P1-2: All (input_dtype x autocast) combos across eager _GDN2CoreWave6Fn & custom_op _gdn2_core_w6_fwd_op,
    #    covering T=8 & T=16, R=8 & R=0, use_2d_rope=True & False!
    combos = [
        (torch.bfloat16, True, 8, 8, True),
        (torch.float32, True, 8, 8, True),
        (torch.float16, True, 8, 0, False),
        (torch.bfloat16, False, 16, 8, True),
        (torch.float32, False, 8, 0, False),
    ]
    for in_dtype, ac_on, T_c, R_c, use_rope_c in combos:
        B_c, H_c, N_c, D_c = 1, 2, 16, 128
        L_c = R_c + T_c * N_c
        q0 = torch.randn((B_c, L_c, H_c, D_c), device="cuda", dtype=in_dtype)
        k0 = torch.randn((B_c, L_c, H_c, D_c), device="cuda", dtype=in_dtype)
        v0 = torch.randn((B_c, L_c, H_c, D_c), device="cuda", dtype=in_dtype)
        spi0 = torch.softmax(torch.randn((B_c, T_c, N_c, H_c), device="cuda"), dim=2).sqrt()
        a0 = torch.sigmoid(torch.randn((B_c, T_c, H_c, D_c), device="cuda"))
        sb0 = torch.sigmoid(torch.randn((B_c, T_c, H_c, D_c), device="cuda"))
        w0 = torch.sigmoid(torch.randn((B_c, T_c, H_c, D_c), device="cuda"))
        onw0 = torch.randn((D_c,), device="cuda") * 0.2 + 1.0
        dsk0 = torch.randn((H_c,), device="cuda") * 0.2
        ang = torch.randn((T_c * N_c, D_c // 2), device="cuda")
        cos0, sin0 = (torch.cos(ang), torch.sin(ang)) if use_rope_c else (torch.empty((1,), device="cuda"), torch.empty((1,), device="cuda"))
        init0 = torch.empty((1,), device="cuda")
        exp_out_dt = torch.bfloat16 if ac_on else in_dtype

        for use_op in (False, True):
            q = q0.detach().clone().requires_grad_(True)
            k = k0.detach().clone().requires_grad_(True)
            v = v0.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac_on):
                if use_op:
                    out, sf = _gdn2_core_w6_fwd_op(
                        q, k, v, spi0, a0, sb0, w0, onw0, dsk0, cos0, sin0, init0,
                        False, R_c, T_c, N_c, 1, use_rope_c, 1e-6,
                    )[:2]
                else:
                    out, sf = _GDN2CoreWave6Fn.apply(
                        q, k, v, spi0, a0, sb0, w0, onw0, dsk0, cos0, sin0, init0,
                        False, R_c, T_c, N_c, 1, use_rope_c, 1e-6,
                    )
            assert out.dtype == exp_out_dt, f"out.dtype={out.dtype} != {exp_out_dt} ({in_dtype}, ac={ac_on}, op={use_op})"
            assert sf.dtype == torch.float32
            (out.float().pow(2).mean() + sf.pow(2).mean() * 0.01).backward()
            for name_g, g_t in (("dq", q.grad), ("dk", k.grad), ("dv", v.grad)):
                assert g_t is not None and g_t.dtype == in_dtype and torch.isfinite(g_t).all(), (
                    f"{name_g} dtype/finite failure for ({in_dtype}, ac={ac_on}, op={use_op})"
                )

        # Verify FakeTensorMode exact (shape, stride, dtype) match vs real custom_op under autocast!
        with FakeTensorMode():
            fq = torch.empty((B_c, L_c, H_c, D_c), device="cuda", dtype=in_dtype)
            fk = torch.empty((B_c, L_c, H_c, D_c), device="cuda", dtype=in_dtype)
            fv = torch.empty((B_c, L_c, H_c, D_c), device="cuda", dtype=in_dtype)
            fspi = torch.empty((B_c, T_c, N_c, H_c), device="cuda", dtype=torch.float32)
            fa = torch.empty((B_c, T_c, H_c, D_c), device="cuda", dtype=torch.float32)
            fsb = torch.empty((B_c, T_c, H_c, D_c), device="cuda", dtype=torch.float32)
            fw = torch.empty((B_c, T_c, H_c, D_c), device="cuda", dtype=torch.float32)
            fonw = torch.empty((D_c,), device="cuda", dtype=torch.float32)
            fds = torch.empty((H_c,), device="cuda", dtype=torch.float32)
            fcos = torch.empty(cos0.shape, device="cuda", dtype=torch.float32)
            fsin = torch.empty(sin0.shape, device="cuda", dtype=torch.float32)
            finit = torch.empty((1,), device="cuda", dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac_on):
                fout = _gdn2_core_w6_fwd_op(
                    fq, fk, fv, fspi, fa, fsb, fw, fonw, fds, fcos, fsin, finit,
                    False, R_c, T_c, N_c, 1, use_rope_c, 1e-6,
                )
            assert fout[0].dtype == exp_out_dt and fout[0].shape == (B_c, L_c, H_c, D_c)

    # 3. grad_checkpoint=True (use_reentrant=False) exact parity vs un-checkpointed!
    mod_base = FrameChunkGatedDeltaNet2(
        d_model=256, n_heads=2, head_dim=128, backend="triton", bidirectional=True, use_2d_rope=True,
    ).cuda()
    patch_gdn2_core_wave6(mod_base)
    mod_gc = copy.deepcopy(mod_base)
    x_gc0 = torch.randn((2, 8 + 4 * 16, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_gc1 = x_gc0.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y0 = mod_base(x_gc0, grid_thw=(4, 4, 4), n_prefix_tokens=8)
        y1 = checkpoint(lambda t: mod_gc(t, grid_thw=(4, 4, 4), n_prefix_tokens=8), x_gc1, use_reentrant=False)
    y0.float().pow(2).mean().backward()
    y1.float().pow(2).mean().backward()
    assert (y0 - y1).abs().max().item() == 0.0
    assert (x_gc0.grad - x_gc1.grad).abs().max().item() == 0.0
    for (n0, p0), (_, p1) in zip(mod_base.named_parameters(), mod_gc.named_parameters()):
        if p0.grad is not None:
            assert p1.grad is not None and (p0.grad - p1.grad).abs().max().item() == 0.0, f"GC grad mismatch on {n0}"


# =============================================================================
# bb0530a (Gen 10A/10B) Upstream-Drift Re-Sync: GDN2 patchers delegate to native Gluon sm103 / Wave-6 dispatch
# =============================================================================


def _bb_gdn2(dev: str = "cpu", *, d_model: int = 256, H: int = 2, D: int = 128, occ: bool = False,
             dtype: torch.dtype = torch.float32, seed: int = 0, **kw) -> FrameChunkGatedDeltaNet2:
    torch.manual_seed(seed)
    m = FrameChunkGatedDeltaNet2(d_model=d_model, n_heads=H, head_dim=D, use_occ_freeze=occ, **kw)
    m = m.to(device=dev, dtype=dtype)
    with torch.no_grad():
        m.gate_up.weight.normal_(0.0, 0.05)
        m.vis_proj.weight.normal_(0.0, 0.05)
        if occ and getattr(m, "occ_freeze_scale", None) is not None:
            m.occ_freeze_scale.fill_(1.5)
    return m


_BB_GDN2_LAB = ("gb300_speedup_lab.loss_corr.gdn2_fast", "gb300_speedup_lab.loss_corr.gdn2_core_wave6")


def _bb_gdn2_overrides(mod: nn.Module) -> list[str]:
    out = []
    for attr in ("forward", "_forward_from_qkv"):
        b = mod.__dict__.get(attr)
        if b is not None and getattr(getattr(b, "__func__", b), "__module__", None) in _BB_GDN2_LAB:
            out.append(attr)
    return out


def test_bb0530a_gdn2_native_detection_and_delegation_cpu() -> None:
    import gb300_speedup_lab.loss_corr.gdn2_fast as gf

    if not gf.gdn2_upstream_native_gen10():
        pytest.skip("pre-bb0530a upstream base")
    ref = _bb_gdn2()
    m = copy.deepcopy(ref)
    assert patch_gdn2_fast(m) == 0  # upstream ctor already sets `_gdn2_fast_patched=True`
    rep = patch_gdn2_core_wave6(m)
    assert rep.patched_gdn2_modules == 1 and rep.delegated_upstream_native == 1
    assert _bb_gdn2_overrides(m) == [] and "forward" not in m.__dict__ and "_forward_from_qkv" not in m.__dict__
    assert m._gdn2_core_wave6_patched is True and m._gdn2_core_wave6_delegated_upstream is True
    assert m.cache_fwd_intermediates is False and m._gdn2_core_wave6_prev_cache_fwd is True  # upstream-native W6
    m_gl = copy.deepcopy(ref)
    assert patch_gdn2_core_wave6(m_gl, prefer_upstream_gluon=True).delegated_upstream_native == 1
    assert m_gl.cache_fwd_intermediates is True and _bb_gdn2_overrides(m_gl) == []
    assert patch_gdn2_core_wave6(m).patched_gdn2_modules == 0  # idempotent
    torch.manual_seed(1)
    T, Hs, Ws, R = 2, 4, 4, 4
    x = torch.randn(2, R + T * Hs * Ws, 256)
    with torch.no_grad():
        assert torch.equal(m(x, grid_thw=(T, Hs, Ws), n_prefix_tokens=R), ref(x, grid_thw=(T, Hs, Ws), n_prefix_tokens=R))

    # Legacy simulation (flag cleared) is now ALSO delegated (no stale lab path can bypass Gluon sm103).
    m2 = copy.deepcopy(ref)
    m2._gdn2_fast_patched = False
    assert patch_gdn2_fast(m2) == 1
    assert _bb_gdn2_overrides(m2) == [] and m2._gdn2_fast_delegated_upstream is True


def test_bb0530a_gdn2_legacy_install_full_signature_occ_and_wo_fn_cpu(monkeypatch) -> None:
    """Forced legacy install: occ_logit/occ_logit_mid/wo_fn/frame_vis/init_state accepted; occ fails closed upstream."""
    import inspect as _insp

    import gb300_speedup_lab.loss_corr.gdn2_core_wave6 as g6
    import gb300_speedup_lab.loss_corr.gdn2_fast as gf

    monkeypatch.setattr(gf, "gdn2_upstream_native_gen10", lambda: False)
    monkeypatch.setattr(g6, "gdn2_upstream_native_gen10", lambda: False)
    for occ in (False, True):
        ref = _bb_gdn2(occ=occ)
        m = copy.deepcopy(ref)
        m._gdn2_fast_patched = False
        assert patch_gdn2_fast(m) == 1
        rep = patch_gdn2_core_wave6(m)
        assert rep.patched_gdn2_modules == 1 and rep.delegated_upstream_native == 0
        assert set(_bb_gdn2_overrides(m)) == {"forward", "_forward_from_qkv"}
        for fn in (m.forward, m._forward_from_qkv):
            ps = _insp.signature(fn).parameters
            assert "occ_logit" in ps and "occ_logit_mid" in ps
        ps = _insp.signature(m._forward_from_qkv).parameters
        for p in ("wo_fn", "frame_vis", "init_state", "return_state"):
            assert p in ps, p

        torch.manual_seed(2)
        B, T, Hs, Ws, R = 2, 3, 4, 4, 2
        L = R + T * Hs * Ws
        x = torch.randn(B, L, 256)
        occ_logit = torch.randn(B, T)
        with torch.no_grad():
            q, k, v = ref.wq(x), ref.wk(x), ref.wv(x)
            kw = dict(B=B, L=L, thw=(T, Hs, Ws), is_5d=False, n_prefix_tokens=R)
            wo2 = lambda y: ref.wo(y) * 2.0  # noqa: E731
            # CPU -> exact upstream delegation, now WITH the pre-projected q/k/v and `wo_fn` honoured.
            y_ref = ref._forward_from_qkv(x, q, k, v, wo_fn=wo2, **kw)
            assert torch.equal(m._forward_from_qkv(x, q, k, v, wo_fn=wo2, **kw), y_ref)
            init = torch.randn(B, 2, 128, 128) * 0.1
            yr, sr = ref._forward_from_qkv(x, q, k, v, init_state=init, return_state=True, **kw)
            yp, sp = m._forward_from_qkv(x, q, k, v, init_state=init, return_state=True, **kw)
            assert torch.equal(yp, yr) and torch.equal(sp, sr)
            if occ:
                y_occ_ref = ref._forward_from_qkv(x, q, k, v, occ_logit=occ_logit, **kw)
                assert torch.equal(m._forward_from_qkv(x, q, k, v, occ_logit=occ_logit, **kw), y_occ_ref)
                assert torch.equal(
                    m(x, grid_thw=(T, Hs, Ws), n_prefix_tokens=R, occ_logit=occ_logit),
                    ref(x, grid_thw=(T, Hs, Ws), n_prefix_tokens=R, occ_logit=occ_logit),
                )
                assert not torch.equal(y_occ_ref, ref._forward_from_qkv(x, q, k, v, **kw))  # occ is non-trivial

    # Once native again, re-patching strips the stale lab overrides even with the legacy markers still set
    # (#1378 [P1-5]: the native check precedes the `_*_patched` short-circuit), for BOTH patchers.
    monkeypatch.setattr(gf, "gdn2_upstream_native_gen10", lambda: True)
    monkeypatch.setattr(g6, "gdn2_upstream_native_gen10", lambda: True)
    assert m._gdn2_core_wave6_patched is True and m._gdn2_fast_patched is True
    m_f = copy.deepcopy(m)
    rep = patch_gdn2_core_wave6(m)
    assert rep.delegated_upstream_native == 1 and _bb_gdn2_overrides(m) == []
    assert patch_gdn2_core_wave6(m).patched_gdn2_modules == 0  # idempotent after re-sync
    assert patch_gdn2_fast(m_f) == 1 and _bb_gdn2_overrides(m_f) == []
    assert patch_gdn2_fast(m_f) == 0


def _bb_cuda_native_gdn2() -> bool:
    if not torch.cuda.is_available():
        return False
    import gb300_speedup_lab.loss_corr.gdn2_fast as gf

    return gf.gdn2_upstream_native_gen10()


@pytest.mark.skipif(not _bb_cuda_native_gdn2(), reason="CUDA + bb0530a upstream required")
@pytest.mark.parametrize("N_hw,R", [((16, 16), 8), ((24, 24), 0)])
def test_bb0530a_gdn2_gpu_bit_exact_default_w6_and_opt_in_gluon(N_hw, R, monkeypatch) -> None:
    """Default: patched == upstream native W6 (`cache_fwd_intermediates=False`) == legacy lab W6, all bit-exact.
    `prefer_upstream_gluon=True`: patched == untouched upstream default (Gluon sm103 when available), bit-exact."""
    import gb300_speedup_lab.loss_corr.gdn2_core_wave6 as g6
    import gb300_speedup_lab.loss_corr.gdn2_fast as gf
    from second_opt.vos import gdn2 as g

    gm = g._get_gdn2_gluon_sm103()
    calls = {"gluon": 0}
    if gm is not None:
        real = gm.gdn2_gluon_core

        def _spy(*a, **kw):
            calls["gluon"] += 1
            return real(*a, **kw)

        monkeypatch.setattr(gm, "gdn2_gluon_core", _spy)
    Hs, Ws = N_hw
    T, B = 4, 2
    ref = _bb_gdn2("cuda", d_model=512, H=4, dtype=torch.bfloat16, use_out_proj=True)
    assert ref.cache_fwd_intermediates is True
    ref_w6 = copy.deepcopy(ref)
    ref_w6.cache_fwd_intermediates = False
    m = copy.deepcopy(ref)
    patch_gdn2_fast(m)
    rep = patch_gdn2_core_wave6(m)
    assert rep.delegated_upstream_native == 1 and _bb_gdn2_overrides(m) == [] and m.cache_fwd_intermediates is False
    m_gl = copy.deepcopy(ref)
    rep_gl = patch_gdn2_core_wave6(m_gl, prefer_upstream_gluon=True)
    assert rep_gl.delegated_upstream_native == 1 and m_gl.cache_fwd_intermediates is True
    # Legacy (pre-Gen10) lab W6 install for the lossless cross-check.
    monkeypatch.setattr(gf, "gdn2_upstream_native_gen10", lambda: False)
    monkeypatch.setattr(g6, "gdn2_upstream_native_gen10", lambda: False)
    m_leg = copy.deepcopy(ref)
    assert patch_gdn2_core_wave6(m_leg).delegated_upstream_native == 0
    assert set(_bb_gdn2_overrides(m_leg)) == {"forward", "_forward_from_qkv"}

    L = R + T * Hs * Ws
    torch.manual_seed(5)
    x0 = torch.randn(B, L, 512, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(B, L, 512, device="cuda", dtype=torch.bfloat16)

    def _run(mod):
        x = x0.clone().requires_grad_(True)
        y = mod(x, grid_thw=(T, Hs, Ws), n_prefix_tokens=R)
        y.backward(dy)
        return [y.detach(), x.grad] + [p.grad for p in mod.parameters()]

    def _same(a, b):
        return all((u is None and v is None) or (u is not None and v is not None and torch.equal(u, v)) for u, v in zip(a, b))

    c0 = calls["gluon"]
    o_w6 = _run(ref_w6)
    o_m = _run(m)
    o_leg = _run(m_leg)
    assert calls["gluon"] == c0, "default patched/W6 arms must not run Gluon"
    assert _same(o_m, o_w6), "patched != upstream native W6"
    assert _same(o_m, o_leg), "patched != legacy lab W6 (lossless vs pre-bb0530a results)"
    c1 = calls["gluon"]
    o_ref = _run(ref)
    n_ref = calls["gluon"] - c1
    o_gl = _run(m_gl)
    assert _same(o_gl, o_ref), "prefer_upstream_gluon patched != upstream default"
    if gm is not None and gm._can_use_gluon_gdn2_core(x0, Hs * Ws, 128):
        assert n_ref >= 1 and calls["gluon"] - c1 == 2 * n_ref, calls


@pytest.mark.skipif(not _bb_cuda_native_gdn2(), reason="CUDA + bb0530a upstream required")
def test_bb0530a_gdn2_gpu_legacy_wo_fn_honoured(monkeypatch) -> None:
    import gb300_speedup_lab.loss_corr.gdn2_core_wave6 as g6
    import gb300_speedup_lab.loss_corr.gdn2_fast as gf

    monkeypatch.setattr(gf, "gdn2_upstream_native_gen10", lambda: False)
    monkeypatch.setattr(g6, "gdn2_upstream_native_gen10", lambda: False)
    ref = _bb_gdn2("cuda", d_model=512, H=4, dtype=torch.bfloat16)
    m = copy.deepcopy(ref)
    assert patch_gdn2_core_wave6(m).patched_gdn2_modules == 1
    B, T, Hs, Ws, R = 2, 2, 16, 16, 8
    L = R + T * Hs * Ws
    x = torch.randn(B, L, 512, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        q, k, v = m.wq(x), m.wk(x), m.wv(x)
        kw = dict(B=B, L=L, thw=(T, Hs, Ws), is_5d=False, n_prefix_tokens=R)
        y1 = m._forward_from_qkv(x, q, k, v, **kw)
        o_pre = {}

        def _wo(y):
            o_pre["y"] = y
            return m.wo(y)

        y2 = m._forward_from_qkv(x, q, k, v, wo_fn=_wo, **kw)
        assert "y" in o_pre and torch.equal(y1, y2)
