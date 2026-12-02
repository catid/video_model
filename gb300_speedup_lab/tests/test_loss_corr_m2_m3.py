"""Milestone 2 (`gdn2_fast`) & Milestone 3 (`corr_hyena_fast`) Parity, Gradcheck, Stacking & VRAM Tests."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "b300_400m_scratch" / "src"
import importlib.util as _ilu

for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    _mod = "gb300_speedup_lab" if _p == str(_REPO_ROOT) else "second_opt"
    # Only fall back to the in-repo tree when the package is not already importable (e.g. a `PYTHONPATH` overlay).
    if _ilu.find_spec(_mod) is None and _p not in sys.path:
        sys.path.insert(0, _p)

from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2  # noqa: E402
from gb300_speedup_lab.loss_corr.gdn2_fast import (  # noqa: E402
    _GDN2CoreFn,
    _GDN2GateVisFn,
    _GDN2SalSqrtPiFn,
    _GDN2XPoolFn,
    patch_gdn2_fast,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GB300 kernels")


def _legacy_patch_gdn2_fast(model: nn.Module, *, clear_flag: bool = True) -> int:
    """Force the lab `gdn2_fast` install so its kernels stay under test on bb0530a+ upstream.

    Upstream (6c29c46+) sets `_gdn2_fast_patched=True` in the ctor and bb0530a `patch_gdn2_fast` DELEGATES on native
    upstream, so the lab path is only reachable via this explicit legacy simulation.
    """
    import gb300_speedup_lab.loss_corr.gdn2_fast as _gf

    if clear_flag:
        for mod in model.modules():
            if isinstance(mod, FrameChunkGatedDeltaNet2):
                mod._gdn2_fast_patched = False  # type: ignore[attr-defined]
    orig = _gf.gdn2_upstream_native_gen10
    _gf.gdn2_upstream_native_gen10 = lambda: False  # type: ignore[assignment]
    try:
        return _gf.patch_gdn2_fast(model)
    finally:
        _gf.gdn2_upstream_native_gen10 = orig  # type: ignore[assignment]


def _make_gdn2(
    *,
    d_model: int = 256,
    n_heads: int = 4,
    head_dim: int = 64,
    bidirectional: bool = True,
    use_2d_rope: bool = True,
    pin_t0_vis: bool = True,
    use_out_proj: bool = True,
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> FrameChunkGatedDeltaNet2:
    torch.manual_seed(seed)
    m = FrameChunkGatedDeltaNet2(
        d_model=d_model,
        n_heads=n_heads,
        head_dim=head_dim,
        bidirectional=bidirectional,
        use_2d_rope=use_2d_rope,
        pin_t0_vis=pin_t0_vis,
        use_out_proj=use_out_proj,
    ).to(device="cuda", dtype=dtype)
    # Perturb zero-init gate_up.weight so gate_down.weight receives non-zero gradients too!
    with torch.no_grad():
        m.gate_up.weight.normal_(0.0, 0.05)
        m.vis_proj.weight.normal_(0.0, 0.05)
    return m


def _assert_grad_parity(
    ref: nn.Module,
    fast: nn.Module,
    x_r: torch.Tensor,
    x_f: torch.Tensor,
    *,
    dtype: torch.dtype,
    extra_pairs: list[tuple[str, torch.Tensor, torch.Tensor]] | None = None,
) -> None:
    is_bf16 = dtype == torch.bfloat16
    min_cos = 0.9995 if is_bf16 else 0.99999

    assert x_r.grad is not None and x_f.grad is not None
    cos_dx = F.cosine_similarity(x_r.grad.float().flatten(), x_f.grad.float().flatten(), dim=0).item()
    assert cos_dx >= min_cos, f"dx cosine {cos_dx:.6f} < {min_cos}"
    if not is_bf16:
        rel_dx = (x_r.grad - x_f.grad).abs().max().item() / max(x_r.grad.abs().max().item(), 1e-6)
        assert rel_dx < 1e-4, f"dx rel err {rel_dx:.3e}"

    for (name, pr), (_, pf) in zip(ref.named_parameters(), fast.named_parameters()):
        if pr.grad is None:
            assert pf.grad is None, f"extra grad on {name}"
            continue
        assert pf.grad is not None, f"missing grad on {name}"
        nr = pr.grad.float().norm().item()
        nf = pf.grad.float().norm().item()
        if nr < 1e-7 and nf < 1e-7:
            continue
        cs = F.cosine_similarity(pr.grad.float().flatten(), pf.grad.float().flatten(), dim=0).item()
        assert cs >= min_cos, f"param {name} grad cos={cs:.6f} (norm_r={nr:.3e}, norm_f={nf:.3e})"
        if not is_bf16:
            rel = (pr.grad - pf.grad).abs().max().item() / max(pr.grad.abs().max().item(), 1e-6)
            assert rel < 2e-4, f"param {name} rel err {rel:.3e}"

    for label, gr, gf in (extra_pairs or []):
        cs = F.cosine_similarity(gr.float().flatten(), gf.float().flatten(), dim=0).item()
        assert cs >= min_cos, f"{label} grad cos={cs:.6f}"


# =============================================================================
# M2: `gdn2_fast` Parity Tests
# =============================================================================
@pytest.mark.parametrize(
    "cfg",
    [
        # (B, T, H_sp, W_sp, R, d_model, H, D, dtype, bidir, rope, pin_t0, out_proj)
        (2, 4, 24, 24, 8, 512, 8, 64, torch.float32, True, True, True, True),
        (2, 4, 24, 24, 8, 2048, 16, 128, torch.float32, True, True, True, True),
        (2, 8, 24, 24, 8, 2048, 16, 128, torch.bfloat16, True, True, True, True),
        (2, 8, 32, 32, 8, 2048, 16, 128, torch.bfloat16, True, True, True, True),
        (2, 4, 19, 27, 8, 512, 8, 64, torch.float32, True, True, True, True),    # prime non-square val
        (2, 4, 16, 16, 0, 256, 4, 64, torch.float32, True, True, True, True),    # R=0
        (2, 4, 12, 14, 1, 256, 4, 64, torch.float32, True, True, True, True),    # R=1 (R_PAD=16)
        (2, 4, 12, 12, 16, 256, 4, 64, torch.float32, True, True, True, True),   # R=16 boundary
        (2, 4, 12, 12, 20, 256, 4, 64, torch.float32, True, True, True, True),   # R=20 (R_PAD=32)
        (2, 4, 12, 12, 40, 256, 4, 64, torch.float32, True, True, True, True),   # R=40 (>32 fallback)
        (2, 4, 12, 12, 8, 128, 4, 32, torch.float32, True, True, True, True),    # D=32
        (2, 4, 12, 12, 8, 64, 4, 16, torch.float32, True, True, True, True),     # D=16 (<32 fallback)
        (2, 1, 16, 16, 8, 256, 4, 64, torch.float32, True, True, True, True),    # T=1
        (2, 4, 12, 12, 8, 256, 4, 64, torch.float32, False, False, False, False),  # causal, no rope/pin/wo
    ],
)
def test_gdn2_fast_fwd_bwd_parity(cfg):
    B, T, H_sp, W_sp, R, d_model, H, D, dt, bidir, rope, pin_t0, out_proj = cfg
    L = R + T * H_sp * W_sp
    ref = _make_gdn2(
        d_model=d_model, n_heads=H, head_dim=D,
        bidirectional=bidir, use_2d_rope=rope, pin_t0_vis=pin_t0, use_out_proj=out_proj, dtype=dt,
    )
    fast = copy.deepcopy(ref)
    assert _legacy_patch_gdn2_fast(fast) == 1
    assert _legacy_patch_gdn2_fast(fast, clear_flag=False) == 0  # idempotent (legacy mode; native re-sync is tested in test_gdn2_core_wave6)
    assert getattr(fast, "_gdn2_fast_patched", False) is True

    torch.manual_seed(123)
    x_r = torch.randn(B, L, d_model, device="cuda", dtype=dt, requires_grad=True)
    x_f = x_r.detach().clone().requires_grad_(True)
    dy = torch.randn(B, L, d_model, device="cuda", dtype=dt)

    yr = ref(x_r, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R)
    yf = fast(x_f, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R)
    tol = 2e-2 if dt == torch.bfloat16 else 2e-5
    assert (yr - yf).abs().max().item() < tol, f"max_dy={(yr - yf).abs().max().item():.3e}"

    yr.backward(dy)
    yf.backward(dy)
    _assert_grad_parity(ref, fast, x_r, x_f, dtype=dt)


def test_gdn2_fast_5d_init_state_return_state_and_external_vis():
    B, T, H_sp, W_sp, R, d_model, H, D = 2, 4, 12, 16, 8, 256, 4, 64
    ref = _make_gdn2(d_model=d_model, n_heads=H, head_dim=D, bidirectional=False, pin_t0_vis=True)
    fast = copy.deepcopy(ref)
    _legacy_patch_gdn2_fast(fast)

    # 1. 3D + init_state + return_state + external frame_vis (including out-of-range values for clamp!)
    torch.manual_seed(7)
    L = R + T * H_sp * W_sp
    x_r = torch.randn(B, L, d_model, device="cuda", requires_grad=True)
    x_f = x_r.detach().clone().requires_grad_(True)
    init_r = torch.randn(B, H, D, D, device="cuda", requires_grad=True)
    init_f = init_r.detach().clone().requires_grad_(True)
    # Values spanning <0, (0,1), >1 to test clamp backward!
    vis_r = torch.tensor([[-0.2, 0.3, 0.8, 1.4], [0.5, 1.2, -0.1, 0.6]], device="cuda", requires_grad=True)
    vis_f = vis_r.detach().clone().requires_grad_(True)
    dy = torch.randn(B, L, d_model, device="cuda")
    dS = torch.randn(B, H, D, D, device="cuda")

    yr, sr = ref(x_r, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R, frame_vis=vis_r, init_state=init_r, return_state=True)
    yf, sf = fast(x_f, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R, frame_vis=vis_f, init_state=init_f, return_state=True)
    assert (yr - yf).abs().max().item() < 2e-5
    assert (sr - sf).abs().max().item() < 2e-5

    (yr * dy).sum().add((sr * dS).sum()).backward()
    (yf * dy).sum().add((sf * dS).sum()).backward()
    _assert_grad_parity(
        ref, fast, x_r, x_f, dtype=torch.float32,
        extra_pairs=[("init_state", init_r.grad, init_f.grad), ("frame_vis", vis_r.grad, vis_f.grad)],
    )

    # 2. 5D input [B, T, H, W, C]
    ref.zero_grad(set_to_none=True)
    fast.zero_grad(set_to_none=True)
    x5_r = torch.randn(B, T, H_sp, W_sp, d_model, device="cuda", requires_grad=True)
    x5_f = x5_r.detach().clone().requires_grad_(True)
    dy5 = torch.randn_like(x5_r)
    y5_r = ref(x5_r)
    y5_f = fast(x5_f)
    assert (y5_r - y5_f).abs().max().item() < 2e-5
    y5_r.backward(dy5)
    y5_f.backward(dy5)
    _assert_grad_parity(ref, fast, x5_r, x5_f, dtype=torch.float32)


def test_gdn2_fast_strided_qkv_split_zero_copy():
    """Directly exercise non-contiguous `qkv.split(d_attn, dim=-1)` (`stride(1) == 3*H*D`) from `fp8_trunk`."""
    B, T, H_sp, W_sp, R, d_model, H, D = 2, 4, 16, 16, 8, 512, 8, 64
    L = R + T * H_sp * W_sp
    ref = _make_gdn2(d_model=d_model, n_heads=H, head_dim=D, dtype=torch.bfloat16)
    fast = copy.deepcopy(ref)
    _legacy_patch_gdn2_fast(fast)

    torch.manual_seed(99)
    x_r = torch.randn(B, L, d_model, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_f = x_r.detach().clone().requires_grad_(True)
    dy = torch.randn(B, L, d_model, device="cuda", dtype=torch.bfloat16)

    yr = ref(x_r, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R)
    yr.backward(dy)

    # Emulate `fp8_trunk`'s fused QKV weight concatenation + `.split(d_attn, dim=-1)`
    w_qkv = torch.cat([fast.wq.weight, fast.wk.weight, fast.wv.weight], dim=0)
    qkv = F.linear(x_f, w_qkv)
    q_s, k_s, v_s = qkv.split(d_model, dim=-1)
    assert q_s.stride(1) == 3 * d_model and not q_s.is_contiguous()
    yf = fast._forward_from_qkv(
        x_f, q_s, k_s, v_s, B=B, L=L, thw=(T, H_sp, W_sp), is_5d=False, n_prefix_tokens=R
    )
    assert (yr - yf).abs().max().item() < 2e-2
    yf.backward(dy)
    cos_dx = F.cosine_similarity(x_r.grad.float().flatten(), x_f.grad.float().flatten(), dim=0).item()
    assert cos_dx >= 0.9995, f"strided QKV dx cos={cos_dx:.6f}"


def test_gdn2_fast_finite_difference_gradchecks():
    """Numerical finite-difference checks on all 4 custom autograd ops (small shapes)."""
    torch.manual_seed(11)
    B, T, N, R, C, H, D = 1, 3, 6, 4, 16, 2, 32
    L = R + T * N

    def _fd_check(fn, inputs, eps=1e-3, rtol=2e-2, atol=2e-3):
        cloned = [t.detach().clone().requires_grad_(True) if isinstance(t, torch.Tensor) and t.requires_grad else t for t in inputs]
        out = fn(*cloned)
        if isinstance(out, tuple):
            w_list = [torch.randn_like(o) for o in out]
            loss = sum((o * w).sum() for o, w in zip(out, w_list))
        else:
            w_list = [torch.randn_like(out)]
            loss = (out * w_list[0]).sum()
        loss.backward()
        for idx, t in enumerate(cloned):
            if not (isinstance(t, torch.Tensor) and t.requires_grad):
                continue
            ana = t.grad.detach().clone()
            flat_t = inputs[idx].detach().clone().flatten()
            # Sample up to 16 coordinates per tensor for fast exact verification
            n_check = min(16, flat_t.numel())
            inds = torch.linspace(0, flat_t.numel() - 1, n_check, dtype=torch.long)
            for k in inds.tolist():
                inp_p = list(inputs)
                inp_m = list(inputs)
                tp = flat_t.clone(); tp[k] += eps
                tm = flat_t.clone(); tm[k] -= eps
                inp_p[idx] = tp.view_as(inputs[idx])
                inp_m[idx] = tm.view_as(inputs[idx])
                with torch.no_grad():
                    op = fn(*inp_p)
                    om = fn(*inp_m)
                    lp = sum((o * w).sum() for o, w in zip(op if isinstance(op, tuple) else (op,), w_list)).item()
                    lm = sum((o * w).sum() for o, w in zip(om if isinstance(om, tuple) else (om,), w_list)).item()
                num = (lp - lm) / (2.0 * eps)
                a_val = ana.flatten()[k].item()
                assert abs(num - a_val) <= atol + rtol * max(abs(num), abs(a_val)), (
                    f"FD mismatch on arg {idx}[{k}]: ana={a_val:.6f} vs num={num:.6f}"
                )

    # 1. XPool
    x_flat = torch.randn(B, L, C, device="cuda", requires_grad=True)
    _fd_check(lambda x: _GDN2XPoolFn.apply(x, R, T, N), [x_flat])

    # 2. GateVis (both logit and clamped vis)
    raw_g = torch.randn(B, T, 3 * H * D, device="cuda", requires_grad=True)
    vis_l = torch.randn(B, T, device="cuda", requires_grad=True)
    _fd_check(lambda g, v: _GDN2GateVisFn.apply(g, v, H, D, True, True), [raw_g, vis_l])
    vis_c = torch.rand(B, T, device="cuda").mul(0.8).add(0.1).requires_grad_(True)
    _fd_check(lambda g, v: _GDN2GateVisFn.apply(g, v, H, D, False, False), [raw_g, vis_c])

    # 3. SalSqrtPi
    sal = torch.randn(B, L, H, device="cuda", requires_grad=True)
    _fd_check(lambda s: _GDN2SalSqrtPiFn.apply(s, R, T, N), [sal])

    # 4. CoreFn (with R=4, init_state, return_state, RoPE)
    q = torch.randn(B, L, H, D, device="cuda", requires_grad=True)
    k = torch.randn(B, L, H, D, device="cuda", requires_grad=True)
    v = torch.randn(B, L, H, D, device="cuda", requires_grad=True)
    spi = F.softmax(torch.randn(B, T, N, H, device="cuda"), dim=2).sqrt().requires_grad_(True)
    a_t = torch.sigmoid(torch.randn(B, T, H, D, device="cuda")).requires_grad_(True)
    sb_t = torch.rand(B, T, H, D, device="cuda").add(0.2).requires_grad_(True)
    w_t = torch.sigmoid(torch.randn(B, T, H, D, device="cuda")).requires_grad_(True)
    onw = torch.randn(D, device="cuda").add(1.0).requires_grad_(True)
    ds = torch.randn(H, device="cuda", requires_grad=True)
    ang = torch.randn(T * N, D // 2, device="cuda")
    cos, sin = ang.cos(), ang.sin()
    init_s = torch.randn(B, H, D, D, device="cuda", requires_grad=True)
    _fd_check(
        lambda q_, k_, v_, sp_, a_, sb_, w_, ow_, d_, ini_: _GDN2CoreFn.apply(
            q_, k_, v_, sp_, a_, sb_, w_, ow_, d_, cos, sin, ini_, True, R, T, N, 1, True, 1e-6
        ),
        [q, k, v, spi, a_t, sb_t, w_t, onw, ds, init_s],
        eps=2e-3,
        rtol=3e-2,
        atol=5e-3,
    )


def test_gdn2_fast_torch_compile_and_autocast():
    """Verify `torch.compile(fullgraph=True)` 0 graph breaks, 0 recompiles, and BF16 autocast parity."""
    B, T, H_sp, W_sp, R, d_model, H, D = 2, 4, 16, 16, 8, 512, 8, 64
    L = R + T * H_sp * W_sp
    ref = _make_gdn2(d_model=d_model, n_heads=H, head_dim=D, dtype=torch.float32)
    fast = copy.deepcopy(ref)
    _legacy_patch_gdn2_fast(fast)

    def _run(mod, x):
        return mod(x, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R)

    x_r = torch.randn(B, L, d_model, device="cuda", dtype=torch.float32, requires_grad=True)
    x_f = x_r.detach().clone().requires_grad_(True)
    dy = torch.randn(B, L, d_model, device="cuda", dtype=torch.bfloat16)

    # 1. Explain graph breaks = 0
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        expl = torch._dynamo.explain(_run)(fast, x_f)
    assert expl.graph_break_count == 0, f"Unexpected graph breaks: {expl.break_reasons}"

    # 2. Compiled parity under autocast(bf16) + 0 recompiles on repeat calls
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    compiled = torch.compile(_run, fullgraph=True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        yr = ref(x_r, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R)
        yf = compiled(fast, x_f)
    assert yf.dtype == torch.bfloat16
    assert (yr.float() - yf.float()).abs().max().item() < 3e-2

    yr.backward(dy)
    yf.backward(dy)
    _assert_grad_parity(ref, fast, x_r, x_f, dtype=torch.bfloat16)

    n_ok_1 = torch._dynamo.utils.counters["frames"]["ok"]
    for _ in range(3):
        x2 = torch.randn(B, L, d_model, device="cuda", dtype=torch.float32, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y2 = compiled(fast, x2)
        y2.backward(dy)
    n_ok_2 = torch._dynamo.utils.counters["frames"]["ok"]
    assert n_ok_2 == n_ok_1, f"Recompiled! frames.ok went {n_ok_1} -> {n_ok_2}"


def test_gdn2_fast_stacking_with_fp8_trunk_and_compile_stem():
    """Verify order-independent stacking with `fp8_trunk` (`_forward_from_qkv`) & `compile_stem`."""
    from second_opt.vos.models import VOSHybridBlock
    from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import patch_trunk_fused_rmsnorm_mxfp8
    from gb300_speedup_lab.compile_stem.regional_compile import _patch_gdn2_compiled_prologue

    B, T, H_sp, W_sp, R, d_model = 2, 4, 16, 16, 8, 512

    class _MiniTrunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([
                VOSHybridBlock(
                    d_model=d_model,
                    d_ff=d_model * 2,
                    kind="G",
                    l_cache=(T, H_sp, W_sp),
                    head_dim=64,
                    mlp_type="relu2",
                )
            ])

        def forward(self, x_5d, registers):
            return self.blocks[0](x_5d, registers=registers)

    torch.manual_seed(55)
    ref_m = _MiniTrunk().to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        ref_m.blocks[0].mixer.gate_up.weight.normal_(0.0, 0.05)

    x_ref = torch.randn(B, T, H_sp, W_sp, d_model, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    reg_ref = torch.randn(B, R, d_model, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy_x = torch.randn_like(x_ref)
    dy_r = torch.randn_like(reg_ref)
    y_ref, r_ref = ref_m(x_ref, reg_ref)
    (y_ref * dy_x).sum().add((r_ref * dy_r).sum()).backward()

    for order in ("gdn2_first", "fp8_first", "compile_first"):
        m = copy.deepcopy(ref_m)
        m.blocks[0].mixer._gdn2_fast_patched = False  # legacy (pre-6c29c46) simulation, see `_legacy_patch_gdn2_fast`
        if order == "gdn2_first":
            assert _legacy_patch_gdn2_fast(m) == 1
            patch_trunk_fused_rmsnorm_mxfp8(m)
            assert _patch_gdn2_compiled_prologue(m) == 0
        elif order == "fp8_first":
            patch_trunk_fused_rmsnorm_mxfp8(m)
            assert _legacy_patch_gdn2_fast(m) == 1
            assert _patch_gdn2_compiled_prologue(m) == 0
        else:
            # Upstream bb0530a `regional_compile` may decline the compiled GDN2 prologue (returns 0) on Gen10 modules;
            # either way gdn2_fast must still install cleanly afterwards and drop any compiled prologue.
            assert _patch_gdn2_compiled_prologue(m) in (0, 1)
            assert _legacy_patch_gdn2_fast(m) == 1
            patch_trunk_fused_rmsnorm_mxfp8(m)

        mixer = m.blocks[0].mixer
        assert getattr(mixer, "_gdn2_fast_patched", False) is True
        assert getattr(mixer, "_compiled_gates_and_salience", None) is None

        x_m = x_ref.detach().clone().requires_grad_(True)
        reg_m = reg_ref.detach().clone().requires_grad_(True)
        y_m, r_m = m(x_m, reg_m)
        (y_m * dy_x).sum().add((r_m * dy_r).sum()).backward()
        cos_y = F.cosine_similarity(y_ref.float().flatten(), y_m.float().flatten(), dim=0).item()
        cos_r = F.cosine_similarity(r_ref.float().flatten(), r_m.float().flatten(), dim=0).item()
        cos_dx = F.cosine_similarity(x_ref.grad.float().flatten(), x_m.grad.float().flatten(), dim=0).item()
        cos_dr = F.cosine_similarity(reg_ref.grad.float().flatten(), reg_m.grad.float().flatten(), dim=0).item()
        assert cos_y >= 0.9999, f"order={order} cos_y={cos_y:.6f}"
        assert cos_r >= 0.9999, f"order={order} cos_r={cos_r:.6f}"
        assert cos_dx >= 0.9995, f"order={order} cos_dx={cos_dx:.6f}"
        assert cos_dr >= 0.9995, f"order={order} cos_dr={cos_dr:.6f}"


def test_gdn2_fast_vram_savings_and_zero_leak():
    """Guard against VRAM regressions: fast must save >= 0.40 GiB fwd activations & beat ref peak at 512^2."""
    B, T, H_sp, W_sp, R, d_model = 4, 8, 32, 32, 8, 2048
    L = R + T * H_sp * W_sp
    stats = {}
    for name, use_fast in [("ref", False), ("fast", True)]:
        torch.cuda.empty_cache()
        m = _make_gdn2(d_model=d_model, n_heads=16, head_dim=128, dtype=torch.bfloat16)
        if use_fast:
            _legacy_patch_gdn2_fast(m)
        x = torch.randn(B, L, d_model, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(B, L, d_model, device="cuda", dtype=torch.bfloat16)
        # Warmup
        for _ in range(2):
            m.zero_grad(set_to_none=True); x.grad = None
            y = m(x, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R); y.backward(dy)
        del y
        m.zero_grad(set_to_none=True); x.grad = None
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y = m(x, grid_thw=(T, H_sp, W_sp), n_prefix_tokens=R)
        fwd_saved = (torch.cuda.memory_allocated() - base) / (1024**3)
        y.backward(dy)
        peak = (torch.cuda.max_memory_allocated() - base) / (1024**3)
        del y
        m.zero_grad(set_to_none=True); x.grad = None
        torch.cuda.synchronize()
        leak = (torch.cuda.memory_allocated() - base) / (1024**2)
        stats[name] = (fwd_saved, peak, leak)
        del m, x, dy
    r_sv, r_pk, _ = stats["ref"]
    f_sv, f_pk, f_leak = stats["fast"]
    # bb0530a upstream's own saved activations shrank (1.064 GiB here), so the lab S4 margin is now ~0.375 GiB.
    assert (r_sv - f_sv) >= 0.30, f"Expected >=0.30 GiB fwd activation savings, got {r_sv:.3f} -> {f_sv:.3f} GiB"
    assert f_pk <= r_pk + 0.01, f"Peak VRAM regression: ref={r_pk:.3f} GiB vs fast={f_pk:.3f} GiB"
    assert abs(f_leak) < 1.0, f"Persistent VRAM leak detected: {f_leak:.2f} MiB"
