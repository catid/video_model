"""`#994` Gap A: delayed amax(dS) floor for the S15 cuDNN FP8 SDPA backward dS scale (`attention_3d.py`).

The cuDNN backward graph already reduces `amax(dS)` (uid 40). It used to go to a scratch sink and be thrown away, and
the FP8 dS scale came only from the heuristic `est_ds = 0.25 * amax(dO) * amax(V) * sm`. At trained QK sharpness
(`s ~ 1.3-2`) that heuristic underestimates `amax(dS)` by 1.3-1.9x, so the largest dS entries saturate at 448.

Now uid 40 is written into a per-ring delayed dS history. It is rotated at the start of each delayed backward, and
the scale uses `est_ds = max(heuristic, 1.25 * max(last 4 amax(dS)))`. In the live S15 path the heuristic also carries
`hr_do = 2.5`, so at s <= 4 it already sits above amax(dS) and the floor does not bind (a pure safety net).

Checks:
  1. The cuDNN amax(dS) lands in the dS ring and matches an FP32 reference `amax(P * (dP - D) * sm)`. History rotates.
  2. On the live heuristic (s = 1-4) outputs are unchanged with the floor on vs off: dK/dV bitwise, dQ by cosine,
     since cuDNN dQ is not bitwise run-to-run deterministic. With a forced-low heuristic (real saturation) the floor
     recovers the dQ/dK cosine.
  3. `reset_s15_amax_ring` clears the dS history. `torch.compile(fullgraph=True)` runs Step 0 -> 2 with 1 trace.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from second_opt.vos import attention_3d as a3d
from second_opt.vos.attention_3d import (
    create_s15_amax_ring,
    is_cudnn_fp8_sdpa_available,
    reset_s15_amax_ring,
    s15_fa3d_qkv_prep_fp8_sdpa,
    set_s15_ds_delayed_scale,
)

B, NH, D = 1, 8, 128
L = 8 + 8 * 32 * 32  # 8200 (static S15 training length)


def _require_fp8_sdpa() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dev = torch.device("cuda")
    if not is_cudnn_fp8_sdpa_available(dev):
        pytest.skip("cuDNN FP8 SDPA (Blackwell) required")
    return dev


def _inputs(dev: torch.device, s: float, seed: int = 994):
    g = torch.Generator(device=dev).manual_seed(seed)
    q = torch.randn((B, L, NH, D), device=dev, dtype=torch.bfloat16, generator=g)
    k = torch.randn((B, L, NH, D), device=dev, dtype=torch.bfloat16, generator=g)
    v = torch.randn((B, L, NH, D), device=dev, dtype=torch.bfloat16, generator=g)
    do = torch.randn((B, NH, L, D), device=dev, dtype=torch.bfloat16, generator=g)
    w = torch.full((D,), float(s), device=dev, dtype=torch.float32)  # QK-norm weight => coordinate scale s
    return q, k, v, do, w


def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6) * w


def _fp32_reference(q, k, v, do, w):
    qr, kr, vr = [t.detach().clone().float().requires_grad_(True) for t in (q, k, v)]
    qn = _rms(qr, w).transpose(1, 2)
    kn = _rms(kr, w).transpose(1, 2)
    o = F.scaled_dot_product_attention(qn, kn, vr.transpose(1, 2))
    o.backward(do.float())
    return qr.grad, kr.grad, vr.grad


def _ref_amax_ds(q, k, v, do, w) -> float:
    sm = 1.0 / math.sqrt(D)
    qn = _rms(q, w).transpose(1, 2)[0]  # [H, L, D]
    kn = _rms(k, w).transpose(1, 2)[0]
    vf = v.float().transpose(1, 2)[0]
    dof = do.float()[0]
    amax = 0.0
    for h in range(NH):
        p = torch.softmax((qn[h] @ kn[h].t()) * sm, dim=-1)
        dp = dof[h] @ vf[h].t()
        dd = (dp * p).sum(-1, keepdim=True)
        amax = max(amax, float(((p * (dp - dd)) * sm).abs().max().item()))
        del p, dp, dd
    return amax


def _s15_step(q, k, v, do, w, ring, ds_scale_coef: float = 0.25):
    qs, ks, vs = [t.clone().requires_grad_(True) for t in (q, k, v)]
    o = s15_fa3d_qkv_prep_fp8_sdpa(qs, ks, vs, q_norm_w=w, k_norm_w=w.clone(), amax_ring=ring, ds_scale_coef=ds_scale_coef)
    o.backward(do)
    torch.cuda.synchronize()
    return qs.grad.float(), ks.grad.float(), vs.grad.float()


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0).item()


def _run_mode(q, k, v, do, w, enabled: bool, steps: int = 3, ds_scale_coef: float = 0.25):
    prev = set_s15_ds_delayed_scale(enabled)
    try:
        ring = create_s15_amax_ring(q.device)
        outs = [_s15_step(q, k, v, do, w, ring, ds_scale_coef) for _ in range(steps)]
        ds_ring = a3d._S15_DS_RINGS.get(a3d._s15_ring_key(ring))
        ds_snapshot = ds_ring.clone() if ds_ring is not None else None
        return outs, ds_snapshot
    finally:
        set_s15_ds_delayed_scale(prev)


def test_cudnn_amax_ds_lands_in_ring_and_matches_reference() -> None:
    dev = _require_fp8_sdpa()
    q, k, v, do, w = _inputs(dev, 2.0)
    prev = set_s15_ds_delayed_scale(True)
    try:
        ring = create_s15_amax_ring(dev)
        key = a3d._s15_ring_key(ring)
        _s15_step(q, k, v, do, w, ring)  # step 0: seed (heuristic), cuDNN writes amax(dS) into slot 5
        ds = a3d._S15_DS_RINGS[key]
        amax0 = ds[5].view(torch.float32).item()
        ref = _ref_amax_ds(q, k, v, do, w)
        print(f"[dS amax] cuDNN={amax0:.4e} fp32-ref={ref:.4e} ratio={amax0 / ref:.3f}")
        assert amax0 > 0.0 and abs(amax0 / ref - 1.0) < 0.15
        _s15_step(q, k, v, do, w, ring)  # step 1: rotate -> history[0] = amax0, cur_max = amax0; writes new slot 5
        assert ds[0].item() == ds[4].item() and ds[4].view(torch.float32).item() == pytest.approx(amax0, rel=1e-6)
        assert ds[5].item() > 0
        reset_s15_amax_ring(ring)
        assert int(ds.abs().sum().item()) == 0, "reset_s15_amax_ring must clear the dS history"
    finally:
        set_s15_ds_delayed_scale(prev)


@pytest.mark.parametrize("s", [1.0, 1.64, 2.0, 4.0])
def test_ds_floor_is_noop_on_live_s15_heuristic(s: float) -> None:
    """With `hr_do = 2.5` the live heuristic already sits above amax(dS) for s <= 4: outputs must not change.

    cuDNN's dQ accumulation is not bitwise run-to-run deterministic (dK/dV are), so dQ is compared by cosine.
    """
    dev = _require_fp8_sdpa()
    q, k, v, do, w = _inputs(dev, s)
    dq_ref, dk_ref, dv_ref = _fp32_reference(q, k, v, do, w)
    on, ds_on = _run_mode(q, k, v, do, w, enabled=True)
    off, _ = _run_mode(q, k, v, do, w, enabled=False)
    hist = ds_on[4].view(torch.float32).item() if ds_on is not None else 0.0
    cq_on, cq_off = _cos(on[-1][0], dq_ref), _cos(off[-1][0], dq_ref)
    ck_on, ck_off = _cos(on[-1][1], dk_ref), _cos(off[-1][1], dk_ref)
    print(f"[s={s}] dQ cos on={cq_on:.6f} off={cq_off:.6f} | dK on={ck_on:.6f} off={ck_off:.6f} | amax(dS) hist={hist:.3e}")
    assert hist > 0.0
    for st in range(len(on)):
        assert torch.equal(on[st][2], off[st][2]), "dV does not depend on the dS scale"
        if s <= 2.0:
            assert torch.equal(on[st][1], off[st][1]), f"s={s} step {st}: floor must not bind (dK changed)"
        assert _cos(on[st][0], off[st][0]) > 0.99999
    assert abs(cq_on - cq_off) < 2e-5 and abs(ck_on - ck_off) < 2e-5


def test_ds_floor_rescues_saturating_heuristic() -> None:
    """Force the heuristic 5x low (`ds_scale_coef=0.05`) so dS really saturates: the floor must recover the gradient."""
    dev = _require_fp8_sdpa()
    q, k, v, do, w = _inputs(dev, 2.0)
    dq_ref, dk_ref, _ = _fp32_reference(q, k, v, do, w)
    on, _ = _run_mode(q, k, v, do, w, enabled=True, ds_scale_coef=0.05)
    off, _ = _run_mode(q, k, v, do, w, enabled=False, ds_scale_coef=0.05)
    base, _ = _run_mode(q, k, v, do, w, enabled=False, ds_scale_coef=0.25)
    c_on, c_off, c_base = (_cos(r[-1][0], dq_ref) for r in (on, off, base))
    k_on, k_off = _cos(on[-1][1], dk_ref), _cos(off[-1][1], dk_ref)
    print(f"[saturating] dQ cos: floor-on={c_on:.6f} floor-off={c_off:.6f} (unsaturated baseline {c_base:.6f}); "
          f"dK on={k_on:.6f} off={k_off:.6f}")
    assert c_on - c_off > 1e-3 and k_on - k_off > 1e-3, "floor should undo dS saturation"
    assert c_on > c_base - 2e-3
    # Seed step (no history yet) is identical either way (dK/dV are deterministic)
    assert torch.equal(on[0][1], off[0][1]) and torch.equal(on[0][2], off[0][2])


def test_ds_floor_compile_fullgraph_single_trace() -> None:
    dev = _require_fp8_sdpa()
    from torch._dynamo.testing import CompileCounter

    q, k, v, do, w = _inputs(dev, 2.0, seed=7)
    ring = create_s15_amax_ring(dev)
    cc = CompileCounter()

    def _fn(a, b, c):
        return s15_fa3d_qkv_prep_fp8_sdpa(a, b, c, q_norm_w=w, k_norm_w=wk, amax_ring=ring)

    wk = w.clone()
    c_fn = torch.compile(_fn, fullgraph=True, backend=cc)
    for _ in range(3):
        qa, ka, va = [t.clone().requires_grad_(True) for t in (q, k, v)]
        o = c_fn(qa, ka, va)
        o.backward(do)
        assert torch.isfinite(o).all() and torch.isfinite(qa.grad).all()
    assert cc.frame_count == 1
    ds = a3d._S15_DS_RINGS[a3d._s15_ring_key(ring)]
    assert ds[4].item() > 0, "compiled path must still fill the dS history"
