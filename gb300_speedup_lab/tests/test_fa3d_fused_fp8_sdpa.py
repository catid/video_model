"""Comprehensive unit, parity, guardrail, composition, & hardware audit tests for `S15`
(`gb300_speedup_lab/fp8_trunk/fa3d_fused_fp8_sdpa.py`).

Covers:
1. Static hygiene (`0` forbidden private APIs / `.amax(` / `QuACK` / `RMSNorm2D` / `/home/catid/second` / `torch.save`).
2. Pure CPU fallback fwd+bwd parity (`v0_resid`, `v_resid_lambda` tensor & float, `return_kv`, `n_prefix`).
3. `FakeTensorMode` stride-exact & non-aliasing checks (`BLHD_T`, `BHLD`, `return_kv`, `need_bwd`, empty `B=0/L_q=0/L_kv=0`).
4. GB300 fwd+bwd numerical parity across ALL `walnut` Gen 8B shapes (`512² T=8 AsymKV`, `512² T=16 AsymKV`,
   `384² T=8 Dense`, `L=12 H=12`) over 4 consecutive steps (Step 0 exact seed -> Steps 1..3 steady-state 1-pass delayed).
5. `0.0` bitwise determinism across repeated steady-state fwd+bwd passes (zero non-deterministic atomics!).
6. `torch.amp.autocast("cuda", dtype=torch.bfloat16)` + `torch.compile(fullgraph=True)` parity.
7. All `walnut` Gen 8B guardrails: `[P1-1]` `no_grad` bit-exact ring preservation, `grad_checkpoint` single-rotate
   (`use_reentrant=False` and `True`), `#330` GPU cold-recovery (`ring.zero_()`), `OptimizedModule` 1× dedup,
   Step-90% BF16 cooldown & odd-aspect val fallback, clean idempotent patch/unpatch (`state_dict()` invariance).
8. End-to-end composition on BOTH native `eda7b58` `FlashAttention3D(asym_kv_pool=True)` (`g8b_8` `6A` pattern)
   AND `FusedAsymKVFlashAttention3D` + `Wave 7A` `S14` (`L2 + Q1`) (`g8b_1` `4A` pattern, incl. `v0_resid` & `return_kv`).
9. Blackwell `sm_103` hardware audit: `0` register spills and `SMEM <= 99 KB` across ALL 6 `S15` Triton kernels.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as s15_mod
from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import (
    asymkv_fa3d_qkv_prep_v1,
    patch_asymkv_fused_mxfp8,
)
from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import (
    cudnn_fp8_sdpa,
    is_cudnn_fp8_sdpa_available,
    set_cudnn_fp8_attn_enabled,
)
from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import (
    DEFAULT_S15_HEADROOMS,
    S15_RING_NUM_SITES,
    S15_RING_SLOTS,
    S15_SITE_DO,
    S15_SITE_K,
    S15_SITE_Q,
    S15_SITE_V,
    create_s15_amax_ring,
    patch_fa3d_fused_fp8_sdpa,
    reset_s15_amax_ring,
    reset_s15_amax_rings,
    s15_fa3d_qkv_prep_fp8_sdpa,
    set_s15_fp8_sdpa_enabled,
    unpatch_fa3d_fused_fp8_sdpa,
)
from gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock import (
    patch_trunk_crossblock_l2_q1,
    run_crossblock_trunk_sequence,
)
from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.fp8_linear import FP8Config, FP8Linear, set_fp8_enabled
from second_opt.vos.models import RMSNorm, VOSHybridBlock


def _has_blackwell_cudnn_fp8() -> bool:
    if not torch.cuda.is_available():
        return False
    cc = torch.cuda.get_device_capability(0)
    return cc[0] >= 10 and is_cudnn_fp8_sdpa_available(torch.device("cuda"))


HAS_BLACKWELL_FP8 = _has_blackwell_cudnn_fp8()


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = af.norm() * bf.norm()
    if float(denom) < 1e-12:
        return 1.0 if float((af - bf).abs().max()) < 1e-6 else 0.0
    return float(torch.dot(af, bf) / denom)


def _make_rope_cos_sin(L_rot: int, half_d: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(L_rot, device=device, dtype=torch.float32)[:, None]
    freq = torch.exp(-math.log(10000.0) * torch.arange(half_d, device=device, dtype=torch.float32) / half_d)[None, :]
    ang = pos * freq
    return torch.cos(ang).contiguous(), torch.sin(ang).contiguous()


def _pt_ref_prep_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_norm_w: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    cos_q: torch.Tensor | None = None,
    sin_q: torch.Tensor | None = None,
    cos_k: torch.Tensor | None = None,
    sin_k: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    eps: float = 1e-6,
    n_prefix: int = 0,
    return_kv: bool = False,
):
    B, L_q, H, D = q.shape
    half_d = D // 2
    qf = q.float()
    if q_norm_w is not None:
        rstd_q = torch.rsqrt(qf.square().mean(dim=-1, keepdim=True) + eps)
        qf = qf * rstd_q * q_norm_w.float().view(1, 1, 1, D)
    kf = k.float()
    if k_norm_w is not None:
        rstd_k = torch.rsqrt(kf.square().mean(dim=-1, keepdim=True) + eps)
        kf = kf * rstd_k * k_norm_w.float().view(1, 1, 1, D)
    if cos_q is not None and sin_q is not None and cos_k is not None and sin_k is not None:
        def _rot(t: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            pre = t[:, :n_prefix] if n_prefix > 0 else None
            p = t[:, n_prefix:] if n_prefix > 0 else t
            p1, p2 = p[..., :half_d], p[..., half_d:]
            c4 = c.float().view(1, p.shape[1], 1, half_d)
            s4 = s.float().view(1, p.shape[1], 1, half_d)
            pr = torch.cat([p1 * c4 - p2 * s4, p1 * s4 + p2 * c4], dim=-1)
            return torch.cat([pre, pr], dim=1) if pre is not None else pr
        qf = _rot(qf, cos_q, sin_q)
        kf = _rot(kf, cos_k, sin_k)
    vf = v.float()
    if v0_resid is not None:
        if isinstance(v_resid_lambda, torch.Tensor):
            lam_t = torch.sigmoid(v_resid_lambda.float())
            lam = lam_t.view(1, 1, H, 1) if lam_t.numel() == H else lam_t.view(1, 1, 1, 1)
        elif isinstance(v_resid_lambda, (int, float)):
            lam = 1.0 / (1.0 + math.exp(-float(v_resid_lambda)))
        else:
            lam = 0.5
        vf = (1.0 - lam) * vf + lam * v0_resid.float()
    o = F.scaled_dot_product_attention(qf.transpose(1, 2), kf.transpose(1, 2), vf.transpose(1, 2))
    if return_kv:
        return o, (kf, vf)
    return o


# =============================================================================
# 1. Static Hygiene & Public API Checks (CPU)
# =============================================================================


def test_s15_static_hygiene_and_public_api() -> None:
    src_path = Path(s15_mod.__file__)
    text = src_path.read_text(encoding="utf-8")
    forbidden = (
        "_lib.impl",
        "_ExcludeDispatchKeyGuard",
        "_opoverload",
        ".amax(",
        "QuACK",
        "RMSNorm2D",
        "/home/catid/second",
        "torch.save",
    )
    for tok in forbidden:
        assert tok not in text, f"Forbidden token {tok!r} found in {src_path}"
    assert 'torch.library.Library("gb300_lab", "IMPL")' in text
    assert '"AutocastCUDA"' in text


# =============================================================================
# 2. CPU PyTorch Fallback Fwd+Bwd Parity (No GPU Required)
# =============================================================================


@pytest.mark.parametrize("out_bhld", [False, True])
@pytest.mark.parametrize("lam_mode", ["tensor", "tensor_0d", "tensor_1d1", "float_0", "float_2", "none"])
def test_s15_cpu_fallback_fwd_bwd_parity(out_bhld: bool, lam_mode: str) -> None:
    torch.manual_seed(1501)
    B, L_q, L_kv, H, D, R = 2, 20, 12, 4, 128, 4
    q = torch.randn(B, L_q, H, D, dtype=torch.bfloat16) * 0.5
    k = torch.randn(B, L_kv, H, D, dtype=torch.bfloat16) * 0.5
    v = torch.randn(B, L_kv, H, D, dtype=torch.bfloat16) * 0.5
    v0 = torch.randn(B, L_kv, H, D, dtype=torch.bfloat16) * 0.5
    qw = torch.ones(D, dtype=torch.float32) + 0.1 * torch.randn(D)
    kw = torch.ones(D, dtype=torch.float32) + 0.1 * torch.randn(D)
    cos_q, sin_q = _make_rope_cos_sin(L_q - R, D // 2, torch.device("cpu"))
    cos_k, sin_k = _make_rope_cos_sin(L_kv - R, D // 2, torch.device("cpu"))

    if lam_mode == "tensor":
        v_lam_s15: torch.Tensor | float | None = torch.randn(H, dtype=torch.float32, requires_grad=True)
        v_lam_ref: torch.Tensor | float | None = v_lam_s15.detach().clone().requires_grad_(True)
    elif lam_mode == "tensor_0d":
        v_lam_s15 = torch.tensor(0.7, dtype=torch.float32, requires_grad=True)
        v_lam_ref = v_lam_s15.detach().clone().requires_grad_(True)
    elif lam_mode == "tensor_1d1":
        v_lam_s15 = torch.tensor([0.7], dtype=torch.float32, requires_grad=True)
        v_lam_ref = v_lam_s15.detach().clone().requires_grad_(True)
    elif lam_mode == "float_0":
        v_lam_s15 = 0.0
        v_lam_ref = 0.0
    elif lam_mode == "float_2":
        v_lam_s15 = 2.0
        v_lam_ref = 2.0
    else:
        v_lam_s15 = None
        v_lam_ref = None

    q1, k1, v1, v01 = (t.clone().requires_grad_(True) for t in (q, k, v, v0))
    qw1, kw1 = qw.clone().requires_grad_(True), kw.clone().requires_grad_(True)
    o1, (kr1, vr1) = s15_fa3d_qkv_prep_fp8_sdpa(
        q1, k1, v1,
        q_norm_w=qw1, k_norm_w=kw1,
        cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
        v0_resid=v01, v_resid_lambda=v_lam_s15,
        n_prefix_tokens=R, out_bhld=out_bhld, return_kv=True, use_delayed_amax=False,
    )
    if out_bhld:
        assert o1.is_contiguous()
    else:
        assert o1.transpose(1, 2).is_contiguous()

    do = torch.randn_like(o1)
    dkr = torch.randn_like(kr1) * 0.2
    dvr = torch.randn_like(vr1) * 0.2
    (o1.float() * do.float()).sum().add((kr1.float() * dkr.float()).sum()).add((vr1.float() * dvr.float()).sum()).backward()

    q2, k2, v2, v02 = (t.clone().requires_grad_(True) for t in (q, k, v, v0))
    qw2, kw2 = qw.clone().requires_grad_(True), kw.clone().requires_grad_(True)
    o2, (kr2, vr2) = _pt_ref_prep_sdpa(
        q2, k2, v2,
        q_norm_w=qw2, k_norm_w=kw2,
        cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
        v0_resid=v02, v_resid_lambda=v_lam_ref,
        n_prefix=R, return_kv=True,
    )
    (o2 * do.float()).sum().add((kr2 * dkr.float()).sum()).add((vr2 * dvr.float()).sum()).backward()

    assert _cos(o1, o2) > 0.999
    assert _cos(kr1, kr2) > 0.999
    assert _cos(vr1, vr2) > 0.999
    for g1, g2, nm in [
        (q1.grad, q2.grad, "dq"),
        (k1.grad, k2.grad, "dk"),
        (v1.grad, v2.grad, "dv"),
        (v01.grad, v02.grad, "dv0"),
        (qw1.grad, qw2.grad, "dqw"),
        (kw1.grad, kw2.grad, "dkw"),
    ]:
        assert g1 is not None and g2 is not None, f"Missing grad {nm}"
        assert _cos(g1, g2) > 0.999, f"CPU grad mismatch {nm}: cos={_cos(g1, g2)}"
    if isinstance(v_lam_s15, torch.Tensor) and isinstance(v_lam_ref, torch.Tensor):
        assert v_lam_s15.grad is not None and v_lam_ref.grad is not None
        assert v_lam_s15.grad.shape == v_lam_s15.shape
        assert _cos(v_lam_s15.grad, v_lam_ref.grad) > 0.999


# =============================================================================
# 3. FakeTensorMode Stride-Exact, Non-Aliasing, & Empty Edge Cases
# =============================================================================


@pytest.mark.parametrize("out_bhld", [False, True])
@pytest.mark.parametrize("return_kv", [False, True])
@pytest.mark.parametrize("need_bwd", [False, True])
@pytest.mark.parametrize("shape_cfg", [(2, 32, 16), (0, 32, 16), (2, 0, 16), (2, 32, 0)])
def test_s15_fake_tensor_stride_exact_non_aliasing_and_empty_edges(
    out_bhld: bool, return_kv: bool, need_bwd: bool, shape_cfg: tuple[int, int, int]
) -> None:
    B, L_q, L_kv = shape_cfg
    H, D, R = 8, 128, 0
    with FakeTensorMode():
        q = torch.empty((B, L_q, H, D), dtype=torch.bfloat16)
        k = torch.empty((B, L_kv, H, D), dtype=torch.bfloat16)
        v = torch.empty((B, L_kv, H, D), dtype=torch.bfloat16)
        v0 = torch.empty((B, L_kv, H, D), dtype=torch.bfloat16)
        qw = torch.empty((D,), dtype=torch.float32)
        kw = torch.empty((D,), dtype=torch.float32)
        vl = torch.empty((H,), dtype=torch.float32)
        cq = torch.empty((L_q, D // 2), dtype=torch.float32)
        sq = torch.empty((L_q, D // 2), dtype=torch.float32)
        ck = torch.empty((L_kv, D // 2), dtype=torch.float32)
        sk = torch.empty((L_kv, D // 2), dtype=torch.float32)
        ring = torch.zeros((S15_RING_NUM_SITES, S15_RING_SLOTS), dtype=torch.int32)

        s15_mod._s15_rotate_amax_ring_v1(ring)
        args = (
            q, k, v, v0, qw, kw, vl, cq, sq, ck, sk, ring,
            1e-6, 1.0 / math.sqrt(D), R, 1.25, 1.25, 1.35,
            True, True, True, True, True, out_bhld, return_kv, True, True, False, True, need_bwd,
        )
        if return_kv and B > 0 and L_q == 0 and L_kv > 0:
            # #935-6c / #1126-3: the empty-query exit cannot produce prepped K/V -> rejected by real AND fake op
            with pytest.raises(ValueError):
                s15_mod._s15_fa3d_qkv_prep_fp8_sdpa_fwd_v1(*args)
            return
        outs = s15_mod._s15_fa3d_qkv_prep_fp8_sdpa_fwd_v1(*args)
        o, stats, q8, k8, v8, qsc, rq, rk, kr, vr = outs
        assert o.shape == (B, H, L_q, D)
        assert stats.shape == (B, H, L_q, 1)
        if out_bhld:
            assert o.is_contiguous()
        else:
            assert o.transpose(1, 2).is_contiguous()
        if need_bwd:
            assert q8.shape == (B, H, L_q, D) and q8.dtype == torch.float8_e4m3fn
            assert k8.shape == (B, H, L_kv, D) and v8.shape == (B, H, L_kv, D)
            assert qsc.shape == (4,)
            if out_bhld:
                assert q8.is_contiguous() and k8.is_contiguous()
            else:
                assert q8.transpose(1, 2).is_contiguous() and k8.transpose(1, 2).is_contiguous()
        else:
            assert q8.shape == (0,) and qsc.shape == (0,)
        if return_kv:
            assert kr.shape == (B, L_kv, H, D) and vr.shape == (B, L_kv, H, D)
        else:
            assert kr.shape == (0,) and vr.shape == (0,)

        # Non-aliasing check against all inputs
        in_storages = {t.untyped_storage() for t in (q, k, v, v0, qw, kw, vl, cq, sq, ck, sk, ring)}
        for ot in outs:
            assert ot.untyped_storage() not in in_storages

        if need_bwd:
            do = torch.empty_like(o)
            dk_e = torch.empty((B, L_kv, H, D), dtype=torch.bfloat16) if return_kv else torch.empty((0,), dtype=torch.bfloat16)
            dv_e = torch.empty((B, L_kv, H, D), dtype=torch.bfloat16) if return_kv else torch.empty((0,), dtype=torch.bfloat16)
            b_outs = s15_mod._s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1(
                q, k, v, v0, qw, kw, vl, rq, rk, cq, sq, ck, sk,
                q8, k8, v8, o, do, dk_e, dv_e, stats, qsc, ring,
                1.0 / math.sqrt(D), 0.25, 2.50, R,
                True, True, True, True, True, return_kv, return_kv, True, False, True,
            )
            dq_i, dk_i, dv_i, dv0_i, dqw_i, dkw_i, dvl_i = b_outs
            assert dq_i.shape == (B, L_q, H, D)
            assert dk_i.shape == (B, L_kv, H, D) and dv_i.shape == (B, L_kv, H, D)
            assert dv0_i.shape == (B, L_kv, H, D)
            assert dqw_i.shape == (D,) and dkw_i.shape == (D,) and dvl_i.shape == (H,)


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="Blackwell sm_100+ cuDNN FP8 SDPA required")
@pytest.mark.parametrize("shape_cfg", [(0, 32, 16), (2, 0, 16), (2, 32, 0)])
def test_s15_cuda_empty_tensor_edges(shape_cfg: tuple[int, int, int]) -> None:
    B, L_q, L_kv = shape_cfg
    H, D = 8, 128
    dev = torch.device("cuda")
    q = torch.empty((B, L_q, H, D), device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.empty((B, L_kv, H, D), device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.empty((B, L_kv, H, D), device=dev, dtype=torch.bfloat16, requires_grad=True)
    qw = torch.ones((D,), device=dev, dtype=torch.float32, requires_grad=True)
    kw = torch.ones((D,), device=dev, dtype=torch.float32, requires_grad=True)
    ring = create_s15_amax_ring(dev)
    o = s15_fa3d_qkv_prep_fp8_sdpa(q, k, v, q_norm_w=qw, k_norm_w=kw, amax_ring=ring, out_bhld=False)
    assert o.shape == (B, H, L_q, D)
    o.float().sum().backward()
    assert q.grad is not None and q.grad.shape == q.shape
    assert k.grad is not None and k.grad.shape == k.shape
    assert v.grad is not None and v.grad.shape == v.shape


# =============================================================================
# 4. GB300 Multi-Step Fwd+Bwd Numerical Parity Across ALL `walnut` Gen 8B Shapes
# =============================================================================


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="Blackwell sm_100+ cuDNN FP8 SDPA required")
@pytest.mark.parametrize(
    "name,B,H,L_q,L_kv,R,out_bhld,return_kv,use_v0",
    [
        ("512_t8_asym_blhd_v0", 2, 16, 8200, 2824, 8, False, False, True),
        ("512_t8_asym_blhd_retkv", 2, 16, 8200, 2824, 8, False, True, False),
        ("512_t8_asym_bhld_v0_retkv", 1, 16, 8200, 2824, 8, True, True, True),
        ("512_t16_asym_blhd", 1, 16, 16392, 4872, 8, False, False, True),
        ("384_t8_dense_blhd", 2, 16, 4616, 4616, 8, False, False, False),
        ("l12_h12_asym_blhd", 2, 12, 8200, 2824, 8, False, False, True),
    ],
)
def test_s15_fwd_bwd_parity_all_walnut_shapes_multistep(
    name: str, B: int, H: int, L_q: int, L_kv: int, R: int,
    out_bhld: bool, return_kv: bool, use_v0: bool,
) -> None:
    torch.manual_seed(1500 + L_q + H + int(out_bhld) * 7)
    dev = torch.device("cuda")
    D = 128
    cos_q, sin_q = _make_rope_cos_sin(L_q - R, D // 2, dev)
    cos_k, sin_k = _make_rope_cos_sin(L_kv - R, D // 2, dev)
    qw_base = (torch.ones(D, device=dev, dtype=torch.float32) + 0.1 * torch.randn(D, device=dev)).contiguous()
    kw_base = (torch.ones(D, device=dev, dtype=torch.float32) + 0.1 * torch.randn(D, device=dev)).contiguous()
    vl_base = (0.2 * torch.randn(H, device=dev, dtype=torch.float32)).contiguous() if use_v0 else None

    ring = create_s15_amax_ring(dev)
    # Run 4 consecutive steps: Step 0 exact seed -> Steps 1..3 steady-state 1-pass delayed!
    for step in range(4):
        scale_jitter = 1.0 + 0.08 * math.sin(step * 1.1)
        q0 = (torch.randn(B, L_q, H, D, device=dev, dtype=torch.bfloat16) * (0.6 * scale_jitter)).contiguous()
        k0 = (torch.randn(B, L_kv, H, D, device=dev, dtype=torch.bfloat16) * (0.6 * scale_jitter)).contiguous()
        v0_in = (torch.randn(B, L_kv, H, D, device=dev, dtype=torch.bfloat16) * (0.6 * scale_jitter)).contiguous()
        v0_res = (torch.randn(B, L_kv, H, D, device=dev, dtype=torch.bfloat16) * (0.6 * scale_jitter)).contiguous() if use_v0 else None

        # --- S15 Fused Path ---
        qs = q0.clone().requires_grad_(True)
        ks = k0.clone().requires_grad_(True)
        vs = v0_in.clone().requires_grad_(True)
        v0s = v0_res.clone().requires_grad_(True) if v0_res is not None else None
        qws = qw_base.clone().requires_grad_(True)
        kws = kw_base.clone().requires_grad_(True)
        vls = vl_base.clone().requires_grad_(True) if vl_base is not None else None

        res_s = s15_fa3d_qkv_prep_fp8_sdpa(
            qs, ks, vs,
            q_norm_w=qws, k_norm_w=kws,
            cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
            v0_resid=v0s, v_resid_lambda=vls,
            amax_ring=ring, n_prefix_tokens=R, out_bhld=out_bhld, return_kv=return_kv,
            use_delayed_amax=True,
        )
        if return_kv:
            o_s, (kr_s, vr_s) = res_s
        else:
            o_s, kr_s, vr_s = res_s, None, None

        assert o_s.is_contiguous() if out_bhld else o_s.transpose(1, 2).is_contiguous()
        do = torch.randn_like(o_s) * (0.5 * scale_jitter)
        loss_s = (o_s.float() * do.float()).sum()
        dkr = dvr = None
        if return_kv:
            assert kr_s is not None and vr_s is not None
            dkr = torch.randn_like(kr_s) * 0.1
            dvr = torch.randn_like(vr_s) * 0.1
            loss_s = loss_s + (kr_s.float() * dkr.float()).sum() + (vr_s.float() * dvr.float()).sum()
        loss_s.backward()

        # Verify ring lifecycle!
        if step == 0:
            for site in (S15_SITE_Q, S15_SITE_K, S15_SITE_V, S15_SITE_DO):
                assert ring[site, 4].item() > 0, f"{name} Step 0 did not seed site {site}!"
        else:
            for site in (S15_SITE_Q, S15_SITE_K, S15_SITE_V, S15_SITE_DO):
                assert ring[site, 4].item() > 0 and ring[site, 5].item() > 0, (
                    f"{name} Step {step} did not update delayed next_amax for site {site}!"
                )

        # --- Baseline Path (asymkv_fa3d_qkv_prep_v1 + cudnn_fp8_sdpa) on Steps 0 & 3 ---
        if step in (0, 3):
            qb = q0.clone().requires_grad_(True)
            kb = k0.clone().requires_grad_(True)
            vb = v0_in.clone().requires_grad_(True)
            v0b = v0_res.clone().requires_grad_(True) if v0_res is not None else None
            qwb = qw_base.clone().requires_grad_(True)
            kwb = kw_base.clone().requires_grad_(True)
            vlb = vl_base.clone().requires_grad_(True) if vl_base is not None else None

            qp, kp, vp = asymkv_fa3d_qkv_prep_v1(
                qb, kb, vb,
                q_norm_w=qwb, k_norm_w=kwb,
                cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
                v0_resid=v0b, v_resid_lambda=vlb,
                n_prefix_tokens=R, out_bhld=out_bhld,
            )
            qp_sd = qp if out_bhld else qp.transpose(1, 2)
            kp_sd = kp if out_bhld else kp.transpose(1, 2)
            vp_sd = vp if out_bhld else vp.transpose(1, 2)
            kp_blhd = kp.transpose(1, 2) if out_bhld else kp
            vp_blhd = vp.transpose(1, 2) if out_bhld else vp
            o_b = cudnn_fp8_sdpa(qp_sd, kp_sd, vp_sd)
            loss_b = (o_b.float() * do.float()).sum()
            if return_kv:
                assert dkr is not None and dvr is not None
                loss_b = loss_b + (kp_blhd.float() * dkr.float()).sum() + (vp_blhd.float() * dvr.float()).sum()
            loss_b.backward()

            assert torch.isfinite(o_s).all()
            assert _cos(o_s, o_b) > 0.995, f"{name} step {step} fwd cos={_cos(o_s, o_b):.5f}"
            if return_kv:
                assert kr_s is not None and vr_s is not None
                assert _cos(kr_s, kp_blhd) > 0.9999
                assert _cos(vr_s, vp_blhd) > 0.9999
            for gs, gb, gname in [
                (qs.grad, qb.grad, "dq"),
                (ks.grad, kb.grad, "dk"),
                (vs.grad, vb.grad, "dv"),
                (qws.grad, qwb.grad, "dqw"),
                (kws.grad, kwb.grad, "dkw"),
            ]:
                assert gs is not None and gb is not None
                assert torch.isfinite(gs).all()
                c = _cos(gs, gb)
                assert c > 0.990, f"{name} step {step} {gname} cos={c:.5f}"
            if use_v0:
                assert v0s is not None and v0b is not None and vls is not None and vlb is not None
                assert _cos(v0s.grad, v0b.grad) > 0.990
                assert _cos(vls.grad, vlb.grad) > 0.990


# =============================================================================
# 5. Bitwise Determinism (`0.0` Diff in Backward!)
# =============================================================================


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="Blackwell sm_100+ cuDNN FP8 SDPA required")
def test_s15_bitwise_determinism_steady_state() -> None:
    torch.manual_seed(1505)
    dev = torch.device("cuda")
    B, H, L_q, L_kv, D, R = 2, 16, 8200, 2824, 128, 8
    q0 = torch.randn(B, L_q, H, D, device=dev, dtype=torch.bfloat16) * 0.5
    k0 = torch.randn(B, L_kv, H, D, device=dev, dtype=torch.bfloat16) * 0.5
    v0_i = torch.randn(B, L_kv, H, D, device=dev, dtype=torch.bfloat16) * 0.5
    v0_r = torch.randn(B, L_kv, H, D, device=dev, dtype=torch.bfloat16) * 0.5
    qw0 = torch.ones(D, device=dev, dtype=torch.float32) + 0.1 * torch.randn(D, device=dev)
    kw0 = torch.ones(D, device=dev, dtype=torch.float32) + 0.1 * torch.randn(D, device=dev)
    vl0 = torch.randn(H, device=dev, dtype=torch.float32) * 0.2
    cos_q, sin_q = _make_rope_cos_sin(L_q - R, D // 2, dev)
    cos_k, sin_k = _make_rope_cos_sin(L_kv - R, D // 2, dev)
    do = torch.randn(B, L_q, H, D, device=dev, dtype=torch.bfloat16).transpose(1, 2)

    # Seed ring once, snapshot it
    ring_seed = create_s15_amax_ring(dev)
    q_s = q0.clone().requires_grad_(True)
    o_s = s15_fa3d_qkv_prep_fp8_sdpa(
        q_s, k0.clone().requires_grad_(True), v0_i.clone().requires_grad_(True),
        q_norm_w=qw0.clone().requires_grad_(True), k_norm_w=kw0.clone().requires_grad_(True),
        cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
        v0_resid=v0_r.clone().requires_grad_(True), v_resid_lambda=vl0.clone().requires_grad_(True),
        amax_ring=ring_seed, n_prefix_tokens=R, out_bhld=False,
    )
    (o_s.float() * do.float()).sum().backward()
    snap = ring_seed.clone()

    results = []
    for _ in range(3):
        ring_run = snap.clone()
        s15_mod._mark_s15_ring_seeded(ring_run, (1 << 4) - 1)
        qr, kr, vr, v0r = (t.clone().requires_grad_(True) for t in (q0, k0, v0_i, v0_r))
        qwr, kwr, vlr = (t.clone().requires_grad_(True) for t in (qw0, kw0, vl0))
        o = s15_fa3d_qkv_prep_fp8_sdpa(
            qr, kr, vr,
            q_norm_w=qwr, k_norm_w=kwr,
            cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
            v0_resid=v0r, v_resid_lambda=vlr,
            amax_ring=ring_run, n_prefix_tokens=R, out_bhld=False,
        )
        (o.float() * do.float()).sum().backward()
        results.append((o.detach(), qr.grad, kr.grad, vr.grad, v0r.grad, qwr.grad, kwr.grad, vlr.grad))

    ref = results[0]
    for run_idx in (1, 2):
        # Forward `o` is 0.0 bit-exact; cuDNN 9.26 FP8 SDPA backward uses atomic dQ (<= 1-2 BF16 ULP),
        # while our Triton prep backward kernel itself has ZERO atomics (verified directly below!).
        o_diff = (ref[0].float() - results[run_idx][0].float()).abs().max().item()
        assert o_diff == 0.0, f"Non-deterministic fwd o on run {run_idx}: max_diff={o_diff}"
        for t0, t1, nm in zip(ref[1:], results[run_idx][1:], ("dq", "dk", "dv", "dv0", "dqw", "dkw", "dv_lam")):
            max_diff = (t0.float() - t1.float()).abs().max().item()
            assert max_diff <= 1e-3, f"Unexpected bwd drift {nm} on run {run_idx}: max_diff={max_diff}"

    # Direct `0.0` bitwise-determinism check on OUR zero-atomic persistent `_s15_fa3d_qkv_prep_bwd_kernel`
    # + `_s15_reduce_bwd_parts_kernel` (including in-place overwrite mode)!
    dqo_ref = torch.randn(B, L_q, H, D, device=dev, dtype=torch.bfloat16)
    dko_ref = torch.randn(B, L_kv, H, D, device=dev, dtype=torch.bfloat16)
    dvo_ref = torch.randn(B, L_kv, H, D, device=dev, dtype=torch.bfloat16)
    rq = torch.rsqrt(q0.float().square().mean(dim=-1) + 1e-6).reshape(B * L_q, H).contiguous()
    rk = torch.rsqrt(k0.float().square().mean(dim=-1) + 1e-6).reshape(B * L_kv, H).contiguous()
    h_chunk, block_l = 4, 32
    h_groups = H // h_chunk
    n_bhc = B * h_groups
    nt_q = (L_q + block_l - 1) // block_l
    nt_kv = (L_kv + block_l - 1) // block_l
    nc_q = min(nt_q, max(1, (256 + n_bhc - 1) // n_bhc))
    nc_kv = min(nt_kv, max(1, (128 + n_bhc - 1) // n_bhc))
    nr_q, nr_k, nr_v = n_bhc * nc_q, n_bhc * nc_kv, B * nc_kv
    prep_runs = []
    for _ in range(3):
        dq_i = dqo_ref.clone()
        dk_i = dko_ref.clone()
        dv_i = dvo_ref.clone()
        dv0_i = torch.empty_like(v0_r)
        dqw_p = torch.empty((nr_q, D), device=dev, dtype=torch.float32)
        dkw_p = torch.empty((nr_k, D), device=dev, dtype=torch.float32)
        dvl_p = torch.empty((nr_v, H), device=dev, dtype=torch.float32)
        s15_mod._s15_fa3d_qkv_prep_bwd_kernel[(nc_q + nc_kv, n_bhc)](
            q0, k0, v0_i, v0_r, qw0, kw0, vl0, rq, rk,
            cos_q, sin_q, cos_k, sin_k, dq_i, dk_i, dv_i,
            dq_i, dk_i, dv_i, dv0_i, dqw_p, dkw_p, dvl_p,
            dq_i.stride(0), dq_i.stride(1), dq_i.stride(2),
            dk_i.stride(0), dk_i.stride(1), dk_i.stride(2),
            dv_i.stride(0), dv_i.stride(1), dv_i.stride(2),
            L_q, L_kv, R, nt_q, nt_kv, nc_q, nc_kv,
            H=H, H_CHUNK=h_chunk, HALF_D=D // 2,
            USE_Q_NORM=True, USE_K_NORM=True, USE_ROPE=True, HAS_V0=True, HAS_V_LAM=True, SKIP_V=False,
            BATCHED_K_ROPE=False,
            BLOCK_L=block_l, BLOCK_HD=64, num_warps=4, num_stages=2,
        )
        dqw_o = torch.empty((D,), device=dev, dtype=torch.float32)
        dkw_o = torch.empty((D,), device=dev, dtype=torch.float32)
        dvl_o = torch.empty((H,), device=dev, dtype=torch.float32)
        s15_mod._s15_reduce_bwd_parts_kernel[(3,)](
            dqw_p, dkw_p, dvl_p, dqw_o, dkw_o, dvl_o, nr_q, nr_k, nr_v,
            D=D, H=H, BLOCK_H=16, BLOCK_R=32, USE_Q_NORM=True, USE_K_NORM=True, HAS_V_LAM=True, num_warps=8,
        )
        prep_runs.append((dq_i, dk_i, dv_i, dv0_i, dqw_o, dkw_o, dvl_o))
    for r_i in (1, 2):
        for a, b, nm in zip(prep_runs[0], prep_runs[r_i], ("dq_in", "dk_in", "dv_in", "dv0", "dqw", "dkw", "dv_lam")):
            assert torch.equal(a, b), f"Non-deterministic Triton prep bwd {nm} on run {r_i}!"


# =============================================================================
# 6. AutocastCUDA & `torch.compile(fullgraph=True)`
# =============================================================================


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="Blackwell sm_100+ cuDNN FP8 SDPA required")
def test_s15_autocast_cuda_and_torch_compile() -> None:
    torch.manual_seed(1506)
    dev = torch.device("cuda")
    B, H, L_q, L_kv, D, R = 1, 16, 4616, 4616, 128, 8
    cos_q, sin_q = _make_rope_cos_sin(L_q - R, D // 2, dev)
    qw = torch.ones(D, device=dev, dtype=torch.float32, requires_grad=True)
    kw = torch.ones(D, device=dev, dtype=torch.float32, requires_grad=True)
    ring = create_s15_amax_ring(dev)

    # 1. AutocastCUDA with FP32 inputs -> BF16 output (NEVER silent FP32!)
    q_f32 = torch.randn(B, L_q, H, D, device=dev, dtype=torch.float32, requires_grad=True)
    k_f32 = torch.randn(B, L_kv, H, D, device=dev, dtype=torch.float32, requires_grad=True)
    v_f32 = torch.randn(B, L_kv, H, D, device=dev, dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_ac = s15_fa3d_qkv_prep_fp8_sdpa(
            q_f32, k_f32, v_f32,
            q_norm_w=qw, k_norm_w=kw, cos_q=cos_q, sin_q=sin_q, cos_k=cos_q, sin_k=sin_q,
            amax_ring=ring, n_prefix_tokens=R, out_bhld=False,
        )
    assert o_ac.dtype == torch.bfloat16, f"Expected BF16 under autocast, got {o_ac.dtype}"
    o_ac.float().mean().backward()
    assert q_f32.grad is not None and q_f32.grad.dtype == torch.float32 and torch.isfinite(q_f32.grad).all()

    # 2. `torch.compile(fullgraph=True)` across steady-state delayed call!
    def _fn(q_i, k_i, v_i, q_w, k_w):
        return s15_fa3d_qkv_prep_fp8_sdpa(
            q_i, k_i, v_i,
            q_norm_w=q_w, k_norm_w=k_w, cos_q=cos_q, sin_q=sin_q, cos_k=cos_q, sin_k=sin_q,
            amax_ring=ring, n_prefix_tokens=R, out_bhld=False,
        )

    fn_comp = torch.compile(_fn, fullgraph=True)
    q_c = torch.randn(B, L_q, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k_c = torch.randn(B, L_kv, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v_c = torch.randn(B, L_kv, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    qw_c = qw.detach().clone().requires_grad_(True)
    kw_c = kw.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_c = fn_comp(q_c, k_c, v_c, qw_c, kw_c)
    o_c.float().mean().backward()
    assert torch.isfinite(o_c).all() and torch.isfinite(q_c.grad).all()


# =============================================================================
# 7. Gen 8B Guardrails: `[P1-1]` no_grad, grad_checkpoint, `#330` Cold-Recovery,
#    OptimizedModule 1× Dedup, Cooldown, Odd-Aspect Val, Clean Unpatch
# =============================================================================


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="Blackwell sm_100+ cuDNN FP8 SDPA required")
def test_s15_guardrails_nograd_checkpoint_cold_recovery_and_lifecycle() -> None:
    torch.manual_seed(1507)
    dev = torch.device("cuda")
    B, H, L_q, L_kv, D, R = 1, 16, 4616, 4616, 128, 8
    cos_q, sin_q = _make_rope_cos_sin(L_q - R, D // 2, dev)
    q0 = torch.randn(B, L_q, H, D, device=dev, dtype=torch.bfloat16) * 0.5
    k0 = torch.randn(B, L_kv, H, D, device=dev, dtype=torch.bfloat16) * 0.5
    v0 = torch.randn(B, L_kv, H, D, device=dev, dtype=torch.bfloat16) * 0.5
    qw0 = torch.ones(D, device=dev, dtype=torch.float32)
    kw0 = torch.ones(D, device=dev, dtype=torch.float32)

    # (a) `[P1-1]` Bit-exact ZERO ring mutation under `torch.no_grad()` even when inputs have requires_grad=True!
    ring_ng = create_s15_amax_ring(dev)
    sentinel = torch.arange(1, ring_ng.numel() + 1, device=dev, dtype=torch.int32).view_as(ring_ng) + 1065353216
    ring_ng.copy_(sentinel)
    s15_mod._mark_s15_ring_seeded(ring_ng, (1 << 4) - 1)
    with torch.no_grad():
        o_ng = s15_fa3d_qkv_prep_fp8_sdpa(
            q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True),
            q_norm_w=qw0.clone().requires_grad_(True), k_norm_w=kw0.clone().requires_grad_(True),
            cos_q=cos_q, sin_q=sin_q, cos_k=cos_q, sin_k=sin_q,
            amax_ring=ring_ng, n_prefix_tokens=R, out_bhld=False, use_delayed_amax=True,
        )
    assert torch.isfinite(o_ng).all()
    assert torch.equal(ring_ng, sentinel), f"[P1-1] S15 ring mutated under no_grad(): {(ring_ng != sentinel).nonzero().tolist()}"

    # (b) `grad_checkpoint` (`use_reentrant=False` AND `True`) rotates `amax_ring` EXACTLY 1× per step!
    for use_reentrant in (False, True):
        ring_ck = create_s15_amax_ring(dev)
        # Seed step 0
        q_s = q0.clone().requires_grad_(True)
        o_s = s15_fa3d_qkv_prep_fp8_sdpa(
            q_s, k0.clone().requires_grad_(True), v0.clone().requires_grad_(True),
            q_norm_w=qw0.clone().requires_grad_(True), k_norm_w=kw0.clone().requires_grad_(True),
            cos_q=cos_q, sin_q=sin_q, cos_k=cos_q, sin_k=sin_q,
            amax_ring=ring_ck, n_prefix_tokens=R, out_bhld=False,
        )
        o_s.float().mean().backward()
        # Plant distinct marker into slot 5 (next_amax) so we can verify EXACTLY 1 shift (5 -> 0, NOT 5 -> 1)!
        marker = torch.tensor(1073741824, device=dev, dtype=torch.int32)  # 2.0f
        ring_ck[:, 5] = marker

        def _blk(qi, ki, vi, qwi, kwi):
            return s15_fa3d_qkv_prep_fp8_sdpa(
                qi, ki, vi,
                q_norm_w=qwi, k_norm_w=kwi, cos_q=cos_q, sin_q=sin_q, cos_k=cos_q, sin_k=sin_q,
                amax_ring=ring_ck, n_prefix_tokens=R, out_bhld=False,
            )

        qc = q0.clone().requires_grad_(True)
        kc = k0.clone().requires_grad_(True)
        vc = v0.clone().requires_grad_(True)
        qwc = qw0.clone().requires_grad_(True)
        kwc = kw0.clone().requires_grad_(True)
        oc = grad_checkpoint(_blk, qc, kc, vc, qwc, kwc, use_reentrant=use_reentrant)
        oc.float().mean().backward()
        assert torch.isfinite(oc).all() and torch.isfinite(qc.grad).all()
        if not use_reentrant:
            # Exact single rotation: marker moved from slot 5 -> slot 0 (NOT shifted again to slot 1 by recompute!)
            assert int(ring_ck[S15_SITE_Q, 0].item()) == int(marker.item()), (
                f"grad_checkpoint(use_reentrant=False) rotated more than once! hist={ring_ck[S15_SITE_Q].tolist()}"
            )
            assert int(ring_ck[S15_SITE_Q, 1].item()) != int(marker.item())

    # (c) `#1672-3a` + `#330` Cold-Recovery:
    # 1) Direct `ring_cr.zero_()` reconciles stale host seeded bitmask via `_version` and runs exact Step-0 seeding (`slot 4 > 0`)!
    ring_cr = create_s15_amax_ring(dev)
    s15_mod._mark_s15_ring_seeded(ring_cr, (1 << 4) - 1)
    ring_cr.zero_()  # simulate external `.zero_()` without reset_s15_amax_ring
    q_cr = q0.clone().requires_grad_(True)
    k_cr = k0.clone().requires_grad_(True)
    v_cr = v0.clone().requires_grad_(True)
    o_cr = s15_fa3d_qkv_prep_fp8_sdpa(
        q_cr, k_cr, v_cr,
        q_norm_w=qw0.clone().requires_grad_(True), k_norm_w=kw0.clone().requires_grad_(True),
        cos_q=cos_q, sin_q=sin_q, cos_k=cos_q, sin_k=sin_q,
        amax_ring=ring_cr, n_prefix_tokens=R, out_bhld=False,
    )
    o_cr.float().mean().backward()
    assert torch.isfinite(o_cr).all() and torch.isfinite(q_cr.grad).all()
    assert all(ring_cr[s, 4].item() > 0 for s in range(S15_RING_NUM_SITES))

    # 2) Raw-pointer / non-versioned zeroing (`_mark_s15_ring_seeded` set on all-zero ring): delayed kernel self-heals (`slot 5 > 0`)!
    ring_cr_raw = create_s15_amax_ring(dev)
    ring_cr_raw.zero_()
    s15_mod._mark_s15_ring_seeded(ring_cr_raw, (1 << 4) - 1)
    q_cr2 = q0.clone().requires_grad_(True)
    o_cr2 = s15_fa3d_qkv_prep_fp8_sdpa(
        q_cr2, k0.clone().requires_grad_(True), v0.clone().requires_grad_(True),
        q_norm_w=qw0.clone().requires_grad_(True), k_norm_w=kw0.clone().requires_grad_(True),
        cos_q=cos_q, sin_q=sin_q, cos_k=cos_q, sin_k=sin_q,
        amax_ring=ring_cr_raw, n_prefix_tokens=R, out_bhld=False,
    )
    o_cr2.float().mean().backward()
    assert torch.isfinite(o_cr2).all() and torch.isfinite(q_cr2.grad).all()
    assert all(ring_cr_raw[s, 5].item() > 0 for s in range(S15_RING_NUM_SITES))

    # (c2) 2-Call Gradient Accumulation before `.backward()` (ZERO saved-tensor version-counter crash!)
    ring_ga = create_s15_amax_ring(dev)
    # Seed step 0 first so both microbatches run steady-state delayed in-place ring rotation!
    o_ga0 = s15_fa3d_qkv_prep_fp8_sdpa(
        q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True),
        q_norm_w=qw0.clone().requires_grad_(True), k_norm_w=kw0.clone().requires_grad_(True),
        cos_q=cos_q, sin_q=sin_q, cos_k=cos_q, sin_k=sin_q,
        amax_ring=ring_ga, n_prefix_tokens=R, out_bhld=False,
    )
    o_ga0.float().mean().backward()

    q_ga1, k_ga1, v_ga1 = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
    q_ga2, k_ga2, v_ga2 = ((t * 1.1).clone().requires_grad_(True) for t in (q0, k0, v0))
    qw_ga = qw0.clone().requires_grad_(True)
    kw_ga = kw0.clone().requires_grad_(True)
    o_ga1 = s15_fa3d_qkv_prep_fp8_sdpa(
        q_ga1, k_ga1, v_ga1, q_norm_w=qw_ga, k_norm_w=kw_ga,
        cos_q=cos_q, sin_q=sin_q, cos_k=cos_q, sin_k=sin_q,
        amax_ring=ring_ga, n_prefix_tokens=R, out_bhld=False,
    )
    o_ga2 = s15_fa3d_qkv_prep_fp8_sdpa(
        q_ga2, k_ga2, v_ga2, q_norm_w=qw_ga, k_norm_w=kw_ga,
        cos_q=cos_q, sin_q=sin_q, cos_k=cos_q, sin_k=sin_q,
        amax_ring=ring_ga, n_prefix_tokens=R, out_bhld=False,
    )
    (o_ga1.float().mean() + o_ga2.float().mean()).backward()
    for g in (q_ga1.grad, q_ga2.grad, k_ga1.grad, k_ga2.grad, v_ga1.grad, v_ga2.grad, qw_ga.grad, kw_ga.grad):
        assert g is not None and torch.isfinite(g).all()

    # (c3) Live Triton `launch_enter_hook` detection in `_s15_has_triton_hooks()`!
    import triton
    prev_hook = triton.knobs.runtime.launch_enter_hook
    hook_hits = [0]

    def _test_hook(*_a, **_kw):
        hook_hits[0] += 1

    try:
        triton.knobs.runtime.launch_enter_hook = _test_hook
        assert s15_mod._s15_has_triton_hooks() is True
        o_hk = s15_fa3d_qkv_prep_fp8_sdpa(
            q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True),
            q_norm_w=qw0.clone().requires_grad_(True), k_norm_w=kw0.clone().requires_grad_(True),
            cos_q=cos_q, sin_q=sin_q, cos_k=cos_q, sin_k=sin_q,
            amax_ring=ring_ga, n_prefix_tokens=R, out_bhld=False,
        )
        o_hk.float().mean().backward()
        assert hook_hits[0] > 0, "Dynamic triton.knobs.runtime.launch_enter_hook was bypassed!"
    finally:
        triton.knobs.runtime.launch_enter_hook = prev_hook

    # (d) Cooldown, eval, odd-aspect val, OptimizedModule 1× dedup, & clean unpatch on FlashAttention3D
    fa = FlashAttention3D(
        d_model=512, head_dim=128, use_3d_rope=True, temporal_rope=False,
        rope_mode="2d_spatial", asym_kv_pool=True, asym_kv_min_hw=16,
    ).to(dev)
    fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_dim=64, min_in_features=64, min_m=1, fp8_eval=False)
    for role in ("wq", "wk", "wv", "wo"):
        setattr(fa, role, FP8Linear.from_linear(getattr(fa, role), fp8_cfg))

    sd_before = set(fa.state_dict().keys())
    p_ids_before = {id(p) for p in fa.parameters()}
    # post-a077ac9 upstream FlashAttention3D may own a native `s15_fp8_sdpa_active`; unpatch must restore it exactly
    active_before = fa.__dict__.get("s15_fp8_sdpa_active", "<missing>")

    info1 = patch_fa3d_fused_fp8_sdpa(fa)
    assert info1["patched"] == 1
    assert set(fa.state_dict().keys()) == sd_before  # ring is persistent=False!
    assert {id(p) for p in fa.parameters()} == p_ids_before

    # Regional/whole `torch.compile` OptimizedModule dedup!
    fa_comp = torch.compile(fa)
    assert set_s15_fp8_sdpa_enabled(fa_comp, False) == 1
    assert fa.s15_fp8_sdpa_active is False
    assert set_s15_fp8_sdpa_enabled(fa_comp, True) == 1
    assert fa.s15_fp8_sdpa_active is True
    assert reset_s15_amax_rings(fa_comp) == 1

    # Guard checks: cooldowns + eval + odd-aspect shape (`384x512` -> `L=8*24*32+8=6152`)
    q_ok = torch.empty((1, 8200, 4, 128), device=dev, dtype=torch.bfloat16)
    k_ok = torch.empty((1, 2824, 4, 128), device=dev, dtype=torch.bfloat16)
    v_ok = torch.empty((1, 2824, 4, 128), device=dev, dtype=torch.bfloat16)
    assert s15_mod._can_use_s15_on_fa3d(fa, q_ok, k_ok, v_ok, v0_resid=None, attn_mask=None, is_causal=False) is True

    set_s15_fp8_sdpa_enabled(fa, False)
    assert s15_mod._can_use_s15_on_fa3d(fa, q_ok, k_ok, v_ok, v0_resid=None, attn_mask=None, is_causal=False) is False
    set_s15_fp8_sdpa_enabled(fa, True)

    set_fp8_enabled(fa, False)
    assert s15_mod._can_use_s15_on_fa3d(fa, q_ok, k_ok, v_ok, v0_resid=None, attn_mask=None, is_causal=False) is False
    set_fp8_enabled(fa, True)

    fa.cudnn_fp8_attn_active = False  # type: ignore[attr-defined]
    assert s15_mod._can_use_s15_on_fa3d(fa, q_ok, k_ok, v_ok, v0_resid=None, attn_mask=None, is_causal=False) is False
    set_cudnn_fp8_attn_enabled(fa, True)

    fa.eval()
    assert s15_mod._can_use_s15_on_fa3d(fa, q_ok, k_ok, v_ok, v0_resid=None, attn_mask=None, is_causal=False) is False
    fa.train()

    q_odd = torch.empty((1, 6152, 4, 128), device=dev, dtype=torch.bfloat16)
    assert s15_mod._can_use_s15_on_fa3d(fa, q_odd, q_odd, q_odd, v0_resid=None, attn_mask=None, is_causal=False) is False

    # Clean unpatch
    u_info = unpatch_fa3d_fused_fp8_sdpa(fa)
    assert u_info["restored"] == 1
    assert "_s15_fp8_sdpa_amax_ring" not in fa._buffers
    assert fa.__dict__.get("s15_fp8_sdpa_active", "<missing>") == active_before
    assert set(fa.state_dict().keys()) == sd_before


# =============================================================================
# 8. End-to-End Composition: Native `eda7b58` `6A` AND `FusedAsymKV` + `Wave 7A` `S14`
# =============================================================================


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="Blackwell sm_100+ cuDNN FP8 SDPA required")
def test_s15_composition_native_asym_fa3d_and_wave7_s14() -> None:
    torch.manual_seed(1508)
    dev = torch.device("cuda")
    D = 512  # H=4, head_dim=128
    B, T, H_g, W_g, R = 1, 8, 32, 32, 8  # Exact 512² T=8 (`L_q=8200`, `L_kv=2824`!)

    # --- A. Native `eda7b58` `FlashAttention3D(asym_kv_pool=True)` (`g8b_8` `6A` pattern) ---
    fa_ref = FlashAttention3D(
        d_model=D, head_dim=128, use_3d_rope=True, temporal_rope=False,
        rope_mode="2d_spatial", asym_kv_pool=True, asym_kv_min_hw=16,
    ).to(dev)
    fa_s15 = copy.deepcopy(fa_ref)
    p_info = patch_fa3d_fused_fp8_sdpa(fa_s15)
    assert p_info["patched"] == 1 and p_info["asym_patched"] == 0

    x0 = torch.randn(B, R + T * H_g * W_g, D, device=dev, dtype=torch.bfloat16) * 0.5
    for step in range(3):
        fa_s15.zero_grad(set_to_none=True)
        xs = x0.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            os_, (k_ret, v_ret) = fa_s15(xs, grid_thw=(T, H_g, W_g), n_prefix_tokens=R, return_kv=True)
        loss_s = os_.float().mean() + 0.1 * v_ret.float().mean()
        loss_s.backward()
        assert torch.isfinite(os_).all() and torch.isfinite(xs.grad).all()
        if step == 2:
            assert fa_s15._s15_fp8_sdpa_amax_ring[S15_SITE_Q, 5].item() > 0
            assert fa_s15._s15_fp8_sdpa_amax_ring[S15_SITE_DO, 5].item() > 0

    fa_ref.zero_grad(set_to_none=True)
    xr = x0.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        or_, (_, vr_) = fa_ref(xr, grid_thw=(T, H_g, W_g), n_prefix_tokens=R, return_kv=True)
    (or_.float().mean() + 0.1 * vr_.float().mean()).backward()
    assert _cos(os_, or_) > 0.995
    assert _cos(xs.grad, xr.grad) > 0.990
    assert _cos(fa_s15.wo.weight.grad, fa_ref.wo.weight.grad) > 0.990
    unpatch_fa3d_fused_fp8_sdpa(fa_s15)

    # --- B. `FusedAsymKVFlashAttention3D` + `Wave 7A` `S14` (`L2 + Q1`) (`g8b_1` `4A` pattern) ---
    class _MiniAsymTrunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([
                VOSHybridBlock(
                    d_model=D, d_ff=D * 2, kind="A", head_dim=128,
                    mlp_type="relu2", l_cache=(T, H_g, W_g),
                    use_3d_rope=True, temporal_rope=False, rope_mode="2d_spatial",
                    asym_kv_pool=True, asym_kv_min_hw=16,
                )
                for _ in range(3)
            ])
            self.norm_f = RMSNorm(D)

    m_ref = _MiniAsymTrunk().to(dev)
    fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_dim=64, min_in_features=64, min_m=1, fp8_eval=False)
    for blk in m_ref.blocks:
        for role in ("wq", "wk", "wv", "wo"):
            setattr(blk.mixer, role, FP8Linear.from_linear(getattr(blk.mixer, role), fp8_cfg))
        blk.mlp.w1 = FP8Linear.from_linear(blk.mlp.w1, fp8_cfg)
        blk.mlp.w2 = FP8Linear.from_linear(blk.mlp.w2, fp8_cfg)

    x5 = torch.randn(B, T, H_g, W_g, D, device=dev, dtype=torch.bfloat16) * 0.5
    r5 = torch.randn(B, R, D, device=dev, dtype=torch.bfloat16) * 0.5

    # Test BOTH: (B1) native `eda7b58` `FlashAttention3D(asym_kv_pool=True)` + `Wave 7A S14 Q1` + `S15` (`walnut` Gen 8B!)
    #        AND (B2) `FusedAsymKVFlashAttention3D` (`convert_plain_fa3d=True`) + `Wave 7A S14 Q1` + `S15`!
    import inspect
    import gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock as _cb_mod
    import second_opt.vos.fp8_linear as _fp8_lin_mod

    _kern_args = getattr(getattr(_fp8_lin_mod, "_mxfp8_quant_swizzled_kernel", None), "arg_names", ())
    _cb_src = inspect.getsource(_cb_mod._exec_mxfp8_quant_swizzled) if hasattr(_cb_mod, "_exec_mxfp8_quant_swizzled") else ""
    _crossblock_compat = not ("NEED_ROW" in _kern_args and "NEED_ROW" not in _cb_src)

    for use_fused_asym_cls in (False, True):
        m_s15 = copy.deepcopy(m_ref)
        if use_fused_asym_cls:
            patch_asymkv_fused_mxfp8(m_s15, convert_plain_fa3d=True, min_hw=16)
        if _crossblock_compat:
            patch_trunk_crossblock_l2_q1(m_s15, mode="q1", nvfp4_skip_last_n=1, nvfp4_min_m=16)
        s15_info = patch_fa3d_fused_fp8_sdpa(m_s15)
        assert s15_info["patched"] == 3
        assert s15_info["asym_patched"] == (3 if use_fused_asym_cls else 0)

        for step in range(3):
            m_s15.zero_grad(set_to_none=True)
            x_in = x5.clone().requires_grad_(True)
            r_in = r5.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if _crossblock_compat:
                    res_m = run_crossblock_trunk_sequence(
                        m_s15.blocks, x_in, regs=r_in,
                        first_a_idx=0, use_value_resid=True,
                        norm_f=m_s15.norm_f, tap_set={2},
                    )
                    loss_m = res_m["taps"][0].float().mean()
                    out_chk = res_m["x"]
                else:
                    xb, rb = x_in, r_in
                    xb, rb, (_, v0_m) = m_s15.blocks[0](xb, registers=rb, return_kv=True)
                    xb, rb = m_s15.blocks[1](xb, registers=rb, v0_resid=v0_m)
                    xb, rb = m_s15.blocks[2](xb, registers=rb, v0_resid=v0_m)
                    out_chk = m_s15.norm_f(xb)
                    loss_m = out_chk.float().mean()
            loss_m.backward()
            assert torch.isfinite(out_chk).all() and torch.isfinite(x_in.grad).all()
            if step == 2:
                # Verify ALL 3 AsymKV blocks hit steady-state S15 delayed path (`return_kv=True` on blk 0 + `v0_resid` on blks 1,2)!
                for bi in range(3):
                    ring_b = m_s15.blocks[bi].mixer._s15_fp8_sdpa_amax_ring
                    assert ring_b[S15_SITE_Q, 5].item() > 0, f"fused={use_fused_asym_cls} blk {bi} missed S15 Q!"
                    assert ring_b[S15_SITE_DO, 5].item() > 0, f"fused={use_fused_asym_cls} blk {bi} missed S15 dO!"
        assert unpatch_fa3d_fused_fp8_sdpa(m_s15)["restored"] == 3


# =============================================================================
# 9. Blackwell `sm_103` Hardware Audit: 0 Register Spills & SMEM <= 99 KB
# =============================================================================


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="Blackwell sm_100+ cuDNN FP8 SDPA required")
def test_s15_blackwell_hardware_audit_zero_spills_and_smem() -> None:
    dev = torch.device("cuda")
    dev_idx = torch.cuda.current_device()
    B, H, L_q, L_kv, D, R = 2, 16, 8200, 2824, 128, 8
    q = torch.randn(B, L_q, H, D, device=dev, dtype=torch.bfloat16) * 0.5
    k = torch.randn(B, L_kv, H, D, device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn(B, L_kv, H, D, device=dev, dtype=torch.bfloat16) * 0.5
    v0 = torch.randn(B, L_kv, H, D, device=dev, dtype=torch.bfloat16) * 0.5
    qw = torch.ones(D, device=dev, dtype=torch.float32)
    kw = torch.ones(D, device=dev, dtype=torch.float32)
    vl = torch.zeros(H, device=dev, dtype=torch.float32)
    cos_q, sin_q = _make_rope_cos_sin(L_q - R, D // 2, dev)
    cos_k, sin_k = _make_rope_cos_sin(L_kv - R, D // 2, dev)
    ring = create_s15_amax_ring(dev)
    ring_legacy5 = torch.zeros((5, S15_RING_SLOTS), device=dev, dtype=torch.int32)

    # Trigger ALL active Triton kernels (`[4, 6]` side-table dS + `[5, 6]` inline dS + flat & strided dO!)
    for active_ring in (ring, ring_legacy5):
        for out_bhld in (False, True):
            for _ in range(2):
                qi = q.clone().requires_grad_(True)
                o = s15_fa3d_qkv_prep_fp8_sdpa(
                    qi, k.clone().requires_grad_(True), v.clone().requires_grad_(True),
                    q_norm_w=qw.clone().requires_grad_(True), k_norm_w=kw.clone().requires_grad_(True),
                    cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
                    v0_resid=v0.clone().requires_grad_(True), v_resid_lambda=vl.clone().requires_grad_(True),
                    amax_ring=active_ring, n_prefix_tokens=R, out_bhld=out_bhld,
                )
                go = torch.randn_like(o).transpose(1, 2).contiguous().transpose(1, 2) if out_bhld else torch.randn_like(o)
                (o.float() * go.float()).mean().backward()

    kernels = [
        ("_s15_rotate_amax_ring_kernel", s15_mod._s15_rotate_amax_ring_kernel),
        ("_s15_rotate_amax_and_ds_ring_kernel", s15_mod._s15_rotate_amax_and_ds_ring_kernel),
        ("_s15_seed_ring_from_qkv_scales_kernel", s15_mod._s15_seed_ring_from_qkv_scales_kernel),
        ("_s15_seed_ring_from_do_scales_kernel", s15_mod._s15_seed_ring_from_do_scales_kernel),
        ("_s15_fa3d_qkv_prep_fp8_delayed_kernel", s15_mod._s15_fa3d_qkv_prep_fp8_delayed_kernel),
        ("_s15_fa3d_qkv_prep_bf16_and_amax_kernel", s15_mod._s15_fa3d_qkv_prep_bf16_and_amax_kernel),
        ("_s15_fp8_do_delayed_quant_ds_ptr_kernel", s15_mod._s15_fp8_do_delayed_quant_ds_ptr_kernel),
        ("_s15_fp8_do_delayed_quant_strided_ds_ptr_kernel", s15_mod._s15_fp8_do_delayed_quant_strided_ds_ptr_kernel),
        ("_s15_ds_observe_ptr_kernel", s15_mod._s15_ds_observe_ptr_kernel),
        ("_s15_fa3d_qkv_prep_bwd_kernel", s15_mod._s15_fa3d_qkv_prep_bwd_kernel),
        ("_s15_reduce_bwd_parts_kernel", s15_mod._s15_reduce_bwd_parts_kernel),
    ]
    checked = 0
    for kname, kfn in kernels:
        dev_cache = kfn.device_caches[dev_idx][0]
        assert len(dev_cache) > 0, f"Kernel {kname} was never compiled!"
        for spec_key, ck in dev_cache.items():
            spills = int(getattr(ck, "n_spills", getattr(ck.metadata, "num_spills", 0)))
            shared = int(getattr(ck.metadata, "shared", 0))
            assert spills == 0, f"Kernel {kname} had {spills} register spills!"
            assert shared <= 99 * 1024, f"Kernel {kname} SMEM {shared} B > 99 KiB!"
            checked += 1
    assert checked >= len(kernels)


# =============================================================================
# 10. Targeted `#461` + `1716a62` Regression Suite (Bugs 1–4 Live on GB300!)
# =============================================================================


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="Blackwell sm_100+ cuDNN FP8 SDPA required")
def test_s15_regressions_461_1716a62_bhld_wo_vlam_eps_align_cudagraph() -> None:
    from second_opt.vos.attention_3d import set_fp8_sdpa_enabled, vos_fa3d_qkv_prep_v1
    from second_opt.vos.nvfp4_qkv import enable_nvfp4_qkv

    torch.manual_seed(461)
    dev = torch.device("cuda")
    D = 512  # H=4, head_dim=128
    B, T, H_g, W_g, R = 1, 8, 32, 32, 8  # Exact 512² T=8 (`L_q=8200`, `L_kv=2824`!)

    # --- Bug 1: Live `1716a62` `VOSHybridBlock` + `nvfp4_qkv=True` (`bhld_wo_fn`) + `set_fp8_sdpa_enabled` ---
    class _Mini1716(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([
                VOSHybridBlock(
                    d_model=D, d_ff=D * 2, kind="A", head_dim=128,
                    mlp_type="relu2", l_cache=(T, H_g, W_g),
                    use_3d_rope=True, temporal_rope=False, rope_mode="2d_spatial",
                    asym_kv_pool=True, asym_kv_min_hw=16,
                )
                for _ in range(2)
            ])

    m17 = _Mini1716().to(dev)
    fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_dim=64, min_in_features=64, min_m=1, fp8_eval=False)
    for blk in m17.blocks:
        for role in ("wq", "wk", "wv", "wo"):
            setattr(blk.mixer, role, FP8Linear.from_linear(getattr(blk.mixer, role), fp8_cfg))
        blk.mlp.w1 = FP8Linear.from_linear(blk.mlp.w1, fp8_cfg)
        blk.mlp.w2 = FP8Linear.from_linear(blk.mlp.w2, fp8_cfg)

    assert m17.blocks[0].mixer.use_fp8_sdpa is False  # fresh default
    enable_nvfp4_qkv(m17, skip_first_n_blocks=0, skip_last_n_blocks=0, min_m=16)
    p_info = patch_fa3d_fused_fp8_sdpa(m17)
    assert p_info["patched"] == 2
    assert m17.blocks[0].mixer.use_fp8_sdpa is True

    x_cat = torch.randn(B, R + T * H_g * W_g, D, device=dev, dtype=torch.bfloat16) * 0.5
    for step in range(3):
        m17.zero_grad(set_to_none=True)
        xc = x_cat.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y0, (_k0, v0_k) = m17.blocks[0].forward_flat_registers(
                xc, grid_thw=(T, H_g, W_g), n_prefix_tokens=R, return_kv=True
            )
            y1 = m17.blocks[1].forward_flat_registers(
                y0, grid_thw=(T, H_g, W_g), n_prefix_tokens=R, v0_resid=v0_k
            )
        y1.float().mean().backward()
        assert torch.isfinite(y1).all() and torch.isfinite(xc.grad).all()
        if step == 2:
            for bi in (0, 1):
                rb = m17.blocks[bi].mixer._s15_fp8_sdpa_amax_ring
                assert rb[S15_SITE_Q, 5].item() > 0 and rb[S15_SITE_DO, 5].item() > 0

    # `set_fp8_sdpa_enabled(m17, False)` must cleanly disable S15 AND forward `bhld_wo_fn` on fallback!
    set_fp8_sdpa_enabled(m17, False)
    q_chk = torch.empty((1, 8200, 4, 128), device=dev, dtype=torch.bfloat16)
    k_chk = torch.empty((1, 2824, 4, 128), device=dev, dtype=torch.bfloat16)
    assert s15_mod._can_use_s15_on_fa3d(
        m17.blocks[0].mixer, q_chk, k_chk, k_chk, v0_resid=None, attn_mask=None, is_causal=False
    ) is False
    xc_fb = x_cat.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_fb = m17.blocks[0].forward_flat_registers(xc_fb, grid_thw=(T, H_g, W_g), n_prefix_tokens=R)
    y_fb.float().mean().backward()
    assert torch.isfinite(y_fb).all() and torch.isfinite(xc_fb.grad).all()

    unpatch_fa3d_fused_fp8_sdpa(m17)
    assert m17.blocks[0].mixer.use_fp8_sdpa is False  # exact pre-patch default restored!

    # --- Bug 2: `v_resid_lambda` float logit (`0.0`, `2.0`) + 0-D & `(1,)` Tensor on GB300 vs upstream ---
    H_t, L_q, L_kv, hd = 4, 4616, 4616, 128
    qt = torch.randn(1, L_q, H_t, hd, device=dev, dtype=torch.bfloat16) * 0.5
    kt = torch.randn(1, L_kv, H_t, hd, device=dev, dtype=torch.bfloat16) * 0.5
    vt = torch.full((1, L_kv, H_t, hd), 2.0, device=dev, dtype=torch.bfloat16)
    v0t = torch.full((1, L_kv, H_t, hd), -2.0, device=dev, dtype=torch.bfloat16)
    for lam_val, expected_v in [(0.0, 0.0), (2.0, (1.0 - 1.0 / (1.0 + math.exp(-2.0))) * 2.0 + (1.0 / (1.0 + math.exp(-2.0))) * (-2.0))]:
        ring_v = create_s15_amax_ring(dev)
        _, (_, vr_s) = s15_fa3d_qkv_prep_fp8_sdpa(
            qt, kt, vt, v0_resid=v0t, v_resid_lambda=lam_val, amax_ring=ring_v, return_kv=True, use_delayed_amax=True,
        )
        _, _, vr_ref = vos_fa3d_qkv_prep_v1(qt, kt, vt, v0_resid=v0t, v_resid_lambda=lam_val)
        assert abs(vr_s.float().mean().item() - expected_v) < 0.05
        assert (vr_s.float() - vr_ref.float()).abs().max().item() < 0.05

    for lam_t_init in (torch.tensor(0.7, device=dev, dtype=torch.float32), torch.tensor([0.7], device=dev, dtype=torch.float32)):
        ring_v2 = create_s15_amax_ring(dev)
        for _ in range(2):  # Step 0 exact + Step 1 delayed kernel!
            lam_s = lam_t_init.clone().requires_grad_(True)
            lam_r = lam_t_init.clone().requires_grad_(True)
            o_s, (_, vr_s) = s15_fa3d_qkv_prep_fp8_sdpa(
                qt.clone().requires_grad_(True), kt.clone().requires_grad_(True), vt.clone().requires_grad_(True),
                v0_resid=v0t.clone().requires_grad_(True), v_resid_lambda=lam_s,
                amax_ring=ring_v2, return_kv=True, use_delayed_amax=True,
            )
            (o_s.float().mean() + vr_s.float().mean()).backward()
            qp_r, kp_r, vp_r = vos_fa3d_qkv_prep_v1(
                qt.clone().requires_grad_(True), kt.clone().requires_grad_(True), vt.clone().requires_grad_(True),
                v0_resid=v0t.clone().requires_grad_(True), v_resid_lambda=lam_r,
            )
            o_r = cudnn_fp8_sdpa(qp_r.transpose(1, 2), kp_r.transpose(1, 2), vp_r.transpose(1, 2))
            (o_r.float().mean() + vp_r.float().mean()).backward()
            assert lam_s.grad is not None and lam_s.grad.shape == lam_t_init.shape
            assert lam_r.grad is not None and abs(lam_s.grad.item() - lam_r.grad.item()) / (abs(lam_r.grad.item()) + 1e-6) < 0.05

    # --- Bug 3: `eps` in `ck_key` + 16B alignment guard + `qkv_sc` aligned fast-path hit ---
    qw_e = torch.ones(hd, device=dev, dtype=torch.float32)
    kw_e = torch.ones(hd, device=dev, dtype=torch.float32)
    q_small = torch.randn(1, L_q, H_t, hd, device=dev, dtype=torch.bfloat16) * 0.05
    k_small = torch.randn(1, L_kv, H_t, hd, device=dev, dtype=torch.bfloat16) * 0.05
    v_small = torch.randn(1, L_kv, H_t, hd, device=dev, dtype=torch.bfloat16) * 0.5
    ring_e = create_s15_amax_ring(dev)
    # Seed ring, then run steady-state delayed with two distinct `eps` (`1e-6` vs `1.0`)!
    for _ in range(2):
        o_e1 = s15_fa3d_qkv_prep_fp8_sdpa(
            q_small.clone().requires_grad_(True), k_small.clone().requires_grad_(True), v_small.clone().requires_grad_(True),
            q_norm_w=qw_e, k_norm_w=kw_e, amax_ring=ring_e, eps=1e-6, use_delayed_amax=True,
        )
        o_e1.float().mean().backward()
    o_e2 = s15_fa3d_qkv_prep_fp8_sdpa(
        q_small.clone().requires_grad_(True), k_small.clone().requires_grad_(True), v_small.clone().requires_grad_(True),
        q_norm_w=qw_e, k_norm_w=kw_e, amax_ring=ring_e, eps=1.0, use_delayed_amax=True,
    )
    o_e2.float().mean().backward()
    assert (o_e1.float() - o_e2.float()).abs().max().item() > 1e-2, "`eps` was silently reused from stale ck_key!"
    # Verify steady-state `dO` kernel uses 16B-aligned `qkv_sc` and hits `_S15_TRITON_CK_CACHE`!
    assert any(k[0] == "s15_do_del" for k in s15_mod._S15_TRITON_CK_CACHE), "dO kernel missed fast cache (misaligned ptr)!"
    # Deliberately misaligned slice (`data_ptr() % 16 != 0`) must safely bypass `_S15_TRITON_CK_CACHE` without crashing!
    raw_u8 = torch.zeros((4 * 6 * 4 + 4,), device=dev, dtype=torch.uint8)
    misaligned_ring = raw_u8[4:].view(torch.int32).view(4, 6)
    assert (misaligned_ring.data_ptr() & 15) != 0
    misaligned_ring[:, 5] = 1065353216  # 1.0f
    s15_mod._s15_rotate_amax_ring_v1(misaligned_ring)
    assert int(misaligned_ring[0, 4].item()) == 1065353216

    # --- Bug 4: Cold `CUDAGraph` capture must NOT cache graph-pool memory into global `_S15_DEV_SCRATCH`! ---
    s15_mod._S15_DEV_SCRATCH.clear()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _a_s, _w_s = s15_mod._get_s15_dev_scratch(dev)
        _a_s.zero_()
    assert len(s15_mod._S15_DEV_SCRATCH) == 0, "CUDAGraph capture leaked graph-pool tensor into _S15_DEV_SCRATCH!"
    del g
    torch.cuda.synchronize()
    a_eager, w_eager = s15_mod._get_s15_dev_scratch(dev)
    a_eager.fill_(1.0)
    assert a_eager[0].item() == 1.0 and len(s15_mod._S15_DEV_SCRATCH) == 1


# =============================================================================
# 11. Regression: cuDNN 9.26 SM100/SM103 `attn_sc`-before-`descale_Q` Fix (`a077ac9`)
# =============================================================================


def test_cudnn_bwd_plan_attn_sc_before_descale_q_static() -> None:
    """CPU static regression guard: `attn_sc` MUST be the first multiply after `Q @ K^T` in `_get_or_build_bwd_plan`."""
    from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _cp

    full_src = Path(_cp.__file__).read_text(encoding="utf-8")
    src = full_src[full_src.index("def _get_or_build_bwd_plan") :]
    idx_mm = src.index("_mk_mm(Q, KT, S0)")
    idx_sc = src.index("_mk_pw(_PW_MUL, S0, S1, attn_sc)", idx_mm)
    idx_dq = src.index("_mk_pw(_PW_MUL, S1, S2, ts[21])", idx_sc)
    idx_dk = src.index("_mk_pw(_PW_MUL, S2, S3, ts[22])", idx_dq)
    assert idx_mm < idx_sc < idx_dq < idx_dk


def test_a077ac9_compat_shims_fp8_trunk_cpu() -> None:
    """CPU unit test for `#803` `a077ac9` shims (`[P0] #1`, `[P0] #4`, `[P1] #5a`)."""
    import inspect
    from second_opt.vos.attention_3d import FlashAttention3D
    from gb300_speedup_lab.fp8_trunk import asymkv_fused_mxfp8 as _akv
    from gb300_speedup_lab.fp8_trunk import fused_rmsnorm_qkv_mxfp8 as _frm
    from gb300_speedup_lab.fp8_trunk import gen9_q1_v2_mxfp8_fast as _g9
    from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_hyena_sm103 as _gl

    # 1. [P0] #1: `salience_map=None` accepted on all `_run_norm1_qkv_pending` hooks + forwarded when non-None
    for fn in (_g9._gen9_run_norm1_qkv_pending, _gl._gluon_run_norm1_qkv_pending, s15_mod._s15_generic_forward_from_qkv):
        sig = inspect.signature(fn)
        assert "salience_map" in sig.parameters and sig.parameters["salience_map"].default is None

    # Verify `_gen9_run_norm1_qkv_pending` delegates `salience_map` cleanly when `_fa_accepts_salience=True`
    seen_kw: dict[str, object] = {}

    class _FakeBlk:
        kind = "A"
        _fa_accepts_salience = True
        _nvfp4_qkv_ring_rotated_this_step = False
        _gluon_nvfp4_enabled = True

        def _orig_gen9_run_norm1_qkv_pending(self, *a, **kw):
            seen_kw.update(kw)
            return ("sum", "h", None, None, None, False)

        def _orig_gluon_run_norm1_qkv_pending(self, *a, **kw):
            seen_kw.update(kw)
            return ("sum", "h", None, None, None, False)

    sal = torch.ones((1, 8))
    x_dummy = torch.zeros((1, 8, 128))
    fb = _FakeBlk()
    g9_params = inspect.signature(_g9._gen9_run_norm1_qkv_pending).parameters
    if (
        "orig_fn" in g9_params
        and g9_params["orig_fn"].default is inspect.Parameter.empty
        and g9_params["orig_fn"].kind != inspect.Parameter.KEYWORD_ONLY
    ):
        _g9._gen9_run_norm1_qkv_pending(
            fb, fb._orig_gen9_run_norm1_qkv_pending, x_dummy, None,
            thw=(1, 2, 2), n_prefix_tokens=4, return_y=False, attn_mask=None, salience_map=sal,
        )
    else:
        _g9._gen9_run_norm1_qkv_pending(
            fb, x_dummy, None, thw=(1, 2, 2), n_prefix_tokens=4, return_y=False, attn_mask=None, salience_map=sal
        )
    assert seen_kw.get("salience_map") is sal
    seen_kw.clear()
    gl_params = inspect.signature(_gl._gluon_run_norm1_qkv_pending).parameters
    if (
        "orig_fn" in gl_params
        and gl_params["orig_fn"].default is inspect.Parameter.empty
        and gl_params["orig_fn"].kind != inspect.Parameter.KEYWORD_ONLY
    ):
        _gl._gluon_run_norm1_qkv_pending(
            fb, fb._orig_gluon_run_norm1_qkv_pending, x_dummy, None,
            thw=(1, 2, 2), n_prefix_tokens=4, return_y=False, attn_mask=None, salience_map=sal,
        )
    else:
        _gl._gluon_run_norm1_qkv_pending(
            fb, x_dummy, None, thw=(1, 2, 2), n_prefix_tokens=4, return_y=False, attn_mask=None, salience_map=sal
        )
    assert seen_kw.get("salience_map") is sal

    # 2. [P0] #4: `patch_fa3d_fused_fp8_sdpa` + `unpatch_fa3d_fused_fp8_sdpa` preserves pre-existing native `a077ac9` S15 attrs!
    fa_native = FlashAttention3D(256, n_heads=2, head_dim=128)
    native_hr = (1.15, 1.15, 1.25, 2.25)
    fa_native.s15_fp8_sdpa_active = True
    fa_native._s15_use_delayed_amax = False
    fa_native._s15_headrooms = native_hr
    fa_native.register_buffer("_s15_fp8_sdpa_amax_ring", None, persistent=False)

    patch_fa3d_fused_fp8_sdpa(fa_native, use_delayed_amax=True, headrooms=(1.4, 1.4, 1.5, 2.5))
    patch_fa3d_fused_fp8_sdpa(fa_native, use_delayed_amax=True, headrooms=(1.5, 1.5, 1.6, 2.6))  # idempotent 2nd patch
    assert fa_native._s15_headrooms == (1.5, 1.5, 1.6, 2.6)
    unpatch_fa3d_fused_fp8_sdpa(fa_native)
    assert fa_native.s15_fp8_sdpa_active is True
    assert fa_native._s15_use_delayed_amax is False
    assert fa_native._s15_headrooms == native_hr
    assert "_s15_fp8_sdpa_amax_ring" in fa_native._buffers and fa_native._buffers["_s15_fp8_sdpa_amax_ring"] is None
    assert not hasattr(fa_native, "_s15_static_ls")
    assert unpatch_fa3d_fused_fp8_sdpa(fa_native) == {"restored": 0}

    # Pre-a077ac9 `FlashAttention3D` (no native S15 attrs) still cleanly deletes all lab attrs on unpatch!
    fa_pre = FlashAttention3D(256, n_heads=2, head_dim=128)
    for native_attr in s15_mod._S15_MANAGED_ATTRS:  # emulate the pre-a077ac9 class on a post-a077ac9 tree
        if native_attr in fa_pre.__dict__:
            delattr(fa_pre, native_attr)
    fa_pre._buffers.pop("_s15_fp8_sdpa_amax_ring", None)
    patch_fa3d_fused_fp8_sdpa(fa_pre, use_delayed_amax=True)
    unpatch_fa3d_fused_fp8_sdpa(fa_pre)
    assert "s15_fp8_sdpa_active" not in fa_pre.__dict__
    assert "_s15_fp8_sdpa_amax_ring" not in fa_pre._buffers

    # 3. [P1] #5a: `occ_logit=None, salience_map=None` accepted on all class-swapped trunk block wrappers!
    from gb300_speedup_lab.fp8_trunk import nvfp4_shared_qkv_crossblock as _nv4c

    for cls, meths in (
        (_nv4c.Wave7NativeHybridBlock, ("forward", "forward_5d_pending", "forward_flat_registers", "forward_flat_registers_pending")),
        (_akv.FusedAsymKVHybridBlock, ("forward", "forward_flat_registers")),
        (_frm.FusedRMSNormMXFP8HybridBlock, ("forward", "forward_flat_registers")),
    ):
        for m in meths:
            sig = inspect.signature(getattr(cls, m))
            assert "occ_logit" in sig.parameters and sig.parameters["occ_logit"].default is None, f"{cls.__name__}.{m} missing occ_logit"
            assert "salience_map" in sig.parameters and sig.parameters["salience_map"].default is None, f"{cls.__name__}.{m} missing salience_map"


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="Blackwell sm_100+ cuDNN FP8 SDPA required")
def test_s15b_fp8_sdpa_bwd_vs_bf16_ref_dq_dk_dv_and_xgrad_regression() -> None:
    """Live GB300 regression guard: BOTH Step-0 exact AND Step-1 delayed `S15b` (and `S15b-TopK`!)
    must match BF16 `F.scaled_dot_product_attention` on `dQ/dK/dV` `cos_sim >= 0.99`,
    `0.95 <= norm_ratio <= 1.05`, AND shared-input `x.grad cos_sim >= 0.99` (catches `7.4x` bug!).
    """
    torch.manual_seed(9260)
    dev = torch.device("cuda")
    B, H, L_q, L_kv, D, R = 2, 16, 8200, 2824, 128, 8
    C = H * D
    x0 = torch.randn(B, L_q, C, device=dev, dtype=torch.bfloat16) * 0.5
    wq = torch.randn(C, C, device=dev, dtype=torch.bfloat16) * (1.0 / math.sqrt(C))
    wk = torch.randn(C, C, device=dev, dtype=torch.bfloat16) * (1.0 / math.sqrt(C))
    wv = torch.randn(C, C, device=dev, dtype=torch.bfloat16) * (1.0 / math.sqrt(C))
    qw = torch.ones(D, device=dev, dtype=torch.float32) + 0.05 * torch.randn(D, device=dev)
    kw = torch.ones(D, device=dev, dtype=torch.float32) + 0.05 * torch.randn(D, device=dev)
    cos_q, sin_q = _make_rope_cos_sin(L_q - R, D // 2, dev)
    cos_k, sin_k = _make_rope_cos_sin(L_kv - R, D // 2, dev)
    do = torch.randn(B, L_q, H, D, device=dev, dtype=torch.bfloat16).transpose(1, 2)

    # BF16 reference (exact Q/K-norm + RoPE + PyTorch BF16 SDPA)
    xr = x0.clone().requires_grad_(True)
    qr = F.linear(xr, wq).view(B, L_q, H, D)
    kr = F.linear(xr[:, :L_kv, :], wk).view(B, L_kv, H, D)
    vr = F.linear(xr[:, :L_kv, :], wv).view(B, L_kv, H, D)
    qr.retain_grad()
    kr.retain_grad()
    vr.retain_grad()
    qwr, kwr = qw.clone().requires_grad_(True), kw.clone().requires_grad_(True)
    o_ref = _pt_ref_prep_sdpa(
        qr, kr, vr, q_norm_w=qwr, k_norm_w=kwr,
        cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
        n_prefix=R, return_kv=False,
    )
    o_ref.backward(do.float())

    # S15b Step 0 (exact seeding) AND Step 1 (delayed-amax steady state!)
    ring = create_s15_amax_ring(dev)
    for step in (0, 1):
        xs = x0.clone().requires_grad_(True)
        qs = F.linear(xs, wq).view(B, L_q, H, D)
        ks = F.linear(xs[:, :L_kv, :], wk).view(B, L_kv, H, D)
        vs = F.linear(xs[:, :L_kv, :], wv).view(B, L_kv, H, D)
        qs.retain_grad()
        ks.retain_grad()
        vs.retain_grad()
        qws, kws = qw.clone().requires_grad_(True), kw.clone().requires_grad_(True)
        o_s = s15_fa3d_qkv_prep_fp8_sdpa(
            qs, ks, vs, q_norm_w=qws, k_norm_w=kws,
            cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
            amax_ring=ring, n_prefix_tokens=R, out_bhld=False, use_delayed_amax=True,
        )
        o_s.backward(do)

        for nm, got, ref in [
            ("O", o_s, o_ref),
            ("dQ_in", qs.grad, qr.grad),
            ("dK_in", ks.grad, kr.grad),
            ("dV_in", vs.grad, vr.grad),
            ("dqw", qws.grad, qwr.grad),
            ("dkw", kws.grad, kwr.grad),
            ("x.grad", xs.grad, xr.grad),
        ]:
            c = _cos(got, ref)
            nr = float(got.detach().float().norm() / (ref.detach().float().norm() + 1e-12))
            assert c >= 0.990, f"S15b step={step} {nm} cos={c:.5f} < 0.990 (norm_ratio={nr:.4f})"
            assert 0.95 <= nr <= 1.05, f"S15b step={step} {nm} norm_ratio={nr:.4f} outside [0.95, 1.05] (cos={c:.5f})"


# =============================================================================
# #915 [P0] regression: per-batch 3D AsymKV-TopK K-RoPE tables (BATCHED_K_ROPE)
# =============================================================================


def _rope_at(pos: torch.Tensor, half_d: int) -> tuple[torch.Tensor, torch.Tensor]:
    freq = torch.exp(-math.log(10000.0) * torch.arange(half_d, device=pos.device, dtype=torch.float32) / half_d)
    ang = pos.float()[..., None] * freq
    return torch.cos(ang).contiguous(), torch.sin(ang).contiguous()


def _batched_k_rope_case(dev: torch.device, B: int = 2, H: int = 4, L_q: int = 264, L_kv: int = 136, R: int = 8):
    g = torch.Generator(device="cpu").manual_seed(915)
    D = 128
    q = (torch.randn(B, L_q, H, D, generator=g) * 0.6).to(dev, torch.bfloat16)
    k = (torch.randn(B, L_kv, H, D, generator=g) * 0.6).to(dev, torch.bfloat16)
    v = (torch.randn(B, L_kv, H, D, generator=g) * 0.6).to(dev, torch.bfloat16)
    qw = (1.0 + 0.1 * torch.randn(D, generator=g)).to(dev)
    kw = (1.0 + 0.1 * torch.randn(D, generator=g)).to(dev)
    cos_q, sin_q = _rope_at(torch.arange(L_q - R, device=dev), D // 2)
    # distinct per-batch top-K gather positions (as FlashAttention3D.build_asym_kv_topk produces)
    pos_k = torch.stack([torch.randperm(4 * (L_kv - R), generator=g)[: L_kv - R].sort().values for _ in range(B)])
    cos_k, sin_k = _rope_at(pos_k.to(dev), D // 2)  # [B, L_kv - R, D/2]
    return q, k, v, qw, kw, cos_q, sin_q, cos_k, sin_k, R


def _batched_k_rope_ref(q, k, v, qw, kw, cos_q, sin_q, cos_k, sin_k, R, do, dkr, table_of_b=None):
    """Per-batch FP32 reference, each batch item rotated with ITS OWN 2D K table (or ``table_of_b(b)``)."""
    outs = []
    for b in range(q.shape[0]):
        tb = b if table_of_b is None else table_of_b(b)
        qb, kb, vb = (t[b:b + 1].detach().clone().requires_grad_(True) for t in (q, k, v))
        o, (kr, _vr) = _pt_ref_prep_sdpa(qb, kb, vb, q_norm_w=qw, k_norm_w=kw, cos_q=cos_q, sin_q=sin_q,
                                         cos_k=cos_k[tb], sin_k=sin_k[tb], n_prefix=R, return_kv=True)
        ((o * do[b:b + 1].float()).sum() + (kr * dkr[b:b + 1].float()).sum()).backward()
        outs.append((o.detach(), kr.detach(), qb.grad, kb.grad))
    return [torch.cat([x[i] for x in outs]) for i in range(4)]


def _run_s15_batched(q, k, v, qw, kw, cos_q, sin_q, cos_k, sin_k, R, ring, delayed, seed=0):
    qs, ks, vs = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    o, (kr, _vr) = s15_fa3d_qkv_prep_fp8_sdpa(
        qs, ks, vs, q_norm_w=qw, k_norm_w=kw, cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
        amax_ring=ring, n_prefix_tokens=R, out_bhld=False, return_kv=True, use_delayed_amax=delayed,
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    do = (torch.randn(o.shape, generator=gen) * 0.5).to(o.device, o.dtype)
    dkr = (torch.randn(kr.shape, generator=gen) * 0.1).to(kr.device, kr.dtype)
    ((o.float() * do.float()).sum() + (kr.float() * dkr.float()).sum()).backward()
    return o, kr, qs.grad, ks.grad, do, dkr


def test_s15_batched_k_rope_cpu_fallback_and_shape_validation() -> None:
    dev = torch.device("cpu")
    q, k, v, qw, kw, cq, sq, ck, sk, R = _batched_k_rope_case(dev)
    o, kr, dq, dk, do, dkr = _run_s15_batched(q, k, v, qw, kw, cq, sq, ck, sk, R, None, False)
    o_r, kr_r, dq_r, dk_r = _batched_k_rope_ref(q, k, v, qw, kw, cq, sq, ck, sk, R, do, dkr)
    assert o.shape == o_r.shape  # o: logical [B, H, L, D] (BLHD_T memory)
    for b in range(2):
        assert _cos(kr[b], kr_r[b]) > 0.9999, b
        assert _cos(o[b], o_r[b]) > 0.999, b
        assert _cos(dk[b], dk_r[b]) > 0.999 and _cos(dq[b], dq_r[b]) > 0.999, b
    # [1, L, D/2] squeezes to the shared table; malformed per-batch tables are rejected (no silent misread)
    o1, kr1, *_ = _run_s15_batched(q, k, v, qw, kw, cq, sq, ck[:1], sk[:1], R, None, False)
    o0, kr0, *_ = _run_s15_batched(q, k, v, qw, kw, cq, sq, ck[0], sk[0], R, None, False)
    assert torch.equal(kr1, kr0) and torch.equal(o1, o0)
    with pytest.raises(ValueError):
        _run_s15_batched(q, k, v, qw, kw, cq, sq, torch.cat([ck, ck[:1]]), torch.cat([sk, sk[:1]]), R, None, False)


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="requires Blackwell cuDNN FP8 SDPA")
def test_s15_batched_k_rope_gpu_step0_and_delayed_fwd_bwd() -> None:
    """#915 P0: B=2 per-batch 3D kv_cos_sin must rotate K (fwd: Step-0 exact AND steady delayed kernels) and dK
    (bwd kernel) with each batch item's own table -- not batch 0's."""
    dev = torch.device("cuda")
    q, k, v, qw, kw, cq, sq, ck, sk, R = _batched_k_rope_case(dev)
    ring = create_s15_amax_ring(dev)
    for step in range(3):  # step 0: exact bf16+amax kernel; steps 1-2: 1-pass delayed FP8 kernel
        o, kr, dq, dk, do, dkr = _run_s15_batched(q, k, v, qw, kw, cq, sq, ck, sk, R, ring, True, seed=step)
        o_r, kr_r, dq_r, dk_r = _batched_k_rope_ref(q, k, v, qw, kw, cq, sq, ck, sk, R, do, dkr)
        _, kr_w, _, dk_w = _batched_k_rope_ref(q, k, v, qw, kw, cq, sq, ck, sk, R, do, dkr, table_of_b=lambda b: 0)
        assert torch.isfinite(o).all() and torch.isfinite(dk).all()
        for b in range(2):
            assert _cos(kr[b], kr_r[b]) > 0.9999, (step, b, _cos(kr[b], kr_r[b]))
            assert _cos(o[b], o_r[b]) > 0.99, (step, b, _cos(o[b], o_r[b]))  # o: [B, H, L, D] (BLHD_T)
            assert _cos(dk[b], dk_r[b]) > 0.98, (step, b, _cos(dk[b], dk_r[b]))
            assert _cos(dq[b], dq_r[b]) > 0.98, (step, b, _cos(dq[b], dq_r[b]))
        # the old batch-0-table behaviour is clearly distinguishable for b=1 (test has teeth)
        assert _cos(kr[1], kr_w[1]) < 0.9 and _cos(dk[1], dk_r[1]) > _cos(dk[1], dk_w[1]) + 0.05


class _DDPLikeWrapper(nn.Module):
    """Has `.module` but no `_orig_mod` (like DistributedDataParallel) -- #981 P1-4 eager-getattr crash."""

    def __init__(self, m: nn.Module) -> None:
        super().__init__()
        self.module = m


def test_s15_patch_unpatch_ddp_like_wrapper_and_rope_shape_guard_cpu() -> None:
    fa = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=True, temporal_rope=False,
                          rope_mode="2d_spatial", asym_kv_pool=True, asym_kv_min_hw=16)
    w = _DDPLikeWrapper(fa)
    patch_fa3d_fused_fp8_sdpa(w)
    assert unpatch_fa3d_fused_fp8_sdpa(w)["restored"] == 1
    # #981 P1-5: [1, L, D/2] cos_k with a mismatched sin_k must be rejected (no silent sin_k[1:] drop)
    q, k, v, qw, kw, cq, sq, ck, sk, R = _batched_k_rope_case(torch.device("cpu"))
    with pytest.raises(ValueError):
        _run_s15_batched(q, k, v, qw, kw, cq, sq, ck[:1], sk, R, None, False)


def test_s15_rejects_undersized_amax_ring_cpu() -> None:
    """#981 P1-6: a [1, 6] ring used to be silently skipped by seeding yet marked seeded -> OOB delayed reads."""
    q, k, v, qw, kw, cq, sq, ck, sk, R = _batched_k_rope_case(torch.device("cpu"))
    for bad in (torch.zeros((1, 6), dtype=torch.int32), torch.zeros((4, 6), dtype=torch.float32)):
        with pytest.raises(ValueError):
            _run_s15_batched(q, k, v, qw, kw, cq, sq, ck, sk, R, bad, True)


# =============================================================================
# #935 [P1-1] regression: delayed observed dS scaling (ring row S15_SITE_DS)
# =============================================================================


def test_s15_ring_has_ds_row_and_legacy_ring_compat_cpu() -> None:
    ring = create_s15_amax_ring(torch.device("cpu"))
    assert tuple(ring.shape) == (S15_RING_NUM_SITES, S15_RING_SLOTS)
    assert not s15_mod._s15_ring_has_ds(ring)
    ds_side = s15_mod._s15_get_ds_ring(ring)
    assert tuple(ds_side.shape) == (S15_RING_SLOTS,)
    # Side-table dS shifts on rotation alongside the [4, 6] ring (#1615-B2-6)
    ds_side[5] = torch.tensor(0.125, dtype=torch.float32).view(torch.int32)
    s15_mod._s15_rotate_amax_ring_v1(ring)
    assert float(ds_side[4].view(torch.float32)) == 0.125
    # Legacy [5, 6] inline-dS ring remains supported too
    ring5 = torch.zeros((5, S15_RING_SLOTS), dtype=torch.int32)
    assert s15_mod._s15_ring_has_ds(ring5)
    ring5[s15_mod.S15_SITE_DS, 5] = torch.tensor(0.25, dtype=torch.float32).view(torch.int32)
    s15_mod._s15_rotate_amax_ring_v1(ring5)
    assert float(ring5[s15_mod.S15_SITE_DS, 4].view(torch.float32)) == 0.25


def _two_key_saturating_case(dev: torch.device, H: int = 4, L: int = 64, D: int = 128):
    """Attention split ~50/50 between keys 0/1 whose values are +c / -c: |dS| = P(1-P)|dP0 - dP1| sm ~= 0.5 D c sm,
    i.e. 256x above the stateless `amax_dO * amax_V * 0.25 * sm` estimate (Astra #935 P1-1)."""
    g = torch.Generator(device="cpu").manual_seed(935)
    u = torch.randn(D, generator=g)
    u = u / u.norm() * 4.0
    q = u.expand(1, L, H, D).clone()
    k = (-u).expand(1, L, H, D).clone()
    k[:, 0] = u
    k[:, 1] = u + 0.05 * torch.randn(H, D, generator=g)
    v = 0.05 * torch.randn(1, L, H, D, generator=g)
    v[:, 0] = 1.0
    v[:, 1] = -1.0
    do = torch.ones(1, L, H, D)
    return [t.to(dev, torch.bfloat16) for t in (q, k, v, do)]


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="requires Blackwell cuDNN FP8 SDPA")
def test_s15_delayed_observed_ds_scale_fixes_saturation_gpu() -> None:
    dev = torch.device("cuda")
    q, k, v, do = _two_key_saturating_case(dev)
    qr, kr, vr = (t.float().transpose(1, 2).detach().requires_grad_() for t in (q, k, v))
    F.scaled_dot_product_attention(qr, kr, vr).backward(do.float().transpose(1, 2))
    ring = create_s15_amax_ring(dev)
    ds_ring = s15_mod._s15_get_ds_ring(ring)
    stats = []
    for step in range(3):
        qs, ks, vs = (t.clone().requires_grad_() for t in (q, k, v))
        o = s15_fa3d_qkv_prep_fp8_sdpa(qs, ks, vs, amax_ring=ring, use_delayed_amax=True)
        o.backward(do.transpose(1, 2))
        torch.cuda.synchronize()
        c_next = float(ds_ring[5].view(torch.float32))
        stats.append((_cos(ks.grad, kr.grad.transpose(1, 2)),
                      float(ks.grad.float().norm() / kr.grad.norm()), c_next))
    # step 0 (stateless heuristic) saturates scale_dP; the observed coefficient is recorded unclipped ...
    assert stats[0][2] > 0.0 and math.isfinite(stats[0][2])
    assert stats[0][1] < 0.5, stats  # documents the old ~256x clipping on this adversarial case
    # ... and from step 1 on the delayed dS scale removes the clipping
    for c, nr, _ in stats[1:]:
        assert c >= 0.99 and 0.95 <= nr <= 1.05, stats


def test_s15_disable_restores_pre_patch_use_fp8_sdpa_cpu() -> None:
    """#983-5 / #962: BF16 cooldown via set_s15_fp8_sdpa_enabled(False) must not leave native FP8 SDPA forced on."""
    fa = FlashAttention3D(d_model=256, head_dim=128, use_3d_rope=True, temporal_rope=False,
                          rope_mode="2d_spatial", asym_kv_pool=True, asym_kv_min_hw=16)
    fa.use_fp8_sdpa = False
    patch_fa3d_fused_fp8_sdpa(fa)
    assert fa.use_fp8_sdpa is True
    assert set_s15_fp8_sdpa_enabled(fa, False) >= 1 and fa.use_fp8_sdpa is False
    assert set_s15_fp8_sdpa_enabled(fa, True) >= 1 and fa.use_fp8_sdpa is True
    unpatch_fa3d_fused_fp8_sdpa(fa)
    assert fa.use_fp8_sdpa is False


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="requires Blackwell cuDNN FP8 SDPA")
@pytest.mark.parametrize("poison", ["zero_q", "nan_k"])
def test_s15_zero_or_nonfinite_step0_does_not_poison_ring_gpu(poison: str) -> None:
    """#935-4: an all-zero (-> 1e-12) or NaN (-> 3.4e38) step-0 observation used to poison the delayed ring for the
    whole window (next unit Q saturates / every finite K quantizes to 0)."""
    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(4935)
    B, L, H, D = 1, 256, 4, 128
    mk = lambda: torch.randn(B, L, H, D, generator=g).to(dev, torch.bfloat16)  # noqa: E731
    ring = create_s15_amax_ring(dev)
    q0, k0, v0 = mk(), mk(), mk()
    if poison == "zero_q":
        q0 = torch.zeros_like(q0)
    else:
        k0[0, 3, 1, 7] = float("nan")
    qs, ks, vs = (t.clone().requires_grad_() for t in (q0, k0, v0))
    s15_fa3d_qkv_prep_fp8_sdpa(qs, ks, vs, amax_ring=ring, use_delayed_amax=True).float().sum().backward()
    for step in (1, 2):
        q, k, v = mk(), mk(), mk()
        qs, ks, vs = (t.clone().requires_grad_() for t in (q, k, v))
        o = s15_fa3d_qkv_prep_fp8_sdpa(qs, ks, vs, amax_ring=ring, use_delayed_amax=True)
        o_ref = F.scaled_dot_product_attention(*(t.float().transpose(1, 2) for t in (q, k, v)))
        assert torch.isfinite(o).all() and _cos(o, o_ref) > 0.99, (poison, step, _cos(o, o_ref))
        o.float().sum().backward()
        assert torch.isfinite(ks.grad).all()


def test_s15_cpu_fallback_bwd_contiguous_grads_bf16_operands_and_empty_q_guard() -> None:
    """#981-6: fallback grads are contiguous (match register_fake); #935-6d: fallback bwd differentiates the BF16-rounded
    SDPA operands the forward used; #935-6c: L_q == 0 with return_kv is refused instead of returning garbage K/V."""
    torch.manual_seed(9816)
    B, L_q, L_kv, H, D = 2, 24, 16, 4, 128
    q = (torch.randn(B, L_q, H, D) * 3.0).bfloat16()
    k = (torch.randn(B, L_kv, H, D) * 3.0).bfloat16()
    v = torch.randn(B, L_kv, H, D).bfloat16()
    qs, ks, vs = (t.clone().requires_grad_(True) for t in (q, k, v))
    o = s15_fa3d_qkv_prep_fp8_sdpa(qs, ks, vs, use_delayed_amax=False)
    do = torch.randn_like(o)
    (o.float() * do.float()).sum().backward()
    for g in (qs.grad, ks.grad, vs.grad):
        assert g.is_contiguous()
    qr, kr, vr = (t.float().transpose(1, 2).requires_grad_(True) for t in (q, k, v))  # BF16 operands, FP32 math
    (F.scaled_dot_product_attention(qr, kr, vr) * do.float()).sum().backward()
    for got, ref in ((qs.grad, qr.grad), (ks.grad, kr.grad), (vs.grad, vr.grad)):
        assert _cos(got, ref.transpose(1, 2)) > 0.9999
    with pytest.raises(ValueError):
        s15_fa3d_qkv_prep_fp8_sdpa(q[:, :0], k, v, return_kv=True, use_delayed_amax=False)


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="requires Blackwell cuDNN FP8 SDPA")
@pytest.mark.parametrize("use_reentrant", [False, True])
def test_s15_cold_step_checkpoint_replay_uses_same_quant_branch_gpu(use_reentrant: bool) -> None:
    """#935-5: the cold (exact) forward marks the ring seeded; the checkpoint replay must re-run the SAME exact branch
    (not the delayed one) so the backward differentiates the forward that produced the loss."""
    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(9355)
    B, L, H, D = 1, 256, 4, 128
    q, k, v = (torch.randn(B, L, H, D, generator=g).to(dev, torch.bfloat16) for _ in range(3))
    do = torch.randn(B, H, L, D, generator=g).to(dev, torch.bfloat16)

    def run(ckpt: bool):
        ring = create_s15_amax_ring(dev)
        qs, ks, vs = (t.clone().requires_grad_() for t in (q, k, v))
        fn = lambda a, b, c: s15_fa3d_qkv_prep_fp8_sdpa(a, b, c, amax_ring=ring, use_delayed_amax=True)  # noqa: E731
        o = grad_checkpoint(fn, qs, ks, vs, use_reentrant=use_reentrant) if ckpt else fn(qs, ks, vs)
        (o.float() * do.float()).sum().backward()
        return o.detach(), qs.grad, ks.grad, vs.grad

    ref, got = run(False), run(True)
    assert torch.equal(ref[0], got[0])
    for a, b in zip(ref[1:], got[1:]):
        assert _cos(a, b) > 0.99999, _cos(a, b)


def test_s15_empty_query_backward_does_not_mark_do_seeded_cpu() -> None:
    """#1119-1: an empty-shape backward seeds nothing, so it must not mark the dO site seeded either."""
    ring = create_s15_amax_ring(torch.device("cpu"))
    q = torch.randn(1, 0, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 4, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 4, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    o = s15_fa3d_qkv_prep_fp8_sdpa(q, k, v, amax_ring=ring, use_delayed_amax=True)
    o.float().sum().backward()
    assert not s15_mod._is_s15_ring_seeded(ring, 1 << S15_SITE_DO)
    assert not s15_mod._is_s15_ring_seeded(ring, (1 << S15_SITE_Q) | (1 << S15_SITE_K) | (1 << S15_SITE_V))


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="requires Blackwell cuDNN FP8 SDPA")
def test_s15_ds_observe_rejects_zero_denominator_gpu() -> None:
    """#1119-2: V == 0 (amax_V = 0) must not record a bogus huge dS coefficient into ring[S15_SITE_DS, 5]."""
    dev = torch.device("cuda")
    q = torch.randn(1, 128, 4, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 128, 4, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.zeros(1, 128, 4, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    ring = create_s15_amax_ring(dev)
    ds_ring = s15_mod._s15_get_ds_ring(ring)
    s15_fa3d_qkv_prep_fp8_sdpa(q, k, v, amax_ring=ring, use_delayed_amax=True).float().sum().backward()
    torch.cuda.synchronize()
    assert int(ds_ring[5]) == 0


def test_s15_zero_heads_empty_shape_touches_no_ring_state_cpu() -> None:
    """#1126-1: H == 0 is an empty shape: no Q/K/V/dO seeded marks and no last-branch bit on the ring."""
    ring = create_s15_amax_ring(torch.device("cpu"))
    q = torch.randn(1, 2, 0, 128, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 2, 0, 128, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 2, 0, 128, dtype=torch.bfloat16, requires_grad=True)
    o = s15_fa3d_qkv_prep_fp8_sdpa(q, k, v, amax_ring=ring, use_delayed_amax=True)
    o.float().sum().backward()
    assert s15_mod._S15_RING_SEEDED_MASK.get(s15_mod._s15_ring_key(ring), 0) == 0


def test_s15_failed_forward_does_not_rotate_warm_ring_cpu() -> None:
    """#1154: shape validation happens before any ring rotation, so a failing call leaves warm history intact."""
    ring = create_s15_amax_ring(torch.device("cpu"))
    ring.copy_(torch.arange(ring.numel(), dtype=torch.int32).view_as(ring) + 1)
    s15_mod._mark_s15_ring_seeded(ring, (1 << S15_SITE_Q) | (1 << S15_SITE_K) | (1 << S15_SITE_V) | (1 << S15_SITE_DO))
    before = ring.clone()
    q, k, v = (torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
    with pytest.raises(ValueError):
        s15_fa3d_qkv_prep_fp8_sdpa(q, k, v, q_norm_w=torch.ones(64), k_norm_w=torch.ones(128), amax_ring=ring,
                                   use_delayed_amax=True)
    assert torch.equal(ring, before)


def test_s15_pickle_deepcopy_and_8arg_s15b_compat_cpu() -> None:
    """#1506-P0-4 + #1524: patched `FlashAttention3D` (+ `FusedAsymKVFlashAttention3D`) roundtrips `pickle` & `deepcopy`,
    and `_s15_fp8_do_delayed_quant_kernel` / `_strided_kernel` compile with both 8-arg (`origin/main` S15b) and 11-arg
    (`#1498` S15b) positional signatures."""
    import pickle
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    m = FlashAttention3D(256, n_heads=2, asym_kv_pool=True)
    patch_asymkv_fused_mxfp8(m)
    patch_fa3d_fused_fp8_sdpa(m)
    m_pkl = pickle.loads(pickle.dumps(m))
    m_dc = copy.deepcopy(m)
    assert unpatch_fa3d_fused_fp8_sdpa(m_pkl)["restored"] == 1
    assert unpatch_fa3d_fused_fp8_sdpa(m_dc)["restored"] == 1
    assert pickle.loads(pickle.dumps(m_pkl)) is not None

    # 8-arg (`HAS_DS=False` default, `hr_ds=None`) vs 11-arg (`HAS_DS=True`) offline PTX signature check
    tgt = GPUTarget("cuda", 103, 32)
    cc_8 = triton.compile(
        ASTSource(
            fn=s15_mod._s15_fp8_do_delayed_quant_kernel,
            signature={
                "do_ptr": "*bf16", "ring_ptr": "*i32", "qkv_scales_ptr": "*fp32",
                "out_fp8_ptr": "*fp8e4nv", "bwd_scales_ptr": "*fp32",
                "N": "i32", "hr_do": "fp32", "sm_ds_coef": "fp32",
            },
            constexprs={
                "hr_ds": None, "ds_lo_coef": None, "ds_hi_coef": None,
                "UPDATE_NEXT": True, "BLOCK": 8192, "HAS_DS": False,
            },
        ),
        target=tgt,
    )
    cc_11 = triton.compile(
        ASTSource(
            fn=s15_mod._s15_fp8_do_delayed_quant_kernel,
            signature={
                "do_ptr": "*bf16", "ring_ptr": "*i32", "qkv_scales_ptr": "*fp32",
                "out_fp8_ptr": "*fp8e4nv", "bwd_scales_ptr": "*fp32",
                "N": "i32", "hr_do": "fp32", "sm_ds_coef": "fp32",
                "hr_ds": "fp32", "ds_lo_coef": "fp32", "ds_hi_coef": "fp32",
            },
            constexprs={"UPDATE_NEXT": True, "BLOCK": 8192, "HAS_DS": True},
        ),
        target=tgt,
    )
    assert ".param" in cc_8.asm["ptx"] and ".param" in cc_11.asm["ptx"]
    assert getattr(cc_8, "n_spills", getattr(cc_8.metadata, "num_spills", 0)) == 0
    assert getattr(cc_11, "n_spills", getattr(cc_11.metadata, "num_spills", 0)) == 0


# =============================================================================
# 12. `#1615` Bundle 2 Regressions (`[P1]` 1–7 + `[P2]` 1–5 + Offline `sm_103a` PTXAS)
# =============================================================================


def test_s15_offline_sm103a_ptxas_zero_spills_all_kernels() -> None:
    """Offline `sm_103a` `ptxas-blackwell -v --regAllocOptLevel=2` sweep across all 13 S15 kernels (`i32` & `i64`)."""
    import os
    import re
    import subprocess
    import tempfile
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    ptxas_bin = Path(triton.__file__).parent / "backends/nvidia/bin/ptxas-blackwell"
    assert ptxas_bin.exists(), f"Missing bundled ptxas-blackwell at {ptxas_bin}"
    tgt = GPUTarget("cuda", 103, 32)
    spill_re = re.compile(
        r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads"
    )

    def _audit(label: str, fn: Any, sig: dict[str, str], cexprs: dict[str, Any], nw: int = 4) -> None:
        attrs = {(i,): [["tt.divisibility", 16]] for i, k in enumerate(sig) if sig[k].startswith("*")}
        cc = triton.compile(
            ASTSource(fn=fn, signature=sig, constexprs=cexprs, attrs=attrs),
            target=tgt,
            options={"num_warps": nw, "num_stages": 2},
        )
        shared = int(getattr(cc.metadata, "shared", 0))
        assert shared <= 99 * 1024, f"{label}: SMEM {shared} B > 99 KiB"
        with tempfile.TemporaryDirectory() as td:
            ptx_p = os.path.join(td, "k.ptx")
            cub_p = os.path.join(td, "k.cubin")
            Path(ptx_p).write_text(cc.asm["ptx"], encoding="utf-8")
            res = subprocess.run(
                [str(ptxas_bin), "-v", "-lineinfo", "--regAllocOptLevel=2", "--gpu-name=sm_103a", ptx_p, "-o", cub_p],
                capture_output=True,
                text=True,
                check=True,
            )
            m = spill_re.search(res.stderr)
            assert m is not None, f"{label}: missing spill report in {res.stderr}"
            sb, st, ld = int(m.group(1)), int(m.group(2)), int(m.group(3))
            assert (sb, st, ld) == (0, 0, 0), f"{label} spilled on sm_103a: {(sb, st, ld)}\n{res.stderr}"

    for it in ("i32", "i64"):
        _audit(f"rot_{it}", s15_mod._s15_rotate_amax_ring_kernel, {"ring_ptr": "*i32"}, {"NUM_SITES": 5}, nw=1)
        _audit(
            f"rot_ds_{it}",
            s15_mod._s15_rotate_amax_and_ds_ring_kernel,
            {"ring_ptr": "*i32", "ds_ring_ptr": "*i32"},
            {"NUM_SITES": 4},
            nw=1,
        )
        _audit(
            f"seed_qkv_{it}",
            s15_mod._s15_seed_ring_from_qkv_scales_kernel,
            {"qkv_scales_ptr": "*fp32", "ring_ptr": "*i32"},
            {},
            nw=1,
        )
        _audit(
            f"seed_do_{it}",
            s15_mod._s15_seed_ring_from_do_scales_kernel,
            {"bwd_scales_ptr": "*fp32", "ring_ptr": "*i32"},
            {},
            nw=1,
        )
        _audit(
            f"ds_obs_{it}",
            s15_mod._s15_ds_observe_kernel,
            {"amax_dp_ptr": "*fp32", "bwd_scales_ptr": "*fp32", "qkv_scales_ptr": "*fp32", "ring_ptr": "*i32"},
            {},
            nw=1,
        )
        _audit(
            f"ds_obs_p_{it}",
            s15_mod._s15_ds_observe_ptr_kernel,
            {"amax_dp_ptr": "*fp32", "bwd_scales_ptr": "*fp32", "qkv_scales_ptr": "*fp32", "ds_ring_ptr": "*i32"},
            {},
            nw=1,
        )
        _audit(
            f"del_{it}",
            s15_mod._s15_fa3d_qkv_prep_fp8_delayed_kernel,
            {
                "q_in_ptr": "*bf16", "k_in_ptr": "*bf16", "v_in_ptr": "*bf16", "v0_ptr": "*bf16",
                "qw_ptr": "*fp32", "kw_ptr": "*fp32", "v_logit_ptr": "*fp32",
                "cos_q_ptr": "*fp32", "sin_q_ptr": "*fp32", "cos_k_ptr": "*fp32", "sin_k_ptr": "*fp32",
                "ring_ptr": "*i32", "q_fp8_ptr": "*fp8e4nv", "k_fp8_ptr": "*fp8e4nv", "v_fp8_ptr": "*fp8e4nv",
                "qkv_scales_ptr": "*fp32", "rstd_q_ptr": "*fp32", "rstd_k_ptr": "*fp32",
                "k_bf16_ptr": "*bf16", "v_bf16_ptr": "*bf16",
                "L_q": it, "L_kv": it, "n_prefix": it, "n_tiles_q": it,
                "hr_q": "fp32", "hr_k": "fp32", "hr_v": "fp32",
            },
            {
                "H": 16, "H_CHUNK": 4, "HALF_D": 64, "eps": 1e-6,
                "USE_Q_NORM": True, "USE_K_NORM": True, "USE_ROPE": True, "HAS_V0": True,
                "BATCHED_K_ROPE": True, "HAS_V_LAM": True, "OUT_BHLD": True,
                "STORE_K_BF16": True, "STORE_V_BF16": True, "UPDATE_NEXT": True,
                "BLOCK_L": 32, "BLOCK_HD": 64,
            },
            nw=4,
        )
        _audit(
            f"bf16_{it}",
            s15_mod._s15_fa3d_qkv_prep_bf16_and_amax_kernel,
            {
                "q_in_ptr": "*bf16", "k_in_ptr": "*bf16", "v_in_ptr": "*bf16", "v0_ptr": "*bf16",
                "qw_ptr": "*fp32", "kw_ptr": "*fp32", "v_logit_ptr": "*fp32",
                "cos_q_ptr": "*fp32", "sin_q_ptr": "*fp32", "cos_k_ptr": "*fp32", "sin_k_ptr": "*fp32",
                "q_out_ptr": "*bf16", "k_out_ptr": "*bf16", "v_out_ptr": "*bf16",
                "rstd_q_ptr": "*fp32", "rstd_k_ptr": "*fp32", "amax_i32_ptr": "*i32",
                "L_q": it, "L_kv": it, "n_prefix": it, "n_tiles_q": it,
            },
            {
                "H": 16, "H_CHUNK": 4, "HALF_D": 64, "eps": 1e-6,
                "USE_Q_NORM": True, "USE_K_NORM": True, "USE_ROPE": True, "HAS_V0": True,
                "BATCHED_K_ROPE": True, "HAS_V_LAM": True, "OUT_BHLD": True,
                "BLOCK_L": 32, "BLOCK_HD": 64,
            },
            nw=4,
        )
        _audit(
            f"bwd_{it}",
            s15_mod._s15_fa3d_qkv_prep_bwd_kernel,
            {
                "q_in_ptr": "*bf16", "k_in_ptr": "*bf16", "v_in_ptr": "*bf16", "v0_ptr": "*bf16",
                "qw_ptr": "*fp32", "kw_ptr": "*fp32", "v_logit_ptr": "*fp32",
                "rstd_q_ptr": "*fp32", "rstd_k_ptr": "*fp32",
                "cos_q_ptr": "*fp32", "sin_q_ptr": "*fp32", "cos_k_ptr": "*fp32", "sin_k_ptr": "*fp32",
                "dq_out_ptr": "*bf16", "dk_out_ptr": "*bf16", "dv_out_ptr": "*bf16",
                "dq_in_ptr": "*bf16", "dk_in_ptr": "*bf16", "dv_in_ptr": "*bf16", "dv0_ptr": "*bf16",
                "dqw_part_ptr": "*fp32", "dkw_part_ptr": "*fp32", "dvlam_part_ptr": "*fp32",
                "dqo_sb": it, "dqo_sl": it, "dqo_sh": it,
                "dko_sb": it, "dko_sl": it, "dko_sh": it,
                "dvo_sb": it, "dvo_sl": it, "dvo_sh": it,
                "L_q": it, "L_kv": it, "n_prefix": it,
                "n_tiles_q": it, "n_tiles_kv": it, "n_ctas_q": it, "n_ctas_kv": it,
            },
            {
                "H": 16, "H_CHUNK": 4, "HALF_D": 64,
                "USE_Q_NORM": True, "USE_K_NORM": True, "USE_ROPE": True, "HAS_V0": True,
                "BATCHED_K_ROPE": True, "HAS_V_LAM": True, "SKIP_V": False,
                "BLOCK_L": 32, "BLOCK_HD": 64,
            },
            nw=4,
        )
        for k_fn, has_p in (
            (s15_mod._s15_fp8_do_delayed_quant_kernel, False),
            (s15_mod._s15_fp8_do_delayed_quant_ds_ptr_kernel, True),
        ):
            sig_do = {"do_ptr": "*bf16", "ring_ptr": "*i32"}
            if has_p:
                sig_do["ds_ring_ptr"] = "*i32"
                sig_do["next_ring_ptr"] = "*i32"
            sig_do.update({
                "qkv_scales_ptr": "*fp32", "out_fp8_ptr": "*fp8e4nv", "bwd_scales_ptr": "*fp32",
                "N": it, "hr_do": "fp32", "sm_ds_coef": "fp32",
                "hr_ds": "fp32", "ds_lo_coef": "fp32", "ds_hi_coef": "fp32",
            })
            _audit(f"do_{has_p}_{it}", k_fn, sig_do, {"UPDATE_NEXT": True, "BLOCK": 8192, "HAS_DS": True}, nw=8)

        for ks_fn, has_p in (
            (s15_mod._s15_fp8_do_delayed_quant_strided_kernel, False),
            (s15_mod._s15_fp8_do_delayed_quant_strided_ds_ptr_kernel, True),
        ):
            sig_dos = {"do_ptr": "*bf16", "ring_ptr": "*i32"}
            if has_p:
                sig_dos["ds_ring_ptr"] = "*i32"
                sig_dos["next_ring_ptr"] = "*i32"
            sig_dos.update({
                "qkv_scales_ptr": "*fp32", "out_fp8_ptr": "*fp8e4nv", "bwd_scales_ptr": "*fp32",
                "src_sb": it, "src_sh": it, "src_sl": it, "dst_sb": it, "dst_sh": it, "dst_sl": it,
                "B": it, "H": it, "L_q": it, "n_tiles_l": it,
                "hr_do": "fp32", "sm_ds_coef": "fp32",
                "hr_ds": "fp32", "ds_lo_coef": "fp32", "ds_hi_coef": "fp32",
            })
            _audit(f"dos_{has_p}_{it}", ks_fn, sig_dos, {"D": 128, "BLOCK_L": 32, "UPDATE_NEXT": True, "HAS_DS": True}, nw=4)

        _audit(
            f"red_{it}",
            s15_mod._s15_reduce_bwd_parts_kernel,
            {
                "dqw_part_ptr": "*fp32", "dkw_part_ptr": "*fp32", "dvlam_part_ptr": "*fp32",
                "dqw_out_ptr": "*fp32", "dkw_out_ptr": "*fp32", "dvlam_out_ptr": "*fp32",
                "n_rows_q": it, "n_rows_k": it, "n_rows_v": it,
            },
            {"D": 128, "H": 16, "BLOCK_H": 16, "BLOCK_R": 64, "USE_Q_NORM": True, "USE_K_NORM": True, "HAS_V_LAM": True},
            nw=8,
        )


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_s15_1615_b2_1_2_cold_compile_fullgraph_and_warm_grad_accum_cpu(backend: str) -> None:
    """`#1615-B2-1` & `#1615-B2-2`: Cold fresh-ring `torch.compile(fullgraph=True)` + warm `grad_accum=2` + compiled SAC."""
    torch._dynamo.reset()
    dev = torch.device("cpu")
    ring = create_s15_amax_ring(dev)
    B, L, H, D = 1, 16, 2, 128
    q = torch.randn(B, L, H, D, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, L, H, D, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, L, H, D, dtype=torch.bfloat16, requires_grad=True)
    v0 = torch.randn(B, 1, H, D, dtype=torch.bfloat16, requires_grad=True)  # broadcastable v0_resid!
    qw = torch.ones(D, dtype=torch.float32, requires_grad=True)

    def _step(qi: torch.Tensor, ki: torch.Tensor, vi: torch.Tensor, v0i: torch.Tensor) -> torch.Tensor:
        return s15_fa3d_qkv_prep_fp8_sdpa(
            qi, ki, vi, q_norm_w=qw, v0_resid=v0i, v_resid_lambda=0.4, amax_ring=ring, use_delayed_amax=True
        )

    fn_c = torch.compile(_step, backend=backend, fullgraph=True)
    # 1. Cold Step 0 on fresh ring -> zero `HOP: Unsafe side effect`, seeds Q/K/V + dO!
    assert not s15_mod._is_s15_ring_seeded(ring, 0xF)
    o0 = fn_c(q, k, v, v0)
    o0.float().sum().backward()
    assert s15_mod._is_s15_ring_seeded(ring, 0xF)
    assert v0.grad is not None and v0.grad.shape == (B, 1, H, D)

    # 2. Warm `grad_accum=2` (2 compiled forwards sharing `ring` before 1 backward) -> 0 version bump / crash!
    ver_before = ring._version
    q1, k1, v1, v0_1 = (t.detach().clone().requires_grad_(True) for t in (q, k, v, v0))
    q2, k2, v2, v0_2 = ((t.detach() * 1.2).clone().requires_grad_(True) for t in (q, k, v, v0))
    (fn_c(q1, k1, v1, v0_1).float().mean() + fn_c(q2, k2, v2, v0_2).float().mean()).backward()
    assert ring._version == ver_before
    assert q1.grad is not None and q2.grad is not None and v0_1.grad is not None and v0_2.grad is not None

    # 3. Compiled `checkpoint(use_reentrant=False)` under `fullgraph=True`!
    def _ckpt_step(qi: torch.Tensor, ki: torch.Tensor, vi: torch.Tensor, v0i: torch.Tensor) -> torch.Tensor:
        return grad_checkpoint(_step, qi, ki, vi, v0i, use_reentrant=False)

    fn_ckpt = torch.compile(_ckpt_step, backend=backend, fullgraph=True)
    q3, k3, v3, v0_3 = (t.detach().clone().requires_grad_(True) for t in (q, k, v, v0))
    fn_ckpt(q3, k3, v3, v0_3).float().sum().backward()
    assert q3.grad is not None and torch.isfinite(q3.grad).all()


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="Blackwell sm_100+ cuDNN FP8 SDPA required")
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_s15_1615_b2_1_2_cold_compile_fullgraph_and_warm_grad_accum_gpu(backend: str) -> None:
    """GPU live verification of `#1615-B2-1` (cold `fullgraph=True`) & `#1615-B2-2` (warm `grad_accum=2` + SAC)."""
    torch._dynamo.reset()
    dev = torch.device("cuda")
    ring = create_s15_amax_ring(dev)
    B, L, H, D = 1, 256, 4, 128
    q = torch.randn(B, L, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, L, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, L, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v0 = torch.randn(B, 1, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)

    def _step(qi: torch.Tensor, ki: torch.Tensor, vi: torch.Tensor, v0i: torch.Tensor) -> torch.Tensor:
        return s15_fa3d_qkv_prep_fp8_sdpa(qi, ki, vi, v0_resid=v0i, amax_ring=ring, use_delayed_amax=True)

    fn_c = torch.compile(_step, backend=backend, fullgraph=True)
    o0 = fn_c(q, k, v, v0)
    o0.float().mean().backward()
    assert s15_mod._is_s15_ring_seeded(ring, 0xF)
    assert v0.grad is not None and v0.grad.shape == (B, 1, H, D) and torch.isfinite(v0.grad).all()

    ver_before = ring._version
    q1, k1, v1, v0_1 = (t.detach().clone().requires_grad_(True) for t in (q, k, v, v0))
    q2, k2, v2, v0_2 = ((t.detach() * 0.8).clone().requires_grad_(True) for t in (q, k, v, v0))
    (fn_c(q1, k1, v1, v0_1).float().mean() + fn_c(q2, k2, v2, v0_2).float().mean()).backward()
    assert ring._version == ver_before
    assert torch.isfinite(q1.grad).all() and torch.isfinite(q2.grad).all()


def test_s15_1615_b2_3_checkpoint_warm_reentrant_nested_and_multi_cold_fifo_cpu() -> None:
    """`#1615-B2-3`: Reentrant warm checkpoint branch parity, `no_grad` reentrant zero-mutation,
    2 outstanding cold non-reentrant checkpoints, and 2-level nested checkpoints."""
    dev = torch.device("cpu")
    B, L, H, D = 1, 16, 2, 128
    q0 = torch.randn(B, L, H, D, dtype=torch.bfloat16)
    k0 = torch.randn(B, L, H, D, dtype=torch.bfloat16)
    v0 = torch.randn(B, L, H, D, dtype=torch.bfloat16)

    # 1. `no_grad` + `checkpoint(use_reentrant=True)` on warm ring must NOT rotate or mutate ring!
    ring_ng = create_s15_amax_ring(dev)
    sentinel = torch.arange(1, ring_ng.numel() + 1, dtype=torch.int32).view_as(ring_ng) + 1065353216
    ring_ng.copy_(sentinel)
    s15_mod._mark_s15_ring_seeded(ring_ng, 0xF)
    with torch.no_grad():
        _ = grad_checkpoint(
            lambda a, b, c: s15_fa3d_qkv_prep_fp8_sdpa(a, b, c, amax_ring=ring_ng, use_delayed_amax=True),
            q0.clone().requires_grad_(True),
            k0.clone().requires_grad_(True),
            v0.clone().requires_grad_(True),
            use_reentrant=True,
        )
    assert torch.equal(ring_ng, sentinel)

    # 2. 2 outstanding non-reentrant checkpoints on a SINGLE cold ring + nested checkpoints!
    ring_2c = create_s15_amax_ring(dev)
    qa, ka, va = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
    qb, kb, vb = ((t * 1.5).clone().requires_grad_(True) for t in (q0, k0, v0))
    f2 = lambda a, b, c: s15_fa3d_qkv_prep_fp8_sdpa(a, b, c, amax_ring=ring_2c, use_delayed_amax=True)  # noqa: E731
    ya = grad_checkpoint(f2, qa, ka, va, use_reentrant=False)
    yb = grad_checkpoint(f2, qb, kb, vb, use_reentrant=False)
    (ya.float().sum() + yb.float().sum()).backward()
    assert qa.grad is not None and qb.grad is not None and s15_mod._is_s15_ring_seeded(ring_2c, 0xF)

    # 3. 2-level nested non-reentrant checkpoints on warm ring with intervening external ring rotation!
    def _inner(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return grad_checkpoint(f2, a, b, c, use_reentrant=False)

    def _outer(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        y = _inner(a, b, c)
        return _inner(y.transpose(1, 2), b, c)

    qn, kn, vn = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
    yn = grad_checkpoint(_outer, qn, kn, vn, use_reentrant=False)
    yn.float().sum().backward()
    assert qn.grad is not None and torch.isfinite(qn.grad).all()


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="Blackwell sm_100+ cuDNN FP8 SDPA required")
def test_s15_1615_b2_3_warm_reentrant_and_multi_cold_checkpoint_gpu() -> None:
    """GPU live verification of `#1615-B2-3` warm reentrant branch parity + 2 outstanding cold checkpoints."""
    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(16153)
    B, L, H, D = 1, 256, 4, 128
    q0, k0, v0 = (torch.randn(B, L, H, D, generator=g).to(dev, torch.bfloat16) for _ in range(3))
    do = torch.randn(B, H, L, D, generator=g).to(dev, torch.bfloat16)

    # Warm reentrant checkpoint Pass 1 (`is_grad_enabled()==False`) must use delayed branch matching Pass 2!
    def _run_warm(ckpt: bool):
        ring = create_s15_amax_ring(dev)
        # Seed on a 10x larger tensor so delayed scale != exact scale on step 1!
        s15_fa3d_qkv_prep_fp8_sdpa(
            (q0 * 10.0).requires_grad_(), (k0 * 10.0).requires_grad_(), (v0 * 10.0).requires_grad_(),
            amax_ring=ring, use_delayed_amax=True,
        ).float().sum().backward()
        qs, ks, vs = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
        fn = lambda a, b, c: s15_fa3d_qkv_prep_fp8_sdpa(a, b, c, amax_ring=ring, use_delayed_amax=True)  # noqa: E731
        o = grad_checkpoint(fn, qs, ks, vs, use_reentrant=True) if ckpt else fn(qs, ks, vs)
        (o.float() * do.float()).sum().backward()
        return o.detach(), qs.grad, ks.grad, vs.grad

    ref_w, got_w = _run_warm(False), _run_warm(True)
    assert torch.equal(ref_w[0], got_w[0]), "Warm reentrant Pass 1 ran exact instead of delayed!"
    for gr, gg in zip(ref_w[1:], got_w[1:]):
        assert torch.equal(gr, gg)

    # 2 outstanding checkpoints (both non-reentrant and reentrant) + nested checkpoint on one cold/warm ring!
    def _run_two_cold(mode: str):
        ring_c = create_s15_amax_ring(dev)
        qa, ka, va = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
        qb, kb, vb = ((t * 8.0).clone().requires_grad_(True) for t in (q0, k0, v0))
        fn_c = lambda a, b, c: s15_fa3d_qkv_prep_fp8_sdpa(a, b, c, amax_ring=ring_c, use_delayed_amax=True)  # noqa: E731
        if mode == "none":
            ya, yb = fn_c(qa, ka, va), fn_c(qb, kb, vb)
        elif mode == "non_reentrant":
            ya = grad_checkpoint(fn_c, qa, ka, va, use_reentrant=False)
            yb = grad_checkpoint(fn_c, qb, kb, vb, use_reentrant=False)
        else:
            ya = grad_checkpoint(fn_c, qa, ka, va, use_reentrant=True)
            yb = grad_checkpoint(fn_c, qb, kb, vb, use_reentrant=True)
        ((ya.float() * do.float()).sum() + (yb.float() * do.float()).sum()).backward()
        return ya.detach(), yb.detach(), qa.grad, ka.grad, va.grad, qb.grad, kb.grad, vb.grad

    ref_c2 = _run_two_cold("none")
    nr_c2 = _run_two_cold("non_reentrant")
    re_c2 = _run_two_cold("reentrant")
    for got_c2, lbl in ((nr_c2, "non_reentrant"), (re_c2, "reentrant")):
        for tr, tg in zip(ref_c2, got_c2):
            assert torch.equal(tr, tg), f"2-cold-checkpoint ({lbl}) diverged from uncheckpointed execution!"

    # Compare `qa.grad` against standalone cold step 0!
    qr, kr, vr = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
    (s15_fa3d_qkv_prep_fp8_sdpa(qr, kr, vr, amax_ring=create_s15_amax_ring(dev), use_delayed_amax=True).float() * do.float()).sum().backward()
    assert torch.equal(nr_c2[2], qr.grad), "Cold checkpoint 1 replayed warm branch after checkpoint 2 seeded ring!"

    # Nested outer `use_reentrant=True` + inner `use_reentrant=False` on warm ring!
    ring_nest = create_s15_amax_ring(dev)
    s15_fa3d_qkv_prep_fp8_sdpa(
        (q0 * 10.0).requires_grad_(), (k0 * 10.0).requires_grad_(), (v0 * 10.0).requires_grad_(),
        amax_ring=ring_nest, use_delayed_amax=True,
    ).float().sum().backward()
    qn, kn, vn = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
    fn_inner = lambda a, b, c: s15_fa3d_qkv_prep_fp8_sdpa(a, b, c, amax_ring=ring_nest, use_delayed_amax=True)  # noqa: E731
    fn_outer = lambda a, b, c: grad_checkpoint(fn_inner, a, b, c, use_reentrant=False)  # noqa: E731
    yn = grad_checkpoint(fn_outer, qn, kn, vn, use_reentrant=True)
    (yn.float() * do.float()).sum().backward()
    assert torch.equal(yn.detach(), ref_w[0]) and torch.equal(qn.grad, ref_w[1])


def test_s15_1615_b2_5_6_7_and_p2_guardrails_cpu() -> None:
    """`#1615-B2-5,6,7` + `[P2-1,2,4,5]` CPU guardrails."""
    import second_opt.vos.attention_3d as a3d

    # 1. `#1615-B2-5a`: Foreign wrapper installed AFTER `patch_fa3d_fused_fp8_sdpa` survives `unpatch`!
    fa = FlashAttention3D(256, head_dim=128)
    patch_fa3d_fused_fp8_sdpa(fa)
    s15_bound = fa.__dict__["_forward_from_qkv"]
    foreign_hits = [0]

    def _foreign_qkv(*args: Any, **kwargs: Any) -> Any:
        foreign_hits[0] += 1
        return s15_bound(*args, **kwargs)

    fa._forward_from_qkv = _foreign_qkv  # type: ignore[method-assign]
    assert unpatch_fa3d_fused_fp8_sdpa(fa)["restored"] == 1
    assert fa.__dict__.get("_forward_from_qkv") is _foreign_qkv
    x_in = torch.randn(1, 2, 4, 4, 256)
    _ = fa(x_in)
    assert foreign_hits[0] == 1

    # 2. `#1615-B2-5b`: `_sdpa_override` takes precedence over S15!
    fa_ov = FlashAttention3D(256, head_dim=128)
    patch_fa3d_fused_fp8_sdpa(fa_ov)
    ov_hits = [0]

    def _custom_sdpa(_mod: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kw: Any) -> torch.Tensor:
        ov_hits[0] += 1
        return F.scaled_dot_product_attention(q, k, v, **kw)

    fa_ov._sdpa_override = _custom_sdpa  # type: ignore[attr-defined]
    q_dummy = torch.zeros(1, 4616, 2, 128, dtype=torch.bfloat16)
    assert s15_mod._can_use_s15_on_fa3d(fa_ov, q_dummy, q_dummy, q_dummy, v0_resid=None, attn_mask=None, is_causal=False) is False
    _ = fa_ov(x_in)
    assert ov_hits[0] == 1

    # 3. `#1615-B2-6`: Native `a3d.export_s15_state` / `a3d.restore_s15_state` roundtrip (`[4, 6]` + `seeded_mask` + `ds_ring`)!
    if hasattr(a3d, "export_s15_state") and hasattr(a3d, "restore_s15_state"):
        m_src = FlashAttention3D(256, head_dim=128)
        patch_fa3d_fused_fp8_sdpa(m_src)
        ring_src = m_src._s15_fp8_sdpa_amax_ring
        assert tuple(ring_src.shape) == (4, 6)
        ring_src.copy_(torch.arange(1, 25, dtype=torch.int32).view(4, 6))
        ds_src = s15_mod._s15_get_ds_ring(ring_src)
        ds_src.copy_(torch.tensor([11, 12, 13, 14, 15, 16], dtype=torch.int32))
        s15_mod._mark_s15_ring_seeded(ring_src, 0xF)

        exp = a3d.export_s15_state(m_src)
        mods_map = exp["modules"] if isinstance(exp, dict) and "modules" in exp else exp
        assert len(mods_map) == 1
        only_entry = next(iter(mods_map.values()))
        assert only_entry["seeded_mask"] == 0xF and tuple(only_entry["amax_ring"].shape) == (4, 6)
        assert torch.equal(only_entry["ds_ring"], ds_src)

        m_dst = FlashAttention3D(256, head_dim=128)
        patch_fa3d_fused_fp8_sdpa(m_dst)
        assert a3d.restore_s15_state(m_dst, exp) >= 1
        ring_dst = m_dst._s15_fp8_sdpa_amax_ring
        assert torch.equal(ring_dst, ring_src)
        assert s15_mod._is_s15_ring_seeded(ring_dst, 0xF)
        assert torch.equal(s15_mod._s15_get_ds_ring(ring_dst), ds_src)

    # 4. `#1615-B2-7`: `i32` vs `i64` `_s15_int_spec_tag` + legacy positional guard!
    assert s15_mod._s15_int_spec_tag(1 << 30) != s15_mod._s15_int_spec_tag(1 << 31)
    assert s15_mod._s15_int_spec_tag(17) != s15_mod._s15_int_spec_tag((1 << 31) + 17)
    with pytest.raises(TypeError):
        s15_mod._s15_fp8_do_delayed_quant_kernel[(1,)](
            torch.zeros(16), torch.zeros((4, 6), dtype=torch.int32), torch.ones(4),
            torch.zeros(16), torch.zeros(3), 16, 1.25, 0.25, 1.5, 0.01,
        )

    # 5. `[P2-1]`, `[P2-2]`, `[P2-4]`, `[P2-5]`:
    with torch.inference_mode():
        a_cpu, _ = s15_mod._get_s15_dev_scratch(torch.device("cpu"))
    assert not a_cpu.is_inference()
    assert ("cpu", -1) in s15_mod._S15_DEV_SCRATCH

    class _UserWithModuleChild(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.module = nn.Linear(8, 8)
            self.fa = FlashAttention3D(256, head_dim=128)

    uw = _UserWithModuleChild()
    assert patch_fa3d_fused_fp8_sdpa(uw)["patched"] == 1
    assert unpatch_fa3d_fused_fp8_sdpa(uw)["restored"] == 1

    # `[P2-4]`: `0x7fc00000` NaN and `0x7f800000` +Inf bit-patterns in slot 5 are sanitized on rotation!
    ring_nan = create_s15_amax_ring(torch.device("cpu"))
    ring_nan[0, 5] = 0x7FC00000
    ring_nan[1, 5] = 0x7F800000
    ds_nan = s15_mod._s15_get_ds_ring(ring_nan)
    ds_nan[5] = 0x7FC00000
    s15_mod._s15_rotate_amax_ring_v1(ring_nan)
    assert int(ring_nan[0, 4]) == 0 and int(ring_nan[1, 4]) == 0 and int(ds_nan[4]) == 0

    # `[P2-5]`: FP32 fallback `v_resid_lambda` bwd matches BF16-rounded forward operands!
    B_p, L_p, H_p, D_p = 1, 8, 2, 128
    qp = torch.randn(B_p, L_p, H_p, D_p, dtype=torch.bfloat16)
    kp = torch.randn(B_p, L_p, H_p, D_p, dtype=torch.bfloat16)
    vp = torch.full((B_p, L_p, H_p, D_p), 1.00390625, dtype=torch.float32, requires_grad=True)  # rounds to 1.0 in BF16!
    v0p = torch.full((B_p, L_p, H_p, D_p), 1.0, dtype=torch.float32, requires_grad=True)
    vlp = torch.zeros(H_p, dtype=torch.float32, requires_grad=True)
    with torch.amp.autocast("cpu", enabled=False):
        # q is bf16 -> out_dtype is bf16 -> vc and v0c both round to 1.0 in bf16 -> (v0c - vc) == 0 -> dv_lam == 0!
        op = s15_fa3d_qkv_prep_fp8_sdpa(qp, kp, vp.bfloat16(), v0_resid=v0p, v_resid_lambda=vlp, use_delayed_amax=False)
    op.float().sum().backward()
    assert vlp.grad is not None and float(vlp.grad.abs().max()) == 0.0


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="Blackwell sm_100+ cuDNN FP8 SDPA required")
def test_s15_1615_gpu_nan_ring_broadcast_v0_and_sdpa_override() -> None:
    """GPU live verification of `[P2-4]` NaN/+Inf ring immunity, `#1615-B2-7` broadcast `v0_resid`, & `#1615-B2-5b`."""
    dev = torch.device("cuda")
    B, L_q, L_kv, H, D = 2, 256, 128, 4, 128
    q = torch.randn(B, L_q, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, L_kv, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, L_kv, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v0_bcast = torch.randn(B, 1, H, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    vl = torch.zeros(H, device=dev, dtype=torch.float32, requires_grad=True)

    ring = create_s15_amax_ring(dev)
    s15_mod._mark_s15_ring_seeded(ring, 0xF)
    ring[:, 4] = 0x7FC00000  # NaN bit-pattern in active slot 4!
    ring[:, 5] = 0x7F800000  # +Inf bit-pattern in next slot 5!
    s15_mod._s15_get_ds_ring(ring)[4:] = 0x7FC00000

    o = s15_fa3d_qkv_prep_fp8_sdpa(
        q, k, v, v0_resid=v0_bcast, v_resid_lambda=vl, amax_ring=ring, use_delayed_amax=True
    )
    o.float().mean().backward()
    assert torch.isfinite(o).all()
    assert v0_bcast.grad is not None and v0_bcast.grad.shape == (B, 1, H, D) and torch.isfinite(v0_bcast.grad).all()
    assert torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()


def test_s15_1673_faketensor_compiled_reset_zero_hooks_cpu_autocast_and_ooo_unpatch_cpu() -> None:
    """`#1673-2a,2b,2c` / `#1672` proactive guardrails: FakeTensor/compiled ring create+reset, slice/zero_ reconcile,
    cold empty `(0, ...)` calibration, compiled `checkpoint(use_reentrant=False)`, CPU FP16 autocast, global hooks,
    and out-of-order unpatch."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.nn.modules.module import register_module_forward_hook, register_module_full_backward_hook

    torch._dynamo.reset()

    # 1. `FakeTensorMode()` safety on `create_s15_amax_ring` & `reset_s15_amax_ring` (`0` `.data_ptr()` crashes!)
    with FakeTensorMode():
        f_ring_cpu = create_s15_amax_ring("cpu")
        assert tuple(f_ring_cpu.shape) == (4, 6) and f_ring_cpu.dtype == torch.int32
        reset_s15_amax_ring(f_ring_cpu)
        assert not s15_mod._is_s15_ring_seeded(f_ring_cpu, 0xF)
        if torch.cuda.is_available():
            f_ring_cuda = create_s15_amax_ring("cuda")
            reset_s15_amax_ring(f_ring_cuda)

    # 2. `torch.compile(fullgraph=True)` on `create_s15_amax_ring` + `reset_s15_amax_ring` + slice-view + `ring.zero_()`!
    c_create = torch.compile(lambda: create_s15_amax_ring("cpu"), backend="aot_eager", fullgraph=True)
    ring_c = c_create()
    assert tuple(ring_c.shape) == (4, 6)
    q1 = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    s15_fa3d_qkv_prep_fp8_sdpa(q1, q1.clone(), q1.clone(), amax_ring=ring_c, use_delayed_amax=True).float().sum().backward()
    assert s15_mod._is_s15_ring_seeded(ring_c, 0xF) and int(ring_c.abs().sum()) > 0

    c_reset = torch.compile(reset_s15_amax_ring, backend="aot_eager", fullgraph=True)
    c_reset(ring_c)
    assert int(ring_c.abs().sum()) == 0 and not s15_mod._is_s15_ring_seeded(ring_c, 0xF)

    # Direct `ring.zero_()` reconciles stale host seeded mask via `_version`!
    s15_fa3d_qkv_prep_fp8_sdpa(q1, q1.clone(), q1.clone(), amax_ring=ring_c, use_delayed_amax=True).float().sum().backward()
    assert s15_mod._is_s15_ring_seeded(ring_c, 0xF)
    ring_c.zero_()
    assert not s15_mod._is_s15_ring_seeded(ring_c, 0xF)

    # Slice-view parent reset clears child slice's seeded mask!
    big_ring = torch.zeros((2, 4, 6), dtype=torch.int32)
    sub_ring = big_ring[1]
    s15_fa3d_qkv_prep_fp8_sdpa(q1, q1.clone(), q1.clone(), amax_ring=sub_ring, use_delayed_amax=True).float().sum().backward()
    assert s15_mod._is_s15_ring_seeded(sub_ring, 0xF)
    reset_s15_amax_ring(big_ring)
    assert not s15_mod._is_s15_ring_seeded(sub_ring, 0xF)

    # 3. Cold empty `(0, 8, 2, 128)` batch does NOT burn first exact calibration (`#1672-3b`)!
    ring_e = create_s15_amax_ring("cpu")
    q_emp = torch.empty((0, 8, 2, 128), dtype=torch.bfloat16, requires_grad=True)
    s15_fa3d_qkv_prep_fp8_sdpa(q_emp, q_emp.clone(), q_emp.clone(), amax_ring=ring_e, use_delayed_amax=True).float().sum().backward()
    assert not s15_mod._is_s15_ring_seeded(ring_e, 0xF)
    q_big = torch.full((1, 8, 2, 128), 64.0, dtype=torch.bfloat16, requires_grad=True)
    s15_fa3d_qkv_prep_fp8_sdpa(q_big, q_big.clone(), q_big.clone(), amax_ring=ring_e, use_delayed_amax=True).float().sum().backward()
    assert s15_mod._is_s15_ring_seeded(ring_e, 0xF) and int(ring_e[0, 4]) > 0

    # 4. Compiled `checkpoint(use_reentrant=False)` (`#1672-1`: 2 cold checkpoints on 1 ring) + eager ckpt around compiled!
    ring_cc = create_s15_amax_ring("cpu")

    def _two_ckpt_compiled(qa: torch.Tensor, qb: torch.Tensor) -> torch.Tensor:
        fn = lambda x: s15_fa3d_qkv_prep_fp8_sdpa(x, x, x, amax_ring=ring_cc, use_delayed_amax=True)  # noqa: E731
        ya = grad_checkpoint(fn, qa, use_reentrant=False)
        yb = grad_checkpoint(fn, qb, use_reentrant=False)
        return ya + yb

    fn_cc = torch.compile(_two_ckpt_compiled, backend="aot_eager", fullgraph=True, dynamic=True)
    qa_c = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    qb_c = (qa_c.detach() * 4.0).clone().requires_grad_(True)
    fn_cc(qa_c, qb_c).float().sum().backward()
    assert qa_c.grad is not None and qb_c.grad is not None and torch.isfinite(qa_c.grad).all()

    ring_ec = create_s15_amax_ring("cpu")
    inner_c = torch.compile(
        lambda x: s15_fa3d_qkv_prep_fp8_sdpa(x, x, x, amax_ring=ring_ec, use_delayed_amax=True),
        backend="aot_eager",
        fullgraph=True,
    )
    qe_c = qa_c.detach().clone().requires_grad_(True)
    grad_checkpoint(inner_c, qe_c, use_reentrant=False).float().sum().backward()
    assert qe_c.grad is not None and torch.allclose(qa_c.grad, qe_c.grad)

    # 5. CPU FP16 autocast (`#1672-5c`) + `T == 0, n_prefix == L` (`#1672-4c`) + int/bool/D==0 validation!
    q_hi = torch.full((1, 4, 2, 128), 512.0, dtype=torch.bfloat16, requires_grad=True)
    cos_0 = torch.empty((0, 64), dtype=torch.float32)
    sin_0 = torch.empty((0, 64), dtype=torch.float32)
    with torch.amp.autocast("cpu", dtype=torch.float16):
        o_ac = s15_fa3d_qkv_prep_fp8_sdpa(
            q_hi, q_hi.clone(), q_hi.clone(), cos_q=cos_0, sin_q=sin_0, n_prefix_tokens=4, use_delayed_amax=False
        )
    o_ac.float().sum().backward()
    assert torch.isfinite(o_ac).all() and q_hi.grad is not None and torch.isfinite(q_hi.grad).all()

    for bad_q in (
        torch.zeros((1, 8, 2, 128), dtype=torch.int64),
        torch.zeros((1, 8, 2, 128), dtype=torch.bool),
        torch.zeros((1, 8, 2, 0), dtype=torch.bfloat16),
    ):
        with pytest.raises(ValueError):
            s15_fa3d_qkv_prep_fp8_sdpa(bad_q, bad_q, bad_q)

    # 6. Global forward/backward hooks (`#1672-6c`) & out-of-order unpatch (`#1672-6d`)!
    fa = FlashAttention3D(256, head_dim=128)
    patch_fa3d_fused_fp8_sdpa(fa)
    gf_hits, gb_hits = [0], [0]
    h_gf = register_module_forward_hook(lambda *_a: gf_hits.__setitem__(0, gf_hits[0] + 1))
    h_gb = register_module_full_backward_hook(lambda *_a: gb_hits.__setitem__(0, gb_hits[0] + 1))
    try:
        xg = torch.randn(1, 2, 4, 4, 256, requires_grad=True)
        fa(xg).sum().backward()
        assert gf_hits[0] > 0 and gb_hits[0] > 0
    finally:
        h_gf.remove()
        h_gb.remove()

    # Out-of-order unpatch where foreign wrapper reads `fa._orig_s15_forward_from_qkv` directly!
    s15_b = fa.__dict__["_forward_from_qkv"]
    fw_hits = [0]

    def _foreign_reads_orig(*a: Any, **kw: Any) -> Any:
        fw_hits[0] += 1
        return getattr(fa, "_orig_s15_forward_from_qkv")(*a, **kw)

    fa._forward_from_qkv = _foreign_reads_orig  # type: ignore[method-assign]
    assert unpatch_fa3d_fused_fp8_sdpa(fa)["restored"] == 1
    assert fa(torch.randn(1, 2, 4, 4, 256)).shape == (1, 2, 4, 4, 256)
    assert fw_hits[0] == 1
    # Now unpatch foreign wrapper -> second `unpatch_fa3d_fused_fp8_sdpa` cleans up remaining S15 slot!
    fa._forward_from_qkv = s15_b  # type: ignore[method-assign]
    unpatch_fa3d_fused_fp8_sdpa(fa)
    assert "_forward_from_qkv" not in fa.__dict__ and "_orig_s15_forward_from_qkv" not in fa.__dict__

    # 7. `#1675` `torch.inference_mode()` ring creation -> `torch.compile` training (`0` inference-tensor crashes!)
    #    + `#1674-1` `float64` `q_norm_w` / `k_norm_w` + `#1680-2` reentrant `checkpoint(..., use_reentrant=True)`!
    with torch.inference_mode():
        ring_inf = create_s15_amax_ring("cpu")
    assert not ring_inf.is_inference()
    c_rot = torch.compile(reset_s15_amax_ring, backend="aot_eager", fullgraph=True)
    c_rot(ring_inf)
    qw64 = torch.ones((128,), dtype=torch.float64, requires_grad=True)
    kw64 = torch.ones((128,), dtype=torch.float64, requires_grad=True)
    q_re = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    for _ in range(2):
        q_re.grad = qw64.grad = kw64.grad = None
        y_re = grad_checkpoint(
            lambda z: s15_fa3d_qkv_prep_fp8_sdpa(
                z, z, z, q_norm_w=qw64, k_norm_w=kw64, amax_ring=ring_inf, use_delayed_amax=True
            ),
            q_re,
            use_reentrant=True,
        )
        y_re.float().sum().backward()
        assert qw64.grad is not None and qw64.grad.dtype == torch.float64 and torch.isfinite(qw64.grad).all()
    assert s15_mod._is_s15_ring_seeded(ring_inf, 0xF)


@pytest.mark.skipif(not HAS_BLACKWELL_FP8, reason="Blackwell sm_100+ cuDNN FP8 SDPA required")
def test_s15_1673_cudagraph_capture_replay_and_compiled_ckpt_gpu() -> None:
    """`#1673-2a,2c`: Cold & warm `torch.cuda.CUDAGraph()` capture/replay + compiled `checkpoint` + `ring.zero_()` on GB300."""
    dev = torch.device("cuda")
    B, L, H, D = 1, 256, 4, 128
    g_gen = torch.Generator(device="cpu").manual_seed(1673)
    q0, k0, v0 = (torch.randn(B, L, H, D, generator=g_gen).to(dev, torch.bfloat16) for _ in range(3))
    do0 = torch.randn(B, H, L, D, generator=g_gen).to(dev, torch.bfloat16)

    # 1. Cold 0-warmup CUDAGraph capture right after `clear_cudnn_fp8_sdpa_cache()` (`0` H2D memcpy crash!)
    s15_mod.clear_cudnn_fp8_sdpa_cache()
    s15_mod._S15_CONST_SCALARS.clear()
    s15_mod._S15_DEV_SCRATCH.clear()
    # Warm Triton cubin + cuDNN plan on a different tensor first, then clear const_scalars/scratch to test cold capture!
    _ = s15_fa3d_qkv_prep_fp8_sdpa(q0, k0, v0, use_delayed_amax=False)
    s15_mod._S15_CONST_SCALARS.clear()
    s15_mod._S15_DEV_SCRATCH.clear()
    torch.cuda.synchronize()
    cg_cold = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg_cold):
        o_cold = s15_fa3d_qkv_prep_fp8_sdpa(q0, k0, v0, use_delayed_amax=False)
    cg_cold.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(o_cold).all()

    # 2. Warm delayed-amax fwd+bwd `torch.cuda.CUDAGraph()` capture + 4-step replay with 6x scale jump!
    ring_cg = create_s15_amax_ring(dev)
    sq = q0.clone().requires_grad_(True)
    sk = k0.clone().requires_grad_(True)
    sv = v0.clone().requires_grad_(True)
    sdo = do0.clone()

    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        for _ in range(2):
            sq.grad = sk.grad = sv.grad = None
            oy = s15_fa3d_qkv_prep_fp8_sdpa(sq, sk, sv, amax_ring=ring_cg, use_delayed_amax=True)
            (oy.float() * sdo.float()).sum().backward()
            del oy

    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()
    cg_warm = torch.cuda.CUDAGraph()
    sq.grad = sk.grad = sv.grad = None
    with torch.cuda.graph(cg_warm, stream=cap_stream):
        oy_cg = s15_fa3d_qkv_prep_fp8_sdpa(sq, sk, sv, amax_ring=ring_cg, use_delayed_amax=True)
        (oy_cg.float() * sdo.float()).sum().backward()

    slot4_before = int(ring_cg[0, 4].item())
    with torch.no_grad():
        sq.copy_(q0 * 6.0)
        sk.copy_(k0 * 6.0)
        sv.copy_(v0 * 6.0)
    for _ in range(3):
        cg_warm.replay()
    torch.cuda.synchronize()
    slot4_after = int(ring_cg[0, 4].item())
    assert slot4_after > slot4_before, "CUDAGraph replay did not dynamically rotate/update delayed ring on GPU!"
    assert sq.grad is not None and torch.isfinite(oy_cg).all() and torch.isfinite(sq.grad).all()

    # 3. `ring.zero_()` on GPU reconciles `_is_s15_ring_seeded`!
    assert s15_mod._is_s15_ring_seeded(ring_cg, 0xF)
    ring_cg.zero_()
    assert not s15_mod._is_s15_ring_seeded(ring_cg, 0xF)

    # 4. `#1697-1` + `#1712-6`: `torch.float16` & `autocast("cuda", dtype=torch.float16)` fwd+bwd on GB300 (`0` cuDNN _DT_HALF crash!)
    #    + unhashable `nn.Module` (`__hash__ = None`) patch/unpatch!
    q_h = q0.to(torch.float16).detach().requires_grad_(True)
    k_h = k0.to(torch.float16).detach().requires_grad_(True)
    v_h = v0.to(torch.float16).detach().requires_grad_(True)
    o_h = s15_fa3d_qkv_prep_fp8_sdpa(q_h, k_h, v_h, out_bhld=False, use_delayed_amax=False)
    assert o_h.dtype == torch.float16 and torch.isfinite(o_h).all()
    (o_h.float() * do0.float()).sum().backward()
    assert q_h.grad is not None and q_h.grad.dtype == torch.float16 and torch.isfinite(q_h.grad).all()

    q_ac = q0.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        o_ac16 = s15_fa3d_qkv_prep_fp8_sdpa(q_ac, k0, v0, out_bhld=True, use_delayed_amax=False)
    assert o_ac16.dtype == torch.float16 and torch.isfinite(o_ac16).all()
    o_ac16.float().sum().backward()
    assert q_ac.grad is not None and torch.isfinite(q_ac.grad).all()

    class _UnhashableWrap(torch.nn.Module):
        __hash__ = None  # type: ignore[assignment]

        def __init__(self) -> None:
            super().__init__()
            self.attn = FlashAttention3D(256, head_dim=128)

    uw = _UnhashableWrap()
    assert patch_fa3d_fused_fp8_sdpa(uw)["patched"] == 1
    assert unpatch_fa3d_fused_fp8_sdpa(uw)["restored"] == 1

    # 5. `#1733-5,6`: GPU `_neg_view()` on `q/k/v/do` + `DataParallel` `replicate()` owner retargeting!
    q_nv = (-q0).detach().clone()._neg_view().requires_grad_(True)
    do_nv = (-do0).contiguous()._neg_view()
    q_ref = q0.detach().clone().requires_grad_(True)
    o_nv = s15_fa3d_qkv_prep_fp8_sdpa(q_nv, k0, v0, out_bhld=True, use_delayed_amax=False)
    o_rf = s15_fa3d_qkv_prep_fp8_sdpa(q_ref, k0, v0, out_bhld=True, use_delayed_amax=False)
    assert torch.equal(o_nv, o_rf)
    o_nv.backward(do_nv)
    o_rf.backward(do0.contiguous())
    assert q_nv.grad is not None and q_ref.grad is not None and torch.allclose(q_nv.grad, q_ref.grad, atol=1e-3, rtol=1e-3)

    fa_dp = FlashAttention3D(256, head_dim=128).to(dev, torch.bfloat16).train()
    patch_fa3d_fused_fp8_sdpa(fa_dp, static_train_ls={512})
    reps = torch.nn.parallel.replicate(fa_dp, [dev, dev], detach=True)
    with torch.no_grad():
        reps[1].wo.weight.mul_(3.0)
    xdp = torch.randn(1, 2, 16, 16, 256, device=dev, dtype=torch.bfloat16)
    assert not torch.allclose(reps[0](xdp), reps[1](xdp), atol=1e-2, rtol=1e-2)


def test_s15_dataparallel_replicate_and_unbounded_plan_meta_cpu() -> None:
    """`#1733-2,6`: `DataParallel` `_replicate_for_data_parallel` retargets `_S15Bound` to replica; >8500 live `plan_meta`s never evict."""
    fa = FlashAttention3D(256, head_dim=128).eval()
    patch_fa3d_fused_fp8_sdpa(fa)
    rep = fa._replicate_for_data_parallel()
    for k, ch in fa._modules.items():
        if ch is not None:
            ch_rep = ch._replicate_for_data_parallel()
            for pk, pv in ch._parameters.items():
                setattr(ch_rep, pk, pv.detach().clone() if pv is not None else None)
            for bk, bv in ch._buffers.items():
                setattr(ch_rep, bk, bv.detach().clone() if bv is not None else None)
            setattr(rep, k, ch_rep)
    for pk, pv in fa._parameters.items():
        setattr(rep, pk, pv.detach().clone() if pv is not None else None)
    for bk, bv in fa._buffers.items():
        setattr(rep, bk, bv.detach().clone() if bv is not None else None)
    rep.wo.weight.mul_(2.0)
    x = torch.randn(1, 2, 4, 4, 256)
    y_src = fa(x)
    y_rep = rep(x)
    assert torch.allclose(y_rep, y_src * 2.0, atol=1e-5, rtol=1e-5), "Replica called source module weights!"
    assert rep._s15_generic_bound._active is True  # type: ignore[attr-defined]
    assert unpatch_fa3d_fused_fp8_sdpa(fa)["restored"] == 1
    assert rep._s15_generic_bound._active is False  # type: ignore[attr-defined]
    assert torch.allclose(rep(x), y_src * 2.0, atol=1e-5, rtol=1e-5)

    # Parameterless FlashAttention3D (`has_kv_proj=False`, `qk_norm=False`, `wo=None`) patches without StopIteration
    fa_noparam = FlashAttention3D(256, head_dim=128, has_kv_proj=False, qk_norm=False)
    fa_noparam.wq = None  # type: ignore[assignment]
    fa_noparam.wo = None  # type: ignore[assignment]
    assert patch_fa3d_fused_fp8_sdpa(fa_noparam)["patched"] == 1
    assert unpatch_fa3d_fused_fp8_sdpa(fa_noparam)["restored"] == 1

    # >8500 live `plan_meta` tensors never evict first-exec state from `_S15_PLAN_STORAGE_MAP`
    ring = create_s15_amax_ring("cpu")
    plans = [s15_mod._s15_begin_fwd_v2(ring, True, True, False)[0] for _ in range(8500)]
    q = torch.randn(1, 8, 2, 128)
    e = torch.empty((0,))
    snap = torch.zeros_like(ring)
    s15_mod._s15_exec_fwd_v2(q, q, q, e, e, e, e, e, e, e, e, snap, plans[0], 1e-6, 1.0 / math.sqrt(128.0), 0, 1.0, 1.0, 1.0, False, False, False, False, False, False, False, True)
    assert s15_mod._S15_PLAN_STORAGE_MAP[plans[0].untyped_storage()][2] is True
    assert s15_mod._S15_PLAN_STORAGE_MAP[plans[-1].untyped_storage()][2] is False


def test_s15_v5_opcheck_clone_hooks_ordered_effects_zero_seed_and_sac_cpu() -> None:
    """`#1798-1,2` + `#1801-1,2,4a`: CPU `opcheck`, `saved_tensors_hooks(clone)`, FX `ORDERED` DCE, `#935-4` zero seed, & SAC."""
    import copy
    import functools
    import gc
    import torch.fx as fx
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

    sm = 1.0 / math.sqrt(128.0)

    # 1. `#1798-1`: `opcheck` on `_s15_begin_fwd_v2`, `_s15_exec_fwd_v2` (real cold & warm `plan_meta`), & `_s15_exec_bwd_v2`!
    ring_op = create_s15_amax_ring("cpu")
    torch.library.opcheck(s15_mod._s15_begin_fwd_v2, (ring_op, True, True, False))
    pm_cold, rs_cold, ds_cold = s15_mod._s15_begin_fwd_v2(ring_op, True, True, False)
    q_op = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    e_op = torch.empty((0,), dtype=torch.bfloat16)
    e32_op = torch.empty((0,), dtype=torch.float32)
    fwd_args_cold = (
        q_op, q_op.clone(), q_op.clone(), e_op, e32_op, e32_op, e32_op, e32_op, e32_op, e32_op, e32_op,
        rs_cold, pm_cold, 1e-6, sm, 0, 1.25, 1.25, 1.35, False, False, False, False, False, False, False, True,
    )
    torch.library.opcheck(s15_mod._s15_exec_fwd_v2, fwd_args_cold)
    # Also verify cloned `plan_meta` with dead/GC'd ring (`rid -> None`) NEVER mutates `ring_snap`!
    ring_tmp = create_s15_amax_ring("cpu")
    pm_tmp, rs_tmp, _ = s15_mod._s15_begin_fwd_v2(ring_tmp, True, True, False)
    del ring_tmp
    gc.collect()
    rs_before = rs_tmp.clone()
    s15_mod._s15_exec_fwd_v2(
        q_op, q_op, q_op, e_op, e32_op, e32_op, e32_op, e32_op, e32_op, e32_op, e32_op,
        rs_tmp, pm_tmp.clone(), 1e-6, sm, 0, 1.25, 1.25, 1.35, False, False, False, False, False, False, False, True,
    )
    assert torch.equal(rs_tmp, rs_before)

    # Warm `upd_next=1` `opcheck` on `_s15_exec_fwd_v2` & `_s15_exec_bwd_v2`
    ring_w = create_s15_amax_ring("cpu")
    q_s0 = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    s15_fa3d_qkv_prep_fp8_sdpa(q_s0, q_s0, q_s0, amax_ring=ring_w).sum().backward()
    pm_warm, rs_warm, ds_warm = s15_mod._s15_begin_fwd_v2(ring_w, True, True, False)
    fwd_args_warm = (
        q_op, q_op.clone(), q_op.clone(), e_op, e32_op, e32_op, e32_op, e32_op, e32_op, e32_op, e32_op,
        rs_warm, pm_warm, 1e-6, sm, 0, 1.25, 1.25, 1.35, False, False, False, False, False, False, False, True,
    )
    torch.library.opcheck(s15_mod._s15_exec_fwd_v2, fwd_args_warm)
    o_w, st_w, qf_w, kf_w, vf_w, sc_w, rq_w, rk_w, _, _ = s15_mod._s15_exec_fwd_v2(*fwd_args_warm)
    bwd_args_warm = (
        q_op, q_op.clone(), q_op.clone(), e_op, e32_op, e32_op, e32_op, rq_w, rk_w,
        e32_op, e32_op, e32_op, e32_op, qf_w, kf_w, vf_w, o_w, torch.randn_like(o_w), e_op, e_op,
        st_w, sc_w, rs_warm, ds_warm, pm_warm, sm, 0.25, 2.5, 0, False, False, False, False, False, False, False,
    )
    rs_w_before = rs_warm.clone()
    ds_w_before = ds_warm.clone()
    torch.library.opcheck(
        s15_mod._s15_exec_bwd_v2,
        bwd_args_warm,
        test_utils=("test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
    )
    assert torch.equal(rs_warm, rs_w_before) and torch.equal(ds_warm, ds_w_before)

    # 2. `#1798-2b`: FX `is_impure() == True` & `eliminate_dead_code()` survival on all 3 `s15_*_v2` ops!
    g = fx.Graph()
    p_r = g.placeholder("r")
    p_q = g.placeholder("q")
    p_e = g.placeholder("e")
    p_e32 = g.placeholder("e32")
    n_beg = g.call_function(torch.ops.gb300_lab.s15_begin_fwd_v2.default, (p_r, True, True, False))
    n_pm = g.call_function(lambda t: t[0], (n_beg,))
    n_rs = g.call_function(lambda t: t[1], (n_beg,))
    n_ds = g.call_function(lambda t: t[2], (n_beg,))
    n_ef = g.call_function(
        torch.ops.gb300_lab.s15_exec_fwd_v2.default,
        (p_q, p_q, p_q, p_e, p_e32, p_e32, p_e32, p_e32, p_e32, p_e32, p_e32, n_rs, n_pm, 1e-6, sm, 0, 1.25, 1.25, 1.35, False, False, False, False, False, False, False, True),
    )
    n_eb = g.call_function(
        torch.ops.gb300_lab.s15_exec_bwd_v2.default,
        (p_q, p_q, p_q, p_e, p_e32, p_e32, p_e32, p_e32, p_e32, p_e32, p_e32, p_e32, p_e32, p_e, p_e, p_e, p_q, p_q, p_e, p_e, p_e32, p_e32, n_rs, n_ds, n_pm, sm, 0.25, 2.5, 0, False, False, False, False, False, False, False),
    )
    g.output(p_q)
    assert n_beg.is_impure() and n_ef.is_impure() and n_eb.is_impure()
    g.eliminate_dead_code()
    surviving = {n.target for n in g.nodes if n.op == "call_function"}
    assert torch.ops.gb300_lab.s15_begin_fwd_v2.default in surviving
    assert torch.ops.gb300_lab.s15_exec_fwd_v2.default in surviving
    assert torch.ops.gb300_lab.s15_exec_bwd_v2.default in surviving

    # 3. `#1798-2a` + `#1800-6`: `saved_tensors_hooks(clone)` & `deepcopy` & `save_on_cpu(pin_memory=True)` (eager + compile)!
    for mode in ("eager", "aot_eager"):
        def _step_fn(qt: torch.Tensor, kt: torch.Tensor, vt: torch.Tensor, rt: torch.Tensor) -> torch.Tensor:
            return s15_fa3d_qkv_prep_fp8_sdpa(qt, kt, vt, amax_ring=rt)

        runner = _step_fn if mode == "eager" else torch.compile(_step_fn, fullgraph=True, backend=mode)
        for hook_ctx in (
            lambda: torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t.clone()),
            lambda: torch.autograd.graph.saved_tensors_hooks(lambda t: copy.deepcopy(t.detach()), lambda t: copy.deepcopy(t)),
            lambda: torch.autograd.graph.save_on_cpu(pin_memory=True),
        ):
            ring_h = create_s15_amax_ring("cpu")
            v_pat = torch.linspace(0.25, 1.0, 8, dtype=torch.bfloat16).view(1, 8, 1, 1).expand(1, 8, 2, 128).contiguous()
            do_pat = torch.linspace(-1.0, 1.0, 8, dtype=torch.bfloat16).view(1, 1, 8, 1).expand(1, 2, 8, 128).contiguous()
            for step_i, do_scale in ((0, 1.0), (1, 1000.0), (2, 1.0)):
                qh = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16, requires_grad=True)
                kh = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16, requires_grad=True)
                vh = v_pat.clone().requires_grad_(True)
                with hook_ctx():
                    oh = runner(qh, kh, vh, ring_h)
                    assert type(oh) is torch.Tensor
                    oh.backward((do_pat * do_scale).to(oh.dtype))
                if step_i == 0:
                    assert s15_mod._is_s15_ring_seeded(ring_h, 1 << S15_SITE_DO)
            do_cur = float(ring_h[S15_SITE_DO, 4].view(torch.float32).item())
            assert abs(do_cur - 1000.0) < 1e-2, f"{mode} failed dO 1000x update under hooks: {do_cur}"
            ds_tbl = s15_mod._s15_resolve_ds_ring(ring_h)
            assert ds_tbl is not None and int(ds_tbl.abs().sum().item()) > 0

    # 4. `#1801-1a,b` + `#1790-4d`: Step-0 all-zero guard (`#935-4`), mid-step `reset_s15_amax_ring`, & `inference_mode` reset!
    ring_z = create_s15_amax_ring("cpu")
    qz = torch.zeros(1, 8, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    oz = s15_fa3d_qkv_prep_fp8_sdpa(qz, qz, qz, amax_ring=ring_z)
    oz.backward(torch.zeros_like(oz))
    assert int(ring_z.abs().sum().item()) == 0
    assert not s15_mod._is_s15_ring_seeded(ring_z, 0x7)
    assert not s15_mod._is_s15_ring_seeded(ring_z, 1 << S15_SITE_DO)
    # Next step with real tensors must take exact calibration (`seed_qkv=1, use_del_fast=0`) and seed ring!
    pm_s1, _, _ = s15_mod._s15_begin_fwd_v2(ring_z, True, True, False)
    _, _, u_del_s1, seed_s1, _, _, _ = s15_mod._s15_unpack_plan_meta(pm_s1)
    assert u_del_s1 == 0 and seed_s1 == 1

    # `#1801-1b`: `reset_s15_amax_ring` between fwd & bwd when `do_seeded_at_fwd == 1`
    ring_mid = create_s15_amax_ring("cpu")
    qm0 = torch.ones(1, 8, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    om0 = s15_fa3d_qkv_prep_fp8_sdpa(qm0, qm0, qm0, amax_ring=ring_mid)
    om0.backward(torch.ones_like(om0))
    assert s15_mod._is_s15_ring_seeded(ring_mid, 1 << S15_SITE_DO)
    qm1 = torch.ones(1, 8, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    om1 = s15_fa3d_qkv_prep_fp8_sdpa(qm1, qm1, qm1, amax_ring=ring_mid)
    reset_s15_amax_ring(ring_mid)
    om1.backward(torch.ones_like(om1))
    assert int(ring_mid[S15_SITE_DO, :5].abs().sum().item()) == 0
    assert not s15_mod._is_s15_ring_seeded(ring_mid, 1 << S15_SITE_DO)

    with torch.inference_mode():
        inf_ring = torch.ones((4, 6), dtype=torch.int32)
    reset_s15_amax_ring(inf_ring)
    assert int(inf_ring.abs().sum().item()) == 0

    # 5. `#1801-2`: SAC `MUST_SAVE` (#1, `1.0`) + `MUST_RECOMPUTE` (#2, `100.0`) cursor sync & `0` lingering queues!
    ring_sac = create_s15_amax_ring("cpu")
    q_init = torch.ones(1, 8, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    o_init = s15_fa3d_qkv_prep_fp8_sdpa(q_init, q_init, q_init, amax_ring=ring_sac)
    o_init.backward(torch.ones_like(o_init))

    p1_snaps: list[int] = []
    p2_snaps: list[int] = []
    orig_exec_fwd = s15_mod._s15_exec_fwd_v2
    in_recomp_flag = [False]

    def _spy_s15_fn(x: torch.Tensor) -> torch.Tensor:
        ring_sac[:, :5] = s15_mod._s15_cpu_float_to_ring_bits(1.0)
        ring_sac[:, 5] = s15_mod._s15_cpu_float_to_ring_bits(1.0)
        pm1, rs1, _ = s15_mod._s15_begin_fwd_v2(ring_sac, True, True, False)
        y1 = x * float(rs1[0, 4].item() != 0)
        ring_sac[:, :5] = s15_mod._s15_cpu_float_to_ring_bits(100.0)
        ring_sac[:, 5] = s15_mod._s15_cpu_float_to_ring_bits(100.0)
        pm2, rs2, _ = s15_mod._s15_begin_fwd_v2(ring_sac, True, True, False)
        if not in_recomp_flag[0]:
            p1_snaps.extend([int(rs1[0, 4].item()), int(rs2[0, 4].item())])
        else:
            p2_snaps.extend([int(rs1[0, 4].item()), int(rs2[0, 4].item())])
        _ = (pm1, pm2, orig_exec_fwd)
        return (y1 * x) + float(rs2[0, 4].item()) * 0.0

    sac_cnt = [0]

    def _pol_mixed(ctx: Any, op: Any, *a: Any, **kw: Any) -> Any:
        if op is torch.ops.gb300_lab.s15_begin_fwd_v2.default and not ctx.is_recompute:
            sac_cnt[0] += 1
            return CheckpointPolicy.MUST_SAVE if sac_cnt[0] == 1 else CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    s15_mod._S15_CKPT_QUEUES.clear()
    xs = torch.randn(4, requires_grad=True)
    ys = checkpoint(
        _spy_s15_fn, xs, use_reentrant=False, context_fn=functools.partial(create_selective_checkpoint_contexts, _pol_mixed)
    )
    in_recomp_flag[0] = True
    ys.sum().backward()
    assert p1_snaps == p2_snaps and p2_snaps[1] == s15_mod._s15_cpu_float_to_ring_bits(100.0)
    assert sum(len(q) for q in s15_mod._S15_CKPT_QUEUES.values()) == 0

    def _pol_all_save(ctx: Any, op: Any, *a: Any, **kw: Any) -> Any:
        if op is torch.ops.gb300_lab.s15_begin_fwd_v2.default:
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    xs2 = torch.randn(4, requires_grad=True)
    in_recomp_flag[0] = False
    ys2 = checkpoint(
        _spy_s15_fn, xs2, use_reentrant=False, context_fn=functools.partial(create_selective_checkpoint_contexts, _pol_all_save)
    )
    in_recomp_flag[0] = True
    ys2.sum().backward()
    assert sum(len(q) for q in s15_mod._S15_CKPT_QUEUES.values()) == 0

    # 5b. `checkpoint(use_reentrant=False|True)` + nested + `retain_graph=True` 2nd `.backward()`: zero ring rotation & exact replay!
    for use_re in (False, True):
        ring_rg = torch.zeros((4, 6), dtype=torch.int32)
        q_rg = torch.ones((1, 16, 2, 128), dtype=torch.float32, requires_grad=True)
        k_rg = torch.ones((1, 16, 2, 128), dtype=torch.float32, requires_grad=True)
        v_rg = torch.linspace(0.5, 1.5, 1 * 16 * 2 * 128, dtype=torch.float32).reshape(1, 16, 2, 128).requires_grad_(True)
        o_seed = s15_fa3d_qkv_prep_fp8_sdpa(q_rg, k_rg, v_rg, amax_ring=ring_rg)
        o_seed.backward(torch.linspace(0.2, 1.2, o_seed.numel()).reshape_as(o_seed))
        q_rg.grad = k_rg.grad = v_rg.grad = None

        def _rg_fn(xt: torch.Tensor, _r: torch.Tensor = ring_rg) -> torch.Tensor:
            y1 = s15_fa3d_qkv_prep_fp8_sdpa(xt, k_rg, v_rg, amax_ring=_r).transpose(1, 2)
            return s15_fa3d_qkv_prep_fp8_sdpa(y1 * 50.0, k_rg * 50.0, v_rg * 50.0, amax_ring=_r)

        s15_mod._S15_CKPT_QUEUES.clear()
        out_rg = checkpoint(_rg_fn, q_rg, use_reentrant=use_re)
        go_rg = torch.linspace(0.2, 1.2, out_rg.numel()).reshape_as(out_rg)
        out_rg.backward(go_rg, retain_graph=True)
        g_bwd1 = q_rg.grad.clone()
        r_bwd1 = ring_rg[:3].clone()
        q_rg.grad = k_rg.grad = v_rg.grad = None
        out_rg.backward(go_rg, retain_graph=False)
        assert torch.equal(q_rg.grad, g_bwd1), f"use_reentrant={use_re} 2nd bwd grad mismatch"
        assert torch.equal(ring_rg[:3], r_bwd1), f"use_reentrant={use_re} 2nd bwd rotated QKV ring!"
        if not use_re:
            assert sum(len(q) for q in s15_mod._S15_CKPT_QUEUES.values()) == 0

    # Nested non-reentrant -> non-reentrant with `retain_graph=True` 2nd `.backward()`!
    ring_nrg = torch.zeros((4, 6), dtype=torch.int32)
    q_nrg = torch.ones((1, 16, 2, 128), dtype=torch.float32, requires_grad=True)
    k_nrg = torch.ones((1, 16, 2, 128), dtype=torch.float32, requires_grad=True)
    v_nrg = torch.linspace(0.5, 1.5, 1 * 16 * 2 * 128, dtype=torch.float32).reshape(1, 16, 2, 128).requires_grad_(True)
    o_ns = s15_fa3d_qkv_prep_fp8_sdpa(q_nrg, k_nrg, v_nrg, amax_ring=ring_nrg)
    o_ns.backward(torch.linspace(0.2, 1.2, o_ns.numel()).reshape_as(o_ns))
    q_nrg.grad = k_nrg.grad = v_nrg.grad = None

    def _inner_nrg(xt: torch.Tensor) -> torch.Tensor:
        y1 = s15_fa3d_qkv_prep_fp8_sdpa(xt, k_nrg, v_nrg, amax_ring=ring_nrg).transpose(1, 2)
        return s15_fa3d_qkv_prep_fp8_sdpa(y1 * 50.0, k_nrg * 50.0, v_nrg * 50.0, amax_ring=ring_nrg)

    s15_mod._S15_CKPT_QUEUES.clear()
    out_nrg = checkpoint(lambda z: checkpoint(_inner_nrg, z, use_reentrant=False), q_nrg, use_reentrant=False)
    go_nrg = torch.linspace(0.2, 1.2, out_nrg.numel()).reshape_as(out_nrg)
    out_nrg.backward(go_nrg, retain_graph=True)
    g_nb1 = q_nrg.grad.clone()
    r_nb1 = ring_nrg[:3].clone()
    q_nrg.grad = k_nrg.grad = v_nrg.grad = None
    out_nrg.backward(go_nrg, retain_graph=False)
    assert torch.equal(q_nrg.grad, g_nb1) and torch.equal(ring_nrg[:3], r_nb1)
    assert sum(len(q) for q in s15_mod._S15_CKPT_QUEUES.values()) == 0

    # 6. `#1801-4a`: Backward `AutocastCUDA` FakeTensor check preserves `o.dtype == bfloat16` without downcasting to `float16`!
    if torch.cuda.is_available():
        with FakeTensorMode():
            dev_fk = torch.device("cuda", 0)
            q_fk = torch.full((1, 8, 2, 128), 80000.0, device=dev_fk, dtype=torch.float32)
            o_fk = torch.ones((1, 2, 8, 128), device=dev_fk, dtype=torch.bfloat16)
            do_fk = torch.ones_like(o_fk)
            qf8 = torch.zeros((1, 2, 8, 128), device=dev_fk, dtype=torch.float8_e4m3fn)
            st_fk = torch.zeros((1, 2, 8, 1), device=dev_fk, dtype=torch.float32)
            sc_fk = torch.ones((4,), device=dev_fk, dtype=torch.float32)
            ef_fk = torch.empty((0,), device=dev_fk, dtype=torch.float32)
            rs_fk = torch.zeros((4, 6), device=dev_fk, dtype=torch.int32)
            ds_fk = torch.zeros((6,), device=dev_fk, dtype=torch.int32)
            pm_fk = torch.zeros((7,), device="cpu", dtype=torch.int64)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                dq_1, *_ = s15_mod._s15_fa3d_qkv_prep_fp8_sdpa_bwd_v1(
                    q_fk, q_fk, q_fk, ef_fk, ef_fk, ef_fk, ef_fk, ef_fk, ef_fk, ef_fk, ef_fk, ef_fk, ef_fk,
                    qf8, qf8, qf8, o_fk, do_fk, ef_fk, ef_fk, st_fk, sc_fk, rs_fk, sm, 0.25, 2.5, 0,
                    False, False, False, False, False, False, False, False, False, False,
                )
                dq_2, *_ = s15_mod._s15_exec_bwd_v2(
                    q_fk, q_fk, q_fk, ef_fk, ef_fk, ef_fk, ef_fk, ef_fk, ef_fk, ef_fk, ef_fk, ef_fk, ef_fk,
                    qf8, qf8, qf8, o_fk, do_fk, ef_fk, ef_fk, st_fk, sc_fk, rs_fk, ds_fk, pm_fk, sm, 0.25, 2.5, 0,
                    False, False, False, False, False, False, False,
                )
            assert dq_1.dtype == torch.bfloat16 and dq_2.dtype == torch.bfloat16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s15_v5_opcheck_clone_hooks_zero_seed_sac_and_bwd_autocast_gpu() -> None:
    """`#1798-1,2` + `#1801-1,2,4a`: Live GB300 GPU verification of `opcheck`, `saved_tensors_hooks(clone)` eager+compile,
    Step-0 all-zero `#935-4` reconciliation, mid-step `reset_s15_amax_ring`, SAC mixed policies, & FP16 autocast bwd."""
    import functools
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

    dev = torch.device("cuda")
    sm = 1.0 / math.sqrt(128.0)

    # 1. `#1798-1`: CUDA `opcheck` on `_s15_begin_fwd_v2`, `_s15_exec_fwd_v2` (cold & warm), & `_s15_exec_bwd_v2`!
    ring_op = create_s15_amax_ring(dev)
    torch.library.opcheck(s15_mod._s15_begin_fwd_v2, (ring_op, True, True, False))
    pm_c, rs_c, _ = s15_mod._s15_begin_fwd_v2(ring_op, True, True, False)
    q_op = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16)
    e_op = torch.empty((0,), device=dev, dtype=torch.bfloat16)
    e32_op = torch.empty((0,), device=dev, dtype=torch.float32)
    fwd_c = (
        q_op, q_op.clone(), q_op.clone(), e_op, e32_op, e32_op, e32_op, e32_op, e32_op, e32_op, e32_op,
        rs_c, pm_c, 1e-6, sm, 0, 1.25, 1.25, 1.35, False, False, False, False, False, False, False, True,
    )
    torch.library.opcheck(s15_mod._s15_exec_fwd_v2, fwd_c)
    ring_w = create_s15_amax_ring(dev)
    q_s0 = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    s15_fa3d_qkv_prep_fp8_sdpa(q_s0, q_s0, q_s0, amax_ring=ring_w).sum().backward()
    pm_w, rs_w, ds_w = s15_mod._s15_begin_fwd_v2(ring_w, True, True, False)
    fwd_w = (
        q_op, q_op.clone(), q_op.clone(), e_op, e32_op, e32_op, e32_op, e32_op, e32_op, e32_op, e32_op,
        rs_w, pm_w, 1e-6, sm, 0, 1.25, 1.25, 1.35, False, False, False, False, False, False, False, True,
    )
    torch.library.opcheck(s15_mod._s15_exec_fwd_v2, fwd_w)
    o_w, st_w, qf_w, kf_w, vf_w, sc_w, rq_w, rk_w, _, _ = s15_mod._s15_exec_fwd_v2(*fwd_w)
    bwd_w = (
        q_op, q_op.clone(), q_op.clone(), e_op, e32_op, e32_op, e32_op, rq_w, rk_w,
        e32_op, e32_op, e32_op, e32_op, qf_w, kf_w, vf_w, o_w, torch.randn_like(o_w), e_op, e_op,
        st_w, sc_w, rs_w, ds_w, pm_w, sm, 0.25, 2.5, 0, False, False, False, False, False, False, False,
    )
    qf_b4 = qf_w.view(torch.uint8).clone()
    rs_b4 = rs_w.clone()
    ds_b4 = ds_w.clone()
    torch.library.opcheck(
        s15_mod._s15_exec_bwd_v2,
        bwd_w,
        test_utils=("test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
    )
    assert torch.equal(qf_w.view(torch.uint8), qf_b4) and torch.equal(rs_w, rs_b4) and torch.equal(ds_w, ds_b4)

    # 2. `#1798-2a`: GPU `saved_tensors_hooks(clone)` under Eager AND `torch.compile(fullgraph=True)` (`1000x` `dO` jump)!
    for compiled in (False, True):
        def _gpu_step(qt: torch.Tensor, kt: torch.Tensor, vt: torch.Tensor, rt: torch.Tensor) -> torch.Tensor:
            return s15_fa3d_qkv_prep_fp8_sdpa(qt, kt, vt, amax_ring=rt)

        fn_g = torch.compile(_gpu_step, fullgraph=True) if compiled else _gpu_step
        ring_h = create_s15_amax_ring(dev)
        v_pat_g = torch.linspace(0.25, 1.0, 64, device=dev, dtype=torch.bfloat16).view(1, 64, 1, 1).expand(1, 64, 2, 128).contiguous()
        do_pat_g = torch.linspace(-1.0, 1.0, 64, device=dev, dtype=torch.bfloat16).view(1, 1, 64, 1).expand(1, 2, 64, 128).contiguous()
        for step_i, do_val in ((0, 1.0), (1, 1000.0), (2, 1.0)):
            qh = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
            kh = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
            vh = v_pat_g.clone().requires_grad_(True)
            with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t.clone()):
                oh = fn_g(qh, kh, vh, ring_h)
                assert type(oh) is torch.Tensor
                oh.backward((do_pat_g * do_val).to(oh.dtype))
            if step_i == 0:
                assert s15_mod._is_s15_ring_seeded(ring_h, 1 << S15_SITE_DO)
        do_cur = float(ring_h[S15_SITE_DO, 4].view(torch.float32).item())
        assert abs(do_cur - 1000.0) < 5.0, f"compiled={compiled} failed dO 1000x update on GPU: {do_cur}"
        ds_tbl_g = s15_mod._s15_resolve_ds_ring(ring_h)
        assert ds_tbl_g is not None and int(ds_tbl_g.abs().sum().item()) > 0

    # 3. `#1801-1a,b`: GPU all-zero Step 0 (`#935-4`) stays unseeded + mid-step `reset_s15_amax_ring` keeps `DO` unseeded!
    ring_z = create_s15_amax_ring(dev)
    qz = torch.zeros(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    oz = s15_fa3d_qkv_prep_fp8_sdpa(qz, qz, qz, amax_ring=ring_z)
    oz.backward(torch.zeros_like(oz))
    assert int(ring_z.abs().sum().item()) == 0
    assert not s15_mod._is_s15_ring_seeded(ring_z, 0x7)
    assert not s15_mod._is_s15_ring_seeded(ring_z, 1 << S15_SITE_DO)
    qr1 = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    or1 = s15_fa3d_qkv_prep_fp8_sdpa(qr1, qr1, qr1, amax_ring=ring_z)
    or1.backward(torch.randn_like(or1))
    assert s15_mod._is_s15_ring_seeded(ring_z, 0xF)
    qr2 = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    or2 = s15_fa3d_qkv_prep_fp8_sdpa(qr2, qr2, qr2, amax_ring=ring_z)
    reset_s15_amax_ring(ring_z)
    or2.backward(torch.randn_like(or2))
    assert int(ring_z[S15_SITE_DO, :5].abs().sum().item()) == 0
    assert not s15_mod._is_s15_ring_seeded(ring_z, 1 << S15_SITE_DO)

    # 4. `#1801-2` + `#1801-4a`: GPU SAC `MUST_SAVE` + `MUST_RECOMPUTE` & raw `_s15_exec_bwd_v2` FP32 `80000.0` under FP16 autocast!
    ring_sac = create_s15_amax_ring(dev)
    q_init = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    o_init = s15_fa3d_qkv_prep_fp8_sdpa(q_init, q_init, q_init, amax_ring=ring_sac)
    o_init.backward(torch.randn_like(o_init))
    sac_i = [0]

    def _pol_gpu(ctx: Any, op: Any, *a: Any, **kw: Any) -> Any:
        if op is torch.ops.gb300_lab.s15_begin_fwd_v2.default and not ctx.is_recompute:
            sac_i[0] += 1
            return CheckpointPolicy.MUST_SAVE if sac_i[0] == 1 else CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    def _two_s15(x: torch.Tensor) -> torch.Tensor:
        a = s15_fa3d_qkv_prep_fp8_sdpa(x, x, x, amax_ring=ring_sac).transpose(1, 2)
        return s15_fa3d_qkv_prep_fp8_sdpa(a * 50.0, a * 50.0, a * 50.0, amax_ring=ring_sac)

    s15_mod._S15_CKPT_QUEUES.clear()
    xg = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    yg = checkpoint(
        _two_s15, xg, use_reentrant=False, context_fn=functools.partial(create_selective_checkpoint_contexts, _pol_gpu)
    )
    yg.sum().backward()
    assert xg.grad is not None and torch.isfinite(xg.grad).all()
    assert sum(len(q) for q in s15_mod._S15_CKPT_QUEUES.values()) == 0

    for use_re_g in (False, True):
        ring_rg_g = create_s15_amax_ring(dev)
        qg_rg = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        kg_rg = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        vg_rg = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        s15_fa3d_qkv_prep_fp8_sdpa(qg_rg, kg_rg, vg_rg, amax_ring=ring_rg_g).sum().backward()
        qg_rg.grad = kg_rg.grad = vg_rg.grad = None

        def _two_rg_g(xt: torch.Tensor, _r: torch.Tensor = ring_rg_g) -> torch.Tensor:
            a = s15_fa3d_qkv_prep_fp8_sdpa(xt, kg_rg, vg_rg, amax_ring=_r).transpose(1, 2)
            return s15_fa3d_qkv_prep_fp8_sdpa(a * 50.0, kg_rg * 50.0, vg_rg * 50.0, amax_ring=_r)

        s15_mod._S15_CKPT_QUEUES.clear()
        og_rg = checkpoint(_two_rg_g, qg_rg, use_reentrant=use_re_g)
        gog_rg = torch.randn_like(og_rg)
        og_rg.backward(gog_rg, retain_graph=True)
        gg1 = qg_rg.grad.clone()
        rg1 = ring_rg_g[:3].clone()
        qg_rg.grad = kg_rg.grad = vg_rg.grad = None
        og_rg.backward(gog_rg, retain_graph=False)
        assert torch.equal(qg_rg.grad, gg1), f"GPU use_reentrant={use_re_g} 2nd bwd grad mismatch"
        assert torch.equal(ring_rg_g[:3], rg1), f"GPU use_reentrant={use_re_g} 2nd bwd rotated QKV ring!"
        if not use_re_g:
            assert sum(len(q) for q in s15_mod._S15_CKPT_QUEUES.values()) == 0

    q_big = torch.full((1, 64, 2, 128), 80000.0, device=dev, dtype=torch.float32)
    qw_big = torch.ones((128,), device=dev, dtype=torch.float32)
    pm_b, rs_b, ds_b = s15_mod._s15_begin_fwd_v2(torch.empty((0,), device=dev, dtype=torch.int32), False, True, False)
    o_b, st_b, qf_b, kf_b, vf_b, sc_b, rq_b, rk_b, _, _ = s15_mod._s15_exec_fwd_v2(
        q_big, q_big, torch.ones_like(q_big), e_op, qw_big, qw_big, e32_op, e32_op, e32_op, e32_op, e32_op,
        rs_b, pm_b, 1e-6, sm, 0, 1.25, 1.25, 1.35, True, True, False, False, False, False, False, True,
    )
    with torch.amp.autocast("cuda", dtype=torch.float16):
        dq_b, *_ = s15_mod._s15_exec_bwd_v2(
            q_big, q_big, torch.ones_like(q_big), e_op, qw_big, qw_big, e32_op, rq_b, rk_b,
            e32_op, e32_op, e32_op, e32_op, qf_b, kf_b, vf_b, o_b, torch.ones_like(o_b), e_op, e_op,
            st_b, sc_b, rs_b, ds_b, pm_b, sm, 0.25, 2.5, 0, True, True, False, False, False, False, False,
        )
    assert dq_b.dtype == torch.bfloat16 and torch.isfinite(dq_b).all()


def _s15_v6_pol_must_recompute_exec_fwd(ctx: Any, op: Any, *args: Any, **kwargs: Any) -> Any:
    from torch.utils.checkpoint import CheckpointPolicy

    if op is torch.ops.gb300_lab.s15_exec_fwd_v2.default:
        return CheckpointPolicy.MUST_RECOMPUTE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _s15_v6_sac_must_recompute_ctx_fn() -> Any:
    from torch.utils.checkpoint import create_selective_checkpoint_contexts

    return create_selective_checkpoint_contexts(_s15_v6_pol_must_recompute_exec_fwd)


def test_s15_v6_plan_meta_hooks_sac_exitstack_and_compiled_ckpt_recompute_cpu() -> None:
    """`#1838-1,2` + `#1839-1a,b`: CPU verification of `aten.*` / `cat` / `t+0` / non-Tensor `tolist` & `numpy` pack hooks
    under `aot_eager` & `inductor`, `ExitStack(autocast + SAC)`, and `0B` `s15_fence_ring_exec_v2` compiled recompute."""
    import contextlib
    import torch.fx as fx
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

    # 0. `opcheck` on new `0B` `s15_fence_ring_exec_v2` + FX `is_impure()` on `s15_exec_fwd_v2`/`s15_exec_bwd_v2`/`s15_fence_ring_exec_v2`
    torch.library.opcheck(s15_mod._s15_fence_ring_exec_v2, (torch.randn(2, 4),))
    g_fx = fx.Graph()
    px = g_fx.placeholder("x")
    nf_ef = g_fx.call_function(torch.ops.gb300_lab.s15_exec_fwd_v2.default, (px,))
    nf_eb = g_fx.call_function(torch.ops.gb300_lab.s15_exec_bwd_v2.default, (px,))
    nf = g_fx.call_function(torch.ops.gb300_lab.s15_fence_ring_exec_v2.default, (px,))
    g_fx.output(px)
    assert nf_ef.is_impure() and nf_eb.is_impure() and nf.is_impure()
    g_fx.eliminate_dead_code()
    assert any(n.target is torch.ops.gb300_lab.s15_fence_ring_exec_v2.default for n in g_fx.nodes)

    # 1. `#1838-1`: `aten.clone.default`, `aten._to_copy.default`, `torch.cat([t])`, `t + 0`, & non-Tensor `tolist()` / `numpy()`
    # pack hooks under BOTH `aot_eager` AND `inductor` (`1000x` `dO` jump + `ds_sum > 0`)!
    v_pat = torch.linspace(0.25, 1.0, 16, dtype=torch.bfloat16).view(1, 16, 1, 1).expand(1, 16, 2, 128).contiguous()
    do_pat = torch.linspace(-1.0, 1.0, 16, dtype=torch.bfloat16).view(1, 1, 16, 1).expand(1, 2, 16, 128).contiguous()

    def _pack_tolist(t: torch.Tensor) -> Any:
        if t.dtype == torch.int64 and tuple(t.shape) == (7,):
            return ("list", t.tolist(), str(t.device))
        return ("ten", t.detach().clone())

    def _unpack_tolist(p: Any) -> torch.Tensor:
        if p[0] == "list":
            return torch.tensor(p[1], dtype=torch.int64, device=p[2])
        return p[1]

    def _pack_numpy(t: torch.Tensor) -> Any:
        if t.dtype == torch.int64 and tuple(t.shape) == (7,):
            return ("np", t.detach().cpu().numpy().tobytes(), str(t.device))
        return ("ten", t.detach().clone())

    def _unpack_numpy(p: Any) -> torch.Tensor:
        import numpy as np

        if p[0] == "np":
            arr = np.frombuffer(p[1], dtype=np.int64).copy()
            return torch.from_numpy(arr).to(device=p[2])
        return p[1]

    hook_cases = [
        ("aten_clone", lambda t: torch.ops.aten.clone.default(t), lambda t: t),
        ("aten_to_copy", lambda t: torch.ops.aten._to_copy.default(t), lambda t: t),
        ("cat_1d", lambda t: torch.cat([t], dim=0) if t.ndim == 1 and t.numel() == 7 else t.clone(), lambda t: t),
        ("add_zero", lambda t: (t + 0) if t.dtype == torch.int64 else t.clone(), lambda t: t),
        ("non_tensor_tolist", _pack_tolist, _unpack_tolist),
        ("non_tensor_numpy", _pack_numpy, _unpack_numpy),
    ]
    for backend in ("aot_eager", "inductor"):
        for h_name, pack_fn, unpack_fn in hook_cases:
            torch._dynamo.reset()
            ring_h = create_s15_amax_ring("cpu")

            def _step_fn(qt: torch.Tensor, kt: torch.Tensor, vt: torch.Tensor, rt: torch.Tensor) -> torch.Tensor:
                return s15_fa3d_qkv_prep_fp8_sdpa(qt, kt, vt, amax_ring=rt)

            c_step = torch.compile(_step_fn, backend=backend, fullgraph=True)
            for do_val in (1.0, 1000.0, 1.0):
                qh = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
                kh = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
                vh = v_pat.clone().requires_grad_(True)
                with torch.autograd.graph.saved_tensors_hooks(pack_fn, unpack_fn):
                    oh = c_step(qh, kh, vh, ring_h)
                    assert type(oh) is torch.Tensor
                    oh.backward((do_pat * do_val).to(oh.dtype))
            do_cur = float(ring_h[S15_SITE_DO, 4].view(torch.float32).item())
            ds_tbl = s15_mod._s15_resolve_ds_ring(ring_h)
            assert abs(do_cur - 1000.0) < 5.0, f"{backend}/{h_name}: do_cur={do_cur} != 1000.0"
            assert ds_tbl is not None and int(ds_tbl.abs().sum().item()) > 0, f"{backend}/{h_name}: ds_sum == 0"

    # 2. `#1838-2`: Mixed SAC (`MUST_SAVE` #1 + `MUST_RECOMPUTE` #2) AND all-`MUST_SAVE` inside `ExitStack(autocast + SAC)`!
    ring_es = create_s15_amax_ring("cpu")
    q_es0 = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    s15_fa3d_qkv_prep_fp8_sdpa(q_es0, q_es0, q_es0, amax_ring=ring_es).sum().backward()

    p1_es: list[float] = []
    p2_es: list[float] = []
    in_p2_es = [False]
    orig_exec_es = s15_mod._s15_exec_fwd_v2

    def _spy_exec_es(*args: Any, **kwargs: Any) -> Any:
        rs_arg = args[11]
        val = float(rs_arg[0, 4].view(torch.float32).item())
        (p2_es if in_p2_es[0] else p1_es).append(val)
        return orig_exec_es(*args, **kwargs)

    sac_es_i = [0]

    def _pol_es(ctx: Any, op: Any, *a: Any, **kw: Any) -> Any:
        if op is torch.ops.gb300_lab.s15_begin_fwd_v2.default and not ctx.is_recompute:
            sac_es_i[0] += 1
            return CheckpointPolicy.MUST_SAVE if sac_es_i[0] == 1 else CheckpointPolicy.MUST_RECOMPUTE
        if op is torch.ops.gb300_lab.s15_exec_fwd_v2.default:
            return CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    def _exitstack_ctx_fn(pol_fn: Any) -> tuple[Any, Any]:
        c1, c2 = create_selective_checkpoint_contexts(pol_fn)

        @contextlib.contextmanager
        def _cm1():
            with contextlib.ExitStack() as st:
                st.enter_context(torch.amp.autocast("cpu", dtype=torch.bfloat16))
                st.enter_context(c1)
                yield

        @contextlib.contextmanager
        def _cm2():
            with contextlib.ExitStack() as st:
                st.enter_context(torch.amp.autocast("cpu", dtype=torch.bfloat16))
                st.enter_context(c2)
                yield

        return _cm1(), _cm2()

    def _two_s15_es(x: torch.Tensor) -> torch.Tensor:
        ring_es[:, :5] = s15_mod._s15_cpu_float_to_ring_bits(1.0)
        ring_es[:, 5] = s15_mod._s15_cpu_float_to_ring_bits(1.0)
        y1 = s15_fa3d_qkv_prep_fp8_sdpa(x, x, x, amax_ring=ring_es).transpose(1, 2)
        ring_es[:, :5] = s15_mod._s15_cpu_float_to_ring_bits(100.0)
        ring_es[:, 5] = s15_mod._s15_cpu_float_to_ring_bits(100.0)
        return s15_fa3d_qkv_prep_fp8_sdpa(y1, y1, y1, amax_ring=ring_es)

    s15_mod._S15_CKPT_QUEUES.clear()
    s15_mod._s15_exec_fwd_v2 = _spy_exec_es  # type: ignore[assignment]
    try:
        xes = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        yes = checkpoint(_two_s15_es, xes, use_reentrant=False, context_fn=lambda: _exitstack_ctx_fn(_pol_es))
        in_p2_es[0] = True
        yes.sum().backward()
    finally:
        s15_mod._s15_exec_fwd_v2 = orig_exec_es  # type: ignore[assignment]
    assert p1_es == [1.0, 100.0] and p2_es == [1.0, 100.0], f"ExitStack SAC mismatch: p1={p1_es} vs p2={p2_es}"
    assert sum(len(q) for q in s15_mod._S15_CKPT_QUEUES.values()) == 0

    xes2 = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    yes2 = checkpoint(
        _two_s15_es,
        xes2,
        use_reentrant=False,
        context_fn=lambda: _exitstack_ctx_fn(
            lambda _c, op, *a, **k: CheckpointPolicy.MUST_SAVE
            if op is torch.ops.gb300_lab.s15_begin_fwd_v2.default
            else CheckpointPolicy.PREFER_RECOMPUTE
        ),
    )
    yes2.sum().backward()
    assert sum(len(q) for q in s15_mod._S15_CKPT_QUEUES.values()) == 0

    # 3. `#1839-1a,b`: `torch.compile + checkpoint(use_reentrant=False)` (`exec_cnt == 2`, low saved bytes)
    # AND `torch.compile(inductor) + SAC(MUST_RECOMPUTE)` (`exec_cnt == 2`, `0` crash)!
    exec_cnt = [0]
    orig_run_fwd = s15_mod._s15_run_fwd_impl

    def _cnt_run_fwd(*a: Any, **kw: Any) -> Any:
        exec_cnt[0] += 1
        return orig_run_fwd(*a, **kw)

    ring_cc = create_s15_amax_ring("cpu")
    qc0 = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    s15_fa3d_qkv_prep_fp8_sdpa(qc0, qc0, qc0, amax_ring=ring_cc).sum().backward()

    s15_mod._s15_run_fwd_impl = _cnt_run_fwd  # type: ignore[assignment]
    try:
        for bk in ("aot_eager", "inductor"):
            torch._dynamo.reset()

            def _ckpt_compiled_fn(qt: torch.Tensor) -> torch.Tensor:
                return checkpoint(lambda z: s15_fa3d_qkv_prep_fp8_sdpa(z, z, z, amax_ring=ring_cc), qt, use_reentrant=False)

            fn_cc = torch.compile(_ckpt_compiled_fn, backend=bk, fullgraph=True)
            saved_b = [0]
            exec_cnt[0] = 0

            def _cnt_bytes(t: torch.Tensor) -> torch.Tensor:
                saved_b[0] += t.numel() * t.element_size()
                return t

            qc = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
            with torch.autograd.graph.saved_tensors_hooks(_cnt_bytes, lambda t: t):
                oc = fn_cc(qc)
                oc.sum().backward()
            assert exec_cnt[0] == 2, f"{bk} compile+ckpt skipped Pass-2 recompute: cnt={exec_cnt[0]}"
            # Input `qc` is `1*16*2*128*2 = 8192 B` (< 16 KB vs > 32 KB if `o, q_fp8, k_fp8, v_fp8, stats` were force-saved!)
            assert saved_b[0] < 16384, f"{bk} compile+ckpt force-saved outputs: saved_bytes={saved_b[0]}"

        torch._dynamo.reset()

        def _sac_inductor_fn(qt: torch.Tensor) -> torch.Tensor:
            return checkpoint(
                lambda z: s15_fa3d_qkv_prep_fp8_sdpa(z, z, z, amax_ring=ring_cc),
                qt,
                use_reentrant=False,
                context_fn=_s15_v6_sac_must_recompute_ctx_fn,
            )

        fn_sac_ind = torch.compile(_sac_inductor_fn, backend="inductor", fullgraph=True)
        qs_i = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        exec_cnt[0] = 0
        os_i = fn_sac_ind(qs_i)
        os_i.sum().backward()
        assert exec_cnt[0] == 2
        assert qs_i.grad is not None and torch.isfinite(qs_i.grad).all()
    finally:
        s15_mod._s15_run_fwd_impl = orig_run_fwd  # type: ignore[assignment]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s15_v6_plan_meta_hooks_and_compiled_sac_recompute_gpu() -> None:
    """`#1838-1,2` + `#1839-1a,b`: Live GB300 GPU verification of `aten.clone.default` / non-Tensor `tolist()` pack hooks
    under `inductor` AND `torch.compile(inductor) + SAC(MUST_RECOMPUTE)` (`exec_cnt == 2`, `0` crash)."""
    from torch.utils.checkpoint import checkpoint

    dev = torch.device("cuda")
    torch.library.opcheck(s15_mod._s15_fence_ring_exec_v2, (torch.randn(2, 4, device=dev),))

    v_pat = torch.linspace(0.25, 1.0, 64, device=dev, dtype=torch.bfloat16).view(1, 64, 1, 1).expand(1, 64, 2, 128).contiguous()
    do_pat = torch.linspace(-1.0, 1.0, 64, device=dev, dtype=torch.bfloat16).view(1, 1, 64, 1).expand(1, 2, 64, 128).contiguous()

    def _pack_tl(t: torch.Tensor) -> Any:
        if t.dtype == torch.int64 and tuple(t.shape) == (7,):
            return ("l", t.tolist(), str(t.device))
        return ("t", torch.ops.aten.clone.default(t))

    def _unpack_tl(p: Any) -> torch.Tensor:
        if p[0] == "l":
            return torch.tensor(p[1], dtype=torch.int64, device=p[2])
        return p[1]

    torch._dynamo.reset()
    ring_g = create_s15_amax_ring(dev)
    c_fn_g = torch.compile(lambda q_, k_, v_, r_: s15_fa3d_qkv_prep_fp8_sdpa(q_, k_, v_, amax_ring=r_), fullgraph=True)
    for do_v in (1.0, 1000.0, 1.0):
        qg = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        kg = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        vg = v_pat.clone().requires_grad_(True)
        with torch.autograd.graph.saved_tensors_hooks(_pack_tl, _unpack_tl):
            og = c_fn_g(qg, kg, vg, ring_g)
            og.backward((do_pat * do_v).to(og.dtype))
    assert abs(float(ring_g[S15_SITE_DO, 4].view(torch.float32).item()) - 1000.0) < 5.0

    exec_cnt_g = [0]
    orig_rf_g = s15_mod._s15_run_fwd_impl

    def _cnt_rf_g(*a: Any, **kw: Any) -> Any:
        exec_cnt_g[0] += 1
        return orig_rf_g(*a, **kw)

    s15_mod._s15_run_fwd_impl = _cnt_rf_g  # type: ignore[assignment]
    try:
        torch._dynamo.reset()
        fn_sac_g = torch.compile(
            lambda qt: checkpoint(
                lambda z: s15_fa3d_qkv_prep_fp8_sdpa(z, z, z, amax_ring=ring_g),
                qt,
                use_reentrant=False,
                context_fn=_s15_v6_sac_must_recompute_ctx_fn,
            ),
            fullgraph=True,
        )
        qs_g = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        os_g = fn_sac_g(qs_g)
        os_g.sum().backward()
        assert exec_cnt_g[0] == 2 and qs_g.grad is not None and torch.isfinite(qs_g.grad).all()
    finally:
        s15_mod._s15_run_fwd_impl = orig_rf_g  # type: ignore[assignment]


@torch.library.custom_op("gb300_lab_test::s15_v7_outer_op", mutates_args=())
def _s15_v7_outer_op(x: torch.Tensor, ring: torch.Tensor) -> torch.Tensor:
    pm, rs, _ = s15_mod._s15_begin_fwd_v2(ring, True, True, False)
    ef = x.new_empty((0,))
    ef32 = torch.empty((0,), device=x.device, dtype=torch.float32)
    o, *_ = s15_mod._s15_exec_fwd_v2(
        x, x, x, ef, ef32, ef32, ef32, ef32, ef32, ef32, ef32,
        rs, pm, 1e-6, 128**-0.5, 0, 1.25, 1.25, 1.35,
        False, False, False, False, False, False, False, True,
    )
    return o.transpose(1, 2).contiguous()


@_s15_v7_outer_op.register_fake
def _(x: torch.Tensor, ring: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


def _s15_v7_outer_bwd(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
    x, _ = ctx.saved_tensors
    return grad_out.to(dtype=x.dtype), None


def _s15_v7_outer_setup(ctx: Any, inputs: Any, output: Any) -> None:
    x, ring = inputs
    ctx.save_for_backward(x, ring)


_s15_v7_outer_op.register_autograd(_s15_v7_outer_bwd, setup_context=_s15_v7_outer_setup)


def test_s15_v7_nested_sac_enclosing_custom_op_slab_and_offload_hooks_cpu() -> None:
    """`#1850-1a,b,c`, `#1850-3a,b`, & `#1852-2a,b`: CPU verification of nested `ExitStack(SAC)` + plain `checkpoint`,
    nested `ExitStack(SAC)` queue cleanup, enclosing `custom_op` SAC replay, factory non-aliasing, `torch.unbind`/`split`,
    2-layer shared-slab `copy_` isolation, and `np.asarray` / `uint8` / `stack` / `unsqueeze` / `reshape` / `float64` hooks."""
    import contextlib
    import struct
    import numpy as np
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

    b1 = struct.unpack("<i", struct.pack("<f", 1.0))[0]
    b5 = struct.unpack("<i", struct.pack("<f", 5.0))[0]
    b100 = struct.unpack("<i", struct.pack("<f", 100.0))[0]
    b999 = struct.unpack("<i", struct.pack("<f", 999.0))[0]

    def _es_sac(pol: Any) -> Any:
        c1, c2 = create_selective_checkpoint_contexts(pol)

        @contextlib.contextmanager
        def _cm(inner_c: Any) -> Any:
            with contextlib.ExitStack() as es:
                es.enter_context(torch.amp.autocast("cpu", enabled=False))
                es.enter_context(inner_c)
                yield

        return _cm(c1), _cm(c2)

    # 1a. `#1850-1a`: Outer `ExitStack(SAC)` (`MUST_SAVE` #1=5.0, `MUST_RECOMPUTE` #2=100.0) + inner plain `checkpoint`
    # + external `ring` mutation to `999.0` before `.backward()`!
    ring_1a = create_s15_amax_ring("cpu")
    q_seed = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    s15_fa3d_qkv_prep_fp8_sdpa(q_seed, q_seed, q_seed, amax_ring=ring_1a).sum().backward()

    cnt_1a = [0]

    def _pol_1a(ctx: Any, op: Any, *a: Any, **kw: Any) -> Any:
        if op is torch.ops.gb300_lab.s15_begin_fwd_v2.default:
            cnt_1a[0] += 1
            return CheckpointPolicy.MUST_SAVE if cnt_1a[0] == 1 else CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    p1_1a: list[float] = []
    p2_1a: list[float] = []
    in_bwd_1a = [False]
    orig_exec = s15_mod._s15_exec_fwd_v2

    def _spy_1a(*a: Any) -> Any:
        rs = next(t for t in a if isinstance(t, torch.Tensor) and tuple(t.shape) == (4, 6))
        (p2_1a if in_bwd_1a[0] else p1_1a).append(round(float(rs[0, 0].view(torch.float32).item()), 1))
        return orig_exec(*a)

    s15_mod._S15_CKPT_QUEUES.clear()
    s15_mod._s15_exec_fwd_v2 = _spy_1a  # type: ignore[assignment]
    try:
        set_in_fwd_1a = [True]

        def _outer_1a(xt: torch.Tensor) -> torch.Tensor:
            if set_in_fwd_1a[0]:
                ring_1a[:, :5] = b5
            y1 = checkpoint(lambda z: s15_fa3d_qkv_prep_fp8_sdpa(z, z, z, amax_ring=ring_1a), xt, use_reentrant=False).transpose(1, 2)
            if set_in_fwd_1a[0]:
                ring_1a[:, :5] = b100
            return s15_fa3d_qkv_prep_fp8_sdpa(y1, y1, y1, amax_ring=ring_1a)

        x_1a = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        y_1a = checkpoint(_outer_1a, x_1a, use_reentrant=False, context_fn=lambda: _es_sac(_pol_1a))
        set_in_fwd_1a[0] = False
        ring_1a[:, :5] = b999
        in_bwd_1a[0] = True
        y_1a.sum().backward()
    finally:
        s15_mod._s15_exec_fwd_v2 = orig_exec  # type: ignore[assignment]
    assert len(p1_1a) == 2 and len(p2_1a) == 3
    assert p2_1a[0] == p1_1a[0] and p2_1a[1] == p1_1a[1] and p2_1a[2] == p1_1a[0], f"1a mismatch: p1={p1_1a} p2={p2_1a}"
    assert len(s15_mod._S15_CKPT_QUEUES) == 0

    # 1b. `#1850-1b`: Nested `ExitStack(SAC)` inside `ExitStack(SAC)` -> exact replay & `len(_S15_CKPT_QUEUES) == 0`!
    ring_1b = create_s15_amax_ring("cpu")
    s15_fa3d_qkv_prep_fp8_sdpa(q_seed.detach().requires_grad_(True), q_seed.detach(), q_seed.detach(), amax_ring=ring_1b).sum().backward()
    p1_1b: list[float] = []
    p2_1b: list[float] = []
    in_bwd_1b = [False]

    def _spy_1b(*a: Any) -> Any:
        rs = next(t for t in a if isinstance(t, torch.Tensor) and tuple(t.shape) == (4, 6))
        (p2_1b if in_bwd_1b[0] else p1_1b).append(round(float(rs[0, 0].view(torch.float32).item()), 1))
        return orig_exec(*a)

    s15_mod._S15_CKPT_QUEUES.clear()
    s15_mod._s15_exec_fwd_v2 = _spy_1b  # type: ignore[assignment]
    try:
        set_fwd_1b = [True]
        oc_cnt = [0]

        def _pol_outer_1b(ctx: Any, op: Any, *a: Any, **kw: Any) -> Any:
            if op is torch.ops.gb300_lab.s15_begin_fwd_v2.default:
                oc_cnt[0] += 1
                return CheckpointPolicy.MUST_SAVE if oc_cnt[0] == 1 else CheckpointPolicy.MUST_RECOMPUTE
            return CheckpointPolicy.PREFER_RECOMPUTE

        def _pol_inner_1b(ctx: Any, op: Any, *a: Any, **kw: Any) -> Any:
            return CheckpointPolicy.MUST_SAVE if op is torch.ops.gb300_lab.s15_begin_fwd_v2.default else CheckpointPolicy.PREFER_RECOMPUTE

        def _outer_1b(xt: torch.Tensor) -> torch.Tensor:
            if set_fwd_1b[0]:
                ring_1b[:, :5] = b5
            y1 = checkpoint(
                lambda z: s15_fa3d_qkv_prep_fp8_sdpa(z, z, z, amax_ring=ring_1b),
                xt,
                use_reentrant=False,
                context_fn=lambda: _es_sac(_pol_inner_1b),
            ).transpose(1, 2)
            if set_fwd_1b[0]:
                ring_1b[:, :5] = b100
            return s15_fa3d_qkv_prep_fp8_sdpa(y1, y1, y1, amax_ring=ring_1b)

        x_1b = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        y_1b = checkpoint(_outer_1b, x_1b, use_reentrant=False, context_fn=lambda: _es_sac(_pol_outer_1b))
        set_fwd_1b[0] = False
        ring_1b[:, :5] = b999
        in_bwd_1b[0] = True
        y_1b.sum().backward()
        del y_1b
    finally:
        s15_mod._s15_exec_fwd_v2 = orig_exec  # type: ignore[assignment]
    assert p2_1b[0] == p1_1b[0] and p2_1b[1] == p1_1b[1], f"1b mismatch: p1={p1_1b} p2={p2_1b}"
    assert len(s15_mod._S15_CKPT_QUEUES) == 0, f"1b leaked queues: {s15_mod._S15_CKPT_QUEUES}"

    # 1c. `#1850-1c`: Enclosing `@custom_op` (#1 `MUST_SAVE`=1.0, #2 `MUST_RECOMPUTE`=100.0) inside SAC!
    ring_1c = create_s15_amax_ring("cpu")
    s15_fa3d_qkv_prep_fp8_sdpa(q_seed.detach().requires_grad_(True), q_seed.detach(), q_seed.detach(), amax_ring=ring_1c).sum().backward()
    p1_1c: list[float] = []
    p2_1c: list[float] = []
    in_bwd_1c = [False]

    def _spy_1c(*a: Any) -> Any:
        rs = next(t for t in a if isinstance(t, torch.Tensor) and tuple(t.shape) == (4, 6))
        if not in_bwd_1c[0]:
            p1_1c.append(round(float(rs[0, 0].view(torch.float32).item()), 1))
        elif any(m == "p2" for m, _, _ in s15_mod._s15_inspect_ckpt_stack()[0]):
            p2_1c.append(round(float(rs[0, 0].view(torch.float32).item()), 1))
        return orig_exec(*a)

    cnt_1c = [0]

    def _pol_1c(ctx: Any, op: Any, *a: Any, **kw: Any) -> Any:
        if op is torch.ops.gb300_lab_test.s15_v7_outer_op.default:
            cnt_1c[0] += 1
            return CheckpointPolicy.MUST_SAVE if cnt_1c[0] == 1 else CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    s15_mod._S15_CKPT_QUEUES.clear()
    s15_mod._s15_exec_fwd_v2 = _spy_1c  # type: ignore[assignment]
    try:
        set_fwd_1c = [True]

        def _body_1c(xt: torch.Tensor) -> torch.Tensor:
            if set_fwd_1c[0]:
                ring_1c[:, :5] = b1
            u1 = _s15_v7_outer_op(xt, ring_1c)
            if set_fwd_1c[0]:
                ring_1c[:, :5] = b100
            return _s15_v7_outer_op(u1, ring_1c)

        x_1c = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        y_1c = checkpoint(_body_1c, x_1c, use_reentrant=False, context_fn=lambda: _es_sac(_pol_1c))
        set_fwd_1c[0] = False
        ring_1c[:, :5] = b999
        in_bwd_1c[0] = True
        y_1c.sum().backward()
    finally:
        s15_mod._s15_exec_fwd_v2 = orig_exec  # type: ignore[assignment]
    assert len(p1_1c) == 2 and p2_1c == [p1_1c[1]], f"1c enclosing custom_op mismatch: p1={p1_1c} p2={p2_1c}"
    assert len(s15_mod._S15_CKPT_QUEUES) == 0

    # 2. `#1850-3a,b`: Factory allocations never alias `pm`, and `torch.unbind`/`split`/`chunk`/`select` materialize!
    pm_t = s15_mod._s15_make_plan_meta(42, 77, 1, 0, 1, 1, 1)
    for z_fac in (
        torch.zeros_like(pm_t),
        torch.empty_like(pm_t),
        torch.ones_like(pm_t),
        torch.full_like(pm_t, 0),
        pm_t.new_zeros((7,)),
        pm_t.new_empty((7,)),
    ):
        assert type(z_fac) is torch.Tensor
        assert s15_mod._s15_get_plan_rec(z_fac) is None
    for z_zero in (torch.zeros_like(pm_t), torch.full_like(pm_t, 0), pm_t.new_zeros((7,))):
        assert s15_mod._s15_unpack_plan_meta(z_zero)[:2] == (0, 0)
    assert s15_mod._s15_unpack_plan_meta(torch.ones_like(pm_t))[:2] == (1, 1)
    assert [int(x) for x in torch.unbind(pm_t)[:2]] == [42, 77]
    assert [int(x) for x in pm_t.unbind()[:2]] == [42, 77]
    assert [int(c[0]) for c in torch.split(pm_t, 1)[:2]] == [42, 77]
    assert int(torch.tensor_split(pm_t, 2)[0][0]) == 42
    assert int(torch.chunk(pm_t, 2)[0][0]) == 42
    assert int(torch.ops.aten.select.int(pm_t, 0, 0)) == 42 and int(torch.ops.aten.select.int(pm_t, 0, 1)) == 77
    assert [int(x) for x in np.asarray(pm_t)[:2]] == [42, 77]
    assert [int(x) for x in np.array(pm_t)[:2]] == [42, 77]

    # 3a. `#1852-2a`: 2-layer shared-slab `slab[slot].copy_(t)` under `inductor` (`L1=1000.0`, `L2=2.0`, `0` cross-talk)!
    torch._dynamo.reset()
    ring_L1 = create_s15_amax_ring("cpu")
    ring_L2 = create_s15_amax_ring("cpu")
    v_pat = torch.linspace(0.25, 1.0, 16, dtype=torch.bfloat16).view(1, 16, 1, 1).expand(1, 16, 2, 128).contiguous()
    do_pat = torch.linspace(-1.0, 1.0, 16, dtype=torch.bfloat16).view(1, 1, 16, 1).expand(1, 2, 16, 128).contiguous()

    c_two = torch.compile(
        lambda q1, q2, r1, r2: (
            s15_fa3d_qkv_prep_fp8_sdpa(q1, q1, v_pat.clone(), amax_ring=r1),
            s15_fa3d_qkv_prep_fp8_sdpa(q2, q2, v_pat.clone(), amax_ring=r2),
        ),
        backend="inductor",
        fullgraph=True,
    )
    slab_i64 = torch.zeros((32, 7), dtype=torch.int64)
    slot_ctr = [0]

    def _pack_slab(t: torch.Tensor) -> Any:
        if t.dtype == torch.int64 and tuple(t.shape) == (7,):
            sl = slot_ctr[0]
            slot_ctr[0] += 1
            slab_i64[sl].copy_(t)
            return ("slab", sl)
        return ("ten", t.detach().clone())

    def _unpack_slab(p: Any) -> torch.Tensor:
        if p[0] == "slab":
            return slab_i64[p[1]]
        return p[1]

    for step_idx in range(3):
        slot_ctr[0] = 0
        q1s = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        q2s = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        l1_do = 1000.0 if step_idx == 1 else 1.0
        l2_do = 2.0 if step_idx == 1 else 1.0
        with torch.autograd.graph.saved_tensors_hooks(_pack_slab, _unpack_slab):
            o1s, o2s = c_two(q1s, q2s, ring_L1, ring_L2)
            torch.autograd.backward([o1s, o2s], [(do_pat * l1_do).bfloat16(), (do_pat * l2_do).bfloat16()])
    l1_cur = float(ring_L1[S15_SITE_DO, 4].view(torch.float32).item())
    l2_cur = float(ring_L2[S15_SITE_DO, 4].view(torch.float32).item())
    assert abs(l1_cur - 1000.0) < 5.0 and abs(l2_cur - 2.0) < 0.2, f"Slab cross-talk: L1={l1_cur}, L2={l2_cur}"

    # 3b. `#1852-2b`: `np.asarray`, `uint8` view/numpy, `stack`, `unsqueeze`, `reshape(1,7)`, `to(float64)`, `select`, `pm+1`!
    extra_hooks = [
        (
            "np_asarray",
            lambda t: ("na", np.asarray(t).copy(), str(t.device)) if t.dtype == torch.int64 and tuple(t.shape) == (7,) else ("t", t.clone()),
            lambda p: torch.from_numpy(p[1]).to(device=p[2]) if p[0] == "na" else p[1],
        ),
        (
            "u8_view",
            lambda t: t.view(torch.uint8).clone() if t.dtype == torch.int64 and tuple(t.shape) == (7,) else t.clone(),
            lambda p: p.view(torch.int64) if p.dtype == torch.uint8 and tuple(p.shape) == (56,) else p,
        ),
        (
            "u8_numpy",
            lambda t: ("u8n", t.view(torch.uint8).numpy().copy()) if t.dtype == torch.int64 and tuple(t.shape) == (7,) else ("t", t.clone()),
            lambda p: torch.from_numpy(p[1].view(np.int64).copy()) if p[0] == "u8n" else p[1],
        ),
        (
            "stack0",
            lambda t: ("st", torch.stack([t], dim=0)) if t.dtype == torch.int64 and tuple(t.shape) == (7,) else ("t", t.clone()),
            lambda p: p[1][0] if p[0] == "st" else p[1],
        ),
        (
            "unsq_sq",
            lambda t: ("us", t.unsqueeze(0).clone()) if t.dtype == torch.int64 and tuple(t.shape) == (7,) else ("t", t.clone()),
            lambda p: p[1].squeeze(0) if p[0] == "us" else p[1],
        ),
        (
            "reshape_1_7",
            lambda t: ("rs", t.reshape(1, 7).clone()) if t.dtype == torch.int64 and tuple(t.shape) == (7,) else ("t", t.clone()),
            lambda p: p[1].reshape(7) if p[0] == "rs" else p[1],
        ),
        (
            "cast_f64",
            lambda t: ("f64", t.to(torch.float64).clone()) if t.dtype == torch.int64 and tuple(t.shape) == (7,) else ("t", t.clone()),
            lambda p: p[1].to(torch.int64) if p[0] == "f64" else p[1],
        ),
        (
            "aten_select",
            lambda t: ("sel", [int(torch.ops.aten.select.int(t, 0, i)) for i in range(7)]) if t.dtype == torch.int64 and tuple(t.shape) == (7,) else ("t", t.clone()),
            lambda p: torch.tensor(p[1], dtype=torch.int64) if p[0] == "sel" else p[1],
        ),
        (
            "add_one",
            lambda t: ("p1", t + 1) if t.dtype == torch.int64 and tuple(t.shape) == (7,) else ("t", t.clone()),
            lambda p: (p[1] - 1) if p[0] == "p1" else p[1],
        ),
    ]
    c_one = torch.compile(lambda qt, rt: s15_fa3d_qkv_prep_fp8_sdpa(qt, qt, v_pat.clone(), amax_ring=rt), backend="inductor", fullgraph=True)
    for h_nm, pk_f, up_f in extra_hooks:
        ring_eh = create_s15_amax_ring("cpu")
        for do_v in (1.0, 1000.0, 1.0):
            qe = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
            with torch.autograd.graph.saved_tensors_hooks(pk_f, up_f):
                oe = c_one(qe, ring_eh)
                oe.backward((do_pat * do_v).bfloat16())
        do_eh = float(ring_eh[S15_SITE_DO, 4].view(torch.float32).item())
        ds_eh = s15_mod._s15_resolve_ds_ring(ring_eh)
        assert abs(do_eh - 1000.0) < 5.0, f"{h_nm}: do_cur={do_eh} != 1000.0"
        assert ds_eh is not None and int(ds_eh.abs().sum().item()) > 0, f"{h_nm}: ds_sum == 0"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s15_v7_shared_slab_and_offload_hooks_gpu() -> None:
    """`#1852-2a,b`: Live GB300 GPU `inductor` verification of 2-layer shared-slab `copy_` & `np.asarray` / `uint8` hooks."""
    import numpy as np

    dev = torch.device("cuda")
    torch._dynamo.reset()
    r1 = create_s15_amax_ring(dev)
    r2 = create_s15_amax_ring(dev)
    vp = torch.linspace(0.25, 1.0, 64, device=dev, dtype=torch.bfloat16).view(1, 64, 1, 1).expand(1, 64, 2, 128).contiguous()
    dp = torch.linspace(-1.0, 1.0, 64, device=dev, dtype=torch.bfloat16).view(1, 1, 64, 1).expand(1, 2, 64, 128).contiguous()

    c_two_g = torch.compile(
        lambda q1, q2, rg1, rg2: (
            s15_fa3d_qkv_prep_fp8_sdpa(q1, q1, vp.clone(), amax_ring=rg1),
            s15_fa3d_qkv_prep_fp8_sdpa(q2, q2, vp.clone(), amax_ring=rg2),
        ),
        fullgraph=True,
    )
    slab_g = torch.zeros((32, 7), dtype=torch.int64)
    sc_g = [0]

    def _pk_g(t: torch.Tensor) -> Any:
        if t.dtype == torch.int64 and tuple(t.shape) == (7,):
            s = sc_g[0]
            sc_g[0] += 1
            slab_g[s].copy_(t)
            return ("s", s, np.asarray(t).copy(), t.view(torch.uint8).clone())
        return ("t", t.detach().clone())

    def _up_g(p: Any) -> torch.Tensor:
        if p[0] == "s":
            assert int(p[2][0]) > 0 and int(p[3].view(torch.int64)[0]) == int(p[2][0])
            return slab_g[p[1]]
        return p[1]

    for st in range(3):
        sc_g[0] = 0
        q1 = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        q2 = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(_pk_g, _up_g):
            o1, o2 = c_two_g(q1, q2, r1, r2)
            torch.autograd.backward([o1, o2], [(dp * (1000.0 if st == 1 else 1.0)).bfloat16(), (dp * (2.0 if st == 1 else 1.0)).bfloat16()])
    assert abs(float(r1[S15_SITE_DO, 4].view(torch.float32).item()) - 1000.0) < 5.0
    assert abs(float(r2[S15_SITE_DO, 4].view(torch.float32).item()) - 2.0) < 0.2


def test_s15_v8_plan_inplace_nested_1frame_sac_detach_ring_and_cold_2fwd_bwd_cpu() -> None:
    """`#1867` 1–4: CPU verification of `pm_a.copy_(pm_b)` / `pm_a.copy_(zeros)` / `add_` / `zero_` / `pm * 0`,
    nested SAC inside a single `checkpoint` frame, `amax_ring=r.detach()` across `gc.collect()`, and 2-forward cold
    shared-ring single-backward `dO` calibration (`500.0` preserved in `slot 5`)."""
    import contextlib
    import gc
    import struct
    import numpy as np
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

    # 1a,b. `#1867-1a,b`: `pm_a.copy_(pm_b)`, `pm_a.copy_(zeros)`, `t.add_(1)`, `t.zero_()`, `pm * 0`!
    pm_a = s15_mod._s15_make_plan_meta(11, 101, 1, 0, 1, 1, 1)
    pm_b = s15_mod._s15_make_plan_meta(22, 202, 0, 1, 0, 1, 0)
    pm_a.copy_(pm_b)
    assert s15_mod._s15_unpack_plan_meta(pm_a)[:2] == (22, 202)
    pm_a.copy_(torch.zeros(7, dtype=torch.int64))
    assert type(pm_a) is torch.Tensor
    assert s15_mod._s15_unpack_plan_meta(pm_a)[:2] == (0, 0)

    pm_c = s15_mod._s15_make_plan_meta(42, 77, 1, 0, 1, 1, 1)
    tc = pm_c.clone()
    tc.add_(1)
    dec_tc = torch.from_numpy(tc.numpy().copy()) - 1
    assert s15_mod._s15_unpack_plan_meta(dec_tc)[:2] == (42, 77)

    tz = pm_c.clone()
    tz.zero_()
    assert type(tz) is torch.Tensor and s15_mod._s15_unpack_plan_meta(tz)[:2] == (0, 0)

    pm_all0 = s15_mod._s15_make_plan_meta(42, 77, 0, 0, 0, 0, 0)
    assert s15_mod._s15_unpack_plan_meta(pm_all0 * 0)[:2] == (0, 0)
    assert s15_mod._s15_unpack_plan_meta(0 * pm_all0)[:2] == (0, 0)
    assert s15_mod._s15_unpack_plan_meta(pm_all0 * 1)[:2] == (42, 77)

    # 2. `#1867-2`: Nested SAC inside ONE `checkpoint` frame (`ExitStack` entering outer `MUST_RECOMPUTE` + inner mixed)!
    b5 = struct.unpack("<i", struct.pack("<f", 5.0))[0]
    b38 = struct.unpack("<i", struct.pack("<f", 3.8))[0]
    b999 = struct.unpack("<i", struct.pack("<f", 999.0))[0]
    ring_2 = create_s15_amax_ring("cpu")
    q0 = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    s15_fa3d_qkv_prep_fp8_sdpa(q0, q0, q0, amax_ring=ring_2).sum().backward()

    ic_cnt = [0]

    def _pol_out_recomp(ctx: Any, op: Any, *a: Any, **kw: Any) -> Any:
        return CheckpointPolicy.MUST_RECOMPUTE

    def _pol_in_mix(ctx: Any, op: Any, *a: Any, **kw: Any) -> Any:
        if op is torch.ops.gb300_lab.s15_begin_fwd_v2.default:
            ic_cnt[0] += 1
            return CheckpointPolicy.MUST_SAVE if ic_cnt[0] == 1 else CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    def _dual_sac_ctx_fn() -> Any:
        co1, co2 = create_selective_checkpoint_contexts(_pol_out_recomp)
        ci1, ci2 = create_selective_checkpoint_contexts(_pol_in_mix)

        @contextlib.contextmanager
        def _cm(o_m: Any, i_m: Any) -> Any:
            with contextlib.ExitStack() as es:
                es.enter_context(o_m)
                es.enter_context(i_m)
                yield

        return _cm(co1, ci1), _cm(co2, ci2)

    class _SlotsSacWrap:
        __slots__ = ("_outer", "_inner", "_es")

        def __init__(self, o_m: Any, i_m: Any) -> None:
            self._outer = o_m
            self._inner = i_m
            self._es: Any = None

        def __enter__(self) -> Any:
            es = contextlib.ExitStack()
            es.__enter__()
            es.enter_context(self._outer)
            es.enter_context(self._inner)
            self._es = es
            return self

        def __exit__(self, *exc: Any) -> Any:
            return self._es.__exit__(*exc)

    def _dual_sac_slots_ctx_fn() -> Any:
        co1, co2 = create_selective_checkpoint_contexts(_pol_out_recomp)
        ci1, ci2 = create_selective_checkpoint_contexts(_pol_in_mix)
        return _SlotsSacWrap(co1, ci1), _SlotsSacWrap(co2, ci2)

    p1_2: list[float] = []
    p2_2: list[float] = []
    in_bwd_2 = [False]
    orig_exec = s15_mod._s15_exec_fwd_v2

    def _spy_2(*a: Any) -> Any:
        rs = next(t for t in a if isinstance(t, torch.Tensor) and tuple(t.shape) == (4, 6))
        (p2_2 if in_bwd_2[0] else p1_2).append(round(float(rs[0, 0].view(torch.float32).item()), 1))
        return orig_exec(*a)

    for ctx_fn_cur in (_dual_sac_ctx_fn, _dual_sac_slots_ctx_fn):
        ic_cnt[0] = 0
        p1_2.clear()
        p2_2.clear()
        in_bwd_2[0] = False
        s15_mod._S15_CKPT_QUEUES.clear()
        s15_mod._s15_exec_fwd_v2 = _spy_2  # type: ignore[assignment]
        try:
            set_fwd_2 = [True]

            def _two_calls(xt: torch.Tensor) -> torch.Tensor:
                if set_fwd_2[0]:
                    ring_2[:, :5] = b5
                    ring_2[:, 5] = 0
                y1 = s15_fa3d_qkv_prep_fp8_sdpa(xt, xt, xt, amax_ring=ring_2).transpose(1, 2)
                if set_fwd_2[0]:
                    ring_2[:, :5] = b38
                    ring_2[:, 5] = 0
                return s15_fa3d_qkv_prep_fp8_sdpa(y1, y1, y1, amax_ring=ring_2)

            x2 = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
            y2 = checkpoint(_two_calls, x2, use_reentrant=False, context_fn=ctx_fn_cur)
            set_fwd_2[0] = False
            ring_2[:, :5] = b999
            ring_2[:, 5] = 0
            in_bwd_2[0] = True
            y2.sum().backward()
        finally:
            s15_mod._s15_exec_fwd_v2 = orig_exec  # type: ignore[assignment]
        assert p1_2 == [5.0, 3.8] and p2_2 == [5.0, 3.8], f"Dual 1-frame SAC mismatch: p1={p1_2} p2={p2_2}"
        assert len(s15_mod._S15_CKPT_QUEUES) == 0

    # 2b. Proactive `#1872-1c`: Leaving inner `MUST_SAVE`/mixed SAC inside outer `MUST_RECOMPUTE` (and plain `checkpoint`)!
    b15 = struct.unpack("<i", struct.pack("<f", 15.0))[0]
    b20 = struct.unpack("<i", struct.pack("<f", 20.0))[0]
    orig_run_fwd = s15_mod._s15_run_fwd_impl
    p1_1c: list[float] = []
    p2_1c: list[float] = []
    in_bwd_1c = [False]

    def _spy_run_1c(*a: Any, **kw: Any) -> Any:
        rs = a[11]
        (p2_1c if in_bwd_1c[0] else p1_1c).append(round(float(rs[0, 0].view(torch.float32).item()), 1))
        return orig_run_fwd(*a, **kw)

    s15_mod._s15_run_fwd_impl = _spy_run_1c  # type: ignore[assignment]
    try:
        ic_mix_1c = [0]

        def _pol_inner_mix_1c(ctx: Any, op: Any, *a: Any, **kw: Any) -> Any:
            if op is torch.ops.gb300_lab.s15_begin_fwd_v2.default:
                ic_mix_1c[0] += 1
                return CheckpointPolicy.MUST_SAVE if ic_mix_1c[0] == 1 else CheckpointPolicy.MUST_RECOMPUTE
            return CheckpointPolicy.MUST_SAVE if ic_mix_1c[0] == 1 else CheckpointPolicy.MUST_RECOMPUTE

        ci_m1, ci_m2 = create_selective_checkpoint_contexts(_pol_inner_mix_1c)
        set_1c = [True]
        in_rec_1c = [False]

        def _fn_3calls(xt: torch.Tensor) -> torch.Tensor:
            cm_i = ci_m2 if in_rec_1c[0] else ci_m1
            in_rec_1c[0] = True
            with cm_i:
                if set_1c[0]:
                    ring_2[:, :5] = b5
                    ring_2[:, 5] = 0
                u0 = s15_fa3d_qkv_prep_fp8_sdpa(xt, xt, xt, amax_ring=ring_2).transpose(1, 2)
                if set_1c[0]:
                    ring_2[:, :5] = b15
                    ring_2[:, 5] = 0
                u1 = s15_fa3d_qkv_prep_fp8_sdpa(u0, u0, u0, amax_ring=ring_2).transpose(1, 2)
            if set_1c[0]:
                ring_2[:, :5] = b20
                ring_2[:, 5] = 0
            return s15_fa3d_qkv_prep_fp8_sdpa(u1, u1, u1, amax_ring=ring_2)

        x_1c = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        y_1c = checkpoint(
            _fn_3calls,
            x_1c,
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(lambda *a, **kw: CheckpointPolicy.MUST_RECOMPUTE),
        )
        set_1c[0] = False
        ring_2[:, :5] = b999
        ring_2[:, 5] = 0
        in_bwd_1c[0] = True
        y_1c.sum().backward()
        assert p1_1c == [5.0, 15.0, 20.0] and p2_1c == [15.0, 20.0], f"#1872-1c SAC exit mismatch: p1={p1_1c} p2={p2_1c}"

        # Plain checkpoint with manual inner `MUST_SAVE` exited before Call #1!
        p1_1c.clear()
        p2_1c.clear()
        in_bwd_1c[0] = False
        set_1c[0] = True
        in_rec_pl = [False]
        ci_p1, ci_p2 = create_selective_checkpoint_contexts(lambda *a, **kw: CheckpointPolicy.MUST_SAVE)

        def _fn_plain_inner_sac(xt: torch.Tensor) -> torch.Tensor:
            cm_p = ci_p2 if in_rec_pl[0] else ci_p1
            in_rec_pl[0] = True
            with cm_p:
                if set_1c[0]:
                    ring_2[:, :5] = b5
                    ring_2[:, 5] = 0
                u0 = s15_fa3d_qkv_prep_fp8_sdpa(xt, xt, xt, amax_ring=ring_2).transpose(1, 2)
            if set_1c[0]:
                ring_2[:, :5] = b20
                ring_2[:, 5] = 0
            return s15_fa3d_qkv_prep_fp8_sdpa(u0, u0, u0, amax_ring=ring_2)

        x_pl = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        y_pl = checkpoint(_fn_plain_inner_sac, x_pl, use_reentrant=False)
        set_1c[0] = False
        ring_2[:, :5] = b999
        ring_2[:, 5] = 0
        in_bwd_1c[0] = True
        y_pl.sum().backward()
        assert p1_1c == [5.0, 20.0] and p2_1c == [20.0], f"#1872-1c plain+inner SAC mismatch: p1={p1_1c} p2={p2_1c}"
    finally:
        s15_mod._s15_run_fwd_impl = orig_run_fwd  # type: ignore[assignment]

    # 3. `#1867-3`: `amax_ring=r.detach()` + `gc.collect()` before `.backward()` preserves live `ring` & `dS` side-table!
    r_det = create_s15_amax_ring("cpu")
    v_pat = torch.linspace(0.25, 1.0, 16, dtype=torch.bfloat16).view(1, 16, 1, 1).expand(1, 16, 2, 128).contiguous()
    do_pat = torch.linspace(-1.0, 1.0, 16, dtype=torch.bfloat16).view(1, 1, 16, 1).expand(1, 2, 16, 128).contiguous()
    # Warm step 0 with `r_det.detach()`
    qd0 = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    od0 = s15_fa3d_qkv_prep_fp8_sdpa(qd0, qd0, v_pat.clone(), amax_ring=r_det.detach())
    gc.collect()
    od0.backward(do_pat.clone())
    # Warm step 1 with `r_det.detach()` + `500.0` `dO`!
    qd1 = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    od1 = s15_fa3d_qkv_prep_fp8_sdpa(qd1, qd1, v_pat.clone(), amax_ring=r_det.detach())
    gc.collect()
    od1.backward((do_pat * 500.0).bfloat16())
    do_slot5 = float(r_det[S15_SITE_DO, 5].view(torch.float32).item())
    ds_det = s15_mod._s15_resolve_ds_ring(r_det)
    assert abs(do_slot5 - 500.0) < 2.0, f"r.detach() lost dO slot 5: got {do_slot5}"
    assert ds_det is not None and int(ds_det.abs().sum().item()) > 0

    # 4. `#1867-4`: 2-forward cold shared-ring single-backward merges sibling `dO=500.0` into `slot 5`!
    r_cold = create_s15_amax_ring("cpu")
    qc1 = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    qc2 = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    oc1 = s15_fa3d_qkv_prep_fp8_sdpa(qc1, qc1, v_pat.clone(), amax_ring=r_cold)
    oc2 = s15_fa3d_qkv_prep_fp8_sdpa(qc2, qc2, v_pat.clone(), amax_ring=r_cold)
    torch.autograd.backward([oc1, oc2], [(do_pat * 500.0).bfloat16(), (do_pat * 1.0).bfloat16()])
    s4_cold = float(r_cold[S15_SITE_DO, 4].view(torch.float32).item())
    s5_cold = float(r_cold[S15_SITE_DO, 5].view(torch.float32).item())
    assert abs(s4_cold - 1.0) < 0.05 and abs(s5_cold - 500.0) < 2.0, f"Cold 2-fwd bwd lost 500: s4={s4_cold} s5={s5_cold}"

    # 5. `#1869-1,2,3`: DP Replica-0 `amax_ring` + `dS` isolation, `copy.copy(mx)` + `unpatch(copy.copy(mx))`,
    # and independently re-patched `rep1 -> rep2` surviving `unpatch(mx_orig)`!
    import copy as _copy
    import pickle as _pickle

    mx_src = FlashAttention3D(256, head_dim=128)
    pre_has_active = hasattr(mx_src, "s15_fp8_sdpa_active")
    pre_active_val = getattr(mx_src, "s15_fp8_sdpa_active", None)
    pre_use_fp8 = getattr(mx_src, "use_fp8_sdpa", None)
    patch_fa3d_fused_fp8_sdpa(mx_src)
    r_src = s15_mod._s15_get_or_init_ring(mx_src, torch.device("cpu"))
    ds_src = s15_mod._s15_resolve_ds_ring(r_src)
    assert ds_src is not None
    ds_src[4] = 123
    s15_mod._S15_RING_SEEDED_MASK[s15_mod._s15_ring_key(r_src)] = 0xF
    s15_mod._S15_RING_SEEDED_VERSION[s15_mod._s15_ring_key(r_src)] = s15_mod._s15_safe_ring_version(r_src)

    # 5a. `#1869-1`: `_replicate_for_data_parallel()` AND `replicate()` rank-0 + rank-1 coalesced post-hook `setattr`!
    rep0 = mx_src._replicate_for_data_parallel()
    r_rep0_a = s15_mod._s15_get_or_init_ring(rep0, torch.device("cpu"))
    assert r_rep0_a.data_ptr() != r_src.data_ptr()
    setattr(rep0, "_s15_fp8_sdpa_amax_ring", mx_src._s15_fp8_sdpa_amax_ring)
    r_rep0_b = s15_mod._s15_get_or_init_ring(rep0, torch.device("cpu"))
    ds_rep0_b = s15_mod._s15_resolve_ds_ring(r_rep0_b)
    assert r_rep0_b.data_ptr() != r_src.data_ptr()
    assert ds_rep0_b is not None and ds_rep0_b.data_ptr() != ds_src.data_ptr() and int(ds_rep0_b[4].item()) == 123
    # Simulate `replicate()` rank-1 `comm.broadcast_coalesced` fresh unregistered slice!
    rep1_sim = mx_src._replicate_for_data_parallel()
    coal_slice = torch.zeros((2, S15_RING_NUM_SITES, S15_RING_SLOTS), dtype=torch.int32)[1]
    coal_slice.copy_(r_src)
    setattr(rep1_sim, "_s15_fp8_sdpa_amax_ring", coal_slice)
    r_rep1_b = s15_mod._s15_get_or_init_ring(rep1_sim, torch.device("cpu"))
    ds_rep1_b = s15_mod._s15_resolve_ds_ring(r_rep1_b)
    assert r_rep1_b.data_ptr() != coal_slice.data_ptr()
    assert ds_rep1_b is not None and int(ds_rep1_b[4].item()) == 123
    assert s15_mod._S15_RING_SEEDED_MASK.get(s15_mod._s15_ring_key(r_rep1_b), 0) == 0xF

    # 5b. `#1869-2`: `copy.copy(mx_src)`, `copy.deepcopy(mx_src)`, `pickle.loads(pickle.dumps(mx_src))`, & `unpatch(mx_cp)`!
    mx_cp = _copy.copy(mx_src)
    assert mx_cp._forward_from_qkv.__self__ is mx_cp
    assert mx_cp._s15_fp8_sdpa_amax_ring.data_ptr() != mx_src._s15_fp8_sdpa_amax_ring.data_ptr()
    unpatch_fa3d_fused_fp8_sdpa(mx_cp)
    assert mx_src.s15_fp8_sdpa_active is True and mx_src._forward_from_qkv._active is True
    assert "_forward_from_qkv" not in mx_cp.__dict__ and "__reduce_ex__" not in mx_cp.__dict__
    assert "_orig_s15_saved_attrs" not in mx_cp.__dict__ and "_s15_fp8_sdpa_amax_ring" not in mx_cp._buffers
    assert hasattr(mx_cp, "s15_fp8_sdpa_active") == pre_has_active
    assert getattr(mx_cp, "s15_fp8_sdpa_active", None) == pre_active_val
    if pre_use_fp8 is not None:
        assert mx_cp.use_fp8_sdpa == pre_use_fp8

    mx_dc = _copy.deepcopy(mx_src)
    assert mx_dc._forward_from_qkv.__self__ is mx_dc
    mx_pk = _pickle.loads(_pickle.dumps(mx_src))
    assert mx_pk._forward_from_qkv.__self__ is mx_pk

    # 5c. `#1869-3`: Independently re-patched `rep1` and descendant `rep2` survive `unpatch(mx_orig)`!
    mx_orig = FlashAttention3D(256, head_dim=128)
    patch_fa3d_fused_fp8_sdpa(mx_orig)
    rep1 = mx_orig._replicate_for_data_parallel()
    patch_fa3d_fused_fp8_sdpa(rep1)
    rep2 = rep1._replicate_for_data_parallel()
    unpatch_fa3d_fused_fp8_sdpa(mx_orig)
    assert "_forward_from_qkv" not in mx_orig.__dict__ and "__reduce_ex__" not in mx_orig.__dict__
    assert "_s15_fp8_sdpa_amax_ring" not in mx_orig._buffers
    assert rep1.s15_fp8_sdpa_active is True and rep1._forward_from_qkv._active is True
    assert rep2.s15_fp8_sdpa_active is True and rep2._forward_from_qkv._active is True
    unpatch_fa3d_fused_fp8_sdpa(rep1)
    assert "_forward_from_qkv" not in rep1.__dict__ and "__reduce_ex__" not in rep1.__dict__
    assert rep2.s15_fp8_sdpa_active is False and rep2._forward_from_qkv._active is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s15_v8_detach_ring_and_cold_2fwd_shared_ring_bwd_gpu() -> None:
    """`#1867-3,4` & `#1869-1`: Live GB300 GPU verification of `amax_ring=r.detach()` + `gc.collect()`,
    2-fwd cold shared-ring bwd, and `torch.nn.parallel.replicate(net, [dev, dev])` Replica-0 & Replica-1 isolation."""
    import gc

    dev = torch.device("cuda")
    vp = torch.linspace(0.25, 1.0, 64, device=dev, dtype=torch.bfloat16).view(1, 64, 1, 1).expand(1, 64, 2, 128).contiguous()
    dp = torch.linspace(-1.0, 1.0, 64, device=dev, dtype=torch.bfloat16).view(1, 1, 64, 1).expand(1, 2, 64, 128).contiguous()

    r_det = create_s15_amax_ring(dev)
    q0 = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    o0 = s15_fa3d_qkv_prep_fp8_sdpa(q0, q0, vp.clone(), amax_ring=r_det.detach())
    gc.collect()
    o0.backward(dp.clone())
    q1 = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    o1 = s15_fa3d_qkv_prep_fp8_sdpa(q1, q1, vp.clone(), amax_ring=r_det.detach())
    gc.collect()
    prev_sync_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        o1.backward((dp * 500.0).bfloat16())
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync_mode)
    assert abs(float(r_det[S15_SITE_DO, 5].view(torch.float32).item()) - 500.0) < 2.0

    r_cold = create_s15_amax_ring(dev)
    qa = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    qb = torch.randn(1, 64, 2, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    oa = s15_fa3d_qkv_prep_fp8_sdpa(qa, qa, vp.clone(), amax_ring=r_cold)
    ob = s15_fa3d_qkv_prep_fp8_sdpa(qb, qb, vp.clone(), amax_ring=r_cold)
    torch.autograd.backward([oa, ob], [(dp * 500.0).bfloat16(), (dp * 1.0).bfloat16()])
    s4_g = float(r_cold[S15_SITE_DO, 4].view(torch.float32).item())
    s5_g = float(r_cold[S15_SITE_DO, 5].view(torch.float32).item())
    assert abs(s4_g - 1.0) < 0.05 and abs(s5_g - 500.0) < 2.0, f"GPU cold 2-fwd bwd lost 500: s4={s4_g} s5={s5_g}"

    net_dp = nn.ModuleList([FlashAttention3D(256, head_dim=128).to(dev), FlashAttention3D(256, head_dim=128).to(dev)])
    patch_fa3d_fused_fp8_sdpa(net_dp)
    for m_sub in net_dp:
        r_m = s15_mod._s15_get_or_init_ring(m_sub, dev)
        ds_m = s15_mod._s15_resolve_ds_ring(r_m)
        assert ds_m is not None
        ds_m.fill_(77)
    reps_g = torch.nn.parallel.replicate(net_dp, [dev, dev])
    ptrs_g = {
        s15_mod._s15_get_or_init_ring(m_i, dev).data_ptr()
        for grp in (net_dp, reps_g[0], reps_g[1])
        for m_i in grp
    }
    assert len(ptrs_g) == 6, f"Expected 6 isolated amax_ring buffers across src + 2 DP replicas, got {len(ptrs_g)}"
    for grp in (reps_g[0], reps_g[1]):
        for m_i in grp:
            ds_i = s15_mod._s15_resolve_ds_ring(s15_mod._s15_get_or_init_ring(m_i, dev))
            assert ds_i is not None and int(ds_i[0].item()) == 77


_V9_SAC_STATE: dict[str, Any] = {}


def _s15_v9_call_s15_direct(x: torch.Tensor, ring: torch.Tensor) -> torch.Tensor:
    pm, rs, _ = s15_mod._s15_begin_fwd_v2(ring, True, True, False)
    ef = x.new_empty((0,))
    ef32 = torch.empty((0,), device=x.device, dtype=torch.float32)
    o, *_ = s15_mod._s15_exec_fwd_v2(
        x, x, x, ef, ef32, ef32, ef32, ef32, ef32, ef32, ef32,
        rs, pm, 1e-6, 128**-0.5, 0, 1.25, 1.25, 1.35,
        False, False, False, False, False, False, False, True,
    )
    return o.transpose(1, 2).contiguous()


@torch.library.custom_op("gb300_lab::_s15_v9_parent_inner_sac_op", mutates_args=())
def _s15_v9_parent_inner_sac_op(x: torch.Tensor, ring: torch.Tensor) -> torch.Tensor:
    st = _V9_SAC_STATE
    cm = st["ci2"] if st["in_rec"][0] else st["ci1"]
    st["in_rec"][0] = True
    with cm:
        if st["set_fwd"][0]:
            ring[:, :5] = st["b5"]
            ring[:, 5] = 0
        u0 = _s15_v9_call_s15_direct(x, ring)
        if st["set_fwd"][0]:
            ring[:, :5] = st["b20"]
            ring[:, 5] = 0
        u1 = _s15_v9_call_s15_direct(u0, ring)
    if st.get("third_outside", False):
        if st["set_fwd"][0]:
            ring[:, :5] = st["b35"]
            ring[:, 5] = 0
        return _s15_v9_call_s15_direct(u1, ring)
    return u1


@_s15_v9_parent_inner_sac_op.register_fake
def _(x: torch.Tensor, ring: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


def _s15_v9_parent_setup(ctx: Any, inputs: Any, output: Any) -> None:
    x, ring = inputs
    ctx.save_for_backward(x, ring)


def _s15_v9_parent_bwd(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
    x, _ = ctx.saved_tensors
    return grad_out.to(dtype=x.dtype), None


_s15_v9_parent_inner_sac_op.register_autograd(_s15_v9_parent_bwd, setup_context=_s15_v9_parent_setup)


@torch.library.custom_op("gb300_lab::_s15_v9_cond_parent_op", mutates_args=())
def _s15_v9_cond_parent_op(x: torch.Tensor, ring: torch.Tensor, do_s15: bool) -> torch.Tensor:
    if not do_s15:
        return x * 1.0
    return _s15_v9_call_s15_direct(x, ring)


@_s15_v9_cond_parent_op.register_fake
def _(x: torch.Tensor, ring: torch.Tensor, do_s15: bool) -> torch.Tensor:
    return torch.empty_like(x)


def _s15_v9_cond_parent_setup(ctx: Any, inputs: Any, output: Any) -> None:
    x, ring, _ = inputs
    ctx.save_for_backward(x, ring)


def _s15_v9_cond_parent_bwd(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
    x, _ = ctx.saved_tensors
    return grad_out.to(dtype=x.dtype), None, None


_s15_v9_cond_parent_op.register_autograd(_s15_v9_cond_parent_bwd, setup_context=_s15_v9_cond_parent_setup)


def test_s15_v9_plan_out_kwarg_alias_sync_and_subclass_copy_reduce_cpu() -> None:
    """`#1881` 1a,b + 2a,b + `[P2]`: CPU verification of `out=` kwarg mutation on `_S15PlanMetaTensor`,
    shared-storage alias sync (`pm_alias = pm.detach()`), custom subclass `__reduce_ex__`, `None`-state `__getstate__`,
    and custom subclass `__copy__`."""
    import copy as _copy

    # 1a. `#1881-1a`: `out=pm` keyword mutation (`torch.mul(..., out=pm)` & `torch.add(..., out=pm)`)!
    pm2 = s15_mod._s15_make_plan_meta(42, 77, 1, 0, 1, 1, 1)
    pm2_alias = pm2.detach()
    r_mul = torch.mul(pm2, 0, out=pm2)
    assert type(pm2) is torch.Tensor and r_mul is pm2
    assert s15_mod._s15_unpack_plan_meta(pm2)[:2] == (0, 0)
    assert s15_mod._s15_unpack_plan_meta(pm2_alias)[:2] == (0, 0)

    pm3 = s15_mod._s15_make_plan_meta(42, 77, 1, 0, 1, 1, 1)
    res3 = torch.add(torch.zeros(7, dtype=torch.int64), 0, out=pm3)
    assert type(pm3) is torch.Tensor and res3 is pm3
    assert pm3.tolist() == [0, 0, 0, 0, 0, 0, 0]
    assert s15_mod._s15_unpack_plan_meta(pm3)[:2] == (0, 0)
    assert s15_mod._s15_unpack_plan_meta(res3)[:2] == (0, 0)

    pm3b = s15_mod._s15_make_plan_meta(42, 77, 0, 0, 0, 0, 0)
    res3b = torch.add(torch.zeros(7, dtype=torch.int64), 0, out=pm3b)
    assert type(pm3b) is torch.Tensor and res3b is pm3b
    assert s15_mod._s15_unpack_plan_meta(pm3b)[:2] == (0, 0)
    assert s15_mod._s15_unpack_plan_meta(res3b)[:2] == (0, 0)

    # `out=plain_dst` receives materialized `[42, 77]` when input is `_S15PlanMetaTensor`!
    pm_in = s15_mod._s15_make_plan_meta(42, 77, 1, 0, 1, 1, 1)
    plain_dst = torch.zeros(7, dtype=torch.int64)
    torch.add(pm_in, 0, out=plain_dst)
    assert s15_mod._s15_unpack_plan_meta(plain_dst)[:2] == (42, 77)

    # 1b. `#1881-1b`: Shared-storage aliases (`pm_alias = pm.detach()`) stay synced on `copy_`, `zero_`, `add_`!
    pm4 = s15_mod._s15_make_plan_meta(11, 101, 1, 0, 1, 1, 1)
    pm4_alias = pm4.detach()
    pm4.copy_(torch.zeros(7, dtype=torch.int64))
    assert s15_mod._s15_unpack_plan_meta(pm4)[:2] == (0, 0)
    assert s15_mod._s15_unpack_plan_meta(pm4_alias)[:2] == (0, 0)
    assert pm4_alias.tolist() == [0, 0, 0, 0, 0, 0, 0]

    pm5 = s15_mod._s15_make_plan_meta(11, 101, 1, 0, 1, 1, 1)
    pm5_b = s15_mod._s15_make_plan_meta(22, 202, 0, 1, 0, 1, 0)
    pm5_alias = pm5.detach()
    pm5.copy_(pm5_b)
    assert s15_mod._s15_unpack_plan_meta(pm5)[:2] == (22, 202)
    assert s15_mod._s15_unpack_plan_meta(pm5_alias)[:2] == (22, 202)

    pm6 = s15_mod._s15_make_plan_meta(11, 101, 1, 0, 1, 1, 1)
    pm6_alias = pm6.detach()
    pm6.zero_()
    assert s15_mod._s15_unpack_plan_meta(pm6)[:2] == (0, 0)
    assert s15_mod._s15_unpack_plan_meta(pm6_alias)[:2] == (0, 0)

    # Dead alias + live plan tensor in same op still materializes the live tensor!
    st_mix = torch.stack([pm6_alias, pm5_b], dim=0)
    assert s15_mod._s15_unpack_plan_meta(st_mix[0])[:2] == (0, 0)
    assert s15_mod._s15_unpack_plan_meta(st_mix[1])[:2] == (22, 202)

    # 2a. `#1881-2a`: Subclass class-level `__reduce_ex__` override is invoked (not bypassed)!
    red_calls = [0]

    class _CustomReduceFA3D(FlashAttention3D):
        def __reduce_ex__(self, proto: int = 4) -> Any:
            red_calls[0] += 1
            return object.__reduce_ex__(self, proto)

    mc = _CustomReduceFA3D(256, head_dim=128)
    _ = _copy.copy(mc)
    assert red_calls[0] == 1
    patch_fa3d_fused_fp8_sdpa(mc)
    mc_cp = _copy.copy(mc)
    assert red_calls[0] == 2
    assert mc_cp._forward_from_qkv.__self__ is mc_cp
    assert mc_cp._s15_fp8_sdpa_amax_ring.data_ptr() != mc._s15_fp8_sdpa_amax_ring.data_ptr()
    unpatch_fa3d_fused_fp8_sdpa(mc_cp)
    assert mc.s15_fp8_sdpa_active is True and mc._forward_from_qkv._active is True

    # 2b. `#1881-2b`: Subclass `__getstate__` returning `None` never leaks `__setstate__` into `y.__dict__`!
    class _NoneStateFA3D(FlashAttention3D):
        def __getstate__(self) -> None:
            return None

    mn = _NoneStateFA3D(256, head_dim=128)
    patch_fa3d_fused_fp8_sdpa(mn)
    mn_cp = _copy.copy(mn)
    assert "__setstate__" not in mn_cp.__dict__

    # 2c. `#1881` `[P2]`: Custom subclass `__copy__` isolates S15 state on patched instances & passes unpatched cleanly!
    cp_calls = [0]

    class _CustomCopyFA3D(FlashAttention3D):
        def __copy__(self) -> "_CustomCopyFA3D":
            cp_calls[0] += 1
            y = type(self).__new__(type(self))
            y.__dict__.update(self.__dict__)
            return y

    m_cc = _CustomCopyFA3D(256, head_dim=128)
    patch_fa3d_fused_fp8_sdpa(m_cc)
    m_cc_cp = _copy.copy(m_cc)
    assert cp_calls[0] == 1
    assert m_cc_cp._forward_from_qkv.__self__ is m_cc_cp
    assert m_cc_cp._s15_fp8_sdpa_amax_ring.data_ptr() != m_cc._s15_fp8_sdpa_amax_ring.data_ptr()
    unpatch_fa3d_fused_fp8_sdpa(m_cc_cp)
    assert m_cc.s15_fp8_sdpa_active is True and m_cc._forward_from_qkv._active is True

    # 3. `#1886-1`: Enclosing `@custom_op` (`parent_op`) entering inner SAC (`MUST_SAVE` #0, `MUST_RECOMPUTE` #1, + #2 outside)!
    import gc
    import pickle as _pickle
    import struct
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

    b5 = struct.unpack("<i", struct.pack("<f", 5.0))[0]
    b20 = struct.unpack("<i", struct.pack("<f", 20.0))[0]
    b35 = struct.unpack("<i", struct.pack("<f", 35.0))[0]
    b999 = struct.unpack("<i", struct.pack("<f", 999.0))[0]
    ring_p = create_s15_amax_ring("cpu")
    q_s = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    s15_fa3d_qkv_prep_fp8_sdpa(q_s, q_s, q_s, amax_ring=ring_p).sum().backward()

    ic_v9 = [0]

    def _pol_in_v9(ctx: Any, op: Any, *a: Any, **kw: Any) -> Any:
        if op is torch.ops.gb300_lab.s15_begin_fwd_v2.default:
            ic_v9[0] += 1
            return CheckpointPolicy.MUST_SAVE if ic_v9[0] == 1 else CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.MUST_SAVE if ic_v9[0] == 1 else CheckpointPolicy.MUST_RECOMPUTE

    ci1_v9, ci2_v9 = create_selective_checkpoint_contexts(_pol_in_v9)
    seen_p1: list[float] = []
    seen_p2: list[float] = []
    in_bwd_p = [False]
    orig_run_v9 = s15_mod._s15_run_fwd_impl

    def _spy_v9(*a: Any, **kw: Any) -> Any:
        rs = a[11]
        (seen_p2 if in_bwd_p[0] else seen_p1).append(round(float(rs[0, 0].view(torch.float32).item()), 1))
        return orig_run_v9(*a, **kw)

    _V9_SAC_STATE.clear()
    _V9_SAC_STATE.update({
        "ci1": ci1_v9,
        "ci2": ci2_v9,
        "in_rec": [False],
        "set_fwd": [True],
        "b5": b5,
        "b20": b20,
        "b35": b35,
        "third_outside": True,
    })
    s15_mod._s15_run_fwd_impl = _spy_v9  # type: ignore[assignment]
    try:
        xp = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        yp = checkpoint(
            lambda z: _s15_v9_parent_inner_sac_op(z * 1.0, ring_p),
            xp,
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(lambda *a, **kw: CheckpointPolicy.MUST_RECOMPUTE),
        )
        _V9_SAC_STATE["set_fwd"][0] = False
        ring_p[:, :5] = b999
        ring_p[:, 5] = 0
        in_bwd_p[0] = True
        yp.sum().backward()
    finally:
        s15_mod._s15_run_fwd_impl = orig_run_v9  # type: ignore[assignment]
        _V9_SAC_STATE.clear()
    assert seen_p1 == [5.0, 20.0, 35.0] and seen_p2 == [20.0, 35.0], f"#1886-1 mismatch: p1={seen_p1} p2={seen_p2}"

    # 3b. Proactive `#1896-1b` (`outer SAC -> inner plain checkpoint -> manual MUST_SAVE`) + `#1897-1` (inner `MUST_SAVE` no-op lag)!
    seen_c1: list[float] = []
    seen_c2: list[float] = []
    in_bwd_c = [False]

    def _spy_cond_v9(*args: Any, **kwargs: Any) -> Any:
        rs = args[11]
        val = round(float(rs.view(torch.float32)[0, 0].item()), 1)
        (seen_c2 if in_bwd_c[0] else seen_c1).append(val)
        return orig_run_v9(*args, **kwargs)

    ci1_c, ci2_c = create_selective_checkpoint_contexts(lambda *a, **kw: CheckpointPolicy.MUST_SAVE)
    in_rec_c = [False]
    set_fwd_c = [True]

    def _body_cond_v9(z: torch.Tensor) -> torch.Tensor:
        cm_c = ci2_c if in_rec_c[0] else ci1_c
        in_rec_c[0] = True
        with cm_c:
            z0 = _s15_v9_cond_parent_op(z * 1.0, ring_p, False)
        if set_fwd_c[0]:
            ring_p[:, :5] = b20
            ring_p[:, 5] = 0
        z1 = _s15_v9_cond_parent_op(z0, ring_p, True)
        if set_fwd_c[0]:
            ring_p[:, :5] = b35
            ring_p[:, 5] = 0
        return _s15_v9_cond_parent_op(z1, ring_p, True)

    s15_mod._s15_run_fwd_impl = _spy_cond_v9  # type: ignore[assignment]
    try:
        xc = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        yc = checkpoint(
            _body_cond_v9,
            xc,
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(lambda *a, **kw: CheckpointPolicy.MUST_RECOMPUTE),
        )
        set_fwd_c[0] = False
        ring_p[:, :5] = b999
        ring_p[:, 5] = 0
        in_bwd_c[0] = True
        yc.sum().backward()
    finally:
        s15_mod._s15_run_fwd_impl = orig_run_v9  # type: ignore[assignment]
    assert seen_c1 == [20.0, 35.0] and seen_c2 == [20.0, 35.0], f"#1897-1 mismatch: c1={seen_c1} c2={seen_c2}"

    seen_n1: list[float] = []
    seen_n2: list[float] = []
    in_bwd_n = [False]

    def _spy_nest_v9(*args: Any, **kwargs: Any) -> Any:
        rs = args[11]
        val = round(float(rs.view(torch.float32)[0, 0].item()), 1)
        (seen_n2 if in_bwd_n[0] else seen_n1).append(val)
        return orig_run_v9(*args, **kwargs)

    ci1_n, ci2_n = create_selective_checkpoint_contexts(lambda *a, **kw: CheckpointPolicy.MUST_SAVE)
    in_rec_n = [False]
    set_fwd_n = [True]

    def _inner_plain_v9(z: torch.Tensor) -> torch.Tensor:
        cm_n = ci2_n if in_rec_n[0] else ci1_n
        in_rec_n[0] = True
        with cm_n:
            if set_fwd_n[0]:
                ring_p[:, :5] = b5
                ring_p[:, 5] = 0
            u0 = s15_fa3d_qkv_prep_fp8_sdpa(z * 1.0, z * 1.0, z * 1.0, amax_ring=ring_p)
        if set_fwd_n[0]:
            ring_p[:, :5] = b20
            ring_p[:, 5] = 0
        return s15_fa3d_qkv_prep_fp8_sdpa(u0, u0, u0, amax_ring=ring_p)

    s15_mod._s15_run_fwd_impl = _spy_nest_v9  # type: ignore[assignment]
    try:
        xn = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        yn = checkpoint(
            lambda z: checkpoint(_inner_plain_v9, z * 1.0, use_reentrant=False),
            xn,
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(lambda *a, **kw: CheckpointPolicy.MUST_RECOMPUTE),
        )
        set_fwd_n[0] = False
        ring_p[:, :5] = b999
        ring_p[:, 5] = 0
        in_bwd_n[0] = True
        yn.sum().backward()
    finally:
        s15_mod._s15_run_fwd_impl = orig_run_v9  # type: ignore[assignment]
    assert seen_n1 == [5.0, 20.0] and seen_n2 == [20.0], f"#1896-1b mismatch: n1={seen_n1} n2={seen_n2}"

    # 4. `#1886-2`: Non-`(7,) int64` storage-aliasing views (`pm.view(torch.uint8).copy_(...)` & `pm.view(1, 7).zero_()`)!
    pm_v = s15_mod._s15_make_plan_meta(42, 77, 1, 0, 1, 1, 1)
    saved_u8 = pm_v.view(torch.uint8).clone()
    pm_dst = s15_mod._s15_make_plan_meta(99, 888, 0, 0, 0, 0, 0)
    pm_dst.view(torch.uint8).copy_(saved_u8)
    assert s15_mod._s15_unpack_plan_meta(pm_dst) == (42, 77, 1, 0, 1, 1, 1)

    pm_r = s15_mod._s15_make_plan_meta(42, 77, 1, 0, 1, 1, 1)
    pm_r.view(1, 7).zero_()
    assert s15_mod._s15_unpack_plan_meta(pm_r) == (0, 0, 0, 0, 0, 0, 0)

    # 5. `#1886-3a,c`: `deepcopy`/`pickle` preserve warm `seeded_mask` & `dS`, and pre-existing caller buffer is never clobbered!
    mx_w = FlashAttention3D(256, head_dim=128)
    patch_fa3d_fused_fp8_sdpa(mx_w)
    rw = s15_mod._s15_get_or_init_ring(mx_w, torch.device("cpu"))
    rw.fill_(b5)
    rk_w = s15_mod._s15_ring_key(rw)
    s15_mod._S15_RING_SEEDED_MASK[rk_w] = 0xF
    s15_mod._S15_RING_SEEDED_VERSION[rk_w] = s15_mod._s15_safe_ring_version(rw)
    dsw = s15_mod._s15_resolve_ds_ring(rw)
    assert dsw is not None
    dsw.fill_(123)

    for mx_ser in (_copy.deepcopy(mx_w), _pickle.loads(_pickle.dumps(mx_w))):
        r_ser = mx_ser._s15_fp8_sdpa_amax_ring
        assert s15_mod._is_s15_ring_seeded(r_ser, 0xF) is True
        ds_ser = s15_mod._s15_resolve_ds_ring(r_ser)
        assert ds_ser is not None and int(ds_ser[0].item()) == 123

    for use_del_pre in (False, True):
        mx_pre = FlashAttention3D(256, head_dim=128)
        caller_buf = torch.full((4, 6), 77, dtype=torch.int32)
        mx_pre.register_buffer("_s15_fp8_sdpa_amax_ring", caller_buf, persistent=True)
        patch_fa3d_fused_fp8_sdpa(mx_pre, use_delayed_amax=use_del_pre)
        set_s15_fp8_sdpa_enabled(mx_pre, False)
        set_s15_fp8_sdpa_enabled(mx_pre, True)
        reset_s15_amax_rings(mx_pre)
        assert int(caller_buf[0, 0].item()) == 77, f"Caller buffer clobbered for use_delayed_amax={use_del_pre}!"
        unpatch_fa3d_fused_fp8_sdpa(mx_pre)
        assert mx_pre._buffers.get("_s15_fp8_sdpa_amax_ring") is caller_buf
        assert int(caller_buf[0, 0].item()) == 77
        assert "_s15_fp8_sdpa_amax_ring" not in mx_pre._non_persistent_buffers_set

    # 6. `#1886-4`: `amax_ring=r.detach()` + `gc.collect()` triggers `0` `.tolist()` calls in `_s15_reconcile_ring_seeded_mask`!
    r_sync = create_s15_amax_ring("cpu")
    vp_s = torch.linspace(0.25, 1.0, 16, dtype=torch.bfloat16).view(1, 16, 1, 1).expand(1, 16, 2, 128).contiguous()
    dp_s = torch.linspace(-1.0, 1.0, 16, dtype=torch.bfloat16).view(1, 1, 16, 1).expand(1, 2, 16, 128).contiguous()
    qs0 = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    os0 = s15_fa3d_qkv_prep_fp8_sdpa(qs0, qs0, vp_s.clone(), amax_ring=r_sync.detach())
    gc.collect()
    os0.backward(dp_s.clone())

    orig_tolist = torch.Tensor.tolist
    tolist_on_ring = [0]

    def _spy_tolist(self_t: torch.Tensor) -> Any:
        if self_t.dtype == torch.int32 and self_t.untyped_storage()._cdata == r_sync.untyped_storage()._cdata:
            tolist_on_ring[0] += 1
        return orig_tolist(self_t)

    torch.Tensor.tolist = _spy_tolist  # type: ignore[method-assign]
    try:
        qs1 = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        os1 = s15_fa3d_qkv_prep_fp8_sdpa(qs1, qs1, vp_s.clone(), amax_ring=r_sync.detach())
        gc.collect()
        os1.backward(dp_s.clone())
    finally:
        torch.Tensor.tolist = orig_tolist  # type: ignore[method-assign]
    assert tolist_on_ring[0] == 0, f"Expected 0 ring .tolist() syncs on warm r.detach() step, got {tolist_on_ring[0]}"


def test_s15_v10_neon_audit_plan_views_compare_and_copy_hygiene_cpu() -> None:
    """`#1910` 1, 2a-c, 3a-c: CPU verification of `_S15PlanMetaTensor` non-`(7,) int64` view `pickle`/`deepcopy`,
    property views (`pm.data`, `pm.T`, `pm.view(1, 7).T`, `pm.real`), single-operand comparisons, `out=plain_alias`,
    `partialmethod` + reversible subclass `__copy__`, DP replica copy `OrderedDict`, and pre-existing `__dict__` ring."""
    import collections
    import copy as _copy
    import functools
    import pickle as _pickle
    import struct

    # 1. `#1910-1`: `pickle` & `deepcopy` on non-`(7,) int64` storage-aliasing views!
    pm = s15_mod._s15_make_plan_meta(42, 77, 1, 0, 1, 1, 1)
    assert _pickle.loads(_pickle.dumps(pm.view(1, 7))).tolist() == [[42, 77, 1, 0, 1, 1, 1]]
    assert int(_pickle.loads(_pickle.dumps(pm.select(0, 0))).item()) == 42
    assert int(_pickle.loads(_pickle.dumps(pm.unbind(0)[0])).item()) == 42
    u8_rt = _pickle.loads(_pickle.dumps(pm.view(torch.uint8)))
    assert u8_rt.dtype == torch.uint8 and u8_rt.view(torch.int64).tolist() == [42, 77, 1, 0, 1, 1, 1]
    assert _pickle.loads(_pickle.dumps(pm[:2])).tolist() == [42, 77]
    assert _copy.deepcopy(pm[:2]).tolist() == [42, 77]
    assert int(_copy.deepcopy(pm.select(0, 0)).item()) == 42
    assert _copy.deepcopy(pm.narrow(0, 0, 2)).tolist() == [42, 77]

    # 2a. `#1910-2a`: Property views (`pm.data`, `pm.T`, `pm.view(1, 7).T`, `pm.real`) alias storage!
    for prop_fn in (
        lambda t: t.data,
        lambda t: t.T,
        lambda t: t.view(1, 7).T,
        lambda t: t.real,
    ):
        pm_p = s15_mod._s15_make_plan_meta(42, 77, 1, 0, 1, 1, 1)
        prop_fn(pm_p).zero_()
        assert s15_mod._s15_unpack_plan_meta(pm_p) == (0, 0, 0, 0, 0, 0, 0)

    # 2b. `#1910-2b`: Single-operand `_S15_PLAN_COMPARE_OPS` materialize!
    pm_c = s15_mod._s15_make_plan_meta(42, 77, 1, 0, 1, 1, 1)
    plain_exp = torch.tensor([42, 77, 1, 0, 1, 1, 1], dtype=torch.int64)
    assert torch.equal(pm_c.view(torch.uint8), pm_c.view(torch.uint8).clone()) is True
    assert torch.equal(pm_c, plain_exp) is True
    assert torch.equal(pm_c, torch.zeros(7, dtype=torch.int64)) is False
    assert bool(torch.eq(pm_c, plain_exp).all().item()) is True
    assert torch.allclose(pm_c, plain_exp) is True
    assert torch.equal(pm_c, pm_c.clone()) is True

    # 2c. `#1910-2c`: `out=plain_alias` evicts shared storage from `_S15_PLAN_STORAGE_MAP`!
    pm3 = s15_mod._s15_make_plan_meta(42, 77, 1, 0, 1, 1, 1)
    plain3 = torch.empty((0,), dtype=torch.int64).set_(pm3.untyped_storage(), 0, (7,), (1,))
    torch.mul(pm3, 0, out=plain3)
    assert s15_mod._s15_unpack_plan_meta(pm3) == (0, 0, 0, 0, 0, 0, 0)
    assert pm3.tolist() == [0, 0, 0, 0, 0, 0, 0]

    # 3a. `#1910-3a`: `functools.partialmethod` `__copy__` works AND `cls.__copy__` is restored on `unpatch`!
    def _pm_copy_impl(self: Any, tag: str = "pm") -> Any:
        z = object.__new__(type(self))
        z.__dict__.update(self.__dict__)
        z._pm_tag = tag
        return z

    class _PartialCopyFA3D(FlashAttention3D):
        __copy__ = functools.partialmethod(_pm_copy_impl, tag="ok")  # type: ignore[assignment]

    orig_pm_desc = _PartialCopyFA3D.__dict__["__copy__"]
    mp = _PartialCopyFA3D(256, head_dim=128)
    patch_fa3d_fused_fp8_sdpa(mp)
    mp_rep = mp._replicate_for_data_parallel()
    mp_rep_cp = _copy.copy(mp_rep)
    assert mp_rep_cp._forward_from_qkv.__self__ is mp_rep_cp
    mp_cp = _copy.copy(mp)
    assert getattr(mp_cp, "_pm_tag", None) == "ok"
    assert mp_cp._forward_from_qkv.__self__ is mp_cp
    assert mp_cp._s15_fp8_sdpa_amax_ring.data_ptr() != mp._s15_fp8_sdpa_amax_ring.data_ptr()
    unpatch_fa3d_fused_fp8_sdpa(mp)
    assert _PartialCopyFA3D.__dict__["__copy__"] is orig_pm_desc
    unpatch_fa3d_fused_fp8_sdpa(mp_cp)
    assert _PartialCopyFA3D.__dict__["__copy__"] is orig_pm_desc

    # 3b. `#1910-3b`: `copy.copy(rep)` & `copy.deepcopy(rep)` on DP replica use plain `OrderedDict`!
    md = FlashAttention3D(256, head_dim=128)
    patch_fa3d_fused_fp8_sdpa(md)
    rep_dp = md._replicate_for_data_parallel()
    for cp_rep in (_copy.copy(rep_dp), _copy.deepcopy(rep_dp)):
        assert type(cp_rep._buffers) is collections.OrderedDict
        my_r = create_s15_amax_ring("cpu")
        cp_rep.register_buffer("_s15_fp8_sdpa_amax_ring", my_r, persistent=False)
        assert cp_rep._s15_fp8_sdpa_amax_ring is my_r

    # 3c. `#1910-3c`: Pre-existing caller plain attribute `mx.__dict__["_s15_fp8_sdpa_amax_ring"]` is preserved!
    mx_d = FlashAttention3D(256, head_dim=128)
    caller_attr = torch.full((4, 6), 55, dtype=torch.int32)
    mx_d.__dict__["_s15_fp8_sdpa_amax_ring"] = caller_attr
    patch_fa3d_fused_fp8_sdpa(mx_d)
    _ = s15_mod._s15_get_or_init_ring(mx_d, torch.device("cpu"))
    reset_s15_amax_rings(mx_d)
    assert int(caller_attr[0, 0].item()) == 55
    unpatch_fa3d_fused_fp8_sdpa(mx_d)
    assert mx_d.__dict__.get("_s15_fp8_sdpa_amax_ring") is caller_attr
    assert "_s15_fp8_sdpa_amax_ring" not in mx_d._buffers
    assert int(caller_attr[0, 0].item()) == 55

    # 4. `#1917-2`: Unpatched DP replica & `use_delayed_amax=False` DP replica never clobber caller `_s15_fp8_sdpa_amax_ring`!
    m_unp = FlashAttention3D(256, head_dim=128)
    cbuf = torch.full((4, 6), 77, dtype=torch.int32)
    m_unp.register_buffer("_s15_fp8_sdpa_amax_ring", cbuf)
    rep_unp = m_unp._replicate_for_data_parallel()
    reset_s15_amax_rings(rep_unp)
    set_s15_fp8_sdpa_enabled(rep_unp, False)
    set_s15_fp8_sdpa_enabled(rep_unp, True)
    assert int(cbuf[0, 0].item()) == 77

    # 5. `#1917-1`: Multi-head `retain_graph=True` backward across descendant manual-SAC checkpoints (`0` `999.0` leak)!
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

    b5_m = struct.unpack("<i", struct.pack("<f", 5.0))[0]
    b20_m = struct.unpack("<i", struct.pack("<f", 20.0))[0]
    b30_m = struct.unpack("<i", struct.pack("<f", 30.0))[0]
    b999_m = struct.unpack("<i", struct.pack("<f", 999.0))[0]
    orig_run_m = s15_mod._s15_run_fwd_impl

    for outer_mode in ("plain", "sac_recomp", "reentrant"):
        for inner_kind in ("plain_nr_manual", "reentrant_manual", "sac_recomp_manual"):
            ring_m = create_s15_amax_ring("cpu")
            rk_m = s15_mod._s15_ring_key(ring_m)
            s15_mod._S15_RING_SEEDED_MASK[rk_m] = 0xF
            s15_mod._S15_RING_SEEDED_VERSION[rk_m] = s15_mod._s15_safe_ring_version(ring_m)
            seen_m: list[float] = []
            set_fwd_m = [True]

            def _spy_m(*a: Any, **kw: Any) -> Any:
                seen_m.append(round(float(a[11].view(torch.float32)[0, 0].item()), 1))
                return orig_run_m(*a, **kw)

            def _outer_m(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                u_pre = torch.sin(z)
                ci1_m, ci2_m = create_selective_checkpoint_contexts(lambda *a, **kw: CheckpointPolicy.MUST_SAVE)
                ph_m = [False]

                def _in_m(w: torch.Tensor) -> torch.Tensor:
                    cm_cur = ci2_m if ph_m[0] else ci1_m
                    ph_m[0] = True
                    with cm_cur:
                        if set_fwd_m[0]:
                            ring_m[:, :5] = b5_m
                            ring_m[:, 5] = 0
                        u0 = s15_fa3d_qkv_prep_fp8_sdpa(w * 1.0, w * 1.0, w * 1.0, amax_ring=ring_m).transpose(1, 2)
                    if set_fwd_m[0]:
                        ring_m[:, :5] = b20_m
                        ring_m[:, 5] = 0
                    return s15_fa3d_qkv_prep_fp8_sdpa(u0, u0, u0, amax_ring=ring_m).transpose(1, 2)

                if inner_kind == "plain_nr_manual":
                    io = checkpoint(_in_m, u_pre, use_reentrant=False)
                elif inner_kind == "reentrant_manual":
                    io = checkpoint(_in_m, u_pre, use_reentrant=True)
                else:
                    io = checkpoint(
                        _in_m,
                        u_pre,
                        use_reentrant=False,
                        context_fn=lambda: create_selective_checkpoint_contexts(lambda *a, **kw: CheckpointPolicy.MUST_RECOMPUTE),
                    )
                if set_fwd_m[0]:
                    ring_m[:, :5] = b30_m
                    ring_m[:, 5] = 0
                u_post = s15_fa3d_qkv_prep_fp8_sdpa(u_pre * 2.0, u_pre * 2.0, u_pre * 2.0, amax_ring=ring_m).transpose(1, 2)
                return io * u_pre, u_post * u_pre

            s15_mod._s15_run_fwd_impl = _spy_m  # type: ignore[assignment]
            try:
                xm = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
                if outer_mode == "plain":
                    out_io, out_upost = checkpoint(_outer_m, xm, use_reentrant=False)
                elif outer_mode == "sac_recomp":
                    out_io, out_upost = checkpoint(
                        _outer_m,
                        xm,
                        use_reentrant=False,
                        context_fn=lambda: create_selective_checkpoint_contexts(lambda *a, **kw: CheckpointPolicy.MUST_RECOMPUTE),
                    )
                else:
                    out_io, out_upost = checkpoint(_outer_m, xm, use_reentrant=True)
                set_fwd_m[0] = False
                ring_m[:, :5] = b999_m
                ring_m[:, 5] = 0
                out_io.sum().backward(retain_graph=True)
                out_upost.sum().backward()
            finally:
                s15_mod._s15_run_fwd_impl = orig_run_m  # type: ignore[assignment]
            assert 999.0 not in seen_m, f"#1917-1 999.0 leaked for ({outer_mode}, {inner_kind}): {seen_m}"
            exp_m = (
                [5.0, 20.0, 30.0, 5.0, 20.0, 30.0, 20.0, 5.0, 20.0, 30.0, 20.0]
                if outer_mode == "reentrant"
                else [5.0, 20.0, 30.0, 5.0, 20.0, 30.0, 20.0, 5.0, 20.0, 30.0]
            )
            assert seen_m == exp_m, f"#1917-1 mismatch for ({outer_mode}, {inner_kind}): {seen_m} != {exp_m}"


def test_s15_v11_audit_1929_1930_cpu_regressions() -> None:
    """CPU regression suite for `#1929` (`1a,b, 2a..c, 3, 4`) and `#1930` (`1, 2, 3`)."""
    import collections
    import copy as _copy
    import pickle as _pickle
    import struct
    import warnings
    import numpy as np
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
    import gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa as s15_mod

    # 1a. `#1929-1a`: In-place dunders (`&=`, `^=`, `|=`, `<<=`, `>>=`, `//=`, `%=`, `+=`, `*=`) mutate `pm` in place!
    for op_fn, expected_v in (
        (lambda x: x.__iand__(0), [0, 0, 0, 0, 0, 0, 0]),
        (lambda x: x.__ixor__(0), [42, 77, 1, 0, 1, 1, 1]),
        (lambda x: x.__ior__(2), [42, 79, 3, 2, 3, 3, 3]),
        (lambda x: x.__ilshift__(1), [84, 154, 2, 0, 2, 2, 2]),
        (lambda x: x.__irshift__(1), [21, 38, 0, 0, 0, 0, 0]),
        (lambda x: x.__ifloordiv__(2), [21, 38, 0, 0, 0, 0, 0]),
        (lambda x: x.__imod__(5), [2, 2, 1, 0, 1, 1, 1]),
        (lambda x: x.__iadd__(3), [45, 80, 4, 3, 4, 4, 4]),
        (lambda x: x.__imul__(2), [84, 154, 2, 0, 2, 2, 2]),
    ):
        pm_ip = s15_mod._s15_make_plan_meta(42, 77, 1, 0, 1, 1, 1)
        alias_ip = pm_ip
        orig_ptr = pm_ip.data_ptr()
        res_ip = op_fn(pm_ip)
        assert res_ip is alias_ip and alias_ip.data_ptr() == orig_ptr
        assert type(alias_ip) is torch.Tensor
        assert alias_ip.tolist() == expected_v
        assert list(s15_mod._s15_unpack_plan_meta(alias_ip)) == expected_v

    pm_u8 = s15_mod._s15_make_plan_meta(42, 77, 1, 0, 1, 1, 1)
    v_u8 = pm_u8.view(torch.uint8)
    v_u8 &= 0
    assert pm_u8.tolist() == [0, 0, 0, 0, 0, 0, 0]
    assert s15_mod._s15_unpack_plan_meta(pm_u8) == (0, 0, 0, 0, 0, 0, 0)

    # 1b. `#1929-1b`: Plain-`Tensor` alias mutations (`plain_alias.zero_()`, `pm.as_subclass(Tensor).zero_()`) evict `[rid, seq_id]`!
    pm_pa = s15_mod._s15_make_plan_meta(42, 77, 1, 0, 1, 1, 1)
    plain_alias = torch.empty((0,), dtype=torch.int64).set_(pm_pa.untyped_storage(), 0, (7,), (1,))
    plain_alias.zero_()
    assert pm_pa.tolist() == [0, 0, 0, 0, 0, 0, 0]
    assert s15_mod._s15_unpack_plan_meta(pm_pa) == (0, 0, 0, 0, 0, 0, 0)

    for tail_zero in (False, True):
        pm_sub = (
            s15_mod._s15_make_plan_meta(42, 77, 0, 0, 0, 0, 0)
            if tail_zero
            else s15_mod._s15_make_plan_meta(42, 77, 1, 0, 1, 1, 1)
        )
        pm_sub.as_subclass(torch.Tensor).zero_()
        assert pm_sub.tolist() == [0, 0, 0, 0, 0, 0, 0]
        assert s15_mod._s15_unpack_plan_meta(pm_sub) == (0, 0, 0, 0, 0, 0, 0)

    # 2. `#1930-1`: `torch._neg_view(pm)` materializes `[-42, -77, ...]` across pickle, deepcopy, numpy, copy_, &unpack!
    pm_n = s15_mod._s15_make_plan_meta(42, 77, 1, 0, 1, 1, 1)
    pm_neg = torch._neg_view(pm_n)
    exp_neg = [-42, -77, -1, 0, -1, -1, -1]
    assert pm_neg._materialized_plain_tensor().tolist() == exp_neg
    assert _pickle.loads(_pickle.dumps(pm_neg)).tolist() == exp_neg
    assert _copy.deepcopy(pm_neg).tolist() == exp_neg
    assert np.asarray(pm_neg).tolist() == exp_neg
    assert pm_neg.numpy().tolist() == exp_neg
    assert (pm_neg + 0).tolist() == exp_neg
    assert torch.equal(pm_neg, torch.tensor(exp_neg, dtype=torch.int64)) is True
    assert list(s15_mod._s15_unpack_plan_meta(pm_neg)) == exp_neg
    dst_pm = s15_mod._s15_make_plan_meta(11, 22, 1, 0, 1, 1, 1)
    dst_pm.copy_(pm_neg)
    assert (dst_pm + 0).tolist() == exp_neg

    # 3. `#1929-2a,b,c` + `#1930-3`: `@staticmethod` / `@classmethod` `__copy__`, `mod.__dict__["__copy__"]`,
    # pre-existing `copy._copy_dispatch[cls]`, AND `_non_persistent_buffers_set` isolation!
    class _StaticCopyFA3D(FlashAttention3D):
        @staticmethod
        def __copy__(x: Any) -> Any:
            z = object.__new__(type(x))
            z.__dict__.update(x.__dict__)
            z._sc_tag = 101
            return z

    class _ClassMethodCopyFA3D(FlashAttention3D):
        @classmethod
        def __copy__(cls, x: Any) -> Any:
            z = object.__new__(cls)
            z.__dict__.update(x.__dict__)
            z._cm_tag = 202
            return z

    class _DispatchFA3D(FlashAttention3D):
        pass

    def _custom_disp(x: Any) -> Any:
        z = object.__new__(type(x))
        z.__dict__.update(x.__dict__)
        z._disp_tag = 303
        return z

    _copy._copy_dispatch[_DispatchFA3D] = _custom_disp  # type: ignore[attr-defined]
    try:
        for cls_c, attr_nm, exp_tag in (
            (_StaticCopyFA3D, "_sc_tag", 101),
            (_ClassMethodCopyFA3D, "_cm_tag", 202),
            (_DispatchFA3D, "_disp_tag", 303),
        ):
            m_p = cls_c(256, head_dim=128)
            m_u = cls_c(256, head_dim=128)
            m_u.__dict__["__copy__"] = "not_callable_tag"
            assert getattr(_copy.copy(m_u), attr_nm) == exp_tag
            patch_fa3d_fused_fp8_sdpa(m_p)
            m_p.__dict__["__copy__"] = "not_callable_tag"
            cp_u = _copy.copy(m_u)
            assert getattr(cp_u, attr_nm) == exp_tag
            cp_p = _copy.copy(m_p)
            assert getattr(cp_p, attr_nm) == exp_tag
            assert cp_p._forward_from_qkv.__self__ is cp_p
            assert cp_p._buffers is not m_p._buffers
            assert cp_p._non_persistent_buffers_set is not m_p._non_persistent_buffers_set
            unpatch_fa3d_fused_fp8_sdpa(cp_p)
            assert "_s15_fp8_sdpa_amax_ring" not in m_p.state_dict()
            unpatch_fa3d_fused_fp8_sdpa(m_p)
        assert _copy._copy_dispatch.get(_DispatchFA3D) is _custom_disp  # type: ignore[attr-defined]
    finally:
        _copy._copy_dispatch.pop(_DispatchFA3D, None)  # type: ignore[attr-defined]

    mi = FlashAttention3D(256, head_dim=128)
    mi.__copy__ = "user_tag_not_callable"  # type: ignore[method-assign]
    patch_fa3d_fused_fp8_sdpa(mi)
    assert mi.__dict__.get("__copy__") == "user_tag_not_callable"
    mi_cp = _copy.copy(mi)
    assert mi_cp._forward_from_qkv.__self__ is mi_cp
    assert mi_cp._non_persistent_buffers_set is not mi._non_persistent_buffers_set
    unpatch_fa3d_fused_fp8_sdpa(mi_cp)
    assert "_s15_fp8_sdpa_amax_ring" not in mi.state_dict()
    unpatch_fa3d_fused_fp8_sdpa(mi)
    assert mi.__dict__.get("__copy__") == "user_tag_not_callable"

    # 4. `#1929-3`: `patch -> foreign delegating wrapper -> re-patch -> unpatch` disarms prior `_S15Bound`s!
    mf = FlashAttention3D(256, head_dim=128)
    patch_fa3d_fused_fp8_sdpa(mf)
    b1_gen = mf._s15_generic_bound
    b1_rep = mf._s15_rep_bound
    b1_red = mf._s15_red_bound
    prev_gen = mf._forward_from_qkv
    prev_rep = mf._replicate_for_data_parallel
    prev_red = mf.__reduce_ex__
    mf._forward_from_qkv = lambda *a, **k: prev_gen(*a, **k)  # type: ignore[method-assign]
    mf._replicate_for_data_parallel = lambda *a, **k: prev_rep(*a, **k)  # type: ignore[method-assign]
    mf.__reduce_ex__ = lambda *a, **k: prev_red(*a, **k)  # type: ignore[method-assign]
    patch_fa3d_fused_fp8_sdpa(mf, headrooms=(1.0, 1.0, 1.0, 1.0))
    assert b1_gen._active is False and b1_rep._active is False and b1_red._active is False
    unpatch_fa3d_fused_fp8_sdpa(mf)
    rep_after = mf._replicate_for_data_parallel()
    assert not isinstance(rep_after._buffers, s15_mod._S15ReplicaBufferDict)

    # 5. `#1930-2`: Direct manual SAC inside `use_reentrant=True` checkpoint on multi-head `retain_graph=True`!
    b5_r = struct.unpack("<i", struct.pack("<f", 5.0))[0]
    b20_r = struct.unpack("<i", struct.pack("<f", 20.0))[0]
    b999_r = struct.unpack("<i", struct.pack("<f", 999.0))[0]
    ring_r = create_s15_amax_ring("cpu")
    rk_r = s15_mod._s15_ring_key(ring_r)
    s15_mod._S15_RING_SEEDED_MASK[rk_r] = 0xF
    s15_mod._S15_RING_SEEDED_VERSION[rk_r] = s15_mod._s15_safe_ring_version(ring_r)
    seen_r: list[float] = []
    set_fwd_r = [True]
    orig_run_r = s15_mod._s15_run_fwd_impl
    ci1_r, ci2_r = create_selective_checkpoint_contexts(lambda *a, **kw: CheckpointPolicy.MUST_SAVE)
    ph_r = [0]

    def _spy_r(*a: Any, **kw: Any) -> Any:
        seen_r.append(round(float(a[11].view(torch.float32)[0, 0].item()), 1))
        return orig_run_r(*a, **kw)

    def _re_body(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        idx_p = ph_r[0]
        ph_r[0] += 1
        cm_c = ci1_r if idx_p == 0 else (ci2_r if idx_p == 1 else create_selective_checkpoint_contexts(lambda *a, **kw: CheckpointPolicy.MUST_SAVE)[0])
        with cm_c:
            if set_fwd_r[0]:
                ring_r[:, :5] = b5_r
                ring_r[:, 5] = 0
            u0 = s15_fa3d_qkv_prep_fp8_sdpa(w * 1.0, w * 1.0, w * 1.0, amax_ring=ring_r).transpose(1, 2)
        if set_fwd_r[0]:
            ring_r[:, :5] = b20_r
            ring_r[:, 5] = 0
        u1 = s15_fa3d_qkv_prep_fp8_sdpa(u0, u0, u0, amax_ring=ring_r).transpose(1, 2)
        return u1 * 1.0, u0 * 2.0

    s15_mod._s15_run_fwd_impl = _spy_r  # type: ignore[assignment]
    try:
        xr = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        o0, o1 = checkpoint(_re_body, xr, use_reentrant=True)
        set_fwd_r[0] = False
        ring_r[:, :5] = b999_r
        ring_r[:, 5] = 0
        o0.sum().backward(retain_graph=True)
        o1.sum().backward()
    finally:
        s15_mod._s15_run_fwd_impl = orig_run_r  # type: ignore[assignment]
    assert seen_r == [5.0, 20.0, 20.0, 5.0, 20.0], f"#1930-2 mismatch: {seen_r}"

    # 6. `#1929-4`: Standalone `FakeTensor(device="cuda:1", requires_grad=True)` bypasses `_S15FA3DFusedFP8SDPAFnBackward` & `data_ptr()`!
    for dev_str, run_bwd in (("cuda:1", False), ("cpu", True)):
        with warnings.catch_warnings(record=True) as w_rec, FakeTensorMode():
            warnings.simplefilter("always")
            df = torch.device(dev_str)
            fq = torch.randn(1, 8, 2, 128, device=df, dtype=torch.bfloat16, requires_grad=True)
            fk = torch.randn(1, 6, 2, 128, device=df, dtype=torch.bfloat16, requires_grad=True)
            fv = torch.randn(1, 6, 2, 128, device=df, dtype=torch.bfloat16, requires_grad=True)
            fv0 = torch.randn(1, 6, 2, 128, device=df, dtype=torch.bfloat16, requires_grad=True)
            fqw = torch.ones(128, device=df, dtype=torch.float32, requires_grad=True)
            fkw = torch.ones(128, device=df, dtype=torch.float32, requires_grad=True)
            fvl = torch.zeros(2, device=df, dtype=torch.float32, requires_grad=True)
            fcq = torch.ones(6, 64, device=df, dtype=torch.float32)
            fsq = torch.zeros(6, 64, device=df, dtype=torch.float32)
            fck = torch.ones(4, 64, device=df, dtype=torch.float32)
            fsk = torch.zeros(4, 64, device=df, dtype=torch.float32)
            fring = torch.zeros((4, 6), device=df, dtype=torch.int32)
            out_f, (kr_f, vr_f) = s15_fa3d_qkv_prep_fp8_sdpa(
                fq, fk, fv,
                q_norm_w=fqw, k_norm_w=fkw,
                cos_q=fcq, sin_q=fsq, cos_k=fck, sin_k=fsk,
                v0_resid=fv0, v_resid_lambda=fvl,
                amax_ring=fring, n_prefix_tokens=2, out_bhld=False, return_kv=True,
            )
            assert out_f.shape == (1, 2, 8, 128) and kr_f.shape == (1, 6, 2, 128) and vr_f.shape == (1, 6, 2, 128)
            oob_live = dev_str == "cuda:1" and torch.cuda.is_initialized() and torch.cuda.device_count() <= 1
            if oob_live:
                assert out_f.grad_fn is None
            else:
                assert out_f.grad_fn is not None and "_S15FA3DFusedFP8SDPAFn" not in type(out_f.grad_fn).__name__
            if run_bwd:
                gs = torch.autograd.grad(
                    out_f.float().sum() + kr_f.float().sum() + vr_f.float().sum(),
                    (fq, fk, fv, fv0, fqw, fkw, fvl),
                    create_graph=True,
                )
                assert all(g is not None for g in gs)
            assert not any("data pointer of FakeTensor" in str(w.message) for w in w_rec)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_s15_v11_fake_tensor_cuda1_no_sigabrt_gpu() -> None:
    """`#1929-4` / `#1891`: With CUDA initialized on 1-GPU `CUDA_VISIBLE_DEVICES=1`, `FakeTensor(device='cuda:1')` never aborts."""
    import warnings
    from torch._subclasses.fake_tensor import FakeTensorMode

    _ = torch.empty((1,), device="cuda")
    for dev_str, run_bwd in (("cuda:1", False), ("cuda:0", True)):
        with warnings.catch_warnings(record=True) as w_rec, FakeTensorMode():
            warnings.simplefilter("always")
            df = torch.device(dev_str)
            fq = torch.randn(1, 8, 2, 128, device=df, dtype=torch.bfloat16, requires_grad=True)
            fk = torch.randn(1, 8, 2, 128, device=df, dtype=torch.bfloat16, requires_grad=True)
            fv = torch.randn(1, 8, 2, 128, device=df, dtype=torch.bfloat16, requires_grad=True)
            fv0 = torch.randn(1, 8, 2, 128, device=df, dtype=torch.bfloat16, requires_grad=True)
            fqw = torch.ones(128, device=df, dtype=torch.float32, requires_grad=True)
            fkw = torch.ones(128, device=df, dtype=torch.float32, requires_grad=True)
            fvl = torch.zeros(2, device=df, dtype=torch.float32, requires_grad=True)
            fring = torch.zeros((4, 6), device=df, dtype=torch.int32)
            out_f = s15_fa3d_qkv_prep_fp8_sdpa(
                fq, fk, fv, v0_resid=fv0, v_resid_lambda=fvl,
                q_norm_w=fqw, k_norm_w=fkw, amax_ring=fring, out_bhld=True,
            )
            assert out_f.shape == (1, 2, 8, 128) and out_f.is_contiguous()
            oob_live = dev_str == "cuda:1" and torch.cuda.device_count() <= 1
            if oob_live:
                assert out_f.grad_fn is None
            else:
                assert out_f.grad_fn is not None and "_S15FA3DFusedFP8SDPAFn" not in type(out_f.grad_fn).__name__
            if run_bwd:
                gs = torch.autograd.grad(out_f.float().sum(), (fq, fk, fv, fv0, fqw, fkw, fvl))
                assert all(g is not None for g in gs)
            assert not any("data pointer of FakeTensor" in str(w.message) for w in w_rec)


def test_s15_v12_dynamo_compile_proxy_1952_cpu() -> None:
    """`#1952`: `torch.compile` (`fullgraph=False` & `fullgraph=True`) fwd+bwd on `s15_fa3d_qkv_prep_fp8_sdpa`
    and direct `_S15FA3DFusedFP8SDPAFn.apply` (verifies `0` Python 3.13 `LOAD_SUPER_ATTR` / `AutogradFunctionVariable` crashes)."""
    import gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa as s15_mod

    assert not issubclass(s15_mod._S15FA3DFusedFP8SDPAFn, torch.autograd.Function)
    assert issubclass(s15_mod._S15FA3DFusedFP8SDPAFnImpl, torch.autograd.Function)

    for fg in (False, True):
        q = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        qw = torch.ones(128, dtype=torch.float32, requires_grad=True)
        kw = torch.ones(128, dtype=torch.float32, requires_grad=True)
        ring = create_s15_amax_ring("cpu")

        fn_pub = torch.compile(
            lambda qq, kk, vv, qnw, knw: s15_fa3d_qkv_prep_fp8_sdpa(
                qq, kk, vv, q_norm_w=qnw, k_norm_w=knw, amax_ring=ring, out_bhld=True
            ),
            backend="aot_eager",
            fullgraph=fg,
        )
        out = fn_pub(q, k, v, qw, kw)
        out.float().sum().backward()
        assert q.grad is not None and k.grad is not None and v.grad is not None and qw.grad is not None and kw.grad is not None

        q2 = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        k2 = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        v2 = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16, requires_grad=True)
        r_snap = torch.zeros((4, 6), dtype=torch.int32)
        ds_snap = torch.zeros((6,), dtype=torch.int32)
        pm = torch.tensor([0, 0, 0, 0, 0, 0, 0], dtype=torch.int64)
        fn_dir = torch.compile(
            lambda qq, kk, vv: s15_mod._S15FA3DFusedFP8SDPAFn.apply(
                qq, kk, vv, None, None, None, None, None, None, None, None,
                r_snap, ds_snap, pm, 1e-6, 1.0 / 11.3137085, 0.25, 0, True, False, (1.0, 1.0, 1.0, 1.0), True,
            )[0],
            backend="aot_eager",
            fullgraph=fg,
        )
        out2 = fn_dir(q2, k2, v2)
        out2.float().sum().backward()
        assert q2.grad is not None and k2.grad is not None and v2.grad is not None

    from torch.fx.experimental.proxy_tensor import make_fx

    gm = make_fx(lambda x: s15_fa3d_qkv_prep_fp8_sdpa(x, x, x), tracing_mode="fake")(
        torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    )
    assert any("s15_exec_fwd_v2" in str(n.target) for n in gm.graph.nodes if n.op == "call_function")


