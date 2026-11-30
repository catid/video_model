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

    # (c) `#330` Cold-Recovery: externally zeroing GPU ring while seeded bitmask stays set must NEVER NaN!
    ring_cr = create_s15_amax_ring(dev)
    s15_mod._mark_s15_ring_seeded(ring_cr, (1 << 4) - 1)
    ring_cr.zero_()  # simulate external zero / checkpoint load without reset_s15_amax_ring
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
    # Self-healed: slot 5 now holds real amaxes for next step!
    assert all(ring_cr[s, 5].item() > 0 for s in range(S15_RING_NUM_SITES))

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
    for use_fused_asym_cls in (False, True):
        m_s15 = copy.deepcopy(m_ref)
        if use_fused_asym_cls:
            patch_asymkv_fused_mxfp8(m_s15, convert_plain_fa3d=True, min_hw=16)
        patch_trunk_crossblock_l2_q1(m_s15, mode="q1", nvfp4_skip_last_n=1, nvfp4_min_m=16)
        s15_info = patch_fa3d_fused_fp8_sdpa(m_s15)
        assert s15_info["patched"] == 3
        assert s15_info["asym_patched"] == (3 if use_fused_asym_cls else 0)

        for step in range(3):
            m_s15.zero_grad(set_to_none=True)
            x_in = x5.clone().requires_grad_(True)
            r_in = r5.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                res_m = run_crossblock_trunk_sequence(
                    m_s15.blocks, x_in, regs=r_in,
                    first_a_idx=0, use_value_resid=True,
                    norm_f=m_s15.norm_f, tap_set={2},
                )
            res_m["taps"][0].float().mean().backward()
            assert torch.isfinite(res_m["x"]).all() and torch.isfinite(x_in.grad).all()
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

    # Trigger ALL 7 Triton kernels (Step 0 exact + Step 1 delayed + rotate + dO delayed + bwd prep)
    for _ in range(2):
        qi = q.clone().requires_grad_(True)
        o = s15_fa3d_qkv_prep_fp8_sdpa(
            qi, k.clone().requires_grad_(True), v.clone().requires_grad_(True),
            q_norm_w=qw.clone().requires_grad_(True), k_norm_w=kw.clone().requires_grad_(True),
            cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
            v0_resid=v0.clone().requires_grad_(True), v_resid_lambda=vl.clone().requires_grad_(True),
            amax_ring=ring, n_prefix_tokens=R, out_bhld=False,
        )
        o.float().mean().backward()

    kernels = [
        ("_s15_rotate_amax_ring_kernel", s15_mod._s15_rotate_amax_ring_kernel),
        ("_s15_seed_ring_from_qkv_scales_kernel", s15_mod._s15_seed_ring_from_qkv_scales_kernel),
        ("_s15_seed_ring_from_do_scales_kernel", s15_mod._s15_seed_ring_from_do_scales_kernel),
        ("_s15_fa3d_qkv_prep_fp8_delayed_kernel", s15_mod._s15_fa3d_qkv_prep_fp8_delayed_kernel),
        ("_s15_fa3d_qkv_prep_bf16_and_amax_kernel", s15_mod._s15_fa3d_qkv_prep_bf16_and_amax_kernel),
        ("_s15_fp8_do_delayed_quant_kernel", s15_mod._s15_fp8_do_delayed_quant_kernel),
        ("_s15_fa3d_qkv_prep_bwd_kernel", s15_mod._s15_fa3d_qkv_prep_bwd_kernel),
        ("_s15_reduce_bwd_parts_kernel", s15_mod._s15_reduce_bwd_parts_kernel),
    ]
    checked = 0
    for kname, kfn in kernels:
        dev_cache = kfn.device_caches[dev_idx][0]
        assert len(dev_cache) > 0, f"Kernel {kname} was never compiled!"
        for spec_key, ck in dev_cache.items():
            spills = int(getattr(ck, "n_spills", 0))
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
    import inspect
    from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _cp

    src = inspect.getsource(_cp._get_or_build_bwd_plan)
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
    _g9._gen9_run_norm1_qkv_pending(fb, x_dummy, None, thw=(1, 2, 2), n_prefix_tokens=4, return_y=False, attn_mask=None, salience_map=sal)
    assert seen_kw.get("salience_map") is sal
    seen_kw.clear()
    _gl._gluon_run_norm1_qkv_pending(fb, x_dummy, None, thw=(1, 2, 2), n_prefix_tokens=4, return_y=False, attn_mask=None, salience_map=sal)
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
    assert tuple(ring.shape) == (s15_mod.S15_RING_ROWS, S15_RING_SLOTS) and s15_mod._s15_ring_has_ds(ring)
    assert not s15_mod._s15_ring_has_ds(torch.zeros((S15_RING_NUM_SITES, S15_RING_SLOTS), dtype=torch.int32))
    # CPU rotation shifts the dS row like every other site
    ring[s15_mod.S15_SITE_DS, 5] = torch.tensor(0.125, dtype=torch.float32).view(torch.int32)
    s15_mod._s15_rotate_amax_ring_v1(ring)
    assert float(ring[s15_mod.S15_SITE_DS, 4].view(torch.float32)) == 0.125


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
    stats = []
    for step in range(3):
        qs, ks, vs = (t.clone().requires_grad_() for t in (q, k, v))
        o = s15_fa3d_qkv_prep_fp8_sdpa(qs, ks, vs, amax_ring=ring, use_delayed_amax=True)
        o.backward(do.transpose(1, 2))
        torch.cuda.synchronize()
        c_next = float(ring[s15_mod.S15_SITE_DS, 5].view(torch.float32))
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
    s15_fa3d_qkv_prep_fp8_sdpa(q, k, v, amax_ring=ring, use_delayed_amax=True).float().sum().backward()
    torch.cuda.synchronize()
    assert int(ring[s15_mod.S15_SITE_DS, 5]) == 0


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
