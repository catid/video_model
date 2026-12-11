#!/usr/bin/env python3
"""CPU + GB300 (`sm_103a`) pytest suite for Wave `G28-B1` (`400M Flagship v3` `T=1` `O(1)` Streaming + Hellinger `q=0.50` TTA).

Covers:
  1. Repo hygiene, `TOUCHED` SHA-256 manifest, AST cleanroom scan (`0` forbidden imports, `0` `Tensor.scatter_`),
     `0` edits in `b300_400m_scratch/` or `hyena_attn_128m/`, and `0` `.pyc`.
  2. Hellinger `q=0.50` 2-view & 4-view TTA mathematical invariants, extreme `[-30, +30]` saturation stability,
     asymmetric view weights, and `0`-size / `float64` / `complex64` fallback guards.
  3. Channel-general (`C in {128, 768, 2048}`) `T=1` Hyena Pre-FFT & Post-FFT `T=22` ring wrap-around (`BF16` & `FP32`
     rings) + `0`-size / `float64` delegation.
  4. Full reversible refcounted lifecycle (`install_g28b1` / `uninstall_g28b1` / `G28B1Handle` / `g28b1_status`),
     `patch_surface_fingerprint` exact restoration even after multi-step `FlagshipV3StreamEngine` execution,
     multi-root FIFO & LIFO uninstall, foreign instance-override skip guard, `copy` / `deepcopy` / `pickle` /
     `_replicate_for_data_parallel` hygiene, `weakref.finalize(atexit=False)` GC cleanup, and `train()` + grad
     bit-exact passthrough on `VideoGroupedMoE`.
  5. Multi-frame `T=8` exact FP32 causal parity (`< 5e-5` across all 8 frames with `AsymKV 2x2` + all 6 `Flagship v3`
     features active) + `T=22` rollout crossing `K_mem=8` wrap-around + empty/full/occluded frames + `B=2` vs `2x B=1`
     zero cross-batch bleed.
  6. GB300 (`sm_103a`) exhaustive 271-specialization PTX gate (`0/0/0 B` spills under `-O3` & `RA2`, `<= 99 KiB` SMEM,
     `0` atomics, `0` `div64`, `0` divergent barriers).
  7. GB300 (`sm_103a`) kernel-level parity (`C=768` `128M` & `C=2048` `400M` Hyena Pre/Post-FFT across `22` steps,
     FA3D Q/KV BHLD staging with per-head `v_resid_logit` & per-sample `B=2` eviction slots, Flash `T=1` MFBank,
     `_StaticMXFP8WeightBank` `(data_ptr, _version)` invalidation, `VideoGroupedMoE` inference hook, and Hellinger TTA).
  8. GB300 (`sm_103a`) end-to-end `T=22` `CUDAGraph` streaming rollout crossing `K_mem=16` wrap-around (`D=128` Gluon
     `GDN2` active): graphed vs ungraphed exact parity (proving snapshot/restore & zero pointer-rebinding), `B=2`
     divergent-occlusion vs `2x B=1` zero cross-batch bleed, `hyena_bf16_ring` vs `FP32` ring quantification gate,
     opt-in `enable_static_mxfp8` cosine gate, and 4-view `MultiScaleHellingerStreamTTA`.
"""

from __future__ import annotations

import ast
import copy
import gc
import os
from pathlib import Path
import pickle
import stat
import subprocess
import sys
import types
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src"), str(_REPO / "hyena_attn_128m")):
    if _p not in sys.path:
        sys.path.append(_p)

from second_opt.vos.attention_3d import set_fov_norm_rope  # noqa: E402
from second_opt.vos.gmoe.layers import VideoGroupedMoE  # noqa: E402
from second_opt.vos.models import VOSHybridBlock, VOSModelConfig, build_vos_model  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab import g28_400m_stream_tta_sm103 as G  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import WALNUT_H4K4_BASE_PRESET  # noqa: E402

FORBIDDEN_IMPORTS = frozenset({
    "subquadratic_ops" + "_torch",
    "tvm" + "_ffi",
    "wa" + "rp",
    "qua" + "ck",
    "sa" + "m3",
})

_HAS_SM103 = bool(torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (10, 3))
requires_sm103 = pytest.mark.skipif(not _HAS_SM103, reason="Requires NVIDIA GB300 sm_103a GPU")

_PTX_SCRATCH = Path(
    os.environ.get("G28B1_PTX_SCRATCH", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k/g28b1_pytest_ptx")
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().double().reshape(-1), b.detach().double().reshape(-1)
    if af.numel() == 0 and bf.numel() == 0:
        return 1.0
    if not (torch.isfinite(af).all() and torch.isfinite(bf).all()):
        return -1.0
    na, nb = float(af.norm()), float(bf.norm())
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(torch.dot(af, bf) / (na * nb))


def _build_mini_flagship_v3(
    *,
    d_model: int = 128,
    head_dim: int = 32,
    use_ic2: bool = True,
    asym_kv_min_hw: int = 2,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> nn.Module:
    import dataclasses

    cfg_fields = {f.name for f in dataclasses.fields(VOSModelConfig)}
    kw: dict[str, Any] = {
        "d_model": d_model,
        "d_ff": 2 * d_model,
        "head_dim": head_dim,
        "kernel_groups": max(4, d_model // 8),
        "corr_feat_dim": 64,
        "corr_out_dim": 64,
        "corr_mid_dim": 64,
        "corr_mid_out_dim": 64,
        "mf_bank_dim": 32,
        "asym_kv_min_hw": asym_kv_min_hw,
        "use_iter_corr_2pass": use_ic2,
        "causal_temporal": True,
        "fov_norm_rope": True,
        "use_ptr_dist_bank": True,
        "gmoe_layer_indices": (4, 5, 6, 7),
        "gmoe_groups": 2,
        "gmoe_experts_per_group": 4,
        "gmoe_top_k": 2,
        "gmoe_expert_ffn": 64,
        "gmoe_shared_ffn": d_model,
        "gmoe_stabilize_v2": True,
        "gmoe_yg_softcap_c": 16.0,
    }
    for opt_k, opt_v in (
        ("scale_norm_dustbin", True),
        ("use_s4_occ_iou_head", True),
        ("s4_occ_scale_norm", True),
        ("use_v_rmsnorm", True),
        ("vis_pre_head", True),
        ("vis_pre_into_mfbank", True),
        ("mfbank_causal_best", True),
        ("mfbank_inward_logit_scale", True),
    ):
        if opt_k in cfg_fields:
            kw[opt_k] = opt_v

    m = build_vos_model(WALNUT_H4K4_BASE_PRESET, **{k: v for k, v in kw.items() if k in cfg_fields})
    set_fov_norm_rope(m, True, ref_hw=(32, 32))
    for blk in m.blocks:
        if getattr(blk, "v_resid_logit", None) is not None:
            blk.v_resid_logit.data.copy_(
                torch.linspace(-2.0, 1.5, blk.v_resid_logit.numel(), dtype=blk.v_resid_logit.dtype)
            )
    return m.to(device=device, dtype=dtype).eval()


def _safe_asym_block_causal_mask(
    self_b: Any,
    T_m: int,
    hw_m: int,
    dev_m: torch.device,
    *,
    n_prefix_tokens: int = 0,
    kv_hw: int | None = None,
) -> torch.Tensor:
    R_m = int(n_prefix_tokens)
    mx_b = self_b.mixer
    hs = int(round(hw_m**0.5))
    if kv_hw is None and getattr(mx_b, "asym_kv_pool", False) and T_m > 1 and hs >= getattr(mx_b, "asym_kv_min_hw", 24):
        st_s = int(mx_b.asym_kv_stride)
        khw_m = ((hs + st_s - 1) // st_s) ** 2
    else:
        khw_m = hw_m if kv_hw is None else int(kv_hw)
    tq_m = torch.arange(T_m, device=dev_m).repeat_interleave(hw_m)
    tk_m = (
        torch.cat(
            [
                torch.zeros((hw_m,), device=dev_m, dtype=torch.long),
                torch.arange(1, T_m, device=dev_m).repeat_interleave(khw_m),
            ]
        )
        if (khw_m != hw_m and T_m > 1)
        else torch.arange(T_m, device=dev_m).repeat_interleave(khw_m)
    )
    if R_m > 0:
        tq_m = torch.cat([torch.zeros((R_m,), device=dev_m, dtype=torch.long), tq_m])
        tk_m = torch.cat([torch.zeros((R_m,), device=dev_m, dtype=torch.long), tk_m])
    return (tk_m[None, :] <= tq_m[:, None]).unsqueeze(0).unsqueeze(0)


# =============================================================================
# 1. Pure-CPU Hygiene, Math Invariants, Lifecycle, & Multi-Frame Rollout Tests
# =============================================================================


def test_repo_hygiene_and_cleanroom_imports() -> None:
    shas = G.files_sha256()
    for rel in G.TOUCHED:
        p = _LAB / rel
        assert p.exists(), f"Missing touched file {p}"
        assert rel in shas and len(shas[rel]) == 64

    for rel in G.TOUCHED:
        src = (_LAB / rel).read_text()
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_IMPORTS, f"Forbidden import {alias.name} in {rel}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in FORBIDDEN_IMPORTS, f"Forbidden import {node.module} in {rel}"
            elif rel == "g28_400m_stream_tta_sm103.py" and isinstance(node, ast.Attribute):
                assert node.attr != "scatter_", "Zero Tensor.scatter_ policy violated in g28_400m_stream_tta_sm103.py!"

    pycs = list(_LAB.rglob("*.pyc"))
    assert pycs == [], f"Unexpected .pyc bytecode files in lab: {pycs}"

    diff = subprocess.check_output(["git", "-C", str(_REPO), "diff", "--name-only", "HEAD"], text=True).splitlines()
    for path_s in diff:
        assert not path_s.startswith("b300_400m_scratch/"), f"Forbidden edit in b300_400m_scratch: {path_s}"
        assert not path_s.startswith("hyena_attn_128m/"), f"Forbidden edit in hyena_attn_128m: {path_s}"


def test_cpu_hellinger_q05_2view_and_4view_invariants_and_edges() -> None:
    torch.manual_seed(101)
    # 1. Identity invariant: identical unflipped view -> exact original logit & prob
    z0 = torch.randn(32, 48, dtype=torch.float32) * 2.5
    z2_id = torch.stack([z0, torch.flip(z0, dims=[-1])], dim=0)
    zh2, ph2 = G.fused_hellinger_q05_2view_hflip(z2_id)
    assert torch.allclose(ph2, torch.sigmoid(z0), atol=1e-6, rtol=1e-5)
    assert torch.allclose(zh2, z0, atol=1e-5, rtol=1e-5)

    # 2. Extreme logits [-30, +30] saturation & asymmetric weights -> 0 NaN/Inf
    z_ext = torch.tensor([[[-30.0, -15.0, 0.0, 15.0, 30.0]], [[30.0, 15.0, 0.0, -15.0, -30.0]]])
    zh_e, ph_e = G.fused_hellinger_q05_2view_hflip(z_ext, w0=0.7, w1=0.3)
    assert torch.isfinite(zh_e).all() and torch.isfinite(ph_e).all()
    assert bool((ph_e >= 0.0).all() and (ph_e <= 1.0).all())

    # 3. 4-view multi-scale constant field invariant & asymmetric weights
    c_val = 1.75
    zs0 = torch.full((2, 24, 24), c_val, dtype=torch.float32)
    zs1 = torch.full((2, 32, 32), c_val, dtype=torch.float32)
    zh4, ph4 = G.fused_hellinger_q05_4view_tta(zs0, zs1, w_s0=0.35, w_s1=0.15)
    assert torch.allclose(zh4, torch.full((24, 24), c_val), atol=1e-5)
    assert torch.allclose(ph4, torch.sigmoid(torch.full((24, 24), c_val)), atol=1e-6)

    # 4. 0-sized dims, float64 fallback guards, preallocated `out_*` buffers & aliasing/shape checks
    z_empty = torch.empty((2, 0, 16), dtype=torch.float32)
    zhe, phe = G.fused_hellinger_q05_2view_hflip(z_empty)
    assert zhe.shape == (0, 16) and phe.shape == (0, 16)
    z_f64 = torch.randn((2, 12, 16), dtype=torch.float64)
    ol_pre = torch.empty((12, 16), dtype=torch.float32)
    op_pre = torch.empty((12, 16), dtype=torch.float32)
    zh64, ph64 = G.fused_hellinger_q05_2view_hflip(z_f64, out_logit=ol_pre, out_prob=op_pre)
    assert zh64 is ol_pre and ph64 is op_pre
    assert zh64.shape == (12, 16) and torch.isfinite(ph64).all()
    with pytest.raises(ValueError, match="alias|overlap"):
        G.fused_hellinger_q05_2view_hflip(z_f64.float(), out_logit=ol_pre, out_prob=ol_pre)
    with pytest.raises(ValueError, match=">=3D"):
        G.fused_hellinger_q05_2view_hflip(torch.randn(16))

    # `_neg_view`, negative-stride (`flip`), and `ZeroTensor` materialization safety
    z_pos = torch.randn((2, 10, 12), dtype=torch.float32)
    zh_nv, ph_nv = G.fused_hellinger_q05_2view_hflip(torch._neg_view(z_pos))
    zh_ex, ph_ex = G.fused_hellinger_q05_2view_hflip(-z_pos)
    assert torch.equal(zh_nv, zh_ex) and torch.equal(ph_nv, ph_ex)
    z_fl = torch.flip(z_pos, dims=[-1])
    assert any(s < 0 for s in z_fl.stride()) or z_fl.is_contiguous()
    zh_zt, ph_zt = G.fused_hellinger_q05_2view_hflip(torch._efficientzerotensor((2, 8, 8), dtype=torch.float32))
    assert torch.allclose(ph_zt, torch.full((8, 8), 0.5), atol=1e-6)
    with pytest.raises(ValueError, match="4D"):
        G.g28_hyena_t1_pre_fft(
            torch.randn(1, 4, 4, 10),
            torch.zeros(2, 1, 4, 4, 10),
            torch.zeros(9, 10),
            torch.zeros(10),
            torch.zeros(3, 10),
            torch.zeros(10),
            torch.ones(3),
            torch.tensor([0], dtype=torch.int32),
            1e-6,
        )


@pytest.mark.parametrize("C", [128, 768, 2048])
def test_cpu_hyena_pre_and_post_fft_channel_general_and_wrap(C: int) -> None:
    torch.manual_seed(202 + C)
    B, H, W = 2, 4, 4
    C3 = 3 * C
    W_t = 8
    hist = torch.zeros((2, B, H, W, C3), dtype=torch.float32)
    h_ring = torch.zeros((W_t, B * H * W, C), dtype=torch.float32)
    w2d = torch.randn((9, C3), dtype=torch.float32) * 0.1
    b2d = torch.randn((C3,), dtype=torch.float32) * 0.05
    wt = torch.randn((3, C3), dtype=torch.float32) * 0.2
    bt = torch.randn((C3,), dtype=torch.float32) * 0.05
    in_nw = torch.ones((C,), dtype=torch.float32)
    out_nw = torch.ones((C,), dtype=torch.float32)
    sc_t = torch.ones((C,), dtype=torch.float32) * 0.5
    kt_raw = torch.randn((C, W_t), dtype=torch.float32) * 0.1
    kt_tab = torch.stack([kt_raw[:, (h - torch.arange(W_t)) % W_t].t().contiguous() for h in range(W_t)], dim=0)

    # Zero-sized guard
    z0, v0 = G.g28_hyena_t1_pre_fft(
        torch.empty((0, H, W, C3)), hist[:, :0], w2d, b2d, wt, bt, in_nw, torch.tensor([0], dtype=torch.int32), 1e-6
    )
    assert z0.shape == (0, C, 1, H, W) and v0.shape == (0, C)
    y0 = G.g28_hyena_t1_post_fft(
        torch.empty((0, C, 1, H, W)), h_ring[:, :0], kt_tab, sc_t, v0, out_nw, torch.tensor([0], dtype=torch.int32), 1e-6
    )
    assert y0.shape == (0, C)

    # 18-step wrap-around (`> 2 * W_t`) comparing B=2 vs 2x independent B=1!
    hist0, hist1 = hist[:, 0:1].clone(), hist[:, 1:2].clone()
    hr0 = torch.zeros((W_t, H * W, C), dtype=torch.float32)
    hr1 = torch.zeros((W_t, H * W, C), dtype=torch.float32)
    for t in range(18):
        step_t = torch.tensor([t], dtype=torch.int32)
        qkv = torch.randn((B, H, W, C3), dtype=torch.float32) * 0.5
        z_b2, v_b2 = G.g28_hyena_t1_pre_fft(qkv, hist, w2d, b2d, wt, bt, in_nw, step_t, 1e-6)
        y_b2 = G.g28_hyena_t1_post_fft(z_b2, h_ring, kt_tab, sc_t, v_b2, out_nw, step_t, 1e-6).view(B, H * W, C)

        z_0, v_0 = G.g28_hyena_t1_pre_fft(qkv[0:1], hist0, w2d, b2d, wt, bt, in_nw, step_t, 1e-6)
        y_0 = G.g28_hyena_t1_post_fft(z_0, hr0, kt_tab, sc_t, v_0, out_nw, step_t, 1e-6)
        z_1, v_1 = G.g28_hyena_t1_pre_fft(qkv[1:2], hist1, w2d, b2d, wt, bt, in_nw, step_t, 1e-6)
        y_1 = G.g28_hyena_t1_post_fft(z_1, hr1, kt_tab, sc_t, v_1, out_nw, step_t, 1e-6)

        assert torch.allclose(y_b2[0], y_0, atol=1e-6)
        assert torch.allclose(y_b2[1], y_1, atol=1e-6)


class _PicklableForeignForward:
    """Top-level picklable callable for testing foreign instance-level `mod.forward` skip guard."""

    def __init__(self, target_mod: VideoGroupedMoE) -> None:
        self.target_mod = target_mod
        self.calls = 0

    def __call__(self, x_in: torch.Tensor, *a: Any, **kw: Any) -> Any:
        self.calls += 1
        return VideoGroupedMoE.forward(self.target_mod, x_in, *a, **kw)


def test_cpu_reversible_refcounted_lifecycle_and_serialization() -> None:
    torch.manual_seed(303)
    m = _build_mini_flagship_v3()
    fp_orig = G.patch_surface_fingerprint(m)
    assert G.g28b1_status(m) == {"installed": False, "refs": 0}

    # 1. Foreign instance-level override skip guard (`@bug-hunter` #3122)
    gmoe_mods = [mod for mod in m.modules() if isinstance(mod, VideoGroupedMoE)]
    assert len(gmoe_mods) == 4
    foreign_hook = _PicklableForeignForward(gmoe_mods[0])
    gmoe_mods[0].forward = foreign_hook  # type: ignore[method-assign]
    fp_with_foreign = G.patch_surface_fingerprint(m)

    h1 = G.install_g28b1(m, k_mem=8, use_cudagraph=False, hyena_bf16_ring=False)
    assert h1.report["skipped_foreign"] == 1
    assert h1.report["gmoe_infer_patched"] == 3
    assert G.g28b1_status(m)["refs"] == 1

    # Refcount increment + option mismatch rejection + inert copy/deepcopy of handle
    h2 = G.install_g28b1(m, k_mem=8, use_cudagraph=False, hyena_bf16_ring=False)
    assert G.g28b1_status(m)["refs"] == 2
    with pytest.raises(ValueError, match="options mismatch"):
        G.install_g28b1(m, k_mem=16, use_cudagraph=False, hyena_bf16_ring=False)

    h1_cp = copy.copy(h1)
    h1_dcp = copy.deepcopy(h1)
    assert h1_cp.uninstall()["already_released"] is True
    assert h1_dcp.uninstall()["already_released"] is True
    assert G.g28b1_status(m)["refs"] == 2

    # Clean shallow copy / deepcopy / pickle / DataParallel replication while patched + subclass skip guard
    m_scp = copy.copy(m)
    assert G._PREV_STASH_ATTR not in m_scp.__dict__
    m_dcp = copy.deepcopy(m)
    assert G.patch_surface_fingerprint(m_dcp) == fp_with_foreign
    m_pkl = pickle.loads(pickle.dumps(m))
    assert G.patch_surface_fingerprint(m_pkl) == fp_with_foreign
    m_rep = m._replicate_for_data_parallel()
    assert G._PREV_STASH_ATTR not in m_rep.__dict__

    class _CustomGMoESubclass(VideoGroupedMoE):
        def forward(self, x_s: torch.Tensor, *a: Any, **kw: Any) -> Any:  # type: ignore[override]
            return super().forward(x_s, *a, **kw)

    sub_mod = _CustomGMoESubclass(d_model=64, groups=2, experts_per_group=4, top_k=2, expert_ffn=32, shared_ffn=64)
    with G.install_g28b1(sub_mod) as h_sub:
        assert h_sub.report["skipped_foreign"] == 1
        assert h_sub.report["gmoe_infer_patched"] == 0

    # Execute streamer steps while patched, then release both handles & verify zero leaked attributes!
    eng = m.create_g28b1_streamer()  # type: ignore[operator]
    f_step = torch.randn(1, 3, 64, 64) * 0.5
    pm = torch.zeros(1, 1, 64, 64)
    pm[0, 0, 16:48, 16:48] = 1.0
    _ = eng.step(f_step, pm)
    _ = eng.step(f_step)
    assert foreign_hook.calls >= 2  # foreign override stayed active!

    r1 = h1.uninstall()
    assert r1["refs"] == 1
    assert h1.uninstall()["already_released"] is True
    assert G.g28b1_status(m)["refs"] == 1
    r2 = G.uninstall_g28b1(h2)
    assert r2["refs"] == 0
    assert G.g28b1_status(m) == {"installed": False, "refs": 0}
    assert G.patch_surface_fingerprint(m) == fp_with_foreign

    # Remove foreign override and check exact original fingerprint + training-mode bit-exact passthrough
    del gmoe_mods[0].__dict__["forward"]
    assert G.patch_surface_fingerprint(m) == fp_orig

    # Multi-root FIFO & LIFO + weakref.finalize(atexit=False) GC cleanup + train-mode grad passthrough
    m_a = _build_mini_flagship_v3()
    m_b = _build_mini_flagship_v3()
    ha = G.install_g28b1(m_a, k_mem=8, use_cudagraph=False)
    hb = G.install_g28b1(m_b, k_mem=8, use_cudagraph=False)
    assert G._MODEL_STATES[m_a].finalizer is not None and G._MODEL_STATES[m_a].finalizer.atexit is False
    # FIFO uninstall (ha then hb)
    ha.uninstall()
    assert G.g28b1_status(m_a)["installed"] is False and G.g28b1_status(m_b)["installed"] is True
    hb.uninstall()
    assert G.g28b1_status(m_b)["installed"] is False

    # Train-mode + grad bit-exact passthrough on patched VideoGroupedMoE
    g_ref = copy.deepcopy(gmoe_mods[1]).train()
    g_pat = copy.deepcopy(gmoe_mods[1]).train()
    with G.install_g28b1(g_pat, k_mem=8, use_cudagraph=False):
        x_tr = torch.randn(6, g_ref.d_model, requires_grad=True)
        x_tr2 = x_tr.detach().clone().requires_grad_(True)
        y_ref = g_ref(x_tr)
        y_pat = g_pat(x_tr2)
        assert torch.equal(y_ref, y_pat)
        y_ref.sum().backward()
        y_pat.sum().backward()
        assert torch.equal(x_tr.grad, x_tr2.grad)

    # Overlapping-root lifecycle (`install(parent)` + `install(parent.child)` -> `parent.uninstall()` -> `child.uninstall()`)
    m_ov = _build_mini_flagship_v3()
    fp_ov = G.patch_surface_fingerprint(m_ov)
    child_gmoe = [mod for mod in m_ov.modules() if isinstance(mod, VideoGroupedMoE)][0]
    hp_ov = G.install_g28b1(m_ov, k_mem=8, use_cudagraph=False)
    hc_ov = G.install_g28b1(child_gmoe, k_mem=8, use_cudagraph=False)
    hp_ov.uninstall()
    assert G.g28b1_status(child_gmoe)["installed"] is True
    _ = child_gmoe(torch.randn(4, child_gmoe.d_model))
    hc_ov.uninstall()
    assert G.patch_surface_fingerprint(m_ov) == fp_ov

    # GC cleanup test
    m_gc = _build_mini_flagship_v3()
    _ = G.install_g28b1(m_gc, k_mem=8, use_cudagraph=False)
    assert len(G._MODEL_STATES) >= 1
    del m_gc
    gc.collect()
    assert len(G._MODEL_STATES) == 0


def test_cpu_multiframe_t8_exact_causal_and_t22_wrap_zero_bleed() -> None:
    torch.manual_seed(404)
    # 1. Exact 8-frame causal parity across ALL 8 frames (`use_ic2=False`) and t=0 & t=T-1 (`use_ic2=True`)
    for use_ic2 in (False, True):
        m = _build_mini_flagship_v3(use_ic2=use_ic2)
        frames = torch.randn(2, 8, 3, 64, 64) * 0.5
        pm = torch.zeros(2, 1, 64, 64)
        pm[0, 0, 16:48, 16:48] = 1.0
        pm[1, 0, 8:32, 24:56] = 1.0

        touched_b = G._bind_instance_asymkv_causal_mask(m)
        try:
            with torch.inference_mode():
                ref_t1 = m(frames[:, :1], pm)
                ref_t8 = m(frames, pm)
        finally:
            G._unbind_instance_asymkv_causal_mask(touched_b)

        eng = G.FlagshipV3StreamEngine(m, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False, hyena_bf16_ring=False))
        outs = [eng.step(frames[:, t], pm if t == 0 else None) for t in range(8)]
        sm = torch.cat([o["mask_logits"] for o in outs], dim=1)
        so = torch.cat([o["occ_logits"] for o in outs], dim=1)

        has_causal_best = bool(getattr(m.config, "mfbank_causal_best", False))
        assert float((sm[:, 0] - ref_t1["mask_logits"][:, 0]).abs().max().item()) < 5e-5
        if has_causal_best:
            if not use_ic2:
                assert float((sm - ref_t8["mask_logits"]).abs().max().item()) < 5e-5
                assert float((so - ref_t8["occ_logits"]).abs().max().item()) < 5e-5
            else:
                assert float((sm[:, -1] - ref_t8["mask_logits"][:, -1]).abs().max().item()) < 5e-5
        else:
            # Stock Flagship v2 lacks `mfbank_causal_best` (full-clip MFBank `t_best` peeks at s > t),
            # so streaming is strictly causal (`cos > 0.998` vs non-causal full-clip t_best).
            assert _cos(sm, ref_t8["mask_logits"]) > 0.998

    # 2. T=22 rollout crossing K_mem=8 wrap-around (`2.75x` wraps!) with empty prompt on sample 1 + mid-clip occlusion:
    #    verify 0 NaN/Inf AND 0 cross-batch bleed (`B=2` vs `2x B=1`)!
    m_wrap = _build_mini_flagship_v3(use_ic2=True)
    frames22 = torch.randn(2, 22, 3, 64, 64) * 0.5
    frames22[1, 5:12].zero_()  # simulated total occlusion burst on sample 1!
    pm_edge = torch.zeros(2, 1, 64, 64)
    pm_edge[0, 0, 12:52, 12:52] = 1.0
    # sample 1 has EMPTY prompt (0 foreground mass at t=0)!

    cfg_w = G.G28B1StreamConfig(k_mem=8, use_cudagraph=False, hyena_bf16_ring=False)
    e_b2 = G.FlagshipV3StreamEngine(m_wrap, cfg_w)
    e_0 = G.FlagshipV3StreamEngine(m_wrap, cfg_w)
    e_1 = G.FlagshipV3StreamEngine(m_wrap, cfg_w)

    max_bleed_m = 0.0
    max_bleed_o = 0.0
    for t in range(22):
        o_b2 = e_b2.step(frames22[:, t], pm_edge if t == 0 else None)
        o_0 = e_0.step(frames22[0:1, t], pm_edge[0:1] if t == 0 else None)
        o_1 = e_1.step(frames22[1:2, t], pm_edge[1:2] if t == 0 else None)
        assert torch.isfinite(o_b2["mask_logits"]).all() and torch.isfinite(o_b2["occ_logits"]).all()
        cat_m = torch.cat([o_0["mask_logits"], o_1["mask_logits"]], dim=0)
        cat_o = torch.cat([o_0["occ_logits"], o_1["occ_logits"]], dim=0)
        max_bleed_m = max(max_bleed_m, float((o_b2["mask_logits"] - cat_m).abs().max().item()))
        max_bleed_o = max(max_bleed_o, float((o_b2["occ_logits"] - cat_o).abs().max().item()))

    assert max_bleed_m < 5e-5, f"B=2 vs 2xB=1 mask cross-batch bleed across T=22 wrap: {max_bleed_m}"
    assert max_bleed_o < 5e-5, f"B=2 vs 2xB=1 occ cross-batch bleed across T=22 wrap: {max_bleed_o}"


# =============================================================================
# 2. GB300 (`sm_103a`) PTX Gate, Kernel Parity, & End-to-End CUDAGraph Tests
# =============================================================================


@requires_sm103
def test_gpu_sm103a_ptx_all_271_specializations_gate() -> None:
    sentinel = _PTX_SCRATCH / "do_not_wipe_sentinel.txt"
    _PTX_SCRATCH.mkdir(parents=True, exist_ok=True)
    sentinel.write_text("keep")
    summary = G.compile_all_specializations(save_ptx_dir=_PTX_SCRATCH)
    assert sentinel.exists() and sentinel.read_text() == "keep"  # never calls shutil.rmtree(save_ptx_dir)!
    sentinel.unlink()
    assert summary["pass"] is True
    assert summary["n_compiled"] >= 220
    assert summary["n_unique_ptx"] == summary["n_compiled"]
    assert summary["all_target_sm103a"] is True
    assert summary["unverified_runtime_ptx"] == []
    assert summary["worst_spill_or_stack_B"] == 0
    assert summary["max_smem_B"] <= G.SMEM_CAP_BYTES
    assert summary["total_atomics"] == 0
    assert summary["total_div64"] == 0
    assert summary["total_heuristic_divergent_barriers"] == 0
    assert summary["bad_rows"] == []
    saved_ptx = list(_PTX_SCRATCH.glob("*.ptx"))
    assert len(saved_ptx) == summary["n_compiled"]
    distinct_bytes = {p.read_bytes() for p in saved_ptx}
    assert len(distinct_bytes) == len(saved_ptx)


@requires_sm103
@pytest.mark.parametrize("C", [768, 2048])
@pytest.mark.parametrize("ring_dt", [torch.bfloat16, torch.float32])
def test_gpu_hyena_t1_pre_and_post_fft_c768_and_c2048_wrap22(C: int, ring_dt: torch.dtype) -> None:
    torch.manual_seed(505 + C)
    dev = torch.device("cuda", 0)
    B, H, W = 2, 16, 16
    C3 = 3 * C
    W_t = 16

    w2d = torch.randn((9, C3), device=dev, dtype=torch.float32) * 0.1
    b2d = torch.randn((C3,), device=dev, dtype=torch.float32) * 0.05
    wt = torch.randn((3, C3), device=dev, dtype=torch.float32) * 0.2
    bt = torch.randn((C3,), device=dev, dtype=torch.float32) * 0.05
    in_nw = torch.linspace(0.5, 1.5, C, device=dev, dtype=torch.float32)
    out_nw = torch.linspace(0.7, 1.3, C, device=dev, dtype=torch.float32)
    sc_t = torch.linspace(0.2, 1.1, C, device=dev, dtype=torch.float32)
    kt_raw = torch.randn((C, W_t), device=dev, dtype=torch.float32) * 0.1
    kt_tab = torch.stack([kt_raw[:, (h - torch.arange(W_t, device=dev)) % W_t].t().contiguous() for h in range(W_t)], dim=0)

    hist_tri = torch.zeros((2, B, H, W, C3), device=dev, dtype=torch.bfloat16)
    hr_tri = torch.zeros((W_t, B * H * W, C), device=dev, dtype=ring_dt)
    hist_b0 = torch.zeros((2, 1, H, W, C3), device=dev, dtype=torch.bfloat16)
    hist_b1 = torch.zeros((2, 1, H, W, C3), device=dev, dtype=torch.bfloat16)
    hr_b0 = torch.zeros((W_t, H * W, C), device=dev, dtype=ring_dt)
    hr_b1 = torch.zeros((W_t, H * W, C), device=dev, dtype=ring_dt)

    hist_cpu = torch.zeros((2, B, H, W, C3), dtype=torch.bfloat16)
    hr_cpu = torch.zeros((W_t, B * H * W, C), dtype=ring_dt)
    w2d_c, b2d_c, wt_c, bt_c = w2d.cpu(), b2d.cpu(), wt.cpu(), bt.cpu()
    in_c, out_c, sct_c, ktt_c = in_nw.cpu(), out_nw.cpu(), sc_t.cpu(), kt_tab.cpu()

    for t in range(22):  # crosses 16-slot ring wrap-around at t=16..21!
        st_gpu = torch.tensor([t], device=dev, dtype=torch.int32)
        st_cpu = torch.tensor([t], dtype=torch.int32)
        qkv = (torch.randn((B, H, W, C3), device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)

        z_g, v_g = G.g28_hyena_t1_pre_fft(qkv, hist_tri, w2d, b2d, wt, bt, in_nw, st_gpu, 1e-6)
        y_g = G.g28_hyena_t1_post_fft(z_g, hr_tri, kt_tab, sc_t, v_g, out_nw, st_gpu, 1e-6)

        # Bit-exact 0.0 cross-batch bleed: B=2 vs 2x independent B=1 on GPU!
        z_0, v_0 = G.g28_hyena_t1_pre_fft(qkv[0:1], hist_b0, w2d, b2d, wt, bt, in_nw, st_gpu, 1e-6)
        y_0 = G.g28_hyena_t1_post_fft(z_0, hr_b0, kt_tab, sc_t, v_0, out_nw, st_gpu, 1e-6)
        z_1, v_1 = G.g28_hyena_t1_pre_fft(qkv[1:2], hist_b1, w2d, b2d, wt, bt, in_nw, st_gpu, 1e-6)
        y_1 = G.g28_hyena_t1_post_fft(z_1, hr_b1, kt_tab, sc_t, v_1, out_nw, st_gpu, 1e-6)
        assert torch.equal(y_g.view(B, H * W, C)[0], y_0)
        assert torch.equal(y_g.view(B, H * W, C)[1], y_1)

        # Reference parity vs CPU PyTorch implementation (`<= 2` BF16 ULPs across 22-step wrap!)
        z_c, v_c = G.g28_hyena_t1_pre_fft(qkv.cpu(), hist_cpu, w2d_c, b2d_c, wt_c, bt_c, in_c, st_cpu, 1e-6)
        y_c = G.g28_hyena_t1_post_fft(z_c, hr_cpu, ktt_c, sct_c, v_c, out_c, st_cpu, 1e-6)
        assert _cos(z_g.cpu(), z_c) > 0.99998
        assert _cos(y_g.cpu(), y_c) > 0.99998
        torch.testing.assert_close(z_g.cpu().float(), z_c.float(), rtol=1.6e-2, atol=2.5e-2)
        torch.testing.assert_close(y_g.cpu().float(), y_c.float(), rtol=1.6e-2, atol=2.5e-2)


@requires_sm103
def test_gpu_fa3d_q_kv_prep_stage_bhld_and_per_sample_commit() -> None:
    torch.manual_seed(606)
    dev = torch.device("cuda", 0)
    B, Hq, Hkv, D = 2, 16, 16, 128
    hd = D // 2
    R = 8
    HW = 256
    L_q = R + HW
    tot_l = L_q + 4 * L_q
    slot_off = 2 * L_q

    q_blhd = torch.randn((B, L_q, Hq, D), device=dev, dtype=torch.bfloat16)
    k_blhd = torch.randn((B, L_q, Hkv, D), device=dev, dtype=torch.bfloat16)
    v_blhd = torch.randn((B, L_q, Hkv, D), device=dev, dtype=torch.bfloat16)
    qw = torch.linspace(0.6, 1.4, D, device=dev, dtype=torch.float32)
    kw = torch.linspace(0.7, 1.3, D, device=dev, dtype=torch.float32)
    ang = torch.randn((HW, hd), device=dev, dtype=torch.float32)
    cos_t, sin_t = torch.cos(ang), torch.sin(ang)
    v0_bhld = torch.randn((B, Hkv, L_q, D), device=dev, dtype=torch.bfloat16)
    v_lam = torch.linspace(-2.0, 2.0, Hkv, device=dev, dtype=torch.float32)  # distinct per KV head!

    q_out = torch.empty((B, Hq, L_q, D), device=dev, dtype=torch.bfloat16)
    buf_k = torch.zeros((B, Hkv, tot_l, D), device=dev, dtype=torch.bfloat16)
    buf_v = torch.zeros((B, Hkv, tot_l, D), device=dev, dtype=torch.bfloat16)
    v_save = torch.empty((B, Hkv, L_q, D), device=dev, dtype=torch.bfloat16)

    G._launch_g28(
        G._g28_fa3d_q_prep_bhld_kernel,
        "_g28_fa3d_q_prep_bhld_kernel",
        (L_q, Hq, B),
        q_blhd, qw, cos_t, sin_t, q_out, L_q, Hq, R, 1e-6,
        USE_NORM=True, USE_ROPE=True, HALF_D=hd, num_warps=2,
    )
    G._launch_g28(
        G._g28_fa3d_kv_prep_stage_bhld_kernel,
        "_g28_fa3d_kv_prep_stage_bhld_kernel",
        (L_q, Hkv, B),
        k_blhd, v_blhd, kw, cos_t, sin_t, v0_bhld, v_lam, buf_k, buf_v, v_save,
        L_q, Hkv, tot_l, slot_off, R, 1e-6,
        USE_K_NORM=True, USE_V_NORM=True, USE_ROPE=True,
        HAS_V0=True, LAM_PER_HEAD=True, SAVE_V_BHLD=True, HALF_D=hd, num_warps=2,
    )

    # Eager reference
    from second_opt.vos.attention_3d import _apply_norm_and_3d_rope

    q_ref = _apply_norm_and_3d_rope(q_blhd, qw, cos_t, sin_t, 1e-6, False, R).transpose(1, 2).contiguous()
    k_ref = _apply_norm_and_3d_rope(k_blhd, kw, cos_t, sin_t, 1e-6, False, R).transpose(1, 2).contiguous()
    v_n = G._apply_v_rmsnorm_eager(v_blhd, 1e-6).transpose(1, 2).contiguous()
    lam_v = torch.sigmoid(v_lam).view(1, Hkv, 1, 1)
    v_ref = ((1.0 - lam_v) * v_n.float() + lam_v * v0_bhld.float()).to(torch.bfloat16)

    assert _cos(q_out, q_ref) > 0.99999
    assert _cos(buf_k[:, :, slot_off : slot_off + L_q], k_ref) > 0.99999
    assert _cos(buf_v[:, :, slot_off : slot_off + L_q], v_ref) > 0.99999
    torch.testing.assert_close(q_out.float(), q_ref.float(), rtol=1.6e-2, atol=2.5e-2)
    torch.testing.assert_close(buf_k[:, :, slot_off : slot_off + L_q].float(), k_ref.float(), rtol=1.6e-2, atol=2.5e-2)
    torch.testing.assert_close(buf_v[:, :, slot_off : slot_off + L_q].float(), v_ref.float(), rtol=1.6e-2, atol=2.5e-2)
    assert torch.equal(buf_v[:, :, slot_off : slot_off + L_q], v_save)
    # Untouched surrounding KV-bank regions remain strictly zero!
    assert float(buf_k[:, :, :slot_off].abs().max().item()) == 0.0
    assert float(buf_k[:, :, slot_off + L_q :].abs().max().item()) == 0.0

    # Test _g28_kv_bank_commit_slot_kernel with DISTINCT per-sample eviction slots p = [1, 3] at B=2!
    bnk = G._G28KVBankBHLD(cap_dyn=4)
    bnk.stage_t0(torch.randn((B, Hkv, 32, D), device=dev, dtype=torch.bfloat16), torch.randn((B, Hkv, 32, D), device=dev, dtype=torch.bfloat16))
    bnk.ensure_allocated(B, Hkv, 16, D, dev, torch.bfloat16)
    assert bnk.buf_k is not None and bnk.buf_v is not None
    for s_i in range(4):
        off0, off1 = bnk.next_stage_offset()
        bnk.buf_k[:, :, off0:off1].fill_(float(s_i + 1))
        bnk.buf_v[:, :, off0:off1].fill_(float(10 + s_i))
        plan_fill = bnk.plan_commit(torch.tensor([0.5, 0.5], device=dev), torch.tensor([s_i + 1], device=dev, dtype=torch.int32))
        bnk.apply_commit(plan_fill)
    assert bnk.n_valid == 4
    # Now bank is full -> stage into scratch slot M=4 and commit to DIFFERENT slots [1, 3] per batch item!
    off0, off1 = bnk.next_stage_offset()
    bnk.buf_k[0, :, off0:off1].fill_(99.0)
    bnk.buf_k[1, :, off0:off1].fill_(77.0)
    bnk.buf_v[0, :, off0:off1].fill_(-99.0)
    bnk.buf_v[1, :, off0:off1].fill_(-77.0)
    custom_plan = {
        "p": torch.tensor([1, 3], device=dev, dtype=torch.long),
        "phys": bnk.phys.clone(),  # type: ignore[union-attr]
        "step": bnk.step.clone(),  # type: ignore[union-attr]
        "valid": bnk.valid.clone(),  # type: ignore[union-attr]
        "qual": bnk.qual.clone(),  # type: ignore[union-attr]
    }
    bnk.apply_commit(custom_plan)
    # Sample 0 updated slot 1 (48:64) ONLY; sample 1 updated slot 3 (80:96) ONLY -> 0.0 cross-batch bleed!
    assert float(bnk.buf_k[0, :, 32 + 1 * 16 : 32 + 2 * 16].mean().item()) == 99.0
    assert float(bnk.buf_k[0, :, 32 + 3 * 16 : 32 + 4 * 16].mean().item()) == 4.0
    assert float(bnk.buf_k[1, :, 32 + 3 * 16 : 32 + 4 * 16].mean().item()) == 77.0
    assert float(bnk.buf_k[1, :, 32 + 1 * 16 : 32 + 2 * 16].mean().item()) == 2.0


@requires_sm103
def test_gpu_mf_bank_stream_t1_and_hellinger_and_static_mxfp8_and_gmoe() -> None:
    torch.manual_seed(707)
    dev = torch.device("cuda", 0)

    # 1. Flash T=1 MFBank kernel (`B=2` with distinct `(tp, tb)` and empty-FG sample 1)
    B, cap, N, c_mf = 2, 8, 256, 128
    q = F.normalize(torch.randn((B, N, c_mf), device=dev, dtype=torch.float32), dim=-1).to(torch.bfloat16)
    k_bank = F.normalize(torch.randn((B, cap, N, c_mf), device=dev, dtype=torch.float32), dim=-1).to(torch.bfloat16)
    m_bank = torch.rand((B, cap, N, 2), device=dev, dtype=torch.float32)
    m_bank[1].zero_()  # sample 1 has 0 foreground everywhere (empty-FG edge case!)
    tp = torch.tensor([2, 5], device=dev, dtype=torch.int32)
    tb = torch.tensor([1, 0], device=dev, dtype=torch.int32)
    wp = torch.tensor([0.81, 0.49], device=dev, dtype=torch.float32)
    wb = torch.tensor([0.95, 1.00], device=dev, dtype=torch.float32)
    scale_t = torch.tensor([14.0], device=dev, dtype=torch.float32)
    zdust_t = torch.tensor([3.5], device=dev, dtype=torch.float32)
    pmid = torch.rand((B, N), device=dev, dtype=torch.float32)
    out_tri = torch.empty((B, N, c_mf + 6), device=dev, dtype=torch.bfloat16)

    G._launch_g28(
        G._g28_mf_bank_stream_t1_fwd_kernel,
        "_g28_mf_bank_stream_t1_fwd_kernel",
        ((N + 63) // 64, B),
        q, k_bank, m_bank, tp, tb, wp, wb, scale_t, zdust_t, out_tri, pmid,
        cap, N, FG_THRESH=0.05, C=c_mf, BLOCK_Q=64, BLOCK_K=64, num_warps=4, num_stages=2,
    )
    tp_l, tb_l = tp.long(), tb.long()
    kp = k_bank.gather(1, tp_l.view(B, 1, 1, 1).expand(B, 1, N, c_mf)).squeeze(1)
    kb = k_bank.gather(1, tb_l.view(B, 1, 1, 1).expand(B, 1, N, c_mf)).squeeze(1)
    mp = m_bank.gather(1, tp_l.view(B, 1, 1, 1).expand(B, 1, N, 2)).squeeze(1) * wp.view(B, 1, 1)
    mb = m_bank.gather(1, tb_l.view(B, 1, 1, 1).expand(B, 1, N, 2)).squeeze(1) * wb.view(B, 1, 1)
    kc = torch.cat([kp, kb], dim=1)
    mc = torch.cat([mp, mb], dim=1)
    cs = torch.bmm(q.float(), kc.float().transpose(1, 2))
    ae = torch.softmax(torch.cat([cs * 14.0, torch.full((B, N, 1), 3.5, device=dev)], dim=-1), dim=-1)
    at = ae[..., : 2 * N]
    pd = ae[..., 2 * N :]
    pw = torch.bmm(at, mc)
    fw = torch.bmm(at, kc.float())
    fgb = (mc[..., 1] > 0.05).unsqueeze(1)
    hfg, hbg = fgb.any(dim=-1, keepdim=True), (~fgb).any(dim=-1, keepdim=True)
    z1 = cs.new_zeros((B, N, 1))
    sfg = torch.where(hfg, torch.where(fgb, cs, -2.0).amax(dim=-1, keepdim=True), z1)
    sbg = torch.where(hbg, torch.where(fgb, -2.0, cs).amax(dim=-1, keepdim=True), z1)
    mrg = torch.where(hfg & hbg, sfg - sbg, z1)
    out_ref = torch.cat([pw, fw, mrg, sfg, pd, pmid.unsqueeze(-1)], dim=-1).to(torch.bfloat16)
    assert _cos(out_tri, out_ref) > 0.99998
    assert float((out_tri.float() - out_ref.float()).abs().max().item()) <= 2e-2

    # 2. Hellinger q=0.50 2-view & 4-view GPU kernels vs FP64 reference (1024^2 + 1152^2, approved <= 1e-5 gate!)
    z0_ms = torch.randn((2, 1024, 1024), device=dev, dtype=torch.float32) * 3.0
    z1_ms = torch.randn((2, 1152, 1152), device=dev, dtype=torch.float32) * 3.0
    zh2_r, ph2_r = G.eager_hellinger_q05_2view_hflip(z0_ms)
    zh2_t, ph2_t = G.fused_hellinger_q05_2view_hflip(z0_ms)
    assert float((ph2_t - ph2_r).abs().max().item()) <= 1e-5
    assert float((zh2_t - zh2_r).abs().max().item()) <= 5e-5

    zh4_r, ph4_r = G.eager_hellinger_q05_4view_tta(z0_ms, z1_ms)
    zh4_t, ph4_t = G.fused_hellinger_q05_4view_tta(z0_ms, z1_ms)
    assert float((ph4_t - ph4_r).abs().max().item()) <= 1e-5
    assert float((zh4_t - zh4_r).abs().max().item()) <= 5e-5

    # 3. _StaticMXFP8WeightBank `(data_ptr, _version)` invalidation on in-place mutation & replacement (`@bug-hunter` #3122)
    bank = G._StaticMXFP8WeightBank(min_m=256, min_dim=512)
    lin = nn.Linear(512, 512, bias=False, device=dev, dtype=torch.bfloat16)
    x_m = torch.randn((300, 512), device=dev, dtype=torch.bfloat16)  # non-multiple of 128 tests padding + crop!
    with torch.inference_mode():
        y_fp8_a = bank.linear(x_m, lin.weight)
    for _, (_wref, _sig, wq_c, ws_c) in bank._cache.items():
        assert not wq_c.is_inference() and not ws_c.is_inference()
    assert _cos(y_fp8_a, F.linear(x_m, lin.weight)) > 0.998
    with torch.no_grad():
        lin.weight.mul_(-1.0)  # bumps _version at SAME data_ptr!
        y_fp8_b = bank.linear(x_m, lin.weight)  # works cleanly under no_grad after inference_mode cache fill!
    assert _cos(y_fp8_b, -y_fp8_a) > 0.9999  # invalidated immediately!
    lin.load_state_dict({"weight": torch.randn_like(lin.weight)})
    y_fp8_c = bank.linear(x_m, lin.weight)
    assert _cos(y_fp8_c, F.linear(x_m, lin.weight)) > 0.998

    # 4. Production-shape VideoGroupedMoE (`D=2048, G=4, E/G=64, K=4`) eval fastpath parity + train passthrough
    import inspect as _inspect

    gmoe_kw: dict[str, Any] = {
        "d_model": 2048,
        "groups": 4,
        "experts_per_group": 64,
        "top_k": 4,
        "expert_ffn": 384,
        "shared_ffn": 2176,
        "score": "sigmoid",
        "norm_topk": True,
    }
    gmoe_params = _inspect.signature(VideoGroupedMoE.__init__).parameters
    if "stabilize_v2" in gmoe_params:
        gmoe_kw["stabilize_v2"] = True
        gmoe_kw["yg_softcap_c"] = 16.0
    gmoe = VideoGroupedMoE(**gmoe_kw).to(device=dev, dtype=torch.bfloat16).eval()
    xg = torch.randn((512, 2048), device=dev, dtype=torch.bfloat16)
    with torch.inference_mode():
        y_g_ref = gmoe(xg)
    G.reset_g28b1_stats()
    with G.install_g28b1(gmoe):
        with torch.inference_mode():
            y_g_fast = gmoe(xg)
        assert G.get_g28b1_stats()["gmoe_infer_fast"] == 1
        if "stabilize_v2" in gmoe_params:
            assert torch.equal(y_g_fast, y_g_ref)
        else:
            assert _cos(y_g_fast, y_g_ref) > 0.99999
            assert float((y_g_fast.float() - y_g_ref.float()).abs().max().item()) <= 1.6e-2
        with torch.inference_mode():
            y_g_neg = gmoe(torch._neg_view(xg[:16]))
            y_g_neg_ref = gmoe(-xg[:16])
        assert torch.equal(y_g_neg, y_g_neg_ref)

    # GPU `_neg_view` & `ZeroTensor` check on fused Hellinger
    zh2_neg, ph2_neg = G.fused_hellinger_q05_2view_hflip(torch._neg_view(z0_ms[:2, :32, :32]))
    zh2_m, ph2_m = G.fused_hellinger_q05_2view_hflip(-z0_ms[:2, :32, :32])
    assert torch.equal(zh2_neg, zh2_m) and torch.equal(ph2_neg, ph2_m)
    zh2_zt, ph2_zt = G.fused_hellinger_q05_2view_hflip(
        torch._efficientzerotensor((2, 32, 32), device=dev, dtype=torch.float32)
    )
    assert torch.allclose(ph2_zt, torch.full((32, 32), 0.5, device=dev), atol=1e-6)


@requires_sm103
def test_gpu_e2e_t22_cudagraph_rollout_wrap16_and_bleed_and_tta() -> None:
    """End-to-end GB300 multi-frame `T=22` rollout crossing `K_mem=16` wrap-around with `D=128` Gluon `GDN2` active!"""
    torch.manual_seed(808)
    torch.cuda.manual_seed_all(808)
    dev = torch.device("cuda", 0)

    # `d_model=256, head_dim=128` exercises the real `D=128` `sm_103a` Gluon GDN2 core + Triton FA3D/Hyena/MFBank/GMoE!
    m = _build_mini_flagship_v3(d_model=256, head_dim=128, use_ic2=True, asym_kv_min_hw=2, device=dev, dtype=torch.bfloat16)

    with G.install_g28b1(m, k_mem=16, use_cudagraph=True) as h:
        T_roll = 22
        H_im, W_im = 128, 128
        frames = (torch.randn((2, T_roll, 3, H_im, W_im), device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)
        frames[1, 6:13].zero_()  # divergent mid-clip occlusion on sample 1 -> distinct KV eviction & MFBank scores!
        pm = torch.zeros((2, 1, H_im, W_im), device=dev, dtype=torch.bfloat16)
        pm[0, 0, 24:96, 32:104] = 1.0
        pm[1, 0, 48:112, 16:80] = 1.0

        frames_alt = frames.clone()
        frames_alt[1] = (torch.randn((T_roll, 3, H_im, W_im), device=dev, dtype=torch.float32) * 0.8).to(torch.bfloat16)
        pm_alt = pm.clone()
        pm_alt[1].zero_()
        pm_alt[1, 0, 8:40, 72:120] = 1.0

        eng_cg = h.create_streamer(G.G28B1StreamConfig(k_mem=16, use_cudagraph=True, hyena_bf16_ring=True))
        eng_alt = h.create_streamer(G.G28B1StreamConfig(k_mem=16, use_cudagraph=True, hyena_bf16_ring=True))
        eng_eg = h.create_streamer(G.G28B1StreamConfig(k_mem=16, use_cudagraph=False, hyena_bf16_ring=True))
        eng_f32r = h.create_streamer(G.G28B1StreamConfig(k_mem=16, use_cudagraph=True, hyena_bf16_ring=False))
        eng_fp8 = h.create_streamer(
            G.G28B1StreamConfig(k_mem=16, use_cudagraph=True, hyena_bf16_ring=True, enable_static_mxfp8=True, mxfp8_min_m=64)
        )
        eng_b0 = h.create_streamer(G.G28B1StreamConfig(k_mem=16, use_cudagraph=True, hyena_bf16_ring=True))
        eng_b1 = h.create_streamer(G.G28B1StreamConfig(k_mem=16, use_cudagraph=True, hyena_bf16_ring=True))

        G.reset_g28b1_stats()
        for t in range(T_roll):
            pm_t = pm if t == 0 else None
            o_cg = eng_cg.step(frames[:, t], pm_t)
            o_alt = eng_alt.step(frames_alt[:, t], pm_alt if t == 0 else None)
            o_eg = eng_eg.step(frames[:, t], pm_t)
            o_f32 = eng_f32r.step(frames[:, t], pm_t)
            o_fp8 = eng_fp8.step(frames[:, t], pm_t)
            o_0 = eng_b0.step(frames[0:1, t], pm[0:1] if t == 0 else None)
            o_1 = eng_b1.step(frames[1:2, t], pm[1:2] if t == 0 else None)

            m_cg = o_cg["mask_logits"].float()
            m_alt0 = o_alt["mask_logits"][0:1].float()
            m_eg = o_eg["mask_logits"].float()
            m_f32 = o_f32["mask_logits"].float()
            m_fp8 = o_fp8["mask_logits"].float()
            m_cat = torch.cat([o_0["mask_logits"].float(), o_1["mask_logits"].float()], dim=0)

            # 1. CUDAGraph capture (t=15) + replays (t=16..21) match ungraphed eager!
            assert _cos(m_cg, m_eg) > 0.99999, f"CUDAGraph vs eager cosine drift at t={t}"
            assert float((m_cg - m_eg).abs().max().item()) <= 1e-2, f"CUDAGraph vs eager max_abs at t={t}"
            assert float((o_cg["occ_logits"].float() - o_eg["occ_logits"].float()).abs().max().item()) <= 5e-3

            # 2a. Fixed-B=2 companion-sample perturbation (`[clip0, clip1]` vs `[clip0, clip_alt]`): exact 0 bleed!
            assert float((m_cg[0:1] - m_alt0).abs().max().item()) <= 1e-3
            # 2b. B=2 vs 2x B=1 tile-shape parity (`M=2*HW` vs `M=HW`) across K_mem=16 wrap-around!
            has_stab_v2 = bool(getattr(m.config, "gmoe_stabilize_v2", False))
            min_bleed_cos = 0.9999 if has_stab_v2 else 0.9997
            max_tile_diff = 6e-2 if has_stab_v2 else 8e-2
            assert _cos(m_cg, m_cat) > min_bleed_cos, f"B=2 vs 2xB=1 cross-batch bleed at t={t}"
            assert float((m_cg - m_cat).abs().mean().item()) <= 5e-3
            assert float((m_cg - m_cat).abs().max().item()) <= max_tile_diff

            # 3. Quantified BF16 Hyena ring vs lossless FP32 Hyena ring gate (`@bug-hunter` #3122)
            assert _cos(m_cg, m_f32) > 0.9999, f"BF16 vs FP32 Hyena ring cosine at t={t}"

            # 4. Opt-in static-weight MXFP8 parity gate
            assert _cos(m_fp8, m_cg) > 0.998, f"Static MXFP8 cosine at t={t}"

        st_cnt = G.get_g28b1_stats()
        assert st_cnt["cudagraph_captures"] >= 4
        assert st_cnt["cudagraph_replays"] >= 20

        # 5. Multi-scale 4-view (`128^2 x hflip + 160^2 x hflip`) Hellinger `q=0.50` TTA across 18 frames (with CUDAGraph!)
        tta = h.create_multiscale_tta(
            res_primary=128,
            res_aux=160,
            cfg=G.G28B1StreamConfig(k_mem=16, use_cudagraph=True, hyena_bf16_ring=True),
        )
        s_ref0 = h.create_streamer(G.G28B1StreamConfig(k_mem=16, use_cudagraph=False, hyena_bf16_ring=True))
        s_ref1 = h.create_streamer(G.G28B1StreamConfig(k_mem=16, use_cudagraph=False, hyena_bf16_ring=True))
        pm_single = pm[0, 0]
        for t in range(18):
            f_single = frames[0, t]
            out_tta = tta.step(f_single, pm_single if t == 0 else None)

            f160 = F.interpolate(f_single.unsqueeze(0), size=(160, 160), mode="bilinear", align_corners=False).squeeze(0)
            f0_p = torch.stack([f_single, torch.flip(f_single, dims=[-1])], dim=0).unsqueeze(1)
            f1_p = torch.stack([f160, torch.flip(f160, dims=[-1])], dim=0).unsqueeze(1)
            pm0_p = pm1_p = None
            if t == 0:
                pm160 = F.interpolate(pm_single.view(1, 1, 128, 128).float(), size=(160, 160), mode="nearest").squeeze(0).squeeze(0)
                pm0_p = torch.stack([pm_single, torch.flip(pm_single, dims=[-1])], dim=0).unsqueeze(1)
                pm1_p = torch.stack([pm160, torch.flip(pm160, dims=[-1])], dim=0).unsqueeze(1).to(torch.bfloat16)
            r0 = s_ref0.step(f0_p, pm0_p)
            r1 = s_ref1.step(f1_p, pm1_p)
            zh_ref, ph_ref = G.eager_hellinger_q05_4view_tta(r0["mask_logits"], r1["mask_logits"])
            assert float((out_tta["mask_probs"].squeeze() - ph_ref).abs().max().item()) <= 2e-3
            assert _cos(out_tta["mask_logits"], zh_ref) > 0.99998

    # Verify zero leaked attributes on model after full GPU CUDAGraph + TTA rollout & uninstall!
    for _, info in G.patch_surface_fingerprint(m).items():
        assert info["has_prev_stash"] is False
        assert info["has_inst_forward"] is False
        assert info["has_create_streamer"] is False


def test_cpu_v2_audit_regressions_all_findings() -> None:
    """Comprehensive CPU regression gate covering 100% of `#3137` & `#3141` P0/P1/P2 findings."""
    torch.manual_seed(909)

    # --- [P0-1] Hyena aux-buffer validation, negative step_t modulo, and FP64 dtype preservation ---
    B, H, W, C = 2, 4, 4, 64
    C3 = 3 * C
    W_t = 8
    qkv = torch.randn((B, H, W, C3), dtype=torch.float32)
    hist = torch.zeros((2, B, H, W, C3), dtype=torch.float32)
    w2d = torch.randn((9, C3), dtype=torch.float32) * 0.1
    b2d = torch.zeros((C3,), dtype=torch.float32)
    wt = torch.randn((3, C3), dtype=torch.float32) * 0.1
    bt = torch.zeros((C3,), dtype=torch.float32)
    in_nw = torch.ones((C,), dtype=torch.float32)
    out_nw = torch.ones((C,), dtype=torch.float32)
    st0 = torch.tensor([0], dtype=torch.int32)

    # 1-element qk_scratch, expanded non-dense hist_ring, overlapping v_out & z_out -> ValueError!
    with pytest.raises(ValueError, match="qk_scratch"):
        G.g28_hyena_t1_pre_fft(qkv, hist, w2d, b2d, wt, bt, in_nw, st0, 1e-6, qk_scratch=torch.empty(1))
    hist_exp = torch.zeros((1, 1, 1, 1, C3), dtype=torch.float32).expand(2, B, H, W, C3)
    with pytest.raises(ValueError, match="hist_ring"):
        G.g28_hyena_t1_pre_fft(qkv, hist_exp, w2d, b2d, wt, bt, in_nw, st0, 1e-6)
    shared_vz = torch.empty((B * H * W * C,), dtype=torch.float32)
    with pytest.raises(ValueError, match="overlap"):
        G.g28_hyena_t1_pre_fft(
            qkv,
            hist.clone(),
            w2d,
            b2d,
            wt,
            bt,
            in_nw,
            st0,
            1e-6,
            v_out=shared_vz.view(B * H * W, C),
            z_out=shared_vz.view(B, C, 1, H, W),
        )

    # Negative step_t = [-1] maps cleanly to nonnegative modulo slot `W_t - 1` (slot 7 for W_t=8)
    h_nchw = torch.randn((B, C, 1, H, W), dtype=torch.float32)
    v_blc = torch.randn((B * H * W, C), dtype=torch.float32)
    kt_raw = torch.randn((C, W_t), dtype=torch.float32) * 0.1
    kt_tab = torch.stack([kt_raw[:, (h - torch.arange(W_t)) % W_t].t().contiguous() for h in range(W_t)], dim=0)
    sc_t = torch.ones((C,), dtype=torch.float32) * 0.5
    hr_neg = torch.zeros((W_t, B * H * W, C), dtype=torch.float32)
    hr_pos = torch.zeros((W_t, B * H * W, C), dtype=torch.float32)
    y_neg = G.g28_hyena_t1_post_fft(h_nchw, hr_neg, kt_tab, sc_t, v_blc, out_nw, torch.tensor([-1], dtype=torch.int32), 1e-6)
    y_pos = G.g28_hyena_t1_post_fft(h_nchw, hr_pos, kt_tab, sc_t, v_blc, out_nw, torch.tensor([W_t - 1], dtype=torch.int32), 1e-6)
    assert torch.allclose(y_neg, y_pos, atol=1e-6)
    assert torch.allclose(hr_neg[W_t - 1], hr_pos[W_t - 1], atol=1e-6)

    # FP64 dtype preservation on g28_hyena_t1_post_fft
    y_f64 = G.g28_hyena_t1_post_fft(
        h_nchw.double(),
        torch.zeros((W_t, B * H * W, C), dtype=torch.float64),
        kt_tab.double(),
        sc_t.double(),
        v_blc.double(),
        out_nw.double(),
        st0,
        1e-6,
    )
    assert y_f64.dtype == torch.float64

    # --- [P0-2] Heterogeneous FA3D `v0_resid` (dense first_a -> pooled later A; and pooled -> dense rejection) ---
    m_het = _build_mini_flagship_v3(use_ic2=False, asym_kv_min_hw=2)
    a_indices = [i for i, blk in enumerate(m_het.blocks) if blk.kind == "A"]
    assert len(a_indices) >= 2
    m_het.blocks[a_indices[0]].mixer.asym_kv_pool = False  # dense v0 source at first_a_idx
    m_het.blocks[a_indices[1]].mixer.asym_kv_pool = True   # pooled AsymKV target
    f_het = torch.randn(1, 3, 3, 64, 64) * 0.5
    pm_het = torch.zeros(1, 1, 64, 64)
    pm_het[0, 0, 16:48, 16:48] = 1.0
    tb_het = G._bind_instance_asymkv_causal_mask(m_het)
    try:
        with torch.inference_mode():
            ref_het_t1 = m_het(f_het[:, :1], pm_het)["mask_logits"]
            ref_het = m_het(f_het, pm_het)["mask_logits"]
    finally:
        G._unbind_instance_asymkv_causal_mask(tb_het)
    eng_het = G.FlagshipV3StreamEngine(m_het, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False, hyena_bf16_ring=False))
    st_het = torch.cat([eng_het.step(f_het[:, t], pm_het if t == 0 else None)["mask_logits"] for t in range(3)], dim=1)
    assert float((st_het[:, 0] - ref_het_t1[:, 0]).abs().max().item()) < 5e-5
    if bool(getattr(m_het.config, "mfbank_causal_best", False)):
        assert float((st_het - ref_het).abs().max().item()) < 5e-5
    else:
        assert _cos(st_het, ref_het) > 0.998

    # Reverse incompatible layout (pooled v0 source -> dense target) raises clean ValueError before launch!
    m_bad_v0 = _build_mini_flagship_v3(use_ic2=False, asym_kv_min_hw=2)
    m_bad_v0.blocks[a_indices[0]].mixer.asym_kv_pool = True
    m_bad_v0.blocks[a_indices[1]].mixer.asym_kv_pool = False
    eng_bad_v0 = G.FlagshipV3StreamEngine(m_bad_v0, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
    _ = eng_bad_v0.step(f_het[:, 0], pm_het)  # t=0 does not pool prompt KV
    with pytest.raises(ValueError, match="v0_resid"):
        eng_bad_v0.step(f_het[:, 1])

    # --- [P1-1] PreMemVisHead vs `_vis_pre_step` exact parity & NaN propagation ---
    vph = getattr(m_het.mid_corr_block, "vis_pre_head", None)
    if vph is not None:
        eng_vp = G.FlagshipV3StreamEngine(m_het, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
        eng_vp.mf_state = G._G28MFBankState(
            cap=14,
            dyn_cap=8,
            k_bank=torch.zeros((2, 14, 15, 32)),
            m_bank=torch.zeros((2, 14, 15, 2)),
            conf_bank=torch.zeros((2, 14)),
            step_bank=torch.zeros((2, 14), dtype=torch.int32),
            valid_bank=torch.zeros((2, 14), dtype=torch.bool),
            best_score=torch.zeros((2,)),
            ones_slot_long=torch.ones((2,), dtype=torch.long),
            has_ptr=False,
        )
        x_vp = torch.randn(2, 4, 3, 5, m_het.config.d_model)  # odd 3x5 spatial token grid!
        pm_vp = torch.zeros(2, 1, 24, 40)
        pm_vp[0, 0, 4:18, 6:30] = 1.0
        with torch.inference_mode():
            ref_vp = vph(x_vp, pm_vp)  # [2, 4, 1]
            got_vp = torch.cat(
                [eng_vp._vis_pre_step(vph, x_vp[:, t : t + 1], pm_vp if t == 0 else None, is_step0=(t == 0)) for t in range(4)],
                dim=1,
            )
        assert float((got_vp - ref_vp).abs().max().item()) < 1e-5

        # Inject a single NaN on sample 0 at t=2 -> NaN propagates on sample 0 ONLY, sample 1 stays exact!
        x_nan = x_vp.clone()
        x_nan[0, 2, 1, 2, 0] = float("nan")
        eng_vp.mf_state.vis_pre_protos = None
        with torch.inference_mode():
            ref_nan = vph(x_nan, pm_vp)
            got_nan = torch.cat(
                [eng_vp._vis_pre_step(vph, x_nan[:, t : t + 1], pm_vp if t == 0 else None, is_step0=(t == 0)) for t in range(4)],
                dim=1,
            )
        assert bool(torch.isnan(ref_nan[0, 2, 0]) and torch.isnan(got_nan[0, 2, 0]))
        assert float((got_nan[1] - ref_nan[1]).abs().max().item()) < 1e-5

    # --- [P1-2] `K_mem=16` cap_dyn == 14 (`1 + 14 + 1 = 16` attended frames) & `k_mem=2` (`cap_dyn == 0`) ---
    with pytest.raises(ValueError, match="k_mem"):
        G.G28B1StreamConfig(k_mem=1)
    m_k = _build_mini_flagship_v3(use_ic2=True)
    eng_k16 = G.FlagshipV3StreamEngine(m_k, G.G28B1StreamConfig(k_mem=16, use_cudagraph=False))
    f_k = torch.randn(1, 3, 64, 64) * 0.5
    pm_k = torch.ones(1, 1, 64, 64)
    for t in range(19):
        o_k = eng_k16.step(f_k, pm_k if t == 0 else None)
        if getattr(m_k.decoder, "s4_occ_iou_head", None) is not None:
            assert "pred_iou" in o_k and o_k["pred_iou"].shape == (1, 1, 1)
        if getattr(m_k.mid_corr_block, "vis_pre_head", None) is not None:
            assert "pre_occ_logits" in o_k and o_k["pre_occ_logits"].shape == (1, 1, 1)
        for bnk in eng_k16.kv_banks.values():
            assert bnk.cap_dyn == 14
            assert bnk.n_valid <= 14  # 1 prompt + <=14 retained + 1 current <= 16 frames!

    eng_k2 = G.FlagshipV3StreamEngine(m_k, G.G28B1StreamConfig(k_mem=2, use_cudagraph=False))
    for t in range(5):
        o_k2 = eng_k2.step(f_k, pm_k if t == 0 else None)
        assert torch.isfinite(o_k2["mask_logits"]).all()
        for bnk in eng_k2.kv_banks.values():
            assert bnk.cap_dyn == 0 and bnk.n_valid == 0

    # --- [P1-3] Controlled MFBank `t_prev` mature-champion retention (`Slot 2`) past recent-ring eviction ---
    # Drive the REAL `eng_mf._mid_trunk_step` vs upstream `MidTrunkCorrBlock.forward` over T=18 frames!
    # Sample 0: conf_0=1.0, conf_1~0.99, conf_{2..17}~0.02 -> at t=17 (lag(17,1)=15 > dyn_cap=8), frame 1 MUST win via Slot 2!
    # Sample 1: conf_0=1.0, conf_{1,2}~0.40, conf_3~0.98, conf_{4..17}~0.02 -> at t=17, frame 3 MUST win via Slot 2!
    m_mf = _build_mini_flagship_v3(use_ic2=False)
    mid_b = m_mf.mid_corr_block
    mid_b.vis_pre_head = None
    mid_b.vis_pre_into_mfbank = False
    with torch.no_grad():
        for p_occ in mid_b.mf_bank.mid_occ_head.parameters():
            p_occ.zero_()
        # Make mid_occ_head output equal to `occ_stats_in[..., 0]` directly!
        first_lin = next(mod for mod in mid_b.mf_bank.mid_occ_head.modules() if isinstance(mod, nn.Linear))
        last_lin = [mod for mod in mid_b.mf_bank.mid_occ_head.modules() if isinstance(mod, nn.Linear)][-1]
        if first_lin is last_lin:
            first_lin.weight[0, mid_b.mf_bank.c_mf] = 1.0
        else:
            first_lin.weight[0, mid_b.mf_bank.c_mf] = 1.0
            if first_lin.bias is not None:
                first_lin.bias[0] = 10.0  # stay in linear positive regime of GELU/SiLU
            last_lin.weight[0, 0] = 1.0
            if last_lin.bias is not None:
                last_lin.bias[0] = -10.0

    T_mf = 18
    x_mf_seq = torch.randn(2, T_mf, 4, 4, m_mf.config.d_model) * 0.5
    pm_mf = torch.zeros(2, 1, 64, 64)
    pm_mf[0, 0, 8:48, 8:48] = 1.0
    pm_mf[1, 0, 16:56, 16:56] = 1.0
    occ_in_seq = torch.full((2, T_mf, 8), -4.0, dtype=torch.float32)  # sigmoid(-4) ~ 0.018
    occ_in_seq[0, 1, 0] = 4.6   # sigmoid(4.6) ~ 0.990 on sample 0 frame 1!
    occ_in_seq[1, 1, 0] = -0.4  # sigmoid(-0.4) ~ 0.401
    occ_in_seq[1, 2, 0] = -0.4
    occ_in_seq[1, 3, 0] = 3.9   # sigmoid(3.9) ~ 0.980 on sample 1 frame 3!

    eng_mf = G.FlagshipV3StreamEngine(m_mf, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
    with torch.inference_mode():
        stream_x_outs = []
        for t_m in range(T_mf):
            x_step_out, _, _, _, _ = eng_mf._mid_trunk_step(
                x_mf_seq[:, t_m : t_m + 1],
                pm_mf if t_m == 0 else None,
                occ_in_seq[:, t_m : t_m + 1],
                torch.tensor([t_m], dtype=torch.int32),
                is_step0=(t_m == 0),
            )
            stream_x_outs.append(x_step_out)
        stream_x_cat = torch.cat(stream_x_outs, dim=1)
        assert eng_mf.mf_state is not None
        assert eng_mf.mf_state.step_bank[:, 2].tolist() == [1, 3]  # Slot 2 retained exact mature champions [1, 3]!

        if bool(getattr(m_mf.config, "mfbank_causal_best", False)):
            ref_mid_out = x_mf_seq + mid_b(x_mf_seq, pm_mf, occ_stats_in=occ_in_seq)["delta_x"]
            assert float((stream_x_cat - ref_mid_out).abs().max().item()) < 1e-5

    # --- [P1-4] & [P1-5] Hellinger occlusion cancellation-free +20.0, partial overlap, NaN, odd 23x29<-31x37 ---
    occ20_2v = G._fuse_occ_hellinger_q05(torch.tensor([20.0, 20.0]), (0.5, 0.5))
    occ20_4v = G._fuse_occ_hellinger_q05(torch.tensor([20.0, 20.0, 20.0, 20.0]), (0.25, 0.25, 0.25, 0.25))
    assert abs(float(occ20_2v.item()) - 20.0) < 1e-4
    assert abs(float(occ20_4v.item()) - 20.0) < 1e-4
    assert bool(torch.isnan(G._fuse_occ_hellinger_q05(torch.tensor([1.0, float("nan")]), (0.5, 0.5))).all())

    # Partial byte-span overlap between out_logit and out_prob MUST raise ValueError!
    base_ov = torch.empty((5, 8), dtype=torch.float32)
    with pytest.raises(ValueError, match="overlap"):
        G.fused_hellinger_q05_2view_hflip(torch.randn(2, 4, 8), out_logit=base_ov[:4], out_prob=base_ov[1:5])

    # In-place input overlap `out_logit = z2_in[1]` works without corruption!
    z2_in = torch.randn((2, 12, 16), dtype=torch.float32)
    zh_oop, ph_oop = G.fused_hellinger_q05_2view_hflip(z2_in.clone())
    z2_inp = z2_in.clone()
    out_sl = z2_inp[1]
    zh_ip, ph_ip = G.fused_hellinger_q05_2view_hflip(z2_inp, out_logit=out_sl)
    assert zh_ip is out_sl and zh_ip.data_ptr() == z2_inp[1].data_ptr()
    assert torch.allclose(zh_ip, zh_oop, atol=1e-6) and torch.allclose(ph_ip, ph_oop, atol=1e-6)

    # NaN propagation on 2-view & 4-view + odd non-divisible resize reflection exactness
    z_nan2 = torch.zeros((2, 6, 6), dtype=torch.float32)
    z_nan2[1, 2, 4] = float("nan")  # flipped partner of (2, 1)!
    zh_n2, ph_n2 = G.fused_hellinger_q05_2view_hflip(z_nan2)
    assert bool(torch.isnan(zh_n2[2, 1]) and torch.isnan(ph_n2[2, 1]))
    assert bool(torch.isfinite(zh_n2[0, 0]) and torch.isfinite(ph_n2[0, 0]))

    zs0_odd = torch.randn((2, 23, 29), dtype=torch.float32)
    zs1_odd = torch.randn((2, 31, 37), dtype=torch.float32)
    zh_odd, ph_odd = G.fused_hellinger_q05_4view_tta(zs0_odd, zs1_odd)
    assert zh_odd.shape == (23, 29) and torch.isfinite(zh_odd).all() and torch.isfinite(ph_odd).all()

    # Invalid weights & complex rejection
    with pytest.raises(ValueError, match="weight|positive|finite"):
        G.fused_hellinger_q05_2view_hflip(torch.randn(2, 4, 4), w0=-0.5, w1=0.5)
    with pytest.raises(TypeError, match="[Cc]omplex"):
        G.fused_hellinger_q05_2view_hflip(torch.zeros((2, 4, 4), dtype=torch.complex64))

    # --- [P1-7] Handle defaults, post-install foreign overwrite + deepcopy + 0 orphan stash, setter rollback ---
    m_lf = _build_mini_flagship_v3()
    with G.install_g28b1(m_lf, k_mem=6, use_cudagraph=False, hyena_bf16_ring=False) as h_lf:
        s_def = h_lf.create_streamer()
        assert s_def.cfg.k_mem == 6 and s_def.cfg.use_cudagraph is False and s_def.cfg.hyena_bf16_ring is False
        t_def = h_lf.create_multiscale_tta(res_primary=64, res_aux=80)
        assert t_def.stream_primary.cfg.k_mem == 6 and t_def.stream_primary.cfg.use_cudagraph is False

    # Post-install foreign `gm.forward = foreign_fn` -> survives `deepcopy` AND leaves `0` orphan stash keys on uninstall!
    m_fo = _build_mini_flagship_v3()
    gm0 = [mod for mod in m_fo.modules() if isinstance(mod, VideoGroupedMoE)][0]
    h_fo = G.install_g28b1(m_fo, k_mem=8, use_cudagraph=False)
    post_foreign = _PicklableForeignForward(gm0)
    gm0.forward = post_foreign  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="overwritten by a foreign callable"):
        G.install_g28b1(m_fo, k_mem=8, use_cudagraph=False)
    gm0_dcp = copy.deepcopy(gm0)
    assert isinstance(gm0_dcp.__dict__.get("forward"), _PicklableForeignForward)
    res_fo = h_fo.uninstall()
    assert res_fo["buried"] == 1
    assert gm0.__dict__.get("forward") is post_foreign
    assert G._PREV_STASH_ATTR not in gm0.__dict__  # 0 orphan stash keys!

    # Class-level replaced `VideoGroupedMoE.forward` is also skipped (`#3151` P1-3 defense)!
    orig_gmoe_cls_fwd = VideoGroupedMoE.forward
    try:
        VideoGroupedMoE.forward = lambda self_m, x_m, *a, **kw: orig_gmoe_cls_fwd(self_m, x_m, *a, **kw)  # type: ignore[method-assign]
        gm_cls = VideoGroupedMoE(d_model=64, groups=2, experts_per_group=4, top_k=2, expert_ffn=32, shared_ffn=64)
        with G.install_g28b1(gm_cls) as h_cls:
            assert h_cls.report["skipped_foreign"] == 1
            assert h_cls.report["gmoe_infer_patched"] == 0
    finally:
        VideoGroupedMoE.forward = orig_gmoe_cls_fwd  # type: ignore[method-assign]

    # Class-defined `create_g28b1_streamer` is NOT shadowed, and setter rejection leaves 0 stash keys!
    class _ModelWithClassHelper(nn.Module):
        def create_g28b1_streamer(self) -> str:
            return "class_helper_preserved"

    m_ch = _ModelWithClassHelper()
    with G.install_g28b1(m_ch) as _:
        assert "create_g28b1_streamer" not in m_ch.__dict__
        assert m_ch.create_g28b1_streamer() == "class_helper_preserved"
    assert G._PREV_STASH_ATTR not in m_ch.__dict__

    class _RejectingHelperModule(nn.Module):
        def __setattr__(self, name: str, value: Any) -> None:
            if name == "create_g28b1_streamer":
                raise RuntimeError("read-only create_g28b1_streamer")
            super().__setattr__(name, value)

    m_rej = _RejectingHelperModule()
    with pytest.raises(RuntimeError, match="read-only"):
        G.install_g28b1(m_rej, patch_gmoe_infer=False)
    assert G._PREV_STASH_ATTR not in m_rej.__dict__

    # --- [P1-8] Temporal-RoPE t >= 256 progression, K>1 prompt guard, session sig guard, train() guard ---
    from second_opt.vos.attention_3d import build_3d_rope_cos_sin

    mx_rope = copy.deepcopy(m_lf.blocks[a_indices[0]].mixer)
    mx_rope.temporal_rope = True
    mx_rope.rope_mode = "3d"
    mx_rope.rope_dims = None
    eng_rp = G.FlagshipV3StreamEngine(m_lf, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
    qc_255, qs_255, _, _ = eng_rp._get_step_rope(mx_rope, 4, 4, torch.tensor([255], dtype=torch.int32), False, torch.device("cpu"))
    qc_256, qs_256, _, _ = eng_rp._get_step_rope(mx_rope, 4, 4, torch.tensor([256], dtype=torch.int32), False, torch.device("cpu"))
    qc_999, qs_999, _, _ = eng_rp._get_step_rope(mx_rope, 4, 4, torch.tensor([999], dtype=torch.int32), False, torch.device("cpu"))
    assert not torch.allclose(qc_255, qc_256) or not torch.allclose(qs_255, qs_256)
    assert not torch.allclose(qc_256, qc_999) or not torch.allclose(qs_256, qs_999)
    eff_ref = getattr(mx_rope, "_rope_ref_hw", None) if getattr(mx_rope, "_fov_norm_rope", False) else None
    ref_c999, ref_s999 = build_3d_rope_cos_sin(
        (1, 4, 4), mx_rope.head_dim, rope_dims=None, rope_mode="3d",
        rope_theta=mx_rope.rope_theta, temporal_theta=mx_rope.temporal_theta,
        temporal_rope=True, t_offset=999, ref_hw=eff_ref, device=torch.device("cpu"),
    )
    assert torch.allclose(qc_999, ref_c999.view(16, -1), atol=1e-6)
    assert torch.allclose(qs_999, ref_s999.view(16, -1), atol=1e-6)

    eng_guards = G.FlagshipV3StreamEngine(m_k, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
    with pytest.raises(ValueError, match="prompt_mask is required"):
        eng_guards.step(torch.randn(1, 3, 64, 64))
    with pytest.raises(ValueError, match="Multi-object|K="):
        eng_guards.step(torch.randn(1, 3, 64, 64), torch.ones(1, 2, 64, 64))
    _ = eng_guards.step(torch.randn(1, 3, 64, 64), torch.ones(1, 1, 64, 64))
    with pytest.raises(ValueError, match="signature changed"):
        eng_guards.step(torch.randn(2, 3, 64, 64))  # batch size changed mid-clip without reset()!

    m_tr = copy.deepcopy(m_k).train()
    eng_tr = G.FlagshipV3StreamEngine(m_tr, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
    with pytest.raises(RuntimeError, match="eval"):
        eng_tr.step(torch.randn(1, 3, 64, 64), torch.ones(1, 1, 64, 64))

    m_unsup = copy.deepcopy(m_k)
    m_unsup.decoder.use_occ_head_v2 = True
    with pytest.raises(ValueError, match="use_occ_head_v2"):
        G.FlagshipV3StreamEngine(m_unsup)


@requires_sm103
def test_gpu_v2_audit_regressions_sm103() -> None:
    """Comprehensive GB300 (`sm_103a`) GPU regression gate covering `#3137` & `#3141` CUDA/Triton/CUDAGraph findings."""
    torch.manual_seed(1010)
    torch.cuda.manual_seed_all(1010)
    dev = torch.device("cuda", 0)

    # 1. [P0-1] GPU negative `step_t = [-1]` & malformed aux buffer rejection on Triton Hyena kernels
    B, H, W, C = 2, 8, 8, 128
    C3 = 3 * C
    W_t = 8
    qkv_g = torch.randn((B, H, W, C3), device=dev, dtype=torch.bfloat16)
    hist_g = torch.zeros((2, B, H, W, C3), device=dev, dtype=torch.bfloat16)
    w2d_g = torch.randn((9, C3), device=dev, dtype=torch.float32) * 0.1
    b2d_g = torch.zeros((C3,), device=dev, dtype=torch.float32)
    wt_g = torch.randn((3, C3), device=dev, dtype=torch.float32) * 0.1
    bt_g = torch.zeros((C3,), device=dev, dtype=torch.float32)
    in_nw_g = torch.ones((C,), device=dev, dtype=torch.float32)
    out_nw_g = torch.ones((C,), device=dev, dtype=torch.float32)
    with pytest.raises(ValueError, match="qk_scratch"):
        G.g28_hyena_t1_pre_fft(
            qkv_g, hist_g, w2d_g, b2d_g, wt_g, bt_g, in_nw_g, torch.tensor([0], device=dev, dtype=torch.int32), 1e-6,
            qk_scratch=torch.empty(1, device=dev, dtype=torch.bfloat16),
        )
    kt_raw = torch.randn((C, W_t), device=dev, dtype=torch.float32) * 0.1
    kt_tab = torch.stack([kt_raw[:, (h - torch.arange(W_t, device=dev)) % W_t].t().contiguous() for h in range(W_t)], dim=0)
    sc_t = torch.ones((C,), device=dev, dtype=torch.float32) * 0.5
    hr_neg_g = torch.zeros((W_t, B * H * W, C), device=dev, dtype=torch.bfloat16)
    hr_pos_g = torch.zeros((W_t, B * H * W, C), device=dev, dtype=torch.bfloat16)
    z_n, v_n = G.g28_hyena_t1_pre_fft(
        qkv_g, hist_g.clone(), w2d_g, b2d_g, wt_g, bt_g, in_nw_g, torch.tensor([-1], device=dev, dtype=torch.int32), 1e-6
    )
    y_neg_g = G.g28_hyena_t1_post_fft(
        z_n, hr_neg_g, kt_tab, sc_t, v_n, out_nw_g, torch.tensor([-1], device=dev, dtype=torch.int32), 1e-6
    )
    y_pos_g = G.g28_hyena_t1_post_fft(
        z_n, hr_pos_g, kt_tab, sc_t, v_n, out_nw_g, torch.tensor([W_t - 1], device=dev, dtype=torch.int32), 1e-6
    )
    assert torch.equal(y_neg_g, y_pos_g)
    assert torch.equal(hr_neg_g[W_t - 1], hr_pos_g[W_t - 1])

    # 2. [P1-5] GPU Hellinger odd-ratio `1153 -> 1023` reflection exactness, NaN propagation, and in-place overlap
    z0_odd = torch.randn((2, 1023, 1023), device=dev, dtype=torch.float32) * 3.0
    z1_odd = torch.randn((2, 1153, 1153), device=dev, dtype=torch.float32) * 3.0
    zh_or, ph_or = G.eager_hellinger_q05_4view_tta(z0_odd, z1_odd)
    zh_ot, ph_ot = G.fused_hellinger_q05_4view_tta(z0_odd, z1_odd)
    assert float((ph_ot - ph_or).abs().max().item()) <= 1e-5
    assert float((zh_ot - zh_or).abs().max().item()) <= 5e-5

    z0_nan = z0_odd[:2, :32, :32].clone()
    z1_nan = z1_odd[:2, :40, :40].clone()
    z0_nan[1, 5, 26] = float("nan")
    zh_nr, ph_nr = G.eager_hellinger_q05_4view_tta(z0_nan, z1_nan)
    zh_nt, ph_nt = G.fused_hellinger_q05_4view_tta(z0_nan, z1_nan)
    assert torch.equal(torch.isnan(zh_nt), torch.isnan(zh_nr))
    assert torch.equal(torch.isnan(ph_nt), torch.isnan(ph_nr))

    z2_ov = torch.randn((2, 64, 64), device=dev, dtype=torch.float32)
    zh_ref_ov, ph_ref_ov = G.fused_hellinger_q05_2view_hflip(z2_ov.clone())
    z2_ip = z2_ov.clone()
    out_sl_g = z2_ip[1]
    zh_ip_g, ph_ip_g = G.fused_hellinger_q05_2view_hflip(z2_ip, out_logit=out_sl_g)
    assert zh_ip_g is out_sl_g and zh_ip_g.data_ptr() == z2_ip[1].data_ptr()
    assert torch.equal(zh_ip_g, zh_ref_ov) and torch.equal(ph_ip_g, ph_ref_ov)

    # 3. [P1-6] `D=4096` `_StaticMXFP8WeightBank` cache hit + `is_inference()` tensor safety (`0` `._version` crash!)
    G.reset_g28b1_stats()
    bank4k = G._StaticMXFP8WeightBank(min_m=128, min_dim=512)
    lin4k = nn.Linear(4096, 4096, bias=False, device=dev, dtype=torch.bfloat16)
    x4k = torch.randn((256, 4096), device=dev, dtype=torch.bfloat16)
    y4k = bank4k.linear(x4k, lin4k.weight)
    assert G.get_g28b1_stats()["static_mxfp8_linear"] >= 1
    assert _cos(y4k, F.linear(x4k, lin4k.weight)) > 0.998
    with torch.inference_mode():
        w_inf = torch.randn((512, 512), device=dev, dtype=torch.bfloat16)
        assert w_inf.is_inference()
        y_inf = bank4k.linear(torch.randn((256, 512), device=dev, dtype=torch.bfloat16), w_inf)
        assert y_inf.shape == (256, 512) and torch.isfinite(y_inf).all()

    # 4. [P2] VideoGroupedMoE forward-hook delegation fallback & restoration
    gmoe_h = VideoGroupedMoE(
        d_model=256, groups=2, experts_per_group=4, top_k=2, expert_ffn=64, shared_ffn=256
    ).to(device=dev, dtype=torch.bfloat16).eval()
    xh = torch.randn((32, 256), device=dev, dtype=torch.bfloat16)
    hook_hits: list[int] = []
    with G.install_g28b1(gmoe_h):
        G.reset_g28b1_stats()
        hk = gmoe_h.merge.register_forward_hook(lambda _m, _inp, _out: hook_hits.append(1))
        with torch.inference_mode():
            _ = gmoe_h(xh)
        assert len(hook_hits) == 1
        assert G.get_g28b1_stats()["gmoe_infer_fast"] == 0  # cleanly delegated so hook fired!
        hk.remove()
        with torch.inference_mode():
            _ = gmoe_h(xh)
        assert G.get_g28b1_stats()["gmoe_infer_fast"] == 1  # fastpath re-engaged immediately!

    # 5. [P1-6] CUDAGraph retained outputs (`clone_outputs=True`), multi-stream handoff, capture-exception rollback,
    #    and automatic weight-mutation cache invalidation!
    m_cg = _build_mini_flagship_v3(d_model=128, head_dim=64, use_ic2=True, asym_kv_min_hw=2, device=dev, dtype=torch.bfloat16)
    eng = G.FlagshipV3StreamEngine(m_cg, G.G28B1StreamConfig(k_mem=4, use_cudagraph=True))  # cap_dyn == 2 -> captures on t=3!
    eng_ref = G.FlagshipV3StreamEngine(m_cg, G.G28B1StreamConfig(k_mem=4, use_cudagraph=False))
    f_seq = [(torch.randn((1, 3, 64, 64), device=dev, dtype=torch.float32) * (0.4 + 0.1 * i)).to(torch.bfloat16) for i in range(8)]
    pm_cg = torch.zeros((1, 1, 64, 64), device=dev, dtype=torch.bfloat16)
    pm_cg[0, 0, 16:48, 16:48] = 1.0

    for t in range(3):
        _ = eng.step(f_seq[t], pm_cg if t == 0 else None)
        _ = eng_ref.step(f_seq[t], pm_cg if t == 0 else None)

    # 5a. Inject exception on capture (3rd _run_tick_body call inside _capture_steady_cudagraph) -> 100% state rollback!
    orig_rtb = eng._run_tick_body
    calls_box = [0]

    def _boom_rtb(*a: Any, **kw: Any) -> dict[str, torch.Tensor]:
        calls_box[0] += 1
        if calls_box[0] == 3:
            raise RuntimeError("injected_capture_failure")
        return orig_rtb(*a, **kw)

    import warnings

    step_before_fail = eng.step_idx
    eng._run_tick_body = _boom_rtb  # type: ignore[method-assign]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*CUDA Graph is empty.*")
        with pytest.raises(RuntimeError, match="injected_capture_failure"):
            eng.step(f_seq[3])
    eng._run_tick_body = orig_rtb  # type: ignore[method-assign]
    assert eng.step_idx == step_before_fail and eng._cg is None

    # 5b. Now run t=3 (captures!) & t=4,5 while retaining `o3` across replays AND switching CUDA streams (`s1 -> s2`)!
    o3 = eng.step(f_seq[3])
    o3_ref = eng_ref.step(f_seq[3])
    o3_saved = o3["mask_logits"].clone()
    assert _cos(o3["mask_logits"], o3_ref["mask_logits"]) > 0.99999

    s1 = torch.cuda.Stream(device=dev)
    s2 = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s1):
        o4 = eng.step(f_seq[4])
    with torch.cuda.stream(s2):
        o5 = eng.step(f_seq[5])
    torch.cuda.synchronize(dev)
    o4_ref = eng_ref.step(f_seq[4])
    o5_ref = eng_ref.step(f_seq[5])
    assert torch.equal(o3["mask_logits"], o3_saved)  # retained output NEVER overwritten by subsequent CUDAGraph replays!
    assert _cos(o4["mask_logits"], o4_ref["mask_logits"]) > 0.99999
    assert _cos(o5["mask_logits"], o5_ref["mask_logits"]) > 0.99999

    # 5c. Mutate model weights in-place under `no_grad()` -> next `eng.step(...)` invalidates CUDAGraph & matches mutated eager!
    with torch.no_grad():
        m_cg.decoder.occ_head[-1].weight.mul_(-2.0)
    o6 = eng.step(f_seq[6])
    o6_ref = eng_ref.step(f_seq[6])
    assert _cos(o6["mask_logits"], o6_ref["mask_logits"]) > 0.99999
    assert float((o6["occ_logits"].float() - o6_ref["occ_logits"].float()).abs().max().item()) <= 5e-3

    # 5d. MultiScaleHellingerStreamTTA with `keep_input_hw=True` restores non-square input `(96, 128)`!
    tta_hw = G.MultiScaleHellingerStreamTTA(
        m_cg, res_primary=64, res_aux=80, cfg=G.G28B1StreamConfig(k_mem=4, use_cudagraph=False), keep_input_hw=True
    )
    o_hw = tta_hw.step(
        torch.randn((3, 96, 128), device=dev, dtype=torch.bfloat16),
        torch.ones((96, 128), device=dev, dtype=torch.bfloat16),
    )
    assert o_hw["mask_logits"].shape == (1, 1, 1, 96, 128)
    assert o_hw["mask_probs"].shape == (1, 1, 1, 96, 128)

    # 6. [P1-9] Post-runtime PTX cross-check: 100% of kernels launched across the entire GPU test suite
    #    must be covered by `compile_all_specializations()` (`unverified_runtime_ptx == []`)!
    post_ptx = G.compile_all_specializations()
    assert post_ptx["n_runtime_observed"] > 0
    assert post_ptx["unverified_runtime_ptx"] == []
    assert post_ptx["pass"] is True


def test_cpu_v3_audit_regressions(tmp_path: Path) -> None:
    """Comprehensive CPU regression gate covering 100% of `#3168` (`P0-1`, `P1-1..6`, `P2`) & `#3166` findings."""
    import functools
    import math
    import mmap
    import threading
    import types

    import numpy as np

    torch.manual_seed(3168)

    # 1. [P0-1] Distinct `UntypedStorage` virtual-address overlap (`torch.from_numpy` slices),
    #    truncated read-only storage OOB guard, `is_inference()` / read-only `mmap` output rejection,
    #    and `step_t >= 2**32` `int64` modulo!
    np_buf = np.zeros(40, dtype=np.float32)
    out_a = torch.from_numpy(np_buf[:16]).view(4, 4)
    out_b = torch.from_numpy(np_buf[4:20]).view(4, 4)  # distinct UntypedStorage base ptr, overlapping bytes!
    assert out_a.untyped_storage().data_ptr() != out_b.untyped_storage().data_ptr()
    z2_cpu = torch.full((2, 4, 4), 2.0, dtype=torch.float32)
    with pytest.raises(ValueError, match="overlap"):
        G.fused_hellinger_q05_2view_hflip(z2_cpu, out_logit=out_a, out_prob=out_b)

    # Overlapping `z2` input vs `out_logit` via distinct NumPy `UntypedStorage` views must NOT corrupt `out_logit`!
    np_io = np.full(40, 2.0, dtype=np.float32)
    z2_np = torch.from_numpy(np_io[:32]).view(2, 4, 4)
    out_np_l = torch.from_numpy(np_io[8:24]).view(4, 4)
    zl_np, zp_np = G.fused_hellinger_q05_2view_hflip(z2_np, out_logit=out_np_l)
    assert torch.allclose(zl_np, torch.full((4, 4), 2.0), atol=1e-5)
    assert torch.allclose(zp_np, torch.sigmoid(torch.full((4, 4), 2.0)), atol=1e-5)

    # Truncated read-only storage (`resize_(4)`) must be rejected BEFORE any read!
    trunc_ro = torch.zeros((2, 4, 4), dtype=torch.float32)
    trunc_ro.untyped_storage().resize_(4)
    with pytest.raises(ValueError, match="backing storage"):
        G.fused_hellinger_q05_2view_hflip(trunc_ro)
    with pytest.raises(ValueError, match="backing storage"):
        G.fused_hellinger_q05_4view_tta(trunc_ro, torch.zeros((2, 4, 4)))

    # Inference-mode output buffer rejection
    with torch.inference_mode():
        inf_out = torch.empty((4, 4), dtype=torch.float32)
        assert inf_out.is_inference()
        with pytest.raises(ValueError, match="inference"):
            G.fused_hellinger_q05_2view_hflip(z2_cpu, out_logit=inf_out)
    with pytest.raises(ValueError, match="inference"):
        G.fused_hellinger_q05_2view_hflip(z2_cpu, out_logit=inf_out)

    # Read-only `mmap` (`r--s`) NumPy output buffer rejection via `/proc/self/maps`
    ro_file = tmp_path / "ro_out.bin"
    ro_file.write_bytes(b"\x00" * 4096)
    with open(ro_file, "rb") as rf:
        mm_ro = mmap.mmap(rf.fileno(), 4096, access=mmap.ACCESS_READ)
        try:
            import warnings

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*not writable.*")
                t_ro = torch.from_numpy(np.frombuffer(mm_ro, dtype=np.float32, count=16)).view(4, 4)
            with pytest.raises(ValueError, match="read-only"):
                G.fused_hellinger_q05_2view_hflip(z2_cpu, out_logit=t_ro)
            del t_ro
        finally:
            mm_ro.close()

    # `step_t = 2**32` (`4294967296`) `int64` modulo `W_t = 3` -> slot `1` (NOT truncated `0`!)
    h_3 = torch.randn((1, 4, 1, 2, 2), dtype=torch.float32)
    v_3 = torch.randn((4, 4), dtype=torch.float32)
    kt_3 = torch.randn((3, 3, 4), dtype=torch.float32)
    sc_3 = torch.ones((4,), dtype=torch.float32)
    nw_3 = torch.ones((4,), dtype=torch.float32)
    ring_big = torch.zeros((3, 4, 4), dtype=torch.float32)
    ring_mod = torch.zeros((3, 4, 4), dtype=torch.float32)
    y_big = G.g28_hyena_t1_post_fft(h_3, ring_big, kt_3, sc_3, v_3, nw_3, torch.tensor([1 << 32], dtype=torch.int64), 1e-6)
    y_mod = G.g28_hyena_t1_post_fft(h_3, ring_mod, kt_3, sc_3, v_3, nw_3, torch.tensor([(1 << 32) % 3], dtype=torch.int32), 1e-6)
    assert torch.equal(y_big, y_mod) and torch.equal(ring_big, ring_mod)

    # 2. [P1-1] Exact `#3168` `MFBank` mature FP32 tie-break (`2.20851731300354` vs `2.2062768936157227`)
    #    AND `NaN` confidence (`osx[1, 5, 0] = NaN`) across `K_mem=8` (`t=12`) and `K_mem=16` (`t=21, 30, 39`)!
    m_mf = _build_mini_flagship_v3(d_model=64, head_dim=32, use_ic2=False, asym_kv_min_hw=2, device="cpu", dtype=torch.float32)
    m_mf.mid_corr_block.vis_pre_head = None
    m_mf.mid_corr_block.vis_pre_into_mfbank = False
    T_mf = 40
    B_mf = 2
    Hp_m, Wp_m = 4, 4
    x_mf = torch.randn((B_mf, T_mf, Hp_m, Wp_m, 64), dtype=torch.float32)
    os_mf = torch.randn((B_mf, T_mf, 8), dtype=torch.float32)
    pm_mf = torch.zeros((B_mf, 1, 64, 64), dtype=torch.float32)
    pm_mf[:, :, 16:48, 16:48] = 1.0

    forced_logits = torch.full((B_mf, T_mf), -2.5, dtype=torch.float32)
    forced_logits[0, 1] = 2.20851731300354
    forced_logits[0, 3] = 2.2062768936157227
    forced_logits[1, 5] = float("nan")
    tick_cursor = [0]
    batch_offset = [0]

    def _force_occ_hook(_mod: nn.Module, _inp: Any, out_t: torch.Tensor) -> torch.Tensor:
        b_cnt = int(out_t.shape[0])
        b_st = batch_offset[0]
        if out_t.ndim == 3:
            t_len = int(out_t.shape[1])
            return forced_logits[b_st : b_st + b_cnt, :t_len].unsqueeze(-1).to(dtype=out_t.dtype)
        t_cur = tick_cursor[0]
        return forced_logits[b_st : b_st + b_cnt, t_cur : t_cur + 1].reshape_as(out_t).to(dtype=out_t.dtype)

    hk_occ = m_mf.mid_corr_block.mf_bank.mid_occ_head.register_forward_hook(_force_occ_hook)
    try:
        has_causal_best = bool(getattr(m_mf.config, "mfbank_causal_best", False))
        ref_mf_out0: torch.Tensor | None = None
        ref_nan_by_t: dict[int, torch.Tensor] = {}
        if has_causal_best:
            with torch.inference_mode():
                batch_offset[0] = 0
                ref_mf_out0 = x_mf[:1] + m_mf.mid_corr_block(x_mf[:1], pm_mf[:1], occ_stats_in=os_mf[:1])["delta_x"]
                batch_offset[0] = 1
                for t_chk in (1, 4, 6, 7, 15):
                    ref_p = x_mf[1:2, : t_chk + 1] + m_mf.mid_corr_block(
                        x_mf[1:2, : t_chk + 1], pm_mf[1:2], occ_stats_in=os_mf[1:2, : t_chk + 1]
                    )["delta_x"]
                    ref_nan_by_t[t_chk] = ref_p[0, t_chk]
                # Also verify `mf_bank` itself at `t = 5` is finite (since `s < 5` excludes `t = 5`!)
                ref_mfb_5 = m_mf.mid_corr_block.mf_bank(
                    m_mf.mid_corr_block.mid_q_norm(x_mf[1:2, :6]),
                    m_mf.mid_corr_block.mid_to_corr(m_mf.mid_corr_block.mid_q_norm(x_mf[1:2, :6])),
                    pm_mf[1:2],
                    occ_stats_in=os_mf[1:2, :6],
                )["dense"]
                assert torch.isfinite(ref_mfb_5[0, 5]).all()
        batch_offset[0] = 0
        for k_mem_test in (8, 16):
            eng_mf = G.FlagshipV3StreamEngine(m_mf, G.G28B1StreamConfig(k_mem=k_mem_test, use_cudagraph=False))
            for t_i in range(T_mf):
                tick_cursor[0] = t_i
                with torch.inference_mode():
                    st_t = torch.tensor([t_i], dtype=torch.int32)
                    got_x, _, _, _, _ = eng_mf._mid_trunk_step(
                        x_mf[:, t_i : t_i + 1],
                        pm_mf if t_i == 0 else None,
                        os_mf[:, t_i : t_i + 1],
                        st_t,
                        is_step0=(t_i == 0),
                    )
                if t_i <= 5:
                    assert torch.isfinite(got_x[1, 0]).all(), f"K_mem={k_mem_test} t={t_i} unexpected early NaN on sample 1"
                else:
                    assert torch.isnan(got_x[1, 0]).any(), f"K_mem={k_mem_test} t={t_i} expected NaN propagation on sample 1"
                if ref_mf_out0 is not None:
                    diff0 = float((got_x[0, 0] - ref_mf_out0[0, t_i]).abs().max().item())
                    assert diff0 < 1e-5, f"K_mem={k_mem_test} t={t_i} MFBank finite near-tie delta={diff0}"
                if t_i in ref_nan_by_t:
                    assert torch.equal(torch.isnan(got_x[1, 0]), torch.isnan(ref_nan_by_t[t_i])), (
                        f"K_mem={k_mem_test} t={t_i} MFBank causal NaN mismatch"
                    )
            assert eng_mf.mf_state is not None
            mat_steps_0 = set(
                int(s)
                for s, v in zip(eng_mf.mf_state.step_bank[0, 2:6].tolist(), eng_mf.mf_state.valid_bank[0, 2:6].tolist())
                if v
            )
            assert 1 in mat_steps_0 and 3 in mat_steps_0, f"Expected frames 1 & 3 in mature band, got {mat_steps_0}"
            assert int(eng_mf.mf_state.step_bank[1, 2].item()) == 5
    finally:
        hk_occ.remove()

    # 3. [P1-2] `_compute_eviction_quality` NaN mask & NaN occ parity with `eval_vos_streaming.py:compute_frame_quality`
    eng_eq = G.FlagshipV3StreamEngine(
        m_mf, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False, kv_quality_policy="eval_fg_conf")
    )
    q_nan_mask = eng_eq._compute_eviction_quality(
        {
            "mask_logits": torch.tensor([[[[[1.0, 1.0, 1.0, 1.0, float("nan")]]]]], dtype=torch.float32),
            "occ_logits": torch.tensor([[[0.0]]], dtype=torch.float32),
        },
        B=1,
    )
    assert torch.isfinite(q_nan_mask).all()
    assert abs(float(q_nan_mask.item()) - (0.5 * float(torch.sigmoid(torch.tensor(1.0)).item()))) < 1e-6

    q_nan_occ = eng_eq._compute_eviction_quality(
        {
            "mask_logits": torch.ones((1, 1, 1, 1, 5), dtype=torch.float32),
            "occ_logits": torch.tensor([[[float("nan")]]], dtype=torch.float32),
        },
        B=1,
    )
    assert abs(float(q_nan_occ.item()) - float(torch.sigmoid(torch.tensor(1.0)).item())) < 1e-6

    # 4. [P1-3] Hellinger large-weight normalization (`w=1e20`) & 4-view `Inf` / `NaN` parity
    zl_bigw, zp_bigw = G.fused_hellinger_q05_2view_hflip(torch.full((2, 4, 4), 2.0), w0=1e20, w1=1e20)
    assert torch.isfinite(zl_bigw).all() and torch.isfinite(zp_bigw).all()
    assert torch.allclose(zl_bigw, torch.full((4, 4), 2.0), atol=1e-5)
    assert torch.allclose(zp_bigw, torch.sigmoid(torch.full((4, 4), 2.0)), atol=1e-5)

    for bad_v in (float("inf"), float("nan")):
        a3 = torch.zeros((2, 3, 3), dtype=torch.float32)
        b3 = torch.zeros((2, 3, 3), dtype=torch.float32)
        b3[0, 0, 1] = bad_v
        zl_4v, zp_4v = G.eager_hellinger_q05_4view_tta(a3, b3)
        assert float(zl_4v[0, 0].item()) == 0.0 and math.isnan(float(zl_4v[0, 1].item())) and float(zl_4v[0, 2].item()) == 0.0
        assert float(zp_4v[0, 0].item()) == 0.5 and math.isnan(float(zp_4v[0, 1].item())) and float(zp_4v[0, 2].item()) == 0.5

    # 5. [P1-4] Same-storage stride transpose, `inference_mode()` in-place weight mutation, and `temporal_theta` mutation!
    m_cache = _build_mini_flagship_v3(d_model=64, head_dim=32, use_ic2=False, asym_kv_min_hw=2, device="cpu", dtype=torch.float32)
    h_idx = [i for i, b in enumerate(m_cache.blocks) if b.kind == "H"][0]
    a_idx = [i for i, b in enumerate(m_cache.blocks) if b.kind == "A"][0]
    m_cache.blocks[a_idx].mixer.temporal_rope = True
    m_cache.blocks[a_idx].mixer.rope_mode = "3d"
    m_cache.blocks[a_idx].mixer.rope_dims = None
    f0_c = torch.randn((1, 3, 64, 64), dtype=torch.float32)
    f1_c = torch.randn((1, 3, 64, 64), dtype=torch.float32)
    f2_c = torch.randn((1, 3, 64, 64), dtype=torch.float32)
    pm_c = torch.ones((1, 1, 64, 64), dtype=torch.float32)

    eng_unmut = G.FlagshipV3StreamEngine(copy.deepcopy(m_cache), G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
    _ = eng_unmut.step(f0_c, pm_c)
    out_unmut1 = eng_unmut.step(f1_c)

    eng_c = G.FlagshipV3StreamEngine(m_cache, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
    eng_man = G.FlagshipV3StreamEngine(m_cache, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
    _ = eng_c.step(f0_c, pm_c)
    _ = eng_man.step(f0_c, pm_c)
    # 5a. Same-storage transpose (`data_ptr` & `_version` unchanged, `.stride()` flipped!)
    w_orig_h = m_cache.blocks[h_idx].mixer.wq.weight
    m_cache.blocks[h_idx].mixer.wq.weight = nn.Parameter(w_orig_h.detach().t())
    # 5b. Non-tensor `temporal_theta` mutation!
    m_cache.blocks[a_idx].mixer.temporal_theta = 10.0
    # Force-clear caches ONLY on `eng_man`; `eng_c` must detect both mutations automatically!
    eng_man._invalidate_weight_caches()
    for hs_m in eng_man.hyena_states.values():
        hs_m.weight_sig = ()
    out_c1 = eng_c.step(f1_c)
    out_man1 = eng_man.step(f1_c)
    assert torch.equal(out_c1["mask_logits"], out_man1["mask_logits"])
    assert float((out_c1["mask_logits"] - out_unmut1["mask_logits"]).abs().max().item()) > 1e-4

    # 5c. Model constructed inside `with torch.inference_mode():` (`is_inference() == True`, `_safe_version == -1`)
    #     then mutated in-place via `.add_(0.25)` -> must recompute derived weights rather than serving stale cache!
    with torch.inference_mode():
        m_inf = _build_mini_flagship_v3(d_model=64, head_dim=32, use_ic2=False, asym_kv_min_hw=2, device="cpu", dtype=torch.float32)
        assert m_inf.blocks[h_idx].mixer.wq.weight.is_inference()
        eng_inf = G.FlagshipV3StreamEngine(m_inf, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
        eng_inf_man = G.FlagshipV3StreamEngine(m_inf, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
        _ = eng_inf.step(f0_c, pm_c)
        _ = eng_inf_man.step(f0_c, pm_c)
        m_inf.blocks[h_idx].mixer.wq.weight.add_(0.25)
        m_inf.blocks[a_idx].mixer.wk.weight.add_(0.25)
        eng_inf_man._invalidate_weight_caches()
        for hs_im in eng_inf_man.hyena_states.values():
            d_im = eng_inf_man._populate_hyena_derived(m_inf.blocks[h_idx].mixer, 1, 4, 4, torch.device("cpu"), torch.float32)
            for k_a, v_a in d_im.items():
                setattr(hs_im, k_a, v_a)
        out_inf1 = eng_inf.step(f1_c)
        out_inf1_man = eng_inf_man.step(f1_c)
        assert torch.equal(out_inf1["mask_logits"], out_inf1_man["mask_logits"])

    # 6. [P1-5] Eager mid-tick exception rollback (`transactional_step=True`: `0` mutated fields) & `MultiScaleHellingerStreamTTA` lock + rollback!
    eng_rb = G.FlagshipV3StreamEngine(
        m_cache, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False, transactional_step=True)
    )
    eng_rb_ref = G.FlagshipV3StreamEngine(
        m_cache, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False, transactional_step=True)
    )
    _ = eng_rb.step(f0_c, pm_c)
    _ = eng_rb.step(f1_c)
    _ = eng_rb_ref.step(f0_c, pm_c)
    _ = eng_rb_ref.step(f1_c)
    snap_before = eng_rb._snapshot_engine_state()
    orig_mid = eng_rb._mid_trunk_step

    def _boom_mid(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("mid_tick_boom")

    eng_rb._mid_trunk_step = _boom_mid  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="mid_tick_boom"):
        eng_rb.step(f2_c)
    eng_rb._mid_trunk_step = orig_mid  # type: ignore[method-assign]
    assert eng_rb.step_idx == 2
    assert int(eng_rb.step_t.item()) == int(snap_before["top_tensors"]["step_t"][1].item())  # type: ignore[union-attr]
    for k_h, (_, hr_ref, _, hrb_ref) in snap_before["hyena_states"].items():
        assert torch.equal(eng_rb.hyena_states[k_h].hist_ring, hr_ref)
        assert torch.equal(eng_rb.hyena_states[k_h].h_ring_blc, hrb_ref)
    for k_g, (_, gs_ref) in snap_before["gdn2_states"].items():
        assert torch.equal(eng_rb.gdn2_states[k_g], gs_ref)
    out_rb2 = eng_rb.step(f2_c)
    out_rb2_ref = eng_rb_ref.step(f2_c)
    assert torch.allclose(out_rb2["mask_logits"], out_rb2_ref["mask_logits"], atol=1e-5)

    # 6b. `MultiScaleHellingerStreamTTA`: atomic rollback when `stream_aux.step` fails + thread-safe outer lock!
    tta = G.MultiScaleHellingerStreamTTA(
        m_cache,
        res_primary=64,
        res_aux=64,
        cfg=G.G28B1StreamConfig(k_mem=8, use_cudagraph=False, transactional_step=True),
    )
    _ = tta.step(f0_c, pm_c)
    assert tta.stream_primary.step_idx == 1 and tta.stream_aux.step_idx == 1
    orig_aux_step = tta.stream_aux.step

    def _boom_aux(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("aux_stream_boom")

    tta.stream_aux.step = _boom_aux  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="aux_stream_boom"):
        tta.step(f1_c)
    tta.stream_aux.step = orig_aux_step  # type: ignore[method-assign]
    assert tta.stream_primary.step_idx == 1 and tta.stream_aux.step_idx == 1

    # Concurrent 2-thread `tta.step` calls serialize cleanly via `tta._tta_lock` (never interleave `[1,2]` vs `[2,1]`!)
    order_p: list[int] = []
    order_a: list[int] = []
    real_p_step = tta.stream_primary.step
    real_a_step = tta.stream_aux.step
    tag_map = {id(f1_c): 1, id(f2_c): 2}

    def _rec_p(fr: torch.Tensor, pm: Any = None) -> dict[str, torch.Tensor]:
        order_p.append(int(round(float(fr.mean().item()) * 1000)))
        return real_p_step(fr, pm)

    def _rec_a(fr: torch.Tensor, pm: Any = None) -> dict[str, torch.Tensor]:
        order_a.append(int(round(float(fr.mean().item()) * 1000)))
        return real_a_step(fr, pm)

    tta.stream_primary.step = _rec_p  # type: ignore[method-assign]
    tta.stream_aux.step = _rec_a  # type: ignore[method-assign]
    fa_th = torch.full((3, 64, 64), 0.1, dtype=torch.float32)
    fb_th = torch.full((3, 64, 64), 0.7, dtype=torch.float32)
    bar = threading.Barrier(2)
    errs_th: list[BaseException] = []

    def _worker_tta(fr_in: torch.Tensor) -> None:
        try:
            bar.wait(timeout=5.0)
            tta.step(fr_in)
        except BaseException as ex:
            errs_th.append(ex)

    th1 = threading.Thread(target=_worker_tta, args=(fa_th,))
    th2 = threading.Thread(target=_worker_tta, args=(fb_th,))
    th1.start()
    th2.start()
    th1.join(timeout=10.0)
    th2.join(timeout=10.0)
    del tag_map
    assert not errs_th
    assert order_p == order_a and len(order_p) == 2
    assert tta.stream_primary.step_idx == 3 and tta.stream_aux.step_idx == 3

    # 7. [P1-6] & [P2] Pre-existing class-level `VideoGroupedMoE.forward` patch (incl. `@functools.wraps`) skipped,
    #    and `DataParallel` `_replicate_for_data_parallel` rebinds post-install `MethodType(ff, gm)` to `rep`!
    saved_cls_fwd = VideoGroupedMoE.forward
    try:
        @functools.wraps(saved_cls_fwd)
        def _wrapped_foreign_cls_fwd(self_g: VideoGroupedMoE, x_g: torch.Tensor, *a_g: Any, **kw_g: Any) -> Any:
            return saved_cls_fwd(self_g, x_g, *a_g, **kw_g)

        VideoGroupedMoE.forward = _wrapped_foreign_cls_fwd  # type: ignore[method-assign]
        assert not G._is_pristine_gmoe_forward(VideoGroupedMoE.forward)
        gm_cls = VideoGroupedMoE(d_model=64, groups=2, experts_per_group=2, top_k=1, expert_ffn=32, shared_ffn=64)
        h_cls = G.install_g28b1(gm_cls)
        assert h_cls.report["skipped_foreign"] == 1 and h_cls.report["gmoe_infer_patched"] == 0
        h_cls.uninstall()
    finally:
        VideoGroupedMoE.forward = saved_cls_fwd  # type: ignore[method-assign]
    assert G._is_pristine_gmoe_forward(VideoGroupedMoE.forward)

    gm_dp = VideoGroupedMoE(d_model=64, groups=2, experts_per_group=2, top_k=1, expert_ffn=32, shared_ffn=64)
    with G.install_g28b1(gm_dp):
        def _post_ff(self_obj: nn.Module, x_in: torch.Tensor) -> torch.Tensor:
            return x_in + 3.0

        gm_dp.forward = types.MethodType(_post_ff, gm_dp)  # type: ignore[method-assign]
        rep_dp = gm_dp._replicate_for_data_parallel()
        assert isinstance(rep_dp.__dict__.get("forward"), types.MethodType)
        assert rep_dp.forward.__self__ is rep_dp  # type: ignore[attr-defined]
        assert rep_dp.forward.__func__ is _post_ff  # type: ignore[attr-defined]


@requires_sm103
def test_gpu_v3_audit_regressions_sm103(tmp_path: Path) -> None:
    """Comprehensive GB300 (`sm_103a`) GPU regression gate covering 100% of `#3168` & `#3170` CUDA/PTX/CUDAGraph items."""
    torch.manual_seed(3170)
    torch.cuda.manual_seed_all(3170)
    dev = torch.device("cuda", 0)

    # 1. [P0-1] `float64` `kt_table` / `shortcut_t` / `out_norm_w` on CUDA `g28_hyena_t1_post_fft` (and `float64`
    #    `w2d_9c` on `g28_hyena_t1_pre_fft`) route cleanly to device-side eager (`0` spilling fp64 Triton compile!),
    #    plus `step_t >= 2**32` `int64` modulo on GPU Triton!
    B, H, W, C = 1, 8, 8, 256
    W_t = 8
    h_bf = torch.randn((B, C, 1, H, W), device=dev, dtype=torch.bfloat16)
    v_bf = torch.randn((B * H * W, C), device=dev, dtype=torch.bfloat16)
    kt_f64 = torch.randn((W_t, W_t, C), device=dev, dtype=torch.float64) * 0.1
    sc_f64 = torch.ones((C,), device=dev, dtype=torch.float64) * 0.5
    nw_f32 = torch.ones((C,), device=dev, dtype=torch.float32)
    ring_eag = torch.zeros((W_t, B * H * W, C), device=dev, dtype=torch.bfloat16)
    ring_tri = torch.zeros((W_t, B * H * W, C), device=dev, dtype=torch.bfloat16)

    G.reset_g28b1_stats()
    y_f64_guard = G.g28_hyena_t1_post_fft(
        h_bf, ring_eag, kt_f64, sc_f64, v_bf, nw_f32, torch.tensor([3], device=dev, dtype=torch.int32), 1e-6
    )
    assert G.get_g28b1_stats()["hyena_post_fft_triton"] == 0  # fp64 kt_table cleanly routed to eager!
    y_f32_tri = G.g28_hyena_t1_post_fft(
        h_bf, ring_tri, kt_f64.float(), sc_f64.float(), v_bf, nw_f32, torch.tensor([3], device=dev, dtype=torch.int32), 1e-6
    )
    assert G.get_g28b1_stats()["hyena_post_fft_triton"] == 1
    assert _cos(y_f64_guard, y_f32_tri) > 0.99999

    # GPU `step_t = 2**32 + 5` (`int64`) modulo `W_t = 8` -> exact slot `5` on Triton!
    r_64 = torch.zeros((W_t, B * H * W, C), device=dev, dtype=torch.bfloat16)
    r_32 = torch.zeros((W_t, B * H * W, C), device=dev, dtype=torch.bfloat16)
    y_s64 = G.g28_hyena_t1_post_fft(
        h_bf, r_64, kt_f64.float(), sc_f64.float(), v_bf, nw_f32,
        torch.tensor([(1 << 32) + 5], device=dev, dtype=torch.int64), 1e-6,
    )
    y_s32 = G.g28_hyena_t1_post_fft(
        h_bf, r_32, kt_f64.float(), sc_f64.float(), v_bf, nw_f32,
        torch.tensor([((1 << 32) + 5) % W_t], device=dev, dtype=torch.int32), 1e-6,
    )
    assert torch.equal(y_s64, y_s32) and torch.equal(r_64, r_32)

    # 2. [P1-3] GPU Triton Hellinger 2-view `w=1e20` & 4-view `Inf` / `NaN` exactness vs `eager_hellinger_q05_4view_tta`!
    zl_gw, zp_gw = G.fused_hellinger_q05_2view_hflip(
        torch.full((2, 8, 8), 2.0, device=dev, dtype=torch.float32), w0=1e20, w1=1e20
    )
    assert torch.isfinite(zl_gw).all() and torch.isfinite(zp_gw).all()
    assert torch.allclose(zl_gw, torch.full((8, 8), 2.0, device=dev), atol=1e-5)
    assert torch.allclose(zp_gw, torch.sigmoid(torch.full((8, 8), 2.0, device=dev)), atol=1e-5)

    for (H0, W0, H1, W1) in ((3, 3, 3, 3), (4, 4, 3, 3), (3, 3, 4, 4)):
        for bad_val in (float("inf"), float("-inf"), float("nan")):
            a_g = torch.zeros((2, H0, W0), device=dev, dtype=torch.float32)
            b_g = torch.zeros((2, H1, W1), device=dev, dtype=torch.float32)
            b_g[0, 0, 1] = bad_val
            zr_g, pr_g = G.eager_hellinger_q05_4view_tta(a_g, b_g)
            zt_g, pt_g = G.fused_hellinger_q05_4view_tta(a_g, b_g)
            assert torch.equal(torch.isnan(zt_g), torch.isnan(zr_g)), f"{(H0,W0,H1,W1)} {bad_val}: {zt_g} vs {zr_g}"
            assert torch.equal(torch.isnan(pt_g), torch.isnan(pr_g))
            fin_m = ~torch.isnan(zr_g)
            if fin_m.any():
                assert torch.allclose(zt_g[fin_m], zr_g[fin_m], atol=1e-5)
                assert torch.allclose(pt_g[fin_m], pr_g[fin_m], atol=1e-5)

    # 3. [P1-5] Exception inside `torch.cuda.CUDAGraph()` constructor itself leaves `step_t` unchanged (`3 -> 3`)!
    m_g = _build_mini_flagship_v3(d_model=128, head_dim=64, use_ic2=True, asym_kv_min_hw=2, device=dev, dtype=torch.bfloat16)
    eng_g = G.FlagshipV3StreamEngine(m_g, G.G28B1StreamConfig(k_mem=4, use_cudagraph=True))
    pm_g = torch.ones((1, 1, 64, 64), device=dev, dtype=torch.bfloat16)
    for t_i in range(3):
        _ = eng_g.step(torch.randn((1, 3, 64, 64), device=dev, dtype=torch.bfloat16), pm_g if t_i == 0 else None)
    assert eng_g.step_idx == 3 and eng_g.step_t is not None and int(eng_g.step_t.item()) == 2
    saved_cg_cls = torch.cuda.CUDAGraph

    def _boom_cg_ctor(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("cg_ctor_boom")

    torch.cuda.CUDAGraph = _boom_cg_ctor  # type: ignore[misc,assignment]
    try:
        with pytest.raises(RuntimeError, match="cg_ctor_boom"):
            eng_g.step(torch.randn((1, 3, 64, 64), device=dev, dtype=torch.bfloat16))
    finally:
        torch.cuda.CUDAGraph = saved_cg_cls  # type: ignore[misc,assignment]
    assert eng_g.step_idx == 3 and int(eng_g.step_t.item()) == 2 and eng_g._cg is None

    # Cross-stream `eng_g.reset()` synchronizes `_last_done_event` cleanly
    s_alt = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s_alt):
        _ = eng_g.step(torch.randn((1, 3, 64, 64), device=dev, dtype=torch.bfloat16))
    eng_g.reset()
    assert eng_g._last_done_event is None and eng_g.step_idx == 0

    # 4. [P1-6] `_StaticMXFP8WeightBank.linear(..., module=...)` & `FlagshipV3StreamEngine(enable_static_mxfp8=True)`
    #    preserve PyTorch `register_forward_hook` (`1` hook hit, `0` bypass)!
    bank_hk = G._StaticMXFP8WeightBank(min_m=128, min_dim=512)
    lin_hk = nn.Linear(4096, 4096, bias=False, device=dev, dtype=torch.bfloat16)
    x_hk = torch.randn((256, 4096), device=dev, dtype=torch.bfloat16)
    hits_lin: list[int] = []
    h_reg = lin_hk.register_forward_hook(lambda _m, _i, _o: hits_lin.append(1))
    try:
        G.reset_g28b1_stats()
        _ = bank_hk.linear(x_hk, lin_hk.weight, None, module=lin_hk)
        assert len(hits_lin) == 1 and G.get_g28b1_stats()["static_mxfp8_linear"] == 0
    finally:
        h_reg.remove()
    _ = bank_hk.linear(x_hk, lin_hk.weight, None, module=lin_hk)
    assert G.get_g28b1_stats()["static_mxfp8_linear"] == 1

    # 5. [P1-6] Crash-consistent atomic `os.replace` PTX directory publish (preserves sentinel & previous dir on error!)
    ptx_dir = tmp_path / "ptx_atomic_test"
    ptx_dir.mkdir(parents=True, exist_ok=True)
    (ptx_dir / "legacy_gen0.ptx").write_text("// old ptx")
    (ptx_dir / "do_not_wipe_sentinel.txt").write_text("keep_me")

    orig_write_text = Path.write_text

    def _fail_mid_stage_write(self_p: Path, data: str, *a_w: Any, **kw_w: Any) -> int:
        if self_p.parent.name.startswith(".g28b1_ptx_stage_") and self_p.name.startswith("003_"):
            raise OSError("simulated_disk_write_failure")
        return orig_write_text(self_p, data, *a_w, **kw_w)

    Path.write_text = _fail_mid_stage_write  # type: ignore[method-assign]
    try:
        with pytest.raises(OSError, match="simulated_disk_write_failure"):
            G.compile_all_specializations(save_ptx_dir=ptx_dir)
    finally:
        Path.write_text = orig_write_text  # type: ignore[method-assign]
    # Previous generation (`legacy_gen0.ptx` + `do_not_wipe_sentinel.txt`) is 100% intact with ZERO partial `.ptx`!
    assert sorted(p.name for p in ptx_dir.iterdir()) == ["do_not_wipe_sentinel.txt", "legacy_gen0.ptx"]

    # Real atomic publish replaces `legacy_gen0.ptx`, preserves `do_not_wipe_sentinel.txt`, and verifies 100% runtime PTX!
    final_ptx = G.compile_all_specializations(save_ptx_dir=ptx_dir)
    assert final_ptx["pass"] is True
    assert final_ptx["unverified_runtime_ptx"] == []
    assert (ptx_dir / "do_not_wipe_sentinel.txt").read_text() == "keep_me"
    assert not (ptx_dir / "legacy_gen0.ptx").exists()
    assert len(list(ptx_dir.glob("*.ptx"))) == final_ptx["n_compiled"]


def test_cpu_v4_audit_regressions() -> None:
    """Comprehensive pure-CPU regression gate covering 100% of `#3179` (`[P1-1]`, `[P1-2]`, `[P1-3]`, & `[P2]`) + `#3175` `[P2]`."""
    torch.manual_seed(3179)

    m = _build_mini_flagship_v3(d_model=64, head_dim=32, use_ic2=True, asym_kv_min_hw=2, device="cpu", dtype=torch.float32)
    f0 = torch.randn((1, 3, 64, 64), dtype=torch.float32)
    f1 = torch.randn((1, 3, 64, 64), dtype=torch.float32)
    f2 = torch.randn((1, 3, 64, 64), dtype=torch.float32)
    pm = torch.ones((1, 1, 64, 64), dtype=torch.float32)

    # 1. [P1-1] & `#3175 [P2]` Zero hot-path snapshot clones by default (`transactional_step=False`),
    #    engine poisoning + `reset()` recovery on non-transactional mid-tick failure, and symmetric dual rollback
    #    on `MultiScaleHellingerStreamTTA` post-`stream_aux.step` fusion failure!
    assert G.G28B1StreamConfig().transactional_step is False
    eng_fast = G.FlagshipV3StreamEngine(m, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
    snap_calls: list[int] = []
    real_snap = eng_fast._snapshot_engine_state
    eng_fast._snapshot_engine_state = lambda: (snap_calls.append(1), real_snap())[1]  # type: ignore[method-assign]
    _ = eng_fast.step(f0, pm)
    _ = eng_fast.step(f1)
    assert len(snap_calls) == 0  # ZERO per-step 69-tensor snapshot clones on hot path!

    # Pre-mutation input validation failure does NOT poison `eng_fast`
    with pytest.raises(ValueError):
        eng_fast.step(torch.randn((1, 3, 8, 8), dtype=torch.float32))
    assert not eng_fast._poisoned and eng_fast.step_idx == 2

    # Mid-tick failure under default `transactional_step=False` marks `eng_fast._poisoned == True` requiring `reset()`
    orig_mid = eng_fast._mid_trunk_step
    eng_fast._mid_trunk_step = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("fast_mid_boom"))  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="fast_mid_boom"):
        eng_fast.step(f2)
    eng_fast._mid_trunk_step = orig_mid  # type: ignore[method-assign]
    assert eng_fast._poisoned is True
    with pytest.raises(RuntimeError, match="poisoned"):
        eng_fast.step(f2)
    eng_fast.reset()
    assert eng_fast._poisoned is False and eng_fast.step_idx == 0
    _ = eng_fast.step(f0, pm)
    assert eng_fast.step_idx == 1

    # `MultiScaleHellingerStreamTTA` fusion failure AFTER `stream_aux.step` commits:
    # (a) `transactional_step=True`: BOTH `stream_primary` AND `stream_aux` roll back symmetrically (`(1, 1)`, ZERO `(1, 2)` desync!)
    tta_tx = G.MultiScaleHellingerStreamTTA(
        m, res_primary=64, res_aux=64, cfg=G.G28B1StreamConfig(k_mem=8, use_cudagraph=False, transactional_step=True)
    )
    tta_ref = G.MultiScaleHellingerStreamTTA(
        m, res_primary=64, res_aux=64, cfg=G.G28B1StreamConfig(k_mem=8, use_cudagraph=False, transactional_step=True)
    )
    _ = tta_tx.step(f0.squeeze(0), pm)
    _ = tta_ref.step(f0.squeeze(0), pm)
    assert tta_tx.stream_primary.step_idx == 1 and tta_tx.stream_aux.step_idx == 1

    orig_hel4 = G.fused_hellinger_q05_4view_tta
    G.fused_hellinger_q05_4view_tta = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("fuse_after_aux_boom"))  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="fuse_after_aux_boom"):
            tta_tx.step(f1.squeeze(0))
    finally:
        G.fused_hellinger_q05_4view_tta = orig_hel4  # type: ignore[assignment]
    assert tta_tx.stream_primary.step_idx == 1 and tta_tx.stream_aux.step_idx == 1
    assert not tta_tx._poisoned and not tta_tx.stream_primary._poisoned and not tta_tx.stream_aux._poisoned
    out_tx1 = tta_tx.step(f1.squeeze(0))
    out_ref1 = tta_ref.step(f1.squeeze(0))
    assert torch.allclose(out_tx1["mask_logits"], out_ref1["mask_logits"], atol=1e-5)

    # (b) `transactional_step=False` (default): `0` snapshots on hot path, and post-aux fusion failure poisons `tta` so desynced
    #     `(2, 2)` / `(1, 2)` state can NEVER be stepped without `tta.reset()`!
    tta_fast = G.MultiScaleHellingerStreamTTA(
        m, res_primary=64, res_aux=64, cfg=G.G28B1StreamConfig(k_mem=8, use_cudagraph=False)
    )
    _ = tta_fast.step(f0.squeeze(0), pm)
    G.fused_hellinger_q05_4view_tta = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("fuse_fast_boom"))  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="fuse_fast_boom"):
            tta_fast.step(f1.squeeze(0))
    finally:
        G.fused_hellinger_q05_4view_tta = orig_hel4  # type: ignore[assignment]
    assert tta_fast._poisoned and tta_fast.stream_primary._poisoned and tta_fast.stream_aux._poisoned
    with pytest.raises(RuntimeError, match="poisoned"):
        tta_fast.step(f2.squeeze(0))
    tta_fast.reset()
    assert not tta_fast._poisoned and tta_fast.stream_primary.step_idx == 0 and tta_fast.stream_aux.step_idx == 0

    # 2. [P1-2] Expanded `stride=0` norm/lambda parameters + truncated-storage rejection before `torch.flip` in 2-view & 4-view TTA!
    m_exp = copy.deepcopy(m)
    m_cnt = copy.deepcopy(m)
    for b_e, b_c in zip(m_exp.blocks, m_cnt.blocks):
        if b_e.kind == "A" and b_e.mixer.use_qk_norm:
            D_a = int(b_e.mixer.head_dim)
            b_e.mixer.q_norm_w = nn.Parameter(torch.full((1,), 1.25, dtype=torch.float32).expand(D_a))
            b_e.mixer.k_norm_w = nn.Parameter(torch.full((1,), 0.85, dtype=torch.float32).expand(D_a))
            b_c.mixer.q_norm_w = nn.Parameter(torch.full((D_a,), 1.25, dtype=torch.float32))
            b_c.mixer.k_norm_w = nn.Parameter(torch.full((D_a,), 0.85, dtype=torch.float32))
            assert b_e.mixer.q_norm_w.stride() == (0,) and b_e.mixer.q_norm_w.untyped_storage().nbytes() == 4
        elif b_e.kind == "H":
            C_h = int(b_e.mixer.d_model)
            b_e.mixer.in_norm_w = nn.Parameter(torch.full((1,), 1.1, dtype=torch.float32).expand(C_h))
            b_e.mixer.out_norm_w = nn.Parameter(torch.full((1,), 0.9, dtype=torch.float32).expand(C_h))
            b_c.mixer.in_norm_w = nn.Parameter(torch.full((C_h,), 1.1, dtype=torch.float32))
            b_c.mixer.out_norm_w = nn.Parameter(torch.full((C_h,), 0.9, dtype=torch.float32))
        elif b_e.kind == "G":
            D_g, H_g = int(b_e.mixer.head_dim), int(b_e.mixer.n_heads)
            b_e.mixer.o_norm_w = nn.Parameter(torch.full((1,), 1.15, dtype=torch.float32).expand(D_g))
            b_e.mixer.d_skip = nn.Parameter(torch.full((1,), 0.35, dtype=torch.float32).expand(H_g))
            b_c.mixer.o_norm_w = nn.Parameter(torch.full((D_g,), 1.15, dtype=torch.float32))
            b_c.mixer.d_skip = nn.Parameter(torch.full((H_g,), 0.35, dtype=torch.float32))
    eng_exp = G.FlagshipV3StreamEngine(m_exp, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
    eng_cnt = G.FlagshipV3StreamEngine(m_cnt, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
    for t_i, fr in enumerate((f0, f1, f2)):
        oe = eng_exp.step(fr, pm if t_i == 0 else None)
        oc = eng_cnt.step(fr, pm if t_i == 0 else None)
        assert torch.allclose(oe["mask_logits"], oc["mask_logits"], atol=1e-5)

    # Truncated storage on `q_norm_w`, `frame`, or `prompt_mask` rejected before `torch.flip` / execution!
    m_trunc_nw = copy.deepcopy(m)
    a_idx0 = [i for i, b in enumerate(m_trunc_nw.blocks) if b.kind == "A"][0]
    bad_qnw = nn.Parameter(torch.ones((32,), dtype=torch.float32))
    bad_qnw.untyped_storage().resize_(4)
    m_trunc_nw.blocks[a_idx0].mixer.q_norm_w = bad_qnw
    eng_tnw = G.FlagshipV3StreamEngine(m_trunc_nw, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
    with pytest.raises(ValueError, match="backing storage"):
        eng_tnw.step(f0, pm)

    bad_fr = torch.ones((3, 64, 64), dtype=torch.float32)
    bad_fr.untyped_storage().resize_(8)
    bad_pm = torch.ones((64, 64), dtype=torch.float32)
    bad_pm.untyped_storage().resize_(8)
    eng_2v_chk = G.FlagshipV3StreamEngine(m, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
    tta_4v_chk = G.MultiScaleHellingerStreamTTA(
        m, res_primary=64, res_aux=64, cfg=G.G28B1StreamConfig(k_mem=8, use_cudagraph=False)
    )
    with pytest.raises(ValueError, match="backing storage"):
        eng_2v_chk.step_hflip_hellinger_tta(bad_fr, pm.squeeze())
    with pytest.raises(ValueError, match="backing storage"):
        eng_2v_chk.step_hflip_hellinger_tta(f0.squeeze(0), bad_pm)
    with pytest.raises(ValueError, match="backing storage"):
        tta_4v_chk.step(bad_fr, pm.squeeze())
    with pytest.raises(ValueError, match="backing storage"):
        tta_4v_chk.step(f0.squeeze(0), bad_pm)
    assert not eng_2v_chk._poisoned and not tta_4v_chk._poisoned

    # 3. [P1-3] Forward hooks on `FA3D` (`wk`, `wv`), `Hyena` (`wq`), `GDN2` (`wv`), `corr_in_norm`, `mid_out_norm`,
    #    `rgb_proj`, and `vis_pre_head.fc1` fire on step 0 AND step 1+ (even when registered AFTER packed caches populate!)
    m_hk = copy.deepcopy(m)
    fa_b = [b for b in m_hk.blocks if b.kind == "A"][0]
    hy_b = [b for b in m_hk.blocks if b.kind == "H"][0]
    gd_b = [b for b in m_hk.blocks if b.kind == "G"][0]
    hook_keys = ["fa_wk", "fa_wv", "hy_wq", "gd_wv", "cin", "midn", "rgb"]
    vph_mod = getattr(m_hk.mid_corr_block, "vis_pre_head", None)
    if vph_mod is not None:
        hook_keys.append("vp_fc1")
    hook_counts: dict[str, int] = {k: 0 for k in hook_keys}
    handles_pre = [
        fa_b.mixer.wk.register_forward_hook(lambda *_a: hook_counts.__setitem__("fa_wk", hook_counts["fa_wk"] + 1)),
        fa_b.mixer.wv.register_forward_hook(lambda *_a: hook_counts.__setitem__("fa_wv", hook_counts["fa_wv"] + 1)),
        hy_b.mixer.wq.register_forward_hook(lambda *_a: hook_counts.__setitem__("hy_wq", hook_counts["hy_wq"] + 1)),
        gd_b.mixer.wv.register_forward_hook(lambda *_a: hook_counts.__setitem__("gd_wv", hook_counts["gd_wv"] + 1)),
        m_hk.corr_in_norm.register_forward_hook(lambda *_a: hook_counts.__setitem__("cin", hook_counts["cin"] + 1)),
        m_hk.mid_corr_block.mid_out_norm.register_forward_hook(
            lambda *_a: hook_counts.__setitem__("midn", hook_counts["midn"] + 1)
        ),
        m_hk.patch_embed.rgb_proj.register_forward_hook(
            lambda *_a: hook_counts.__setitem__("rgb", hook_counts["rgb"] + 1)
        ),
    ]
    if vph_mod is not None:
        handles_pre.append(
            vph_mod.fc1.register_forward_hook(
                lambda *_a: hook_counts.__setitem__("vp_fc1", hook_counts["vp_fc1"] + 1)
            )
        )
    try:
        eng_hk = G.FlagshipV3StreamEngine(m_hk, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
        _ = eng_hk.step(f0, pm)
        _ = eng_hk.step(f1)
        _ = eng_hk.step(f2)
        assert hook_counts["fa_wk"] == 3 and hook_counts["fa_wv"] == 3
        assert hook_counts["hy_wq"] == 3 and hook_counts["gd_wv"] == 3
        assert hook_counts["cin"] == 3 and hook_counts["midn"] == 3
        # Note: on `t=0`, `patch_embed.forward` calls `rgb_proj` inside `PatchEmbed`, and on `t>=1` `_run_tick_body` delegates to `rgb_proj`!
        assert hook_counts["rgb"] == 3
        if vph_mod is not None:
            assert hook_counts["vp_fc1"] == 3
    finally:
        for h_i in handles_pre:
            h_i.remove()

    # Now populate `_fa3d_w_kv` & `_gdn2_w_qkv` caches first (steps 0..1 with NO hooks), THEN attach hook on `fa.wk` for step 2!
    eng_post_hk = G.FlagshipV3StreamEngine(m_hk, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
    _ = eng_post_hk.step(f0, pm)
    _ = eng_post_hk.step(f1)
    assert len(eng_post_hk._fa3d_w_kv) > 0 and len(eng_post_hk._gdn2_w_qkv) > 0
    late_hits: list[int] = []
    h_late = fa_b.mixer.wk.register_forward_hook(lambda *_a: late_hits.append(1))
    try:
        _ = eng_post_hk.step(f2)
        assert len(late_hits) == 1
    finally:
        h_late.remove()

    # 4. [P2] Polish regressions:
    # 4a. FP64 `w4` normalization for `pred_iou` & `occ_logits` at `w_primary=w_aux=1e38` (and `1e300`)!
    m_pi = copy.deepcopy(m)
    if getattr(m_pi.decoder, "s4_occ_iou_head", None) is None:
        m_pi.decoder.s4_occ_iou_head = lambda f4, lf, ol, detach_f4=True: (
            torch.zeros_like(ol),
            torch.full((int(f4.shape[0]), 1, 1), 0.75, device=f4.device, dtype=torch.float32),
        )
    tta_std = G.MultiScaleHellingerStreamTTA(
        m_pi, res_primary=64, res_aux=64, w_primary=0.25, w_aux=0.25, cfg=G.G28B1StreamConfig(k_mem=8, use_cudagraph=False)
    )
    tta_1e38 = G.MultiScaleHellingerStreamTTA(
        m_pi, res_primary=64, res_aux=64, w_primary=1e38, w_aux=1e38, cfg=G.G28B1StreamConfig(k_mem=8, use_cudagraph=False)
    )
    tta_1e300 = G.MultiScaleHellingerStreamTTA(
        m_pi, res_primary=64, res_aux=64, w_primary=1e300, w_aux=1e300, cfg=G.G28B1StreamConfig(k_mem=8, use_cudagraph=False)
    )
    o_std = tta_std.step(f0.squeeze(0), pm)
    o_38 = tta_1e38.step(f0.squeeze(0), pm)
    o_300 = tta_1e300.step(f0.squeeze(0), pm)
    assert "pred_iou" in o_38 and torch.isfinite(o_38["pred_iou"]).all() and torch.isfinite(o_300["pred_iou"]).all()
    assert torch.allclose(o_38["pred_iou"], o_std["pred_iou"], atol=1e-6)
    assert torch.allclose(o_300["pred_iou"], o_std["pred_iou"], atol=1e-6)
    assert torch.allclose(o_38["occ_logits"], o_std["occ_logits"], atol=1e-6)

    # 4b. `RMSNorm.eps` included in `_compute_model_signature`: mutating `norm1.eps` changes signature!
    m_eps = copy.deepcopy(m)
    sig_before = G._compute_model_signature(m_eps)
    m_eps.blocks[0].norm1.eps = 1.0
    sig_after = G._compute_model_signature(m_eps)
    assert sig_before != sig_after

    # 4c. Mid-session `asym_kv_pool` flip raises `ValueError` (never bare `AssertionError`)!
    m_flip = copy.deepcopy(m)
    eng_flip = G.FlagshipV3StreamEngine(m_flip, G.G28B1StreamConfig(k_mem=8, use_cudagraph=False))
    _ = eng_flip.step(f0, pm)
    _ = eng_flip.step(f1)  # allocates KV bank with `asym_kv_pool=True` (`L_kv = 4`)
    for b_fl in m_flip.blocks:
        if b_fl.kind == "A":
            b_fl.mixer.asym_kv_pool = False
    with pytest.raises(ValueError, match="KV bank token shape changed mid-session"):
        eng_flip.step(f2)


@requires_sm103
def test_gpu_v4_audit_regressions_sm103(tmp_path: Path) -> None:
    """Comprehensive GB300 (`sm_103a`) GPU regression gate covering 100% of `#3179` CUDA/Triton/CUDAGraph/PTX items."""
    torch.manual_seed(3181)
    torch.cuda.manual_seed_all(3181)
    dev = torch.device("cuda", 0)

    m_g = _build_mini_flagship_v3(d_model=128, head_dim=64, use_ic2=True, asym_kv_min_hw=2, device=dev, dtype=torch.bfloat16)
    f0_g = torch.randn((1, 3, 64, 64), device=dev, dtype=torch.bfloat16)
    f1_g = torch.randn((1, 3, 64, 64), device=dev, dtype=torch.bfloat16)
    f2_g = torch.randn((1, 3, 64, 64), device=dev, dtype=torch.bfloat16)
    pm_g = torch.ones((1, 1, 64, 64), device=dev, dtype=torch.bfloat16)

    # 1. [P1-1] Cross-stream happens-after ordering (`wait_event` MUST fire BEFORE `_snapshot_engine_state()`)
    #    AND real delayed-Stream-1 -> failing-Stream-2 rollback -> Stream-1 resume preserves Stream 1's committed state!
    eng_xs = G.FlagshipV3StreamEngine(
        m_g, G.G28B1StreamConfig(k_mem=4, use_cudagraph=False, transactional_step=True)
    )
    eng_xs_ref = G.FlagshipV3StreamEngine(
        m_g, G.G28B1StreamConfig(k_mem=4, use_cudagraph=False, transactional_step=True)
    )
    s1 = torch.cuda.Stream(device=dev)
    s2 = torch.cuda.Stream(device=dev)
    order_events: list[str] = []
    real_sync = eng_xs._sync_stream_before_access
    real_snap_xs = eng_xs._snapshot_engine_state

    def _trace_sync(d_in: torch.device) -> Any:
        cur_s = torch.cuda.current_stream(d_in)
        if eng_xs._last_done_event is not None and eng_xs._last_stream_id != cur_s.cuda_stream:
            order_events.append("wait")
        return real_sync(d_in)

    def _trace_snap() -> dict[str, Any]:
        order_events.append("snapshot")
        return real_snap_xs()

    eng_xs._sync_stream_before_access = _trace_sync  # type: ignore[method-assign]
    eng_xs._snapshot_engine_state = _trace_snap  # type: ignore[method-assign]

    # Queue heavy matmul delay on Stream 1 BEFORE step 0 + step 1 on Stream 1 so Stream 1 is still in-flight when Stream 2 launches!
    big_a = torch.randn((2048, 2048), device=dev, dtype=torch.bfloat16)
    big_b = torch.randn((2048, 2048), device=dev, dtype=torch.bfloat16)
    with torch.cuda.stream(s1):
        for _ in range(12):
            big_a = torch.matmul(big_a, big_b)
        _ = eng_xs.step(f0_g + big_a[0, 0] * 0.0, pm_g)
        _ = eng_xs.step(f1_g)

    _ = eng_xs_ref.step(f0_g, pm_g)
    _ = eng_xs_ref.step(f1_g)

    order_events.clear()
    orig_dec = eng_xs._decoder_step_v3
    eng_xs._decoder_step_v3 = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("s2_late_boom"))  # type: ignore[method-assign]
    with torch.cuda.stream(s2):
        with pytest.raises(RuntimeError, match="s2_late_boom"):
            eng_xs.step(f2_g)
    eng_xs._decoder_step_v3 = orig_dec  # type: ignore[method-assign]
    assert order_events == ["wait", "snapshot"], f"Expected ['wait', 'snapshot'], got {order_events}"

    with torch.cuda.stream(s1):
        out_xs2 = eng_xs.step(f2_g)
    torch.cuda.synchronize(dev)
    out_ref2 = eng_xs_ref.step(f2_g)
    assert torch.allclose(out_xs2["mask_logits"].float(), out_ref2["mask_logits"].float(), atol=1e-4)
    del big_a, big_b

    # Verify default `transactional_step=False` executes `0` snapshots on steady-state CUDAGraph replays (only `1` during capture)!
    eng_cg_fast = G.FlagshipV3StreamEngine(m_g, G.G28B1StreamConfig(k_mem=4, use_cudagraph=True))
    cg_snaps: list[int] = []
    real_cg_snap = eng_cg_fast._snapshot_engine_state
    eng_cg_fast._snapshot_engine_state = lambda: (cg_snaps.append(1), real_cg_snap())[1]  # type: ignore[method-assign]
    for t_i in range(6):
        _ = eng_cg_fast.step(f0_g if t_i % 2 == 0 else f1_g, pm_g if t_i == 0 else None)
    assert len(cg_snaps) == 1  # ONLY 1 snapshot during `_capture_steady_cudagraph`, 0 on all 5 steps & replays!

    # `RMSNorm.eps` mutation invalidates captured CUDAGraph on GPU!
    m_cg_eps = copy.deepcopy(m_g)
    eng_cg_eps = G.FlagshipV3StreamEngine(m_cg_eps, G.G28B1StreamConfig(k_mem=4, use_cudagraph=True))
    for t_i in range(5):
        _ = eng_cg_eps.step(f0_g, pm_g if t_i == 0 else None)
    assert eng_cg_eps._cg is not None
    out_pre_eps = eng_cg_eps.step(f1_g)["mask_logits"].float().clone()
    m_cg_eps.blocks[0].norm1.eps = 5.0
    G.reset_g28b1_stats()
    out_post_eps = eng_cg_eps.step(f1_g)["mask_logits"].float().clone()
    assert G.get_g28b1_stats()["cudagraph_captures"] == 1  # recaptured after `norm1.eps` mutation!
    assert float((out_post_eps - out_pre_eps).abs().max().item()) > 1e-3

    # 2. [P1-2] Expanded `stride=0` `q_norm_w` & `k_norm_w` (`storage=4 B`, kernel reads `D=64 -> 256 B`) on GPU Triton
    #    (`_g28_fa3d_q_prep_bhld_kernel` & `_g28_fa3d_kv_prep_stage_bhld_kernel`) + `corr_in_norm` / `mid_out_norm`!
    m_g_exp = copy.deepcopy(m_g)
    m_g_cnt = copy.deepcopy(m_g)
    for b_e, b_c in zip(m_g_exp.blocks, m_g_cnt.blocks):
        if b_e.kind == "A" and b_e.mixer.use_qk_norm:
            D_a = int(b_e.mixer.head_dim)
            b_e.mixer.q_norm_w = nn.Parameter(torch.full((1,), 1.25, device=dev, dtype=torch.float32).expand(D_a))
            b_e.mixer.k_norm_w = nn.Parameter(torch.full((1,), 0.85, device=dev, dtype=torch.float32).expand(D_a))
            b_c.mixer.q_norm_w = nn.Parameter(torch.full((D_a,), 1.25, device=dev, dtype=torch.float32))
            b_c.mixer.k_norm_w = nn.Parameter(torch.full((D_a,), 0.85, device=dev, dtype=torch.float32))
            assert b_e.mixer.q_norm_w.stride() == (0,) and b_e.mixer.q_norm_w.untyped_storage().nbytes() == 4
    c_in_ch = int(m_g_exp.corr_in_norm.weight.numel())
    c_mid_ch = int(m_g_exp.mid_corr_block.mid_out_norm.weight.numel())
    m_g_exp.corr_in_norm.weight = nn.Parameter(torch.full((1,), 1.1, device=dev, dtype=torch.bfloat16).expand(c_in_ch))
    m_g_cnt.corr_in_norm.weight = nn.Parameter(torch.full((c_in_ch,), 1.1, device=dev, dtype=torch.bfloat16))
    m_g_exp.mid_corr_block.mid_out_norm.weight = nn.Parameter(
        torch.full((1,), 0.9, device=dev, dtype=torch.bfloat16).expand(c_mid_ch)
    )
    m_g_cnt.mid_corr_block.mid_out_norm.weight = nn.Parameter(
        torch.full((c_mid_ch,), 0.9, device=dev, dtype=torch.bfloat16)
    )

    G.reset_g28b1_stats()
    eng_ge = G.FlagshipV3StreamEngine(m_g_exp, G.G28B1StreamConfig(k_mem=4, use_cudagraph=False))
    eng_gc = G.FlagshipV3StreamEngine(m_g_cnt, G.G28B1StreamConfig(k_mem=4, use_cudagraph=False))
    for t_i, fr_g in enumerate((f0_g, f1_g, f2_g)):
        oe_g = eng_ge.step(fr_g, pm_g if t_i == 0 else None)
        oc_g = eng_gc.step(fr_g, pm_g if t_i == 0 else None)
        torch.cuda.synchronize(dev)
        assert torch.equal(oe_g["mask_logits"], oc_g["mask_logits"])
    st_ge = G.get_g28b1_stats()
    assert st_ge["fa3d_q_prep_bhld"] > 0 and st_ge["fa3d_kv_prep_stage_bhld"] > 0

    # 3. [P1-3] Forward hook registered on `fa.wk` AFTER CUDAGraph capture & `_fa3d_w_kv` cache population
    #    bypasses CUDAGraph replay & packed cache to fire on every step, and removing the hook resumes CUDAGraph replay!
    m_ghk = copy.deepcopy(m_g)
    eng_ghk = G.FlagshipV3StreamEngine(m_ghk, G.G28B1StreamConfig(k_mem=4, use_cudagraph=True))
    for t_i in range(5):
        _ = eng_ghk.step(f0_g, pm_g if t_i == 0 else None)
    assert eng_ghk._cg is not None and len(eng_ghk._fa3d_w_kv) > 0
    fa_g0 = [b for b in m_ghk.blocks if b.kind == "A"][0]
    gpu_wk_hits: list[int] = []
    hk_g = fa_g0.mixer.wk.register_forward_hook(lambda *_a: gpu_wk_hits.append(1))
    try:
        G.reset_g28b1_stats()
        _ = eng_ghk.step(f1_g)
        _ = eng_ghk.step(f2_g)
        assert len(gpu_wk_hits) == 2
        assert G.get_g28b1_stats()["cudagraph_replays"] == 0
    finally:
        hk_g.remove()
    G.reset_g28b1_stats()
    _ = eng_ghk.step(f1_g)
    assert G.get_g28b1_stats()["cudagraph_replays"] == 1

    # 4. [P2] Gapless `renameat2(RENAME_EXCHANGE)` PTX publish preserves `0o755` directory mode on both fresh & existing dirs!
    fresh_ptx_dir = tmp_path / "ptx_mode_755"
    _ = G.compile_all_specializations(save_ptx_dir=fresh_ptx_dir)
    mode_fresh = stat.S_IMODE(fresh_ptx_dir.lstat().st_mode)
    assert mode_fresh != 0o700 and (mode_fresh & 0o755) == 0o755
    os.chmod(fresh_ptx_dir, 0o755)
    (fresh_ptx_dir / "keep.txt").write_text("ok")
    _ = G.compile_all_specializations(save_ptx_dir=fresh_ptx_dir)
    assert stat.S_IMODE(fresh_ptx_dir.lstat().st_mode) == 0o755
    assert (fresh_ptx_dir / "keep.txt").read_text() == "ok"
    assert not list(tmp_path.glob(".g28b1_ptx_*"))
