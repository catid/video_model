#!/usr/bin/env python3
"""CPU + GB300 (`sm_103a`) pytest suite for Wave `G28-B2`:
`128M O(1)` Lossless Pure-BF16 Streaming (`G28B2SlimB128MStreamEngine` / `G28B2FastPhase7Streamer`)
+ Full Static CUDA-Graph Propagator Contract (`G28B2StaticPropagatorGraphEngine`).

Covers:
  1. Repo hygiene, `TOUCHED` SHA-256 manifest, AST cleanroom scan (`0` forbidden imports, `0` `Tensor.scatter_`,
     `0` hardcoded OS-tmp inductor paths), `0` edits in `b300_400m_scratch/` or outside the Muon pair in `hyena_attn_128m/`, and `0` `.pyc`.
  2. Primitive math & edge-case invariants (`g28b2_rmsnorm`, `g28b2_relu2` incl. IEEE-754 NaN propagation,
     `compute_fg_conf_quality_g28b2` NaN-safe foreground isolation (`P7:74`), `g28b2_hyena_t1_pre_fft`/`post_fft`
     `T=22` wrap-around + large `int64` `step_t`, `g28b2_mf_bank_stream_t1`, `ZeroTensor`, `_neg_view`, negative-stride,
     non-contiguous views, and `is_inference()` tensors).
  3. Multi-frame `T=10` wrap-around (`K_mem=4`, `B=2`) exact FP32 causal parity vs `Phase7OnlineStreamer` across all 5
     `kv_policy` modes (`two_timescale`, `quality`, `spread`, `fifo`, `recent_fifo`), both `asym_kv_mode` settings
     (`match_causal_full` & `pool_t_gt_0`), all 3 API conventions (`reset(f0, pm)`, `reset(pm)` + `step(f0, pm)`,
     `run_clip`), and persistent `reset()` across consecutive clips.
  4. `sweep3` §4 `t=17` long-occlusion (`conf_1=0.94`) counterexample verifying `mf_num_mature > 0` protects high-conf
     early unoccluded frames against distraction-ring overwrites.
  5. Strict `0.0` future-frame leakage, `B=2` vs `2x B=1` batch isolation under divergent occlusions, input validation
     guards (`C=1` RGB broadcast rejection, mid-stream resize rejection, `train()` rejection, post-`close()` rejection,
     dirty-weight cache invalidation), and `0` parameter/model reference leaks after `close()`.
  6. All 10 Walnut `seq=36` Astra-6.3 T3 CUDA-Graph catches on read-only `hyena_attn_128m` (`Base`, `MemV2`, `MS8Corr`
     across `fifo`, `spread`, `quality` x `mem_update_stride in {1, 2}` x unseen `K` slots + late prompts + persistent
     `reset()` + `0` parameter retention after `close()`).
  7. GB300 (`sm_103a`) kernel parity + PTX hardware gate (`0/0/0 B` spills under `-O3` & `RA2`, `<= 99 KiB` SMEM,
     `0` atomics, `0` `div64`, `0` divergent barriers, AND **`mf_bank_max_regs <= 128`**!).
  8. GB300 (`sm_103a`) real `129.0M` `SlimB+IC2-128M + QM-K2` Pure-BF16 CUDAGraph rollout (`0.0` CG-vs-eager diff,
     close parity vs `Phase7OnlineStreamer`, persistent `reset()` preserving `id(eng._cg)` with `0` extra captures,
     `0 B` post-capture memory drift, cross-stream `torch.cuda.Stream` safety, and `G28B2StaticPropagatorGraphEngine`
     live `CUDAGraph` capture/replay across `Base`, `MemV2`, and `MS8Corr`).
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import gc
import importlib.util
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Any
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
if importlib.util.find_spec("gb300_speedup_lab") is None and str(_REPO) not in sys.path:
    sys.path.append(str(_REPO))
if importlib.util.find_spec("second_opt") is None:
    sys.path.append(str(_REPO.parent / "cache/walnut_pr2k_src/src"))

from second_opt.vos.models import VOSModelConfig, build_vos_model  # noqa: E402
from gb300_speedup_lab.alf_128m.alf_module import SLIMB_IC2_128M_BASE_PRESET  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab import g28_128m_o1_stream_sm103 as G  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab.alf_and_query_mask_dropin import (  # noqa: E402
    make_walnut_h4k4_qm_k2_config,
    patch_walnut_h4k4_query_mask_k2,
)
from gb300_speedup_lab.walnut_h4k4_lab.phase7_128m_online_distill import (  # noqa: E402
    Phase7OnlineStreamer,
    Phase7StreamConfig,
    build_phase7_student_128m,
)

def _interpreter_env():
    return dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join(sys.path))


FORBIDDEN_IMPORTS = frozenset({
    "subquadratic_ops" + "_torch",
    "tvm" + "_ffi",
    "wa" + "rp",
    "qua" + "ck",
    "sa" + "m3",
})
BAD_TMP_INDUCTOR = "/" + "tmp" + "/torchinductor"

_HAS_SM103 = bool(torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (10, 3))
requires_sm103 = pytest.mark.skipif(not _HAS_SM103, reason="Requires NVIDIA GB300 sm_103a GPU")

_PTX_SCRATCH = Path(
    os.environ.get("G28B2_PTX_SCRATCH", "/home/catid/gb300_runs/alf_128m/cache/tmp_g28b2/pytest_ptx")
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


def _build_mini_slimb_128m_qm(
    *,
    d_model: int = 128,
    head_dim: int = 32,
    asym_kv_min_hw: int = 2,
    with_qm: bool = True,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> nn.Module:
    """Compact `SlimB+IC2-128M + QM-K2` student exercising every `CorrHyena4DV3` + `SimpleFPNSkipDecoderV2` + `QM-K2` path."""
    torch.manual_seed(17)
    cfg_fields = {f.name for f in dataclasses.fields(VOSModelConfig)}
    kw: dict[str, Any] = {
        "d_model": d_model,
        "d_ff": int(round(d_model * 2.5)),
        "head_dim": head_dim,
        "kernel_groups": max(4, d_model // 8),
        "decoder_dim": 64,
        "corr_feat_dim": 32,
        "corr_out_dim": 32,
        "corr_mid_dim": 32,
        "corr_mid_out_dim": 32,
        "mf_bank_dim": 32,
        "num_registers": 0,
        "delta_num_anchors": 0,
        "asym_kv_pool": True,
        "asym_kv_min_hw": asym_kv_min_hw,
        "use_iter_corr_2pass": True,
        "use_fast_ic2": True,
        "use_dual_path_s4": True,
        "causal_temporal": True,
        "spatial_temporal_mode": "2d_plus_1d_causal",
        "use_value_resid": True,
        "mid_requery_idx": 3,
        "tap_indices": (3, 7),
    }
    m = build_vos_model(SLIMB_IC2_128M_BASE_PRESET, **{k: v for k, v in kw.items() if k in cfg_fields})
    for blk in m.blocks:
        if getattr(blk, "v_resid_logit", None) is not None:
            blk.v_resid_logit.data.copy_(
                torch.linspace(-1.5, 1.25, blk.v_resid_logit.numel(), dtype=blk.v_resid_logit.dtype)
            )
    if with_qm:
        qcfg = make_walnut_h4k4_qm_k2_config(
            num_queries=8,
            n_fg=4,
            d_q=64,
            num_heads=4,
            loop_k=2,
        )
        patch_walnut_h4k4_query_mask_k2(m, qcfg, iter1_aux=True, strict_pattern=False)
        for p in m.qm_refiner.parameters():
            if float(p.detach().abs().max()) == 0.0:
                p.data.normal_(0.0, 0.02)
    return m.to(device=device, dtype=dtype).eval()


# =============================================================================
# 1. Pure-CPU Hygiene, Primitives, Wrap-Around Parity, & Static Propagator Tests
# =============================================================================


def test_repo_hygiene_and_cleanroom_imports() -> None:
    shas = G.files_sha256()
    assert len(G.TOUCHED) == 2
    for rel in G.TOUCHED:
        p = _LAB / rel
        assert p.exists(), f"Missing touched file {p}"
        assert rel in shas and len(shas[rel]) == 64

    for rel in G.TOUCHED:
        src = (_LAB / rel).read_text(encoding="utf-8")
        assert BAD_TMP_INDUCTOR not in src, f"Hardcoded tmp inductor path found in {rel}"
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_IMPORTS, f"Forbidden import {alias.name} in {rel}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in FORBIDDEN_IMPORTS, f"Forbidden import {node.module} in {rel}"
            elif rel == "g28_128m_o1_stream_sm103.py" and isinstance(node, ast.Attribute):
                assert node.attr != "scatter_", "Zero Tensor.scatter_ policy violated in g28_128m_o1_stream_sm103.py!"

    pycs = list(_LAB.rglob("*.pyc"))
    assert pycs == [], f"Unexpected .pyc bytecode files in lab: {pycs}"

    diff = subprocess.check_output(["git", "-C", str(_REPO), "diff", "--name-only", "HEAD"], text=True).splitlines()
    for path_s in diff:
        assert not path_s.startswith("b300_400m_scratch/"), f"Forbidden edit in b300_400m_scratch: {path_s}"
        if path_s.startswith("hyena_attn_128m/"):
            assert path_s in {"hyena_attn_128m/src/optim/muon.py", "hyena_attn_128m/tests/test_muon.py"}

    # Verify sys.path hygiene (`#3239 P3` / `[P2-5]`): importing G28-B2 never prepends `b300_400m_scratch/src` ahead of caller PYTHONPATH!
    fv3_src = Path("/home/catid/gb300_runs/alf_128m/walnut_fv3_src")
    if fv3_src.is_dir():
        env_sub = dict(os.environ)
        env_sub["PYTHONDONTWRITEBYTECODE"] = "1"
        env_sub["CUDA_VISIBLE_DEVICES"] = ""
        env_sub["PYTHONPATH"] = f"{fv3_src}:{_REPO}"
        out_sub = subprocess.check_output(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import second_opt, gb300_speedup_lab.walnut_h4k4_lab.g28_128m_o1_stream_sm103 as G; "
                    "print(second_opt.__file__)"
                ),
            ],
            env=env_sub,
            text=True,
        ).strip()
        assert str(fv3_src) in out_sub, f"G28-B2 hijacked explicit PYTHONPATH second_opt: {out_sub}"


def test_cpu_primitives_and_edge_cases() -> None:
    torch.manual_seed(2026)

    # 1. RMSNorm & ReLU^2: views, negative stride, _neg_view, ZeroTensor, is_inference, 0-size, NaN propagation
    x = torch.randn(5, 7, 64, dtype=torch.float32)
    w = torch.randn(64, dtype=torch.float32)
    ref_rn = (x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)) * w
    assert torch.allclose(G.g28b2_rmsnorm(x, w, 1e-6), ref_rn, atol=1e-6)
    x_nc = x.transpose(0, 1)
    assert torch.allclose(G.g28b2_rmsnorm(x_nc, torch.flip(w, dims=[0]), 1e-6), (x_nc * torch.rsqrt(x_nc.pow(2).mean(-1, keepdim=True) + 1e-6)) * torch.flip(w, dims=[0]), atol=1e-6)
    assert G.g28b2_rmsnorm(torch.empty(0, 64), w).shape == (0, 64)

    x_zt = torch._efficientzerotensor((4, 64), dtype=torch.float32)
    assert float(G.g28b2_rmsnorm(x_zt, w).abs().max()) == 0.0
    assert float(G.g28b2_relu2(x_zt).abs().max()) == 0.0

    x_nv = torch._neg_view(x)
    assert torch.allclose(G.g28b2_relu2(x_nv), F.relu(-x).square(), atol=1e-6)
    x_nan = torch.tensor([-2.0, 0.0, 3.0, float("nan")], dtype=torch.float32)
    y_nan = G.g28b2_relu2(x_nan)
    assert torch.equal(y_nan[:3], torch.tensor([0.0, 0.0, 9.0]))
    assert bool(torch.isnan(y_nan[3]))

    with torch.inference_mode():
        x_inf = torch.randn(3, 64)
        w_inf = torch.ones(64)
    assert x_inf.is_inference()
    assert torch.isfinite(G.g28b2_rmsnorm(x_inf, w_inf)).all()
    assert torch.isfinite(G.g28b2_relu2(x_inf)).all()

    # 2. NaN-safe foreground quality (`P7:74` closure): finite inputs bit-exact; NaN outside FG -> finite quality!
    p_fin = torch.sigmoid(torch.randn(2, 3, 16, 16))
    den_ref = (p_fin > 0.5).float().sum(dim=(-2, -1)).clamp_min(1.0)
    num_ref = torch.where(p_fin > 0.5, p_fin, torch.zeros_like(p_fin)).sum(dim=(-2, -1))
    q_ref = (num_ref / den_ref).clamp(0.0, 1.0)
    assert torch.equal(G.compute_fg_conf_quality_g28b2(p_fin), q_ref)

    p_adv = p_fin.clone()
    p_adv[0, 0, 0, 0] = float("nan")  # background / poisoned pixel
    p_adv[1, 2, :, :] = 0.1           # empty foreground (< 0.5 everywhere)
    p_adv[1, 2, 3, 4] = float("nan")
    q_adv = G.compute_fg_conf_quality_g28b2(p_adv)
    assert torch.isfinite(q_adv).all()
    assert bool(((q_adv >= 0.0) & (q_adv <= 1.0)).all())

    ml_adv = torch.randn(2, 1, 1, 32, 32)
    ml_adv[0, 0, 0, 0, 0] = float("nan")
    occ_adv = torch.tensor([[[[1.5]]], [[[-0.5]]]])
    pa_t = torch.tensor([120.0, 0.0])
    fq = G.g28b2_frame_quality(ml_adv, occ_adv, prompt_area=pa_t)
    assert fq.shape == (2,) and torch.isfinite(fq).all() and bool(((fq >= 0.0) & (fq <= 1.0)).all())

    # 3. Hyena T=1 Pre-FFT & Post-FFT T=22 wrap-around + large int64 step_t congruence
    B, Hp, Wp, C, W_t = 2, 4, 5, 64, 8
    C3 = 3 * C
    ring_pre = torch.zeros(2, B, Hp, Wp, C3)
    ring_post = torch.zeros(W_t, B * Hp * Wp, C)
    w2d = torch.randn(9, C3) * 0.1
    b2d = torch.randn(C3) * 0.05
    wt = torch.randn(3, C3) * 0.1
    bt = torch.randn(C3) * 0.05
    in_nw = torch.ones(C)
    out_nw = torch.ones(C)
    kt_exp = torch.randn(C, W_t) * 0.1
    kt_table = torch.empty(W_t, W_t, C)
    ar = torch.arange(W_t)
    for h_i in range(W_t):
        kt_table[h_i] = kt_exp[:, (h_i - ar) % W_t].transpose(0, 1)
    sc_t = torch.randn(C) * 0.05

    qkv_hist: list[torch.Tensor] = []
    h_hist: list[torch.Tensor] = []
    for t in range(20):
        qkv_t = torch.randn(B, Hp, Wp, C3)
        qkv_hist.append(qkv_t)
        # Large int64 step congruent mod lcm(2, W_t=8) to t!
        big_step = torch.tensor([(1 << 40) + t], dtype=torch.int64)
        z_out, v_out = G.g28b2_hyena_t1_pre_fft(qkv_t, ring_pre, w2d, b2d, wt, bt, in_nw, big_step, 1e-6)
        assert z_out.shape == (B, C, 1, Hp, Wp) and v_out.shape == (B * Hp * Wp, C)
        assert torch.isfinite(z_out).all() and torch.isfinite(v_out).all()

        h_t = z_out * 0.5
        h_hist.append(h_t.squeeze(2).permute(0, 2, 3, 1).reshape(B * Hp * Wp, C))
        y_out = G.g28b2_hyena_t1_post_fft(h_t, ring_post, kt_table, sc_t, v_out, out_nw, big_step, 1e-6)
        # Verify causal 1D depthwise temporal sum against explicit lag window
        acc_ref = h_hist[-1] * sc_t
        for lag in range(min(W_t, len(h_hist))):
            acc_ref = acc_ref + h_hist[-1 - lag] * kt_exp[:, lag]
        y_ref = G.g28b2_rmsnorm(acc_ref * torch.sigmoid(v_out), out_nw, 1e-6)
        assert torch.allclose(y_out, y_ref, atol=1e-5)

    # 4. MFBank T=1 empty-FG / all-BG safety
    q_mf = F.normalize(torch.randn(2, 24, 32), dim=-1)
    k_mf = F.normalize(torch.randn(2, 5, 24, 32), dim=-1)
    m_mf = torch.zeros(2, 5, 24, 2)  # 100% empty foreground across all slots -> 0 NaN!
    tp_mf = torch.tensor([1, 2], dtype=torch.int32)
    tb_mf = torch.tensor([4, 0], dtype=torch.int32)
    wp_mf = torch.tensor([0.81, 0.64], dtype=torch.float32)
    wb_mf = torch.tensor([0.95, 0.90], dtype=torch.float32)
    sc_mf = torch.tensor([12.0])
    zd_mf = torch.tensor([1.5])
    pm_mf = torch.full((2, 24), 0.25)
    d_mf = G.g28b2_mf_bank_stream_t1(q_mf, k_mf, m_mf, tp_mf, tb_mf, wp_mf, wb_mf, sc_mf, zd_mf, pm_mf)
    assert d_mf.shape == (2, 24, 38) and torch.isfinite(d_mf).all()


@pytest.mark.parametrize("kv_policy", ["two_timescale", "quality", "spread", "fifo", "recent_fifo"])
def test_cpu_slimb_128m_wraparound_parity_all_policies(kv_policy: str) -> None:
    m = _build_mini_slimb_128m_qm(d_model=96, head_dim=32, asym_kv_min_hw=2, with_qm=True)
    torch.manual_seed(33)
    B, T, H, W = 2, 9, 64, 64
    frames = torch.randn(B, T, 3, H, W)
    pm = (torch.rand(B, 1, H, W) > 0.55).float()

    ref_cfg = Phase7StreamConfig(
        k_mem=4,
        kv_policy=kv_policy,
        use_qm=True,
        cuda_graph=False,
        compile_qm=False,
        use_nvsubq_fft=False,
    )
    ref = Phase7OnlineStreamer(m, ref_cfg)
    ref_outs = [ref.reset(frames[:, 0], pm)]
    for t in range(1, T):
        ref_outs.append(ref.step(frames[:, t], frame_idx=t))

    cfg = G.G28B2StreamConfig(
        k_mem=4,
        kv_policy=kv_policy,
        use_qm=True,
        cuda_graph=False,
        compile_regions=False,
        use_nvsubq_fft=False,
        mf_num_mature=0,              # exact match to Phase7OnlineStreamer's 0-mature MFBank!
        asym_kv_mode="match_causal_full",
    )
    with G.G28B2FastPhase7Streamer(m, cfg) as eng:
        # Pass 1: Phase7OnlineStreamer-style reset(f0, pm)
        outs1 = [eng.reset(frames[:, 0], pm)]
        for t in range(1, T):
            outs1.append(eng.step(frames[:, t], frame_idx=t))

        for t in range(T):
            o_g, o_r = outs1[t], ref_outs[t]
            assert o_g is not None
            assert (o_g["mask_logits"] - o_r["mask_logits"]).abs().max().item() < 1e-5
            assert (o_g["occ_logits"] - o_r["occ_logits"]).abs().max().item() < 1e-5
            assert (o_g["qm_coarse_logits"] - o_r["qm_coarse_logits"]).abs().max().item() < 1e-5
            assert (o_g["info"]["q_score"] - o_r["info"]["q_score"]).abs().max().item() < 5e-5
            ms_g, ms_r = o_g["info"]["mem_steps"], o_r["info"]["mem_steps"]
            if ms_r is None:
                assert ms_g is None
            else:
                assert ms_g is not None and ms_g.dtype == torch.int64 and torch.equal(ms_g, ms_r.to(torch.int64))

        # Pass 2: Persistent reset() + G28-B1-style reset(pm) -> step(f0, pm) -> must match Pass 1 bitwise 0.0!
        assert eng.reset(pm) is None
        outs2 = [eng.step(frames[:, 0], pm, frame_idx=0)]
        for t in range(1, T):
            outs2.append(eng.step(frames[:, t], frame_idx=t))
        for t in range(T):
            assert torch.equal(outs1[t]["mask_logits"], outs2[t]["mask_logits"])
            ms1, ms2 = outs1[t]["info"]["mem_steps"], outs2[t]["info"]["mem_steps"]
            assert (ms1 is None and ms2 is None) or (ms1 is not None and ms2 is not None and torch.equal(ms1, ms2))

        # Pass 3: run_clip convenience helper -> must match Pass 1 bitwise 0.0!
        clip_out = eng.run_clip(frames, pm)
        cat1 = torch.cat([o["mask_logits"] for o in outs1], dim=1)
        assert torch.equal(clip_out["mask_logits"], cat1)
        sb = eng.state_breakdown()
        assert sb["total_bytes"] > 0 and sb["fa3d_kv"] > 0 and sb["hyena"] > 0


def test_cpu_asym_kv_pool_t_gt_0_and_mfbank_mature_long_occlusion() -> None:
    m = _build_mini_slimb_128m_qm(d_model=96, head_dim=32, asym_kv_min_hw=2, with_qm=True)
    torch.manual_seed(77)
    B, T, H, W = 1, 14, 64, 64
    frames = torch.randn(B, T, 3, H, W)
    pm = torch.zeros(B, 1, H, W)
    pm[:, :, 16:48, 16:48] = 1.0

    # 1. `asym_kv_mode="pool_t_gt_0"` exercises 2x2 AsymKV token compression (`N/4` KV slots for `t > 0`)
    cfg_pool = G.G28B2StreamConfig(
        k_mem=5,
        kv_policy="two_timescale",
        asym_kv_mode="pool_t_gt_0",
        mf_num_mature=2,
        cuda_graph=False,
        compile_regions=False,
    )
    with G.G28B2SlimB128MStreamEngine(m, cfg_pool) as eng:
        out = eng.run_clip(frames, pm)
        assert torch.isfinite(out["mask_logits"]).all()
        first_bank = eng.kv_banks[m.first_a_idx]
        # Hp=Wp=4 -> L0=16 full-res anchor + (cap_dyn=3 + 1 staging)*L=4 pooled tokens = 32 (vs 5*16 = 80 unpooled!)
        assert first_bank.L == 4 and first_bank.L0 == 16
        assert int(first_bank.buf_k.shape[2]) == 16 + 4 * 4

    # 2. Direct `sweep3` §4 long-occlusion counterexample on MFBank mature tier:
    # t=1 has high confidence 0.94; t=2..12 have low/moderate confidence 0.35 (occluded distractions).
    # With mf_num_mature=0 and recent_cap=4 (3 recent ring slots), t=1 is overwritten by t=4!
    # With mf_num_mature=2 (min_conf=0.55), t=1 is promoted into mature slot and survives all 12 distractions!
    for num_mat, expect_t1_kept in ((0, False), (2, True)):
        cfg_m = G.G28B2StreamConfig(
            k_mem=6,
            mf_recent_cap=4,       # slot 0 prompt + 3 recent ring slots
            mf_num_mature=num_mat,
            cuda_graph=False,
            compile_regions=False,
        )
        with G.G28B2SlimB128MStreamEngine(m, cfg_m) as eng, torch.inference_mode():
            eng.reset(frames[:, 0], pm)
            assert eng.mf_state is not None
            st = eng.mf_state
            # Simulate t=1 clear unoccluded frame (conf=0.94) followed by t=2..10 occluded distractions (conf=0.35)
            phi_dummy = F.normalize(torch.randn(1, 16, 32), dim=-1)
            m_dummy = torch.full((1, 16, 2), 0.5)
            for step_i in range(1, 11):
                c_val = 0.94 if step_i == 1 else 0.35
                c_t = torch.tensor([c_val], dtype=torch.float32)
                assert eng.step_t is not None
                eng.step_t.fill_(step_i)
                # Recent ring slot update
                r_cap = st.recent_dyn_cap
                r_slot = 1 + ((eng.step_t - 1) % r_cap)
                eng._mf_slot_copy_inplace(st, r_slot, phi_dummy, m_dummy, per_batch=False)
                r_mask = torch.arange(st.cand_slots).unsqueeze(0) == r_slot.unsqueeze(1)
                st.conf_bank.copy_(torch.where(r_mask, c_t.unsqueeze(1), st.conf_bank))
                st.step_bank.copy_(torch.where(r_mask, eng.step_t.to(torch.int64).unsqueeze(1), st.step_bank))
                if st.num_mature > 0:
                    m_s = 1 + st.recent_dyn_cap
                    m_e = m_s + st.num_mature
                    m_steps = st.step_bank[:, m_s:m_e]
                    m_confs = st.conf_bank[:, m_s:m_e]
                    last_m = m_steps.amax(dim=1)
                    qual_m = (c_t >= 0.55) & ((last_m < 0) | ((eng.step_t.to(torch.int64) - last_m) >= 2))
                    m_sc = torch.where(m_steps < 0, torch.full_like(m_confs, -1e6), m_confs)
                    ev_rel = m_sc.argmin(dim=1)
                    can_rep = qual_m & ((m_steps.amin(dim=1) < 0) | (c_t > m_sc.amin(dim=1)))
                    tgt = torch.where(can_rep, m_s + ev_rel, torch.zeros_like(ev_rel))
                    if bool(can_rep.item()):
                        eng._mf_slot_copy_inplace(st, tgt, phi_dummy, m_dummy, per_batch=True)
                    mm = can_rep.unsqueeze(1) & (torch.arange(st.cand_slots).unsqueeze(0) == tgt.unsqueeze(1))
                    st.conf_bank.copy_(torch.where(mm, c_t.unsqueeze(1), st.conf_bank))
                    st.step_bank.copy_(torch.where(mm, eng.step_t.to(torch.int64).unsqueeze(1), st.step_bank))
            kept_steps = set(st.step_bank[0].tolist())
            assert (1 in kept_steps) is expect_t1_kept


@pytest.mark.parametrize("seeded", [False, True])
@torch.no_grad()
def test_cpu_refresh_weight_caches_requires_reset(seeded) -> None:
    model = _build_mini_slimb_128m_qm(d_model=96)
    frame, mask = torch.randn(1, 3, 64, 64), torch.ones(1, 1, 64, 64)
    cfg = G.G28B2StreamConfig(cuda_graph=False, compile_regions=False)
    with G.G28B2SlimB128MStreamEngine(model, cfg) as engine:
        if seeded:
            engine.reset(frame, mask)
        model.blocks[0].mixer.wq.weight.zero_()
        engine.refresh_weight_caches_inplace()
        with pytest.raises(RuntimeError, match="reset.*after refresh_weight_caches_inplace"):
            engine.step(frame, None if seeded else mask)
        assert engine.step_idx == int(seeded)
        engine.reset(frame, mask)
        engine.step(frame)
        assert engine.step_idx == 2


def test_cpu_causal_no_leak_batch_isolation_guards_and_zero_param_leak() -> None:
    m = _build_mini_slimb_128m_qm(d_model=96, head_dim=32, asym_kv_min_hw=2, with_qm=True)
    torch.manual_seed(91)
    B, T, H, W = 2, 8, 64, 64
    fa = torch.randn(B, T, 3, H, W)
    fb = fa.clone()
    t0 = 4
    fb[:, t0 + 1 :] = torch.randn_like(fb[:, t0 + 1 :]) * 5.0 - 1.5
    pm = torch.zeros(B, 1, H, W)
    pm[0, 0, 8:28, 8:28] = 1.0
    pm[1, 0, 32:56, 20:52] = 1.0

    cfg = G.G28B2StreamConfig(k_mem=4, kv_policy="two_timescale", mf_num_mature=2, cuda_graph=False, compile_regions=False)
    with G.G28B2SlimB128MStreamEngine(m, cfg) as eng:
        oa = eng.run_clip(fa, pm)
        ob = eng.run_clip(fb, pm)
        # 1. Strict 0.0 future-frame causal no-leak for t <= t0
        assert torch.equal(oa["mask_logits"][:, : t0 + 1], ob["mask_logits"][:, : t0 + 1])
        assert torch.equal(oa["occ_logits"][:, : t0 + 1], ob["occ_logits"][:, : t0 + 1])
        assert torch.equal(oa["q_score"][:, : t0 + 1], ob["q_score"][:, : t0 + 1])
        assert float((oa["mask_logits"][:, t0 + 1 :] - ob["mask_logits"][:, t0 + 1 :]).abs().max()) > 0.0

    # 2. Strict B=2 vs 2x B=1 batch isolation
    with G.G28B2SlimB128MStreamEngine(m, cfg) as eng0, G.G28B2SlimB128MStreamEngine(m, cfg) as eng1:
        o0 = eng0.run_clip(fa[0:1], pm[0:1])
        o1 = eng1.run_clip(fa[1:2], pm[1:2])
    assert (oa["mask_logits"][0:1] - o0["mask_logits"]).abs().max().item() < 1e-5
    assert (oa["mask_logits"][1:2] - o1["mask_logits"]).abs().max().item() < 1e-5

    # 3. Validation guards: C=1 broadcast, mid-stream resize, train() mode, cfg mutation, dirty weights, close()
    with G.G28B2SlimB128MStreamEngine(m, cfg) as eng:
        with pytest.raises(ValueError, match="3-channel RGB"):
            eng.reset(torch.randn(1, 1, 64, 64), pm[0:1])
        eng.reset(fa[0:1, 0], pm[0:1])
        with pytest.raises(ValueError, match="changed mid-stream"):
            eng.step(torch.randn(1, 3, 96, 96), frame_idx=1)

        # Dirty weight notification rebuilds packed QKV/KV caches cleanly
        prev_ep = eng._dirty_epoch
        m.load_state_dict(m.state_dict())
        assert eng._dirty_epoch > prev_ep
        _ = eng.reset(fa[0:1, 0], pm[0:1])
        _ = eng.step(fa[0:1, 1], frame_idx=1)

    m.train()
    with pytest.raises(ValueError, match="eval"):
        G.G28B2SlimB128MStreamEngine(m, cfg)
    m.eval()

    # 4. Zero parameter / model reference retention after close() (even while caller still holds closed `eng`!)
    m_tmp = _build_mini_slimb_128m_qm(d_model=64, head_dim=32, with_qm=True)
    m_ref = weakref.ref(m_tmp)
    p_refs = [weakref.ref(p) for p in m_tmp.parameters()]
    assert len(p_refs) > 20
    eng_hold = G.G28B2SlimB128MStreamEngine(m_tmp, cfg)
    _ = eng_hold.run_clip(fa[0:1, :3], pm[0:1])
    eng_hold.close()
    with pytest.raises(RuntimeError, match="close"):
        eng_hold.reset()
    del m_tmp
    gc.collect()
    gc.collect()
    assert m_ref() is None, "Closed G28B2SlimB128MStreamEngine leaked strong reference to model!"
    alive_params = sum(1 for r in p_refs if r() is not None)
    assert alive_params == 0, f"Closed G28B2SlimB128MStreamEngine leaked {alive_params}/{len(p_refs)} parameters!"


def test_cpu_static_propagator_all_10_t3_catches_base_memv2_ms8corr() -> None:
    mods = G.load_hyena128m_propagator_modules()
    tma = mods["temporal_mem_attn"]
    comp = mods["components"]

    # 1. Dummy valid sink & static device-counter eviction unit checks
    all_false = torch.zeros((2, 3, 5), dtype=torch.bool)
    sunk = G.ensure_dummy_valid_sink(all_false)
    assert bool(sunk[:, :, 0].all()) and not bool(sunk[:, :, 1:].any())

    f_val = torch.ones((1, 2, 3), dtype=torch.bool)
    f_step = torch.tensor([[[1, 2, 5], [1, 4, 5]]], dtype=torch.int32)
    p_step = torch.zeros((1, 2), dtype=torch.int32)
    with pytest.raises(TypeError, match="Tensor"):
        G.compute_eval_mem_evict_idx_static(
            policy="spread", fifo_valid=f_val, fifo_step=f_step, prompt_step=p_step, cur_step_t=6  # type: ignore[arg-type]
        )
    step_t = torch.tensor([6], dtype=torch.int64)
    ev6 = G.compute_eval_mem_evict_idx_static(
        policy="spread", fifo_valid=f_val, fifo_step=f_step, prompt_step=p_step, cur_step_t=step_t
    )
    step_t.fill_(20)  # mutating live device tensor in-place changes span of last slot without re-tracing!
    ev20 = G.compute_eval_mem_evict_idx_static(
        policy="spread", fifo_valid=f_val, fifo_step=f_step, prompt_step=p_step, cur_step_t=step_t
    )
    assert int(ev6[0, 1]) == 2   # at cur_step=6, slot 2 has span (6 - 4) = 2 < slot 0 (4) & slot 1 (4)
    assert int(ev20[0, 1]) != 2  # at cur_step=20, slot 2 has span (20 - 4) = 16 -> protected!

    # 2. End-to-end bitwise parity (`0.00e+00`) across Base, MemV2, and MS8Corr + unseen K slots + late prompts
    torch.manual_seed(0)
    B, K, D, H16, W16 = 2, 3, 64, 6, 8
    H, W = 96, 128
    T = 9
    f16_seq = torch.randn(T, B, D, H16, W16)
    p8_seq = torch.randn(T, B, 32, H16 * 2, W16 * 2)
    p4_seq = torch.randn(T, B, 16, H16 * 4, W16 * 4)
    pm_seq = (torch.rand(T, B, K, H, W) > 0.6).float()
    hp_seq = torch.zeros(T, B, K, dtype=torch.bool)
    hp_seq[0, 0, 0] = True   # b=1 has ALL objects unseen at t=0 -> exercises dummy valid sink!
    hp_seq[2, 0, 1] = True   # mid-stream late prompt
    hp_seq[2, 1, 0] = True
    hp_seq[4, 0, 0] = True   # mid-stream re-prompt
    valid_obj = torch.tensor([[True, True, False], [True, True, True]], dtype=torch.bool)

    enc = comp.SharedMaskValueEncoder(mem_dim=D).eval()
    dec = comp.SharedHighResMaskDecoder(mem_dim=D, p8_dim=32, p4_dim=16).eval()

    for kind, policies in (("Base", ("fifo", "spread", "quality")), ("MemV2", ("fifo",)), ("MS8Corr", ("fifo", "spread", "quality"))):
        for pol in policies:
            for stride in (1, 2):
                torch.manual_seed(42)
                if kind == "Base":
                    prop = tma.MemoryBankAttentionPropagator(mem_dim=D, num_layers=2, num_heads=4, max_recent_frames=3).eval()
                    prop.set_eval_mem_policy(pol, min_gap=2)
                elif kind == "MemV2":
                    prop = tma.MemoryBankAttentionPropagatorV2(
                        mem_dim=D, num_layers=2, num_heads=4, max_recent_frames=3,
                        max_long_frames=2, long_term_stride=2, max_ptr_history=4, ptr_stride=2, num_object_slots=4,
                    ).eval()
                else:
                    prop = tma.MemoryBankAttentionPropagatorMS8Corr(
                        mem_dim=D, num_layers=2, num_heads=4, max_recent_frames=3, p8_dim=32, corr_s8_dim=16,
                    ).eval()
                    prop.set_eval_mem_policy(pol, min_gap=2)

                st_ref = prop.init_state(B, K, H16, W16, torch.device("cpu"), torch.float32)
                ref_lg, ref_ob = [], []
                with torch.no_grad():
                    for t in range(T):
                        lg, olg, _, st_ref = prop.step_from_features(
                            f16=f16_seq[t], p8=p8_seq[t], p4=p4_seq[t], out_hw=(H, W),
                            prompt_mask=pm_seq[t], has_prompt=hp_seq[t], valid_objects=valid_obj,
                            state=st_ref, mask_encoder=enc, mask_decoder=dec,
                            return_aux=False, mem_update_stride=stride,
                        )
                        ref_lg.append(lg)
                        ref_ob.append(olg)

                with G.G28B2StaticPropagatorGraphEngine(prop, enc, dec, mem_update_stride=stride, cuda_graph=False) as eng:
                    eng.reset(B, K, H16, W16, (H, W), "cpu", dtype=torch.float32)
                    init_ptrs = [t_leaf.data_ptr() for t_leaf, _ in eng._snapshot_state_leaves()]
                    for run_idx in range(2):
                        if run_idx == 1:
                            eng.reset(B, K, H16, W16, (H, W), "cpu", dtype=torch.float32)
                        for t in range(T):
                            out = eng.step(
                                f16_seq[t], p8_seq[t], p4_seq[t], (H, W),
                                prompt_mask=pm_seq[t], has_prompt=hp_seq[t], valid_objects=valid_obj,
                            )
                            assert torch.isfinite(out["logits"]).all() and torch.isfinite(out["obj_logits"]).all()
                            assert (out["logits"] - ref_lg[t]).abs().max().item() < 1e-6
                            assert (out["obj_logits"] - ref_ob[t]).abs().max().item() < 1e-6
                        cur_ptrs = [t_leaf.data_ptr() for t_leaf, _ in eng._snapshot_state_leaves()]
                        assert cur_ptrs == init_ptrs, f"Static state data_ptr mutated on {kind}/{pol}/stride={stride}!"

    # 3. Zero parameter retention after close() on G28B2StaticPropagatorGraphEngine
    prop_tmp = tma.MemoryBankAttentionPropagator(mem_dim=D, num_layers=1, num_heads=4, max_recent_frames=2).eval()
    enc_tmp = comp.SharedMaskValueEncoder(mem_dim=D).eval()
    dec_tmp = comp.SharedHighResMaskDecoder(mem_dim=D, p8_dim=32, p4_dim=16).eval()
    p_refs = [weakref.ref(p) for mod in (prop_tmp, enc_tmp, dec_tmp) for p in mod.parameters()]
    eng_p = G.G28B2StaticPropagatorGraphEngine(prop_tmp, enc_tmp, dec_tmp, cuda_graph=False)
    eng_p.reset(1, 2, H16, W16, (H, W), "cpu", dtype=torch.float32)
    _ = eng_p.step(f16_seq[0, :1], p8_seq[0, :1], p4_seq[0, :1], (H, W), prompt_mask=pm_seq[0, :1, :2], has_prompt=hp_seq[0, :1, :2])
    eng_p.close()
    del prop_tmp, enc_tmp, dec_tmp
    gc.collect()
    gc.collect()
    assert sum(1 for r in p_refs if r() is not None) == 0


def test_cpu_v2_primitive_layout_overlap_bounds_and_oob_slot_isolation() -> None:
    """Regression suite for `[P1-1]` (`#3239 P1-2`): dense/writable/disjointness/shape validation & OOB slot safety."""
    torch.manual_seed(1201)
    x = torch.randn(4, 32)
    w = torch.ones(32)

    # 1. Input/storage/shape guards on g28b2_rmsnorm, g28b2_relu2, and apply_eval_mem_policy_inplace
    with pytest.raises(ValueError, match="weight"):
        G.g28b2_rmsnorm(x, torch.ones(16))
    with pytest.raises(TypeError, match="real"):
        G.g28b2_relu2(torch.zeros(4, dtype=torch.complex64))
    bad_view = torch.randn(4, 32)
    bad_view.untyped_storage().resize_(0)
    with pytest.raises(ValueError, match="storage"):
        G.g28b2_rmsnorm(bad_view, w)
    with pytest.raises(ValueError, match="storage"):
        G.g28b2_relu2(bad_view)

    fk_strided = torch.empty(1, 2, 2, 4, 16)[..., ::2]
    fv_ok = torch.zeros(1, 2, 2, 4, 8)
    fval_ok = torch.zeros(1, 2, 2, dtype=torch.bool)
    fstep_ok = torch.full((1, 2, 2), -1, dtype=torch.int64)
    pstep_ok = torch.zeros(1, 2, dtype=torch.int64)
    nk_ok = torch.zeros(1, 2, 1, 4, 8)
    hm_ok = torch.zeros(1, 2, dtype=torch.bool)
    cs_ok = torch.zeros(1, dtype=torch.int64)
    with pytest.raises(ValueError, match="contiguous"):
        G.apply_eval_mem_policy_inplace(
            policy="spread", min_gap=2, static_fifo_k=fk_strided, static_fifo_v=fv_ok,
            static_fifo_valid=fval_ok, static_fifo_step=fstep_ok, static_prompt_step=pstep_ok,
            static_fifo_qual=None, new_k_slot=nk_ok, new_v_slot=nk_ok, hp_mask=hm_ok, wrote_mask=hm_ok, cur_step_t=cs_ok,
        )
    with pytest.raises(ValueError, match="overlap"):
        G.apply_eval_mem_policy_inplace(
            policy="spread", min_gap=2, static_fifo_k=fv_ok, static_fifo_v=fv_ok,
            static_fifo_valid=fval_ok, static_fifo_step=fstep_ok, static_prompt_step=pstep_ok,
            static_fifo_qual=None, new_k_slot=nk_ok, new_v_slot=nk_ok, hp_mask=hm_ok, wrote_mask=hm_ok, cur_step_t=cs_ok,
        )

    # 2. Hyena pre/post-FFT: `C3 % 3 != 0`, strided/overlapping scratch, wrong `kt_table` shape
    with pytest.raises(ValueError, match="divisible by 3"):
        G.g28b2_hyena_t1_pre_fft(
            torch.randn(1, 2, 2, 10),
            torch.zeros(2, 1, 2, 2, 10),
            torch.randn(9, 10),
            torch.zeros(10),
            torch.randn(3, 10),
            torch.zeros(10),
            torch.ones(3),
            torch.zeros(1, dtype=torch.int64),
            1e-6,
        )
    B, Hp, Wp, C, W_t = 1, 2, 2, 16, 4
    C3 = 3 * C
    qkv = torch.randn(B, Hp, Wp, C3)
    ring_pre = torch.zeros(2, B, Hp, Wp, C3)
    w2d, b2d = torch.randn(9, C3), torch.zeros(C3)
    wt, bt = torch.randn(3, C3), torch.zeros(C3)
    nw = torch.ones(C)
    st_t = torch.zeros(1, dtype=torch.int64)
    z_alias = torch.empty(B, C, 1, Hp, Wp)
    v_alias = z_alias.view(B * Hp * Wp, C)
    with pytest.raises(ValueError, match="overlap"):
        G.g28b2_hyena_t1_pre_fft(qkv, ring_pre, w2d, b2d, wt, bt, nw, st_t, 1e-6, v_out=v_alias, z_out=z_alias)
    with pytest.raises(ValueError, match="contiguous"):
        G.g28b2_hyena_t1_pre_fft(
            qkv, ring_pre, w2d, b2d, wt, bt, nw, st_t, 1e-6, v_out=torch.empty(B * Hp * Wp, 2 * C)[:, ::2]
        )

    h_hw = torch.randn(B, C, 1, Hp, Wp)
    ring_post = torch.zeros(W_t, B * Hp * Wp, C)
    v_ok = torch.randn(B * Hp * Wp, C)
    with pytest.raises(ValueError, match="kt_table"):
        G.g28b2_hyena_t1_post_fft(h_hw, ring_post, torch.randn(W_t, W_t + 1, C), torch.zeros(C), v_ok, nw, st_t, 1e-6)
    with pytest.raises(ValueError, match="overlap"):
        G.g28b2_hyena_t1_post_fft(h_hw, ring_post, torch.randn(W_t, W_t, C), torch.zeros(C), v_ok, nw, st_t, 1e-6, y_out=v_ok)

    # 3. MFBank: strided/overlapping out_buf, nonfinite fg_thresh, wrong shapes, and OOB `tp_slot`/`tb_slot` batch isolation!
    B_m, M_cap, N_m, C_m = 2, 3, 16, 32
    q_m = F.normalize(torch.randn(B_m, N_m, C_m), dim=-1)
    k_m = torch.zeros(B_m, M_cap, N_m, C_m)
    k_m[1] = F.normalize(torch.randn(M_cap, N_m, C_m), dim=-1) * 5.0  # sample 1 heavily populated!
    m_m = torch.zeros(B_m, M_cap, N_m, 2)
    m_m[1] = 0.9
    wp = torch.tensor([1.0, 0.8])
    wb = torch.tensor([1.0, 0.9])
    sc = torch.tensor([10.0])
    zd = torch.tensor([0.5])
    pm = torch.full((B_m, N_m), 0.3)

    with pytest.raises(ValueError, match="fg_thresh"):
        G.g28b2_mf_bank_stream_t1(
            q_m, k_m, m_m, torch.tensor([0, 1], dtype=torch.int32), torch.tensor([2, 2], dtype=torch.int32),
            wp, wb, sc, zd, pm, fg_thresh=float("nan"),
        )
    with pytest.raises(ValueError, match="contiguous"):
        G.g28b2_mf_bank_stream_t1(
            q_m, k_m, m_m, torch.tensor([0, 1], dtype=torch.int32), torch.tensor([2, 2], dtype=torch.int32),
            wp, wb, sc, zd, pm, out_buf=torch.empty(B_m, N_m, (C_m + 6) * 2)[..., ::2],
        )

    # Sample 0 has OOB slots `tp_slot[0] = 3 == M_cap` and `tb_slot[0] = -1`: MUST NOT read sample 1 slot 0!
    out_oob = G.g28b2_mf_bank_stream_t1(
        q_m, k_m, m_m,
        torch.tensor([M_cap, 1], dtype=torch.int32),
        torch.tensor([-1, 2], dtype=torch.int32),
        wp, wb, sc, zd, pm,
    )
    assert torch.isfinite(out_oob).all()
    assert float(out_oob[0, :, :C_m].abs().max()) == 0.0, "OOB tp_slot/tb_slot leaked across batch!"
    assert float(out_oob[1, :, :C_m].abs().max()) > 0.0


def test_cpu_v2_static_propagator_prompt_contracts_and_ms8corr_disc_cov_reset() -> None:
    """Regression suite for `[P1-2]`, `[P1-3]`, and `[P1-4]` on `G28B2StaticPropagatorGraphEngine`."""
    mods = G.load_hyena128m_propagator_modules()
    tma = mods["temporal_mem_attn"]
    comp = mods["components"]

    torch.manual_seed(77)
    B, K, D, H16, W16 = 2, 3, 64, 6, 8
    H, W = 96, 128
    T = 5
    f16_s = torch.randn(T, B, D, H16, W16)
    p8_s = torch.randn(T, B, 32, H16 * 2, W16 * 2)
    p4_s = torch.randn(T, B, 16, H16 * 4, W16 * 4)
    pm_0 = (torch.rand(B, K, H, W) > 0.55).float()
    hp_0 = torch.zeros(B, K, dtype=torch.bool)
    hp_0[0, 0] = True
    hp_0[1, 1] = True
    hp_none = torch.zeros(B, K, dtype=torch.bool)
    vo = torch.ones(B, K, dtype=torch.bool)

    enc = comp.SharedMaskValueEncoder(mem_dim=D).eval()
    dec = comp.SharedHighResMaskDecoder(mem_dim=D, p8_dim=32, p4_dim=16).eval()

    for kind in ("Base", "MemV2", "MS8Corr", "MemS8", "ReIDPtr"):
        torch.manual_seed(88)
        if kind == "Base":
            prop = tma.MemoryBankAttentionPropagator(mem_dim=D, num_layers=2, num_heads=4, max_recent_frames=3).eval()
        elif kind == "MemV2":
            prop = tma.MemoryBankAttentionPropagatorV2(
                mem_dim=D, num_layers=2, num_heads=4, max_recent_frames=3,
                max_long_frames=2, long_term_stride=2, max_ptr_history=4, ptr_stride=2, num_object_slots=4,
            ).eval()
        elif kind == "MS8Corr":
            prop = tma.MemoryBankAttentionPropagatorMS8Corr(
                mem_dim=D, num_layers=2, num_heads=4, max_recent_frames=3, p8_dim=32, corr_s8_dim=16,
            ).eval()
        elif kind == "MemS8":
            prop = tma.MemoryBankAttentionPropagatorMemS8(
                mem_dim=D, num_layers=2, num_heads=4, max_recent_frames=3, p8_dim=32, corr_s8_dim=16,
            ).eval()
        else:
            prop = tma.MemoryBankAttentionPropagatorReIDPtr(
                mem_dim=D, num_layers=2, num_heads=4, max_recent_frames=3, p8_dim=32, corr_s8_dim=16,
            ).eval()

        # [P1-4] Inference-mode boundary crossing on reset()
        with G.G28B2StaticPropagatorGraphEngine(prop, enc, dec, cuda_graph=False) as eng_im:
            with torch.inference_mode():
                eng_im.reset(B, K, H16, W16, (H, W), "cpu", dtype=torch.float32)
            eng_im.reset(B, K, H16, W16, (H, W), "cpu", dtype=torch.float32)
            assert eng_im.step_t is not None and not eng_im.step_t.is_inference()
            _ = eng_im.step(f16_s[0], p8_s[0], p4_s[0], (H, W), prompt_mask=pm_0, has_prompt=hp_0, valid_objects=vo)

        # [P1-2a] `allow_midstream_prompts=False` MUST always permit initial `t=0` prompt & match upstream!
        st_ref = prop.init_state(B, K, H16, W16, torch.device("cpu"), torch.float32)
        with (
            torch.no_grad(),
            G.G28B2StaticPropagatorGraphEngine(
                prop, enc, dec, cuda_graph=False, allow_midstream_prompts=False
            ) as eng_nomid,
        ):
            eng_nomid.reset(B, K, H16, W16, (H, W), "cpu", dtype=torch.float32)
            # [P1-2c] Broadcast `has_prompt` `(1, K)` on `B=2` MUST raise ValueError!
            with pytest.raises(ValueError, match="has_prompt shape"):
                eng_nomid.step(
                    f16_s[0], p8_s[0], p4_s[0], (H, W),
                    prompt_mask=pm_0, has_prompt=torch.ones(1, K, dtype=torch.bool), valid_objects=vo,
                )

            for t in range(T):
                pm_t = pm_0 if t == 0 else None
                hp_t = hp_0 if t == 0 else hp_none
                lg_ref, olg_ref, _, st_ref = prop.step_from_features(
                    f16=f16_s[t], p8=p8_s[t], p4=p4_s[t], out_hw=(H, W),
                    prompt_mask=pm_t, has_prompt=hp_t, valid_objects=vo,
                    state=st_ref, mask_encoder=enc, mask_decoder=dec, return_aux=False,
                )
                out_nm = eng_nomid.step(
                    f16_s[t], p8_s[t], p4_s[t], (H, W),
                    prompt_mask=pm_t, has_prompt=hp_t, valid_objects=vo,
                )
                assert (out_nm["logits"] - lg_ref).abs().max().item() < 1e-6, f"{kind} allow_midstream_prompts=False mismatch at t={t}"
                assert (out_nm["obj_logits"] - olg_ref).abs().max().item() < 1e-6

        # [P1-2b] `has_prompt=True` with `prompt_mask=None` MUST skip prompt mask encoding identically to upstream!
        st_ref_pm_none = prop.init_state(B, K, H16, W16, torch.device("cpu"), torch.float32)
        with (
            torch.no_grad(),
            G.G28B2StaticPropagatorGraphEngine(
                prop, enc, dec, cuda_graph=False, allow_midstream_prompts=True
            ) as eng_pm_none,
        ):
            eng_pm_none.reset(B, K, H16, W16, (H, W), "cpu", dtype=torch.float32)
            for t in range(3):
                pm_t = pm_0 if t == 0 else None
                hp_t = hp_0 if t in (0, 1) else hp_none  # t=1 has has_prompt=True AND prompt_mask=None!
                lg_ref2, olg_ref2, _, st_ref_pm_none = prop.step_from_features(
                    f16=f16_s[t], p8=p8_s[t], p4=p4_s[t], out_hw=(H, W),
                    prompt_mask=pm_t, has_prompt=hp_t, valid_objects=vo,
                    state=st_ref_pm_none, mask_encoder=enc, mask_decoder=dec, return_aux=False,
                )
                out_p2 = eng_pm_none.step(
                    f16_s[t], p8_s[t], p4_s[t], (H, W),
                    prompt_mask=pm_t, has_prompt=hp_t, valid_objects=vo,
                )
                assert (out_p2["logits"] - lg_ref2).abs().max().item() < 1e-6, f"{kind} prompt_mask=None mismatch at t={t}"
                assert (out_p2["obj_logits"] - olg_ref2).abs().max().item() < 1e-6

    # [P1-3] MS8Corr persistent reset() MUST restore `disc_cov_diag == 1.0` (tested with `disc_out_gamma = 1.0` & empty prompt!)
    torch.manual_seed(303)
    prop_disc = tma.MemoryBankAttentionPropagatorMS8Corr(
        mem_dim=D, num_layers=2, num_heads=4, max_recent_frames=3, p8_dim=32, corr_s8_dim=16,
    ).eval()
    prop_disc.corr16.disc_out_gamma.data.fill_(1.0)
    f16_c2 = torch.randn(T, B, D, H16, W16)
    p8_c2 = torch.randn(T, B, 32, H16 * 2, W16 * 2)
    p4_c2 = torch.randn(T, B, 16, H16 * 4, W16 * 4)
    pm_empty = torch.zeros(B, K, H, W)  # empty initial mask for Clip 2 -> preserves initial `disc_cov_diag` prior!

    with (
        G.G28B2StaticPropagatorGraphEngine(prop_disc, enc, dec, cuda_graph=False) as eng_reused,
        G.G28B2StaticPropagatorGraphEngine(prop_disc, enc, dec, cuda_graph=False) as eng_fresh,
    ):
        # Clip 1 mutates `disc_cov_diag` away from 1.0 via real FG/BG prompt
        eng_reused.reset(B, K, H16, W16, (H, W), "cpu", dtype=torch.float32)
        for t in range(T):
            _ = eng_reused.step(
                f16_s[t], p8_s[t], p4_s[t], (H, W),
                prompt_mask=(pm_0 if t == 0 else None),
                has_prompt=(hp_0 if t == 0 else hp_none),
                valid_objects=vo,
            )
        # Persistent reset for Clip 2
        cov_ptr_before = eng_reused.state.corr_state.disc_cov_diag.data_ptr()
        eng_reused.reset(B, K, H16, W16, (H, W), "cpu", dtype=torch.float32)
        assert eng_reused.state.corr_state.disc_cov_diag.data_ptr() == cov_ptr_before
        assert torch.equal(
            eng_reused.state.corr_state.disc_cov_diag,
            torch.ones_like(eng_reused.state.corr_state.disc_cov_diag),
        )

        eng_fresh.reset(B, K, H16, W16, (H, W), "cpu", dtype=torch.float32)
        for t in range(T):
            o_re = eng_reused.step(
                f16_c2[t], p8_c2[t], p4_c2[t], (H, W),
                prompt_mask=(pm_empty if t == 0 else None),
                has_prompt=(hp_0 if t == 0 else hp_none),
                valid_objects=vo,
            )
            o_fr = eng_fresh.step(
                f16_c2[t], p8_c2[t], p4_c2[t], (H, W),
                prompt_mask=(pm_empty if t == 0 else None),
                has_prompt=(hp_0 if t == 0 else hp_none),
                valid_objects=vo,
            )
            assert torch.equal(o_re["logits"], o_fr["logits"]), f"MS8Corr Clip-2 disc_cov_diag drift at t={t}"
            assert torch.equal(eng_reused.state.corr_state.disc_w, eng_fresh.state.corr_state.disc_w)


def test_cpu_v2_equal_token_aspect_flip_weight_lifecycle_s8_training_hooks_and_threads() -> None:
    """Regression suite for `[P1-5]`, `[P1-6]`, `[P1-8]`, `[P1-9]`, `[P1-11]`, and `[P2-1..5]`."""
    torch.manual_seed(515)
    cfg_fields = {f.name for f in dataclasses.fields(VOSModelConfig)}
    m = build_vos_model(
        SLIMB_IC2_128M_BASE_PRESET,
        **{
            k: v
            for k, v in {
                "d_model": 96,
                "d_ff": 240,
                "head_dim": 32,
                "kernel_groups": 12,
                "decoder_dim": 64,
                "corr_feat_dim": 32,
                "corr_out_dim": 32,
                "corr_mid_dim": 32,
                "corr_mid_out_dim": 32,
                "mf_bank_dim": 32,
                "num_registers": 0,
                "delta_num_anchors": 0,
                "use_iter_corr_2pass": True,
                "use_fast_ic2": True,
                "use_dual_path_s4": True,
                "use_s8_anchor_corr": True,
                "causal_temporal": True,
                "spatial_temporal_mode": "2d_plus_1d_causal",
                "use_value_resid": True,
                "mid_requery_idx": 3,
                "tap_indices": (3, 7),
            }.items()
            if k in cfg_fields
        },
    ).eval()
    if getattr(m.decoder, "s8_anchor_corr", None) is not None:
        for p_s8 in m.decoder.s8_anchor_corr.fuse.parameters():
            if float(p_s8.detach().abs().max()) == 0.0:
                p_s8.data.normal_(0.0, 0.05)

    cfg = G.G28B2StreamConfig(k_mem=4, mf_num_mature=1, cuda_graph=False, compile_regions=False, use_qm=False)

    # 1. [P1-5] Equal-token-count aspect flip `(48, 80) -> (80, 48)` (both 3*5 = 15 patches!)
    f_48x80 = torch.randn(1, 4, 3, 48, 80)
    pm_48x80 = (torch.rand(1, 1, 48, 80) > 0.5).float()
    f_80x48 = torch.randn(1, 4, 3, 80, 48)
    pm_80x48 = (torch.rand(1, 1, 80, 48) > 0.5).float()

    with G.G28B2SlimB128MStreamEngine(m, cfg) as eng, G.G28B2SlimB128MStreamEngine(m, cfg) as eng_ref:
        _ = eng.run_clip(f_48x80, pm_48x80)
        out_flipped = eng.run_clip(f_80x48, pm_80x48)
        out_fresh = eng_ref.run_clip(f_80x48, pm_80x48)
        assert torch.equal(out_flipped["mask_logits"], out_fresh["mask_logits"])

        # 2. [P1-8] `FlowGuidedS8AnchorCorr` persistent `s8_phi0` / `s8_m0` address preservation across reset()
        if getattr(m.decoder, "s8_anchor_corr", None) is not None:
            assert eng.dec_state.s8_phi0 is not None and eng.dec_state.s8_m0 is not None
            ptr_phi0 = eng.dec_state.s8_phi0.data_ptr()
            ptr_m0 = eng.dec_state.s8_m0.data_ptr()
            f_80x48_b = torch.randn(1, 4, 3, 80, 48)
            pm_80x48_b = (torch.rand(1, 1, 80, 48) > 0.4).float()
            out_s8_reused = eng.run_clip(f_80x48_b, pm_80x48_b)
            assert eng.dec_state.s8_phi0.data_ptr() == ptr_phi0
            assert eng.dec_state.s8_m0.data_ptr() == ptr_m0
            with G.G28B2SlimB128MStreamEngine(m, cfg) as eng_s8_fresh:
                out_s8_fresh = eng_s8_fresh.run_clip(f_80x48_b, pm_80x48_b)
            assert torch.equal(out_s8_reused["mask_logits"], out_s8_fresh["mask_logits"])

        # 3. [P2-5] copy / deepcopy raise TypeError
        with pytest.raises(TypeError, match="copied"):
            copy.copy(eng)
        with pytest.raises(TypeError, match="deep-copied"):
            copy.deepcopy(eng)

        # 4. [P1-6a/b] Automatic in-place weight mutation detection (without mark_weights_dirty) + mid-clip rejection
        #    + recurrent Hyena state preservation across `_invalidate_weight_caches()`!
        hs0 = eng.hyena_states[0]
        hist_bak = hs0.hist_ring.clone()
        eng._invalidate_weight_caches()
        assert 0 in eng.hyena_states and torch.equal(eng.hyena_states[0].hist_ring, hist_bak)

        _ = eng.reset(f_80x48[:, 0], pm_80x48)
        with torch.no_grad():
            m.blocks[0].mixer.wq.weight.mul_(0.5)
        # Mid-clip mutation (`step_idx == 1 > 0`) MUST raise RuntimeError!
        with pytest.raises(RuntimeError, match="changed mid-clip"):
            eng.step(f_80x48[:, 1], frame_idx=1)

        # After `reset()`, engine automatically picks up mutated weights and matches brand-new fresh engine!
        out_after_mut = eng.run_clip(f_80x48, pm_80x48)
        with G.G28B2SlimB128MStreamEngine(m, cfg) as eng_mut_fresh:
            out_mut_fresh = eng_mut_fresh.run_clip(f_80x48, pm_80x48)
        assert torch.equal(out_after_mut["mask_logits"], out_mut_fresh["mask_logits"])

        # 5. [P2-5] / `#3239 P2` Submodule & global forward hooks registered AFTER warmup fire on subsequent ticks!
        hook_hits: list[str] = []
        h_sub = m.blocks[0].mixer.wq.register_forward_hook(lambda *_a: hook_hits.append("wq"))
        try:
            _ = eng.reset(f_80x48[:, 0], pm_80x48)
            _ = eng.step(f_80x48[:, 1], frame_idx=1)
            assert len(hook_hits) >= 2
        finally:
            h_sub.remove()

        glob_hits: list[int] = []
        h_glob = nn.modules.module.register_module_forward_hook(lambda *_a: glob_hits.append(1))
        try:
            _ = eng.step(f_80x48[:, 2], frame_idx=2)
            assert len(glob_hits) > 5
        finally:
            h_glob.remove()

        # 6. [P1-9b] Child `.training` flag is NEVER mutated by `_ensure_compiled_helpers`!
        m.decoder.occ_head.training = True
        try:
            eng._compiled_key = None
            eng._ensure_compiled_helpers(torch.device("cpu"), torch.float32)
            assert m.decoder.occ_head.training is True
        finally:
            m.decoder.occ_head.training = False

    # 7. [P1-9a] Streaming NEVER leaves `is_inference()` tensors in `model`: subsequent `model.train()` + `backward()` succeeds!
    m.train()
    x_tr = torch.randn(1, 2, 3, 48, 48, requires_grad=True)
    pm_tr = (torch.rand(1, 1, 48, 48) > 0.5).float()
    out_tr = m(x_tr, pm_tr)
    loss_tr = out_tr["mask_logits"].sum() + out_tr["occ_logits"].sum()
    loss_tr.backward()
    assert x_tr.grad is not None and torch.isfinite(x_tr.grad).all()
    m.eval()

    # 8. [P2-5] GC weakref hook cleanup when engines are discarded without `close()`!
    hooks_before = len(m._load_state_dict_post_hooks)
    for _i in range(8):
        G.G28B2SlimB128MStreamEngine(m, cfg)
    gc.collect()
    gc.collect()
    assert len(m._load_state_dict_post_hooks) == hooks_before

    # 9. [P2-1] `cur_step = 2**31 + 60` pure 64-bit eviction (must select slot 0, NOT slot 2!)
    big_cur = torch.tensor([(1 << 31) + 60], dtype=torch.int64)
    f_val = torch.ones((1, 1, 3), dtype=torch.bool)
    f_step64 = torch.tensor([[[1, 20, 60]]], dtype=torch.int64)
    p_step64 = torch.zeros((1, 1), dtype=torch.int64)
    f_qual = torch.full((1, 1, 3), 0.8, dtype=torch.float32)
    for pol_64 in ("spread", "quality"):
        ev_p1 = G._compute_kv_evict_idx_int64(
            policy=pol_64,
            fifo_valid=f_val,
            fifo_step=f_step64,
            prompt_step=p_step64,
            cur_step=big_cur,
            fifo_qual=f_qual,
            min_gap=4,
        )
        ev_p2 = G.compute_eval_mem_evict_idx_static(
            policy=pol_64,
            fifo_valid=f_val,
            fifo_step=f_step64,
            prompt_step=p_step64,
            cur_step_t=big_cur,
            fifo_qual=f_qual,
            min_gap=4,
        )
        assert int(ev_p1.item()) == 0, f"Part 1 int32 overflow on {pol_64}: got slot {int(ev_p1.item())}"
        assert int(ev_p2.item()) == 0, f"Part 2 int32 overflow on {pol_64}: got slot {int(ev_p2.item())}"

    # 10. [P1-11] Concurrent 2-thread calls into `G28B2StaticPropagatorGraphEngine.step()` serialize via `_engine_lock`!
    mods = G.load_hyena128m_propagator_modules()
    tma, comp = mods["temporal_mem_attn"], mods["components"]
    prop_t = tma.MemoryBankAttentionPropagator(mem_dim=32, num_layers=1, num_heads=4, max_recent_frames=2).eval()
    enc_t = comp.SharedMaskValueEncoder(mem_dim=32).eval()
    dec_t = comp.SharedHighResMaskDecoder(mem_dim=32, p8_dim=16, p4_dim=8).eval()
    with G.G28B2StaticPropagatorGraphEngine(prop_t, enc_t, dec_t, cuda_graph=False) as eng_mt:
        with pytest.raises(TypeError, match="copied"):
            copy.copy(eng_mt)
        eng_mt.reset(1, 2, 4, 4, (64, 64), "cpu", dtype=torch.float32)
        f16_m = torch.randn(1, 32, 4, 4)
        p8_m = torch.randn(1, 16, 8, 8)
        p4_m = torch.randn(1, 8, 16, 16)
        pm_m = (torch.rand(1, 2, 64, 64) > 0.5).float()
        hp_m = torch.tensor([[True, False]])
        start_bar = threading.Barrier(2)
        seen_steps: list[int] = []
        errs: list[BaseException] = []

        def _worker(is_first: bool) -> None:
            try:
                start_bar.wait(timeout=5.0)
                o_w = eng_mt.step(
                    f16_m, p8_m, p4_m, (64, 64),
                    prompt_mask=pm_m,
                    has_prompt=(hp_m if is_first else torch.zeros_like(hp_m)),
                )
                seen_steps.append(int(o_w["step_idx"]))
            except BaseException as exc:  # pragma: no cover
                errs.append(exc)

        th0 = threading.Thread(target=_worker, args=(True,))
        th1 = threading.Thread(target=_worker, args=(False,))
        th0.start()
        th1.start()
        th0.join(timeout=10.0)
        th1.join(timeout=10.0)
        assert not errs, f"Concurrent step() failed: {errs}"
        assert sorted(seen_steps) == [0, 1]
        assert eng_mt.step_idx == 2
        assert eng_mt.step_t is not None and int(eng_mt.step_t.item()) == 2


def test_v3_astra_audit_closures_cpu(tmp_path: Path) -> None:
    """Comprehensive pure-CPU regression coverage for ALL 14 `#3263` (`6 [P1] + 8 [P2]`) audit items."""
    torch.manual_seed(3263)

    # 1. [P1-1] Int64 `2**32` / `-2**32` OOB `tp_slot` / `tb_slot` MUST NOT narrow into valid slot `0`!
    B_s, M_s, N_s, C_s = 2, 3, 17, 32
    q_s = F.normalize(torch.randn(B_s, N_s, C_s), dim=-1).to(torch.bfloat16)
    k_s = F.normalize(torch.randn(B_s, M_s, N_s, C_s), dim=-1).to(torch.bfloat16)
    m_s = torch.full((B_s, M_s, N_s, 2), 0.75, dtype=torch.float32)
    k_s[0, 0].fill_(float("nan"))
    m_s[0, 0].fill_(float("nan"))
    tp_big = torch.tensor([1 << 32, 1], dtype=torch.int64)
    tb_big = torch.tensor([-(1 << 32), 2], dtype=torch.int64)
    out_big = G.g28b2_mf_bank_stream_t1(
        q_s,
        k_s,
        m_s,
        tp_big,
        tb_big,
        torch.tensor([0.9, 0.8], dtype=torch.float32),
        torch.tensor([0.9, 0.7], dtype=torch.float32),
        torch.tensor([10.0], dtype=torch.float32),
        torch.tensor([0.5], dtype=torch.float32),
        torch.full((B_s, N_s), 0.25, dtype=torch.float32),
    )
    assert torch.isfinite(out_big).all()
    assert float(out_big[0, :, : 2 + C_s + 2].abs().max()) == 0.0

    # 2. [P1-2] Production `CompAwareMaskValueEncoder` + architecture-specific `PS4x*MaskDecoder` across
    #    `MS8Corr`, `MemS8`, and `ReIDPtr` (with nonzero fusion/disc weights & persistent `reset()`)!
    mods = G.load_hyena128m_propagator_modules()
    tma, comp = mods["temporal_mem_attn"], mods["components"]
    B_p, K_p, D_p, H16_p, W16_p = 2, 3, 32, 4, 4
    H_p, W_p, T_p = 64, 64, 5
    f16_p = torch.randn(T_p, B_p, D_p, H16_p, W16_p)
    p8_p = torch.randn(T_p, B_p, 16, H16_p * 2, W16_p * 2)
    p4_p = torch.randn(T_p, B_p, 8, H16_p * 4, W16_p * 4)
    pm_p0 = (torch.rand(B_p, K_p, H_p, W_p) > 0.5).float()
    pm_p2 = (torch.rand(B_p, K_p, H_p, W_p) > 0.45).float()
    hp_p0 = torch.tensor([[True, False, False], [True, True, False]])
    hp_p2 = torch.tensor([[False, True, False], [False, False, True]])
    hp_pn = torch.zeros(B_p, K_p, dtype=torch.bool)
    vo_p = torch.tensor([[True, True, False], [True, True, True]])

    prod_variants = [
        (
            "MS8Corr_prod",
            tma.MemoryBankAttentionPropagatorMS8Corr(
                mem_dim=D_p, num_layers=2, num_heads=4, max_recent_frames=2, p8_dim=16, corr_s8_dim=8
            ),
            comp.PS4xMS8FiLMMaskDecoder(mem_dim=D_p, p8_dim=16, p4_dim=8),
        ),
        (
            "MemS8_prod",
            tma.MemoryBankAttentionPropagatorMemS8(
                mem_dim=D_p, num_layers=2, num_heads=4, max_recent_frames=2, p8_dim=16, corr_s8_dim=8
            ),
            comp.PS4xMemS8MaskDecoder(mem_dim=D_p, p8_dim=16, p4_dim=8),
        ),
        (
            "ReIDPtr_prod",
            tma.MemoryBankAttentionPropagatorReIDPtr(
                mem_dim=D_p, num_layers=2, num_heads=4, max_recent_frames=2, p8_dim=16, corr_s8_dim=8
            ),
            comp.PS4xS8CorrMaskDecoder(mem_dim=D_p, p8_dim=16, p4_dim=8),
        ),
    ]
    for v_name, prop_v, dec_v in prod_variants:
        enc_v = comp.CompAwareMaskValueEncoder(mem_dim=D_p).eval()
        for mod_v in (prop_v, enc_v, dec_v):
            mod_v.eval()
            for p_param in mod_v.parameters():
                if float(p_param.detach().abs().max()) == 0.0:
                    p_param.data.normal_(0.0, 0.05)
        st_ref_v = prop_v.init_state(B_p, K_p, H16_p, W16_p, torch.device("cpu"), torch.float32)
        with torch.no_grad(), G.G28B2StaticPropagatorGraphEngine(prop_v, enc_v, dec_v, cuda_graph=False) as eng_v:
            eng_v.reset(B_p, K_p, H16_p, W16_p, (H_p, W_p), "cpu", dtype=torch.float32)
            for t in range(T_p):
                pm_t = pm_p0 if t == 0 else (pm_p2 if t == 2 else None)
                hp_t = hp_p0 if t == 0 else (hp_p2 if t == 2 else hp_pn)
                lg_r, olg_r, _, st_ref_v = prop_v.step_from_features(
                    f16=f16_p[t], p8=p8_p[t], p4=p4_p[t], out_hw=(H_p, W_p),
                    prompt_mask=pm_t, has_prompt=hp_t, valid_objects=vo_p,
                    state=st_ref_v, mask_encoder=enc_v, mask_decoder=dec_v, return_aux=False,
                )
                out_v = eng_v.step(
                    f16_p[t], p8_p[t], p4_p[t], (H_p, W_p),
                    prompt_mask=pm_t, has_prompt=hp_t, valid_objects=vo_p,
                )
                assert (out_v["logits"] - lg_r).abs().max().item() < 1e-5, f"{v_name} mismatch at t={t}"
                assert (out_v["obj_logits"] - olg_r).abs().max().item() < 1e-5, f"{v_name} obj mismatch at t={t}"

    # 3. [P1-3] Inference-created model (`_version == -1`) + in-place `.zero_()` without `mark_weights_dirty()`!
    with torch.inference_mode():
        m_inf = _build_mini_slimb_128m_qm(d_model=64, head_dim=32, with_qm=True, device="cpu", dtype=torch.float32)
    assert m_inf.blocks[0].mixer.wq.weight.is_inference()
    fr_inf1 = torch.randn(1, 3, 3, 64, 64)
    fr_inf2 = torch.randn(1, 3, 3, 64, 64)
    pm_inf = (torch.rand(1, 1, 64, 64) > 0.5).float()
    cfg_inf = G.G28B2StreamConfig(k_mem=4, cuda_graph=False, compile_regions=False)
    with G.G28B2SlimB128MStreamEngine(m_inf, cfg_inf) as eng_inf:
        _ = eng_inf.run_clip(fr_inf1, pm_inf)
        with torch.inference_mode():
            m_inf.blocks[0].mixer.wq.weight.zero_()
        o_reused_inf = eng_inf.run_clip(fr_inf2, pm_inf)
    with G.G28B2SlimB128MStreamEngine(m_inf, cfg_inf) as eng_fresh_inf:
        o_fresh_inf = eng_fresh_inf.run_clip(fr_inf2, pm_inf)
    assert torch.equal(o_reused_inf["mask_logits"], o_fresh_inf["mask_logits"])

    # 4. [P1-4] Same-storage `load_state_dict(..., assign=True)` transposed square conv weight on Part 2 + GC hooks!
    prop_sq = tma.MemoryBankAttentionPropagator(mem_dim=32, num_layers=1, num_heads=4, max_recent_frames=2).eval()
    enc_sq = comp.SharedMaskValueEncoder(mem_dim=32).eval()
    dec_sq = comp.SharedHighResMaskDecoder(mem_dim=32, p8_dim=16, p4_dim=8).eval()
    p2_hooks_before = len(prop_sq._load_state_dict_post_hooks)
    for _ in range(4):
        G.G28B2StaticPropagatorGraphEngine(prop_sq, enc_sq, dec_sq, cuda_graph=False)
    gc.collect()
    assert len(prop_sq._load_state_dict_post_hooks) == p2_hooks_before

    # Locate a square 3x3 conv weight and transpose dims `(2, 3)` at identical storage `data_ptr()`!
    sq_key, sq_param = next(
        (n, p) for n, p in prop_sq.named_parameters()
        if p.ndim == 4 and p.shape[2] == p.shape[3] and p.shape[2] > 1
    )
    f16_sq = torch.randn(3, 1, 32, 4, 4)
    p8_sq = torch.randn(3, 1, 16, 8, 8)
    p4_sq = torch.randn(3, 1, 8, 16, 16)
    pm_sq = (torch.rand(1, 2, 64, 64) > 0.5).float()
    hp_sq = torch.tensor([[True, False]])
    with G.G28B2StaticPropagatorGraphEngine(prop_sq, enc_sq, dec_sq, cuda_graph=False) as eng_sq:
        eng_sq.reset(1, 2, 4, 4, (64, 64), "cpu", dtype=torch.float32)
        _ = eng_sq.step(f16_sq[0], p8_sq[0], p4_sq[0], (64, 64), prompt_mask=pm_sq, has_prompt=hp_sq)
        sd_tr = dict(prop_sq.state_dict(keep_vars=True))
        orig_ptr = sq_param.data_ptr()
        sd_tr[sq_key] = nn.Parameter(sq_param.detach().transpose(2, 3), requires_grad=False)
        assert sd_tr[sq_key].data_ptr() == orig_ptr
        prop_sq.load_state_dict(sd_tr, assign=True)
        with pytest.raises(RuntimeError, match="mid-clip"):
            eng_sq.step(f16_sq[1], p8_sq[1], p4_sq[1], (64, 64), has_prompt=torch.zeros_like(hp_sq))
        eng_sq.reset(1, 2, 4, 4, (64, 64), "cpu", dtype=torch.float32)
        o_sq_reused = eng_sq.step(f16_sq[0], p8_sq[0], p4_sq[0], (64, 64), prompt_mask=pm_sq, has_prompt=hp_sq)
        pk_reused = eng_sq.state.prompt_k.clone()
    with G.G28B2StaticPropagatorGraphEngine(prop_sq, enc_sq, dec_sq, cuda_graph=False) as eng_sq_fresh:
        eng_sq_fresh.reset(1, 2, 4, 4, (64, 64), "cpu", dtype=torch.float32)
        o_sq_fresh = eng_sq_fresh.step(f16_sq[0], p8_sq[0], p4_sq[0], (64, 64), prompt_mask=pm_sq, has_prompt=hp_sq)
        pk_fresh = eng_sq_fresh.state.prompt_k.clone()
    assert torch.equal(o_sq_reused["logits"], o_sq_fresh["logits"])
    assert torch.equal(pk_reused, pk_fresh)

    # 5. [P1-5] Mutable execution policies (`QM.loop_k_context`, `MemV2.ptr_stride`, `Base.mem_update_stride`)!
    m_pol = _build_mini_slimb_128m_qm(d_model=64, head_dim=32, with_qm=True, device="cpu", dtype=torch.float32)
    with G.G28B2SlimB128MStreamEngine(m_pol, cfg_inf) as eng_qm_pol:
        _ = eng_qm_pol.reset(fr_inf1[:, 0], pm_inf)
        with m_pol.qm_refiner.loop_k_context(1):
            with pytest.raises(RuntimeError, match="mid-clip"):
                eng_qm_pol.step(fr_inf1[:, 1], frame_idx=1)
            o_k1_reused = eng_qm_pol.run_clip(fr_inf2, pm_inf)
        with m_pol.qm_refiner.loop_k_context(1), G.G28B2SlimB128MStreamEngine(m_pol, cfg_inf) as eng_qm_k1_fresh:
            o_k1_fresh = eng_qm_k1_fresh.run_clip(fr_inf2, pm_inf)
        assert torch.equal(o_k1_reused["qm_coarse_logits"], o_k1_fresh["qm_coarse_logits"])
        assert torch.equal(o_k1_reused["mask_logits"], o_k1_fresh["mask_logits"])

    prop_v2_pol = tma.MemoryBankAttentionPropagatorV2(
        mem_dim=32, num_layers=1, num_heads=4, max_recent_frames=2,
        max_long_frames=2, long_term_stride=2, max_ptr_history=6, ptr_stride=2, num_object_slots=4,
    ).eval()
    with G.G28B2StaticPropagatorGraphEngine(prop_v2_pol, enc_sq, dec_sq, cuda_graph=False) as eng_v2p:
        eng_v2p.reset(1, 2, 4, 4, (64, 64), "cpu", dtype=torch.float32)
        for t in range(3):
            _ = eng_v2p.step(
                f16_sq[t], p8_sq[t], p4_sq[t], (64, 64),
                prompt_mask=(pm_sq if t == 0 else None),
                has_prompt=(hp_sq if t == 0 else torch.zeros_like(hp_sq)),
            )
        prop_v2_pol.ptr_stride = 1
        eng_v2p.reset(1, 2, 4, 4, (64, 64), "cpu", dtype=torch.float32)
        for t in range(3):
            _ = eng_v2p.step(
                f16_sq[t], p8_sq[t], p4_sq[t], (64, 64),
                prompt_mask=(pm_sq if t == 0 else None),
                has_prompt=(hp_sq if t == 0 else torch.zeros_like(hp_sq)),
            )
        eng_v2p.mem_update_stride = 2
        with pytest.raises(RuntimeError, match="mid-clip"):
            eng_v2p.step(f16_sq[0], p8_sq[0], p4_sq[0], (64, 64), has_prompt=torch.zeros_like(hp_sq))

    # 6. [P1-6] Device migration clears device-bound `_last_done_event`, `_last_stream_id`, & `_recorded_stream_ids`!
    class _FakeBoundEvent:
        def __init__(self, dev: torch.device) -> None:
            self.dev = dev
            self.synced = 0

        def synchronize(self) -> None:
            self.synced += 1

    with G.G28B2SlimB128MStreamEngine(m_pol, cfg_inf) as eng_dm1:
        ev0 = _FakeBoundEvent(torch.device("cuda", 0))
        eng_dm1._bound_device = torch.device("cuda", 0)
        eng_dm1._last_done_event = ev0  # type: ignore[assignment]
        eng_dm1._last_event_device = torch.device("cuda", 0)
        eng_dm1._last_stream_id = 12345
        eng_dm1._recorded_stream_ids.add(12345)
        eng_dm1._handle_device_migration_locked(torch.device("cuda", 1))
        assert ev0.synced >= 1
        assert eng_dm1._last_done_event is None
        assert eng_dm1._last_event_device is None
        assert eng_dm1._last_stream_id is None
        assert len(eng_dm1._recorded_stream_ids) == 0
        assert eng_dm1._bound_device == torch.device("cuda", 1)

    with G.G28B2StaticPropagatorGraphEngine(prop_v2_pol, enc_sq, dec_sq, cuda_graph=False) as eng_dm2:
        ev2 = _FakeBoundEvent(torch.device("cuda", 0))
        eng_dm2._bound_device = torch.device("cuda", 0)
        eng_dm2._last_done_event = ev2  # type: ignore[assignment]
        eng_dm2._last_event_device = torch.device("cuda", 0)
        eng_dm2._last_stream_id = 67890
        eng_dm2._recorded_stream_ids.add(67890)
        eng_dm2._handle_device_migration_locked(torch.device("cuda", 1))
        assert ev2.synced >= 1
        assert eng_dm2._last_done_event is None
        assert eng_dm2._last_event_device is None
        assert eng_dm2._last_stream_id is None
        assert len(eng_dm2._recorded_stream_ids) == 0
        assert eng_dm2._bound_device == torch.device("cuda", 1)

    # 7. [P2-1] `_copy_state_tree_inplace` recursive container & pointer-identity preservation + atomic rollback!
    @dataclasses.dataclass
    class _NestedSt:
        d: dict[str, Any]
        lst: list[torch.Tensor]
        tup: tuple[torch.Tensor, int]

    t_d0 = torch.zeros(2, 3)
    t_l0 = torch.zeros(4)
    t_p0 = torch.zeros(2)
    dst_tree = {"root": _NestedSt(d={"a": t_d0, "n": 1}, lst=[t_l0], tup=(t_p0, 7))}
    src_ok = {"root": _NestedSt(d={"a": torch.ones(2, 3), "n": 9}, lst=[torch.full((4,), 3.0)], tup=(torch.full((2,), 5.0), 7))}
    d_id, lst_id, tup_id = id(dst_tree["root"].d), id(dst_tree["root"].lst), id(dst_tree["root"].tup)
    ptr_d0, ptr_l0, ptr_p0 = t_d0.data_ptr(), t_l0.data_ptr(), t_p0.data_ptr()
    assert G.G28B2StaticPropagatorGraphEngine._copy_state_tree_inplace(dst_tree, src_ok) is True
    assert id(dst_tree["root"].d) == d_id and id(dst_tree["root"].lst) == lst_id and id(dst_tree["root"].tup) == tup_id
    assert t_d0.data_ptr() == ptr_d0 and t_l0.data_ptr() == ptr_l0 and t_p0.data_ptr() == ptr_p0
    assert torch.equal(t_d0, torch.ones(2, 3)) and dst_tree["root"].d["n"] == 9
    # Mismatched deep shape must fail atomically WITHOUT partially mutating earlier leaves!
    src_bad = {"root": _NestedSt(d={"a": torch.full((2, 3), 99.0), "n": 42}, lst=[torch.zeros(5)], tup=(torch.zeros(2), 7))}
    assert G.G28B2StaticPropagatorGraphEngine._copy_state_tree_inplace(dst_tree, src_bad) is False
    assert torch.equal(t_d0, torch.ones(2, 3)) and dst_tree["root"].d["n"] == 9

    # 8. [P2-2] & [P2-3] `apply_eval_mem_policy_inplace` requires int64 timestamps & exact `(B, K, H, W)` `probs`!
    fk_2 = torch.zeros(2, 2, 1, 4, 8)
    fv_2 = torch.zeros(2, 2, 1, 4, 8)
    fval_2 = torch.zeros(2, 2, 1, dtype=torch.bool)
    fstep_64 = torch.full((2, 2, 1), -1, dtype=torch.int64)
    pstep_64 = torch.zeros(2, 2, dtype=torch.int64)
    fqual_2 = torch.full((2, 2, 1), -1.0)
    nk_2 = torch.ones(2, 2, 1, 4, 8)
    wm_2 = torch.ones(2, 2, dtype=torch.bool)
    cs_2 = torch.tensor([10], dtype=torch.int64)
    with pytest.raises(TypeError, match="int64"):
        G.apply_eval_mem_policy_inplace(
            policy="spread", min_gap=2, static_fifo_k=fk_2, static_fifo_v=fv_2, static_fifo_valid=fval_2,
            static_fifo_step=torch.zeros(2, 2, 1, dtype=torch.int32), static_prompt_step=pstep_64,
            static_fifo_qual=fqual_2, new_k_slot=nk_2, new_v_slot=nk_2, hp_mask=wm_2, wrote_mask=wm_2, cur_step_t=cs_2,
        )
    for bad_probs in (torch.ones(1, 2, 8, 8), torch.ones(3, 2, 8, 8)):
        with pytest.raises(ValueError, match="probs"):
            G.apply_eval_mem_policy_inplace(
                policy="quality", min_gap=2, static_fifo_k=fk_2, static_fifo_v=fv_2, static_fifo_valid=fval_2,
                static_fifo_step=fstep_64, static_prompt_step=pstep_64, static_fifo_qual=fqual_2,
                new_k_slot=nk_2, new_v_slot=nk_2, hp_mask=wm_2, wrote_mask=wm_2, cur_step_t=cs_2, probs=bad_probs,
            )
        assert float(fk_2.abs().max()) == 0.0 and int(fstep_64.max()) == -1  # 0 partial mutation!

    # 9. [P2-4] Zero caller cache growth (`GDN2._rope_tables` & `FlowGuidedS8AnchorCorr._grid_cache`) across geometries!
    cfg_fields = {f.name for f in dataclasses.fields(VOSModelConfig)}
    m_cache = build_vos_model(
        SLIMB_IC2_128M_BASE_PRESET,
        **{
            k: v
            for k, v in {
                "d_model": 64, "d_ff": 160, "head_dim": 32, "kernel_groups": 8, "decoder_dim": 32,
                "corr_feat_dim": 16, "corr_out_dim": 16, "corr_mid_dim": 16, "corr_mid_out_dim": 16,
                "mf_bank_dim": 32, "num_registers": 0, "delta_num_anchors": 0,
                "use_s8_anchor_corr": True, "causal_temporal": True,
                "spatial_temporal_mode": "2d_plus_1d_causal", "use_value_resid": True,
            }.items()
            if k in cfg_fields
        },
    ).eval()
    gdn_blocks = [b.mixer for b in m_cache.blocks if getattr(b, "kind", "") == "G"]
    for gb in gdn_blocks:
        gb._rope_tables.clear()
    assert m_cache.decoder.s8_anchor_corr is not None
    m_cache.decoder.s8_anchor_corr._grid_cache.clear()
    with G.G28B2SlimB128MStreamEngine(m_cache, cfg_inf) as eng_cache:
        _ = eng_cache.run_clip(torch.randn(1, 2, 3, 64, 64), (torch.rand(1, 1, 64, 64) > 0.5).float())
        _ = eng_cache.run_clip(torch.randn(1, 2, 3, 80, 96), (torch.rand(1, 1, 80, 96) > 0.5).float())
    assert all(len(gb._rope_tables) == 0 for gb in gdn_blocks)
    assert len(m_cache.decoder.s8_anchor_corr._grid_cache) == 0

    # 10. [P2-5] & [P2-6] Fail-closed `audit_g28b2_ptx_sm103a` metadata checks & `G17` vs `second_opt` provenance!
    bad_ptx_dir = tmp_path / "bad_tri"
    bad_ptx_dir.mkdir(parents=True)
    p_orphan = bad_ptx_dir / "_g28b2_orphan.ptx"
    p_orphan.write_text(".version 8.8\n.target sm_103a\n.address_size 64\n.visible .entry _g28b2_orphan() { ret; }\n")
    with pytest.raises(RuntimeError, match="Missing required sibling"):
        G.audit_g28b2_ptx_sm103a(scratch_dir=tmp_path, triton_cache_dir=bad_ptx_dir)
    (bad_ptx_dir / "_g28b2_orphan.json").write_text("{corrupt_json")
    with pytest.raises(RuntimeError, match="Corrupt sibling PTX metadata"):
        G.audit_g28b2_ptx_sm103a(scratch_dir=tmp_path, triton_cache_dir=bad_ptx_dir)
    (bad_ptx_dir / "_g28b2_orphan.json").write_text('{"shared": true}')
    with pytest.raises(RuntimeError, match="Invalid dynamic SMEM"):
        G.audit_g28b2_ptx_sm103a(scratch_dir=tmp_path, triton_cache_dir=bad_ptx_dir)
    with pytest.raises(FileNotFoundError):
        G.audit_g28b2_ptx_sm103a(scratch_dir=tmp_path, triton_cache_dir=tmp_path / "nonexistent_dir")
    assert G._is_bench_reference_ptx("_g17_smx_div", "") is True
    assert G._is_bench_reference_ptx("other", '.file 1 "/path/g17_phase9_128m_stream_gate.py"\n') is True
    assert G._is_bench_reference_ptx("triton_anchor_cv_q2", '.file 1 "/path/corr_kernels.py"\n') is False


def test_v4_dual_audit_closures_cpu(tmp_path: Path) -> None:
    """Comprehensive CPU regression suite closing all `5 [P1] + 7 [P2]` findings from `#3277` and `#3278`."""
    import math as _math
    from second_opt.vos.models import CorrHyena4DV3

    torch.manual_seed(404)
    cfg_fields = {f.name for f in dataclasses.fields(VOSModelConfig)}

    # 1. [P1-A1] & [P2-A1] GDN2/FA3D `set_fov_norm_rope()` detection + safe diagnostic hooks/tuples
    m_rope = _build_mini_slimb_128m_qm(d_model=64, head_dim=32, with_qm=False)
    frames_r = torch.randn(1, 5, 3, 48, 64)  # non-square (Hp=3, Wp=4) so ref_hw=(31, 41) actively shifts RoPE!
    pm_r = (torch.rand(1, 1, 48, 64) > 0.5).float()
    cfg_r = G.G28B2StreamConfig(k_mem=4, use_qm=False, cuda_graph=False, compile_regions=False)

    class _RaisingEq:
        def __eq__(self, _other: object) -> bool:
            raise RuntimeError("custom __eq__ must never be invoked by _compute_modules_signature")

    with G.G28B2SlimB128MStreamEngine(m_rope, cfg_r) as eng_r:
        _ = eng_r.reset(frames_r[:, 0], pm_r)
        _ = eng_r.step(frames_r[:, 1])

        # [P2-A1] Benign diagnostic hook incrementing `calls += 1` + Tensor/custom tuples must NOT crash or reject!
        w_diag = m_rope.blocks[0].mixer.wq
        w_diag.calls = 0  # type: ignore[attr-defined]
        w_diag.metrics = ((torch.ones(2),),)  # type: ignore[attr-defined]
        w_diag.custom_probe = (_RaisingEq(),)  # type: ignore[attr-defined]
        def _on_w_diag(mod: nn.Module, _i: Any, _o: Any) -> None:
            setattr(mod, "calls", int(getattr(mod, "calls", 0)) + 1)
            setattr(mod, "metrics", ((torch.ones(2),),))
            setattr(mod, "custom_probe", (_RaisingEq(),))

        h_diag = w_diag.register_forward_hook(_on_w_diag)
        try:
            _ = eng_r.step(frames_r[:, 2])
            assert int(getattr(w_diag, "calls", 0)) == 1
        finally:
            h_diag.remove()

        # [P1-A1] Public `GDN2.set_fov_norm_rope(True, (31, 41))` mid-clip MUST reject with RuntimeError!
        gdn_mixers = [b.mixer for b in m_rope.blocks if getattr(b, "kind", "") == "G"]
        assert len(gdn_mixers) >= 1
        for gm in gdn_mixers:
            gm.set_fov_norm_rope(True, (31, 41))
        with pytest.raises(RuntimeError, match="changed mid-clip"):
            eng_r.step(frames_r[:, 3])

        # After reset(), new FOV-RoPE policy takes effect and matches a brand-new engine to < 1e-6!
        out_reused = eng_r.run_clip(frames_r, pm_r)["mask_logits"]
    with G.G28B2SlimB128MStreamEngine(m_rope, cfg_r) as eng_fresh_r:
        out_fresh = eng_fresh_r.run_clip(frames_r, pm_r)["mask_logits"]
    assert float((out_reused - out_fresh).abs().max().item()) < 1e-6

    # 2. [P1-C1] & [P2-C6] 2-byte-offset contiguous `q_bnc` 16B alignment materializer + clean `do_not_specialize`
    raw_q_cpu = torch.randn(1 + 2 * 16 * 64, dtype=torch.bfloat16)
    unaligned_q_cpu = raw_q_cpu[1:].view(2, 16, 64)
    assert unaligned_q_cpu.is_contiguous() and (int(unaligned_q_cpu.data_ptr()) % 16 != 0)
    aligned_q_cpu = G._materialize_clean_contig_aligned16(unaligned_q_cpu)
    assert int(aligned_q_cpu.data_ptr()) % 16 == 0 and torch.equal(aligned_q_cpu, unaligned_q_cpu)
    if G._HAS_TRITON:
        no_spec = getattr(G._g28b2_mf_slot_write_kernel, "do_not_specialize", ())
        assert "DYN_CAP" not in [str(x) for x in no_spec]

    # 3. [P1-C2] Walnut FV3 `inward_logit_scale` & `scale_norm_dustbin` (`N = 16 != 1024`) parity
    m_fv3 = build_vos_model(
        SLIMB_IC2_128M_BASE_PRESET,
        **{
            k: v
            for k, v in {
                "d_model": 64, "d_ff": 160, "head_dim": 32, "kernel_groups": 8, "decoder_dim": 32,
                "corr_feat_dim": 16, "corr_out_dim": 16, "corr_mid_dim": 16, "corr_mid_out_dim": 16,
                "mf_bank_dim": 32, "num_registers": 0, "delta_num_anchors": 0,
                "inward_logit_scale": True, "mfbank_inward_logit_scale": True, "scale_norm_dustbin": True,
                "use_iter_corr_2pass": True, "use_fast_ic2": True, "use_dual_path_s4": True,
                "use_s8_anchor_corr": True, "causal_temporal": True,
                "spatial_temporal_mode": "2d_plus_1d_causal", "use_value_resid": True,
                "mid_requery_idx": 3, "tap_indices": (3, 7),
            }.items()
            if k in cfg_fields
        },
    ).eval()
    assert m_fv3.mid_corr_block is not None and m_fv3.mid_corr_block.mf_bank is not None
    assert m_fv3.decoder.s8_anchor_corr is not None
    m_fv3.mid_corr_block.mf_bank.causal_best = True
    m_fv3.mid_corr_block.mf_bank.logit_scale.data.fill_(-1.5)  # exercises inward [1.0, 50.0] min=1.0 clamp!
    m_fv3.decoder.s8_anchor_corr.logit_scale.data.fill_(_math.log(48.0))  # exercises [1.0, 50.0] vs 40.0 clamp!
    for p_m in m_fv3.mid_corr_block.mid_proj_back.parameters():
        p_m.data.normal_(0.0, 0.1)
    for p_s in m_fv3.decoder.s8_anchor_corr.fuse.parameters():
        p_s.data.normal_(0.0, 0.1)
    if "mfbank_inward_logit_scale" in cfg_fields and "scale_norm_dustbin" in cfg_fields:
        x_fv3 = torch.randn(1, 3, 3, 64, 64)
        pm_fv3 = (torch.rand(1, 1, 64, 64) > 0.5).float()
        with torch.no_grad():
            full_fv3 = m_fv3(x_fv3, pm_fv3)["mask_logits"]
            with G.G28B2SlimB128MStreamEngine(m_fv3, cfg_r) as eng_fv3:
                stream_fv3 = eng_fv3.run_clip(x_fv3, pm_fv3)["mask_logits"]
        assert float((full_fv3 - stream_fv3).abs().max().item()) < 1e-5
    else:
        # On legacy `b300_400m_scratch/src`, verify enabling `inward_logit_scale` & `scale_norm_dustbin` shifts outputs cleanly
        x_fv3 = torch.randn(1, 2, 3, 64, 64)
        pm_fv3 = (torch.rand(1, 1, 64, 64) > 0.5).float()
        with G.G28B2SlimB128MStreamEngine(m_fv3, cfg_r) as eng_legacy:
            out_leg0 = eng_legacy.run_clip(x_fv3, pm_fv3)["mask_logits"]
        m_fv3.mid_corr_block.mf_bank.inward_logit_scale = True  # type: ignore[attr-defined]
        m_fv3.mid_corr_block.mf_bank.scale_norm_dustbin = True  # type: ignore[attr-defined]
        m_fv3.decoder.s8_anchor_corr.inward_logit_scale = True  # type: ignore[attr-defined]
        with G.G28B2SlimB128MStreamEngine(m_fv3, cfg_r) as eng_fv3_emu:
            out_leg1 = eng_fv3_emu.run_clip(x_fv3, pm_fv3)["mask_logits"]
        assert float((out_leg0 - out_leg1).abs().max().item()) > 1e-4

    # 4. [P1-C3] Upfront fail-fast validation on unsupported Part 1 CorrHyena4DV3 & Part 2 Propagator configurations
    base_vcfg = dict(
        d_model=64, d_ff=160, n_layers=4, layer_pattern="HGAA", head_dim=32, kernel_groups=8,
        causal_temporal=True, spatial_temporal_mode="2d_plus_1d_causal",
        num_registers=0, delta_num_anchors=0,
    )
    for bad_override in (
        {"num_registers": 4},
        {"delta_num_anchors": 4},
        {"use_ptr_dist_bank": True, "corr_mid_requery": True},
        {"vis_pre_head": True, "corr_mid_requery": True},
        {"use_s4_occ_iou_head": True},
        {"use_pointrend": True},
        {"use_roi_refiner": True},
        {"use_occ_head_v2": True},
    ):
        filt_kw = {k: v for k, v in {**base_vcfg, **bad_override}.items() if k in cfg_fields}
        if not all(k in cfg_fields for k in bad_override):
            continue
        m_bad = CorrHyena4DV3(VOSModelConfig(**filt_kw)).eval()
        with pytest.raises((ValueError, NotImplementedError)):
            G.G28B2SlimB128MStreamEngine(m_bad, cfg_r)

    # Also test attribute-level mixer/decoder unsupported flags (`use_m3`, `use_occ_freeze`, `asym_kv_topk_k`, `short_conv`, `ring_proto_s4`)
    for mut_fn in (
        lambda mm: setattr(mm.decoder, "ring_proto_s4", nn.Identity()),
        lambda mm: setattr(next(b.mixer for b in mm.blocks if b.kind == "G"), "use_m3", True),
        lambda mm: setattr(next(b.mixer for b in mm.blocks if b.kind == "G"), "use_occ_freeze", True),
        lambda mm: setattr(next(b.mixer for b in mm.blocks if b.kind == "A"), "asym_kv_topk_k", 4),
        lambda mm: setattr(next(b.mixer for b in mm.blocks if b.kind == "H"), "short_conv", None),
        lambda mm: setattr(mm, "attnres_mode", "block"),
        lambda mm: setattr(mm.decoder, "use_convex_upsample", True),
        lambda mm: setattr(mm.decoder, "use_pixelshuffle_4x", True),
        lambda mm: setattr(mm.decoder, "s8_win_fusion", nn.Identity()),
        lambda mm: setattr(mm.decoder, "s8_recmem", nn.Identity()),
    ):
        m_mut_bad = _build_mini_slimb_128m_qm(d_model=64, head_dim=32, with_qm=False)
        mut_fn(m_mut_bad)
        with pytest.raises((ValueError, NotImplementedError)):
            G.G28B2SlimB128MStreamEngine(m_mut_bad, cfg_r)

    mods = G.load_hyena128m_propagator_modules()
    tma, comp = mods["temporal_mem_attn"], mods["components"]
    enc_sh = comp.SharedMaskValueEncoder(mem_dim=32).eval()
    enc_ca = comp.CompAwareMaskValueEncoder(mem_dim=32).eval()
    dec_sh = comp.SharedHighResMaskDecoder(mem_dim=32, p8_dim=16, p4_dim=8).eval()
    dec_s8 = comp.PS4xS8CorrMaskDecoder(mem_dim=32, p8_dim=16, p4_dim=8).eval()
    dec_mm = comp.MultiMaskUncIterCorr2PassMaskDecoder(mem_dim=32, p8_dim=16, p4_dim=8).eval()
    for bad_prop_cls in (
        tma.MemoryBankAttentionPropagatorCorr16,
        tma.MemoryBankAttentionPropagatorMFCorr16,
        tma.MemoryBankAttentionPropagatorDiscMFCorr16,
        tma.MemoryBankAttentionPropagatorObjPtr,
        tma.MemoryBankAttentionPropagatorMemQuality,
        tma.MemoryBankAttentionPropagatorMultiMask,
        tma.MemoryBankAttentionPropagatorMemV3,
    ):
        with pytest.raises((ValueError, NotImplementedError)):
            G.G28B2StaticPropagatorGraphEngine(bad_prop_cls(mem_dim=32, num_layers=1, num_heads=2).eval(), enc_sh, dec_sh)
    prop_base = tma.MemoryBankAttentionPropagator(mem_dim=32, num_layers=1, num_heads=2).eval()
    with pytest.raises((ValueError, NotImplementedError)):
        G.G28B2StaticPropagatorGraphEngine(prop_base, enc_ca, dec_sh)
    with pytest.raises((ValueError, NotImplementedError)):
        G.G28B2StaticPropagatorGraphEngine(prop_base, enc_sh, dec_s8)
    prop_s8 = tma.MemoryBankAttentionPropagatorS8Corr(mem_dim=32, num_layers=1, num_heads=2, p8_dim=16, corr_s8_dim=8).eval()
    with pytest.raises((ValueError, NotImplementedError)):
        G.G28B2StaticPropagatorGraphEngine(prop_s8, enc_ca, dec_mm)
    prop_ms8_chk = tma.MemoryBankAttentionPropagatorMS8Corr(mem_dim=32, num_layers=1, num_heads=2, p8_dim=16, corr_s8_dim=8).eval()
    with pytest.raises((ValueError, NotImplementedError)):
        G.G28B2StaticPropagatorGraphEngine(prop_ms8_chk, enc_ca, dec_s8)
    with pytest.raises(TypeError):
        with G.G28B2StaticPropagatorGraphEngine(prop_base, enc_sh, dec_sh, cuda_graph=False) as p_bad_dt:
            p_bad_dt.reset(1, 2, 4, 4, (64, 64), "cpu", dtype=torch.float64)

    # 5. [P1-C4] Mixed frame/module dtypes & `autocast` on CPU (Part 1 & Part 2 default `reset()`)
    for m_dt, f_dt, use_ac in (
        (torch.float32, torch.bfloat16, True),
        (torch.float32, torch.bfloat16, False),
        (torch.bfloat16, torch.float32, False),
        (torch.float64, torch.float32, False),
    ):
        m_mix = _build_mini_slimb_128m_qm(d_model=64, head_dim=32, with_qm=True, dtype=m_dt)
        x_mix = torch.randn(1, 3, 3, 64, 64, dtype=f_dt)
        pm_mix = (torch.rand(1, 1, 64, 64) > 0.5).float()
        with (
            G.G28B2SlimB128MStreamEngine(m_mix, G.G28B2StreamConfig(k_mem=4, cuda_graph=False, compile_regions=False)) as eng_mix,
            torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_ac),
        ):
            out_mix = eng_mix.run_clip(x_mix, pm_mix)["mask_logits"]
        exp_dt = torch.bfloat16 if use_ac else m_dt
        assert out_mix.dtype == exp_dt and torch.isfinite(out_mix.float()).all()

    with G.G28B2StaticPropagatorGraphEngine(prop_base, enc_sh, dec_sh, cuda_graph=False) as peng_fp32:
        # Default `dtype=None` on float32 modules + diagnostic hook counter (`[P2-A1]`)!
        peng_fp32.reset(1, 2, 4, 4, (64, 64), "cpu")
        prop_base.key_enc.calls = 0  # type: ignore[attr-defined]
        hh_p = prop_base.key_enc.register_forward_hook(
            lambda mod, _i, _o: setattr(mod, "calls", int(getattr(mod, "calls", 0)) + 1)
        )
        try:
            o_p0 = peng_fp32.step(
                torch.randn(1, 32, 4, 4), torch.randn(1, 16, 8, 8), torch.randn(1, 8, 16, 16), (64, 64),
                prompt_mask=torch.ones(1, 2, 64, 64), has_prompt=torch.tensor([[True, False]]),
            )
            o_p1 = peng_fp32.step(
                torch.randn(1, 32, 4, 4), torch.randn(1, 16, 8, 8), torch.randn(1, 8, 16, 16), (64, 64),
                prompt_mask=None, has_prompt=torch.tensor([[False, False]]),
            )
            assert o_p0["logits"].dtype == torch.float32 and o_p1["logits"].dtype == torch.float32
            assert int(getattr(prop_base.key_enc, "calls", 0)) == 2
        finally:
            hh_p.remove()
        # Explicit `dtype=torch.bfloat16` on float32 modules also succeeds via internal autocast!
        peng_fp32.reset(1, 2, 4, 4, (64, 64), "cpu", dtype=torch.bfloat16)
        o_pbf = peng_fp32.step(
            torch.randn(1, 32, 4, 4), torch.randn(1, 16, 8, 8), torch.randn(1, 8, 16, 16), (64, 64),
            prompt_mask=torch.ones(1, 2, 64, 64), has_prompt=torch.tensor([[True, False]]),
        )
        assert o_pbf["logits"].dtype == torch.bfloat16 and torch.isfinite(o_pbf["logits"].float()).all()

    # 6. [P2-A2] Failed `event.synchronize()` on device migration MUST propagate & preserve old event/state
    class _BrokenEvent:
        def __init__(self) -> None:
            self.attempts = 0

        def synchronize(self) -> None:
            self.attempts += 1
            raise RuntimeError("simulated device sync failure")

    m_mig = _build_mini_slimb_128m_qm(d_model=64, head_dim=32, with_qm=False)
    with G.G28B2SlimB128MStreamEngine(m_mig, cfg_r) as eng_mig:
        bev1 = _BrokenEvent()
        eng_mig._last_done_event = bev1  # type: ignore[assignment]
        eng_mig._last_event_device = torch.device("cuda", 0)
        eng_mig._bound_device = torch.device("cuda", 0)
        with pytest.raises(RuntimeError, match="simulated device sync failure"):
            eng_mig.reset()
        assert bev1.attempts == 1 and eng_mig._last_done_event is bev1 and eng_mig._bound_device == torch.device("cuda", 0)

    with G.G28B2StaticPropagatorGraphEngine(prop_base, enc_sh, dec_sh, cuda_graph=False) as peng_mig:
        bev2 = _BrokenEvent()
        peng_mig._last_done_event = bev2  # type: ignore[assignment]
        peng_mig._last_event_device = torch.device("cuda", 0)
        peng_mig._bound_device = torch.device("cuda", 0)
        with pytest.raises(RuntimeError, match="simulated device sync failure"):
            peng_mig.reset(1, 2, 4, 4, (64, 64), "cpu")
        assert bev2.attempts == 1 and peng_mig._last_done_event is bev2 and peng_mig._bound_device == torch.device("cuda", 0)

    # 7. [P2-A3] `_copy_state_tree_inplace` atomic checks (expanded views, frozen dataclasses, duplicate dst, cross-tree swap)
    cp_fn = G.G28B2StaticPropagatorGraphEngine._copy_state_tree_inplace
    d0 = torch.zeros(1)
    assert cp_fn([d0, torch.zeros(1).expand(2)], [torch.ones(1), torch.ones(2)]) is False
    assert float(d0.item()) == 0.0  # 0 partial mutation!

    @dataclasses.dataclass(frozen=True)
    class _FrozenLeaf:
        t: torch.Tensor
        tag: int

    fz_dst = _FrozenLeaf(torch.zeros(2), 1)
    assert cp_fn(fz_dst, _FrozenLeaf(torch.ones(2), 2)) is False
    assert float(fz_dst.t.abs().max().item()) == 0.0  # 0 partial mutation & no FrozenInstanceError!
    assert cp_fn(fz_dst, _FrozenLeaf(torch.full((2,), 3.0), 1)) is True
    assert torch.equal(fz_dst.t, torch.full((2,), 3.0))

    dup_t = torch.zeros(2)
    assert cp_fn([dup_t, dup_t], [torch.ones(2), torch.full((2,), 2.0)]) is False
    assert float(dup_t.abs().max().item()) == 0.0

    ta, tb = torch.tensor([0]), torch.tensor([1])
    assert cp_fn([ta, tb], [tb, ta]) is True
    assert int(ta.item()) == 1 and int(tb.item()) == 0  # atomic swap without `[1, 1]` aliasing clobber!

    @dataclasses.dataclass
    class _MutPair:
        step_idx: int

    pa, pb = _MutPair(1), _MutPair(2)
    assert cp_fn([pa, pb], [pb, pa]) is True
    assert (pa.step_idx, pb.step_idx) == (2, 1)

    # List-valued `tap_indices` mutation mid-clip must reject (`[P1-1 v5]`)
    m_tap = _build_mini_slimb_128m_qm(d_model=64, head_dim=32, with_qm=False)
    m_tap.tap_indices = [3, 7]
    with G.G28B2SlimB128MStreamEngine(m_tap, cfg_r) as eng_tap:
        _ = eng_tap.reset(frames_r[:, 0], pm_r)
        m_tap.tap_indices[0] = 2
        with pytest.raises(RuntimeError, match="changed mid-clip"):
            eng_tap.step(frames_r[:, 1])

    # 8. [P2-A4] `apply_eval_mem_policy_inplace` rejects non-int64 `cur_step_t` (`int32`, `float32`, `bool`)
    fk_t = torch.zeros((1, 2, 2, 4, 8))
    fv_t = torch.zeros((1, 2, 2, 4, 8))
    fval_t = torch.zeros((1, 2, 2), dtype=torch.bool)
    fstep_t = torch.full((1, 2, 2), -1, dtype=torch.int64)
    pstep_t = torch.zeros((1, 2), dtype=torch.int64)
    nk_t = torch.ones((1, 2, 1, 4, 8))
    wm_t = torch.ones((1, 2), dtype=torch.bool)
    for bad_cs in (
        torch.tensor([10], dtype=torch.int32),
        torch.tensor([-2147483588], dtype=torch.int32),
        torch.tensor([0.25], dtype=torch.float32),
        torch.tensor([True], dtype=torch.bool),
    ):
        with pytest.raises(TypeError, match="int64"):
            G.apply_eval_mem_policy_inplace(
                policy="spread", min_gap=3, static_fifo_k=fk_t, static_fifo_v=fv_t,
                static_fifo_valid=fval_t, static_fifo_step=fstep_t, static_prompt_step=pstep_t,
                static_fifo_qual=None, new_k_slot=nk_t, new_v_slot=nk_t, hp_mask=wm_t, wrote_mask=wm_t,
                cur_step_t=bad_cs,
            )
        assert int(fstep_t.max().item()) == -1 and float(fk_t.abs().max().item()) == 0.0

    # 9. [P2-A5] Duplicate-SHA PTX with conflicting `shared` metadata (`256 B` static + `4,096 B` vs `101,121 B` = `101,377 B > 101,376 B`) fails in BOTH orders!
    min_ptx = (
        ".version 8.8\n.target sm_103a\n.address_size 64\n"
        ".visible .entry _g28b2_dup_smem(.param .u64 p0) {\n"
        "  .reg .u32 %r<2>;\n"
        "  .shared .align 16 .b8 sbuf[256];\n"
        "  mov.u32 %r1, 0;\n"
        "  st.shared.u32 [sbuf], %r1;\n"
        "  ret;\n"
        "}\n"
    )
    for order_idx, (sh_a, sh_b) in enumerate(((4096, 101121), (101121, 4096))):
        dup_dir = tmp_path / f"dup_sha_{order_idx}"
        (dup_dir / "a").mkdir(parents=True)
        (dup_dir / "b").mkdir(parents=True)
        (dup_dir / "a" / "_g28b2_dup_smem.ptx").write_text(min_ptx)
        (dup_dir / "a" / "_g28b2_dup_smem.json").write_text(f'{{"shared": {sh_a}}}')
        (dup_dir / "b" / "_g28b2_dup_smem.ptx").write_text(min_ptx)
        (dup_dir / "b" / "_g28b2_dup_smem.json").write_text(f'{{"shared": {sh_b}}}')
        rep_dup = G.audit_g28b2_ptx_sm103a(scratch_dir=tmp_path, triton_cache_dir=dup_dir)
        assert rep_dup["max_smem_B"] == 101377 and rep_dup["pass"] is False

    # 10. [P2-C5] Inference-mode-constructed model preserves cached weights across unchanged `reset()` & invalidates on `.zero_()`
    with torch.inference_mode():
        m_inf2 = _build_mini_slimb_128m_qm(d_model=64, head_dim=32, with_qm=False)
    with G.G28B2SlimB128MStreamEngine(m_inf2, cfg_r) as eng_inf2:
        _ = eng_inf2.run_clip(frames_r[:, :2], pm_r)
        assert len(eng_inf2._hyena_w_cache) > 0
        hw_obj0 = next(iter(eng_inf2._hyena_w_cache.values()))
        eng_inf2.reset()
        assert next(iter(eng_inf2._hyena_w_cache.values())) is hw_obj0  # preserved across unchanged reset()!
        with torch.inference_mode():
            m_inf2.blocks[0].mixer.wq.weight.zero_()
        eng_inf2.reset()
        assert len(eng_inf2._hyena_w_cache) == 0  # invalidated immediately upon in-place inference weight mutation!


# =============================================================================
# 2. GB300 (`sm_103a`) Hardware Kernel Parity, `<= 128`-Reg MFBank PTX Gate, & CUDAGraph Tests
# =============================================================================


@requires_sm103
def test_sm103_kernels_and_mfbank_reg_cap_ptx_gate() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(103)

    # 1. Exercise RMSNorm & ReLU^2 at 512^2 (N=1024) & 1024^2 (N=4096) SlimB-128M trunk/MLP shapes
    for N in (1024, 4096):
        x = torch.randn(N, 1024, device=dev, dtype=torch.bfloat16)
        w = torch.randn(1024, device=dev, dtype=torch.bfloat16)
        y_rn = G.g28b2_rmsnorm(x, w, 1e-6)
        ref_rn = ((x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)) * w.float()).to(torch.bfloat16)
        assert (y_rn.float() - ref_rn.float()).abs().max().item() <= 1.6e-2

        h = torch.randn(N, 5120, device=dev, dtype=torch.bfloat16)
        y_r2 = G.g28b2_relu2(h)
        ref_r2 = F.relu(h.float()).square().to(torch.bfloat16)
        assert (y_r2.float() - ref_r2.float()).abs().max().item() <= 6.5e-2

    # 2. Exercise C=768 & C=1024 Hyena T=1 Pre-FFT & Post-FFT across 18 steps (crossing W_t=16 wrap-around)
    for C in (768, 1024):
        B, Hp, Wp, W_t = 1, 32, 32, 16
        C3 = 3 * C
        ring_pre_gpu = torch.zeros(2, B, Hp, Wp, C3, device=dev, dtype=torch.bfloat16)
        ring_pre_cpu = torch.zeros(2, B, Hp, Wp, C3, dtype=torch.bfloat16)
        ring_post_gpu = torch.zeros(W_t, B * Hp * Wp, C, device=dev, dtype=torch.bfloat16)
        ring_post_cpu = torch.zeros(W_t, B * Hp * Wp, C, dtype=torch.bfloat16)
        w2d = torch.randn(9, C3, device=dev) * 0.1
        b2d = torch.randn(C3, device=dev) * 0.05
        wt = torch.randn(3, C3, device=dev) * 0.1
        bt = torch.randn(C3, device=dev) * 0.05
        in_nw = torch.ones(C, device=dev, dtype=torch.bfloat16)
        out_nw = torch.ones(C, device=dev, dtype=torch.bfloat16)
        kt_table = (torch.randn(W_t, W_t, C, device=dev) * 0.1).contiguous()
        sc_t = (torch.randn(C, device=dev) * 0.05).contiguous()

        for t in range(18):
            qkv = torch.randn(B, Hp, Wp, C3, device=dev, dtype=torch.bfloat16)
            st_gpu = torch.tensor([t], device=dev, dtype=torch.int64)
            st_cpu = torch.tensor([t], dtype=torch.int64)
            zg, vg = G.g28b2_hyena_t1_pre_fft(qkv, ring_pre_gpu, w2d, b2d, wt, bt, in_nw, st_gpu, 1e-6)
            zc, vc = G.g28b2_hyena_t1_pre_fft(
                qkv.cpu(), ring_pre_cpu, w2d.cpu(), b2d.cpu(), wt.cpu(), bt.cpu(), in_nw.cpu(), st_cpu, 1e-6
            )
            assert _cos(zg.cpu(), zc) > 0.9999 and _cos(vg.cpu(), vc) > 0.9999
            yg = G.g28b2_hyena_t1_post_fft(zg, ring_post_gpu, kt_table, sc_t, vg, out_nw, st_gpu, 1e-6)
            yc = G.g28b2_hyena_t1_post_fft(
                zc, ring_post_cpu, kt_table.cpu(), sc_t.cpu(), vc, out_nw.cpu(), st_cpu, 1e-6
            )
            assert _cos(yg.cpu(), yc) > 0.9999

    # 3. Exercise low-register Flash MFBank T=1 at 512^2 (N=1024) & 1024^2 (N=4096), c_mf=128
    for N, K_slots, normalized in ((1024, 9, False), (4096, 10, False), (4096, 10, True)):
        q_mf = F.normalize(torch.randn(2, N, 128, device=dev), dim=-1).to(torch.bfloat16)
        k_mf = F.normalize(torch.randn(2, K_slots, N, 128, device=dev), dim=-1).to(torch.bfloat16)
        m_mf = torch.rand(2, K_slots, N, 2, device=dev, dtype=torch.float32)
        tp_mf = torch.tensor([2, 4], device=dev, dtype=torch.int32)
        tb_mf = torch.tensor([K_slots - 1, 0], device=dev, dtype=torch.int32)
        wp_mf = torch.tensor([0.85, 0.72], device=dev, dtype=torch.float32)
        wb_mf = torch.tensor([0.96, 0.91], device=dev, dtype=torch.float32)
        sc_mf = torch.tensor([14.0], device=dev, dtype=torch.float32)
        zd_mf = torch.tensor([1.2], device=dev, dtype=torch.float32)
        pm_mf = torch.rand(2, N, device=dev, dtype=torch.float32)
        out_gpu = G.g28b2_mf_bank_stream_t1(
            q_mf, k_mf, m_mf, tp_mf, tb_mf, wp_mf, wb_mf, sc_mf, zd_mf, pm_mf,
            scale_norm_dustbin=normalized,
        )
        out_ref = G.g28b2_mf_bank_stream_t1(
            q_mf.cpu(), k_mf.cpu(), m_mf.cpu(), tp_mf.cpu(), tb_mf.cpu(),
            wp_mf.cpu(), wb_mf.cpu(), sc_mf.cpu(), zd_mf.cpu(), pm_mf.cpu(),
        )
        assert _cos(out_gpu.cpu(), out_ref) > 0.9999
        assert (out_gpu.cpu().float() - out_ref.float()).abs().max().item() < 2e-2

    # 4. Exercise FA3D Q/KV BHLD staging + KV commit + MF slot write specializations via mini CUDA clip
    m_mini = _build_mini_slimb_128m_qm(d_model=128, head_dim=64, asym_kv_min_hw=2, with_qm=True, device=dev, dtype=torch.bfloat16)
    with G.G28B2SlimB128MStreamEngine(
        m_mini, G.G28B2StreamConfig(k_mem=4, mf_num_mature=2, cuda_graph=False, compile_regions=False)
    ) as eng_m:
        _ = eng_m.run_clip(
            torch.randn(2, 6, 3, 64, 64, device=dev, dtype=torch.bfloat16),
            (torch.rand(2, 1, 64, 64, device=dev) > 0.5).float(),
        )

    # 5. Live `sm_103a` PTX Hardware Gate (`0/0/0 B` spills under `-O3` & `RA2` AND `mf_bank_max_regs <= 128`!)
    _PTX_SCRATCH.mkdir(parents=True, exist_ok=True)
    rep = G.audit_g28b2_ptx_sm103a(scratch_dir=_PTX_SCRATCH)
    assert rep["n_unique_ptx"] >= 10
    assert rep["all_target_sm103a"] is True
    assert rep["worst_spill_or_stack_B"] == 0, f"Non-zero PTX spill/stack detected: {rep}"
    assert rep["max_smem_B"] <= G.SMEM_CAP_BYTES
    assert rep["total_atomics"] == 0
    assert rep["total_div64"] == 0
    assert rep["total_divergent_barriers"] == 0
    assert 0 < rep["mf_bank_max_regs"] <= G.MF_BANK_REG_CAP, (
        f"MFBank exceeded 128-reg occupancy budget: {rep['mf_bank_max_regs']} > {G.MF_BANK_REG_CAP}"
    )
    assert rep["pass"] is True


@requires_sm103
def test_sm103_slimb_128m_cudagraph_parity_persistent_reset_and_zero_drift() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(2027)
    S = 256
    T = 18
    K_MEM = 6

    model = build_phase7_student_128m(dev, img_size=S, t_len=8, with_qm=True).to(dtype=torch.bfloat16).eval()
    for p_qm in model.qm_refiner.parameters():
        if float(p_qm.detach().abs().max()) == 0.0:
            p_qm.data.normal_(0.0, 0.02)
    del p_qm

    frames = torch.randn(1, T, 3, S, S, device=dev, dtype=torch.bfloat16)
    frames2 = torch.randn(1, T, 3, S, S, device=dev, dtype=torch.bfloat16)
    pm = torch.zeros(1, 1, S, S, device=dev, dtype=torch.float32)
    pm[:, :, S // 4 : 3 * S // 4, S // 4 : 3 * S // 4] = 1.0

    # Reference Phase7OnlineStreamer (ungraphed G17 baseline)
    ref_st = Phase7OnlineStreamer(
        model,
        Phase7StreamConfig(
            k_mem=K_MEM, kv_policy="two_timescale", use_qm=True,
            cuda_graph=False, compile_qm=False, use_nvsubq_fft=True,
        ),
    )
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ref_clip = [ref_st.reset(frames[:, 0], pm)]
        for t in range(1, T):
            ref_clip.append(ref_st.step(frames[:, t], frame_idx=t))

    cfg_eager = G.G28B2StreamConfig(
        k_mem=K_MEM, kv_policy="two_timescale", use_qm=True,
        cuda_graph=False, compile_regions=True, mf_num_mature=0, asym_kv_mode="match_causal_full",
    )
    cfg_cg = G.G28B2StreamConfig(
        k_mem=K_MEM, kv_policy="two_timescale", use_qm=True,
        cuda_graph=True, compile_regions=True, mf_num_mature=0, asym_kv_mode="match_causal_full",
    )

    G.reset_g28b2_stats()
    with G.G28B2FastPhase7Streamer(model, cfg_eager) as eng_e, G.G28B2FastPhase7Streamer(model, cfg_cg) as eng_g:
        out_e1 = eng_e.run_clip(frames, pm)

        # Clip 1 with CUDAGraph capture (move recorded test snapshots to CPU so test list itself doesn't accumulate VRAM!)
        alloc_post: list[int] = []
        resv_post: list[int] = []
        o0 = eng_g.reset(frames[:, 0], pm)
        assert o0 is not None
        g_ml1 = [o0["mask_logits"].cpu()]
        for t in range(1, T):
            o_t = eng_g.step(frames[:, t], frame_idx=t, clone_outputs=False)
            g_ml1.append(o_t["mask_logits"].detach().cpu())
            del o_t
            if t >= eng_g.graph_warmup_ticks + 2:
                alloc_post.append(torch.cuda.memory_allocated(dev))
                resv_post.append(torch.cuda.memory_reserved(dev))
        assert eng_g.graph_active
        cg_obj_id = id(eng_g._cg)
        caps_after_c1 = G.get_g28b2_stats()["cudagraph_captures"]
        assert caps_after_c1 == 1
        assert len(alloc_post) >= 8
        assert max(alloc_post) - min(alloc_post) == 0, f"Post-capture allocated drift: {alloc_post}"
        assert max(resv_post) - min(resv_post) == 0, f"Post-capture reserved drift: {resv_post}"

        cat_g1 = torch.cat(g_ml1, dim=1).to(dev)
        # 1. Exact 0.0 bitwise parity between graphed and ungraphed G28-B2 across full wrap-around!
        assert torch.equal(cat_g1, out_e1["mask_logits"])
        # 2. High BF16 parity vs reference Phase7OnlineStreamer across all T=18 frames!
        cat_ref = torch.cat([o["mask_logits"] for o in ref_clip], dim=1)
        assert _cos(cat_g1, cat_ref) > 0.999

        # 3. Persistent reset() on Clip 2: ZERO graph recapture (`id(_cg)` preserved!) + 0.0 diff vs brand-new fresh eager engine!
        out_e2 = eng_e.run_clip(frames2, pm)
        with G.G28B2FastPhase7Streamer(model, cfg_eager) as eng_e_fresh2:
            out_e2_fresh = eng_e_fresh2.run_clip(frames2, pm)
        out_g2 = eng_g.run_clip(frames2, pm)
        assert id(eng_g._cg) == cg_obj_id
        assert G.get_g28b2_stats()["cudagraph_captures"] == 1
        assert G.get_g28b2_stats()["persistent_graph_resets"] >= 1
        assert torch.equal(out_g2["mask_logits"], out_e2["mask_logits"])
        assert torch.equal(out_g2["mask_logits"], out_e2_fresh["mask_logits"])

        # 4. Cross-stream safety: stepping on an alternate CUDA stream matches default stream bitwise!
        alt_s = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(alt_s):
            out_g2_alt = eng_g.run_clip(frames2, pm)
        torch.cuda.current_stream(dev).wait_stream(alt_s)
        assert torch.equal(out_g2_alt["mask_logits"], out_e2["mask_logits"])

    # 5. Zero GPU parameter retention after close()
    del ref_st
    p_refs = [weakref.ref(p) for p in model.parameters()]
    del model
    gc.collect()
    gc.collect()
    assert sum(1 for r in p_refs if r() is not None) == 0


@requires_sm103
@pytest.mark.parametrize(
    "kind,policy,stride",
    [
        ("Base", "spread", 1),
        ("Base", "quality", 2),
        ("MemV2", "fifo", 2),
        ("MS8Corr", "spread", 1),
        ("MS8Corr", "quality", 2),
    ],
)
def test_sm103_static_propagator_cudagraph_capture_replay_and_persistent_reset(
    kind: str, policy: str, stride: int
) -> None:
    dev = torch.device("cuda")
    mods = G.load_hyena128m_propagator_modules()
    tma = mods["temporal_mem_attn"]
    comp = mods["components"]

    torch.manual_seed(55)
    B, K, D, H16, W16 = 2, 3, 64, 8, 8
    H, W = 128, 128
    T = 10
    dt = torch.bfloat16

    f16_a = torch.randn(T, B, D, H16, W16, device=dev, dtype=dt)
    p8_a = torch.randn(T, B, 32, H16 * 2, W16 * 2, device=dev, dtype=dt)
    p4_a = torch.randn(T, B, 16, H16 * 4, W16 * 4, device=dev, dtype=dt)
    f16_b = torch.randn(T, B, D, H16, W16, device=dev, dtype=dt)
    p8_b = torch.randn(T, B, 32, H16 * 2, W16 * 2, device=dev, dtype=dt)
    p4_b = torch.randn(T, B, 16, H16 * 4, W16 * 4, device=dev, dtype=dt)
    pm_seq = (torch.rand(T, B, K, H, W, device=dev) > 0.55).to(dtype=dt)
    hp_seq = torch.zeros(T, B, K, device=dev, dtype=torch.bool)
    hp_seq[0, 0, 0] = True   # b=1 all unseen at t=0 -> exercises dummy valid sink inside CUDAGraph!
    hp_seq[2, 0, 1] = True   # mid-stream prompt inside CUDAGraph!
    hp_seq[2, 1, 0] = True
    valid_obj = torch.tensor([[True, True, False], [True, True, True]], device=dev, dtype=torch.bool)

    enc = comp.SharedMaskValueEncoder(mem_dim=D).to(device=dev, dtype=dt).eval()
    dec = comp.SharedHighResMaskDecoder(mem_dim=D, p8_dim=32, p4_dim=16).to(device=dev, dtype=dt).eval()
    if kind == "Base":
        prop = tma.MemoryBankAttentionPropagator(mem_dim=D, num_layers=2, num_heads=4, max_recent_frames=3).to(device=dev, dtype=dt).eval()
        prop.set_eval_mem_policy(policy, min_gap=2)
    elif kind == "MemV2":
        prop = tma.MemoryBankAttentionPropagatorV2(
            mem_dim=D, num_layers=2, num_heads=4, max_recent_frames=3,
            max_long_frames=2, long_term_stride=2, max_ptr_history=4, ptr_stride=2, num_object_slots=4,
        ).to(device=dev, dtype=dt).eval()
    else:
        prop = tma.MemoryBankAttentionPropagatorMS8Corr(
            mem_dim=D, num_layers=2, num_heads=4, max_recent_frames=3, p8_dim=32, corr_s8_dim=16,
        ).to(device=dev, dtype=dt).eval()
        prop.set_eval_mem_policy(policy, min_gap=2)

    # Reference eager rollouts for BOTH Clip 1 and fresh Clip 2 (`[P2-4]`)
    ref_clips: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
    for f16_s, p8_s, p4_s in ((f16_a, p8_a, p4_a), (f16_b, p8_b, p4_b)):
        st_ref = prop.init_state(B, K, H16, W16, dev, dt)
        cur_ref: list[tuple[torch.Tensor, torch.Tensor]] = []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dt):
            for t in range(T):
                lg, olg, _, st_ref = prop.step_from_features(
                    f16=f16_s[t], p8=p8_s[t], p4=p4_s[t], out_hw=(H, W),
                    prompt_mask=pm_seq[t], has_prompt=hp_seq[t], valid_objects=valid_obj,
                    state=st_ref, mask_encoder=enc, mask_decoder=dec,
                    return_aux=False, mem_update_stride=stride,
                )
                cur_ref.append((lg, olg))
        ref_clips.append(cur_ref)

    G.reset_g28b2_stats()
    with (
        G.G28B2StaticPropagatorGraphEngine(prop, enc, dec, mem_update_stride=stride, cuda_graph=False) as eng_e,
        G.G28B2StaticPropagatorGraphEngine(prop, enc, dec, mem_update_stride=stride, cuda_graph=True) as eng_g,
    ):
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dt):
            for clip_idx, (f16_s, p8_s, p4_s) in enumerate(((f16_a, p8_a, p4_a), (f16_b, p8_b, p4_b))):
                eng_e.reset(B, K, H16, W16, (H, W), dev, dtype=dt)
                eng_g.reset(B, K, H16, W16, (H, W), dev, dtype=dt)
                if clip_idx == 1:
                    assert eng_g.graph_active
                    assert G.get_g28b2_stats()["propagator_cg_captures"] == 1
                    assert G.get_g28b2_stats()["propagator_persistent_resets"] >= 1
                seen_so_far = torch.zeros((B, K), device=dev, dtype=torch.bool)
                for t in range(T):
                    seen_so_far = seen_so_far | (hp_seq[t] & valid_obj)
                    oe = eng_e.step(f16_s[t], p8_s[t], p4_s[t], (H, W), prompt_mask=pm_seq[t], has_prompt=hp_seq[t], valid_objects=valid_obj)
                    og = eng_g.step(f16_s[t], p8_s[t], p4_s[t], (H, W), prompt_mask=pm_seq[t], has_prompt=hp_seq[t], valid_objects=valid_obj)
                    assert og["cuda_graph"] is True
                    assert torch.isfinite(og["logits"]).all()
                    # Exact 0.0 bitwise parity between CUDA-Graph replay and ungraphed static tick!
                    assert torch.equal(og["logits"], oe["logits"])
                    assert torch.equal(og["obj_logits"], oe["obj_logits"])
                    # Per-sample active-object parity ONLY (zero `-1e4` unseen sentinel dilution — `[P2-7]`)!
                    ref_lg_t, ref_ob_t = ref_clips[clip_idx][t]
                    probs_g_t = torch.softmax(og["logits"].float(), dim=1)
                    probs_r_t = torch.softmax(ref_lg_t.float(), dim=1)
                    for bi in range(B):
                        assert _cos(og["logits"][bi, 0], ref_lg_t[bi, 0]) > 0.9995
                        for ki in range(K):
                            if bool(seen_so_far[bi, ki].item()):
                                assert _cos(og["obj_logits"][bi, ki], ref_ob_t[bi, ki]) > 0.9999
                                assert _cos(og["logits"][bi, ki + 1], ref_lg_t[bi, ki + 1]) > 0.9999
                                assert float((probs_g_t[bi, ki + 1] - probs_r_t[bi, ki + 1]).abs().max().item()) <= 0.025
                            else:
                                assert float(og["logits"][bi, ki + 1].max().item()) <= -9000.0
                                assert float(ref_lg_t[bi, ki + 1].max().item()) <= -9000.0
        assert int(eng_g.step_t.item()) == T

        # Cross-stream event safety + ZeroTensor / _neg_view materialization on StaticPropagatorGraphEngine
        alt_s = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(alt_s):
            eng_g.reset(B, K, H16, W16, (H, W), dev, dtype=dt)
            og_alt = eng_g.step(
                torch._neg_view(-f16_a[0]),
                torch._efficientzerotensor(p8_a[0].shape, device=dev, dtype=dt),
                p4_a[0],
                (H, W),
                prompt_mask=pm_seq[0],
                has_prompt=hp_seq[0],
                valid_objects=valid_obj,
            )
        torch.cuda.current_stream(dev).wait_stream(alt_s)
        eng_e.reset(B, K, H16, W16, (H, W), dev, dtype=dt)
        oe_alt = eng_e.step(f16_a[0], torch.zeros_like(p8_a[0]), p4_a[0], (H, W), prompt_mask=pm_seq[0], has_prompt=hp_seq[0], valid_objects=valid_obj)
        assert torch.equal(og_alt["logits"], oe_alt["logits"])

    with pytest.raises(RuntimeError, match="close"):
        eng_g.reset(B, K, H16, W16, (H, W), dev, dtype=dt)


@requires_sm103
def test_sm103_v2_gpu_audit_regressions() -> None:
    """GB300 GPU verification of `[P1-1]`, `[P1-2]`, `[P1-3]`, `[P1-6]`, `[P1-7]`, `[P1-8]`, `[P1-10]`, and `#3239 P2`."""
    dev = torch.device("cuda")
    torch.manual_seed(2028)

    # 1. [P1-1] GPU Triton OOB `tp_slot` / `tb_slot` masking (`0.0` cross-batch leakage even with `tp=M_cap` & `NaN` in slot 0!)
    B_m, M_cap, N_m, C_m = 2, 3, 64, 128
    q_m = F.normalize(torch.randn(B_m, N_m, C_m, device=dev), dim=-1).to(torch.bfloat16)
    k_m = F.normalize(torch.randn(B_m, M_cap, N_m, C_m, device=dev), dim=-1).to(torch.bfloat16)
    k_m[0, 0].fill_(float("nan"))
    m_m = torch.full((B_m, M_cap, N_m, 2), 0.85, device=dev, dtype=torch.float32)
    m_m[0, 0].fill_(float("nan"))
    raw_out = torch.empty(B_m * N_m * (C_m + 6) + 1, device=dev, dtype=torch.bfloat16)
    unaligned_out = raw_out[1:].view(B_m, N_m, C_m + 6)  # 2-byte offset (`data_ptr() % 16 != 0`)
    tp_oob = torch.tensor([M_cap, 1], device=dev, dtype=torch.int32)
    tb_oob = torch.tensor([-1, 2], device=dev, dtype=torch.int32)
    wp_oob = torch.tensor([1.0, 0.9], device=dev, dtype=torch.float32)
    wb_oob = torch.tensor([1.0, 0.8], device=dev, dtype=torch.float32)
    sc_oob = torch.tensor([12.0], device=dev, dtype=torch.float32)
    zd_oob = torch.tensor([1.0], device=dev, dtype=torch.float32)
    pm_oob = torch.full((B_m, N_m), 0.3, device=dev, dtype=torch.float32)
    out_oob_gpu = G.g28b2_mf_bank_stream_t1(
        q_m, k_m, m_m, tp_oob, tb_oob, wp_oob, wb_oob, sc_oob, zd_oob, pm_oob, out_buf=unaligned_out
    )
    out_oob_ref = G.g28b2_mf_bank_stream_t1(
        q_m.cpu(), k_m.cpu(), m_m.cpu(), tp_oob.cpu(), tb_oob.cpu(),
        wp_oob.cpu(), wb_oob.cpu(), sc_oob.cpu(), zd_oob.cpu(), pm_oob.cpu(),
    )
    assert out_oob_gpu.data_ptr() == unaligned_out.data_ptr()
    assert torch.isfinite(out_oob_gpu).all()
    assert float(out_oob_gpu[0, :, : 2 + C_m + 2].abs().max()) == 0.0
    assert float((out_oob_gpu.cpu().float() - out_oob_ref.float()).abs().max()) < 2e-2

    # Also verify single-half OOB & 64-bit `2**32` / `-2**32` OOB (`[P1-1]` residual: must NOT wrap into valid slot 0!)
    tp_1h = torch.tensor([1, 1], device=dev, dtype=torch.int32)
    out_1h_gpu = G.g28b2_mf_bank_stream_t1(q_m, k_m, m_m, tp_1h, tb_oob, wp_oob, wb_oob, sc_oob, zd_oob, pm_oob)
    out_1h_ref = G.g28b2_mf_bank_stream_t1(
        q_m.cpu(), k_m.cpu(), m_m.cpu(), tp_1h.cpu(), tb_oob.cpu(),
        wp_oob.cpu(), wb_oob.cpu(), sc_oob.cpu(), zd_oob.cpu(), pm_oob.cpu(),
    )
    assert torch.isfinite(out_1h_gpu).all()
    assert float((out_1h_gpu.cpu().float() - out_1h_ref.float()).abs().max()) < 2e-2

    tp_i64_wrap = torch.tensor([1 << 32, 1], device=dev, dtype=torch.int64)
    tb_i64_wrap = torch.tensor([-(1 << 32), 2], device=dev, dtype=torch.int64)
    out_i64_gpu = G.g28b2_mf_bank_stream_t1(
        q_m, k_m, m_m, tp_i64_wrap, tb_i64_wrap, wp_oob, wb_oob, sc_oob, zd_oob, pm_oob
    )
    assert torch.isfinite(out_i64_gpu).all()
    assert float(out_i64_gpu[0, :, : 2 + C_m + 2].abs().max()) == 0.0

    # [P1-C1] 2-byte-offset contiguous `q_bnc` (`data_ptr() % 16 == 2`) across `C in {64, 128}` -> `0/0/0 B` PTX spills!
    for C_un in (64, 128):
        raw_q_gpu = torch.empty(1 + B_m * N_m * C_un, device=dev, dtype=torch.bfloat16)
        raw_q_gpu[1:].copy_(F.normalize(torch.randn(B_m, N_m, C_un, device=dev), dim=-1).to(torch.bfloat16).reshape(-1))
        unaligned_q_gpu = raw_q_gpu[1:].view(B_m, N_m, C_un)
        assert unaligned_q_gpu.is_contiguous() and (int(unaligned_q_gpu.data_ptr()) % 16 == 2)
        k_un = F.normalize(torch.randn(B_m, M_cap, N_m, C_un, device=dev), dim=-1).to(torch.bfloat16)
        m_un = torch.full((B_m, M_cap, N_m, 2), 0.75, device=dev, dtype=torch.float32)
        out_un_gpu = G.g28b2_mf_bank_stream_t1(
            unaligned_q_gpu, k_un, m_un, tp_1h, tp_1h, wp_oob, wb_oob, sc_oob, zd_oob, pm_oob
        )
        out_al_gpu = G.g28b2_mf_bank_stream_t1(
            unaligned_q_gpu.clone(), k_un, m_un, tp_1h, tp_1h, wp_oob, wb_oob, sc_oob, zd_oob, pm_oob
        )
        assert torch.equal(out_un_gpu, out_al_gpu)
    _PTX_SCRATCH.mkdir(parents=True, exist_ok=True)
    rep_un = G.audit_g28b2_ptx_sm103a(scratch_dir=_PTX_SCRATCH)
    assert rep_un["worst_spill_or_stack_B"] == 0 and rep_un["mf_bank_under_128_regs"] and rep_un["pass"]

    # 2. [P1-7], [P1-6], [P1-8], [P1-10], `#3239 P2` on GPU CUDAGraph with `graph_warmup=2 < k_mem-1`,
    #    CPU `prompt_mask` (`occ_fg_conf`), `FlowGuidedS8AnchorCorr`, post-capture weight mutation, and post-capture hook!
    cfg_fields = {f.name for f in dataclasses.fields(VOSModelConfig)}
    m_gpu = build_vos_model(
        SLIMB_IC2_128M_BASE_PRESET,
        **{
            k: v
            for k, v in {
                "d_model": 128,
                "d_ff": 320,
                "head_dim": 64,
                "kernel_groups": 16,
                "decoder_dim": 64,
                "corr_feat_dim": 32,
                "corr_out_dim": 32,
                "corr_mid_dim": 32,
                "corr_mid_out_dim": 32,
                "mf_bank_dim": 64,
                "num_registers": 0,
                "delta_num_anchors": 0,
                "use_iter_corr_2pass": True,
                "use_fast_ic2": True,
                "use_dual_path_s4": True,
                "use_s8_anchor_corr": True,
                "causal_temporal": True,
                "spatial_temporal_mode": "2d_plus_1d_causal",
                "use_value_resid": True,
                "mid_requery_idx": 3,
                "tap_indices": (3, 7),
            }.items()
            if k in cfg_fields
        },
    ).to(device=dev, dtype=torch.bfloat16).eval()
    if getattr(m_gpu.decoder, "s8_anchor_corr", None) is not None:
        for p_s8 in m_gpu.decoder.s8_anchor_corr.fuse.parameters():
            if float(p_s8.detach().abs().max()) == 0.0:
                p_s8.data.normal_(0.0, 0.05)

    frames_a = torch.randn(1, 9, 3, 64, 64, device=dev, dtype=torch.bfloat16)
    frames_b = torch.randn(1, 9, 3, 64, 64, device=dev, dtype=torch.bfloat16)
    pm_cpu = torch.zeros(1, 1, 64, 64, dtype=torch.float32)  # CPU prompt_mask with `occ_fg_conf` (`[P1-10]`)!
    pm_cpu[:, :, 16:48, 16:48] = 1.0
    pm_b_gpu = torch.zeros(1, 1, 64, 64, device=dev, dtype=torch.float32)
    pm_b_gpu[:, :, 8:36, 20:52] = 1.0

    cfg_low_wu_cg = G.G28B2StreamConfig(
        k_mem=6, graph_warmup=2, quality_mode="occ_fg_conf",
        cuda_graph=True, compile_regions=False, use_qm=False,
    )
    cfg_low_wu_eager = G.G28B2StreamConfig(
        k_mem=6, graph_warmup=2, quality_mode="occ_fg_conf",
        cuda_graph=False, compile_regions=False, use_qm=False,
    )
    G.reset_g28b2_stats()
    with (
        G.G28B2SlimB128MStreamEngine(m_gpu, cfg_low_wu_cg) as eng_cg,
        G.G28B2SlimB128MStreamEngine(m_gpu, cfg_low_wu_eager) as eng_ea,
    ):
        o_ea_a = eng_ea.run_clip(frames_a, pm_cpu)

        # Step through Clip 1 and verify `[P1-7]` (no premature capture at tick 2..4 while `n_valid < cap_dyn=4`!)
        o0 = eng_cg.reset(frames_a[:, 0], pm_cpu)
        assert o0 is not None
        outs_cg = [o0["mask_logits"]]
        for t in range(1, 9):
            ot = eng_cg.step(frames_a[:, t], frame_idx=t)
            outs_cg.append(ot["mask_logits"])
            if t < 5:
                assert ot["info"]["cuda_graph"] is False, f"Premature CUDAGraph capture at t={t} before KV bank full!"
            else:
                assert ot["info"]["cuda_graph"] is True, f"Expected CUDAGraph replay at t={t} once KV bank full!"
        assert torch.equal(torch.cat(outs_cg, dim=1), o_ea_a["mask_logits"])
        assert G.get_g28b2_stats()["cudagraph_captures"] == 1

        # [P1-8] Persistent reset on Clip 2 with `s8_anchor_corr` preserves CUDAGraph (`captures == 1`) & matches fresh!
        o_cg_b = eng_cg.run_clip(frames_b, pm_b_gpu)
        o_ea_b = eng_ea.run_clip(frames_b, pm_b_gpu)
        assert G.get_g28b2_stats()["cudagraph_captures"] == 1
        assert torch.equal(o_cg_b["mask_logits"], o_ea_b["mask_logits"])

        # `[P2-8]` Forward hook registered DURING steady-state replay (`t=6 >= 5`) bypasses CUDAGraph, then resumes at `t=7`!
        _ = eng_cg.reset(frames_b[:, 0], pm_b_gpu)
        for t in range(1, 6):
            ot_pre = eng_cg.step(frames_b[:, t], frame_idx=t)
        assert ot_pre["info"]["cuda_graph"] is True  # t=5 actively replayed captured CUDAGraph!
        gpu_hook_hits: list[int] = []
        hh = m_gpu.blocks[0].mixer.wq.register_forward_hook(lambda *_a: gpu_hook_hits.append(1))
        try:
            oh_step = eng_cg.step(frames_b[:, 6], frame_idx=6)
            assert oh_step["info"]["cuda_graph"] is False
            assert len(gpu_hook_hits) >= 1
        finally:
            hh.remove()
        ot_resume = eng_cg.step(frames_b[:, 7], frame_idx=7)
        assert ot_resume["info"]["cuda_graph"] is True
        assert G.get_g28b2_stats()["cudagraph_captures"] == 1

        # [P1-6] In-place weight mutation on GPU + `reset()` invalidates old graph, recaptures, and matches fresh!
        with torch.no_grad():
            m_gpu.blocks[0].mixer.wq.weight.mul_(0.25)
        o_cg_mut = eng_cg.run_clip(frames_b, pm_b_gpu)
        with G.G28B2SlimB128MStreamEngine(m_gpu, cfg_low_wu_eager) as eng_fresh_mut:
            o_fr_mut = eng_fresh_mut.run_clip(frames_b, pm_b_gpu)
        assert G.get_g28b2_stats()["cudagraph_captures"] == 2
        assert torch.equal(o_cg_mut["mask_logits"], o_fr_mut["mask_logits"])

    # 3. [P1-2] & [P1-3] GPU CUDAGraph on production `MS8Corr` (`CompAwareMaskValueEncoder` + `PS4xMS8FiLMMaskDecoder`,
    #    `disc_out_gamma = 1.0`, empty Clip-2 prompt, and `prompt_mask=None`)!
    mods = G.load_hyena128m_propagator_modules()
    tma, comp = mods["temporal_mem_attn"], mods["components"]
    B_p, K_p, D_p, H16_p, W16_p = 2, 3, 64, 8, 8
    H_p, W_p = 128, 128
    prop_g = tma.MemoryBankAttentionPropagatorMS8Corr(
        mem_dim=D_p, num_layers=2, num_heads=4, max_recent_frames=3, p8_dim=32, corr_s8_dim=16,
    ).to(device=dev, dtype=torch.bfloat16).eval()
    prop_g.corr16.disc_out_gamma.data.fill_(1.0)
    enc_g = comp.CompAwareMaskValueEncoder(mem_dim=D_p).to(device=dev, dtype=torch.bfloat16).eval()
    dec_g = comp.PS4xMS8FiLMMaskDecoder(mem_dim=D_p, p8_dim=32, p4_dim=16).to(device=dev, dtype=torch.bfloat16).eval()
    for mod_prod in (enc_g, dec_g):
        for p_pr in mod_prod.parameters():
            if float(p_pr.detach().abs().max()) == 0.0:
                p_pr.data.normal_(0.0, 0.05)

    f16_g1 = torch.randn(5, B_p, D_p, H16_p, W16_p, device=dev, dtype=torch.bfloat16)
    p8_g1 = torch.randn(5, B_p, 32, H16_p * 2, W16_p * 2, device=dev, dtype=torch.bfloat16)
    p4_g1 = torch.randn(5, B_p, 16, H16_p * 4, W16_p * 4, device=dev, dtype=torch.bfloat16)
    f16_g2 = torch.randn(5, B_p, D_p, H16_p, W16_p, device=dev, dtype=torch.bfloat16)
    p8_g2 = torch.randn(5, B_p, 32, H16_p * 2, W16_p * 2, device=dev, dtype=torch.bfloat16)
    p4_g2 = torch.randn(5, B_p, 16, H16_p * 4, W16_p * 4, device=dev, dtype=torch.bfloat16)
    pm_g1 = (torch.rand(B_p, K_p, H_p, W_p, device=dev) > 0.5).to(torch.bfloat16)
    pm_g2_empty = torch.zeros(B_p, K_p, H_p, W_p, device=dev, dtype=torch.bfloat16)
    hp_g0 = torch.tensor([[True, False, False], [False, True, False]], device=dev)
    hp_g1 = torch.tensor([[False, True, False], [False, False, False]], device=dev)  # tested with prompt_mask=None!
    hp_gn = torch.zeros(B_p, K_p, device=dev, dtype=torch.bool)
    vo_g = torch.ones(B_p, K_p, device=dev, dtype=torch.bool)

    with (
        G.G28B2StaticPropagatorGraphEngine(prop_g, enc_g, dec_g, cuda_graph=True) as st_cg,
        G.G28B2StaticPropagatorGraphEngine(prop_g, enc_g, dec_g, cuda_graph=False) as st_fresh,
    ):
        st_cg.reset(B_p, K_p, H16_p, W16_p, (H_p, W_p), dev, dtype=torch.bfloat16)
        for t in range(5):
            _ = st_cg.step(
                f16_g1[t], p8_g1[t], p4_g1[t], (H_p, W_p),
                prompt_mask=(pm_g1 if t == 0 else None),
                has_prompt=(hp_g0 if t == 0 else (hp_g1 if t == 1 else hp_gn)),
                valid_objects=vo_g,
            )
        cg_id_before = id(st_cg._cg)
        st_cg.reset(B_p, K_p, H16_p, W16_p, (H_p, W_p), dev, dtype=torch.bfloat16)
        assert id(st_cg._cg) == cg_id_before
        st_fresh.reset(B_p, K_p, H16_p, W16_p, (H_p, W_p), dev, dtype=torch.bfloat16)
        for t in range(5):
            pm_t = pm_g2_empty if t == 0 else None
            hp_t = hp_g0 if t == 0 else (hp_g1 if t == 2 else hp_gn)  # t=2 tests has_prompt=True + prompt_mask=None in CUDAGraph!
            oc = st_cg.step(f16_g2[t], p8_g2[t], p4_g2[t], (H_p, W_p), prompt_mask=pm_t, has_prompt=hp_t, valid_objects=vo_g)
            of = st_fresh.step(f16_g2[t], p8_g2[t], p4_g2[t], (H_p, W_p), prompt_mask=pm_t, has_prompt=hp_t, valid_objects=vo_g)
            assert oc["cuda_graph"] is True
            assert torch.equal(oc["logits"], of["logits"])
            assert torch.equal(oc["obj_logits"], of["obj_logits"])

    # 4. [P1-C4] & [P2-C5] GPU mixed-dtype/`float16` autocast + inference-mode-constructed persistent CUDAGraph `reset()`!
    with torch.inference_mode():
        m_inf_gpu = _build_mini_slimb_128m_qm(d_model=64, head_dim=32, with_qm=False, device=dev, dtype=torch.bfloat16)
    f_ig1 = torch.randn(1, 7, 3, 64, 64, device=dev, dtype=torch.bfloat16)
    f_ig2 = torch.randn(1, 7, 3, 64, 64, device=dev, dtype=torch.bfloat16)
    pm_ig = (torch.rand(1, 1, 64, 64, device=dev) > 0.5).float()
    G.reset_g28b2_stats()
    with G.G28B2SlimB128MStreamEngine(
        m_inf_gpu, G.G28B2StreamConfig(k_mem=4, graph_warmup=2, use_qm=False, cuda_graph=True, compile_regions=False)
    ) as eng_ig:
        _ = eng_ig.run_clip(f_ig1, pm_ig)
        assert G.get_g28b2_stats()["cudagraph_captures"] == 1
        _ = eng_ig.run_clip(f_ig2, pm_ig)
        assert G.get_g28b2_stats()["cudagraph_captures"] == 1  # 0 recapture across unchanged inference-mode reset()!
        with torch.inference_mode():
            m_inf_gpu.blocks[0].mixer.wq.weight.zero_()
        out_ig_mut = eng_ig.run_clip(f_ig2, pm_ig)["mask_logits"]
        assert G.get_g28b2_stats()["cudagraph_captures"] == 2  # invalidated & recaptured after .zero_()!
    with G.G28B2SlimB128MStreamEngine(
        m_inf_gpu, G.G28B2StreamConfig(k_mem=4, graph_warmup=2, use_qm=False, cuda_graph=False, compile_regions=False)
    ) as eng_ig_fresh:
        assert torch.equal(out_ig_mut, eng_ig_fresh.run_clip(f_ig2, pm_ig)["mask_logits"])

    m_fp32_gpu = _build_mini_slimb_128m_qm(d_model=64, head_dim=32, with_qm=False, device=dev, dtype=torch.float32)
    with (
        G.G28B2SlimB128MStreamEngine(
            m_fp32_gpu, G.G28B2StreamConfig(k_mem=4, use_qm=False, cuda_graph=False, compile_regions=False)
        ) as eng_fp16_ac,
        torch.amp.autocast("cuda", dtype=torch.float16),
    ):
        out_fp16_ac = eng_fp16_ac.run_clip(f_ig1.float(), pm_ig)["mask_logits"]
    assert out_fp16_ac.dtype == torch.float16 and torch.isfinite(out_fp16_ac.float()).all()


def test_occ_quality_nonfinite_fails_closed():
    ml = torch.full((4, 1, 1, 4, 4), 3.)
    occ = torch.tensor([float("nan"), float("inf"), -float("inf"), 0.])
    q = G.g28b2_frame_quality(ml, occ, mode="occ_fg_conf")
    assert q[:3].tolist() == [0., 0., 0.]
    assert q[3] == pytest.approx(0.5 * torch.sigmoid(torch.tensor(3.)).item())


@pytest.mark.parametrize("zero_copy", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_sm103)])
@pytest.mark.parametrize("recent", [0, 2])
def test_transformed_age_quality_admission_and_physical_slots(zero_copy, device, recent):
    b = G._G28B2KVBankBHLD(14)
    z = torch.zeros(2, 1, 1, 1, device=device)
    b.stage_t0(z, z)
    b.ensure_allocated(2, 1, 1, 1, z.device, z.dtype)
    kept = [[], []]
    for t in range(1, 80):
        q = [.11 if t % 3 == 0 else .12 + .1 * (t % 8), .0 if t < 30 else .95]
        b.next_stage_offset()
        for i, slot in enumerate(b.staging_slot(zero_copy).tolist()):
            b.buf_k[i, 0, 1 + slot] = t
        plan = b.plan_commit(torch.tensor(q, device=device), torch.tensor([t], device=device), policy="transformed_age_qual",
                             min_gap=4, num_key=2, zero_copy=zero_copy, protect_recent=recent)
        b.apply_commit_inplace(plan)
        for i, history in enumerate(kept):
            if q[i] >= .12:
                if len(history) == 14:
                    z_age = [t**.625] + [(t - s)**.625 for s, _ in history] + [0]
                    history.pop(min(range(14 - recent), key=lambda j:
                                    (z_age[j] - z_age[j+2]) * (.25 + .75 * history[j][1])))
                history.append((t, q[i]))
            expected = [s for s, _ in history]
            assert b.step[i, b.valid[i]].tolist() == expected
            assert b.buf_k[i, 0, 1 + b.phys[i, b.valid[i]], 0].tolist() == expected


@pytest.mark.parametrize("mode", ["fg_conf", "occ_fg_conf"])
def test_frame_quality_rejects_one_bad_pixel_or_prompt_per_object(mode):
    logits = torch.full((7, 1, 1, 4, 4), 3.)
    area = torch.full((7,), 16.)
    bad = torch.tensor([float("nan"), float("inf"), -float("inf")])
    logits[:3, 0, 0, 1, 2] = bad
    area[3:6] = bad
    q = G.g28b2_frame_quality(logits, torch.ones(7), mode=mode, prompt_area=area)
    assert q[:6].tolist() == [0.] * 6
    assert q[6] > .12


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_sm103)])
def test_transformed_age_near_tie_evicts_same_timestamp(device):
    bank = G._G28B2KVBankBHLD(14)
    z = torch.zeros(1, 1, 1, 1, device=device)
    bank.stage_t0(z, z)
    bank.ensure_allocated(1, 1, 1, 1, z.device, z.dtype)
    bank.step.copy_(torch.arange(1, 15, device=device))
    bank.valid.fill_(True)
    bank.qual.fill_(1.)
    # Timestamp 2 scores ~3.86e-11 below 1, less than the old 1e-9/14 bias.
    bank.qual[0, :2] = torch.tensor([.201, .190261110663414], device=device)
    for zero_copy in (False, True):
        plan = bank.plan_commit(torch.ones(1, device=device), torch.tensor([20], device=device),
                                policy="transformed_age_qual", min_gap=4, num_key=2, zero_copy=zero_copy)
        assert plan["step"].tolist() == [[1, *range(3, 15), 20]]


def test_spread_preserves_phase7_additive_quality_at_query_16():
    from gb300_speedup_lab.walnut_h4k4_lab.phase7_128m_online_distill import compute_kv_evict_idx

    # Evict 1 at query 15. Now 2 has the lowest quality but a larger span than 3.
    steps = torch.arange(1, 15).view(1, 1, -1)
    quality = torch.ones_like(steps, dtype=torch.float32)
    quality[..., :3] = torch.tensor([0., .1, .5])
    for t, expected in [(15, 1), (16, 3)]:
        args = dict(policy="spread", fifo_valid=steps > 0, fifo_step=steps,
                    prompt_step=torch.zeros(1, 1, dtype=torch.long), cur_step=torch.tensor([t]),
                    fifo_qual=quality)
        idx = G._compute_kv_evict_idx_int64(**args)
        assert torch.equal(idx, compute_kv_evict_idx(**args))
        assert steps[0, 0, idx.item()] == expected
        keep = torch.arange(14) != idx.item()
        steps = torch.cat((steps[..., keep], steps.new_full((1, 1, 1), t)), dim=-1)
        quality = torch.cat((quality[..., keep], quality.new_ones(1, 1, 1)), dim=-1)


@pytest.mark.parametrize("zero_copy", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_sm103)])
def test_kv_slots_stored_counts_admissions_after_prefix(zero_copy, device, monkeypatch):
    model = _build_mini_slimb_128m_qm(d_model=64, device=device)
    cfg = G.G28B2StreamConfig(k_mem=16, kv_policy="transformed_age_qual", min_commit_qual=1.,
                               zero_copy_kv=zero_copy, compile_regions=False, use_nvsubq_fft=False)
    frame = torch.randn(2, 3, 64, 64, device=device)
    mask = torch.ones(2, 1, 64, 64, device=device)
    quality = frame.new_tensor([.99, 1.])
    monkeypatch.setattr(G, "g28b2_frame_quality", lambda *args, **kwargs: quality)
    with G.G28B2SlimB128MStreamEngine(model, cfg) as engine:
        initial = engine.reset(frame, mask)
        assert initial["info"]["kv_slots_stored"].tolist() == [1, 1]
        for t in range(1, 20):
            info = engine.step(frame)["info"]
            assert info["kv_slots_stored"].tolist() == [1, 1 + min(t, 14)]
        if device == "cuda":
            assert info["cuda_graph"]
        quality.fill_(1.)
        assert engine.step(frame)["info"]["kv_slots_stored"].tolist() == [2, 15]
        assert engine.reset(frame, mask)["info"]["kv_slots_stored"].tolist() == [1, 1]


def test_reset_guards_nonfinite_qm_initial_state_per_object():
    model = _build_mini_slimb_128m_qm(d_model=64)
    cfg = G.G28B2StreamConfig(qm_prompt_alpha=.125, compile_regions=False, cuda_graph=False)
    frame, mask = torch.randn(2, 3, 64, 64), torch.ones(2, 1, 64, 64)

    def poison(_module, _args, out):
        q = out[2].clone()
        q[0, 0, 0] = float("nan")
        return (*out[:2], q, *out[3:])

    with G.G28B2SlimB128MStreamEngine(model, cfg) as engine:
        engine.reset(frame, mask)
        reference = engine.qm_state.clone()
        reference[0].zero_()
        with model.qm_refiner.register_forward_hook(poison):
            engine.reset(frame, mask)
        assert torch.equal(engine.qm_state, reference)
        assert torch.equal(engine.qm_seed, reference)
        assert engine.step(frame)["mask_logits"].isfinite().all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_sm103)])
def test_nan_rgb_query_and_four_clean_frames(device):
    model = _build_mini_slimb_128m_qm(d_model=64, device=device)
    cfg = G.G28B2StreamConfig(compile_regions=False, cuda_graph=False, use_nvsubq_fft=False)
    frames = torch.randn(1, 9, 3, 64, 64, device=device)
    mask = torch.ones(1, 1, 64, 64, device=device)
    frames[0, 4, 1, 20, 21] = float("nan")
    with G.G28B2SlimB128MStreamEngine(model, cfg) as engine:
        out = engine.run_clip(frames, mask)
        assert frames[0, 4, 1, 20, 21].isnan()
        assert out["mask_logits"].shape[1] == 9
        assert all(t.isfinite().all() for t in out.values())
        assert all(t.isfinite().all() for t, _ in engine._snapshot_mutable_state())
        clean = engine.run_clip(frames.nan_to_num(), mask)
        assert torch.equal(out["mask_logits"], clean["mask_logits"])


@requires_sm103
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_direct_graph_replay_sanitizes_private_rgb_without_allocations(dtype):
    model = _build_mini_slimb_128m_qm(d_model=64, device="cuda")
    cfg = G.G28B2StreamConfig(k_mem=4, compile_regions=False, cuda_graph=True, use_nvsubq_fft=False)
    frame = torch.randn(1, 3, 64, 64, device="cuda", dtype=dtype).transpose(-1, -2)
    mask = torch.ones(1, 1, 64, 64, device="cuda")
    frame[0, :, 0, 0] = frame.new_tensor([float("nan"), float("inf"), -float("inf")])
    original = frame.clone()
    clean = frame.bfloat16().nan_to_num(nan=0., posinf=0., neginf=0.)
    with G.G28B2SlimB128MStreamEngine(model, cfg) as engine:
        engine.reset(frame, mask)
        for _ in range(engine.graph_warmup_ticks):
            engine.step(frame, clone_outputs=False)
        assert engine.graph_active
        private = engine._cg_frame_in
        torch.testing.assert_close(frame, original, equal_nan=True)
        private.fill_(42.)
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        result = engine.step(frame, clone_outputs=False)
        after = torch.cuda.memory_stats()["allocation.all.allocated"]
        assert result["info"]["cuda_graph"] and after == before
        assert private is engine._cg_frame_in and torch.equal(private[:, 0], clean)
        assert result["mask_logits"].isfinite().all()
        torch.testing.assert_close(frame, original, equal_nan=True)


@torch.no_grad()
def _check_native_dustbin(engine, size, ref_tokens):
    """Compare both T=1 dustbin probability maps with the PR-2K forwards."""
    model = engine.model
    anchor, mf = model.anchor_cv_in, model.mid_corr_block.mf_bank
    for mod in (anchor, mf):
        assert mod.scale_norm_dustbin and mod.dustbin_ref_tokens == ref_tokens
    dev = mf.logit_scale.device
    cuda = dev.type == "cuda"
    dt = torch.bfloat16 if cuda else torch.float32
    h = size // 16
    mask = torch.zeros(1, 1, size, size, device=dev)
    mask[..., :size // 2, :size // 2] = 1
    m0 = G._dual_area_max_prompt(mask, h, h).flatten(2).transpose(1, 2).to(dt)
    phi = F.normalize(torch.randn(1, 1, h, h, mf.c_mf, device=dev), dim=-1).to(dt)
    x = torch.randn(1, 1, h, h, mf.d_in, device=dev, dtype=dt)
    engine.step_t = torch.zeros(1, device=dev, dtype=torch.int64)

    def step():
        cv = engine._anchor_cv_step(anchor, phi, phi.flatten(2, 3), m0, dt)
        bank = engine._mf_bank_step(mf, x, phi, mask, None, True, dt)
        return cv["dense"][..., -2].clone(), bank["dense"][..., -2].clone()

    with torch.autocast(dev.type, dtype=dt, enabled=cuda, cache_enabled=False):
        expected = (anchor(phi, mask, pre_normalized=True)["p_dust"].squeeze(-1),
                    mf(x, phi, mask)["dense"][..., -2])
        eager = step()
        if cuda:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = step()
            graph.replay()
        for actual in (eager, captured) if cuda else (eager,):
            for got, want in zip(actual, expected, strict=True):
                assert torch.all((want > 0) & (want < 1))
                assert torch.equal(got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_sm103)])
@pytest.mark.parametrize("size", [512, 1024])
@pytest.mark.parametrize("ref_tokens", [256, 1024, 4096])
def test_native_dustbin_cross_resolution(device, size, ref_tokens):
    model = _build_mini_slimb_128m_qm(device=device, with_qm=False)
    for mod in (model.anchor_cv_in, model.mid_corr_block.mf_bank):
        before = G._compute_modules_signature((mod,))
        mod.dustbin_ref_tokens = ref_tokens + 1
        assert G._compute_modules_signature((mod,)) != before
        mod.scale_norm_dustbin = True
        mod.dustbin_ref_tokens = ref_tokens
    cfg = G.G28B2StreamConfig(use_qm=False, cuda_graph=False, compile_regions=False)
    with G.G28B2SlimB128MStreamEngine(model, cfg) as engine:
        _check_native_dustbin(engine, size, ref_tokens)


@pytest.mark.parametrize("size", [512, 1024])
@pytest.mark.parametrize("ref_tokens", [256, 1024, 4096])
@torch.no_grad()
def test_pr2k_five_step_mf_dustbin_and_cpu_autocast(size, ref_tokens):
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

    model = g._student("cpu", size, scale_norm_dustbin=True, dustbin_ref_tokens=ref_tokens).eval()
    mf = model.mid_corr_block.mf_bank
    mf.mid_occ_head.weight.zero_()
    mf.mid_occ_head.bias.zero_()
    mf.mid_occ_head.weight[0, 128] = 1.
    h = size // 16
    mask = torch.ones(1, 1, size, size)
    x = torch.zeros(1, 5, h, h, mf.d_in)
    phi = torch.zeros(1, 5, h, h, mf.c_mf)
    phi[:, :3, ..., 0] = 1.
    phi[:, 3:, ..., 1] = 1.
    occ = torch.zeros(1, 5, mf.occ_stats_in_dim)
    occ[:, 3, 0] = torch.logit(torch.tensor(.6597000360488892))
    native = mf(x, phi, mask, occ)
    assert native["conf"][0, :4].tolist() == [1., .5, .5, .6597000360488892]
    cfg = G.G28B2StreamConfig(mf_delayed_rel=False, cuda_graph=False, compile_regions=False)
    with G.G28B2SlimB128MStreamEngine(model, cfg) as engine:
        engine.step_t = torch.zeros(1, dtype=torch.int64)
        for t in range(5):
            sl = slice(t, t + 1)
            row = engine._mf_bank_step(mf, x[:, sl], phi[:, sl], mask if not t else None,
                                       occ[:, sl], t == 0, torch.float32)
            assert torch.equal(row["dense"][..., -2], native["dense"][:, sl, ..., -2]), t
            engine.step_t.add_(1)

        mask.zero_()
        mask[..., :size // 2, :size // 2] = 1.
        x0, phi0 = x[:, :1].bfloat16(), phi[:, :1].bfloat16()
        engine.step_t.zero_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            expected = mf(x0, phi0, mask)["dense"]
            actual = engine._mf_bank_step(mf, x0, phi0, mask, None, True, torch.bfloat16)["dense"]
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_sm103)])
def test_pr2k_mf_weights_after_normalization(device):
    if device == "cpu" and os.environ.get("TRITON_INTERPRET") != "1":
        # Triton chooses its JIT at import time. Isolate the interpreter
        # from all other tests, including the hardware assembly checks.
        subprocess.run([sys.executable, "-B", "-c",
                        "from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g28_128m_o1_stream_sm103 "
                        "import test_pr2k_mf_weights_after_normalization as check; check('cpu')"],
                       env=_interpreter_env(), check=True)
        return

    n, c = 1024, 128
    q = torch.zeros((1, n, c), device=device, dtype=torch.bfloat16)
    k = torch.zeros((1, 2, n, c), device=device, dtype=q.dtype)
    q[..., 0] = 1.
    k[..., 1] = 1.
    m = torch.ones((1, 2, n, 2), device=device)
    m[:, 0] = .5046690702
    tp = torch.zeros(1, device=device, dtype=torch.int32)
    tb = torch.ones_like(tp)
    wp = m.new_tensor([.2244665027])
    one = torch.ones_like(wp)
    dust = m.new_tensor([2048.]).log()
    pmid = m.new_zeros(1, n)
    if device == "cpu":
        # All queries are identical. Interpret one tile with all 2048 keys.
        kernel = G._g28b2_mf_bank_stream_t1_fwd_kernel
        out = q.new_empty(1, 64, c + 6)
        kernel[(1, 1)](q, k, m, tp, tb, wp, one, one, dust, out, pmid, 2, n,
                       FG_THRESH=.05, C=c, BLOCK_Q=64, BLOCK_K=64)
        assert (out[..., :2] == .279296875).all()
    else:
        from second_opt.vos.corr_kernels import triton_mf_bank_flash_q2

        out = G.g28b2_mf_bank_stream_t1(q, k, m, tp, tb, wp, one, one, dust, pmid)
        native = triton_mf_bank_flash_q2(
            torch.cat((q[:, None], k), 1), torch.cat((m[:, :1], m), 1),
            (tp + 1).expand(1, 3), (tb + 1).expand(1, 3), wp.expand(1, 3), one.expand(1, 3), one, dust)
        assert torch.equal(out[..., :2], native["p_warp_mf"][:, 0])
    assert (out[..., -2] == .5).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_sm103)])
@pytest.mark.parametrize("zero_copy", [False, True])
def test_zero_threshold_requires_finite_admission(device, zero_copy):
    bank = G._G28B2KVBankBHLD(14)
    z = torch.zeros(4, 1, 1, 1, device=device)
    bank.stage_t0(z, z)
    bank.ensure_allocated(4, 1, 1, 1, z.device, z.dtype)
    bank.next_stage_offset()
    plan = bank.plan_commit(z.new_tensor([0., 0., float("nan"), float("inf")]),
                            torch.ones(1, device=device, dtype=torch.long),
                            policy="transformed_age_qual", min_gap=4, num_key=2,
                            zero_copy=zero_copy, min_commit_qual=0.,
                            admissible=torch.tensor([True, False, True, True], device=device))
    bank.apply_commit_inplace(plan)
    assert bank.valid.sum(1).tolist() == [1, 0, 0, 0]


def test_hyena_and_gdn2_reject_nonfinite_recurrent_writes():
    model = _build_mini_slimb_128m_qm(d_model=64)
    cfg = G.G28B2StreamConfig(cuda_graph=False, compile_regions=False)
    frame = torch.randn(1, 3, 64, 64)
    with G.G28B2SlimB128MStreamEngine(model, cfg) as engine:
        engine.reset(frame, torch.ones(1, 1, 64, 64))
        engine.step(frame)
        # Feed nonfinite projected values to both Hyena history stages
        # and downstream GDN2, independently of the midpoint mask guard.
        def corrupt(_module, _args, value):
            return torch.full_like(value, float("nan"))

        state_before = engine.gdn2_states[5].clone()
        with (model.blocks[4].mixer.wq.register_forward_hook(corrupt),
              model.blocks[4].mixer.wv.register_forward_hook(corrupt)):
            engine.step(frame)
        assert torch.equal(engine.gdn2_states[5], state_before)
        for state in engine.hyena_states.values():
            assert torch.isfinite(state.hist_ring).all() and torch.isfinite(state.h_ring_blc).all()
        assert torch.isfinite(engine.gdn2_states[5]).all()
        assert torch.isfinite(engine.step(frame)["mask_logits"]).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_sm103)])
def test_fifo_rejects_invalid_prefix_and_saturated_writes(device):
    bank = G._G28B2KVBankBHLD(14)
    z = torch.zeros(2, 1, 1, 1, device=device)
    bank.stage_t0(z, z)
    bank.ensure_allocated(2, 1, 1, 1, z.device, z.dtype)
    expected = [[], []]
    for t in range(1, 34):
        bank.next_stage_offset()
        valid = [t % 4 != 0, t % 3 != 1]
        for i, slot in enumerate(bank.staging_slot(False).tolist()):
            bank.buf_k[i, 0, 1 + slot, 0] = t
        plan = bank.plan_commit(z.new_zeros(2), torch.tensor([t], device=device), policy="fifo",
                                min_gap=4, num_key=2, admissible=torch.tensor(valid, device=device))
        bank.apply_commit_inplace(plan)
        for i, admit in enumerate(valid):
            if admit:
                expected[i] = (expected[i] + [t])[-14:]
            assert bank.step[i, bank.valid[i]].tolist() == expected[i]
            idx = bank.phys[i, bank.valid[i]]
            assert bank.buf_k[i, 0, idx + 1, 0].tolist() == expected[i]


@pytest.mark.parametrize("invalid", [-1, 14, 15, True, False, 2., "2", None])
def test_protect_recent_strict_bounds(invalid):
    with pytest.raises(ValueError, match="protect_recent"):
        G.G28B2StreamConfig(protect_recent=invalid)
    step = torch.arange(1, 15).view(1, 1, 14)
    with pytest.raises(ValueError, match="protect_recent"):
        G._compute_kv_evict_idx_int64(policy="transformed_age_qual", fifo_valid=step >= 0, fifo_step=step,
                                      prompt_step=torch.zeros(1, 1), cur_step=torch.tensor([15]),
                                      protect_recent=invalid)
    with pytest.raises(ValueError, match="protect_recent"):
        G._launch_age_plan(step[:, 0], step[:, 0], step[:, 0].float(), step[:, 0] >= 0,
                           torch.tensor([15]), torch.ones(1), .12, protect_recent=invalid)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_sm103)])
def test_age_plan_dense_metadata_and_protected_suffix(device):
    if device == "cpu" and os.environ.get("TRITON_INTERPRET") != "1":
        subprocess.run([sys.executable, "-B", "-c",
                        "from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g28_128m_o1_stream_sm103 "
                        "import test_age_plan_dense_metadata_and_protected_suffix as check; check('cpu')"],
                       env=_interpreter_env(), check=True)
        return

    storage = torch.arange(28, device=device)
    phys = storage[:14].expand(2, -1)
    assert phys.stride() == (0, 1)
    step = storage.new_tensor([*range(100, 1201, 100), 1201, 1202]).expand(2, -1)
    valid = (step[0] >= 0).expand(2, -1)
    now = storage.new_tensor([1203])
    # Force each of the two recent slots to be the unique baseline victim.
    for victim in (12, 13):
        qual = torch.ones(14, 2, device=device).t()
        qual[:, victim] = 0.
        quality = qual.new_tensor([1., 0.])
        args = dict(policy="transformed_age_qual", fifo_step=step[:, None], fifo_valid=valid[:, None],
                    fifo_qual=qual[:, None], prompt_step=step.new_zeros((2, 1)), cur_step=now)
        base = G._compute_kv_evict_idx_int64(**args)
        assert base.tolist() == [[victim], [victim]]
        inputs = (step, phys, qual, valid, now, quality, .12)
        default, _ = G._launch_age_plan(*inputs)
        for recent in (0, 2, 13):
            idx = G._compute_kv_evict_idx_int64(**args, protect_recent=recent)
            actual, kernel = G._launch_age_plan(*inputs, protect_recent=recent)
            if device == "cuda":
                assert kernel.n_spills == 0
            assert (idx < 14 - recent).all()
            if not recent:
                assert torch.equal(idx, base)
                for key in ("step", "phys", "valid", "qual", "accept", "keep"):
                    assert torch.equal(actual[key], default[key])
            keep = phys[:, :13] + (phys[:, :13] >= idx).long()
            assert torch.equal(actual["keep"], keep)
            assert actual["accept"].tolist() == [[True], [False]]
            for key, old, new in (("phys", phys, 14), ("step", step, 1203),
                                  ("qual", qual, 1.), ("valid", valid, True)):
                result = actual[key]
                assert result.is_contiguous()
                assert torch.equal(result[1], old[1])  # No row-1 padding reads on rejection.
                assert torch.equal(result[0, :-1], old[0, keep[0]])
                assert result[0, -1] == new
    assert torch.equal(storage, torch.arange(28, device=device))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_sm103)])
def test_real_s2_mid_to_corr_nan_during_reset(device):
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as stream
    from gb300_speedup_lab.walnut_h4k4_lab import run_g63b_certify_128m_ckpt as cert

    path = _REPO.parent / "cache/g71_refs/s2_student_clean_final.pt"
    if not path.is_file():
        pytest.skip("requires real S2 student checkpoint")
    ckpt = cert._Checkpoint.load(path, cert._sha(path), "auto")
    model = cert._build_student(stream, ckpt, None)
    model.load_state_dict(ckpt.state, strict=True)
    model.to(device)
    frames, mask = stream._video(64, 4, torch.float32, 1, device, 8)
    cfg = G.G28B2StreamConfig(cuda_graph=False, compile_regions=False, kv_policy="transformed_age_qual")

    def inject_one_nan(_module, _args, out):
        bad = out.clone()
        bad[0, 0] = float("nan")
        return bad

    with G.G28B2SlimB128MStreamEngine(model, cfg) as engine:
        engine.reset(frames[0], mask)
        assert engine.phi0_mid.shape[-1] == 192
        with model.mid_corr_block.mid_to_corr.register_forward_hook(inject_one_nan):
            with pytest.raises(ValueError, match="nonfinite prompt mid correlation"):
                engine.reset(frames[0], mask)
        assert engine.step_idx == 0 and engine.phi0_mid.count_nonzero() == 0
        assert engine.phi_prev_mid.count_nonzero() == 0
        with pytest.raises(ValueError, match="requires prompt_mask"):
            engine.step(frames[1])
        engine.reset(frames[0], mask)
        for frame in frames[1:]:
            logits = engine.step(frame)["mask_logits"]
            assert logits.numel() == 4096 and logits.isfinite().all()


def test_reject_nonfinite_prompt_kv_before_replacing_existing_anchor():
    bank = G._G28B2KVBankBHLD(14)
    clean = torch.ones(1, 1, 4, 2)
    bank.stage_t0(clean, clean)
    bad = clean.clone()
    bad[0, 0, 0, 0] = float("inf")
    for pair in ((bad, clean), (clean, bad)):
        with pytest.raises(ValueError, match="nonfinite prompt KV"):
            bank.stage_t0(*pair)
        assert torch.equal(bank.t0_k, clean) and torch.equal(bank.t0_v, clean)


def test_prompt_and_current_only_commit_is_noop():
    cfg = G.G28B2StreamConfig(k_mem=2)
    assert cfg == G.G28B2StreamConfig(k_mem=2, protect_recent=0)
    assert cfg.cap_dyn == 0 and not cfg.gated_kv
    bank = G._G28B2KVBankBHLD(cfg.cap_dyn)
    prompt = torch.ones(1, 1, 2, 4)
    bank.stage_t0(prompt, prompt)
    bank.ensure_allocated(1, 1, 2, 4, prompt.device, prompt.dtype)
    for zero_copy in (False, True):
        assert bank.next_stage_offset() == (2, 4)
        plan = bank.plan_commit(torch.ones(1), torch.tensor([1]), policy="transformed_age_qual",
                                min_gap=1, num_key=1, zero_copy=zero_copy, protect_recent=cfg.protect_recent)
        assert plan == {"noop": True}
        bank.apply_commit_inplace(plan)
        assert not bank.pending and bank.n_valid == 0 and bank.step.shape == (1, 0)
        assert torch.equal(bank.buf_k[:, :, :2], prompt)
    for invalid in (1, -1, False, 0.):
        with pytest.raises(ValueError, match="protect_recent"):
            G.G28B2StreamConfig(k_mem=2, protect_recent=invalid)


def _pr2k_occ_gates(a, sb, w, ol, sc, bi):
    # Independent PR-2K gdn2.py reference for the unpinned frame.
    z = sc.float() * ol.float().reshape(-1, 1) + bi.float()
    g4 = torch.sigmoid(z).view(-1, 1, 1, 1)
    return 1. - g4 * (1. - a), torch.sqrt(g4.clamp_min(1e-12)) * sb, g4 * w


def _as_legacy_buffer(owner, name):
    value = getattr(owner, name).detach()
    delattr(owner, name)
    owner.register_buffer(name, value)


@pytest.mark.parametrize("freeze,sink", [(True, False), (False, True), (True, True)])
@torch.no_grad()
def test_cpu_g74_causal_ablations(monkeypatch, freeze, sink):
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

    model = _build_mini_slimb_128m_qm(d_model=96)
    g._restore_ablations(model, dict(qm_absent_null_sink=sink, gdn2_l5_soft_occ_freeze=freeze))
    mixer = model.blocks[5].mixer
    if freeze:
        mixer.occ_freeze_scale.fill_(2.25)
        mixer.occ_freeze_bias.fill_(-0.75)
        if not sink:
            # Exercise the same gate path with legacy buffer checkpoints.
            for name in ("occ_freeze_scale", "occ_freeze_bias"):
                _as_legacy_buffer(mixer, name)
    if sink:
        model.qm_refiner.absent_null_sink.normal_()
        if not freeze:
            _as_legacy_buffer(model.qm_refiner, "absent_null_sink")
    model.requires_grad_(False)
    frames = torch.randn(2, 6, 3, 64, 64)
    prompt = (torch.rand(2, 1, 64, 64) > 0.55).float()
    full = model(frames, prompt, return_aux=False)
    cfg = G.G28B2StreamConfig(k_mem=16, kv_policy="fifo", compile_regions=False, cuda_graph=False,
                              use_nvsubq_fft=False, mf_num_mature=0)
    scan = G.gdn2_state_scan_pytorch
    gates = []

    def checked_scan(gram, update, a, sb, w, **kwargs):
        for gate in (a, sb, w):
            assert gate.shape == (2, 1, mixer.n_heads, mixer.head_dim)
            assert gate.dtype == torch.float32 and gate.is_contiguous()
        gates.append((a, sb, w))
        return scan(gram, update, a, sb, w, **kwargs)

    monkeypatch.setattr(G, "gdn2_state_scan_pytorch", checked_scan)
    logits = []
    with G.G28B2SlimB128MStreamEngine(model, cfg) as engine:
        mid_step = engine._mid_trunk_step

        def record_mid(*args, **kwargs):
            result = mid_step(*args, **kwargs)
            logits.append(result["mid_occ_logit"])
            return result

        monkeypatch.setattr(engine, "_mid_trunk_step", record_mid)
        streamed = engine.run_clip(frames, prompt)
    for key in g._LOGITS:
        torch.testing.assert_close(streamed[key], full[key], atol=1e-5, rtol=0)
    assert len(gates) == 12
    if freeze:
        assert torch.cat(logits, dim=1)[:, 1:].std(dim=1).min() > 0
        mixer.use_occ_freeze = False
        with G.G28B2SlimB128MStreamEngine(model, cfg) as engine:
            baseline = engine.run_clip(frames, prompt)
        for key in g._LOGITS:
            assert torch.equal(streamed[key][:, 0], baseline[key][:, 0])
        assert (streamed["mask_logits"][:, 1:] - baseline["mask_logits"][:, 1:]).abs().max() > 1e-5
        # The second GDN2 invocation of each frame belongs to block 5.
        for t, ol in enumerate(logits):
            a, sb, w = gates[12 + 2*t + 1]
            if t:
                a, sb, w = _pr2k_occ_gates(a, sb, w, ol, mixer.occ_freeze_scale, mixer.occ_freeze_bias)
            for actual, expected in zip(gates[2*t + 1], (a, sb, w), strict=True):
                assert torch.equal(actual, expected)
        mixer.use_occ_freeze = True
    if sink:
        model.qm_refiner.absent_null_sink.zero_()
        with G.G28B2SlimB128MStreamEngine(model, cfg) as engine:
            zero = engine.run_clip(frames, prompt)
        assert (streamed["qm_coarse_logits"] - zero["qm_coarse_logits"]).abs().max() > 1e-5


@pytest.mark.parametrize("fault", [
    "early", "at_midpoint", "no_bank", "no_flag", "occ_freeze_scale", "occ_freeze_bias", "unregistered",
    "integer", "nonscalar", "orphan", "sink_shape", "sink_dtype", "sink_unregistered",
    "mem_quality", "objbank_mid", "obj_dist_q8", "use_mem_quality_head", "rank3", "string_mid", "bool_mid",
    "spoof", "qkv_string", "qkv_int", "use_flag_type", "accept_flag_type", "reverse_orphan", "native", "wrong_receiver", "wrong_device", "sparse",
])
def test_cpu_g74_invalid_ablations(fault):
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

    model = _build_mini_slimb_128m_qm(d_model=64)
    g._restore_ablations(model, dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True))
    block, qm = model.blocks[5], model.qm_refiner
    mixer = block.mixer
    for name in ("occ_freeze_scale", "occ_freeze_bias"):
        _as_legacy_buffer(mixer, name)
    if fault == "spoof":
        from types import MethodType

        def _sink_attention(qm, *args):
            return type(qm)._cross_attn(qm, *args)

        _sink_attention._is_absent_null_sink_attn = True
        qm._cross_attn = MethodType(_sink_attention, qm)
    elif fault.startswith("qkv_"):
        block._gdn2_qkv_accepts_occ_freeze = "False" if fault == "qkv_string" else 1
    elif fault == "use_mem_quality_head":
        model.config = dataclasses.replace(model.config, use_mem_quality_head=True)
    elif fault in ("mem_quality", "objbank_mid", "obj_dist_q8"):
        setattr(model.mid_corr_block, fault, nn.Identity())
    elif fault in ("string_mid", "bool_mid"):
        model.mid_requery_idx = "3" if fault == "string_mid" else True
    elif fault == "rank3":
        mixer.occ_freeze_scale = torch.ones(1, 1, 1)
    elif fault == "wrong_device":
        mixer.occ_freeze_scale = torch.ones((), device="meta")
    elif fault == "sparse":
        mixer.occ_freeze_bias = torch.ones(1).to_sparse()
    elif fault == "use_flag_type":
        mixer.use_occ_freeze = 1
    elif fault == "accept_flag_type":
        block._gdn2_accepts_occ_freeze = 1
    elif fault == "reverse_orphan":
        del qm.absent_null_sink
    elif fault in ("native", "wrong_receiver"):
        from types import MethodType
        qm._cross_attn = (MethodType(type(qm)._cross_attn, qm) if fault == "native"
                          else MethodType(g._sink_attention, model))
    elif fault == "early":
        early = next(b for b in model.blocks[:model.mid_requery_idx] if b.kind == "G")
        early._gdn2_accepts_occ_freeze = early.mixer.use_occ_freeze = True
        early.mixer.occ_freeze_scale = nn.Parameter(torch.ones(()))
        early.mixer.occ_freeze_bias = nn.Parameter(torch.zeros(()))
    elif fault == "at_midpoint":
        model.mid_requery_idx = 5
    elif fault == "no_bank":
        model.mid_corr_block.mf_bank = None
    elif fault == "no_flag":
        del block._gdn2_accepts_occ_freeze
    elif fault.startswith("occ_freeze_"):
        delattr(mixer, fault)
    elif fault == "unregistered":
        del mixer.occ_freeze_scale
        mixer.occ_freeze_scale = torch.ones(())
    elif fault == "integer":
        mixer.occ_freeze_bias = torch.tensor(1)
    elif fault == "nonscalar":
        mixer.occ_freeze_scale = torch.ones(2)
    elif fault == "orphan":
        del qm._cross_attn
    else:
        del qm.absent_null_sink
        if fault == "sink_unregistered":
            qm.absent_null_sink = torch.zeros(qm.d_q)
        else:
            token = torch.zeros(1, qm.d_q) if fault == "sink_shape" else torch.arange(qm.d_q)
            qm.register_buffer("absent_null_sink", token)
    with pytest.raises(G.UnsupportedStreamingConfigError):
        G.G28B2SlimB128MStreamEngine(model, G.G28B2StreamConfig(cuda_graph=False))


@torch.no_grad()
def test_cpu_g74_signature_and_qm_helper_invalidation(monkeypatch):
    from types import MethodType
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

    model = _build_mini_slimb_128m_qm(d_model=64)
    block, qm = model.blocks[5], model.qm_refiner

    def signature():
        return G._compute_modules_signature((model,))

    with G.G28B2SlimB128MStreamEngine(model, G.G28B2StreamConfig(cuda_graph=False)) as engine:
        def helper():
            engine._ensure_compiled_helpers(torch.device("cpu"), torch.float32)
            return engine._qm_carry_fn

        # Force the collision even on Python builds that delay MethodType reuse.
        monkeypatch.setattr(G, "id", lambda obj: 74 if isinstance(obj, MethodType) else id(obj), raising=False)
        original = helper()
        g._restore_ablations(model, dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True))
        installed = helper()
        assert installed is not original and helper() is installed
        before = signature()
        del qm._cross_attn
        qm._cross_attn = MethodType(type(qm)._cross_attn, qm)
        swapped = helper()
        assert signature() != before and swapped is not installed
        before = signature()
        del qm._cross_attn
        assert signature() != before and helper() is not swapped
        for tensor in (block.mixer.occ_freeze_scale, block.mixer.occ_freeze_bias):
            before = signature()
            tensor.add_(1.)
            assert signature() != before
        before = signature()
        block._gdn2_qkv_accepts_occ_freeze = False
        assert signature() != before

        # Swap registration names without changing the order of tensor identities.
        mx = block.mixer
        for name in ("occ_freeze_scale", "occ_freeze_bias"):
            _as_legacy_buffer(mx, name)
        for kind in ("buffer", "parameter"):
            scale, bias = mx.occ_freeze_scale, mx.occ_freeze_bias
            if kind == "parameter":
                scale = mx.occ_freeze_scale = nn.Parameter(scale)
                bias = mx.occ_freeze_bias = nn.Parameter(bias)
            before = signature()
            del mx.occ_freeze_scale, mx.occ_freeze_bias
            register = getattr(mx, "register_" + kind)
            register("occ_freeze_bias", scale)
            register("occ_freeze_scale", bias)
            assert signature() != before


@torch.no_grad()
def test_cpu_g74_inference_ablation_invalidation():
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

    model = _build_mini_slimb_128m_qm(d_model=64)
    with torch.inference_mode():
        g._restore_ablations(model, dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True))
    with pytest.raises(ValueError, match="inference_mode"):
        G.G28B2SlimB128MStreamEngine(model, G.G28B2StreamConfig(cuda_graph=False))


@torch.no_grad()
def test_cpu_g74_ablation_versions_and_finiteness():
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

    model = _build_mini_slimb_128m_qm(d_model=64)
    g._restore_ablations(model, dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True))
    model.blocks[5]._gdn2_qkv_accepts_occ_freeze = False
    mx = model.blocks[5].mixer
    cfg = G.G28B2StreamConfig(cuda_graph=False, compile_regions=False)
    frame = torch.randn(1, 3, 64, 64)
    with G.G28B2SlimB128MStreamEngine(model, cfg) as engine:
        for tensor in (mx.occ_freeze_scale, mx.occ_freeze_bias, model.qm_refiner.absent_null_sink):
            engine.reset(frame, torch.ones(1, 1, 64, 64))
            before = engine._cache_gen
            tensor.add_(1.)
            with pytest.raises(RuntimeError, match="mid-clip"):
                engine.step(frame)
            assert engine._cache_gen > before
    _as_legacy_buffer(mx, "occ_freeze_scale")
    for bad in (torch.tensor(1e50, dtype=torch.float64), torch.tensor(torch.nan),
                torch._efficientzerotensor(()), torch._neg_view(torch.ones(()))):
        mx.occ_freeze_scale = bad
        with pytest.raises(ValueError, match="occ_freeze_scale"):
            G.G28B2SlimB128MStreamEngine(model, cfg)


@pytest.mark.parametrize("stride", [0, 5])
def test_g74_bitwise_logical_views(stride):
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

    view = torch.zeros(1).as_strided((1,), (stride,))
    for equal in (G._tensors_bitwise_equal, g._bitwise):
        assert equal(view, torch.zeros(1))
        assert equal(view._neg_view(), torch.tensor([-0.]))
        assert not equal(view._neg_view(), view)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_sm103)])
@torch.no_grad()
def test_g74_strided_freeze_and_commit(device):
    gates = [torch.full((2, 1, 3, 8), .25, device=device) for _ in range(3)]
    views = [t[..., ::2] for t in gates]
    args = (torch.tensor([1., -2.], device=device), torch.ones((), device=device), torch.zeros(1, device=device))
    ref = _pr2k_occ_gates(*views, *args)
    assert G._gdn2_occ_freeze_(*views, *args).all()
    for t, expected in zip(gates, ref, strict=True):
        assert torch.equal(t[..., ::2], expected) and (t[..., 1::2] == .25).all()
    state = torch.zeros_like(gates[0])
    ok = torch.tensor([True, True, False, True], device=device)[::2]
    G._commit_gdn2_state(state, torch.ones_like(state), ok)
    assert state[0].all() and not state[1].any()


@pytest.mark.parametrize("mock_cuda", [False, True])
def test_g74_commit_contract(monkeypatch, mock_cuda):
    state = torch.zeros(2, 1, 3, 4)
    nxt = torch.ones_like(state)
    ok = torch.tensor([True, False])
    if mock_cuda:
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
        monkeypatch.setattr(torch.cuda, "device", lambda *_: pytest.fail("unexpected CUDA dispatch"))
    with torch.enable_grad():
        for tensor in (state, nxt):
            tensor.requires_grad_(True)
            for flags in (ok, None):
                with pytest.raises(RuntimeError, match="in-place _commit_gdn2_state requires torch.no_grad"):
                    G._commit_gdn2_state(state, nxt, flags)
            tensor.requires_grad_(False)
        assert not state.any()
        G._commit_gdn2_state(state, nxt, ok)
        assert state[0].all() and not state[1].any()
    with torch.no_grad():
        for bad in (ok[:, None], ok[None, :], ok[:1], ok.long(), ok.to("meta")):
            with pytest.raises(ValueError, match="occupancy validity"):
                G._commit_gdn2_state(state, nxt, bad)


def test_g74_freeze_contract():
    args = [torch.ones(2, 1, 3, 4) for _ in range(3)] + [torch.ones(2), torch.ones(()), torch.zeros(1)]
    for i, bad in ((0, args[0][:, 0]), (1, args[1][:1]), (2, args[2].long()), (3, torch.ones(1)),
                   (4, torch.ones(1, 1)), (5, torch.tensor(0)), (5, torch.zeros(1, device="meta"))):
        with pytest.raises(ValueError):
            G._gdn2_occ_freeze_(*args[:i], bad, *args[i+1:])
    for t in args:
        t.requires_grad_(True)
        with pytest.raises(RuntimeError, match="requires torch.no_grad"):
            G._gdn2_occ_freeze_(*args)
        t.requires_grad_(False)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_sm103)])
@torch.no_grad()
def test_g74_extreme_gates_and_commit(device):
    rng = torch.Generator(device=device).manual_seed(74)
    occ = torch.tensor([-120., -30., -1., 0., 1., 100., torch.inf, -torch.inf, torch.nan], device=device)
    scale, bias = occ.new_tensor([1.125]), occ.new_tensor(-.25)
    gates = [torch.rand(len(occ), 1, 8, 128, device=device, generator=rng) for _ in range(3)]
    original = [t.clone() for t in gates]
    expected = _pr2k_occ_gates(*original, occ, scale, bias)
    ok = G._gdn2_occ_freeze_(*gates, occ, scale, bias)
    assert ok.dtype == torch.bool and torch.equal(ok, torch.isfinite(occ))
    for gate, ref in zip(gates, expected, strict=True):
        torch.testing.assert_close(gate[ok], ref[ok], atol=1e-6 if device == "cuda" else 0., rtol=0)
    assert (gates[0][~ok] == 1).all() and not gates[2][~ok].count_nonzero()
    torch.testing.assert_close(gates[1][~ok], original[1][~ok] * 1e-6, atol=1e-12, rtol=0)
    state = torch.randn(len(occ), 8, 128, 128, device=device, generator=rng)
    nxt = torch.randn(state.shape, device=device, generator=rng)
    nxt[0, 0, 0, :2] = occ.new_tensor([torch.nan, torch.inf])
    ref = torch.where(ok[:, None, None, None] & torch.isfinite(nxt), nxt, state)
    G._commit_gdn2_state(state, nxt, ok)
    assert G._tensors_bitwise_equal(state, ref)
    for sc, bi in ((scale * torch.inf, bias), (scale, bias * torch.nan)):
        assert not G._gdn2_occ_freeze_(*gates, occ, sc, bi).any()


@pytest.mark.parametrize("device,gluon", [("cpu", False), pytest.param("cuda", False, marks=requires_sm103),
                                         pytest.param("cuda", True, marks=requires_sm103)])
@torch.no_grad()
def test_g74_nonfinite_occ_state_guard(device, gluon):
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

    cuda = device == "cuda"
    dt = torch.bfloat16 if cuda else torch.float32
    C = 256 if cuda else 64
    model = _build_mini_slimb_128m_qm(d_model=C, head_dim=128 if cuda else 32, device=device)
    g._restore_ablations(model, dict(qm_absent_null_sink=False, gdn2_l5_soft_occ_freeze=True))
    block = model.blocks[5]
    block.mixer.use_gluon_gdn2 = gluon
    model.requires_grad_(False)
    rng = torch.Generator(device=device).manual_seed(74)
    x = torch.randn(4, 1, 16, 16, C, device=device, dtype=dt, generator=rng)
    occ = torch.tensor([torch.inf, -torch.inf, torch.nan, .25], device=device)
    with G.G28B2SlimB128MStreamEngine(model, G.G28B2StreamConfig(cuda_graph=False)) as engine:
        engine._gdn2_step(5, block, x, True, dt)
        old = engine.gdn2_states[5].clone()
        engine._gdn2_step(5, block, x, False, dt, occ_logit=occ)
        new = engine.gdn2_states[5]
        assert G._tensors_bitwise_equal(old[:3], new[:3]) and not torch.equal(old[3], new[3])
        if cuda:
            assert (engine.gdn2_gluon_calls, engine.gdn2_wave6_calls) == ((2, 0) if gluon else (0, 2))
            name = "_g28b2_gdn2_occ_freeze_kernel"
            kernels = [k for n, k in G.get_runtime_compiled_manifest().values() if n == name]
            assert kernels
            for kernel in kernels:
                assert kernel.n_spills == 0
                audit = g._audit_ptx(name, kernel.asm["ptx"])
                for row in audit["by_mode"].values():
                    assert row["stack_B"] == row["spill_stores_B"] == row["spill_loads_B"] == 0


@pytest.mark.parametrize("saturated", [False, True])
@pytest.mark.parametrize("hooked", [False, True])
@torch.no_grad()
def test_g74_direct_g65_sink_overflow(monkeypatch, hooked, saturated):
    from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g65

    model = _build_mini_slimb_128m_qm(d_model=64)
    g65._install_sink(model)
    qm = model.qm_refiner
    original = qm._cross_attn
    qm.ca_q.weight.zero_()
    qm.ca_q.weight[:, 0] = 2e20
    qm.absent_null_sink.fill_(1e17)
    if saturated:
        qm.mask_q_proj.weight.zero_()
        qm.mask_bias.fill_(20.)
        qm.mask_step_scales.zero_()
        qm.mask_out_scale.zero_()
    assert all(t.isfinite().all() for t in model.state_dict().values())
    model.requires_grad_(False)
    blend = G.g28b2_qm_absent_sink_blend
    overflow = []

    def record(q, token, p, spatial):
        assert qm._cross_attn is original
        score = (q * token).sum(-1, keepdim=True) / math.sqrt(qm.d_q)
        if saturated:
            assert (p == 1.).all()
            overflow.append(torch.isposinf(score).any().item())
        else:
            overflow.append(torch.isposinf(score * (1 - p).mean(-1, keepdim=True)).any().item())
        out = blend(q, token, p, spatial)
        if saturated:
            assert torch.equal(out, spatial)
        return out

    monkeypatch.setattr(G, "g28b2_qm_absent_sink_blend", record)
    frames = torch.randn(1, 2, 3, 64, 64)
    prompt = torch.ones(1, 1, 64, 64)
    cfg = G.G28B2StreamConfig(cuda_graph=False, compile_regions=False, use_nvsubq_fft=False)
    if hooked:
        qm.register_forward_hook(lambda *_: None)
    with G.G28B2SlimB128MStreamEngine(model, cfg) as engine:
        for i in range(2):
            overflow.clear()
            out = engine.reset(frames[:, i], prompt) if i == 0 else engine.step(frames[:, i])
            assert any(overflow)
            for name in ("mask_logits", "occ_logits", "qm_coarse_logits"):
                assert out[name].isfinite().all()
    assert qm._cross_attn is original and original.__func__ is g65._sink_attention


def test_g74_zero_absence_overflow_backward():
    q = torch.full((1, 2, 256), 2e20, requires_grad=True)
    token = torch.full((256,), 1e17, requires_grad=True)
    p = torch.ones(1, 1, 41, requires_grad=True)
    spatial = torch.randn_like(q, requires_grad=True)
    assert (q * token).sum(-1).isposinf().all()
    out = G._qm_absent_sink_blend_torch(q, token, p, spatial)
    assert torch.equal(out, spatial)
    out.sum().backward()
    for t in (q, token, p):
        assert torch.equal(t.grad, torch.zeros_like(t))
    assert torch.equal(spatial.grad, torch.ones_like(spatial))

    # Positive absence with infinite score must saturate cleanly without 0 * inf NaN grads.
    q2 = torch.full((1, 2, 256), 2e20, requires_grad=True)
    tok2 = torch.full((256,), 1e17, requires_grad=True)
    p2 = torch.full((1, 1, 41), 0.5, requires_grad=True)
    sp2 = torch.zeros_like(q2, requires_grad=True)
    out2 = G._qm_absent_sink_blend_torch(q2, tok2, p2, sp2)
    assert out2.isfinite().all() and torch.equal(out2, tok2.expand_as(out2))
    out2.sum().backward()
    for t in (q2, tok2, p2, sp2):
        assert t.grad is not None and t.grad.isfinite().all()
    assert torch.equal(p2.grad, torch.zeros_like(p2))


def test_g74_fp16_zero_score_overflow_and_neg_zero_preservation():
    # D=256, zero queries, FP16 spatial=-40000, token=40000, p_fg=0.9999 -> finite out & grad.
    q = torch.zeros((1, 1, 256), dtype=torch.float16, requires_grad=True)
    tok = torch.zeros((256,), dtype=torch.float16)
    tok[0] = 40000.0
    tok.requires_grad_(True)
    sp = torch.zeros((1, 1, 256), dtype=torch.float16)
    sp[0, 0, 0] = -40000.0
    sp.requires_grad_(True)
    p_fg = torch.full((1, 1, 41), 0.9999, dtype=torch.float32, requires_grad=True)
    out = G._qm_absent_sink_blend_torch(q, tok, p_fg, sp)
    assert out.isfinite().all() and out[0, 0, 0].item() == -40000.0
    out.sum().backward()
    for t in (q, tok, p_fg, sp):
        assert t.grad is not None and t.grad.isfinite().all()
    assert q.grad[0, 0, 0].item() > 0.0

    # Negative spatial zero must be preserved bitwise on the inactive path (grad & no_grad).
    neg0 = torch.full((1, 1, 256), -0.0, dtype=torch.float32, requires_grad=True)
    q0 = torch.zeros((1, 1, 256), dtype=torch.float32, requires_grad=True)
    t0 = torch.ones((256,), dtype=torch.float32, requires_grad=True)
    p1 = torch.ones((1, 1, 41), dtype=torch.float32)
    out_grad = G._qm_absent_sink_blend_torch(q0, t0, p1, neg0)
    assert torch.signbit(out_grad).all()
    # Downstream in-place ops on grad-enabled output must not hit custom-Function view error.
    out_grad.add_(2.0)
    out_grad.sum().backward()
    assert neg0.grad is not None and torch.equal(neg0.grad, torch.ones_like(neg0))
    with torch.no_grad():
        out_ng = G._qm_absent_sink_blend_torch(q0, t0, p1, neg0)
    assert torch.signbit(out_ng).all()


@torch.no_grad()
def test_g74_zero_absence_bf16_autocast(monkeypatch):
    from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g65

    model = _build_mini_slimb_128m_qm(d_model=64)
    g65._install_sink(model)
    qm = model.qm_refiner
    qm.absent_null_sink.fill_(torch.finfo(torch.float32).max)
    qm.mask_q_proj.weight.zero_()
    qm.mask_bias.fill_(20.)
    qm.mask_step_scales.zero_()
    qm.mask_out_scale.zero_()
    model.requires_grad_(False)
    blend = G.g28b2_qm_absent_sink_blend
    calls = []

    def check(q, token, p, spatial):
        assert spatial.dtype == torch.bfloat16 and token.to(spatial.dtype).isposinf().all()
        assert (p == 1.).all()
        out = blend(q, token, p, spatial)
        assert torch.equal(out, spatial)
        calls.append(1)
        return out

    monkeypatch.setattr(G, "g28b2_qm_absent_sink_blend", check)
    frames = torch.randn(1, 2, 3, 64, 64)
    prompt = torch.ones(1, 1, 64, 64)
    cfg = G.G28B2StreamConfig(cuda_graph=False, compile_regions=False, use_nvsubq_fft=False)
    with torch.autocast("cpu", dtype=torch.bfloat16), G.G28B2SlimB128MStreamEngine(model, cfg) as engine:
        for i in range(2):
            calls.clear()
            out = engine.reset(frames[:, i], prompt) if i == 0 else engine.step(frames[:, i])
            assert len(calls) == 2
            for name in ("mask_logits", "occ_logits", "qm_coarse_logits"):
                assert out[name].isfinite().all()


@pytest.mark.parametrize("direct_g65", [False, True])
@torch.no_grad()
def test_g74_stream_sink_projections(direct_g65):
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g
    from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g65

    model = _build_mini_slimb_128m_qm(d_model=64)
    if direct_g65:
        g65._install_sink(model)
    else:
        g._restore_ablations(model, dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=False))
    model.requires_grad_(False)
    frames = torch.randn(1, 2, 3, 64, 64)
    prompt = torch.ones(1, 1, 64, 64)
    cfg = G.G28B2StreamConfig(cuda_graph=False, compile_regions=False, use_nvsubq_fft=False)
    calls = []
    with G.G28B2SlimB128MStreamEngine(model, cfg) as engine, model.qm_refiner.ca_q.register_forward_hook(
            lambda *_: calls.append(1)):
        engine.reset(frames[:, 0], prompt)
        assert len(calls) == 2
        calls.clear()
        engine.step(frames[:, 1])
        assert len(calls) == 2


@requires_sm103
@torch.no_grad()
def test_g74_compiled_qm_sink_sm103():
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g
    from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g65

    model = _build_mini_slimb_128m_qm(d_model=128, device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(74)
    g65._install_sink(model)
    qm = model.qm_refiner
    qm.absent_null_sink.normal_(generator=rng)
    inputs = (torch.randn(1, 1, 16, 16, 128, device="cuda", generator=rng),
              torch.randn(1, qm.num_queries, qm.d_q, device="cuda", generator=rng))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref = G._StatelessQMCarryStep(qm, 2)(*inputs)
        g._restore_ablations(model, dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=False))
        fn = torch.compile(G._StatelessQMCarryStep(qm, 2), fullgraph=True, dynamic=False,
                           options=dict(G.QM_INDUCTOR_OPTIONS_SPILL_FREE))
        for actual, expected in zip(fn(*inputs), ref, strict=True):
            torch.testing.assert_close(actual, expected, atol=.03125, rtol=.02)


@pytest.mark.parametrize("device", ["cpu", "interpreter", pytest.param("cuda", marks=requires_sm103)])
@torch.no_grad()
def test_qm_absent_sink_blend(device):
    if device == "interpreter" and os.environ.get("TRITON_INTERPRET") != "1":
        pytest.importorskip("triton")
        subprocess.run([sys.executable, "-B", "-W", "error:invalid value encountered:RuntimeWarning", "-c",
                        "from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g28_128m_o1_stream_sm103 "
                        "import test_qm_absent_sink_blend as check; check('interpreter')"],
                       cwd=_REPO, env=_interpreter_env(), check=True)
        return

    target = "cuda" if device == "cuda" else "cpu"
    rng = torch.Generator(device=target).manual_seed(7463)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        p = torch.ones(4, 1, 41, device=target, dtype=dtype)
        p[1, 0, 0] = 1. - torch.finfo(dtype).eps
        p[2].zero_()
        q = torch.tensor([1e4, 1e4, torch.inf, torch.inf], device=target).view(4, 1, 1)
        tok, buf = torch.ones(1, device=target), torch.zeros_like(q)
        buf[3].fill_(.25)
        if device == "interpreter":
            G._g28b2_qm_absent_sink_blend_kernel[(4, 1)](
                q, tok, p, buf, 41, Q=1, D=1, BLOCK_D=1, BLOCK_N=256,
                SQRT_D=1., num_warps=4, enable_fp_fusion=False)
            out = buf
        else:
            out = G.g28b2_qm_absent_sink_blend(q, tok, p, buf)
        deficit = (1. - p[1].float().cpu()).mean()
        odds = 1e4 * deficit
        assert out[3].item() == .25
        assert out[0].item() == 0. and out[2].item() == 1.
        assert out[1].item() == (odds / (1. + odds)).item()

    if device == "interpreter":
        from second_opt.vos.sm103_speedups.query_mask_k2_sm103 import QueryMaskRefinerLoop
        from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g65
        from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

        class SinkQM:
            _cross_attn = QueryMaskRefinerLoop._cross_attn
            n_fg = n_bg = 8
            num_heads, head_dim, d_q = 4, 64, 256
            ca_q = ca_o = nn.Identity()
            mask_attn_bias_scale = torch.ones(2)
            absent_null_sink = torch.full((256,), 32.)

        qm = SinkQM()
        q = torch.full((1, 16, 256), 32.)
        for N, count, absent in ((41, 0, 0.), (41, 41, 1.), (4096, 1, 2**-26), (4096, 8, 2**-23),
                                 (4096, 1025, 1025 * 2**-35)):
            coarse = torch.full((1, 1, N), -100. if count == N else 20.)
            if count == 1025:
                coarse[..., :count] = 16.
            elif N == 4096:
                coarse[..., 2048:2048 + count * 256:256] = torch.logit(torch.tensor(1. - 2**-14))
            p = coarse.sigmoid()
            assert (1 - p).mean().item() == absent
            reduced = torch.empty(1)
            G._g28b2_qm_bias_and_absent_kernel[(1,)](
                coarse, qm.mask_attn_bias_scale, torch.empty(1, 1, 16, N), reduced, N,
                Q=16, N_FG=8, BLOCK_N=256, num_warps=4, enable_fp_fusion=False)
            assert reduced.item() == absent
            kv = torch.zeros(1, N, 256)
            expected = g65._sink_attention(qm, q, kv, kv, coarse)
            assert torch.equal(G._g28b2_qm_sink_cross_attn(qm, q, kv, kv, coarse), expected)
            assert torch.equal(g._sink_attention(qm, q, kv, kv, coarse), expected)
            odds = torch.tensor(16384. * absent)
            assert (expected == 32. * (odds / (1. + odds))).all()
            buf = torch.zeros_like(q)
            fallback = G._qm_absent_sink_blend_torch(q, qm.absent_null_sink, p, buf)
            G._g28b2_qm_absent_sink_blend_kernel[(1, 16)](
                q, qm.absent_null_sink, p, buf, N, Q=16, D=256, BLOCK_D=256,
                BLOCK_N=256, SQRT_D=16., num_warps=4, enable_fp_fusion=False)
            assert torch.equal(buf, expected) and torch.equal(fallback, expected)

    # The interpreter's BF16 round-to-nearest path is covered by test_qm_bias_and_absent_interpreter.
    dtypes = (torch.float32,) if device == "interpreter" else (torch.float32, torch.bfloat16, torch.float16)
    for dtype in dtypes:
        for N, D in ((1024, 256), (4096, 256), (300, 192)):
            B, Q = 2, 16
            q = torch.randn(B, Q, D, device=target, dtype=dtype, generator=rng)
            token = torch.randn(D, device=target, generator=rng)
            q[:, 0], q[:, 1] = -token, token
            p = torch.rand(B, 1, N, device=target, generator=rng)
            p[0].mul_(.25)
            spatial = torch.randn(q.shape, dtype=dtype, device=target, generator=rng)
            for tok in (token, torch.zeros_like(token)):
                score = (q.float() * tok.float()).sum(-1, keepdim=True) / math.sqrt(D)
                absent = (1 - p).mean(-1, keepdim=True)
                odds = torch.where(score >= 0, score, 0.) * absent
                mass = (odds / (1 + odds)).to(dtype)
                expected = spatial + mass * (tok.to(dtype) - spatial)
                buf = spatial.clone()
                if device == "interpreter":
                    G._g28b2_qm_absent_sink_blend_kernel[(B, Q)](
                        q, tok, p, buf, N, Q=Q, D=D, BLOCK_D=G.triton.next_power_of_2(D),
                        BLOCK_N=256, SQRT_D=math.sqrt(D), num_warps=4, enable_fp_fusion=False)
                    actual = buf
                    reference = G._qm_absent_sink_blend_torch(q, tok, p, spatial)
                    torch.testing.assert_close(actual, reference, rtol=0, atol=2e-6)
                else:
                    actual = G.g28b2_qm_absent_sink_blend(q, tok, p, buf)
                    if device == "cuda":
                        assert actual is buf
                    else:
                        assert G._tensors_bitwise_equal(buf, spatial)
                assert G._tensors_bitwise_equal(actual[:, 0], spatial[:, 0])
                if tok is token:
                    assert not torch.equal(actual[:, 1], spatial[:, 1])
                else:
                    assert G._tensors_bitwise_equal(actual, spatial)
                atol = 0 if device == "cpu" or dtype == torch.bfloat16 else (2e-3 if dtype == torch.float16 else 2e-6)
                torch.testing.assert_close(actual, expected, rtol=0, atol=atol)
    if device == "cuda":
        kernels = [k for n, k in G.get_runtime_compiled_manifest().values()
                   if n == "_g28b2_qm_absent_sink_blend_kernel"]
        assert kernels and all(k.n_spills == 0 for k in kernels)


@torch.no_grad()
def test_qm_bias_and_absent_interpreter():
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.importorskip("triton")
        subprocess.run([sys.executable, "-B", "-W", "error::RuntimeWarning", "-c",
                        "from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g28_128m_o1_stream_sm103 "
                        "import test_qm_bias_and_absent_interpreter as check; check()"],
                       cwd=_REPO, env=_interpreter_env(), check=True)
        return

    from contextlib import nullcontext
    from types import SimpleNamespace

    B, Q, D = 2, 16, 256
    rng = torch.Generator().manual_seed(76)
    q = torch.randn(B, Q, D, generator=rng).bfloat16()
    token = torch.randn(D, generator=rng)
    q[:, 0], q[:, 1] = token, -token
    spatial = torch.randn(B, Q, D, generator=rng).bfloat16()
    scale = torch.tensor([1.25, .75])
    for N in (64, 256, 257, 1024, 4096):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            coarse = torch.full((B, 1, N), 100., dtype=dtype)
            coarse[0, 0] = torch.tensor([-100., 100., 0., 3., -3., 0., 100., 100.]).repeat(N // 8 + 1)[:N]
            coarse[1, 0, -1] = -100.  # Only the final tile contributes.
            bias = torch.empty(B, 1, Q, N, dtype=torch.bfloat16)
            absent = torch.empty(B)
            G._g28b2_qm_bias_and_absent_kernel[(B,)](
                coarse, scale, bias, absent, N, Q=Q, N_FG=8, BLOCK_N=256, num_warps=4, enable_fp_fusion=False)
            p = coarse.float().sigmoid()
            fg = scale[0] * p.clamp_min(1e-3).log()
            bg = scale[1] * (1. - p).clamp_min(1e-3).log()
            expected_bias = torch.cat([fg.expand(B, 8, N), bg.expand(B, 8, N)], 1).unsqueeze(1)
            assert (bias.float() - expected_bias.bfloat16().float()).abs().max() < 1e-3
            deficit = torch.zeros(B)
            for tile in p[:, 0].split(256, dim=1):
                deficit += (1. - tile).sum(1)
            assert torch.equal(absent, deficit / N)
            expected = G._qm_absent_sink_blend_torch(q, token, p, spatial)
            actual = G.g28b2_qm_absent_sink_blend(q, token, None, spatial, absent=absent)
            assert (actual.float() - expected.float()).abs().max() < 1e-3

        # Exercise both launches through the CUDA dispatch guards on CPU.
        kv = torch.randn(B, N, D, generator=rng).bfloat16()
        qm = SimpleNamespace(num_heads=8, head_dim=32, n_fg=8, n_bg=8, ca_q=nn.Identity(),
                             ca_o=nn.Identity(), mask_attn_bias_scale=scale, absent_null_sink=token)
        expected = G._g28b2_qm_sink_cross_attn(qm, q, kv, kv, coarse)
        launches = []
        launch = G._launch_g28b2

        def record(kernel, name, grid, *args, **kwargs):
            launches.append((name, grid, kwargs.get("HAS_ABSENT")))
            return launch(kernel, name, grid, *args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
            patch.setattr(torch.cuda, "device", nullcontext)
            patch.setattr(G, "_launch_g28b2", record)
            actual = G._g28b2_qm_sink_cross_attn(qm, q, kv, kv, coarse)
        assert launches == [("_g28b2_qm_bias_and_absent_kernel", (B,), None),
                            ("_g28b2_qm_absent_sink_blend_kernel", (B, Q), True)]
        assert actual.dtype == torch.bfloat16
        assert (actual.float() - expected.float()).abs().max() < 1e-3


def test_qm_absent_sink_blend_shapes_and_grad():
    blend = G.g28b2_qm_absent_sink_blend
    q = torch.ones(2, 3, 4, requires_grad=True)
    token = torch.zeros(4, requires_grad=True)
    p = torch.full((2, 1, 17), .5)
    spatial = torch.ones_like(q)
    blend(q, token, p, spatial).sum().backward()
    assert (token.grad < 0).all()  # Preserve the right derivative at score == 0.
    for args in ((q, token, p, spatial[:1]), (q, token[None], p, spatial),
                 (q, token, p[:, 0], spatial), (q, token, p[..., :0], spatial)):
        with pytest.raises(ValueError):
            blend(*args)

    # FP16 mass underflow with finite positive score must preserve native G65 gradients.
    def _g65_ref(q_p, tok, p_f, sp):
        sc = (q_p.float() * tok.float()).sum(-1, keepdim=True) / math.sqrt(q_p.shape[-1])
        od = torch.where(sc >= 0, sc, 0.) * (1. - p_f.float()).mean(-1, keepdim=True)
        m = (od / (1. + od)).to(sp.dtype)
        return sp + m * (tok.to(sp.dtype) - sp)

    q_ref = torch.ones((1, 1, 256), dtype=torch.float16, requires_grad=True)
    tok_ref = torch.zeros((256,), dtype=torch.float32)
    tok_ref[0] = 1e-7
    tok_ref.requires_grad_(True)
    sp_ref = torch.full((1, 1, 256), 0.5, dtype=torch.float16, requires_grad=True)
    p_ref = torch.zeros((1, 1, 41), dtype=torch.float32, requires_grad=True)
    o_ref = _g65_ref(q_ref, tok_ref, p_ref, sp_ref)
    o_ref.sum().backward()

    q_got = q_ref.detach().clone().requires_grad_(True)
    tok_got = tok_ref.detach().clone().requires_grad_(True)
    sp_got = sp_ref.detach().clone().requires_grad_(True)
    p_got = p_ref.detach().clone().requires_grad_(True)
    o_got = blend(q_got, tok_got, p_got, sp_got)
    o_got.sum().backward()
    assert torch.equal(o_got, o_ref)
    assert torch.allclose(tok_got.grad, tok_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(q_got.grad, q_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(p_got.grad, p_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(sp_got.grad, sp_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kind", [
    "bf16", "fp16", "fp32", "singleton", "freeze", "commit", "stock",
    "bias_bf16", "bias_fp16", "bias_fp32", "absent_bf16", "absent_fp16", "absent_fp32",
])
def test_g74_offline_sm103a(kind, tmp_path, monkeypatch):
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

    monkeypatch.setattr(g, "_WORK", tmp_path)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    if kind == "freeze":
        kernel = G._g28b2_gdn2_occ_freeze_kernel
        constants = dict(OCC_STRIDE=1, H=8, D=128, BLOCK_D=128)
        types = ["*fp32"] * 6 + ["*i1"]
    elif kind in ("commit", "stock"):
        kernel = G._g28b2_gdn2_occ_commit_kernel
        constants = dict(ROW=8 * 128 * 128, BLOCK=256, HAS_OK=kind == "commit")
        types = ["*fp32", "*fp32", "*i1" if kind == "commit" else "*fp32"]
    elif kind.startswith("bias_"):
        kernel = G._g28b2_qm_bias_and_absent_kernel
        constants = dict(Q=16, N_FG=8, BLOCK_N=256)
        types = ["*fp32", "*fp32", "*" + kind.removeprefix("bias_"), "*fp32", "i32"]
    elif kind.startswith("absent_"):
        kernel = G._g28b2_qm_absent_sink_blend_kernel
        constants = dict(N=1, Q=16, D=256, BLOCK_D=256, BLOCK_N=256, SQRT_D=16., HAS_ABSENT=True)
        dtype = "*" + kind.removeprefix("absent_")
        types = [dtype, "*fp32", "*fp32", dtype]
    elif kind == "singleton":
        # Triton specializes integer arguments equal to one as constexpr.
        kernel = G._g28b2_qm_absent_sink_blend_kernel
        constants = dict(N=1, Q=1, D=1, BLOCK_D=1, BLOCK_N=256, SQRT_D=1., HAS_ABSENT=False)
        types = ["*fp32"] * 4
    else:
        kernel = G._g28b2_qm_absent_sink_blend_kernel
        constants = dict(Q=16, D=256, BLOCK_D=256, BLOCK_N=256, SQRT_D=16., HAS_ABSENT=False)
        types = [f"*{kind}", "*fp32", "*fp32", f"*{kind}", "i32"]
    signature = dict(zip(kernel.arg_names, types + ["constexpr"] * len(constants), strict=True))
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(len(types))}
    src = ASTSource(kernel, signature, constexprs=constants, attrs=attrs)
    obj = triton.compile(src, target=GPUTarget("cuda", 103, 32),
                         options={"num_warps": 4, "enable_fp_fusion": False})
    ptx = obj.asm["ptx"]
    if kind in ("bf16", "fp16", "fp32") or kind.startswith("bias_"):
        # Divide the deficit directly. No subtract-from-one round trip.
        divs = re.findall(r"div\.rn\.f32\s+(%\w+),", ptx)
        absent = divs[-1] if kind.startswith("bias_") else divs[0]
        assert not re.search(rf"add\.rn\.f32\s+%\w+, {absent}, 0fBF800000;", ptx)
    if kind in ("bf16", "fp16", "fp32"):
        pred = re.search(rf"setp\.gt\.f32\s+(%\w+), {absent}, 0f00000000;", ptx)
        assert pred
        masked = re.search(rf"selp\.f32\s+(%\w+), %\w+, 0f00000000, {pred[1]};", ptx)
        assert masked
        operands = rf"(?:{absent}, {masked[1]}|{masked[1]}, {absent})"
        assert re.search(rf"mul\.rn\.f32\s+%\w+, {operands};", ptx[masked.end():])
    audit = g._audit_ptx(kernel.__name__, ptx)
    assert audit["atomics"] == audit["div64"] == audit["pred_barriers"] == 0
    assert set(audit["by_mode"]) == {"O3", "RA2", "RUL2"}
    register_limit = 32 if kind.startswith("bias_") else 10 if kind in ("commit", "stock") else 19
    for row in audit["by_mode"].values():
        assert row["registers"] <= register_limit
        assert row["stack_B"] == row["spill_stores_B"] == row["spill_loads_B"] == 0


@torch.no_grad()
def test_g74_sink_device_guard_and_materialization(monkeypatch):
    from contextlib import contextmanager

    # Exercise the actual dispatch on CPU, with a simulated non-current device.
    active, launches = [], []

    @contextmanager
    def guard(device):
        active.append(device)
        yield
        active.pop()

    def launch(kernel, name, grid, q, token, p, out, n, **kwargs):
        assert active == [out.device]
        assert grid == q.shape[:2]
        for t in (q, token, p, out):
            assert t.is_contiguous() and t.data_ptr() and not t.is_neg()
        assert not any(torch._C._is_alias_of(t, out) for t in (q, token, p))
        launches.append(out)
        out.copy_(G._qm_absent_sink_blend_torch(q, token, p, out))

    pytest.importorskip("triton")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "device", guard)
    monkeypatch.setattr(G, "_launch_g28b2", launch)
    blend = G.g28b2_qm_absent_sink_blend
    q = torch.ones(2, 3, 4)
    tok = torch.ones(4)
    fg = torch.zeros(2, 1, 41)
    for spatial in (q, q._neg_view(), torch._efficientzerotensor(q.shape), q[:1].expand_as(q),
                    torch.zeros(2, 4, 3).transpose(1, 2)):
        expected = G._qm_absent_sink_blend_torch(q, tok, fg, spatial.clone())
        actual = blend(q, tok, fg, spatial)
        assert actual is not spatial and torch.equal(actual, expected)
    fresh = torch.zeros_like(q)
    assert blend((-q)._neg_view(), (-tok)._neg_view(), torch._efficientzerotensor(fg.shape), fresh) is fresh
    assert len(launches) == 6 and not active
    for i in range(4):
        args = [q, tok, fg, fresh]
        args[i] = args[i].double()
        assert torch.equal(blend(*args), G._qm_absent_sink_blend_torch(*args))
        args[i] = args[i].long()
        with pytest.raises(ValueError, match="floating"):
            blend(*args)
    large = q[:, :1].expand(-1, 65536, -1)
    assert torch.equal(blend(large, tok, fg, large), large)
    assert len(launches) == 6


def test_g74_flattened_offsets_are_wide():
    pytest.importorskip("triton")
    import inspect

    for kernel in (G._g28b2_qm_bias_and_absent_kernel, G._g28b2_qm_absent_sink_blend_kernel,
                   G._g28b2_gdn2_occ_freeze_kernel, G._g28b2_gdn2_occ_commit_kernel):
        src = inspect.getsource(kernel.fn)
        for line in src.splitlines():
            if "tl.program_id(" in line or "tl.arange(" in line:
                assert ".to(tl.int64)" in line


@torch.no_grad()
def test_gdn2_commit_interpreter():
    pytest.importorskip("triton")
    if os.environ.get("TRITON_INTERPRET") != "1":
        subprocess.run([sys.executable, "-B", "-c",
                        "from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g28_128m_o1_stream_sm103 "
                        "import test_gdn2_commit_interpreter as check; check()"],
                       cwd=_REPO, env=_interpreter_env(), check=True)
        return
    nxt = torch.randn(2, 1, 1, 259)
    nxt[..., 255:] = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.])
    ok = torch.tensor([True, False])
    for flags in (None, ok):
        state = torch.randn_like(nxt)
        expected = state.clone()
        G._commit_gdn2_state(expected, nxt, flags)
        if flags is None:
            G._g28b2_gdn2_occ_commit_kernel[(2, 2)](nxt, state, state, ROW=259, BLOCK=256, HAS_OK=False)
        else:
            G._g28b2_gdn2_occ_commit_kernel[(2, 2)](nxt, state, flags, ROW=259, BLOCK=256)
        assert G._tensors_bitwise_equal(state, expected)


@torch.no_grad()
@pytest.mark.parametrize("has_ok", [False, True])
def test_gdn2_commit_dispatch(monkeypatch, has_ok):
    from contextlib import nullcontext

    pytest.importorskip("triton")
    state = torch.zeros(2, 1, 1, 259)
    nxt = torch.ones_like(state)
    flags = torch.tensor([False, True]) if has_ok else None
    launches = []

    def launch(kernel, name, grid, src, dest, ok, **options):
        assert kernel is G._g28b2_gdn2_occ_commit_kernel
        assert src is nxt and dest is state and ok is (flags if has_ok else state)
        assert grid == (2, 2) and options["ROW"] == 259 and options["BLOCK"] == 256
        launches.append(options["HAS_OK"])

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(G, "_launch_g28b2", launch)
    G._commit_gdn2_state(state, nxt, flags)
    assert launches == [has_ok]


def test_zero_precomputed_absence_right_derivative():
    q, token = torch.ones(1, 1, 1), torch.ones(1)
    absent = torch.zeros(1, requires_grad=True)
    out = G.g28b2_qm_absent_sink_blend(q, token, None, torch.zeros_like(q), absent=absent)
    out.sum().backward()
    assert out.item() == 0. and absent.grad.item() == 1.


def test_sink_raw_write_autograd_versions(monkeypatch):
    from contextlib import nullcontext

    pytest.importorskip("triton")
    q, token, p = torch.ones(1, 1, 1), torch.ones(1), torch.zeros(1, 1, 1)
    spatial = torch.full_like(q, 3., requires_grad=True)
    loss = spatial.square().sum()
    fresh = spatial.detach().clone()
    saved = (fresh * spatial).sum()

    def raw_launch(kernel, name, grid, query, tok, prob, dest, n, **options):
        dest.numpy().fill(2.)  # Like Triton, bypass the PyTorch version counter.

    with monkeypatch.context() as patch, torch.no_grad():
        patch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
        patch.setattr(torch.cuda, "device", nullcontext)
        patch.setattr(G, "_launch_g28b2", raw_launch)
        blend = G.g28b2_qm_absent_sink_blend
        assert blend(q, token, p, spatial).item() == 2.
        assert spatial.item() == 3. and spatial._version == 0
        view = fresh.view_as(q)
        assert blend(q, token, p, view) is not view and fresh.item() == 3.
        assert blend(q, token, p, fresh) is fresh
    loss.backward()
    assert spatial.grad.item() == 6.
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        saved.backward()


@pytest.mark.parametrize("has_ok", [False, True])
@torch.no_grad()
def test_commit_shifted_contiguous_views(monkeypatch, has_ok):
    from contextlib import nullcontext

    pytest.importorskip("triton")
    storage = torch.arange(1026.)
    flags = torch.ones(1, dtype=torch.bool) if has_ok else None
    src = storage[:513].view(1, 1, 1, -1)

    def launch(kernel, name, grid, candidate, dest, ok, **options):
        assert grid == (1, 3) and options["HAS_OK"] == has_ok
        assert (candidate is src) == (offset != 1)
        for i in range(0, 513, 256):
            dest[..., i:i+256].copy_(candidate[..., i:i+256].clone())

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(G, "_launch_g28b2", launch)
    for offset in (0, 513, 1):
        dest = storage[offset:offset+513].view_as(src)
        expected = src.clone()
        G._commit_gdn2_state(dest, src, flags)
        assert torch.equal(dest, expected)


@pytest.mark.parametrize("dtype,value", [(torch.bfloat16, 256.), (torch.float16, 2048.)])
def test_zero_absence_uses_rounded_sink_derivative(dtype, value):
    spatial = torch.full((1, 1, 1), value, dtype=dtype)
    absent = torch.zeros(1, requires_grad=True)
    out = G.g28b2_qm_absent_sink_blend(torch.ones_like(spatial), torch.tensor([value + 1.]),
                                       None, spatial, absent=absent)
    out.sum().backward()
    assert torch.equal(out, spatial) and absent.grad.item() == 0.


@pytest.mark.parametrize("has_ok", [False, True])
def test_eager_commit_shifted_overlap(has_ok):
    storage = torch.arange(514.)
    source = storage[:-1].reshape(1, 1, 1, -1)
    dest = storage[1:].view_as(source)
    expected = source.clone()
    G._commit_gdn2_state(dest, source, torch.ones(1, dtype=torch.bool) if has_ok else None)
    assert torch.equal(dest, expected)


def test_gdn2_raw_versions_and_physical_overlap():
    from contextlib import nullcontext

    pytest.importorskip("triton")
    if os.environ.get("TRITON_INTERPRET") != "1":
        subprocess.run([sys.executable, "-B", "-c",
                        "from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g28_128m_o1_stream_sm103 "
                        "import test_gdn2_raw_versions_and_physical_overlap as check; check()"],
                       cwd=_REPO, env=_interpreter_env(), check=True)
        return
    shape = (1, 1, 1, 513)
    gates = [torch.full(shape, 3., requires_grad=True) for _ in range(3)]
    losses = [gate.square().sum() for gate in gates]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
        patch.setattr(torch.cuda, "device", nullcontext)
        for flags in (None, torch.ones(1, dtype=torch.bool)):
            buf = torch.full(shape, 3., requires_grad=True)
            loss = buf.square().sum()
            with torch.no_grad():
                G._commit_gdn2_state(buf, torch.full_like(buf, 2.), flags)
                assert (buf == 2.).all() and buf._version > 0
                storage = torch.arange(514.)
                src = torch.from_dlpack(storage[:-1]).view(shape)
                dst = torch.from_dlpack(storage[1:]).view(shape)
                assert not torch._C._is_alias_of(src, dst)
                expected = src.clone()
                G._commit_gdn2_state(dst, src, flags)
                assert torch.equal(dst, expected)
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                loss.backward()
        with torch.no_grad():
            dst = torch.full(shape, 3.)
            valid = dst.view(torch.bool).flatten()[:1]
            valid.fill_(True)
            G._commit_gdn2_state(dst, torch.full_like(dst, 2.), valid)
            assert (dst == 2.).all()
            G._gdn2_occ_freeze_(*gates, torch.zeros(1), torch.ones(()), torch.zeros(()))
        for gate, loss in zip(gates, losses, strict=True):
            assert gate._version > 0 and (gate != 3.).all()
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                loss.backward()
        with torch.inference_mode():
            dst = torch.full(shape, 3.)
            G._commit_gdn2_state(dst, torch.full_like(dst, 2.), None)
            assert (dst == 2.).all()
            G._gdn2_occ_freeze_(*gates, torch.zeros(1), torch.ones(()), torch.zeros(()))


def test_sink_opposite_sign_interpreter():
    pytest.importorskip("triton")
    if os.environ.get("TRITON_INTERPRET") != "1":
        subprocess.run([sys.executable, "-B", "-c",
                        "from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g28_128m_o1_stream_sm103 "
                        "import test_sink_opposite_sign_interpreter as check; check()"],
                       cwd=_REPO, env=_interpreter_env(), check=True)
        return
    p = torch.full((1, 1, 4096), 20.)
    p[..., :1025] = 16.
    p = p.sigmoid()
    absent = (1. - p).mean().reshape(1)
    for dtype, value in ((torch.float16, 40000.), (torch.float32, 2e38), (torch.bfloat16, 2e38)):
        token = torch.tensor([value], dtype=dtype)
        spatial = -token.view(1, 1, 1)
        q = torch.ones_like(spatial)
        expected = G.g28b2_qm_absent_sink_blend(q, token, p, spatial)
        assert expected.isfinite().all()
        assert expected.item() == (-39904. if dtype == torch.float16 else token.item())
        for precomputed in (False, True):
            buf = spatial.clone()
            G._g28b2_qm_absent_sink_blend_kernel[(1, 1)](
                q, token, absent if precomputed else p, buf, p.numel(), Q=1, D=1, BLOCK_D=1,
                BLOCK_N=256, SQRT_D=1., HAS_ABSENT=precomputed, num_warps=4, enable_fp_fusion=False)
            assert torch.equal(buf, expected)


@pytest.mark.parametrize("value", [1, 0, None, "True", 0.5])
def test_area_rescue_requires_bool(value):
    with pytest.raises(TypeError, match="area_rescue"):
        G.G28B2StreamConfig(area_rescue=value)


@pytest.mark.parametrize("value", [False, 1, None, ".5", -.01, 1.01, float("nan"), float("inf")])
def test_anchor_warp_min_dice_domain(value):
    with pytest.raises((ValueError, TypeError), match="anchor_warp_min_dice"):
        G.G28B2StreamConfig(anchor_warp_min_dice=value)


def test_area_rescue_consecutive_bounds_and_no_host_reads(monkeypatch):
    pa = torch.full((4,), 256.)
    streak = torch.zeros(4, dtype=torch.int32)
    prev = torch.zeros_like(pa)
    valid = torch.ones(4, dtype=torch.bool)
    occ = torch.full((4,), 6.)

    def tick(areas, fg=6., occupancy=occ):
        logits = torch.where(torch.arange(4097) < torch.tensor(areas)[:, None], fg, -6.)[:, None]
        with monkeypatch.context() as patch:
            for name in ("item", "tolist", "cpu", "numpy", "__bool__", "__float__", "__int__"):
                patch.setattr(torch.Tensor, name, lambda *_: pytest.fail("host read during rescue"))
            return G.g28b2_frame_quality(logits, occupancy, mode="occ_fg_conf", prompt_area=pa,
                                         _rescue=(streak, prev, valid))

    assert not tick([16, 4096, 20, 1200]).any()
    assert streak.tolist() == [1] * 4
    assert torch.equal(tick([32, 2048, 41, 2500]), torch.tensor([.16, .16, 0., 0.]))
    assert streak.tolist() == [2, 2, 1, 1] and prev.tolist() == [32, 2048, 41, 2500]
    q = tick([15, 4097, 64, 1024])
    assert not q[:2].any() and (q[2:] > .9).all()
    assert not streak.any() and not prev.any()
    areas = [24] * 4
    for fg, occupancy in ((1.7, occ), (6., torch.full_like(occ, 2.19)),
                          (float("nan"), occ), (6., torch.full_like(occ, float("inf")))):
        assert not tick(areas).any() and (streak == 1).all()
        assert not tick(areas, fg, occupancy).any() and not streak.any() and not prev.any()
    tick(areas)
    valid[0] = False
    pa[1] = float("nan")
    pa[2] = 0
    q = tick(areas)
    assert streak.tolist() == [0, 0, 0, 2] and prev.tolist() == [0., 0., 0., 24.]
    assert q[0] == q[1] == 0 and q[2] > .9 and q[3] == .16


@pytest.mark.parametrize("delayed", [False, True])
@pytest.mark.parametrize("rescue", [False, True])
def test_anchor_warp_veto_after_rescue_and_before_zero_threshold_commit(monkeypatch, delayed, rescue):
    model = _build_mini_slimb_128m_qm(d_model=64)
    cfg = G.G28B2StreamConfig(compile_regions=False, cuda_graph=False, kv_policy="fifo", min_commit_qual=0.,
                              qm_vis_gate=True, mf_delayed_rel=delayed, mf_num_mature=4 if delayed else 0,
                              quality_mode="occ_fg_conf", area_rescue=rescue, anchor_warp_min_dice=.5)
    frame, mask = torch.randn(2, 3, 64, 64), torch.ones(2, 1, 64, 64)
    if rescue:
        mask[:, :, 8:] = 0
    with G.G28B2SlimB128MStreamEngine(model, cfg) as engine:
        engine.reset(frame, mask)
        original = engine._anchor_cv_step
        decoder = engine._decoder_step

        def anchor(*args, **kwargs):
            result = original(*args, **kwargs)
            warp = torch.ones_like(result["p_warp"])
            warp[0].zero_()
            return dict(result, p_warp=warp)

        def decode(*args, **kwargs):
            result, finite = decoder(*args, **kwargs)
            return {k: torch.full_like(v, 8.) for k, v in result.items()}, finite

        with monkeypatch.context() as patch:
            patch.setattr(engine, "_anchor_cv_step", anchor)
            patch.setattr(engine, "_decoder_step", decode)
            seed = engine.qm_state.clone()
            engine.step(frame)
            if rescue:
                assert not engine._last_q.any()
            engine.step(frame)
            assert engine._last_anchor_dice[0] == 0 and engine._last_anchor_dice[1] > .99
            assert engine._last_q[0] == 0 and torch.equal(engine.qm_state[0], seed[0])
            if rescue:
                assert engine._last_q[1] == .16 and engine._rescue_streak.tolist() == [2, 2]
            else:
                assert engine._last_q[1] > .99
            if delayed:
                assert torch.equal(engine.mf_reliability, engine._last_q * engine._last_anchor_dice)
            for bank in engine.kv_banks.values():
                assert bank.valid.sum(1).tolist() == [0, 2]
        ptrs = engine._anchor_ptr_sig()
        engine.reset(frame, mask)
        assert engine._anchor_ptr_sig() == ptrs
        if rescue:
            for state in (engine._rescue_prev_area, engine._rescue_streak):
                assert state.data_ptr() in ptrs and not state.any()


@pytest.mark.parametrize("quality_mode", ["occ_fg_conf", "fg_conf"])
def test_disabled_recovery_preserves_legacy_quality_bits(quality_mode):
    cfg = G.G28B2StreamConfig(quality_mode=quality_mode)
    assert not cfg.area_rescue and cfg.anchor_warp_min_dice == 0.
    area = torch.tensor([0, 3, 4, 8, 16, 64, 128, 129, 511])
    pa = torch.full((len(area),), 32.)
    inside = torch.arange(512)[None] < area[:, None]
    logits = torch.where(inside, torch.linspace(1., 8., 512), -3.).view(-1, 1, 1, 16, 32)
    occ = torch.linspace(-45., 45., len(area))
    expected = G.compute_fg_conf_quality_g28b2(logits[:, 0, 0].sigmoid())
    if quality_mode == "occ_fg_conf":
        expected = torch.where((area < .25 * pa) | (area > 4 * pa), 0.,
                               expected * occ.clamp(-40., 40.).sigmoid())
    actual = G.g28b2_frame_quality(logits, occ, mode=quality_mode, prompt_area=pa)
    assert G._tensors_bitwise_equal(actual, expected)
