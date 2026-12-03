#!/usr/bin/env python3
"""CPU-only verification & parity test suite for Walnut Request #4 (`stateful_streaming_128m.py`).

STRICTLY CPU-ONLY (`CUDA_VISIBLE_DEVICES=""`, ZERO GPU usage).

Covers:
  - Test 1: Exact Parity (`T <= K_mem`) — per-submodule isolated parity (`PreTrunk`, `HyenaND3D`
            `2d_plus_1d_causal` & `3d`, `GDN2` standard & `M3`+`occ_freeze`, `FA3D` full-res &
            `AsymKV 2x2` & `3d` RoPE & `v0_resid`, `MidTrunk` incl. `SAMURAIMotionGate` & `MFBank`,
            `Decoder` incl. `DualPathS4` & `FastIC2`, `ALF-Win4` & `ALF-Full`) PLUS end-to-end
            mini `CorrHyena4DV3` (`2H:2G:4A`, plain, `ALF-Win4`, `ALF-Full`, `CMM-sink`, and
            non-square portrait/landscape `H != W` geometry) to `< 1e-4` FP32!
  - Test 2: Strict Causality (`0.0` exact diff on `<= t` when perturbing `t' > t`) across
            `StatefulVOSStreamer`, `SlidingWindowReferenceRunner`, and `ALFSlotCarrySlidingWindowAdapter`.
  - Test 3: Bounded `O(1)` Memory Across `T=60` Frames (`K_mem=8`) across `"fifo"`, `"quality"`,
            `"recent2"`, and both `asym_kv_mode` (`"match_causal_full"`, `"pool_t_gt_0"`), proving
            strictly constant state bytes from frame 8 (`t=7`) through frame 60 (`t=59`), `100%`
            finite outputs, and `t=0` permanently pinned.
  - Test 4: Exact Analytical vs Live Byte Audit + Real `128M` (`D=1024`) & `400M` (`D=2048`)
            `O(1)` State Footprint Table (verified against `meta` `build_slimb_ic2_128m`).
  - Test 5: End-to-End `T=16` Rollout, Multi-Object Reset Isolation (`0.0` cross-object leak),
            real `eval_vos_streaming.infer_video()` smoke on `StatefulStreamingAdapter` +
            `ALFSlotCarrySlidingWindowAdapter` (100% 1-pass carry!), and zero-leak eval firewall check.
"""

from __future__ import annotations

import os

# Hard-enforce CPU-only execution before importing PyTorch!
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "b300_400m_scratch" / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from gb300_speedup_lab.alf_128m.alf_module import (
    ALFConfig,
    AttentionLatentFeedback,
    build_slimb_ic2_128m,
    patch_corrgdn2_with_alf,
)
from gb300_speedup_lab.walnut_h4k4_lab.stateful_streaming_128m import (
    ALFSlotCarrySlidingWindowAdapter,
    SlidingWindowReferenceRunner,
    StatefulStreamConfig,
    StatefulStreamingAdapter,
    StatefulVOSStreamer,
    _FA3DBlockState,
    _GDN2BlockState,
    _HyenaBlockState,
    _MidTrunkState,
    _DecoderState,
    _commit_fa3d_slot,
    _decoder_step,
    _fa3d_step,
    _gdn2_step,
    _hyena_step,
    _import_eval_vos_streaming,
    _mid_trunk_step,
    compute_theoretical_state_footprint,
    verify_walnut_eval_firewall,
)
from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2
from second_opt.vos.hyena_nd import HyenaND3D
from second_opt.vos.models import (
    CorrHyena4DV3,
    MidTrunkDualCorrBlockV3,
    VOSModelConfig,
)


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _make_prompt_mask(B: int, H: int, W: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    pm = torch.zeros((B, 1, H, W), dtype=torch.float32)
    for b in range(B):
        y0 = int(torch.randint(H // 6, H // 3, (1,), generator=g).item())
        y1 = min(H - 1, y0 + max(H // 3, 8))
        x0 = int(torch.randint(W // 6, W // 3, (1,), generator=g).item())
        x1 = min(W - 1, x0 + max(W // 3, 8))
        pm[b, 0, y0:y1, x0:x1] = 1.0
    return pm


def _build_mini_corrgdn2(
    *,
    img_size: int = 64,
    patch_size: int = 16,
    d_model: int = 64,
    d_ff: int = 128,
    head_dim: int = 16,
    kernel_groups: int = 8,
    t_len: int = 8,
    use_mf_bank: bool = True,
    use_iter_corr_2pass: bool = True,
    use_s8_anchor_corr: bool = False,
    asym_kv_min_hw: int = 24,
    num_registers: int = 0,
    delta_num_anchors: int = 0,
    alf_cfg: ALFConfig | None = None,
    seed: int = 42,
) -> CorrHyena4DV3:
    torch.manual_seed(seed)
    model = build_slimb_ic2_128m(
        d_model=d_model,
        d_ff=d_ff,
        kernel_groups=kernel_groups,
        img_size=img_size,
        t_len=t_len,
        causal_temporal=True,
        alf_cfg=alf_cfg,
        device="cpu",
        extra_model_kwargs={
            "patch_size": patch_size,
            "head_dim": head_dim,
            "hyena_backend": "pytorch",
            "use_gluon_gdn2": False,
            "use_fp8_sdpa": False,
            "asym_kv_min_hw": asym_kv_min_hw,
            "corr_feat_dim": 32,
            "corr_out_dim": 32,
            "corr_mid_dim": 32,
            "corr_mid_out_dim": 32,
            "mf_bank_dim": 24,
            "use_mf_bank": use_mf_bank,
            "dec_dim": 32,
            "stem_c2": 16,
            "stem_c4": 32,
            "fast_2tap_d2": 16,
            "use_iter_corr_2pass": use_iter_corr_2pass,
            "iter_corr_dim": 16,
            "use_s8_anchor_corr": use_s8_anchor_corr,
            "num_registers": num_registers,
            "delta_num_anchors": delta_num_anchors,
        },
    )
    assert isinstance(model, CorrHyena4DV3)
    model.eval()
    return model


def _activate_zero_init_weights(
    model: CorrHyena4DV3,
    *,
    activate_mf_occ: bool = True,
    activate_ic2: bool = True,
    seed: int = 123,
) -> None:
    """Perturb zero-init residual gates & heads so EVERY submodule path contributes non-trivially."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.gamma_in.fill_(0.35)
        nn.init.normal_(model.corr_to_trunk.weight, mean=0.0, std=0.08, generator=g)
        if model.mid_corr_block is not None:
            model.mid_corr_block.gamma_mid.fill_(0.35)
            nn.init.normal_(model.mid_corr_block.mid_proj_back.weight, mean=0.0, std=0.08, generator=g)
            if model.mid_corr_block.mf_bank is not None and activate_mf_occ:
                nn.init.normal_(model.mid_corr_block.mf_bank.mid_occ_head.weight, mean=0.0, std=0.15, generator=g)
                model.mid_corr_block.mf_bank.mid_occ_head.bias.fill_(0.5)
        for blk in model.blocks:
            if hasattr(blk, "v_resid_logit") and isinstance(blk.v_resid_logit, nn.Parameter):
                blk.v_resid_logit.fill_(0.4)
        dec = model.decoder
        if dec.s4_prompt_skip is not None:
            nn.init.normal_(dec.s4_prompt_skip.aff_fuse[1].weight, mean=0.0, std=0.08, generator=g)
        if dec.iter_corr is not None and activate_ic2:
            nn.init.normal_(dec.iter_corr.iter_fb_s4[2].weight, mean=0.0, std=0.08, generator=g)
            p1_m = dec.iter_corr.pass1_mask_head[-1] if isinstance(dec.iter_corr.pass1_mask_head, nn.Sequential) else dec.iter_corr.pass1_mask_head
            nn.init.normal_(p1_m.weight, mean=0.0, std=0.1, generator=g)
        alf = getattr(model, "alf", None)
        if alf is not None and alf.active:
            if alf.frontier_proj_up is not None:
                nn.init.normal_(alf.frontier_proj_up, mean=0.0, std=0.05, generator=g)
            if alf.embed_inject_proj is not None:
                nn.init.normal_(alf.embed_inject_proj, mean=0.0, std=0.05, generator=g)
            if alf.frontier_query is not None:
                nn.init.normal_(alf.frontier_query, mean=0.0, std=0.25, generator=g)
            if alf.frontier_logit is not None:
                alf.frontier_logit.fill_(math.log(0.25 / 0.75))  # rho = 0.25!
            if alf.sink_logit is not None:
                alf.sink_logit.fill_(-0.2)


# =============================================================================
# TEST 1A: Isolated Per-Submodule Exact Parity (`< 1e-5` FP32)
# =============================================================================


@torch.inference_mode()
def test_1a_submodule_parity() -> dict[str, float]:
    print("\n=== TEST 1A: Isolated Per-Submodule Parity ===")
    errors: dict[str, float] = {}
    torch.manual_seed(7)

    # 1. HyenaND3D (`2d_plus_1d_causal` + `separable`)
    B, T, H, W, C = 2, 8, 6, 8, 32
    x = torch.randn(B, T, H, W, C)
    hyena_sep = HyenaND3D(
        d_model=C,
        kernel_groups=8,
        causal_temporal=True,
        spatial_temporal_mode="2d_plus_1d_causal",
        short_conv_mode="separable",
        film_mode="none",
        backend="pytorch",
    ).eval()
    y_full = hyena_sep(x)
    st = _HyenaBlockState()
    y_step = torch.cat(
        [_hyena_step(hyena_sep, x[:, t : t + 1], st, step_idx=t, max_hist=T) for t in range(T)], dim=1
    )
    err_hyena_sep = _max_abs_diff(y_full, y_step)
    errors["hyena_2d1d_causal_sep"] = err_hyena_sep
    print(f"  [HyenaND3D 2d+1d causal separable] max_abs_diff = {err_hyena_sep:.3e}")
    assert err_hyena_sep < 1e-5, f"Hyena separable parity failed: {err_hyena_sep}"

    # 1b. HyenaND3D (`3d` causal + `3d` short conv)
    hyena_3d = HyenaND3D(
        d_model=C,
        kernel_groups=8,
        causal_temporal=True,
        spatial_temporal_mode="3d",
        short_conv_mode="3d",
        film_mode="none",
        backend="pytorch",
    ).eval()
    x6 = x[:, :6]
    y_full_3d = hyena_3d(x6)
    st3d = _HyenaBlockState()
    y_step_3d = torch.cat(
        [_hyena_step(hyena_3d, x6[:, t : t + 1], st3d, step_idx=t, max_hist=6) for t in range(6)], dim=1
    )
    err_hyena_3d = _max_abs_diff(y_full_3d, y_step_3d)
    errors["hyena_3d_causal"] = err_hyena_3d
    print(f"  [HyenaND3D 3d causal]              max_abs_diff = {err_hyena_3d:.3e}")
    assert err_hyena_3d < 1e-5, f"Hyena 3D parity failed: {err_hyena_3d}"

    # 2a. GDN2 (`bidirectional=False`, `use_m3=False`, `pin_t0_vis=True`, `use_2d_rope=True`)
    gdn = FrameChunkGatedDeltaNet2(
        d_model=C,
        head_dim=16,
        bidirectional=False,
        use_2d_rope=True,
        use_m3=False,
        use_occ_freeze=False,
        pin_t0_vis=True,
        backend="pytorch",
        use_gluon_gdn2=False,
    ).eval()
    yg_full = gdn(x)
    gs = _GDN2BlockState()
    yg_step = torch.cat([_gdn2_step(gdn, x[:, t : t + 1], gs, step_idx=t) for t in range(T)], dim=1)
    err_gdn = _max_abs_diff(yg_full, yg_step)
    errors["gdn2_causal"] = err_gdn
    print(f"  [GDN2 causal (SlimB+IC2)]          max_abs_diff = {err_gdn:.3e}")
    assert err_gdn < 1e-5, f"GDN2 parity failed: {err_gdn}"

    # 2b. GDN2 (`use_m3=True, m3_mimo_rank=2, use_occ_freeze=True`)
    gdn_m3 = FrameChunkGatedDeltaNet2(
        d_model=C,
        head_dim=16,
        bidirectional=False,
        use_2d_rope=True,
        use_m3=True,
        m3_mimo_rank=2,
        use_occ_freeze=True,
        pin_t0_vis=True,
        backend="pytorch",
        use_gluon_gdn2=False,
    ).eval()
    occ_l = torch.randn(B, T)
    yg_m3_full = gdn_m3(x, occ_logit=occ_l)
    gs_m3 = _GDN2BlockState()
    yg_m3_step = torch.cat(
        [_gdn2_step(gdn_m3, x[:, t : t + 1], gs_m3, step_idx=t, occ_logit=occ_l[:, t : t + 1]) for t in range(T)],
        dim=1,
    )
    err_gdn_m3 = _max_abs_diff(yg_m3_full, yg_m3_step)
    errors["gdn2_m3_occ_freeze"] = err_gdn_m3
    print(f"  [GDN2 causal M3+MIMO2+occ_freeze]  max_abs_diff = {err_gdn_m3:.3e}")
    assert err_gdn_m3 < 1e-5, f"GDN2 M3 parity failed: {err_gdn_m3}"

    # 3a. FlashAttention3D full-res causal + `v0_resid` + `2d_spatial` RoPE
    HW = H * W
    fa0 = FlashAttention3D(
        d_model=C, head_dim=16, rope_mode="2d_spatial", temporal_rope=False, asym_kv_pool=True, asym_kv_min_hw=24
    ).eval()
    fa1 = FlashAttention3D(
        d_model=C, head_dim=16, rope_mode="2d_spatial", temporal_rope=False, asym_kv_pool=True, asym_kv_min_hw=24
    ).eval()
    t_idx = torch.arange(T).repeat_interleave(HW)
    c_mask = (t_idx[:, None] >= t_idx[None, :]).view(1, 1, T * HW, T * HW)
    v_lam = torch.tensor(0.35)
    y0_full, (_, v0_full) = fa0(x, attn_mask=c_mask, return_kv=True)
    y1_full = fa1(x, attn_mask=c_mask, v0_resid=v0_full, v_resid_lambda=v_lam)

    fa0_st, fa1_st = _FA3DBlockState(), _FA3DBlockState()
    y0_steps, y1_steps = [], []
    for t in range(T):
        y0_t, v0_t = _fa3d_step(
            fa0, x[:, t : t + 1], fa0_st, step_idx=t, asym_kv_mode="match_causal_full", return_v_t=True
        )
        y1_t, _ = _fa3d_step(
            fa1,
            x[:, t : t + 1],
            fa1_st,
            step_idx=t,
            asym_kv_mode="match_causal_full",
            v0_resid_t=v0_t,
            v_resid_lambda=v_lam,
        )
        _commit_fa3d_slot(
            fa0_st, frame_idx=t, fed_pos=t, q_score=1.0, k_mem=T, eviction_policy="fifo", mem_recent=2, mem_min_gap=4
        )
        _commit_fa3d_slot(
            fa1_st, frame_idx=t, fed_pos=t, q_score=1.0, k_mem=T, eviction_policy="fifo", mem_recent=2, mem_min_gap=4
        )
        y0_steps.append(y0_t)
        y1_steps.append(y1_t)
    err_fa_0 = _max_abs_diff(y0_full, torch.cat(y0_steps, dim=1))
    err_fa_v0 = _max_abs_diff(y1_full, torch.cat(y1_steps, dim=1))
    errors["fa3d_causal_full"] = err_fa_0
    errors["fa3d_causal_v0_resid"] = err_fa_v0
    print(f"  [FA3D causal full-res]             max_abs_diff = {err_fa_0:.3e}")
    print(f"  [FA3D causal + v0_resid]           max_abs_diff = {err_fa_v0:.3e}")
    assert err_fa_0 < 1e-5 and err_fa_v0 < 1e-5

    # 3b. FlashAttention3D `3d` temporal RoPE (`temporal_rope=True`)
    fa_3d = FlashAttention3D(d_model=C, head_dim=16, rope_mode="3d", temporal_rope=True, asym_kv_pool=False).eval()
    c_mask6 = (torch.arange(6).repeat_interleave(HW)[:, None] >= torch.arange(6).repeat_interleave(HW)[None, :]).view(
        1, 1, 6 * HW, 6 * HW
    )
    y_fa3d_full = fa_3d(x6, attn_mask=c_mask6)
    st_3d = _FA3DBlockState()
    y_fa3d_s = []
    for t in range(6):
        yt, _ = _fa3d_step(fa_3d, x6[:, t : t + 1], st_3d, step_idx=t, asym_kv_mode="match_causal_full")
        _commit_fa3d_slot(
            st_3d, frame_idx=t, fed_pos=t, q_score=1.0, k_mem=6, eviction_policy="fifo", mem_recent=2, mem_min_gap=4
        )
        y_fa3d_s.append(yt)
    err_fa_3d = _max_abs_diff(y_fa3d_full, torch.cat(y_fa3d_s, dim=1))
    errors["fa3d_3d_temporal_rope"] = err_fa_3d
    print(f"  [FA3D causal 3D temporal RoPE]     max_abs_diff = {err_fa_3d:.3e}")
    assert err_fa_3d < 1e-5

    # 3c. FlashAttention3D TRUE `AsymKV` 2x2 pooling (`pool_t_gt_0`) + `v0_resid` at `Hp=Wp=24`!
    T_a, H_a, W_a = 4, 24, 24
    HW_a = H_a * W_a
    H_k, W_k = H_a // 2, W_a // 2
    L_k = H_k * W_k
    x_asym = torch.randn(1, T_a, H_a, W_a, C)
    fa_a0 = FlashAttention3D(
        d_model=C, head_dim=16, rope_mode="2d_spatial", temporal_rope=False, asym_kv_pool=True, asym_kv_stride=2, asym_kv_min_hw=24
    ).eval()
    fa_a1 = FlashAttention3D(
        d_model=C, head_dim=16, rope_mode="2d_spatial", temporal_rope=False, asym_kv_pool=True, asym_kv_stride=2, asym_kv_min_hw=24
    ).eval()
    q_t = torch.arange(T_a).repeat_interleave(HW_a)
    k_t_idx = torch.cat([torch.zeros(HW_a, dtype=torch.long), torch.arange(1, T_a).repeat_interleave(L_k)])
    asym_mask = (q_t[:, None] >= k_t_idx[None, :]).view(1, 1, T_a * HW_a, HW_a + (T_a - 1) * L_k)
    ya0_full, (_, va0_full) = fa_a0(x_asym, attn_mask=asym_mask, return_kv=True)
    ya1_full = fa_a1(x_asym, attn_mask=asym_mask, v0_resid=va0_full, v_resid_lambda=v_lam)

    sa0, sa1 = _FA3DBlockState(), _FA3DBlockState()
    ya0_s, ya1_s = [], []
    for t in range(T_a):
        y0_t, v0_t = _fa3d_step(
            fa_a0, x_asym[:, t : t + 1], sa0, step_idx=t, asym_kv_mode="pool_t_gt_0", return_v_t=True
        )
        y1_t, _ = _fa3d_step(
            fa_a1,
            x_asym[:, t : t + 1],
            sa1,
            step_idx=t,
            asym_kv_mode="pool_t_gt_0",
            v0_resid_t=v0_t,
            v_resid_lambda=v_lam,
        )
        _commit_fa3d_slot(
            sa0, frame_idx=t, fed_pos=t, q_score=1.0, k_mem=T_a, eviction_policy="fifo", mem_recent=2, mem_min_gap=4
        )
        _commit_fa3d_slot(
            sa1, frame_idx=t, fed_pos=t, q_score=1.0, k_mem=T_a, eviction_policy="fifo", mem_recent=2, mem_min_gap=4
        )
        ya0_s.append(y0_t)
        ya1_s.append(y1_t)
    err_asym_0 = _max_abs_diff(ya0_full, torch.cat(ya0_s, dim=1))
    err_asym_v0 = _max_abs_diff(ya1_full, torch.cat(ya1_s, dim=1))
    errors["fa3d_asym_kv_2x2"] = err_asym_0
    errors["fa3d_asym_kv_2x2_v0_resid"] = err_asym_v0
    print(f"  [FA3D causal AsymKV 2x2 pool]      max_abs_diff = {err_asym_0:.3e}")
    print(f"  [FA3D causal AsymKV 2x2 + v0]      max_abs_diff = {err_asym_v0:.3e}")
    assert err_asym_0 < 1e-5 and err_asym_v0 < 1e-5

    # 4. MidTrunkDualCorrBlockV3 (`AnchorCV2 + AdjCorr + SAMURAIMotionGate + MFBank`)
    for adaptive_mg in (False, True):
        mid = MidTrunkDualCorrBlockV3(
            d_in=C,
            c_mid=24,
            out_dim=C,
            use_adj=True,
            bidir_adj=False,
            use_mf_bank=True,
            c_mf=16,
            use_motion_gate=True,
            use_adaptive_motion_gate=adaptive_mg,
        ).eval()
        with torch.no_grad():
            mid.gamma_mid.fill_(0.4)
            nn.init.normal_(mid.mid_proj_back.weight, 0.0, 0.08)
            assert mid.mf_bank is not None
            nn.init.normal_(mid.mf_bank.mid_occ_head.weight, 0.0, 0.2)
            mid.mf_bank.mid_occ_head.bias.fill_(1.0)
        pm = _make_prompt_mask(B, H * 16, W * 16, seed=9)
        occ_in = torch.randn(B, T, 8)

        # Causal prefix ground truth: `[mid(x[:, :t+1])[:, -1] for t in range(T)]`
        pref_dx = [mid(x[:, : t + 1], pm, occ_stats_in=occ_in[:, : t + 1])["delta_x"][:, -1:] for t in range(T)]
        pref_dx_cat = torch.cat(pref_dx, dim=1)

        mst = _MidTrunkState()
        step_dx = [
            _mid_trunk_step(
                mid,
                x[:, t : t + 1],
                (pm if t == 0 else None),
                occ_in[:, t : t + 1],
                mst,
                step_idx=t,
                mf_recent_cap=T,
            )["delta_x"]
            for t in range(T)
        ]
        step_dx_cat = torch.cat(step_dx, dim=1)
        err_mid = _max_abs_diff(pref_dx_cat, step_dx_cat)
        key = f"mid_trunk_mg_adapt_{int(adaptive_mg)}"
        errors[key] = err_mid
        print(f"  [MidTrunk causal (adapt={str(adaptive_mg):5s})]    max_abs_diff = {err_mid:.3e}")
        assert err_mid < 1e-5, f"MidTrunk parity failed: {err_mid}"

        if not adaptive_mg:
            # Also quantify upstream non-causal MFBank t_best seam in full-clip `mid(x, pm)`
            full_mid_dx = mid(x, pm, occ_stats_in=occ_in)["delta_x"]
            err_last = _max_abs_diff(full_mid_dx[:, -1:], step_dx_cat[:, -1:])
            seam_early = _max_abs_diff(full_mid_dx[:, :-1], step_dx_cat[:, :-1])
            print(f"    -> vs full-clip MidTrunk: t=T-1 diff = {err_last:.3e} | upstream MFBank t_best seam on t<T-1 = {seam_early:.3e}")
            assert err_last < 1e-5

    # 5. SimpleFPNSkipDecoderV2 (`Fast2Tap-v2 + DualPathS4 + FastIC2 + SobelConvexUp2x`)
    mini = _build_mini_corrgdn2(img_size=64, patch_size=16, d_model=64, d_ff=128, head_dim=16, kernel_groups=8, seed=11)
    _activate_zero_init_weights(mini, activate_mf_occ=True, activate_ic2=True, seed=11)
    dec = mini.decoder
    frames_d = torch.rand(B, T, 3, 64, 64)
    pm_d = _make_prompt_mask(B, 64, 64, seed=12)
    f_s2_all = torch.randn(B * T, 16, 32, 32)
    f_s4_all = torch.randn(B * T, 32, 16, 16)
    taps_all = [torch.randn(B, T, 4, 4, 64), torch.randn(B, T, 4, 4, 64)]
    u_flow_all = torch.randn(B, T, 4, 4, 2)
    occ_st_all = torch.randn(B, T, dec.occ_stats_dim)

    # Causal prefix ground truth
    dec_pref_ml, dec_pref_ol = [], []
    for t in range(T):
        k = t + 1
        out_p = dec(
            [tp[:, :k] for tp in taps_all],
            f_s2_all.view(B, T, 16, 32, 32)[:, :k].reshape(B * k, 16, 32, 32),
            f_s4_all.view(B, T, 32, 16, 16)[:, :k].reshape(B * k, 32, 16, 16),
            (64, 64),
            prompt_mask=pm_d,
            frames_rgb=frames_d[:, :k],
            u_flow_s16=u_flow_all[:, :k],
            occ_stats=occ_st_all[:, :k],
        )
        dec_pref_ml.append(out_p["mask_logits"][:, -1:])
        dec_pref_ol.append(out_p["occ_logits"][:, -1:])

    dst = _DecoderState()
    dec_step_ml, dec_step_ol = [], []
    for t in range(T):
        out_s = _decoder_step(
            dec,
            [tp[:, t : t + 1] for tp in taps_all],
            f_s2_all.view(B, T, 16, 32, 32)[:, t],
            f_s4_all.view(B, T, 32, 16, 16)[:, t],
            (64, 64),
            prompt_mask=(pm_d if t == 0 else None),
            frame_rgb_t=frames_d[:, t : t + 1],
            u_flow_s16_t=u_flow_all[:, t : t + 1],
            occ_stats_t=occ_st_all[:, t : t + 1],
            mid_dist_margin_t=None,
            dec_state=dst,
            step_idx=t,
            ic2_dyn_decay=1.0,
        )
        dec_step_ml.append(out_s["mask_logits"])
        dec_step_ol.append(out_s["occ_logits"])

    err_dec_ml = _max_abs_diff(torch.cat(dec_pref_ml, dim=1), torch.cat(dec_step_ml, dim=1))
    err_dec_ol = _max_abs_diff(torch.cat(dec_pref_ol, dim=1), torch.cat(dec_step_ol, dim=1))
    errors["decoder_fast2tap_ic2_causal"] = err_dec_ml
    print(f"  [Decoder Fast2Tap+DualS4+FastIC2]  max_abs_diff = {err_dec_ml:.3e} (occ={err_dec_ol:.3e})")
    assert err_dec_ml < 1e-5 and err_dec_ol < 1e-5

    # Also verify exact match at t = T-1 against full-clip `dec(...)` + print upstream FastIC2 seam
    out_dec_full = dec(
        taps_all, f_s2_all, f_s4_all, (64, 64), prompt_mask=pm_d, frames_rgb=frames_d, u_flow_s16=u_flow_all, occ_stats=occ_st_all
    )
    err_dec_last = _max_abs_diff(out_dec_full["mask_logits"][:, -1:], dec_step_ml[-1])
    seam_ic2 = _max_abs_diff(out_dec_full["mask_logits"][:, :-1], torch.cat(dec_step_ml[:-1], dim=1))
    print(f"    -> vs full-clip Decoder:  t=T-1 diff = {err_dec_last:.3e} | upstream FastIC2 e_fg_dyn seam on t<T-1 = {seam_ic2:.3e}")
    assert err_dec_last < 1e-5

    # 6. ALF isolated parity (`alf_win4` & `alf_full`, with & without CMM sink)
    for mode_name, use_sink in (("alf_win4", False), ("alf_win4", True), ("alf_full", False), ("alf_full", True)):
        alf = AttentionLatentFeedback(
            d_model=64,
            n_layers=8,
            cfg=ALFConfig(mode=mode_name, use_cmm_sink=use_sink, init_share=0.25, use_triton=False),
        ).eval()
        with torch.no_grad():
            if alf.frontier_proj_up is not None:
                nn.init.normal_(alf.frontier_proj_up, 0.0, 0.05)
            if alf.embed_inject_proj is not None:
                nn.init.normal_(alf.embed_inject_proj, 0.0, 0.05)
            if alf.frontier_query is not None:
                nn.init.normal_(alf.frontier_query, 0.0, 0.25)
        slots_clip = [torch.randn(B, T, 16, 64) for _ in range(16)]
        z_clip = torch.randn(B, T, 16, 64)
        x_clip = torch.randn(B, T, 16, 64)
        nw = torch.ones(64)
        pv_clip, ps_clip, dx_clip = alf.prepare_feedback_inputs(slots_clip, z_clip)
        h_clip = alf.mix_sublayer(5, x_clip, pv_clip, ps_clip, norm_weight=nw)
        step_hs = [x_clip[:, :1]]
        dx_steps = []
        for t in range(1, T):
            pv_t, ps_t, dx_t = alf.prepare_single_frame_state([s[:, t - 1 : t] for s in slots_clip], z_clip[:, t - 1 : t])
            dx_steps.append(dx_t)
            step_hs.append(alf.mix_single_frame_sublayer(5, x_clip[:, t : t + 1], pv_t, ps_t, norm_weight=nw))
        err_alf_h = _max_abs_diff(h_clip[:, 1:], torch.cat(step_hs[1:], dim=1))
        err_alf_dx = _max_abs_diff(dx_clip, torch.cat(dx_steps, dim=1))
        k_alf = f"{mode_name}_sink{int(use_sink)}"
        errors[k_alf] = max(err_alf_h, err_alf_dx)
        print(f"  [ALF {k_alf:15s}]              max_abs_diff = {errors[k_alf]:.3e}")
        assert errors[k_alf] < 1e-5

    return errors


# =============================================================================
# TEST 1B: End-to-End Mini `CorrHyena4DV3` Parity (`T <= K_mem`)
# =============================================================================


def _patch_causal_mfbank_and_ic2_for_ref(model: CorrHyena4DV3) -> None:
    """Test-only helper: patch `MFBank` & `FastIC2` on a reference model to be strictly causal
    (fixing the 2 upstream non-causal seams in `b300_400m_scratch/src/second_opt/vos/models.py`:
     1) `models.py:19505` `MFBank` `eye_mask` -> strict lower-triangular `s < t` with `t_best[0]=0`,
     2) `models.py:11118` `FastIC2` `e_fg_dyn` -> causal cumsum over `1..t`)
    so we can verify `< 1e-4` end-to-end parity WITH `MFBank` + `FastIC2` + `ALF-Win4` ALL ACTIVE!
    """
    import types
    from gb300_speedup_lab.walnut_h4k4_lab.stateful_streaming_128m import (
        _MFBankState,
        _mf_bank_step,
        _iter_corr_2pass_step,
    )

    if model.mid_corr_block is not None and model.mid_corr_block.mf_bank is not None:
        mf_mod = model.mid_corr_block.mf_bank

        def _causal_mf_fwd(self_mf, x_mid, phi_mid_n, prompt_mask, occ_stats_in=None, valid_objects=None, id_emb_mid=None):
            T_loc = int(x_mid.shape[1])
            st = None
            outs = []
            for t in range(T_loc):
                ot, st = _mf_bank_step(
                    self_mf,
                    x_mid[:, t : t + 1],
                    phi_mid_n[:, t : t + 1],
                    (prompt_mask if t == 0 else None),
                    (occ_stats_in[:, t : t + 1] if occ_stats_in is not None else None),
                    st,
                    step_idx=t,
                    recent_cap=T_loc,
                )
                outs.append(ot)
            return {
                "dense": torch.cat([o["dense"] for o in outs], dim=1),
                "mid_mask_logits": torch.cat([o["mid_mask_logits"] for o in outs], dim=1),
                "p_mid": torch.cat([o["p_mid"] for o in outs], dim=1),
                "conf": torch.cat([o["conf"] for o in outs], dim=1),
                "conf_logits": torch.cat([o["conf_logits"] for o in outs], dim=1),
                "fg_bg_margin": torch.cat([o["fg_bg_margin"] for o in outs], dim=1),
            }

        mf_mod.forward = types.MethodType(_causal_mf_fwd, mf_mod)

    if model.decoder.iter_corr is not None:
        ic_mod = model.decoder.iter_corr

        def _causal_ic2_fwd(self_ic, f4_1, prompt_mask, occ_logits, B, T, *, ring_proto_fn=None):
            dst = _DecoderState()
            f4_bt = f4_1.view(B, T, *f4_1.shape[1:])
            f4s, p1s, uncs = [], [], []
            for t in range(T):
                f4_2, p1, unc = _iter_corr_2pass_step(
                    self_ic,
                    f4_bt[:, t],
                    (prompt_mask if t == 0 else None),
                    occ_logits[:, t : t + 1],
                    dst,
                    step_idx=t,
                    dyn_decay=1.0,
                    ring_proto_fn=ring_proto_fn,
                )
                f4s.append(f4_2)
                p1s.append(p1)
                uncs.append(unc)
            return (
                torch.stack(f4s, dim=1).reshape(B * T, *f4_1.shape[1:]),
                torch.cat(p1s, dim=1),
                torch.cat(uncs, dim=1),
            )

        ic_mod.forward = types.MethodType(_causal_ic2_fwd, ic_mod)


@torch.inference_mode()
def test_1b_end_to_end_parity() -> dict[str, float]:
    print("\n=== TEST 1B: End-to-End Mini CorrHyena4DV3 Parity (T=8, K_mem=8) ===")
    errors: dict[str, float] = {}
    B, T = 2, 8
    torch.manual_seed(101)
    frames = torch.rand(B, T, 3, 64, 64)
    pm = _make_prompt_mask(B, 64, 64, seed=102)

    # (0) Measure the 3 upstream non-causal seams in unpatched `models.py` for full transparency
    m_seam_reg = _build_mini_corrgdn2(img_size=64, t_len=T, use_mf_bank=False, num_registers=4, delta_num_anchors=4, seed=200)
    _activate_zero_init_weights(m_seam_reg, activate_mf_occ=False, activate_ic2=False, seed=200)
    seam_reg = _max_abs_diff(
        m_seam_reg(frames[:, :1], pm)["mask_logits"][:, 0],
        m_seam_reg(frames[:, :2], pm)["mask_logits"][:, 0],
    )
    m_seam_mf = _build_mini_corrgdn2(img_size=64, t_len=T, use_mf_bank=True, seed=201)
    _activate_zero_init_weights(m_seam_mf, activate_mf_occ=False, activate_ic2=False, seed=201)
    seam_mf = _max_abs_diff(
        m_seam_mf(frames[:, :1], pm)["mask_logits"][:, 0],
        m_seam_mf(frames[:, :2], pm)["mask_logits"][:, 0],
    )
    m_seam_ic2 = _build_mini_corrgdn2(img_size=64, t_len=T, use_mf_bank=False, seed=201)
    _activate_zero_init_weights(m_seam_ic2, activate_mf_occ=False, activate_ic2=True, seed=201)
    seam_ic2 = _max_abs_diff(
        m_seam_ic2(frames[:, :1], pm)["mask_logits"][:, 0],
        m_seam_ic2(frames[:, :2], pm)["mask_logits"][:, 0],
    )
    print(
        f"  [Upstream Non-Causal Seams Audit (T=1 vs T=2 @ t=0)]\n"
        f"    1. Shared regs (`models.py:9756`, R=8):       {seam_reg:.3e}\n"
        f"    2. MFBank `eye_mask` (`models.py:19505`):     {seam_mf:.3e}\n"
        f"    3. FastIC2 `e_fg_dyn` (`models.py:11118`):    {seam_ic2:.3e}"
    )

    # (i) Unpatched Plain CorrHyena4DV3 (`use_mf_bank=False`, no ALF) vs full-clip `model(frames, pm)`
    m_plain = _build_mini_corrgdn2(img_size=64, t_len=T, use_mf_bank=False, seed=201)
    _activate_zero_init_weights(m_plain, activate_mf_occ=False, activate_ic2=False, seed=201)
    out_full = m_plain(frames, pm, return_aux=False)
    streamer = StatefulVOSStreamer(m_plain, StatefulStreamConfig(k_mem=T, eviction_policy="fifo"))
    out_st = streamer.run_clip(frames, pm)
    err_plain_ml = _max_abs_diff(out_full["mask_logits"], out_st["mask_logits"])
    err_plain_ol = _max_abs_diff(out_full["occ_logits"], out_st["occ_logits"])
    errors["e2e_plain_vs_full_clip"] = max(err_plain_ml, err_plain_ol)
    print(f"  [E2E Plain vs full-clip model(T=8)]              mask={err_plain_ml:.3e}  occ={err_plain_ol:.3e}")
    assert errors["e2e_plain_vs_full_clip"] < 1e-4

    # (ii) FULL SlimB+IC2 (`use_mf_bank=True` + `FastIC2` + `ALF-Win4` ALL ACTIVE!) vs causal full-clip ref
    m_all = _build_mini_corrgdn2(
        img_size=64,
        t_len=T,
        use_mf_bank=True,
        use_iter_corr_2pass=True,
        alf_cfg=ALFConfig(mode="alf_win4", init_share=0.25, use_triton=False),
        seed=202,
    )
    _activate_zero_init_weights(m_all, activate_mf_occ=True, activate_ic2=True, seed=202)
    out_all_st = StatefulVOSStreamer(m_all, StatefulStreamConfig(k_mem=T)).run_clip(frames, pm)
    _patch_causal_mfbank_and_ic2_for_ref(m_all)
    out_all_ref = m_all(frames, pm, return_aux=False, eval_passes_override=T)
    err_all = max(
        _max_abs_diff(out_all_ref["mask_logits"], out_all_st["mask_logits"]),
        _max_abs_diff(out_all_ref["occ_logits"], out_all_st["occ_logits"]),
    )
    errors["e2e_full_slimb_ic2_mfbank_alf_win4"] = err_all
    print(f"  [E2E ALL-ACTIVE (MFBank+FastIC2+ALF-Win4, T=8)]  max ={err_all:.3e}")
    assert err_all < 1e-4

    # (iii) Unpatched `ALF-Win4` vs `K=T` Jacobi (`eval_passes_override=T`)!
    m_win4 = _build_mini_corrgdn2(
        img_size=64,
        t_len=T,
        use_mf_bank=False,
        alf_cfg=ALFConfig(mode="alf_win4", init_share=0.25, use_triton=False),
        seed=203,
    )
    _activate_zero_init_weights(m_win4, activate_mf_occ=False, activate_ic2=False, seed=203)
    out_jacobi_win4 = m_win4(frames, pm, return_aux=False, eval_passes_override=T)
    out_st_win4 = StatefulVOSStreamer(m_win4, StatefulStreamConfig(k_mem=T)).run_clip(frames, pm)
    err_win4_ml = _max_abs_diff(out_jacobi_win4["mask_logits"], out_st_win4["mask_logits"])
    err_win4_ol = _max_abs_diff(out_jacobi_win4["occ_logits"], out_st_win4["occ_logits"])
    errors["e2e_alf_win4_vs_jacobi_KT"] = max(err_win4_ml, err_win4_ol)
    print(f"  [E2E ALF-Win4 1-pass vs K=T Jacobi (T=8)]        mask={err_win4_ml:.3e}  occ={err_win4_ol:.3e}")
    assert errors["e2e_alf_win4_vs_jacobi_KT"] < 1e-4

    # Verify ALF actually changed outputs significantly relative to pass-1 plain backbone!
    out_p1_win4 = m_win4(frames, pm, return_aux=False, eval_passes_override=1)
    alf_effect = _max_abs_diff(out_p1_win4["mask_logits"][:, 1:], out_st_win4["mask_logits"][:, 1:])
    print(f"    -> ALF-Win4 signal magnitude vs 1-pass plain:  {alf_effect:.3e} (non-trivial!)")
    assert alf_effect > 1e-3, "ALF-Win4 had negligible effect — test is not exercising ALF!"

    # (iv) Unpatched `ALF-Full` vs `K=T` Jacobi (`eval_passes_override=T`)!
    m_full = _build_mini_corrgdn2(
        img_size=64,
        t_len=T,
        use_mf_bank=False,
        alf_cfg=ALFConfig(mode="alf_full", init_share=0.25, use_triton=False),
        seed=204,
    )
    _activate_zero_init_weights(m_full, activate_mf_occ=False, activate_ic2=False, seed=204)
    out_jacobi_full = m_full(frames, pm, return_aux=False, eval_passes_override=T)
    out_st_full = StatefulVOSStreamer(m_full, StatefulStreamConfig(k_mem=T)).run_clip(frames, pm)
    err_full_ml = _max_abs_diff(out_jacobi_full["mask_logits"], out_st_full["mask_logits"])
    err_full_ol = _max_abs_diff(out_jacobi_full["occ_logits"], out_st_full["occ_logits"])
    errors["e2e_alf_full_vs_jacobi_KT"] = max(err_full_ml, err_full_ol)
    print(f"  [E2E ALF-Full 1-pass vs K=T Jacobi (T=8)]        mask={err_full_ml:.3e}  occ={err_full_ol:.3e}")
    assert errors["e2e_alf_full_vs_jacobi_KT"] < 1e-4

    # (v) Unpatched `ALF-Win4` + `use_cmm_sink=True` vs `K=T` Jacobi!
    m_sink = _build_mini_corrgdn2(
        img_size=64,
        t_len=T,
        use_mf_bank=False,
        alf_cfg=ALFConfig(mode="alf_win4", use_cmm_sink=True, init_share=0.25, use_triton=False),
        seed=205,
    )
    _activate_zero_init_weights(m_sink, activate_mf_occ=False, activate_ic2=False, seed=205)
    out_jacobi_sink = m_sink(frames, pm, return_aux=False, eval_passes_override=T)
    out_st_sink = StatefulVOSStreamer(m_sink, StatefulStreamConfig(k_mem=T)).run_clip(frames, pm)
    err_sink = max(
        _max_abs_diff(out_jacobi_sink["mask_logits"], out_st_sink["mask_logits"]),
        _max_abs_diff(out_jacobi_sink["occ_logits"], out_st_sink["occ_logits"]),
    )
    errors["e2e_alf_win4_cmm_sink"] = err_sink
    print(f"  [E2E ALF-Win4 + CMM-Sink vs K=T Jacobi (T=8)]    max ={err_sink:.3e}")
    assert err_sink < 1e-4

    # (vi) Portrait/Landscape Non-Square Geometry (`H=64, W=96` & `H=96, W=64`, AGENTS.md Rule #1!)
    for (hh, ww), tag in (((64, 96), "landscape_64x96"), ((96, 64), "portrait_96x64")):
        f_ns = torch.rand(1, 5, 3, hh, ww)
        pm_ns = _make_prompt_mask(1, hh, ww, seed=300 + hh)
        out_ns_ref = m_win4(f_ns, pm_ns, return_aux=False, eval_passes_override=5)
        out_ns_st = StatefulVOSStreamer(m_win4, StatefulStreamConfig(k_mem=8)).run_clip(f_ns, pm_ns)
        err_ns = max(
            _max_abs_diff(out_ns_ref["mask_logits"], out_ns_st["mask_logits"]),
            _max_abs_diff(out_ns_ref["occ_logits"], out_ns_st["occ_logits"]),
        )
        errors[f"e2e_{tag}"] = err_ns
        print(f"  [E2E Non-Square {tag:16s} ALF-Win4]    max ={err_ns:.3e}")
        assert err_ns < 1e-4

    return errors


# =============================================================================
# TEST 2: Strict Causality (`0.0` Exact Change at `<= t` when Perturbing `t' > t`)
# =============================================================================


@torch.inference_mode()
def test_2_strict_causality() -> None:
    print("\n=== TEST 2: Strict Causality (Exact 0.0 Future-Frame Leakage) ===")
    torch.manual_seed(303)
    B, T = 2, 8
    frames_a = torch.rand(B, T, 3, 64, 64)
    frames_b = frames_a.clone()
    frames_b[:, 4:] = (frames_b[:, 4:] + 5.0 * torch.randn_like(frames_b[:, 4:])).clamp(0.0, 1.0)
    pm = _make_prompt_mask(B, 64, 64, seed=304)

    for label, alf_cfg in (
        ("Plain (all-active)", None),
        ("ALF-Win4 (all-active)", ALFConfig(mode="alf_win4", init_share=0.25, use_triton=False)),
        ("ALF-Full (all-active)", ALFConfig(mode="alf_full", init_share=0.25, use_triton=False)),
    ):
        model = _build_mini_corrgdn2(img_size=64, t_len=T, alf_cfg=alf_cfg, seed=305)
        _activate_zero_init_weights(model, activate_mf_occ=True, activate_ic2=True, seed=305)
        st = StatefulVOSStreamer(model, StatefulStreamConfig(k_mem=6, eviction_policy="quality"))
        out_a = st.run_clip(frames_a, pm)
        out_b = st.run_clip(frames_b, pm)
        diff_past = max(
            _max_abs_diff(out_a["mask_logits"][:, :4], out_b["mask_logits"][:, :4]),
            _max_abs_diff(out_a["occ_logits"][:, :4], out_b["occ_logits"][:, :4]),
        )
        diff_future = _max_abs_diff(out_a["mask_logits"][:, 4:], out_b["mask_logits"][:, 4:])
        print(f"  [{label:22s}] past(t<=3) diff = {diff_past:.1e} | future(t>=4) diff = {diff_future:.3e}")
        assert diff_past == 0.0, f"Causality violation on {label}: {diff_past}"
        assert diff_future > 1e-3, f"Future perturbation had no effect on {label}"

    # Also verify `ALFSlotCarrySlidingWindowAdapter` strict causality + 100% 1-pass carry!
    m_alf = _build_mini_corrgdn2(
        img_size=64, t_len=T, alf_cfg=ALFConfig(mode="alf_win4", init_share=0.25, use_triton=False), seed=306
    )
    _activate_zero_init_weights(m_alf, activate_mf_occ=True, activate_ic2=True, seed=306)
    frames_u8_a = (frames_a[0] * 255.0).round().to(torch.uint8)
    frames_u8_b = (frames_b[0] * 255.0).round().to(torch.uint8)
    pm0 = pm[0, 0]

    ad_a = ALFSlotCarrySlidingWindowAdapter(m_alf, window_size=6, dtype="float32", device="cpu")
    ad_b = ALFSlotCarrySlidingWindowAdapter(m_alf, window_size=6, dtype="float32", device="cpu")
    ad_a.reset(frames_u8_a[0], pm0, prompt_frame_idx=0)
    ad_b.reset(frames_u8_b[0], pm0, prompt_frame_idx=0)
    past_diffs, fut_diffs = [], []
    for t in range(1, T):
        mla, ola, info_a = ad_a.step_strict(frames_u8_a[t], frame_idx=t)
        mlb, olb, _ = ad_b.step_strict(frames_u8_b[t], frame_idx=t)
        assert info_a["alf_1pass_carry"] is True, f"Tick {t} missed 1-pass ALF carry!"
        d = max(_max_abs_diff(mla, mlb), abs(ola - olb))
        (past_diffs if t < 4 else fut_diffs).append(d)
    print(
        f"  [ALFSlotCarrySW (W=6)]   past(t<=3) diff = {max(past_diffs):.1e} | "
        f"future(t>=4) diff = {max(fut_diffs):.3e} | 1-pass ticks = {ad_a.single_pass_ticks}/{T - 1}"
    )
    assert max(past_diffs) == 0.0
    assert max(fut_diffs) > 1e-3
    assert ad_a.single_pass_ticks == T - 1 and ad_a.fallback_two_pass_ticks == 0


# =============================================================================
# TEST 3: Bounded `O(1)` Memory Across `T=60` Frames (`K_mem=8`)
# =============================================================================


@torch.inference_mode()
def test_3_bounded_memory_60_frames() -> None:
    print("\n=== TEST 3: Bounded O(1) Memory Across T=60 Frames (K_mem=8) ===")
    T_long = 60
    K_mem = 8
    torch.manual_seed(404)
    # Build mini model with `asym_kv_min_hw=4` so BOTH `match_causal_full` and `pool_t_gt_0` work at 64x64 (`Hp=Wp=4`)!
    model = _build_mini_corrgdn2(
        img_size=64,
        patch_size=16,
        d_model=64,
        d_ff=128,
        head_dim=16,
        kernel_groups=8,
        asym_kv_min_hw=4,
        alf_cfg=ALFConfig(mode="alf_win4", init_share=0.25, use_triton=False),
        seed=405,
    )
    _activate_zero_init_weights(model, activate_mf_occ=True, activate_ic2=True, seed=405)
    frames = torch.rand(1, T_long, 3, 64, 64)
    pm = _make_prompt_mask(1, 64, 64, seed=406)

    kv_bytes_by_mode: dict[str, int] = {}
    for policy, asym_mode in (
        ("fifo", "match_causal_full"),
        ("quality", "match_causal_full"),
        ("recent2", "match_causal_full"),
        ("quality", "pool_t_gt_0"),
    ):
        cfg = StatefulStreamConfig(k_mem=K_mem, eviction_policy=policy, asym_kv_mode=asym_mode)
        st = StatefulVOSStreamer(model, cfg)
        byte_trace: list[int] = []
        out0 = st.reset(frames[:, 0], pm, prompt_frame_idx=0)
        assert torch.isfinite(out0["mask_logits"]).all() and torch.isfinite(out0["occ_logits"]).all()
        byte_trace.append(st.state_bytes())

        for t in range(1, T_long):
            ot = st.step(frames[:, t], frame_idx=t)
            assert torch.isfinite(ot["mask_logits"]).all(), f"Non-finite mask at t={t}"
            assert torch.isfinite(ot["occ_logits"]).all(), f"Non-finite occ at t={t}"
            byte_trace.append(st.state_bytes())
            # Verify t=0 prompt slot is ALWAYS pinned at slot 0 of every FA3D block!
            assert st._state is not None
            for b_idx, a_st in st._state.fa3d_states.items():
                assert a_st.pinned_t0 is not None and a_st.pinned_t0.frame_idx == 0, f"Lost t=0 pin at block {b_idx}, t={t}"
                assert len(a_st.dyn_slots) <= K_mem - 2, f"KV bank overflow at block {b_idx}, t={t}"
                if t >= K_mem - 2:
                    assert len(a_st.dyn_slots) == K_mem - 2

        steady = byte_trace[K_mem - 1 :]  # Frame 8 (0-based t=7) through Frame 60 (t=59)!
        b_min, b_max = min(steady), max(steady)
        bd = st.state_breakdown()
        kv_bytes_by_mode[f"{policy}:{asym_mode}"] = bd["fa3d_kv"]
        print(
            f"  [policy={policy:7s} asym={asym_mode:17s}] "
            f"t=0: {byte_trace[0]:7d} B -> t=7..59: min={b_min:7d} B, max={b_max:7d} B "
            f"(drift={b_max - b_min} B) | fa3d_kv={bd['fa3d_kv']:6d} B"
        )
        assert b_min == b_max, f"State memory drifted across t=7..59: min={b_min}, max={b_max}, trace={steady[:10]}"

    assert kv_bytes_by_mode["quality:pool_t_gt_0"] < kv_bytes_by_mode["quality:match_causal_full"]
    ratio = kv_bytes_by_mode["quality:match_causal_full"] / float(kv_bytes_by_mode["quality:pool_t_gt_0"])
    print(f"  -> AsymKV 2x2 pool KV bank compression (K_mem={K_mem}): {ratio:.2f}x smaller than unpooled!")


# =============================================================================
# TEST 4: Exact Live-vs-Analytical Audit & `128M` / `400M` `O(1)` Footprint Table
# =============================================================================


@torch.inference_mode()
def test_4_state_footprint_audit() -> list[dict[str, Any]]:
    print("\n=== TEST 4: Real 128M / 400M O(1) State Footprint Audit ===")

    # 4A. Exact byte-for-byte cross-check between `compute_theoretical_state_footprint` and live `StatefulVOSStreamer`!
    for alf_m in ("none", "alf_win4", "alf_full"):
        for asym in (False, True):
            alf_cfg = None if alf_m == "none" else ALFConfig(mode=alf_m, init_share=0.25, use_triton=False)
            m = _build_mini_corrgdn2(
                img_size=64,
                patch_size=16,
                d_model=64,
                d_ff=128,
                head_dim=16,
                kernel_groups=8,
                asym_kv_min_hw=4,
                alf_cfg=alf_cfg,
                seed=501,
            )
            st = StatefulVOSStreamer(
                m,
                StatefulStreamConfig(
                    k_mem=8,
                    asym_kv_mode=("pool_t_gt_0" if asym else "match_causal_full"),
                ),
            )
            fr = torch.rand(1, 12, 3, 64, 64)
            pm = _make_prompt_mask(1, 64, 64, seed=502)
            st.run_clip(fr, pm)
            live = st.state_breakdown()
            theo = compute_theoretical_state_footprint(
                d_model=64,
                n_hyena=2,
                n_gdn2=2,
                n_fa3d=4,
                head_dim=16,
                img_size=64,
                patch_size=16,
                k_mem=8,
                asym_kv=asym,
                alf_mode=alf_m,  # type: ignore[arg-type]
                c_corr_in=32,
                c_corr_mid=32,
                c_mf=24,
                c_ic2=16,
                kernel_groups=8,
                batch_size=1,
                cache_dtype_bytes=4,  # FP32 on CPU
            )["bytes"]
            for k in ("pre_trunk", "hyena", "gdn2", "fa3d_kv", "mid_trunk", "alf", "decoder", "total_bytes"):
                assert live[k] == theo[k], (
                    f"Analytical vs Live mismatch for alf={alf_m}, asym={asym}, key={k}: live={live[k]} vs theo={theo[k]}"
                )
            print(f"  [Live vs Analytical EXACT MATCH] alf={alf_m:8s} asym={str(asym):5s} -> {live['total_bytes']:,} bytes (0 B diff!)")

    # 4B. Meta-device structural verification of real `SlimB+IC2-128M` (`0` RAM!)
    m_meta = build_slimb_ic2_128m(
        d_model=1024,
        d_ff=5120,
        kernel_groups=128,
        img_size=512,
        t_len=8,
        causal_temporal=True,
        alf_cfg=ALFConfig(mode="alf_win4", use_triton=False),
        device="meta",
    )
    kinds = [getattr(b, "kind", "?") for b in m_meta.blocks]
    n_h = sum(1 for k in kinds if k == "H")
    n_g = sum(1 for k in kinds if k == "G")
    n_a = sum(1 for k in kinds if k == "A")
    assert (n_h, n_g, n_a) == (2, 2, 4), f"Unexpected 128M block mix: {kinds}"
    n_params = sum(p.numel() for p in m_meta.parameters())
    print(f"  [Meta SlimB+IC2-128M+ALF-Win4] blocks={kinds} ({n_h}H:{n_g}G:{n_a}A), total_params={n_params / 1e6:.2f}M")

    # 4C. Print full 128M (`D=1024`) & 400M (`D=2048`) `O(1)` BF16 & FP32 footprint table at 512x512
    print("\n  --- Per-Clip O(1) Streaming State Footprint @ 512x512 (BF16 caches, FP32 GDN2 S_t) ---")
    print(
        f"  {'Model':6s} {'K_mem':5s} {'AsymKV':6s} {'ALF':8s} | "
        f"{'GDN2':7s} {'Hyena':7s} {'FA3D_KV':8s} {'ALF':7s} {'Mid+Pre+Dec':11s} | {'TOTAL (MiB)':11s}"
    )
    rows: list[dict[str, Any]] = []
    for label, d_m, c_in, c_mid, c_mf, c_ic2, kg in (
        ("128M", 1024, 192, 192, 128, 64, 128),
        ("400M", 2048, 192, 192, 128, 64, 128),
    ):
        for km in (8, 16):
            for asym in (False, True):
                for alf_m in ("none", "alf_win4", "alf_full"):
                    fp = compute_theoretical_state_footprint(
                        d_model=d_m,
                        n_hyena=2,
                        n_gdn2=2,
                        n_fa3d=4,
                        head_dim=128,
                        img_size=512,
                        patch_size=16,
                        k_mem=km,
                        asym_kv=asym,
                        alf_mode=alf_m,  # type: ignore[arg-type]
                        c_corr_in=c_in,
                        c_corr_mid=c_mid,
                        c_mf=c_mf,
                        c_ic2=c_ic2,
                        kernel_groups=kg,
                        batch_size=1,
                        cache_dtype_bytes=2,
                    )
                    mb = fp["mib"]
                    other = mb["pre_trunk"] + mb["mid_trunk"] + mb["decoder"]
                    print(
                        f"  {label:6s} {km:5d} {str(asym):6s} {alf_m:8s} | "
                        f"{mb['gdn2']:7.2f} {mb['hyena']:7.2f} {mb['fa3d_kv']:8.2f} {mb['alf']:7.2f} "
                        f"{other:11.2f} | {mb['total_mib']:11.2f}"
                    )
                    rows.append({"model": label, **fp})
    return rows


# =============================================================================
# TEST 5: T=16 Rollout, Multi-Object Reset Isolation, Adapter & Firewall Smoke
# =============================================================================


@torch.inference_mode()
def test_5_t16_reset_and_adapter_smoke() -> None:
    print("\n=== TEST 5: T=16 Rollout, Multi-Object Reset Isolation & Adapter Smoke ===")
    torch.manual_seed(601)
    model = _build_mini_corrgdn2(
        img_size=64,
        t_len=16,
        alf_cfg=ALFConfig(mode="alf_win4", init_share=0.25, use_triton=False),
        seed=602,
    )
    _activate_zero_init_weights(model, activate_mf_occ=True, activate_ic2=True, seed=602)

    # 5A. Multi-object reset isolation (`0.0` exact leakage!)
    obj_a_frames = torch.rand(1, 12, 3, 64, 64)
    obj_a_pm = _make_prompt_mask(1, 64, 64, seed=603)
    obj_b_frames = torch.rand(1, 8, 3, 64, 64)
    obj_b_pm = _make_prompt_mask(1, 64, 64, seed=604)

    st_shared = StatefulVOSStreamer(model, StatefulStreamConfig(k_mem=6, eviction_policy="quality"))
    _ = st_shared.run_clip(obj_a_frames, obj_a_pm)
    out_b_after_a = st_shared.run_clip(obj_b_frames, obj_b_pm)

    st_fresh = StatefulVOSStreamer(model, StatefulStreamConfig(k_mem=6, eviction_policy="quality"))
    out_b_fresh = st_fresh.run_clip(obj_b_frames, obj_b_pm)

    leak = max(
        _max_abs_diff(out_b_after_a["mask_logits"], out_b_fresh["mask_logits"]),
        _max_abs_diff(out_b_after_a["occ_logits"], out_b_fresh["occ_logits"]),
    )
    print(f"  [Multi-Object Reset Isolation]   leak diff = {leak:.1e}")
    assert leak == 0.0, f"Cross-object state leaked after reset(): {leak}"

    # 5B. End-to-end `T=16` rollout: `StatefulVOSStreamer(K_mem=8, 16)` vs `SlidingWindowReferenceRunner(W=8, 16)`
    frames_16 = torch.rand(2, 16, 3, 64, 64)
    pm_16 = _make_prompt_mask(2, 64, 64, seed=605)
    st_k8 = StatefulVOSStreamer(model, StatefulStreamConfig(k_mem=8, eviction_policy="quality")).run_clip(frames_16, pm_16)
    st_k16 = StatefulVOSStreamer(model, StatefulStreamConfig(k_mem=16, eviction_policy="quality")).run_clip(frames_16, pm_16)
    sw_w8 = SlidingWindowReferenceRunner(model, window_size=8, mem_policy="quality", dtype="float32").run_clip(
        frames_16, pm_16, strict_prefix=True
    )
    assert st_k8["mask_logits"].shape == (2, 16, 1, 64, 64)
    assert st_k16["mask_logits"].shape == (2, 16, 1, 64, 64)
    assert sw_w8["mask_logits"].shape == (2, 16, 1, 64, 64)
    assert torch.isfinite(st_k8["mask_logits"]).all() and torch.isfinite(st_k16["mask_logits"]).all()
    print(
        f"  [T=16 Rollout Smoke (B=2)]       K8/K16/W8 all finite, shape={tuple(st_k8['mask_logits'].shape)}, "
        f"mean|K8-K16|={(st_k8['mask_logits'] - st_k16['mask_logits']).abs().mean().item():.4f}"
    )

    # 5C. Real `eval_vos_streaming.infer_video()` + `score_video()` + `aggregate_streaming_metrics()` smoke!
    import tempfile
    import numpy as np
    from PIL import Image

    evs = _import_eval_vos_streaming()
    T_vid = 10
    rng = np.random.default_rng(606)
    frames_np = rng.integers(0, 256, size=(T_vid, 64, 64, 3), dtype=np.uint8)
    gt1 = np.zeros((T_vid, 64, 64), dtype=bool)
    gt1[:, 8:28, 8:28] = True
    gt1[4:6] = False  # disappearance + reappearance!
    gt2 = np.zeros((T_vid, 64, 64), dtype=bool)
    gt2[2:, 34:56, 32:54] = True

    tmp_home_root = REPO_ROOT / ".cache" / "walnut_stream_test_tmp"
    tmp_home_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="walnut_req4_", dir=tmp_home_root) as td:
        td_p = Path(td)
        fpaths = []
        for ti in range(T_vid):
            fp = td_p / f"{ti:05d}.png"
            Image.fromarray(frames_np[ti], mode="RGB").save(fp)
            fpaths.append(fp)

        class _PoisonGT(evs.VideoGTLoader):
            def __init__(self) -> None:
                super().__init__(dataset="davis2017", video_id="syn_walnut", orig_hw=(64, 64), palette_paths={})
                self.armed = True

            def load_frame_gt(self, frame_idx: int, object_id: int) -> np.ndarray:
                if self.armed:
                    raise AssertionError("Zero-GT firewall violated during infer_video!")
                self.read_count += 1
                return gt1[frame_idx] if object_id == 1 else gt2[frame_idx]

        vin = evs.VideoInferenceInput(
            dataset="davis2017",
            video_id="syn_walnut",
            recording_key="davis2017:syn_walnut",
            frame_paths=tuple(fpaths),
            frame_stems=tuple(f"{i:05d}" for i in range(T_vid)),
            orig_hw=(64, 64),
            eval_frame_indices=tuple(range(T_vid)),
            fps=6.0,
            objects=(
                evs.ObjectInferencePrompt(object_id=1, prompt_frame_idx=0, prompt_mask=gt1[0]),
                evs.ObjectInferencePrompt(object_id=2, prompt_frame_idx=2, prompt_mask=gt2[2]),
            ),
            allow_multi_object_merge=True,
        )
        for eng_name, factory in (
            (
                "StatefulStreamingAdapter(K_mem=6)",
                lambda: StatefulStreamingAdapter(
                    model, StatefulStreamConfig(k_mem=6, eviction_policy="quality", dtype="float32"), device="cpu"
                ),
            ),
            (
                "ALFSlotCarrySlidingWindowAdapter(W=6)",
                lambda: ALFSlotCarrySlidingWindowAdapter(model, window_size=6, dtype="float32", device="cpu"),
            ),
        ):
            pgt = _PoisonGT()
            vres = evs.infer_video(
                vin, factory, mode="strict", img_size=64, enable_hmm_v3b=True, max_batch_objs=1, io_workers=1
            )
            assert pgt.read_count == 0
            pgt.armed = False
            assert set(vres.indep_masks_packed.keys()) == {1, 2}
            assert vres.merged_masks_packed is not None and set(vres.merged_masks_packed.keys()) == {1, 2}
            assert vres.hmm_merged_masks_packed is not None
            obj_recs, rows = evs.score_video(vres, pgt, bound_th=0.008, score_device="cpu", max_workers=1)
            agg = evs.aggregate_streaming_metrics(obj_recs, config_meta={"engine": eng_name, "mode": "strict"})
            jf = agg["datasets"]["davis2017"]["merged"]["J_and_F"]
            assert math.isfinite(jf) and len(rows) > 0
            print(
                f"  [eval_vos_streaming.infer+score] {eng_name:38s} OK "
                f"(n_fwd={vres.n_forwards}, gt_reads_infer=0, rows={len(rows)}, J&F={jf:.3f})"
            )

    # 5D. Zero-leak eval firewall verification on CPU
    fw = verify_walnut_eval_firewall()
    print(
        f"  [Zero-Leak Eval Firewall]        OK! sha256={fw.val_manifest_sha256[:16]}... "
        f"counts={fw.dataset_video_counts} test_overlap=0"
    )


def test_6_bug_hunter_2017_regressions() -> None:
    """Verify all 3 @bug-hunter #2017 fixes (`[P0]` cache cloning/pruning + ckpt loader + `[P1]` B>1 isolation)."""
    print("\n=== Test 6: @bug-hunter #2017 Regression Suite (CPU) ===")
    import tempfile

    # 6A. [P0] #1: ALFSlotCarrySlidingWindowAdapter unshared cloned CPU storage + bounded cache + query_prev (spread)
    m_alf = _build_mini_corrgdn2(
        alf_cfg=ALFConfig(mode="alf_win4", use_cmm_sink=True, active=True, use_triton=False),
        seed=601,
    )
    _activate_zero_init_weights(m_alf, activate_mf_occ=True, activate_ic2=True, seed=601)
    T_long = 14
    frames_u8 = [(torch.rand(3, 64, 64) * 255).to(torch.uint8) for _ in range(T_long)]
    pm0 = _make_prompt_mask(1, 64, 64, seed=602)[0]
    ad_win = ALFSlotCarrySlidingWindowAdapter(
        m_alf, window_size=4, mem_policy="quality", max_cache_frames=6, dtype="float32", device="cpu"
    )
    ad_win.reset(frames_u8[0], pm0, prompt_frame_idx=0)
    for t in range(1, T_long):
        ml, ol, info = ad_win.step_strict(frames_u8[t], frame_idx=t)
        assert torch.isfinite(ml).all() and math.isfinite(ol)
        assert len(ad_win._slot_cache) <= ad_win.max_cache_frames, (
            f"Unbounded _slot_cache: {len(ad_win._slot_cache)} > {ad_win.max_cache_frames}"
        )
    # Confirm EVERY cached slot is an unshared CPU clone (storage size == exact 1-frame tensor size, NOT W frames!)
    for f_k, (s_list, z_1) in ad_win._slot_cache.items():
        assert z_1.device.type == "cpu" and z_1.untyped_storage().nbytes() == z_1.numel() * z_1.element_size(), (
            f"Storage view leak on z_top at frame {f_k}: storage={z_1.untyped_storage().nbytes()} vs {z_1.numel() * z_1.element_size()}"
        )
        for s_t in s_list:
            assert s_t.device.type == "cpu" and s_t.untyped_storage().nbytes() == s_t.numel() * s_t.element_size(), (
                f"Storage view leak on alf_slot at frame {f_k}"
            )
    # Confirm Walnut Gen-20A `spread` -> auto `query_prev` O(1) 1-frame carry works cleanly!
    ad_spread = ALFSlotCarrySlidingWindowAdapter(
        m_alf, window_size=4, mem_policy="spread", dtype="float32", device="cpu"
    )
    assert ad_spread.carry_mode == "query_prev"
    ad_spread.reset(frames_u8[0], pm0, prompt_frame_idx=0)
    for t in range(1, 8):
        ml, ol, info = ad_spread.step_strict(frames_u8[t], frame_idx=t)
        assert torch.isfinite(ml).all() and info["alf_1pass_carry"] is True
    assert len(ad_spread._slot_cache) == 0 and ad_spread._prev_query_pair is not None
    print(
        f"  [P0 #1 Cache Clone+Bound+Spread] OK! max_entries={len(ad_win._slot_cache)}<={ad_win.max_cache_frames}, "
        f"0 view leaks, spread query_prev 1-pass={ad_spread.single_pass_ticks}/7"
    )

    # 6B. [P0] #2: load_walnut_checkpoint (`which="raw"` + `ema_best` + `model_kwargs.causal_temporal`) & fail-fast non-causal guard
    from gb300_speedup_lab.alf_128m.alf_module import build_slimb_ic2_128m
    from gb300_speedup_lab.walnut_h4k4_lab.stateful_streaming_128m import load_walnut_checkpoint

    m_bidir = build_slimb_ic2_128m(
        d_model=64,
        d_ff=128,
        kernel_groups=8,
        img_size=64,
        t_len=4,
        causal_temporal=False,
        alf_cfg=None,
        device="cpu",
        extra_model_kwargs={"head_dim": 16, "num_registers": 0, "delta_num_anchors": 0},
    )
    try:
        StatefulVOSStreamer(m_bidir, StatefulStreamConfig(k_mem=6))
        raise AssertionError("StatefulVOSStreamer should have rejected causal_temporal=False!")
    except ValueError:
        pass
    tmp_root = REPO_ROOT / ".cache" / "walnut_stream_test_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        ck_path = Path(td) / "mock_train_alf_ckpt.pt"
        torch.save(
            {
                "model": m_bidir.state_dict(),
                "ema_best": m_bidir.state_dict(),
                "model_kwargs": {
                    "d_model": 64,
                    "d_ff": 128,
                    "head_dim": 16,
                    "kernel_groups": 8,
                    "img_size": 64,
                    "t_len": 4,
                    "causal_temporal": False,
                },
            },
            ck_path,
        )
        m_raw, meta_raw = load_walnut_checkpoint(ck_path, which="raw", device="cpu")
        assert meta_raw["causal_temporal"] is False and m_raw.config.causal_temporal is False
        m_ema, meta_ema = load_walnut_checkpoint(ck_path, which="ema", device="cpu")
        assert meta_ema["causal_temporal"] is False and m_ema.config.causal_temporal is False
        try:
            load_walnut_checkpoint(ck_path, which="ema", device="cpu", causal_temporal=True)
            raise AssertionError("Contradictory causal_temporal=True should have raised ValueError!")
        except ValueError:
            pass
    print("  [P0 #2 Ckpt Loader+Causal Guard] OK! raw+ema_best loaded, model_kwargs respected, non-causal rejected")

    # 6C. [P1] #1: B > 1 bit-for-bit batch invariance under eviction_policy="quality" + reset(B>1) rejection
    torch.manual_seed(603)
    frames_b2 = torch.rand(2, 10, 3, 64, 64)
    pm_b2 = torch.cat([_make_prompt_mask(1, 64, 64, seed=604), _make_prompt_mask(1, 64, 64, seed=605)], dim=0)
    st_q = StatefulVOSStreamer(m_alf, StatefulStreamConfig(k_mem=5, eviction_policy="quality"))
    try:
        st_q.reset(frames_b2[:, 0], pm_b2)
        raise AssertionError("reset(B=2) under eviction_policy='quality' should have raised ValueError!")
    except ValueError:
        pass
    out_b2 = st_q.run_clip(frames_b2, pm_b2)
    out_b0 = StatefulVOSStreamer(m_alf, StatefulStreamConfig(k_mem=5, eviction_policy="quality")).run_clip(
        frames_b2[0:1], pm_b2[0:1]
    )
    out_b1 = StatefulVOSStreamer(m_alf, StatefulStreamConfig(k_mem=5, eviction_policy="quality")).run_clip(
        frames_b2[1:2], pm_b2[1:2]
    )
    err0 = (out_b2["mask_logits"][0:1] - out_b0["mask_logits"]).abs().max().item()
    err1 = (out_b2["mask_logits"][1:2] - out_b1["mask_logits"]).abs().max().item()
    assert err0 == 0.0 and err1 == 0.0, f"B>1 cross-sample contamination: err0={err0}, err1={err1}"
    print(f"  [P1 #1 B>1 Quality Isolation]    OK! max_abs_err=(b0:{err0:.1e}, b1:{err1:.1e}), reset(B>1) rejected")


def main() -> None:
    assert not torch.cuda.is_available(), "BUG: CUDA is visible — this test MUST run strictly on CPU!"
    t0 = time.perf_counter()
    sub_errs = test_1a_submodule_parity()
    e2e_errs = test_1b_end_to_end_parity()
    test_2_strict_causality()
    test_3_bounded_memory_60_frames()
    test_4_state_footprint_audit()
    test_5_t16_reset_and_adapter_smoke()
    test_6_bug_hunter_2017_regressions()
    dt = time.perf_counter() - t0
    print(f"\nALL 6 TEST SUITES PASSED ON CPU IN {dt:.2f}s!")
    print(f"  Max isolated submodule parity error: {max(sub_errs.values()):.3e}")
    print(f"  Max end-to-end parity error:         {max(e2e_errs.values()):.3e}")


if __name__ == "__main__":
    main()
