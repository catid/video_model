"""Pre-Experiment Bug Gate tests for `ultimate_s9_showdown.py` (`#217`).

Verifies:
  1. Zero-GPU dry-run compliance, original `GroupNorm` intact (`0` `RMSNorm2D`),
     `P1-K6` `fused_gn_gelu`, `FusedAsymKV(min_hw=24)` on `ult1`, `NVFP4(7 blocks)`
     + `cuDNN 9.26 FP8 SDPA(2 A blocks)` on `ult2`, `48/48` FP8, `1.0000x` ZeRO-1,
     and `M % 32 == 0` across `256^2 -> 384^2 -> 512^2`.
  2. `_scoped_sprint_sdpa_override` routes SPRINT sparse SDPA through `mixer._sdpa_override`
     and guarantees pointer restoration on normal exit and exceptions.
  3. End-to-end 400M GPU S9 pilot (`256^2 -> 384^2 -> 512^2` + `512^2` dense + Step-90% BF16
     cooldown) on BOTH `ult1` and `ult2`: `all_finite`, `0` steady/cooldown Dynamo recompiles,
     `TrunkCUDAGraph` capture+replay with bounded LRU (`<=1`), and verified `cuDNN 9.26` FP8
     SDPA execution on BOTH `512^2` SPRINT (`L=4616`) and `512^2` dense (`L=8200`)!
"""

from __future__ import annotations

import json
import types

import pytest
import torch

from gb300_speedup_lab.compile_stem import sprint_vos as _sprint_vos_mod
from gb300_speedup_lab.compile_stem import trunk_cudagraph as _trunk_cg_mod
from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _cudnn_fp8_mod
from gb300_frontier_archs.deltatok_v5_active.ultimate_s9_showdown import (
    _fa3d_sparse_post_qkv_with_sdpa_override,
    _scoped_sprint_sdpa_override,
    run_ultimate_dry_run_audit,
    run_ultimate_pilot_timing,
)


def test_ultimate_s9_dry_run_compliance_groupnorm_and_geometry() -> None:
    rep = run_ultimate_dry_run_audit()
    assert set(rep.keys()) == {
        "ult1_s9_fused_asymkv_gn",
        "ult2_s9_nvfp4_cudnn_fp8_sprint",
    }

    for name, info in rep.items():
        assert info["norm_counts"]["rmsnorm2d_count"] == 0, f"{name} must have ZERO RMSNorm2D!"
        assert info["norm_counts"]["groupnorm_count"] == 17, f"{name} must keep all 17 GroupNorms!"
        assert info["fused_gn_gelu"]["patched_groupnorms"] == 17
        assert info["fused_gn_gelu"]["patched_conv_gn_act"] == 10
        assert info["compliance"]["n_tier1_matrices"] == 48
        assert info["compliance"]["zero1_8gpu_imbalance"] == pytest.approx(1.0)
        assert info["fp8_conversion"]["converted"] == 48
        assert info["fp8_conversion"]["skipped"] == 0
        assert info["schedule"] == "cos_wsd_30_d2z"
        assert info["progres"] == "three_stage_safe"
        assert info["attn_wd"] == pytest.approx(0.008)
        assert info["aux_lr"] == pytest.approx(0.00135)
        for st in info["geometry"]:
            assert st["M_mod_32"] == 0, f"{name} {st}"
            assert st["asymkv_M_mod_32"] == 0, f"{name} {st}"

    u1 = rep["ult1_s9_fused_asymkv_gn"]
    assert u1["compliance"]["params_m"] == pytest.approx(396.59, abs=0.05)
    assert u1["asymkv_fused_mxfp8"]["mixers_patched"] == 4
    assert u1["asymkv_fused_mxfp8"]["blocks_patched"] == 4
    assert u1["asymkv_fused_mxfp8"]["min_hw"] == 24
    assert u1["nvfp4_block_count"] == 0
    assert u1["sprint_dense_cooldown_frac"] == 0.0

    u2 = rep["ult2_s9_nvfp4_cudnn_fp8_sprint"]
    assert u2["compliance"]["params_m"] == pytest.approx(396.81, abs=0.05)
    assert u2["nvfp4_block_count"] == 7
    assert u2["nvfp4_mlp"]["patched"] == 7
    assert u2["nvfp4_mlp"]["skipped"] == 1
    assert u2["cudnn_fp8_sdpa"]["patched"] == 2
    assert u2["sprint_dense_cooldown_frac"] == pytest.approx(0.20)


def test_scoped_sprint_sdpa_override_routes_and_restores_on_exception() -> None:
    orig_sv = _sprint_vos_mod._fa3d_sparse_post_qkv
    orig_cg = _trunk_cg_mod._fa3d_sparse_post_qkv

    # 1. Disabled context is a no-op
    with _scoped_sprint_sdpa_override(False):
        assert _sprint_vos_mod._fa3d_sparse_post_qkv is orig_sv
        assert _trunk_cg_mod._fa3d_sparse_post_qkv is orig_cg

    # 2. Enabled context patches both module globals and routes through mixer._sdpa_override
    called: list[tuple[tuple[int, ...], bool, bool]] = []

    def _fake_sdpa_override(mixer, q, k, v, *, attn_mask=None, is_causal=False, enable_gqa=False):
        called.append((tuple(q.shape), bool(is_causal), bool(enable_gqa)))
        return v

    fake_mixer = types.SimpleNamespace(
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        d_attn=16,
        backend="pytorch",
        use_3d_rope=False,
        use_qk_norm=False,
        q_norm_w=None,
        k_norm_w=None,
        rms_norm_eps=1e-6,
        is_causal=False,
        enable_gqa=False,
        wo=None,
        _sdpa_override=_fake_sdpa_override,
    )
    q = torch.randn(2, 12, 16)
    k = torch.randn(2, 12, 16)
    v = torch.randn(2, 12, 16)

    with pytest.raises(RuntimeError, match="boom"):
        with _scoped_sprint_sdpa_override(True):
            assert _sprint_vos_mod._fa3d_sparse_post_qkv is _fa3d_sparse_post_qkv_with_sdpa_override
            assert _trunk_cg_mod._fa3d_sparse_post_qkv is _fa3d_sparse_post_qkv_with_sdpa_override
            out, kv = _sprint_vos_mod._fa3d_sparse_post_qkv(
                fake_mixer, q, k, v, B=2, L_sub=12, R=4, cos_sub=None, sin_sub=None
            )
            assert kv is None
            assert torch.allclose(out, v)
            assert called == [((2, 2, 12, 8), False, False)]
            raise RuntimeError("boom")

    assert _sprint_vos_mod._fa3d_sparse_post_qkv is orig_sv
    assert _trunk_cg_mod._fa3d_sparse_post_qkv is orig_cg


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for 400M S9 pilot test")
def test_ultimate_s9_400m_pilot_timing_zero_recompiles_and_fp8_sdpa_firing() -> None:
    orig_sv = _sprint_vos_mod._fa3d_sparse_post_qkv
    orig_cg = _trunk_cg_mod._fa3d_sparse_post_qkv

    rep = run_ultimate_pilot_timing(
        ("ult1_s9_fused_asymkv_gn", "ult2_s9_nvfp4_cudnn_fp8_sprint"),
        img_sizes=(256, 384, 512),
        batch_size=4,
        t_len=8,
        warmup=3,
        timed=4,
        use_cudagraph=True,
        check_cooldown_recompiles=True,
    )
    print("\n[ULTIMATE S9 PILOT]", json.dumps(rep, indent=2))

    assert _sprint_vos_mod._fa3d_sparse_post_qkv is orig_sv
    assert _trunk_cg_mod._fa3d_sparse_post_qkv is orig_cg
    assert len(_cudnn_fp8_mod._FWD_PLAN_CACHE) == 0
    assert len(_cudnn_fp8_mod._BWD_PLAN_CACHE) == 0

    for name in ("ult1_s9_fused_asymkv_gn", "ult2_s9_nvfp4_cudnn_fp8_sprint"):
        r = rep[name]
        assert r["all_finite"] is True, f"{name} produced non-finite loss!"
        assert r["norm_counts"]["rmsnorm2d_count"] == 0
        assert r["norm_counts"]["groupnorm_count"] == 17
        assert r["stage_steady_recompiles"] == {"256": 0, "384": 0, "512": 0}
        assert r["cooldown_recompiles"] == 0
        assert r["cooldown_info"]["fp8_toggled"] == 48
        assert r["cudagraph_stats"]["total_captures"] > 0
        assert r["cudagraph_stats"]["total_replays"] > 0
        assert r["cudagraph_stats"]["active_stages"] <= 1
        assert r["blended_3stage_ms"] is not None and r["blended_3stage_ms"] > 0.0

    u2 = rep["ult2_s9_nvfp4_cudnn_fp8_sprint"]
    assert "512_dense" in u2["stage_median_ms"]
    assert u2["cooldown_info"]["nvfp4_toggled"] == 7
    assert u2["cooldown_info"]["cudnn_fp8_sdpa_toggled"] == 2
    # Prove native cuDNN 9.26 FP8 SDPA genuinely fired on BOTH 512^2 SPRINT (4616) & 512^2 dense (8200)!
    assert (4616, 4616) in [tuple(x) for x in u2["cudnn_fp8_fwd_plan_lens"]]
    assert (8200, 8200) in [tuple(x) for x in u2["cudnn_fp8_fwd_plan_lens"]]
    assert (4616, 4616) in [tuple(x) for x in u2["cudnn_fp8_bwd_plan_lens"]]
    assert (8200, 8200) in [tuple(x) for x in u2["cudnn_fp8_bwd_plan_lens"]]
