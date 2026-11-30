"""Unit, static hygiene, CPU dry-run/unpatch, and live GB300 smoke tests for `g9_arm10` Option-2 gate."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import pytest
import torch

from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_fp8_hpre_opt2 import _gluon_opt2_apply_norm2_mlp_pair
from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_hyena_sm103 import _gluon_apply_norm2_mlp_pair
from gb300_speedup_lab.loss_corr.s18_corr_loss_640_fast import unpatch_s18_corr_loss_640_fast
from gb300_frontier_archs.gen9_frontier import g9_arm10_gluon_opt2_precision_gate_runner as _mod
from gb300_frontier_archs.gen9_frontier.g9_arm9_chimera_s18_gluon_v2_unhold_runner import (
    get_g9_arm9_unhold_spec,
)
from gb300_frontier_archs.transfer_ablations.gen9_lossv2_hexa_ab_runner import (
    G9_LOSSV2_ARM8,
    GEN9_LOSSV2_SPECS,
)


def _forbidden_tokens() -> tuple[str, ...]:
    return (
        ".am" + "ax(",
        "Qu" + "ACK",
        "/home/catid/" + "second",
        "torch." + "save(",
        "Trunk" + "CUDAGraph",
        "Yaad" + "CUDAGraph",
        "RMS" + "Norm2D",
    )


def test_g9_arm10_static_hygiene_and_1to1_spec_lock() -> None:
    runner_path = Path(_mod.__file__).resolve()
    test_path = Path(__file__).resolve()
    for path in (runner_path, test_path):
        src = path.read_text(encoding="utf-8")
        for tok in _forbidden_tokens():
            assert tok not in src, f"Forbidden token {tok!r} found in {path.name}"

    assert _mod.DEFAULT_G9_ARM10_OPT2_TMP_ROOT.startswith("/dev/shm/gb300_tmp/")
    assert _mod.SPEED_REGISTRY_SMEM_LIMITS_KIB["gluon_opt2"] <= 56.5

    args = _mod._parse_args([])
    assert int(args.steps) == 1390
    assert int(args.seed) == 42

    d10 = asdict(_mod.get_g9_arm10_opt2_spec())
    d9 = asdict(get_g9_arm9_unhold_spec())
    d8 = asdict(GEN9_LOSSV2_SPECS[G9_LOSSV2_ARM8])
    allowed = {"name", "short", "description"}
    assert {k for k in d8 if d8[k] != d10[k]} == allowed
    assert {k for k in d9 if d9[k] != d10[k]} == allowed


def test_g9_arm10_dry_run_audit_and_reverse_unpatch() -> None:
    from second_opt.vos import corr_kernels as _ck
    from second_opt.vos import hyena_nd as _hnd

    orig_q3 = _hnd.hyena_q3_pre_fft
    orig_bwd_warp = _ck.triton_anchor_bwd_warp

    rep = _mod.run_g9_arm10_opt2_dry_run_audit(seed=42)
    assert rep["ready"] is True
    assert rep["spec_exact_1to1_arm8"] is True
    assert rep["spec_exact_1to1_arm9"] is True
    assert rep["opt2_toggle_off_on"] == [8, 8]
    assert rep["compliance"]["n_tier1_matrices"] == 48
    assert rep["compliance"]["zero1_8gpu_imbalance"] == pytest.approx(1.0, abs=1e-6)
    assert rep["norm_counts"]["groupnorm_count"] == 16
    assert rep["norm_counts"]["rmsnorm2d_count"] == 0
    assert rep["reverse_unpatch_roundtrip"]["gluon_opt2"]["blocks_unpatched"] == 8
    assert rep["reverse_unpatch_roundtrip"]["gluon_v2"]["blocks_unpatched"] == 8
    assert rep["reverse_unpatch_roundtrip"]["gluon_v2"]["hyena_unpatched"] == 2
    assert rep["reverse_unpatch_roundtrip"]["s18"] == 4
    assert rep["reverse_unpatch_roundtrip"]["s17"] == 34

    # Module-level S18 hooks must be cleanly restored (no longer pointing to S18 wrappers!)
    assert _hnd.hyena_q3_pre_fft is orig_q3
    assert getattr(_hnd.hyena_q3_pre_fft, "__name__", "") != "s18_hyena_q3_pre_fft"
    assert getattr(_ck.triton_anchor_bwd_warp, "__name__", "") != "triton_anchor_bwd_warp_s18"


def test_g9_arm10_cpu_stack_composition_and_arm9b_anchor_constants() -> None:
    # Verify hardcoded Arm 9b baseline constants match committed c56de53 JSON exactly
    assert _mod.DEFAULT_G9_ARM9B_ANCHOR_JSON.exists(), "Missing committed c56de53 Arm 9b JSON"
    a9b = json.loads(_mod.DEFAULT_G9_ARM9B_ANCHOR_JSON.read_text(encoding="utf-8"))
    assert int(a9b["total_steps"]) == _mod.ARM9B_ISO1390_STEPS
    assert float(a9b["stage_median_step_ms"]["512_T8"]) == pytest.approx(_mod.ARM9B_BASELINE_512_T8_MS, abs=1e-3)
    assert float(a9b["stage_median_step_ms"]["512_T16"]) == pytest.approx(_mod.ARM9B_BASELINE_512_T16_MS, abs=1e-3)
    assert float(a9b["peak_vram_gib"]) == pytest.approx(_mod.ARM9B_BASELINE_PEAK_VRAM_GIB, abs=1e-3)
    assert float(
        a9b["eval_v3"]["primary"]["eval_v3_heads"]["eval_v3_ms640_tta_full_hmm_v2"]["jf"]
    ) == pytest.approx(_mod.ARM9B_BASELINE_PRI_B42_JF, abs=1e-5)
    assert float(a9b["eval_v3_b43"]["primary_ms640"]["eval_v3_b43_hmm_v2_jf"]) == pytest.approx(
        _mod.ARM9B_BASELINE_PRI_B43_JF, abs=1e-5
    )
    assert float(a9b["eval_v3_b43"]["custom_ms640"]["eval_v3_b43_hmm_v2_jf"]) == pytest.approx(
        _mod.ARM9B_BASELINE_CUST_B43_JF, abs=1e-5
    )
    assert float(a9b["eval_v35_t16"]["primary"]["arms"]["arm2_t16_e2a_b42_b43"]["jf"]) == pytest.approx(
        _mod.ARM9B_BASELINE_V35_ARM2_JF, abs=1e-5
    )
    assert float(a9b["eval_v35_t16"]["primary"]["arms"]["arm3_t8win_e2a_b42_b43"]["reappear_J"]) == pytest.approx(
        _mod.ARM9B_BASELINE_V35_ARM3_REAPP_J, abs=1e-6
    )

    stack = None
    try:
        stack = _mod.build_g9_arm10_opt2_stack(
            total_steps=1390, device="cpu", seed=42, compile_regions=False
        )
        raw_model = stack["raw_model"]
        assert stack["stack_info"]["use_gluon_opt2_fp8_hpre"] is True
        assert stack["stack_info"]["gluon_opt2_fp8_hpre"]["blocks_patched"] == 8
        for blk in raw_model.blocks:
            assert getattr(blk._apply_norm2_mlp_pair, "__func__", None) is _gluon_opt2_apply_norm2_mlp_pair
            assert getattr(blk._orig_gluon_opt2_apply_norm2_mlp_pair, "__func__", None) is _gluon_apply_norm2_mlp_pair
        # Verify S18 AnchorCV2 + g9a_6 blocks[5] GDN2 freeze survived intact
        assert getattr(raw_model.anchor_cv_in, "_s18_acv_patched", False) is True
        assert getattr(raw_model.mid_corr_block.anchor_cv_mid, "_s18_acv_patched", False) is True
        assert (
            getattr(raw_model.blocks[5].mixer._forward_from_qkv, "__name__", "")
            == "_gdn2_layer5_forward_from_qkv_with_freeze"
        )
        # Verify _count_nvfp4_mlp_active_blocks unwraps nested _orig_mod wrappers (compiled trunk!)
        class _ProxyCompiled(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self._orig_mod = inner

        class _ProxyModel(torch.nn.Module):
            def __init__(self, blocks: list[torch.nn.Module]) -> None:
                super().__init__()
                self.blocks = torch.nn.ModuleList([_ProxyCompiled(_ProxyCompiled(b)) for b in blocks])

        proxy_m = _ProxyModel(list(raw_model.blocks))
        orig_can_use = _mod._so_nv4m.can_use_fused_add_rmsnorm_nvfp4_mlp
        try:
            _mod._so_nv4m.can_use_fused_add_rmsnorm_nvfp4_mlp = (  # type: ignore[assignment]
                lambda n2, mlp, x, M=None: bool(getattr(mlp, "_nvfp4_enabled", False) and (M or 0) >= 10000)
            )
            assert _mod._count_nvfp4_mlp_active_blocks(proxy_m) == 7
            for b in raw_model.blocks:
                setattr(b.mlp, "_nvfp4_enabled", False)
            assert _mod._count_nvfp4_mlp_active_blocks(proxy_m) == 0
        finally:
            _mod._so_nv4m.can_use_fused_add_rmsnorm_nvfp4_mlp = orig_can_use  # type: ignore[assignment]
    finally:
        if stack is not None and "raw_model" in stack:
            _mod.unpatch_trunk_gluon_opt2_fp8_hpre(stack["raw_model"])
            unpatch_s18_corr_loss_640_fast(stack["raw_model"], restore_module_hooks=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for live GB300 smoke")
def test_g9_arm10_opt2_gb300_gpu_smoke() -> None:
    rep = _mod.run_g9_arm10_opt2_gpu_smoke(seed=42)
    assert rep["all_finite"] is True
    assert rep["opt2_active_blocks_pre_post_cd"] == [7, 0]
    assert rep["interleave_recompiles"] == 0
    assert rep["cooldown_recompiles"] == 0
    assert rep["eval_recompiles"] == 0
    assert rep["eval_cache_delta"] == 0
    assert rep["b1_pref_recompiles"] == 0
    assert rep["hexa_max_restore_diff"] == 0.0
    assert rep["ddp_grad_stride_mismatches"] == []
    assert rep["g9a6_state_boxes_clean"] is True
    assert rep["smoke_vram_delta_vs_arm9_gib"] < -0.5

    audits = rep["speed_hw_audits"]
    assert set(audits.keys()) == {"s17", "s18", "gluon_v2", "gluon_opt2"}
    for reg, lim in _mod.SPEED_REGISTRY_SMEM_LIMITS_KIB.items():
        assert audits[reg]["n_kernels"] > 0
        assert audits[reg]["max_spills"] == 0
        assert audits[reg]["max_smem_kib"] <= lim
    for req_tag in _mod.OPT2_REQUIRED_KERNEL_TAGS:
        assert req_tag in audits["gluon_opt2"]["kernel_tags"]
