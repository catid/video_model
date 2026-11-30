"""Gen 10A Pre-Flight Gate Fix #2 & Fix #3 Verification (`#924`/`#925`).

Verifies:
  1. Pure 1-var `VOSModelConfig` diff of ALL 7 Gen 10A official presets vs `g10a_0`
     (`corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_2048_l8`): exact `use_devos_skip=False` on all 7,
     `fast_2tap_d2=48` on `slimb_hprefp8`, `use_ring_proto=False` on `s8recmem`, ZERO unintended confounds!
  2. Meta routing across all 7 cleaned official Gen 10A presets: exact `48/48` MXFP8, `1.0000x` ZeRO-1 (`[6]*8`),
     strictly original `nn.GroupNorm`, `0` `RMSNorm2D`.
  3. Regional compile (`apply_regional_compile(..., fullgraph=True)`) skips `mid_corr_block` cleanly when
     `disc_mf` or `obj_ptr_cross` is mounted (zero Inductor `RecursionError`), while keeping `mid_corr_block`
     compiled on standard presets (`g10a_5`, `g10a_7`).
  4. Live GPU `--compile-conv-heads` (`apply_regional_compile(..., fullgraph=True)`) fwd+bwd smoke test on
     `g10a_4`, `g10a_5`, `g10a_7`, and `g10a_9 (K=3)` with `0` unused params, `0` NaN/Inf, `0` `RecursionError`!
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from second_opt.distributed import build_sharding_plan
from second_opt.vos import models as vos_models
from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8
from second_opt.vos.models import VOSModelConfig, VOS_PRESETS, build_vos_model, partition_vos_model
from second_opt.vos.regional_compile import apply_regional_compile

BASE_PRESET = "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_2048_l8"

EXPECTED_DIFF_FIELDS: dict[str, dict[str, object]] = {
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3_2048_l8": {
        "use_multi_obj_idbank": True,
    },
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_mo_idbank_k3_2048_l8": {
        "use_iter_corr_2pass": True,
        "use_fast_ic2": True,
        "use_multi_obj_idbank": True,
    },
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_discmf_ptr_mq_2048_l8": {
        "use_discmf_triton": True,
        "use_obj_ptr_bank": True,
        "use_mem_quality_head": True,
        "use_gdn2_occ_freeze": True,
        "use_adaptive_motion_gate": True,
        "use_occ_head_v2": True,
    },
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_s8recmem_2048_l8": {
        "use_s8_recmem": True,
    },
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_closedloop_fgkv_2048_l8": {
        "asym_kv_topk_k": 64,
        "asym_kv_v0_resid_mode": "parent_gather",
        "use_trunk_mask_feedback": True,
        "use_recycled_top2": True,
    },
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_2048_l8": {
        "fast_2tap_slim_s2": True,
        "fast_2tap_d2": 48,
        "use_gluon_nvfp4_fwd": True,
        "nvfp4_save_hpre_fp8": True,
    },
    "corrgdn2_2h2g4a_asym_mfbank_g10_apex_k3_2048_l8": {
        "asym_kv_topk_k": 64,
        "asym_kv_v0_resid_mode": "parent_gather",
        "use_iter_corr_2pass": True,
        "use_fast_ic2": True,
        "use_obj_dist_q8": True,
        "use_gdn2_occ_freeze": True,
        "use_adaptive_motion_gate": True,
        "use_ring_proto": True,
        "use_occ_head_v2": True,
        "use_multi_obj_idbank": True,
        "use_discmf_triton": True,
        "use_obj_ptr_bank": True,
        "use_mem_quality_head": True,
        "use_s8_recmem": True,
        "use_trunk_mask_feedback": True,
    },
}


def test_gen10_preset_config_diffs_pure_1var_zero_devos_confound() -> None:
    """Every Gen 10A preset has `use_devos_skip=False` and ZERO unintended config diffs vs `g10a_0`."""
    base_cfg = VOSModelConfig(**VOS_PRESETS[BASE_PRESET]).to_dict()
    assert base_cfg["use_devos_skip"] is False

    for name, expected_diff in EXPECTED_DIFF_FIELDS.items():
        cfg = VOSModelConfig(**VOS_PRESETS[name]).to_dict()
        assert cfg["use_devos_skip"] is False, f"{name}: accidental use_devos_skip=True!"
        actual_diff = {k: cfg[k] for k in base_cfg if cfg[k] != base_cfg[k]}
        assert actual_diff == expected_diff, (
            f"{name}: config diff vs {BASE_PRESET} mismatch!\n"
            f"  actual:   {actual_diff}\n"
            f"  expected: {expected_diff}"
        )


def test_gen10_cleaned_presets_meta_mxfp8_zero1_and_orig_gn() -> None:
    """All 7 cleaned Gen 10A presets maintain 48/48 MXFP8, 1.0000x ZeRO-1, and strictly orig nn.GroupNorm."""
    with torch.device("meta"):
        for name in EXPECTED_DIFF_FIELDS:
            m = build_vos_model(name)
            assert m.config.use_devos_skip is False
            assert m.decoder.devos_skip is None
            part = partition_vos_model(m)
            assert len(part.matrix_params) == 48
            plan = build_sharding_plan(part.matrix_params, rank=0, world_size=8)
            assert plan.is_uniform_numel() and [len(s) for s in plan.specs_by_rank] == [6] * 8
            assert not [mn for mn, mod in m.named_modules() if isinstance(mod, vos_models.RMSNorm2D)]
            n_gn = sum(1 for mod in m.modules() if isinstance(mod, nn.GroupNorm))
            min_gn = 16 if m.config.fast_2tap_slim_s2 else 17
            assert n_gn >= min_gn, f"{name}: expected >={min_gn} orig nn.GroupNorm, got {n_gn}"
            fp8_rep = replace_linear_with_fp8(
                m, FP8Config(recipe="mxfp8", min_in_features=1024, min_dim=1024, min_m=2048, fp8_eval=False)
            )
            assert fp8_rep["converted"] == 48 and fp8_rep["skipped"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Inductor regional compile test")
@pytest.mark.parametrize(
    "preset,k_obj,expect_mid_compiled",
    [
        ("debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_discmf_ptr_mq", 1, False),  # g10a_4
        ("debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_s8recmem", 1, True),        # g10a_5
        ("debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8", 1, True),   # g10a_7
        ("debug_corrgdn2_2h2g4a_asym_mfbank_g10_apex_k3", 3, False),                # g10a_9 (K=3)
    ],
)
def test_gen10_regional_compile_conv_heads_gpu_smoke(
    preset: str,
    k_obj: int,
    expect_mid_compiled: bool,
) -> None:
    """Regional compile (`fullgraph=True`) passes GPU fwd+bwd on g10a_4/5/7/9 with 0 RecursionError & 0 unused params."""
    torch._dynamo.reset()
    dev = torch.device("cuda")
    torch.manual_seed(925)
    model = build_vos_model(preset, t_len=4, img_size=64).to(dev)
    assert model.decoder.devos_skip is None
    model.enable_channels_last_conv()
    model = apply_regional_compile(
        model, mode="default", dynamic=False, fullgraph=True, patch_1x1_channels_last=True
    )
    rep = model._regional_compile_report
    assert ("mid_corr_block" in rep.compiled_regions) is expect_mid_compiled
    assert "stem" in rep.compiled_regions
    assert "decoder" in rep.compiled_regions
    model.train()

    B, T, H, W = 2, 4, 64, 64
    frames = torch.randn(B, T, 3, H, W, device=dev)
    pm = torch.zeros(B, k_obj, H, W, device=dev)
    pm[0, 0, 10:28, 10:28] = 1.0
    pm[1, 0, 12:30, 30:48] = 1.0
    if k_obj == 3:
        pm[1, 1, 32:50, 8:26] = 1.0
        pm[1, 2, 34:54, 34:54] = 1.0
        valid = torch.tensor([[True, False, False], [True, True, True]], device=dev, dtype=torch.bool)
    else:
        valid = None

    for _ in range(2):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(frames, pm, return_aux=True, valid_objects=valid)
            loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
            for a in out.get("aux_mask_logits", []):
                loss = loss + 0.1 * a.float().square().mean()
            if "pass1_mask_logits_s4" in out:
                loss = loss + 0.1 * out["pass1_mask_logits_s4"].float().square().mean()
            if "unc_logits" in out:
                loss = loss + 0.1 * out["unc_logits"].float().square().mean()
            if "pred_iou" in out:
                loss = loss + 0.1 * out["pred_iou"].float().square().mean()
            if "pred_occ" in out:
                loss = loss + 0.1 * out["pred_occ"].float().square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"{preset}: unused params {missing}"
        bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not bad, f"{preset}: non-finite grads {bad}"
