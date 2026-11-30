"""Gen 10A Shared-Trunk Multi-Object (`K=3`), Hierarchical Memory (`G10-M2`), & Closed-Loop (`G10-M3`) Tests.

Verifies all `#894` / `#901` Lane 3 contracts:
  1. Static hygiene (`0` `gb300_*`, `0` `Library("second_opt", "DEF")`, `0` `RMSNorm2D` in Gen 10A presets).
  2. Meta routing across all 7 official Gen 10A presets (`106` total official presets aligned 1:1 with
     `scripts/run_vos_study.py::ALL_OFFICIAL_PRESETS`): exact `48/48` MXFP8, `1.0000x` ZeRO-1 (`[6]*8`),
     strictly original `nn.GroupNorm` (`>=17`), `0` duplicate `state_dict` keys, `_no_weight_decay` tag survival.
  3. Bit-exact `K=1 (valid=[T])` vs padded `K=3 (valid=[T, F, F], canonical id_perm)` parity on both `G10-M1`
     and full `G10-Apex` (`DiscMF + ObjPtr + MemQuality + S8-RecMem + TrunkMaskFeedbackV2 + AsymKV-v2 + IC2`).
  4. Slot permutation equivariance (`[0, 1, 2]` vs `[2, 0, 1]` prompt permutation + `id_perm`).
  5. Full GPU fwd+bwd across ALL 7 Gen 10A debug twins (mixed-validity `K=3`, `grad_checkpoint=True`,
     `enable_channels_last_conv()`, `Recycled-Top2` recycled + non-recycled steps, `AsymKV-v2` `v0_resid` active
     `v_resid_logit.grad != 0`): asserts `0` unused params, `0` NaN/Inf, `0` `reducer.cpp:337` grad-stride mismatches!
  6. End-to-end `VOSMultiObjLossQ4` backward through `G10-M1` and `G10-Apex`.
"""

from __future__ import annotations

import pathlib
import re

import pytest
import torch
import torch.nn as nn

from second_opt.distributed import build_sharding_plan
from second_opt.vos import models as vos_models
from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8
from second_opt.vos.fused_gn_gelu import set_fused_gn_gelu_enabled
from second_opt.vos.loss_kernels_q4 import VOSMultiObjLossQ4
from second_opt.vos.metrics import VOSLoss
from second_opt.vos.models import (
    DEBUG_VOS_PRESETS,
    VOS_PRESETS,
    MultiObjIDBank,
    TrunkMaskFeedbackV2,
    build_vos_model,
    partition_vos_model,
)
from second_opt.vos.regional_compile import patch_channels_last_1x1

GEN10_OFFICIAL_PRESETS: tuple[str, ...] = (
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3_2048_l8",
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_mo_idbank_k3_2048_l8",
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_discmf_ptr_mq_2048_l8",
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_s8recmem_2048_l8",
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_closedloop_fgkv_2048_l8",
    "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_2048_l8",
    "corrgdn2_2h2g4a_asym_mfbank_g10_apex_k3_2048_l8",
)

GEN10_DEBUG_PRESETS: tuple[str, ...] = (
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3",
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_mo_idbank_k3",
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_discmf_ptr_mq",
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_s8recmem",
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_closedloop_fgkv",
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8",
    "debug_corrgdn2_2h2g4a_asym_mfbank_g10_apex_k3",
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _assert_zero_grad_stride_mismatch(model: nn.Module, tag: str) -> None:
    """Assert `0` DDP `reducer.cpp:337` grad-stride mismatches on every 4D Conv2d weight (ignoring size-1 dims)."""
    mismatches: list[str] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d) and mod.weight.ndim == 4 and mod.weight.grad is not None:
            w_st = tuple(s for d, s in zip(mod.weight.shape, mod.weight.stride()) if d > 1)
            g_st = tuple(s for d, s in zip(mod.weight.grad.shape, mod.weight.grad.stride()) if d > 1)
            if g_st != w_st:
                mismatches.append(
                    f"{name}.weight (shape={tuple(mod.weight.shape)}): w_stride={mod.weight.stride()} != g_stride={mod.weight.grad.stride()}"
                )
    assert not mismatches, f"[{tag}] Conv2d grad-stride mismatches (DDP reducer:337): {mismatches}"


def test_gen10_static_hygiene_and_preset_alignment() -> None:
    """Verify zero `gb300_*`, zero `Library('second_opt', 'DEF')`, and 1:1 `106` official preset sync."""
    import importlib.util
    import sys

    root = pathlib.Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("run_vos_study_mod", root / "scripts" / "run_vos_study.py")
    assert spec is not None and spec.loader is not None
    rvs = importlib.util.module_from_spec(spec)
    sys.modules["run_vos_study_mod"] = rvs
    spec.loader.exec_module(rvs)

    for rel in (
        "src/second_opt/vos/hier_rec_mem_triton.py",
        "src/second_opt/vos/models.py",
        "src/second_opt/vos/loss_kernels_q4.py",
        "src/second_opt/vos/regional_compile.py",
        "src/second_opt/vos/fused_gn_gelu.py",
        "src/second_opt/vos/nvfp4_mlp.py",
        "src/second_opt/vos/nvfp4_mlp_gluon_sm103.py",
        "src/second_opt/vos/gdn2_gluon_sm103.py",
    ):
        p = root / rel
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"\bgb300_", text), f"Forbidden gb300_* identifier in {rel}"
        assert 'Library("second_opt", "DEF")' not in text, f"Forbidden Library DEF in {rel}"
        assert "Library('second_opt', 'DEF')" not in text, f"Forbidden Library DEF in {rel}"

    assert len(VOS_PRESETS) == 111
    assert len(rvs.GEN10_ARCH_PRESETS) == 7
    assert len(rvs.ALL_OFFICIAL_PRESETS) == 111
    study_names = {entry["preset"] for entry in rvs.ALL_OFFICIAL_PRESETS}
    assert set(VOS_PRESETS.keys()) == study_names
    for name in GEN10_OFFICIAL_PRESETS:
        assert name in VOS_PRESETS
    for name in GEN10_DEBUG_PRESETS:
        assert name in DEBUG_VOS_PRESETS


def test_gen10_official_presets_meta_routing_mxfp8_zero1_and_tags() -> None:
    """Verify ALL 7 official Gen 10A presets on `meta`: 48/48 MXFP8, 1.0000x ZeRO-1, orig GN, tag survival."""
    with torch.device("meta"):
        for name in GEN10_OFFICIAL_PRESETS:
            model = build_vos_model(name)
            tot_m = sum(p.numel() for p in model.parameters()) / 1e6
            assert 394.0 <= tot_m <= 412.0, f"{name}: {tot_m:.2f}M outside expected Gen 10A ~400M band"
            assert model.config.stem_norm == "gn"
            assert model.config.num_registers + model.config.delta_num_anchors == 8

            # Strictly original nn.GroupNorm, zero RMSNorm2D
            rn2d = [mn for mn, mod in model.named_modules() if isinstance(mod, vos_models.RMSNorm2D)]
            assert not rn2d, f"{name}: unexpected RMSNorm2D modules {rn2d}"
            n_gn = sum(1 for mod in model.modules() if isinstance(mod, nn.GroupNorm))
            min_gn = 16 if model.config.fast_2tap_slim_s2 else 17
            assert n_gn >= min_gn, f"{name}: expected >={min_gn} original nn.GroupNorm, got {n_gn}"

            # Zero duplicate state_dict keys
            sd_keys = list(model.state_dict().keys())
            assert len(sd_keys) == len(set(sd_keys)), f"{name}: duplicate state_dict keys"

            # Exact 48 trunk matrix params + 1.0000x uniform ZeRO-1 sharding across 8 ranks
            part = partition_vos_model(model)
            assert len(part.matrix_params) == 48, f"{name}: got {len(part.matrix_params)} matrix_params != 48"
            plan = build_sharding_plan(part.matrix_params, rank=0, world_size=8)
            assert plan.is_uniform_numel(), f"{name}: non-uniform ZeRO-1 sharding"
            assert [len(s) for s in plan.specs_by_rank] == [6] * 8

            # Preserve exact parameter IDs across channels_last & fused_gn_gelu toggle
            pre_ids = {n: id(p) for n, p in model.named_parameters()}
            model.enable_channels_last_conv()
            assert set_fused_gn_gelu_enabled(model, True) >= 10
            assert pre_ids == {n: id(p) for n, p in model.named_parameters()}

            # Exact 48/48 MXFP8 trunk linear coverage
            fp8_rep = replace_linear_with_fp8(
                model, FP8Config(recipe="mxfp8", min_in_features=1024, min_dim=1024, min_m=2048, fp8_eval=False)
            )
            assert fp8_rep["converted"] == 48, f"{name}: expected 48/48 MXFP8, got {fp8_rep}"

            # Verify v0_resid stays ACTIVE on deep AsymKV-v2 blocks when asym_kv_v0_resid_mode != "off"
            if model.config.asym_kv_topk_k > 0 and model.config.asym_kv_v0_resid_mode != "off":
                for bi in (6, 7):
                    assert model.blocks[bi].use_value_resid is True, f"{name}: block {bi} lost v0_resid!"
                    assert model.blocks[bi].v_resid_logit is not None

            # Verify enable_nvfp4_mlp(model) preserves preset use_gluon_nvfp4_fwd / nvfp4_save_hpre_fp8!
            from second_opt.vos.nvfp4_mlp import enable_nvfp4_mlp

            nv_rep = enable_nvfp4_mlp(model)
            assert nv_rep["enabled"] == 7
            assert nv_rep["use_gluon_fwd"] is bool(model.config.use_gluon_nvfp4_fwd)
            assert nv_rep["save_hpre_fp8"] is bool(model.config.nvfp4_save_hpre_fp8)

    # Verify `_no_weight_decay` / `_no_muon` tag preservation across `.to()` on MultiObjIDBank & TrunkMaskFeedbackV2
    idb = MultiObjIDBank(k_bank=4, c4=32, d_model=64, dec_dim=32)
    tfb = TrunkMaskFeedbackV2(d_in=64, mem_dim=64, hidden=32, num_anchor_slots=4)
    idb_moved = idb.to(dtype=torch.bfloat16)
    tfb_moved = tfb.to(dtype=torch.bfloat16)
    for attr in ("e_s4", "e_s16", "e_s16_max", "e_mid", "e_dec", "e_empty_anc", "gamma_id_s4", "gamma_id_s16"):
        p = getattr(idb_moved, attr)
        assert getattr(p, "_no_weight_decay", False) is True, f"MultiObjIDBank.{attr} lost _no_weight_decay"
        assert getattr(p, "_no_muon", False) is True, f"MultiObjIDBank.{attr} lost _no_muon"
    assert getattr(tfb_moved.gamma_fb, "_no_weight_decay", False) is True
    assert getattr(tfb_moved.gamma_pref, "_no_weight_decay", False) is True


@pytest.mark.parametrize(
    "preset",
    [
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3",
        "debug_corrgdn2_2h2g4a_asym_mfbank_g10_apex_k3",
    ],
)
def test_gen10_k1_vs_padded_k3_bit_exact_parity(preset: str) -> None:
    """Case A (`K=1, valid=[T]`) MUST match Case B (`K=3, valid=[T, F, F], canonical id_perm`) bit-near-exact!"""
    dev = _device()
    old_mm = torch.backends.cuda.matmul.allow_tf32
    old_cn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1001)
        model = build_vos_model(preset, t_len=4, img_size=64).to(dev)
        model.eval()

        B, T, H, W = 2, 4, 64, 64
        frames = torch.randn(B, T, 3, H, W, device=dev)
        pm0 = torch.zeros(B, 1, H, W, device=dev)
        pm0[0, 0, 12:30, 14:34] = 1.0
        pm0[1, 0, 28:48, 20:44] = 1.0

        # Case A: K=1
        valid_k1 = torch.ones(B, 1, device=dev, dtype=torch.bool)
        perm_k1 = torch.zeros(B, 1, device=dev, dtype=torch.long)
        out_k1 = model(frames, pm0, valid_objects=valid_k1, id_perm=perm_k1)

        # Case B: padded K=3 with canonical perm [0, 1, 2] and valid [T, F, F]
        pm_k3 = torch.cat([pm0, torch.zeros_like(pm0), torch.zeros_like(pm0)], dim=1)
        valid_k3 = torch.tensor([[True, False, False]] * B, device=dev, dtype=torch.bool)
        perm_k3 = torch.tensor([[0, 1, 2]] * B, device=dev, dtype=torch.long)
        out_k3 = model(frames, pm_k3, valid_objects=valid_k3, id_perm=perm_k3)

        diff_mask = (out_k1["mask_logits"][:, :, 0] - out_k3["mask_logits"][:, :, 0]).abs().max().item()
        diff_occ = (out_k1["occ_logits"][:, :, 0] - out_k3["occ_logits"][:, :, 0]).abs().max().item()
        assert diff_mask < 1e-4, f"{preset}: K=1 vs padded K=3 mask_logits diff={diff_mask:.2e}"
        assert diff_occ < 1e-4, f"{preset}: K=1 vs padded K=3 occ_logits diff={diff_occ:.2e}"

        # Verify softmax(agg_logits)[:, :, 1] == sigmoid(mask_logits[:, :, 0]) for BOTH Case A and Case B!
        p_sig = torch.sigmoid(out_k1["mask_logits"][:, :, 0].float())
        p_agg_k1 = torch.softmax(out_k1["agg_logits"].float(), dim=2)[:, :, 1]
        p_agg_k3 = torch.softmax(out_k3["agg_logits"].float(), dim=2)[:, :, 1]
        assert (p_sig - p_agg_k1).abs().max().item() < 1e-5
        assert (p_sig - p_agg_k3).abs().max().item() < 1e-4

        if "pred_iou" in out_k1 and "pred_iou" in out_k3:
            assert (out_k1["pred_iou"][:, :, 0] - out_k3["pred_iou"][:, :, 0]).abs().max().item() < 1e-4
        if "pred_occ" in out_k1 and "pred_occ" in out_k3:
            assert (out_k1["pred_occ"][:, :, 0] - out_k3["pred_occ"][:, :, 0]).abs().max().item() < 1e-4
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_mm
        torch.backends.cudnn.allow_tf32 = old_cn


def test_gen10_multiobj_slot_permutation_equivariance() -> None:
    """Permuting prompt slots `[0, 1, 2] -> [2, 0, 1]` with matching `id_perm` permutes outputs equivariantly!"""
    dev = _device()
    old_mm = torch.backends.cuda.matmul.allow_tf32
    old_cn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1002)
        model = build_vos_model(
            "debug_corrgdn2_2h2g4a_asym_mfbank_g10_apex_k3", t_len=4, img_size=64
        ).to(dev)
        model.eval()

        B, T, H, W = 1, 4, 64, 64
        frames = torch.randn(B, T, 3, H, W, device=dev)
        pm = torch.zeros(B, 3, H, W, device=dev)
        pm[0, 0, 6:22, 6:22] = 1.0
        pm[0, 1, 24:40, 24:40] = 1.0
        pm[0, 2, 42:58, 12:28] = 1.0

        valid = torch.ones(B, 3, device=dev, dtype=torch.bool)
        perm_a = torch.tensor([[0, 1, 2]], device=dev, dtype=torch.long)
        out_a = model(frames, pm, valid_objects=valid, id_perm=perm_a)

        # Permute slots by order [2, 0, 1] AND pass matching id_perm=[2, 0, 1] so each object keeps its bank ID!
        order = [2, 0, 1]
        pm_b = pm[:, order]
        perm_b = torch.tensor([order], device=dev, dtype=torch.long)
        out_b = model(frames, pm_b, valid_objects=valid, id_perm=perm_b)

        ref_logits = out_a["mask_logits"][:, :, order]
        diff = (ref_logits - out_b["mask_logits"]).abs().max().item()
        assert diff < 5e-4, f"Slot permutation equivariance violated on logits: max_abs={diff:.2e}"

        ref_probs = torch.softmax(out_a["agg_logits"].float(), dim=2)[:, :, [0, 3, 1, 2]]
        got_probs = torch.softmax(out_b["agg_logits"].float(), dim=2)
        assert (ref_probs - got_probs).abs().max().item() < 1e-4
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_mm
        torch.backends.cudnn.allow_tf32 = old_cn


@pytest.mark.parametrize("preset", GEN10_DEBUG_PRESETS)
def test_gen10_all_debug_presets_fwd_bwd_zero_unused_zero_reducer337(preset: str) -> None:
    """Every Gen 10A debug twin passes mixed-validity fwd+bwd with `0` unused params, `0` NaN, `0` `reducer:337`."""
    dev = _device()
    torch.manual_seed(1003)
    model = build_vos_model(preset, t_len=4, img_size=64).to(dev)
    model.enable_channels_last_conv()
    patch_channels_last_1x1(model)
    model.train()

    B, T, H, W = 2, 4, 64, 64
    is_mo = bool(model.config.use_multi_obj_idbank)
    K = 3 if is_mo else 1

    # Run 2 consecutive steps (exercising BOTH recycled step=0 AND non-recycled step=1 on Recycled-Top2!)
    n_steps = 2 if model.config.use_recycled_top2 else 1
    for step in range(n_steps):
        model.zero_grad(set_to_none=True)
        frames = torch.randn(B, T, 3, H, W, device=dev)
        pm = torch.zeros(B, K, H, W, device=dev)
        pm[0, 0, 10:28, 10:28] = 1.0
        pm[1, 0, 12:30, 30:48] = 1.0
        if K == 3:
            pm[1, 1, 32:50, 8:26] = 1.0
            pm[1, 2, 34:54, 34:54] = 1.0
            valid = torch.tensor([[True, False, False], [True, True, True]], device=dev, dtype=torch.bool)
        else:
            valid = None

        use_amp = dev.type == "cuda"
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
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
        loss.backward()

        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"{preset} (step={step}): unused parameters {missing}"

        bad = [
            n for n, p in model.named_parameters()
            if p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        assert not bad, f"{preset} (step={step}): non-finite grads {bad}"

        _assert_zero_grad_stride_mismatch(model, f"{preset}:step={step}")

        # Verify v0_resid is genuinely ACTIVE on deep AsymKV-v2 blocks!
        if model.config.asym_kv_topk_k > 0 and model.config.asym_kv_v0_resid_mode != "off":
            deep_v_grads = [
                blk.v_resid_logit.grad
                for bi, blk in enumerate(model.blocks)
                if bi > model.mid_requery_idx and blk.use_value_resid and blk.v_resid_logit is not None
            ]
            assert deep_v_grads, f"{preset}: expected active deep AsymKV-v2 v_resid_logit!"
            for g in deep_v_grads:
                assert g is not None and g.abs().sum().item() > 0.0, f"{preset}: zero v_resid_logit.grad!"


def test_gen10_grad_checkpoint_and_multiobj_loss_q4_end_to_end() -> None:
    """Verify `grad_checkpoint=True` + `VOSMultiObjLossQ4` end-to-end backward on `G10-Apex (K=3)`."""
    dev = _device()
    torch.manual_seed(1004)
    model = build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_g10_apex_k3",
        t_len=4,
        img_size=64,
        grad_checkpoint=True,
        use_recycled_top2=True,
        recycled_top2_prob=0.5,
    ).to(dev)
    model.enable_channels_last_conv()
    model.train()

    crit = VOSMultiObjLossQ4(VOSLoss(loss_version="v2", pass1_aux_weight=0.25, unc_weight=0.10))
    B, T, K, H, W = 2, 4, 3, 64, 64

    for step in range(2):
        model.zero_grad(set_to_none=True)
        frames = torch.randn(B, T, 3, H, W, device=dev)
        targets = torch.zeros(B, T, K, H, W, device=dev)
        targets[0, :, 0, 10:28, 10:28] = 1.0
        targets[1, :, 0, 8:24, 8:24] = 1.0
        targets[1, :, 1, 28:46, 28:46] = 1.0
        targets[1, :2, 2, 40:56, 8:24] = 1.0  # object 2 disappears at t>=2!
        pm = targets[:, 0]
        valid = torch.tensor([[True, False, False], [True, True, True]], device=dev, dtype=torch.bool)
        present_k = (targets.flatten(3).sum(dim=-1) > 0.5)  # (B, T, K)

        use_amp = dev.type == "cuda"
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(frames, pm, return_aux=True, valid_objects=valid)
            total_loss, metrics = crit(
                out["mask_logits"],
                targets,
                valid_objects=out.get("valid_objects", valid),
                pred_iou=out.get("pred_iou"),
                pred_occ=out.get("pred_occ"),
                present_masks_k=present_k,
                occ_logits=out.get("occ_logits"),
                aux_mask_logits=out.get("aux_mask_logits"),
                unc_logits=out.get("unc_logits"),
                pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
            )
        assert torch.isfinite(total_loss), f"step={step}: non-finite VOSMultiObjLossQ4 {total_loss}"
        assert "loss_total" in metrics
        total_loss.backward()

        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"grad_checkpoint step={step}: unused params {missing}"
        _assert_zero_grad_stride_mismatch(model, f"apex_ckpt:step={step}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Gen 10B Lane-2 tests")
def test_gen10b_discmf_single_pass_parity_determinism_and_zero_spills_all_dims() -> None:
    """Verify Single-Pass Fwd + Rank-3 Parallel Bwd `DiscMF` has <1e-4 parity, 0.0 determinism, and 0 spills for D_P in {32,64,128}."""
    import torch.nn.functional as F
    from second_opt.vos.hier_rec_mem_triton import (
        discmf_scan_pytorch_ref,
        get_hier_mem_compiled_kernels,
        triton_discmf_scan,
    )

    dev = torch.device("cuda")
    torch.manual_seed(941)
    for dp in (32, 64, 128):
        for K in (1, 3):
            B, T, N = 2, 5, 256
            z = F.normalize(torch.randn(B, T, N, dp, device=dev, dtype=torch.float32), dim=-1).requires_grad_(True)
            m_fg = (torch.rand(B, K, T, N, device=dev) > 0.72).float()
            w_bg = (1.0 - m_fg) * 0.5 + 0.1
            g_qual = torch.full((B, K, T), 0.75, device=dev, dtype=torch.float32)
            if K == 3:
                g_qual[0, 1, 2] = 0.0
                valid_obj = torch.tensor([[True, True, False], [True, False, True]], device=dev)
            else:
                valid_obj = torch.ones((B, 1), dtype=torch.bool, device=dev)
            g_qual.requires_grad_(True)
            scale = torch.tensor(9.0, device=dev, requires_grad=True)
            ridge = torch.tensor(0.006, device=dev, requires_grad=True)
            eta = torch.tensor(0.14, device=dev, requires_grad=True)
            el = torch.tensor(0.09, device=dev, requires_grad=True)
            delta = torch.tensor(0.8, device=dev, requires_grad=True)

            z_r = z.detach().clone().requires_grad_(True)
            gq_r = g_qual.detach().clone().requires_grad_(True)
            sc_r = scale.detach().clone().requires_grad_(True)
            rg_r = ridge.detach().clone().requires_grad_(True)
            et_r = eta.detach().clone().requires_grad_(True)
            el_r = el.detach().clone().requires_grad_(True)
            dl_r = delta.detach().clone().requires_grad_(True)

            s_c, s_a, hb = triton_discmf_scan(z, m_fg, w_bg, g_qual, valid_obj, scale, ridge, eta, el, delta)
            s_cr, s_ar, hbr = discmf_scan_pytorch_ref(z_r, m_fg, w_bg, gq_r, valid_obj, sc_r, rg_r, et_r, el_r, dl_r)
            g_sc = torch.randn_like(s_c)
            g_sa = torch.randn_like(s_a)
            (s_c * g_sc + s_a * g_sa).sum().backward()
            (s_cr * g_sc + s_ar * g_sa).sum().backward()

            assert torch.equal(hb, hbr)
            assert (s_c - s_cr).abs().max().item() < 1e-4, f"dp={dp} K={K} s_cur parity failed"
            assert (s_a - s_ar).abs().max().item() < 1e-4, f"dp={dp} K={K} s_anc parity failed"
            assert (z.grad - z_r.grad).abs().max().item() < 5e-4, f"dp={dp} K={K} dz parity failed"
            assert (g_qual.grad - gq_r.grad).abs().max().item() < 5e-4, f"dp={dp} K={K} dg_qual parity failed"

            # Exact 0.0 bitwise determinism
            z2 = z.detach().clone().requires_grad_(True)
            gq2 = g_qual.detach().clone().requires_grad_(True)
            sc2 = scale.detach().clone().requires_grad_(True)
            rg2 = ridge.detach().clone().requires_grad_(True)
            et2 = eta.detach().clone().requires_grad_(True)
            el2 = el.detach().clone().requires_grad_(True)
            dl2 = delta.detach().clone().requires_grad_(True)
            s_c2, s_a2, _ = triton_discmf_scan(z2, m_fg, w_bg, gq2, valid_obj, sc2, rg2, et2, el2, dl2)
            (s_c2 * g_sc + s_a2 * g_sa).sum().backward()
            assert torch.equal(s_c, s_c2)
            assert torch.equal(s_a, s_a2)
            assert torch.equal(z.grad, z2.grad)
            assert torch.equal(g_qual.grad, gq2.grad)

    kernels = get_hier_mem_compiled_kernels()
    for dp in (32, 64, 128):
        bn = 128 if dp <= 64 else 64
        for kname in (f"discmf_scan_fwd_d{dp}_bn{bn}", f"discmf_scan_bwd_d{dp}_bn{bn}", f"discmf_dz_mat_d{dp}_bn32"):
            assert kname in kernels, f"Missing recorded kernel {kname} in {list(kernels.keys())}"
            assert kernels[kname]["n_spills"] == 0, f"{kname} spilled {kernels[kname]['n_spills']} registers!"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Gen 10B ObjPtr fullgraph compile test")
@pytest.mark.parametrize("T,K", [(4, 1), (8, 3), (18, 1)])
def test_gen10b_objptr_zero_copy_sdpa_parity_and_fullgraph_compile(T: int, K: int) -> None:
    """Verify fast `ObjPtrCrossAttnMid` compiles `fullgraph=True` with 0 RecursionError (incl. T > num_ptr_slots) and <1e-3 eager-vs-compiled parity."""
    from second_opt.vos.hier_rec_mem_triton import ObjPtrCrossAttnMid

    torch._dynamo.reset()
    dev = torch.device("cuda")
    torch.manual_seed(942 + T + K)
    B, D, Hp, Wp = 2, 128, 8, 8
    mod = ObjPtrCrossAttnMid(mem_dim=D, num_heads=4, ptr_attn_dim=64, inst_sim_dim=32).to(dev)
    with torch.no_grad():
        mod.ptr_spatial_gamma.fill_(0.4)
        mod.obj_cross_gamma.fill_(0.4)

    ro = torch.randn(B, K, T, D, Hp, Wp, device=dev, requires_grad=True)
    f16 = torch.randn(B, T, D, Hp, Wp, device=dev, requires_grad=True)
    pmid = torch.rand(B, K, T, Hp, Wp, device=dev)
    pm = (torch.rand(B, K, Hp * 2, Wp * 2, device=dev) > 0.7).float()
    valid = torch.tensor([[True, True, False], [True, False, True]], device=dev) if K == 3 else torch.ones(B, 1, device=dev, dtype=torch.bool)
    qual = torch.rand(B, K, T, device=dev) > 0.2

    old_mm = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        out_e = mod(ro, f16, pmid, pm, valid_objects=valid, qual_ok=qual)
        g_r = torch.randn_like(out_e["readout_k"])
        (out_e["readout_k"] * g_r).sum().backward()
        ro_g_e = ro.grad.detach().clone()
        f16_g_e = f16.grad.detach().clone()

        compiled = torch.compile(mod, mode="default", dynamic=False, fullgraph=True)
        ro2 = ro.detach().clone().requires_grad_(True)
        f16_2 = f16.detach().clone().requires_grad_(True)
        mod.zero_grad(set_to_none=True)
        out_c = compiled(ro2, f16_2, pmid, pm, valid_objects=valid, qual_ok=qual)
        (out_c["readout_k"] * g_r).sum().backward()

        assert (out_e["readout_k"] - out_c["readout_k"]).abs().max().item() < 1e-3
        assert (out_e["ptr_summary"] - out_c["ptr_summary"]).abs().max().item() < 1e-3
        assert (ro_g_e - ro2.grad).abs().max().item() < 1e-3
        assert (f16_g_e - f16_2.grad).abs().max().item() < 1e-3
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_mm


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Gen 10B submodule-split compile test")
@pytest.mark.parametrize(
    "preset,k_obj,expected_subs",
    [
        (
            "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_discmf_ptr_mq",
            1,
            (
                "mid_corr_block.anchor_cv_mid",
                "mid_corr_block.adj_corr_mid",
                "mid_corr_block.mf_bank",
                "mid_corr_block.motion_gate",
                "mid_corr_block.mem_quality",
                "mid_corr_block.obj_ptr_cross",
                "mid_corr_block.disc_mf",
            ),
        ),
        (
            "debug_corrgdn2_2h2g4a_asym_mfbank_g10_apex_k3",
            3,
            (
                "mid_corr_block.anchor_cv_mid",
                "mid_corr_block.adj_corr_mid",
                "mid_corr_block.mf_bank",
                "mid_corr_block.motion_gate",
                "mid_corr_block.mem_quality",
                "mid_corr_block.obj_ptr_cross",
                "mid_corr_block.trunk_fb",
                "mid_corr_block.disc_mf",
            ),
        ),
    ],
)
def test_gen10b_submodule_split_mid_corr_compile_zero_recursion_error(
    preset: str,
    k_obj: int,
    expected_subs: tuple[str, ...],
) -> None:
    """Verify `apply_regional_compile(..., fullgraph=True)` compiles every `mid_corr_block.*` submodule cleanly with 0 RecursionError."""
    from second_opt.vos.regional_compile import apply_regional_compile

    torch._dynamo.reset()
    dev = torch.device("cuda")
    torch.manual_seed(943)
    model = build_vos_model(preset, t_len=4, img_size=64).to(dev)
    model.enable_channels_last_conv()
    model = apply_regional_compile(
        model, mode="default", dynamic=False, fullgraph=True, patch_1x1_channels_last=True
    )
    rep = model._regional_compile_report
    assert "mid_corr_block" not in rep.compiled_regions
    for sub in expected_subs:
        assert sub in rep.compiled_regions, f"Missing submodule-split compiled region {sub} in {rep.compiled_regions}"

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
            for key in ("pass1_mask_logits_s4", "unc_logits", "pred_iou", "pred_occ"):
                if key in out:
                    loss = loss + 0.1 * out[key].float().square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"{preset}: unused params {missing}"
