"""End-to-end `train_vos.py` lifecycle & 1-call `walnut` drop-in verification suite.

Run on GB300 GPU 1 via:
    source /home/catid/video_model/gb300_speedup_lab/infra/env.sh
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
        "$GB300_PYTHON" -m pytest -v /home/catid/video_model/gb300_speedup_lab/tests/test_walnut_dropin.py
"""

from __future__ import annotations

import gc
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.walnut_dropin import (
    DEFAULT_TRAIN_MANIFEST,
    DEFAULT_VAL_MANIFEST,
    PRE_OPT_MUTATING_FEATURES,
    WALNUT_PRESETS,
    apply_walnut_pre_opt_stack,
    apply_walnut_speedup_stack,
    build_walnut_training_stack,
    dynamo_compile_count,
    ema_or_swa_eval_context,
    evaluate_val_batches_eager,
    load_stratified_val_batches,
    reset_nvfp4_amax_rings,
    resize_vos_batch_hw,
    resolve_preset_features,
    run_full_lifecycle_verification,
    set_cooldown_bf16,
)
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import apply_annealed_loss_scalars, run_train_step

CUDA_AVAILABLE = torch.cuda.is_available()
HAS_STAGED_DATA = Path(DEFAULT_TRAIN_MANIFEST).is_file() and Path(DEFAULT_VAL_MANIFEST).is_file()

requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA GB300 GPU 1")
requires_staged_data = pytest.mark.skipif(
    not (CUDA_AVAILABLE and HAS_STAGED_DATA),
    reason="Requires CUDA GB300 + staged /dev/shm/gb300_vos/manifests/*.json",
)


# =============================================================================
# 1. CPU Unit Tests (Presets, Safety Guards, Uniform EMA/SWA Context)
# =============================================================================


def test_presets_resolve_and_validate() -> None:
    legacy = ("baseline", "s6_lossless", "s6_lossless_k1", "s6_lossless_swa", "s6_rmsnorm2d", "a2_nvfp4", "a5_tier2_swa")
    gen7_s9 = (
        "s9_lossless",
        "s9_lossless_no_cg",
        "s9_lossless_swa",
        "s9_asymkv_champ",
        "s9_sprint_2h2g4a",
        "s9_sprint_2h4g2a",
        "s9_sprint_champ",
        "a12_sprint_ps4x_swa",
        "a12b_sprint_ps4x_swa",
        "s9_ult2_nvfp4_cudnn_fp8",
        "s9_ult2_nvfp4_cudnn_fp8_swa",
    )
    gen7_s10 = (
        "s10_lossless",
        "s10_lossless_no_cg",
        "s10_lossless_swa",
        "s10_ult3_nvfp4_dense_asymkv",
        "s10_ult3_nvfp4_dense_asymkv_swa",
        "s10_ult5_nvfp4_dense_asymkv_t16",
        "s10_ult5_nvfp4_dense_asymkv_t16_swa",
    )
    gen8b_s14 = (
        "s14_lossless",
        "s14_q1_ult3",
        "s14_q1_ult5_t16",
        "gen8b_ddp_l2_nocg",
        "gen8b_ddp_q1_nocg",
    )
    for name in legacy + gen7_s9 + gen7_s10 + gen8b_s14:
        assert name in WALNUT_PRESETS
        feats = resolve_preset_features(preset=name)
        assert isinstance(feats, list)
    assert resolve_preset_features("baseline") == []
    assert "opt_wave2" in resolve_preset_features("s6_lossless")
    assert "nvfp4_mlp" in resolve_preset_features("a2_nvfp4")
    assert "late_tail_swa" in resolve_preset_features("a5_tier2_swa")

    # Gen 7 Law #1: ALL S9 / S10 / A12 production presets MUST preserve original GroupNorm via `fused_gn_gelu`
    # and NEVER include `rmsnorm2d_stem_decoder`!
    for name in gen7_s9 + gen7_s10:
        feats = resolve_preset_features(preset=name)
        assert "fused_gn_gelu" in feats, f"{name} must include fused_gn_gelu"
        assert "rmsnorm2d_stem_decoder" not in feats, f"{name} must NEVER include rmsnorm2d_stem_decoder"
        assert "hyena_wave3" in feats and "vos_loss_wave3" in feats
        if name not in ("s9_lossless_no_cg", "s10_lossless_no_cg"):
            assert "trunk_cudagraph" in feats
        else:
            assert "trunk_cudagraph" not in feats

    # Gen 7 Wave-5 S10 invariants: `stem_decoder_wave5` + `opt_wave3_syrk_ns` + ZERO parameter-mutating features!
    for name in gen7_s10:
        feats = resolve_preset_features(preset=name)
        assert "stem_decoder_wave5" in feats, f"{name} must include stem_decoder_wave5"
        assert "opt_wave3_syrk_ns" in feats, f"{name} must include opt_wave3_syrk_ns"
        assert not (set(feats) & PRE_OPT_MUTATING_FEATURES), f"{name} must be a 1-line post-opt drop-in"

    for name in (
        "s10_ult3_nvfp4_dense_asymkv",
        "s10_ult3_nvfp4_dense_asymkv_swa",
        "s10_ult5_nvfp4_dense_asymkv_t16",
        "s10_ult5_nvfp4_dense_asymkv_t16_swa",
    ):
        feats = resolve_preset_features(preset=name)
        assert {
            "asymkv_fused_mxfp8",
            "nvfp4_mlp",
            "nvfp4_fused_rmsnorm",
            "cudnn_fp8_sdpa",
            "fused_gn_gelu",
            "stem_decoder_wave5",
            "opt_wave3_syrk_ns",
            "trunk_cudagraph",
        }.issubset(feats)
        if name.endswith("_swa"):
            assert "late_tail_swa" in feats
        else:
            assert "batched_sharded_ema" in feats and "ema_k4" in feats

    assert "asymkv_fused_mxfp8" in resolve_preset_features("s9_asymkv_champ")
    assert "preset_sprint_2h2g4a" in resolve_preset_features("s9_sprint_2h2g4a")
    assert "preset_sprint_2h4g2a" in resolve_preset_features("s9_sprint_2h4g2a")
    assert resolve_preset_features("s9_sprint_champ") == resolve_preset_features("s9_sprint_2h4g2a")
    assert "pixelshuffle4x" in resolve_preset_features("a12_sprint_ps4x_swa")
    assert "late_tail_swa" in resolve_preset_features("a12b_sprint_ps4x_swa")
    ult2_feats = resolve_preset_features("s9_ult2_nvfp4_cudnn_fp8")
    assert {"preset_sprint_2h4g2a", "sprint_vos", "nvfp4_mlp", "nvfp4_fused_rmsnorm", "cudnn_fp8_sdpa", "fused_gn_gelu", "trunk_cudagraph"}.issubset(ult2_feats)
    assert "late_tail_swa" in resolve_preset_features("s9_ult2_nvfp4_cudnn_fp8_swa")

    # 1-line post-optimizer drop-ins MUST have zero parameter-mutating features
    for name in ("s9_lossless", "s9_lossless_no_cg", "s9_lossless_swa", "s9_asymkv_champ", "s6_lossless") + gen7_s10 + gen8b_s14:
        assert not (set(resolve_preset_features(name)) & PRE_OPT_MUTATING_FEATURES)

    # Gen 8B (`s14_*` & `gen8b_ddp_*_nocg`) invariants:
    # - ALL 5 are 1-line post-optimizer drop-ins with ZERO `RMSNorm2D`, `100%` original `GroupNorm`,
    #   full `S11 + Q2 + Q3 + Q4 (0-CG) + PS4x-W8 + PtrBank-W8 + OptW3/W4`!
    # - `gen8b_ddp_*_nocg` MUST have ZERO TrunkCUDAGraphs (`trunk_cudagraph` absent); `s14_*` MUST include it!
    for name in gen8b_s14:
        feats = resolve_preset_features(preset=name)
        assert "rmsnorm2d_stem_decoder" not in feats, f"{name} must NEVER include rmsnorm2d_stem_decoder"
        assert {
            "fused_gn_gelu",
            "stem_decoder_wave5",
            "ps4x_sobel_wave8",
            "gdn2_core_wave6",
            "mfbank_corr_q2_wave7",
            "ptr_distractor_mfbank_wave8",
            "hyena_q3_wave7",
            "vos_loss_q4_wave7",
            "opt_wave3_syrk_ns",
            "opt_wave4_okls_tma_syrk",
            "batched_sharded_ema",
            "ema_k4",
        }.issubset(feats), f"{name} missing core Gen 8B features"
        assert "vos_loss_wave3" not in feats, f"{name} uses Q4 eager loss, not vos_loss_wave3"
        if name.startswith("gen8b_ddp_"):
            assert "trunk_cudagraph" not in feats, f"{name} must NOT enable trunk_cudagraph on 8-GPU DDP"
        else:
            assert "trunk_cudagraph" in feats, f"{name} must enable trunk_cudagraph"

    for name in ("s14_lossless", "gen8b_ddp_l2_nocg"):
        feats = resolve_preset_features(preset=name)
        assert "wave7_l2_crossblock" in feats
        assert "wave7_q1_nvfp4_qkv" not in feats
        assert "nvfp4_mlp" not in feats and "nvfp4_mlp_m10k" not in feats
        assert "asymkv_fused_mxfp8" not in feats

    for name in ("s14_q1_ult3", "s14_q1_ult5_t16", "gen8b_ddp_q1_nocg"):
        feats = resolve_preset_features(preset=name)
        assert {
            "asymkv_fused_mxfp8",
            "nvfp4_mlp",
            "nvfp4_fused_rmsnorm",
            "nvfp4_fused_relu2_wave6",
            "cudnn_fp8_sdpa",
            "wave7_q1_nvfp4_qkv",
        }.issubset(feats)
        assert "wave7_l2_crossblock" not in feats

    with pytest.raises(ValueError, match="Unknown walnut preset"):
        resolve_preset_features(preset="nonexistent_preset")
    with pytest.raises(ValueError, match="fused_gn_gelu"):
        resolve_preset_features(preset="s9_lossless", features=["rmsnorm2d_stem_decoder"])
    with pytest.raises(ValueError, match="stem_decoder_wave5"):
        resolve_preset_features(preset="s10_lossless", features=["rmsnorm2d_stem_decoder"])
    with pytest.raises(ValueError, match="stem_decoder_wave5"):
        resolve_preset_features(preset=None, features=["stem_decoder_wave5", "rmsnorm2d_stem_decoder"])
    with pytest.raises(ValueError, match="ps4x_sobel_wave8"):
        resolve_preset_features(preset=None, features=["ps4x_sobel_wave8", "rmsnorm2d_stem_decoder"])
    with pytest.raises(ValueError, match="wave7_l2_crossblock"):
        resolve_preset_features(preset="s14_lossless", features=["wave7_q1_nvfp4_qkv"])
    with pytest.raises(ValueError, match="vos_loss_q4_wave7"):
        resolve_preset_features(preset="s14_lossless", features=["vos_loss_wave3"])
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_preset_features(preset="s9_sprint_2h2g4a", features=["preset_sprint_2h4g2a"])


def test_s10_nvfp4_min_m_cg_capacity_and_6c29c46_flush() -> None:
    """CPU unit test for S10/ult3/ult5 auto-config helpers + `6c29c46` `pre/post_aux_conv_opt` curvature flush."""
    from types import SimpleNamespace

    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
        _flush_optimizer_curvature_on_precision_switch,
        _resolve_cg_capacities,
        _resolve_nvfp4_min_m,
    )

    # NVFP4 min_m defaults: 10000 for SPRINT, AsymKV, or nvfp4_mlp_m10k/Q1; 20000 for legacy a2_nvfp4
    assert _resolve_nvfp4_min_m(resolve_preset_features("s10_ult3_nvfp4_dense_asymkv"), None) == 10000
    assert _resolve_nvfp4_min_m(resolve_preset_features("s10_ult5_nvfp4_dense_asymkv_t16"), None) == 10000
    assert _resolve_nvfp4_min_m(resolve_preset_features("s14_q1_ult3"), None) == 10000
    assert _resolve_nvfp4_min_m(resolve_preset_features("s14_q1_ult5_t16"), None) == 10000
    assert _resolve_nvfp4_min_m(resolve_preset_features("gen8b_ddp_q1_nocg"), None) == 10000
    assert _resolve_nvfp4_min_m(resolve_preset_features("s9_ult2_nvfp4_cudnn_fp8"), None) == 10000
    assert _resolve_nvfp4_min_m(resolve_preset_features("a2_nvfp4"), None) == 20000
    assert _resolve_nvfp4_min_m(resolve_preset_features("s10_ult3_nvfp4_dense_asymkv"), 12345) == 12345

    # CG capacity defaults: (2, 4) for T=16 interleave presets or t_len>=16, (1, 2) for T=8 presets
    assert _resolve_cg_capacities("s10_ult5_nvfp4_dense_asymkv_t16", None, None) == (2, 4)
    assert _resolve_cg_capacities("s10_ult5_nvfp4_dense_asymkv_t16_swa", None, None) == (2, 4)
    assert _resolve_cg_capacities("s14_q1_ult5_t16", None, None) == (2, 4)
    assert _resolve_cg_capacities("s14_q1_ult3", None, None, t_len=16) == (2, 4)
    assert _resolve_cg_capacities("s14_lossless", None, None) == (1, 2)
    assert _resolve_cg_capacities("s10_ult3_nvfp4_dense_asymkv", None, None, t_len=16) == (2, 4)
    assert _resolve_cg_capacities("s10_ult3_nvfp4_dense_asymkv", None, None, t_len=8) == (1, 2)
    assert _resolve_cg_capacities("s10_lossless", None, None) == (1, 2)
    assert _resolve_cg_capacities("s10_lossless", 3, 6) == (3, 6)

    # `6c29c46` regression: `_flush_optimizer_curvature_on_precision_switch` must traverse split
    # `pre_aux_conv_opt` / `post_aux_conv_opt` + `attn_opt` / `mlp_opt` / `sub_optimizers` without double-counting!
    hits: list[str] = []

    class _MockOpt:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def on_precision_switch(self) -> int:
            hits.append(self.tag)
            return 1

    attn = _MockOpt("attn")
    mlp = _MockOpt("mlp")
    pre_conv = _MockOpt("pre_aux_conv")
    post_conv = _MockOpt("post_aux_conv")
    fake_hybrid = SimpleNamespace(
        matrix_opt=SimpleNamespace(attn_opt=attn, mlp_opt=mlp, sub_optimizers=[attn, mlp]),
        aux_opt=SimpleNamespace(
            pre_aux_conv_opt=pre_conv,
            post_aux_conv_opt=post_conv,
            sub_optimizers=[pre_conv, post_conv],
        ),
    )
    refreshed = _flush_optimizer_curvature_on_precision_switch(fake_hybrid)
    assert refreshed == 4
    assert set(hits) == {"attn", "mlp", "pre_aux_conv", "post_aux_conv"}


def test_reset_nvfp4_amax_rings_and_native_1716a62_qkv_cooldown() -> None:
    """CPU unit test verifying `reset_nvfp4_amax_rings` & `set_cooldown_bf16` handle BOTH lab Wave-6A/7A
    and native `1716a62` NVFP4 MLP + QKV+O rings/flags with zero double-counting, and clear
    `second_opt.vos.nvfp4_mlp._RING_SEEDED_MASK` on `False -> True` re-enable (`#474` Bug 1 regression).
    """
    from second_opt.vos.nvfp4_mlp import (
        _RING_SEEDED_MASK as NATIVE_RING_SEEDED_MASK,
        _ring_key as native_ring_key,
    )

    class _MockNativeBlk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._nvfp4_enabled = True
            self._nvfp4_active = True
            self._nvfp4_qkv_enabled = True
            self._nvfp4_qkv_active = True
            self.register_buffer("_nvfp4_amax_ring", torch.ones(8, 6, dtype=torch.int32), persistent=False)
            self.register_buffer("_nvfp4_qkv_amax_ring", torch.ones(16, 6, dtype=torch.int32), persistent=False)

    class _MockLabBlk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("_nvfp4_wave6_amax_ring", torch.ones(8, 6, dtype=torch.int32), persistent=False)
            self.register_buffer("_wave7_qkv_amax_ring", torch.ones(16, 6, dtype=torch.int32), persistent=False)

    root = nn.Module()
    root.native_blk = _MockNativeBlk()
    root.lab_blk = _MockLabBlk()

    mlp_k = native_ring_key(root.native_blk._nvfp4_amax_ring)
    qkv_k = native_ring_key(root.native_blk._nvfp4_qkv_amax_ring)
    NATIVE_RING_SEEDED_MASK[mlp_k] = 0x3F
    NATIVE_RING_SEEDED_MASK[qkv_k] = 0xFFFF

    res = reset_nvfp4_amax_rings(root)
    assert res == {"mlp_rings_reset": 2, "qkv_rings_reset": 2, "total": 4}
    assert int(root.native_blk._nvfp4_amax_ring.abs().sum().item()) == 0
    assert int(root.native_blk._nvfp4_qkv_amax_ring.abs().sum().item()) == 0
    assert int(root.lab_blk._nvfp4_wave6_amax_ring.abs().sum().item()) == 0
    assert int(root.lab_blk._wave7_qkv_amax_ring.abs().sum().item()) == 0
    assert mlp_k not in NATIVE_RING_SEEDED_MASK
    assert qkv_k not in NATIVE_RING_SEEDED_MASK

    cd_off = set_cooldown_bf16(root, enabled=False, flush_okls=False)
    assert cd_off["nvfp4_toggled"] == 1
    assert cd_off["nvfp4_qkv_toggled"] == 1
    assert root.native_blk._nvfp4_active is False
    assert root.native_blk._nvfp4_qkv_active is False

    # Re-enabling (`False -> True`) must restore active flags, zero native rings, AND clear native `_RING_SEEDED_MASK`!
    root.native_blk._nvfp4_amax_ring.fill_(7)
    root.native_blk._nvfp4_qkv_amax_ring.fill_(9)
    NATIVE_RING_SEEDED_MASK[mlp_k] = 0x3F
    NATIVE_RING_SEEDED_MASK[qkv_k] = 0xFFFF
    cd_on = set_cooldown_bf16(root, enabled=True, flush_okls=False)
    assert cd_on["nvfp4_toggled"] == 1
    assert cd_on["nvfp4_qkv_toggled"] == 1
    assert root.native_blk._nvfp4_active is True
    assert root.native_blk._nvfp4_qkv_active is True
    assert int(root.native_blk._nvfp4_amax_ring.abs().sum().item()) == 0
    assert int(root.native_blk._nvfp4_qkv_amax_ring.abs().sum().item()) == 0
    assert mlp_k not in NATIVE_RING_SEEDED_MASK
    assert qkv_k not in NATIVE_RING_SEEDED_MASK

    # `#474` Bug 2 regression: `apply_walnut_pre_opt_stack` must dispatch `fa3d_fused_fp8_sdpa` (not silently drop it!)
    tiny = nn.Sequential(nn.Linear(8, 8))
    pre_meta = apply_walnut_pre_opt_stack(
        tiny, preset=None, features=["fa3d_fused_fp8_sdpa"], fp8_enabled=False
    )
    assert "fa3d_fused_fp8_sdpa" in pre_meta["applied_pre_opt"]
    assert "fa3d_fused_fp8_sdpa" in pre_meta


def test_guard_blocks_pre_opt_mutation_after_optimizer_created() -> None:
    tiny = nn.Sequential(nn.Linear(8, 8))
    opt = torch.optim.SGD(tiny.parameters(), lr=1e-2)
    for bad_preset in ("a2_nvfp4", "s9_sprint_2h2g4a", "s9_sprint_2h4g2a", "a12_sprint_ps4x_swa", "s9_ult2_nvfp4_cudnn_fp8"):
        with pytest.raises(ValueError, match="mutate nn.Parameters"):
            apply_walnut_speedup_stack(tiny, optimizer=opt, preset=bad_preset)
    for bad_feat in ("sprint_vos", "two_tap_decoder", "preset_sprint_2h2g4a", "preset_sprint_2h4g2a"):
        assert bad_feat in PRE_OPT_MUTATING_FEATURES
        with pytest.raises(ValueError, match="mutate nn.Parameters"):
            apply_walnut_speedup_stack(tiny, optimizer=opt, preset=None, features=[bad_feat])


def test_ema_or_swa_eval_context_handles_none_and_late_tail_swa() -> None:
    from gb300_speedup_lab.opt_ema.opt_wave2 import LateTailSWA

    with ema_or_swa_eval_context(None) as swapped:
        assert swapped is False

    m = nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        m.weight.fill_(1.0)
    swa = LateTailSWA(m, start_step=2, dtype=torch.float32, use_stochastic_rounding=False)
    assert swa.update(1) is False
    with ema_or_swa_eval_context(swa) as swapped:
        assert swapped is False

    assert swa.update(2) is True
    with torch.no_grad():
        m.weight.fill_(3.0)
    assert swa.update(3) is True  # SWA mean = 2.0, live = 3.0

    with ema_or_swa_eval_context(swa) as swapped:
        assert swapped is True
        assert torch.allclose(m.weight, torch.full_like(m.weight, 2.0))
    # Bit-exact live restore on exit
    assert torch.equal(m.weight, torch.full_like(m.weight, 3.0))


def test_run_train_step_keeps_sprint_cudnn_fp8_context_across_backward() -> None:
    """Regression test (`#263`): `run_train_step` MUST keep `sprint_cudnn_fp8_context()` active across
    BOTH `forward` AND `loss.backward()` so `grad_checkpoint=True` recomputation sees the exact same
    `_fa3d_sparse_post_qkv` dispatch as forward, then restore originals cleanly on exit.
    """
    from types import SimpleNamespace

    from torch.utils.checkpoint import checkpoint as grad_ckpt

    from gb300_speedup_lab.compile_stem import sprint_vos as _sv_mod
    from gb300_speedup_lab.compile_stem import trunk_cudagraph as _tcg_mod
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
        WalnutStackHandle,
        _fa3d_sparse_post_qkv_with_sdpa_override,
    )

    orig_sv = _sv_mod._fa3d_sparse_post_qkv
    orig_cg = _tcg_mod._fa3d_sparse_post_qkv
    seen: list[tuple[str, bool, bool]] = []

    class _CkptProbeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4, 4))

        def _blk(self, x: torch.Tensor) -> torch.Tensor:
            phase = "recompute" if len(seen) > 0 else "forward"
            seen.append(
                (
                    phase,
                    _sv_mod._fa3d_sparse_post_qkv is _fa3d_sparse_post_qkv_with_sdpa_override,
                    _tcg_mod._fa3d_sparse_post_qkv is _fa3d_sparse_post_qkv_with_sdpa_override,
                )
            )
            return x @ self.w

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, *, return_aux: bool = True) -> dict[str, torch.Tensor]:
            y = grad_ckpt(self._blk, frames, use_reentrant=False)
            return {"mask_logits": y}

    class _DummyCrit(nn.Module):
        def forward(self, mask_logits: torch.Tensor, target_masks: torch.Tensor, **_kw: object) -> tuple[torch.Tensor, dict[str, float]]:
            return (mask_logits - target_masks).square().mean(), {}

    m = _CkptProbeModel()
    opt = torch.optim.SGD(m.parameters(), lr=1e-2)
    for g in opt.param_groups:
        g["base_lr"] = float(g["lr"])
    handle = WalnutStackHandle(
        model=m,
        raw_model=m,
        criterion=_DummyCrit(),
        optimizer=opt,
        features=["sprint_vos", "cudnn_fp8_sdpa"],
    )
    x = torch.randn(2, 4, requires_grad=True)
    batch = SimpleNamespace(
        frames=x,
        prompt_mask=torch.zeros(2, 4),
        target_masks=torch.zeros(2, 4),
        valid_frame_mask=None,
        ignore_pixel_mask=None,
        sample_weights=None,
    )
    lv = run_train_step(handle, batch, step=1, lr_scale=1.0)
    assert math.isfinite(lv)
    # Must have executed BOTH forward AND checkpoint backward recomputation under the active bridge!
    assert seen == [("forward", True, True), ("recompute", True, True)]
    # And MUST restore both module globals cleanly immediately upon exit!
    assert _sv_mod._fa3d_sparse_post_qkv is orig_sv
    assert _tcg_mod._fa3d_sparse_post_qkv is orig_cg


# =============================================================================
# 2. GB300 Real-Data Full `train_vos.py` Lifecycle Verification
# =============================================================================


@requires_staged_data
def test_s6_lossless_full_lifecycle_real_data() -> None:
    """Verify full S6 lossless lifecycle on real `/dev/shm/gb300_vos` clips:
    384^2 -> 512^2 ProgRes, annealed scalars, variable-aspect eval_eager_guard (0 cache growth,
    0 eval/post-val recompiles), Step-90% BF16 cooldown (0 recompiles), and ShardedEMA swap_in restore.
    """
    torch.cuda.empty_cache()
    gc.collect()

    rep = run_full_lifecycle_verification(
        preset="s6_lossless",
        batch_size=4,
        stage1_steps=4,
        stage2_pre_eval_steps=4,
        stage2_post_eval_steps=2,
        cooldown_steps=3,
        seed=42,
    )
    assert rep["all_finite"] is True
    assert rep["stage1_steady_recompiles"] == 0
    assert rep["stage2_steady_recompiles"] == 0
    assert rep["val_cache_delta"] == 0
    assert rep["val_eval_recompiles"] == 0
    assert rep["post_val_recompiles"] == 0
    assert rep["cooldown_info"]["fp8_toggled"] == 48
    assert rep["cooldown_recompiles"] == 0
    assert rep["ema_changed_weights"] is True
    assert rep["ema_max_restore_diff"] == 0.0
    assert rep["ema_val_cache_delta"] == 0
    assert 0.0 <= rep["val_jf"] <= 1.0


@requires_staged_data
def test_a2_nvfp4_cooldown_and_zero_recompiles_real_data() -> None:
    """Verify A2 (`S6 + RMSNorm2D + NVFP4 blocks[0..6]`) activates NVFP4 at 512^2 (M=32800 >= 20000),
    toggles BOTH MXFP8 (48 layers) & NVFP4 (7 blocks) to pure BF16 with ZERO Dynamo recompiles,
    and executes variable-aspect eval_eager_guard cleanly.
    """
    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import NVFP4ReLU2MLP
    from second_opt.vos.fp8_linear import FP8Linear

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")

    batches_512 = _build_real_batches(
        DEFAULT_TRAIN_MANIFEST, n_batches=2, batch_size=4, img_size=512, device=dev, seed=7
    )
    val_512, val_ds_names, _ = load_stratified_val_batches(
        DEFAULT_VAL_MANIFEST, n_batches=2, batch_size=4, device=dev
    )
    var_val = [val_512[0], resize_vos_batch_hw(val_512[1], 384, 512)]

    handle = build_walnut_training_stack(
        preset="a2_nvfp4",
        img_size=512,
        t_len=8,
        device=dev,
        seed=42,
        ema_mode="late_tail_swa",
        swa_start_step=5,
    )

    nvfp4_mods = [m for m in handle.raw_model.modules() if isinstance(m, NVFP4ReLU2MLP)]
    assert len(nvfp4_mods) == 7
    assert all(m.nvfp4_active for m in nvfp4_mods)

    # Steps 1..4 in NVFP4 + MXFP8 (SWA still lazy -> 0 B shadows!)
    for s in range(1, 5):
        sc = apply_annealed_loss_scalars(handle.criterion, float(s) / 10.0)
        lv = run_train_step(
            handle, batches_512[s % len(batches_512)], step=s, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"]
        )
        assert math.isfinite(lv)
    assert handle.ema.shadows is None  # Lazy LateTailSWA allocates 0 B before start_step!

    c_before_eval = dynamo_compile_count()
    v_res = evaluate_val_batches_eager(handle, var_val, val_ds_names, check_cache_zero_growth=True)
    assert v_res["cache_delta"] == 0
    assert v_res["eval_recompiles"] == 0
    assert dynamo_compile_count() == c_before_eval

    # Cooldown: toggle BOTH FP8 & NVFP4 -> BF16 cleanly with ZERO recompiles!
    c_before_cd = dynamo_compile_count()
    cd = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
    assert cd["fp8_toggled"] == 48
    assert cd["nvfp4_toggled"] == 7
    assert all(not m.nvfp4_active for m in nvfp4_mods)
    assert all(not m.fp8_enabled for m in handle.raw_model.modules() if isinstance(m, FP8Linear))

    # Steps 5..7 in pure BF16 + LateTailSWA active!
    for s in range(5, 8):
        sc = apply_annealed_loss_scalars(handle.criterion, 0.90 + 0.03 * (s - 5))
        lv = run_train_step(
            handle, batches_512[s % len(batches_512)], step=s, lr_scale=0.3, corr_aux_weight=sc["corr_aux_weight"]
        )
        assert math.isfinite(lv)
    assert dynamo_compile_count() == c_before_cd
    assert handle.ema.is_active is True
    assert handle.ema.n_avg == 3

    # Verify bit-exact live weight restore after LateTailSWA swap_in -> eval -> swap_out
    live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
    swa_v = evaluate_val_batches_eager(
        handle, val_512[:1], val_ds_names, use_ema_or_swa=True, check_cache_zero_growth=True
    )
    assert swa_v["swapped_ema_or_swa"] is True
    assert swa_v["cache_delta"] == 0
    for p, orig in zip(handle.raw_model.parameters(), live_snap):
        assert torch.equal(p.detach(), orig)


@requires_staged_data
def test_one_call_dropin_on_existing_train_vos_objects() -> None:
    """Verify literal 1-line `apply_walnut_speedup_stack(...)` on vanilla `train_vos.py`-style objects."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import (
        GPUZClip,
        PowerModelEMA,
        create_vos_optimizer,
        parse_power_ema_sigmas,
    )

    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches
    from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import GEN6C_OPT_KWARGS

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")

    # Vanilla `train_vos.py` setup
    raw_model = build_vos_model(
        "corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="triton", fov_norm_rope=True
    ).to(dev)
    convert_vos_trunk_to_fp8(
        raw_model,
        FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn", fp8_eval=False),
    )
    partition = partition_vos_model(raw_model)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    raw_model.enable_channels_last_conv()
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.0009,
        weight_decay=0.015,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(GEN6C_OPT_KWARGS),
    )
    criterion = VOSLoss(loss_version="v2", aux_weight=0.35, lovasz_weight=0.45, corr_aux_weight=0.10)
    zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
    ema = PowerModelEMA(raw_model, parse_power_ema_sigmas("0.025,0.060,0.105"), update_every=1)

    orig_param_ids = [id(p) for p in raw_model.parameters()]

    # Single-call drop-in upgrade to S6 full lossless!
    handle = apply_walnut_speedup_stack(
        raw_model,
        criterion=criterion,
        optimizer=optimizer,
        zclip=zclip,
        ema=ema,
        partition=partition,
        sharding=sharding,
        preset="s6_lossless",
    )
    assert [id(p) for p in handle.raw_model.parameters()] == orig_param_ids
    assert isinstance(handle.zclip, FusedGPUZClip)
    assert isinstance(handle.ema, ShardedPowerModelEMA)
    assert handle.ema.update_every == 4

    batches = _build_real_batches(
        DEFAULT_TRAIN_MANIFEST, n_batches=1, batch_size=4, img_size=512, device=dev, seed=11
    )
    for step in range(1, 4):
        lv = run_train_step(handle, batches[0], step=step, lr_scale=1.0)
        assert math.isfinite(lv)


@requires_cuda
def test_mock_8gpu_pipelined_bf16_allgather_dropin() -> None:
    """Verify 8-GPU `SplitPhaseShardingPlan` + `PipelinedHybridOptimizer` + `ShardedPowerModelEMA`
    + `opt_wave2` via `apply_walnut_speedup_stack(..., enable_pipelined_allgather=True)` on mock 8-rank setup.
    """
    from second_opt.distributed import build_sharding_plan
    from second_opt.model import MatrixParamSpec, ParameterPartition
    from second_opt.vos.train_vos import GPUZClip, create_vos_optimizer

    from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import (
        MockCollectiveAllGather,
        PipelinedHybridOptimizer,
        SplitPhaseShardingPlan,
    )

    torch.cuda.empty_cache()
    dev = torch.device("cuda")
    world_size = 8

    class _MiniHybridVOS(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "attn_q": nn.Linear(128, 128, bias=False),
                            "attn_o": nn.Linear(128, 128, bias=False),
                            "mlp_w1": nn.Linear(128, 256, bias=False),
                            "mlp_w2": nn.Linear(256, 128, bias=False),
                        }
                    )
                    for _ in range(4)
                ]
            )
            self.stem_conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
            self.norm = nn.LayerNorm(128)

    torch.manual_seed(123)
    base_state = _MiniHybridVOS().state_dict()
    mock_comm = MockCollectiveAllGather(world_size=world_size)

    handles = []
    for r in range(world_size):
        m = _MiniHybridVOS().to(dev)
        m.load_state_dict({k: v.to(dev) for k, v in base_state.items()})
        mat_specs = []
        emb_params = []
        norm_params = []
        for name, p in m.named_parameters():
            if name.startswith("blocks.") and p.ndim == 2 and min(p.shape) >= 128:
                parts = name.split(".")
                layer_idx = int(parts[1])
                role = parts[-2]
                mat_specs.append(MatrixParamSpec(name=name, param=p, layer_idx=layer_idx, role=role))
            elif p.ndim <= 1 or "norm" in name or name.endswith(".bias"):
                norm_params.append((name, p))
            else:
                emb_params.append((name, p))
        part = ParameterPartition(
            matrix_params=mat_specs,
            embedding_params=emb_params,
            norm_params=norm_params,
        )
        sharding = build_sharding_plan(part.matrix_params, rank=r, world_size=world_size)
        opt = create_vos_optimizer(
            name="hyb_norokls_normuon_v3",
            partition=part,
            sharding=sharding,
            lr=0.02,
            aux_lr=1e-3,
            weight_decay=0.01,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=True,
            kwargs={"mlp_lr": 0.01, "mlp_wd": 0.01, "sketch_seed": 42},
        )
        zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
        h = apply_walnut_speedup_stack(
            m,
            optimizer=opt,
            zclip=zclip,
            partition=part,
            sharding=sharding,
            preset=None,
            features=["dual_stream_cg_opt", "opt_wave2", "fused_zclip", "batched_sharded_ema", "ema_k4"],
            enable_pipelined_allgather=True,
            comm_dtype=torch.bfloat16,
            all_gather_op=mock_comm.make_rank_op(r),
            fp8_enabled=False,
            channels_last_2d=False,
        )
        assert isinstance(h.sharding, SplitPhaseShardingPlan)
        assert isinstance(h.optimizer, PipelinedHybridOptimizer)
        assert h.ema.is_sharded is True
        handles.append(h)

    # Inject identical deterministic gradients across all 8 ranks and run 2 SPMD lockstep steps
    gen = torch.Generator(device=dev).manual_seed(999)
    for step in range(1, 3):
        grads_step = [
            torch.randn(p.shape, device=dev, dtype=p.dtype, generator=gen) * 0.05
            for p in handles[0].raw_model.parameters()
        ]
        for h in handles:
            for p, g in zip(h.raw_model.parameters(), grads_step):
                p.grad = g.clone()
            h.zclip.clip(h.raw_model.parameters())

        # Phase 1: MLP step + BF16 MLP all_gather across all 8 ranks
        mlp_handles = []
        for h in handles:
            mlp_opt = h.optimizer.matrix_opt.mlp_opt
            mlp_opt.step()
            mlp_handles.append(
                h.sharding.sync_mlp_async(
                    comm_dtype=torch.bfloat16,
                    already_packed=bool(getattr(mlp_opt, "_last_step_packed_sendbuf", False)),
                )
            )

        # Phase 2: Attn step + BF16 Attn all_gather across all 8 ranks
        attn_handles = []
        for h in handles:
            attn_opt = h.optimizer.matrix_opt.attn_opt
            attn_opt.step()
            attn_handles.append(
                h.sharding.sync_attn_async(
                    comm_dtype=torch.bfloat16,
                    already_packed=bool(getattr(attn_opt, "_last_step_packed_sendbuf", False)),
                )
            )

        # Phase 3: aux_opt + MLP wait + ShardedEMA overlap + Attn wait
        for h, mh, ah in zip(handles, mlp_handles, attn_handles):
            if h.optimizer.aux_opt is not None:
                h.optimizer.aux_opt.step()
            mh.wait()
            h.ema.update(step)
            ah.wait()
        torch.cuda.synchronize(dev)

    # Exact 0-ULP BF16 bitwise parity across ALL 8 ranks (and 2.0x BF16 wire savings!)
    ref_params = list(handles[0].raw_model.parameters())
    for r in range(1, world_size):
        for p0, pr in zip(ref_params, handles[r].raw_model.parameters()):
            assert torch.equal(p0.detach().to(torch.bfloat16), pr.detach().to(torch.bfloat16))
    assert mock_comm.call_count >= 4  # 2 steps x (MLP + Attn split-phase all_gather!)


@requires_staged_data
def test_a5_tier2_swa_dropin_smoke_real_data() -> None:
    """Verify `a5_tier2_swa` (`preset_2h4g2a + rmsnorm2d + asymkv + pixelshuffle4x + nvfp4 + opt_wave2 + LateTailSWA`)
    runs finite 384^2 -> 512^2 + BF16 cooldown (0 recompiles) + LateTailSWA swap_in/out on real clips.
    """
    torch.cuda.empty_cache()
    gc.collect()

    rep = run_full_lifecycle_verification(
        preset="a5_tier2_swa",
        batch_size=4,
        stage1_steps=3,
        stage2_pre_eval_steps=3,
        stage2_post_eval_steps=2,
        cooldown_steps=3,
        swa_start_step=9,
        seed=42,
    )
    assert rep["all_finite"] is True
    assert rep["stage2_steady_recompiles"] == 0
    assert rep["val_cache_delta"] == 0
    assert rep["val_eval_recompiles"] == 0
    assert rep["post_val_recompiles"] == 0
    assert rep["cooldown_info"]["nvfp4_toggled"] == 7
    assert rep["cooldown_recompiles"] == 0
    assert rep["ema_changed_weights"] is True
    assert rep["ema_max_restore_diff"] == 0.0


@requires_staged_data
def test_one_call_s9_asymkv_champ_dropin_and_lifecycle_real_data() -> None:
    """Verify literal 1-line `apply_walnut_speedup_stack(..., preset='s9_asymkv_champ')` on vanilla
    `train_vos.py` objects:
      - 100% of `nn.Parameter` IDs & all 17 original `nn.GroupNorm` modules preserved in-place (`0` RMSNorm2D!),
      - `FusedAsymKVFlashAttention3D(min_hw=24)` active on `384^2`/`512^2` and dense `P0-K3` on `256^2`,
      - Stage-5 compile installs `regional_compile` + `FastVOSLossV2Wave3` + `TrunkCUDAGraph`,
      - `384^2 -> 512^2` ProgRes + variable-aspect `eval_eager_guard` (`0` cache delta, `0` eval/post-val
        recompiles, `0` extra CG captures) + Step-90% BF16 cooldown (`0` recompiles) + `0.0` EMA restore.
    """
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import (
        GPUZClip,
        PowerModelEMA,
        create_vos_optimizer,
        parse_power_ema_sigmas,
    )

    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches
    from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import (
        FusedAsymKVFlashAttention3D,
        FusedAsymKVHybridBlock,
    )
    from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import FastVOSLossV2Wave3
    from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import GEN6C_OPT_KWARGS

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")

    # Vanilla `train_vos.py` setup
    raw_model = build_vos_model(
        "corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="triton", fov_norm_rope=True
    ).to(dev)
    convert_vos_trunk_to_fp8(
        raw_model,
        FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn", fp8_eval=False),
    )
    partition = partition_vos_model(raw_model)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    raw_model.enable_channels_last_conv()
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.0009,
        weight_decay=0.015,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(GEN6C_OPT_KWARGS),
    )
    criterion = VOSLoss(
        loss_version="v2",
        bce_weight=1.0,
        focal_weight=2.0,
        dice_weight=1.0,
        occ_weight=0.5,
        prompt_recon_weight=0.05,
        aux_weight=0.35,
        lovasz_weight=0.45,
        boundary_tversky_weight=0.10,
        corr_aux_weight=0.10,
        occ_focal_gamma=1.5,
        occ_pos_weight=0.50,
        joint_empty_weight=0.15,
        empty_max_logit_weight=0.30,
    )
    zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
    ema = PowerModelEMA(raw_model, parse_power_ema_sigmas("0.025,0.060,0.105"), update_every=1)

    orig_param_ids = [id(p) for p in raw_model.parameters()]
    orig_gn_count = sum(1 for m in raw_model.modules() if isinstance(m, nn.GroupNorm))
    assert orig_gn_count == 17

    # Literal 1-call drop-in upgrade to Gen-7 S9-CG+AsymKV(min_hw=24) Champion!
    handle = apply_walnut_speedup_stack(
        raw_model,
        criterion=criterion,
        optimizer=optimizer,
        zclip=zclip,
        ema=ema,
        partition=partition,
        sharding=sharding,
        preset="s9_asymkv_champ",
    )
    try:
        # 1. Exact in-place parameter & GroupNorm preservation + all Wave-3/4 hooks installed
        assert [id(p) for p in handle.raw_model.parameters()] == orig_param_ids
        gns = [m for m in handle.raw_model.modules() if isinstance(m, nn.GroupNorm)]
        assert len(gns) == orig_gn_count
        assert all(getattr(m, "_fused_gn_patched", False) for m in gns)
        assert not any(type(m).__name__ == "RMSNorm2D" for m in handle.raw_model.modules())

        asym_mixers = [m for m in handle.raw_model.modules() if isinstance(m, FusedAsymKVFlashAttention3D)]
        asym_blocks = [m for m in handle.raw_model.modules() if isinstance(m, FusedAsymKVHybridBlock)]
        assert len(asym_mixers) == 4
        assert len(asym_blocks) == 4
        for mx in asym_mixers:
            assert int(getattr(mx, "_asymkv_min_hw", 0)) == 24
            assert mx._should_use_asym_kv((8, 16, 16), is_causal=None, attn_mask=None, external_kv=None) is False
            assert mx._should_use_asym_kv((8, 24, 24), is_causal=None, attn_mask=None, external_kv=None) is True
            assert mx._should_use_asym_kv((8, 32, 32), is_causal=None, attn_mask=None, external_kv=None) is True

        assert isinstance(handle.criterion, FastVOSLossV2Wave3)
        assert isinstance(handle.zclip, FusedGPUZClip)
        assert isinstance(handle.ema, ShardedPowerModelEMA)
        assert handle.ema.update_every == 4
        assert handle.trunk_cg_stats()["enabled"] is True

        # 2. Verify 256^2 (`Hp=Wp=16 < min_hw=24`) dense P0-K3 fwd+bwd path under eager guard (0 recompiles)
        train_512 = _build_real_batches(
            DEFAULT_TRAIN_MANIFEST, n_batches=2, batch_size=4, img_size=512, device=dev, seed=19
        )
        train_256 = resize_vos_batch_hw(train_512[0], 256, 256)
        train_384 = [resize_vos_batch_hw(b, 384, 384) for b in train_512]
        val_512, val_ds_names, _ = load_stratified_val_batches(
            DEFAULT_VAL_MANIFEST, n_batches=2, batch_size=4, device=dev
        )
        var_val = [val_512[0], resize_vos_batch_hw(val_512[1], 384, 512)]

        c_before_256 = dynamo_compile_count()
        with handle.eval_guard():
            handle.model.train()
            handle.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_256 = handle.model(train_256.frames, train_256.prompt_mask.contiguous(), return_aux=False)
                loss_256 = out_256["mask_logits"].float().square().mean()
            loss_256.backward()
            assert math.isfinite(float(loss_256.detach().item()))
            handle.optimizer.zero_grad(set_to_none=True)
        assert dynamo_compile_count() == c_before_256
        assert handle.trunk_cg_stats()["total_captures"] == 0

        # 3. Stage-1 (384^2) -> Stage-2 (512^2) ProgRes + variable-aspect eval + BF16 cooldown + EMA restore
        step = 0
        c_s1_lock = 0
        for i in range(3):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step - 1) / 10.0)
            lv = run_train_step(handle, train_384[i % len(train_384)], step=step, lr_scale=0.5, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
            if i == 1:
                c_s1_lock = dynamo_compile_count()
        assert dynamo_compile_count() - c_s1_lock == 0

        c_s2_lock = 0
        for i in range(3):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step - 1) / 10.0)
            lv = run_train_step(handle, train_512[i % len(train_512)], step=step, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
            if i == 1:
                c_s2_lock = dynamo_compile_count()
        assert dynamo_compile_count() - c_s2_lock == 0

        cg_before_val = int(handle.trunk_cg_stats()["total_captures"])
        v_res = evaluate_val_batches_eager(handle, var_val, val_ds_names, check_cache_zero_growth=True)
        assert v_res["cache_delta"] == 0
        assert v_res["eval_recompiles"] == 0
        assert int(handle.trunk_cg_stats()["total_captures"]) == cg_before_val

        # Step-90% BF16 cooldown -> 0 Dynamo recompiles + clean TrunkCUDAGraph stage switch
        c_before_cd = dynamo_compile_count()
        cd = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
        assert cd["fp8_toggled"] == 48
        for i in range(2):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, 0.90 + 0.04 * i)
            lv = run_train_step(handle, train_512[i % len(train_512)], step=step, lr_scale=0.25, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
        assert dynamo_compile_count() == c_before_cd

        cg_stats = handle.trunk_cg_stats()
        assert cg_stats["active_stages"] == 1
        assert cg_stats["total_stage_evictions"] >= 2  # 384^2 -> 512^2 FP8 -> 512^2 BF16!
        assert cg_stats["total_replays"] > 0

        # Bit-exact EMA swap_in -> eval -> swap_out restore
        live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
        ema_v = evaluate_val_batches_eager(
            handle, val_512[:1], val_ds_names, use_ema_or_swa=True, check_cache_zero_growth=True
        )
        assert ema_v["swapped_ema_or_swa"] is True
        assert ema_v["cache_delta"] == 0
        for p, orig in zip(handle.raw_model.parameters(), live_snap):
            assert torch.equal(p.detach(), orig)
    finally:
        handle.clear_trunk_graphs()


@requires_staged_data
def test_s9_sprint_2h4g2a_full_lifecycle_real_data() -> None:
    """Verify Gen-7 `s9_sprint_2h4g2a` (`corrgdn2_sprint_2h4g2a_2048_l8` + `SPRINT-VOS` + `fused_gn_gelu`
    + `TrunkCUDAGraph`, ZERO `RMSNorm2D`!) across 384^2 -> 512^2 -> variable-aspect eval ->
    SPRINT->Dense 20% cooldown -> Step-90% BF16 cooldown -> ShardedEMA bit-exact restore.
    """
    torch.cuda.empty_cache()
    gc.collect()

    rep = run_full_lifecycle_verification(
        preset="s9_sprint_2h4g2a",
        batch_size=4,
        stage1_steps=3,
        stage2_pre_eval_steps=3,
        stage2_post_eval_steps=2,
        sprint_dense_cooldown_steps=2,
        cooldown_steps=2,
        seed=42,
    )
    assert rep["model_preset"] == "corrgdn2_sprint_2h4g2a_2048_l8"
    assert rep["n_groupnorms"] == 17
    assert rep["all_finite"] is True
    assert rep["stage1_steady_recompiles"] == 0
    assert rep["stage2_steady_recompiles"] == 0
    assert rep["val_cache_delta"] == 0
    assert rep["val_eval_recompiles"] == 0
    assert rep["val_eval_cg_captures_delta"] == 0
    assert rep["post_val_recompiles"] == 0
    assert rep["sprint_was_active"] is True
    assert rep["sprint_cooldown_recompiles"] == 0
    assert rep["cooldown_info"]["fp8_toggled"] == 48
    assert rep["cooldown_recompiles"] == 0
    assert rep["trunk_cg_stats"]["enabled"] is True
    assert rep["trunk_cg_stats"]["active_stages"] == 1
    assert rep["trunk_cg_stats"]["total_stage_evictions"] >= 3  # 384^2 -> 512^2 sparse -> 512^2 dense -> 512^2 BF16!
    assert rep["trunk_cg_stats"]["total_replays"] > 0
    assert rep["ema_changed_weights"] is True
    assert rep["ema_max_restore_diff"] == 0.0


@requires_staged_data
def test_s9_ult2_nvfp4_cudnn_fp8_full_lifecycle_real_data() -> None:
    """Verify #1 ALL-TIME CHAMPION `s9_ult2_nvfp4_cudnn_fp8` (`ec5f145`: `corrgdn2_sprint_2h4g2a_2048_l8`
    + `SPRINT-VOS` + `P1-K6` `fused_gn_gelu` + `NVFP4 blocks[0..6] (min_m=10000)` + `cuDNN 9.26 FP8 SDPA`
    + `TrunkCUDAGraph`, ZERO `RMSNorm2D`!) across 384^2 -> 512^2 -> variable-aspect eval ->
    SPRINT->Dense cooldown -> Step-90% FP8+NVFP4+cuDNN-FP8->BF16 cooldown -> ShardedEMA restore.
    """
    from gb300_speedup_lab.compile_stem import sprint_vos as _sv_mod
    from gb300_speedup_lab.compile_stem import trunk_cudagraph as _tcg_mod

    torch.cuda.empty_cache()
    gc.collect()

    orig_sv_fn = _sv_mod._fa3d_sparse_post_qkv
    orig_cg_fn = _tcg_mod._fa3d_sparse_post_qkv

    rep = run_full_lifecycle_verification(
        preset="s9_ult2_nvfp4_cudnn_fp8",
        batch_size=4,
        stage1_steps=3,
        stage2_pre_eval_steps=3,
        stage2_post_eval_steps=2,
        sprint_dense_cooldown_steps=2,
        cooldown_steps=2,
        seed=42,
    )
    assert rep["model_preset"] == "corrgdn2_sprint_2h4g2a_2048_l8"
    assert rep["n_groupnorms"] == 17
    assert rep["all_finite"] is True
    assert rep["stage1_steady_recompiles"] == 0
    assert rep["stage2_steady_recompiles"] == 0
    assert rep["val_cache_delta"] == 0
    assert rep["val_eval_recompiles"] == 0
    assert rep["val_eval_cg_captures_delta"] == 0
    assert rep["post_val_recompiles"] == 0
    assert rep["sprint_was_active"] is True
    assert rep["sprint_cooldown_recompiles"] == 0
    assert rep["cooldown_info"]["fp8_toggled"] == 48
    assert rep["cooldown_info"]["nvfp4_toggled"] == 7
    assert rep["cooldown_info"]["cudnn_fp8_toggled"] == 2
    assert rep["cooldown_recompiles"] == 0
    assert rep["trunk_cg_stats"]["enabled"] is True
    assert rep["trunk_cg_stats"]["active_stages"] == 1
    assert rep["trunk_cg_stats"]["total_stage_evictions"] >= 3
    assert rep["trunk_cg_stats"]["total_replays"] > 0
    assert rep["ema_changed_weights"] is True
    assert rep["ema_max_restore_diff"] == 0.0
    # Scoped SPRINT cuDNN FP8 bridge must restore module globals cleanly on exit!
    assert _sv_mod._fa3d_sparse_post_qkv is orig_sv_fn
    assert _tcg_mod._fa3d_sparse_post_qkv is orig_cg_fn


@requires_staged_data
def test_s10_lossless_one_line_dropin_and_opt_wave3_real_data() -> None:
    """Verify #1 ALL-TIME Pure-Lossless 1-line drop-in `preset='s10_lossless'` (`7285e23`+`bba28c3`+`b3e4db7`)
    on vanilla `train_vos.py` objects:
      - 100% of `nn.Parameter` IDs & all `17/17` `nn.GroupNorm` preserved in-place (`0` `RMSNorm2D`),
      - `stem_decoder_wave5` + `fused_gn_gelu` + `opt_wave3_syrk_ns` + `TrunkCUDAGraph` all active,
      - finite real `512^2` steps -> variable-aspect `eval_eager_guard` (`0` cache delta, `0` eval
        recompiles, `0` extra CG captures) -> BF16 cooldown (`fp8_toggled == 48`, `0` recompiles) ->
        `0.0` bit-exact EMA restore!
    """
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import (
        GPUZClip,
        PowerModelEMA,
        create_vos_optimizer,
        parse_power_ema_sigmas,
    )

    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches
    from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import FastVOSLossV2Wave3
    from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import GEN6C_OPT_KWARGS

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")

    raw_model = build_vos_model(
        "corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="triton", fov_norm_rope=True
    ).to(dev)
    convert_vos_trunk_to_fp8(
        raw_model,
        FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn", fp8_eval=False),
    )
    partition = partition_vos_model(raw_model)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    raw_model.enable_channels_last_conv()
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.0009,
        weight_decay=0.015,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(GEN6C_OPT_KWARGS),
    )
    criterion = VOSLoss(
        loss_version="v2",
        bce_weight=1.0,
        focal_weight=2.0,
        dice_weight=1.0,
        occ_weight=0.5,
        prompt_recon_weight=0.05,
        aux_weight=0.35,
        lovasz_weight=0.45,
        boundary_tversky_weight=0.10,
        corr_aux_weight=0.10,
        occ_focal_gamma=1.5,
        occ_pos_weight=0.50,
        joint_empty_weight=0.15,
        empty_max_logit_weight=0.30,
    )
    zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
    ema = PowerModelEMA(raw_model, parse_power_ema_sigmas("0.025,0.060,0.105"), update_every=1)

    orig_param_ids = [id(p) for p in raw_model.parameters()]
    orig_gn_count = sum(1 for m in raw_model.modules() if isinstance(m, nn.GroupNorm))
    assert orig_gn_count == 17

    handle = apply_walnut_speedup_stack(
        raw_model,
        criterion=criterion,
        optimizer=optimizer,
        zclip=zclip,
        ema=ema,
        partition=partition,
        sharding=sharding,
        preset="s10_lossless",
    )
    try:
        assert [id(p) for p in handle.raw_model.parameters()] == orig_param_ids
        gns = [m for m in handle.raw_model.modules() if isinstance(m, nn.GroupNorm)]
        assert len(gns) == 17
        assert all(getattr(m, "_fused_gn_patched", False) for m in gns)
        assert not any(type(m).__name__ == "RMSNorm2D" for m in handle.raw_model.modules())
        assert handle.meta["stem_decoder_wave5"]["patched_sobel_convex_fused"] >= 1
        assert handle.meta["stem_decoder_wave5"]["patched_decoders_interp"] >= 1
        assert handle.meta["opt_wave3_syrk_ns"]["patched_count"] >= 1
        assert handle.meta["opt_wave3_syrk_ns"]["mode"] == "auto"
        assert isinstance(handle.criterion, FastVOSLossV2Wave3)
        assert isinstance(handle.zclip, FusedGPUZClip)
        assert isinstance(handle.ema, ShardedPowerModelEMA)
        assert handle.trunk_cg_stats()["enabled"] is True

        train_512 = _build_real_batches(
            DEFAULT_TRAIN_MANIFEST, n_batches=2, batch_size=4, img_size=512, device=dev, seed=23
        )
        val_512, val_ds_names, _ = load_stratified_val_batches(
            DEFAULT_VAL_MANIFEST, n_batches=2, batch_size=4, device=dev
        )
        var_val = [val_512[0], resize_vos_batch_hw(val_512[1], 384, 512)]

        c_lock = 0
        for s in range(1, 5):
            sc = apply_annealed_loss_scalars(handle.criterion, float(s - 1) / 10.0)
            lv = run_train_step(
                handle, train_512[s % len(train_512)], step=s, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"]
            )
            assert math.isfinite(lv)
            if s == 2:
                c_lock = dynamo_compile_count()
        assert dynamo_compile_count() - c_lock == 0
        assert handle.trunk_cg_stats()["total_replays"] > 0

        cg_before_val = int(handle.trunk_cg_stats()["total_captures"])
        v_res = evaluate_val_batches_eager(handle, var_val, val_ds_names, check_cache_zero_growth=True)
        assert v_res["cache_delta"] == 0
        assert v_res["eval_recompiles"] == 0
        assert int(handle.trunk_cg_stats()["total_captures"]) == cg_before_val

        c_before_cd = dynamo_compile_count()
        cd = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
        assert cd["fp8_toggled"] == 48
        assert cd["okls_refreshed"] >= 1
        for s in range(5, 7):
            sc = apply_annealed_loss_scalars(handle.criterion, 0.90 + 0.04 * (s - 5))
            lv = run_train_step(
                handle, train_512[s % len(train_512)], step=s, lr_scale=0.25, corr_aux_weight=sc["corr_aux_weight"]
            )
            assert math.isfinite(lv)
        assert dynamo_compile_count() == c_before_cd

        live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
        ema_v = evaluate_val_batches_eager(
            handle, val_512[:1], val_ds_names, use_ema_or_swa=True, check_cache_zero_growth=True
        )
        assert ema_v["swapped_ema_or_swa"] is True
        assert ema_v["cache_delta"] == 0
        for p, orig in zip(handle.raw_model.parameters(), live_snap):
            assert torch.equal(p.detach(), orig)
    finally:
        handle.clear_trunk_graphs()


@requires_staged_data
def test_s10_ult3_and_ult5_t16_interleave_lifecycle_real_data() -> None:
    """Verify #1 ALL-TIME 5/5 `T=8` (`s10_ult3_nvfp4_dense_asymkv`) & #1 ALL-TIME Unified `T=8+T=16`
    (`s10_ult5_nvfp4_dense_asymkv_t16`) literal 1-line post-optimizer drop-in on vanilla `corrgdn2_v2_2048_l8`:
      - 100% `nn.Parameter` IDs & `17/17` `nn.GroupNorm` preserved (`0` `RMSNorm2D`),
      - `7` `NVFP4ReLU2MLP` (`min_m=10000`, `block 7` MXFP8), `4` `FusedAsymKVFlashAttention3D` (`min_hw=24`),
        `3` `_FusedAsymKVNorm2NVFP4HybridBlock` MRO upgrades (idempotent on repeated pre-opt calls!),
      - `4` `cuDNN 9.26 FP8 SDPA` mixers unlocking BOTH `(8200, 2824)` [`T=8`] AND `(16392, 4872)` [`T=16`],
      - `TrunkCUDAGraph(max_cached_stages=2)` + `FastVOSLossV2Wave3(max_graph_entries=4)`:
        interleaved `512^2 T=8 (B=4)` <-> `512^2 T=16 (B=2)` retains `active_stages == 2` with
        **`0` stage evictions** and **`0` Dynamo recompiles** during interleaving!
      - variable-aspect `eval_eager_guard` (`0` cache delta, `0` eval recompiles, `0` extra CG captures),
      - Step-90% BF16 cooldown (`fp8=48, nvfp4=7, cudnn_fp8=4, okls>=1`, `0` recompiles),
      - `0.0` bit-exact ShardedEMA restore!
    """
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.data import VOSBatch
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import (
        GPUZClip,
        PowerModelEMA,
        create_vos_optimizer,
        parse_power_ema_sigmas,
    )

    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches
    from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import (
        FusedAsymKVFlashAttention3D,
        FusedAsymKVHybridBlock,
    )
    from gb300_speedup_lab.fp8_trunk.nvfp4_fused_rmsnorm import FusedNorm2NVFP4HybridBlock
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import NVFP4ReLU2MLP
    from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import FastVOSLossV2Wave3
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import GEN6C_OPT_KWARGS

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")

    raw_model = build_vos_model(
        "corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="triton", fov_norm_rope=True
    ).to(dev)
    convert_vos_trunk_to_fp8(
        raw_model,
        FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn", fp8_eval=False),
    )
    partition = partition_vos_model(raw_model)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    raw_model.enable_channels_last_conv()
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.0009,
        weight_decay=0.015,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(GEN6C_OPT_KWARGS),
    )
    criterion = VOSLoss(
        loss_version="v2",
        bce_weight=1.0,
        focal_weight=2.0,
        dice_weight=1.0,
        occ_weight=0.5,
        prompt_recon_weight=0.05,
        aux_weight=0.35,
        lovasz_weight=0.45,
        boundary_tversky_weight=0.10,
        corr_aux_weight=0.10,
        occ_focal_gamma=1.5,
        occ_pos_weight=0.50,
        joint_empty_weight=0.15,
        empty_max_logit_weight=0.30,
    )
    zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
    ema = PowerModelEMA(raw_model, parse_power_ema_sigmas("0.025,0.060,0.105"), update_every=1)

    orig_param_ids = [id(p) for p in raw_model.parameters()]

    # Verify idempotency when calling `apply_walnut_pre_opt_stack(..., preset="s10_ult3_nvfp4_dense_asymkv")`
    # followed by 1-line `apply_walnut_speedup_stack(..., preset="s10_ult5_nvfp4_dense_asymkv_t16")`!
    pre_meta = apply_walnut_pre_opt_stack(raw_model, preset="s10_ult3_nvfp4_dense_asymkv")
    assert pre_meta["asymkv_nvfp4_blocks_upgraded"] == 3

    handle = apply_walnut_speedup_stack(
        raw_model,
        criterion=criterion,
        optimizer=optimizer,
        zclip=zclip,
        ema=ema,
        partition=partition,
        sharding=sharding,
        preset="s10_ult5_nvfp4_dense_asymkv_t16",
    )
    try:
        # 1. Exact param identity, GroupNorm, NVFP4, AsymKV MRO, cuDNN FP8 SDPA, S10, opt_wave3, & CG capacity!
        assert [id(p) for p in handle.raw_model.parameters()] == orig_param_ids
        gns = [m for m in handle.raw_model.modules() if isinstance(m, nn.GroupNorm)]
        assert len(gns) == 17
        assert all(getattr(m, "_fused_gn_patched", False) for m in gns)
        assert not any(type(m).__name__ == "RMSNorm2D" for m in handle.raw_model.modules())

        nvfp4_mods = [m for m in handle.raw_model.modules() if isinstance(m, NVFP4ReLU2MLP)]
        assert len(nvfp4_mods) == 7
        assert all(int(m.nvfp4_min_m) == 10000 for m in nvfp4_mods)

        asym_mixers = [m for m in handle.raw_model.modules() if isinstance(m, FusedAsymKVFlashAttention3D)]
        assert len(asym_mixers) == 4
        for mx in asym_mixers:
            assert int(getattr(mx, "_asymkv_min_hw", 0)) == 24
            assert getattr(mx, "cudnn_fp8_attn_active", False) is True
            kv_ls = getattr(mx, "_cudnn_fp8_static_kv_ls", frozenset())
            assert 2824 in kv_ls and 4872 in kv_ls

        mro_blocks = [
            m
            for m in handle.raw_model.modules()
            if isinstance(m, FusedAsymKVHybridBlock) and isinstance(m, FusedNorm2NVFP4HybridBlock)
        ]
        assert len(mro_blocks) == 3
        assert handle.meta["asymkv_nvfp4_blocks_upgraded"] == 3
        assert handle.meta["opt_wave3_syrk_ns"]["patched_count"] >= 1
        assert isinstance(handle.criterion, FastVOSLossV2Wave3)
        assert handle.meta["vos_loss_wave3"]["max_graph_entries"] == 4
        assert handle.raw_model._trunk_cg_mgr.max_cached_stages == 2  # type: ignore[attr-defined]

        # 2. Build real `512^2 T=8 (B=4)` AND real `512^2 T=16 (B=2)` batches
        train_t8 = _build_real_batches(
            DEFAULT_TRAIN_MANIFEST, n_batches=2, batch_size=4, img_size=512, device=dev, seed=29
        )
        b0 = train_t8[0]
        train_t16 = VOSBatch(
            frames=torch.cat([b0.frames[:2], b0.frames[2:4]], dim=1).contiguous(),
            prompt_mask=b0.prompt_mask[:2].contiguous(),
            target_masks=torch.cat([b0.target_masks[:2], b0.target_masks[2:4]], dim=1).contiguous(),
            valid_frame_mask=torch.cat([b0.valid_frame_mask[:2], b0.valid_frame_mask[2:4]], dim=1).contiguous(),
            present_mask=torch.cat([b0.present_mask[:2], b0.present_mask[2:4]], dim=1).contiguous(),
            ignore_pixel_mask=(
                torch.cat([b0.ignore_pixel_mask[:2], b0.ignore_pixel_mask[2:4]], dim=1).contiguous()
                if b0.ignore_pixel_mask is not None
                else None
            ),
            sample_weights=b0.sample_weights[:2].contiguous(),
            dataset_ids=b0.dataset_ids[:2].contiguous(),
            is_pad=b0.is_pad[:2].contiguous() if b0.is_pad is not None else None,
        )

        # Warm up BOTH `512^2 T=8` (3 steps -> captured) AND `512^2 T=16` (3 steps -> captured)
        step = 0
        for _ in range(3):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step) / 20.0)
            lv = run_train_step(handle, train_t8[step % 2], step=step, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
        for _ in range(3):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step) / 20.0)
            lv = run_train_step(handle, train_t16, step=step, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)

        cg_pre_interleave = handle.trunk_cg_stats()
        assert cg_pre_interleave["active_stages"] == 2
        evictions_before = int(cg_pre_interleave["total_stage_evictions"])
        captures_before = int(cg_pre_interleave["total_captures"])
        c_before_interleave = dynamo_compile_count()

        # Interleave T=8 -> T=16 -> T=8 -> T=16: MUST hit ZERO recompiles, ZERO new captures, ZERO evictions!
        for batch_cur in (train_t8[0], train_t16, train_t8[1], train_t16):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step) / 20.0)
            lv = run_train_step(handle, batch_cur, step=step, lr_scale=0.8, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)

        cg_post_interleave = handle.trunk_cg_stats()
        assert dynamo_compile_count() == c_before_interleave
        assert cg_post_interleave["active_stages"] == 2
        assert int(cg_post_interleave["total_stage_evictions"]) == evictions_before
        assert int(cg_post_interleave["total_captures"]) == captures_before
        assert int(cg_post_interleave["total_replays"]) > int(cg_pre_interleave["total_replays"])

        # 3. Variable-aspect `eval_eager_guard` -> 0 cache delta, 0 recompiles, 0 extra CG captures
        val_512, val_ds_names, _ = load_stratified_val_batches(
            DEFAULT_VAL_MANIFEST, n_batches=2, batch_size=4, device=dev
        )
        var_val = [val_512[0], resize_vos_batch_hw(val_512[1], 384, 512)]
        cg_before_val = int(handle.trunk_cg_stats()["total_captures"])
        v_res = evaluate_val_batches_eager(handle, var_val, val_ds_names, check_cache_zero_growth=True)
        assert v_res["cache_delta"] == 0
        assert v_res["eval_recompiles"] == 0
        assert int(handle.trunk_cg_stats()["total_captures"]) == cg_before_val

        # 4. Step-90% BF16 cooldown -> toggles 48 FP8 + 7 NVFP4 + 4 cuDNN FP8 SDPA + OKLS flush, 0 recompiles!
        c_before_cd = dynamo_compile_count()
        cd = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
        assert cd["fp8_toggled"] == 48
        assert cd["nvfp4_toggled"] == 7
        assert cd["cudnn_fp8_toggled"] == 4
        assert cd["okls_refreshed"] >= 1
        for i in range(2):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, 0.90 + 0.04 * i)
            lv = run_train_step(handle, train_t8[i % 2], step=step, lr_scale=0.25, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
        assert dynamo_compile_count() == c_before_cd

        # 5. Bit-exact ShardedEMA restore
        live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
        ema_v = evaluate_val_batches_eager(
            handle, val_512[:1], val_ds_names, use_ema_or_swa=True, check_cache_zero_growth=True
        )
        assert ema_v["swapped_ema_or_swa"] is True
        assert ema_v["cache_delta"] == 0
        for p, orig in zip(handle.raw_model.parameters(), live_snap):
            assert torch.equal(p.detach(), orig)
    finally:
        handle.clear_trunk_graphs()


@requires_staged_data
def test_s14_lossless_and_q1_ult5_t16_one_line_dropin_real_data() -> None:
    """Verify Gen 8B `s14_lossless` (pure lossless `S14-CG L2 + Q4 + OptW4`) AND `s14_q1_ult5_t16`
    (1-line post-optimizer drop-in `S14-CG Q1 + Wave-6A + AsymKV + cuDNN FP8 + Q2/Q3/Q4 + S11 + OptW4`)
    on live `1716a62` `corrgdn2_v2_2048_l8` with real staged `/dev/shm/gb300_vos` clips:
      - 100% `nn.Parameter` IDs & `17/17` original `nn.GroupNorm` preserved (`0` `RMSNorm2D`),
      - `VOSLossQ4` active (`0` Loss CUDAGraphs!), `opt_wave4_okls_tma_syrk` active,
      - `s14_q1_ult5_t16`: `7` Wave-6A NVFP4 MLPs (`min_m=10k`, `block 7` MXFP8), `6` Q1 NVFP4 QKV/O
        interior blocks (`1..6`), `4` cuDNN FP8 SDPA (`2824` & `4872`), `TrunkCUDAGraph(max_cached_stages=2)`
        with `0` evictions & `0` recompiles across `T=8 <-> T=16` interleave,
      - `reset_nvfp4_amax_rings()` resets `mlp==7, qkv==6`, `eval_eager_guard` `0` cache delta / `0` recompiles,
      - Step-90% BF16 cooldown toggles `fp8=48, nvfp4=7, nvfp4_qkv=6, cudnn_fp8=4, okls>=1` (`0` recompiles),
      - bit-exact `0.0` ShardedEMA live weight restore!
    """
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.data import VOSBatch
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import (
        GPUZClip,
        PowerModelEMA,
        create_vos_optimizer,
        parse_power_ema_sigmas,
    )

    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches
    from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import FusedAsymKVFlashAttention3D
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import NVFP4ReLU2MLP
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import VOSLossQ4
    from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import GEN6C_OPT_KWARGS

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")

    train_t8 = _build_real_batches(
        DEFAULT_TRAIN_MANIFEST, n_batches=2, batch_size=4, img_size=512, device=dev, seed=31
    )
    val_512, val_ds_names, _ = load_stratified_val_batches(
        DEFAULT_VAL_MANIFEST, n_batches=2, batch_size=4, device=dev
    )
    var_val = [val_512[0], resize_vos_batch_hw(val_512[1], 384, 512)]

    # --- Part A: Pure Lossless `s14_lossless` smoke & cooldown contract ---
    h_l2 = build_walnut_training_stack(
        preset="s14_lossless",
        model_preset="corrgdn2_v2_2048_l8",
        img_size=512,
        t_len=8,
        device=dev,
        seed=42,
    )
    try:
        assert sum(1 for m in h_l2.raw_model.modules() if isinstance(m, nn.GroupNorm)) == 17
        assert not any(type(m).__name__ == "RMSNorm2D" for m in h_l2.raw_model.modules())
        assert not any(isinstance(m, NVFP4ReLU2MLP) for m in h_l2.raw_model.modules())
        assert isinstance(h_l2.criterion, VOSLossQ4)
        assert h_l2.meta["wave7_l2_crossblock"]["mode"] == "l2"
        assert h_l2.meta["wave7_l2_crossblock"]["q1_nvfp4_blocks"] == 0
        assert h_l2.meta["native_crossblock_l2_enabled"] is True
        assert h_l2.meta["opt_wave4_okls_tma_syrk"].patched_count >= 1
        assert h_l2.trunk_cg_stats()["enabled"] is True
        for s in range(1, 4):
            sc = apply_annealed_loss_scalars(h_l2.criterion, float(s - 1) / 10.0)
            lv = run_train_step(h_l2, train_t8[s % 2], step=s, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
        assert h_l2.trunk_cg_stats()["total_replays"] > 0
        cd_l2 = h_l2.set_cooldown_bf16(enabled=False, flush_okls=True)
        assert cd_l2["fp8_toggled"] == 48
        assert cd_l2["nvfp4_toggled"] == 0
        assert cd_l2["nvfp4_qkv_toggled"] == 0
    finally:
        h_l2.clear_trunk_graphs()
        del h_l2
        torch.cuda.empty_cache()
        gc.collect()

    # --- Part B: Literal 1-line post-optimizer drop-in `s14_q1_ult5_t16` (`T=8 <-> T=16` interleave) ---
    raw_model = build_vos_model(
        "corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="triton", fov_norm_rope=True
    ).to(dev)
    convert_vos_trunk_to_fp8(
        raw_model,
        FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn", fp8_eval=False),
    )
    partition = partition_vos_model(raw_model)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    raw_model.enable_channels_last_conv()
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.0009,
        weight_decay=0.015,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(GEN6C_OPT_KWARGS),
    )
    criterion = VOSLoss(
        loss_version="v2",
        bce_weight=1.0,
        focal_weight=2.0,
        dice_weight=1.0,
        occ_weight=0.5,
        prompt_recon_weight=0.05,
        aux_weight=0.35,
        lovasz_weight=0.45,
        boundary_tversky_weight=0.10,
        corr_aux_weight=0.10,
        occ_focal_gamma=1.5,
        occ_pos_weight=0.50,
        joint_empty_weight=0.15,
        empty_max_logit_weight=0.30,
    )
    zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
    ema = PowerModelEMA(raw_model, parse_power_ema_sigmas("0.025,0.060,0.105"), update_every=1)
    orig_param_ids = [id(p) for p in raw_model.parameters()]

    handle = apply_walnut_speedup_stack(
        raw_model,
        criterion=criterion,
        optimizer=optimizer,
        zclip=zclip,
        ema=ema,
        partition=partition,
        sharding=sharding,
        preset="s14_q1_ult5_t16",
    )
    try:
        assert [id(p) for p in handle.raw_model.parameters()] == orig_param_ids
        gns = [m for m in handle.raw_model.modules() if isinstance(m, nn.GroupNorm)]
        assert len(gns) == 17
        assert all(getattr(m, "_fused_gn_patched", False) for m in gns)
        assert not any(type(m).__name__ == "RMSNorm2D" for m in handle.raw_model.modules())

        nvfp4_mods = [m for m in handle.raw_model.modules() if isinstance(m, NVFP4ReLU2MLP)]
        assert len(nvfp4_mods) == 7
        assert all(int(m.nvfp4_min_m) == 10000 for m in nvfp4_mods)
        assert handle.meta["wave7_q1_nvfp4_qkv"]["mode"] == "q1"
        assert handle.meta["wave7_q1_nvfp4_qkv"]["q1_nvfp4_blocks"] == 6
        assert handle.meta["native_crossblock_l2_enabled"] is True

        asym_mixers = [m for m in handle.raw_model.modules() if isinstance(m, FusedAsymKVFlashAttention3D)]
        assert len(asym_mixers) == 4
        for mx in asym_mixers:
            assert getattr(mx, "cudnn_fp8_attn_active", False) is True
            kv_ls = getattr(mx, "_cudnn_fp8_static_kv_ls", frozenset())
            assert 2824 in kv_ls and 4872 in kv_ls

        assert isinstance(handle.criterion, VOSLossQ4)
        assert isinstance(handle.zclip, FusedGPUZClip)
        assert isinstance(handle.ema, ShardedPowerModelEMA)
        assert handle.meta["opt_wave4_okls_tma_syrk"].patched_count >= 1
        assert handle.raw_model._trunk_cg_mgr.max_cached_stages == 2  # type: ignore[attr-defined]

        b0 = train_t8[0]
        train_t16 = VOSBatch(
            frames=torch.cat([b0.frames[:2], b0.frames[2:4]], dim=1).contiguous(),
            prompt_mask=b0.prompt_mask[:2].contiguous(),
            target_masks=torch.cat([b0.target_masks[:2], b0.target_masks[2:4]], dim=1).contiguous(),
            valid_frame_mask=torch.cat([b0.valid_frame_mask[:2], b0.valid_frame_mask[2:4]], dim=1).contiguous(),
            present_mask=torch.cat([b0.present_mask[:2], b0.present_mask[2:4]], dim=1).contiguous(),
            ignore_pixel_mask=(
                torch.cat([b0.ignore_pixel_mask[:2], b0.ignore_pixel_mask[2:4]], dim=1).contiguous()
                if b0.ignore_pixel_mask is not None
                else None
            ),
            sample_weights=b0.sample_weights[:2].contiguous(),
            dataset_ids=b0.dataset_ids[:2].contiguous(),
            is_pad=b0.is_pad[:2].contiguous() if b0.is_pad is not None else None,
        )

        # Warm up BOTH T=8 and T=16 stages, exercising `reset_nvfp4_amax_rings()` at the stage transition!
        step = 0
        for _ in range(3):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step) / 20.0)
            lv = run_train_step(handle, train_t8[step % 2], step=step, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
        ring_info = handle.reset_nvfp4_amax_rings()
        assert ring_info["mlp_rings_reset"] == 7
        assert ring_info["qkv_rings_reset"] == 6

        for _ in range(3):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step) / 20.0)
            lv = run_train_step(handle, train_t16, step=step, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)

        cg_pre = handle.trunk_cg_stats()
        assert cg_pre["active_stages"] == 2
        ev_before = int(cg_pre["total_stage_evictions"])
        cap_before = int(cg_pre["total_captures"])
        c_before_il = dynamo_compile_count()

        # Interleave T=8 <-> T=16: ZERO recompiles, ZERO new captures, ZERO evictions!
        for batch_cur in (train_t8[0], train_t16, train_t8[1], train_t16):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, float(step) / 20.0)
            lv = run_train_step(handle, batch_cur, step=step, lr_scale=0.8, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)

        cg_post = handle.trunk_cg_stats()
        assert dynamo_compile_count() == c_before_il
        assert cg_post["active_stages"] == 2
        assert int(cg_post["total_stage_evictions"]) == ev_before
        assert int(cg_post["total_captures"]) == cap_before
        assert int(cg_post["total_replays"]) > int(cg_pre["total_replays"])

        # Variable-aspect eval_eager_guard: 0 cache delta, 0 recompiles, 0 extra CG captures
        cg_val_before = int(handle.trunk_cg_stats()["total_captures"])
        v_res = evaluate_val_batches_eager(handle, var_val, val_ds_names, check_cache_zero_growth=True)
        assert v_res["cache_delta"] == 0
        assert v_res["eval_recompiles"] == 0
        assert int(handle.trunk_cg_stats()["total_captures"]) == cg_val_before

        # Step-90% BF16 cooldown: toggles 48 FP8 + 7 NVFP4 MLP + 6 NVFP4 QKV + 4 cuDNN FP8 SDPA, 0 recompiles!
        c_before_cd = dynamo_compile_count()
        cd = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
        assert cd["fp8_toggled"] == 48
        assert cd["nvfp4_toggled"] == 7
        assert cd["nvfp4_qkv_toggled"] == 6
        assert cd["cudnn_fp8_toggled"] == 4
        assert cd["okls_refreshed"] >= 1
        for i in range(2):
            step += 1
            sc = apply_annealed_loss_scalars(handle.criterion, 0.90 + 0.04 * i)
            lv = run_train_step(handle, train_t8[i % 2], step=step, lr_scale=0.25, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
        assert dynamo_compile_count() == c_before_cd

        # Bit-exact ShardedEMA restore
        live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
        ema_v = evaluate_val_batches_eager(
            handle, val_512[:1], val_ds_names, use_ema_or_swa=True, check_cache_zero_growth=True
        )
        assert ema_v["swapped_ema_or_swa"] is True
        assert ema_v["cache_delta"] == 0
        for p, orig in zip(handle.raw_model.parameters(), live_snap):
            assert torch.equal(p.detach(), orig)
    finally:
        handle.clear_trunk_graphs()


@requires_staged_data
def test_gen8b_ddp_nocg_presets_on_1716a62_ptrbank_ps4x_real_data() -> None:
    """Verify Gen 8B `8x B300` DDP-native zero-CUDAGraph presets (`gen8b_ddp_l2_nocg` & `gen8b_ddp_q1_nocg`)
    on live `1716a62` `PS4x` & `PtrBank+PS4x` (`corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8`) models:
      - Literal 1-line post-optimizer drop-in (`100%` `nn.Parameter` IDs preserved),
      - ALL original `nn.GroupNorm` intact (`0` `RMSNorm2D`),
      - **ZERO TrunkCUDAGraphs (`enabled is False`) AND ZERO Loss CUDAGraphs (`VOSLossQ4`)**,
      - `ps4x_sobel_wave8` active with contiguous `weight_net[0].conv.weight` (`0` DDP `reducer.cpp:337` warnings!),
      - `ptr_distractor_mfbank_wave8` (`patched_native_ptr_banks == 1`, `0` added params) COMPOSING natively
        with `mfbank_corr_q2_wave7` (`patched_mf_bank == 1`, `patched_mid_corr_v3 == 1`),
      - `distractor_loss_weight=0.20` with live `distractor_mask` flowing through `VOSLossQ4`,
      - `384^2 -> 512^2` ProgRes + `reset_nvfp4_amax_rings()` + variable-aspect `eval_eager_guard`
        (`0` cache delta, `0` recompiles) + Step-90% BF16 cooldown (`0` recompiles) + `0.0` EMA restore!
    """
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import SobelS4PixelShuffle4x, build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import (
        GPUZClip,
        PowerModelEMA,
        create_vos_optimizer,
        parse_power_ema_sigmas,
    )

    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import NVFP4ReLU2MLP
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import VOSLossQ4
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import GEN6C_OPT_KWARGS

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")

    train_512 = _build_real_batches(
        DEFAULT_TRAIN_MANIFEST, n_batches=2, batch_size=4, img_size=512, device=dev, seed=37
    )
    train_384 = [resize_vos_batch_hw(b, 384, 384) for b in train_512]
    val_512, val_ds_names, _ = load_stratified_val_batches(
        DEFAULT_VAL_MANIFEST, n_batches=2, batch_size=4, device=dev
    )
    var_val = [val_512[0], resize_vos_batch_hw(val_512[1], 384, 512)]

    # --- Part A: `gen8b_ddp_l2_nocg` (Pure Lossless DDP-native on `PS4x + MFBank`) ---
    h_l2 = build_walnut_training_stack(
        preset="gen8b_ddp_l2_nocg",
        model_preset="corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
        img_size=512,
        t_len=8,
        device=dev,
        seed=42,
    )
    try:
        assert h_l2.trunk_cg_stats()["enabled"] is False
        assert isinstance(h_l2.criterion, VOSLossQ4)
        assert not any(type(m).__name__ == "RMSNorm2D" for m in h_l2.raw_model.modules())
        assert not any(isinstance(m, NVFP4ReLU2MLP) for m in h_l2.raw_model.modules())
        assert h_l2.meta["ps4x_sobel_wave8"]["patched_ps4x_modules"] == 1
        ps4x_mods = [m for m in h_l2.raw_model.modules() if isinstance(m, SobelS4PixelShuffle4x)]
        assert len(ps4x_mods) == 1
        assert ps4x_mods[0].weight_net[0].conv.weight.is_contiguous()
        for s in range(1, 3):
            sc = apply_annealed_loss_scalars(h_l2.criterion, float(s - 1) / 10.0)
            lv = run_train_step(h_l2, train_512[s % 2], step=s, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"])
            assert math.isfinite(lv)
        cd_l2 = h_l2.set_cooldown_bf16(enabled=False, flush_okls=True)
        assert cd_l2["fp8_toggled"] == 48
        assert cd_l2["nvfp4_toggled"] == 0
        assert cd_l2["nvfp4_qkv_toggled"] == 0
    finally:
        del h_l2
        torch.cuda.empty_cache()
        gc.collect()

    # --- Part B: Literal 1-line `gen8b_ddp_q1_nocg` on live `1716a62` `PtrBank + PS4x` + `L_dist_margin` ---
    raw_model = build_vos_model(
        "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8",
        t_len=8,
        img_size=512,
        hyena_backend="triton",
        fov_norm_rope=True,
    ).to(dev)
    convert_vos_trunk_to_fp8(
        raw_model,
        FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn", fp8_eval=False),
    )
    partition = partition_vos_model(raw_model)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    raw_model.enable_channels_last_conv()
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.0009,
        weight_decay=0.015,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(GEN6C_OPT_KWARGS),
    )
    criterion = VOSLoss(
        loss_version="v2",
        bce_weight=1.0,
        focal_weight=2.0,
        dice_weight=1.0,
        occ_weight=0.5,
        prompt_recon_weight=0.05,
        aux_weight=0.35,
        lovasz_weight=0.45,
        boundary_tversky_weight=0.10,
        corr_aux_weight=0.10,
        occ_focal_gamma=1.5,
        occ_pos_weight=0.50,
        joint_empty_weight=0.15,
        empty_max_logit_weight=0.30,
        distractor_loss_weight=0.20,
    )
    zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
    ema = PowerModelEMA(raw_model, parse_power_ema_sigmas("0.025,0.060,0.105"), update_every=1)
    orig_param_ids = [id(p) for p in raw_model.parameters()]
    orig_gn_count = sum(1 for m in raw_model.modules() if isinstance(m, nn.GroupNorm))

    handle = apply_walnut_speedup_stack(
        raw_model,
        criterion=criterion,
        optimizer=optimizer,
        zclip=zclip,
        ema=ema,
        partition=partition,
        sharding=sharding,
        preset="gen8b_ddp_q1_nocg",
    )
    assert [id(p) for p in handle.raw_model.parameters()] == orig_param_ids
    gns = [m for m in handle.raw_model.modules() if isinstance(m, nn.GroupNorm)]
    assert len(gns) == orig_gn_count and orig_gn_count >= 16
    assert all(getattr(m, "_fused_gn_patched", False) for m in gns)
    assert not any(type(m).__name__ == "RMSNorm2D" for m in handle.raw_model.modules())
    # ZERO CUDAGraphs in DDP-native preset!
    assert handle.trunk_cg_stats()["enabled"] is False
    assert isinstance(handle.criterion, VOSLossQ4)
    # Full PS4x-W8 (0 DDP stride warnings!) + PtrBank-W8 + Q2 composition!
    assert handle.meta["ps4x_sobel_wave8"]["patched_ps4x_modules"] == 1
    ps4x_mods = [m for m in handle.raw_model.modules() if isinstance(m, SobelS4PixelShuffle4x)]
    assert len(ps4x_mods) == 1
    assert ps4x_mods[0].weight_net[0].conv.weight.is_contiguous()
    assert handle.meta["ptr_distractor_mfbank_wave8"]["patched_native_ptr_banks"] == 1
    assert handle.meta["ptr_distractor_mfbank_wave8"]["added_params"] == 0
    assert handle.meta["mfbank_corr_q2_wave7"]["patched_mf_bank"] == 1
    assert handle.meta["mfbank_corr_q2_wave7"]["patched_mid_corr_v3"] == 1
    assert handle.meta["wave7_q1_nvfp4_qkv"]["q1_nvfp4_blocks"] == 6
    assert handle.meta["native_crossblock_l2_enabled"] is True

    # Attach non-trivial distractor_mask to verify `L_dist_margin` end-to-end through `run_train_step` + `VOSLossQ4`!
    for b_list in (train_384, train_512):
        for b in b_list:
            b.distractor_mask = (b.target_masks == 0) & (torch.rand_like(b.target_masks.float()) < 0.05)

    step = 0
    c_s1_lock = 0
    for i in range(3):
        step += 1
        sc = apply_annealed_loss_scalars(handle.criterion, float(step - 1) / 10.0)
        lv = run_train_step(handle, train_384[i % 2], step=step, lr_scale=0.5, corr_aux_weight=sc["corr_aux_weight"])
        assert math.isfinite(lv)
        if i == 1:
            c_s1_lock = dynamo_compile_count()
    assert dynamo_compile_count() - c_s1_lock == 0

    ring_info = handle.reset_nvfp4_amax_rings()
    assert ring_info["mlp_rings_reset"] == 7
    assert ring_info["qkv_rings_reset"] == 6

    c_s2_lock = 0
    for i in range(3):
        step += 1
        sc = apply_annealed_loss_scalars(handle.criterion, float(step - 1) / 10.0)
        lv = run_train_step(handle, train_512[i % 2], step=step, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"])
        assert math.isfinite(lv)
        if i == 1:
            c_s2_lock = dynamo_compile_count()
    assert dynamo_compile_count() - c_s2_lock == 0

    v_res = evaluate_val_batches_eager(handle, var_val, val_ds_names, check_cache_zero_growth=True)
    assert v_res["cache_delta"] == 0
    assert v_res["eval_recompiles"] == 0

    c_before_cd = dynamo_compile_count()
    cd = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
    assert cd["fp8_toggled"] == 48
    assert cd["nvfp4_toggled"] == 7
    assert cd["nvfp4_qkv_toggled"] == 6
    assert cd["cudnn_fp8_toggled"] == 4
    assert cd["okls_refreshed"] >= 1
    for i in range(2):
        step += 1
        sc = apply_annealed_loss_scalars(handle.criterion, 0.90 + 0.04 * i)
        lv = run_train_step(handle, train_512[i % 2], step=step, lr_scale=0.25, corr_aux_weight=sc["corr_aux_weight"])
        assert math.isfinite(lv)
    assert dynamo_compile_count() == c_before_cd

    live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
    ema_v = evaluate_val_batches_eager(
        handle, val_512[:1], val_ds_names, use_ema_or_swa=True, check_cache_zero_growth=True
    )
    assert ema_v["swapped_ema_or_swa"] is True
    assert ema_v["cache_delta"] == 0
    for p, orig in zip(handle.raw_model.parameters(), live_snap):
        assert torch.equal(p.detach(), orig)

