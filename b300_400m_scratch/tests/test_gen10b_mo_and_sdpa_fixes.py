"""Gen 10B pre-freeze regression tests for `#1036` Lane 3 (`models.py`, `attention_3d.py`, `nvfp4_mlp_gluon_sm103.py`).

Covers:
  1. `[CARBON P0-3 / ASTRA P2-2]` Multi-object FiLM before `mf_bank` in `MidPointRequery` and
     FiLM+`mid_readout_k`-conditioned `f16` for `SimpleFPNSkipDecoder.aux_heads`:
     - Non-MO `K=1` (`g10b_1..7`) output is bitwise identical (`diff == 0.0`) to unconditioned path.
     - `K=3` `p_mid[:, 1:]`, `alpha_k[:, :, 1:]`, `aux[0]` (`mid_mask_logits`), and `aux[1]` (`aux_heads[0](f16)`)
       are genuinely object-specific (spatially varying across `k=0, 1, 2`), with 0 unused params & finite grads
       in both eager and `apply_regional_compile(..., fullgraph=True)`.
  2. `[CARBON P2-1]` 1-var `SlimB` `K=3` preset `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_mo_idbank_k3_2048_l8`:
     - Exact 1-bundle diff vs `SlimB` and exact `SlimB/FullGluon/hpreFP8` diff vs `mo_idbank_k3`.
     - Meta-device checks: ~400M params, `use_devos_skip=False`, `48/48` MXFP8, `1.0000x` ZeRO-1 `[6]*8`,
       orig `nn.GroupNorm`, `0` `RMSNorm2D`, unique `state_dict` keys.
     - Debug twin GPU eager & compiled `K=3` train + `K=1` eval smoke.
  3. `[ASTRA P1-1 / P1-6 & SUPPLY-CHAIN #1016]` `attention_3d.py`:
     - `_cudnn_mk_tensor` passes `alignment=4` on all `(1, 1, 1, 1)` FP32 scalar descriptors (incl. UID 40)
       and executes cleanly on both `T=8` (`L=8200`, AsymKV `2824`) and `T=16` (`L=16392`, AsymKV `4872`).
     - `_find_cudnn_lib_dir` / `_ensure_cudnn_loaded` never falls back to relative `"libcudnn.so.9"` or CWD `sys.path`.
     - `export_s15_state` / `restore_s15_state`: preserves `amax_ring`, `seeded_mask`, and `dS` side table
       across fresh model fork resume (`weights_only=True` safe, unchanged `state_dict` keys, exact step parity,
       handles `_orig_mod` / DDP `module.` wrappers).
  4. `[CARBON P3-1 / #1002]` Standalone `_NVFP4GluonReLU2MLPFn` in `nvfp4_mlp_gluon_sm103.py`:
     - Respects `_fwd_col_sr(use_bwd_sr)` / `set_nvfp4_fwd_col_sr(bool)` across all delayed (`x, w1, w2, a`)
       and non-delayed sites, drawing fresh seeds when enabled and restoring RTN cols when disabled.
"""

from __future__ import annotations

import ctypes
import io
import os
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.distributed import build_sharding_plan
from second_opt.vos import attention_3d as a3d
from second_opt.vos import models as vos_models
from second_opt.vos import nvfp4_mlp as nv4_mlp
from second_opt.vos import nvfp4_mlp_gluon_sm103 as nv4_gluon
from second_opt.vos.fp8_linear import FP8Config, replace_linear_with_fp8
from second_opt.vos.models import (
    DEBUG_VOS_PRESETS,
    GEN10B_SLIMB_BASE_PRESET,
    GEN10B_SLIMB_BUNDLES,
    GEN10B_SLIMB_PRESETS,
    VOS_PRESETS,
    VOSModelConfig,
    build_vos_model,
    partition_vos_model,
)

SLIMB_MO_K3 = "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_mo_idbank_k3_2048_l8"
SLIMB_MO_K3_DBG = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_mo_idbank_k3"
ORIG_MO_K3 = "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3_2048_l8"
SLIMB_DBG = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8"


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return torch.device("cuda")


def _require_fp8_sdpa() -> torch.device:
    dev = _require_cuda()
    if not a3d.is_cudnn_fp8_sdpa_available(dev):
        pytest.skip("cuDNN Blackwell FP8 SDPA required")
    return dev


def _cfg_diff(name: str, base: str) -> dict[str, object]:
    cfg = VOSModelConfig(**VOS_PRESETS[name]).to_dict()
    base_cfg = VOSModelConfig(**VOS_PRESETS[base]).to_dict()
    return {k: cfg[k] for k in base_cfg if cfg[k] != base_cfg[k]}


# =============================================================================
# 1. [CARBON P0-3 / ASTRA P2-2] Multi-Object FiLM & Aux Conditioning + K=1 Invariance
# =============================================================================


def test_k1_non_mo_bitwise_identical_invariance() -> None:
    """For non-MO K=1 (`g10b_1..7`), `id_emb_mid is None` and `is_mo is False` => exact 0.0 diff."""
    dev = _require_cuda()
    torch.manual_seed(1036)
    m = build_vos_model(SLIMB_DBG, t_len=4, img_size=64).to(dev)
    m.eval()
    assert m.id_bank is None
    assert not m.decoder.use_multi_obj_idbank
    assert not m.mid_corr_block.use_multi_obj_idbank

    B, T, H, W = 2, 4, 64, 64
    frames = torch.randn(B, T, 3, H, W, device=dev)
    pm = torch.zeros(B, 1, H, W, device=dev)
    pm[:, 0, 12:36, 16:40] = 1.0

    with torch.no_grad():
        # Verify MidPointRequery passes x_norm directly (zero modification) when id_emb_mid is None.
        Hp, Wp, D = H // 16, W // 16, m.config.d_model
        x_mid = torch.randn(B, T, Hp, Wp, D, device=dev)
        seen_x_mid_arg: list[torch.Tensor] = []
        orig_mf = m.mid_corr_block.mf_bank.forward

        def _spy_mf(x_arg, *args, **kwargs):
            seen_x_mid_arg.append(x_arg)
            return orig_mf(x_arg, *args, **kwargs)

        with mock.patch.object(m.mid_corr_block.mf_bank, "forward", side_effect=_spy_mf):
            out_mid = m.mid_corr_block(x_mid, pm, id_emb_mid=None)
        expected_x_norm = m.mid_corr_block.mid_q_norm(x_mid)
        assert len(seen_x_mid_arg) == 1
        assert torch.equal(seen_x_mid_arg[0], expected_x_norm), "non-MO K=1 x_norm_bk must be bitwise identical"
        assert torch.isfinite(out_mid["delta_x"]).all()

        # Verify SimpleFPNSkipDecoder.aux_heads[0] still consumes tap2_pm (not f16) when is_mo is False.
        taps = [torch.randn(B, T, Hp, Wp, D, device=dev) for _ in range(len(m.tap_indices))]
        f_s2 = torch.randn(B * T, m.config.stem_c2, H // 2, W // 2, device=dev)
        f_s4 = torch.randn(B * T, m.config.stem_c4, H // 4, W // 4, device=dev)
        out_dec = m.decoder(taps, f_s2, f_s4, (H, W), prompt_mask=pm, return_aux=True)
        proj_maps = [
            proj(t).permute(0, 1, 4, 2, 3).reshape(B * T, m.decoder.dec_dim, Hp, Wp)
            for proj, t in zip(m.decoder.tap_projs, taps)
        ]
        tap2_pm = proj_maps[2] if len(proj_maps) >= 3 else proj_maps[-1]
        ref_aux = m.decoder.aux_heads[0](tap2_pm).view(B, T, 1, Hp, Wp)
        assert torch.equal(out_dec["aux_mask_logits"][-1], ref_aux), "non-MO K=1 aux_t2 must be bitwise identical"

        # Full model deterministic forward is bitwise identical across repeated calls.
        o1 = m(frames, pm, return_aux=True)
        o2 = m(frames, pm, return_aux=True)
        assert torch.equal(o1["mask_logits"], o2["mask_logits"])
        assert torch.equal(o1["occ_logits"], o2["occ_logits"])
        for a1, a2 in zip(o1["aux_mask_logits"], o2["aux_mask_logits"]):
            assert torch.equal(a1, a2)


def test_k3_mo_p_mid_alpha_k_and_aux_are_object_specific() -> None:
    """On K=3 `mo_idbank`, `p_mid[:, 1:]`, `alpha_k`, `aux[0]`, and `aux[1]` must be genuinely object-specific."""
    dev = _require_cuda()
    torch.manual_seed(2026)
    m = build_vos_model(SLIMB_MO_K3_DBG, t_len=4, img_size=64).to(dev)
    m.train()

    B, K, T, H, W = 2, 3, 4, 64, 64
    Hp, Wp, D = H // 16, W // 16, m.config.d_model
    frames = torch.randn(B, T, 3, H, W, device=dev)
    pm = torch.zeros(B, K, H, W, device=dev)
    pm[:, 0, 4:24, 4:24] = 1.0
    pm[:, 1, 20:44, 20:44] = 1.0
    pm[:, 2, 38:60, 38:60] = 1.0
    valid = torch.ones(B, K, device=dev, dtype=torch.bool)
    canon_perm = torch.arange(K, device=dev, dtype=torch.long).unsqueeze(0).expand(B, K)

    # 1) Direct MidPointRequery check: p_mid[:, 1:] and alpha_k[:, :, 1:] must vary across slots AND spatially.
    x_mid = torch.randn(B, T, Hp, Wp, D, device=dev)
    id_emb_mid = m.id_bank.gather_embeddings(canon_perm, x_mid.dtype)["mid"]
    with torch.no_grad():
        mid_out = m.mid_corr_block(x_mid, pm, valid_objects=valid, id_emb_mid=id_emb_mid)
    mml = mid_out["mid_mask_logits"].view(B, K, T, Hp, Wp)  # [B, K, T, Hp, Wp]
    p_mid_k = torch.sigmoid(mml.float())
    w_k = p_mid_k.clamp(0.0, 1.0) + 1e-4
    alpha_k = w_k / w_k.sum(dim=1, keepdim=True).clamp_min(1e-4)

    for i, j in ((0, 1), (0, 2), (1, 2)):
        diff_ij = mml[:, i, 1:] - mml[:, j, 1:]
        assert float(diff_ij.abs().max().item()) > 1e-4, f"mid_mask_logits slots ({i},{j}) collapsed!"
        # Multiplicative FiLM must produce spatially varying differences, not a constant per-slot offset.
        spatial_std = float(diff_ij.std(dim=(-2, -1)).mean().item())
        assert spatial_std > 1e-5, f"mid_mask_logits diff ({i},{j}) lacks spatial variation (std={spatial_std})"
    alpha_dev = float((alpha_k[:, :, 1:] - (1.0 / K)).abs().max().item())
    assert alpha_dev > 1e-4, f"alpha_k collapsed to uniform 1/K (max dev={alpha_dev})"

    # 2) Full model K=3 forward + backward: BOTH aux[0] and aux[1] must be object-specific & get finite grads.
    m.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = m(frames, pm, return_aux=True, valid_objects=valid, id_perm=canon_perm)
    aux_list = out["aux_mask_logits"]
    assert len(aux_list) == 2, f"Expected 2 aux maps (mid_mask_logits + f16 aux), got {len(aux_list)}"
    for idx, aux in enumerate(aux_list):
        assert aux.shape == (B, T, K, Hp, Wp), f"aux[{idx}] shape {tuple(aux.shape)} != {(B, T, K, Hp, Wp)}"
        for i, j in ((0, 1), (0, 2), (1, 2)):
            diff_aux = float((aux[:, 1:, i] - aux[:, 1:, j]).abs().max().item())
            assert diff_aux > 1e-4, f"aux[{idx}] slots ({i},{j}) identical (max diff={diff_aux})"

    # Distinct per-object binary targets prove separate supervision flows without unused params.
    tgt = torch.zeros(B, T, K, H, W, device=dev)
    tgt[:, :, 0, 4:24, 4:24] = 1.0
    tgt[:, :, 1, 20:44, 20:44] = 1.0
    tgt[:, :, 2, 38:60, 38:60] = 1.0
    tgt_s16 = F.avg_pool2d(tgt.reshape(B * T * K, 1, H, W), 16, 16).view(B, T, K, Hp, Wp)
    loss = (
        F.binary_cross_entropy_with_logits(out["mask_logits"].float(), tgt)
        + 0.2 * out["occ_logits"].float().square().mean()
        + 0.2 * F.binary_cross_entropy_with_logits(aux_list[0].float(), tgt_s16)
        + 0.2 * F.binary_cross_entropy_with_logits(aux_list[1].float(), tgt_s16)
    )
    loss.backward()
    missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"Unused params in K=3 MO backward: {missing}"
    bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad, f"Non-finite grads in K=3 MO backward: {bad}"

    # 3) K=1 eval path on the same MO model must also work cleanly (including return_aux=True).
    m.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ev = m(frames, pm[:, :1], return_aux=True)
    assert ev["mask_logits"].shape == (B, T, 1, H, W) and torch.isfinite(ev["mask_logits"]).all()
    assert len(ev["aux_mask_logits"]) == 2
    assert all(a.shape == (B, T, 1, Hp, Wp) and torch.isfinite(a).all() for a in ev["aux_mask_logits"])


# =============================================================================
# 2. [CARBON P2-1] New 1-Var SlimB K=3 Preset Verification
# =============================================================================


def test_slimb_hprefp8_mo_idbank_k3_preset_1var_diff_meta_mxfp8_zero1() -> None:
    """Verify exact 1-var config diffs, ~400M budget, 48/48 MXFP8, 1.0000x ZeRO-1, orig GN, and unique keys."""
    assert SLIMB_MO_K3 in VOS_PRESETS
    assert SLIMB_MO_K3_DBG in DEBUG_VOS_PRESETS
    assert SLIMB_MO_K3 in GEN10B_SLIMB_PRESETS
    assert VOS_PRESETS[SLIMB_MO_K3] == {**VOS_PRESETS[GEN10B_SLIMB_BASE_PRESET], **GEN10B_SLIMB_BUNDLES[SLIMB_MO_K3]}

    # Diff vs SlimB base is strictly the mo_idbank_k3 bundle (other multi_obj_* fields match VOSModelConfig defaults).
    diff_vs_slimb = _cfg_diff(SLIMB_MO_K3, GEN10B_SLIMB_BASE_PRESET)
    assert diff_vs_slimb == {
        "use_multi_obj_idbank": True,
    }, f"Unexpected diff vs SlimB: {diff_vs_slimb}"
    cfg_mo = VOSModelConfig(**VOS_PRESETS[SLIMB_MO_K3])
    assert (cfg_mo.multi_obj_k_bank, cfg_mo.multi_obj_k_train, cfg_mo.multi_obj_dec_dim) == (4, 3, 96)
    assert (cfg_mo.multi_obj_p_canonical, cfg_mo.multi_obj_p_k1_drop) == (0.25, 0.15)

    # Diff vs original mo_idbank_k3 is strictly the SlimB/FullGluon/hpreFP8 bundle.
    diff_vs_mo = _cfg_diff(SLIMB_MO_K3, ORIG_MO_K3)
    assert diff_vs_mo == {
        "fast_2tap_slim_s2": True,
        "fast_2tap_d2": 48,
        "use_gluon_nvfp4_fwd": True,
        "nvfp4_save_hpre_fp8": True,
    }, f"Unexpected diff vs orig mo_idbank_k3: {diff_vs_mo}"

    with torch.device("meta"):
        m = build_vos_model(SLIMB_MO_K3)
        n_params = sum(p.numel() for p in m.parameters())
        assert 394.0e6 <= n_params <= 412.0e6, f"{SLIMB_MO_K3}: {n_params / 1e6:.2f}M outside ~400M band"
        assert m.config.use_devos_skip is False
        assert m.decoder.devos_skip is None
        assert not [mn for mn, mod in m.named_modules() if isinstance(mod, vos_models.RMSNorm2D)]
        n_gn = sum(1 for mod in m.modules() if isinstance(mod, nn.GroupNorm))
        assert n_gn >= 16, f"Expected >=16 orig nn.GroupNorm, got {n_gn}"
        sd_keys = list(m.state_dict().keys())
        assert len(sd_keys) == len(set(sd_keys))
        part = partition_vos_model(m)
        assert len(part.matrix_params) == 48
        plan = build_sharding_plan(part.matrix_params, rank=0, world_size=8)
        assert plan.is_uniform_numel() and [len(s) for s in plan.specs_by_rank] == [6] * 8
        fp8_rep = replace_linear_with_fp8(
            m, FP8Config(recipe="mxfp8", min_in_features=1024, min_dim=1024, min_m=2048, fp8_eval=False)
        )
        assert fp8_rep["converted"] == 48 and fp8_rep["skipped"] == 0, f"{fp8_rep}"


@pytest.mark.parametrize("compiled", [False, True])
def test_slimb_mo_idbank_k3_debug_twin_gpu_fwd_bwd(compiled: bool) -> None:
    """Debug twin runs eager and regional-compiled (`fullgraph=True`) K=3 fwd+bwd with 0 unused params."""
    dev = _require_cuda()
    from second_opt.vos.regional_compile import apply_regional_compile, patch_channels_last_1x1

    torch._dynamo.reset()
    torch.manual_seed(1036)
    m = build_vos_model(SLIMB_MO_K3_DBG, t_len=4, img_size=64).to(dev)
    m.enable_channels_last_conv()
    if compiled:
        m = apply_regional_compile(
            m, mode="default", dynamic=False, fullgraph=True, patch_1x1_channels_last=True
        )
    else:
        patch_channels_last_1x1(m)
    m.train()

    B, K, T, H, W = 2, 3, 4, 64, 64
    frames = torch.randn(B, T, 3, H, W, device=dev)
    pm = torch.zeros(B, K, H, W, device=dev)
    pm[:, 0, 8:24, 8:24] = 1.0
    pm[:, 1, 24:40, 24:40] = 1.0
    pm[:, 2, 40:56, 40:56] = 1.0
    valid = torch.ones(B, K, device=dev, dtype=torch.bool)

    m.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = m(frames, pm, return_aux=True, valid_objects=valid)
        loss = out["mask_logits"].float().square().mean() + out["occ_logits"].float().square().mean()
        for a in out["aux_mask_logits"]:
            loss = loss + 0.1 * a.float().square().mean()
    loss.backward()
    missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"compiled={compiled}: unused params {missing}"
    bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad, f"compiled={compiled}: non-finite grads {bad}"


# =============================================================================
# 3. [ASTRA P1-1 / P1-6 & SUPPLY-CHAIN #1016] attention_3d.py Fixes
# =============================================================================


@pytest.mark.parametrize(
    ("lq", "lkv"),
    [
        (8200, 8200),    # T=8 dense
        (8200, 2824),    # T=8 AsymKV
        (16392, 16392),  # T=16 dense (Run 5)
        (16392, 4872),   # T=16 AsymKV (Run 5)
    ],
)
def test_cudnn_scalar_alignment_4_and_t8_t16_execution(lq: int, lkv: int) -> None:
    """All (1,1,1,1) FP32 cuDNN scalar descriptors (incl. UID 40) declare alignment=4 and execute on T=8 & T=16."""
    dev = _require_fp8_sdpa()
    a3d.clear_cudnn_fp8_sdpa_cache()

    recorded: list[tuple[int, tuple[int, ...], int, bool]] = []
    orig_mk = a3d._cudnn_mk_tensor

    def _spy_mk(uid, dtype, dims, strides, *, virtual=False, by_val=False, alignment=16):
        recorded.append((int(uid), tuple(int(x) for x in dims), int(alignment), bool(virtual)))
        return orig_mk(uid, dtype, dims, strides, virtual=virtual, by_val=by_val, alignment=alignment)

    B, NH, D = 1, 8, 128
    g = torch.Generator(device=dev).manual_seed(1036 + lq + lkv)
    q = torch.randn((B, lq, NH, D), device=dev, dtype=torch.bfloat16, generator=g).requires_grad_(True)
    k = torch.randn((B, lkv, NH, D), device=dev, dtype=torch.bfloat16, generator=g).requires_grad_(True)
    v = torch.randn((B, lkv, NH, D), device=dev, dtype=torch.bfloat16, generator=g).requires_grad_(True)
    do = torch.randn((B, NH, lq, D), device=dev, dtype=torch.bfloat16, generator=g)
    qw = torch.full((D,), 1.5, device=dev, dtype=torch.float32)
    kw = torch.full((D,), 1.5, device=dev, dtype=torch.float32)
    ring = a3d.create_s15_amax_ring(dev)

    with mock.patch.object(a3d, "_cudnn_mk_tensor", side_effect=_spy_mk):
        # Step 0 (seed) + Step 1 (delayed + dS ring write/rotate)
        for _ in range(2):
            q.grad = k.grad = v.grad = None
            o = a3d.s15_fa3d_qkv_prep_fp8_sdpa(q, k, v, q_norm_w=qw, k_norm_w=kw, amax_ring=ring)
            o.backward(do)
            assert torch.isfinite(o).all()
            assert torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()

    scalar_calls = [(u, al) for (u, dims, al, virt) in recorded if dims == (1, 1, 1, 1) and not virt]
    assert scalar_calls, "Expected cuDNN scalar descriptors to be created"
    assert all(al == 4 for _, al in scalar_calls), f"Non-4 alignment on scalar descriptors: {scalar_calls}"
    scalar_uids = {u for u, _ in scalar_calls}
    # Verify both fwd scalars (6, 10..17) and bwd scalars (20..32, 40..43) were created with alignment=4.
    assert {6, *range(10, 18), *range(20, 33), 40, 41, 42, 43}.issubset(scalar_uids)
    # 4D non-virtual data tensors remain 16-byte aligned.
    tensor_calls = [(u, al) for (u, dims, al, virt) in recorded if dims != (1, 1, 1, 1) and not virt]
    assert tensor_calls and all(al == 16 for _, al in tensor_calls)

    ds = a3d._S15_DS_RINGS[a3d._s15_ring_key(ring)]
    assert ds[4].view(torch.float32).item() > 0.0 and ds[5].view(torch.float32).item() > 0.0


def test_cudnn_dlopen_guard_refuses_relative_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`_ensure_cudnn_loaded` must NEVER fall back to bare `libcudnn.so.9` or relative `sys.path` entries."""
    # 1) Save & restore global loader state cleanly.
    saved = (
        a3d._CUDNN_LOADED,
        a3d._CUDNN_AVAILABLE,
        a3d._CUDNN_VERSION,
        a3d._CUDNN_LIB_BASE,
        a3d._CUDNN_LIB_GRAPH,
    )
    try:
        for bad_dir in (None, "", ".", "relative/cudnn/lib"):
            a3d._CUDNN_LOADED = False
            a3d._CUDNN_AVAILABLE = False
            with mock.patch.object(a3d, "_find_cudnn_lib_dir", return_value=bad_dir):
                with mock.patch.object(ctypes, "CDLL", side_effect=AssertionError("CDLL must not be called!")) as spy:
                    assert a3d._ensure_cudnn_loaded() is False
                    assert spy.call_count == 0

        # 2) Relative "" / "." in sys.path must NOT pick up a fake ./nvidia/cudnn/lib/libcudnn*.so.9 in CWD.
        fake_lib = tmp_path / "nvidia" / "cudnn" / "lib"
        fake_lib.mkdir(parents=True)
        (fake_lib / "libcudnn.so.9").write_bytes(b"fake")
        (fake_lib / "libcudnn_graph.so.9").write_bytes(b"fake")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "path", ["", "."])
        monkeypatch.setattr(a3d, "_CUDNN_SYSTEM_LIB_DIRS", ())
        with mock.patch.dict(sys.modules, {"nvidia.cudnn": None, "nvidia": None}):
            with mock.patch.object(a3d.torch, "__file__", str(tmp_path / "no_torch" / "__init__.py")):
                found = a3d._find_cudnn_lib_dir()
                assert found is None, f"Relative CWD fake cuDNN must be ignored, got {found!r}"
    finally:
        (
            a3d._CUDNN_LOADED,
            a3d._CUDNN_AVAILABLE,
            a3d._CUDNN_VERSION,
            a3d._CUDNN_LIB_BASE,
            a3d._CUDNN_LIB_GRAPH,
        ) = saved

    # 3) On live system, `_find_cudnn_lib_dir()` must return an absolute path if cuDNN is present.
    live_dir = a3d._find_cudnn_lib_dir()
    if live_dir is not None:
        assert os.path.isabs(live_dir)
        assert os.path.isfile(os.path.join(live_dir, "libcudnn.so.9"))
        assert os.path.isfile(os.path.join(live_dir, "libcudnn_graph.so.9"))


def test_s15_export_restore_state_fork_resume_parity_and_weights_only() -> None:
    """`export_s15_state` / `restore_s15_state` give exact fork-resume parity with `weights_only=True` & intact keys."""
    dev = _require_fp8_sdpa()
    torch.manual_seed(1036)

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = a3d.FlashAttention3D(
                d_model=1024,
                head_dim=128,
                use_3d_rope=True,
                temporal_rope=False,
                rope_mode="2d_spatial",
                qk_norm=True,
                use_fp8_sdpa=True,
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # 1x8x32x32 + 8 prefix = 8200 tokens (eligible for S15 FP8 SDPA)
            return self.attn(x, grid_thw=(8, 32, 32), n_prefix_tokens=8)

    class _FakeDDP(nn.Module):
        def __init__(self, mod: nn.Module) -> None:
            super().__init__()
            self.module = mod

    m_a = _ToyModel().to(dev)
    sd_keys_before = set(m_a.state_dict().keys())

    B, L, C = 1, 8 + 8 * 32 * 32, 1024
    g = torch.Generator(device=dev).manual_seed(42)
    xs = [torch.randn((B, L, C), device=dev, dtype=torch.bfloat16, generator=g) for _ in range(4)]
    dos = [torch.randn((B, L, C), device=dev, dtype=torch.bfloat16, generator=g) for _ in range(4)]

    # Run steps 0, 1, 2 on m_a so amax_ring, seeded_mask, and ds_ring are all populated.
    for st in range(3):
        m_a.zero_grad(set_to_none=True)
        x = xs[st].clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = m_a(x)
        o.backward(dos[st])

    ring_a = m_a.attn._s15_fp8_sdpa_amax_ring
    key_a = a3d._s15_ring_key(ring_a)
    ds_a = a3d._S15_DS_RINGS[key_a]
    assert int(a3d._S15_RING_SEEDED_MASK[key_a]) != 0
    assert ds_a[4].view(torch.float32).item() > 0.0 and ds_a[5].view(torch.float32).item() > 0.0

    # Export via DDP-style wrapper to verify canonical name stripping, serialize via torch.save/load(weights_only=True).
    exported = a3d.export_s15_state(_FakeDDP(m_a))
    assert set(m_a.state_dict().keys()) == sd_keys_before, "export_s15_state must not alter state_dict keys"
    assert "attn" in exported["modules"]

    buf = io.BytesIO()
    torch.save(exported, buf)
    buf.seek(0)
    reloaded = torch.load(buf, map_location="cpu", weights_only=True)

    # Fork into a brand-new model (whose _s15_fp8_sdpa_amax_ring has NOT been created yet!).
    m_b = _ToyModel().to(dev)
    assert getattr(m_b.attn, "_s15_fp8_sdpa_amax_ring", None) is None
    m_b.load_state_dict(m_a.state_dict(), strict=True)
    n_restored = a3d.restore_s15_state(m_b, reloaded)
    assert n_restored == 1
    assert set(m_b.state_dict().keys()) == sd_keys_before, "restore_s15_state must not alter state_dict keys"

    ring_b = m_b.attn._s15_fp8_sdpa_amax_ring
    key_b = a3d._s15_ring_key(ring_b)
    ds_b = a3d._S15_DS_RINGS[key_b]
    assert torch.equal(ring_b, ring_a)
    assert a3d._S15_RING_SEEDED_MASK[key_b] == a3d._S15_RING_SEEDED_MASK[key_a]
    assert torch.equal(ds_b, ds_a)

    # Step 3 on uninterrupted m_a vs forked m_b must match!
    m_a.zero_grad(set_to_none=True)
    m_b.zero_grad(set_to_none=True)
    xa = xs[3].clone().requires_grad_(True)
    xb = xs[3].clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        oa = m_a(xa)
        ob = m_b(xb)
    oa.backward(dos[3])
    ob.backward(dos[3])

    assert torch.equal(oa, ob), "Forward output must be bitwise identical after S15 state restore"
    assert torch.equal(ring_b, ring_a), "Post-step amax_ring must be bitwise identical"
    assert torch.equal(ds_b, ds_a), "Post-step dS ring must be bitwise identical"
    dx_cos = F.cosine_similarity(xa.grad.float().flatten(), xb.grad.float().flatten(), dim=0).item()
    assert dx_cos > 0.99999, f"Fork-resumed dx cosine mismatch: {dx_cos}"
    assert a3d.restore_s15_state(m_b, None) == 0


# =============================================================================
# 4. [CARBON P3-1 / #1002] Standalone _NVFP4GluonReLU2MLPFn Kill-Switch Sync
# =============================================================================


def test_standalone_gluon_mlp_fn_respects_fwd_col_sr_kill_switch() -> None:
    """Standalone `_NVFP4GluonReLU2MLPFn` must propagate `_fwd_col_sr(use_bwd_sr)` to all forward col quantizers."""
    dev = _require_cuda()
    if not nv4_gluon.is_nvfp4_gluon_sm103_available(dev):
        pytest.skip("Blackwell sm_103 Gluon NVFP4 required")

    M, K, N_ff = 256, 256, 512
    torch.manual_seed(1036)
    x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
    w1 = torch.randn((N_ff, K), device=dev, dtype=torch.bfloat16) * 0.05
    w2 = torch.randn((K, N_ff), device=dev, dtype=torch.bfloat16) * 0.05
    dy = torch.randn((M, K), device=dev, dtype=torch.bfloat16)

    prev = nv4_mlp.set_nvfp4_fwd_col_sr(True)
    try:
        for flag in (True, False):
            nv4_mlp.set_nvfp4_fwd_col_sr(flag)
            ring = nv4_mlp.create_nvfp4_amax_ring(dev)
            # Warmup step 0 to seed ring so step 1 exercises both delayed Triton sites (x, w1, w2) and Gluon fwd (a).
            for step in range(2):
                delayed_calls: list[tuple[int, bool, bool]] = []
                gluon_fwd_calls: list[bool] = []
                orig_delayed = nv4_gluon._nvfp4_single_load_delayed_v1
                orig_gfwd = nv4_gluon.nvfp4_gluon_w1_relu2_quant_fwd

                def _spy_delayed(*args, **kwargs):
                    site_idx = int(args[3])
                    auto_sr = bool(args[8])
                    use_sr_col = bool(kwargs.get("use_sr_col", args[13] if len(args) > 13 else False))
                    delayed_calls.append((site_idx, auto_sr, use_sr_col))
                    return orig_delayed(*args, **kwargs)

                def _spy_gfwd(*args, **kwargs):
                    gluon_fwd_calls.append(bool(kwargs.get("use_sr_col", False)))
                    return orig_gfwd(*args, **kwargs)

                xs = x.clone().requires_grad_(True)
                w1s = w1.clone().requires_grad_(True)
                w2s = w2.clone().requires_grad_(True)
                with (
                    mock.patch.object(nv4_gluon, "_nvfp4_single_load_delayed_v1", side_effect=_spy_delayed),
                    mock.patch.object(nv4_gluon, "nvfp4_gluon_w1_relu2_quant_fwd", side_effect=_spy_gfwd),
                ):
                    y = nv4_gluon._NVFP4GluonReLU2MLPFn.apply(
                        xs, w1s, w2s, ring,
                        True, True, True, True, True,
                        nv4_mlp.DEFAULT_SITE_HEADROOMS,
                        True, True, True,
                    )
                    y.backward(dy)
                # Forward sites: SITE_X (0), SITE_W1 (1), SITE_W2 (2) (+ SITE_A (3) on step 0 fallback)
                fwd_sites = [c for c in delayed_calls if c[0] in (nv4_mlp.SITE_X, nv4_mlp.SITE_W1, nv4_mlp.SITE_W2, nv4_mlp.SITE_A)]
                assert len(fwd_sites) >= 3
                for site_idx, auto_sr, use_sr_col in fwd_sites:
                    assert auto_sr is True, f"site {site_idx} must set auto_sr=True for fresh SR seeds"
                    assert use_sr_col is flag, f"flag={flag} step={step} site={site_idx}: got use_sr_col={use_sr_col}"
                if step == 1:
                    assert gluon_fwd_calls == [flag], f"flag={flag}: gluon fwd got {gluon_fwd_calls}"
                assert torch.isfinite(y).all() and torch.isfinite(xs.grad).all()
                assert torch.isfinite(w1s.grad).all() and torch.isfinite(w2s.grad).all()

        # Also verify non-delayed path (amax_ring=None) respects kill switch via _nvfp4_quant_dual_auto_sr_v1.
        for flag in (True, False):
            nv4_mlp.set_nvfp4_fwd_col_sr(flag)
            auto_calls: list[bool] = []
            orig_auto = nv4_gluon._nvfp4_quant_dual_auto_sr_v1

            def _spy_auto(*args, **kwargs):
                use_sr_col = bool(kwargs.get("use_sr_col", args[7] if len(args) > 7 else False))
                auto_calls.append(use_sr_col)
                return orig_auto(*args, **kwargs)

            xs = x.clone().requires_grad_(True)
            w1s = w1.clone().requires_grad_(True)
            w2s = w2.clone().requires_grad_(True)
            with mock.patch.object(nv4_gluon, "_nvfp4_quant_dual_auto_sr_v1", side_effect=_spy_auto):
                y = nv4_gluon._NVFP4GluonReLU2MLPFn.apply(
                    xs, w1s, w2s, None,
                    True, True, False, False, False,
                    nv4_mlp.DEFAULT_SITE_HEADROOMS,
                    True, True, True,
                )
                y.backward(dy)
            # First 4 calls are forward operands (x, w1, w2, h_pre); all must match `flag`.
            assert len(auto_calls) >= 4
            assert auto_calls[:4] == [flag, flag, flag, flag], f"non-delayed flag={flag}: {auto_calls[:4]}"
    finally:
        nv4_mlp.set_nvfp4_fwd_col_sr(prev)
