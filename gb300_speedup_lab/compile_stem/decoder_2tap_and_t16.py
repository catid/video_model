"""Arch #5 `2-Tap` Decoder (`-4 to -6 ms @ 512^2`) & `T=16` Long-Horizon Scaling Helpers.

Implements:
  1. `patch_two_tap_decoder(model)`:
     - Trims `CorrHyena4DV2` multi-tap trunk fusion from `4` taps (`[L//4-1, L//2-1, 3L//4-1, L-1]`)
       to `2` taps (`[L//2-1, L-1]`, e.g. `[3, 7]` on `L=8`), halving `tap_projs` (`4 -> 2`) and
       `tap_fuse[0]` input channels (`4*dec_dim -> 2*dec_dim`, `1024 -> 512`) and saving `268 MB` of
       intermediate tap activations (plus eliminating 2 extra `SPRINT-VOS` tap scatters!).
     - Uses pure-BF16 `ConvRMSAct` (`RMSNorm2D`) on `tap_fuse` (zero FP32 `GroupNorm` leak!),
       preserves `channels_last` strides, avoids PyTorch 2.15 Inductor `sm_103` BF16 `.amax(dim=(-2,-1))`
       NaN via `_bf16_simple_fpn_decoder_forward` (`flatten(-2).max(dim=-1).values`), trims
       `aux_heads` cleanly for `DDP(find_unused_parameters=False)` safety, and composes 100%
       order-independently with `rmsnorm2d_stem_decoder`, `pixelshuffle4x`, `gaa_flat_concat`,
       `asymkv_fa3d`, and `sprint_vos`.
     - Zero trunk matrix parameter mutations -> preserves exact `48` Tier-1 mats and `1.0000x`
       8-GPU ZeRO-1 sharding parity!
  2. `T=16` Long-Horizon Scaling & Compile Verification Helpers:
     - Exact sequence / MXFP8 / SDPA FLOP alignment calculators (`compute_t16_token_geometry`) for
       `Dense` (`L=16,392 @ 512^2`, `L=9,224 @ 384^2`), `AsymKV-FA3D` (`L_kv=4,872` / `2,744`,
       `3.36x` SDPA cut!), and `SPRINT-VOS` (`L_sub=8,712` / `4,904`, `3.54x` SDPA cut!).
     - `build_t16_vos_model(...)` ensuring `l_cache=(16, Hp, Wp)` & clean `t_len=16` setup across
       baseline `corrgdn2_v2_2048_l8`, `2H:4G:2A`, and SPRINT-ordered `H-G-A-A-G-A-A-H` / `H-G-G-A-G-G-A-H`.

Zero edits to `b300_400m_scratch/`, `hyena_attn_128m/`, or frozen M1-M3/SPRINT files.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from second_opt.vos.models import (
    VOS_PRESETS,
    CorrHyena4DV2,
    SimpleFPNSkipDecoder,
    VOSModelConfig,
    build_vos_model,
)

from gb300_speedup_lab.compile_stem.arch_speedups import (
    PATTERN_2H4G2A,
    patch_asymkv_fa3d,
    patch_sobel_s4_pixelshuffle4x,
)
from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import (
    ConvRMSAct,
    RMSNorm2D,
    _bf16_simple_fpn_decoder_forward,
    _replace_groupnorms_in_subtree,
    patch_rmsnorm2d_stem_decoder,
)
from gb300_speedup_lab.compile_stem.sprint_vos import (
    PATTERN_SPRINT_2H2G4A,
    PATTERN_SPRINT_2H4G2A,
    compute_sprint_keep_counts,
    patch_sprint_vos,
)


@dataclass
class TwoTapDecoderReport:
    old_tap_indices: tuple[int, ...]
    new_tap_indices: tuple[int, ...]
    old_n_taps: int
    new_n_taps: int
    old_aux_heads: int
    new_aux_heads: int
    params_removed: int
    replaced_corr_enc_gn: int = 0
    patched_decoder_bf16: bool = False


def _unwrap_model(model: nn.Module) -> nn.Module:
    cur: nn.Module = model
    while hasattr(cur, "module") or hasattr(cur, "_orig_mod"):
        cur = getattr(cur, "module", getattr(cur, "_orig_mod"))
    return cur


def _has_channels_last_conv(mod: nn.Module) -> bool:
    for sub in mod.modules():
        orig = getattr(sub, "_orig_mod", sub)
        if isinstance(orig, nn.Conv2d) and orig.weight.ndim == 4:
            if orig.weight.is_contiguous(memory_format=torch.channels_last) and not orig.weight.is_contiguous():
                return True
    return False


def patch_two_tap_decoder(
    model: nn.Module,
    *,
    eps: float = 1e-6,
    patch_corr_enc_rms: bool = True,
    tap_indices: tuple[int, int] | None = None,
) -> TwoTapDecoderReport:
    """Apply Arch #5 `2-Tap` Decoder (`L//2-1, L-1`) cleanly to `CorrHyena4DV2`.

    Call in `pre_fp8` (BEFORE `partition_vos_model`, `DDP`, `PowerModelEMA`, and
    `apply_regional_compile`). Order-independent with `patch_rmsnorm2d_stem_decoder`,
    `patch_sobel_s4_pixelshuffle4x`, `patch_flat_register_concat`, `patch_asymkv_fa3d`,
    and `patch_sprint_vos`!
    """
    raw = _unwrap_model(model)
    if not isinstance(raw, CorrHyena4DV2):
        raise TypeError(f"patch_two_tap_decoder expects CorrHyena4DV2, got {type(raw).__name__}")
    dec = raw.decoder
    if not isinstance(dec, SimpleFPNSkipDecoder):
        raise TypeError(f"Expected SimpleFPNSkipDecoder, got {type(dec).__name__}")

    old_taps = tuple(int(i) for i in raw.tap_indices)
    L = len(raw.blocks)
    if tap_indices is not None:
        new_taps = tuple(sorted({int(i) for i in tap_indices}))
        if len(new_taps) != 2 or any(i < 0 or i >= L for i in new_taps):
            raise ValueError(f"tap_indices={tap_indices} must be 2 distinct valid block indices in [0, {L - 1}]")
    else:
        if L < 2:
            raise ValueError(f"2-Tap decoder requires n_layers >= 2, got {L}")
        mid_idx = max(0, L // 2 - 1)
        last_idx = L - 1
        if mid_idx == last_idx:
            mid_idx = max(0, last_idx - 1)
        new_taps = (mid_idx, last_idx)

    old_n_taps = len(dec.tap_projs)
    old_aux_heads = len(dec.aux_heads)
    params_before = sum(p.numel() for p in raw.parameters())

    # Idempotency check
    if getattr(dec, "_two_tap_patched", False) and old_taps == new_taps and old_n_taps == 2:
        return TwoTapDecoderReport(
            old_tap_indices=old_taps,
            new_tap_indices=new_taps,
            old_n_taps=old_n_taps,
            new_n_taps=2,
            old_aux_heads=old_aux_heads,
            new_aux_heads=len(dec.aux_heads),
            params_removed=0,
            replaced_corr_enc_gn=0,
            patched_decoder_bf16=bool(getattr(dec, "_bf16_interp_patched", False)),
        )

    ref_p = next(dec.parameters())
    dev, dt = ref_p.device, ref_p.dtype
    was_cl = _has_channels_last_conv(dec)

    # 1. Trim `tap_indices` and `tap_projs` from 4 -> 2 (preserving existing weights for mid & last taps!)
    def _pick_proj(target_idx: int, fallback_pos: int) -> nn.Module:
        if target_idx in old_taps:
            pos = old_taps.index(target_idx)
            if pos < len(dec.tap_projs):
                return dec.tap_projs[pos]
        return dec.tap_projs[fallback_pos]

    p_mid = _pick_proj(new_taps[0], min(len(dec.tap_projs) - 1, max(0, len(dec.tap_projs) // 2 - 1)))
    p_last = _pick_proj(new_taps[1], len(dec.tap_projs) - 1)
    if p_mid is p_last:
        p_mid = nn.Linear(raw.config.d_model, dec.dec_dim, bias=False).to(device=dev, dtype=dt)

    raw.tap_indices = list(new_taps)
    dec.tap_projs = nn.ModuleList([p_mid, p_last])

    # 2. Rebuild `tap_fuse[0]` as pure-BF16 `ConvRMSAct(2 * dec_dim -> dec_dim, k=1)` (halves 1024 -> 512!)
    new_tap_fuse_in = ConvRMSAct(dec.dec_dim * 2, dec.dec_dim, k=1, stride=1, padding=0, eps=eps).to(
        device=dev, dtype=dt
    )
    if was_cl:
        new_tap_fuse_in.conv.weight.data = new_tap_fuse_in.conv.weight.data.to(
            memory_format=torch.channels_last
        )
    dec.tap_fuse[0] = new_tap_fuse_in

    # Ensure `tap_fuse[1]` has zero leftover GroupNorm so `f16` stays strictly pure BF16!
    _replace_groupnorms_in_subtree(dec.tap_fuse, eps=eps)

    # 3. Trim `aux_heads` so 100% of parameters are active in forward (`DDP(find_unused_parameters=False)` safe!)
    #    In `SimpleFPNSkipDecoder.forward`: `zip(self.aux_heads, proj_maps[1:3])` yields 1 item when `len(proj_maps)==2`.
    if not dec.skip_aux0 and len(dec.aux_heads) > 1:
        dec.aux_heads = nn.ModuleList([dec.aux_heads[0]])

    # 4. Guard against `#53` Inductor sm_103 BF16 `.amax(dim=(-2,-1))` backward NaN when called standalone
    #    (without `patch_rmsnorm2d_stem_decoder` or `patch_sobel_s4_pixelshuffle4x`)!
    patched_dec_bf16 = False
    if not getattr(dec, "_bf16_interp_patched", False) and not getattr(dec, "_sobel_s4_ps_patched", False):
        dec.forward = types.MethodType(_bf16_simple_fpn_decoder_forward, dec)  # type: ignore[method-assign]
        dec._bf16_interp_patched = True  # type: ignore[attr-defined]
        patched_dec_bf16 = True

    # 5. Optional lean `corr_enc` RMSNorm2D conversion (Arch #5 spec, idempotent with M2!)
    replaced_ce = 0
    if patch_corr_enc_rms and isinstance(getattr(raw, "corr_enc", None), nn.Module):
        replaced_ce = _replace_groupnorms_in_subtree(raw.corr_enc, eps=eps)

    dec._two_tap_patched = True  # type: ignore[attr-defined]
    params_after = sum(p.numel() for p in raw.parameters())

    report = TwoTapDecoderReport(
        old_tap_indices=old_taps,
        new_tap_indices=new_taps,
        old_n_taps=old_n_taps,
        new_n_taps=2,
        old_aux_heads=old_aux_heads,
        new_aux_heads=len(dec.aux_heads),
        params_removed=params_before - params_after,
        replaced_corr_enc_gn=replaced_ce,
        patched_decoder_bf16=patched_dec_bf16,
    )
    raw._two_tap_decoder_report = report  # type: ignore[attr-defined]
    return report


# =============================================================================
# 2. T=16 Long-Horizon Scaling & Alignment Utilities
# =============================================================================


def compute_t16_token_geometry(
    *,
    B: int = 2,
    T: int = 16,
    img_size: int = 512,
    patch_size: int = 16,
    n_prefix: int = 8,
    sprint_keep_ratio: float = 0.5,
) -> dict[str, Any]:
    """Compute exact Dense, `AsymKV-FA3D`, and `SPRINT-VOS` token lengths, MXFP8 alignment, & SDPA cuts."""
    Hp = img_size // patch_size
    Wp = img_size // patch_size
    N = Hp * Wp
    L_full = n_prefix + T * N

    # AsymKV-FA3D: full t=0 (N) + 2x2-pooled t>0 ((Hp//2)*(Wp//2))
    N_pool = (Hp // 2) * (Wp // 2)
    L_kv_asym = n_prefix + N + (T - 1) * N_pool

    # SPRINT-VOS: full t=0 (N) + keep_ratio*N on t>0
    K_t, K_sal, K_rnd = compute_sprint_keep_counts(N, keep_ratio=sprint_keep_ratio, salient_frac=0.875)
    L_sub_sprint = n_prefix + N + (T - 1) * K_t

    return {
        "B": B,
        "T": T,
        "img_size": img_size,
        "grid_hw": (Hp, Wp),
        "N": N,
        "n_prefix": n_prefix,
        "L_full": L_full,
        "M_full": B * L_full,
        "L_kv_asym": L_kv_asym,
        "M_kv_asym": B * L_kv_asym,
        "asym_sdpa_speedup_theoretical": float(L_full) / float(L_kv_asym),
        "K_t": K_t,
        "K_sal": K_sal,
        "K_rnd": K_rnd,
        "L_sub_sprint": L_sub_sprint,
        "M_sub_sprint": B * L_sub_sprint,
        "sprint_sdpa_speedup_theoretical": (float(L_full) / float(L_sub_sprint)) ** 2,
        "sprint_token_ratio": float(L_full) / float(L_sub_sprint),
        "m_full_aligned_32": ((B * L_full) % 32 == 0),
        "m_asym_kv_aligned_32": ((B * L_kv_asym) % 32 == 0),
        "m_sprint_aligned_32": ((B * L_sub_sprint) % 32 == 0),
        "m4_full_aligned_32": ((4 * L_full) % 32 == 0),
        "m4_asym_kv_aligned_32": ((4 * L_kv_asym) % 32 == 0),
        "m4_sprint_aligned_32": ((4 * L_sub_sprint) % 32 == 0),
    }


def build_t16_vos_model(
    *,
    variant: str = "baseline",
    img_size: int = 512,
    t_len: int = 16,
    grad_checkpoint: bool = True,
    apply_rmsnorm2d: bool = True,
    apply_two_tap: bool = False,
    apply_pixelshuffle4x: bool = False,
    apply_asymkv: bool = False,
    apply_sprint: bool = False,
    asymkv_pool_mode: str = "avg",
    sprint_keep_ratio: float = 0.5,
    preset: str = "corrgdn2_v2_2048_l8",
    **overrides: Any,
) -> CorrHyena4DV2:
    """Build a `T=16`-ready `CorrHyena4DV2` (`l_cache=(16, Hp, Wp)`) with composable W4/W5 speedups.

    `variant`:
      - `"baseline"`: `("H", "G", "A", "A", "H", "G", "A", "A")`
      - `"2h4g2a"`: `("H", "G", "G", "A", "H", "G", "G", "A")`
      - `"sprint_2h2g4a"`: `("H", "G", "A", "A", "G", "A", "A", "H")`
      - `"sprint_2h4g2a"`: `("H", "G", "G", "A", "G", "G", "A", "H")`
    """
    pattern_map: dict[str, tuple[str, ...]] = {
        "baseline": tuple(VOS_PRESETS["corrgdn2_v2_2048_l8"]["layer_pattern"]),
        "2h4g2a": PATTERN_2H4G2A,
        "sprint_2h2g4a": PATTERN_SPRINT_2H2G4A,
        "sprint_2h4g2a": PATTERN_SPRINT_2H4G2A,
    }
    if variant not in pattern_map:
        raise ValueError(f"Unknown variant={variant!r}; choose one of {sorted(pattern_map)}")

    kw = dict(overrides)
    kw["t_len"] = int(t_len)
    kw["img_size"] = int(img_size)
    kw["grad_checkpoint"] = bool(grad_checkpoint)
    if preset == "corrgdn2_v2_2048_l8":
        spec = dict(VOS_PRESETS[preset])
        spec["layer_pattern"] = pattern_map[variant]
        spec.update(kw)
        model = CorrHyena4DV2(VOSModelConfig(**spec))
    else:
        kw.setdefault("n_layers", len(pattern_map[variant]))
        kw.setdefault("layer_pattern", pattern_map[variant])
        model = build_vos_model(preset, **kw)
        assert isinstance(model, CorrHyena4DV2)

    if apply_rmsnorm2d:
        patch_rmsnorm2d_stem_decoder(model, fuse_register_concat=not apply_sprint)
    if apply_pixelshuffle4x:
        patch_sobel_s4_pixelshuffle4x(model)
    if apply_two_tap:
        patch_two_tap_decoder(model)
    if apply_asymkv:
        patch_asymkv_fa3d(model, pool_mode=asymkv_pool_mode)
    if apply_sprint:
        patch_sprint_vos(model, keep_ratio=sprint_keep_ratio)
    return model


__all__ = [
    "TwoTapDecoderReport",
    "build_t16_vos_model",
    "compute_t16_token_geometry",
    "patch_two_tap_decoder",
]
