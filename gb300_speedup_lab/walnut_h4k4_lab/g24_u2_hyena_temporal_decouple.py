#!/usr/bin/env python3
"""Task G24-C: Clean stackable upstream patch + zero-edit runtime drop-in for `U1 + U2 + U8`.

Addresses the three root causes of `512 -> 1024` and `T=16 -> T=24/32` fork-resume / stage-transition drift:
  * **U1 (`rope_ref_hw` persistence & 2D-RoPE cache refresh):**
    - Persists `rope_ref_hw: tuple[int, int] | None` in `VOSModelConfig` / checkpoint `model_config` / `fork_meta.json`
      and restores donor `(H // patch_size, W // patch_size)` before `torch.compile` / `DDP` on fork-resume & eval,
      eliminating the `2.032x` (`63/31`) spatial RoPE phase jump (`max |d_cos| = 1.9990`).
    - Fixes `_RoPECacheMixin.set_fov_norm_rope` so `use_2d_rope` mixers (`FrameChunkGatedDeltaNet2` `G` blocks and
      `YaadETTTMemoryBlock` `Y` blocks) refresh `_default_rope_cos` / `_default_rope_sin` alongside `use_3d_rope`
      `FlashAttention3D` `A` blocks.
  * **U2 (`HyenaND3D` temporal SIREN decoupling & immutable `base_l_cache`):**
    - Decouples `TemporalKernel1D` from spatial `shared_omega_0_max` when `hyena_temporal_decouple=True`, making
      1D temporal SIREN frequencies & `pos_linear._lr_scale` invariant to spatial `(H, W)` (`512^2` vs `1024^2`).
    - Separates immutable SIREN/Gaussian construction geometry `(hyena_base_l_cache, hyena_base_omega_0_max,
      hyena_temporal_decouple)` from runtime `(T, H, W)` FFT/crop with **0 new persistent `state_dict` buffers**
      (`strict=True` compatible!).
    - Defaults missing `hyena_temporal_decouple` in legacy `A1/A5/A6/F_v3` `model_config` to `False` (legacy
      `shared_omega_0_max` at donor `(t_len, img_size // patch_size, img_size // patch_size)`), eliminating silent
      `2.03x` / `4.10x` temporal frequency drift under `load_state_dict(..., strict=True)`.
  * **U8 (`SyntheticT16BatchAdapter` rank-uniform `T=24/32` gate & non-clamping `eff_t > 16` synthesis):**
    - Gates `real_t16_prefetcher` eligibility on `native_clip_t >= target_t` **before** drawing rank-local `_mix_gen`
      (and falls back cleanly if a dynamic prefetcher yields `T < target_t`), asserting `out.frames.shape[1] == target_t`
      on every rank so `T=16` real clips never leak into `T=24/32` DDP steps.
    - Replaces clamped linear index ramps in generalized `eff_t != 16` (`T=24/32`) across Mode-0, Mode-1, Mode-2
      (`MODE_CUT_REENTRY`), Mode-3, and donor `T_b` in **both** Triton and PyTorch reference paths with smooth
      bounded ping-pong traversal (zero static frame-7 clamps), while keeping `IS_T16` (`eff_t == 16`) bit-exact.
"""

from __future__ import annotations

import hashlib
import math
import sys
import threading
import types
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TOUCHED: tuple[str, ...] = (
    "g24_u2_hyena_temporal_decouple.py",
    "g24_u2_hyena_temporal_decouple_upstream.patch",
    "tests/test_g24_u2_hyena_temporal_decouple.py",
)
PATCH_NAME: str = "g24_u2_hyena_temporal_decouple_upstream.patch"
PATCH_STACK: tuple[str, ...] = (
    "g18_upstream_inference_mode_cache_fixes.patch",
    "g19_phase6_hygiene_and_manifest.patch",
    "g20_pre_mem_vis_head.patch",
    "g22_upstream_fork_parity.patch",
    "g23_mxfp8_m_align_upstream.patch",
)


def files_sha256() -> dict[str, str]:
    """Return SHA-256 digests of the 3 G24-C deliverable files under `walnut_h4k4_lab/`."""
    return {
        rel: hashlib.sha256((_HERE / rel).read_bytes()).hexdigest()
        for rel in TOUCHED
        if (_HERE / rel).is_file()
    }


class _InstallHandle:
    """Reversible handle / context manager for G24-C runtime monkey-patches."""

    def __init__(self, undo_fn: Callable[[], None], info: dict[str, Any] | None = None) -> None:
        self._undo_fn: Callable[[], None] | None = undo_fn
        self.info: dict[str, Any] = dict(info or {})

    def remove(self) -> None:
        fn, self._undo_fn = self._undo_fn, None
        if fn is not None:
            fn()

    def __enter__(self) -> _InstallHandle:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.remove()


# =============================================================================
# 1. U1 — `_RoPECacheMixin` 2D-RoPE refresh fix & `rope_ref_hw` locking
# =============================================================================

_ROPE_PATCH_LOCK = threading.Lock()
_ROPE_PATCH_COUNT = 0
_ORIG_SET_FOV_NORM_ROPE: Any = None


def patch_rope_cache_mixin_2d_refresh() -> _InstallHandle:
    """Ensure `_RoPECacheMixin.set_fov_norm_rope` refreshes `_default_rope_cos/sin` on `use_2d_rope` modules (`GDN2`/`Yaad`)."""
    from second_opt.vos import attention_3d as a3d

    global _ROPE_PATCH_COUNT, _ORIG_SET_FOV_NORM_ROPE

    def _patched_set_fov_norm_rope(
        self: Any,
        enabled: bool,
        ref_hw: tuple[int, int] | None = None,
    ) -> None:
        self._fov_norm_rope = bool(enabled)
        if ref_hw is not None:
            self._rope_ref_hw = (int(ref_hw[0]), int(ref_hw[1]))
        elif self._fov_norm_rope and self._rope_ref_hw is None:
            if getattr(self, "_default_grid_thw", None) is not None:
                dgrid = self._default_grid_thw
                assert dgrid is not None
                self._rope_ref_hw = (int(dgrid[1]), int(dgrid[2]))
            else:
                self._rope_ref_hw = (32, 32)
        self._rope_tables.clear()
        if hasattr(self, "_asym_rope_tables"):
            self._asym_rope_tables.clear()
        if (
            (getattr(self, "use_3d_rope", False) or getattr(self, "use_2d_rope", False))
            and getattr(self, "_default_grid_thw", None) is not None
            and hasattr(self, "_default_rope_cos")
        ):
            dgrid = self._default_grid_thw
            assert dgrid is not None
            eff_ref_hw = self._rope_ref_hw if self._fov_norm_rope else None
            norm_ref = None if (eff_ref_hw is None or eff_ref_hw == (dgrid[1], dgrid[2])) else eff_ref_hw
            if norm_ref != getattr(self, "_default_rope_ref_hw", None):
                dev = self._default_rope_cos.device
                with torch.inference_mode(False), torch.no_grad():
                    cos, sin = a3d.build_3d_rope_cos_sin(
                        dgrid,
                        self.head_dim,
                        rope_dims=self.rope_dims,
                        rope_mode=self.rope_mode,
                        rope_theta=self.rope_theta,
                        temporal_theta=self.temporal_theta,
                        temporal_rope=self.temporal_rope,
                        ref_hw=norm_ref,
                        device=dev,
                    )
                self._default_rope_cos.copy_(cos)
                self._default_rope_sin.copy_(sin)
                self._default_rope_ref_hw = norm_ref

    with _ROPE_PATCH_LOCK:
        if _ROPE_PATCH_COUNT == 0:
            _ORIG_SET_FOV_NORM_ROPE = a3d._RoPECacheMixin.set_fov_norm_rope
            a3d._RoPECacheMixin.set_fov_norm_rope = _patched_set_fov_norm_rope  # type: ignore[method-assign]
        _ROPE_PATCH_COUNT += 1

    def _undo() -> None:
        global _ROPE_PATCH_COUNT, _ORIG_SET_FOV_NORM_ROPE
        with _ROPE_PATCH_LOCK:
            _ROPE_PATCH_COUNT -= 1
            if _ROPE_PATCH_COUNT == 0 and _ORIG_SET_FOV_NORM_ROPE is not None:
                a3d._RoPECacheMixin.set_fov_norm_rope = _ORIG_SET_FOV_NORM_ROPE  # type: ignore[method-assign]
                _ORIG_SET_FOV_NORM_ROPE = None

    return _InstallHandle(_undo, {"patched": "_RoPECacheMixin.set_fov_norm_rope"})


# =============================================================================
# 2. U2 — `HyenaND3D` Temporal Decouple & Immutable Base Geometry (`0` new keys)
# =============================================================================


def _validate_positive_finite(val: float, name: str) -> float:
    fval = float(val)
    if not (math.isfinite(fval) and fval > 0.0):
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return fval


def set_hyena_module_base_geometry(
    hyena_mod: nn.Module,
    base_l_cache: tuple[int, int, int],
    *,
    temporal_decouple: bool | None = None,
    spatial_omega_0_max: float | None = None,
    temporal_omega_0_max: float | None = None,
    rescale_fresh_init: bool = False,
) -> None:
    """Update a single `HyenaND3D` module's SIREN/Gaussian geometry on patched OR unpatched upstream."""
    new_base = (int(base_l_cache[0]), int(base_l_cache[1]), int(base_l_cache[2]))
    if len(new_base) != 3 or any(v < 1 for v in new_base) or max(new_base) < 2:
        raise ValueError(f"base_l_cache must be 3 ints >= 1 with max >= 2, got {base_l_cache}")
    val_sp_omega = (
        _validate_positive_finite(spatial_omega_0_max, "spatial_omega_0_max")
        if spatial_omega_0_max is not None
        else None
    )
    val_t_omega = (
        _validate_positive_finite(temporal_omega_0_max, "temporal_omega_0_max")
        if temporal_omega_0_max is not None
        else None
    )

    orig = getattr(hyena_mod, "_orig_mod", hyena_mod)
    if not hasattr(orig, "_construction_l_cache"):
        orig._construction_l_cache = (int(orig.l_cache[0]), int(orig.l_cache[1]), int(orig.l_cache[2]))  # type: ignore[attr-defined]
    native_fn = getattr(orig, "set_base_geometry", None)
    if callable(native_fn):
        native_fn(
            new_base,
            temporal_decouple=temporal_decouple,
            spatial_omega_0_max=val_sp_omega,
            temporal_omega_0_max=val_t_omega,
            rescale_fresh_init=rescale_fresh_init,
        )
        return

    is_factorized = getattr(orig, "spatial_temporal_mode", "3d") != "3d"
    spatial_l_cache = (1, new_base[1], new_base[2]) if is_factorized else new_base
    max_k = 2 * max(new_base[1], new_base[2]) - 1
    dim_factor = 1.0 if is_factorized else math.sqrt(3.0 / 2.0)
    m_scale = (max_k / 29.0) * dim_factor
    sp_max = val_sp_omega if val_sp_omega is not None else (12.0 * m_scale)
    sp_min = sp_max / 12.0

    kg = orig.kernel_gen
    old_sp_l = tuple(kg.l_cache)
    dev = kg.coord_t.device
    with torch.inference_mode(False), torch.no_grad():
        kg.l_cache = spatial_l_cache
        for ax, L in zip(("coord_t", "coord_h", "coord_w"), spatial_l_cache):
            coords_1d = (
                torch.zeros(1, dtype=torch.float32, device=dev)
                if L == 1
                else torch.linspace(-1.0, 1.0, 2 * L - 1, dtype=torch.float32, device=dev)
            )
            kg.register_buffer(ax, coords_1d, persistent=False)
        kg.coord_step_t = 1.0 / max(spatial_l_cache[0] - 1, 1)
        kg.coord_step_h = 1.0 / max(spatial_l_cache[1] - 1, 1)
        kg.coord_step_w = 1.0 / max(spatial_l_cache[2] - 1, 1)
        kg.omega_0_min = sp_min
        kg.omega_0_max = sp_max
        kg.omega_const_val = 2.0 * math.pi * sp_max
        kg.omega_0_const.fill_(kg.omega_const_val)
        if getattr(kg, "apply_lr_scale", True):
            lr_s = 1.0 / kg.omega_const_val
            kg.pos_linear.weight._lr_scale = lr_s
            kg.pos_linear.bias._lr_scale = lr_s
        if rescale_fresh_init:
            omega_blk = torch.linspace(sp_min, sp_max, kg.num_blocks, dtype=torch.float32, device=dev)
            scale_init = (omega_blk / sp_max).repeat_interleave(kg.hidden_dim // kg.num_blocks)
            kg.omega_0_scale.copy_(
                scale_init.clamp(kg.omega_scale_min, kg.omega_scale_max).to(dtype=kg.omega_0_scale.dtype)
            )
            if spatial_l_cache != old_sp_l:
                kg.out_linear.weight.mul_(math.sqrt(float(math.prod(old_sp_l)) / float(math.prod(spatial_l_cache))))

    mask_mod = orig.mask
    max_ks = 2 * max(spatial_l_cache) - 1
    min_atten = float(getattr(mask_mod, "_min_atten_step", 0.1))
    mask_mod.min_std = (2.0 / max(max_ks - 1, 1)) * math.sqrt(-1.0 / (2.0 * math.log(min_atten)))

    cur_dec = bool(getattr(orig, "temporal_decouple", False))
    if temporal_decouple is not None:
        cur_dec = bool(temporal_decouple)
    orig.temporal_decouple = cur_dec

    tk = getattr(orig, "temporal_kernel", None)
    if tk is not None:
        old_lt = int(tk.l_cache_t)
        new_lt = max(int(new_base[0]), 1)
        t_max_k = max(2 * new_lt - 1, 3)
        t_scale = t_max_k / 29.0
        t_min = max(0.5, 1.0 * t_scale)
        t_max = max(3.0, 12.0 * t_scale)
        eff_shared = (
            val_t_omega
            if val_t_omega is not None
            else (None if cur_dec else float(kg.omega_0_max))
        )
        t_dev = tk.coord_t.device
        with torch.inference_mode(False), torch.no_grad():
            tk.l_cache_t = new_lt
            ct_1d = (
                torch.zeros(1, dtype=torch.float32, device=t_dev)
                if new_lt == 1
                else torch.linspace(-1.0, 1.0, 2 * new_lt - 1, dtype=torch.float32, device=t_dev)
            )
            tk.register_buffer("coord_t", ct_1d, persistent=False)
            tk.coord_step = 1.0 / max(new_lt - 1, 1)
            tk.min_std = (2.0 / (t_max_k - 1)) * math.sqrt(-1.0 / (2.0 * math.log(0.1)))
            tk.local_omega_0_min = t_min
            tk.local_omega_0_max = t_max
            tk.omega_0_max = float(eff_shared if eff_shared is not None else t_max)
            tk.omega_const_val = 2.0 * math.pi * tk.omega_0_max
            tk.omega_0_const.fill_(tk.omega_const_val)
            if getattr(tk, "apply_lr_scale", True):
                t_lrs = 1.0 / tk.omega_const_val
                tk.pos_linear.weight._lr_scale = t_lrs
                tk.pos_linear.bias._lr_scale = t_lrs
            if rescale_fresh_init:
                t_blk = torch.linspace(t_min, t_max, tk.num_blocks, dtype=torch.float32, device=t_dev)
                t_sc_init = (t_blk / tk.omega_0_max).repeat_interleave(tk.hidden_dim // tk.num_blocks)
                tk.omega_0_scale.copy_(
                    t_sc_init.clamp(tk.omega_scale_min, tk.omega_scale_max).to(dtype=tk.omega_0_scale.dtype)
                )
                if new_lt != old_lt:
                    tk.out_linear.weight.mul_(math.sqrt(float(max(old_lt, 1)) / float(max(new_lt, 1))))

    orig.l_cache = new_base
    orig.base_l_cache = new_base
    if hasattr(orig, "clear_eval_filter_cache"):
        orig.clear_eval_filter_cache()


_G24C_CONFIG_KEYS: tuple[str, ...] = (
    "rope_ref_hw",
    "hyena_base_l_cache",
    "hyena_base_omega_0_max",
    "hyena_temporal_decouple",
)
_RECOGNIZED_MODEL_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "family",
        "preset",
        "preset_name",
        "img_size",
        "t_len",
        "patch_size",
        "d_model",
        "n_layers",
        "layer_pattern",
        "fov_norm_rope",
        *_G24C_CONFIG_KEYS,
    }
)
_CFG_PATCH_LOCK = threading.Lock()
_CFG_PATCH_COUNT = 0
_ORIG_CFG_TO_DICT: Any = None


def patch_vos_model_config_to_dict() -> _InstallHandle:
    """Reversibly patch unpatched `VOSModelConfig.to_dict` (thread-safe, refcounted) to export stamped G24-C fields."""
    from second_opt.vos.models import VOSModelConfig

    global _CFG_PATCH_COUNT, _ORIG_CFG_TO_DICT
    fields = getattr(VOSModelConfig, "__dataclass_fields__", None)
    if isinstance(fields, dict) and all(k in fields for k in _G24C_CONFIG_KEYS):
        return _InstallHandle(lambda: None, {"patched": "VOSModelConfig.to_dict (native)"})

    with _CFG_PATCH_LOCK:
        if _CFG_PATCH_COUNT == 0:
            _ORIG_CFG_TO_DICT = VOSModelConfig.to_dict
            base_fn = _ORIG_CFG_TO_DICT

            def _to_dict_with_g24c(self: Any) -> dict[str, Any]:
                out = dict(base_fn(self))
                inst_dict = getattr(self, "__dict__", {})
                for k in _G24C_CONFIG_KEYS:
                    if k in inst_dict:
                        out[k] = inst_dict[k]
                return out

            VOSModelConfig.to_dict = _to_dict_with_g24c  # type: ignore[method-assign]
        _CFG_PATCH_COUNT += 1

    def _undo() -> None:
        global _CFG_PATCH_COUNT, _ORIG_CFG_TO_DICT
        with _CFG_PATCH_LOCK:
            _CFG_PATCH_COUNT -= 1
            if _CFG_PATCH_COUNT == 0 and _ORIG_CFG_TO_DICT is not None:
                VOSModelConfig.to_dict = _ORIG_CFG_TO_DICT  # type: ignore[method-assign]
                _ORIG_CFG_TO_DICT = None

    return _InstallHandle(_undo, {"patched": "VOSModelConfig.to_dict"})


def _bind_instance_to_dict_g24c(cfg: Any) -> None:
    """Bind G24-C `to_dict` export onto a single `cfg` instance without permanently mutating `VOSModelConfig` globally."""
    fields = getattr(cfg, "__dataclass_fields__", None)
    if isinstance(fields, dict) and all(k in fields for k in _G24C_CONFIG_KEYS):
        return
    cls = type(cfg)
    with _CFG_PATCH_LOCK:
        base_fn = _ORIG_CFG_TO_DICT if _ORIG_CFG_TO_DICT is not None else cls.to_dict

    def _inst_to_dict(self: Any) -> dict[str, Any]:
        out = dict(base_fn(self))
        inst_dict = getattr(self, "__dict__", {})
        for k in _G24C_CONFIG_KEYS:
            if k in inst_dict:
                out[k] = inst_dict[k]
        return out

    cfg.to_dict = types.MethodType(_inst_to_dict, cfg)


def infer_checkpoint_coordinate_kwargs(
    ckpt_or_model_config: Mapping[str, Any] | None,
    *,
    default_patch_size: int = 16,
) -> dict[str, Any]:
    """Infer donor `(fov_norm_rope, rope_ref_hw, hyena_base_l_cache, hyena_base_omega_0_max, hyena_temporal_decouple)`."""
    if not isinstance(ckpt_or_model_config, Mapping) or not ckpt_or_model_config:
        return {}
    if "model_config" in ckpt_or_model_config:
        raw_mc = ckpt_or_model_config.get("model_config")
        if not isinstance(raw_mc, Mapping) or not raw_mc:
            return {}
        cfg_map: Mapping[str, Any] = raw_mc
    else:
        if any(isinstance(v, torch.Tensor) for v in ckpt_or_model_config.values()):
            return {}
        cfg_map = ckpt_or_model_config
    if not cfg_map or not (set(cfg_map.keys()) & _RECOGNIZED_MODEL_CONFIG_KEYS):
        return {}
    patch_sz = max(1, int(cfg_map.get("patch_size", default_patch_size) or default_patch_size))
    donor_img = int(cfg_map.get("img_size", 512) or 512)
    donor_t = int(cfg_map.get("t_len", 8) or 8)
    donor_hw = (max(2, donor_img // patch_sz), max(2, donor_img // patch_sz))
    donor_l_cache = (max(2, donor_t), donor_hw[0], donor_hw[1])
    fov_on = bool(cfg_map.get("fov_norm_rope", False))
    raw_ref = cfg_map.get("rope_ref_hw")
    rope_ref_hw: tuple[int, int] | None = (
        (int(raw_ref[0]), int(raw_ref[1]))
        if (isinstance(raw_ref, (list, tuple)) and len(raw_ref) == 2)
        else (donor_hw if fov_on else None)
    )
    raw_base = cfg_map.get("hyena_base_l_cache")
    hyena_base: tuple[int, int, int] = (
        (int(raw_base[0]), int(raw_base[1]), int(raw_base[2]))
        if (isinstance(raw_base, (list, tuple)) and len(raw_base) == 3)
        else donor_l_cache
    )
    raw_omega = cfg_map.get("hyena_base_omega_0_max")
    hyena_omega: float | None = (
        _validate_positive_finite(raw_omega, "hyena_base_omega_0_max") if raw_omega is not None else None
    )
    # Legacy A1/A5/A6/F_v3 checkpoints omit `hyena_temporal_decouple` -> default strictly to False (shared_omega_0_max)!
    if "hyena_temporal_decouple" in cfg_map and cfg_map["hyena_temporal_decouple"] is not None:
        temporal_decouple = bool(cfg_map["hyena_temporal_decouple"])
    else:
        temporal_decouple = False
    return {
        "fov_norm_rope": fov_on,
        "rope_ref_hw": rope_ref_hw,
        "hyena_base_l_cache": hyena_base,
        "hyena_base_omega_0_max": hyena_omega,
        "hyena_temporal_decouple": temporal_decouple,
    }


def apply_checkpoint_coordinate_geometry(
    model: nn.Module,
    ckpt_or_model_config: Mapping[str, Any] | None = None,
    *,
    fov_norm_rope: bool | None = None,
    rope_ref_hw: tuple[int, int] | None = None,
    hyena_base_l_cache: tuple[int, int, int] | None = None,
    hyena_base_omega_0_max: float | None = None,
    hyena_temporal_decouple: bool | None = None,
    rescale_fresh_init: bool = False,
) -> dict[str, Any]:
    """Apply U1 `rope_ref_hw` + U2 `hyena_base_l_cache` / `hyena_temporal_decouple` to a patched OR unpatched VOS model."""
    from second_opt.vos.attention_3d import _RoPECacheMixin
    from second_opt.vos.hyena_nd import HyenaND3D
    from second_opt.vos.models import unwrap_vos_model

    if hyena_base_omega_0_max is not None:
        _validate_positive_finite(hyena_base_omega_0_max, "hyena_base_omega_0_max")
    inferred = infer_checkpoint_coordinate_kwargs(ckpt_or_model_config)
    vos = unwrap_vos_model(model)
    cfg = vos.config
    cur_hp = max(2, int(cfg.img_size) // max(1, int(cfg.patch_size)))
    cur_wp = cur_hp
    cur_model_t = max(2, int(cfg.t_len))

    cfg_fov = bool(getattr(cfg, "fov_norm_rope", False))
    cfg_ref = getattr(cfg, "rope_ref_hw", None)
    cfg_base = getattr(cfg, "hyena_base_l_cache", None)
    cfg_omega = getattr(cfg, "hyena_base_omega_0_max", None)
    cfg_dec = bool(getattr(cfg, "hyena_temporal_decouple", False))

    eff_fov = bool(fov_norm_rope) if fov_norm_rope is not None else bool(inferred.get("fov_norm_rope", cfg_fov))
    eff_ref_raw = rope_ref_hw if rope_ref_hw is not None else inferred.get("rope_ref_hw", cfg_ref)
    eff_ref: tuple[int, int] | None = (
        (int(eff_ref_raw[0]), int(eff_ref_raw[1])) if eff_ref_raw is not None else ((cur_hp, cur_wp) if eff_fov else None)
    )
    eff_base_raw = (
        hyena_base_l_cache if hyena_base_l_cache is not None else inferred.get("hyena_base_l_cache", cfg_base)
    )
    eff_base: tuple[int, int, int] = (
        (int(eff_base_raw[0]), int(eff_base_raw[1]), int(eff_base_raw[2]))
        if eff_base_raw is not None
        else (cur_model_t, cur_hp, cur_wp)
    )
    if len(eff_base) != 3 or any(v < 1 for v in eff_base) or max(eff_base) < 2:
        raise ValueError(f"hyena_base_l_cache must be 3 ints >= 1 with max >= 2, got {eff_base}")
    eff_omega_raw = (
        hyena_base_omega_0_max
        if hyena_base_omega_0_max is not None
        else inferred.get("hyena_base_omega_0_max", cfg_omega)
    )
    eff_omega: float | None = (
        _validate_positive_finite(eff_omega_raw, "hyena_base_omega_0_max") if eff_omega_raw is not None else None
    )
    eff_decouple = (
        bool(hyena_temporal_decouple)
        if hyena_temporal_decouple is not None
        else bool(inferred.get("hyena_temporal_decouple", cfg_dec))
    )

    is_fixed_delta_grid = cfg.family == "delta_grid"
    fixed_delta_hw = (max(2, int(cfg.delta_grid_size)), max(2, int(cfg.delta_grid_size)))

    def _map_block_hw(orig_hw: tuple[int, int], target_hw: tuple[int, int]) -> tuple[int, int]:
        if is_fixed_delta_grid and orig_hw == fixed_delta_hw:
            return fixed_delta_hw
        return (
            max(2, round(float(target_hw[0]) * float(orig_hw[0]) / float(cur_hp))),
            max(2, round(float(target_hw[1]) * float(orig_hw[1]) / float(cur_wp))),
        )

    def _map_block_t(orig_t: int, target_t: int) -> int:
        if cfg.family == "stream_mem" or int(orig_t) != cur_model_t:
            return int(orig_t)
        return int(target_t)

    n_rope = 0
    n_hyena = 0
    seen: set[int] = set()
    with patch_rope_cache_mixin_2d_refresh():
        for mod in vos.modules():
            orig = getattr(mod, "_orig_mod", mod)
            if id(orig) in seen:
                continue
            seen.add(id(orig))
            if isinstance(orig, _RoPECacheMixin):
                if not hasattr(orig, "_construction_grid_thw"):
                    orig._construction_grid_thw = getattr(orig, "_default_grid_thw", None)  # type: ignore[attr-defined]
                dgrid = getattr(orig, "_construction_grid_thw", getattr(orig, "_default_grid_thw", None))
                mod_ref: tuple[int, int] | None = None
                if eff_ref is not None:
                    mod_ref = (
                        _map_block_hw((int(dgrid[1]), int(dgrid[2])), eff_ref)
                        if dgrid is not None
                        else eff_ref
                    )
                cur_mod_fov = bool(getattr(orig, "_fov_norm_rope", False))
                cur_mod_ref = getattr(orig, "_rope_ref_hw", None)
                if cur_mod_fov != eff_fov or (mod_ref is not None and cur_mod_ref != mod_ref):
                    orig.set_fov_norm_rope(eff_fov, ref_hw=mod_ref)
                n_rope += 1
            elif isinstance(orig, HyenaND3D):
                if not hasattr(orig, "_construction_l_cache"):
                    orig._construction_l_cache = (int(orig.l_cache[0]), int(orig.l_cache[1]), int(orig.l_cache[2]))  # type: ignore[attr-defined]
                c_lc = orig._construction_l_cache
                mod_bt = _map_block_t(int(c_lc[0]), int(eff_base[0]))
                mod_bhw = _map_block_hw((int(c_lc[1]), int(c_lc[2])), (eff_base[1], eff_base[2]))
                mod_base = (mod_bt, mod_bhw[0], mod_bhw[1])
                mod_omega = eff_omega if mod_bhw == (eff_base[1], eff_base[2]) else None
                is_fact = getattr(orig, "spatial_temporal_mode", "3d") != "3d"
                auto_sp_max = (
                    12.0
                    * ((2 * max(mod_base[1], mod_base[2]) - 1) / 29.0)
                    * (1.0 if is_fact else math.sqrt(3.0 / 2.0))
                )
                expected_sp_max = float(mod_omega) if mod_omega is not None else auto_sp_max
                need_omega = abs(float(orig.kernel_gen.omega_0_max) - expected_sp_max) > 1e-9
                if (
                    tuple(getattr(orig, "base_l_cache", orig.l_cache)) != mod_base
                    or bool(getattr(orig, "temporal_decouple", False)) != eff_decouple
                    or need_omega
                ):
                    set_hyena_module_base_geometry(
                        orig,
                        mod_base,
                        temporal_decouple=eff_decouple,
                        spatial_omega_0_max=mod_omega,
                        rescale_fresh_init=rescale_fresh_init,
                    )
                n_hyena += 1

    resolved_omega = eff_omega
    if resolved_omega is None:
        for mod in vos.modules():
            orig = getattr(mod, "_orig_mod", mod)
            if isinstance(orig, HyenaND3D) and (int(orig.l_cache[1]), int(orig.l_cache[2])) == (eff_base[1], eff_base[2]):
                resolved_omega = float(orig.kernel_gen.omega_0_max)
                break

    cfg.fov_norm_rope = eff_fov
    setattr(cfg, "rope_ref_hw", eff_ref)
    setattr(cfg, "hyena_base_l_cache", eff_base)
    setattr(cfg, "hyena_base_omega_0_max", eff_omega)
    setattr(cfg, "hyena_temporal_decouple", eff_decouple)
    _bind_instance_to_dict_g24c(cfg)
    return {
        "fov_norm_rope": eff_fov,
        "rope_ref_hw": eff_ref,
        "hyena_base_l_cache": eff_base,
        "hyena_base_omega_0_max": eff_omega,
        "resolved_spatial_omega_0_max": resolved_omega,
        "hyena_temporal_decouple": eff_decouple,
        "n_rope_modules": n_rope,
        "n_hyena_modules": n_hyena,
    }


def decouple_hyena_temporal_omega(
    model: nn.Module,
    *,
    base_l_cache: tuple[int, int, int] | None = None,
    rope_ref_hw: tuple[int, int] | None = None,
    rescale_fresh_init: bool = True,
) -> dict[str, Any]:
    """Enable U2 `hyena_temporal_decouple=True` (+ optional U1 `rope_ref_hw`) on a freshly built VOS model."""
    return apply_checkpoint_coordinate_geometry(
        model,
        None,
        rope_ref_hw=rope_ref_hw,
        hyena_base_l_cache=base_l_cache,
        hyena_temporal_decouple=True,
        rescale_fresh_init=rescale_fresh_init,
    )


def restore_checkpoint_strict(
    model: nn.Module,
    ckpt_blob: Mapping[str, Any],
    *,
    state_key: str = "auto",
    fov_norm_rope: bool | None = None,
    rope_ref_hw: tuple[int, int] | None = None,
    hyena_base_l_cache: tuple[int, int, int] | None = None,
    hyena_base_omega_0_max: float | None = None,
    hyena_temporal_decouple: bool | None = None,
) -> dict[str, Any]:
    """Synchronize donor U1/U2 coordinate geometry (when config metadata or explicit overrides exist) and load `state_dict` strictly."""
    from second_opt.vos.hyena_nd import invalidate_eval_filter_cache
    from second_opt.vos.models import unwrap_vos_model

    vos = unwrap_vos_model(model)
    inferred = infer_checkpoint_coordinate_kwargs(ckpt_blob)
    has_explicit_override = any(
        x is not None
        for x in (fov_norm_rope, rope_ref_hw, hyena_base_l_cache, hyena_base_omega_0_max, hyena_temporal_decouple)
    )
    if inferred or has_explicit_override:
        report = apply_checkpoint_coordinate_geometry(
            vos,
            ckpt_blob,
            fov_norm_rope=fov_norm_rope,
            rope_ref_hw=rope_ref_hw,
            hyena_base_l_cache=hyena_base_l_cache,
            hyena_base_omega_0_max=hyena_base_omega_0_max,
            hyena_temporal_decouple=hyena_temporal_decouple,
            rescale_fresh_init=False,
        )
    else:
        cfg = vos.config
        report = {
            "fov_norm_rope": bool(getattr(cfg, "fov_norm_rope", False)),
            "rope_ref_hw": getattr(cfg, "rope_ref_hw", None),
            "hyena_base_l_cache": getattr(cfg, "hyena_base_l_cache", None),
            "hyena_base_omega_0_max": getattr(cfg, "hyena_base_omega_0_max", None),
            "hyena_temporal_decouple": bool(getattr(cfg, "hyena_temporal_decouple", False)),
            "geometry_unchanged_no_ckpt_config": True,
        }
    if state_key == "auto":
        sd = ckpt_blob.get("model_state_dict") or ckpt_blob.get("ema_state_dict") or ckpt_blob
    else:
        sd = ckpt_blob[state_key]
    vos.load_state_dict(sd, strict=True)
    invalidate_eval_filter_cache(vos)
    return report


# =============================================================================
# 3. U8 — `SyntheticT16BatchAdapter` Horizon Gate & Non-Clamping `T=24/32`
# =============================================================================


def bounded_pingpong_index(pos: int, length: int) -> int:
    """Map integer `pos >= 0` onto `[0, length - 1]` via smooth zero-duplicate ping-pong reflection."""
    if length <= 1:
        return 0
    period = max(1, 2 * (length - 1))
    c = int(pos) % period
    return c if c < length else (2 * (length - 1) - c)


_U8_PATCH_LOCK = threading.Lock()
_U8_PATCH_COUNT = 0
_U8_SAVED: dict[str, Any] = {}


def _build_u8_triton_recipe_kernel() -> Any:
    """Compile-ready Triton recipe kernel with U8 bounded ping-pong on generalized `IS_T16 == False` horizons."""
    import triton
    import triton.language as tl

    @triton.jit
    def _u8_synth_t16_build_recipe_kernel(
        rand_u_ptr,
        stats_a_ptr,
        bbox_a_ptr,
        stats_b_ptr,
        valid_a_u8_ptr,
        op_i32_ptr,
        fp_ptr,
        mode_ids_ptr,
        valid_out_u8_ptr,
        occ_forced_u8_ptr,
        is_cross_u8_ptr,
        pre_area_ptr,
        post_area_ptr,
        B, T_in, T_b, T_out, H, W, donor_shift,
        p0, p01, p012,
        p_cut, p_cut_pan,
        max_scale_delta, max_shift, max_lum_delta,
        crossing_max_shift, crossing_scale_min, crossing_scale_max,
        g_pre, g_gap1, g_mid, g_g2s, g_g2e, g_nfwd, g_clo, g_chi, g_cutpre, g_cute,
        FORCE_MODE: tl.constexpr,
        IS_T16: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int32)
        b64 = b.to(tl.int64)
        B_i32 = tl.full((), B, tl.int32)
        T_in_i32 = tl.full((), T_in, tl.int32)
        T_b_i32 = tl.full((), T_b, tl.int32)
        T_out64 = tl.full((), T_out, tl.int64)
        T_in64 = tl.full((), T_in, tl.int64)
        T_b64 = tl.full((), T_b, tl.int64)
        b_donor = (b + donor_shift) % B_i32
        b_donor64 = b_donor.to(tl.int64)

        ru_base = b64 * 10
        u0 = tl.load(rand_u_ptr + ru_base + 0)
        u1 = tl.load(rand_u_ptr + ru_base + 1)
        u2 = tl.load(rand_u_ptr + ru_base + 2)
        u3 = tl.load(rand_u_ptr + ru_base + 3)
        u4 = tl.load(rand_u_ptr + ru_base + 4)
        u5 = tl.load(rand_u_ptr + ru_base + 5)
        u6 = tl.load(rand_u_ptr + ru_base + 6)
        u7 = tl.load(rand_u_ptr + ru_base + 7)
        u8 = tl.load(rand_u_ptr + ru_base + 8)
        u9 = tl.load(rand_u_ptr + ru_base + 9)

        if FORCE_MODE >= 0:
            mode = tl.full((), FORCE_MODE, tl.int32)
        else:
            mode = tl.where(
                u0 < p0,
                tl.full((), 0, tl.int32),
                tl.where(
                    u0 < p01,
                    tl.full((), 1, tl.int32),
                    tl.where(u0 < p012, tl.full((), 2, tl.int32), tl.full((), 3, tl.int32)),
                ),
            )
        tl.store(mode_ids_ptr + b64, mode.to(tl.int64))

        gap_op = tl.where(
            u1 < p_cut,
            tl.full((), 2, tl.int32),
            tl.where(u1 < p_cut_pan, tl.full((), 3, tl.int32), tl.full((), 4, tl.int32)),
        )

        s_end = (2.0 * u2 - 1.0) * max_scale_delta
        tx_end = (2.0 * u3 - 1.0) * max_shift
        ty_end = (2.0 * u4 - 1.0) * max_shift
        lum_end = (2.0 * u5 - 1.0) * max_lum_delta
        pan_tx = tl.where(u6 < 0.5, tl.full((), 0.92, tl.float32), tl.full((), -0.92, tl.float32))
        pan_ty = (2.0 * u7 - 1.0) * 0.35
        ang_c = u8 * 6.283185307179586
        cos_c = tl.cos(ang_c)
        sin_c = tl.sin(ang_c)
        sc_c = crossing_scale_min + u9 * (crossing_scale_max - crossing_scale_min)
        inv_sc_c = 1.0 / sc_c

        inv_hm1 = 2.0 / tl.maximum(tl.full((), H - 1, tl.float32), 1.0)
        inv_wm1 = 2.0 / tl.maximum(tl.full((), W - 1, tl.float32), 1.0)
        H_m1_f = tl.full((), H - 1, tl.float32)
        W_m1_f = tl.full((), W - 1, tl.float32)
        zero_i32 = tl.full((), 0, tl.int32)
        one_i32 = tl.full((), 1, tl.int32)
        zero_f32 = tl.full((), 0.0, tl.float32)
        one_f32 = tl.full((), 1.0, tl.float32)

        for t_idx in range(0, T_out):
            t = tl.full((), 0, tl.int32) + t_idx
            bt = b64 * T_out64 + t.to(tl.int64)

            if IS_T16:
                sa0 = tl.where(
                    t < 4, t,
                    tl.where(
                        t < 6, tl.full((), 3, tl.int32),
                        tl.where(
                            t == 6, tl.full((), 4, tl.int32),
                            tl.where(
                                t < 11, t - 3,
                                tl.where(
                                    t == 11, tl.full((), 7, tl.int32),
                                    tl.where(t == 12, tl.full((), 6, tl.int32), 19 - t),
                                ),
                            ),
                        ),
                    ),
                )
                is_g1 = (t >= 4) & (t < 7)
                is_g2 = (t >= 11) & (t < 13)
                is_m0_cr = t >= 13
                sb0 = tl.where(is_g1, t - 4, tl.where(is_g2 | is_m0_cr, t - 8, zero_i32))
                op0 = tl.where(is_g1 | is_g2, gap_op, tl.where(is_m0_cr, tl.full((), 5, tl.int32), zero_i32))
                dp0 = tl.where(is_m0_cr, (t - 11).to(tl.float32) * 0.125, zero_f32)
                cu0 = tl.where(is_m0_cr, (t - 14).to(tl.float32), zero_f32)
                occ0 = tl.where(is_g1 | is_g2, one_i32, zero_i32)
                cr0 = tl.where(is_m0_cr, one_i32, zero_i32)

                sa13 = tl.where(t < 8, t, 15 - t)
                is_m1_cr = (t >= 6) & (t < 12)
                sb1 = tl.where(is_m1_cr, t - 6, zero_i32)
                op1 = tl.where(is_m1_cr, tl.full((), 5, tl.int32), tl.where(t >= 12, one_i32, zero_i32))
                dp13 = tl.where(t >= 8, (t - 7).to(tl.float32) * 0.125, zero_f32)
                cu1 = tl.where(is_m1_cr, -1.0 + (t - 6).to(tl.float32) * 0.4, zero_f32)
                cr1 = tl.where(is_m1_cr, one_i32, zero_i32)

                is_m2_cut = (t >= 8) & (t < 12)
                sa2 = tl.where(t < 8, t, tl.where(is_m2_cut, zero_i32, t - 8))
                sb2 = tl.where(is_m2_cut, t - 8, zero_i32)
                op2 = tl.where(is_m2_cut, tl.full((), 2, tl.int32), tl.where(t >= 12, one_i32, zero_i32))
                dp2 = tl.where(t >= 12, (16 - t).to(tl.float32) * 0.125, zero_f32)
                occ2 = tl.where(is_m2_cut, one_i32, zero_i32)

                op3 = tl.where(t >= 8, one_i32, zero_i32)

                is_m0 = mode == 0
                is_m1 = mode == 1
                is_m2 = mode == 2

                sa = tl.where(is_m0, sa0, tl.where(is_m2, sa2, sa13))
                sb = tl.where(is_m0, sb0, tl.where(is_m1, sb1, tl.where(is_m2, sb2, zero_i32)))
                op = tl.where(is_m0, op0, tl.where(is_m1, op1, tl.where(is_m2, op2, op3)))
                dprog = tl.where(is_m0, dp0, tl.where(is_m2, dp2, dp13))
                cu = tl.where(is_m0, cu0, tl.where(is_m1, cu1, zero_f32))
                c_center = tl.where(is_m1, cr1, zero_i32)
                occ_f = tl.where(is_m0, occ0, tl.where(is_m2, occ2, zero_i32))
                cross_f = tl.where(is_m0, cr0, tl.where(is_m1, cr1, zero_i32))
            else:
                pp_pa = tl.maximum(one_i32, 2 * (T_in_i32 - 1))
                pp_pb = tl.maximum(one_i32, 2 * (T_b_i32 - 1))

                in_g1 = (t >= g_pre) & (t < g_pre + g_gap1)
                in_mid = (t >= g_pre + g_gap1) & (t < g_g2s)
                in_g2 = (t >= g_g2s) & (t < g_g2e)
                in_tail = t >= g_g2e
                mid_pos0 = g_pre + (t - g_pre - g_gap1)
                pos0_raw = tl.where(
                    t < g_pre, t,
                    tl.where(
                        in_g1, g_pre - 1,
                        tl.where(
                            in_mid, mid_pos0,
                            tl.where(in_g2, g_pre + g_mid - 1, (T_in_i32 - 1) + (t - g_g2e)),
                        ),
                    ),
                )
                c0_a = pos0_raw % pp_pa
                sa0 = tl.where(c0_a < T_in_i32, c0_a, 2 * (T_in_i32 - 1) - c0_a)
                pos0_b = tl.where(in_g1, t - g_pre, tl.where(in_g2, g_gap1 + (t - g_g2s), zero_i32))
                c0_b = pos0_b % pp_pb
                sb0 = tl.where(c0_b < T_b_i32, c0_b, 2 * (T_b_i32 - 1) - c0_b)
                dr0 = ((t < g_pre) & (t >= T_in_i32)) | (in_mid & (mid_pos0 >= T_in_i32)) | in_tail
                op0 = tl.where(in_g1 | in_g2, tl.full((), 2, tl.int32), tl.where(dr0, one_i32, zero_i32))
                occ0 = tl.where(in_g1 | in_g2, one_i32, zero_i32)

                c13_a = t % pp_pa
                sa13 = tl.where(c13_a < T_in_i32, c13_a, 2 * (T_in_i32 - 1) - c13_a)
                in_cr = (t >= g_clo) & (t < g_chi)
                c1_b = tl.where(in_cr, t - g_clo, zero_i32) % pp_pb
                sb1 = tl.where(c1_b < T_b_i32, c1_b, 2 * (T_b_i32 - 1) - c1_b)
                op1 = tl.where(in_cr, tl.full((), 5, tl.int32), tl.where(t >= g_nfwd, one_i32, zero_i32))
                cu_den = tl.maximum(tl.full((), g_chi - g_clo - 1, tl.float32), 1.0)
                cu1 = tl.where(in_cr, -1.0 + 2.0 * (t - g_clo).to(tl.float32) / cu_den, zero_f32)
                cr1 = tl.where(in_cr, one_i32, zero_i32)

                in_cut = (t >= g_cutpre) & (t < g_cute)
                pos2_raw = tl.where(t < g_cutpre, t, tl.where(in_cut, zero_i32, (T_in_i32 // 2) + (t - g_cute)))
                c2_a = pos2_raw % pp_pa
                sa2 = tl.where(c2_a < T_in_i32, c2_a, 2 * (T_in_i32 - 1) - c2_a)
                c2_b = tl.where(in_cut, t - g_cutpre, zero_i32) % pp_pb
                sb2 = tl.where(c2_b < T_b_i32, c2_b, 2 * (T_b_i32 - 1) - c2_b)
                dr2 = ((t < g_cutpre) & (t >= T_in_i32)) | (t >= g_cute)
                op2 = tl.where(in_cut, tl.full((), 2, tl.int32), tl.where(dr2, one_i32, zero_i32))
                occ2 = tl.where(in_cut, one_i32, zero_i32)

                op3 = tl.where(t >= g_nfwd, one_i32, zero_i32)

                is_m0 = mode == 0
                is_m1 = mode == 1
                is_m2 = mode == 2

                sa = tl.where(is_m0, sa0, tl.where(is_m2, sa2, sa13))
                sb = tl.where(is_m0, sb0, tl.where(is_m1, sb1, tl.where(is_m2, sb2, zero_i32)))
                op = tl.where(is_m0, op0, tl.where(is_m1, op1, tl.where(is_m2, op2, op3)))
                dp_den = tl.maximum(tl.full((), T_out - 1, tl.float32), 1.0)
                dprog = tl.where((op == 1) | (op == 5), 0.1 + 0.9 * t.to(tl.float32) / dp_den, zero_f32)
                cu = tl.where(is_m1, cu1, zero_f32)
                c_center = tl.where(is_m1, cr1, zero_i32)
                occ_f = tl.where(is_m0, occ0, tl.where(is_m2, occ2, zero_i32))
                cross_f = tl.where(is_m1, cr1, zero_i32)

            sa = tl.minimum(tl.maximum(sa, zero_i32), T_in_i32 - 1)
            sb = tl.minimum(tl.maximum(sb, zero_i32), T_b_i32 - 1)

            sb_stat_base = (b_donor64 * T_b64 + sb.to(tl.int64)) * 3
            b_area_raw = tl.load(stats_b_ptr + sb_stat_base + 0)
            eff_sb = tl.where((op == 5) & (b_area_raw <= 0.5), zero_i32, sb)
            eff_sb_stat_base = (b_donor64 * T_b64 + eff_sb.to(tl.int64)) * 3

            sa_fr = b64 * T_in64 + sa.to(tl.int64)
            sa_stat_base = sa_fr * 3
            sa_bbox_base = sa_fr * 4
            a_area = tl.load(stats_a_ptr + sa_stat_base + 0)
            a_sy = tl.load(stats_a_ptr + sa_stat_base + 1)
            a_sx = tl.load(stats_a_ptr + sa_stat_base + 2)
            a_inv_ymin = tl.load(bbox_a_ptr + sa_bbox_base + 0)
            a_ymax_p1 = tl.load(bbox_a_ptr + sa_bbox_base + 1)
            a_inv_xmin = tl.load(bbox_a_ptr + sa_bbox_base + 2)
            a_xmax_p1 = tl.load(bbox_a_ptr + sa_bbox_base + 3)
            a_ymin = (H - a_inv_ymin).to(tl.float32)
            a_ymax = (a_ymax_p1 - 1).to(tl.float32)
            a_xmin = (W - a_inv_xmin).to(tl.float32)
            a_xmax = (a_xmax_p1 - 1).to(tl.float32)

            b_area = tl.load(stats_b_ptr + eff_sb_stat_base + 0)
            b_sy = tl.load(stats_b_ptr + eff_sb_stat_base + 1)
            b_sx = tl.load(stats_b_ptr + eff_sb_stat_base + 2)

            a_cy = tl.where(a_area > 0.5, (a_sy / tl.maximum(a_area, 1.0)) * inv_hm1 - 1.0, zero_f32)
            a_cx = tl.where(a_area > 0.5, (a_sx / tl.maximum(a_area, 1.0)) * inv_wm1 - 1.0, zero_f32)
            b_cy = tl.where(b_area > 0.5, (b_sy / tl.maximum(b_area, 1.0)) * inv_hm1 - 1.0, zero_f32)
            b_cx = tl.where(b_area > 0.5, (b_sx / tl.maximum(b_area, 1.0)) * inv_wm1 - 1.0, zero_f32)

            is_pan = op == 3
            sc_a = tl.where(is_pan, one_f32, 1.0 + s_end * dprog)
            tx_a = tl.where(is_pan, pan_tx, tx_end * dprog)
            ty_a = tl.where(is_pan, pan_ty, ty_end * dprog)
            lum_a = tl.where(is_pan, one_f32, 1.0 + lum_end * dprog)

            shift_x = cos_c * cu * crossing_max_shift
            shift_y = sin_c * cu * crossing_max_shift
            des_x = a_cx + shift_x
            des_y = a_cy + shift_y
            tx_d = tl.where(c_center != 0, b_cx - inv_sc_c * des_x, shift_x)
            ty_d = tl.where(c_center != 0, b_cy - inv_sc_c * des_y, shift_y)

            has_fg_a = a_area > 0.5
            pad_m = 7.0
            box_y0 = tl.where(has_fg_a, tl.clamp(a_ymin - pad_m, 0.0, H_m1_f), tl.full((), 1.0e9, tl.float32))
            box_y1 = tl.where(has_fg_a, tl.clamp(a_ymax + pad_m, 0.0, H_m1_f), tl.full((), -1.0, tl.float32))
            box_x0 = tl.where(has_fg_a, tl.clamp(a_xmin - pad_m, 0.0, W_m1_f), tl.full((), 1.0e9, tl.float32))
            box_x1 = tl.where(has_fg_a, tl.clamp(a_xmax + pad_m, 0.0, W_m1_f), tl.full((), -1.0, tl.float32))

            va = tl.load(valid_a_u8_ptr + b64 * T_in64 + sa.to(tl.int64))
            v_out = tl.where((t == 0) | (occ_f != 0), tl.full((), 1, tl.uint8), va)
            tl.store(valid_out_u8_ptr + bt, v_out)
            tl.store(
                occ_forced_u8_ptr + bt,
                tl.where((t > 0) & (occ_f != 0), tl.full((), 1, tl.uint8), tl.full((), 0, tl.uint8)),
            )
            tl.store(
                is_cross_u8_ptr + bt,
                tl.where((t > 0) & (cross_f != 0), tl.full((), 1, tl.uint8), tl.full((), 0, tl.uint8)),
            )
            tl.store(pre_area_ptr + bt, tl.where(is_pan, a_area, zero_f32))
            tl.store(post_area_ptr + bt, zero_f32)

            tl.store(op_i32_ptr + bt * 4 + 0, op)
            tl.store(op_i32_ptr + bt * 4 + 1, sa)
            tl.store(op_i32_ptr + bt * 4 + 2, eff_sb)
            tl.store(op_i32_ptr + bt * 4 + 3, b_donor)

            fp_base = bt * 12
            tl.store(fp_ptr + fp_base + 0, sc_a)
            tl.store(fp_ptr + fp_base + 1, tx_a)
            tl.store(fp_ptr + fp_base + 2, ty_a)
            tl.store(fp_ptr + fp_base + 3, lum_a)
            tl.store(fp_ptr + fp_base + 4, inv_sc_c)
            tl.store(fp_ptr + fp_base + 5, tx_d)
            tl.store(fp_ptr + fp_base + 6, ty_d)
            tl.store(fp_ptr + fp_base + 7, box_y0)
            tl.store(fp_ptr + fp_base + 8, box_y1)
            tl.store(fp_ptr + fp_base + 9, box_x0)
            tl.store(fp_ptr + fp_base + 10, box_x1)
            tl.store(fp_ptr + fp_base + 11, zero_f32)

    return _u8_synth_t16_build_recipe_kernel


def _u8_synthesize_pytorch_ref(
    batch_a: Any,
    donor: Any,
    cfg: Any,
    eff_t: int,
    *,
    return_metadata: bool,
    generator: torch.Generator | None,
) -> Any:
    """U8 PyTorch reference path: delegates `eff_t == 16` to stock; uses bounded ping-pong for `eff_t != 16`."""
    from second_opt.vos import synthetic_t16 as st16
    from second_opt.vos.data import VOSBatch

    if int(eff_t) == 16:
        orig_fn = _U8_SAVED.get("_synthesize_pytorch_ref", st16._synthesize_pytorch_ref)
        return orig_fn(batch_a, donor, cfg, eff_t, return_metadata=return_metadata, generator=generator)

    p0, p1, p2, _p3 = cfg.normalized_mode_probs()
    B, T_in, C, H, W = batch_a.frames.shape
    T_b = int(donor.frames.shape[1])
    dev = batch_a.frames.device

    def _idx(vals: Sequence[int]) -> torch.Tensor:
        return st16._get_cached_time_idx(dev, T_in, vals)

    def _idx_b(vals: Sequence[int]) -> torch.Tensor:
        return st16._get_cached_time_idx(dev, T_b, [bounded_pingpong_index(int(v), T_b) for v in vals])

    f_a_rev = batch_a.frames.flip(1)
    m_a_rev = batch_a.target_masks.flip(1)
    ign_a_rev = batch_a.ignore_pixel_mask.flip(1) if batch_a.ignore_pixel_mask is not None else None
    dist_a_rev = batch_a.distractor_mask.flip(1) if batch_a.distractor_mask is not None else None
    f_drift, m_drift, ign_drift, dist_drift = st16._apply_progressive_affine_drift(
        f_a_rev,
        m_a_rev,
        ign_a_rev,
        dist_a_rev,
        max_scale_delta=cfg.max_scale_delta,
        max_shift=cfg.max_shift,
        max_lum_delta=cfg.max_lum_delta,
        generator=generator,
    )

    def _drift_idx(orig_frames: Sequence[int]) -> torch.Tensor:
        mapped = [(T_in - 1) - min(max(0, int(v)), T_in - 1) for v in orig_frames]
        return st16._get_cached_time_idx(dev, T_in, mapped)

    def _gather_a_or_drift(
        raw_tensor: torch.Tensor,
        drift_tensor: torch.Tensor,
        raw_positions: Sequence[int],
        *,
        force_drift: bool = False,
    ) -> torch.Tensor:
        if len(raw_positions) == 0:
            return raw_tensor[:, :0]
        use_d = [bool(force_drift or (int(p) >= T_in)) for p in raw_positions]
        pp_vals = [bounded_pingpong_index(int(p), T_in) for p in raw_positions]
        if not any(use_d):
            return raw_tensor.index_select(1, _idx(pp_vals))
        if all(use_d):
            return drift_tensor.index_select(1, _drift_idx(pp_vals))
        r_sel = raw_tensor.index_select(1, _idx(pp_vals))
        d_sel = drift_tensor.index_select(1, _drift_idx(pp_vals))
        mask = torch.tensor(use_d, device=dev, dtype=torch.bool).view(
            1, len(use_d), *([1] * (raw_tensor.ndim - 2))
        )
        return torch.where(mask, d_sel, r_sel)

    has_ign = (batch_a.ignore_pixel_mask is not None) or (donor.ignore_pixel_mask is not None)
    ign_a = (
        batch_a.ignore_pixel_mask
        if batch_a.ignore_pixel_mask is not None
        else (torch.zeros((B, T_in, 1, H, W), device=dev, dtype=torch.bool) if has_ign else None)
    )
    ign_zero_1 = torch.zeros((B, 1, 1, H, W), device=dev, dtype=torch.bool) if has_ign else None
    ign_d_eff = (
        ign_drift
        if ign_drift is not None
        else (torch.zeros((B, T_in, 1, H, W), device=dev, dtype=torch.bool) if has_ign else None)
    )
    has_dist = batch_a.distractor_mask is not None
    dist_a = batch_a.distractor_mask if has_dist else None
    dist_zero_1 = torch.zeros((B, 1, 1, H, W), device=dev, dtype=torch.bool) if has_dist else None
    dist_d_eff = dist_drift if has_dist else None

    u_mode = torch.rand((B,), device=dev, generator=generator)
    if cfg.force_mode is not None:
        mode_ids = torch.full((B,), int(cfg.force_mode), device=dev, dtype=torch.int64)
    else:
        mode_ids = torch.where(
            u_mode < p0,
            torch.full((B,), st16.MODE_DOUBLE_OCC_REAPPEAR, device=dev, dtype=torch.int64),
            torch.where(
                u_mode < (p0 + p1),
                torch.full((B,), st16.MODE_PINGPONG_CROSSING, device=dev, dtype=torch.int64),
                torch.where(
                    u_mode < (p0 + p1 + p2),
                    torch.full((B,), st16.MODE_CUT_REENTRY, device=dev, dtype=torch.int64),
                    torch.full((B,), st16.MODE_CLEAN_LONG, device=dev, dtype=torch.int64),
                ),
            ),
        )

    gap1 = max(2, eff_t // 6)
    gap2 = max(1, eff_t // 8)
    pre = max(2, eff_t // 4)
    mid = max(2, eff_t // 4)
    tail = max(1, eff_t - pre - gap1 - mid - gap2)
    if pre + gap1 + mid + gap2 + tail > eff_t:
        mid = max(1, eff_t - pre - gap1 - gap2 - tail)
    pre_pos = list(range(pre))
    mid_pos = [pre + k for k in range(mid)]
    tail_pos = [(T_in - 1) + k for k in range(tail)]
    idx_g1_b = _idx_b(list(range(gap1)))
    idx_g2_b = _idx_b([gap1 + k for k in range(gap2)])
    f_m0 = torch.cat(
        [
            _gather_a_or_drift(batch_a.frames, f_drift, pre_pos),
            donor.frames.index_select(1, idx_g1_b),
            _gather_a_or_drift(batch_a.frames, f_drift, mid_pos),
            donor.frames.index_select(1, idx_g2_b),
            _gather_a_or_drift(batch_a.frames, f_drift, tail_pos, force_drift=True),
        ],
        dim=1,
    )[:, :eff_t]
    m_m0 = torch.cat(
        [
            _gather_a_or_drift(batch_a.target_masks, m_drift, pre_pos),
            torch.zeros((B, gap1, 1, H, W), device=dev, dtype=batch_a.target_masks.dtype),
            _gather_a_or_drift(batch_a.target_masks, m_drift, mid_pos),
            torch.zeros((B, gap2, 1, H, W), device=dev, dtype=batch_a.target_masks.dtype),
            _gather_a_or_drift(batch_a.target_masks, m_drift, tail_pos, force_drift=True),
        ],
        dim=1,
    )[:, :eff_t]
    v_m0 = torch.cat(
        [
            batch_a.valid_frame_mask.index_select(1, _idx([bounded_pingpong_index(p, T_in) for p in pre_pos])),
            torch.ones((B, gap1), device=dev, dtype=torch.bool),
            batch_a.valid_frame_mask.index_select(1, _idx([bounded_pingpong_index(p, T_in) for p in mid_pos])),
            torch.ones((B, gap2), device=dev, dtype=torch.bool),
            batch_a.valid_frame_mask.index_select(1, _idx([bounded_pingpong_index(p, T_in) for p in tail_pos])),
        ],
        dim=1,
    )[:, :eff_t]
    occ_m0 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)
    occ_m0[:, pre : pre + gap1] = True
    occ_m0[:, pre + gap1 + mid : min(eff_t, pre + gap1 + mid + gap2)] = True
    cross_m0 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)
    cov_m0 = occ_m0.to(torch.float32)

    m3_pos = list(range(eff_t))
    f_m3 = _gather_a_or_drift(batch_a.frames, f_drift, m3_pos)
    m_m3 = _gather_a_or_drift(batch_a.target_masks, m_drift, m3_pos)
    v_m3 = batch_a.valid_frame_mask.index_select(1, _idx([bounded_pingpong_index(p, T_in) for p in m3_pos]))
    occ_m3 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)
    cross_m3 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)
    cov_m3 = torch.zeros((B, eff_t), device=dev, dtype=torch.float32)

    if has_ign:
        assert ign_a is not None and ign_zero_1 is not None and ign_d_eff is not None
        ign_m3 = _gather_a_or_drift(ign_a, ign_d_eff, m3_pos)[:, :eff_t]
        ign_m0 = torch.cat(
            [
                _gather_a_or_drift(ign_a, ign_d_eff, pre_pos),
                ign_zero_1.expand(B, gap1, 1, H, W),
                _gather_a_or_drift(ign_a, ign_d_eff, mid_pos),
                ign_zero_1.expand(B, gap2, 1, H, W),
                _gather_a_or_drift(ign_a, ign_d_eff, tail_pos, force_drift=True),
            ],
            dim=1,
        )[:, :eff_t]
    else:
        ign_m0 = ign_m3 = None
    if has_dist:
        assert dist_a is not None and dist_zero_1 is not None and dist_d_eff is not None
        dist_m3 = _gather_a_or_drift(dist_a, dist_d_eff, m3_pos)[:, :eff_t]
        dist_m0 = torch.cat(
            [
                _gather_a_or_drift(dist_a, dist_d_eff, pre_pos),
                dist_zero_1.expand(B, gap1, 1, H, W),
                _gather_a_or_drift(dist_a, dist_d_eff, mid_pos),
                dist_zero_1.expand(B, gap2, 1, H, W),
                _gather_a_or_drift(dist_a, dist_d_eff, tail_pos, force_drift=True),
            ],
            dim=1,
        )[:, :eff_t]
    else:
        dist_m0 = dist_m3 = None

    c_lo = max(1, eff_t // 3)
    c_hi = min(eff_t, c_lo + max(2, eff_t // 3))
    c_k = c_hi - c_lo
    idx_cr_b = _idx_b(list(range(c_k)))
    sw_f, sw_m, sw_cov, sw_ign, sw_dist = st16._sweep_donor_crossing(
        f_m3[:, c_lo:c_hi],
        m_m3[:, c_lo:c_hi],
        donor.frames.index_select(1, idx_cr_b),
        donor.target_masks.index_select(1, idx_cr_b),
        ignore=ign_m3[:, c_lo:c_hi] if ign_m3 is not None else None,
        distractor=dist_m3[:, c_lo:c_hi] if dist_m3 is not None else None,
        max_shift=cfg.crossing_max_shift,
        center_on_target=True,
        generator=generator,
    )
    f_m1 = torch.cat([f_m3[:, :c_lo], sw_f, f_m3[:, c_hi:]], dim=1)
    m_m1 = torch.cat([m_m3[:, :c_lo], sw_m, m_m3[:, c_hi:]], dim=1)
    v_m1 = v_m3
    occ_m1 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)
    occ_m1[:, c_lo:c_hi] = (sw_m.sum(dim=(2, 3, 4)) <= 0.5) & (m_m3[:, c_lo:c_hi].sum(dim=(2, 3, 4)) > 0.5)
    cross_m1 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)
    cross_m1[:, c_lo:c_hi] = True
    cov_m1 = torch.zeros((B, eff_t), device=dev, dtype=torch.float32)
    cov_m1[:, c_lo:c_hi] = sw_cov

    cut_pre = max(2, eff_t // 2)
    cut_end = min(eff_t, cut_pre + max(2, eff_t // 4))
    cut_len = cut_end - cut_pre
    cut_post = max(0, eff_t - cut_end)
    cp_pos = list(range(cut_pre))
    cr_pos = [(T_in // 2) + k for k in range(cut_post)]
    idx_cut_b = _idx_b(list(range(cut_len)))
    f_m2 = torch.cat(
        [
            _gather_a_or_drift(batch_a.frames, f_drift, cp_pos),
            donor.frames.index_select(1, idx_cut_b),
            _gather_a_or_drift(batch_a.frames, f_drift, cr_pos, force_drift=True),
        ],
        dim=1,
    )[:, :eff_t]
    m_m2 = torch.cat(
        [
            _gather_a_or_drift(batch_a.target_masks, m_drift, cp_pos),
            torch.zeros((B, cut_len, 1, H, W), device=dev, dtype=batch_a.target_masks.dtype),
            _gather_a_or_drift(batch_a.target_masks, m_drift, cr_pos, force_drift=True),
        ],
        dim=1,
    )[:, :eff_t]
    v_m2_parts = [
        batch_a.valid_frame_mask.index_select(1, _idx([bounded_pingpong_index(p, T_in) for p in cp_pos])),
        torch.ones((B, cut_len), device=dev, dtype=torch.bool),
    ]
    if cut_post > 0:
        v_m2_parts.append(
            batch_a.valid_frame_mask.index_select(1, _idx([bounded_pingpong_index(p, T_in) for p in cr_pos]))
        )
    v_m2 = torch.cat(v_m2_parts, dim=1)[:, :eff_t]
    occ_m2 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)
    occ_m2[:, cut_pre:cut_end] = True
    cross_m2 = torch.zeros((B, eff_t), device=dev, dtype=torch.bool)
    cov_m2 = occ_m2.to(torch.float32)

    if has_ign:
        assert ign_a is not None and ign_zero_1 is not None and ign_d_eff is not None
        assert ign_m3 is not None and sw_ign is not None
        ign_m1 = torch.cat([ign_m3[:, :c_lo], sw_ign, ign_m3[:, c_hi:]], dim=1)
        ign_m2 = torch.cat(
            [
                _gather_a_or_drift(ign_a, ign_d_eff, cp_pos),
                ign_zero_1.expand(B, cut_len, 1, H, W),
                _gather_a_or_drift(ign_a, ign_d_eff, cr_pos, force_drift=True),
            ],
            dim=1,
        )[:, :eff_t]
    else:
        ign_m1 = ign_m2 = None
    if has_dist:
        assert dist_a is not None and dist_zero_1 is not None and dist_d_eff is not None
        assert dist_m3 is not None and sw_dist is not None
        dist_m1 = torch.cat([dist_m3[:, :c_lo], sw_dist, dist_m3[:, c_hi:]], dim=1)
        dist_m2 = torch.cat(
            [
                _gather_a_or_drift(dist_a, dist_d_eff, cp_pos),
                dist_zero_1.expand(B, cut_len, 1, H, W),
                _gather_a_or_drift(dist_a, dist_d_eff, cr_pos, force_drift=True),
            ],
            dim=1,
        )[:, :eff_t]
    else:
        dist_m1 = dist_m2 = None

    def _sel5(t0: torch.Tensor, t1: torch.Tensor, t2: torch.Tensor, t3: torch.Tensor) -> torch.Tensor:
        m0 = (mode_ids == st16.MODE_DOUBLE_OCC_REAPPEAR).view(B, 1, 1, 1, 1)
        m1 = (mode_ids == st16.MODE_PINGPONG_CROSSING).view(B, 1, 1, 1, 1)
        m2 = (mode_ids == st16.MODE_CUT_REENTRY).view(B, 1, 1, 1, 1)
        return torch.where(m0, t0, torch.where(m1, t1, torch.where(m2, t2, t3)))

    def _sel2(t0: torch.Tensor, t1: torch.Tensor, t2: torch.Tensor, t3: torch.Tensor) -> torch.Tensor:
        m0 = (mode_ids == st16.MODE_DOUBLE_OCC_REAPPEAR).view(B, 1)
        m1 = (mode_ids == st16.MODE_PINGPONG_CROSSING).view(B, 1)
        m2 = (mode_ids == st16.MODE_CUT_REENTRY).view(B, 1)
        return torch.where(m0, t0, torch.where(m1, t1, torch.where(m2, t2, t3)))

    frames_out = _sel5(f_m0, f_m1, f_m2, f_m3)
    masks_out = _sel5(m_m0, m_m1, m_m2, m_m3)
    valid_out = _sel2(v_m0, v_m1, v_m2, v_m3)
    valid_out[:, 0] = True
    ign_out = (
        _sel5(ign_m0, ign_m1, ign_m2, ign_m3)
        if (has_ign and ign_m0 is not None and ign_m1 is not None and ign_m2 is not None and ign_m3 is not None)
        else None
    )
    dist_out = (
        _sel5(dist_m0, dist_m1, dist_m2, dist_m3)
        if (has_dist and dist_m0 is not None and dist_m1 is not None and dist_m2 is not None and dist_m3 is not None)
        else None
    )
    present_out = masks_out.sum(dim=(2, 3, 4)) > 0.5
    batch_out = VOSBatch(
        frames=frames_out.contiguous(),
        prompt_mask=batch_a.prompt_mask.contiguous(),
        target_masks=masks_out.contiguous(),
        valid_frame_mask=valid_out.contiguous(),
        present_mask=present_out.contiguous(),
        ignore_pixel_mask=ign_out.contiguous() if ign_out is not None else None,
        sample_weights=batch_a.sample_weights,
        dataset_ids=batch_a.dataset_ids,
        is_pad=batch_a.is_pad,
        distractor_mask=dist_out.contiguous() if dist_out is not None else None,
    )
    if not return_metadata:
        return batch_out

    is_occ = _sel2(occ_m0, occ_m1, occ_m2, occ_m3)
    is_occ[:, 0] = False
    is_cross = _sel2(cross_m0, cross_m1, cross_m2, cross_m3)
    is_cross[:, 0] = False
    cov_out = _sel2(cov_m0, cov_m1, cov_m2, cov_m3)
    cov_out[:, 0] = 0.0
    is_reapp, is_reapp_first, gap_idx = st16._compute_reappearance_flags(present_out, valid_out)
    yaad_vis = present_out.to(torch.float32)
    yaad_vis[:, 0] = 1.0
    return batch_out, st16.SyntheticT16Metadata(
        mode_ids=mode_ids,
        is_occluded_frame=is_occ,
        is_reappearance_frame=is_reapp,
        is_reappear_first_frame=is_reapp_first,
        gap_index=gap_idx,
        is_distractor_crossing_frame=is_cross,
        occlusion_coverage=cov_out,
        yaad_vis_gt=yaad_vis,
    )


def _u8_probe_real_clip_t(self: Any) -> int | None:
    pref = self.real_t16_prefetcher
    if pref is None:
        return None
    for attr in ("clip_t", "_slot_t_len", "_target_t_len", "t_len"):
        val = getattr(pref, attr, None)
        if isinstance(val, int) and val > 0:
            return int(val)
    loader = getattr(pref, "loader", None)
    for obj in (loader, getattr(loader, "dataset", None)):
        if obj is None:
            continue
        for attr in ("clip_t", "t_len"):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and val > 0:
                return int(val)
    return getattr(self, "_inferred_real_clip_t", None)


def _u8_adapter_state_dict(self: Any) -> dict[str, Any]:
    orig_sd_fn = _U8_SAVED.get("state_dict")
    out = dict(orig_sd_fn(self)) if callable(orig_sd_fn) else {"seed": int(self._seed)}
    inf_t = getattr(self, "_inferred_real_clip_t", None)
    out["inferred_real_clip_t"] = int(inf_t) if inf_t is not None else None
    return out


def _u8_adapter_load_state_dict(self: Any, state: dict[str, Any] | None) -> bool:
    if not isinstance(state, dict) or not state:
        return False
    orig_lsd_fn = _U8_SAVED.get("load_state_dict")
    ok = bool(orig_lsd_fn(self, state)) if callable(orig_lsd_fn) else True
    if "inferred_real_clip_t" in state:
        raw_inf = state.get("inferred_real_clip_t")
        self._inferred_real_clip_t = int(raw_inf) if (isinstance(raw_inf, int) and raw_inf > 0) else None
    self._peeked_real_batch = None
    return ok


def _u8_adapter_next_batch(
    self: Any,
    t8_prefetcher: Any,
    *,
    target_hw: int,
    target_t: int = 16,
    resize_fn: Any | None = None,
) -> Any:
    from second_opt.vos import synthetic_t16 as st16
    from second_opt.vos.data import VOSBatch

    tt = int(target_t)
    native_real_t = _u8_probe_real_clip_t(self)
    if self.real_t16_prefetcher is not None and self.real_t16_mix_prob > 0.0 and native_real_t is None:
        # Opaque prefetcher without static `.clip_t`/`.t_len`: deterministically peek 1 batch across ALL DDP ranks
        # BEFORE drawing rank-local `_mix_gen` so prefetcher consumption, cache, and RNG stay 100% rank-uniform!
        peek_rb = self.real_t16_prefetcher.next_batch()
        native_real_t = int(peek_rb.frames.shape[1])
        self._inferred_real_clip_t = native_real_t
        self._peeked_real_batch = peek_rb if native_real_t >= tt else None
    real_eligible = (
        self.real_t16_prefetcher is not None
        and self.real_t16_mix_prob > 0.0
        and native_real_t is not None
        and int(native_real_t) >= tt
    )
    if t8_prefetcher is None and (not real_eligible or self.real_t16_mix_prob < 1.0):
        raise ValueError(
            f"SyntheticT16BatchAdapter requires a non-None t8_prefetcher when real_t16_mix_prob={self.real_t16_mix_prob} < 1.0 "
            f"or real_t16_prefetcher horizon (T={native_real_t}) < target_t={tt}."
        )
    if (not real_eligible or self.real_t16_mix_prob < 1.0) and (
        int(getattr(t8_prefetcher, "multi_obj_k", 1) or 1) > 1
        or int(getattr(self.real_t16_prefetcher, "multi_obj_k", 1) or 1) > 1
    ):
        raise ValueError(
            "SyntheticT16BatchAdapter cannot synthesize T>8 clips when multi_obj_k > 1 "
            "(would drop K>1 masks and desync DDP ranks)."
        )
    use_real = False
    if real_eligible:
        if self.real_t16_mix_prob >= 1.0:
            use_real = True
        else:
            u = float(torch.rand((), generator=self._mix_gen).item())
            use_real = u < self.real_t16_mix_prob

    if use_real:
        assert self.real_t16_prefetcher is not None
        peeked = getattr(self, "_peeked_real_batch", None)
        if peeked is not None:
            rb = peeked
            self._peeked_real_batch = None
        else:
            rb = self.real_t16_prefetcher.next_batch()
        rb_t = int(rb.frames.shape[1])
        self._inferred_real_clip_t = rb_t
        if rb_t < tt:
            if t8_prefetcher is None:
                raise ValueError(
                    f"SyntheticT16BatchAdapter real_t16_prefetcher yielded T={rb_t} < target_t={tt} "
                    "with no t8_prefetcher fallback."
                )
            use_real = False
        else:
            if rb_t > tt:
                rb = VOSBatch(
                    frames=rb.frames[:, :tt].contiguous(),
                    prompt_mask=rb.prompt_mask,
                    target_masks=rb.target_masks[:, :tt].contiguous(),
                    valid_frame_mask=rb.valid_frame_mask[:, :tt].contiguous(),
                    present_mask=rb.present_mask[:, :tt].contiguous(),
                    ignore_pixel_mask=(
                        rb.ignore_pixel_mask[:, :tt].contiguous() if rb.ignore_pixel_mask is not None else None
                    ),
                    sample_weights=rb.sample_weights,
                    dataset_ids=rb.dataset_ids,
                    is_pad=rb.is_pad,
                    distractor_mask=(
                        rb.distractor_mask[:, :tt].contiguous() if rb.distractor_mask is not None else None
                    ),
                    prompt_masks_k=rb.prompt_masks_k,
                    target_masks_k=(
                        rb.target_masks_k[:, :tt].contiguous() if rb.target_masks_k is not None else None
                    ),
                    valid_objects=rb.valid_objects,
                    present_masks_k=(
                        rb.present_masks_k[:, :tt].contiguous() if rb.present_masks_k is not None else None
                    ),
                )
            if resize_fn is not None and (
                rb.frames.shape[-1] != int(target_hw) or rb.frames.shape[-2] != int(target_hw)
            ):
                rb = resize_fn(rb, int(target_hw))
            if int(rb.frames.shape[1]) != tt:
                raise RuntimeError(
                    f"SyntheticT16BatchAdapter horizon mismatch on real branch: got T={int(rb.frames.shape[1])}, expected {tt}"
                )
            return rb

    assert t8_prefetcher is not None
    batch_a = t8_prefetcher.next_batch()
    if resize_fn is not None and (
        batch_a.frames.shape[-1] != int(target_hw) or batch_a.frames.shape[-2] != int(target_hw)
    ):
        batch_a = resize_fn(batch_a, int(target_hw))
    batch_b = None
    if self.use_second_batch:
        batch_b = t8_prefetcher.next_batch()
        if resize_fn is not None and (
            batch_b.frames.shape[-1] != int(target_hw) or batch_b.frames.shape[-2] != int(target_hw)
        ):
            batch_b = resize_fn(batch_b, int(target_hw))
    gen = self._get_generator(batch_a.frames.device)
    out = st16.synthesize_long_horizon_clip_gpu(
        batch_a,
        batch_b,
        config=self.config,
        target_t=tt,
        return_metadata=False,
        generator=gen,
    )
    if int(out.frames.shape[1]) != tt:
        raise RuntimeError(
            f"SyntheticT16BatchAdapter horizon mismatch on synthetic branch: got T={int(out.frames.shape[1])}, expected {tt}"
        )
    return out


def install_g24c_u8_synthetic_horizon_patch() -> _InstallHandle:
    """Install U8 rank-uniform `T=24/32` eligibility gate + non-clamping synthesis on `second_opt.vos.synthetic_t16`."""
    from second_opt.vos import data as vdata
    from second_opt.vos import synthetic_t16 as st16

    global _U8_PATCH_COUNT
    with _U8_PATCH_LOCK:
        if _U8_PATCH_COUNT == 0:
            _U8_SAVED["_synthesize_pytorch_ref"] = st16._synthesize_pytorch_ref
            _U8_SAVED["next_batch"] = st16.SyntheticT16BatchAdapter.next_batch
            _U8_SAVED["state_dict"] = st16.SyntheticT16BatchAdapter.state_dict
            _U8_SAVED["load_state_dict"] = st16.SyntheticT16BatchAdapter.load_state_dict
            _U8_SAVED["_probe_real_clip_t"] = getattr(st16.SyntheticT16BatchAdapter, "_probe_real_clip_t", None)
            st16._synthesize_pytorch_ref = _u8_synthesize_pytorch_ref  # type: ignore[assignment]
            st16.SyntheticT16BatchAdapter._probe_real_clip_t = _u8_probe_real_clip_t  # type: ignore[attr-defined]
            st16.SyntheticT16BatchAdapter.state_dict = _u8_adapter_state_dict  # type: ignore[method-assign]
            st16.SyntheticT16BatchAdapter.load_state_dict = _u8_adapter_load_state_dict  # type: ignore[method-assign]
            st16.SyntheticT16BatchAdapter.next_batch = _u8_adapter_next_batch  # type: ignore[method-assign]
            if not hasattr(vdata.AsyncVOSBatchPrefetcher, "clip_t"):
                _U8_SAVED["prefetcher_clip_t_added"] = True
                vdata.AsyncVOSBatchPrefetcher.clip_t = property(lambda self: int(self._slot_t_len))  # type: ignore[attr-defined]
            if getattr(st16, "_HAS_TRITON", False) and hasattr(st16, "_synth_t16_build_recipe_kernel"):
                _U8_SAVED["_synth_t16_build_recipe_kernel"] = st16._synth_t16_build_recipe_kernel
                st16._synth_t16_build_recipe_kernel = _build_u8_triton_recipe_kernel()  # type: ignore[assignment]
        _U8_PATCH_COUNT += 1

    def _undo() -> None:
        global _U8_PATCH_COUNT
        with _U8_PATCH_LOCK:
            _U8_PATCH_COUNT -= 1
            if _U8_PATCH_COUNT == 0:
                st16._synthesize_pytorch_ref = _U8_SAVED.pop("_synthesize_pytorch_ref")  # type: ignore[assignment]
                st16.SyntheticT16BatchAdapter.next_batch = _U8_SAVED.pop("next_batch")  # type: ignore[method-assign]
                st16.SyntheticT16BatchAdapter.state_dict = _U8_SAVED.pop("state_dict")  # type: ignore[method-assign]
                st16.SyntheticT16BatchAdapter.load_state_dict = _U8_SAVED.pop("load_state_dict")  # type: ignore[method-assign]
                old_probe = _U8_SAVED.pop("_probe_real_clip_t", None)
                if old_probe is None:
                    if hasattr(st16.SyntheticT16BatchAdapter, "_probe_real_clip_t"):
                        delattr(st16.SyntheticT16BatchAdapter, "_probe_real_clip_t")
                else:
                    st16.SyntheticT16BatchAdapter._probe_real_clip_t = old_probe  # type: ignore[attr-defined]
                if _U8_SAVED.pop("prefetcher_clip_t_added", False) and hasattr(vdata.AsyncVOSBatchPrefetcher, "clip_t"):
                    delattr(vdata.AsyncVOSBatchPrefetcher, "clip_t")
                if "_synth_t16_build_recipe_kernel" in _U8_SAVED:
                    st16._synth_t16_build_recipe_kernel = _U8_SAVED.pop("_synth_t16_build_recipe_kernel")  # type: ignore[assignment]

    return _InstallHandle(
        _undo,
        {
            "patched": (
                "_synthesize_pytorch_ref",
                "SyntheticT16BatchAdapter.next_batch",
                "SyntheticT16BatchAdapter.state_dict",
                "_synth_t16_build_recipe_kernel",
                "AsyncVOSBatchPrefetcher.clip_t",
            )
        },
    )


def install_g24c(
    model: nn.Module | None = None,
    *,
    ckpt_or_model_config: Mapping[str, Any] | None = None,
    fov_norm_rope: bool | None = None,
    rope_ref_hw: tuple[int, int] | None = None,
    hyena_base_l_cache: tuple[int, int, int] | None = None,
    hyena_base_omega_0_max: float | None = None,
    hyena_temporal_decouple: bool | None = None,
    rescale_fresh_init: bool = False,
) -> _InstallHandle:
    """Install all G24-C runtime patches (`U1 + U2 + U8`) with atomic rollback on exception."""
    h_cfg = patch_vos_model_config_to_dict()
    try:
        h_rope = patch_rope_cache_mixin_2d_refresh()
    except BaseException:
        h_cfg.remove()
        raise
    try:
        h_u8 = install_g24c_u8_synthetic_horizon_patch()
    except BaseException:
        h_rope.remove()
        h_cfg.remove()
        raise
    try:
        model_report: dict[str, Any] | None = None
        if model is not None:
            model_report = apply_checkpoint_coordinate_geometry(
                model,
                ckpt_or_model_config,
                fov_norm_rope=fov_norm_rope,
                rope_ref_hw=rope_ref_hw,
                hyena_base_l_cache=hyena_base_l_cache,
                hyena_base_omega_0_max=hyena_base_omega_0_max,
                hyena_temporal_decouple=hyena_temporal_decouple,
                rescale_fresh_init=rescale_fresh_init,
            )
    except BaseException:
        h_u8.remove()
        h_rope.remove()
        h_cfg.remove()
        raise

    def _undo_all() -> None:
        h_u8.remove()
        h_rope.remove()
        h_cfg.remove()

    return _InstallHandle(
        _undo_all,
        {
            "config_patch": h_cfg.info,
            "rope_patch": h_rope.info,
            "u8_patch": h_u8.info,
            "model_report": model_report,
        },
    )


def run_gb300_bench(out_json_path: Path | str) -> dict[str, Any]:
    """Execute live GB300 (`sm_103a`) verification + `1024:24 mbs=1 ga=4 gc=none` + `G23-B` `FP8-SDPA` smoke."""
    import copy
    import gc
    import json
    import os
    import shutil
    import subprocess
    import time
    import uuid

    if not torch.cuda.is_available():
        raise RuntimeError("run_gb300_bench requires CUDA (GB300 GPU1)")

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    stamp = files_sha256()

    # Section 1: Standalone & Full 6-Patch Stack git apply check in zero-`.git`-touching `/home` archive trees
    cache_root = Path("/home/catid/gb300_runs/alf_128m/cache/tmp_g24c_bench")
    cache_root.mkdir(parents=True, exist_ok=True)
    stack_results: dict[str, Any] = {}
    for label, patches in (
        ("standalone_head", (PATCH_NAME,)),
        ("full_6patch_stack", (*PATCH_STACK, PATCH_NAME)),
    ):
        wt = cache_root / f"archive_{label}_{os.getpid()}_{uuid.uuid4().hex[:6]}"
        wt.mkdir(parents=True, exist_ok=True)
        try:
            p_arch = subprocess.Popen(
                ["git", "-C", str(_REPO), "archive", "HEAD", "b300_400m_scratch"],
                stdout=subprocess.PIPE,
            )
            p_tar = subprocess.Popen(["tar", "-x", "-C", str(wt)], stdin=p_arch.stdout)
            assert p_arch.stdout is not None
            p_arch.stdout.close()
            if p_tar.wait() != 0 or p_arch.wait() != 0:
                raise RuntimeError(f"git archive | tar extraction failed for {label}")
            touched_set: dict[str, None] = {}
            for pname in patches:
                extra = ["--whitespace=error"] if (pname == PATCH_NAME and label == "standalone_head") else []
                numstat = subprocess.run(
                    ["git", "-C", str(wt), "apply", "--numstat", str(_HERE / pname)],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                for line in numstat.splitlines():
                    if "\t" in line:
                        touched_set[line.split("\t", 2)[2]] = None
                subprocess.run(
                    ["git", "-C", str(wt), "apply", "--check", *extra, str(_HERE / pname)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                subprocess.run(
                    ["git", "-C", str(wt), "apply", *extra, str(_HERE / pname)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            stack_results[label] = {
                "ok": True,
                "patches_applied": list(patches),
                "files_modified": list(touched_set.keys()),
            }
        finally:
            if wt.exists():
                shutil.rmtree(wt, ignore_errors=True)
    stack_results["files_sha256"] = stamp

    # Section 2: Live GPU U1 + U2 Step-0 Fork Parity (`512:16 -> 1024:24`) & Legacy `strict=True` Load Parity
    from second_opt.vos.hyena_nd import HyenaND3D
    from second_opt.vos.models import build_vos_model, partition_vos_model

    torch.manual_seed(2026)
    h512 = HyenaND3D(
        d_model=2048,
        l_cache=(16, 32, 32),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=128,
        film_mode="none",
        backend="triton",
    ).to(dev)
    torch.manual_seed(2026)
    h1024_legacy_bug = HyenaND3D(
        d_model=2048,
        l_cache=(16, 64, 64),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=128,
        film_mode="none",
        backend="triton",
    ).to(dev)
    h1024_legacy_bug.load_state_dict(h512.state_dict(), strict=True)
    assert h512.temporal_kernel is not None and h1024_legacy_bug.temporal_kernel is not None
    with torch.no_grad():
        kt512_bug = h512.temporal_kernel(24)
        kt1024_bug = h1024_legacy_bug.temporal_kernel(24)
        legacy_temporal_rel_l2_jump = float((kt1024_bug - kt512_bug).norm() / kt512_bug.norm())

    set_hyena_module_base_geometry(h512, (16, 32, 32), temporal_decouple=True, rescale_fresh_init=True)
    torch.manual_seed(2026)
    h1024_dec = HyenaND3D(
        d_model=2048,
        l_cache=(16, 64, 64),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=128,
        film_mode="none",
        backend="triton",
    ).to(dev)
    set_hyena_module_base_geometry(h1024_dec, (16, 64, 64), temporal_decouple=True, rescale_fresh_init=True)
    assert h1024_dec.temporal_kernel is not None
    with torch.no_grad():
        decoupled_temporal_max_abs_diff = max(
            float((h512.temporal_kernel(t_v) - h1024_dec.temporal_kernel(t_v)).abs().max().item())
            for t_v in (8, 16, 24, 32)
        )
    u2_omega_512 = float(h512.temporal_kernel.omega_0_max)
    u2_omega_1024 = float(h1024_dec.temporal_kernel.omega_0_max)
    del h512, h1024_legacy_bug, h1024_dec

    # Full `2H:2G:4A` `AsymKV` + `GDN2` + `HyenaND3D` model `512:16 -> 1024:24` step-0 fwd+bwd parity (decoupled + legacy strict)
    fork_parity_records: dict[str, Any] = {}
    for mode_name, is_legacy in (("decoupled_g24c_fork_512x16_to_1024x24", False), ("legacy_strict_ckpt_512x16_to_1024x24", True)):
        torch.manual_seed(303)
        m_parent = build_vos_model(
            "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb",
            t_len=16,
            img_size=512,
            hyena_backend="triton",
            fov_norm_rope=True,
        ).to(dev)
        if not is_legacy:
            decouple_hyena_temporal_omega(m_parent, base_l_cache=(16, 32, 32), rope_ref_hw=(32, 32), rescale_fresh_init=True)
        with torch.no_grad():
            for p in m_parent.parameters():
                p.add_(0.01 * torch.randn_like(p))
        cfg_dict = m_parent.config.to_dict()
        if is_legacy:
            for k_drop in ("rope_ref_hw", "hyena_base_l_cache", "hyena_base_omega_0_max", "hyena_temporal_decouple"):
                cfg_dict.pop(k_drop, None)
        ckpt_blob = {"model_config": cfg_dict, "model_state_dict": copy.deepcopy(m_parent.state_dict())}

        m_child = build_vos_model(
            "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb",
            t_len=24,
            img_size=1024,
            hyena_backend="triton",
            fov_norm_rope=True,
        ).to(dev)
        zero_new_keys = set(m_child.state_dict().keys()) == set(ckpt_blob["model_state_dict"].keys())
        rep_restore = restore_checkpoint_strict(m_child, ckpt_blob)

        pg_p = partition_vos_model(m_parent).build_vos_aux_param_groups(lr=1e-3)
        pg_c = partition_vos_model(m_child).build_vos_aux_param_groups(lr=1e-3)
        aux_pg_match = len(pg_p) == len(pg_c) and all(
            gp["lr"] == gc_i["lr"] and len(gp["params"]) == len(gc_i["params"]) for gp, gc_i in zip(pg_p, pg_c)
        )

        # 1. Exact deterministic FP32 forward + backward parameter-gradient parity (`0.0` across 100% of params!)
        fr_fp32 = torch.randn(1, 12, 3, 128, 128, device=dev, dtype=torch.float32, requires_grad=True)
        fr_fp32_c = fr_fp32.detach().clone().requires_grad_(True)
        pm_fp32 = (torch.rand(1, 1, 128, 128, device=dev) > 0.5).float()
        m_parent.train()
        m_child.train()
        with torch.backends.cudnn.flags(deterministic=True, benchmark=False):
            out_p32 = m_parent(fr_fp32, pm_fp32)
            out_c32 = m_child(fr_fp32_c, pm_fp32)
            max_mask_diff_fp32 = float((out_p32["mask_logits"] - out_c32["mask_logits"]).abs().max().item())
            g_up32 = torch.randn_like(out_p32["mask_logits"])
            (out_p32["mask_logits"] * g_up32).sum().backward()
            (out_c32["mask_logits"] * g_up32).sum().backward()
        max_grad_diff_fp32 = max(
            float((pp.grad - pc.grad).abs().max().item())
            for (_, pp), (_, pc) in zip(m_parent.named_parameters(), m_child.named_parameters())
            if pp.grad is not None and pc.grad is not None
        )
        p_grads_32 = torch.cat(
            [pp.grad.detach().float().reshape(-1) for _, pp in m_parent.named_parameters() if pp.grad is not None]
        )
        c_grads_32 = torch.cat(
            [pc.grad.detach().float().reshape(-1) for _, pc in m_child.named_parameters() if pc.grad is not None]
        )
        rel_l2_grad_diff_fp32 = float((p_grads_32 - c_grads_32).norm() / p_grads_32.norm().clamp_min(1e-12))
        m_parent.zero_grad(set_to_none=True)
        m_child.zero_grad(set_to_none=True)

        # 2. BF16 autocast `T=24` forward (`0.0` exact) + backward vs cuDNN/interpolate atomicAdd noise floor
        fr_test = torch.randn(1, 24, 3, 256, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
        fr_test_c = fr_test.detach().clone().requires_grad_(True)
        pm_test = (torch.rand(1, 1, 256, 256, device=dev) > 0.5).to(torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_p = m_parent(fr_test, pm_test)
            out_c = m_child(fr_test_c, pm_test)
        max_mask_diff = float((out_p["mask_logits"].float() - out_c["mask_logits"].float()).abs().max().item())
        max_occ_diff = (
            float((out_p["occ_logits"].float() - out_c["occ_logits"].float()).abs().max().item())
            if (out_p.get("occ_logits") is not None and out_c.get("occ_logits") is not None)
            else 0.0
        )
        g_up = torch.randn_like(out_p["mask_logits"])
        (out_p["mask_logits"] * g_up).sum().backward()
        (out_c["mask_logits"] * g_up).sum().backward()
        p_grads_1 = torch.cat(
            [pp.grad.detach().float().reshape(-1) for _, pp in m_parent.named_parameters() if pp.grad is not None]
        )
        c_grads_1 = torch.cat(
            [pc.grad.detach().float().reshape(-1) for _, pc in m_child.named_parameters() if pc.grad is not None]
        )
        max_grad_diff_bf16 = float((p_grads_1 - c_grads_1).abs().max().item())
        rel_l2_grad_diff_bf16 = float((p_grads_1 - c_grads_1).norm() / p_grads_1.norm().clamp_min(1e-12))

        fork_parity_records[mode_name] = {
            "zero_new_state_dict_keys": bool(zero_new_keys),
            "aux_param_group_lr_scale_parity": bool(aux_pg_match),
            "restore_report": {
                k: (list(v) if isinstance(v, tuple) else v) for k, v in rep_restore.items()
            },
            "max_abs_diff_mask_logits_fp32_det": max_mask_diff_fp32,
            "max_abs_diff_param_grads_fp32_det": max_grad_diff_fp32,
            "rel_l2_diff_param_grads_fp32_det": rel_l2_grad_diff_fp32,
            "max_abs_diff_mask_logits_bf16": max_mask_diff,
            "max_abs_diff_occ_logits_bf16": max_occ_diff,
            "max_abs_diff_param_grads_bf16": max_grad_diff_bf16,
            "rel_l2_diff_param_grads_bf16": rel_l2_grad_diff_bf16,
        }
        del m_parent, m_child, fr_fp32, fr_fp32_c, pm_fp32, out_p32, out_c32, fr_test, fr_test_c, pm_test, out_p, out_c

    u1_u2_section = {
        "u2_h4k4_d2048_temporal_siren": {
            "legacy_coupled_rel_l2_jump_512_to_1024": round(legacy_temporal_rel_l2_jump, 6),
            "decoupled_omega_0_max_512": u2_omega_512,
            "decoupled_omega_0_max_1024": u2_omega_1024,
            "decoupled_max_abs_diff_T8_16_24_32": decoupled_temporal_max_abs_diff,
        },
        **fork_parity_records,
        "files_sha256": stamp,
    }

    # Section 3: Live GPU U8 `T=24` & `T=32` Triton Non-Clamping + Rank-Uniform Horizon Gate
    from second_opt.vos.data import VOSBatch
    from second_opt.vos.synthetic_t16 import (
        MODE_CLEAN_LONG,
        MODE_CUT_REENTRY,
        MODE_DOUBLE_OCC_REAPPEAR,
        MODE_PINGPONG_CROSSING,
        SyntheticT16BatchAdapter,
        SyntheticT16Config,
        synthesize_long_horizon_clip_gpu,
    )

    def _mk_gpu_coded_batch(t_len: int, hw: int = 64) -> VOSBatch:
        fr = torch.zeros((2, t_len, 3, hw, hw), device=dev, dtype=torch.bfloat16)
        mk = torch.zeros((2, t_len, 1, hw, hw), device=dev, dtype=torch.float32)
        for ti in range(t_len):
            fr[:, ti, 0] = float((ti + 1) * 10)
            fr[:, ti, 1] = float((ti + 1) * 3)
            mk[:, ti, 0, 8 + (ti % 16) : 24 + (ti % 16), 8 + (ti % 16) : 24 + (ti % 16)] = 1.0
        vf = torch.ones((2, t_len), device=dev, dtype=torch.bool)
        pm = mk.sum(dim=(2, 3, 4)) > 0.5
        return VOSBatch(
            frames=fr,
            prompt_mask=mk[:, 0].clone(),
            target_masks=mk,
            valid_frame_mask=vf,
            present_mask=pm,
            ignore_pixel_mask=None,
            sample_weights=torch.ones((2,), device=dev, dtype=torch.float32),
            dataset_ids=torch.zeros((2,), device=dev, dtype=torch.int64),
            is_pad=None,
        )

    class _SimplePref:
        def __init__(self, b: VOSBatch) -> None:
            self.b = b
            self.clip_t = int(b.frames.shape[1])
            self.calls = 0

        def next_batch(self) -> VOSBatch:
            self.calls += 1
            return self.b

    with install_g24c_u8_synthetic_horizon_patch():
        b8_gpu = _mk_gpu_coded_batch(8, hw=64)
        b16_real_gpu = _mk_gpu_coded_batch(16, hw=64)
        rank_shapes: dict[str, list[int]] = {}
        real_calls_total = 0
        for r_idx in range(4):
            rp = _SimplePref(b16_real_gpu)
            tp = _SimplePref(b8_gpu)
            ad = SyntheticT16BatchAdapter(
                config="gen7_safe", real_t16_prefetcher=rp, real_t16_mix_prob=0.70, seed=42, rank=r_idx
            )
            b24 = ad.next_batch(tp, target_hw=64, target_t=24)
            b32 = ad.next_batch(tp, target_hw=64, target_t=32)
            rank_shapes[f"rank{r_idx}"] = [int(b24.frames.shape[1]), int(b32.frames.shape[1])]
            real_calls_total += rp.calls

        clamped_pairs = 0
        checked_pairs = 0
        triton_vs_py_zero_drift_max_diff = 0.0
        for tt in (24, 32):
            for mode in (MODE_DOUBLE_OCC_REAPPEAR, MODE_PINGPONG_CROSSING, MODE_CUT_REENTRY, MODE_CLEAN_LONG):
                cfg_probe = SyntheticT16Config(
                    force_mode=mode,
                    p_gap_cutaway=1.0,
                    p_gap_pan_out=0.0,
                    p_gap_sweeping_occ=0.0,
                    max_scale_delta=0.0,
                    max_shift=0.0,
                    max_lum_delta=0.0,
                    crossing_max_shift=0.0,
                    crossing_scale_min=1.0,
                    crossing_scale_max=1.0,
                )
                out_tr, meta_tr = synthesize_long_horizon_clip_gpu(
                    b8_gpu,
                    config=cfg_probe,
                    target_t=tt,
                    return_metadata=True,
                    use_triton=True,
                    generator=torch.Generator(device=dev).manual_seed(1100 + tt + mode),
                )
                if mode in (MODE_DOUBLE_OCC_REAPPEAR, MODE_CUT_REENTRY, MODE_CLEAN_LONG):
                    out_py, _ = synthesize_long_horizon_clip_gpu(
                        b8_gpu,
                        config=cfg_probe,
                        target_t=tt,
                        return_metadata=True,
                        use_triton=False,
                        generator=torch.Generator(device=dev).manual_seed(1100 + tt + mode),
                    )
                    triton_vs_py_zero_drift_max_diff = max(
                        triton_vs_py_zero_drift_max_diff,
                        float((out_tr.frames.float() - out_py.frames.float()).abs().max().item()),
                        float((out_tr.target_masks.float() - out_py.target_masks.float()).abs().max().item()),
                    )
                rm = out_tr.frames[0, :, 0].float().mean(dim=(-1, -2)).tolist()
                for idx_t in range(tt - 1):
                    same_occ = bool(meta_tr.is_occluded_frame[0, idx_t] == meta_tr.is_occluded_frame[0, idx_t + 1])
                    no_cr = not bool(
                        meta_tr.is_distractor_crossing_frame[0, idx_t]
                        or meta_tr.is_distractor_crossing_frame[0, idx_t + 1]
                    )
                    if same_occ and no_cr:
                        checked_pairs += 1
                        if abs(rm[idx_t + 1] - rm[idx_t]) <= 1.0:
                            clamped_pairs += 1

        # Also compile `IS_T16=True` & `FORCE_MODE=-1` specializations and run mandatory `ptxas-blackwell -arch=sm_103a`
        # (`-O3` AND `-lineinfo --regAllocOptLevel=2`) 0/0/0 B spill + 0 divergent-barrier gate!
        for tt_extra in (16, 24):
            _ = synthesize_long_horizon_clip_gpu(
                b8_gpu,
                config=SyntheticT16Config(force_mode=None),
                target_t=tt_extra,
                return_metadata=False,
                use_triton=True,
                generator=torch.Generator(device=dev).manual_seed(1300 + tt_extra),
            )
        from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan as scan_ptx_barriers
        from second_opt.vos import synthetic_t16 as _st16_mod

        u8_kern_obj = _st16_mod._synth_t16_build_recipe_kernel
        ptx_by_hash: dict[str, str] = {}
        for cache_attr in ("cache", "device_caches"):
            for dc_val in getattr(u8_kern_obj, cache_attr, {}).values():
                kern_map = dc_val[0] if (isinstance(dc_val, tuple) and dc_val and isinstance(dc_val[0], dict)) else dc_val
                if isinstance(kern_map, dict):
                    for compiled in kern_map.values():
                        ptx_txt = getattr(compiled, "asm", {}).get("ptx")
                        if isinstance(ptx_txt, str) and "_u8_synth_t16_build_recipe_kernel" in ptx_txt:
                            ptx_by_hash[hashlib.sha256(ptx_txt.encode()).hexdigest()] = ptx_txt
        triton_cdir = os.environ.get("TRITON_CACHE_DIR", "")
        if triton_cdir and Path(triton_cdir).is_dir():
            for ptx_p in sorted(Path(triton_cdir).rglob("_u8_synth_t16_build_recipe_kernel.ptx")):
                ptx_txt = ptx_p.read_text(encoding="utf-8")
                if ".entry" in ptx_txt:
                    ptx_by_hash[hashlib.sha256(ptx_txt.encode()).hexdigest()] = ptx_txt
        ptx_blobs = list(ptx_by_hash.values())
        if not ptx_blobs:
            raise RuntimeError("No PTX blobs found for _u8_synth_t16_build_recipe_kernel ptxas audit")
        max_regs = 0
        worst_stack = 0
        worst_spill_st = 0
        worst_spill_ld = 0
        div_barriers = 0
        for ptx_txt in ptx_blobs:
            regs_i, stack_i, sst_i, sld_i = ptxas_stats(ptx_txt, arch="sm_103a")
            max_regs = max(max_regs, int(regs_i))
            worst_stack = max(worst_stack, int(stack_i))
            worst_spill_st = max(worst_spill_st, int(sst_i))
            worst_spill_ld = max(worst_spill_ld, int(sld_i))
            div_barriers += len(scan_ptx_barriers(ptx_txt))
        if worst_stack != 0 or worst_spill_st != 0 or worst_spill_ld != 0 or div_barriers != 0:
            raise RuntimeError(
                f"U8 recipe kernel failed sm_103a ptxas/barrier gate: stack={worst_stack}B, "
                f"spill_st={worst_spill_st}B, spill_ld={worst_spill_ld}B, div_barriers={div_barriers}"
            )
        ptxas_u8_audit = {
            "arch": "sm_103a",
            "flag_sets": ["-O3", "-lineinfo --regAllocOptLevel=2"],
            "specializations_audited": len(ptx_blobs),
            "max_regs": max_regs,
            "worst_stack_bytes": worst_stack,
            "worst_spill_stores_bytes": worst_spill_st,
            "worst_spill_loads_bytes": worst_spill_ld,
            "divergent_barriers": div_barriers,
            "zero_spills_o3_and_ra2": True,
        }
        del b8_gpu, b16_real_gpu

    u8_section = {
        "rank_uniform_horizon_gate_t24_t32": {
            "rank_output_horizons": rank_shapes,
            "real_t16_prefetcher_calls_during_t24_t32": real_calls_total,
            "zero_t16_leaks": all(v == [24, 32] for v in rank_shapes.values()) and real_calls_total == 0,
        },
        "triton_gpu_non_clamping_t24_t32_all_4_modes": {
            "checked_adjacent_frame_pairs": checked_pairs,
            "static_clamped_adjacent_pairs": clamped_pairs,
            "triton_vs_pytorch_zero_drift_max_abs_diff": triton_vs_py_zero_drift_max_diff,
        },
        "ptxas_sm103a_recipe_kernel_audit": ptxas_u8_audit,
        "files_sha256": stamp,
    }

    # Section 4: Live GB300 Full `400M H4-K4` (`964.47M` total / `398.24M` active) Smoke on
    # `1024:24 mbs=1 ga=4 gc=none` + `G23-B` `FP8-SDPA` + `G23-A` Geometry Relax + `G24-C` (`U1 + U2 + U8`)!
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    from gb300_speedup_lab.walnut_h4k4_lab import g23_mxfp8_m_align_sm103 as g23a_mod
    from gb300_speedup_lab.walnut_h4k4_lab import stack_435353a_on_h4k4 as h4k4_mod
    from gb300_speedup_lab.walnut_h4k4_lab.g23_1024_hotspot_fusions_sm103 import install_g23b, lens_for
    from gb300_speedup_lab.walnut_h4k4_lab.g23_mxfp8_m_align_sm103 import (
        Trainer23A,
        Trainer23ACfg,
        geometry,
        install_g23_geometry_relax,
    )

    undo_g23a = install_g23_geometry_relax()
    try:
        with install_g24c():
            t_cfg = Trainer23ACfg(
                img=1024,
                T=24,
                mbs=1,
                ga=4,
                precision="bf16_fp8sdpa",
                compile_regions=True,
                fast_stack_rung="g14",
                ddp=False,
                seed=42,
            )
            # Apply G24-C U1+U2 geometry INSIDE `build_walnut_h4k4_model` BEFORE `Trainer23A` constructs `self.opt`,
            # `walnut_fast_stack_v1`, and `regional_compile`, so `trainer.opt`'s `pos_linear` param_groups carry the
            # exact decoupled `(16, 32, 32)` `_lr_scale`s (`[P1-4a]`)!
            orig_build_h4k4 = h4k4_mod.build_walnut_h4k4_model
            g24c_rep_holder: dict[str, Any] = {}

            def _build_h4k4_pre_opt(*b_args: Any, **b_kwargs: Any) -> Any:
                m_built = orig_build_h4k4(*b_args, **b_kwargs)
                g24c_rep_holder["report"] = decouple_hyena_temporal_omega(
                    m_built,
                    base_l_cache=(16, 32, 32),
                    rope_ref_hw=(32, 32),
                    rescale_fresh_init=True,
                )
                return m_built

            h4k4_mod.build_walnut_h4k4_model = _build_h4k4_pre_opt  # type: ignore[assignment]
            try:
                trainer = Trainer23A(t_cfg, dev)
            finally:
                h4k4_mod.build_walnut_h4k4_model = orig_build_h4k4  # type: ignore[assignment]

            try:
                g24c_rep = g24c_rep_holder["report"]
                g23b_rep = install_g23b(trainer.model, img=1024, T=(8, 16, 24, 32))

                # Audit live `trainer.opt` `param_groups` to prove `pos_linear` LRs match decoupled `(16, 32, 32)` omega!
                param_lr_by_id = {id(p): float(pg["lr"]) for pg in trainer.opt.param_groups for p in pg["params"]}
                sp_pos_lrs: list[float] = []
                tm_pos_lrs: list[float] = []
                sp_omegas: list[float] = []
                tm_omegas: list[float] = []
                seen_h: set[int] = set()
                for mod in trainer.model.modules():
                    orig_m = getattr(mod, "_orig_mod", mod)
                    if id(orig_m) in seen_h:
                        continue
                    seen_h.add(id(orig_m))
                    if isinstance(orig_m, HyenaND3D):
                        sp_pos_lrs.append(param_lr_by_id[id(orig_m.kernel_gen.pos_linear.weight)])
                        sp_omegas.append(float(orig_m.kernel_gen.omega_0_max))
                        if orig_m.temporal_kernel is not None:
                            tm_pos_lrs.append(param_lr_by_id[id(orig_m.temporal_kernel.pos_linear.weight)])
                            tm_omegas.append(float(orig_m.temporal_kernel.omega_0_max))
                expected_lr_ratio = sp_omegas[0] / tm_omegas[0]
                actual_lr_ratio = tm_pos_lrs[0] / sp_pos_lrs[0]
                if not (
                    len(sp_pos_lrs) == 4
                    and len(tm_pos_lrs) == 4
                    and abs(actual_lr_ratio - expected_lr_ratio) <= 1e-6 * expected_lr_ratio
                ):
                    raise RuntimeError(
                        f"Optimizer pos_linear LR mismatch: sp={sp_pos_lrs}, tm={tm_pos_lrs}, "
                        f"ratio={actual_lr_ratio} vs expected {expected_lr_ratio}"
                    )
                opt_pos_lr_audit = {
                    "n_hyena_blocks": len(sp_pos_lrs),
                    "spatial_omega_0_max": round(sp_omegas[0], 6),
                    "temporal_omega_0_max": round(tm_omegas[0], 6),
                    "spatial_pos_linear_lr": sp_pos_lrs[0],
                    "temporal_pos_linear_lr": tm_pos_lrs[0],
                    "temporal_over_spatial_lr_ratio": round(actual_lr_ratio, 6),
                    "expected_omega_ratio": round(expected_lr_ratio, 6),
                    "verified_pre_opt_decoupled_lrs": True,
                }

                total_params = sum(p.numel() for p in trainer.model.parameters())
                lq_24, lkv_24 = lens_for(1024, 24)
                geom_24 = geometry(1, 1024, 24)

                # 2 warmup steps (Step 1 = Inductor regional compile + S15 ring init; Step 2 = Optimizer CUDA-Graph capture)
                t0_w = time.perf_counter()
                warm_step1 = trainer.step(seed=1, do_opt=True)
                warm_step2 = trainer.step(seed=2, do_opt=True)
                warmup_wall_s = time.perf_counter() - t0_w

                # Live U8 `1024:24` `ga=4` end-to-end training step (`fwd + crit + bwd + opt`) fed directly by
                # `SyntheticT16BatchAdapter` with a `T=16` real prefetcher attached at `mix_prob=0.70` (`[P1-4a]`)!
                b_t8_1024 = VOSBatch(
                    frames=torch.randn((1, 8, 3, 1024, 1024), device=dev, dtype=torch.bfloat16),
                    prompt_mask=(torch.rand((1, 1, 1024, 1024), device=dev) > 0.7).float(),
                    target_masks=(torch.rand((1, 8, 1, 1024, 1024), device=dev) > 0.7).float(),
                    valid_frame_mask=torch.ones((1, 8), device=dev, dtype=torch.bool),
                    present_mask=torch.ones((1, 8), device=dev, dtype=torch.bool),
                    ignore_pixel_mask=None,
                    sample_weights=torch.ones((1,), device=dev, dtype=torch.float32),
                    dataset_ids=torch.zeros((1,), device=dev, dtype=torch.int64),
                    is_pad=None,
                )
                b_t16_short = VOSBatch(
                    frames=torch.randn((1, 16, 3, 1024, 1024), device=dev, dtype=torch.bfloat16),
                    prompt_mask=b_t8_1024.prompt_mask,
                    target_masks=(torch.rand((1, 16, 1, 1024, 1024), device=dev) > 0.7).float(),
                    valid_frame_mask=torch.ones((1, 16), device=dev, dtype=torch.bool),
                    present_mask=torch.ones((1, 16), device=dev, dtype=torch.bool),
                    ignore_pixel_mask=None,
                    sample_weights=b_t8_1024.sample_weights,
                    dataset_ids=b_t8_1024.dataset_ids,
                    is_pad=None,
                )
                rp_1024 = _SimplePref(b_t16_short)
                tp_1024 = _SimplePref(b_t8_1024)
                u8_live_adapter = SyntheticT16BatchAdapter(
                    config="gen7_safe",
                    real_t16_prefetcher=rp_1024,
                    real_t16_mix_prob=0.70,
                    seed=42,
                    rank=0,
                )
                u8_micro_horizons: list[int] = []
                orig_make_batch = g23a_mod.make_batch

                def _u8_make_batch(B_mb: int, T_mb: int, S_mb: int, dev_mb: torch.device, seed_mb: int) -> dict[str, torch.Tensor]:
                    del B_mb, dev_mb, seed_mb
                    vb = u8_live_adapter.next_batch(tp_1024, target_hw=int(S_mb), target_t=int(T_mb))
                    u8_micro_horizons.append(int(vb.frames.shape[1]))
                    return {
                        "frames": vb.frames,
                        "prompt": vb.prompt_mask.float().contiguous(),
                        "targets": vb.target_masks.float().contiguous(),
                        "valid_frame_mask": vb.valid_frame_mask.float().contiguous(),
                    }

                g23a_mod.make_batch = _u8_make_batch  # type: ignore[assignment]
                try:
                    u8_live_step = trainer.step(seed=77, do_opt=True)
                finally:
                    g23a_mod.make_batch = orig_make_batch  # type: ignore[assignment]
                u8_real_calls = int(rp_1024.calls)
                del b_t8_1024, b_t16_short, rp_1024, tp_1024, u8_live_adapter
                if u8_micro_horizons != [24, 24, 24, 24] or u8_real_calls != 0 or not all(
                    math.isfinite(lv) for lv in u8_live_step["loss"]
                ):
                    raise RuntimeError(
                        f"U8 live 1024:24 step check failed: horizons={u8_micro_horizons}, "
                        f"real_calls={u8_real_calls}, losses={u8_live_step['loss']}"
                    )

                torch.cuda.reset_peak_memory_stats(dev)
                timed_steps = [trainer.step(seed=10 + s_i, do_opt=True) for s_i in range(3)]
                peak_alloc_gib = float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
                peak_reserved_gib = float(torch.cuda.max_memory_reserved(dev)) / float(1024**3)
                all_losses = [lv for st in [warm_step1, warm_step2, u8_live_step, *timed_steps] for lv in st["loss"]]
                all_finite = all(math.isfinite(lv) for lv in all_losses)
                mean_step_ms = sum(st["total_ms"] for st in timed_steps) / len(timed_steps)
                mean_fwd_ms = sum(st["fwd_ms"] for st in timed_steps) / len(timed_steps)
                mean_bwd_ms = sum(st["bwd_ms"] for st in timed_steps) / len(timed_steps)
                mean_opt_ms = sum(st["opt_ms"] for st in timed_steps) / len(timed_steps)
                smoke_section = {
                    "config": {
                        "model": "Walnut 400M H4-K4 (HHAAHHAA, d_model=2048, 4x64 top-4 GMoE)",
                        "total_params": int(total_params),
                        "img_size": 1024,
                        "t_len": 24,
                        "micro_batch_size": 1,
                        "grad_accum": 4,
                        "grad_checkpoint": "none",
                        "precision": "bf16_fp8sdpa",
                        "compile_regions": True,
                    },
                    "geometry_1024_t24": {**geom_24, "L_q": lq_24, "L_kv_asym": lkv_24},
                    "g23b_fp8_sdpa_report": g23b_rep,
                    "g24c_coordinate_report": {
                        k: (list(v) if isinstance(v, tuple) else v) for k, v in g24c_rep.items()
                    },
                    "optimizer_pos_linear_lr_audit": opt_pos_lr_audit,
                    "u8_live_1024_t24_step_verification": {
                        "microbatch_horizons": u8_micro_horizons,
                        "real_t16_prefetcher_calls": u8_real_calls,
                        "step_ms": round(float(u8_live_step["total_ms"]), 2),
                        "microbatch_losses": [round(x, 5) for x in u8_live_step["loss"]],
                        "all_finite": all(math.isfinite(x) for x in u8_live_step["loss"]),
                    },
                    "warmup_compile_step_s": round(warmup_wall_s, 3),
                    "mean_step_ms": round(mean_step_ms, 2),
                    "mean_fwd_ms": round(mean_fwd_ms, 2),
                    "mean_bwd_ms": round(mean_bwd_ms, 2),
                    "mean_opt_ms": round(mean_opt_ms, 2),
                    "clips_per_s": round(4.0 / (mean_step_ms / 1000.0), 3),
                    "frames_per_s": round((4.0 * 24.0) / (mean_step_ms / 1000.0), 2),
                    "peak_alloc_gib": round(peak_alloc_gib, 3),
                    "peak_reserved_gib": round(peak_reserved_gib, 3),
                    "all_losses_finite": bool(all_finite),
                    "microbatch_losses": [round(x, 5) for x in all_losses],
                    "timed_steps_raw": timed_steps,
                    "files_sha256": stamp,
                }
            finally:
                trainer.close()
                del trainer
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        undo_g23a()

    payload = {
        "task": "G24-C (U1 + U2 + U8 Stackable Upstream Patch + Zero-Edit Drop-In)",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": {
            "name": props.name,
            "sm": f"sm_{props.major}{props.minor}",
            "total_memory_gib": round(float(props.total_memory) / float(1024**3), 2),
            "torch_version": torch.__version__,
        },
        "files_sha256": stamp,
        "patch_and_stack_verification": stack_results,
        "u1_u2_fork_resume_step0_and_legacy_strict_parity_gpu": u1_u2_section,
        "u8_t24_t32_triton_gpu_and_rank_uniform_gate": u8_section,
        "live_gb300_1024_t24_h4k4_fp8sdpa_smoke": smoke_section,
    }
    out_p = Path(out_json_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


__all__ = [
    "PATCH_NAME",
    "PATCH_STACK",
    "TOUCHED",
    "apply_checkpoint_coordinate_geometry",
    "bounded_pingpong_index",
    "decouple_hyena_temporal_omega",
    "files_sha256",
    "infer_checkpoint_coordinate_kwargs",
    "install_g24c",
    "install_g24c_u8_synthetic_horizon_patch",
    "patch_rope_cache_mixin_2d_refresh",
    "patch_vos_model_config_to_dict",
    "restore_checkpoint_strict",
    "run_gb300_bench",
    "set_hyena_module_base_geometry",
]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Run G24-C GB300 verification & 1024:24 H4-K4 FP8-SDPA smoke.")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path("/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g24c_u2_hyena_temporal_decouple_gb300_bench.json"),
    )
    ns = ap.parse_args()
    res = run_gb300_bench(ns.out_json)
    print(
        f"[G24-C] GB300 bench complete -> {ns.out_json} | "
        f"1024:24 mbs=1 ga=4 gc=none step={res['live_gb300_1024_t24_h4k4_fp8sdpa_smoke']['mean_step_ms']}ms "
        f"peak={res['live_gb300_1024_t24_h4k4_fp8sdpa_smoke']['peak_alloc_gib']}GiB "
        f"fp8_sdpa_accept={res['live_gb300_1024_t24_h4k4_fp8sdpa_smoke']['g23b_fp8_sdpa_report']['all_modules_accept']}",
        flush=True,
    )
