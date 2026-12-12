"""Surgical Regional `torch.compile` Wrapper (`Gen 6D`) for 8× NVIDIA B300 (`sm_103`).

Compiles ONLY pure-PyTorch high-resolution stem/decoder/correlation-glue/loss regions
with `mode="default", dynamic=False, fullgraph=True`:
  - `stem`, `patch_embed`, `anchor_tok` (`encode` / `project_to_decoder`), `enc2d`,
    `compressor`, `corr_enc`, `mid_corr_block`, `decoder` (using in-place `mod.compile(...)`
    so `state_dict()`, `partition_vos_model()`, `PowerModelEMA`, and `DDP` parameter
    identities and key names remain 100% unchanged — zero `_orig_mod.` drift!).
  - Optional `VOSLoss` -> `CompilableVOSLoss` with 0-D FP32 GPU buffer scalars, static
    `k_max` OHEM masking, and bit-exact `top_z` reuse for `joint_empty` (`256×` smaller
    `logsigmoid+expm1` pass!).
  - Explicitly keeps `VOSHybridBlock` (`blocks`), `HyenaND3D`, `GDN2` Triton kernels,
    `FlashAttention3D`, `FP8Linear`, and `VOSMLP` EAGER so step-2500 `FP8 -> BF16`
    cooldown triggers ZERO Dynamo recompiles!

Also provides:
  - `eval_eager_guard(model)`: `torch.compiler.set_stance("force_eager")` + full snapshot &
    restore of all module-level and instance-level dynamic resolution dict caches so
    variable-aspect validation triggers ZERO recompiles and ZERO post-val re-tracing.
  - `invalidate_eval_filter_cache(model)`: clears `HyenaND3D` static eval filter caches on
    `EMA.swap_in()` / weight mutation.
  - `patch_channels_last_1x1(model)`: converts ALL 4D `nn.Conv2d` weights (incl. `1x1`
    convs) in stem/decoder/corr subtrees to `channels_last`, eliminating DDP `reducer.cpp:337`
    grad-stride mismatch warnings.
"""

from __future__ import annotations

import contextlib
import math
import os
import types
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos import metrics as _vos_metrics
from second_opt.vos import models as _vos_models
from second_opt.vos.metrics import (
    VOSLoss,
    _morphological_boundary_band,
    _sampled_lovasz_hinge_visible,
    compute_corr_aux_loss,
    compute_distractor_loss,
    compute_pointrend_loss,
    compute_uncertainty_loss,
)

# Standard pure-PyTorch model submodule targets (never includes `blocks` / `VOSHybridBlock`!)
REGIONAL_COMPILE_MODULE_ATTRS: tuple[str, ...] = (
    "stem",
    "patch_embed",
    "enc2d",
    "compressor",
    "corr_enc",
    "anchor_cv_in",
    "adj_corr_in",
    "mid_corr_block",
    "decoder",
)

# Channels-last Conv2d owner subtrees (includes `patch_embed` so `prompt_proj.weight` matches cuDNN NHWC grad strides!)
CHANNELS_LAST_CONV_ATTRS: tuple[str, ...] = (
    "stem",
    "patch_embed",
    "patch_embed_hi",
    "enc2d",
    "decoder",
    "corr_enc",
    "mid_corr_block",
    "hi_in",
    "lo_s16",
    "lo_s32",
    "anchor_tok",
    "roi_refiner",
    "cutie_drm",
    "recycle_conv",
)

# Instance-level dynamic cache dict attribute names across `second_opt.vos`
_INSTANCE_CACHE_ATTRS: tuple[str, ...] = (
    "_rope_tables",
    "_asym_rope_tables",
    "_grid_cache",
    "_ptr_grid_cache",
    "_zero_ignore_cache",
    "_zero_distractor_cache",
    "_causal_mask_cache",
    "_rope_cache",
    "_coord_cache",
    "_scan_mask_cache",
    "_scalar_cache",
    "_eval_filter_cache",
)

# All mutable float scalar attributes on `VOSLoss` backed by 0-D GPU buffers
_VOS_LOSS_SCALAR_FIELDS: tuple[str, ...] = (
    "bce_weight",
    "focal_weight",
    "focal_gamma",
    "focal_alpha",
    "dice_weight",
    "boundary_weight",
    "occ_weight",
    "prompt_recon_weight",
    "aux_weight",
    "dice_eps",
    "ohem_weight",
    "ohem_top_frac",
    "ohem_pos_weight",
    "ohem_label_smoothing",
    "lovasz_weight",
    "tversky_weight",
    "tversky_alpha",
    "tversky_beta",
    "boundary_tversky_weight",
    "corr_aux_weight",
    "empty_max_logit_weight",
    "empty_max_logit_margin",
    "scale_area_beta",
    "scale_area_ref",
    "scale_area_min",
    "scale_area_max",
    "occ_pos_weight",
    "occ_focal_gamma",
    "joint_empty_weight",
    "pointrend_weight",
    "unc_weight",
    "pass1_aux_weight",
    "distractor_loss_weight",
    "distractor_margin",
    "distractor_gamma",
)

# Gen 9 FP32 auxiliary loss scalar buffers (0-D FP32 GPU buffers -> 0 Dynamo recompiles!)
_GEN9_LOSS_SCALAR_DEFAULTS: dict[str, float] = {
    "distractor_topk_blend": 0.5,
    "distractor_min_pixels": 4.0,
    "proto_loss_weight": 0.0,
    "proto_margin_same": 0.25,
    "proto_margin_anc": 0.20,
    "flicker_loss_weight": 0.0,
    "flicker_occ_weight": 0.0,
    "occ_brier_weight": 0.0,
}

_ALL_LOSS_SCALAR_FIELDS: frozenset[str] = frozenset(
    (*_VOS_LOSS_SCALAR_FIELDS, *_GEN9_LOSS_SCALAR_DEFAULTS.keys())
)

_FLICKER_EPS_COMP: float = 1.0e-3
_FLICKER_GUARD_RADIUS_COMP: int = 2


def _safe_l2_normalize_loss(x: torch.Tensor, dim: int = -1, eps_sq: float = 1.0e-12) -> torch.Tensor:
    """Zero-NaN-grad FP32 L2 normalization for `L_proto` (safe when `x == 0` on empty/masked frames)."""
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + float(eps_sq))


@dataclass
class RegionalCompileReport:
    """Summary of regions compiled and Dynamo configuration applied."""

    mode: str
    dynamic: bool
    fullgraph: bool
    compiled_regions: list[str] = field(default_factory=list)
    compiled_gdn2_prologues: int = 0
    compiled_criterion: bool = False
    patched_coords_modules: int = 0
    channels_last_1x1_convs: int = 0


def _unwrap_module(mod: nn.Module) -> nn.Module:
    cur: nn.Module = mod
    while hasattr(cur, "module") or hasattr(cur, "_orig_mod"):
        if hasattr(cur, "module"):
            cur = getattr(cur, "module")
        elif hasattr(cur, "_orig_mod"):
            cur = getattr(cur, "_orig_mod")
    return cur


def _infer_model_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def configure_dynamo_for_regional_compile(
    *,
    cache_size_limit: int = 64,
    recompile_limit: int = 64,
    accumulated_cache_size_limit: int = 512,
    optimize_ddp: bool = False,
) -> None:
    """Configure PyTorch Dynamo & Inductor flags for zero-thrash regional compilation."""
    torch._dynamo.config.cache_size_limit = int(cache_size_limit)
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = int(recompile_limit)
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = int(accumulated_cache_size_limit)
    torch._dynamo.config.optimize_ddp = bool(optimize_ddp)
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    try:
        import torch._inductor.config as _icfg

        _icfg.fx_graph_cache = True
        # PyTorch 2.15 defaults `triton.autotune_pointwise=True`, which adds ~10-15s cold compile
        # with zero steady-state gain on B300.
        if hasattr(_icfg, "triton") and hasattr(_icfg.triton, "autotune_pointwise"):
            _icfg.triton.autotune_pointwise = False
    except Exception:
        pass
    # Pre-warm lazy kernel module globals before Dynamo traces any region
    _vos_models._get_corr_kernels()
    _vos_models._get_fp8_fused()
    if hasattr(_vos_models, "_get_fused_gn"):
        try:
            _vos_models._get_fused_gn()
        except Exception:
            pass
    if hasattr(_vos_models, "_get_nvfp4_mlp"):
        try:
            _vos_models._get_nvfp4_mlp()
        except Exception:
            pass


def patch_channels_last_1x1(model: nn.Module) -> int:
    """Convert ALL 4D `nn.Conv2d` weights (including `1x1` convs!) in stem/decoder/corr subtrees
    to `torch.channels_last`, preserving exact `nn.Parameter` object identities.

    Skips `SobelS4PixelShuffle4x.weight_net[0].conv` (`1x1` sliced weight stays contiguous so
    Wave-6C stride-2 `2x2` `SliceBackward0` matches `w.stride() == w.grad.stride()` with 0 DDP
    `reducer.cpp:337` warnings per `#731` P0-3!).
    """
    raw = _unwrap_module(model)
    skip_conv_ids: set[int] = set()
    ps4x_cls = getattr(_vos_models, "SobelS4PixelShuffle4x", None)
    if ps4x_cls is not None:
        for sub in raw.modules():
            orig_sub = getattr(sub, "_orig_mod", sub)
            if isinstance(orig_sub, ps4x_cls):
                wn = getattr(orig_sub, "weight_net", None)
                cga0 = wn[0] if isinstance(wn, (nn.Sequential, nn.ModuleList)) and len(wn) > 0 else wn
                conv0 = getattr(cga0, "conv", None)
                if isinstance(conv0, nn.Conv2d) and conv0.kernel_size == (1, 1):
                    skip_conv_ids.add(id(conv0.weight))

    converted = 0
    seen_ids: set[int] = set()
    for attr in CHANNELS_LAST_CONV_ATTRS:
        mod = getattr(raw, attr, None)
        if not isinstance(mod, nn.Module):
            continue
        for sub in mod.modules():
            orig = getattr(sub, "_orig_mod", sub)
            if isinstance(orig, nn.Conv2d) and orig.weight.ndim == 4:
                wid = id(orig.weight)
                if wid in seen_ids or wid in skip_conv_ids:
                    continue
                seen_ids.add(wid)
                orig.weight.data = orig.weight.data.to(memory_format=torch.channels_last)
                converted += 1

    for sub in raw.modules():
        orig = getattr(sub, "_orig_mod", sub)
        if hasattr(orig, "_channels_last_input"):
            orig._channels_last_input = True
    return converted


def invalidate_eval_filter_cache(model: nn.Module | None) -> int:
    """Invalidate static eval-mode SIREN/FFT filter caches (e.g. after `EMA.swap_in()`)."""
    if model is None:
        return 0
    raw = _unwrap_module(model)
    cleared = 0
    seen: set[int] = set()
    for mod in raw.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if id(orig) in seen:
            continue
        seen.add(id(orig))
        fn = getattr(orig, "invalidate_eval_filter_cache", None)
        if callable(fn):
            fn()
            cleared += 1
        else:
            cache = getattr(orig, "_eval_filter_cache", None)
            if isinstance(cache, dict) and cache:
                cache.clear()
                cleared += 1
    return cleared


def _collect_module_level_caches() -> list[dict[Any, Any]]:
    """Return references to all global dynamic-resolution dict caches in `second_opt.vos`."""
    caches: list[dict[Any, Any]] = []
    seen: set[int] = set()

    def _add(obj: Any) -> None:
        if isinstance(obj, dict) and id(obj) not in seen:
            seen.add(id(obj))
            caches.append(obj)

    try:
        from second_opt.vos import hyena_nd as _hnd

        for name in ("_DFT_CACHE", "_SPATIAL_2D_DFT_CACHE", "_CONV1D_T_DIAG_CACHE"):
            _add(getattr(_hnd, name, None))
    except Exception:
        pass

    try:
        from second_opt.vos import corr_kernels as _ck

        _add(getattr(_ck, "_COORD_CACHE", None))
    except Exception:
        pass

    for name in ("_DISK_KERNEL_CACHE", "_DISK_KERNEL_TORCH_CACHE"):
        _add(getattr(_vos_metrics, name, None))

    try:
        from second_opt.vos import data as _vdata

        _add(getattr(_vdata, "_SPATIAL_COORD_CACHE", None))
    except Exception:
        pass

    return caches


def _collect_instance_caches(roots: Sequence[nn.Module]) -> list[dict[Any, Any]]:
    caches: list[dict[Any, Any]] = []
    seen_dicts: set[int] = set()
    seen_mods: set[int] = set()

    for root in roots:
        if root is None:
            continue
        for mod in root.modules():
            for candidate in (mod, getattr(mod, "_orig_mod", None)):
                if candidate is None or id(candidate) in seen_mods:
                    continue
                seen_mods.add(id(candidate))
                for attr in _INSTANCE_CACHE_ATTRS:
                    val = getattr(candidate, attr, None)
                    if isinstance(val, dict) and id(val) not in seen_dicts:
                        seen_dicts.add(id(val))
                        caches.append(val)
    return caches


@contextlib.contextmanager
def eval_eager_guard(
    model: nn.Module | None = None,
    *,
    extra_modules: Sequence[nn.Module] = (),
) -> Iterator[None]:
    """Run variable-aspect validation strictly in eager mode with dynamic-cache snapshot/restore.

    Guarantees:
      1. Enters `torch.compiler.set_stance("force_eager")` so variable-aspect `(H, W)` eval
         NEVER triggers Dynamo tracing, guards, or recompilation.
      2. Snapshots all module-level and instance-level dynamic resolution dicts on entry and
         restores their exact keys/values in-place on exit (even on exception), preventing
         cache bloat and post-val re-tracing.
    """
    roots: list[nn.Module] = []
    if model is not None:
        roots.append(model)
        unwrapped = _unwrap_module(model)
        if unwrapped is not model:
            roots.append(unwrapped)
    for m in extra_modules:
        if m is not None:
            roots.append(m)

    tracked_dicts = _collect_module_level_caches() + _collect_instance_caches(roots)
    snapshots = [dict(d) for d in tracked_dicts]

    stance_ctx = (
        torch.compiler.set_stance("force_eager")
        if hasattr(torch, "compiler") and hasattr(torch.compiler, "set_stance")
        else contextlib.nullcontext()
    )

    try:
        with stance_ctx:
            yield
    finally:
        for d, snap in zip(tracked_dicts, snapshots):
            d.clear()
            d.update(snap)


def _dynamo_clean_get_coords(
    self: Any, Hp: int, Wp: int, device: torch.device
) -> torch.Tensor:
    """Graph-break-free replacement for `AllPairsAnchorCostVolumeV2._get_coords`."""
    ys = torch.linspace(-1.0, 1.0, Hp, device=device, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, Wp, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([yy, xx], dim=-1).reshape(1, 1, Hp * Wp, 2).contiguous()


def _patch_anchor_cv_coords_for_compile(root: nn.Module) -> int:
    """Ensure all `AllPairsAnchorCostVolumeV2` modules avoid `@torch._dynamo.disable`."""
    patched = 0
    seen: set[int] = set()
    for sub in root.modules():
        orig = getattr(sub, "_orig_mod", sub)
        if id(orig) in seen:
            continue
        seen.add(id(orig))
        if isinstance(orig, _vos_models.AllPairsAnchorCostVolumeV2):
            orig._get_coords = types.MethodType(_dynamo_clean_get_coords, orig)  # type: ignore[method-assign]
            patched += 1
    return patched


def _compute_joint_empty_from_top_z_tensor(
    top_z: torch.Tensor,
    occ_sub: torch.Tensor,
    margin_buf: torch.Tensor,
    emp_fw: torch.Tensor,
    fw_sum: torch.Tensor,
    any_emp: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact `256x` faster `joint_empty` reusing already-computed `top_z` (`(B, Ts, k_emp)`).

    Because `f(z) = logit(sigmoid(o) * sigmoid(z))` is strictly increasing in `z` for fixed `o`,
    `topk(z_joint, k) == f(topk(logits_prop, k))` bit-for-bit!
    """
    try:
        from second_opt.vos import loss_kernels as _lk  # type: ignore[import-not-found]

        fn = getattr(_lk, "compute_joint_empty_from_top_z", None)
        if callable(fn):
            return fn(top_z, occ_sub, margin_buf, emp_fw, fw_sum, any_emp)
    except Exception:
        pass
    log_p = (F.logsigmoid(occ_sub).unsqueeze(-1) + F.logsigmoid(top_z)).clamp(max=-1e-6)
    top_zj = log_p - torch.log((-torch.expm1(log_p)).clamp(min=1e-7))
    frame_jemp = F.softplus(top_zj + margin_buf).mean(dim=-1)
    return (frame_jemp * emp_fw).sum() / fw_sum * any_emp


class CompilableVOSLoss(nn.Module):
    """Zero-recompile, zero-graph-break `torch.compile`-ready drop-in wrapper for `VOSLoss`.

    Key engineering guarantees:
      1. Every annealed / mutable float scalar is stored in a 0-D FP32 GPU `register_buffer`
         updated in-place via `.fill_()` — both `set_*()` methods AND direct attribute assignment
         update the buffer in-place with ZERO Dynamo recompiles!
      2. Dynamic `ohem_top_frac` annealing (`0.35 -> 0.15`) uses a static `k_max` sorted top-k
         plus a 0-D GPU tensor mask `(arange(k_max) < k_t)` so tensor shapes NEVER change.
      3. Bit-exact `top_z` reuse for `joint_empty` skips the redundant `8.4M`-pixel `topk` +
         `logsigmoid` + `expm1` pass (`256x` less joint-empty work!).
      4. `_compiled_core` returns pure GPU tensors (`fullgraph=True`, 0 graph breaks!).
    """

    def __init__(
        self,
        base: VOSLoss,
        *,
        device: torch.device | str | None = None,
        ohem_max_frac: float | None = None,
        compile_core: bool = True,
        mode: str = "default",
        dynamic: bool = False,
        fullgraph: bool = True,
        enable_distractor_schedule: bool = False,
        enable_proto_schedule: bool = False,
        enable_flicker_schedule: bool = False,
        enable_occ_brier_schedule: bool = False,
        distractor_topk_pixels: int = 0,
        distractor_topk_blend: float = 0.5,
        distractor_min_pixels: float = 4.0,
        proto_loss_weight: float = 0.0,
        proto_margin_same: float = 0.25,
        proto_margin_anc: float = 0.20,
        flicker_loss_weight: float = 0.0,
        flicker_occ_weight: float = 0.0,
        occ_brier_weight: float | None = None,
    ) -> None:
        super().__init__()
        dev = torch.device(device) if device is not None else torch.device("cpu")

        object.__setattr__(self, "_py_scalars", {})
        object.__setattr__(self, "_buffers_ready", False)

        # Static structural config copied verbatim from base VOSLoss
        self.loss_version: str = str(base.loss_version)
        self.boundary_radius: int = int(base.boundary_radius)
        self.ohem_min_pixels: int = int(base.ohem_min_pixels)
        self.lovasz_num_points: int = int(base.lovasz_num_points)
        self.lovasz_error_ordered: bool = bool(base.lovasz_error_ordered)
        self.empty_topk_pixels: int = int(base.empty_topk_pixels)
        self.aux_native_res: bool = bool(base.aux_native_res)
        self.distractor_guard_radius: int = int(getattr(base, "distractor_guard_radius", 2))
        self.distractor_topk_pixels: int = max(0, int(distractor_topk_pixels))
        self.flicker_guard_radius: int = max(0, int(getattr(base, "flicker_guard_radius", _FLICKER_GUARD_RADIUS_COMP)))
        self.flicker_eps: float = float(_FLICKER_EPS_COMP)

        init_ohem = float(base.ohem_top_frac)
        if ohem_max_frac is None:
            self._ohem_max_frac: float = float(min(1.0, max(init_ohem, 0.35)))
        else:
            self._ohem_max_frac = float(min(1.0, max(init_ohem, float(ohem_max_frac))))

        for name in _VOS_LOSS_SCALAR_FIELDS:
            val = float(getattr(base, name))
            self._py_scalars[name] = val
            self.register_buffer(
                f"_buf_{name}",
                torch.tensor(val, dtype=torch.float32, device=dev),
                persistent=False,
            )

        eff_occ_brier_w = (
            max(0.0, float(occ_brier_weight))
            if occ_brier_weight is not None
            else max(0.0, float(getattr(base, "occ_brier_weight", 0.0)))
        )
        gen9_init: dict[str, float] = {
            "distractor_topk_blend": max(0.0, min(1.0, float(distractor_topk_blend))),
            "distractor_min_pixels": max(1.0, float(distractor_min_pixels)),
            "proto_loss_weight": max(0.0, float(proto_loss_weight)),
            "proto_margin_same": float(proto_margin_same),
            "proto_margin_anc": float(proto_margin_anc),
            "flicker_loss_weight": max(0.0, float(flicker_loss_weight)),
            "flicker_occ_weight": max(0.0, float(flicker_occ_weight)),
            "occ_brier_weight": eff_occ_brier_w,
        }
        for name, val in gen9_init.items():
            self._py_scalars[name] = val
            self.register_buffer(
                f"_buf_{name}",
                torch.tensor(val, dtype=torch.float32, device=dev),
                persistent=False,
            )

        self.register_buffer(
            "_buf_call_corr_aux_weight",
            torch.tensor(float(base.corr_aux_weight), dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_call_pointrend_weight",
            torch.tensor(float(base.pointrend_weight), dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_call_unc_weight",
            torch.tensor(float(getattr(base, "unc_weight", 0.0)), dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_call_pass1_aux_weight",
            torch.tensor(float(getattr(base, "pass1_aux_weight", 0.0)), dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_call_distractor_loss_weight",
            torch.tensor(float(getattr(base, "distractor_loss_weight", 0.0)), dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_call_proto_loss_weight",
            torch.tensor(gen9_init["proto_loss_weight"], dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_call_flicker_loss_weight",
            torch.tensor(gen9_init["flicker_loss_weight"], dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_call_flicker_occ_weight",
            torch.tensor(gen9_init["flicker_occ_weight"], dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_call_occ_brier_weight",
            torch.tensor(gen9_init["occ_brier_weight"], dtype=torch.float32, device=dev),
            persistent=False,
        )

        # Sticky static branch-enable flags (avoid Python-float guards on annealed values!)
        self._enable_focal: bool = float(base.focal_weight) > 0.0
        self._enable_boundary: bool = float(base.boundary_weight) > 0.0
        self._enable_ohem: bool = float(base.ohem_weight) > 0.0
        self._enable_ohem_ls: bool = float(base.ohem_label_smoothing) > 0.0
        self._enable_ohem_pw: bool = float(base.ohem_pos_weight) != 1.0
        self._enable_lovasz: bool = float(base.lovasz_weight) > 0.0
        self._enable_tversky: bool = float(base.tversky_weight) > 0.0
        self._enable_bd_tversky: bool = float(base.boundary_tversky_weight) > 0.0
        self._enable_empty: bool = float(base.empty_max_logit_weight) > 0.0
        self._enable_scale_area: bool = float(base.scale_area_beta) > 0.0
        self._enable_prompt_recon: bool = float(base.prompt_recon_weight) > 0.0
        self._enable_occ: bool = float(base.occ_weight) > 0.0
        self._enable_occ_pw: bool = float(base.occ_pos_weight) != 1.0
        self._enable_occ_focal: bool = float(base.occ_focal_gamma) > 0.0
        self._enable_joint_empty: bool = float(base.joint_empty_weight) > 0.0
        self._enable_aux: bool = float(base.aux_weight) > 0.0
        self._enable_corr_aux: bool = float(base.corr_aux_weight) > 0.0
        self._enable_pointrend: bool = float(base.pointrend_weight) > 0.0
        self._enable_unc: bool = float(getattr(base, "unc_weight", 0.0)) > 0.0
        self._enable_pass1_aux: bool = float(getattr(base, "pass1_aux_weight", 0.0)) > 0.0
        self._enable_distractor: bool = bool(enable_distractor_schedule) or (
            float(getattr(base, "distractor_loss_weight", 0.0)) > 0.0
        )
        self._enable_proto: bool = bool(enable_proto_schedule) or (gen9_init["proto_loss_weight"] > 0.0)
        self._enable_flicker: bool = bool(enable_flicker_schedule) or (gen9_init["flicker_loss_weight"] > 0.0)
        self._enable_flicker_occ: bool = bool(enable_flicker_schedule) or (gen9_init["flicker_occ_weight"] > 0.0)
        self._enable_occ_brier: bool = bool(enable_occ_brier_schedule) or (gen9_init["occ_brier_weight"] > 0.0)
        # F2 (`#670`) + Gen 8 (`#724`): Cached all-False bool masks per `(B, T, H, W, device)` -> 0 Dynamo recompiles!
        self._zero_ignore_cache: dict[tuple[int, int, int, int, str, int | None], torch.Tensor] = {}
        self._zero_distractor_cache: dict[tuple[int, int, int, int, str, int | None], torch.Tensor] = {}

        object.__setattr__(self, "_buffers_ready", True)

        self._compile_mode = mode
        self._compile_dynamic = bool(dynamic)
        self._compile_fullgraph = bool(fullgraph)
        if compile_core:
            self._compiled_core = torch.compile(
                self._core_forward,
                mode=mode,
                dynamic=bool(dynamic),
                fullgraph=bool(fullgraph),
            )
        else:
            self._compiled_core = self._core_forward

    def __getattr__(self, name: str) -> Any:
        py_scalars = self.__dict__.get("_py_scalars")
        if py_scalars is not None and name in py_scalars:
            return py_scalars[name]
        return super().__getattr__(name)

    def _update_scalar(self, name: str, value: float) -> None:
        v = float(value)
        self._py_scalars[name] = v
        buf: torch.Tensor = getattr(self, f"_buf_{name}")
        buf.fill_(v)
        if v > 0.0:
            if name == "focal_weight":
                self._enable_focal = True
            elif name == "boundary_weight":
                self._enable_boundary = True
            elif name == "ohem_weight":
                self._enable_ohem = True
            elif name == "ohem_label_smoothing":
                self._enable_ohem_ls = True
            elif name == "lovasz_weight":
                self._enable_lovasz = True
            elif name == "tversky_weight":
                self._enable_tversky = True
            elif name == "boundary_tversky_weight":
                self._enable_bd_tversky = True
            elif name == "empty_max_logit_weight":
                self._enable_empty = True
            elif name == "scale_area_beta":
                self._enable_scale_area = True
            elif name == "prompt_recon_weight":
                self._enable_prompt_recon = True
            elif name == "occ_weight":
                self._enable_occ = True
            elif name == "occ_focal_gamma":
                self._enable_occ_focal = True
            elif name == "joint_empty_weight":
                self._enable_joint_empty = True
            elif name == "aux_weight":
                self._enable_aux = True
            elif name == "corr_aux_weight":
                self._enable_corr_aux = True
            elif name == "pointrend_weight":
                self._enable_pointrend = True
            elif name == "unc_weight":
                self._enable_unc = True
            elif name == "pass1_aux_weight":
                self._enable_pass1_aux = True
            elif name == "distractor_loss_weight":
                self._enable_distractor = True
            elif name == "proto_loss_weight":
                self._enable_proto = True
            elif name == "flicker_loss_weight":
                self._enable_flicker = True
            elif name == "flicker_occ_weight":
                self._enable_flicker_occ = True
            elif name == "occ_brier_weight":
                self._enable_occ_brier = True
        if name == "ohem_pos_weight" and v != 1.0:
            self._enable_ohem_pw = True
        elif name == "occ_pos_weight" and v != 1.0:
            self._enable_occ_pw = True
        elif name == "ohem_top_frac" and v > self._ohem_max_frac:
            self._ohem_max_frac = float(min(1.0, v))

    def __setattr__(self, name: str, value: Any) -> None:
        if self.__dict__.get("_buffers_ready", False) and name in _ALL_LOSS_SCALAR_FIELDS:
            self._update_scalar(name, float(value))
            return
        super().__setattr__(name, value)

    # Exact `VOSLoss` / `VOSLossQ4` dynamic setter parity (zero recompiles!)
    def set_ohem_top_frac(self, frac: float) -> None:
        self._update_scalar("ohem_top_frac", max(1e-4, min(1.0, float(frac))))

    def set_empty_max_logit_weight(self, weight: float) -> None:
        self._update_scalar("empty_max_logit_weight", max(0.0, float(weight)))

    def set_occ_pos_weight(self, weight: float) -> None:
        self._update_scalar("occ_pos_weight", max(1e-4, float(weight)))

    def set_occ_focal_gamma(self, gamma: float) -> None:
        self._update_scalar("occ_focal_gamma", max(0.0, float(gamma)))

    def set_joint_empty_weight(self, weight: float) -> None:
        self._update_scalar("joint_empty_weight", max(0.0, float(weight)))

    def set_pointrend_weight(self, weight: float) -> None:
        self._update_scalar("pointrend_weight", max(0.0, float(weight)))

    def set_lovasz_weight(self, weight: float) -> None:
        self._update_scalar("lovasz_weight", max(0.0, float(weight)))

    def set_aux_weight(self, weight: float) -> None:
        self._update_scalar("aux_weight", max(0.0, float(weight)))

    def set_boundary_tversky_weight(self, weight: float) -> None:
        self._update_scalar("boundary_tversky_weight", max(0.0, float(weight)))

    def set_corr_aux_weight(self, weight: float) -> None:
        self._update_scalar("corr_aux_weight", max(0.0, float(weight)))

    def set_unc_weight(self, weight: float) -> None:
        self._update_scalar("unc_weight", max(0.0, float(weight)))

    def set_pass1_aux_weight(self, weight: float) -> None:
        self._update_scalar("pass1_aux_weight", max(0.0, float(weight)))

    def set_distractor_loss_weight(self, weight: float) -> None:
        self._update_scalar("distractor_loss_weight", max(0.0, float(weight)))

    def set_distractor_topk_pixels(self, k: int) -> None:
        self.distractor_topk_pixels = max(0, int(k))

    def set_distractor_topk_blend(self, blend: float) -> None:
        self._update_scalar("distractor_topk_blend", max(0.0, min(1.0, float(blend))))

    def set_distractor_min_pixels(self, min_pixels: float) -> None:
        self._update_scalar("distractor_min_pixels", max(1.0, float(min_pixels)))

    def set_proto_loss_weight(self, weight: float) -> None:
        self._update_scalar("proto_loss_weight", max(0.0, float(weight)))

    def set_proto_margin_same(self, margin: float) -> None:
        self._update_scalar("proto_margin_same", float(margin))

    def set_proto_margin_anc(self, margin: float) -> None:
        self._update_scalar("proto_margin_anc", float(margin))

    def set_flicker_loss_weight(self, weight: float) -> None:
        self._update_scalar("flicker_loss_weight", max(0.0, float(weight)))

    def set_flicker_occ_weight(self, weight: float) -> None:
        self._update_scalar("flicker_occ_weight", max(0.0, float(weight)))

    def set_occ_brier_weight(self, weight: float) -> None:
        self._update_scalar("occ_brier_weight", max(0.0, float(weight)))

    def _get_zero_ignore_mask(
        self, bsz: int, t_len: int, h: int, w: int, device: torch.device
    ) -> torch.Tensor:
        key = (bsz, t_len, h, w, device.type, device.index)
        buf = self._zero_ignore_cache.get(key)
        if buf is None:
            with torch.inference_mode(False):  # G18-C: never cache an inference tensor
                buf = torch.zeros((bsz, t_len, 1, h, w), dtype=torch.bool, device=device)
            if not torch.compiler.is_compiling():  # G18-C: never cache an inference tensor
                self._zero_ignore_cache[key] = buf
        return buf

    def _get_zero_distractor_mask(
        self, bsz: int, t_len: int, h: int, w: int, device: torch.device
    ) -> torch.Tensor:
        key = (bsz, t_len, h, w, device.type, device.index)
        buf = self._zero_distractor_cache.get(key)
        if buf is None:
            with torch.inference_mode(False):  # G18-C: never cache an inference tensor
                buf = torch.zeros((bsz, t_len, 1, h, w), dtype=torch.bool, device=device)
            if not torch.compiler.is_compiling():  # G18-C: never cache an inference tensor
                self._zero_distractor_cache[key] = buf
        return buf

    def _mask_loss_v1_core(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        pixel_valid: torch.Tensor | None,
        frame_valid: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, t_sub, _, h, w = logits.shape
        if t_sub == 0:
            zero = logits.sum() * 0.0
            return zero, zero, zero

        bce_raw = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)

        if self._enable_focal:
            p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
            alpha_t = self._buf_focal_alpha * targets + (1.0 - self._buf_focal_alpha) * (1.0 - targets)
            focal_raw = alpha_t * ((1.0 - p_t).clamp(min=0.0).pow(self._buf_focal_gamma)) * bce_raw
            pix_loss = self._buf_bce_weight * bce_raw + self._buf_focal_weight * focal_raw
        else:
            pix_loss = self._buf_bce_weight * bce_raw

        if self._enable_boundary:
            with torch.no_grad():
                band = _morphological_boundary_band(
                    targets.reshape(bsz * t_sub, 1, h, w), radius=self.boundary_radius
                ).reshape(bsz, t_sub, 1, h, w)
                b_mult = 1.0 + self._buf_boundary_weight * band
                pix_w: torch.Tensor | None = b_mult if pixel_valid is None else (pixel_valid * b_mult)
        else:
            pix_w = pixel_valid

        if pix_w is None:
            has_valid_pix = frame_valid
            frame_bce_focal = pix_loss.mean(dim=(2, 3, 4))
        else:
            frame_pix_denom = pix_w.sum(dim=(2, 3, 4))
            has_valid_pix = (frame_pix_denom > 0.0).float() * frame_valid
            frame_bce_focal = (pix_loss * pix_w).sum(dim=(2, 3, 4)) / frame_pix_denom.clamp(min=1.0)

        if pixel_valid is None:
            inter = (probs * targets).sum(dim=(2, 3, 4))
            denom = probs.sum(dim=(2, 3, 4)) + targets.sum(dim=(2, 3, 4))
        else:
            p_masked = probs * pixel_valid
            t_masked = targets * pixel_valid
            inter = (p_masked * t_masked).sum(dim=(2, 3, 4))
            denom = p_masked.sum(dim=(2, 3, 4)) + t_masked.sum(dim=(2, 3, 4))
        frame_dice = 1.0 - (2.0 * inter + self._buf_dice_eps) / (denom + self._buf_dice_eps)

        fw = has_valid_pix * sample_weights.view(bsz, 1)
        fw_sum = fw.sum().clamp(min=1.0)
        any_valid = (fw.sum() > 0.0).float()

        loss_bf = (frame_bce_focal * fw).sum() / fw_sum * any_valid
        loss_dice = (frame_dice * fw).sum() / fw_sum * any_valid
        total = loss_bf + self._buf_dice_weight * loss_dice
        return loss_bf, loss_dice, total

    def _mask_loss_v2_core(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        pixel_valid: torch.Tensor | None,
        frame_valid: torch.Tensor,
        sample_weights: torch.Tensor,
        *,
        gt_vis_override: torch.Tensor | None = None,
        scale_w_override: torch.Tensor | None = None,
        is_soft_targets: bool = False,
        lightweight: bool = False,
        return_bd_tversky: bool = False,
        return_top_z: bool = False,
    ) -> tuple[Any, ...]:
        bsz, t_sub, _, h, w = logits.shape
        zero = logits.sum() * 0.0
        if t_sub == 0:
            if return_bd_tversky and return_top_z:
                return zero, zero, zero, zero, zero, zero, None
            if return_bd_tversky:
                return zero, zero, zero, zero, zero, zero
            return zero, zero, zero, zero, zero

        n_frames = bsz * t_sub
        hw = h * w
        device = logits.device

        with torch.no_grad():
            if pixel_valid is None:
                valid_count = torch.full((bsz, t_sub), float(hw), dtype=torch.float32, device=device)
                has_valid_pix = frame_valid
                fg_area = (
                    targets.sum(dim=(2, 3, 4))
                    if (gt_vis_override is None or scale_w_override is None)
                    else None
                )
            else:
                valid_count = pixel_valid.sum(dim=(2, 3, 4))
                has_valid_pix = (valid_count > 0.0).float() * frame_valid
                fg_area = (
                    (targets * pixel_valid).sum(dim=(2, 3, 4))
                    if (gt_vis_override is None or scale_w_override is None)
                    else None
                )

            if gt_vis_override is not None:
                gt_vis = gt_vis_override
            else:
                assert fg_area is not None
                gt_vis = (fg_area > 0.5).float()

            if scale_w_override is not None:
                scale_w = scale_w_override
            elif self._enable_scale_area:
                assert fg_area is not None
                area_frac = torch.maximum(fg_area / valid_count.clamp(min=1.0), self._buf_scale_area_min)
                scale_w = torch.clamp(
                    (self._buf_scale_area_ref / area_frac).pow(self._buf_scale_area_beta),
                    min=1.0,
                )
                scale_w = torch.minimum(scale_w, self._buf_scale_area_max)
            else:
                scale_w = torch.ones((bsz, t_sub), dtype=torch.float32, device=device)

        fw = has_valid_pix * sample_weights.view(bsz, 1)
        fw_sum = fw.sum().clamp(min=1.0)
        any_valid = (fw.sum() > 0.0).float()

        vis_fw = fw * gt_vis * scale_w
        vis_fw_sum = vis_fw.sum().clamp(min=1.0)
        any_vis = (vis_fw.sum() > 0.0).float()

        emp_fw = fw * (1.0 - gt_vis)
        any_emp = (emp_fw.sum() > 0.0).float()

        need_ohem_band = (
            (not lightweight)
            and self._enable_ohem
            and self._enable_boundary
            and min(h, w) >= max(32, 2 * self.boundary_radius + 1)
        )
        need_bd_tversky = (
            (not lightweight)
            and self._enable_bd_tversky
            and min(h, w) >= (2 * self.boundary_radius + 1)
        )
        band: torch.Tensor | None = None
        if need_ohem_band or need_bd_tversky:
            with torch.no_grad():
                t_bin_bd = (targets > 0.0).float() if is_soft_targets else targets
                band = _morphological_boundary_band(
                    t_bin_bd.reshape(n_frames, 1, h, w), radius=self.boundary_radius
                ).reshape(bsz, t_sub, 1, h, w)

        # 1. Cutie OHEM BCE with static `k_max` + 0-D buffer mask
        if self._enable_ohem:
            if self._enable_ohem_ls and not is_soft_targets:
                eps_ls = self._buf_ohem_label_smoothing
                t_smooth = targets * (1.0 - eps_ls) + 0.5 * eps_ls
                t_bce = torch.where(gt_vis.view(bsz, t_sub, 1, 1, 1) > 0.5, t_smooth, targets)
            else:
                t_bce = targets

            if self._enable_ohem_pw:
                bce_raw = F.binary_cross_entropy_with_logits(
                    logits, t_bce, reduction="none", pos_weight=self._buf_ohem_pos_weight
                )
            else:
                bce_raw = F.binary_cross_entropy_with_logits(logits, t_bce, reduction="none")

            if need_ohem_band and band is not None:
                with torch.no_grad():
                    b_mult = 1.0 + self._buf_boundary_weight * band
                    pix_w: torch.Tensor | None = b_mult if pixel_valid is None else (pixel_valid * b_mult)
            else:
                pix_w = pixel_valid

            k_max = min(hw, max(self.ohem_min_pixels, int(round(hw * self._ohem_max_frac))))
            if lightweight or k_max >= hw:
                if pix_w is None:
                    frame_ohem = bce_raw.mean(dim=(2, 3, 4))
                else:
                    frame_ohem = (bce_raw * pix_w).sum(dim=(2, 3, 4)) / pix_w.sum(dim=(2, 3, 4)).clamp(min=1.0)
            else:
                bce_flat = bce_raw.reshape(n_frames, hw)
                k_t = torch.round(self._buf_ohem_top_frac * float(hw)).clamp(
                    min=float(self.ohem_min_pixels), max=float(k_max)
                )
                pos_idx = torch.arange(k_max, device=device, dtype=torch.float32).unsqueeze(0)
                ohem_mask = (pos_idx < k_t).to(dtype=torch.float32)

                if pix_w is None:
                    with torch.no_grad():
                        idx_ohem = torch.topk(
                            bce_flat, k=k_max, dim=-1, largest=True, sorted=True
                        ).indices
                    sel_bce = bce_flat.gather(1, idx_ohem)
                    frame_ohem = ((sel_bce * ohem_mask).sum(dim=1) / k_t.clamp(min=1.0)).reshape(bsz, t_sub)
                else:
                    pw_flat = pix_w.reshape(n_frames, hw)
                    with torch.no_grad():
                        score_ohem = bce_flat * pw_flat
                        if pixel_valid is not None:
                            score_ohem = score_ohem.masked_fill(
                                pixel_valid.reshape(n_frames, hw) <= 0.5, -1.0
                            )
                        idx_ohem = torch.topk(
                            score_ohem, k=k_max, dim=-1, largest=True, sorted=True
                        ).indices
                    sel_bce = bce_flat.gather(1, idx_ohem)
                    sel_w = pw_flat.gather(1, idx_ohem) * ohem_mask
                    frame_ohem = (
                        (sel_bce * sel_w).sum(dim=1) / sel_w.sum(dim=1).clamp(min=1.0)
                    ).reshape(bsz, t_sub)
            loss_ohem = (frame_ohem * fw).sum() / fw_sum * any_valid
        else:
            loss_ohem = zero

        # 2. Sampled Symmetric Lovasz-Hinge (strictly on gt_vis == 1)
        if (not lightweight) and self._enable_lovasz:
            t_lov = (targets > 0.0).float() if is_soft_targets else targets
            pv_flat_lov = None if pixel_valid is None else pixel_valid.reshape(n_frames, hw)
            frame_lovasz = _sampled_lovasz_hinge_visible(
                logits.reshape(n_frames, hw),
                t_lov.reshape(n_frames, hw),
                pv_flat_lov,
                n_pts=self.lovasz_num_points,
                error_ordered=self.lovasz_error_ordered,
            ).reshape(bsz, t_sub)
            loss_lovasz = (frame_lovasz * vis_fw).sum() / vis_fw_sum * any_vis
        else:
            loss_lovasz = zero

        # 3. Empty-Safe Tversky + Boundary-Band Tversky
        probs: torch.Tensor | None = None
        if self._enable_tversky or need_bd_tversky:
            probs = torch.sigmoid(logits)

        if self._enable_tversky:
            assert probs is not None
            if pixel_valid is None:
                tp = (probs * targets).sum(dim=(2, 3, 4))
                fp = (probs * (1.0 - targets)).sum(dim=(2, 3, 4))
                fn = ((1.0 - probs) * targets).sum(dim=(2, 3, 4))
            else:
                p_m = probs * pixel_valid
                t_m = targets * pixel_valid
                tp = (p_m * t_m).sum(dim=(2, 3, 4))
                fp = (p_m * (1.0 - targets)).sum(dim=(2, 3, 4))
                fn = ((1.0 - probs) * t_m).sum(dim=(2, 3, 4))
            frame_tversky = 1.0 - (tp + self._buf_dice_eps) / (
                tp + self._buf_tversky_alpha * fp + self._buf_tversky_beta * fn + self._buf_dice_eps
            )
            loss_tversky = (frame_tversky * vis_fw).sum() / vis_fw_sum * any_vis
        else:
            loss_tversky = zero

        if need_bd_tversky and band is not None:
            assert probs is not None
            bw = band if pixel_valid is None else (band * pixel_valid)
            p_b = probs * bw
            t_b = targets * bw
            tp_b = (p_b * targets).sum(dim=(2, 3, 4))
            fp_b = (p_b * (1.0 - targets)).sum(dim=(2, 3, 4))
            fn_b = ((1.0 - probs) * t_b).sum(dim=(2, 3, 4))
            frame_bd_tv = 1.0 - (tp_b + self._buf_dice_eps) / (
                tp_b + self._buf_tversky_alpha * fp_b + self._buf_tversky_beta * fn_b + self._buf_dice_eps
            )
            loss_bd_tversky = (frame_bd_tv * vis_fw).sum() / vis_fw_sum * any_vis
        else:
            loss_bd_tversky = zero

        # 4. Empty-Frame Suppression (also caches `top_z_out` for bit-exact 256x joint_empty reuse!)
        top_z_out: torch.Tensor | None = None
        if self._enable_empty or return_top_z:
            k_emp = min(max(1, self.empty_topk_pixels), hw)
            if pixel_valid is None:
                if k_emp >= hw:
                    top_z_raw = logits.reshape(bsz, t_sub, hw)
                else:
                    top_z_raw = torch.topk(
                        logits.reshape(n_frames, hw), k=k_emp, dim=-1, largest=True, sorted=False
                    ).values.reshape(bsz, t_sub, k_emp)
            else:
                masked_logits = logits.masked_fill(pixel_valid <= 0.5, -1e4)
                if k_emp >= hw:
                    top_z_raw = masked_logits.reshape(bsz, t_sub, hw)
                else:
                    top_z_raw = torch.topk(
                        masked_logits.reshape(n_frames, hw), k=k_emp, dim=-1, largest=True, sorted=False
                    ).values.reshape(bsz, t_sub, k_emp)
            if return_top_z:
                top_z_out = top_z_raw
            if self._enable_empty:
                frame_empty = F.softplus(top_z_raw + self._buf_empty_max_logit_margin).mean(dim=-1)
                loss_empty = (frame_empty * emp_fw).sum() / fw_sum * any_emp
            else:
                loss_empty = zero
        else:
            loss_empty = zero

        total = (
            self._buf_ohem_weight * loss_ohem
            + self._buf_lovasz_weight * loss_lovasz
            + self._buf_tversky_weight * loss_tversky
            + self._buf_boundary_tversky_weight * loss_bd_tversky
            + self._buf_empty_max_logit_weight * loss_empty
        )
        if return_bd_tversky and return_top_z:
            return loss_ohem, loss_lovasz, loss_tversky, loss_empty, total, loss_bd_tversky, top_z_out
        if return_bd_tversky:
            return loss_ohem, loss_lovasz, loss_tversky, loss_empty, total, loss_bd_tversky
        return loss_ohem, loss_lovasz, loss_tversky, loss_empty, total

    def _distractor_v2_core(
        self,
        logits_prop: torch.Tensor,
        targets_prop: torch.Tensor,
        distractor_mask: torch.Tensor,
        vf_prop: torch.Tensor,
        ign_prop: torch.Tensor | None,
        sw: torch.Tensor,
    ) -> torch.Tensor:
        """Pure-tensor FP32 `L_dist` v2 (`(1-blend)*mean_all + blend*mean_topK`, 0 `.item()`)."""
        bsz, t_sub, _, h, w = logits_prop.shape
        d_in = distractor_mask.to(device=logits_prop.device, dtype=torch.float32)
        if d_in.ndim == 4:
            d_in = d_in.unsqueeze(2)
        d_prop = d_in[:, 1:] if int(d_in.shape[1]) > t_sub else d_in[:, :t_sub]
        if d_prop.shape[-2:] != (h, w):
            d_prop = F.interpolate(
                d_prop.reshape(bsz * t_sub, 1, int(d_prop.shape[-2]), int(d_prop.shape[-1])),
                size=(h, w),
                mode="nearest",
            ).reshape(bsz, t_sub, 1, h, w)

        with torch.no_grad():
            r = max(0, int(self.distractor_guard_radius))
            if r > 0:
                y_guard = F.max_pool2d(
                    (targets_prop > 0.5).float().reshape(bsz * t_sub, 1, h, w),
                    kernel_size=2 * r + 1,
                    stride=1,
                    padding=r,
                ).reshape(bsz, t_sub, 1, h, w)
            else:
                y_guard = (targets_prop > 0.5).float()

            d_clean = (d_prop > 0.5).float() * (1.0 - y_guard)
            if ign_prop is not None:
                v_pix = 1.0 - ign_prop
                d_clean = d_clean * v_pix
                has_vp = (v_pix.sum(dim=(2, 3, 4)) > 0.0).float() * vf_prop
            else:
                has_vp = vf_prop

            d_area = d_clean.sum(dim=(2, 3, 4))
            min_px_buf = self._buf_distractor_min_pixels.clamp(min=1.0)
            has_d = (d_area >= min_px_buf).float()

        p_g = torch.exp(-self._buf_distractor_gamma * F.softplus(-logits_prop))
        ell_pix = p_g * F.softplus(logits_prop + self._buf_distractor_margin)
        frame_all = (d_clean * ell_pix).sum(dim=(2, 3, 4)) / torch.maximum(d_area, min_px_buf)

        if self.distractor_topk_pixels > 0:
            n_fr = bsz * t_sub
            hw = h * w
            k_eff = min(int(self.distractor_topk_pixels), hw)
            d_ok = d_clean.reshape(n_fr, hw) > 0.5
            n_d = d_ok.sum(dim=-1)
            masked_ell = ell_pix.reshape(n_fr, hw).masked_fill(~d_ok, -1.0)
            top_vals = torch.topk(masked_ell, k=k_eff, dim=-1, largest=True, sorted=False).values
            top_sum = top_vals.clamp(min=0.0).sum(dim=-1)
            frame_tk = torch.where(
                n_d > k_eff,
                top_sum / float(max(1, k_eff)),
                frame_all.reshape(n_fr),
            ).reshape(bsz, t_sub)
            blend_buf = self._buf_distractor_topk_blend.clamp(0.0, 1.0)
            frame_dist = (1.0 - blend_buf) * frame_all + blend_buf * frame_tk
        else:
            frame_dist = frame_all

        fw = has_vp * sw.view(bsz, 1)
        fw_raw = fw.sum()
        return ((frame_dist * has_d * fw).sum() / fw_raw.clamp(min=1.0)) * (fw_raw > 0.0).float()

    def _proto_margin_core(
        self,
        corr_aux_dict: dict[str, Any] | Sequence[Any] | None,
        aux_f16: torch.Tensor | None,
        targets: torch.Tensor,
        distractor_mask: torch.Tensor | None,
        vf_prop: torch.Tensor,
        ign_full: torch.Tensor | None,
        sw: torch.Tensor,
        zero: torch.Tensor,
    ) -> torch.Tensor:
        """Pure-tensor FP32 `L_proto` (`s=16` target-vs-BG/hard-sibling prototype margin, 0 `.item()`)."""
        bsz, t_len, _, h, w = targets.shape
        t_prop = t_len - 1
        stages: list[dict[str, Any]] = []
        if isinstance(corr_aux_dict, dict):
            if (corr_aux_dict.get("q") is not None) and (corr_aux_dict.get("k") is not None):
                stages.append(corr_aux_dict)
            else:
                for val in corr_aux_dict.values():
                    if isinstance(val, dict) and (val.get("q") is not None) and (val.get("k") is not None):
                        stages.append(val)
        elif isinstance(corr_aux_dict, (list, tuple)):
            for val in corr_aux_dict:
                if isinstance(val, dict) and (val.get("q") is not None) and (val.get("k") is not None):
                    stages.append(val)

        if (not stages) and (aux_f16 is not None) and (aux_f16.ndim == 5):
            if (
                int(aux_f16.shape[2]) > 0
                and int(aux_f16.shape[3]) > 0
                and (h % int(aux_f16.shape[2]) == 0)
                and (w % int(aux_f16.shape[3]) == 0)
                and not (
                    (h % int(aux_f16.shape[3]) == 0)
                    and (w % int(aux_f16.shape[4]) == 0)
                    and int(aux_f16.shape[2]) > int(aux_f16.shape[4])
                )
            ):
                f16_hwc = aux_f16
            else:
                f16_hwc = aux_f16.permute(0, 1, 3, 4, 2)
            stages.append(
                {
                    "q": f16_hwc,
                    "k": f16_hwc[:, 0],
                    "hw": (int(f16_hwc.shape[2]), int(f16_hwc.shape[3])),
                }
            )

        if not stages:
            return zero

        fw = vf_prop * sw.view(bsz, 1)
        fw_raw = fw.sum()
        fw_sum = fw_raw.clamp(min=1.0)
        any_v = (fw_raw > 0.0).float()

        dist_5d: torch.Tensor | None = None
        if distractor_mask is not None:
            dist_5d = distractor_mask.to(device=targets.device, dtype=torch.float32)
            if dist_5d.ndim == 4:
                dist_5d = dist_5d.unsqueeze(2)
            if dist_5d.shape[-2:] != (h, w):
                dist_5d = F.interpolate(
                    dist_5d.reshape(bsz * t_len, 1, int(dist_5d.shape[-2]), int(dist_5d.shape[-1])),
                    size=(h, w),
                    mode="nearest",
                ).reshape(bsz, t_len, 1, h, w)

        mask_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        def _get_masks_s16(hp: int, wp: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            key = (hp, wp)
            cached = mask_cache.get(key)
            if cached is not None:
                return cached
            with torch.no_grad():
                n_tok = hp * wp
                cell_area = float(max(1, h * w)) / float(max(1, n_tok))
                y_area = F.interpolate(targets.reshape(bsz * t_len, 1, h, w), size=(hp, wp), mode="area")
                if ign_full is not None:
                    i_2d = ign_full.reshape(bsz * t_len, 1, h, w)
                    if h >= hp and w >= wp and h % hp == 0 and w % wp == 0:
                        i_low = F.max_pool2d(i_2d, kernel_size=(h // hp, w // wp), stride=(h // hp, w // wp))
                    else:
                        i_low = F.adaptive_max_pool2d(i_2d, output_size=(hp, wp))
                    v_s16: torch.Tensor | None = 1.0 - i_low.clamp(0.0, 1.0)
                else:
                    v_s16 = None

                y_full_sum = y_area.sum(dim=(-2, -1), keepdim=True) * cell_area
                y_any_cell = (y_area > (0.5 / max(1.0, cell_area))).float()
                y_s16_4d = torch.where(
                    y_area.sum(dim=(-2, -1), keepdim=True) >= 0.25,
                    y_area,
                    torch.where(y_full_sum >= 4.0, torch.maximum(y_area, y_any_cell), y_area),
                )
                if v_s16 is not None:
                    y_s16_4d = y_s16_4d * v_s16

                y_dil1 = F.max_pool2d((y_s16_4d > 0.05).float(), kernel_size=3, stride=1, padding=1)
                bg_guard = 1.0 - y_dil1
                bg_strict = (y_s16_4d <= 0.05).float()
                if v_s16 is not None:
                    bg_guard = bg_guard * v_s16
                    bg_strict = bg_strict * v_s16
                bg_4d = torch.where(bg_guard.sum(dim=(-2, -1), keepdim=True) > 0.5, bg_guard, bg_strict)

                y_s16 = y_s16_4d.reshape(bsz, t_len, n_tok)
                y_t0 = y_s16[:, 0]
                y_prop = y_s16[:, 1:]
                bg_prop = bg_4d.reshape(bsz, t_len, n_tok)[:, 1:]

                if dist_5d is not None:
                    d_area = F.interpolate(dist_5d.reshape(bsz * t_len, 1, h, w), size=(hp, wp), mode="area")
                    d_full_sum = d_area.sum(dim=(-2, -1), keepdim=True) * cell_area
                    d_any_cell = (d_area > (0.5 / max(1.0, cell_area))).float()
                    d_s16_4d = torch.where(
                        d_area.sum(dim=(-2, -1), keepdim=True) >= 0.25,
                        d_area,
                        torch.where(d_full_sum >= 4.0, torch.maximum(d_area, d_any_cell), d_area),
                    )
                    d_s16_4d = d_s16_4d * (y_s16_4d < 0.25).float()
                    if v_s16 is not None:
                        d_s16_4d = d_s16_4d * v_s16
                    d_prop = d_s16_4d.reshape(bsz, t_len, n_tok)[:, 1:]
                    has_sib = d_prop.sum(dim=-1, keepdim=True) > 0.05
                    neg_prop = torch.where(has_sib, d_prop, bg_prop)
                else:
                    neg_prop = bg_prop

                res = (y_t0, y_prop, neg_prop)
                mask_cache[key] = res
                return res

        stage_losses: list[torch.Tensor] = []
        for st in stages:
            q_f = st["q"].float()
            k_f = st["k"].float()
            hw_hint = st.get("hw")
            hp = int(hw_hint[0]) if hw_hint is not None else 0
            wp = int(hw_hint[1]) if hw_hint is not None else 0

            if q_f.ndim == 5:
                if hp == 0:
                    hp, wp = int(q_f.shape[2]), int(q_f.shape[3])
                q_f = q_f.reshape(
                    q_f.shape[0], q_f.shape[1], int(q_f.shape[2]) * int(q_f.shape[3]), int(q_f.shape[4])
                )
            elif q_f.ndim != 4:
                continue

            if int(q_f.shape[1]) == t_len:
                q_prop = q_f[:, 1:]
            elif int(q_f.shape[1]) == t_prop:
                q_prop = q_f
            else:
                continue

            n_tok = int(q_prop.shape[2])
            if hp == 0:
                side = int(round(math.sqrt(n_tok)))
                if side * side != n_tok:
                    continue
                hp, wp = side, side

            if k_f.ndim == 5:
                k_t0 = k_f[:, 0].reshape(bsz, int(k_f.shape[2]) * int(k_f.shape[3]), int(k_f.shape[4]))
            elif k_f.ndim == 4:
                if int(k_f.shape[1]) in (1, t_len) and int(k_f.shape[2]) == n_tok:
                    k_t0 = k_f[:, 0]
                elif int(k_f.shape[1]) * int(k_f.shape[2]) == n_tok:
                    k_t0 = k_f.reshape(bsz, n_tok, int(k_f.shape[3]))
                else:
                    continue
            elif k_f.ndim == 3:
                k_t0 = k_f
            else:
                continue

            q_u = _safe_l2_normalize_loss(q_prop, dim=-1)
            k_u = _safe_l2_normalize_loss(k_t0, dim=-1)
            y_t0, y_prop, neg_prop = _get_masks_s16(hp, wp)

            has_anc_b = y_t0.sum(dim=-1, keepdim=True) > 0.05       # (B, 1)
            has_fg_b = y_prop.sum(dim=-1, keepdim=True) > 0.05      # (B, T-1, 1)
            has_neg_b = neg_prop.sum(dim=-1, keepdim=True) > 0.05   # (B, T-1, 1)

            k_tgt_sum = torch.where(has_anc_b, torch.einsum("bn,bnc->bc", y_t0, k_u), 0.0)
            q_tgt_sum = torch.where(has_fg_b, torch.einsum("btn,btnc->btc", y_prop, q_u), 0.0)
            q_neg_sum = torch.where(has_neg_b, torch.einsum("btn,btnc->btc", neg_prop, q_u), 0.0)

            k_tgt = _safe_l2_normalize_loss(k_tgt_sum, dim=-1)
            q_tgt = _safe_l2_normalize_loss(q_tgt_sum, dim=-1)
            q_neg = _safe_l2_normalize_loss(q_neg_sum, dim=-1)

            has_anc = has_anc_b.float()              # (B, 1)
            has_fg = has_fg_b.squeeze(-1).float()    # (B, T-1)
            has_neg = has_neg_b.squeeze(-1).float()  # (B, T-1)

            cos_same = (q_tgt * q_neg).sum(dim=-1)
            cos_anc = (k_tgt.unsqueeze(1) * q_neg).sum(dim=-1)

            l_same = F.relu(cos_same - self._buf_proto_margin_same).square()
            l_anc = F.relu(cos_anc - self._buf_proto_margin_anc).square()

            frame_proto = 0.5 * (has_fg * has_neg) * l_same + 0.5 * (has_anc * has_neg) * l_anc
            stage_losses.append((frame_proto * fw).sum() / fw_sum * any_v)

        if not stage_losses:
            return zero
        return sum(stage_losses) / float(len(stage_losses))

    def _flicker_mask_core(
        self,
        logits_prop: torch.Tensor,
        targets_prop: torch.Tensor,
        vf_prop: torch.Tensor,
        ign_prop: torch.Tensor | None,
        sw: torch.Tensor,
    ) -> torch.Tensor:
        """Pure-tensor FP32 GT-gated static-support Charbonnier mask flicker (`eps=1e-3`, `2 px` guard)."""
        bsz, t_prop, _, h, w = logits_prop.shape
        p_sub = t_prop - 1
        with torch.no_grad():
            diff_gt = (torch.abs(targets_prop[:, 1:] - targets_prop[:, :-1]) > 0.5).float()
            r = max(0, int(self.flicker_guard_radius))
            if r > 0:
                b_move = F.max_pool2d(
                    diff_gt.reshape(bsz * p_sub, 1, h, w),
                    kernel_size=2 * r + 1,
                    stride=1,
                    padding=r,
                ).reshape(bsz, p_sub, 1, h, w)
            else:
                b_move = diff_gt
            m_static = (1.0 - b_move).clamp(0.0, 1.0)
            if ign_prop is not None:
                v_pix = 1.0 - ign_prop
                m_static = m_static * v_pix[:, 1:] * v_pix[:, :-1]
            m_sum = m_static.sum(dim=(2, 3, 4))
            has_static = (m_sum > 0.0).float()

        probs = torch.sigmoid(logits_prop)
        dp = probs[:, 1:] - probs[:, :-1]
        eps = float(self.flicker_eps)
        charb = torch.sqrt(dp * dp + eps * eps) - eps
        pair_loss = (m_static * charb).sum(dim=(2, 3, 4)) / m_sum.clamp(min=1.0)
        pw = vf_prop[:, 1:] * vf_prop[:, :-1] * has_static * sw.view(bsz, 1)
        pw_raw = pw.sum()
        return (pair_loss * pw).sum() / pw_raw.clamp(min=1.0) * (pw_raw > 0.0).float()

    def _core_forward(
        self,
        mask_logits: torch.Tensor,
        target_masks: torch.Tensor,
        occ_logits: torch.Tensor | None,
        valid_frame_mask: torch.Tensor | None,
        ignore_pixel_mask: torch.Tensor | None,
        sample_weights: torch.Tensor | None,
        aux_mask_logits: Sequence[torch.Tensor] | None,
        corr_aux_dict: dict[str, Any] | Sequence[Any] | None,
        eff_corr_w_buf: torch.Tensor,
        point_logits: torch.Tensor | None,
        point_coords: torch.Tensor | None,
        point_valid: torch.Tensor | None,
        eff_pr_w_buf: torch.Tensor,
        unc_logits: torch.Tensor | None,
        pass1_mask_logits_s4: torch.Tensor | None,
        eff_unc_w_buf: torch.Tensor,
        eff_p1_w_buf: torch.Tensor,
        distractor_mask: torch.Tensor | None,
        eff_dist_w_buf: torch.Tensor,
        aux_f16: torch.Tensor | None,
        eff_proto_w_buf: torch.Tensor,
        eff_flicker_w_buf: torch.Tensor,
        eff_flicker_occ_w_buf: torch.Tensor,
        eff_occ_brier_w_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Pure-tensor FP32 VOSLoss core (ZERO `.item()`, ZERO Python-float guards -> 0 graph breaks!)."""
        with torch.amp.autocast(device_type=mask_logits.device.type, enabled=False):
            logits = mask_logits.float()
            targets = target_masks.float()
            if logits.ndim == 4:
                logits = logits.unsqueeze(2)
            if targets.ndim == 4:
                targets = targets.unsqueeze(2)
            if logits.shape != targets.shape:
                if logits.shape[:3] == targets.shape[:3]:
                    bsz_r, t_r, c_r = logits.shape[:3]
                    logits = F.interpolate(
                        logits.reshape(bsz_r * t_r, c_r, logits.shape[-2], logits.shape[-1]),
                        size=(targets.shape[-2], targets.shape[-1]),
                        mode="bilinear",
                        align_corners=False,
                    ).reshape_as(targets)
                else:
                    raise ValueError(
                        f"mask_logits shape {logits.shape} incompatible with target_masks {targets.shape}"
                    )

            bsz, t_len, _, h, w = logits.shape
            device = logits.device

            if valid_frame_mask is None:
                vf = torch.ones((bsz, t_len), dtype=torch.float32, device=device)
            else:
                vf = valid_frame_mask.to(device=device, dtype=torch.float32)

            ign_full: torch.Tensor | None
            pv: torch.Tensor | None
            if ignore_pixel_mask is None:
                ign_full = None
                pv = None
            else:
                ign = ignore_pixel_mask.to(device=device, dtype=torch.float32)
                if ign.ndim == 4:
                    ign = ign.unsqueeze(2)
                if ign.shape[-2:] != (h, w):
                    ign = F.interpolate(
                        ign.reshape(bsz * t_len, 1, ign.shape[-2], ign.shape[-1]),
                        size=(h, w),
                        mode="nearest",
                    ).reshape(bsz, t_len, 1, h, w)
                ign_full = ign.clamp(0.0, 1.0)
                pv = (1.0 - ign_full) * vf.view(bsz, t_len, 1, 1, 1)

            if sample_weights is None:
                sw = torch.ones((bsz,), dtype=torch.float32, device=device)
            else:
                sw = sample_weights.to(device=device, dtype=torch.float32)

            zero = logits.sum() * 0.0
            logits_prop = logits[:, 1:].contiguous() if t_len > 1 else logits[:, 1:]
            targets_prop = targets[:, 1:].contiguous() if t_len > 1 else targets[:, 1:]
            pv_prop = None if pv is None else pv[:, 1:].contiguous()
            pv_t0 = None if pv is None else pv[:, :1].contiguous()

            if t_len > 1:
                with torch.no_grad():
                    if pv_prop is None:
                        fg_prop = targets_prop.sum(dim=(2, 3, 4))
                        valid_area_prop = torch.full(
                            (bsz, t_len - 1), float(h * w), dtype=torch.float32, device=device
                        )
                    else:
                        fg_prop = (targets_prop * pv_prop).sum(dim=(2, 3, 4))
                        valid_area_prop = pv_prop.sum(dim=(2, 3, 4)).clamp(min=1.0)
                    gt_vis_prop = (fg_prop > 0.5).float()
                    if self.loss_version == "v2" and self._enable_scale_area:
                        area_frac_prop = torch.maximum(
                            fg_prop / valid_area_prop, self._buf_scale_area_min
                        )
                        scale_w_prop = torch.clamp(
                            (self._buf_scale_area_ref / area_frac_prop).pow(self._buf_scale_area_beta),
                            min=1.0,
                        )
                        scale_w_prop = torch.minimum(scale_w_prop, self._buf_scale_area_max)
                    else:
                        scale_w_prop = torch.ones((bsz, t_len - 1), dtype=torch.float32, device=device)
            else:
                gt_vis_prop = None
                scale_w_prop = None

            occ_sub: torch.Tensor | None = None
            if occ_logits is not None and t_len > 1:
                occ_l = occ_logits.float()
                if occ_l.ndim == 3:
                    occ_l = occ_l[:, :, 0]
                occ_sub = occ_l[:, 1:]

            need_joint_top_z = (occ_sub is not None) and self._enable_joint_empty and (t_len > 1)
            prop_top_z: torch.Tensor | None = None

            if self.loss_version == "v1":
                if t_len > 1:
                    prop_bf, prop_dice, prop_total = self._mask_loss_v1_core(
                        logits_prop, targets_prop, pv_prop, vf[:, 1:], sw
                    )
                else:
                    prop_bf = prop_dice = prop_total = zero
                prop_lovasz = zero
                prop_empty = zero
                prop_bd_tversky = zero
            else:
                if t_len > 1:
                    _v2_res = self._mask_loss_v2_core(
                        logits_prop,
                        targets_prop,
                        pv_prop,
                        vf[:, 1:],
                        sw,
                        gt_vis_override=gt_vis_prop,
                        scale_w_override=scale_w_prop,
                        is_soft_targets=False,
                        return_bd_tversky=True,
                        return_top_z=need_joint_top_z,
                    )
                    prop_bf, prop_lovasz, prop_dice, prop_empty, prop_total, prop_bd_tversky = _v2_res[:6]
                    prop_top_z = _v2_res[6] if len(_v2_res) > 6 else None
                else:
                    prop_bf = prop_lovasz = prop_dice = prop_empty = prop_total = prop_bd_tversky = zero

            total_loss = prop_total

            if self._enable_prompt_recon:
                logits_t0 = logits[:, :1].contiguous()
                targets_t0 = targets[:, :1].contiguous()
                if self.loss_version == "v1":
                    _, _, recon_loss = self._mask_loss_v1_core(
                        logits_t0, targets_t0, pv_t0, vf[:, :1], sw
                    )
                else:
                    _, _, _, _, recon_loss = self._mask_loss_v2_core(
                        logits_t0, targets_t0, pv_t0, vf[:, :1], sw, lightweight=True
                    )
                total_loss = total_loss + self._buf_prompt_recon_weight * recon_loss
            else:
                recon_loss = zero

            if occ_sub is not None and self._enable_occ and t_len > 1:
                assert gt_vis_prop is not None
                if self._enable_occ_pw:
                    occ_bce = F.binary_cross_entropy_with_logits(
                        occ_sub, gt_vis_prop, reduction="none", pos_weight=self._buf_occ_pos_weight
                    )
                else:
                    occ_bce = F.binary_cross_entropy_with_logits(occ_sub, gt_vis_prop, reduction="none")
                if self._enable_occ_focal:
                    occ_p = torch.sigmoid(occ_sub)
                    occ_pt = occ_p * gt_vis_prop + (1.0 - occ_p) * (1.0 - gt_vis_prop)
                    occ_bce = ((1.0 - occ_pt).clamp(min=0.0).pow(self._buf_occ_focal_gamma)) * occ_bce
                fw_occ = vf[:, 1:] * sw.view(bsz, 1)
                fw_occ_sum = fw_occ.sum().clamp(min=1.0)
                any_valid_occ = (fw_occ.sum() > 0.0).float()
                occ_loss = (occ_bce * fw_occ).sum() / fw_occ_sum * any_valid_occ
                total_loss = total_loss + self._buf_occ_weight * occ_loss
            else:
                occ_loss = zero

            if occ_sub is not None and self._enable_joint_empty and t_len > 1:
                assert gt_vis_prop is not None
                if pv_prop is None:
                    has_vp_je = vf[:, 1:]
                else:
                    has_vp_je = (pv_prop.sum(dim=(2, 3, 4)) > 0.0).float() * vf[:, 1:]
                fw_je = has_vp_je * sw.view(bsz, 1)
                fw_je_sum = fw_je.sum().clamp(min=1.0)
                emp_fw_je = fw_je * (1.0 - gt_vis_prop)
                any_emp_je = (emp_fw_je.sum() > 0.0).float()
                if prop_top_z is not None:
                    # Bit-exact 256x faster top_z reuse!
                    joint_empty_loss = _compute_joint_empty_from_top_z_tensor(
                        prop_top_z,
                        occ_sub,
                        self._buf_empty_max_logit_margin,
                        emp_fw_je,
                        fw_je_sum,
                        any_emp_je,
                    )
                else:
                    hw_je = h * w
                    n_fr_je = bsz * (t_len - 1)
                    k_emp_je = min(max(1, self.empty_topk_pixels), hw_je)
                    src_z = logits_prop if pv_prop is None else logits_prop.masked_fill(pv_prop <= 0.5, -1e4)
                    if k_emp_je >= hw_je:
                        top_z_je = src_z.reshape(bsz, t_len - 1, hw_je)
                    else:
                        top_z_je = torch.topk(
                            src_z.reshape(n_fr_je, hw_je), k=k_emp_je, dim=-1, largest=True, sorted=False
                        ).values.reshape(bsz, t_len - 1, k_emp_je)
                    joint_empty_loss = _compute_joint_empty_from_top_z_tensor(
                        top_z_je,
                        occ_sub,
                        self._buf_empty_max_logit_margin,
                        emp_fw_je,
                        fw_je_sum,
                        any_emp_je,
                    )
                total_loss = total_loss + self._buf_joint_empty_weight * joint_empty_loss
            else:
                joint_empty_loss = zero

            aux_loss_total = zero
            if aux_mask_logits and self._enable_aux and t_len > 1:
                n_aux = len(aux_mask_logits)
                ign_prop = None if ign_full is None else ign_full[:, 1:].contiguous()
                for aux in aux_mask_logits:
                    aux_f = aux.float()
                    if aux_f.ndim == 4:
                        aux_f = aux_f.unsqueeze(2)
                    aux_prop = aux_f[:, 1:].contiguous()
                    ha, wa = aux_prop.shape[-2], aux_prop.shape[-1]
                    if self.loss_version == "v1":
                        if (ha, wa) != (h, w):
                            b_a, t_a, c_a = aux_prop.shape[:3]
                            aux_prop = F.interpolate(
                                aux_prop.reshape(b_a * t_a, c_a, ha, wa),
                                size=(h, w),
                                mode="bilinear",
                                align_corners=False,
                            ).reshape(b_a, t_a, c_a, h, w)
                        _, _, a_loss = self._mask_loss_v1_core(
                            aux_prop, targets_prop, pv_prop, vf[:, 1:], sw
                        )
                    else:
                        if self.aux_native_res and (ha, wa) != (h, w):
                            t_aux, ign_aux = VOSLoss._downsample_for_aux(
                                targets_prop, ign_prop, ha, wa
                            )
                            pv_aux = (
                                None
                                if ign_aux is None
                                else (1.0 - ign_aux) * vf[:, 1:].view(bsz, t_len - 1, 1, 1, 1)
                            )
                            _, _, _, _, a_loss = self._mask_loss_v2_core(
                                aux_prop,
                                t_aux,
                                pv_aux,
                                vf[:, 1:],
                                sw,
                                gt_vis_override=gt_vis_prop,
                                scale_w_override=scale_w_prop,
                                is_soft_targets=True,
                                lightweight=True,
                            )
                        else:
                            if (ha, wa) != (h, w):
                                b_a, t_a, c_a = aux_prop.shape[:3]
                                aux_prop = F.interpolate(
                                    aux_prop.reshape(b_a * t_a, c_a, ha, wa),
                                    size=(h, w),
                                    mode="bilinear",
                                    align_corners=False,
                                ).reshape(b_a, t_a, c_a, h, w)
                            _, _, _, _, a_loss = self._mask_loss_v2_core(
                                aux_prop,
                                targets_prop,
                                pv_prop,
                                vf[:, 1:],
                                sw,
                                gt_vis_override=gt_vis_prop,
                                scale_w_override=scale_w_prop,
                                is_soft_targets=False,
                            )
                    aux_loss_total = aux_loss_total + (a_loss / float(n_aux))
                total_loss = total_loss + self._buf_aux_weight * aux_loss_total

            if corr_aux_dict and self._enable_corr_aux and t_len > 1:
                corr_aux_loss = compute_corr_aux_loss(
                    corr_aux_dict,
                    targets,
                    gt_vis_prop,
                    valid_frame_mask=vf[:, 1:],
                    sample_weights=sw,
                    dice_eps=self._buf_dice_eps,  # type: ignore[arg-type]
                )
                total_loss = total_loss + eff_corr_w_buf * corr_aux_loss
            else:
                corr_aux_loss = zero

            if point_logits is not None and point_coords is not None and self._enable_pointrend and t_len > 1:
                pointrend_loss = compute_pointrend_loss(
                    point_logits,
                    point_coords,
                    targets,
                    gt_vis=gt_vis_prop,
                    valid_frame_mask=vf[:, 1:],
                    ignore_pixel_mask=ign_full,
                    point_valid=point_valid,
                    sample_weights=sw,
                )
                total_loss = total_loss + eff_pr_w_buf * pointrend_loss
            else:
                pointrend_loss = zero

            if pass1_mask_logits_s4 is not None and self._enable_pass1_aux and t_len > 1:
                p1_f = pass1_mask_logits_s4.float()
                if p1_f.ndim == 4:
                    p1_f = p1_f.unsqueeze(2)
                p1_prop = p1_f[:, 1:].contiguous()
                h4_p, w4_p = int(p1_prop.shape[-2]), int(p1_prop.shape[-1])
                ign_prop_p1 = None if ign_full is None else ign_full[:, 1:].contiguous()
                if self.loss_version == "v1":
                    if (h4_p, w4_p) != (h, w):
                        b_p, t_p, c_p = p1_prop.shape[:3]
                        p1_up = F.interpolate(
                            p1_prop.reshape(b_p * t_p, c_p, h4_p, w4_p),
                            size=(h, w),
                            mode="bilinear",
                            align_corners=False,
                        ).reshape(b_p, t_p, c_p, h, w)
                    else:
                        p1_up = p1_prop
                    _, _, pass1_s4_loss = self._mask_loss_v1_core(
                        p1_up, targets_prop, pv_prop, vf[:, 1:], sw
                    )
                else:
                    t_p1, ign_p1 = VOSLoss._downsample_for_aux(targets_prop, ign_prop_p1, h4_p, w4_p)
                    pv_p1 = (
                        None
                        if ign_p1 is None
                        else (1.0 - ign_p1) * vf[:, 1:].view(bsz, t_len - 1, 1, 1, 1)
                    )
                    _, _, _, _, pass1_s4_loss = self._mask_loss_v2_core(
                        p1_prop,
                        t_p1,
                        pv_p1,
                        vf[:, 1:],
                        sw,
                        gt_vis_override=gt_vis_prop,
                        scale_w_override=scale_w_prop,
                        is_soft_targets=True,
                        lightweight=True,
                    )
                total_loss = total_loss + eff_p1_w_buf * pass1_s4_loss
            else:
                pass1_s4_loss = zero

            if unc_logits is not None and pass1_mask_logits_s4 is not None and self._enable_unc and t_len > 1:
                unc_loss = compute_uncertainty_loss(
                    unc_logits,
                    pass1_mask_logits_s4,
                    targets,
                    gt_vis=gt_vis_prop,
                    valid_frame_mask=vf[:, 1:],
                    ignore_pixel_mask=ign_full,
                    sample_weights=sw,
                )
                total_loss = total_loss + eff_unc_w_buf * unc_loss
            else:
                unc_loss = zero

            if distractor_mask is not None and self._enable_distractor and t_len > 1:
                ign_prop_d = None if ign_full is None else ign_full[:, 1:]
                distractor_loss = self._distractor_v2_core(
                    logits_prop,
                    targets_prop,
                    distractor_mask,
                    vf[:, 1:],
                    ign_prop_d,
                    sw,
                )
                total_loss = total_loss + eff_dist_w_buf * distractor_loss
            else:
                distractor_loss = zero

            if self._enable_proto and t_len > 1:
                proto_loss = self._proto_margin_core(
                    corr_aux_dict,
                    aux_f16,
                    targets,
                    distractor_mask,
                    vf[:, 1:],
                    ign_full,
                    sw,
                    zero,
                )
                total_loss = total_loss + eff_proto_w_buf * proto_loss
            else:
                proto_loss = zero

            if self._enable_flicker and t_len > 2:
                ign_prop_fl = None if ign_full is None else ign_full[:, 1:]
                flicker_loss = self._flicker_mask_core(
                    logits_prop,
                    targets_prop,
                    vf[:, 1:],
                    ign_prop_fl,
                    sw,
                )
                total_loss = total_loss + eff_flicker_w_buf * flicker_loss
            else:
                flicker_loss = zero

            need_p_occ_aux = (occ_sub is not None) and (
                (self._enable_flicker_occ and t_len > 2) or (self._enable_occ_brier and t_len > 1)
            )
            if need_p_occ_aux:
                assert occ_sub is not None and gt_vis_prop is not None
                p_occ_aux = torch.sigmoid(occ_sub)
                if self._enable_flicker_occ and t_len > 2:
                    same_gv = (gt_vis_prop[:, 1:] == gt_vis_prop[:, :-1]).float()
                    pw_o = vf[:, 2:] * vf[:, 1:-1] * sw.view(bsz, 1)
                    pw_o_raw = pw_o.sum()
                    flicker_occ_loss = (
                        (pw_o * same_gv * (p_occ_aux[:, 1:] - p_occ_aux[:, :-1]).square()).sum()
                        / pw_o_raw.clamp(min=1.0)
                        * (pw_o_raw > 0.0).float()
                    )
                    total_loss = total_loss + eff_flicker_occ_w_buf * flicker_occ_loss
                else:
                    flicker_occ_loss = zero
                if self._enable_occ_brier and t_len > 1:
                    fw_ob = vf[:, 1:] * sw.view(bsz, 1)
                    fw_ob_raw = fw_ob.sum()
                    occ_brier_loss = (
                        ((p_occ_aux - gt_vis_prop).square() * fw_ob).sum()
                        / fw_ob_raw.clamp(min=1.0)
                        * (fw_ob_raw > 0.0).float()
                    )
                    total_loss = total_loss + eff_occ_brier_w_buf * occ_brier_loss
                else:
                    occ_brier_loss = zero
            else:
                flicker_occ_loss = zero
                occ_brier_loss = zero

            return (
                total_loss,
                prop_bf,
                prop_dice,
                occ_loss,
                joint_empty_loss,
                recon_loss,
                aux_loss_total,
                corr_aux_loss,
                pointrend_loss,
                prop_lovasz,
                prop_bd_tversky,
                prop_empty,
                pass1_s4_loss,
                unc_loss,
                distractor_loss,
                proto_loss,
                flicker_loss,
                flicker_occ_loss,
                occ_brier_loss,
            )

    def forward(
        self,
        mask_logits: torch.Tensor,
        target_masks: torch.Tensor,
        *,
        occ_logits: torch.Tensor | None = None,
        valid_frame_mask: torch.Tensor | None = None,
        ignore_pixel_mask: torch.Tensor | None = None,
        sample_weights: torch.Tensor | None = None,
        aux_mask_logits: Sequence[torch.Tensor] | None = None,
        corr_aux_dict: dict[str, Any] | Sequence[Any] | None = None,
        corr_aux_weight: float | None = None,
        point_logits: torch.Tensor | None = None,
        point_coords: torch.Tensor | None = None,
        point_valid: torch.Tensor | None = None,
        pointrend_weight: float | None = None,
        unc_logits: torch.Tensor | None = None,
        pass1_mask_logits_s4: torch.Tensor | None = None,
        unc_weight: float | None = None,
        pass1_aux_weight: float | None = None,
        distractor_mask: torch.Tensor | None = None,
        distractor_loss_weight: float | None = None,
        aux_f16: torch.Tensor | None = None,
        proto_loss_weight: float | None = None,
        flicker_loss_weight: float | None = None,
        flicker_occ_weight: float | None = None,
        occ_brier_weight: float | None = None,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if self._buf_aux_weight.device != mask_logits.device:
            self.to(mask_logits.device)

        if corr_aux_weight is None:
            eff_corr_buf = self._buf_corr_aux_weight
        else:
            cw = max(0.0, float(corr_aux_weight))
            if cw > 0.0:
                self._enable_corr_aux = True
            self._buf_call_corr_aux_weight.fill_(cw)
            eff_corr_buf = self._buf_call_corr_aux_weight

        if pointrend_weight is None:
            eff_pr_buf = self._buf_pointrend_weight
        else:
            pw = max(0.0, float(pointrend_weight))
            if pw > 0.0:
                self._enable_pointrend = True
            self._buf_call_pointrend_weight.fill_(pw)
            eff_pr_buf = self._buf_call_pointrend_weight

        if unc_weight is None:
            eff_unc_buf = self._buf_unc_weight
        else:
            uw = max(0.0, float(unc_weight))
            if uw > 0.0:
                self._enable_unc = True
            self._buf_call_unc_weight.fill_(uw)
            eff_unc_buf = self._buf_call_unc_weight

        if pass1_aux_weight is None:
            eff_p1_buf = self._buf_pass1_aux_weight
        else:
            p1w = max(0.0, float(pass1_aux_weight))
            if p1w > 0.0:
                self._enable_pass1_aux = True
            self._buf_call_pass1_aux_weight.fill_(p1w)
            eff_p1_buf = self._buf_call_pass1_aux_weight

        if distractor_loss_weight is None:
            eff_dist_buf = self._buf_distractor_loss_weight
        else:
            dw = max(0.0, float(distractor_loss_weight))
            if dw > 0.0:
                self._enable_distractor = True
            self._buf_call_distractor_loss_weight.fill_(dw)
            eff_dist_buf = self._buf_call_distractor_loss_weight

        if proto_loss_weight is None:
            eff_proto_buf = self._buf_proto_loss_weight
        else:
            prw = max(0.0, float(proto_loss_weight))
            if prw > 0.0:
                self._enable_proto = True
            self._buf_call_proto_loss_weight.fill_(prw)
            eff_proto_buf = self._buf_call_proto_loss_weight

        if flicker_loss_weight is None:
            eff_flicker_buf = self._buf_flicker_loss_weight
        else:
            flw = max(0.0, float(flicker_loss_weight))
            if flw > 0.0:
                self._enable_flicker = True
            self._buf_call_flicker_loss_weight.fill_(flw)
            eff_flicker_buf = self._buf_call_flicker_loss_weight

        if flicker_occ_weight is None:
            eff_flicker_occ_buf = self._buf_flicker_occ_weight
        else:
            fow = max(0.0, float(flicker_occ_weight))
            if fow > 0.0:
                self._enable_flicker_occ = True
            self._buf_call_flicker_occ_weight.fill_(fow)
            eff_flicker_occ_buf = self._buf_call_flicker_occ_weight

        if occ_brier_weight is None:
            eff_occ_brier_buf = self._buf_occ_brier_weight
        else:
            obw = max(0.0, float(occ_brier_weight))
            if obw > 0.0:
                self._enable_occ_brier = True
            self._buf_call_occ_brier_weight.fill_(obw)
            eff_occ_brier_buf = self._buf_call_occ_brier_weight

        # F2 (`#670`): Always pass a uniform bool ignore mask tensor into `_compiled_core` so
        # `None` vs `Tensor` batches across ranks NEVER trigger 8-rank staggered Inductor recompiles!
        t_shape = target_masks.shape
        t_bsz, t_t = int(t_shape[0]), int(t_shape[1])
        t_h, t_w = int(t_shape[-2]), int(t_shape[-1])
        if ignore_pixel_mask is None:
            eff_ignore_mask = self._get_zero_ignore_mask(t_bsz, t_t, t_h, t_w, mask_logits.device)
        elif ignore_pixel_mask.dtype == torch.bool:
            eff_ignore_mask = (
                ignore_pixel_mask.unsqueeze(2) if ignore_pixel_mask.ndim == 4 else ignore_pixel_mask
            )
        else:
            eff_ignore_mask = ignore_pixel_mask > 0.5
            if eff_ignore_mask.ndim == 4:
                eff_ignore_mask = eff_ignore_mask.unsqueeze(2)

        # Gen 8/9 (`#724`, `#853`): When distractor OR proto loss is active, pass a uniform bool tensor
        # (cached all-False on zero-sibling batches) -> 0 mid-run Dynamo recompiles!
        eff_dist_mask: torch.Tensor | None
        if self._enable_distractor or self._enable_proto:
            if distractor_mask is None:
                eff_dist_mask = self._get_zero_distractor_mask(t_bsz, t_t, t_h, t_w, mask_logits.device)
            elif distractor_mask.dtype == torch.bool:
                eff_dist_mask = (
                    distractor_mask.unsqueeze(2) if distractor_mask.ndim == 4 else distractor_mask
                )
            else:
                eff_dist_mask = distractor_mask > 0.5
                if eff_dist_mask.ndim == 4:
                    eff_dist_mask = eff_dist_mask.unsqueeze(2)
        else:
            eff_dist_mask = None

        (
            total_loss,
            prop_bf,
            prop_dice,
            occ_loss,
            joint_empty_loss,
            recon_loss,
            aux_loss_total,
            corr_aux_loss,
            pointrend_loss,
            prop_lovasz,
            prop_bd_tversky,
            prop_empty,
            pass1_s4_loss,
            unc_loss,
            distractor_loss,
            proto_loss,
            flicker_loss,
            flicker_occ_loss,
            occ_brier_loss,
        ) = self._compiled_core(
            mask_logits,
            target_masks,
            occ_logits,
            valid_frame_mask,
            eff_ignore_mask,
            sample_weights,
            aux_mask_logits,
            corr_aux_dict,
            eff_corr_buf,
            point_logits,
            point_coords,
            point_valid,
            eff_pr_buf,
            unc_logits,
            pass1_mask_logits_s4,
            eff_unc_buf,
            eff_p1_buf,
            eff_dist_mask,
            eff_dist_buf,
            aux_f16,
            eff_proto_buf,
            eff_flicker_buf,
            eff_flicker_occ_buf,
            eff_occ_brier_buf,
        )

        if not return_metrics:
            return total_loss, {}

        # Pack all 19 scalars into ONE D2H sync (vs 19 individual `.item()` stalls!)
        vals = torch.stack(
            [
                total_loss.detach(),
                prop_bf.detach(),
                prop_dice.detach(),
                occ_loss.detach(),
                joint_empty_loss.detach(),
                recon_loss.detach(),
                aux_loss_total.detach(),
                corr_aux_loss.detach(),
                pointrend_loss.detach(),
                prop_lovasz.detach(),
                prop_bd_tversky.detach(),
                prop_empty.detach(),
                pass1_s4_loss.detach(),
                unc_loss.detach(),
                distractor_loss.detach(),
                proto_loss.detach(),
                flicker_loss.detach(),
                flicker_occ_loss.detach(),
                occ_brier_loss.detach(),
            ],
            dim=0,
        ).tolist()
        metrics: dict[str, float] = {
            "loss_total": float(vals[0]),
            "loss_bce_focal": float(vals[1]),
            "loss_dice": float(vals[2]),
            "loss_occ": float(vals[3]),
            "loss_joint_empty": float(vals[4]),
            "loss_recon": float(vals[5]),
            "loss_aux": float(vals[6]),
            "loss_corr_aux": float(vals[7]),
            "loss_pointrend": float(vals[8]),
            "loss_pass1_s4": float(vals[12]),
            "loss_unc": float(vals[13]),
            "loss_distractor": float(vals[14]),
            "loss_proto": float(vals[15]),
            "loss_flicker": float(vals[16]),
            "loss_flicker_occ": float(vals[17]),
            "loss_occ_brier": float(vals[18]),
        }
        if self.loss_version == "v2":
            metrics["loss_ohem_bce"] = metrics["loss_bce_focal"]
            metrics["loss_lovasz"] = float(vals[9])
            metrics["loss_tversky"] = metrics["loss_dice"]
            metrics["loss_bd_tversky"] = float(vals[10])
            metrics["loss_empty"] = float(vals[11])
        return total_loss, metrics


def make_compilable_vos_loss(
    criterion: VOSLoss | CompilableVOSLoss | nn.Module,
    *,
    device: torch.device | str | None = None,
    mode: str = "default",
    dynamic: bool = False,
    fullgraph: bool = True,
    ohem_max_frac: float | None = None,
    compile_core: bool = True,
    enable_distractor_schedule: bool = False,
    enable_proto_schedule: bool = False,
    enable_flicker_schedule: bool = False,
    enable_occ_brier_schedule: bool = False,
    distractor_topk_pixels: int = 0,
    distractor_topk_blend: float = 0.5,
    distractor_min_pixels: float = 4.0,
    proto_loss_weight: float = 0.0,
    proto_margin_same: float = 0.25,
    proto_margin_anc: float = 0.20,
    flicker_loss_weight: float = 0.0,
    flicker_occ_weight: float = 0.0,
    occ_brier_weight: float | None = None,
) -> Any:
    """Wrap `VOSLoss` into a 0-D buffer-backed, zero-recompile `CompilableVOSLoss`.

    Preserves non-`VOSLoss` custom criteria (e.g. `FusedVOSLossV2`) untouched.
    """
    if isinstance(criterion, CompilableVOSLoss):
        if device is not None:
            criterion.to(device)
        return criterion
    if type(criterion) is not VOSLoss:
        return criterion
    return CompilableVOSLoss(
        criterion,
        device=device,
        ohem_max_frac=ohem_max_frac,
        compile_core=compile_core,
        mode=mode,
        dynamic=dynamic,
        fullgraph=fullgraph,
        enable_distractor_schedule=enable_distractor_schedule,
        enable_proto_schedule=enable_proto_schedule,
        enable_flicker_schedule=enable_flicker_schedule,
        enable_occ_brier_schedule=enable_occ_brier_schedule,
        distractor_topk_pixels=distractor_topk_pixels,
        distractor_topk_blend=distractor_topk_blend,
        distractor_min_pixels=distractor_min_pixels,
        proto_loss_weight=proto_loss_weight,
        proto_margin_same=proto_margin_same,
        proto_margin_anc=proto_margin_anc,
        flicker_loss_weight=flicker_loss_weight,
        flicker_occ_weight=flicker_occ_weight,
        occ_brier_weight=occ_brier_weight,
    )


def apply_regional_compile(
    model: nn.Module,
    criterion: VOSLoss | CompilableVOSLoss | nn.Module | None = None,
    *,
    mode: str = "default",
    dynamic: bool = False,
    fullgraph: bool = True,
    compile_gdn2_prologue: bool = False,
    patch_1x1_channels_last: bool = False,
    ohem_max_frac: float | None = None,
) -> Any:
    """Surgically compile ONLY pure-PyTorch high-res regions of a VOS model (+ optional `VOSLoss`).

    MUST be called BEFORE `DDP(...)` wrapping! Uses in-place `mod.compile(...)` so `state_dict()`,
    `partition_vos_model()`, `PowerModelEMA`, and `DDP` parameter identities stay 100% preserved.
    Explicitly NEVER compiles `blocks` / `VOSHybridBlock` / `FP8Linear` / `VOSMLP`, guaranteeing
    ZERO recompiles on step-2500 `FP8 -> BF16` cooldown!

    Returns:
      - `model` when `criterion is None`
      - `(model, compiled_criterion)` when `criterion is not None`
    Also attaches `model._regional_compile_report` (`RegionalCompileReport`).
    """
    del compile_gdn2_prologue  # GDN2 uses native `_forward_from_qkv` in `gdn2.py`
    configure_dynamo_for_regional_compile()
    raw = _unwrap_module(model)
    report = RegionalCompileReport(mode=str(mode), dynamic=bool(dynamic), fullgraph=bool(fullgraph))

    if patch_1x1_channels_last:
        report.channels_last_1x1_convs = patch_channels_last_1x1(raw)

    report.patched_coords_modules = _patch_anchor_cv_coords_for_compile(raw)

    # 1. Compile standard pure-PyTorch `nn.Module` regions in-place via `mod.compile(...)`
    for attr in REGIONAL_COMPILE_MODULE_ATTRS:
        mod = getattr(raw, attr, None)
        if not isinstance(mod, nn.Module):
            continue
        # Gen 10A/10B (`#924`/`#934`/`#941`): compiling monolithic `MidTrunkDualCorrBlockV3` when
        # `DiscMFTriton` or `ObjPtrCrossAttnMid` is mounted overflows Inductor `Scheduler.fuse_nodes`
        # recursion depth (>1000). Use per-submodule `fullgraph=True` compile so every FX subgraph
        # stays <120 nodes (0 RecursionError) while recovering ~12-14 ms (K=1) / ~22 ms (K=3)!
        if attr == "mid_corr_block" and (
            getattr(mod, "disc_mf", None) is not None or getattr(mod, "obj_ptr_cross", None) is not None
        ):
            for sub_attr in (
                "anchor_cv_mid",
                "adj_corr_mid",
                "mf_bank",
                "motion_gate",
                "mem_quality",
                "obj_ptr_cross",
                "trunk_fb",
                "disc_mf",
            ):
                sub = getattr(mod, sub_attr, None)
                if isinstance(sub, nn.Module):
                    sub.compile(mode=mode, dynamic=bool(dynamic), fullgraph=bool(fullgraph))
                    report.compiled_regions.append(f"mid_corr_block.{sub_attr}")
            continue
        mod.compile(mode=mode, dynamic=bool(dynamic), fullgraph=bool(fullgraph))
        report.compiled_regions.append(attr)

    # 2. `PromptAnchorTokenizer` is invoked via `.encode(...)` (not `__call__`!), so wrap `.encode` directly!
    anchor_tok = getattr(raw, "anchor_tok", None)
    if isinstance(anchor_tok, nn.Module):
        if hasattr(anchor_tok, "encode") and callable(anchor_tok.encode):
            if not getattr(anchor_tok, "_encode_compiled", False):
                anchor_tok._orig_encode = anchor_tok.encode
                anchor_tok.encode = torch.compile(  # type: ignore[method-assign]
                    anchor_tok.encode, mode=mode, dynamic=bool(dynamic), fullgraph=bool(fullgraph)
                )
                anchor_tok._encode_compiled = True
            report.compiled_regions.append("anchor_tok.encode")
        if hasattr(anchor_tok, "encode_multiobj") and callable(anchor_tok.encode_multiobj):
            if not getattr(anchor_tok, "_encode_multiobj_compiled", False):
                anchor_tok._orig_encode_multiobj = anchor_tok.encode_multiobj
                anchor_tok.encode_multiobj = torch.compile(  # type: ignore[method-assign]
                    anchor_tok.encode_multiobj, mode=mode, dynamic=bool(dynamic), fullgraph=bool(fullgraph)
                )
                anchor_tok._encode_multiobj_compiled = True
            report.compiled_regions.append("anchor_tok.encode_multiobj")
        if (
            getattr(anchor_tok, "to_dec", None) is not None
            and hasattr(anchor_tok, "project_to_decoder")
            and callable(anchor_tok.project_to_decoder)
            and not getattr(anchor_tok, "_proj_dec_compiled", False)
        ):
            anchor_tok._orig_project_to_decoder = anchor_tok.project_to_decoder
            anchor_tok.project_to_decoder = torch.compile(  # type: ignore[method-assign]
                anchor_tok.project_to_decoder,
                mode=mode,
                dynamic=bool(dynamic),
                fullgraph=bool(fullgraph),
            )
            anchor_tok._proj_dec_compiled = True
            report.compiled_regions.append("anchor_tok.project_to_decoder")

    raw._regional_compile_report = report  # type: ignore[attr-defined]
    if model is not raw:
        model._regional_compile_report = report  # type: ignore[attr-defined]

    if criterion is None:
        return model

    dev = _infer_model_device(raw)
    compiled_crit = make_compilable_vos_loss(
        criterion,
        device=dev,
        mode=mode,
        dynamic=bool(dynamic),
        fullgraph=bool(fullgraph),
        ohem_max_frac=ohem_max_frac,
        compile_core=True,
    )
    report.compiled_criterion = isinstance(compiled_crit, CompilableVOSLoss)
    if report.compiled_criterion:
        report.compiled_regions.append("criterion")
    return model, compiled_crit


__all__ = [
    "CHANNELS_LAST_CONV_ATTRS",
    "CompilableVOSLoss",
    "REGIONAL_COMPILE_MODULE_ATTRS",
    "RegionalCompileReport",
    "apply_regional_compile",
    "configure_dynamo_for_regional_compile",
    "eval_eager_guard",
    "invalidate_eval_filter_cache",
    "make_compilable_vos_loss",
    "patch_channels_last_1x1",
]
