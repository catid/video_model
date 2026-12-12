"""Gen 20D Blackwell Fused `VOSLossQ4` Extension (`L0–L4` Loss Overhaul, `0/0 B` `sm_103a` Spills).

Drop-in, reversible, zero-extra-HBM-pass extension (`VOSLossQ4Gen20D`, `Gen20DLossConfig`,
`make_vos_loss_q4_gen20d`, `patch_vos_loss_q4_gen20d`, `unpatch_vos_loss_q4_gen20d`) over
`second_opt.vos.loss_kernels_q4.VOSLossQ4` (`b300_400m_scratch/` untouched!):

- **L0 (P0 Hygiene):**
  - Detached global DDP `all_reduce(SUM)` of `[vis_fw_sum, fw_sum, fw_occ_sum]` (scaled by
    `1 / world_size`, exact single-GPU identity when `world_size == 1`, `0` overhead when
    `world_size == 1`, `0` graph breaks under `torch.compile(fullgraph=True)`, exact autograd
    scaling via saved `synced_denoms3`).
  - `has_vp` guard on `fw_occ` (`occ_guard_has_vp=True`): eliminates 100%-`void_255` frame
    `occ_logits -> -inf` leak (`has_vp == 0, gt_vis == 0`).
- **L1 (Absent-Frame Pile-Up Cure):**
  - `ohem_visible_only: bool = False`: gates OHEM on `vis_fw` instead of `fw` (automatically
    skipping Pass-2 OHEM histogram/refinement on absent frames!).
  - Smooth Soft-Capped Empty Loss `tau * tanh(softplus(z + m) / tau)` (exact analytical derivative
    `sech^2(u) * sigmoid(z + m)` using overflow-free `4 e^{-2u} / (1 + e^{-2u})^2`) on
    `empty_max_logit` & `joint_empty` (exact identity when `tau <= 0` or `inf`).
  - Decoupled `occ_focal_gamma_neg` (defaults to & tracks `occ_focal_gamma` when `None`).
- **L2 (Fused In-Register Asymmetric Poly-Focal `ASL + Poly-1`):**
  - `-y * alpha * (1 - p)^gp * log(p) - (1 - y) * (1 - alpha) * pm^gn * log(1 - pm) + eps1 * (1 - pt)`
    where `pm = max(p - m_neg, 0)` with overflow-free log-sigmoid identities, branch-free kink
    stability at `p == m_neg`, and exact analytical `d/dz`, fused directly into `_g20d_pass1` +
    `_g20d_pixel_bwd` (`0` extra HBM passes; also supported in `lw_v2` & `pass1_s4`!).
  - Complete skip of OHEM histogram & radix-select when `ohem_weight == 0.0` (strictly faster than
    baseline `VOSLossQ4` OHEM!).
- **L3 (RF-DETR `IA-BCE` / `VFL` Mask-IoU Coupling on `occ_logits`):**
  - Zero extra HBM passes: reuses `meta[f, 2..4]` (`tp, fp, fn` -> detached
    `iou_f = clamp(tp / (tp + fp + fn + eps), 0, 1)`).
  - Supports `occ_mode in {"focal_bce", "ia_bce", "vfl"}`:
    - `"ia_bce"`: positive target `t_occ = clamp(p_occ.detach()^alpha * iou_f^(1-alpha), min=ia_min)`
      + focal negatives (`p^gamma_neg`).
    - `"vfl"`: positive target `q = clamp(vfl_floor + (1 - vfl_floor) * iou_f, vfl_floor, 1.0)`
      with standard VFL weighting (`q` on pos, `p^gamma_neg` on neg).
- **L4 (Region vs Boundary Tversky + Focal-Tversky + Uncertainty-Ordered Lovasz):**
  - Decoupled Region `(tversky_alpha, tversky_beta)` vs Boundary `(boundary_tversky_alpha, boundary_tversky_beta)`.
  - Focal-Tversky `(1 - T)^tv_gamma` (`tv_gamma == 1.0` bit-exact identity; exact chain rule for `tv_gamma != 1.0`).
  - Uncertainty-ordered Lovasz (`lovasz_error_ordered=False` sorting by `-|z|` instead of `+z` error).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from second_opt.vos.loss_kernels_q4 import (
    _LOV_SLACK,
    _META_F32_COLS,
    _META_F32_COLS_C,
    _META_I32_COLS,
    _META_I32_COLS_C,
    _NBINS,
    _NBINS_C,
    _VOS_Q4_SCALAR_FIELDS,
    VOSLossQ4,
    _VOSQ4FlickerMaskFn,
    _VOSQ4OccAuxFn,
    _VOSQ4ProtoStageFn,
    _as_f32_flat_contig,
    _can_use_cache,
    _exec_downsample_aux,
    _exec_proto_prep_masks,
    _find_coprime_stride,
    _get_dummies,
    _get_ones,
    _get_scratch,
    _has_triton_hooks,
    _pad_pow2,
    _q4_band_horiz_kernel,
    _q4_band_vert_kernel,
    _q4_bce_pw,
    _q4_bce_pw_grad,
    _q4_dist_guard_horiz_kernel,
    _q4_dist_guard_vert_kernel,
    _q4_f2mono,
    _q4_logit_to_bin1024,
    _q4_logsigmoid,
    _q4_lovasz_nonatomic_scatter_kernel,
    _q4_lovasz_sym_key64_kernel,
    _q4_lovasz_uni_fill_kernel,
    _q4_mono2f,
    _q4_nonneg_f2u32,
    _q4_pre_fg_reduce_kernel,
    _q4_pre_fg_tile_kernel,
    _q4_s4_downsample_kernel,
    _q4_softplus,
    _vos_q4_downsample_aux_op,
    _vos_q4_flicker_mask_fwd_op,
    _vos_q4_occ_aux_fwd_op,
    _vos_q4_proto_prep_masks_op,
    _vos_q4_proto_stage_fwd_op,
    clear_vos_q4_caches,
    compute_distractor_v2_loss,
)
from second_opt.vos.metrics import (
    VOSLoss,
    _morphological_boundary_band,
    _sampled_lovasz_hinge_visible,
    compute_corr_aux_loss,
    compute_pointrend_loss,
    compute_uncertainty_loss,
)

# ---------------------------------------------------------------------------
# Constants, Config & Isolated C-Launcher Cache
# ---------------------------------------------------------------------------
_OCC_MODES: dict[str, int] = {"focal_bce": 0, "ia_bce": 1, "vfl": 2}

_GEN20D_SCALAR_FIELDS: tuple[str, ...] = (
    "empty_softcap_tau",
    "occ_focal_gamma_neg",
    "asl_focal_weight",
    "asl_alpha",
    "asl_gamma_pos",
    "asl_gamma_neg",
    "asl_margin_neg",
    "asl_poly1_eps",
    "occ_ia_alpha",
    "occ_ia_min",
    "occ_vfl_floor",
    "occ_vfl_alpha",
    "occ_iou_eps",
    "boundary_tversky_alpha",
    "boundary_tversky_beta",
    "tversky_gamma",
    "boundary_tversky_gamma",
)

_ALL_GEN20D_SCALAR_SET: frozenset[str] = frozenset(_VOS_Q4_SCALAR_FIELDS) | frozenset(_GEN20D_SCALAR_FIELDS)

_W9_INDEX: dict[str, int] = {
    "ohem_weight": 0,
    "lovasz_weight": 1,
    "tversky_weight": 2,
    "boundary_tversky_weight": 3,
    "empty_max_logit_weight": 4,
    "joint_empty_weight": 5,
    "distractor_loss_weight": 6,
    "occ_weight": 7,
    "asl_focal_weight": 8,
}

# 35 float32 scalar buffers packed into `(35, 4)` float32 (`[i, 0]` is 16-byte aligned!)
# so `@torch.library.custom_op` stays well below PyTorch's 64-argument schema limit.
_SBANK_FIELDS: tuple[str, ...] = (
    "ohem_weight",              # 0
    "ohem_top_frac",            # 1
    "ohem_pos_weight",          # 2
    "boundary_weight",          # 3
    "ohem_label_smoothing",     # 4
    "tversky_alpha",            # 5
    "tversky_beta",             # 6
    "tversky_gamma",            # 7
    "boundary_tversky_alpha",   # 8
    "boundary_tversky_beta",    # 9
    "boundary_tversky_gamma",   # 10
    "dice_eps",                 # 11
    "empty_max_logit_margin",   # 12
    "empty_softcap_tau",        # 13
    "scale_area_beta",          # 14
    "scale_area_ref",           # 15
    "scale_area_min",           # 16
    "scale_area_max",           # 17
    "distractor_margin",        # 18
    "distractor_gamma",         # 19
    "distractor_min_pixels",    # 20
    "distractor_topk_blend",    # 21
    "occ_pos_weight",           # 22
    "occ_focal_gamma",          # 23
    "occ_focal_gamma_neg",      # 24
    "occ_ia_alpha",             # 25
    "occ_ia_min",               # 26
    "occ_vfl_floor",            # 27
    "occ_vfl_alpha",            # 28
    "occ_iou_eps",              # 29
    "asl_alpha",                # 30
    "asl_gamma_pos",            # 31
    "asl_gamma_neg",            # 32
    "asl_margin_neg",           # 33
    "asl_poly1_eps",            # 34
)
_SBANK_INDEX: dict[str, int] = {name: i for i, name in enumerate(_SBANK_FIELDS)}


def _pack_pc_flags(
    has_ign: bool,
    has_occ: bool,
    has_dist: bool,
    has_gv_ov: bool,
    has_sw_ov: bool,
    lovasz_error_ordered: bool,
    do_ohem: bool,
    ohem_visible_only: bool,
    enable_boundary: bool,
    use_ohem_ls: bool,
    do_tversky: bool,
    do_bd_tversky: bool,
    do_empty: bool,
    do_joint_empty: bool,
    use_emp_softcap: bool,
    do_lovasz: bool,
    do_dist: bool,
    do_dist_topk: bool,
    do_occ: bool,
    do_occ_focal: bool,
    occ_guard_has_vp: bool,
    do_asl: bool,
    asl_visible_only: bool,
    asl_use_boundary_weight: bool,
    use_asl_margin: bool,
    sync_ddp_denoms: bool,
    is_soft_targets: bool,
    lightweight: bool,
    causal_frontier_ramp: bool = False,
    occ_void_absent_guard: bool = False,
) -> int:
    bits = 0
    for i, flag in enumerate((
        has_ign, has_occ, has_dist, has_gv_ov, has_sw_ov,
        lovasz_error_ordered, do_ohem, ohem_visible_only, enable_boundary, use_ohem_ls,
        do_tversky, do_bd_tversky, do_empty, do_joint_empty, use_emp_softcap,
        do_lovasz, do_dist, do_dist_topk, do_occ, do_occ_focal, occ_guard_has_vp,
        do_asl, asl_visible_only, asl_use_boundary_weight, use_asl_margin,
        sync_ddp_denoms, is_soft_targets, lightweight, causal_frontier_ramp, occ_void_absent_guard,
    )):
        if flag:
            bits |= 1 << i
    return bits


def _unpack_pc_flags(bits: int) -> tuple[bool, ...]:
    return tuple(bool((bits >> i) & 1) for i in range(30))


def _unpack_sbank(sbank: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tuple(sbank[i, 0] for i in range(35))

_G20D_CK_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}
_G20D_MAX_CK_ENTRIES: int = 2048
_G20D_LAUNCH_STATS: dict[str, int] = {"hits": 0, "misses": 0, "fallbacks": 0}

_G20D_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")

# `(num_warps, maxnreg)` per hot full-res kernel. `maxnreg` pins ptxas's register budget so it never trades
# 4-8 B local spills for an occupancy breakpoint (0/0 B verified on sm_103a under -O3 / -lineinfo / RA2).
_G20D_TUNE: dict[str, tuple[int, int | None]] = {
    # 128 regs x 256 thr -> 2 CTAs/SM (a 255-reg budget halved occupancy: pass2 +73%). The two heaviest
    # specializations (pass1: ASL+OHEM+distractor; pass2: distractor-topk+softcap) would spill at 128 under
    # -O3 / regAllocOptLevel=2, so their launch sites lift the budget to 255 (verified 0/0 B either way).
    "pass1": (8, 128),
    "pass2": (8, 128),
    "pixel_bwd": (16, None),  # 512 thr -> launch bound caps regs at 128 (ASL bwd 190 -> 157 us)
}


@dataclass(frozen=True)
class Gen20DLossConfig:
    """Configuration for Gen 20D `L0–L4` extensions on top of `VOSLossQ4`."""

    # L0 (P0 Hygiene)
    sync_ddp_denoms: bool = True
    occ_guard_has_vp: bool = True

    # L1 (Absent-Frame Pile-Up Cure)
    ohem_visible_only: bool = False
    empty_softcap_tau: float = 0.0  # <= 0 or inf => exact identity; > 0 (e.g. 3.5, 2.5) => tau*tanh(sp/tau)
    occ_focal_gamma_neg: float | None = None  # None => defaults to & tracks occ_focal_gamma

    # L2 (Fused In-Register Asymmetric Poly-Focal ASL + Poly-1)
    asl_focal_weight: float = 0.0
    asl_alpha: float = 0.25
    asl_gamma_pos: float = 2.0
    asl_gamma_neg: float = 2.0
    asl_margin_neg: float = 0.0
    asl_poly1_eps: float = 0.0
    asl_visible_only: bool = False
    asl_use_boundary_weight: bool = False

    # L3 (RF-DETR IA-BCE / VFL Mask-IoU Coupling on occ_logits)
    occ_mode: str = "focal_bce"  # {"focal_bce", "ia_bce", "vfl"}
    occ_ia_alpha: float = 0.25
    occ_ia_min: float = 0.25
    occ_vfl_floor: float = 0.3
    occ_vfl_alpha: float = 1.0
    occ_iou_eps: float = 1.0e-6

    # L4 (Region vs Boundary Tversky + Focal-Tversky + Uncertainty-Ordered Lovasz)
    boundary_tversky_alpha: float | None = None  # None => defaults to & tracks tversky_alpha
    boundary_tversky_beta: float | None = None  # None => defaults to & tracks tversky_beta
    tversky_gamma: float = 1.0
    boundary_tversky_gamma: float | None = None  # None => defaults to & tracks tversky_gamma
    lovasz_error_ordered: bool | None = None  # None => inherits base.lovasz_error_ordered
    scale_aux_empty_topk: bool = False  # True => scale empty_topk_pixels by (ha*wa)/(h*w) (min 4) on aux/s4
    causal_frontier_ramp: bool = False  # [Patch-P6C] Mean-1 causal ramp w_t = 0.55 + 0.90*(t-1)/max(1,T-2)
    occ_void_absent_guard: bool = False  # [CF-5] Unified partial-void absent guard: require valid_cnt >= HW-0.5 on gt_vis==0


def _scaled_empty_topk(base_k: int, sub_h: int, sub_w: int, full_h: int, full_w: int, *, enabled: bool) -> int:
    """Proportionally scale `empty_topk_pixels` for lower-resolution aux/s4 heads when enabled."""
    k = max(1, int(base_k))
    if not enabled:
        return k
    full_hw = max(1, int(full_h) * int(full_w))
    sub_hw = max(1, int(sub_h) * int(sub_w))
    if sub_hw >= full_hw:
        return k
    scaled = max(4, int(round(float(k) * float(sub_hw) / float(full_hw))))
    return min(k, min(sub_hw, scaled))


def clear_vos_q4_gen20d_caches() -> None:
    """Clear Gen 20D compiled-kernel cache and shared Q4 ephemeral scratch caches."""
    _G20D_CK_CACHE.clear()
    clear_vos_q4_caches()


def _normalize_softcap_tau(tau: float | None) -> float:
    """Convert `None`, `<= 0`, or non-finite `tau` to canonical `0.0` (exact identity on GPU)."""
    if tau is None:
        return 0.0
    v = float(tau)
    if (not math.isfinite(v)) or v <= 0.0:
        return 0.0
    return v


def _has_fake_tensor(*objs: Any) -> bool:
    """Guard against `#1891` (`FakeTensor(device='cuda:1', requires_grad=True)` entering `THPFunction_apply`)."""
    try:
        from torch._subclasses.fake_tensor import FakeTensor
    except Exception:
        return False
    for o in objs:
        if isinstance(o, FakeTensor):
            return True
    return False


def _resolve_ddp_group(group_name: str) -> Any:
    if not group_name:
        return None
    resolver = getattr(dist.distributed_c10d, "_resolve_process_group", None)
    if resolver is None:
        raise RuntimeError(
            f"Cannot resolve configured DDP process group {group_name!r}: "
            "torch.distributed.distributed_c10d._resolve_process_group is unavailable."
        )
    try:
        grp = resolver(group_name)
    except Exception as exc:
        raise RuntimeError(f"Failed to resolve configured DDP process group {group_name!r}") from exc
    if grp is None:
        raise RuntimeError(f"Configured DDP process group {group_name!r} resolved to None.")
    return grp


def _g20d_launch_fast(
    ck_key: tuple[Any, ...],
    jit_fn: Any,
    grid: tuple[int, int, int],
    args: tuple[Any, ...],
    constexprs_fn: Any,
    num_warps: int,
    stream: int,
    bypass: bool,
    maxnreg: int | None = None,
) -> None:
    """Isolated C-level launcher cache for Gen 20D Triton kernels (~1.5 us overhead on hit).

    `maxnreg` pins `.maxnreg` so ptxas never trades 4-8 B local spills for an occupancy breakpoint
    (verified `0/0 B` on `sm_103a` under `-O3`, `-lineinfo`, and `-lineinfo --regAllocOptLevel=2`).
    """
    launch_kw: dict[str, Any] = {"num_warps": num_warps}
    if maxnreg is not None:
        launch_kw["maxnreg"] = int(maxnreg)
    if not bypass:
        entry = _G20D_CK_CACHE.get(ck_key)
        if entry is not None:
            c_launch, fn_handle, coop, pdl, packed_meta, arg_ann, k_sig, tail_vals = entry
            gx, gy, gz = grid
            try:
                c_launch(
                    gx, gy, gz, stream, fn_handle, coop, pdl, packed_meta,
                    None, None, None, None, None, arg_ann, k_sig, args + tail_vals,
                )
                _G20D_LAUNCH_STATS["hits"] += 1
                return
            except Exception:
                _G20D_CK_CACHE.pop(ck_key, None)
                _G20D_LAUNCH_STATS["fallbacks"] += 1
                jit_fn[grid](*args, **constexprs_fn(), **launch_kw)
                return

        _G20D_LAUNCH_STATS["misses"] += 1
        constexprs = constexprs_fn()
        ck = jit_fn[grid](*args, **constexprs, **launch_kw)
        if (
            len(_G20D_CK_CACHE) < _G20D_MAX_CK_ENTRIES
            and ck is not None
            and hasattr(ck, "run")
            and hasattr(ck, "function")
            and hasattr(ck, "packed_metadata")
        ):
            runner = ck.run
            params = getattr(jit_fn, "params", None)
            arg_ann = getattr(runner, "arg_annotations", None)
            k_sig = getattr(runner, "kernel_signature", None)
            c_launch = getattr(runner, "launch", None)
            if (
                params is not None
                and arg_ann is not None
                and k_sig is not None
                and c_launch is not None
                and getattr(runner, "global_scratch_size", 0) == 0
                and getattr(runner, "profile_scratch_size", 0) == 0
                and (not getattr(runner, "gsan_enabled", False))
            ):
                tail_names = tuple(p.name for p in params[len(args) :])
                if all(n in constexprs for n in tail_names):
                    tail_vals = tuple(constexprs[n] for n in tail_names)
                    if len(args) + len(tail_vals) == len(arg_ann):
                        _G20D_CK_CACHE[ck_key] = (
                            c_launch,
                            ck.function,
                            bool(getattr(runner, "launch_cooperative_grid", False)),
                            bool(getattr(runner, "launch_pdl", False)),
                            ck.packed_metadata,
                            arg_ann,
                            k_sig,
                            tail_vals,
                        )
        return

    _G20D_LAUNCH_STATS["fallbacks"] += 1
    jit_fn[grid](*args, **constexprs_fn(), **launch_kw)


# ---------------------------------------------------------------------------
# Inline Triton Device Helpers (L1 Soft-Cap, L2 ASL+Poly1, L3 Occ, L4 Focal-Tversky)
# ---------------------------------------------------------------------------
@triton.jit
def _g20d_tanh_pos(u):
    """Fast accurate `tanh(u)` for `u >= 0`: 1 `ex2.approx` + 1 fast div (libdevice `tanhf` is a long polynomial).

    `(1 - e^{-2u}) / (1 + e^{-2u})` for `u >= 1/16` (cancellation-bounded rel err <~5e-7) and a 4-term odd Taylor
    series below (truncation <3e-13).
    """
    e2 = tl.exp(-2.0 * u)
    u2 = u * u
    small = u * (1.0 + u2 * (-1.0 / 3.0 + u2 * (2.0 / 15.0 + u2 * (-17.0 / 315.0))))
    return tl.where(u < 0.0625, small, (1.0 - e2) / (1.0 + e2))


@triton.jit
def _g20d_flog(x):
    """Fast natural log (`lg2.approx.f32 * ln2`, abs err ~1e-7 on [0.5, 3], zero libdevice/stack)."""
    return (
        tl.inline_asm_elementwise(
            "lg2.approx.f32 $0, $1;",
            "=f,f",
            [x.to(tl.float32)],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        * 0.6931471805599453
    )


@triton.jit
def _g20d_softcap_sp_val(x, tau, USE_SOFTCAP: tl.constexpr):
    """`tau * tanh(softplus(x) / tau)` when `tau` finite > 0; bit-exact `softplus(x)` otherwise."""
    sp = _q4_softplus(x)
    if not USE_SOFTCAP:
        return sp
    use_cap = (tau > 0.0) & (tau < 1.0e20)
    tau_safe = tl.where(use_cap, tau, 1.0)
    u = tl.where(use_cap, sp / tau_safe, 0.0)
    return tl.where(use_cap, tau_safe * _g20d_tanh_pos(u), sp)


@triton.jit
def _g20d_softcap_sp_grad(x, tau, USE_SOFTCAP: tl.constexpr):
    """Exact analytical `d/dx [tau * tanh(softplus(x)/tau)] = sech^2(u) * sigmoid(x)` (zero overflow!)."""
    sig = tl.sigmoid(x)
    if not USE_SOFTCAP:
        return sig
    use_cap = (tau > 0.0) & (tau < 1.0e20)
    tau_safe = tl.where(use_cap, tau, 1.0)
    sp = tl.where(use_cap, _q4_softplus(x), 0.0)
    u = sp / tau_safe
    e2 = tl.exp(-2.0 * u)
    denom = 1.0 + e2
    sech2 = (4.0 * e2) / (denom * denom)
    return tl.where(use_cap, sech2 * sig, sig)


@triton.jit
def _g20d_flog1p_nonneg(e):
    """Accurate `log(1 + e)` for `e >= 0`, preserving the small-positive FP32 tail (`e < 2^-23`)."""
    l1p_small = e * (1.0 + e * (-0.5 + e * (0.3333333432674408 + e * (-0.25 + 0.2 * e))))
    return tl.where(e < 0.0625, l1p_small, _g20d_flog(1.0 + e))


@triton.jit
def _g20d_joint_empty_val_and_grad(
    z,
    o,
    margin,
    tau,
    USE_SOFTCAP: tl.constexpr,
    NEED_VAL: tl.constexpr = True,
    NEED_DZ: tl.constexpr = True,
    NEED_DO: tl.constexpr = True,
):
    """Soft-capped `joint_empty` value + `(d/dz, d/do)` via smooth `-logsumexp(-z, -o, -z-o)`."""
    a = -z
    b = -o
    c = a + b
    m = tl.maximum(tl.maximum(a, b), c)
    ea = tl.exp(a - m)
    eb = tl.exp(b - m)
    ec = tl.exp(c - m)
    s = ea + eb + ec
    inv_s = 1.0 / s
    r_z = (ea + ec) * inv_s if NEED_DZ else 0.0
    r_o = (eb + ec) * inv_s if NEED_DO else 0.0
    xj = -(m + _g20d_flog(s)) + margin
    d_sp = tl.sigmoid(xj)
    if USE_SOFTCAP:
        e_j = tl.exp(-tl.abs(xj))
        sp_j = tl.maximum(xj, 0.0) + _g20d_flog1p_nonneg(e_j)
        use_cap = (tau > 0.0) & (tau < 1.0e20)
        tau_safe = tl.where(use_cap, tau, 1.0)
        u = tl.where(use_cap, sp_j / tau_safe, 0.0)
        val_j = tl.where(use_cap, tau_safe * _g20d_tanh_pos(u), sp_j) if NEED_VAL else sp_j
        e2 = tl.exp(-2.0 * u)
        denom = 1.0 + e2
        sech2 = (4.0 * e2) / (denom * denom)
        d_sp = tl.where(use_cap, sech2 * d_sp, d_sp)
    else:
        if NEED_VAL:
            e_j = tl.exp(-tl.abs(xj))
            val_j = tl.maximum(xj, 0.0) + _g20d_flog1p_nonneg(e_j)
        else:
            val_j = xj
    d_z = d_sp * r_z if NEED_DZ else d_sp
    d_o = d_sp * r_o if NEED_DO else d_sp
    return val_j, d_z, d_o


@triton.jit
def _g20d_sig_sp_shared(z):
    """Shared `(p, 1-p, softplus(-z) = -log p, softplus(z) = -log(1-p))` using Taylor + `lg2.approx` `log1p(e)`."""
    e = tl.exp(-tl.abs(z))
    u = 1.0 + e
    l1p_small = e * (1.0 + e * (-0.5 + e * (0.3333333432674408 + e * (-0.25 + 0.2 * e))))
    l1p = tl.where(e < 0.0625, l1p_small, _g20d_flog(u))
    r = 1.0 / u
    er = e * r
    pos = z >= 0.0
    p = tl.where(pos, r, er)
    q = tl.where(pos, er, r)
    sp_pos_z = tl.maximum(z, 0.0) + l1p
    sp_neg_z = tl.maximum(-z, 0.0) + l1p
    return p, q, sp_neg_z, sp_pos_z


@triton.jit
def _g20d_neg_log1m(pm):
    """Accurate `-log1p(-pm)` for `pm in [0, 1)` via Goldberg's trick (1 log + 1 div, no libdevice log1p).

    `u` is floored at 1e-30 so a sub-ulp margin (`0 < m < 6e-8`, `p -> 1.0`) stays finite (no `+inf` grad).
    """
    u = tl.maximum(1.0 - pm, 1.0e-30)
    um1 = u - 1.0
    return tl.where(um1 == 0.0, pm, -(tl.log(u) * ((-pm) / tl.where(um1 == 0.0, -1.0, um1))))


@triton.jit
def _g20d_asl_val(z, y, alpha, gp, gn, m_neg, eps1, USE_ASL_MARGIN: tl.constexpr):
    """Overflow-free Asymmetric Poly-Focal `ASL + Poly-1`:
    `-y*alpha*(1-p)^gp*log(p) - (1-y)*(1-alpha)*pm^gn*log(1-pm) + eps1*(1-pt)`, `pm=max(p-m_neg, 0)`.
    """
    p, q_pos, sp_neg_z, sp_pos_z = _g20d_sig_sp_shared(z)

    # Positive term: y * alpha * (1 - p)^gp * (-log p), using (1-p)^gp = exp(-gp * softplus(z))
    q_pow = tl.where(gp > 0.0, tl.exp(-gp * sp_pos_z), 1.0)
    loss_pos = y * alpha * q_pow * sp_neg_z

    # Negative term without margin: (1 - y) * (1 - alpha) * p^gn * (-log(1 - p))
    p_pow_0 = tl.where(gn > 0.0, tl.exp(-gn * sp_neg_z), 1.0)
    loss_neg_0 = (1.0 - y) * (1.0 - alpha) * p_pow_0 * sp_pos_z

    if USE_ASL_MARGIN:
        has_m = m_neg > 0.0
        m_c = tl.minimum(tl.maximum(m_neg, 0.0), 1.0 - 1.0e-6)
        pm_raw = p - m_c
        active = pm_raw > 0.0
        pm = tl.where(active, pm_raw, 0.5)
        pm_pow = tl.where(active, tl.where(gn > 0.0, tl.exp(gn * _g20d_flog(pm)), 1.0), 0.0)
        one_m_pm = tl.maximum(q_pos + m_c, 1.0e-30)
        neg_log1m = _g20d_neg_log1m(pm)
        loss_neg_m = tl.where(active, (1.0 - y) * (1.0 - alpha) * pm_pow * neg_log1m, 0.0)
        loss_neg = tl.where(has_m, loss_neg_m, loss_neg_0)
    else:
        loss_neg = loss_neg_0

    # Poly-1 term: eps1 * (1 - pt), where 1 - pt = y*(1-p) + (1-y)*p
    loss_poly = eps1 * (y * q_pos + (1.0 - y) * p)
    return loss_pos + loss_neg + loss_poly


@triton.jit
def _g20d_asl_grad(z, y, alpha, gp, gn, m_neg, eps1, USE_ASL_MARGIN: tl.constexpr):
    """Exact zero-singularity analytical `d/dz` of `_g20d_asl_val` (stable on `z in [-80, +80]` & `p == m_neg`)."""
    p, q_pos, sp_neg_z, sp_pos_z = _g20d_sig_sp_shared(z)

    # Positive derivative: -y * alpha * (1-p)^gp * ((1-p) + gp * p * (-log p))
    q_pow = tl.where(gp > 0.0, tl.exp(-gp * sp_pos_z), 1.0)
    p_sp = tl.where(p > 1.0e-30, p * sp_neg_z, 0.0)
    d_pos = -y * alpha * q_pow * (q_pos + gp * p_sp)

    # Negative derivative without margin: (1-y)*(1-alpha)*p^gn * (p + gn*(1-p)*(-log(1-p)))
    p_pow_0 = tl.where(gn > 0.0, tl.exp(-gn * sp_neg_z), 1.0)
    q_sp = tl.where(q_pos > 1.0e-30, q_pos * sp_pos_z, 0.0)
    d_neg_0 = (1.0 - y) * (1.0 - alpha) * p_pow_0 * (p + gn * q_sp)

    if USE_ASL_MARGIN:
        has_m = m_neg > 0.0
        m_c = tl.minimum(tl.maximum(m_neg, 0.0), 1.0 - 1.0e-6)
        pm_raw = p - m_c
        active = pm_raw > 0.0
        pm = tl.where(active, pm_raw, 0.5)
        pm_pow = tl.where(active, tl.where(gn > 0.0, tl.exp(gn * _g20d_flog(pm)), 1.0), 0.0)
        one_m_pm = tl.maximum(q_pos + m_c, 1.0e-30)
        neg_log1m = _g20d_neg_log1m(pm)
        # Exact smooth ratio (-log(1 - pm)) / pm with 3rd-order Taylor for pm <= 1e-4 -> ZERO 0/0!
        ratio = tl.where(pm > 1.0e-4, neg_log1m / pm, 1.0 + pm * (0.5 + pm * (1.0 / 3.0)))
        d_neg_m = tl.where(
            active,
            (1.0 - y) * (1.0 - alpha) * (p * q_pos) * pm_pow * ((1.0 / one_m_pm) + gn * ratio),
            0.0,
        )
        d_neg = tl.where(has_m, d_neg_m, d_neg_0)
    else:
        d_neg = d_neg_0

    # Poly-1 derivative: eps1 * (1 - 2y) * p * (1 - p)
    d_poly = eps1 * (1.0 - 2.0 * y) * (p * q_pos)
    return d_pos + d_neg + d_poly


@triton.jit
def _g20d_occ_val_and_grad(
    o_f,
    gv,
    iou_f,
    occ_pw,
    occ_fg_pos,
    occ_fg_neg,
    ia_alpha,
    ia_min,
    vfl_floor,
    vfl_alpha,
    OCC_MODE_ID: tl.constexpr,
    DO_OCC_FOCAL: tl.constexpr,
):
    """Per-frame `occ` loss + exact `d/do` for `focal_bce` (0), RF-DETR `ia_bce` (1), and `vfl` (2)."""
    po = tl.sigmoid(o_f)
    if OCC_MODE_ID == 0:
        bce_o = _q4_bce_pw(o_f, gv, occ_pw)
        d_bce = _q4_bce_pw_grad(po, gv, occ_pw)
        if DO_OCC_FOCAL:
            g_eff = gv * occ_fg_pos + (1.0 - gv) * occ_fg_neg
            pt = po * gv + (1.0 - po) * (1.0 - gv)
            qt = tl.maximum(1.0 - pt, 0.0)
            q_pow = tl.where(
                g_eff > 0.0,
                tl.where(qt > 0.0, tl.exp(g_eff * tl.log(tl.maximum(qt, 1.0e-30))), 0.0),
                1.0,
            )
            pt_bce = tl.where(pt > 1.0e-30, pt * bce_o, 0.0)
            return q_pow * bce_o, q_pow * (d_bce + g_eff * (1.0 - 2.0 * gv) * pt_bce)
        return bce_o, d_bce

    q_o = tl.sigmoid(-o_f)
    sp_o = _q4_softplus(o_f)
    p_pow = tl.where(occ_fg_neg > 0.0, tl.exp(-occ_fg_neg * _q4_softplus(-o_f)), 1.0)
    q_sp = tl.where(q_o > 1.0e-30, q_o * sp_o, 0.0)

    if OCC_MODE_ID == 1:
        # RF-DETR IA-BCE: positive soft target t_occ = clamp(p_occ.detach()^alpha * iou^(1-alpha), ia_min, 1)
        t_raw = tl.where(
            (po > 0.0) & (iou_f > 0.0),
            tl.exp(
                ia_alpha * tl.log(tl.maximum(po, 1.0e-30))
                + (1.0 - ia_alpha) * tl.log(tl.maximum(iou_f, 1.0e-30))
            ),
            tl.where(ia_alpha <= 0.0, iou_f, tl.where(ia_alpha >= 1.0, po, 0.0)),
        )
        t_occ = tl.minimum(tl.maximum(t_raw, ia_min), 1.0)
        val_pos = occ_pw * _q4_bce_pw(o_f, t_occ, 1.0)
        grad_pos = occ_pw * (po - t_occ)
        val_neg = p_pow * sp_o
        grad_neg = p_pow * (po + occ_fg_neg * q_sp)
        return gv * val_pos + (1.0 - gv) * val_neg, gv * grad_pos + (1.0 - gv) * grad_neg

    # OCC_MODE_ID == 2: Varifocal Loss (VFL): pos q = clamp(floor + (1-floor)*iou, floor, 1)
    q_vfl = tl.minimum(tl.maximum(vfl_floor + (1.0 - vfl_floor) * iou_f, vfl_floor), 1.0)
    val_pos = occ_pw * q_vfl * _q4_bce_pw(o_f, q_vfl, 1.0)
    grad_pos = occ_pw * q_vfl * (po - q_vfl)
    val_neg = vfl_alpha * p_pow * sp_o
    grad_neg = vfl_alpha * p_pow * (po + occ_fg_neg * q_sp)
    return gv * val_pos + (1.0 - gv) * val_neg, gv * grad_pos + (1.0 - gv) * grad_neg


@triton.jit
def _g20d_focal_tversky(tp, fp, fn, tv_a, tv_b, d_eps, tv_g):
    """Return `(f_ft, ft_mult, num, den)` with matched value/derivative smoothing for `0 < tv_g < 1`."""
    num = tp + d_eps
    den = tp + tv_a * fp + tv_b * fn + d_eps
    ell_raw = 1.0 - num / den
    ell = tl.maximum(ell_raw, 0.0)
    is_id = tv_g == 1.0
    is_sub = tv_g < 1.0
    ell_s = tl.where(is_sub, ell + 1.0e-6, tl.maximum(ell, 1.0e-30))
    eps_pow = tl.where(is_sub, tl.exp(tv_g * tl.log(1.0e-6)), 0.0)
    val = tl.where(
        is_id,
        ell_raw,
        tl.where(ell > 0.0, tl.exp(tv_g * tl.log(ell_s)) - eps_pow, 0.0),
    )
    mult = tl.where(
        is_id,
        1.0,
        tl.where(ell > 0.0, tv_g * tl.exp((tv_g - 1.0) * tl.log(ell_s)), 0.0),
    )
    return val, mult, num, den


@triton.jit
def _g20d_pre_fg_tile_kernel(
    targets_ptr,
    ign_ptr,
    vf_ptr,
    tile_fg_ptr,
    H,
    W,
    T_sub,
    N_TILES,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    HAS_IGN: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    """NaN-safe tile foreground counter (masks ignored/invalid pixels before reading targets)."""
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    ib = (oh < H)[:, None] & (ow < W)[None, :]
    vf_f = tl.load(vf_ptr + pf)
    if HAS_IGN:
        ign_raw = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=ib,
            other=1.0,
        ).to(tl.float32)
        ign_c = tl.where(ign_raw == ign_raw, tl.minimum(tl.maximum(ign_raw, 0.0), 1.0), 1.0)
        pv = tl.where(ib, (1.0 - ign_c) * vf_f, 0.0)
        pix_active = ib & (pv > 0.0)
    else:
        pix_active = ib & (vf_f > 0.0)
        pv = tl.where(pix_active, 1.0, 0.0)
    y = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + oh[:, None] * stride_th + ow[None, :] * stride_tw,
        mask=pix_active,
        other=0.0,
    ).to(tl.float32)
    fg_s = tl.sum(tl.where(pix_active, y * pv, 0.0))
    tid = py * tl.num_programs(0) + px
    tl.store(tile_fg_ptr + pf * N_TILES + tid, fg_s)


# ---------------------------------------------------------------------------
# Kernel Family 1: Gen 20D Main Pixel Core (`L0–L4`, 0 Extra HBM Passes!)
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["lov_seed_i"])
def _g20d_pass1_stats_hist_kernel(
    logits_ptr,
    targets_ptr,
    ign_ptr,
    vf_ptr,
    band_u8_ptr,
    dist_clean_u8_ptr,
    dist_raw_ptr,
    gt_vis_in_ptr,
    tile_stats_ptr,    # [N_frames, N_TILES, 16] fp32 (0..13 Q4, 14=asl_num, 15=asl_den)
    hist1_all_ptr,     # [4 or 5, N_frames, 1024] int32 packed
    ohem_w_ptr,
    pos_w_ptr,
    bd_w_ptr,
    ls_ptr,
    lov_seed_ptr,
    dist_margin_ptr,
    dist_gamma_ptr,
    asl_alpha_ptr,
    asl_gp_ptr,
    asl_gn_ptr,
    asl_m_ptr,
    asl_eps1_ptr,
    lov_seed_i,
    H,
    W,
    T_sub,
    N_frames,
    N_TILES,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    stride_db,
    stride_dt,
    stride_dh,
    stride_dw,
    HAS_IGN: tl.constexpr,
    HAS_BAND: tl.constexpr,
    DO_OHEM: tl.constexpr,
    NEED_OHEM_BAND: tl.constexpr,
    NEED_BD_TVERSKY: tl.constexpr,
    IS_SOFT_TARGETS: tl.constexpr,
    USE_LABEL_SMOOTH: tl.constexpr,
    NEED_OHEM_HIST: tl.constexpr,
    NEED_Z_HIST: tl.constexpr,
    NEED_LOV_HIST: tl.constexpr,
    LOV_ERROR_ORDERED: tl.constexpr,
    DO_DIST: tl.constexpr,
    DO_DIST_TOPK: tl.constexpr,
    DIST_R0: tl.constexpr,
    DO_ASL: tl.constexpr,
    NEED_ASL_BAND: tl.constexpr,
    USE_ASL_MARGIN: tl.constexpr,
    USE_INT_SEED: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)

    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    ib = (oh < H)[:, None] & (ow < W)[None, :]
    flat_idx = oh[:, None] * W + ow[None, :]

    vf_f = tl.load(vf_ptr + pf)
    if HAS_IGN:
        ign_raw = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=ib,
            other=1.0,
        ).to(tl.float32)
        ign_c = tl.where(ign_raw == ign_raw, tl.minimum(tl.maximum(ign_raw, 0.0), 1.0), 1.0)
        pv = tl.where(ib, 1.0 - ign_c, 0.0) * vf_f
        pv_eff = tl.where(ib & (pv > 0.0), pv, 0.0)
    else:
        pv_eff = tl.where(ib & (vf_f > 0.0), 1.0, 0.0)

    z_raw = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + oh[:, None] * stride_lh + ow[None, :] * stride_lw,
        mask=ib,
        other=0.0,
    ).to(tl.float32)
    y_raw = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + oh[:, None] * stride_th + ow[None, :] * stride_tw,
        mask=ib,
        other=0.0,
    ).to(tl.float32)
    z = tl.where(pv_eff > 0.0, z_raw, 0.0)
    y = tl.where(pv_eff > 0.0, y_raw, 0.0)

    if HAS_BAND:
        band = tl.load(band_u8_ptr + pf * (H * W) + flat_idx, mask=ib, other=0).to(tl.float32) * (1.0 / 255.0)
    else:
        band = tl.zeros((BH, BW), dtype=tl.float32)

    p = tl.sigmoid(z)
    tid = py * tl.num_programs(0) + px
    ts = tile_stats_ptr + (pf * N_TILES + tid) * 16

    if HAS_IGN:
        p_m = tl.where(pv_eff > 0.0, p * pv_eff, 0.0)
        t_m = tl.where(pv_eff > 0.0, y * pv_eff, 0.0)
        tl.store(ts + 0, tl.sum(t_m))
        tl.store(ts + 1, tl.sum(pv_eff))
        tl.store(ts + 2, tl.sum(tl.where(pv_eff > 0.0, p_m * t_m, 0.0)))
        tl.store(ts + 3, tl.sum(tl.where(pv_eff > 0.0, p_m * (1.0 - y), 0.0)))
        tl.store(ts + 4, tl.sum(tl.where(pv_eff > 0.0, (1.0 - p) * t_m, 0.0)))
    else:
        tl.store(ts + 0, tl.sum(tl.where(pv_eff > 0.0, y, 0.0)))
        tl.store(ts + 1, tl.sum(pv_eff))
        tl.store(ts + 2, tl.sum(tl.where(pv_eff > 0.0, p * y, 0.0)))
        tl.store(ts + 3, tl.sum(tl.where(pv_eff > 0.0, p * (1.0 - y), 0.0)))
        tl.store(ts + 4, tl.sum(tl.where(pv_eff > 0.0, (1.0 - p) * y, 0.0)))

    if NEED_BD_TVERSKY:
        bw_m = tl.where(pv_eff > 0.0, band * pv_eff, 0.0)
        p_b = tl.where(pv_eff > 0.0, p * bw_m, 0.0)
        t_b = tl.where(pv_eff > 0.0, y * bw_m, 0.0)
        tl.store(ts + 5, tl.sum(tl.where(pv_eff > 0.0, p_b * y, 0.0)))
        tl.store(ts + 6, tl.sum(tl.where(pv_eff > 0.0, p_b * (1.0 - y), 0.0)))
        tl.store(ts + 7, tl.sum(tl.where(pv_eff > 0.0, (1.0 - p) * t_b, 0.0)))
    else:
        tl.store(ts + 5, 0.0)
        tl.store(ts + 6, 0.0)
        tl.store(ts + 7, 0.0)

    bins = tl.arange(0, _NBINS_C)
    N_ELEM: tl.constexpr = BH * BW
    plane_stride = N_frames * _NBINS_C

    if DO_OHEM:
        ohem_active = tl.load(ohem_w_ptr) > 0.0
        if ohem_active:
            if USE_LABEL_SMOOTH:
                ls = tl.load(ls_ptr)
                gv = tl.load(gt_vis_in_ptr + pf)
                t_bce = tl.where(gv > 0.5, y * (1.0 - ls) + 0.5 * ls, y)
            else:
                t_bce = y
            pos_w = tl.load(pos_w_ptr)
            bce = _q4_bce_pw(z, t_bce, pos_w)
            if NEED_OHEM_BAND:
                bd_w = tl.load(bd_w_ptr)
                pix_w = tl.where(pv_eff > 0.0, (1.0 + bd_w * band) * pv_eff, 0.0)
            else:
                pix_w = pv_eff
            score_ohem = tl.where(pv_eff > 0.0, bce * pix_w, 0.0)
            tl.store(ts + 8, tl.sum(score_ohem))
            tl.store(ts + 9, tl.sum(pix_w))
            if NEED_OHEM_HIST:
                score_ok = (pv_eff > 0.5) & (score_ohem == score_ohem) & (score_ohem < 3.0e38)
                u_o = _q4_nonneg_f2u32(tl.where(score_ok, score_ohem, 0.0))
                b1_o = tl.minimum((u_o >> 21).to(tl.int32), _NBINS_C - 1)
                pk_o = tl.reshape(b1_o | tl.where(score_ok, 1024, 0), (N_ELEM,))
                h_o = tl.histogram(pk_o & 1023, _NBINS_C, mask=(pk_o & 1024) != 0)
                tl.atomic_add(hist1_all_ptr + pf * _NBINS_C + bins, h_o, mask=h_o > 0)
        else:
            tl.store(ts + 8, 0.0)
            tl.store(ts + 9, 0.0)
    else:
        tl.store(ts + 8, 0.0)
        tl.store(ts + 9, 0.0)

    if DO_ASL:
        a_al = tl.load(asl_alpha_ptr)
        a_gp = tl.load(asl_gp_ptr)
        a_gn = tl.load(asl_gn_ptr)
        a_m = tl.load(asl_m_ptr)
        a_e1 = tl.load(asl_eps1_ptr)
        asl_v = _g20d_asl_val(z, y, a_al, a_gp, a_gn, a_m, a_e1, USE_ASL_MARGIN=USE_ASL_MARGIN)
        if NEED_ASL_BAND:
            bd_w_a = tl.load(bd_w_ptr)
            pw_asl = tl.where(pv_eff > 0.0, (1.0 + bd_w_a * band) * pv_eff, 0.0)
        else:
            pw_asl = pv_eff
        tl.store(ts + 14, tl.sum(tl.where(pv_eff > 0.0, asl_v * pw_asl, 0.0)))
        tl.store(ts + 15, tl.sum(pw_asl))
    else:
        tl.store(ts + 14, 0.0)
        tl.store(ts + 15, 0.0)

    if DO_DIST:
        if DIST_R0:
            sv = tl.load(
                dist_raw_ptr + b * stride_db + t * stride_dt + oh[:, None] * stride_dh + ow[None, :] * stride_dw,
                mask=ib,
                other=0.0,
            ).to(tl.float32)
            dc = tl.where((pv_eff > 0.0) & (sv > 0.5) & (y <= 0.5), pv_eff, 0.0)
        else:
            dc_u8 = tl.load(dist_clean_u8_ptr + pf * (H * W) + flat_idx, mask=ib, other=0)
            dc = tl.where((pv_eff > 0.0) & (dc_u8 != 0), pv_eff, 0.0)
        dist_m = tl.load(dist_margin_ptr)
        dist_g = tl.load(dist_gamma_ptr)
        p_g = tl.where(dist_g > 0.0, tl.exp(-dist_g * _q4_softplus(-z)), 1.0)
        ell_d = p_g * _q4_softplus(z + dist_m)
        tl.store(ts + 12, tl.sum(dc))
        tl.store(ts + 13, tl.sum(tl.where(dc > 0.0, dc * ell_d, 0.0)))
        if DO_DIST_TOPK:
            dist_ok = (dc > 0.5) & (ell_d == ell_d) & (ell_d < 3.0e38)
            if tl.sum(dist_ok.to(tl.int32)) > 0:
                u_d = _q4_nonneg_f2u32(tl.where(dist_ok, ell_d, 0.0))
                b1_d = tl.minimum((u_d >> 21).to(tl.int32), _NBINS_C - 1)
                pk_d = tl.reshape(b1_d | tl.where(dist_ok, 1024, 0), (N_ELEM,))
                h_d = tl.histogram(pk_d & 1023, _NBINS_C, mask=(pk_d & 1024) != 0)
                tl.atomic_add(hist1_all_ptr + 4 * plane_stride + pf * _NBINS_C + bins, h_d, mask=h_d > 0)
    else:
        tl.store(ts + 12, 0.0)
        tl.store(ts + 13, 0.0)

    if NEED_Z_HIST:
        z_ok = (pv_eff > 0.5) & (z == z)
        z_m = tl.where(z_ok, z, -1.0e4)
        b1_z = tl.minimum((_q4_f2mono(z_m) >> 22).to(tl.int32), _NBINS_C - 1)
        pk_z = tl.reshape(b1_z | tl.where(ib, 1024, 0), (N_ELEM,))
        h_z = tl.histogram(pk_z & 1023, _NBINS_C, mask=(pk_z & 1024) != 0)
        tl.atomic_add(hist1_all_ptr + plane_stride + pf * _NBINS_C + bins, h_z, mask=h_z > 0)

    if NEED_LOV_HIST:
        lov_seed = lov_seed_i.to(tl.int32) if USE_INT_SEED else tl.load(lov_seed_ptr).to(tl.int32)
        u_rng = tl.rand(lov_seed + pf * 1315423911, flat_idx)
        y_lov = (y > 0.0) if IS_SOFT_TARGETS else (y > 0.5)
        z_ok_l = z == z
        is_fg = (pv_eff > 0.5) & z_ok_l & y_lov
        is_bg = (pv_eff > 0.5) & z_ok_l & (~y_lov)
        n_fg = tl.sum(is_fg.to(tl.int32))
        n_bg = tl.sum(is_bg.to(tl.int32))
        tl.store(ts + 10, n_fg.to(tl.float32))
        tl.store(ts + 11, n_bg.to(tl.float32))

        z_safe = tl.where(z_ok_l, z, 0.0)
        if LOV_ERROR_ORDERED:
            s_fg = -z_safe + 0.25 * u_rng
            s_bg = z_safe + 0.25 * u_rng
        else:
            s_fg = -tl.abs(z_safe) + 0.25 * u_rng
            s_bg = -tl.abs(z_safe) + 0.25 * u_rng

        if n_fg > 0:
            b_fg = _q4_logit_to_bin1024(s_fg)
            pk_fg = tl.reshape(b_fg | tl.where(is_fg, 1024, 0), (N_ELEM,))
            h_fg = tl.histogram(pk_fg & 1023, _NBINS_C, mask=(pk_fg & 1024) != 0)
            tl.atomic_add(hist1_all_ptr + 2 * plane_stride + pf * _NBINS_C + bins, h_fg, mask=h_fg > 0)
        if n_bg > 0:
            b_bg = _q4_logit_to_bin1024(s_bg)
            pk_bg = tl.reshape(b_bg | tl.where(is_bg, 1024, 0), (N_ELEM,))
            h_bg = tl.histogram(pk_bg & 1023, _NBINS_C, mask=(pk_bg & 1024) != 0)
            tl.atomic_add(hist1_all_ptr + 3 * plane_stride + pf * _NBINS_C + bins, h_bg, mask=h_bg > 0)
    else:
        tl.store(ts + 10, 0.0)
        tl.store(ts + 11, 0.0)


@triton.jit
def _g20d_resolve_l1_kernel(
    tile_stats_ptr,
    meta_ptr,
    imeta_ptr,
    gt_vis_out_ptr,
    scale_w_out_ptr,
    hist1_all_ptr,
    vf_ptr,
    sw_ptr,
    gt_vis_ov_ptr,
    scale_w_ov_ptr,
    ohem_w_ptr,
    ohem_top_frac_ptr,
    scale_beta_ptr,
    scale_ref_ptr,
    scale_min_ptr,
    scale_max_ptr,
    dist_topk_k_ptr,
    dist_topk_blend_ptr,
    dist_min_px_ptr,
    HW,
    T_sub,
    N_frames,
    N_TILES,
    ohem_min_pixels,
    k_emp,
    lov_n_pts,
    HAS_IGN: tl.constexpr,
    HAS_GT_VIS_OV: tl.constexpr,
    HAS_SCALE_W_OV: tl.constexpr,
    GUARD_OCC_HAS_VP: tl.constexpr,
    DO_OCC: tl.constexpr,
    OHEM_VIS_ONLY: tl.constexpr,
    LIGHTWEIGHT: tl.constexpr,
    DO_OHEM: tl.constexpr,
    DO_ASL: tl.constexpr,
    DO_Z: tl.constexpr,
    DO_LOVASZ: tl.constexpr,
    DO_DIST: tl.constexpr,
    DO_DIST_TOPK: tl.constexpr,
    BLOCK_T: tl.constexpr,
    CAUSAL_FRONTIER_RAMP: tl.constexpr = False,
    OCC_VOID_ABSENT_GUARD: tl.constexpr = False,
):
    f = tl.program_id(0)
    b = f // T_sub
    m_base = meta_ptr + f * _META_F32_COLS_C
    i_base = imeta_ptr + f * _META_I32_COLS_C

    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    s4 = 0.0
    s5 = 0.0
    s6 = 0.0
    s7 = 0.0
    s8 = 0.0
    s9 = 0.0
    s10 = 0.0
    s11 = 0.0
    s12 = 0.0
    s13 = 0.0
    s14 = 0.0
    s15 = 0.0
    t_row = tile_stats_ptr + f * N_TILES * 16
    for start in range(0, N_TILES, BLOCK_T):
        offs = start + tl.arange(0, BLOCK_T)
        m = offs < N_TILES
        p = t_row + offs * 16
        s0 += tl.sum(tl.load(p + 0, mask=m, other=0.0))
        s1 += tl.sum(tl.load(p + 1, mask=m, other=0.0))
        s2 += tl.sum(tl.load(p + 2, mask=m, other=0.0))
        s3 += tl.sum(tl.load(p + 3, mask=m, other=0.0))
        s4 += tl.sum(tl.load(p + 4, mask=m, other=0.0))
        s5 += tl.sum(tl.load(p + 5, mask=m, other=0.0))
        s6 += tl.sum(tl.load(p + 6, mask=m, other=0.0))
        s7 += tl.sum(tl.load(p + 7, mask=m, other=0.0))
        if DO_OHEM:
            s8 += tl.sum(tl.load(p + 8, mask=m, other=0.0))
            s9 += tl.sum(tl.load(p + 9, mask=m, other=0.0))
        if DO_LOVASZ:
            s10 += tl.sum(tl.load(p + 10, mask=m, other=0.0))
            s11 += tl.sum(tl.load(p + 11, mask=m, other=0.0))
        if DO_DIST:
            s12 += tl.sum(tl.load(p + 12, mask=m, other=0.0))
            s13 += tl.sum(tl.load(p + 13, mask=m, other=0.0))
        if DO_ASL:
            s14 += tl.sum(tl.load(p + 14, mask=m, other=0.0))
            s15 += tl.sum(tl.load(p + 15, mask=m, other=0.0))

    tl.store(m_base + 0, s0)
    tl.store(m_base + 1, s1)
    tl.store(m_base + 2, s2)
    tl.store(m_base + 3, s3)
    tl.store(m_base + 4, s4)
    tl.store(m_base + 5, s5)
    tl.store(m_base + 6, s6)
    tl.store(m_base + 7, s7)
    tl.store(m_base + 8, s8)
    tl.store(m_base + 9, s9)
    tl.store(m_base + 10, s10)
    tl.store(m_base + 11, s11)
    tl.store(m_base + 18, s12)
    tl.store(m_base + 19, s13)
    tl.store(m_base + 34, s14)
    tl.store(m_base + 35, tl.maximum(s15, 1.0))

    vf_f = tl.load(vf_ptr + f)
    sw_b = tl.load(sw_ptr + b)
    hw_f = HW.to(tl.float32)
    if HAS_IGN:
        valid_cnt = s1
        has_vp = tl.where(valid_cnt > 0.0, 1.0, 0.0) * vf_f
        has_no_void = tl.where(valid_cnt >= (hw_f - 0.5) * vf_f, 1.0, 0.0) * vf_f
    else:
        valid_cnt = hw_f
        has_vp = vf_f
        has_no_void = vf_f

    if HAS_GT_VIS_OV:
        gt_vis = tl.load(gt_vis_ov_ptr + f)
    else:
        gt_vis = tl.where(s0 > 0.5, 1.0, 0.0)

    if HAS_SCALE_W_OV:
        scale_w = tl.load(scale_w_ov_ptr + f)
    else:
        s_beta = tl.load(scale_beta_ptr)
        if s_beta > 0.0:
            s_ref = tl.load(scale_ref_ptr)
            s_min = tl.load(scale_min_ptr)
            s_max = tl.load(scale_max_ptr)
            area_frac = tl.maximum(s0 / tl.maximum(valid_cnt, 1.0), s_min)
            sw_raw = tl.exp(s_beta * tl.log(s_ref / area_frac))
            scale_w = tl.minimum(tl.maximum(sw_raw, 1.0), s_max)
        else:
            scale_w = 1.0

    if CAUSAL_FRONTIER_RAMP:
        # [Patch-P6C] Mean-1 causal frontier ramp `w_t = 0.55 + 0.90 * (t - 1) / max(1, T - 2)` (t_loc = t - 1).
        t_loc = f - b * T_sub
        ramp_w = tl.where(
            T_sub > 1,
            0.55 + 0.90 * (t_loc.to(tl.float32) / tl.maximum(1, T_sub - 1).to(tl.float32)),
            1.0,
        )
    else:
        ramp_w = 1.0
    fw = has_vp * sw_b * ramp_w
    vis_fw = fw * gt_vis * scale_w
    # [CF-5] Unified partial-void absent guard: when OCC_VOID_ABSENT_GUARD is enabled, an absent
    # frame (gt_vis == 0) with any void/ignored pixel has unknown absence and contributes 0 to
    # empty_max_logit, joint_empty, and occ_head losses (matching pre_mem_vis & self_kd).
    fw_abs = (has_no_void * sw_b * ramp_w) if OCC_VOID_ABSENT_GUARD else fw
    emp_fw = fw_abs * (1.0 - gt_vis)
    # L0: has_vp guard fixes 100%-void_255 frame occ_head leak; absent occ_logits contributes 0.0 to DDP slot!
    fw_occ_vis = fw if GUARD_OCC_HAS_VP else (vf_f * sw_b * ramp_w)
    fw_occ_eff = tl.where(gt_vis > 0.5, fw_occ_vis, fw_abs) if OCC_VOID_ABSENT_GUARD else fw_occ_vis
    fw_occ = fw_occ_eff if DO_OCC else 0.0

    tl.store(m_base + 12, gt_vis)
    tl.store(m_base + 13, scale_w)
    tl.store(gt_vis_out_ptr + f, gt_vis)
    tl.store(scale_w_out_ptr + f, scale_w)
    tl.store(m_base + 14, has_vp)
    tl.store(m_base + 15, fw)
    tl.store(m_base + 16, vis_fw)
    tl.store(m_base + 17, emp_fw)
    tl.store(m_base + 23, fw_occ)

    bins = tl.arange(0, _NBINS_C)
    rev_bins = (_NBINS_C - 1) - bins
    plane_stride = N_frames * _NBINS_C

    # OHEM L1 (L1a: gated by vis_fw if OHEM_VIS_ONLY; L2: skipped when ohem_weight == 0!)
    if DO_OHEM and (not LIGHTWEIGHT):
        ohem_active = tl.load(ohem_w_ptr) > 0.0
        ohem_frac = tl.load(ohem_top_frac_ptr)
        k_raw = tl.floor(HW.to(tl.float32) * ohem_frac + 0.5).to(tl.int32)
        k_ohem = tl.minimum(HW, tl.maximum(ohem_min_pixels, k_raw))
        ohem_fw = vis_fw if OHEM_VIS_ONLY else fw
        if ohem_active & (ohem_fw > 0.0):
            h_o = tl.load(hist1_all_ptr + f * _NBINS_C + rev_bins)
            tot_o = tl.sum(h_o)
            use_ohem_topk = (k_ohem < HW) & (ohem_frac < 1.0) & (tot_o > k_ohem)
        else:
            h_o = tl.zeros((_NBINS_C,), dtype=tl.int32)
            use_ohem_topk = False
        if use_ohem_topk:
            cs = tl.cumsum(h_o, axis=0)
            best_rev = tl.minimum(tl.min(tl.where(cs >= k_ohem, bins, _NBINS_C), axis=0), _NBINS_C - 1)
            b1_o = (_NBINS_C - 1) - best_rev
            above_o = tl.sum(tl.where(bins < best_rev, h_o, 0))
            krem_o = tl.maximum(k_ohem - above_o, 0)
            tl.store(i_base + 0, b1_o)
            tl.store(i_base + 1, krem_o)
            tl.store(i_base + 2, 1)
            tl.store(i_base + 12, k_ohem)
        else:
            tl.store(i_base + 0, 0)
            tl.store(i_base + 1, 0)
            tl.store(i_base + 2, 0)
            tl.store(i_base + 12, k_ohem)
    else:
        tl.store(i_base + 0, 0)
        tl.store(i_base + 1, 0)
        tl.store(i_base + 2, 0)
        tl.store(i_base + 12, HW)

    # Empty / Joint-Empty L1 (strictly skipped on visible frames)
    if DO_Z:
        k_emp_eff = tl.minimum(tl.maximum(k_emp, 1), HW)
        tl.store(i_base + 13, k_emp_eff)
        tl.store(m_base + 30, k_emp_eff.to(tl.float32))
        if emp_fw > 0.0:
            if k_emp_eff >= HW:
                tl.store(i_base + 4, 0)
                tl.store(i_base + 5, 0)
                tl.store(i_base + 6, 1)
            else:
                h_z = tl.load(hist1_all_ptr + plane_stride + f * _NBINS_C + rev_bins)
                cs_z = tl.cumsum(h_z, axis=0)
                best_rz = tl.minimum(tl.min(tl.where(cs_z >= k_emp_eff, bins, _NBINS_C), axis=0), _NBINS_C - 1)
                b1_z = (_NBINS_C - 1) - best_rz
                above_z = tl.sum(tl.where(bins < best_rz, h_z, 0))
                krem_z = tl.maximum(k_emp_eff - above_z, 0)
                tl.store(i_base + 4, b1_z)
                tl.store(i_base + 5, krem_z)
                tl.store(i_base + 6, 2)
        else:
            tl.store(i_base + 4, 0)
            tl.store(i_base + 5, 0)
            tl.store(i_base + 6, 0)
    else:
        tl.store(i_base + 4, 0)
        tl.store(i_base + 5, 0)
        tl.store(i_base + 6, 0)
        tl.store(i_base + 13, 1)
        tl.store(m_base + 30, 1.0)

    # Lovasz L1 (strictly skipped on absent frames)
    tl.store(i_base + 11, 0)
    if DO_LOVASZ and (not LIGHTWEIGHT):
        if vis_fw > 0.0:
            k_tot = tl.minimum(lov_n_pts, HW)
            if k_tot >= HW:
                tl.store(i_base + 8, 1)
                tl.store(i_base + 9, -1)
                tl.store(i_base + 10, -1)
                tl.store(m_base + 28, 0.0)
                tl.store(m_base + 29, 0.0)
            else:
                k_fg = tl.maximum(1, k_tot // 4)
                k_bg = tl.maximum(1, k_tot // 2)
                tot_fg = s10.to(tl.int32)
                tot_bg = s11.to(tl.int32)
                take_fg = tl.minimum(tot_fg, k_fg)
                k_bg_eff = tl.minimum(tot_bg, k_bg + (k_fg - take_fg))
                k_fg_eff = tl.minimum(tot_fg, k_fg + tl.maximum(k_bg - tot_bg, 0))

                if tot_fg <= k_fg_eff:
                    b1_fg = -1
                    u_th_fg = 0.0
                else:
                    h_fg = tl.load(hist1_all_ptr + 2 * plane_stride + f * _NBINS_C + rev_bins)
                    cs_fg = tl.cumsum(h_fg, axis=0)
                    br_fg = tl.minimum(tl.min(tl.where(cs_fg >= k_fg_eff, bins, _NBINS_C), axis=0), _NBINS_C - 1)
                    b1_fg = (_NBINS_C - 1) - br_fg
                    ab_fg = tl.sum(tl.where(bins < br_fg, h_fg, 0))
                    c_fg = tl.sum(tl.where(bins == br_fg, h_fg, 0))
                    kr_fg = tl.maximum(k_fg_eff - ab_fg, 0)
                    u_th_fg = tl.where(c_fg > 0, kr_fg.to(tl.float32) / c_fg.to(tl.float32), 0.0)

                if tot_bg <= k_bg_eff:
                    b1_bg = -1
                    u_th_bg = 0.0
                else:
                    h_bg = tl.load(hist1_all_ptr + 3 * plane_stride + f * _NBINS_C + rev_bins)
                    cs_bg = tl.cumsum(h_bg, axis=0)
                    br_bg = tl.minimum(tl.min(tl.where(cs_bg >= k_bg_eff, bins, _NBINS_C), axis=0), _NBINS_C - 1)
                    b1_bg = (_NBINS_C - 1) - br_bg
                    ab_bg = tl.sum(tl.where(bins < br_bg, h_bg, 0))
                    c_bg = tl.sum(tl.where(bins == br_bg, h_bg, 0))
                    kr_bg = tl.maximum(k_bg_eff - ab_bg, 0)
                    u_th_bg = tl.where(c_bg > 0, kr_bg.to(tl.float32) / c_bg.to(tl.float32), 0.0)

                tl.store(i_base + 8, 2)
                tl.store(i_base + 9, b1_fg)
                tl.store(i_base + 10, b1_bg)
                tl.store(m_base + 28, u_th_fg)
                tl.store(m_base + 29, u_th_bg)
        else:
            tl.store(i_base + 8, 0)
            tl.store(i_base + 9, _NBINS_C)
            tl.store(i_base + 10, _NBINS_C)
            tl.store(m_base + 28, 0.0)
            tl.store(m_base + 29, 0.0)
    else:
        tl.store(i_base + 8, 0)
        tl.store(i_base + 9, _NBINS_C)
        tl.store(i_base + 10, _NBINS_C)
        tl.store(m_base + 28, 0.0)
        tl.store(m_base + 29, 0.0)

    # Gen 9 L_dist v2 Top-K L1
    if DO_DIST and DO_DIST_TOPK:
        min_px = tl.maximum(tl.load(dist_min_px_ptr), 1.0)
        k_dist = tl.load(dist_topk_k_ptr).to(tl.int32)
        d_blend = tl.load(dist_topk_blend_ptr)
        h_d = tl.load(hist1_all_ptr + 4 * plane_stride + f * _NBINS_C + rev_bins)
        tot_d = tl.sum(h_d)
        use_d_topk = (k_dist > 0) & (d_blend > 0.0) & (s12 >= min_px) & (tot_d > k_dist) & (fw > 0.0)
        if use_d_topk:
            cs_d = tl.cumsum(h_d, axis=0)
            br_d = tl.minimum(tl.min(tl.where(cs_d >= k_dist, bins, _NBINS_C), axis=0), _NBINS_C - 1)
            b1_d = (_NBINS_C - 1) - br_d
            ab_d = tl.sum(tl.where(bins < br_d, h_d, 0))
            kr_d = tl.maximum(k_dist - ab_d, 0)
            tl.store(i_base + 14, b1_d)
            tl.store(i_base + 15, kr_d)
            tl.store(i_base + 16, 1)
            tl.store(m_base + 33, k_dist.to(tl.float32))
        else:
            tl.store(i_base + 14, 0)
            tl.store(i_base + 15, 0)
            tl.store(i_base + 16, 0)
            tl.store(m_base + 33, tl.maximum(s12, min_px))
    else:
        tl.store(i_base + 14, 0)
        tl.store(i_base + 15, 0)
        tl.store(i_base + 16, 0)
        tl.store(m_base + 33, 1.0)


@triton.jit
def _g20d_sum_denoms3_kernel(
    meta_ptr,
    denoms3_out_ptr,
    N_frames,
    ROW_STRIDE: tl.constexpr,
    COL_VIS: tl.constexpr,
    COL_FW: tl.constexpr,
    COL_OCC: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    """1-CTA reduction producing detached `[vis_fw_sum, fw_sum, fw_occ_sum]` for L0 DDP `all_reduce`."""
    s_vis = 0.0
    s_fw = 0.0
    s_occ = 0.0
    for start in range(0, N_frames, BLOCK_F):
        offs = start + tl.arange(0, BLOCK_F)
        m = offs < N_frames
        base = meta_ptr + offs * ROW_STRIDE
        s_vis += tl.sum(tl.load(base + COL_VIS, mask=m, other=0.0))
        s_fw += tl.sum(tl.load(base + COL_FW, mask=m, other=0.0))
        if COL_OCC >= 0:
            s_occ += tl.sum(tl.load(base + COL_OCC, mask=m, other=0.0))
    tl.store(denoms3_out_ptr + 0, s_vis)
    tl.store(denoms3_out_ptr + 1, s_fw)
    tl.store(denoms3_out_ptr + 2, s_occ)


@triton.jit(do_not_specialize=["lov_seed_i"])
def _g20d_pass2_refine_extract_kernel(
    logits_ptr,
    targets_ptr,
    ign_ptr,
    vf_ptr,
    band_u8_ptr,
    dist_clean_u8_ptr,
    dist_raw_ptr,
    occ_sub_ptr,
    meta_ptr,
    imeta_ptr,
    tile_ohem_above_ptr,
    tile_emp_above_ptr,
    tile_dist_above_ptr,
    hist2_all_ptr,
    lov_key64_ptr,
    pos_w_ptr,
    bd_w_ptr,
    ls_ptr,
    emp_margin_ptr,
    emp_tau_ptr,
    dist_margin_ptr,
    dist_gamma_ptr,
    lov_seed_ptr,
    lov_seed_i,
    H,
    W,
    T_sub,
    N_frames,
    N_TILES,
    k_pair_cap,
    k_lov_cap,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    stride_db,
    stride_dt,
    stride_dh,
    stride_dw,
    HAS_IGN: tl.constexpr,
    HAS_BAND: tl.constexpr,
    NEED_OHEM_BAND: tl.constexpr,
    IS_SOFT_TARGETS: tl.constexpr,
    USE_LABEL_SMOOTH: tl.constexpr,
    DO_OHEM: tl.constexpr,
    DO_Z: tl.constexpr,
    DO_JOINT_EMPTY: tl.constexpr,
    USE_EMP_SOFTCAP: tl.constexpr,
    DO_LOVASZ: tl.constexpr,
    LOV_ERROR_ORDERED: tl.constexpr,
    DO_DIST_TOPK: tl.constexpr,
    DIST_R0: tl.constexpr,
    USE_INT_SEED: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)

    i_base = imeta_ptr + pf * _META_I32_COLS_C
    use_ohem_topk = tl.load(i_base + 2) if DO_OHEM else 0
    z_mode = tl.load(i_base + 6) if DO_Z else 0
    lov_mode = tl.load(i_base + 8) if DO_LOVASZ else 0
    use_dist_topk = tl.load(i_base + 16) if DO_DIST_TOPK else 0

    if (use_ohem_topk == 0) & (z_mode == 0) & (lov_mode == 0) & (use_dist_topk == 0):
        return

    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    ib = (oh < H)[:, None] & (ow < W)[None, :]
    flat_idx = oh[:, None] * W + ow[None, :]
    tid = py * tl.num_programs(0) + px
    N_ELEM: tl.constexpr = BH * BW
    bins = tl.arange(0, _NBINS_C)
    plane_stride = N_frames * _NBINS_C

    vf_f = tl.load(vf_ptr + pf)
    if HAS_IGN:
        ign_raw = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=ib,
            other=1.0,
        ).to(tl.float32)
        ign_c = tl.where(ign_raw == ign_raw, tl.minimum(tl.maximum(ign_raw, 0.0), 1.0), 1.0)
        pv = tl.where(ib, 1.0 - ign_c, 0.0) * vf_f
        pv_eff = tl.where(ib & (pv > 0.0), pv, 0.0)
    else:
        pv_eff = tl.where(ib & (vf_f > 0.0), 1.0, 0.0)

    z_raw = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + oh[:, None] * stride_lh + ow[None, :] * stride_lw,
        mask=ib,
        other=0.0,
    ).to(tl.float32)
    y_raw = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + oh[:, None] * stride_th + ow[None, :] * stride_tw,
        mask=ib,
        other=0.0,
    ).to(tl.float32)
    z = tl.where(pv_eff > 0.0, z_raw, 0.0)
    y = tl.where(pv_eff > 0.0, y_raw, 0.0)

    m_base = meta_ptr + pf * _META_F32_COLS_C

    # 1. OHEM L2 (completely bypassed when ohem_weight == 0 or absent frame with ohem_visible_only=True!)
    if DO_OHEM and (use_ohem_topk != 0):
        if HAS_BAND and NEED_OHEM_BAND:
            band = tl.load(band_u8_ptr + pf * (H * W) + flat_idx, mask=ib, other=0).to(tl.float32) * (1.0 / 255.0)
            bd_w = tl.load(bd_w_ptr)
            pix_w = (1.0 + bd_w * band) * pv_eff
            is_bd = band > 0.5
        else:
            pix_w = pv_eff
            is_bd = tl.zeros((BH, BW), dtype=tl.int1)

        if USE_LABEL_SMOOTH:
            ls = tl.load(ls_ptr)
            gv = tl.load(m_base + 12)
            t_bce = tl.where(gv > 0.5, y * (1.0 - ls) + 0.5 * ls, y)
        else:
            t_bce = y

        pos_w = tl.load(pos_w_ptr)
        score = _q4_bce_pw(z, t_bce, pos_w) * pix_w
        score_ok = (pv_eff > 0.5) & (score == score) & (score < 3.0e38)
        u_o = _q4_nonneg_f2u32(tl.where(score_ok, score, 0.0))
        b1_o = tl.minimum((u_o >> 21).to(tl.int32), _NBINS_C - 1)
        target_b1 = tl.load(i_base + 0)

        above = score_ok & (b1_o > target_b1)
        ta_ptr = tile_ohem_above_ptr + (pf * N_TILES + tid) * 2
        tl.store(ta_ptr + 0, tl.sum(tl.where(above, score, 0.0)))
        tl.store(ta_ptr + 1, tl.sum(tl.where(above, pix_w, 0.0)))

        in_b1 = score_ok & (b1_o == target_b1)
        if tl.sum(in_b1.to(tl.int32)) > 0:
            b2_2d = ((u_o >> 11) & (_NBINS_C - 1)).to(tl.int32)
            if NEED_OHEM_BAND and HAS_BAND:
                pk_o = tl.reshape(
                    b2_2d | tl.where(in_b1 & (~is_bd), 1024, 0) | tl.where(in_b1 & is_bd, 2048, 0),
                    (N_ELEM,),
                )
                b2 = pk_o & 1023
                m_b0 = (pk_o & 1024) != 0
                m_b1 = (pk_o & 2048) != 0
                if tl.sum(m_b0.to(tl.int32)) > 0:
                    hb0 = tl.histogram(b2, _NBINS_C, mask=m_b0)
                    tl.atomic_add(hist2_all_ptr + pf * _NBINS_C + bins, hb0, mask=hb0 > 0)
                if tl.sum(m_b1.to(tl.int32)) > 0:
                    hb1 = tl.histogram(b2, _NBINS_C, mask=m_b1)
                    tl.atomic_add(hist2_all_ptr + plane_stride + pf * _NBINS_C + bins, hb1, mask=hb1 > 0)
            else:
                pk_o = tl.reshape(b2_2d | tl.where(in_b1, 1024, 0), (N_ELEM,))
                hb0 = tl.histogram(pk_o & 1023, _NBINS_C, mask=(pk_o & 1024) != 0)
                tl.atomic_add(hist2_all_ptr + pf * _NBINS_C + bins, hb0, mask=hb0 > 0)

    # 2. Empty + Joint-Empty L2 (L1b: smooth soft-cap `tau * tanh(softplus(z+m)/tau)`!)
    if DO_Z and (z_mode != 0):
        emp_m = tl.load(emp_margin_ptr)
        emp_tau = tl.load(emp_tau_ptr) if USE_EMP_SOFTCAP else 0.0
        z_ok = (pv_eff > 0.5) & (z == z)
        z_m = tl.where(z_ok, z, -1.0e4)
        te_ptr = tile_emp_above_ptr + (pf * N_TILES + tid) * 3

        if z_mode == 1:
            sp_e = _g20d_softcap_sp_val(z_m + emp_m, emp_tau, USE_SOFTCAP=USE_EMP_SOFTCAP)
            tl.store(te_ptr + 0, tl.sum(tl.where(ib, sp_e, 0.0)))
            if DO_JOINT_EMPTY:
                o_f = tl.load(occ_sub_ptr + pf)
                sp_j_raw, _, do_j_raw = _g20d_joint_empty_val_and_grad(
                    z_m, o_f, emp_m, emp_tau, USE_SOFTCAP=USE_EMP_SOFTCAP, NEED_DZ=False
                )
                tl.store(te_ptr + 1, tl.sum(tl.where(ib & z_ok, sp_j_raw, 0.0)))
                tl.store(te_ptr + 2, tl.sum(tl.where(ib & z_ok, do_j_raw, 0.0)))
            else:
                tl.store(te_ptr + 1, 0.0)
                tl.store(te_ptr + 2, 0.0)
        else:
            uz = _q4_f2mono(z_m)
            b1z = tl.minimum((uz >> 22).to(tl.int32), _NBINS_C - 1)
            target_b1z = tl.load(i_base + 4)
            z_above = ib & (b1z > target_b1z)
            if tl.sum(z_above.to(tl.int32)) > 0:
                sp_e = _g20d_softcap_sp_val(z_m + emp_m, emp_tau, USE_SOFTCAP=USE_EMP_SOFTCAP)
                tl.store(te_ptr + 0, tl.sum(tl.where(z_above, sp_e, 0.0)))
                if DO_JOINT_EMPTY:
                    o_f = tl.load(occ_sub_ptr + pf)
                    sp_j_raw, _, do_j_raw = _g20d_joint_empty_val_and_grad(
                        z_m, o_f, emp_m, emp_tau, USE_SOFTCAP=USE_EMP_SOFTCAP, NEED_DZ=False
                    )
                    tl.store(te_ptr + 1, tl.sum(tl.where(z_above & z_ok, sp_j_raw, 0.0)))
                    tl.store(te_ptr + 2, tl.sum(tl.where(z_above & z_ok, do_j_raw, 0.0)))
                else:
                    tl.store(te_ptr + 1, 0.0)
                    tl.store(te_ptr + 2, 0.0)
            else:
                tl.store(te_ptr + 0, 0.0)
                tl.store(te_ptr + 1, 0.0)
                tl.store(te_ptr + 2, 0.0)

            z_in_b1 = ib & (b1z == target_b1z)
            if tl.sum(z_in_b1.to(tl.int32)) > 0:
                b2z_2d = ((uz >> 12) & (_NBINS_C - 1)).to(tl.int32)
                if HAS_IGN:
                    pk_z = tl.reshape(
                        b2z_2d | tl.where(z_in_b1 & z_ok, 1024, 0) | tl.where(z_in_b1 & (~z_ok), 2048, 0),
                        (N_ELEM,),
                    )
                    b2z = pk_z & 1023
                    m_zv = (pk_z & 1024) != 0
                    m_zi = (pk_z & 2048) != 0
                    if tl.sum(m_zv.to(tl.int32)) > 0:
                        hzv = tl.histogram(b2z, _NBINS_C, mask=m_zv)
                        tl.atomic_add(hist2_all_ptr + 2 * plane_stride + pf * _NBINS_C + bins, hzv, mask=hzv > 0)
                    if tl.sum(m_zi.to(tl.int32)) > 0:
                        hzi = tl.histogram(b2z, _NBINS_C, mask=m_zi)
                        tl.atomic_add(hist2_all_ptr + 3 * plane_stride + pf * _NBINS_C + bins, hzi, mask=hzi > 0)
                else:
                    pk_z = tl.reshape(b2z_2d | tl.where(z_in_b1, 1024, 0), (N_ELEM,))
                    hzv = tl.histogram(pk_z & 1023, _NBINS_C, mask=(pk_z & 1024) != 0)
                    tl.atomic_add(hist2_all_ptr + 2 * plane_stride + pf * _NBINS_C + bins, hzv, mask=hzv > 0)

    # 3. Lovasz `key64` extraction (L4: LOV_ERROR_ORDERED=False sorts by -|z|)
    if DO_LOVASZ and (lov_mode != 0):
        y_lov = (y > 0.0) if IS_SOFT_TARGETS else (y > 0.5)
        z_ok_l = z == z
        v_ok = (pv_eff > 0.5) & z_ok_l
        signs = tl.where(y_lov, 1.0, -1.0)
        err = 1.0 - tl.where(z_ok_l, z, 0.0) * signs
        u_err = _q4_f2mono(err).to(tl.int64)
        y_bit = tl.where(y_lov, 1, 0).to(tl.int64)
        key64 = (u_err << 31) | (1 << 30) | (y_bit << 29) | flat_idx.to(tl.int64)
        row_base = pf * k_lov_cap

        if lov_mode == 1:
            out_k = tl.where(v_ok, key64, 0)
            tl.store(lov_key64_ptr + row_base + flat_idx, out_k, mask=ib)
        else:
            lov_seed = lov_seed_i.to(tl.int32) if USE_INT_SEED else tl.load(lov_seed_ptr).to(tl.int32)
            u_rng = tl.rand(lov_seed + pf * 1315423911, flat_idx)
            u_tie = tl.rand((lov_seed ^ 0x517CC1B7) + pf * 1597334677, flat_idx)
            z_safe = tl.where(z_ok_l, z, 0.0)
            if LOV_ERROR_ORDERED:
                s_fg = -z_safe + 0.25 * u_rng
                s_bg = z_safe + 0.25 * u_rng
            else:
                s_fg = -tl.abs(z_safe) + 0.25 * u_rng
                s_bg = -tl.abs(z_safe) + 0.25 * u_rng
            b_fg = _q4_logit_to_bin1024(s_fg)
            b_bg = _q4_logit_to_bin1024(s_bg)

            b1_fg = tl.load(i_base + 9)
            b1_bg = tl.load(i_base + 10)
            uth_fg = tl.load(m_base + 28)
            uth_bg = tl.load(m_base + 29)

            is_fg = v_ok & y_lov
            is_bg = v_ok & (~y_lov)
            pick_fg = is_fg & ((b_fg > b1_fg) | ((b_fg == b1_fg) & (u_tie < uth_fg)))
            pick_bg = is_bg & ((b_bg > b1_bg) | ((b_bg == b1_bg) & (u_tie < uth_bg)))
            pick = pick_fg | pick_bg

            k_flat = tl.reshape(tl.where(pick, key64, 0), (N_ELEM,))
            pick_i32 = (k_flat != 0).to(tl.int32)
            n_pick = tl.sum(pick_i32)
            if n_pick > 0:
                base = tl.atomic_add(i_base + 11, n_pick)
                if base < k_pair_cap:
                    slot = base + tl.cumsum(pick_i32, axis=0) - 1
                    m_st = (pick_i32 != 0) & (slot < k_pair_cap)
                    tl.store(lov_key64_ptr + row_base + slot, k_flat, mask=m_st)

    # 4. Gen 9 L_dist v2 Top-K L2
    if DO_DIST_TOPK and (use_dist_topk != 0):
        if DIST_R0:
            sv = tl.load(
                dist_raw_ptr + b * stride_db + t * stride_dt + oh[:, None] * stride_dh + ow[None, :] * stride_dw,
                mask=ib,
                other=0.0,
            ).to(tl.float32)
            dc = tl.where((pv_eff > 0.0) & (sv > 0.5) & (y <= 0.5), pv_eff, 0.0)
        else:
            dc_u8 = tl.load(dist_clean_u8_ptr + pf * (H * W) + flat_idx, mask=ib, other=0)
            dc = tl.where((pv_eff > 0.0) & (dc_u8 != 0), pv_eff, 0.0)
        dist_m = tl.load(dist_margin_ptr)
        dist_g = tl.load(dist_gamma_ptr)
        p_g = tl.where(dist_g > 0.0, tl.exp(-dist_g * _q4_softplus(-z)), 1.0)
        ell_d = p_g * _q4_softplus(z + dist_m)
        dist_ok = (dc > 0.5) & (ell_d == ell_d) & (ell_d < 3.0e38)
        u_d = _q4_nonneg_f2u32(tl.where(dist_ok, ell_d, 0.0))
        b1_d = tl.minimum((u_d >> 21).to(tl.int32), _NBINS_C - 1)
        target_b1d = tl.load(i_base + 14)

        d_ab = dist_ok & (b1_d > target_b1d)
        tl.store(tile_dist_above_ptr + pf * N_TILES + tid, tl.sum(tl.where(d_ab, ell_d, 0.0)))

        d_in = dist_ok & (b1_d == target_b1d)
        if tl.sum(d_in.to(tl.int32)) > 0:
            b2_d = ((u_d >> 11) & (_NBINS_C - 1)).to(tl.int32)
            pk_d = tl.reshape(b2_d | tl.where(d_in, 1024, 0), (N_ELEM,))
            hd2 = tl.histogram(pk_d & 1023, _NBINS_C, mask=(pk_d & 1024) != 0)
            tl.atomic_add(hist2_all_ptr + 4 * plane_stride + pf * _NBINS_C + bins, hd2, mask=hd2 > 0)


@triton.jit
def _g20d_resolve_l2_kernel(
    meta_ptr,
    imeta_ptr,
    tile_ohem_above_ptr,
    tile_emp_above_ptr,
    tile_dist_above_ptr,
    hist2_all_ptr,
    occ_sub_ptr,
    bd_w_ptr,
    emp_margin_ptr,
    emp_tau_ptr,
    dist_min_px_ptr,
    N_frames,
    N_TILES,
    DO_OHEM: tl.constexpr,
    NEED_OHEM_BAND: tl.constexpr,
    DO_Z: tl.constexpr,
    DO_JOINT_EMPTY: tl.constexpr,
    USE_EMP_SOFTCAP: tl.constexpr,
    DO_DIST_TOPK: tl.constexpr,
    HAS_IGN: tl.constexpr,
    IS_FP32_Z: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    f = tl.program_id(0)
    m_base = meta_ptr + f * _META_F32_COLS_C
    i_base = imeta_ptr + f * _META_I32_COLS_C
    bins = tl.arange(0, _NBINS_C)
    rev_bins = (_NBINS_C - 1) - bins
    plane_stride = N_frames * _NBINS_C

    if DO_OHEM:
        if tl.load(i_base + 2) == 0:
            num = tl.load(m_base + 8)
            den = tl.maximum(tl.load(m_base + 9), 1.0)
            tl.store(m_base + 20, num / den)
            tl.store(m_base + 21, 1.0)
            tl.store(m_base + 22, den)
            tl.store(i_base + 3, 0)
        else:
            ab_num = 0.0
            ab_den = 0.0
            ta_row = tile_ohem_above_ptr + f * N_TILES * 2
            for start in range(0, N_TILES, BLOCK_T):
                offs = start + tl.arange(0, BLOCK_T)
                m = offs < N_TILES
                ab_num += tl.sum(tl.load(ta_row + offs * 2 + 0, mask=m, other=0.0))
                ab_den += tl.sum(tl.load(ta_row + offs * 2 + 1, mask=m, other=0.0))

            b1 = tl.load(i_base + 0)
            k_rem1 = tl.load(i_base + 1)
            off = f * _NBINS_C + rev_bins
            hb0 = tl.load(hist2_all_ptr + off)
            if NEED_OHEM_BAND:
                hb1 = tl.load(hist2_all_ptr + plane_stride + off)
                bd_w = tl.load(bd_w_ptr).to(tl.float64)
            else:
                hb1 = tl.zeros((_NBINS_C,), dtype=tl.int32)
                bd_w = 0.0
            h_cnt = hb0 + hb1

            u_mid = (((b1.to(tl.uint32) << 10) | rev_bins.to(tl.uint32)) << 11) | 1024
            s_mid = tl.where(b1 >= 4, u_mid.to(tl.float32, bitcast=True), 0.0).to(tl.float64)
            h_num = h_cnt.to(tl.float64) * s_mid
            h_den = hb0.to(tl.float64) + hb1.to(tl.float64) * (1.0 + bd_w)

            cs = tl.cumsum(h_cnt, axis=0)
            best_rev = tl.minimum(tl.min(tl.where((cs >= k_rem1) & (k_rem1 > 0), bins, _NBINS_C), axis=0), _NBINS_C - 1)
            b2 = (_NBINS_C - 1) - best_rev

            ab2_cnt = tl.sum(tl.where(bins < best_rev, h_cnt, 0))
            ab2_num = tl.sum(tl.where(bins < best_rev, h_num, 0.0))
            ab2_den = tl.sum(tl.where(bins < best_rev, h_den, 0.0))

            tie_cnt = tl.sum(tl.where(bins == best_rev, h_cnt, 0))
            tie_num = tl.sum(tl.where(bins == best_rev, h_num, 0.0))
            tie_den = tl.sum(tl.where(bins == best_rev, h_den, 0.0))

            k_rem2 = tl.maximum(k_rem1 - ab2_cnt, 0)
            alpha_tie = tl.where(tie_cnt > 0, k_rem2.to(tl.float64) / tie_cnt.to(tl.float64), 0.0)
            alpha_tie = tl.minimum(tl.maximum(alpha_tie, 0.0), 1.0)

            tot_num = (ab_num.to(tl.float64) + ab2_num + alpha_tie * tie_num).to(tl.float32)
            tot_den = tl.maximum((ab_den.to(tl.float64) + ab2_den + alpha_tie * tie_den).to(tl.float32), 1.0)

            tl.store(m_base + 20, tot_num / tot_den)
            tl.store(m_base + 21, alpha_tie.to(tl.float32))
            tl.store(m_base + 22, tot_den)
            tl.store(i_base + 3, (b1 << 10) | b2)

    if DO_Z:
        z_mode = tl.load(i_base + 6)
        if z_mode == 0:
            tl.store(m_base + 24, 0.0)
            tl.store(m_base + 25, 0.0)
            tl.store(m_base + 26, 0.0)
            tl.store(m_base + 27, 0.0)
            tl.store(i_base + 7, 0)
        else:
            ab_sp = 0.0
            ab_jsp = 0.0
            ab_do = 0.0
            te_row = tile_emp_above_ptr + f * N_TILES * 3
            for start in range(0, N_TILES, BLOCK_T):
                offs = start + tl.arange(0, BLOCK_T)
                m = offs < N_TILES
                ab_sp += tl.sum(tl.load(te_row + offs * 3 + 0, mask=m, other=0.0))
                if DO_JOINT_EMPTY:
                    ab_jsp += tl.sum(tl.load(te_row + offs * 3 + 1, mask=m, other=0.0))
                    ab_do += tl.sum(tl.load(te_row + offs * 3 + 2, mask=m, other=0.0))

            k_emp_f = tl.maximum(tl.load(m_base + 30), 1.0)
            if z_mode == 1:
                tl.store(m_base + 24, ab_sp / k_emp_f)
                tl.store(m_base + 25, 1.0)
                tl.store(m_base + 26, ab_jsp / k_emp_f)
                tl.store(m_base + 27, ab_do / k_emp_f)
                tl.store(i_base + 7, 0)
            else:
                b1z = tl.load(i_base + 4)
                krem1_z = tl.load(i_base + 5)
                off = f * _NBINS_C + rev_bins
                hzv = tl.load(hist2_all_ptr + 2 * plane_stride + off)
                if HAS_IGN:
                    hzi = tl.load(hist2_all_ptr + 3 * plane_stride + off)
                else:
                    hzi = tl.zeros((_NBINS_C,), dtype=tl.int32)
                hc = hzv + hzi

                low12 = 2048 if IS_FP32_Z else tl.where(b1z >= 512, 0, 4095).to(tl.uint32)
                uz_mid = (((b1z.to(tl.uint32) << 10) | rev_bins.to(tl.uint32)) << 12) | low12
                z_mid = _q4_mono2f(tl.minimum(tl.maximum(uz_mid, 0x00800000), 0xFF7FFFFF))
                emp_m = tl.load(emp_margin_ptr)
                emp_tau = tl.load(emp_tau_ptr) if USE_EMP_SOFTCAP else 0.0
                sp_v = _g20d_softcap_sp_val(z_mid + emp_m, emp_tau, USE_SOFTCAP=USE_EMP_SOFTCAP).to(tl.float64)
                hsp = hzv.to(tl.float64) * sp_v

                csz = tl.cumsum(hc, axis=0)
                brz = tl.minimum(tl.min(tl.where((csz >= krem1_z) & (krem1_z > 0), bins, _NBINS_C), axis=0), _NBINS_C - 1)
                b2z = (_NBINS_C - 1) - brz

                ab2_c = tl.sum(tl.where(bins < brz, hc, 0))
                ab2_sp = tl.sum(tl.where(bins < brz, hsp, 0.0))
                tie_c = tl.sum(tl.where(bins == brz, hc, 0))
                tie_sp = tl.sum(tl.where(bins == brz, hsp, 0.0))

                krem2_z = tl.maximum(krem1_z - ab2_c, 0)
                alpha_z = tl.where(tie_c > 0, krem2_z.to(tl.float64) / tie_c.to(tl.float64), 0.0)
                alpha_z = tl.minimum(tl.maximum(alpha_z, 0.0), 1.0)

                tot_sp = (ab_sp.to(tl.float64) + ab2_sp + alpha_z * tie_sp).to(tl.float32)
                tl.store(m_base + 24, tot_sp / k_emp_f)
                tl.store(m_base + 25, alpha_z.to(tl.float32))
                tl.store(i_base + 7, (b1z << 10) | b2z)

                if DO_JOINT_EMPTY:
                    o_f = tl.load(occ_sub_ptr + f)
                    sp_j_v, _, do_j_v = _g20d_joint_empty_val_and_grad(
                        z_mid, o_f, emp_m, emp_tau, USE_SOFTCAP=USE_EMP_SOFTCAP, NEED_DZ=False
                    )
                    hjsp = hzv.to(tl.float64) * sp_j_v.to(tl.float64)
                    hdo = hzv.to(tl.float64) * do_j_v.to(tl.float64)
                    ab2_jsp = tl.sum(tl.where(bins < brz, hjsp, 0.0))
                    tie_jsp = tl.sum(tl.where(bins == brz, hjsp, 0.0))
                    ab2_do = tl.sum(tl.where(bins < brz, hdo, 0.0))
                    tie_do = tl.sum(tl.where(bins == brz, hdo, 0.0))
                    tot_jsp = (ab_jsp.to(tl.float64) + ab2_jsp + alpha_z * tie_jsp).to(tl.float32)
                    tot_do = (ab_do.to(tl.float64) + ab2_do + alpha_z * tie_do).to(tl.float32)
                    tl.store(m_base + 26, tot_jsp / k_emp_f)
                    tl.store(m_base + 27, tot_do / k_emp_f)
                else:
                    tl.store(m_base + 26, 0.0)
                    tl.store(m_base + 27, 0.0)

    if DO_DIST_TOPK:
        if tl.load(i_base + 16) == 0:
            d_area = tl.load(m_base + 18)
            d_ell = tl.load(m_base + 19)
            min_px = tl.maximum(tl.load(dist_min_px_ptr), 1.0)
            tl.store(m_base + 31, d_ell / tl.maximum(d_area, min_px))
            tl.store(m_base + 32, 1.0)
            tl.store(i_base + 17, 0)
        else:
            ab_d = 0.0
            td_row = tile_dist_above_ptr + f * N_TILES
            for start in range(0, N_TILES, BLOCK_T):
                offs = start + tl.arange(0, BLOCK_T)
                m = offs < N_TILES
                ab_d += tl.sum(tl.load(td_row + offs, mask=m, other=0.0))

            b1d = tl.load(i_base + 14)
            krem1_d = tl.load(i_base + 15)
            off = f * _NBINS_C + rev_bins
            hd2 = tl.load(hist2_all_ptr + 4 * plane_stride + off)

            u_mid = (((b1d.to(tl.uint32) << 10) | rev_bins.to(tl.uint32)) << 11) | 1024
            s_mid = tl.where(b1d >= 4, u_mid.to(tl.float32, bitcast=True), 0.0).to(tl.float64)
            h_num = hd2.to(tl.float64) * s_mid

            cs_d = tl.cumsum(hd2, axis=0)
            br_d = tl.minimum(tl.min(tl.where((cs_d >= krem1_d) & (krem1_d > 0), bins, _NBINS_C), axis=0), _NBINS_C - 1)
            b2_d = (_NBINS_C - 1) - br_d

            ab2_c = tl.sum(tl.where(bins < br_d, hd2, 0))
            ab2_n = tl.sum(tl.where(bins < br_d, h_num, 0.0))
            tie_c = tl.sum(tl.where(bins == br_d, hd2, 0))
            tie_n = tl.sum(tl.where(bins == br_d, h_num, 0.0))

            krem2_d = tl.maximum(krem1_d - ab2_c, 0)
            alpha_d = tl.where(tie_c > 0, krem2_d.to(tl.float64) / tie_c.to(tl.float64), 0.0)
            alpha_d = tl.minimum(tl.maximum(alpha_d, 0.0), 1.0)

            tot_d = (ab_d.to(tl.float64) + ab2_n + alpha_d * tie_n).to(tl.float32)
            k_d_f = tl.maximum(tl.load(m_base + 33), 1.0)
            tl.store(m_base + 31, tot_d / k_d_f)
            tl.store(m_base + 32, alpha_d.to(tl.float32))
            tl.store(i_base + 17, (b1d << 10) | b2_d)


@triton.jit
def _g20d_reduce_losses9_kernel(
    meta_ptr,
    frame_lov_ptr,
    occ_sub_ptr,
    eff_w9_ptr,
    synced_denoms3_ptr,
    losses9_out_ptr,
    total_out_ptr,
    tv_alpha_ptr,
    tv_beta_ptr,
    tv_gamma_ptr,
    bd_tv_alpha_ptr,
    bd_tv_beta_ptr,
    bd_tv_gamma_ptr,
    dice_eps_ptr,
    occ_pw_ptr,
    occ_fg_pos_ptr,
    occ_fg_neg_ptr,
    occ_ia_alpha_ptr,
    occ_ia_min_ptr,
    occ_vfl_floor_ptr,
    occ_vfl_alpha_ptr,
    occ_iou_eps_ptr,
    dist_min_px_ptr,
    dist_topk_k_ptr,
    dist_topk_blend_ptr,
    inv_ws,
    N_frames,
    DO_OHEM: tl.constexpr,
    OHEM_VIS_ONLY: tl.constexpr,
    DO_LOVASZ: tl.constexpr,
    DO_TVERSKY: tl.constexpr,
    DO_BD_TVERSKY: tl.constexpr,
    DO_EMPTY: tl.constexpr,
    DO_JOINT_EMPTY: tl.constexpr,
    DO_DIST: tl.constexpr,
    DO_DIST_TOPK: tl.constexpr,
    DO_OCC: tl.constexpr,
    DO_OCC_FOCAL: tl.constexpr,
    OCC_MODE_ID: tl.constexpr,
    DO_ASL: tl.constexpr,
    ASL_VIS_ONLY: tl.constexpr,
    USE_SYNCED_DENOMS: tl.constexpr,
    COMPUTE_TOTAL: tl.constexpr,
    MULTI_PASS_F: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    tv_a = tl.load(tv_alpha_ptr)
    tv_b = tl.load(tv_beta_ptr)
    tv_g = tl.load(tv_gamma_ptr)
    btv_a = tl.load(bd_tv_alpha_ptr)
    btv_b = tl.load(bd_tv_beta_ptr)
    btv_g = tl.load(bd_tv_gamma_ptr)
    d_eps = tl.load(dice_eps_ptr)

    occ_pw = tl.load(occ_pw_ptr) if DO_OCC else 1.0
    occ_fg_p = tl.load(occ_fg_pos_ptr) if (DO_OCC and DO_OCC_FOCAL) else 0.0
    occ_fg_n = tl.load(occ_fg_neg_ptr) if (DO_OCC and (DO_OCC_FOCAL or OCC_MODE_ID != 0)) else 0.0
    ia_a = tl.load(occ_ia_alpha_ptr) if (DO_OCC and OCC_MODE_ID == 1) else 0.25
    ia_m = tl.load(occ_ia_min_ptr) if (DO_OCC and OCC_MODE_ID == 1) else 0.25
    vfl_fl = tl.load(occ_vfl_floor_ptr) if (DO_OCC and OCC_MODE_ID == 2) else 0.3
    vfl_al = tl.load(occ_vfl_alpha_ptr) if (DO_OCC and OCC_MODE_ID == 2) else 1.0
    iou_eps = tl.load(occ_iou_eps_ptr) if (DO_OCC and OCC_MODE_ID != 0) else 1.0e-6

    if not MULTI_PASS_F:
        offs = tl.arange(0, BLOCK_F)
        m = offs < N_frames
        base = meta_ptr + offs * _META_F32_COLS_C

        fw = tl.load(base + 15, mask=m, other=0.0)
        vis_fw = tl.load(base + 16, mask=m, other=0.0)
        emp_fw = tl.load(base + 17, mask=m, other=0.0)

        if USE_SYNCED_DENOMS:
            vis_g = tl.load(synced_denoms3_ptr + 0)
            fw_g = tl.load(synced_denoms3_ptr + 1)
            occ_g = tl.load(synced_denoms3_ptr + 2)
            vis_sum = tl.maximum(vis_g, 1.0) * inv_ws
            any_vis = tl.where(vis_g > 0.0, 1.0, 0.0)
            fw_sum = tl.maximum(fw_g, 1.0) * inv_ws
            any_valid = tl.where(fw_g > 0.0, 1.0, 0.0)
            fw_occ_sum = tl.maximum(occ_g, 1.0) * inv_ws
            any_occ = tl.where(occ_g > 0.0, 1.0, 0.0)
            any_emp = tl.where(tl.sum(emp_fw) > 0.0, 1.0, 0.0) * any_valid
        else:
            fw_raw = tl.sum(fw)
            fw_sum = tl.maximum(fw_raw, 1.0)
            any_valid = tl.where(fw_raw > 0.0, 1.0, 0.0)
            vis_raw = tl.sum(vis_fw)
            vis_sum = tl.maximum(vis_raw, 1.0)
            any_vis = tl.where(vis_raw > 0.0, 1.0, 0.0)
            any_emp = tl.where(tl.sum(emp_fw) > 0.0, 1.0, 0.0)
            fw_occ_raw_tmp = tl.sum(tl.load(base + 23, mask=m, other=0.0)) if DO_OCC else 0.0
            fw_occ_sum = tl.maximum(fw_occ_raw_tmp, 1.0)
            any_occ = tl.where(fw_occ_raw_tmp > 0.0, 1.0, 0.0)

        if DO_OHEM:
            f_ohem = tl.load(base + 20, mask=m, other=0.0)
            if OHEM_VIS_ONLY:
                l_ohem = tl.where(any_vis > 0.0, tl.sum(tl.where(m & (vis_fw > 0.0), f_ohem * vis_fw, 0.0)) / vis_sum, 0.0)
            else:
                l_ohem = tl.where(any_valid > 0.0, tl.sum(tl.where(m & (fw > 0.0), f_ohem * fw, 0.0)) / fw_sum, 0.0)
        else:
            l_ohem = 0.0

        if DO_LOVASZ:
            f_lov = tl.load(frame_lov_ptr + offs, mask=m, other=0.0)
            l_lov = tl.where(any_vis > 0.0, tl.sum(tl.where(m & (vis_fw > 0.0), f_lov * vis_fw, 0.0)) / vis_sum, 0.0)
        else:
            l_lov = 0.0

        tp = tl.load(base + 2, mask=m, other=0.0) if (DO_TVERSKY or (DO_OCC and OCC_MODE_ID != 0)) else tl.zeros((BLOCK_F,), dtype=tl.float32)
        fp = tl.load(base + 3, mask=m, other=0.0) if (DO_TVERSKY or (DO_OCC and OCC_MODE_ID != 0)) else tl.zeros((BLOCK_F,), dtype=tl.float32)
        fn = tl.load(base + 4, mask=m, other=0.0) if (DO_TVERSKY or (DO_OCC and OCC_MODE_ID != 0)) else tl.zeros((BLOCK_F,), dtype=tl.float32)

        if DO_TVERSKY:
            f_tv, _, _, _ = _g20d_focal_tversky(tp, fp, fn, tv_a, tv_b, d_eps, tv_g)
            l_tv = tl.where(any_vis > 0.0, tl.sum(tl.where(m & (vis_fw > 0.0), f_tv * vis_fw, 0.0)) / vis_sum, 0.0)
        else:
            l_tv = 0.0

        if DO_BD_TVERSKY:
            tp_b = tl.load(base + 5, mask=m, other=0.0)
            fp_b = tl.load(base + 6, mask=m, other=0.0)
            fn_b = tl.load(base + 7, mask=m, other=0.0)
            f_bdtv, _, _, _ = _g20d_focal_tversky(tp_b, fp_b, fn_b, btv_a, btv_b, d_eps, btv_g)
            l_bdtv = tl.where(any_vis > 0.0, tl.sum(tl.where(m & (vis_fw > 0.0), f_bdtv * vis_fw, 0.0)) / vis_sum, 0.0)
        else:
            l_bdtv = 0.0

        if DO_EMPTY:
            f_emp = tl.load(base + 24, mask=m, other=0.0)
            l_emp = tl.where(any_emp > 0.0, tl.sum(tl.where(m & (emp_fw > 0.0), f_emp * emp_fw, 0.0)) / fw_sum, 0.0)
        else:
            l_emp = 0.0

        if DO_JOINT_EMPTY:
            f_jemp = tl.load(base + 26, mask=m, other=0.0)
            l_jemp = tl.where(any_emp > 0.0, tl.sum(tl.where(m & (emp_fw > 0.0), f_jemp * emp_fw, 0.0)) / fw_sum, 0.0)
        else:
            l_jemp = 0.0

        if DO_DIST:
            min_px = tl.maximum(tl.load(dist_min_px_ptr), 1.0)
            d_area = tl.load(base + 18, mask=m, other=0.0)
            d_ell = tl.load(base + 19, mask=m, other=0.0)
            has_d = tl.where(d_area >= min_px, 1.0, 0.0)
            f_dist_all = d_ell / tl.maximum(d_area, min_px)
            if DO_DIST_TOPK:
                k_dist_v = tl.load(dist_topk_k_ptr).to(tl.int32)
                d_blend = tl.minimum(tl.maximum(tl.load(dist_topk_blend_ptr), 0.0), 1.0)
                f_dist_tk = tl.load(base + 31, mask=m, other=0.0)
                f_dist = tl.where(
                    (k_dist_v > 0) & (d_blend > 0.0),
                    (1.0 - d_blend) * f_dist_all + d_blend * f_dist_tk,
                    f_dist_all,
                )
            else:
                f_dist = f_dist_all
            l_dist = tl.where(any_valid > 0.0, tl.sum(tl.where(m & (has_d > 0.0) & (fw > 0.0), f_dist * fw, 0.0)) / fw_sum, 0.0)
        else:
            l_dist = 0.0

        if DO_OCC:
            fw_occ = tl.load(base + 23, mask=m, other=0.0)
            m_occ = m & (fw_occ > 0.0)
            o_f = tl.load(occ_sub_ptr + offs, mask=m_occ, other=0.0)
            gv = tl.load(base + 12, mask=m_occ, other=0.0)
            iou_f = tl.minimum(tl.maximum(tp / (tp + fp + fn + iou_eps), 0.0), 1.0) if OCC_MODE_ID != 0 else gv
            occ_v, _ = _g20d_occ_val_and_grad(
                o_f, gv, iou_f, occ_pw, occ_fg_p, occ_fg_n, ia_a, ia_m, vfl_fl, vfl_al,
                OCC_MODE_ID=OCC_MODE_ID, DO_OCC_FOCAL=DO_OCC_FOCAL,
            )
            l_occ = tl.where(any_occ > 0.0, tl.sum(tl.where(m_occ, occ_v * fw_occ, 0.0)) / fw_occ_sum, 0.0)
        else:
            l_occ = 0.0

        if DO_ASL:
            f_asl = tl.load(base + 34, mask=m, other=0.0) / tl.maximum(tl.load(base + 35, mask=m, other=1.0), 1.0)
            if ASL_VIS_ONLY:
                l_asl = tl.where(any_vis > 0.0, tl.sum(tl.where(m & (vis_fw > 0.0), f_asl * vis_fw, 0.0)) / vis_sum, 0.0)
            else:
                l_asl = tl.where(any_valid > 0.0, tl.sum(tl.where(m & (fw > 0.0), f_asl * fw, 0.0)) / fw_sum, 0.0)
        else:
            l_asl = 0.0
    else:
        fw_raw = 0.0
        vis_raw = 0.0
        emp_raw = 0.0
        fw_occ_raw = 0.0
        num_ohem = 0.0
        num_lov = 0.0
        num_tv = 0.0
        num_bdtv = 0.0
        num_emp = 0.0
        num_jemp = 0.0
        num_dist = 0.0
        num_occ = 0.0
        num_asl = 0.0
        for start in range(0, N_frames, BLOCK_F):
            offs = start + tl.arange(0, BLOCK_F)
            m = offs < N_frames
            base = meta_ptr + offs * _META_F32_COLS_C

            fw = tl.load(base + 15, mask=m, other=0.0)
            vis_fw = tl.load(base + 16, mask=m, other=0.0)
            emp_fw = tl.load(base + 17, mask=m, other=0.0)
            fw_raw += tl.sum(fw)
            vis_raw += tl.sum(vis_fw)
            emp_raw += tl.sum(emp_fw)

            if DO_OHEM:
                f_ohem = tl.load(base + 20, mask=m, other=0.0)
                ow_f = vis_fw if OHEM_VIS_ONLY else fw
                num_ohem += tl.sum(tl.where(m & (ow_f > 0.0), f_ohem * ow_f, 0.0))
            if DO_LOVASZ:
                f_lov = tl.load(frame_lov_ptr + offs, mask=m, other=0.0)
                num_lov += tl.sum(tl.where(m & (vis_fw > 0.0), f_lov * vis_fw, 0.0))
            tp = tl.load(base + 2, mask=m, other=0.0) if (DO_TVERSKY or (DO_OCC and OCC_MODE_ID != 0)) else tl.zeros((BLOCK_F,), dtype=tl.float32)
            fp = tl.load(base + 3, mask=m, other=0.0) if (DO_TVERSKY or (DO_OCC and OCC_MODE_ID != 0)) else tl.zeros((BLOCK_F,), dtype=tl.float32)
            fn = tl.load(base + 4, mask=m, other=0.0) if (DO_TVERSKY or (DO_OCC and OCC_MODE_ID != 0)) else tl.zeros((BLOCK_F,), dtype=tl.float32)
            if DO_TVERSKY:
                f_tv, _, _, _ = _g20d_focal_tversky(tp, fp, fn, tv_a, tv_b, d_eps, tv_g)
                num_tv += tl.sum(tl.where(m & (vis_fw > 0.0), f_tv * vis_fw, 0.0))
            if DO_BD_TVERSKY:
                tp_b = tl.load(base + 5, mask=m, other=0.0)
                fp_b = tl.load(base + 6, mask=m, other=0.0)
                fn_b = tl.load(base + 7, mask=m, other=0.0)
                f_bdtv, _, _, _ = _g20d_focal_tversky(tp_b, fp_b, fn_b, btv_a, btv_b, d_eps, btv_g)
                num_bdtv += tl.sum(tl.where(m & (vis_fw > 0.0), f_bdtv * vis_fw, 0.0))
            if DO_EMPTY:
                f_emp = tl.load(base + 24, mask=m, other=0.0)
                num_emp += tl.sum(tl.where(m & (emp_fw > 0.0), f_emp * emp_fw, 0.0))
            if DO_JOINT_EMPTY:
                f_jemp = tl.load(base + 26, mask=m, other=0.0)
                num_jemp += tl.sum(tl.where(m & (emp_fw > 0.0), f_jemp * emp_fw, 0.0))
            if DO_DIST:
                min_px = tl.maximum(tl.load(dist_min_px_ptr), 1.0)
                d_area = tl.load(base + 18, mask=m, other=0.0)
                d_ell = tl.load(base + 19, mask=m, other=0.0)
                has_d = tl.where(d_area >= min_px, 1.0, 0.0)
                f_dist_all = d_ell / tl.maximum(d_area, min_px)
                if DO_DIST_TOPK:
                    k_dist_v = tl.load(dist_topk_k_ptr).to(tl.int32)
                    d_blend = tl.minimum(tl.maximum(tl.load(dist_topk_blend_ptr), 0.0), 1.0)
                    f_dist_tk = tl.load(base + 31, mask=m, other=0.0)
                    f_dist = tl.where(
                        (k_dist_v > 0) & (d_blend > 0.0),
                        (1.0 - d_blend) * f_dist_all + d_blend * f_dist_tk,
                        f_dist_all,
                    )
                else:
                    f_dist = f_dist_all
                num_dist += tl.sum(tl.where(m & (has_d > 0.0) & (fw > 0.0), f_dist * fw, 0.0))
            if DO_OCC:
                fw_occ = tl.load(base + 23, mask=m, other=0.0)
                m_occ = m & (fw_occ > 0.0)
                o_f = tl.load(occ_sub_ptr + offs, mask=m_occ, other=0.0)
                gv = tl.load(base + 12, mask=m_occ, other=0.0)
                iou_f = tl.minimum(tl.maximum(tp / (tp + fp + fn + iou_eps), 0.0), 1.0) if OCC_MODE_ID != 0 else gv
                occ_v, _ = _g20d_occ_val_and_grad(
                    o_f, gv, iou_f, occ_pw, occ_fg_p, occ_fg_n, ia_a, ia_m, vfl_fl, vfl_al,
                    OCC_MODE_ID=OCC_MODE_ID, DO_OCC_FOCAL=DO_OCC_FOCAL,
                )
                fw_occ_raw += tl.sum(fw_occ)
                num_occ += tl.sum(tl.where(m_occ, occ_v * fw_occ, 0.0))
            if DO_ASL:
                f_asl = tl.load(base + 34, mask=m, other=0.0) / tl.maximum(tl.load(base + 35, mask=m, other=1.0), 1.0)
                aw_f = vis_fw if ASL_VIS_ONLY else fw
                num_asl += tl.sum(tl.where(m & (aw_f > 0.0), f_asl * aw_f, 0.0))

        if USE_SYNCED_DENOMS:
            vis_g = tl.load(synced_denoms3_ptr + 0)
            fw_g = tl.load(synced_denoms3_ptr + 1)
            occ_g = tl.load(synced_denoms3_ptr + 2)
            vis_sum = tl.maximum(vis_g, 1.0) * inv_ws
            any_vis = tl.where(vis_g > 0.0, 1.0, 0.0)
            fw_sum = tl.maximum(fw_g, 1.0) * inv_ws
            any_valid = tl.where(fw_g > 0.0, 1.0, 0.0)
            fw_occ_sum = tl.maximum(occ_g, 1.0) * inv_ws
            any_occ = tl.where(occ_g > 0.0, 1.0, 0.0)
            any_emp = tl.where(emp_raw > 0.0, 1.0, 0.0) * any_valid
        else:
            fw_sum = tl.maximum(fw_raw, 1.0)
            any_valid = tl.where(fw_raw > 0.0, 1.0, 0.0)
            vis_sum = tl.maximum(vis_raw, 1.0)
            any_vis = tl.where(vis_raw > 0.0, 1.0, 0.0)
            any_emp = tl.where(emp_raw > 0.0, 1.0, 0.0)
            fw_occ_sum = tl.maximum(fw_occ_raw, 1.0)
            any_occ = tl.where(fw_occ_raw > 0.0, 1.0, 0.0)

        l_ohem = (tl.where(any_vis > 0.0, num_ohem / vis_sum, 0.0) if OHEM_VIS_ONLY else tl.where(any_valid > 0.0, num_ohem / fw_sum, 0.0)) if DO_OHEM else 0.0
        l_lov = tl.where(any_vis > 0.0, num_lov / vis_sum, 0.0) if DO_LOVASZ else 0.0
        l_tv = tl.where(any_vis > 0.0, num_tv / vis_sum, 0.0) if DO_TVERSKY else 0.0
        l_bdtv = tl.where(any_vis > 0.0, num_bdtv / vis_sum, 0.0) if DO_BD_TVERSKY else 0.0
        l_emp = tl.where(any_emp > 0.0, num_emp / fw_sum, 0.0) if DO_EMPTY else 0.0
        l_jemp = tl.where(any_emp > 0.0, num_jemp / fw_sum, 0.0) if DO_JOINT_EMPTY else 0.0
        l_dist = tl.where(any_valid > 0.0, num_dist / fw_sum, 0.0) if DO_DIST else 0.0
        l_occ = tl.where(any_occ > 0.0, num_occ / fw_occ_sum, 0.0) if DO_OCC else 0.0
        l_asl = (tl.where(any_vis > 0.0, num_asl / vis_sum, 0.0) if ASL_VIS_ONLY else tl.where(any_valid > 0.0, num_asl / fw_sum, 0.0)) if DO_ASL else 0.0

    tl.store(losses9_out_ptr + 0, l_ohem)
    tl.store(losses9_out_ptr + 1, l_lov)
    tl.store(losses9_out_ptr + 2, l_tv)
    tl.store(losses9_out_ptr + 3, l_bdtv)
    tl.store(losses9_out_ptr + 4, l_emp)
    tl.store(losses9_out_ptr + 5, l_jemp)
    tl.store(losses9_out_ptr + 6, l_dist)
    tl.store(losses9_out_ptr + 7, l_occ)
    tl.store(losses9_out_ptr + 8, l_asl)
    if COMPUTE_TOTAL:
        tot = (
            (tl.load(eff_w9_ptr + 0) * l_ohem if DO_OHEM else 0.0)
            + (tl.load(eff_w9_ptr + 1) * l_lov if DO_LOVASZ else 0.0)
            + (tl.load(eff_w9_ptr + 2) * l_tv if DO_TVERSKY else 0.0)
            + (tl.load(eff_w9_ptr + 3) * l_bdtv if DO_BD_TVERSKY else 0.0)
            + (tl.load(eff_w9_ptr + 4) * l_emp if DO_EMPTY else 0.0)
            + (tl.load(eff_w9_ptr + 5) * l_jemp if DO_JOINT_EMPTY else 0.0)
            + (tl.load(eff_w9_ptr + 6) * l_dist if DO_DIST else 0.0)
            + (tl.load(eff_w9_ptr + 7) * l_occ if DO_OCC else 0.0)
            + (tl.load(eff_w9_ptr + 8) * l_asl if DO_ASL else 0.0)
        )
        tl.store(total_out_ptr, tot)


@triton.jit
def _g20d_bwd_prep_scalars_kernel(
    meta_ptr,
    imeta_ptr,
    occ_sub_ptr,
    grad_losses9_ptr,
    eff_w9_ptr,
    synced_denoms3_ptr,
    coeffs_out_ptr,    # [N_frames, 16] fp32 (0..11 Q4, 12=c_asl)
    d_occ_out_ptr,
    tv_alpha_ptr,
    tv_beta_ptr,
    tv_gamma_ptr,
    bd_tv_alpha_ptr,
    bd_tv_beta_ptr,
    bd_tv_gamma_ptr,
    dice_eps_ptr,
    occ_pw_ptr,
    occ_fg_pos_ptr,
    occ_fg_neg_ptr,
    occ_ia_alpha_ptr,
    occ_ia_min_ptr,
    occ_vfl_floor_ptr,
    occ_vfl_alpha_ptr,
    occ_iou_eps_ptr,
    dist_min_px_ptr,
    dist_topk_k_ptr,
    dist_topk_blend_ptr,
    inv_ws,
    N_frames,
    T_sub,
    DO_OHEM: tl.constexpr,
    OHEM_VIS_ONLY: tl.constexpr,
    DO_LOVASZ: tl.constexpr,
    DO_TVERSKY: tl.constexpr,
    DO_BD_TVERSKY: tl.constexpr,
    DO_EMPTY: tl.constexpr,
    DO_JOINT_EMPTY: tl.constexpr,
    DO_DIST: tl.constexpr,
    DO_DIST_TOPK: tl.constexpr,
    DO_OCC: tl.constexpr,
    DO_OCC_FOCAL: tl.constexpr,
    OCC_MODE_ID: tl.constexpr,
    DO_ASL: tl.constexpr,
    ASL_VIS_ONLY: tl.constexpr,
    USE_SYNCED_DENOMS: tl.constexpr,
    USE_W9_SCALE: tl.constexpr,
    WRITE_FULL_OCC: tl.constexpr,
    WRITE_OCC: tl.constexpr,
    MULTI_PASS_F: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    z0 = tl.zeros((BLOCK_F,), dtype=tl.float32)
    g_base = tl.load(grad_losses9_ptr) if USE_W9_SCALE else 1.0

    if not MULTI_PASS_F:
        offs = tl.arange(0, BLOCK_F)
        m = offs < N_frames
        base = meta_ptr + offs * _META_F32_COLS_C
        cb = coeffs_out_ptr + offs * 16

        fw = tl.load(base + 15, mask=m, other=0.0)
        vis_fw = tl.load(base + 16, mask=m, other=0.0)
        emp_fw = tl.load(base + 17, mask=m, other=0.0)

        if USE_SYNCED_DENOMS:
            vis_g = tl.load(synced_denoms3_ptr + 0)
            fw_g = tl.load(synced_denoms3_ptr + 1)
            occ_g = tl.load(synced_denoms3_ptr + 2)
            vis_sum = tl.maximum(vis_g, 1.0) * inv_ws
            any_vis = tl.where(vis_g > 0.0, 1.0, 0.0)
            fw_sum = tl.maximum(fw_g, 1.0) * inv_ws
            any_valid = tl.where(fw_g > 0.0, 1.0, 0.0)
            fw_occ_sum = tl.maximum(occ_g, 1.0) * inv_ws
            any_occ = tl.where(occ_g > 0.0, 1.0, 0.0)
            any_emp = tl.where(tl.sum(emp_fw) > 0.0, 1.0, 0.0) * any_valid
        else:
            fw_raw = tl.sum(fw)
            fw_sum = tl.maximum(fw_raw, 1.0)
            any_valid = tl.where(fw_raw > 0.0, 1.0, 0.0)
            vis_raw = tl.sum(vis_fw)
            vis_sum = tl.maximum(vis_raw, 1.0)
            any_vis = tl.where(vis_raw > 0.0, 1.0, 0.0)
            any_emp = tl.where(tl.sum(emp_fw) > 0.0, 1.0, 0.0)
            fw_occ_raw_tmp = tl.sum(tl.load(base + 23, mask=m, other=0.0)) if DO_OCC else 0.0
            fw_occ_sum = tl.maximum(fw_occ_raw_tmp, 1.0)
            any_occ = tl.where(fw_occ_raw_tmp > 0.0, 1.0, 0.0)

        if DO_OHEM:
            g_ohem = (g_base * tl.load(eff_w9_ptr + 0)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 0)
            ohem_den = tl.maximum(tl.load(base + 22, mask=m, other=1.0), 1.0)
            if OHEM_VIS_ONLY:
                c_ohem = g_ohem * (vis_fw / vis_sum * any_vis) / ohem_den
            else:
                c_ohem = g_ohem * (fw / fw_sum * any_valid) / ohem_den
        else:
            c_ohem = z0
        tl.store(cb + 0, c_ohem, mask=m)

        tp = tl.load(base + 2, mask=m, other=0.0) if (DO_TVERSKY or (DO_OCC and OCC_MODE_ID != 0)) else z0
        fp = tl.load(base + 3, mask=m, other=0.0) if (DO_TVERSKY or (DO_OCC and OCC_MODE_ID != 0)) else z0
        fn = tl.load(base + 4, mask=m, other=0.0) if (DO_TVERSKY or (DO_OCC and OCC_MODE_ID != 0)) else z0

        if DO_TVERSKY:
            tv_a = tl.load(tv_alpha_ptr)
            tv_b = tl.load(tv_beta_ptr)
            tv_g = tl.load(tv_gamma_ptr)
            d_eps = tl.load(dice_eps_ptr)
            g_tv_s = (g_base * tl.load(eff_w9_ptr + 2)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 2)
            _, ft_m, num, den = _g20d_focal_tversky(tp, fp, fn, tv_a, tv_b, d_eps, tv_g)
            vis_ok = m & (vis_fw > 0.0) & (any_vis > 0.0)
            g_tv = tl.where(vis_ok, g_tv_s * ft_m * (vis_fw / vis_sum), 0.0)
            inv_d2 = tl.where(vis_ok, g_tv / (den * den), 0.0)
            inv_nz = inv_d2 != 0.0
            tl.store(cb + 1, tl.where(inv_nz, -(den - num) * inv_d2, 0.0), mask=m)
            tl.store(cb + 2, tl.where(inv_nz, tv_a * num * inv_d2, 0.0), mask=m)
            tl.store(cb + 3, tl.where(inv_nz, -tv_b * num * inv_d2, 0.0), mask=m)
        else:
            tl.store(cb + 1, z0, mask=m)
            tl.store(cb + 2, z0, mask=m)
            tl.store(cb + 3, z0, mask=m)

        if DO_BD_TVERSKY:
            btv_a = tl.load(bd_tv_alpha_ptr)
            btv_b = tl.load(bd_tv_beta_ptr)
            btv_g = tl.load(bd_tv_gamma_ptr)
            d_eps_b = tl.load(dice_eps_ptr)
            g_bdtv_s = (g_base * tl.load(eff_w9_ptr + 3)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 3)
            tp_b = tl.load(base + 5, mask=m, other=0.0)
            fp_b = tl.load(base + 6, mask=m, other=0.0)
            fn_b = tl.load(base + 7, mask=m, other=0.0)
            _, bft_m, num_b, den_b = _g20d_focal_tversky(tp_b, fp_b, fn_b, btv_a, btv_b, d_eps_b, btv_g)
            vis_ok_b = m & (vis_fw > 0.0) & (any_vis > 0.0)
            g_bdtv = tl.where(vis_ok_b, g_bdtv_s * bft_m * (vis_fw / vis_sum), 0.0)
            inv_db2 = tl.where(vis_ok_b, g_bdtv / (den_b * den_b), 0.0)
            inv_bnz = inv_db2 != 0.0
            tl.store(cb + 4, tl.where(inv_bnz, -(den_b - num_b) * inv_db2, 0.0), mask=m)
            tl.store(cb + 5, tl.where(inv_bnz, btv_a * num_b * inv_db2, 0.0), mask=m)
            tl.store(cb + 6, tl.where(inv_bnz, -btv_b * num_b * inv_db2, 0.0), mask=m)
        else:
            tl.store(cb + 4, z0, mask=m)
            tl.store(cb + 5, z0, mask=m)
            tl.store(cb + 6, z0, mask=m)

        k_emp_f = tl.maximum(tl.load(base + 30, mask=m, other=1.0), 1.0)
        if DO_EMPTY:
            g_emp = (g_base * tl.load(eff_w9_ptr + 4)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 4)
            c_emp = g_emp * (emp_fw / fw_sum * any_emp) / k_emp_f
        else:
            c_emp = z0
        tl.store(cb + 7, c_emp, mask=m)

        if DO_JOINT_EMPTY:
            g_jemp = (g_base * tl.load(eff_w9_ptr + 5)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 5)
            j_scale = tl.where(m & (emp_fw > 0.0) & (any_emp > 0.0), g_jemp * (emp_fw / fw_sum), 0.0)
            c_jemp = j_scale / k_emp_f
            f_do = tl.load(base + 27, mask=m & (emp_fw > 0.0), other=0.0)
            d_occ = tl.where(m & (emp_fw > 0.0), j_scale * f_do, 0.0)
        else:
            c_jemp = z0
            d_occ = z0
        tl.store(cb + 8, c_jemp, mask=m)

        if DO_OCC:
            occ_pw = tl.load(occ_pw_ptr)
            occ_fg_p = tl.load(occ_fg_pos_ptr) if DO_OCC_FOCAL else 0.0
            occ_fg_n = tl.load(occ_fg_neg_ptr) if (DO_OCC_FOCAL or OCC_MODE_ID != 0) else 0.0
            ia_a = tl.load(occ_ia_alpha_ptr) if (OCC_MODE_ID == 1) else 0.25
            ia_m = tl.load(occ_ia_min_ptr) if (OCC_MODE_ID == 1) else 0.25
            vfl_fl = tl.load(occ_vfl_floor_ptr) if (OCC_MODE_ID == 2) else 0.3
            vfl_al = tl.load(occ_vfl_alpha_ptr) if (OCC_MODE_ID == 2) else 1.0
            iou_eps = tl.load(occ_iou_eps_ptr) if (OCC_MODE_ID != 0) else 1.0e-6
            g_occ = (g_base * tl.load(eff_w9_ptr + 7)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 7)
            fw_occ = tl.load(base + 23, mask=m, other=0.0)
            m_occ = m & (fw_occ > 0.0)
            o_f = tl.load(occ_sub_ptr + offs, mask=m_occ, other=0.0)
            gv = tl.load(base + 12, mask=m_occ, other=0.0)
            occ_scale = tl.where(m_occ & (any_occ > 0.0), g_occ * (fw_occ / fw_occ_sum), 0.0)
            iou_f = tl.minimum(tl.maximum(tp / (tp + fp + fn + iou_eps), 0.0), 1.0) if OCC_MODE_ID != 0 else gv
            _, d_occ_term = _g20d_occ_val_and_grad(
                o_f, gv, iou_f, occ_pw, occ_fg_p, occ_fg_n, ia_a, ia_m, vfl_fl, vfl_al,
                OCC_MODE_ID=OCC_MODE_ID, DO_OCC_FOCAL=DO_OCC_FOCAL,
            )
            d_occ = d_occ + tl.where(m_occ, occ_scale * d_occ_term, 0.0)

        if WRITE_OCC:
            if WRITE_FULL_OCC:
                b_f = offs // T_sub
                t_f = offs - b_f * T_sub
                t_full = T_sub + 1
                tl.store(d_occ_out_ptr + b_f * t_full + (t_f + 1), d_occ.to(d_occ_out_ptr.dtype.element_ty), mask=m)
                b_m = offs < (N_frames // T_sub)
                tl.store(d_occ_out_ptr + offs * t_full, tl.zeros((BLOCK_F,), dtype=d_occ_out_ptr.dtype.element_ty), mask=b_m)
            else:
                tl.store(d_occ_out_ptr + offs, d_occ.to(d_occ_out_ptr.dtype.element_ty), mask=m)

        if DO_LOVASZ:
            g_lov = (g_base * tl.load(eff_w9_ptr + 1)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 1)
            c_lov = g_lov * (vis_fw / vis_sum * any_vis)
        else:
            c_lov = z0
        tl.store(cb + 9, c_lov, mask=m)

        if DO_DIST:
            g_dist = (g_base * tl.load(eff_w9_ptr + 6)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 6)
            min_px = tl.maximum(tl.load(dist_min_px_ptr), 1.0)
            d_area = tl.load(base + 18, mask=m, other=0.0)
            has_d = tl.where(d_area >= min_px, 1.0, 0.0)
            base_c = g_dist * (has_d * fw / fw_sum * any_valid)
            inv_area = 1.0 / tl.maximum(d_area, min_px)
            if DO_DIST_TOPK:
                k_dist_v = tl.load(dist_topk_k_ptr).to(tl.int32)
                d_blend = tl.minimum(tl.maximum(tl.load(dist_topk_blend_ptr), 0.0), 1.0)
                use_tk = (
                    (k_dist_v > 0)
                    & (d_blend > 0.0)
                    & (tl.load(imeta_ptr + offs * _META_I32_COLS_C + 16, mask=m, other=0) != 0)
                )
                k_d_f = tl.maximum(tl.load(base + 33, mask=m, other=1.0), 1.0)
                c_dist = tl.where(use_tk, base_c * (1.0 - d_blend) * inv_area, base_c * inv_area)
                c_dist_tk = tl.where(use_tk, base_c * d_blend / k_d_f, 0.0)
            else:
                c_dist = base_c * inv_area
                c_dist_tk = z0
        else:
            c_dist = z0
            c_dist_tk = z0
        tl.store(cb + 10, c_dist, mask=m)
        tl.store(cb + 11, c_dist_tk, mask=m)

        if DO_ASL:
            g_asl = (g_base * tl.load(eff_w9_ptr + 8)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 8)
            asl_den = tl.maximum(tl.load(base + 35, mask=m, other=1.0), 1.0)
            if ASL_VIS_ONLY:
                c_asl = g_asl * (vis_fw / vis_sum * any_vis) / asl_den
            else:
                c_asl = g_asl * (fw / fw_sum * any_valid) / asl_den
        else:
            c_asl = z0
        tl.store(cb + 12, c_asl, mask=m)
    else:
        fw_raw = 0.0
        vis_raw = 0.0
        emp_raw = 0.0
        fw_occ_raw = 0.0
        for start in range(0, N_frames, BLOCK_F):
            offs = start + tl.arange(0, BLOCK_F)
            m = offs < N_frames
            base = meta_ptr + offs * _META_F32_COLS_C
            fw_raw += tl.sum(tl.load(base + 15, mask=m, other=0.0))
            vis_raw += tl.sum(tl.load(base + 16, mask=m, other=0.0))
            emp_raw += tl.sum(tl.load(base + 17, mask=m, other=0.0))
            if DO_OCC:
                fw_occ_raw += tl.sum(tl.load(base + 23, mask=m, other=0.0))

        if USE_SYNCED_DENOMS:
            vis_g = tl.load(synced_denoms3_ptr + 0)
            fw_g = tl.load(synced_denoms3_ptr + 1)
            occ_g = tl.load(synced_denoms3_ptr + 2)
            vis_sum = tl.maximum(vis_g, 1.0) * inv_ws
            any_vis = tl.where(vis_g > 0.0, 1.0, 0.0)
            fw_sum = tl.maximum(fw_g, 1.0) * inv_ws
            any_valid = tl.where(fw_g > 0.0, 1.0, 0.0)
            fw_occ_sum = tl.maximum(occ_g, 1.0) * inv_ws
            any_occ = tl.where(occ_g > 0.0, 1.0, 0.0)
            any_emp = tl.where(emp_raw > 0.0, 1.0, 0.0) * any_valid
        else:
            fw_sum = tl.maximum(fw_raw, 1.0)
            any_valid = tl.where(fw_raw > 0.0, 1.0, 0.0)
            vis_sum = tl.maximum(vis_raw, 1.0)
            any_vis = tl.where(vis_raw > 0.0, 1.0, 0.0)
            any_emp = tl.where(emp_raw > 0.0, 1.0, 0.0)
            fw_occ_sum = tl.maximum(fw_occ_raw, 1.0)
            any_occ = tl.where(fw_occ_raw > 0.0, 1.0, 0.0)

        tv_a = tl.load(tv_alpha_ptr)
        tv_b = tl.load(tv_beta_ptr)
        tv_g = tl.load(tv_gamma_ptr)
        btv_a = tl.load(bd_tv_alpha_ptr)
        btv_b = tl.load(bd_tv_beta_ptr)
        btv_g = tl.load(bd_tv_gamma_ptr)
        d_eps = tl.load(dice_eps_ptr)
        occ_pw = tl.load(occ_pw_ptr) if DO_OCC else 1.0
        occ_fg_p = tl.load(occ_fg_pos_ptr) if (DO_OCC and DO_OCC_FOCAL) else 0.0
        occ_fg_n = tl.load(occ_fg_neg_ptr) if (DO_OCC and (DO_OCC_FOCAL or OCC_MODE_ID != 0)) else 0.0
        ia_a = tl.load(occ_ia_alpha_ptr) if (DO_OCC and OCC_MODE_ID == 1) else 0.25
        ia_m = tl.load(occ_ia_min_ptr) if (DO_OCC and OCC_MODE_ID == 1) else 0.25
        vfl_fl = tl.load(occ_vfl_floor_ptr) if (DO_OCC and OCC_MODE_ID == 2) else 0.3
        vfl_al = tl.load(occ_vfl_alpha_ptr) if (DO_OCC and OCC_MODE_ID == 2) else 1.0
        iou_eps = tl.load(occ_iou_eps_ptr) if (DO_OCC and OCC_MODE_ID != 0) else 1.0e-6

        g_ohem = ((g_base * tl.load(eff_w9_ptr + 0)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 0)) if DO_OHEM else 0.0
        g_tv_s = ((g_base * tl.load(eff_w9_ptr + 2)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 2)) if DO_TVERSKY else 0.0
        g_bdtv_s = ((g_base * tl.load(eff_w9_ptr + 3)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 3)) if DO_BD_TVERSKY else 0.0
        g_emp = ((g_base * tl.load(eff_w9_ptr + 4)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 4)) if DO_EMPTY else 0.0
        g_jemp = ((g_base * tl.load(eff_w9_ptr + 5)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 5)) if DO_JOINT_EMPTY else 0.0
        g_occ = ((g_base * tl.load(eff_w9_ptr + 7)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 7)) if DO_OCC else 0.0
        g_lov = ((g_base * tl.load(eff_w9_ptr + 1)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 1)) if DO_LOVASZ else 0.0
        g_dist = ((g_base * tl.load(eff_w9_ptr + 6)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 6)) if DO_DIST else 0.0
        g_asl = ((g_base * tl.load(eff_w9_ptr + 8)) if USE_W9_SCALE else tl.load(grad_losses9_ptr + 8)) if DO_ASL else 0.0
        n_batches = N_frames // T_sub
        t_full = T_sub + 1
        z0_occ = tl.zeros((BLOCK_F,), dtype=d_occ_out_ptr.dtype.element_ty) if (WRITE_OCC and WRITE_FULL_OCC) else z0

        for start in range(0, N_frames, BLOCK_F):
            offs = start + tl.arange(0, BLOCK_F)
            m = offs < N_frames
            base = meta_ptr + offs * _META_F32_COLS_C
            cb = coeffs_out_ptr + offs * 16

            fw = tl.load(base + 15, mask=m, other=0.0)
            vis_fw = tl.load(base + 16, mask=m, other=0.0)
            emp_fw = tl.load(base + 17, mask=m, other=0.0)

            if DO_OHEM:
                ohem_den = tl.maximum(tl.load(base + 22, mask=m, other=1.0), 1.0)
                if OHEM_VIS_ONLY:
                    c_ohem = g_ohem * (vis_fw / vis_sum * any_vis) / ohem_den
                else:
                    c_ohem = g_ohem * (fw / fw_sum * any_valid) / ohem_den
            else:
                c_ohem = z0
            tl.store(cb + 0, c_ohem, mask=m)

            tp = tl.load(base + 2, mask=m, other=0.0) if (DO_TVERSKY or (DO_OCC and OCC_MODE_ID != 0)) else z0
            fp = tl.load(base + 3, mask=m, other=0.0) if (DO_TVERSKY or (DO_OCC and OCC_MODE_ID != 0)) else z0
            fn = tl.load(base + 4, mask=m, other=0.0) if (DO_TVERSKY or (DO_OCC and OCC_MODE_ID != 0)) else z0

            if DO_TVERSKY:
                _, ft_m, num, den = _g20d_focal_tversky(tp, fp, fn, tv_a, tv_b, d_eps, tv_g)
                vis_ok = m & (vis_fw > 0.0) & (any_vis > 0.0)
                g_tv = tl.where(vis_ok, g_tv_s * ft_m * (vis_fw / vis_sum), 0.0)
                inv_d2 = tl.where(vis_ok, g_tv / (den * den), 0.0)
                inv_nz = inv_d2 != 0.0
                tl.store(cb + 1, tl.where(inv_nz, -(den - num) * inv_d2, 0.0), mask=m)
                tl.store(cb + 2, tl.where(inv_nz, tv_a * num * inv_d2, 0.0), mask=m)
                tl.store(cb + 3, tl.where(inv_nz, -tv_b * num * inv_d2, 0.0), mask=m)
            else:
                tl.store(cb + 1, z0, mask=m)
                tl.store(cb + 2, z0, mask=m)
                tl.store(cb + 3, z0, mask=m)

            if DO_BD_TVERSKY:
                tp_b = tl.load(base + 5, mask=m, other=0.0)
                fp_b = tl.load(base + 6, mask=m, other=0.0)
                fn_b = tl.load(base + 7, mask=m, other=0.0)
                _, bft_m, num_b, den_b = _g20d_focal_tversky(tp_b, fp_b, fn_b, btv_a, btv_b, d_eps, btv_g)
                vis_ok_b = m & (vis_fw > 0.0) & (any_vis > 0.0)
                g_bdtv = tl.where(vis_ok_b, g_bdtv_s * bft_m * (vis_fw / vis_sum), 0.0)
                inv_db2 = tl.where(vis_ok_b, g_bdtv / (den_b * den_b), 0.0)
                inv_bnz = inv_db2 != 0.0
                tl.store(cb + 4, tl.where(inv_bnz, -(den_b - num_b) * inv_db2, 0.0), mask=m)
                tl.store(cb + 5, tl.where(inv_bnz, btv_a * num_b * inv_db2, 0.0), mask=m)
                tl.store(cb + 6, tl.where(inv_bnz, -btv_b * num_b * inv_db2, 0.0), mask=m)
            else:
                tl.store(cb + 4, z0, mask=m)
                tl.store(cb + 5, z0, mask=m)
                tl.store(cb + 6, z0, mask=m)

            k_emp_f = tl.maximum(tl.load(base + 30, mask=m, other=1.0), 1.0)
            c_emp = (g_emp * (emp_fw / fw_sum * any_emp) / k_emp_f) if DO_EMPTY else z0
            tl.store(cb + 7, c_emp, mask=m)

            if DO_JOINT_EMPTY:
                j_scale = tl.where(m & (emp_fw > 0.0) & (any_emp > 0.0), g_jemp * (emp_fw / fw_sum), 0.0)
                c_jemp = j_scale / k_emp_f
                f_do = tl.load(base + 27, mask=m & (emp_fw > 0.0), other=0.0)
                d_occ = tl.where(m & (emp_fw > 0.0), j_scale * f_do, 0.0)
            else:
                c_jemp = z0
                d_occ = z0
            tl.store(cb + 8, c_jemp, mask=m)

            if DO_OCC:
                fw_occ = tl.load(base + 23, mask=m, other=0.0)
                m_occ = m & (fw_occ > 0.0)
                o_f = tl.load(occ_sub_ptr + offs, mask=m_occ, other=0.0)
                gv = tl.load(base + 12, mask=m_occ, other=0.0)
                occ_scale = tl.where(m_occ & (any_occ > 0.0), g_occ * (fw_occ / fw_occ_sum), 0.0)
                iou_f = tl.minimum(tl.maximum(tp / (tp + fp + fn + iou_eps), 0.0), 1.0) if OCC_MODE_ID != 0 else gv
                _, d_occ_term = _g20d_occ_val_and_grad(
                    o_f, gv, iou_f, occ_pw, occ_fg_p, occ_fg_n, ia_a, ia_m, vfl_fl, vfl_al,
                    OCC_MODE_ID=OCC_MODE_ID, DO_OCC_FOCAL=DO_OCC_FOCAL,
                )
                d_occ = d_occ + tl.where(m_occ, occ_scale * d_occ_term, 0.0)

            if WRITE_OCC:
                if WRITE_FULL_OCC:
                    b_f = offs // T_sub
                    t_f = offs - b_f * T_sub
                    tl.store(d_occ_out_ptr + b_f * t_full + (t_f + 1), d_occ.to(d_occ_out_ptr.dtype.element_ty), mask=m)
                    b_m = offs < n_batches
                    tl.store(d_occ_out_ptr + offs * t_full, z0_occ, mask=b_m)
                else:
                    tl.store(d_occ_out_ptr + offs, d_occ.to(d_occ_out_ptr.dtype.element_ty), mask=m)

            c_lov = (g_lov * (vis_fw / vis_sum * any_vis)) if DO_LOVASZ else z0
            tl.store(cb + 9, c_lov, mask=m)

            if DO_DIST:
                min_px = tl.maximum(tl.load(dist_min_px_ptr), 1.0)
                d_area = tl.load(base + 18, mask=m, other=0.0)
                has_d = tl.where(d_area >= min_px, 1.0, 0.0)
                base_c = g_dist * (has_d * fw / fw_sum * any_valid)
                inv_area = 1.0 / tl.maximum(d_area, min_px)
                if DO_DIST_TOPK:
                    k_dist_v = tl.load(dist_topk_k_ptr).to(tl.int32)
                    d_blend = tl.minimum(tl.maximum(tl.load(dist_topk_blend_ptr), 0.0), 1.0)
                    use_tk = (
                        (k_dist_v > 0)
                        & (d_blend > 0.0)
                        & (tl.load(imeta_ptr + offs * _META_I32_COLS_C + 16, mask=m, other=0) != 0)
                    )
                    k_d_f = tl.maximum(tl.load(base + 33, mask=m, other=1.0), 1.0)
                    c_dist = tl.where(use_tk, base_c * (1.0 - d_blend) * inv_area, base_c * inv_area)
                    c_dist_tk = tl.where(use_tk, base_c * d_blend / k_d_f, 0.0)
                else:
                    c_dist = base_c * inv_area
                    c_dist_tk = z0
            else:
                c_dist = z0
                c_dist_tk = z0
            tl.store(cb + 10, c_dist, mask=m)
            tl.store(cb + 11, c_dist_tk, mask=m)

            if DO_ASL:
                asl_den = tl.maximum(tl.load(base + 35, mask=m, other=1.0), 1.0)
                if ASL_VIS_ONLY:
                    c_asl = g_asl * (vis_fw / vis_sum * any_vis) / asl_den
                else:
                    c_asl = g_asl * (fw / fw_sum * any_valid) / asl_den
            else:
                c_asl = z0
            tl.store(cb + 12, c_asl, mask=m)


@triton.jit
def _g20d_pixel_bwd_fused_kernel(
    logits_ptr,
    targets_ptr,
    ign_ptr,
    vf_ptr,
    band_u8_ptr,
    dist_clean_u8_ptr,
    dist_raw_ptr,
    occ_sub_ptr,
    meta_ptr,
    imeta_ptr,
    coeffs_ptr,        # [N_frames, 16] fp32
    d_logits_out_ptr,
    pos_w_ptr,
    bd_w_ptr,
    ls_ptr,
    emp_margin_ptr,
    emp_tau_ptr,
    dist_margin_ptr,
    dist_gamma_ptr,
    asl_alpha_ptr,
    asl_gp_ptr,
    asl_gn_ptr,
    asl_m_ptr,
    asl_eps1_ptr,
    H,
    W,
    T_sub,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    stride_db,
    stride_dt,
    stride_dh,
    stride_dw,
    stride_dlb,
    stride_dlt,
    stride_dlh,
    stride_dlw,
    HAS_IGN: tl.constexpr,
    HAS_BAND: tl.constexpr,
    NEED_OHEM_BAND: tl.constexpr,
    NEED_BD_TVERSKY: tl.constexpr,
    USE_LABEL_SMOOTH: tl.constexpr,
    DO_OHEM: tl.constexpr,
    DO_ASL: tl.constexpr,
    NEED_ASL_BAND: tl.constexpr,
    USE_ASL_MARGIN: tl.constexpr,
    DO_TVERSKY: tl.constexpr,
    DO_Z: tl.constexpr,
    DO_JOINT_EMPTY: tl.constexpr,
    USE_EMP_SOFTCAP: tl.constexpr,
    DO_DIST: tl.constexpr,
    DO_DIST_TOPK: tl.constexpr,
    DIST_R0: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)

    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    ib = (oh < H)[:, None] & (ow < W)[None, :]
    flat_idx = oh[:, None] * W + ow[None, :]

    vf_f = tl.load(vf_ptr + pf)
    if HAS_IGN:
        ign_raw = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=ib,
            other=1.0,
        ).to(tl.float32)
        ign_c = tl.where(ign_raw == ign_raw, tl.minimum(tl.maximum(ign_raw, 0.0), 1.0), 1.0)
        pv = tl.where(ib, 1.0 - ign_c, 0.0) * vf_f
        pv_eff = tl.where(ib & (pv > 0.0), pv, 0.0)
    else:
        pv_eff = tl.where(ib & (vf_f > 0.0), 1.0, 0.0)

    z_raw = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + oh[:, None] * stride_lh + ow[None, :] * stride_lw,
        mask=ib,
        other=0.0,
    ).to(tl.float32)
    y_raw = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + oh[:, None] * stride_th + ow[None, :] * stride_tw,
        mask=ib,
        other=0.0,
    ).to(tl.float32)
    z = tl.where(pv_eff > 0.0, z_raw, 0.0)
    y = tl.where(pv_eff > 0.0, y_raw, 0.0)

    if HAS_BAND:
        band = tl.load(band_u8_ptr + pf * (H * W) + flat_idx, mask=ib, other=0).to(tl.float32) * (1.0 / 255.0)
    else:
        band = tl.zeros((BH, BW), dtype=tl.float32)

    p = tl.sigmoid(z)
    dz = tl.zeros((BH, BW), dtype=tl.float32)
    cb = coeffs_ptr + pf * 16
    m_base = meta_ptr + pf * _META_F32_COLS_C
    i_base = imeta_ptr + pf * _META_I32_COLS_C

    if DO_OHEM:
        c_ohem = tl.load(cb + 0)
        if c_ohem != 0.0:
            if USE_LABEL_SMOOTH:
                ls = tl.load(ls_ptr)
                gv = tl.load(m_base + 12)
                t_bce = tl.where(gv > 0.5, y * (1.0 - ls) + 0.5 * ls, y)
            else:
                t_bce = y
            if NEED_OHEM_BAND:
                bd_w = tl.load(bd_w_ptr)
                pix_w = (1.0 + bd_w * band) * pv_eff
            else:
                pix_w = pv_eff
            pos_w = tl.load(pos_w_ptr)
            if tl.load(i_base + 2) != 0:
                score = _q4_bce_pw(z, t_bce, pos_w) * pix_w
                score_ok = (pv_eff > 0.5) & (score == score) & (score < 3.0e38)
                u20 = (_q4_nonneg_f2u32(tl.where(score_ok, score, 0.0)) >> 11).to(tl.int32)
                tau20 = tl.load(i_base + 3)
                alpha_tie = tl.load(m_base + 21)
                sel_w = tl.where(
                    score_ok,
                    tl.where(u20 > tau20, 1.0, tl.where(u20 == tau20, alpha_tie, 0.0)),
                    0.0,
                )
            else:
                sel_w = tl.where(ib, 1.0, 0.0)
            dz += (c_ohem * pix_w * sel_w) * _q4_bce_pw_grad(p, t_bce, pos_w)

    if DO_ASL:
        c_asl = tl.load(cb + 12)
        if c_asl != 0.0:
            a_al = tl.load(asl_alpha_ptr)
            a_gp = tl.load(asl_gp_ptr)
            a_gn = tl.load(asl_gn_ptr)
            a_m = tl.load(asl_m_ptr)
            a_e1 = tl.load(asl_eps1_ptr)
            if NEED_ASL_BAND:
                bd_w_a = tl.load(bd_w_ptr)
                pw_asl = (1.0 + bd_w_a * band) * pv_eff
            else:
                pw_asl = pv_eff
            dz += (c_asl * pw_asl) * _g20d_asl_grad(z, y, a_al, a_gp, a_gn, a_m, a_e1, USE_ASL_MARGIN=USE_ASL_MARGIN)

    if DO_TVERSKY | NEED_BD_TVERSKY:
        dp = tl.zeros((BH, BW), dtype=tl.float32)
        if DO_TVERSKY:
            c_tp = tl.load(cb + 1)
            c_fp = tl.load(cb + 2)
            c_fn = tl.load(cb + 3)
            if (tl.abs(c_tp) + tl.abs(c_fp) + tl.abs(c_fn)) > 0.0:
                if HAS_IGN:
                    dp += c_tp * (y * pv_eff * pv_eff) + c_fp * ((1.0 - y) * pv_eff) + c_fn * (y * pv_eff)
                else:
                    dp += (c_tp + c_fn) * y + c_fp * (1.0 - y)
        if NEED_BD_TVERSKY:
            c_tp_b = tl.load(cb + 4)
            c_fp_b = tl.load(cb + 5)
            c_fn_b = tl.load(cb + 6)
            if (tl.abs(c_tp_b) + tl.abs(c_fp_b) + tl.abs(c_fn_b)) > 0.0:
                dp += (band * pv_eff) * ((c_tp_b + c_fn_b) * y + c_fp_b * (1.0 - y))
        dz += tl.where((pv_eff > 0.0) & (dp != 0.0), (p * (1.0 - p)) * dp, 0.0)

    if DO_Z:
        z_mode = tl.load(i_base + 6)
        if z_mode != 0:
            c_emp = tl.load(cb + 7)
            c_jemp = tl.load(cb + 8) if DO_JOINT_EMPTY else 0.0
            if (tl.abs(c_emp) + tl.abs(c_jemp)) > 0.0:
                z_ok = (pv_eff > 0.5) & (z == z)
                if z_mode == 1:
                    sel_z = tl.where(z_ok, 1.0, 0.0)
                else:
                    z_m = tl.where(z_ok, z, -1.0e4)
                    uz20 = (_q4_f2mono(z_m) >> 12).to(tl.int32)
                    tau20_z = tl.load(i_base + 7)
                    alpha_z = tl.load(m_base + 25)
                    sel_z = tl.where(
                        z_ok,
                        tl.where(uz20 > tau20_z, 1.0, tl.where(uz20 == tau20_z, alpha_z, 0.0)),
                        0.0,
                    )
                emp_m = tl.load(emp_margin_ptr)
                emp_tau = tl.load(emp_tau_ptr) if USE_EMP_SOFTCAP else 0.0
                if c_emp != 0.0:
                    dz += tl.where(sel_z > 0.0, (c_emp * sel_z) * _g20d_softcap_sp_grad(z + emp_m, emp_tau, USE_SOFTCAP=USE_EMP_SOFTCAP), 0.0)
                if DO_JOINT_EMPTY and (c_jemp != 0.0):
                    o_f = tl.load(occ_sub_ptr + pf)
                    _, dz_j, _ = _g20d_joint_empty_val_and_grad(
                        z, o_f, emp_m, emp_tau, USE_SOFTCAP=USE_EMP_SOFTCAP, NEED_VAL=False, NEED_DO=False
                    )
                    dz += tl.where(sel_z > 0.0, (c_jemp * sel_z) * dz_j, 0.0)

    if DO_DIST:
        c_dist = tl.load(cb + 10)
        c_dist_tk = tl.load(cb + 11) if DO_DIST_TOPK else 0.0
        if (tl.abs(c_dist) + tl.abs(c_dist_tk)) > 0.0:
            if DIST_R0:
                sv = tl.load(
                    dist_raw_ptr + b * stride_db + t * stride_dt + oh[:, None] * stride_dh + ow[None, :] * stride_dw,
                    mask=ib,
                    other=0.0,
                ).to(tl.float32)
                dc = tl.where((pv_eff > 0.0) & (sv > 0.5) & (y <= 0.5), pv_eff, 0.0)
            else:
                dc_u8 = tl.load(dist_clean_u8_ptr + pf * (H * W) + flat_idx, mask=ib, other=0)
                dc = tl.where((pv_eff > 0.0) & (dc_u8 != 0), pv_eff, 0.0)
            dist_m = tl.load(dist_margin_ptr)
            dist_g = tl.load(dist_gamma_ptr)
            p_g = tl.where(dist_g > 0.0, tl.exp(-dist_g * _q4_softplus(-z)), 1.0)
            sp_d = _q4_softplus(z + dist_m)
            if DO_DIST_TOPK and (c_dist_tk != 0.0):
                ell_d = p_g * sp_d
                dist_ok = (dc > 0.5) & (ell_d == ell_d) & (ell_d < 3.0e38)
                u20_d = (_q4_nonneg_f2u32(tl.where(dist_ok, ell_d, 0.0)) >> 11).to(tl.int32)
                tau20_d = tl.load(i_base + 17)
                alpha_d = tl.load(m_base + 32)
                sel_d = tl.where(
                    dist_ok,
                    tl.where(u20_d > tau20_d, 1.0, tl.where(u20_d == tau20_d, alpha_d, 0.0)),
                    0.0,
                )
                w_dist = c_dist * dc + c_dist_tk * sel_d
            else:
                w_dist = c_dist * dc
            dz += tl.where(w_dist != 0.0, w_dist * (p_g * (dist_g * (1.0 - p) * sp_d + tl.sigmoid(z + dist_m))), 0.0)

    dz = tl.where(pv_eff > 0.0, dz, 0.0)
    tl.store(
        d_logits_out_ptr + b * stride_dlb + t * stride_dlt + oh[:, None] * stride_dlh + ow[None, :] * stride_dlw,
        dz.to(d_logits_out_ptr.dtype.element_ty),
        mask=ib,
    )


@triton.jit
def _g20d_lovasz_nonatomic_scatter_kernel(
    d_logits_ptr,
    idx_sorted_ptr,
    dz_sorted_ptr,
    coeffs_ptr,        # [N_frames, 16] fp32 (c_lov at col 9!)
    T_sub,
    stride_dlb,
    stride_dlt,
    K_cap,
    BLOCK_K: tl.constexpr,
):
    pk = tl.program_id(0)
    pf = tl.program_id(1)
    c_lov = tl.load(coeffs_ptr + pf * 16 + 9)
    if c_lov == 0.0:
        return
    offs = pk * BLOCK_K + tl.arange(0, BLOCK_K)
    m = offs < K_cap
    src = pf * K_cap + offs
    pidx = tl.load(idx_sorted_ptr + src, mask=m, other=-1)
    active = m & (pidx >= 0)
    g = tl.load(dz_sorted_ptr + src, mask=active, other=0.0) * c_lov
    active = active & (g != 0.0)
    b = pf // T_sub
    t = pf - b * T_sub
    dst = d_logits_ptr + b * stride_dlb + t * stride_dlt + pidx
    old = tl.load(dst, mask=active, other=0.0).to(tl.float32)
    tl.store(dst, (old + g).to(d_logits_ptr.dtype.element_ty), mask=active)


# ---------------------------------------------------------------------------
# Kernel Family 2: Gen 20D Lightweight V2 (`t=0` recon & `aux_mask_logits`)
# ---------------------------------------------------------------------------
@triton.jit
def _g20d_lw_fwd_tile_kernel(
    logits_ptr,
    targets_ptr,
    ign_ptr,
    vf_ptr,
    gt_vis_in_ptr,
    tile_stats_ptr,    # [N_frames, N_TILES, 10] fp32
    hist_z1_ptr,
    pos_w_ptr,
    ls_ptr,
    emp_margin_ptr,
    emp_tau_ptr,
    asl_alpha_ptr,
    asl_gp_ptr,
    asl_gn_ptr,
    asl_m_ptr,
    asl_eps1_ptr,
    H,
    W,
    T_sub,
    N_TILES,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    HAS_IGN: tl.constexpr,
    DO_OHEM: tl.constexpr,
    USE_LABEL_SMOOTH: tl.constexpr,
    DO_ASL: tl.constexpr,
    USE_ASL_MARGIN: tl.constexpr,
    COMPUTE_FULL_EMP: tl.constexpr,
    USE_EMP_SOFTCAP: tl.constexpr,
    NEED_Z_HIST: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    ib = (oh < H)[:, None] & (ow < W)[None, :]

    vf_f = tl.load(vf_ptr + pf)
    frame_active = vf_f > 0.0
    if HAS_IGN:
        ign_raw = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=ib,
            other=1.0,
        ).to(tl.float32)
        ign_c = tl.where(ign_raw == ign_raw, tl.minimum(tl.maximum(ign_raw, 0.0), 1.0), 1.0)
        v_pix = tl.where(ib, 1.0 - ign_c, 0.0)
        pv = v_pix * vf_f
        pv_eff = tl.where(ib & (pv > 0.0), pv, 0.0)
        is_valid = ib & (pv > 0.5)
        pix_active = ib & (pv_eff > 0.0)
    else:
        pix_active = ib & frame_active
        pv_eff = tl.where(pix_active, 1.0, 0.0)
        is_valid = pix_active

    z = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + oh[:, None] * stride_lh + ow[None, :] * stride_lw,
        mask=pix_active,
        other=0.0,
    ).to(tl.float32)
    y = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + oh[:, None] * stride_th + ow[None, :] * stride_tw,
        mask=pix_active,
        other=0.0,
    ).to(tl.float32)

    p = tl.sigmoid(z)
    tid = py * tl.num_programs(0) + px
    ts = tile_stats_ptr + (pf * N_TILES + tid) * 10

    if HAS_IGN:
        p_m = tl.where(pix_active, p * pv_eff, 0.0)
        t_m = tl.where(pix_active, y * pv_eff, 0.0)
        tl.store(ts + 0, tl.sum(t_m))
        tl.store(ts + 1, tl.sum(pv_eff))
        tl.store(ts + 2, tl.sum(tl.where(pix_active, p_m * t_m, 0.0)))
        tl.store(ts + 3, tl.sum(tl.where(pix_active, p_m * (1.0 - y), 0.0)))
        tl.store(ts + 4, tl.sum(tl.where(pix_active, (1.0 - p) * t_m, 0.0)))
    else:
        tl.store(ts + 0, tl.sum(tl.where(pix_active, y, 0.0)))
        tl.store(ts + 1, tl.sum(pv_eff))
        tl.store(ts + 2, tl.sum(tl.where(pix_active, p * y, 0.0)))
        tl.store(ts + 3, tl.sum(tl.where(pix_active, p * (1.0 - y), 0.0)))
        tl.store(ts + 4, tl.sum(tl.where(pix_active, (1.0 - p) * y, 0.0)))

    if DO_OHEM:
        if USE_LABEL_SMOOTH:
            ls = tl.load(ls_ptr)
            gv = tl.load(gt_vis_in_ptr + pf)
            t_bce = tl.where(gv > 0.5, y * (1.0 - ls) + 0.5 * ls, y)
        else:
            t_bce = y
        pos_w = tl.load(pos_w_ptr)
        bce = tl.where(pix_active, _q4_bce_pw(z, t_bce, pos_w) * pv_eff, 0.0)
        tl.store(ts + 5, tl.sum(bce))
        tl.store(ts + 6, tl.sum(pv_eff))
    else:
        tl.store(ts + 5, 0.0)
        tl.store(ts + 6, tl.sum(pv_eff))

    if DO_ASL:
        a_al = tl.load(asl_alpha_ptr)
        a_gp = tl.load(asl_gp_ptr)
        a_gn = tl.load(asl_gn_ptr)
        a_m = tl.load(asl_m_ptr)
        a_e1 = tl.load(asl_eps1_ptr)
        asl_v = _g20d_asl_val(z, y, a_al, a_gp, a_gn, a_m, a_e1, USE_ASL_MARGIN=USE_ASL_MARGIN)
        tl.store(ts + 8, tl.sum(tl.where(pix_active, asl_v * pv_eff, 0.0)))
        tl.store(ts + 9, tl.sum(pv_eff))
    else:
        tl.store(ts + 8, 0.0)
        tl.store(ts + 9, 0.0)

    if COMPUTE_FULL_EMP:
        emp_m = tl.load(emp_margin_ptr)
        emp_tau = tl.load(emp_tau_ptr) if USE_EMP_SOFTCAP else 0.0
        z_m = tl.where(is_valid & (z == z), z, -1.0e4)
        sp = _g20d_softcap_sp_val(z_m + emp_m, emp_tau, USE_SOFTCAP=USE_EMP_SOFTCAP)
        tl.store(ts + 7, tl.sum(tl.where(ib, sp, 0.0)))
    else:
        tl.store(ts + 7, 0.0)
        if NEED_Z_HIST:
            z_m = tl.where(is_valid & (z == z), z, -1.0e4)
            b1_z = tl.minimum((_q4_f2mono(z_m) >> 22).to(tl.int32), _NBINS_C - 1)
            bins = tl.arange(0, _NBINS_C)
            N_ELEM: tl.constexpr = BH * BW
            pk_z = tl.reshape(b1_z | tl.where(ib, 1024, 0), (N_ELEM,))
            h_z = tl.histogram(pk_z & 1023, _NBINS_C, mask=(pk_z & 1024) != 0)
            tl.atomic_add(hist_z1_ptr + pf * _NBINS_C + bins, h_z, mask=h_z > 0)


@triton.jit
def _g20d_lw_reduce_l1_kernel(
    tile_stats_ptr,
    hist_z1_ptr,
    vf_ptr,
    sw_ptr,
    gt_vis_ov_ptr,
    scale_w_ov_ptr,
    scale_beta_ptr,
    scale_ref_ptr,
    scale_min_ptr,
    scale_max_ptr,
    lw_meta_ptr,       # [N_frames, 16] fp32
    lw_imeta_ptr,      # [N_frames, 6] int32
    HW,
    T_sub,
    N_TILES,
    k_emp,
    HAS_IGN: tl.constexpr,
    HAS_GT_VIS_OV: tl.constexpr,
    HAS_SCALE_W_OV: tl.constexpr,
    DO_EMPTY: tl.constexpr,
    DO_ASL: tl.constexpr,
    COMPUTE_FULL_EMP: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    f = tl.program_id(0)
    b = f // T_sub
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    s4 = 0.0
    s5 = 0.0
    s6 = 0.0
    s7 = 0.0
    s8 = 0.0
    s9 = 0.0
    t_row = tile_stats_ptr + f * N_TILES * 10
    for start in range(0, N_TILES, BLOCK_T):
        offs = start + tl.arange(0, BLOCK_T)
        m = offs < N_TILES
        p = t_row + offs * 10
        s0 += tl.sum(tl.load(p + 0, mask=m, other=0.0))
        s1 += tl.sum(tl.load(p + 1, mask=m, other=0.0))
        s2 += tl.sum(tl.load(p + 2, mask=m, other=0.0))
        s3 += tl.sum(tl.load(p + 3, mask=m, other=0.0))
        s4 += tl.sum(tl.load(p + 4, mask=m, other=0.0))
        s5 += tl.sum(tl.load(p + 5, mask=m, other=0.0))
        s6 += tl.sum(tl.load(p + 6, mask=m, other=0.0))
        s7 += tl.sum(tl.load(p + 7, mask=m, other=0.0))
        if DO_ASL:
            s8 += tl.sum(tl.load(p + 8, mask=m, other=0.0))
            s9 += tl.sum(tl.load(p + 9, mask=m, other=0.0))

    vf_f = tl.load(vf_ptr + f)
    sw_b = tl.load(sw_ptr + b)
    if HAS_IGN:
        valid_cnt = s1
        has_vp = tl.where(valid_cnt > 0.0, 1.0, 0.0) * vf_f
    else:
        valid_cnt = HW.to(tl.float32)
        has_vp = vf_f

    if HAS_GT_VIS_OV:
        gt_vis = tl.load(gt_vis_ov_ptr + f)
    else:
        gt_vis = tl.where(s0 > 0.5, 1.0, 0.0)

    if HAS_SCALE_W_OV:
        scale_w = tl.load(scale_w_ov_ptr + f)
    else:
        s_beta = tl.load(scale_beta_ptr)
        if s_beta > 0.0:
            s_ref = tl.load(scale_ref_ptr)
            s_min = tl.load(scale_min_ptr)
            s_max = tl.load(scale_max_ptr)
            area_frac = tl.maximum(s0 / tl.maximum(valid_cnt, 1.0), s_min)
            sw_raw = tl.exp(s_beta * tl.log(s_ref / area_frac))
            scale_w = tl.minimum(tl.maximum(sw_raw, 1.0), s_max)
        else:
            scale_w = 1.0

    fw = has_vp * sw_b
    vis_fw = fw * gt_vis * scale_w
    emp_fw = fw * (1.0 - gt_vis)

    mb = lw_meta_ptr + f * 16
    ib = lw_imeta_ptr + f * 6
    tl.store(mb + 0, s2)
    tl.store(mb + 1, s3)
    tl.store(mb + 2, s4)
    tl.store(mb + 3, s5)
    tl.store(mb + 4, tl.maximum(s6, 1.0))
    tl.store(mb + 5, gt_vis)
    tl.store(mb + 6, fw)
    tl.store(mb + 7, vis_fw)
    tl.store(mb + 8, emp_fw)
    tl.store(mb + 9, s7 / HW.to(tl.float32))
    tl.store(mb + 10, 1.0)
    tl.store(mb + 11, s8)
    k_emp_eff = tl.minimum(tl.maximum(k_emp, 1), HW)
    tl.store(mb + 12, k_emp_eff.to(tl.float32))
    tl.store(mb + 13, tl.maximum(s9, 1.0))

    if DO_EMPTY and (not COMPUTE_FULL_EMP) and (emp_fw > 0.0):
        bins = tl.arange(0, _NBINS_C)
        rev_bins = (_NBINS_C - 1) - bins
        h_z = tl.load(hist_z1_ptr + f * _NBINS_C + rev_bins)
        cs_z = tl.cumsum(h_z, axis=0)
        brz = tl.minimum(tl.min(tl.where(cs_z >= k_emp_eff, bins, _NBINS_C), axis=0), _NBINS_C - 1)
        b1_z = (_NBINS_C - 1) - brz
        ab_z = tl.sum(tl.where(bins < brz, h_z, 0))
        kr_z = tl.maximum(k_emp_eff - ab_z, 0)
        tl.store(ib + 0, b1_z)
        tl.store(ib + 1, kr_z)
        tl.store(ib + 2, 2)
    else:
        tl.store(ib + 0, 0)
        tl.store(ib + 1, 0)
        tl.store(ib + 2, 1 if (DO_EMPTY and COMPUTE_FULL_EMP and (emp_fw > 0.0)) else 0)
        tl.store(ib + 3, 0)


@triton.jit
def _g20d_lw_emp_pass2_kernel(
    logits_ptr,
    ign_ptr,
    vf_ptr,
    lw_imeta_ptr,
    tile_emp_above_ptr,
    hist_z2_all_ptr,
    emp_margin_ptr,
    emp_tau_ptr,
    H,
    W,
    T_sub,
    N_frames,
    N_TILES,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    HAS_IGN: tl.constexpr,
    USE_EMP_SOFTCAP: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    ib_p = lw_imeta_ptr + pf * 6
    if tl.load(ib_p + 2) != 2:
        return
    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    inb = (oh < H)[:, None] & (ow < W)[None, :]
    vf_f = tl.load(vf_ptr + pf)
    if HAS_IGN:
        ign_raw = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=inb,
            other=1.0,
        ).to(tl.float32)
        ign_c = tl.where(ign_raw == ign_raw, tl.minimum(tl.maximum(ign_raw, 0.0), 1.0), 1.0)
        pv = (1.0 - ign_c) * vf_f
        is_valid = inb & (pv > 0.5)
    else:
        is_valid = inb & (vf_f > 0.0)
    z = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + oh[:, None] * stride_lh + ow[None, :] * stride_lw,
        mask=is_valid,
        other=0.0,
    ).to(tl.float32)

    emp_m = tl.load(emp_margin_ptr)
    emp_tau = tl.load(emp_tau_ptr) if USE_EMP_SOFTCAP else 0.0
    z_ok = is_valid & (z == z)
    z_m = tl.where(z_ok, z, -1.0e4)
    uz = _q4_f2mono(z_m)
    b1z = tl.minimum((uz >> 22).to(tl.int32), _NBINS_C - 1)
    target_b1z = tl.load(ib_p + 0)

    tid = py * tl.num_programs(0) + px
    z_ab = inb & (b1z > target_b1z)
    if tl.sum(z_ab.to(tl.int32)) > 0:
        sp = _g20d_softcap_sp_val(z_m + emp_m, emp_tau, USE_SOFTCAP=USE_EMP_SOFTCAP)
        tl.store(tile_emp_above_ptr + pf * N_TILES + tid, tl.sum(tl.where(z_ab, sp, 0.0)))
    else:
        tl.store(tile_emp_above_ptr + pf * N_TILES + tid, 0.0)

    z_in = inb & (b1z == target_b1z)
    if tl.sum(z_in.to(tl.int32)) > 0:
        N_ELEM: tl.constexpr = BH * BW
        bins = tl.arange(0, _NBINS_C)
        b2z_2d = ((uz >> 12) & (_NBINS_C - 1)).to(tl.int32)
        if HAS_IGN:
            pk_z = tl.reshape(
                b2z_2d | tl.where(z_in & z_ok, 1024, 0) | tl.where(z_in & (~z_ok), 2048, 0),
                (N_ELEM,),
            )
            b2z = pk_z & 1023
            mv = (pk_z & 1024) != 0
            mi = (pk_z & 2048) != 0
            if tl.sum(mv.to(tl.int32)) > 0:
                hzv = tl.histogram(b2z, _NBINS_C, mask=mv)
                tl.atomic_add(hist_z2_all_ptr + pf * _NBINS_C + bins, hzv, mask=hzv > 0)
            if tl.sum(mi.to(tl.int32)) > 0:
                hzi = tl.histogram(b2z, _NBINS_C, mask=mi)
                tl.atomic_add(hist_z2_all_ptr + N_frames * _NBINS_C + pf * _NBINS_C + bins, hzi, mask=hzi > 0)
        else:
            pk_z = tl.reshape(b2z_2d | tl.where(z_in, 1024, 0), (N_ELEM,))
            hzv = tl.histogram(pk_z & 1023, _NBINS_C, mask=(pk_z & 1024) != 0)
            tl.atomic_add(hist_z2_all_ptr + pf * _NBINS_C + bins, hzv, mask=hzv > 0)


@triton.jit
def _g20d_lw_emp_resolve_l2_kernel(
    lw_meta_ptr,
    lw_imeta_ptr,
    tile_emp_above_ptr,
    hist_z2_all_ptr,
    emp_margin_ptr,
    emp_tau_ptr,
    N_frames,
    N_TILES,
    HAS_IGN: tl.constexpr,
    IS_FP32_Z: tl.constexpr,
    USE_EMP_SOFTCAP: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    f = tl.program_id(0)
    ib_p = lw_imeta_ptr + f * 6
    if tl.load(ib_p + 2) != 2:
        return
    mb = lw_meta_ptr + f * 16
    ab_sp = 0.0
    for start in range(0, N_TILES, BLOCK_T):
        offs = start + tl.arange(0, BLOCK_T)
        m = offs < N_TILES
        ab_sp += tl.sum(tl.load(tile_emp_above_ptr + f * N_TILES + offs, mask=m, other=0.0))

    b1z = tl.load(ib_p + 0)
    kr1 = tl.load(ib_p + 1)
    bins = tl.arange(0, _NBINS_C)
    rev_bins = (_NBINS_C - 1) - bins
    off = f * _NBINS_C + rev_bins
    hzv = tl.load(hist_z2_all_ptr + off)
    hzi = tl.load(hist_z2_all_ptr + N_frames * _NBINS_C + off) if HAS_IGN else tl.zeros((_NBINS_C,), dtype=tl.int32)
    hc = hzv + hzi

    low12 = 2048 if IS_FP32_Z else tl.where(b1z >= 512, 0, 4095).to(tl.uint32)
    uz_mid = (((b1z.to(tl.uint32) << 10) | rev_bins.to(tl.uint32)) << 12) | low12
    z_mid = _q4_mono2f(tl.minimum(tl.maximum(uz_mid, 0x00800000), 0xFF7FFFFF))
    emp_m = tl.load(emp_margin_ptr)
    emp_tau = tl.load(emp_tau_ptr) if USE_EMP_SOFTCAP else 0.0
    hsp = hzv.to(tl.float64) * _g20d_softcap_sp_val(z_mid + emp_m, emp_tau, USE_SOFTCAP=USE_EMP_SOFTCAP).to(tl.float64)

    cs = tl.cumsum(hc, axis=0)
    br = tl.minimum(tl.min(tl.where((cs >= kr1) & (kr1 > 0), bins, _NBINS_C), axis=0), _NBINS_C - 1)
    b2z = (_NBINS_C - 1) - br

    ab2_c = tl.sum(tl.where(bins < br, hc, 0))
    ab2_sp = tl.sum(tl.where(bins < br, hsp, 0.0))
    tie_c = tl.sum(tl.where(bins == br, hc, 0))
    tie_sp = tl.sum(tl.where(bins == br, hsp, 0.0))

    kr2 = tl.maximum(kr1 - ab2_c, 0)
    alpha_z = tl.where(tie_c > 0, kr2.to(tl.float64) / tie_c.to(tl.float64), 0.0)
    alpha_z = tl.minimum(tl.maximum(alpha_z, 0.0), 1.0)
    k_emp_f = tl.maximum(tl.load(mb + 12), 1.0)
    tot_sp = (ab_sp.to(tl.float64) + ab2_sp + alpha_z * tie_sp).to(tl.float32)

    tl.store(mb + 9, tot_sp / k_emp_f)
    tl.store(mb + 10, alpha_z.to(tl.float32))
    tl.store(ib_p + 3, (b1z << 10) | b2z)


@triton.jit
def _g20d_lw_final_reduce_kernel(
    lw_meta_ptr,
    lw_coeffs_out_ptr,  # [N_frames, 8] fp32
    synced_denoms3_ptr,
    loss_out_ptr,
    weighted_out_ptr,
    ohem_w_ptr,
    asl_w_ptr,
    tv_w_ptr,
    emp_w_ptr,
    tv_alpha_ptr,
    tv_beta_ptr,
    tv_gamma_ptr,
    dice_eps_ptr,
    outer_w_ptr,
    outer_scale,
    inv_ws,
    N_frames,
    DO_OHEM: tl.constexpr,
    OHEM_VIS_ONLY: tl.constexpr,
    DO_ASL: tl.constexpr,
    ASL_VIS_ONLY: tl.constexpr,
    DO_TVERSKY: tl.constexpr,
    DO_EMPTY: tl.constexpr,
    USE_SYNCED_DENOMS: tl.constexpr,
    USE_OUTER_W: tl.constexpr,
    MULTI_PASS_F: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    z0 = tl.zeros((BLOCK_F,), dtype=tl.float32)
    ext_w = (tl.load(outer_w_ptr) * outer_scale) if USE_OUTER_W else 1.0

    if not MULTI_PASS_F:
        offs = tl.arange(0, BLOCK_F)
        m = offs < N_frames
        mb = lw_meta_ptr + offs * 16

        fw = tl.load(mb + 6, mask=m, other=0.0)
        vis_fw = tl.load(mb + 7, mask=m, other=0.0)
        emp_fw = tl.load(mb + 8, mask=m, other=0.0)
        gt_vis = tl.load(mb + 5, mask=m, other=0.0)

        if USE_SYNCED_DENOMS:
            vis_g = tl.load(synced_denoms3_ptr + 0)
            fw_g = tl.load(synced_denoms3_ptr + 1)
            vis_sum = tl.maximum(vis_g, 1.0) * inv_ws
            any_vis = tl.where(vis_g > 0.0, 1.0, 0.0)
            fw_sum = tl.maximum(fw_g, 1.0) * inv_ws
            any_valid = tl.where(fw_g > 0.0, 1.0, 0.0)
            any_emp = tl.where(tl.sum(emp_fw) > 0.0, 1.0, 0.0) * any_valid
        else:
            fw_raw = tl.sum(fw)
            fw_sum = tl.maximum(fw_raw, 1.0)
            any_valid = tl.where(fw_raw > 0.0, 1.0, 0.0)
            vis_raw = tl.sum(vis_fw)
            vis_sum = tl.maximum(vis_raw, 1.0)
            any_vis = tl.where(vis_raw > 0.0, 1.0, 0.0)
            any_emp = tl.where(tl.sum(emp_fw) > 0.0, 1.0, 0.0)

        cb = lw_coeffs_out_ptr + offs * 8
        total = 0.0

        if DO_OHEM:
            ow = tl.load(ohem_w_ptr)
            b_num = tl.load(mb + 3, mask=m, other=0.0)
            b_den = tl.maximum(tl.load(mb + 4, mask=m, other=1.0), 1.0)
            if OHEM_VIS_ONLY:
                l_bce = tl.where(any_vis > 0.0, tl.sum(tl.where(m & (vis_fw > 0.0), (b_num / b_den) * vis_fw, 0.0)) / vis_sum, 0.0)
                tl.store(cb + 0, tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), (ext_w * ow) * (vis_fw / vis_sum) / b_den, 0.0), mask=m)
            else:
                l_bce = tl.where(any_valid > 0.0, tl.sum(tl.where(m & (fw > 0.0), (b_num / b_den) * fw, 0.0)) / fw_sum, 0.0)
                tl.store(cb + 0, tl.where(m & (fw > 0.0) & (any_valid > 0.0), (ext_w * ow) * (fw / fw_sum) / b_den, 0.0), mask=m)
            total += ow * l_bce
        else:
            tl.store(cb + 0, z0, mask=m)

        if DO_TVERSKY:
            tw = tl.load(tv_w_ptr)
            tv_a = tl.load(tv_alpha_ptr)
            tv_b = tl.load(tv_beta_ptr)
            tv_g = tl.load(tv_gamma_ptr)
            d_eps = tl.load(dice_eps_ptr)
            tp = tl.load(mb + 0, mask=m, other=0.0)
            fp = tl.load(mb + 1, mask=m, other=0.0)
            fn = tl.load(mb + 2, mask=m, other=0.0)
            f_tv, ft_m, num, den = _g20d_focal_tversky(tp, fp, fn, tv_a, tv_b, d_eps, tv_g)
            l_tv = tl.where(any_vis > 0.0, tl.sum(tl.where(m & (vis_fw > 0.0), f_tv * vis_fw, 0.0)) / vis_sum, 0.0)
            total += tw * l_tv
            inv_d2 = tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), ((ext_w * tw) * ft_m * (vis_fw / vis_sum)) / (den * den), 0.0)
            inv_nz = inv_d2 != 0.0
            tl.store(cb + 1, tl.where(inv_nz, -(den - num) * inv_d2, 0.0), mask=m)
            tl.store(cb + 2, tl.where(inv_nz, tv_a * num * inv_d2, 0.0), mask=m)
            tl.store(cb + 3, tl.where(inv_nz, -tv_b * num * inv_d2, 0.0), mask=m)
        else:
            tl.store(cb + 1, z0, mask=m)
            tl.store(cb + 2, z0, mask=m)
            tl.store(cb + 3, z0, mask=m)

        if DO_EMPTY:
            ew = tl.load(emp_w_ptr)
            f_emp = tl.load(mb + 9, mask=m, other=0.0)
            k_emp_f = tl.maximum(tl.load(mb + 12, mask=m, other=1.0), 1.0)
            l_emp = tl.where(any_emp > 0.0, tl.sum(tl.where(m & (emp_fw > 0.0), f_emp * emp_fw, 0.0)) / fw_sum, 0.0)
            total += ew * l_emp
            tl.store(cb + 4, tl.where(m & (emp_fw > 0.0) & (any_emp > 0.0), (ext_w * ew) * (emp_fw / fw_sum) / k_emp_f, 0.0), mask=m)
        else:
            tl.store(cb + 4, z0, mask=m)

        tl.store(cb + 5, gt_vis, mask=m)

        if DO_ASL:
            aw = tl.load(asl_w_ptr)
            a_num = tl.load(mb + 11, mask=m, other=0.0)
            a_den = tl.maximum(tl.load(mb + 13, mask=m, other=1.0), 1.0)
            if ASL_VIS_ONLY:
                l_asl = tl.where(any_vis > 0.0, tl.sum(tl.where(m & (vis_fw > 0.0), (a_num / a_den) * vis_fw, 0.0)) / vis_sum, 0.0)
                tl.store(cb + 6, tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), (ext_w * aw) * (vis_fw / vis_sum) / a_den, 0.0), mask=m)
            else:
                l_asl = tl.where(any_valid > 0.0, tl.sum(tl.where(m & (fw > 0.0), (a_num / a_den) * fw, 0.0)) / fw_sum, 0.0)
                tl.store(cb + 6, tl.where(m & (fw > 0.0) & (any_valid > 0.0), (ext_w * aw) * (fw / fw_sum) / a_den, 0.0), mask=m)
            total += aw * l_asl
        else:
            tl.store(cb + 6, z0, mask=m)
    else:
        fw_raw = 0.0
        vis_raw = 0.0
        emp_raw = 0.0
        for start in range(0, N_frames, BLOCK_F):
            offs = start + tl.arange(0, BLOCK_F)
            m = offs < N_frames
            mb = lw_meta_ptr + offs * 16
            fw_raw += tl.sum(tl.load(mb + 6, mask=m, other=0.0))
            vis_raw += tl.sum(tl.load(mb + 7, mask=m, other=0.0))
            emp_raw += tl.sum(tl.load(mb + 8, mask=m, other=0.0))

        if USE_SYNCED_DENOMS:
            vis_g = tl.load(synced_denoms3_ptr + 0)
            fw_g = tl.load(synced_denoms3_ptr + 1)
            vis_sum = tl.maximum(vis_g, 1.0) * inv_ws
            any_vis = tl.where(vis_g > 0.0, 1.0, 0.0)
            fw_sum = tl.maximum(fw_g, 1.0) * inv_ws
            any_valid = tl.where(fw_g > 0.0, 1.0, 0.0)
            any_emp = tl.where(emp_raw > 0.0, 1.0, 0.0) * any_valid
        else:
            fw_sum = tl.maximum(fw_raw, 1.0)
            any_valid = tl.where(fw_raw > 0.0, 1.0, 0.0)
            vis_sum = tl.maximum(vis_raw, 1.0)
            any_vis = tl.where(vis_raw > 0.0, 1.0, 0.0)
            any_emp = tl.where(emp_raw > 0.0, 1.0, 0.0)

        ow = tl.load(ohem_w_ptr) if DO_OHEM else 0.0
        aw = tl.load(asl_w_ptr) if DO_ASL else 0.0
        tw = tl.load(tv_w_ptr) if DO_TVERSKY else 0.0
        tv_a = tl.load(tv_alpha_ptr) if DO_TVERSKY else 0.5
        tv_b = tl.load(tv_beta_ptr) if DO_TVERSKY else 0.5
        tv_g = tl.load(tv_gamma_ptr) if DO_TVERSKY else 1.0
        d_eps = tl.load(dice_eps_ptr) if DO_TVERSKY else 1.0
        ew = tl.load(emp_w_ptr) if DO_EMPTY else 0.0

        num_bce = 0.0
        num_tv = 0.0
        num_emp = 0.0
        num_asl = 0.0
        for start in range(0, N_frames, BLOCK_F):
            offs = start + tl.arange(0, BLOCK_F)
            m = offs < N_frames
            mb = lw_meta_ptr + offs * 16
            cb = lw_coeffs_out_ptr + offs * 8

            fw = tl.load(mb + 6, mask=m, other=0.0)
            vis_fw = tl.load(mb + 7, mask=m, other=0.0)
            emp_fw = tl.load(mb + 8, mask=m, other=0.0)
            gt_vis = tl.load(mb + 5, mask=m, other=0.0)

            if DO_OHEM:
                b_num = tl.load(mb + 3, mask=m, other=0.0)
                b_den = tl.maximum(tl.load(mb + 4, mask=m, other=1.0), 1.0)
                if OHEM_VIS_ONLY:
                    num_bce += tl.sum(tl.where(m & (vis_fw > 0.0), (b_num / b_den) * vis_fw, 0.0))
                    tl.store(cb + 0, tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), (ext_w * ow) * (vis_fw / vis_sum) / b_den, 0.0), mask=m)
                else:
                    num_bce += tl.sum(tl.where(m & (fw > 0.0), (b_num / b_den) * fw, 0.0))
                    tl.store(cb + 0, tl.where(m & (fw > 0.0) & (any_valid > 0.0), (ext_w * ow) * (fw / fw_sum) / b_den, 0.0), mask=m)
            else:
                tl.store(cb + 0, z0, mask=m)

            if DO_TVERSKY:
                tp = tl.load(mb + 0, mask=m, other=0.0)
                fp = tl.load(mb + 1, mask=m, other=0.0)
                fn = tl.load(mb + 2, mask=m, other=0.0)
                f_tv, ft_m, num, den = _g20d_focal_tversky(tp, fp, fn, tv_a, tv_b, d_eps, tv_g)
                num_tv += tl.sum(tl.where(m & (vis_fw > 0.0), f_tv * vis_fw, 0.0))
                inv_d2 = tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), ((ext_w * tw) * ft_m * (vis_fw / vis_sum)) / (den * den), 0.0)
                inv_nz = inv_d2 != 0.0
                tl.store(cb + 1, tl.where(inv_nz, -(den - num) * inv_d2, 0.0), mask=m)
                tl.store(cb + 2, tl.where(inv_nz, tv_a * num * inv_d2, 0.0), mask=m)
                tl.store(cb + 3, tl.where(inv_nz, -tv_b * num * inv_d2, 0.0), mask=m)
            else:
                tl.store(cb + 1, z0, mask=m)
                tl.store(cb + 2, z0, mask=m)
                tl.store(cb + 3, z0, mask=m)

            if DO_EMPTY:
                f_emp = tl.load(mb + 9, mask=m, other=0.0)
                k_emp_f = tl.maximum(tl.load(mb + 12, mask=m, other=1.0), 1.0)
                num_emp += tl.sum(tl.where(m & (emp_fw > 0.0), f_emp * emp_fw, 0.0))
                tl.store(cb + 4, tl.where(m & (emp_fw > 0.0) & (any_emp > 0.0), (ext_w * ew) * (emp_fw / fw_sum) / k_emp_f, 0.0), mask=m)
            else:
                tl.store(cb + 4, z0, mask=m)

            tl.store(cb + 5, gt_vis, mask=m)

            if DO_ASL:
                a_num = tl.load(mb + 11, mask=m, other=0.0)
                a_den = tl.maximum(tl.load(mb + 13, mask=m, other=1.0), 1.0)
                if ASL_VIS_ONLY:
                    num_asl += tl.sum(tl.where(m & (vis_fw > 0.0), (a_num / a_den) * vis_fw, 0.0))
                    tl.store(cb + 6, tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), (ext_w * aw) * (vis_fw / vis_sum) / a_den, 0.0), mask=m)
                else:
                    num_asl += tl.sum(tl.where(m & (fw > 0.0), (a_num / a_den) * fw, 0.0))
                    tl.store(cb + 6, tl.where(m & (fw > 0.0) & (any_valid > 0.0), (ext_w * aw) * (fw / fw_sum) / a_den, 0.0), mask=m)
            else:
                tl.store(cb + 6, z0, mask=m)

        total = 0.0
        if DO_OHEM:
            total += ow * (tl.where(any_vis > 0.0, num_bce / vis_sum, 0.0) if OHEM_VIS_ONLY else tl.where(any_valid > 0.0, num_bce / fw_sum, 0.0))
        if DO_TVERSKY:
            total += tw * tl.where(any_vis > 0.0, num_tv / vis_sum, 0.0)
        if DO_EMPTY:
            total += ew * tl.where(any_emp > 0.0, num_emp / fw_sum, 0.0)
        if DO_ASL:
            total += aw * (tl.where(any_vis > 0.0, num_asl / vis_sum, 0.0) if ASL_VIS_ONLY else tl.where(any_valid > 0.0, num_asl / fw_sum, 0.0))

    tl.store(loss_out_ptr, total)
    if USE_OUTER_W:
        tl.store(weighted_out_ptr, ext_w * total)


@triton.jit
def _g20d_lw_bwd_kernel(
    logits_ptr,
    targets_ptr,
    ign_ptr,
    vf_ptr,
    lw_meta_ptr,
    lw_imeta_ptr,
    lw_coeffs_ptr,     # [N_frames, 8] fp32
    grad_out_ptr,
    d_logits_out_ptr,
    pos_w_ptr,
    ls_ptr,
    emp_margin_ptr,
    emp_tau_ptr,
    asl_alpha_ptr,
    asl_gp_ptr,
    asl_gn_ptr,
    asl_m_ptr,
    asl_eps1_ptr,
    H,
    W,
    T_sub,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_lw,
    stride_tb,
    stride_tt,
    stride_th,
    stride_tw,
    stride_ib,
    stride_it,
    stride_ih,
    stride_iw,
    stride_dlb,
    stride_dlt,
    stride_dlh,
    stride_dlw,
    HAS_IGN: tl.constexpr,
    USE_LABEL_SMOOTH: tl.constexpr,
    DO_OHEM: tl.constexpr,
    DO_ASL: tl.constexpr,
    USE_ASL_MARGIN: tl.constexpr,
    DO_TVERSKY: tl.constexpr,
    DO_EMPTY: tl.constexpr,
    USE_EMP_SOFTCAP: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH + tl.arange(0, BH)
    ow = px * BW + tl.arange(0, BW)
    inb = (oh < H)[:, None] & (ow < W)[None, :]

    vf_f = tl.load(vf_ptr + pf)
    frame_active = vf_f > 0.0
    if HAS_IGN:
        ign_raw = tl.load(
            ign_ptr + b * stride_ib + t * stride_it + oh[:, None] * stride_ih + ow[None, :] * stride_iw,
            mask=inb,
            other=1.0,
        ).to(tl.float32)
        ign_c = tl.where(ign_raw == ign_raw, tl.minimum(tl.maximum(ign_raw, 0.0), 1.0), 1.0)
        pv = (1.0 - ign_c) * vf_f
        pv_eff = tl.where(inb & (pv > 0.0), pv, 0.0)
        is_valid = inb & (pv > 0.5)
        pix_active = inb & (pv_eff > 0.0)
    else:
        pix_active = inb & frame_active
        pv_eff = tl.where(pix_active, 1.0, 0.0)
        is_valid = pix_active

    z = tl.load(
        logits_ptr + b * stride_lb + t * stride_lt + oh[:, None] * stride_lh + ow[None, :] * stride_lw,
        mask=pix_active,
        other=0.0,
    ).to(tl.float32)
    y = tl.load(
        targets_ptr + b * stride_tb + t * stride_tt + oh[:, None] * stride_th + ow[None, :] * stride_tw,
        mask=pix_active,
        other=0.0,
    ).to(tl.float32)

    g_out = tl.load(grad_out_ptr)
    cb = lw_coeffs_ptr + pf * 8
    p = tl.sigmoid(z)
    dz = tl.zeros((BH, BW), dtype=tl.float32)

    if DO_OHEM:
        c_bce = tl.load(cb + 0) * g_out
        if c_bce != 0.0:
            if USE_LABEL_SMOOTH:
                ls = tl.load(ls_ptr)
                gv = tl.load(cb + 5)
                t_bce = tl.where(gv > 0.5, y * (1.0 - ls) + 0.5 * ls, y)
            else:
                t_bce = y
            pos_w = tl.load(pos_w_ptr)
            dz += tl.where(pix_active, (c_bce * pv_eff) * _q4_bce_pw_grad(p, t_bce, pos_w), 0.0)

    if DO_ASL:
        c_asl = tl.load(cb + 6) * g_out
        if c_asl != 0.0:
            a_al = tl.load(asl_alpha_ptr)
            a_gp = tl.load(asl_gp_ptr)
            a_gn = tl.load(asl_gn_ptr)
            a_m = tl.load(asl_m_ptr)
            a_e1 = tl.load(asl_eps1_ptr)
            dz += tl.where(pix_active, (c_asl * pv_eff) * _g20d_asl_grad(z, y, a_al, a_gp, a_gn, a_m, a_e1, USE_ASL_MARGIN=USE_ASL_MARGIN), 0.0)

    if DO_TVERSKY:
        c_tp = tl.load(cb + 1) * g_out
        c_fp = tl.load(cb + 2) * g_out
        c_fn = tl.load(cb + 3) * g_out
        if (tl.abs(c_tp) + tl.abs(c_fp) + tl.abs(c_fn)) > 0.0:
            if HAS_IGN:
                dp = c_tp * (y * pv_eff * pv_eff) + c_fp * ((1.0 - y) * pv_eff) + c_fn * (y * pv_eff)
            else:
                dp = (c_tp + c_fn) * y + c_fp * (1.0 - y)
            dz += tl.where((pv_eff > 0.0) & (dp != 0.0), (p * (1.0 - p)) * dp, 0.0)

    if DO_EMPTY:
        ib_p = lw_imeta_ptr + pf * 6
        z_mode = tl.load(ib_p + 2)
        c_emp = tl.load(cb + 4) * g_out
        if (z_mode != 0) & (c_emp != 0.0):
            z_ok = is_valid & (z == z)
            if z_mode == 1:
                sel_z = tl.where(z_ok, 1.0, 0.0)
            else:
                z_m = tl.where(z_ok, z, -1.0e4)
                uz20 = (_q4_f2mono(z_m) >> 12).to(tl.int32)
                tau20 = tl.load(ib_p + 3)
                alpha_z = tl.load(lw_meta_ptr + pf * 16 + 10)
                sel_z = tl.where(z_ok, tl.where(uz20 > tau20, 1.0, tl.where(uz20 == tau20, alpha_z, 0.0)), 0.0)
            emp_m = tl.load(emp_margin_ptr)
            emp_tau = tl.load(emp_tau_ptr) if USE_EMP_SOFTCAP else 0.0
            dz += tl.where(z_ok, (c_emp * sel_z) * _g20d_softcap_sp_grad(z + emp_m, emp_tau, USE_SOFTCAP=USE_EMP_SOFTCAP), 0.0)

    dz = tl.where(pv_eff > 0.0, dz, 0.0)
    tl.store(
        d_logits_out_ptr + b * stride_dlb + t * stride_dlt + oh[:, None] * stride_dlh + ow[None, :] * stride_dlw,
        dz.to(d_logits_out_ptr.dtype.element_ty),
        mask=inb,
    )


# ---------------------------------------------------------------------------
# Kernel Family 3: Gen 20D `s=4` `Pass1 + Uncertainty`
# ---------------------------------------------------------------------------
@triton.jit
def _g20d_s4_unc_pass1_fwd_kernel(
    p1_ptr,
    ul_ptr,
    gt_area_ptr,
    flags_u8_ptr,
    ign_s4_ptr,
    vf_ptr,
    has_area_cnt_ptr,
    tile_s4_stats_ptr,  # [N_frames, N_TILES4, 11] fp32
    hist_p1_z_ptr,
    pos_w_ptr,
    emp_margin_ptr,
    emp_tau_ptr,
    asl_alpha_ptr,
    asl_gp_ptr,
    asl_gn_ptr,
    asl_m_ptr,
    asl_eps1_ptr,
    H4,
    W4,
    T_sub,
    N_TILES4,
    stride_p1b,
    stride_p1t,
    stride_p1h,
    stride_p1w,
    stride_ulb,
    stride_ult,
    stride_ulh,
    stride_ulw,
    HAS_IGN: tl.constexpr,
    DO_PASS1: tl.constexpr,
    DO_P1_OHEM: tl.constexpr,
    DO_P1_ASL: tl.constexpr,
    USE_ASL_MARGIN: tl.constexpr,
    DO_P1_EMPTY: tl.constexpr,
    USE_EMP_SOFTCAP: tl.constexpr,
    FULL_EMP_S4: tl.constexpr,
    DO_UNC: tl.constexpr,
    UNC_BD_BOOST: tl.constexpr,
    UNC_ALPHA: tl.constexpr,
    UNC_GAMMA: tl.constexpr,
    BH4: tl.constexpr,
    BW4: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH4 + tl.arange(0, BH4)
    ow = px * BW4 + tl.arange(0, BW4)
    inb = (oh < H4)[:, None] & (ow < W4)[None, :]
    flat4 = oh[:, None] * W4 + ow[None, :]
    base4 = pf * (H4 * W4)

    vf_f = tl.load(vf_ptr + pf)
    frame_active = vf_f > 0.0
    if HAS_IGN:
        ign4_raw = tl.load(ign_s4_ptr + base4 + flat4, mask=inb, other=1.0).to(tl.float32)
        ign4 = tl.where(ign4_raw == ign4_raw, tl.minimum(tl.maximum(ign4_raw, 0.0), 1.0), 1.0)
        pv_unc = tl.where(inb & frame_active, 1.0 - ign4, 0.0)
        pv_p1 = tl.where(inb, (1.0 - ign4) * vf_f, 0.0)
        is_valid_p1 = inb & (pv_p1 > 0.5)
        pix_active_s4 = inb & (pv_unc > 0.0)
    else:
        pix_active_s4 = inb & frame_active
        pv_unc = tl.where(pix_active_s4, 1.0, 0.0)
        pv_p1 = pv_unc
        is_valid_p1 = pix_active_s4

    p1 = tl.load(
        p1_ptr + b * stride_p1b + t * stride_p1t + oh[:, None] * stride_p1h + ow[None, :] * stride_p1w,
        mask=pix_active_s4,
        other=0.0,
    ).to(tl.float32)

    tid = py * tl.num_programs(0) + px
    ts = tile_s4_stats_ptr + (pf * N_TILES4 + tid) * 11

    if DO_PASS1:
        y_a_raw = tl.load(gt_area_ptr + base4 + flat4, mask=pix_active_s4, other=0.0)
        y_a = tl.where(pix_active_s4 & (y_a_raw == y_a_raw), y_a_raw, 0.0)
        p = tl.sigmoid(p1)
        if HAS_IGN:
            p_m = tl.where(pix_active_s4, p * pv_p1, 0.0)
            t_m = tl.where(pix_active_s4, y_a * pv_p1, 0.0)
            tl.store(ts + 0, tl.sum(tl.where(pix_active_s4, p_m * t_m, 0.0)))
            tl.store(ts + 1, tl.sum(tl.where(pix_active_s4, p_m * (1.0 - y_a), 0.0)))
            tl.store(ts + 2, tl.sum(tl.where(pix_active_s4, (1.0 - p) * t_m, 0.0)))
        else:
            tl.store(ts + 0, tl.sum(tl.where(pix_active_s4, p * y_a, 0.0)))
            tl.store(ts + 1, tl.sum(tl.where(pix_active_s4, p * (1.0 - y_a), 0.0)))
            tl.store(ts + 2, tl.sum(tl.where(pix_active_s4, (1.0 - p) * y_a, 0.0)))
        pv_sum = tl.sum(pv_p1)
        if DO_P1_OHEM:
            pos_w = tl.load(pos_w_ptr)
            bce = tl.where(pix_active_s4, _q4_bce_pw(p1, y_a, pos_w) * pv_p1, 0.0)
            tl.store(ts + 3, tl.sum(bce))
        else:
            tl.store(ts + 3, 0.0)
        tl.store(ts + 4, pv_sum)
        tl.store(ts + 8, pv_sum)

        if DO_P1_ASL:
            a_al = tl.load(asl_alpha_ptr)
            a_gp = tl.load(asl_gp_ptr)
            a_gn = tl.load(asl_gn_ptr)
            a_m = tl.load(asl_m_ptr)
            a_e1 = tl.load(asl_eps1_ptr)
            asl_v = _g20d_asl_val(p1, y_a, a_al, a_gp, a_gn, a_m, a_e1, USE_ASL_MARGIN=USE_ASL_MARGIN)
            tl.store(ts + 9, tl.sum(tl.where(pix_active_s4, asl_v * pv_p1, 0.0)))
            tl.store(ts + 10, pv_sum)
        else:
            tl.store(ts + 9, 0.0)
            tl.store(ts + 10, 0.0)

        if DO_P1_EMPTY:
            z_m = tl.where(is_valid_p1 & (p1 == p1), p1, -1.0e4)
            if FULL_EMP_S4:
                emp_m = tl.load(emp_margin_ptr)
                emp_tau = tl.load(emp_tau_ptr) if USE_EMP_SOFTCAP else 0.0
                sp = _g20d_softcap_sp_val(z_m + emp_m, emp_tau, USE_SOFTCAP=USE_EMP_SOFTCAP)
                tl.store(ts + 5, tl.sum(tl.where(inb, sp, 0.0)))
            else:
                tl.store(ts + 5, 0.0)
                b1_z = tl.minimum((_q4_f2mono(z_m) >> 22).to(tl.int32), _NBINS_C - 1)
                bins = tl.arange(0, _NBINS_C)
                N_E: tl.constexpr = BH4 * BW4
                pk_z = tl.reshape(b1_z | tl.where(inb, 1024, 0), (N_E,))
                hz = tl.histogram(pk_z & 1023, _NBINS_C, mask=(pk_z & 1024) != 0)
                tl.atomic_add(hist_p1_z_ptr + pf * _NBINS_C + bins, hz, mask=hz > 0)
        else:
            tl.store(ts + 5, 0.0)
    else:
        tl.store(ts + 0, 0.0)
        tl.store(ts + 1, 0.0)
        tl.store(ts + 2, 0.0)
        tl.store(ts + 3, 0.0)
        tl.store(ts + 4, 0.0)
        tl.store(ts + 5, 0.0)
        tl.store(ts + 8, 0.0)
        tl.store(ts + 9, 0.0)
        tl.store(ts + 10, 0.0)

    if DO_UNC:
        ul = tl.load(
            ul_ptr + b * stride_ulb + t * stride_ult + oh[:, None] * stride_ulh + ow[None, :] * stride_ulw,
            mask=pix_active_s4,
            other=0.0,
        ).to(tl.float32)
        use_area = tl.load(has_area_cnt_ptr + pf) > 0
        fb_ptr = flags_u8_ptr + base4

        dil = tl.zeros((BH4, BW4), dtype=tl.int32)
        ero = tl.full((BH4, BW4), 1, dtype=tl.int32)
        gt_center = tl.zeros((BH4, BW4), dtype=tl.int32)
        for dr in tl.static_range(-1, 2):
            nh = oh + dr
            nh_ok = (nh >= 0) & (nh < H4)
            for dc in tl.static_range(-1, 2):
                nw = ow + dc
                nok = nh_ok[:, None] & ((nw >= 0) & (nw < W4))[None, :]
                fl = tl.load(fb_ptr + nh[:, None] * W4 + nw[None, :], mask=nok, other=0).to(tl.int32)
                gb = tl.where(use_area, fl & 1, (fl >> 1) & 1)
                dil = tl.where(nok, dil | gb, dil)
                ero = tl.where(nok, ero & gb, ero)
                if (dr == 0) & (dc == 0):
                    gt_center = gb

        band = tl.where(inb & (dil > ero), 1.0, 0.0)
        err_t = tl.where((p1 > 0.0) != (gt_center != 0), 1.0, 0.0)
        pix_w = tl.where(pix_active_s4, (1.0 + UNC_BD_BOOST * band) * pv_unc, 0.0)

        bce_u = _q4_bce_pw(ul, err_t, 1.0)
        pu = tl.sigmoid(ul)
        p_t = pu * err_t + (1.0 - pu) * (1.0 - err_t)
        alpha_t = UNC_ALPHA * err_t + (1.0 - UNC_ALPHA) * (1.0 - err_t)
        q_t = tl.maximum(1.0 - p_t, 0.0)
        q_pow = (q_t * q_t) if (UNC_GAMMA == 2.0) else tl.exp(UNC_GAMMA * tl.log(tl.maximum(q_t, 1.0e-30)))
        focal = alpha_t * q_pow * bce_u

        tl.store(ts + 6, tl.sum(tl.where(pix_active_s4, focal * pix_w, 0.0)))
        tl.store(ts + 7, tl.sum(pix_w))
    else:
        tl.store(ts + 6, 0.0)
        tl.store(ts + 7, 0.0)


@triton.jit
def _g20d_s4_reduce_l1_kernel(
    tile_s4_stats_ptr,
    hist_p1_z_ptr,
    vf_ptr,
    sw_ptr,
    gt_vis_ptr,
    scale_w_ptr,
    s4_meta_ptr,       # [N_frames, 20] fp32
    s4_imeta_ptr,      # [N_frames, 4] int32
    HW4,
    T_sub,
    N_TILES4,
    k_emp,
    HAS_IGN: tl.constexpr,
    DO_PASS1: tl.constexpr,
    DO_P1_ASL: tl.constexpr,
    DO_P1_EMPTY: tl.constexpr,
    FULL_EMP_S4: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    f = tl.program_id(0)
    b = f // T_sub
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    s4 = 0.0
    s5 = 0.0
    s6 = 0.0
    s7 = 0.0
    s8 = 0.0
    s9 = 0.0
    s10 = 0.0
    t_row = tile_s4_stats_ptr + f * N_TILES4 * 11
    for start in range(0, N_TILES4, BLOCK_T):
        offs = start + tl.arange(0, BLOCK_T)
        m = offs < N_TILES4
        p = t_row + offs * 11
        s0 += tl.sum(tl.load(p + 0, mask=m, other=0.0))
        s1 += tl.sum(tl.load(p + 1, mask=m, other=0.0))
        s2 += tl.sum(tl.load(p + 2, mask=m, other=0.0))
        s3 += tl.sum(tl.load(p + 3, mask=m, other=0.0))
        s4 += tl.sum(tl.load(p + 4, mask=m, other=0.0))
        s5 += tl.sum(tl.load(p + 5, mask=m, other=0.0))
        s6 += tl.sum(tl.load(p + 6, mask=m, other=0.0))
        s7 += tl.sum(tl.load(p + 7, mask=m, other=0.0))
        s8 += tl.sum(tl.load(p + 8, mask=m, other=0.0))
        if DO_P1_ASL:
            s9 += tl.sum(tl.load(p + 9, mask=m, other=0.0))
            s10 += tl.sum(tl.load(p + 10, mask=m, other=0.0))

    vf_f = tl.load(vf_ptr + f)
    sw_b = tl.load(sw_ptr + b)
    gv = tl.load(gt_vis_ptr + f)
    scw = tl.load(scale_w_ptr + f)

    has_vp_p1 = (tl.where(s8 > 0.0, 1.0, 0.0) * vf_f) if HAS_IGN else vf_f
    fw_p1 = has_vp_p1 * sw_b
    vis_fw_p1 = fw_p1 * gv * scw
    emp_fw_p1 = fw_p1 * (1.0 - gv)
    vis_fw_unc = tl.where(s7 > 0.0, 1.0, 0.0) * vf_f * gv * sw_b

    mb = s4_meta_ptr + f * 20
    ib = s4_imeta_ptr + f * 4
    tl.store(mb + 0, s0)
    tl.store(mb + 1, s1)
    tl.store(mb + 2, s2)
    tl.store(mb + 3, s3)
    tl.store(mb + 4, tl.maximum(s4, 1.0))
    tl.store(mb + 5, fw_p1)
    tl.store(mb + 6, vis_fw_p1)
    tl.store(mb + 7, emp_fw_p1)
    tl.store(mb + 8, s5 / HW4.to(tl.float32))
    tl.store(mb + 9, 1.0)
    tl.store(mb + 10, s9)
    k_emp_eff = tl.minimum(tl.maximum(k_emp, 1), HW4)
    tl.store(mb + 11, k_emp_eff.to(tl.float32))
    tl.store(mb + 12, s6)
    tl.store(mb + 13, tl.maximum(s7, 1.0))
    tl.store(mb + 14, vis_fw_unc)
    tl.store(mb + 15, tl.maximum(s10, 1.0))

    if DO_PASS1 and DO_P1_EMPTY and (not FULL_EMP_S4) and (emp_fw_p1 > 0.0):
        bins = tl.arange(0, _NBINS_C)
        rev_bins = (_NBINS_C - 1) - bins
        h_z = tl.load(hist_p1_z_ptr + f * _NBINS_C + rev_bins)
        cs_z = tl.cumsum(h_z, axis=0)
        brz = tl.minimum(tl.min(tl.where(cs_z >= k_emp_eff, bins, _NBINS_C), axis=0), _NBINS_C - 1)
        b1_z = (_NBINS_C - 1) - brz
        ab_z = tl.sum(tl.where(bins < brz, h_z, 0))
        kr_z = tl.maximum(k_emp_eff - ab_z, 0)
        tl.store(ib + 0, b1_z)
        tl.store(ib + 1, kr_z)
        tl.store(ib + 2, 2)
    else:
        tl.store(ib + 0, 0)
        tl.store(ib + 1, 0)
        tl.store(ib + 2, 1 if (DO_PASS1 and DO_P1_EMPTY and FULL_EMP_S4 and (emp_fw_p1 > 0.0)) else 0)
        tl.store(ib + 3, 0)


@triton.jit
def _g20d_s4_emp_pass2_kernel(
    p1_ptr,
    ign_s4_ptr,
    vf_ptr,
    s4_imeta_ptr,
    tile_emp_above_ptr,
    hist_z2_all_ptr,
    emp_margin_ptr,
    emp_tau_ptr,
    H4,
    W4,
    T_sub,
    N_frames,
    N_TILES4,
    stride_p1b,
    stride_p1t,
    stride_p1h,
    stride_p1w,
    HAS_IGN: tl.constexpr,
    USE_EMP_SOFTCAP: tl.constexpr,
    BH4: tl.constexpr,
    BW4: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    ib_p = s4_imeta_ptr + pf * 4
    if tl.load(ib_p + 2) != 2:
        return
    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH4 + tl.arange(0, BH4)
    ow = px * BW4 + tl.arange(0, BW4)
    inb = (oh < H4)[:, None] & (ow < W4)[None, :]
    flat4 = oh[:, None] * W4 + ow[None, :]
    vf_f = tl.load(vf_ptr + pf)
    if HAS_IGN:
        ign4_raw = tl.load(ign_s4_ptr + pf * (H4 * W4) + flat4, mask=inb, other=1.0).to(tl.float32)
        ign4 = tl.where(ign4_raw == ign4_raw, tl.minimum(tl.maximum(ign4_raw, 0.0), 1.0), 1.0)
        pv = (1.0 - ign4) * vf_f
        is_valid = inb & (pv > 0.5)
    else:
        is_valid = inb & (vf_f > 0.0)
    z = tl.load(
        p1_ptr + b * stride_p1b + t * stride_p1t + oh[:, None] * stride_p1h + ow[None, :] * stride_p1w,
        mask=is_valid,
        other=0.0,
    ).to(tl.float32)

    emp_m = tl.load(emp_margin_ptr)
    emp_tau = tl.load(emp_tau_ptr) if USE_EMP_SOFTCAP else 0.0
    z_ok = is_valid & (z == z)
    z_m = tl.where(z_ok, z, -1.0e4)
    uz = _q4_f2mono(z_m)
    b1z = tl.minimum((uz >> 22).to(tl.int32), _NBINS_C - 1)
    target_b1z = tl.load(ib_p + 0)

    tid = py * tl.num_programs(0) + px
    z_ab = inb & (b1z > target_b1z)
    if tl.sum(z_ab.to(tl.int32)) > 0:
        sp = _g20d_softcap_sp_val(z_m + emp_m, emp_tau, USE_SOFTCAP=USE_EMP_SOFTCAP)
        tl.store(tile_emp_above_ptr + pf * N_TILES4 + tid, tl.sum(tl.where(z_ab, sp, 0.0)))
    else:
        tl.store(tile_emp_above_ptr + pf * N_TILES4 + tid, 0.0)

    z_in = inb & (b1z == target_b1z)
    if tl.sum(z_in.to(tl.int32)) > 0:
        N_E: tl.constexpr = BH4 * BW4
        bins = tl.arange(0, _NBINS_C)
        b2z_2d = ((uz >> 12) & (_NBINS_C - 1)).to(tl.int32)
        if HAS_IGN:
            pk_z = tl.reshape(
                b2z_2d | tl.where(z_in & z_ok, 1024, 0) | tl.where(z_in & (~z_ok), 2048, 0),
                (N_E,),
            )
            b2z = pk_z & 1023
            mv = (pk_z & 1024) != 0
            mi = (pk_z & 2048) != 0
            if tl.sum(mv.to(tl.int32)) > 0:
                hzv = tl.histogram(b2z, _NBINS_C, mask=mv)
                tl.atomic_add(hist_z2_all_ptr + pf * _NBINS_C + bins, hzv, mask=hzv > 0)
            if tl.sum(mi.to(tl.int32)) > 0:
                hzi = tl.histogram(b2z, _NBINS_C, mask=mi)
                tl.atomic_add(hist_z2_all_ptr + N_frames * _NBINS_C + pf * _NBINS_C + bins, hzi, mask=hzi > 0)
        else:
            pk_z = tl.reshape(b2z_2d | tl.where(z_in, 1024, 0), (N_E,))
            hzv = tl.histogram(pk_z & 1023, _NBINS_C, mask=(pk_z & 1024) != 0)
            tl.atomic_add(hist_z2_all_ptr + pf * _NBINS_C + bins, hzv, mask=hzv > 0)


@triton.jit
def _g20d_s4_emp_resolve_l2_kernel(
    s4_meta_ptr,
    s4_imeta_ptr,
    tile_emp_above_ptr,
    hist_z2_all_ptr,
    emp_margin_ptr,
    emp_tau_ptr,
    N_frames,
    N_TILES4,
    HAS_IGN: tl.constexpr,
    IS_FP32_Z: tl.constexpr,
    USE_EMP_SOFTCAP: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    f = tl.program_id(0)
    ib_p = s4_imeta_ptr + f * 4
    if tl.load(ib_p + 2) != 2:
        return
    mb = s4_meta_ptr + f * 20
    ab_sp = 0.0
    for start in range(0, N_TILES4, BLOCK_T):
        offs = start + tl.arange(0, BLOCK_T)
        m = offs < N_TILES4
        ab_sp += tl.sum(tl.load(tile_emp_above_ptr + f * N_TILES4 + offs, mask=m, other=0.0))

    b1z = tl.load(ib_p + 0)
    kr1 = tl.load(ib_p + 1)
    bins = tl.arange(0, _NBINS_C)
    rev_bins = (_NBINS_C - 1) - bins
    off = f * _NBINS_C + rev_bins
    hzv = tl.load(hist_z2_all_ptr + off)
    hzi = tl.load(hist_z2_all_ptr + N_frames * _NBINS_C + off) if HAS_IGN else tl.zeros((_NBINS_C,), dtype=tl.int32)
    hc = hzv + hzi

    low12 = 2048 if IS_FP32_Z else tl.where(b1z >= 512, 0, 4095).to(tl.uint32)
    uz_mid = (((b1z.to(tl.uint32) << 10) | rev_bins.to(tl.uint32)) << 12) | low12
    z_mid = _q4_mono2f(tl.minimum(tl.maximum(uz_mid, 0x00800000), 0xFF7FFFFF))
    emp_m = tl.load(emp_margin_ptr)
    emp_tau = tl.load(emp_tau_ptr) if USE_EMP_SOFTCAP else 0.0
    hsp = hzv.to(tl.float64) * _g20d_softcap_sp_val(z_mid + emp_m, emp_tau, USE_SOFTCAP=USE_EMP_SOFTCAP).to(tl.float64)

    cs = tl.cumsum(hc, axis=0)
    br = tl.minimum(tl.min(tl.where((cs >= kr1) & (kr1 > 0), bins, _NBINS_C), axis=0), _NBINS_C - 1)
    b2z = (_NBINS_C - 1) - br

    ab2_c = tl.sum(tl.where(bins < br, hc, 0))
    ab2_sp = tl.sum(tl.where(bins < br, hsp, 0.0))
    tie_c = tl.sum(tl.where(bins == br, hc, 0))
    tie_sp = tl.sum(tl.where(bins == br, hsp, 0.0))

    kr2 = tl.maximum(kr1 - ab2_c, 0)
    alpha_z = tl.where(tie_c > 0, kr2.to(tl.float64) / tie_c.to(tl.float64), 0.0)
    alpha_z = tl.minimum(tl.maximum(alpha_z, 0.0), 1.0)
    k_emp_f = tl.maximum(tl.load(mb + 11), 1.0)
    tot_sp = (ab_sp.to(tl.float64) + ab2_sp + alpha_z * tie_sp).to(tl.float32)

    tl.store(mb + 8, tot_sp / k_emp_f)
    tl.store(mb + 9, alpha_z.to(tl.float32))
    tl.store(ib_p + 3, (b1z << 10) | b2z)


@triton.jit
def _g20d_s4_final_reduce_kernel(
    s4_meta_ptr,        # [N_frames, 20] fp32
    s4_coeffs_out_ptr,  # [N_frames, 8] fp32
    synced_denoms3_ptr,
    losses2_out_ptr,
    total_out_ptr,
    eff_s4_w2_ptr,
    ohem_w_ptr,
    asl_w_ptr,
    tv_w_ptr,
    emp_w_ptr,
    tv_alpha_ptr,
    tv_beta_ptr,
    tv_gamma_ptr,
    dice_eps_ptr,
    inv_ws,
    N_frames,
    DO_PASS1: tl.constexpr,
    DO_P1_OHEM: tl.constexpr,
    OHEM_VIS_ONLY: tl.constexpr,
    DO_P1_ASL: tl.constexpr,
    ASL_VIS_ONLY: tl.constexpr,
    DO_P1_TV: tl.constexpr,
    DO_P1_EMPTY: tl.constexpr,
    DO_UNC: tl.constexpr,
    USE_SYNCED_DENOMS: tl.constexpr,
    COMPUTE_TOTAL: tl.constexpr,
    MULTI_PASS_F: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    z0 = tl.zeros((BLOCK_F,), dtype=tl.float32)
    w_p1_ext = tl.load(eff_s4_w2_ptr + 0) if COMPUTE_TOTAL else 1.0
    w_unc_ext = tl.load(eff_s4_w2_ptr + 1) if COMPUTE_TOTAL else 1.0

    if not MULTI_PASS_F:
        offs = tl.arange(0, BLOCK_F)
        m = offs < N_frames
        mb = s4_meta_ptr + offs * 20
        cb = s4_coeffs_out_ptr + offs * 8

        if DO_PASS1:
            fw = tl.load(mb + 5, mask=m, other=0.0)
            vis_fw = tl.load(mb + 6, mask=m, other=0.0)
            emp_fw = tl.load(mb + 7, mask=m, other=0.0)
            if USE_SYNCED_DENOMS:
                vis_g = tl.load(synced_denoms3_ptr + 0)
                fw_g = tl.load(synced_denoms3_ptr + 1)
                vis_sum = tl.maximum(vis_g, 1.0) * inv_ws
                any_vis = tl.where(vis_g > 0.0, 1.0, 0.0)
                fw_sum = tl.maximum(fw_g, 1.0) * inv_ws
                any_v = tl.where(fw_g > 0.0, 1.0, 0.0)
                any_emp = tl.where(tl.sum(emp_fw) > 0.0, 1.0, 0.0) * any_v
            else:
                fw_raw = tl.sum(fw)
                fw_sum = tl.maximum(fw_raw, 1.0)
                any_v = tl.where(fw_raw > 0.0, 1.0, 0.0)
                vis_raw = tl.sum(vis_fw)
                vis_sum = tl.maximum(vis_raw, 1.0)
                any_vis = tl.where(vis_raw > 0.0, 1.0, 0.0)
                any_emp = tl.where(tl.sum(emp_fw) > 0.0, 1.0, 0.0)
            tot_p1 = 0.0

            if DO_P1_OHEM:
                ow = tl.load(ohem_w_ptr)
                bn = tl.load(mb + 3, mask=m, other=0.0)
                bd = tl.maximum(tl.load(mb + 4, mask=m, other=1.0), 1.0)
                if OHEM_VIS_ONLY:
                    tot_p1 += ow * tl.where(any_vis > 0.0, tl.sum(tl.where(m & (vis_fw > 0.0), (bn / bd) * vis_fw, 0.0)) / vis_sum, 0.0)
                    tl.store(cb + 0, tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), (w_p1_ext * ow) * (vis_fw / vis_sum) / bd, 0.0), mask=m)
                else:
                    tot_p1 += ow * tl.where(any_v > 0.0, tl.sum(tl.where(m & (fw > 0.0), (bn / bd) * fw, 0.0)) / fw_sum, 0.0)
                    tl.store(cb + 0, tl.where(m & (fw > 0.0) & (any_v > 0.0), (w_p1_ext * ow) * (fw / fw_sum) / bd, 0.0), mask=m)
            else:
                tl.store(cb + 0, z0, mask=m)

            if DO_P1_TV:
                tw = tl.load(tv_w_ptr)
                tva = tl.load(tv_alpha_ptr)
                tvb = tl.load(tv_beta_ptr)
                tvg = tl.load(tv_gamma_ptr)
                deps = tl.load(dice_eps_ptr)
                tp = tl.load(mb + 0, mask=m, other=0.0)
                fp = tl.load(mb + 1, mask=m, other=0.0)
                fn = tl.load(mb + 2, mask=m, other=0.0)
                f_tv, ft_m, num, den = _g20d_focal_tversky(tp, fp, fn, tva, tvb, deps, tvg)
                tot_p1 += tw * tl.where(any_vis > 0.0, tl.sum(tl.where(m & (vis_fw > 0.0), f_tv * vis_fw, 0.0)) / vis_sum, 0.0)
                inv_d2 = tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), ((w_p1_ext * tw) * ft_m * (vis_fw / vis_sum)) / (den * den), 0.0)
                inv_nz = inv_d2 != 0.0
                tl.store(cb + 1, tl.where(inv_nz, -(den - num) * inv_d2, 0.0), mask=m)
                tl.store(cb + 2, tl.where(inv_nz, tva * num * inv_d2, 0.0), mask=m)
                tl.store(cb + 3, tl.where(inv_nz, -tvb * num * inv_d2, 0.0), mask=m)
            else:
                tl.store(cb + 1, z0, mask=m)
                tl.store(cb + 2, z0, mask=m)
                tl.store(cb + 3, z0, mask=m)

            if DO_P1_EMPTY:
                ew = tl.load(emp_w_ptr)
                f_emp = tl.load(mb + 8, mask=m, other=0.0)
                k_ef = tl.maximum(tl.load(mb + 11, mask=m, other=1.0), 1.0)
                tot_p1 += ew * tl.where(any_emp > 0.0, tl.sum(tl.where(m & (emp_fw > 0.0), f_emp * emp_fw, 0.0)) / fw_sum, 0.0)
                tl.store(cb + 4, tl.where(m & (emp_fw > 0.0) & (any_emp > 0.0), (w_p1_ext * ew) * (emp_fw / fw_sum) / k_ef, 0.0), mask=m)
            else:
                tl.store(cb + 4, z0, mask=m)

            if DO_P1_ASL:
                aw = tl.load(asl_w_ptr)
                an = tl.load(mb + 10, mask=m, other=0.0)
                ad = tl.maximum(tl.load(mb + 15, mask=m, other=1.0), 1.0)
                if ASL_VIS_ONLY:
                    tot_p1 += aw * tl.where(any_vis > 0.0, tl.sum(tl.where(m & (vis_fw > 0.0), (an / ad) * vis_fw, 0.0)) / vis_sum, 0.0)
                    tl.store(cb + 6, tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), (w_p1_ext * aw) * (vis_fw / vis_sum) / ad, 0.0), mask=m)
                else:
                    tot_p1 += aw * tl.where(any_v > 0.0, tl.sum(tl.where(m & (fw > 0.0), (an / ad) * fw, 0.0)) / fw_sum, 0.0)
                    tl.store(cb + 6, tl.where(m & (fw > 0.0) & (any_v > 0.0), (w_p1_ext * aw) * (fw / fw_sum) / ad, 0.0), mask=m)
            else:
                tl.store(cb + 6, z0, mask=m)
        else:
            tot_p1 = 0.0
            tl.store(cb + 0, z0, mask=m)
            tl.store(cb + 1, z0, mask=m)
            tl.store(cb + 2, z0, mask=m)
            tl.store(cb + 3, z0, mask=m)
            tl.store(cb + 4, z0, mask=m)
            tl.store(cb + 6, z0, mask=m)

        if DO_UNC:
            vis_u = tl.load(mb + 14, mask=m, other=0.0)
            if USE_SYNCED_DENOMS:
                vu_g = tl.load(synced_denoms3_ptr + 2)
                vu_sum = tl.maximum(vu_g, 1.0) * inv_ws
                any_vu = tl.where(vu_g > 0.0, 1.0, 0.0)
            else:
                vu_raw = tl.sum(vis_u)
                vu_sum = tl.maximum(vu_raw, 1.0)
                any_vu = tl.where(vu_raw > 0.0, 1.0, 0.0)
            u_num = tl.load(mb + 12, mask=m, other=0.0)
            u_den = tl.maximum(tl.load(mb + 13, mask=m, other=1.0), 1.0)
            loss_u = tl.where(any_vu > 0.0, tl.sum(tl.where(m & (vis_u > 0.0), (u_num / u_den) * vis_u, 0.0)) / vu_sum, 0.0)
            tl.store(cb + 5, tl.where(m & (vis_u > 0.0) & (any_vu > 0.0), w_unc_ext * (vis_u / vu_sum) / u_den, 0.0), mask=m)
        else:
            loss_u = 0.0
            tl.store(cb + 5, z0, mask=m)
    else:
        fw_raw = 0.0
        vis_raw = 0.0
        emp_raw = 0.0
        vu_raw = 0.0
        for start in range(0, N_frames, BLOCK_F):
            offs = start + tl.arange(0, BLOCK_F)
            m = offs < N_frames
            mb = s4_meta_ptr + offs * 20
            if DO_PASS1:
                fw_raw += tl.sum(tl.load(mb + 5, mask=m, other=0.0))
                vis_raw += tl.sum(tl.load(mb + 6, mask=m, other=0.0))
                emp_raw += tl.sum(tl.load(mb + 7, mask=m, other=0.0))
            if DO_UNC:
                vu_raw += tl.sum(tl.load(mb + 14, mask=m, other=0.0))

        if USE_SYNCED_DENOMS:
            vis_g = tl.load(synced_denoms3_ptr + 0)
            fw_g = tl.load(synced_denoms3_ptr + 1)
            vu_g = tl.load(synced_denoms3_ptr + 2)
            vis_sum = tl.maximum(vis_g, 1.0) * inv_ws
            any_vis = tl.where(vis_g > 0.0, 1.0, 0.0)
            fw_sum = tl.maximum(fw_g, 1.0) * inv_ws
            any_v = tl.where(fw_g > 0.0, 1.0, 0.0)
            any_emp = tl.where(emp_raw > 0.0, 1.0, 0.0) * any_v
            vu_sum = tl.maximum(vu_g, 1.0) * inv_ws
            any_vu = tl.where(vu_g > 0.0, 1.0, 0.0)
        else:
            fw_sum = tl.maximum(fw_raw, 1.0)
            any_v = tl.where(fw_raw > 0.0, 1.0, 0.0)
            vis_sum = tl.maximum(vis_raw, 1.0)
            any_vis = tl.where(vis_raw > 0.0, 1.0, 0.0)
            any_emp = tl.where(emp_raw > 0.0, 1.0, 0.0)
            vu_sum = tl.maximum(vu_raw, 1.0)
            any_vu = tl.where(vu_raw > 0.0, 1.0, 0.0)

        ow = tl.load(ohem_w_ptr) if (DO_PASS1 and DO_P1_OHEM) else 0.0
        aw = tl.load(asl_w_ptr) if (DO_PASS1 and DO_P1_ASL) else 0.0
        tw = tl.load(tv_w_ptr) if (DO_PASS1 and DO_P1_TV) else 0.0
        tva = tl.load(tv_alpha_ptr) if (DO_PASS1 and DO_P1_TV) else 0.5
        tvb = tl.load(tv_beta_ptr) if (DO_PASS1 and DO_P1_TV) else 0.5
        tvg = tl.load(tv_gamma_ptr) if (DO_PASS1 and DO_P1_TV) else 1.0
        deps = tl.load(dice_eps_ptr) if (DO_PASS1 and DO_P1_TV) else 1.0
        ew = tl.load(emp_w_ptr) if (DO_PASS1 and DO_P1_EMPTY) else 0.0

        num_p1_ohem = 0.0
        num_p1_asl = 0.0
        num_p1_tv = 0.0
        num_p1_emp = 0.0
        num_u = 0.0
        for start in range(0, N_frames, BLOCK_F):
            offs = start + tl.arange(0, BLOCK_F)
            m = offs < N_frames
            mb = s4_meta_ptr + offs * 20
            cb = s4_coeffs_out_ptr + offs * 8

            if DO_PASS1:
                fw = tl.load(mb + 5, mask=m, other=0.0)
                vis_fw = tl.load(mb + 6, mask=m, other=0.0)
                emp_fw = tl.load(mb + 7, mask=m, other=0.0)

                if DO_P1_OHEM:
                    bn = tl.load(mb + 3, mask=m, other=0.0)
                    bd = tl.maximum(tl.load(mb + 4, mask=m, other=1.0), 1.0)
                    if OHEM_VIS_ONLY:
                        num_p1_ohem += tl.sum(tl.where(m & (vis_fw > 0.0), (bn / bd) * vis_fw, 0.0))
                        tl.store(cb + 0, tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), (w_p1_ext * ow) * (vis_fw / vis_sum) / bd, 0.0), mask=m)
                    else:
                        num_p1_ohem += tl.sum(tl.where(m & (fw > 0.0), (bn / bd) * fw, 0.0))
                        tl.store(cb + 0, tl.where(m & (fw > 0.0) & (any_v > 0.0), (w_p1_ext * ow) * (fw / fw_sum) / bd, 0.0), mask=m)
                else:
                    tl.store(cb + 0, z0, mask=m)

                if DO_P1_TV:
                    tp = tl.load(mb + 0, mask=m, other=0.0)
                    fp = tl.load(mb + 1, mask=m, other=0.0)
                    fn = tl.load(mb + 2, mask=m, other=0.0)
                    f_tv, ft_m, num, den = _g20d_focal_tversky(tp, fp, fn, tva, tvb, deps, tvg)
                    num_p1_tv += tl.sum(tl.where(m & (vis_fw > 0.0), f_tv * vis_fw, 0.0))
                    inv_d2 = tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), ((w_p1_ext * tw) * ft_m * (vis_fw / vis_sum)) / (den * den), 0.0)
                    inv_nz = inv_d2 != 0.0
                    tl.store(cb + 1, tl.where(inv_nz, -(den - num) * inv_d2, 0.0), mask=m)
                    tl.store(cb + 2, tl.where(inv_nz, tva * num * inv_d2, 0.0), mask=m)
                    tl.store(cb + 3, tl.where(inv_nz, -tvb * num * inv_d2, 0.0), mask=m)
                else:
                    tl.store(cb + 1, z0, mask=m)
                    tl.store(cb + 2, z0, mask=m)
                    tl.store(cb + 3, z0, mask=m)

                if DO_P1_EMPTY:
                    f_emp = tl.load(mb + 8, mask=m, other=0.0)
                    k_ef = tl.maximum(tl.load(mb + 11, mask=m, other=1.0), 1.0)
                    num_p1_emp += tl.sum(tl.where(m & (emp_fw > 0.0), f_emp * emp_fw, 0.0))
                    tl.store(cb + 4, tl.where(m & (emp_fw > 0.0) & (any_emp > 0.0), (w_p1_ext * ew) * (emp_fw / fw_sum) / k_ef, 0.0), mask=m)
                else:
                    tl.store(cb + 4, z0, mask=m)

                if DO_P1_ASL:
                    an = tl.load(mb + 10, mask=m, other=0.0)
                    ad = tl.maximum(tl.load(mb + 15, mask=m, other=1.0), 1.0)
                    if ASL_VIS_ONLY:
                        num_p1_asl += tl.sum(tl.where(m & (vis_fw > 0.0), (an / ad) * vis_fw, 0.0))
                        tl.store(cb + 6, tl.where(m & (vis_fw > 0.0) & (any_vis > 0.0), (w_p1_ext * aw) * (vis_fw / vis_sum) / ad, 0.0), mask=m)
                    else:
                        num_p1_asl += tl.sum(tl.where(m & (fw > 0.0), (an / ad) * fw, 0.0))
                        tl.store(cb + 6, tl.where(m & (fw > 0.0) & (any_v > 0.0), (w_p1_ext * aw) * (fw / fw_sum) / ad, 0.0), mask=m)
                else:
                    tl.store(cb + 6, z0, mask=m)
            else:
                tl.store(cb + 0, z0, mask=m)
                tl.store(cb + 1, z0, mask=m)
                tl.store(cb + 2, z0, mask=m)
                tl.store(cb + 3, z0, mask=m)
                tl.store(cb + 4, z0, mask=m)
                tl.store(cb + 6, z0, mask=m)

            if DO_UNC:
                vis_u = tl.load(mb + 14, mask=m, other=0.0)
                u_num = tl.load(mb + 12, mask=m, other=0.0)
                u_den = tl.maximum(tl.load(mb + 13, mask=m, other=1.0), 1.0)
                num_u += tl.sum(tl.where(m & (vis_u > 0.0), (u_num / u_den) * vis_u, 0.0))
                tl.store(cb + 5, tl.where(m & (vis_u > 0.0) & (any_vu > 0.0), w_unc_ext * (vis_u / vu_sum) / u_den, 0.0), mask=m)
            else:
                tl.store(cb + 5, z0, mask=m)

        tot_p1 = 0.0
        if DO_PASS1:
            if DO_P1_OHEM:
                tot_p1 += ow * (tl.where(any_vis > 0.0, num_p1_ohem / vis_sum, 0.0) if OHEM_VIS_ONLY else tl.where(any_v > 0.0, num_p1_ohem / fw_sum, 0.0))
            if DO_P1_TV:
                tot_p1 += tw * tl.where(any_vis > 0.0, num_p1_tv / vis_sum, 0.0)
            if DO_P1_EMPTY:
                tot_p1 += ew * tl.where(any_emp > 0.0, num_p1_emp / fw_sum, 0.0)
            if DO_P1_ASL:
                tot_p1 += aw * (tl.where(any_vis > 0.0, num_p1_asl / vis_sum, 0.0) if ASL_VIS_ONLY else tl.where(any_v > 0.0, num_p1_asl / fw_sum, 0.0))
        loss_u = tl.where(any_vu > 0.0, num_u / vu_sum, 0.0) if DO_UNC else 0.0

    tl.store(losses2_out_ptr + 0, tot_p1)
    tl.store(losses2_out_ptr + 1, loss_u)
    if COMPUTE_TOTAL:
        tl.store(total_out_ptr, (w_p1_ext * tot_p1 if DO_PASS1 else 0.0) + (w_unc_ext * loss_u if DO_UNC else 0.0))


@triton.jit
def _g20d_s4_unc_pass1_bwd_kernel(
    p1_ptr,
    ul_ptr,
    gt_area_ptr,
    flags_u8_ptr,
    ign_s4_ptr,
    vf_ptr,
    has_area_cnt_ptr,
    s4_meta_ptr,        # [N_frames, 20] fp32
    s4_imeta_ptr,
    s4_coeffs_ptr,      # [N_frames, 8] fp32
    grad_losses2_ptr,
    d_p1_out_ptr,
    d_ul_out_ptr,
    pos_w_ptr,
    emp_margin_ptr,
    emp_tau_ptr,
    asl_alpha_ptr,
    asl_gp_ptr,
    asl_gn_ptr,
    asl_m_ptr,
    asl_eps1_ptr,
    H4,
    W4,
    T_sub,
    stride_p1b,
    stride_p1t,
    stride_p1h,
    stride_p1w,
    stride_ulb,
    stride_ult,
    stride_ulh,
    stride_ulw,
    stride_dpb,
    stride_dpt,
    stride_dub,
    stride_dut,
    HAS_IGN: tl.constexpr,
    DO_PASS1: tl.constexpr,
    DO_P1_OHEM: tl.constexpr,
    DO_P1_ASL: tl.constexpr,
    USE_ASL_MARGIN: tl.constexpr,
    DO_P1_TV: tl.constexpr,
    DO_P1_EMPTY: tl.constexpr,
    USE_EMP_SOFTCAP: tl.constexpr,
    DO_UNC: tl.constexpr,
    SCALAR_GRAD: tl.constexpr,
    UNC_BD_BOOST: tl.constexpr,
    UNC_ALPHA: tl.constexpr,
    UNC_GAMMA: tl.constexpr,
    BH4: tl.constexpr,
    BW4: tl.constexpr,
):
    px = tl.program_id(0)
    py = tl.program_id(1)
    pf = tl.program_id(2)
    b = pf // T_sub
    t = pf - b * T_sub
    oh = py * BH4 + tl.arange(0, BH4)
    ow = px * BW4 + tl.arange(0, BW4)
    inb = (oh < H4)[:, None] & (ow < W4)[None, :]
    flat4 = oh[:, None] * W4 + ow[None, :]
    base4 = pf * (H4 * W4)

    vf_f = tl.load(vf_ptr + pf)
    frame_active = vf_f > 0.0
    if HAS_IGN:
        ign4_raw = tl.load(ign_s4_ptr + base4 + flat4, mask=inb, other=1.0).to(tl.float32)
        ign4 = tl.where(ign4_raw == ign4_raw, tl.minimum(tl.maximum(ign4_raw, 0.0), 1.0), 1.0)
        pv_unc = tl.where(inb & frame_active, 1.0 - ign4, 0.0)
        pv_p1 = tl.where(inb, (1.0 - ign4) * vf_f, 0.0)
        is_valid_p1 = inb & (pv_p1 > 0.5)
        pix_active_s4 = inb & (pv_unc > 0.0)
    else:
        pix_active_s4 = inb & frame_active
        pv_unc = tl.where(pix_active_s4, 1.0, 0.0)
        pv_p1 = pv_unc
        is_valid_p1 = pix_active_s4

    p1 = tl.load(
        p1_ptr + b * stride_p1b + t * stride_p1t + oh[:, None] * stride_p1h + ow[None, :] * stride_p1w,
        mask=pix_active_s4,
        other=0.0,
    ).to(tl.float32)

    cb = s4_coeffs_ptr + pf * 8

    if DO_PASS1:
        g_p1 = tl.load(grad_losses2_ptr + 0)
        y_a_raw = tl.load(gt_area_ptr + base4 + flat4, mask=pix_active_s4, other=0.0)
        y_a = tl.where(pix_active_s4 & (y_a_raw == y_a_raw), y_a_raw, 0.0)
        p = tl.sigmoid(p1)
        dp1 = tl.zeros((BH4, BW4), dtype=tl.float32)
        if DO_P1_OHEM:
            c_bce = tl.load(cb + 0) * g_p1
            if c_bce != 0.0:
                pos_w = tl.load(pos_w_ptr)
                dp1 += tl.where(pix_active_s4, (c_bce * pv_p1) * _q4_bce_pw_grad(p, y_a, pos_w), 0.0)
        if DO_P1_ASL:
            c_asl = tl.load(cb + 6) * g_p1
            if c_asl != 0.0:
                a_al = tl.load(asl_alpha_ptr)
                a_gp = tl.load(asl_gp_ptr)
                a_gn = tl.load(asl_gn_ptr)
                a_m = tl.load(asl_m_ptr)
                a_e1 = tl.load(asl_eps1_ptr)
                dp1 += tl.where(pix_active_s4, (c_asl * pv_p1) * _g20d_asl_grad(p1, y_a, a_al, a_gp, a_gn, a_m, a_e1, USE_ASL_MARGIN=USE_ASL_MARGIN), 0.0)
        if DO_P1_TV:
            c_tp = tl.load(cb + 1) * g_p1
            c_fp = tl.load(cb + 2) * g_p1
            c_fn = tl.load(cb + 3) * g_p1
            if (tl.abs(c_tp) + tl.abs(c_fp) + tl.abs(c_fn)) > 0.0:
                if HAS_IGN:
                    dp = c_tp * (y_a * pv_p1 * pv_p1) + c_fp * ((1.0 - y_a) * pv_p1) + c_fn * (y_a * pv_p1)
                else:
                    dp = (c_tp + c_fn) * y_a + c_fp * (1.0 - y_a)
                dp1 += tl.where(pix_active_s4 & (dp != 0.0), (p * (1.0 - p)) * dp, 0.0)
        if DO_P1_EMPTY:
            ib_p = s4_imeta_ptr + pf * 4
            zm = tl.load(ib_p + 2)
            c_emp = tl.load(cb + 4) * g_p1
            if (zm != 0) & (c_emp != 0.0):
                z_ok = is_valid_p1 & (p1 == p1)
                if zm == 1:
                    sel_z = tl.where(z_ok, 1.0, 0.0)
                else:
                    z_m = tl.where(z_ok, p1, -1.0e4)
                    uz20 = (_q4_f2mono(z_m) >> 12).to(tl.int32)
                    tau20 = tl.load(ib_p + 3)
                    alpha_z = tl.load(s4_meta_ptr + pf * 20 + 9)
                    sel_z = tl.where(z_ok, tl.where(uz20 > tau20, 1.0, tl.where(uz20 == tau20, alpha_z, 0.0)), 0.0)
                emp_m = tl.load(emp_margin_ptr)
                emp_tau = tl.load(emp_tau_ptr) if USE_EMP_SOFTCAP else 0.0
                dp1 += tl.where(z_ok, (c_emp * sel_z) * _g20d_softcap_sp_grad(p1 + emp_m, emp_tau, USE_SOFTCAP=USE_EMP_SOFTCAP), 0.0)
        dp1 = tl.where(pix_active_s4, dp1, 0.0)
        tl.store(d_p1_out_ptr + b * stride_dpb + t * stride_dpt + flat4, dp1.to(d_p1_out_ptr.dtype.element_ty), mask=inb)

    if DO_UNC:
        g_u = tl.load(grad_losses2_ptr + 0) if SCALAR_GRAD else tl.load(grad_losses2_ptr + 1)
        c_u = tl.load(cb + 5) * g_u
        if c_u == 0.0:
            tl.store(d_ul_out_ptr + b * stride_dub + t * stride_dut + flat4, tl.zeros((BH4, BW4), dtype=d_ul_out_ptr.dtype.element_ty), mask=inb)
        else:
            ul = tl.load(
                ul_ptr + b * stride_ulb + t * stride_ult + oh[:, None] * stride_ulh + ow[None, :] * stride_ulw,
                mask=pix_active_s4,
                other=0.0,
            ).to(tl.float32)
            use_area = tl.load(has_area_cnt_ptr + pf) > 0
            fb_ptr = flags_u8_ptr + base4
            dil = tl.zeros((BH4, BW4), dtype=tl.int32)
            ero = tl.full((BH4, BW4), 1, dtype=tl.int32)
            gt_center = tl.zeros((BH4, BW4), dtype=tl.int32)
            for dr in tl.static_range(-1, 2):
                nh = oh + dr
                nh_ok = (nh >= 0) & (nh < H4)
                for dc in tl.static_range(-1, 2):
                    nw = ow + dc
                    nok = nh_ok[:, None] & ((nw >= 0) & (nw < W4))[None, :]
                    fl = tl.load(fb_ptr + nh[:, None] * W4 + nw[None, :], mask=nok, other=0).to(tl.int32)
                    gb = tl.where(use_area, fl & 1, (fl >> 1) & 1)
                    dil = tl.where(nok, dil | gb, dil)
                    ero = tl.where(nok, ero & gb, ero)
                    if (dr == 0) & (dc == 0):
                        gt_center = gb

            band = tl.where(inb & (dil > ero), 1.0, 0.0)
            err_t = tl.where((p1 > 0.0) != (gt_center != 0), 1.0, 0.0)
            pix_w = tl.where(pix_active_s4, (1.0 + UNC_BD_BOOST * band) * pv_unc, 0.0)

            bce_u = _q4_bce_pw(ul, err_t, 1.0)
            pu = tl.sigmoid(ul)
            p_t = pu * err_t + (1.0 - pu) * (1.0 - err_t)
            q_t = tl.maximum(1.0 - p_t, 0.0)
            alpha_t = UNC_ALPHA * err_t + (1.0 - UNC_ALPHA) * (1.0 - err_t)
            sign = 1.0 - 2.0 * err_t
            q_pow = (q_t * q_t) if (UNC_GAMMA == 2.0) else tl.exp(UNC_GAMMA * tl.log(tl.maximum(q_t, 1.0e-30)))
            pt_bce = tl.where(p_t > 1.0e-30, p_t * bce_u, 0.0)
            d_focal = alpha_t * sign * q_pow * (q_t + UNC_GAMMA * pt_bce)
            dul = tl.where(pix_active_s4, (c_u * pix_w) * d_focal, 0.0)
            tl.store(d_ul_out_ptr + b * stride_dub + t * stride_dut + flat4, dul.to(d_ul_out_ptr.dtype.element_ty), mask=inb)


# ---------------------------------------------------------------------------
# Pure-PyTorch FP32 Reference / CPU Fallback (L0–L4, Analytical + Autograd)
# ---------------------------------------------------------------------------
def _ref_softcap_sp_val(x: torch.Tensor, tau: float | torch.Tensor) -> torch.Tensor:
    sp = F.softplus(x)
    if isinstance(tau, torch.Tensor):
        tau_f = tau.to(device=x.device, dtype=torch.float32)
        use_cap = torch.isfinite(tau_f) & (tau_f > 0.0)
        tau_s = torch.where(use_cap, tau_f, torch.ones_like(tau_f))
        return torch.where(use_cap, tau_s * torch.tanh(sp / tau_s), sp)
    if (not math.isfinite(tau)) or tau <= 0.0:
        return sp
    return tau * torch.tanh(sp / tau)


def _ref_softcap_sp_grad(x: torch.Tensor, tau: float | torch.Tensor) -> torch.Tensor:
    sig = torch.sigmoid(x)
    if isinstance(tau, torch.Tensor):
        tau_f = tau.to(device=x.device, dtype=torch.float32)
        use_cap = torch.isfinite(tau_f) & (tau_f > 0.0)
        tau_s = torch.where(use_cap, tau_f, torch.ones_like(tau_f))
        u = F.softplus(x) / tau_s
        e2 = torch.exp(-2.0 * u)
        denom = 1.0 + e2
        sech2 = (4.0 * e2) / (denom * denom)
        return torch.where(use_cap, sech2 * sig, sig)
    if (not math.isfinite(tau)) or tau <= 0.0:
        return sig
    u = F.softplus(x) / tau
    e2 = torch.exp(-2.0 * u)
    denom = 1.0 + e2
    sech2 = (4.0 * e2) / (denom * denom)
    return sech2 * sig


def _ref_asl_val_and_grad(
    z: torch.Tensor,
    y: torch.Tensor,
    alpha: float | torch.Tensor,
    gp: float | torch.Tensor,
    gn: float | torch.Tensor,
    m_neg: float | torch.Tensor,
    eps1: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    p = torch.sigmoid(z)
    q_pos = torch.sigmoid(-z)
    sp_neg = F.softplus(-z)
    sp_pos = F.softplus(z)

    if isinstance(gp, torch.Tensor):
        q_pow = torch.where(gp > 0.0, torch.exp(-gp * sp_pos), torch.ones_like(z))
    else:
        q_pow = torch.exp(-gp * sp_pos) if gp > 0.0 else torch.ones_like(z)
    loss_pos = y * alpha * q_pow * sp_neg
    p_sp = torch.where(p > 1.0e-30, p * sp_neg, torch.zeros_like(z))
    d_pos = -y * alpha * q_pow * (q_pos + gp * p_sp)

    if isinstance(m_neg, torch.Tensor) or isinstance(gn, torch.Tensor):
        gn_t = gn if isinstance(gn, torch.Tensor) else torch.tensor(float(gn), dtype=torch.float32, device=z.device)
        m_t = m_neg if isinstance(m_neg, torch.Tensor) else torch.tensor(float(m_neg), dtype=torch.float32, device=z.device)
        p_pow_0 = torch.where(gn_t > 0.0, torch.exp(-gn_t * sp_neg), torch.ones_like(z))
        loss_neg_0 = (1.0 - y) * (1.0 - alpha) * p_pow_0 * sp_pos
        q_sp = torch.where(q_pos > 1.0e-30, q_pos * sp_pos, torch.zeros_like(z))
        d_neg_0 = (1.0 - y) * (1.0 - alpha) * p_pow_0 * (p + gn_t * q_sp)

        m_c = m_t.clamp(0.0, 1.0 - 1.0e-6)
        pm_raw = p - m_c
        active = pm_raw > 0.0
        pm = torch.where(active, pm_raw, torch.full_like(p, 0.5))
        pm_pow = torch.where(active, torch.where(gn_t > 0.0, torch.exp(gn_t * torch.log(pm)), torch.ones_like(pm)), torch.zeros_like(pm))
        one_m_pm = (q_pos + m_c).clamp(min=1.0e-30)
        neg_log1m = torch.where(pm < 0.5, -torch.log1p(-pm), -torch.log(one_m_pm))
        loss_neg_m = torch.where(active, (1.0 - y) * (1.0 - alpha) * pm_pow * neg_log1m, torch.zeros_like(z))
        ratio = torch.where(pm > 1.0e-4, neg_log1m / pm, 1.0 + pm * (0.5 + pm * (1.0 / 3.0)))
        d_neg_m = torch.where(
            active,
            (1.0 - y) * (1.0 - alpha) * (p * q_pos) * pm_pow * ((1.0 / one_m_pm) + gn_t * ratio),
            torch.zeros_like(z),
        )
        loss_neg = torch.where(m_t <= 0.0, loss_neg_0, loss_neg_m)
        d_neg = torch.where(m_t <= 0.0, d_neg_0, d_neg_m)
    elif m_neg <= 0.0:
        p_pow = torch.exp(-gn * sp_neg) if gn > 0.0 else torch.ones_like(z)
        loss_neg = (1.0 - y) * (1.0 - alpha) * p_pow * sp_pos
        q_sp = torch.where(q_pos > 1.0e-30, q_pos * sp_pos, torch.zeros_like(z))
        d_neg = (1.0 - y) * (1.0 - alpha) * p_pow * (p + gn * q_sp)
    else:
        m_c = min(max(float(m_neg), 0.0), 1.0 - 1.0e-6)
        pm_raw = p - m_c
        active = pm_raw > 0.0
        pm = torch.where(active, pm_raw, torch.full_like(p, 0.5))
        pm_pow = torch.where(active, torch.exp(gn * torch.log(pm)) if gn > 0.0 else torch.ones_like(pm), torch.zeros_like(pm))
        one_m_pm = (q_pos + m_c).clamp(min=1.0e-30)
        neg_log1m = torch.where(pm < 0.5, -torch.log1p(-pm), -torch.log(one_m_pm))
        loss_neg = torch.where(active, (1.0 - y) * (1.0 - alpha) * pm_pow * neg_log1m, torch.zeros_like(z))
        ratio = torch.where(pm > 1.0e-4, neg_log1m / pm, 1.0 + pm * (0.5 + pm * (1.0 / 3.0)))
        d_neg = torch.where(
            active,
            (1.0 - y) * (1.0 - alpha) * (p * q_pos) * pm_pow * ((1.0 / one_m_pm) + gn * ratio),
            torch.zeros_like(z),
        )

    loss_poly = eps1 * (y * q_pos + (1.0 - y) * p)
    d_poly = eps1 * (1.0 - 2.0 * y) * (p * q_pos)
    return loss_pos + loss_neg + loss_poly, d_pos + d_neg + d_poly


def _ref_occ_val_and_grad(
    o_f: torch.Tensor,
    gv: torch.Tensor,
    iou_f: torch.Tensor,
    occ_pw: float | torch.Tensor,
    occ_fg_pos: float | torch.Tensor,
    occ_fg_neg: float | torch.Tensor,
    ia_alpha: float | torch.Tensor,
    ia_min: float | torch.Tensor,
    vfl_floor: float | torch.Tensor,
    vfl_alpha: float | torch.Tensor,
    occ_mode_id: int,
    do_occ_focal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = o_f.device
    pw_t = occ_pw.detach().float() if isinstance(occ_pw, torch.Tensor) else torch.tensor(occ_pw, dtype=torch.float32, device=dev)
    fgp_t = occ_fg_pos.detach().float() if isinstance(occ_fg_pos, torch.Tensor) else torch.tensor(occ_fg_pos, dtype=torch.float32, device=dev)
    fgn_t = occ_fg_neg.detach().float() if isinstance(occ_fg_neg, torch.Tensor) else torch.tensor(occ_fg_neg, dtype=torch.float32, device=dev)
    ia_a_t = ia_alpha.detach().float() if isinstance(ia_alpha, torch.Tensor) else torch.tensor(ia_alpha, dtype=torch.float32, device=dev)
    ia_m_t = ia_min.detach().float() if isinstance(ia_min, torch.Tensor) else torch.tensor(ia_min, dtype=torch.float32, device=dev)
    vf_fl_t = vfl_floor.detach().float() if isinstance(vfl_floor, torch.Tensor) else torch.tensor(vfl_floor, dtype=torch.float32, device=dev)
    vf_al_t = vfl_alpha.detach().float() if isinstance(vfl_alpha, torch.Tensor) else torch.tensor(vfl_alpha, dtype=torch.float32, device=dev)

    po = torch.sigmoid(o_f)
    if occ_mode_id == 0:
        bce_o = F.binary_cross_entropy_with_logits(o_f, gv, reduction="none", pos_weight=pw_t)
        d_bce = (1.0 + (pw_t - 1.0) * gv) * po - pw_t * gv
        if do_occ_focal:
            g_eff = gv * fgp_t + (1.0 - gv) * fgn_t
            pt = po * gv + (1.0 - po) * (1.0 - gv)
            qt = (1.0 - pt).clamp(min=0.0)
            q_pow = torch.where(
                g_eff > 0.0,
                torch.where(qt > 0.0, torch.exp(g_eff * torch.log(qt.clamp(min=1.0e-30))), torch.zeros_like(qt)),
                torch.ones_like(qt),
            )
            pt_bce = torch.where(pt > 1.0e-30, pt * bce_o, torch.zeros_like(bce_o))
            return q_pow * bce_o, q_pow * (d_bce + g_eff * (1.0 - 2.0 * gv) * pt_bce)
        return bce_o, d_bce

    q_o = torch.sigmoid(-o_f)
    sp_o = F.softplus(o_f)
    p_pow = torch.where(fgn_t > 0.0, torch.exp(-fgn_t * F.softplus(-o_f)), torch.ones_like(o_f))
    q_sp = torch.where(q_o > 1.0e-30, q_o * sp_o, torch.zeros_like(o_f))

    if occ_mode_id == 1:
        t_raw = torch.where(
            (po > 0.0) & (iou_f > 0.0),
            torch.exp(
                ia_a_t * torch.log(po.clamp(min=1.0e-30))
                + (1.0 - ia_a_t) * torch.log(iou_f.clamp(min=1.0e-30))
            ),
            torch.where(
                ia_a_t <= 0.0,
                iou_f,
                torch.where(ia_a_t >= 1.0, po, torch.zeros_like(po)),
            ),
        )
        t_occ = torch.maximum(t_raw, ia_m_t).clamp(max=1.0).detach()
        val_pos = pw_t * F.binary_cross_entropy_with_logits(o_f, t_occ, reduction="none")
        grad_pos = pw_t * (po - t_occ)
        val_neg = p_pow * sp_o
        grad_neg = p_pow * (po + fgn_t * q_sp)
        return gv * val_pos + (1.0 - gv) * val_neg, gv * grad_pos + (1.0 - gv) * grad_neg

    q_vfl = torch.maximum(vf_fl_t + (1.0 - vf_fl_t) * iou_f, vf_fl_t).clamp(max=1.0).detach()
    val_pos = pw_t * q_vfl * F.binary_cross_entropy_with_logits(o_f, q_vfl, reduction="none")
    grad_pos = pw_t * q_vfl * (po - q_vfl)
    val_neg = vf_al_t * p_pow * sp_o
    grad_neg = vf_al_t * p_pow * (po + fgn_t * q_sp)
    return gv * val_pos + (1.0 - gv) * val_neg, gv * grad_pos + (1.0 - gv) * grad_neg


def _ref_joint_empty_val_and_grad(
    z: torch.Tensor,
    o: torch.Tensor,
    margin: float,
    tau: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Smooth joint-empty value + exact analytical `(d/dz, d/do)` via `-logsumexp(-z, -o, -z-o)`."""
    a = -z
    b = -o
    c = a + b
    m = torch.maximum(torch.maximum(a, b), c)
    ea = torch.exp(a - m)
    eb = torch.exp(b - m)
    ec = torch.exp(c - m)
    s = ea + eb + ec
    z_j = -(m + torch.log(s))
    xj = z_j + margin
    val = _ref_softcap_sp_val(xj, tau)
    d_sp = _ref_softcap_sp_grad(xj, tau)
    inv_s = 1.0 / s
    return val, d_sp * ((ea + ec) * inv_s), d_sp * ((eb + ec) * inv_s)


def _ref_sampled_lovasz_hinge_with_grad(
    logits_flat: torch.Tensor,
    targets_flat: torch.Tensor,
    valid_flat: torch.Tensor | None,
    n_pts: int,
    *,
    error_ordered: bool = True,
    k_lov_cap: int = 0,
    lov_seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU forward symmetric Lovasz-Hinge + saved `(idx_sorted, dz_sorted)` for exact bwd replay."""
    n_frames, hw = logits_flat.shape
    dev = logits_flat.device
    k_total = min(int(n_pts), hw)
    cap = max(k_lov_cap, k_total)

    if k_total >= hw:
        idx = torch.arange(hw, device=dev, dtype=torch.long).unsqueeze(0).expand(n_frames, hw)
        z = logits_flat
        y = targets_flat
        v = valid_flat
    else:
        k_fg = max(1, k_total // 4)
        k_bg = max(1, k_total // 2)
        k_uni = max(0, k_total - k_fg - k_bg)
        gen: torch.Generator | None = None
        if lov_seed is not None:
            gen = torch.Generator(device=dev)
            gen.manual_seed(int(lov_seed) & 0x7FFFFFFFFFFFFFFF)
        with torch.no_grad():
            score = torch.rand(logits_flat.shape, dtype=logits_flat.dtype, device=dev, generator=gen)
            score.mul_(0.25)
            if error_ordered:
                score.addcmul_(1.0 - 2.0 * targets_flat, logits_flat)
            else:
                score.sub_(logits_flat.abs())
            score.add_(targets_flat, alpha=1e4)
            if valid_flat is not None:
                score.masked_fill_(valid_flat <= 0.5, -1e9)
            idx_fg = torch.topk(score, k=k_fg, dim=-1, largest=True, sorted=False).indices

            score.add_(targets_flat, alpha=-2e4)
            score.scatter_(1, idx_fg, -1e9)
            idx_bg = torch.topk(score, k=k_bg, dim=-1, largest=True, sorted=False).indices

            if k_uni > 0:
                score.scatter_(1, idx_bg, -1e9)
                idx_uni = torch.randint(0, hw, (n_frames, k_uni), device=dev, generator=gen)
                idx = torch.cat([idx_fg, idx_bg, idx_uni], dim=1)
                uni_fresh = (score.gather(1, idx_uni) > -5e8).to(dtype=torch.float32)
                if valid_flat is None:
                    v = torch.cat(
                        [torch.ones((n_frames, k_fg + k_bg), dtype=torch.float32, device=dev), uni_fresh],
                        dim=1,
                    )
                else:
                    v = valid_flat.gather(1, idx)
                    v = torch.cat([v[:, : k_fg + k_bg], v[:, k_fg + k_bg :] * uni_fresh], dim=1)
            else:
                idx = torch.cat([idx_fg, idx_bg], dim=1)
                v = None if valid_flat is None else valid_flat.gather(1, idx)
        z = logits_flat.gather(1, idx)
        y = targets_flat.gather(1, idx)

    signs = 2.0 * y - 1.0
    raw_err = 1.0 - z * signs
    if v is not None:
        v_ok = (v > 0.5) & torch.isfinite(z)
    else:
        v_ok = torch.isfinite(z)
    v_f = v_ok.to(dtype=torch.float32)
    errors = torch.where(v_ok, raw_err, torch.full_like(raw_err, -1.0e9))
    err_sorted, perm = torch.sort(errors, dim=-1, descending=True)
    v_sorted = v_f.gather(1, perm)
    y_sorted = y.gather(1, perm) * v_sorted
    y_neg_sorted = (1.0 - y.gather(1, perm)) * v_sorted
    idx_perm = idx.gather(1, perm)

    gts1 = y_sorted.sum(dim=-1, keepdim=True)
    gts2 = y_neg_sorted.sum(dim=-1, keepdim=True)
    c1 = torch.cumsum(y_sorted, dim=-1)
    nc1 = torch.cumsum(y_neg_sorted, dim=-1)
    j1 = 1.0 - (gts1 - c1) / (gts1 + nc1).clamp(min=1.0)
    jp1 = F.pad(j1[:, :-1], (1, 0), value=0.0)
    j2 = 1.0 - (gts2 - nc1) / (gts2 + c1).clamp(min=1.0)
    jp2 = F.pad(j2[:, :-1], (1, 0), value=0.0)
    g_sum = 0.5 * ((j1 - jp1) + (j2 - jp2))

    active = (v_sorted > 0.5) & (err_sorted > 0.0)
    f_lov = (torch.where(active, err_sorted, torch.zeros_like(err_sorted)) * g_sum).sum(dim=-1)
    dz_sorted_k = torch.where(active, -(2.0 * y_sorted - 1.0) * g_sum, torch.zeros_like(g_sum))
    idx_sorted_k = torch.where(v_sorted > 0.5, idx_perm, torch.full_like(idx_perm, -1)).to(torch.int32)

    if cap > idx_sorted_k.shape[1]:
        pad_w = cap - idx_sorted_k.shape[1]
        idx_sorted = F.pad(idx_sorted_k, (0, pad_w), value=-1).contiguous()
        dz_sorted = F.pad(dz_sorted_k, (0, pad_w), value=0.0).contiguous()
    else:
        idx_sorted = idx_sorted_k.contiguous()
        dz_sorted = dz_sorted_k.contiguous()
    return f_lov, idx_sorted, dz_sorted


def _ref_focal_tversky(
    tp: torch.Tensor,
    fp: torch.Tensor,
    fn: torch.Tensor,
    tv_a: float | torch.Tensor,
    tv_b: float | torch.Tensor,
    d_eps: float | torch.Tensor,
    tv_g: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num = tp + d_eps
    den = tp + tv_a * fp + tv_b * fn + d_eps
    ell_raw = 1.0 - num / den
    if isinstance(tv_g, torch.Tensor):
        ell = ell_raw.clamp(min=0.0)
        ell_lt = ell + 1.0e-6
        val_lt = torch.where(ell > 0.0, torch.exp(tv_g * torch.log(ell_lt)) - torch.exp(tv_g * math.log(1.0e-6)), torch.zeros_like(ell))
        mult_lt = torch.where(ell > 0.0, tv_g * torch.exp((tv_g - 1.0) * torch.log(ell_lt)), torch.zeros_like(ell))
        ell_ge = ell.clamp(min=1.0e-30)
        val_ge = torch.where(ell > 0.0, torch.exp(tv_g * torch.log(ell_ge)), torch.zeros_like(ell))
        mult_ge = torch.where(ell > 0.0, tv_g * torch.exp((tv_g - 1.0) * torch.log(ell_ge)), torch.zeros_like(ell))
        val = torch.where(tv_g == 1.0, ell_raw, torch.where(tv_g < 1.0, val_lt, val_ge))
        mult = torch.where(tv_g == 1.0, torch.ones_like(ell_raw), torch.where(tv_g < 1.0, mult_lt, mult_ge))
        return val, mult, num, den
    if tv_g == 1.0:
        return ell_raw, torch.ones_like(ell_raw), num, den
    ell = ell_raw.clamp(min=0.0)
    if tv_g < 1.0:
        ell_s = ell + 1.0e-6
        val = torch.where(ell > 0.0, torch.exp(tv_g * torch.log(ell_s)) - (1.0e-6 ** tv_g), torch.zeros_like(ell))
        mult = torch.where(ell > 0.0, tv_g * torch.exp((tv_g - 1.0) * torch.log(ell_s)), torch.zeros_like(ell))
    else:
        ell_s = ell.clamp(min=1.0e-30)
        val = torch.where(ell > 0.0, torch.exp(tv_g * torch.log(ell_s)), torch.zeros_like(ell))
        mult = torch.where(ell > 0.0, tv_g * torch.exp((tv_g - 1.0) * torch.log(ell_s)), torch.zeros_like(ell))
    return val, mult, num, den


def _sync_denoms3_if_needed(
    vis_raw: torch.Tensor,
    fw_raw: torch.Tensor,
    occ_raw: torch.Tensor,
    *,
    sync_ddp_denoms: bool,
    ddp_group_name: str = "",
    ddp_denoms_override: torch.Tensor | None = None,
    ddp_world_size_override: int = 0,
) -> tuple[torch.Tensor, float, bool]:
    """Return `(synced_denoms3 [3] fp32, inv_ws, use_synced)` using a single detached `all_reduce(SUM)`."""
    dev = vis_raw.device
    if ddp_denoms_override is not None and ddp_world_size_override > 0:
        return ddp_denoms_override.detach().to(device=dev, dtype=torch.float32).contiguous(), 1.0 / float(ddp_world_size_override), True
    if sync_ddp_denoms and dist.is_available() and dist.is_initialized():
        grp = _resolve_ddp_group(ddp_group_name)
        ws = dist.get_world_size(grp)
        if ws > 1:
            d3 = torch.stack([vis_raw.detach().float(), fw_raw.detach().float(), occ_raw.detach().float()], dim=0).contiguous()
            dist.all_reduce(d3, op=dist.ReduceOp.SUM, group=grp)
            return d3, 1.0 / float(ws), True
    return torch.zeros((3,), dtype=torch.float32, device=dev), 1.0, False


def _ref_g20d_pixel_core_fwd(
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    ign_sub: torch.Tensor,
    has_ign: bool,
    occ_sub: torch.Tensor,
    has_occ: bool,
    dist_sub: torch.Tensor,
    has_dist: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    has_gv_ov: bool,
    scale_w_ov: torch.Tensor,
    has_sw_ov: bool,
    ohem_w_buf: torch.Tensor,
    ohem_top_frac_buf: torch.Tensor,
    pos_w_buf: torch.Tensor,
    bd_w_buf: torch.Tensor,
    ls_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor,
    tv_beta_buf: torch.Tensor,
    tv_gamma_buf: torch.Tensor,
    bd_tv_alpha_buf: torch.Tensor,
    bd_tv_beta_buf: torch.Tensor,
    bd_tv_gamma_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor,
    emp_margin_buf: torch.Tensor,
    emp_tau_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor,
    scale_ref_buf: torch.Tensor,
    scale_min_buf: torch.Tensor,
    scale_max_buf: torch.Tensor,
    dist_margin_buf: torch.Tensor,
    dist_gamma_buf: torch.Tensor,
    dist_min_px_buf: torch.Tensor,
    dist_topk_k_buf: torch.Tensor,
    dist_topk_blend_buf: torch.Tensor,
    occ_pw_buf: torch.Tensor,
    occ_fg_pos_buf: torch.Tensor,
    occ_fg_neg_buf: torch.Tensor,
    occ_ia_alpha_buf: torch.Tensor,
    occ_ia_min_buf: torch.Tensor,
    occ_vfl_floor_buf: torch.Tensor,
    occ_vfl_alpha_buf: torch.Tensor,
    occ_iou_eps_buf: torch.Tensor,
    asl_alpha_buf: torch.Tensor,
    asl_gp_buf: torch.Tensor,
    asl_gn_buf: torch.Tensor,
    asl_m_buf: torch.Tensor,
    asl_eps1_buf: torch.Tensor,
    ohem_min_pixels: int,
    boundary_radius: int,
    empty_topk_pixels: int,
    lovasz_num_points: int,
    dist_guard_radius: int,
    lovasz_error_ordered: bool,
    do_ohem: bool,
    ohem_visible_only: bool,
    enable_boundary: bool,
    use_ohem_ls: bool,
    do_tversky: bool,
    do_bd_tversky: bool,
    do_empty: bool,
    do_joint_empty: bool,
    use_emp_softcap: bool,
    do_lovasz: bool,
    do_dist: bool,
    do_dist_topk: bool,
    do_occ: bool,
    do_occ_focal: bool,
    occ_mode_id: int,
    occ_guard_has_vp: bool,
    do_asl: bool,
    asl_visible_only: bool,
    asl_use_boundary_weight: bool,
    sync_ddp_denoms: bool,
    ddp_group_name: str,
    is_soft_targets: bool,
    lightweight: bool,
    *,
    causal_frontier_ramp: bool = False,
    occ_void_absent_guard: bool = False,
    ddp_denoms_override: torch.Tensor | None = None,
    ddp_world_size_override: int = 0,
    k_lov_cap: int = 0,
    lov_seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, t_sub, _, h, w = logits_sub.shape
    dev = logits_sub.device
    if t_sub == 0:
        z_zero = torch.zeros((), dtype=torch.float32, device=dev)
        d3, inv_ws, use_synced = _sync_denoms3_if_needed(
            z_zero, z_zero, z_zero,
            sync_ddp_denoms=sync_ddp_denoms,
            ddp_group_name=ddp_group_name,
            ddp_denoms_override=ddp_denoms_override,
            ddp_world_size_override=ddp_world_size_override,
        )
        synced_pack = (
            torch.stack([d3[0], d3[1], d3[2], torch.full((), inv_ws, dtype=torch.float32, device=dev)], dim=0)
            if use_synced
            else torch.zeros((4,), dtype=torch.float32, device=dev)
        )
        return (
            torch.zeros((9,), dtype=torch.float32, device=dev),
            torch.zeros((bsz, 0), dtype=torch.float32, device=dev),
            torch.ones((bsz, 0), dtype=torch.float32, device=dev),
            synced_pack,
            torch.zeros((1, 1), dtype=torch.int32, device=dev),
            torch.zeros((1, 1), dtype=torch.float32, device=dev),
        )
    logits_raw = logits_sub.float()
    targets_raw = targets_sub.float()
    hw = h * w
    n_frames = bsz * t_sub
    sw_raw = sw.detach().float()
    sw_s = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw))
    vf_raw = vf_sub.detach().float()
    vf_s = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))
    vf_active = (vf_s > 0.0) & (sw_s.view(bsz, 1) > 0.0)

    if has_ign:
        ign_raw = ign_sub.float()
        ign_f = torch.where(torch.isfinite(ign_raw), ign_raw.clamp(0.0, 1.0), torch.ones_like(ign_raw))
        pv = (1.0 - ign_f) * vf_s.view(bsz, t_sub, 1, 1, 1)
        pix_active = (pv > 0.0) & vf_active.view(bsz, t_sub, 1, 1, 1)
        logits_f = torch.where(pix_active, logits_raw, torch.zeros_like(logits_raw))
        targets_f = torch.where(pix_active, targets_raw, torch.zeros_like(targets_raw))
        valid_count = pv.sum(dim=(2, 3, 4))
        has_vp = (valid_count > 0.0).float() * vf_s
        has_no_void = (valid_count >= (float(hw) - 0.5) * vf_s).float() * vf_s
        fg_area = torch.where(pix_active, targets_f * pv, torch.zeros_like(targets_f)).sum(dim=(2, 3, 4))
    else:
        ign_f = None
        pv = None
        pix_active = vf_active.view(bsz, t_sub, 1, 1, 1).expand_as(logits_raw)
        logits_f = torch.where(pix_active, logits_raw, torch.zeros_like(logits_raw))
        targets_f = torch.where(pix_active, targets_raw, torch.zeros_like(targets_raw))
        valid_count = torch.full((bsz, t_sub), float(hw), dtype=torch.float32, device=dev)
        has_vp = vf_s
        has_no_void = vf_s
        fg_area = targets_f.sum(dim=(2, 3, 4))

    gt_vis = gt_vis_ov.reshape(bsz, t_sub).float() if has_gv_ov else (fg_area > 0.5).float()
    if has_sw_ov:
        scale_w = scale_w_ov.reshape(bsz, t_sub).float()
    else:
        sb = scale_beta_buf.detach().float()
        s_min = scale_min_buf.detach().float()
        s_ref = scale_ref_buf.detach().float()
        s_max = scale_max_buf.detach().float()
        af = torch.maximum(fg_area / valid_count.clamp(min=1.0), s_min)
        sw_raw_c = torch.minimum(torch.maximum((s_ref / af).pow(sb), torch.ones_like(af)), s_max)
        scale_w = torch.where(sb > 0.0, sw_raw_c, torch.ones((bsz, t_sub), dtype=torch.float32, device=dev))

    fw = has_vp * sw_s.view(bsz, 1)
    fw_no_void = has_no_void * sw_s.view(bsz, 1)
    if causal_frontier_ramp and t_sub > 1:
        ramp_t = (
            0.55 + 0.90 * torch.arange(t_sub, device=dev, dtype=torch.float32) / float(t_sub - 1)
        ).view(1, t_sub)
        fw = fw * ramp_t
        fw_no_void = fw_no_void * ramp_t
        fw_occ_vis = fw if occ_guard_has_vp else (vf_s * sw_s.view(bsz, 1) * ramp_t)
    else:
        fw_occ_vis = fw if occ_guard_has_vp else (vf_s * sw_s.view(bsz, 1))
    vis_fw = fw * gt_vis * scale_w
    fw_abs = fw_no_void if occ_void_absent_guard else fw
    emp_fw = fw_abs * (1.0 - gt_vis)
    fw_occ_raw = torch.where(gt_vis > 0.5, fw_occ_vis, fw_abs) if occ_void_absent_guard else fw_occ_vis
    fw_occ = fw_occ_raw if (do_occ and has_occ) else torch.zeros_like(fw)

    d3, inv_ws, use_synced = _sync_denoms3_if_needed(
        vis_fw.sum(), fw.sum(), fw_occ.sum(),
        sync_ddp_denoms=sync_ddp_denoms,
        ddp_group_name=ddp_group_name,
        ddp_denoms_override=ddp_denoms_override,
        ddp_world_size_override=ddp_world_size_override,
    )
    if use_synced:
        vis_fw_sum = d3[0].clamp(min=1.0) * inv_ws
        any_vis = (d3[0] > 0.0).float()
        fw_sum = d3[1].clamp(min=1.0) * inv_ws
        any_valid = (d3[1] > 0.0).float()
        fw_occ_sum = d3[2].clamp(min=1.0) * inv_ws
        any_occ = (d3[2] > 0.0).float()
        any_emp = (emp_fw.sum() > 0.0).float() * any_valid
        synced_pack = torch.stack([d3[0], d3[1], d3[2], torch.full((), inv_ws, dtype=torch.float32, device=dev)], dim=0)
    else:
        fw_raw = fw.sum()
        fw_sum = fw_raw.clamp(min=1.0)
        any_valid = (fw_raw > 0.0).float()
        vis_raw = vis_fw.sum()
        vis_fw_sum = vis_raw.clamp(min=1.0)
        any_vis = (vis_raw > 0.0).float()
        any_emp = (emp_fw.sum() > 0.0).float()
        occ_raw = fw_occ.sum()
        fw_occ_sum = occ_raw.clamp(min=1.0)
        any_occ = (occ_raw > 0.0).float()
        synced_pack = torch.zeros((4,), dtype=torch.float32, device=dev)

    zero = logits_f.reshape(-1)[:0].sum()
    ohem_w_f = ohem_w_buf.detach().float()
    ohem_active = do_ohem
    bd_w_f = torch.zeros((), dtype=torch.float32, device=dev) if lightweight else bd_w_buf.detach().float().clamp(min=0.0)
    need_ohem_band = (
        (not lightweight) and ohem_active and enable_boundary
        and min(h, w) >= max(32, 2 * boundary_radius + 1)
    )
    need_asl_band = (
        (not lightweight) and do_asl and asl_use_boundary_weight and enable_boundary
        and min(h, w) >= max(32, 2 * boundary_radius + 1)
    )
    need_bd_tv = (not lightweight) and do_bd_tversky and min(h, w) >= (2 * boundary_radius + 1)
    band: torch.Tensor | None = None
    if need_ohem_band or need_asl_band or need_bd_tv:
        t_bin = (targets_f > 0.0).float() if is_soft_targets else targets_f
        band = _morphological_boundary_band(t_bin.reshape(n_frames, 1, h, w), radius=boundary_radius).reshape(
            bsz, t_sub, 1, h, w
        )

    vis_act = (vis_fw > 0.0).view(bsz, t_sub, 1, 1, 1) & pix_active
    emp_act = (emp_fw > 0.0).view(bsz, t_sub, 1, 1, 1) & pix_active

    if ohem_active:
        ohem_act = vis_act if ohem_visible_only else pix_active
        logits_ohem = torch.where(ohem_act, logits_f, torch.zeros_like(logits_f))
        targets_ohem = torch.where(ohem_act, targets_f, torch.zeros_like(targets_f))
        if use_ohem_ls and (not is_soft_targets):
            eps_ls_t = ls_buf.detach().float()
            t_bce = torch.where(
                (eps_ls_t > 0.0) & (gt_vis.view(bsz, t_sub, 1, 1, 1) > 0.5),
                targets_ohem * (1.0 - eps_ls_t) + 0.5 * eps_ls_t,
                targets_ohem,
            )
        else:
            t_bce = targets_ohem
        bce_raw = F.binary_cross_entropy_with_logits(logits_ohem, t_bce, reduction="none", pos_weight=pos_w_buf.float())
        if need_ohem_band and band is not None:
            b_mult = 1.0 + bd_w_f * band
            pix_w = b_mult if pv is None else (pv * b_mult)
        else:
            pix_w = pv
        if lightweight:
            if pix_w is None:
                f_ohem = bce_raw.mean(dim=(2, 3, 4))
            else:
                f_ohem = (bce_raw * pix_w).sum(dim=(2, 3, 4)) / pix_w.sum(dim=(2, 3, 4)).clamp(min=1.0)
        else:
            frac = float(ohem_top_frac_buf.item())
            k_ohem = min(hw, max(ohem_min_pixels, int(round(hw * frac))))
            if k_ohem >= hw or frac >= 1.0:
                if pix_w is None:
                    f_ohem = bce_raw.mean(dim=(2, 3, 4))
                else:
                    f_ohem = (bce_raw * pix_w).sum(dim=(2, 3, 4)) / pix_w.sum(dim=(2, 3, 4)).clamp(min=1.0)
            else:
                bce_flat = bce_raw.reshape(n_frames, hw)
                if pix_w is None:
                    idx = torch.topk(bce_flat, k=k_ohem, dim=-1, largest=True, sorted=False).indices
                    f_ohem = bce_flat.gather(1, idx).mean(dim=1).reshape(bsz, t_sub)
                else:
                    pw_flat = pix_w.reshape(n_frames, hw)
                    sc = bce_flat * pw_flat
                    if pv is not None:
                        sc = sc.masked_fill(pv.reshape(n_frames, hw) <= 0.5, -1.0)
                    idx = torch.topk(sc, k=k_ohem, dim=-1, largest=True, sorted=False).indices
                    sel_b = bce_flat.gather(1, idx)
                    sel_w = pw_flat.gather(1, idx)
                    f_ohem = ((sel_b * sel_w).sum(dim=1) / sel_w.sum(dim=1).clamp(min=1.0)).reshape(bsz, t_sub)
        if ohem_visible_only:
            l_ohem = torch.where(any_vis > 0.0, torch.where(vis_fw > 0.0, f_ohem * vis_fw, torch.zeros_like(f_ohem)).sum() / vis_fw_sum, zero)
        else:
            l_ohem = torch.where(any_valid > 0.0, torch.where(fw > 0.0, f_ohem * fw, torch.zeros_like(f_ohem)).sum() / fw_sum, zero)
        l_ohem = torch.where(ohem_w_f > 0.0, l_ohem, zero)
    else:
        l_ohem = zero

    if (not lightweight) and do_lovasz:
        t_lov = (targets_f > 0.0).float() if is_soft_targets else (targets_f > 0.5).float()
        pv_lov = None if pv is None else pv.reshape(n_frames, hw)
        f_lov_1d, lov_idx_sorted, lov_dz_sorted = _ref_sampled_lovasz_hinge_with_grad(
            torch.where(vis_act, logits_f, torch.zeros_like(logits_f)).reshape(n_frames, hw),
            torch.where(vis_act, t_lov, torch.zeros_like(t_lov)).reshape(n_frames, hw),
            pv_lov,
            n_pts=lovasz_num_points,
            error_ordered=lovasz_error_ordered,
            k_lov_cap=k_lov_cap,
            lov_seed=lov_seed,
        )
        f_lov = f_lov_1d.reshape(bsz, t_sub)
        l_lov = torch.where(any_vis > 0.0, torch.where(vis_fw > 0.0, f_lov * vis_fw, torch.zeros_like(f_lov)).sum() / vis_fw_sum, zero)
    else:
        l_lov = zero
        lov_idx_sorted = torch.full((n_frames, k_lov_cap), -1, dtype=torch.int32, device=dev) if k_lov_cap > 0 else torch.zeros((1, 1), dtype=torch.int32, device=dev)
        lov_dz_sorted = torch.zeros((n_frames, k_lov_cap), dtype=torch.float32, device=dev) if k_lov_cap > 0 else torch.zeros((1, 1), dtype=torch.float32, device=dev)

    need_tp = do_tversky or (do_occ and has_occ and occ_mode_id != 0)
    probs_v = torch.where(vis_act, torch.sigmoid(torch.where(vis_act, logits_f, torch.zeros_like(logits_f))), torch.zeros_like(logits_f)) if (need_tp or need_bd_tv) else None
    t_v = torch.where(vis_act, targets_f, torch.zeros_like(targets_f)) if (need_tp or need_bd_tv) else None
    if need_tp:
        assert probs_v is not None and t_v is not None
        if pv is None:
            tp = (probs_v * t_v).sum(dim=(2, 3, 4))
            fp = (probs_v * (1.0 - t_v)).sum(dim=(2, 3, 4))
            fn = ((1.0 - probs_v) * t_v).sum(dim=(2, 3, 4))
        else:
            pm = probs_v * pv
            tm = t_v * pv
            tp = (pm * tm).sum(dim=(2, 3, 4))
            fp = (pm * (1.0 - t_v)).sum(dim=(2, 3, 4))
            fn = ((1.0 - probs_v) * tm).sum(dim=(2, 3, 4))
    else:
        tp = fp = fn = torch.zeros((bsz, t_sub), dtype=torch.float32, device=dev)

    if do_tversky:
        f_tv, _, _, _ = _ref_focal_tversky(
            tp, fp, fn, tv_alpha_buf.detach().float(), tv_beta_buf.detach().float(),
            dice_eps_buf.detach().float(), tv_gamma_buf.detach().float(),
        )
        l_tv = torch.where(any_vis > 0.0, torch.where(vis_fw > 0.0, f_tv * vis_fw, torch.zeros_like(f_tv)).sum() / vis_fw_sum, zero)
    else:
        l_tv = zero

    if need_bd_tv and band is not None:
        assert probs_v is not None and t_v is not None
        bw_t = band if pv is None else (band * pv)
        pb = probs_v * bw_t
        tb = t_v * bw_t
        tp_b = (pb * t_v).sum(dim=(2, 3, 4))
        fp_b = (pb * (1.0 - t_v)).sum(dim=(2, 3, 4))
        fn_b = ((1.0 - probs_v) * tb).sum(dim=(2, 3, 4))
        f_btv, _, _, _ = _ref_focal_tversky(
            tp_b, fp_b, fn_b, bd_tv_alpha_buf.detach().float(), bd_tv_beta_buf.detach().float(),
            dice_eps_buf.detach().float(), bd_tv_gamma_buf.detach().float(),
        )
        l_bdtv = torch.where(any_vis > 0.0, torch.where(vis_fw > 0.0, f_btv * vis_fw, torch.zeros_like(f_btv)).sum() / vis_fw_sum, zero)
    else:
        l_bdtv = zero

    do_jemp_eff = do_joint_empty and has_occ
    if do_empty or do_jemp_eff:
        k_emp = min(max(1, empty_topk_pixels), hw)
        emp_m = emp_margin_buf.detach().float()
        emp_tau: float | torch.Tensor = emp_tau_buf.detach().float() if use_emp_softcap else 0.0
        logits_e = torch.where(emp_act, logits_f, torch.zeros_like(logits_f))
        if pv is None:
            top_z = logits_e.reshape(n_frames, hw) if k_emp >= hw else torch.topk(
                logits_e.reshape(n_frames, hw), k=k_emp, dim=-1, largest=True, sorted=False
            ).values
            top_v = None
        else:
            ml = logits_e.masked_fill(pv <= 0.5, -1.0e4)
            if k_emp >= hw:
                top_z = ml.reshape(n_frames, hw)
                top_v = pv.reshape(n_frames, hw)
            else:
                tr = torch.topk(ml.reshape(n_frames, hw), k=k_emp, dim=-1, largest=True, sorted=False)
                top_z = tr.values
                top_v = pv.reshape(n_frames, hw).gather(1, tr.indices)
        if do_empty:
            sp_e = _ref_softcap_sp_val(top_z + emp_m, emp_tau)
            f_emp = sp_e.mean(dim=-1).reshape(bsz, t_sub)
            l_emp = torch.where(any_emp > 0.0, torch.where(emp_fw > 0.0, f_emp * emp_fw, torch.zeros_like(f_emp)).sum() / fw_sum, zero)
        else:
            l_emp = zero
        if do_jemp_eff:
            occ_j = torch.where(
                emp_fw.reshape(n_frames, 1) > 0.0,
                occ_sub.float().reshape(n_frames, 1),
                torch.zeros((n_frames, 1), dtype=torch.float32, device=dev),
            )
            sp_j, _, _ = _ref_joint_empty_val_and_grad(top_z, occ_j, emp_m, emp_tau)
            if top_v is not None:
                sp_j = torch.where(top_v > 0.5, sp_j, torch.zeros_like(sp_j))
            f_jemp = sp_j.mean(dim=-1).reshape(bsz, t_sub)
            l_jemp = torch.where(any_emp > 0.0, torch.where(emp_fw > 0.0, f_jemp * emp_fw, torch.zeros_like(f_jemp)).sum() / fw_sum, zero)
        else:
            l_jemp = zero
    else:
        l_emp = zero
        l_jemp = zero

    if do_dist and has_dist:
        dist_clean_in = torch.where(pix_active, dist_sub.float(), torch.zeros_like(logits_f))
        l_dist_raw = compute_distractor_v2_loss(
            logits_f, targets_f, dist_clean_in,
            valid_frame_mask=vf_s, ignore_pixel_mask=ign_f if has_ign else None,
            sample_weights=sw_s, margin=dist_margin_buf, gamma=dist_gamma_buf,
            guard_radius=dist_guard_radius, min_pixels=dist_min_px_buf,
            topk_pixels=dist_topk_k_buf if do_dist_topk else 0,
            topk_blend=dist_topk_blend_buf, slice_prop=False,
        )
        if use_synced:
            loc_fw_sum = fw.sum().clamp(min=1.0)
            l_dist = torch.where(any_valid > 0.0, l_dist_raw * (loc_fw_sum / fw_sum), zero)
        else:
            l_dist = l_dist_raw
    else:
        l_dist = zero

    if do_occ and has_occ:
        occ_f = torch.where(fw_occ > 0.0, occ_sub.reshape(bsz, t_sub).float(), torch.zeros((bsz, t_sub), dtype=torch.float32, device=dev))
        iou_eps = occ_iou_eps_buf.detach().float()
        iou_f = (tp.detach() / (tp.detach() + fp.detach() + fn.detach() + iou_eps)).clamp(0.0, 1.0) if occ_mode_id != 0 else gt_vis
        occ_v, _ = _ref_occ_val_and_grad(
            occ_f, gt_vis, iou_f,
            occ_pw_buf, occ_fg_pos_buf, occ_fg_neg_buf,
            occ_ia_alpha_buf, occ_ia_min_buf,
            occ_vfl_floor_buf, occ_vfl_alpha_buf,
            occ_mode_id, do_occ_focal,
        )
        l_occ = torch.where(any_occ > 0.0, torch.where(fw_occ > 0.0, occ_v * fw_occ, torch.zeros_like(occ_v)).sum() / fw_occ_sum, zero)
    else:
        l_occ = zero

    if do_asl:
        asl_act = vis_act if asl_visible_only else pix_active
        logits_asl = torch.where(asl_act, logits_f, torch.zeros_like(logits_f))
        targets_asl = torch.where(asl_act, targets_f, torch.zeros_like(targets_f))
        asl_v, _ = _ref_asl_val_and_grad(
            logits_asl, targets_asl,
            asl_alpha_buf.detach().float(), asl_gp_buf.detach().float(), asl_gn_buf.detach().float(),
            asl_m_buf.detach().float(), asl_eps1_buf.detach().float(),
        )
        if need_asl_band and band is not None:
            pw_asl = (1.0 + bd_w_f * band) if pv is None else (pv * (1.0 + bd_w_f * band))
        else:
            pw_asl = pv
        if pw_asl is None:
            f_asl = asl_v.mean(dim=(2, 3, 4))
        else:
            f_asl = (asl_v * pw_asl).sum(dim=(2, 3, 4)) / pw_asl.sum(dim=(2, 3, 4)).clamp(min=1.0)
        if asl_visible_only:
            l_asl = torch.where(any_vis > 0.0, torch.where(vis_fw > 0.0, f_asl * vis_fw, torch.zeros_like(f_asl)).sum() / vis_fw_sum, zero)
        else:
            l_asl = torch.where(any_valid > 0.0, torch.where(fw > 0.0, f_asl * fw, torch.zeros_like(f_asl)).sum() / fw_sum, zero)
    else:
        l_asl = zero

    losses9 = torch.stack([l_ohem, l_lov, l_tv, l_bdtv, l_emp, l_jemp, l_dist, l_occ, l_asl], dim=0).contiguous()
    return (
        losses9,
        gt_vis.detach().clone(memory_format=torch.contiguous_format),
        scale_w.detach().clone(memory_format=torch.contiguous_format),
        synced_pack,
        lov_idx_sorted,
        lov_dz_sorted,
    )


def _ref_g20d_pixel_core_bwd(
    grad_losses9: torch.Tensor,
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    ign_sub: torch.Tensor,
    has_ign: bool,
    occ_sub: torch.Tensor,
    has_occ: bool,
    dist_sub: torch.Tensor,
    has_dist: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    has_gv_ov: bool,
    scale_w_ov: torch.Tensor,
    has_sw_ov: bool,
    synced_pack: torch.Tensor,
    ohem_w_buf: torch.Tensor,
    ohem_top_frac_buf: torch.Tensor,
    pos_w_buf: torch.Tensor,
    bd_w_buf: torch.Tensor,
    ls_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor,
    tv_beta_buf: torch.Tensor,
    tv_gamma_buf: torch.Tensor,
    bd_tv_alpha_buf: torch.Tensor,
    bd_tv_beta_buf: torch.Tensor,
    bd_tv_gamma_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor,
    emp_margin_buf: torch.Tensor,
    emp_tau_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor,
    scale_ref_buf: torch.Tensor,
    scale_min_buf: torch.Tensor,
    scale_max_buf: torch.Tensor,
    dist_margin_buf: torch.Tensor,
    dist_gamma_buf: torch.Tensor,
    dist_min_px_buf: torch.Tensor,
    dist_topk_k_buf: torch.Tensor,
    dist_topk_blend_buf: torch.Tensor,
    occ_pw_buf: torch.Tensor,
    occ_fg_pos_buf: torch.Tensor,
    occ_fg_neg_buf: torch.Tensor,
    occ_ia_alpha_buf: torch.Tensor,
    occ_ia_min_buf: torch.Tensor,
    occ_vfl_floor_buf: torch.Tensor,
    occ_vfl_alpha_buf: torch.Tensor,
    occ_iou_eps_buf: torch.Tensor,
    asl_alpha_buf: torch.Tensor,
    asl_gp_buf: torch.Tensor,
    asl_gn_buf: torch.Tensor,
    asl_m_buf: torch.Tensor,
    asl_eps1_buf: torch.Tensor,
    ohem_min_pixels: int,
    boundary_radius: int,
    empty_topk_pixels: int,
    lovasz_num_points: int,
    dist_guard_radius: int,
    lovasz_error_ordered: bool,
    do_ohem: bool,
    ohem_visible_only: bool,
    enable_boundary: bool,
    use_ohem_ls: bool,
    do_tversky: bool,
    do_bd_tversky: bool,
    do_empty: bool,
    do_joint_empty: bool,
    use_emp_softcap: bool,
    do_lovasz: bool,
    do_dist: bool,
    do_dist_topk: bool,
    do_occ: bool,
    do_occ_focal: bool,
    occ_mode_id: int,
    occ_guard_has_vp: bool,
    do_asl: bool,
    asl_visible_only: bool,
    asl_use_boundary_weight: bool,
    is_soft_targets: bool,
    lightweight: bool,
    *,
    causal_frontier_ramp: bool = False,
    occ_void_absent_guard: bool = False,
    lov_idx_sorted: torch.Tensor | None = None,
    lov_dz_sorted: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-tensor analytical CPU/fallback backward for Gen 20D `L0–L4`."""
    bsz, t_sub, _, h, w = logits_sub.shape
    dev = logits_sub.device
    if bsz * t_sub == 0:
        return (
            torch.zeros(logits_sub.shape, dtype=logits_sub.dtype, device=dev),
            torch.zeros(occ_sub.shape, dtype=occ_sub.dtype, device=dev),
        )

    logits_raw = logits_sub.detach().float()
    targets_raw = targets_sub.detach().float()
    g9 = grad_losses9.detach().float()
    hw = h * w
    n_frames = bsz * t_sub
    sw_raw = sw.detach().float()
    sw_s = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw))
    vf_raw = vf_sub.detach().float()
    vf_s = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))
    vf_active = (vf_s > 0.0) & (sw_s.view(bsz, 1) > 0.0)

    if has_ign:
        ign_raw = ign_sub.detach().float()
        ign_f = torch.where(torch.isfinite(ign_raw), ign_raw.clamp(0.0, 1.0), torch.ones_like(ign_raw))
        v_pix = 1.0 - ign_f
        pv: torch.Tensor | None = v_pix * vf_s.view(bsz, t_sub, 1, 1, 1)
        pix_active = (pv > 0.0) & vf_active.view(bsz, t_sub, 1, 1, 1)
        logits_f = torch.where(pix_active, logits_raw, torch.zeros_like(logits_raw))
        targets_f = torch.where(pix_active, targets_raw, torch.zeros_like(targets_raw))
        valid_count = pv.sum(dim=(2, 3, 4))
        has_vp = (valid_count > 0.0).float() * vf_s
        has_no_void = (valid_count >= (float(hw) - 0.5) * vf_s).float() * vf_s
        fg_area = torch.where(pix_active, targets_f * pv, torch.zeros_like(targets_f)).sum(dim=(2, 3, 4))
    else:
        v_pix = None
        pv = None
        pix_active = vf_active.view(bsz, t_sub, 1, 1, 1).expand_as(logits_raw)
        logits_f = torch.where(pix_active, logits_raw, torch.zeros_like(logits_raw))
        targets_f = torch.where(pix_active, targets_raw, torch.zeros_like(targets_raw))
        valid_count = torch.full((bsz, t_sub), float(hw), dtype=torch.float32, device=dev)
        has_vp = vf_s
        has_no_void = vf_s
        fg_area = targets_f.sum(dim=(2, 3, 4))

    gt_vis = gt_vis_ov.reshape(bsz, t_sub).float() if has_gv_ov else (fg_area > 0.5).float()
    if has_sw_ov:
        scale_w = scale_w_ov.reshape(bsz, t_sub).float()
    else:
        sb = scale_beta_buf.detach().float()
        s_min = scale_min_buf.detach().float()
        s_ref = scale_ref_buf.detach().float()
        s_max = scale_max_buf.detach().float()
        af = torch.maximum(fg_area / valid_count.clamp(min=1.0), s_min)
        sw_raw_c = torch.minimum(torch.maximum((s_ref / af).pow(sb), torch.ones_like(af)), s_max)
        scale_w = torch.where(sb > 0.0, sw_raw_c, torch.ones((bsz, t_sub), dtype=torch.float32, device=dev))

    fw = has_vp * sw_s.view(bsz, 1)
    fw_no_void = has_no_void * sw_s.view(bsz, 1)
    if causal_frontier_ramp and t_sub > 1:
        ramp_t = (
            0.55 + 0.90 * torch.arange(t_sub, device=dev, dtype=torch.float32) / float(t_sub - 1)
        ).view(1, t_sub)
        fw = fw * ramp_t
        fw_no_void = fw_no_void * ramp_t
        fw_occ_vis = fw if occ_guard_has_vp else (vf_s * sw_s.view(bsz, 1) * ramp_t)
    else:
        fw_occ_vis = fw if occ_guard_has_vp else (vf_s * sw_s.view(bsz, 1))
    vis_fw = fw * gt_vis * scale_w
    fw_abs = fw_no_void if occ_void_absent_guard else fw
    emp_fw = fw_abs * (1.0 - gt_vis)
    fw_occ_raw = torch.where(gt_vis > 0.5, fw_occ_vis, fw_abs) if occ_void_absent_guard else fw_occ_vis
    fw_occ = fw_occ_raw if (do_occ and has_occ) else torch.zeros_like(fw)

    fw_raw_l = fw.sum()
    vis_raw_l = vis_fw.sum()
    emp_raw_l = emp_fw.sum()
    occ_raw_l = fw_occ.sum()
    if synced_pack.numel() >= 4:
        inv_ws_t = synced_pack[3]
        use_sync_t = inv_ws_t > 0.0
        vis_fw_sum = torch.where(use_sync_t, synced_pack[0].clamp(min=1.0) * inv_ws_t, vis_raw_l.clamp(min=1.0))
        any_vis = torch.where(use_sync_t, (synced_pack[0] > 0.0).float(), (vis_raw_l > 0.0).float())
        fw_sum = torch.where(use_sync_t, synced_pack[1].clamp(min=1.0) * inv_ws_t, fw_raw_l.clamp(min=1.0))
        any_valid = torch.where(use_sync_t, (synced_pack[1] > 0.0).float(), (fw_raw_l > 0.0).float())
        fw_occ_sum = torch.where(use_sync_t, synced_pack[2].clamp(min=1.0) * inv_ws_t, occ_raw_l.clamp(min=1.0))
        any_occ = torch.where(use_sync_t, (synced_pack[2] > 0.0).float(), (occ_raw_l > 0.0).float())
        any_emp = torch.where(use_sync_t, (emp_raw_l > 0.0).float() * (synced_pack[1] > 0.0).float(), (emp_raw_l > 0.0).float())
    else:
        fw_sum = fw_raw_l.clamp(min=1.0)
        any_valid = (fw_raw_l > 0.0).float()
        vis_fw_sum = vis_raw_l.clamp(min=1.0)
        any_vis = (vis_raw_l > 0.0).float()
        any_emp = (emp_raw_l > 0.0).float()
        fw_occ_sum = occ_raw_l.clamp(min=1.0)
        any_occ = (occ_raw_l > 0.0).float()

    ohem_w_f = ohem_w_buf.detach().float()
    ohem_active = do_ohem
    bd_w_f = torch.zeros((), dtype=torch.float32, device=dev) if lightweight else bd_w_buf.detach().float().clamp(min=0.0)
    need_ohem_band = (
        (not lightweight) and ohem_active and enable_boundary
        and min(h, w) >= max(32, 2 * boundary_radius + 1)
    )
    need_asl_band = (
        (not lightweight) and do_asl and asl_use_boundary_weight and enable_boundary
        and min(h, w) >= max(32, 2 * boundary_radius + 1)
    )
    need_bd_tv = (not lightweight) and do_bd_tversky and min(h, w) >= (2 * boundary_radius + 1)
    band: torch.Tensor | None = None
    if need_ohem_band or need_asl_band or need_bd_tv:
        t_bin = (targets_f > 0.0).float() if is_soft_targets else targets_f
        band = _morphological_boundary_band(t_bin.reshape(n_frames, 1, h, w), radius=boundary_radius).reshape(
            bsz, t_sub, 1, h, w
        )

    vis_act = (vis_fw > 0.0).view(bsz, t_sub, 1, 1, 1) & pix_active
    emp_act = (emp_fw > 0.0).view(bsz, t_sub, 1, 1, 1) & pix_active
    probs = torch.sigmoid(logits_f)
    probs_v = torch.where(vis_act, torch.sigmoid(torch.where(vis_act, logits_f, torch.zeros_like(logits_f))), torch.zeros_like(logits_f))
    t_v = torch.where(vis_act, targets_f, torch.zeros_like(targets_f))
    d_logits = torch.zeros_like(logits_f)
    d_occ_f = torch.zeros((bsz, t_sub), dtype=torch.float32, device=dev)

    # 1. OHEM BCE
    if ohem_active:
        ohem_act = vis_act if ohem_visible_only else pix_active
        logits_ohem = torch.where(ohem_act, logits_f, torch.zeros_like(logits_f))
        targets_ohem = torch.where(ohem_act, targets_f, torch.zeros_like(targets_f))
        probs_ohem = torch.sigmoid(logits_ohem)
        if use_ohem_ls and (not is_soft_targets):
            eps_ls_t = ls_buf.detach().float()
            t_bce = torch.where(
                (eps_ls_t > 0.0) & (gt_vis.view(bsz, t_sub, 1, 1, 1) > 0.5),
                targets_ohem * (1.0 - eps_ls_t) + 0.5 * eps_ls_t,
                targets_ohem,
            )
        else:
            t_bce = targets_ohem
        pos_w = pos_w_buf.float()
        bce_raw = F.binary_cross_entropy_with_logits(logits_ohem, t_bce, reduction="none", pos_weight=pos_w)
        d_bce = (1.0 + (pos_w - 1.0) * t_bce) * probs_ohem - pos_w * t_bce
        if need_ohem_band and band is not None:
            b_mult = 1.0 + bd_w_f * band
            pix_w = b_mult if pv is None else (pv * b_mult)
        else:
            pix_w = pv
        ohem_w_frame = (vis_fw / vis_fw_sum * any_vis) if ohem_visible_only else (fw / fw_sum * any_valid)
        g0_eff = torch.where(ohem_w_f > 0.0, g9[0], torch.zeros_like(g9[0]))
        fw_sc = (g0_eff * ohem_w_frame).view(bsz, t_sub, 1, 1, 1)
        if lightweight:
            if pix_w is None:
                d_ohem = (fw_sc / float(hw)) * d_bce
            else:
                den = pix_w.sum(dim=(2, 3, 4), keepdim=True).clamp(min=1.0)
                d_ohem = (fw_sc / den) * pix_w * d_bce
        else:
            frac = float(ohem_top_frac_buf.item())
            k_ohem = min(hw, max(ohem_min_pixels, int(round(hw * frac))))
            if k_ohem >= hw or frac >= 1.0:
                if pix_w is None:
                    d_ohem = (fw_sc / float(hw)) * d_bce
                else:
                    den = pix_w.sum(dim=(2, 3, 4), keepdim=True).clamp(min=1.0)
                    d_ohem = (fw_sc / den) * pix_w * d_bce
            else:
                bce_flat = bce_raw.reshape(n_frames, hw)
                if pix_w is None:
                    idx = torch.topk(bce_flat, k=k_ohem, dim=-1, largest=True, sorted=False).indices
                    sel = torch.zeros((n_frames, hw), dtype=torch.float32, device=dev)
                    sel.scatter_(1, idx, 1.0)
                    d_ohem = (fw_sc / float(k_ohem)) * sel.view(bsz, t_sub, 1, h, w) * d_bce
                else:
                    pw_flat = pix_w.reshape(n_frames, hw)
                    sc = bce_flat * pw_flat
                    if pv is not None:
                        sc = sc.masked_fill(pv.reshape(n_frames, hw) <= 0.5, -1.0)
                    idx = torch.topk(sc, k=k_ohem, dim=-1, largest=True, sorted=False).indices
                    sel = torch.zeros((n_frames, hw), dtype=torch.float32, device=dev)
                    sel.scatter_(1, idx, 1.0)
                    sel_w = pw_flat.gather(1, idx).sum(dim=1).clamp(min=1.0).view(bsz, t_sub, 1, 1, 1)
                    d_ohem = (fw_sc / sel_w) * sel.view(bsz, t_sub, 1, h, w) * pix_w * d_bce
        d_logits = d_logits + torch.where(ohem_act, d_ohem, torch.zeros_like(d_logits))

    # 2. Symmetric Lovasz-Hinge (replays exact saved forward sampled/sorted indices & hinge coeffs!)
    if (not lightweight) and do_lovasz:
        c_lov = (g9[1] * vis_fw / vis_fw_sum * any_vis).reshape(n_frames)
        d_lov_flat = torch.zeros((n_frames, hw), dtype=torch.float32, device=dev)
        if (
            lov_idx_sorted is not None
            and lov_dz_sorted is not None
            and lov_idx_sorted.shape[0] == n_frames
            and lov_dz_sorted.shape == lov_idx_sorted.shape
        ):
            m_ok = lov_idx_sorted >= 0
            idx_safe = torch.where(m_ok, lov_idx_sorted.long(), torch.zeros_like(lov_idx_sorted, dtype=torch.long))
            dz_safe = torch.where(m_ok, lov_dz_sorted.float() * c_lov.unsqueeze(1), torch.zeros_like(lov_dz_sorted, dtype=torch.float32))
            d_lov_flat.scatter_add_(1, idx_safe, dz_safe)
        else:
            t_lov = (targets_f > 0.0).float() if is_soft_targets else (targets_f > 0.5).float()
            z_flat = torch.where(vis_act, logits_f, torch.zeros_like(logits_f)).reshape(n_frames, hw)
            y_flat = torch.where(vis_act, t_lov, torch.zeros_like(t_lov)).reshape(n_frames, hw)
            v_flat = torch.ones((n_frames, hw), dtype=torch.bool, device=dev) if pv is None else (pv.reshape(n_frames, hw) > 0.5)
            for fi in range(n_frames):
                cf = float(c_lov[fi].item())
                if cf == 0.0:
                    continue
                vm = v_flat[fi] & torch.isfinite(z_flat[fi])
                idxs = torch.nonzero(vm, as_tuple=False).squeeze(-1)
                if idxs.numel() == 0:
                    continue
                if idxs.numel() > lovasz_num_points:
                    idxs = idxs[:lovasz_num_points]
                zf = z_flat[fi, idxs]
                yf = y_flat[fi, idxs]
                signs = 2.0 * yf - 1.0
                err = 1.0 - zf * signs
                err_s, perm = torch.sort(err, descending=True)
                y_s = yf[perm]
                p_idx = idxs[perm]
                gts1 = y_s.sum()
                gts2 = (1.0 - y_s).sum()
                c1 = torch.cumsum(y_s, dim=0)
                nc1 = torch.cumsum(1.0 - y_s, dim=0)
                j1 = 1.0 - (gts1 - c1) / (gts1 + nc1).clamp(min=1.0)
                jp1 = F.pad(j1[:-1], (1, 0), value=0.0)
                j2 = 1.0 - (gts2 - nc1) / (gts2 + c1).clamp(min=1.0)
                jp2 = F.pad(j2[:-1], (1, 0), value=0.0)
                g_sum = 0.5 * ((j1 - jp1) + (j2 - jp2))
                dz_s = torch.where(err_s > 0.0, -(2.0 * y_s - 1.0) * g_sum, torch.zeros_like(g_sum)) * cf
                d_lov_flat[fi].scatter_add_(0, p_idx, dz_s)
        d_logits = d_logits + torch.where(vis_act, d_lov_flat.view(bsz, t_sub, 1, h, w), torch.zeros_like(d_logits))

    # 3. Tversky & Boundary Tversky (L4: decoupled alpha_b/beta_b + Focal-Tversky gamma!)
    need_tp = do_tversky or (do_occ and has_occ and occ_mode_id != 0)
    if need_tp:
        if pv is None:
            tp = (probs_v * t_v).sum(dim=(2, 3, 4))
            fp = (probs_v * (1.0 - t_v)).sum(dim=(2, 3, 4))
            fn = ((1.0 - probs_v) * t_v).sum(dim=(2, 3, 4))
        else:
            pm = probs_v * pv
            tm = t_v * pv
            tp = (pm * tm).sum(dim=(2, 3, 4))
            fp = (pm * (1.0 - t_v)).sum(dim=(2, 3, 4))
            fn = ((1.0 - probs_v) * tm).sum(dim=(2, 3, 4))
    else:
        tp = fp = fn = torch.zeros((bsz, t_sub), dtype=torch.float32, device=dev)

    d_eps_t = dice_eps_buf.detach().float()
    if do_tversky:
        tv_a = tv_alpha_buf.detach().float()
        tv_b = tv_beta_buf.detach().float()
        tv_g = tv_gamma_buf.detach().float()
        _, ft_m, num, den = _ref_focal_tversky(tp, fp, fn, tv_a, tv_b, d_eps_t, tv_g)
        inv_d2 = (g9[2] * ft_m * vis_fw / vis_fw_sum * any_vis / (den * den)).view(bsz, t_sub, 1, 1, 1)
        c_tp = -(den - num).view(bsz, t_sub, 1, 1, 1) * inv_d2
        c_fp = tv_a * num.view(bsz, t_sub, 1, 1, 1) * inv_d2
        c_fn = -tv_b * num.view(bsz, t_sub, 1, 1, 1) * inv_d2
        if pv is None:
            dp = (c_tp + c_fn) * t_v + c_fp * (1.0 - t_v)
        else:
            dp = c_tp * (t_v * pv * pv) + c_fp * ((1.0 - t_v) * pv) + c_fn * (t_v * pv)
        d_logits = d_logits + torch.where(vis_act, probs_v * (1.0 - probs_v) * dp, torch.zeros_like(d_logits))

    if need_bd_tv and band is not None:
        btv_a = bd_tv_alpha_buf.detach().float()
        btv_b = bd_tv_beta_buf.detach().float()
        btv_g = bd_tv_gamma_buf.detach().float()
        bw_t = band if pv is None else (band * pv)
        pb = probs_v * bw_t
        tb = t_v * bw_t
        tp_b = (pb * t_v).sum(dim=(2, 3, 4))
        fp_b = (pb * (1.0 - t_v)).sum(dim=(2, 3, 4))
        fn_b = ((1.0 - probs_v) * tb).sum(dim=(2, 3, 4))
        _, bft_m, num_b, den_b = _ref_focal_tversky(tp_b, fp_b, fn_b, btv_a, btv_b, d_eps_t, btv_g)
        inv_db2 = (g9[3] * bft_m * vis_fw / vis_fw_sum * any_vis / (den_b * den_b)).view(bsz, t_sub, 1, 1, 1)
        c_tp_b = -(den_b - num_b).view(bsz, t_sub, 1, 1, 1) * inv_db2
        c_fp_b = btv_a * num_b.view(bsz, t_sub, 1, 1, 1) * inv_db2
        c_fn_b = -btv_b * num_b.view(bsz, t_sub, 1, 1, 1) * inv_db2
        dp_b = bw_t * ((c_tp_b + c_fn_b) * t_v + c_fp_b * (1.0 - t_v))
        d_logits = d_logits + torch.where(vis_act, probs_v * (1.0 - probs_v) * dp_b, torch.zeros_like(d_logits))

    # 4. Empty & Joint-Empty (L1b: smooth soft-cap)
    do_jemp_eff = do_joint_empty and has_occ
    if do_empty or do_jemp_eff:
        k_emp = min(max(1, empty_topk_pixels), hw)
        emp_m = emp_margin_buf.detach().float()
        emp_tau: float | torch.Tensor = emp_tau_buf.detach().float() if use_emp_softcap else 0.0
        logits_e = torch.where(emp_act, logits_f, torch.zeros_like(logits_f))
        z_m = logits_e if pv is None else logits_e.masked_fill(pv <= 0.5, -1.0e4)
        if k_emp >= hw:
            sel_z = torch.ones_like(logits_e) if pv is None else (pv > 0.5).float()
        else:
            idx_z = torch.topk(z_m.reshape(n_frames, hw), k=k_emp, dim=-1, largest=True, sorted=False).indices
            sel_z = torch.zeros((n_frames, hw), dtype=torch.float32, device=dev)
            sel_z.scatter_(1, idx_z, 1.0)
            sel_z = sel_z.view(bsz, t_sub, 1, h, w)
            if pv is not None:
                sel_z = sel_z * (pv > 0.5).float()
        if do_empty:
            c_emp = (g9[4] * emp_fw / fw_sum * any_emp / float(k_emp)).view(bsz, t_sub, 1, 1, 1)
            d_logits = d_logits + torch.where(emp_act, (c_emp * sel_z) * _ref_softcap_sp_grad(logits_e + emp_m, emp_tau), torch.zeros_like(d_logits))
        if do_jemp_eff:
            occ_f = torch.where(
                emp_fw.view(bsz, t_sub, 1, 1, 1) > 0.0,
                occ_sub.detach().float().reshape(bsz, t_sub, 1, 1, 1),
                torch.zeros((bsz, t_sub, 1, 1, 1), dtype=torch.float32, device=dev),
            )
            _, dz_j, do_j = _ref_joint_empty_val_and_grad(logits_e, occ_f, emp_m, emp_tau)
            c_j = torch.where(
                (emp_fw > 0.0) & (any_emp > 0.0),
                g9[5] * emp_fw / fw_sum / float(k_emp),
                torch.zeros_like(emp_fw),
            ).view(bsz, t_sub, 1, 1, 1)
            d_logits = d_logits + torch.where(emp_act, (c_j * sel_z) * dz_j, torch.zeros_like(d_logits))
            d_occ_f = torch.where(emp_act, (c_j * sel_z) * do_j, torch.zeros_like(d_logits)).sum(dim=(2, 3, 4))

    # 5. Distractor
    if do_dist and has_dist:
        r = max(0, int(dist_guard_radius))
        if r > 0:
            y_guard = F.max_pool2d(
                (targets_f > 0.5).float().reshape(n_frames, 1, h, w),
                kernel_size=2 * r + 1, stride=1, padding=r,
            ).reshape(bsz, t_sub, 1, h, w)
        else:
            y_guard = (targets_f > 0.5).float()
        dist_clean_in = torch.where(pix_active, dist_sub.detach().float(), torch.zeros_like(logits_f))
        d_clean = (dist_clean_in > 0.5).float() * (1.0 - y_guard)
        if v_pix is not None:
            d_clean = d_clean * v_pix
        d_clean = torch.where(pix_active, d_clean, torch.zeros_like(d_clean))
        min_px_t = dist_min_px_buf.detach().float().clamp(min=1.0)
        d_area = d_clean.sum(dim=(2, 3, 4))
        has_d = (d_area >= min_px_t).float()
        base_c = g9[6] * has_d * fw / fw_sum * any_valid
        dm = dist_margin_buf.detach().float()
        dg = dist_gamma_buf.detach().float()
        p_g = torch.where(dg > 0.0, torch.exp(-dg * F.softplus(-logits_f)), torch.ones_like(logits_f))
        sp_d = F.softplus(logits_f + dm)
        d_ell_dz = p_g * (dg * (1.0 - probs) * sp_d + torch.sigmoid(logits_f + dm))

        k_cfg = int(dist_topk_k_buf.item()) if do_dist_topk else 0
        d_blend = dist_topk_blend_buf.detach().float().clamp(0.0, 1.0)
        if do_dist_topk and k_cfg > 0:
            ell_d = p_g * sp_d
            d_ok = d_clean.reshape(n_frames, hw) > 0.5
            n_d = d_ok.sum(dim=-1)
            k_eff = min(k_cfg, hw)
            use_tk = (n_d > k_eff).reshape(bsz, t_sub) & (d_blend > 0.0)
            masked_ell = ell_d.reshape(n_frames, hw).masked_fill(~d_ok, -1.0)
            idx_d = torch.topk(masked_ell, k=k_eff, dim=-1, largest=True, sorted=False).indices
            sel_d = torch.zeros((n_frames, hw), dtype=torch.float32, device=dev)
            sel_d.scatter_(1, idx_d, 1.0)
            sel_d = sel_d.view(bsz, t_sub, 1, h, w) * (d_clean > 0.5).float()
            c_all = torch.where(
                use_tk, base_c * (1.0 - d_blend) / d_area.clamp(min=min_px_t), base_c / d_area.clamp(min=min_px_t)
            ).view(bsz, t_sub, 1, 1, 1)
            c_tk = torch.where(
                use_tk, base_c * d_blend / float(max(1, k_eff)), torch.zeros_like(base_c)
            ).view(bsz, t_sub, 1, 1, 1)
            d_logits = d_logits + torch.where(pix_active, (c_all * d_clean + c_tk * sel_d) * d_ell_dz, torch.zeros_like(d_logits))
        else:
            c_dist = (base_c / d_area.clamp(min=min_px_t)).view(bsz, t_sub, 1, 1, 1)
            d_logits = d_logits + torch.where(pix_active, (c_dist * d_clean) * d_ell_dz, torch.zeros_like(d_logits))

    # 6. Occlusion (L0 has_vp + L1c decoupled gamma_neg + L3 IA-BCE / VFL)
    if do_occ and has_occ:
        occ_f = torch.where(fw_occ > 0.0, occ_sub.detach().float().reshape(bsz, t_sub), torch.zeros((bsz, t_sub), dtype=torch.float32, device=dev))
        occ_scale = torch.where((fw_occ > 0.0) & (any_occ > 0.0), g9[7] * (fw_occ / fw_occ_sum), torch.zeros_like(fw_occ))
        iou_eps = occ_iou_eps_buf.detach().float()
        iou_f = (tp / (tp + fp + fn + iou_eps)).clamp(0.0, 1.0) if occ_mode_id != 0 else gt_vis
        _, d_occ_term = _ref_occ_val_and_grad(
            occ_f, gt_vis, iou_f,
            occ_pw_buf, occ_fg_pos_buf, occ_fg_neg_buf,
            occ_ia_alpha_buf, occ_ia_min_buf,
            occ_vfl_floor_buf, occ_vfl_alpha_buf,
            occ_mode_id, do_occ_focal,
        )
        d_occ_f = d_occ_f + torch.where(fw_occ > 0.0, occ_scale * d_occ_term, torch.zeros_like(d_occ_term))

    # 7. Asymmetric Poly-Focal ASL + Poly-1 (L2)
    if do_asl:
        asl_act = vis_act if asl_visible_only else pix_active
        logits_asl = torch.where(asl_act, logits_f, torch.zeros_like(logits_f))
        targets_asl = torch.where(asl_act, targets_f, torch.zeros_like(targets_f))
        _, d_asl = _ref_asl_val_and_grad(
            logits_asl, targets_asl,
            asl_alpha_buf.detach().float(), asl_gp_buf.detach().float(), asl_gn_buf.detach().float(),
            asl_m_buf.detach().float(), asl_eps1_buf.detach().float(),
        )
        if need_asl_band and band is not None:
            pw_asl = (1.0 + bd_w_f * band) if pv is None else (pv * (1.0 + bd_w_f * band))
        else:
            pw_asl = pv
        asl_w_frame = (vis_fw / vis_fw_sum * any_vis) if asl_visible_only else (fw / fw_sum * any_valid)
        asl_sc = (g9[8] * asl_w_frame).view(bsz, t_sub, 1, 1, 1)
        if pw_asl is None:
            d_asl_out = (asl_sc / float(hw)) * d_asl
        else:
            den_a = pw_asl.sum(dim=(2, 3, 4), keepdim=True).clamp(min=1.0)
            d_asl_out = (asl_sc / den_a) * pw_asl * d_asl
        d_logits = d_logits + torch.where(asl_act, d_asl_out, torch.zeros_like(d_logits))

    d_logits = torch.where(pix_active, d_logits, torch.zeros_like(d_logits))

    d_logits = torch.where(pix_active, d_logits, torch.zeros_like(d_logits))
    d_logits_out = d_logits.to(dtype=logits_sub.dtype).clone(memory_format=torch.contiguous_format)
    d_occ_out = (
        d_occ_f.reshape(occ_sub.shape).to(dtype=occ_sub.dtype).clone(memory_format=torch.contiguous_format)
        if has_occ
        else torch.zeros(occ_sub.shape, dtype=occ_sub.dtype, device=dev)
    )
    return d_logits_out, d_occ_out


# ---------------------------------------------------------------------------
# GPU / CPU Executors (`pixel_core`, `lw_v2`, `s4_unc_pass1`)
# ---------------------------------------------------------------------------
def _g20d_pixel_core_output_shapes(
    logits_sub: torch.Tensor,
    do_bd_tversky: bool,
    do_ohem: bool,
    do_asl: bool,
    asl_use_boundary_weight: bool,
    enable_boundary: bool,
    boundary_radius: int,
    lightweight: bool,
    do_lovasz: bool,
    lovasz_num_points: int,
    do_dist: bool,
    has_dist: bool,
    dist_guard_radius: int,
) -> tuple[int, int, int, int, int]:
    bsz, t_sub, _, h, w = logits_sub.shape
    n_frames = bsz * t_sub
    hw = h * w
    need_ohem_band = (
        (not lightweight) and do_ohem and enable_boundary and min(h, w) >= max(32, 2 * boundary_radius + 1)
    )
    need_asl_band = (
        (not lightweight)
        and do_asl
        and asl_use_boundary_weight
        and enable_boundary
        and min(h, w) >= max(32, 2 * boundary_radius + 1)
    )
    need_bd_tv = (not lightweight) and do_bd_tversky and min(h, w) >= (2 * boundary_radius + 1)
    has_band = int(need_ohem_band or need_asl_band or need_bd_tv)
    if do_lovasz and (not lightweight) and n_frames > 0 and hw > 0:
        k_tot = min(int(lovasz_num_points), hw)
        if k_tot >= hw:
            k_lov_cap = hw
        else:
            k_fg = max(1, k_tot // 4)
            k_bg = max(1, k_tot // 2)
            k_uni = max(0, k_tot - k_fg - k_bg)
            k_lov_cap = k_fg + k_bg + _LOV_SLACK + k_uni
    else:
        k_lov_cap = 0
    has_dist_clean = int(bool(do_dist and has_dist and int(dist_guard_radius) > 0 and n_frames > 0 and hw > 0))
    return n_frames, hw, has_band, k_lov_cap, has_dist_clean


def _exec_g20d_pixel_core_fwd(
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    ign_sub: torch.Tensor,
    has_ign: bool,
    occ_sub: torch.Tensor,
    has_occ: bool,
    dist_sub: torch.Tensor,
    has_dist: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    has_gv_ov: bool,
    scale_w_ov: torch.Tensor,
    has_sw_ov: bool,
    ohem_w_buf: torch.Tensor,
    ohem_top_frac_buf: torch.Tensor,
    pos_w_buf: torch.Tensor,
    bd_w_buf: torch.Tensor,
    ls_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor,
    tv_beta_buf: torch.Tensor,
    tv_gamma_buf: torch.Tensor,
    bd_tv_alpha_buf: torch.Tensor,
    bd_tv_beta_buf: torch.Tensor,
    bd_tv_gamma_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor,
    emp_margin_buf: torch.Tensor,
    emp_tau_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor,
    scale_ref_buf: torch.Tensor,
    scale_min_buf: torch.Tensor,
    scale_max_buf: torch.Tensor,
    dist_margin_buf: torch.Tensor,
    dist_gamma_buf: torch.Tensor,
    dist_min_px_buf: torch.Tensor,
    dist_topk_k_buf: torch.Tensor,
    dist_topk_blend_buf: torch.Tensor,
    occ_pw_buf: torch.Tensor,
    occ_fg_pos_buf: torch.Tensor,
    occ_fg_neg_buf: torch.Tensor,
    occ_ia_alpha_buf: torch.Tensor,
    occ_ia_min_buf: torch.Tensor,
    occ_vfl_floor_buf: torch.Tensor,
    occ_vfl_alpha_buf: torch.Tensor,
    occ_iou_eps_buf: torch.Tensor,
    asl_alpha_buf: torch.Tensor,
    asl_gp_buf: torch.Tensor,
    asl_gn_buf: torch.Tensor,
    asl_m_buf: torch.Tensor,
    asl_eps1_buf: torch.Tensor,
    lov_seed_buf: torch.Tensor,
    ohem_min_pixels: int,
    boundary_radius: int,
    empty_topk_pixels: int,
    lovasz_num_points: int,
    dist_guard_radius: int,
    lovasz_error_ordered: bool,
    do_ohem: bool,
    ohem_visible_only: bool,
    enable_boundary: bool,
    use_ohem_ls: bool,
    do_tversky: bool,
    do_bd_tversky: bool,
    do_empty: bool,
    do_joint_empty: bool,
    use_emp_softcap: bool,
    do_lovasz: bool,
    do_dist: bool,
    do_dist_topk: bool,
    do_occ: bool,
    do_occ_focal: bool,
    occ_mode_id: int,
    occ_guard_has_vp: bool,
    do_asl: bool,
    asl_visible_only: bool,
    asl_use_boundary_weight: bool,
    use_asl_margin: bool,
    sync_ddp_denoms: bool,
    ddp_group_name: str,
    is_soft_targets: bool,
    lightweight: bool,
    *,
    causal_frontier_ramp: bool = False,
    occ_void_absent_guard: bool = False,
    eff_w9_buf: torch.Tensor | None = None,
    total_out: torch.Tensor | None = None,
    lov_seed_i: int | None = None,
    ddp_denoms_override: torch.Tensor | None = None,
    ddp_world_size_override: int = 0,
    stream: int = 0,
    use_cache: bool | None = None,
    compiling: bool | None = None,
    trust_bufs: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    bsz, t_sub, _, h, w = logits_sub.shape
    dev = logits_sub.device
    dist_r = max(0, int(dist_guard_radius))
    do_dist_eff = bool(do_dist and has_dist)
    do_dist_topk_eff = bool(do_dist_eff and do_dist_topk and (not lightweight))
    do_occ_eff = bool(do_occ and has_occ)
    compute_total = (eff_w9_buf is not None) and (total_out is not None)
    n_frames, hw, has_band_i, k_lov_cap, has_dist_clean_i = _g20d_pixel_core_output_shapes(
        logits_sub, do_bd_tversky, do_ohem, do_asl, asl_use_boundary_weight,
        enable_boundary, boundary_radius, lightweight, do_lovasz, lovasz_num_points,
        do_dist_eff, has_dist, dist_r,
    )
    has_band = bool(has_band_i)
    has_dist_clean = bool(has_dist_clean_i)

    if n_frames == 0 or (not logits_sub.is_cuda):
        eff_lov_seed = (
            None
            if (n_frames == 0 or (not do_lovasz) or lightweight)
            else (
                lov_seed_i
                if lov_seed_i is not None
                else (int(lov_seed_buf.detach().reshape(-1)[0].item()) if lov_seed_buf.numel() > 0 else None)
            )
        )
        with torch.no_grad():
            losses9, gv_2d, sw_2d, synced_pack, lov_idx, lov_dz = _ref_g20d_pixel_core_fwd(
                logits_sub.detach(), targets_sub.detach(), ign_sub.detach(), has_ign,
                occ_sub.detach(), has_occ, dist_sub.detach(), has_dist,
                vf_sub.detach(), sw.detach(), gt_vis_ov.detach(), has_gv_ov,
                scale_w_ov.detach(), has_sw_ov,
                ohem_w_buf, ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf,
                tv_alpha_buf, tv_beta_buf, tv_gamma_buf, bd_tv_alpha_buf, bd_tv_beta_buf, bd_tv_gamma_buf,
                dice_eps_buf, emp_margin_buf, emp_tau_buf,
                scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
                dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
                occ_pw_buf, occ_fg_pos_buf, occ_fg_neg_buf, occ_ia_alpha_buf, occ_ia_min_buf,
                occ_vfl_floor_buf, occ_vfl_alpha_buf, occ_iou_eps_buf,
                asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
                ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_r,
                lovasz_error_ordered, do_ohem, ohem_visible_only, enable_boundary, use_ohem_ls,
                do_tversky, do_bd_tversky, do_empty, do_joint_empty, use_emp_softcap,
                do_lovasz, do_dist_eff, do_dist_topk_eff, do_occ_eff, do_occ_focal, occ_mode_id,
                occ_guard_has_vp, do_asl, asl_visible_only, asl_use_boundary_weight,
                sync_ddp_denoms, ddp_group_name, is_soft_targets, lightweight,
                causal_frontier_ramp=causal_frontier_ramp,
                occ_void_absent_guard=occ_void_absent_guard,
                ddp_denoms_override=ddp_denoms_override,
                ddp_world_size_override=ddp_world_size_override,
                k_lov_cap=k_lov_cap,
                lov_seed=eff_lov_seed,
            )
            if compute_total:
                assert eff_w9_buf is not None and total_out is not None
                total_out.copy_(torch.dot(losses9, eff_w9_buf.detach().float()))
        meta = torch.zeros((n_frames, _META_F32_COLS), dtype=torch.float32, device=dev)
        imeta = torch.zeros((n_frames, _META_I32_COLS), dtype=torch.int32, device=dev)
        band_u8 = torch.zeros((n_frames, h, w), dtype=torch.uint8, device=dev) if has_band else torch.zeros((1,), dtype=torch.uint8, device=dev)
        dist_clean_u8 = torch.zeros((n_frames, h, w), dtype=torch.uint8, device=dev) if has_dist_clean else torch.zeros((1,), dtype=torch.uint8, device=dev)
        return losses9, gv_2d, sw_2d, meta, imeta, band_u8, lov_idx, lov_dz, dist_clean_u8, synced_pack

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    uc = _can_use_cache(dev, comp) if use_cache is None else use_cache
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    df32, di32, _ = _get_dummies(dev, use_cache=uc)
    BH, BW = 16, 128
    gx, gy = triton.cdiv(w, BW), triton.cdiv(h, BH)
    n_tiles = gx * gy
    block_t = min(1024, _pad_pow2(n_tiles, 16))
    block_f = min(1024, _pad_pow2(n_frames, 16))

    vf_c = _as_f32_flat_contig(vf_sub, n_frames)
    sw_c = _as_f32_flat_contig(sw, bsz)
    occ_c = _as_f32_flat_contig(occ_sub, n_frames) if has_occ else df32
    gv_ov_c = _as_f32_flat_contig(gt_vis_ov, n_frames) if has_gv_ov else df32
    sw_ov_c = _as_f32_flat_contig(scale_w_ov, n_frames) if has_sw_ov else df32

    slb, slt, _, slh, slw = logits_sub.stride()
    stb, stt, _, sth, stw = targets_sub.stride()
    if has_ign:
        sib, sit, _, sih, siw = ign_sub.stride()
    else:
        sib = sit = sih = siw = 0
    if do_dist_eff:
        sdb, sdt, _, sdh, sdw = dist_sub.stride()
    else:
        sdb = sdt = sdh = sdw = 0

    use_int_seed = lov_seed_i is not None
    seed_i = int(lov_seed_i) if use_int_seed else 0
    w9_ptr = eff_w9_buf if compute_total else df32
    tot_ptr = total_out if compute_total else df32

    need_ohem_band = (
        (not lightweight) and do_ohem and enable_boundary and min(h, w) >= max(32, 2 * boundary_radius + 1)
    )
    need_asl_band = (
        (not lightweight)
        and do_asl
        and asl_use_boundary_weight
        and enable_boundary
        and min(h, w) >= max(32, 2 * boundary_radius + 1)
    )
    need_bd_tv = (not lightweight) and do_bd_tversky and min(h, w) >= (2 * boundary_radius + 1)
    rad = max(1, int(boundary_radius))
    fuse_dist_in_band = bool(has_band and has_dist_clean and (dist_r == rad))
    dist_r0 = bool(do_dist_eff and (dist_r == 0))
    eff_use_ls = bool(do_ohem and use_ohem_ls and (not is_soft_targets))
    do_jemp_eff = bool(do_joint_empty and has_occ)
    do_z = bool(do_empty or do_jemp_eff)
    need_ohem_hist = bool(do_ohem and (not lightweight))
    need_z_hist = bool(do_z and (min(max(1, empty_topk_pixels), hw) < hw))
    need_lov_hist = bool(do_lovasz and (not lightweight) and (min(int(lovasz_num_points), hw) < hw))
    do_lov_eff = bool(do_lovasz and (not lightweight) and (k_lov_cap > 0))
    any_h1 = need_ohem_hist or need_z_hist or need_lov_hist or do_dist_topk_eff

    # Check if L0 DDP all_reduce is active (ws > 1 or test override)
    use_synced_denoms = False
    inv_ws = 1.0
    ddp_grp = None
    if ddp_denoms_override is not None and ddp_world_size_override > 0:
        use_synced_denoms = True
        inv_ws = 1.0 / float(ddp_world_size_override)
    elif sync_ddp_denoms and dist.is_available() and dist.is_initialized():
        ddp_grp = _resolve_ddp_group(ddp_group_name)
        ws = dist.get_world_size(ddp_grp)
        if ws > 1:
            use_synced_denoms = True
            inv_ws = 1.0 / float(ws)

    if trust_bufs:
        ptr_or = (
            logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr() | dist_sub.data_ptr()
            | vf_c.data_ptr() | sw_c.data_ptr() | occ_c.data_ptr()
        )
        std_bufs = True
    else:
        ptr_or = (
            logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr() | dist_sub.data_ptr()
            | vf_c.data_ptr() | sw_c.data_ptr() | occ_c.data_ptr() | gv_ov_c.data_ptr() | sw_ov_c.data_ptr()
            | ohem_w_buf.data_ptr() | ohem_top_frac_buf.data_ptr() | pos_w_buf.data_ptr() | bd_w_buf.data_ptr()
            | ls_buf.data_ptr() | tv_alpha_buf.data_ptr() | tv_beta_buf.data_ptr() | tv_gamma_buf.data_ptr()
            | bd_tv_alpha_buf.data_ptr() | bd_tv_beta_buf.data_ptr() | bd_tv_gamma_buf.data_ptr()
            | dice_eps_buf.data_ptr() | emp_margin_buf.data_ptr() | emp_tau_buf.data_ptr()
            | scale_beta_buf.data_ptr() | scale_ref_buf.data_ptr() | scale_min_buf.data_ptr() | scale_max_buf.data_ptr()
            | dist_margin_buf.data_ptr() | dist_gamma_buf.data_ptr() | dist_min_px_buf.data_ptr()
            | dist_topk_k_buf.data_ptr() | dist_topk_blend_buf.data_ptr()
            | occ_pw_buf.data_ptr() | occ_fg_pos_buf.data_ptr() | occ_fg_neg_buf.data_ptr()
            | occ_ia_alpha_buf.data_ptr() | occ_ia_min_buf.data_ptr()
            | occ_vfl_floor_buf.data_ptr() | occ_vfl_alpha_buf.data_ptr() | occ_iou_eps_buf.data_ptr()
            | asl_alpha_buf.data_ptr() | asl_gp_buf.data_ptr() | asl_gn_buf.data_ptr()
            | asl_m_buf.data_ptr() | asl_eps1_buf.data_ptr()
            | lov_seed_buf.data_ptr() | w9_ptr.data_ptr() | tot_ptr.data_ptr()
        )
        std_bufs = all(
            b.dtype is torch.float32
            for b in (
                ohem_w_buf, ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf,
                tv_alpha_buf, tv_beta_buf, tv_gamma_buf, bd_tv_alpha_buf, bd_tv_beta_buf, bd_tv_gamma_buf,
                dice_eps_buf, emp_margin_buf, emp_tau_buf, scale_beta_buf, scale_ref_buf, scale_min_buf,
                scale_max_buf, dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_blend_buf,
                occ_pw_buf, occ_fg_pos_buf, occ_fg_neg_buf, occ_ia_alpha_buf, occ_ia_min_buf,
                occ_vfl_floor_buf, occ_vfl_alpha_buf, occ_iou_eps_buf,
                asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf, w9_ptr,
            )
        ) and (dist_topk_k_buf.dtype is torch.int32) and (lov_seed_buf.dtype is torch.int64)
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0) or (not std_bufs)

    flags_bits = (
        int(has_ign) | (int(has_band) << 1) | (int(need_ohem_band) << 2) | (int(need_bd_tv) << 3)
        | (int(is_soft_targets) << 4) | (int(eff_use_ls) << 5) | (int(need_ohem_hist) << 6)
        | (int(need_z_hist) << 7) | (int(need_lov_hist) << 8) | (int(lovasz_error_ordered) << 9)
        | (int(do_dist_eff) << 10) | (int(dist_r0) << 11) | (int(use_int_seed) << 12)
        | (int(has_gv_ov) << 13) | (int(has_sw_ov) << 14) | (int(lightweight) << 15)
        | (int(do_ohem) << 16) | (int(do_z) << 17) | (int(do_lovasz) << 18) | (int(do_jemp_eff) << 19)
        | (int(do_tversky) << 20) | (int(do_empty) << 21) | (int(do_occ_eff) << 22)
        | (int(do_occ_focal) << 23) | (int(compute_total) << 24) | (int(fuse_dist_in_band) << 25)
        | (int(do_dist_topk_eff) << 26) | (int(ohem_visible_only) << 27) | (int(use_emp_softcap) << 28)
        | (int(occ_guard_has_vp) << 29) | (int(do_asl) << 30) | (int(asl_visible_only) << 31)
        | (int(need_asl_band) << 32) | (int(use_asl_margin) << 33) | (int(use_synced_denoms) << 34)
        | (int(occ_mode_id) << 35) | (int(causal_frontier_ramp) << 38) | (int(occ_void_absent_guard) << 39)
    )
    base_k = (
        dev.index, logits_sub.dtype, targets_sub.dtype, ign_sub.dtype, dist_sub.dtype,
        bsz, t_sub, h, w, slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw, sdb, sdt, sdh, sdw,
        rad, dist_r, int(ohem_min_pixels), int(empty_topk_pixels), int(lovasz_num_points), flags_bits,
    )

    if has_band:
        vpack = torch.empty((n_frames, h, w), dtype=torch.uint32 if fuse_dist_in_band else torch.uint16, device=dev)
        band_u8 = torch.empty((n_frames, h, w), dtype=torch.uint8, device=dev)
        dist_clean_u8 = (
            torch.empty((n_frames, h, w), dtype=torch.uint8, device=dev)
            if fuse_dist_in_band
            else torch.empty((1,), dtype=torch.uint8, device=dev)
        )
        _g20d_launch_fast(
            (10, base_k), _q4_band_vert_kernel, (gx, gy, n_frames),
            (targets_sub, ign_sub, vpack, h, w, t_sub, stb, stt, sth, stw, sib, sit, sih, siw),
            lambda: {"HAS_IGN": has_ign, "IS_SOFT": is_soft_targets, "COMPUTE_DIST_GUARD": fuse_dist_in_band, "RADIUS": rad, "BH": BH, "BW": BW},
            4, st, bypass,
        )
        _g20d_launch_fast(
            (11, base_k), _q4_band_horiz_kernel, (gx, gy, n_frames),
            (vpack, band_u8, dist_sub, dist_clean_u8, h, w, t_sub, sdb, sdt, sdh, sdw),
            lambda: {"COMPUTE_DIST_GUARD": fuse_dist_in_band, "RADIUS": rad, "BH": BH, "BW": BW},
            4, st, bypass,
        )
        del vpack
    else:
        band_u8 = torch.empty((1,), dtype=torch.uint8, device=dev)
        dist_clean_u8 = torch.empty((1,), dtype=torch.uint8, device=dev)

    if has_dist_clean and (not fuse_dist_in_band):
        vguard = torch.empty((n_frames, h, w), dtype=torch.uint8, device=dev)
        dist_clean_u8 = torch.empty((n_frames, h, w), dtype=torch.uint8, device=dev)
        _g20d_launch_fast(
            (12, base_k), _q4_dist_guard_vert_kernel, (gx, gy, n_frames),
            (targets_sub, ign_sub, vguard, h, w, t_sub, stb, stt, sth, stw, sib, sit, sih, siw),
            lambda: {"HAS_IGN": has_ign, "RADIUS": dist_r, "BH": BH, "BW": BW},
            4, st, bypass,
        )
        _g20d_launch_fast(
            (13, base_k), _q4_dist_guard_horiz_kernel, (gx, gy, n_frames),
            (vguard, dist_sub, dist_clean_u8, h, w, t_sub, sdb, sdt, sdh, sdw),
            lambda: {"RADIUS": dist_r, "BH": BH, "BW": BW},
            4, st, bypass,
        )
        del vguard

    if eff_use_ls:
        if has_gv_ov:
            gt_vis_in = gv_ov_c
        else:
            tile_fg = _get_scratch("g20d_tile_fg", (n_frames, n_tiles), torch.float32, dev, st, use_cache=uc)
            _g20d_launch_fast(
                (14, base_k), _g20d_pre_fg_tile_kernel, (gx, gy, n_frames),
                (targets_sub, ign_sub, vf_c, tile_fg, h, w, t_sub, n_tiles, stb, stt, sth, stw, sib, sit, sih, siw),
                lambda: {"HAS_IGN": has_ign, "BH": BH, "BW": BW},
                4, st, bypass,
            )
            gt_vis_in = _get_scratch("g20d_gt_vis_in", (n_frames,), torch.float32, dev, st, use_cache=uc)
            _g20d_launch_fast(
                (15, base_k), _q4_pre_fg_reduce_kernel, (n_frames, 1, 1),
                (tile_fg, gt_vis_in, n_tiles),
                lambda: {"BLOCK_T": block_t},
                4, st, bypass,
            )
    else:
        gt_vis_in = df32

    tile_stats = _get_scratch("g20d_tile_stats", (n_frames, n_tiles, 16), torch.float32, dev, st, use_cache=uc)
    hist1_all = (
        _get_scratch(
            "g20d_hist1", (5 if do_dist_topk_eff else 4, n_frames, _NBINS), torch.int32, dev, st, zero=True, use_cache=uc
        )
        if any_h1
        else di32
    )

    _g20d_launch_fast(
        (16, base_k), _g20d_pass1_stats_hist_kernel, (gx, gy, n_frames),
        (
            logits_sub, targets_sub, ign_sub, vf_c, band_u8, dist_clean_u8, dist_sub, gt_vis_in,
            tile_stats, hist1_all,
            ohem_w_buf, pos_w_buf, bd_w_buf, ls_buf, lov_seed_buf, dist_margin_buf, dist_gamma_buf,
            asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf, seed_i,
            h, w, t_sub, n_frames, n_tiles,
            slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw, sdb, sdt, sdh, sdw,
        ),
        lambda: {
            "HAS_IGN": has_ign, "HAS_BAND": has_band, "DO_OHEM": do_ohem,
            "NEED_OHEM_BAND": need_ohem_band, "NEED_BD_TVERSKY": need_bd_tv,
            "IS_SOFT_TARGETS": is_soft_targets, "USE_LABEL_SMOOTH": eff_use_ls,
            "NEED_OHEM_HIST": need_ohem_hist, "NEED_Z_HIST": need_z_hist,
            "NEED_LOV_HIST": need_lov_hist, "LOV_ERROR_ORDERED": lovasz_error_ordered,
            "DO_DIST": do_dist_eff, "DO_DIST_TOPK": do_dist_topk_eff, "DIST_R0": dist_r0,
            "DO_ASL": do_asl, "NEED_ASL_BAND": need_asl_band, "USE_ASL_MARGIN": use_asl_margin,
            "USE_INT_SEED": use_int_seed, "BH": BH, "BW": BW,
        },
        _G20D_TUNE["pass1"][0], st, bypass,
        maxnreg=(255 if (do_asl and (do_ohem or use_asl_margin or do_dist_eff)) else _G20D_TUNE["pass1"][1]),
    )

    meta = torch.empty((n_frames, _META_F32_COLS), dtype=torch.float32, device=dev)
    imeta = torch.empty((n_frames, _META_I32_COLS), dtype=torch.int32, device=dev)
    gt_vis_2d = torch.empty((bsz, t_sub), dtype=torch.float32, device=dev)
    scale_w_2d = torch.empty((bsz, t_sub), dtype=torch.float32, device=dev)
    _g20d_launch_fast(
        (17, base_k), _g20d_resolve_l1_kernel, (n_frames, 1, 1),
        (
            tile_stats, meta, imeta, gt_vis_2d, scale_w_2d, hist1_all, vf_c, sw_c, gv_ov_c, sw_ov_c,
            ohem_w_buf, ohem_top_frac_buf, scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            dist_topk_k_buf, dist_topk_blend_buf, dist_min_px_buf,
            hw, t_sub, n_frames, n_tiles, int(ohem_min_pixels), int(empty_topk_pixels), int(lovasz_num_points),
        ),
        lambda: {
            "HAS_IGN": has_ign, "HAS_GT_VIS_OV": has_gv_ov, "HAS_SCALE_W_OV": has_sw_ov,
            "GUARD_OCC_HAS_VP": occ_guard_has_vp, "DO_OCC": do_occ_eff, "OHEM_VIS_ONLY": ohem_visible_only,
            "LIGHTWEIGHT": lightweight, "DO_OHEM": do_ohem, "DO_ASL": do_asl, "DO_Z": do_z,
            "DO_LOVASZ": do_lovasz, "DO_DIST": do_dist_eff, "DO_DIST_TOPK": do_dist_topk_eff,
            "BLOCK_T": block_t, "CAUSAL_FRONTIER_RAMP": causal_frontier_ramp,
            "OCC_VOID_ABSENT_GUARD": occ_void_absent_guard,
        },
        4, st, bypass,
    )

    # L0 Global DDP Denominator Sync (0 overhead when world_size == 1 or disabled!)
    if use_synced_denoms:
        synced_pack = torch.empty((4,), dtype=torch.float32, device=dev)
        if ddp_denoms_override is not None:
            synced_pack[:3].copy_(ddp_denoms_override.detach().to(device=dev, dtype=torch.float32))
        else:
            denoms3 = torch.empty((3,), dtype=torch.float32, device=dev)
            _g20d_launch_fast(
                (175, dev.index, n_frames, block_f), _g20d_sum_denoms3_kernel, (1, 1, 1),
                (meta, denoms3, n_frames),
                lambda: {"ROW_STRIDE": _META_F32_COLS, "COL_VIS": 16, "COL_FW": 15, "COL_OCC": 23, "BLOCK_F": block_f},
                4, st, bypass,
            )
            dist.all_reduce(denoms3, op=dist.ReduceOp.SUM, group=ddp_grp)
            synced_pack[:3].copy_(denoms3)
        synced_pack[3].fill_(inv_ws)
    else:
        synced_pack = torch.zeros((4,), dtype=torch.float32, device=dev)

    k_tot_lov = min(int(lovasz_num_points), hw)
    if do_lov_eff:
        if k_tot_lov >= hw:
            k_pair_cap = hw
            k_uni = 0
        else:
            k_fg = max(1, k_tot_lov // 4)
            k_bg = max(1, k_tot_lov // 2)
            k_uni = max(0, k_tot_lov - k_fg - k_bg)
            k_pair_cap = k_fg + k_bg + _LOV_SLACK
        lov_key64 = torch.zeros((n_frames, k_lov_cap), dtype=torch.int64, device=dev)
    else:
        k_pair_cap = 0
        k_uni = 0
        lov_key64 = di32

    need_pass2 = need_ohem_hist or do_z or do_lov_eff or do_dist_topk_eff
    if need_pass2:
        tile_ohem_ab = (
            _get_scratch("g20d_tile_ohem_ab", (n_frames, n_tiles, 2), torch.float32, dev, st, use_cache=uc)
            if need_ohem_hist
            else df32
        )
        tile_emp_ab = (
            _get_scratch("g20d_tile_emp_ab", (n_frames, n_tiles, 3), torch.float32, dev, st, use_cache=uc)
            if do_z
            else df32
        )
        tile_dist_ab = (
            _get_scratch("g20d_tile_dist_ab", (n_frames, n_tiles), torch.float32, dev, st, use_cache=uc)
            if do_dist_topk_eff
            else df32
        )
        hist2_all = (
            _get_scratch(
                "g20d_hist2", (5 if do_dist_topk_eff else 4, n_frames, _NBINS), torch.int32, dev, st, zero=True, use_cache=uc
            )
            if (need_ohem_hist or need_z_hist or do_dist_topk_eff)
            else di32
        )

        _g20d_launch_fast(
            (18, base_k), _g20d_pass2_refine_extract_kernel, (gx, gy, n_frames),
            (
                logits_sub, targets_sub, ign_sub, vf_c, band_u8, dist_clean_u8, dist_sub, occ_c, meta, imeta,
                tile_ohem_ab, tile_emp_ab, tile_dist_ab, hist2_all, lov_key64,
                pos_w_buf, bd_w_buf, ls_buf, emp_margin_buf, emp_tau_buf,
                dist_margin_buf, dist_gamma_buf, lov_seed_buf, seed_i,
                h, w, t_sub, n_frames, n_tiles, k_pair_cap, k_lov_cap,
                slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw, sdb, sdt, sdh, sdw,
            ),
            lambda: {
                "HAS_IGN": has_ign, "HAS_BAND": has_band, "NEED_OHEM_BAND": need_ohem_band,
                "IS_SOFT_TARGETS": is_soft_targets, "USE_LABEL_SMOOTH": eff_use_ls,
                "DO_OHEM": need_ohem_hist, "DO_Z": do_z, "DO_JOINT_EMPTY": do_jemp_eff,
                "USE_EMP_SOFTCAP": use_emp_softcap,
                "DO_LOVASZ": do_lov_eff, "LOV_ERROR_ORDERED": lovasz_error_ordered,
                "DO_DIST_TOPK": do_dist_topk_eff, "DIST_R0": dist_r0,
                "USE_INT_SEED": use_int_seed, "BH": BH, "BW": BW,
            },
            _G20D_TUNE["pass2"][0], st, bypass,
            maxnreg=(255 if (do_jemp_eff or (do_dist_topk_eff and use_emp_softcap)) else _G20D_TUNE["pass2"][1]),
        )

        if do_ohem or do_z or do_dist_topk_eff:
            is_fp32_z = logits_sub.dtype not in (torch.bfloat16, torch.float16)
            _g20d_launch_fast(
                (19, base_k), _g20d_resolve_l2_kernel, (n_frames, 1, 1),
                (
                    meta, imeta, tile_ohem_ab, tile_emp_ab, tile_dist_ab, hist2_all, occ_c,
                    bd_w_buf, emp_margin_buf, emp_tau_buf, dist_min_px_buf, n_frames, n_tiles,
                ),
                lambda: {
                    "DO_OHEM": do_ohem, "NEED_OHEM_BAND": need_ohem_band, "DO_Z": do_z,
                    "DO_JOINT_EMPTY": do_jemp_eff, "USE_EMP_SOFTCAP": use_emp_softcap,
                    "DO_DIST_TOPK": do_dist_topk_eff, "HAS_IGN": has_ign,
                    "IS_FP32_Z": is_fp32_z, "BLOCK_T": block_t,
                },
                4, st, bypass,
            )
    elif do_ohem:
        _g20d_launch_fast(
            (20, base_k), _g20d_resolve_l2_kernel, (n_frames, 1, 1),
            (meta, imeta, df32, df32, df32, di32, occ_c, bd_w_buf, emp_margin_buf, emp_tau_buf, dist_min_px_buf, n_frames, n_tiles),
            lambda: {
                "DO_OHEM": True, "NEED_OHEM_BAND": False, "DO_Z": False,
                "DO_JOINT_EMPTY": False, "USE_EMP_SOFTCAP": False, "DO_DIST_TOPK": False,
                "HAS_IGN": False, "IS_FP32_Z": True, "BLOCK_T": block_t,
            },
            4, st, bypass,
        )

    if do_lov_eff:
        if k_uni > 0:
            uni_stride = _find_coprime_stride(hw)
            _g20d_launch_fast(
                (21, base_k), _q4_lovasz_uni_fill_kernel, (triton.cdiv(k_uni, 256), n_frames, 1),
                (
                    logits_sub, targets_sub, ign_sub, vf_c, meta, imeta, lov_key64, lov_seed_buf, seed_i,
                    h, w, t_sub, k_pair_cap, k_uni, k_lov_cap, uni_stride,
                    slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw,
                ),
                lambda: {
                    "HAS_IGN": has_ign, "IS_SOFT_TARGETS": is_soft_targets,
                    "LOV_ERROR_ORDERED": lovasz_error_ordered, "USE_INT_SEED": use_int_seed, "BLOCK_U": 256,
                },
                4, st, bypass,
            )
        key_sorted = torch.sort(lov_key64, dim=-1, descending=True).values
        del lov_key64
        frame_lov = _get_scratch("g20d_frame_lov", (n_frames,), torch.float32, dev, st, use_cache=uc)
        lov_dz_sorted = torch.empty((n_frames, k_lov_cap), dtype=torch.float32, device=dev)
        lov_idx_sorted = torch.empty((n_frames, k_lov_cap), dtype=torch.int32, device=dev)
        _g20d_launch_fast(
            (22, base_k), _q4_lovasz_sym_key64_kernel, (n_frames, 1, 1),
            (key_sorted, imeta, frame_lov, lov_dz_sorted, lov_idx_sorted, k_lov_cap),
            lambda: {"BLOCK_K": 1024},
            4, st, bypass,
        )
        del key_sorted
    else:
        frame_lov = df32
        lov_idx_sorted = torch.empty((1, 1), dtype=torch.int32, device=dev)
        lov_dz_sorted = torch.empty((1, 1), dtype=torch.float32, device=dev)

    losses9 = torch.empty((9,), dtype=torch.float32, device=dev)
    _g20d_launch_fast(
        (23, base_k), _g20d_reduce_losses9_kernel, (1, 1, 1),
        (
            meta, frame_lov, occ_c, w9_ptr, synced_pack, losses9, tot_ptr,
            tv_alpha_buf, tv_beta_buf, tv_gamma_buf, bd_tv_alpha_buf, bd_tv_beta_buf, bd_tv_gamma_buf,
            dice_eps_buf, occ_pw_buf, occ_fg_pos_buf, occ_fg_neg_buf,
            occ_ia_alpha_buf, occ_ia_min_buf, occ_vfl_floor_buf, occ_vfl_alpha_buf, occ_iou_eps_buf,
            dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
            float(inv_ws), n_frames,
        ),
        lambda: {
            "DO_OHEM": do_ohem, "OHEM_VIS_ONLY": ohem_visible_only,
            "DO_LOVASZ": do_lov_eff, "DO_TVERSKY": do_tversky, "DO_BD_TVERSKY": need_bd_tv,
            "DO_EMPTY": do_empty, "DO_JOINT_EMPTY": do_jemp_eff,
            "DO_DIST": do_dist_eff, "DO_DIST_TOPK": do_dist_topk_eff,
            "DO_OCC": do_occ_eff, "DO_OCC_FOCAL": do_occ_focal, "OCC_MODE_ID": int(occ_mode_id),
            "DO_ASL": do_asl, "ASL_VIS_ONLY": asl_visible_only,
            "USE_SYNCED_DENOMS": use_synced_denoms, "COMPUTE_TOTAL": compute_total,
            "MULTI_PASS_F": (n_frames > 1024), "BLOCK_F": 256 if (n_frames > 1024) else block_f,
        },
        4, st, bypass,
    )
    return losses9, gt_vis_2d, scale_w_2d, meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8, synced_pack


def _exec_g20d_pixel_core_bwd(
    grad_losses9: torch.Tensor,
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    ign_sub: torch.Tensor,
    has_ign: bool,
    occ_sub: torch.Tensor,
    has_occ: bool,
    dist_sub: torch.Tensor,
    has_dist: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    has_gv_ov: bool,
    scale_w_ov: torch.Tensor,
    has_sw_ov: bool,
    meta: torch.Tensor,
    imeta: torch.Tensor,
    band_u8: torch.Tensor,
    lov_idx_sorted: torch.Tensor,
    lov_dz_sorted: torch.Tensor,
    dist_clean_u8: torch.Tensor,
    synced_pack: torch.Tensor,
    ohem_w_buf: torch.Tensor,
    ohem_top_frac_buf: torch.Tensor,
    pos_w_buf: torch.Tensor,
    bd_w_buf: torch.Tensor,
    ls_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor,
    tv_beta_buf: torch.Tensor,
    tv_gamma_buf: torch.Tensor,
    bd_tv_alpha_buf: torch.Tensor,
    bd_tv_beta_buf: torch.Tensor,
    bd_tv_gamma_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor,
    emp_margin_buf: torch.Tensor,
    emp_tau_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor,
    scale_ref_buf: torch.Tensor,
    scale_min_buf: torch.Tensor,
    scale_max_buf: torch.Tensor,
    dist_margin_buf: torch.Tensor,
    dist_gamma_buf: torch.Tensor,
    dist_min_px_buf: torch.Tensor,
    dist_topk_k_buf: torch.Tensor,
    dist_topk_blend_buf: torch.Tensor,
    occ_pw_buf: torch.Tensor,
    occ_fg_pos_buf: torch.Tensor,
    occ_fg_neg_buf: torch.Tensor,
    occ_ia_alpha_buf: torch.Tensor,
    occ_ia_min_buf: torch.Tensor,
    occ_vfl_floor_buf: torch.Tensor,
    occ_vfl_alpha_buf: torch.Tensor,
    occ_iou_eps_buf: torch.Tensor,
    asl_alpha_buf: torch.Tensor,
    asl_gp_buf: torch.Tensor,
    asl_gn_buf: torch.Tensor,
    asl_m_buf: torch.Tensor,
    asl_eps1_buf: torch.Tensor,
    ohem_min_pixels: int,
    boundary_radius: int,
    empty_topk_pixels: int,
    lovasz_num_points: int,
    dist_guard_radius: int,
    lovasz_error_ordered: bool,
    do_ohem: bool,
    ohem_visible_only: bool,
    enable_boundary: bool,
    use_ohem_ls: bool,
    do_tversky: bool,
    do_bd_tversky: bool,
    do_empty: bool,
    do_joint_empty: bool,
    use_emp_softcap: bool,
    do_lovasz: bool,
    do_dist: bool,
    do_dist_topk: bool,
    do_occ: bool,
    do_occ_focal: bool,
    occ_mode_id: int,
    occ_guard_has_vp: bool,
    do_asl: bool,
    asl_visible_only: bool,
    asl_use_boundary_weight: bool,
    use_asl_margin: bool,
    sync_ddp_denoms: bool,
    ddp_group_name: str,
    is_soft_targets: bool,
    lightweight: bool,
    *,
    causal_frontier_ramp: bool = False,
    occ_void_absent_guard: bool = False,
    eff_w9_buf: torch.Tensor | None = None,
    d_logits_out: torch.Tensor | None = None,
    d_occ_out: torch.Tensor | None = None,
    write_full_occ: bool = False,
    ddp_world_size_override: int = 0,
    stream: int = 0,
    use_cache: bool | None = None,
    compiling: bool | None = None,
    trust_bufs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, t_sub, _, h, w = logits_sub.shape
    dev = logits_sub.device
    n_frames = bsz * t_sub
    dist_r = max(0, int(dist_guard_radius))
    do_dist_eff = bool(do_dist and has_dist)
    do_dist_topk_eff = bool(do_dist_eff and do_dist_topk and (not lightweight))
    do_occ_eff = bool(do_occ and has_occ)
    use_w9_scale = eff_w9_buf is not None
    if n_frames == 0:
        dl = d_logits_out if d_logits_out is not None else torch.zeros(logits_sub.shape, dtype=logits_sub.dtype, device=dev)
        do = d_occ_out if d_occ_out is not None else torch.zeros(occ_sub.shape, dtype=occ_sub.dtype, device=dev)
        return dl, do

    if not logits_sub.is_cuda:
        g9_ref = (grad_losses9.detach().float() * eff_w9_buf.detach().float()) if use_w9_scale else grad_losses9
        dl_ref, do_ref = _ref_g20d_pixel_core_bwd(
            g9_ref, logits_sub, targets_sub, ign_sub, has_ign, occ_sub, has_occ,
            dist_sub, has_dist, vf_sub, sw, gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov, synced_pack,
            ohem_w_buf, ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf,
            tv_alpha_buf, tv_beta_buf, tv_gamma_buf, bd_tv_alpha_buf, bd_tv_beta_buf, bd_tv_gamma_buf,
            dice_eps_buf, emp_margin_buf, emp_tau_buf,
            scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
            occ_pw_buf, occ_fg_pos_buf, occ_fg_neg_buf, occ_ia_alpha_buf, occ_ia_min_buf,
            occ_vfl_floor_buf, occ_vfl_alpha_buf, occ_iou_eps_buf,
            asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
            ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_r,
            lovasz_error_ordered, do_ohem, ohem_visible_only, enable_boundary, use_ohem_ls,
            do_tversky, do_bd_tversky, do_empty, do_joint_empty, use_emp_softcap,
            do_lovasz, do_dist_eff, do_dist_topk_eff, do_occ_eff, do_occ_focal, occ_mode_id,
            occ_guard_has_vp, do_asl, asl_visible_only, asl_use_boundary_weight,
            is_soft_targets, lightweight,
            causal_frontier_ramp=causal_frontier_ramp,
            occ_void_absent_guard=occ_void_absent_guard,
            lov_idx_sorted=lov_idx_sorted, lov_dz_sorted=lov_dz_sorted,
        )
        if d_logits_out is not None:
            d_logits_out.copy_(dl_ref)
            dl_ref = d_logits_out
        if d_occ_out is not None:
            if write_full_occ:
                d_occ_out[:, 0].zero_()
                if d_occ_out.ndim == 3:
                    d_occ_out[:, 1:, 0].copy_(do_ref)
                else:
                    d_occ_out[:, 1:].copy_(do_ref)
            else:
                d_occ_out.copy_(do_ref)
            do_ref = d_occ_out
        return dl_ref, do_ref

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    uc = _can_use_cache(dev, comp) if use_cache is None else use_cache
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    df32, _, _ = _get_dummies(dev, use_cache=uc)
    BH, BW = 16, 128
    gx, gy = triton.cdiv(w, BW), triton.cdiv(h, BH)
    block_f = min(1024, _pad_pow2(n_frames, 16))

    need_ohem_band = (
        (not lightweight) and do_ohem and enable_boundary and min(h, w) >= max(32, 2 * boundary_radius + 1)
    )
    need_asl_band = (
        (not lightweight)
        and do_asl
        and asl_use_boundary_weight
        and enable_boundary
        and min(h, w) >= max(32, 2 * boundary_radius + 1)
    )
    need_bd_tv = (not lightweight) and do_bd_tversky and min(h, w) >= (2 * boundary_radius + 1)
    has_band = need_ohem_band or need_asl_band or need_bd_tv
    do_jemp_eff = bool(do_joint_empty and has_occ)
    do_z = bool(do_empty or do_jemp_eff)
    do_lov_eff = bool(do_lovasz and (not lightweight) and (lov_idx_sorted.shape[0] == n_frames))
    eff_use_ls = bool(do_ohem and use_ohem_ls and (not is_soft_targets))
    dist_r0 = bool(do_dist_eff and (dist_r == 0))

    use_synced_denoms = False
    inv_ws = 1.0
    if ddp_world_size_override > 0:
        use_synced_denoms = True
        inv_ws = 1.0 / float(ddp_world_size_override)
    elif sync_ddp_denoms and dist.is_available() and dist.is_initialized():
        ws = dist.get_world_size(_resolve_ddp_group(ddp_group_name))
        if ws > 1:
            use_synced_denoms = True
            inv_ws = 1.0 / float(ws)

    vf_c = _as_f32_flat_contig(vf_sub, n_frames)
    occ_c = _as_f32_flat_contig(occ_sub, n_frames) if has_occ else df32
    if use_w9_scale:
        g9_c = grad_losses9 if (grad_losses9.dtype is torch.float32 and grad_losses9.is_contiguous()) else grad_losses9.contiguous().float()
        w9_ptr = eff_w9_buf
    else:
        g9_c = _as_f32_flat_contig(grad_losses9, 9)
        w9_ptr = df32

    d_logits = (
        d_logits_out
        if d_logits_out is not None
        else torch.empty(logits_sub.shape, dtype=logits_sub.dtype, device=dev, memory_format=torch.contiguous_format)
    )
    write_occ = has_occ and ((d_occ_out is not None) or (not write_full_occ))
    if write_occ:
        d_occ = (
            d_occ_out
            if d_occ_out is not None
            else torch.empty(occ_sub.shape, dtype=occ_sub.dtype, device=dev, memory_format=torch.contiguous_format)
        )
    else:
        d_occ = torch.zeros(occ_sub.shape, dtype=occ_sub.dtype, device=dev) if d_occ_out is None else d_occ_out

    slb, slt, _, slh, slw = logits_sub.stride()
    stb, stt, _, sth, stw = targets_sub.stride()
    dlb, dlt, _, dlh, dlw = d_logits.stride()
    if has_ign:
        sib, sit, _, sih, siw = ign_sub.stride()
    else:
        sib = sit = sih = siw = 0
    if dist_r0:
        sdb, sdt, _, sdh, sdw = dist_sub.stride()
    else:
        sdb = sdt = sdh = sdw = 0

    if trust_bufs:
        ptr_or = (
            logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr() | dist_sub.data_ptr()
            | d_logits.data_ptr() | vf_c.data_ptr() | occ_c.data_ptr() | g9_c.data_ptr() | d_occ.data_ptr()
        )
        std_bufs = True
    else:
        ptr_or = (
            logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr() | dist_sub.data_ptr()
            | d_logits.data_ptr() | d_occ.data_ptr() | vf_c.data_ptr() | occ_c.data_ptr() | g9_c.data_ptr()
            | w9_ptr.data_ptr() | meta.data_ptr() | imeta.data_ptr() | band_u8.data_ptr()
            | lov_idx_sorted.data_ptr() | lov_dz_sorted.data_ptr() | dist_clean_u8.data_ptr() | synced_pack.data_ptr()
            | pos_w_buf.data_ptr() | bd_w_buf.data_ptr() | ls_buf.data_ptr()
            | tv_alpha_buf.data_ptr() | tv_beta_buf.data_ptr() | tv_gamma_buf.data_ptr()
            | bd_tv_alpha_buf.data_ptr() | bd_tv_beta_buf.data_ptr() | bd_tv_gamma_buf.data_ptr()
            | dice_eps_buf.data_ptr() | emp_margin_buf.data_ptr() | emp_tau_buf.data_ptr()
            | dist_margin_buf.data_ptr() | dist_gamma_buf.data_ptr() | dist_min_px_buf.data_ptr()
            | dist_topk_k_buf.data_ptr() | dist_topk_blend_buf.data_ptr()
            | occ_pw_buf.data_ptr() | occ_fg_pos_buf.data_ptr() | occ_fg_neg_buf.data_ptr()
            | occ_ia_alpha_buf.data_ptr() | occ_ia_min_buf.data_ptr()
            | occ_vfl_floor_buf.data_ptr() | occ_vfl_alpha_buf.data_ptr() | occ_iou_eps_buf.data_ptr()
            | asl_alpha_buf.data_ptr() | asl_gp_buf.data_ptr() | asl_gn_buf.data_ptr()
            | asl_m_buf.data_ptr() | asl_eps1_buf.data_ptr()
        )
        std_bufs = all(
            b.dtype is torch.float32
            for b in (
                pos_w_buf, bd_w_buf, ls_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf,
                bd_tv_alpha_buf, bd_tv_beta_buf, bd_tv_gamma_buf, dice_eps_buf, emp_margin_buf, emp_tau_buf,
                dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_blend_buf,
                occ_pw_buf, occ_fg_pos_buf, occ_fg_neg_buf, occ_ia_alpha_buf, occ_ia_min_buf,
                occ_vfl_floor_buf, occ_vfl_alpha_buf, occ_iou_eps_buf,
                asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf, w9_ptr, synced_pack,
            )
        ) and (dist_topk_k_buf.dtype is torch.int32)
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0) or (not std_bufs)

    k_cap = int(lov_idx_sorted.shape[1]) if do_lov_eff else 0
    flags_bits = (
        int(has_ign) | (int(has_band) << 1) | (int(need_ohem_band) << 2) | (int(need_bd_tv) << 3)
        | (int(eff_use_ls) << 4) | (int(do_ohem) << 5) | (int(do_tversky) << 6) | (int(do_z) << 7)
        | (int(do_jemp_eff) << 8) | (int(do_dist_eff) << 9) | (int(dist_r0) << 10) | (int(do_lov_eff) << 11)
        | (int(do_empty) << 12) | (int(do_occ_eff) << 13) | (int(do_occ_focal) << 14)
        | (int(use_w9_scale) << 15) | (int(write_full_occ) << 16) | (int(write_occ) << 17)
        | (int(do_dist_topk_eff) << 18) | (int(ohem_visible_only) << 19) | (int(use_emp_softcap) << 20)
        | (int(do_asl) << 21) | (int(asl_visible_only) << 22) | (int(need_asl_band) << 23)
        | (int(use_asl_margin) << 24) | (int(use_synced_denoms) << 25) | (int(occ_mode_id) << 26)
    )
    base_k = (
        dev.index, logits_sub.dtype, targets_sub.dtype, ign_sub.dtype, dist_sub.dtype,
        d_logits.dtype, d_occ.dtype, bsz, t_sub, h, w, k_cap,
        slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw, sdb, sdt, sdh, sdw,
        dlb, dlt, dlh, dlw, flags_bits,
    )

    coeffs = _get_scratch("g20d_coeffs", (n_frames, 16), torch.float32, dev, st, use_cache=uc)
    _g20d_launch_fast(
        (24, base_k), _g20d_bwd_prep_scalars_kernel, (1, 1, 1),
        (
            meta, imeta, occ_c, g9_c, w9_ptr, synced_pack, coeffs, d_occ,
            tv_alpha_buf, tv_beta_buf, tv_gamma_buf, bd_tv_alpha_buf, bd_tv_beta_buf, bd_tv_gamma_buf,
            dice_eps_buf, occ_pw_buf, occ_fg_pos_buf, occ_fg_neg_buf,
            occ_ia_alpha_buf, occ_ia_min_buf, occ_vfl_floor_buf, occ_vfl_alpha_buf, occ_iou_eps_buf,
            dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
            float(inv_ws), n_frames, t_sub,
        ),
        lambda: {
            "DO_OHEM": do_ohem, "OHEM_VIS_ONLY": ohem_visible_only,
            "DO_LOVASZ": do_lov_eff, "DO_TVERSKY": do_tversky, "DO_BD_TVERSKY": need_bd_tv,
            "DO_EMPTY": do_empty, "DO_JOINT_EMPTY": do_jemp_eff,
            "DO_DIST": do_dist_eff, "DO_DIST_TOPK": do_dist_topk_eff,
            "DO_OCC": do_occ_eff, "DO_OCC_FOCAL": do_occ_focal, "OCC_MODE_ID": int(occ_mode_id),
            "DO_ASL": do_asl, "ASL_VIS_ONLY": asl_visible_only,
            "USE_SYNCED_DENOMS": use_synced_denoms, "USE_W9_SCALE": use_w9_scale,
            "WRITE_FULL_OCC": write_full_occ, "WRITE_OCC": write_occ,
            "MULTI_PASS_F": (n_frames > 1024), "BLOCK_F": 256 if (n_frames > 1024) else block_f,
        },
        4, st, bypass,
    )

    _g20d_launch_fast(
        (25, base_k), _g20d_pixel_bwd_fused_kernel, (gx, gy, n_frames),
        (
            logits_sub, targets_sub, ign_sub, vf_c, band_u8, dist_clean_u8, dist_sub, occ_c,
            meta, imeta, coeffs, d_logits,
            pos_w_buf, bd_w_buf, ls_buf, emp_margin_buf, emp_tau_buf, dist_margin_buf, dist_gamma_buf,
            asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
            h, w, t_sub, slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw, sdb, sdt, sdh, sdw,
            dlb, dlt, dlh, dlw,
        ),
        lambda: {
            "HAS_IGN": has_ign, "HAS_BAND": has_band, "NEED_OHEM_BAND": need_ohem_band,
            "NEED_BD_TVERSKY": need_bd_tv, "USE_LABEL_SMOOTH": eff_use_ls,
            "DO_OHEM": do_ohem, "DO_ASL": do_asl, "NEED_ASL_BAND": need_asl_band,
            "USE_ASL_MARGIN": use_asl_margin, "DO_TVERSKY": do_tversky, "DO_Z": do_z,
            "DO_JOINT_EMPTY": do_jemp_eff, "USE_EMP_SOFTCAP": use_emp_softcap,
            "DO_DIST": do_dist_eff, "DO_DIST_TOPK": do_dist_topk_eff,
            "DIST_R0": dist_r0, "BH": BH, "BW": BW,
        },
        _G20D_TUNE["pixel_bwd"][0], st, bypass, maxnreg=_G20D_TUNE["pixel_bwd"][1],
    )

    if do_lov_eff:
        _g20d_launch_fast(
            (26, base_k), _g20d_lovasz_nonatomic_scatter_kernel, (triton.cdiv(k_cap, 256), n_frames, 1),
            (d_logits, lov_idx_sorted, lov_dz_sorted, coeffs, t_sub, dlb, dlt, k_cap),
            lambda: {"BLOCK_K": 256},
            4, st, bypass,
        )

    return d_logits, d_occ


def _exec_g20d_lw_v2_fwd(
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    ign_sub: torch.Tensor,
    has_ign: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    has_gv_ov: bool,
    scale_w_ov: torch.Tensor,
    has_sw_ov: bool,
    ohem_w_buf: torch.Tensor,
    pos_w_buf: torch.Tensor,
    ls_buf: torch.Tensor,
    asl_w_buf: torch.Tensor,
    asl_alpha_buf: torch.Tensor,
    asl_gp_buf: torch.Tensor,
    asl_gn_buf: torch.Tensor,
    asl_m_buf: torch.Tensor,
    asl_eps1_buf: torch.Tensor,
    tv_w_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor,
    tv_beta_buf: torch.Tensor,
    tv_gamma_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor,
    emp_w_buf: torch.Tensor,
    emp_margin_buf: torch.Tensor,
    emp_tau_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor,
    scale_ref_buf: torch.Tensor,
    scale_min_buf: torch.Tensor,
    scale_max_buf: torch.Tensor,
    empty_topk_pixels: int,
    do_ohem: bool,
    ohem_visible_only: bool,
    use_ohem_ls: bool,
    do_asl: bool,
    asl_visible_only: bool,
    use_asl_margin: bool,
    do_tversky: bool,
    do_empty: bool,
    use_emp_softcap: bool,
    sync_ddp_denoms: bool,
    ddp_group_name: str,
    is_soft_targets: bool,
    *,
    outer_w_buf: torch.Tensor | None = None,
    outer_scale: float = 1.0,
    weighted_out: torch.Tensor | None = None,
    ddp_denoms_override: torch.Tensor | None = None,
    ddp_world_size_override: int = 0,
    stream: int = 0,
    use_cache: bool | None = None,
    compiling: bool | None = None,
    trust_bufs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, t_sub, _, h, w = logits_sub.shape
    dev = logits_sub.device
    n_frames = bsz * t_sub
    hw = h * w
    use_outer_w = (outer_w_buf is not None) and (weighted_out is not None)

    if n_frames == 0 or (not logits_sub.is_cuda):
        df = torch.zeros((1,), dtype=torch.float32, device=dev)
        di = torch.zeros((1,), dtype=torch.int32, device=dev)
        with torch.no_grad():
            l9, _, _, sp, _, _ = _ref_g20d_pixel_core_fwd(
                logits_sub.detach(), targets_sub.detach(), ign_sub.detach(), has_ign,
                df, False, df, False, vf_sub.detach(), sw.detach(),
                gt_vis_ov.detach(), has_gv_ov, scale_w_ov.detach(), has_sw_ov,
                ohem_w_buf, df, pos_w_buf, df, ls_buf,
                tv_alpha_buf, tv_beta_buf, tv_gamma_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf,
                dice_eps_buf, emp_margin_buf, emp_tau_buf,
                scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
                df, df, df, di, df, df, df, df, df, df, df, df, df,
                asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
                hw, 1, empty_topk_pixels, 1, 0, False,
                do_ohem, ohem_visible_only, False, use_ohem_ls, do_tversky, False,
                do_empty, False, use_emp_softcap, False, False, False, False, False, 0, True,
                do_asl, asl_visible_only, False, sync_ddp_denoms, ddp_group_name,
                is_soft_targets, True,
                ddp_denoms_override=ddp_denoms_override,
                ddp_world_size_override=ddp_world_size_override,
            )
            loss = (
                (ohem_w_buf.detach().float() * l9[0] if do_ohem else 0.0)
                + (tv_w_buf.detach().float() * l9[2] if do_tversky else 0.0)
                + (emp_w_buf.detach().float() * l9[4] if do_empty else 0.0)
                + (asl_w_buf.detach().float() * l9[8] if do_asl else 0.0)
            )
            if not isinstance(loss, torch.Tensor):
                loss = torch.zeros((), dtype=torch.float32, device=dev)
            if use_outer_w:
                assert outer_w_buf is not None and weighted_out is not None
                weighted_out.copy_(loss * (outer_w_buf.detach().float() * float(outer_scale)))
        return (
            loss.reshape(()).contiguous(),
            torch.zeros((n_frames, 16), dtype=torch.float32, device=dev),
            torch.zeros((n_frames, 6), dtype=torch.int32, device=dev),
            torch.zeros((n_frames, 8), dtype=torch.float32, device=dev),
            sp,
        )

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    uc = _can_use_cache(dev, comp) if use_cache is None else use_cache
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    df32, di32, _ = _get_dummies(dev, use_cache=uc)
    BH = 16 if h >= 16 else 8
    BW = 128 if w >= 64 else (32 if w >= 16 else 16)
    gx, gy = triton.cdiv(w, BW), triton.cdiv(h, BH)
    n_tiles = gx * gy
    block_t = min(1024, _pad_pow2(n_tiles, 16))
    block_f = min(1024, _pad_pow2(n_frames, 16))

    vf_c = _as_f32_flat_contig(vf_sub, n_frames)
    sw_c = _as_f32_flat_contig(sw, bsz)
    gv_ov_c = _as_f32_flat_contig(gt_vis_ov, n_frames) if has_gv_ov else df32
    sw_ov_c = _as_f32_flat_contig(scale_w_ov, n_frames) if has_sw_ov else df32
    slb, slt, _, slh, slw = logits_sub.stride()
    stb, stt, _, sth, stw = targets_sub.stride()
    if has_ign:
        sib, sit, _, sih, siw = ign_sub.stride()
    else:
        sib = sit = sih = siw = 0

    eff_use_ls = bool(do_ohem and use_ohem_ls and (not is_soft_targets))
    k_emp_eff = min(max(1, empty_topk_pixels), hw)
    compute_full_emp = bool(do_empty and (k_emp_eff >= hw))
    need_z_hist = bool(do_empty and (k_emp_eff < hw))
    ow_ptr = outer_w_buf if use_outer_w else df32
    wo_ptr = weighted_out if use_outer_w else df32

    use_synced_denoms = False
    inv_ws = 1.0
    ddp_grp = None
    if ddp_denoms_override is not None and ddp_world_size_override > 0:
        use_synced_denoms = True
        inv_ws = 1.0 / float(ddp_world_size_override)
    elif sync_ddp_denoms and dist.is_available() and dist.is_initialized():
        ddp_grp = _resolve_ddp_group(ddp_group_name)
        ws = dist.get_world_size(ddp_grp)
        if ws > 1:
            use_synced_denoms = True
            inv_ws = 1.0 / float(ws)

    if trust_bufs:
        ptr_or = logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr() | vf_c.data_ptr() | sw_c.data_ptr()
        std_bufs = True
    else:
        ptr_or = (
            logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr()
            | vf_c.data_ptr() | sw_c.data_ptr() | gv_ov_c.data_ptr() | sw_ov_c.data_ptr()
            | ohem_w_buf.data_ptr() | pos_w_buf.data_ptr() | ls_buf.data_ptr()
            | asl_w_buf.data_ptr() | asl_alpha_buf.data_ptr() | asl_gp_buf.data_ptr()
            | asl_gn_buf.data_ptr() | asl_m_buf.data_ptr() | asl_eps1_buf.data_ptr()
            | tv_w_buf.data_ptr() | tv_alpha_buf.data_ptr() | tv_beta_buf.data_ptr() | tv_gamma_buf.data_ptr()
            | dice_eps_buf.data_ptr() | emp_w_buf.data_ptr() | emp_margin_buf.data_ptr() | emp_tau_buf.data_ptr()
            | scale_beta_buf.data_ptr() | scale_ref_buf.data_ptr() | scale_min_buf.data_ptr() | scale_max_buf.data_ptr()
            | ow_ptr.data_ptr() | wo_ptr.data_ptr()
        )
        std_bufs = all(
            b.dtype is torch.float32
            for b in (
                ohem_w_buf, pos_w_buf, ls_buf, asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
                tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf, emp_w_buf, emp_margin_buf, emp_tau_buf,
                scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf, ow_ptr,
            )
        )
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0) or (not std_bufs)

    flags_bits = (
        int(has_ign) | (int(has_gv_ov) << 1) | (int(has_sw_ov) << 2) | (int(eff_use_ls) << 3)
        | (int(do_ohem) << 4) | (int(ohem_visible_only) << 5) | (int(do_asl) << 6) | (int(asl_visible_only) << 7)
        | (int(use_asl_margin) << 8) | (int(do_tversky) << 9) | (int(do_empty) << 10)
        | (int(compute_full_emp) << 11) | (int(use_emp_softcap) << 12) | (int(use_synced_denoms) << 13)
        | (int(use_outer_w) << 14)
    )
    base_k = (
        dev.index, logits_sub.dtype, targets_sub.dtype, ign_sub.dtype,
        bsz, t_sub, h, w, slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw,
        int(empty_topk_pixels), flags_bits,
    )

    if eff_use_ls:
        if has_gv_ov:
            gt_vis_in = gv_ov_c
        else:
            tile_fg = _get_scratch("g20d_lw_tile_fg", (n_frames, n_tiles), torch.float32, dev, st, use_cache=uc)
            _g20d_launch_fast(
                (30, base_k), _g20d_pre_fg_tile_kernel, (gx, gy, n_frames),
                (targets_sub, ign_sub, vf_c, tile_fg, h, w, t_sub, n_tiles, stb, stt, sth, stw, sib, sit, sih, siw),
                lambda: {"HAS_IGN": has_ign, "BH": BH, "BW": BW},
                4, st, bypass,
            )
            gt_vis_in = _get_scratch("g20d_lw_gt_vis_in", (n_frames,), torch.float32, dev, st, use_cache=uc)
            _g20d_launch_fast(
                (31, base_k), _q4_pre_fg_reduce_kernel, (n_frames, 1, 1),
                (tile_fg, gt_vis_in, n_tiles),
                lambda: {"BLOCK_T": block_t},
                4, st, bypass,
            )
    else:
        gt_vis_in = df32

    tile_stats = _get_scratch("g20d_lw_tile_stats", (n_frames, n_tiles, 10), torch.float32, dev, st, use_cache=uc)
    hist_z1 = _get_scratch("g20d_lw_hist_z1", (n_frames, _NBINS), torch.int32, dev, st, zero=True, use_cache=uc) if need_z_hist else di32

    _g20d_launch_fast(
        (32, base_k), _g20d_lw_fwd_tile_kernel, (gx, gy, n_frames),
        (
            logits_sub, targets_sub, ign_sub, vf_c, gt_vis_in, tile_stats, hist_z1,
            pos_w_buf, ls_buf, emp_margin_buf, emp_tau_buf,
            asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
            h, w, t_sub, n_tiles, slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw,
        ),
        lambda: {
            "HAS_IGN": has_ign, "DO_OHEM": do_ohem, "USE_LABEL_SMOOTH": eff_use_ls,
            "DO_ASL": do_asl, "USE_ASL_MARGIN": use_asl_margin,
            "COMPUTE_FULL_EMP": compute_full_emp, "USE_EMP_SOFTCAP": use_emp_softcap,
            "NEED_Z_HIST": need_z_hist, "BH": BH, "BW": BW,
        },
        8, st, bypass, maxnreg=255,
    )

    lw_meta = torch.empty((n_frames, 16), dtype=torch.float32, device=dev)
    lw_imeta = torch.empty((n_frames, 6), dtype=torch.int32, device=dev)
    _g20d_launch_fast(
        (33, base_k), _g20d_lw_reduce_l1_kernel, (n_frames, 1, 1),
        (
            tile_stats, hist_z1, vf_c, sw_c, gv_ov_c, sw_ov_c,
            scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            lw_meta, lw_imeta, hw, t_sub, n_tiles, int(empty_topk_pixels),
        ),
        lambda: {
            "HAS_IGN": has_ign, "HAS_GT_VIS_OV": has_gv_ov, "HAS_SCALE_W_OV": has_sw_ov,
            "DO_EMPTY": do_empty, "DO_ASL": do_asl, "COMPUTE_FULL_EMP": compute_full_emp, "BLOCK_T": block_t,
        },
        4, st, bypass,
    )

    if use_synced_denoms:
        synced_pack = torch.empty((4,), dtype=torch.float32, device=dev)
        if ddp_denoms_override is not None:
            synced_pack[:3].copy_(ddp_denoms_override.detach().to(device=dev, dtype=torch.float32))
        else:
            denoms3 = torch.empty((3,), dtype=torch.float32, device=dev)
            _g20d_launch_fast(
                (335, dev.index, n_frames, block_f), _g20d_sum_denoms3_kernel, (1, 1, 1),
                (lw_meta, denoms3, n_frames),
                lambda: {"ROW_STRIDE": 16, "COL_VIS": 7, "COL_FW": 6, "COL_OCC": -1, "BLOCK_F": block_f},
                4, st, bypass,
            )
            dist.all_reduce(denoms3, op=dist.ReduceOp.SUM, group=ddp_grp)
            synced_pack[:3].copy_(denoms3)
        synced_pack[3].fill_(inv_ws)
    else:
        synced_pack = torch.zeros((4,), dtype=torch.float32, device=dev)

    if need_z_hist:
        tile_emp_ab = _get_scratch("g20d_lw_tile_emp_ab", (n_frames, n_tiles), torch.float32, dev, st, use_cache=uc)
        hist_z2 = _get_scratch("g20d_lw_hist_z2", (2, n_frames, _NBINS), torch.int32, dev, st, zero=True, use_cache=uc)
        _g20d_launch_fast(
            (34, base_k), _g20d_lw_emp_pass2_kernel, (gx, gy, n_frames),
            (
                logits_sub, ign_sub, vf_c, lw_imeta, tile_emp_ab, hist_z2, emp_margin_buf, emp_tau_buf,
                h, w, t_sub, n_frames, n_tiles, slb, slt, slh, slw, sib, sit, sih, siw,
            ),
            lambda: {"HAS_IGN": has_ign, "USE_EMP_SOFTCAP": use_emp_softcap, "BH": BH, "BW": BW},
            4, st, bypass,
        )
        is_fp32_z = logits_sub.dtype not in (torch.bfloat16, torch.float16)
        _g20d_launch_fast(
            (35, base_k), _g20d_lw_emp_resolve_l2_kernel, (n_frames, 1, 1),
            (lw_meta, lw_imeta, tile_emp_ab, hist_z2, emp_margin_buf, emp_tau_buf, n_frames, n_tiles),
            lambda: {"HAS_IGN": has_ign, "IS_FP32_Z": is_fp32_z, "USE_EMP_SOFTCAP": use_emp_softcap, "BLOCK_T": block_t},
            4, st, bypass,
        )

    lw_coeffs = torch.empty((n_frames, 8), dtype=torch.float32, device=dev)
    loss_out = torch.empty((), dtype=torch.float32, device=dev)
    _g20d_launch_fast(
        (36, base_k), _g20d_lw_final_reduce_kernel, (1, 1, 1),
        (
            lw_meta, lw_coeffs, synced_pack, loss_out, wo_ptr,
            ohem_w_buf, asl_w_buf, tv_w_buf, emp_w_buf,
            tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
            ow_ptr, float(outer_scale), float(inv_ws), n_frames,
        ),
        lambda: {
            "DO_OHEM": do_ohem, "OHEM_VIS_ONLY": ohem_visible_only,
            "DO_ASL": do_asl, "ASL_VIS_ONLY": asl_visible_only,
            "DO_TVERSKY": do_tversky, "DO_EMPTY": do_empty,
            "USE_SYNCED_DENOMS": use_synced_denoms, "USE_OUTER_W": use_outer_w,
            "MULTI_PASS_F": (n_frames > 1024), "BLOCK_F": 256 if (n_frames > 1024) else block_f,
        },
        4, st, bypass,
    )
    return loss_out, lw_meta, lw_imeta, lw_coeffs, synced_pack


def _exec_g20d_lw_v2_bwd(
    grad_loss: torch.Tensor,
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    ign_sub: torch.Tensor,
    has_ign: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    has_gv_ov: bool,
    scale_w_ov: torch.Tensor,
    has_sw_ov: bool,
    lw_meta: torch.Tensor,
    lw_imeta: torch.Tensor,
    lw_coeffs: torch.Tensor,
    synced_pack: torch.Tensor,
    ohem_w_buf: torch.Tensor,
    pos_w_buf: torch.Tensor,
    ls_buf: torch.Tensor,
    asl_w_buf: torch.Tensor,
    asl_alpha_buf: torch.Tensor,
    asl_gp_buf: torch.Tensor,
    asl_gn_buf: torch.Tensor,
    asl_m_buf: torch.Tensor,
    asl_eps1_buf: torch.Tensor,
    tv_w_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor,
    tv_beta_buf: torch.Tensor,
    tv_gamma_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor,
    emp_w_buf: torch.Tensor,
    emp_margin_buf: torch.Tensor,
    emp_tau_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor,
    scale_ref_buf: torch.Tensor,
    scale_min_buf: torch.Tensor,
    scale_max_buf: torch.Tensor,
    empty_topk_pixels: int,
    do_ohem: bool,
    ohem_visible_only: bool,
    use_ohem_ls: bool,
    do_asl: bool,
    asl_visible_only: bool,
    use_asl_margin: bool,
    do_tversky: bool,
    do_empty: bool,
    use_emp_softcap: bool,
    is_soft_targets: bool,
    *,
    outer_w_buf: torch.Tensor | None = None,
    outer_scale: float = 1.0,
    d_logits_out: torch.Tensor | None = None,
    stream: int = 0,
    compiling: bool | None = None,
    trust_bufs: bool = False,
) -> torch.Tensor:
    bsz, t_sub, _, h, w = logits_sub.shape
    dev = logits_sub.device
    n_frames = bsz * t_sub
    if n_frames == 0:
        return d_logits_out if d_logits_out is not None else torch.zeros(logits_sub.shape, dtype=logits_sub.dtype, device=dev)

    if not logits_sub.is_cuda:
        df = torch.zeros((1,), dtype=torch.float32, device=dev)
        di = torch.zeros((1,), dtype=torch.int32, device=dev)
        g_sc = grad_loss.detach().float() * (outer_w_buf.detach().float() * float(outer_scale) if outer_w_buf is not None else 1.0)
        g9 = torch.zeros((9,), dtype=torch.float32, device=dev)
        if do_ohem:
            g9[0] = g_sc * ohem_w_buf.detach().float()
        if do_tversky:
            g9[2] = g_sc * tv_w_buf.detach().float()
        if do_empty:
            g9[4] = g_sc * emp_w_buf.detach().float()
        if do_asl:
            g9[8] = g_sc * asl_w_buf.detach().float()
        dl, _ = _ref_g20d_pixel_core_bwd(
            g9, logits_sub, targets_sub, ign_sub, has_ign, df, False, df, False,
            vf_sub, sw, gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov, synced_pack,
            ohem_w_buf, df, pos_w_buf, df, ls_buf,
            tv_alpha_buf, tv_beta_buf, tv_gamma_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf,
            dice_eps_buf, emp_margin_buf, emp_tau_buf,
            scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            df, df, df, di, df, df, df, df, df, df, df, df, df,
            asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
            h * w, 1, empty_topk_pixels, 1, 0, False,
            do_ohem, ohem_visible_only, False, use_ohem_ls, do_tversky, False,
            do_empty, False, use_emp_softcap, False, False, False, False, False, 0, True,
            do_asl, asl_visible_only, False, is_soft_targets, True,
        )
        if d_logits_out is not None:
            d_logits_out.copy_(dl)
            return d_logits_out
        return dl

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    BH = 16 if h >= 16 else 8
    BW = 128 if w >= 64 else (32 if w >= 16 else 16)
    gx, gy = triton.cdiv(w, BW), triton.cdiv(h, BH)
    vf_c = _as_f32_flat_contig(vf_sub, n_frames)
    g_c = grad_loss if (grad_loss.dtype is torch.float32 and grad_loss.is_contiguous()) else grad_loss.contiguous().float()
    d_logits = (
        d_logits_out
        if d_logits_out is not None
        else torch.empty(logits_sub.shape, dtype=logits_sub.dtype, device=dev, memory_format=torch.contiguous_format)
    )
    slb, slt, _, slh, slw = logits_sub.stride()
    stb, stt, _, sth, stw = targets_sub.stride()
    dlb, dlt, _, dlh, dlw = d_logits.stride()
    if has_ign:
        sib, sit, _, sih, siw = ign_sub.stride()
    else:
        sib = sit = sih = siw = 0
    eff_use_ls = bool(do_ohem and use_ohem_ls and (not is_soft_targets))

    if trust_bufs:
        ptr_or = logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr() | d_logits.data_ptr() | vf_c.data_ptr() | g_c.data_ptr()
        std_bufs = True
    else:
        ptr_or = (
            logits_sub.data_ptr() | targets_sub.data_ptr() | ign_sub.data_ptr() | d_logits.data_ptr()
            | vf_c.data_ptr() | g_c.data_ptr() | lw_meta.data_ptr() | lw_imeta.data_ptr() | lw_coeffs.data_ptr()
            | pos_w_buf.data_ptr() | ls_buf.data_ptr() | emp_margin_buf.data_ptr() | emp_tau_buf.data_ptr()
            | asl_alpha_buf.data_ptr() | asl_gp_buf.data_ptr() | asl_gn_buf.data_ptr()
            | asl_m_buf.data_ptr() | asl_eps1_buf.data_ptr()
        )
        std_bufs = all(
            b.dtype is torch.float32
            for b in (pos_w_buf, ls_buf, emp_margin_buf, emp_tau_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf)
        )
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0) or (not std_bufs)

    flags_bits = (
        int(has_ign) | (int(eff_use_ls) << 1) | (int(do_ohem) << 2) | (int(do_asl) << 3)
        | (int(use_asl_margin) << 4) | (int(do_tversky) << 5) | (int(do_empty) << 6) | (int(use_emp_softcap) << 7)
    )
    base_k = (
        dev.index, logits_sub.dtype, targets_sub.dtype, ign_sub.dtype, d_logits.dtype,
        bsz, t_sub, h, w, slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw, dlb, dlt, dlh, dlw, flags_bits,
    )
    _g20d_launch_fast(
        (37, base_k), _g20d_lw_bwd_kernel, (gx, gy, n_frames),
        (
            logits_sub, targets_sub, ign_sub, vf_c, lw_meta, lw_imeta, lw_coeffs, g_c, d_logits,
            pos_w_buf, ls_buf, emp_margin_buf, emp_tau_buf,
            asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
            h, w, t_sub, slb, slt, slh, slw, stb, stt, sth, stw, sib, sit, sih, siw, dlb, dlt, dlh, dlw,
        ),
        lambda: {
            "HAS_IGN": has_ign, "USE_LABEL_SMOOTH": eff_use_ls, "DO_OHEM": do_ohem,
            "DO_ASL": do_asl, "USE_ASL_MARGIN": use_asl_margin, "DO_TVERSKY": do_tversky,
            "DO_EMPTY": do_empty, "USE_EMP_SOFTCAP": use_emp_softcap, "BH": BH, "BW": BW,
        },
        8, st, bypass, maxnreg=255,
    )
    return d_logits


def _exec_g20d_s4_unc_pass1_fwd(
    p1_sub: torch.Tensor,
    ul_sub: torch.Tensor,
    targets_full_sub: torch.Tensor,
    ign_full_sub: torch.Tensor,
    has_ign: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_sub: torch.Tensor,
    scale_w_sub: torch.Tensor,
    ohem_w_buf: torch.Tensor,
    pos_w_buf: torch.Tensor,
    asl_w_buf: torch.Tensor,
    asl_alpha_buf: torch.Tensor,
    asl_gp_buf: torch.Tensor,
    asl_gn_buf: torch.Tensor,
    asl_m_buf: torch.Tensor,
    asl_eps1_buf: torch.Tensor,
    tv_w_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor,
    tv_beta_buf: torch.Tensor,
    tv_gamma_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor,
    emp_w_buf: torch.Tensor,
    emp_margin_buf: torch.Tensor,
    emp_tau_buf: torch.Tensor,
    empty_topk_pixels: int,
    do_pass1: bool,
    do_p1_ohem: bool,
    ohem_visible_only: bool,
    do_p1_asl: bool,
    asl_visible_only: bool,
    use_asl_margin: bool,
    do_p1_tv: bool,
    do_p1_empty: bool,
    use_emp_softcap: bool,
    do_unc: bool,
    sync_ddp_denoms: bool,
    ddp_group_name: str,
    *,
    eff_s4_w2_buf: torch.Tensor | None = None,
    total_out: torch.Tensor | None = None,
    ddp_denoms_override: torch.Tensor | None = None,
    ddp_world_size_override: int = 0,
    stream: int = 0,
    use_cache: bool | None = None,
    compiling: bool | None = None,
    trust_bufs: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    bsz, t_sub, _, h4, w4 = p1_sub.shape
    dev = p1_sub.device
    n_frames = bsz * t_sub
    hw4 = h4 * w4
    hf, wf = int(targets_full_sub.shape[-2]), int(targets_full_sub.shape[-1])
    compute_total = (eff_s4_w2_buf is not None) and (total_out is not None)
    can_triton = (
        p1_sub.is_cuda and n_frames > 0 and h4 > 0 and w4 > 0
        and ((not has_ign) or (ign_full_sub.shape[-2:] == (hf, wf)))
        and (hf % h4 == 0) and (wf % w4 == 0)
        and (hf // h4 in (1, 2, 4, 8)) and (wf // w4 in (1, 2, 4, 8))
    )
    if not can_triton:
        with torch.no_grad():
            df = torch.zeros((1,), dtype=torch.float32, device=dev)
            di = torch.zeros((1,), dtype=torch.int32, device=dev)
            vf_active_s4 = (vf_sub > 0.0) & (sw.view(bsz, 1) > 0.0) if n_frames > 0 else torch.zeros((bsz, t_sub), dtype=torch.bool, device=dev)
            if has_ign and n_frames > 0:
                i_raw = ign_full_sub.detach().float()
                i_clean = torch.where(torch.isfinite(i_raw), i_raw.clamp(0.0, 1.0), torch.ones_like(i_raw))
                if i_clean.shape[-2:] == (hf, wf):
                    i_2d = i_clean.reshape(n_frames, 1, hf, wf)
                    i_full_5d = i_clean.reshape(bsz, t_sub, 1, hf, wf)
                else:
                    i_2d = F.interpolate(
                        i_clean.reshape(n_frames, 1, i_clean.shape[-2], i_clean.shape[-1]),
                        size=(hf, wf),
                        mode="nearest",
                    )
                    i_full_5d = i_2d.reshape(bsz, t_sub, 1, hf, wf)
                pix_act_full = (i_full_5d < 1.0) & vf_active_s4.view(bsz, t_sub, 1, 1, 1)
                if i_clean.shape[-2:] == (h4, w4):
                    ign_a = i_clean.reshape(bsz, t_sub, 1, h4, w4)
                elif hf >= h4 and wf >= w4 and hf % h4 == 0 and wf % w4 == 0:
                    ign_a = F.max_pool2d(i_2d, kernel_size=(hf // h4, wf // w4), stride=(hf // h4, wf // w4)).reshape(bsz, t_sub, 1, h4, w4)
                else:
                    ign_a = F.adaptive_max_pool2d(i_2d, output_size=(h4, w4)).reshape(bsz, t_sub, 1, h4, w4)
            else:
                i_clean = None
                pix_act_full = vf_active_s4.view(bsz, t_sub, 1, 1, 1).expand_as(targets_full_sub) if n_frames > 0 else None
                ign_a = df

            if n_frames > 0:
                assert pix_act_full is not None
                t_full_clean = torch.where(pix_act_full, targets_full_sub.detach().float(), torch.zeros_like(targets_full_sub, dtype=torch.float32))
                t_a = F.interpolate(
                    t_full_clean.reshape(n_frames, 1, hf, wf), size=(h4, w4), mode="area"
                ).reshape(bsz, t_sub, 1, h4, w4)
                pv_p1_f = (1.0 - ign_a) * vf_sub.view(bsz, t_sub, 1, 1, 1) if has_ign else None
                has_vp_p1 = ((pv_p1_f.sum(dim=(2, 3, 4)) > 0.0).float() * vf_sub) if pv_p1_f is not None else vf_sub
                fw_p1_loc = has_vp_p1 * sw.view(bsz, 1)
                vis_p1_loc = fw_p1_loc * gt_vis_sub.detach().float() * scale_w_sub.detach().float()
                vis_unc_loc = has_vp_p1 * gt_vis_sub.detach().float() * sw.view(bsz, 1)
            else:
                t_full_clean = targets_full_sub.detach().float()
                t_a = torch.zeros((bsz, t_sub, 1, h4, w4), dtype=torch.float32, device=dev)
                fw_p1_loc = torch.zeros((bsz, t_sub), dtype=torch.float32, device=dev)
                vis_p1_loc = torch.zeros((bsz, t_sub), dtype=torch.float32, device=dev)
                vis_unc_loc = torch.zeros((bsz, t_sub), dtype=torch.float32, device=dev)

            z0_s = torch.zeros((), dtype=torch.float32, device=dev)
            d3_s4, inv_ws_s4, use_synced_s4 = _sync_denoms3_if_needed(
                vis_p1_loc.sum() if (do_pass1 and n_frames > 0) else z0_s,
                fw_p1_loc.sum() if (do_pass1 and n_frames > 0) else z0_s,
                vis_unc_loc.sum() if (do_unc and n_frames > 0) else z0_s,
                sync_ddp_denoms=sync_ddp_denoms,
                ddp_group_name=ddp_group_name,
                ddp_denoms_override=ddp_denoms_override,
                ddp_world_size_override=ddp_world_size_override,
            )
            sp = (
                torch.stack([d3_s4[0], d3_s4[1], d3_s4[2], torch.full((), inv_ws_s4, dtype=torch.float32, device=dev)], dim=0)
                if use_synced_s4
                else torch.zeros((4,), dtype=torch.float32, device=dev)
            )
            ddp_ws_s4 = int(round(1.0 / inv_ws_s4)) if use_synced_s4 else 0

            if do_pass1 and n_frames > 0:
                l9, _, _, _, _, _ = _ref_g20d_pixel_core_fwd(
                    p1_sub.detach(), t_a, ign_a, has_ign, df, False, df, False,
                    vf_sub.detach(), sw.detach(), gt_vis_sub.detach(), True, scale_w_sub.detach(), True,
                    ohem_w_buf, df, pos_w_buf, df, df,
                    tv_alpha_buf, tv_beta_buf, tv_gamma_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf,
                    dice_eps_buf, emp_margin_buf, emp_tau_buf,
                    df, df, df, df, df, df, df, di, df, df, df, df, df, df, df, df, df,
                    asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
                    hw4, 1, empty_topk_pixels, 1, 0, False,
                    do_p1_ohem, ohem_visible_only, False, False, do_p1_tv, False,
                    do_p1_empty, False, use_emp_softcap, False, False, False, False, False, 0, True,
                    do_p1_asl, asl_visible_only, False, False, ddp_group_name,
                    True, True,
                    ddp_denoms_override=d3_s4 if use_synced_s4 else None,
                    ddp_world_size_override=ddp_ws_s4,
                )
                l_p1 = (
                    (ohem_w_buf.detach().float() * l9[0] if do_p1_ohem else 0.0)
                    + (tv_w_buf.detach().float() * l9[2] if do_p1_tv else 0.0)
                    + (emp_w_buf.detach().float() * l9[4] if do_p1_empty else 0.0)
                    + (asl_w_buf.detach().float() * l9[8] if do_p1_asl else 0.0)
                )
                if not isinstance(l_p1, torch.Tensor):
                    l_p1 = torch.zeros((), dtype=torch.float32, device=dev)
            else:
                l_p1 = torch.zeros((), dtype=torch.float32, device=dev)

            if do_unc and n_frames > 0:
                gt_vis_act_s4 = gt_vis_sub.detach().float().reshape(bsz, t_sub) > 0.0
                pix_act_s4 = (
                    ((ign_a < 1.0) if has_ign else torch.ones((bsz, t_sub, 1, h4, w4), dtype=torch.bool, device=dev))
                    & vf_active_s4.view(bsz, t_sub, 1, 1, 1)
                    & gt_vis_act_s4.view(bsz, t_sub, 1, 1, 1)
                )
                p1_clean = torch.where(pix_act_s4, p1_sub.detach().float(), torch.zeros_like(p1_sub, dtype=torch.float32))
                ul_clean = torch.where(pix_act_s4, ul_sub.detach().float(), torch.zeros_like(ul_sub, dtype=torch.float32))
                p_ign = (
                    torch.cat([torch.zeros((bsz, 1, 1, i_clean.shape[-2], i_clean.shape[-1]), device=dev), i_clean], dim=1)
                    if (has_ign and i_clean is not None)
                    else None
                )
                p_t = torch.cat([torch.zeros((bsz, 1, 1, hf, wf), device=dev), t_full_clean], dim=1)
                p_p1 = torch.cat([torch.zeros((bsz, 1, 1, h4, w4), device=dev), p1_clean], dim=1)
                p_ul = torch.cat([torch.zeros((bsz, 1, 1, h4, w4), device=dev), ul_clean], dim=1)
                l_u = compute_uncertainty_loss(
                    p_ul, p_p1, p_t, gt_vis=gt_vis_sub.detach(), valid_frame_mask=vf_sub.detach(),
                    ignore_pixel_mask=p_ign, sample_weights=sw.detach(),
                )
                if use_synced_s4:
                    loc_vu = vis_unc_loc.sum().clamp(min=1.0)
                    glob_vu = d3_s4[2].clamp(min=1.0) * inv_ws_s4
                    any_vu = (d3_s4[2] > 0.0).float()
                    l_u = torch.where(any_vu > 0.0, l_u * (loc_vu / glob_vu), z0_s)
            else:
                l_u = torch.zeros((), dtype=torch.float32, device=dev)

            losses2 = torch.stack([l_p1.reshape(()), l_u.reshape(())], dim=0).contiguous()
            if compute_total:
                assert eff_s4_w2_buf is not None and total_out is not None
                total_out.copy_(torch.dot(losses2, eff_s4_w2_buf.detach().float()))
        return (
            losses2,
            torch.zeros((n_frames, h4, w4), dtype=torch.float32, device=dev),
            torch.zeros((n_frames, h4, w4), dtype=torch.uint8, device=dev),
            torch.zeros((n_frames, h4, w4), dtype=torch.float32, device=dev) if has_ign else torch.zeros((1,), dtype=torch.float32, device=dev),
            torch.zeros((n_frames,), dtype=torch.int32, device=dev),
            torch.zeros((n_frames, 20), dtype=torch.float32, device=dev),
            torch.zeros((n_frames, 4), dtype=torch.int32, device=dev),
            torch.zeros((n_frames, 8), dtype=torch.float32, device=dev),
            sp,
        )

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    uc = _can_use_cache(dev, comp) if use_cache is None else use_cache
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    df32, di32, _ = _get_dummies(dev, use_cache=uc)
    kh, kw = hf // h4, wf // w4
    bh4, bw4 = 16, 32
    gx4, gy4 = triton.cdiv(w4, bw4), triton.cdiv(h4, bh4)
    n_tiles4 = gx4 * gy4
    block_t4 = min(1024, _pad_pow2(n_tiles4, 16))
    block_f = min(1024, _pad_pow2(n_frames, 16))

    vf_c = _as_f32_flat_contig(vf_sub, n_frames)
    sw_c = _as_f32_flat_contig(sw, bsz)
    gv_c = _as_f32_flat_contig(gt_vis_sub, n_frames)
    scw_c = _as_f32_flat_contig(scale_w_sub, n_frames)

    sp1b, sp1t, _, sp1h, sp1w = p1_sub.stride()
    sulb, sult, _, sulh, sulw = ul_sub.stride()
    stb, stt, _, sth, stw = targets_full_sub.stride()
    if has_ign:
        sib, sit, _, sih, siw = ign_full_sub.stride()
    else:
        sib = sit = sih = siw = 0

    k_emp_eff = min(max(1, empty_topk_pixels), hw4)
    full_emp_s4 = bool(do_p1_empty and (k_emp_eff >= hw4))
    need_p1_z_hist = bool(do_pass1 and do_p1_empty and (k_emp_eff < hw4))
    w2_ptr = eff_s4_w2_buf if compute_total else df32
    tot_ptr = total_out if compute_total else df32

    use_synced_denoms = False
    inv_ws = 1.0
    ddp_grp = None
    if ddp_denoms_override is not None and ddp_world_size_override > 0:
        use_synced_denoms = True
        inv_ws = 1.0 / float(ddp_world_size_override)
    elif sync_ddp_denoms and dist.is_available() and dist.is_initialized():
        ddp_grp = _resolve_ddp_group(ddp_group_name)
        ws = dist.get_world_size(ddp_grp)
        if ws > 1:
            use_synced_denoms = True
            inv_ws = 1.0 / float(ws)

    if trust_bufs:
        ptr_or = (
            p1_sub.data_ptr() | ul_sub.data_ptr() | targets_full_sub.data_ptr() | ign_full_sub.data_ptr()
            | vf_c.data_ptr() | sw_c.data_ptr() | gv_c.data_ptr() | scw_c.data_ptr()
        )
        std_bufs = True
    else:
        ptr_or = (
            p1_sub.data_ptr() | ul_sub.data_ptr() | targets_full_sub.data_ptr() | ign_full_sub.data_ptr()
            | vf_c.data_ptr() | sw_c.data_ptr() | gv_c.data_ptr() | scw_c.data_ptr()
            | ohem_w_buf.data_ptr() | pos_w_buf.data_ptr()
            | asl_w_buf.data_ptr() | asl_alpha_buf.data_ptr() | asl_gp_buf.data_ptr()
            | asl_gn_buf.data_ptr() | asl_m_buf.data_ptr() | asl_eps1_buf.data_ptr()
            | tv_w_buf.data_ptr() | tv_alpha_buf.data_ptr() | tv_beta_buf.data_ptr() | tv_gamma_buf.data_ptr()
            | dice_eps_buf.data_ptr() | emp_w_buf.data_ptr() | emp_margin_buf.data_ptr() | emp_tau_buf.data_ptr()
            | w2_ptr.data_ptr() | tot_ptr.data_ptr()
        )
        std_bufs = all(
            b.dtype is torch.float32
            for b in (
                ohem_w_buf, pos_w_buf, asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
                tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf, emp_w_buf, emp_margin_buf, emp_tau_buf, w2_ptr,
            )
        )
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0) or (not std_bufs)

    flags_bits = (
        int(has_ign) | (int(do_pass1) << 1) | (int(do_p1_ohem) << 2) | (int(ohem_visible_only) << 3)
        | (int(do_p1_asl) << 4) | (int(asl_visible_only) << 5) | (int(use_asl_margin) << 6)
        | (int(do_p1_tv) << 7) | (int(do_p1_empty) << 8) | (int(full_emp_s4) << 9)
        | (int(use_emp_softcap) << 10) | (int(do_unc) << 11) | (int(use_synced_denoms) << 12)
        | (int(compute_total) << 13)
    )
    base_k = (
        dev.index, p1_sub.dtype, ul_sub.dtype, targets_full_sub.dtype, ign_full_sub.dtype,
        bsz, t_sub, hf, wf, h4, w4,
        sp1b, sp1t, sp1h, sp1w, sulb, sult, sulh, sulw, stb, stt, sth, stw, sib, sit, sih, siw,
        int(empty_topk_pixels), flags_bits,
    )

    gt_area_s4 = torch.empty((n_frames, h4, w4), dtype=torch.float32, device=dev)
    flags_u8 = torch.empty((n_frames, h4, w4), dtype=torch.uint8, device=dev)
    ign_s4 = torch.empty((n_frames, h4, w4), dtype=torch.float32, device=dev) if has_ign else torch.empty((1,), dtype=torch.float32, device=dev)
    has_area_cnt = torch.zeros((n_frames,), dtype=torch.int32, device=dev)

    _g20d_launch_fast(
        (40, base_k), _q4_s4_downsample_kernel, (gx4, gy4, n_frames),
        (
            targets_full_sub, ign_full_sub, gt_area_s4, flags_u8, ign_s4, has_area_cnt,
            h4, w4, t_sub, stb, stt, sth, stw, sib, sit, sih, siw,
        ),
        lambda: {"SH": kh, "SW": kw, "HAS_IGN": has_ign, "BH4": bh4, "BW4": bw4},
        4, st, bypass,
    )

    tile_s4 = _get_scratch("g20d_s4_tile_stats", (n_frames, n_tiles4, 11), torch.float32, dev, st, use_cache=uc)
    hist_p1_z = _get_scratch("g20d_s4_hist_z1", (n_frames, _NBINS), torch.int32, dev, st, zero=True, use_cache=uc) if need_p1_z_hist else di32

    _g20d_launch_fast(
        (41, base_k), _g20d_s4_unc_pass1_fwd_kernel, (gx4, gy4, n_frames),
        (
            p1_sub, ul_sub, gt_area_s4, flags_u8, ign_s4, vf_c, has_area_cnt, tile_s4, hist_p1_z,
            pos_w_buf, emp_margin_buf, emp_tau_buf,
            asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
            h4, w4, t_sub, n_tiles4, sp1b, sp1t, sp1h, sp1w, sulb, sult, sulh, sulw,
        ),
        lambda: {
            "HAS_IGN": has_ign, "DO_PASS1": do_pass1, "DO_P1_OHEM": do_p1_ohem,
            "DO_P1_ASL": do_p1_asl, "USE_ASL_MARGIN": use_asl_margin,
            "DO_P1_EMPTY": do_p1_empty, "USE_EMP_SOFTCAP": use_emp_softcap,
            "FULL_EMP_S4": full_emp_s4, "DO_UNC": do_unc,
            "UNC_BD_BOOST": 2.0, "UNC_ALPHA": 0.25, "UNC_GAMMA": 2.0,
            "BH4": bh4, "BW4": bw4,
        },
        4, st, bypass,
    )

    s4_meta = torch.empty((n_frames, 20), dtype=torch.float32, device=dev)
    s4_imeta = torch.empty((n_frames, 4), dtype=torch.int32, device=dev)
    _g20d_launch_fast(
        (42, base_k), _g20d_s4_reduce_l1_kernel, (n_frames, 1, 1),
        (
            tile_s4, hist_p1_z, vf_c, sw_c, gv_c, scw_c, s4_meta, s4_imeta,
            hw4, t_sub, n_tiles4, int(empty_topk_pixels),
        ),
        lambda: {
            "HAS_IGN": has_ign, "DO_PASS1": do_pass1, "DO_P1_ASL": do_p1_asl,
            "DO_P1_EMPTY": do_p1_empty, "FULL_EMP_S4": full_emp_s4, "BLOCK_T": block_t4,
        },
        4, st, bypass,
    )

    if use_synced_denoms:
        synced_pack = torch.empty((4,), dtype=torch.float32, device=dev)
        if ddp_denoms_override is not None:
            synced_pack[:3].copy_(ddp_denoms_override.detach().to(device=dev, dtype=torch.float32))
        else:
            denoms3 = torch.empty((3,), dtype=torch.float32, device=dev)
            _g20d_launch_fast(
                (425, dev.index, n_frames, block_f), _g20d_sum_denoms3_kernel, (1, 1, 1),
                (s4_meta, denoms3, n_frames),
                lambda: {"ROW_STRIDE": 20, "COL_VIS": 6, "COL_FW": 5, "COL_OCC": 14, "BLOCK_F": block_f},
                4, st, bypass,
            )
            dist.all_reduce(denoms3, op=dist.ReduceOp.SUM, group=ddp_grp)
            synced_pack[:3].copy_(denoms3)
        synced_pack[3].fill_(inv_ws)
    else:
        synced_pack = torch.zeros((4,), dtype=torch.float32, device=dev)

    if need_p1_z_hist:
        tile_emp_ab = _get_scratch("g20d_s4_tile_emp_ab", (n_frames, n_tiles4), torch.float32, dev, st, use_cache=uc)
        hist_z2 = _get_scratch("g20d_s4_hist_z2", (2, n_frames, _NBINS), torch.int32, dev, st, zero=True, use_cache=uc)
        _g20d_launch_fast(
            (43, base_k), _g20d_s4_emp_pass2_kernel, (gx4, gy4, n_frames),
            (
                p1_sub, ign_s4, vf_c, s4_imeta, tile_emp_ab, hist_z2, emp_margin_buf, emp_tau_buf,
                h4, w4, t_sub, n_frames, n_tiles4, sp1b, sp1t, sp1h, sp1w,
            ),
            lambda: {"HAS_IGN": has_ign, "USE_EMP_SOFTCAP": use_emp_softcap, "BH4": bh4, "BW4": bw4},
            4, st, bypass,
        )
        is_fp32_z = p1_sub.dtype not in (torch.bfloat16, torch.float16)
        _g20d_launch_fast(
            (44, base_k), _g20d_s4_emp_resolve_l2_kernel, (n_frames, 1, 1),
            (s4_meta, s4_imeta, tile_emp_ab, hist_z2, emp_margin_buf, emp_tau_buf, n_frames, n_tiles4),
            lambda: {"HAS_IGN": has_ign, "IS_FP32_Z": is_fp32_z, "USE_EMP_SOFTCAP": use_emp_softcap, "BLOCK_T": block_t4},
            4, st, bypass,
        )

    s4_coeffs = torch.empty((n_frames, 8), dtype=torch.float32, device=dev)
    losses2 = torch.empty((2,), dtype=torch.float32, device=dev)
    _g20d_launch_fast(
        (45, base_k), _g20d_s4_final_reduce_kernel, (1, 1, 1),
        (
            s4_meta, s4_coeffs, synced_pack, losses2, tot_ptr, w2_ptr,
            ohem_w_buf, asl_w_buf, tv_w_buf, emp_w_buf,
            tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
            float(inv_ws), n_frames,
        ),
        lambda: {
            "DO_PASS1": do_pass1, "DO_P1_OHEM": do_p1_ohem, "OHEM_VIS_ONLY": ohem_visible_only,
            "DO_P1_ASL": do_p1_asl, "ASL_VIS_ONLY": asl_visible_only,
            "DO_P1_TV": do_p1_tv, "DO_P1_EMPTY": do_p1_empty, "DO_UNC": do_unc,
            "USE_SYNCED_DENOMS": use_synced_denoms, "COMPUTE_TOTAL": compute_total,
            "MULTI_PASS_F": (n_frames > 1024), "BLOCK_F": 256 if (n_frames > 1024) else block_f,
        },
        4, st, bypass,
    )
    return losses2, gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs, synced_pack


def _exec_g20d_s4_unc_pass1_bwd(
    grad_losses2: torch.Tensor,
    p1_sub: torch.Tensor,
    ul_sub: torch.Tensor,
    targets_full_sub: torch.Tensor,
    ign_full_sub: torch.Tensor,
    has_ign: bool,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_sub: torch.Tensor,
    scale_w_sub: torch.Tensor,
    gt_area_s4: torch.Tensor,
    flags_u8: torch.Tensor,
    ign_s4: torch.Tensor,
    has_area_cnt: torch.Tensor,
    s4_meta: torch.Tensor,
    s4_imeta: torch.Tensor,
    s4_coeffs: torch.Tensor,
    synced_pack: torch.Tensor,
    ohem_w_buf: torch.Tensor,
    pos_w_buf: torch.Tensor,
    asl_w_buf: torch.Tensor,
    asl_alpha_buf: torch.Tensor,
    asl_gp_buf: torch.Tensor,
    asl_gn_buf: torch.Tensor,
    asl_m_buf: torch.Tensor,
    asl_eps1_buf: torch.Tensor,
    tv_w_buf: torch.Tensor,
    tv_alpha_buf: torch.Tensor,
    tv_beta_buf: torch.Tensor,
    tv_gamma_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor,
    emp_w_buf: torch.Tensor,
    emp_margin_buf: torch.Tensor,
    emp_tau_buf: torch.Tensor,
    empty_topk_pixels: int,
    do_pass1: bool,
    do_p1_ohem: bool,
    ohem_visible_only: bool,
    do_p1_asl: bool,
    asl_visible_only: bool,
    use_asl_margin: bool,
    do_p1_tv: bool,
    do_p1_empty: bool,
    use_emp_softcap: bool,
    do_unc: bool,
    *,
    eff_s4_w2_buf: torch.Tensor | None = None,
    d_p1_out: torch.Tensor | None = None,
    d_ul_out: torch.Tensor | None = None,
    scalar_grad: bool = False,
    stream: int = 0,
    compiling: bool | None = None,
    trust_bufs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, t_sub, _, h4, w4 = p1_sub.shape
    dev = p1_sub.device
    n_frames = bsz * t_sub
    hf, wf = int(targets_full_sub.shape[-2]), int(targets_full_sub.shape[-1])
    can_triton = (
        p1_sub.is_cuda and n_frames > 0 and h4 > 0 and w4 > 0
        and ((not has_ign) or (ign_full_sub.shape[-2:] == (hf, wf)))
        and (hf % h4 == 0) and (wf % w4 == 0)
        and (hf // h4 in (1, 2, 4, 8)) and (wf // w4 in (1, 2, 4, 8))
    )
    if not can_triton:
        from second_opt.vos.loss_kernels_q4 import _ref_unc_bwd
        d_p1 = torch.zeros(p1_sub.shape, dtype=p1_sub.dtype, device=dev)
        d_ul = torch.zeros(ul_sub.shape, dtype=ul_sub.dtype, device=dev)
        if n_frames > 0:
            g2 = grad_losses2.detach().float()
            g_p1 = (g2 * eff_s4_w2_buf[0].detach().float()) if (scalar_grad and eff_s4_w2_buf is not None) else (g2 if scalar_grad else g2[0])
            g_ul = (g2 * eff_s4_w2_buf[1].detach().float()) if (scalar_grad and eff_s4_w2_buf is not None) else (g2 if scalar_grad else g2[1])
            vf_active_s4 = (vf_sub > 0.0) & (sw.view(bsz, 1) > 0.0)
            if has_ign:
                i_raw = ign_full_sub.detach().float()
                i_clean = torch.where(torch.isfinite(i_raw), i_raw.clamp(0.0, 1.0), torch.ones_like(i_raw))
                if i_clean.shape[-2:] == (hf, wf):
                    i_2d = i_clean.reshape(n_frames, 1, hf, wf)
                    i_full_5d = i_clean.reshape(bsz, t_sub, 1, hf, wf)
                else:
                    i_2d = F.interpolate(
                        i_clean.reshape(n_frames, 1, i_clean.shape[-2], i_clean.shape[-1]),
                        size=(hf, wf),
                        mode="nearest",
                    )
                    i_full_5d = i_2d.reshape(bsz, t_sub, 1, hf, wf)
                pix_act_full = (i_full_5d < 1.0) & vf_active_s4.view(bsz, t_sub, 1, 1, 1)
                if i_clean.shape[-2:] == (h4, w4):
                    ign_a = i_clean.reshape(bsz, t_sub, 1, h4, w4)
                elif hf >= h4 and wf >= w4 and hf % h4 == 0 and wf % w4 == 0:
                    ign_a = F.max_pool2d(i_2d, kernel_size=(hf // h4, wf // w4), stride=(hf // h4, wf // w4)).reshape(bsz, t_sub, 1, h4, w4)
                else:
                    ign_a = F.adaptive_max_pool2d(i_2d, output_size=(h4, w4)).reshape(bsz, t_sub, 1, h4, w4)
            else:
                i_clean = None
                pix_act_full = vf_active_s4.view(bsz, t_sub, 1, 1, 1).expand_as(targets_full_sub)
                ign_a = torch.zeros((1,), dtype=torch.float32, device=dev)
            t_full_clean = torch.where(pix_act_full, targets_full_sub.detach().float(), torch.zeros_like(targets_full_sub, dtype=torch.float32))
            if do_pass1:
                df = torch.zeros((1,), dtype=torch.float32, device=dev)
                di = torch.zeros((1,), dtype=torch.int32, device=dev)
                t_a = F.interpolate(
                    t_full_clean.reshape(n_frames, 1, hf, wf), size=(h4, w4), mode="area"
                ).reshape(bsz, t_sub, 1, h4, w4)
                z_s = torch.zeros((), dtype=torch.float32, device=dev)
                g9 = torch.stack([
                    (g_p1 * ohem_w_buf.detach().float()) if do_p1_ohem else z_s,
                    z_s,
                    (g_p1 * tv_w_buf.detach().float()) if do_p1_tv else z_s,
                    z_s,
                    (g_p1 * emp_w_buf.detach().float()) if do_p1_empty else z_s,
                    z_s,
                    z_s,
                    z_s,
                    (g_p1 * asl_w_buf.detach().float()) if do_p1_asl else z_s,
                ], dim=0)
                d_p1, _ = _ref_g20d_pixel_core_bwd(
                    g9, p1_sub, t_a, ign_a, has_ign, df, False, df, False,
                    vf_sub, sw, gt_vis_sub, True, scale_w_sub, True, synced_pack,
                    ohem_w_buf, df, pos_w_buf, df, df,
                    tv_alpha_buf, tv_beta_buf, tv_gamma_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf,
                    dice_eps_buf, emp_margin_buf, emp_tau_buf,
                    df, df, df, df, df, df, df, di, df, df, df, df, df, df, df, df, df,
                    asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
                    h4 * w4, 1, empty_topk_pixels, 1, 0, False,
                    do_p1_ohem, ohem_visible_only, False, False, do_p1_tv, False,
                    do_p1_empty, False, use_emp_softcap, False, False, False, False, False, 0, True,
                    do_p1_asl, asl_visible_only, False, True, True,
                )
            if do_unc:
                gt_vis_act_s4 = gt_vis_sub.detach().float().reshape(bsz, t_sub) > 0.0
                pix_act_s4 = (
                    ((ign_a < 1.0) if has_ign else torch.ones((bsz, t_sub, 1, h4, w4), dtype=torch.bool, device=dev))
                    & vf_active_s4.view(bsz, t_sub, 1, 1, 1)
                    & gt_vis_act_s4.view(bsz, t_sub, 1, 1, 1)
                )
                p1_clean = torch.where(pix_act_s4, p1_sub.detach(), torch.zeros_like(p1_sub))
                ul_clean = torch.where(pix_act_s4, ul_sub.detach(), torch.zeros_like(ul_sub))
                if synced_pack.numel() >= 4:
                    inv_ws_t = synced_pack[3]
                    has_vp_u = (((1.0 - ign_a).sum(dim=(2, 3, 4)) > 0.0).float() * vf_sub) if has_ign else vf_sub
                    loc_vu = (has_vp_u * gt_vis_sub.detach().float() * sw.view(bsz, 1)).sum().clamp(min=1.0)
                    glob_vu = synced_pack[2].clamp(min=1.0) * inv_ws_t
                    g_ul_sync = torch.where(synced_pack[2] > 0.0, g_ul * (loc_vu / glob_vu), torch.zeros_like(g_ul))
                    g_ul_eff = torch.where(inv_ws_t > 0.0, g_ul_sync, g_ul)
                else:
                    g_ul_eff = g_ul
                d_ul = _ref_unc_bwd(
                    g_ul_eff, ul_clean, p1_clean, t_full_clean, i_clean if i_clean is not None else ign_full_sub, has_ign, vf_sub, sw, gt_vis_sub
                )
                d_ul = torch.where(pix_act_s4, d_ul, torch.zeros_like(d_ul))
        if d_p1_out is not None:
            d_p1_out.copy_(d_p1)
            d_p1 = d_p1_out
        if d_ul_out is not None:
            d_ul_out.copy_(d_ul)
            d_ul = d_ul_out
        return d_p1, d_ul

    comp = torch.compiler.is_compiling() if compiling is None else compiling
    st = stream if stream != 0 else (0 if comp else torch.cuda.current_stream(dev).cuda_stream)
    bh4, bw4 = 16, 32
    gx4, gy4 = triton.cdiv(w4, bw4), triton.cdiv(h4, bh4)
    vf_c = _as_f32_flat_contig(vf_sub, n_frames)
    g_c = (
        (grad_losses2 if (grad_losses2.dtype is torch.float32 and grad_losses2.is_contiguous()) else grad_losses2.contiguous().float())
        if scalar_grad
        else _as_f32_flat_contig(grad_losses2, 2)
    )
    d_p1 = (
        d_p1_out
        if d_p1_out is not None
        else (torch.empty(p1_sub.shape, dtype=p1_sub.dtype, device=dev, memory_format=torch.contiguous_format) if do_pass1 else torch.zeros(p1_sub.shape, dtype=p1_sub.dtype, device=dev))
    )
    d_ul = (
        d_ul_out
        if d_ul_out is not None
        else (torch.empty(ul_sub.shape, dtype=ul_sub.dtype, device=dev, memory_format=torch.contiguous_format) if do_unc else torch.zeros(ul_sub.shape, dtype=ul_sub.dtype, device=dev))
    )
    sp1b, sp1t, _, sp1h, sp1w = p1_sub.stride()
    sulb, sult, _, sulh, sulw = ul_sub.stride()
    sdpb, sdpt = d_p1.stride(0), d_p1.stride(1)
    sdub, sdut = d_ul.stride(0), d_ul.stride(1)

    if trust_bufs:
        ptr_or = p1_sub.data_ptr() | ul_sub.data_ptr() | d_p1.data_ptr() | d_ul.data_ptr() | vf_c.data_ptr() | g_c.data_ptr()
        std_bufs = True
    else:
        ptr_or = (
            p1_sub.data_ptr() | ul_sub.data_ptr() | d_p1.data_ptr() | d_ul.data_ptr()
            | vf_c.data_ptr() | g_c.data_ptr() | gt_area_s4.data_ptr() | flags_u8.data_ptr()
            | ign_s4.data_ptr() | has_area_cnt.data_ptr() | s4_meta.data_ptr() | s4_imeta.data_ptr()
            | s4_coeffs.data_ptr() | pos_w_buf.data_ptr() | emp_margin_buf.data_ptr() | emp_tau_buf.data_ptr()
            | asl_alpha_buf.data_ptr() | asl_gp_buf.data_ptr() | asl_gn_buf.data_ptr()
            | asl_m_buf.data_ptr() | asl_eps1_buf.data_ptr()
        )
        std_bufs = all(
            b.dtype is torch.float32
            for b in (pos_w_buf, emp_margin_buf, emp_tau_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf)
        )
    bypass = comp or _has_triton_hooks() or ((ptr_or & 15) != 0) or (not std_bufs)

    flags_bits = (
        int(has_ign) | (int(do_pass1) << 1) | (int(do_p1_ohem) << 2) | (int(do_p1_asl) << 3)
        | (int(use_asl_margin) << 4) | (int(do_p1_tv) << 5) | (int(do_p1_empty) << 6)
        | (int(use_emp_softcap) << 7) | (int(do_unc) << 8) | (int(scalar_grad) << 9)
    )
    base_k = (
        dev.index, p1_sub.dtype, ul_sub.dtype, d_p1.dtype, d_ul.dtype,
        bsz, t_sub, h4, w4, sp1b, sp1t, sp1h, sp1w, sulb, sult, sulh, sulw, sdpb, sdpt, sdub, sdut, flags_bits,
    )
    _g20d_launch_fast(
        (46, base_k), _g20d_s4_unc_pass1_bwd_kernel, (gx4, gy4, n_frames),
        (
            p1_sub, ul_sub, gt_area_s4, flags_u8, ign_s4, vf_c, has_area_cnt,
            s4_meta, s4_imeta, s4_coeffs, g_c, d_p1, d_ul,
            pos_w_buf, emp_margin_buf, emp_tau_buf,
            asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
            h4, w4, t_sub, sp1b, sp1t, sp1h, sp1w, sulb, sult, sulh, sulw, sdpb, sdpt, sdub, sdut,
        ),
        lambda: {
            "HAS_IGN": has_ign, "DO_PASS1": do_pass1, "DO_P1_OHEM": do_p1_ohem,
            "DO_P1_ASL": do_p1_asl, "USE_ASL_MARGIN": use_asl_margin,
            "DO_P1_TV": do_p1_tv, "DO_P1_EMPTY": do_p1_empty, "USE_EMP_SOFTCAP": use_emp_softcap,
            "DO_UNC": do_unc, "SCALAR_GRAD": scalar_grad,
            "UNC_BD_BOOST": 2.0, "UNC_ALPHA": 0.25, "UNC_GAMMA": 2.0,
            "BH4": bh4, "BW4": bw4,
        },
        4, st, bypass, maxnreg=255,
    )
    return d_p1, d_ul


# ---------------------------------------------------------------------------
# Public `@torch.library.custom_op` Registrations (`torch.compile(fullgraph=True)` + Autocast)
# ---------------------------------------------------------------------------
@torch.library.custom_op("second_opt::vos_q4_g20d_ddp_allreduce_sum", mutates_args=())
def _vos_q4_g20d_ddp_allreduce_sum_op(x: torch.Tensor, ddp_group_name: str) -> torch.Tensor:
    """Non-mutating detached `all_reduce(SUM)` custom op (0 Dynamo graph breaks under `fullgraph=True`)."""
    out = x.detach().to(dtype=torch.float32).contiguous().clone()
    if dist.is_available() and dist.is_initialized():
        grp = _resolve_ddp_group(ddp_group_name)
        if dist.get_world_size(grp) > 1:
            dist.all_reduce(out, op=dist.ReduceOp.SUM, group=grp)
    return out


@_vos_q4_g20d_ddp_allreduce_sum_op.register_fake
def _vos_q4_g20d_ddp_allreduce_sum_fake(x: torch.Tensor, ddp_group_name: str) -> torch.Tensor:
    return torch.empty(x.shape, dtype=torch.float32, device=x.device, memory_format=torch.contiguous_format)


def _vos_q4_g20d_ddp_allreduce_sum_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    return None


def _vos_q4_g20d_ddp_allreduce_sum_bwd(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, Any]:
    return None, None


_vos_q4_g20d_ddp_allreduce_sum_op.register_autograd(
    _vos_q4_g20d_ddp_allreduce_sum_bwd, setup_context=_vos_q4_g20d_ddp_allreduce_sum_setup_ctx
)


@torch.library.custom_op("second_opt::vos_q4_g20d_pixel_core_fwd", mutates_args=())
def _vos_q4_g20d_pixel_core_fwd_op(
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    ign_sub: torch.Tensor,
    occ_sub: torch.Tensor,
    dist_sub: torch.Tensor,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    scale_w_ov: torch.Tensor,
    sbank: torch.Tensor,
    dist_topk_k_buf: torch.Tensor,
    lov_seed_buf: torch.Tensor,
    ddp_denoms_ov: torch.Tensor,
    ohem_min_pixels: int,
    boundary_radius: int,
    empty_topk_pixels: int,
    lovasz_num_points: int,
    dist_guard_radius: int,
    occ_mode_id: int,
    flags_bits: int,
    ddp_group_name: str,
    ddp_ws_ov: int,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    (
        has_ign, has_occ, has_dist, has_gv_ov, has_sw_ov,
        lovasz_error_ordered, do_ohem, ohem_visible_only, enable_boundary, use_ohem_ls,
        do_tversky, do_bd_tversky, do_empty, do_joint_empty, use_emp_softcap,
        do_lovasz, do_dist, do_dist_topk, do_occ, do_occ_focal, occ_guard_has_vp,
        do_asl, asl_visible_only, asl_use_boundary_weight, use_asl_margin,
        sync_ddp_denoms, is_soft_targets, lightweight, causal_frontier_ramp, occ_void_absent_guard,
    ) = _unpack_pc_flags(flags_bits)
    (
        ohem_w_buf, ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf,
        tv_alpha_buf, tv_beta_buf, tv_gamma_buf, bd_tv_alpha_buf, bd_tv_beta_buf, bd_tv_gamma_buf,
        dice_eps_buf, emp_margin_buf, emp_tau_buf,
        scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
        dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_blend_buf,
        occ_pw_buf, occ_fg_pos_buf, occ_fg_neg_buf, occ_ia_alpha_buf, occ_ia_min_buf,
        occ_vfl_floor_buf, occ_vfl_alpha_buf, occ_iou_eps_buf,
        asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
    ) = _unpack_sbank(sbank)
    return _exec_g20d_pixel_core_fwd(
        logits_sub, targets_sub, ign_sub, has_ign, occ_sub, has_occ, dist_sub, has_dist, vf_sub, sw,
        gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
        ohem_w_buf, ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf,
        tv_alpha_buf, tv_beta_buf, tv_gamma_buf, bd_tv_alpha_buf, bd_tv_beta_buf, bd_tv_gamma_buf,
        dice_eps_buf, emp_margin_buf, emp_tau_buf,
        scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
        dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
        occ_pw_buf, occ_fg_pos_buf, occ_fg_neg_buf, occ_ia_alpha_buf, occ_ia_min_buf,
        occ_vfl_floor_buf, occ_vfl_alpha_buf, occ_iou_eps_buf,
        asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf, lov_seed_buf,
        ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
        lovasz_error_ordered, do_ohem, ohem_visible_only, enable_boundary, use_ohem_ls,
        do_tversky, do_bd_tversky, do_empty, do_joint_empty, use_emp_softcap,
        do_lovasz, do_dist, do_dist_topk, do_occ, do_occ_focal, occ_mode_id,
        occ_guard_has_vp, do_asl, asl_visible_only, asl_use_boundary_weight, use_asl_margin,
        sync_ddp_denoms, ddp_group_name, is_soft_targets, lightweight,
        causal_frontier_ramp=causal_frontier_ramp,
        occ_void_absent_guard=occ_void_absent_guard,
        ddp_denoms_override=ddp_denoms_ov if ddp_ws_ov > 0 else None,
        ddp_world_size_override=ddp_ws_ov,
    )


@_vos_q4_g20d_pixel_core_fwd_op.register_fake
def _vos_q4_g20d_pixel_core_fwd_fake(
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    ign_sub: torch.Tensor,
    occ_sub: torch.Tensor,
    dist_sub: torch.Tensor,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    scale_w_ov: torch.Tensor,
    sbank: torch.Tensor,
    dist_topk_k_buf: torch.Tensor,
    lov_seed_buf: torch.Tensor,
    ddp_denoms_ov: torch.Tensor,
    ohem_min_pixels: int,
    boundary_radius: int,
    empty_topk_pixels: int,
    lovasz_num_points: int,
    dist_guard_radius: int,
    occ_mode_id: int,
    flags_bits: int,
    ddp_group_name: str,
    ddp_ws_ov: int,
):
    (
        _has_ign, _has_occ, has_dist, _has_gv_ov, _has_sw_ov,
        _lovasz_error_ordered, do_ohem, _ohem_visible_only, enable_boundary, _use_ohem_ls,
        _do_tversky, do_bd_tversky, _do_empty, _do_joint_empty, _use_emp_softcap,
        do_lovasz, do_dist, _do_dist_topk, _do_occ, _do_occ_focal, _occ_guard_has_vp,
        do_asl, _asl_visible_only, asl_use_boundary_weight, _use_asl_margin,
        _sync_ddp_denoms, _is_soft_targets, lightweight, _causal_frontier_ramp, _occ_void_absent_guard,
    ) = _unpack_pc_flags(flags_bits)
    bsz, t_sub, _, h, w = logits_sub.shape
    dev = logits_sub.device
    dist_r = max(0, int(dist_guard_radius))
    do_dist_eff = bool(do_dist and has_dist)
    n_frames, _, has_band_i, k_lov_cap, has_dist_clean_i = _g20d_pixel_core_output_shapes(
        logits_sub, do_bd_tversky, do_ohem, do_asl, asl_use_boundary_weight,
        enable_boundary, boundary_radius, lightweight, do_lovasz, lovasz_num_points,
        do_dist_eff, has_dist, dist_r,
    )
    return (
        torch.empty((9,), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((bsz, t_sub), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((bsz, t_sub), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, _META_F32_COLS), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, _META_I32_COLS), dtype=torch.int32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, h, w), dtype=torch.uint8, device=dev, memory_format=torch.contiguous_format)
        if has_band_i else torch.empty((1,), dtype=torch.uint8, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, k_lov_cap), dtype=torch.int32, device=dev, memory_format=torch.contiguous_format)
        if k_lov_cap > 0 else torch.empty((1, 1), dtype=torch.int32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, k_lov_cap), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format)
        if k_lov_cap > 0 else torch.empty((1, 1), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, h, w), dtype=torch.uint8, device=dev, memory_format=torch.contiguous_format)
        if has_dist_clean_i else torch.empty((1,), dtype=torch.uint8, device=dev, memory_format=torch.contiguous_format),
        torch.empty((4,), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("second_opt::vos_q4_g20d_pixel_core_bwd", mutates_args=())
def _vos_q4_g20d_pixel_core_bwd_op(
    grad_losses9: torch.Tensor,
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    ign_sub: torch.Tensor,
    occ_sub: torch.Tensor,
    dist_sub: torch.Tensor,
    vf_sub: torch.Tensor,
    sw: torch.Tensor,
    gt_vis_ov: torch.Tensor,
    scale_w_ov: torch.Tensor,
    meta: torch.Tensor,
    imeta: torch.Tensor,
    band_u8: torch.Tensor,
    lov_idx_sorted: torch.Tensor,
    lov_dz_sorted: torch.Tensor,
    dist_clean_u8: torch.Tensor,
    synced_pack: torch.Tensor,
    sbank: torch.Tensor,
    dist_topk_k_buf: torch.Tensor,
    ohem_min_pixels: int,
    boundary_radius: int,
    empty_topk_pixels: int,
    lovasz_num_points: int,
    dist_guard_radius: int,
    occ_mode_id: int,
    flags_bits: int,
    ddp_group_name: str,
    ddp_ws_ov: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    (
        has_ign, has_occ, has_dist, has_gv_ov, has_sw_ov,
        lovasz_error_ordered, do_ohem, ohem_visible_only, enable_boundary, use_ohem_ls,
        do_tversky, do_bd_tversky, do_empty, do_joint_empty, use_emp_softcap,
        do_lovasz, do_dist, do_dist_topk, do_occ, do_occ_focal, occ_guard_has_vp,
        do_asl, asl_visible_only, asl_use_boundary_weight, use_asl_margin,
        sync_ddp_denoms, is_soft_targets, lightweight, causal_frontier_ramp, occ_void_absent_guard,
    ) = _unpack_pc_flags(flags_bits)
    (
        ohem_w_buf, ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf,
        tv_alpha_buf, tv_beta_buf, tv_gamma_buf, bd_tv_alpha_buf, bd_tv_beta_buf, bd_tv_gamma_buf,
        dice_eps_buf, emp_margin_buf, emp_tau_buf,
        scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
        dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_blend_buf,
        occ_pw_buf, occ_fg_pos_buf, occ_fg_neg_buf, occ_ia_alpha_buf, occ_ia_min_buf,
        occ_vfl_floor_buf, occ_vfl_alpha_buf, occ_iou_eps_buf,
        asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
    ) = _unpack_sbank(sbank)
    return _exec_g20d_pixel_core_bwd(
        grad_losses9, logits_sub, targets_sub, ign_sub, has_ign, occ_sub, has_occ, dist_sub, has_dist,
        vf_sub, sw, gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
        meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8, synced_pack,
        ohem_w_buf, ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf,
        tv_alpha_buf, tv_beta_buf, tv_gamma_buf, bd_tv_alpha_buf, bd_tv_beta_buf, bd_tv_gamma_buf,
        dice_eps_buf, emp_margin_buf, emp_tau_buf,
        scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
        dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
        occ_pw_buf, occ_fg_pos_buf, occ_fg_neg_buf, occ_ia_alpha_buf, occ_ia_min_buf,
        occ_vfl_floor_buf, occ_vfl_alpha_buf, occ_iou_eps_buf,
        asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
        ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
        lovasz_error_ordered, do_ohem, ohem_visible_only, enable_boundary, use_ohem_ls,
        do_tversky, do_bd_tversky, do_empty, do_joint_empty, use_emp_softcap,
        do_lovasz, do_dist, do_dist_topk, do_occ, do_occ_focal, occ_mode_id,
        occ_guard_has_vp, do_asl, asl_visible_only, asl_use_boundary_weight, use_asl_margin,
        sync_ddp_denoms, ddp_group_name, is_soft_targets, lightweight,
        causal_frontier_ramp=causal_frontier_ramp,
        occ_void_absent_guard=occ_void_absent_guard,
        ddp_world_size_override=ddp_ws_ov,
    )


@_vos_q4_g20d_pixel_core_bwd_op.register_fake
def _vos_q4_g20d_pixel_core_bwd_fake(
    grad_losses9: torch.Tensor,
    logits_sub: torch.Tensor,
    targets_sub: torch.Tensor,
    ign_sub: torch.Tensor,
    occ_sub: torch.Tensor,
    *args: Any,
):
    return (
        torch.empty(logits_sub.shape, dtype=logits_sub.dtype, device=logits_sub.device, memory_format=torch.contiguous_format),
        torch.empty(occ_sub.shape, dtype=occ_sub.dtype, device=occ_sub.device, memory_format=torch.contiguous_format),
    )


def _vos_q4_g20d_pixel_core_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    (
        logits_sub, targets_sub, ign_sub, occ_sub, dist_sub, vf_sub, sw, gt_vis_ov, scale_w_ov,
        sbank, dist_topk_k_buf, _lov_seed_buf, _ddp_denoms_ov,
        ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
        occ_mode_id, flags_bits, ddp_group_name, ddp_ws_ov,
    ) = inputs
    _, _, _, meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8, synced_pack = output
    ctx.save_for_backward(
        logits_sub, targets_sub, ign_sub, occ_sub, dist_sub, vf_sub, sw, gt_vis_ov, scale_w_ov,
        meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8, synced_pack,
        sbank, dist_topk_k_buf,
    )
    ctx.flags = (
        ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
        occ_mode_id, flags_bits, ddp_group_name, ddp_ws_ov,
    )


def _vos_q4_g20d_pixel_core_backward(ctx: Any, grad_losses9: torch.Tensor, *unused: Any):
    (
        logits_sub, targets_sub, ign_sub, occ_sub, dist_sub, vf_sub, sw, gt_vis_ov, scale_w_ov,
        meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8, synced_pack,
        sbank, dist_topk_k_buf,
    ) = ctx.saved_tensors
    (
        ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
        occ_mode_id, flags_bits, ddp_group_name, ddp_ws_ov,
    ) = ctx.flags
    has_occ = bool((flags_bits >> 1) & 1)
    d_logits, d_occ = _vos_q4_g20d_pixel_core_bwd_op(
        grad_losses9, logits_sub, targets_sub, ign_sub, occ_sub, dist_sub, vf_sub, sw, gt_vis_ov, scale_w_ov,
        meta, imeta, band_u8, lov_idx_sorted, lov_dz_sorted, dist_clean_u8, synced_pack,
        sbank, dist_topk_k_buf,
        ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
        occ_mode_id, flags_bits, ddp_group_name, ddp_ws_ov,
    )
    grads: list[Any] = [None] * 22
    grads[0] = d_logits
    if has_occ and occ_sub.requires_grad:
        grads[3] = d_occ
    return tuple(grads)


_vos_q4_g20d_pixel_core_fwd_op.register_autograd(
    _vos_q4_g20d_pixel_core_backward, setup_context=_vos_q4_g20d_pixel_core_setup_ctx
)


@torch.library.custom_op("second_opt::vos_q4_g20d_lw_v2_fwd", mutates_args=())
def _vos_q4_g20d_lw_v2_fwd_op(
    logits_sub: torch.Tensor, targets_sub: torch.Tensor, ign_sub: torch.Tensor, has_ign: bool,
    vf_sub: torch.Tensor, sw: torch.Tensor, gt_vis_ov: torch.Tensor, has_gv_ov: bool,
    scale_w_ov: torch.Tensor, has_sw_ov: bool,
    ohem_w_buf: torch.Tensor, pos_w_buf: torch.Tensor, ls_buf: torch.Tensor,
    asl_w_buf: torch.Tensor, asl_alpha_buf: torch.Tensor, asl_gp_buf: torch.Tensor,
    asl_gn_buf: torch.Tensor, asl_m_buf: torch.Tensor, asl_eps1_buf: torch.Tensor,
    tv_w_buf: torch.Tensor, tv_alpha_buf: torch.Tensor, tv_beta_buf: torch.Tensor, tv_gamma_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor, emp_w_buf: torch.Tensor, emp_margin_buf: torch.Tensor, emp_tau_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor, scale_ref_buf: torch.Tensor, scale_min_buf: torch.Tensor, scale_max_buf: torch.Tensor,
    ddp_denoms_ov: torch.Tensor,
    empty_topk_pixels: int, do_ohem: bool, ohem_visible_only: bool, use_ohem_ls: bool,
    do_asl: bool, asl_visible_only: bool, use_asl_margin: bool,
    do_tversky: bool, do_empty: bool, use_emp_softcap: bool,
    sync_ddp_denoms: bool, ddp_group_name: str, is_soft_targets: bool, ddp_ws_ov: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _exec_g20d_lw_v2_fwd(
        logits_sub, targets_sub, ign_sub, has_ign, vf_sub, sw, gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
        ohem_w_buf, pos_w_buf, ls_buf,
        asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
        tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
        emp_w_buf, emp_margin_buf, emp_tau_buf,
        scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
        empty_topk_pixels, do_ohem, ohem_visible_only, use_ohem_ls,
        do_asl, asl_visible_only, use_asl_margin, do_tversky, do_empty, use_emp_softcap,
        sync_ddp_denoms, ddp_group_name, is_soft_targets,
        ddp_denoms_override=ddp_denoms_ov if ddp_ws_ov > 0 else None,
        ddp_world_size_override=ddp_ws_ov,
    )


@_vos_q4_g20d_lw_v2_fwd_op.register_fake
def _vos_q4_g20d_lw_v2_fwd_fake(logits_sub: torch.Tensor, *args: Any):
    bsz, t_sub = int(logits_sub.shape[0]), int(logits_sub.shape[1])
    n_frames = bsz * t_sub
    dev = logits_sub.device
    return (
        torch.empty((), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, 16), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, 6), dtype=torch.int32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, 8), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((4,), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("second_opt::vos_q4_g20d_lw_v2_bwd", mutates_args=())
def _vos_q4_g20d_lw_v2_bwd_op(
    grad_loss: torch.Tensor, logits_sub: torch.Tensor, targets_sub: torch.Tensor, ign_sub: torch.Tensor, has_ign: bool,
    vf_sub: torch.Tensor, sw: torch.Tensor, gt_vis_ov: torch.Tensor, has_gv_ov: bool,
    scale_w_ov: torch.Tensor, has_sw_ov: bool,
    lw_meta: torch.Tensor, lw_imeta: torch.Tensor, lw_coeffs: torch.Tensor, synced_pack: torch.Tensor,
    ohem_w_buf: torch.Tensor, pos_w_buf: torch.Tensor, ls_buf: torch.Tensor,
    asl_w_buf: torch.Tensor, asl_alpha_buf: torch.Tensor, asl_gp_buf: torch.Tensor,
    asl_gn_buf: torch.Tensor, asl_m_buf: torch.Tensor, asl_eps1_buf: torch.Tensor,
    tv_w_buf: torch.Tensor, tv_alpha_buf: torch.Tensor, tv_beta_buf: torch.Tensor, tv_gamma_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor, emp_w_buf: torch.Tensor, emp_margin_buf: torch.Tensor, emp_tau_buf: torch.Tensor,
    scale_beta_buf: torch.Tensor, scale_ref_buf: torch.Tensor, scale_min_buf: torch.Tensor, scale_max_buf: torch.Tensor,
    empty_topk_pixels: int, do_ohem: bool, ohem_visible_only: bool, use_ohem_ls: bool,
    do_asl: bool, asl_visible_only: bool, use_asl_margin: bool,
    do_tversky: bool, do_empty: bool, use_emp_softcap: bool, is_soft_targets: bool,
) -> torch.Tensor:
    return _exec_g20d_lw_v2_bwd(
        grad_loss, logits_sub, targets_sub, ign_sub, has_ign, vf_sub, sw, gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
        lw_meta, lw_imeta, lw_coeffs, synced_pack,
        ohem_w_buf, pos_w_buf, ls_buf,
        asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
        tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
        emp_w_buf, emp_margin_buf, emp_tau_buf,
        scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
        empty_topk_pixels, do_ohem, ohem_visible_only, use_ohem_ls,
        do_asl, asl_visible_only, use_asl_margin, do_tversky, do_empty, use_emp_softcap, is_soft_targets,
    )


@_vos_q4_g20d_lw_v2_bwd_op.register_fake
def _vos_q4_g20d_lw_v2_bwd_fake(grad_loss: torch.Tensor, logits_sub: torch.Tensor, *args: Any):
    return torch.empty(logits_sub.shape, dtype=logits_sub.dtype, device=logits_sub.device, memory_format=torch.contiguous_format)


def _vos_q4_g20d_lw_v2_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    (
        logits_sub, targets_sub, ign_sub, has_ign, vf_sub, sw, gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
        ohem_w_buf, pos_w_buf, ls_buf,
        asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
        tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
        emp_w_buf, emp_margin_buf, emp_tau_buf,
        scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf, _ddp_denoms_ov,
        empty_topk_pixels, do_ohem, ohem_visible_only, use_ohem_ls,
        do_asl, asl_visible_only, use_asl_margin, do_tversky, do_empty, use_emp_softcap,
        _sync_ddp_denoms, _ddp_group_name, is_soft_targets, _ddp_ws_ov,
    ) = inputs
    _, lw_meta, lw_imeta, lw_coeffs, synced_pack = output
    ctx.save_for_backward(
        logits_sub, targets_sub, ign_sub, vf_sub, sw, gt_vis_ov, scale_w_ov,
        lw_meta, lw_imeta, lw_coeffs, synced_pack,
        ohem_w_buf, pos_w_buf, ls_buf,
        asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
        tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
        emp_w_buf, emp_margin_buf, emp_tau_buf,
        scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
    )
    ctx.flags = (
        has_ign, has_gv_ov, has_sw_ov, empty_topk_pixels, do_ohem, ohem_visible_only, use_ohem_ls,
        do_asl, asl_visible_only, use_asl_margin, do_tversky, do_empty, use_emp_softcap, is_soft_targets,
    )


def _vos_q4_g20d_lw_v2_backward(ctx: Any, grad_loss: torch.Tensor, *unused: Any):
    (
        logits_sub, targets_sub, ign_sub, vf_sub, sw, gt_vis_ov, scale_w_ov,
        lw_meta, lw_imeta, lw_coeffs, synced_pack,
        ohem_w_buf, pos_w_buf, ls_buf,
        asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
        tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
        emp_w_buf, emp_margin_buf, emp_tau_buf,
        scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
    ) = ctx.saved_tensors
    (
        has_ign, has_gv_ov, has_sw_ov, empty_topk_pixels, do_ohem, ohem_visible_only, use_ohem_ls,
        do_asl, asl_visible_only, use_asl_margin, do_tversky, do_empty, use_emp_softcap, is_soft_targets,
    ) = ctx.flags
    d_logits = _vos_q4_g20d_lw_v2_bwd_op(
        grad_loss, logits_sub, targets_sub, ign_sub, has_ign, vf_sub, sw, gt_vis_ov, has_gv_ov, scale_w_ov, has_sw_ov,
        lw_meta, lw_imeta, lw_coeffs, synced_pack,
        ohem_w_buf, pos_w_buf, ls_buf,
        asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
        tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
        emp_w_buf, emp_margin_buf, emp_tau_buf,
        scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
        empty_topk_pixels, do_ohem, ohem_visible_only, use_ohem_ls,
        do_asl, asl_visible_only, use_asl_margin, do_tversky, do_empty, use_emp_softcap, is_soft_targets,
    )
    grads: list[Any] = [None] * 46
    grads[0] = d_logits
    return tuple(grads)


_vos_q4_g20d_lw_v2_fwd_op.register_autograd(
    _vos_q4_g20d_lw_v2_backward, setup_context=_vos_q4_g20d_lw_v2_setup_ctx
)


@torch.library.custom_op("second_opt::vos_q4_g20d_s4_unc_pass1_fwd", mutates_args=())
def _vos_q4_g20d_s4_unc_pass1_fwd_op(
    p1_sub: torch.Tensor, ul_sub: torch.Tensor, targets_full_sub: torch.Tensor, ign_full_sub: torch.Tensor, has_ign: bool,
    vf_sub: torch.Tensor, sw: torch.Tensor, gt_vis_sub: torch.Tensor, scale_w_sub: torch.Tensor,
    ohem_w_buf: torch.Tensor, pos_w_buf: torch.Tensor,
    asl_w_buf: torch.Tensor, asl_alpha_buf: torch.Tensor, asl_gp_buf: torch.Tensor,
    asl_gn_buf: torch.Tensor, asl_m_buf: torch.Tensor, asl_eps1_buf: torch.Tensor,
    tv_w_buf: torch.Tensor, tv_alpha_buf: torch.Tensor, tv_beta_buf: torch.Tensor, tv_gamma_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor, emp_w_buf: torch.Tensor, emp_margin_buf: torch.Tensor, emp_tau_buf: torch.Tensor,
    ddp_denoms_ov: torch.Tensor,
    empty_topk_pixels: int, do_pass1: bool, do_p1_ohem: bool, ohem_visible_only: bool,
    do_p1_asl: bool, asl_visible_only: bool, use_asl_margin: bool,
    do_p1_tv: bool, do_p1_empty: bool, use_emp_softcap: bool, do_unc: bool,
    sync_ddp_denoms: bool, ddp_group_name: str, ddp_ws_ov: int,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    return _exec_g20d_s4_unc_pass1_fwd(
        p1_sub, ul_sub, targets_full_sub, ign_full_sub, has_ign, vf_sub, sw, gt_vis_sub, scale_w_sub,
        ohem_w_buf, pos_w_buf,
        asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
        tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
        emp_w_buf, emp_margin_buf, emp_tau_buf,
        empty_topk_pixels, do_pass1, do_p1_ohem, ohem_visible_only,
        do_p1_asl, asl_visible_only, use_asl_margin,
        do_p1_tv, do_p1_empty, use_emp_softcap, do_unc, sync_ddp_denoms, ddp_group_name,
        ddp_denoms_override=ddp_denoms_ov if ddp_ws_ov > 0 else None,
        ddp_world_size_override=ddp_ws_ov,
    )


@_vos_q4_g20d_s4_unc_pass1_fwd_op.register_fake
def _vos_q4_g20d_s4_unc_pass1_fwd_fake(
    p1_sub: torch.Tensor, ul_sub: torch.Tensor, targets_full_sub: torch.Tensor,
    ign_full_sub: torch.Tensor, has_ign: bool, *args: Any,
):
    bsz, t_sub, _, h4, w4 = p1_sub.shape
    n_frames = bsz * t_sub
    dev = p1_sub.device
    return (
        torch.empty((2,), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, h4, w4), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, h4, w4), dtype=torch.uint8, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, h4, w4), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format)
        if has_ign else torch.empty((1,), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames,), dtype=torch.int32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, 20), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, 4), dtype=torch.int32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((n_frames, 8), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
        torch.empty((4,), dtype=torch.float32, device=dev, memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("second_opt::vos_q4_g20d_s4_unc_pass1_bwd", mutates_args=())
def _vos_q4_g20d_s4_unc_pass1_bwd_op(
    grad_losses2: torch.Tensor, p1_sub: torch.Tensor, ul_sub: torch.Tensor,
    targets_full_sub: torch.Tensor, ign_full_sub: torch.Tensor, has_ign: bool,
    vf_sub: torch.Tensor, sw: torch.Tensor, gt_vis_sub: torch.Tensor, scale_w_sub: torch.Tensor,
    gt_area_s4: torch.Tensor, flags_u8: torch.Tensor, ign_s4: torch.Tensor, has_area_cnt: torch.Tensor,
    s4_meta: torch.Tensor, s4_imeta: torch.Tensor, s4_coeffs: torch.Tensor, synced_pack: torch.Tensor,
    ohem_w_buf: torch.Tensor, pos_w_buf: torch.Tensor,
    asl_w_buf: torch.Tensor, asl_alpha_buf: torch.Tensor, asl_gp_buf: torch.Tensor,
    asl_gn_buf: torch.Tensor, asl_m_buf: torch.Tensor, asl_eps1_buf: torch.Tensor,
    tv_w_buf: torch.Tensor, tv_alpha_buf: torch.Tensor, tv_beta_buf: torch.Tensor, tv_gamma_buf: torch.Tensor,
    dice_eps_buf: torch.Tensor, emp_w_buf: torch.Tensor, emp_margin_buf: torch.Tensor, emp_tau_buf: torch.Tensor,
    empty_topk_pixels: int, do_pass1: bool, do_p1_ohem: bool, ohem_visible_only: bool,
    do_p1_asl: bool, asl_visible_only: bool, use_asl_margin: bool,
    do_p1_tv: bool, do_p1_empty: bool, use_emp_softcap: bool, do_unc: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _exec_g20d_s4_unc_pass1_bwd(
        grad_losses2, p1_sub, ul_sub, targets_full_sub, ign_full_sub, has_ign, vf_sub, sw, gt_vis_sub, scale_w_sub,
        gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs, synced_pack,
        ohem_w_buf, pos_w_buf,
        asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
        tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
        emp_w_buf, emp_margin_buf, emp_tau_buf,
        empty_topk_pixels, do_pass1, do_p1_ohem, ohem_visible_only,
        do_p1_asl, asl_visible_only, use_asl_margin,
        do_p1_tv, do_p1_empty, use_emp_softcap, do_unc,
    )


@_vos_q4_g20d_s4_unc_pass1_bwd_op.register_fake
def _vos_q4_g20d_s4_unc_pass1_bwd_fake(
    grad_losses2: torch.Tensor, p1_sub: torch.Tensor, ul_sub: torch.Tensor, *args: Any
):
    return (
        torch.empty(p1_sub.shape, dtype=p1_sub.dtype, device=p1_sub.device, memory_format=torch.contiguous_format),
        torch.empty(ul_sub.shape, dtype=ul_sub.dtype, device=ul_sub.device, memory_format=torch.contiguous_format),
    )


def _vos_q4_g20d_s4_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    (
        p1_sub, ul_sub, targets_full_sub, ign_full_sub, has_ign, vf_sub, sw, gt_vis_sub, scale_w_sub,
        ohem_w_buf, pos_w_buf,
        asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
        tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
        emp_w_buf, emp_margin_buf, emp_tau_buf, _ddp_denoms_ov,
        empty_topk_pixels, do_pass1, do_p1_ohem, ohem_visible_only,
        do_p1_asl, asl_visible_only, use_asl_margin,
        do_p1_tv, do_p1_empty, use_emp_softcap, do_unc, _sync_ddp_denoms, _ddp_group_name, _ddp_ws_ov,
    ) = inputs
    _, gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs, synced_pack = output
    ctx.save_for_backward(
        p1_sub, ul_sub, targets_full_sub, ign_full_sub, vf_sub, sw, gt_vis_sub, scale_w_sub,
        gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs, synced_pack,
        ohem_w_buf, pos_w_buf,
        asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
        tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
        emp_w_buf, emp_margin_buf, emp_tau_buf,
    )
    ctx.flags = (
        has_ign, empty_topk_pixels, do_pass1, do_p1_ohem, ohem_visible_only,
        do_p1_asl, asl_visible_only, use_asl_margin, do_p1_tv, do_p1_empty, use_emp_softcap, do_unc,
    )


def _vos_q4_g20d_s4_backward(ctx: Any, grad_losses2: torch.Tensor, *unused: Any):
    (
        p1_sub, ul_sub, targets_full_sub, ign_full_sub, vf_sub, sw, gt_vis_sub, scale_w_sub,
        gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs, synced_pack,
        ohem_w_buf, pos_w_buf,
        asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
        tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
        emp_w_buf, emp_margin_buf, emp_tau_buf,
    ) = ctx.saved_tensors
    (
        has_ign, empty_topk_pixels, do_pass1, do_p1_ohem, ohem_visible_only,
        do_p1_asl, asl_visible_only, use_asl_margin, do_p1_tv, do_p1_empty, use_emp_softcap, do_unc,
    ) = ctx.flags
    d_p1, d_ul = _vos_q4_g20d_s4_unc_pass1_bwd_op(
        grad_losses2, p1_sub, ul_sub, targets_full_sub, ign_full_sub, has_ign, vf_sub, sw, gt_vis_sub, scale_w_sub,
        gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs, synced_pack,
        ohem_w_buf, pos_w_buf,
        asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
        tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
        emp_w_buf, emp_margin_buf, emp_tau_buf,
        empty_topk_pixels, do_pass1, do_p1_ohem, ohem_visible_only,
        do_p1_asl, asl_visible_only, use_asl_margin, do_p1_tv, do_p1_empty, use_emp_softcap, do_unc,
    )
    grads: list[Any] = [None] * 40
    if do_pass1 and p1_sub.requires_grad:
        grads[0] = d_p1
    if do_unc and ul_sub.requires_grad:
        grads[1] = d_ul
    return tuple(grads)


_vos_q4_g20d_s4_unc_pass1_fwd_op.register_autograd(
    _vos_q4_g20d_s4_backward, setup_context=_vos_q4_g20d_s4_setup_ctx
)


def _register_g20d_autocast(op_name: str, op_fn: Any) -> None:
    def _ac_cuda(*args: Any, **kwargs: Any):
        with torch.amp.autocast(device_type="cuda", enabled=False):
            return op_fn(*args, **kwargs)

    def _ac_cpu(*args: Any, **kwargs: Any):
        with torch.amp.autocast(device_type="cpu", enabled=False):
            return op_fn(*args, **kwargs)

    _G20D_AUTOCAST_LIB.impl(op_name, _ac_cuda, "AutocastCUDA")
    _G20D_AUTOCAST_LIB.impl(op_name, _ac_cpu, "AutocastCPU")


@torch.library.custom_op("second_opt::check_ddp_aux_overflow_v1", mutates_args=())
def _vos_q4_g20d_check_ddp_aux_overflow_op(
    ovf: torch.Tensor, max_heads: int, local_overflow: bool = False
) -> None:
    if ovf.is_cuda and torch.cuda.is_current_stream_capturing():
        # Do NOT raise locally during CUDA Graph capture: aborting the overflowing rank before replay
        # strands healthy peers at their first replay collective. Both ranks complete capture with
        # identical `[3, 3, 58]` collectives and poison `total_loss` to NaN together on replay!
        return
    if local_overflow or float(ovf.item()) > 0.5:
        raise ValueError(
            f"DDP auxiliary mask sync supports at most {int(max_heads)} heads"
        )


@_vos_q4_g20d_check_ddp_aux_overflow_op.register_fake
def _(ovf: torch.Tensor, max_heads: int, local_overflow: bool = False) -> None:
    return None


for _g20d_op_name, _g20d_op_fn in (
    ("check_ddp_aux_overflow_v1", _vos_q4_g20d_check_ddp_aux_overflow_op),
    ("vos_q4_g20d_ddp_allreduce_sum", _vos_q4_g20d_ddp_allreduce_sum_op),
    ("vos_q4_g20d_pixel_core_fwd", _vos_q4_g20d_pixel_core_fwd_op),
    ("vos_q4_g20d_pixel_core_bwd", _vos_q4_g20d_pixel_core_bwd_op),
    ("vos_q4_g20d_lw_v2_fwd", _vos_q4_g20d_lw_v2_fwd_op),
    ("vos_q4_g20d_lw_v2_bwd", _vos_q4_g20d_lw_v2_bwd_op),
    ("vos_q4_g20d_s4_unc_pass1_fwd", _vos_q4_g20d_s4_unc_pass1_fwd_op),
    ("vos_q4_g20d_s4_unc_pass1_bwd", _vos_q4_g20d_s4_unc_pass1_bwd_op),
):
    _register_g20d_autocast(_g20d_op_name, _g20d_op_fn)

# Prevent Inductor/FX DCE or cross-collective reordering of DDP-capable forward ops under torch.compile
for _g20d_eff_op in (
    _vos_q4_g20d_check_ddp_aux_overflow_op,
    _vos_q4_g20d_ddp_allreduce_sum_op,
    _vos_q4_g20d_pixel_core_fwd_op,
    _vos_q4_g20d_lw_v2_fwd_op,
    _vos_q4_g20d_s4_unc_pass1_fwd_op,
):
    _g20d_eff_op.register_effect(torch.library.EffectType.ORDERED)


# ---------------------------------------------------------------------------
# Lean Eager `torch.autograd.Function` Wrappers (Zero SliceBackward0 + #1891 Safe!)
# ---------------------------------------------------------------------------
class _VOSQ4G20DMainLossFn(torch.autograd.Function):
    """Fused full-tensor eager autograd node for `t=1..T-1` prop (9 losses) + `t=0` recon."""

    @staticmethod
    def forward(
        ctx: Any,
        logits_in: torch.Tensor,
        occ_in: torch.Tensor,
        targets_in: torch.Tensor,
        ign_full: torch.Tensor,
        dist_full: torch.Tensor,
        vf_prop: torch.Tensor,
        vf_t0: torch.Tensor,
        sw: torch.Tensor,
        eff_w9_buf: torch.Tensor,
        ohem_w_buf: torch.Tensor,
        ohem_top_frac_buf: torch.Tensor,
        pos_w_buf: torch.Tensor,
        bd_w_buf: torch.Tensor,
        ls_buf: torch.Tensor,
        tv_w_buf: torch.Tensor,
        tv_alpha_buf: torch.Tensor,
        tv_beta_buf: torch.Tensor,
        tv_gamma_buf: torch.Tensor,
        bd_tv_alpha_buf: torch.Tensor,
        bd_tv_beta_buf: torch.Tensor,
        bd_tv_gamma_buf: torch.Tensor,
        dice_eps_buf: torch.Tensor,
        emp_w_buf: torch.Tensor,
        emp_margin_buf: torch.Tensor,
        emp_tau_buf: torch.Tensor,
        scale_beta_buf: torch.Tensor,
        scale_ref_buf: torch.Tensor,
        scale_min_buf: torch.Tensor,
        scale_max_buf: torch.Tensor,
        dist_margin_buf: torch.Tensor,
        dist_gamma_buf: torch.Tensor,
        dist_min_px_buf: torch.Tensor,
        dist_topk_k_buf: torch.Tensor,
        dist_topk_blend_buf: torch.Tensor,
        occ_pw_buf: torch.Tensor,
        occ_fg_pos_buf: torch.Tensor,
        occ_fg_neg_buf: torch.Tensor,
        occ_ia_alpha_buf: torch.Tensor,
        occ_ia_min_buf: torch.Tensor,
        occ_vfl_floor_buf: torch.Tensor,
        occ_vfl_alpha_buf: torch.Tensor,
        occ_iou_eps_buf: torch.Tensor,
        asl_w_buf: torch.Tensor,
        asl_alpha_buf: torch.Tensor,
        asl_gp_buf: torch.Tensor,
        asl_gn_buf: torch.Tensor,
        asl_m_buf: torch.Tensor,
        asl_eps1_buf: torch.Tensor,
        recon_w_buf: torch.Tensor,
        lov_seed_buf: torch.Tensor,
        cfg: tuple[Any, ...],
    ):
        (
            has_ign, need_occ, do_dist, do_dist_topk, do_prompt_recon,
            ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
            lovasz_error_ordered, do_ohem, ohem_visible_only, enable_boundary, use_ohem_ls,
            do_tversky, do_bd_tversky, do_empty, do_jemp, use_emp_softcap,
            do_lovasz, do_occ, do_occ_focal, occ_mode_id, occ_guard_has_vp,
            do_asl, asl_visible_only, asl_use_boundary_weight, use_asl_margin,
            sync_ddp_denoms, ddp_group_name, ddp_denoms_override, ddp_world_size_override,
            lov_seed_i, stream, use_cache, causal_frontier_ramp, occ_void_absent_guard,
        ) = cfg
        dev = logits_in.device
        empty_f = _get_dummies(dev, use_cache=use_cache)[0]
        logits_prop = logits_in[:, 1:]
        targets_prop = targets_in[:, 1:]
        ign_prop = ign_full[:, 1:] if has_ign else empty_f
        dist_prop = dist_full[:, 1:] if do_dist else empty_f
        occ_sub = (occ_in[:, 1:, 0] if occ_in.ndim == 3 else occ_in[:, 1:]) if need_occ else empty_f

        main_total = torch.empty((), dtype=torch.float32, device=dev)
        (
            losses9, gt_vis_2d, scale_w_2d, meta, imeta, band_u8, lov_idx, lov_dz, dist_clean_u8, synced_pack
        ) = _exec_g20d_pixel_core_fwd(
            logits_prop, targets_prop, ign_prop, has_ign, occ_sub, need_occ, dist_prop, do_dist,
            vf_prop, sw, empty_f, False, empty_f, False,
            ohem_w_buf, ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf,
            tv_alpha_buf, tv_beta_buf, tv_gamma_buf, bd_tv_alpha_buf, bd_tv_beta_buf, bd_tv_gamma_buf,
            dice_eps_buf, emp_margin_buf, emp_tau_buf,
            scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
            occ_pw_buf, occ_fg_pos_buf, occ_fg_neg_buf, occ_ia_alpha_buf, occ_ia_min_buf,
            occ_vfl_floor_buf, occ_vfl_alpha_buf, occ_iou_eps_buf,
            asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf, lov_seed_buf,
            ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
            lovasz_error_ordered, do_ohem, ohem_visible_only, enable_boundary, use_ohem_ls,
            do_tversky, do_bd_tversky, do_empty, do_jemp, use_emp_softcap,
            do_lovasz, do_dist, do_dist_topk, do_occ, do_occ_focal, occ_mode_id,
            occ_guard_has_vp, do_asl, asl_visible_only, asl_use_boundary_weight, use_asl_margin,
            sync_ddp_denoms, ddp_group_name, False, False,
            causal_frontier_ramp=causal_frontier_ramp,
            occ_void_absent_guard=occ_void_absent_guard,
            eff_w9_buf=eff_w9_buf, total_out=main_total, lov_seed_i=lov_seed_i,
            ddp_denoms_override=ddp_denoms_override, ddp_world_size_override=ddp_world_size_override,
            stream=stream, use_cache=use_cache, compiling=False, trust_bufs=True,
        )

        if do_prompt_recon:
            ign_t0 = ign_full[:, :1] if has_ign else empty_f
            recon_weighted = torch.empty((), dtype=torch.float32, device=dev)
            recon_raw, lw_meta, lw_imeta, lw_coeffs, lw_synced = _exec_g20d_lw_v2_fwd(
                logits_in[:, :1], targets_in[:, :1], ign_t0, has_ign, vf_t0, sw,
                empty_f, False, empty_f, False,
                ohem_w_buf, pos_w_buf, ls_buf,
                asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
                tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
                emp_w_buf, emp_margin_buf, emp_tau_buf,
                scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
                empty_topk_pixels, do_ohem, ohem_visible_only, use_ohem_ls,
                do_asl, asl_visible_only, use_asl_margin,
                do_tversky, do_empty, use_emp_softcap, sync_ddp_denoms, ddp_group_name, False,
                outer_w_buf=recon_w_buf, outer_scale=1.0, weighted_out=recon_weighted,
                stream=stream, use_cache=use_cache, compiling=False, trust_bufs=True,
            )
            main_total.add_(recon_weighted)
        else:
            recon_raw = empty_f[0]
            lw_meta = lw_imeta = lw_coeffs = lw_synced = empty_f

        ctx.save_for_backward(
            logits_in, occ_in, targets_in, ign_full, dist_full, vf_prop, vf_t0, sw, eff_w9_buf,
            meta, imeta, band_u8, lov_idx, lov_dz, dist_clean_u8, synced_pack,
            lw_meta, lw_imeta, lw_coeffs, lw_synced,
            ohem_w_buf, ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf,
            tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf,
            bd_tv_alpha_buf, bd_tv_beta_buf, bd_tv_gamma_buf, dice_eps_buf,
            emp_w_buf, emp_margin_buf, emp_tau_buf,
            scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
            occ_pw_buf, occ_fg_pos_buf, occ_fg_neg_buf, occ_ia_alpha_buf, occ_ia_min_buf,
            occ_vfl_floor_buf, occ_vfl_alpha_buf, occ_iou_eps_buf,
            asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf, recon_w_buf,
        )
        ctx.cfg = cfg
        ctx.mark_non_differentiable(losses9, recon_raw, gt_vis_2d, scale_w_2d)
        return main_total, losses9, recon_raw, gt_vis_2d, scale_w_2d

    @staticmethod
    def backward(ctx: Any, grad_total: torch.Tensor, _g9: Any, _gr: Any, _ggv: Any, _gsw: Any):
        (
            logits_in, occ_in, targets_in, ign_full, dist_full, vf_prop, vf_t0, sw, eff_w9_buf,
            meta, imeta, band_u8, lov_idx, lov_dz, dist_clean_u8, synced_pack,
            lw_meta, lw_imeta, lw_coeffs, lw_synced,
            ohem_w_buf, ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf,
            tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf,
            bd_tv_alpha_buf, bd_tv_beta_buf, bd_tv_gamma_buf, dice_eps_buf,
            emp_w_buf, emp_margin_buf, emp_tau_buf,
            scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
            occ_pw_buf, occ_fg_pos_buf, occ_fg_neg_buf, occ_ia_alpha_buf, occ_ia_min_buf,
            occ_vfl_floor_buf, occ_vfl_alpha_buf, occ_iou_eps_buf,
            asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf, recon_w_buf,
        ) = ctx.saved_tensors
        (
            has_ign, need_occ, do_dist, do_dist_topk, do_prompt_recon,
            ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
            lovasz_error_ordered, do_ohem, ohem_visible_only, enable_boundary, use_ohem_ls,
            do_tversky, do_bd_tversky, do_empty, do_jemp, use_emp_softcap,
            do_lovasz, do_occ, do_occ_focal, occ_mode_id, occ_guard_has_vp,
            do_asl, asl_visible_only, asl_use_boundary_weight, use_asl_margin,
            sync_ddp_denoms, ddp_group_name, _ddp_denoms_override, ddp_world_size_override,
            _lov_seed_i, _st_fwd, _uc_fwd, causal_frontier_ramp, occ_void_absent_guard,
        ) = ctx.cfg
        dev = logits_in.device
        uc = _can_use_cache(dev, False)
        st = torch.cuda.current_stream(dev).cuda_stream if logits_in.is_cuda else 0
        empty_f = _get_dummies(dev, use_cache=uc)[0]

        want_dl = logits_in.requires_grad
        want_do = need_occ and occ_in.requires_grad
        d_logits_full = (
            torch.empty(logits_in.shape, dtype=logits_in.dtype, device=dev, memory_format=torch.contiguous_format)
            if want_dl else None
        )
        d_occ_full = (
            torch.empty(occ_in.shape, dtype=occ_in.dtype, device=dev, memory_format=torch.contiguous_format)
            if want_do else None
        )

        ign_prop = ign_full[:, 1:] if has_ign else empty_f
        dist_prop = dist_full[:, 1:] if do_dist else empty_f
        occ_sub = (occ_in[:, 1:, 0] if occ_in.ndim == 3 else occ_in[:, 1:]) if need_occ else empty_f

        if want_dl or want_do:
            _exec_g20d_pixel_core_bwd(
                grad_total, logits_in[:, 1:], targets_in[:, 1:], ign_prop, has_ign,
                occ_sub, need_occ, dist_prop, do_dist, vf_prop, sw, empty_f, False, empty_f, False,
                meta, imeta, band_u8, lov_idx, lov_dz, dist_clean_u8, synced_pack,
                ohem_w_buf, ohem_top_frac_buf, pos_w_buf, bd_w_buf, ls_buf,
                tv_alpha_buf, tv_beta_buf, tv_gamma_buf, bd_tv_alpha_buf, bd_tv_beta_buf, bd_tv_gamma_buf,
                dice_eps_buf, emp_margin_buf, emp_tau_buf,
                scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
                dist_margin_buf, dist_gamma_buf, dist_min_px_buf, dist_topk_k_buf, dist_topk_blend_buf,
                occ_pw_buf, occ_fg_pos_buf, occ_fg_neg_buf, occ_ia_alpha_buf, occ_ia_min_buf,
                occ_vfl_floor_buf, occ_vfl_alpha_buf, occ_iou_eps_buf,
                asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
                ohem_min_pixels, boundary_radius, empty_topk_pixels, lovasz_num_points, dist_guard_radius,
                lovasz_error_ordered, do_ohem if want_dl else False, ohem_visible_only, enable_boundary, use_ohem_ls,
                do_tversky if want_dl else False, do_bd_tversky if want_dl else False,
                do_empty if want_dl else False, do_jemp, use_emp_softcap,
                do_lovasz if want_dl else False, do_dist if want_dl else False, do_dist_topk if want_dl else False,
                do_occ, do_occ_focal, occ_mode_id, occ_guard_has_vp,
                do_asl if want_dl else False, asl_visible_only, asl_use_boundary_weight, use_asl_margin,
                sync_ddp_denoms, ddp_group_name, False, False,
                causal_frontier_ramp=causal_frontier_ramp,
                occ_void_absent_guard=occ_void_absent_guard,
                eff_w9_buf=eff_w9_buf,
                d_logits_out=d_logits_full[:, 1:] if d_logits_full is not None else None,
                d_occ_out=d_occ_full, write_full_occ=True,
                ddp_world_size_override=ddp_world_size_override,
                stream=st, use_cache=uc, compiling=False, trust_bufs=True,
            )

        if d_logits_full is not None:
            if do_prompt_recon:
                ign_t0 = ign_full[:, :1] if has_ign else empty_f
                _exec_g20d_lw_v2_bwd(
                    grad_total, logits_in[:, :1], targets_in[:, :1], ign_t0, has_ign, vf_t0, sw,
                    empty_f, False, empty_f, False, lw_meta, lw_imeta, lw_coeffs, lw_synced,
                    ohem_w_buf, pos_w_buf, ls_buf,
                    asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
                    tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
                    emp_w_buf, emp_margin_buf, emp_tau_buf,
                    scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
                    empty_topk_pixels, do_ohem, ohem_visible_only, use_ohem_ls,
                    do_asl, asl_visible_only, use_asl_margin,
                    do_tversky, do_empty, use_emp_softcap, False,
                    outer_w_buf=recon_w_buf, outer_scale=1.0,
                    d_logits_out=d_logits_full[:, :1],
                    stream=st, compiling=False, trust_bufs=True,
                )
            else:
                d_logits_full[:, 0].zero_()

        return (d_logits_full, d_occ_full) + (None,) * 49


class _VOSQ4G20DAuxLwFn(torch.autograd.Function):
    """Fused full-tensor eager autograd node for native-res aux supervision."""

    @staticmethod
    def forward(
        ctx: Any,
        aux_in: torch.Tensor,
        targets_prop: torch.Tensor,
        ign_prop: torch.Tensor,
        ign_native: torch.Tensor,
        vf_prop: torch.Tensor,
        sw: torch.Tensor,
        gt_vis_prop: torch.Tensor,
        scale_w_prop: torch.Tensor,
        ohem_w_buf: torch.Tensor,
        pos_w_buf: torch.Tensor,
        ls_buf: torch.Tensor,
        asl_w_buf: torch.Tensor,
        asl_alpha_buf: torch.Tensor,
        asl_gp_buf: torch.Tensor,
        asl_gn_buf: torch.Tensor,
        asl_m_buf: torch.Tensor,
        asl_eps1_buf: torch.Tensor,
        tv_w_buf: torch.Tensor,
        tv_alpha_buf: torch.Tensor,
        tv_beta_buf: torch.Tensor,
        tv_gamma_buf: torch.Tensor,
        dice_eps_buf: torch.Tensor,
        emp_w_buf: torch.Tensor,
        emp_margin_buf: torch.Tensor,
        emp_tau_buf: torch.Tensor,
        scale_beta_buf: torch.Tensor,
        scale_ref_buf: torch.Tensor,
        scale_min_buf: torch.Tensor,
        scale_max_buf: torch.Tensor,
        aux_w_buf: torch.Tensor,
        ddp_denoms_ov: torch.Tensor,
        cfg: tuple[Any, ...],
    ):
        (
            has_ign, use_src_ign_native, ha, wa, empty_topk_pixels, do_ohem, ohem_visible_only, use_ohem_ls,
            do_asl, asl_visible_only, use_asl_margin, do_tversky, do_empty, use_emp_softcap,
            sync_ddp_denoms, ddp_group_name, ddp_ws_ov, outer_scale, stream, use_cache,
        ) = cfg
        dev = aux_in.device
        empty_f = _get_dummies(dev, use_cache=use_cache)[0]
        t_aux, ign_aux_buf = _exec_downsample_aux(targets_prop, ign_prop, has_ign, ha, wa, stream=stream, compiling=False)
        ign_in = ign_native if (has_ign and use_src_ign_native) else (ign_aux_buf if has_ign else empty_f)
        weighted_out = torch.empty((), dtype=torch.float32, device=dev)
        raw_loss, lw_meta, lw_imeta, lw_coeffs, lw_synced = _exec_g20d_lw_v2_fwd(
            aux_in[:, 1:], t_aux, ign_in, has_ign, vf_prop, sw, gt_vis_prop, True, scale_w_prop, True,
            ohem_w_buf, pos_w_buf, ls_buf,
            asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
            tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
            emp_w_buf, emp_margin_buf, emp_tau_buf,
            scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            empty_topk_pixels, do_ohem, ohem_visible_only, use_ohem_ls,
            do_asl, asl_visible_only, use_asl_margin, do_tversky, do_empty, use_emp_softcap,
            sync_ddp_denoms, ddp_group_name, True,
            outer_w_buf=aux_w_buf, outer_scale=outer_scale, weighted_out=weighted_out,
            ddp_denoms_override=ddp_denoms_ov if ddp_ws_ov > 0 else None,
            ddp_world_size_override=ddp_ws_ov,
            stream=stream, use_cache=use_cache, compiling=False, trust_bufs=True,
        )
        ctx.save_for_backward(
            aux_in, t_aux, ign_in, vf_prop, sw, gt_vis_prop, scale_w_prop, lw_meta, lw_imeta, lw_coeffs, lw_synced,
            ohem_w_buf, pos_w_buf, ls_buf,
            asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
            tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
            emp_w_buf, emp_margin_buf, emp_tau_buf,
            scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf, aux_w_buf,
        )
        ctx.cfg = cfg
        ctx.mark_non_differentiable(raw_loss)
        return weighted_out, raw_loss

    @staticmethod
    def backward(ctx: Any, grad_weighted: torch.Tensor, _g_raw: Any):
        (
            aux_in, t_aux, ign_in, vf_prop, sw, gt_vis_prop, scale_w_prop, lw_meta, lw_imeta, lw_coeffs, lw_synced,
            ohem_w_buf, pos_w_buf, ls_buf,
            asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
            tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
            emp_w_buf, emp_margin_buf, emp_tau_buf,
            scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf, aux_w_buf,
        ) = ctx.saved_tensors
        (
            has_ign, _use_src_ign_native, _ha, _wa, empty_topk_pixels, do_ohem, ohem_visible_only, use_ohem_ls,
            do_asl, asl_visible_only, use_asl_margin, do_tversky, do_empty, use_emp_softcap,
            _sync_ddp_denoms, _ddp_group_name, _ddp_ws_ov, outer_scale, _st, _uc,
        ) = ctx.cfg
        if not aux_in.requires_grad:
            return (None,) * 32
        dev = aux_in.device
        st = torch.cuda.current_stream(dev).cuda_stream if aux_in.is_cuda else 0
        d_aux_full = torch.empty(aux_in.shape, dtype=aux_in.dtype, device=dev, memory_format=torch.contiguous_format)
        d_aux_full[:, 0].zero_()
        _exec_g20d_lw_v2_bwd(
            grad_weighted, aux_in[:, 1:], t_aux, ign_in, has_ign, vf_prop, sw,
            gt_vis_prop, True, scale_w_prop, True, lw_meta, lw_imeta, lw_coeffs, lw_synced,
            ohem_w_buf, pos_w_buf, ls_buf,
            asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
            tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
            emp_w_buf, emp_margin_buf, emp_tau_buf,
            scale_beta_buf, scale_ref_buf, scale_min_buf, scale_max_buf,
            empty_topk_pixels, do_ohem, ohem_visible_only, use_ohem_ls,
            do_asl, asl_visible_only, use_asl_margin, do_tversky, do_empty, use_emp_softcap, True,
            outer_w_buf=aux_w_buf, outer_scale=outer_scale, d_logits_out=d_aux_full[:, 1:],
            stream=st, compiling=False, trust_bufs=True,
        )
        return (d_aux_full,) + (None,) * 31


class _VOSQ4G20DS4FullFn(torch.autograd.Function):
    """Fused full-tensor eager autograd node for `s=4` `Pass1 + Uncertainty`."""

    @staticmethod
    def forward(
        ctx: Any,
        p1_in: torch.Tensor,
        ul_in: torch.Tensor,
        targets_prop: torch.Tensor,
        ign_prop: torch.Tensor,
        vf_prop: torch.Tensor,
        sw: torch.Tensor,
        gt_vis_prop: torch.Tensor,
        scale_w_prop: torch.Tensor,
        eff_s4_w2_buf: torch.Tensor,
        ohem_w_buf: torch.Tensor,
        pos_w_buf: torch.Tensor,
        asl_w_buf: torch.Tensor,
        asl_alpha_buf: torch.Tensor,
        asl_gp_buf: torch.Tensor,
        asl_gn_buf: torch.Tensor,
        asl_m_buf: torch.Tensor,
        asl_eps1_buf: torch.Tensor,
        tv_w_buf: torch.Tensor,
        tv_alpha_buf: torch.Tensor,
        tv_beta_buf: torch.Tensor,
        tv_gamma_buf: torch.Tensor,
        dice_eps_buf: torch.Tensor,
        emp_w_buf: torch.Tensor,
        emp_margin_buf: torch.Tensor,
        emp_tau_buf: torch.Tensor,
        ddp_denoms_ov: torch.Tensor,
        cfg: tuple[Any, ...],
    ):
        (
            has_ign, empty_topk_pixels, do_pass1, do_p1_ohem, ohem_visible_only,
            do_p1_asl, asl_visible_only, use_asl_margin, do_p1_tv, do_p1_empty,
            use_emp_softcap, do_unc, sync_ddp_denoms, ddp_group_name, ddp_ws_ov, stream, use_cache,
        ) = cfg
        dev = p1_in.device
        s4_total = torch.empty((), dtype=torch.float32, device=dev)
        losses2, gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs, s4_synced = _exec_g20d_s4_unc_pass1_fwd(
            p1_in[:, 1:], ul_in[:, 1:], targets_prop, ign_prop, has_ign, vf_prop, sw, gt_vis_prop, scale_w_prop,
            ohem_w_buf, pos_w_buf,
            asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
            tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
            emp_w_buf, emp_margin_buf, emp_tau_buf,
            empty_topk_pixels, do_pass1, do_p1_ohem, ohem_visible_only,
            do_p1_asl, asl_visible_only, use_asl_margin,
            do_p1_tv, do_p1_empty, use_emp_softcap, do_unc, sync_ddp_denoms, ddp_group_name,
            eff_s4_w2_buf=eff_s4_w2_buf, total_out=s4_total,
            ddp_denoms_override=ddp_denoms_ov if ddp_ws_ov > 0 else None,
            ddp_world_size_override=ddp_ws_ov,
            stream=stream, use_cache=use_cache, compiling=False, trust_bufs=True,
        )
        ctx.save_for_backward(
            p1_in, ul_in, targets_prop, ign_prop, vf_prop, sw, gt_vis_prop, scale_w_prop, eff_s4_w2_buf,
            gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs, s4_synced,
            ohem_w_buf, pos_w_buf,
            asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
            tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
            emp_w_buf, emp_margin_buf, emp_tau_buf,
        )
        ctx.cfg = cfg
        ctx.mark_non_differentiable(losses2)
        return s4_total, losses2

    @staticmethod
    def backward(ctx: Any, grad_total: torch.Tensor, _gl2: Any):
        (
            p1_in, ul_in, targets_prop, ign_prop, vf_prop, sw, gt_vis_prop, scale_w_prop, eff_s4_w2_buf,
            gt_area_s4, flags_u8, ign_s4, has_area_cnt, s4_meta, s4_imeta, s4_coeffs, s4_synced,
            ohem_w_buf, pos_w_buf,
            asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
            tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
            emp_w_buf, emp_margin_buf, emp_tau_buf,
        ) = ctx.saved_tensors
        (
            has_ign, empty_topk_pixels, do_pass1, do_p1_ohem, ohem_visible_only,
            do_p1_asl, asl_visible_only, use_asl_margin, do_p1_tv, do_p1_empty,
            use_emp_softcap, do_unc, _sync_ddp_denoms, _ddp_group_name, _ddp_ws_ov, _st, _uc,
        ) = ctx.cfg
        dev = p1_in.device
        want_p1 = do_pass1 and p1_in.requires_grad
        want_ul = do_unc and ul_in.requires_grad
        if not (want_p1 or want_ul):
            return (None,) * 27
        st = torch.cuda.current_stream(dev).cuda_stream if p1_in.is_cuda else 0
        d_p1_full = (
            torch.empty(p1_in.shape, dtype=p1_in.dtype, device=dev, memory_format=torch.contiguous_format)
            if want_p1 else None
        )
        if d_p1_full is not None:
            d_p1_full[:, 0].zero_()
        d_ul_full = (
            torch.empty(ul_in.shape, dtype=ul_in.dtype, device=dev, memory_format=torch.contiguous_format)
            if want_ul else None
        )
        if d_ul_full is not None:
            d_ul_full[:, 0].zero_()

        _exec_g20d_s4_unc_pass1_bwd(
            grad_total, p1_in[:, 1:], ul_in[:, 1:], targets_prop, ign_prop, has_ign,
            vf_prop, sw, gt_vis_prop, scale_w_prop, gt_area_s4, flags_u8, ign_s4, has_area_cnt,
            s4_meta, s4_imeta, s4_coeffs, s4_synced,
            ohem_w_buf, pos_w_buf,
            asl_w_buf, asl_alpha_buf, asl_gp_buf, asl_gn_buf, asl_m_buf, asl_eps1_buf,
            tv_w_buf, tv_alpha_buf, tv_beta_buf, tv_gamma_buf, dice_eps_buf,
            emp_w_buf, emp_margin_buf, emp_tau_buf,
            empty_topk_pixels, want_p1, do_p1_ohem, ohem_visible_only,
            do_p1_asl, asl_visible_only, use_asl_margin, do_p1_tv, do_p1_empty, use_emp_softcap, want_ul,
            eff_s4_w2_buf=eff_s4_w2_buf,
            d_p1_out=d_p1_full[:, 1:] if d_p1_full is not None else None,
            d_ul_out=d_ul_full[:, 1:] if d_ul_full is not None else None,
            scalar_grad=True, stream=st, compiling=False, trust_bufs=True,
        )
        return (d_p1_full, d_ul_full) + (None,) * 25


_DDP_AUX_MAX_HEADS: int = 16
# Fixed packed DDP denominator vector layout (length = 3 * _DDP_AUX_MAX_HEADS + 10 = 58):
#   [0..31]    : (vis_k, fw_k) for aux_mask_logits[k], k = 0..15
#   [32..47]   : present_k (1.0 if aux_mask_logits[k] present on this rank else 0.0), k = 0..15
#   [48,49,50] : (vis_p1, fw_p1, vis_unc) for S4 pass1 + unc
#   [51]       : corr_aux denom
#   [52]       : proto denom
#   [53]       : pointrend denom
#   [54]       : flicker_mask denom
#   [55]       : flicker_occ denom
#   [56]       : occ_brier denom
#   [57]       : aux_head_overflow flag (1.0 if len(aux_mask_logits) > _DDP_AUX_MAX_HEADS on any rank)
_DDP_AUX_PRES_OFF: int = 2 * _DDP_AUX_MAX_HEADS
_DDP_AUX_S4_OFF: int = 3 * _DDP_AUX_MAX_HEADS
_DDP_AUX_CORR_OFF: int = _DDP_AUX_S4_OFF + 3
_DDP_AUX_PROTO_OFF: int = _DDP_AUX_S4_OFF + 4
_DDP_AUX_PR_OFF: int = _DDP_AUX_S4_OFF + 5
_DDP_AUX_FL_OFF: int = _DDP_AUX_S4_OFF + 6
_DDP_AUX_FLO_OFF: int = _DDP_AUX_S4_OFF + 7
_DDP_AUX_BR_OFF: int = _DDP_AUX_S4_OFF + 8
_DDP_AUX_OVF_OFF: int = _DDP_AUX_S4_OFF + 9
_DDP_AUX_PACK_LEN: int = _DDP_AUX_S4_OFF + 10


def _normalize_supervise_frame_mask(
    supervise_frame_mask: torch.Tensor,
    bsz: int,
    t_len: int,
    device: torch.device,
) -> torch.Tensor:
    sm = supervise_frame_mask.to(device=device)
    if sm.ndim == 3 and sm.shape[-1] == 1:
        sm = sm.squeeze(-1)
    if sm.ndim == 1 and sm.shape[0] == t_len:
        sm = sm.unsqueeze(0).expand(bsz, t_len)
    elif sm.ndim == 2 and sm.shape == (1, t_len):
        sm = sm.expand(bsz, t_len)
    elif sm.ndim != 2 or tuple(sm.shape) != (bsz, t_len):
        raise ValueError(
            f"supervise_frame_mask shape {tuple(supervise_frame_mask.shape)} incompatible with (B={bsz}, T={t_len})"
        )
    if sm.dtype == torch.bool:
        return sm.to(dtype=torch.float32)
    sm_fl = sm.to(dtype=torch.float32)
    return torch.where(torch.isfinite(sm_fl), sm_fl.clamp(0.0, 1.0), torch.zeros_like(sm_fl))


def _get_active_ddp_ws(sync_now: bool, ddp_group_name: str) -> int:
    if sync_now and dist.is_available() and dist.is_initialized():
        grp = _resolve_ddp_group(ddp_group_name)
        ws = dist.get_world_size(grp)
        if ws > 1:
            return int(ws)
    return 1


def _ddp_scale_factor(loc_d: torch.Tensor, glob_d: torch.Tensor, inv_ws: float) -> torch.Tensor:
    glob_s = glob_d.clamp(min=1.0) * inv_ws
    return torch.where(glob_d > 0.0, loc_d.clamp(min=1.0) / glob_s, torch.zeros_like(glob_d))


def _s4_has_vp_mask(ign_prop: torch.Tensor, vf_prop: torch.Tensor, h4: int, w4: int) -> torch.Tensor:
    bsz, t_sub, _, hf, wf = ign_prop.shape
    n_fr = bsz * t_sub
    if n_fr == 0:
        return vf_prop
    ign_2d = ign_prop.float().reshape(n_fr, 1, hf, wf)
    if hf == h4 and wf == w4:
        ign_g = ign_2d
    elif hf >= h4 and wf >= w4 and (hf % h4 == 0) and (wf % w4 == 0):
        ign_g = F.max_pool2d(ign_2d, kernel_size=(hf // h4, wf // w4), stride=(hf // h4, wf // w4))
    else:
        ign_g = F.adaptive_max_pool2d(ign_2d, output_size=(h4, w4))
    has_vp = (ign_g.reshape(bsz, t_sub, 1, h4, w4) < 1.0).any(dim=(2, 3, 4)).to(dtype=torch.float32)
    return has_vp * vf_prop


# ---------------------------------------------------------------------------
# Drop-In `VOSLossQ4Gen20D(VOSLossQ4)` Module + Patchers
# ---------------------------------------------------------------------------
class VOSLossQ4Gen20D(VOSLossQ4):
    """Gen 20D Blackwell Fused `VOSLossQ4` drop-in extension implementing `L0–L4` (`<= 0 ms` overhead)."""

    def __init__(
        self,
        base: VOSLoss | nn.Module,
        *,
        config: Gen20DLossConfig | None = None,
        device: torch.device | str | None = None,
        compile_core: bool = False,
        mode: str = "default",
        dynamic: bool = False,
        fullgraph: bool = True,
        ohem_max_frac: float | None = None,
        lovasz_seed: int = 1337,
        fixed_lovasz_seed: bool = False,
        enable_distractor_schedule: bool = False,
        enable_proto_schedule: bool = False,
        enable_flicker_schedule: bool = False,
        enable_occ_brier_schedule: bool = False,
        enable_asl_schedule: bool = False,
        distractor_topk_pixels: int | None = None,
        distractor_topk_blend: float | None = None,
        distractor_min_pixels: float | None = None,
        proto_loss_weight: float | None = None,
        proto_margin_same: float | None = None,
        proto_margin_anc: float | None = None,
        flicker_loss_weight: float | None = None,
        flicker_occ_weight: float | None = None,
        occ_brier_weight: float | None = None,
        # L0–L4 keyword overrides (override `config` if explicitly provided)
        ohem_weight: float | None = None,
        sync_ddp_denoms: bool | None = None,
        ddp_group: Any = None,
        occ_guard_has_vp: bool | None = None,
        ohem_visible_only: bool | None = None,
        empty_softcap_tau: float | None = None,
        occ_focal_gamma_neg: float | None = None,
        asl_focal_weight: float | None = None,
        asl_alpha: float | None = None,
        asl_gamma_pos: float | None = None,
        asl_gamma_neg: float | None = None,
        asl_margin_neg: float | None = None,
        asl_poly1_eps: float | None = None,
        asl_visible_only: bool | None = None,
        asl_use_boundary_weight: bool | None = None,
        occ_mode: str | None = None,
        occ_ia_alpha: float | None = None,
        occ_ia_min: float | None = None,
        occ_vfl_floor: float | None = None,
        occ_vfl_alpha: float | None = None,
        occ_iou_eps: float | None = None,
        boundary_tversky_alpha: float | None = None,
        boundary_tversky_beta: float | None = None,
        tversky_gamma: float | None = None,
        boundary_tversky_gamma: float | None = None,
        lovasz_error_ordered: bool | None = None,
        scale_aux_empty_topk: bool | None = None,
        causal_frontier_ramp: bool | None = None,
        occ_void_absent_guard: bool | None = None,
    ) -> None:
        cfg = config if config is not None else Gen20DLossConfig()

        # Defer torch.compile until all Gen 20D buffers & flags are registered
        super().__init__(
            base,
            device=device,
            compile_core=False,
            mode=mode,
            dynamic=dynamic,
            fullgraph=fullgraph,
            ohem_max_frac=ohem_max_frac,
            lovasz_seed=lovasz_seed,
            fixed_lovasz_seed=fixed_lovasz_seed,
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

        dev = self._buf_zero.device
        object.__setattr__(self, "_buffers_ready", False)
        self._compile_core = bool(compile_core)
        self._g20d_native = True

        if ohem_weight is not None:
            ow_init = max(0.0, float(ohem_weight))
            self._py_scalars["ohem_weight"] = ow_init
            self._buf_ohem_weight.fill_(ow_init)
            self._buf_w8[0].fill_(ow_init)
            self._buf_call_w8[0].fill_(ow_init)
            self._enable_ohem = ow_init > 0.0

        # Resolve L0–L4 structural flags
        self.sync_ddp_denoms: bool = bool(cfg.sync_ddp_denoms if sync_ddp_denoms is None else sync_ddp_denoms)
        self._ddp_group_name: str = str(getattr(ddp_group, "group_name", "")) if ddp_group is not None else ""
        self.occ_guard_has_vp: bool = bool(cfg.occ_guard_has_vp if occ_guard_has_vp is None else occ_guard_has_vp)
        self.ohem_visible_only: bool = bool(cfg.ohem_visible_only if ohem_visible_only is None else ohem_visible_only)
        self.asl_visible_only: bool = bool(cfg.asl_visible_only if asl_visible_only is None else asl_visible_only)
        self.asl_use_boundary_weight: bool = bool(
            cfg.asl_use_boundary_weight if asl_use_boundary_weight is None else asl_use_boundary_weight
        )

        occ_mode_val = str(cfg.occ_mode if occ_mode is None else occ_mode).strip().lower()
        if occ_mode_val not in _OCC_MODES:
            raise ValueError(f"Unsupported occ_mode={occ_mode_val!r}; expected one of {tuple(_OCC_MODES)}")
        self.occ_mode: str = occ_mode_val
        self._occ_mode_id: int = int(_OCC_MODES[occ_mode_val])

        eff_lov_err = cfg.lovasz_error_ordered if lovasz_error_ordered is None else lovasz_error_ordered
        if eff_lov_err is not None:
            self.lovasz_error_ordered = bool(eff_lov_err)
        self.scale_aux_empty_topk: bool = bool(
            cfg.scale_aux_empty_topk if scale_aux_empty_topk is None else scale_aux_empty_topk
        )
        self.causal_frontier_ramp: bool = bool(
            cfg.causal_frontier_ramp if causal_frontier_ramp is None else causal_frontier_ramp
        )
        self.occ_void_absent_guard: bool = bool(
            cfg.occ_void_absent_guard if occ_void_absent_guard is None else occ_void_absent_guard
        )

        # Resolve coupled-default scalars
        eff_occ_gn = cfg.occ_focal_gamma_neg if occ_focal_gamma_neg is None else occ_focal_gamma_neg
        self._occ_gn_coupled: bool = eff_occ_gn is None
        occ_gn_v = self._py_scalars["occ_focal_gamma"] if eff_occ_gn is None else max(0.0, float(eff_occ_gn))

        eff_btv_a = cfg.boundary_tversky_alpha if boundary_tversky_alpha is None else boundary_tversky_alpha
        self._btv_a_coupled: bool = eff_btv_a is None
        btv_a_v = self._py_scalars["tversky_alpha"] if eff_btv_a is None else float(eff_btv_a)

        eff_btv_b = cfg.boundary_tversky_beta if boundary_tversky_beta is None else boundary_tversky_beta
        self._btv_b_coupled: bool = eff_btv_b is None
        btv_b_v = self._py_scalars["tversky_beta"] if eff_btv_b is None else float(eff_btv_b)

        tv_g_v = max(1.0e-4, float(cfg.tversky_gamma if tversky_gamma is None else tversky_gamma))
        eff_btv_g = cfg.boundary_tversky_gamma if boundary_tversky_gamma is None else boundary_tversky_gamma
        self._btv_g_coupled: bool = eff_btv_g is None
        btv_g_v = tv_g_v if eff_btv_g is None else max(1.0e-4, float(eff_btv_g))

        tau_v = _normalize_softcap_tau(cfg.empty_softcap_tau if empty_softcap_tau is None else empty_softcap_tau)
        asl_w_v = max(0.0, float(cfg.asl_focal_weight if asl_focal_weight is None else asl_focal_weight))
        asl_al_v = max(0.0, min(1.0, float(cfg.asl_alpha if asl_alpha is None else asl_alpha)))
        asl_gp_v = max(0.0, float(cfg.asl_gamma_pos if asl_gamma_pos is None else asl_gamma_pos))
        asl_gn_v = max(0.0, float(cfg.asl_gamma_neg if asl_gamma_neg is None else asl_gamma_neg))
        asl_m_v = max(0.0, min(1.0 - 1.0e-6, float(cfg.asl_margin_neg if asl_margin_neg is None else asl_margin_neg)))
        asl_e1_v = float(cfg.asl_poly1_eps if asl_poly1_eps is None else asl_poly1_eps)

        ia_a_v = max(0.0, min(1.0, float(cfg.occ_ia_alpha if occ_ia_alpha is None else occ_ia_alpha)))
        ia_m_v = max(0.0, min(1.0, float(cfg.occ_ia_min if occ_ia_min is None else occ_ia_min)))
        vfl_fl_v = max(0.0, min(1.0, float(cfg.occ_vfl_floor if occ_vfl_floor is None else occ_vfl_floor)))
        vfl_al_v = max(0.0, float(cfg.occ_vfl_alpha if occ_vfl_alpha is None else occ_vfl_alpha))
        iou_eps_v = max(1.0e-12, float(cfg.occ_iou_eps if occ_iou_eps is None else occ_iou_eps))

        g20d_init: dict[str, float] = {
            "empty_softcap_tau": tau_v,
            "occ_focal_gamma_neg": occ_gn_v,
            "asl_focal_weight": asl_w_v,
            "asl_alpha": asl_al_v,
            "asl_gamma_pos": asl_gp_v,
            "asl_gamma_neg": asl_gn_v,
            "asl_margin_neg": asl_m_v,
            "asl_poly1_eps": asl_e1_v,
            "occ_ia_alpha": ia_a_v,
            "occ_ia_min": ia_m_v,
            "occ_vfl_floor": vfl_fl_v,
            "occ_vfl_alpha": vfl_al_v,
            "occ_iou_eps": iou_eps_v,
            "boundary_tversky_alpha": btv_a_v,
            "boundary_tversky_beta": btv_b_v,
            "tversky_gamma": tv_g_v,
            "boundary_tversky_gamma": btv_g_v,
        }
        for name, val in g20d_init.items():
            self._py_scalars[name] = val
            self.register_buffer(f"_buf_{name}", torch.tensor(val, dtype=torch.float32, device=dev), persistent=False)

        w9_init = [
            self._py_scalars["ohem_weight"],
            self._py_scalars["lovasz_weight"],
            self._py_scalars["tversky_weight"],
            self._py_scalars["boundary_tversky_weight"],
            self._py_scalars["empty_max_logit_weight"],
            self._py_scalars["joint_empty_weight"],
            self._py_scalars["distractor_loss_weight"],
            self._py_scalars["occ_weight"],
            self._py_scalars["asl_focal_weight"],
        ]
        self.register_buffer("_buf_w9", torch.tensor(w9_init, dtype=torch.float32, device=dev), persistent=False)
        self.register_buffer("_buf_call_w9", torch.tensor(w9_init, dtype=torch.float32, device=dev), persistent=False)

        sbank_init = torch.zeros((len(_SBANK_FIELDS), 4), dtype=torch.float32, device=dev)
        for sb_i, sb_name in enumerate(_SBANK_FIELDS):
            sbank_init[sb_i, 0] = self._py_scalars[sb_name]
        self.register_buffer("_buf_sbank", sbank_init, persistent=False)

        # Sticky pre-enable flags (0 Dynamo recompiles across annealing)
        self._enable_asl: bool = bool(enable_asl_schedule) or (asl_w_v > 0.0)
        self._enable_asl_margin: bool = asl_m_v > 0.0
        self._enable_emp_softcap: bool = tau_v > 0.0
        if occ_gn_v > 0.0:
            self._enable_occ_focal = True

        # Optional test-only DDP simulation override (unused in production)
        self._ddp_denoms_override: torch.Tensor | None = None
        self._ddp_world_size_override: int = 0

        object.__setattr__(self, "_buffers_ready", True)

        if compile_core:
            self._compiled_core = torch.compile(
                self._core_forward,
                mode=mode,
                dynamic=bool(dynamic),
                fullgraph=bool(fullgraph),
            )
        else:
            self._compiled_core = self._core_forward

    def _update_scalar(self, name: str, value: float) -> None:
        if name == "empty_softcap_tau":
            v = _normalize_softcap_tau(value)
        elif name in ("asl_alpha", "occ_ia_alpha", "occ_ia_min", "occ_vfl_floor"):
            v = max(0.0, min(1.0, float(value)))
        elif name == "asl_margin_neg":
            v = max(0.0, min(1.0 - 1.0e-6, float(value)))
        elif name in ("tversky_gamma", "boundary_tversky_gamma"):
            v = max(1.0e-4, float(value))
        elif name == "occ_iou_eps":
            v = max(1.0e-12, float(value))
        elif name in ("asl_focal_weight", "asl_gamma_pos", "asl_gamma_neg", "occ_focal_gamma_neg", "occ_vfl_alpha"):
            v = max(0.0, float(value))
        else:
            v = float(value)

        if name in _VOS_Q4_SCALAR_FIELDS:
            super()._update_scalar(name, v)
        else:
            self._py_scalars[name] = v
            buf: torch.Tensor = getattr(self, f"_buf_{name}")
            buf.fill_(v)

        w9_idx = _W9_INDEX.get(name)
        if w9_idx is not None:
            self._buf_w9[w9_idx].fill_(self._py_scalars[name])
        sb_idx = _SBANK_INDEX.get(name)
        if sb_idx is not None:
            self._buf_sbank[sb_idx, 0].fill_(self._py_scalars[name])

        # Propagate coupled defaults when user mutates base scalar
        if name == "occ_focal_gamma" and self._occ_gn_coupled:
            self._py_scalars["occ_focal_gamma_neg"] = self._py_scalars["occ_focal_gamma"]
            self._buf_occ_focal_gamma_neg.fill_(self._py_scalars["occ_focal_gamma"])
            self._buf_sbank[_SBANK_INDEX["occ_focal_gamma_neg"], 0].fill_(self._py_scalars["occ_focal_gamma"])
        elif name == "tversky_alpha" and self._btv_a_coupled:
            self._py_scalars["boundary_tversky_alpha"] = self._py_scalars["tversky_alpha"]
            self._buf_boundary_tversky_alpha.fill_(self._py_scalars["tversky_alpha"])
            self._buf_sbank[_SBANK_INDEX["boundary_tversky_alpha"], 0].fill_(self._py_scalars["tversky_alpha"])
        elif name == "tversky_beta" and self._btv_b_coupled:
            self._py_scalars["boundary_tversky_beta"] = self._py_scalars["tversky_beta"]
            self._buf_boundary_tversky_beta.fill_(self._py_scalars["tversky_beta"])
            self._buf_sbank[_SBANK_INDEX["boundary_tversky_beta"], 0].fill_(self._py_scalars["tversky_beta"])
        elif name == "tversky_gamma" and self._btv_g_coupled:
            self._py_scalars["boundary_tversky_gamma"] = self._py_scalars["tversky_gamma"]
            self._buf_boundary_tversky_gamma.fill_(self._py_scalars["tversky_gamma"])
            self._buf_sbank[_SBANK_INDEX["boundary_tversky_gamma"], 0].fill_(self._py_scalars["tversky_gamma"])

        if name == "occ_focal_gamma_neg":
            self._occ_gn_coupled = False
            if v > 0.0:
                self._enable_occ_focal = True
        elif name == "boundary_tversky_alpha":
            self._btv_a_coupled = False
        elif name == "boundary_tversky_beta":
            self._btv_b_coupled = False
        elif name == "boundary_tversky_gamma":
            self._btv_g_coupled = False
        elif name == "asl_focal_weight" and v > 0.0:
            self._enable_asl = True
        elif name == "asl_margin_neg" and v > 0.0:
            self._enable_asl_margin = True
        elif name == "empty_softcap_tau" and v > 0.0:
            self._enable_emp_softcap = True

    def __setattr__(self, name: str, value: Any) -> None:
        if self.__dict__.get("_buffers_ready", False):
            if name == "occ_mode":
                m = str(value).strip().lower()
                if m not in _OCC_MODES:
                    raise ValueError(f"Unsupported occ_mode={m!r}; expected one of {tuple(_OCC_MODES)}")
                super(VOSLossQ4, self).__setattr__("occ_mode", m)
                super(VOSLossQ4, self).__setattr__("_occ_mode_id", int(_OCC_MODES[m]))
                return
            if name in _ALL_GEN20D_SCALAR_SET:
                self._update_scalar(name, float(value) if value is not None else 0.0)
                return
        super().__setattr__(name, value)

    # Zero-recompile setters for all Gen 20D scalars
    def set_ohem_weight(self, weight: float) -> None:
        self._update_scalar("ohem_weight", max(0.0, float(weight)))

    def set_empty_softcap_tau(self, tau: float | None) -> None:
        self._update_scalar("empty_softcap_tau", _normalize_softcap_tau(tau))

    def set_occ_focal_gamma_neg(self, gamma_neg: float) -> None:
        self._update_scalar("occ_focal_gamma_neg", max(0.0, float(gamma_neg)))

    def set_asl_focal_weight(self, weight: float) -> None:
        self._update_scalar("asl_focal_weight", max(0.0, float(weight)))

    def set_asl_alpha(self, alpha: float) -> None:
        self._update_scalar("asl_alpha", float(alpha))

    def set_asl_gamma_pos(self, gp: float) -> None:
        self._update_scalar("asl_gamma_pos", float(gp))

    def set_asl_gamma_neg(self, gn: float) -> None:
        self._update_scalar("asl_gamma_neg", float(gn))

    def set_asl_margin_neg(self, margin: float) -> None:
        self._update_scalar("asl_margin_neg", float(margin))

    def set_asl_poly1_eps(self, eps1: float) -> None:
        self._update_scalar("asl_poly1_eps", float(eps1))

    def set_occ_ia_alpha(self, alpha: float) -> None:
        self._update_scalar("occ_ia_alpha", float(alpha))

    def set_occ_ia_min(self, ia_min: float) -> None:
        self._update_scalar("occ_ia_min", float(ia_min))

    def set_occ_vfl_floor(self, vfl_floor: float) -> None:
        self._update_scalar("occ_vfl_floor", float(vfl_floor))

    def set_occ_vfl_alpha(self, vfl_alpha: float) -> None:
        self._update_scalar("occ_vfl_alpha", float(vfl_alpha))

    def set_boundary_tversky_alpha(self, alpha_b: float) -> None:
        self._update_scalar("boundary_tversky_alpha", float(alpha_b))

    def set_boundary_tversky_beta(self, beta_b: float) -> None:
        self._update_scalar("boundary_tversky_beta", float(beta_b))

    def set_tversky_gamma(self, gamma: float) -> None:
        self._update_scalar("tversky_gamma", float(gamma))

    def set_boundary_tversky_gamma(self, gamma_b: float) -> None:
        self._update_scalar("boundary_tversky_gamma", float(gamma_b))

    def clear_caches(self) -> None:
        clear_vos_q4_gen20d_caches()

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
        eff_s4_w2_buf: torch.Tensor,
        distractor_mask: torch.Tensor | None,
        eff_w9_buf: torch.Tensor,
        eff_proto_w_buf: torch.Tensor,
        eff_flicker_w_buf: torch.Tensor,
        eff_flicker_occ_w_buf: torch.Tensor,
        eff_occ_brier_w_buf: torch.Tensor,
        aux_f16: torch.Tensor | None,
        lov_seed_buf: torch.Tensor,
        supervise_frame_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Pure-tensor zero-graph-break Gen 20D core (`0` `.item()`, `0` full-res FP32 copies, `0` extra HBM passes)."""
        with torch.amp.autocast(device_type=mask_logits.device.type, enabled=False):
            logits_in = mask_logits.unsqueeze(2) if mask_logits.ndim == 4 else mask_logits
            targets_in = target_masks.unsqueeze(2) if target_masks.ndim == 4 else target_masks
            if logits_in.shape[:3] != targets_in.shape[:3]:
                raise ValueError(
                    f"mask_logits shape {logits_in.shape} incompatible with target_masks {targets_in.shape}"
                )

            bsz, t_len, _, h, w = targets_in.shape
            dev = logits_in.device
            compiling = torch.compiler.is_compiling()
            is_fake = _has_fake_tensor(
                logits_in, targets_in, occ_logits, valid_frame_mask, supervise_frame_mask, ignore_pixel_mask,
                sample_weights, unc_logits, pass1_mask_logits_s4, distractor_mask,
            )
            use_custom_op = compiling or is_fake
            use_cache = _can_use_cache(dev, use_custom_op)
            st = 0 if (use_custom_op or dev.type != "cuda") else torch.cuda.current_stream(dev).cuda_stream
            zero = self._buf_zero

            if sample_weights is None:
                sw = _get_ones((bsz,), dev, use_cache=use_cache)
            else:
                sw_raw = sample_weights.to(device=dev, dtype=torch.float32)
                sw = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw)).contiguous()

            if valid_frame_mask is None and supervise_frame_mask is None and sample_weights is None:
                vf_prop = _get_ones((bsz, max(0, t_len - 1)), dev, use_cache=use_cache)
                vf_t0 = _get_ones((bsz, min(1, t_len)), dev, use_cache=use_cache)
                vf_all: torch.Tensor | None = None
            else:
                if valid_frame_mask is None:
                    vf_f = torch.ones((bsz, t_len), dtype=torch.float32, device=dev)
                else:
                    vf_raw = valid_frame_mask.to(device=dev, dtype=torch.float32)
                    vf_f = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))
                if supervise_frame_mask is not None:
                    vf_f = vf_f * _normalize_supervise_frame_mask(supervise_frame_mask, bsz, t_len, dev)
                if sample_weights is not None:
                    vf_f = vf_f * (sw > 0.0).to(dtype=torch.float32).unsqueeze(1)
                vf_all = vf_f
                vf_prop = vf_f[:, 1:].contiguous()
                vf_t0 = vf_f[:, :1].contiguous()

            has_ign = ignore_pixel_mask is not None
            ign_full: torch.Tensor | None = None
            ign_src_clean: torch.Tensor | None = None
            if has_ign:
                assert ignore_pixel_mask is not None
                ign = ignore_pixel_mask.unsqueeze(2) if ignore_pixel_mask.ndim == 4 else ignore_pixel_mask
                ign_f = ign.to(device=dev, dtype=torch.float32)
                if ign.is_floating_point():
                    ign_clean = torch.where(torch.isfinite(ign_f), ign_f.clamp(0.0, 1.0), torch.ones_like(ign_f))
                else:
                    ign_clean = ign_f.clamp(0.0, 1.0)
                ign_src_clean = ign_clean
                if ign_clean.shape[-2:] != (h, w):
                    ign_clean = F.interpolate(
                        ign_clean.reshape(bsz * t_len, 1, ign_clean.shape[-2], ign_clean.shape[-1]),
                        size=(h, w),
                        mode="nearest",
                    ).reshape(bsz, t_len, 1, h, w)
                ign_full = ign_clean

            if logits_in.shape != targets_in.shape:
                logits_in, ign_eff = VOSLoss._mask_weighted_bilinear_resize(
                    logits_in, ign_full, (h, w), src_ign_5d=ign_src_clean
                )
                if ign_eff is not None:
                    ign_full = ign_eff
                    targets_in = torch.where(ign_eff < 1.0, targets_in, torch.zeros_like(targets_in))

            do_dist = (distractor_mask is not None) and self._enable_distractor and (t_len > 1)
            do_dist_topk = do_dist and self._enable_distractor_topk
            need_dist_full = (distractor_mask is not None) and (self._enable_distractor or self._enable_proto) and (t_len > 1)
            dist_full: torch.Tensor | None = None
            if need_dist_full:
                assert distractor_mask is not None
                dm = distractor_mask.unsqueeze(2) if distractor_mask.ndim == 4 else distractor_mask
                if dm.shape[-2:] != (h, w):
                    dm = F.interpolate(
                        dm.float().reshape(bsz * t_len, 1, dm.shape[-2], dm.shape[-1]),
                        size=(h, w),
                        mode="nearest",
                    ).reshape(bsz, t_len, 1, h, w)
                dist_full = dm.to(device=dev)

            empty_f = _get_dummies(dev, use_cache=use_cache)[0]
            targets_prop = targets_in[:, 1:]
            ign_prop = ign_full[:, 1:] if ign_full is not None else empty_f
            ign_t0 = ign_full[:, :1] if ign_full is not None else empty_f
            dist_prop = dist_full[:, 1:] if (do_dist and dist_full is not None) else empty_f

            occ_sub_all: torch.Tensor | None = None
            if occ_logits is not None and t_len > 1:
                occ_sub_all = occ_logits[:, 1:, 0] if occ_logits.ndim == 3 else occ_logits[:, 1:]

            do_jemp = (occ_logits is not None) and self._enable_joint_empty and (t_len > 1)
            do_occ = (occ_logits is not None) and self._enable_occ and (t_len > 1)
            need_occ = do_jemp or do_occ

            # In eager mode, skip OHEM / ASL / SoftCap kernels statically whenever current weight/tau == 0!
            # In compiled mode, use sticky flags for 0 Dynamo recompiles (GPU dynamically skips OHEM hist if w == 0!).
            do_ohem_now = self._enable_ohem if use_custom_op else (self._enable_ohem and (self._py_scalars["ohem_weight"] > 0.0))
            do_asl_now = (
                self._enable_asl
                if (use_custom_op or (eff_w9_buf is not self._buf_w9))
                else (self._enable_asl and (self._py_scalars["asl_focal_weight"] > 0.0))
            )
            use_asl_m_now = self._enable_asl_margin if use_custom_op else (self._py_scalars["asl_margin_neg"] > 0.0)
            use_softcap_now = self._enable_emp_softcap if use_custom_op else (self._py_scalars["empty_softcap_tau"] > 0.0)
            # L0: only sync denominators when gradients flow (skips collectives under no_grad/inference validation)
            sync_now = bool(self.sync_ddp_denoms and torch.is_grad_enabled())
            ddp_ws = _get_active_ddp_ws(sync_now, self._ddp_group_name)
            ddp_aux_sync = (ddp_ws > 1) and (self._ddp_denoms_override is None)
            inv_ws_aux = (1.0 / float(ddp_ws)) if ddp_aux_sync else 1.0
            eff_asl_w_buf = eff_w9_buf[8]
            lov_seed_arg = None if (dev.type == "cuda" and (not self._fixed_lovasz_seed)) else self._py_lov_seed

            # Collective 1 (always when ddp_ws>1): main core (3,); Collective 2 (iff _enable_prompt_recon): recon (3,)
            if not use_custom_op:
                if t_len > 1:
                    main_cfg = (
                        has_ign, need_occ, do_dist, do_dist_topk, self._enable_prompt_recon,
                        self.ohem_min_pixels, self.boundary_radius, self.empty_topk_pixels,
                        self.lovasz_num_points, self.distractor_guard_radius, self.lovasz_error_ordered,
                        do_ohem_now, self.ohem_visible_only, self._enable_boundary, self._enable_ohem_ls,
                        self._enable_tversky, self._enable_bd_tversky, self._enable_empty, do_jemp,
                        use_softcap_now, self._enable_lovasz, do_occ, self._enable_occ_focal,
                        self._occ_mode_id, self.occ_guard_has_vp, do_asl_now, self.asl_visible_only,
                        self.asl_use_boundary_weight, use_asl_m_now, sync_now, self._ddp_group_name,
                        self._ddp_denoms_override, self._ddp_world_size_override,
                        lov_seed_arg, st, use_cache, self.causal_frontier_ramp, self.occ_void_absent_guard,
                    )
                    total_loss, losses9_det, recon_det, gt_vis_prop, scale_w_prop = _VOSQ4G20DMainLossFn.apply(
                        logits_in,
                        occ_logits if need_occ else empty_f,
                        targets_in,
                        ign_full if has_ign else empty_f,
                        dist_full if (do_dist and dist_full is not None) else empty_f,
                        vf_prop, vf_t0, sw, eff_w9_buf,
                        self._buf_ohem_weight, self._buf_ohem_top_frac, self._buf_ohem_pos_weight,
                        self._buf_boundary_weight, self._buf_ohem_label_smoothing, self._buf_tversky_weight,
                        self._buf_tversky_alpha, self._buf_tversky_beta, self._buf_tversky_gamma,
                        self._buf_boundary_tversky_alpha, self._buf_boundary_tversky_beta, self._buf_boundary_tversky_gamma,
                        self._buf_dice_eps, self._buf_empty_max_logit_weight, self._buf_empty_max_logit_margin,
                        self._buf_empty_softcap_tau,
                        self._buf_scale_area_beta, self._buf_scale_area_ref,
                        self._buf_scale_area_min, self._buf_scale_area_max,
                        self._buf_distractor_margin, self._buf_distractor_gamma,
                        self._buf_distractor_min_pixels, self._buf_distractor_topk_pixels,
                        self._buf_distractor_topk_blend,
                        self._buf_occ_pos_weight, self._buf_occ_focal_gamma, self._buf_occ_focal_gamma_neg,
                        self._buf_occ_ia_alpha, self._buf_occ_ia_min,
                        self._buf_occ_vfl_floor, self._buf_occ_vfl_alpha, self._buf_occ_iou_eps,
                        eff_asl_w_buf, self._buf_asl_alpha, self._buf_asl_gamma_pos, self._buf_asl_gamma_neg,
                        self._buf_asl_margin_neg, self._buf_asl_poly1_eps,
                        self._buf_prompt_recon_weight, lov_seed_buf, main_cfg,
                    )
                else:
                    if sync_now:
                        _sync_denoms3_if_needed(
                            zero, zero, zero,
                            sync_ddp_denoms=True,
                            ddp_group_name=self._ddp_group_name,
                            ddp_denoms_override=self._ddp_denoms_override,
                            ddp_world_size_override=self._ddp_world_size_override,
                        )
                    total_loss = logits_in.reshape(-1)[:0].sum().float()
                    losses9_det = torch.zeros((9,), dtype=torch.float32, device=dev)
                    gt_vis_prop = None
                    scale_w_prop = None
                    if self._enable_prompt_recon:
                        recon_loss, _, _, _, _ = _vos_q4_g20d_lw_v2_fwd_op(
                            logits_in[:, :1], targets_in[:, :1], ign_t0, has_ign, vf_t0, sw,
                            empty_f, False, empty_f, False,
                            self._buf_ohem_weight, self._buf_ohem_pos_weight, self._buf_ohem_label_smoothing,
                            eff_asl_w_buf, self._buf_asl_alpha, self._buf_asl_gamma_pos, self._buf_asl_gamma_neg,
                            self._buf_asl_margin_neg, self._buf_asl_poly1_eps,
                            self._buf_tversky_weight, self._buf_tversky_alpha, self._buf_tversky_beta, self._buf_tversky_gamma,
                            self._buf_dice_eps, self._buf_empty_max_logit_weight, self._buf_empty_max_logit_margin,
                            self._buf_empty_softcap_tau,
                            self._buf_scale_area_beta, self._buf_scale_area_ref,
                            self._buf_scale_area_min, self._buf_scale_area_max,
                            empty_f,
                            self.empty_topk_pixels, do_ohem_now, self.ohem_visible_only, self._enable_ohem_ls,
                            do_asl_now, self.asl_visible_only, use_asl_m_now,
                            self._enable_tversky, self._enable_empty, use_softcap_now,
                            sync_now, self._ddp_group_name, False, 0,
                        )
                        total_loss = total_loss + self._buf_prompt_recon_weight * recon_loss
                        recon_det = recon_loss.detach()
                    else:
                        recon_det = zero
            else:
                logits_prop = logits_in[:, 1:]
                main_ddp_ov = self._ddp_denoms_override if self._ddp_denoms_override is not None else empty_f
                main_ddp_ws = self._ddp_world_size_override if self._ddp_denoms_override is not None else 0
                if t_len > 1:
                    pc_flags = _pack_pc_flags(
                        has_ign, need_occ, do_dist, False, False,
                        self.lovasz_error_ordered, do_ohem_now, self.ohem_visible_only, self._enable_boundary, self._enable_ohem_ls,
                        self._enable_tversky, self._enable_bd_tversky, self._enable_empty, do_jemp, use_softcap_now,
                        self._enable_lovasz, do_dist, do_dist_topk, do_occ, self._enable_occ_focal, self.occ_guard_has_vp,
                        do_asl_now, self.asl_visible_only, self.asl_use_boundary_weight, use_asl_m_now,
                        sync_now, False, False, self.causal_frontier_ramp, self.occ_void_absent_guard,
                    )
                    losses9, gt_vis_prop, scale_w_prop, _, _, _, _, _, _, _ = _vos_q4_g20d_pixel_core_fwd_op(
                        logits_prop, targets_prop, ign_prop,
                        occ_sub_all if (need_occ and occ_sub_all is not None) else empty_f,
                        dist_prop, vf_prop, sw, empty_f, empty_f,
                        self._buf_sbank, self._buf_distractor_topk_pixels, lov_seed_buf,
                        main_ddp_ov,
                        self.ohem_min_pixels, self.boundary_radius, self.empty_topk_pixels,
                        self.lovasz_num_points, self.distractor_guard_radius, self._occ_mode_id,
                        pc_flags, self._ddp_group_name, main_ddp_ws,
                    )
                    total_loss = torch.dot(losses9, eff_w9_buf)
                    losses9_det = losses9.detach()
                else:
                    if ddp_aux_sync:
                        _vos_q4_g20d_ddp_allreduce_sum_op(
                            torch.zeros((3,), dtype=torch.float32, device=dev), self._ddp_group_name
                        )
                    total_loss = logits_in.reshape(-1)[:0].sum().float()
                    losses9_det = torch.zeros((9,), dtype=torch.float32, device=dev)
                    gt_vis_prop = None
                    scale_w_prop = None

                if self._enable_prompt_recon:
                    recon_loss, _, _, _, _ = _vos_q4_g20d_lw_v2_fwd_op(
                        logits_in[:, :1], targets_in[:, :1], ign_t0, has_ign, vf_t0, sw,
                        empty_f, False, empty_f, False,
                        self._buf_ohem_weight, self._buf_ohem_pos_weight, self._buf_ohem_label_smoothing,
                        eff_asl_w_buf, self._buf_asl_alpha, self._buf_asl_gamma_pos, self._buf_asl_gamma_neg,
                        self._buf_asl_margin_neg, self._buf_asl_poly1_eps,
                        self._buf_tversky_weight, self._buf_tversky_alpha, self._buf_tversky_beta, self._buf_tversky_gamma,
                        self._buf_dice_eps, self._buf_empty_max_logit_weight, self._buf_empty_max_logit_margin,
                        self._buf_empty_softcap_tau,
                        self._buf_scale_area_beta, self._buf_scale_area_ref,
                        self._buf_scale_area_min, self._buf_scale_area_max,
                        empty_f,
                        self.empty_topk_pixels, do_ohem_now, self.ohem_visible_only, self._enable_ohem_ls,
                        do_asl_now, self.asl_visible_only, use_asl_m_now,
                        self._enable_tversky, self._enable_empty, use_softcap_now,
                        sync_now, self._ddp_group_name, False, 0,
                    )
                    total_loss = total_loss + self._buf_prompt_recon_weight * recon_loss
                    recon_det = recon_loss.detach()
                else:
                    recon_det = zero

            # ---- Stage 1 (pre-collective): single-denom heads + local aux/S4 denominators ----
            # 1a. Correlation auxiliary
            corr_aux_loss_loc: torch.Tensor | None = None
            corr_d_loc = zero
            if corr_aux_dict and self._enable_corr_aux and t_len > 1:
                corr_aux_loss_loc, corr_d_loc = compute_corr_aux_loss(
                    corr_aux_dict, targets_in.float(), gt_vis_prop,
                    valid_frame_mask=vf_prop,
                    ignore_pixel_mask=ign_full if has_ign else None,
                    sample_weights=sw,
                    dice_eps=self._buf_dice_eps,  # type: ignore[arg-type]
                    return_denom=True,
                )

            # 1b. Gen 9 Prototype-margin contrastive loss
            proto_src: dict[str, Any] | Sequence[Any] | None = corr_aux_dict
            proto_weighted_loc: torch.Tensor | None = None
            proto_comp_loc: torch.Tensor | None = None
            proto_raw_loc: torch.Tensor | None = None
            proto_d_loc = zero
            if self._enable_proto and t_len > 1:
                raw_stages: list[dict[str, Any]] = []
                if isinstance(proto_src, dict):
                    if proto_src.get("q") is not None and proto_src.get("k") is not None:
                        raw_stages.append(proto_src)
                elif isinstance(proto_src, (list, tuple)):
                    for st_item in proto_src:
                        if isinstance(st_item, dict) and st_item.get("q") is not None and st_item.get("k") is not None:
                            raw_stages.append(st_item)
                if (not raw_stages) and (aux_f16 is not None) and (aux_f16.ndim == 5):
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
                    raw_stages.append({"q": f16_hwc, "k": f16_hwc[:, 0], "hw": (int(f16_hwc.shape[2]), int(f16_hwc.shape[3]))})

                if raw_stages:
                    n_p_stages = len(raw_stages)
                    inv_n_p = 1.0 / float(n_p_stages)
                    proto_fw = vf_prop * sw.view(bsz, 1)
                    proto_d_loc = proto_fw.sum().detach()
                    proto_frame_act = proto_fw > 0.0
                    proto_batch_act = proto_frame_act.any(dim=1)
                    if vf_all is not None or (has_ign and ign_full is not None):
                        t_in_f = targets_in.float()
                        t0_mask = (
                            proto_batch_act.view(bsz, 1, 1, 1, 1)
                            if vf_all is not None
                            else torch.ones((bsz, 1, 1, 1, 1), dtype=torch.bool, device=dev)
                        )
                        tp_mask = (
                            proto_frame_act.view(bsz, t_len - 1, 1, 1, 1)
                            if vf_all is not None
                            else torch.ones((bsz, t_len - 1, 1, 1, 1), dtype=torch.bool, device=dev)
                        )
                        if has_ign and ign_full is not None:
                            t0_mask = t0_mask & (ign_full[:, :1] < 1.0)
                            tp_mask = tp_mask & (ign_full[:, 1:] < 1.0)
                        t0_p_in = torch.where(t0_mask, t_in_f[:, :1], torch.zeros_like(t_in_f[:, :1]))
                        tp_p_in = torch.where(tp_mask, t_in_f[:, 1:], torch.zeros_like(t_in_f[:, 1:]))
                        targets_proto_in = torch.cat([t0_p_in, tp_p_in], dim=1)
                    else:
                        targets_proto_in = targets_in
                    mask_cache_p: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
                    proto_raw_acc: torch.Tensor | None = None
                    proto_comp_acc: torch.Tensor | None = None
                    proto_w_acc: torch.Tensor | None = None
                    for st_item in raw_stages:
                        q_raw = st_item["q"]
                        k_raw = st_item["k"]
                        hw_hint = st_item.get("hw")
                        hp = int(hw_hint[0]) if hw_hint is not None else 0
                        wp = int(hw_hint[1]) if hw_hint is not None else 0
                        if q_raw.ndim == 5:
                            if hp == 0:
                                hp, wp = int(q_raw.shape[2]), int(q_raw.shape[3])
                            n_tok = hp * wp
                            c_dim = int(q_raw.shape[-1])
                        else:
                            n_tok = int(q_raw.shape[-2])
                            c_dim = int(q_raw.shape[-1])
                            if hp == 0:
                                side = int(round(math.sqrt(n_tok)))
                                hp, wp = (side, side) if side * side == n_tok else (1, n_tok)
                        mk_key = (hp, wp)
                        cached_mk = mask_cache_p.get(mk_key)
                        if cached_mk is None:
                            t_lo, ign_lo = (
                                _vos_q4_downsample_aux_op(targets_proto_in, ign_full if has_ign else empty_f, has_ign, hp, wp)
                                if use_custom_op
                                else _exec_downsample_aux(targets_proto_in, ign_full if has_ign else empty_f, has_ign, hp, wp, stream=st, compiling=False)
                            )
                            has_dp = dist_full is not None
                            if has_dp:
                                assert dist_full is not None
                                d_lo, _ = (
                                    _vos_q4_downsample_aux_op(dist_full, empty_f, False, hp, wp)
                                    if use_custom_op
                                    else _exec_downsample_aux(dist_full, empty_f, False, hp, wp, stream=st, compiling=False)
                                )
                            else:
                                d_lo = empty_f
                            cell_area = float(h * w) / float(max(1, hp * wp))
                            if use_custom_op:
                                y_p, neg_p = _vos_q4_proto_prep_masks_op(
                                    t_lo, ign_lo if has_ign else empty_f, has_ign, d_lo, has_dp, cell_area
                                )
                            else:
                                y_p, neg_p = _exec_proto_prep_masks(
                                    t_lo, ign_lo if has_ign else empty_f, has_ign, d_lo, has_dp, cell_area, stream=st, compiling=False
                                )
                            y_t0_m = torch.where(proto_batch_act.unsqueeze(-1), y_p[:, 0], torch.zeros_like(y_p[:, 0])).contiguous()
                            y_prop_m = torch.where(proto_frame_act.unsqueeze(-1), y_p[:, 1:], torch.zeros_like(y_p[:, 1:])).contiguous()
                            neg_prop_m = torch.where(proto_frame_act.unsqueeze(-1), neg_p[:, 1:], torch.zeros_like(neg_p[:, 1:])).contiguous()
                            cached_mk = (y_t0_m, y_prop_m, neg_prop_m)
                            mask_cache_p[mk_key] = cached_mk
                        y_t0_p, y_prop_p, neg_prop_p = cached_mk
                        if not use_custom_op:
                            p_cfg = (t_len, n_tok, inv_n_p, st, use_cache)
                            p_weighted, p_raw = _VOSQ4ProtoStageFn.apply(
                                q_raw, k_raw, y_t0_p, y_prop_p, neg_prop_p, vf_prop, sw,
                                self._buf_proto_margin_same, self._buf_proto_margin_anc, eff_proto_w_buf, p_cfg,
                            )
                            proto_w_acc = p_weighted if proto_w_acc is None else (proto_w_acc + p_weighted)
                            proto_raw_acc = p_raw if proto_raw_acc is None else (proto_raw_acc + p_raw)
                        else:
                            q_4d = q_raw.reshape(bsz, int(q_raw.shape[1]), n_tok, c_dim) if q_raw.ndim == 5 else q_raw
                            q_sub = q_4d[:, 1:] if int(q_4d.shape[1]) == t_len else q_4d
                            if k_raw.ndim == 5:
                                k_sub = k_raw[:, 0].reshape(bsz, n_tok, c_dim)
                            elif k_raw.ndim == 4:
                                if int(k_raw.shape[1]) in (1, t_len) and int(k_raw.shape[2]) == n_tok:
                                    k_sub = k_raw[:, 0]
                                else:
                                    k_sub = k_raw.reshape(bsz, n_tok, c_dim)
                            else:
                                k_sub = k_raw
                            p_l, _, _, _ = _vos_q4_proto_stage_fwd_op(
                                q_sub, k_sub, y_t0_p, y_prop_p, neg_prop_p, vf_prop, sw,
                                self._buf_proto_margin_same, self._buf_proto_margin_anc,
                            )
                            proto_comp_acc = p_l if proto_comp_acc is None else (proto_comp_acc + p_l)
                    if proto_comp_acc is not None:
                        proto_comp_loc = proto_comp_acc if n_p_stages == 1 else (proto_comp_acc * inv_n_p)
                        proto_raw_loc = proto_comp_loc.detach()
                    elif proto_w_acc is not None and proto_raw_acc is not None:
                        proto_weighted_loc = proto_w_acc
                        proto_raw_loc = proto_raw_acc if n_p_stages == 1 else (proto_raw_acc * inv_n_p)

            # 1c. PointRend auxiliary
            pr_loss_loc: torch.Tensor | None = None
            pr_d_loc = zero
            if point_logits is not None and point_coords is not None and self._enable_pointrend and t_len > 1:
                pr_loss_loc, pr_d_loc = compute_pointrend_loss(
                    point_logits, point_coords, targets_in.float(), gt_vis=gt_vis_prop,
                    valid_frame_mask=vf_prop,
                    ignore_pixel_mask=ign_full if ign_full is not None else None,
                    point_valid=point_valid, sample_weights=sw,
                    return_denom=True,
                )

            # 1d. Mask flicker auxiliary
            fl_weighted_loc: torch.Tensor | None = None
            fl_comp_loc: torch.Tensor | None = None
            fl_raw_loc: torch.Tensor | None = None
            fl_d_loc = zero
            if self._enable_flicker and t_len > 2:
                if not use_custom_op:
                    fl_cfg = (has_ign, self.flicker_guard_radius, st, use_cache)
                    fl_weighted_loc, fl_raw_loc, fl_d_loc = _VOSQ4FlickerMaskFn.apply(
                        logits_in, targets_in, ign_full if has_ign else empty_f,
                        vf_prop, sw, eff_flicker_w_buf, fl_cfg,
                    )
                else:
                    fl_comp_loc, _, _, fl_d_loc = _vos_q4_flicker_mask_fwd_op(
                        logits_in[:, 1:], targets_prop, ign_prop, has_ign, vf_prop, sw, self.flicker_guard_radius
                    )
                    fl_raw_loc = fl_comp_loc.detach()

            # 1e. Occlusion flicker & Brier valid-pixel guard + local denominators
            do_fl_occ_now = self._enable_flicker_occ and (occ_sub_all is not None) and (t_len > 2)
            do_brier_now = self._enable_occ_brier and (occ_sub_all is not None) and (t_len > 1)
            # Use the full-resolution void decision for all remaining auxiliary
            # heads and their packed DDP denominators, before S4 downsampling.
            if (self.occ_void_absent_guard and has_ign and gt_vis_prop is not None
                    and (do_fl_occ_now or do_brier_now or aux_mask_logits or pass1_mask_logits_s4 is not None)):
                known = (gt_vis_prop > 0.5) | (ign_prop.sum(dim=(2, 3, 4)) <= 0.5)
                vf_prop = (vf_prop * known).contiguous()
            if do_fl_occ_now or do_brier_now:
                if self.occ_guard_has_vp and has_ign and ign_full is not None:
                    vf_occ_aux = (vf_prop * (ign_prop < 1.0).any(dim=(2, 3, 4)).to(dtype=vf_prop.dtype)).contiguous()
                else:
                    vf_occ_aux = vf_prop
                flo_d_loc = (
                    (vf_occ_aux[:, 1:] * vf_occ_aux[:, :-1] * sw.view(bsz, 1)).sum().detach()
                    if do_fl_occ_now else zero
                )
                br_d_loc = (vf_occ_aux * sw.view(bsz, 1)).sum().detach() if do_brier_now else zero
            else:
                vf_occ_aux = vf_prop
                flo_d_loc = zero
                br_d_loc = zero

            # 1f. S4 setup + mismatched-resolution uncertainty pre-eval
            want_p1 = (pass1_mask_logits_s4 is not None) and self._enable_pass1_aux and (t_len > 1)
            want_unc = (
                (unc_logits is not None) and (pass1_mask_logits_s4 is not None) and self._enable_unc and (t_len > 1)
            )
            p1_in: torch.Tensor | None = None
            ul_in: torch.Tensor | None = None
            s4_same_shape = True
            unc_mismatch_loc: torch.Tensor | None = None
            unc_mismatch_d_loc = zero
            if want_p1 or want_unc:
                assert pass1_mask_logits_s4 is not None
                p1_in = pass1_mask_logits_s4.unsqueeze(2) if pass1_mask_logits_s4.ndim == 4 else pass1_mask_logits_s4
                if want_unc:
                    assert unc_logits is not None
                    ul_in = unc_logits.unsqueeze(2) if unc_logits.ndim == 4 else unc_logits
                else:
                    ul_in = p1_in.detach()
                s4_same_shape = (ul_in.shape == p1_in.shape)
                if (not s4_same_shape) and want_unc:
                    assert unc_logits is not None
                    ign_unc_mm = (
                        ign_src_clean
                        if (
                            ign_src_clean is not None
                            and (
                                ign_src_clean.shape[-2:] == ul_in.shape[-2:]
                                or ign_src_clean.shape[-2:] == p1_in.shape[-2:]
                            )
                        )
                        else ign_full
                    )
                    unc_mismatch_loc, unc_mismatch_d_loc = compute_uncertainty_loss(
                        unc_logits, pass1_mask_logits_s4, targets_in.float(),
                        gt_vis=gt_vis_prop, valid_frame_mask=vf_prop,
                        ignore_pixel_mask=ign_unc_mm,
                        sample_weights=sw,
                        return_denom=True,
                    )

            # ---- Collective 3 (FIXED (58,) packed all_reduce whenever ddp_aux_sync, independent of local heads/T!) ----
            ign_src_prop = ign_src_clean[:, 1:] if (ign_src_clean is not None and t_len > 1) else None
            aux_pack: torch.Tensor | None = None
            if ddp_aux_sync:
                slots: list[torch.Tensor] = [zero] * _DDP_AUX_PACK_LEN
                aux_overflow_local = False
                if aux_mask_logits and self._enable_aux and t_len > 1:
                    one_s = torch.ones((), dtype=torch.float32, device=dev)
                    if len(aux_mask_logits) > _DDP_AUX_MAX_HEADS:
                        aux_overflow_local = True
                        slots[_DDP_AUX_OVF_OFF] = one_s
                    assert gt_vis_prop is not None and scale_w_prop is not None
                    for k_aux, aux in enumerate(aux_mask_logits[:_DDP_AUX_MAX_HEADS]):
                        aux_t = aux.unsqueeze(2) if aux.ndim == 4 else aux
                        ha_k, wa_k = int(aux_t.shape[-2]), int(aux_t.shape[-1])
                        if has_ign:
                            if self.aux_native_res and (ha_k, wa_k) != (h, w):
                                if ign_src_prop is not None and ign_src_prop.shape[-2:] == (ha_k, wa_k):
                                    has_vp_k = (ign_src_prop < 1.0).any(dim=(2, 3, 4)).to(dtype=torch.float32) * vf_prop
                                else:
                                    has_vp_k = _s4_has_vp_mask(ign_prop, vf_prop, ha_k, wa_k)
                            else:
                                has_vp_k = (ign_prop < 1.0).any(dim=(2, 3, 4)).to(dtype=torch.float32) * vf_prop
                        else:
                            has_vp_k = vf_prop
                        fw_k = has_vp_k * sw.view(bsz, 1)
                        slots[2 * k_aux] = (fw_k * gt_vis_prop * scale_w_prop).sum().detach()
                        slots[2 * k_aux + 1] = fw_k.sum().detach()
                        slots[_DDP_AUX_PRES_OFF + k_aux] = one_s
                if (want_p1 or want_unc) and t_len > 1:
                    assert p1_in is not None and gt_vis_prop is not None and scale_w_prop is not None
                    h4_p1, w4_p1 = int(p1_in.shape[-2]), int(p1_in.shape[-1])
                    ign_s4_src_match = bool(
                        has_ign and ign_src_prop is not None and ign_src_prop.shape[-2:] == (h4_p1, w4_p1)
                    )
                    has_vp_p1: torch.Tensor | None = None
                    if want_p1:
                        if has_ign:
                            has_vp_p1 = (
                                (ign_src_prop < 1.0).any(dim=(2, 3, 4)).to(dtype=torch.float32) * vf_prop
                                if ign_s4_src_match
                                else _s4_has_vp_mask(ign_prop, vf_prop, h4_p1, w4_p1)
                            )
                        else:
                            has_vp_p1 = vf_prop
                        fw_p1 = has_vp_p1 * sw.view(bsz, 1)
                        slots[_DDP_AUX_S4_OFF] = (fw_p1 * gt_vis_prop * scale_w_prop).sum().detach()
                        slots[_DDP_AUX_S4_OFF + 1] = fw_p1.sum().detach()
                    if want_unc:
                        if s4_same_shape:
                            if has_vp_p1 is not None:
                                has_vp_u = has_vp_p1
                            elif has_ign:
                                has_vp_u = (
                                    (ign_src_prop < 1.0).any(dim=(2, 3, 4)).to(dtype=torch.float32) * vf_prop
                                    if ign_s4_src_match
                                    else _s4_has_vp_mask(ign_prop, vf_prop, h4_p1, w4_p1)
                                )
                            else:
                                has_vp_u = vf_prop
                            slots[_DDP_AUX_S4_OFF + 2] = (has_vp_u * gt_vis_prop * sw.view(bsz, 1)).sum().detach()
                        else:
                            slots[_DDP_AUX_S4_OFF + 2] = unc_mismatch_d_loc
                slots[_DDP_AUX_CORR_OFF] = corr_d_loc
                slots[_DDP_AUX_PROTO_OFF] = proto_d_loc
                slots[_DDP_AUX_PR_OFF] = pr_d_loc
                slots[_DDP_AUX_FL_OFF] = fl_d_loc
                slots[_DDP_AUX_FLO_OFF] = flo_d_loc
                slots[_DDP_AUX_BR_OFF] = br_d_loc
                aux_pack = _vos_q4_g20d_ddp_allreduce_sum_op(
                    torch.stack(slots, dim=0).detach(), self._ddp_group_name
                ).detach()
                # Check synced overflow flag via ordered custom op so BOTH eager AND torch.compile(fullgraph=True)
                # execute identical `[3, 3, 58]` collectives before raising uniformly on all ranks!
                _vos_q4_g20d_check_ddp_aux_overflow_op(
                    aux_pack[_DDP_AUX_OVF_OFF], _DDP_AUX_MAX_HEADS, aux_overflow_local
                )

            # ---- Stage 2 (post-collective): apply synced denominators to EVERY head (zero extra collectives!) ----
            # 2a. Aux mask logits
            if aux_mask_logits and self._enable_aux and t_len > 1:
                assert gt_vis_prop is not None and scale_w_prop is not None
                aux_list = aux_mask_logits[:_DDP_AUX_MAX_HEADS] if aux_pack is not None else aux_mask_logits
                n_aux = len(aux_list)
                if aux_pack is not None:
                    global_n_aux_t = (
                        aux_pack[_DDP_AUX_PRES_OFF:_DDP_AUX_S4_OFF] > 0.0
                    ).to(dtype=torch.float32).sum().clamp(min=1.0)
                    inv_n_aux_t: torch.Tensor | None = (1.0 / global_n_aux_t).detach()
                    inv_n_aux_py = 1.0
                else:
                    inv_n_aux_t = None
                    inv_n_aux_py = 1.0 / float(n_aux)
                aux_w_acc: torch.Tensor | None = None
                aux_raw_acc: torch.Tensor | None = None
                aux_comp_acc: torch.Tensor | None = None
                targets_prop_aux = (
                    torch.where((vf_prop > 0.0).view(bsz, t_len - 1, 1, 1, 1), targets_prop, torch.zeros_like(targets_prop))
                    if vf_all is not None
                    else targets_prop
                )
                for k_aux, aux in enumerate(aux_list):
                    aux_in = aux.unsqueeze(2) if aux.ndim == 4 else aux
                    ha, wa = int(aux_in.shape[-2]), int(aux_in.shape[-1])
                    if aux_pack is not None:
                        aux_ddp_ov = torch.stack([aux_pack[2 * k_aux], aux_pack[2 * k_aux + 1], zero], dim=0)
                        aux_ddp_ws = ddp_ws
                    else:
                        aux_ddp_ov = empty_f
                        aux_ddp_ws = 0
                    if self.aux_native_res and (ha, wa) != (h, w):
                        use_src_ign_native = bool(
                            has_ign and ign_src_prop is not None and ign_src_prop.shape[-2:] == (ha, wa)
                        )
                        k_emp_aux = _scaled_empty_topk(
                            self.empty_topk_pixels, ha, wa, h, w, enabled=self.scale_aux_empty_topk
                        )
                        if not use_custom_op:
                            aux_cfg = (
                                has_ign, use_src_ign_native, ha, wa, k_emp_aux,
                                do_ohem_now, self.ohem_visible_only, self._enable_ohem_ls,
                                do_asl_now, self.asl_visible_only, use_asl_m_now,
                                self._enable_tversky, self._enable_empty, use_softcap_now,
                                False, self._ddp_group_name, aux_ddp_ws, inv_n_aux_py, st, use_cache,
                            )
                            a_weighted, a_raw = _VOSQ4G20DAuxLwFn.apply(
                                aux_in, targets_prop_aux, ign_prop,
                                ign_src_prop if use_src_ign_native else empty_f,
                                vf_prop, sw, gt_vis_prop, scale_w_prop,
                                self._buf_ohem_weight, self._buf_ohem_pos_weight, self._buf_ohem_label_smoothing,
                                eff_asl_w_buf, self._buf_asl_alpha, self._buf_asl_gamma_pos, self._buf_asl_gamma_neg,
                                self._buf_asl_margin_neg, self._buf_asl_poly1_eps,
                                self._buf_tversky_weight, self._buf_tversky_alpha, self._buf_tversky_beta, self._buf_tversky_gamma,
                                self._buf_dice_eps, self._buf_empty_max_logit_weight, self._buf_empty_max_logit_margin,
                                self._buf_empty_softcap_tau,
                                self._buf_scale_area_beta, self._buf_scale_area_ref,
                                self._buf_scale_area_min, self._buf_scale_area_max,
                                self._buf_aux_weight, aux_ddp_ov, aux_cfg,
                            )
                            aux_w_acc = a_weighted if aux_w_acc is None else (aux_w_acc + a_weighted)
                            aux_raw_acc = a_raw if aux_raw_acc is None else (aux_raw_acc + a_raw)
                        else:
                            aux_prop = aux_in[:, 1:]
                            t_aux, ign_aux_buf = _vos_q4_downsample_aux_op(targets_prop_aux, ign_prop, has_ign, ha, wa)
                            ign_aux_in = (
                                ign_src_prop
                                if use_src_ign_native
                                else (ign_aux_buf if has_ign else empty_f)
                            )
                            a_loss, _, _, _, _ = _vos_q4_g20d_lw_v2_fwd_op(
                                aux_prop, t_aux, ign_aux_in, has_ign,
                                vf_prop, sw, gt_vis_prop, True, scale_w_prop, True,
                                self._buf_ohem_weight, self._buf_ohem_pos_weight, self._buf_ohem_label_smoothing,
                                eff_asl_w_buf, self._buf_asl_alpha, self._buf_asl_gamma_pos, self._buf_asl_gamma_neg,
                                self._buf_asl_margin_neg, self._buf_asl_poly1_eps,
                                self._buf_tversky_weight, self._buf_tversky_alpha, self._buf_tversky_beta, self._buf_tversky_gamma,
                                self._buf_dice_eps, self._buf_empty_max_logit_weight, self._buf_empty_max_logit_margin,
                                self._buf_empty_softcap_tau,
                                self._buf_scale_area_beta, self._buf_scale_area_ref,
                                self._buf_scale_area_min, self._buf_scale_area_max,
                                aux_ddp_ov,
                                k_emp_aux, do_ohem_now, self.ohem_visible_only, self._enable_ohem_ls,
                                do_asl_now, self.asl_visible_only, use_asl_m_now,
                                self._enable_tversky, self._enable_empty, use_softcap_now,
                                False, self._ddp_group_name, True, aux_ddp_ws,
                            )
                            aux_comp_acc = a_loss if aux_comp_acc is None else (aux_comp_acc + a_loss)
                    else:
                        aux_prop = aux_in[:, 1:]
                        ign_aux_core = ign_prop
                        if (ha, wa) != (h, w):
                            aux_prop, ign_aux_eff = VOSLoss._mask_weighted_bilinear_resize(
                                aux_prop, ign_prop if has_ign else None, (h, w), src_ign_5d=ign_src_prop
                            )
                            if ign_aux_eff is not None:
                                ign_aux_core = ign_aux_eff
                        aux_pc_flags = _pack_pc_flags(
                            has_ign, False, False, True, True,
                            self.lovasz_error_ordered, do_ohem_now, self.ohem_visible_only, self._enable_boundary, self._enable_ohem_ls,
                            self._enable_tversky, self._enable_bd_tversky, self._enable_empty, False, use_softcap_now,
                            self._enable_lovasz, False, False, False, False, True,
                            do_asl_now, self.asl_visible_only, self.asl_use_boundary_weight, use_asl_m_now,
                            False, False, False, False,
                        )
                        al9, _, _, _, _, _, _, _, _, _ = _vos_q4_g20d_pixel_core_fwd_op(
                            aux_prop, targets_prop_aux, ign_aux_core, empty_f, empty_f,
                            vf_prop, sw, gt_vis_prop, scale_w_prop,
                            self._buf_sbank, self._buf_distractor_topk_pixels, lov_seed_buf,
                            aux_ddp_ov,
                            self.ohem_min_pixels, self.boundary_radius, self.empty_topk_pixels,
                            self.lovasz_num_points, self.distractor_guard_radius, 0,
                            aux_pc_flags, self._ddp_group_name, aux_ddp_ws,
                        )
                        a_loss = torch.dot(al9, eff_w9_buf)
                        aux_comp_acc = a_loss if aux_comp_acc is None else (aux_comp_acc + a_loss)
                if aux_w_acc is not None:
                    total_loss = total_loss + (aux_w_acc * inv_n_aux_t if inv_n_aux_t is not None else aux_w_acc)
                if aux_comp_acc is not None:
                    aux_c = (
                        aux_comp_acc * inv_n_aux_t
                        if inv_n_aux_t is not None
                        else (aux_comp_acc if n_aux == 1 else (aux_comp_acc * inv_n_aux_py))
                    )
                    total_loss = total_loss + self._buf_aux_weight * aux_c
                    aux_raw_scaled = (
                        (aux_raw_acc * inv_n_aux_t if inv_n_aux_t is not None else (aux_raw_acc * inv_n_aux_py))
                        if aux_raw_acc is not None
                        else None
                    )
                    aux_det = aux_c.detach() if aux_raw_scaled is None else (aux_raw_scaled.detach() + aux_c.detach())
                else:
                    assert aux_raw_acc is not None
                    aux_det = (
                        (aux_raw_acc * inv_n_aux_t).detach()
                        if inv_n_aux_t is not None
                        else (aux_raw_acc if n_aux == 1 else (aux_raw_acc * inv_n_aux_py))
                    )
            else:
                aux_det = zero

            # 2b. Correlation auxiliary
            if corr_aux_loss_loc is not None:
                if aux_pack is not None:
                    s_corr = _ddp_scale_factor(corr_d_loc, aux_pack[_DDP_AUX_CORR_OFF], inv_ws_aux)
                    corr_aux_loss = corr_aux_loss_loc * s_corr
                else:
                    corr_aux_loss = corr_aux_loss_loc
                total_loss = total_loss + eff_corr_w_buf * corr_aux_loss
                corr_det = corr_aux_loss.detach()
            else:
                corr_det = zero

            # 2c. Prototype auxiliary
            if proto_comp_loc is not None:
                if aux_pack is not None:
                    s_proto = _ddp_scale_factor(proto_d_loc, aux_pack[_DDP_AUX_PROTO_OFF], inv_ws_aux)
                    p_c = proto_comp_loc * s_proto
                else:
                    p_c = proto_comp_loc
                total_loss = total_loss + eff_proto_w_buf * p_c
                proto_det = p_c.detach()
            elif proto_weighted_loc is not None and proto_raw_loc is not None:
                if aux_pack is not None:
                    s_proto = _ddp_scale_factor(proto_d_loc, aux_pack[_DDP_AUX_PROTO_OFF], inv_ws_aux)
                    total_loss = total_loss + proto_weighted_loc * s_proto
                    proto_det = (proto_raw_loc * s_proto).detach()
                else:
                    total_loss = total_loss + proto_weighted_loc
                    proto_det = proto_raw_loc
            else:
                proto_det = zero

            # 2d. PointRend auxiliary
            if pr_loss_loc is not None:
                if aux_pack is not None:
                    s_pr = _ddp_scale_factor(pr_d_loc, aux_pack[_DDP_AUX_PR_OFF], inv_ws_aux)
                    pointrend_loss = pr_loss_loc * s_pr
                else:
                    pointrend_loss = pr_loss_loc
                total_loss = total_loss + eff_pr_w_buf * pointrend_loss
                pr_det = pointrend_loss.detach()
            else:
                pr_det = zero

            # 2e. S4 Pass-1 + Uncertainty
            if want_p1 or want_unc:
                assert p1_in is not None and ul_in is not None
                assert gt_vis_prop is not None and scale_w_prop is not None
                h4_s4, w4_s4 = int(p1_in.shape[-2]), int(p1_in.shape[-1])
                ign_s4_p1 = (
                    ign_src_prop
                    if (has_ign and ign_src_prop is not None and ign_src_prop.shape[-2:] == (h4_s4, w4_s4))
                    else ign_prop
                )
                k_emp_s4 = _scaled_empty_topk(
                    self.empty_topk_pixels, h4_s4, w4_s4, h, w, enabled=self.scale_aux_empty_topk
                )
                s4_ddp_ov = aux_pack[_DDP_AUX_S4_OFF : _DDP_AUX_S4_OFF + 3].contiguous() if aux_pack is not None else empty_f
                s4_ddp_ws = ddp_ws if aux_pack is not None else 0

                if s4_same_shape:
                    if not use_custom_op:
                        s4_cfg = (
                            has_ign, k_emp_s4, want_p1,
                            do_ohem_now, self.ohem_visible_only, do_asl_now, self.asl_visible_only, use_asl_m_now,
                            self._enable_tversky, self._enable_empty, use_softcap_now, want_unc,
                            False, self._ddp_group_name, s4_ddp_ws, st, use_cache,
                        )
                        s4_total, s4_l2_det = _VOSQ4G20DS4FullFn.apply(
                            p1_in, ul_in, targets_prop, ign_s4_p1, vf_prop, sw, gt_vis_prop, scale_w_prop,
                            eff_s4_w2_buf,
                            self._buf_ohem_weight, self._buf_ohem_pos_weight,
                            eff_asl_w_buf, self._buf_asl_alpha, self._buf_asl_gamma_pos, self._buf_asl_gamma_neg,
                            self._buf_asl_margin_neg, self._buf_asl_poly1_eps,
                            self._buf_tversky_weight, self._buf_tversky_alpha, self._buf_tversky_beta, self._buf_tversky_gamma,
                            self._buf_dice_eps, self._buf_empty_max_logit_weight, self._buf_empty_max_logit_margin,
                            self._buf_empty_softcap_tau, s4_ddp_ov, s4_cfg,
                        )
                        total_loss = total_loss + s4_total
                    else:
                        l2_s4, _, _, _, _, _, _, _, _ = _vos_q4_g20d_s4_unc_pass1_fwd_op(
                            p1_in[:, 1:], ul_in[:, 1:], targets_prop, ign_s4_p1, has_ign, vf_prop, sw,
                            gt_vis_prop, scale_w_prop,
                            self._buf_ohem_weight, self._buf_ohem_pos_weight,
                            eff_asl_w_buf, self._buf_asl_alpha, self._buf_asl_gamma_pos, self._buf_asl_gamma_neg,
                            self._buf_asl_margin_neg, self._buf_asl_poly1_eps,
                            self._buf_tversky_weight, self._buf_tversky_alpha, self._buf_tversky_beta, self._buf_tversky_gamma,
                            self._buf_dice_eps, self._buf_empty_max_logit_weight, self._buf_empty_max_logit_margin,
                            self._buf_empty_softcap_tau, s4_ddp_ov,
                            k_emp_s4, want_p1, do_ohem_now, self.ohem_visible_only,
                            do_asl_now, self.asl_visible_only, use_asl_m_now,
                            self._enable_tversky, self._enable_empty, use_softcap_now, want_unc,
                            False, self._ddp_group_name, s4_ddp_ws,
                        )
                        total_loss = total_loss + torch.dot(l2_s4, eff_s4_w2_buf)
                        s4_l2_det = l2_s4.detach()
                else:
                    p1_sub = p1_in[:, 1:]
                    if want_p1:
                        l2_p1, _, _, _, _, _, _, _, _ = _vos_q4_g20d_s4_unc_pass1_fwd_op(
                            p1_sub, p1_sub.detach(), targets_prop, ign_s4_p1, has_ign, vf_prop, sw,
                            gt_vis_prop, scale_w_prop,
                            self._buf_ohem_weight, self._buf_ohem_pos_weight,
                            eff_asl_w_buf, self._buf_asl_alpha, self._buf_asl_gamma_pos, self._buf_asl_gamma_neg,
                            self._buf_asl_margin_neg, self._buf_asl_poly1_eps,
                            self._buf_tversky_weight, self._buf_tversky_alpha, self._buf_tversky_beta, self._buf_tversky_gamma,
                            self._buf_dice_eps, self._buf_empty_max_logit_weight, self._buf_empty_max_logit_margin,
                            self._buf_empty_softcap_tau, s4_ddp_ov,
                            k_emp_s4, True, do_ohem_now, self.ohem_visible_only,
                            do_asl_now, self.asl_visible_only, use_asl_m_now,
                            self._enable_tversky, self._enable_empty, use_softcap_now, False,
                            False, self._ddp_group_name, s4_ddp_ws,
                        )
                        p1_val = l2_p1[0]
                        total_loss = total_loss + eff_s4_w2_buf[0] * p1_val
                    else:
                        p1_val = zero
                    if want_unc and unc_mismatch_loc is not None:
                        if aux_pack is not None:
                            s_u = _ddp_scale_factor(unc_mismatch_d_loc, aux_pack[_DDP_AUX_S4_OFF + 2], inv_ws_aux)
                            unc_val = unc_mismatch_loc * s_u
                        else:
                            unc_val = unc_mismatch_loc
                        total_loss = total_loss + eff_s4_w2_buf[1] * unc_val
                    else:
                        unc_val = zero
                    s4_l2_det = torch.stack([p1_val.detach(), unc_val.detach()], dim=0)
            else:
                s4_l2_det = torch.zeros((2,), dtype=torch.float32, device=dev)

            # 2f. Mask flicker auxiliary
            if fl_comp_loc is not None:
                if aux_pack is not None:
                    s_fl = _ddp_scale_factor(fl_d_loc, aux_pack[_DDP_AUX_FL_OFF], inv_ws_aux)
                    fl_loss = fl_comp_loc * s_fl
                else:
                    fl_loss = fl_comp_loc
                total_loss = total_loss + eff_flicker_w_buf * fl_loss
                flicker_det = fl_loss.detach()
            elif fl_weighted_loc is not None and fl_raw_loc is not None:
                if aux_pack is not None:
                    s_fl = _ddp_scale_factor(fl_d_loc, aux_pack[_DDP_AUX_FL_OFF], inv_ws_aux)
                    total_loss = total_loss + fl_weighted_loc * s_fl
                    flicker_det = (fl_raw_loc * s_fl).detach()
                else:
                    total_loss = total_loss + fl_weighted_loc
                    flicker_det = fl_raw_loc
            else:
                flicker_det = zero

            # 2g. Occlusion flicker + Brier auxiliary
            if do_fl_occ_now or do_brier_now:
                assert occ_logits is not None and occ_sub_all is not None and gt_vis_prop is not None
                if aux_pack is not None:
                    s_flo = _ddp_scale_factor(flo_d_loc, aux_pack[_DDP_AUX_FLO_OFF], inv_ws_aux) if do_fl_occ_now else zero
                    s_br = _ddp_scale_factor(br_d_loc, aux_pack[_DDP_AUX_BR_OFF], inv_ws_aux) if do_brier_now else zero
                else:
                    s_flo = None
                    s_br = None
                if not use_custom_op:
                    fl_occ_w_eff = (eff_flicker_occ_w_buf * s_flo) if s_flo is not None else eff_flicker_occ_w_buf
                    brier_w_eff = (eff_occ_brier_w_buf * s_br) if s_br is not None else eff_occ_brier_w_buf
                    oa_cfg = (do_fl_occ_now, do_brier_now, st, use_cache)
                    oa_weighted, oa_l2 = _VOSQ4OccAuxFn.apply(
                        occ_logits, gt_vis_prop, vf_occ_aux, sw,
                        fl_occ_w_eff, brier_w_eff, oa_cfg,
                    )
                    total_loss = total_loss + oa_weighted
                    if do_fl_occ_now:
                        flicker_occ_det = (oa_l2[0] * s_flo).detach() if s_flo is not None else oa_l2[0]
                    else:
                        flicker_occ_det = zero
                    if do_brier_now:
                        occ_brier_det = (oa_l2[1] * s_br).detach() if s_br is not None else oa_l2[1]
                    else:
                        occ_brier_det = zero
                else:
                    oa_l2, _ = _vos_q4_occ_aux_fwd_op(
                        occ_sub_all, gt_vis_prop, vf_occ_aux, sw, do_fl_occ_now, do_brier_now
                    )
                    if do_fl_occ_now:
                        fl_o_v = (oa_l2[0] * s_flo) if s_flo is not None else oa_l2[0]
                        total_loss = total_loss + eff_flicker_occ_w_buf * fl_o_v
                        flicker_occ_det = fl_o_v.detach()
                    else:
                        flicker_occ_det = zero
                    if do_brier_now:
                        br_v = (oa_l2[1] * s_br) if s_br is not None else oa_l2[1]
                        total_loss = total_loss + eff_occ_brier_w_buf * br_v
                        occ_brier_det = br_v.detach()
                    else:
                        occ_brier_det = zero
            else:
                flicker_occ_det = zero
                occ_brier_det = zero

            if aux_pack is not None:
                # Cross-rank safety during CUDA Graph capture/replay: if ANY peer overflowed >16 aux heads,
                # poison `total_loss` to NaN with zero D2H sync so no rank can silently train on dropped heads!
                total_loss = torch.where(
                    aux_pack[_DDP_AUX_OVF_OFF] > 0.5,
                    total_loss.new_full((), float("nan")),
                    total_loss,
                )

            return (
                total_loss, losses9_det, s4_l2_det, recon_det, aux_det, corr_det, pr_det,
                proto_det, flicker_det, flicker_occ_det, occ_brier_det,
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
        asl_focal_weight: float | None = None,
        supervise_frame_mask: torch.Tensor | None = None,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if self.loss_version != "v2":
            eff_vf = valid_frame_mask
            if supervise_frame_mask is not None:
                bsz_v1, t_len_v1 = int(mask_logits.shape[0]), int(mask_logits.shape[1])
                sm_v1 = _normalize_supervise_frame_mask(supervise_frame_mask, bsz_v1, t_len_v1, mask_logits.device)
                if eff_vf is None:
                    eff_vf = sm_v1
                else:
                    vf_v1 = eff_vf.to(device=mask_logits.device, dtype=torch.float32)
                    vf_v1 = torch.where(torch.isfinite(vf_v1), vf_v1.clamp(0.0, 1.0), torch.zeros_like(vf_v1))
                    eff_vf = vf_v1 * sm_v1
            return super().forward(
                mask_logits, target_masks, occ_logits=occ_logits, valid_frame_mask=eff_vf,
                ignore_pixel_mask=ignore_pixel_mask, sample_weights=sample_weights,
                aux_mask_logits=aux_mask_logits, corr_aux_dict=corr_aux_dict, corr_aux_weight=corr_aux_weight,
                point_logits=point_logits, point_coords=point_coords, point_valid=point_valid,
                pointrend_weight=pointrend_weight, unc_logits=unc_logits,
                pass1_mask_logits_s4=pass1_mask_logits_s4, unc_weight=unc_weight,
                pass1_aux_weight=pass1_aux_weight, distractor_mask=distractor_mask,
                distractor_loss_weight=distractor_loss_weight, aux_f16=aux_f16,
                proto_loss_weight=proto_loss_weight, flicker_loss_weight=flicker_loss_weight,
                flicker_occ_weight=flicker_occ_weight, occ_brier_weight=occ_brier_weight,
                return_metrics=return_metrics,
            )

        if self._buf_aux_weight.device != mask_logits.device:
            self.to(mask_logits.device)

        if self._enable_lovasz and not self._fixed_lovasz_seed:
            self._py_lov_seed += 1
            if self._buf_lov_seed.is_cuda or self._compile_core or torch.compiler.is_compiling():
                with torch.no_grad():
                    self._buf_lov_seed.add_(1)

        if corr_aux_weight is None:
            eff_corr_buf = self._buf_corr_aux_weight
        else:
            cw = max(0.0, float(corr_aux_weight))
            if cw > 0.0:
                self._enable_corr_aux = True
            with torch.no_grad():
                self._buf_call_corr_aux_weight.fill_(cw)
                eff_corr_buf = self._buf_call_corr_aux_weight.clone()

        if pointrend_weight is None:
            eff_pr_buf = self._buf_pointrend_weight
        else:
            pw = max(0.0, float(pointrend_weight))
            if pw > 0.0:
                self._enable_pointrend = True
            with torch.no_grad():
                self._buf_call_pointrend_weight.fill_(pw)
                eff_pr_buf = self._buf_call_pointrend_weight.clone()

        if pass1_aux_weight is None and unc_weight is None:
            eff_s4_w2_buf = self._buf_s4_w2
        else:
            with torch.no_grad():
                self._buf_call_s4_w2.copy_(self._buf_s4_w2)
                if pass1_aux_weight is not None:
                    p1w = max(0.0, float(pass1_aux_weight))
                    if p1w > 0.0:
                        self._enable_pass1_aux = True
                    self._buf_call_s4_w2[0].fill_(p1w)
                if unc_weight is not None:
                    uw = max(0.0, float(unc_weight))
                    if uw > 0.0:
                        self._enable_unc = True
                    self._buf_call_s4_w2[1].fill_(uw)
                eff_s4_w2_buf = self._buf_call_s4_w2.clone()

        if distractor_loss_weight is None and asl_focal_weight is None:
            eff_w9_buf = self._buf_w9
        else:
            with torch.no_grad():
                self._buf_call_w9.copy_(self._buf_w9)
                if distractor_loss_weight is not None:
                    dw = max(0.0, float(distractor_loss_weight))
                    if dw > 0.0:
                        self._enable_distractor = True
                    self._buf_call_w9[6].fill_(dw)
                if asl_focal_weight is not None:
                    aw = max(0.0, float(asl_focal_weight))
                    if aw > 0.0:
                        self._enable_asl = True
                    self._buf_call_w9[8].fill_(aw)
                eff_w9_buf = self._buf_call_w9.clone()

        if proto_loss_weight is None:
            eff_proto_buf = self._buf_proto_loss_weight
        else:
            prw = max(0.0, float(proto_loss_weight))
            if prw > 0.0:
                self._enable_proto = True
            with torch.no_grad():
                self._buf_call_proto_loss_weight.fill_(prw)
                eff_proto_buf = self._buf_call_proto_loss_weight.clone()

        if flicker_loss_weight is None:
            eff_flicker_buf = self._buf_flicker_loss_weight
        else:
            flw = max(0.0, float(flicker_loss_weight))
            if flw > 0.0:
                self._enable_flicker = True
            with torch.no_grad():
                self._buf_call_flicker_loss_weight.fill_(flw)
                eff_flicker_buf = self._buf_call_flicker_loss_weight.clone()

        if flicker_occ_weight is None:
            eff_flicker_occ_buf = self._buf_flicker_occ_weight
        else:
            fow = max(0.0, float(flicker_occ_weight))
            if fow > 0.0:
                self._enable_flicker_occ = True
            with torch.no_grad():
                self._buf_call_flicker_occ_weight.fill_(fow)
                eff_flicker_occ_buf = self._buf_call_flicker_occ_weight.clone()

        if occ_brier_weight is None:
            eff_occ_brier_buf = self._buf_occ_brier_weight
        else:
            obw = max(0.0, float(occ_brier_weight))
            if obw > 0.0:
                self._enable_occ_brier = True
            with torch.no_grad():
                self._buf_call_occ_brier_weight.fill_(obw)
                eff_occ_brier_buf = self._buf_call_occ_brier_weight.clone()

        eff_dist_mask: torch.Tensor | None
        if self._enable_distractor or self._enable_proto:
            t_shape = target_masks.shape
            t_bsz, t_t = int(t_shape[0]), int(t_shape[1])
            t_h, t_w = int(t_shape[-2]), int(t_shape[-1])
            if distractor_mask is None:
                eff_dist_mask = self._get_zero_distractor_mask(t_bsz, t_t, t_h, t_w, mask_logits.device)
            elif distractor_mask.dtype == torch.bool:
                eff_dist_mask = distractor_mask.unsqueeze(2) if distractor_mask.ndim == 4 else distractor_mask
            else:
                eff_dist_mask = distractor_mask > 0.5
                if eff_dist_mask.ndim == 4:
                    eff_dist_mask = eff_dist_mask.unsqueeze(2)
        else:
            eff_dist_mask = None

        (
            total_loss, losses9_det, s4_l2_det, recon_det, aux_det, corr_det, pr_det,
            proto_det, flicker_det, flicker_occ_det, occ_brier_det,
        ) = self._compiled_core(
            mask_logits, target_masks, occ_logits, valid_frame_mask, ignore_pixel_mask,
            sample_weights, aux_mask_logits, corr_aux_dict, eff_corr_buf,
            point_logits, point_coords, point_valid, eff_pr_buf,
            unc_logits, pass1_mask_logits_s4, eff_s4_w2_buf,
            eff_dist_mask, eff_w9_buf, eff_proto_buf, eff_flicker_buf,
            eff_flicker_occ_buf, eff_occ_brier_buf, aux_f16, self._buf_lov_seed,
            supervise_frame_mask,
        )

        if not return_metrics:
            return total_loss, {}

        vals = torch.cat(
            [
                losses9_det,
                s4_l2_det,
                torch.stack(
                    [
                        total_loss.detach(), recon_det, aux_det, corr_det, pr_det,
                        proto_det, flicker_det, flicker_occ_det, occ_brier_det,
                    ],
                    dim=0,
                ),
            ],
            dim=0,
        ).tolist()
        return total_loss, {
            "loss_total": float(vals[11]),
            "loss_bce_focal": float(vals[0] + vals[8]),
            "loss_dice": float(vals[2]),
            "loss_occ": float(vals[7]),
            "loss_joint_empty": float(vals[5]),
            "loss_recon": float(vals[12]),
            "loss_aux": float(vals[13]),
            "loss_corr_aux": float(vals[14]),
            "loss_pointrend": float(vals[15]),
            "loss_pass1_s4": float(vals[9]),
            "loss_unc": float(vals[10]),
            "loss_distractor": float(vals[6]),
            "loss_ohem_bce": float(vals[0]),
            "loss_asl_focal": float(vals[8]),
            "loss_lovasz": float(vals[1]),
            "loss_tversky": float(vals[2]),
            "loss_bd_tversky": float(vals[3]),
            "loss_empty": float(vals[4]),
            "loss_proto": float(vals[16]),
            "loss_flicker": float(vals[17]),
            "loss_flicker_occ": float(vals[18]),
            "loss_occ_brier": float(vals[19]),
        }


def make_vos_loss_q4_gen20d(
    base: VOSLoss | nn.Module,
    *,
    config: Gen20DLossConfig | None = None,
    **kwargs: Any,
) -> VOSLossQ4Gen20D:
    """Wrap any `VOSLoss`, `CompilableVOSLoss`, or `VOSLossQ4` into a Gen 20D `VOSLossQ4Gen20D`."""
    return VOSLossQ4Gen20D(base, config=config, **kwargs)


def patch_vos_loss_q4_gen20d(
    criterion: nn.Module,
    *,
    config: Gen20DLossConfig | None = None,
    **kwargs: Any,
) -> VOSLossQ4Gen20D:
    """Reversible drop-in patcher converting any VOS criterion into `VOSLossQ4Gen20D`."""
    wrapped = VOSLossQ4Gen20D(criterion, config=config, **kwargs)
    object.__setattr__(wrapped, "_orig_criterion_ref", criterion)
    return wrapped


def unpatch_vos_loss_q4_gen20d(criterion: nn.Module) -> nn.Module:
    """Restore the original criterion wrapped by `patch_vos_loss_q4_gen20d`."""
    orig = criterion.__dict__.get("_orig_criterion_ref")
    if orig is not None:
        return orig
    return criterion


# ---------------------------------------------------------------------------
# Independent Pure-PyTorch FP32 Autograd Reference (`L0–L4`, Zero Triton!)
# ---------------------------------------------------------------------------
def vos_loss_gen20d_pytorch_ref(
    mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    *,
    occ_logits: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    supervise_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    pass1_mask_logits_s4: torch.Tensor | None = None,
    unc_logits: torch.Tensor | None = None,
    # Core weights
    ohem_weight: float = 1.0,
    ohem_top_frac: float = 0.25,
    ohem_min_pixels: int = 4096,
    ohem_pos_weight: float = 1.5,
    boundary_weight: float = 0.25,
    boundary_radius: int = 2,
    ohem_label_smoothing: float = 0.0,
    lovasz_weight: float = 0.0,
    lovasz_num_points: int = 16384,
    lovasz_error_ordered: bool = True,
    tversky_weight: float = 0.75,
    tversky_alpha: float = 0.40,
    tversky_beta: float = 0.60,
    tversky_gamma: float = 1.0,
    boundary_tversky_weight: float = 0.10,
    boundary_tversky_alpha: float | None = None,
    boundary_tversky_beta: float | None = None,
    boundary_tversky_gamma: float | None = None,
    dice_eps: float = 1.0,
    empty_max_logit_weight: float = 0.30,
    empty_max_logit_margin: float = 1.0,
    empty_topk_pixels: int = 1024,
    empty_softcap_tau: float = 0.0,
    joint_empty_weight: float = 0.15,
    occ_weight: float = 0.50,
    occ_pos_weight: float = 0.75,
    occ_focal_gamma: float = 1.5,
    occ_focal_gamma_neg: float | None = None,
    occ_mode: str = "focal_bce",
    occ_ia_alpha: float = 0.25,
    occ_ia_min: float = 0.25,
    occ_vfl_floor: float = 0.3,
    occ_vfl_alpha: float = 1.0,
    occ_iou_eps: float = 1.0e-6,
    occ_guard_has_vp: bool = True,
    ohem_visible_only: bool = False,
    asl_focal_weight: float = 0.0,
    asl_alpha: float = 0.25,
    asl_gamma_pos: float = 2.0,
    asl_gamma_neg: float = 2.0,
    asl_margin_neg: float = 0.0,
    asl_poly1_eps: float = 0.0,
    asl_visible_only: bool = False,
    asl_use_boundary_weight: bool = False,
    scale_area_beta: float = 0.35,
    scale_area_ref: float = 0.05,
    scale_area_min: float = 0.002,
    scale_area_max: float = 3.0,
    prompt_recon_weight: float = 0.0,
    pass1_aux_weight: float = 0.0,
    unc_weight: float = 0.0,
    ddp_denoms_override: torch.Tensor | None = None,
    ddp_world_size_override: int = 0,
    scale_aux_empty_topk: bool = False,
    causal_frontier_ramp: bool = False,
    occ_void_absent_guard: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Transparent PyTorch-autograd FP32 reference for all Gen 20D `L0–L4` terms (zero Triton)."""
    logits_in = (mask_logits.unsqueeze(2) if mask_logits.ndim == 4 else mask_logits).float()
    targets_in = (target_masks.unsqueeze(2) if target_masks.ndim == 4 else target_masks).float()
    bsz, t_len, _, h, w = logits_in.shape
    dev = logits_in.device
    t_sub = t_len - 1
    hw = h * w
    n_frames = bsz * t_sub

    if valid_frame_mask is None:
        vf = torch.ones((bsz, t_len), dtype=torch.float32, device=dev)
    else:
        vf_raw = valid_frame_mask.to(device=dev, dtype=torch.float32)
        vf = torch.where(torch.isfinite(vf_raw), vf_raw.clamp(0.0, 1.0), torch.zeros_like(vf_raw))
    if supervise_frame_mask is not None:
        vf = vf * _normalize_supervise_frame_mask(supervise_frame_mask, bsz, t_len, dev)
    if sample_weights is None:
        sw = torch.ones((bsz,), dtype=torch.float32, device=dev)
    else:
        sw_raw = sample_weights.to(device=dev, dtype=torch.float32)
        sw = torch.where(torch.isfinite(sw_raw) & (sw_raw > 0.0), sw_raw, torch.zeros_like(sw_raw))
        vf = vf * (sw > 0.0).to(dtype=torch.float32).unsqueeze(1)
    if ignore_pixel_mask is None:
        ign_full = None
    else:
        ign_5d = (ignore_pixel_mask.unsqueeze(2) if ignore_pixel_mask.ndim == 4 else ignore_pixel_mask).to(
            device=dev, dtype=torch.float32
        )
        ign_full = torch.where(torch.isfinite(ign_5d), ign_5d.clamp(0.0, 1.0), torch.ones_like(ign_5d))

    z_raw = logits_in[:, 1:]
    y_raw = targets_in[:, 1:]
    vf_p = vf[:, 1:]
    pv = None if ign_full is None else ((1.0 - ign_full[:, 1:]) * vf_p.view(bsz, t_sub, 1, 1, 1))
    pix_active = ((pv > 0.0) if pv is not None else (vf_p.view(bsz, t_sub, 1, 1, 1) > 0.0)).expand_as(z_raw)
    z = torch.where(pix_active, z_raw, torch.zeros_like(z_raw))
    y = torch.where(pix_active, y_raw, torch.zeros_like(y_raw))
    if pv is None:
        valid_cnt = torch.full((bsz, t_sub), float(hw), dtype=torch.float32, device=dev)
        has_vp = vf_p
        has_no_void = vf_p
        fg_area = y.sum(dim=(2, 3, 4))
    else:
        valid_cnt = pv.sum(dim=(2, 3, 4))
        has_vp = (valid_cnt > 0.0).float() * vf_p
        has_no_void = (valid_cnt >= (float(hw) - 0.5) * vf_p).float() * vf_p
        fg_area = (y * pv).sum(dim=(2, 3, 4))

    gt_vis = (fg_area > 0.5).float()
    if scale_area_beta > 0.0:
        af = (fg_area / valid_cnt.clamp(min=1.0)).clamp(min=scale_area_min)
        scale_w = (scale_area_ref / af).pow(scale_area_beta).clamp(1.0, scale_area_max)
    else:
        scale_w = torch.ones((bsz, t_sub), dtype=torch.float32, device=dev)

    fw = has_vp * sw.view(bsz, 1)
    fw_no_void = has_no_void * sw.view(bsz, 1)
    if causal_frontier_ramp and t_sub > 1:
        ramp_t = (
            0.55 + 0.90 * torch.arange(t_sub, device=dev, dtype=torch.float32) / float(t_sub - 1)
        ).view(1, t_sub)
        fw = fw * ramp_t
        fw_no_void = fw_no_void * ramp_t
        fw_occ_vis = fw if occ_guard_has_vp else (vf_p * sw.view(bsz, 1) * ramp_t)
    else:
        fw_occ_vis = fw if occ_guard_has_vp else (vf_p * sw.view(bsz, 1))
    vis_fw = fw * gt_vis * scale_w
    fw_abs = fw_no_void if occ_void_absent_guard else fw
    emp_fw = fw_abs * (1.0 - gt_vis)
    fw_occ = torch.where(gt_vis > 0.5, fw_occ_vis, fw_abs) if occ_void_absent_guard else fw_occ_vis

    if ddp_denoms_override is not None and ddp_world_size_override > 0:
        d3 = ddp_denoms_override.detach().to(device=dev, dtype=torch.float32)
        inv_ws = 1.0 / float(ddp_world_size_override)
        vis_sum = d3[0].clamp(min=1.0) * inv_ws
        any_vis = (d3[0] > 0.0).float()
        fw_sum = d3[1].clamp(min=1.0) * inv_ws
        any_valid = (d3[1] > 0.0).float()
        fw_occ_sum = d3[2].clamp(min=1.0) * inv_ws
        any_occ = (d3[2] > 0.0).float()
        any_emp = (emp_fw.sum() > 0.0).float() * any_valid
    else:
        vis_sum = vis_fw.sum().clamp(min=1.0)
        any_vis = (vis_fw.sum() > 0.0).float()
        fw_sum = fw.sum().clamp(min=1.0)
        any_valid = (fw.sum() > 0.0).float()
        fw_occ_sum = fw_occ.sum().clamp(min=1.0)
        any_occ = (fw_occ.sum() > 0.0).float()
        any_emp = (emp_fw.sum() > 0.0).float()

    zero = z.reshape(-1)[:0].sum()
    need_ohem_band = (ohem_weight > 0.0) and (boundary_weight > 0.0) and min(h, w) >= max(32, 2 * boundary_radius + 1)
    need_asl_band = (asl_focal_weight > 0.0) and asl_use_boundary_weight and (boundary_weight > 0.0) and min(h, w) >= max(32, 2 * boundary_radius + 1)
    need_bd_tv = (boundary_tversky_weight > 0.0) and min(h, w) >= (2 * boundary_radius + 1)
    band = (
        _morphological_boundary_band(y.reshape(n_frames, 1, h, w), radius=boundary_radius).reshape(bsz, t_sub, 1, h, w)
        if (need_ohem_band or need_asl_band or need_bd_tv) else None
    )

    # 1. OHEM BCE
    if ohem_weight > 0.0:
        t_bce = (
            torch.where(gt_vis.view(bsz, t_sub, 1, 1, 1) > 0.5, y * (1.0 - ohem_label_smoothing) + 0.5 * ohem_label_smoothing, y)
            if ohem_label_smoothing > 0.0 else y
        )
        bce_raw = F.binary_cross_entropy_with_logits(
            z, t_bce, reduction="none", pos_weight=torch.tensor(ohem_pos_weight, dtype=torch.float32, device=dev)
        )
        pix_w = (1.0 + boundary_weight * band) * (1.0 if pv is None else pv) if (need_ohem_band and band is not None) else pv
        k_ohem = min(hw, max(ohem_min_pixels, int(round(hw * ohem_top_frac))))
        if k_ohem >= hw or ohem_top_frac >= 1.0:
            f_ohem = bce_raw.mean(dim=(2, 3, 4)) if pix_w is None else ((bce_raw * pix_w).sum(dim=(2, 3, 4)) / pix_w.sum(dim=(2, 3, 4)).clamp(min=1.0))
        else:
            bf = bce_raw.reshape(n_frames, hw)
            if pix_w is None:
                idx = torch.topk(bf, k=k_ohem, dim=-1, largest=True, sorted=False).indices
                f_ohem = bf.gather(1, idx).mean(dim=1).reshape(bsz, t_sub)
            else:
                pf = pix_w.reshape(n_frames, hw)
                sc = bf * pf
                if pv is not None:
                    sc = sc.masked_fill(pv.reshape(n_frames, hw) <= 0.5, -1.0)
                idx = torch.topk(sc, k=k_ohem, dim=-1, largest=True, sorted=False).indices
                f_ohem = ((bf.gather(1, idx) * pf.gather(1, idx)).sum(dim=1) / pf.gather(1, idx).sum(dim=1).clamp(min=1.0)).reshape(bsz, t_sub)
        l_ohem = ((f_ohem * vis_fw).sum() / vis_sum * any_vis) if ohem_visible_only else ((f_ohem * fw).sum() / fw_sum * any_valid)
    else:
        l_ohem = zero

    # 2. ASL + Poly-1 (pure autograd!)
    if asl_focal_weight > 0.0:
        p = torch.sigmoid(z)
        q_pos = torch.sigmoid(-z)
        sp_neg = F.softplus(-z)
        sp_pos = F.softplus(z)
        q_pow = torch.exp(-asl_gamma_pos * sp_pos) if asl_gamma_pos > 0.0 else torch.ones_like(z)
        l_pos = y * asl_alpha * q_pow * sp_neg
        if asl_margin_neg <= 0.0:
            p_pow = torch.exp(-asl_gamma_neg * sp_neg) if asl_gamma_neg > 0.0 else torch.ones_like(z)
            l_neg = (1.0 - y) * (1.0 - asl_alpha) * p_pow * sp_pos
        else:
            m_c = min(max(asl_margin_neg, 0.0), 1.0 - 1.0e-6)
            pm_raw = p - m_c
            active = pm_raw > 0.0
            pm_safe = torch.where(active, pm_raw, torch.full_like(p, 0.5))
            pm_pow = torch.where(active, pm_safe.pow(asl_gamma_neg) if asl_gamma_neg > 0.0 else torch.ones_like(p), torch.zeros_like(p))
            neg_log1m = torch.where(pm_safe < 0.5, -torch.log1p(-pm_safe), -torch.log((q_pos + m_c).clamp(min=1.0e-30)))
            l_neg = torch.where(active, (1.0 - y) * (1.0 - asl_alpha) * pm_pow * neg_log1m, torch.zeros_like(z))
        l_poly = asl_poly1_eps * (y * q_pos + (1.0 - y) * p)
        asl_px = l_pos + l_neg + l_poly
        pw_asl = (1.0 + boundary_weight * band) * (1.0 if pv is None else pv) if (need_asl_band and band is not None) else pv
        f_asl = asl_px.mean(dim=(2, 3, 4)) if pw_asl is None else ((asl_px * pw_asl).sum(dim=(2, 3, 4)) / pw_asl.sum(dim=(2, 3, 4)).clamp(min=1.0))
        l_asl = ((f_asl * vis_fw).sum() / vis_sum * any_vis) if asl_visible_only else ((f_asl * fw).sum() / fw_sum * any_valid)
    else:
        l_asl = zero

    # 3. Lovasz
    if lovasz_weight > 0.0:
        pv_lov = None if pv is None else pv.reshape(n_frames, hw)
        f_lov = _sampled_lovasz_hinge_visible(
            z.reshape(n_frames, hw), y.reshape(n_frames, hw), pv_lov,
            n_pts=lovasz_num_points, error_ordered=lovasz_error_ordered,
        ).reshape(bsz, t_sub)
        l_lov = (f_lov * vis_fw).sum() / vis_sum * any_vis
    else:
        l_lov = zero

    # 4. Region & Boundary Focal-Tversky
    probs = torch.sigmoid(z)
    if pv is None:
        tp = (probs * y).sum(dim=(2, 3, 4))
        fp = (probs * (1.0 - y)).sum(dim=(2, 3, 4))
        fn = ((1.0 - probs) * y).sum(dim=(2, 3, 4))
    else:
        pm = probs * pv
        tm = y * pv
        tp = (pm * tm).sum(dim=(2, 3, 4))
        fp = (pm * (1.0 - y)).sum(dim=(2, 3, 4))
        fn = ((1.0 - probs) * tm).sum(dim=(2, 3, 4))

    def _ft_auto(ell_raw: torch.Tensor, tv_g: float) -> torch.Tensor:
        if tv_g == 1.0:
            return ell_raw
        ell = ell_raw.clamp(min=0.0)
        if tv_g < 1.0:
            return torch.where(ell > 0.0, (ell + 1.0e-6).pow(tv_g) - (1.0e-6 ** tv_g), torch.zeros_like(ell))
        return ell.pow(tv_g)

    if tversky_weight > 0.0:
        t_val = (tp + dice_eps) / (tp + tversky_alpha * fp + tversky_beta * fn + dice_eps)
        f_tv = _ft_auto(1.0 - t_val, tversky_gamma)
        l_tv = (f_tv * vis_fw).sum() / vis_sum * any_vis
    else:
        l_tv = zero

    if need_bd_tv and band is not None:
        btv_a = tversky_alpha if boundary_tversky_alpha is None else boundary_tversky_alpha
        btv_b = tversky_beta if boundary_tversky_beta is None else boundary_tversky_beta
        btv_g = tversky_gamma if boundary_tversky_gamma is None else boundary_tversky_gamma
        bw_t = band if pv is None else (band * pv)
        tp_b = (probs * bw_t * y).sum(dim=(2, 3, 4))
        fp_b = (probs * bw_t * (1.0 - y)).sum(dim=(2, 3, 4))
        fn_b = ((1.0 - probs) * y * bw_t).sum(dim=(2, 3, 4))
        tb_val = (tp_b + dice_eps) / (tp_b + btv_a * fp_b + btv_b * fn_b + dice_eps)
        f_bdtv = _ft_auto(1.0 - tb_val, btv_g)
        l_bdtv = (f_bdtv * vis_fw).sum() / vis_sum * any_vis
    else:
        l_bdtv = zero

    # 5. Soft-Capped Empty & Joint-Empty
    tau_eff = _normalize_softcap_tau(empty_softcap_tau)
    do_jemp = (occ_logits is not None) and (joint_empty_weight > 0.0)
    if empty_max_logit_weight > 0.0 or do_jemp:
        k_emp = min(max(1, empty_topk_pixels), hw)
        if pv is None:
            top_z = z.reshape(n_frames, hw) if k_emp >= hw else torch.topk(z.reshape(n_frames, hw), k=k_emp, dim=-1, largest=True, sorted=False).values
            top_v = None
        else:
            ml = z.masked_fill(pv <= 0.5, -1.0e4)
            if k_emp >= hw:
                top_z = ml.reshape(n_frames, hw)
                top_v = pv.reshape(n_frames, hw)
            else:
                tr = torch.topk(ml.reshape(n_frames, hw), k=k_emp, dim=-1, largest=True, sorted=False)
                top_z = tr.values
                top_v = pv.reshape(n_frames, hw).gather(1, tr.indices)
        if empty_max_logit_weight > 0.0:
            sp_e = _ref_softcap_sp_val(top_z + empty_max_logit_margin, tau_eff)
            l_emp = (sp_e.mean(dim=-1).reshape(bsz, t_sub) * emp_fw).sum() / fw_sum * any_emp
        else:
            l_emp = zero
        if do_jemp:
            assert occ_logits is not None
            occ_sub_r = (occ_logits[:, 1:, 0] if occ_logits.ndim == 3 else occ_logits[:, 1:]).float()
            occ_j = torch.where(
                emp_fw.reshape(n_frames, 1) > 0.0,
                occ_sub_r.reshape(n_frames, 1),
                torch.zeros((n_frames, 1), dtype=torch.float32, device=dev),
            ).expand_as(top_z)
            z_joint = -torch.logsumexp(torch.stack([-top_z, -occ_j, -top_z - occ_j], dim=-1), dim=-1)
            sp_j = _ref_softcap_sp_val(z_joint + empty_max_logit_margin, tau_eff)
            if top_v is not None:
                sp_j = torch.where(top_v > 0.5, sp_j, torch.zeros_like(sp_j))
            l_jemp = (sp_j.mean(dim=-1).reshape(bsz, t_sub) * emp_fw).sum() / fw_sum * any_emp
        else:
            l_jemp = zero
    else:
        l_emp = zero
        l_jemp = zero

    # 6. Occlusion (L0 has_vp + L1c decoupled gamma_neg + L3 IA-BCE / VFL)
    if occ_logits is not None and occ_weight > 0.0:
        occ_sub_raw = (occ_logits[:, 1:, 0] if occ_logits.ndim == 3 else occ_logits[:, 1:]).float()
        occ_sub = torch.where(fw_occ > 0.0, occ_sub_raw, torch.zeros_like(occ_sub_raw))
        gn_occ = occ_focal_gamma if occ_focal_gamma_neg is None else occ_focal_gamma_neg
        iou_f = (tp.detach() / (tp.detach() + fp.detach() + fn.detach() + occ_iou_eps)).clamp(0.0, 1.0)
        po = torch.sigmoid(occ_sub)
        mode_l = occ_mode.strip().lower()
        if mode_l == "focal_bce":
            pw_t = torch.tensor(occ_pos_weight, dtype=torch.float32, device=dev)
            bce_o = F.binary_cross_entropy_with_logits(occ_sub, gt_vis, reduction="none", pos_weight=pw_t)
            g_eff = gt_vis * occ_focal_gamma + (1.0 - gt_vis) * gn_occ
            pt = po * gt_vis + (1.0 - po) * (1.0 - gt_vis)
            qt = (1.0 - pt).clamp(min=0.0)
            q_pow = torch.where(g_eff > 0.0, qt.clamp(min=1.0e-30).pow(g_eff), torch.ones_like(qt))
            occ_v = q_pow * bce_o
        elif mode_l == "ia_bce":
            po_d = po.detach()
            t_raw = torch.where(
                (po_d > 0.0) & (iou_f > 0.0),
                torch.exp(
                    occ_ia_alpha * torch.log(po_d.clamp(min=1.0e-30))
                    + (1.0 - occ_ia_alpha) * torch.log(iou_f.clamp(min=1.0e-30))
                ),
                iou_f if occ_ia_alpha <= 0.0 else (po_d if occ_ia_alpha >= 1.0 else torch.zeros_like(po_d)),
            )
            t_occ = t_raw.clamp(min=occ_ia_min, max=1.0).detach()
            v_pos = occ_pos_weight * F.binary_cross_entropy_with_logits(occ_sub, t_occ, reduction="none")
            v_neg = (torch.exp(-gn_occ * F.softplus(-occ_sub)) if gn_occ > 0.0 else 1.0) * F.softplus(occ_sub)
            occ_v = gt_vis * v_pos + (1.0 - gt_vis) * v_neg
        elif mode_l == "vfl":
            q_vfl = (occ_vfl_floor + (1.0 - occ_vfl_floor) * iou_f).clamp(min=occ_vfl_floor, max=1.0).detach()
            v_pos = occ_pos_weight * q_vfl * F.binary_cross_entropy_with_logits(occ_sub, q_vfl, reduction="none")
            v_neg = occ_vfl_alpha * (torch.exp(-gn_occ * F.softplus(-occ_sub)) if gn_occ > 0.0 else 1.0) * F.softplus(occ_sub)
            occ_v = gt_vis * v_pos + (1.0 - gt_vis) * v_neg
        else:
            raise ValueError(f"Unsupported occ_mode={occ_mode!r}")
        l_occ = (occ_v * fw_occ).sum() / fw_occ_sum * any_occ
    else:
        l_occ = zero

    total = (
        ohem_weight * l_ohem
        + lovasz_weight * l_lov
        + tversky_weight * l_tv
        + boundary_tversky_weight * l_bdtv
        + empty_max_logit_weight * l_emp
        + joint_empty_weight * l_jemp
        + occ_weight * l_occ
        + asl_focal_weight * l_asl
    )

    # Optional pass1_s4 & unc (for full-head parity verification)
    if pass1_mask_logits_s4 is not None and pass1_aux_weight > 0.0:
        p1_raw = (pass1_mask_logits_s4.unsqueeze(2) if pass1_mask_logits_s4.ndim == 4 else pass1_mask_logits_s4)[:, 1:].float()
        h4, w4 = int(p1_raw.shape[-2]), int(p1_raw.shape[-1])
        t_a = F.interpolate(y.reshape(n_frames, 1, h, w), size=(h4, w4), mode="area").reshape(bsz, t_sub, 1, h4, w4)
        if ign_full is not None:
            i_2d = ign_full[:, 1:].reshape(n_frames, 1, h, w)
            if h >= h4 and w >= w4 and h % h4 == 0 and w % w4 == 0:
                ign4 = F.max_pool2d(i_2d, kernel_size=(h // h4, w // w4), stride=(h // h4, w // w4)).reshape(bsz, t_sub, 1, h4, w4)
            else:
                ign4 = F.adaptive_max_pool2d(i_2d, output_size=(h4, w4)).reshape(bsz, t_sub, 1, h4, w4)
            pv4 = (1.0 - ign4) * vf_p.view(bsz, t_sub, 1, 1, 1)
            has_vp4 = (pv4.sum(dim=(2, 3, 4)) > 0.0).float() * vf_p
        else:
            pv4 = None
            has_vp4 = vf_p
        pix_act_4 = ((pv4 > 0.0) if pv4 is not None else (vf_p.view(bsz, t_sub, 1, 1, 1) > 0.0)).expand_as(p1_raw)
        p1 = torch.where(pix_act_4, p1_raw, torch.zeros_like(p1_raw))
        if occ_void_absent_guard:
            has_vp4 = torch.where(gt_vis > 0.5, has_vp4, has_no_void)
        fw4 = has_vp4 * sw.view(bsz, 1)
        vis_fw4 = fw4 * gt_vis * scale_w
        emp_fw4 = fw4 * (1.0 - gt_vis)
        fw4_s = fw4.sum().clamp(min=1.0)
        vis4_s = vis_fw4.sum().clamp(min=1.0)
        any_v4 = (fw4.sum() > 0.0).float()
        any_vis4 = (vis_fw4.sum() > 0.0).float()
        any_e4 = (emp_fw4.sum() > 0.0).float()
        l_p1 = zero
        if ohem_weight > 0.0:
            b4 = F.binary_cross_entropy_with_logits(p1, t_a, reduction="none", pos_weight=torch.tensor(ohem_pos_weight, device=dev))
            fb4 = b4.mean(dim=(2, 3, 4)) if pv4 is None else ((b4 * pv4).sum(dim=(2, 3, 4)) / pv4.sum(dim=(2, 3, 4)).clamp(min=1.0))
            l_p1 = l_p1 + ohem_weight * (((fb4 * vis_fw4).sum() / vis4_s * any_vis4) if ohem_visible_only else ((fb4 * fw4).sum() / fw4_s * any_v4))
        if asl_focal_weight > 0.0:
            p4 = torch.sigmoid(p1)
            q4 = torch.sigmoid(-p1)
            spn4 = F.softplus(-p1)
            spp4 = F.softplus(p1)
            lp4 = t_a * asl_alpha * (torch.exp(-asl_gamma_pos * spp4) if asl_gamma_pos > 0.0 else 1.0) * spn4
            if asl_margin_neg <= 0.0:
                ln4 = (1.0 - t_a) * (1.0 - asl_alpha) * (torch.exp(-asl_gamma_neg * spn4) if asl_gamma_neg > 0.0 else 1.0) * spp4
            else:
                mc4 = min(max(asl_margin_neg, 0.0), 1.0 - 1.0e-6)
                pmr4 = p4 - mc4
                act4 = pmr4 > 0.0
                pms4 = torch.where(act4, pmr4, torch.full_like(p4, 0.5))
                pmp4 = torch.where(act4, pms4.pow(asl_gamma_neg) if asl_gamma_neg > 0.0 else torch.ones_like(p4), torch.zeros_like(p4))
                nl4 = torch.where(pms4 < 0.5, -torch.log1p(-pms4), -torch.log((q4 + mc4).clamp(min=1.0e-30)))
                ln4 = torch.where(act4, (1.0 - t_a) * (1.0 - asl_alpha) * pmp4 * nl4, torch.zeros_like(p1))
            a4 = lp4 + ln4 + asl_poly1_eps * (t_a * q4 + (1.0 - t_a) * p4)
            fa4 = a4.mean(dim=(2, 3, 4)) if pv4 is None else ((a4 * pv4).sum(dim=(2, 3, 4)) / pv4.sum(dim=(2, 3, 4)).clamp(min=1.0))
            l_p1 = l_p1 + asl_focal_weight * (((fa4 * vis_fw4).sum() / vis4_s * any_vis4) if asl_visible_only else ((fa4 * fw4).sum() / fw4_s * any_v4))
        if tversky_weight > 0.0:
            p4 = torch.sigmoid(p1)
            if pv4 is None:
                tp4, fp4, fn4 = (p4 * t_a).sum((2, 3, 4)), (p4 * (1.0 - t_a)).sum((2, 3, 4)), ((1.0 - p4) * t_a).sum((2, 3, 4))
            else:
                tp4, fp4, fn4 = (p4 * pv4 * t_a * pv4).sum((2, 3, 4)), (p4 * pv4 * (1.0 - t_a)).sum((2, 3, 4)), ((1.0 - p4) * t_a * pv4).sum((2, 3, 4))
            tv4 = (tp4 + dice_eps) / (tp4 + tversky_alpha * fp4 + tversky_beta * fn4 + dice_eps)
            ftv4 = _ft_auto(1.0 - tv4, tversky_gamma)
            l_p1 = l_p1 + tversky_weight * ((ftv4 * vis_fw4).sum() / vis4_s * any_vis4)
        if empty_max_logit_weight > 0.0:
            hw4 = h4 * w4
            ke4 = min(
                max(1, _scaled_empty_topk(empty_topk_pixels, h4, w4, h, w, enabled=scale_aux_empty_topk)),
                hw4,
            )
            z4m = p1 if pv4 is None else p1.masked_fill(pv4 <= 0.5, -1.0e4)
            tz4 = z4m.reshape(n_frames, hw4) if ke4 >= hw4 else torch.topk(z4m.reshape(n_frames, hw4), k=ke4, dim=-1, largest=True, sorted=False).values
            sp4 = _ref_softcap_sp_val(tz4 + empty_max_logit_margin, tau_eff)
            l_p1 = l_p1 + empty_max_logit_weight * ((sp4.mean(dim=-1).reshape(bsz, t_sub) * emp_fw4).sum() / fw4_s * any_e4)
        total = total + pass1_aux_weight * l_p1
    else:
        l_p1 = zero

    if unc_logits is not None and pass1_mask_logits_s4 is not None and unc_weight > 0.0:
        ul_in = (unc_logits.unsqueeze(2) if unc_logits.ndim == 4 else unc_logits).float()
        p1_in_u = (pass1_mask_logits_s4.unsqueeze(2) if pass1_mask_logits_s4.ndim == 4 else pass1_mask_logits_s4).float()
        h_u, w_u = int(ul_in.shape[-2]), int(ul_in.shape[-1])
        vf_u = vf.view(bsz, t_len, 1, 1, 1) > 0.0
        if ign_full is not None:
            i_u2d = ign_full.reshape(bsz * t_len, 1, h, w)
            if h >= h_u and w >= w_u and h % h_u == 0 and w % w_u == 0:
                ign_u = F.max_pool2d(i_u2d, kernel_size=(h // h_u, w // w_u), stride=(h // h_u, w // w_u)).reshape(bsz, t_len, 1, h_u, w_u)
            else:
                ign_u = F.adaptive_max_pool2d(i_u2d, output_size=(h_u, w_u)).reshape(bsz, t_len, 1, h_u, w_u)
            act_u = (ign_u < 1.0) & vf_u
            act_t = (ign_full < 1.0) & vf_u
        else:
            act_u = vf_u.expand_as(ul_in)
            act_t = vf_u.expand_as(targets_in)
        ul_clean = torch.where(act_u, ul_in, torch.zeros_like(ul_in))
        p1_clean = torch.where(act_u, p1_in_u, torch.zeros_like(p1_in_u))
        t_clean = torch.where(act_t, targets_in, torch.zeros_like(targets_in))
        l_unc = compute_uncertainty_loss(
            ul_clean, p1_clean, t_clean,
            gt_vis=gt_vis, valid_frame_mask=vf_p, ignore_pixel_mask=ign_full, sample_weights=sw,
        )
        total = total + unc_weight * l_unc
    else:
        l_unc = zero

    if prompt_recon_weight > 0.0:
        z0_raw = logits_in[:, :1]
        y0_raw = targets_in[:, :1]
        vf0 = vf[:, :1]
        pv0 = None if ign_full is None else ((1.0 - ign_full[:, :1]) * vf0.view(bsz, 1, 1, 1, 1))
        pix_act_0 = ((pv0 > 0.0) if pv0 is not None else (vf0.view(bsz, 1, 1, 1, 1) > 0.0)).expand_as(z0_raw)
        z0 = torch.where(pix_act_0, z0_raw, torch.zeros_like(z0_raw))
        y0 = torch.where(pix_act_0, y0_raw, torch.zeros_like(y0_raw))
        has_vp0 = vf0 if pv0 is None else ((pv0.sum((2, 3, 4)) > 0.0).float() * vf0)
        fg0 = y0.sum((2, 3, 4)) if pv0 is None else (y0 * pv0).sum((2, 3, 4))
        vc0 = torch.full((bsz, 1), float(hw), dtype=torch.float32, device=dev) if pv0 is None else pv0.sum((2, 3, 4))
        gv0 = (fg0 > 0.5).float()
        sw0 = ((scale_area_ref / (fg0 / vc0.clamp(min=1.0)).clamp(min=scale_area_min)).pow(scale_area_beta).clamp(1.0, scale_area_max)) if scale_area_beta > 0.0 else torch.ones((bsz, 1), dtype=torch.float32, device=dev)
        fw0 = has_vp0 * sw.view(bsz, 1)
        vis0 = fw0 * gv0 * sw0
        emp0 = fw0 * (1.0 - gv0)
        fw0_s = fw0.sum().clamp(min=1.0)
        vis0_s = vis0.sum().clamp(min=1.0)
        any_v0 = (fw0.sum() > 0.0).float()
        any_vis0 = (vis0.sum() > 0.0).float()
        any_e0 = (emp0.sum() > 0.0).float()
        l_rec = zero
        if ohem_weight > 0.0:
            tb0 = torch.where(gv0.view(bsz, 1, 1, 1, 1) > 0.5, y0 * (1.0 - ohem_label_smoothing) + 0.5 * ohem_label_smoothing, y0) if ohem_label_smoothing > 0.0 else y0
            b0 = F.binary_cross_entropy_with_logits(z0, tb0, reduction="none", pos_weight=torch.tensor(ohem_pos_weight, device=dev))
            fb0 = b0.mean((2, 3, 4)) if pv0 is None else ((b0 * pv0).sum((2, 3, 4)) / pv0.sum((2, 3, 4)).clamp(min=1.0))
            l_rec = l_rec + ohem_weight * (((fb0 * vis0).sum() / vis0_s * any_vis0) if ohem_visible_only else ((fb0 * fw0).sum() / fw0_s * any_v0))
        if asl_focal_weight > 0.0:
            p0, q0 = torch.sigmoid(z0), torch.sigmoid(-z0)
            spn0, spp0 = F.softplus(-z0), F.softplus(z0)
            lp0 = y0 * asl_alpha * (torch.exp(-asl_gamma_pos * spp0) if asl_gamma_pos > 0.0 else 1.0) * spn0
            if asl_margin_neg <= 0.0:
                ln0 = (1.0 - y0) * (1.0 - asl_alpha) * (torch.exp(-asl_gamma_neg * spn0) if asl_gamma_neg > 0.0 else 1.0) * spp0
            else:
                mc0 = min(max(asl_margin_neg, 0.0), 1.0 - 1.0e-6)
                pmr0 = p0 - mc0
                act0 = pmr0 > 0.0
                pms0 = torch.where(act0, pmr0, torch.full_like(p0, 0.5))
                pmp0 = torch.where(act0, pms0.pow(asl_gamma_neg) if asl_gamma_neg > 0.0 else torch.ones_like(p0), torch.zeros_like(p0))
                nl0 = torch.where(pms0 < 0.5, -torch.log1p(-pms0), -torch.log((q0 + mc0).clamp(min=1.0e-30)))
                ln0 = torch.where(act0, (1.0 - y0) * (1.0 - asl_alpha) * pmp0 * nl0, torch.zeros_like(z0))
            a0 = lp0 + ln0 + asl_poly1_eps * (y0 * q0 + (1.0 - y0) * p0)
            fa0 = a0.mean((2, 3, 4)) if pv0 is None else ((a0 * pv0).sum((2, 3, 4)) / pv0.sum((2, 3, 4)).clamp(min=1.0))
            l_rec = l_rec + asl_focal_weight * (((fa0 * vis0).sum() / vis0_s * any_vis0) if asl_visible_only else ((fa0 * fw0).sum() / fw0_s * any_v0))
        if tversky_weight > 0.0:
            p0 = torch.sigmoid(z0)
            if pv0 is None:
                tp0, fp0, fn0 = (p0 * y0).sum((2, 3, 4)), (p0 * (1.0 - y0)).sum((2, 3, 4)), ((1.0 - p0) * y0).sum((2, 3, 4))
            else:
                tp0, fp0, fn0 = (p0 * pv0 * y0 * pv0).sum((2, 3, 4)), (p0 * pv0 * (1.0 - y0)).sum((2, 3, 4)), ((1.0 - p0) * y0 * pv0).sum((2, 3, 4))
            tv0 = (tp0 + dice_eps) / (tp0 + tversky_alpha * fp0 + tversky_beta * fn0 + dice_eps)
            ftv0 = _ft_auto(1.0 - tv0, tversky_gamma)
            l_rec = l_rec + tversky_weight * ((ftv0 * vis0).sum() / vis0_s * any_vis0)
        if empty_max_logit_weight > 0.0:
            ke0 = min(max(1, empty_topk_pixels), hw)
            z0m = z0 if pv0 is None else z0.masked_fill(pv0 <= 0.5, -1.0e4)
            tz0 = z0m.reshape(bsz, hw) if ke0 >= hw else torch.topk(z0m.reshape(bsz, hw), k=ke0, dim=-1, largest=True, sorted=False).values
            sp0 = _ref_softcap_sp_val(tz0 + empty_max_logit_margin, tau_eff)
            l_rec = l_rec + empty_max_logit_weight * ((sp0.mean(dim=-1).reshape(bsz, 1) * emp0).sum() / fw0_s * any_e0)
        total = total + prompt_recon_weight * l_rec
    else:
        l_rec = zero

    return total, {
        "loss_total": total,
        "loss_ohem_bce": l_ohem,
        "loss_asl_focal": l_asl,
        "loss_lovasz": l_lov,
        "loss_tversky": l_tv,
        "loss_bd_tversky": l_bdtv,
        "loss_empty": l_emp,
        "loss_joint_empty": l_jemp,
        "loss_occ": l_occ,
        "loss_pass1_s4": l_p1,
        "loss_unc": l_unc,
        "loss_recon": l_rec,
    }


__all__ = [
    "Gen20DLossConfig",
    "VOSLossQ4Gen20D",
    "clear_vos_q4_gen20d_caches",
    "make_vos_loss_q4_gen20d",
    "patch_vos_loss_q4_gen20d",
    "unpatch_vos_loss_q4_gen20d",
    "vos_loss_gen20d_pytorch_ref",
]
