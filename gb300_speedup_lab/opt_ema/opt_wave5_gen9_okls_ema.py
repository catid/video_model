"""Track 1 Wave 9 / Gen 9 (`G9-S3` Fine-Grained 8-Chunk Staggered OKLS Refresh + 1-Launch ZeRO-1 `HexaPowerEMASWA`).

Implements `b300_400m_scratch/docs/gen9_optimizer_schedule_and_swa_frontier.md` &
`gen9_scale_jitter_and_decoder_forensics.md` §3.2 #5 cleanly on live `1716a62` (`sm_103`,
PyTorch `2.15+cu132`, Triton `3.9.0`) with ZERO edits to `b300_400m_scratch/`:

1. **`G9-S3` 8-Chunk Fine-Grained Staggered OKLS Refresh (`patch_okls_g9_s3_staggered_refresh`):**
   - Upgrades `OKLSOptimizer` staggered refresh from live `n_chunks = min(4, count // 2)` (`2` factors
     = `~13.5 ms` burst every 6th step -> `+8.14 ms` overlap spill on `8x B300` `total_count=8`!)
     to **`n_chunks = min(max_chunks, total_count)` (`max_chunks=8` default -> `1` factor = `~6.7 ms`
     every 4th step at `refresh_freq=32`, killing `+8.14 ms` spill = `-1.1..-1.3 ms/step`,
     proved FP32-safe `eta_max = 2.342`, `cg_capture_count == 1`!)**, plus zero-staleness `(24, 8)` mode.
   - Composes seamlessly with `opt_wave4_okls_tma_syrk`, `opt_wave3_syrk_ns`, `PipelinedHybridOptimizer`,
     and native `OKLSOptimizer.steady_mono_graphs` (`cg_capture_count == 1` across ALL staggered refresh steps!).

2. **1-Launch ZeRO-1 Sharded `HexaPowerEMASWA` Triton 3.9 Engine (`HexaPowerEMASWA`, `build_gen9_hexa_ema_swa`):**
   - Fuses **1..6 active FP32 shadows simultaneously** (e.g., 3 Gen 9 narrow EDM2 Power-EMA sigmas
     `0.015 / 0.030 / 0.060` + 3 progress-triggered Late-Tail SWA tails `swa_95 / swa_90 / swa_85`,
     or `5%`-CD preset `0.015 / 0.025 / 0.045 + swa_97 / swa_95 / swa_92`) into **ONE single
     zero-spill Triton 3.9 launch** (`int64`-safe offsets, `SMEM == 0 B`, uniform scalar init-copy
     skip avoiding wasted shadow HBM reads on first SWA step, zero-overhead C-launcher fast path!).
   - **Lazy SWA allocation (`lazy_swa=True` default):** SWA shadows consume **`0 B` VRAM** and **`0` HBM**
     during the first `85-95%` of training, allocating lazily on the exact step `progress >= start_frac`!
   - **Zero-Cost Weight-Space Dual-Shadow Blend (`swap_in_blend` / `blend_eval_context`):** Fused 1-launch
     Triton kernel computing `theta_blend = (1 - alpha) * theta_a + alpha * theta_b` (e.g.,
     `0.5 * ema_0.030 + 0.5 * swa_95`) with ZeRO-1 `all_gather` reconstruction & bit-exact `0.0` restore!

3. **Exact Gen 9 Horizon-Law WD & Pre-Cooldown Contamination Planners:**
   - `compute_gen9_horizon_law_hparams(total_steps, wsd_decay_frac=0.35, stage4_640=False)` (`T in [6000, 9000]`)
   - `compute_g9_s3_stability_metrics(refresh_freq, n_chunks, total_factors=8, beta2=0.9482)`
   - `edm2_pre_cooldown_mass(sigma, cooldown_frac)` & `swa_pre_cooldown_mass(start_frac, cooldown_frac)`
"""

from __future__ import annotations

import contextlib
import math
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn

from second_opt.distributed import ShardingPlan
from second_opt.optimizers import CompositeMatrixOptimizer
from second_opt.optimizers.common import is_flat_contiguous, symmetrize_inplace_
from second_opt.optimizers.it_cancels import (
    batched_cholesky_inv_refresh,
    estimate_max_eigenvalue,
    materialize_poles,
)
from second_opt.optimizers.okls import OKLSOptimizer, _EventGuardedPinnedRing
from second_opt.vos.ema_clip import (
    edm2_sigma_to_gamma,
    parse_power_ema_sigmas,
    parse_swa_tail_fracs,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# =============================================================================
# 0. Triton Fast-Launcher, Hook Guard, & Kernel Audit Registry
# =============================================================================

_EMA_BLOCK: int = 2048
_COMPILED_KERNELS: dict[str, Any] = {}
_TRITON_CK_CACHE: dict[Any, tuple[Any, Any, Any]] = {}


def get_opt_wave5_compiled_kernels() -> dict[str, Any]:
    """Return captured Triton compiled kernels for programmatic SMEM & spill audits."""
    return dict(_COMPILED_KERNELS)


def _has_triton_hooks() -> bool:
    """True iff Triton runtime debug/interpret mode or any live launch enter/exit hook is installed."""
    if not _HAS_TRITON:
        return True
    rt = triton.knobs.runtime
    if rt.debug or getattr(rt, "interpret", False):
        return True
    eh = rt.launch_enter_hook
    if eh is not None and bool(getattr(eh, "calls", True)):
        return True
    xh = rt.launch_exit_hook
    if xh is not None and bool(getattr(xh, "calls", True)):
        return True
    return False


def _tensors_16b_aligned(runtime_args: tuple[Any, ...]) -> bool:
    for a in runtime_args:
        if isinstance(a, torch.Tensor) and (a.data_ptr() & 15) != 0:
            return False
    return True


def _fast_triton_launch(
    jit_fn: Any,
    ck_name: str,
    cache_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
) -> None:
    """Zero-binder Triton C-launcher fast path with live hook, alignment, and CUDAGraph safety."""
    can_fast = (not _has_triton_hooks()) and _tensors_16b_aligned(runtime_args)
    if can_fast:
        entry = _TRITON_CK_CACHE.get(cache_key)
        if entry is not None:
            run_fn, fn_handle, packed_meta = entry
            g0 = grid[0]
            g1 = grid[1] if len(grid) > 1 else 1
            g2 = grid[2] if len(grid) > 2 else 1
            run_fn(
                g0,
                g1,
                g2,
                torch.cuda.current_stream(device).cuda_stream,
                fn_handle,
                packed_meta,
                None,
                None,
                None,
                *runtime_args,
            )
            return
    ck = jit_fn[grid](*runtime_args, **constexpr_kwargs)
    if ck is not None:
        _COMPILED_KERNELS[ck_name] = ck
        if can_fast and cache_key not in _TRITON_CK_CACHE and not torch.cuda.is_current_stream_capturing():
            _TRITON_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata)


# =============================================================================
# 1. Gen 9 Presets, Horizon-Law WD Table, & G9-S3 Stability Math
# =============================================================================

GEN9_EMA_PRESETS: dict[str, dict[str, Any]] = {
    # 10% BF16 cooldown + --aug-cooldown-end-frac 0.90 (stationary final 10% BF16 tail!)
    "gen9_cd10": {
        "sigmas": (0.015, 0.030, 0.060),
        "swa_tail_fracs": (0.05, 0.10, 0.15),  # swa_95, swa_90, swa_85
        "update_every": 2,
        "swa_update_every": 1,
        "bf16_cooldown_frac": 0.10,
        "aug_cooldown_end_frac": 0.90,
        "recommended_blend": ("ema_0.030", "swa_95", 0.5),
    },
    # 5% BF16 cooldown (G9-K3) + --aug-cooldown-end-frac 0.95 (zero pre-BF16 contamination!)
    "gen9_cd5": {
        "sigmas": (0.015, 0.025, 0.045),
        "swa_tail_fracs": (0.03, 0.05, 0.08),  # swa_97, swa_95, swa_92
        "update_every": 2,
        "swa_update_every": 1,
        "bf16_cooldown_frac": 0.05,
        "aug_cooldown_end_frac": 0.95,
        "recommended_blend": ("ema_0.015", "swa_95", 0.5),
    },
    # Legacy Gen 8B defaults for clean 1:1 A/B comparison
    "gen8_legacy": {
        "sigmas": (0.025, 0.060, 0.105),
        "swa_tail_fracs": (0.05, 0.10, 0.15),  # swa_95, swa_90, swa_85
        "update_every": 4,
        "swa_update_every": 1,
        "bf16_cooldown_frac": 0.10,
        "aug_cooldown_end_frac": 1.00,
        "recommended_blend": ("ema_0.060", "swa_95", 0.5),
    },
}


def edm2_pre_cooldown_mass(sigma_rel: float, cooldown_frac: float) -> float:
    """Exact EDM2 cumulative pre-cooldown weight mass `M_pre = (1 - f_cd)^(gamma(sigma) + 1)`."""
    f_cd = float(cooldown_frac)
    if not (0.0 <= f_cd < 1.0):
        raise ValueError(f"cooldown_frac must lie in [0, 1), got {cooldown_frac}")
    gamma = edm2_sigma_to_gamma(float(sigma_rel))
    return float((1.0 - f_cd) ** (gamma + 1.0))


def swa_pre_cooldown_mass(start_frac: float, cooldown_frac: float) -> float:
    """Exact uniform Late-Tail SWA cumulative pre-cooldown weight mass on `[start_frac, 1.0]`."""
    sf = float(start_frac)
    f_cd = float(cooldown_frac)
    if not (0.0 <= sf < 1.0):
        raise ValueError(f"start_frac must lie in [0, 1), got {start_frac}")
    if not (0.0 <= f_cd < 1.0):
        raise ValueError(f"cooldown_frac must lie in [0, 1), got {cooldown_frac}")
    cd_start = 1.0 - f_cd
    if sf >= cd_start:
        return 0.0
    return float((cd_start - sf) / (1.0 - sf))


@dataclass(frozen=True)
class Gen9HorizonLawHParams:
    """Exact Gen 9 `6,500-8,500` step Horizon-Law optimizer hyperparameters (`gen9_optimizer_schedule_and_swa_frontier.md` §2.1)."""

    total_steps: int
    wsd_decay_frac: float
    stage4_640: bool
    lr: float
    mlp_lr: float
    aux_conv_lr: float
    aux_corr_lr_scale: float
    wd: float
    mlp_wd: float
    aux_conv_wd: float
    aux_lr: float
    embed_weight_decay: float
    refresh_freq: int
    n_chunks: int
    exact_cov_every: int
    staggered_refresh: bool
    use_tma_syrk: bool


def compute_gen9_horizon_law_hparams(
    total_steps: int,
    *,
    wsd_decay_frac: float = 0.35,
    stage4_640: bool = False,
    refresh_freq: int = 32,
    n_chunks: int = 8,
) -> Gen9HorizonLawHParams:
    """Compute exact Gen 9 Horizon-Law WDs & aux_lr for `T in [6000, 9000]` steps.

    - Preserves live invariants `Lambda*_OKLS = 0.355`, `Lambda*_MLP = 0.045`, `Lambda*_Conv = 0.030`.
    - Automatically locks `wsd_decay_frac = 0.30` when `stage4_640=True` so Stage-4 (`[85%->100%]`)
      retains `50%` peak LR at entry (`m(0.85) = 0.499`) instead of starving `640^2` boundary refinement!
    """
    T = int(total_steps)
    if T < 1000:
        raise ValueError(f"total_steps must be >= 1000 for Gen 9 Horizon-Law scaling, got {total_steps}")
    eff_wsd = 0.30 if stage4_640 else float(wsd_decay_frac)
    if abs(eff_wsd - 0.35) < 1e-6:
        wd = 31.36 / float(T)
        mlp_wd = 113.6 / float(T)
        aux_conv_wd = 79.5 / float(T)
    elif abs(eff_wsd - 0.30) < 1e-6:
        wd = 30.12 / float(T)
        mlp_wd = 109.1 / float(T)
        aux_conv_wd = 76.4 / float(T)
    else:
        # Exact continuous interpolation of E[m^2] for cosWSD(f_d) with 300-step warmup:
        # f_eff = 0.5 * ((1 - f_d) + 0.375 * f_d) = 0.5 * (1 - 0.625 * f_d)
        if not (0.05 <= eff_wsd <= 0.60):
            raise ValueError(f"wsd_decay_frac must lie in [0.05, 0.60], got {eff_wsd}")
        e_m2_ref = 0.7858  # cosWSD(0.30)
        e_m2_cur = (1.0 - eff_wsd) + 0.375 * eff_wsd - 0.0267 * (300.0 / float(T))
        ratio = e_m2_ref / max(e_m2_cur, 1e-6)
        wd = (30.12 * ratio) / float(T)
        mlp_wd = (109.1 * ratio) / float(T)
        aux_conv_wd = (76.4 * ratio) / float(T)

    # Smooth R10-decoupled aux_lr & embed_weight_decay schedule across T = 6500..8500
    t_clamped = min(8500.0, max(6500.0, float(T)))
    u = (t_clamped - 6500.0) / 2000.0
    aux_lr = round((1.10e-3 + (1.02e-3 - 1.10e-3) * u), 7)
    embed_wd = round(0.027 + (0.031 - 0.027) * u, 4)

    return Gen9HorizonLawHParams(
        total_steps=T,
        wsd_decay_frac=eff_wsd,
        stage4_640=bool(stage4_640),
        lr=0.030,
        mlp_lr=1.05e-3,
        aux_conv_lr=1.0e-3,
        aux_corr_lr_scale=1.5,
        wd=round(wd, 6),
        mlp_wd=round(mlp_wd, 6),
        aux_conv_wd=round(aux_conv_wd, 6),
        aux_lr=aux_lr,
        embed_weight_decay=embed_wd,
        refresh_freq=int(refresh_freq),
        n_chunks=int(n_chunks),
        exact_cov_every=1,
        staggered_refresh=True,
        use_tma_syrk=True,
    )


@dataclass(frozen=True)
class OKLSG9S3StabilityMetrics:
    """Exact numerical conditioning & overlap-burst metrics for staggered OKLS refresh."""

    refresh_freq: int
    n_chunks: int
    total_factors: int
    factors_per_refresh: int
    stag_period: int
    max_dt: int
    mean_dt: float
    beta2: float
    beta2_inv_max_dt: float
    gamma_max: float
    eta_max: float
    anchor_mass_frac: float
    new_cov_mass_frac: float
    is_fp32_safe: bool


def compute_g9_s3_stability_metrics(
    refresh_freq: int,
    n_chunks: int,
    *,
    total_factors: int = 8,
    beta2: float = 0.9482,
) -> OKLSG9S3StabilityMetrics:
    """Compute exact conditioning & cadence metrics (`gen9_optimizer_schedule_and_swa_frontier.md` §2.2)."""
    rf = int(refresh_freq)
    tf = max(1, int(total_factors))
    nc = max(1, min(int(n_chunks), tf))
    if rf < 1:
        raise ValueError(f"refresh_freq must be >= 1, got {refresh_freq}")
    stag_period = max(1, (rf + nc - 1) // nc)
    max_dt = stag_period * nc
    mean_dt = 0.5 * float(max_dt + 1)
    factors_per_refresh = (tf + nc - 1) // nc
    b2 = float(beta2)
    b2_inv = float(b2 ** (-max_dt))
    gamma_max = float((1.0 - b2) * b2_inv)
    eta_max = float(b2 ** (-0.5 * max_dt))
    anchor_mass = float(b2 ** max_dt)
    return OKLSG9S3StabilityMetrics(
        refresh_freq=rf,
        n_chunks=nc,
        total_factors=tf,
        factors_per_refresh=factors_per_refresh,
        stag_period=stag_period,
        max_dt=max_dt,
        mean_dt=mean_dt,
        beta2=b2,
        beta2_inv_max_dt=b2_inv,
        gamma_max=gamma_max,
        eta_max=eta_max,
        anchor_mass_frac=anchor_mass,
        new_cov_mass_frac=1.0 - anchor_mass,
        is_fp32_safe=(eta_max <= 10.0 and b2_inv <= 100.0),
    )


# =============================================================================
# 2. G9-S3 8-Chunk Fine-Grained Staggered OKLS Refresh Patcher (cg_capture==1!)
# =============================================================================


def _compute_stag_slices(total_count: int, max_chunks: int) -> list[slice]:
    """Partition `[0, total_count)` into `n_chunks = min(max_chunks, total_count)` non-empty slices."""
    tc = int(total_count)
    if tc <= 0:
        return []
    nc = max(1, min(int(max_chunks), tc))
    return [slice((i * tc) // nc, ((i + 1) * tc) // nc) for i in range(nc)]


def _invalidate_okls_cudagraphs(okls_opt: OKLSOptimizer) -> None:
    plans = getattr(okls_opt, "_group_plans", None)
    if not isinstance(plans, dict):
        return
    for plan in plans.values():
        if hasattr(plan, "steady_mono_graph"):
            plan.steady_mono_graph = None
        if hasattr(plan, "steady_mono_meta"):
            plan.steady_mono_meta = None
        if hasattr(plan, "steady_mono_graphs") and isinstance(plan.steady_mono_graphs, dict):
            plan.steady_mono_graphs.clear()
        if hasattr(plan, "steady_graphs"):
            plan.steady_graphs = None
        if hasattr(plan, "steady_graph_meta"):
            plan.steady_graph_meta = None
        if hasattr(plan, "steady_phase_graphs") and isinstance(plan.steady_phase_graphs, dict):
            plan.steady_phase_graphs.clear()


def _reconfigure_plan_g9_s3_(
    okls_opt: OKLSOptimizer,
    plan: Any,
    *,
    max_chunks: int,
) -> list[int]:
    """Update all `it_cancels` `_DimBucket` staggered slices in `plan` in-place to `min(max_chunks, count)`."""
    if getattr(okls_opt, "decomp_mode", None) != "it_cancels":
        return []
    chunk_counts: list[int] = []
    for db in getattr(plan, "dim_buckets", ()):
        tc = int(db.count)
        slices = _compute_stag_slices(tc, max_chunks)
        n_chunks = max(1, len(slices))
        db.stag_slices = slices
        db.stag_cursor = int(getattr(db, "stag_cursor", 0)) % n_chunks
        if not getattr(db, "dt_vec", None) or len(db.dt_vec) != tc:
            db.dt_vec = [int(getattr(db, "dt", 0))] * tc
        if getattr(db, "stag_scalars_buf", None) is None:
            db.stag_scalars_buf = torch.empty((3, tc), device=db.device, dtype=torch.float32)
        if getattr(db, "stag_ring", None) is None:
            db.stag_ring = _EventGuardedPinnedRing(3 * tc, torch.float32, db.device, ring_size=64)
        chunk_counts.append(n_chunks)
    return chunk_counts


def _discover_okls_optimizers(optimizer: Any) -> list[tuple[str, OKLSOptimizer]]:
    """Find every unique `OKLSOptimizer` inside any wrapper (`HybridOptimizer`, `CompositeMatrixOptimizer`, etc.)."""
    found: list[tuple[str, OKLSOptimizer]] = []
    seen_ids: set[int] = set()
    stack: list[tuple[str, Any]] = [("root", optimizer)]
    visited_objs: set[int] = set()
    while stack:
        path, cur = stack.pop()
        if cur is None:
            continue
        oid = id(cur)
        if oid in visited_objs:
            continue
        visited_objs.add(oid)
        if isinstance(cur, OKLSOptimizer):
            if oid not in seen_ids:
                seen_ids.add(oid)
                found.append((path, cur))
            continue
        for attr in (
            "matrix_opt",
            "attn_opt",
            "mlp_opt",
            "aux_opt",
            "aux_conv_opt",
            "pre_aux_conv_opt",
            "post_aux_conv_opt",
            "inner",
            "optimizer",
            "_optimizer",
        ):
            sub = getattr(cur, attr, None)
            if sub is not None:
                stack.append((f"{path}.{attr}", sub))
        if isinstance(cur, CompositeMatrixOptimizer):
            for idx, sub in enumerate(getattr(cur, "sub_optimizers", ())):
                stack.append((f"{path}.sub_optimizers[{idx}]", sub))
        else:
            for list_attr in ("optimizers", "sub_optimizers"):
                subs = getattr(cur, list_attr, None)
                if isinstance(subs, (list, tuple)):
                    for idx, sub in enumerate(subs):
                        stack.append((f"{path}.{list_attr}[{idx}]", sub))
    return found


@dataclass
class OKLSG9S3PatchReport:
    patched_count: int = 0
    patched_targets: list[str] = field(default_factory=list)
    max_chunks: int = 8
    refresh_freq: int = 32
    bucket_chunk_counts: list[int] = field(default_factory=list)
    stability_metrics: OKLSG9S3StabilityMetrics | None = None


def patch_okls_g9_s3_staggered_refresh(
    optimizer: Any,
    *,
    max_chunks: int = 8,
    refresh_freq: int | None = 32,
    split_pole_streams: bool = False,
    schur_min_block: int | None = None,
) -> OKLSG9S3PatchReport:
    """Apply Gen 9 `G9-S3` fine-grained 8-chunk staggered refresh to every `OKLSOptimizer` in `optimizer`.

    - Replaces live `okls.py:1400`'s `min(4, count // 2)` (`2` factors = `~13.5 ms` burst on 8x B300)
      with **`n_chunks = min(max_chunks, count)` (`1` factor = `~6.7 ms` burst -> `0.00 ms` overlap spill!)**.
    - Optional `split_pole_streams=True` (`gen9_okls_g9s3_and_comm_hook_spec.md` §2.2 #4) splits `M=1, q>=4`
      Cholesky pole refreshes across `plan.refresh_streams[:2]` (100% race-free per `it_cancels.py:2329`).
    - Optional `schur_min_block` override (e.g. `512` 2-level recursion vs `256` 3-level recursion for `r=2048`).
    - Works identically whether called BEFORE Step 0 (lazy `_get_or_build_plan` hook) OR mid-training
      (updates all existing `_group_plans` in-place), preserving **`cg_capture_count == 1`**!
    - Idempotent and fully reversible via `unpatch_okls_g9_s3_staggered_refresh(optimizer)`.
    - Composes cleanly in either call order with `enable_okls_tma_syrk_wave4` (`opt_wave4_okls_tma_syrk`)
      and `opt_wave3_syrk_ns`.
    """
    mc = int(max_chunks)
    if mc < 1:
        raise ValueError(f"max_chunks must be >= 1, got {max_chunks}")
    if refresh_freq is not None and int(refresh_freq) < 1:
        raise ValueError(f"refresh_freq must be >= 1, got {refresh_freq}")
    if schur_min_block is not None and int(schur_min_block) < 32:
        raise ValueError(f"schur_min_block must be >= 32, got {schur_min_block}")

    targets = _discover_okls_optimizers(optimizer)
    report = OKLSG9S3PatchReport(
        max_chunks=mc,
        refresh_freq=int(refresh_freq) if refresh_freq is not None else 0,
    )

    for path, okls_opt in targets:
        if getattr(okls_opt, "decomp_mode", None) != "it_cancels":
            continue
        if getattr(okls_opt, "_staggered_refresh", False):
            raise ValueError(
                f"{path} already has legacy M3 `_staggered_refresh=True` attached; "
                "use native `OKLSOptimizer(staggered_refresh=True)` with `patch_okls_g9_s3_staggered_refresh`!"
            )

        was_patched = bool(getattr(okls_opt, "_g9_s3_patched", False))
        prev_staggered = bool(okls_opt.staggered_refresh)
        if not was_patched:
            okls_opt._g9_s3_orig_state = {  # type: ignore[attr-defined]
                "staggered_refresh": prev_staggered,
                "refresh_freq": int(okls_opt.refresh_freq),
                "schur_min_block": int(getattr(okls_opt, "schur_min_block", 256)),
                "orig_get_or_build_plan": okls_opt._get_or_build_plan,
                "orig_refresh_slice": okls_opt._refresh_it_cancels_slice_,
            }

        okls_opt.staggered_refresh = True
        if refresh_freq is not None:
            okls_opt.refresh_freq = int(refresh_freq)
        if schur_min_block is not None:
            okls_opt.schur_min_block = int(schur_min_block)
        eff_rf = int(okls_opt.refresh_freq)
        okls_opt._g9_s3_max_chunks = mc  # type: ignore[attr-defined]
        okls_opt._g9_s3_split_pole_streams = bool(split_pole_streams)  # type: ignore[attr-defined]

        orig_get_plan = okls_opt._g9_s3_orig_state["orig_get_or_build_plan"]  # type: ignore[attr-defined]
        orig_refresh_slice = okls_opt._g9_s3_orig_state["orig_refresh_slice"]  # type: ignore[attr-defined]

        def _g9_s3_get_or_build_plan(
            self_opt: OKLSOptimizer,
            plan_key: int,
            group_indices: list[int],
            _orig=orig_get_plan,
        ) -> Any:
            plan = _orig(plan_key, group_indices)
            want_mc = int(getattr(self_opt, "_g9_s3_max_chunks", 8))
            if getattr(plan, "_g9_s3_chunks_applied", None) != want_mc:
                _reconfigure_plan_g9_s3_(self_opt, plan, max_chunks=want_mc)
                plan._g9_s3_chunks_applied = want_mc
            return plan

        @torch.no_grad()
        def _g9_s3_refresh_it_cancels_slice(
            self_opt: OKLSOptimizer,
            plan: Any,
            db: Any,
            sl: slice,
            eps: float,
            *,
            materialize_q: bool = True,
            _orig_slice=orig_refresh_slice,
        ) -> None:
            if not bool(getattr(self_opt, "_g9_s3_split_pole_streams", False)):
                _orig_slice(plan, db, sl, eps, materialize_q=materialize_q)
                return
            assert db.s0 is not None and db.s0_rsqrt is not None and db.degenerate_mask is not None
            S_sl = db.S[sl]
            M_sl = int(S_sl.shape[0])
            sigmas, weights, c0 = self_opt._get_poles(db.device)
            q_cnt = int(sigmas.shape[0])
            can_split = bool(
                M_sl == 1
                and q_cnt >= 4
                and plan.is_single_cuda_device
                and db.device.type == "cuda"
                and not torch.cuda.is_current_stream_capturing()
            )
            if not can_split:
                _orig_slice(plan, db, sl, eps, materialize_q=materialize_q)
                return

            plan.staggered_refresh_count += 1
            safe_eps = eps if eps > 0.0 else 1e-12
            P_sl = db.P[sl]
            P_bf16_sl = db.P_bf16[sl] if db.P_bf16 is not None else None
            Q_bf16_sl = db.Q_bf16[sl] if db.Q_bf16 is not None else None

            symmetrize_inplace_(S_sl)
            raw_s0 = estimate_max_eigenvalue(S_sl)
            s0 = raw_s0.clamp_min(max(safe_eps, 1e-12))
            db.s0[sl].copy_(s0)
            db.s0_rsqrt[sl].copy_(s0.rsqrt())
            s_norm = S_sl / s0[:, None, None]
            do_check_info = bool(db.has_degenerate_anchor or self_opt.pole_lmin < 1e-5)

            while len(plan.refresh_streams) < 2:
                plan.refresh_streams.append(torch.cuda.Stream(device=plan.device))
            mid = q_cnt // 2
            main_stream = torch.cuda.current_stream(device=plan.device)
            ev_start = torch.cuda.Event()
            ev_start.record(main_stream)
            done_events: list[torch.cuda.Event] = []
            for st, p_slice in zip(plan.refresh_streams[:2], (slice(0, mid), slice(mid, q_cnt))):
                st.wait_event(ev_start)
                s_norm.record_stream(st)
                with torch.cuda.stream(st):
                    batched_cholesky_inv_refresh(
                        s_norm,
                        shifts=sigmas[p_slice],
                        out=P_sl[:, p_slice],
                        out_bf16=P_bf16_sl[:, p_slice] if P_bf16_sl is not None else None,
                        already_sym=True,
                        min_block=self_opt.schur_min_block,
                        check_info=do_check_info,
                    )
                    ev = torch.cuda.Event()
                    ev.record(st)
                    done_events.append(ev)
            for ev in done_events:
                main_stream.wait_event(ev)

            if materialize_q and Q_bf16_sl is not None and P_bf16_sl is not None:
                materialize_poles(
                    P_sl,
                    weights,
                    c0,
                    use_bf16_bmm=True,
                    P_bf16=P_bf16_sl,
                    out_dtype=torch.bfloat16,
                    out=Q_bf16_sl,
                )
            start, stop, _ = sl.indices(db.count)
            for idx in range(start, stop):
                db.dt_vec[idx] = 0

        okls_opt._get_or_build_plan = types.MethodType(_g9_s3_get_or_build_plan, okls_opt)  # type: ignore[method-assign]
        okls_opt._refresh_it_cancels_slice_ = types.MethodType(_g9_s3_refresh_it_cancels_slice, okls_opt)  # type: ignore[method-assign]
        okls_opt._g9_s3_patched = True  # type: ignore[attr-defined]

        # Also update any already-built `_group_plans` in-place
        plans = getattr(okls_opt, "_group_plans", None)
        if isinstance(plans, dict) and plans:
            for plan in plans.values():
                report.bucket_chunk_counts.extend(_reconfigure_plan_g9_s3_(okls_opt, plan, max_chunks=mc))
                plan._g9_s3_chunks_applied = mc
            if not prev_staggered:
                # Only invalidate CUDAGraphs when transitioning staggered_refresh False -> True
                # (when already True, `db.stag_scalars_buf` address & graph_meta are 100% invariant!)
                _invalidate_okls_cudagraphs(okls_opt)

        report.patched_count += 1
        report.patched_targets.append(path)
        report.refresh_freq = eff_rf

    if report.patched_count > 0:
        sample_factors = 8
        for _, okls_opt in targets:
            plans = getattr(okls_opt, "_group_plans", None)
            if isinstance(plans, dict) and plans:
                for pl in plans.values():
                    if getattr(pl, "dim_buckets", None):
                        sample_factors = int(pl.dim_buckets[0].count)
                        break
        report.stability_metrics = compute_g9_s3_stability_metrics(
            report.refresh_freq,
            mc,
            total_factors=sample_factors,
        )
    return report


def unpatch_okls_g9_s3_staggered_refresh(optimizer: Any) -> int:
    """Cleanly restore all patched `OKLSOptimizer` instances to their exact pre-`G9-S3` state."""
    restored = 0
    for _, okls_opt in _discover_okls_optimizers(optimizer):
        if not getattr(okls_opt, "_g9_s3_patched", False):
            continue
        st = getattr(okls_opt, "_g9_s3_orig_state", None)
        if isinstance(st, dict):
            prev_stag = bool(st["staggered_refresh"])
            okls_opt.staggered_refresh = prev_stag
            okls_opt.refresh_freq = int(st["refresh_freq"])
            if "schur_min_block" in st:
                okls_opt.schur_min_block = int(st["schur_min_block"])
            okls_opt._get_or_build_plan = st["orig_get_or_build_plan"]  # type: ignore[method-assign]
            if "orig_refresh_slice" in st:
                okls_opt._refresh_it_cancels_slice_ = st["orig_refresh_slice"]  # type: ignore[method-assign]
            plans = getattr(okls_opt, "_group_plans", None)
            if isinstance(plans, dict) and plans:
                for plan in plans.values():
                    if hasattr(plan, "_g9_s3_chunks_applied"):
                        delattr(plan, "_g9_s3_chunks_applied")
                    for db in getattr(plan, "dim_buckets", ()):
                        if prev_stag:
                            tc = int(db.count)
                            n_orig = min(4, max(1, tc // 2)) if tc >= 2 else 1
                            db.stag_slices = [
                                slice((i * tc) // n_orig, ((i + 1) * tc) // n_orig)
                                for i in range(n_orig)
                            ]
                            db.stag_cursor = int(db.stag_cursor) % n_orig
                        else:
                            db.stag_slices = []
                            db.stag_cursor = 0
                            db.stag_scalars_buf = None
                            db.stag_ring = None
                if not prev_stag:
                    _invalidate_okls_cudagraphs(okls_opt)
        for attr in ("_g9_s3_patched", "_g9_s3_orig_state", "_g9_s3_max_chunks", "_g9_s3_split_pole_streams"):
            if hasattr(okls_opt, attr):
                delattr(okls_opt, attr)
        restored += 1
    return restored


# =============================================================================
# 3. 1-Launch Zero-Spill Multi-Shadow Triton 3.9 Kernels (1..6 Shadows + Blend)
# =============================================================================


if _HAS_TRITON:

    @triton.jit
    def _hexa1_ema_swa_kernel(
        P_ptrs_ptr,
        S0_ptrs_ptr,
        Sizes_ptr,
        BlkTIdx_ptr,
        BlkOff_ptr,
        w0,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        t_idx = tl.load(BlkTIdx_ptr + pid).to(tl.int64)
        start = tl.load(BlkOff_ptr + pid).to(tl.int64)
        n_el = tl.load(Sizes_ptr + t_idx)
        offs = start + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_el
        p_ptr = tl.load(P_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        s0_ptr = tl.load(S0_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        if w0 >= 1.0:
            tl.store(s0_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s0_ptr + offs, mask=mask, other=0.0)
            tl.store(s0_ptr + offs, s + w0 * (p - s), mask=mask)

    @triton.jit
    def _hexa2_ema_swa_kernel(
        P_ptrs_ptr,
        S0_ptrs_ptr,
        S1_ptrs_ptr,
        Sizes_ptr,
        BlkTIdx_ptr,
        BlkOff_ptr,
        w0,
        w1,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        t_idx = tl.load(BlkTIdx_ptr + pid).to(tl.int64)
        start = tl.load(BlkOff_ptr + pid).to(tl.int64)
        n_el = tl.load(Sizes_ptr + t_idx)
        offs = start + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_el
        p_ptr = tl.load(P_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        s0_ptr = tl.load(S0_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w0 >= 1.0:
            tl.store(s0_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s0_ptr + offs, mask=mask, other=0.0)
            tl.store(s0_ptr + offs, s + w0 * (p - s), mask=mask)
        s1_ptr = tl.load(S1_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w1 >= 1.0:
            tl.store(s1_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s1_ptr + offs, mask=mask, other=0.0)
            tl.store(s1_ptr + offs, s + w1 * (p - s), mask=mask)

    @triton.jit
    def _hexa3_ema_swa_kernel(
        P_ptrs_ptr,
        S0_ptrs_ptr,
        S1_ptrs_ptr,
        S2_ptrs_ptr,
        Sizes_ptr,
        BlkTIdx_ptr,
        BlkOff_ptr,
        w0,
        w1,
        w2,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        t_idx = tl.load(BlkTIdx_ptr + pid).to(tl.int64)
        start = tl.load(BlkOff_ptr + pid).to(tl.int64)
        n_el = tl.load(Sizes_ptr + t_idx)
        offs = start + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_el
        p_ptr = tl.load(P_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        s0_ptr = tl.load(S0_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w0 >= 1.0:
            tl.store(s0_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s0_ptr + offs, mask=mask, other=0.0)
            tl.store(s0_ptr + offs, s + w0 * (p - s), mask=mask)
        s1_ptr = tl.load(S1_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w1 >= 1.0:
            tl.store(s1_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s1_ptr + offs, mask=mask, other=0.0)
            tl.store(s1_ptr + offs, s + w1 * (p - s), mask=mask)
        s2_ptr = tl.load(S2_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w2 >= 1.0:
            tl.store(s2_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s2_ptr + offs, mask=mask, other=0.0)
            tl.store(s2_ptr + offs, s + w2 * (p - s), mask=mask)

    @triton.jit
    def _hexa4_ema_swa_kernel(
        P_ptrs_ptr,
        S0_ptrs_ptr,
        S1_ptrs_ptr,
        S2_ptrs_ptr,
        S3_ptrs_ptr,
        Sizes_ptr,
        BlkTIdx_ptr,
        BlkOff_ptr,
        w0,
        w1,
        w2,
        w3,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        t_idx = tl.load(BlkTIdx_ptr + pid).to(tl.int64)
        start = tl.load(BlkOff_ptr + pid).to(tl.int64)
        n_el = tl.load(Sizes_ptr + t_idx)
        offs = start + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_el
        p_ptr = tl.load(P_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        s0_ptr = tl.load(S0_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w0 >= 1.0:
            tl.store(s0_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s0_ptr + offs, mask=mask, other=0.0)
            tl.store(s0_ptr + offs, s + w0 * (p - s), mask=mask)
        s1_ptr = tl.load(S1_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w1 >= 1.0:
            tl.store(s1_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s1_ptr + offs, mask=mask, other=0.0)
            tl.store(s1_ptr + offs, s + w1 * (p - s), mask=mask)
        s2_ptr = tl.load(S2_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w2 >= 1.0:
            tl.store(s2_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s2_ptr + offs, mask=mask, other=0.0)
            tl.store(s2_ptr + offs, s + w2 * (p - s), mask=mask)
        s3_ptr = tl.load(S3_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w3 >= 1.0:
            tl.store(s3_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s3_ptr + offs, mask=mask, other=0.0)
            tl.store(s3_ptr + offs, s + w3 * (p - s), mask=mask)

    @triton.jit
    def _hexa5_ema_swa_kernel(
        P_ptrs_ptr,
        S0_ptrs_ptr,
        S1_ptrs_ptr,
        S2_ptrs_ptr,
        S3_ptrs_ptr,
        S4_ptrs_ptr,
        Sizes_ptr,
        BlkTIdx_ptr,
        BlkOff_ptr,
        w0,
        w1,
        w2,
        w3,
        w4,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        t_idx = tl.load(BlkTIdx_ptr + pid).to(tl.int64)
        start = tl.load(BlkOff_ptr + pid).to(tl.int64)
        n_el = tl.load(Sizes_ptr + t_idx)
        offs = start + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_el
        p_ptr = tl.load(P_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        s0_ptr = tl.load(S0_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w0 >= 1.0:
            tl.store(s0_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s0_ptr + offs, mask=mask, other=0.0)
            tl.store(s0_ptr + offs, s + w0 * (p - s), mask=mask)
        s1_ptr = tl.load(S1_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w1 >= 1.0:
            tl.store(s1_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s1_ptr + offs, mask=mask, other=0.0)
            tl.store(s1_ptr + offs, s + w1 * (p - s), mask=mask)
        s2_ptr = tl.load(S2_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w2 >= 1.0:
            tl.store(s2_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s2_ptr + offs, mask=mask, other=0.0)
            tl.store(s2_ptr + offs, s + w2 * (p - s), mask=mask)
        s3_ptr = tl.load(S3_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w3 >= 1.0:
            tl.store(s3_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s3_ptr + offs, mask=mask, other=0.0)
            tl.store(s3_ptr + offs, s + w3 * (p - s), mask=mask)
        s4_ptr = tl.load(S4_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w4 >= 1.0:
            tl.store(s4_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s4_ptr + offs, mask=mask, other=0.0)
            tl.store(s4_ptr + offs, s + w4 * (p - s), mask=mask)

    @triton.jit
    def _hexa6_ema_swa_kernel(
        P_ptrs_ptr,
        S0_ptrs_ptr,
        S1_ptrs_ptr,
        S2_ptrs_ptr,
        S3_ptrs_ptr,
        S4_ptrs_ptr,
        S5_ptrs_ptr,
        Sizes_ptr,
        BlkTIdx_ptr,
        BlkOff_ptr,
        w0,
        w1,
        w2,
        w3,
        w4,
        w5,
        BLOCK: tl.constexpr,
    ):
        """1-launch zero-spill 6-shadow kernel (3 EDM2 Power-EMA + 3 Late-Tail SWA, reading `p` ONCE)."""
        pid = tl.program_id(0).to(tl.int64)
        t_idx = tl.load(BlkTIdx_ptr + pid).to(tl.int64)
        start = tl.load(BlkOff_ptr + pid).to(tl.int64)
        n_el = tl.load(Sizes_ptr + t_idx)
        offs = start + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_el
        p_ptr = tl.load(P_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        s0_ptr = tl.load(S0_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w0 >= 1.0:
            tl.store(s0_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s0_ptr + offs, mask=mask, other=0.0)
            tl.store(s0_ptr + offs, s + w0 * (p - s), mask=mask)
        s1_ptr = tl.load(S1_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w1 >= 1.0:
            tl.store(s1_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s1_ptr + offs, mask=mask, other=0.0)
            tl.store(s1_ptr + offs, s + w1 * (p - s), mask=mask)
        s2_ptr = tl.load(S2_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w2 >= 1.0:
            tl.store(s2_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s2_ptr + offs, mask=mask, other=0.0)
            tl.store(s2_ptr + offs, s + w2 * (p - s), mask=mask)
        s3_ptr = tl.load(S3_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w3 >= 1.0:
            tl.store(s3_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s3_ptr + offs, mask=mask, other=0.0)
            tl.store(s3_ptr + offs, s + w3 * (p - s), mask=mask)
        s4_ptr = tl.load(S4_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w4 >= 1.0:
            tl.store(s4_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s4_ptr + offs, mask=mask, other=0.0)
            tl.store(s4_ptr + offs, s + w4 * (p - s), mask=mask)
        s5_ptr = tl.load(S5_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        if w5 >= 1.0:
            tl.store(s5_ptr + offs, p, mask=mask)
        else:
            s = tl.load(s5_ptr + offs, mask=mask, other=0.0)
            tl.store(s5_ptr + offs, s + w5 * (p - s), mask=mask)

    @triton.jit
    def _blend_two_shadows_batched_kernel(
        Dst_ptrs_ptr,
        Sa_ptrs_ptr,
        Sb_ptrs_ptr,
        Sizes_ptr,
        BlkTIdx_ptr,
        BlkOff_ptr,
        alpha,
        BLOCK: tl.constexpr,
    ):
        """1-launch zero-spill weight-space dual-shadow blend: `dst = (1 - alpha) * sa + alpha * sb`."""
        pid = tl.program_id(0).to(tl.int64)
        t_idx = tl.load(BlkTIdx_ptr + pid).to(tl.int64)
        start = tl.load(BlkOff_ptr + pid).to(tl.int64)
        n_el = tl.load(Sizes_ptr + t_idx)
        offs = start + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_el
        dst_ptr = tl.load(Dst_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        sa_ptr = tl.load(Sa_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        sb_ptr = tl.load(Sb_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
        sa = tl.load(sa_ptr + offs, mask=mask, other=0.0)
        sb = tl.load(sb_ptr + offs, mask=mask, other=0.0)
        tl.store(dst_ptr + offs, sa + alpha * (sb - sa), mask=mask)


_HEXA_KERNELS = (
    None,
    _hexa1_ema_swa_kernel if _HAS_TRITON else None,
    _hexa2_ema_swa_kernel if _HAS_TRITON else None,
    _hexa3_ema_swa_kernel if _HAS_TRITON else None,
    _hexa4_ema_swa_kernel if _HAS_TRITON else None,
    _hexa5_ema_swa_kernel if _HAS_TRITON else None,
    _hexa6_ema_swa_kernel if _HAS_TRITON else None,
)


def _swa_key_for_tail_frac(tail_frac: float, existing: set[str]) -> str:
    start_frac = 1.0 - float(tail_frac)
    pct = int(round(start_frac * 100.0))
    cand = f"swa_{pct}"
    if cand not in existing and abs(start_frac * 100.0 - pct) < 1e-3:
        return cand
    cand = f"swa_{start_frac:.3f}".rstrip("0").rstrip(".")
    while cand in existing:
        cand = cand + "_dup"
    return cand


def _build_flat_block_schedule(
    sizes: list[int],
    block: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build exact int64-safe flat block table `(sizes_dev, blk_tidx, blk_off, total_blocks)`."""
    blk_tidx: list[int] = []
    blk_off: list[int] = []
    for t_i, sz in enumerate(sizes):
        off = 0
        while off < sz:
            blk_tidx.append(t_i)
            blk_off.append(off)
            off += block
    total_blocks = len(blk_tidx)
    sizes_t = torch.tensor(sizes, device=device, dtype=torch.int64)
    tidx_t = torch.tensor(blk_tidx, device=device, dtype=torch.int32)
    off_t = torch.tensor(blk_off, device=device, dtype=torch.int64)
    return sizes_t, tidx_t, off_t, total_blocks


# =============================================================================
# 4. ZeRO-1 Sharded 1-Launch `HexaPowerEMASWA` (Lazy SWA + Weight-Space Blend)
# =============================================================================


class HexaPowerEMASWA:
    """Gen 9 ZeRO-1 sharded, 1-launch fused 3× EDM2 Power-EMA + 3× Late-Tail SWA tracker.

    Key Gen 9 capabilities:
      - Narrow EDM2 sigmas (`0.015, 0.030, 0.060` @ `10%` CD or `0.015, 0.025, 0.045` @ `5%` CD)
        with `update_every=2` exact cadence compensation `beta(t) = (1 - k/t)^(gamma + 1)`.
      - Lazy progress-triggered Late-Tail SWA slots (`swa_95, swa_90, swa_85` or `swa_97, swa_95, swa_92`):
        allocates **`0 B`** during the first `85-95%` of training, then fuses all `4..6` active shadows
        into **ONE single zero-spill Triton 3.9 launch** reading each live weight from HBM ONLY ONCE!
      - ZeRO-1 sharded shadow ownership (`sharding.owned_params` + replicated auxiliary params)
        with exact FP32 `all_gather` reconstruction on `swap_in` / `swap_in_blend` and bit-exact
        `0.0` live parameter restore on `swap_out()`.
      - Zero-cost weight-space dual-shadow blend (`swap_in_blend(key_a, key_b, alpha=0.5)` /
        `blend_eval_context(key_a, key_b, alpha=0.5)`) via 1-launch Triton `_blend_two_shadows_batched_kernel`!
    """

    def __init__(
        self,
        model: nn.Module,
        sigmas: Sequence[float] | str = (0.015, 0.030, 0.060),
        *,
        swa_tail_fracs: Sequence[float] | str | None = (0.05, 0.10, 0.15),
        swa_start_steps: dict[str, int] | None = None,
        update_every: int = 2,
        swa_update_every: int = 1,
        lazy_swa: bool = True,
        sharding: ShardingPlan | None = None,
        shard_ema: bool = True,
        all_gather_fn: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
        block_size: int = _EMA_BLOCK,
    ) -> None:
        if isinstance(sigmas, str):
            sigma_list = [float(s) for s in parse_power_ema_sigmas(sigmas)]
        else:
            sigma_list = [float(s) for s in sigmas if float(s) > 0.0]
        if isinstance(swa_tail_fracs, str) or swa_tail_fracs is None:
            tail_fracs = parse_swa_tail_fracs(swa_tail_fracs)
        else:
            tail_fracs = parse_swa_tail_fracs(list(swa_tail_fracs))

        self.model = model
        self.sigmas: list[float] = list(sigma_list)
        self.gammas: dict[float, float] = {s: edm2_sigma_to_gamma(s) for s in self.sigmas}
        self.update_every: int = max(1, int(update_every))
        self.swa_update_every: int = max(1, int(swa_update_every))
        self.lazy_swa: bool = bool(lazy_swa)
        self.block_size: int = int(block_size)
        self.sharding: ShardingPlan | None = sharding
        self._all_gather_fn = all_gather_fn

        # Build SWA slot metadata (`swa_95`, `swa_90`, `swa_85`, ...)
        self.swa_keys: list[str] = []
        self.swa_start_fracs: dict[str, float] = {}
        self.swa_start_steps: dict[str, int] = {}
        self.swa_counts: dict[str, int] = {}
        self._swa_started: dict[str, bool] = {}
        seen_keys: set[str] = set()
        for tf in tail_fracs:
            k = _swa_key_for_tail_frac(tf, seen_keys)
            seen_keys.add(k)
            self.swa_keys.append(k)
            self.swa_start_fracs[k] = 1.0 - float(tf)
            self.swa_counts[k] = 0
            self._swa_started[k] = False
        if swa_start_steps:
            for k, st in swa_start_steps.items():
                ks = str(k)
                if ks not in seen_keys:
                    seen_keys.add(ks)
                    self.swa_keys.append(ks)
                    self.swa_counts[ks] = 0
                    self._swa_started[ks] = False
                self.swa_start_steps[ks] = int(st)

        # Deduplicated model parameters (exact same order as PowerModelEMA)
        self._all_param_objs: list[nn.Parameter] = []
        seen_pids: set[int] = set()
        for p in model.parameters():
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid not in seen_pids:
                seen_pids.add(pid)
                self._all_param_objs.append(p)
        self._all_params: list[torch.Tensor] = [p.data for p in self._all_param_objs]

        # ZeRO-1 sharding ownership map
        self.is_sharded: bool = bool(
            shard_ema and sharding is not None and int(getattr(sharding, "world_size", 1)) > 1
        )
        self.shard_ema: bool = self.is_sharded
        if self.is_sharded:
            assert sharding is not None
            matrix_ids = {id(s.param) for s in sharding.all_specs}
            owned_ids = {id(p) for p in sharding.owned_params}
            self._local_indices: list[int] = [
                i
                for i, p in enumerate(self._all_param_objs)
                if (id(p) not in matrix_ids) or (id(p) in owned_ids)
            ]
            self._owned_matrix_set: set[int] = owned_ids
            self._matrix_param_set: set[int] = matrix_ids
        else:
            self._local_indices = list(range(len(self._all_param_objs)))
            self._owned_matrix_set = set()
            self._matrix_param_set = set()

        self._local_param_objs: list[nn.Parameter] = [self._all_param_objs[i] for i in self._local_indices]
        self._local_params: list[torch.Tensor] = [self._all_params[i] for i in self._local_indices]
        self._local_idx_by_pid: dict[int, int] = {
            id(p): li for li, p in enumerate(self._local_param_objs)
        }

        # Allocate FP32 shadows for EDM2 sigmas immediately; SWA shadows allocated lazily on start!
        self.shadows: dict[float, list[torch.Tensor]] = {
            s: [p.detach().clone().to(dtype=torch.float32) for p in self._local_params]
            for s in self.sigmas
        }
        self.swa_shadows: dict[str, list[torch.Tensor] | None] = {
            k: (
                None
                if self.lazy_swa
                else [p.detach().clone().to(dtype=torch.float32) for p in self._local_params]
            )
            for k in self.swa_keys
        }

        # Triton launch plan state
        self._triton_device: torch.device | None = None
        self._triton_indices: list[int] = []
        self._fallback_indices: list[int] = []
        self._p_ptrs_dev: torch.Tensor | None = None
        self._sizes_dev: torch.Tensor | None = None
        self._blk_tidx_dev: torch.Tensor | None = None
        self._blk_off_dev: torch.Tensor | None = None
        self._total_blocks: int = 0
        self._shadow_ptrs_dev: dict[int, torch.Tensor] = {}
        self._cached_local_ptrs: tuple[int, ...] | None = None
        self._cached_p_ptrs: tuple[int, ...] | None = None

        # Swap-in / swap-out backup storage
        self._backup: list[torch.Tensor] | None = None
        self._active_swap_key: Any = None
        self.total_updates: int = 0
        self.triton_launches: int = 0

        self._build_triton_plan()

    @property
    def is_active(self) -> bool:
        return bool(self.sigmas) or any(self.swa_counts[k] > 0 for k in self.swa_keys)

    def available_keys(self) -> list[str]:
        out = [f"ema_{s:.3f}" for s in self.sigmas]
        for k in self.swa_keys:
            if self.swa_counts[k] > 0 and self.swa_shadows[k] is not None:
                out.append(k)
        return out

    def shadow_memory_bytes(self) -> int:
        total = 0
        for sh in self.shadows.values():
            for t in sh:
                total += t.numel() * t.element_size()
        for sh in self.swa_shadows.values():
            if sh is not None:
                for t in sh:
                    total += t.numel() * t.element_size()
        return total

    def pre_cooldown_contamination_report(self, cooldown_frac: float = 0.10) -> dict[str, float]:
        rep: dict[str, float] = {}
        for s in self.sigmas:
            rep[f"ema_{s:.3f}"] = round(edm2_pre_cooldown_mass(s, cooldown_frac), 6)
        for k in self.swa_keys:
            if k in self.swa_start_fracs:
                rep[k] = round(swa_pre_cooldown_mass(self.swa_start_fracs[k], cooldown_frac), 6)
        return rep

    def _register_shadow_ptrs(self, sh: list[torch.Tensor]) -> None:
        if self._triton_device is None or not self._triton_indices:
            return
        self._shadow_ptrs_dev[id(sh)] = torch.tensor(
            [sh[i].data_ptr() for i in self._triton_indices],
            device=self._triton_device,
            dtype=torch.int64,
        )

    def _realign_shadows_to_local_strides(self) -> None:
        """Ensure every flat-contiguous shadow tensor matches its live parameter's exact memory layout (e.g. NHWC)."""
        all_sh_lists: list[list[torch.Tensor]] = list(self.shadows.values()) + [
            sh for sh in self.swa_shadows.values() if sh is not None
        ]
        for sh in all_sh_lists:
            for li, lp in enumerate(self._local_params):
                st = sh[li]
                want_stride = lp.stride() if is_flat_contiguous(lp) else None
                need_realign = (
                    st.shape != lp.shape
                    or st.device != lp.device
                    or (want_stride is not None and st.stride() != want_stride)
                )
                if need_realign:
                    if want_stride is not None:
                        new_t = torch.empty_strided(
                            lp.shape, want_stride, device=lp.device, dtype=torch.float32
                        )
                    else:
                        new_t = torch.empty(lp.shape, device=lp.device, dtype=torch.float32)
                    new_t.copy_(st.to(device=lp.device, dtype=torch.float32))
                    sh[li] = new_t

    def _build_triton_plan(self) -> None:
        self._triton_indices = []
        self._fallback_indices = []
        self._shadow_ptrs_dev.clear()
        self._triton_device = None
        self._p_ptrs_dev = None
        self._sizes_dev = None
        self._blk_tidx_dev = None
        self._blk_off_dev = None
        self._total_blocks = 0
        self._cached_p_ptrs = None

        self._realign_shadows_to_local_strides()

        first_cuda: torch.device | None = None
        for i, p in enumerate(self._local_params):
            if (
                _HAS_TRITON
                and p.is_cuda
                and p.dtype == torch.float32
                and p.numel() > 0
                and is_flat_contiguous(p)
            ):
                if first_cuda is None:
                    first_cuda = p.device
                if p.device == first_cuda:
                    self._triton_indices.append(i)
                else:
                    self._fallback_indices.append(i)
            else:
                self._fallback_indices.append(i)

        self._cached_local_ptrs = tuple(p.data_ptr() for p in self._local_param_objs)
        if first_cuda is None or not self._triton_indices:
            return

        self._triton_device = first_cuda
        sizes = [int(self._local_params[i].numel()) for i in self._triton_indices]
        p_ptrs = [int(self._local_params[i].data_ptr()) for i in self._triton_indices]
        self._sizes_dev, self._blk_tidx_dev, self._blk_off_dev, self._total_blocks = (
            _build_flat_block_schedule(sizes, self.block_size, first_cuda)
        )
        self._cached_p_ptrs = tuple(p_ptrs)
        self._p_ptrs_dev = torch.tensor(p_ptrs, device=first_cuda, dtype=torch.int64)

        for sh in self.shadows.values():
            self._register_shadow_ptrs(sh)
        for sh in self.swa_shadows.values():
            if sh is not None:
                self._register_shadow_ptrs(sh)

    def _refresh_plan_ptrs_if_needed(self) -> None:
        cached = self._cached_local_ptrs
        if cached is not None and len(cached) == len(self._local_param_objs):
            if all(p.data_ptr() == ptr for p, ptr in zip(self._local_param_objs, cached)):
                return
        cur_all = [p.data for p in self._all_param_objs]
        rebound = any(
            a.data_ptr() != b.data_ptr() or a.stride() != b.stride()
            for a, b in zip(cur_all, self._all_params)
        )
        if rebound:
            self._all_params = cur_all
            self._local_params = [self._all_params[i] for i in self._local_indices]
            self._build_triton_plan()
            return
        self._cached_local_ptrs = tuple(p.data_ptr() for p in self._local_param_objs)

    def _ensure_swa_allocated(self, key: str) -> list[torch.Tensor]:
        sh = self.swa_shadows[key]
        if sh is None:
            # Allocate empty FP32 shadow matching exact live tensor stride (preserves NHWC channels_last!)
            sh = [
                (
                    torch.empty_strided(p.shape, p.stride(), device=p.device, dtype=torch.float32)
                    if is_flat_contiguous(p)
                    else torch.empty(p.shape, device=p.device, dtype=torch.float32)
                )
                for p in self._local_params
            ]
            self.swa_shadows[key] = sh
            self._register_shadow_ptrs(sh)
        return sh

    def effective_decay(self, sigma: float, step: int) -> float:
        t = int(step)
        k = self.update_every
        if t <= k:
            return 0.0
        gamma = self.gammas[float(sigma)]
        return float((1.0 - float(k) / float(t)) ** (gamma + 1.0))

    def _launch_triton_shadows(self, active_pairs: list[tuple[list[torch.Tensor], float]]) -> None:
        assert (
            self._triton_device is not None
            and self._p_ptrs_dev is not None
            and self._sizes_dev is not None
            and self._blk_tidx_dev is not None
            and self._blk_off_dev is not None
        )
        grid = (self._total_blocks,)
        block = self.block_size
        dev = self._triton_device
        pos = 0
        total = len(active_pairs)
        while pos < total:
            rem = total - pos
            take = 6 if rem >= 6 else rem
            chunk = active_pairs[pos : pos + take]
            ptrs: list[torch.Tensor] = []
            ws: list[float] = []
            for sh, w in chunk:
                sid = id(sh)
                if sid not in self._shadow_ptrs_dev:
                    self._register_shadow_ptrs(sh)
                ptrs.append(self._shadow_ptrs_dev[sid])
                ws.append(float(w))
            kfn = _HEXA_KERNELS[take]
            assert kfn is not None
            r_args: tuple[Any, ...] = (
                self._p_ptrs_dev,
                *ptrs,
                self._sizes_dev,
                self._blk_tidx_dev,
                self._blk_off_dev,
                *ws,
            )
            _fast_triton_launch(
                kfn,
                f"hexa{take}_ema_swa_b{block}",
                ("hexa_ema_swa", take, block, dev.index),
                grid,
                r_args,
                {"BLOCK": block, "num_warps": 8},
                dev,
            )
            self.triton_launches += 1
            pos += take

    @torch.no_grad()
    def update(self, step: int, *, progress: float | None = None) -> bool:
        """Update due EDM2 sigmas and active Late-Tail SWA slots in ONE single fused Triton launch."""
        step_i = int(step)
        edm2_due = bool(self.sigmas) and ((step_i % self.update_every) == 0)

        due_swa: list[tuple[str, float]] = []
        for k in self.swa_keys:
            if not self._swa_started[k]:
                if k in self.swa_start_fracs and progress is not None:
                    if float(progress) >= self.swa_start_fracs[k]:
                        self._swa_started[k] = True
                if (not self._swa_started[k]) and (k in self.swa_start_steps):
                    if step_i >= self.swa_start_steps[k]:
                        self._swa_started[k] = True
            if self._swa_started[k]:
                if self.swa_counts[k] == 0 or (step_i % self.swa_update_every) == 0:
                    self.swa_counts[k] += 1
                    due_swa.append((k, 1.0 / float(self.swa_counts[k])))

        if not edm2_due and not due_swa:
            return False

        self._refresh_plan_ptrs_if_needed()

        active_pairs: list[tuple[list[torch.Tensor], float]] = []
        if edm2_due:
            for s in self.sigmas:
                w = 1.0 - self.effective_decay(s, step_i)
                active_pairs.append((self.shadows[s], w))
        for k, swa_w in due_swa:
            sh = self._ensure_swa_allocated(k)
            active_pairs.append((sh, swa_w))

        if self._triton_indices and self._total_blocks > 0:
            self._launch_triton_shadows(active_pairs)

        if self._fallback_indices:
            for sh, w in active_pairs:
                if w >= 1.0 - 1e-12:
                    for idx in self._fallback_indices:
                        sh[idx].copy_(self._local_params[idx].to(dtype=sh[idx].dtype))
                else:
                    for idx in self._fallback_indices:
                        sh[idx].lerp_(self._local_params[idx].to(dtype=sh[idx].dtype), w)

        self.total_updates += 1
        return True

    def _resolve_shadow_list(self, key: float | str) -> list[torch.Tensor]:
        if isinstance(key, (int, float)):
            sf = float(key)
            if sf in self.shadows:
                return self.shadows[sf]
            for s in self.sigmas:
                if abs(s - sf) < 1e-9:
                    return self.shadows[s]
            raise KeyError(f"Unknown EMA sigma={key!r}; available={self.sigmas}")
        ks = str(key).strip()
        if ks in self.swa_shadows:
            sh = self.swa_shadows[ks]
            if sh is None or self.swa_counts[ks] == 0:
                raise RuntimeError(f"SWA slot {ks!r} has not started yet (count={self.swa_counts[ks]})")
            return sh
        if ks.startswith("ema_"):
            return self._resolve_shadow_list(float(ks[4:]))
        try:
            return self._resolve_shadow_list(float(ks))
        except ValueError as exc:
            raise KeyError(f"Unknown shadow key={key!r}; available={self.available_keys()}") from exc

    def _invalidate_model_eval_caches(self) -> None:
        raw = self.model
        while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
            nxt = getattr(raw, "module", None)
            if not isinstance(nxt, nn.Module):
                nxt = getattr(raw, "_orig_mod", None)
            if not isinstance(nxt, nn.Module) or nxt is raw:
                break
            raw = nxt
        fn = getattr(raw, "invalidate_eval_filter_cache", None)
        if callable(fn):
            fn()

    def _reconstruct_sharded_matrices_(self) -> None:
        """All-gather FP32 owned matrix slices across ZeRO-1 ranks so all ranks share exact full weights."""
        if not self.is_sharded:
            return
        assert self.sharding is not None
        sh = self.sharding
        ws = int(sh.world_size)
        if ws <= 1:
            return
        max_elems = max((int(sh.rank_numel(r)) for r in range(ws)), default=0)
        if max_elems <= 0:
            return
        dev = self._all_params[0].device
        send_buf = torch.zeros(max_elems, device=dev, dtype=torch.float32)
        recv_buf = torch.empty(ws * max_elems, device=dev, dtype=torch.float32)

        off = 0
        for p in sh.owned_params:
            n = p.numel()
            send_buf[off : off + n].copy_(p.data.detach().reshape(-1).to(torch.float32))
            off += n

        if self._all_gather_fn is not None:
            self._all_gather_fn(recv_buf, send_buf)
        else:
            dist.all_gather_into_tensor(recv_buf, send_buf)

        # Unpack every rank's owned specs back into full FP32/native model parameters
        for r in range(ws):
            base = r * max_elems
            ro = 0
            for sp in sh.specs_by_rank[r]:
                n = sp.param.numel()
                src = recv_buf[base + ro : base + ro + n].view_as(sp.param.data)
                sp.param.data.copy_(src.to(dtype=sp.param.data.dtype))
                ro += n

    @torch.no_grad()
    def swap_in(self, key: float | str) -> None:
        """Swap shadow `key` (sigma, `'ema_0.015'`, or `'swa_95'`) into live model weights (with ZeRO-1 gather)."""
        if self._backup is not None:
            raise RuntimeError("HexaPowerEMASWA.swap_in called while already swapped in; call swap_out() first.")
        sh_list = self._resolve_shadow_list(key)
        self._refresh_plan_ptrs_if_needed()
        self._backup = [p.data.detach().clone() for p in self._all_param_objs]
        self._active_swap_key = key

        for lp, sh_t in zip(self._local_params, sh_list):
            lp.copy_(sh_t.to(dtype=lp.dtype))
        self._reconstruct_sharded_matrices_()
        self._invalidate_model_eval_caches()

    @torch.no_grad()
    def swap_in_blend(
        self,
        key_a: float | str,
        key_b: float | str,
        *,
        alpha: float = 0.5,
    ) -> None:
        """Zero-cost weight-space dual-shadow blend `theta = (1 - alpha) * theta_a + alpha * theta_b`.

        Implements `gen9_scale_jitter_and_decoder_forensics.md` §3.2 #5 (e.g., `0.5 * ema_0.030 + 0.5 * swa_95`)
        using ONE single zero-spill Triton launch + ZeRO-1 `all_gather` reconstruction!
        """
        if self._backup is not None:
            raise RuntimeError("HexaPowerEMASWA.swap_in_blend called while already swapped in; call swap_out() first.")
        a = float(alpha)
        if not (0.0 <= a <= 1.0):
            raise ValueError(f"blend alpha must lie in [0, 1], got {alpha}")
        sh_a = self._resolve_shadow_list(key_a)
        sh_b = self._resolve_shadow_list(key_b)
        self._refresh_plan_ptrs_if_needed()
        self._backup = [p.data.detach().clone() for p in self._all_param_objs]
        self._active_swap_key = ("blend", key_a, key_b, a)

        if self._triton_indices and self._total_blocks > 0:
            assert (
                self._triton_device is not None
                and self._p_ptrs_dev is not None
                and self._sizes_dev is not None
                and self._blk_tidx_dev is not None
                and self._blk_off_dev is not None
            )
            if id(sh_a) not in self._shadow_ptrs_dev:
                self._register_shadow_ptrs(sh_a)
            if id(sh_b) not in self._shadow_ptrs_dev:
                self._register_shadow_ptrs(sh_b)
            _fast_triton_launch(
                _blend_two_shadows_batched_kernel,
                f"blend_two_shadows_b{self.block_size}",
                ("blend_two_shadows", self.block_size, self._triton_device.index),
                (self._total_blocks,),
                (
                    self._p_ptrs_dev,
                    self._shadow_ptrs_dev[id(sh_a)],
                    self._shadow_ptrs_dev[id(sh_b)],
                    self._sizes_dev,
                    self._blk_tidx_dev,
                    self._blk_off_dev,
                    a,
                ),
                {"BLOCK": self.block_size, "num_warps": 8},
                self._triton_device,
            )
            self.triton_launches += 1

        if self._fallback_indices:
            for idx in self._fallback_indices:
                lp = self._local_params[idx]
                blended = sh_a[idx] + a * (sh_b[idx] - sh_a[idx])
                lp.copy_(blended.to(dtype=lp.dtype))

        self._reconstruct_sharded_matrices_()
        self._invalidate_model_eval_caches()

    @torch.no_grad()
    def swap_out(self) -> None:
        """Bit-exact restore (`0.0` max abs diff) of live training weights."""
        if self._backup is None:
            return
        for p, orig in zip(self._all_param_objs, self._backup):
            p.data.copy_(orig)
        self._backup = None
        self._active_swap_key = None
        self._invalidate_model_eval_caches()

    @contextlib.contextmanager
    def eval_context(self, key: float | str) -> Iterator[bool]:
        self.swap_in(key)
        try:
            yield True
        finally:
            self.swap_out()

    @contextlib.contextmanager
    def blend_eval_context(
        self,
        key_a: float | str,
        key_b: float | str,
        *,
        alpha: float = 0.5,
    ) -> Iterator[bool]:
        self.swap_in_blend(key_a, key_b, alpha=alpha)
        try:
            yield True
        finally:
            self.swap_out()

    def state_dict(self) -> dict[str, Any]:
        return {
            "sigmas": list(self.sigmas),
            "update_every": self.update_every,
            "swa_update_every": self.swa_update_every,
            "swa_keys": list(self.swa_keys),
            "swa_start_fracs": dict(self.swa_start_fracs),
            "swa_start_steps": dict(self.swa_start_steps),
            "swa_counts": dict(self.swa_counts),
            "swa_started": dict(self._swa_started),
            "is_sharded": self.is_sharded,
            "total_updates": self.total_updates,
            "shadows": {s: [t.detach().cpu() for t in sh] for s, sh in self.shadows.items()},
            "swa_shadows": {
                k: ([t.detach().cpu() for t in sh] if sh is not None else None)
                for k, sh in self.swa_shadows.items()
            },
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.total_updates = int(state.get("total_updates", 0))
        for s, saved in state.get("shadows", {}).items():
            sf = float(s)
            if sf in self.shadows and len(saved) == len(self.shadows[sf]):
                for dst, src in zip(self.shadows[sf], saved):
                    dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        for k, cnt in state.get("swa_counts", {}).items():
            if k in self.swa_counts:
                self.swa_counts[k] = int(cnt)
        for k, st in state.get("swa_started", {}).items():
            if k in self._swa_started:
                self._swa_started[k] = bool(st)
        for k, saved in state.get("swa_shadows", {}).items():
            if k not in self.swa_shadows:
                continue
            if saved is None:
                old_sh = self.swa_shadows[k]
                if old_sh is not None:
                    self._shadow_ptrs_dev.pop(id(old_sh), None)
                self.swa_shadows[k] = None
            else:
                sh = self._ensure_swa_allocated(k)
                for dst, src in zip(sh, saved):
                    dst.copy_(src.to(device=dst.device, dtype=dst.dtype))


def build_gen9_hexa_ema_swa(
    model: nn.Module,
    *,
    preset: str = "gen9_cd10",
    sharding: ShardingPlan | None = None,
    shard_ema: bool = True,
    update_every: int | None = None,
    lazy_swa: bool = True,
    all_gather_fn: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
) -> HexaPowerEMASWA:
    """1-call factory building a Gen 9 `HexaPowerEMASWA` from `GEN9_EMA_PRESETS`."""
    if preset not in GEN9_EMA_PRESETS:
        raise ValueError(f"Unknown Gen 9 EMA preset={preset!r}. Expected one of {sorted(GEN9_EMA_PRESETS)}")
    cfg = GEN9_EMA_PRESETS[preset]
    return HexaPowerEMASWA(
        model,
        sigmas=cfg["sigmas"],
        swa_tail_fracs=cfg["swa_tail_fracs"],
        update_every=int(cfg["update_every"] if update_every is None else update_every),
        swa_update_every=int(cfg["swa_update_every"]),
        lazy_swa=lazy_swa,
        sharding=sharding,
        shard_ema=shard_ema,
        all_gather_fn=all_gather_fn,
    )


# =============================================================================
# 5. GB300 Pilot Benchmark Harness (`G9-S3` Burst/Amortized + `HexaPowerEMASWA`)
# =============================================================================


def benchmark_opt_wave5_gen9_pilot(
    *,
    n_matrices_8gpu_rank: int = 4,
    dim: int = 2048,
    n_steps: int = 36,
) -> dict[str, Any]:
    """Benchmark `G9-S3` `(24,4)` vs `(24,8)` vs `(32,8)` Cholesky burst & `HexaPowerEMASWA` on GB300."""
    import statistics

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for benchmark_opt_wave5_gen9_pilot")
    dev = torch.device("cuda")
    torch.manual_seed(42)

    results: dict[str, Any] = {}

    # 1. OKLS G9-S3 8-GPU Rank Shard Benchmark (4 x 2048x2048 = 8 L/R factors/rank)
    for label, rf, mc in (
        ("live_gen8b_rf24_c4", 24, 4),
        ("g9_s3_zero_stale_rf24_c8", 24, 8),
        ("g9_s3_target_rf32_c8", 32, 8),
    ):
        params = [
            nn.Parameter(torch.randn(dim, dim, device=dev, dtype=torch.float32) * 0.02)
            for _ in range(n_matrices_8gpu_rank)
        ]
        opt = OKLSOptimizer(
            params,
            lr=0.03,
            weight_decay=0.0042,
            decomp_mode="it_cancels",
            refresh_freq=rf,
            staggered_refresh=True,
            exact_cov_tracking=True,
            exact_cov_every=1,
            use_tma_syrk=True,
            use_cudagraph=True,
            profile_timings=False,
        )
        if mc != 4:
            patch_okls_g9_s3_staggered_refresh(opt, max_chunks=mc, refresh_freq=rf)

        # Warm up step 0 + 2 steady warmup steps (triggers single steady_mono_graph capture!)
        step_times_ms: list[float] = []
        for s in range(n_steps + 3):
            for p in params:
                p.grad = torch.randn_like(p) * 0.01
            torch.cuda.synchronize(dev)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            opt.step()
            ev1.record()
            torch.cuda.synchronize(dev)
            if s >= 3:
                step_times_ms.append(float(ev0.elapsed_time(ev1)))

        plan = next(iter(opt._group_plans.values()))
        results[label] = {
            "refresh_freq": rf,
            "max_chunks": mc,
            "actual_chunks": len(plan.dim_buckets[0].stag_slices),
            "cg_captures": int(plan.steady_mono_capture_count),
            "cg_graph_entries": int(len(plan.steady_mono_graphs)),
            "staggered_refreshes": int(plan.staggered_refresh_count),
            "median_ms": round(statistics.median(step_times_ms), 3),
            "mean_ms": round(statistics.mean(step_times_ms), 3),
            "max_burst_ms": round(max(step_times_ms), 3),
            "p90_ms": round(sorted(step_times_ms)[int(0.9 * (len(step_times_ms) - 1))], 3),
        }
        del opt, params
        torch.cuda.empty_cache()

    # 2. HexaPowerEMASWA 1-Launch Triton Benchmark (~50M sharded 8-GPU rank payload!)
    mock_model = nn.Sequential(
        *[nn.Linear(2048, 2048, bias=False) for _ in range(12)],
        nn.Conv2d(128, 128, 3, padding=1),
        nn.GroupNorm(16, 128),
    ).to(dev)
    ema = build_gen9_hexa_ema_swa(mock_model, preset="gen9_cd10", lazy_swa=True)
    # Warm 3-shadow (pre-85%) and 6-shadow (post-95%) kernels
    ema.update(2, progress=0.50)
    ema.update(4, progress=0.50)
    torch.cuda.synchronize(dev)

    def _time_ema(fn: Callable[[], Any], n_it: int = 20) -> float:
        for _ in range(4):
            fn()
        torch.cuda.synchronize(dev)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n_it):
            fn()
        e.record()
        torch.cuda.synchronize(dev)
        return round(float(s.elapsed_time(e)) / float(n_it), 4)

    ms_3sh = _time_ema(lambda: ema.update(100, progress=0.50))
    # Activate all 3 SWA slots (6 active shadows in 1 launch!)
    ema.update(200, progress=0.96)
    ms_6sh = _time_ema(lambda: ema.update(202, progress=0.96))
    ms_blend = _time_ema(lambda: (ema.swap_in_blend("ema_0.030", "swa_95", alpha=0.5), ema.swap_out()))

    # Baseline 6x sequential _foreach_lerp_ for apples-to-apples comparison
    ps = [p.data for p in mock_model.parameters()]
    shs = [[p.detach().clone() for p in ps] for _ in range(6)]

    def _run_foreach_6() -> None:
        for sh in shs:
            torch._foreach_lerp_(sh, ps, 0.05)

    ms_foreach_6 = _time_ema(_run_foreach_6)

    results["hexa_ema_swa_50m"] = {
        "n_params_m": round(sum(p.numel() for p in ps) / 1e6, 2),
        "triton_3_shadow_ms": ms_3sh,
        "triton_6_shadow_ms": ms_6sh,
        "foreach_6_shadow_ms": ms_foreach_6,
        "speedup_6sh_vs_foreach": round(ms_foreach_6 / max(ms_6sh, 1e-6), 3),
        "blend_swap_inout_ms": ms_blend,
        "shadow_mem_mib_6sh": round(ema.shadow_memory_bytes() / (1024.0 ** 2), 1),
    }

    del mock_model, ema, ps, shs
    torch.cuda.empty_cache()
    return results


def benchmark_g9_s3_pole_split_microbench(
    *,
    dim: int = 2048,
    q_poles: int = 6,
    warmup: int = 3,
    iters: int = 12,
) -> dict[str, Any]:
    """Exact §6.3 10-second 1-GPU microbench: `schur_min_block in {256, 512}` x `split_pole_streams in {False, True}`
    on a single `G9-S3` staggered factor (`M=1, q=6, r=2048`)!"""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for benchmark_g9_s3_pole_split_microbench")
    import statistics

    dev = torch.device("cuda")
    torch.manual_seed(42)
    a = torch.randn(1, dim, dim, device=dev, dtype=torch.float32) * 0.02
    s_spd = (a @ a.transpose(-1, -2)) + 0.1 * torch.eye(dim, device=dev, dtype=torch.float32).unsqueeze(0)

    out: dict[str, Any] = {"dim": dim, "q_poles": q_poles}
    ref_p: torch.Tensor | None = None
    ref_q: torch.Tensor | None = None

    for min_blk in (256, 512):
        for split in (False, True):
            p_dummy = [nn.Parameter(torch.randn(dim, dim, device=dev, dtype=torch.float32) * 0.02)]
            opt = OKLSOptimizer(
                p_dummy,
                lr=0.03,
                decomp_mode="it_cancels",
                q_poles=q_poles,
                refresh_freq=32,
                staggered_refresh=True,
                exact_cov_tracking=True,
                schur_min_block=min_blk,
                use_cudagraph=False,
                profile_timings=False,
            )
            patch_okls_g9_s3_staggered_refresh(
                opt,
                max_chunks=8,
                refresh_freq=32,
                split_pole_streams=split,
                schur_min_block=min_blk,
            )
            # Trigger Step 0 plan creation
            p_dummy[0].grad = torch.randn_like(p_dummy[0]) * 0.01
            opt.step()
            plan = next(iter(opt._group_plans.values()))
            db = plan.dim_buckets[0]
            db.S[0:1].copy_(s_spd)
            sl0 = slice(0, 1)

            for _ in range(warmup):
                opt._refresh_it_cancels_slice_(plan, db, sl0, 1e-8, materialize_q=True)
            torch.cuda.synchronize(dev)

            times_ms: list[float] = []
            for _ in range(iters):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                opt._refresh_it_cancels_slice_(plan, db, sl0, 1e-8, materialize_q=True)
                ev1.record()
                torch.cuda.synchronize(dev)
                times_ms.append(float(ev0.elapsed_time(ev1)))

            key = f"blk{min_blk}_split{int(split)}"
            entry: dict[str, Any] = {
                "schur_min_block": min_blk,
                "split_pole_streams": split,
                "median_ms": round(statistics.median(times_ms), 3),
                "mean_ms": round(statistics.mean(times_ms), 3),
                "min_ms": round(min(times_ms), 3),
            }
            if ref_p is None:
                ref_p = db.P[0:1].detach().clone()
                ref_q = db.Q_bf16[0:1].detach().clone() if db.Q_bf16 is not None else None
                entry["max_abs_diff_P_vs_ref"] = 0.0
                entry["max_abs_diff_Q_vs_ref"] = 0.0
            else:
                entry["max_abs_diff_P_vs_ref"] = round(float((db.P[0:1] - ref_p).abs().max().item()), 8)
                entry["max_abs_diff_Q_vs_ref"] = (
                    round(float((db.Q_bf16[0:1].float() - ref_q.float()).abs().max().item()), 8)
                    if (db.Q_bf16 is not None and ref_q is not None)
                    else 0.0
                )
            out[key] = entry
            del opt, p_dummy
            torch.cuda.empty_cache()

    return out


__all__ = [
    "GEN9_EMA_PRESETS",
    "Gen9HorizonLawHParams",
    "HexaPowerEMASWA",
    "OKLSG9S3PatchReport",
    "OKLSG9S3StabilityMetrics",
    "benchmark_g9_s3_pole_split_microbench",
    "benchmark_opt_wave5_gen9_pilot",
    "build_gen9_hexa_ema_swa",
    "compute_g9_s3_stability_metrics",
    "compute_gen9_horizon_law_hparams",
    "edm2_pre_cooldown_mass",
    "get_opt_wave5_compiled_kernels",
    "patch_okls_g9_s3_staggered_refresh",
    "swa_pre_cooldown_mass",
    "unpatch_okls_g9_s3_staggered_refresh",
]
