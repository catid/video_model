"""Batched Per-Expert `NorMuon` & Zero-Confound MoE VOS Optimizer Partitioning (`#829` / `#831`).

Solves two P0 challenges for `554M–1.02B+` video MoE training on GB300 / 8x B300:
  1. **`#831` `[P0]` Optimizer Routing Trap (`SPEC_VIDEO_MOE.md §7.3`):**
     Upstream `partition_vos_model()` only inspects `isinstance(blk.mlp, VOSMLP)`, causing 3D
     stacked expert banks (`experts.w1`, `experts.w2`) AND GMoE 3D `router_w` to fall through
     into `aux_decay` / `embedding_params` (AdamW, wrong LR/WD), while `partition_generic_model()`
     creates a router-optimizer confound (LatentMoE 2D `router` -> NorMuon vs GMoE 3D `router_w`
     -> AdamW). `partition_moe_vos_model()` cleanly routes:
       - 3D `.experts.` tensors -> `expert_bank_params` (`BatchedExpertNorMuon` or `ExpertAdamW`)
       - ALL `.router` / `router_w` tensors (2D & 3D) -> `moe_router_params` (ONE identical AdamW group!)
       - 2D dense MoE projections (`proj`, `merge`, `down`, `up`, `shared.{w1,w2,fc1,fc2}`) ->
         `matrix_params` (dense `NorMuon` `mlp_lr` / `mlp_wd`)
       - 1D norms & biases (`inner_norm.weight`, `latent_norm.weight`, biases) -> `norm_params` (`wd=0`)
     and hard-asserts `100%` param coverage + `0` `.mlp.` names in `embedding_params`.
  2. **`#827` Optimizer Scaling (`SPEC_VIDEO_MOE.md §4.6 & §6`):**
     `BatchedExpertNorMuon` runs exact per-expert Newton-Schulz (`Polar Express` / `AOL` / `Jordan`)
     + per-expert `NorMuon` variance normalization strictly along dim 0 of stacked `[E, m, n]` 3D
     expert banks (NEVER flattening across experts!):
       - Memory-chunked NS workspace (`chunk_size=512` -> `<= 128 MiB` scratch even at `1.02B` / `14,336` experts!).
       - Optional BF16 momentum (`momentum_dtype=torch.bfloat16`) cuts expert optimizer state by `1.88 GiB`
         at `554M` / `3.76 GiB` at `1.02B` (`469.8M * 2B = 0.94 GB` vs `AdamW`'s `3.76 GB` m+v!).
       - Fused 0-spill Triton kernels on CUDA (`SMEM <= 48 KiB`), static-buffer `CUDAGraph` capture
         with pinned-ring dynamic `(lr, wd_factor, inv_bc2)` upload, and exact `clip_scale_ptr` ZClip fusion.
       - Dead-expert (`grad == 0`) exact zero-update guard + optional high-MaxVio load-aware damping.
       - Native ZeRO-1 expert-dimension sharding (`E % world_size == 0` -> exact `1.0000x` balance on 8x B300).
"""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import torch
import torch.nn as nn

from second_opt.distributed import ShardingPlan
from second_opt.model import MatrixParamSpec
from second_opt.optimizers.common import (
    _EventGuardedPinnedRing,
    _safe_scale_tensor,
)
from second_opt.optimizers.it_cancels import no_tf32
from second_opt.optimizers.muon import (
    _apply_step0_ns_precond_,
    _normalize_ns_precond,
    muon_scale_factor,
    resolve_ns_coefficients,
)
from second_opt.vos.models import (
    RMSNorm,
    RMSNorm2D,
    VOSMLP,
    VOSParameterPartition,
    partition_vos_model,
    unwrap_vos_model,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only / no-triton fallback
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# =============================================================================
# 1. Zero-Confound MoE VOS Parameter Partitioner (`#831` Fix)
# =============================================================================


@dataclass(frozen=True)
class ExpertBankSpec:
    """Descriptor for one 3D stacked expert weight tensor `[E, m, n]`."""

    name: str
    param: nn.Parameter
    layer_idx: int
    role: str
    num_experts: int
    m: int
    n: int


@dataclass
class MoEVOSParameterPartition:
    """Full parameter partition extending `VOSParameterPartition` with explicit MoE routes.

    Invariants enforced at construction:
      - `100%` exact parameter coverage (zero missing, zero duplicates across all lists).
      - `0` `.mlp.` parameters in `base_partition.embedding_params` (`#831` invariant).
      - `0` `.router` parameters in `base_partition.matrix_params` (zero router confound).
      - `100%` of `expert_bank_params` are 3D `[E, m, n]` tensors (never flattened to 2D).
    """

    base_partition: VOSParameterPartition
    expert_bank_params: list[ExpertBankSpec] = field(default_factory=list)
    moe_router_params: list[tuple[str, nn.Parameter]] = field(default_factory=list)
    moe_dense_matrix_names: list[str] = field(default_factory=list)
    moe_norm_names: list[str] = field(default_factory=list)

    @property
    def matrix_params(self) -> list[MatrixParamSpec]:
        return self.base_partition.matrix_params

    @property
    def embedding_params(self) -> list[tuple[str, nn.Parameter]]:
        return self.base_partition.embedding_params

    @property
    def norm_params(self) -> list[tuple[str, nn.Parameter]]:
        return self.base_partition.norm_params

    def summary(self) -> dict[str, Any]:
        return {
            "matrix_count": len(self.matrix_params),
            "matrix_numel": sum(s.param.numel() for s in self.matrix_params),
            "expert_bank_count": len(self.expert_bank_params),
            "expert_bank_numel": sum(s.param.numel() for s in self.expert_bank_params),
            "moe_router_count": len(self.moe_router_params),
            "moe_router_numel": sum(p.numel() for _, p in self.moe_router_params),
            "moe_dense_matrix_count": len(self.moe_dense_matrix_names),
            "moe_norm_count": len(self.moe_norm_names),
            "embedding_count": len(self.embedding_params),
            "embedding_numel": sum(p.numel() for _, p in self.embedding_params),
            "norm_count": len(self.norm_params),
            "norm_numel": sum(p.numel() for _, p in self.norm_params),
        }


def _is_moe_router_param(clean_name: str, local_name: str) -> bool:
    """Return True if a parameter belongs to an MoE router or scalar shared gate."""
    low = clean_name.lower()
    loc = local_name.lower()
    if loc in ("router_w", "router_weight", "router"):
        return True
    segs = low.split(".")
    return any(s in ("router", "router_w", "shared_gate") for s in segs)


def _is_moe_expert_bank_param(clean_name: str, param: nn.Parameter) -> bool:
    """Return True iff `param` is a 3D stacked expert bank `[E, m, n]` under `.experts.`."""
    if param.ndim != 3:
        return False
    segs = clean_name.lower().split(".")
    return "experts" in segs


def _clean_param_name(raw_name: str) -> str:
    return ".".join(seg for seg in raw_name.split(".") if seg != "_orig_mod")


def _is_trunk_block_mlp_leak(clean_name: str) -> bool:
    """Return True iff `clean_name` is a trunk block FFN/MoE param (`blocks.<i>.mlp.*`) or expert/router."""
    low = clean_name.lower()
    segs = low.split(".")
    if "experts" in segs or "router" in segs or "router_w" in segs:
        return True
    # Match `blocks.<idx>.mlp.*` (excludes aux `adj_corr_in.mlp.*` / `adj_corr_mid.mlp.*` convs!)
    for idx in range(len(segs) - 2):
        if segs[idx] == "blocks" and segs[idx + 1].isdigit() and segs[idx + 2] == "mlp":
            return True
    return False


def partition_moe_vos_model(
    model: nn.Module,
    *,
    min_matrix_dim: int = 16,
) -> MoEVOSParameterPartition:
    """Partition a `CorrGDN2` / `VOS` model with MoE FFNs in `blocks[1..L-1].mlp` cleanly.

    Wraps `second_opt.vos.models.partition_vos_model(model)` with zero modifications to
    `b300_400m_scratch/`, extracting MoE block parameters into exact, unconfounded groups:
      1. 3D `.experts.` tensors -> `expert_bank_params` (`BatchedExpertNorMuon` / `ExpertAdamW`)
      2. ALL routers (2D `router.weight` & 3D `router_w`, plus scalar `shared_gate`) -> `moe_router_params`
      3. 2D dense MoE weights (`proj`, `merge`, `down`, `up`, `shared.{w1,w2,fc1,fc2}`) -> `matrix_params`
      4. 1D MoE norms & biases (`inner_norm.weight`, `latent_norm.weight`, `.bias`) -> `norm_params`
    """
    vos = unwrap_vos_model(model)
    base = partition_vos_model(vos)

    # Identify MoE MLP modules (any block whose `.mlp` is NOT a dense `VOSMLP`).
    moe_param_meta: dict[int, tuple[int, str, str, nn.Module, nn.Parameter]] = {}
    iter_blocks_fn = getattr(vos, "iter_matrix_blocks", None)
    if callable(iter_blocks_fn):
        blocks_iter = iter_blocks_fn()
    elif hasattr(vos, "blocks"):
        blocks_iter = [(i, f"blocks.{i}", getattr(b, "_orig_mod", b)) for i, b in enumerate(vos.blocks)]
    else:
        blocks_iter = []

    for layer_idx, prefix, blk in blocks_iter:
        mlp = getattr(blk, "mlp", None)
        mlp = getattr(mlp, "_orig_mod", mlp)
        if mlp is None or isinstance(mlp, VOSMLP):
            continue
        owner_map: dict[int, tuple[str, nn.Module]] = {}
        for _mn, sub in mlp.named_modules():
            orig_sub = getattr(sub, "_orig_mod", sub)
            for loc_n, p in orig_sub.named_parameters(recurse=False):
                if id(p) not in owner_map:
                    owner_map[id(p)] = (loc_n, orig_sub)
        for raw_n, p in mlp.named_parameters():
            clean_sub = _clean_param_name(raw_n)
            full_name = f"{prefix}.mlp.{clean_sub}"
            loc_n, owner = owner_map.get(id(p), (clean_sub.split(".")[-1], mlp))
            moe_param_meta[id(p)] = (int(layer_idx), full_name, loc_n, owner, p)

    # Fast path for dense V0 (no MoE blocks installed).
    if not moe_param_meta:
        emb_mlp_leaks = [nm for nm, _ in base.embedding_params if _is_trunk_block_mlp_leak(nm)]
        if emb_mlp_leaks:
            raise AssertionError(
                f"Dense model has unexpected trunk block .mlp. params in embedding_params: {emb_mlp_leaks}"
            )
        return MoEVOSParameterPartition(base_partition=base)

    moe_ids = set(moe_param_meta.keys())
    norm_types = (
        RMSNorm,
        RMSNorm2D,
        nn.LayerNorm,
        nn.GroupNorm,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
    )
    if hasattr(nn, "RMSNorm"):
        norm_types = norm_types + (nn.RMSNorm,)

    # Strip all MoE block params from base lists so we can re-classify them cleanly with 0 duplicates.
    new_matrix_params = [s for s in base.matrix_params if id(s.param) not in moe_ids]
    new_aux_siren = [(nm, p) for nm, p in base.vos_aux_groups.get("aux_siren_pos", []) if id(p) not in moe_ids]
    new_aux_no_wd = [(nm, p) for nm, p in base.vos_aux_groups.get("aux_no_wd", []) if id(p) not in moe_ids]
    new_aux_film = [(nm, p) for nm, p in base.vos_aux_groups.get("aux_film_wd", []) if id(p) not in moe_ids]
    new_aux_decay = [(nm, p) for nm, p in base.vos_aux_groups.get("aux_decay", []) if id(p) not in moe_ids]

    expert_bank_params: list[ExpertBankSpec] = []
    moe_router_params: list[tuple[str, nn.Parameter]] = []
    moe_dense_matrix_names: list[str] = []
    moe_norm_names: list[str] = []

    for pid, (layer_idx, full_name, loc_n, owner, p) in moe_param_meta.items():
        is_bias = loc_n == "bias" or full_name.endswith(".bias")

        # 1. 3D stacked expert banks -> dedicated BatchedExpertNorMuon / ExpertAdamW route
        if _is_moe_expert_bank_param(full_name, p):
            role = loc_n
            expert_bank_params.append(
                ExpertBankSpec(
                    name=full_name,
                    param=p,
                    layer_idx=layer_idx,
                    role=role,
                    num_experts=int(p.shape[0]),
                    m=int(p.shape[1]),
                    n=int(p.shape[2]),
                )
            )
            continue

        # 2. ALL routers (2D LatentMoE/FG router.weight & 3D GMoE router_w) -> ONE shared AdamW group!
        #    Keep 1D router/gate biases in norm_params (no WD).
        if _is_moe_router_param(full_name, loc_n):
            if is_bias or p.ndim <= 1:
                p._no_weight_decay = True  # type: ignore[attr-defined]
                new_aux_no_wd.append((full_name, p))
                moe_norm_names.append(full_name)
            else:
                moe_router_params.append((full_name, p))
            continue

        # 3. 1D norms / biases / embeddings / no-WD scalars -> norm_params (wd=0)
        if (
            is_bias
            or p.ndim <= 1
            or isinstance(owner, norm_types)
            or isinstance(owner, nn.Embedding)
            or bool(getattr(p, "_no_weight_decay", False))
        ):
            p._no_weight_decay = True  # type: ignore[attr-defined]
            new_aux_no_wd.append((full_name, p))
            moe_norm_names.append(full_name)
            continue

        # 4. 2D dense MoE linear projections & shared expert weights -> matrix_params (NorMuon `mlp_lr`!)
        if p.ndim == 2 and (
            isinstance(owner, nn.Linear) or min(int(p.shape[0]), int(p.shape[1])) >= int(min_matrix_dim)
        ):
            parts = full_name.split(".")
            role = parts[-2] if len(parts) >= 2 else parts[-1]
            mod_ref = owner if isinstance(owner, nn.Linear) else None
            new_matrix_params.append(
                MatrixParamSpec(
                    name=full_name,
                    param=p,
                    layer_idx=layer_idx,
                    role=role,
                    module=mod_ref,
                )
            )
            moe_dense_matrix_names.append(full_name)
            continue

        # 5. Any remaining non-matrix MoE parameter (e.g. non-2D auxiliary tensor) -> aux_decay (never router confound!)
        new_aux_decay.append((full_name, p))

    new_embedding = new_aux_film + new_aux_decay
    new_norm = new_aux_siren + new_aux_no_wd
    updated_base = VOSParameterPartition(
        matrix_params=new_matrix_params,
        embedding_params=new_embedding,
        norm_params=new_norm,
        vos_aux_groups={
            "aux_siren_pos": new_aux_siren,
            "aux_no_wd": new_aux_no_wd,
            "aux_film_wd": new_aux_film,
            "aux_decay": new_aux_decay,
        },
    )

    # Hard verification of all `#831` & coverage invariants!
    all_groups_ids: list[int] = (
        [id(s.param) for s in updated_base.matrix_params]
        + [id(s.param) for s in expert_bank_params]
        + [id(p) for _, p in moe_router_params]
        + [id(p) for _, p in updated_base.embedding_params]
        + [id(p) for _, p in updated_base.norm_params]
    )
    if len(all_groups_ids) != len(set(all_groups_ids)):
        raise AssertionError("partition_moe_vos_model produced duplicate parameter assignments!")
    expected_ids = {id(p) for p in vos.parameters()}
    if set(all_groups_ids) != expected_ids:
        raise AssertionError(
            f"partition_moe_vos_model coverage mismatch: "
            f"missing={len(expected_ids - set(all_groups_ids))}, "
            f"extra={len(set(all_groups_ids) - expected_ids)}"
        )

    # `#831` mandatory check #1: ZERO trunk `blocks.<i>.mlp.*` / `.experts.` / `.router` params in `embedding_params`!
    emb_mlp_leaks = [nm for nm, _ in updated_base.embedding_params if _is_trunk_block_mlp_leak(nm)]
    if emb_mlp_leaks:
        raise AssertionError(
            f"[#831 P0] Found trunk block .mlp./experts/router params leaked into embedding_params: {emb_mlp_leaks}"
        )

    # `#831` mandatory check #2: ZERO router params in `matrix_params`!
    router_mat_leaks = [s.name for s in updated_base.matrix_params if ".router" in s.name.lower()]
    if router_mat_leaks:
        raise AssertionError(
            f"[#831 P0] Found router params leaked into matrix_params (NorMuon): {router_mat_leaks}"
        )

    # `#831` mandatory check #3: ALL expert bank params stay 3D `[E, m, n]`!
    bad_experts = [s.name for s in expert_bank_params if s.param.ndim != 3]
    if bad_experts:
        raise AssertionError(f"[#831 P0] Non-3D expert bank params: {bad_experts}")

    return MoEVOSParameterPartition(
        base_partition=updated_base,
        expert_bank_params=expert_bank_params,
        moe_router_params=moe_router_params,
        moe_dense_matrix_names=moe_dense_matrix_names,
        moe_norm_names=moe_norm_names,
    )


# =============================================================================
# 2. Fused 0-Spill Triton Kernels for `BatchedExpertNorMuon`
# =============================================================================

_COMPILED_EXPERT_NORMUON_KERNELS: dict[str, Any] = {}


def get_expert_normuon_compiled_kernels() -> dict[str, Any]:
    """Return compiled Triton kernels registered by `BatchedExpertNorMuon` (Wave-1 & Wave-2) for HW audits."""
    out = dict(_COMPILED_EXPERT_NORMUON_KERNELS)
    try:
        from gb300_frontier_archs.moe_video.expert_normuon_wave2 import get_wave2_compiled_kernels

        out.update(get_wave2_compiled_kernels())
    except Exception:
        pass
    return out


if _HAS_TRITON:

    @triton.jit
    def _expert_mom_normsq_kernel(
        G_ptr,          # (E_chunk, MN) FP32 or BF16 contiguous grad slice
        M_ptr,          # (E_chunk, MN) FP32 or BF16 contiguous momentum slice
        U_ptr,          # (E_chunk, MN) FP32 scratch (written iff NESTEROV or M_BF16)
        NormSq_ptr,     # (E_chunk,) FP64 exact deterministic ||U_e||_F^2 output
        ClipScale_ptr,  # (1,) FP32 static clip scale (read iff HAS_CLIP_SCALE)
        MN,
        momentum,
        nesterov_alpha,
        NESTEROV: tl.constexpr,
        HAS_CLIP_SCALE: tl.constexpr,
        M_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Pass 1a (1 CTA/expert, zero atomics, bitwise deterministic): momentum + Nesterov + FP64 ||U_e||_F^2."""
        pid_e = tl.program_id(0).to(tl.int64)
        base = pid_e * tl.full((), MN, tl.int64)
        cs = tl.load(ClipScale_ptr).to(tl.float32) if HAS_CLIP_SCALE else 1.0
        # #1392 [P1] #4b: Always pack exact `2^-4` prescaled FP64 `u64` into `U_ptr` so Pass 1b normalizes
        # the exact unclamped update used for `nsq` even when `NESTEROV=False, M_BF16=False`!
        USE_U: tl.constexpr = True
        BF16_MAX: tl.constexpr = 3.3895313892515355e38
        FP32_MAX: tl.constexpr = 3.4028234663852886e38
        mom64 = tl.full((), momentum, tl.float64)
        na64 = tl.full((), nesterov_alpha, tl.float64)
        acc = tl.zeros((BLOCK,), dtype=tl.float64)
        for off0 in range(0, MN, BLOCK):
            offs = off0 + tl.arange(0, BLOCK)
            mask = offs < MN
            o64 = base + offs.to(tl.int64)
            g = tl.load(G_ptr + o64, mask=mask, other=0.0).to(tl.float32)
            if HAS_CLIP_SCALE:
                g = tl.where(cs == 0.0, 0.0, g * cs)
            m = tl.load(M_ptr + o64, mask=mask, other=0.0).to(tl.float32)
            g64 = g.to(tl.float64)
            m_new64 = mom64 * m.to(tl.float64) + g64
            m_fin = (m_new64 - m_new64) == 0.0
            if M_BF16:
                m_st = tl.where(m_fin, tl.minimum(tl.maximum(m_new64, -BF16_MAX), BF16_MAX), m_new64)
                tl.store(M_ptr + o64, m_st.to(tl.float32).to(tl.bfloat16), mask=mask)
            else:
                m_st = tl.where(m_fin, tl.minimum(tl.maximum(m_new64, -FP32_MAX), FP32_MAX), m_new64)
                tl.store(M_ptr + o64, m_st.to(tl.float32), mask=mask)
            if NESTEROV:
                u64 = na64 * g64 + mom64 * m_new64
            else:
                u64 = m_new64
            if USE_U:
                # #1359 [P1] #2: Exact power-of-2 prescale `2^-4` keeps up to `16 * FLT_MAX` finite in FP32!
                tl.store(U_ptr + o64, (u64 * 0.0625).to(tl.float32), mask=mask)
            acc += tl.where(mask, u64 * u64, 0.0)
        tl.store(NormSq_ptr + pid_e, tl.sum(acc, axis=0))

    @triton.jit
    def _expert_norm_pack_contig_kernel(
        U_ptr,          # (E_chunk, MN) FP32 or BF16
        X0_ptr,         # (E_chunk, MN) BF16 or FP32 NS input
        NormSq_ptr,     # (E_chunk,) FP64 ||U_e||_F^2
        MN,
        safety_factor,
        eps,
        OUT_BF16: tl.constexpr,
        BLOCK: tl.constexpr,
        U_PRESCALED: tl.constexpr = False,
    ):
        """Pass 1b (m <= n): normalize per-expert U_e into X0_e (strictly 0 if ||U_e|| == 0)."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_e = tl.program_id(1).to(tl.int64)
        offs = pid_b * BLOCK + tl.arange(0, BLOCK)
        mask = offs < MN
        nsq = tl.load(NormSq_ptr + pid_e).to(tl.float64)
        norm = tl.sqrt(tl.maximum(nsq, 0.0))
        sf64 = tl.full((), safety_factor, tl.float64)
        eps64 = tl.full((), eps, tl.float64)
        inv_s64 = tl.where(nsq > 0.0, 1.0 / (norm * sf64 + eps64), 0.0)
        inv_s_eff64 = inv_s64 * 16.0 if U_PRESCALED else inv_s64
        base = pid_e * MN
        u = tl.load(U_ptr + base + offs, mask=mask, other=0.0).to(tl.float64)
        out = (u * inv_s_eff64).to(tl.float32)
        if OUT_BF16:
            tl.store(X0_ptr + base + offs, out.to(tl.bfloat16), mask=mask)
        else:
            tl.store(X0_ptr + base + offs, out, mask=mask)

    @triton.jit
    def _expert_norm_pack_trans_kernel(
        U_ptr,          # (E_chunk, m, n) FP32 or BF16
        X0_ptr,         # (E_chunk, n, m) BF16 or FP32 NS input (transposed)
        NormSq_ptr,     # (E_chunk,) FP64 ||U_e||_F^2
        m,
        n,
        mn,
        safety_factor,
        eps,
        OUT_BF16: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        U_PRESCALED: tl.constexpr = False,
    ):
        """Pass 1b (m > n): normalize + transpose per-expert U_e into canonical (n, m) X0_e."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_e = tl.program_id(2).to(tl.int64)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (rm[:, None] < m) & (rn[None, :] < n)

        nsq = tl.load(NormSq_ptr + pid_e).to(tl.float64)
        norm = tl.sqrt(tl.maximum(nsq, 0.0))
        sf64 = tl.full((), safety_factor, tl.float64)
        eps64 = tl.full((), eps, tl.float64)
        inv_s64 = tl.where(nsq > 0.0, 1.0 / (norm * sf64 + eps64), 0.0)
        inv_s_eff64 = inv_s64 * 16.0 if U_PRESCALED else inv_s64

        base = pid_e * mn
        u_tile = tl.load(
            U_ptr + base + rm[:, None].to(tl.int64) * n + rn[None, :].to(tl.int64),
            mask=mask,
            other=0.0,
        ).to(tl.float64)
        out_tile = (u_tile * inv_s_eff64).to(tl.float32)
        if OUT_BF16:
            out_t = tl.trans(out_tile.to(tl.bfloat16))
        else:
            out_t = tl.trans(out_tile)
        tl.store(
            X0_ptr + base + rn[:, None].to(tl.int64) * m + rm[None, :].to(tl.int64),
            out_t,
            mask=tl.trans(mask),
        )

    @triton.jit
    def _expert_add_diag_bf16_kernel(
        B_ptr,  # (E_chunk, R, R) BF16 in-place
        R,
        a_val,
        BLOCK: tl.constexpr,
    ):
        """In-place `B[e, i, i] += a_val` so `bmm(B, X)` replaces slower `baddbmm`."""
        pid_r = tl.program_id(0)
        pid_e = tl.program_id(1).to(tl.int64)
        r64 = tl.full((), R, tl.int64)
        idx = pid_r * BLOCK + tl.arange(0, BLOCK)
        mask = idx < R
        off = pid_e * r64 * r64 + idx.to(tl.int64) * (r64 + 1)
        v = tl.load(B_ptr + off, mask=mask, other=0.0).to(tl.float32)
        tl.store(B_ptr + off, (v + a_val).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _expert_vmean_kernel(
        U_ptr,      # (E_chunk, R, C) BF16 or FP32 canonical NS output
        Vmean_ptr,  # (E_chunk, v_len) FP32
        R,
        C,
        REDUCE_DIM1: tl.constexpr,  # True -> reduce R (dim=1) -> v_len=C; False -> reduce C (dim=2) -> v_len=R
        BLOCK_V: tl.constexpr,
        BLOCK_J: tl.constexpr,
    ):
        """Zero-alloc NorMuon per-neuron mean square along the short axis."""
        pid_v = tl.program_id(0)
        pid_e = tl.program_id(1).to(tl.int64)
        r64 = tl.full((), R, tl.int64)
        c64 = tl.full((), C, tl.int64)
        base = pid_e * r64 * c64
        v_len = C if REDUCE_DIM1 else R
        j_len = R if REDUCE_DIM1 else C
        rv = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        vmask = rv < v_len
        acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        for j0 in range(0, j_len, BLOCK_J):
            rj = j0 + tl.arange(0, BLOCK_J)
            jmask = rj < j_len
            if REDUCE_DIM1:
                offs = base + rj[:, None].to(tl.int64) * c64 + rv[None, :].to(tl.int64)
                val = tl.load(U_ptr + offs, mask=jmask[:, None] & vmask[None, :], other=0.0).to(tl.float32)
                acc += tl.sum(val * val, axis=0)
            else:
                offs = base + rv[:, None].to(tl.int64) * c64 + rj[None, :].to(tl.int64)
                val = tl.load(U_ptr + offs, mask=vmask[:, None] & jmask[None, :], other=0.0).to(tl.float32)
                acc += tl.sum(val * val, axis=1)
        v_mean = acc / tl.full((), j_len, tl.float32)
        tl.store(Vmean_ptr + pid_e * tl.full((), v_len, tl.int64) + rv.to(tl.int64), v_mean, mask=vmask)

    @triton.jit
    def _expert_vema_scale_kernel(
        Vmean_ptr,      # (E_chunk, v_len) FP32
        Vbuf_ptr,       # (E_chunk, v_len) FP32 (in-place EMA)
        Scale_ptr,      # (E_chunk, v_len) FP32 output Frobenius-preserving scale
        LoadScale_ptr,  # (E_chunk,) FP32 optional load-aware scale (read iff HAS_LOAD_SCALE)
        Scalars_ptr,    # (3,) FP32: [lr, wd_factor, inv_bc2]
        v_len,
        beta2,
        eps_v,
        HAS_LOAD_SCALE: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Fused 1-CTA-per-expert NorMuon V EMA update + Frobenius-preserving ratio (CG-safe)."""
        pid_e = tl.program_id(0).to(tl.int64)
        inv_bc2 = tl.load(Scalars_ptr + 2).to(tl.float32)
        l_sc = tl.load(LoadScale_ptr + pid_e).to(tl.float32) if HAS_LOAD_SCALE else 1.0
        base = pid_e * tl.full((), v_len, tl.int64)
        offs = tl.arange(0, BLOCK_V)
        mask = offs < v_len
        vm = tl.load(Vmean_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        vb = tl.load(Vbuf_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        v_new = beta2 * vb + (1.0 - beta2) * vm
        if HAS_LOAD_SCALE:
            # #1392 [P1] #4a: Preserve `V_buf` on frozen experts (`l_sc == 0.0`) so NaN never persists!
            v_new = tl.where(l_sc == 0.0, vb, v_new)
        tl.store(Vbuf_ptr + base + offs, v_new, mask=mask)
        inv_rms = tl.math.rsqrt(tl.maximum(v_new * inv_bc2, eps_v))
        orig_sq = tl.sum(tl.where(mask, vm, 0.0), axis=0)
        new_sq = tl.sum(tl.where(mask, vm * inv_rms * inv_rms, 0.0), axis=0)
        ratio = tl.where(orig_sq > 0.0, tl.sqrt(orig_sq / tl.maximum(new_sq, 1e-30)), 1.0)
        tl.store(Scale_ptr + base + offs, inv_rms * ratio, mask=mask)

    @triton.jit
    def _expert_apply_contig_kernel(
        W_ptr,          # (E_chunk, m, n) FP32 parameter slice (in-place)
        U_ptr,          # (E_chunk, m, n) BF16 or FP32 canonical NS output
        Scale_ptr,      # (E_chunk, v_len) FP32 NorMuon scale (used iff HAS_NORMUON)
        LoadScale_ptr,  # (E_chunk,) FP32 optional load-aware damping scale (used iff HAS_LOAD_SCALE)
        Scalars_ptr,    # (3,) FP32: [lr, wd_factor, inv_bc2]
        m,
        n,
        MN,
        scale_factor,
        HAS_NORMUON: tl.constexpr,
        NORM_ROW: tl.constexpr,
        HAS_LOAD_SCALE: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Pass 2 (m <= n): NorMuon scale + load damping + CWD + FP32 weight update (CG-safe)."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_e = tl.program_id(1).to(tl.int64)
        offs = pid_b * BLOCK + tl.arange(0, BLOCK)
        mask = offs < MN

        lr = tl.load(Scalars_ptr + 0).to(tl.float32)
        wd_factor = tl.load(Scalars_ptr + 1).to(tl.float32)
        l_sc = tl.load(LoadScale_ptr + pid_e).to(tl.float32) if HAS_LOAD_SCALE else 1.0
        neg_eff_lr = -(lr * scale_factor * l_sc)

        base = pid_e * MN
        u = tl.load(U_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_NORMUON:
            if NORM_ROW:
                row = offs // n
                sc = tl.load(Scale_ptr + pid_e * tl.full((), m, tl.int64) + row, mask=mask, other=1.0)
            else:
                col = offs % n
                sc = tl.load(Scale_ptr + pid_e * tl.full((), n, tl.int64) + col, mask=mask, other=1.0)
            u = u * sc

        w = tl.load(W_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        if CAUTIOUS_WD:
            eff_wd = tl.where((u * w) > 0.0, wd_factor, 1.0)
        else:
            eff_wd = wd_factor
        if HAS_LOAD_SCALE:
            eff_wd = tl.where(l_sc == 0.0, 1.0, eff_wd)
        w_new = w * eff_wd + neg_eff_lr * u
        if HAS_LOAD_SCALE:
            # #1359 [P1] #1: Guard `-0.0 * NaN -> NaN` on frozen experts (`l_sc == 0.0`)!
            w_new = tl.where(l_sc == 0.0, w, w_new)
        tl.store(W_ptr + base + offs, w_new, mask=mask)

    @triton.jit
    def _expert_apply_trans_kernel(
        W_ptr,          # (E_chunk, m, n) FP32 parameter slice (in-place)
        U_ptr,          # (E_chunk, n, m) BF16 or FP32 canonical NS output (transposed)
        Scale_ptr,      # (E_chunk, m or n) FP32 NorMuon scale (used iff HAS_NORMUON)
        LoadScale_ptr,  # (E_chunk,) FP32 optional load-aware damping scale
        Scalars_ptr,    # (3,) FP32: [lr, wd_factor, inv_bc2]
        m,
        n,
        mn,
        scale_factor,
        HAS_NORMUON: tl.constexpr,
        NORM_ROW: tl.constexpr,
        HAS_LOAD_SCALE: tl.constexpr,
        CAUTIOUS_WD: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Pass 2 (m > n): transpose-unpack U^T + NorMuon scale + load damping + CWD + update."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_e = tl.program_id(2).to(tl.int64)

        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (rm[:, None] < m) & (rn[None, :] < n)

        lr = tl.load(Scalars_ptr + 0).to(tl.float32)
        wd_factor = tl.load(Scalars_ptr + 1).to(tl.float32)
        l_sc = tl.load(LoadScale_ptr + pid_e).to(tl.float32) if HAS_LOAD_SCALE else 1.0
        neg_eff_lr = -(lr * scale_factor * l_sc)

        base = pid_e * mn
        u_t = tl.load(
            U_ptr + base + rn[:, None].to(tl.int64) * m + rm[None, :].to(tl.int64),
            mask=tl.trans(mask),
            other=0.0,
        ).to(tl.float32)
        u_tile = tl.trans(u_t)

        if HAS_NORMUON:
            if NORM_ROW:
                s_m = tl.load(Scale_ptr + pid_e * tl.full((), m, tl.int64) + rm.to(tl.int64), mask=rm < m, other=1.0)
                u_tile = u_tile * s_m[:, None]
            else:
                s_n = tl.load(Scale_ptr + pid_e * tl.full((), n, tl.int64) + rn.to(tl.int64), mask=rn < n, other=1.0)
                u_tile = u_tile * s_n[None, :]

        lin_offs = rm[:, None].to(tl.int64) * n + rn[None, :].to(tl.int64)
        w = tl.load(W_ptr + base + lin_offs, mask=mask, other=0.0).to(tl.float32)
        if CAUTIOUS_WD:
            eff_wd = tl.where((u_tile * w) > 0.0, wd_factor, 1.0)
        else:
            eff_wd = wd_factor
        if HAS_LOAD_SCALE:
            eff_wd = tl.where(l_sc == 0.0, 1.0, eff_wd)
        w_new = w * eff_wd + neg_eff_lr * u_tile
        if HAS_LOAD_SCALE:
            # #1359 [P1] #1: Guard `-0.0 * NaN -> NaN` on frozen experts (`l_sc == 0.0`)!
            w_new = tl.where(l_sc == 0.0, w, w_new)
        tl.store(W_ptr + base + lin_offs, w_new, mask=mask)


# =============================================================================
# 3. `BatchedExpertNorMuon` Optimizer (Chunked NS + ZeRO-1 + CUDAGraph)
# =============================================================================


@dataclass
class _ExpertBankPlan:
    """Static workspace & state binding for one 3D `[E, m, n]` expert bank."""

    param: nn.Parameter
    device: torch.device
    num_experts_total: int
    shard_start: int
    shard_end: int
    owned_experts: int
    m: int
    n: int
    r: int
    c: int
    transposed: bool
    norm_row_wise: bool
    v_len: int
    scale_factor: float
    M_buf: torch.Tensor              # (E_owned, m, n) FP32 or BF16
    V_buf: torch.Tensor | None       # (E_owned, v_len) FP32
    load_scale_buf: torch.Tensor     # (E_owned,) FP32 (default all 1.0)
    step_count: int = 0


@dataclass
class _ChunkScratch:
    """Reusable chunk workspace shared across all expert banks of the same `(r, c, ns_dtype)`."""

    device: torch.device
    chunk_size: int
    u_chunk_size: int
    r: int
    c: int
    ns_dtype: torch.dtype
    U_buf: torch.Tensor         # (u_chunk_size, r * c) FP32 (L2-resident Nesterov scratch)
    NormSq_buf: torch.Tensor    # (chunk_size,) FP32
    X0_buf: torch.Tensor        # (chunk_size, r, c) BF16/FP32
    X1_buf: torch.Tensor        # (chunk_size, r, c) BF16/FP32
    A_buf: torch.Tensor         # (chunk_size, r, r) BF16/FP32
    B_buf: torch.Tensor         # (chunk_size, r, r) BF16/FP32
    D_buf: torch.Tensor         # (chunk_size, r) BF16/FP32 (Wave-2 AOL scale scratch)
    Vmean_buf: torch.Tensor     # (chunk_size, max(r, c)) FP32
    Scale_buf: torch.Tensor     # (chunk_size, max(r, c)) FP32
    fp8_scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None


def _expert_shard_range(num_experts: int, shard_rank: int, shard_world_size: int) -> tuple[int, int, int]:
    """Contiguous balanced ZeRO-1 expert slice `[start, end)` supporting both even and uneven `E % W != 0` (#1262 [P2] #1)."""
    e_tot = int(num_experts)
    w = int(shard_world_size)
    r = int(shard_rank)
    q, rem = divmod(e_tot, w)
    start = r * q + min(r, rem)
    owned = q + (1 if r < rem else 0)
    return start, start + owned, owned


class BatchedExpertNorMuon(torch.optim.Optimizer):
    """Chunked batched per-expert `NorMuon` over dim 0 of 3D `[E, m, n]` expert banks.

    Mathematically identical to running `second_opt.optimizers.muon.NorMuonOptimizer`
    independently on every `[m, n]` slice `p[e]` for `e = 0 .. E-1`, while eliminating:
      - `7,168–14,336` Python parameter objects & pointer tables,
      - Multi-GiB transient NS workspace (via `chunk_size=512`, `<= 128 MiB` scratch!),
      - Cross-expert orthogonalization corruption (never flattens `[E, m, n]` to 2D!),
      - Dead-expert NaNs (`||U_e|| == 0 -> exact 0 update`, protected from WD under `cautious_wd=True`),
    and natively supporting ZeRO-1 expert-dimension sharding (`shard_rank`, `shard_world_size`),
    optional BF16 momentum (`momentum_dtype=torch.bfloat16`), fused `clip_scale_ptr` ZClip,
    optional load-aware damping for high-`MaxVio` experts, and static `CUDAGraph` capture!
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter] | list[dict[str, Any]],
        *,
        lr: float = 1.05e-3,
        momentum: float = 0.95,
        beta2: float = 0.95,
        nesterov: bool = True,
        nesterov_alpha: float = 0.5,
        weight_decay: float = 0.043,
        ns_mode: str = "polar_express",
        ns_steps: int = 6,
        ns_coefficients: tuple[float, float, float] | Sequence[tuple[float, float, float]] | None = None,
        ns_precond: str = "specnorm",
        scale_mode: str = "mup_okls",
        mup_gamma: float = 0.5,
        mup_d_ref: int = 2048,
        normuon: bool = True,
        normuon_eps: float = 1e-10,
        normuon_axis: str = "long",
        cautious_wd: bool = True,
        adamc_wd: bool = True,
        eps: float = 1e-7,
        safety_factor: float | None = None,
        use_bf16_ns: bool | None = None,
        momentum_dtype: torch.dtype = torch.float32,
        chunk_size: int | None = None,
        use_triton: bool = True,
        use_cudagraph: bool = True,
        wave2_mode: str = "auto",
        syrk_block: int | None = None,
        load_damping_power: float = 0.0,
        load_damping_min: float = 0.25,
        zero_count_freeze: bool = False,
        shard_rank: int = 0,
        shard_world_size: int = 1,
    ) -> None:
        if momentum_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"momentum_dtype must be float32 or bfloat16, got {momentum_dtype}")
        if chunk_size is not None and chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        if syrk_block is not None and int(syrk_block) not in (32, 64, 128):
            raise ValueError(
                f"syrk_block must be one of (32, 64, 128) to guarantee SMEM <= 99 KiB, got {syrk_block}"
            )
        w2_norm = str(wave2_mode or "auto").strip().lower()
        if w2_norm not in ("auto", "off", "bmm_poly", "bmm_w3poly", "bf16_syrk", "fp8_syrk", "bmm"):
            raise ValueError(
                f"wave2_mode must be 'auto', 'off', 'bmm_poly', 'bmm_w3poly', 'bf16_syrk', 'fp8_syrk', or 'bmm', got {wave2_mode!r}"
            )
        if shard_world_size < 1 or not (0 <= shard_rank < shard_world_size):
            raise ValueError(f"Invalid ZeRO-1 expert shard ({shard_rank}/{shard_world_size})")
        if normuon_axis not in ("long", "row", "col"):
            raise ValueError(f"normuon_axis must be 'long', 'row', or 'col', got {normuon_axis!r}")
        if normuon and (not math.isfinite(float(beta2)) or not (0.0 < float(beta2) < 1.0)):
            raise ValueError(f"beta2 must be finite in (0, 1) when normuon=True, got {beta2}")
        if not math.isfinite(float(normuon_eps)) or float(normuon_eps) <= 0.0:
            raise ValueError(f"normuon_eps must be finite > 0, got {normuon_eps}")
        if not math.isfinite(float(eps)) or float(eps) <= 0.0:
            raise ValueError(f"eps must be finite > 0, got {eps}")

        self.step_coeffs, default_sf = resolve_ns_coefficients(ns_mode, ns_steps, ns_coefficients)
        resolved_sf = float(default_sf if safety_factor is None else safety_factor)
        if not math.isfinite(resolved_sf) or resolved_sf <= 0.0:
            raise ValueError(f"safety_factor must be finite > 0, got {resolved_sf}")

        defaults = dict(
            lr=float(lr),
            weight_decay=float(weight_decay),
            momentum=float(momentum),
            nesterov=bool(nesterov),
            nesterov_alpha=float(nesterov_alpha),
            group_name="expert_bank_normuon",
            is_aux=False,
        )
        super().__init__(params, defaults)
        for group in self.param_groups:
            group.setdefault("base_lr", float(group["lr"]))

        self.ns_mode = str(ns_mode)
        self.ns_steps = len(self.step_coeffs)
        self.ns_precond = _normalize_ns_precond(ns_precond, False)
        self.safety_factor = resolved_sf
        self._pack_safety_factor = 1.0 if self.ns_precond != "none" else self.safety_factor
        self._has_high_gain_ns = any(max(abs(a), abs(b), abs(c)) > 5.0 for a, b, c in self.step_coeffs)

        self.scale_mode = str(scale_mode)
        self.mup_gamma = float(mup_gamma)
        self.mup_d_ref = int(mup_d_ref)
        self.normuon = bool(normuon)
        self.beta2 = float(beta2)
        self.normuon_eps = float(normuon_eps)
        self.normuon_axis = str(normuon_axis)
        self.cautious_wd = bool(cautious_wd)
        self.adamc_wd = bool(adamc_wd)
        self.eps = float(eps)
        self.use_bf16_ns = use_bf16_ns
        self.momentum_dtype = momentum_dtype
        self._explicit_chunk_size = None if chunk_size is None else int(chunk_size)
        # Default canonical super-batch size in Wave-2 (`<= 1 GiB` NS scratch, e.g. 2048 at 256x256) vs 512 in Wave-1
        self.chunk_size = int(chunk_size) if chunk_size is not None else (512 if w2_norm == "off" else 2048)
        self.use_triton = bool(use_triton)
        self.use_cudagraph = bool(use_cudagraph)
        self.wave2_mode = w2_norm
        self.syrk_block = None if syrk_block is None else int(syrk_block)
        self.load_damping_power = float(load_damping_power)
        self.load_damping_min = float(load_damping_min)
        self.zero_count_freeze = bool(zero_count_freeze)
        self.shard_rank = int(shard_rank)
        self.shard_world_size = int(shard_world_size)

        self._fused_clip_scale: torch.Tensor | None = None
        self._plans: dict[int, list[_ExpertBankPlan]] = {}
        self._scratch: dict[tuple[torch.device, int, int, torch.dtype, int, bool], _ChunkScratch] = {}
        self._cg_scalars_dev: dict[int, torch.Tensor] = {}
        self._cg_scalar_rings: dict[int, _EventGuardedPinnedRing] = {}
        self._cg_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._cg_keys: dict[int, tuple[Any, ...]] = {}
        self._cg_last_keys: dict[int, tuple[Any, ...]] = {}
        self._cg_warmed: set[tuple[int, int]] = set()
        self._cg_capture_count: int = 0
        self._has_load_scales_active: bool = self.load_damping_power > 0.0 or self.zero_count_freeze
        self.last_step_timings: dict[str, float] = {}

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        super().add_param_group(param_group)
        self.param_groups[-1].setdefault("base_lr", float(self.param_groups[-1]["lr"]))

    def set_fused_clip_scale(self, clip_scale: torch.Tensor | None) -> None:
        """Bind or clear a static 0-D GPU `clip_scale` buffer for zero-sync ZClip fusion."""
        self._fused_clip_scale = clip_scale

    def invalidate_cudagraphs(self) -> None:
        self._cg_graphs.clear()
        self._cg_keys.clear()
        self._cg_last_keys.clear()
        self._cg_warmed.clear()

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        sd["expert_shard"] = (self.shard_rank, self.shard_world_size)
        sd["expert_cfg"] = {
            "beta2": self.beta2,
            "normuon": self.normuon,
            "normuon_axis": self.normuon_axis,
        }
        # #1262 [P1] #6: Preserve each rank's exact owned master weight slice in sharded optimizer
        # checkpoints so resuming from rank-0's BF16-gathered model checkpoint never loses remote FP32 masters!
        if self.shard_world_size > 1:
            owned_w: dict[Any, torch.Tensor] = {}
            for sg, lg in zip(sd["param_groups"], self.param_groups, strict=True):
                for key, p in zip(sg["params"], lg["params"], strict=True):
                    if p.ndim == 3:
                        start, end, _ = _expert_shard_range(
                            int(p.shape[0]), self.shard_rank, self.shard_world_size
                        )
                        owned_w[key] = p.data[start:end].detach().clone()
            sd["owned_weights"] = owned_w
        return sd

    def _expected_bank_shapes(self, p: nn.Parameter) -> tuple[int, int, int, int]:
        if p.ndim != 3:
            raise ValueError(
                f"BatchedExpertNorMuon expects 3D [E, m, n] expert bank tensors, got shape {tuple(p.shape)}"
            )
        E, m, n = int(p.shape[0]), int(p.shape[1]), int(p.shape[2])
        _, _, owned = _expert_shard_range(E, self.shard_rank, self.shard_world_size)
        if self.normuon_axis == "row":
            norm_row = True
        elif self.normuon_axis == "col":
            norm_row = False
        else:
            norm_row = m >= n
        v_len = m if norm_row else n
        return owned, m, n, v_len

    def validate_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        allow_legacy_missing_owned_weights: bool = False,
    ) -> None:
        """Validate shard ownership, cfg, saved state shapes, and owned_weights WITHOUT mutating live state (#1262 [P2] #6, #1359 [P1] #6)."""
        if not isinstance(state_dict, dict):
            raise ValueError(f"Expected dict state_dict for BatchedExpertNorMuon, got {type(state_dict).__name__}")
        saved_shard = state_dict.get("expert_shard")
        if saved_shard is not None:
            if tuple(saved_shard) != (self.shard_rank, self.shard_world_size):
                raise ValueError(
                    f"Checkpoint expert_shard={tuple(saved_shard)} does not match "
                    f"optimizer shard=({self.shard_rank}, {self.shard_world_size})"
                )
        elif self.shard_world_size > 1:
            raise ValueError(
                "Refusing to load legacy checkpoint without 'expert_shard' metadata into "
                f"sharded BatchedExpertNorMuon (shard={self.shard_rank}/{self.shard_world_size})"
            )

        saved_cfg = state_dict.get("expert_cfg")
        if isinstance(saved_cfg, dict):
            if "normuon" in saved_cfg and bool(saved_cfg["normuon"]) != self.normuon:
                raise ValueError(
                    f"Checkpoint normuon={saved_cfg['normuon']} != optimizer normuon={self.normuon}"
                )
            if "normuon_axis" in saved_cfg and str(saved_cfg["normuon_axis"]) != self.normuon_axis:
                raise ValueError(
                    f"Checkpoint normuon_axis={saved_cfg['normuon_axis']!r} != optimizer {self.normuon_axis!r}"
                )
            if self.normuon and "beta2" in saved_cfg and abs(float(saved_cfg["beta2"]) - self.beta2) > 1e-9:
                raise ValueError(
                    f"Checkpoint beta2={saved_cfg['beta2']} != optimizer beta2={self.beta2}"
                )

        saved_groups = state_dict.get("param_groups", [])
        saved_state = state_dict.get("state", {})
        saved_owned_w = state_dict.get("owned_weights")
        if saved_owned_w is None:
            if self.shard_world_size > 1 and not allow_legacy_missing_owned_weights:
                raise ValueError(
                    "Refusing to load sharded BatchedExpertNorMuon checkpoint without 'owned_weights' "
                    f"(shard={self.shard_rank}/{self.shard_world_size}); pass "
                    "allow_legacy_missing_owned_weights=True only for legacy v1 checkpoints."
                )
        elif not isinstance(saved_owned_w, dict):
            raise ValueError("Checkpoint owned_weights must be a dict mapping param keys to tensors")
        if len(saved_groups) != len(self.param_groups):
            raise ValueError(
                f"Checkpoint param_groups count {len(saved_groups)} != live {len(self.param_groups)}"
            )
        for sg, lg in zip(saved_groups, self.param_groups, strict=True):
            if len(sg["params"]) != len(lg["params"]):
                raise ValueError("Checkpoint param count mismatch within parameter group")
            for key, p in zip(sg["params"], lg["params"], strict=True):
                owned, m, n, v_len = self._expected_bank_shapes(p)
                if isinstance(saved_owned_w, dict):
                    # #1312 [P2] + #1359 [P1] #6: Require every 3D bank key AND exact master dtype match!
                    if key not in saved_owned_w:
                        raise ValueError(
                            f"Checkpoint owned_weights is missing required expert bank key {key!r}"
                        )
                    ow = saved_owned_w[key]
                    if not isinstance(ow, torch.Tensor) or tuple(ow.shape) != (owned, m, n):
                        got_sh = tuple(ow.shape) if isinstance(ow, torch.Tensor) else type(ow).__name__
                        raise ValueError(
                            f"Checkpoint owned_weights[{key!r}] shape {got_sh} != expected {(owned, m, n)}"
                        )
                    if ow.dtype != p.dtype:
                        raise ValueError(
                            f"Checkpoint owned_weights[{key!r}] dtype {ow.dtype} != parameter master dtype {p.dtype}"
                        )
                src = saved_state.get(key)
                if not isinstance(src, dict):
                    continue
                if "momentum_buffer" in src and tuple(src["momentum_buffer"].shape) != (owned, m, n):
                    raise ValueError(
                        f"Checkpoint momentum_buffer shape {tuple(src['momentum_buffer'].shape)} "
                        f"!= expected {(owned, m, n)}"
                    )
                if (
                    self.normuon
                    and "second_momentum_buffer" in src
                    and tuple(src["second_momentum_buffer"].shape) != (owned, v_len)
                ):
                    raise ValueError(
                        f"Checkpoint second_momentum_buffer shape {tuple(src['second_momentum_buffer'].shape)} "
                        f"!= expected {(owned, v_len)}"
                    )
                if "load_scale_buf" in src and tuple(src["load_scale_buf"].shape) != (owned,):
                    raise ValueError(
                        f"Checkpoint load_scale_buf shape {tuple(src['load_scale_buf'].shape)} "
                        f"!= expected {(owned,)}"
                    )

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        allow_legacy_missing_owned_weights: bool = False,
    ) -> None:
        # #903 [P1] #7 + #1262 [P2] #6 + #1359 [P1] #6: Validate shard ownership, cfg, and saved tensor shapes/dtypes BEFORE mutating state!
        self.validate_state_dict(
            state_dict,
            allow_legacy_missing_owned_weights=allow_legacy_missing_owned_weights,
        )
        saved_groups = state_dict.get("param_groups", [])
        saved_state = state_dict.get("state", {})
        saved_owned_w = state_dict.get("owned_weights")

        # Preserve leaf param_group dict identities across super().load_state_dict()
        old_groups = list(self.param_groups)
        clean_sd = {"state": saved_state, "param_groups": saved_groups}
        super().load_state_dict(clean_sd)
        for original, restored in zip(old_groups, self.param_groups, strict=True):
            if original is not restored:
                original.clear()
                original.update(restored)
        self.param_groups[:] = old_groups
        for group in self.param_groups:
            group.setdefault("base_lr", float(group["lr"]))

        # #903 [P1] #7 + #1262 [P1] #6: Restore typed moments directly from checkpoint with copy=True
        # (prevents BF16 param downcast of FP32 moments & storage aliasing) AND restore exact owned FP32 master slices!
        load_scaling_enabled = (self.load_damping_power > 0.0) or self.zero_count_freeze
        with torch.no_grad():
            for sg, lg in zip(saved_groups, self.param_groups, strict=True):
                for key, p in zip(sg["params"], lg["params"], strict=True):
                    if isinstance(saved_owned_w, dict) and key in saved_owned_w:
                        start, end, owned = _expert_shard_range(
                            int(p.shape[0]), self.shard_rank, self.shard_world_size
                        )
                        if owned > 0:
                            # #1311 [P1] #1: Copy via `p[...]` under `no_grad()` so `p._version` bumps!
                            p[start:end].copy_(saved_owned_w[key].to(device=p.device, dtype=p.dtype))
                    src = saved_state.get(key)
                    if not isinstance(src, dict):
                        continue
                    st = self.state[p]
                    for name, dt in (
                        ("momentum_buffer", self.momentum_dtype),
                        ("second_momentum_buffer", torch.float32),
                        ("load_scale_buf", torch.float32),
                    ):
                        if name in src and isinstance(src[name], torch.Tensor):
                            t_restored = src[name].to(device=p.device, dtype=dt, copy=True).contiguous()
                            # #1359 [P1] #5: When load-scaling/freeze is disabled on the live optimizer,
                            # reset any saved `load_scale_buf` to `1.0` so dead-expert masks never leak!
                            if name == "load_scale_buf" and not load_scaling_enabled:
                                t_restored.fill_(1.0)
                            st[name] = t_restored

        self._plans.clear()
        self.invalidate_cudagraphs()

    def _get_or_build_plans(self, group_idx: int) -> list[_ExpertBankPlan]:
        existing = self._plans.get(group_idx)
        group = self.param_groups[group_idx]
        params: list[nn.Parameter] = [p for p in group["params"] if int(p.shape[0]) > 0] if all(
            p.ndim == 3 for p in group["params"]
        ) else list(group["params"])
        if existing is not None and len(existing) == len(params) and all(
            pl.param is p and pl.device == p.device for pl, p in zip(existing, params)
        ):
            return existing

        plans: list[_ExpertBankPlan] = []
        for p in params:
            owned, m, n, v_len = self._expected_bank_shapes(p)
            E = int(p.shape[0])
            if E == 0:
                continue
            start, end, _ = _expert_shard_range(E, self.shard_rank, self.shard_world_size)
            transposed = m > n
            r, c = (n, m) if transposed else (m, n)
            if self.normuon_axis == "row":
                norm_row_wise = True
            elif self.normuon_axis == "col":
                norm_row_wise = False
            else:
                norm_row_wise = m >= n

            st = self.state[p]
            M_buf = st.get("momentum_buffer")
            if M_buf is not None:
                if tuple(M_buf.shape) != (owned, m, n):
                    raise ValueError(
                        f"Existing momentum_buffer shape {tuple(M_buf.shape)} != expected {(owned, m, n)}"
                    )
                if M_buf.device != p.device or M_buf.dtype != self.momentum_dtype or not M_buf.is_contiguous():
                    M_buf = M_buf.to(device=p.device, dtype=self.momentum_dtype).contiguous()
                    st["momentum_buffer"] = M_buf
            else:
                M_buf = torch.zeros((owned, m, n), device=p.device, dtype=self.momentum_dtype)
                st["momentum_buffer"] = M_buf

            V_buf: torch.Tensor | None = None
            if self.normuon:
                V_buf = st.get("second_momentum_buffer")
                if V_buf is not None:
                    if tuple(V_buf.shape) != (owned, v_len):
                        raise ValueError(
                            f"Existing second_momentum_buffer shape {tuple(V_buf.shape)} != expected {(owned, v_len)}"
                        )
                    if V_buf.device != p.device or V_buf.dtype != torch.float32 or not V_buf.is_contiguous():
                        V_buf = V_buf.to(device=p.device, dtype=torch.float32).contiguous()
                        st["second_momentum_buffer"] = V_buf
                else:
                    V_buf = torch.zeros((owned, v_len), device=p.device, dtype=torch.float32)
                    st["second_momentum_buffer"] = V_buf
            step_val = int(st.get("step", 0))
            st["step"] = step_val

            load_scale_buf = st.get("load_scale_buf")
            if load_scale_buf is not None:
                if tuple(load_scale_buf.shape) != (owned,):
                    raise ValueError(
                        f"Existing load_scale_buf shape {tuple(load_scale_buf.shape)} != expected {(owned,)}"
                    )
                if load_scale_buf.device != p.device or load_scale_buf.dtype != torch.float32 or not load_scale_buf.is_contiguous():
                    load_scale_buf = load_scale_buf.to(device=p.device, dtype=torch.float32).contiguous()
                    st["load_scale_buf"] = load_scale_buf
            else:
                load_scale_buf = torch.ones((owned,), device=p.device, dtype=torch.float32)
                st["load_scale_buf"] = load_scale_buf

            sf = muon_scale_factor(
                m, n, self.scale_mode, mup_gamma=self.mup_gamma, mup_d_ref=self.mup_d_ref
            )
            plans.append(
                _ExpertBankPlan(
                    param=p,
                    device=p.device,
                    num_experts_total=E,
                    shard_start=start,
                    shard_end=end,
                    owned_experts=owned,
                    m=m,
                    n=n,
                    r=r,
                    c=c,
                    transposed=transposed,
                    norm_row_wise=norm_row_wise,
                    v_len=v_len,
                    scale_factor=sf,
                    M_buf=M_buf,
                    V_buf=V_buf,
                    load_scale_buf=load_scale_buf,
                    step_count=step_val,
                )
            )
        self._plans[group_idx] = plans
        self.invalidate_cudagraphs()
        return plans

    def _get_scratch(self, device: torch.device, r: int, c: int, owned_max: int) -> _ChunkScratch:
        run_bf16 = device.type == "cuda" if self.use_bf16_ns is None else (bool(self.use_bf16_ns) and device.type == "cuda")
        ns_dtype = torch.bfloat16 if run_bf16 else torch.float32
        # Auto-select canonical super-batch chunk size (`<= 1.0 GiB` NS scratch) unless caller overrode it
        eff_chunk = self._explicit_chunk_size
        if eff_chunk is None:
            if self.wave2_mode == "off":
                eff_chunk = 512
            else:
                elem_b = 2 if ns_dtype == torch.bfloat16 else 4
                bytes_per_mat = max(1, 2 * elem_b * (r * c + r * r))  # X0 + X1 + A + B
                max_scratch_bytes = 1024 * 1024 * 1024  # 1.0 GiB cap -> K=2048 for 256x256 BF16
                raw_k = max(64, min(4096, max_scratch_bytes // bytes_per_mat))
                eff_chunk = 1 << (raw_k.bit_length() - 1)
        # Cap at 65535 so gridDim.y/z never overflows CUDA's 65535 limit (#903 [P2])
        want_chunk = max(1, min(eff_chunk, owned_max, 65535))
        need_fp8 = bool(
            self.wave2_mode == "fp8_syrk"
            and (not self._has_high_gain_ns)
            and device.type == "cuda"
            and ns_dtype == torch.bfloat16
            and r >= 128
            and (r % 128 == 0)
            and (c % 128 == 0)
        )
        # #903 [P1] #4: Key includes `(want_chunk, need_fp8)` so a later group NEVER reallocates/frees
        # scratch buffers still referenced by an earlier group's captured CUDAGraph!
        key = (device, r, c, ns_dtype, want_chunk, need_fp8)
        sc = self._scratch.get(key)
        if sc is not None:
            return sc
        cs = want_chunk
        if self.wave2_mode == "off":
            u_cs = cs
        else:
            # Keep Nesterov U_buf <= 64 MiB so Pass-1 Loop1->Loop2 stays 100% L2-resident on GB300!
            u_cap = max(1, (64 * 1024 * 1024) // max(1, 4 * r * c))
            u_cs = min(cs, u_cap)
        fp8_sc = None
        if need_fp8:
            fp8_sc = (
                torch.empty((cs, r, c), device=device, dtype=torch.float8_e4m3fn),
                torch.empty((cs, r), device=device, dtype=torch.float32),
                torch.empty((cs, r, r), device=device, dtype=torch.float8_e4m3fn),
                torch.empty((cs, r), device=device, dtype=torch.float32),
            )
        sc = _ChunkScratch(
            device=device,
            chunk_size=cs,
            u_chunk_size=u_cs,
            r=r,
            c=c,
            ns_dtype=ns_dtype,
            U_buf=torch.empty((u_cs, r * c), device=device, dtype=torch.float32),
            NormSq_buf=torch.empty((cs,), device=device, dtype=torch.float64),
            X0_buf=torch.empty((cs, r, c), device=device, dtype=ns_dtype),
            X1_buf=torch.empty((cs, r, c), device=device, dtype=ns_dtype),
            A_buf=torch.empty((cs, r, r), device=device, dtype=ns_dtype),
            B_buf=torch.empty((cs, r, r), device=device, dtype=ns_dtype),
            D_buf=torch.empty((cs, r), device=device, dtype=ns_dtype),
            Vmean_buf=torch.empty((cs, max(r, c)), device=device, dtype=torch.float32),
            Scale_buf=torch.empty((cs, max(r, c)), device=device, dtype=torch.float32),
            fp8_scratch=fp8_sc,
        )
        self._scratch[key] = sc
        return sc

    @torch.no_grad()
    def set_expert_counts(self, param: nn.Parameter, counts: torch.Tensor) -> None:
        """Update per-expert load-aware damping scales from router assignment counts `[E]` (zero host sync!)."""
        flat_c = counts.reshape(-1).to(dtype=torch.float32)
        for g_idx in range(len(self.param_groups)):
            for pl in self._get_or_build_plans(g_idx):
                if pl.param is not param:
                    continue
                if flat_c.numel() != pl.num_experts_total:
                    raise ValueError(
                        f"Expected counts numel={pl.num_experts_total}, got {flat_c.numel()}"
                    )
                c_dev = flat_c.to(device=pl.device)
                mean_c = c_dev.mean().clamp_min(1.0)
                c_owned = c_dev[pl.shard_start : pl.shard_end]
                if self.load_damping_power > 0.0:
                    ratio = (c_owned / mean_c).clamp(min=self.load_damping_min, max=1.0)
                    sc = ratio.pow(self.load_damping_power)
                else:
                    sc = torch.ones_like(c_owned)
                if self.zero_count_freeze:
                    sc = torch.where(c_owned > 0.0, sc, torch.zeros_like(sc))
                pl.load_scale_buf.copy_(sc)
                self._has_load_scales_active = self.load_damping_power > 0.0 or self.zero_count_freeze
                return

    def _run_ns_chunk(self, sc: _ChunkScratch, k: int) -> torch.Tensor:
        """Execute quintic Newton-Schulz on `sc.X0_buf[:k]` returning final orthogonalized view `(k, r, c)`."""
        x = sc.X0_buf[:k]
        x_next = sc.X1_buf[:k]
        A = sc.A_buf[:k]
        B = sc.B_buf[:k]
        use_add_diag = (
            self.use_triton
            and _HAS_TRITON
            and x.is_cuda
            and x.dtype == torch.bfloat16
        )
        ctx = no_tf32() if (x.dtype == torch.float32 and x.is_cuda) else contextlib.nullcontext()
        with ctx:
            for step_idx, (a, b, c) in enumerate(self.step_coeffs):
                torch.bmm(x, x.mT, out=A)
                if step_idx == 0 and self.ns_precond != "none":
                    _apply_step0_ns_precond_(
                        x,
                        A,
                        ns_precond=self.ns_precond,
                        safety_factor=self.safety_factor,
                        eps=self.eps,
                    )
                torch.baddbmm(A, A, A, beta=b, alpha=c, out=B)
                if use_add_diag:
                    _expert_add_diag_bf16_kernel[(triton.cdiv(sc.r, 128), k)](
                        B, sc.r, float(a), BLOCK=128, num_warps=4
                    )
                    _COMPILED_EXPERT_NORMUON_KERNELS.setdefault(
                        "_expert_add_diag_bf16_kernel", _expert_add_diag_bf16_kernel
                    )
                    torch.bmm(B, x, out=x_next)
                else:
                    torch.baddbmm(x, B, x, beta=a, alpha=1.0, out=x_next)
                x, x_next = x_next, x
        return x

    def _apply_triton_item(
        self,
        *,
        pl: _ExpertBankPlan,
        e0: int,
        e1: int,
        u_orth: torch.Tensor,
        sc: _ChunkScratch,
        scalars_dev: torch.Tensor,
        has_load: bool,
        use_w2: bool,
        w2_mod: Any | None,
    ) -> None:
        """Apply Pass 3+4 (NorMuon V-EMA + ratio + load damping + CWD + FP32 W update) to `pl[e0:e1]`."""
        k = e1 - e0
        mn = pl.m * pl.n
        w_sl = pl.param.data[pl.shard_start + e0 : pl.shard_start + e1]
        ls_sl = pl.load_scale_buf[e0:e1]

        if (
            use_w2
            and w2_mod is not None
            and pl.V_buf is not None
            and w2_mod.can_use_w2_fused_apply(
                m=pl.m,
                n=pl.n,
                transposed=pl.transposed,
                normuon=self.normuon,
                norm_row_wise=pl.norm_row_wise,
            )
        ):
            w2_mod.launch_w2_fused_normuon_apply(
                w_sl=w_sl,
                u_orth=u_orth,
                v_buf_sl=pl.V_buf[e0:e1],
                ls_sl=ls_sl,
                scalars_dev=scalars_dev,
                m=pl.m,
                n=pl.n,
                transposed=pl.transposed,
                norm_row_wise=pl.norm_row_wise,
                scale_factor=pl.scale_factor,
                beta2=self.beta2,
                eps_v=self.normuon_eps,
                has_load_scale=has_load,
                cautious_wd=self.cautious_wd,
            )
            return

        # Universal Wave-1 Pass 3 + Pass 4 (for m > 256, transposed+col, normuon=False, or Wave-1 baseline)
        scale_arg = sc.Scale_buf.view(-1)[: k * pl.v_len].view(k, pl.v_len)
        if self.normuon:
            assert pl.V_buf is not None
            v_buf_sl = pl.V_buf[e0:e1]
            v_mean_sl = sc.Vmean_buf.view(-1)[: k * pl.v_len].view(k, pl.v_len)
            red_dim1 = bool(pl.transposed == pl.norm_row_wise)
            _expert_vmean_kernel[(triton.cdiv(pl.v_len, 32), k)](
                u_orth,
                v_mean_sl,
                pl.r,
                pl.c,
                REDUCE_DIM1=red_dim1,
                BLOCK_V=32,
                BLOCK_J=256,
                num_warps=8,
            )
            _COMPILED_EXPERT_NORMUON_KERNELS.setdefault(
                "_expert_vmean_kernel", _expert_vmean_kernel
            )
            block_v = max(64, 1 << (max(1, pl.v_len) - 1).bit_length())
            _expert_vema_scale_kernel[(k,)](
                v_mean_sl,
                v_buf_sl,
                scale_arg,
                ls_sl,
                scalars_dev,
                pl.v_len,
                float(self.beta2),
                float(self.normuon_eps),
                HAS_LOAD_SCALE=has_load,
                BLOCK_V=block_v,
                num_warps=4 if block_v <= 1024 else 8,
            )
            _COMPILED_EXPERT_NORMUON_KERNELS.setdefault(
                "_expert_vema_scale_kernel", _expert_vema_scale_kernel
            )

        if pl.transposed:
            _expert_apply_trans_kernel[
                (triton.cdiv(pl.m, 64), triton.cdiv(pl.n, 64), k)
            ](
                w_sl,
                u_orth,
                scale_arg,
                ls_sl,
                scalars_dev,
                pl.m,
                pl.n,
                mn,
                float(pl.scale_factor),
                HAS_NORMUON=self.normuon,
                NORM_ROW=pl.norm_row_wise,
                HAS_LOAD_SCALE=has_load,
                CAUTIOUS_WD=self.cautious_wd,
                BLOCK_M=64,
                BLOCK_N=64,
                num_warps=8,
            )
            _COMPILED_EXPERT_NORMUON_KERNELS.setdefault(
                "_expert_apply_trans_kernel", _expert_apply_trans_kernel
            )
        else:
            _expert_apply_contig_kernel[(triton.cdiv(mn, 1024), k)](
                w_sl,
                u_orth,
                scale_arg,
                ls_sl,
                scalars_dev,
                pl.m,
                pl.n,
                mn,
                float(pl.scale_factor),
                HAS_NORMUON=self.normuon,
                NORM_ROW=pl.norm_row_wise,
                HAS_LOAD_SCALE=has_load,
                CAUTIOUS_WD=self.cautious_wd,
                BLOCK=1024,
                num_warps=8,
            )
            _COMPILED_EXPERT_NORMUON_KERNELS.setdefault(
                "_expert_apply_contig_kernel", _expert_apply_contig_kernel
            )

    def _launch_triton_group(
        self,
        plans: list[_ExpertBankPlan],
        scalars_dev: torch.Tensor,
        momentum: float,
        nesterov: bool,
        nesterov_alpha: float,
    ) -> None:
        """Execute all expert banks in `plans` via 0-spill Triton kernels + chunked NS (100% CG-safe)."""
        use_w2 = self.wave2_mode != "off"
        w2_mod = None
        if use_w2:
            from gb300_frontier_archs.moe_video import expert_normuon_wave2 as w2_mod

        cs = self._fused_clip_scale
        has_cs = cs is not None and cs.device == scalars_dev.device
        cs_arg = cs if has_cs else scalars_dev
        has_load = self._has_load_scales_active
        m_bf16 = self.momentum_dtype == torch.bfloat16

        if use_w2 and w2_mod is not None:
            # Wave-2 Cross-Bank Canonical Super-Batching:
            # Merge all banks sharing canonical `(device, r, c)` (including transposed w1 + non-transposed w2!)
            # into big super-batches (`<= chunk_size`) so NS cuBLAS/Triton launches saturate GB300 SMs!
            shape_buckets: dict[tuple[torch.device, int, int], list[_ExpertBankPlan]] = {}
            for pl in plans:
                shape_buckets.setdefault((pl.device, pl.r, pl.c), []).append(pl)

            for (dev_b, r_b, c_b), b_plans in shape_buckets.items():
                total_owned = sum(pl.owned_experts for pl in b_plans)
                if total_owned <= 0:
                    continue
                sc = self._get_scratch(dev_b, r_b, c_b, total_owned)
                cap = sc.chunk_size
                super_batches: list[list[tuple[_ExpertBankPlan, int, int]]] = []
                cur_batch: list[tuple[_ExpertBankPlan, int, int]] = []
                cur_k = 0
                for pl in b_plans:
                    e0 = 0
                    owned = pl.owned_experts
                    while e0 < owned:
                        space = cap - cur_k
                        if space <= 0:
                            super_batches.append(cur_batch)
                            cur_batch = []
                            cur_k = 0
                            space = cap
                        take = min(owned - e0, space)
                        cur_batch.append((pl, e0, e0 + take))
                        cur_k += take
                        e0 += take
                        if cur_k == cap:
                            super_batches.append(cur_batch)
                            cur_batch = []
                            cur_k = 0
                if cur_batch:
                    super_batches.append(cur_batch)

                out_bf16 = sc.ns_dtype == torch.bfloat16
                for batch_items in super_batches:
                    k_tot = sum(e1 - e0 for _, e0, e1 in batch_items)
                    # Phase 1: 1-launch fused deterministic mom + Nesterov (L2-hot U_buf) + pack X0
                    off = 0
                    for pl, e0, e1 in batch_items:
                        g = pl.param.grad
                        assert g is not None
                        g_owned = g.detach()[pl.shard_start : pl.shard_end]
                        sub0 = e0
                        while sub0 < e1:
                            sub1 = min(sub0 + sc.u_chunk_size, e1)
                            sk = sub1 - sub0
                            w2_mod.launch_w2_pass1(
                                g_sl=g_owned[sub0:sub1],
                                m_sl=pl.M_buf[sub0:sub1],
                                u_sl=sc.U_buf[:sk],
                                x0_sl=sc.X0_buf[off : off + sk],
                                cs_arg=cs_arg,
                                m=pl.m,
                                n=pl.n,
                                transposed=pl.transposed,
                                momentum=momentum,
                                nesterov=nesterov,
                                nesterov_alpha=nesterov_alpha,
                                pack_safety_factor=self._pack_safety_factor,
                                eps=self.eps,
                                has_cs=has_cs,
                                m_bf16=m_bf16,
                                out_bf16=out_bf16,
                            )
                            off += sk
                            sub0 = sub1

                    # Phase 2: ONE super-batched quintic NS over ALL k_tot canonical matrices!
                    u_orth_all = w2_mod.run_w2_ns_chunk(
                        x0=sc.X0_buf[:k_tot],
                        x1=sc.X1_buf[:k_tot],
                        A=sc.A_buf[:k_tot],
                        B=sc.B_buf[:k_tot],
                        d_scratch=sc.D_buf,
                        step_coeffs=self.step_coeffs,
                        ns_precond=self.ns_precond,
                        safety_factor=self.safety_factor,
                        eps=self.eps,
                        syrk_mode=self.wave2_mode,
                        syrk_block=self.syrk_block,
                        add_diag_kernel=_expert_add_diag_bf16_kernel if _HAS_TRITON else None,
                        fp8_scratch=sc.fp8_scratch,
                    )

                    # Phase 3+4: 1-launch fused NorMuon V-EMA + ratio + CWD + FP32 apply per item
                    off = 0
                    for pl, e0, e1 in batch_items:
                        k_i = e1 - e0
                        u_orth = u_orth_all[off : off + k_i]
                        off += k_i
                        self._apply_triton_item(
                            pl=pl,
                            e0=e0,
                            e1=e1,
                            u_orth=u_orth,
                            sc=sc,
                            scalars_dev=scalars_dev,
                            has_load=has_load,
                            use_w2=True,
                            w2_mod=w2_mod,
                        )
            return

        # Wave-1 baseline path (`wave2_mode == "off"`)
        for pl in plans:
            p = pl.param
            g = p.grad
            assert g is not None
            g_owned = g.detach()[pl.shard_start : pl.shard_end]
            owned = pl.owned_experts
            if owned <= 0:
                continue
            mn = pl.m * pl.n
            sc = self._get_scratch(pl.device, pl.r, pl.c, owned)

            for e0 in range(0, owned, sc.chunk_size):
                e1 = min(e0 + sc.chunk_size, owned)
                k = e1 - e0
                g_sl = g_owned[e0:e1]
                m_sl = pl.M_buf[e0:e1]
                u_sl = sc.U_buf[:k]
                nsq_sl = sc.NormSq_buf[:k]
                x0_sl = sc.X0_buf[:k]
                out_bf16 = sc.ns_dtype == torch.bfloat16

                # Wave-1 Pass 1a: Deterministic 1-CTA-per-expert Momentum + Nesterov + NormSq
                _expert_mom_normsq_kernel[(k,)](
                    g_sl,
                    m_sl,
                    u_sl,
                    nsq_sl,
                    cs_arg,
                    mn,
                    float(momentum),
                    float(nesterov_alpha),
                    NESTEROV=nesterov,
                    HAS_CLIP_SCALE=has_cs,
                    M_BF16=m_bf16,
                    BLOCK=1024,
                    num_warps=8,
                )
                _COMPILED_EXPERT_NORMUON_KERNELS.setdefault(
                    "_expert_mom_normsq_kernel", _expert_mom_normsq_kernel
                )

                # Wave-1 Pass 1b: Normalize + Pack (+ Transpose if m > n) from always-prescaled `u_sl` (#1392 [P1] #4b)
                if pl.transposed:
                    _expert_norm_pack_trans_kernel[
                        (triton.cdiv(pl.m, 64), triton.cdiv(pl.n, 64), k)
                    ](
                        u_sl,
                        x0_sl,
                        nsq_sl,
                        pl.m,
                        pl.n,
                        mn,
                        float(self._pack_safety_factor),
                        float(self.eps),
                        OUT_BF16=out_bf16,
                        BLOCK_M=64,
                        BLOCK_N=64,
                        U_PRESCALED=True,
                        num_warps=8,
                    )
                    _COMPILED_EXPERT_NORMUON_KERNELS.setdefault(
                        "_expert_norm_pack_trans_kernel", _expert_norm_pack_trans_kernel
                    )
                else:
                    _expert_norm_pack_contig_kernel[(triton.cdiv(mn, 1024), k)](
                        u_sl,
                        x0_sl,
                        nsq_sl,
                        mn,
                        float(self._pack_safety_factor),
                        float(self.eps),
                        OUT_BF16=out_bf16,
                        BLOCK=1024,
                        U_PRESCALED=True,
                        num_warps=8,
                    )
                    _COMPILED_EXPERT_NORMUON_KERNELS.setdefault(
                        "_expert_norm_pack_contig_kernel", _expert_norm_pack_contig_kernel
                    )

                # Wave-1 Pass 2: Chunked Quintic Newton-Schulz (bmm)
                u_orth = self._run_ns_chunk(sc, k)
                self._apply_triton_item(
                    pl=pl,
                    e0=e0,
                    e1=e1,
                    u_orth=u_orth,
                    sc=sc,
                    scalars_dev=scalars_dev,
                    has_load=has_load,
                    use_w2=False,
                    w2_mod=None,
                )

    def _step_pytorch_group(
        self,
        plans: list[_ExpertBankPlan],
        *,
        lr: float,
        wd_factor: float,
        momentum: float,
        nesterov: bool,
        nesterov_alpha: float,
    ) -> None:
        """Exact vectorized PyTorch reference path (CPU, BF16 params, or `use_triton=False`)."""
        cs = self._fused_clip_scale
        for pl in plans:
            p = pl.param
            if p.grad is None:
                continue
            if p.grad.is_sparse:
                raise RuntimeError("BatchedExpertNorMuon does not support sparse gradients")
            pl.step_count = int(self.state[p].get("step", 0)) + 1
            self.state[p]["step"] = pl.step_count

            owned = pl.owned_experts
            if owned <= 0:
                continue
            # #1311 [P1] #1: Slice `p` directly under `@torch.no_grad()` so `p._version` bumps on update!
            w_owned = p[pl.shard_start : pl.shard_end]
            g_owned = p.grad.detach()[pl.shard_start : pl.shard_end]
            sc = self._get_scratch(pl.device, pl.r, pl.c, owned)

            inv_bc2 = 1.0 / (1.0 - (self.beta2 ** pl.step_count)) if self.normuon else 1.0
            bf16_max = float(torch.finfo(torch.bfloat16).max)
            f32_max = float(torch.finfo(torch.float32).max)

            for e0 in range(0, owned, sc.chunk_size):
                e1 = min(e0 + sc.chunk_size, owned)
                k = e1 - e0
                g_f = g_owned[e0:e1].to(torch.float32)
                if cs is not None:
                    g_f = _safe_scale_tensor(g_f, cs.to(device=pl.device))

                # #1262 [P2] #11: Compute momentum & Nesterov normalization in FP64 so near-FP32-max
                # finite gradients (`~3.4e38`) never overflow to `inf * 0 -> NaN` before narrowing!
                g_f64 = g_f.to(torch.float64)
                m_f64 = pl.M_buf[e0:e1].to(torch.float64) * float(momentum) + g_f64
                m_f32 = torch.where(torch.isfinite(m_f64), m_f64.clamp(-f32_max, f32_max), m_f64).to(torch.float32)
                if pl.M_buf.dtype == torch.bfloat16:
                    m_st = torch.where(torch.isfinite(m_f32), m_f32.clamp(-bf16_max, bf16_max), m_f32)
                    pl.M_buf[e0:e1].copy_(m_st.to(torch.bfloat16))
                else:
                    pl.M_buf[e0:e1].copy_(m_f32)

                if nesterov:
                    u_f64 = (
                        g_f64 + float(momentum) * m_f64
                        if nesterov_alpha == 1.0
                        else g_f64 * float(nesterov_alpha) + float(momentum) * m_f64
                    )
                else:
                    u_f64 = m_f64

                u_c64 = u_f64.mT if pl.transposed else u_f64
                norms = torch.linalg.vector_norm(u_c64, dim=(1, 2), keepdim=True, dtype=torch.float64)
                inv_s64 = torch.where(
                    norms > 0.0,
                    (norms * float(self._pack_safety_factor) + float(self.eps)).reciprocal(),
                    torch.zeros_like(norms),
                )
                sc.X0_buf[:k].copy_((u_c64 * inv_s64).to(sc.ns_dtype))
                u_orth = self._run_ns_chunk(sc, k)
                u_orient = (u_orth.mT if pl.transposed else u_orth).to(torch.float32)

                if self.normuon:
                    assert pl.V_buf is not None
                    red_dim = 2 if pl.norm_row_wise else 1
                    v_mean = u_orient.square().mean(dim=red_dim)  # (k, v_len)
                    v_sl = pl.V_buf[e0:e1]
                    v_new = torch.lerp(v_sl, v_mean, 1.0 - self.beta2)
                    if self._has_load_scales_active:
                        # #1392 [P1] #4a: Preserve `V_buf` on frozen experts (`l_sc == 0.0`) so NaN never persists!
                        l_sc_2d = pl.load_scale_buf[e0:e1].view(k, 1)
                        v_new = torch.where(l_sc_2d > 0.0, v_new, v_sl)
                    v_sl.copy_(v_new)
                    v_hat = v_sl * inv_bc2
                    inv_rms = v_hat.clamp_min(self.normuon_eps).rsqrt()
                    orig_sq = v_mean.sum(dim=-1, keepdim=True)
                    new_sq = (v_mean * (inv_rms * inv_rms)).sum(dim=-1, keepdim=True)
                    ratio = torch.where(
                        orig_sq > 0.0,
                        torch.sqrt(orig_sq / new_sq.clamp_min(1e-30)),
                        torch.ones_like(orig_sq),
                    )
                    scale_vec = inv_rms * ratio
                    if pl.norm_row_wise:
                        u_orient = u_orient * scale_vec.unsqueeze(2)
                    else:
                        u_orient = u_orient * scale_vec.unsqueeze(1)

                # #1359 [P1] #5: Gate `load_scale_buf` strictly on `_has_load_scales_active` (matches Triton path!)
                if self._has_load_scales_active:
                    l_sc_3d = pl.load_scale_buf[e0:e1].view(k, 1, 1)
                    eff_lr_vec: float | torch.Tensor = (lr * pl.scale_factor) * l_sc_3d
                else:
                    l_sc_3d = None
                    eff_lr_vec = lr * pl.scale_factor
                w_sl = w_owned[e0:e1]
                w_orig = w_sl if w_sl.dtype == torch.float32 else w_sl.to(torch.float32)
                w_f = w_orig
                if wd_factor != 1.0:
                    if self.cautious_wd:
                        w_f = w_f * torch.where((u_orient * w_f) > 0.0, wd_factor, 1.0)
                    else:
                        w_f = w_f * wd_factor
                w_new = w_f - eff_lr_vec * u_orient
                if l_sc_3d is not None:
                    w_new = torch.where(l_sc_3d > 0.0, w_new, w_orig)
                if w_sl.dtype == torch.float32:
                    w_sl.copy_(w_new)
                else:
                    w_sl.copy_(w_new.to(w_sl.dtype))

    @staticmethod
    def _bump_param_versions(plans: list[_ExpertBankPlan]) -> None:
        """Bump `p._version` by +1 in O(num_banks) after raw Triton / CUDA Graph writes (#1359 [P0] #4, #1392 [P0] #1).

        IMPORTANT: Passing a 3D Tensor directly to `torch._C._increment_version(p)` iterates `dim=0`
        (1,024 slices/bank -> ~9.5 ms/step!). Passing a Python list to `torch.autograd.graph.increment_version`
        bumps each bank by +1 in ~0.001 ms/step (0-launch, CG-safe).
        """
        updated = [pl.param for pl in plans if pl.owned_experts > 0 and pl.param.grad is not None]
        if updated:
            torch.autograd.graph.increment_version(updated)

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> dict[str, float]:
        if closure is not None:
            with torch.enable_grad():
                closure()

        t0 = time.perf_counter()
        for g_idx, group in enumerate(self.param_groups):
            plans = self._get_or_build_plans(g_idx)
            if not plans:
                continue
            if all(pl.param.grad is None for pl in plans):
                continue

            lr = float(group["lr"])
            base_lr = float(group.get("base_lr", lr))
            wd = float(group["weight_decay"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            nesterov_alpha = float(group.get("nesterov_alpha", 1.0))

            if self.adamc_wd:
                wd_eff = (wd * lr * (lr / base_lr)) if base_lr > 0.0 else 0.0
            else:
                wd_eff = lr * wd
            wd_factor = 1.0 - wd_eff

            # Refresh cached step_count from public optimizer state so explicit state["step"] edits are honored!
            for pl in plans:
                pl.step_count = int(self.state[pl.param].get("step", 0))

            dev0 = plans[0].device
            can_triton = (
                self.use_triton
                and _HAS_TRITON
                and dev0.type == "cuda"
                and (self._fused_clip_scale is None or self._fused_clip_scale.device == dev0)
                and all(
                    pl.device == dev0
                    and pl.param.grad is not None
                    and not pl.param.grad.is_sparse
                    and pl.param.dtype == torch.float32
                    and pl.param.is_contiguous()
                    and pl.param.grad.is_contiguous()
                    and pl.param.grad.dtype in (torch.float32, torch.bfloat16)
                    and pl.v_len <= 8192
                    and (pl.m * pl.n) <= ((1 << 31) - 1024)
                    for pl in plans
                )
            )
            if not can_triton:
                self._step_pytorch_group(
                    plans,
                    lr=lr,
                    wd_factor=wd_factor,
                    momentum=momentum,
                    nesterov=nesterov,
                    nesterov_alpha=nesterov_alpha,
                )
                continue

            # Uniform step count check for CG-safe single `inv_bc2` scalar
            s0 = plans[0].step_count
            if not all(pl.step_count == s0 for pl in plans):
                self._step_pytorch_group(
                    plans,
                    lr=lr,
                    wd_factor=wd_factor,
                    momentum=momentum,
                    nesterov=nesterov,
                    nesterov_alpha=nesterov_alpha,
                )
                continue

            next_step = s0 + 1
            for pl in plans:
                pl.step_count = next_step
                self.state[pl.param]["step"] = next_step
            inv_bc2 = 1.0 / (1.0 - (self.beta2 ** next_step)) if self.normuon else 1.0

            scalars_dev = self._cg_scalars_dev.get(g_idx)
            ring = self._cg_scalar_rings.get(g_idx)
            if scalars_dev is None or scalars_dev.device != dev0:
                scalars_dev = torch.zeros((3,), device=dev0, dtype=torch.float32)
                ring = _EventGuardedPinnedRing(3, torch.float32, dev0)
                self._cg_scalars_dev[g_idx] = scalars_dev
                self._cg_scalar_rings[g_idx] = ring
            assert ring is not None
            ring.copy_to_device((lr, wd_factor, inv_bc2), scalars_dev)

            if self.use_cudagraph:
                cur_stream = torch.cuda.current_stream(device=dev0)
                stream_id = int(cur_stream.cuda_stream)
                cap_stream = None if cur_stream == torch.cuda.default_stream(device=dev0) else cur_stream
                cs = self._fused_clip_scale
                cs_ptr = int(cs.data_ptr()) if (cs is not None and cs.device == dev0) else 0
                cur_key = (
                    tuple((pl.param.data_ptr(), pl.param.grad.data_ptr()) for pl in plans if pl.param.grad is not None),
                    cs_ptr,
                    stream_id,
                    momentum,
                    nesterov,
                    nesterov_alpha,
                    self._has_load_scales_active,
                    self.ns_steps,
                    self.ns_precond,
                    self.cautious_wd,
                    self.wave2_mode,
                    self.syrk_block,
                    bool(torch.backends.cuda.matmul.allow_tf32),
                )
                warm_key = (g_idx, stream_id)
                if warm_key in self._cg_warmed:
                    if g_idx in self._cg_graphs and self._cg_keys.get(g_idx) == cur_key:
                        self._cg_graphs[g_idx].replay()
                        self._bump_param_versions(plans)
                        continue
                    if self._cg_last_keys.get(g_idx) == cur_key and self._cg_capture_count < 8:
                        g_cap = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g_cap, stream=cap_stream):
                            self._launch_triton_group(
                                plans, scalars_dev, momentum, nesterov, nesterov_alpha
                            )
                        self._cg_graphs[g_idx] = g_cap
                        self._cg_keys[g_idx] = cur_key
                        self._cg_capture_count += 1
                        g_cap.replay()
                        self._bump_param_versions(plans)
                        continue

                self._launch_triton_group(plans, scalars_dev, momentum, nesterov, nesterov_alpha)
                self._bump_param_versions(plans)
                self._cg_warmed.add(warm_key)
                self._cg_last_keys[g_idx] = cur_key
            else:
                self._launch_triton_group(plans, scalars_dev, momentum, nesterov, nesterov_alpha)
                self._bump_param_versions(plans)

        self.last_step_timings = {"expert_opt_host_ms": (time.perf_counter() - t0) * 1000.0}
        return self.last_step_timings

    @torch.no_grad()
    def sync_sharded_experts(
        self,
        *,
        all_gather_op: Callable[[torch.Tensor, torch.Tensor], Any] | None = None,
        comm_dtype: torch.dtype | None = None,
    ) -> int:
        """All-gather ZeRO-1 sharded `[E_owned, m, n]` slices across ranks (defaults to `p.dtype` per bank).

        #1197/#1206: NEVER overwrites the owning rank's FP32/native master slice `[shard_start:shard_end]`
        (preserving exact FP32 master weights bit-for-bit even when `comm_dtype=torch.bfloat16`!), awaits
        any async handle returned by `all_gather_op`, and handles uneven `E % world_size != 0` via padded
        `max_owned` gather buffers (#1262 [P2] #1). Returns total elements communicated per rank.
        """
        if self.shard_world_size <= 1:
            return 0
        total_elems = 0
        for g_idx in range(len(self.param_groups)):
            for pl in self._get_or_build_plans(g_idx):
                p = pl.param
                max_owned = (pl.num_experts_total + self.shard_world_size - 1) // self.shard_world_size
                if max_owned <= 0:
                    continue
                dt = p.dtype if comm_dtype is None else comm_dtype
                if pl.owned_experts == max_owned:
                    send = p.data[pl.shard_start : pl.shard_end].to(dt).contiguous()
                else:
                    send = torch.zeros((max_owned, pl.m, pl.n), device=p.device, dtype=dt)
                    if pl.owned_experts > 0:
                        send[: pl.owned_experts].copy_(p.data[pl.shard_start : pl.shard_end].to(dt))
                recv = torch.empty(
                    (self.shard_world_size, max_owned, pl.m, pl.n),
                    device=p.device,
                    dtype=dt,
                )
                if all_gather_op is not None:
                    work = all_gather_op(recv, send)
                    if work is not None and hasattr(work, "wait"):
                        work.wait()
                elif torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.all_gather_into_tensor(recv.view(-1), send.view(-1))
                else:
                    raise RuntimeError("sync_sharded_experts requires distributed init or mock all_gather_op")
                if pl.num_experts_total % self.shard_world_size == 0:
                    recv_v = recv.view(pl.num_experts_total, pl.m, pl.n)
                    if pl.shard_start > 0:
                        p[: pl.shard_start].copy_(recv_v[: pl.shard_start].to(p.dtype))
                    if pl.shard_end < pl.num_experts_total:
                        p[pl.shard_end :].copy_(recv_v[pl.shard_end :].to(p.dtype))
                else:
                    for rk in range(self.shard_world_size):
                        if rk == self.shard_rank:
                            continue
                        rk_start, rk_end, rk_owned = _expert_shard_range(
                            pl.num_experts_total, rk, self.shard_world_size
                        )
                        if rk_owned > 0:
                            p[rk_start:rk_end].copy_(recv[rk, :rk_owned].to(p.dtype))
                total_elems += send.numel()
        return total_elems

    @torch.no_grad()
    def gather_full_precision_experts(
        self,
        *,
        all_gather_op: Callable[[torch.Tensor, torch.Tensor], Any] | None = None,
    ) -> int:
        """Gather exact native-precision (`p.dtype`) expert slices across ranks before rank-0 model checkpointing (#1262 [P1] #6)."""
        return self.sync_sharded_experts(all_gather_op=all_gather_op, comm_dtype=None)

    def state_bytes(self) -> int:
        """Return exact optimizer state memory in bytes (momentum + NorMuon V + scratch)."""
        total = 0
        for g_idx in range(len(self.param_groups)):
            for pl in self._get_or_build_plans(g_idx):
                total += pl.M_buf.numel() * pl.M_buf.element_size()
                if pl.V_buf is not None:
                    total += pl.V_buf.numel() * pl.V_buf.element_size()
                total += pl.load_scale_buf.numel() * pl.load_scale_buf.element_size()
        for sc in self._scratch.values():
            for t in (
                sc.U_buf,
                sc.NormSq_buf,
                sc.X0_buf,
                sc.X1_buf,
                sc.A_buf,
                sc.B_buf,
                sc.D_buf,
                sc.Vmean_buf,
                sc.Scale_buf,
            ):
                total += t.numel() * t.element_size()
            if sc.fp8_scratch is not None:
                for t in sc.fp8_scratch:
                    total += t.numel() * t.element_size()
        return total


# =============================================================================
# 4. `HybridMoEVOSOptimizer` Wrapper & Factory (`hyb_norokls_normuon_v3` + Experts)
# =============================================================================


class HybridMoEVOSOptimizer:
    """Composes `HybridOptimizer` (dense trunk + aux + routers) with an explicit `expert_opt`.

    Drop-in compatible with `second_opt` / `gen9_lossv2_hexa_ab_runner.py` training loops:
      - Unified `param_groups` list so cosine/WSD LR schedulers scale `attn_lr`, `mlp_lr`,
        `expert_lr` (= `mlp_lr`), `router_lr`, and `aux_lr` in exact lockstep!
      - Forwards `set_fused_clip_scale`, `on_precision_switch`, `zero_grad`, `step`,
        `step_async`, `wait_trunk_ready`, `state_dict`, `load_state_dict`, and `close`.
    """

    def __init__(
        self,
        base_opt: Any,
        expert_opt: torch.optim.Optimizer | None,
        moe_partition: MoEVOSParameterPartition,
        *,
        expert_opt_mode: str = "expert_normuon",
    ) -> None:
        self.base_opt = base_opt
        self.expert_opt = expert_opt
        self.moe_partition = moe_partition
        self.expert_opt_mode = str(expert_opt_mode)
        self.matrix_opt = getattr(base_opt, "matrix_opt", None)
        self.aux_opt = getattr(base_opt, "aux_opt", None)
        self.sharding = getattr(base_opt, "sharding", None)
        self.partition = moe_partition.base_partition

        self.param_groups: list[dict[str, Any]] = []
        for g in base_opt.param_groups:
            g.setdefault("base_lr", float(g["lr"]))
            self.param_groups.append(g)
        if expert_opt is not None:
            for g in expert_opt.param_groups:
                g.setdefault("base_lr", float(g["lr"]))
                self.param_groups.append(g)

    def set_profile_timings(self, enabled: bool) -> None:
        fn = getattr(self.base_opt, "set_profile_timings", None)
        if callable(fn):
            fn(enabled)

    def set_fused_clip_scale(self, clip_scale: torch.Tensor | None) -> None:
        fn = getattr(self.base_opt, "set_fused_clip_scale", None)
        if callable(fn):
            fn(clip_scale)
        if self.expert_opt is not None:
            efn = getattr(self.expert_opt, "set_fused_clip_scale", None)
            if callable(efn):
                efn(clip_scale)

    def on_precision_switch(self, *args: Any, **kwargs: Any) -> int:
        fn = getattr(self.base_opt, "on_precision_switch", None)
        res = fn(*args, **kwargs) if callable(fn) else 0
        return int(res) if isinstance(res, int) else 0

    request_refresh = on_precision_switch

    def enable_dual_stream(self, enabled: bool = True) -> None:
        fn = getattr(self.base_opt, "enable_dual_stream", None)
        if callable(fn):
            fn(enabled)

    def wait_trunk_ready(self, *, zero_matrix_grads: bool = False) -> None:
        fn = getattr(self.base_opt, "wait_trunk_ready", None)
        if callable(fn):
            fn(zero_matrix_grads=zero_matrix_grads)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base_opt.zero_grad(set_to_none=set_to_none)
        if self.expert_opt is not None:
            self.expert_opt.zero_grad(set_to_none=set_to_none)

    def zero_grad_aux_only(self, set_to_none: bool = True) -> None:
        fn = getattr(self.base_opt, "zero_grad_aux_only", None)
        if callable(fn):
            fn(set_to_none=set_to_none)
        # #903 [P1] #8: `step_async` already consumed expert grads on calling stream; clear them here too!
        if self.expert_opt is not None:
            self.expert_opt.zero_grad(set_to_none=set_to_none)

    def close(self) -> None:
        fn = getattr(self.base_opt, "close", None)
        if callable(fn):
            fn()

    @torch.no_grad()
    def update_expert_load_counts(
        self,
        model: nn.Module,
        *,
        ddp_all_reduce: bool = False,
        all_reduce_fn: Callable[[torch.Tensor], Any] | None = None,
    ) -> None:
        """Forward each MoE block's accumulated (and optional DDP-global) real expert counts to `BatchedExpertNorMuon`.

        #1197/#1206 + #1262 [P1] #2 + #1254 [P2] #4:
          - Reads strictly `_pending_counts` (NEVER falls back to `last_real_counts`/`last_counts`, preventing
            stale eval-forward contamination!).
          - Under distributed reduction (`use_dist`), ALWAYS packs a deterministic static config-sized int64
            buffer across ALL MoE layers (zero-filling any layer whose `_pending_counts is None`) so ranks
            never deadlock or misalign on empty/skipped microbatches, without mutating `_pending_counts`.
          - Clones detached counts on single-rank so `last_global_real_counts` never aliases `_pending_counts`.
        """
        if not isinstance(self.expert_opt, BatchedExpertNorMuon):
            return
        if self.expert_opt.load_damping_power <= 0.0 and not self.expert_opt.zero_count_freeze:
            return
        # #988 [P1] #1 / #990: Use `iter_moe_ffn_modules` (never `unwrap_vos_model` on blocks/MLPs!).
        from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import iter_moe_ffn_modules

        use_dist = bool(
            all_reduce_fn is not None
            or (
                ddp_all_reduce
                and torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and torch.distributed.get_world_size() > 1
            )
        )

        entries: list[tuple[nn.Module, nn.Module, torch.Tensor | None, tuple[int, ...], torch.device]] = []
        for _, mlp in iter_moe_ffn_modules(model):
            experts = getattr(mlp, "experts", None)
            if experts is None:
                continue
            w1_p = getattr(experts, "w1", None)
            w2_p = getattr(experts, "w2", None)
            ref_p = w1_p if isinstance(w1_p, nn.Parameter) else (w2_p if isinstance(w2_p, nn.Parameter) else None)
            if ref_p is None:
                continue
            pend = getattr(mlp, "_pending_counts", None)
            n_real_attr = getattr(mlp, "n_real", None)
            if pend is not None:
                counts: torch.Tensor | None = (
                    pend[..., : int(n_real_attr)]
                    if (n_real_attr is not None and pend.shape[-1] > int(n_real_attr))
                    else pend
                )
                shape = tuple(counts.shape)
                dev_e = counts.device
            else:
                counts = None
                num_g = getattr(mlp, "groups", getattr(mlp, "num_groups", None))
                if num_g is not None and n_real_attr is not None:
                    shape = (int(num_g), int(n_real_attr))
                elif n_real_attr is not None:
                    shape = (int(n_real_attr),)
                elif hasattr(mlp, "num_experts"):
                    shape = (int(getattr(mlp, "num_experts")),)
                else:
                    shape = (int(ref_p.shape[0]),)
                dev_e = ref_p.device
            if use_dist or counts is not None:
                entries.append((mlp, experts, counts, shape, dev_e))

        if not entries:
            return

        resolved_counts: list[torch.Tensor | None] = [c for _, _, c, _, _ in entries]
        if use_dist:
            # Pack ALL layers' deterministic int64 counts per device into ONE contiguous collective (#1262 [P1] #2)!
            by_dev: dict[torch.device, list[int]] = {}
            for idx_e, (_, _, _, _, dev_e) in enumerate(entries):
                by_dev.setdefault(dev_e, []).append(idx_e)
            for dev_e, idxs in by_dev.items():
                flats = [
                    (
                        entries[i][2].detach().reshape(-1).to(device=dev_e, dtype=torch.int64)
                        if entries[i][2] is not None
                        else torch.zeros((math.prod(entries[i][3]),), device=dev_e, dtype=torch.int64)
                    )
                    for i in idxs
                ]
                packed = torch.cat(flats, dim=0).contiguous()
                if all_reduce_fn is not None:
                    work = all_reduce_fn(packed)
                    if work is not None and hasattr(work, "wait"):
                        work.wait()
                else:
                    torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
                off = 0
                for i, fl in zip(idxs, flats):
                    n_el = fl.numel()
                    g_c = packed[off : off + n_el].view(entries[i][3]).clone()
                    resolved_counts[i] = g_c
                    entries[i][0].last_global_real_counts = g_c  # type: ignore[attr-defined]
                    off += n_el

        for (mlp, experts, _, _, _), counts_use in zip(entries, resolved_counts):
            if counts_use is None:
                continue
            if not use_dist:
                mlp.last_global_real_counts = counts_use.detach().clone()  # type: ignore[attr-defined]
            for nm in ("w1", "w2"):
                p = getattr(experts, nm, None)
                if isinstance(p, nn.Parameter):
                    self.expert_opt.set_expert_counts(p, counts_use)

    @torch.no_grad()
    def gather_full_precision_experts(
        self,
        *,
        all_gather_op: Callable[[torch.Tensor, torch.Tensor], Any] | None = None,
    ) -> int:
        """Gather exact full-precision sharded expert slices across ranks before rank-0 model checkpointing (#1262 [P1] #6)."""
        if isinstance(self.expert_opt, BatchedExpertNorMuon) and self.expert_opt.shard_world_size > 1:
            return self.expert_opt.gather_full_precision_experts(all_gather_op=all_gather_op)
        return 0

    def step(
        self,
        *,
        expert_all_gather_op: Callable[[torch.Tensor, torch.Tensor], Any] | None = None,
    ) -> dict[str, float]:
        t_base = self.base_opt.step()
        out = dict(t_base) if isinstance(t_base, dict) else {}
        if self.expert_opt is not None:
            t_exp = self.expert_opt.step()
            if isinstance(t_exp, dict):
                out.update(t_exp)
            # #903 [P0] #1: Immediately synchronize ZeRO-1 sharded expert slices across ranks in exact p.dtype!
            if isinstance(self.expert_opt, BatchedExpertNorMuon) and self.expert_opt.shard_world_size > 1:
                self.expert_opt.sync_sharded_experts(all_gather_op=expert_all_gather_op, comm_dtype=None)
        return out

    def step_async(
        self,
        *,
        ema: Any | None = None,
        ema_step: int | None = None,
        ema_progress: float | None = None,
        ema_prox_gamma: float = 0.0,
        defer_trunk_wait: bool = False,
        expert_all_gather_op: Callable[[torch.Tensor, torch.Tensor], Any] | None = None,
    ) -> Callable[[], dict[str, float]]:
        # Step & synchronize sharded experts BEFORE EMA update so every rank's EMA sees complete expert weights!
        exp_timings: dict[str, float] = {}
        if self.expert_opt is not None:
            t_exp = self.expert_opt.step()
            if isinstance(t_exp, dict):
                exp_timings = dict(t_exp)
            if isinstance(self.expert_opt, BatchedExpertNorMuon) and self.expert_opt.shard_world_size > 1:
                self.expert_opt.sync_sharded_experts(all_gather_op=expert_all_gather_op, comm_dtype=None)
        if hasattr(self.base_opt, "step_async"):
            resolve_base = self.base_opt.step_async(
                ema=ema,
                ema_step=ema_step,
                ema_progress=ema_progress,
                ema_prox_gamma=ema_prox_gamma,
                defer_trunk_wait=defer_trunk_wait,
            )

            def _resolve() -> dict[str, float]:
                d = dict(resolve_base())
                d.update(exp_timings)
                return d

            return _resolve

        t_base = self.base_opt.step()
        if ema is not None and ema_step is not None and float(ema_prox_gamma) <= 0.0:
            if ema_progress is not None:
                try:
                    ema.update(ema_step, progress=ema_progress)
                except TypeError:
                    ema.update(ema_step)
            else:
                ema.update(ema_step)

        def _resolve_sync() -> dict[str, float]:
            d = dict(t_base) if isinstance(t_base, dict) else {}
            d.update(exp_timings)
            return d

        return _resolve_sync

    def _collect_leaf_optimizers(self) -> list[torch.optim.Optimizer]:
        leaves: list[torch.optim.Optimizer] = []
        seen: set[int] = set()

        def _walk(obj: Any) -> None:
            if obj is None or id(obj) in seen:
                return
            seen.add(id(obj))
            if isinstance(obj, torch.optim.Optimizer):
                leaves.append(obj)
            for attr in (
                "base_opt",
                "matrix_opt",
                "aux_opt",
                "expert_opt",
                "attn_opt",
                "mlp_opt",
                "aux_adam_opt",
                "adam_opt",
                "aux_conv_opt",
                "normuon_opt",
                "okls_opt",
            ):
                child = getattr(obj, attr, None)
                if child is not None:
                    _walk(child)
            for attr in ("sub_optimizers", "optimizers"):
                seq = getattr(obj, attr, None)
                if isinstance(seq, (list, tuple)):
                    for item in seq:
                        _walk(item)

        _walk(self)
        return leaves

    def state_dict(self) -> dict[str, Any]:
        if hasattr(self.base_opt, "state_dict") and callable(self.base_opt.state_dict):
            base_sd: Any = self.base_opt.state_dict()
        else:
            mat_sd = (
                self.matrix_opt.state_dict()
                if (self.matrix_opt is not None and hasattr(self.matrix_opt, "state_dict"))
                else None
            )
            aux_sd = None
            if self.aux_opt is not None:
                if hasattr(self.aux_opt, "state_dict"):
                    aux_sd = self.aux_opt.state_dict()
                elif hasattr(self.aux_opt, "sub_optimizers"):
                    aux_sd = {"sub_optimizers": [s.state_dict() for s in self.aux_opt.sub_optimizers]}
            base_sd = {"matrix_opt": mat_sd, "aux_opt": aux_sd}
        return {
            "base_opt": base_sd,
            "expert_opt": self.expert_opt.state_dict() if self.expert_opt is not None else None,
            "expert_opt_mode": self.expert_opt_mode,
        }

    def load_state_dict(
        self,
        state: dict[str, Any],
        *,
        allow_legacy_missing_owned_weights: bool = False,
    ) -> None:
        saved_mode = state.get("expert_opt_mode")
        if saved_mode is not None and str(saved_mode) != self.expert_opt_mode:
            raise ValueError(
                f"Checkpoint expert_opt_mode={saved_mode!r} does not match optimizer {self.expert_opt_mode!r}"
            )
        # #1262 [P2] #6 + #1392 [P1] #5b: Validate `expert_opt` state (and reject missing/None `expert_opt`
        # on sharded `world > 1`!) BEFORE mutating `base_opt` so rejected checkpoints NEVER partially load!
        exp_sd = state.get("expert_opt")
        if self.expert_opt is not None:
            sh_world = int(getattr(self.expert_opt, "shard_world_size", 1))
            if sh_world > 1 and not isinstance(exp_sd, dict):
                raise ValueError(
                    "Refusing to load HybridMoEVOSOptimizer checkpoint with missing/non-dict 'expert_opt' "
                    f"into sharded expert optimizer (shard_world_size={sh_world})"
                )
        if self.expert_opt is not None and exp_sd is not None:
            val_fn = getattr(self.expert_opt, "validate_state_dict", None)
            if callable(val_fn):
                try:
                    val_fn(exp_sd, allow_legacy_missing_owned_weights=allow_legacy_missing_owned_weights)
                except TypeError:
                    val_fn(exp_sd)
            elif isinstance(exp_sd, dict) and "param_groups" in exp_sd:
                saved_eg = exp_sd["param_groups"]
                if not isinstance(saved_eg, list) or len(saved_eg) != len(self.expert_opt.param_groups):
                    raise ValueError(
                        f"Checkpoint expert_opt param_groups count mismatch vs live {len(self.expert_opt.param_groups)}"
                    )
                for sg_e, lg_e in zip(saved_eg, self.expert_opt.param_groups, strict=True):
                    if not isinstance(sg_e, dict) or len(sg_e.get("params", ())) != len(lg_e["params"]):
                        raise ValueError("Checkpoint expert_opt param count mismatch within parameter group")
        # #903 [P1] #5: Snapshot leaf param_group dict objects before loading so wrapper/scheduler refs stay live!
        leaves = self._collect_leaf_optimizers()
        saved_leaf_groups = {id(leaf): list(leaf.param_groups) for leaf in leaves}

        base_sd = state["base_opt"]
        if hasattr(self.base_opt, "load_state_dict") and callable(self.base_opt.load_state_dict):
            self.base_opt.load_state_dict(base_sd)
        elif isinstance(base_sd, dict):
            if self.matrix_opt is not None and base_sd.get("matrix_opt") is not None:
                self.matrix_opt.load_state_dict(base_sd["matrix_opt"])
            aux_sd = base_sd.get("aux_opt")
            if self.aux_opt is not None and aux_sd is not None:
                if hasattr(self.aux_opt, "load_state_dict"):
                    self.aux_opt.load_state_dict(aux_sd)
                elif hasattr(self.aux_opt, "sub_optimizers") and isinstance(aux_sd, dict):
                    for s, sd_i in zip(self.aux_opt.sub_optimizers, aux_sd.get("sub_optimizers", [])):
                        s.load_state_dict(sd_i)
        if self.expert_opt is not None and exp_sd is not None:
            if isinstance(self.expert_opt, BatchedExpertNorMuon):
                self.expert_opt.load_state_dict(
                    exp_sd, allow_legacy_missing_owned_weights=allow_legacy_missing_owned_weights
                )
            else:
                self.expert_opt.load_state_dict(exp_sd)

        for leaf in leaves:
            old_groups = saved_leaf_groups[id(leaf)]
            if len(old_groups) == len(leaf.param_groups):
                for original, restored in zip(old_groups, leaf.param_groups, strict=True):
                    if original is not restored:
                        original.clear()
                        original.update(restored)
                leaf.param_groups[:] = old_groups


def _is_bool_like(val: Any) -> bool:
    """Return True for Python `bool`, `numpy.bool_`/bool arrays, and `torch.bool` tensors (#1359 [P2])."""
    if isinstance(val, bool):
        return True
    if isinstance(val, torch.Tensor) and val.dtype == torch.bool:
        return True
    dt = getattr(val, "dtype", None)
    if dt is not None and getattr(dt, "kind", None) == "b":
        return True
    return False


def create_moe_vos_optimizer(
    model: nn.Module,
    *,
    optimizer_name: str = "hyb_norokls_normuon_v3",
    expert_opt_mode: str = "expert_normuon",
    lr: float = 0.030,
    mlp_lr: float = 1.05e-3,
    mlp_wd: float = 0.043,
    attn_wd: float = 0.015,
    aux_lr: float = 9.0e-4,
    embed_weight_decay: float = 0.020,
    router_lr: float | None = None,
    router_wd: float = 0.0,
    router_eps: float | None = None,
    expert_adamw_lr: float | None = None,
    expert_adamw_wd: float | None = None,
    aux_conv_lr: float = 1.0e-3,
    aux_conv_wd: float = 0.030,
    aux_corr_lr_scale: float = 1.5,
    nesterov_alpha: float = 0.5,
    mlp_ns_mode: str = "polar_express",
    mlp_ns_steps: int = 6,
    mlp_ns_precond: str = "specnorm",
    expert_momentum_dtype: torch.dtype = torch.float32,
    expert_chunk_size: int | None = None,
    expert_wave2_mode: str = "auto",
    expert_use_cudagraph: bool = True,
    expert_load_damping_power: float = 0.0,
    expert_zero_count_freeze: bool = False,
    sharding: ShardingPlan | None = None,
    shard_optimizer: bool = False,
    shard_rank: int = 0,
    shard_world_size: int = 1,
    extra_kwargs: dict[str, Any] | None = None,
) -> HybridMoEVOSOptimizer:
    """Build zero-confound `hyb_norokls_normuon_v3` + explicit MoE router + expert bank optimizer."""
    # #1262 [P2] #5 + #1312 [P2] + #1359 [P2]: Eagerly validate `router_lr` & `router_eps` even on dense `V0` (0 router params)!
    if router_lr is not None:
        if _is_bool_like(router_lr):
            raise ValueError(f"router_lr must be a finite float >= 0, got bool {router_lr!r}")
        r_lr_chk = float(router_lr)
        if not (math.isfinite(r_lr_chk) and r_lr_chk >= 0.0):
            raise ValueError(f"router_lr must be finite and >= 0, got {router_lr!r}")
    if router_eps is not None:
        if _is_bool_like(router_eps):
            raise ValueError(f"router_eps must be a positive finite float, got bool {router_eps!r}")
        r_eps_chk = float(router_eps)
        if not (math.isfinite(r_eps_chk) and r_eps_chk > 0.0):
            raise ValueError(f"router_eps must be positive and finite, got {router_eps!r}")

    from second_opt.train import OPTIMIZER_REGISTRY, discover_external_optimizers

    discover_external_optimizers()
    moe_part = partition_moe_vos_model(model)

    opt_kw: dict[str, Any] = {
        "attn_lr": float(lr),
        "attn_wd": float(attn_wd),
        "mlp_lr": float(mlp_lr),
        "mlp_wd": float(mlp_wd),
        "aux_conv_lr": float(aux_conv_lr),
        "aux_conv_wd": float(aux_conv_wd),
        "aux_corr_lr_scale": float(aux_corr_lr_scale),
        "nesterov_alpha": float(nesterov_alpha),
        "mlp_ns_mode": str(mlp_ns_mode),
        "mlp_ns_steps": int(mlp_ns_steps),
        "mlp_ns_precond": str(mlp_ns_precond),
    }
    if extra_kwargs:
        opt_kw.update(extra_kwargs)

    builder = OPTIMIZER_REGISTRY[optimizer_name.lower()]
    base_opt = builder(
        moe_part.base_partition,
        sharding,
        lr=float(lr),
        aux_lr=float(aux_lr),
        weight_decay=float(attn_wd),
        embed_weight_decay=float(embed_weight_decay),
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=bool(shard_optimizer),
        kwargs=opt_kw,
    )

    # Inject ALL MoE routers (GMoE 3D & LatentMoE 2D) into ONE identical AdamW group inside `aux_opt`!
    # #967/#968: Default `router_wd=0.0` across ALL MoE variants (LatentMoE & GMoE alike) so low-SNR
    # routers never collapse under weight decay!
    if moe_part.moe_router_params:
        r_lr = float(aux_lr if router_lr is None else router_lr)
        r_wd = float(0.0 if router_wd is None else router_wd)
        router_group: dict[str, Any] = {
            "params": [p for _, p in moe_part.moe_router_params],
            "lr": r_lr,
            "base_lr": r_lr,
            "weight_decay": r_wd,
            "group_name": "aux_moe_router",
            "is_aux": True,
        }
        if router_eps is not None:
            r_eps = float(router_eps)
            if not (math.isfinite(r_eps) and r_eps > 0.0):
                raise ValueError(f"router_eps must be positive and finite, got {router_eps!r}")
            router_group["eps"] = r_eps
        # Attach directly onto underlying CautiousAdamW / AdamW inside `aux_opt` (`_CompositeAuxOptimizer` or Optimizer)
        target_aux = base_opt.aux_opt
        adam_sub = getattr(target_aux, "aux_adam_opt", getattr(target_aux, "adam_opt", None))
        if adam_sub is not None and hasattr(adam_sub, "add_param_group"):
            adam_sub.add_param_group(router_group)
            # Keep _CompositeAuxOptimizer.param_groups & HybridOptimizer.param_groups in sync
            new_grp = adam_sub.param_groups[-1]
            if hasattr(target_aux, "param_groups") and new_grp not in target_aux.param_groups:
                target_aux.param_groups.append(new_grp)
            if new_grp not in base_opt.param_groups:
                base_opt.param_groups.append(new_grp)
        elif target_aux is not None and hasattr(target_aux, "add_param_group"):
            target_aux.add_param_group(router_group)
            new_grp = target_aux.param_groups[-1]
            if new_grp not in base_opt.param_groups:
                base_opt.param_groups.append(new_grp)
        else:
            raise RuntimeError("Could not attach aux_moe_router group to base_opt.aux_opt")

    # Build dedicated optimizer for 3D stacked expert banks (`expert_normuon` vs `expert_adamw`)
    # #903 [P1] #9: Resolve effective MLP recipe from `opt_kw` (after `extra_kwargs`) so dense MLPs and experts match!
    eff_mlp_lr = float(opt_kw["mlp_lr"])
    eff_mlp_wd = float(opt_kw["mlp_wd"])
    eff_ns_mode = str(opt_kw["mlp_ns_mode"])
    eff_ns_steps = int(opt_kw["mlp_ns_steps"])
    eff_ns_precond = str(opt_kw["mlp_ns_precond"])
    eff_momentum = float(opt_kw.get("mlp_momentum", 0.95))
    eff_beta2 = float(opt_kw.get("mlp_beta2", 0.95))
    eff_nesterov = bool(opt_kw.get("mlp_nesterov", True))
    eff_nesterov_alpha = float(opt_kw.get("mlp_nesterov_alpha", opt_kw["nesterov_alpha"]))
    eff_cautious_wd = bool(opt_kw.get("mlp_cautious_wd", opt_kw.get("cautious_wd", True)))
    eff_adamc_wd = bool(opt_kw.get("mlp_adamc_wd", opt_kw.get("adamc_wd", True)))

    mode = str(expert_opt_mode).strip().lower()
    expert_opt: torch.optim.Optimizer | None = None
    if moe_part.expert_bank_params:
        exp_params = [s.param for s in moe_part.expert_bank_params]
        if mode in ("expert_normuon", "normuon", "batched_normuon"):
            expert_opt = BatchedExpertNorMuon(
                [
                    {
                        "params": exp_params,
                        "lr": eff_mlp_lr,
                        "base_lr": eff_mlp_lr,
                        "weight_decay": eff_mlp_wd,
                        "group_name": "expert_bank_normuon",
                        "is_aux": False,
                    }
                ],
                lr=eff_mlp_lr,
                momentum=eff_momentum,
                beta2=eff_beta2,
                nesterov=eff_nesterov,
                nesterov_alpha=eff_nesterov_alpha,
                weight_decay=eff_mlp_wd,
                ns_mode=eff_ns_mode,
                ns_steps=eff_ns_steps,
                ns_precond=eff_ns_precond,
                scale_mode="mup_okls",
                mup_gamma=0.5,
                mup_d_ref=2048,
                normuon=True,
                normuon_eps=1e-10,
                normuon_axis="long",
                cautious_wd=eff_cautious_wd,
                adamc_wd=eff_adamc_wd,
                momentum_dtype=expert_momentum_dtype,
                chunk_size=None if expert_chunk_size is None else int(expert_chunk_size),
                wave2_mode=str(expert_wave2_mode),
                use_cudagraph=bool(expert_use_cudagraph),
                load_damping_power=float(expert_load_damping_power),
                zero_count_freeze=bool(expert_zero_count_freeze),
                shard_rank=int(shard_rank),
                shard_world_size=int(shard_world_size),
            )
        elif mode in ("expert_adamw", "adamw", "cautious_adamw"):
            e_lr = float(aux_lr if expert_adamw_lr is None else expert_adamw_lr)
            e_wd = float(embed_weight_decay if expert_adamw_wd is None else expert_adamw_wd)
            is_cuda = all(p.is_cuda for p in exp_params)
            if mode == "cautious_adamw":
                from second_opt.optimizers.common import CautiousAdamW

                expert_opt = CautiousAdamW(
                    [
                        {
                            "params": exp_params,
                            "lr": e_lr,
                            "base_lr": e_lr,
                            "weight_decay": e_wd,
                            "group_name": "expert_bank_cautious_adamw",
                            "is_aux": False,
                        }
                    ],
                    lr=e_lr,
                    betas=(0.9, 0.95),
                    eps=1e-8,
                    weight_decay=e_wd,
                )
            else:
                expert_opt = torch.optim.AdamW(
                    [
                        {
                            "params": exp_params,
                            "lr": e_lr,
                            "base_lr": e_lr,
                            "weight_decay": e_wd,
                            "group_name": "expert_bank_adamw",
                            "is_aux": False,
                        }
                    ],
                    lr=e_lr,
                    betas=(0.9, 0.95),
                    eps=1e-8,
                    weight_decay=e_wd,
                    fused=is_cuda,
                )
        else:
            raise ValueError(
                f"Unknown expert_opt_mode {expert_opt_mode!r}; expected 'expert_normuon', 'expert_adamw', or 'cautious_adamw'"
            )

    return HybridMoEVOSOptimizer(
        base_opt=base_opt,
        expert_opt=expert_opt,
        moe_partition=moe_part,
        expert_opt_mode=mode,
    )


# =============================================================================
# 5. Expert Optimizer Scaling Benchmark (`554M` & `1.02B` — `#827` / `#829`)
# =============================================================================


def benchmark_expert_optimizers(
    *,
    num_layers: int = 7,
    num_experts: int = 512,
    m: int = 256,
    n: int = 256,
    warmup: int = 5,
    iters: int = 20,
    device: str = "cuda",
    chunk_size: int = 512,
    ns_steps: int = 6,
    ns_mode: str = "polar_express",
    ns_precond: str = "specnorm",
    shard_world_size: int = 1,
) -> dict[str, Any]:
    """Micro-benchmark `BatchedExpertNorMuon` (FP32/BF16 mom, eager/CG) vs `AdamW(fused=True)` on stacked experts."""
    dev = torch.device(device)
    total_params = num_layers * 2 * num_experts * m * n
    num_matrices = num_layers * 2 * num_experts

    def _make_banks() -> list[nn.Parameter]:
        banks: list[nn.Parameter] = []
        for _ in range(num_layers):
            w1 = nn.Parameter(torch.randn(num_experts, m, n, device=dev, dtype=torch.float32) * 0.02)
            w2 = nn.Parameter(torch.randn(num_experts, n, m, device=dev, dtype=torch.float32) * 0.02)
            w1.grad = torch.randn_like(w1) * 0.01
            w2.grad = torch.randn_like(w2) * 0.01
            banks.extend([w1, w2])
        return banks

    def _time_opt(name: str, builder: Callable[[list[nn.Parameter]], torch.optim.Optimizer]) -> dict[str, Any]:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            mem0 = torch.cuda.memory_allocated(dev)
        else:
            mem0 = 0
        banks = _make_banks()
        opt = builder(banks)
        for _ in range(warmup):
            opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            for _ in range(iters):
                opt.step()
            end_ev.record()
            torch.cuda.synchronize(dev)
            ms = float(start_ev.elapsed_time(end_ev)) / max(iters, 1)
            mem_after = torch.cuda.memory_allocated(dev) - mem0
            peak_mem = torch.cuda.max_memory_allocated(dev) - mem0
        else:
            t0 = time.perf_counter()
            for _ in range(iters):
                opt.step()
            ms = (time.perf_counter() - t0) * 1000.0 / max(iters, 1)
            mem_after = 0
            peak_mem = 0
        state_bytes = opt.state_bytes() if isinstance(opt, BatchedExpertNorMuon) else (
            sum(
                t.numel() * t.element_size()
                for st in opt.state.values()
                for t in st.values()
                if isinstance(t, torch.Tensor)
            )
        )
        cg_caps = getattr(opt, "_cg_capture_count", 0)
        del opt, banks
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "name": name,
            "step_ms": round(ms, 4),
            "proj_8gpu_zero1_ms": round(ms / 8.0, 4) if shard_world_size == 1 else round(ms, 4),
            "state_gib": round(state_bytes / (1024**3), 4),
            "alloc_gib": round(mem_after / (1024**3), 4),
            "peak_gib": round(peak_mem / (1024**3), 4),
            "cg_captures": int(cg_caps),
        }

    results: list[dict[str, Any]] = []
    results.append(
        _time_opt(
            "adamw_fused_fp32",
            lambda ps: torch.optim.AdamW(ps, lr=9e-4, betas=(0.9, 0.95), weight_decay=0.02, fused=(dev.type == "cuda")),
        )
    )
    results.append(
        _time_opt(
            f"w1_normuon_fp32mom_eager_ns{ns_steps}",
            lambda ps: BatchedExpertNorMuon(
                ps,
                lr=1.05e-3,
                weight_decay=0.043,
                ns_mode=ns_mode,
                ns_steps=ns_steps,
                ns_precond=ns_precond,
                momentum_dtype=torch.float32,
                chunk_size=chunk_size,
                use_cudagraph=False,
                wave2_mode="off",
                shard_world_size=shard_world_size,
            ),
        )
    )
    if dev.type == "cuda":
        results.append(
            _time_opt(
                "w1_normuon_bf16mom_cg_aol5",
                lambda ps: BatchedExpertNorMuon(
                    ps,
                    lr=1.05e-3,
                    weight_decay=0.043,
                    ns_mode="polar_express_aol5",
                    ns_steps=5,
                    ns_precond="aol",
                    momentum_dtype=torch.bfloat16,
                    chunk_size=chunk_size,
                    use_cudagraph=True,
                    wave2_mode="off",
                    shard_world_size=shard_world_size,
                ),
            )
        )
        results.append(
            _time_opt(
                "w2_bmm_poly_bf16mom_cg_ns6_c2048",
                lambda ps: BatchedExpertNorMuon(
                    ps,
                    lr=1.05e-3,
                    weight_decay=0.043,
                    ns_mode=ns_mode,
                    ns_steps=ns_steps,
                    ns_precond=ns_precond,
                    momentum_dtype=torch.bfloat16,
                    chunk_size=2048,
                    use_cudagraph=True,
                    wave2_mode="bmm_poly",
                    shard_world_size=shard_world_size,
                ),
            )
        )
        results.append(
            _time_opt(
                "w2_bmm_poly_bf16mom_cg_aol5_c2048",
                lambda ps: BatchedExpertNorMuon(
                    ps,
                    lr=1.05e-3,
                    weight_decay=0.043,
                    ns_mode="polar_express_aol5",
                    ns_steps=5,
                    ns_precond="aol",
                    momentum_dtype=torch.bfloat16,
                    chunk_size=2048,
                    use_cudagraph=True,
                    wave2_mode="bmm_poly",
                    shard_world_size=shard_world_size,
                ),
            )
        )
        results.append(
            _time_opt(
                "w2_bmm_bf16mom_cg_aol5_c2048",
                lambda ps: BatchedExpertNorMuon(
                    ps,
                    lr=1.05e-3,
                    weight_decay=0.043,
                    ns_mode="polar_express_aol5",
                    ns_steps=5,
                    ns_precond="aol",
                    momentum_dtype=torch.bfloat16,
                    chunk_size=2048,
                    use_cudagraph=True,
                    wave2_mode="bmm",
                    shard_world_size=shard_world_size,
                ),
            )
        )
        results.append(
            _time_opt(
                "w2_bmm_w3poly_bf16mom_cg_aol5_c2048",
                lambda ps: BatchedExpertNorMuon(
                    ps,
                    lr=1.05e-3,
                    weight_decay=0.043,
                    ns_mode="polar_express_aol5",
                    ns_steps=5,
                    ns_precond="aol",
                    momentum_dtype=torch.bfloat16,
                    chunk_size=2048,
                    use_cudagraph=True,
                    wave2_mode="bmm_w3poly",
                    shard_world_size=shard_world_size,
                ),
            )
        )
        results.append(
            _time_opt(
                "w2_syrk_bf16mom_cg_aol5_c2048",
                lambda ps: BatchedExpertNorMuon(
                    ps,
                    lr=1.05e-3,
                    weight_decay=0.043,
                    ns_mode="polar_express_aol5",
                    ns_steps=5,
                    ns_precond="aol",
                    momentum_dtype=torch.bfloat16,
                    chunk_size=2048,
                    use_cudagraph=True,
                    wave2_mode="bf16_syrk",
                    shard_world_size=shard_world_size,
                ),
            )
        )

    return {
        "config": {
            "num_layers": num_layers,
            "num_experts": num_experts,
            "m": m,
            "n": n,
            "total_expert_params": total_params,
            "total_expert_params_m": round(total_params / 1e6, 2),
            "num_matrices": num_matrices,
            "chunk_size": chunk_size,
            "shard_world_size": shard_world_size,
            "device": str(dev),
        },
        "results": results,
    }
