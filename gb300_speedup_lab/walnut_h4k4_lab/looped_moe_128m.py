#!/usr/bin/env python3
"""Walnut Requests #3 & #4 — 128M-Active `SlimB+IC2` + `H4-K4` Untied-Router Looped MoE (`[L6, L7]`, `K=2`)
vs Lightweight `K=2..3` Query/Mask-Token Iterative Refinement (`QueryMaskRefinerLoop`).

Faithful `128M`-active scaled twin of Walnut's `964.5M / 398.2M` (`2.42x`) `SlimB+IC2` + `H4-K4`
(`gmoe_layer_indices=(4, 5, 6, 7)`):
  - Trunk geometry: `D=1024, d_ff=5120, kernel_groups=128, L=8, 2H:2G:4A`
    (`layer_pattern = ('H', 'G', 'A', 'A', 'H', 'G', 'A', 'A')`).
  - Dense blocks `[0, 1, 2, 3]` (`VOSMLP` ReLU^2, `d_ff=5120`) + MoE blocks `[4, 5, 6, 7]`
    (`VideoGroupedMoE` SwiGLU: `G=4, d_g=256, N'=64, k'=4, F=256, I_s=1792`, DeepSeek-V3
    `score="sigmoid", norm_topk=True, bias_mode="prop", bias_clip=0.40, routed_scale=4.0`,
    calibrated `w2_mult=1.35` -> `1.01x` Step-0 Merged/Shared balance, N-centered `router_z_loss_coef=1e-4`).
  - Exact `128M` parameter scaling (verified on meta device):
    - `h4k4_untied_8l`:        `317.13M` total / `128.39M` active (`2.47x` — mirrors Walnut `2.42x`!).
    - `h4k4_loop_l67_k2_*`:    `317.27M` total / `128.52M` unique active (`158.54M` 10L compute-active),
      with untied `router_w[k]`, `route_bias[k]`, `RMSNorm[k]`, `q_norm_w/k_norm_w[k]`, and `amax_ring[k]`.
    - `h4k4_tied_2to4_8l`:     `216.47M` total / `128.39M` active (`1.69x`, `2x` denser expert grads).
    - `h4k4_query_mask_k3`:    `319.05M` total / `130.31M` active (`+1.92M` params, `<1%` trunk FLOPs,
      weight-tied `K=3` loop over `Q=16` object+distractor queries + coarse mask, doubling as `O(1)` online video state).
    - `h4k4_query_mask_k2`:    Same lightweight query/mask refiner with `K=2` iterations.

Supports all 7 Walnut Requests #3 & #4 experimental arms with ZERO edits to `b300_400m_scratch/` or `hyena_attn_128m/`:
  1. `h4k4_untied_8l`         : Standard untied 8L `H4-K4` (`[4, 5, 6, 7]`) baseline.
  2. `h4k4_loop_l67_k2_bptt`  : Deeper 10L (`[L6, L7]` looped `K=2` = 6 effective MoE layers), full BPTT across loops.
  3. `h4k4_loop_l67_k2_prog`  : Progressive Loop Activation (`K=1 -> K=2` at `--loop-start-frac`, exact `0.00e+00` switchover).
  4. `h4k4_loop_l67_k2_detach`: Detached-State / Phantom-Grad (`x^(1).detach()` + `x_anc.detach()` + `v0.detach()` between loops).
  5. `h4k4_tied_2to4_8l`      : Same-depth 8L `2->4` weight-tied MoE (`experts.{w1,w2}` tied `L4<->L6` & `L5<->L7`; all routers/biases/norms/shared/proj/merge/mixers untied).
  6. `h4k4_query_mask_k3`     : Lightweight `K=3` weight-tied `QueryMaskRefinerLoop` (`8 FG + 8 Distractor` queries + coarse mask + causal `O(1)` online state).
  7. `h4k4_query_mask_k2`     : Lightweight `K=2` weight-tied `QueryMaskRefinerLoop`.

Also provides unified `--mode bench` and `--mode train` CLI reusing Walnut's exact:
  - `hyb_norokls_normuon_v3` optimizer (`aux_router` `eps=1e-16, wd=0`, `aux_experts`, `aux_norms`, ZERO leaks),
  - `build_walnut_vos_criterion` (`VOSLoss(v2)` + `VOSLossGen9V2`) + auxiliary coarse mask BCE+Dice loss for `qm_refiner`,
  - `apply_full_sm103_stack` (`MXFP8` + `NVFP4 MLP/QKV` + `FP8 SDPA` + `sm103_loss_corr_pack` + `gdn2_gluon_wy` + `regional_compile`),
  - `quarantine_vos_train_dataset` (zero-leak dual blocklist),
  - `HexaPowerEMASWA` + lockstep `route_bias` buffer shadowing across Loop 1 & Loop 2,
  - `Dual-Val`, `T=16` Long-Horizon `reappear_J`, `K=1 vs K=2 [vs K=3]` eval diagnostic, and 10 Hz `GB300PowerMonitor`.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import gc
import json
import math
import statistics
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Literal, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from second_opt.distributed import build_sharding_plan
from second_opt.vos.gmoe.layers import (
    GMoEAuxAccumulator,
    VideoGroupedMoE,
    collect_gmoe_layers,
    gmoe_aux_z_loss_scope,
)
from second_opt.vos.gmoe.routing import (
    update_lossfree_bias,
    update_lossfree_bias_prop,
)
from second_opt.vos.models import (
    RMSNorm,
    build_vos_model,
    partition_vos_model,
    unwrap_vos_model,
)
from second_opt.vos.train_vos import create_vos_optimizer, set_lr_scale

SLIMB_IC2_128M_BASE_PRESET = "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_2048_l8"

H4K4Arm = Literal[
    "h4k4_untied_8l",
    "h4k4_loop_l67_k2_bptt",
    "h4k4_loop_l67_k2_prog",
    "h4k4_loop_l67_k2_detach",
    "h4k4_tied_2to4_8l",
    "h4k4_query_mask_k3",
    "h4k4_query_mask_k2",
]

ALL_H4K4_ARMS: tuple[H4K4Arm, ...] = (
    "h4k4_untied_8l",
    "h4k4_loop_l67_k2_bptt",
    "h4k4_loop_l67_k2_prog",
    "h4k4_loop_l67_k2_detach",
    "h4k4_tied_2to4_8l",
    "h4k4_query_mask_k3",
    "h4k4_query_mask_k2",
)

QUERY_MASK_ARMS: tuple[H4K4Arm, ...] = (
    "h4k4_query_mask_k3",
    "h4k4_query_mask_k2",
)


# =============================================================================
# 1. Configurations (128M-Active H4-K4 + Untied-Router Looped MoE)
# =============================================================================


@dataclass
class H4K4Config:
    """Faithful 128M-active `SlimB+IC2` + `H4-K4` configuration."""

    d_model: int = 1024
    d_ff: int = 5120
    kernel_groups: int = 128
    img_size: int = 512
    t_len: int = 8
    causal_temporal: bool = False
    gmoe_layer_indices: tuple[int, ...] = (4, 5, 6, 7)
    gmoe_groups: int = 4
    gmoe_experts_per_group: int = 64
    gmoe_top_k: int = 4
    gmoe_expert_ffn: int = 256
    gmoe_shared_ffn: int = 1792
    gmoe_routed_scale: float = 4.0
    gmoe_w2_mult: float = 1.35  # Calibrated 1.01x Step-0 Merged/Shared RMS balance for sigmoid+norm_topk+rs=4.0
    gmoe_score: Literal["sigmoid", "softmax"] = "sigmoid"
    gmoe_norm_topk: bool = True
    gmoe_bias_mode: Literal["prop", "sign"] = "prop"
    gmoe_bias_rate: float = 0.01
    gmoe_bias_clip: float = 0.40
    gmoe_aux_coef: float = 0.0
    gmoe_router_z_loss_coef: float = 1e-4
    gmoe_z_loss_centered: bool = True
    gmoe_norm_affine: bool = False
    gmoe_act: Literal["swiglu", "relu2"] = "swiglu"
    gmoe_router_init_std: float = 0.02
    gmoe_use_fused_router: bool = True
    gmoe_use_gluon_fc2_combine_tma: bool = False
    use_fp8_sdpa: bool = True

    def to_model_kwargs(self) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "img_size": int(self.img_size),
            "t_len": int(self.t_len),
            "d_model": int(self.d_model),
            "d_ff": int(self.d_ff),
            "kernel_groups": int(self.kernel_groups),
            "causal_temporal": bool(self.causal_temporal),
            "use_fp8_sdpa": bool(self.use_fp8_sdpa),
            # Enable GMoE builder in CorrHyena4DV3.__init__ with exact H4-K4 DeepSeek-V3 overrides
            "gmoe_preset": "g12a_1p5b",
            "gmoe_layer_indices": tuple(int(i) for i in self.gmoe_layer_indices),
            "gmoe_groups": int(self.gmoe_groups),
            "gmoe_experts_per_group": int(self.gmoe_experts_per_group),
            "gmoe_top_k": int(self.gmoe_top_k),
            "gmoe_expert_ffn": int(self.gmoe_expert_ffn),
            "gmoe_shared_ffn": int(self.gmoe_shared_ffn),
            "gmoe_routed_scale": float(self.gmoe_routed_scale),
            "gmoe_w2_mult": float(self.gmoe_w2_mult),
            "gmoe_score": str(self.gmoe_score),
            "gmoe_norm_topk": bool(self.gmoe_norm_topk),
            "gmoe_bias_mode": str(self.gmoe_bias_mode),
            "gmoe_bias_rate": float(self.gmoe_bias_rate),
            "gmoe_bias_clip": float(self.gmoe_bias_clip),
            "gmoe_aux_coef": float(self.gmoe_aux_coef),
            "gmoe_router_z_loss_coef": float(self.gmoe_router_z_loss_coef),
            "gmoe_z_loss_centered": bool(self.gmoe_z_loss_centered),
            "gmoe_norm_affine": bool(self.gmoe_norm_affine),
            "gmoe_act": str(self.gmoe_act),
            "gmoe_router_init_std": float(self.gmoe_router_init_std),
            "gmoe_use_fused_router": bool(self.gmoe_use_fused_router),
            "gmoe_use_gluon_fc2_combine_tma": bool(self.gmoe_use_gluon_fc2_combine_tma),
        }
        if self.causal_temporal:
            kw["spatial_temporal_mode"] = "2d_plus_1d_causal"
        return kw

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LoopedMoEConfig:
    """Configuration for `K=2` Untied-Router Looped MoE over contiguous suffix blocks (default `[L6, L7]`)."""

    arm: H4K4Arm = "h4k4_loop_l67_k2_bptt"
    loop_block_indices: tuple[int, ...] = (6, 7)
    active: bool = True  # False => exact K=1 identity (used before --loop-start-frac in prog arm)
    detach_between_loops: bool = False  # True => x^(1).detach() + x_anc.detach() + v0.detach()
    anchor_gate_init: float = 0.25  # Non-zero so Pass-2 input != Pass-1 output -> NO double-zero saddle point!
    out_gate_init: float = 0.0  # Exact zero => 0.00e+00 identity at Step 0 & K=1->K=2 switchover!
    router_init_mode: Literal["independent", "copy_jitter"] = "independent"
    router_init_std: float = 0.02
    ddp_unused_guard: bool = True  # Adds 0.0*sum(loop2_params) only when active=False & world_size > 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QueryMaskRefinerConfig:
    """Configuration for Walnut Request #4 lightweight `K=2..3` Query/Mask-Token Iterative Refinement (`CutieDRMLayer`/`IC2` style)."""

    arm: H4K4Arm = "h4k4_query_mask_k3"
    num_queries: int = 16  # Q=16 (8 FG/object + 8 distractor/background)
    n_fg: int | None = None  # Defaults to num_queries // 2
    d_q: int = 256  # Query & key dim (auto-clamped <= d_model on mini CPU models)
    num_heads: int = 4  # Attention heads in cross-attn, self-attn, and spatial read-back
    ffn_mult: int = 2  # SwiGLU FFN expansion: D_q=256 -> 512 -> 256
    loop_k: int = 3  # Configurable K in {1, 2, 3}
    out_gate_init: float = 0.0  # Exact 0.0 => 0.00e+00 Step-0 identity vs h4k4_untied_8l!
    delta_gate_init: float = 0.0  # Zero-init per-iter residual output gate for saddle-point-free convergence!
    coarse_loss_weight: float = 0.15  # Lightweight BCE+Dice aux supervision on qm_coarse_logits
    eps: float = 1e-6

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# =============================================================================
# 2. Untied Per-Loop Parameter & Amax-Ring Container (`LoopedBlockUntiedState`, `LoopedMoEController`)
# =============================================================================

_KNOWN_AMAX_RING_ATTRS: tuple[str, ...] = (
    "_nvfp4_amax_ring",
    "_nvfp4_wave6_amax_ring",
    "_w13_mlp_amax_ring",
    "_nvfp4_qkv_amax_ring",
    "_wave7_qkv_amax_ring",
    "_w13_qkv_amax_ring",
    "_nvfp4_salience_wq_amax_ring",
    "_s15_fp8_sdpa_amax_ring",
)


class _AmaxRingHolder(nn.Module):
    """Zero-parameter child `nn.Module` storing Loop-2 non-persistent `*_amax_ring` buffers under their exact upstream names.

    Because `model.modules()` automatically visits every `_AmaxRingHolder`, standard upstream helpers
    (`second_opt.vos.nvfp4_mlp.set_nvfp4_enabled(model, True)`, `reset_nvfp4_amax_rings(model)`,
    `reset_s15_amax_rings(model)`, `walnut_dropin.reset_nvfp4_amax_rings(model)`, and `.to(device)`)
    automatically discover, move, and reset every Loop-2 `amax_ring` buffer with zero upstream edits!
    """

    def __init__(self) -> None:
        super().__init__()


def _discover_module_amax_rings(mod: nn.Module) -> list[tuple[str, bool, torch.Tensor]]:
    """Return all `(attr_name, is_buffer, tensor)` delayed-amax ring bindings currently on `mod`."""
    found: list[tuple[str, bool, torch.Tensor]] = []
    seen_attrs: set[str] = set()
    for attr, val in mod._buffers.items():
        if isinstance(val, torch.Tensor) and (attr in _KNOWN_AMAX_RING_ATTRS or attr.endswith("_amax_ring")):
            found.append((attr, True, val))
            seen_attrs.add(attr)
    for attr, val in mod.__dict__.items():
        if attr in seen_attrs:
            continue
        if isinstance(val, torch.Tensor) and (attr in _KNOWN_AMAX_RING_ATTRS or attr.endswith("_amax_ring")):
            found.append((attr, False, val))
            seen_attrs.add(attr)
    return found


def _set_module_ring_ref(mod: nn.Module, attr: str, tensor: torch.Tensor | None, *, is_buffer: bool) -> None:
    """Bind or remove a delayed-amax ring reference directly without triggering replica-dict cloning."""
    if is_buffer:
        if tensor is None:
            dict.pop(mod._buffers, attr, None)
        elif isinstance(mod._buffers, collections.OrderedDict):
            collections.OrderedDict.__setitem__(mod._buffers, attr, tensor)
        else:
            dict.__setitem__(mod._buffers, attr, tensor)
    else:
        if tensor is None:
            mod.__dict__.pop(attr, None)
        else:
            mod.__dict__[attr] = tensor


def _reset_single_amax_ring(attr: str, ring: torch.Tensor) -> None:
    """Zero a single delayed-amax ring tensor and clear any native/lab/S15 host seeded-mask side state."""
    if ring.is_meta:
        return
    import sys as _sys

    is_s15 = "s15" in attr
    did_zero = False
    if is_s15:
        try:
            from second_opt.vos.attention_3d import reset_s15_amax_ring as _native_s15_reset

            _native_s15_reset(ring)
            did_zero = True
        except Exception:
            pass
        lab_s15_mod = _sys.modules.get("gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa")
        if lab_s15_mod is not None and hasattr(lab_s15_mod, "reset_s15_amax_ring"):
            try:
                lab_s15_mod.reset_s15_amax_ring(ring)
                did_zero = True
            except Exception:
                pass
    else:
        try:
            from second_opt.vos.nvfp4_mlp import reset_nvfp4_amax_ring as _native_nv4_reset

            _native_nv4_reset(ring)
            did_zero = True
        except Exception:
            pass
        lab_w6_mod = _sys.modules.get("gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2")
        if lab_w6_mod is not None and hasattr(lab_w6_mod, "reset_nvfp4_amax_ring"):
            try:
                lab_w6_mod.reset_nvfp4_amax_ring(ring)
                did_zero = True
            except Exception:
                pass
    if not did_zero:
        with torch.no_grad():
            ring.zero_()


def _alloc_fresh_loop2_amax_ring(attr: str, ref_ring: torch.Tensor) -> torch.Tensor:
    """Allocate a fresh, distinct, non-inference zeroed Loop-2 `amax_ring` matching `ref_ring`."""
    if ref_ring.is_meta:
        return torch.zeros_like(ref_ring)
    with torch.inference_mode(False), torch.no_grad():
        l2_ring = torch.zeros(ref_ring.shape, device=ref_ring.device, dtype=ref_ring.dtype)
    _reset_single_amax_ring(attr, l2_ring)
    return l2_ring


class LoopedBlockUntiedState(nn.Module):
    """Untied Loop-2 parameters, controller buffer, delayed-amax rings, and step telemetry for ONE looped `VOSHybridBlock`.

    Owns:
      - `router_w`: `[G, N', d_g]` FP32 router weights (`_router_param=True`, `_no_weight_decay=True`, `_eps=1e-16`, `_no_muon=True`)
      - `route_bias`: persistent `[G, N']` FP32 loss-free balancing bias buffer (updated independently from Loop-2 counts!)
      - `norm1`, `norm2`: dedicated `second_opt.vos.models.RMSNorm(d_model)` modules (`_no_weight_decay=True`, `_no_muon=True`)
      - `q_norm_w`, `k_norm_w`: dedicated FA3D QK-Norm parameters (`[head_dim]`, `_no_weight_decay=True`, `_no_muon=True`) when `use_qk_norm=True`
      - `amax_ring_holders`: zero-param `ModuleDict({"blk", "mixer", "mlp"})` holding cloned Loop-2 non-persistent `*_amax_ring` buffers

    All tags are re-applied inside `_apply()` so they strictly survive `.to()` / `.to_empty()`.
    """

    def __init__(
        self,
        *,
        block_idx: int,
        ref_block: nn.Module,
        router_init_mode: Literal["independent", "copy_jitter"] = "independent",
        router_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        orig_blk = getattr(ref_block, "_orig_mod", ref_block)
        orig_mlp = getattr(orig_blk.mlp, "_orig_mod", orig_blk.mlp)
        orig_mixer = getattr(orig_blk.mixer, "_orig_mod", orig_blk.mixer)
        if not isinstance(orig_mlp, VideoGroupedMoE):
            raise TypeError(
                f"LoopedBlockUntiedState requires blocks[{block_idx}].mlp to be VideoGroupedMoE, "
                f"got {type(orig_mlp).__name__}"
            )

        self.block_idx = int(block_idx)
        self.d_model = int(orig_blk.d_model)
        self.groups = int(orig_mlp.groups)
        self.experts_per_group = int(orig_mlp.experts_per_group)
        self.d_g = int(orig_mlp.d_g)
        self.bias_rate = float(orig_mlp.bias_rate)
        self.bias_mode = str(orig_mlp.bias_mode)
        self.bias_clip = float(orig_mlp.bias_clip)
        self.score = str(orig_mlp.score)
        self.router_init_mode = str(router_init_mode)
        self.router_init_std = float(router_init_std)

        ref_dev = orig_mlp.router_w.device
        rms_eps = float(getattr(orig_blk.norm1, "eps", 1e-6))
        self.norm1 = RMSNorm(self.d_model, eps=rms_eps).to(device=ref_dev)
        self.norm2 = RMSNorm(self.d_model, eps=float(getattr(orig_blk.norm2, "eps", rms_eps))).to(device=ref_dev)

        # Dedicated Loop-2 QK-Norm weights for FlashAttention3D ('A') blocks
        ref_qw = getattr(orig_mixer, "q_norm_w", None)
        ref_kw = getattr(orig_mixer, "k_norm_w", None)
        if isinstance(ref_qw, nn.Parameter):
            self.q_norm_w: nn.Parameter | None = nn.Parameter(torch.ones_like(ref_qw, dtype=torch.float32))
        else:
            self.register_parameter("q_norm_w", None)
        if isinstance(ref_kw, nn.Parameter):
            self.k_norm_w: nn.Parameter | None = nn.Parameter(torch.ones_like(ref_kw, dtype=torch.float32))
        else:
            self.register_parameter("k_norm_w", None)

        # Dedicated Loop-2 router weights `[G, N', d_g]` (FP32 master)
        ref_rw = orig_mlp.router_w
        if ref_rw.is_meta:
            self.router_w = nn.Parameter(torch.empty_like(ref_rw, dtype=torch.float32))
        else:
            rw_init = torch.empty(
                (self.groups, self.experts_per_group, self.d_g),
                device=ref_rw.device,
                dtype=torch.float32,
            )
            if self.router_init_mode == "copy_jitter":
                with torch.no_grad():
                    rw_init.copy_(ref_rw.detach().float())
                    rw_init.add_(torch.randn_like(rw_init) * (0.25 * self.router_init_std))
            else:
                nn.init.normal_(rw_init, std=self.router_init_std)
            self.router_w = nn.Parameter(rw_init)

        # Dedicated persistent Loop-2 loss-free route_bias buffer `[G, N']`
        self.register_buffer(
            "route_bias",
            torch.zeros(
                (self.groups, self.experts_per_group),
                device=ref_rw.device,
                dtype=torch.float32,
            ),
            persistent=True,
        )

        # Dedicated Loop-2 delayed-amax ring holders (auto-discovered by upstream reset/enable helpers & `.to()`!)
        self.amax_ring_holders = nn.ModuleDict(
            {
                "blk": _AmaxRingHolder(),
                "mixer": _AmaxRingHolder(),
                "mlp": _AmaxRingHolder(),
            }
        )

        # Separate Loop-2 outer-boundary step state (training + grad-enabled ONLY!)
        self.last_counts: torch.Tensor | None = None
        self.last_aux_loss: torch.Tensor | None = None
        self.last_z_loss: torch.Tensor | None = None
        self.last_pmax: torch.Tensor | None = None
        self.last_entropy: torch.Tensor | None = None
        self.capture_router_telemetry: bool = False
        self._step_train_forward_ran: bool = False

        self.ensure_loop2_amax_rings(ref_block)
        self._retag_params()

    def get_or_alloc_loop2_amax_ring(self, scope: str, attr: str, l1_ring: torch.Tensor) -> torch.Tensor:
        """Return (or lazy-allocate) the distinct Loop-2 `amax_ring` tensor for `(scope, attr)`."""
        holder = self.amax_ring_holders[scope]
        l2_ring = holder._buffers.get(attr, None)
        needs_alloc = (
            (not isinstance(l2_ring, torch.Tensor))
            or (l2_ring is l1_ring)
            or (l2_ring.shape != l1_ring.shape)
            or (l2_ring.dtype != l1_ring.dtype)
            or (l2_ring.device != l1_ring.device)
            or ((not l2_ring.is_meta) and l2_ring.is_inference())
        )
        if not needs_alloc and (not l2_ring.is_meta) and (not l1_ring.is_meta):
            if l2_ring.data_ptr() == l1_ring.data_ptr():
                needs_alloc = True
        if needs_alloc:
            l2_ring = _alloc_fresh_loop2_amax_ring(attr, l1_ring)
            holder.register_buffer(attr, l2_ring, persistent=False)
        assert isinstance(l2_ring, torch.Tensor)
        return l2_ring

    def ensure_loop2_amax_rings(self, ref_block: nn.Module) -> dict[tuple[str, str], torch.Tensor]:
        """Discover every `*_amax_ring` on `ref_block` (and `.mixer` / `.mlp`) and ensure cloned Loop-2 buffers exist."""
        orig_blk = getattr(ref_block, "_orig_mod", ref_block)
        orig_mixer = getattr(orig_blk.mixer, "_orig_mod", orig_blk.mixer)
        orig_mlp = getattr(orig_blk.mlp, "_orig_mod", orig_blk.mlp)
        out: dict[tuple[str, str], torch.Tensor] = {}
        for scope, target in (("blk", orig_blk), ("mixer", orig_mixer), ("mlp", orig_mlp)):
            for attr, _is_buf, l1_ring in _discover_module_amax_rings(target):
                out[(scope, attr)] = self.get_or_alloc_loop2_amax_ring(scope, attr, l1_ring)
        return out

    def list_loop2_amax_rings(self) -> dict[tuple[str, str], torch.Tensor]:
        """Return all currently allocated Loop-2 `(scope, attr) -> tensor` delayed-amax rings."""
        out: dict[tuple[str, str], torch.Tensor] = {}
        for scope, holder in self.amax_ring_holders.items():
            for attr, buf in holder._buffers.items():
                if isinstance(buf, torch.Tensor):
                    out[(scope, attr)] = buf
        return out

    def reset_loop2_amax_rings(self) -> int:
        """Reset every Loop-2 delayed-amax ring owned by this slot (zero + clear seeded bitmask)."""
        count = 0
        for (_scope, attr), ring in self.list_loop2_amax_rings().items():
            _reset_single_amax_ring(attr, ring)
            count += 1
        return count

    def _retag_params(self) -> None:
        """Attach strict AdamW / aux_router / aux_norms tags (survives `.to()` / `.to_empty()`)."""
        rw = self.router_w
        rw._router_param = True  # type: ignore[attr-defined]
        rw._gmoe_router_param = True  # type: ignore[attr-defined]
        rw._no_weight_decay = True  # type: ignore[attr-defined]
        rw._no_muon = True  # type: ignore[attr-defined]
        rw._cautious = False  # type: ignore[attr-defined]
        rw._cautious_wd = False  # type: ignore[attr-defined]
        rw._eps = 1e-16  # type: ignore[attr-defined]
        rw._gmoe_layer_idx = self.block_idx  # type: ignore[attr-defined]
        rw._loop_idx = 1  # type: ignore[attr-defined]

        for p in (self.norm1.weight, self.norm2.weight, self.q_norm_w, self.k_norm_w):
            if p is not None:
                p._no_weight_decay = True  # type: ignore[attr-defined]
                p._no_muon = True  # type: ignore[attr-defined]
                p._loop_idx = 1  # type: ignore[attr-defined]

    def _apply(self, fn: Any, recurse: bool = True) -> "LoopedBlockUntiedState":
        res = super()._apply(fn, recurse=recurse)
        self._retag_params()
        return res

    @torch.no_grad()
    def update_route_biases(
        self,
        bias_rate: float | None = None,
        freeze: bool = False,
        *,
        counts: torch.Tensor | None = None,
    ) -> None:
        """Cooldown-coupled proportional/sign bias update strictly for Loop-2's `route_bias`."""
        if freeze:
            return
        eff_rate = self.bias_rate if bias_rate is None else float(bias_rate)
        if eff_rate == 0.0:
            return
        c = self.last_counts if counts is None else counts
        if c is None:
            return
        if c.shape != self.route_bias.shape:
            raise ValueError(
                f"LoopedBlockUntiedState.update_route_biases expected counts {tuple(self.route_bias.shape)}, "
                f"got {tuple(c.shape)}"
            )
        if self.bias_mode == "prop":
            update_lossfree_bias_prop(self.route_bias, c, rate=eff_rate, clip=self.bias_clip)
        else:
            update_lossfree_bias(self.route_bias, c, rate=eff_rate, clip=self.bias_clip)

    def pop_aux_loss(self) -> torch.Tensor | None:
        aux = self.last_aux_loss
        self.last_aux_loss = None
        self.last_z_loss = None
        return aux


class LoopedMoEController(nn.Module):
    """Controller module mounted as `model.loop_ctrl` managing `K=2` untied-router looped execution.

    Equations between Loop 1 (`x_l1_out`) and Loop 2 (`x_l2_out`) given pre-loop state `x_pre`:
      - `x_l1_base = x_l1_out.detach() if detach_between_loops else x_l1_out`
      - `x_anc     = x_pre.detach()    if detach_between_loops else x_pre`
      - `x_l2_in   = x_l1_base + anchor_gate * x_anc`            (`anchor_gate` init = `0.25` != 0!)
      - `x_l2_out  = Loop2(L_start .. L_end)(x_l2_in)`           (fresh Q/K/V, untied norms/QK-norm/router/bias/amax_ring)
      - `x_final   = x_l1_out + out_gate * (x_l2_out - x_l1_base)` (`out_gate` init = `0.0` exact!)

    Double-zero saddle-point freedom & exact identity:
      - At `out_gate = 0.0`: `x_final == x_l1_out` bit-for-bit (`0.00e+00` max diff on `K=1 -> K=2` switchover).
      - Because `anchor_gate = 0.25 != 0` and Loop-2 residual deltas are non-zero, `(x_l2_out - x_l1_base) != 0`,
        so `dL / d(out_gate) != 0` on Step 1 -> `out_gate != 0` on Step 2 -> 100% of Loop-2 params get live
        finite non-zero gradients by Step 2 (and all are autograd-connected on Step 1 -> 0 DDP unused!).
    """

    def __init__(self, model: nn.Module, cfg: LoopedMoEConfig) -> None:
        super().__init__()
        vos = unwrap_vos_model(model)
        blocks = vos.blocks
        n_blocks = len(blocks)
        idxs = tuple(int(i) for i in cfg.loop_block_indices)
        if not idxs:
            raise ValueError("LoopedMoEConfig.loop_block_indices must be non-empty")
        if list(idxs) != list(range(idxs[0], idxs[-1] + 1)) or idxs[-1] != n_blocks - 1:
            raise ValueError(
                f"loop_block_indices must be a contiguous suffix ending at n_blocks-1 ({n_blocks - 1}), got {idxs}"
            )
        if idxs[0] <= int(vos.mid_requery_idx):
            raise ValueError(
                f"loop_block_indices[0]={idxs[0]} must be strictly > mid_requery_idx={vos.mid_requery_idx}"
            )
        if int(vos.first_a_idx) >= idxs[0]:
            raise ValueError(
                f"loop_block_indices[0]={idxs[0]} must be strictly > first_a_idx={vos.first_a_idx} so v0 is captured once"
            )

        self.cfg = cfg
        self.loop_block_indices: tuple[int, ...] = idxs
        self.d_model = int(vos.config.d_model)
        self.active: bool = bool(cfg.active)
        self.detach_between_loops: bool = bool(cfg.detach_between_loops)

        if abs(float(cfg.anchor_gate_init)) < 1e-6 and abs(float(cfg.out_gate_init)) < 1e-6:
            raise ValueError(
                "Double-zero saddle point forbidden: anchor_gate_init and out_gate_init cannot both be ~0!"
            )

        ref_p = next(vos.parameters())
        dev = ref_p.device

        self.loop_blocks = nn.ModuleDict(
            {
                str(bi): LoopedBlockUntiedState(
                    block_idx=bi,
                    ref_block=blocks[bi],
                    router_init_mode=cfg.router_init_mode,
                    router_init_std=cfg.router_init_std,
                )
                for bi in idxs
            }
        )
        self.anchor_gate = nn.Parameter(
            torch.full((self.d_model,), float(cfg.anchor_gate_init), device=dev, dtype=torch.float32)
        )
        self.out_gate = nn.Parameter(
            torch.full((self.d_model,), float(cfg.out_gate_init), device=dev, dtype=torch.float32)
        )
        self._retag_params()

    def _retag_params(self) -> None:
        for p in (self.anchor_gate, self.out_gate):
            p._no_weight_decay = True  # type: ignore[attr-defined]
            p._no_muon = True  # type: ignore[attr-defined]
            p._loop_idx = 1  # type: ignore[attr-defined]
        for st in self.loop_blocks.values():
            st._retag_params()

    def _apply(self, fn: Any, recurse: bool = True) -> "LoopedMoEController":
        res = super()._apply(fn, recurse=recurse)
        self._retag_params()
        return res

    def slot_for(self, block_idx: int) -> LoopedBlockUntiedState:
        return self.loop_blocks[str(int(block_idx))]  # type: ignore[return-value]

    def ordered_slots(self) -> list[LoopedBlockUntiedState]:
        return [self.slot_for(bi) for bi in self.loop_block_indices]

    def sync_amax_rings(self, model: nn.Module) -> dict[str, list[str]]:
        """Eagerly allocate cloned Loop-2 `*_amax_ring` buffers for every ring present on looped blocks."""
        vos = unwrap_vos_model(model)
        synced: dict[str, list[str]] = {}
        for bi in self.loop_block_indices:
            slot = self.slot_for(bi)
            rings = slot.ensure_loop2_amax_rings(vos.blocks[bi])
            synced[f"L{bi}"] = [f"{sc}.{attr}" for (sc, attr) in sorted(rings.keys())]
        return synced

    def reset_loop2_amax_rings(self) -> int:
        """Reset all Loop-2 delayed-amax rings across all looped blocks."""
        return sum(slot.reset_loop2_amax_rings() for slot in self.ordered_slots())

    def untied_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def zero_tie_expr(self, dtype: torch.dtype) -> torch.Tensor:
        """Graph-connected zero expression touching all Loop-2 params (for DDP `K=1` safety only)."""
        acc: torch.Tensor | None = None
        for p in self.parameters():
            if p.requires_grad:
                s = p.float().sum()
                acc = s if acc is None else (acc + s)
        if acc is None:
            return torch.zeros((), dtype=dtype)
        return (acc * 0.0).to(dtype=dtype)

    @torch.no_grad()
    def collect_diagnostics(self) -> dict[str, Any]:
        ag = self.anchor_gate.detach().float()
        og = self.out_gate.detach().float()
        l2_rings = {
            f"L{slot.block_idx}": [f"{sc}.{attr}" for (sc, attr) in sorted(slot.list_loop2_amax_rings().keys())]
            for slot in self.ordered_slots()
        }
        diag: dict[str, Any] = {
            "arm": self.cfg.arm,
            "active": bool(self.active),
            "detach_between_loops": bool(self.detach_between_loops),
            "loop_block_indices": list(self.loop_block_indices),
            "untied_params": self.untied_param_count(),
            "loop2_amax_rings": l2_rings,
            "anchor_gate_mean": round(float(ag.mean().item()), 5),
            "anchor_gate_rms": round(float(ag.pow(2).mean().sqrt().item()), 5),
            "out_gate_mean": round(float(og.mean().item()), 5),
            "out_gate_rms": round(float(og.pow(2).mean().sqrt().item()), 5),
            "out_gate_absmax": round(float(og.abs().max().item()), 5),
        }
        return diag


def sync_h4k4_loop2_amax_rings(model: nn.Module) -> dict[str, list[str]]:
    """Sync Loop-2 untied `*_amax_ring` buffers on `model.loop_ctrl` (no-op if not a looped arm)."""
    vos = unwrap_vos_model(model)
    ctrl: LoopedMoEController | None = getattr(vos, "loop_ctrl", None)
    if ctrl is None:
        return {}
    return ctrl.sync_amax_rings(vos)


def reset_h4k4_amax_rings(model: nn.Module) -> dict[str, int]:
    """Reset ALL Loop-1 AND Loop-2 delayed-amax rings across `model` (NVFP4 MLP/QKV, Wave6/7, W13, salience, S15)."""
    vos = unwrap_vos_model(model)
    ctrl: LoopedMoEController | None = getattr(vos, "loop_ctrl", None)
    if ctrl is not None:
        ctrl.sync_amax_rings(vos)

    seen_ids: set[int] = set()
    l1_count = 0
    l2_count = 0
    l2_holder_ids: set[int] = set()
    if ctrl is not None:
        for slot in ctrl.ordered_slots():
            for h in slot.amax_ring_holders.values():
                l2_holder_ids.add(id(h))

    seen_mods: set[int] = set()
    for mod in vos.modules():
        orig = getattr(mod, "_orig_mod", mod)
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        oid = id(orig)
        if oid in seen_mods:
            continue
        seen_mods.add(oid)
        is_l2 = oid in l2_holder_ids
        for attr, _is_buf, ring in _discover_module_amax_rings(orig):
            rid = id(ring)
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            _reset_single_amax_ring(attr, ring)
            if is_l2:
                l2_count += 1
            else:
                l1_count += 1
    return {"loop1_rings_reset": l1_count, "loop2_rings_reset": l2_count, "total": l1_count + l2_count}


def set_h4k4_nvfp4_enabled(model: nn.Module, enabled: bool) -> dict[str, int]:
    """Cooldown-safe NVFP4 toggle that resets BOTH Loop-1 AND Loop-2 delayed-amax rings on re-enable."""
    from second_opt.vos.nvfp4_mlp import set_nvfp4_enabled

    vos = unwrap_vos_model(model)
    if bool(enabled):
        sync_h4k4_loop2_amax_rings(vos)
    toggled = int(set_nvfp4_enabled(vos, bool(enabled)))
    reset_info = reset_h4k4_amax_rings(vos) if bool(enabled) else {"loop1_rings_reset": 0, "loop2_rings_reset": 0, "total": 0}
    return {"toggled": toggled, **reset_info}


@contextlib.contextmanager
def _loop2_block_swap_ctx(blk: nn.Module, slot_l2: LoopedBlockUntiedState) -> Iterator[None]:
    """Temporarily bind Loop-2 untied norms, QK-norm, router_w, route_bias, and delayed-amax rings onto `blk`.

    Preserves 100% of `VOSHybridBlock` / `FlashAttention3D` / `VideoGroupedMoE` `sm_103` kernels
    (S14 L2, NVFP4 QKV, MXFP8, S15 FP8 SDPA, Triton/Gluon MoE) while strictly isolating Loop-1 vs Loop-2
    delayed-amax rings (`_nvfp4_amax_ring`, `_nvfp4_qkv_amax_ring`, `_wave7_qkv_amax_ring`,
    `_s15_fp8_sdpa_amax_ring`, `_nvfp4_salience_wq_amax_ring`, etc.), `last_counts`, `last_pmax`,
    `last_entropy`, `last_aux_loss`, and `last_z_loss` — with unconditional exception-safe restoration!
    """
    orig_blk = getattr(blk, "_orig_mod", blk)
    orig_mixer = getattr(orig_blk.mixer, "_orig_mod", orig_blk.mixer)
    orig_mlp = getattr(orig_blk.mlp, "_orig_mod", orig_blk.mlp)
    assert isinstance(orig_mlp, VideoGroupedMoE)

    # Snapshot Loop-1 module/param/buffer bindings + step state
    saved_norm1 = orig_blk._modules["norm1"]
    saved_norm2 = orig_blk._modules["norm2"]
    saved_qw = orig_mixer._parameters.get("q_norm_w", None) if slot_l2.q_norm_w is not None else None
    saved_kw = orig_mixer._parameters.get("k_norm_w", None) if slot_l2.k_norm_w is not None else None
    saved_rw = orig_mlp._parameters["router_w"]
    saved_rb = orig_mlp._buffers["route_bias"]

    saved_counts = orig_mlp.last_counts
    saved_ran = orig_mlp._step_train_forward_ran
    saved_pmax = orig_mlp.last_pmax
    saved_ent = orig_mlp.last_entropy
    saved_aux = orig_mlp.last_aux_loss
    saved_zloss = orig_mlp.last_z_loss
    saved_cap_tel = orig_mlp.capture_router_telemetry

    # Dynamically discover & swap every delayed-amax ring on (orig_blk, orig_mixer, orig_mlp)
    scope_targets: tuple[tuple[str, nn.Module], ...] = (
        ("blk", orig_blk),
        ("mixer", orig_mixer),
        ("mlp", orig_mlp),
    )
    saved_rings: list[tuple[str, nn.Module, str, bool, torch.Tensor, torch.Tensor]] = []
    pre_ring_keys: set[tuple[str, str]] = set()
    for scope, target in scope_targets:
        for attr, is_buf, l1_ring in _discover_module_amax_rings(target):
            l2_ring = slot_l2.get_or_alloc_loop2_amax_ring(scope, attr, l1_ring)
            saved_rings.append((scope, target, attr, is_buf, l1_ring, l2_ring))
            pre_ring_keys.add((scope, attr))
            _set_module_ring_ref(target, attr, l2_ring, is_buffer=is_buf)

    # Install Loop-2 untied state
    orig_blk._modules["norm1"] = slot_l2.norm1
    orig_blk._modules["norm2"] = slot_l2.norm2
    if slot_l2.q_norm_w is not None:
        orig_mixer._parameters["q_norm_w"] = slot_l2.q_norm_w
    if slot_l2.k_norm_w is not None:
        orig_mixer._parameters["k_norm_w"] = slot_l2.k_norm_w
    orig_mlp._parameters["router_w"] = slot_l2.router_w
    orig_mlp._buffers["route_bias"] = slot_l2.route_bias

    orig_mlp.last_counts = None
    orig_mlp._step_train_forward_ran = False
    orig_mlp.last_pmax = None
    orig_mlp.last_entropy = None
    orig_mlp.last_aux_loss = None
    orig_mlp.last_z_loss = None
    orig_mlp.capture_router_telemetry = bool(saved_cap_tel or slot_l2.capture_router_telemetry)

    try:
        yield
    finally:
        # Capture Loop-2 training state strictly if a grad-enabled train forward ran
        if orig_mlp._step_train_forward_ran:
            slot_l2.last_counts = orig_mlp.last_counts
            slot_l2._step_train_forward_ran = True
            if orig_mlp.last_pmax is not None:
                slot_l2.last_pmax = orig_mlp.last_pmax
            if orig_mlp.last_entropy is not None:
                slot_l2.last_entropy = orig_mlp.last_entropy
            slot_l2.last_aux_loss = orig_mlp.last_aux_loss
            slot_l2.last_z_loss = orig_mlp.last_z_loss

        # Capture any delayed-amax ring lazily allocated during Loop 2 (so it never leaks onto Loop 1!)
        for scope, target in scope_targets:
            for attr, is_buf, cur_ring in _discover_module_amax_rings(target):
                if (scope, attr) not in pre_ring_keys:
                    captured = cur_ring
                    if (not captured.is_meta) and captured.is_inference():
                        with torch.inference_mode(False), torch.no_grad():
                            captured = captured.detach().clone()
                    slot_l2.amax_ring_holders[scope].register_buffer(attr, captured, persistent=False)
                    _set_module_ring_ref(target, attr, None, is_buffer=is_buf)

        # Restore Loop-1 exact delayed-amax ring bindings unconditionally
        for scope, target, attr, is_buf, l1_ring, l2_ring in saved_rings:
            cur_ring = target._buffers.get(attr, None) if is_buf else target.__dict__.get(attr, None)
            if isinstance(cur_ring, torch.Tensor) and (cur_ring is not l2_ring) and (cur_ring is not l1_ring):
                captured = cur_ring
                if (not captured.is_meta) and captured.is_inference():
                    with torch.inference_mode(False), torch.no_grad():
                        captured = captured.detach().clone()
                slot_l2.amax_ring_holders[scope].register_buffer(attr, captured, persistent=False)
            _set_module_ring_ref(target, attr, l1_ring, is_buffer=is_buf)

        # Restore Loop-1 exact bindings & step state unconditionally
        orig_blk._modules["norm1"] = saved_norm1
        orig_blk._modules["norm2"] = saved_norm2
        if slot_l2.q_norm_w is not None:
            orig_mixer._parameters["q_norm_w"] = saved_qw
        if slot_l2.k_norm_w is not None:
            orig_mixer._parameters["k_norm_w"] = saved_kw
        orig_mlp._parameters["router_w"] = saved_rw
        orig_mlp._buffers["route_bias"] = saved_rb

        orig_mlp.last_counts = saved_counts
        orig_mlp._step_train_forward_ran = saved_ran
        orig_mlp.last_pmax = saved_pmax
        orig_mlp.last_entropy = saved_ent
        orig_mlp.last_aux_loss = saved_aux
        orig_mlp.last_z_loss = saved_zloss
        orig_mlp.capture_router_telemetry = saved_cap_tel


# =============================================================================
# 3. Non-Invasive Patch onto `CorrHyena4DV3` (Zero edits to `b300_400m_scratch/`)
# =============================================================================


def _run_suffix_sequence_flat(
    model: Any,
    block_indices: tuple[int, ...],
    x_cat_in: torch.Tensor,
    *,
    grid_thw: tuple[int, int, int],
    n_prefix_tokens: int,
    prompt_mask: torch.Tensor,
    v0: torch.Tensor | None,
    mid_occ_logit: torch.Tensor | None,
    mid_salience_map: torch.Tensor | None,
    use_defer_l2: bool,
    loop_ctrl: LoopedMoEController | None,
    loop_pass: int,
) -> torch.Tensor:
    """Execute contiguous suffix `blocks[block_indices]` on flat `[B, R + L_tok, D]` preserving S14 L2 + fresh Q/K/V."""
    x_cat = x_cat_in
    pending_cat: torch.Tensor | None = None
    use_ckpt = bool(model.config.grad_checkpoint and model.training)

    for pos, idx in enumerate(block_indices):
        blk = model.blocks[idx]
        orig_blk = getattr(blk, "_orig_mod", blk)
        blk_kind = getattr(orig_blk, "kind", "A")
        is_last_in_seq = pos == (len(block_indices) - 1)
        next_blk = getattr(model.blocks[block_indices[pos + 1]], "_orig_mod", model.blocks[block_indices[pos + 1]]) if not is_last_in_seq else None
        next_kind = getattr(next_blk, "kind", "H") if next_blk is not None else None
        defer_out = bool(
            use_defer_l2
            and (not use_ckpt)
            and (not is_last_in_seq)
            and hasattr(orig_blk, "forward_flat_registers_pending")
            and (next_blk is not None and hasattr(next_blk, "forward_flat_registers_pending") and next_kind in ("G", "Y", "A"))
        )

        slot_l2 = loop_ctrl.slot_for(idx) if (loop_ctrl is not None and loop_pass == 1) else None
        occ_arg = mid_occ_logit if getattr(orig_blk, "_gdn2_accepts_occ_freeze", False) else None
        sal_arg = mid_salience_map if getattr(orig_blk, "_fa_accepts_salience", False) else None
        pm_arg = prompt_mask if blk_kind == "Y" else None

        if use_ckpt:
            if pending_cat is not None:
                x_cat = x_cat + pending_cat
                pending_cat = None

            def _ckpt_fn(
                x_i: torch.Tensor,
                v0_i: torch.Tensor | None,
                oc_i: torch.Tensor | None,
                sl_i: torch.Tensor | None,
                _b: nn.Module = orig_blk,
                _s2: LoopedBlockUntiedState | None = slot_l2,
                _pm: torch.Tensor | None = pm_arg,
            ) -> torch.Tensor:
                ctx = _loop2_block_swap_ctx(_b, _s2) if _s2 is not None else contextlib.nullcontext()
                with ctx:
                    return _b.forward_flat_registers(
                        x_i,
                        grid_thw=grid_thw,
                        n_prefix_tokens=n_prefix_tokens,
                        prompt_mask=_pm,
                        v0_resid=v0_i,
                        occ_logit=oc_i,
                        salience_map=sl_i,
                        return_kv=False,
                    )

            x_cat = torch.utils.checkpoint.checkpoint(
                _ckpt_fn,
                x_cat,
                v0 if getattr(orig_blk, "use_value_resid", False) else None,
                occ_arg,
                sal_arg,
                use_reentrant=False,
            )
        else:
            ctx = _loop2_block_swap_ctx(orig_blk, slot_l2) if slot_l2 is not None else contextlib.nullcontext()
            with ctx:
                res = orig_blk.forward_flat_registers_pending(
                    x_cat,
                    pending_cat,
                    grid_thw=grid_thw,
                    n_prefix_tokens=n_prefix_tokens,
                    prompt_mask=pm_arg,
                    v0_resid=v0,
                    occ_logit=occ_arg,
                    salience_map=sal_arg,
                    return_kv=False,
                    defer_output_residual=defer_out,
                    return_x_in_sum=False,
                )
            pending_cat = None
            if defer_out:
                x_cat, pending_cat = res
            else:
                x_cat = res

    if pending_cat is not None:
        x_cat = x_cat + pending_cat
    return x_cat


def _run_suffix_sequence_5d(
    model: Any,
    block_indices: tuple[int, ...],
    x_in: torch.Tensor,
    *,
    prompt_mask: torch.Tensor,
    v0: torch.Tensor | None,
    mid_vis_gate: torch.Tensor | None,
    mid_occ_logit: torch.Tensor | None,
    mid_salience_map: torch.Tensor | None,
    use_defer_l2: bool,
    loop_ctrl: LoopedMoEController | None,
    loop_pass: int,
) -> torch.Tensor:
    """Execute contiguous suffix `blocks[block_indices]` on 5D `[B, T, Hp, Wp, D]` (no-register / causal path)."""
    x = x_in
    pending_5d: torch.Tensor | None = None
    use_ckpt = bool(model.config.grad_checkpoint and model.training)

    for pos, idx in enumerate(block_indices):
        blk = model.blocks[idx]
        orig_blk = getattr(blk, "_orig_mod", blk)
        is_last_in_seq = pos == (len(block_indices) - 1)
        pass_vis = mid_vis_gate is not None and getattr(orig_blk, "_gdn2_accepts_vis", False)
        occ_arg = mid_occ_logit if getattr(orig_blk, "_gdn2_accepts_occ_freeze", False) else None
        sal_arg = mid_salience_map if getattr(orig_blk, "_fa_accepts_salience", False) else None
        defer_out = bool(
            use_defer_l2
            and (not use_ckpt)
            and (not is_last_in_seq)
            and hasattr(orig_blk, "forward_5d_pending")
        )
        slot_l2 = loop_ctrl.slot_for(idx) if (loop_ctrl is not None and loop_pass == 1) else None

        if use_ckpt:
            if pending_5d is not None:
                x = x + pending_5d
                pending_5d = None

            def _ckpt_5d(
                x_i: torch.Tensor,
                v0_i: torch.Tensor | None,
                vg_i: torch.Tensor | None,
                oc_i: torch.Tensor | None,
                sl_i: torch.Tensor | None,
                _b: nn.Module = orig_blk,
                _s2: LoopedBlockUntiedState | None = slot_l2,
            ) -> torch.Tensor:
                ctx = _loop2_block_swap_ctx(_b, _s2) if _s2 is not None else contextlib.nullcontext()
                with ctx:
                    return _b.forward_5d_pending(
                        x_i,
                        None,
                        prompt_mask=prompt_mask,
                        registers=None,
                        v0_resid=v0_i,
                        vis_gate=vg_i,
                        occ_logit=oc_i,
                        salience_map=sl_i,
                        return_kv=False,
                        defer_output_residual=False,
                        return_x_in_sum=False,
                    )

            x = torch.utils.checkpoint.checkpoint(
                _ckpt_5d,
                x,
                v0 if getattr(orig_blk, "use_value_resid", False) else None,
                mid_vis_gate if pass_vis else None,
                occ_arg,
                sal_arg,
                use_reentrant=False,
            )
        else:
            ctx = _loop2_block_swap_ctx(orig_blk, slot_l2) if slot_l2 is not None else contextlib.nullcontext()
            with ctx:
                res = orig_blk.forward_5d_pending(
                    x,
                    pending_5d,
                    prompt_mask=prompt_mask,
                    registers=None,
                    v0_resid=v0,
                    vis_gate=(mid_vis_gate if pass_vis else None),
                    occ_logit=occ_arg,
                    salience_map=sal_arg,
                    return_kv=False,
                    defer_output_residual=defer_out,
                    return_x_in_sum=False,
                )
            pending_5d = None
            if defer_out:
                x, pending_5d = res
            else:
                x = res

    if pending_5d is not None:
        x = x + pending_5d
    return x


def _looped_moe_corrgdn2_forward(
    self: Any,
    frames_rgb: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    return_aux: bool = False,
    valid_objects: torch.Tensor | None = None,
    id_perm: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Patched `CorrHyena4DV3.forward` supporting `K=2` Untied-Router Looped MoE (`[L6, L7]`).

    Runs the exact same pre-loop + Loop-1 execution path whether `loop_ctrl.active` is `False` (`K=1`)
    or `True` (`K=2`), guaranteeing exact `0.00e+00` identity on `K=1 -> K=2` progressive switchover
    while preserving `S14 L2` deferred residuals, `NVFP4 MLP/QKV`, `MXFP8`, `S15 FP8 SDPA`, and
    `VideoGroupedMoE` Triton/Gluon kernels!
    """
    loop_ctrl: LoopedMoEController | None = getattr(self, "loop_ctrl", None)
    if loop_ctrl is None:
        return self._loop_orig_forward(
            frames_rgb,
            prompt_mask,
            return_aux=return_aux,
            valid_objects=valid_objects,
            id_perm=id_perm,
        )

    B, T = frames_rgb.shape[0], frames_rgb.shape[1]
    H, W = frames_rgb.shape[-2], frames_rgb.shape[-1]
    K_obj = int(prompt_mask.shape[1]) if prompt_mask.ndim == 4 else 1

    pre = self._forward_pre_trunk(
        frames_rgb,
        prompt_mask,
        return_aux=return_aux,
        valid_objects=valid_objects,
        id_perm=id_perm,
    )
    f_s2 = pre["f_s2"]
    f_s4 = pre["f_s4"]
    x = pre["x"]
    regs = pre["regs"]
    corr_delta = pre["corr_delta"]
    cv_in = pre["cv_in"]
    eff_valid = pre["eff_valid"]
    id_embs = pre["id_embs"]
    Hp, Wp = int(x.shape[2]), int(x.shape[3])

    corr_aux_list: list[dict[str, Any]] = []
    if return_aux and "corr_aux" in cv_in:
        corr_aux_list.append(cv_in["corr_aux"])
    u_flow_s16: torch.Tensor = cv_in["u_flow"]
    occ_stats_in: torch.Tensor = cv_in["occ_stats"]
    occ_stats_mid: torch.Tensor | None = None
    mid_mask_logits: torch.Tensor | None = None
    drm_slots: torch.Tensor | None = None
    mid_vis_gate: torch.Tensor | None = None
    mid_occ_logit: torch.Tensor | None = None
    mid_salience_map: torch.Tensor | None = None
    mid_dist_margin: torch.Tensor | None = None
    mid_q8_state: torch.Tensor | None = None
    mid_readout_k: torch.Tensor | None = None
    mid_pred_iou: torch.Tensor | None = None
    mid_pred_occ: torch.Tensor | None = None
    mid_write_scale: torch.Tensor | None = None
    mid_qual_ok: torch.Tensor | None = None
    id_emb_mid: torch.Tensor | None = id_embs["mid"] if id_embs is not None else None
    id_emb_dec: torch.Tensor | None = id_embs["dec"] if id_embs is not None else None

    if self._pre_trunk_wait_fn is not None:
        self._pre_trunk_wait_fn()

    taps: list[torch.Tensor] = []
    tap_set = set(self.tap_indices)
    v0: torch.Tensor | None = None
    R = int(regs.shape[1]) if regs is not None else 0
    N_sp = Hp * Wp
    L_tok = T * N_sp
    C_dim = int(x.shape[-1])
    n_blocks = len(self.blocks)
    loop_idxs = loop_ctrl.loop_block_indices
    loop_start = loop_idxs[0]

    can_defer_l2 = bool(
        bool(getattr(self, "_enable_crossblock_l2", True))
        and (not (self.config.grad_checkpoint and self.training))
        and n_blocks > 0
        and hasattr(getattr(self.blocks[0], "_orig_mod", self.blocks[0]), "forward_5d_pending")
    )
    use_flat = bool(getattr(self, "_use_flat_reg_concat", True)) and regs is not None and not bool(self.config.causal_temporal)

    # 1. Execute pre-loop prefix blocks `0 .. loop_start - 1` (preserving S14 L2 deferred residuals!)
    x_cat: torch.Tensor | None = None
    pending_5d: torch.Tensor | None = None
    pending_cat: torch.Tensor | None = None
    pending_tap_prev: bool = False
    if can_defer_l2:
        pending_5d = corr_delta
    else:
        x = x + corr_delta

    for idx in range(loop_start):
        blk = self.blocks[idx]
        need_v0 = self.use_value_resid and (idx == self.first_a_idx)
        orig_blk = getattr(blk, "_orig_mod", blk)
        blk_kind = getattr(orig_blk, "kind", "H")
        has_blk_hooks = bool(blk._forward_pre_hooks or blk._forward_hooks)
        has_pending = can_defer_l2 and hasattr(orig_blk, "forward_flat_registers_pending") and not has_blk_hooks
        next_idx = idx + 1
        next_is_loop_boundary = next_idx == loop_start
        next_raw_blk = self.blocks[next_idx] if (next_idx < loop_start) else None
        next_blk = getattr(next_raw_blk, "_orig_mod", next_raw_blk) if next_raw_blk is not None else None
        next_kind = getattr(next_blk, "kind", "H") if next_blk is not None else None
        next_has_pending = (
            next_blk is not None
            and hasattr(next_blk, "forward_flat_registers_pending")
            and not bool(next_raw_blk._forward_pre_hooks or next_raw_blk._forward_hooks)  # type: ignore[union-attr]
        )
        is_mid_here = (idx == self.mid_requery_idx) and (
            self.mid_corr_block is not None or self.cutie_drm is not None
        )
        want_tap_here = idx in tap_set
        pass_vis = mid_vis_gate is not None and getattr(orig_blk, "_gdn2_accepts_vis", False)

        if not use_flat or blk_kind == "H" or pass_vis or not has_pending:
            if x_cat is not None:
                if pending_cat is not None:
                    x_cat = x_cat + pending_cat
                    pending_cat = None
                regs = x_cat[:, :R]
                x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                x_cat = None
                if pending_tap_prev:
                    taps.append(x)
                    pending_tap_prev = False

            defer_out = bool(
                has_pending
                and (not is_mid_here)
                and (not next_is_loop_boundary)
                and next_has_pending
                and (next_kind == "H" or use_flat)
            )
            if has_pending:
                res = orig_blk.forward_5d_pending(
                    x,
                    pending_5d,
                    prompt_mask=prompt_mask,
                    registers=regs,
                    v0_resid=v0,
                    vis_gate=(mid_vis_gate if pass_vis else None),
                    occ_logit=(mid_occ_logit if getattr(orig_blk, "_gdn2_accepts_occ_freeze", False) else None),
                    salience_map=(mid_salience_map if getattr(orig_blk, "_fa_accepts_salience", False) else None),
                    return_kv=need_v0,
                    defer_output_residual=defer_out,
                    return_x_in_sum=pending_tap_prev,
                )
                pending_5d = None
                if pending_tap_prev:
                    if regs is not None:
                        if need_v0:
                            out_v, regs, kv, x_in_s = res
                        else:
                            out_v, regs, x_in_s = res
                            kv = None
                    else:
                        if need_v0:
                            out_v, kv, x_in_s = res
                        else:
                            out_v, x_in_s = res
                            kv = None
                    taps.append(x_in_s)
                    pending_tap_prev = False
                else:
                    if regs is not None:
                        if need_v0:
                            out_v, regs, kv = res
                        else:
                            out_v, regs = res
                            kv = None
                    else:
                        if need_v0:
                            out_v, kv = res
                        else:
                            out_v = res
                            kv = None
                if need_v0 and kv is not None:
                    v0 = kv[1]
                if defer_out:
                    x, pending_5d = out_v
                else:
                    x = out_v
            else:
                if pending_5d is not None:
                    x = x + pending_5d
                    pending_5d = None
                    if pending_tap_prev:
                        taps.append(x)
                        pending_tap_prev = False
                x, regs, v0 = self._run_block(
                    blk,
                    x,
                    regs,
                    prompt_mask,
                    v0,
                    need_v0,
                    vis_gate=mid_vis_gate,
                    occ_logit=mid_occ_logit,
                    salience_map=mid_salience_map,
                )
        else:
            if x_cat is None:
                assert regs is not None
                if pending_5d is not None:
                    x_cat = torch.cat([regs, (x + pending_5d).reshape(B, L_tok, C_dim)], dim=1)
                    pending_5d = None
                    if pending_tap_prev:
                        taps.append(x_cat[:, R:].view(B, T, Hp, Wp, C_dim))
                        pending_tap_prev = False
                else:
                    x_cat = torch.cat([regs, x.reshape(B, L_tok, C_dim)], dim=1)

            defer_out = bool(
                (not is_mid_here)
                and (not next_is_loop_boundary)
                and next_has_pending
                and next_kind in ("G", "Y", "A")
            )
            res = orig_blk.forward_flat_registers_pending(
                x_cat,
                pending_cat,
                grid_thw=(T, Hp, Wp),
                n_prefix_tokens=R,
                prompt_mask=(prompt_mask if blk_kind == "Y" else None),
                v0_resid=v0,
                occ_logit=(mid_occ_logit if getattr(orig_blk, "_gdn2_accepts_occ_freeze", False) else None),
                salience_map=(mid_salience_map if getattr(orig_blk, "_fa_accepts_salience", False) else None),
                return_kv=need_v0,
                defer_output_residual=defer_out,
                return_x_in_sum=pending_tap_prev,
            )
            pending_cat = None
            if pending_tap_prev:
                if need_v0:
                    out_v, kv, x_in_s = res
                else:
                    out_v, x_in_s = res
                    kv = None
                taps.append(x_in_s[:, R:].view(B, T, Hp, Wp, C_dim))
                pending_tap_prev = False
            else:
                if need_v0:
                    out_v, kv = res
                else:
                    out_v = res
                    kv = None
            if need_v0 and kv is not None:
                v0 = kv[1]
            if defer_out:
                x_cat, pending_cat = out_v
            else:
                x_cat = out_v

        if is_mid_here:
            if x_cat is not None:
                if pending_cat is not None:
                    x_cat = x_cat + pending_cat
                    pending_cat = None
                regs = x_cat[:, :R]
                x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                x_cat = None
            elif pending_5d is not None:
                x = x + pending_5d
                pending_5d = None

            log_g_d: torch.Tensor | None = None
            dx_mid_acc: torch.Tensor | None = None
            if self.mid_corr_block is not None:
                mid_out = self.mid_corr_block(
                    x,
                    prompt_mask,
                    occ_stats_in=occ_stats_in,
                    return_corr_aux=return_aux,
                    valid_objects=eff_valid,
                    id_emb_mid=id_emb_mid,
                )
                dx_mid_acc = mid_out["delta_x"]
                u_flow_s16 = mid_out["u_flow"]
                occ_stats_mid = mid_out["occ_stats"]
                mid_mask_logits = mid_out["mid_mask_logits"]
                log_g_d = mid_out["log_g"]
                mid_vis_gate = mid_out["conf"]
                mid_occ_logit = mid_out.get("occ_logit_mid")
                mid_salience_map = mid_out.get("salience_map")
                mid_dist_margin = mid_out.get("dist_margin")
                mid_q8_state = mid_out.get("q8_state")
                mid_readout_k = mid_out.get("mid_readout_k")
                mid_pred_iou = mid_out.get("pred_iou")
                mid_pred_occ = mid_out.get("pred_occ")
                mid_write_scale = mid_out.get("write_scale")
                mid_qual_ok = mid_out.get("qual_ok")
                delta_pref = mid_out.get("delta_prefix")
                if delta_pref is not None and regs is not None and R > 0:
                    n_a_r = min(int(delta_pref.shape[1]), R)
                    regs = torch.cat(
                        [regs[:, :n_a_r] + delta_pref[:, :n_a_r].to(dtype=regs.dtype), regs[:, n_a_r:]],
                        dim=1,
                    )
                if return_aux and mid_out["corr_aux"] is not None:
                    corr_aux_list.append(mid_out["corr_aux"])
            if self.cutie_drm is not None:
                x_for_drm = (x + dx_mid_acc) if dx_mid_acc is not None else x
                dx_drm, drm_slots = self.cutie_drm(x_for_drm, prompt_mask, log_g=log_g_d)
                x = x_for_drm
                dx_mid_acc = dx_drm
            if dx_mid_acc is not None:
                x = x + dx_mid_acc

        if want_tap_here:
            if pending_cat is not None or pending_5d is not None:
                pending_tap_prev = True
            else:
                x_tap = x_cat[:, R:].view(B, T, Hp, Wp, C_dim) if x_cat is not None else x
                taps.append(x_tap)

    # Flush any residual before entering the looped suffix `[L6, L7]` (identical for K=1 and K=2!)
    if pending_cat is not None and x_cat is not None:
        x_cat = x_cat + pending_cat
        pending_cat = None
    if pending_5d is not None:
        x = x + pending_5d
        pending_5d = None
    if pending_tap_prev:
        x_tap = x_cat[:, R:].view(B, T, Hp, Wp, C_dim) if x_cat is not None else x
        taps.append(x_tap)
        pending_tap_prev = False

    # 2. Execute looped suffix `[L6, L7]` (Loop 1 always runs; Loop 2 runs when `loop_ctrl.active`)
    suffix_supports_flat = use_flat and all(
        getattr(getattr(self.blocks[bi], "_orig_mod", self.blocks[bi]), "kind", "H") in ("G", "Y", "A")
        for bi in loop_idxs
    )
    detach_l2 = bool(loop_ctrl.detach_between_loops)
    v0_l2 = (v0.detach() if (detach_l2 and v0 is not None) else v0)

    if suffix_supports_flat:
        if x_cat is None:
            assert regs is not None
            x_cat = torch.cat([regs, x.reshape(B, L_tok, C_dim)], dim=1)
        x_pre_loop = x_cat  # Anchor state entering L6 (`[B, R + L_tok, D]`)

        # Loop 1 (`loop_pass=0`): standard L6 -> L7 using Loop-1 routers/biases/norms/QK-norms
        x_l1_out = _run_suffix_sequence_flat(
            self,
            loop_idxs,
            x_pre_loop,
            grid_thw=(T, Hp, Wp),
            n_prefix_tokens=R,
            prompt_mask=prompt_mask,
            v0=v0,
            mid_occ_logit=mid_occ_logit,
            mid_salience_map=mid_salience_map,
            use_defer_l2=can_defer_l2,
            loop_ctrl=loop_ctrl,
            loop_pass=0,
        )

        if loop_ctrl.active:
            x_l1_base = x_l1_out.detach() if detach_l2 else x_l1_out
            x_anc = x_pre_loop.detach() if detach_l2 else x_pre_loop
            ag = loop_ctrl.anchor_gate.to(dtype=x_l1_base.dtype).view(1, 1, C_dim)
            og = loop_ctrl.out_gate.to(dtype=x_l1_out.dtype).view(1, 1, C_dim)
            x_l2_in = x_l1_base + ag * x_anc
            # Loop 2 (`loop_pass=1`): fresh Q/K/V, untied norms/QK-norms/routers/biases, shared experts/mixers
            x_l2_out = _run_suffix_sequence_flat(
                self,
                loop_idxs,
                x_l2_in,
                grid_thw=(T, Hp, Wp),
                n_prefix_tokens=R,
                prompt_mask=prompt_mask,
                v0=v0_l2,
                mid_occ_logit=mid_occ_logit,
                mid_salience_map=mid_salience_map,
                use_defer_l2=can_defer_l2,
                loop_ctrl=loop_ctrl,
                loop_pass=1,
            )
            x_cat_final = x_l1_out + og * (x_l2_out - x_l1_base)
        else:
            x_cat_final = x_l1_out
            if (
                loop_ctrl.cfg.ddp_unused_guard
                and self.training
                and torch.is_grad_enabled()
                and dist.is_initialized()
                and dist.get_world_size() > 1
            ):
                x_cat_final = x_cat_final + loop_ctrl.zero_tie_expr(x_cat_final.dtype)

        x_sp_final = x_cat_final[:, R:].view(B, T, Hp, Wp, C_dim)
    else:
        if x_cat is not None:
            regs = x_cat[:, :R]
            x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
            x_cat = None
        x_pre_loop_5d = x

        x_l1_out_5d = _run_suffix_sequence_5d(
            self,
            loop_idxs,
            x_pre_loop_5d,
            prompt_mask=prompt_mask,
            v0=v0,
            mid_vis_gate=mid_vis_gate,
            mid_occ_logit=mid_occ_logit,
            mid_salience_map=mid_salience_map,
            use_defer_l2=can_defer_l2,
            loop_ctrl=loop_ctrl,
            loop_pass=0,
        )

        if loop_ctrl.active:
            x_l1_base_5d = x_l1_out_5d.detach() if detach_l2 else x_l1_out_5d
            x_anc_5d = x_pre_loop_5d.detach() if detach_l2 else x_pre_loop_5d
            ag = loop_ctrl.anchor_gate.to(dtype=x_l1_base_5d.dtype).view(1, 1, 1, 1, C_dim)
            og = loop_ctrl.out_gate.to(dtype=x_l1_out_5d.dtype).view(1, 1, 1, 1, C_dim)
            x_l2_in_5d = x_l1_base_5d + ag * x_anc_5d
            x_l2_out_5d = _run_suffix_sequence_5d(
                self,
                loop_idxs,
                x_l2_in_5d,
                prompt_mask=prompt_mask,
                v0=v0_l2,
                mid_vis_gate=mid_vis_gate,
                mid_occ_logit=mid_occ_logit,
                mid_salience_map=mid_salience_map,
                use_defer_l2=can_defer_l2,
                loop_ctrl=loop_ctrl,
                loop_pass=1,
            )
            x_sp_final = x_l1_out_5d + og * (x_l2_out_5d - x_l1_base_5d)
        else:
            x_sp_final = x_l1_out_5d
            if (
                loop_ctrl.cfg.ddp_unused_guard
                and self.training
                and torch.is_grad_enabled()
                and dist.is_initialized()
                and dist.get_world_size() > 1
            ):
                x_sp_final = x_sp_final + loop_ctrl.zero_tie_expr(x_sp_final.dtype)

    if (n_blocks - 1) in tap_set:
        taps.append(self.norm_f(x_sp_final))

    # 3. Exact CorrHyena4DV3 decoder + post-decoder heads (`roi_refiner`, `pointrend_head`, etc.)
    occ_stats = (
        torch.cat([occ_stats_in, occ_stats_mid], dim=-1)
        if occ_stats_mid is not None
        else occ_stats_in
    )
    need_feats = (self.roi_refiner is not None) or (self.pointrend_head is not None)
    slot_fn_s4 = (
        (lambda f4_in, sl=drm_slots: self.cutie_drm.compute_s4_competition(f4_in, sl))
        if (self.cutie_drm is not None and drm_slots is not None)
        else None
    )
    mid_corr_orig = (
        getattr(self.mid_corr_block, "_orig_mod", self.mid_corr_block)
        if self.mid_corr_block is not None
        else None
    )
    q8_mod = getattr(mid_corr_orig, "obj_dist_q8", None) if mid_corr_orig is not None else None
    q8_readout_fn = (
        q8_mod.compute_s4_readout
        if (q8_mod is not None and mid_q8_state is not None and hasattr(q8_mod, "compute_s4_readout"))
        else None
    )
    aux0_eff = mid_mask_logits
    if aux0_eff is not None and K_obj > 1 and aux0_eff.shape[0] == B * K_obj:
        aux0_eff = aux0_eff.view(B, K_obj, T, aux0_eff.shape[-2], aux0_eff.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()

    out = self.decoder(
        taps,
        f_s2,
        f_s4,
        (H, W),
        prompt_mask=prompt_mask,
        return_aux=return_aux,
        frames_rgb=frames_rgb,
        u_flow_s16=u_flow_s16,
        occ_stats=occ_stats,
        mid_dist_margin=mid_dist_margin,
        slot_fn_s4=slot_fn_s4,
        q8_state=mid_q8_state,
        q8_readout_fn=q8_readout_fn,
        aux0_override=aux0_eff,
        return_feats=need_feats,
        valid_objects=eff_valid,
        id_emb_dec=id_emb_dec,
        mid_readout_k=mid_readout_k,
        s8_write_scale=mid_write_scale,
        s8_qual_ok=mid_qual_ok,
    )
    if mid_pred_iou is not None:
        out["pred_iou"] = mid_pred_iou.permute(0, 2, 1).contiguous()
    if mid_pred_occ is not None:
        out["pred_occ"] = mid_pred_occ.permute(0, 2, 1).contiguous()
    if eff_valid is not None:
        out["valid_objects"] = eff_valid
    if need_feats:
        dec_f2 = out.pop("_f2")
        dec_f4 = out.pop("_f4")
        sobel_mag = out.pop("_sobel_mag", None)
        if self.roi_refiner is not None:
            out["mask_logits"] = self.roi_refiner(
                out["mask_logits"], dec_f2, dec_f4, out["occ_logits"], prompt_mask
            )
        if self.pointrend_head is not None:
            pr_out = self.pointrend_head(
                out["mask_logits"],
                dec_f2,
                dec_f4,
                frames_rgb,
                sobel_mag=sobel_mag,
                occ_logits=out["occ_logits"],
            )
            out["mask_logits"] = pr_out["mask_logits"]
            if "point_logits" in pr_out:
                out["point_logits"] = pr_out["point_logits"]
                out["point_coords"] = pr_out["point_coords"]
                if "point_valid" in pr_out:
                    out["point_valid"] = pr_out["point_valid"]
    if return_aux and corr_aux_list:
        out["corr_aux"] = corr_aux_list
    return out


def patch_corrgdn2_with_looped_moe(model: nn.Module, loop_cfg: LoopedMoEConfig) -> LoopedMoEController:
    """Attach `LoopedMoEController` cleanly onto `CorrHyena4DV3` (idempotent & reversible, zero upstream edits)."""
    vos = unwrap_vos_model(model)
    if hasattr(vos, "_loop_orig_forward"):
        unpatch_corrgdn2_with_looped_moe(vos)
    ctrl = LoopedMoEController(vos, loop_cfg)
    vos.loop_ctrl = ctrl  # type: ignore[attr-defined]
    vos._loop_orig_forward = vos.forward  # type: ignore[attr-defined]
    vos.forward = types.MethodType(_looped_moe_corrgdn2_forward, vos)  # type: ignore[method-assign]
    return ctrl


def unpatch_corrgdn2_with_looped_moe(model: nn.Module) -> bool:
    """Remove Looped MoE patch and restore exact original `CorrHyena4DV3.forward`."""
    vos = unwrap_vos_model(model)
    if not hasattr(vos, "_loop_orig_forward"):
        return False
    vos.forward = vos._loop_orig_forward  # type: ignore[method-assign]
    delattr(vos, "_loop_orig_forward")
    if hasattr(vos, "loop_ctrl"):
        delattr(vos, "loop_ctrl")
    return True


def tie_gmoe_experts_2to4(
    model: nn.Module,
    pairs: Sequence[tuple[int, int]] = ((4, 6), (5, 7)),
) -> dict[str, Any]:
    """Tie `experts.{w1, w2}` across MoE layer pairs (`h4k4_tied_2to4_8l`), keeping ALL routers/biases/norms/shared/proj/merge/mixers untied."""
    vos = unwrap_vos_model(model)
    tied_info: list[dict[str, int]] = []
    for src_idx, dst_idx in pairs:
        src_blk = getattr(vos.blocks[src_idx], "_orig_mod", vos.blocks[src_idx])
        dst_blk = getattr(vos.blocks[dst_idx], "_orig_mod", vos.blocks[dst_idx])
        src_mlp = getattr(src_blk.mlp, "_orig_mod", src_blk.mlp)
        dst_mlp = getattr(dst_blk.mlp, "_orig_mod", dst_blk.mlp)
        if not (isinstance(src_mlp, VideoGroupedMoE) and isinstance(dst_mlp, VideoGroupedMoE)):
            raise TypeError(
                f"tie_gmoe_experts_2to4 requires VideoGroupedMoE at both {src_idx} and {dst_idx}, "
                f"got {type(src_mlp).__name__} and {type(dst_mlp).__name__}"
            )
        if src_mlp.experts.w1.shape != dst_mlp.experts.w1.shape or src_mlp.experts.w2.shape != dst_mlp.experts.w2.shape:
            raise ValueError(
                f"Expert weight shape mismatch between blocks[{src_idx}] and blocks[{dst_idx}]"
            )
        # Share exact nn.Parameter objects so data_ptr(), id(), autograd, partition_vos_model, and EMA deduplicate cleanly!
        dst_mlp.experts.w1 = src_mlp.experts.w1
        dst_mlp.experts.w2 = src_mlp.experts.w2
        src_mlp._tag_gmoe_params()
        dst_mlp._tag_gmoe_params()
        tied_info.append(
            {
                "src": int(src_idx),
                "dst": int(dst_idx),
                "saved_params": int(src_mlp.experts.w1.numel() + src_mlp.experts.w2.numel()),
            }
        )
    vos._h4k4_tied_expert_pairs = tuple((int(a), int(b)) for a, b in pairs)  # type: ignore[attr-defined]
    return {"pairs": tied_info, "total_saved_params": sum(x["saved_params"] for x in tied_info)}


# =============================================================================
# 3B. Walnut Request #4: Lightweight `K=2..3` Query/Mask-Token Iterative Refinement
# =============================================================================


def _disable_autocast_ctx(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """Return `autocast(enabled=False)` for real compute devices, or `nullcontext()` for `meta`."""
    if device.type in ("cuda", "cpu", "xpu", "mps"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


class QueryMaskRefinerLoop(nn.Module):
    """Lightweight weight-tied `K=2..3` query/mask iterative refiner (`CutieDRMLayer`/`IC2` style) + `O(1)` online video state.

    Attached cleanly onto `CorrHyena4DV3` as `model.qm_refiner` (after `norm_f`, before `decoder`):
      - Maintains `Q = 16` learnable queries (`8` FG/object + `8` distractor/background, dim `D_q = 256`)
        seeded via prompt-conditioned `t=0` FG readout + hard-negative BG readout.
      - Doubles as a fixed-size `O(1)` online video object+distractor state (`online_state: [B, Q, D_q]`)
        via causal per-frame recurrent gated state carry: `q_t = (1 - g_t) * q_{t-1} + g_t * q_t_refined`.
      - Pre-projects spatial trunk features ONCE outside the loop (`k_sp, v_sp: [B, T, Hp*Wp, D_q]`).
      - Runs weight-tied `K in {1, 2, 3}` iterations with untied per-iter `RMSNorm[k]`, `step_embed[k]`,
        and zero-init per-iter residual gate `delta_gate[k]`:
          1. Mask-guided Cross-Attention (`Q=16` queries <- `Hp*Wp` spatial tokens weighted by `sigmoid(coarse_mask_logits)`),
          2. Query-to-Query Self-Attention (`16 x 16` object vs distractor competition),
          3. Query SwiGLU FFN (`D_q=256 -> 512 -> 256`),
          4. Coarse Mask Logit Refinement (`coarse_mask_logits += scale[k] * mask_head(q_fg, q_bg, k_sp)`).
      - Writes a zero-initialized channel-gated spatial residual `x_top_refined = x_top + out_gate * proj_out(readout)`
        so Step-0 output is BIT-EXACT (`0.00e+00`) vs `h4k4_untied_8l`, while returning `qm_coarse_logits`
        (`[B, T, 1, Hp, Wp]`) for lightweight BCE+Dice supervision and `qm_online_state` (`[B, Q, D_q]`).
    """

    def __init__(
        self,
        d_model: int,
        cfg: QueryMaskRefinerConfig,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        q_total = int(cfg.num_queries)
        if q_total < 2:
            raise ValueError(f"QueryMaskRefinerLoop requires num_queries >= 2, got {q_total}")
        n_fg = int(cfg.n_fg) if cfg.n_fg is not None else (q_total // 2)
        n_bg = q_total - n_fg
        if n_fg < 1 or n_bg < 1:
            raise ValueError(f"QueryMaskRefinerLoop requires n_fg >= 1 and n_bg >= 1, got ({n_fg}, {n_bg})")
        loop_k = int(cfg.loop_k)
        if loop_k < 1:
            raise ValueError(f"QueryMaskRefinerLoop requires loop_k >= 1, got {loop_k}")

        self.cfg = cfg
        self.d_model = int(d_model)
        self.num_queries = q_total
        self.n_fg = n_fg
        self.n_bg = n_bg
        self.d_q = min(int(cfg.d_q), self.d_model)
        # Largest head count <= cfg.num_heads that divides d_q cleanly
        eff_heads = max(1, min(int(cfg.num_heads), self.d_q))
        while eff_heads > 1 and (self.d_q % eff_heads) != 0:
            eff_heads -= 1
        self.num_heads = eff_heads
        self.head_dim = self.d_q // self.num_heads
        self.ffn_hidden = max(self.d_q, int(cfg.ffn_mult) * self.d_q)
        self.num_step_slots = loop_k
        self.active_loop_k = loop_k
        self.coarse_loss_weight = float(cfg.coarse_loss_weight)
        eps = float(cfg.eps)

        dev_ctx = torch.device(device) if device is not None else contextlib.nullcontext()
        with dev_ctx:
            # 1. Pre-loop spatial projections (run ONCE outside the K-loop!)
            self.sp_k_proj = nn.Linear(self.d_model, self.d_q, bias=False)
            self.sp_k_norm = RMSNorm(self.d_q, eps=eps)
            self.sp_v_proj = nn.Linear(self.d_model, self.d_q, bias=False)

            # 2. Learnable base queries `[1, Q, D_q]` + distractor hard-negative similarity bias
            self.base_queries = nn.Parameter(torch.empty((1, self.num_queries, self.d_q), dtype=torch.float32))
            self.bg_sim_bias = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))

            # 3. Weight-tied shared loop layers (cross-attn, self-attn, SwiGLU FFN)
            self.ca_q = nn.Linear(self.d_q, self.d_q, bias=False)
            self.ca_o = nn.Linear(self.d_q, self.d_q, bias=False)
            self.mask_attn_bias_scale = nn.Parameter(torch.ones((2,), dtype=torch.float32))

            self.sa_q = nn.Linear(self.d_q, self.d_q, bias=False)
            self.sa_k = nn.Linear(self.d_q, self.d_q, bias=False)
            self.sa_v = nn.Linear(self.d_q, self.d_q, bias=False)
            self.sa_o = nn.Linear(self.d_q, self.d_q, bias=False)

            self.ffn_w1 = nn.Linear(self.d_q, self.ffn_hidden, bias=False)
            self.ffn_w3 = nn.Linear(self.d_q, self.ffn_hidden, bias=False)
            self.ffn_w2 = nn.Linear(self.ffn_hidden, self.d_q, bias=False)

            # 4. Untied per-iteration norms, step embeddings, zero-init delta_gate, and mask delta scales
            self.step_embeds = nn.Parameter(
                torch.empty((self.num_step_slots, 1, self.num_queries, self.d_q), dtype=torch.float32)
            )
            self.norm_ca_q = nn.ModuleList([RMSNorm(self.d_q, eps=eps) for _ in range(self.num_step_slots)])
            self.norm_sa = nn.ModuleList([RMSNorm(self.d_q, eps=eps) for _ in range(self.num_step_slots)])
            self.norm_ffn = nn.ModuleList([RMSNorm(self.d_q, eps=eps) for _ in range(self.num_step_slots)])
            self.delta_gates = nn.Parameter(
                torch.full((self.num_step_slots, self.d_q), float(cfg.delta_gate_init), dtype=torch.float32)
            )
            self.mask_step_scales = nn.Parameter(
                torch.full((self.num_step_slots,), 0.5 / float(max(1, self.num_step_slots)), dtype=torch.float32)
            )

            # 5. Coarse mask logit head (exclusive FG vs Distractor margin)
            self.mask_q_norm = RMSNorm(self.d_q, eps=eps)
            self.mask_q_proj = nn.Linear(self.d_q, self.d_q, bias=False)
            slot_w_init = torch.cat(
                [
                    torch.full((self.n_fg,), 1.0 / float(self.n_fg), dtype=torch.float32),
                    torch.full((self.n_bg,), -1.0 / float(self.n_bg), dtype=torch.float32),
                ],
                dim=0,
            )
            self.mask_slot_weights = nn.Parameter(slot_w_init)
            self.mask_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            self.mask_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.mask_out_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

            # 6. Causal per-frame recurrent gated state update: `q_t = (1 - g_t) * q_{t-1} + g_t * q_t_refined`
            self.state_norm_prev = RMSNorm(self.d_q, eps=eps)
            self.state_norm_new = RMSNorm(self.d_q, eps=eps)
            self.state_gate_proj = nn.Linear(2 * self.d_q, self.d_q, bias=True)

            # 7. Spatial read-back (`pixels <- queries` + refined mask prob) & zero-init output gate
            self.p2q_norm = RMSNorm(self.d_q, eps=eps)
            self.p2q_k_proj = nn.Linear(self.d_q, self.d_q, bias=False)
            self.p2q_v_proj = nn.Linear(self.d_q, self.d_q, bias=False)
            self.mask_to_readout = nn.Linear(1, self.d_q, bias=True)
            self.p2q_out_norm = RMSNorm(self.d_q, eps=eps)
            self.sp_out_proj = nn.Linear(self.d_q, self.d_model, bias=False)
            self.out_gate = nn.Parameter(
                torch.full((self.d_model,), float(cfg.out_gate_init), dtype=torch.float32)
            )

        self._init_weights()
        self._retag_params()

    def _init_weights(self) -> None:
        if self.sp_k_proj.weight.is_meta:
            return
        with torch.no_grad():
            std_sp = min(0.02, 1.0 / math.sqrt(float(self.d_model)))
            std_q = min(0.02, 1.0 / math.sqrt(float(self.d_q)))
            nn.init.normal_(self.sp_k_proj.weight, std=std_sp)
            nn.init.normal_(self.sp_v_proj.weight, std=std_sp)
            nn.init.normal_(self.base_queries, std=0.02)
            nn.init.normal_(self.step_embeds, std=0.02)

            for lin in (self.ca_q, self.ca_o, self.sa_q, self.sa_k, self.sa_v, self.sa_o, self.mask_q_proj, self.p2q_k_proj, self.p2q_v_proj):
                nn.init.normal_(lin.weight, std=std_q)
            nn.init.normal_(self.ffn_w1.weight, std=std_q)
            nn.init.normal_(self.ffn_w3.weight, std=std_q)
            nn.init.normal_(self.ffn_w2.weight, std=min(0.02, 1.0 / math.sqrt(float(self.ffn_hidden))))
            nn.init.normal_(self.state_gate_proj.weight, std=0.02)
            nn.init.zeros_(self.state_gate_proj.bias)
            nn.init.normal_(self.mask_to_readout.weight, std=0.02)
            nn.init.zeros_(self.mask_to_readout.bias)
            nn.init.normal_(self.sp_out_proj.weight, std=std_q)

    def _retag_params(self) -> None:
        """Tag all norms/gates/queries/1D/step_embeds/recurrent-gate with `_no_weight_decay=True` & `_no_muon=True`.

        Survives `.to()` / `.to_empty()` via `_apply()`, guaranteeing 100% clean `partition_vos_model`
        routing (ZERO leaks into trunk `matrix_params`; norms/gates/queries strictly on C-AdamW `wd=0.0`).
        """
        no_muon_no_wd: list[nn.Parameter] = [
            self.base_queries,
            self.bg_sim_bias,
            self.mask_attn_bias_scale,
            self.step_embeds,
            self.delta_gates,
            self.mask_step_scales,
            self.mask_slot_weights,
            self.mask_scale,
            self.mask_bias,
            self.mask_out_scale,
            self.out_gate,
            self.sp_k_norm.weight,
            self.mask_q_norm.weight,
            self.state_norm_prev.weight,
            self.state_norm_new.weight,
            self.state_gate_proj.weight,
            self.state_gate_proj.bias,
            self.p2q_norm.weight,
            self.mask_to_readout.weight,
            self.mask_to_readout.bias,
            self.p2q_out_norm.weight,
        ]
        for norm_list in (self.norm_ca_q, self.norm_sa, self.norm_ffn):
            for nm in norm_list:
                no_muon_no_wd.append(nm.weight)
        for p in no_muon_no_wd:
            p._no_weight_decay = True  # type: ignore[attr-defined]
            p._no_muon = True  # type: ignore[attr-defined]
            p._qm_refiner_param = True  # type: ignore[attr-defined]

        for p in self.parameters():
            p._qm_refiner_param = True  # type: ignore[attr-defined]

    def _apply(self, fn: Any, recurse: bool = True) -> "QueryMaskRefinerLoop":
        res = super()._apply(fn, recurse=recurse)
        self._retag_params()
        return res

    def reset_state(self) -> None:
        """Explicit no-op helper returning `None` to reset online video state (`online_state=None`)."""
        return None

    @contextlib.contextmanager
    def loop_k_context(self, k: int) -> Iterator[None]:
        """Exception-safe context manager to temporarily evaluate at loop depth `k in {1, 2, 3}`."""
        prev_k = int(self.active_loop_k)
        self.active_loop_k = int(k)
        try:
            yield
        finally:
            self.active_loop_k = prev_k

    def param_count(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def estimate_flops(self, T: int, Hp: int, Wp: int, loop_k: int | None = None) -> int:
        """Exact forward multiply-add (`2*M*N*K`) FLOPs for `B=1`, `T` frames, `(Hp, Wp)` spatial grid."""
        T_i = int(T)
        N = int(Hp) * int(Wp)
        D = self.d_model
        Dq = self.d_q
        Q = self.num_queries
        Ff = self.ffn_hidden
        K = self.active_loop_k if loop_k is None else int(loop_k)

        # 1. Pre-loop spatial K/V projections (`sp_k_proj`, `sp_v_proj`)
        flops = 2 * (2 * T_i * N * D * Dq)
        # 2. t=0 prompt init readout (`Q x N x Dq` logits + attn@V)
        flops += 2 * (2 * Q * N * Dq)
        # 3. Coarse mask head calls: init + K loop steps + 1 post-gate readout = (K + 2) calls per frame
        flops += (K + 2) * T_i * (2 * Q * Dq * Dq + 2 * Q * N * Dq)
        # 4. K weight-tied refinement iterations per frame
        #    (a) Cross-attn: ca_q + Q@K^T + P@V + ca_o
        ca_flops = 2 * (2 * Q * Dq * Dq) + 2 * (2 * Q * N * Dq)
        #    (b) Self-attn: sa_q/k/v/o + Q@K^T + P@V
        sa_flops = 4 * (2 * Q * Dq * Dq) + 2 * (2 * Q * Q * Dq)
        #    (c) SwiGLU FFN: w1, w3, w2
        ffn_flops = 3 * (2 * Q * Dq * Ff)
        flops += K * T_i * (ca_flops + sa_flops + ffn_flops)
        # 5. Causal temporal recurrent state gate (`2*Dq -> Dq` on `Q` queries per frame)
        flops += T_i * (2 * Q * (2 * Dq) * Dq)
        # 6. Spatial read-back (`p2q_k/v`, `N x Q` attn, `mask_to_readout`, `sp_out_proj`)
        flops += T_i * (2 * (2 * Q * Dq * Dq) + 2 * (2 * N * Q * Dq) + 2 * N * 1 * Dq + 2 * N * Dq * D)
        return int(flops)

    def _seed_queries_from_prompt(
        self,
        k0: torch.Tensor,
        v0: torch.Tensor,
        prompt_mask: torch.Tensor,
        Hp: int,
        Wp: int,
    ) -> torch.Tensor:
        """Seed `Q = n_fg + n_bg` initial queries from frame `t=0` `prompt_mask` and `(k0, v0)` (1px/empty/full safe)."""
        B, N, _ = k0.shape
        if prompt_mask.ndim == 3:
            pm = prompt_mask.unsqueeze(1)
        elif prompt_mask.ndim == 4 and prompt_mask.shape[1] > 1:
            pm = prompt_mask.amax(dim=1, keepdim=True)
        else:
            pm = prompt_mask

        with _disable_autocast_ctx(k0.device):
            pm_f = pm.float()
            if pm_f.shape[-2:] != (Hp, Wp):
                m0_max = F.adaptive_max_pool2d(pm_f, (Hp, Wp)).reshape(B, N)
            else:
                m0_max = pm_f.reshape(B, N)
            m0_fg = m0_max > 0.05
            has_fg = m0_fg.any(dim=-1, keepdim=True)  # [B, 1]
            has_bg = (~m0_fg).any(dim=-1, keepdim=True)  # [B, 1]

            k0_f = k0.float()
            v0_f = v0.float()
            q_base = self.base_queries.float().expand(B, -1, -1)
            q_fg_b = q_base[:, : self.n_fg]
            q_bg_b = q_base[:, self.n_fg :]
            sc = self.d_q ** -0.5

            # FG queries attend preferentially inside prompt FG region
            fg_logits = torch.bmm(q_fg_b, k0_f.transpose(1, 2)) * sc  # [B, n_fg, N]
            fg_logits = torch.where(has_fg.unsqueeze(1), fg_logits.masked_fill(~m0_fg.unsqueeze(1), -1e4), fg_logits)
            fg_attn = torch.softmax(fg_logits, dim=-1)
            q_fg_0 = q_fg_b + torch.bmm(fg_attn, v0_f) * has_fg.float().unsqueeze(-1)

            # Distractor/BG queries attend to high-similarity hard-negative BG tokens
            k0_n = F.normalize(k0_f, p=2.0, dim=-1, eps=1e-6)
            fg_w = m0_fg.float().unsqueeze(-1)
            fg_proto = F.normalize(
                (k0_n * fg_w).sum(dim=1, keepdim=True) / fg_w.sum(dim=1, keepdim=True).clamp_min(1e-4),
                p=2.0,
                dim=-1,
                eps=1e-6,
            )
            sim_bg = (k0_n * fg_proto).sum(dim=-1)  # [B, N]
            sim_bg = torch.where(has_fg, sim_bg, torch.zeros_like(sim_bg))
            bg_logits = (
                torch.bmm(q_bg_b, k0_f.transpose(1, 2)) * sc
                + self.bg_sim_bias.float() * sim_bg.unsqueeze(1)
            )
            bg_logits = torch.where(has_bg.unsqueeze(1), bg_logits.masked_fill(m0_fg.unsqueeze(1), -1e4), bg_logits)
            bg_attn = torch.softmax(bg_logits, dim=-1)
            q_bg_0 = q_bg_b + torch.bmm(bg_attn, v0_f) * has_bg.float().unsqueeze(-1)

            return torch.cat([q_fg_0, q_bg_0], dim=1)

    def _compute_mask_logits(self, q: torch.Tensor, k_sp_t: torch.Tensor) -> torch.Tensor:
        """Compute exclusive FG-vs-Distractor coarse mask logits `[B, 1, N]` from `(q [B,Q,Dq], k_sp_t [B,N,Dq])`."""
        m_q = self.mask_q_proj(self.mask_q_norm(q))  # [B, Q, Dq]
        with _disable_autocast_ctx(q.device):
            sc = self.d_q ** -0.5
            sim = torch.bmm(m_q.float(), k_sp_t.float().transpose(1, 2)) * sc  # [B, Q, N]
            sim_fg = sim[:, : self.n_fg, :]
            sim_bg = sim[:, self.n_fg :, :]
            fg_score = torch.logsumexp(sim_fg, dim=1) - math.log(float(self.n_fg))
            bg_score = torch.logsumexp(sim_bg, dim=1) - math.log(float(self.n_bg))
            sim_lin = (sim * self.mask_slot_weights.float().view(1, self.num_queries, 1)).sum(dim=1)
            logits = self.mask_scale.float() * (fg_score - bg_score) + sim_lin + self.mask_bias.float()
            return logits.unsqueeze(1)  # [B, 1, N] FP32

    def _cross_attn(
        self,
        q_normed: torch.Tensor,
        k_sp_t: torch.Tensor,
        v_sp_t: torch.Tensor,
        coarse_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Mask-guided Cross-Attention (`Q=16` queries <- `N` pre-projected spatial tokens)."""
        B, Q, C = q_normed.shape
        N = k_sp_t.shape[1]
        H, Dh = self.num_heads, self.head_dim

        q_h = self.ca_q(q_normed).view(B, Q, H, Dh).transpose(1, 2)  # [B, H, Q, Dh]
        k_h = k_sp_t.view(B, N, H, Dh).transpose(1, 2)
        v_h = v_sp_t.view(B, N, H, Dh).transpose(1, 2)

        with _disable_autocast_ctx(q_normed.device):
            p_fg = torch.sigmoid(coarse_logits.float())  # [B, 1, N]
            bias_fg = torch.log(p_fg.clamp_min(1e-3)).expand(B, self.n_fg, N)
            bias_bg = torch.log((1.0 - p_fg).clamp_min(1e-3)).expand(B, self.n_bg, N)
            s_fg = self.mask_attn_bias_scale[0].float()
            s_bg = self.mask_attn_bias_scale[1].float()
            attn_bias = torch.cat([s_fg * bias_fg, s_bg * bias_bg], dim=1).unsqueeze(1)  # [B, 1, Q, N]

        y = F.scaled_dot_product_attention(
            q_h, k_h, v_h, attn_mask=attn_bias.to(dtype=q_h.dtype)
        )
        return self.ca_o(y.transpose(1, 2).reshape(B, Q, C))

    def _self_attn(self, q_normed: torch.Tensor) -> torch.Tensor:
        """Query-to-Query Self-Attention (`16 x 16` object vs distractor competition)."""
        B, Q, C = q_normed.shape
        H, Dh = self.num_heads, self.head_dim
        q_h = self.sa_q(q_normed).view(B, Q, H, Dh).transpose(1, 2)
        k_h = self.sa_k(q_normed).view(B, Q, H, Dh).transpose(1, 2)
        v_h = self.sa_v(q_normed).view(B, Q, H, Dh).transpose(1, 2)
        y = F.scaled_dot_product_attention(q_h, k_h, v_h)
        return self.sa_o(y.transpose(1, 2).reshape(B, Q, C))

    def _step_single_frame(
        self,
        q_prev: torch.Tensor,
        k_sp_t: torch.Tensor,
        v_sp_t: torch.Tensor,
        *,
        loop_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run `K` weight-tied refinement iterations + causal gated state update for ONE frame `t`."""
        q_cur = q_prev
        coarse_logits = self._compute_mask_logits(q_cur, k_sp_t)  # [B, 1, N] FP32

        for k in range(loop_k):
            slot_k = min(k, self.num_step_slots - 1)
            step_emb = self.step_embeds[slot_k].to(dtype=q_cur.dtype)  # [1, Q, Dq]
            q_work = q_cur + step_emb
            # 1. Mask-guided cross-attention (`Q <- spatial`)
            q_work = q_work + self._cross_attn(self.norm_ca_q[slot_k](q_work), k_sp_t, v_sp_t, coarse_logits)
            # 2. Query-to-query self-attention (`16 x 16` competition)
            q_work = q_work + self._self_attn(self.norm_sa[slot_k](q_work))
            # 3. Query SwiGLU FFN (`Dq -> 2*Dq -> Dq`)
            h_ffn = self.norm_ffn[slot_k](q_work)
            q_work = q_work + self.ffn_w2(F.silu(self.ffn_w1(h_ffn)) * self.ffn_w3(h_ffn))
            # Zero-init per-iter residual output gate for saddle-point-free stable convergence
            dg = self.delta_gates[slot_k].to(dtype=q_cur.dtype).view(1, 1, self.d_q)
            q_cur = q_cur + dg * (q_work - q_cur)
            # 4. Coarse mask logit refinement
            ms = self.mask_step_scales[slot_k].float()
            coarse_logits = coarse_logits + ms * self._compute_mask_logits(q_cur, k_sp_t)

        # Causal temporal recurrent gated state update (`O(1)` online video state!)
        gate_in = torch.cat([self.state_norm_prev(q_prev), self.state_norm_new(q_cur)], dim=-1)
        g_t = torch.sigmoid(self.state_gate_proj(gate_in).float()).to(dtype=q_cur.dtype)
        q_t = q_prev + g_t * (q_cur - q_prev)
        coarse_logits = coarse_logits + self.mask_out_scale.float() * self._compute_mask_logits(q_t, k_sp_t)
        return q_t, coarse_logits

    def forward(
        self,
        x_top: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        online_state: torch.Tensor | None = None,
        loop_k: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Refine `x_top: [B, T, Hp, Wp, D]` via `K` query/mask iterations.

        Returns:
          - `x_top_refined`: `[B, T, Hp, Wp, D]` (bit-exact `x_top` at Step 0 when `out_gate == 0.0`!)
          - `qm_coarse_logits`: `[B, T, 1, Hp, Wp]` FP32 coarse mask logits for lightweight BCE+Dice supervision
          - `q_state_last`: `[B, Q, D_q]` fixed-size `O(1)` online video object+distractor state after frame `T-1`
        """
        B, T, Hp, Wp, D = x_top.shape
        N = Hp * Wp
        eff_k = self.active_loop_k if loop_k is None else int(loop_k)
        if eff_k < 0:
            raise ValueError(f"QueryMaskRefinerLoop loop_k must be >= 0, got {eff_k}")

        x_flat = x_top.reshape(B, T, N, D)
        # Pre-project spatial trunk top features ONCE outside the loop!
        k_sp = self.sp_k_norm(self.sp_k_proj(x_flat))  # [B, T, N, Dq]
        v_sp = self.sp_v_proj(x_flat)  # [B, T, N, Dq]

        if online_state is None:
            q_prev = self._seed_queries_from_prompt(k_sp[:, 0], v_sp[:, 0], prompt_mask, Hp, Wp).to(dtype=k_sp.dtype)
        else:
            if online_state.shape != (B, self.num_queries, self.d_q):
                raise ValueError(
                    f"QueryMaskRefinerLoop online_state expected shape {(B, self.num_queries, self.d_q)}, "
                    f"got {tuple(online_state.shape)}"
                )
            q_prev = online_state.to(device=k_sp.device, dtype=k_sp.dtype)
            if self.training and torch.is_grad_enabled():
                q_prev = q_prev + ((self.base_queries.sum() + self.bg_sim_bias) * 0.0).to(dtype=q_prev.dtype)

        q_seq: list[torch.Tensor] = []
        coarse_seq: list[torch.Tensor] = []
        for t in range(T):
            q_prev, coarse_t = self._step_single_frame(q_prev, k_sp[:, t], v_sp[:, t], loop_k=eff_k)
            q_seq.append(q_prev)
            coarse_seq.append(coarse_t)

        q_all = torch.stack(q_seq, dim=1)  # [B, T, Q, Dq]
        coarse_all = torch.stack(coarse_seq, dim=1)  # [B, T, 1, N] FP32
        qm_coarse_logits = coarse_all.view(B, T, 1, Hp, Wp)

        # Vectorized spatial read-back (`pixels <- refined queries` + refined mask prob)
        BT = B * T
        H, Dh = self.num_heads, self.head_dim
        q_bt = self.p2q_norm(q_all.reshape(BT, self.num_queries, self.d_q))
        rk = self.p2q_k_proj(q_bt).view(BT, self.num_queries, H, Dh).transpose(1, 2)  # [BT, H, Q, Dh]
        rv = self.p2q_v_proj(q_bt).view(BT, self.num_queries, H, Dh).transpose(1, 2)  # [BT, H, Q, Dh]
        rq = k_sp.reshape(BT, N, H, Dh).transpose(1, 2)  # [BT, H, N, Dh]
        readout = F.scaled_dot_product_attention(rq, rk, rv).transpose(1, 2).reshape(BT, N, self.d_q)
        coarse_prob = torch.sigmoid(coarse_all.reshape(BT, N, 1)).to(dtype=readout.dtype)
        readout = readout + self.mask_to_readout(coarse_prob)
        delta_x = self.sp_out_proj(self.p2q_out_norm(readout)).view(B, T, Hp, Wp, D)

        # Zero-initialized channel-wise output gate -> exact 0.00e+00 Step-0 identity vs h4k4_untied_8l!
        og = self.out_gate.to(dtype=x_top.dtype).view(1, 1, 1, 1, D)
        x_top_refined = x_top + og * delta_x.to(dtype=x_top.dtype)
        return x_top_refined, qm_coarse_logits, q_prev

    @torch.no_grad()
    def collect_diagnostics(self) -> dict[str, Any]:
        og = self.out_gate.detach().float()
        dg = self.delta_gates.detach().float()
        ms = self.mask_step_scales.detach().float()
        return {
            "arm": self.cfg.arm,
            "num_queries": self.num_queries,
            "n_fg": self.n_fg,
            "n_bg": self.n_bg,
            "d_q": self.d_q,
            "num_heads": self.num_heads,
            "ffn_hidden": self.ffn_hidden,
            "loop_k": int(self.active_loop_k),
            "num_step_slots": int(self.num_step_slots),
            "qm_params": self.param_count(),
            "qm_params_m": round(self.param_count() / 1e6, 4),
            "coarse_loss_weight": self.coarse_loss_weight,
            "out_gate_rms": round(float(og.pow(2).mean().sqrt().item()), 5),
            "out_gate_absmax": round(float(og.abs().max().item()), 5),
            "delta_gate_rms": round(float(dg.pow(2).mean().sqrt().item()), 5),
            "delta_gate_per_k_rms": [round(float(dg[k].pow(2).mean().sqrt().item()), 5) for k in range(self.num_step_slots)],
            "mask_step_scales": [round(float(ms[k].item()), 5) for k in range(self.num_step_slots)],
        }


def compute_qm_coarse_mask_loss(
    qm_coarse_logits: torch.Tensor,
    target_masks: torch.Tensor,
    *,
    ignore_pixel_mask: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Lightweight FP32 BCE + Soft Dice auxiliary supervision on `qm_coarse_logits: [B, T, 1, Hp, Wp]`.

    Legacy per-sample-mean semantics (the `qm_loss="legacy"` contract), G17-hardened:
      * void pixels (non-finite / `> 1.5` / `< -0.5` targets, non-finite or `> 0.5` ignore entries) void their coarse
        cell; void cells / frames are removed with `torch.where` (never `x * 0`: NaN / Inf can no longer leak into
        the value or the gradient through `NaN * 0`);
      * fully-void lanes (no valid cell) are excluded from the per-sample mean denominator (they used to dilute the
        mean as zero-loss lanes); negative / non-finite `sample_weights` count as 0; an all-void batch gives 0.
    Clean inputs (nothing void, finite weights) are bit-identical to the original implementation."""
    B, T, C, Hp, Wp = qm_coarse_logits.shape
    logits = qm_coarse_logits.float()

    tgt = target_masks.float()
    if tgt.ndim == 4:
        tgt = tgt.unsqueeze(2)
    void_px = (~torch.isfinite(tgt)) | (tgt > 1.5) | (tgt < -0.5)
    tgt = torch.where(void_px, torch.zeros_like(tgt), tgt)
    if tgt.shape[2] > C:
        tgt = tgt.amax(dim=2, keepdim=True)
        void_px = void_px.any(dim=2, keepdim=True)
    if tgt.shape[-2:] != (Hp, Wp):
        H0, W0 = tgt.shape[-2], tgt.shape[-1]
        tgt = F.adaptive_avg_pool2d(tgt.reshape(B * T, C, H0, W0), (Hp, Wp)).view(B, T, C, Hp, Wp)
        void_c = F.adaptive_max_pool2d(void_px.float().reshape(B * T, C, H0, W0), (Hp, Wp)).view(B, T, C, Hp, Wp) > 0.5
    else:
        void_c = void_px
    tgt = tgt.clamp(0.0, 1.0)

    valid_b = ~void_c
    if ignore_pixel_mask is not None:
        ign = ignore_pixel_mask.float()
        if ign.ndim == 4:
            ign = ign.unsqueeze(2)
        ign_v = ((~torch.isfinite(ign)) | (ign > 0.5)).float()
        if ign_v.shape[2] > 1:
            ign_v = ign_v.amax(dim=2, keepdim=True)
        if ign_v.shape[-2:] != (Hp, Wp):
            ign_v = F.adaptive_max_pool2d(ign_v.reshape(B * T, 1, ign_v.shape[-2], ign_v.shape[-1]), (Hp, Wp)).view(B, T, 1, Hp, Wp)
        valid_b = valid_b & (ign_v <= 0.5)
    if valid_frame_mask is not None:
        vf = valid_frame_mask.float().view(B, T, 1, 1, 1)
        valid_b = valid_b & torch.isfinite(vf) & (vf > 0.5)
    valid = valid_b.float()
    zero = torch.zeros_like(logits)
    lg = torch.where(valid_b, logits, zero)
    tg = torch.where(valid_b, tgt, zero)

    # Masked per-sample BCE
    bce_map = torch.where(valid_b, F.binary_cross_entropy_with_logits(lg, tg, reduction="none"), zero)
    n_valid = valid.sum(dim=(1, 2, 3, 4))
    bce_per = bce_map.sum(dim=(1, 2, 3, 4)) / n_valid.clamp_min(1.0)

    # Masked per-sample Soft Dice
    probs = torch.where(valid_b, torch.sigmoid(lg), zero)
    inter = (probs * tg).sum(dim=(1, 2, 3, 4))
    denom = probs.sum(dim=(1, 2, 3, 4)) + tg.sum(dim=(1, 2, 3, 4))
    dice_per = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)

    loss_per = 0.5 * bce_per + 0.5 * dice_per
    has = n_valid > 0
    loss_per = torch.where(has, loss_per, torch.zeros_like(loss_per))
    if sample_weights is not None:
        sw = sample_weights.float().to(device=logits.device).view(B)
        sw = torch.where(torch.isfinite(sw) & has, sw, torch.zeros_like(sw)).clamp_min(0.0)
        return (loss_per * sw).sum() / sw.sum().clamp_min(1e-6)
    # all lanes valid -> exactly the legacy `mean`; otherwise the mean over lanes that carry any valid cell
    return torch.where(has.all(), loss_per.mean(), loss_per.sum() / has.float().sum().clamp_min(1.0))


_QM_DICT_MISSING = object()


def _qm_refiner_corrgdn2_forward(
    self: Any,
    frames_rgb: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    return_aux: bool = False,
    valid_objects: torch.Tensor | None = None,
    id_perm: torch.Tensor | None = None,
    online_state: torch.Tensor | None = None,
    qm_loop_k: int | None = None,
) -> dict[str, Any]:
    """Non-invasive `CorrHyena4DV3.forward` wrapper running `qm_refiner` right after `norm_f` and before `decoder`.

    Preserves 100% of upstream `CorrHyena4DV3.forward` (`S14 L2`, `NVFP4`, `MXFP8`, `S15 FP8 SDPA`,
    `regional_compile`, `grad_checkpoint`, `causal_temporal`) with zero code duplication!
    """
    qm_refiner: QueryMaskRefinerLoop | None = getattr(self, "qm_refiner", None)
    if qm_refiner is None:
        return self._qm_orig_forward(
            frames_rgb,
            prompt_mask,
            return_aux=return_aux,
            valid_objects=valid_objects,
            id_perm=id_perm,
        )

    real_decoder = getattr(self, "decoder")
    captured: dict[str, torch.Tensor] = {}

    def _decoder_bridge(*dec_args: Any, **dec_kwargs: Any) -> dict[str, Any]:
        if dec_args:
            taps_in = dec_args[0]
            rest_args = dec_args[1:]
            taps_in_kw = False
        else:
            taps_in = dec_kwargs["taps"]
            rest_args = ()
            taps_in_kw = True

        x_top = taps_in[-1]
        x_top_ref, qm_coarse_logits, q_state_last = qm_refiner(
            x_top,
            prompt_mask,
            online_state=online_state,
            loop_k=qm_loop_k,
        )
        captured["qm_coarse_logits"] = qm_coarse_logits
        captured["qm_online_state"] = q_state_last
        new_taps = [*taps_in[:-1], x_top_ref]
        if taps_in_kw:
            new_kw = dict(dec_kwargs)
            new_kw["taps"] = new_taps
            return real_decoder(*rest_args, **new_kw)
        return real_decoder(new_taps, *rest_args, **dec_kwargs)

    prev_dec = self.__dict__.get("decoder", _QM_DICT_MISSING)
    self.__dict__["decoder"] = _decoder_bridge
    try:
        out = self._qm_orig_forward(
            frames_rgb,
            prompt_mask,
            return_aux=return_aux,
            valid_objects=valid_objects,
            id_perm=id_perm,
        )
    finally:
        if prev_dec is _QM_DICT_MISSING:
            self.__dict__.pop("decoder", None)
        else:
            self.__dict__["decoder"] = prev_dec

    if "qm_coarse_logits" in captured:
        out["qm_coarse_logits"] = captured["qm_coarse_logits"]
    if "qm_online_state" in captured:
        out["qm_online_state"] = captured["qm_online_state"]
    return out


def patch_corrgdn2_with_query_mask_refiner(
    model: nn.Module,
    qm_cfg: QueryMaskRefinerConfig,
) -> QueryMaskRefinerLoop:
    """Attach `QueryMaskRefinerLoop` cleanly onto `CorrHyena4DV3` (idempotent & reversible, zero upstream edits)."""
    vos = unwrap_vos_model(model)
    if hasattr(vos, "_qm_orig_forward"):
        unpatch_corrgdn2_with_query_mask_refiner(vos)
    ref_p = next(vos.parameters())
    refiner = QueryMaskRefinerLoop(int(vos.config.d_model), qm_cfg, device=ref_p.device)
    vos.qm_refiner = refiner  # type: ignore[attr-defined]
    vos._qm_orig_forward = vos.forward  # type: ignore[attr-defined]
    vos.forward = types.MethodType(_qm_refiner_corrgdn2_forward, vos)  # type: ignore[method-assign]
    return refiner


def unpatch_corrgdn2_with_query_mask_refiner(model: nn.Module) -> bool:
    """Remove `QueryMaskRefinerLoop` patch and restore exact previous `CorrHyena4DV3.forward`."""
    vos = unwrap_vos_model(model)
    if not hasattr(vos, "_qm_orig_forward"):
        return False
    vos.forward = vos._qm_orig_forward  # type: ignore[method-assign]
    delattr(vos, "_qm_orig_forward")
    if hasattr(vos, "qm_refiner"):
        delattr(vos, "qm_refiner")
    return True


def estimate_h4k4_forward_flops(
    model: nn.Module,
    *,
    t_len: int = 8,
    img_size: int = 512,
    qm_loop_k: int | None = None,
) -> dict[str, Any]:
    """Analytic forward (`B=1`, `2*M*N*K`) FLOP accounting for trunk, Loop-2 `[L6, L7]`, and `QueryMaskRefinerLoop`.

    Conservative comparison: computes `%` overhead against **trunk-only** (`8L` mixers + FA3D attention + dense/MoE MLPs),
    which is strictly a tighter upper bound than `%` of full end-to-end model (stem + mid_corr + trunk + decoder)!
    """
    vos = unwrap_vos_model(model)
    patch_size = int(getattr(vos.config, "patch_size", 16))
    Hp = max(1, int(img_size) // patch_size)
    Wp = max(1, int(img_size) // patch_size)
    T = int(t_len)
    N_sp = Hp * Wp
    L_tok = T * N_sp
    R = int(getattr(vos.config, "num_registers", 0)) + int(getattr(vos.config, "delta_num_anchors", 0))
    L_full = L_tok + R
    D = int(vos.config.d_model)

    per_block_flops: list[int] = []
    for blk in vos.blocks:
        orig_blk = getattr(blk, "_orig_mod", blk)
        orig_mixer = getattr(orig_blk.mixer, "_orig_mod", orig_blk.mixer)
        orig_mlp = getattr(orig_blk.mlp, "_orig_mod", orig_blk.mlp)
        kind = getattr(orig_blk, "kind", "A")
        L_m = L_tok if kind == "H" else L_full

        # Mixer linear projections (wq, wk, wv, wo)
        mix_linear_params = 0
        for pname in ("wq", "wk", "wv", "wo"):
            lin = getattr(orig_mixer, pname, None)
            if isinstance(lin, nn.Linear):
                mix_linear_params += int(lin.in_features) * int(lin.out_features)
        mix_flops = 2 * L_m * mix_linear_params

        # FlashAttention3D Q@K^T + P@V FLOPs (accounts for AsymKV pooling stride!)
        if kind == "A":
            asym_stride = int(getattr(orig_mixer, "asym_kv_stride", 1))
            if asym_stride > 1:
                # Frame t=0 stays full-res; frames t>=1 pooled by stride^2
                l_kv = R + N_sp + max(0, T - 1) * max(1, (Hp // asym_stride) * (Wp // asym_stride))
            else:
                l_kv = L_m
            mix_flops += 4 * L_m * l_kv * D

        # MLP / VideoGroupedMoE active FLOPs
        if isinstance(orig_mlp, VideoGroupedMoE):
            pc = orig_mlp.parameter_counts()
            active_mlp_w = (
                int(orig_mlp.proj.in_features) * int(orig_mlp.proj.out_features)
                + int(orig_mlp.merge.in_features) * int(orig_mlp.merge.out_features)
                + int(orig_mlp.shared.fc1.in_features) * int(orig_mlp.shared.fc1.out_features)
                + int(orig_mlp.shared.fc2.in_features) * int(orig_mlp.shared.fc2.out_features)
                + int(pc["experts_active"])
                + int(orig_mlp.router_w.numel())
            )
            mlp_flops = 2 * L_m * active_mlp_w
        else:
            mlp_w = 0
            for pname in ("w1", "w2", "w3"):
                lin = getattr(orig_mlp, pname, None)
                if isinstance(lin, nn.Linear):
                    mlp_w += int(lin.in_features) * int(lin.out_features)
            mlp_flops = 2 * L_m * mlp_w

        per_block_flops.append(int(mix_flops + mlp_flops))

    base_trunk_flops = sum(per_block_flops)
    loop_ctrl: LoopedMoEController | None = getattr(vos, "loop_ctrl", None)
    loop_extra_flops = (
        sum(per_block_flops[bi] for bi in loop_ctrl.loop_block_indices)
        if (loop_ctrl is not None and loop_ctrl.active)
        else 0
    )
    loop_k2_max_flops = (
        sum(per_block_flops[bi] for bi in loop_ctrl.loop_block_indices)
        if loop_ctrl is not None
        else 0
    )
    qm_refiner: QueryMaskRefinerLoop | None = getattr(vos, "qm_refiner", None)
    qm_flops = qm_refiner.estimate_flops(T, Hp, Wp, loop_k=qm_loop_k) if qm_refiner is not None else 0

    total_trunk_plus_refiner = base_trunk_flops + loop_extra_flops + qm_flops
    return {
        "t_len": T,
        "img_size": int(img_size),
        "hp": Hp,
        "wp": Wp,
        "base_trunk_gflops": round(base_trunk_flops / 1e9, 2),
        "loop_extra_gflops": round(loop_extra_flops / 1e9, 2),
        "loop_k2_max_gflops": round(loop_k2_max_flops / 1e9, 2),
        "qm_refiner_gflops": round(qm_flops / 1e9, 3),
        "total_trunk_gflops": round(total_trunk_plus_refiner / 1e9, 2),
        "loop_pct_of_trunk": round(100.0 * loop_k2_max_flops / max(base_trunk_flops, 1), 2),
        "qm_pct_of_trunk": round(100.0 * qm_flops / max(base_trunk_flops, 1), 3),
        "loop_to_qm_extra_ratio": round(loop_k2_max_flops / max(qm_flops, 1), 1) if qm_flops > 0 else None,
    }


# =============================================================================
# 4. Unified 7-Arm Builder & Exact Parameter Accounting
# =============================================================================


def build_h4k4_128m(
    arm: H4K4Arm = "h4k4_untied_8l",
    *,
    h4k4_cfg: H4K4Config | None = None,
    preset: str = SLIMB_IC2_128M_BASE_PRESET,
    loop_block_indices: tuple[int, ...] | None = None,
    tied_pairs: tuple[tuple[int, int], ...] | None = None,
    loop_active_at_init: bool | None = None,
    anchor_gate_init: float = 0.25,
    out_gate_init: float = 0.0,
    router_init_mode: Literal["independent", "copy_jitter"] = "independent",
    qm_cfg: QueryMaskRefinerConfig | None = None,
    qm_loop_k: int | None = None,
    qm_num_queries: int = 16,
    qm_d_q: int = 256,
    qm_num_heads: int = 4,
    qm_ffn_mult: int = 2,
    qm_coarse_loss_weight: float = 0.15,
    device: str | torch.device = "cuda",
    extra_model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    """Build any of the 7 Walnut Requests #3 & #4 arms cleanly on `cpu`, `meta`, or `cuda`."""
    if arm not in ALL_H4K4_ARMS:
        raise ValueError(f"Unknown arm={arm!r}; expected one of {ALL_H4K4_ARMS}")
    cfg = h4k4_cfg if h4k4_cfg is not None else H4K4Config()
    dev = torch.device(device)
    kw = cfg.to_model_kwargs()
    if extra_model_kwargs:
        kw.update(extra_model_kwargs)

    if dev.type == "meta":
        with torch.device("meta"):
            model = build_vos_model(preset, **kw)
    else:
        model = build_vos_model(preset, **kw).to(dev)

    n_blocks = len(model.blocks)
    eff_loop_idxs = (
        tuple(int(i) for i in loop_block_indices)
        if loop_block_indices is not None
        else (n_blocks - 2, n_blocks - 1)
    )
    eff_tied_pairs = (
        tuple((int(a), int(b)) for a, b in tied_pairs)
        if tied_pairs is not None
        else ((4, 6), (5, 7))
    )

    if arm == "h4k4_untied_8l":
        pass
    elif arm == "h4k4_tied_2to4_8l":
        tie_gmoe_experts_2to4(model, pairs=eff_tied_pairs)
    elif arm in ("h4k4_loop_l67_k2_bptt", "h4k4_loop_l67_k2_prog", "h4k4_loop_l67_k2_detach"):
        default_active = arm != "h4k4_loop_l67_k2_prog"
        active_flag = default_active if loop_active_at_init is None else bool(loop_active_at_init)
        loop_cfg = LoopedMoEConfig(
            arm=arm,
            loop_block_indices=eff_loop_idxs,
            active=active_flag,
            detach_between_loops=(arm == "h4k4_loop_l67_k2_detach"),
            anchor_gate_init=float(anchor_gate_init),
            out_gate_init=float(out_gate_init),
            router_init_mode=router_init_mode,
            router_init_std=float(cfg.gmoe_router_init_std),
        )
        patch_corrgdn2_with_looped_moe(model, loop_cfg)
    elif arm in QUERY_MASK_ARMS:
        default_k = 3 if arm == "h4k4_query_mask_k3" else 2
        eff_qm_cfg = (
            qm_cfg
            if qm_cfg is not None
            else QueryMaskRefinerConfig(
                arm=arm,
                num_queries=int(qm_num_queries),
                d_q=int(qm_d_q),
                num_heads=int(qm_num_heads),
                ffn_mult=int(qm_ffn_mult),
                loop_k=(default_k if qm_loop_k is None else int(qm_loop_k)),
                out_gate_init=float(out_gate_init),
                coarse_loss_weight=float(qm_coarse_loss_weight),
            )
        )
        patch_corrgdn2_with_query_mask_refiner(model, eff_qm_cfg)
    else:
        raise ValueError(f"Unhandled arm={arm!r}")

    model._h4k4_arm = arm  # type: ignore[attr-defined]
    model._h4k4_cfg = cfg  # type: ignore[attr-defined]
    return model


def compute_h4k4_param_stats(model: nn.Module) -> dict[str, Any]:
    """Exact duplicate-free total, unique-active, and compute-active parameter accounting for all 7 arms."""
    vos = unwrap_vos_model(model)
    seen_all: set[int] = set()
    total_params = 0
    trainable_params = 0
    for p in vos.parameters():
        pid = id(p)
        if pid in seen_all:
            continue
        seen_all.add(pid)
        n = int(p.numel())
        total_params += n
        if p.requires_grad:
            trainable_params += n

    # Compute both:
    #   (a) unique_expert_banks: deduplicated count of stored expert banks (4 for untied/loop/qm, 2 for tied_2to4)
    #   (b) active_params_8l: standard MoE per-token active parameters across all 8 trunk layers
    #       (for tied_2to4, L4 & L6 each route top-k=4 out of 64 -> 2*k=8 active experts per bank, so exact 8L active = 128.39M!)
    seen_exp_ids: set[int] = set()
    total_stored_expert_params = 0
    total_8l_active_expert_params = 0
    per_block: list[dict[str, Any]] = []
    block_compute_active: list[int] = []
    for bi, blk in enumerate(vos.blocks):
        orig_blk = getattr(blk, "_orig_mod", blk)
        orig_mlp = getattr(orig_blk.mlp, "_orig_mod", orig_blk.mlp)
        blk_all = sum(p.numel() for p in orig_blk.parameters() if p.requires_grad)
        if isinstance(orig_mlp, VideoGroupedMoE):
            pc = orig_mlp.parameter_counts()
            exp_w1_id = id(orig_mlp.experts.w1)
            exp_w2_id = id(orig_mlp.experts.w2)
            bank_unique = (exp_w1_id not in seen_exp_ids) and (exp_w2_id not in seen_exp_ids)
            if bank_unique:
                seen_exp_ids.add(exp_w1_id)
                seen_exp_ids.add(exp_w2_id)
                total_stored_expert_params += int(pc["experts_total"])
            total_8l_active_expert_params += int(pc["experts_active"])
            blk_act = blk_all - int(pc["experts_total"] - pc["experts_active"])
            per_block.append(
                {
                    "block": bi,
                    "kind": getattr(orig_blk, "kind", "?"),
                    "mlp_type": "VideoGroupedMoE",
                    "unique_expert_bank": bank_unique,
                    "active_m": round(blk_act / 1e6, 3),
                    "total_m": round(blk_all / 1e6, 3),
                }
            )
        else:
            blk_act = blk_all
            per_block.append(
                {
                    "block": bi,
                    "kind": getattr(orig_blk, "kind", "?"),
                    "mlp_type": type(orig_mlp).__name__,
                    "unique_expert_bank": False,
                    "active_m": round(blk_act / 1e6, 3),
                    "total_m": round(blk_all / 1e6, 3),
                }
            )
        block_compute_active.append(blk_act)

    non_expert_trainable = trainable_params - total_stored_expert_params
    active_params_8l = non_expert_trainable + total_8l_active_expert_params
    loop_ctrl: LoopedMoEController | None = getattr(vos, "loop_ctrl", None)
    loop_untied_params = loop_ctrl.untied_param_count() if loop_ctrl is not None else 0
    qm_refiner: QueryMaskRefinerLoop | None = getattr(vos, "qm_refiner", None)
    qm_refiner_params = qm_refiner.param_count() if qm_refiner is not None else 0
    # Compute-active params include executing looped blocks twice when K=2 (10L effective depth!)
    loop_extra_compute = (
        sum(block_compute_active[bi] for bi in loop_ctrl.loop_block_indices)
        if loop_ctrl is not None
        else 0
    )
    eff_compute_active_k2 = active_params_8l + loop_extra_compute

    base_total_est = max(total_params - qm_refiner_params, 1)
    base_active_est = max(active_params_8l - qm_refiner_params, 1)

    return {
        "arm": getattr(vos, "_h4k4_arm", "unknown"),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "unique_active_params": active_params_8l,
        "effective_compute_active_k2_params": eff_compute_active_k2,
        "total_m": round(total_params / 1e6, 2),
        "trainable_m": round(trainable_params / 1e6, 2),
        "unique_active_m": round(active_params_8l / 1e6, 2),
        "effective_compute_active_k2_m": round(eff_compute_active_k2 / 1e6, 2),
        "total_to_unique_active_ratio": round(total_params / max(active_params_8l, 1), 3),
        "loop_untied_params": loop_untied_params,
        "loop_untied_m": round(loop_untied_params / 1e6, 4),
        "qm_refiner_params": qm_refiner_params,
        "qm_refiner_m": round(qm_refiner_params / 1e6, 4),
        "qm_pct_of_base_total": round(100.0 * qm_refiner_params / base_total_est, 3),
        "qm_pct_of_base_active": round(100.0 * qm_refiner_params / base_active_est, 3),
        "unique_expert_banks": len(seen_exp_ids) // 2,
        "per_block": per_block,
    }


# =============================================================================
# 5. Unified Routing-Slot Helpers (Loop 1 + Loop 2 Independent Biases/Counts/Telemetry)
# =============================================================================


class GMoERoutingSlot:
    """Uniform handle over either a Loop-1 `VideoGroupedMoE` or a Loop-2 `LoopedBlockUntiedState`."""

    def __init__(self, target: VideoGroupedMoE | LoopedBlockUntiedState, *, block_idx: int, loop_idx: int) -> None:
        self.target = target
        self.block_idx = int(block_idx)
        self.loop_idx = int(loop_idx)
        self.slot_name = f"L{self.block_idx}_loop{self.loop_idx}"

    @property
    def groups(self) -> int:
        return int(self.target.groups)

    @property
    def experts_per_group(self) -> int:
        return int(self.target.experts_per_group)

    @property
    def route_bias(self) -> torch.Tensor:
        return self.target.route_bias

    @property
    def router_w(self) -> nn.Parameter:
        return self.target.router_w

    @property
    def last_counts(self) -> torch.Tensor | None:
        return self.target.last_counts

    @last_counts.setter
    def last_counts(self, val: torch.Tensor | None) -> None:
        self.target.last_counts = val

    @property
    def step_train_forward_ran(self) -> bool:
        return bool(self.target._step_train_forward_ran)

    @step_train_forward_ran.setter
    def step_train_forward_ran(self, val: bool) -> None:
        self.target._step_train_forward_ran = bool(val)

    @property
    def capture_router_telemetry(self) -> bool:
        return bool(self.target.capture_router_telemetry)

    @capture_router_telemetry.setter
    def capture_router_telemetry(self, val: bool) -> None:
        self.target.capture_router_telemetry = bool(val)

    @property
    def last_pmax(self) -> torch.Tensor | None:
        return self.target.last_pmax

    @property
    def last_entropy(self) -> torch.Tensor | None:
        return self.target.last_entropy

    def update_route_biases(
        self,
        bias_rate: float | None = None,
        freeze: bool = False,
        *,
        counts: torch.Tensor | None = None,
    ) -> None:
        self.target.update_route_biases(bias_rate=bias_rate, freeze=freeze, counts=counts)

    def pop_aux_loss(self) -> torch.Tensor | None:
        return self.target.pop_aux_loss()


def collect_h4k4_routing_slots(model: nn.Module) -> list[GMoERoutingSlot]:
    """Return all independent GMoE routing slots (Loop 1 `VideoGroupedMoE` + Loop 2 `LoopedBlockUntiedState`)."""
    vos = unwrap_vos_model(model)
    slots: list[GMoERoutingSlot] = []
    for bi, blk in enumerate(vos.blocks):
        orig_blk = getattr(blk, "_orig_mod", blk)
        orig_mlp = getattr(orig_blk.mlp, "_orig_mod", orig_blk.mlp)
        if isinstance(orig_mlp, VideoGroupedMoE):
            slots.append(GMoERoutingSlot(orig_mlp, block_idx=bi, loop_idx=0))
    loop_ctrl: LoopedMoEController | None = getattr(vos, "loop_ctrl", None)
    if loop_ctrl is not None:
        for st in loop_ctrl.ordered_slots():
            slots.append(GMoERoutingSlot(st, block_idx=st.block_idx, loop_idx=1))
    return slots


def alloc_h4k4_packed_counts(
    slots: Sequence[GMoERoutingSlot],
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Allocate ONE `[S, G, N']` `int64` packed count tensor across all Loop-1 + Loop-2 routing slots."""
    if not slots:
        return torch.zeros((0, 0, 0), device=device, dtype=torch.int64)
    g0, n0 = slots[0].groups, slots[0].experts_per_group
    for s in slots:
        if s.groups != g0 or s.experts_per_group != n0:
            raise ValueError(f"Non-uniform (G, N') across routing slots: ({g0}, {n0}) vs ({s.groups}, {s.experts_per_group})")
    dev = slots[0].route_bias.device if device is None else device
    return torch.zeros((len(slots), g0, n0), device=dev, dtype=torch.int64)


@torch.no_grad()
def zero_h4k4_step_counts(
    slots: Sequence[GMoERoutingSlot],
    packed_counts: torch.Tensor | None = None,
) -> None:
    if packed_counts is not None:
        packed_counts.zero_()
    for s in slots:
        s.last_counts = None
        s.target.last_aux_loss = None
        s.target.last_z_loss = None
        s.step_train_forward_ran = False


@torch.no_grad()
def accumulate_h4k4_packed_counts(
    slots: Sequence[GMoERoutingSlot],
    packed_counts: torch.Tensor,
) -> None:
    if packed_counts.shape[0] != len(slots):
        raise ValueError(f"packed_counts dim0 ({packed_counts.shape[0]}) != len(slots) ({len(slots)})")
    for idx, s in enumerate(slots):
        if s.step_train_forward_ran and s.last_counts is not None:
            packed_counts[idx].add_(s.last_counts.to(device=packed_counts.device, dtype=torch.int64))
        s.last_counts = None
        s.step_train_forward_ran = False


@torch.no_grad()
def update_h4k4_route_biases(
    slots: Sequence[GMoERoutingSlot],
    packed_counts: torch.Tensor,
    *,
    bias_rate: float | None = None,
    freeze: bool = False,
) -> None:
    """Update every routing slot's `route_bias` independently from its own counts (`freeze=True` => exact no-op)."""
    if freeze:
        return
    if packed_counts.shape[0] != len(slots):
        raise ValueError(f"packed_counts dim0 ({packed_counts.shape[0]}) != len(slots) ({len(slots)})")
    for idx, s in enumerate(slots):
        s.update_route_biases(bias_rate=bias_rate, freeze=False, counts=packed_counts[idx])


def collect_and_clear_h4k4_aux_loss(
    slots: Sequence[GMoERoutingSlot],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    total: torch.Tensor | None = None
    for s in slots:
        aux = s.pop_aux_loss()
        if aux is not None:
            total = aux if total is None else (total + aux)
    if total is None:
        dev = (slots[0].route_bias.device if slots else "cpu") if device is None else device
        return torch.zeros((), device=dev, dtype=dtype)
    return total


@torch.no_grad()
def compute_h4k4_router_telemetry(
    slots: Sequence[GMoERoutingSlot],
    packed_counts: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute overall + per-loop (`loop0`, `loop1`) router entropy, pmax, maxvio, dead_pct, and bmax."""
    if not slots:
        return {}
    out: dict[str, float] = {}

    def _summarize(subset_indices: list[int], prefix: str) -> None:
        if not subset_indices:
            return
        sub_slots = [slots[i] for i in subset_indices]
        bmax = max(float(s.route_bias.detach().abs().max().item()) for s in sub_slots)
        out[f"{prefix}bmax"] = round(bmax, 5)
        pmax_vals = [float(s.last_pmax.item()) for s in sub_slots if s.last_pmax is not None]
        if pmax_vals:
            out[f"{prefix}pmax"] = round(sum(pmax_vals) / len(pmax_vals), 5)
        if packed_counts is not None and packed_counts.numel() > 0:
            c = packed_counts[subset_indices].float()  # [S_sub, G, N']
            grp_sum = c.sum(dim=-1, keepdim=True)
            active_mask = grp_sum.squeeze(-1) > 0
            if bool(active_mask.any().item()):
                n_exp = float(c.shape[-1])
                mean_load = (grp_sum / max(n_exp, 1.0)).clamp(min=1e-9)
                max_load = c.max(dim=-1).values
                vio = ((max_load - mean_load.squeeze(-1)) / mean_load.squeeze(-1))[active_mask]
                dead = (c == 0).float().mean(dim=-1)[active_mask]
                # Exact normalized empirical routing distribution entropy in [0, 1] (works for both sigmoid & softmax!)
                p_emp = c / grp_sum.clamp(min=1.0)
                ent = -(p_emp * p_emp.clamp(min=1e-12).log()).sum(dim=-1) / max(math.log(n_exp), 1e-6)
                out[f"{prefix}load_entropy"] = round(float(ent[active_mask].mean().item()), 5)
                out[f"{prefix}maxvio"] = round(float(vio.max().item()), 4)
                out[f"{prefix}dead_pct"] = round(float(100.0 * dead.mean().item()), 2)

    all_idx = list(range(len(slots)))
    l0_idx = [i for i, s in enumerate(slots) if s.loop_idx == 0]
    l1_idx = [i for i, s in enumerate(slots) if s.loop_idx == 1]
    _summarize(all_idx, "gmoe_")
    if l1_idx:
        _summarize(l0_idx, "gmoe_loop0_")
        _summarize(l1_idx, "gmoe_loop1_")
    return out


# =============================================================================
# 6. Optimizer Partitioning, Blackwell Stack, & EMA Buffer Shadowing
# =============================================================================


def apply_h4k4_sm103_stack(
    model: nn.Module,
    *,
    precision: str = "nvfp4",
    use_sm103_pack: bool = True,
    use_compile_conv_heads: bool = True,
    nvfp4_min_m: int = 8192,
) -> dict[str, Any]:
    """Apply Walnut's full Blackwell `sm_103` stack, sync Loop-2 `amax_ring` buffers, and assert GMoE/QM safety."""
    from gb300_speedup_lab.alf_128m.bench_alf_power_sm103 import apply_full_sm103_stack
    from second_opt.vos.fp8_linear import FP8Linear

    info = apply_full_sm103_stack(
        model,
        precision=precision,
        use_sm103_pack=use_sm103_pack,
        use_compile_conv_heads=use_compile_conv_heads,
        nvfp4_min_m=nvfp4_min_m,
    )
    vos = unwrap_vos_model(model)
    # Hard safety invariant: VideoGroupedMoE experts remain native FP32 3D nn.Parameters (never wrapped in FP8Linear/NVFP4)!
    gmoe_layers = collect_gmoe_layers(vos)
    for gl in gmoe_layers:
        if not isinstance(gl.experts.w1, nn.Parameter) or gl.experts.w1.ndim != 3:
            raise AssertionError(f"GMoE experts.w1 corrupted by sm103 stack: {type(gl.experts.w1)}")
        if getattr(gl, "_nvfp4_enabled", False):
            raise AssertionError("VideoGroupedMoE was erroneously flagged _nvfp4_enabled=True!")
    # Hard safety invariant: QueryMaskRefinerLoop remains lossless BF16/FP32 (never converted to FP8Linear)!
    qm_refiner: QueryMaskRefinerLoop | None = getattr(vos, "qm_refiner", None)
    if qm_refiner is not None:
        bad_qm_fp8 = [n for n, m in qm_refiner.named_modules() if isinstance(m, FP8Linear)]
        if bad_qm_fp8:
            raise AssertionError(f"QueryMaskRefinerLoop linears erroneously converted to FP8Linear: {bad_qm_fp8}")
        if use_compile_conv_heads and next(qm_refiner.parameters()).is_cuda:
            # In-place compile fuses all T x K micro-ops on Q=16 queries (0 state_dict/param-ID drift,
            # respects eval_eager_guard's force_eager stance!) -> slashes +168 ms Python launch tax to ~10-15 ms!
            qm_refiner.compile(mode="default", dynamic=False)
            info["qm_refiner_compiled"] = True
    # Eagerly sync cloned Loop-2 delayed-amax rings for any looped blocks so `set_nvfp4_enabled` / reset sees them!
    l2_rings = sync_h4k4_loop2_amax_rings(vos)
    # Also verify FP8Linear conversion count for telemetry
    fp8_count = sum(1 for m in vos.modules() if isinstance(m, FP8Linear))
    nvfp4_mlp_blks = [
        bi for bi, b in enumerate(vos.blocks) if bool(getattr(getattr(b, "_orig_mod", b).mlp, "_nvfp4_enabled", False))
    ]
    nvfp4_qkv_blks = [
        bi for bi, b in enumerate(vos.blocks) if bool(getattr(getattr(b, "_orig_mod", b), "_nvfp4_qkv_enabled", False))
    ]
    info["fp8_linear_count"] = fp8_count
    info["nvfp4_mlp_blocks"] = nvfp4_mlp_blks
    info["nvfp4_qkv_blocks"] = nvfp4_qkv_blks
    info["gmoe_layer_count"] = len(gmoe_layers)
    if l2_rings:
        info["loop2_amax_rings"] = l2_rings
    return info


def build_walnut_h4k4_optimizer(
    model: nn.Module,
    *,
    lr: float = 0.025,
    aux_lr: float = 0.0011,
    weight_decay: float = 0.0046,
    mlp_lr: float = 0.00095,
    mlp_wd: float = 0.017,
    aux_conv_lr: float = 0.001,
    aux_conv_wd: float = 0.02,
    embed_weight_decay: float = 0.027,
    router_lr: float = 0.0008,
    expert_lr: float = 0.0014,
    expert_wd: float = 0.032,
    seed: int = 42,
    opt_name: str = "hyb_norokls_normuon_v3",
    use_cuda_fast_paths: bool | None = None,
) -> Any:
    """Create Walnut's exact `hyb_norokls_normuon_v3` optimizer with strict ZERO-leak & ZERO-dup assertions."""
    vos = unwrap_vos_model(model)
    part = partition_vos_model(vos)

    # 1. Hard safety invariant: ZERO loop_ctrl / qm_refiner / router / expert / norm / gate params in trunk matrix_params!
    leaks = [
        s.name
        for s in part.matrix_params
        if (
            "loop_ctrl." in s.name
            or "qm_refiner." in s.name
            or "router_w" in s.name
            or ".experts." in s.name
            or bool(getattr(s.param, "_no_muon", False))
            or bool(getattr(s.param, "_router_param", False))
            or bool(getattr(s.param, "_gmoe_expert_param", False))
            or bool(getattr(s.param, "_qm_refiner_param", False))
        )
    ]
    if leaks:
        raise AssertionError(f"Forbidden params leaked into NorMuon/NorOKLS matrix_params: {leaks}")

    ref_p = next(vos.parameters())
    on_cuda = bool(ref_p.is_cuda) if use_cuda_fast_paths is None else bool(use_cuda_fast_paths)

    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    opt_kwargs: dict[str, Any] = {
        "mlp_lr": float(mlp_lr),
        "mlp_wd": float(mlp_wd),
        "mlp_ns_precond": "aol",
        "mlp_syrk_ns_mode": "auto",
        "aux_conv_lr": float(aux_conv_lr),
        "aux_conv_wd": float(aux_conv_wd),
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": 1.5,
        "router_lr": float(router_lr),
        "expert_lr": float(expert_lr),
        "expert_wd": float(expert_wd),
        "nesterov_alpha": 0.5,
        "sketch_seed": int(seed),
        "use_tma_syrk": on_cuda,
        "exact_cov_every": 1,
        "staggered_refresh": True,
        "refresh_freq": 20,
        "stag_max_chunks": 8,
        "schur_min_block": 256,
        "split_pole_streams": on_cuda,
        "max_refresh_streams": 2,
        "bg_staggered_refresh": on_cuda,
    }
    opt = create_vos_optimizer(
        name=opt_name,
        partition=part,
        sharding=sharding,
        lr=float(lr),
        aux_lr=float(aux_lr),
        weight_decay=float(weight_decay),
        embed_weight_decay=float(embed_weight_decay),
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )

    # 2. Hard safety invariants across ALL optimizer param groups:
    #    (a) ZERO duplicate parameter IDs
    #    (b) 100% trainable parameter coverage
    #    (c) ZERO loop_ctrl / router / _no_muon params in any NorMuon/OKLS group!
    seen_opt_ids: set[int] = set()
    muon_group_prefixes = ("matrix_", "aux_conv_normuon", "aux_corr_normuon")
    loop_ctrl = getattr(vos, "loop_ctrl", None)
    loop_param_ids = {id(p) for p in loop_ctrl.parameters()} if loop_ctrl is not None else set()
    qm_refiner = getattr(vos, "qm_refiner", None)
    qm_no_wd_ids = (
        {id(p) for p in qm_refiner.parameters() if bool(getattr(p, "_no_muon", False))}
        if qm_refiner is not None
        else set()
    )
    router_ids = {id(s.router_w) for s in collect_h4k4_routing_slots(vos)}

    for g in opt.param_groups:
        gname = str(g.get("group_name", ""))
        is_muon_grp = (not bool(g.get("is_aux", True))) or gname.startswith(muon_group_prefixes)
        for p in g["params"]:
            pid = id(p)
            if pid in seen_opt_ids:
                raise AssertionError(f"Duplicate nn.Parameter tensor in optimizer group {gname!r}!")
            seen_opt_ids.add(pid)
            if is_muon_grp and (pid in loop_param_ids or pid in router_ids or bool(getattr(p, "_no_muon", False))):
                raise AssertionError(f"Protected param leaked into NorMuon/OKLS group {gname!r}!")
            if pid in router_ids and gname != "aux_router":
                raise AssertionError(f"Router param landed in {gname!r} instead of 'aux_router'!")
            if pid in loop_param_ids and pid not in router_ids:
                if float(g.get("weight_decay", 0.0)) != 0.0:
                    raise AssertionError(f"Loop-2 norm/gate param got non-zero wd={g.get('weight_decay')} in {gname!r}!")
            if pid in qm_no_wd_ids:
                if float(g.get("weight_decay", 0.0)) != 0.0:
                    raise AssertionError(f"QueryMaskRefiner norm/gate/query param got non-zero wd={g.get('weight_decay')} in {gname!r}!")

    trainable_ids = {id(p) for p in vos.parameters() if p.requires_grad}
    if seen_opt_ids != trainable_ids:
        raise AssertionError(
            f"Optimizer coverage mismatch: missing={len(trainable_ids - seen_opt_ids)}, "
            f"extra={len(seen_opt_ids - trainable_ids)}"
        )
    return opt


class LoopedGMoEBufferShadow:
    """Shadows ALL `route_bias` buffers (Loop 1 + Loop 2) in lockstep with `HexaPowerEMASWA`."""

    def __init__(self, ema: Any, slots: Sequence[GMoERoutingSlot]) -> None:
        self.ema = ema
        self.buffers: list[torch.Tensor] = [s.route_bias for s in slots]
        self.ema_shadows: dict[str, list[torch.Tensor]] = {
            f"ema_{s:.3f}": [b.detach().float().clone() for b in self.buffers]
            for s in getattr(ema, "sigmas", ())
        }
        self.swa_shadows: dict[str, list[torch.Tensor]] = {
            str(k): [b.detach().float().clone() for b in self.buffers]
            for k in getattr(ema, "swa_keys", ())
        }
        self._last_swa_counts: dict[str, int] = {k: 0 for k in self.swa_shadows}

    @torch.no_grad()
    def sync_step(self, step: int) -> None:
        if not self.buffers:
            return
        step_i = int(step)
        upd_every = max(1, int(getattr(self.ema, "update_every", 1)))
        if (step_i % upd_every) == 0:
            for s in getattr(self.ema, "sigmas", ()):
                key = f"ema_{s:.3f}"
                sh_list = self.ema_shadows.get(key)
                if sh_list is None:
                    continue
                w = 1.0 - float(self.ema.effective_decay(s, step_i))
                if w >= 1.0 - 1e-12:
                    for dst, src in zip(sh_list, self.buffers):
                        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
                elif w > 0.0:
                    for dst, src in zip(sh_list, self.buffers):
                        dst.lerp_(src.to(device=dst.device, dtype=dst.dtype), w)

        cur_swa = getattr(self.ema, "swa_counts", {}) or {}
        for k, sh_list in self.swa_shadows.items():
            c_now = int(cur_swa.get(k, 0))
            c_prev = int(self._last_swa_counts.get(k, 0))
            if c_now > c_prev:
                self._last_swa_counts[k] = c_now
                w = 1.0 / float(c_now)
                if w >= 1.0 - 1e-12:
                    for dst, src in zip(sh_list, self.buffers):
                        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
                else:
                    for dst, src in zip(sh_list, self.buffers):
                        dst.lerp_(src.to(device=dst.device, dtype=dst.dtype), w)

    def resolve(self, tag: str) -> list[torch.Tensor] | None:
        if tag in self.ema_shadows:
            return self.ema_shadows[tag]
        if tag in self.swa_shadows and self._last_swa_counts.get(tag, 0) > 0:
            return self.swa_shadows[tag]
        return None


class H4K4HexaAveragerAdapter:
    """`DualVal`-compatible wrapper around `HexaPowerEMASWA` + `LoopedGMoEBufferShadow`."""

    def __init__(
        self,
        hexa: Any,
        buf_shadow: LoopedGMoEBufferShadow | None = None,
        *,
        blend_pair: tuple[str, str, float] = ("ema_0.030", "swa_95", 0.5),
    ) -> None:
        self.hexa = hexa
        self.buf_shadow = buf_shadow
        self.blend_a, self.blend_b, self.blend_alpha = str(blend_pair[0]), str(blend_pair[1]), float(blend_pair[2])
        self.blend_tag = f"blend_{self.blend_a}_{self.blend_b}"

    def active_tags(self) -> list[str]:
        keys = list(self.hexa.available_keys())
        if self.blend_a in keys and self.blend_b in keys:
            keys.append(self.blend_tag)
        return keys

    @contextlib.contextmanager
    def _swap_buffers(self, tag: str) -> Iterator[None]:
        if self.buf_shadow is None or not self.buf_shadow.buffers:
            yield
            return
        sh_bufs: list[torch.Tensor] | None = None
        if tag == self.blend_tag:
            ba = self.buf_shadow.resolve(self.blend_a)
            bb = self.buf_shadow.resolve(self.blend_b)
            if ba is not None and bb is not None:
                a = self.blend_alpha
                sh_bufs = [(1.0 - a) * x + a * y for x, y in zip(ba, bb)]
        else:
            sh_bufs = self.buf_shadow.resolve(tag)
        if sh_bufs is None:
            yield
            return
        backup = [b.detach().clone() for b in self.buf_shadow.buffers]
        with torch.no_grad():
            for dst, src in zip(self.buf_shadow.buffers, sh_bufs):
                dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for dst, src in zip(self.buf_shadow.buffers, backup):
                    dst.copy_(src)

    @contextlib.contextmanager
    def swap_in_tag(self, tag: str) -> Iterator[bool]:
        t = str(tag)
        keys = set(self.hexa.available_keys())
        if t == self.blend_tag:
            if self.blend_a not in keys or self.blend_b not in keys:
                yield False
                return
            with self.hexa.blend_eval_context(self.blend_a, self.blend_b, alpha=self.blend_alpha), self._swap_buffers(t):
                yield True
            return
        if t not in keys:
            yield False
            return
        with self.hexa.eval_context(t), self._swap_buffers(t):
            yield True


# =============================================================================
# 7. Production `--mode bench` & `--mode train` Harness (GB300 Ready)
# =============================================================================


def _parse_prog_res(stages_str: str, mbs_str: str, default_img_size: int, default_mbs: int) -> list[tuple[int, int, float, int]]:
    if not stages_str.strip():
        return [(int(default_img_size), 8, 1.0, int(default_mbs))]
    raw_stages = [s.strip() for s in stages_str.split(",") if s.strip()]
    raw_mbs = [int(x.strip()) for x in mbs_str.split(",") if x.strip()] if mbs_str.strip() else [default_mbs] * len(raw_stages)
    if len(raw_mbs) == 1 and len(raw_stages) > 1:
        raw_mbs = raw_mbs * len(raw_stages)
    assert len(raw_mbs) == len(raw_stages), f"Mismatch between stages ({len(raw_stages)}) and mbs ({len(raw_mbs)})"
    out: list[tuple[int, int, float, int]] = []
    cum = 0.0
    for st, mb in zip(raw_stages, raw_mbs):
        parts = st.split(":")
        cum += float(parts[2])
        out.append((int(parts[0]), int(parts[1]), cum, int(mb)))
    if out:
        hw, tl, _, mb = out[-1]
        out[-1] = (hw, tl, 1.0, mb)
    return out


def _build_h4k4_cfg_from_args(args: argparse.Namespace) -> H4K4Config:
    eff_prec = str(args.precision)
    return H4K4Config(
        d_model=int(args.d_model),
        d_ff=int(args.d_ff),
        kernel_groups=int(args.kernel_groups),
        img_size=int(args.img_size),
        t_len=int(args.t_len),
        causal_temporal=bool(args.causal_temporal),
        gmoe_groups=int(args.gmoe_groups),
        gmoe_experts_per_group=int(args.gmoe_experts_per_group),
        gmoe_top_k=int(args.gmoe_top_k),
        gmoe_expert_ffn=int(args.gmoe_expert_ffn),
        gmoe_shared_ffn=int(args.gmoe_shared_ffn),
        gmoe_routed_scale=float(args.gmoe_routed_scale),
        gmoe_w2_mult=float(args.gmoe_w2_mult),
        gmoe_score=str(args.gmoe_score),  # type: ignore[arg-type]
        gmoe_norm_topk=not bool(args.gmoe_no_norm_topk),
        gmoe_bias_mode=str(args.gmoe_bias_mode),  # type: ignore[arg-type]
        gmoe_bias_rate=float(args.gmoe_bias_rate),
        gmoe_bias_clip=float(args.gmoe_bias_clip),
        gmoe_aux_coef=float(args.gmoe_aux_coef),
        gmoe_router_z_loss_coef=float(args.gmoe_router_z_loss_coef),
        gmoe_z_loss_centered=not bool(args.gmoe_no_z_loss_centered),
        gmoe_norm_affine=bool(args.gmoe_norm_affine),
        gmoe_use_gluon_fc2_combine_tma=bool(args.gmoe_gluon_tma),
        use_fp8_sdpa=(eff_prec in ("nvfp4", "mxfp8")),
    )


def _build_walnut_h4k4_criterion(device: torch.device | str) -> nn.Module:
    """Exact Walnut locked R6* + IC2 criterion (`VOSLoss(v2)` + `VOSLossGen9V2`, `pass1_aux=0.25`, `unc=0.15`)."""
    from gb300_speedup_lab.alf_128m.bench_alf_power_sm103 import build_walnut_vos_criterion

    crit = build_walnut_vos_criterion(device)
    base_loss = getattr(crit, "base_criterion", getattr(crit, "base_loss", getattr(crit, "base", None)))
    if base_loss is not None:
        if hasattr(base_loss, "set_pass1_aux_weight"):
            base_loss.set_pass1_aux_weight(0.25)
        if hasattr(base_loss, "set_unc_weight"):
            base_loss.set_unc_weight(0.15)
    return crit


def _compute_vos_criterion_loss(
    criterion: Any,
    out: dict[str, Any],
    target_masks: torch.Tensor,
    *,
    ignore_pixel_mask: torch.Tensor | None = None,
    distractor_mask: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    qm_coarse_loss_weight: float = 0.0,
    return_metrics: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    loss, metrics = criterion(
        out["mask_logits"],
        target_masks,
        occ_logits=out.get("occ_logits"),
        aux_mask_logits=out.get("aux_mask_logits"),
        corr_aux_dict=out.get("corr_aux"),
        pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
        unc_logits=out.get("unc_logits"),
        ignore_pixel_mask=ignore_pixel_mask,
        distractor_mask=distractor_mask,
        valid_frame_mask=valid_frame_mask,
        sample_weights=sample_weights,
        return_metrics=return_metrics,
    )
    qm_logits = out.get("qm_coarse_logits")
    if qm_logits is not None and float(qm_coarse_loss_weight) > 0.0:
        qm_loss = compute_qm_coarse_mask_loss(
            qm_logits,
            target_masks,
            ignore_pixel_mask=ignore_pixel_mask,
            valid_frame_mask=valid_frame_mask,
            sample_weights=sample_weights,
        )
        loss = loss + float(qm_coarse_loss_weight) * qm_loss
        if isinstance(metrics, dict):
            metrics["qm_coarse_loss"] = float(qm_loss.detach().item())
    return loss, metrics


def run_bench(args: argparse.Namespace) -> dict[str, Any]:
    """Pilot throughput & 10 Hz GB300 power benchmark (`AGENTS.md` Rule 2) for one or all 7 arms."""
    from gb300_speedup_lab.alf_128m.bench_alf_power_sm103 import build_walnut_vos_criterion
    from gb300_speedup_lab.alf_128m.power_profiler import GB300PowerMonitor
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer

    dev = torch.device("cuda")
    arms_to_run: list[H4K4Arm] = list(ALL_H4K4_ARMS) if args.arm == "all" else [args.arm]  # type: ignore[list-item]
    h4k4_cfg = _build_h4k4_cfg_from_args(args)
    rows: list[dict[str, Any]] = []

    print(
        f"\n=== Walnut Requests #3/#4 GB300 Power & Throughput Bench ({len(arms_to_run)} arm(s), "
        f"{args.img_size}x{args.img_size}, T={args.t_len}, mbs={args.mbs}, prec={args.precision}) ===",
        flush=True,
    )
    for arm in arms_to_run:
        torch.manual_seed(int(args.seed))
        torch.cuda.manual_seed_all(int(args.seed))
        torch.cuda.reset_peak_memory_stats(dev)

        # For benching `prog`, measure at K=2 active so both K=1 (untied_8l) and K=2 throughput are visible
        model = build_h4k4_128m(
            arm,
            h4k4_cfg=h4k4_cfg,
            loop_active_at_init=(True if arm != "h4k4_loop_l67_k2_prog" else bool(args.bench_prog_k2)),
            anchor_gate_init=float(args.anchor_gate_init),
            out_gate_init=float(args.out_gate_init),
            qm_loop_k=args.qm_loop_k,
            qm_num_queries=int(args.qm_num_queries),
            qm_d_q=int(args.qm_d_q),
            qm_num_heads=int(args.qm_num_heads),
            qm_ffn_mult=int(args.qm_ffn_mult),
            qm_coarse_loss_weight=float(args.qm_coarse_loss_weight),
            device=dev,
        )
        pstats = compute_h4k4_param_stats(model)
        flop_stats = estimate_h4k4_forward_flops(model, t_len=int(args.t_len), img_size=int(args.img_size))
        stack_info = apply_h4k4_sm103_stack(
            model,
            precision=str(args.precision),
            use_sm103_pack=(not bool(args.no_sm103_pack)),
            use_compile_conv_heads=(not bool(args.no_compile_conv_heads)),
            nvfp4_min_m=int(args.nvfp4_min_m),
        )
        opt = build_walnut_h4k4_optimizer(
            model,
            lr=float(args.lr),
            aux_lr=float(args.aux_lr),
            weight_decay=float(args.weight_decay),
            mlp_lr=float(args.mlp_lr),
            mlp_wd=float(args.mlp_wd if args.mlp_wd is not None else 0.017),
            router_lr=float(args.gmoe_router_lr),
            expert_lr=float(args.gmoe_expert_lr),
            expert_wd=float(args.gmoe_expert_wd),
            seed=int(args.seed),
        )
        zclip = FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
        attach_clip_scale_to_optimizer(opt, zclip)
        criterion = _build_walnut_h4k4_criterion(dev)

        slots = collect_h4k4_routing_slots(model)
        packed_counts = alloc_h4k4_packed_counts(slots, device=dev)
        qm_refiner: QueryMaskRefinerLoop | None = getattr(unwrap_vos_model(model), "qm_refiner", None)
        qm_w = float(qm_refiner.coarse_loss_weight) if qm_refiner is not None else 0.0

        mbs, t_len, hw = int(args.mbs), int(args.t_len), int(args.img_size)
        frames = torch.randn(mbs, t_len, 3, hw, hw, device=dev, dtype=torch.bfloat16)
        prompt = torch.zeros(mbs, 1, hw, hw, device=dev, dtype=torch.float32)
        prompt[:, :, hw // 4 : (3 * hw) // 4, hw // 4 : (3 * hw) // 4] = 1.0
        target = prompt.unsqueeze(1).expand(mbs, t_len, 1, hw, hw).contiguous()
        valid_fm = torch.ones(mbs, t_len, device=dev, dtype=torch.bool)
        sample_w = torch.ones(mbs, device=dev, dtype=torch.float32)

        model.train()

        def _step_fn() -> torch.Tensor:
            opt.zero_grad(set_to_none=True)
            zero_h4k4_step_counts(slots, packed_counts)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                with gmoe_aux_z_loss_scope() as gmoe_acc:
                    out = model(frames, prompt, return_aux=True)
                accumulate_h4k4_packed_counts(slots, packed_counts)
                loss, _ = _compute_vos_criterion_loss(
                    criterion,
                    out,
                    target,
                    valid_frame_mask=valid_fm,
                    sample_weights=sample_w,
                    qm_coarse_loss_weight=qm_w,
                )
                if gmoe_acc.total is not None:
                    loss = loss + gmoe_acc.total / float(max(1, gmoe_acc.count))
            loss.backward()
            _ = zclip.clip(model.parameters())
            opt.step()
            update_h4k4_route_biases(slots, packed_counts, bias_rate=float(args.gmoe_bias_rate), freeze=False)
            return loss

        for _ in range(int(args.bench_warmup)):
            last_loss = _step_fn()
        torch.cuda.synchronize(dev)
        assert torch.isfinite(last_loss), f"Non-finite warmup loss in {arm}: {last_loss.item()}"
        torch.cuda.reset_peak_memory_stats(dev)

        for s in slots:
            s.capture_router_telemetry = True
        mon = GB300PowerMonitor(interval_s=0.1).start()
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        step_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        t0 = time.perf_counter()
        start_ev.record()
        n_run = 0
        while n_run < int(args.bench_steps) or (time.perf_counter() - t0) < float(args.bench_min_s):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            last_loss = _step_fn()
            e1.record()
            step_evs.append((e0, e1))
            n_run += 1
            if n_run >= max(int(args.bench_steps) * 4, 160):
                break
        end_ev.record()
        torch.cuda.synchronize(dev)
        pwr = mon.stop()

        total_ms = float(start_ev.elapsed_time(end_ev))
        per_ms = [float(a.elapsed_time(b)) for a, b in step_evs]
        mean_ms = total_ms / max(n_run, 1)
        med_ms = statistics.median(per_ms)
        clips_per_s = (mbs * 1000.0) / max(mean_ms, 1e-6)
        peak_vram_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)
        tel = compute_h4k4_router_telemetry(slots, packed_counts)
        qm_diag = qm_refiner.collect_diagnostics() if qm_refiner is not None else None

        row = {
            "arm": arm,
            "tag": args.tag or arm,
            "img_size": hw,
            "t_len": t_len,
            "mbs": mbs,
            "precision": str(args.precision),
            "params": {k: v for k, v in pstats.items() if k != "per_block"},
            "flops": flop_stats,
            "qm_diag": qm_diag,
            "n_steps": n_run,
            "mean_step_ms": round(mean_ms, 2),
            "median_step_ms": round(med_ms, 2),
            "clips_per_s": round(clips_per_s, 1),
            "peak_vram_gib": round(peak_vram_gib, 2),
            "last_loss": round(float(last_loss.item()), 4),
            "router_telemetry": tel,
            "power": pwr,
            "stack": stack_info,
        }
        rows.append(row)
        print(
            f"  [{arm:24s}] tot={pstats['total_m']:6.2f}M act={pstats['unique_active_m']:6.2f}M | "
            f"{mean_ms:6.2f} ms/st (med {med_ms:6.2f}) | {clips_per_s:5.1f} cl/s | "
            f"PWR mean={pwr.get('mean_power_w', 0):6.1f}W p95={pwr.get('p95_power_w', 0):6.1f}W "
            f"({pwr.get('pct_tdp_mean', 0):4.1f}% TDP) | VRAM={peak_vram_gib:5.2f} GiB | "
            f"H_load={tel.get('gmoe_load_entropy', 0):.3f} vio={tel.get('gmoe_maxvio', 0):.2f} bmax={tel.get('gmoe_bmax', 0):.3f}",
            flush=True,
        )

        del model, opt, zclip, criterion, frames, prompt, target, slots, packed_counts
        gc.collect()
        torch.cuda.empty_cache()

    payload = {"mode": "bench", "h4k4_cfg": h4k4_cfg.to_dict(), "results": rows}
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, default=str))
        print(f"[saved] {out_p}", flush=True)
    return payload


def _save_visual_overlay_check(
    model: nn.Module,
    val_split: Any,
    device: torch.device,
    out_dir: Path,
    tag: str,
    n_clips: int = 3,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from gb300_speedup_lab.compile_stem.regional_compile import eval_eager_guard

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    model.eval()
    with torch.inference_mode():
        batch_gpu = next(val_split.iter_gpu_batches(device=device, dtype=torch.bfloat16))
        rgb_np = val_split._batches_host[0].rgb[:n_clips]
        frames = batch_gpu.frames[:n_clips]
        prompt = batch_gpu.prompt_mask[:n_clips]
        masks_gt = batch_gpu.target_masks[:n_clips]
        with eval_eager_guard(model), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(frames, prompt.float(), return_aux=False)
        probs = torch.sigmoid(out["mask_logits"].float()).cpu().numpy()
        gt_np = masks_gt.float().cpu().numpy()
        if gt_np.ndim == 4:
            gt_np = gt_np[:, :, None, :, :]
        B, T = probs.shape[0], probs.shape[1]
        for ci in range(B):
            fig, axes = plt.subplots(1, T, figsize=(2.2 * T, 2.4), dpi=110)
            if T == 1:
                axes = [axes]
            for ti in range(T):
                raw_img = rgb_np[ci, ti]
                if raw_img.ndim == 3 and raw_img.shape[0] == 3 and raw_img.shape[-1] != 3:
                    raw_img = np.transpose(raw_img, (1, 2, 0))
                img = raw_img.astype(np.float32) / 255.0
                gt = gt_np[ci, ti, 0] > 0.5
                pr = probs[ci, ti, 0] > 0.5
                ov = img.copy()
                ov[pr, 0] = np.clip(ov[pr, 0] * 0.55 + 0.45, 0.0, 1.0)
                ov[gt, 1] = np.clip(ov[gt, 1] * 0.55 + 0.45, 0.0, 1.0)
                inter = float((gt & pr).sum())
                union = float((gt | pr).sum())
                iou = 1.0 if union == 0 else (inter / union)
                axes[ti].imshow(ov)
                axes[ti].set_title(f"t={ti} J={iou:.2f}", fontsize=8)
                axes[ti].axis("off")
            plt.tight_layout(pad=0.3)
            p_out = out_dir / f"{tag}_clip{ci}.png"
            fig.savefig(p_out)
            plt.close(fig)
            saved.append(str(p_out))
    return saved


def _evaluate_loop_k1_vs_k2(
    model: nn.Module,
    criterion: Any,
    pri_val: Any,
    device: torch.device,
) -> dict[str, Any]:
    """Compare K=1 (Pass-1 only) vs K=2 (Full Looped) on Primary Val for looped arms."""
    from gb300_frontier_archs.transfer_ablations.dual_val import evaluate_full_dual_val

    loop_ctrl: LoopedMoEController | None = getattr(unwrap_vos_model(model), "loop_ctrl", None)
    if loop_ctrl is None:
        return {}
    orig_active = bool(loop_ctrl.active)
    res: dict[str, Any] = {}
    try:
        for k_val, active_flag in ((1, False), (2, True)):
            loop_ctrl.active = active_flag
            ev = evaluate_full_dual_val(
                model,
                criterion=criterion,
                primary_split=pri_val,
                custom_split=None,
                averagers=None,
                device=device,
            )
            hl = ev.get("headline") or {}
            ws = ev.get("weight_sets") or ev.get("models") or {}
            live_pri = ws.get("live", {}).get("primary", {})
            res[f"K{k_val}"] = {
                "pri_raw_jf": hl.get("best_pri_raw_JF", hl.get("best_pri_raw_jf")),
                "pri_hmm_jf": hl.get("best_pri_hmm_JF", hl.get("best_pri_hmm_jf")),
                "pri_val_loss": live_pri.get("val_loss"),
                "pri_reappear_j": live_pri.get("reappear_J") or live_pri.get("hmm_reappear_J"),
            }
    finally:
        loop_ctrl.active = orig_active
    return res


def _evaluate_qm_loop_depths(
    model: nn.Module,
    criterion: Any,
    pri_val: Any,
    device: torch.device,
    *,
    k_values: Sequence[int] = (1, 2, 3),
) -> dict[str, Any]:
    """Compare K=1 vs K=2 vs K=3 eval-time loop depths on Primary Val for `QueryMaskRefinerLoop` arms."""
    from gb300_frontier_archs.transfer_ablations.dual_val import evaluate_full_dual_val

    qm_refiner: QueryMaskRefinerLoop | None = getattr(unwrap_vos_model(model), "qm_refiner", None)
    if qm_refiner is None:
        return {}
    res: dict[str, Any] = {}
    for k_val in k_values:
        with qm_refiner.loop_k_context(int(k_val)):
            ev = evaluate_full_dual_val(
                model,
                criterion=criterion,
                primary_split=pri_val,
                custom_split=None,
                averagers=None,
                device=device,
            )
            hl = ev.get("headline") or {}
            ws = ev.get("weight_sets") or ev.get("models") or {}
            live_pri = ws.get("live", {}).get("primary", {})
            res[f"K{int(k_val)}"] = {
                "pri_raw_jf": hl.get("best_pri_raw_JF", hl.get("best_pri_raw_jf")),
                "pri_hmm_jf": hl.get("best_pri_hmm_JF", hl.get("best_pri_hmm_jf")),
                "pri_val_loss": live_pri.get("val_loss"),
                "pri_reappear_j": live_pri.get("reappear_J") or live_pri.get("hmm_reappear_J"),
            }
    return res


def run_train(args: argparse.Namespace) -> dict[str, Any]:
    """Full Walnut-aligned 128M H4-K4 training + Dual-Val + T=16 + Router Telemetry + Power Telemetry."""
    from gb300_frontier_archs.gen8a_frontier.gen8b_r14_horizon_runner import GEN8B_BASE_AUG
    from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import R14VOSBatchPrefetcher
    from gb300_frontier_archs.moe_video.corrgdn2_128m_moe_runner import quarantine_vos_train_dataset
    from gb300_frontier_archs.synthetic_t16.evaluator import evaluate_long_horizon_t16
    from gb300_frontier_archs.transfer_ablations.dual_val import (
        DEFAULT_CUSTOM_VAL_MANIFEST,
        DEFAULT_PRIMARY_VAL_MANIFEST,
        CachedVOSValSplit,
        evaluate_full_dual_val,
    )
    from gb300_frontier_archs.transfer_ablations.recipes import DEFAULT_TRAIN_MANIFEST
    from gb300_frontier_archs.transfer_ablations.schedules import SCHEDULE_PRESETS, compute_lr_scale
    from gb300_speedup_lab.alf_128m.bench_alf_power_sm103 import build_walnut_vos_criterion
    from gb300_speedup_lab.alf_128m.power_profiler import GB300PowerMonitor
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import build_gen9_hexa_ema_swa
    from second_opt.vos.data import DistributedVOSLoader, VOSMemmapDataset

    if args.arm == "all":
        raise ValueError("--mode train requires a single --arm (not 'all')")
    arm: H4K4Arm = args.arm  # type: ignore[assignment]
    dev = torch.device("cuda")
    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed_all(int(args.seed))

    # 1. Fail-closed zero-leakage dataset quarantine (`AGENTS.md` Rule 4)
    train_ds = VOSMemmapDataset(DEFAULT_TRAIN_MANIFEST, load_siblings=True)
    quarantine_info = quarantine_vos_train_dataset(train_ds, manifest_path=DEFAULT_TRAIN_MANIFEST)
    print(
        f"[data] quarantined={quarantine_info['quarantined_clips']} -> "
        f"{quarantine_info['remaining_clips']} strictly zero-leak clips",
        flush=True,
    )

    stages = _parse_prog_res(args.prog_res_stages, args.prog_res_mbs, int(args.img_size), int(args.mbs))
    h4k4_cfg = _build_h4k4_cfg_from_args(args)
    loop_start_frac = float(args.loop_start_frac)
    init_loop_active = (
        (loop_start_frac <= 0.0)
        if arm == "h4k4_loop_l67_k2_prog"
        else True
    )

    model = build_h4k4_128m(
        arm,
        h4k4_cfg=h4k4_cfg,
        loop_active_at_init=init_loop_active,
        anchor_gate_init=float(args.anchor_gate_init),
        out_gate_init=float(args.out_gate_init),
        qm_loop_k=args.qm_loop_k,
        qm_num_queries=int(args.qm_num_queries),
        qm_d_q=int(args.qm_d_q),
        qm_num_heads=int(args.qm_num_heads),
        qm_ffn_mult=int(args.qm_ffn_mult),
        qm_coarse_loss_weight=float(args.qm_coarse_loss_weight),
        device=dev,
    )
    pstats = compute_h4k4_param_stats(model)
    flop_stats = estimate_h4k4_forward_flops(model, t_len=int(args.t_len), img_size=int(args.img_size))
    print(
        f"[model] arm={arm} | total={pstats['total_m']:.2f}M | unique_active={pstats['unique_active_m']:.2f}M "
        f"(ratio={pstats['total_to_unique_active_ratio']:.2f}x) | k2_compute_active={pstats['effective_compute_active_k2_m']:.2f}M | "
        f"expert_banks={pstats['unique_expert_banks']} | loop_untied={pstats['loop_untied_params']} | "
        f"qm_params={pstats['qm_refiner_m']:.3f}M ({flop_stats['qm_pct_of_trunk']:.2f}% trunk FLOPs)",
        flush=True,
    )

    stack_info = apply_h4k4_sm103_stack(
        model,
        precision=str(args.precision),
        use_sm103_pack=(not bool(args.no_sm103_pack)),
        use_compile_conv_heads=(not bool(args.no_compile_conv_heads)),
        nvfp4_min_m=int(args.nvfp4_min_m),
    )

    est_steps = (
        int(args.schedule_total_steps)
        if args.schedule_total_steps is not None
        else (int(args.max_steps) if args.max_steps is not None else max(200, int(round(float(args.budget_s) / 0.14))))
    )
    mlp_wd = (
        float(args.mlp_wd)
        if args.mlp_wd is not None
        else min(0.08, max(0.008, 109.9 / max(float(est_steps), 100.0)))
    )

    def _make_opt_ema() -> tuple[Any, Any, Any, LoopedGMoEBufferShadow]:
        o = build_walnut_h4k4_optimizer(
            model,
            lr=float(args.lr),
            aux_lr=float(args.aux_lr),
            weight_decay=float(args.weight_decay),
            mlp_lr=float(args.mlp_lr),
            mlp_wd=mlp_wd,
            router_lr=float(args.gmoe_router_lr),
            expert_lr=float(args.gmoe_expert_lr),
            expert_wd=float(args.gmoe_expert_wd),
            seed=int(args.seed),
        )
        zc = FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
        attach_clip_scale_to_optimizer(o, zc)
        em = build_gen9_hexa_ema_swa(model, preset="gen9_cd10", update_every=int(args.ema_update_every))
        bsh = LoopedGMoEBufferShadow(em, collect_h4k4_routing_slots(model))
        return o, zc, em, bsh

    opt, zclip, ema, buf_shadow = _make_opt_ema()
    criterion = _build_walnut_h4k4_criterion(dev)
    sched_cfg = SCHEDULE_PRESETS.get(args.schedule, SCHEDULE_PRESETS["cos_wsd_30_d2z"])
    slots = collect_h4k4_routing_slots(model)
    packed_counts = alloc_h4k4_packed_counts(slots, device=dev)
    window_counts = torch.zeros_like(packed_counts)
    qm_refiner: QueryMaskRefinerLoop | None = getattr(unwrap_vos_model(model), "qm_refiner", None)
    qm_w = float(qm_refiner.coarse_loss_weight) if qm_refiner is not None else 0.0

    # 2. Prewarm Triton/Inductor JIT outside the timed clock (zero compile noise, exact state restore!)
    if int(args.prewarm_steps) > 0:
        print(f"[prewarm] Warming up kernels on {len(stages)} stage(s)...", flush=True)
        saved_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.train()
        loop_ctrl_pw: LoopedMoEController | None = getattr(unwrap_vos_model(model), "loop_ctrl", None)
        orig_active_pw = bool(loop_ctrl_pw.active) if loop_ctrl_pw is not None else False
        modes_to_warm = [False, True] if (loop_ctrl_pw is not None and not orig_active_pw) else [orig_active_pw]
        for hw_s, tl_s, _, mb_s in stages:
            for act_flag in modes_to_warm:
                if loop_ctrl_pw is not None:
                    loop_ctrl_pw.active = act_flag
                sf = torch.randn(mb_s, tl_s, 3, hw_s, hw_s, device=dev, dtype=torch.bfloat16)
                sp = torch.zeros(mb_s, 1, hw_s, hw_s, device=dev, dtype=torch.float32)
                sp[:, :, hw_s // 4 : (3 * hw_s) // 4, hw_s // 4 : (3 * hw_s) // 4] = 1.0
                st_m = sp.unsqueeze(1).expand(mb_s, tl_s, 1, hw_s, hw_s).contiguous()
                st_ign = torch.zeros(mb_s, tl_s, 1, hw_s, hw_s, device=dev, dtype=torch.bool)
                st_dist = torch.zeros(mb_s, tl_s, 1, hw_s, hw_s, device=dev, dtype=torch.bool)
                for pw_i in range(max(2, int(args.prewarm_steps))):
                    opt.zero_grad(set_to_none=True)
                    zero_h4k4_step_counts(slots, packed_counts)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        with gmoe_aux_z_loss_scope() as gmoe_acc:
                            o_w = model(sf, sp, return_aux=True)
                        accumulate_h4k4_packed_counts(slots, packed_counts)
                        l_w, _ = _compute_vos_criterion_loss(
                            criterion,
                            o_w,
                            st_m,
                            ignore_pixel_mask=(st_ign if pw_i == 0 else None),
                            distractor_mask=(st_dist if pw_i == 0 else None),
                            qm_coarse_loss_weight=qm_w,
                        )
                        if gmoe_acc.total is not None:
                            l_w = l_w + gmoe_acc.total / float(max(1, gmoe_acc.count))
                    l_w.backward()
                    _ = zclip.clip(model.parameters())
                    opt.step()
                del sf, sp, st_m, st_ign, st_dist
        torch.cuda.synchronize(dev)
        if loop_ctrl_pw is not None:
            loop_ctrl_pw.active = orig_active_pw
        model.load_state_dict(saved_state, strict=True)
        del saved_state
        reset_h4k4_amax_rings(model)
        zero_h4k4_step_counts(slots, packed_counts)
        window_counts.zero_()
        opt, zclip, ema, buf_shadow = _make_opt_ema()
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Main training loop with 10 Hz GB300 Power Monitor & per-loop GMoE bias/telemetry
    model.train()
    total_budget_s = float(args.budget_s)
    total_target_steps = int(args.max_steps) if args.max_steps is not None else None
    sched_total_steps = (
        int(args.schedule_total_steps)
        if args.schedule_total_steps is not None
        else (total_target_steps if total_target_steps is not None else 1000)
    )

    stage_idx = 0
    cur_hw, cur_t, _cur_cum, cur_mbs = stages[stage_idx]

    def _make_prefetcher(s_idx: int, mb: int, hw: int, tl: int = 8) -> R14VOSBatchPrefetcher:
        ak = dict(GEN8B_BASE_AUG)
        if hw != 512:
            ak["target_hw"] = hw
        if tl != 8:
            ak["target_t_len"] = tl
        ldr = DistributedVOSLoader(
            train_ds,
            batch_size=mb,
            rank=0,
            world_size=1,
            seed=int(args.data_seed) + s_idx * 17,
        )
        return R14VOSBatchPrefetcher(ldr, dev, **ak)

    prefetcher = _make_prefetcher(stage_idx, cur_mbs, cur_hw, cur_t)
    loop_ctrl: LoopedMoEController | None = getattr(unwrap_vos_model(model), "loop_ctrl", None)
    loop_activated_step: int | None = 0 if (loop_ctrl is not None and loop_ctrl.active) else None

    step = 0
    total_clips = 0
    skipped_nonfinite = 0
    consec_nonfinite = 0
    step_times_ms: list[float] = []
    loss_history: list[tuple[int, float]] = []
    telemetry_history: list[dict[str, Any]] = []

    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    pwr_mon = GB300PowerMonitor(interval_s=0.1).start()
    t_start = time.perf_counter()

    try:
        while True:
            elapsed_local = time.perf_counter() - t_start
            if total_target_steps is not None and step >= total_target_steps:
                break
            if total_target_steps is None and elapsed_local >= total_budget_s:
                break

            next_step = step + 1
            if total_target_steps is not None:
                progress = min(1.0, next_step / max(sched_total_steps, 1))
                lr_sc = compute_lr_scale(sched_cfg, min(next_step, sched_total_steps), sched_total_steps)
            else:
                denom_s = float(args.schedule_total_s) if args.schedule_total_s is not None else total_budget_s
                progress = min(1.0, elapsed_local / max(denom_s, 1e-6))
                sched_step = 1 + int(round(progress * 999))
                lr_sc = compute_lr_scale(sched_cfg, sched_step, 1000)

            # Progressive resolution switching (resets Loop-1 & Loop-2 delayed-amax rings cleanly!)
            new_stage_idx = stage_idx
            while new_stage_idx + 1 < len(stages) and progress >= stages[new_stage_idx][2]:
                new_stage_idx += 1
            if new_stage_idx != stage_idx:
                stage_idx = new_stage_idx
                cur_hw, cur_t, _cur_cum, cur_mbs = stages[stage_idx]
                reset_h4k4_amax_rings(model)
                prefetcher.close()
                prefetcher = _make_prefetcher(stage_idx, cur_mbs, cur_hw, cur_t)
                print(
                    f"[progres] step={step} progress={progress:.3f} -> stage {stage_idx}: {cur_hw}x{cur_hw} mbs={cur_mbs}",
                    flush=True,
                )

            # Progressive Loop Activation (`K=1 -> K=2` with exact 0.00e+00 zero-init out_gate!)
            if loop_ctrl is not None and (not loop_ctrl.active) and progress >= loop_start_frac:
                loop_ctrl.active = True
                loop_activated_step = next_step
                print(
                    f"[loop] Activated K=2 Untied-Router Looped MoE ({arm}) at step={next_step} (progress={progress:.3f})!",
                    flush=True,
                )

            set_lr_scale(opt, lr_sc)
            batch = prefetcher.next_batch()

            is_log_step = (next_step == 1) or ((next_step % int(args.log_every)) == 0)
            for s in slots:
                s.capture_router_telemetry = is_log_step

            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            zero_h4k4_step_counts(slots, packed_counts)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                with gmoe_aux_z_loss_scope() as gmoe_acc:
                    out = model(batch.frames, batch.prompt_mask, return_aux=True)
                accumulate_h4k4_packed_counts(slots, packed_counts)
                loss, _ = _compute_vos_criterion_loss(
                    criterion,
                    out,
                    batch.target_masks,
                    ignore_pixel_mask=batch.ignore_pixel_mask,
                    distractor_mask=batch.distractor_mask,
                    valid_frame_mask=batch.valid_frame_mask,
                    sample_weights=batch.sample_weights,
                    qm_coarse_loss_weight=qm_w,
                    return_metrics=False,
                )
                if gmoe_acc.total is not None:
                    loss = loss + gmoe_acc.total / float(max(1, gmoe_acc.count))
            loss.backward()
            grad_norm = zclip.clip(model.parameters())
            step = next_step
            total_clips += int(batch.frames.shape[0])
            opt.step()

            # Cooldown-coupled independent Loop-1 + Loop-2 bias update, frozen at progress >= 0.90!
            freeze_bias = bool(progress >= 0.90)
            eff_bias_rate = float(args.gmoe_bias_rate) * float(lr_sc)
            update_h4k4_route_biases(slots, packed_counts, bias_rate=eff_bias_rate, freeze=freeze_bias)
            window_counts.add_(packed_counts)

            ema.update(step=step, progress=progress)
            buf_shadow.sync_step(step)

            dt_ms = (time.perf_counter() - t0) * 1000.0
            step_times_ms.append(dt_ms)
            if is_log_step:
                if not bool(torch.isfinite(grad_norm).item()):
                    skipped_nonfinite += 1
                    consec_nonfinite += 1
                    if consec_nonfinite > 5:
                        raise FloatingPointError(f"Aborting after {consec_nonfinite} consecutive nonfinite grad norms")
                else:
                    consec_nonfinite = 0
                lv = float(loss.item())
                loss_history.append((step, round(lv, 4)))
                tel = compute_h4k4_router_telemetry(slots, window_counts)
                tel["step"] = step
                tel["progress"] = round(progress, 3)
                tel["bias_frozen"] = int(freeze_bias)
                if loop_ctrl is not None:
                    tel["out_gate_rms"] = round(float(loop_ctrl.out_gate.detach().float().pow(2).mean().sqrt().item()), 5)
                if qm_refiner is not None:
                    tel["qm_out_gate_rms"] = round(float(qm_refiner.out_gate.detach().float().pow(2).mean().sqrt().item()), 5)
                    tel["qm_delta_gate_rms"] = round(float(qm_refiner.delta_gates.detach().float().pow(2).mean().sqrt().item()), 5)
                telemetry_history.append(tel)
                window_counts.zero_()
                if loop_ctrl is not None:
                    k_tag = "K2" if loop_ctrl.active else "K1"
                elif qm_refiner is not None:
                    k_tag = f"QM-K{qm_refiner.active_loop_k}"
                else:
                    k_tag = "8L"
                print(
                    f"  [step {step:4d} | p={progress:.2f} | {cur_hw} mbs={cur_mbs} | {k_tag}] "
                    f"loss={lv:.4f} lr_sc={lr_sc:.3f} {dt_ms:.1f} ms/st | "
                    f"H={tel.get('gmoe_load_entropy', 0):.3f} vio={tel.get('gmoe_maxvio', 0):.2f} "
                    f"dead={tel.get('gmoe_dead_pct', 0):.1f}% bmax={tel.get('gmoe_bmax', 0):.3f}"
                    + (f" og_rms={tel.get('out_gate_rms', 0):.4f}" if loop_ctrl is not None else "")
                    + (
                        f" qm_og={tel.get('qm_out_gate_rms', 0):.4f} qm_dg={tel.get('qm_delta_gate_rms', 0):.4f}"
                        if qm_refiner is not None
                        else ""
                    ),
                    flush=True,
                )
    finally:
        prefetcher.close()

    torch.cuda.synchronize(dev)
    train_wall_s = time.perf_counter() - t_start
    pwr_summary = pwr_mon.stop()
    peak_vram_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)
    loop_diag = loop_ctrl.collect_diagnostics() if loop_ctrl is not None else None
    qm_diag = qm_refiner.collect_diagnostics() if qm_refiner is not None else None
    final_tel = compute_h4k4_router_telemetry(slots, packed_counts)

    print(
        f"\n[train done] tag={args.tag} arm={arm} steps={step} clips={total_clips} "
        f"wall={train_wall_s:.1f}s ({total_clips/max(train_wall_s,1e-6):.1f} cl/s) | "
        f"PWR mean={pwr_summary.get('mean_power_w')}W p95={pwr_summary.get('p95_power_w')}W "
        f"({pwr_summary.get('pct_tdp_mean')}% TDP) | VRAM={peak_vram_gib:.2f} GiB",
        flush=True,
    )

    if args.skip_eval:
        result = {
            "mode": "train",
            "tag": args.tag,
            "arm": arm,
            "params": {k: v for k, v in pstats.items() if k != "per_block"},
            "flops": flop_stats,
            "steps": step,
            "total_clips": total_clips,
            "train_wall_s": round(train_wall_s, 2),
            "clips_per_s": round(total_clips / max(train_wall_s, 1e-6), 2),
            "median_step_ms": round(statistics.median(step_times_ms), 2) if step_times_ms else 0.0,
            "peak_vram_gib": round(peak_vram_gib, 2),
            "power": pwr_summary,
            "loop_diag": loop_diag,
            "qm_diag": qm_diag,
            "loop_activated_step": loop_activated_step,
            "router_telemetry_final": final_tel,
            "router_telemetry_history": telemetry_history,
            "loss_history": loss_history,
        }
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(result, indent=2, default=str))
        return result

    # 4. Full Dual-Val (`598` Pri + `1,285` Cust) + Long-Horizon `T=16` + K1/K2[/K3] Diagnostic + Visual Overlays!
    print("[eval] Loading cached Dual-Val splits...", flush=True)
    pri_val = CachedVOSValSplit(DEFAULT_PRIMARY_VAL_MANIFEST, batch_size=16)
    cust_val = None if args.skip_custom_val else CachedVOSValSplit(DEFAULT_CUSTOM_VAL_MANIFEST, batch_size=16)
    averagers = None if args.eval_live_only else H4K4HexaAveragerAdapter(ema, buf_shadow)
    model.eval()

    eval_res = evaluate_full_dual_val(
        model,
        criterion=criterion,
        primary_split=pri_val,
        custom_split=cust_val,
        averagers=averagers,
        device=dev,
    )
    headline = eval_res.get("headline") or {}
    best_pri_tag = str(headline.get("best_pri_hmm_tag", "live"))

    def _run_with_best_pri(fn: Any) -> Any:
        if averagers is not None and best_pri_tag != "live" and best_pri_tag in set(averagers.active_tags()):
            with averagers.swap_in_tag(best_pri_tag) as ok:
                if ok:
                    return fn()
        return fn()

    t16_res = None
    if not args.skip_t16:
        t16_res = _run_with_best_pri(lambda: evaluate_long_horizon_t16(model, pri_val, device=dev))

    k1_vs_k2_res = {}
    if loop_ctrl is not None and loop_ctrl.active and not args.skip_k1_vs_k2_eval:
        k1_vs_k2_res = _run_with_best_pri(lambda: _evaluate_loop_k1_vs_k2(model, criterion, pri_val, dev))

    qm_k_depth_res = {}
    if qm_refiner is not None and not args.skip_k1_vs_k2_eval:
        qm_k_depth_res = _run_with_best_pri(
            lambda: _evaluate_qm_loop_depths(model, criterion, pri_val, dev, k_values=(1, 2, 3))
        )

    visual_files: list[str] = []
    if args.save_visual_overlays:
        visual_files = _run_with_best_pri(
            lambda: _save_visual_overlay_check(
                model, pri_val, dev, Path(args.save_visual_overlays), tag=args.tag, n_clips=3
            )
        )

    ws = eval_res.get("weight_sets") or eval_res.get("models") or {}
    live_pri = ws.get("live", {}).get("primary", {})
    best_pri_m = ws.get(best_pri_tag, {}).get("primary", {})
    pri_hmm = headline.get("best_pri_hmm_JF", headline.get("best_pri_hmm_jf"))
    pri_raw = headline.get("best_pri_raw_JF", headline.get("best_pri_raw_jf"))
    cust_mac = headline.get("best_cust_macro_JF", headline.get("best_cust_raw_jf"))
    t16_reapp = (t16_res or {}).get("hmm_bayes_best_reappear_J", (t16_res or {}).get("raw_reappear_J"))
    t16_jf = (t16_res or {}).get("hmm_bayes_best_JF", (t16_res or {}).get("raw_JF"))

    def _fmt_pct(v: Any) -> str:
        return f"{100.0 * float(v):.2f}%" if isinstance(v, (int, float)) else "N/A"

    print(
        f"[eval headline] tag={args.tag} arm={arm} | "
        f"Pri HMM={_fmt_pct(pri_hmm)} ({best_pri_tag}) | Pri Raw={_fmt_pct(pri_raw)} | "
        f"Pri vLoss={best_pri_m.get('val_loss', live_pri.get('val_loss'))} | "
        f"Cust Macro={_fmt_pct(cust_mac)} | T16 JF={_fmt_pct(t16_jf)} ReappJ={_fmt_pct(t16_reapp)}",
        flush=True,
    )
    if k1_vs_k2_res:
        print(f"[loop K1 vs K2] {k1_vs_k2_res}", flush=True)
    if qm_k_depth_res:
        print(f"[qm K1 vs K2 vs K3] {qm_k_depth_res}", flush=True)

    result = {
        "mode": "train",
        "tag": args.tag,
        "arm": arm,
        "seed": int(args.seed),
        "data_seed": int(args.data_seed),
        "h4k4_cfg": h4k4_cfg.to_dict(),
        "params": pstats,
        "flops": flop_stats,
        "loop_diag": loop_diag,
        "qm_diag": qm_diag,
        "loop_start_frac": loop_start_frac,
        "loop_activated_step": loop_activated_step,
        "stages": stages,
        "lr": float(args.lr),
        "aux_lr": float(args.aux_lr),
        "mlp_lr": float(args.mlp_lr),
        "mlp_wd": float(mlp_wd),
        "gmoe_router_lr": float(args.gmoe_router_lr),
        "gmoe_expert_lr": float(args.gmoe_expert_lr),
        "gmoe_expert_wd": float(args.gmoe_expert_wd),
        "steps": step,
        "total_clips": total_clips,
        "skipped_nonfinite": skipped_nonfinite,
        "train_wall_s": round(train_wall_s, 2),
        "clips_per_s": round(total_clips / max(train_wall_s, 1e-6), 2),
        "median_step_ms": round(statistics.median(step_times_ms), 2) if step_times_ms else 0.0,
        "peak_vram_gib": round(peak_vram_gib, 2),
        "power": pwr_summary,
        "leak_quarantine": {k: v for k, v in quarantine_info.items() if k != "dropped_clip_ids"},
        "stack": stack_info,
        "router_telemetry_final": final_tel,
        "router_telemetry_history": telemetry_history,
        "loss_history": loss_history,
        "headline": headline,
        "dual_val": eval_res,
        "t16_eval": t16_res,
        "loop_k1_vs_k2_eval": k1_vs_k2_res,
        "qm_k1_vs_k2_vs_k3_eval": qm_k_depth_res,
        "visual_overlays": visual_files,
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2, default=str))
        print(f"[saved] {out_p}", flush=True)
    return result


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Walnut Requests #3 & #4 — 128M H4-K4 Looped MoE vs Query/Mask Refiner Trainer & Benchmark"
    )
    ap.add_argument("--mode", type=str, default="train", choices=("train", "bench"))
    ap.add_argument(
        "--arm",
        type=str,
        default="h4k4_untied_8l",
        choices=(*ALL_H4K4_ARMS, "all"),
    )
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--out-json", type=str, default="")

    # 128M H4-K4 Architecture
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--d-ff", type=int, default=5120)
    ap.add_argument("--kernel-groups", type=int, default=128)
    ap.add_argument("--causal-temporal", action="store_true")
    ap.add_argument("--gmoe-groups", type=int, default=4)
    ap.add_argument("--gmoe-experts-per-group", type=int, default=64)
    ap.add_argument("--gmoe-top-k", type=int, default=4)
    ap.add_argument("--gmoe-expert-ffn", type=int, default=256)
    ap.add_argument("--gmoe-shared-ffn", type=int, default=1792)
    ap.add_argument("--gmoe-routed-scale", type=float, default=4.0)
    ap.add_argument("--gmoe-w2-mult", type=float, default=1.35)
    ap.add_argument("--gmoe-score", type=str, default="sigmoid", choices=("sigmoid", "softmax"))
    ap.add_argument("--gmoe-no-norm-topk", action="store_true")
    ap.add_argument("--gmoe-bias-mode", type=str, default="prop", choices=("prop", "sign"))
    ap.add_argument("--gmoe-bias-rate", type=float, default=0.01)
    ap.add_argument("--gmoe-bias-clip", type=float, default=0.40)
    ap.add_argument("--gmoe-aux-coef", type=float, default=0.0)
    ap.add_argument("--gmoe-router-z-loss-coef", type=float, default=1e-4)
    ap.add_argument("--gmoe-no-z-loss-centered", action="store_true")
    ap.add_argument("--gmoe-norm-affine", action="store_true")
    ap.add_argument("--gmoe-gluon-tma", action="store_true")

    # Looped MoE hyperparameters
    ap.add_argument("--loop-start-frac", type=float, default=0.35)
    ap.add_argument("--anchor-gate-init", type=float, default=0.25)
    ap.add_argument("--out-gate-init", type=float, default=0.0)

    # Query/Mask Iterative Refiner hyperparameters (Walnut Request #4)
    ap.add_argument("--qm-loop-k", type=int, default=None, choices=(1, 2, 3))
    ap.add_argument("--qm-num-queries", type=int, default=16)
    ap.add_argument("--qm-d-q", type=int, default=256)
    ap.add_argument("--qm-num-heads", type=int, default=4)
    ap.add_argument("--qm-ffn-mult", type=int, default=2)
    ap.add_argument("--qm-coarse-loss-weight", type=float, default=0.15)

    # Precision / sm_103 stack
    ap.add_argument("--precision", type=str, default="nvfp4", choices=("nvfp4", "mxfp8", "bf16"))
    ap.add_argument("--no-sm103-pack", action="store_true")
    ap.add_argument("--no-compile-conv-heads", action="store_true")
    ap.add_argument("--nvfp4-min-m", type=int, default=8192)

    # Training budget / schedule / optimizer
    ap.add_argument("--budget-s", type=float, default=300.0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--schedule-total-steps", type=int, default=None)
    ap.add_argument("--schedule-total-s", type=float, default=None)
    ap.add_argument("--schedule", type=str, default="cos_wsd_30_d2z")
    ap.add_argument("--img-size", type=int, default=512)
    ap.add_argument("--t-len", type=int, default=8)
    ap.add_argument("--mbs", type=int, default=16)
    ap.add_argument("--prog-res-stages", type=str, default="")
    ap.add_argument("--prog-res-mbs", type=str, default="")
    ap.add_argument("--lr", type=float, default=0.025)
    ap.add_argument("--aux-lr", type=float, default=0.0011)
    ap.add_argument("--mlp-lr", type=float, default=0.00095)
    ap.add_argument("--weight-decay", type=float, default=0.0046)
    ap.add_argument("--mlp-wd", type=float, default=None)
    ap.add_argument("--gmoe-router-lr", type=float, default=0.0008)
    ap.add_argument("--gmoe-expert-lr", type=float, default=0.0014)
    ap.add_argument("--gmoe-expert-wd", type=float, default=0.032)
    ap.add_argument("--ema-update-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-seed", type=int, default=42)
    ap.add_argument("--prewarm-steps", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=50)

    # Bench options
    ap.add_argument("--bench-warmup", type=int, default=6)
    ap.add_argument("--bench-steps", type=int, default=20)
    ap.add_argument("--bench-min-s", type=float, default=5.0)
    ap.add_argument("--bench-prog-k2", action="store_true")

    # Eval options
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-custom-val", action="store_true")
    ap.add_argument("--skip-t16", action="store_true")
    ap.add_argument("--skip-k1-vs-k2-eval", action="store_true")
    ap.add_argument("--eval-live-only", action="store_true")
    ap.add_argument("--save-visual-overlays", type=str, default="")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not args.tag:
        args.tag = f"{args.arm}_{args.mode}"
    if args.mode == "bench":
        run_bench(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
