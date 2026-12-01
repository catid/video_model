"""Production Video Grouped MoE (`VideoGroupedMoE`) layers for Gen 12 `walnut` (`8x B300`).

Implements all Rev 2 Gate-A contracts (`docs/gmoe_b300_integration_plan.md`) and Gen 12
stability guardrails (`docs/gen12_gmoe_experiment_matrix.md`, `#1178`, `#1179`):
  - Exact `G=4, d_g=512` (`D=2048`) geometry with presets `G12-A` (`1.531B / 398.8M`) and
    `G12-B` (`2.741B / 400.9M`), plus Phase-2 `G12-C` (`3.521B / 400.9M`).
  - Arbitrary input ranks (`2D [M, D]`, `3D [B, L, D]`, `5D [B, T, Hp, Wp, D]`) and clip-level
    prefix tokens (`prefix_len=8` on `G`/`A` blocks, `0` on `H` blocks).
  - Frozen `RMSNorm * sqrt(G)` (`norm_affine=False`, `eps=1e-6`) pinning `RMS(z_tilde_g) = 2.000`.
  - FP32 (FP64-preserving) `inner_norm` + `router_w` matmul inside `autocast(enabled=False)`.
  - Safe primary `routed_scale = 8.0` (configurable `gamma in {4.0, 8.0, 16.0}`) + calibrated
    `w2_mult` (`4.00` for `gamma=8`, `2.10` for `G12-A gamma=16`, `3.30` for `G12-B gamma=16`)
    and ST-MoE router z-loss (`router_z_loss_coef = 1e-3` ON by default!) with per-forward
    `GMoEAuxAccumulator` / `gmoe_aux_z_loss_scope()` (from `3fefb1d` `pilot_code_v7`).
  - Custom parameter tags (`_router_param`, `_no_weight_decay`, `_cautious=False`,
    `_cautious_wd=False`, `_eps=1e-16`; `_gmoe_expert_param`, `_gmoe_layer_idx`) re-applied inside
    `_apply()` so they survive `.to()` / `.to_empty()`.
  - Training-only grad-enabled `last_counts` boundary (`self.training and torch.is_grad_enabled()`)
    plus outer-boundary `[L, G, N']` `int64` packed count helpers and cooldown-coupled
    `update_route_biases(bias_rate, freeze=False)` (`u(t) = 0.01 * lr_scale(t)`, hard-freeze at
    `progress >= 0.90` BF16-CD).
  - Default `136/136`-audited Triton path (`expert_ops.expert_ffn`) with strictly opt-in
    `fused_router_sort` and `gluon_tcgen05_moe` (`use_gluon_fc2_combine_tma`,
    `use_gluon_infer_resident`).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math
import threading
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .expert_ops import ACTS, expert_ffn
from .fused_router_sort import MAX_TRITON_N, fused_grouped_topk_route
from .routing import (
    _atleast_fp32,
    expert_counts,
    grouped_topk_route,
    load_balance_aux_loss,
    router_z_loss,
    router_z_loss_from_lse,
    update_lossfree_bias,
    update_lossfree_bias_prop,
)

# Thread-local active per-forward aux/z-loss accumulator (safe under grad_checkpoint recompute:
# cleared on exiting `gmoe_aux_z_loss_scope()` BEFORE backward runs!).
_AUX_TLS = threading.local()


class GMoEAuxAccumulator:
    """Per-forward differentiable accumulator for GMoE aux + ST-MoE router z-loss (`3fefb1d`)."""

    def __init__(self) -> None:
        self.total: torch.Tensor | None = None
        self.z_loss_total: torch.Tensor | None = None
        self.count: int = 0

    def add(self, aux: torch.Tensor, z_loss: torch.Tensor | None = None) -> None:
        # Defense-in-depth (`[G12-P2-1]`): never let a `no_grad` call detach an active grad graph.
        if (not torch.is_grad_enabled()) and (self.total is not None and self.total.requires_grad):
            return
        self.total = aux if self.total is None else (self.total + aux)
        if z_loss is not None:
            self.z_loss_total = z_loss if self.z_loss_total is None else (self.z_loss_total + z_loss)
        self.count += 1

    def value(self, *, device: torch.device | str | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self.total is None:
            return torch.zeros((), device=device, dtype=dtype)
        return self.total

    def z_loss_value(
        self, *, device: torch.device | str | None = None, dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        if self.z_loss_total is None:
            return torch.zeros((), device=device, dtype=dtype)
        return self.z_loss_total

    def reset(self) -> None:
        self.total = None
        self.z_loss_total = None
        self.count = 0


def get_active_gmoe_aux_accumulator() -> GMoEAuxAccumulator | None:
    return getattr(_AUX_TLS, "active", None)


@contextmanager
def gmoe_aux_z_loss_scope(accumulator: GMoEAuxAccumulator | None = None) -> Iterator[GMoEAuxAccumulator]:
    """Capture differentiable `aux + router_z_loss` from all `VideoGroupedMoE` layers in one forward.

    Exits BEFORE `loss.backward()`, so `grad_checkpoint(use_reentrant=False)` recompute never
    double-accumulates or retains stale graph references.
    """
    acc = GMoEAuxAccumulator() if accumulator is None else accumulator
    prev = getattr(_AUX_TLS, "active", None)
    _AUX_TLS.active = acc
    try:
        yield acc
    finally:
        _AUX_TLS.active = prev


@dataclass(frozen=True)
class GMoEConfig:
    """Configuration for a `VideoGroupedMoE` trunk FFN block."""

    d_model: int = 2048
    groups: int = 4
    experts_per_group: int = 128
    top_k: int = 8
    expert_ffn: int = 192
    shared_ffn: int = 2176
    routed_scale: float = 8.0
    out_std: float = 0.005
    w2_mult: float = 4.00
    aux_coef: float = 0.0
    router_z_loss_coef: float = 1e-3
    recalibrate_aux: bool = True
    bias_rate: float = 0.01
    bias_mode: str = "prop"
    bias_clip: float = 0.0
    norm_affine: bool = False
    score: str = "softmax"
    norm_topk: bool = False
    act: str = "swiglu"
    use_fused_router: bool = True
    use_gluon_fc2_combine_tma: bool = False
    use_gluon_infer_resident: bool = False
    strict_fp32_router: bool = False
    router_init_std: float = 0.02
    z_loss_centered: bool = False

    def to_kwargs(self) -> dict[str, Any]:
        return asdict(self)


# Canonical Gen 12 presets (`docs/gen12_gmoe_experiment_matrix.md` + `#1179`, `D=2048, L=8`).
# Safe primary defaults use `routed_scale=8.0, w2_mult=4.00, router_z_loss_coef=1e-3`.
G12_PRESETS: dict[str, GMoEConfig] = {
    # Arm 2 (Safe Primary G12-A): 1.531B total / 398.8M active, gamma=8, w2_mult=4.00, z_loss=1e-3
    "g12a_1p5b": GMoEConfig(
        d_model=2048,
        groups=4,
        experts_per_group=128,
        top_k=8,
        expert_ffn=192,
        shared_ffn=2176,
        routed_scale=8.0,
        out_std=0.005,
        w2_mult=4.00,
        aux_coef=0.0,
        router_z_loss_coef=1e-3,
        bias_rate=0.01,
        bias_mode="prop",
        bias_clip=0.0,
        norm_affine=False,
        score="softmax",
        norm_topk=False,
        act="swiglu",
    ),
    # Arm 3 (G12-A gamma=16 sensitivity, guarded by z_loss=1e-3): w2_mult=2.10 -> Merged/Shared ~ 1.00x
    "g12a_1p5b_g16": GMoEConfig(
        d_model=2048,
        groups=4,
        experts_per_group=128,
        top_k=8,
        expert_ffn=192,
        shared_ffn=2176,
        routed_scale=16.0,
        out_std=0.005,
        w2_mult=2.10,
        aux_coef=0.0,
        router_z_loss_coef=1e-3,
        bias_rate=0.01,
        bias_mode="prop",
        bias_clip=0.0,
        norm_affine=False,
        score="softmax",
        norm_topk=False,
        act="swiglu",
    ),
    # Arm 4 (G12-A gamma=4 Gate sensitivity): w2_mult=4.00, z_loss=1e-3
    "g12a_1p5b_g4": GMoEConfig(
        d_model=2048,
        groups=4,
        experts_per_group=128,
        top_k=8,
        expert_ffn=192,
        shared_ffn=2176,
        routed_scale=4.0,
        out_std=0.005,
        w2_mult=4.00,
        aux_coef=0.0,
        router_z_loss_coef=1e-3,
        bias_rate=0.01,
        bias_mode="prop",
        bias_clip=0.0,
        norm_affine=False,
        score="softmax",
        norm_topk=False,
        act="swiglu",
    ),
    # Arm 5 (G12-B Capacity Safe Primary): 2.741B total / 400.9M active, gamma=8, w2_mult=4.00, z_loss=1e-3
    "g12b_2p7b": GMoEConfig(
        d_model=2048,
        groups=4,
        experts_per_group=256,
        top_k=8,
        expert_ffn=192,
        shared_ffn=2176,
        routed_scale=8.0,
        out_std=0.005,
        w2_mult=4.00,
        aux_coef=0.0,
        router_z_loss_coef=1e-3,
        bias_rate=0.01,
        bias_mode="prop",
        bias_clip=0.0,
        norm_affine=False,
        score="softmax",
        norm_topk=False,
        act="swiglu",
    ),
    # G12-B gamma=16 (strictly with z_loss=1e-3): w2_mult=3.30 -> Merged/Shared ~ 0.998x
    "g12b_2p7b_g16": GMoEConfig(
        d_model=2048,
        groups=4,
        experts_per_group=256,
        top_k=8,
        expert_ffn=192,
        shared_ffn=2176,
        routed_scale=16.0,
        out_std=0.005,
        w2_mult=3.30,
        aux_coef=0.0,
        router_z_loss_coef=1e-3,
        bias_rate=0.01,
        bias_mode="prop",
        bias_clip=0.0,
        norm_affine=False,
        score="softmax",
        norm_topk=False,
        act="swiglu",
    ),
    # Phase-2 G12-C reference preset (3.521B total / 400.9M active, guarded gamma=16 + z_loss=1e-3)
    "g12c_3p5b": GMoEConfig(
        d_model=2048,
        groups=4,
        experts_per_group=256,
        top_k=8,
        expert_ffn=256,
        shared_ffn=1664,
        routed_scale=16.0,
        out_std=0.005,
        w2_mult=2.50,
        aux_coef=0.0,
        router_z_loss_coef=1e-3,
        bias_rate=0.01,
        bias_mode="prop",
        bias_clip=0.0,
        norm_affine=False,
        score="softmax",
        norm_topk=False,
        act="swiglu",
    ),
}
G12_PRESETS["g12a"] = G12_PRESETS["g12a_1p5b"]
G12_PRESETS["g12a_g16"] = G12_PRESETS["g12a_1p5b_g16"]
G12_PRESETS["g12a_g4"] = G12_PRESETS["g12a_1p5b_g4"]
G12_PRESETS["g12b"] = G12_PRESETS["g12b_2p7b"]
G12_PRESETS["g12b_g16"] = G12_PRESETS["g12b_2p7b_g16"]
G12_PRESETS["g12c"] = G12_PRESETS["g12c_3p5b"]


def _resolve_act_id(act: str | int) -> tuple[str, int]:
    if isinstance(act, str):
        key = act.lower()
        if key not in ACTS:
            raise ValueError(f"unsupported activation {act!r}; expected one of {tuple(ACTS)}")
        return key, ACTS[key]
    act_i = int(act)
    for k, v in ACTS.items():
        if v == act_i:
            return k, act_i
    raise ValueError(f"unsupported activation id {act!r}")


class SwiGLUMLP(nn.Module):
    """Dense shared SwiGLU FFN kept on native `cuBLASLt 2CTA` (`nn.Linear`, `bias=False`)."""

    def __init__(self, d_model: int, d_ff: int, out_std: float = 0.02):
        super().__init__()
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.out_std = float(out_std)
        self.fc1 = nn.Linear(self.d_model, 2 * self.d_ff, bias=False)
        self.fc2 = nn.Linear(self.d_ff, self.d_model, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.normal_(self.fc2.weight, std=self.out_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(g) * u)


class RoutedExperts(nn.Module):
    """Batched FP32 routed experts backed by audited `sm_103` Triton kernels (and opt-in Gluon).

    Storage weights ``w1`` and ``w2`` remain standard FP32 ``nn.Parameter`` tensors for
    whole-tensor FP32 ZeRO-1, `CautiousAdamW` 1-CUDAGraph fast plan, `BF16ZClipCppCommHook`,
    and `ShardedPowerModelEMA`. Under BF16/FP16 autocast they are cast on-the-fly to `x.dtype`.
    """

    def __init__(
        self,
        num_experts: int,
        d_in: int,
        d_ff: int,
        d_out: int | None = None,
        *,
        out_std: float = 0.02,
        act: str | int = "swiglu",
        use_gluon_fc2_combine_tma: bool = False,
        use_gluon_fc2_combine: bool = False,
        use_gluon_infer_resident: bool = False,
    ):
        super().__init__()
        self.num_experts = int(num_experts)
        self.d_in = int(d_in)
        self.d_ff = int(d_ff)
        self.d_out = int(d_in if d_out is None else d_out)
        self.out_std = float(out_std)
        self.act_name, self.act = _resolve_act_id(act)
        self.use_gluon_fc2_combine_tma = bool(use_gluon_fc2_combine_tma or use_gluon_fc2_combine)
        self.use_gluon_infer_resident = bool(use_gluon_infer_resident)

        h_dim = 2 * self.d_ff if self.act == 0 else self.d_ff
        self.w1 = nn.Parameter(torch.empty(self.num_experts, h_dim, self.d_in))
        self.w2 = nn.Parameter(torch.empty(self.num_experts, self.d_out, self.d_ff))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.w1, std=0.02)
        nn.init.normal_(self.w2, std=self.out_std)

    def forward(
        self,
        x: torch.Tensor,
        idx: torch.Tensor,
        gate: torch.Tensor,
        *,
        route: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        w1 = self.w1.to(x.dtype) if self.w1.dtype != x.dtype else self.w1
        w2 = self.w2.to(x.dtype) if self.w2.dtype != x.dtype else self.w2

        # Opt-in Pillar-3 Expert-Resident inference kernel (no_grad eval BF16 CUDA only;
        # note: resident decode fast path in 821b858 targets d_g <= 256, falling back cleanly for d_g=512).
        if (
            self.use_gluon_infer_resident
            and (not self.training)
            and (not torch.is_grad_enabled())
            and x.is_cuda
            and x.dtype == torch.bfloat16
        ):
            from .gluon_tcgen05_moe import expert_resident_infer_fwd

            return expert_resident_infer_fwd(x, idx, gate, w1, w2, self.act, route=route)

        # Opt-in Pillar-2 Gluon tcgen05 training/eval kernel (821b858: fc1/dau/wgrad support d_g=512,
        # while fc2+combine_tma / dgrad1_tma target d_g <= 256 and fall back cleanly to triton_grouped).
        if self.use_gluon_fc2_combine_tma and x.is_cuda and x.dtype == torch.bfloat16:
            from .gluon_tcgen05_moe import gluon_expert_ffn

            return gluon_expert_ffn(x, idx, gate, w1, w2, self.act, route=route)

        # Default: 136/136-audited Triton sm_103 grouped path (`0/0 B` spills for SwiGLU F=192/256).
        return expert_ffn(x, idx, gate, w1, w2, self.act)


class VideoGroupedMoE(nn.Module):
    """Grouped MoE (GMoE-G4) FFN block for `walnut` video segmentation trunks.

    Equations (Rev 2 §1.1 + `#1178`/`#1179` guardrails):
      z = sqrt(G) * RMSNorm_frozen(W_proj x),  z = [z_1; ...; z_G],  z_g in R^{D/G}
      ell_g = FP32(z_g W_{router,g}^T),  p_g = score(ell_g),  S_g = TopK_{k'}(p_g + b_g)
      y_g = gamma * sum_{i in S_g} p_{g,i} E_{g,i}(z_g)
      out = W_merge([y_1; ...; y_G]) + SharedFFN(x)

    Accepts arbitrary rank inputs `[..., D]` (`2D [M, D]`, `3D [B, L, D]`, `5D [B, T, Hp, Wp, D]`)
    and preserves shape/dtype identically.
    """

    def __init__(
        self,
        d_model: int = 2048,
        groups: int = 4,
        experts_per_group: int = 128,
        top_k: int = 8,
        expert_ffn: int = 192,
        shared_ffn: int = 2176,
        *,
        routed_scale: float = 8.0,
        out_std: float = 0.005,
        w2_mult: float = 4.00,
        aux_coef: float = 0.0,
        router_z_loss_coef: float = 1e-3,
        zloss_coef: float | None = None,
        recalibrate_aux: bool = True,
        bias_rate: float = 0.01,
        bias_mode: str = "prop",
        bias_clip: float = 0.0,
        norm_affine: bool = False,
        score: str = "softmax",
        norm_topk: bool = False,
        act: str | int = "swiglu",
        use_fused_router: bool = True,
        use_gluon_fc2_combine_tma: bool = False,
        use_gluon_fc2_combine: bool = False,
        use_gluon_infer_resident: bool = False,
        strict_fp32_router: bool = False,
        router_init_std: float = 0.02,
        z_loss_centered: bool = False,
        layer_idx: int | None = None,
    ):
        super().__init__()
        if d_model % groups != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by groups ({groups})")
        if not (1 <= top_k <= experts_per_group):
            raise ValueError(f"top_k ({top_k}) must satisfy 1 <= top_k <= experts_per_group ({experts_per_group})")
        if bias_mode not in ("prop", "sign"):
            raise ValueError(f"unsupported bias_mode {bias_mode!r}; expected 'prop' or 'sign'")
        if score not in ("softmax", "sigmoid"):
            raise ValueError(f"unsupported score {score!r}; expected 'softmax' or 'sigmoid'")

        self.d_model = int(d_model)
        self.groups = int(groups)
        self.d_g = self.d_model // self.groups
        self.experts_per_group = int(experts_per_group)
        self.top_k = int(top_k)
        self.expert_ffn = int(expert_ffn)
        self.shared_ffn = int(shared_ffn)
        # Explicit routed_scale in __init__ (never mutated post-init; default safe primary 8.0).
        self.routed_scale = float(routed_scale)
        self.out_std = float(out_std)
        self.w2_mult = float(w2_mult)
        self.aux_coef = float(aux_coef)
        eff_zloss = float(router_z_loss_coef) if zloss_coef is None else float(zloss_coef)
        self.router_z_loss_coef = eff_zloss
        self.recalibrate_aux = bool(recalibrate_aux)
        self.bias_rate = float(bias_rate)
        self.bias_mode = str(bias_mode)
        self.bias_clip = float(bias_clip)
        self.norm_affine = bool(norm_affine)
        self.score = str(score)
        self.norm_topk = bool(norm_topk)
        self.act_name, self.act = _resolve_act_id(act)
        self.use_fused_router = bool(use_fused_router)
        self.use_gluon_fc2_combine_tma = bool(use_gluon_fc2_combine_tma or use_gluon_fc2_combine)
        self.use_gluon_infer_resident = bool(use_gluon_infer_resident)
        self.strict_fp32_router = bool(strict_fp32_router)
        self.router_init_std = float(router_init_std)
        self.z_loss_centered = bool(z_loss_centered)
        self.layer_idx = None if layer_idx is None else int(layer_idx)
        self.scale_g = math.sqrt(float(self.groups))

        # Dense 2D projections kept as plain nn.Linear (cuBLASLt 2CTA BF16, NorMuon `mlp` bucket).
        self.proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.merge = nn.Linear(self.d_model, self.d_model, bias=False)
        self.shared = SwiGLUMLP(self.d_model, self.shared_ffn, out_std=self.out_std)

        # Frozen RMSNorm * sqrt(G) pinning RMS(z_tilde_g) = sqrt(G) = 2.000.
        self.inner_norm = nn.RMSNorm(self.d_model, eps=1e-6)
        if not self.norm_affine:
            self.inner_norm.weight.requires_grad_(False)

        # Per-group FP32 router weights [G, N', d_g].
        self.router_w = nn.Parameter(torch.empty(self.groups, self.experts_per_group, self.d_g))

        # Batched FP32 routed experts with Step-0 calibrated w2_mult.
        self.experts = RoutedExperts(
            self.groups * self.experts_per_group,
            self.d_g,
            self.expert_ffn,
            out_std=self.out_std * self.w2_mult,
            act=self.act,
            use_gluon_fc2_combine_tma=self.use_gluon_fc2_combine_tma,
            use_gluon_infer_resident=self.use_gluon_infer_resident,
        )

        # Persistent controller buffer shadowed across EMA / SWA / fork checkpoints.
        self.register_buffer("route_bias", torch.zeros(self.groups, self.experts_per_group), persistent=True)

        # Outer-boundary step state (training + grad-enabled forwards ONLY).
        self.last_counts: torch.Tensor | None = None
        self.last_aux_loss: torch.Tensor | None = None
        self.last_z_loss: torch.Tensor | None = None
        self.last_pmax: torch.Tensor | None = None
        self.last_entropy: torch.Tensor | None = None
        self.capture_router_telemetry: bool = False
        self._step_train_forward_ran: bool = False

        self.reset_parameters()
        self._tag_gmoe_params()

    @property
    def zloss_coef(self) -> float:
        return self.router_z_loss_coef

    @zloss_coef.setter
    def zloss_coef(self, val: float) -> None:
        self.router_z_loss_coef = float(val)

    def reset_parameters(self) -> None:
        proj_std = 1.0 / math.sqrt(float(self.d_model))
        nn.init.normal_(self.proj.weight, std=proj_std)
        nn.init.normal_(self.merge.weight, std=proj_std)
        self.shared.reset_parameters()
        if self.inner_norm.weight is not None:
            with torch.no_grad():
                self.inner_norm.weight.fill_(1.0)
        nn.init.normal_(self.router_w, std=self.router_init_std)
        self.experts.reset_parameters()
        with torch.no_grad():
            self.route_bias.zero_()
        self._tag_gmoe_params()

    def _tag_gmoe_params(self) -> None:
        """Attach custom optimizer/sharding tags (re-invoked inside `_apply` after `.to_empty()`)."""
        if self.inner_norm.weight is not None:
            if not self.norm_affine:
                self.inner_norm.weight.requires_grad_(False)
            else:
                self.inner_norm.weight.requires_grad_(True)
                self.inner_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]

        rw = self.router_w
        rw._router_param = True
        rw._gmoe_router_param = True
        rw._no_weight_decay = True
        rw._cautious = False
        rw._cautious_wd = False
        rw._eps = 1e-16
        if self.layer_idx is not None:
            rw._gmoe_layer_idx = self.layer_idx

        for p in (self.experts.w1, self.experts.w2):
            p._gmoe_expert_param = True
            if self.layer_idx is not None:
                p._gmoe_layer_idx = self.layer_idx

    def _apply(self, fn, recurse: bool = True):
        res = super()._apply(fn, recurse=recurse)
        self._tag_gmoe_params()
        return res

    def _router_logits(self, z_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run `inner_norm * sqrt(G)` (FP32 internal RMS) and FP32 `router_w` matmul outside autocast.

        Computing `F.rms_norm(z_pre, (D,), nw * sqrt(G), eps)` directly on `z_pre` preserves exact
        FP32 internal variance accumulation (0.00e+00 diff vs FP32 cast for BF16 inputs) while
        avoiding 4x FP32 HBM round-trips and 8+ GiB of saved FP32 activations across 8 layers.
        """
        t = z_pre.shape[0]
        dev_type = z_pre.device.type
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            nw = self.inner_norm.weight
            if nw is not None:
                nw_scaled = (nw.to(z_pre.dtype) * self.scale_g)
                z = F.rms_norm(z_pre, (self.d_model,), nw_scaled, self.inner_norm.eps)
            else:
                z = F.rms_norm(z_pre, (self.d_model,), None, self.inner_norm.eps) * self.scale_g
            z_rtr = _atleast_fp32(z)
            rin = z_rtr.view(t, self.groups, self.d_g)
            rw_f = self.router_w.to(z_rtr.dtype)
            if self.strict_fp32_router and dev_type == "cuda" and z_rtr.dtype == torch.float32:
                prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            else:
                logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
        return z, logits

    def _can_use_fused_router(self, logits: torch.Tensor) -> bool:
        return bool(
            self.use_fused_router
            and self.score == "softmax"
            and logits.is_cuda
            and logits.dtype != torch.float64
            and self.experts_per_group <= MAX_TRITON_N
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_aux: bool = False,
        aux_z_loss: GMoEAuxAccumulator | list[torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        if orig_shape[-1] != self.d_model:
            raise ValueError(f"VideoGroupedMoE expected last dim {self.d_model}, got {orig_shape[-1]}")

        x2 = x.reshape(-1, self.d_model)
        t = x2.shape[0]
        z_pre = self.proj(x2)
        z, logits = self._router_logits(z_pre)

        record_train_counts = bool(self.training and torch.is_grad_enabled())
        need_stats = bool(record_train_counts or self.aux_coef > 0.0)
        want_gluon_sort = bool(
            self.use_gluon_fc2_combine_tma
            or (self.use_gluon_infer_resident and (not self.training) and (not torch.is_grad_enabled()))
        )

        counts: torch.Tensor | None = None
        route_meta: dict[str, torch.Tensor] | None = None
        z_loss: torch.Tensor | None = None
        if self._can_use_fused_router(logits):
            r_out = fused_grouped_topk_route(
                logits,
                self.top_k,
                bias=self.route_bias,
                norm_topk=self.norm_topk,
                aux_coef_base=self.aux_coef,
                recalibrate_aux=self.recalibrate_aux,
                with_stats=need_stats,
                compute_sort=want_gluon_sort,
            )
            flat_idx = r_out["flat_idx"]
            gate = r_out["gate"]
            aux = r_out["aux_loss"] if need_stats else logits.new_zeros(())
            if need_stats:
                counts = r_out["counts"]
            if self.router_z_loss_coef > 0.0 and t > 0:
                z_loss = router_z_loss_from_lse(
                    r_out["lse"],
                    self.router_z_loss_coef,
                    center_n=(self.experts_per_group if self.z_loss_centered else None),
                )
                aux = aux + z_loss
            if want_gluon_sort:
                route_meta = r_out
        else:
            flat_idx, gate, probs = grouped_topk_route(
                logits,
                self.top_k,
                bias=self.route_bias,
                score=self.score,
                norm_topk=self.norm_topk,
            )
            aux = logits.new_zeros(())
            if need_stats:
                counts = expert_counts(flat_idx, self.groups * self.experts_per_group).view(
                    self.groups, self.experts_per_group
                )
                if self.aux_coef > 0.0 and t > 0:
                    coef = self.aux_coef / math.sqrt(float(self.groups)) if self.recalibrate_aux else self.aux_coef
                    aux = aux + load_balance_aux_loss(probs.mean(0), counts, coef)
            if self.router_z_loss_coef > 0.0 and t > 0:
                z_loss = router_z_loss(
                    logits,
                    self.router_z_loss_coef,
                    center_n=(self.experts_per_group if self.z_loss_centered else None),
                )
                aux = aux + z_loss

        # Strictly training + grad-enabled boundary (never polluted by eval / ms640 / no_grad Pass-1).
        if record_train_counts:
            self.last_counts = counts.detach() if counts is not None else None
            self._step_train_forward_ran = True
            if self.capture_router_telemetry and t > 0:
                with torch.no_grad():
                    # Cheap per-50-step telemetry only when explicitly requested (0 overhead otherwise).
                    p_tel = F.softmax(logits.detach().float(), dim=-1) if self.score == "softmax" else torch.sigmoid(logits.detach().float())
                    self.last_pmax = p_tel.max(dim=-1).values.mean()
                    h_norm = -(p_tel * p_tel.clamp(min=1e-12).log()).sum(dim=-1).mean() / max(
                        math.log(float(self.experts_per_group)), 1e-6
                    )
                    self.last_entropy = h_norm

        gate_eff = gate * self.routed_scale if self.routed_scale != 1.0 else gate
        yg = self.experts(z.view(t * self.groups, self.d_g), flat_idx, gate_eff, route=route_meta)
        out = (self.merge(yg.view(t, self.d_model)) + self.shared(x2)).view(orig_shape)

        # Accumulate into explicit or thread-local `aux_z_loss` accumulator strictly on
        # training + grad-enabled forwards (`[G12-P2-1]`): prevents `no_grad` (e.g. Recycled-Top2
        # Pass-1) or `eval()` calls inside an active scope from detaching the accumulated z-loss.
        has_live_aux = bool(self.aux_coef > 0.0 or self.router_z_loss_coef > 0.0)
        target_acc = aux_z_loss if aux_z_loss is not None else get_active_gmoe_aux_accumulator()
        if record_train_counts and target_acc is not None and has_live_aux:
            if isinstance(target_acc, GMoEAuxAccumulator):
                target_acc.add(aux, z_loss=z_loss)
            else:
                target_acc.append(aux)

        if return_aux:
            self.last_aux_loss = None
            self.last_z_loss = None
            return out, aux

        # Stash on module only for training + grad-enabled forwards when no accumulator consumed it.
        if record_train_counts and has_live_aux and target_acc is None:
            self.last_aux_loss = aux
            self.last_z_loss = z_loss
        else:
            self.last_aux_loss = None
            self.last_z_loss = None
        return out

    def pop_aux_loss(self) -> torch.Tensor | None:
        aux = self.last_aux_loss
        self.last_aux_loss = None
        self.last_z_loss = None
        return aux

    def pop_aux_z_loss(self) -> torch.Tensor | None:
        """Alias of `pop_aux_loss()` returning differentiable `aux + router_z_loss`."""
        return self.pop_aux_loss()

    @torch.no_grad()
    def update_route_biases(
        self,
        bias_rate: float | None = None,
        freeze: bool = False,
        *,
        counts: torch.Tensor | None = None,
    ) -> None:
        """Cooldown-coupled proportional bias update (`u(t) = 0.01 * lr_scale(t)`, hard-freeze in CD).

        When ``freeze=True`` (e.g. ``progress >= 0.90`` BF16-CD), ``route_bias`` is left strictly
        unchanged. Uses ``counts`` (globally all-reduced ``[G, N']``) if supplied, else ``self.last_counts``.
        """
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
                f"update_route_biases expected counts {tuple(self.route_bias.shape)}, got {tuple(c.shape)}"
            )
        if self.bias_mode == "prop":
            update_lossfree_bias_prop(self.route_bias, c, rate=eff_rate, clip=self.bias_clip)
        else:
            update_lossfree_bias(self.route_bias, c, rate=eff_rate, clip=self.bias_clip)

    @torch.no_grad()
    def update_bias_from_counts(
        self,
        counts: torch.Tensor,
        *,
        bias_rate: float | None = None,
        freeze: bool = False,
    ) -> None:
        """Alias of `update_route_biases` consuming globally reduced `[G, N']` integer counts."""
        self.update_route_biases(bias_rate=bias_rate, freeze=freeze, counts=counts)

    @torch.no_grad()
    def update_bias(self, *, bias_rate: float | None = None, freeze: bool = False) -> None:
        """Single-rank convenience update consuming `self.last_counts` (DDP uses packed helper)."""
        self.update_route_biases(bias_rate=bias_rate, freeze=freeze)

    def parameter_counts(self) -> dict[str, int]:
        """Exact trainable, non-trainable, and active parameter breakdown for this layer."""
        proj_p = self.proj.weight.numel()
        merge_p = self.merge.weight.numel()
        shared_p = self.shared.fc1.weight.numel() + self.shared.fc2.weight.numel()
        router_p = self.router_w.numel()
        exp_total = self.experts.w1.numel() + self.experts.w2.numel()
        per_expert = exp_total // (self.groups * self.experts_per_group)
        exp_active = self.groups * self.top_k * per_expert
        norm_p = self.inner_norm.weight.numel() if self.inner_norm.weight is not None else 0
        norm_trainable = norm_p if (self.inner_norm.weight is not None and self.inner_norm.weight.requires_grad) else 0
        dense_p = proj_p + merge_p + shared_p + router_p + norm_trainable
        return {
            "proj": proj_p,
            "merge": merge_p,
            "shared": shared_p,
            "router": router_p,
            "experts_total": exp_total,
            "experts_active": exp_active,
            "norm_frozen": norm_p - norm_trainable,
            "trainable_total": dense_p + exp_total,
            "trainable_active": dense_p + exp_active,
        }


def build_video_gmoe(
    preset: str = "g12a_1p5b",
    *,
    layer_idx: int | None = None,
    **overrides: Any,
) -> VideoGroupedMoE:
    """Instantiate a `VideoGroupedMoE` block from a Gen 12 preset (`g12a_1p5b`, `g12b_2p7b`, etc.)."""
    key = preset.lower()
    if key not in G12_PRESETS:
        raise ValueError(f"unknown GMoE preset {preset!r}; expected one of {sorted(G12_PRESETS)}")
    cfg = G12_PRESETS[key].to_kwargs()
    cfg.update(overrides)
    return VideoGroupedMoE(layer_idx=layer_idx, **cfg)


# =============================================================================
# Outer-Boundary Packed `[L, G, N']` `int64` Helpers (DDP8 / Grad-Accum Safe)
# =============================================================================


def collect_gmoe_layers(model: nn.Module) -> list[VideoGroupedMoE]:
    """Return all `VideoGroupedMoE` modules in deterministic `modules()` traversal order."""
    return [m for m in model.modules() if isinstance(m, VideoGroupedMoE)]


def alloc_gmoe_packed_counts(
    layers: Sequence[VideoGroupedMoE],
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Allocate ONE persistent `[L, G, N']` `int64` tensor for packed DDP count `all_reduce(SUM)`."""
    if not layers:
        return torch.zeros((0, 0, 0), device=device, dtype=torch.int64)
    g0, n0 = layers[0].groups, layers[0].experts_per_group
    for idx, layer in enumerate(layers):
        if layer.groups != g0 or layer.experts_per_group != n0:
            raise ValueError(
                f"alloc_gmoe_packed_counts requires uniform (G, N') across layers; "
                f"layer 0 has ({g0}, {n0}) vs layer {idx} ({layer.groups}, {layer.experts_per_group})"
            )
    dev = layers[0].route_bias.device if device is None else device
    return torch.zeros((len(layers), g0, n0), device=dev, dtype=torch.int64)


@torch.no_grad()
def zero_gmoe_step_counts(
    layers: Sequence[VideoGroupedMoE],
    packed_counts: torch.Tensor | None = None,
) -> None:
    """Clear per-step count state and packed buffer (call at step start or on non-finite skip)."""
    if packed_counts is not None:
        packed_counts.zero_()
    for layer in layers:
        layer.last_counts = None
        layer.last_aux_loss = None
        layer.last_z_loss = None
        layer._step_train_forward_ran = False


@torch.no_grad()
def accumulate_gmoe_packed_counts(
    layers: Sequence[VideoGroupedMoE],
    packed_counts: torch.Tensor,
) -> None:
    """Accumulate `layer.last_counts` into `packed_counts[l]` ONCE per training micro-step.

    Must be invoked at the outer boundary of each training forward (before backward), so
    `grad_checkpoint(use_reentrant=False)` recompute never double-counts and eval / `no_grad`
    passes never pollute counts.
    """
    if packed_counts.shape[0] != len(layers):
        raise ValueError(
            f"packed_counts leading dim ({packed_counts.shape[0]}) != len(layers) ({len(layers)})"
        )
    for l_idx, layer in enumerate(layers):
        if layer._step_train_forward_ran and layer.last_counts is not None:
            packed_counts[l_idx].add_(layer.last_counts.to(device=packed_counts.device, dtype=torch.int64))
        layer.last_counts = None
        layer._step_train_forward_ran = False


@torch.no_grad()
def update_route_biases(
    layers: Sequence[VideoGroupedMoE],
    packed_counts: torch.Tensor,
    bias_rate: float | None = None,
    freeze: bool = False,
) -> None:
    """Cooldown-coupled packed bias update across all GMoE layers (`u(t) = 0.01 * lr_scale(t)`)."""
    if freeze:
        return
    if packed_counts.shape[0] != len(layers):
        raise ValueError(
            f"packed_counts leading dim ({packed_counts.shape[0]}) != len(layers) ({len(layers)})"
        )
    for l_idx, layer in enumerate(layers):
        layer.update_route_biases(bias_rate=bias_rate, freeze=False, counts=packed_counts[l_idx])


@torch.no_grad()
def update_gmoe_biases_from_packed_counts(
    layers: Sequence[VideoGroupedMoE],
    packed_counts: torch.Tensor,
    *,
    bias_rate: float | None = None,
    freeze: bool = False,
) -> None:
    """Update every layer's `route_bias` from globally all-reduced `[L, G, N']` `int64` counts."""
    update_route_biases(layers, packed_counts, bias_rate=bias_rate, freeze=freeze)


def collect_and_clear_gmoe_aux_loss(
    layers: Sequence[VideoGroupedMoE],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sum and clear any active differentiable `aux_loss` / `router_z_loss` across all GMoE layers."""
    total: torch.Tensor | None = None
    for layer in layers:
        aux = layer.pop_aux_loss()
        if aux is not None:
            total = aux if total is None else (total + aux)
    if total is None:
        dev = (layers[0].route_bias.device if layers else "cpu") if device is None else device
        return torch.zeros((), device=dev, dtype=dtype)
    return total


def pop_gmoe_aux_z_loss(
    layers: Sequence[VideoGroupedMoE],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Alias of `collect_and_clear_gmoe_aux_loss` for training loops (`#1182`)."""
    return collect_and_clear_gmoe_aux_loss(layers, device=device, dtype=dtype)


@torch.no_grad()
def compute_gmoe_telemetry(
    layers: Sequence[VideoGroupedMoE],
    packed_counts: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute scalar router telemetry (`gmoe_pmax`, `gmoe_entropy`, `gmoe_maxvio`, `gmoe_dead_pct`, `gmoe_bmax`)."""
    if not layers:
        return {}
    out: dict[str, float] = {}
    bmax = max(float(layer.route_bias.detach().abs().max().item()) for layer in layers)
    out["gmoe_bmax"] = bmax
    pmax_vals = [float(layer.last_pmax.item()) for layer in layers if layer.last_pmax is not None]
    if pmax_vals:
        out["gmoe_pmax"] = sum(pmax_vals) / len(pmax_vals)
    ent_vals = [float(layer.last_entropy.item()) for layer in layers if layer.last_entropy is not None]
    if ent_vals:
        out["gmoe_entropy"] = sum(ent_vals) / len(ent_vals)
    if packed_counts is not None and packed_counts.numel() > 0:
        c = packed_counts.float()  # [L, G, N']
        grp_sum = c.sum(dim=-1, keepdim=True)  # [L, G, 1]
        active_mask = grp_sum.squeeze(-1) > 0
        if active_mask.any():
            n_exp = float(c.shape[-1])
            mean_load = (grp_sum / max(n_exp, 1.0)).clamp(min=1e-9)
            max_load = c.max(dim=-1).values  # [L, G]
            vio = ((max_load - mean_load.squeeze(-1)) / mean_load.squeeze(-1))[active_mask]
            dead = (c == 0).float().mean(dim=-1)[active_mask]
            out["gmoe_maxvio"] = float(vio.max().item())
            out["gmoe_dead_pct"] = float(100.0 * dead.mean().item())
    return out


VideoGroupedMoEConfig = GMoEConfig


__all__ = [
    "G12_PRESETS",
    "GMoEAuxAccumulator",
    "GMoEConfig",
    "RoutedExperts",
    "SwiGLUMLP",
    "VideoGroupedMoE",
    "VideoGroupedMoEConfig",
    "accumulate_gmoe_packed_counts",
    "alloc_gmoe_packed_counts",
    "build_video_gmoe",
    "collect_and_clear_gmoe_aux_loss",
    "collect_gmoe_layers",
    "compute_gmoe_telemetry",
    "get_active_gmoe_aux_accumulator",
    "gmoe_aux_z_loss_scope",
    "pop_gmoe_aux_z_loss",
    "update_gmoe_biases_from_packed_counts",
    "update_route_biases",
    "zero_gmoe_step_counts",
]
