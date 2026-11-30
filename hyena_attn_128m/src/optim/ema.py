"""Tunable EMA & Parallel Multi-EMA Shadow Tracking Suite for Fixed-Budget VOS Distillation.

Supports:
1. Standard constant decay (`0.99`, `0.995`, `0.998`, `0.999`)
2. Step-warmup ramp (`min(d, (1 + t) / (warmup_offset + t))`)
3. Karras EDM2 Power-EMA (`beta_t = (1 - 1 / t) ** (gamma + 1)`), parameterized either
   directly via `gamma` or via EDM2 relative std-dev `sigma_rel` (scale-invariant across
   arbitrary fixed wall-clock step counts!).
4. Parallel Multi-EMA Shadow Tracking (`MultiEMATracker`): tracks up to N EMA configs
   simultaneously using fused `torch._foreach_lerp_` updates (~0.15 ms/shadow on Blackwell)
   and pointer-preserving in-place `apply_shadow(name, model)` swaps so `DDP`, `AdamW`,
   `torch.compile`, and `CUDAGraphs` never see parameter pointer invalidation.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def power_ema_sigma_from_gamma(gamma: float) -> float:
    """EDM2 relative std-dev sigma_rel = sqrt(gamma + 1) / ((gamma + 2) * sqrt(gamma + 3))."""
    if gamma <= -1.0:
        raise ValueError(f"gamma must be > -1.0, got {gamma}")
    return math.sqrt(gamma + 1.0) / ((gamma + 2.0) * math.sqrt(gamma + 3.0))


def power_ema_gamma_from_sigma(sigma_rel: float) -> float:
    """Invert EDM2 relative std-dev `sigma_rel` -> `gamma` via exact monotonic bisection.

    Note: `power_ema_sigma_from_gamma(gamma)` is strictly decreasing on `gamma > 0`,
    mapping `gamma -> 0+` to `1 / (2 * sqrt(3)) ~= 0.288675` and `gamma -> inf` to `0`.
    Reference EDM2 values:
      - sigma_rel = 0.05 -> gamma ~= 16.971
      - sigma_rel = 0.10 -> gamma ~= 6.942
      - sigma_rel = 0.15 -> gamma ~= 3.609
    """
    max_sigma = 1.0 / (2.0 * math.sqrt(3.0))
    if not (0.0 < sigma_rel < max_sigma):
        raise ValueError(
            f"sigma_rel must be in (0, {max_sigma:.6f}), got {sigma_rel}"
        )
    lo, hi = 1e-6, 1.0
    while power_ema_sigma_from_gamma(hi) > sigma_rel:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if power_ema_sigma_from_gamma(mid) > sigma_rel:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class EMAConfig:
    """Configuration for a single EMA shadow schedule."""

    name: str
    mode: str = "warmup"  # "constant" | "warmup" | "power" | "swa_stage2"
    decay: float = 0.998
    warmup_offset: float = 10.0
    gamma: Optional[float] = None
    sigma_rel: Optional[float] = None
    max_decay: Optional[float] = None
    start_frac: float = 0.65  # Used by mode="swa_stage2" (uniform averaging over [start_frac, 1.0])
    update_every: int = 1
    storage_dtype: str = "fp32"  # "fp32" (recommended, zero stagnation) | "bf16"

    def resolved_gamma(self) -> float:
        if self.gamma is not None:
            return float(self.gamma)
        if self.sigma_rel is not None:
            return power_ema_gamma_from_sigma(float(self.sigma_rel))
        return power_ema_gamma_from_sigma(0.10)  # Default medium-horizon EDM2 (~6.94)

    def resolved_torch_dtype(self) -> torch.dtype:
        dt = self.storage_dtype.lower()
        if dt in ("fp32", "float32", "float"):
            return torch.float32
        if dt in ("bf16", "bfloat16"):
            return torch.bfloat16
        raise ValueError(f"Unsupported EMA storage_dtype={self.storage_dtype!r}")

    def compute_decay(self, num_updates: int) -> float:
        """Compute exact decay beta_t for 1-indexed update count `num_updates >= 1`."""
        t = max(int(num_updates), 1)
        m = self.mode.lower()
        if m == "constant":
            beta = float(self.decay)
        elif m == "warmup":
            beta = min(float(self.decay), (1.0 + float(t)) / (float(self.warmup_offset) + float(t)))
        elif m == "power":
            gamma = self.resolved_gamma()
            if t <= 1:
                beta = 0.0
            else:
                beta = (1.0 - 1.0 / float(t)) ** (gamma + 1.0)
        elif m == "swa_stage2":
            # Exact uniform arithmetic mean across the Stage-2 / WSD decay window:
            # shadow_n = ((n - 1) / n) * shadow_{n-1} + (1 / n) * theta_n
            beta = 0.0 if t <= 1 else (float(t - 1) / float(t))
        else:
            raise ValueError(
                f"Unsupported EMA mode={self.mode!r}; expected 'constant', 'warmup', 'power', or 'swa_stage2'"
            )

        if self.max_decay is not None:
            beta = min(beta, float(self.max_decay))
        return max(0.0, min(1.0, beta))


class SingleEMAShadow:
    """Fast fused-kernel EMA shadow for a single `EMAConfig` (no `copy.deepcopy` required)."""

    def __init__(self, model: nn.Module, config: EMAConfig) -> None:
        self.config = config
        self.storage_dtype = config.resolved_torch_dtype()
        self.num_updates = 0
        self.step_count = 0
        self.window_step_count = 0
        self.last_decay = 0.0

        self.param_names: List[str] = []
        self.shadow_params: List[torch.Tensor] = []
        for name, param in model.named_parameters():
            self.param_names.append(name)
            p_det = param.detach()
            target_dtype = self.storage_dtype if p_det.is_floating_point() else p_det.dtype
            self.shadow_params.append(p_det.to(dtype=target_dtype).clone())

        # Group indices by (device, dtype) for fused _foreach_lerp_ updates
        self._fp_groups: Dict[Tuple[torch.device, torch.dtype], List[int]] = {}
        self._non_fp_indices: List[int] = []
        for idx, sp in enumerate(self.shadow_params):
            if sp.is_floating_point():
                self._fp_groups.setdefault((sp.device, sp.dtype), []).append(idx)
            else:
                self._non_fp_indices.append(idx)

    @torch.no_grad()
    def _copy_from_model(self, model_params: Sequence[torch.Tensor]) -> None:
        for (_dev, target_dtype), indices in self._fp_groups.items():
            dst_list = [self.shadow_params[i] for i in indices]
            src_list = [
                model_params[i].detach()
                if model_params[i].dtype == target_dtype
                else model_params[i].detach().to(dtype=target_dtype)
                for i in indices
            ]
            torch._foreach_copy_(dst_list, src_list)
        for i in self._non_fp_indices:
            self.shadow_params[i].copy_(model_params[i].detach())

    @torch.no_grad()
    def update(
        self,
        model_params: Sequence[torch.Tensor],
        progress: Optional[float] = None,
    ) -> float:
        """Update shadow tensors in-place using fused `torch._foreach_lerp_`."""
        self.step_count += 1
        is_swa = self.config.mode.lower() == "swa_stage2"
        if is_swa:
            if progress is not None and float(progress) < float(self.config.start_frac):
                # Mirror live weights before Stage 2 starts so early validations see valid weights
                # rather than stale step-0 init, without advancing the SWA average counter.
                self.num_updates = 0
                self.window_step_count = 0
                self.last_decay = 0.0
                self._copy_from_model(model_params)
                return 0.0
            self.window_step_count += 1
            if self.config.update_every > 1 and ((self.window_step_count - 1) % self.config.update_every != 0):
                return self.last_decay
        elif self.config.update_every > 1 and (self.step_count % self.config.update_every != 0):
            return self.last_decay

        self.num_updates += 1
        beta = self.config.compute_decay(self.num_updates)
        self.last_decay = beta
        one_minus_beta = 1.0 - beta

        for (_dev, target_dtype), indices in self._fp_groups.items():
            dst_list = [self.shadow_params[i] for i in indices]
            src_list = [
                model_params[i].detach()
                if model_params[i].dtype == target_dtype
                else model_params[i].detach().to(dtype=target_dtype)
                for i in indices
            ]
            if beta == 0.0:
                torch._foreach_copy_(dst_list, src_list)
            else:
                torch._foreach_lerp_(dst_list, src_list, one_minus_beta)

        for i in self._non_fp_indices:
            self.shadow_params[i].copy_(model_params[i].detach())

        return beta

    def export_state_dict(self, model: nn.Module, cpu: bool = True) -> Dict[str, torch.Tensor]:
        """Build a clean full `state_dict` (EMA params + current model buffers) for checkpointing.

        Maps every parameter alias (e.g. `feature_encoder.backbone.*` aliasing `backbone.*`)
        by object identity `id(param)` so duplicate/aliased keys in `state_dict()` always receive
        the exact EMA shadow weight rather than falling back to raw weights.
        """
        out: Dict[str, torch.Tensor] = {}
        canon_by_id = {
            id(p): shadow
            for (_, p), shadow in zip(model.named_parameters(), self.shadow_params)
        }
        shadow_map: Dict[str, torch.Tensor] = dict(zip(self.param_names, self.shadow_params))
        for alias_name, p in model.named_parameters(remove_duplicate=False):
            clean_alias = alias_name.replace("_orig_mod.", "").replace("module.", "")
            if id(p) in canon_by_id:
                shadow_map[clean_alias] = canon_by_id[id(p)]

        for k, v in model.state_dict().items():
            clean_k = k.replace("_orig_mod.", "").replace("module.", "")
            src = shadow_map.get(clean_k, v)
            t = src.detach()
            if t.dtype != v.dtype:
                t = t.to(dtype=v.dtype)
            out[clean_k] = t.cpu().clone() if cpu else t.clone()
        return out

    def state_dict(self) -> Dict[str, Any]:
        return {
            "config": asdict(self.config),
            "num_updates": self.num_updates,
            "step_count": self.step_count,
            "window_step_count": self.window_step_count,
            "last_decay": self.last_decay,
            "params": {
                name: tensor.detach().cpu()
                for name, tensor in zip(self.param_names, self.shadow_params)
            },
        }

    @torch.no_grad()
    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.num_updates = int(state.get("num_updates", 0))
        self.step_count = int(state.get("step_count", self.num_updates))
        self.window_step_count = int(state.get("window_step_count", 0))
        self.last_decay = float(state.get("last_decay", 0.0))
        loaded_params: Mapping[str, torch.Tensor] = state["params"]
        if len(loaded_params) != len(self.param_names):
            raise ValueError(
                f"EMA '{self.config.name}' param count mismatch: "
                f"ckpt has {len(loaded_params)}, model has {len(self.param_names)}"
            )
        for name, dst in zip(self.param_names, self.shadow_params):
            if name not in loaded_params:
                raise KeyError(f"EMA '{self.config.name}' missing parameter {name!r} in checkpoint")
            dst.copy_(loaded_params[name].to(device=dst.device, dtype=dst.dtype))


class MultiEMATracker:
    """Parallel Multi-EMA Shadow Tracker supporting 1..N EMA configs simultaneously.

    Features:
    - Negligible overhead per step via fused `torch._foreach_lerp_`.
    - Pointer-preserving in-place `apply_shadow(name, model)` context manager so `DDP`,
      `AdamW`, `torch.compile`, and `CUDAGraphs` keep identical parameter addresses.
    - Clean checkpoint serialization and auto-resume across all tracked variants.
    """

    def __init__(self, model: nn.Module, configs: Sequence[EMAConfig]) -> None:
        if not configs:
            raise ValueError("MultiEMATracker requires at least one EMAConfig")
        seen_names = set()
        for c in configs:
            if not c.name or c.name == "raw":
                raise ValueError(f"Invalid EMA config name {c.name!r} (cannot be empty or 'raw')")
            if c.name in seen_names:
                raise ValueError(f"Duplicate EMA config name: {c.name!r}")
            seen_names.add(c.name)

        self.param_names: List[str] = [n for n, _ in model.named_parameters()]
        self.shadows: Dict[str, SingleEMAShadow] = {
            c.name: SingleEMAShadow(model, c) for c in configs
        }

    @property
    def names(self) -> List[str]:
        return list(self.shadows.keys())

    @torch.no_grad()
    def update(self, model: nn.Module, progress: Optional[float] = None) -> Dict[str, float]:
        """Update all tracked EMA shadows from `model` in a single pass."""
        model_params = [p for _, p in model.named_parameters()]
        if len(model_params) != len(self.param_names):
            raise RuntimeError(
                f"Model parameter count changed ({len(model_params)} vs {len(self.param_names)})"
            )
        decays: Dict[str, float] = {}
        for name, shadow in self.shadows.items():
            decays[name] = shadow.update(model_params, progress=progress)
        return decays

    @contextmanager
    def apply_shadow(self, name: str, model: nn.Module) -> Iterator[None]:
        """Temporarily copy EMA shadow `name` into `model` in-place (preserving tensor pointers!)."""
        if name not in self.shadows:
            raise KeyError(f"Unknown EMA shadow {name!r}; available: {self.names}")
        shadow = self.shadows[name]
        model_params = [p for _, p in model.named_parameters()]
        if len(model_params) != len(shadow.shadow_params):
            raise RuntimeError("Parameter list length mismatch during apply_shadow")

        # Backup raw model parameters before overwriting in-place
        backup = [p.detach().clone() for p in model_params]
        clear_fn = getattr(model, "clear_static_filter_cache", None)
        try:
            with torch.no_grad():
                for dst, src in zip(model_params, shadow.shadow_params):
                    if src.dtype == dst.dtype:
                        dst.copy_(src)
                    else:
                        dst.copy_(src.to(dtype=dst.dtype))
            if callable(clear_fn):
                clear_fn()
            yield
        finally:
            with torch.no_grad():
                torch._foreach_copy_(model_params, backup)
            if callable(clear_fn):
                clear_fn()

    def export_state_dict(self, name: str, model: nn.Module, cpu: bool = True) -> Dict[str, torch.Tensor]:
        if name not in self.shadows:
            raise KeyError(f"Unknown EMA shadow {name!r}; available: {self.names}")
        return self.shadows[name].export_state_dict(model, cpu=cpu)

    def metadata_summary(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for name, sh in self.shadows.items():
            info: Dict[str, Any] = {
                "mode": sh.config.mode,
                "num_updates": sh.num_updates,
                "last_decay": round(sh.last_decay, 6),
                "storage_dtype": sh.config.storage_dtype,
            }
            if sh.config.mode == "power":
                g = sh.config.resolved_gamma()
                info["gamma"] = round(g, 4)
                info["sigma_rel"] = round(power_ema_sigma_from_gamma(g), 5)
            elif sh.config.mode == "swa_stage2":
                info["start_frac"] = round(float(sh.config.start_frac), 4)
                info["update_every"] = int(sh.config.update_every)
            else:
                info["decay"] = sh.config.decay
            out[name] = info
        return out

    def state_dict(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "shadows": {name: sh.state_dict() for name, sh in self.shadows.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        shadows_state: Mapping[str, Any] = state.get("shadows", {})
        for name, sh in self.shadows.items():
            if name in shadows_state:
                sh.load_state_dict(shadows_state[name])


def default_distill_ema_configs(storage_dtype: str = "fp32") -> List[EMAConfig]:
    """Default 3-way Parallel Multi-EMA suite tailored for longer distillation sweeps.

    1. `power_s05`: Karras EDM2 Power-EMA (`sigma_rel=0.05`, `gamma=16.97`) — short-horizon,
       tracks fast late-stage convergence cleanly across short 20–60 min wall-clock budgets.
    2. `power_s10`: Karras EDM2 Power-EMA (`sigma_rel=0.10`, `gamma=6.94`) — medium-horizon
       sweet spot in EDM2 across diverse step counts.
    3. `warmup_998`: Standard warmup-ramped EMA (`decay=0.998`, `min(d, (1+t)/(10+t))`) —
       classic VOS reference baseline for direct A/B comparison against Power-EMA!
    """
    return [
        EMAConfig(name="power_s05", mode="power", sigma_rel=0.05, storage_dtype=storage_dtype),
        EMAConfig(name="power_s10", mode="power", sigma_rel=0.10, storage_dtype=storage_dtype),
        EMAConfig(name="warmup_998", mode="warmup", decay=0.998, warmup_offset=10.0, storage_dtype=storage_dtype),
    ]


def fast_distill_ema_configs(storage_dtype: str = "fp32") -> List[EMAConfig]:
    """4-shadow fast-budget Parallel Multi-EMA suite for 30–60 min fixed wall-clock runs.

    Designed after Round 1 showed `power_s05`/`power_s10`/`warmup_998` lagging `raw` on
    ~700–1,500 step fixed-budget runs; sweeps ultra-fast power & warmup horizons in parallel:
    1. `power_s02`: Karras EDM2 Power-EMA (`sigma_rel=0.02`, `gamma~=47.0`)
    2. `power_s03`: Karras EDM2 Power-EMA (`sigma_rel=0.03`, `gamma~=30.3`)
    3. `power_s05`: Karras EDM2 Power-EMA (`sigma_rel=0.05`, `gamma~=16.97`)
    4. `warmup_995`: Fast warmup-ramped EMA (`decay=0.995`, `warmup_offset=10.0`)
    """
    return [
        EMAConfig(name="power_s02", mode="power", sigma_rel=0.02, storage_dtype=storage_dtype),
        EMAConfig(name="power_s03", mode="power", sigma_rel=0.03, storage_dtype=storage_dtype),
        EMAConfig(name="power_s05", mode="power", sigma_rel=0.05, storage_dtype=storage_dtype),
        EMAConfig(name="warmup_995", mode="warmup", decay=0.995, warmup_offset=10.0, storage_dtype=storage_dtype),
    ]


def fast_distill_ema_with_swa_configs(
    start_frac: float = 0.65,
    storage_dtype: str = "fp32",
) -> List[EMAConfig]:
    """Fast-budget Multi-EMA suite augmented with Stage-2 WSD SWA / Checkpoint-Soup averaging."""
    return [
        EMAConfig(name="power_s015", mode="power", sigma_rel=0.015, storage_dtype=storage_dtype),
        EMAConfig(name="power_s02", mode="power", sigma_rel=0.02, storage_dtype=storage_dtype),
        EMAConfig(name="power_s03", mode="power", sigma_rel=0.03, storage_dtype=storage_dtype),
        EMAConfig(name="power_s05", mode="power", sigma_rel=0.05, storage_dtype=storage_dtype),
        EMAConfig(name="swa_stage2", mode="swa_stage2", start_frac=start_frac, storage_dtype=storage_dtype),
    ]


def fast_distill_ema_with_swa85_configs(storage_dtype: str = "fp32") -> List[EMAConfig]:
    """Wave-7 late-tail SWA + fast Power-EMA suite (`swa_85` & `swa_90` avoid noisy high-LR plateau iterates)."""
    return [
        EMAConfig(name="power_s015", mode="power", sigma_rel=0.015, storage_dtype=storage_dtype),
        EMAConfig(name="power_s02", mode="power", sigma_rel=0.02, storage_dtype=storage_dtype),
        EMAConfig(name="power_s03", mode="power", sigma_rel=0.03, storage_dtype=storage_dtype),
        EMAConfig(name="swa_85", mode="swa_stage2", start_frac=0.85, storage_dtype=storage_dtype),
        EMAConfig(name="swa_90", mode="swa_stage2", start_frac=0.90, storage_dtype=storage_dtype),
    ]


def hexa_swa_ema_configs(storage_dtype: str = "fp32") -> List[EMAConfig]:
    """Wave-18 extended SWA + Power-EMA suite (`fast_multi_swa85` + `power_s010` + `swa_75`) for 75m–90m runs."""
    return [
        EMAConfig(name="power_s010", mode="power", sigma_rel=0.010, storage_dtype=storage_dtype),
        EMAConfig(name="power_s015", mode="power", sigma_rel=0.015, storage_dtype=storage_dtype),
        EMAConfig(name="power_s02", mode="power", sigma_rel=0.02, storage_dtype=storage_dtype),
        EMAConfig(name="power_s03", mode="power", sigma_rel=0.03, storage_dtype=storage_dtype),
        EMAConfig(name="swa_75", mode="swa_stage2", start_frac=0.75, storage_dtype=storage_dtype),
        EMAConfig(name="swa_85", mode="swa_stage2", start_frac=0.85, storage_dtype=storage_dtype),
        EMAConfig(name="swa_90", mode="swa_stage2", start_frac=0.90, storage_dtype=storage_dtype),
    ]


def build_multi_ema_from_config(
    model: nn.Module,
    ema_cfg: Optional[Mapping[str, Any]],
) -> Optional[MultiEMATracker]:
    """Construct a `MultiEMATracker` from YAML config block (or None if disabled)."""
    if not ema_cfg:
        return None
    if not bool(ema_cfg.get("enabled", True)):
        return None

    default_dtype = str(ema_cfg.get("storage_dtype", "fp32"))
    variants = ema_cfg.get("variants")
    if variants:
        configs: List[EMAConfig] = []
        for idx, item in enumerate(variants):
            if not isinstance(item, Mapping):
                raise ValueError(f"EMA variant #{idx} must be a mapping, got {type(item)}")
            configs.append(
                EMAConfig(
                    name=str(item["name"]),
                    mode=str(item.get("mode", "warmup")),
                    decay=float(item.get("decay", 0.998)),
                    warmup_offset=float(item.get("warmup_offset", 10.0)),
                    gamma=None if item.get("gamma") is None else float(item["gamma"]),
                    sigma_rel=None if item.get("sigma_rel") is None else float(item["sigma_rel"]),
                    max_decay=None if item.get("max_decay") is None else float(item["max_decay"]),
                    start_frac=float(item.get("start_frac", 0.65)),
                    update_every=max(int(item.get("update_every", 1)), 1),
                    storage_dtype=str(item.get("storage_dtype", default_dtype)),
                )
            )
        return MultiEMATracker(model, configs)

    # Single-EMA fallback config keys (`mode`, `decay`, `gamma`, `sigma_rel`, `start_frac`)
    if any(k in ema_cfg for k in ("mode", "decay", "gamma", "sigma_rel", "start_frac")):
        cfg = EMAConfig(
            name=str(ema_cfg.get("name", "ema")),
            mode=str(ema_cfg.get("mode", "warmup")),
            decay=float(ema_cfg.get("decay", 0.998)),
            warmup_offset=float(ema_cfg.get("warmup_offset", 10.0)),
            gamma=None if ema_cfg.get("gamma") is None else float(ema_cfg["gamma"]),
            sigma_rel=None if ema_cfg.get("sigma_rel") is None else float(ema_cfg["sigma_rel"]),
            max_decay=None if ema_cfg.get("max_decay") is None else float(ema_cfg["max_decay"]),
            start_frac=float(ema_cfg.get("start_frac", 0.65)),
            update_every=max(int(ema_cfg.get("update_every", 1)), 1),
            storage_dtype=default_dtype,
        )
        return MultiEMATracker(model, [cfg])

    return MultiEMATracker(model, default_distill_ema_configs(storage_dtype=default_dtype))
