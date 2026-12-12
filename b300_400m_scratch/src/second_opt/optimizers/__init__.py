"""Second-order and orthogonalized matrix optimizers.

Importing this package auto-registers all available optimizers (Shampoo, OKLS, K-FAC, Muon,
NorOKLS, NorShampoo, SqrtKFAC, NorSqrtKFAC, NorMuon v2, and HybOpt) with
`second_opt.train.OPTIMIZER_REGISTRY` via `discover_external_optimizers()`.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable

import torch

from second_opt.distributed import ShardingPlan, SplitPhaseShardingPlan
from second_opt.model import MatrixParamSpec, ParameterPartition
from second_opt.optimizers import common, it_cancels
from second_opt.optimizers.common import (
    build_hybrid_matrix_optimizer,
    resolve_aux_opt_kwargs,
    select_owned_specs,
)
from second_opt.train import (
    HybridOptimizer,
    _load_state_dict_preserving_groups,
    register_optimizer,
)

_SUBMODULES = ("shampoo", "okls", "kfac", "muon", "psgd_kron")

for _name in _SUBMODULES:
    _full = f"{__name__}.{_name}"
    try:
        importlib.import_module(_full)
    except ModuleNotFoundError as _exc:
        if _exc.name != _full:
            raise


_COMPOSITE_TIMING_KEYS = ("stats_ms", "decomp_ms", "apply_ms")


class _SummedDeferredTimingDict(dict):
    """Lazy timing aggregator summing sub-optimizer `DeferredTimingDict`s without mid-step sync."""

    def __init__(self, sub_dicts: list[dict[str, float]]) -> None:
        super().__init__({k: 0.0 for k in _COMPOSITE_TIMING_KEYS})
        self._sub_dicts = sub_dicts
        self._resolved = False

    @property
    def is_resolved(self) -> bool:
        return self._resolved

    def resolve(self) -> "_SummedDeferredTimingDict":
        if self._resolved:
            return self
        self._resolved = True
        totals = {k: 0.0 for k in _COMPOSITE_TIMING_KEYS}
        for d in self._sub_dicts:
            for k in _COMPOSITE_TIMING_KEYS:
                if k in d:
                    totals[k] += float(d[k])
        for k, v in totals.items():
            super().__setitem__(k, v)
        self._sub_dicts = []
        return self

    def __getitem__(self, key: str) -> float:
        if not self._resolved:
            self.resolve()
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if not self._resolved:
            self.resolve()
        return super().get(key, default)

    def values(self) -> Any:
        if not self._resolved:
            self.resolve()
        return super().values()

    def items(self) -> Any:
        if not self._resolved:
            self.resolve()
        return super().items()

    def copy(self) -> dict[str, float]:
        if not self._resolved:
            self.resolve()
        return dict(super().items())

    def __repr__(self) -> str:
        if not self._resolved:
            self.resolve()
        return super().__repr__()


class CompositeMatrixOptimizer:
    """Combines multiple disjoint 2D-matrix optimizers (e.g. NorOKLS + NorMuon) under one interface.

    Compatible with `HybridOptimizer`, `set_lr_scale`, `step_async` lazy timing resolution,
    and checkpoint `state_dict()` / `load_state_dict()`.
    """

    def __init__(
        self,
        sub_optimizers: list[torch.optim.Optimizer],
        *,
        attn_opt: torch.optim.Optimizer | None = None,
        mlp_opt: torch.optim.Optimizer | None = None,
        route_fn: Callable[[MatrixParamSpec], bool] | None = None,
    ) -> None:
        self.sub_optimizers: list[torch.optim.Optimizer] = list(sub_optimizers)
        self.attn_opt = attn_opt
        self.mlp_opt = mlp_opt
        self.route_fn = route_fn
        self._dual_stream_enabled: bool = False
        self._side_stream: torch.cuda.Stream | None = None
        self._ev_start: torch.cuda.Event | None = None
        self._ev_done: torch.cuda.Event | None = None
        self._refresh_param_groups()
        self.last_step_timings: dict[str, float] = {k: 0.0 for k in _COMPOSITE_TIMING_KEYS}

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        """Dynamically return live sub-optimizer `param_groups` dicts (never orphaned across `load_state_dict`)."""
        groups: list[dict[str, Any]] = []
        for opt in self.sub_optimizers:
            for g in opt.param_groups:
                g.setdefault("base_lr", float(g["lr"]))
                groups.append(g)
        return groups

    def _refresh_param_groups(self) -> list[dict[str, Any]]:
        for opt in self.sub_optimizers:
            fn = getattr(opt, "_refresh_param_groups", None)
            if callable(fn):
                fn()
        return self.param_groups

    def enable_dual_stream(self, enabled: bool = True) -> None:
        """Enable concurrent `mlp_opt` (side stream) || `attn_opt` (main stream) execution."""
        self._dual_stream_enabled = bool(enabled)

    def set_fused_clip_scale(self, clip_scale: torch.Tensor | None) -> None:
        for opt in self.sub_optimizers:
            fn = getattr(opt, "set_fused_clip_scale", None)
            if callable(fn):
                fn(clip_scale)

    def set_profile_timings(self, enabled: bool) -> None:
        """Toggle per-phase CUDA timing across sub-optimizers without invalidating CUDAGraphs."""
        for opt in self.sub_optimizers:
            fn = getattr(opt, "set_profile_timings", None)
            if callable(fn):
                fn(enabled)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.sub_optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def close(self) -> None:
        for opt in self.sub_optimizers:
            if hasattr(opt, "close"):
                opt.close()

    def on_precision_switch(self, *args: Any, **kwargs: Any) -> int:
        refreshed = 0
        for opt in self.sub_optimizers:
            fn = getattr(opt, "on_precision_switch", None) or getattr(opt, "request_refresh", None)
            if callable(fn):
                res = fn(*args, **kwargs)
                if isinstance(res, int):
                    refreshed += res
        return refreshed

    request_refresh = on_precision_switch

    def launch_pending_bg_refresh(
        self, *, after_event: torch.cuda.Event | None = None
    ) -> int:
        total = 0
        for opt in self.sub_optimizers:
            fn = getattr(opt, "launch_pending_bg_refresh", None)
            if callable(fn):
                total += int(fn(after_event=after_event))
        return total

    def set_refresh_freq(self, refresh_freq: int) -> None:
        for opt in self.sub_optimizers:
            fn = getattr(opt, "set_refresh_freq", None)
            if callable(fn):
                fn(refresh_freq)

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None) -> dict[str, float]:
        if closure is not None:
            with torch.enable_grad():
                closure()
        if (
            self._dual_stream_enabled
            and self.attn_opt is not None
            and self.mlp_opt is not None
            and len(self.sub_optimizers) == 2
            and torch.cuda.is_available()
        ):
            dev = next(
                (p.device for g in self.param_groups for p in g["params"] if p.is_cuda),
                None,
            )
            if dev is not None:
                main_stream = torch.cuda.current_stream(device=dev)
                if self._side_stream is None or self._side_stream.device != dev:
                    self._side_stream = torch.cuda.Stream(device=dev)
                    self._ev_start = torch.cuda.Event()
                    self._ev_done = torch.cuda.Event()
                assert self._ev_start is not None and self._ev_done is not None
                self._ev_start.record(main_stream)
                self._side_stream.wait_event(self._ev_start)
                with torch.cuda.stream(self._side_stream):
                    mlp_ret = self.mlp_opt.step()
                    self._ev_done.record(self._side_stream)
                attn_ret = self.attn_opt.step()
                main_stream.wait_event(self._ev_done)
                sub_dicts = [r for r in (attn_ret, mlp_ret) if isinstance(r, dict)]
                timings: dict[str, float] = _SummedDeferredTimingDict(sub_dicts)
                self.last_step_timings = timings
                return timings

        sub_dicts = []
        for opt in self.sub_optimizers:
            ret = opt.step()
            if isinstance(ret, dict):
                sub_dicts.append(ret)
        timings = _SummedDeferredTimingDict(sub_dicts)
        self.last_step_timings = timings
        return timings

    def state_dict(self) -> dict[str, Any]:
        return {"sub_optimizers": [opt.state_dict() for opt in self.sub_optimizers]}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        sub_states = state_dict.get("sub_optimizers", [])
        if len(sub_states) != len(self.sub_optimizers):
            raise ValueError(
                f"CompositeMatrixOptimizer expected {len(self.sub_optimizers)} sub-states, "
                f"got {len(sub_states)}"
            )
        for opt, st in zip(self.sub_optimizers, sub_states):
            _load_state_dict_preserving_groups(opt, st)
        self._refresh_param_groups()


def _is_mlp_matrix_spec(spec: MatrixParamSpec) -> bool:
    """Return True if `spec` is an MLP/FFN matrix (e.g. w1/w2/w3/fc1/fc2/gate/up/down_proj)."""
    name = spec.name.lower()
    mlp_tokens = (
        ".mlp.",
        ".ffn.",
        ".feed_forward.",
        ".moe.",
        ".gmoe.",
        ".w1.",
        ".w2.",
        ".w3.",
        ".fc1.",
        ".fc2.",
        ".gate_proj.",
        ".up_proj.",
        ".down_proj.",
    )
    if any(tok in name for tok in mlp_tokens):
        return True
    mlp_suffixes = (
        "w1.weight",
        "w2.weight",
        "w3.weight",
        "fc1.weight",
        "fc2.weight",
        "gate_proj.weight",
        "up_proj.weight",
        "down_proj.weight",
    )
    return name.endswith(mlp_suffixes)


def _is_normuon_matrix_spec(spec: MatrixParamSpec) -> bool:
    """Return True if `spec` should route to NorMuon in HybOpt v2 (MLP + Gen 4 cross-scale bridges)."""
    if _is_mlp_matrix_spec(spec):
        return True
    name = spec.name.lower()
    bridge_tokens = (
        ".bridges.",
        ".bridge.",
        ".w_bu.",
        ".w_td.",
        ".bu_proj.",
        ".td_proj.",
        ".act_proj.",
        ".scatter_proj.",
    )
    if any(tok in name for tok in bridge_tokens):
        return True
    bridge_suffixes = (
        "w_bu.weight",
        "w_td.weight",
        "bu_proj.weight",
        "td_proj.weight",
        "act_proj.weight",
        "scatter_proj.weight",
    )
    return name.endswith(bridge_suffixes)


def _build_hyb_norokls_normuon(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
    use_v2_routing: bool,
    default_q_poles: int,
    default_mlp_lr_ratio: float,
    default_mlp_wd: float,
    default_mup_gamma: float,
    default_max_precond_dim: int,
    default_okls_wd: float | None,
    default_aux_opt_mode: str,
    default_refresh_freq: int = 25,
    default_mlp_ns_mode: str = "jordan",
    default_mlp_ns_steps: int = 5,
    default_mlp_ns_precond: str = "none",
    default_aux_conv_normuon: bool = False,
    default_aux_conv_ns_mode: str | None = None,
    default_aux_conv_ns_steps: int = 5,
    default_aux_conv_ns_precond: str = "none",
    default_aux_corr_lr_scale: float = 1.0,
) -> HybridOptimizer:
    import math as _math

    from second_opt.optimizers.muon import NorMuonOptimizer, _normalize_ns_precond
    from second_opt.optimizers.okls import OKLSOptimizer, _resolve_okls_hparams

    owned_specs = select_owned_specs(partition, sharding, shard_optimizer)
    route_fn = _is_normuon_matrix_spec if use_v2_routing else _is_mlp_matrix_spec
    attn_params = [s.param for s in owned_specs if not route_fn(s)]
    mlp_params = [s.param for s in owned_specs if route_fn(s)]

    beta1, beta2, okls_eps, okls_wd = _resolve_okls_hparams(
        weight_decay=weight_decay, betas=betas, eps=eps, kwargs=kwargs
    )
    if "attn_wd" in kwargs:
        okls_wd = float(kwargs["attn_wd"])
    elif (
        default_okls_wd is not None
        and "weight_decay" not in kwargs
        and _math.isclose(weight_decay, 0.1, rel_tol=0.0, abs_tol=1e-12)
    ):
        okls_wd = float(default_okls_wd)

    sketch_seed_val = kwargs.get("sketch_seed", kwargs.get("seed", 12345))
    sketch_seed = 12345 if sketch_seed_val is None else int(sketch_seed_val)
    cautious_wd = bool(kwargs.get("cautious_wd", True))
    attn_lr = float(kwargs.get("attn_lr", lr))
    nesterov_alpha = float(kwargs.get("nesterov_alpha", 1.0))
    attn_nesterov_alpha = float(kwargs.get("attn_nesterov_alpha", nesterov_alpha))
    mlp_nesterov_alpha = float(kwargs.get("mlp_nesterov_alpha", nesterov_alpha))

    attn_opt: OKLSOptimizer | None = None
    if attn_params:
        attn_opt = OKLSOptimizer(
            [
                {
                    "params": attn_params,
                    "lr": attn_lr,
                    "base_lr": attn_lr,
                    "weight_decay": okls_wd,
                    "group_name": "matrix_attn_okls",
                    "is_aux": False,
                }
            ],
            lr=attn_lr,
            beta1=beta1,
            beta2=beta2,
            nesterov_alpha=attn_nesterov_alpha,
            eps=okls_eps,
            weight_decay=okls_wd,
            decomp_mode=str(kwargs.get("decomp_mode", "it_cancels")),
            update_freq=int(kwargs.get("update_freq", 1)),
            q_poles=int(kwargs.get("q_poles", kwargs.get("q", default_q_poles))),
            sketch_rank=int(kwargs.get("sketch_rank", kwargs.get("k", 8))),
            refresh_freq=int(kwargs.get("refresh_freq", kwargs.get("q_ref", default_refresh_freq))),
            pole_lmin=float(kwargs.get("pole_lmin", 1e-4)),
            pole_lmax=float(kwargs.get("pole_lmax", 4.0)),
            use_bf16_apply=bool(kwargs.get("use_bf16_apply", True)),
            exact_cov_tracking=bool(kwargs.get("exact_cov_tracking", True)),
            sketch_mode=str(kwargs.get("sketch_mode", "ortho")),
            cautious=bool(kwargs.get("cautious", False)),
            cautious_wd=cautious_wd,
            max_precond_dim=int(kwargs.get("max_precond_dim", default_max_precond_dim)),
            normuon_norm=bool(kwargs.get("normuon_norm", True)),
            normuon_beta2=float(kwargs.get("normuon_beta2", 0.95)),
            normuon_eps=float(kwargs.get("normuon_eps", 1e-10)),
            normuon_axis=str(kwargs.get("normuon_axis", "long")),
            sketch_seed=sketch_seed,
            profile_timings=bool(kwargs.get("profile_timings", True)),
            use_cudagraph=bool(kwargs.get("use_cudagraph", True)),
            schur_min_block=int(kwargs.get("schur_min_block", 256)),
            use_tma_syrk=bool(kwargs.get("use_tma_syrk", True)),
            exact_cov_every=int(kwargs.get("exact_cov_every", 1)),
            staggered_refresh=bool(kwargs.get("staggered_refresh", False)),
            stag_max_chunks=int(kwargs.get("stag_max_chunks", 8)),
            split_pole_streams=bool(kwargs.get("split_pole_streams", True)),
            max_refresh_streams=int(kwargs.get("max_refresh_streams", 2)),
            bg_staggered_refresh=bool(kwargs.get("bg_staggered_refresh", False)),
        )

    mlp_ns_mode = str(kwargs.get("mlp_ns_mode", kwargs.get("ns_mode", default_mlp_ns_mode)))
    mlp_ns_steps = int(kwargs.get("mlp_ns_steps", kwargs.get("ns_steps", default_mlp_ns_steps)))
    mlp_ns_precond = _normalize_ns_precond(
        str(kwargs.get("mlp_ns_precond", kwargs.get("ns_precond", default_mlp_ns_precond))),
        bool(kwargs.get("spec_norm_init", False)),
    )
    mlp_scale_mode = str(kwargs.get("mlp_scale_mode", kwargs.get("scale_mode", "mup_okls")))
    mup_d_ref = int(kwargs.get("mup_d_ref", 2048))

    mlp_opt: NorMuonOptimizer | None = None
    if mlp_params:
        mlp_lr = (
            float(kwargs["mlp_lr"])
            if "mlp_lr" in kwargs
            else float(lr) * float(kwargs.get("mlp_lr_ratio", default_mlp_lr_ratio))
        )
        mlp_wd = float(kwargs.get("mlp_wd", default_mlp_wd))
        mlp_opt = NorMuonOptimizer(
            [
                {
                    "params": mlp_params,
                    "lr": mlp_lr,
                    "base_lr": mlp_lr,
                    "weight_decay": mlp_wd,
                    "group_name": "matrix_mlp_normuon",
                    "is_aux": False,
                }
            ],
            lr=mlp_lr,
            momentum=float(kwargs.get("mlp_momentum", 0.95)),
            beta2=float(kwargs.get("mlp_beta2", 0.95)),
            nesterov=bool(kwargs.get("mlp_nesterov", True)),
            nesterov_alpha=mlp_nesterov_alpha,
            weight_decay=mlp_wd,
            ns_steps=mlp_ns_steps,
            ns_mode=mlp_ns_mode,
            ns_precond=mlp_ns_precond,
            scale_mode=mlp_scale_mode,
            mup_gamma=float(kwargs.get("mup_gamma", default_mup_gamma)),
            mup_d_ref=mup_d_ref,
            normuon_eps=float(kwargs.get("normuon_eps", 1e-10)),
            normuon_axis=str(kwargs.get("normuon_axis", "long")),
            cautious=bool(kwargs.get("mlp_cautious", False)),
            cautious_wd=bool(kwargs.get("mlp_cautious_wd", cautious_wd)),
            adamc_wd=bool(kwargs.get("mlp_adamc_wd", True)),
            use_cudagraph=bool(kwargs.get("mlp_use_cudagraph", kwargs.get("use_cudagraph", True))),
            syrk_ns_mode=str(kwargs.get("mlp_syrk_ns_mode", kwargs.get("syrk_ns_mode", "auto"))),
            profile_timings=bool(kwargs.get("profile_timings", True)),
        )

    subs = [opt for opt in (attn_opt, mlp_opt) if opt is not None]
    matrix_opt: CompositeMatrixOptimizer | None = (
        CompositeMatrixOptimizer(subs, attn_opt=attn_opt, mlp_opt=mlp_opt, route_fn=route_fn)
        if subs
        else None
    )

    aux_kw = resolve_aux_opt_kwargs(
        kwargs,
        default_aux_opt_mode=default_aux_opt_mode,
        default_aux_conv_normuon=default_aux_conv_normuon,
        default_aux_conv_ns_mode=default_aux_conv_ns_mode,
        default_aux_conv_ns_steps=default_aux_conv_ns_steps,
        default_aux_conv_ns_precond=default_aux_conv_ns_precond,
        default_aux_corr_lr_scale=default_aux_corr_lr_scale,
    )
    if "aux_conv_ns_mode" not in kwargs and "mlp_ns_mode" in kwargs:
        aux_kw["aux_conv_ns_mode"] = mlp_ns_mode
    return build_hybrid_matrix_optimizer(
        matrix_opt=matrix_opt,
        partition=partition,
        sharding=sharding,
        aux_lr=aux_lr,
        embed_weight_decay=embed_weight_decay,
        shard_optimizer=shard_optimizer,
        handles_own_sync=False,
        **aux_kw,
    )


@register_optimizer("hyb_norokls_normuon")
def build_hyb_norokls_normuon_optimizer(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> HybridOptimizer:
    """Build HybOpt v1: NorOKLS (q=6) on Attention/Hyena QKV+O + NorMuon-muP-CWD on MLP."""
    return _build_hyb_norokls_normuon(
        partition=partition,
        sharding=sharding,
        lr=lr,
        aux_lr=aux_lr,
        weight_decay=weight_decay,
        embed_weight_decay=embed_weight_decay,
        betas=betas,
        eps=eps,
        shard_optimizer=shard_optimizer,
        kwargs=kwargs,
        use_v2_routing=False,
        default_q_poles=6,
        default_mlp_lr_ratio=1.2e-3 / 3.5e-2,
        default_mlp_wd=0.20,
        default_mup_gamma=1.0,
        default_max_precond_dim=0,
        default_okls_wd=None,
        default_aux_opt_mode="adamw",
    )


@register_optimizer("hyb_norokls_normuon_v2")
def build_hyb_norokls_normuon_v2_optimizer(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> HybridOptimizer:
    """Build HybOpt v2: WSD-calibrated NorOKLS (q=4, wd=0.020) on mixer QKV+O + NorMuon v2.5
    (mup_gamma=0.5, mlp_wd=0.06, mlp_lr_ratio=1.35e-3/2.8e-2) on MLP & Gen 4 bridges + C-AdamW aux.
    """
    return _build_hyb_norokls_normuon(
        partition=partition,
        sharding=sharding,
        lr=lr,
        aux_lr=aux_lr,
        weight_decay=weight_decay,
        embed_weight_decay=embed_weight_decay,
        betas=betas,
        eps=eps,
        shard_optimizer=shard_optimizer,
        kwargs=kwargs,
        use_v2_routing=True,
        default_q_poles=4,
        default_mlp_lr_ratio=1.35e-3 / 2.8e-2,
        default_mlp_wd=0.06,
        default_mup_gamma=0.5,
        default_max_precond_dim=2048,
        default_okls_wd=0.020,
        default_aux_opt_mode="cautious_adamw",
    )


@register_optimizer("hyb_norokls_normuon_v3")
def build_hyb_norokls_normuon_v3_optimizer(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> HybridOptimizer:
    """Build Gen 6 HybOpt v3: NorOKLS (q=4, ref=15, BF16-refresh) on mixers + NorMuon (SpecNorm+PE-6)
    on MLP & bridges + SuperBkt+CG aux_conv (SpecNorm+PE-6, aux_corr_lr_scale=1.5) + C-AdamW aux.
    """
    return _build_hyb_norokls_normuon(
        partition=partition,
        sharding=sharding,
        lr=lr,
        aux_lr=aux_lr,
        weight_decay=weight_decay,
        embed_weight_decay=embed_weight_decay,
        betas=betas,
        eps=eps,
        shard_optimizer=shard_optimizer,
        kwargs=kwargs,
        use_v2_routing=True,
        default_q_poles=4,
        default_refresh_freq=15,
        default_mlp_lr_ratio=1.35e-3 / 2.8e-2,
        default_mlp_wd=0.06,
        default_mup_gamma=0.5,
        default_max_precond_dim=2048,
        default_okls_wd=0.020,
        default_mlp_ns_mode="polar_express",
        default_mlp_ns_steps=6,
        default_mlp_ns_precond="specnorm",
        default_aux_opt_mode="cautious_adamw",
        default_aux_conv_normuon=True,
        default_aux_conv_ns_mode="polar_express",
        default_aux_conv_ns_steps=6,
        default_aux_conv_ns_precond="specnorm",
        default_aux_corr_lr_scale=1.5,
    )


@register_optimizer("hyb_norokls_v3_1s")
def build_hyb_norokls_v3_1s_optimizer(
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> HybridOptimizer:
    """Build Gen 6 HybOpt v3-1S: unified NorOKLS (q=4, ref=15) with 2-sided mixers & 1-sided short-axis
    MLPs sharing the same `dim=2048` Cholesky bucket + SuperBkt+CG aux_conv (SpecNorm+PE-6, corr=1.5x).
    """
    import math as _math

    from second_opt.optimizers.okls import OKLSOptimizer, _resolve_okls_hparams

    owned_specs = select_owned_specs(partition, sharding, shard_optimizer)
    attn_params = [s.param for s in owned_specs if not _is_normuon_matrix_spec(s)]
    mlp_params = [s.param for s in owned_specs if _is_normuon_matrix_spec(s)]

    beta1, beta2, okls_eps, okls_wd = _resolve_okls_hparams(
        weight_decay=weight_decay, betas=betas, eps=eps, kwargs=kwargs
    )
    if "attn_wd" in kwargs:
        okls_wd = float(kwargs["attn_wd"])
    elif "weight_decay" not in kwargs and _math.isclose(
        weight_decay, 0.1, rel_tol=0.0, abs_tol=1e-12
    ):
        okls_wd = 0.017

    attn_lr = float(kwargs.get("attn_lr", lr))
    if "mlp_lr" in kwargs:
        mlp_lr = float(kwargs["mlp_lr"])
    elif "mlp_okls_lr" in kwargs:
        mlp_lr = float(kwargs["mlp_okls_lr"])
    else:
        mlp_lr = attn_lr * float(kwargs.get("mlp_lr_ratio", 0.80))
    mlp_wd = float(kwargs.get("mlp_wd", 0.022))

    sketch_seed_val = kwargs.get("sketch_seed", kwargs.get("seed", 12345))
    sketch_seed = 12345 if sketch_seed_val is None else int(sketch_seed_val)
    cautious_wd = bool(kwargs.get("cautious_wd", True))
    max_precond_dim = int(kwargs.get("max_precond_dim", 2048))
    one_sided_dim_threshold = int(kwargs.get("one_sided_dim_threshold", max_precond_dim))

    param_groups: list[dict[str, Any]] = []
    if attn_params:
        param_groups.append(
            {
                "params": attn_params,
                "lr": attn_lr,
                "base_lr": attn_lr,
                "weight_decay": okls_wd,
                "group_name": "matrix_attn_okls",
                "is_aux": False,
                "one_sided": False,
            }
        )
    if mlp_params:
        param_groups.append(
            {
                "params": mlp_params,
                "lr": mlp_lr,
                "base_lr": mlp_lr,
                "weight_decay": mlp_wd,
                "group_name": "matrix_mlp_okls_1s",
                "is_aux": False,
                "one_sided": True,
            }
        )

    matrix_opt: OKLSOptimizer | None = None
    if param_groups:
        matrix_opt = OKLSOptimizer(
            param_groups,
            lr=attn_lr,
            beta1=beta1,
            beta2=beta2,
            nesterov_alpha=float(kwargs.get("nesterov_alpha", 1.0)),
            eps=okls_eps,
            weight_decay=okls_wd,
            decomp_mode=str(kwargs.get("decomp_mode", "it_cancels")),
            update_freq=int(kwargs.get("update_freq", 1)),
            q_poles=int(kwargs.get("q_poles", kwargs.get("q", 4))),
            sketch_rank=int(kwargs.get("sketch_rank", kwargs.get("k", 8))),
            refresh_freq=int(kwargs.get("refresh_freq", kwargs.get("q_ref", 15))),
            pole_lmin=float(kwargs.get("pole_lmin", 1e-4)),
            pole_lmax=float(kwargs.get("pole_lmax", 4.0)),
            use_bf16_apply=bool(kwargs.get("use_bf16_apply", True)),
            exact_cov_tracking=bool(kwargs.get("exact_cov_tracking", True)),
            sketch_mode=str(kwargs.get("sketch_mode", "ortho")),
            cautious=bool(kwargs.get("cautious", False)),
            cautious_wd=cautious_wd,
            max_precond_dim=max_precond_dim,
            one_sided_dim_threshold=one_sided_dim_threshold,
            mup_gamma=float(kwargs.get("mup_gamma", 0.5)),
            normuon_norm=bool(kwargs.get("normuon_norm", True)),
            normuon_beta2=float(kwargs.get("normuon_beta2", 0.95)),
            normuon_eps=float(kwargs.get("normuon_eps", 1e-10)),
            normuon_axis=str(kwargs.get("normuon_axis", "long")),
            sketch_seed=sketch_seed,
            profile_timings=bool(kwargs.get("profile_timings", True)),
            use_cudagraph=bool(kwargs.get("use_cudagraph", True)),
            schur_min_block=int(kwargs.get("schur_min_block", 256)),
            use_tma_syrk=bool(kwargs.get("use_tma_syrk", True)),
            exact_cov_every=int(kwargs.get("exact_cov_every", 1)),
            staggered_refresh=bool(kwargs.get("staggered_refresh", False)),
            stag_max_chunks=int(kwargs.get("stag_max_chunks", 8)),
            split_pole_streams=bool(kwargs.get("split_pole_streams", True)),
            max_refresh_streams=int(kwargs.get("max_refresh_streams", 2)),
            bg_staggered_refresh=bool(kwargs.get("bg_staggered_refresh", False)),
        )

    aux_kw = resolve_aux_opt_kwargs(
        kwargs,
        default_aux_opt_mode="cautious_adamw",
        default_aux_conv_normuon=True,
        default_aux_conv_ns_mode="polar_express",
        default_aux_conv_ns_steps=6,
        default_aux_conv_ns_precond="specnorm",
        default_aux_corr_lr_scale=1.5,
    )
    return build_hybrid_matrix_optimizer(
        matrix_opt=matrix_opt,
        partition=partition,
        sharding=sharding,
        aux_lr=aux_lr,
        embed_weight_decay=embed_weight_decay,
        shard_optimizer=shard_optimizer,
        handles_own_sync=False,
        **aux_kw,
    )


def enable_optimizer_speedups(
    optimizer: Any,
    sharding: ShardingPlan | None = None,
    *,
    enable_mlp_cudagraph: bool = True,
    enable_dual_stream: bool = True,
    enable_bf16_pipelined_sync: bool = True,
    schur_min_block: int = 256,
    default_comm_dtype: torch.dtype = torch.bfloat16,
    all_gather_op: Callable[[torch.Tensor, torch.Tensor, Any, bool], Any] | None = None,
) -> ShardingPlan | None:
    """Enable B300 optimizer speedups natively on a `HybridOptimizer` (zero monkey-patching).

    Configures:
      1. Canonical `NorMuon` full-step CUDAGraph (`use_cudagraph=True` w/ zero-alloc vmean).
      2. Block-Schur Cholesky refresh `min_block=512` (preserving multi-stream dim-bucket refresh).
      3. Dual-stream `mlp_opt` (side stream) || `attn_opt` (main stream) execution.
      4. `SplitPhaseShardingPlan` (BF16 split-phase `MLP -> Attn` all_gather + register-fused
         BF16 `send_buf` writeback + transient FP32 sync for `ShardedPowerModelEMA.swap_in()`).

    Returns the active `ShardingPlan` (upgraded to `SplitPhaseShardingPlan` when distributed
    and `enable_bf16_pipelined_sync=True`) so the caller can pass the exact same instance into
    `ShardedPowerModelEMA(..., sharding=sharding)`.
    """
    from second_opt.optimizers.muon import MuonOptimizer
    from second_opt.optimizers.okls import OKLSOptimizer

    mat_opt = getattr(optimizer, "matrix_opt", None)
    if isinstance(mat_opt, CompositeMatrixOptimizer):
        if mat_opt.mlp_opt is not None and isinstance(mat_opt.mlp_opt, MuonOptimizer):
            mat_opt.mlp_opt.use_cudagraph = bool(enable_mlp_cudagraph)
            mat_opt.mlp_opt._invalidate_cudagraphs()
        if mat_opt.attn_opt is not None and isinstance(mat_opt.attn_opt, OKLSOptimizer):
            mat_opt.attn_opt.schur_min_block = int(schur_min_block)
    elif isinstance(mat_opt, MuonOptimizer):
        mat_opt.use_cudagraph = bool(enable_mlp_cudagraph)
        mat_opt._invalidate_cudagraphs()
    elif isinstance(mat_opt, OKLSOptimizer):
        mat_opt.schur_min_block = int(schur_min_block)

    if hasattr(optimizer, "enable_dual_stream") and callable(optimizer.enable_dual_stream):
        optimizer.enable_dual_stream(bool(enable_dual_stream))
    elif hasattr(mat_opt, "enable_dual_stream") and callable(mat_opt.enable_dual_stream):
        mat_opt.enable_dual_stream(bool(enable_dual_stream))

    eff_sharding = sharding if sharding is not None else getattr(optimizer, "sharding", None)
    if (
        enable_bf16_pipelined_sync
        and eff_sharding is not None
        and int(eff_sharding.world_size) > 1
        and mat_opt is not None
    ):
        if isinstance(eff_sharding, SplitPhaseShardingPlan):
            split_sharding = eff_sharding
        else:
            split_sharding = SplitPhaseShardingPlan.from_optimizer(
                eff_sharding,
                optimizer,
                default_comm_dtype=default_comm_dtype,
                all_gather_op=all_gather_op,
            )
        if hasattr(optimizer, "sharding"):
            optimizer.sharding = split_sharding

        if isinstance(mat_opt, CompositeMatrixOptimizer) and split_sharding.has_split:
            if mat_opt.mlp_opt is not None and callable(getattr(mat_opt.mlp_opt, "set_fused_sendbuf", None)):
                mat_opt.mlp_opt.set_fused_sendbuf(split_sharding, phase="mlp")
            if mat_opt.attn_opt is not None and callable(getattr(mat_opt.attn_opt, "set_fused_sendbuf", None)):
                mat_opt.attn_opt.set_fused_sendbuf(split_sharding, phase="attn")
        elif callable(getattr(mat_opt, "set_fused_sendbuf", None)):
            mat_opt.set_fused_sendbuf(split_sharding, phase="full")

        aux_opt = getattr(optimizer, "aux_opt", None)
        post_aux_opt = getattr(aux_opt, "post_aux_conv_opt", None) if aux_opt is not None else None
        if (
            split_sharding.has_aux_conv
            and post_aux_opt is not None
            and callable(getattr(post_aux_opt, "set_fused_sendbuf", None))
        ):
            post_aux_opt.set_fused_sendbuf(split_sharding, phase="aux_conv")
        return split_sharding

    return eff_sharding


__all__ = [
    "it_cancels",
    "common",
    "CompositeMatrixOptimizer",
    "enable_optimizer_speedups",
    "build_hyb_norokls_normuon_optimizer",
    "build_hyb_norokls_normuon_v2_optimizer",
    "build_hyb_norokls_normuon_v3_optimizer",
    "build_hyb_norokls_v3_1s_optimizer",
]
