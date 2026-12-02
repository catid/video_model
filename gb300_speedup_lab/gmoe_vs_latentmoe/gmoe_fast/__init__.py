"""``gmoe_fast``: Full-Stack Blackwell sm_103 (1x GB300 & 8x B300 walnut-ready) GMoE Speedup Package.

Disjoint custom-op namespace: ``gb300_gmoe_fast::*``.
Zero modifications to peer files or upstream repositories.
"""
from __future__ import annotations

import sys as _sys
import threading as _threading
from typing import Any

_CANON_NAMES = ("gmoe_fast", "gb300_speedup_lab.gmoe_vs_latentmoe.gmoe_fast")
_SUBMOD_NAMES = (
    "cudagraph_runner",
    "ddp_ep_overlap",
    "fast_expert_ops",
    "fast_gmoe_module",
    "fused_epilogue",
    "fused_expert_opt",
    "fused_router_prologue",
)
_PKG_INIT_RLOCK: _threading.RLock = vars(_sys).setdefault("_gmoe_fast_pkg_init_rlock", _threading.RLock())


def _dedup_existing_pkg() -> Any:
    import sys as s_

    cur_name = __name__
    keep_self = s_.modules.get(cur_name)
    for pkg_alias in _CANON_NAMES:
        if pkg_alias != cur_name and pkg_alias in s_.modules:
            cand = s_.modules[pkg_alias]
            if getattr(cand, "_GMOE_FAST_LOADED", False):
                existing_prefix = cand.__name__
                for sub in _SUBMOD_NAMES:
                    src_sub = s_.modules.get(f"{existing_prefix}.{sub}") or getattr(cand, sub, None)
                    if src_sub is not None:
                        s_.modules[f"{cur_name}.{sub}"] = src_sub
                        setattr(cand, sub, src_sub)
                s_.modules[cur_name] = cand
                if "." in cur_name:
                    p_name, leaf = cur_name.rsplit(".", 1)
                    p_mod = s_.modules.get(p_name)
                    if p_mod is not None:
                        setattr(p_mod, leaf, cand)
                return (cand, keep_self)
    return None


with _PKG_INIT_RLOCK:
    _DEDUP_HIT = _dedup_existing_pkg()
    if _DEDUP_HIT is None:
        from .cudagraph_runner import (
            RegionalGMoECUDAGraph,
            RooflinePlan,
            StaticGMoEInferGraph,
            StaticGMoETrainGraph,
            compile_backbone_regional,
            compute_gmoe_roofline_schedule,
            pack_video_frames_for_tcgen05,
        )
        from .ddp_ep_overlap import (
            AsyncExpertCommOverlap,
            EightB300ScalingReport,
            GroupParallelGMoEDispatcher,
            PackedCountsAllReducer,
            SimulatedProcessGroup,
            estimate_8xb300_scaling,
            model_8xb300_scaling,
        )
        from .fast_expert_ops import (
            build_fast_tile_map,
            clear_expert_ops_caches,
            fast_combine,
            fast_expert_ffn,
            fast_expert_infer_fwd,
            get_expert_ops_compiled_kernels,
        )
        from .fast_gmoe_module import (
            FastGMoEConfig,
            accelerate_gmoe_model,
            mark_bf16_shadow_fresh,
            restore_gmoe_model,
        )
        from .fused_epilogue import (
            SharedStreamOverlap,
            clear_epilogue_caches,
            fused_horizontal_proj_shared_fc1,
            fused_merge_shared_fc2,
            fused_shared_act,
            get_epilogue_compiled_kernels,
        )
        from .fused_expert_opt import (
            FusedBiasUpdate,
            FusedExpertAdamW,
            FusedShardedExpertAdamW,
            clear_opt_caches,
            create_fast_video_optimizer,
            expert_shard_range,
            get_opt_compiled_kernels,
        )
        from .fused_router_prologue import (
            clear_router_prologue_caches,
            fused_rmsnorm_gmoe_fs_router,
            fused_rmsnorm_grouped_router,
            get_router_prologue_compiled_kernels,
        )

        def get_all_gmoe_fast_compiled_kernels() -> dict[Any, Any]:
            """Return all recorded Triton CompiledKernel objects across ``gmoe_fast`` for 0-spill / <=99 KiB SMEM audits."""
            out: dict[Any, Any] = {}
            out.update(get_router_prologue_compiled_kernels())
            out.update(get_epilogue_compiled_kernels())
            out.update(get_expert_ops_compiled_kernels())
            out.update(get_opt_compiled_kernels())
            return out

        def clear_all_gmoe_fast_caches() -> None:
            clear_router_prologue_caches()
            clear_epilogue_caches()
            clear_expert_ops_caches()
            clear_opt_caches()

        _GMOE_FAST_LOADED = True
        _self_mod = _sys.modules[__name__]
        # Top-level `gmoe_fast` has no parent package, so aliasing it immediately is always safe;
        # dotted `gb300_speedup_lab.gmoe_vs_latentmoe.gmoe_fast` is only pre-aliased if its parent is already loaded!
        for _alias in _CANON_NAMES:
            if "." in _alias:
                _p_name, _leaf = _alias.rsplit(".", 1)
                _p_mod = _sys.modules.get(_p_name)
                if _p_mod is None:
                    continue
                setattr(_p_mod, _leaf, _self_mod)
            _sys.modules.setdefault(_alias, _self_mod)
            for _sub in _SUBMOD_NAMES:
                _sub_mod = _sys.modules.get(f"{__name__}.{_sub}")
                if _sub_mod is not None:
                    setattr(_self_mod, _sub, _sub_mod)
                    _sys.modules.setdefault(f"{_alias}.{_sub}", _sub_mod)
    else:
        _cand_mod, _ = _DEDUP_HIT
        for _k, _v in _cand_mod.__dict__.items():
            if not _k.startswith("__"):
                globals()[_k] = _v
        _GMOE_FAST_LOADED = True

__all__ = [
    "AsyncExpertCommOverlap",
    "EightB300ScalingReport",
    "FastGMoEConfig",
    "FusedBiasUpdate",
    "FusedExpertAdamW",
    "FusedShardedExpertAdamW",
    "GroupParallelGMoEDispatcher",
    "PackedCountsAllReducer",
    "RegionalGMoECUDAGraph",
    "RooflinePlan",
    "SharedStreamOverlap",
    "SimulatedProcessGroup",
    "StaticGMoEInferGraph",
    "StaticGMoETrainGraph",
    "accelerate_gmoe_model",
    "build_fast_tile_map",
    "clear_all_gmoe_fast_caches",
    "compile_backbone_regional",
    "compute_gmoe_roofline_schedule",
    "create_fast_video_optimizer",
    "estimate_8xb300_scaling",
    "expert_shard_range",
    "fast_combine",
    "fast_expert_ffn",
    "fast_expert_infer_fwd",
    "fused_horizontal_proj_shared_fc1",
    "fused_merge_shared_fc2",
    "fused_rmsnorm_gmoe_fs_router",
    "fused_rmsnorm_grouped_router",
    "fused_shared_act",
    "get_all_gmoe_fast_compiled_kernels",
    "mark_bf16_shadow_fresh",
    "model_8xb300_scaling",
    "pack_video_frames_for_tcgen05",
    "restore_gmoe_model",
]
