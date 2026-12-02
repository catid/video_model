"""Drop-in accelerated GMoE wrappers for Stage-1 T128 (GroupedMoE), Stage-2 Video (VideoGroupedMoE), and Walnut Gen-12/14 (second_opt.vos.gmoe.layers.VideoGroupedMoE).

Zero modifications to peer files (``moe_layers.py``, ``corrgdn2_moe_ffn.py``, ``gluon_tcgen05_moe.py``,
``fused_router_sort.py``, ``parallel_shared_moe.py``, ``blackwell_fp8_nvfp4_moe.py``, ``second_opt/``).

Key features:
- Preserves 100% exact ``nn.Parameter`` & buffer identity (zero checkpoint / optimizer state breakage!).
- Supports version-guarded BF16 weight shadows updated IN-KERNEL by ``FusedExpertAdamW(bf16_weight_shadows=True)``
  via ``_UseBF16ShadowFn`` (with CUDAGraph-safe fallback to live ``p.to(bfloat16)`` whenever shadows are not
  updated inside the same graph! #1545).
- Full Stage-2 ``VideoGroupedMoE`` parity across ``V3``, ``A1`` (``fs_selector="mean"``), ``A1_fg``
  (``fs_selector="prompt_blend"`` + ``set_prompt_cue`` / ``fg_weights``), ``set_valid_frame_mask`` (eager &
  ``torch.compile``), 2D/3D/5D inputs, ``inner_norm=False``, shared biases, AOT-CSE-proof ``_pending_counts``,
  selective activation checkpointing (SAC), ``torch.compile(checkpoint(m, ...), fullgraph=True)``,
  ``DataParallel`` replica safety, hook/override preservation, and Walnut ``second_opt.vos.gmoe`` compat!
"""
from __future__ import annotations

import contextlib
import copy
import functools
import importlib
import inspect
import math
import sys
import types
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import torch.fx.node
import torch.nn as nn
import torch.nn.functional as F

from .fast_expert_ops import ACTS, fast_expert_ffn, fast_expert_infer_fwd
from .fused_epilogue import (
    SharedStreamOverlap,
    fused_horizontal_proj_shared_fc1,
    fused_merge_shared_fc2,
    fused_shared_act,
)
from .fused_router_prologue import (
    NORM_GLOBAL,
    NORM_NONE,
    NORM_PER_GROUP,
    _fused_rmsnorm_grouped_router_bwd_op,
    _stamp_trusted_sorted_sig,
    fused_rmsnorm_gmoe_fs_router,
    fused_rmsnorm_grouped_router,
)


def _get_ready_sys_module(name: str) -> Any | None:
    """Return ``sys.modules[name]`` only when completely initialized (thread-safe vs concurrent imports, #1900 #4)."""
    mod = sys.modules.get(name)
    if mod is not None and not getattr(getattr(mod, "__spec__", None), "_initializing", False):
        return mod
    return None


@torch._dynamo.assume_constant_result
def _import_cached_module(name: str) -> Any:
    mod = _get_ready_sys_module(name)
    if mod is not None:
        return mod
    return importlib.import_module(name)


@torch._dynamo.assume_constant_result
def _import_moe_bench(subpath: str) -> Any:
    """Resolve ``moe_bench.<subpath>`` under either package-root or repo-root ``PYTHONPATH`` (#1716 #3, #1900 #4)."""
    cand_names = (
        f"moe_bench.{subpath}",
        f"gb300_speedup_lab.gmoe_vs_latentmoe.moe_bench.{subpath}",
    )
    for name in cand_names:
        mod = _get_ready_sys_module(name)
        if mod is not None:
            return mod
    last_err: Exception | None = None
    for name in cand_names:
        try:
            return importlib.import_module(name)
        except Exception as e:
            last_err = e
    assert last_err is not None
    raise last_err


def _is_compiling() -> bool:
    return bool(hasattr(torch, "compiler") and hasattr(torch.compiler, "is_compiling") and torch.compiler.is_compiling())


@torch._dynamo.assume_constant_result
def _can_mutate_self_in_dynamo(allow_graph_break: bool = False) -> bool:
    """Return False inside strict ``fullgraph=True`` Dynamo HOP subtracers where mutating ``self.aux_loss`` raises
    ``HOP: Unsafe side effect`` (#1716 #3), while returning True in eager, top-level ``torch.compile(m)``, and
    (when ``allow_graph_break=True`` for live differentiable ``aux_loss``) standard ``fullgraph=False`` HOP (#1901 #3d)!"""
    if not _is_compiling():
        return True
    try:
        f = sys._getframe(1)
        for _ in range(96):
            if f is None:
                break
            loc = f.f_locals
            tx = loc.get("tx") or loc.get("self")
            out = getattr(tx, "output", None)
            se = getattr(out, "side_effects", None)
            if se is not None and hasattr(se, "should_allow_side_effects_in_hop"):
                if se.should_allow_externally_visible_side_effects_in_subtracer() or se.should_allow_side_effects_in_hop():
                    return True
                tracer = getattr(out, "current_tracer", None)
                if tracer is not None and getattr(tracer, "parent", None) is not None:
                    if allow_graph_break and not bool(getattr(tx, "one_graph", False)) and not bool(getattr(out, "export", False)):
                        return True
                    return False
                return True
            f = f.f_back
    except Exception:
        pass
    return True


def _accum_pending_counts_inplace(prev: torch.Tensor | None, delta: torch.Tensor) -> torch.Tensor:
    """Accumulate ``_pending_*`` counts IN-PLACE preserving ``PackedCountsAllReducer`` weakref identity (#1900 #1)
    and handling ``m.to(other_device)`` / ``inference_mode`` transitions cleanly (#1901 #3d)."""
    d_c = delta.detach().to(torch.int64).contiguous()
    if prev is None or prev.device != d_c.device or prev.shape != d_c.shape:
        with torch.inference_mode(False), torch.no_grad():
            return d_c.clone()
    if prev.is_inference() or prev.dtype != torch.int64 or not prev.is_contiguous():
        with torch.inference_mode(False), torch.no_grad():
            return (prev.to(torch.int64) + d_c).contiguous().clone()
    prev.add_(d_c)
    return prev


_GLOBAL_STATE_ATTR = "_gmoe_fast_video_global_state_v5"
_SHARED_GLOBAL_STATE: dict[str, Any] | None = getattr(torch, _GLOBAL_STATE_ATTR, None)
if _SHARED_GLOBAL_STATE is None:
    _SHARED_GLOBAL_STATE = {
        "nonce": [0],
        "next_slot": [1],
        "reg": {},
    }
    setattr(torch, _GLOBAL_STATE_ATTR, _SHARED_GLOBAL_STATE)

_VCR_TRACE_NONCE: list[int] = _SHARED_GLOBAL_STATE["nonce"]


@torch._dynamo.assume_constant_result
def _next_vcr_trace_nonce() -> int:
    """Distinct compile-time integer per traced VideoGroupedMoE call preventing AOT CSE deduplication (#1716 #3)."""
    _VCR_TRACE_NONCE[0] += 1
    return _VCR_TRACE_NONCE[0]


_CTX_BIT_FRAMES = 1
_CTX_BIT_PREFIX = 2
_CTX_BIT_CUE = 4
_CTX_BIT_VFM = 8
_CTX_ATTR_TO_BIT = {
    "_ctx_num_frames": _CTX_BIT_FRAMES,
    "_ctx_num_prefix": _CTX_BIT_PREFIX,
    "_ctx_prompt_cue": _CTX_BIT_CUE,
    "_ctx_valid_frame_mask": _CTX_BIT_VFM,
}


@torch._dynamo.assume_constant_result
def _get_ingraph_mutated_ctx_mask(mod: nn.Module) -> int:
    """Return bitmask of ``mod._ctx_*`` attributes mutated IN-GRAPH during the current Dynamo trace (#1815 #2).

    Prevents traced Python reads (and static Dynamo guards!) on external ``set_frame_context`` / ``set_valid_frame_mask``
    calls while still capturing in-graph mutations before custom-op execution!
    """
    if not _is_compiling():
        return 0
    mask = 0
    try:
        f = sys._getframe(1)
        for _ in range(96):
            if f is None:
                break
            loc = f.f_locals
            tx = loc.get("tx") or loc.get("self")
            out = getattr(tx, "output", None)
            se = getattr(out, "side_effects", None)
            muts = getattr(se, "store_attr_mutations", None)
            if isinstance(muts, dict):
                for mut_var, attr_dict in muts.items():
                    if not isinstance(attr_dict, dict):
                        continue
                    matched = getattr(mut_var, "value", None) is mod
                    if not matched and hasattr(mut_var, "module_key") and hasattr(out, "get_submodule"):
                        try:
                            matched = out.get_submodule(mut_var.module_key) is mod
                        except Exception:
                            matched = False
                    if matched:
                        for k_attr, bit in _CTX_ATTR_TO_BIT.items():
                            if k_attr in attr_dict:
                                mask |= bit
                break
            f = f.f_back
    except Exception:
        return 0
    return mask


_SAC_DISPATCH_MODE_TYPES: tuple[type, ...] = tuple(
    m
    for m in (
        getattr(torch.utils.checkpoint, "_CachingTorchDispatchMode", None),
        getattr(torch.utils.checkpoint, "_CachedTorchDispatchMode", None),
    )
    if isinstance(m, type)
)


@contextlib.contextmanager
def _no_dispatch_modes(ref_t: torch.Tensor | None = None):
    """Hide internal detached count/snapshot ops from SAC modes only, preserving ``allow_mutation_on_saved_tensors`` (#1813 #1b)."""
    if _is_compiling() or (ref_t is not None and _is_fake_tensor(ref_t)) or not _SAC_DISPATCH_MODE_TYPES:
        yield
        return
    pd = getattr(torch.utils, "_python_dispatch", None)
    len_fn = getattr(pd, "_len_torch_dispatch_stack", None)
    pop_fn = getattr(pd, "_pop_mode", None)
    push_fn = getattr(pd, "_push_mode", None)
    if not (callable(len_fn) and callable(pop_fn) and callable(push_fn)):
        yield
        return
    n_modes = int(len_fn())
    if n_modes == 0:
        yield
        return
    popped = [pop_fn() for _ in range(n_modes)]
    if not any(isinstance(m, _SAC_DISPATCH_MODE_TYPES) for m in popped):
        for m in reversed(popped):
            push_fn(m)
        yield
        return
    try:
        for m in reversed(popped):
            if not isinstance(m, _SAC_DISPATCH_MODE_TYPES):
                push_fn(m)
        yield
    finally:
        rem = int(len_fn())
        for _ in range(rem):
            pop_fn()
        for m in reversed(popped):
            push_fn(m)


@contextlib.contextmanager
def _cuda_dev_ctx(dev: torch.device, ref_t: torch.Tensor | None = None):
    if (
        dev.type == "cuda"
        and not _is_compiling()
        and (ref_t is None or not _is_fake_tensor(ref_t))
        and torch.cuda.is_available()
    ):
        with torch.cuda.device(dev):
            yield
    else:
        yield


@dataclass
class FastGMoEConfig:
    """Feature toggles for incremental ablation & optimal Blackwell sm_103 deployment."""

    use_fused_router: bool = True
    use_fast_experts: bool = True
    use_horiz_proj: bool = False           # Default False on train/prefill per #1296 GB300 telemetry; opt-in for decode
    use_fused_shared_act: bool = False     # Auto-enabled on strided hproj slices; native TensorIterator faster on contig
    use_horiz_merge: bool = False          # Opt-in zero-copy Dual-K output epilogue (False by default per #1199)
    use_side_stream_train: bool = False    # False at large training batch per #1197 (SMs already saturated)
    use_side_stream_infer: bool = True     # True at low-batch decode (B <= 8) per #1197
    use_gluon_fc2: bool = True             # Peer gluon_fc2_combine_fwd for BM=128 (tcgen05 fused FC2 + combine!)
    use_gluon_experts: bool = False        # Opt-in peer gluon_expert_ffn (GB300 T128: +22 ms/step slower than fast path)
    use_presorted_route: bool = True       # Single-pass counting sort in router -> zero double-sort in experts!
    use_bf16_shadows: bool = True          # Use version-guarded BF16 shadows updated in FusedExpertAdamW
    prefer_gluon_decode: bool = True       # Peer single-launch expert_resident_infer_fwd (decode B<=64)
    infer_wfmt: str = "bf16"               # "bf16" | "mxfp8" | "w4a8" (via peer blackwell_fp8_nvfp4_moe cache)
    allow_cudagraph_quant_cache: bool = False  # Opt-in frozen-weight W4A8/MXFP8 cache inside inference CUDAGraph (#1545 :284)
    allow_tf32_router: bool | None = None  # None -> respect matmul.allow_tf32; NEVER downgrades router to BF16!


class _UseBF16ShadowFnImpl(torch.autograd.Function):
    """Forward uses pre-cast BF16 shadow (0 HBM cast!); backward routes grad directly to FP32 master param."""

    @staticmethod
    def forward(ctx, master_param: torch.Tensor, bf16_shadow: torch.Tensor):
        ctx.master_dtype = master_param.dtype
        return bf16_shadow

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if grad_out is None:
            return None, None
        return grad_out.to(ctx.master_dtype), None


_UseBF16ShadowFnImpl.__name__ = "_UseBF16ShadowFn"


class _UseBF16ShadowFn:
    """Non-``Function`` proxy avoiding both Python 3.13 Dynamo ``LOAD_SUPER_ATTR`` crash (#1953) and standalone FakeTensor ``SIGABRT`` (#1891)."""

    @staticmethod
    def apply(master_param: torch.Tensor, bf16_shadow: torch.Tensor):
        if not _is_compiling() and (_is_fake_tensor(master_param) or _is_fake_tensor(bf16_shadow)):
            fk_base = bf16_shadow if _is_fake_tensor(bf16_shadow) else master_param
            if (
                torch.cuda.is_initialized()
                and fk_base.device.type == "cuda"
                and int(fk_base.device.index or 0) >= torch.cuda.device_count()
            ):
                with torch.no_grad():
                    if _is_fake_tensor(bf16_shadow):
                        return bf16_shadow.detach().clone()
                    return master_param.detach().new_zeros(bf16_shadow.shape, dtype=bf16_shadow.dtype)
            if torch.is_grad_enabled() and master_param.requires_grad:
                return (master_param * 0.0).to(bf16_shadow.dtype) + bf16_shadow.detach()
            return bf16_shadow
        return _UseBF16ShadowFnImpl.apply(master_param, bf16_shadow)


def _is_fake_tensor(t: torch.Tensor) -> bool:
    try:
        return bool(torch._subclasses.fake_tensor.is_fake(t))
    except Exception:
        return False


def _is_stream_capturing(t: torch.Tensor) -> bool:
    if _is_compiling() or _is_fake_tensor(t):
        return False
    if not t.is_cuda or not torch.cuda.is_available():
        return False
    with torch.cuda.device(t.device):
        return bool(torch.cuda.is_current_stream_capturing())


def _get_expert_weight(p: nn.Parameter, target_dtype: torch.dtype, use_shadow: bool) -> torch.Tensor:
    """Return pre-cast / all-gathered shadow if version-exact (and graph-safe), else cast live ``p`` (#1813 #5c)."""
    if not _is_compiling():
        from_ag = bool(getattr(p, "_gmoe_shadow_from_ag", False))
        if (use_shadow or from_ag) and not p.is_inference():
            if not (_is_stream_capturing(p) and not getattr(p, "_gmoe_shadow_cg_active", False)):
                sh = getattr(p, "_gmoe_bf16_shadow", None)
                if (
                    isinstance(sh, torch.Tensor)
                    and sh.device == p.device
                    and sh.shape == p.shape
                    and getattr(p, "_gmoe_bf16_shadow_ver", -1) == p._version
                    and (from_ag or sh.dtype == target_dtype)
                ):
                    sh_use = sh if sh.dtype == target_dtype else sh.to(target_dtype)
                    if torch.is_grad_enabled() and p.requires_grad:
                        return _UseBF16ShadowFn.apply(p, sh_use)
                    return sh_use
    return p if p.dtype == target_dtype else p.to(target_dtype)


def _get_expert_weight_for_bf16(p: nn.Parameter, use_shadow: bool) -> torch.Tensor:
    """Return pre-cast BF16 shadow if version-exact (and graph-safe), else cast live ``p`` dynamically."""
    return _get_expert_weight(p, torch.bfloat16, use_shadow)


def _select_expert_weights(
    z_exp: torch.Tensor,
    w1: nn.Parameter,
    w2: nn.Parameter,
    use_shadow: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve ``(z_exp, w1_use, w2_use)`` honoring autocast, FP64 precision, and ZeRO-1 all-gathered shadows (#1813 #3c, #5c)."""
    if z_exp.dtype == torch.float64 or w1.dtype == torch.float64 or w2.dtype == torch.float64:
        return (
            z_exp,
            _get_expert_weight(w1, w1.dtype, use_shadow),
            _get_expert_weight(w2, w2.dtype, use_shadow),
        )
    if z_exp.is_cuda and (torch.is_autocast_enabled("cuda") or z_exp.dtype == torch.bfloat16):
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else z_exp.dtype
        z_out = z_exp if z_exp.dtype == dt else z_exp.to(dt)
        return (
            z_out,
            _get_expert_weight(w1, dt, use_shadow),
            _get_expert_weight(w2, dt, use_shadow),
        )
    dt_f = z_exp.dtype
    return (
        z_exp,
        _get_expert_weight(w1, dt_f, use_shadow),
        _get_expert_weight(w2, dt_f, use_shadow),
    )


def mark_bf16_shadow_fresh(p: nn.Parameter) -> None:
    """Record ``p._version`` after ``FusedExpertAdamW`` updates ``p`` and ``p._gmoe_bf16_shadow`` together."""
    if hasattr(p, "_gmoe_bf16_shadow") and not p.is_inference():
        p._gmoe_bf16_shadow_ver = p._version  # type: ignore[attr-defined]


def _get_or_build_quant_cache(mod: nn.Module, wfmt: str, act: str = "swiglu"):
    if wfmt == "bf16":
        return None
    cache = getattr(mod, "_gmoe_fast_qcache", None)
    key = (wfmt, act)
    if cache is None or getattr(cache, "_wfmt_act_key", None) != key:
        qmod = _import_moe_bench("kernels.blackwell_fp8_nvfp4_moe")
        cache = qmod.ExpertWeightCache(wfmt=wfmt, act=act)
        cache._wfmt_act_key = key  # type: ignore[attr-defined]
        mod._gmoe_fast_qcache = cache  # type: ignore[attr-defined]
    return cache


def _has_global_module_hooks() -> bool:
    m_mod = nn.modules.module
    return bool(
        getattr(m_mod, "_global_forward_pre_hooks", None)
        or getattr(m_mod, "_global_forward_hooks", None)
        or getattr(m_mod, "_global_backward_pre_hooks", None)
        or getattr(m_mod, "_global_backward_hooks", None)
    )


def _submod_has_hooks_or_custom_fwd(sub: nn.Module | None, *, base_cls_names: tuple[str, ...] = ()) -> bool:
    """True iff ``sub`` has forward/backward hooks or an instance/subclass ``forward`` override (#1716 #3)."""
    if sub is None:
        return False
    if (
        sub._forward_pre_hooks
        or sub._forward_hooks
        or sub._backward_pre_hooks
        or sub._backward_hooks
    ):
        return True
    if "forward" in sub.__dict__:
        return True
    if base_cls_names:
        cls = type(sub)
        if cls.__name__ not in base_cls_names:
            for base in cls.__mro__[1:]:
                if base.__name__ in base_cls_names:
                    if cls.forward is not base.forward:
                        return True
                    break
            else:
                return True
    return False


def _any_child_has_hooks_or_override(self: nn.Module) -> bool:
    if _has_global_module_hooks():
        return True
    if _submod_has_hooks_or_custom_fwd(getattr(self, "proj", None), base_cls_names=("Linear", "FP8Linear")):
        return True
    if _submod_has_hooks_or_custom_fwd(getattr(self, "merge", None), base_cls_names=("Linear", "FP8Linear")):
        return True
    if _submod_has_hooks_or_custom_fwd(getattr(self, "inner_norm", None), base_cls_names=("RMSNorm",)):
        return True
    if _submod_has_hooks_or_custom_fwd(getattr(self, "experts", None), base_cls_names=("RoutedExperts", "ReLU2RoutedExperts")):
        return True
    sh = getattr(self, "shared", None)
    if sh is not None:
        if _submod_has_hooks_or_custom_fwd(sh, base_cls_names=("SwiGLUMLP", "ReLU2MLP", "ReLU2SharedMLP", "VOSMLP")):
            return True
        for fc_attr in ("fc1", "fc2", "w1", "w2"):
            fc_m = getattr(sh, fc_attr, None)
            if isinstance(fc_m, nn.Module) and _submod_has_hooks_or_custom_fwd(fc_m, base_cls_names=("Linear", "FP8Linear")):
                return True
    return False


def _call_orig_forward(self: nn.Module, orig_fwd: Any, *args: Any, **kwargs: Any) -> Any:
    if orig_fwd is not None:
        return orig_fwd(*args, **kwargs)
    return type(self).forward(self, *args, **kwargs)


# =============================================================================
# 1. Stage-1 T128 GroupedMoE Fast Forward
# =============================================================================


def _run_fast_gmoe_forward(
    self: nn.Module,
    x: torch.Tensor,
    cfg: FastGMoEConfig,
    stream_helper: SharedStreamOverlap,
    orig_fwd: Any = None,
) -> torch.Tensor:
    """Accelerated drop-in forward for ``moe_bench.layers.moe_layers.GroupedMoE``."""
    if (
        getattr(self, "router_input", "proj") != "proj"
        or getattr(self, "shared_gate", None) is not None
        or bool(getattr(self, "collect_stats", False))
        or _any_child_has_hooks_or_override(self)
    ):
        return _call_orig_forward(self, orig_fwd, x)
    with _cuda_dev_ctx(x.device, x):
        return _run_fast_gmoe_forward_inner(self, x, cfg, stream_helper, orig_fwd)


def _run_fast_gmoe_forward_inner(
    self: nn.Module,
    x: torch.Tensor,
    cfg: FastGMoEConfig,
    stream_helper: SharedStreamOverlap,
    orig_fwd: Any = None,
) -> torch.Tensor:
    is_compiling = _is_compiling()
    can_mut = _can_mutate_self_in_dynamo()
    if (not is_compiling) and (not _is_backward_recompute()):
        self._gmoe_fast_calls = getattr(self, "_gmoe_fast_calls", 0) + 1  # type: ignore[attr-defined]
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    t = int(flat.shape[0]) if not is_compiling else flat.shape[0]
    t_is_zero = (not is_compiling) and (int(t) == 0)
    g = int(self.groups)
    n = int(self.n)
    d_sub = int(self.d_sub)
    act = getattr(self.experts, "act", "swiglu")

    has_shared = self.shared is not None
    can_hproj = (
        has_shared
        and cfg.use_horiz_proj
        and getattr(self.proj, "bias", None) is None
        and getattr(self.shared.fc1, "bias", None) is None
        and self.proj.weight.dtype == self.shared.fc1.weight.dtype
    )
    can_hmerge = (
        has_shared
        and cfg.use_horiz_merge
        and getattr(self.merge, "bias", None) is None
        and getattr(self.shared.fc2, "bias", None) is None
        and self.merge.weight.dtype == self.shared.fc2.weight.dtype
    )
    use_side = (
        (not is_compiling)
        and has_shared
        and flat.is_cuda
        and (
            (self.training and cfg.use_side_stream_train)
            or ((not self.training) and cfg.use_side_stream_infer and int(t) <= 8)
        )
    )

    sh_handle = None
    sh_act = None
    sh_out = None
    if can_hproj and not use_side:
        z_pre, sh_pre = fused_horizontal_proj_shared_fc1(flat, self.proj.weight, self.shared.fc1.weight)
        if cfg.use_fused_shared_act:
            sh_act = fused_shared_act(sh_pre, act=act)
        elif act == "swiglu":
            sg, su = sh_pre.chunk(2, dim=-1)
            sh_act = F.silu(sg) * su
        else:
            sh_act = torch.relu(sh_pre).square()
    else:
        if has_shared and use_side:
            def _run_sh(xf):
                sh_h = F.linear(xf, self.shared.fc1.weight, self.shared.fc1.bias)
                sa = fused_shared_act(sh_h, act=act) if cfg.use_fused_shared_act else (
                    F.silu(sh_h.chunk(2, -1)[0]) * sh_h.chunk(2, -1)[1] if act == "swiglu" else torch.relu(sh_h).square()
                )
                return F.linear(sa, self.shared.fc2.weight, self.shared.fc2.bias)

            sh_weights = tuple(
                t_ for t_ in (self.shared.fc1.weight, self.shared.fc1.bias, self.shared.fc2.weight, self.shared.fc2.bias)
                if isinstance(t_, torch.Tensor)
            )
            sh_out, sh_handle = stream_helper.launch_shared(flat, _run_sh, extra_tensors=sh_weights)
        z_pre = self.proj(flat)
        if has_shared and not use_side:
            sh_pre = self.shared.fc1(flat)
            if cfg.use_fused_shared_act:
                sh_act = fused_shared_act(sh_pre, act=act)
            elif act == "swiglu":
                sg, su = sh_pre.chunk(2, dim=-1)
                sh_act = F.silu(sg) * su
            else:
                sh_act = torch.relu(sh_pre).square()

    zdt = z_pre.dtype
    is_infer_fast = _is_true_infer(self.training) and cfg.use_fast_experts
    want_sort = bool(
        cfg.use_presorted_route
        and z_pre.is_cuda
        and cfg.use_fast_experts
        and not is_compiling
        and not (is_infer_fast and cfg.infer_wfmt in ("mxfp8", "w4a8"))
    )
    need_router_stats = bool(self.training or self.collect_stats or self.bias_rate > 0.0 or (not want_sort) or t_is_zero)
    presorted_route = None
    lse = None
    if cfg.use_fused_router and getattr(self, "score", "softmax") == "softmax":
        nm = "none" if self.inner_norm is None else getattr(self, "norm_mode", "global")
        nw = None if self.inner_norm is None else self.inner_norm.weight
        eps = 1e-6 if self.inner_norm is None else float(self.inner_norm.eps)
        rr = fused_rmsnorm_grouped_router(
            z_pre,
            self.router_w,
            self.top_k,
            norm_w=nw,
            route_bias=self.route_bias,
            scale=self.scale,
            eps=eps,
            norm_mode=nm,
            norm_topk=self.norm_topk,
            aux_coef_base=self.aux_coef,
            recalibrate_aux=False,
            with_stats=need_router_stats,
            allow_tf32=cfg.allow_tf32_router,
            compute_sort=want_sort,
        )
        z_exp = rr["z_out"].reshape(t * g, d_sub)
        if z_exp.dtype != zdt:
            z_exp = z_exp.to(zdt)
        fidx = rr["flat_idx"]
        gate = rr["gate"]
        lse = rr["lse"]
        counts = rr.get("counts")
        if counts is None and "sort_counts" in rr:
            counts = rr["sort_counts"].view(g, n).to(torch.int64)
        aux = rr.get("aux_loss", gate.new_zeros(()))
        if "perm" in rr:
            rr["_gmoe_internal_fresh_sort"] = True
            presorted_route = rr
    else:
        if self.inner_norm is not None:
            with torch.amp.autocast(x.device.type, enabled=False):
                zf = z_pre.float() if z_pre.dtype in (torch.float16, torch.bfloat16) else z_pre
                if getattr(self, "norm_mode", "global") == "per_group":
                    zc = F.rms_norm(zf.view(-1, g, d_sub), (d_sub,), eps=self.inner_norm.eps)
                    z = zc.view(-1, self.d_model) * self.inner_norm.weight.to(zf.dtype)
                else:
                    z = F.rms_norm(zf, (self.d_model,), self.inner_norm.weight.to(zf.dtype), self.inner_norm.eps)
        else:
            z = z_pre
        z = z * self.scale
        zg = z.reshape(t, g, d_sub)
        with torch.amp.autocast(x.device.type, enabled=False):
            logits = torch.einsum(
                "tgd,gnd->tgn",
                zg.float() if zg.dtype != torch.float64 else zg,
                self.router_w.float() if self.router_w.dtype != torch.float64 else self.router_w,
            )
            lse = torch.logsumexp(logits, dim=-1).reshape(t * g)
        rmod = _import_moe_bench("layers.routing")
        fidx, gate, probs = rmod.grouped_topk_route(logits, self.top_k, self.route_bias, self.score, self.norm_topk)
        z_exp = zg.reshape(t * g, d_sub).to(zdt)
        counts = rmod.expert_counts(fidx, g * n).view(g, n)
        if self.training and self.aux_coef > 0 and not t_is_zero:
            n_tok_t = torch.ones_like(logits[..., 0, 0]).sum()
            denom_t = n_tok_t.clamp_min(1.0)
            p_mean_t = probs.float().sum(dim=0) / denom_t
            aux = torch.where(
                n_tok_t > 0,
                self.aux_coef * n * ((counts.float() / denom_t) * p_mean_t).sum(),
                probs.new_zeros(()),
            )
        else:
            aux = probs.new_zeros(())

    rs = float(getattr(self, "routed_scale", getattr(self, "routed_scaling_factor", 1.0)))
    if rs != 1.0:
        gate = gate * rs

    w1, w2 = self.experts.w1, self.experts.w2
    z_exp, w1_use, w2_use = _select_expert_weights(z_exp, w1, w2, cfg.use_bf16_shadows)

    fresh_pr = bool(presorted_route is not None and presorted_route.pop("_gmoe_internal_fresh_sort", False))
    if is_infer_fast:
        if cfg.infer_wfmt in ("mxfp8", "w4a8") and z_exp.is_cuda:
            if _is_stream_capturing(z_exp) and not cfg.allow_cudagraph_quant_cache:
                q_ffn = _import_moe_bench("kernels.blackwell_fp8_nvfp4_moe").fused_expert_ffn
                y_exp = q_ffn(z_exp, fidx, gate, w1_use, w2_use, act=act, wfmt=cfg.infer_wfmt)
            else:
                qcache = _get_or_build_quant_cache(self, cfg.infer_wfmt, act=act)
                y_exp = qcache(z_exp, fidx, gate, w1, w2)
        else:
            y_exp = fast_expert_infer_fwd(
                z_exp, fidx, gate, w1_use, w2_use, act=act,
                route=presorted_route, prefer_gluon_decode=cfg.prefer_gluon_decode,
                _internal_fresh_route=fresh_pr,
            )
    elif cfg.use_fast_experts:
        y_exp = fast_expert_ffn(
            z_exp, fidx, gate, w1_use, w2_use, act=act,
            use_gluon_fc2=cfg.use_gluon_fc2, use_gluon_experts=cfg.use_gluon_experts,
            presorted_route=presorted_route,
            _internal_fresh_route=fresh_pr,
        )
    else:
        expert_ffn = _import_moe_bench("kernels.expert_ops").expert_ffn
        y_exp = expert_ffn(z_exp, fidx, gate, w1_use, w2_use, ACTS[act])

    y_routed = y_exp.reshape(t, self.d_model)

    if can_hmerge and sh_act is not None:
        out = fused_merge_shared_fc2(y_routed, sh_act, self.merge.weight, self.shared.fc2.weight)
    else:
        out = self.merge(y_routed)
        if has_shared:
            if sh_out is not None:
                sh_out = stream_helper.join(sh_out, sh_handle)
                out = out + sh_out
            else:
                assert sh_act is not None
                out = out + self.shared.fc2(sh_act)

    zloss_c = float(getattr(self, "zloss_coef", 0.0))
    has_live_aux_g = bool(self.training and torch.is_grad_enabled() and (self.aux_coef > 0.0 or zloss_c > 0.0))
    eff_mut_g = can_mut or (has_live_aux_g and _can_mutate_self_in_dynamo(True))
    if self.training and self.aux_coef > 0:
        if is_compiling:
            has_tok_g = torch.ones_like(gate[:, 0]).sum() > 0
            aux_tot = torch.where(has_tok_g, aux, gate.new_zeros(()))
        else:
            aux_tot = gate.new_zeros(()) if t_is_zero else aux
    else:
        aux_tot = gate.new_zeros(())
    if self.training and zloss_c > 0.0 and lse is not None and (is_compiling or lse.numel() > 0):
        lse_f = lse.to(gate.dtype)
        lse_cnt = torch.ones_like(lse_f).sum()
        aux_tot = aux_tot + torch.where(
            lse_cnt > 0,
            zloss_c * (lse_f.pow(2).sum() / lse_cnt.clamp_min(1.0)),
            gate.new_zeros(()),
        )

    if eff_mut_g:
        if counts is not None:
            with _no_dispatch_modes(x):
                c_d = counts.detach().to(torch.int64).contiguous()
                if is_compiling:
                    self.last_counts = c_d
                elif (not self.training) and (not _is_stream_capturing(x)):
                    self.last_counts = c_d.clone()
                else:
                    cbuf = getattr(self, "_gmoe_counts_buf", None)
                    if (
                        cbuf is None
                        or cbuf.shape != c_d.shape
                        or cbuf.device != c_d.device
                        or cbuf.dtype != torch.int64
                        or cbuf.is_inference()
                    ):
                        with torch.inference_mode(False), torch.no_grad():
                            cbuf = torch.empty_like(c_d)
                        self._gmoe_counts_buf = cbuf  # type: ignore[attr-defined]
                    cbuf.copy_(c_d)
                    self.last_counts = cbuf
                    if (
                        self.training
                        and _should_accumulate_pending_counts(True, x)
                        and hasattr(self, "_pending_counts")
                        and not t_is_zero
                    ):
                        self._pending_counts = _accum_pending_counts_inplace(self._pending_counts, c_d)
        else:
            self.last_counts = None
        self.aux_loss = aux_tot
    elif is_compiling:
        c_hop = (
            counts.detach().to(torch.int64).contiguous()
            if counts is not None
            else torch.empty((0, 0), device=out.device, dtype=torch.int64)
        )
        _ = _hop_publish_state_op(
            aux_tot.detach(),
            aux_tot.new_empty((0,)),
            False,
            c_hop,
            counts is not None,
            _get_or_alloc_video_slot(self),
            _KIND_T128,
            bool(self.training and torch.is_grad_enabled()),
            has_live_aux_g,
            False,
            _next_vcr_trace_nonce(),
        )
    return out.reshape(shape)


# =============================================================================
# 2. Walnut Gen-12/14 second_opt.vos.gmoe.layers.VideoGroupedMoE Fast Forward (#1709)
# =============================================================================


@torch._dynamo.assume_constant_result
def _resolve_walnut_pkg_and_layers_mod(mod: nn.Module) -> tuple[str, Any]:
    """Resolve ``('second_opt.vos.gmoe', layers_mod)`` safely across subclasses in ``__main__`` (#1813 #2c, #1900 #4)."""
    for cls in type(mod).__mro__:
        mname = getattr(cls, "__module__", "") or ""
        if mname.endswith(".vos.gmoe.layers") or mname == "second_opt.vos.gmoe.layers":
            pkg = mname.rsplit(".", 1)[0]
            l_mod = _get_ready_sys_module(mname)
            if l_mod is None:
                l_mod = importlib.import_module(mname)
            return pkg, l_mod
    mname = type(mod).__module__
    pkg = mname.rsplit(".", 1)[0] if "." in mname else "second_opt.vos.gmoe"
    l_mod = _get_ready_sys_module(f"{pkg}.layers") or _get_ready_sys_module(mname)
    if l_mod is None:
        try:
            l_mod = importlib.import_module(f"{pkg}.layers")
        except Exception:
            l_mod = None
    return pkg, l_mod


def _run_fast_walnut_gmoe_forward(
    self: nn.Module,
    x: torch.Tensor,
    cfg: FastGMoEConfig,
    stream_helper: SharedStreamOverlap,
    orig_fwd: Any = None,
    *,
    return_aux: bool = False,
    aux_z_loss: Any = None,
) -> Any:
    """Accelerated drop-in forward for Walnut ``second_opt.vos.gmoe.layers.VideoGroupedMoE`` (#1709, #1813 #2, #1815 #1, #1819 #3a)."""
    if (
        getattr(self, "score", "softmax") != "softmax"
        or _any_child_has_hooks_or_override(self)
    ):
        return _call_orig_forward(self, orig_fwd, x, return_aux=return_aux, aux_z_loss=aux_z_loss)

    orig_shape = x.shape
    if orig_shape[-1] != self.d_model:
        raise ValueError(f"VideoGroupedMoE expected last dim {self.d_model}, got {orig_shape[-1]}")

    is_compiling = _is_compiling()
    can_mut = _can_mutate_self_in_dynamo()
    if (not is_compiling) and (not _is_backward_recompute()):
        self._gmoe_fast_calls = getattr(self, "_gmoe_fast_calls", 0) + 1  # type: ignore[attr-defined]

    x2 = x.reshape(-1, self.d_model)
    t_sym = x2.shape[0]
    t_zero = (not is_compiling) and (int(t_sym) == 0)
    g = int(self.groups)
    n = int(self.experts_per_group)
    d_g = int(self.d_g)
    act_name = getattr(self, "act_name", "swiglu")
    act_id = int(getattr(self, "act", 0))

    # Walnut's shared MLP (`SwiGLUMLP`) is ALWAYS SwiGLU (`fc1 -> 2*d_ff`, `fc2 <- d_ff`), even when experts use relu2 (#1813 #2b)!
    has_shared = getattr(self, "shared", None) is not None
    sh_is_swiglu = (
        has_shared
        and isinstance(getattr(self.shared, "fc1", None), nn.Linear)
        and isinstance(getattr(self.shared, "fc2", None), nn.Linear)
        and self.shared.fc1.out_features == 2 * self.shared.fc2.in_features
    )
    can_hproj = (
        sh_is_swiglu
        and cfg.use_horiz_proj
        and isinstance(self.proj, nn.Linear)
        and self.proj.bias is None
        and self.shared.fc1.bias is None
        and self.proj.weight.dtype == self.shared.fc1.weight.dtype
    )
    can_hmerge = (
        sh_is_swiglu
        and cfg.use_horiz_merge
        and isinstance(self.merge, nn.Linear)
        and self.merge.bias is None
        and self.shared.fc2.bias is None
        and self.merge.weight.dtype == self.shared.fc2.weight.dtype
    )

    sh_act = None
    sh_out = None
    with _cuda_dev_ctx(x2.device, x2):
        if can_hproj:
            z_pre, sh_pre = fused_horizontal_proj_shared_fc1(x2, self.proj.weight, self.shared.fc1.weight)
            if cfg.use_fused_shared_act:
                sh_act = fused_shared_act(sh_pre, act="swiglu")
            else:
                sg, su = sh_pre.chunk(2, dim=-1)
                sh_act = F.silu(sg) * su
        else:
            z_pre = self.proj(x2)
            if has_shared:
                if can_hmerge:
                    sh_pre = self.shared.fc1(x2)
                    if cfg.use_fused_shared_act:
                        sh_act = fused_shared_act(sh_pre, act="swiglu")
                    else:
                        sg, su = sh_pre.chunk(2, dim=-1)
                        sh_act = F.silu(sg) * su
                else:
                    sh_out = self.shared(x2)

        record_train_counts = bool(self.training and torch.is_grad_enabled())
        need_stats = bool(record_train_counts or self.aux_coef > 0.0)
        is_infer = _is_true_infer(self.training)
        has_live_aux = bool(self.aux_coef > 0.0 or self.router_z_loss_coef > 0.0)
        eff_mut_w = can_mut or (record_train_counts and has_live_aux and (not return_aux) and _can_mutate_self_in_dynamo(True))
        z_loss: torch.Tensor | None = None
        counts: torch.Tensor | None = None
        presorted_route: dict[str, Any] | None = None

        mod_pkg, layers_mod = _resolve_walnut_pkg_and_layers_mod(self)
        r_mod = _import_cached_module(f"{mod_pkg}.routing")

        # Always run `self._router_logits(z_pre)` + `self._can_use_fused_router(logits)` so BF16 RMSNorm rounding,
        # `self.use_fused_router=False`, `capture_router_telemetry`, and CUDA vs CPU `aux_coef` normalization match
        # unpatched Walnut `VideoGroupedMoE` 100% identically (#1813 #2b, #1819 #3a)!
        z, logits = self._router_logits(z_pre)
        want_gluon_sort = bool(
            getattr(self, "use_gluon_fc2_combine_tma", False)
            or (getattr(self, "use_gluon_infer_resident", False) and is_infer)
        )
        want_fast_sort = bool(
            cfg.use_presorted_route
            and cfg.use_fast_experts
            and d_g <= 256
            and logits.is_cuda
            and not is_compiling
        )
        want_sort_w = bool(want_gluon_sort or want_fast_sort)

        if bool(cfg.use_fused_router) and self._can_use_fused_router(logits):
            frs_mod = _import_cached_module(f"{mod_pkg}.fused_router_sort")
            r_out = frs_mod.fused_grouped_topk_route(
                logits,
                self.top_k,
                bias=self.route_bias,
                norm_topk=self.norm_topk,
                aux_coef_base=self.aux_coef,
                recalibrate_aux=self.recalibrate_aux,
                with_stats=need_stats,
                compute_sort=want_sort_w,
            )
            flat_idx = r_out["flat_idx"]
            gate = r_out["gate"]
            aux = r_out["aux_loss"] if need_stats else logits.new_zeros(())
            if need_stats:
                counts = r_out["counts"]
            if self.router_z_loss_coef > 0.0 and not t_zero:
                lse_r = r_out["lse"].float()
                if getattr(self, "z_loss_centered", False):
                    lse_r = lse_r - math.log(float(max(n, 1)))
                lse_cnt = torch.ones_like(lse_r).sum()
                z_loss = float(self.router_z_loss_coef) * (lse_r.pow(2).sum() / lse_cnt.clamp_min(1.0))
                aux = aux + z_loss
            if want_sort_w:
                r_out["_gmoe_internal_fresh_sort"] = True
                _stamp_trusted_sorted_sig(r_out, n_pg=n)
                presorted_route = r_out
        else:
            flat_idx, gate, probs = r_mod.grouped_topk_route(
                logits, self.top_k, bias=self.route_bias, score=self.score, norm_topk=self.norm_topk,
            )
            aux = logits.new_zeros(())
            n_tok_w = torch.ones_like(logits[..., 0, 0]).sum()
            if need_stats:
                counts = r_mod.expert_counts(flat_idx, g * n).view(g, n)
                if self.aux_coef > 0.0 and not t_zero:
                    coef = self.aux_coef / math.sqrt(float(g)) if self.recalibrate_aux else self.aux_coef
                    p_mean_w = probs.float().sum(dim=0) / n_tok_w.clamp_min(1.0)
                    # Match Walnut `VideoGroupedMoE`: `fused_grouped_topk_route` normalizes `counts` by `T`
                    # (`n_tok_w`), whereas fallback `load_balance_aux_loss` normalizes by `counts.sum(dim=-1)` (#1901 #3d).
                    f_tot = (
                        n_tok_w.clamp_min(1.0)
                        if self._can_use_fused_router(logits)
                        else counts.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
                    )
                    f_norm = counts.float() / f_tot
                    aux_term = float(coef) * float(n) * (f_norm * p_mean_w).sum()
                    aux = aux + torch.where(n_tok_w > 0, aux_term.to(aux.dtype), aux.new_zeros(()))
            if self.router_z_loss_coef > 0.0 and not t_zero:
                lse_u = torch.logsumexp(logits.float() if logits.dtype != torch.float64 else logits, dim=-1)
                if getattr(self, "z_loss_centered", False):
                    lse_u = lse_u - math.log(float(max(n, 1)))
                lse_u_cnt = torch.ones_like(lse_u).sum()
                z_loss = float(self.router_z_loss_coef) * (lse_u.pow(2).sum() / lse_u_cnt.clamp_min(1.0))
                aux = aux + z_loss.to(aux.dtype)

        if (
            record_train_counts
            and getattr(self, "capture_router_telemetry", False)
            and not t_zero
            and eff_mut_w
            and (is_compiling or logits.numel() > 0)
        ):
            if not is_compiling:
                with _no_dispatch_modes(logits), torch.no_grad():
                    p_tel = F.softmax(logits.detach().float(), dim=-1)
                    self.last_pmax = p_tel.max(dim=-1).values.mean()
                    self.last_entropy = -(p_tel * p_tel.clamp(min=1e-12).log()).sum(dim=-1).mean() / max(
                        math.log(float(n)), 1e-6
                    )
            else:
                with torch.no_grad():
                    if logits.shape[0] > 0:
                        p_tel = F.softmax(logits.detach().float(), dim=-1)
                        self.last_pmax = p_tel.max(dim=-1).values.mean()
                        self.last_entropy = -(p_tel * p_tel.clamp(min=1e-12).log()).sum(dim=-1).mean() / max(
                            math.log(float(n)), 1e-6
                        )

        z_exp = z.view(t_sym * g, d_g)

        if record_train_counts and eff_mut_w:
            with _no_dispatch_modes(x2):
                self.last_counts = counts.detach() if counts is not None else None
            self._step_train_forward_ran = True

        gate_eff = gate * self.routed_scale if self.routed_scale != 1.0 else gate

        w1, w2 = self.experts.w1, self.experts.w2
        z_exp, w1_use, w2_use = _select_expert_weights(z_exp, w1, w2, cfg.use_bf16_shadows)

        fresh_w = bool(presorted_route is not None and presorted_route.pop("_gmoe_internal_fresh_sort", False))
        if cfg.use_fast_experts and d_g <= 256:
            if is_infer:
                yg = fast_expert_infer_fwd(
                    z_exp, flat_idx, gate_eff, w1_use, w2_use, act=act_name,
                    route=presorted_route, prefer_gluon_decode=cfg.prefer_gluon_decode,
                    _internal_fresh_route=fresh_w,
                )
            else:
                yg = fast_expert_ffn(
                    z_exp, flat_idx, gate_eff, w1_use, w2_use, act=act_name,
                    use_gluon_fc2=cfg.use_gluon_fc2, use_gluon_experts=cfg.use_gluon_experts,
                    presorted_route=presorted_route,
                    _internal_fresh_route=fresh_w,
                )
        else:
            if (
                getattr(self.experts, "use_gluon_infer_resident", False)
                and is_infer
                and z_exp.is_cuda
                and z_exp.dtype == torch.bfloat16
            ):
                g_mod = _import_cached_module(f"{mod_pkg}.gluon_tcgen05_moe")
                yg = g_mod.expert_resident_infer_fwd(
                    z_exp, flat_idx, gate_eff, w1_use, w2_use, act_id,
                    route=(presorted_route if want_gluon_sort else None),
                )
            elif (
                getattr(self.experts, "use_gluon_fc2_combine_tma", False)
                and z_exp.is_cuda
                and z_exp.dtype == torch.bfloat16
            ):
                g_mod = _import_cached_module(f"{mod_pkg}.gluon_tcgen05_moe")
                yg = g_mod.gluon_expert_ffn(
                    z_exp, flat_idx, gate_eff, w1_use, w2_use, act_id,
                    route=(presorted_route if want_gluon_sort else None),
                )
            else:
                eo_mod = _import_cached_module(f"{mod_pkg}.expert_ops")
                yg = eo_mod.expert_ffn(z_exp, flat_idx, gate_eff, w1_use, w2_use, act_id)

        y_routed = yg.view(t_sym, self.d_model)
        if can_hmerge and sh_act is not None:
            out_2d = fused_merge_shared_fc2(y_routed, sh_act, self.merge.weight, self.shared.fc2.weight)
        else:
            out_2d = self.merge(y_routed)
            if has_shared:
                if sh_out is not None:
                    out_2d = out_2d + sh_out
                elif sh_act is not None:
                    out_2d = out_2d + self.shared.fc2(sh_act)
        out = out_2d.view(orig_shape)

    get_acc = getattr(layers_mod, "get_active_gmoe_aux_accumulator", None) if layers_mod is not None else None
    target_acc = aux_z_loss if aux_z_loss is not None else (get_acc() if callable(get_acc) and eff_mut_w else None)
    if record_train_counts and target_acc is not None and has_live_aux:
        if hasattr(target_acc, "add"):
            target_acc.add(aux, z_loss=z_loss)
        else:
            target_acc.append(aux)

    if return_aux:
        if eff_mut_w:
            self.last_aux_loss = None
            self.last_z_loss = None
        elif is_compiling:
            c_hop_w = (
                counts.detach().to(torch.int64).contiguous()
                if counts is not None
                else torch.empty((0, 0), device=out.device, dtype=torch.int64)
            )
            _ = _hop_publish_state_op(
                aux.detach(),
                z_loss.detach() if z_loss is not None else aux.new_empty((0,)),
                z_loss is not None,
                c_hop_w,
                counts is not None,
                _get_or_alloc_video_slot(self),
                _KIND_WALNUT,
                record_train_counts,
                has_live_aux,
                True,
                _next_vcr_trace_nonce(),
            )
        return out, aux

    if eff_mut_w:
        if record_train_counts and has_live_aux and target_acc is None:
            self.last_aux_loss = aux
            self.last_z_loss = z_loss
        else:
            self.last_aux_loss = None
            self.last_z_loss = None
    elif is_compiling:
        c_hop_w = (
            counts.detach().to(torch.int64).contiguous()
            if counts is not None
            else torch.empty((0, 0), device=out.device, dtype=torch.int64)
        )
        _ = _hop_publish_state_op(
            aux.detach(),
            z_loss.detach() if z_loss is not None else aux.new_empty((0,)),
            z_loss is not None,
            c_hop_w,
            counts is not None,
            _get_or_alloc_video_slot(self),
            _KIND_WALNUT,
            record_train_counts,
            has_live_aux,
            False,
            _next_vcr_trace_nonce(),
        )
    return out


# =============================================================================
# 3. Multi-Level Nested Checkpoint Context & Compiled VideoGroupedMoE Runtime Ops
# =============================================================================

class _IdWeakMap:
    """``id(obj)``-keyed weak-reference map safe for unhashable ``nn.Module``s (``__hash__ = None``)."""

    def __init__(self) -> None:
        self._data: dict[int, tuple[weakref.ref[Any], Any]] = {}

    def get(self, key: Any, default: Any = None) -> Any:
        ent = self._data.get(id(key))
        if ent is None or ent[0]() is not key:
            return default
        return ent[1]

    def __setitem__(self, key: Any, val: Any) -> None:
        kid = id(key)

        def _cleanup(_r: Any, _kid: int = kid) -> None:
            cur = self._data.get(_kid)
            if cur is not None and cur[0] is _r:
                self._data.pop(_kid, None)

        self._data[kid] = (weakref.ref(key, _cleanup), val)

    def pop(self, key: Any, default: Any = None) -> Any:
        ent = self._data.get(id(key))
        if ent is None or ent[0]() is not key:
            return default
        self._data.pop(id(key), None)
        return ent[1]

    def clear(self) -> None:
        self._data.clear()

    def keys(self) -> list[Any]:
        out: list[Any] = []
        for r, _ in list(self._data.values()):
            obj = r()
            if obj is not None:
                out.append(obj)
        return out

    def items(self) -> list[tuple[Any, Any]]:
        out: list[tuple[Any, Any]] = []
        for r, val in list(self._data.values()):
            obj = r()
            if obj is not None:
                out.append((obj, val))
        return out


def _walk_modules_id(root: nn.Module) -> list[nn.Module]:
    """``id()``-visited depth-first module walker safe when ``__hash__ = None``."""
    out: list[nn.Module] = []
    seen: set[int] = set()

    def _rec(m: Any) -> None:
        if not isinstance(m, nn.Module) or id(m) in seen:
            return
        seen.add(id(m))
        out.append(m)
        mods = getattr(m, "_modules", None)
        if isinstance(mods, dict):
            for child in mods.values():
                if child is not None:
                    _rec(child)

    _rec(root)
    return out


_VIDEO_MOD_REG: dict[int, weakref.ref[nn.Module]] = _SHARED_GLOBAL_STATE["reg"]
_VIDEO_SLOT_BY_MOD: _IdWeakMap = _SHARED_GLOBAL_STATE.setdefault("slot_by_mod", _IdWeakMap())
_FREE_VIDEO_SLOTS: list[int] = _SHARED_GLOBAL_STATE.setdefault("free_slots", [])
_NEXT_VIDEO_SLOT_BOX: list[int] = _SHARED_GLOBAL_STATE["next_slot"]
_NEXT_FWD_TICKET_BOX: list[int] = _SHARED_GLOBAL_STATE.setdefault("next_fwd_ticket_v6", [1])
_LIVE_FWD_TICKETS: dict[int, None] = _SHARED_GLOBAL_STATE.setdefault("live_fwd_tickets_v6", {})
_NORM_STR_TO_ID = {"none": NORM_NONE, "global": NORM_GLOBAL, "per_group": NORM_PER_GROUP}
_NORM_ID_TO_STR = {NORM_NONE: "none", NORM_GLOBAL: "global", NORM_PER_GROUP: "per_group"}


def _mint_fwd_ticket() -> int:
    if _in_autograd_bwd_engine():
        return 0
    tk = int(_NEXT_FWD_TICKET_BOX[0])
    _NEXT_FWD_TICKET_BOX[0] = tk + 1
    if len(_LIVE_FWD_TICKETS) >= 16384:
        oldest = next(iter(_LIVE_FWD_TICKETS))
        _LIVE_FWD_TICKETS.pop(oldest, None)
    _LIVE_FWD_TICKETS[tk] = None
    return tk


def _consume_fwd_ticket(tk: int) -> bool:
    if tk <= 0 or _in_autograd_bwd_engine():
        _LIVE_FWD_TICKETS.pop(tk, None)
        return False
    return _LIVE_FWD_TICKETS.pop(tk, False) is None


def _prune_dead_video_mod_reg() -> None:
    for k, r in list(_VIDEO_MOD_REG.items()):
        if r() is None:
            _VIDEO_MOD_REG.pop(k, None)
            if k not in _FREE_VIDEO_SLOTS:
                _FREE_VIDEO_SLOTS.append(k)


@torch._dynamo.assume_constant_result
def _get_or_alloc_video_slot(mod: nn.Module | None) -> int:
    if mod is None:
        return 0
    _prune_dead_video_mod_reg()
    slot = _VIDEO_SLOT_BY_MOD.get(mod)
    if slot is None:
        if _FREE_VIDEO_SLOTS:
            slot = int(_FREE_VIDEO_SLOTS.pop())
        else:
            slot = int(_NEXT_VIDEO_SLOT_BOX[0])
            _NEXT_VIDEO_SLOT_BOX[0] = slot + 1
        _VIDEO_SLOT_BY_MOD[mod] = slot
    slot_i = int(slot)
    cur_ref = _VIDEO_MOD_REG.get(slot_i)
    if cur_ref is None or cur_ref() is not mod:
        def _cleanup_reg(_r: Any, _s: int = slot_i) -> None:
            if _VIDEO_MOD_REG.get(_s) is _r:
                _VIDEO_MOD_REG.pop(_s, None)
                _FREE_VIDEO_SLOTS.append(_s)

        _VIDEO_MOD_REG[slot_i] = weakref.ref(mod, _cleanup_reg)
    return slot_i


class _AotCkptToken:
    __slots__ = ("__weakref__",)


def _get_aot_ckpt_token(aot_ctx: Any) -> _AotCkptToken | None:
    if aot_ctx is None:
        return None
    tok = getattr(aot_ctx, "_gmoe_ckpt_tok", None)
    if isinstance(tok, _AotCkptToken):
        return tok
    try:
        tok = _AotCkptToken()
        setattr(aot_ctx, "_gmoe_ckpt_tok", tok)
        return tok
    except Exception:
        return None


def _scan_ckpt_stack() -> tuple[bool, list[tuple[bool, Any, tuple[int, int]]]]:
    """Scan Python stack for ALL active reentrant, non-reentrant, & AOT CompiledFunction checkpoint frames."""
    if _is_compiling():
        return False, []
    try:
        from torch.utils.checkpoint import CheckpointFunction, _CheckpointFrame
    except Exception:
        return False, []
    try:
        gtid = int(torch._C._current_graph_task_id())
    except Exception:
        gtid = -1
    fwd_code = CheckpointFunction.forward.__code__
    bwd_code = CheckpointFunction.backward.__code__
    in_reent_fwd = False
    entries: list[tuple[bool, Any, tuple[int, int]]] = []
    try:
        f = sys._getframe(2)
        for _ in range(128):
            if f is None:
                break
            code = f.f_code
            if code is fwd_code:
                in_reent_fwd = True
                ctx = f.f_locals.get("ctx")
                if ctx is not None:
                    entries.append((False, ctx, (gtid, id(f))))
            elif code is bwd_code:
                ctx = f.f_locals.get("ctx")
                if ctx is not None:
                    entries.append((True, ctx, (gtid, id(f))))
            elif code.co_name in ("forward", "backward") and "_aot_autograd" in code.co_filename:
                tok = _get_aot_ckpt_token(f.f_locals.get("ctx"))
                if tok is not None:
                    entries.append((code.co_name == "backward", tok, (gtid, id(f))))
            elif code.co_name == "unpack_hook":
                fr = f.f_locals.get("frame")
                if isinstance(fr, _CheckpointFrame):
                    entries.append((True, fr, (gtid, id(f))))
            elif code.co_name == "_checkpoint_impl":
                gen = f.f_locals.get("gen")
                gf = getattr(gen, "gi_frame", None)
                if gf is not None:
                    nf = gf.f_locals.get("new_frame")
                    if isinstance(nf, _CheckpointFrame):
                        entries.append((False, nf, (gtid, id(f))))
            f = f.f_back
    except Exception:
        return False, []
    return in_reent_fwd, entries


class _FallbackCkptCtxStore:
    """Self-contained per-checkpoint FIFO context store when upstream ``VideoGroupedMoE`` lacks ``_ckpt_ctx_cache``."""

    def __init__(self) -> None:
        self._store: _IdWeakMap = _IdWeakMap()

    def record(self, owner: Any, val: Any) -> None:
        if owner is None:
            return
        try:
            entry = self._store.get(owner)
            if entry is None:
                entry = [[], None, 0]
                self._store[owner] = entry
        except TypeError:
            return
        entry[0].append(val)

    def replay(self, owner: Any, pass_id: tuple[int, int]) -> Any | None:
        if owner is None:
            return None
        entry = self._store.get(owner)
        if entry is None or not entry[0]:
            return None
        vals, last_pid, cur = entry
        if last_pid != pass_id:
            last_pid = pass_id
            cur = 0
        out = vals[cur] if cur < len(vals) else vals[-1]
        entry[1] = last_pid
        entry[2] = cur + 1
        return out


_FALLBACK_CKPT_STORES: _IdWeakMap = _SHARED_GLOBAL_STATE.setdefault("fallback_ckpt_stores", _IdWeakMap())
_FAST_CKPT_STORES: _IdWeakMap = _SHARED_GLOBAL_STATE.setdefault("fast_ckpt_stores_v6", _IdWeakMap())


def _in_autograd_bwd_engine() -> bool:
    try:
        if int(torch._C._current_graph_task_id()) >= 0:
            return True
    except Exception:
        pass
    try:
        f = sys._getframe(1)
        for _ in range(48):
            if f is None:
                break
            cn = f.f_code.co_name
            if cn in ("backward", "_compiled_backward") and "_aot_autograd" in f.f_code.co_filename:
                return True
            f = f.f_back
    except Exception:
        pass
    return False


def _is_backward_recompute() -> bool:
    if _is_compiling():
        return False
    return _in_autograd_bwd_engine()


try:
    from torch.utils.checkpoint import CheckpointFunction as _InitCkptFn

    _CKPT_FWD_CODE = _InitCkptFn.forward.__code__
except Exception:
    _CKPT_FWD_CODE = None


def _is_true_infer(training: bool) -> bool:
    """True strictly for non-checkpoint inference (False during Pass 1 of ``checkpoint(..., use_reentrant=True)`` in ``.eval()`` mode, #1901 #3d)."""
    if training or torch.is_grad_enabled():
        return False
    if torch.is_inference_mode_enabled() or _is_compiling() or _CKPT_FWD_CODE is None:
        return True
    try:
        f = sys._getframe(2)
        for _ in range(16):
            if f is None:
                break
            if f.f_code is _CKPT_FWD_CODE:
                return False
            f = f.f_back
    except Exception:
        pass
    return True


def _should_accumulate_pending_counts(
    training: bool,
    x: torch.Tensor,
    *,
    grad_enabled_override: bool | None = None,
) -> bool:
    """Accumulate training counts strictly ONCE per forward (0x eval, 0x no_grad, 0x recompute, 1x ckpt)."""
    if not training or _is_compiling() or _is_fake_tensor(x):
        return False
    if _is_stream_capturing(x):
        return False
    if _is_backward_recompute():
        return False
    ge = bool(torch.is_grad_enabled()) if grad_enabled_override is None else bool(grad_enabled_override)
    if ge:
        return True
    in_reent, _ = _scan_ckpt_stack()
    return in_reent


def _build_valid_token_mask_local(
    vfm: torch.Tensor | None,
    *,
    B: int,
    T: int,
    N_frame: int,
    R: int,
    t_tot: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Expand ``[B, T]`` valid-frame mask to ``([t_tot] bool, [B, T] bool)`` (0 host syncs, #1714 #1)."""
    if vfm is None or t_tot <= 0 or N_frame <= 0:
        return None, None
    if vfm.ndim != 2 or tuple(vfm.shape) != (B, T):
        return None, None
    if B * (R + T * N_frame) != t_tot:
        return None, None
    vf = vfm.detach().to(device=device, dtype=torch.bool)
    sp_mask = vf.unsqueeze(-1).expand(B, T, N_frame).reshape(B, T * N_frame)
    if R > 0:
        pre_mask = vf[:, 0:1].expand(B, R)
        full_mask = torch.cat([pre_mask, sp_mask], dim=1)
    else:
        full_mask = sp_mask
    return full_mask.reshape(t_tot), vf


def _resolve_frame_geometry_dims(
    *,
    x_ndim: int,
    dim0: int,
    dim1: int,
    dim23: int,
    ctx_num_frames: int | None,
    ctx_num_prefix: int,
    num_frames: int | None,
    num_prefix: int | None,
) -> tuple[int, int, int, int]:
    """Exact rank-2 / rank-3 / rank-5 geometry resolver matching ``corrgdn2_moe_ffn._resolve_moe_frame_geometry``."""
    if x_ndim == 5:
        return int(dim0), int(dim1), int(dim23), 0
    if x_ndim == 3:
        B = int(dim0)
        L_tot = int(dim1)
        R = int(ctx_num_prefix) if num_prefix is None else int(num_prefix)
        T = ctx_num_frames if num_frames is None else int(num_frames)
        if T is None or T <= 0:
            return B, 1, L_tot, 0
        L_sp = L_tot - R
        if L_sp <= 0 or (L_sp % int(T)) != 0:
            raise ValueError(
                f"VideoGroupedMoE frame geometry mismatch: L_tot={L_tot}, num_prefix={R}, num_frames={T}"
            )
        return B, int(T), L_sp // int(T), R
    if x_ndim == 2:
        return 1, 1, int(dim0), 0
    raise ValueError(f"VideoGroupedMoE expects 2D, 3D, or 5D input, got {x_ndim}D")


def _restore_video_ckpt_ctx(mod: nn.Module, prev_ctx: tuple[Any, ...]) -> None:
    c_t, c_r, c_q, had_q, c_vfm, had_vfm = prev_ctx
    mod._ctx_num_frames = c_t  # type: ignore[attr-defined]
    mod._ctx_num_prefix = c_r  # type: ignore[attr-defined]
    if had_q:
        mod._ctx_prompt_cue = c_q  # type: ignore[attr-defined]
    elif "_ctx_prompt_cue" in mod.__dict__:
        del mod.__dict__["_ctx_prompt_cue"]
    if had_vfm:
        mod._ctx_valid_frame_mask = c_vfm  # type: ignore[attr-defined]
    elif "_ctx_valid_frame_mask" in mod.__dict__:
        del mod.__dict__["_ctx_valid_frame_mask"]


def _enter_video_ckpt_ctx(
    self: nn.Module,
    x: torch.Tensor,
    *,
    num_frames: int | None,
    num_prefix: int | None,
    fg_weights: torch.Tensor | None,
    caller_grad_enabled: bool | None = None,
) -> tuple[bool, tuple[Any, ...]]:
    """Enforce reentrant-ckpt guard and bind/replay ``(T, R, prompt_cue, valid_frame_mask)`` across nested ckpts.

    Clones detached ``prompt_cue`` & ``valid_frame_mask`` on record so in-place caller edits never corrupt replay (#1716 #3)!
    """
    in_reent_fwd, entries = _scan_ckpt_stack()
    eff_ge = bool(torch.is_grad_enabled()) if caller_grad_enabled is None else bool(caller_grad_enabled)
    if (
        self.training
        and (self.aux_coef > 0.0 or float(getattr(self, "router_zloss", 0.0)) > 0.0)
        and x.numel() > 0
        and (not eff_ge)
        and in_reent_fwd
    ):
        raise RuntimeError(
            "VideoGroupedMoE with aux_coef > 0 or router_zloss > 0 requires use_reentrant=False "
            "activation checkpointing (reentrant checkpoint runs forward under no_grad and drops aux/z-loss grads)."
        )

    had_q = "_ctx_prompt_cue" in self.__dict__
    had_vfm = "_ctx_valid_frame_mask" in self.__dict__
    prev_ctx = (
        getattr(self, "_ctx_num_frames", None),
        getattr(self, "_ctx_num_prefix", 0),
        getattr(self, "_ctx_prompt_cue", None),
        had_q,
        getattr(self, "_ctx_valid_frame_mask", None),
        had_vfm,
    )
    restored_ctx = False
    if entries:
        ckpt_cache = _FAST_CKPT_STORES.get(self)
        if ckpt_cache is None:
            ckpt_cache = _FallbackCkptCtxStore()
            _FAST_CKPT_STORES[self] = ckpt_cache
        any_rec = any(is_rec for is_rec, _, _ in entries)
        if any_rec:
            saved_ctx = None
            for is_rec, ck_owner, ck_pass in entries:
                if is_rec:
                    cand = ckpt_cache.replay(ck_owner, ck_pass)
                    if cand is not None:
                        saved_ctx = cand
                        break
            if saved_ctx is not None:
                c_t, c_r, c_q, c_vfm = saved_ctx
                self._ctx_num_frames = c_t  # type: ignore[attr-defined]
                self._ctx_num_prefix = c_r  # type: ignore[attr-defined]
                self._ctx_prompt_cue = c_q  # type: ignore[attr-defined]
                self._ctx_valid_frame_mask = c_vfm  # type: ignore[attr-defined]
                restored_ctx = True
                for is_rec, ck_owner, _ in entries:
                    if not is_rec:
                        ckpt_cache.record(ck_owner, saved_ctx)
        else:
            eff_t = getattr(self, "_ctx_num_frames", None) if num_frames is None else int(num_frames)
            eff_r = getattr(self, "_ctx_num_prefix", 0) if num_prefix is None else int(num_prefix)
            raw_q = fg_weights if fg_weights is not None else getattr(self, "_ctx_prompt_cue", None)
            raw_vfm = getattr(self, "_ctx_valid_frame_mask", None)
            with _no_dispatch_modes(x):
                eff_q = raw_q.detach().clone() if isinstance(raw_q, torch.Tensor) else None
                eff_vfm = raw_vfm.detach().to(torch.bool).clone() if isinstance(raw_vfm, torch.Tensor) else None
            snap = (eff_t, eff_r, eff_q, eff_vfm)
            for _is_rec, ck_owner, _ in entries:
                ckpt_cache.record(ck_owner, snap)
    return restored_ctx, prev_ctx


def _compute_masked_counts_and_fs_telemetry(
    rr: dict[str, Any],
    fidx: torch.Tensor,
    *,
    B: int,
    T: int,
    N_frame: int,
    R: int,
    t_tot: int,
    g: int,
    n: int,
    top_k: int,
    fs_m: int | None,
    vf: torch.Tensor | None,
    tok_valid: torch.Tensor | None,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Compute exact valid-frame-masked ``(counts, frame_counts, eligible_counts)`` (0 host syncs, #1714 #1)."""
    if tok_valid is not None and t_tot > 0:
        w_tok = tok_valid.to(torch.int64).view(t_tot, 1, 1).expand(t_tot, g, top_k).reshape(-1)
        idx_clamped = fidx.reshape(-1).to(torch.int64).clamp(0, max(g * n - 1, 0))
        counts_out = torch.zeros((g * n,), device=dev, dtype=torch.int64).scatter_add_(0, idx_clamped, w_tok).view(g, n)
    else:
        cnt_raw = rr["tok_counts"] if fs_m is not None else rr["counts"]
        counts_out = cnt_raw.detach().to(torch.int64).reshape(g, n).contiguous()

    if fs_m is None:
        return counts_out, None, None

    frame_counts = rr.get("frame_counts")
    active_experts = rr.get("active_experts")
    if frame_counts is None:
        return counts_out, None, None

    if vf is not None and t_tot > 0 and active_experts is not None and active_experts.numel() > 0:
        vf_i64 = vf.to(torch.int64)
        ae_bt = active_experts.reshape(B, T, g, int(fs_m)).to(torch.int64).clamp(0, max(n - 1, 0))
        goff_e = (torch.arange(g, device=dev, dtype=torch.int64) * n).view(1, 1, g, 1)
        w_a = vf_i64.view(B, T, 1, 1).expand_as(ae_bt).reshape(-1)
        fc = torch.zeros((g * n,), device=dev, dtype=torch.int64).scatter_add_(
            0, (ae_bt + goff_e).reshape(-1), w_a,
        ).view(g, n)
        elig = fc * int(N_frame)
        if R > 0:
            w_f0 = vf_i64[:, 0:1].view(B, 1, 1, 1).expand_as(ae_bt[:, 0:1]).reshape(-1)
            f0_cnt = torch.zeros((g * n,), device=dev, dtype=torch.int64).scatter_add_(
                0, (ae_bt[:, 0:1] + goff_e).reshape(-1), w_f0,
            ).view(g, n)
            elig = elig + f0_cnt * int(R)
    else:
        fc = frame_counts.detach().to(torch.int64)
        elig = fc * int(N_frame)
        if R > 0 and t_tot > 0 and active_experts is not None and active_experts.numel() > 0:
            ae_bt = active_experts.reshape(B, T, g, int(fs_m))[:, 0:1, :, :].to(torch.int64).clamp(0, max(n - 1, 0))
            goff_e = (torch.arange(g, device=dev, dtype=torch.int64) * n).view(1, 1, g, 1)
            f0_fl = (ae_bt + goff_e).reshape(-1)
            f0_cnt = torch.zeros((g * n,), device=dev, dtype=torch.int64).scatter_add_(
                0, f0_fl, torch.ones_like(f0_fl),
            ).view(g, n)
            elig = elig + f0_cnt * int(R)
    return counts_out, fc, elig


def _commit_video_telemetry(
    self: nn.Module,
    x_ref: torch.Tensor,
    rr: dict[str, Any],
    fidx: torch.Tensor,
    *,
    B: int,
    T: int,
    N_frame: int,
    R: int,
    t_tot: int,
    g: int,
    n: int,
    d_sub: int,
    top_k: int,
    fs_m: int | None,
    fg_weights: torch.Tensor | None,
    acc_pending: bool,
    vf: torch.Tensor | None = None,
    tok_valid: torch.Tensor | None = None,
    restored_ctx: bool = False,
) -> torch.Tensor:
    """Commit VideoGroupedMoE routing stats, subset-miss telemetry, and valid-masked pending counts."""
    with _no_dispatch_modes(x_ref), torch.no_grad():
        if t_tot > 0:
            self.last_zrms_groups = rr["z_out"].detach().float().view(t_tot, g, d_sub).pow(2).mean(dim=(0, 2)).sqrt()
        else:
            self.last_zrms_groups = x_ref.new_zeros((g,), dtype=torch.float32)
        pmax_t = rr.get("mean_pmax")
        ent_t = rr.get("router_entropy")
        self.last_mean_pmax = None if pmax_t is None else pmax_t.detach()
        self.last_router_entropy = None if ent_t is None else ent_t.detach()
        self.last_static_reuse_frac = None

        counts_out, fc, elig = _compute_masked_counts_and_fs_telemetry(
            rr, fidx, B=B, T=T, N_frame=N_frame, R=R, t_tot=t_tot,
            g=g, n=n, top_k=top_k, fs_m=fs_m, vf=vf, tok_valid=tok_valid, dev=x_ref.device,
        )
        if fc is not None and elig is not None and fs_m is not None:
            self.last_frame_counts = fc
            self.last_bg_frame_counts = None
            self.last_fg_frame_counts = None
            self.last_eligible_counts = elig
            miss_r = rr.get("subset_miss_rate")
            tok_miss = rr.get("token_subset_miss")
            churn = rr.get("subset_churn")
            self.last_subset_miss_rate = None if miss_r is None else miss_r.detach()
            self.last_token_subset_miss = None if tok_miss is None else tok_miss.detach()
            self.last_subset_churn = None if churn is None else churn.detach()
            prompt_cue = (
                getattr(self, "_ctx_prompt_cue", None)
                if restored_ctx
                else (fg_weights if fg_weights is not None else getattr(self, "_ctx_prompt_cue", None))
            )
            if prompt_cue is not None and tok_miss is not None and tuple(prompt_cue.shape) == (B, T, N_frame):
                q_f = prompt_cue.detach().to(device=x_ref.device, dtype=torch.float32).clamp(0.0, 1.0)
                fg_m = (q_f >= 0.5).float()
                bg_m = (q_f <= 0.05).float()
                fg_cnt = fg_m.sum()
                bg_cnt = bg_m.sum()
                nan_s = torch.full((), float("nan"), device=x_ref.device, dtype=torch.float32)
                tm_det = tok_miss.detach().reshape(B, T, N_frame)
                self.last_subset_miss_rate_fg = torch.where(fg_cnt > 0.0, (tm_det * fg_m).sum() / fg_cnt.clamp_min(1.0), nan_s)
                self.last_subset_miss_rate_bg = torch.where(bg_cnt > 0.0, (tm_det * bg_m).sum() / bg_cnt.clamp_min(1.0), nan_s)
            else:
                self.last_subset_miss_rate_fg = None
                self.last_subset_miss_rate_bg = None
            if acc_pending:
                self._pending_frame_counts = _accum_pending_counts_inplace(self._pending_frame_counts, fc)
                self._pending_eligible_counts = _accum_pending_counts_inplace(self._pending_eligible_counts, elig)
        else:
            self.last_frame_counts = None
            self.last_bg_frame_counts = None
            self.last_fg_frame_counts = None
            self.last_eligible_counts = None
            self.last_subset_miss_rate = None
            self.last_subset_miss_rate_fg = None
            self.last_subset_miss_rate_bg = None
            self.last_token_subset_miss = None
            self.last_subset_churn = None

        self.last_zero_frac = None
        self.last_token_zero_frac = None
        c_d = counts_out.detach().to(torch.int64).contiguous()
        if (not self.training) and (not _is_stream_capturing(x_ref)):
            self.last_counts = c_d.clone()
            self.last_real_counts = self.last_counts
        else:
            cbuf = getattr(self, "_gmoe_counts_buf", None)
            if (
                cbuf is None
                or cbuf.shape != c_d.shape
                or cbuf.device != c_d.device
                or cbuf.dtype != torch.int64
                or cbuf.is_inference()
            ):
                with torch.inference_mode(False), torch.no_grad():
                    cbuf = torch.empty_like(c_d)
                self._gmoe_counts_buf = cbuf  # type: ignore[attr-defined]
            cbuf.copy_(c_d)
            self.last_counts = cbuf
            self.last_real_counts = cbuf
            if acc_pending:
                self._pending_counts = _accum_pending_counts_inplace(self._pending_counts, c_d)
        return counts_out


def _grouped_logits_fdt(zg: torch.Tensor, rw: torch.Tensor, allow_tf32: bool | None) -> torch.Tensor:
    """Compute ``[T, G, N]`` logits outside autocast respecting ``allow_tf32``."""
    dev_type = zg.device.type
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        if dev_type == "cuda" and zg.dtype == torch.float32 and allow_tf32 is not None:
            prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
            try:
                return torch.einsum("tgd,gnd->tgn", zg, rw)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev
        return torch.einsum("tgd,gnd->tgn", zg, rw)


def _ensure_non_aliasing(out: torch.Tensor, inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Guarantee custom_op output never aliases any input storage (#1813 #1c)."""
    if not isinstance(out, torch.Tensor):
        return out
    out_ptr = out.untyped_storage().data_ptr()
    for inp in inputs:
        if isinstance(inp, torch.Tensor) and inp.device == out.device:
            if inp.untyped_storage().data_ptr() == out_ptr:
                return out.clone()
    return out


def _compute_masked_router_zg_and_inv_rms(
    z_pre: torch.Tensor,
    norm_w: torch.Tensor | None,
    tok_valid: torch.Tensor,
    *,
    scale: float,
    eps: float,
    norm_mode_id: int,
    g: int,
    d_sub: int,
    fdt: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact ``(zg_r, zc, inv_rms)`` matching ``corrgdn2_moe_ffn.VideoGroupedMoE._forward_impl`` (#1813 #1c).

    - ``NORM_GLOBAL`` / ``NORM_PER_GROUP``: promotes ``z_pre`` to ``fdt`` BEFORE ``rms_norm`` and ``* scale``.
    - ``NORM_NONE``: evaluates ``z_pre * scale`` in ``z_pre.dtype`` BEFORE promoting to ``fdt`` for ``einsum``.
    """
    t_tot, d = int(z_pre.shape[0]), int(z_pre.shape[1])
    dev = z_pre.device
    tv = tok_valid.to(device=dev, dtype=torch.bool).reshape(t_tot)
    w_f = tv.to(fdt)
    zp_raw = torch.where(tv.unsqueeze(-1), z_pre, torch.zeros((), device=dev, dtype=z_pre.dtype))
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        if norm_mode_id == NORM_NONE:
            inv_rms = torch.ones((t_tot,), device=dev, dtype=fdt)
            zc = zp_raw.to(fdt)
            z_scaled_raw = zp_raw * float(scale)
            zg_r = z_scaled_raw.to(fdt).view(t_tot, g, d_sub) * w_f.view(t_tot, 1, 1)
            return zg_r, zc, inv_rms
        zf_clean = zp_raw.to(fdt)
        if norm_mode_id == NORM_GLOBAL:
            inv_rms = torch.rsqrt(zf_clean.pow(2).mean(dim=-1) + float(eps))
            zc = zf_clean * inv_rms.unsqueeze(-1)
            z_norm = zc * norm_w.to(fdt).unsqueeze(0) if norm_w is not None else zc
        else:
            inv_rms = torch.rsqrt(zf_clean.view(t_tot, g, d_sub).pow(2).mean(dim=-1) + float(eps))
            zc_g = zf_clean.view(t_tot, g, d_sub) * inv_rms.unsqueeze(-1)
            zc = zc_g.reshape(t_tot, d)
            z_norm = zc * norm_w.to(fdt).unsqueeze(0) if norm_w is not None else zc
        zg_r = (z_norm * float(scale)).view(t_tot, g, d_sub) * w_f.view(t_tot, 1, 1)
        return zg_r, zc, inv_rms


def _compute_valid_masked_aux_and_zloss(
    z_pre: torch.Tensor,
    norm_w: torch.Tensor | None,
    router_w: torch.Tensor,
    counts_valid: torch.Tensor,
    tok_valid: torch.Tensor,
    *,
    scale: float,
    eps: float,
    norm_mode_id: int,
    aux_coef: float,
    zloss_coef: float,
    n_total: int,
    fdt: torch.dtype,
    allow_tf32: bool | None,
) -> torch.Tensor:
    """Differentiable valid-token-masked ``aux_loss + router_zloss`` matching ``VideoGroupedMoE._forward_impl``."""
    t_tot = int(z_pre.shape[0])
    g, n, d_sub = int(router_w.shape[0]), int(router_w.shape[1]), int(router_w.shape[2])
    dev = z_pre.device
    if t_tot == 0 or (aux_coef <= 0.0 and zloss_coef <= 0.0):
        return torch.zeros((), device=dev, dtype=fdt)
    w_f = tok_valid.to(device=dev, dtype=torch.bool).reshape(t_tot).to(fdt)
    n_valid = w_f.sum()
    denom_valid = n_valid.clamp_min(1.0)
    has_any = n_valid > 0.0
    zg_r, _zc, _ir = _compute_masked_router_zg_and_inv_rms(
        z_pre, norm_w, tok_valid,
        scale=float(scale), eps=float(eps), norm_mode_id=int(norm_mode_id),
        g=g, d_sub=d_sub, fdt=fdt,
    )
    logits = _grouped_logits_fdt(zg_r, router_w.to(fdt), allow_tf32)
    zero_s = torch.zeros((), device=dev, dtype=fdt)
    if aux_coef > 0.0:
        probs = torch.softmax(logits, dim=-1)
        f_all = counts_valid.to(fdt) / denom_valid
        p_all = (probs * w_f.view(t_tot, 1, 1)).sum(dim=0) / denom_valid
        aux_tot = torch.where(has_any, float(aux_coef) * float(n) * (f_all * p_all).sum(), zero_s)
    else:
        aux_tot = zero_s
    if zloss_coef > 0.0:
        lse_c = torch.logsumexp(logits, dim=-1) - math.log(float(max(int(n_total), 1)))
        z_mean = (lse_c.square() * w_f.unsqueeze(-1)).sum() / (n_valid * float(g)).clamp_min(1.0)
        aux_tot = aux_tot + torch.where(has_any, float(zloss_coef) * z_mean, zero_s)
    return aux_tot


@torch.library.custom_op("gmoe_fast::video_compiled_resolve_ctx", mutates_args=())
def _video_compiled_resolve_ctx_op(
    x_ref: torch.Tensor,
    ctx_q: torch.Tensor,
    has_ctx_q: bool,
    ctx_vfm: torch.Tensor,
    has_ctx_vfm: bool,
    fg_in: torch.Tensor,
    has_fg_in: bool,
    mod_id: int,
    x_ndim: int,
    dim0: int,
    dim1: int,
    dim23: int,
    has_ctx_t: bool,
    ctx_t: int,
    ctx_r: int,
    has_exp_t: bool,
    exp_t: int,
    has_exp_r: bool,
    exp_r: int,
    caller_grad_enabled: bool,
    trace_nonce: int,
    ingraph_mask: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Effectful (`ORDERED`) pre-proj runtime context resolver (#1900 #3).

    Saved (never recomputed!) by both eager SAC (`_CachingTorchDispatchMode`) and compiled HOP
    (`TagActivationCheckpoint` + `partitioners.force_save_effectful_ops`) so backward NEVER re-reads
    mutated live `mod._ctx_*`!
    """
    t_tot = int(x_ref.shape[0])
    dev = x_ref.device
    all_t_in = (x_ref, ctx_q, ctx_vfm, fg_in)
    mod_ref = _VIDEO_MOD_REG.get(int(mod_id))
    mod = mod_ref() if mod_ref is not None else None
    nf_arg = int(exp_t) if has_exp_t else None
    np_arg = int(exp_r) if has_exp_r else None
    fg_arg = fg_in if has_fg_in else None
    ig_m = int(ingraph_mask)

    eff_ctx_t: int | None = int(ctx_t) if has_ctx_t else None
    eff_ctx_r: int = int(ctx_r)
    eff_ctx_q: torch.Tensor | None = ctx_q if has_ctx_q else None
    eff_ctx_vfm: torch.Tensor | None = ctx_vfm if has_ctx_vfm else None
    restored_ck = False

    if mod is not None:
        had_orig_q = "_ctx_prompt_cue" in mod.__dict__
        had_orig_vfm = "_ctx_valid_frame_mask" in mod.__dict__
        orig_state = (
            getattr(mod, "_ctx_num_frames", None),
            getattr(mod, "_ctx_num_prefix", 0),
            getattr(mod, "_ctx_prompt_cue", None),
            had_orig_q,
            getattr(mod, "_ctx_valid_frame_mask", None),
            had_orig_vfm,
        )
        if ig_m & _CTX_BIT_FRAMES:
            mod._ctx_num_frames = eff_ctx_t  # type: ignore[attr-defined]
        if ig_m & _CTX_BIT_PREFIX:
            mod._ctx_num_prefix = eff_ctx_r  # type: ignore[attr-defined]
        if ig_m & _CTX_BIT_CUE:
            mod._ctx_prompt_cue = eff_ctx_q  # type: ignore[attr-defined]
        if ig_m & _CTX_BIT_VFM:
            mod._ctx_valid_frame_mask = eff_ctx_vfm  # type: ignore[attr-defined]
        prev_ck = orig_state
        try:
            restored_ck, prev_ck = _enter_video_ckpt_ctx(
                mod, x_ref, num_frames=nf_arg, num_prefix=np_arg, fg_weights=fg_arg,
                caller_grad_enabled=bool(caller_grad_enabled),
            )
            eff_ctx_t = getattr(mod, "_ctx_num_frames", None)
            eff_ctx_r = int(getattr(mod, "_ctx_num_prefix", 0) or 0)
            eff_ctx_q = getattr(mod, "_ctx_prompt_cue", None)
            eff_ctx_vfm = getattr(mod, "_ctx_valid_frame_mask", None)
        finally:
            if restored_ck:
                _restore_video_ckpt_ctx(mod, prev_ck)
            _restore_video_ckpt_ctx(mod, orig_state)

    B, T, N_frame, R = _resolve_frame_geometry_dims(
        x_ndim=int(x_ndim),
        dim0=int(dim0),
        dim1=int(dim1),
        dim23=int(dim23),
        ctx_num_frames=eff_ctx_t,
        ctx_num_prefix=eff_ctx_r,
        num_frames=(None if restored_ck else nf_arg),
        num_prefix=(None if restored_ck else np_arg),
    )
    tok_valid, vf = _build_valid_token_mask_local(
        eff_ctx_vfm, B=B, T=T, N_frame=N_frame, R=R, t_tot=t_tot, device=dev,
    )
    has_vfm_i = 1 if (tok_valid is not None and vf is not None) else 0
    if tok_valid is not None:
        tok_valid_out = tok_valid.contiguous().clone()
    else:
        tok_valid_out = torch.ones((t_tot,), device=dev, dtype=torch.bool)

    cue_use = eff_ctx_q if restored_ck else (fg_arg if fg_arg is not None else eff_ctx_q)
    has_cue_i = 0
    if isinstance(cue_use, torch.Tensor) and t_tot > 0 and N_frame > 0 and tuple(cue_use.shape) == (B, T, N_frame):
        has_cue_i = 1
        q_sp = cue_use.detach().to(device=dev, dtype=torch.float32).reshape(B, T * N_frame)
        if R > 0:
            q_pad = torch.zeros((B, R), device=dev, dtype=torch.float32)
            cue_tok = torch.cat([q_pad, q_sp], dim=1).reshape(t_tot).contiguous()
        else:
            cue_tok = q_sp.reshape(t_tot).contiguous().clone()
    else:
        cue_tok = torch.zeros((t_tot,), device=dev, dtype=torch.float32)

    tok_valid_out = _ensure_non_aliasing(tok_valid_out, all_t_in)
    cue_tok = _ensure_non_aliasing(cue_tok, all_t_in)
    fwd_tk = _mint_fwd_ticket() if (mod is not None and not _in_autograd_bwd_engine()) else 0
    ctx_geom = torch.tensor([B, T, N_frame, R, has_vfm_i, has_cue_i, fwd_tk], device="cpu", dtype=torch.int64)
    return tok_valid_out, cue_tok, ctx_geom


@_video_compiled_resolve_ctx_op.register_fake
def _(
    x_ref, ctx_q, has_ctx_q, ctx_vfm, has_ctx_vfm, fg_in, has_fg_in,
    mod_id, x_ndim, dim0, dim1, dim23, has_ctx_t, ctx_t, ctx_r,
    has_exp_t, exp_t, has_exp_r, exp_r, caller_grad_enabled, trace_nonce, ingraph_mask=0,
):
    t_tot = x_ref.shape[0]
    dev = x_ref.device
    return (
        torch.empty((t_tot,), device=dev, dtype=torch.bool),
        torch.empty((t_tot,), device=dev, dtype=torch.float32),
        torch.empty((7,), device="cpu", dtype=torch.int64),
    )


@torch.library.custom_op("gmoe_fast::hop_publish_state", mutates_args=())
def _hop_publish_state_op(
    aux_det: torch.Tensor,
    z_loss_det: torch.Tensor,
    has_zl: bool,
    counts_det: torch.Tensor,
    has_counts: bool,
    mod_id: int,
    kind_id: int,
    record_train: bool,
    has_live_aux: bool,
    return_aux: bool,
    trace_nonce: int,
) -> torch.Tensor:
    """Effectful (`ORDERED`) forward-only publisher for `fullgraph=True` HOP subtracers (#1901 #3d)."""
    if not _in_autograd_bwd_engine():
        mod_ref = _VIDEO_MOD_REG.get(int(mod_id))
        mod = mod_ref() if mod_ref is not None else None
        if mod is not None:
            k = int(kind_id)
            if k == _KIND_T128:
                mod._gmoe_fast_calls = getattr(mod, "_gmoe_fast_calls", 0) + 1  # type: ignore[attr-defined]
                mod.last_counts = counts_det.detach().clone() if has_counts else None  # type: ignore[attr-defined]
                mod.aux_loss = aux_det.detach().clone()  # type: ignore[attr-defined]
            elif k == _KIND_VIDEO:
                mod.aux_loss = aux_det.detach().clone()  # type: ignore[attr-defined]
            elif k == _KIND_WALNUT:
                mod._gmoe_fast_calls = getattr(mod, "_gmoe_fast_calls", 0) + 1  # type: ignore[attr-defined]
                if record_train:
                    mod.last_counts = counts_det.detach().clone() if has_counts else None  # type: ignore[attr-defined]
                    mod._step_train_forward_ran = True  # type: ignore[attr-defined]
                _, layers_mod = _resolve_walnut_pkg_and_layers_mod(mod)
                get_acc = getattr(layers_mod, "get_active_gmoe_aux_accumulator", None) if layers_mod is not None else None
                acc = get_acc() if callable(get_acc) else None
                zl_val = z_loss_det.detach().clone() if has_zl else None
                if record_train and acc is not None and has_live_aux:
                    if hasattr(acc, "add"):
                        acc.add(aux_det.detach().clone(), z_loss=zl_val)
                    else:
                        acc.append(aux_det.detach().clone())
                if return_aux:
                    mod.last_aux_loss = None  # type: ignore[attr-defined]
                    mod.last_z_loss = None  # type: ignore[attr-defined]
                elif record_train and has_live_aux and acc is None:
                    mod.last_aux_loss = aux_det.detach().clone()  # type: ignore[attr-defined]
                    mod.last_z_loss = zl_val  # type: ignore[attr-defined]
                else:
                    mod.last_aux_loss = None  # type: ignore[attr-defined]
                    mod.last_z_loss = None  # type: ignore[attr-defined]
    return torch.empty((0,), device=aux_det.device, dtype=aux_det.dtype)


@_hop_publish_state_op.register_fake
def _(
    aux_det, z_loss_det, has_zl, counts_det, has_counts,
    mod_id, kind_id, record_train, has_live_aux, return_aux, trace_nonce,
):
    return torch.empty((0,), device=aux_det.device, dtype=aux_det.dtype)


@torch.library.custom_op("gmoe_fast::video_compiled_mask_in", mutates_args=())
def _video_compiled_mask_in_op(
    flat: torch.Tensor,
    tok_valid: torch.Tensor,
) -> torch.Tensor:
    """Pure, recomputable invalid-frame NaN/Inf masker (`SAC_IGNORED_OPS`, contiguous FakeTensor stride #1901 #3a)."""
    t_tot = int(flat.shape[0])
    dev = flat.device
    if int(tok_valid.numel()) == t_tot:
        tv = tok_valid.to(device=dev, dtype=torch.bool).reshape(t_tot)
        flat_in = torch.where(
            tv.unsqueeze(-1), flat, torch.zeros((), device=dev, dtype=flat.dtype),
        ).contiguous()
    else:
        flat_in = flat.contiguous().clone()
    return _ensure_non_aliasing(flat_in, (flat, tok_valid))


@_video_compiled_mask_in_op.register_fake
def _(flat, tok_valid):
    return torch.empty_like(flat, memory_format=torch.contiguous_format)


def _vmi_setup_ctx(ctx, inputs, output):
    _flat, tok_valid = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(tok_valid)


def _vmi_bwd(ctx, dflat_in):
    if dflat_in is None:
        return None, None
    (tok_valid,) = ctx.saved_tensors
    if int(tok_valid.numel()) == int(dflat_in.shape[0]):
        tv = tok_valid.to(device=dflat_in.device, dtype=torch.bool).reshape(dflat_in.shape[0])
        dflat = torch.where(tv.unsqueeze(-1), dflat_in, torch.zeros_like(dflat_in))
    else:
        dflat = dflat_in
    return dflat, None


_video_compiled_mask_in_op.register_autograd(_vmi_bwd, setup_context=_vmi_setup_ctx)

try:
    from torch.utils.checkpoint import SAC_IGNORED_OPS as _SAC_IGNORED_OPS

    _SAC_IGNORED_OPS.add(torch.ops.gmoe_fast.video_compiled_mask_in.default)
except Exception:
    pass


def _vcr_work_fdt(
    z_pre: torch.Tensor,
    norm_w: torch.Tensor,
    has_nw: bool,
    router_w: torch.Tensor,
    tok_bias: torch.Tensor,
    has_tb: bool,
    frame_bias: torch.Tensor,
    has_fb: bool,
    fg_in: torch.Tensor,
    has_fg_in: bool,
    norm_mode_id: int,
    fs_m: int,
) -> torch.dtype:
    if z_pre.dtype == torch.float64 or router_w.dtype == torch.float64:
        return torch.float64
    if has_nw and norm_mode_id != NORM_NONE and norm_w.dtype == torch.float64:
        return torch.float64
    if has_tb and tok_bias.dtype == torch.float64:
        return torch.float64
    if fs_m > 0 and has_fb and frame_bias.dtype == torch.float64:
        return torch.float64
    if fs_m > 0 and has_fg_in and fg_in.dtype == torch.float64:
        return torch.float64
    return torch.float32


@torch.library.custom_op("gmoe_fast::video_compiled_router_fwd", mutates_args=())
def _video_compiled_router_fwd_op(
    z_pre: torch.Tensor,
    norm_w: torch.Tensor,
    has_nw: bool,
    router_w: torch.Tensor,
    tok_bias: torch.Tensor,
    has_tb: bool,
    frame_bias: torch.Tensor,
    has_fb: bool,
    fg_in: torch.Tensor,
    has_fg_in: bool,
    tok_valid_in: torch.Tensor,
    cue_tok_in: torch.Tensor,
    ctx_geom_in: torch.Tensor,
    mod_id: int,
    orig_b: int,
    orig_l: int,
    has_exp_t: bool,
    exp_t: int,
    has_exp_r: bool,
    exp_r: int,
    top_k: int,
    fs_m: int,
    fs_is_blend: bool,
    scale: float,
    eps: float,
    norm_mode_id: int,
    norm_topk: bool,
    aux_coef: float,
    zloss_coef: float,
    n_total: int,
    tf32_code: int,
    caller_grad_enabled: bool = True,
    trace_nonce: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Opaque runtime router + telemetry op for ``torch.compile(VideoGroupedMoE)`` (#1813 #1a/#1c, #1815 #1/#3)."""
    fdt = _vcr_work_fdt(
        z_pre, norm_w, bool(has_nw), router_w, tok_bias, bool(has_tb),
        frame_bias, bool(has_fb), fg_in, bool(has_fg_in), int(norm_mode_id), int(fs_m),
    )
    all_t_in = (z_pre, norm_w, router_w, tok_bias, frame_bias, fg_in, tok_valid_in, cue_tok_in, ctx_geom_in)
    mod_ref = _VIDEO_MOD_REG.get(int(mod_id))
    mod = mod_ref() if mod_ref is not None else None
    nf_arg = int(exp_t) if has_exp_t else None
    np_arg = int(exp_r) if has_exp_r else None
    fg_arg = fg_in if has_fg_in else None
    n_geom = int(ctx_geom_in.numel())
    has_pre_ctx = n_geom >= 6

    restored_ctx = False
    prev_ctx: tuple[Any, ...] = (None, 0, None, False, None, False)
    if (not has_pre_ctx) and mod is not None:
        restored_ctx, prev_ctx = _enter_video_ckpt_ctx(
            mod, z_pre, num_frames=nf_arg, num_prefix=np_arg, fg_weights=fg_arg,
            caller_grad_enabled=bool(caller_grad_enabled),
        )
    try:
        t_tot, d = int(z_pre.shape[0]), int(z_pre.shape[1])
        g, n, d_sub = int(router_w.shape[0]), int(router_w.shape[1]), int(router_w.shape[2])
        dev = z_pre.device

        tok_valid: torch.Tensor | None = None
        vf: torch.Tensor | None = None
        eff_fg: torch.Tensor | None = None
        is_train = bool(mod.training) if mod is not None else True
        should_commit_mod = mod is not None and not _in_autograd_bwd_engine()

        if has_pre_ctx:
            if ctx_geom_in.device.type == "cpu":
                g_cpu = ctx_geom_in.tolist()
            else:
                g_cpu = ctx_geom_in.detach().to("cpu", dtype=torch.int64).tolist()
            B, T, N_frame, R, has_vfm_i, has_cue_i = (int(x_) for x_ in g_cpu[:6])
            if n_geom >= 7 and mod is not None:
                should_commit_mod = _consume_fwd_ticket(int(g_cpu[6]))
            if has_vfm_i != 0 and t_tot > 0 and N_frame > 0 and B * (R + T * N_frame) == t_tot:
                tok_valid = tok_valid_in.detach().to(device=dev, dtype=torch.bool).reshape(t_tot)
                vf = tok_valid.view(B, R + T * N_frame)[:, R:].view(B, T, N_frame)[:, :, 0].contiguous()
            if has_cue_i != 0 and t_tot > 0 and N_frame > 0 and B * (R + T * N_frame) == t_tot:
                eff_fg = cue_tok_in.detach().to(device=dev, dtype=torch.float32).view(B, R + T * N_frame)[:, R:].reshape(B, T, N_frame).contiguous()
        else:
            if mod is not None:
                fake_3d = z_pre.new_empty((int(orig_b), int(orig_l), d))
                B, T, N_frame, R = mod._resolve_frame_geometry(
                    fake_3d,
                    None if restored_ctx else nf_arg,
                    None if restored_ctx else np_arg,
                )
                tok_valid, vf = _build_valid_token_mask_local(
                    getattr(mod, "_ctx_valid_frame_mask", None),
                    B=B, T=T, N_frame=N_frame, R=R, t_tot=t_tot, device=dev,
                )
            else:
                B = int(orig_b)
                T = int(exp_t) if has_exp_t else 1
                R = int(exp_r) if has_exp_r else 0
                N_frame = max((int(orig_l) - R) // max(T, 1), 0)
            if fs_m > 0 and fs_is_blend:
                cue_raw = (
                    getattr(mod, "_ctx_prompt_cue", None)
                    if (restored_ctx and mod is not None)
                    else (fg_arg if fg_arg is not None else (getattr(mod, "_ctx_prompt_cue", None) if mod is not None else None))
                )
                if cue_raw is not None and tuple(cue_raw.shape) == (B, T, N_frame):
                    eff_fg = cue_raw.to(device=dev)

        if not (fs_m > 0 and fs_is_blend):
            eff_fg = None

        allow_tf32 = None if tf32_code < 0 else bool(tf32_code)
        nm_str = _NORM_ID_TO_STR.get(int(norm_mode_id), "global")
        nw_opt = norm_w if has_nw else None
        tb_opt = tok_bias if has_tb else None
        fb_opt = frame_bias if has_fb else None

        with _cuda_dev_ctx(dev, z_pre), torch.no_grad():
            z_in = (
                torch.where(tok_valid.unsqueeze(-1), z_pre.detach(), torch.zeros((), device=dev, dtype=z_pre.dtype))
                if tok_valid is not None
                else z_pre.detach()
            )
            if fs_m > 0:
                if t_tot == 0 or B <= 0 or T <= 0 or N_frame <= 0:
                    fidx = torch.zeros((t_tot * g, int(top_k)), device=dev, dtype=torch.int32)
                    rr = {
                        "z_out": torch.zeros((t_tot, d), device=dev, dtype=z_pre.dtype),
                        "global_idx": fidx,
                        "gate": torch.zeros((t_tot * g, int(top_k)), device=dev, dtype=fdt),
                        "lse": torch.zeros((t_tot * g,), device=dev, dtype=fdt),
                        "aux_loss": torch.zeros((), device=dev, dtype=fdt),
                        "active_experts": torch.zeros((max(B, 0) * max(T, 0), g, int(fs_m)), device=dev, dtype=torch.int32),
                        "tok_counts": torch.zeros((g, n), device=dev, dtype=torch.int64),
                        "frame_counts": torch.zeros((g, n), device=dev, dtype=torch.int64),
                        "mean_pmax": torch.zeros((), device=dev, dtype=torch.float32),
                        "router_entropy": torch.zeros((), device=dev, dtype=torch.float32),
                        "subset_miss_rate": torch.zeros((), device=dev, dtype=torch.float32),
                        "subset_churn": torch.zeros((), device=dev, dtype=torch.float32),
                        "token_subset_miss": torch.empty((max(B, 0), max(T, 0), max(N_frame, 0)), device=dev, dtype=torch.float32),
                    }
                else:
                    rr = fused_rmsnorm_gmoe_fs_router(
                        z_in, router_w.detach(), int(fs_m), int(top_k),
                        num_frames=T, num_prefix=R, batch_size=B,
                        norm_w=(None if nw_opt is None else nw_opt.detach()),
                        norm_mode=nm_str,
                        tok_bias=(None if tb_opt is None else tb_opt.detach()),
                        frame_bias=(None if fb_opt is None else fb_opt.detach()),
                        scale=float(scale), eps=float(eps), norm_topk=bool(norm_topk),
                        aux_coef_base=float(aux_coef), recalibrate_aux=False,
                        compute_sort=False, fg_weights=eff_fg, allow_tf32=allow_tf32,
                    )
                    fidx = rr["global_idx"]
            else:
                rr = fused_rmsnorm_grouped_router(
                    z_in, router_w.detach(), int(top_k),
                    norm_w=(None if nw_opt is None else nw_opt.detach()),
                    route_bias=(None if tb_opt is None else tb_opt.detach()),
                    scale=float(scale), eps=float(eps), norm_mode=nm_str,
                    norm_topk=bool(norm_topk), aux_coef_base=float(aux_coef), recalibrate_aux=False,
                    with_stats=True, allow_tf32=allow_tf32, compute_sort=False, with_metrics=True,
                )
                fidx = rr["flat_idx"]

            z_out = _ensure_non_aliasing(rr["z_out"].contiguous(), all_t_in)
            gate = _ensure_non_aliasing(rr["gate"].to(fdt).contiguous(), all_t_in)
            lse_out = _ensure_non_aliasing(rr["lse"].to(fdt).reshape(t_tot * g).contiguous(), all_t_in)
            fidx_out = _ensure_non_aliasing(fidx.contiguous(), all_t_in)

            if mod is not None and should_commit_mod:
                mod._gmoe_fast_calls = getattr(mod, "_gmoe_fast_calls", 0) + 1  # type: ignore[attr-defined]
                acc_p = _should_accumulate_pending_counts(
                    is_train, z_pre, grad_enabled_override=bool(caller_grad_enabled),
                )
                counts_out = _commit_video_telemetry(
                    mod, z_pre, rr, fidx_out, B=B, T=T, N_frame=N_frame, R=R, t_tot=t_tot,
                    g=g, n=n, d_sub=d_sub, top_k=int(top_k), fs_m=(int(fs_m) if fs_m > 0 else None),
                    fg_weights=(eff_fg if eff_fg is not None else fg_arg), acc_pending=acc_p,
                    vf=vf, tok_valid=tok_valid, restored_ctx=restored_ctx,
                )
            else:
                counts_out, _, _ = _compute_masked_counts_and_fs_telemetry(
                    rr, fidx_out, B=B, T=T, N_frame=N_frame, R=R, t_tot=t_tot,
                    g=g, n=n, top_k=int(top_k), fs_m=(int(fs_m) if fs_m > 0 else None),
                    vf=vf, tok_valid=tok_valid, dev=dev,
                )
            counts_out = _ensure_non_aliasing(counts_out.contiguous(), all_t_in)

            use_aux = bool(is_train and aux_coef > 0.0 and t_tot > 0)
            use_zl = bool(is_train and zloss_coef > 0.0 and lse_out.numel() > 0 and t_tot > 0)
            if tok_valid is not None and (use_aux or use_zl):
                aux = _compute_valid_masked_aux_and_zloss(
                    z_pre.detach(), (None if nw_opt is None else nw_opt.detach()),
                    router_w.detach(), counts_out, tok_valid,
                    scale=float(scale), eps=float(eps), norm_mode_id=int(norm_mode_id),
                    aux_coef=(float(aux_coef) if use_aux else 0.0),
                    zloss_coef=(float(zloss_coef) if use_zl else 0.0),
                    n_total=int(n_total), fdt=fdt, allow_tf32=allow_tf32,
                )
            else:
                aux = rr["aux_loss"].to(fdt) if use_aux else torch.zeros((), device=dev, dtype=fdt)
                if use_zl:
                    lse_centered = lse_out - math.log(float(max(int(n_total), 1)))
                    denom_zl = float(max(int(lse_centered.numel()), 1))
                    aux = aux + float(zloss_coef) * (lse_centered.square().sum() / denom_zl)
            aux_tot = _ensure_non_aliasing(aux.to(fdt).reshape(()).contiguous(), all_t_in)

            s_aux = float(aux_coef) if use_aux else 0.0
            s_zl = float(zloss_coef) if use_zl else 0.0
            has_vfm_bwd_i = 1 if tok_valid is not None else 0
            loss_scales = torch.tensor([s_aux, s_zl, float(has_vfm_bwd_i)], device="cpu", dtype=fdt)
            bwd_geom = torch.tensor(
                [B, T, N_frame, R, has_vfm_bwd_i, 1 if eff_fg is not None else 0],
                device="cpu",
                dtype=torch.int64,
            )
            return z_out, fidx_out, gate, aux_tot, lse_out, counts_out, loss_scales, bwd_geom
    finally:
        if restored_ctx and mod is not None:
            _restore_video_ckpt_ctx(mod, prev_ctx)


@_video_compiled_router_fwd_op.register_fake
def _(
    z_pre, norm_w, has_nw, router_w, tok_bias, has_tb, frame_bias, has_fb, fg_in, has_fg_in,
    tok_valid_in, cue_tok_in, ctx_geom_in,
    mod_id, orig_b, orig_l, has_exp_t, exp_t, has_exp_r, exp_r,
    top_k, fs_m, fs_is_blend, scale, eps, norm_mode_id, norm_topk, aux_coef, zloss_coef, n_total, tf32_code,
    caller_grad_enabled=True, trace_nonce=0,
):
    t_tot, d = z_pre.shape[0], z_pre.shape[1]
    g, n = router_w.shape[0], router_w.shape[1]
    dev = z_pre.device
    fdt = _vcr_work_fdt(
        z_pre, norm_w, bool(has_nw), router_w, tok_bias, bool(has_tb),
        frame_bias, bool(has_fb), fg_in, bool(has_fg_in), int(norm_mode_id), int(fs_m),
    )
    return (
        torch.empty((t_tot, d), device=dev, dtype=z_pre.dtype),
        torch.empty((t_tot * g, top_k), device=dev, dtype=torch.int32),
        torch.empty((t_tot * g, top_k), device=dev, dtype=fdt),
        torch.empty((), device=dev, dtype=fdt),
        torch.empty((t_tot * g,), device=dev, dtype=fdt),
        torch.empty((g, n), device=dev, dtype=torch.int64),
        torch.empty((3,), device="cpu", dtype=fdt),
        torch.empty((6,), device="cpu", dtype=torch.int64),
    )


def _analytical_masked_router_bwd(
    dz_out: torch.Tensor,
    has_dz: bool,
    dgate: torch.Tensor,
    has_dg: bool,
    daux: torch.Tensor,
    has_daux: bool,
    z_pre: torch.Tensor,
    norm_w: torch.Tensor,
    has_nw: bool,
    router_w: torch.Tensor,
    fidx: torch.Tensor,
    gate: torch.Tensor,
    counts: torch.Tensor,
    loss_scales: torch.Tensor,
    tok_valid: torch.Tensor,
    *,
    scale: float,
    eps: float,
    norm_mode_id: int,
    norm_topk: bool,
    n_total: int,
    fdt: torch.dtype,
    eff_tf32: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-host-sync, NaN-safe analytical backward when ``valid_frame_mask`` is active (#1714 #1, #1813 #1c)."""
    t_tot, d = int(z_pre.shape[0]), int(z_pre.shape[1])
    g, n, d_sub = int(router_w.shape[0]), int(router_w.shape[1]), int(router_w.shape[2])
    k = int(fidx.shape[1])
    dev = z_pre.device

    tv = tok_valid.to(device=dev, dtype=torch.bool).reshape(t_tot)
    w_f = tv.to(fdt)
    n_valid = w_f.sum()
    denom_valid = n_valid.clamp_min(1.0)
    has_any = n_valid > 0.0

    zg, zc, inv_rms = _compute_masked_router_zg_and_inv_rms(
        z_pre, (norm_w if has_nw else None), tv,
        scale=float(scale), eps=float(eps), norm_mode_id=int(norm_mode_id),
        g=g, d_sub=d_sub, fdt=fdt,
    )

    dz_from_exp = (
        torch.where(tv.unsqueeze(-1), dz_out, torch.zeros((), device=dev, dtype=dz_out.dtype))
        if has_dz
        else torch.zeros((t_tot, d), device=dev, dtype=z_pre.dtype)
    )
    dzg_r: torch.Tensor | None = None
    dr_w = torch.zeros_like(router_w)

    if has_dg or has_daux:
        rw_f = router_w.to(fdt)
        logits = _grouped_logits_fdt(zg, rw_f, eff_tf32 if fdt == torch.float32 else None)  # [T, G, N]
        probs = torch.softmax(logits, dim=-1)
        dp = torch.zeros_like(probs)
        dlogits_extra = torch.zeros_like(logits)

        if has_dg:
            local_idx = (fidx.to(torch.int64).view(t_tot, g, k) - (torch.arange(g, device=dev, dtype=torch.int64) * n).view(1, g, 1)).clamp(0, max(n - 1, 0))
            dg_3d = torch.where(tv.view(t_tot, 1, 1), dgate.to(fdt).view(t_tot, g, k), torch.zeros((), device=dev, dtype=fdt))
            if norm_topk:
                p_sel = probs.gather(-1, local_idx)
                s_raw = p_sel.sum(dim=-1, keepdim=True)
                s_sel = s_raw.clamp_min(1e-20)
                g_3d = p_sel / s_sel
                s_active = (s_raw > 1e-20).to(fdt)
                dp_sel = (dg_3d - s_active * (dg_3d * g_3d).sum(dim=-1, keepdim=True)) / s_sel
            else:
                dp_sel = dg_3d
            dp.scatter_add_(-1, local_idx, dp_sel)

        if has_daux:
            da = daux.to(fdt).reshape(())
            if loss_scales.device.type == "cpu":
                s_aux = float(loss_scales[0].item())
                s_zl = float(loss_scales[1].item())
            else:
                s_aux = loss_scales[0].to(device=dev, dtype=fdt)  # type: ignore[assignment]
                s_zl = loss_scales[1].to(device=dev, dtype=fdt)  # type: ignore[assignment]
            f_all = counts.to(fdt) / denom_valid  # [G, N]
            dp_aux = torch.where(
                has_any,
                (da * s_aux * float(n) / denom_valid) * f_all.unsqueeze(0) * w_f.view(t_tot, 1, 1),
                torch.zeros_like(dp),
            )
            dp = dp + dp_aux

            lse_c = torch.logsumexp(logits, dim=-1) - math.log(float(max(int(n_total), 1)))  # [T, G]
            dlse_2d = torch.where(
                has_any,
                (da * s_zl * (2.0 / (n_valid * float(g)).clamp_min(1.0))) * lse_c * w_f.unsqueeze(-1),
                torch.zeros_like(lse_c),
            )
            dlogits_extra = dlse_2d.unsqueeze(-1) * probs

        dlogits = probs * (dp - (dp * probs).sum(dim=-1, keepdim=True)) + dlogits_extra
        dlogits = dlogits * w_f.view(t_tot, 1, 1)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            dzg_r = torch.einsum("tgn,gnd->tgd", dlogits, rw_f)
            dr_w = torch.einsum("tgn,tgd->gnd", dlogits, zg).to(router_w.dtype)

    if norm_mode_id == NORM_NONE:
        dnw = torch.zeros_like(norm_w) if has_nw else torch.empty((0,), device=dev, dtype=norm_w.dtype)
        dz_tot_dt = dz_from_exp.to(z_pre.dtype)
        if dzg_r is not None:
            dz_tot_dt = dz_tot_dt + dzg_r.reshape(t_tot, d).to(z_pre.dtype)
        dz_pre_none = torch.where(tv.unsqueeze(-1), dz_tot_dt * float(scale), torch.zeros_like(dz_tot_dt))
        return dz_pre_none.to(z_pre.dtype), dnw, dr_w

    dz_scaled = dz_from_exp.to(fdt)
    if dzg_r is not None:
        dz_scaled = dz_scaled + dzg_r.reshape(t_tot, d)

    dz_norm = dz_scaled * float(scale)
    if has_nw:
        dnw = (dz_norm * zc).sum(dim=0).to(norm_w.dtype)
        dzc = dz_norm * norm_w.to(fdt).unsqueeze(0)
    else:
        dnw = torch.empty((0,), device=dev, dtype=norm_w.dtype)
        dzc = dz_norm

    if norm_mode_id == NORM_GLOBAL:
        ir = inv_rms.unsqueeze(-1)
        c_dot = (dzc * zc).mean(dim=-1, keepdim=True)
        dz_pre = (dzc - zc * c_dot) * ir
    else:
        ir = inv_rms.unsqueeze(-1)
        dzc_g = dzc.view(t_tot, g, d_sub)
        zc_g = zc.view(t_tot, g, d_sub)
        c_dot = (dzc_g * zc_g).mean(dim=-1, keepdim=True)
        dz_pre = ((dzc_g - zc_g * c_dot) * ir).reshape(t_tot, d)

    dz_pre = torch.where(tv.unsqueeze(-1), dz_pre, torch.zeros_like(dz_pre))
    return dz_pre.to(z_pre.dtype), dnw, dr_w


@torch.library.custom_op("gmoe_fast::video_compiled_router_bwd", mutates_args=())
def _video_compiled_router_bwd_op(
    dz_out: torch.Tensor,
    has_dz: bool,
    dgate: torch.Tensor,
    has_dg: bool,
    daux: torch.Tensor,
    has_daux: bool,
    z_pre: torch.Tensor,
    norm_w: torch.Tensor,
    has_nw: bool,
    router_w: torch.Tensor,
    fidx: torch.Tensor,
    gate: torch.Tensor,
    lse: torch.Tensor,
    counts: torch.Tensor,
    loss_scales: torch.Tensor,
    tok_valid: torch.Tensor,
    bwd_geom: torch.Tensor,
    scale: float,
    eps: float,
    norm_mode_id: int,
    norm_topk: bool,
    aux_coef: float,
    zloss_coef: float,
    n_total: int,
    tf32_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-host-sync Triton / analytical backward for ``video_compiled_router_fwd`` (#1813 #1a, #1815 #3)."""
    t_tot, d = int(z_pre.shape[0]), int(z_pre.shape[1])
    g, n, d_sub = int(router_w.shape[0]), int(router_w.shape[1]), int(router_w.shape[2])
    dev = z_pre.device
    if t_tot == 0 or not (has_dz or has_dg or has_daux):
        dnw0 = torch.zeros_like(norm_w) if has_nw else torch.empty((0,), device=dev, dtype=norm_w.dtype)
        return torch.zeros_like(z_pre), dnw0, torch.zeros_like(router_w)

    fdt = (
        torch.float64
        if (
            z_pre.dtype == torch.float64
            or router_w.dtype == torch.float64
            or (has_nw and norm_mode_id != NORM_NONE and norm_w.dtype == torch.float64)
            or gate.dtype == torch.float64
        )
        else torch.float32
    )
    eff_tf32 = (
        (bool(torch.backends.cuda.matmul.allow_tf32) if tf32_code < 0 else bool(tf32_code))
        if fdt == torch.float32
        else False
    )

    if int(bwd_geom.numel()) >= 5 and bwd_geom.device.type == "cpu":
        has_vfm_active = (int(bwd_geom[4].item()) != 0) and (int(tok_valid.numel()) == t_tot)
    else:
        has_vfm_active = int(tok_valid.numel()) == t_tot

    with _cuda_dev_ctx(dev, z_pre):
        if has_vfm_active:
            dz_p, dn_w, dr_w = _analytical_masked_router_bwd(
                dz_out, bool(has_dz), dgate, bool(has_dg), daux, bool(has_daux and (aux_coef > 0.0 or zloss_coef > 0.0)),
                z_pre, norm_w, bool(has_nw), router_w, fidx, gate, counts, loss_scales, tok_valid,
                scale=float(scale), eps=float(eps), norm_mode_id=int(norm_mode_id), norm_topk=bool(norm_topk),
                n_total=int(n_total), fdt=fdt, eff_tf32=eff_tf32,
            )
            return dz_p.contiguous(), dn_w.contiguous(), dr_w.contiguous()

        zf_clean = z_pre.to(fdt)
        if norm_mode_id == NORM_GLOBAL:
            inv_rms = torch.rsqrt(zf_clean.pow(2).mean(dim=-1) + float(eps))
        elif norm_mode_id == NORM_PER_GROUP:
            inv_rms = torch.rsqrt(zf_clean.view(t_tot, g, d_sub).pow(2).mean(dim=-1) + float(eps))
        else:
            inv_rms = torch.ones((t_tot,), device=dev, dtype=fdt)

        has_dpmean = bool(has_daux and aux_coef > 0.0)
        if has_dpmean:
            da_2d = daux.to(fdt).reshape(1, 1)
            s_aux_v = float(loss_scales[0].item()) if loss_scales.device.type == "cpu" else loss_scales[0:1].to(device=dev, dtype=fdt).view(1, 1)
            d_pmean = ((da_2d * s_aux_v * (float(n) / float(t_tot))) * counts.to(fdt)).contiguous()
        else:
            d_pmean = torch.empty((0, 0), device=dev, dtype=fdt)

        has_dlse = bool(has_daux and zloss_coef > 0.0)
        if has_dlse:
            da_1d = daux.to(fdt).reshape(1)
            s_zl_v = float(loss_scales[1].item()) if loss_scales.device.type == "cpu" else loss_scales[1:2].to(device=dev, dtype=fdt).view(1)
            lse_c = lse.to(fdt) - math.log(float(max(int(n_total), 1)))
            dlse = ((da_1d * s_zl_v * (2.0 / float(t_tot * g))) * lse_c).contiguous()
        else:
            dlse = torch.empty((0,), device=dev, dtype=fdt)

        dz_p, dn_w, dr_w = _fused_rmsnorm_grouped_router_bwd_op(
            dz_out, bool(has_dz),
            dgate, bool(has_dg),
            dlse, has_dlse,
            d_pmean, has_dpmean,
            z_pre, inv_rms.contiguous(), norm_w, bool(has_nw), router_w, fidx, gate,
            float(scale), int(norm_mode_id), bool(norm_topk), eff_tf32,
        )
        return dz_p.contiguous(), dn_w.contiguous(), dr_w.contiguous()


@_video_compiled_router_bwd_op.register_fake
def _(
    dz_out, has_dz, dgate, has_dg, daux, has_daux,
    z_pre, norm_w, has_nw, router_w, fidx, gate, lse, counts, loss_scales, tok_valid, bwd_geom,
    scale, eps, norm_mode_id, norm_topk, aux_coef, zloss_coef, n_total, tf32_code,
):
    dnw = torch.empty_like(norm_w) if has_nw else torch.empty((0,), device=z_pre.device, dtype=norm_w.dtype)
    return torch.empty_like(z_pre), dnw, torch.empty_like(router_w)


def _vcr_setup_ctx(ctx, inputs, output):
    (
        z_pre, norm_w, has_nw, router_w, _tok_bias, _has_tb, _frame_bias, _has_fb, _fg_in, _has_fg,
        tok_valid_in, _cue_tok_in, _ctx_geom_in,
        _mod_id, _ob, _ol, _het, _et, _her, _er,
        _top_k, _fs_m, _fs_bl, scale, eps, norm_mode_id, norm_topk, aux_coef, zloss_coef, n_total, tf32_code,
        _caller_ge, _nonce,
    ) = inputs
    _z_out, fidx, gate, _aux_tot, lse, counts, loss_scales, bwd_geom = output
    ctx.mark_non_differentiable(fidx, lse, counts, loss_scales, bwd_geom)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(z_pre, norm_w, router_w, fidx, gate, lse, counts, loss_scales, tok_valid_in, bwd_geom)
    ctx.meta = (
        bool(has_nw), float(scale), float(eps), int(norm_mode_id), bool(norm_topk),
        float(aux_coef), float(zloss_coef), int(n_total), int(tf32_code),
    )


def _vcr_bwd(ctx, dz_out, _dfidx, dgate, daux, _dlse, _dcounts, _dls, _dbgeom):
    z_pre, norm_w, router_w, fidx, gate, lse, counts, loss_scales, tok_valid_in, bwd_geom = ctx.saved_tensors
    has_nw, scale, eps, norm_mode_id, norm_topk, aux_coef, zloss_coef, n_total, tf32_code = ctx.meta
    has_dz = dz_out is not None
    has_dg = dgate is not None
    has_da = daux is not None and (aux_coef > 0.0 or zloss_coef > 0.0)
    if not (has_dz or has_dg or has_da):
        return (None,) * 33
    empty_z = z_pre.new_empty((0, z_pre.shape[1]))
    empty_g = gate.new_empty((0, gate.shape[1]))
    empty_a = gate.new_empty((0,))
    dz_p, dn_w, dr_w = _video_compiled_router_bwd_op(
        dz_out if has_dz else empty_z, has_dz,
        dgate if has_dg else empty_g, has_dg,
        daux if has_da else empty_a, has_da,
        z_pre, norm_w, has_nw, router_w, fidx, gate, lse, counts, loss_scales, tok_valid_in, bwd_geom,
        scale, eps, norm_mode_id, norm_topk, aux_coef, zloss_coef, n_total, tf32_code,
    )
    return (
        dz_p,
        dn_w if has_nw else None,
        None,
        dr_w,
    ) + (None,) * 29


_video_compiled_router_fwd_op.register_autograd(_vcr_bwd, setup_context=_vcr_setup_ctx)

# Mark compiled VideoGroupedMoE custom ops side-effectful so FX / AOT / Inductor DCE NEVER drops
# unused-output `vm(z)` calls (preserving `last_counts` / `_pending_counts`) while staying 100% compatible
# with eager SAC `_CachingTorchDispatchMode` and `torch.compile(checkpoint(vm), fullgraph=True)` (#1813 #1c)!
try:
    _SIDE_EFF_FNS = torch.fx.node._side_effectful_functions
    _SIDE_EFF_FNS.add(torch.ops.gmoe_fast.video_compiled_resolve_ctx)
    _SIDE_EFF_FNS.add(torch.ops.gmoe_fast.video_compiled_resolve_ctx.default)
    _SIDE_EFF_FNS.add(torch.ops.gmoe_fast.video_compiled_mask_in)
    _SIDE_EFF_FNS.add(torch.ops.gmoe_fast.video_compiled_mask_in.default)
    _SIDE_EFF_FNS.add(torch.ops.gmoe_fast.hop_publish_state)
    _SIDE_EFF_FNS.add(torch.ops.gmoe_fast.hop_publish_state.default)
    _SIDE_EFF_FNS.add(torch.ops.gmoe_fast.video_compiled_router_fwd)
    _SIDE_EFF_FNS.add(torch.ops.gmoe_fast.video_compiled_router_fwd.default)
except Exception:
    pass

_VCR_AC_LIB = torch.library.Library("gmoe_fast", "IMPL")


def _make_vcr_ac(dev_type: str):
    def _ac_f32(t: torch.Tensor) -> torch.Tensor:
        return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t

    def _r(
        x_ref, ctx_q, has_ctx_q, ctx_vfm, has_ctx_vfm, fg_in, has_fg_in,
        mod_id, x_ndim, dim0, dim1, dim23, has_ctx_t, ctx_t, ctx_r,
        has_exp_t, exp_t, has_exp_r, exp_r, caller_grad_enabled, trace_nonce, ingraph_mask=0,
    ):
        with torch.amp.autocast(dev_type, enabled=False):
            return _video_compiled_resolve_ctx_op(
                x_ref, ctx_q, has_ctx_q, ctx_vfm, has_ctx_vfm, fg_in, has_fg_in,
                mod_id, x_ndim, dim0, dim1, dim23, has_ctx_t, ctx_t, ctx_r,
                has_exp_t, exp_t, has_exp_r, exp_r, caller_grad_enabled, trace_nonce, ingraph_mask,
            )

    def _p(
        aux_det, z_loss_det, has_zl, counts_det, has_counts,
        mod_id, kind_id, record_train, has_live_aux, return_aux, trace_nonce,
    ):
        with torch.amp.autocast(dev_type, enabled=False):
            return _hop_publish_state_op(
                _ac_f32(aux_det), _ac_f32(z_loss_det) if has_zl else z_loss_det, has_zl,
                counts_det, has_counts, mod_id, kind_id, record_train, has_live_aux, return_aux, trace_nonce,
            )

    def _m(flat, tok_valid):
        with torch.amp.autocast(dev_type, enabled=False):
            return _video_compiled_mask_in_op(flat, tok_valid)

    def _f(
        z_pre, norm_w, has_nw, router_w, tok_bias, has_tb, frame_bias, has_fb, fg_in, has_fg_in,
        tok_valid_in, cue_tok_in, ctx_geom_in,
        mod_id, orig_b, orig_l, has_exp_t, exp_t, has_exp_r, exp_r,
        top_k, fs_m, fs_is_blend, scale, eps, norm_mode_id, norm_topk, aux_coef, zloss_coef, n_total, tf32_code,
        caller_grad_enabled=True, trace_nonce=0,
    ):
        with torch.amp.autocast(dev_type, enabled=False):
            return _video_compiled_router_fwd_op(
                z_pre, _ac_f32(norm_w) if has_nw else norm_w, has_nw,
                _ac_f32(router_w), _ac_f32(tok_bias) if has_tb else tok_bias, has_tb,
                _ac_f32(frame_bias) if has_fb else frame_bias, has_fb,
                fg_in, has_fg_in, tok_valid_in, cue_tok_in, ctx_geom_in,
                mod_id, orig_b, orig_l, has_exp_t, exp_t, has_exp_r, exp_r,
                top_k, fs_m, fs_is_blend, scale, eps, norm_mode_id, norm_topk, aux_coef, zloss_coef, n_total, tf32_code,
                caller_grad_enabled, trace_nonce,
            )

    def _b(
        dz_out, has_dz, dgate, has_dg, daux, has_daux,
        z_pre, norm_w, has_nw, router_w, fidx, gate, lse, counts, loss_scales, tok_valid, bwd_geom,
        scale, eps, norm_mode_id, norm_topk, aux_coef, zloss_coef, n_total, tf32_code,
    ):
        with torch.amp.autocast(dev_type, enabled=False):
            return _video_compiled_router_bwd_op(
                dz_out, has_dz, _ac_f32(dgate) if has_dg else dgate, has_dg,
                _ac_f32(daux) if has_daux else daux, has_daux,
                z_pre, _ac_f32(norm_w) if has_nw else norm_w, has_nw,
                _ac_f32(router_w), fidx, _ac_f32(gate), _ac_f32(lse), counts, _ac_f32(loss_scales), tok_valid, bwd_geom,
                scale, eps, norm_mode_id, norm_topk, aux_coef, zloss_coef, n_total, tf32_code,
            )

    return _r, _p, _m, _f, _b


for _vd, _vk in (("cuda", "AutocastCUDA"), ("cpu", "AutocastCPU")):
    _vr_ac, _vp_ac, _vm_ac, _vf_ac, _vb_ac = _make_vcr_ac(_vd)
    _VCR_AC_LIB.impl("video_compiled_resolve_ctx", _vr_ac, _vk)
    _VCR_AC_LIB.impl("hop_publish_state", _vp_ac, _vk)
    _VCR_AC_LIB.impl("video_compiled_mask_in", _vm_ac, _vk)
    _VCR_AC_LIB.impl("video_compiled_router_fwd", _vf_ac, _vk)
    _VCR_AC_LIB.impl("video_compiled_router_bwd", _vb_ac, _vk)


def _delegate_video_orig(
    self: nn.Module,
    x: torch.Tensor,
    orig_fwd: Any,
    *,
    num_frames: int | None,
    num_prefix: int | None,
    fg_weights: torch.Tensor | None,
    suppress_inner_ckpt: bool = False,
    restored_ctx: bool = False,
) -> torch.Tensor:
    target_fwd = orig_fwd if orig_fwd is not None else type(self).forward
    sig = inspect.signature(target_fwd)
    eff_nf = None if restored_ctx else num_frames
    eff_np = None if restored_ctx else num_prefix
    eff_fg = getattr(self, "_ctx_prompt_cue", None) if restored_ctx else fg_weights
    prev_cue = getattr(self, "_ctx_prompt_cue", None)
    injected_cue = False
    if (
        (not restored_ctx)
        and fg_weights is not None
        and "fg_weights" not in sig.parameters
        and hasattr(self, "_ctx_prompt_cue")
    ):
        self._ctx_prompt_cue = fg_weights.detach()  # type: ignore[attr-defined]
        injected_cue = True
    had_blk = "_in_blk_ckpt_ctx" in self.__dict__
    prev_blk = int(getattr(self, "_in_blk_ckpt_ctx", 0))
    if suppress_inner_ckpt:
        self._in_blk_ckpt_ctx = prev_blk + 1  # type: ignore[attr-defined]
    try:
        if orig_fwd is not None:
            if "fg_weights" in sig.parameters:
                return orig_fwd(x, num_frames=eff_nf, num_prefix=eff_np, fg_weights=eff_fg)
            return orig_fwd(x, num_frames=eff_nf, num_prefix=eff_np)
        if "fg_weights" in sig.parameters:
            return target_fwd(self, x, num_frames=eff_nf, num_prefix=eff_np, fg_weights=eff_fg)
        return target_fwd(self, x, num_frames=eff_nf, num_prefix=eff_np)
    finally:
        if suppress_inner_ckpt:
            if had_blk:
                self._in_blk_ckpt_ctx = prev_blk  # type: ignore[attr-defined]
            elif "_in_blk_ckpt_ctx" in self.__dict__:
                del self.__dict__["_in_blk_ckpt_ctx"]
        if injected_cue:
            self._ctx_prompt_cue = prev_cue  # type: ignore[attr-defined]


def _run_fast_video_gmoe_forward(
    self: nn.Module,
    x: torch.Tensor,
    cfg: FastGMoEConfig,
    stream_helper: SharedStreamOverlap,
    orig_fwd: Any = None,
    *,
    num_frames: int | None = None,
    num_prefix: int | None = None,
    fg_weights: torch.Tensor | None = None,
    video_slot: int = 0,
) -> torch.Tensor:
    """Accelerated drop-in forward for ``gb300_frontier_archs.moe_video.corrgdn2_moe_ffn.VideoGroupedMoE``."""
    with _cuda_dev_ctx(x.device, x):
        return _run_fast_video_gmoe_forward_inner(
            self, x, cfg, stream_helper, orig_fwd,
            num_frames=num_frames, num_prefix=num_prefix, fg_weights=fg_weights, video_slot=video_slot,
        )


def _run_fast_video_gmoe_forward_inner(
    self: nn.Module,
    x: torch.Tensor,
    cfg: FastGMoEConfig,
    stream_helper: SharedStreamOverlap,
    orig_fwd: Any = None,
    *,
    num_frames: int | None = None,
    num_prefix: int | None = None,
    fg_weights: torch.Tensor | None = None,
    video_slot: int = 0,
) -> torch.Tensor:
    is_compiling_v = _is_compiling()
    can_mut = _can_mutate_self_in_dynamo()
    rz_coef_v = float(getattr(self, "router_zloss", 0.0))
    has_live_aux_v = bool(self.training and torch.is_grad_enabled() and (self.aux_coef > 0.0 or rz_coef_v > 0.0))
    eff_mut_v = can_mut or (has_live_aux_v and _can_mutate_self_in_dynamo(True))
    eff_slot = int(video_slot) if int(video_slot) > 0 else _get_or_alloc_video_slot(self)

    restored_ctx = False
    prev_ctx: tuple[Any, ...] = (None, 0, None, False, None, False)
    if not is_compiling_v:
        restored_ctx, prev_ctx = _enter_video_ckpt_ctx(
            self, x, num_frames=num_frames, num_prefix=num_prefix, fg_weights=fg_weights,
        )

    try:
        fs_m = getattr(self, "frame_subset_m", None)
        fs_sel = getattr(self, "fs_selector", "mean") or "mean"
        if (
            (getattr(self, "n_zero", 0) or 0) > 0
            or (getattr(self, "fg_slots", 0) or 0) > 0
            or (fs_m is not None and fs_sel not in ("mean", "prompt_blend"))
            or getattr(self, "score", "softmax") != "softmax"
            or not cfg.use_fused_router
            or _any_child_has_hooks_or_override(self)
            or (
                (not self.training)
                and ((getattr(self, "sticky_subset_k", 1) or 1) > 1 or (getattr(self, "eval_static_patch_tau", 0.0) or 0.0) > 0.0)
            )
        ):
            return _delegate_video_orig(
                self, x, orig_fwd,
                num_frames=num_frames, num_prefix=num_prefix, fg_weights=fg_weights,
                suppress_inner_ckpt=(not is_compiling_v),
                restored_ctx=restored_ctx,
            )

        if x.ndim not in (2, 3, 5):
            raise ValueError(f"VideoGroupedMoE expects 2D, 3D, or 5D input, got shape {tuple(x.shape)}")

        orig_shape = x.shape
        g = int(self.groups)
        n = int(self.n_real)
        d_sub = int(self.d_sub)
        has_shared = self.shared is not None
        flat_raw = x.reshape(-1, self.d_model)
        t_sym = flat_raw.shape[0]

        tok_valid_eager: torch.Tensor | None = None
        vf_eager: torch.Tensor | None = None
        tok_valid_c: torch.Tensor | None = None
        cue_tok_c: torch.Tensor | None = None
        ctx_geom_c: torch.Tensor | None = None
        trace_nonce = 0

        if is_compiling_v:
            trace_nonce = _next_vcr_trace_nonce()
            ingraph_mask = _get_ingraph_mutated_ctx_mask(self)
            if ingraph_mask & _CTX_BIT_FRAMES:
                tr_ctx_t = getattr(self, "_ctx_num_frames", None)
                has_ctx_t = tr_ctx_t is not None
                val_ctx_t = int(tr_ctx_t) if has_ctx_t else 0
            else:
                has_ctx_t = False
                val_ctx_t = 0
            if ingraph_mask & _CTX_BIT_PREFIX:
                val_ctx_r = int(getattr(self, "_ctx_num_prefix", 0) or 0)
            else:
                val_ctx_r = 0
            if ingraph_mask & _CTX_BIT_CUE:
                tr_ctx_q = getattr(self, "_ctx_prompt_cue", None)
                has_ctx_q = isinstance(tr_ctx_q, torch.Tensor)
                q_c = tr_ctx_q if has_ctx_q else flat_raw.new_empty((0,), dtype=torch.float32)
            else:
                has_ctx_q = False
                q_c = flat_raw.new_empty((0,), dtype=torch.float32)
            if ingraph_mask & _CTX_BIT_VFM:
                tr_ctx_vfm = getattr(self, "_ctx_valid_frame_mask", None)
                has_ctx_vfm = isinstance(tr_ctx_vfm, torch.Tensor)
                vfm_c = tr_ctx_vfm if has_ctx_vfm else flat_raw.new_empty((0,), dtype=torch.bool)
            else:
                has_ctx_vfm = False
                vfm_c = flat_raw.new_empty((0,), dtype=torch.bool)
            has_fg_c = fg_weights is not None
            fg_c = fg_weights if has_fg_c else flat_raw.new_empty((0,), dtype=torch.float32)
            dim0 = x.shape[0]
            dim1 = x.shape[1] if x.ndim >= 3 else 0
            dim23 = (x.shape[2] * x.shape[3]) if x.ndim == 5 else 0
            tok_valid_c, cue_tok_c, ctx_geom_c = _video_compiled_resolve_ctx_op(
                flat_raw.detach(), q_c, has_ctx_q, vfm_c, has_ctx_vfm, fg_c, has_fg_c,
                eff_slot, int(x.ndim), dim0, dim1, dim23,
                has_ctx_t, val_ctx_t, val_ctx_r,
                num_frames is not None, int(num_frames) if num_frames is not None else 0,
                num_prefix is not None, int(num_prefix) if num_prefix is not None else 0,
                bool(torch.is_grad_enabled()), trace_nonce, ingraph_mask,
            )
            flat = _video_compiled_mask_in_op(flat_raw, tok_valid_c)
        else:
            if not _is_backward_recompute():
                self._gmoe_fast_calls = getattr(self, "_gmoe_fast_calls", 0) + 1  # type: ignore[attr-defined]
            B, T, N_frame, R = self._resolve_frame_geometry(
                x,
                None if restored_ctx else num_frames,
                None if restored_ctx else num_prefix,
            )
            t_tot = int(t_sym)
            tok_valid_eager, vf_eager = _build_valid_token_mask_local(
                getattr(self, "_ctx_valid_frame_mask", None),
                B=B, T=T, N_frame=N_frame, R=R, t_tot=t_tot, device=x.device,
            )
            flat = (
                torch.where(tok_valid_eager.unsqueeze(-1), flat_raw, torch.zeros((), device=x.device, dtype=flat_raw.dtype))
                if tok_valid_eager is not None
                else flat_raw
            )

        # 1. Input projection + shared ReLU^2 activation
        sh_fc1 = (self.shared.fc1 if hasattr(self.shared, "fc1") else self.shared.w1) if has_shared else None
        sh_fc2 = (self.shared.fc2 if hasattr(self.shared, "fc2") else self.shared.w2) if has_shared else None
        can_hproj_v = (
            has_shared
            and sh_fc1 is not None
            and cfg.use_horiz_proj
            and getattr(self.proj, "bias", None) is None
            and getattr(sh_fc1, "bias", None) is None
            and self.proj.weight.dtype == sh_fc1.weight.dtype
        )
        can_hmerge_v = (
            has_shared
            and sh_fc2 is not None
            and cfg.use_horiz_merge
            and getattr(self.merge, "bias", None) is None
            and getattr(sh_fc2, "bias", None) is None
            and self.merge.weight.dtype == sh_fc2.weight.dtype
        )
        if can_hproj_v and sh_fc1 is not None:
            z_pre, sh_pre = fused_horizontal_proj_shared_fc1(flat, self.proj.weight, sh_fc1.weight)
            sh_act = fused_shared_act(sh_pre, act="relu2") if cfg.use_fused_shared_act else torch.relu(sh_pre).square()
        else:
            z_pre = self.proj(flat)
            sh_act = None
            if has_shared and sh_fc1 is not None:
                sh_pre = sh_fc1(flat)
                sh_act = fused_shared_act(sh_pre, act="relu2") if cfg.use_fused_shared_act else torch.relu(sh_pre).square()

        zdt = z_pre.dtype
        nm_v = "none" if self.inner_norm is None else getattr(self, "norm_mode", "global")
        nw = None if (self.inner_norm is None or self.inner_norm.weight is None) else self.inner_norm.weight
        eps = 1e-6 if self.inner_norm is None else float(self.inner_norm.eps)

        if is_compiling_v:
            assert tok_valid_c is not None and cue_tok_c is not None and ctx_geom_c is not None
            has_nw_c = nw is not None
            nw_c = nw if has_nw_c else z_pre.new_empty((0,), dtype=torch.float32)
            has_tb_c = bool(self.bias_rate > 0.0 and getattr(self, "route_bias", None) is not None)
            tb_c = self.route_bias if has_tb_c else z_pre.new_empty((0,), dtype=torch.float32)
            has_fb_c = bool(getattr(self, "frame_bias_rate", 0.0) > 0.0 and getattr(self, "frame_route_bias", None) is not None)
            fb_c = self.frame_route_bias if has_fb_c else z_pre.new_empty((0,), dtype=torch.float32)
            has_fg_c = fg_weights is not None
            fg_c = fg_weights if has_fg_c else z_pre.new_empty((0,), dtype=torch.float32)
            orig_b_c = x.shape[0] if x.ndim in (3, 5) else 1
            orig_l_c = (x.shape[1] * x.shape[2] * x.shape[3]) if x.ndim == 5 else (x.shape[1] if x.ndim == 3 else x.shape[0])
            tf32_code = -1 if cfg.allow_tf32_router is None else (1 if cfg.allow_tf32_router else 0)
            z_out_c, fidx, gate, aux_tot, _lse_c, _cnt_c, _ls_c, _bgeom_c = _video_compiled_router_fwd_op(
                z_pre, nw_c, has_nw_c, self.router_w, tb_c, has_tb_c, fb_c, has_fb_c, fg_c, has_fg_c,
                tok_valid_c, cue_tok_c, ctx_geom_c,
                eff_slot, orig_b_c, orig_l_c,
                num_frames is not None, int(num_frames) if num_frames is not None else 0,
                num_prefix is not None, int(num_prefix) if num_prefix is not None else 0,
                int(self.top_k), int(fs_m) if fs_m is not None else 0, bool(fs_sel == "prompt_blend"),
                float(self.scale), float(eps), _NORM_STR_TO_ID[nm_v], bool(self.norm_topk),
                float(self.aux_coef), rz_coef_v, int(getattr(self, "n_total", n)),
                tf32_code, bool(torch.is_grad_enabled()), trace_nonce,
            )
            z_exp = z_out_c.reshape(t_sym * g, d_sub)
            active_experts = None
            route_meta = None
            presorted_train = None
            is_infer = _is_true_infer(self.training)
        else:
            active_experts = None
            route_meta = None
            presorted_train = None
            is_infer = _is_true_infer(self.training)
            want_sort_v = bool(
                cfg.use_presorted_route
                and z_pre.is_cuda
                and cfg.use_fast_experts
                and not (is_infer and fs_m is None and cfg.infer_wfmt in ("mxfp8", "w4a8"))
            )
            if tok_valid_eager is not None and getattr(self.proj, "bias", None) is not None:
                z_pre = torch.where(tok_valid_eager.unsqueeze(-1), z_pre, torch.zeros_like(z_pre))
            if fs_m is not None:
                eff_fg_w = None
                if fs_sel == "prompt_blend":
                    cue_raw = (
                        getattr(self, "_ctx_prompt_cue", None)
                        if restored_ctx
                        else (fg_weights if fg_weights is not None else getattr(self, "_ctx_prompt_cue", None))
                    )
                    if cue_raw is not None and tuple(cue_raw.shape) == (B, T, N_frame):
                        eff_fg_w = cue_raw.to(device=z_pre.device)
                if t_tot == 0 or B <= 0 or T <= 0 or N_frame <= 0:
                    fdt_z = (
                        torch.float64
                        if (
                            z_pre.dtype == torch.float64
                            or self.router_w.dtype == torch.float64
                            or (nw is not None and nw.dtype == torch.float64)
                        )
                        else torch.float32
                    )
                    z_anchor = (
                        z_pre.to(fdt_z).sum()
                        + self.router_w.to(fdt_z).sum()
                        + (nw.to(fdt_z).sum() if nw is not None else 0.0)
                    ) * 0.0
                    fidx = torch.zeros((t_tot * g, int(self.top_k)), device=z_pre.device, dtype=torch.int32)
                    gate = torch.zeros((t_tot * g, int(self.top_k)), device=z_pre.device, dtype=fdt_z) + z_anchor
                    z_out_e = z_pre + z_anchor.to(z_pre.dtype)
                    z_exp = z_out_e.reshape(t_tot * g, d_sub)
                    lse_v = torch.zeros((t_tot * g,), device=z_pre.device, dtype=fdt_z) + z_anchor
                    aux = torch.zeros((), device=z_pre.device, dtype=fdt_z) + z_anchor
                    active_experts = torch.zeros(
                        (max(B, 0) * max(T, 0), g, int(fs_m)), device=z_pre.device, dtype=torch.int32,
                    )
                    rr = {
                        "z_out": z_out_e,
                        "global_idx": fidx,
                        "gate": gate,
                        "lse": lse_v,
                        "aux_loss": aux,
                        "active_experts": active_experts,
                        "tok_counts": torch.zeros((g, n), device=z_pre.device, dtype=torch.int64),
                        "frame_counts": torch.zeros((g, n), device=z_pre.device, dtype=torch.int64),
                        "mean_pmax": torch.zeros((), device=z_pre.device, dtype=torch.float32),
                        "router_entropy": torch.zeros((), device=z_pre.device, dtype=torch.float32),
                        "subset_miss_rate": torch.zeros((), device=z_pre.device, dtype=torch.float32),
                        "subset_churn": torch.zeros((), device=z_pre.device, dtype=torch.float32),
                        "token_subset_miss": torch.empty(
                            (max(B, 0), max(T, 0), max(N_frame, 0)), device=z_pre.device, dtype=torch.float32,
                        ),
                    }
                else:
                    rr = fused_rmsnorm_gmoe_fs_router(
                        z_pre, self.router_w, int(fs_m), int(self.top_k),
                        num_frames=T, num_prefix=R, batch_size=B,
                        norm_w=nw,
                        norm_mode=nm_v,
                        tok_bias=(self.route_bias if self.bias_rate > 0.0 else None),
                        frame_bias=(self.frame_route_bias if getattr(self, "frame_bias_rate", 0.0) > 0.0 else None),
                        scale=self.scale, eps=eps, norm_topk=self.norm_topk,
                        aux_coef_base=self.aux_coef, recalibrate_aux=False,
                        compute_sort=want_sort_v,
                        sort_compact=is_infer and (B * T == 1),
                        fg_weights=eff_fg_w,
                        allow_tf32=cfg.allow_tf32_router,
                    )
                    z_exp = rr["z_out"].reshape(t_tot * g, d_sub)
                    fidx = rr["global_idx"]
                    gate = rr["gate"]
                    lse_v = rr.get("lse")
                    aux = rr["aux_loss"]
                    active_experts = rr["active_experts"]
                    if is_infer and "sorted_tok" in rr:
                        rr["_gmoe_internal_fresh_sort"] = True
                        route_meta = rr
                    elif (not is_infer) and "perm" in rr and not rr.get("sort_is_compact", False):
                        rr["_gmoe_internal_fresh_sort"] = True
                        presorted_train = rr
            else:
                rr = fused_rmsnorm_grouped_router(
                    z_pre, self.router_w, int(self.top_k),
                    norm_w=nw,
                    route_bias=(self.route_bias if self.bias_rate > 0.0 else None),
                    scale=self.scale, eps=eps, norm_mode=nm_v,
                    norm_topk=self.norm_topk, aux_coef_base=self.aux_coef, recalibrate_aux=False,
                    with_stats=True, allow_tf32=cfg.allow_tf32_router,
                    compute_sort=want_sort_v, with_metrics=True,
                )
                z_exp = rr["z_out"].reshape(t_tot * g, d_sub)
                fidx = rr["global_idx"] if "global_idx" in rr else rr["flat_idx"]
                gate = rr["gate"]
                lse_v = rr.get("lse")
                aux = rr["aux_loss"]
                if is_infer and "sorted_tok" in rr:
                    rr["_gmoe_internal_fresh_sort"] = True
                    route_meta = rr
                elif (not is_infer) and "perm" in rr:
                    rr["_gmoe_internal_fresh_sort"] = True
                    presorted_train = rr

        if z_exp.dtype != zdt:
            z_exp = z_exp.to(zdt)

        rs_v = float(getattr(self, "routed_scale", getattr(self, "routed_scaling_factor", 1.0)))
        if rs_v != 1.0:
            gate = gate * rs_v

        w1, w2 = self.experts.w1, self.experts.w2
        z_exp, w1_use, w2_use = _select_expert_weights(z_exp, w1, w2, cfg.use_bf16_shadows)

        fresh_v_inf = bool(route_meta is not None and route_meta.pop("_gmoe_internal_fresh_sort", False))
        fresh_v_tr = bool(presorted_train is not None and presorted_train.pop("_gmoe_internal_fresh_sort", False))
        if is_infer and cfg.use_fast_experts:
            if cfg.infer_wfmt in ("mxfp8", "w4a8") and z_exp.is_cuda and active_experts is None:
                if _is_stream_capturing(z_exp) and not cfg.allow_cudagraph_quant_cache:
                    q_ffn = _import_moe_bench("kernels.blackwell_fp8_nvfp4_moe").fused_expert_ffn
                    y_exp = q_ffn(z_exp, fidx, gate, w1_use, w2_use, act="relu2", wfmt=cfg.infer_wfmt)
                else:
                    qcache = _get_or_build_quant_cache(self, cfg.infer_wfmt, act="relu2")
                    y_exp = qcache(z_exp, fidx, gate, w1, w2)
            else:
                y_exp = fast_expert_infer_fwd(
                    z_exp, fidx, gate, w1_use, w2_use, act="relu2",
                    route=route_meta,
                    active_experts=active_experts if (route_meta is not None and route_meta.get("sort_is_compact", False)) else None,
                    experts_per_group=n, prefer_gluon_decode=cfg.prefer_gluon_decode,
                    _internal_fresh_route=fresh_v_inf,
                )
        elif cfg.use_fast_experts:
            y_exp = fast_expert_ffn(
                z_exp, fidx, gate, w1_use, w2_use, act="relu2",
                use_gluon_fc2=cfg.use_gluon_fc2, use_gluon_experts=cfg.use_gluon_experts,
                presorted_route=presorted_train,
                _internal_fresh_route=fresh_v_tr,
            )
        else:
            y_exp = self.experts(z_exp, fidx, gate, has_zero_experts=False)

        y_routed = y_exp.reshape(t_sym, self.d_model)
        if can_hmerge_v and sh_act is not None and sh_fc2 is not None:
            out = fused_merge_shared_fc2(y_routed, sh_act, self.merge.weight, sh_fc2.weight)
        else:
            out = self.merge(y_routed)
            if has_shared and sh_act is not None and sh_fc2 is not None:
                out = out + sh_fc2(sh_act)

        in_bwd_recomp_v = (not is_compiling_v) and _is_backward_recompute()
        if not is_compiling_v:
            if in_bwd_recomp_v:
                counts_valid, _, _ = _compute_masked_counts_and_fs_telemetry(
                    rr, fidx, B=B, T=T, N_frame=N_frame, R=R, t_tot=int(t_sym),
                    g=g, n=n, top_k=int(self.top_k), fs_m=(int(fs_m) if fs_m is not None else None),
                    vf=vf_eager, tok_valid=tok_valid_eager, dev=x.device,
                )
            else:
                acc_pending = _should_accumulate_pending_counts(self.training, x)
                counts_valid = _commit_video_telemetry(
                    self, x, rr, fidx, B=B, T=T, N_frame=N_frame, R=R, t_tot=int(t_sym),
                    g=g, n=n, d_sub=d_sub, top_k=int(self.top_k), fs_m=(int(fs_m) if fs_m is not None else None),
                    fg_weights=fg_weights, acc_pending=acc_pending,
                    vf=vf_eager, tok_valid=tok_valid_eager, restored_ctx=restored_ctx,
                )
            rz_coef = rz_coef_v
            if tok_valid_eager is not None and self.training and (self.aux_coef > 0.0 or rz_coef > 0.0) and int(t_sym) > 0:
                fdt_e = (
                    torch.float64
                    if (
                        z_pre.dtype == torch.float64
                        or self.router_w.dtype == torch.float64
                        or (nw is not None and nw.dtype == torch.float64)
                    )
                    else torch.float32
                )
                aux_tot = _compute_valid_masked_aux_and_zloss(
                    z_pre, nw, self.router_w, counts_valid, tok_valid_eager,
                    scale=float(self.scale), eps=float(eps), norm_mode_id=_NORM_STR_TO_ID[nm_v],
                    aux_coef=float(self.aux_coef), zloss_coef=rz_coef,
                    n_total=int(getattr(self, "n_total", n)), fdt=fdt_e,
                    allow_tf32=cfg.allow_tf32_router,
                ).to(gate.dtype)
            else:
                aux_tot = aux if (self.training and self.aux_coef > 0 and int(t_sym) > 0) else gate.new_zeros(())
                if self.training and rz_coef > 0.0 and lse_v is not None and lse_v.numel() > 0 and int(t_sym) > 0:
                    lse_centered = lse_v.to(gate.dtype) - math.log(float(max(int(getattr(self, "n_total", n)), 1)))
                    denom_zl_e = float(max(int(lse_centered.numel()), 1))
                    aux_tot = aux_tot + rz_coef * (lse_centered.square().sum() / denom_zl_e)

        if eff_mut_v and not in_bwd_recomp_v:
            if is_compiling_v:
                self.last_counts = _cnt_c
                self.last_real_counts = _cnt_c
            self.aux_loss = aux_tot
        elif is_compiling_v:
            _ = _hop_publish_state_op(
                aux_tot.detach(),
                aux_tot.new_empty((0,)),
                False,
                _cnt_c.detach(),
                True,
                eff_slot,
                _KIND_VIDEO,
                bool(self.training and torch.is_grad_enabled()),
                has_live_aux_v,
                False,
                trace_nonce,
            )
        return out.reshape(orig_shape)
    finally:
        if restored_ctx:
            _restore_video_ckpt_ctx(self, prev_ctx)


# =============================================================================
# 4. Picklable, Deepcopy-Safe, DataParallel-Safe, & Override-Safe Patcher
# =============================================================================

_KIND_T128 = 0
_KIND_VIDEO = 1
_KIND_WALNUT = 2

_MOD_DISPS: _IdWeakMap = _SHARED_GLOBAL_STATE.setdefault("mod_disps", _IdWeakMap())
_MOD_ROOT_OWNERS: _IdWeakMap = _SHARED_GLOBAL_STATE.setdefault("mod_root_owners", _IdWeakMap())
_LIVE_ROOT_GUARDS: weakref.WeakKeyDictionary = _SHARED_GLOBAL_STATE.setdefault(
    "live_root_guards", weakref.WeakKeyDictionary()
)
_AUTO_TAGGED_EXPERT_PARAMS: _IdWeakMap = _SHARED_GLOBAL_STATE.setdefault("auto_tagged_expert_params_v6", _IdWeakMap())
_AUTO_TAGGED_REPL_PARAMS: _IdWeakMap = _SHARED_GLOBAL_STATE.setdefault("auto_tagged_repl_params_v6", _IdWeakMap())


class _GMoERootTok:
    """Serializable root-ownership identity token (zero back-refs to container -> safe on child-only pickle/deepcopy)."""

    __slots__ = ("__weakref__",)


class _GMoERootGuard:
    """Attached to ``root.__dict__['_gmoe_root_guard']`` so multi-root ownership survives ``deepcopy`` & ``pickle`` (#1880 #2, #1900 #5)."""

    __slots__ = ("tok", "_active", "_owner_ref", "__weakref__")

    def __init__(self, tok: _GMoERootTok, owner: nn.Module | None = None) -> None:
        self.tok = tok
        self._active = True
        self._owner_ref: weakref.ref[nn.Module] | None = weakref.ref(owner) if owner is not None else None
        _register_live_guard(tok, self)

    def owns(self, candidate: nn.Module) -> bool:
        if self._owner_ref is None:
            return True
        return self._owner_ref() is candidate

    def deactivate(self) -> _GMoERootTok:
        self._active = False
        s = _LIVE_ROOT_GUARDS.get(self.tok)
        if s is not None:
            s.discard(self)
            if not s:
                _LIVE_ROOT_GUARDS.pop(self.tok, None)
        return self.tok

    def __getstate__(self) -> tuple[Any, ...]:
        return (self.tok, self._active)

    def __setstate__(self, state: tuple[Any, ...]) -> None:
        self.tok, self._active = state
        self._owner_ref = None
        if self._active:
            _register_live_guard(self.tok, self)


def _register_live_guard(tok: _GMoERootTok, guard: _GMoERootGuard) -> None:
    ws = _LIVE_ROOT_GUARDS.get(tok)
    if ws is None:
        ws = weakref.WeakSet()
        _LIVE_ROOT_GUARDS[tok] = ws
    ws.add(guard)


def _is_root_tok_live(tok: _GMoERootTok) -> bool:
    ws = _LIVE_ROOT_GUARDS.get(tok)
    if not ws:
        return False
    return any(getattr(g, "_active", False) for g in list(ws))


def _register_disp(mod: nn.Module | None, disp: "_BoundFastMoEForward") -> None:
    if mod is None:
        return
    live = [r for r in _MOD_DISPS.get(mod, []) if r() is not None]
    if all(r() is not disp for r in live):
        live.append(weakref.ref(disp))
    _MOD_DISPS[mod] = live


def _register_root_owner(
    mod: nn.Module | None,
    root: nn.Module | None,
    owner_tok: _GMoERootTok | None = None,
    disp: "_BoundFastMoEForward | None" = None,
) -> None:
    if mod is None or root is None:
        return
    live = [r for r in _MOD_ROOT_OWNERS.get(mod, []) if r() is not None]
    if all(r() is not root for r in live):
        live.append(weakref.ref(root))
    _MOD_ROOT_OWNERS[mod] = live
    if owner_tok is not None and disp is not None:
        disp._owner_toks = [t for t in disp._owner_toks if _is_root_tok_live(t) and t is not owner_tok] + [owner_tok]


def _remove_root_owner_and_has_remaining(
    mod: nn.Module, root: nn.Module, rm_tok: _GMoERootTok | None = None,
) -> bool:
    """Remove ``root`` / ``rm_tok`` ownership; return True iff another live root still owns ``mod`` (#1813 #2c, #1880 #2)."""
    live = [r for r in _MOD_ROOT_OWNERS.get(mod, []) if r() is not None and r() is not root]
    if live:
        _MOD_ROOT_OWNERS[mod] = live
    else:
        _MOD_ROOT_OWNERS.pop(mod, None)
    has_tok = False
    for r_d in list(_MOD_DISPS.get(mod, [])):
        d = r_d()
        if d is not None and getattr(d, "_mod", None) is mod:
            kept_toks = [t for t in getattr(d, "_owner_toks", ()) if t is not rm_tok and _is_root_tok_live(t)]
            d._owner_toks = kept_toks
            if kept_toks:
                has_tok = True
    return bool(live) or has_tok


def _make_empty_bound_fast_moe_forward() -> "_BoundFastMoEForward":
    return _BoundFastMoEForward.__new__(_BoundFastMoEForward)


class _BoundFastMoEForward:
    """Picklable, deepcopy-safe, ``@functools.wraps``-immune forward dispatcher (#1635 #6b, #1637, #1716 #3).

    Allocates an instance-isolated ``__call__`` code object (``__code__.replace()``) so compiling ``> 8``
    patched MoE layers with ``torch.compile(layer, fullgraph=True)`` never triggers Dynamo's shared
    ``recompile_limit`` across distinct layer instances.
    """

    __slots__ = ("_mod", "_kind", "_cfg", "_stream", "_orig_fwd", "_active", "_video_slot", "_owner_toks", "__weakref__")

    def __new__(cls, *args: Any, **kwargs: Any) -> "_BoundFastMoEForward":
        call_fn = types.FunctionType(_BoundFastMoEForward._call_impl.__code__.replace(), globals(), "__call__")
        inst_cls = type("_BoundFastMoEForward", (_BoundFastMoEForward,), {"__slots__": (), "__call__": call_fn})
        return object.__new__(inst_cls)

    def __init__(
        self,
        mod: nn.Module,
        cfg: FastGMoEConfig,
        stream: SharedStreamOverlap,
        orig_fwd: Any,
        *,
        is_video: bool = False,
        kind: int | None = None,
        active: bool = True,
        owner_toks: list[_GMoERootTok] | None = None,
    ) -> None:
        eff_kind = int(kind) if kind is not None else (_KIND_VIDEO if is_video else _KIND_T128)
        self._mod = mod
        self._kind = eff_kind
        self._cfg = cfg
        self._stream = stream
        self._orig_fwd = orig_fwd
        self._active = bool(active)
        self._video_slot = _get_or_alloc_video_slot(mod) if eff_kind == _KIND_VIDEO else 0
        self._owner_toks: list[_GMoERootTok] = list(owner_toks) if owner_toks else []
        _register_disp(mod, self)

    @property
    def _is_video(self) -> bool:
        return self._kind == _KIND_VIDEO

    def _call_orig(self, *args: Any, **kwargs: Any) -> Any:
        if self._kind == _KIND_VIDEO and len(args) == 1 and set(kwargs).issubset({"num_frames", "num_prefix", "fg_weights"}):
            return _delegate_video_orig(
                self._mod,
                args[0],
                self._orig_fwd,
                num_frames=kwargs.get("num_frames"),
                num_prefix=kwargs.get("num_prefix"),
                fg_weights=kwargs.get("fg_weights"),
            )
        if self._orig_fwd is not None:
            return self._orig_fwd(*args, **kwargs)
        return type(self._mod).forward(self._mod, *args, **kwargs)

    def _call_impl(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if not self._active:
            return self._call_orig(x, *args, **kwargs)
        if self._kind == _KIND_VIDEO:
            if len(args) > 3 or not set(kwargs).issubset({"num_frames", "num_prefix", "fg_weights"}):
                return self._call_orig(x, *args, **kwargs)
            nf = kwargs.get("num_frames", args[0] if len(args) > 0 else None)
            np_ = kwargs.get("num_prefix", args[1] if len(args) > 1 else None)
            fg = kwargs.get("fg_weights", args[2] if len(args) > 2 else None)
            return _run_fast_video_gmoe_forward(
                self._mod, x, self._cfg, self._stream, self._orig_fwd,
                num_frames=nf, num_prefix=np_, fg_weights=fg, video_slot=self._video_slot,
            )
        if self._kind == _KIND_WALNUT:
            if args or not set(kwargs).issubset({"return_aux", "aux_z_loss"}):
                return self._call_orig(x, *args, **kwargs)
            return _run_fast_walnut_gmoe_forward(
                self._mod, x, self._cfg, self._stream, self._orig_fwd,
                return_aux=bool(kwargs.get("return_aux", False)),
                aux_z_loss=kwargs.get("aux_z_loss", None),
            )
        if args or kwargs:
            return self._call_orig(x, *args, **kwargs)
        if (
            getattr(self._mod, "router_input", "proj") != "proj"
            or getattr(self._mod, "shared_gate", None) is not None
            or bool(getattr(self._mod, "collect_stats", False))
        ):
            return self._call_orig(x, *args, **kwargs)
        return _run_fast_gmoe_forward(self._mod, x, self._cfg, self._stream, self._orig_fwd)

    __call__ = _call_impl

    def __reduce_ex__(self, proto: int = 4) -> tuple[Any, ...]:
        return (_make_empty_bound_fast_moe_forward, (), self.__getstate__())

    def __getstate__(self) -> tuple[Any, ...]:
        return (self._mod, self._kind, self._cfg, SharedStreamOverlap(), self._orig_fwd, self._active, list(self._owner_toks))

    def __setstate__(self, state: tuple[Any, ...]) -> None:
        if len(state) == 7:
            self._mod, self._kind, self._cfg, self._stream, self._orig_fwd, self._active, toks = state
            self._owner_toks = list(toks)
        else:
            self._mod, self._kind, self._cfg, self._stream, self._orig_fwd, self._active = state
            self._owner_toks = []
        self._video_slot = _get_or_alloc_video_slot(self._mod) if self._kind == _KIND_VIDEO else 0
        _register_disp(self._mod, self)


def _make_cell(val: Any) -> Any:
    return (lambda: val).__closure__[0]  # type: ignore[index]


def _rebind_wrapped_forward_for_replica(
    fn: Any,
    old_disp: _BoundFastMoEForward,
    new_disp: _BoundFastMoEForward,
) -> Any:
    """Clone a ``@functools.wraps`` wrapper chain replacing ``old_disp`` closure/``__wrapped__`` refs with ``new_disp`` (#1813 #2c)."""
    if fn is old_disp:
        return new_disp
    if not isinstance(fn, types.FunctionType):
        return None
    inner = getattr(fn, "__wrapped__", None)
    rebound_inner = (
        _rebind_wrapped_forward_for_replica(inner, old_disp, new_disp)
        if inner is not None
        else None
    )
    new_closure = None
    changed = rebound_inner is not None
    if fn.__closure__ is not None:
        cells = []
        for c in fn.__closure__:
            try:
                cv = c.cell_contents
            except ValueError:
                cells.append(c)
                continue
            if cv is old_disp:
                cells.append(_make_cell(new_disp))
                changed = True
            elif inner is not None and cv is inner and rebound_inner is not None:
                cells.append(_make_cell(rebound_inner))
                changed = True
            else:
                cells.append(c)
        new_closure = tuple(cells)
    new_globals = fn.__globals__
    for gname in fn.__code__.co_names:
        if gname in fn.__globals__:
            gv = fn.__globals__[gname]
            if gv is old_disp:
                if new_globals is fn.__globals__:
                    new_globals = dict(fn.__globals__)
                new_globals[gname] = new_disp
                changed = True
            elif inner is not None and gv is inner and rebound_inner is not None:
                if new_globals is fn.__globals__:
                    new_globals = dict(fn.__globals__)
                new_globals[gname] = rebound_inner
                changed = True
    if not changed:
        return None
    cloned = types.FunctionType(
        fn.__code__,
        new_globals,
        fn.__name__,
        fn.__defaults__,
        new_closure,
    )
    cloned.__kwdefaults__ = fn.__kwdefaults__
    cloned.__dict__.update(fn.__dict__)
    if rebound_inner is not None:
        cloned.__wrapped__ = rebound_inner  # type: ignore[attr-defined]
    return cloned


def _rebind_bound_method_if_mod(fn: Any, old_mod: nn.Module, new_mod: nn.Module) -> Any:
    if isinstance(fn, types.MethodType) and fn.__self__ is old_mod:
        return types.MethodType(fn.__func__, new_mod)
    return fn


class _BoundReplicateForDP:
    """Re-binds ``_BoundFastMoEForward`` (including ``@functools.wraps`` chains) per ``DataParallel`` replica (#1716 #3, #1813 #2c, #1901 #3c)."""

    __slots__ = ("_mod", "_orig_rep", "_root_ref", "_ancestor_refs")

    def __init__(
        self,
        mod: nn.Module,
        orig_rep: Any = None,
        root_mod: nn.Module | None = None,
        ancestors: tuple[weakref.ref[nn.Module], ...] | None = None,
    ) -> None:
        self._mod = mod
        self._orig_rep = orig_rep
        eff_root = root_mod if root_mod is not None else mod
        self._root_ref = weakref.ref(eff_root)
        if ancestors is not None:
            seen_ids: set[int] = set()
            anc_list: list[weakref.ref[nn.Module]] = []
            for r in ancestors:
                m_a = r()
                if m_a is not None and id(m_a) not in seen_ids:
                    seen_ids.add(id(m_a))
                    anc_list.append(r)
            if id(mod) not in seen_ids:
                anc_list.append(weakref.ref(mod))
            self._ancestor_refs = tuple(anc_list)
        else:
            if eff_root is mod:
                self._ancestor_refs = (weakref.ref(mod),)
            else:
                self._ancestor_refs = (weakref.ref(eff_root), weakref.ref(mod))

    def __call__(self) -> nn.Module:
        if self._orig_rep is not None:
            replica = self._orig_rep()
        else:
            replica = type(self._mod)._replicate_for_data_parallel(self._mod)
        root_m = self._root_ref() if self._root_ref is not None else None
        live_ancs = tuple(r for r in self._ancestor_refs if r() is not None)
        rep_ancs = live_ancs + (weakref.ref(replica),)
        cur_fwd = replica.__dict__.get("forward", None)
        if isinstance(cur_fwd, _BoundFastMoEForward):
            rep_disp = _BoundFastMoEForward(
                replica,
                cur_fwd._cfg,
                SharedStreamOverlap(),
                None,
                kind=cur_fwd._kind,
                active=cur_fwd._active,
            )
            replica.forward = rep_disp  # type: ignore[method-assign]
            for r_anc in live_ancs:
                _register_disp(r_anc(), rep_disp)
            _register_disp(replica, rep_disp)
            replica._replicate_for_data_parallel = _BoundReplicateForDP(  # type: ignore[method-assign]
                replica,
                _rebind_bound_method_if_mod(self._orig_rep, self._mod, replica),
                root_mod=root_m,
                ancestors=rep_ancs,
            )
            replica._gmoe_fast_patched = bool(cur_fwd._active)  # type: ignore[attr-defined]
            _tag_moe_params(replica)
        elif cur_fwd is not None:
            src_disp = _find_wrapped_disp(cur_fwd, self._mod)
            if src_disp is not None:
                rep_disp = _BoundFastMoEForward(
                    replica,
                    src_disp._cfg,
                    SharedStreamOverlap(),
                    None,
                    kind=src_disp._kind,
                    active=src_disp._active,
                )
                rebound_fwd = _rebind_wrapped_forward_for_replica(cur_fwd, src_disp, rep_disp)
                replica.forward = rebound_fwd if rebound_fwd is not None else rep_disp  # type: ignore[method-assign]
                for r_anc in live_ancs:
                    _register_disp(r_anc(), rep_disp)
                _register_disp(replica, rep_disp)
                replica._replicate_for_data_parallel = _BoundReplicateForDP(  # type: ignore[method-assign]
                    replica,
                    _rebind_bound_method_if_mod(self._orig_rep, self._mod, replica),
                    root_mod=root_m,
                    ancestors=rep_ancs,
                )
                replica._gmoe_fast_patched = bool(src_disp._active)  # type: ignore[attr-defined]
                _tag_moe_params(replica)
        cur_rex = replica.__dict__.get("__reduce_ex__", None)
        if isinstance(cur_rex, _BoundCopyReduceEx):
            replica.__reduce_ex__ = _BoundCopyReduceEx(  # type: ignore[method-assign]
                replica,
                _rebind_bound_method_if_mod(cur_rex._orig_rex, self._mod, replica),
                from_root_only=cur_rex._from_root_only,
            )
        cur_shc = replica.__dict__.get("__copy__", None)
        if isinstance(cur_shc, _BoundShallowCopy):
            replica.__copy__ = _BoundShallowCopy(  # type: ignore[method-assign]
                replica,
                _rebind_bound_method_if_mod(cur_shc._orig_copy, self._mod, replica),
                from_root_only=cur_shc._from_root_only,
            )
        for attr in ("_gmoe_counts_buf", "_gmoe_fast_qcache", "_gmoe_root_guard"):
            if attr in replica.__dict__:
                del replica.__dict__[attr]
        return replica

    def __getstate__(self) -> tuple[Any, ...]:
        return (self._mod, self._orig_rep)

    def __setstate__(self, state: tuple[Any, ...]) -> None:
        self._mod, self._orig_rep = state
        self._root_ref = weakref.ref(self._mod)
        self._ancestor_refs = (weakref.ref(self._mod),)


class _DeepcopyWrappedForwardProxy:
    """Rebinds ``@functools.wraps`` closure cells to the deepcopied module inside ``copy._reconstruct`` (#1901 #3c)."""

    __slots__ = ("_fn", "_src_disp")

    def __init__(self, fn: Any, src_disp: _BoundFastMoEForward) -> None:
        self._fn = fn
        self._src_disp = src_disp

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        new_disp = copy.deepcopy(self._src_disp, memo)
        rebound = _rebind_wrapped_forward_for_replica(self._fn, self._src_disp, new_disp)
        return rebound if rebound is not None else new_disp


class _DeepcopyRootGuardProxy:
    """Rebinds ``_GMoERootGuard._owner_ref`` to the deepcopied container inside ``copy._reconstruct`` (#1900 #5)."""

    __slots__ = ("_guard", "_src_owner")

    def __init__(self, guard: _GMoERootGuard, src_owner: nn.Module) -> None:
        self._guard = guard
        self._src_owner = src_owner

    def __deepcopy__(self, memo: dict[int, Any]) -> _GMoERootGuard:
        new_guard = copy.deepcopy(self._guard, memo)
        new_owner = memo.get(id(self._src_owner))
        if isinstance(new_owner, nn.Module):
            new_guard._owner_ref = weakref.ref(new_owner)
        return new_guard


def _isolate_shallow_gmoe_copy_inplace(cp: nn.Module, src_mod: nn.Module) -> nn.Module:
    for dname in ("_parameters", "_buffers", "_modules", "_non_persistent_buffers_set"):
        val = cp.__dict__.get(dname)
        if isinstance(val, (dict, set)) and val is src_mod.__dict__.get(dname):
            cp.__dict__[dname] = val.copy()
    cur_fwd = cp.__dict__.get("forward", None)
    if isinstance(cur_fwd, _BoundFastMoEForward):
        cp_disp = _BoundFastMoEForward(
            cp, cur_fwd._cfg, SharedStreamOverlap(), cur_fwd._orig_fwd,
            kind=cur_fwd._kind, active=cur_fwd._active,
        )
        cp.forward = cp_disp  # type: ignore[method-assign]
        _register_disp(cp, cp_disp)
        cp._gmoe_fast_patched = bool(cur_fwd._active)  # type: ignore[attr-defined]
    elif cur_fwd is not None:
        src_disp = _find_wrapped_disp(cur_fwd, src_mod)
        if src_disp is not None:
            cp_disp = _BoundFastMoEForward(
                cp, src_disp._cfg, SharedStreamOverlap(), src_disp._orig_fwd,
                kind=src_disp._kind, active=src_disp._active,
            )
            rebound = _rebind_wrapped_forward_for_replica(cur_fwd, src_disp, cp_disp)
            cp.forward = rebound if rebound is not None else cp_disp  # type: ignore[method-assign]
            _register_disp(cp, cp_disp)
            cp._gmoe_fast_patched = bool(src_disp._active)  # type: ignore[attr-defined]
    cur_rep = cp.__dict__.get("_replicate_for_data_parallel", None)
    if isinstance(cur_rep, _BoundReplicateForDP):
        cp._replicate_for_data_parallel = _BoundReplicateForDP(  # type: ignore[method-assign]
            cp, _rebind_bound_method_if_mod(cur_rep._orig_rep, src_mod, cp),
        )
    cur_rex = cp.__dict__.get("__reduce_ex__", None)
    if isinstance(cur_rex, _BoundCopyReduceEx):
        if cur_rex._from_root_only and not getattr(cp, "_gmoe_fast_patched", False):
            orig_r = _rebind_bound_method_if_mod(cur_rex._orig_rex, src_mod, cp)
            if orig_r is not None:
                cp.__reduce_ex__ = orig_r  # type: ignore[method-assign]
            else:
                cp.__dict__.pop("__reduce_ex__", None)
        else:
            cp.__reduce_ex__ = _BoundCopyReduceEx(  # type: ignore[method-assign]
                cp, _rebind_bound_method_if_mod(cur_rex._orig_rex, src_mod, cp), from_root_only=cur_rex._from_root_only,
            )
    cur_shc = cp.__dict__.get("__copy__", None)
    if isinstance(cur_shc, _BoundShallowCopy):
        if cur_shc._from_root_only and not getattr(cp, "_gmoe_fast_patched", False):
            orig_c = _rebind_bound_method_if_mod(cur_shc._orig_copy, src_mod, cp)
            if orig_c is not None:
                cp.__copy__ = orig_c  # type: ignore[method-assign]
            else:
                cp.__dict__.pop("__copy__", None)
        else:
            cp.__copy__ = _BoundShallowCopy(  # type: ignore[method-assign]
                cp, _rebind_bound_method_if_mod(cur_shc._orig_copy, src_mod, cp), from_root_only=cur_shc._from_root_only,
            )
    for attr in ("_gmoe_counts_buf", "_gmoe_fast_qcache", "_gmoe_fast_calls", "_gmoe_root_guard"):
        cp.__dict__.pop(attr, None)
    return cp


def _reconstruct_shallow_gmoe_copy(base_rv: tuple[Any, ...], src_mod: nn.Module) -> nn.Module:
    """Reconstruct ``copy.copy(mod)`` honoring subclass ``__reduce_ex__`` / ``None`` state (#1858 #3, #1881 #2a/2b)."""
    cp = copy._reconstruct(src_mod, None, *base_rv)
    return _isolate_shallow_gmoe_copy_inplace(cp, src_mod)


def _patch_deepcopy_reduce_tuple(base_rv: Any, mod: nn.Module) -> Any:
    if not isinstance(base_rv, tuple) or len(base_rv) < 3:
        return base_rv
    state = base_rv[2]
    is_pair = isinstance(state, tuple) and len(state) == 2 and (state[0] is None or isinstance(state[0], dict))
    d_state = state[0] if is_pair else (state if isinstance(state, dict) else None)
    if not isinstance(d_state, dict):
        return base_rv
    new_d: dict[str, Any] | None = None
    cur_fwd = d_state.get("forward", None)
    if isinstance(cur_fwd, types.FunctionType):
        src_disp = _find_wrapped_disp(cur_fwd, mod)
        if src_disp is not None:
            new_d = dict(d_state)
            new_d["forward"] = _DeepcopyWrappedForwardProxy(cur_fwd, src_disp)
    cur_g = d_state.get("_gmoe_root_guard", None)
    if isinstance(cur_g, _GMoERootGuard):
        if new_d is None:
            new_d = dict(d_state)
        new_d["_gmoe_root_guard"] = _DeepcopyRootGuardProxy(cur_g, mod)
    if new_d is None:
        return base_rv
    new_state = (new_d, state[1]) if is_pair else new_d
    return base_rv[:2] + (new_state,) + base_rv[3:]


class _BoundShallowCopy:
    """Intercepts custom ``__copy__`` subclasses so shallow copies stay isolated (#1900 #5, #1901 #3c)."""

    __slots__ = ("_mod", "_orig_copy", "_from_root_only")

    def __init__(self, mod: nn.Module, orig_copy: Any = None, *, from_root_only: bool = False) -> None:
        self._mod = mod
        self._orig_copy = orig_copy
        self._from_root_only = bool(from_root_only)

    def __call__(self) -> nn.Module:
        if self._orig_copy is not None:
            cp = self._orig_copy()
        else:
            cp = type(self._mod).__copy__(self._mod)  # type: ignore[attr-defined]
        return _isolate_shallow_gmoe_copy_inplace(cp, self._mod)

    def __getstate__(self) -> tuple[Any, ...]:
        return (self._mod, self._orig_copy, self._from_root_only)

    def __setstate__(self, state: tuple[Any, ...]) -> None:
        self._mod, self._orig_copy, self._from_root_only = state


class _BoundCopyReduceEx:
    """Intercepts ``copy.copy`` and ``copy.deepcopy`` without mutating peer classes (#1881 #2a, #1900 #5, #1901 #3c)."""

    __slots__ = ("_mod", "_orig_rex", "_from_root_only")

    def __init__(self, mod: nn.Module, orig_rex: Any = None, *, from_root_only: bool = False) -> None:
        self._mod = mod
        self._orig_rex = orig_rex
        self._from_root_only = bool(from_root_only)

    def __call__(self, proto: int = 4) -> Any:
        copy_kind = 0  # 1 = copy.copy, 2 = copy.deepcopy
        try:
            f = sys._getframe(1)
            for _ in range(8):
                if f is None:
                    break
                if f.f_code is copy.copy.__code__ and f.f_locals.get("x") is self._mod:
                    copy_kind = 1
                    break
                if f.f_code is copy.deepcopy.__code__ and f.f_locals.get("x") is self._mod:
                    copy_kind = 2
                    break
                f = f.f_back
        except Exception:
            copy_kind = 0
        base_rv = (
            self._orig_rex(proto)
            if self._orig_rex is not None
            else type(self._mod).__reduce_ex__(self._mod, proto)
        )
        if copy_kind == 1:
            if isinstance(base_rv, str):
                return base_rv
            return (_reconstruct_shallow_gmoe_copy, (base_rv, self._mod))
        if copy_kind == 2:
            return _patch_deepcopy_reduce_tuple(base_rv, self._mod)
        return base_rv

    def __getstate__(self) -> tuple[Any, ...]:
        return (self._mod, self._orig_rex, self._from_root_only)

    def __setstate__(self, state: tuple[Any, ...]) -> None:
        if len(state) == 3:
            self._mod, self._orig_rex, self._from_root_only = state
        else:
            self._mod, self._orig_rex = state
            self._from_root_only = False


def _install_copy_hooks(mod: nn.Module, *, from_root_only: bool = False) -> None:
    cur_rex = mod.__dict__.get("__reduce_ex__", None)
    if cur_rex is None:
        mod.__reduce_ex__ = _BoundCopyReduceEx(mod, None, from_root_only=from_root_only)  # type: ignore[method-assign]
    elif isinstance(cur_rex, _BoundCopyReduceEx):
        if not from_root_only:
            cur_rex._from_root_only = False
    else:
        mod.__reduce_ex__ = _BoundCopyReduceEx(mod, cur_rex, from_root_only=from_root_only)  # type: ignore[method-assign]

    if "__copy__" in mod.__dict__ or getattr(type(mod), "__copy__", None) is not None:
        cur_shc = mod.__dict__.get("__copy__", None)
        if cur_shc is None:
            mod.__copy__ = _BoundShallowCopy(mod, None, from_root_only=from_root_only)  # type: ignore[method-assign]
        elif isinstance(cur_shc, _BoundShallowCopy):
            if not from_root_only:
                cur_shc._from_root_only = False
        else:
            mod.__copy__ = _BoundShallowCopy(mod, cur_shc, from_root_only=from_root_only)  # type: ignore[method-assign]


def _remove_copy_hooks(mod: nn.Module, *, only_if_root_only: bool = False) -> None:
    cur_rex = mod.__dict__.get("__reduce_ex__", None)
    if isinstance(cur_rex, _BoundCopyReduceEx) and (not only_if_root_only or cur_rex._from_root_only):
        if cur_rex._orig_rex is not None:
            mod.__reduce_ex__ = cur_rex._orig_rex  # type: ignore[method-assign]
        else:
            del mod.__dict__["__reduce_ex__"]
    cur_shc = mod.__dict__.get("__copy__", None)
    if isinstance(cur_shc, _BoundShallowCopy) and (not only_if_root_only or cur_shc._from_root_only):
        if cur_shc._orig_copy is not None:
            mod.__copy__ = cur_shc._orig_copy  # type: ignore[method-assign]
        else:
            del mod.__dict__["__copy__"]


def _tag_moe_params(mod: nn.Module) -> None:
    if hasattr(mod, "experts"):
        for wname in ("w1", "w2"):
            w = getattr(mod.experts, wname, None)
            if isinstance(w, nn.Parameter) and not w.is_inference() and not hasattr(w, "_gmoe_is_expert"):
                w._gmoe_is_expert = True  # type: ignore[attr-defined]
                _AUTO_TAGGED_EXPERT_PARAMS[w] = True
    rw = getattr(mod, "router_w", None)
    if isinstance(rw, nn.Parameter) and not rw.is_inference() and not hasattr(rw, "_gmoe_replicated"):
        rw._gmoe_replicated = True  # type: ignore[attr-defined]
        _AUTO_TAGGED_REPL_PARAMS[rw] = True


def _untag_moe_params(mod: nn.Module) -> None:
    if hasattr(mod, "experts"):
        for wname in ("w1", "w2"):
            w = getattr(mod.experts, wname, None)
            if isinstance(w, nn.Parameter) and _AUTO_TAGGED_EXPERT_PARAMS.get(w, False) and hasattr(w, "_gmoe_is_expert"):
                delattr(w, "_gmoe_is_expert")
                _AUTO_TAGGED_EXPERT_PARAMS.pop(w, None)
    rw = getattr(mod, "router_w", None)
    if isinstance(rw, nn.Parameter) and _AUTO_TAGGED_REPL_PARAMS.get(rw, False) and hasattr(rw, "_gmoe_replicated"):
        delattr(rw, "_gmoe_replicated")
        _AUTO_TAGGED_REPL_PARAMS.pop(rw, None)


def _find_wrapped_disp(fn: Any, mod: nn.Module) -> _BoundFastMoEForward | None:
    seen: set[int] = set()
    cur = fn
    known = {r() for r in _MOD_DISPS.get(mod, []) if r() is not None}
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, _BoundFastMoEForward) and (cur._mod is mod or cur in known):
            return cur
        cur = getattr(cur, "__wrapped__", None)
    return None


def _install_fast_forward(
    mod: nn.Module,
    cfg: FastGMoEConfig,
    stream_helper: SharedStreamOverlap,
    *,
    kind: int,
    base_cls: type,
    owner_root: nn.Module | None = None,
    owner_tok: _GMoERootTok | None = None,
) -> bool:
    # Never bypass custom subclass `.forward` overrides (#1716 #3)!
    if type(mod).forward is not base_cls.forward:
        _tag_moe_params(mod)
        return False

    cur_fwd = mod.__dict__.get("forward", None)
    if isinstance(cur_fwd, _BoundFastMoEForward):
        cur_fwd._cfg = cfg
        cur_fwd._stream = stream_helper
        cur_fwd._active = True
        if kind == _KIND_VIDEO:
            cur_fwd._video_slot = _get_or_alloc_video_slot(mod)
        disp = cur_fwd
    elif cur_fwd is not None:
        inner_disp = _find_wrapped_disp(cur_fwd, mod)
        if inner_disp is None:
            # Pre-existing foreign instance override `mod.forward = custom_fn`: never bypass (#1716 #3)!
            _tag_moe_params(mod)
            return False
        # Re-activate inner dispatcher in place while preserving outer `@functools.wraps` wrapper!
        inner_disp._cfg = cfg
        inner_disp._stream = stream_helper
        inner_disp._active = True
        if kind == _KIND_VIDEO:
            inner_disp._video_slot = _get_or_alloc_video_slot(mod)
        disp = inner_disp
    else:
        disp = _BoundFastMoEForward(mod, cfg, stream_helper, None, kind=kind, active=True)
        mod.forward = disp  # type: ignore[method-assign]

    cur_rep = mod.__dict__.get("_replicate_for_data_parallel", None)
    if cur_rep is None:
        mod._replicate_for_data_parallel = _BoundReplicateForDP(mod, None, root_mod=mod)  # type: ignore[method-assign]
    elif isinstance(cur_rep, _BoundReplicateForDP):
        cur_rep._root_ref = weakref.ref(mod)
        cur_rep._ancestor_refs = (weakref.ref(mod),)
    else:
        mod._replicate_for_data_parallel = _BoundReplicateForDP(mod, cur_rep, root_mod=mod)  # type: ignore[method-assign]

    _install_copy_hooks(mod, from_root_only=False)

    # Re-root independent patch ownership so unpatching an ancestor replica never disarms `mod` (#1857 #5a).
    for other_m in list(_MOD_DISPS.keys()):
        if other_m is not mod:
            kept = [r for r in _MOD_DISPS.get(other_m, []) if r() is not None and getattr(r(), "_mod", None) is not mod]
            if kept:
                _MOD_DISPS[other_m] = kept
            else:
                _MOD_DISPS.pop(other_m, None)

    _register_disp(mod, disp)
    _register_root_owner(mod, owner_root, owner_tok=owner_tok, disp=disp)
    mod._gmoe_fast_patched = True  # type: ignore[attr-defined]
    _tag_moe_params(mod)
    return True


def _collect_target_classes() -> tuple[tuple[type, ...], tuple[type, ...], tuple[type, ...]]:
    t128_list: list[type] = []
    for mname in ("moe_bench.layers.moe_layers", "gb300_speedup_lab.gmoe_vs_latentmoe.moe_bench.layers.moe_layers"):
        m_loaded = _get_ready_sys_module(mname)
        if m_loaded is not None:
            cls = getattr(m_loaded, "GroupedMoE", None)
            if isinstance(cls, type) and cls not in t128_list:
                t128_list.append(cls)
    if not t128_list:
        try:
            cls = getattr(_import_moe_bench("layers.moe_layers"), "GroupedMoE", None)
            if isinstance(cls, type):
                t128_list.append(cls)
        except Exception:
            pass

    video_list: list[type] = []
    try:
        v_mod = _get_ready_sys_module("gb300_frontier_archs.moe_video.corrgdn2_moe_ffn")
        if v_mod is None:
            v_mod = importlib.import_module("gb300_frontier_archs.moe_video.corrgdn2_moe_ffn")
        v_cls = getattr(v_mod, "VideoGroupedMoE", None)
        if isinstance(v_cls, type):
            video_list.append(v_cls)
    except Exception:
        pass

    walnut_list: list[type] = []
    w_mod = _get_ready_sys_module("second_opt.vos.gmoe.layers")
    if w_mod is None:
        try:
            w_mod = importlib.import_module("second_opt.vos.gmoe.layers")
        except Exception:
            w_mod = None
    if w_mod is not None:
        w_cls = getattr(w_mod, "VideoGroupedMoE", None)
        if isinstance(w_cls, type):
            walnut_list.append(w_cls)

    return tuple(t128_list), tuple(video_list), tuple(walnut_list)


def _match_base_cls(mod: nn.Module, classes: tuple[type, ...]) -> type | None:
    for cls in classes:
        if isinstance(mod, cls):
            return cls
    return None


def accelerate_gmoe_model(
    model: nn.Module,
    cfg: FastGMoEConfig | None = None,
) -> dict[str, Any]:
    """Non-invasively patch all ``GroupedMoE`` and ``VideoGroupedMoE`` layers on ``model`` (transactional, reversible, picklable, & deepcopy-safe!)."""
    cfg = FastGMoEConfig() if cfg is None else cfg
    stream_helper = SharedStreamOverlap()
    patched_t128 = 0
    patched_video = 0
    patched_walnut = 0

    t128_classes, video_classes, walnut_classes = _collect_target_classes()
    had_prev_guard = "_gmoe_root_guard" in model.__dict__
    prev_guard = model.__dict__.get("_gmoe_root_guard")
    reused_guard = (
        isinstance(prev_guard, _GMoERootGuard)
        and getattr(prev_guard, "_active", False)
        and prev_guard.owns(model)
    )
    guard = prev_guard if reused_guard else _GMoERootGuard(_GMoERootTok(), owner=model)
    if guard._owner_ref is None:
        guard._owner_ref = weakref.ref(model)

    touched_mods: list[tuple[nn.Module, bool, Any, Any, list[_GMoERootTok]]] = []
    try:
        for mod in _walk_modules_id(model):
            b_t128 = _match_base_cls(mod, t128_classes)
            b_vid = _match_base_cls(mod, video_classes) if b_t128 is None else None
            b_wal = _match_base_cls(mod, walnut_classes) if (b_t128 is None and b_vid is None) else None
            if b_t128 is None and b_vid is None and b_wal is None:
                continue
            was_patched = bool(getattr(mod, "_gmoe_fast_patched", False))
            cur_f = mod.__dict__.get("forward", None)
            prev_disp = cur_f if isinstance(cur_f, _BoundFastMoEForward) else (_find_wrapped_disp(cur_f, mod) if cur_f is not None else None)
            prev_cfg = prev_disp._cfg if prev_disp is not None else None
            prev_stream = prev_disp._stream if prev_disp is not None else None
            prev_toks = list(prev_disp._owner_toks) if prev_disp is not None else []
            # If `mod` was standalone-copied/unpickled from a container's child (`was_patched=True` with 0 live owners),
            # promote its standalone ownership before attaching a new outer container (`#1922-3`)!
            if was_patched and mod is not model and prev_disp is not None:
                has_live_owner = any(r() is not None for r in _MOD_ROOT_OWNERS.get(mod, [])) or any(
                    _is_root_tok_live(t) for t in prev_toks
                )
                if not has_live_owner:
                    self_g = _GMoERootGuard(_GMoERootTok(), owner=mod)
                    mod.__dict__["_gmoe_root_guard"] = self_g
                    _register_root_owner(mod, mod, owner_tok=self_g.tok, disp=prev_disp)
                    prev_toks = list(prev_disp._owner_toks)
            touched_mods.append((mod, was_patched, prev_cfg, prev_stream, prev_toks))

            if b_t128 is not None:
                if _install_fast_forward(
                    mod, cfg, stream_helper, kind=_KIND_T128, base_cls=b_t128, owner_root=model, owner_tok=guard.tok,
                ):
                    patched_t128 += 1
            elif b_vid is not None:
                if _install_fast_forward(
                    mod, cfg, stream_helper, kind=_KIND_VIDEO, base_cls=b_vid, owner_root=model, owner_tok=guard.tok,
                ):
                    patched_video += 1
            elif b_wal is not None:
                if _install_fast_forward(
                    mod, cfg, stream_helper, kind=_KIND_WALNUT, base_cls=b_wal, owner_root=model, owner_tok=guard.tok,
                ):
                    patched_video += 1
                    patched_walnut += 1
    except BaseException:
        if not reused_guard:
            guard.deactivate()
        if had_prev_guard:
            model.__dict__["_gmoe_root_guard"] = prev_guard
        else:
            model.__dict__.pop("_gmoe_root_guard", None)
        rm_rb_tok = None if reused_guard else guard.tok
        for mod, was_patched, prev_cfg, prev_stream, prev_toks in reversed(touched_mods):
            if was_patched:
                cur_f = mod.__dict__.get("forward", None)
                d_rb = cur_f if isinstance(cur_f, _BoundFastMoEForward) else (_find_wrapped_disp(cur_f, mod) if cur_f is not None else None)
                if d_rb is not None:
                    if prev_cfg is not None:
                        d_rb._cfg = prev_cfg
                    if prev_stream is not None:
                        d_rb._stream = prev_stream
                    d_rb._owner_toks = prev_toks
            else:
                if not _remove_root_owner_and_has_remaining(mod, model, rm_tok=rm_rb_tok):
                    _cleanup_single_patched_mod(mod)
        raise

    if patched_t128 + patched_video > 0:
        model.__dict__["_gmoe_root_guard"] = guard
        if not getattr(model, "_gmoe_fast_patched", False):
            _install_copy_hooks(model, from_root_only=True)
    elif not reused_guard:
        guard.deactivate()
        if not had_prev_guard:
            model.__dict__.pop("_gmoe_root_guard", None)

    return {
        "patched_t128": patched_t128,
        "patched_video": patched_video,
        "patched_walnut": patched_walnut,
        "config": cfg,
    }


def _other_active_shares_param(target_mod: nn.Module, p: nn.Parameter) -> bool:
    for other_m, refs in list(_MOD_DISPS.items()):
        if other_m is target_mod:
            continue
        if not any(r() is not None and getattr(r(), "_active", False) for r in refs):
            continue
        if hasattr(other_m, "experts"):
            if getattr(other_m.experts, "w1", None) is p or getattr(other_m.experts, "w2", None) is p:
                return True
        if getattr(other_m, "router_w", None) is p:
            return True
    return False


def _cleanup_single_patched_mod(mod: nn.Module) -> None:
    """Unpatch and scrub transient ``_gmoe_*`` state on a single MoE module or DP replica (#1819 #3b, #1858 #3, #1901 #3c)."""
    cur_fwd = mod.__dict__.get("forward", None)
    disps = [r() for r in _MOD_DISPS.get(mod, []) if r() is not None]
    for d in disps:
        if d is not None and getattr(d, "_mod", None) is mod:
            d._active = False
    if isinstance(cur_fwd, _BoundFastMoEForward):
        if cur_fwd._mod is mod:
            cur_fwd._active = False
        if cur_fwd._orig_fwd is not None:
            mod.forward = cur_fwd._orig_fwd  # type: ignore[method-assign]
        elif "forward" in mod.__dict__:
            del mod.__dict__["forward"]
        _MOD_DISPS.pop(mod, None)
    else:
        still_live = [
            r for r in _MOD_DISPS.get(mod, [])
            if r() is not None and getattr(r(), "_mod", None) is mod and getattr(r(), "_active", False)
        ]
        if still_live:
            _MOD_DISPS[mod] = still_live
        else:
            _MOD_DISPS.pop(mod, None)
    cur_rep = mod.__dict__.get("_replicate_for_data_parallel", None)
    if isinstance(cur_rep, _BoundReplicateForDP):
        if cur_rep._orig_rep is not None:
            mod._replicate_for_data_parallel = cur_rep._orig_rep  # type: ignore[method-assign]
        else:
            del mod.__dict__["_replicate_for_data_parallel"]
    _remove_copy_hooks(mod, only_if_root_only=False)
    self_guard = mod.__dict__.pop("_gmoe_root_guard", None)
    if isinstance(self_guard, _GMoERootGuard) and self_guard.owns(mod):
        self_guard.deactivate()
    for attr in (
        "_gmoe_fast_patched",
        "_gmoe_counts_buf",
        "_gmoe_fast_qcache",
        "_gmoe_fast_calls",
    ):
        if attr in mod.__dict__:
            delattr(mod, attr)
    if hasattr(mod, "experts"):
        for wname in ("w1", "w2"):
            w = getattr(mod.experts, wname, None)
            if (
                isinstance(w, nn.Parameter)
                and _AUTO_TAGGED_EXPERT_PARAMS.get(w, False)
                and hasattr(w, "_gmoe_is_expert")
                and not _other_active_shares_param(mod, w)
            ):
                delattr(w, "_gmoe_is_expert")
                _AUTO_TAGGED_EXPERT_PARAMS.pop(w, None)
    rw = getattr(mod, "router_w", None)
    if (
        isinstance(rw, nn.Parameter)
        and _AUTO_TAGGED_REPL_PARAMS.get(rw, False)
        and hasattr(rw, "_gmoe_replicated")
        and not _other_active_shares_param(mod, rw)
    ):
        delattr(rw, "_gmoe_replicated")
        _AUTO_TAGGED_REPL_PARAMS.pop(rw, None)
    _FALLBACK_CKPT_STORES.pop(mod, None)
    _FAST_CKPT_STORES.pop(mod, None)
    v_slot = _VIDEO_SLOT_BY_MOD.pop(mod, None)
    if v_slot is not None:
        _VIDEO_MOD_REG.pop(v_slot, None)
        if v_slot not in _FREE_VIDEO_SLOTS:
            _FREE_VIDEO_SLOTS.append(int(v_slot))
    _prune_dead_video_mod_reg()


def restore_gmoe_model(model: nn.Module) -> int:
    """Restore original ``forward`` methods and clean transient ``_gmoe_*`` state on patched MoE layers & DP replicas (#1813 #2c, #1819 #3b, #1900 #5, #1901 #3c)."""
    n = 0
    guard = model.__dict__.pop("_gmoe_root_guard", None)
    if isinstance(guard, _GMoERootGuard) and guard.owns(model):
        rm_tok: _GMoERootTok | None = guard.deactivate()
        is_owner_call = True
    else:
        rm_tok = None
        is_owner_call = guard is None
    _remove_copy_hooks(model, only_if_root_only=True)
    if not is_owner_call:
        return 0
    for mod in _walk_modules_id(model):
        if getattr(mod, "_gmoe_fast_patched", False) or isinstance(mod.__dict__.get("forward"), _BoundFastMoEForward):
            if _remove_root_owner_and_has_remaining(mod, model, rm_tok=rm_tok):
                # Another live accelerated root container still shares this submodule (#1813 #2c, #1880 #2).
                continue
            disps = [r() for r in _MOD_DISPS.get(mod, []) if r() is not None]
            rep_mods: list[nn.Module] = []
            seen_reps: set[int] = {id(mod)}
            for d in disps:
                rm = getattr(d, "_mod", None)
                if isinstance(rm, nn.Module) and id(rm) not in seen_reps:
                    seen_reps.add(id(rm))
                    rep_mods.append(rm)
            _cleanup_single_patched_mod(mod)
            for rm in rep_mods:
                if not _remove_root_owner_and_has_remaining(rm, model, rm_tok=rm_tok):
                    _cleanup_single_patched_mod(rm)
            n += 1
    return n


__all__ = [
    "FastGMoEConfig",
    "accelerate_gmoe_model",
    "mark_bf16_shadow_fresh",
    "restore_gmoe_model",
]
