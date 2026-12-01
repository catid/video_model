"""Stage-2 sVOS `CorrGDN2-128M` ReLU^2 MoE FFN Modules, `GMoE-FS` (`A1`), & Zero-Experts (`A2`).

Implements the exact architecture specifications from `SPEC_VIDEO_MOE.md` (§2, §7, §8) and
`/dev/shm/moe_2611_36205/tools/video_moe_budget.txt` as zero-confound drop-in replacements for
`VOSHybridBlock.mlp` on Blocks `1..7` (keeping Block `0` dense `VOSMLP`, `17/17` orig
`nn.GroupNorm`, and ZERO edits to `b300_400m_scratch/`):

  - **Strict `#831` §7.2 Drop-In Contract:**
    Outer MoE modules NEVER expose direct `w1`, `w2`, or `w3` children (expert banks live under
    `self.experts.{w1,w2}`, shared dense ReLU^2 FFN under `self.shared.{fc1,fc2}`), ensuring all
    `VOSHybridBlock` fused-MLP checks (`can_use_fused_add_rmsnorm_nvfp4_mlp`, `can_use_fused_add_rmsnorm_mlp`,
    `enable_nvfp4_mlp`, Gen-9 patchers) cleanly fall through to `norm2.add_norm + self.mlp(h2)`.
  - **Exact Ranked Stage-2 Arms (`128.23M` iso-active, `D=1024, L=8, blocks 1..7 MoE, ReLU^2`):**
    * `V0`      : Dense `CorrGDN2-128M` (`d_ff=5376`, `128.23M` total/active)
    * `V1`      : Fine-Grained MoE (`N'=128, k'=12, d_e=256, I_s=2240`, `553.95M` total, `4.32x`)
    * `V2`      : `LatentMoE alpha=4` (`E=512, k=48, l=256, d_e=256, I_s=1792`, `553.95M` total)
    * `V2b`     : `LatentMoE-aligned` (`latent_norm=True, latent_scale=2.0`, `553.96M` total)
    * `V3`      : `GMoE-G4 N'=128` (`4x128 / 4x12, d_sub=256, d_e=256, I_s=1216`, `553.96M` total)
    * `V3_n256` : `GMoE-G4 N'=256` full-routing control (`4x256 / 4x12, I_s=1152`, `1023.72M` total)
    * `A1`      : **`GMoE-G4-FS`** (`N'=256, M=32, I_s=1152`, `1023.72M` total, `0` extra params,
                  strictly frame-local causal `TopM(P_bar + c_g, M)` + frame-level bias `c_g`,
                  matching `Dense-128M` per-frame latency at `512^2` & `640^2`!)
    * `A2`      : **`GMoE-G4 + Zero-Experts`** (`128 FFN + 128 zero` per group, target `8/12`
                  nonzero, exact zero-FLOP zero-expert skipping, target-aware bias balancing,
                  `fg/bg/boundary` zero-expert pick diagnostic!)
    * `V5_g8`   : `GMoE-G8 N'=128` (`8x128 / 8x12, d_sub=128, d_e=256, I_s=1216`, `553.96M` total)
    * `A3`      : Eval-only sticky-subset (`K in {1, 4, 8}`, causal hysteresis) + motion-gated
                  static-patch expert-output reuse on any `A1` checkpoint (`0` training cost).
  - **Zero Host Syncs:** Uses `scatter_add_` exclusively (ZERO `torch.bincount` calls!), FP32
    routers under `torch.amp.autocast(enabled=False)`, and dispatches cleanly to `@moe-kernels`'s
    `moe_sm103::expert_relu2` when installed or falls back to exact PyTorch/`F.grouped_mm`.
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import itertools
import math
import sys
import threading
import types
import weakref
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _is_backward_recompute() -> bool:
    """True strictly during autograd backward recomputation (BOTH `use_reentrant=False` and `True`, `#1262 [P1] #3`)."""
    # #1398 [P1] #2: Never call C++ `_current_graph_task_id()` under `torch.compile` (avoids Dynamo Unsupported crash)!
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "is_compiling") and torch.compiler.is_compiling():
        return False
    try:
        return int(torch._C._current_graph_task_id()) >= 0
    except Exception:
        return False


def _is_graph_capturing_or_tracing(x: torch.Tensor) -> bool:
    """True under `torch.compile`, `FakeTensor`, or CUDA graph capture (`#1262 [P2] #7`)."""
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "is_compiling") and torch.compiler.is_compiling():
        return True
    try:
        from torch._subclasses.fake_tensor import FakeTensor

        if isinstance(x, FakeTensor):
            return True
    except Exception:
        pass
    if x.is_cuda and torch.cuda.is_current_stream_capturing():
        return True
    return False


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


class _CkptContextStore:
    """Per-invocation WeakKeyDictionary store for activation checkpoint replay (`#1359 [P0] #3, [P1] #3`).

    Keyed by PyTorch's per-invocation checkpoint owner (`_CheckpointFrame` for `use_reentrant=False`,
    `CheckpointFunctionBackward` `ctx` for `use_reentrant=True`) rather than `tensor.data_ptr()`, so:
      - Reusing the exact same input tensor with different `(T, R, q_t, valid_frame_mask)` NEVER collides.
      - Re-running `.backward(retain_graph=True)` resets its per-pass replay cursor via `(graph_task_id, id(frame))`.
      - Freed checkpoint frames are GC-evicted automatically (zero memory/cue leaks).
      - `copy.deepcopy(model)` cleanly produces a fresh empty store.
    """

    __slots__ = ("_store",)

    def __init__(self) -> None:
        self._store: weakref.WeakKeyDictionary[Any, list[Any]] = weakref.WeakKeyDictionary()

    def __deepcopy__(self, memo: dict[int, Any]) -> "_CkptContextStore":
        fresh = _CkptContextStore()
        memo[id(self)] = fresh
        return fresh

    def __len__(self) -> int:
        return len(self._store)

    def record(self, owner: Any, val: Any) -> None:
        if owner is None:
            return
        try:
            entry = self._store.get(owner)
        except TypeError:
            return
        if entry is None:
            entry = [[], None, 0]
            self._store[owner] = entry
        entry[0].append(val)

    def replay(self, owner: Any, pass_id: tuple[int, int]) -> Any | None:
        if owner is None:
            return None
        try:
            entry = self._store.get(owner)
        except TypeError:
            return None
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


def _get_active_ckpt_invocation() -> tuple[bool, Any | None, tuple[int, int]]:
    """Return `(is_recompute, ckpt_owner, pass_id)` for the innermost active `torch.utils.checkpoint` call.

    Skips stack inspection under `torch.compile` (where AOTAutograd bakes `(T, R, q_t, valid_frame_mask)`
    directly into each compiled forward+backward subgraph).
    """
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "is_compiling") and torch.compiler.is_compiling():
        return False, None, (0, 0)
    try:
        from torch.utils.checkpoint import CheckpointFunction, _CheckpointFrame
    except Exception:
        return False, None, (0, 0)
    try:
        gtid = int(torch._C._current_graph_task_id())
    except Exception:
        gtid = -1
    fwd_code = CheckpointFunction.forward.__code__
    bwd_code = CheckpointFunction.backward.__code__
    try:
        f = sys._getframe(2)
        for _ in range(64):
            if f is None:
                break
            code = f.f_code
            if code is fwd_code:
                return False, f.f_locals.get("ctx"), (gtid, id(f))
            if code is bwd_code:
                return True, f.f_locals.get("ctx"), (gtid, id(f))
            if code.co_name == "unpack_hook":
                fr = f.f_locals.get("frame")
                if isinstance(fr, _CheckpointFrame):
                    return True, fr, (gtid, id(f))
            if code.co_name == "_checkpoint_impl":
                gen = f.f_locals.get("gen")
                gf = getattr(gen, "gi_frame", None)
                if gf is not None:
                    nf = gf.f_locals.get("new_frame")
                    if isinstance(nf, _CheckpointFrame):
                        return False, nf, (gtid, id(f))
            f = f.f_back
    except Exception:
        return False, None, (0, 0)
    return False, None, (0, 0)


def _in_reentrant_ckpt_forward() -> bool:
    """True strictly during `torch.utils.checkpoint.CheckpointFunction.forward` (slow-path only when grad disabled)."""
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "is_compiling") and torch.compiler.is_compiling():
        return False
    try:
        from torch.utils.checkpoint import CheckpointFunction

        target_code = CheckpointFunction.forward.__code__
        f = sys._getframe(2)
        for _ in range(48):
            if f is None:
                return False
            if f.f_code is target_code:
                return True
            f = f.f_back
    except Exception:
        return False
    return False


def _should_accumulate_pending_counts(training: bool, x: torch.Tensor) -> bool:
    """Accumulate training counts strictly ONCE per forward (0x eval, 0x `no_grad`, 0x backward recompute, 1x reent/non-reent ckpt)."""
    if not training:
        return False
    # #1398 [P1] #2: Check graph-capture/tracing BEFORE `_is_backward_recompute()` so `torch.compile(fullgraph=True)` traces cleanly!
    if _is_graph_capturing_or_tracing(x):
        return False
    if _is_backward_recompute():
        return False
    if torch.is_grad_enabled():
        return True
    return _in_reentrant_ckpt_forward()


def _pool_target_mask_to_patches(
    m: torch.Tensor,  # [B, T, 1, h_in, w_in] FP32
    hp: int,
    wp: int,
    device: torch.device,
) -> torch.Tensor:
    """Pool pixel masks to `[B, T, hp*wp]` matching `Conv2d(kernel_size=ps, stride=ps)` crop on non-divisible resolutions (`#1262 [P2] #8`)."""
    B, T, _C, h_in, w_in = m.shape
    m4 = m.reshape(B * T, 1, h_in, w_in)
    ps_h = h_in // hp if hp > 0 else 0
    ps_w = w_in // wp if wp > 0 else 0
    ps = min(ps_h, ps_w)
    if ps > 0 and (h_in - hp * ps) < ps and (w_in - wp * ps) < ps:
        m_crop = m4[:, :, : hp * ps, : wp * ps]
        pooled = F.avg_pool2d(m_crop, kernel_size=ps, stride=ps)
    else:
        pooled = F.interpolate(m4, size=(hp, wp), mode="area")
    return pooled.reshape(B, T, hp * wp).to(device=device)


# =============================================================================
# 1. Zero-Host-Sync Routing, Scoped TF32 Routers, & ReLU^2 Expert Dispatch
# =============================================================================


def _atleast_fp32(t: torch.Tensor) -> torch.Tensor:
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


def _promote_router_inputs(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    af = _atleast_fp32(a)
    bf = _atleast_fp32(b)
    if af.dtype != bf.dtype:
        dt = torch.promote_types(af.dtype, bf.dtype)
        af = af.to(dt)
        bf = bf.to(dt)
    return af, bf


_TF32_SCOPE_LOCK = threading.RLock()
_TF32_SCOPE_DEPTH: int = 0
_TF32_SAVED_ATTR: str = ""
_TF32_SAVED_VALUE: Any = None


@contextlib.contextmanager
def _scoped_tf32_matmul(enabled: bool = True) -> Iterator[None]:
    """Thread-safe & compile-safe scoped TF32 Tensor Core context for FP32 router GEMMs (`#1075/#1076/#1100`)."""
    global _TF32_SCOPE_DEPTH, _TF32_SAVED_ATTR, _TF32_SAVED_VALUE
    if not enabled or not torch.cuda.is_available() or torch.compiler.is_compiling():
        yield
        return
    matmul_cfg = torch.backends.cuda.matmul
    with _TF32_SCOPE_LOCK:
        if _TF32_SCOPE_DEPTH == 0:
            if hasattr(matmul_cfg, "fp32_precision"):
                _TF32_SAVED_ATTR = "fp32_precision"
                _TF32_SAVED_VALUE = matmul_cfg.fp32_precision
                matmul_cfg.fp32_precision = "tf32"
            else:
                _TF32_SAVED_ATTR = "allow_tf32"
                _TF32_SAVED_VALUE = matmul_cfg.allow_tf32
                matmul_cfg.allow_tf32 = True
        _TF32_SCOPE_DEPTH += 1
    try:
        yield
    finally:
        with _TF32_SCOPE_LOCK:
            _TF32_SCOPE_DEPTH -= 1
            if _TF32_SCOPE_DEPTH == 0 and _TF32_SAVED_ATTR:
                setattr(matmul_cfg, _TF32_SAVED_ATTR, _TF32_SAVED_VALUE)
                _TF32_SAVED_ATTR = ""
                _TF32_SAVED_VALUE = None


class _TF32RouterLinearFn(torch.autograd.Function):
    """Scoped TF32 FP32 linear `x @ w.T` for `VideoLatentMoE` router (both fwd & bwd; exact FP64 for gradcheck)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        use_tf32 = bool(x.is_cuda and x.dtype == torch.float32 and w.dtype == torch.float32)
        ctx.use_tf32 = use_tf32
        if x.shape[0] == 0:
            return x.new_empty((0, int(w.shape[0])))
        with torch.amp.autocast(x.device.type, enabled=False), _scoped_tf32_matmul(use_tf32):
            return F.linear(x, w)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        x, w = ctx.saved_tensors
        g = grad_out.to(x.dtype)
        dx: torch.Tensor | None = None
        dw: torch.Tensor | None = None
        if x.shape[0] == 0:
            if ctx.needs_input_grad[0]:
                dx = x.new_empty(x.shape)
            if ctx.needs_input_grad[1]:
                dw = torch.zeros_like(w)
            return dx, dw
        with torch.amp.autocast(x.device.type, enabled=False), _scoped_tf32_matmul(ctx.use_tf32):
            if ctx.needs_input_grad[0]:
                dx = g @ w
            if ctx.needs_input_grad[1]:
                dw = g.transpose(-2, -1) @ x
        return dx, dw


class _TF32GroupedRouterFn(torch.autograd.Function):
    """Scoped TF32 FP32 grouped router `einsum('tgd,gnd->tgn')` (both fwd & bwd; exact FP64 & 2nd-order safe)."""

    @staticmethod
    def forward(ctx: Any, zg: torch.Tensor, rw: torch.Tensor) -> torch.Tensor:
        # #1100 [P2]: Save original tensors BEFORE contiguous temporaries so mixed 2nd derivatives stay attached!
        ctx.save_for_backward(zg, rw)
        use_tf32 = bool(zg.is_cuda and zg.dtype == torch.float32 and rw.dtype == torch.float32)
        ctx.use_tf32 = use_tf32
        if zg.shape[0] == 0:
            return zg.new_empty((0, int(zg.shape[1]), int(rw.shape[1])))
        zg_c = zg.contiguous() if (zg.stride(-1) != 1 or zg.stride(0) == 0 or zg.stride(1) == 0) else zg
        rw_c = rw.contiguous() if (rw.stride(-1) != 1 or rw.stride(0) == 0 or rw.stride(1) == 0) else rw
        with torch.amp.autocast(zg.device.type, enabled=False), _scoped_tf32_matmul(use_tf32):
            return torch.bmm(zg_c.transpose(0, 1), rw_c.transpose(1, 2)).transpose(0, 1)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        zg, rw = ctx.saved_tensors
        g = grad_out.to(zg.dtype)
        dzg: torch.Tensor | None = None
        drw: torch.Tensor | None = None
        if zg.shape[0] == 0:
            if ctx.needs_input_grad[0]:
                dzg = zg.new_empty(zg.shape)
            if ctx.needs_input_grad[1]:
                drw = torch.zeros_like(rw)
            return dzg, drw
        zg_c = zg.contiguous() if (zg.stride(-1) != 1 or zg.stride(0) == 0 or zg.stride(1) == 0) else zg
        rw_c = rw.contiguous() if (rw.stride(-1) != 1 or rw.stride(0) == 0 or rw.stride(1) == 0) else rw
        g_c = g.contiguous() if (g.stride(-1) != 1 or g.stride(0) == 0 or g.stride(1) == 0) else g
        go_g = g_c.transpose(0, 1)  # [G, T, N]
        with torch.amp.autocast(zg.device.type, enabled=False), _scoped_tf32_matmul(ctx.use_tf32):
            if ctx.needs_input_grad[0]:
                dzg = torch.bmm(go_g, rw_c).transpose(0, 1)  # [T, G, d_sub]
            if ctx.needs_input_grad[1]:
                drw = torch.bmm(go_g.transpose(1, 2), zg_c.transpose(0, 1))  # [G, N, d_sub]
        return dzg, drw


def tf32_router_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast(x.device.type, enabled=False):
        xf, wf = _promote_router_inputs(x, weight)
        return _TF32RouterLinearFn.apply(xf, wf)


def tf32_grouped_router(zg: torch.Tensor, router_w: torch.Tensor) -> torch.Tensor:
    with torch.amp.autocast(zg.device.type, enabled=False):
        zf, rwf = _promote_router_inputs(zg, router_w)
        return _TF32GroupedRouterFn.apply(zf, rwf)


@torch.no_grad()
def scatter_expert_counts(
    idx: torch.Tensor,
    num_slots: int,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Host-sync-free per-slot assignment counts (int64, strictly `scatter_add_`, NEVER `bincount`)."""
    flat = idx.reshape(-1).long()
    counts = torch.zeros(int(num_slots), device=idx.device, dtype=torch.int64)
    if flat.numel() > 0:
        src = (
            torch.ones_like(flat)
            if weights is None
            else weights.reshape(-1).to(device=idx.device, dtype=torch.int64)
        )
        counts.scatter_add_(0, flat, src)
    return counts


# #872/#874/#878: Softmax-calibrated loss-free bias step scale (`u = base_u_128 * (128 / N_slots)`).
# Keep as ONE central constant so Stage-1 T128 u-sweep calibration propagates uniformly across all arms.
DEFAULT_SOFTMAX_BIAS_U128: float = 1.0e-4


def softmax_calibrated_bias_rate(n_slots: int, *, base_u_128: float = DEFAULT_SOFTMAX_BIAS_U128) -> float:
    """Scale loss-free sign-step rate inversely with softmax router slots (`u0 * 128 / N_slots`)."""
    return float(base_u_128) * (128.0 / max(float(n_slots), 1.0))


VALID_BIAS_MODES: tuple[str, ...] = ("sign", "prop")
DEFAULT_PROP_BIAS_RATE: float = 0.01  # LongCat-Flash (arXiv:2509.01322) / GMoE App. E proportional mu=0.01
VALID_FS_SELECTORS: tuple[str, ...] = ("mean", "prompt_blend", "prompt_union", "prompt_p95_union", "q99_union")
VALID_ZERO_EXPERT_MODES: tuple[str, ...] = ("zero", "identity")


def _validate_bias_mode(bias_mode: str) -> str:
    bm = str(bias_mode)
    if bm not in VALID_BIAS_MODES:
        raise ValueError(f"Invalid bias_mode {bias_mode!r}; expected one of {VALID_BIAS_MODES}")
    return bm


def _validate_fs_selector(fs_selector: str) -> str:
    fs = str(fs_selector)
    if fs not in VALID_FS_SELECTORS:
        raise ValueError(f"Invalid fs_selector {fs_selector!r}; expected one of {VALID_FS_SELECTORS}")
    return fs


def _validate_zero_expert_mode(mode: str) -> str:
    zm = str(mode)
    if zm not in VALID_ZERO_EXPERT_MODES:
        raise ValueError(f"Invalid zero_expert_mode {mode!r}; expected one of {VALID_ZERO_EXPERT_MODES}")
    return zm


def _validate_routed_scale(scale: float) -> float:
    if _is_bool_like(scale):
        raise ValueError(f"routed_scale must be a positive finite float, got bool {scale!r}")
    val = float(scale)
    if not (math.isfinite(val) and val > 0.0):
        raise ValueError(f"routed_scale must be positive and finite, got {scale!r}")
    return val


def _validate_router_zloss(zloss: float) -> float:
    """Validate ST-MoE router z-loss coefficient (`#1278/#1280/#1292/#1359`: finite >= 0, rejecting bool-like)."""
    if _is_bool_like(zloss):
        raise ValueError(f"router_zloss must be a finite float >= 0, got bool {zloss!r}")
    val = float(zloss)
    if not (math.isfinite(val) and val >= 0.0):
        raise ValueError(f"router_zloss must be finite and >= 0, got {zloss!r}")
    return val


def _build_valid_token_mask(
    vfm: torch.Tensor | None,
    *,
    B: int,
    T: int,
    N_frame: int,
    R: int,
    t_tot: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Expand `[B, T]` valid-frame mask to `[t_tot]` bool token mask (0 host syncs, `#1359 [P1] #7b`)."""
    if vfm is None or t_tot <= 0 or N_frame <= 0:
        return None
    if vfm.ndim != 2 or tuple(vfm.shape) != (B, T):
        return None
    if B * (R + T * N_frame) != t_tot:
        return None
    vf = vfm.detach().to(device=device, dtype=torch.bool)
    sp_mask = vf.unsqueeze(-1).expand(B, T, N_frame).reshape(B, T * N_frame)
    if R > 0:
        # #1392 [P1] #5a: Prefix register tokens use Frame 0's subset (`A_{b,0,g}`), so tie validity to Frame 0!
        pre_mask = vf[:, 0:1].expand(B, R)
        full_mask = torch.cat([pre_mask, sp_mask], dim=1)
    else:
        full_mask = sp_mask
    return full_mask.reshape(t_tot)


def recommended_routed_scale(spec: "VideoMoEArmSpec") -> float:
    """LongCat-Flash Eq. 4 variance compensation `gamma = N_slots / top_k` (`#1223/#1226/#1229`).

    Restores `E[sum_{i in TopK} gamma * g_i] = 1.0` at init identically across FG, LatentMoE, GMoE, & A2!
    """
    if spec.arch_kind == "dense":
        return 1.0
    n_slots = int(spec.experts_per_group) + int(spec.num_zero_experts)
    return float(n_slots) / max(float(spec.top_k), 1.0)


def _resolve_moe_frame_geometry(
    x: torch.Tensor,
    *,
    ctx_num_frames: int | None,
    ctx_num_prefix: int,
    num_frames: int | None,
    num_prefix: int | None,
    cls_name: str,
) -> tuple[int, int, int, int]:
    """Resolve `(B, T, N_frame, R_prefix)` for frame-local routing without host syncs."""
    if x.ndim == 5:
        B, T, Hp, Wp, _D = x.shape
        return int(B), int(T), int(Hp * Wp), 0
    if x.ndim == 3:
        B, L_tot, _D = x.shape
        R = ctx_num_prefix if num_prefix is None else int(num_prefix)
        T = ctx_num_frames if num_frames is None else int(num_frames)
        if T is None or T <= 0:
            return int(B), 1, int(L_tot), 0
        L_sp = int(L_tot) - R
        if L_sp <= 0 or (L_sp % T) != 0:
            raise ValueError(
                f"{cls_name} frame geometry mismatch: L_tot={L_tot}, num_prefix={R}, num_frames={T}"
            )
        return int(B), int(T), L_sp // T, R
    if x.ndim == 2:
        return 1, 1, int(x.shape[0]), 0
    raise ValueError(f"{cls_name} expects 2D, 3D, or 5D input, got shape {tuple(x.shape)}")


_UNION_FS_SELECTORS: frozenset[str] = frozenset(("prompt_union", "prompt_p95_union", "q99_union"))


@torch.no_grad()
def _select_frame_subset_indices(
    probs_sp_real: torch.Tensor,  # [B, T, N_frame, G, N_real] FP32 detached
    M: int,
    *,
    c_bias_2d: torch.Tensor | None,  # [G, N_real] FP32 detached or None
    c_fg_bias_2d: torch.Tensor | None = None,  # [G, N_real] FP32 detached or None (separate FG bias c_fg!)
    fs_selector: str = "mean",
    fs_fg_slots: int | None = None,
    prompt_cue: torch.Tensor | None = None,  # [B, T, N_frame] detached FP32 or None
    sticky_subset_k: int = 1,
    sticky_hysteresis: float = 0.0,
    training: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Zero-param, strictly frame-local, causal `M`-subset selection (`SPEC_VIDEO_MOE §8.2 & §8.4`, `#1223/#1225`).

    Returns `(A [B, T, G, M], A_bg [B, T, G, M_bg] | None, A_fg [B, T, G, M_fg] | None)`.
    Supports:
      - `"mean"`: legacy `A1` `TopM(p_bar + c, M)`
      - `"prompt_blend"`: `#1197` `TopM(0.5 * p_bar + 0.5 * P_fg(q_t) + c, M)` (falls back to `p_bar` when `sum(q_t)==0`)
      - `"prompt_union"`: `SPEC_VIDEO_MOE §8.4` reserved-slot union `TopM_bg(p_bar + c) U TopM_fg(P_fg(q_t) + c_fg)`
      - `"prompt_p95_union"`: `#1223/#1225` distractor-safe reserved-slot union `TopM_bg(p_bar + c) U TopM_fg(0.5*P_fg(q_t) + 0.5*q95(p_t) + c_fg)`
      - `"q99_union"`: prompt-agnostic `quantile_0.99` reserved-slot disjoint union catching rare patches.
    """
    B, T, N_frame, G, N_real = probs_sp_real.shape
    p_bar = probs_sp_real.mean(dim=2)  # [B, T, G, N_real]
    c_bias_4d = c_bias_2d.view(1, 1, G, N_real) if c_bias_2d is not None else None
    c_fg_4d = c_fg_bias_2d.view(1, 1, G, N_real) if c_fg_bias_2d is not None else None

    if fs_selector in ("prompt_blend", "prompt_union", "prompt_p95_union"):
        if prompt_cue is not None and tuple(prompt_cue.shape) == (B, T, N_frame):
            q = prompt_cue.detach().to(device=probs_sp_real.device, dtype=torch.float32).clamp_min(0.0)
            q_sum = q.sum(dim=2)  # [B, T]
            p_fg = (probs_sp_real * q.view(B, T, N_frame, 1, 1)).sum(dim=2) / q_sum.clamp_min(1e-12).view(B, T, 1, 1)
            s_fg = torch.where((q_sum > 1e-12).view(B, T, 1, 1), p_fg, p_bar)
        else:
            s_fg = p_bar
        if fs_selector == "prompt_p95_union":
            # #1223/#1225 distractor-safe FG/salient score: catches unprompted distractors even if sum(q_t) == 0!
            s_fg = 0.5 * s_fg + 0.5 * torch.quantile(probs_sp_real, 0.95, dim=2)
    elif fs_selector == "q99_union":
        s_fg = torch.quantile(probs_sp_real, 0.99, dim=2)
    else:
        s_fg = p_bar

    if fs_selector in _UNION_FS_SELECTORS and M > 1:
        m_fg_raw = max(1, M // 4) if fs_fg_slots is None else int(fs_fg_slots)
        m_fg = min(max(m_fg_raw, 1), M - 1)
        m_bg = M - m_fg

        def _pick_union(
            p_b: torch.Tensor,
            s_f: torch.Tensor,
            prev_bg: torch.Tensor | None,
            prev_fg: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            bg_s = p_b if c_bias_4d is None else (p_b + (c_bias_4d[:, 0] if p_b.ndim == 3 else c_bias_4d))
            fg_s = s_f if c_fg_4d is None else (s_f + (c_fg_4d[:, 0] if s_f.ndim == 3 else c_fg_4d))
            if sticky_hysteresis > 0.0:
                # #1259 [P2] #2: Apply sticky hysteresis separately to BG and FG pools!
                if prev_bg is not None:
                    b_bg = torch.zeros_like(bg_s)
                    b_bg.scatter_(-1, prev_bg, float(sticky_hysteresis))
                    bg_s = bg_s + b_bg
                if prev_fg is not None:
                    b_fg = torch.zeros_like(fg_s)
                    b_fg.scatter_(-1, prev_fg, float(sticky_hysteresis))
                    fg_s = fg_s + b_fg
            a_bg = _fast_topk_indices(bg_s, m_bg, bias=None, groups=1, as_long=True)
            # Replace non-finite entries with -1e30 BEFORE scattering -inf at a_bg so a_fg is strictly disjoint!
            fg_clean = torch.where(torch.isfinite(fg_s), fg_s, torch.full_like(fg_s, -1e30))
            fg_masked = fg_clean.scatter(-1, a_bg, float("-inf"))
            a_fg = _fast_topk_indices(fg_masked, m_fg, bias=None, groups=1, as_long=True)
            return torch.cat([a_bg, a_fg], dim=-1), a_bg, a_fg

        if (not training) and sticky_subset_k > 1 and T > 1:
            sub_a: list[torch.Tensor] = []
            sub_bg: list[torch.Tensor] = []
            sub_fg: list[torch.Tensor] = []
            prev_u: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
            for f in range(T):
                if f % sticky_subset_k == 0 or prev_u is None:
                    prev_u = _pick_union(
                        p_bar[:, f],
                        s_fg[:, f],
                        None if prev_u is None else prev_u[1],
                        None if prev_u is None else prev_u[2],
                    )
                sub_a.append(prev_u[0])
                sub_bg.append(prev_u[1])
                sub_fg.append(prev_u[2])
            return torch.stack(sub_a, dim=1), torch.stack(sub_bg, dim=1), torch.stack(sub_fg, dim=1)
        return _pick_union(p_bar, s_fg, None, None)

    score_base = (0.5 * p_bar + 0.5 * s_fg) if fs_selector == "prompt_blend" else p_bar
    if (not training) and sticky_subset_k > 1 and T > 1:
        subsets_b: list[torch.Tensor] = []
        prev_Ab: torch.Tensor | None = None
        for f in range(T):
            if f % sticky_subset_k == 0 or prev_Ab is None:
                score_f = score_base[:, f]  # [B, G, N_real]
                if c_bias_4d is not None:
                    score_f = score_f + c_bias_4d[:, 0]
                if prev_Ab is not None and sticky_hysteresis > 0.0:
                    bonus = torch.zeros_like(score_f)
                    bonus.scatter_(2, prev_Ab, float(sticky_hysteresis))
                    score_f = score_f + bonus
                prev_Ab = _fast_topk_indices(score_f, M, bias=None, groups=1, as_long=True)
            subsets_b.append(prev_Ab)
        return torch.stack(subsets_b, dim=1), None, None
    return _fast_topk_indices(score_base, M, bias=c_bias_2d, groups=G, as_long=True), None, None


@torch.no_grad()
def update_lossfree_bias_uniform(bias: torch.Tensor, counts: torch.Tensor, rate: float) -> None:
    """Standard DeepSeek-V3 / GMoE aux-loss-free bias update: `b += rate * sign(mean(c) - c)` (branchless, zero sync)."""
    if rate <= 0.0:
        return
    c = counts.float()
    active = (c > 0).any(dim=-1, keepdim=True).to(c.dtype)
    mean = c.mean(dim=-1, keepdim=True)
    bias.add_(float(rate) * torch.sign(mean - c) * active)


@torch.no_grad()
def update_lossfree_bias_prop(bias: torch.Tensor, counts: torch.Tensor, rate: float) -> None:
    """LongCat-Flash (`arXiv:2509.01322`, `#1098`) proportional controller: `b += rate * (1/N - c/(K*T))` (zero sync)."""
    if rate <= 0.0:
        return
    c = counts.float()
    tot = c.sum(dim=-1, keepdim=True)
    active = (tot > 0).to(c.dtype)
    frac = c / tot.clamp_min(1.0)
    target_frac = 1.0 / max(float(c.shape[-1]), 1.0)
    bias.add_(float(rate) * (target_frac - frac) * active)


@torch.no_grad()
def update_lossfree_bias_eligible(
    bias: torch.Tensor,
    counts: torch.Tensor,
    eligible: torch.Tensor,
    rate: float,
    *,
    target_rate: float | None = None,
    active_mask: torch.Tensor | None = None,
    proportional: bool = False,
    top_k: int = 1,
) -> None:
    """Eligibility-normalized token-level bias update for `GMoE-FS` (`#878 [P1]`, `#1100 [P2]` centered, zero sync).

    Let `E_i` be the number of tokens in frames whose subset `A` contained expert `i`.
    Then `r_i = c_i / E_i` (or load share `c_i / (E_i * top_k)` when `proportional=True`) for `E_i > 0`.
    Centers rates on one eligible rate per row before averaging so identical rates (e.g. `7x 5/7`) produce
    exact `0.0` drift without FP32 1-ULP mean rounding! Strictly SKIPS experts with `E_i == 0`.
    """
    if rate <= 0.0:
        return
    elig_mask = eligible > 0
    denom_scale = float(max(int(top_k), 1)) if proportional else 1.0
    # #1100 [P2]: Compute rates in FP64 with centered mean & 1e-12 tie deadband so BOTH equal
    # non-dyadic rates (7x 5/7) AND exact rational averages ([0.6, 0.2, 0.4] -> 0.4) have 0.0 drift!
    r = torch.where(
        elig_mask,
        counts.double() / (eligible.double().clamp_min(1.0) * denom_scale),
        torch.zeros_like(counts, dtype=torch.float64),
    )
    if target_rate is None:
        elig_d = elig_mask.double()
        n_elig = elig_d.sum(dim=-1, keepdim=True).clamp_min(1.0)
        first_elig_idx = elig_mask.to(torch.int64).argmax(dim=-1, keepdim=True)
        r0 = r.gather(-1, first_elig_idx)
        diff0 = torch.where(elig_mask, r - r0, torch.zeros_like(r))
        mean_diff = diff0.sum(dim=-1, keepdim=True) / n_elig
        err = mean_diff - diff0
    else:
        err = (float(target_rate) / denom_scale) - r
    if not proportional:
        err = torch.where(err.abs() <= 1e-12, torch.zeros_like(err), err)
    step = float(rate) * (err if proportional else torch.sign(err))
    delta = torch.where(elig_mask, step.to(bias.dtype), torch.zeros_like(bias))
    if active_mask is None:
        active_mask = (counts > 0).any(dim=-1, keepdim=True)
    delta = delta * active_mask.to(delta.dtype)
    bias.add_(delta)


@torch.no_grad()
def update_lossfree_bias_with_zero_target(
    bias: torch.Tensor,
    counts: torch.Tensor,
    *,
    num_real: int,
    num_zero: int,
    top_k: int,
    target_nonzero: float,
    rate: float,
) -> None:
    """Target-aware aux-loss-free sign bias update for real + zero experts (`A2`, branchless, zero sync).

    Steers real experts to uniform load summing to `target_nonzero` per token and zero-expert
    slots to uniform load summing to `top_k - target_nonzero` per token (e.g. `8/12` real, `4/12` zero).
    """
    if rate <= 0.0:
        return
    c = counts.float()  # [..., N_real + N_zero]
    active = (c > 0).any(dim=-1, keepdim=True).to(c.dtype)
    total_picks = c.sum(dim=-1, keepdim=True)
    num_tokens = total_picks / max(float(top_k), 1.0)
    t_real = num_tokens * (float(target_nonzero) / max(float(num_real), 1.0))
    t_zero = num_tokens * (max(float(top_k) - float(target_nonzero), 0.0) / max(float(num_zero), 1.0))
    target = torch.empty_like(c)
    target[..., :num_real] = t_real
    target[..., num_real : num_real + num_zero] = t_zero
    bias.add_(float(rate) * torch.sign(target - c) * active)


@torch.no_grad()
def update_lossfree_bias_prop_with_zero_target(
    bias: torch.Tensor,
    counts: torch.Tensor,
    *,
    num_real: int,
    top_k: int,
    target_nonzero: float,
    rate: float,
) -> None:
    """LongCat-Flash (`arXiv:2509.01322`, `#1098`) proportional zero-expert rule (branchless, zero sync).

    Updates ONLY real experts: `b_i += rate * ((K_e / K) * (1 / N_real) - c_i / (K * T_all))`.
    Zero-expert biases receive strictly `Delta b = 0`!
    """
    if rate <= 0.0 or num_real <= 0:
        return
    c = counts.float()
    tot = c.sum(dim=-1, keepdim=True)  # == K * T_all
    active = (tot > 0).to(c.dtype)
    target_real_frac = (float(target_nonzero) / max(float(top_k), 1.0)) / max(float(num_real), 1.0)
    actual_real_frac = c[..., :num_real] / tot.clamp_min(1.0)
    bias[..., :num_real].add_(float(rate) * (target_real_frac - actual_real_frac) * active)


_TOPK_SELECT_CACHE: tuple[bool, Callable[..., torch.Tensor] | None] = (False, None)
_MOE_SM103_CACHE: tuple[bool, Callable[..., torch.Tensor] | None, bool] = (False, None, False)


def _try_get_topk_select() -> Callable[..., torch.Tensor] | None:
    """Detect `@moe-kernels`'s fused Triton `topk_select` kernel (`#1075/#1076`) when installed."""
    global _TOPK_SELECT_CACHE
    loaded, fn = _TOPK_SELECT_CACHE
    if not loaded:
        try:
            from gb300_speedup_lab.gmoe_vs_latentmoe.moe_bench.kernels.topk_select import topk_select as _ts

            fn = _ts if callable(_ts) else None
        except Exception:
            fn = None
        _TOPK_SELECT_CACHE = (True, fn)
    return fn


def _fast_topk_indices(
    scores: torch.Tensor,
    k: int,
    *,
    bias: torch.Tensor | None = None,
    groups: int = 1,
    as_long: bool = True,
) -> torch.Tensor:
    """Select top-k indices along the last dim with ONE exact contract across CUDA Triton & CPU fallback (`#1100 [P1] #2`).

    Contract: promote to >= FP32 (preserving FP64), add bias in promoted dtype, demote ONLY `NaN -> -inf`,
    select top-k descending with **lowest-index tie-breaking**.
    """
    n = int(scores.shape[-1])
    k_i = int(k)
    if not (1 <= k_i <= n):
        raise ValueError(f"top-k {k_i} out of range for {n} slots")
    lead = scores.shape[:-1]
    bias_is_f64 = bias is not None and bias.dtype == torch.float64
    if scores.is_cuda and scores.dtype != torch.float64 and not bias_is_f64 and n <= 4096:
        ts_fn = _try_get_topk_select()
        if ts_fn is not None:
            s2d = scores.reshape(-1, n)
            b2d = None if bias is None else bias.detach().float().reshape(int(groups), n)
            idx32 = ts_fn(s2d, k_i, b2d, int(groups)).view(*lead, k_i)
            return idx32.long() if as_long else idx32
    sel = scores.to(torch.float64) if bias_is_f64 else _atleast_fp32(scores)
    if bias is not None:
        bf = bias.detach().to(sel.dtype)
        if int(groups) > 1:
            bf = bf.reshape(int(groups), n)
            sel = (sel.reshape(-1, int(groups), n) + bf.unsqueeze(0)).reshape(*lead, n)
        else:
            sel = sel + bf.reshape(*([1] * len(lead)), n)
    sel = torch.where(torch.isnan(sel), torch.full_like(sel, float("-inf")), sel)
    idx = torch.sort(sel, dim=-1, descending=True, stable=True).indices[..., :k_i]
    return idx if as_long else idx.to(torch.int32)


def topk_route_fp32(
    logits: torch.Tensor,
    k: int,
    bias: torch.Tensor | None = None,
    *,
    score: str = "softmax",
    norm_topk: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 token-choice top-k routing returning `(idx [S, k] int32, gate [S, k] fp32, probs [S, N] fp32)`."""
    if logits.ndim != 2:
        raise ValueError(f"topk_route_fp32 expects [S, N], got {tuple(logits.shape)}")
    n = int(logits.shape[-1])
    if not (1 <= k <= n):
        raise ValueError(f"top-k {k} out of range for {n} slots")
    lf = _atleast_fp32(logits)
    probs = torch.softmax(lf, dim=-1) if score == "softmax" else torch.sigmoid(lf)
    idx32 = _fast_topk_indices(probs.detach(), k, bias=bias, groups=1, as_long=False)
    gate = probs.gather(-1, idx32.long())
    if norm_topk:
        gate = gate / gate.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    return idx32, gate, probs


def load_balance_aux_loss_fp32(
    probs: torch.Tensor,
    idx_local: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """Switch / DeepSeek / GMoE load-balance aux loss `N * sum_i f_i * P_i` (`scatter_add_`, zero sync)."""
    s = int(probs.shape[0])
    if s == 0:
        return probs.new_zeros((), dtype=torch.float32)
    counts = torch.zeros(num_experts, device=probs.device, dtype=torch.float32)
    flat = idx_local.reshape(-1).long()
    counts.scatter_add_(0, flat, torch.ones(flat.numel(), device=probs.device, dtype=torch.float32))
    f = counts / float(s)
    p = probs.float().mean(dim=0)
    return float(num_experts) * (f * p).sum()


def _try_get_moe_sm103_relu2(*, require_zero_sentinel: bool = False) -> Callable[..., torch.Tensor] | None:
    """Detect `@moe-kernels`'s fused `moe_sm103` ReLU^2 op (`#842`, `#1077/#1080` sentinel support) when installed."""
    global _MOE_SM103_CACHE
    loaded, fn, supports_sentinel = _MOE_SM103_CACHE
    if not loaded:
        fn = None
        supports_sentinel = False
        try:
            from gb300_speedup_lab.gmoe_vs_latentmoe.moe_bench.kernels import expert_ops as _eo

            cand = getattr(_eo, "expert_relu2", None)
            if callable(cand):
                fn = cand
            else:
                ffn_fn = getattr(_eo, "expert_ffn", None)
                if callable(ffn_fn):
                    fn = lambda x, idx, gate, w1, w2: ffn_fn(x, idx, gate, w1, w2, act="relu2")
            comb = getattr(_eo, "combine", None)
            if fn is not None and callable(comb):
                try:
                    supports_sentinel = "offs" in inspect.signature(comb).parameters
                except Exception:
                    supports_sentinel = False
        except Exception:
            pass
        if fn is None:
            ns = getattr(torch.ops, "moe_sm103", None)
            if ns is not None and hasattr(ns, "expert_relu2"):
                fn = ns.expert_relu2
        _MOE_SM103_CACHE = (True, fn, supports_sentinel)
    if require_zero_sentinel and not supports_sentinel:
        return None
    return fn


def _zero_grad_hook(out: torch.Tensor, *inputs: torch.Tensor) -> torch.Tensor:
    """Attach zero-read autograd dependencies so empty/all-sentinel paths stay differentiable without touching NaNs."""
    if not any(t.requires_grad for t in inputs):
        return out
    zero = out.new_zeros(())
    for t in inputs:
        if t.requires_grad:
            zero = zero + t.narrow(0, 0, 0).sum().to(out.dtype)
    return out + zero


def expert_relu2_reference(
    x: torch.Tensor,
    idx: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    num_real_experts: int | None = None,
) -> torch.Tensor:
    """Exact differentiable ReLU^2 routed-expert reference (supports FP64/FP32/BF16 & 0-FLOP zero-experts).

    NOTE: Host-synchronizing fallback (uses `.tolist()` per unique active expert); use CUDA `grouped_mm`
    or `moe_sm103` on hot GPU training paths. Any entry with `idx[s, j] >= E_real` (or `< 0`) is treated
    as a paper-native zero-compute identity expert contributing literally `0` with `0` FLOPs!
    """
    s, _d_in = x.shape
    e_real = int(w1.shape[0]) if num_real_experts is None else int(num_real_experts)
    d_out = int(w2.shape[1])
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    out = torch.zeros((s, d_out), device=x.device, dtype=acc_dtype)
    if s == 0 or idx.numel() == 0 or e_real <= 0:
        return _zero_grad_hook(out.to(x.dtype), x, gate, w1, w2)
    if _is_graph_capturing_or_tracing(x):
        # #1359 [P0] #1 + #1392 [P1] #3: Static-shape, 0-sync differentiable ReLU^2 compute for `torch.compile`
        # & CUDA Graph capture! Mask `x_sk`, `w1_sel`, `w2_sel`, & `gate_eff` to finite 0.0 BEFORE both contractions
        # so sentinel routes NEVER suffer `0 * NaN` or `1e20 * 1e20 -> inf * 0 = NaN` contamination!
        k_st = int(idx.shape[1])
        idx_l = idx.long()
        valid = (idx_l >= 0) & (idx_l < e_real)
        idx_safe = idx_l.clamp(0, e_real - 1)
        flat_idx = idx_safe.reshape(-1)
        z_x = torch.zeros((), device=x.device, dtype=x.dtype)
        v_1 = valid.unsqueeze(-1)
        v_2 = valid.unsqueeze(-1).unsqueeze(-1)
        x_sk = torch.where(v_1, x.unsqueeze(1).expand(s, k_st, x.shape[1]), z_x)
        w1_sel = torch.where(
            v_2,
            w1.index_select(0, flat_idx).view(s, k_st, w1.shape[1], w1.shape[2]).to(x.dtype),
            z_x,
        )
        w2_sel = torch.where(
            v_2,
            w2.index_select(0, flat_idx).view(s, k_st, w2.shape[1], w2.shape[2]).to(x.dtype),
            z_x,
        )
        h = torch.einsum("skd,skfd->skf", x_sk, w1_sel)
        a = F.relu(h)
        a = a * a
        y_sk = torch.einsum("skf,skof->sko", a, w2_sel).to(acc_dtype)
        gate_eff = torch.where(valid, gate.to(acc_dtype), torch.zeros((), device=x.device, dtype=acc_dtype))
        y_sk = y_sk * gate_eff.unsqueeze(-1)
        acc = y_sk[:, 0]
        for j in range(1, k_st):
            acc = acc + y_sk[:, j]
        return acc.to(x.dtype)

    k = int(idx.shape[1])
    flat_idx = idx.reshape(-1).long()
    flat_gate = gate.reshape(-1).to(acc_dtype)
    flat_pos = torch.arange(s * k, device=x.device, dtype=torch.long)
    src_rows = flat_pos // k

    # Filter strictly to real experts (`0 <= e < e_real`): zero-expert picks execute 0 FLOPs!
    real_mask = (flat_idx >= 0) & (flat_idx < e_real)
    if not bool(real_mask.any()):
        return _zero_grad_hook(out.to(x.dtype), x, gate, w1, w2)

    r_idx = flat_idx[real_mask]
    r_pos = flat_pos[real_mask]
    r_src = src_rows[real_mask]
    r_gate = flat_gate[real_mask]

    # Stable sort by expert id so each active expert does ONE batched matmul,
    # then restore to original `(s, k)` slots and sum in fixed slot order `0..k-1` (#1100 [P2]!).
    order = torch.argsort(r_idx, stable=True)
    s_idx = r_idx[order]
    s_pos = r_pos[order]
    s_src = r_src[order]
    s_gate = r_gate[order]

    slot_out = torch.zeros((s * k, d_out), device=x.device, dtype=acc_dtype)
    uniq_e, counts = torch.unique_consecutive(s_idx, return_counts=True)
    pos = 0
    for e_t, cnt_t in zip(uniq_e.tolist(), counts.tolist()):
        sl = slice(pos, pos + cnt_t)
        pos += cnt_t
        rows_e = s_src[sl]
        xe = x[rows_e]
        w1e = w1[e_t].to(xe.dtype)
        w2e = w2[e_t].to(xe.dtype)
        h = F.linear(xe, w1e)
        a = F.relu(h)
        a = a * a
        ye = F.linear(a, w2e).to(acc_dtype)
        ye = ye * s_gate[sl].unsqueeze(-1)
        slot_out.index_copy_(0, s_pos[sl], ye)

    # Fixed sequential j=0..k-1 reduction matching `_combine_kernel`'s exact loop order!
    slot_3d = slot_out.view(s, k, d_out)
    for j in range(k):
        out = out + slot_3d[:, j, :]

    return out.to(x.dtype)


def expert_relu2_grouped_mm_cuda(
    x: torch.Tensor,
    idx: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    has_zero_experts: bool = False,
) -> torch.Tensor:
    """Zero-host-sync CUDA BF16 ReLU^2 routed expert op via `F.grouped_mm` + `scatter_add_`.

    When `has_zero_experts=True`, sentinel slots (`idx >= E_real` or `< 0`) sort contiguously to the
    tail past `offs[-1]` (`counts_ext` over `E_real + 1`, `offs = cumsum(counts_ext[:E_real]).int()`),
    skipping zero-expert matmul FLOPs completely with zero host syncs and zero Expert-0 pileup.
    """
    s, k = int(idx.shape[0]), int(idx.shape[1])
    if s == 0:
        return _zero_grad_hook(x.new_zeros((0, int(w2.shape[1]))), x, gate, w1, w2)
    e_real = int(w1.shape[0])
    flat = idx.reshape(-1).long()
    if has_zero_experts:
        flat = torch.where((flat >= 0) & (flat < e_real), flat, torch.full_like(flat, e_real))
        perm = torch.argsort(flat, stable=True)
        counts_ext = scatter_expert_counts(flat, e_real + 1)
        offs = torch.cumsum(counts_ext[:e_real], dim=0).to(torch.int32)
        real_col: torch.Tensor | None = (flat[perm] < e_real).unsqueeze(-1)
    else:
        perm = torch.argsort(flat, stable=True)
        counts = scatter_expert_counts(flat, e_real)
        offs = torch.cumsum(counts, dim=0).to(torch.int32)
        real_col = None
    src = perm // k
    xs = x[src]
    if real_col is not None:
        # #855 IEEE-754 guard #1: zero tail dxs in backward before x[src] scatters into x.grad!
        xs = torch.where(real_col, xs, torch.zeros_like(xs))
    h = F.grouped_mm(xs, w1.transpose(1, 2), offs=offs)
    if real_col is not None:
        # #855 IEEE-754 guard #2: mask uninitialized tail h BEFORE ReLU^2 so mul_bwd never sees 0*NaN!
        h = torch.where(real_col, h, torch.zeros_like(h))
    a = F.relu(h)
    a = a * a
    o = F.grouped_mm(a, w2.transpose(1, 2), offs=offs)
    # CroissAttn F3 + F7 (#852 [P2]): FP32 gate multiply + bitwise-deterministic fixed-k gather-sum (zero atomics!)
    inv = torch.empty(perm.numel(), device=x.device, dtype=torch.long)
    inv[perm] = torch.arange(perm.numel(), device=x.device, dtype=torch.long)
    g_sorted = gate.reshape(-1).float()[perm].unsqueeze(-1)
    if real_col is not None:
        # #855 IEEE-754 guard #3: mask uninitialized tail o.float() BEFORE `* g_sorted` so dgate never sees 0*NaN!
        o_clean = torch.where(real_col, o.float(), torch.zeros((o.shape[0], o.shape[1]), device=x.device, dtype=torch.float32))
        g_clean = torch.where(real_col, g_sorted, torch.zeros_like(g_sorted))
        o_f = o_clean * g_clean
    else:
        o_f = o.float() * g_sorted
    out = o_f[inv].view(s, k, int(w2.shape[1])).sum(dim=1)
    return out.to(x.dtype)


def expert_relu2_dispatch(
    x: torch.Tensor,
    idx: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    has_zero_experts: bool = False,
    backend: str = "auto",
) -> torch.Tensor:
    """Dispatch ReLU^2 routed experts (`moe_sm103` -> CUDA `grouped_mm` -> exact reference).

    When `has_zero_experts=True`, any slot with `idx >= w1.shape[0]` is a zero-compute identity
    expert contributing strictly `0` with `0` matmul FLOPs and `0` host syncs.
    """
    e_real = int(w1.shape[0])
    if backend == "reference" or not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16):
        return expert_relu2_reference(x, idx, gate, w1, w2, num_real_experts=e_real)

    # Cast weights to match autocast BF16/FP16 input cleanly
    w1_c = w1.to(x.dtype) if w1.dtype != x.dtype else w1
    w2_c = w2.to(x.dtype) if w2.dtype != x.dtype else w2

    # Note (#842 / #851): PyTorch `F.grouped_mm` crashes at `E >= 1024` or `E == 0` groups on CUDA;
    # require strict `0 < e_real < 1024`. `@moe-kernels`'s Triton `moe_sm103` engine handles E >= 1024 & E == 0.
    can_gmm = (x.dtype == torch.bfloat16) and hasattr(F, "grouped_mm") and (0 < e_real < 1024)

    if not has_zero_experts:
        if backend in ("auto", "moe_sm103"):
            sm103_fn = _try_get_moe_sm103_relu2()
            if sm103_fn is not None and x.dtype == torch.bfloat16:
                return sm103_fn(x, idx, gate, w1_c, w2_c)
        if backend in ("auto", "grouped_mm") and can_gmm:
            return expert_relu2_grouped_mm_cuda(x, idx, gate, w1_c, w2_c, has_zero_experts=False)
        return expert_relu2_reference(x, idx, gate, w1_c, w2_c, num_real_experts=e_real)

    # Zero-expert path on CUDA: prefer `#1077/#1080` sentinel-aware `moe_sm103::expert_relu2` (0-FLOP
    # null-expert skip, 0 host syncs, ~-130 ms / -22 GiB vs grouped_mm!), falling back to sentinel-tail
    # `grouped_mm` or exact reference. Normalize any out-of-range sentinel (`<0` or `>e_real`) to `e_real`.
    idx_s = torch.where((idx >= 0) & (idx < e_real), idx, torch.full_like(idx, e_real)).to(torch.int32)
    if backend in ("auto", "moe_sm103") and x.dtype == torch.bfloat16:
        sm103_fn = _try_get_moe_sm103_relu2(require_zero_sentinel=True)
        if sm103_fn is not None:
            return sm103_fn(x, idx_s, gate, w1_c, w2_c)
    if backend in ("auto", "grouped_mm") and can_gmm:
        return expert_relu2_grouped_mm_cuda(x, idx_s, gate, w1_c, w2_c, has_zero_experts=True)

    return expert_relu2_reference(x, idx, gate, w1_c, w2_c, num_real_experts=e_real)


# =============================================================================
# 2. Drop-In ReLU^2 Shared MLP & Routed Expert Bank Modules (`#831` §7.2 Safe)
# =============================================================================


class ReLU2SharedMLP(nn.Module):
    """Dense ReLU^2 shared expert (`fc1 -> ReLU^2 -> fc2`, bias=False).

    Uses `fc1`/`fc2` (never direct `w1`/`w2` on the outer MoE module) to preserve `#831` §7.2.
    """

    def __init__(
        self,
        d_in: int,
        d_ff: int,
        d_out: int | None = None,
        *,
        init_std: float = 0.02,
        out_std: float | None = None,
    ) -> None:
        super().__init__()
        d_out = d_in if d_out is None else d_out
        self.fc1 = nn.Linear(d_in, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_out, bias=False)
        nn.init.normal_(self.fc1.weight, std=init_std)
        nn.init.normal_(self.fc2.weight, std=init_std if out_std is None else out_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        return self.fc2(h * h)


class ReLU2RoutedExperts(nn.Module):
    """`E` ReLU^2 experts stored as contiguous 3D banks `w1 [E, d_e, d_in]` & `w2 [E, d_out, d_e]`."""

    def __init__(
        self,
        num_experts: int,
        d_in: int,
        expert_ffn: int,
        d_out: int,
        *,
        init_std: float = 0.02,
        out_std: float = 0.02,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.d_in = int(d_in)
        self.expert_ffn = int(expert_ffn)
        self.d_out = int(d_out)
        self.backend = str(backend)
        self.w1 = nn.Parameter(torch.empty(self.num_experts, self.expert_ffn, self.d_in))
        self.w2 = nn.Parameter(torch.empty(self.num_experts, self.d_out, self.expert_ffn))
        nn.init.normal_(self.w1, std=init_std)
        nn.init.normal_(self.w2, std=out_std)
        # #1262 [P1] #5: Version-keyed eval-only BF16 cache avoiding per-forward full-bank cast under autocast
        self._eval_bf16_cache: tuple[Any, ...] | None = None

    def train(self, mode: bool = True) -> ReLU2RoutedExperts:
        if mode:
            self._eval_bf16_cache = None
        return super().train(mode)

    @torch.no_grad()
    def clear_eval_bf16_cache(self) -> None:
        self._eval_bf16_cache = None

    # #1311 [P1] #1 + #1312 [P1] #1: Auto-invalidate on HexaPowerEMASWA swap_in/swap_out/blend_eval_context!
    clear_eval_filter_cache = clear_eval_bf16_cache
    invalidate_eval_filter_cache = clear_eval_bf16_cache

    def _eval_cache_key(self, dt: torch.dtype) -> tuple[Any, ...] | None:
        w1, w2 = self.w1, self.w2
        if w1.device.type == "meta" or w1.is_inference() or w2.is_inference():
            return None
        return (
            dt,
            w1.device,
            int(w1.data_ptr()),
            int(w1._version),
            int(w2.data_ptr()),
            int(w2._version),
            tuple(w1.shape),
            tuple(w2.shape),
        )

    @torch.no_grad()
    def refresh_eval_bf16_cache(self, dtype: torch.dtype = torch.bfloat16, *, force: bool = True) -> None:
        if self.w1.dtype == dtype and self.w2.dtype == dtype:
            self._eval_bf16_cache = None
            return
        key = self._eval_cache_key(dtype)
        if key is None:
            return
        if (not force) and self._eval_bf16_cache is not None and self._eval_bf16_cache[0] == key:
            return
        self._eval_bf16_cache = (
            key,
            self.w1.detach().to(dtype),
            self.w2.detach().to(dtype),
        )

    def forward(
        self,
        x: torch.Tensor,
        idx: torch.Tensor,
        gate: torch.Tensor,
        *,
        has_zero_experts: bool = False,
    ) -> torch.Tensor:
        w1, w2 = self.w1, self.w2
        target_dt: torch.dtype | None = None
        if torch.is_autocast_enabled(x.device.type):
            dt = torch.get_autocast_dtype(x.device.type)
            if x.dtype != dt:
                x = x.to(dt)
            target_dt = dt
        elif w1.dtype != x.dtype or w2.dtype != x.dtype:
            target_dt = x.dtype

        if target_dt is not None and (w1.dtype != target_dt or w2.dtype != target_dt):
            if (
                (not self.training)
                and (not torch.is_grad_enabled())
                and target_dt == torch.bfloat16
                and not _is_graph_capturing_or_tracing(x)
            ):
                key = self._eval_cache_key(target_dt)
                if key is not None:
                    cached = self._eval_bf16_cache
                    if cached is None or cached[0] != key:
                        w1_c = w1.detach().to(target_dt)
                        w2_c = w2.detach().to(target_dt)
                        self._eval_bf16_cache = (key, w1_c, w2_c)
                    else:
                        w1_c, w2_c = cached[1], cached[2]
                    w1, w2 = w1_c, w2_c
                else:
                    w1 = w1.to(target_dt) if w1.dtype != target_dt else w1
                    w2 = w2.to(target_dt) if w2.dtype != target_dt else w2
            else:
                if w1.dtype != target_dt:
                    w1 = w1.to(target_dt)
                if w2.dtype != target_dt:
                    w2 = w2.to(target_dt)
        return expert_relu2_dispatch(
            x, idx, gate, w1, w2, has_zero_experts=has_zero_experts, backend=self.backend
        )


# =============================================================================
# 3. `VideoLatentMoE` (covers `V1` FG, `V2` LatentMoE-a4, & `V2b` Aligned)
# =============================================================================


class VideoLatentMoE(nn.Module):
    """ReLU^2 Fine-Grained (`latent_dim == d_model`) & LatentMoE (`V1`, `V2`, `V2b`, `V2b_n1024`, `A1_latent_fs`).

    Maps `[..., d_model] -> [..., d_model]` with zero direct `w1`/`w2`/`w3` children.
    Supports full Frame-Subset (`LatentMoE-FS`: spatial-only selection, frame-0 prefix causality,
    eligibility-aware token bias balancing, frame-count bias, FG-aware `fs_selector`, and A3 eval hooks!).
    """

    def __init__(
        self,
        d_model: int,
        latent_dim: int,
        num_experts: int,
        top_k: int,
        expert_ffn: int,
        *,
        shared_ffn: int = 0,
        score: str = "softmax",
        norm_topk: bool = False,
        aux_coef: float = 1e-3,
        bias_rate: float = DEFAULT_SOFTMAX_BIAS_U128,
        bias_mode: str = "sign",
        init_std: float = 0.02,
        out_std: float | None = None,
        latent_norm: bool = False,
        latent_norm_affine: bool = False,
        latent_scale: float = 1.0,
        routed_scale: float = 1.0,
        router_zloss: float = 0.0,
        # LatentMoE-FS (Frame-Subset Routing, ZERO extra params!)
        frame_subset_m: int | None = None,
        frame_bias_rate: float = DEFAULT_SOFTMAX_BIAS_U128 * 0.5,
        fs_selector: str = "mean",
        fs_fg_slots: int | None = None,
        # A3 eval-only runtime hooks
        sticky_subset_k: int = 1,
        sticky_hysteresis: float = 0.0,
        eval_static_patch_tau: float = 0.0,
        expert_backend: str = "auto",
    ) -> None:
        super().__init__()
        out_std = init_std if out_std is None else out_std
        self.d_model = int(d_model)
        self.latent_dim = int(latent_dim)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.expert_ffn = int(expert_ffn)
        self.shared_ffn = int(shared_ffn)
        self.score = str(score)
        self.norm_topk = bool(norm_topk)
        self.aux_coef = float(aux_coef)
        self.bias_rate = float(bias_rate)
        self.bias_mode = _validate_bias_mode(bias_mode)
        self.has_latent = self.latent_dim != self.d_model
        self.latent_norm_affine = bool(latent_norm_affine)
        self.latent_scale = float(latent_scale)
        self.routed_scale = _validate_routed_scale(routed_scale)
        self.router_zloss = _validate_router_zloss(router_zloss)

        if frame_subset_m is not None:
            m_val = int(frame_subset_m)
            if not (self.top_k <= m_val <= self.num_experts):
                raise ValueError(
                    f"frame_subset_m={m_val} must satisfy top_k ({self.top_k}) <= M <= num_experts ({self.num_experts})"
                )
            self.frame_subset_m: int | None = m_val
        else:
            self.frame_subset_m = None
        self.frame_bias_rate = float(frame_bias_rate)
        self.fs_selector = _validate_fs_selector(fs_selector)
        self.fs_fg_slots: int | None = None if fs_fg_slots is None else int(fs_fg_slots)
        self.sticky_subset_k = int(sticky_subset_k)
        self.sticky_hysteresis = float(sticky_hysteresis)
        self.eval_static_patch_tau = float(eval_static_patch_tau)
        self._ctx_num_frames: int | None = None
        self._ctx_num_prefix: int = 0
        self._ctx_prompt_cue: torch.Tensor | None = None
        self._ctx_valid_frame_mask: torch.Tensor | None = None

        self.router = nn.Linear(self.d_model, self.num_experts, bias=False)
        nn.init.normal_(self.router.weight, std=init_std)
        if self.has_latent:
            self.down = nn.Linear(self.d_model, self.latent_dim, bias=False)
            self.up = nn.Linear(self.latent_dim, self.d_model, bias=False)
            nn.init.normal_(self.down.weight, std=self.d_model ** -0.5)
            nn.init.normal_(self.up.weight, std=self.latent_dim ** -0.5)
        self.latent_norm = (
            nn.RMSNorm(self.latent_dim, eps=1e-6, elementwise_affine=self.latent_norm_affine)
            if (latent_norm and self.has_latent)
            else None
        )
        self.experts = ReLU2RoutedExperts(
            self.num_experts,
            self.latent_dim,
            self.expert_ffn,
            self.latent_dim,
            init_std=init_std,
            out_std=out_std,
            backend=expert_backend,
        )
        self.shared = (
            ReLU2SharedMLP(self.d_model, self.shared_ffn, init_std=init_std, out_std=out_std)
            if self.shared_ffn > 0
            else None
        )
        self.register_buffer("route_bias", torch.zeros(self.num_experts), persistent=True)
        if self.frame_subset_m is not None:
            self.register_buffer("frame_route_bias", torch.zeros(self.num_experts), persistent=True)
        else:
            self.register_buffer("frame_route_bias", None, persistent=False)
        if self.frame_subset_m is not None and self.fs_selector in _UNION_FS_SELECTORS:
            self.register_buffer("fg_frame_route_bias", torch.zeros(self.num_experts), persistent=True)
        else:
            self.register_buffer("fg_frame_route_bias", None, persistent=False)

        self.aux_loss: torch.Tensor | None = None
        self.last_counts: torch.Tensor | None = None
        self.last_real_counts: torch.Tensor | None = None
        self.last_frame_counts: torch.Tensor | None = None
        self.last_bg_frame_counts: torch.Tensor | None = None
        self.last_fg_frame_counts: torch.Tensor | None = None
        self.last_eligible_counts: torch.Tensor | None = None
        self._pending_counts: torch.Tensor | None = None
        self._pending_frame_counts: torch.Tensor | None = None
        self._pending_fg_frame_counts: torch.Tensor | None = None
        self._pending_eligible_counts: torch.Tensor | None = None
        self.last_subset_miss_rate: torch.Tensor | None = None
        self.last_subset_miss_rate_fg: torch.Tensor | None = None
        self.last_subset_miss_rate_bg: torch.Tensor | None = None
        self.last_token_subset_miss: torch.Tensor | None = None
        self.last_subset_churn: torch.Tensor | None = None
        self.last_static_reuse_frac: torch.Tensor | None = None
        self.last_mean_pmax: torch.Tensor | None = None
        self.last_router_entropy: torch.Tensor | None = None
        self.last_latent_rms: torch.Tensor | None = None
        # #1262 [P1] #3 + #1359 [P0] #3: Per-invocation `(T, R, q_t, vfm)` store for checkpoint replay
        self._ckpt_ctx_cache: _CkptContextStore = _CkptContextStore()

    def __deepcopy__(self, memo: dict[int, Any]) -> "VideoLatentMoE":
        # #1359 [P1] #3: Clear transient non-leaf `aux_loss` before deepcopy so post-training clones never crash!
        saved_aux = self.aux_loss
        self.aux_loss = None
        try:
            cls = self.__class__
            clone = cls.__new__(cls)
            memo[id(self)] = clone
            for k, v in self.__dict__.items():
                if k == "aux_loss":
                    setattr(clone, k, None)
                else:
                    setattr(clone, k, copy.deepcopy(v, memo))
            return clone
        finally:
            self.aux_loss = saved_aux

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        # #909 [P2] & #1100 [P2]: Keep loss-free routing biases strictly FP32 WITHOUT BF16 rounding on `.bfloat16()`!
        orig_rb = self.route_bias
        orig_frb = self.frame_route_bias
        orig_fgb = self.fg_frame_route_bias
        super()._apply(fn, recurse=recurse)
        for attr, orig_b in (("route_bias", orig_rb), ("frame_route_bias", orig_frb), ("fg_frame_route_bias", orig_fgb)):
            cur = getattr(self, attr, None)
            if cur is not None and cur.dtype != torch.float32:
                target_dev = cur.device
                if orig_b is not None and orig_b.device.type != "meta" and target_dev.type != "meta":
                    setattr(self, attr, orig_b.to(device=target_dev, dtype=torch.float32))
                else:
                    setattr(self, attr, cur.float())
        return self

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # #1054/#1100 [P2]: Accept ONLY exact unit-valued `latent_norm.weight` (in ckpt dtype) when `latent_norm_affine=False`.
        if self.latent_norm is not None and self.latent_norm.weight is None:
            k = prefix + "latent_norm.weight"
            w = state_dict.get(k)
            if (
                isinstance(w, torch.Tensor)
                and w.device.type != "meta"
                and tuple(w.shape) == (self.latent_dim,)
                and torch.equal(w.detach(), torch.ones_like(w.detach()))
            ):
                state_dict.pop(k)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def set_frame_context(self, *, num_frames: int | None = None, num_prefix: int = 0) -> None:
        self._ctx_num_frames = None if num_frames is None else int(num_frames)
        self._ctx_num_prefix = int(num_prefix)

    def set_prompt_cue(self, prompt_cue: torch.Tensor | None) -> None:
        """Attach detached per-patch warped-prompt correspondence cue `[B, T, N_frame]` for FG-aware FS."""
        self._ctx_prompt_cue = None if prompt_cue is None else prompt_cue.detach()

    def set_valid_frame_mask(self, valid_frame_mask: torch.Tensor | None) -> None:
        """Attach detached `[B, T]` bool mask of valid frames for aux/z-loss masking (`#1359 [P1] #7b`)."""
        self._ctx_valid_frame_mask = None if valid_frame_mask is None else valid_frame_mask.detach().to(torch.bool)

    def set_a3_eval_options(
        self,
        *,
        sticky_subset_k: int = 1,
        sticky_hysteresis: float = 0.0,
        eval_static_patch_tau: float = 0.0,
    ) -> None:
        self.sticky_subset_k = int(sticky_subset_k)
        self.sticky_hysteresis = float(sticky_hysteresis)
        self.eval_static_patch_tau = float(eval_static_patch_tau)

    @torch.no_grad()
    def clear_pending_bias_counts(self) -> None:
        self._pending_counts = None
        self._pending_frame_counts = None
        self._pending_fg_frame_counts = None
        self._pending_eligible_counts = None

    @torch.no_grad()
    def update_bias(
        self,
        counts: torch.Tensor | None = None,
        frame_counts: torch.Tensor | None = None,
        eligible_counts: torch.Tensor | None = None,
        fg_frame_counts: torch.Tensor | None = None,
    ) -> None:
        c = self._pending_counts if counts is None else counts
        elig = self._pending_eligible_counts if eligible_counts is None else eligible_counts
        fc = self._pending_frame_counts if frame_counts is None else frame_counts
        fgc = self._pending_fg_frame_counts if fg_frame_counts is None else fg_frame_counts
        self.clear_pending_bias_counts()
        is_prop = self.bias_mode == "prop"

        if self.bias_rate > 0.0 and c is not None:
            if self.frame_subset_m is not None and elig is not None:
                c_active = (c > 0).any(dim=-1, keepdim=True)
                update_lossfree_bias_eligible(
                    self.route_bias,
                    c,
                    elig,
                    self.bias_rate,
                    active_mask=c_active,
                    proportional=is_prop,
                    top_k=self.top_k,
                )
            elif is_prop:
                update_lossfree_bias_prop(self.route_bias, c, self.bias_rate)
            else:
                update_lossfree_bias_uniform(self.route_bias, c, self.bias_rate)

        if self.frame_route_bias is not None and self.frame_bias_rate > 0.0 and fc is not None:
            if is_prop:
                update_lossfree_bias_prop(self.frame_route_bias, fc, self.frame_bias_rate)
            else:
                update_lossfree_bias_uniform(self.frame_route_bias, fc, self.frame_bias_rate)

        if self.fg_frame_route_bias is not None and self.frame_bias_rate > 0.0 and fgc is not None:
            # #1262 [P2] #2: Exclude experts already chosen by BG (`bg_sel = fc`) from FG eligibility!
            if fc is not None and self.frame_subset_m is not None and self.frame_subset_m > 1:
                m_fg_raw = max(1, self.frame_subset_m // 4) if self.fs_fg_slots is None else int(self.fs_fg_slots)
                m_fg = min(max(m_fg_raw, 1), self.frame_subset_m - 1)
                tot_frames = fgc.sum(dim=-1, keepdim=True) // max(m_fg, 1)
                fg_elig = (tot_frames - fc).clamp_min(0)
                update_lossfree_bias_eligible(
                    self.fg_frame_route_bias,
                    fgc,
                    fg_elig,
                    self.frame_bias_rate,
                    active_mask=(fgc > 0).any(dim=-1, keepdim=True),
                    proportional=is_prop,
                    top_k=m_fg,
                )
            elif is_prop:
                update_lossfree_bias_prop(self.fg_frame_route_bias, fgc, self.frame_bias_rate)
            else:
                update_lossfree_bias_uniform(self.fg_frame_route_bias, fgc, self.frame_bias_rate)

    def _route_frame_subset(
        self,
        probs_all: torch.Tensor,  # [B, R + T*N_frame, E] FP32
        *,
        B: int,
        T: int,
        N_frame: int,
        R: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact `LatentMoE-FS` frame-local causal routing (`#1197/#1199`: spatial-only, frame-0 prefix, eligibility-aware)."""
        assert self.frame_subset_m is not None
        M = self.frame_subset_m
        E = self.num_experts
        dev = probs_all.device
        L_tot = int(probs_all.shape[1])

        if B == 0 or L_tot == 0 or N_frame == 0:
            empty_idx = torch.zeros((B, L_tot, self.top_k), device=dev, dtype=torch.int32)
            # #1312 [P1] #4: Keep `empty_gate` connected to `probs_all -> logits -> router` for DDP grad sync!
            empty_gate = probs_all[..., : self.top_k] * 0.0
            zero_fc = torch.zeros((E,), device=dev, dtype=torch.int64)
            zero_ec = torch.zeros((E,), device=dev, dtype=torch.int64)
            zero_sc = probs_all.new_zeros((), dtype=torch.float32)
            self.last_token_subset_miss = torch.empty((B, T, N_frame), device=dev, dtype=torch.float32)
            self.last_subset_miss_rate_fg = None
            self.last_subset_miss_rate_bg = None
            if self.fg_frame_route_bias is not None:
                self.last_bg_frame_counts = zero_fc
                self.last_fg_frame_counts = zero_fc.clone()
            else:
                self.last_bg_frame_counts = None
                self.last_fg_frame_counts = None
            return empty_idx, empty_gate, zero_fc, zero_ec, zero_sc, zero_sc

        probs_sp = probs_all[:, R:, :].reshape(B, T, N_frame, 1, E)  # G=1
        c_bias_2d = (
            self.frame_route_bias.detach().float().view(1, E)
            if (self.frame_route_bias is not None and self.frame_bias_rate > 0.0)
            else None
        )
        c_fg_bias_2d = (
            self.fg_frame_route_bias.detach().float().view(1, E)
            if (self.fg_frame_route_bias is not None and self.frame_bias_rate > 0.0)
            else None
        )
        A, A_bg, A_fg = _select_frame_subset_indices(
            probs_sp.detach(),
            M,
            c_bias_2d=c_bias_2d,
            c_fg_bias_2d=c_fg_bias_2d,
            fs_selector=self.fs_selector,
            fs_fg_slots=self.fs_fg_slots,
            prompt_cue=self._ctx_prompt_cue,
            sticky_subset_k=self.sticky_subset_k,
            sticky_hysteresis=self.sticky_hysteresis,
            training=self.training,
        )  # [B, T, 1, M]
        A_3d = A.squeeze(2)  # [B, T, M]

        # #1409 [P1] #1: Weight frame/BG/FG/eligible scatter counts strictly by `valid_frame_mask` (0 syncs)!
        vfm_raw = self._ctx_valid_frame_mask
        vf = (
            vfm_raw.detach().to(device=dev, dtype=torch.int64)
            if (vfm_raw is not None and vfm_raw.ndim == 2 and tuple(vfm_raw.shape) == (B, T))
            else None
        )
        w_a = vf.unsqueeze(-1).expand_as(A_3d) if vf is not None else None
        frame_counts = scatter_expert_counts(A_3d.reshape(-1), E, weights=w_a)  # [E]
        bg_frame_counts = (
            scatter_expert_counts(
                A_bg.squeeze(2).reshape(-1),
                E,
                weights=(vf.unsqueeze(-1).expand_as(A_bg.squeeze(2)) if vf is not None else None),
            )
            if A_bg is not None
            else None
        )
        fg_frame_counts = (
            scatter_expert_counts(
                A_fg.squeeze(2).reshape(-1),
                E,
                weights=(vf.unsqueeze(-1).expand_as(A_fg.squeeze(2)) if vf is not None else None),
            )
            if A_fg is not None
            else None
        )
        eligible_counts = frame_counts * int(N_frame)
        if R > 0:
            w_f0 = vf[:, 0:1].unsqueeze(-1).expand_as(A_3d[:, 0:1]) if vf is not None else None
            f0_counts = scatter_expert_counts(A_3d[:, 0:1].reshape(-1), E, weights=w_f0)
            eligible_counts = eligible_counts + f0_counts * int(R)

        with torch.no_grad():
            unrestricted_top1 = probs_sp.squeeze(3).argmax(dim=-1, keepdim=True)  # [B, T, N_frame, 1]
            in_subset = (unrestricted_top1 == A_3d.unsqueeze(2)).any(dim=-1)  # [B, T, N_frame]
            token_miss = (~in_subset).float()  # [B, T, N_frame]
            subset_miss_rate = token_miss.mean()
            miss_fg: torch.Tensor | None = None
            miss_bg: torch.Tensor | None = None
            if self._ctx_prompt_cue is not None and tuple(self._ctx_prompt_cue.shape) == (B, T, N_frame):
                q_f = self._ctx_prompt_cue.detach().to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)
                fg_m = (q_f >= 0.5).float()
                bg_m = (q_f <= 0.05).float()
                fg_cnt = fg_m.sum()
                bg_cnt = bg_m.sum()
                nan_s = torch.full((), float("nan"), device=dev, dtype=torch.float32)
                miss_fg = torch.where(fg_cnt > 0.0, (token_miss * fg_m).sum() / fg_cnt.clamp_min(1.0), nan_s)
                miss_bg = torch.where(bg_cnt > 0.0, (token_miss * bg_m).sum() / bg_cnt.clamp_min(1.0), nan_s)
            if T > 1:
                kept = (A_3d[:, 1:, :, None] == A_3d[:, :-1, None, :]).any(dim=-1)  # [B, T-1, M]
                subset_churn = 1.0 - kept.float().mean()
            else:
                subset_churn = probs_all.new_zeros((), dtype=torch.float32)

        # Sort cand_A ascending by expert ID for deterministic lowest-ID tie-breaking!
        cand_A = torch.sort(A_3d, dim=-1).values  # [B, T, M]
        b_tok = (
            self.route_bias.detach().float().view(1, 1, E).expand(B, T, E).gather(-1, cand_A)
            if self.bias_rate > 0.0
            else None
        )  # [B, T, M]

        cand_sp = cand_A.unsqueeze(2).expand(B, T, N_frame, M)
        p_sp_sub = probs_sp.squeeze(3).gather(-1, cand_sp)  # [B, T, N_frame, M]
        sel_sp = p_sp_sub.detach() if b_tok is None else (p_sp_sub.detach() + b_tok.unsqueeze(2))
        loc_sp = _fast_topk_indices(sel_sp, self.top_k, bias=None, groups=1, as_long=True)  # [B, T, N_frame, k]
        idx_sp = cand_sp.gather(-1, loc_sp).reshape(B, T * N_frame, self.top_k)
        gate_sp = p_sp_sub.gather(-1, loc_sp).reshape(B, T * N_frame, self.top_k)

        if R > 0:
            probs_pre = probs_all[:, :R, :]  # [B, R, E]
            cand_pre = cand_A[:, 0:1, :].expand(B, R, M)
            p_pre_sub = probs_pre.gather(-1, cand_pre)
            sel_pre = p_pre_sub.detach() if b_tok is None else (p_pre_sub.detach() + b_tok[:, 0:1, :])
            loc_pre = _fast_topk_indices(sel_pre, self.top_k, bias=None, groups=1, as_long=True)
            idx_pre = cand_pre.gather(-1, loc_pre)
            gate_pre = p_pre_sub.gather(-1, loc_pre)
            idx_full = torch.cat([idx_pre, idx_sp], dim=1)
            gate = torch.cat([gate_pre, gate_sp], dim=1)
        else:
            idx_full = idx_sp
            gate = gate_sp

        if self.norm_topk:
            gate = gate / gate.sum(dim=-1, keepdim=True).clamp_min(1e-20)

        self.last_token_subset_miss = token_miss.detach()
        self.last_subset_miss_rate_fg = None if miss_fg is None else miss_fg.detach()
        self.last_subset_miss_rate_bg = None if miss_bg is None else miss_bg.detach()
        self.last_bg_frame_counts = None if bg_frame_counts is None else bg_frame_counts.detach()
        self.last_fg_frame_counts = None if fg_frame_counts is None else fg_frame_counts.detach()
        return idx_full.to(torch.int32), gate, frame_counts, eligible_counts, subset_miss_rate, subset_churn

    def forward(
        self,
        x: torch.Tensor,
        *,
        num_frames: int | None = None,
        num_prefix: int | None = None,
    ) -> torch.Tensor:
        # #1359 [P1] #4: Reject reentrant checkpointing with aux/z-loss BEFORE mutating any state or `_pending_counts`!
        if (
            self.training
            and (self.aux_coef > 0.0 or self.router_zloss > 0.0)
            and x.numel() > 0
            and (not torch.is_grad_enabled())
            and _in_reentrant_ckpt_forward()
        ):
            raise RuntimeError(
                "VideoLatentMoE with aux_coef > 0 or router_zloss > 0 requires use_reentrant=False "
                "activation checkpointing (reentrant checkpoint runs forward under no_grad and drops aux/z-loss grads)."
            )

        orig_shape = x.shape
        # #1262 [P1] #3 + #1311 [P1] #3 + #1359 [P0] #3: Bind `(T, R, q_t, vfm)` per checkpoint invocation!
        in_blk_ctx = int(getattr(self, "_in_blk_ckpt_ctx", 0)) > 0
        prev_ctx = (
            self._ctx_num_frames,
            self._ctx_num_prefix,
            self._ctx_prompt_cue,
            self._ctx_valid_frame_mask,
        )
        restored_ctx = False
        if (not in_blk_ctx) and (self.training or torch.is_grad_enabled() or _is_backward_recompute()):
            is_rec, ck_owner, ck_pass = _get_active_ckpt_invocation()
            if ck_owner is not None:
                if is_rec:
                    saved_ctx = self._ckpt_ctx_cache.replay(ck_owner, ck_pass)
                    if saved_ctx is not None:
                        c_t, c_r, c_q, c_vfm = saved_ctx
                        self._ctx_num_frames = c_t
                        self._ctx_num_prefix = c_r
                        self._ctx_prompt_cue = c_q
                        self._ctx_valid_frame_mask = c_vfm
                        restored_ctx = True
                else:
                    eff_t = self._ctx_num_frames if num_frames is None else int(num_frames)
                    eff_r = self._ctx_num_prefix if num_prefix is None else int(num_prefix)
                    self._ckpt_ctx_cache.record(
                        ck_owner, (eff_t, eff_r, self._ctx_prompt_cue, self._ctx_valid_frame_mask)
                    )

        try:
            need_geom = (
                self.frame_subset_m is not None
                or ((not self.training) and self.eval_static_patch_tau > 0.0)
                or (self._ctx_valid_frame_mask is not None)
            )
            if need_geom:
                B, T, N_frame, R = _resolve_moe_frame_geometry(
                    x,
                    ctx_num_frames=self._ctx_num_frames,
                    ctx_num_prefix=self._ctx_num_prefix,
                    num_frames=num_frames,
                    num_prefix=num_prefix,
                    cls_name="VideoLatentMoE",
                )
                L_tot = R + T * N_frame
                t_tot = B * L_tot
                flat = x.reshape(t_tot, orig_shape[-1])
            else:
                B, T, N_frame, R, L_tot = 1, 1, 0, 0, 0
                flat = x.reshape(-1, orig_shape[-1])
                t_tot = int(flat.shape[0])

            tok_valid = _build_valid_token_mask(
                self._ctx_valid_frame_mask,
                B=B,
                T=T,
                N_frame=N_frame,
                R=R,
                t_tot=t_tot,
                device=x.device,
            )
            # #1392 [P1] #5a + #1423 [P1]: Zero masked-out padding rows BEFORE router, down/experts, eval static-patch,
            # AND shared FFN so invalid-frame NaNs never leak `0.0 * NaN` grads into ANY parameter!
            flat_in = (
                torch.where(tok_valid.unsqueeze(-1), flat, torch.zeros((), device=flat.device, dtype=flat.dtype))
                if tok_valid is not None
                else flat
            )
            with torch.amp.autocast(x.device.type, enabled=False):
                logits = tf32_router_linear(flat_in, self.router.weight)

            if self.frame_subset_m is not None:
                lf = _atleast_fp32(logits)
                probs = torch.softmax(lf, dim=-1) if self.score == "softmax" else torch.sigmoid(lf)
                probs_3d = probs.reshape(B, L_tot, self.num_experts)
                idx_3d, gate_3d, frame_counts, eligible_counts, miss_rate, churn = self._route_frame_subset(
                    probs_3d, B=B, T=T, N_frame=N_frame, R=R
                )
                idx = idx_3d.reshape(t_tot, self.top_k)
                gate = gate_3d.reshape(t_tot, self.top_k)
                self.last_frame_counts = frame_counts.detach()
                self.last_eligible_counts = eligible_counts.detach()
                self.last_subset_miss_rate = miss_rate.detach()
                self.last_subset_churn = churn.detach()
            else:
                idx, gate, probs = topk_route_fp32(
                    logits,
                    self.top_k,
                    self.route_bias if self.bias_rate > 0.0 else None,
                    score=self.score,
                    norm_topk=self.norm_topk,
                )
                self.last_frame_counts = None
                self.last_bg_frame_counts = None
                self.last_fg_frame_counts = None
                self.last_eligible_counts = None
                self.last_subset_miss_rate = None
                self.last_subset_miss_rate_fg = None
                self.last_subset_miss_rate_bg = None
                self.last_token_subset_miss = None
                self.last_subset_churn = None

            if self.routed_scale != 1.0:
                gate = gate * self.routed_scale

            lat = self.down(flat_in) if self.has_latent else flat_in
            if self.latent_norm is not None:
                ldt = lat.dtype
                with torch.amp.autocast(x.device.type, enabled=False):
                    lf_lat = _atleast_fp32(lat)
                    w_ln = (
                        self.latent_norm.weight.to(lf_lat.dtype)
                        if self.latent_norm.weight is not None
                        else None
                    )
                    lat = F.rms_norm(
                        lf_lat,
                        (self.latent_dim,),
                        w_ln,
                        self.latent_norm.eps,
                    ).to(ldt)
            if self.latent_scale != 1.0:
                lat = lat * self.latent_scale
            with torch.no_grad():
                if self.has_latent:
                    self.last_latent_rms = (
                        lat.detach().float().pow(2).mean().sqrt()
                        if lat.numel() > 0
                        else lat.new_zeros((), dtype=torch.float32)
                    )
                else:
                    self.last_latent_rms = None

            if (not self.training) and self.eval_static_patch_tau > 0.0 and T > 1 and N_frame > 0:
                x_sp = flat_in.view(B, L_tot, self.d_model)[:, R:].view(B, T, N_frame, self.d_model)
                tau = float(self.eval_static_patch_tau)
                is_static = torch.zeros((B, T, N_frame), device=x.device, dtype=torch.bool)
                for f in range(1, T):
                    diff = (x_sp[:, f].float() - x_sp[:, f - 1].float()).norm(dim=-1)
                    denom = x_sp[:, f - 1].float().norm(dim=-1).clamp_min(1e-6)
                    is_static[:, f] = (diff / denom) < tau
                if _is_graph_capturing_or_tracing(x):
                    # #1262 [P2] #7: Static-shape path under FakeTensor/compile/CUDAGraph (no `.nonzero()`!)
                    y_all = self.experts(lat, idx, gate, has_zero_experts=False)
                    y_routed = self.up(y_all) if self.has_latent else y_all
                else:
                    tok_active = torch.ones((B, L_tot), device=x.device, dtype=torch.bool)
                    tok_active[:, R:] = (~is_static).reshape(B, T * N_frame)
                    act_idx = tok_active.reshape(t_tot).nonzero(as_tuple=False).squeeze(-1)
                    y_act = self.experts(lat[act_idx], idx[act_idx], gate[act_idx], has_zero_experts=False)
                    y_act = self.up(y_act) if self.has_latent else y_act
                    y_routed = torch.zeros((t_tot, self.d_model), device=x.device, dtype=y_act.dtype)
                    y_routed[act_idx] = y_act
                y_4d = y_routed.view(B, L_tot, self.d_model)
                y_sp = y_4d[:, R:].reshape(B, T, N_frame, self.d_model).clone()
                for f in range(1, T):
                    y_sp[:, f] = torch.where(is_static[:, f].unsqueeze(-1), y_sp[:, f - 1], y_sp[:, f])
                y_4d[:, R:] = y_sp.reshape(B, T * N_frame, self.d_model)
                y = y_4d.view(t_tot, self.d_model)
                self.last_static_reuse_frac = is_static[:, 1:].float().mean().detach()
            else:
                y = self.experts(lat, idx, gate, has_zero_experts=False)
                y = self.up(y) if self.has_latent else y
                self.last_static_reuse_frac = None

            if self.shared is not None:
                y = y + self.shared(flat_in)

            # #1409 [P1] #1: Exclude masked-out padded frames from `counts` / `_pending_counts`!
            w_tok_c = tok_valid.to(torch.int64).unsqueeze(-1).expand_as(idx) if tok_valid is not None else None
            counts = scatter_expert_counts(idx, self.num_experts, weights=w_tok_c)
            self.last_counts = counts.detach()
            self.last_real_counts = self.last_counts
            if _should_accumulate_pending_counts(self.training, x):
                c_det = counts.detach()
                if self._pending_counts is None or self._pending_counts.device != c_det.device:
                    self._pending_counts = c_det.clone()
                else:
                    self._pending_counts.add_(c_det)
                fc_for_bias = self.last_bg_frame_counts if self.last_bg_frame_counts is not None else self.last_frame_counts
                if fc_for_bias is not None:
                    if self._pending_frame_counts is None or self._pending_frame_counts.device != fc_for_bias.device:
                        self._pending_frame_counts = fc_for_bias.clone()
                    else:
                        self._pending_frame_counts.add_(fc_for_bias)
                if self.last_fg_frame_counts is not None:
                    fgc_det = self.last_fg_frame_counts
                    if self._pending_fg_frame_counts is None or self._pending_fg_frame_counts.device != fgc_det.device:
                        self._pending_fg_frame_counts = fgc_det.clone()
                    else:
                        self._pending_fg_frame_counts.add_(fgc_det)
                if self.last_eligible_counts is not None:
                    ec_det = self.last_eligible_counts
                    if self._pending_eligible_counts is None or self._pending_eligible_counts.device != ec_det.device:
                        self._pending_eligible_counts = ec_det.clone()
                    else:
                        self._pending_eligible_counts.add_(ec_det)
            with torch.no_grad():
                pf = probs.detach().float()
                self.last_mean_pmax = pf.max(dim=-1).values.mean() if pf.numel() > 0 else pf.new_zeros(())
                self.last_router_entropy = (
                    -(pf * pf.clamp_min(1e-20).log()).sum(dim=-1).mean() if pf.numel() > 0 else pf.new_zeros(())
                )
            if self.training and (self.aux_coef > 0.0 or self.router_zloss > 0.0) and logits.numel() > 0:
                if tok_valid is not None:
                    w_f = tok_valid.to(torch.float32)
                    n_valid = w_f.sum()
                    denom_valid = n_valid.clamp_min(1.0)
                    if self.aux_coef > 0.0:
                        c_valid = torch.zeros((self.num_experts,), device=idx.device, dtype=torch.float32)
                        c_valid.scatter_add_(
                            0,
                            idx.reshape(-1).long(),
                            w_f.unsqueeze(-1).expand_as(idx).reshape(-1),
                        )
                        f_valid = c_valid / denom_valid
                        p_valid = (probs.float() * w_f.unsqueeze(-1)).sum(dim=0) / denom_valid
                        aux_raw = torch.where(
                            n_valid > 0.0,
                            float(self.num_experts) * (f_valid * p_valid).sum(),
                            probs.new_zeros(()),
                        )
                        aux_tot = self.aux_coef * aux_raw
                    else:
                        aux_tot = probs.new_zeros(())
                    if self.router_zloss > 0.0:
                        lse_centered = torch.logsumexp(logits.float(), dim=-1) - math.log(float(self.num_experts))
                        z_mean = (lse_centered.square() * w_f).sum() / denom_valid
                        z_loss = torch.where(n_valid > 0.0, self.router_zloss * z_mean, probs.new_zeros(()))
                        aux_tot = aux_tot + z_loss
                else:
                    aux_tot = (
                        self.aux_coef * load_balance_aux_loss_fp32(probs, idx, self.num_experts)
                        if self.aux_coef > 0.0
                        else probs.new_zeros(())
                    )
                    if self.router_zloss > 0.0:
                        # #1319/#1321: N-centered z-loss `mean((lse - ln(N_router))^2)` is 0 at uniform logits
                        # across any router width (no ln(N)^2 distortion between 256-way and 1024-way routers).
                        lse_centered = torch.logsumexp(logits.float(), dim=-1) - math.log(float(self.num_experts))
                        z_loss = self.router_zloss * lse_centered.square().mean()
                        aux_tot = aux_tot + z_loss
                self.aux_loss = aux_tot
            else:
                self.aux_loss = probs.new_zeros(())
            return y.reshape(orig_shape)
        finally:
            if restored_ctx:
                (
                    self._ctx_num_frames,
                    self._ctx_num_prefix,
                    self._ctx_prompt_cue,
                    self._ctx_valid_frame_mask,
                ) = prev_ctx


# =============================================================================
# 4. `VideoGroupedMoE` (covers `V3`, `V3_n256`, `A1` GMoE-FS, `A2` Zero, `A3` Eval, `V5_g8`)
# =============================================================================


class VideoGroupedMoE(nn.Module):
    """Grouped MoE (arXiv:2611.36205) for Video sVOS with `GMoE-FS` (`A1`), Zero-Experts (`A2`), & `A3`.

    Paper-exact GMoE parameterization:
      - `z = RMSNorm(W_proj x) * sqrt(G)` split into `G` groups of `d_sub = d_model // G`.
      - Per-group FP32 routers `router_w [G, N'_total, d_sub]` (`N'_total = N'_ffn + N'_zero`).
      - `W_merge ~ N(0, 1/d_model)`, `aux_coef = aux_coef_base / sqrt(G)`, per-group loss-free bias `b_g`.
    `A1` (`GMoE-FS`, `frame_subset_m = M`, ZERO extra parameters):
      - Strictly frame-local causal affinity `P_bar_{b,f,g} = mean_{t in frame f} p_{b,t,g}`.
      - Frame subset `A_{b,f,g} = TopM(P_bar_{b,f,g} + c_g, M)` (`c_g` = frame-level loss-free bias).
      - Token `TopK(k')` restricted strictly inside `A_{b,f,g}`; gates remain unnormalized `p`.
      - `R` prefix register tokens (if present on `[B, R + T*N_frame, D]`) use Frame 0's subset
        `A_{b,0,g}` (100% causal & streaming-exact for `T=1`!).
    `A2` (Paper-Native Zero-Experts, `num_zero_experts > 0`):
      - Slots `[0, N'_ffn)` are real FFN experts; slots `[N'_ffn, N'_ffn + N'_zero)` are zero-compute
        identity experts (never allocated in `experts.{w1,w2}`, 0 output, target-aware bias balancing
        targeting `target_nonzero` of `k'` real picks per token!).
      - Records detached per-token `last_token_zero_frac` for `fg` vs `bg` vs `boundary` diagnostics.
    `A3` (Eval-only inference ablations, zero training cost):
      - `sticky_subset_k > 1`: causally re-selects `A` every `K` frames with optional `sticky_hysteresis`.
      - `eval_static_patch_tau > 0`: causally reuses frame `f-1`'s routed expert output on static patches.
    """

    def __init__(
        self,
        d_model: int,
        groups: int,
        experts_per_group: int,
        top_k: int,
        expert_ffn: int,
        *,
        shared_ffn: int = 0,
        score: str = "softmax",
        norm_topk: bool = False,
        aux_coef_base: float = 1e-3,
        bias_rate: float = DEFAULT_SOFTMAX_BIAS_U128,
        bias_mode: str = "sign",
        init_std: float = 0.02,
        out_std: float | None = None,
        forward_scale: bool = True,
        inner_norm: bool = True,
        norm_affine: bool = False,
        merge_init: bool = True,
        recalibrate_aux: bool = True,
        # A1: GMoE-FS (Frame-Subset Routing, ZERO extra params!)
        frame_subset_m: int | None = None,
        frame_bias_rate: float = DEFAULT_SOFTMAX_BIAS_U128 * 0.5,
        fs_selector: str = "mean",
        fs_fg_slots: int | None = None,
        # A2: Paper-Native Zero-Experts
        num_zero_experts: int = 0,
        target_nonzero: float | None = None,
        zero_expert_mode: str = "zero",
        routed_scale: float = 1.0,
        router_zloss: float = 0.0,
        # A3: Eval-only inference hooks
        sticky_subset_k: int = 1,
        sticky_hysteresis: float = 0.0,
        eval_static_patch_tau: float = 0.0,
        expert_backend: str = "auto",
    ) -> None:
        super().__init__()
        if d_model % groups != 0:
            raise ValueError(f"d_model={d_model} must be divisible by groups={groups}")
        if num_zero_experts < 0:
            raise ValueError(f"num_zero_experts must be >= 0, got {num_zero_experts}")

        out_std = init_std if out_std is None else out_std
        self.d_model = int(d_model)
        self.groups = int(groups)
        self.d_sub = self.d_model // self.groups
        self.n_real = int(experts_per_group)
        self.n_zero = int(num_zero_experts)
        self.n_total = self.n_real + self.n_zero
        self.top_k = int(top_k)
        self.expert_ffn = int(expert_ffn)
        self.shared_ffn = int(shared_ffn)
        self.score = str(score)
        self.norm_topk = bool(norm_topk)
        self.aux_coef = float(aux_coef_base) / math.sqrt(self.groups) if recalibrate_aux else float(aux_coef_base)
        self.bias_rate = float(bias_rate)
        self.bias_mode = _validate_bias_mode(bias_mode)
        self.scale = math.sqrt(self.groups) if forward_scale else 1.0

        if frame_subset_m is not None:
            m_val = int(frame_subset_m)
            if not (self.top_k <= m_val <= self.n_real):
                raise ValueError(
                    f"frame_subset_m={m_val} must satisfy top_k ({self.top_k}) <= M <= n_real ({self.n_real})"
                )
            self.frame_subset_m: int | None = m_val
        else:
            self.frame_subset_m = None
        self.frame_bias_rate = float(frame_bias_rate)
        self.fs_selector = _validate_fs_selector(fs_selector)
        self.fs_fg_slots: int | None = None if fs_fg_slots is None else int(fs_fg_slots)
        self.target_nonzero: float | None = (
            float(target_nonzero) if target_nonzero is not None else (
                float(self.top_k) * (self.n_real / max(self.n_total, 1)) if self.n_zero > 0 else None
            )
        )
        self.zero_expert_mode = _validate_zero_expert_mode(zero_expert_mode)
        self.routed_scale = _validate_routed_scale(routed_scale)
        self.router_zloss = _validate_router_zloss(router_zloss)

        # A3 eval-only runtime knobs
        self.sticky_subset_k = int(sticky_subset_k)
        self.sticky_hysteresis = float(sticky_hysteresis)
        self.eval_static_patch_tau = float(eval_static_patch_tau)

        # Frame-context hint & prompt cue set by model hooks for 3-D `[B, R + T*N_frame, D]` blocks
        self._ctx_num_frames: int | None = None
        self._ctx_num_prefix: int = 0
        self._ctx_prompt_cue: torch.Tensor | None = None
        self._ctx_valid_frame_mask: torch.Tensor | None = None

        # Parameters (ZERO direct `w1`/`w2`/`w3` children!)
        # #1009: Default `norm_affine=False` locks `z̃_g` RMS at `sqrt(G)` and prevents the
        # quadratic ReLU^2 `inner_norm.weight` shrinkage -> router-temperature death spiral!
        self.norm_affine = bool(norm_affine)
        self.proj = nn.Linear(self.d_model, self.d_model, bias=False)
        nn.init.normal_(self.proj.weight, std=self.d_model ** -0.5)
        self.inner_norm = (
            nn.RMSNorm(self.d_model, eps=1e-6, elementwise_affine=self.norm_affine)
            if inner_norm
            else None
        )
        self.router_w = nn.Parameter(torch.empty(self.groups, self.n_total, self.d_sub))
        nn.init.normal_(self.router_w, std=init_std)
        self.experts = ReLU2RoutedExperts(
            self.groups * self.n_real,
            self.d_sub,
            self.expert_ffn,
            self.d_sub,
            init_std=init_std,
            out_std=out_std,
            backend=expert_backend,
        )
        self.merge = nn.Linear(self.d_model, self.d_model, bias=False)
        nn.init.normal_(self.merge.weight, std=(self.d_model ** -0.5) if merge_init else init_std)
        self.shared = (
            ReLU2SharedMLP(self.d_model, self.shared_ffn, init_std=init_std, out_std=out_std)
            if self.shared_ffn > 0
            else None
        )

        self.register_buffer("route_bias", torch.zeros(self.groups, self.n_total), persistent=True)
        if self.frame_subset_m is not None:
            self.register_buffer("frame_route_bias", torch.zeros(self.groups, self.n_real), persistent=True)
        else:
            self.register_buffer("frame_route_bias", None, persistent=False)
        if self.frame_subset_m is not None and self.fs_selector in _UNION_FS_SELECTORS:
            self.register_buffer("fg_frame_route_bias", torch.zeros(self.groups, self.n_real), persistent=True)
        else:
            self.register_buffer("fg_frame_route_bias", None, persistent=False)

        # Runtime diagnostics (all detached GPU tensors — ZERO D2H syncs during training!)
        self.aux_loss: torch.Tensor | None = None
        self.last_counts: torch.Tensor | None = None           # [G, N'_total]
        self.last_real_counts: torch.Tensor | None = None      # [G, N'_real]
        self.last_frame_counts: torch.Tensor | None = None     # [G, N'_real] (when GMoE-FS active)
        self.last_bg_frame_counts: torch.Tensor | None = None  # [G, N'_real] (BG slots in union mode)
        self.last_fg_frame_counts: torch.Tensor | None = None  # [G, N'_real] (FG slots in union mode)
        self.last_eligible_counts: torch.Tensor | None = None  # [G, N'_total] (#878 [P1] token eligibility E_i)
        # #909 [P1] #8: Separate train-only pending accumulators consumed once per optimizer step!
        self._pending_counts: torch.Tensor | None = None
        self._pending_frame_counts: torch.Tensor | None = None
        self._pending_fg_frame_counts: torch.Tensor | None = None
        self._pending_eligible_counts: torch.Tensor | None = None
        self.last_subset_miss_rate: torch.Tensor | None = None # 0-D FP32
        self.last_subset_miss_rate_fg: torch.Tensor | None = None  # 0-D FP32 (prompt-cue FG bin)
        self.last_subset_miss_rate_bg: torch.Tensor | None = None  # 0-D FP32 (prompt-cue BG bin)
        self.last_token_subset_miss: torch.Tensor | None = None    # [B, T, N_frame] FP32
        self.last_subset_churn: torch.Tensor | None = None     # 0-D FP32 (#878 [P2] frame-to-frame A churn)
        self.last_mean_pmax: torch.Tensor | None = None        # 0-D FP32 (#878 [P2] router sharpness)
        self.last_router_entropy: torch.Tensor | None = None   # 0-D FP32 (#878 [P2] router entropy)
        self.last_zero_frac: torch.Tensor | None = None        # 0-D FP32
        self.last_token_zero_frac: torch.Tensor | None = None  # [B, T, N_frame]
        self.last_static_reuse_frac: torch.Tensor | None = None  # 0-D FP32 (A3 eval)
        self.last_zrms_groups: torch.Tensor | None = None      # [G] FP32 post-sqrt(G) RMS (target sqrt(G))
        # #1262 [P1] #3 + #1359 [P0] #3: Per-invocation `(T, R, q_t, vfm)` store for checkpoint replay
        self._ckpt_ctx_cache: _CkptContextStore = _CkptContextStore()

    def __deepcopy__(self, memo: dict[int, Any]) -> "VideoGroupedMoE":
        # #1359 [P1] #3: Clear transient non-leaf `aux_loss` before deepcopy so post-training clones never crash!
        saved_aux = self.aux_loss
        self.aux_loss = None
        try:
            cls = self.__class__
            clone = cls.__new__(cls)
            memo[id(self)] = clone
            for k, v in self.__dict__.items():
                if k == "aux_loss":
                    setattr(clone, k, None)
                else:
                    setattr(clone, k, copy.deepcopy(v, memo))
            return clone
        finally:
            self.aux_loss = saved_aux

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        # #909 [P2] & #1100 [P2]: Keep loss-free routing biases strictly FP32 WITHOUT BF16 rounding on `.bfloat16()`!
        orig_rb = self.route_bias
        orig_frb = self.frame_route_bias
        orig_fgb = self.fg_frame_route_bias
        super()._apply(fn, recurse=recurse)
        for attr, orig_b in (("route_bias", orig_rb), ("frame_route_bias", orig_frb), ("fg_frame_route_bias", orig_fgb)):
            cur = getattr(self, attr, None)
            if cur is not None and cur.dtype != torch.float32:
                target_dev = cur.device
                if orig_b is not None and orig_b.device.type != "meta" and target_dev.type != "meta":
                    setattr(self, attr, orig_b.to(device=target_dev, dtype=torch.float32))
                else:
                    setattr(self, attr, cur.float())
        return self

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # #1054/#1100 [P2]: Accept ONLY exact unit-valued `inner_norm.weight` (in ckpt dtype) when `norm_affine=False`.
        if self.inner_norm is not None and self.inner_norm.weight is None:
            k = prefix + "inner_norm.weight"
            w = state_dict.get(k)
            if (
                isinstance(w, torch.Tensor)
                and w.device.type != "meta"
                and tuple(w.shape) == (self.d_model,)
                and torch.equal(w.detach(), torch.ones_like(w.detach()))
            ):
                state_dict.pop(k)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def set_frame_context(self, *, num_frames: int | None = None, num_prefix: int = 0) -> None:
        self._ctx_num_frames = None if num_frames is None else int(num_frames)
        self._ctx_num_prefix = int(num_prefix)

    def set_prompt_cue(self, prompt_cue: torch.Tensor | None) -> None:
        """Attach detached per-patch warped-prompt correspondence cue `[B, T, N_frame]` for FG-aware GMoE-FS."""
        self._ctx_prompt_cue = None if prompt_cue is None else prompt_cue.detach()

    def set_valid_frame_mask(self, valid_frame_mask: torch.Tensor | None) -> None:
        """Attach detached `[B, T]` bool mask of valid frames for aux/z-loss masking (`#1359 [P1] #7b`)."""
        self._ctx_valid_frame_mask = None if valid_frame_mask is None else valid_frame_mask.detach().to(torch.bool)

    def set_a3_eval_options(
        self,
        *,
        sticky_subset_k: int = 1,
        sticky_hysteresis: float = 0.0,
        eval_static_patch_tau: float = 0.0,
    ) -> None:
        self.sticky_subset_k = int(sticky_subset_k)
        self.sticky_hysteresis = float(sticky_hysteresis)
        self.eval_static_patch_tau = float(eval_static_patch_tau)

    @torch.no_grad()
    def clear_pending_bias_counts(self) -> None:
        self._pending_counts = None
        self._pending_frame_counts = None
        self._pending_fg_frame_counts = None
        self._pending_eligible_counts = None

    @torch.no_grad()
    def update_bias(
        self,
        counts: torch.Tensor | None = None,
        frame_counts: torch.Tensor | None = None,
        eligible_counts: torch.Tensor | None = None,
        fg_frame_counts: torch.Tensor | None = None,
    ) -> None:
        """Update per-group token loss-free bias `b_g` (and frame-subset biases `c_g`, `c_fg_g` for `GMoE-FS`).

        Supports `bias_mode="sign"` (default DeepSeek-V3 sign controller) and `bias_mode="prop"`
        (LongCat-Flash `arXiv:2509.01322` `#1098` proportional controller with `Delta b = 0` on zero slots!).
        100% branchless on GPU (ZERO `.any()` D2H host syncs, `#1075/#1076`).
        """
        c = self._pending_counts if counts is None else counts
        elig = self._pending_eligible_counts if eligible_counts is None else eligible_counts
        fc = self._pending_frame_counts if frame_counts is None else frame_counts
        fgc = self._pending_fg_frame_counts if fg_frame_counts is None else fg_frame_counts
        self.clear_pending_bias_counts()
        is_prop = self.bias_mode == "prop"

        if self.bias_rate > 0.0 and c is not None:
            c_active = (c > 0).any(dim=-1, keepdim=True)  # [G, 1] GPU tensor, zero host sync!
            if self.frame_subset_m is not None and elig is not None and self.n_zero == 0:
                update_lossfree_bias_eligible(
                    self.route_bias,
                    c,
                    elig,
                    self.bias_rate,
                    active_mask=c_active,
                    proportional=is_prop,
                    top_k=self.top_k,
                )
            elif self.n_zero > 0 and self.target_nonzero is not None:
                if self.frame_subset_m is not None and elig is not None:
                    # Eligibility-normalized real experts (targeting target_nonzero / M)
                    update_lossfree_bias_eligible(
                        self.route_bias[:, : self.n_real],
                        c[:, : self.n_real],
                        elig[:, : self.n_real],
                        self.bias_rate,
                        target_rate=float(self.target_nonzero) / max(float(self.frame_subset_m), 1.0),
                        active_mask=c_active,
                        proportional=is_prop,
                        top_k=self.top_k,
                    )
                    if not is_prop:
                        num_tokens = c.float().sum(dim=-1, keepdim=True) / max(float(self.top_k), 1.0)
                        t_zero = num_tokens * (max(float(self.top_k) - float(self.target_nonzero), 0.0) / max(float(self.n_zero), 1.0))
                        self.route_bias[:, self.n_real :].add_(
                            float(self.bias_rate)
                            * torch.sign(t_zero - c[:, self.n_real :].float())
                            * c_active.to(self.route_bias.dtype)
                        )
                elif is_prop:
                    update_lossfree_bias_prop_with_zero_target(
                        self.route_bias,
                        c,
                        num_real=self.n_real,
                        top_k=self.top_k,
                        target_nonzero=self.target_nonzero,
                        rate=self.bias_rate,
                    )
                else:
                    update_lossfree_bias_with_zero_target(
                        self.route_bias,
                        c,
                        num_real=self.n_real,
                        num_zero=self.n_zero,
                        top_k=self.top_k,
                        target_nonzero=self.target_nonzero,
                        rate=self.bias_rate,
                    )
            elif is_prop:
                update_lossfree_bias_prop(self.route_bias, c, self.bias_rate)
            else:
                update_lossfree_bias_uniform(self.route_bias, c, self.bias_rate)

        if self.frame_route_bias is not None and self.frame_bias_rate > 0.0 and fc is not None:
            if is_prop:
                update_lossfree_bias_prop(self.frame_route_bias, fc, self.frame_bias_rate)
            else:
                update_lossfree_bias_uniform(self.frame_route_bias, fc, self.frame_bias_rate)

        if self.fg_frame_route_bias is not None and self.frame_bias_rate > 0.0 and fgc is not None:
            # #1262 [P2] #2: Exclude experts already chosen by BG (`bg_sel = fc`) from FG eligibility!
            if fc is not None and self.frame_subset_m is not None and self.frame_subset_m > 1:
                m_fg_raw = max(1, self.frame_subset_m // 4) if self.fs_fg_slots is None else int(self.fs_fg_slots)
                m_fg = min(max(m_fg_raw, 1), self.frame_subset_m - 1)
                tot_frames = fgc.sum(dim=-1, keepdim=True) // max(m_fg, 1)
                fg_elig = (tot_frames - fc).clamp_min(0)
                update_lossfree_bias_eligible(
                    self.fg_frame_route_bias,
                    fgc,
                    fg_elig,
                    self.frame_bias_rate,
                    active_mask=(fgc > 0).any(dim=-1, keepdim=True),
                    proportional=is_prop,
                    top_k=m_fg,
                )
            elif is_prop:
                update_lossfree_bias_prop(self.fg_frame_route_bias, fgc, self.frame_bias_rate)
            else:
                update_lossfree_bias_uniform(self.fg_frame_route_bias, fgc, self.frame_bias_rate)

    def _resolve_frame_geometry(
        self,
        x: torch.Tensor,
        num_frames: int | None,
        num_prefix: int | None,
    ) -> tuple[int, int, int, int]:
        return _resolve_moe_frame_geometry(
            x,
            ctx_num_frames=self._ctx_num_frames,
            ctx_num_prefix=self._ctx_num_prefix,
            num_frames=num_frames,
            num_prefix=num_prefix,
            cls_name="VideoGroupedMoE",
        )

    def _route_frame_subset(
        self,
        probs_all: torch.Tensor,  # [B, R + T*N_frame, G, N'_total] FP32
        *,
        B: int,
        T: int,
        N_frame: int,
        R: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact `GMoE-FS` two-level frame-local causal routing (`SPEC_VIDEO_MOE.md §8.2 & §8.4`)."""
        assert self.frame_subset_m is not None
        M = self.frame_subset_m
        G = self.groups
        N_real = self.n_real
        N_tot = self.n_total
        dev = probs_all.device
        L_tot = int(probs_all.shape[1])

        # #909 [P2] + #1312 [P1] #4: Handle empty sequence cleanly while keeping `empty_gate` connected to `router_w`!
        if B == 0 or L_tot == 0 or N_frame == 0:
            empty_idx = torch.zeros((B, L_tot, G, self.top_k), device=dev, dtype=torch.long)
            empty_gate = probs_all[..., : self.top_k] * 0.0
            zero_fc = torch.zeros((G, N_real), device=dev, dtype=torch.int64)
            zero_ec = torch.zeros((G, N_tot), device=dev, dtype=torch.int64)
            zero_sc = probs_all.new_zeros((), dtype=torch.float32)
            self.last_token_subset_miss = torch.empty((B, T, N_frame), device=dev, dtype=torch.float32)
            self.last_subset_miss_rate_fg = None
            self.last_subset_miss_rate_bg = None
            if self.fg_frame_route_bias is not None:
                self.last_bg_frame_counts = zero_fc
                self.last_fg_frame_counts = zero_fc.clone()
            else:
                self.last_bg_frame_counts = None
                self.last_fg_frame_counts = None
            return empty_idx, empty_gate, zero_fc, zero_ec, zero_sc, zero_sc

        probs_sp = probs_all[:, R:, :, :].reshape(B, T, N_frame, G, N_tot)
        probs_sp_real = probs_sp[..., :N_real]  # [B, T, N_frame, G, N_real]

        c_bias_2d = (
            self.frame_route_bias.detach().float()
            if (self.frame_route_bias is not None and self.frame_bias_rate > 0.0)
            else None
        )
        c_fg_bias_2d = (
            self.fg_frame_route_bias.detach().float()
            if (self.fg_frame_route_bias is not None and self.frame_bias_rate > 0.0)
            else None
        )
        A, A_bg, A_fg = _select_frame_subset_indices(
            probs_sp_real.detach(),
            M,
            c_bias_2d=c_bias_2d,
            c_fg_bias_2d=c_fg_bias_2d,
            fs_selector=self.fs_selector,
            fs_fg_slots=self.fs_fg_slots,
            prompt_cue=self._ctx_prompt_cue,
            sticky_subset_k=self.sticky_subset_k,
            sticky_hysteresis=self.sticky_hysteresis,
            training=self.training,
        )  # [B, T, G, M]

        # Frame-level selection counts [G, N_real] via scatter_add_ (zero host sync!, #1409 [P1] #1 valid-frame masked!)
        vfm_raw = self._ctx_valid_frame_mask
        vf = (
            vfm_raw.detach().to(device=dev, dtype=torch.int64)
            if (vfm_raw is not None and vfm_raw.ndim == 2 and tuple(vfm_raw.shape) == (B, T))
            else None
        )
        g_offs = (torch.arange(G, device=dev, dtype=torch.long) * N_real).view(1, 1, G, 1)
        w_a = vf.view(B, T, 1, 1).expand_as(A) if vf is not None else None
        frame_counts = scatter_expert_counts((A + g_offs).reshape(-1), G * N_real, weights=w_a).view(G, N_real)
        bg_frame_counts = (
            scatter_expert_counts(
                (A_bg + g_offs).reshape(-1),
                G * N_real,
                weights=(vf.view(B, T, 1, 1).expand_as(A_bg) if vf is not None else None),
            ).view(G, N_real)
            if A_bg is not None
            else None
        )
        fg_frame_counts = (
            scatter_expert_counts(
                (A_fg + g_offs).reshape(-1),
                G * N_real,
                weights=(vf.view(B, T, 1, 1).expand_as(A_fg) if vf is not None else None),
            ).view(G, N_real)
            if A_fg is not None
            else None
        )

        # #878 [P1]: Exact token-eligibility counts E_i = tokens in valid frames where expert i was in A!
        # Frame 0 also serves the R prefix tokens (causal & streaming-exact).
        eligible_real = frame_counts * int(N_frame)
        if R > 0:
            w_f0 = vf[:, 0:1].view(B, 1, 1, 1).expand_as(A[:, 0:1]) if vf is not None else None
            f0_counts = scatter_expert_counts((A[:, 0:1] + g_offs).reshape(-1), G * N_real, weights=w_f0).view(
                G, N_real
            )
            eligible_real = eligible_real + f0_counts * int(R)
        if self.n_zero > 0:
            if vf is not None:
                n_val_tok = vf.sum() * int(N_frame) + (vf[:, 0].sum() * int(R) if R > 0 else 0)
                elig_zero = n_val_tok.to(device=dev, dtype=torch.int64).view(1, 1).expand(G, self.n_zero).clone()
            else:
                elig_zero = torch.full((G, self.n_zero), int(B * (R + T * N_frame)), device=dev, dtype=torch.int64)
            eligible_counts = torch.cat([eligible_real, elig_zero], dim=-1)
        else:
            eligible_counts = eligible_real

        # Diagnostics: aggregate + FG/BG subset-miss rate & frame-to-frame subset churn (zero host sync!)
        with torch.no_grad():
            unrestricted_top1 = probs_sp_real.argmax(dim=-1, keepdim=True)  # [B, T, N_frame, G, 1]
            in_subset = (unrestricted_top1 == A.unsqueeze(2)).any(dim=-1)  # [B, T, N_frame, G]
            token_miss = (~in_subset).float().mean(dim=-1)  # [B, T, N_frame]
            subset_miss_rate = token_miss.mean()
            miss_fg: torch.Tensor | None = None
            miss_bg: torch.Tensor | None = None
            if self._ctx_prompt_cue is not None and tuple(self._ctx_prompt_cue.shape) == (B, T, N_frame):
                q_f = self._ctx_prompt_cue.detach().to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)
                fg_m = (q_f >= 0.5).float()
                bg_m = (q_f <= 0.05).float()
                fg_cnt = fg_m.sum()
                bg_cnt = bg_m.sum()
                nan_s = torch.full((), float("nan"), device=dev, dtype=torch.float32)
                miss_fg = torch.where(fg_cnt > 0.0, (token_miss * fg_m).sum() / fg_cnt.clamp_min(1.0), nan_s)
                miss_bg = torch.where(bg_cnt > 0.0, (token_miss * bg_m).sum() / bg_cnt.clamp_min(1.0), nan_s)
            if T > 1:
                kept = (A[:, 1:, :, :, None] == A[:, :-1, :, None, :]).any(dim=-1)  # [B, T-1, G, M]
                subset_churn = 1.0 - kept.float().mean()
            else:
                subset_churn = probs_all.new_zeros((), dtype=torch.float32)

        # Restrict candidate pool per frame: M real experts (+ all N_zero slots if A2 stacked).
        # #1147 [P1] #2: Sort `cand_A` ascending by expert ID so tied token scores ALWAYS break by
        # lowest expert ID rather than frame-affinity order (in both spatial & prefix paths)!
        if self.n_zero > 0:
            zero_ids = torch.arange(N_real, N_tot, device=dev, dtype=A.dtype).view(1, 1, 1, self.n_zero)
            cand_A = torch.cat([A, zero_ids.expand(B, T, G, self.n_zero)], dim=-1)  # [B, T, G, M + N_zero]
        else:
            cand_A = A  # [B, T, G, M]
        cand_A = torch.sort(cand_A, dim=-1).values
        cand_len = int(cand_A.shape[-1])

        b_tok = (
            self.route_bias.detach().float().view(1, 1, G, N_tot).expand(B, T, G, N_tot).gather(-1, cand_A)
            if self.bias_rate > 0.0
            else None
        )  # [B, T, G, cand_len]

        # Spatial token routing strictly inside cand_A
        cand_sp = cand_A.unsqueeze(2).expand(B, T, N_frame, G, cand_len)
        p_sp_sub = probs_sp.gather(-1, cand_sp)  # [B, T, N_frame, G, cand_len]
        sel_sp = p_sp_sub.detach() if b_tok is None else (p_sp_sub.detach() + b_tok.unsqueeze(2))
        loc_sp = _fast_topk_indices(sel_sp, self.top_k, bias=None, groups=1, as_long=True)  # [B, T, N_frame, G, k']
        idx_sp = cand_sp.gather(-1, loc_sp).reshape(B, T * N_frame, G, self.top_k)
        gate_sp = p_sp_sub.gather(-1, loc_sp).reshape(B, T * N_frame, G, self.top_k)

        if R > 0:
            # Causal & streaming-exact: prefix registers use Frame 0's subset cand_A[:, 0]!
            probs_pre = probs_all[:, :R, :, :]  # [B, R, G, N_tot]
            cand_pre = cand_A[:, 0:1, :, :].expand(B, R, G, cand_len)
            p_pre_sub = probs_pre.gather(-1, cand_pre)
            sel_pre = p_pre_sub.detach() if b_tok is None else (p_pre_sub.detach() + b_tok[:, 0:1, :, :])
            loc_pre = _fast_topk_indices(sel_pre, self.top_k, bias=None, groups=1, as_long=True)
            idx_pre = cand_pre.gather(-1, loc_pre)
            gate_pre = p_pre_sub.gather(-1, loc_pre)
            local_idx = torch.cat([idx_pre, idx_sp], dim=1)
            gate = torch.cat([gate_pre, gate_sp], dim=1)
        else:
            local_idx = idx_sp
            gate = gate_sp

        if self.norm_topk:
            gate = gate / gate.sum(dim=-1, keepdim=True).clamp_min(1e-20)

        self.last_token_subset_miss = token_miss.detach()
        self.last_subset_miss_rate_fg = None if miss_fg is None else miss_fg.detach()
        self.last_subset_miss_rate_bg = None if miss_bg is None else miss_bg.detach()
        self.last_bg_frame_counts = None if bg_frame_counts is None else bg_frame_counts.detach()
        self.last_fg_frame_counts = None if fg_frame_counts is None else fg_frame_counts.detach()
        return local_idx, gate, frame_counts, eligible_counts, subset_miss_rate, subset_churn

    def forward(
        self,
        x: torch.Tensor,
        *,
        num_frames: int | None = None,
        num_prefix: int | None = None,
    ) -> torch.Tensor:
        # #1359 [P1] #4: Reject reentrant checkpointing with aux/z-loss BEFORE mutating any state or `_pending_counts`!
        if (
            self.training
            and (self.aux_coef > 0.0 or self.router_zloss > 0.0)
            and x.numel() > 0
            and (not torch.is_grad_enabled())
            and _in_reentrant_ckpt_forward()
        ):
            raise RuntimeError(
                "VideoGroupedMoE with aux_coef > 0 or router_zloss > 0 requires use_reentrant=False "
                "activation checkpointing (reentrant checkpoint runs forward under no_grad and drops aux/z-loss grads)."
            )

        # #1262 [P1] #3 + #1311 [P1] #3 + #1359 [P0] #3: Bind `(T, R, q_t, vfm)` per checkpoint invocation!
        in_blk_ctx = int(getattr(self, "_in_blk_ckpt_ctx", 0)) > 0
        prev_ctx = (
            self._ctx_num_frames,
            self._ctx_num_prefix,
            self._ctx_prompt_cue,
            self._ctx_valid_frame_mask,
        )
        restored_ctx = False
        if (not in_blk_ctx) and (self.training or torch.is_grad_enabled() or _is_backward_recompute()):
            is_rec, ck_owner, ck_pass = _get_active_ckpt_invocation()
            if ck_owner is not None:
                if is_rec:
                    saved_ctx = self._ckpt_ctx_cache.replay(ck_owner, ck_pass)
                    if saved_ctx is not None:
                        c_t, c_r, c_q, c_vfm = saved_ctx
                        self._ctx_num_frames = c_t
                        self._ctx_num_prefix = c_r
                        self._ctx_prompt_cue = c_q
                        self._ctx_valid_frame_mask = c_vfm
                        restored_ctx = True
                else:
                    eff_t = self._ctx_num_frames if num_frames is None else int(num_frames)
                    eff_r = self._ctx_num_prefix if num_prefix is None else int(num_prefix)
                    self._ckpt_ctx_cache.record(
                        ck_owner, (eff_t, eff_r, self._ctx_prompt_cue, self._ctx_valid_frame_mask)
                    )
        try:
            return self._forward_impl(x, num_frames=num_frames, num_prefix=num_prefix)
        finally:
            if restored_ctx:
                (
                    self._ctx_num_frames,
                    self._ctx_num_prefix,
                    self._ctx_prompt_cue,
                    self._ctx_valid_frame_mask,
                ) = prev_ctx

    def _forward_impl(
        self,
        x: torch.Tensor,
        *,
        num_frames: int | None = None,
        num_prefix: int | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        B, T, N_frame, R = self._resolve_frame_geometry(x, num_frames, num_prefix)
        L_tot = R + T * N_frame
        flat = x.reshape(B * L_tot, self.d_model)
        t_tot = B * L_tot
        tok_valid = _build_valid_token_mask(
            self._ctx_valid_frame_mask,
            B=B,
            T=T,
            N_frame=N_frame,
            R=R,
            t_tot=t_tot,
            device=x.device,
        )
        # #1392 [P1] #5a: Zero masked-out padding rows BEFORE `proj` & router projection so invalid-frame NaNs never leak!
        flat_in = (
            torch.where(tok_valid.unsqueeze(-1), flat, torch.zeros((), device=flat.device, dtype=flat.dtype))
            if tok_valid is not None
            else flat
        )

        z = self.proj(flat_in)
        zdt = z.dtype
        if self.inner_norm is not None:
            with torch.amp.autocast(x.device.type, enabled=False):
                zf = _atleast_fp32(z)
                w_norm = (
                    self.inner_norm.weight.to(zf.dtype)
                    if self.inner_norm.weight is not None
                    else None
                )
                z = F.rms_norm(zf, (self.d_model,), w_norm, self.inner_norm.eps)
        z = z * self.scale
        zg = z.reshape(t_tot, self.groups, self.d_sub)
        zg_r = (
            torch.where(tok_valid.view(t_tot, 1, 1), zg, torch.zeros((), device=zg.device, dtype=zg.dtype))
            if tok_valid is not None
            else zg
        )
        with torch.no_grad():
            self.last_zrms_groups = (
                zg.detach().float().pow(2).mean(dim=(0, 2)).sqrt()
                if t_tot > 0
                else zg.new_zeros((self.groups,), dtype=torch.float32)
            )

        with torch.amp.autocast(x.device.type, enabled=False):
            logits = tf32_grouped_router(zg_r, self.router_w)
            probs = torch.softmax(logits, dim=-1) if self.score == "softmax" else torch.sigmoid(logits)

        with torch.no_grad():
            pf = probs.detach().float()
            self.last_mean_pmax = pf.max(dim=-1).values.mean() if pf.numel() > 0 else pf.new_zeros(())
            self.last_router_entropy = (
                -(pf * pf.clamp_min(1e-20).log()).sum(dim=-1).mean() if pf.numel() > 0 else pf.new_zeros(())
            )

        if self.frame_subset_m is not None:
            probs_4d = probs.reshape(B, L_tot, self.groups, self.n_total)
            local_idx_4d, gate_4d, frame_counts, eligible_counts, miss_rate, churn = self._route_frame_subset(
                probs_4d, B=B, T=T, N_frame=N_frame, R=R
            )
            local_idx = local_idx_4d.reshape(t_tot, self.groups, self.top_k)
            gate = gate_4d.reshape(t_tot, self.groups, self.top_k)
            self.last_frame_counts = frame_counts.detach()
            self.last_eligible_counts = eligible_counts.detach()
            self.last_subset_miss_rate = miss_rate.detach()
            self.last_subset_churn = churn.detach()
        else:
            b = None if self.bias_rate <= 0.0 else self.route_bias.detach().float()
            local_idx = _fast_topk_indices(
                probs.detach(), self.top_k, bias=b, groups=self.groups, as_long=True
            )  # [t_tot, G, k']
            gate = probs.gather(-1, local_idx)
            if self.norm_topk:
                gate = gate / gate.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            self.last_frame_counts = None
            self.last_bg_frame_counts = None
            self.last_fg_frame_counts = None
            self.last_eligible_counts = None
            self.last_subset_miss_rate = None
            self.last_subset_miss_rate_fg = None
            self.last_subset_miss_rate_bg = None
            self.last_token_subset_miss = None
            self.last_subset_churn = None

        if self.routed_scale != 1.0:
            gate = gate * self.routed_scale

        # Map local slot IDs -> flat expert IDs in `[0, G * N'_real)` (zero-experts -> sentinel `G * N'_real`)
        g_real_offs = (
            torch.arange(self.groups, device=x.device, dtype=local_idx.dtype) * self.n_real
        ).view(1, self.groups, 1)
        gate_zero_sum: torch.Tensor | None = None
        if self.n_zero > 0:
            is_real = local_idx < self.n_real
            sentinel = self.groups * self.n_real
            flat_expert_idx = torch.where(
                is_real, local_idx + g_real_offs, torch.full_like(local_idx, sentinel)
            ).to(torch.int32).reshape(t_tot * self.groups, self.top_k)
            if self.zero_expert_mode == "identity":
                # #1223/#1225/#1226 LongCat Eq. 1 & GMoE App. D: E_i(z) = z (0 GEMM FLOPs, exact <dy_g, zg> grad!)
                gate_zero_sum = torch.where(~is_real, gate, torch.zeros_like(gate)).sum(dim=-1, keepdim=True)  # [t_tot, G, 1]
            with torch.no_grad():
                tok_zero = (~is_real).float().mean(dim=(1, 2)).view(B, L_tot)
                if tok_zero.numel() == 0:
                    self.last_zero_frac = tok_zero.new_zeros(())
                else:
                    self.last_zero_frac = tok_zero[:, R:].mean() if L_tot > R else tok_zero.mean()
                self.last_token_zero_frac = tok_zero[:, R:].reshape(B, T, N_frame)
        else:
            flat_expert_idx = (local_idx + g_real_offs).to(torch.int32).reshape(t_tot * self.groups, self.top_k)
            self.last_zero_frac = None
            self.last_token_zero_frac = None

        # Routed experts forward (+ true A3 eval-only skip-compute static-patch output reuse!)
        if (not self.training) and self.eval_static_patch_tau > 0.0 and T > 1 and N_frame > 0:
            x_sp = flat_in.view(B, L_tot, self.d_model)[:, R:].view(B, T, N_frame, self.d_model)
            tau = float(self.eval_static_patch_tau)
            is_static = torch.zeros((B, T, N_frame), device=x.device, dtype=torch.bool)
            for f in range(1, T):
                diff = (x_sp[:, f].float() - x_sp[:, f - 1].float()).norm(dim=-1)
                denom = x_sp[:, f - 1].float().norm(dim=-1).clamp_min(1e-6)
                is_static[:, f] = (diff / denom) < tau
            if _is_graph_capturing_or_tracing(x):
                # #1262 [P2] #7: Static-shape path under FakeTensor/compile/CUDAGraph (no `.nonzero()`!)
                zg_in = zg.reshape(t_tot * self.groups, self.d_sub).to(zdt)
                gate_flat = gate.reshape(t_tot * self.groups, self.top_k)
                y_exp = self.experts(zg_in, flat_expert_idx, gate_flat, has_zero_experts=(self.n_zero > 0))
                if gate_zero_sum is not None:
                    id_term = (_atleast_fp32(gate_zero_sum) * _atleast_fp32(zg)).to(y_exp.dtype).reshape(
                        t_tot * self.groups, self.d_sub
                    )
                    y_exp = y_exp + id_term
                y_routed = self.merge(y_exp.reshape(t_tot, self.d_model))
            else:
                tok_active = torch.ones((B, L_tot), device=x.device, dtype=torch.bool)
                tok_active[:, R:] = (~is_static).reshape(B, T * N_frame)
                act_idx = tok_active.reshape(t_tot).nonzero(as_tuple=False).squeeze(-1)
                t_act = int(act_idx.numel())
                zg_act = zg[act_idx].reshape(t_act * self.groups, self.d_sub).to(zdt)
                idx_act = flat_expert_idx.view(t_tot, self.groups, self.top_k)[act_idx].reshape(
                    t_act * self.groups, self.top_k
                )
                gate_act = gate.reshape(t_tot, self.groups, self.top_k)[act_idx].reshape(
                    t_act * self.groups, self.top_k
                )
                y_act = self.experts(zg_act, idx_act, gate_act, has_zero_experts=(self.n_zero > 0))
                if gate_zero_sum is not None:
                    # #1254 [P2] #1: Preserve FP64 for FP64 gradcheck via `_atleast_fp32`
                    id_act = (_atleast_fp32(gate_zero_sum[act_idx]) * _atleast_fp32(zg[act_idx])).to(
                        y_act.dtype
                    ).reshape(t_act * self.groups, self.d_sub)
                    y_act = y_act + id_act
                y_act = self.merge(y_act.reshape(t_act, self.d_model))
                y_routed = torch.zeros((t_tot, self.d_model), device=x.device, dtype=y_act.dtype)
                y_routed[act_idx] = y_act
            y_4d = y_routed.view(B, L_tot, self.d_model)
            y_sp = y_4d[:, R:].reshape(B, T, N_frame, self.d_model).clone()
            for f in range(1, T):
                y_sp[:, f] = torch.where(is_static[:, f].unsqueeze(-1), y_sp[:, f - 1], y_sp[:, f])
            y_4d[:, R:] = y_sp.reshape(B, T * N_frame, self.d_model)
            y_routed = y_4d.view(t_tot, self.d_model)
            self.last_static_reuse_frac = is_static[:, 1:].float().mean().detach()
        else:
            zg_in = zg.reshape(t_tot * self.groups, self.d_sub).to(zdt)
            gate_flat = gate.reshape(t_tot * self.groups, self.top_k)
            y_exp = self.experts(zg_in, flat_expert_idx, gate_flat, has_zero_experts=(self.n_zero > 0))
            if gate_zero_sum is not None:
                # #1254 [P2] #1: Preserve FP64 for FP64 gradcheck via `_atleast_fp32`
                id_term = (_atleast_fp32(gate_zero_sum) * _atleast_fp32(zg)).to(y_exp.dtype).reshape(
                    t_tot * self.groups, self.d_sub
                )
                y_exp = y_exp + id_term
            y_routed = self.merge(y_exp.reshape(t_tot, self.d_model))
            self.last_static_reuse_frac = None

        y = y_routed + self.shared(flat_in) if self.shared is not None else y_routed

        # Per-group counts [G, N'_total] via scatter_add_ (zero host sync!, #1409 [P1] #1 valid-frame masked!)
        g_tot_offs = (
            torch.arange(self.groups, device=x.device, dtype=local_idx.dtype) * self.n_total
        ).view(1, self.groups, 1)
        w_tok_c = tok_valid.to(torch.int64).view(t_tot, 1, 1).expand_as(local_idx) if tok_valid is not None else None
        counts = scatter_expert_counts(
            (local_idx + g_tot_offs).reshape(-1), self.groups * self.n_total, weights=w_tok_c
        ).view(self.groups, self.n_total)
        self.last_counts = counts.detach()
        self.last_real_counts = counts[:, : self.n_real].detach()
        if _should_accumulate_pending_counts(self.training, x):
            c_det = counts.detach()
            if self._pending_counts is None or self._pending_counts.device != c_det.device:
                self._pending_counts = c_det.clone()
            else:
                self._pending_counts.add_(c_det)
            fc_for_bias = self.last_bg_frame_counts if self.last_bg_frame_counts is not None else self.last_frame_counts
            if fc_for_bias is not None:
                if self._pending_frame_counts is None or self._pending_frame_counts.device != fc_for_bias.device:
                    self._pending_frame_counts = fc_for_bias.clone()
                else:
                    self._pending_frame_counts.add_(fc_for_bias)
            if self.last_fg_frame_counts is not None:
                fgc_det = self.last_fg_frame_counts
                if self._pending_fg_frame_counts is None or self._pending_fg_frame_counts.device != fgc_det.device:
                    self._pending_fg_frame_counts = fgc_det.clone()
                else:
                    self._pending_fg_frame_counts.add_(fgc_det)
            if self.last_eligible_counts is not None:
                ec_det = self.last_eligible_counts
                if self._pending_eligible_counts is None or self._pending_eligible_counts.device != ec_det.device:
                    self._pending_eligible_counts = ec_det.clone()
                else:
                    self._pending_eligible_counts.add_(ec_det)

        # Aux load-balance loss (GMoE eq.: sum_g N' * sum_i f_i^g * P_i^g, scaled by aux_coef = gamma / sqrt(G)).
        # #909 [P1] #2 & #988 [P2] / #1075: With zero experts (`A2`), renormalize BOTH `p_real` (over real
        # logits) AND `f_real` (over real pick totals, scaled by `top_k`) so aux loss stays invariant to
        # zero-expert pick fraction and matches the no-zero branch scale (`G * top_k` at uniform balance)!
        if self.training and (self.aux_coef > 0.0 or self.router_zloss > 0.0) and t_tot > 0:
            if tok_valid is not None:
                w_f = tok_valid.to(torch.float32)
                n_valid = w_f.sum()
                denom_valid = n_valid.clamp_min(1.0)
                if self.aux_coef > 0.0:
                    c_valid = torch.zeros(
                        (self.groups * self.n_total,), device=local_idx.device, dtype=torch.float32
                    )
                    c_valid.scatter_add_(
                        0,
                        (local_idx + g_tot_offs).reshape(-1).long(),
                        w_f.view(t_tot, 1, 1).expand_as(local_idx).reshape(-1),
                    )
                    c_valid = c_valid.view(self.groups, self.n_total)
                    if self.n_zero > 0:
                        c_real = c_valid[:, : self.n_real]
                        f_real = c_real / c_real.sum(dim=-1, keepdim=True).clamp_min(1.0) * float(self.top_k)
                        p_tok = (
                            logits[:, :, : self.n_real].float().softmax(dim=-1)
                            if self.score == "softmax"
                            else probs[:, :, : self.n_real].float()
                        )
                        p_real = (p_tok * w_f.view(t_tot, 1, 1)).sum(dim=0) / denom_valid
                        aux_raw = torch.where(
                            n_valid > 0.0,
                            float(self.n_real) * (f_real * p_real).sum(),
                            probs.new_zeros(()),
                        )
                    else:
                        f_all = c_valid / denom_valid
                        p_all = (probs.float() * w_f.view(t_tot, 1, 1)).sum(dim=0) / denom_valid
                        aux_raw = torch.where(
                            n_valid > 0.0,
                            float(self.n_total) * (f_all * p_all).sum(),
                            probs.new_zeros(()),
                        )
                    aux_tot = self.aux_coef * aux_raw
                else:
                    aux_tot = probs.new_zeros(())
                if self.router_zloss > 0.0:
                    lse_centered = torch.logsumexp(logits.float(), dim=-1) - math.log(float(self.n_total))
                    z_mean = (lse_centered.square() * w_f.unsqueeze(-1)).sum() / (
                        n_valid * float(self.groups)
                    ).clamp_min(1.0)
                    z_loss = torch.where(n_valid > 0.0, self.router_zloss * z_mean, probs.new_zeros(()))
                    aux_tot = aux_tot + z_loss
            else:
                if self.aux_coef > 0.0:
                    if self.n_zero > 0:
                        c_real = counts[:, : self.n_real].float()
                        f_real = c_real / c_real.sum(dim=-1, keepdim=True).clamp_min(1.0) * float(self.top_k)
                        if self.score == "softmax":
                            p_real = logits[:, :, : self.n_real].float().softmax(dim=-1).mean(dim=0)
                        else:
                            p_real = probs[:, :, : self.n_real].float().mean(dim=0)
                        aux_raw = float(self.n_real) * (f_real * p_real).sum()
                    else:
                        f_all = counts.float() / float(t_tot)
                        p_all = probs.float().mean(dim=0)
                        aux_raw = float(self.n_total) * (f_all * p_all).sum()
                    aux_tot = self.aux_coef * aux_raw
                else:
                    aux_tot = probs.new_zeros(())
                if self.router_zloss > 0.0:
                    # #1319/#1321: N-centered z-loss `mean((lse - ln(N_router))^2)` is 0 at uniform logits
                    # across any group router width `n_total` (matches VideoLatentMoE scale identically).
                    lse_centered = torch.logsumexp(logits.float(), dim=-1) - math.log(float(self.n_total))
                    z_loss = self.router_zloss * lse_centered.square().mean()
                    aux_tot = aux_tot + z_loss
            self.aux_loss = aux_tot
        else:
            self.aux_loss = probs.new_zeros(())

        return y.reshape(orig_shape)


# =============================================================================
# 5. Stage-2 `CorrGDN2-128M` MoE Arm Registry & Model Patching Utilities
# =============================================================================


@dataclass(frozen=True)
class VideoMoEArmSpec:
    """Declarative specification for one iso-active `CorrGDN2-128M` (`128.23M`) sVOS MoE arm."""

    name: str
    short: str
    description: str
    arch_kind: str  # "dense", "fg", "latent", "gmoe"
    # Base CorrGDN2-128M config
    preset: str = "corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8"
    d_model: int = 1024
    d_ff_dense: int = 5376
    first_k_dense: int = 1  # Block 0 dense; Blocks 1..7 MoE
    use_ptr_dist_bank: bool = False  # False matches exact 128.23M spec; runner flag can enable PtrBank (+0.045M)
    # MoE parameters
    groups: int = 1
    experts_per_group: int = 128
    top_k: int = 12
    latent_dim: int = 1024
    expert_ffn: int = 256
    shared_ffn: int = 1216
    latent_norm: bool = False
    latent_scale: float = 1.0
    aux_coef_base: float = 1e-3
    bias_rate: float = DEFAULT_SOFTMAX_BIAS_U128
    # A1: GMoE-FS
    frame_subset_m: int | None = None
    frame_bias_rate: float = softmax_calibrated_bias_rate(256)
    # A2: Zero-Experts
    num_zero_experts: int = 0
    target_nonzero: float | None = None
    # Spec reference parameter budgets (millions, without PtrBank)
    expected_total_m: float = 128.23
    expected_active_m: float = 128.23
    # #1009 / #1054 [P2] / #1103 / #1225: Appended at end to preserve legacy positional-field compatibility!
    latent_norm_affine: bool = False
    norm_affine: bool = False
    bias_mode: str = "sign"
    fs_selector: str = "mean"
    fs_fg_slots: int | None = None
    zero_expert_mode: str = "zero"
    routed_scale: float = 1.0
    router_zloss: float = 0.0

    def __post_init__(self) -> None:
        if self.bias_mode not in VALID_BIAS_MODES:
            raise ValueError(f"VideoMoEArmSpec.bias_mode must be in {VALID_BIAS_MODES}, got {self.bias_mode!r}")
        if self.fs_selector not in VALID_FS_SELECTORS:
            raise ValueError(f"VideoMoEArmSpec.fs_selector must be in {VALID_FS_SELECTORS}, got {self.fs_selector!r}")
        if self.zero_expert_mode not in VALID_ZERO_EXPERT_MODES:
            raise ValueError(
                f"VideoMoEArmSpec.zero_expert_mode must be in {VALID_ZERO_EXPERT_MODES}, got {self.zero_expert_mode!r}"
            )
        _validate_routed_scale(self.routed_scale)
        _validate_router_zloss(self.router_zloss)


VIDEO_MOE_ARMS: dict[str, VideoMoEArmSpec] = {
    "V0": VideoMoEArmSpec(
        name="V0",
        short="corrgdn2_128m_dense",
        description="Dense CorrGDN2-128M baseline (D=1024, L=8, d_ff=5376, 128.23M total/active).",
        arch_kind="dense",
        expected_total_m=128.23,
        expected_active_m=128.23,
    ),
    "V1": VideoMoEArmSpec(
        name="V1",
        short="corrgdn2_128m_fg_n128",
        description="Fine-Grained MoE (N'=128, k'=12, d_e=256, I_s=2240, 553.95M total / 128.23M active).",
        arch_kind="fg",
        groups=1,
        experts_per_group=128,
        top_k=12,
        latent_dim=1024,
        expert_ffn=256,
        shared_ffn=2240,
        bias_rate=1.0e-4,  # #872/#874: softmax-calibrated u = 1e-4 * (128 / N_slots)
        expected_total_m=553.95,
        expected_active_m=128.23,
    ),
    "V2": VideoMoEArmSpec(
        name="V2",
        short="corrgdn2_128m_latent_a4_n128",
        description="LatentMoE alpha=4 (E=512, k=48, l=256, d_e=256, I_s=1792, 553.95M total / 128.23M active).",
        arch_kind="latent",
        groups=1,
        experts_per_group=512,
        top_k=48,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1792,
        latent_norm=False,
        latent_scale=1.0,
        bias_rate=2.5e-5,  # #872/#874: u_FG / alpha = 1e-4 / 4 (N_slots=512)
        expected_total_m=553.95,
        expected_active_m=128.23,
    ),
    "V2b": VideoMoEArmSpec(
        name="V2b",
        short="corrgdn2_128m_latent_a4_aligned_n128",
        description="LatentMoE-aligned control (latent_norm=True, latent_scale=sqrt(4)=2.0, 553.96M / 128.23M).",
        arch_kind="latent",
        groups=1,
        experts_per_group=512,
        top_k=48,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1792,
        latent_norm=True,
        latent_scale=2.0,
        bias_rate=2.5e-5,  # #872/#874: u_FG / alpha = 1e-4 / 4 (N_slots=512)
        expected_total_m=553.96,
        expected_active_m=128.23,
    ),
    "V3": VideoMoEArmSpec(
        name="V3",
        short="corrgdn2_128m_gmoe_g4_n128",
        description="Primary GMoE-G4 (4x128 / 4x12, d_sub=256, d_e=256, I_s=1216, 553.96M / 128.24M).",
        arch_kind="gmoe",
        groups=4,
        experts_per_group=128,
        top_k=12,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1216,
        bias_rate=1.0e-4,  # #872/#874: per-group N'=128 matches FG exactly!
        expected_total_m=553.96,
        expected_active_m=128.24,
    ),
    "V3_n256": VideoMoEArmSpec(
        name="V3_n256",
        short="corrgdn2_128m_gmoe_g4_n256_full",
        description="Full-routing GMoE-G4 N'=256 control for A1 (4x256 / 4x12, I_s=1152, 1023.72M / 128.24M).",
        arch_kind="gmoe",
        groups=4,
        experts_per_group=256,
        top_k=12,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1152,
        bias_rate=5.0e-5,  # #872/#874: 1e-4 * (128 / 256)
        expected_total_m=1023.72,
        expected_active_m=128.24,
    ),
    "A1": VideoMoEArmSpec(
        name="A1",
        short="corrgdn2_128m_gmoe_g4_fs_n256_m32",
        description="Ranked #1 GMoE-G4-FS (N'=256, M=32, I_s=1152, 1023.72M / 128.24M, 0 extra params, Dense-128M latency parity!).",
        arch_kind="gmoe",
        groups=4,
        experts_per_group=256,
        top_k=12,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1152,
        bias_rate=5.0e-5,        # #872/#874: 1e-4 * (128 / 256)
        frame_subset_m=32,
        frame_bias_rate=5.0e-5,  # #874: matches mean P_bar = 1/256!
        expected_total_m=1023.72,
        expected_active_m=128.24,
    ),
    "A2": VideoMoEArmSpec(
        name="A2",
        short="corrgdn2_128m_gmoe_g4_zero_n128",
        description="Ranked #2 GMoE-G4 + Zero-Experts (128 FFN + 128 zero/grp, target 8/12 nonzero, -1/3 routed FLOPs).",
        arch_kind="gmoe",
        groups=4,
        experts_per_group=128,
        top_k=12,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1216,
        bias_rate=5.0e-5,  # #872/#874: 128 real + 128 zero = 256 softmax slots -> 1e-4 * (128 / 256)
        num_zero_experts=128,
        target_nonzero=8.0,
        expected_total_m=554.88,
        expected_active_m=114.48,  # Average active at 8/12 nonzero (max 129.16M at 12/12)
    ),
    "V5_g8": VideoMoEArmSpec(
        name="V5_g8",
        short="corrgdn2_128m_gmoe_g8_n128",
        description="GMoE-G8 sweep (8x128 / 8x12, d_sub=128, d_e=256, I_s=1216, 553.96M / 128.24M).",
        arch_kind="gmoe",
        groups=8,
        experts_per_group=128,
        top_k=12,
        latent_dim=128,
        expert_ffn=256,
        shared_ffn=1216,
        bias_rate=1.0e-4,  # #872/#874: per-group N'=128 matches FG exactly!
        expected_total_m=553.96,
        expected_active_m=128.24,
    ),
    # =========================================================================
    # Wave-2 Stage-2 sVOS MoE Arms (#1197 / #1198 / #1223 / #1225)
    # =========================================================================
    "A1_fg": VideoMoEArmSpec(
        name="A1_fg",
        short="corrgdn2_128m_gmoe_g4_fs_fg_union_n256_m24p8",
        description="Wave-2 Reserved-Slot FG-Aware GMoE-G4-FS (M=24 BG + 8 FG, separate c_fg, s_fg=0.5*P_fg(q_t)+0.5*q95, 0 extra params, 1023.72M / 128.23M).",
        arch_kind="gmoe",
        groups=4,
        experts_per_group=256,
        top_k=12,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1152,
        bias_rate=5.0e-5,
        frame_subset_m=32,
        frame_bias_rate=5.0e-5,
        expected_total_m=1023.72,
        expected_active_m=128.23,
        fs_selector="prompt_p95_union",
        fs_fg_slots=8,
    ),
    "A1_fg_blend": VideoMoEArmSpec(
        name="A1_fg_blend",
        short="corrgdn2_128m_gmoe_g4_fs_fg_blend_n256_m32",
        description="Wave-2 Prompt-Blend FG-Aware GMoE-G4-FS (#1197: 0.5*p_bar + 0.5*P_fg(q_t) + c, M=32, 0 extra params, 1023.72M / 128.23M).",
        arch_kind="gmoe",
        groups=4,
        experts_per_group=256,
        top_k=12,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1152,
        bias_rate=5.0e-5,
        frame_subset_m=32,
        frame_bias_rate=5.0e-5,
        expected_total_m=1023.72,
        expected_active_m=128.23,
        fs_selector="prompt_blend",
    ),
    "A2_id": VideoMoEArmSpec(
        name="A2_id",
        short="corrgdn2_128m_gmoe_g4_idzero_n128",
        description="Wave-2 Paper-Exact Identity Zero-Experts GMoE-G4 (128 FFN + 128 E(z)=z identity/grp, target 8/12 FFN, 554.88M / 114.48M).",
        arch_kind="gmoe",
        groups=4,
        experts_per_group=128,
        top_k=12,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1216,
        bias_rate=5.0e-5,
        num_zero_experts=128,
        target_nonzero=8.0,
        expected_total_m=554.88,
        expected_active_m=114.48,
        zero_expert_mode="identity",
    ),
    "V2b_n1024": VideoMoEArmSpec(
        name="V2b_n1024",
        short="corrgdn2_128m_latent_a4_aligned_n1024_full",
        description="Wave-2 Full-Routing LatentMoE-aligned N=1024 control for A1_latent_fs (E=1024, k=48, l=256, I_s=1536, exact 1023.72M / 128.23M).",
        arch_kind="latent",
        groups=1,
        experts_per_group=1024,
        top_k=48,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1536,
        latent_norm=True,
        latent_scale=2.0,
        bias_rate=1.25e-5,  # softmax_calibrated_bias_rate(1024) = 1e-4 * 128 / 1024
        expected_total_m=1023.72,
        expected_active_m=128.23,
    ),
    "A1_latent_fs": VideoMoEArmSpec(
        name="A1_latent_fs",
        short="corrgdn2_128m_latent_a4_fs_n1024_m128",
        description="Wave-2 LatentMoE-FS (N=1024, M=128, k=48, d_lat=f=256, I_s=1536, norm_affine=False, exact A1-matched 1023.72M / 128.23M, 63 MiB NVFP4 L2).",
        arch_kind="latent",
        groups=1,
        experts_per_group=1024,
        top_k=48,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1536,
        latent_norm=True,
        latent_scale=2.0,
        bias_rate=1.25e-5,
        frame_subset_m=128,
        frame_bias_rate=1.25e-5,
        expected_total_m=1023.72,
        expected_active_m=128.23,
        fs_selector="mean",
    ),
    "A1_latent_fg": VideoMoEArmSpec(
        name="A1_latent_fg",
        short="corrgdn2_128m_latent_a4_fs_fg_n1024_m96p32",
        description="Wave-2 Reserved-Slot FG-Aware LatentMoE-FS (N=1024, M=96 BG + 32 FG, k=48, I_s=1536, exact 1023.72M / 128.23M).",
        arch_kind="latent",
        groups=1,
        experts_per_group=1024,
        top_k=48,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1536,
        latent_norm=True,
        latent_scale=2.0,
        bias_rate=1.25e-5,
        frame_subset_m=128,
        frame_bias_rate=1.25e-5,
        expected_total_m=1023.72,
        expected_active_m=128.23,
        fs_selector="prompt_p95_union",
        fs_fg_slots=32,
    ),
}

# Friendly aliases matching SPEC_VIDEO_MOE.md naming
VIDEO_MOE_ARM_ALIASES: dict[str, str] = {
    "V3_fs_n256": "A1",
    "V4": "A2",
    "V4_zero": "A2",
    "V4_id": "A2_id",
    "dense": "V0",
    "fg": "V1",
    "latent": "V2",
    "latent_aligned": "V2b",
    "latent_fs": "A1_latent_fs",
    "latent_fg": "A1_latent_fg",
    "gmoe": "V3",
    "gmoe_fs": "A1",
    "gmoe_fg": "A1_fg",
    "gmoe_zero": "A2",
    "gmoe_idzero": "A2_id",
}


def resolve_video_moe_arm(name: str) -> VideoMoEArmSpec:
    key = VIDEO_MOE_ARM_ALIASES.get(name, name)
    if key not in VIDEO_MOE_ARMS:
        raise KeyError(
            f"Unknown Video MoE arm {name!r}. Available: {sorted(VIDEO_MOE_ARMS.keys())} "
            f"(aliases: {sorted(VIDEO_MOE_ARM_ALIASES.keys())})"
        )
    return VIDEO_MOE_ARMS[key]


def build_moe_ffn_module(
    spec: VideoMoEArmSpec,
    *,
    num_layers: int = 8,
    expert_backend: str = "auto",
) -> nn.Module:
    """Instantiate one MoE FFN block module matching `spec` (residual-scaled `out_std`)."""
    init_std = 0.02
    out_std = init_std / math.sqrt(2.0 * max(int(num_layers), 1))
    if spec.arch_kind in ("fg", "latent"):
        return VideoLatentMoE(
            d_model=spec.d_model,
            latent_dim=spec.latent_dim,
            num_experts=spec.experts_per_group,
            top_k=spec.top_k,
            expert_ffn=spec.expert_ffn,
            shared_ffn=spec.shared_ffn,
            aux_coef=spec.aux_coef_base,
            bias_rate=spec.bias_rate,
            bias_mode=spec.bias_mode,
            init_std=init_std,
            out_std=out_std,
            latent_norm=spec.latent_norm,
            latent_norm_affine=spec.latent_norm_affine,
            latent_scale=spec.latent_scale,
            routed_scale=spec.routed_scale,
            router_zloss=spec.router_zloss,
            frame_subset_m=spec.frame_subset_m,
            frame_bias_rate=spec.frame_bias_rate,
            fs_selector=spec.fs_selector,
            fs_fg_slots=spec.fs_fg_slots,
            expert_backend=expert_backend,
        )
    if spec.arch_kind == "gmoe":
        return VideoGroupedMoE(
            d_model=spec.d_model,
            groups=spec.groups,
            experts_per_group=spec.experts_per_group,
            top_k=spec.top_k,
            expert_ffn=spec.expert_ffn,
            shared_ffn=spec.shared_ffn,
            aux_coef_base=spec.aux_coef_base,
            bias_rate=spec.bias_rate,
            bias_mode=spec.bias_mode,
            init_std=init_std,
            out_std=out_std,
            forward_scale=True,
            inner_norm=True,
            norm_affine=spec.norm_affine,
            merge_init=True,
            recalibrate_aux=True,
            frame_subset_m=spec.frame_subset_m,
            frame_bias_rate=spec.frame_bias_rate,
            fs_selector=spec.fs_selector,
            fs_fg_slots=spec.fs_fg_slots,
            num_zero_experts=spec.num_zero_experts,
            target_nonzero=spec.target_nonzero,
            zero_expert_mode=spec.zero_expert_mode,
            routed_scale=spec.routed_scale,
            router_zloss=spec.router_zloss,
            expert_backend=expert_backend,
        )
    raise ValueError(f"build_moe_ffn_module called for non-MoE arch_kind={spec.arch_kind!r}")


def _unwrap_model(model: nn.Module) -> nn.Module:
    """Unwrap nested DDP (`.module`) and `torch.compile` (`._orig_mod`) wrappers cleanly."""
    cur: Any = model
    for _ in range(8):
        if hasattr(cur, "module") and isinstance(cur.module, nn.Module):
            cur = cur.module
        elif hasattr(cur, "_orig_mod") and isinstance(cur._orig_mod, nn.Module):
            cur = cur._orig_mod
        else:
            break
    return cur


def iter_moe_ffn_modules(model: nn.Module) -> list[tuple[int, nn.Module]]:
    """Return `(block_idx, moe_module)` for all MoE blocks installed in `model` (DDP & compile safe)."""
    vos = _unwrap_model(model)
    out: list[tuple[int, nn.Module]] = []
    for i, blk in enumerate(getattr(vos, "blocks", [])):
        blk_u = _unwrap_model(blk)
        mlp = getattr(blk_u, "mlp", None)
        mlp_u = _unwrap_model(mlp) if isinstance(mlp, nn.Module) else mlp
        if isinstance(mlp_u, (VideoLatentMoE, VideoGroupedMoE)):
            out.append((i, mlp_u))
    return out


def set_all_moe_valid_frame_mask(model: nn.Module, valid_frame_mask: torch.Tensor | None) -> int:
    """Attach or clear detached `[B, T]` bool valid-frame mask across all MoE modules (`#1359 [P1] #7b`)."""
    vos = _unwrap_model(model)
    vfm = None if valid_frame_mask is None else valid_frame_mask.detach().to(torch.bool)
    ctx = getattr(vos, "_moe_ctx_state", None)
    if isinstance(ctx, dict):
        ctx["valid_frame_mask"] = vfm
    cnt = 0
    for _bi, moe_m in iter_moe_ffn_modules(vos):
        moe_m.set_valid_frame_mask(vfm)
        cnt += 1
    return cnt


def _moe_frame_ctx_pre_hook(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    """Top-level `deepcopy`-safe pre-hook setting `(T, R, vfm)` and clearing stale cues on the executing `mod`."""
    frames = args[0] if len(args) > 0 else kwargs.get("frames_rgb")
    if not isinstance(frames, torch.Tensor) or frames.ndim < 4:
        return
    b_sz = int(frames.shape[0])
    t_frames = int(frames.shape[1]) if frames.ndim == 5 else 1
    pm = args[1] if len(args) > 1 else kwargs.get("prompt_mask")
    k_obj = int(pm.shape[1]) if (isinstance(pm, torch.Tensor) and pm.ndim == 4) else 1
    ctx = getattr(mod, "_moe_ctx_state", None)
    if not isinstance(ctx, dict):
        ctx = {}
        mod._moe_ctx_state = ctx  # type: ignore[attr-defined]
    ctx["B"] = b_sz
    ctx["T"] = t_frames
    ctx["K"] = k_obj
    ctx["valid_objects"] = kwargs.get("valid_objects")
    if "valid_frame_mask" in kwargs:
        vfm_raw = kwargs.get("valid_frame_mask")
        vfm = None if vfm_raw is None else vfm_raw.detach().to(torch.bool)
        ctx["valid_frame_mask"] = vfm
    else:
        vfm = ctx.get("valid_frame_mask")

    n_reg = int(getattr(mod, "num_registers", getattr(mod, "n_registers", 0)) or 0)
    if n_reg == 0 and hasattr(mod, "registers") and isinstance(mod.registers, torch.Tensor):
        n_reg = int(mod.registers.shape[1])
    # #909 [P0] #1: CorrGDN2 prepends BOTH prompt anchor tokens (4) AND register tokens (4) -> n_prefix = 8!
    n_anc = int(getattr(getattr(mod, "anchor_tok", None), "num_anchors", 0) or 0)
    n_prefix = n_reg + n_anc
    for _bi, moe_m in iter_moe_ffn_modules(mod):
        moe_m._in_blk_ckpt_ctx = 0  # type: ignore[attr-defined]
        moe_m.set_frame_context(num_frames=t_frames, num_prefix=n_prefix)
        moe_m.set_prompt_cue(None)
        moe_m.set_valid_frame_mask(vfm)


def _moe_frame_ctx_post_hook(mod: nn.Module, _args: tuple[Any, ...], _out: Any) -> None:
    """Release transient `valid_objects` & `valid_frame_mask` refs after forward (`#1254 [P2] #3`, `#1359 [P2]`)."""
    ctx = getattr(mod, "_moe_ctx_state", None)
    if isinstance(ctx, dict):
        ctx["valid_objects"] = None
        ctx["valid_frame_mask"] = None
    for _bi, moe_m in iter_moe_ffn_modules(mod):
        moe_m.set_valid_frame_mask(None)


def _moe_anchor_cv_in_hook(cv_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
    """Top-level `deepcopy`-safe forward hook routing detached `q_t` strictly to `cv_mod`'s owning model (`#1262 [P2] #3`)."""
    owner_box = getattr(cv_mod, "_moe_owner_box", None)
    if not isinstance(owner_box, list) or not owner_box:
        return
    owner = owner_box[0]
    ctx = getattr(owner, "_moe_ctx_state", None)
    if not isinstance(ctx, dict):
        ctx = {"B": 1, "T": 1, "K": 1, "valid_objects": None}
    pw: torch.Tensor | None = None
    if isinstance(out, dict):
        cand = out.get("p_warp")
        if isinstance(cand, torch.Tensor):
            pw = cand
    elif isinstance(out, (tuple, list)) and len(out) > 0 and isinstance(out[0], torch.Tensor):
        if out[0].ndim == 5 and out[0].shape[-1] == 2:
            pw = out[0]
    if pw is None or pw.ndim != 5 or pw.shape[-1] != 2:
        return
    # Detached mean of area-pooled & max-pooled warped prompt correspondence (`models.py:15793`)
    q_raw = pw.detach().float().nan_to_num(0.0).clamp(0.0, 1.0).mean(dim=-1)  # [BK, T, Hp, Wp]
    bk, t_c, hp, wp = q_raw.shape
    b_ctx = int(ctx.get("B", 1))
    k_ctx = int(ctx.get("K", 1))
    if k_ctx > 1 and bk == b_ctx * k_ctx:
        q_k = q_raw.view(b_ctx, k_ctx, t_c, hp, wp)
        vo = ctx.get("valid_objects")
        if isinstance(vo, torch.Tensor) and tuple(vo.shape[:2]) == (b_ctx, k_ctx):
            q_k = q_k * vo.detach().to(device=q_k.device, dtype=torch.float32).view(b_ctx, k_ctx, 1, 1, 1)
        q_t = q_k.amax(dim=1).reshape(b_ctx, t_c, hp * wp)
    else:
        q_t = q_raw.reshape(bk, t_c, hp * wp)
    ctx["valid_objects"] = None
    for _bi, moe_m in iter_moe_ffn_modules(owner):
        moe_m.set_prompt_cue(q_t)


def _moe_blk_ckpt_enter(
    blk: nn.Module,
    tensor_in: torch.Tensor,
    mlp: "VideoLatentMoE | VideoGroupedMoE",
) -> tuple[bool, tuple[int | None, int, torch.Tensor | None, torch.Tensor | None] | None]:
    """Bind or restore `(T, R, q_t, vfm)` per checkpoint invocation & suppress inner transient MLP caching (`#1359 [P0] #3`)."""
    prev: tuple[int | None, int, torch.Tensor | None, torch.Tensor | None] | None = None
    if blk.training or torch.is_grad_enabled() or _is_backward_recompute():
        is_rec, ck_owner, ck_pass = _get_active_ckpt_invocation()
        if ck_owner is not None:
            cache = getattr(blk, "_moe_blk_ckpt_ctx", None)
            if not isinstance(cache, _CkptContextStore):
                cache = _CkptContextStore()
                blk._moe_blk_ckpt_ctx = cache  # type: ignore[attr-defined]
            if is_rec:
                saved = cache.replay(ck_owner, ck_pass)
                if saved is not None:
                    prev = (
                        mlp._ctx_num_frames,
                        mlp._ctx_num_prefix,
                        mlp._ctx_prompt_cue,
                        mlp._ctx_valid_frame_mask,
                    )
                    (
                        mlp._ctx_num_frames,
                        mlp._ctx_num_prefix,
                        mlp._ctx_prompt_cue,
                        mlp._ctx_valid_frame_mask,
                    ) = saved
            else:
                cache.record(
                    ck_owner,
                    (
                        mlp._ctx_num_frames,
                        mlp._ctx_num_prefix,
                        mlp._ctx_prompt_cue,
                        mlp._ctx_valid_frame_mask,
                    ),
                )
    mlp._in_blk_ckpt_ctx = int(getattr(mlp, "_in_blk_ckpt_ctx", 0)) + 1  # type: ignore[attr-defined]
    return True, prev


def _moe_blk_ckpt_exit(
    mlp: "VideoLatentMoE | VideoGroupedMoE",
    entered: bool,
    prev: tuple[int | None, int, torch.Tensor | None, torch.Tensor | None] | None,
) -> None:
    if entered:
        mlp._in_blk_ckpt_ctx = max(0, int(getattr(mlp, "_in_blk_ckpt_ctx", 0)) - 1)  # type: ignore[attr-defined]
    if prev is not None:
        (
            mlp._ctx_num_frames,
            mlp._ctx_num_prefix,
            mlp._ctx_prompt_cue,
            mlp._ctx_valid_frame_mask,
        ) = prev


def _moe_blk_forward_5d_pending_wrapper(
    self: nn.Module,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """`deepcopy`-safe wrapper around `VOSHybridBlock.forward_5d_pending` (`#1315 [P1] #2`).

    Replaces PyTorch `register_forward_pre_hook` / `register_forward_hook` on `VOSHybridBlock` so
    `blk._forward_pre_hooks` & `blk._forward_hooks` remain empty and `CorrGDN2`'s `S14` L2
    deferred-residual + `S5b` persistent `x_cat` fast path stays 100% active!
    """
    orig_cls_fn = getattr(type(self), "forward_5d_pending")
    x_in = args[0] if args else kwargs.get("x")
    mlp = _unwrap_model(getattr(self, "mlp", None))
    if (
        not isinstance(x_in, torch.Tensor)
        or not isinstance(mlp, (VideoLatentMoE, VideoGroupedMoE))
        or int(getattr(mlp, "_in_blk_ckpt_ctx", 0)) > 0
    ):
        return orig_cls_fn(self, *args, **kwargs)
    entered, prev = _moe_blk_ckpt_enter(self, x_in, mlp)
    try:
        return orig_cls_fn(self, *args, **kwargs)
    finally:
        _moe_blk_ckpt_exit(mlp, entered, prev)


def _moe_blk_forward_wrapper(
    self: nn.Module,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """`deepcopy`-safe fallback wrapper around `blk.forward` for non-`VOSHybridBlock` blocks (`#1315 [P1] #2`)."""
    orig_cls_fn = getattr(type(self), "forward")
    x_in = args[0] if args else kwargs.get("x")
    mlp = _unwrap_model(getattr(self, "mlp", None))
    if (
        not isinstance(x_in, torch.Tensor)
        or not isinstance(mlp, (VideoLatentMoE, VideoGroupedMoE))
        or int(getattr(mlp, "_in_blk_ckpt_ctx", 0)) > 0
    ):
        return orig_cls_fn(self, *args, **kwargs)
    entered, prev = _moe_blk_ckpt_enter(self, x_in, mlp)
    try:
        return orig_cls_fn(self, *args, **kwargs)
    finally:
        _moe_blk_ckpt_exit(mlp, entered, prev)


def _moe_blk_forward_flat_registers_pending_wrapper(
    self: nn.Module,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """`deepcopy`-safe wrapper around `VOSHybridBlock.forward_flat_registers_pending` (`#1312 [P1] #6`)."""
    orig_cls_fn = getattr(type(self), "forward_flat_registers_pending")
    x_cat = args[0] if args else kwargs.get("x_cat")
    mlp = _unwrap_model(getattr(self, "mlp", None))
    if (
        not isinstance(x_cat, torch.Tensor)
        or not isinstance(mlp, (VideoLatentMoE, VideoGroupedMoE))
        or int(getattr(mlp, "_in_blk_ckpt_ctx", 0)) > 0
    ):
        return orig_cls_fn(self, *args, **kwargs)
    entered, prev = _moe_blk_ckpt_enter(self, x_cat, mlp)
    try:
        return orig_cls_fn(self, *args, **kwargs)
    finally:
        _moe_blk_ckpt_exit(mlp, entered, prev)


def patch_corrgdn2_with_moe_ffn(
    model: nn.Module,
    spec: VideoMoEArmSpec,
    *,
    expert_backend: str = "auto",
) -> dict[str, Any]:
    """Swap `blocks[first_k_dense..L-1].mlp` to MoE FFN & install causal frame-context hook.

    Leaves `blocks[0..first_k_dense-1].mlp` as dense `VOSMLP` and preserves all `nn.GroupNorm` layers.
    """
    vos = _unwrap_model(model)
    if spec.arch_kind == "dense":
        # #1262 [P2] #4: Refuse silently reporting a dense baseline when MoE blocks are already attached!
        existing_moe = iter_moe_ffn_modules(vos)
        if existing_moe:
            raise ValueError(
                f"Cannot repatch a model with {len(existing_moe)} MoE blocks to dense arm {spec.name!r}; "
                "build a fresh dense model instead."
            )
        return {"arm": spec.name, "moe_blocks": [], "first_k_dense": len(getattr(vos, "blocks", []))}

    blocks = getattr(vos, "blocks", None)
    if blocks is None or len(blocks) <= spec.first_k_dense:
        raise ValueError(f"Model has insufficient blocks for first_k_dense={spec.first_k_dense}")

    # #1359 [P0] #3: Fail closed when SPRINT sparse blocks are enabled (`sprint_vos.py:1961` calls
    # `_apply_norm2_mlp` directly with unequal per-frame patch counts, breaking `(R + T * N_frame)` geometry!).
    if (
        getattr(vos, "sprint_fusion", None) is not None
        or getattr(vos, "_sprint_cfg", None) is not None
        or bool(getattr(vos, "use_sprint_vos", False))
        or bool(getattr(getattr(vos, "config", None), "use_sprint_vos", False))
    ):
        raise ValueError(
            "patch_corrgdn2_with_moe_ffn does not support SPRINT sparse blocks (use_sprint_vos=True): "
            "SPRINT produces unequal per-frame token counts incompatible with uniform frame-local MoE geometry."
        )

    ref_p = next(vos.parameters())
    dev, dt = ref_p.device, ref_p.dtype
    n_layers = len(blocks)
    swapped: list[int] = []

    for idx in range(spec.first_k_dense, n_layers):
        blk = getattr(blocks[idx], "_orig_mod", blocks[idx])
        if dev.type == "meta":
            with torch.device("meta"):
                moe_mod = build_moe_ffn_module(spec, num_layers=n_layers, expert_backend=expert_backend)
        else:
            moe_mod = build_moe_ffn_module(spec, num_layers=n_layers, expert_backend=expert_backend).to(
                device=dev, dtype=dt
            )
        # Hard `#831` §7.2 contract check: no direct w1/w2/w3 children!
        for forbidden in ("w1", "w2", "w3"):
            if hasattr(moe_mod, forbidden):
                raise AssertionError(f"MoE module violates #831 §7.2: exposes direct {forbidden!r}")
        blk.mlp = moe_mod
        # #1315 [P1] #2: NEVER register PyTorch forward/pre hooks on `VOSHybridBlock` (doing so sets
        # `has_blk_hooks = True` in `models.py:20707-20718` and disables `S14` L2 deferred residual + `S5b`
        # persistent `x_cat`!). Use `deepcopy`-safe `types.MethodType` wrappers on `forward_5d_pending`
        # (fallback `forward` for non-VOSHybridBlock) and `forward_flat_registers_pending` instead!
        for h_attr in ("_moe_blk_ckpt_pre_handle", "_moe_blk_ckpt_post_handle"):
            old_bh = getattr(blk, h_attr, None)
            if old_bh is not None:
                old_bh.remove()
                setattr(blk, h_attr, None)
        blk._moe_blk_ckpt_ctx = _CkptContextStore()  # type: ignore[attr-defined]
        if hasattr(type(blk), "forward_5d_pending"):
            blk.forward_5d_pending = types.MethodType(  # type: ignore[method-assign]
                _moe_blk_forward_5d_pending_wrapper, blk
            )
        else:
            blk.forward = types.MethodType(  # type: ignore[method-assign]
                _moe_blk_forward_wrapper, blk
            )
        if hasattr(type(blk), "forward_flat_registers_pending"):
            blk.forward_flat_registers_pending = types.MethodType(  # type: ignore[method-assign]
                _moe_blk_forward_flat_registers_pending_wrapper, blk
            )
        swapped.append(idx)

    # Install top-level `deepcopy`-safe hooks so 3-D `[B, R + T*N_frame, D]` blocks know `(T, R)` AND
    # `vos.anchor_cv_in` routes detached `q_t` strictly to the executing model instance (`#1262 [P2] #3`)!
    for h_attr in ("_moe_frame_ctx_hook_handle", "_moe_frame_ctx_post_hook_handle", "_moe_prompt_cue_hook_handle"):
        old_h = getattr(vos, h_attr, None)
        if old_h is not None:
            old_h.remove()
            setattr(vos, h_attr, None)

    vos._moe_ctx_state = {"B": 1, "T": 1, "K": 1, "valid_objects": None, "valid_frame_mask": None}  # type: ignore[attr-defined]
    vos._moe_frame_ctx_hook_handle = vos.register_forward_pre_hook(_moe_frame_ctx_pre_hook, with_kwargs=True)
    vos._moe_frame_ctx_post_hook_handle = vos.register_forward_hook(_moe_frame_ctx_post_hook, always_call=True)

    anchor_cv = getattr(vos, "anchor_cv_in", None)
    has_prompt_cue_hook = False
    if isinstance(anchor_cv, nn.Module):
        anchor_cv._moe_owner_box = [vos]  # type: ignore[attr-defined]
        vos._moe_prompt_cue_hook_handle = anchor_cv.register_forward_hook(_moe_anchor_cv_in_hook)
        has_prompt_cue_hook = True

    return {
        "arm": spec.name,
        "moe_blocks": swapped,
        "first_k_dense": spec.first_k_dense,
        "num_layers": n_layers,
        "has_prompt_cue_hook": has_prompt_cue_hook,
    }


def compute_moe_param_breakdown(model: nn.Module, spec: VideoMoEArmSpec) -> dict[str, Any]:
    """Compute exact total, active (average & max), routed, shared, and router parameter counts."""
    vos = _unwrap_model(model)
    total_params = sum(p.numel() for p in vos.parameters())
    routed_total = 0
    routed_active_avg = 0.0
    routed_active_max = 0
    router_total = 0
    shared_total = 0

    for _bi, moe_m in iter_moe_ffn_modules(vos):
        e_p = sum(p.numel() for p in moe_m.experts.parameters())
        routed_total += e_p
        if isinstance(moe_m, VideoGroupedMoE):
            per_expert_p = e_p // max(moe_m.groups * moe_m.n_real, 1)
            k_avg = moe_m.target_nonzero if (moe_m.n_zero > 0 and moe_m.target_nonzero is not None) else float(moe_m.top_k)
            routed_active_avg += moe_m.groups * k_avg * per_expert_p
            routed_active_max += moe_m.groups * moe_m.top_k * per_expert_p
            router_total += moe_m.router_w.numel()
        else:
            per_expert_p = e_p // max(moe_m.num_experts, 1)
            routed_active_avg += moe_m.top_k * per_expert_p
            routed_active_max += moe_m.top_k * per_expert_p
            router_total += moe_m.router.weight.numel()
        if moe_m.shared is not None:
            shared_total += sum(p.numel() for p in moe_m.shared.parameters())

    non_routed = total_params - routed_total
    active_avg = int(round(non_routed + routed_active_avg))
    active_max = non_routed + routed_active_max
    return {
        "arm": spec.name,
        "total_params": total_params,
        "total_m": round(total_params / 1e6, 3),
        "active_params": active_avg,
        "active_m": round(active_avg / 1e6, 3),
        "active_max_params": active_max,
        "active_max_m": round(active_max / 1e6, 3),
        "routed_params": routed_total,
        "routed_m": round(routed_total / 1e6, 3),
        "shared_params": shared_total,
        "router_params": router_total,
        "capacity_ratio": round(total_params / max(active_avg, 1), 3),
    }


def collect_moe_aux_loss(model: nn.Module, *, device: torch.device | None = None) -> torch.Tensor:
    """Sum `blk.mlp.aux_loss` across all MoE blocks (returns 0-D FP32 tensor)."""
    losses: list[torch.Tensor] = []
    for _bi, moe_m in iter_moe_ffn_modules(model):
        al = getattr(moe_m, "aux_loss", None)
        if al is not None:
            losses.append(al.float())
    if not losses:
        dev = device if device is not None else next(model.parameters()).device
        return torch.zeros((), device=dev, dtype=torch.float32)
    out = losses[0]
    for l in losses[1:]:
        out = out + l
    return out


@torch.no_grad()
def clear_all_moe_pending_counts(model: nn.Module) -> int:
    """Discard pending training routing counts across all MoE blocks (e.g. on skipped nonfinite step)."""
    cleared = 0
    for _bi, moe_m in iter_moe_ffn_modules(model):
        fn = getattr(moe_m, "clear_pending_bias_counts", None)
        if callable(fn):
            fn()
            cleared += 1
    return cleared


@torch.no_grad()
def prepare_moe_for_bf16_inference(model: nn.Module) -> int:
    """Cast routed expert weight banks to BF16 for inference (keeps FP32 routing biases & avoids full-bank autocast cast)."""
    cnt = 0
    for _bi, moe_m in iter_moe_ffn_modules(model):
        moe_m.experts.to(torch.bfloat16)
        moe_m.experts.clear_eval_bf16_cache()
        cnt += 1
    return cnt


@torch.no_grad()
def refresh_moe_bf16_eval_banks(
    model: nn.Module,
    *,
    dtype: torch.dtype = torch.bfloat16,
    force: bool = True,
) -> int:
    """Refresh version-keyed eval-only BF16 expert bank caches without mutating FP32 master weights (`#1262 [P1] #5`, `#1311/#1312 [P1] #1`)."""
    seen: set[int] = set()
    cnt = 0
    if isinstance(model, nn.Module):
        for sub in model.modules():
            if isinstance(sub, ReLU2RoutedExperts) and id(sub) not in seen:
                seen.add(id(sub))
                sub.refresh_eval_bf16_cache(dtype=dtype, force=force)
                cnt += 1
    for _bi, moe_m in iter_moe_ffn_modules(model):
        exp = getattr(moe_m, "experts", None)
        if exp is not None and hasattr(exp, "refresh_eval_bf16_cache") and id(exp) not in seen:
            seen.add(id(exp))
            exp.refresh_eval_bf16_cache(dtype=dtype, force=force)
            cnt += 1
    return cnt


@torch.no_grad()
def clear_moe_bf16_eval_banks(model: nn.Module) -> int:
    """Release eval-only BF16 expert bank caches across all MoE layers."""
    seen: set[int] = set()
    cnt = 0
    if isinstance(model, nn.Module):
        for sub in model.modules():
            if isinstance(sub, ReLU2RoutedExperts) and id(sub) not in seen:
                seen.add(id(sub))
                sub.clear_eval_bf16_cache()
                cnt += 1
    for _bi, moe_m in iter_moe_ffn_modules(model):
        exp = getattr(moe_m, "experts", None)
        if exp is not None and hasattr(exp, "clear_eval_bf16_cache") and id(exp) not in seen:
            seen.add(id(exp))
            exp.clear_eval_bf16_cache()
            cnt += 1
    return cnt


def _moe_expected_bias_shapes(moe_m: nn.Module) -> tuple[tuple[int, ...], tuple[int, ...] | None, tuple[int, ...] | None, tuple[int, ...] | None, torch.device]:
    """Return deterministic rank-invariant `(c_shape, fc_shape, ec_shape, fgc_shape, device)` from module config (`#1262 [P1] #2`)."""
    rb = getattr(moe_m, "route_bias", None)
    dev = rb.device if isinstance(rb, torch.Tensor) else next(moe_m.parameters()).device
    if isinstance(moe_m, VideoGroupedMoE):
        c_sh: tuple[int, ...] = (moe_m.groups, moe_m.n_total)
        fc_sh = (moe_m.groups, moe_m.n_real) if moe_m.frame_subset_m is not None else None
        ec_sh = (moe_m.groups, moe_m.n_total) if moe_m.frame_subset_m is not None else None
        fgc_sh = (moe_m.groups, moe_m.n_real) if moe_m.fg_frame_route_bias is not None else None
        return c_sh, fc_sh, ec_sh, fgc_sh, dev
    if isinstance(moe_m, VideoLatentMoE):
        c_sh = (moe_m.num_experts,)
        fc_sh = (moe_m.num_experts,) if moe_m.frame_subset_m is not None else None
        ec_sh = (moe_m.num_experts,) if moe_m.frame_subset_m is not None else None
        fgc_sh = (moe_m.num_experts,) if moe_m.fg_frame_route_bias is not None else None
        return c_sh, fc_sh, ec_sh, fgc_sh, dev
    c_sh = tuple(rb.shape) if isinstance(rb, torch.Tensor) else (0,)
    return c_sh, None, None, None, dev


@torch.no_grad()
def update_all_moe_biases(
    model: nn.Module,
    *,
    ddp_all_reduce: bool = False,
    all_reduce_fn: Callable[[torch.Tensor], Any] | None = None,
) -> int:
    """Apply loss-free bias updates across all MoE blocks from pending train counts.

    #1197/#1225/#1262 [P1] #2: Uses a **100% deterministic rank-invariant static layout** derived from
    model config across all MoE layers (zero-filling absent local pending counts & FG counts on empty
    batches!), packing all counts per device into ONE contiguous `int64` `all_reduce(SUM)`!
    """
    use_dist = bool(
        all_reduce_fn is not None
        or (
            ddp_all_reduce
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        )
    )
    all_mods = [moe_m for _bi, moe_m in iter_moe_ffn_modules(model)]
    if not all_mods:
        return 0

    if not use_dist:
        updated = 0
        for moe_m in all_mods:
            c = getattr(moe_m, "_pending_counts", None)
            if c is None:
                continue
            fc = getattr(moe_m, "_pending_frame_counts", None)
            ec = getattr(moe_m, "_pending_eligible_counts", None)
            fgc = getattr(moe_m, "_pending_fg_frame_counts", None)
            if isinstance(moe_m, (VideoGroupedMoE, VideoLatentMoE)):
                moe_m.update_bias(counts=c, frame_counts=fc, eligible_counts=ec, fg_frame_counts=fgc)
            else:
                moe_m.update_bias(counts=c)
            updated += 1
        return updated

    # Build deterministic static layout across ALL MoE layers on every rank (zero-filling None tensors!)
    specs: list[tuple[nn.Module, list[tuple[tuple[int, ...] | None, torch.Tensor | None]], torch.device]] = []
    by_dev: dict[torch.device, list[tuple[int, int, tuple[int, ...], torch.Tensor]]] = {}
    for row_i, moe_m in enumerate(all_mods):
        c_sh, fc_sh, ec_sh, fgc_sh, dev = _moe_expected_bias_shapes(moe_m)
        raw_vals = (
            getattr(moe_m, "_pending_counts", None),
            getattr(moe_m, "_pending_frame_counts", None),
            getattr(moe_m, "_pending_eligible_counts", None),
            getattr(moe_m, "_pending_fg_frame_counts", None),
        )
        shapes = (c_sh, fc_sh, ec_sh, fgc_sh)
        row_slots: list[tuple[tuple[int, ...] | None, torch.Tensor | None]] = []
        for col_j, (sh, cur_t) in enumerate(zip(shapes, raw_vals)):
            if sh is None or math.prod(sh) == 0:
                row_slots.append((None, None))
                continue
            if cur_t is not None and tuple(cur_t.shape) == sh:
                t_use = cur_t.detach().to(device=dev, dtype=torch.int64)
            else:
                t_use = torch.zeros(sh, device=dev, dtype=torch.int64)
            row_slots.append((sh, t_use))
            by_dev.setdefault(dev, []).append((row_i, col_j, sh, t_use))
        specs.append((moe_m, row_slots, dev))

    reduced: list[list[torch.Tensor | None]] = [[None, None, None, None] for _ in specs]
    for _dev, slot_list in by_dev.items():
        flats = [t.reshape(-1) for _, _, _, t in slot_list]
        packed = torch.cat(flats, dim=0).contiguous()
        if all_reduce_fn is not None:
            work = all_reduce_fn(packed)
            if work is not None and hasattr(work, "wait"):
                work.wait()
        else:
            torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
        off = 0
        for (row_i, col_j, sh, _), fl in zip(slot_list, flats):
            n_el = fl.numel()
            reduced[row_i][col_j] = packed[off : off + n_el].view(sh).clone()
            off += n_el

    updated = 0
    for (moe_m, _, _), (c_r, fc_r, ec_r, fgc_r) in zip(specs, reduced):
        if c_r is None:
            if hasattr(moe_m, "clear_pending_bias_counts"):
                moe_m.clear_pending_bias_counts()
            continue
        if isinstance(moe_m, (VideoGroupedMoE, VideoLatentMoE)):
            moe_m.update_bias(counts=c_r, frame_counts=fc_r, eligible_counts=ec_r, fg_frame_counts=fgc_r)
        else:
            moe_m.update_bias(counts=c_r)
        updated += 1
    return updated


@torch.no_grad()
def collect_moe_routing_stats(model: nn.Module) -> dict[str, Any]:
    """Collect per-layer token & frame `MaxVio`, `pmax`, entropy, FS miss/FG-miss/BG-miss/churn, & `A2` zero frac."""
    per_layer: list[dict[str, Any]] = []
    max_vios: list[float] = []
    frame_max_vios: list[float] = []
    pmax_vals: list[float] = []
    ent_vals: list[float] = []
    miss_rates: list[float] = []
    miss_fg_rates: list[float] = []
    miss_bg_rates: list[float] = []
    churn_vals: list[float] = []
    zero_fracs: list[float] = []
    static_reuses: list[float] = []
    zrms_vals: list[float] = []
    latent_rms_vals: list[float] = []

    for bi, moe_m in iter_moe_ffn_modules(model):
        rc = getattr(moe_m, "last_real_counts", getattr(moe_m, "last_counts", None))
        if rc is None:
            continue
        cf = rc.float()
        if cf.numel() == 0 or cf.shape[-1] == 0:
            # #1100 [P2]: Guard all-zero-expert (`E_real == 0`) module cleanly while retaining zero_frac!
            max_vio = 0.0
            mean_c = 0.0
            dead_frac = 0.0
        elif cf.ndim == 2:
            # Per-group MaxVio averaged across groups (matches arXiv:2611.36205 & #872/#873)
            g_mean = cf.mean(dim=-1)
            g_max = cf.max(dim=-1).values
            max_vio = float(torch.where(g_mean > 0.0, g_max / g_mean.clamp_min(1e-12) - 1.0, torch.zeros_like(g_mean)).mean().item())
            mean_c = float(cf.mean().item())
            dead_frac = float((rc == 0).float().mean().item())
        else:
            mean_c = float(cf.mean().item())
            max_c = float(cf.max().item())
            max_vio = (max_c / mean_c - 1.0) if mean_c > 0.0 else 0.0
            dead_frac = float((rc == 0).float().mean().item())
        entry: dict[str, Any] = {
            "block": bi,
            "max_vio": round(max_vio, 4),
            "dead_frac": round(dead_frac, 4),
            "mean_tokens_per_expert": round(mean_c, 2),
        }
        max_vios.append(max_vio)

        fc = getattr(moe_m, "last_frame_counts", None)
        if fc is not None and fc.numel() > 0 and fc.shape[-1] > 0:
            fcf = fc.float()
            if fcf.ndim == 2:
                fm = fcf.mean(dim=-1)
                fx = fcf.max(dim=-1).values
                f_mv = float(torch.where(fm > 0.0, fx / fm.clamp_min(1e-12) - 1.0, torch.zeros_like(fm)).mean().item())
            else:
                fm_s = float(fcf.mean().item())
                fx_s = float(fcf.max().item())
                f_mv = (fx_s / fm_s - 1.0) if fm_s > 0.0 else 0.0
            entry["frame_max_vio"] = round(f_mv, 4)
            frame_max_vios.append(f_mv)

        pm = getattr(moe_m, "last_mean_pmax", None)
        if pm is not None:
            pmv = float(pm.item())
            entry["mean_pmax"] = round(pmv, 4)
            pmax_vals.append(pmv)
        ent = getattr(moe_m, "last_router_entropy", None)
        if ent is not None:
            entv = float(ent.item())
            entry["router_entropy"] = round(entv, 4)
            ent_vals.append(entv)
        mr = getattr(moe_m, "last_subset_miss_rate", None)
        if mr is not None:
            mrv = float(mr.item())
            entry["subset_miss_rate"] = round(mrv, 4)
            miss_rates.append(mrv)
        m_fg = getattr(moe_m, "last_subset_miss_rate_fg", None)
        if m_fg is not None:
            m_fgv = float(m_fg.item())
            if math.isfinite(m_fgv):
                entry["subset_miss_rate_fg"] = round(m_fgv, 4)
                miss_fg_rates.append(m_fgv)
        m_bg = getattr(moe_m, "last_subset_miss_rate_bg", None)
        if m_bg is not None:
            m_bgv = float(m_bg.item())
            if math.isfinite(m_bgv):
                entry["subset_miss_rate_bg"] = round(m_bgv, 4)
                miss_bg_rates.append(m_bgv)
        ch = getattr(moe_m, "last_subset_churn", None)
        if ch is not None:
            chv = float(ch.item())
            entry["subset_churn"] = round(chv, 4)
            churn_vals.append(chv)
        zf = getattr(moe_m, "last_zero_frac", None)
        if zf is not None:
            zfv = float(zf.item())
            entry["zero_frac"] = round(zfv, 4)
            zero_fracs.append(zfv)
        sr = getattr(moe_m, "last_static_reuse_frac", None)
        if sr is not None:
            srv = float(sr.item())
            entry["static_reuse_frac"] = round(srv, 4)
            static_reuses.append(srv)
        zrg = getattr(moe_m, "last_zrms_groups", None)
        if zrg is not None and zrg.numel() > 0:
            z_list = [round(float(v), 4) for v in zrg.detach().float().tolist()]
            entry["zrms_groups"] = z_list
            zrms_vals.append(sum(z_list) / len(z_list))
        lrms = getattr(moe_m, "last_latent_rms", None)
        if lrms is not None:
            lrv = float(lrms.item())
            entry["latent_rms"] = round(lrv, 4)
            latent_rms_vals.append(lrv)
        per_layer.append(entry)

    return {
        "num_moe_layers": len(per_layer),
        "mean_max_vio": round(sum(max_vios) / max(len(max_vios), 1), 4) if max_vios else 0.0,
        "worst_max_vio": round(max(max_vios), 4) if max_vios else 0.0,
        "mean_frame_max_vio": round(sum(frame_max_vios) / max(len(frame_max_vios), 1), 4) if frame_max_vios else None,
        "mean_pmax": round(sum(pmax_vals) / max(len(pmax_vals), 1), 4) if pmax_vals else None,
        "mean_router_entropy": round(sum(ent_vals) / max(len(ent_vals), 1), 4) if ent_vals else None,
        "mean_subset_miss_rate": round(sum(miss_rates) / max(len(miss_rates), 1), 4) if miss_rates else None,
        "mean_subset_miss_rate_fg": round(sum(miss_fg_rates) / max(len(miss_fg_rates), 1), 4) if miss_fg_rates else None,
        "mean_subset_miss_rate_bg": round(sum(miss_bg_rates) / max(len(miss_bg_rates), 1), 4) if miss_bg_rates else None,
        "mean_subset_churn": round(sum(churn_vals) / max(len(churn_vals), 1), 4) if churn_vals else None,
        "mean_zero_frac": round(sum(zero_fracs) / max(len(zero_fracs), 1), 4) if zero_fracs else None,
        "mean_static_reuse_frac": round(sum(static_reuses) / max(len(static_reuses), 1), 4) if static_reuses else None,
        "mean_zrms": round(sum(zrms_vals) / max(len(zrms_vals), 1), 4) if zrms_vals else None,
        "mean_latent_rms": round(sum(latent_rms_vals) / max(len(latent_rms_vals), 1), 4) if latent_rms_vals else None,
        "layers": per_layer,
    }


@torch.no_grad()
def compute_fg_vs_bg_zero_expert_stats(
    model: nn.Module,
    target_masks: torch.Tensor,
    *,
    token_zero_fracs: Sequence[torch.Tensor | None] | None = None,
) -> dict[str, float]:
    """Compute foreground vs boundary vs background zero-expert pick rate for `A2` (`SPEC_VIDEO_MOE.md §8.3`).

    Args:
        model: `CorrGDN2` with `A2` zero-expert `VideoGroupedMoE` blocks (after a forward pass).
        target_masks: `[B, T, 1, H, W]` or `[B, T, H, W]` binary foreground target masks.
        token_zero_fracs: Optional pre-snapshotted per-layer `last_token_zero_frac` tensors from the
            exact finite step paired with `target_masks` (`#1134/#1147 [P2]`).
    """
    m = target_masks.float()
    if m.ndim == 4:
        m = m.unsqueeze(2)
    B, T, _C, _H, _W = m.shape

    fg_vals: list[float] = []
    bg_vals: list[float] = []
    bnd_vals: list[float] = []
    all_vals: list[float] = []

    tz_iter = (
        list(token_zero_fracs)
        if token_zero_fracs is not None
        else [getattr(moe_m, "last_token_zero_frac", None) for _bi, moe_m in iter_moe_ffn_modules(model)]
    )
    for tz in tz_iter:
        if tz is None or tz.ndim != 3:
            continue
        b_z, t_z, n_frame = tz.shape
        if b_z != B or t_z != T:
            continue
        # Resolve exact (Hp, Wp) for both square and non-square val frames (e.g. 1080p, 480x854)
        h_in, w_in = int(m.shape[-2]), int(m.shape[-1])
        hp = int(round(math.sqrt(n_frame * (float(h_in) / max(float(w_in), 1.0)))))
        wp = n_frame // max(hp, 1)
        if hp * wp != n_frame:
            # Search exact divisor closest to input aspect ratio
            best_pair: tuple[int, int] | None = None
            best_err = float("inf")
            target_ar = float(h_in) / max(float(w_in), 1.0)
            for cand_h in range(1, int(math.isqrt(n_frame)) + 1):
                if n_frame % cand_h == 0:
                    cand_w = n_frame // cand_h
                    for ph, pw in ((cand_h, cand_w), (cand_w, cand_h)):
                        err = abs((ph / pw) - target_ar)
                        if err < best_err:
                            best_err = err
                            best_pair = (ph, pw)
            if best_pair is None:
                continue
            hp, wp = best_pair
        m_patch = _pool_target_mask_to_patches(m, hp, wp, tz.device)

        is_fg = m_patch >= 0.5
        is_bg = m_patch <= 0.05
        is_bnd = (m_patch > 0.05) & (m_patch < 0.95)
        all_vals.append(float(tz.mean().item()))
        if bool(is_fg.any()):
            fg_vals.append(float(tz[is_fg].mean().item()))
        if bool(is_bg.any()):
            bg_vals.append(float(tz[is_bg].mean().item()))
        if bool(is_bnd.any()):
            bnd_vals.append(float(tz[is_bnd].mean().item()))

    def _avg(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 4) if xs else None

    fg_r = _avg(fg_vals)
    bg_r = _avg(bg_vals)
    return {
        "overall_zero_frac": _avg(all_vals),
        "fg_zero_frac": fg_r,
        "boundary_zero_frac": _avg(bnd_vals),
        "bg_zero_frac": bg_r,
        "bg_minus_fg_zero_delta": round(bg_r - fg_r, 4) if (fg_r is not None and bg_r is not None) else None,
    }


@torch.no_grad()
def compute_fg_vs_bg_subset_miss_stats(
    model: nn.Module,
    target_masks: torch.Tensor,
    *,
    token_subset_misses: Sequence[torch.Tensor | None] | None = None,
) -> dict[str, float | None]:
    """Compute **disjoint** FG-core vs boundary vs BG frame-subset miss rate (`SPEC_VIDEO_MOE §8.4`, `#1197/#1225`).

    Disjoint partition of patch foreground coverage `m_patch in [0, 1]`:
      - `fg_core`:  `m_patch >= 0.5`
      - `boundary`: `0.05 < m_patch < 0.5`
      - `bg`:       `m_patch <= 0.05`
    Also reports `fg_any` (`m_patch > 0.05`, capturing tiny sub-patch objects) and `fg_minus_bg_miss_delta`.
    """
    m = target_masks.float()
    if m.ndim == 4:
        m = m.unsqueeze(2)
    B, T, _C, h_in, w_in = m.shape

    fg_core_vals: list[float] = []
    bnd_vals: list[float] = []
    fg_any_vals: list[float] = []
    bg_vals: list[float] = []
    all_vals: list[float] = []

    tm_iter = (
        list(token_subset_misses)
        if token_subset_misses is not None
        else [getattr(moe_m, "last_token_subset_miss", None) for _bi, moe_m in iter_moe_ffn_modules(model)]
    )
    for tm in tm_iter:
        if tm is None or tm.ndim != 3:
            continue
        b_z, t_z, n_frame = tm.shape
        if b_z != B or t_z != T:
            continue
        hp = int(round(math.sqrt(n_frame * (float(h_in) / max(float(w_in), 1.0)))))
        wp = n_frame // max(hp, 1)
        if hp * wp != n_frame:
            best_pair: tuple[int, int] | None = None
            best_err = float("inf")
            target_ar = float(h_in) / max(float(w_in), 1.0)
            for cand_h in range(1, int(math.isqrt(n_frame)) + 1):
                if n_frame % cand_h == 0:
                    cand_w = n_frame // cand_h
                    for ph, pw in ((cand_h, cand_w), (cand_w, cand_h)):
                        err = abs((ph / pw) - target_ar)
                        if err < best_err:
                            best_err = err
                            best_pair = (ph, pw)
            if best_pair is None:
                continue
            hp, wp = best_pair
        m_patch = _pool_target_mask_to_patches(m, hp, wp, tm.device)

        is_fg_core = m_patch >= 0.5
        is_bnd = (m_patch > 0.05) & (m_patch < 0.5)
        is_fg_any = m_patch > 0.05
        is_bg = m_patch <= 0.05
        all_vals.append(float(tm.mean().item()))
        if bool(is_fg_core.any()):
            fg_core_vals.append(float(tm[is_fg_core].mean().item()))
        if bool(is_bnd.any()):
            bnd_vals.append(float(tm[is_bnd].mean().item()))
        if bool(is_fg_any.any()):
            fg_any_vals.append(float(tm[is_fg_any].mean().item()))
        if bool(is_bg.any()):
            bg_vals.append(float(tm[is_bg].mean().item()))

    def _avg(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 4) if xs else None

    fg_c = _avg(fg_core_vals)
    fg_a = _avg(fg_any_vals)
    bg_r = _avg(bg_vals)
    ref_fg = fg_c if fg_c is not None else fg_a
    return {
        "overall_subset_miss": _avg(all_vals),
        "fg_core_subset_miss": fg_c,
        "boundary_subset_miss": _avg(bnd_vals),
        "fg_any_subset_miss": fg_a,
        "bg_subset_miss": bg_r,
        "fg_minus_bg_miss_delta": round(ref_fg - bg_r, 4) if (ref_fg is not None and bg_r is not None) else None,
    }


def set_a3_eval_mode(
    model: nn.Module,
    *,
    sticky_subset_k: int = 1,
    sticky_hysteresis: float = 0.0,
    eval_static_patch_tau: float = 0.0,
) -> int:
    """Configure `A3` eval-only sticky-subset & static-patch reuse across all `VideoGroupedMoE` & `VideoLatentMoE` blocks."""
    cnt = 0
    for _bi, moe_m in iter_moe_ffn_modules(model):
        if isinstance(moe_m, (VideoGroupedMoE, VideoLatentMoE)):
            moe_m.set_a3_eval_options(
                sticky_subset_k=sticky_subset_k,
                sticky_hysteresis=sticky_hysteresis,
                eval_static_patch_tau=eval_static_patch_tau,
            )
            cnt += 1
    return cnt
