"""W3 (M2a): Fused FA3D QKV Prep (`vos_fa3d_qkv_prep_v1`) + Strided BHLD->BLC MXFP8 OutProj (`mxfp8_quant_bhld_to_blc_v1`).

Respects Diag A (#14) findings on `sm_103` (`cudnn 92600`, `torch 2.15.0+cu132`):
  - `L=8200` and `L=4616` already hit native `sm_100` cuDNN FlashAttention on BOTH `BLHD_transposed`
    (`1.288 ms` fwd / `4.276 ms` bwd) and `BHLD_contig` (`1.309 ms` / `4.316 ms`).
  - Therefore `vos_fa3d_qkv_prep_v1` defaults to `out_bhld=False` (`BLHD`, zero transpose penalty for
    cuDNN while also supporting `out_bhld=True` contiguous `BHLD` for `triton_fp8_fa_sm103.py`), and
    fuses Q-RMSNorm + K-RMSNorm + 2D/3D-RoPE (1x shared cos/sin load across all 32 heads!) + `v0_resid`
    in a single 2D-retiled Triton kernel (`fwd + zero-atomic bwd` reading strided upstream grads zero-copy!).
  - `mxfp8_quant_bhld_to_blc_v1` reads SDPA output `[B, H, L, D]` directly via arbitrary `(sb, sh, sl, 1)`
    strides and emits Dual-Axis `SWIZZLE_32_4_4` MXFP8 directly for `wo`, eliminating `134.3 MB`
    transpose+contiguous copies in fwd and bwd per `FA3D` layer (`2.15 GB/step` across 4 layers!).

Blackwell (`sm_103`) guardrails enforced:
  - Fixed-tile SMEM <= 16 KB (well below 99 KB ceiling).
  - Selective `AutocastCUDA` dispatch + exact non-aliasing `register_fake` on every `custom_op`.
  - Composes cleanly with M1 (`patch_trunk_fused_rmsnorm_mxfp8`) via `_forward_from_qkv` in either order,
    preserves `wq/wk/wv/wo` as `FP8Linear(nn.Linear)`, and falls back cleanly on BF16 cooldown / eval.
"""

from __future__ import annotations

import contextlib
import copy as _py_copy
import itertools
import sys
import types
import weakref
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.attention_3d import FlashAttention3D, _apply_norm_and_3d_rope
from second_opt.vos.fp8_linear import (
    FP8_E4M3_MAX,
    FP8Linear,
    _ceil_div,
    _pad_up,
    _quantize_mxfp8_axis_pytorch,
    quantize_mxfp8_swizzled,
)

from .fused_relu2_mxfp8 import _has_module_hooks

_LOWER_PRECISION_FP_DTYPES: tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)


def _is_fake_tensor(t: Any) -> bool:
    return isinstance(t, torch._subclasses.FakeTensor)


def _cuda_dev_ctx(t: torch.Tensor) -> Any:
    return torch.cuda.device(t.device) if (t.is_cuda and not _is_fake_tensor(t)) else contextlib.nullcontext()


def _prep_save_for_bwd(t: torch.Tensor) -> torch.Tensor:
    if (not torch.compiler.is_compiling()) and t.is_inference():
        with torch.inference_mode(False):
            return t.clone()
    return t


def _fa3d_resolve_cuda_compute_dtype(x: torch.Tensor) -> torch.dtype:
    """Resolve CUDA compute dtype under autocast over `LowerPrecisionFp` only (preserving `float64`)."""
    if x.is_cuda and torch.is_autocast_enabled("cuda") and x.dtype in _LOWER_PRECISION_FP_DTYPES:
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _resolve_neg(t: torch.Tensor) -> torch.Tensor:
    """Materialize lazy PyTorch `_neg_view` / conjugate bits before raw-pointer Triton loads (`fullgraph=True`-safe)."""
    return t.resolve_neg().resolve_conj()


_LAB_GEN9_ORIG_SLOTS: dict[str, str] = {
    "_gen9_fp8_linear_forward": "_orig_gen9_fp8_linear_forward",
    "_w13_fp8_linear_forward": "_orig_w13_fp8_linear_forward",
}


def _has_custom_instance_or_cls_fwd(mod: nn.Module, expected_cls: type[nn.Module] | None = None) -> bool:
    """Return True iff `mod` has a non-lab instance or subclass `forward` override (#1883-2)."""
    exp_fwd = expected_cls.forward if expected_cls is not None else None
    if exp_fwd is not None and type(mod).forward is not exp_fwd:
        if not type(mod).__module__.startswith("gb300_speedup_lab."):
            return True
    d = mod.__dict__
    if "forward" not in d:
        return False
    cur: Any = d["forward"]
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        cname = type(cur).__name__
        if cname == "_W13BoundMethod":
            if bool(getattr(cur, "_had_instance_attr", False)):
                cur = getattr(cur, "_orig_fn", None)
                continue
            return False
        if cname == "_Gen9BoundMethod" and hasattr(cur, "orig_callable"):
            cur = cur.orig_callable
            continue
        if cname == "_Gen9OrigMethodRef" and getattr(cur, "name", "") == "forward":
            return False
        if getattr(cur, "_is_bound_patch_method", False) and hasattr(cur, "prev_ref"):
            pref = cur.prev_ref
            if bool(getattr(pref, "had_dict_entry", False)) and hasattr(pref, "restore_raw"):
                cur = pref.restore_raw()
                continue
            return False
        fn_obj = getattr(cur, "__func__", cur)
        if getattr(fn_obj, "__module__", "").startswith("gb300_speedup_lab."):
            if hasattr(cur, "orig_fn"):
                cur = cur.orig_fn
                continue
            fname = getattr(fn_obj, "__name__", "")
            orig_slot = _LAB_GEN9_ORIG_SLOTS.get(fname)
            if orig_slot is not None:
                if orig_slot in d:
                    cur = d[orig_slot]
                    continue
                return False
        break
    if cur is None:
        return False
    if exp_fwd is not None and getattr(cur, "__self__", None) is mod and getattr(cur, "__func__", None) is exp_fwd:
        return False
    return True


def _has_hooks_or_custom_fwd(mod: nn.Module, expected_cls: type[nn.Module] | None = None) -> bool:
    """Return True if `mod` has local/global hooks or an instance/subclass `forward` override."""
    if (
        _has_module_hooks(mod)
        or getattr(mod, "_full_backward_pre_hooks", None)
        or getattr(mod, "_full_backward_hooks", None)
    ):
        return True
    gmod = nn.modules.module
    if (
        getattr(gmod, "_global_forward_pre_hooks", None)
        or getattr(gmod, "_global_forward_hooks", None)
        or getattr(gmod, "_global_backward_pre_hooks", None)
        or getattr(gmod, "_global_backward_hooks", None)
    ):
        return True
    return _has_custom_instance_or_cls_fwd(mod, expected_cls)


def _is_known_module_wrapper(mod: Any) -> bool:
    if isinstance(mod, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
        return True
    fsdp_mod = sys.modules.get("torch.distributed.fsdp")
    fsdp_cls = getattr(fsdp_mod, "FullyShardedDataParallel", None) if fsdp_mod is not None else None
    if fsdp_cls is not None and isinstance(mod, fsdp_cls):
        return True
    return (
        isinstance(mod, nn.Module)
        and type(mod).__name__ == "FullyShardedDataParallel"
        and type(mod).__module__.startswith("torch.distributed.fsdp")
        and isinstance(getattr(mod, "module", None), nn.Module)
    )


def _is_optimized_module_wrapper(mod: Any) -> bool:
    opt_cls = getattr(getattr(torch, "_dynamo", None), "OptimizedModule", None)
    if opt_cls is not None and isinstance(mod, opt_cls):
        return True
    return (
        isinstance(mod, nn.Module)
        and type(mod).__name__ == "OptimizedModule"
        and type(mod).__module__.startswith("torch._dynamo")
        and isinstance(getattr(mod, "_orig_mod", None), nn.Module)
    )


def _unwrap_known_wrappers(mod: Any) -> nn.Module | None:
    seen: set[int] = set()
    cur = mod
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if _is_optimized_module_wrapper(cur):
            cur = cur._orig_mod
        elif _is_known_module_wrapper(cur) and isinstance(getattr(cur, "module", None), nn.Module):
            cur = cur.module
        else:
            break
    return cur if isinstance(cur, nn.Module) else None


def _iter_unique_raw_modules(model: nn.Module):
    """Yield each distinct underlying `nn.Module` once, unwrapping only known wrappers (`DDP`/`DP`/`FSDP`/`OptimizedModule`)."""
    visited_walk: set[int] = set()
    yielded: set[int] = set()
    queue: list[Any] = [model]
    idx = 0
    while idx < len(queue):
        cur = queue[idx]
        idx += 1
        if cur is None or id(cur) in visited_walk:
            continue
        visited_walk.add(id(cur))
        raw = _unwrap_known_wrappers(cur)
        if raw is None:
            continue
        if id(raw) not in yielded:
            yielded.add(id(raw))
            yield raw
        visited_walk.add(id(raw))
        mods = raw.__dict__.get("_modules")
        if isinstance(mods, dict):
            for child in mods.values():
                if child is not None:
                    queue.append(child)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# =============================================================================
# 1. Triton 3.9 Fused FA3D QKV Prep (Q/K RMSNorm + 2D/3D RoPE + v0_resid + Layout)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _fa3d_qkv_prep_fwd_kernel(
        q_in_ptr,               # [B, L, H_Q, D] contiguous
        k_in_ptr,               # [B, L, H_KV, D] contiguous
        v_in_ptr,               # [B, L, H_KV, D] contiguous (unused if not PROCESS_V)
        v0_ptr,                 # [B, L, H_KV, D] contiguous (unused if not HAS_V0)
        qw_ptr,                 # [D] (unused if not USE_Q_NORM)
        kw_ptr,                 # [D] (unused if not USE_K_NORM)
        v_logit_ptr,            # [H_KV] fp32 (unused if not HAS_V_LAM)
        cos_ptr, sin_ptr,       # [L - n_prefix, HALF_D] fp32 (unused if not USE_ROPE)
        q_out_ptr,              # [B, L, H_Q, D] or [B, H_Q, L, D]
        k_out_ptr,              # [B, L, H_KV, D] or [B, H_KV, L, D]
        v_out_ptr,              # [B, L, H_KV, D] or [B, H_KV, L, D] (unused if not PROCESS_V)
        rstd_q_ptr,             # [B * L, H_Q] fp32 (unused if not USE_Q_NORM)
        rstd_k_ptr,             # [B * L, H_KV] fp32 (unused if not USE_K_NORM)
        L,
        n_prefix,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        HALF_D: tl.constexpr,
        eps: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        PROCESS_V: tl.constexpr,
        HAS_V0: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        OUT_BHLD: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_l = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)

        L64 = tl.full((), L, tl.int64)
        NP64 = tl.full((), n_prefix, tl.int64)
        HQ64 = tl.full((), H_Q, tl.int64)
        HKV64 = tl.full((), H_KV, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)

        l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        l_mask = l_offs < L64
        d_mask = d_offs < HD64
        m = l_mask[:, None] & d_mask[None, :]

        # Load RoPE cos/sin ONCE per [BLOCK_L, HALF_D] tile (shared across all H_Q + H_KV heads!)
        if USE_ROPE:
            is_patch = l_offs >= NP64
            p_pos = tl.maximum(l_offs - NP64, 0)
            pmask = (l_mask & is_patch)[:, None] & d_mask[None, :]
            cos = tl.load(cos_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=0.0).to(tl.float32)

        bl_offs = b * L64 + l_offs

        # --- 1. Q heads: RMSNorm + RoPE (+ optional BHLD layout emit) ---
        if USE_Q_NORM:
            qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            qw2 = tl.load(qw_ptr + HD64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        q_in_bl = bl_offs[:, None] * (HQ64 * D64)
        for h in range(0, H_Q):
            h64 = tl.full((), 1, tl.int64) * h
            in_base = q_in_bl + h64 * D64
            x1 = tl.load(q_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            x2 = tl.load(q_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            if USE_Q_NORM:
                ms = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF_D)
                rstd = tl.math.rsqrt(ms + eps)
                tl.store(rstd_q_ptr + bl_offs * HQ64 + h64, rstd, mask=l_mask)
                u1 = x1 * rstd[:, None] * qw1[None, :]
                u2 = x2 * rstd[:, None] * qw2[None, :]
            else:
                u1 = x1
                u2 = x2
            if USE_ROPE:
                y1 = tl.where(is_patch[:, None], u1 * cos - u2 * sin, u1)
                y2 = tl.where(is_patch[:, None], u1 * sin + u2 * cos, u2)
            else:
                y1 = u1
                y2 = u2
            if OUT_BHLD:
                out_base = ((b * HQ64 + h64) * L64 + l_offs[:, None]) * D64
            else:
                out_base = in_base
            tl.store(q_out_ptr + out_base + d_offs[None, :], y1, mask=m)
            tl.store(q_out_ptr + out_base + HD64 + d_offs[None, :], y2, mask=m)

        # --- 2. K & V heads: K RMSNorm + RoPE + V v0_resid blend (+ optional BHLD emit) ---
        if USE_K_NORM:
            kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            kw2 = tl.load(kw_ptr + HD64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        kv_in_bl = bl_offs[:, None] * (HKV64 * D64)
        for h in range(0, H_KV):
            h64 = tl.full((), 1, tl.int64) * h
            in_base = kv_in_bl + h64 * D64
            if OUT_BHLD:
                out_base = ((b * HKV64 + h64) * L64 + l_offs[:, None]) * D64
            else:
                out_base = in_base

            # K
            x1 = tl.load(k_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            x2 = tl.load(k_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            if USE_K_NORM:
                ms = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF_D)
                rstd = tl.math.rsqrt(ms + eps)
                tl.store(rstd_k_ptr + bl_offs * HKV64 + h64, rstd, mask=l_mask)
                u1 = x1 * rstd[:, None] * kw1[None, :]
                u2 = x2 * rstd[:, None] * kw2[None, :]
            else:
                u1 = x1
                u2 = x2
            if USE_ROPE:
                y1 = tl.where(is_patch[:, None], u1 * cos - u2 * sin, u1)
                y2 = tl.where(is_patch[:, None], u1 * sin + u2 * cos, u2)
            else:
                y1 = u1
                y2 = u2
            tl.store(k_out_ptr + out_base + d_offs[None, :], y1, mask=m)
            tl.store(k_out_ptr + out_base + HD64 + d_offs[None, :], y2, mask=m)

            # V (optional v0_resid blend and/or BHLD layout)
            if PROCESS_V:
                v1 = tl.load(v_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                v2 = tl.load(v_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                if HAS_V0:
                    v0_1 = tl.load(v0_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    v0_2 = tl.load(v0_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    if HAS_V_LAM:
                        lam = tl.sigmoid(tl.load(v_logit_ptr + h64).to(tl.float32))
                    else:
                        lam = 0.5
                    vo1 = (1.0 - lam) * v1 + lam * v0_1
                    vo2 = (1.0 - lam) * v2 + lam * v0_2
                else:
                    vo1 = v1
                    vo2 = v2
                tl.store(v_out_ptr + out_base + d_offs[None, :], vo1, mask=m)
                tl.store(v_out_ptr + out_base + HD64 + d_offs[None, :], vo2, mask=m)

    @triton.jit
    def _fa3d_qkv_prep_bwd_kernel(
        q_in_ptr, k_in_ptr, v_in_ptr, v0_ptr,
        qw_ptr, kw_ptr, v_logit_ptr,
        rstd_q_ptr, rstd_k_ptr,
        cos_ptr, sin_ptr,
        dq_out_ptr, dk_out_ptr, dv_out_ptr,
        dq_in_ptr, dk_in_ptr, dv_in_ptr, dv0_ptr,
        dqw_part_ptr, dkw_part_ptr, dvlam_part_ptr,
        sq_b, sq_l, sq_h,
        sk_b, sk_l, sk_h,
        sv_b, sv_l, sv_h,
        B, L, n_prefix,
        n_tiles_l,
        total_tiles,
        TILES_PER_PROG,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        PROCESS_V: tl.constexpr,
        HAS_V0: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        """Zero-atomic 1-launch fused backward reading arbitrary-stride `(dq_out, dk_out, dv_out)`."""
        pid = tl.program_id(0).to(tl.int64)
        L64 = tl.full((), L, tl.int64)
        NP64 = tl.full((), n_prefix, tl.int64)
        HQ64 = tl.full((), H_Q, tl.int64)
        HKV64 = tl.full((), H_KV, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        ntl64 = tl.full((), n_tiles_l, tl.int64)
        tot64 = tl.full((), total_tiles, tl.int64)
        tpp64 = tl.full((), TILES_PER_PROG, tl.int64)

        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        d_mask = d_offs < HD64

        if USE_Q_NORM:
            qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            qw2 = tl.load(qw_ptr + HD64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dqw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
            dqw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

        if USE_K_NORM:
            kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            kw2 = tl.load(kw_ptr + HD64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dkw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
            dkw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

        t_start = pid * tpp64
        t_end = tl.minimum(t_start + tpp64, tot64)

        # Process K/Q/V tiles
        # For dvlam_part [n_progs, H_KV], initialize per-program row to 0 if HAS_V0 and HAS_V_LAM
        if PROCESS_V and HAS_V0 and HAS_V_LAM:
            for h in range(0, H_KV):
                h64 = tl.full((), 1, tl.int64) * h
                tl.store(dvlam_part_ptr + pid * HKV64 + h64, 0.0)

        t_cur = t_start
        while t_cur < t_end:
            b = t_cur // ntl64
            tl_idx = t_cur % ntl64
            l_offs = tl_idx * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
            l_mask = l_offs < L64
            m = l_mask[:, None] & d_mask[None, :]
            bl_offs = b * L64 + l_offs

            if USE_ROPE:
                is_patch = l_offs >= NP64
                p_pos = tl.maximum(l_offs - NP64, 0)
                pmask = (l_mask & is_patch)[:, None] & d_mask[None, :]
                cos = tl.load(cos_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=1.0).to(tl.float32)
                sin = tl.load(sin_ptr + p_pos[:, None] * HD64 + d_offs[None, :], mask=pmask, other=0.0).to(tl.float32)

            # 1. Q backward
            q_in_bl = bl_offs[:, None] * (HQ64 * D64)
            for h in range(0, H_Q):
                h64 = tl.full((), 1, tl.int64) * h
                dq_o_base = b * sq_b + l_offs[:, None] * sq_l + h64 * sq_h
                dy1 = tl.load(dq_out_ptr + dq_o_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dy2 = tl.load(dq_out_ptr + dq_o_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                if USE_ROPE:
                    du1 = tl.where(is_patch[:, None], dy1 * cos + dy2 * sin, dy1)
                    du2 = tl.where(is_patch[:, None], -dy1 * sin + dy2 * cos, dy2)
                else:
                    du1 = dy1
                    du2 = dy2
                in_base = q_in_bl + h64 * D64
                if USE_Q_NORM:
                    x1 = tl.load(q_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    x2 = tl.load(q_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    rstd = tl.load(rstd_q_ptr + bl_offs * HQ64 + h64, mask=l_mask, other=0.0).to(tl.float32)
                    xh1 = x1 * rstd[:, None]
                    xh2 = x2 * rstd[:, None]
                    dqw1_acc += tl.sum(tl.where(m, du1 * xh1, 0.0), axis=0)
                    dqw2_acc += tl.sum(tl.where(m, du2 * xh2, 0.0), axis=0)
                    wdu1 = du1 * qw1[None, :]
                    wdu2 = du2 * qw2[None, :]
                    c = (tl.sum(wdu1 * xh1, axis=1) + tl.sum(wdu2 * xh2, axis=1)) / (2 * HALF_D)
                    dx1 = (wdu1 - xh1 * c[:, None]) * rstd[:, None]
                    dx2 = (wdu2 - xh2 * c[:, None]) * rstd[:, None]
                else:
                    dx1 = du1
                    dx2 = du2
                tl.store(dq_in_ptr + in_base + d_offs[None, :], dx1, mask=m)
                tl.store(dq_in_ptr + in_base + HD64 + d_offs[None, :], dx2, mask=m)

            # 2. K & V backward
            kv_in_bl = bl_offs[:, None] * (HKV64 * D64)
            for h in range(0, H_KV):
                h64 = tl.full((), 1, tl.int64) * h
                dk_o_base = b * sk_b + l_offs[:, None] * sk_l + h64 * sk_h
                dy1 = tl.load(dk_out_ptr + dk_o_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dy2 = tl.load(dk_out_ptr + dk_o_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                if USE_ROPE:
                    du1 = tl.where(is_patch[:, None], dy1 * cos + dy2 * sin, dy1)
                    du2 = tl.where(is_patch[:, None], -dy1 * sin + dy2 * cos, dy2)
                else:
                    du1 = dy1
                    du2 = dy2
                in_base = kv_in_bl + h64 * D64
                if USE_K_NORM:
                    x1 = tl.load(k_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    x2 = tl.load(k_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    rstd = tl.load(rstd_k_ptr + bl_offs * HKV64 + h64, mask=l_mask, other=0.0).to(tl.float32)
                    xh1 = x1 * rstd[:, None]
                    xh2 = x2 * rstd[:, None]
                    dkw1_acc += tl.sum(tl.where(m, du1 * xh1, 0.0), axis=0)
                    dkw2_acc += tl.sum(tl.where(m, du2 * xh2, 0.0), axis=0)
                    wdu1 = du1 * kw1[None, :]
                    wdu2 = du2 * kw2[None, :]
                    c = (tl.sum(wdu1 * xh1, axis=1) + tl.sum(wdu2 * xh2, axis=1)) / (2 * HALF_D)
                    dx1 = (wdu1 - xh1 * c[:, None]) * rstd[:, None]
                    dx2 = (wdu2 - xh2 * c[:, None]) * rstd[:, None]
                else:
                    dx1 = du1
                    dx2 = du2
                tl.store(dk_in_ptr + in_base + d_offs[None, :], dx1, mask=m)
                tl.store(dk_in_ptr + in_base + HD64 + d_offs[None, :], dx2, mask=m)

                if PROCESS_V:
                    dv_o_base = b * sv_b + l_offs[:, None] * sv_l + h64 * sv_h
                    dvo1 = tl.load(dv_out_ptr + dv_o_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    dvo2 = tl.load(dv_out_ptr + dv_o_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                    if HAS_V0:
                        if HAS_V_LAM:
                            lam = tl.sigmoid(tl.load(v_logit_ptr + h64).to(tl.float32))
                        else:
                            lam = 0.5
                        tl.store(dv_in_ptr + in_base + d_offs[None, :], (1.0 - lam) * dvo1, mask=m)
                        tl.store(dv_in_ptr + in_base + HD64 + d_offs[None, :], (1.0 - lam) * dvo2, mask=m)
                        tl.store(dv0_ptr + in_base + d_offs[None, :], lam * dvo1, mask=m)
                        tl.store(dv0_ptr + in_base + HD64 + d_offs[None, :], lam * dvo2, mask=m)
                        if HAS_V_LAM:
                            v1 = tl.load(v_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                            v2 = tl.load(v_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                            v0_1 = tl.load(v0_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                            v0_2 = tl.load(v0_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                            dlam_tile = tl.sum(tl.where(m, dvo1 * (v0_1 - v1) + dvo2 * (v0_2 - v2), 0.0))
                            prev = tl.load(dvlam_part_ptr + pid * HKV64 + h64)
                            tl.store(dvlam_part_ptr + pid * HKV64 + h64, prev + dlam_tile * lam * (1.0 - lam))
                    else:
                        tl.store(dv_in_ptr + in_base + d_offs[None, :], dvo1, mask=m)
                        tl.store(dv_in_ptr + in_base + HD64 + d_offs[None, :], dvo2, mask=m)

            t_cur += 1

        if USE_Q_NORM:
            tl.store(dqw_part_ptr + pid * D64 + d_offs, dqw1_acc, mask=d_mask)
            tl.store(dqw_part_ptr + pid * D64 + HD64 + d_offs, dqw2_acc, mask=d_mask)
        if USE_K_NORM:
            tl.store(dkw_part_ptr + pid * D64 + d_offs, dkw1_acc, mask=d_mask)
            tl.store(dkw_part_ptr + pid * D64 + HD64 + d_offs, dkw2_acc, mask=d_mask)

    # =========================================================================
    # 2. Triton 3.9 Strided BHLD -> BLC Dual-Axis SWIZZLE_32_4_4 MXFP8 Quant
    # =========================================================================

    @triton.jit
    def _mxfp8_quant_bhld_to_blc_kernel(
        x_ptr,                  # [B, H, L, D] with arbitrary strides (sb, sh, sl, 1)
        q_row_ptr,              # [R_pad, H * D] float8_e4m3fn contiguous
        s_row_u8_ptr,           # flat uint8 view of [num_r_tiles*128, num_c_tiles*4] e8m0
        q_col_t_ptr,            # [H * D, R_pad] float8_e4m3fn contiguous
        s_col_u8_ptr,           # flat uint8 view of [num_c_tiles*128, num_r_tiles*4] e8m0
        sb, sh, sl,
        L, R, R_pad, C,
        D: tl.constexpr,        # head_dim (e.g. 128 or 64, D % 32 == 0)
        num_r_tiles,
        num_c_tiles,
        FP8_MAX: tl.constexpr,
        DUAL_AXIS: tl.constexpr,
    ):
        tile_r = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)
        L64 = tl.full((), L, tl.int64)
        R64 = tl.full((), R, tl.int64)
        R_pad64 = tl.full((), R_pad, tl.int64)
        C64 = tl.full((), C, tl.int64)
        nr64 = tl.full((), num_r_tiles, tl.int64)
        nc64 = tl.full((), num_c_tiles, tl.int64)

        r_offs = tile_r * 128 + tl.arange(0, 128).to(tl.int64)
        c_offs = tile_c * 128 + tl.arange(0, 128).to(tl.int64)
        r_mask = r_offs < R64
        r_out_mask = r_offs < R_pad64
        c_mask = c_offs < C64

        b_r = r_offs // L64
        l_r = r_offs % L64
        r_src_base = b_r * sb + l_r * sl

        outer = tl.arange(0, 128).to(tl.int64)
        swiz_base = (outer % 32) * 16 + (outer // 32) * 4
        row_tile_base = (tile_r * nc64 + tile_c) * 512

        # Pass 1: Row-wise 1x32 MXFP8 over 4 vertical 128x32 strips
        for s_idx in tl.static_range(4):
            cs = tile_c * 128 + s_idx * 32 + tl.arange(0, 32).to(tl.int64)
            cm = cs < C64
            h_s = cs // D
            d_s = cs % D
            c_src = h_s * sh + d_s
            m_in = r_mask[:, None] & cm[None, :]
            m_out = r_out_mask[:, None] & cm[None, :]
            x_s = tl.load(x_ptr + r_src_base[:, None] + c_src[None, :], mask=m_in, other=0.0).to(tl.float32)
            row_amax = tl.max(tl.abs(x_s), axis=1)
            r_i32 = tl.cast(row_amax / FP8_MAX, tl.int32, bitcast=True)
            r_exp = (r_i32 >> 23) & 0xFF
            r_frac = (r_i32 & 0x7FFFFF) != 0
            s_u8 = tl.minimum(r_exp + tl.where(r_frac, 1, 0), 254).to(tl.uint8)
            s_f32 = tl.cast(tl.maximum(s_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_s = tl.clamp(x_s / s_f32[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
            tl.store(q_row_ptr + r_offs[:, None] * C64 + cs[None, :], q_s, mask=m_out)
            tl.store(s_row_u8_ptr + row_tile_base + swiz_base + s_idx, s_u8)

        # Pass 2: Col-wise 32x1 MXFP8 + transpose + SWIZZLE_32_4_4 (L1-resident re-read)
        if DUAL_AXIS:
            col_tile_base = (tile_c * nr64 + tile_r) * 512
            h_c = c_offs // D
            d_c = c_offs % D
            c_src_full = h_c * sh + d_c
            for s_idx in tl.static_range(4):
                rs = tile_r * 128 + s_idx * 32 + tl.arange(0, 32).to(tl.int64)
                rm_in = rs < R64
                rm_out = rs < R_pad64
                b_s = rs // L64
                l_s = rs % L64
                rs_src = b_s * sb + l_s * sl
                m_in = rm_in[:, None] & c_mask[None, :]
                x_s = tl.load(x_ptr + rs_src[:, None] + c_src_full[None, :], mask=m_in, other=0.0).to(tl.float32)
                col_amax = tl.max(tl.abs(x_s), axis=0)
                c_i32 = tl.cast(col_amax / FP8_MAX, tl.int32, bitcast=True)
                c_exp = (c_i32 >> 23) & 0xFF
                c_frac = (c_i32 & 0x7FFFFF) != 0
                s_u8 = tl.minimum(c_exp + tl.where(c_frac, 1, 0), 254).to(tl.uint8)
                s_f32 = tl.cast(tl.maximum(s_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
                q_s = tl.clamp(x_s / s_f32[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                qt_s = tl.trans(q_s)
                tl.store(
                    q_col_t_ptr + c_offs[:, None] * R_pad64 + rs[None, :],
                    qt_s,
                    mask=c_mask[:, None] & rm_out[None, :],
                )
                tl.store(s_col_u8_ptr + col_tile_base + swiz_base + s_idx, s_u8)


# =============================================================================
# torch.library.custom_op Registrations (Selective AutocastCUDA + FakeTensor Safe)
# =============================================================================


def _validate_and_expand_v0(
    v0: torch.Tensor,
    kv_shape: tuple[Any, ...],
    device: torch.device,
) -> torch.Tensor:
    """Validate 4D `v0_resid` device + one-way broadcast compatibility into `kv_shape`, returning an expanded view."""
    if v0.ndim != 4:
        raise ValueError(
            f"Expected 4D v0_resid matching or broadcastable to {kv_shape}, got rank {v0.ndim} shape {tuple(v0.shape)}"
        )
    if v0.device != device:
        raise ValueError(f"v0_resid device {v0.device} does not match Q/K/V device {device}")
    need_expand = False
    for sv, skv in zip(v0.shape, kv_shape):
        if sv == 1:
            if skv != 1:
                need_expand = True
        elif sv != skv:
            raise ValueError(f"v0_resid shape {tuple(v0.shape)} cannot broadcast to V shape {kv_shape}")
    if need_expand:
        return v0.expand(kv_shape)
    return v0


def _check_fa3d_prep_fwd_operands(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    process_v: bool,
    has_v0: bool,
    has_v_lam: bool,
) -> tuple[Any, Any, int, int, int, torch.Tensor | None]:
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"Expected 4D [B, L, H, D] Q and K tensors, got Q={tuple(q.shape)}, K={tuple(k.shape)}")
    if q.device != k.device:
        raise ValueError(f"Q and K must share one device; got {q.device} vs {k.device}")
    B, L = q.shape[0], q.shape[1]
    H_Q, D = int(q.shape[2]), int(q.shape[3])
    H_KV = int(k.shape[2])
    if H_Q <= 0 or H_KV <= 0 or D <= 0:
        raise ValueError(f"Expected positive H_Q, H_KV, D for FA3D QKV prep; got H_Q={H_Q}, H_KV={H_KV}, D={D}")
    if k.shape[0] != B or k.shape[1] != L or int(k.shape[3]) != D:
        raise ValueError(f"Expected K shape {(B, L, H_KV, D)}, got {tuple(k.shape)}")
    if int(n_prefix) < 0:
        raise ValueError(f"n_prefix must be >= 0, got {n_prefix}")
    if use_q_norm:
        if q_norm_w.device != q.device or q_norm_w.ndim != 1 or int(q_norm_w.shape[0]) != D:
            raise ValueError(f"q_norm_w must be shape ({D},) on {q.device}, got {tuple(q_norm_w.shape)} on {q_norm_w.device}")
    if use_k_norm:
        if k_norm_w.device != q.device or k_norm_w.ndim != 1 or int(k_norm_w.shape[0]) != D:
            raise ValueError(f"k_norm_w must be shape ({D},) on {q.device}, got {tuple(k_norm_w.shape)} on {k_norm_w.device}")
    if use_rope:
        if D % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim D, got D={D}")
        if cos.device != q.device or sin.device != q.device:
            raise ValueError(f"RoPE cos/sin must be on {q.device}, got {cos.device} and {sin.device}")
        if cos.ndim != 2 or sin.ndim != 2 or tuple(cos.shape) != tuple(sin.shape):
            raise ValueError(f"RoPE cos/sin must be matching 2D tensors, got {tuple(cos.shape)} and {tuple(sin.shape)}")
        if int(cos.shape[1]) != D // 2:
            raise ValueError(f"RoPE cos/sin dim-1 {cos.shape[1]} != D//2={D // 2}")
        if isinstance(L, int) and isinstance(cos.shape[0], int):
            l_patch = max(0, L - int(n_prefix))
            if cos.shape[0] < l_patch:
                raise ValueError(
                    f"RoPE cos/sin shape {tuple(cos.shape)} too small for (L - n_prefix={l_patch}, D//2={D // 2})"
                )
    v0_exp: torch.Tensor | None = None
    if process_v:
        if v.ndim != 4 or v.device != q.device or tuple(v.shape) != (B, L, H_KV, D):
            raise ValueError(f"Expected V shape {(B, L, H_KV, D)} on {q.device}, got {tuple(v.shape)} on {v.device}")
        if has_v0:
            v0_exp = _validate_and_expand_v0(v0, (B, L, H_KV, D), q.device)
            if has_v_lam:
                if v_logit.device != q.device or v_logit.ndim != 1 or int(v_logit.shape[0]) != H_KV:
                    raise ValueError(
                        f"v_logit must be shape ({H_KV},) on {q.device}, got {tuple(v_logit.shape)} on {v_logit.device}"
                    )
    return B, L, H_Q, H_KV, D, v0_exp


def _check_fa3d_prep_bwd_operands(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dq_out: torch.Tensor,
    dk_out: torch.Tensor,
    dv_out: torch.Tensor,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    process_v: bool,
    has_v0: bool,
    has_v_lam: bool,
    out_bhld: bool,
) -> tuple[Any, Any, int, int, int, torch.Tensor | None]:
    B, L, H_Q, H_KV, D, v0_exp = _check_fa3d_prep_fwd_operands(
        q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit, cos, sin,
        n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam,
    )
    dev = q_in.device
    if use_q_norm:
        if rstd_q.device != dev or rstd_q.ndim != 2 or tuple(rstd_q.shape) != (B * L, H_Q):
            raise ValueError(f"rstd_q must be shape {(B * L, H_Q)} on {dev}, got {tuple(rstd_q.shape)} on {rstd_q.device}")
    if use_k_norm:
        if rstd_k.device != dev or rstd_k.ndim != 2 or tuple(rstd_k.shape) != (B * L, H_KV):
            raise ValueError(f"rstd_k must be shape {(B * L, H_KV)} on {dev}, got {tuple(rstd_k.shape)} on {rstd_k.device}")
    q_sh = (B, H_Q, L, D) if out_bhld else (B, L, H_Q, D)
    kv_sh = (B, H_KV, L, D) if out_bhld else (B, L, H_KV, D)
    if dq_out.device != dev or dq_out.ndim != 4 or tuple(dq_out.shape) != q_sh:
        raise ValueError(f"dq_out must be shape {q_sh} on {dev}, got {tuple(dq_out.shape)} on {dq_out.device}")
    if dk_out.device != dev or dk_out.ndim != 4 or tuple(dk_out.shape) != kv_sh:
        raise ValueError(f"dk_out must be shape {kv_sh} on {dev}, got {tuple(dk_out.shape)} on {dk_out.device}")
    if process_v:
        if dv_out.device != dev or dv_out.ndim != 4 or tuple(dv_out.shape) != kv_sh:
            raise ValueError(f"dv_out must be shape {kv_sh} on {dev}, got {tuple(dv_out.shape)} on {dv_out.device}")
    return B, L, H_Q, H_KV, D, v0_exp


def _fresh_contig(t: torch.Tensor, forbidden: set[Any]) -> torch.Tensor:
    """Return a contiguous tensor whose storage aliases neither any input nor any earlier output."""
    out = t if t.is_contiguous() else t.contiguous()
    if out.untyped_storage() in forbidden:
        out = out.clone(memory_format=torch.contiguous_format)
    forbidden.add(out.untyped_storage())
    return out


def _fa3d_norm_and_rstd(x: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Overflow-safe RMSNorm returning `(x_hat, rstd)` in `x.dtype` (`float32` or `float64`, #1882-3a)."""
    if x.dtype == torch.float64:
        amax = x.abs().amax(dim=-1, keepdim=True)
        use_scale = (amax > 1e100) & torch.isfinite(amax)
        scale = torch.where(use_scale, amax, torch.ones_like(amax))
        xs = x / scale
        eps_scaled = (float(eps) / scale) / scale
        inv_rms_s = torch.rsqrt(xs.square().mean(dim=-1, keepdim=True) + eps_scaled)
        x_hat = xs * inv_rms_s
        rstd = (inv_rms_s / scale).squeeze(-1)
        return x_hat, rstd
    rstd = torch.rsqrt(x.square().mean(dim=-1) + float(eps))
    return x * rstd.unsqueeze(-1), rstd


def _fa3d_xhat_from_rstd(x: torch.Tensor, rstd_view: torch.Tensor, eps: float) -> torch.Tensor:
    if x.dtype == torch.float64:
        amax = x.abs().amax(dim=-1, keepdim=True)
        use_scale = (amax > 1e100) & torch.isfinite(amax)
        scale = torch.where(use_scale, amax, torch.ones_like(amax))
        xs = x / scale
        eps_scaled = (float(eps) / scale) / scale
        ms_safe = torch.where(use_scale, xs.square().mean(dim=-1, keepdim=True) + eps_scaled, torch.ones_like(amax))
        x_hat_big = xs * torch.rsqrt(ms_safe)
        return torch.where(use_scale, x_hat_big, x * rstd_view)
    return x * rstd_view


@torch.library.custom_op("gb300_lab::vos_fa3d_qkv_prep_v1_fwd", mutates_args=())
def _vos_fa3d_qkv_prep_v1_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    process_v: bool,
    has_v0: bool,
    has_v_lam: bool,
    out_bhld: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L, H_Q, H_KV, D, v0_exp = _check_fa3d_prep_fwd_operands(
        q, k, v, v0, q_norm_w, k_norm_w, v_logit, cos, sin,
        n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam,
    )
    target_dtype = _fa3d_resolve_cuda_compute_dtype(q)
    rstd_dt = torch.float64 if target_dtype == torch.float64 else torch.float32
    qc = _resolve_neg(q.to(dtype=target_dtype) if q.dtype != target_dtype else q).contiguous()
    kc = _resolve_neg(k.to(dtype=target_dtype) if k.dtype != target_dtype else k).contiguous()
    # #1882-3b: do NOT pre-narrow `v` or `v0` to `target_dtype` (e.g. fp32 `v0=80000` -> fp16 `inf` before `0.5 * v0`).
    if process_v:
        v_dt_eff = _fa3d_resolve_cuda_compute_dtype(v)
        vc = _resolve_neg(v.to(dtype=v_dt_eff) if v.dtype != v_dt_eff else v).contiguous()
    else:
        vc = qc
    if process_v and has_v0:
        assert v0_exp is not None
        v0_dt_eff = _fa3d_resolve_cuda_compute_dtype(v0_exp)
        v0c = _resolve_neg(v0_exp.to(dtype=v0_dt_eff) if v0_exp.dtype != v0_dt_eff else v0_exp).contiguous()
    else:
        v0c = vc

    HALF_D = D // 2

    q_out_shape = (B, H_Q, L, D) if out_bhld else (B, L, H_Q, D)
    kv_out_shape = (B, H_KV, L, D) if out_bhld else (B, L, H_KV, D)

    can_triton_fwd = (
        _HAS_TRITON
        and qc.is_cuda
        and qc.dtype in _LOWER_PRECISION_FP_DTYPES
        and (not process_v or vc.dtype in _LOWER_PRECISION_FP_DTYPES)
        and (not (process_v and has_v0) or v0c.dtype in _LOWER_PRECISION_FP_DTYPES)
        and D % 2 == 0
        and D <= 512
    )
    if can_triton_fwd:
        q_out = torch.empty(q_out_shape, device=qc.device, dtype=target_dtype)
        k_out = torch.empty(kv_out_shape, device=qc.device, dtype=target_dtype)
        v_out = torch.empty(kv_out_shape, device=qc.device, dtype=target_dtype) if process_v else torch.empty((0,), device=qc.device, dtype=target_dtype)
        rstd_q = torch.empty((B * L, H_Q), device=qc.device, dtype=rstd_dt) if use_q_norm else torch.empty((0,), device=qc.device, dtype=rstd_dt)
        rstd_k = torch.empty((B * L, H_KV), device=qc.device, dtype=rstd_dt) if use_k_norm else torch.empty((0,), device=qc.device, dtype=rstd_dt)

        if B > 0 and L > 0 and H_Q > 0 and H_KV > 0 and D > 0:
            BLOCK_L = 16
            BLOCK_HD = triton.next_power_of_2(HALF_D)
            n_tiles_l = triton.cdiv(L, BLOCK_L)
            qw_c = _resolve_neg(q_norm_w).contiguous()
            kw_c = _resolve_neg(k_norm_w).contiguous()
            vlam_c = _resolve_neg(v_logit).contiguous() if (process_v and has_v0 and has_v_lam) else qw_c
            cos_c = _resolve_neg(cos).contiguous()
            sin_c = _resolve_neg(sin).contiguous()
            # #1882-3f: chunk `B` <= 32768 so CUDA `gridDim.y <= 65535` never overflows on large batches.
            max_grid_b = 32768
            with _cuda_dev_ctx(qc):
                for b0 in range(0, B, max_grid_b):
                    b1 = min(B, b0 + max_grid_b)
                    b_cur = b1 - b0
                    full_slice = b0 == 0 and b1 == B
                    qc_s = qc if full_slice else qc[b0:b1]
                    kc_s = kc if full_slice else kc[b0:b1]
                    vc_s = (vc if full_slice else vc[b0:b1]) if process_v else qc_s
                    v0c_s = (v0c if full_slice else v0c[b0:b1]) if (process_v and has_v0) else vc_s
                    qo_s = q_out if full_slice else q_out[b0:b1]
                    ko_s = k_out if full_slice else k_out[b0:b1]
                    vo_s = (v_out if full_slice else v_out[b0:b1]) if process_v else ko_s
                    rq_s = (rstd_q if full_slice else rstd_q[b0 * L : b1 * L]) if use_q_norm else qw_c
                    rk_s = (rstd_k if full_slice else rstd_k[b0 * L : b1 * L]) if use_k_norm else kw_c
                    _fa3d_qkv_prep_fwd_kernel[(n_tiles_l, b_cur)](
                        qc_s, kc_s, vc_s, v0c_s,
                        qw_c, kw_c,
                        vlam_c,
                        cos_c, sin_c,
                        qo_s, ko_s, vo_s,
                        rq_s,
                        rk_s,
                        L, n_prefix,
                        H_Q=H_Q, H_KV=H_KV, HALF_D=HALF_D, eps=float(eps),
                        USE_Q_NORM=use_q_norm, USE_K_NORM=use_k_norm, USE_ROPE=use_rope,
                        PROCESS_V=process_v, HAS_V0=has_v0, HAS_V_LAM=has_v_lam,
                        OUT_BHLD=out_bhld,
                        BLOCK_L=BLOCK_L, BLOCK_HD=BLOCK_HD,
                        num_warps=4,
                    )
        return q_out, k_out, v_out, rstd_q, rstd_k

    # Pure PyTorch fallback (strictly non-aliasing custom_op contract; preserves float64 precision)
    forbidden = {t.untyped_storage() for t in (q, k, v, v0, q_norm_w, k_norm_w, v_logit, cos, sin)}
    acc_dt = torch.float64 if target_dtype == torch.float64 else torch.float32
    qf, kf = qc.to(dtype=acc_dt), kc.to(dtype=acc_dt)
    if use_q_norm:
        xhat_q, rstd_q_acc = _fa3d_norm_and_rstd(qf, float(eps))
        rstd_q = rstd_q_acc.to(dtype=rstd_dt).reshape(B * L, H_Q)
        qf = xhat_q * q_norm_w.to(dtype=acc_dt)
    else:
        rstd_q = torch.empty((0,), device=qc.device, dtype=rstd_dt)
    if use_k_norm:
        xhat_k, rstd_k_acc = _fa3d_norm_and_rstd(kf, float(eps))
        rstd_k = rstd_k_acc.to(dtype=rstd_dt).reshape(B * L, H_KV)
        kf = xhat_k * k_norm_w.to(dtype=acc_dt)
    else:
        rstd_k = torch.empty((0,), device=qc.device, dtype=rstd_dt)

    if use_rope and n_prefix < L:
        l_pat = L - int(n_prefix)
        c_t = cos[:l_pat].to(dtype=acc_dt)[None, :, None, :]
        s_t = sin[:l_pat].to(dtype=acc_dt)[None, :, None, :]
        def _rot(t: torch.Tensor) -> torch.Tensor:
            if n_prefix > 0:
                pre, pat = t[:, :n_prefix], t[:, n_prefix:]
                p1, p2 = pat.chunk(2, dim=-1)
                return torch.cat([pre, torch.cat([p1 * c_t - p2 * s_t, p1 * s_t + p2 * c_t], dim=-1)], dim=1)
            p1, p2 = t.chunk(2, dim=-1)
            return torch.cat([p1 * c_t - p2 * s_t, p1 * s_t + p2 * c_t], dim=-1)
        qf = _rot(qf)
        kf = _rot(kf)

    q_out = qf.to(dtype=target_dtype)
    k_out = kf.to(dtype=target_dtype)
    if process_v:
        v_acc_dt = (
            torch.float64
            if (
                target_dtype == torch.float64
                or vc.dtype == torch.float64
                or (has_v0 and v0c.dtype == torch.float64)
            )
            else torch.float32
        )
        vf = vc.to(dtype=v_acc_dt)
        if has_v0:
            lam = torch.sigmoid(v_logit.to(dtype=v_acc_dt)).view(1, 1, H_KV, 1) if has_v_lam else 0.5
            vf = (1.0 - lam) * vf + lam * v0c.to(dtype=v_acc_dt)
        v_out = vf.to(dtype=target_dtype)
    else:
        v_out = torch.empty((0,), device=qc.device, dtype=target_dtype)

    if out_bhld:
        q_out = q_out.transpose(1, 2).contiguous()
        k_out = k_out.transpose(1, 2).contiguous()
        if process_v:
            v_out = v_out.transpose(1, 2).contiguous()

    q_out = _fresh_contig(q_out, forbidden)
    k_out = _fresh_contig(k_out, forbidden)
    v_out = _fresh_contig(v_out, forbidden)
    rstd_q = _fresh_contig(rstd_q, forbidden)
    rstd_k = _fresh_contig(rstd_k, forbidden)
    return q_out, k_out, v_out, rstd_q, rstd_k


@_vos_fa3d_qkv_prep_v1_fwd.register_fake
def _(
    q, k, v, v0, q_norm_w, k_norm_w, v_logit, cos, sin,
    eps, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
):
    B, L, H_Q, H_KV, D, _ = _check_fa3d_prep_fwd_operands(
        q, k, v, v0, q_norm_w, k_norm_w, v_logit, cos, sin,
        n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam,
    )
    target_dtype = _fa3d_resolve_cuda_compute_dtype(q)
    rstd_dt = torch.float64 if target_dtype == torch.float64 else torch.float32
    q_sh = (B, H_Q, L, D) if out_bhld else (B, L, H_Q, D)
    kv_sh = (B, H_KV, L, D) if out_bhld else (B, L, H_KV, D)
    return (
        torch.empty(q_sh, device=q.device, dtype=target_dtype),
        torch.empty(kv_sh, device=q.device, dtype=target_dtype),
        torch.empty(kv_sh, device=q.device, dtype=target_dtype) if process_v else torch.empty((0,), device=q.device, dtype=target_dtype),
        torch.empty((B * L, H_Q), device=q.device, dtype=rstd_dt) if use_q_norm else torch.empty((0,), device=q.device, dtype=rstd_dt),
        torch.empty((B * L, H_KV), device=q.device, dtype=rstd_dt) if use_k_norm else torch.empty((0,), device=q.device, dtype=rstd_dt),
    )


def _vos_fa3d_qkv_prep_v1_fwd_autocast_cuda(
    _keyset, q, k, v, v0, q_norm_w, k_norm_w, v_logit, cos, sin,
    eps, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False), torch._C._ExcludeDispatchKeyGuard(
        torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)
    ):
        q_c = q.to(dtype=dt) if (q.is_cuda and q.dtype in _LOWER_PRECISION_FP_DTYPES and q.dtype != dt) else q
        k_c = k.to(dtype=dt) if (k.is_cuda and k.dtype in _LOWER_PRECISION_FP_DTYPES and k.dtype != dt) else k
        v_c = v.to(dtype=dt) if (process_v and v.is_cuda and v.dtype in _LOWER_PRECISION_FP_DTYPES and v.dtype != dt) else v
        v0_c = v0.to(dtype=dt) if (process_v and has_v0 and v0.is_cuda and v0.dtype in _LOWER_PRECISION_FP_DTYPES and v0.dtype != dt) else v0
        return _vos_fa3d_qkv_prep_v1_fwd._opoverload(
            q_c, k_c, v_c, v0_c, q_norm_w, k_norm_w, v_logit, cos, sin,
            eps, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
        )


_vos_fa3d_qkv_prep_v1_fwd._lib.impl(
    _vos_fa3d_qkv_prep_v1_fwd._name,
    _vos_fa3d_qkv_prep_v1_fwd_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


@torch.library.custom_op("gb300_lab::vos_fa3d_qkv_prep_v1_bwd", mutates_args=())
def _vos_fa3d_qkv_prep_v1_bwd(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dq_out: torch.Tensor,
    dk_out: torch.Tensor,
    dv_out: torch.Tensor,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    process_v: bool,
    has_v0: bool,
    has_v_lam: bool,
    out_bhld: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(dq_in, dk_in, dv_in, dv0, dq_norm_w, dk_norm_w, dv_logit)`."""
    B, L, H_Q, H_KV, D, v0_exp = _check_fa3d_prep_bwd_operands(
        q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k, cos, sin,
        dq_out, dk_out, dv_out, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
    )
    # #1704-2, #1882-3b, & #1992-P1-7: preserve output grad dtypes (`q_dt`, `k_dt`, `v_dt`, `v0_dt`) while matching
    # forward's compute-dtype casts (`fwd_qk_dt`, `fwd_v_dt`, `fwd_v0_dt`) used to form `rstd_q`, `rstd_k`, and `v_logit`.
    q_dt = q_in.dtype
    k_dt = k_in.dtype
    v_dt = v_in.dtype if process_v else q_dt
    v0_dt = v0.dtype if (process_v and has_v0) else q_dt
    fwd_qk_dt = _fa3d_resolve_cuda_compute_dtype(q_in)
    qc = _resolve_neg(q_in.to(dtype=fwd_qk_dt) if q_in.dtype != fwd_qk_dt else q_in).contiguous()
    kc = _resolve_neg(k_in.to(dtype=fwd_qk_dt) if k_in.dtype != fwd_qk_dt else k_in).contiguous()
    if process_v:
        fwd_v_dt = _fa3d_resolve_cuda_compute_dtype(v_in)
        vc = _resolve_neg(v_in.to(dtype=fwd_v_dt) if v_in.dtype != fwd_v_dt else v_in).contiguous()
    else:
        vc = qc
    v0_orig_shape = tuple(int(s) for s in v0.shape) if (process_v and has_v0) else ()
    if process_v and has_v0:
        assert v0_exp is not None
        fwd_v0_dt = _fa3d_resolve_cuda_compute_dtype(v0_exp)
        v0c = _resolve_neg(v0_exp.to(dtype=fwd_v0_dt) if v0_exp.dtype != fwd_v0_dt else v0_exp).contiguous()
    else:
        v0c = vc

    HALF_D = D // 2

    # Ensure last-dim unit stride, resolved sign/conj, and non-negative strides for zero-copy strided reads
    dq_rn = _resolve_neg(dq_out)
    dk_rn = _resolve_neg(dk_out)
    dqo = dq_rn if (dq_rn.stride(-1) == 1 and all(s >= 0 for s in dq_rn.stride())) else dq_rn.contiguous()
    dko = dk_rn if (dk_rn.stride(-1) == 1 and all(s >= 0 for s in dk_rn.stride())) else dk_rn.contiguous()
    if process_v:
        dv_rn = _resolve_neg(dv_out)
        dvo = dv_rn if (dv_rn.stride(-1) == 1 and all(s >= 0 for s in dv_rn.stride())) else dv_rn.contiguous()
    else:
        dvo = dko

    if out_bhld:
        sq_b, sq_h, sq_l, _ = dqo.stride()
        sk_b, sk_h, sk_l, _ = dko.stride()
        sv_b, sv_h, sv_l, _ = dvo.stride()
    else:
        sq_b, sq_l, sq_h, _ = dqo.stride()
        sk_b, sk_l, sk_h, _ = dko.stride()
        sv_b, sv_l, sv_h, _ = dvo.stride()

    can_triton_bwd = (
        _HAS_TRITON
        and qc.is_cuda
        and qc.dtype in _LOWER_PRECISION_FP_DTYPES
        and kc.dtype in _LOWER_PRECISION_FP_DTYPES
        and (not process_v or vc.dtype in _LOWER_PRECISION_FP_DTYPES)
        and (not (process_v and has_v0) or v0c.dtype in _LOWER_PRECISION_FP_DTYPES)
        and dqo.dtype in _LOWER_PRECISION_FP_DTYPES
        and dko.dtype in _LOWER_PRECISION_FP_DTYPES
        and (not process_v or dvo.dtype in _LOWER_PRECISION_FP_DTYPES)
        and D % 2 == 0
        and D <= 512
    )
    if can_triton_bwd:
        dq_in = torch.empty((B, L, H_Q, D), device=qc.device, dtype=q_dt)
        dk_in = torch.empty((B, L, H_KV, D), device=qc.device, dtype=k_dt)
        dv_in = torch.empty((B, L, H_KV, D), device=qc.device, dtype=v_dt) if process_v else torch.empty((0,), device=qc.device, dtype=v_dt)
        dv0 = torch.empty((B, L, H_KV, D), device=qc.device, dtype=v0_dt) if (process_v and has_v0) else torch.empty((0,), device=qc.device, dtype=v0_dt)

        if B > 0 and L > 0 and H_Q > 0 and H_KV > 0 and D > 0:
            BLOCK_L = 16
            BLOCK_HD = triton.next_power_of_2(HALF_D)
            n_tiles_l = triton.cdiv(L, BLOCK_L)
            total_tiles = B * n_tiles_l
            target_progs = 592
            tiles_per_prog = max(1, triton.cdiv(total_tiles, target_progs))
            n_progs = triton.cdiv(total_tiles, tiles_per_prog)

            dqw_part = torch.empty((n_progs, D), device=qc.device, dtype=torch.float32) if use_q_norm else torch.empty((1,), device=qc.device, dtype=torch.float32)
            dkw_part = torch.empty((n_progs, D), device=qc.device, dtype=torch.float32) if use_k_norm else torch.empty((1,), device=qc.device, dtype=torch.float32)
            dvlam_part = torch.empty((n_progs, H_KV), device=qc.device, dtype=torch.float32) if (process_v and has_v0 and has_v_lam) else torch.empty((1,), device=qc.device, dtype=torch.float32)

            qw_c = _resolve_neg(q_norm_w).contiguous()
            kw_c = _resolve_neg(k_norm_w).contiguous()
            vlam_c = _resolve_neg(v_logit).contiguous() if (process_v and has_v0 and has_v_lam) else qw_c
            rq_c = _resolve_neg(rstd_q).contiguous() if use_q_norm else qw_c
            rk_c = _resolve_neg(rstd_k).contiguous() if use_k_norm else kw_c
            cos_c = _resolve_neg(cos).contiguous()
            sin_c = _resolve_neg(sin).contiguous()
            bwd_warps = 8 if (
                qc.dtype == torch.float32
                or kc.dtype == torch.float32
                or dqo.dtype == torch.float32
                or dko.dtype == torch.float32
                or (process_v and (vc.dtype == torch.float32 or dvo.dtype == torch.float32))
                or (process_v and has_v0 and v0c.dtype == torch.float32)
            ) else 4
            with _cuda_dev_ctx(qc):
                _fa3d_qkv_prep_bwd_kernel[(n_progs,)](
                    qc, kc, vc, v0c,
                    qw_c, kw_c,
                    vlam_c,
                    rq_c,
                    rk_c,
                    cos_c, sin_c,
                    dqo, dko, dvo,
                    dq_in, dk_in, dv_in if process_v else dk_in, dv0 if (process_v and has_v0) else dk_in,
                    dqw_part, dkw_part, dvlam_part,
                    sq_b, sq_l, sq_h,
                    sk_b, sk_l, sk_h,
                    sv_b, sv_l, sv_h,
                    B, L, n_prefix,
                    n_tiles_l, total_tiles, tiles_per_prog,
                    H_Q=H_Q, H_KV=H_KV, HALF_D=HALF_D,
                    USE_Q_NORM=use_q_norm, USE_K_NORM=use_k_norm, USE_ROPE=use_rope,
                    PROCESS_V=process_v, HAS_V0=has_v0, HAS_V_LAM=has_v_lam,
                    BLOCK_L=BLOCK_L, BLOCK_HD=BLOCK_HD,
                    num_warps=bwd_warps,
                )
            dqw = dqw_part.sum(dim=0).to(dtype=q_norm_w.dtype) if use_q_norm else torch.empty((0,), device=qc.device, dtype=q_norm_w.dtype)
            dkw = dkw_part.sum(dim=0).to(dtype=k_norm_w.dtype) if use_k_norm else torch.empty((0,), device=qc.device, dtype=k_norm_w.dtype)
            dvlam = dvlam_part.sum(dim=0).to(dtype=v_logit.dtype) if (process_v and has_v0 and has_v_lam) else torch.empty((0,), device=qc.device, dtype=v_logit.dtype)
        else:
            dqw = torch.zeros((D,), device=qc.device, dtype=q_norm_w.dtype) if use_q_norm else torch.empty((0,), device=qc.device, dtype=q_norm_w.dtype)
            dkw = torch.zeros((D,), device=qc.device, dtype=k_norm_w.dtype) if use_k_norm else torch.empty((0,), device=qc.device, dtype=k_norm_w.dtype)
            dvlam = torch.zeros((H_KV,), device=qc.device, dtype=v_logit.dtype) if (process_v and has_v0 and has_v_lam) else torch.empty((0,), device=qc.device, dtype=v_logit.dtype)

        if process_v and has_v0 and v0_orig_shape != (B, L, H_KV, D):
            red_dims = tuple(i for i in range(4) if v0_orig_shape[i] == 1 and (B, L, H_KV, D)[i] != 1)
            dv0 = dv0.float().sum(dim=red_dims, keepdim=True).to(dtype=v0_dt).contiguous()
        return dq_in, dk_in, dv_in, dv0, dqw, dkw, dvlam

    # Pure PyTorch reference fallback (strictly non-aliasing custom_op contract; preserves float64 precision)
    forbidden = {
        t.untyped_storage()
        for t in (q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k, cos, sin, dq_out, dk_out, dv_out)
    }
    qk_acc_dt = (
        torch.float64
        if (
            q_dt == torch.float64
            or k_dt == torch.float64
            or dqo.dtype == torch.float64
            or dko.dtype == torch.float64
        )
        else torch.float32
    )
    dq_blhd = dqo.transpose(1, 2).to(dtype=qk_acc_dt) if out_bhld else dqo.to(dtype=qk_acc_dt)
    dk_blhd = dko.transpose(1, 2).to(dtype=qk_acc_dt) if out_bhld else dko.to(dtype=qk_acc_dt)
    if use_rope and n_prefix < L:
        l_pat = L - int(n_prefix)
        c_t = cos[:l_pat].to(dtype=qk_acc_dt)[None, :, None, :]
        s_t = sin[:l_pat].to(dtype=qk_acc_dt)[None, :, None, :]
        def _inv_rot(t: torch.Tensor) -> torch.Tensor:
            if n_prefix > 0:
                pre, pat = t[:, :n_prefix], t[:, n_prefix:]
                p1, p2 = pat.chunk(2, dim=-1)
                return torch.cat([pre, torch.cat([p1 * c_t + p2 * s_t, -p1 * s_t + p2 * c_t], dim=-1)], dim=1)
            p1, p2 = t.chunk(2, dim=-1)
            return torch.cat([p1 * c_t + p2 * s_t, -p1 * s_t + p2 * c_t], dim=-1)
        duq = _inv_rot(dq_blhd)
        duk = _inv_rot(dk_blhd)
    else:
        duq, duk = dq_blhd, dk_blhd

    if use_q_norm:
        qf_acc = qc.to(dtype=qk_acc_dt)
        rq = rstd_q.view(B, L, H_Q, 1).to(dtype=qk_acc_dt)
        xhq = _fa3d_xhat_from_rstd(qf_acc, rq, 0.0)
        dqw = (duq * xhq).sum(dim=(0, 1, 2)).to(dtype=q_norm_w.dtype)
        wduq = duq * q_norm_w.to(dtype=qk_acc_dt)
        cq = (wduq * xhq).mean(dim=-1, keepdim=True)
        dq_in = ((wduq - xhq * cq) * rq).to(dtype=q_dt)
    else:
        dq_in = duq.to(dtype=q_dt)
        dqw = torch.empty((0,), device=qc.device, dtype=q_norm_w.dtype)

    if use_k_norm:
        kf_acc = kc.to(dtype=qk_acc_dt)
        rk = rstd_k.view(B, L, H_KV, 1).to(dtype=qk_acc_dt)
        xhk = _fa3d_xhat_from_rstd(kf_acc, rk, 0.0)
        dkw = (duk * xhk).sum(dim=(0, 1, 2)).to(dtype=k_norm_w.dtype)
        wduk = duk * k_norm_w.to(dtype=qk_acc_dt)
        ck = (wduk * xhk).mean(dim=-1, keepdim=True)
        dk_in = ((wduk - xhk * ck) * rk).to(dtype=k_dt)
    else:
        dk_in = duk.to(dtype=k_dt)
        dkw = torch.empty((0,), device=qc.device, dtype=k_norm_w.dtype)

    if process_v:
        v_acc_dt = (
            torch.float64
            if (
                v_dt == torch.float64
                or v0_dt == torch.float64
                or dvo.dtype == torch.float64
                or (has_v0 and has_v_lam and v_logit.dtype == torch.float64)
            )
            else torch.float32
        )
        dv_blhd = dvo.transpose(1, 2).to(dtype=v_acc_dt) if out_bhld else dvo.to(dtype=v_acc_dt)
        if has_v0:
            lam = torch.sigmoid(v_logit.to(dtype=v_acc_dt)).view(1, 1, H_KV, 1) if has_v_lam else 0.5
            dv_in = ((1.0 - lam) * dv_blhd).to(dtype=v_dt)
            dv0_f = lam * dv_blhd
            if v0_orig_shape != (B, L, H_KV, D):
                red_dims = tuple(i for i in range(4) if v0_orig_shape[i] == 1 and (B, L, H_KV, D)[i] != 1)
                dv0_f = dv0_f.sum(dim=red_dims, keepdim=True)
            dv0 = dv0_f.to(dtype=v0_dt)
            if has_v_lam:
                dlam = (dv_blhd * (v0c.to(dtype=v_acc_dt) - vc.to(dtype=v_acc_dt))).sum(dim=(0, 1, 3))
                lam_1d = torch.sigmoid(v_logit.to(dtype=v_acc_dt))
                dvlam = (dlam * lam_1d * (1.0 - lam_1d)).to(dtype=v_logit.dtype)
            else:
                dvlam = torch.empty((0,), device=qc.device, dtype=v_logit.dtype)
        else:
            dv_in = dv_blhd.to(dtype=v_dt)
            dv0 = torch.empty((0,), device=qc.device, dtype=v0_dt)
            dvlam = torch.empty((0,), device=qc.device, dtype=v_logit.dtype)
    else:
        dv_in = torch.empty((0,), device=qc.device, dtype=v_dt)
        dv0 = torch.empty((0,), device=qc.device, dtype=v0_dt)
        dvlam = torch.empty((0,), device=qc.device, dtype=v_logit.dtype)

    dq_in = _fresh_contig(dq_in, forbidden)
    dk_in = _fresh_contig(dk_in, forbidden)
    dv_in = _fresh_contig(dv_in, forbidden)
    dv0 = _fresh_contig(dv0, forbidden)
    dqw = _fresh_contig(dqw, forbidden)
    dkw = _fresh_contig(dkw, forbidden)
    dvlam = _fresh_contig(dvlam, forbidden)
    return dq_in, dk_in, dv_in, dv0, dqw, dkw, dvlam


@_vos_fa3d_qkv_prep_v1_bwd.register_fake
def _(
    q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k, cos, sin,
    dq_out, dk_out, dv_out, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
):
    B, L, H_Q, H_KV, D, _ = _check_fa3d_prep_bwd_operands(
        q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k, cos, sin,
        dq_out, dk_out, dv_out, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
    )
    q_dt = q_in.dtype
    k_dt = k_in.dtype
    v_dt = v_in.dtype if process_v else q_dt
    v0_dt = v0.dtype if (process_v and has_v0) else q_dt
    v0_sh = tuple(v0.shape) if (process_v and has_v0) else (0,)
    return (
        torch.empty((B, L, H_Q, D), device=q_in.device, dtype=q_dt),
        torch.empty((B, L, H_KV, D), device=q_in.device, dtype=k_dt),
        torch.empty((B, L, H_KV, D), device=q_in.device, dtype=v_dt) if process_v else torch.empty((0,), device=q_in.device, dtype=v_dt),
        torch.empty(v0_sh, device=q_in.device, dtype=v0_dt) if (process_v and has_v0) else torch.empty((0,), device=q_in.device, dtype=v0_dt),
        torch.empty((D,), device=q_in.device, dtype=q_norm_w.dtype) if use_q_norm else torch.empty((0,), device=q_in.device, dtype=q_norm_w.dtype),
        torch.empty((D,), device=q_in.device, dtype=k_norm_w.dtype) if use_k_norm else torch.empty((0,), device=q_in.device, dtype=k_norm_w.dtype),
        torch.empty((H_KV,), device=q_in.device, dtype=v_logit.dtype) if (process_v and has_v0 and has_v_lam) else torch.empty((0,), device=q_in.device, dtype=v_logit.dtype),
    )


def _vos_fa3d_qkv_prep_v1_bwd_autocast_cuda(
    _keyset, q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k, cos, sin,
    dq_out, dk_out, dv_out, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
):
    with torch.amp.autocast("cuda", enabled=False), torch._C._ExcludeDispatchKeyGuard(
        torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)
    ):
        return _vos_fa3d_qkv_prep_v1_bwd._opoverload(
            q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit, rstd_q, rstd_k, cos, sin,
            dq_out, dk_out, dv_out, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
        )


_vos_fa3d_qkv_prep_v1_bwd._lib.impl(
    _vos_fa3d_qkv_prep_v1_bwd._name,
    _vos_fa3d_qkv_prep_v1_bwd_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


@torch.library.custom_op("gb300_lab::vos_fa3d_rope_cs_bwd_v1", mutates_args=())
def _vos_fa3d_rope_cs_bwd_v1(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dq_out: torch.Tensor,
    dk_out: torch.Tensor,
    eps: float,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    out_bhld: bool,
    has_dq: bool = True,
    has_dk: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32/FP64 `(dcos, dsin)` backward for learnable RoPE tables (autocast- & unused-branch `NaN`-safe, #1882-3c)."""
    forbidden = {
        t.untyped_storage() for t in (q_in, k_in, q_norm_w, k_norm_w, rstd_q, rstd_k, cos, sin, dq_out, dk_out)
    }
    B, L, H_Q, _D = q_in.shape
    H_KV = k_in.shape[2]
    np_i = int(n_prefix)
    if int(B) == 0 or int(L) <= np_i or (not has_dq and not has_dk):
        dcos = _fresh_contig(torch.zeros_like(cos), forbidden)
        dsin = _fresh_contig(torch.zeros_like(sin), forbidden)
        return dcos, dsin

    acc_dt = (
        torch.float64
        if (
            q_in.dtype == torch.float64
            or k_in.dtype == torch.float64
            or cos.dtype == torch.float64
            or sin.dtype == torch.float64
            or (has_dq and dq_out.dtype == torch.float64)
            or (has_dk and dk_out.dtype == torch.float64)
        )
        else torch.float32
    )
    l_pat = int(L) - np_i
    dcos_pat: torch.Tensor | None = None
    dsin_pat: torch.Tensor | None = None

    fwd_qk_dt = _fa3d_resolve_cuda_compute_dtype(q_in)
    if has_dq:
        dq_blhd = (dq_out.transpose(1, 2) if out_bhld else dq_out)[:, np_i:].to(dtype=acc_dt)
        q_cast = q_in.to(dtype=fwd_qk_dt) if q_in.dtype != fwd_qk_dt else q_in
        q_pat = q_cast[:, np_i:].to(dtype=acc_dt)
        if use_q_norm:
            if q_cast.dtype == torch.float64 and rstd_q.dtype != torch.float64:
                xhq, _ = _fa3d_norm_and_rstd(q_pat, float(eps))
            else:
                rq = rstd_q.view(B, L, H_Q, 1)[:, np_i:].to(dtype=acc_dt)
                xhq = _fa3d_xhat_from_rstd(q_pat, rq, float(eps))
            uq = xhq * q_norm_w.to(dtype=acc_dt)
        else:
            uq = q_pat
        uq1, uq2 = uq.chunk(2, dim=-1)
        dyq1, dyq2 = dq_blhd.chunk(2, dim=-1)
        dcos_pat = (dyq1 * uq1 + dyq2 * uq2).sum(dim=(0, 2))
        dsin_pat = (-dyq1 * uq2 + dyq2 * uq1).sum(dim=(0, 2))

    if has_dk:
        dk_blhd = (dk_out.transpose(1, 2) if out_bhld else dk_out)[:, np_i:].to(dtype=acc_dt)
        k_cast = k_in.to(dtype=fwd_qk_dt) if k_in.dtype != fwd_qk_dt else k_in
        k_pat = k_cast[:, np_i:].to(dtype=acc_dt)
        if use_k_norm:
            if k_cast.dtype == torch.float64 and rstd_k.dtype != torch.float64:
                xhk, _ = _fa3d_norm_and_rstd(k_pat, float(eps))
            else:
                rk = rstd_k.view(B, L, H_KV, 1)[:, np_i:].to(dtype=acc_dt)
                xhk = _fa3d_xhat_from_rstd(k_pat, rk, float(eps))
            uk = xhk * k_norm_w.to(dtype=acc_dt)
        else:
            uk = k_pat
        uk1, uk2 = uk.chunk(2, dim=-1)
        dyk1, dyk2 = dk_blhd.chunk(2, dim=-1)
        dcos_k = (dyk1 * uk1 + dyk2 * uk2).sum(dim=(0, 2))
        dsin_k = (-dyk1 * uk2 + dyk2 * uk1).sum(dim=(0, 2))
        dcos_pat = dcos_k if dcos_pat is None else (dcos_pat + dcos_k)
        dsin_pat = dsin_k if dsin_pat is None else (dsin_pat + dsin_k)

    assert dcos_pat is not None and dsin_pat is not None
    if int(cos.shape[0]) > l_pat:
        pad_rows = int(cos.shape[0]) - l_pat
        dcos_pat = F.pad(dcos_pat, (0, 0, 0, pad_rows))
        dsin_pat = F.pad(dsin_pat, (0, 0, 0, pad_rows))

    dcos = _fresh_contig(dcos_pat.to(dtype=cos.dtype), forbidden)
    dsin = _fresh_contig(dsin_pat.to(dtype=sin.dtype), forbidden)
    return dcos, dsin


@_vos_fa3d_rope_cs_bwd_v1.register_fake
def _(
    q_in, k_in, q_norm_w, k_norm_w, rstd_q, rstd_k, cos, sin,
    dq_out, dk_out, eps, n_prefix, use_q_norm, use_k_norm, out_bhld,
    has_dq=True, has_dk=True,
):
    return (
        torch.empty_like(cos, memory_format=torch.contiguous_format),
        torch.empty_like(sin, memory_format=torch.contiguous_format),
    )


def _vos_fa3d_rope_cs_bwd_autocast_cuda(
    _keyset, q_in, k_in, q_norm_w, k_norm_w, rstd_q, rstd_k, cos, sin,
    dq_out, dk_out, eps, n_prefix, use_q_norm, use_k_norm, out_bhld,
    has_dq=True, has_dk=True,
):
    with torch.amp.autocast("cuda", enabled=False), torch._C._ExcludeDispatchKeyGuard(
        torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)
    ):
        return _vos_fa3d_rope_cs_bwd_v1._opoverload(
            q_in, k_in, q_norm_w, k_norm_w, rstd_q, rstd_k, cos, sin,
            dq_out, dk_out, eps, n_prefix, use_q_norm, use_k_norm, out_bhld,
            has_dq, has_dk,
        )


_vos_fa3d_rope_cs_bwd_v1._lib.impl(
    _vos_fa3d_rope_cs_bwd_v1._name,
    _vos_fa3d_rope_cs_bwd_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)


def _vos_fa3d_qkv_prep_v1_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    (
        q, k, v, v0, q_norm_w, k_norm_w, v_logit, cos, sin,
        eps, n_prefix, use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, out_bhld,
    ) = inputs
    q_out, _k_out, _v_out, rstd_q, rstd_k = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(
        _prep_save_for_bwd(q),
        _prep_save_for_bwd(k),
        _prep_save_for_bwd(v),
        _prep_save_for_bwd(v0),
        _prep_save_for_bwd(q_norm_w),
        _prep_save_for_bwd(k_norm_w),
        _prep_save_for_bwd(v_logit),
        _prep_save_for_bwd(rstd_q),
        _prep_save_for_bwd(rstd_k),
        _prep_save_for_bwd(cos),
        _prep_save_for_bwd(sin),
    )
    ctx.meta = (
        float(eps),
        int(n_prefix),
        bool(use_q_norm),
        bool(use_k_norm),
        bool(use_rope),
        bool(process_v),
        bool(has_v0),
        bool(has_v_lam),
        bool(out_bhld),
        q_out.dtype,
    )


def _vos_fa3d_qkv_prep_v1_autograd_bwd(
    ctx: Any,
    dq_out: torch.Tensor | None,
    dk_out: torch.Tensor | None,
    dv_out: torch.Tensor | None,
    _drstd_q: torch.Tensor | None,
    _drstd_k: torch.Tensor | None,
):
    if dq_out is None and dk_out is None and dv_out is None:
        return (None,) * 18
    if not any(bool(ctx.needs_input_grad[i]) for i in range(9)):
        return (None,) * 18

    q, k, v, v0_arg, qw_arg, kw_arg, vlam_arg, rstd_q, rstd_k, cos_arg, sin_arg = ctx.saved_tensors
    (
        eps, n_prefix, use_q_norm, use_k_norm, use_rope,
        process_v, has_v0, has_v_lam, out_bhld, out_dtype,
    ) = ctx.meta
    B, L, H_Q, D = q.shape
    H_KV = k.shape[2]
    q_sh = (B, H_Q, L, D) if out_bhld else (B, L, H_Q, D)
    kv_sh = (B, H_KV, L, D) if out_bhld else (B, L, H_KV, D)
    has_dq = dq_out is not None
    has_dk = dk_out is not None
    has_dv = bool(process_v and dv_out is not None)
    dqo = dq_out if has_dq else torch.zeros(q_sh, device=q.device, dtype=out_dtype)
    dko = dk_out if has_dk else torch.zeros(kv_sh, device=k.device, dtype=out_dtype)
    use_qn_bwd = bool(use_q_norm and has_dq)
    use_kn_bwd = bool(use_k_norm and has_dk)
    proc_v_bwd = bool(process_v and has_dv)
    has_v0_bwd = bool(proc_v_bwd and has_v0)
    has_vlam_bwd = bool(has_v0_bwd and has_v_lam)
    dvo = dv_out if proc_v_bwd else dko

    need_dcos = bool(use_rope and ctx.needs_input_grad[7])
    need_dsin = bool(use_rope and ctx.needs_input_grad[8])
    dcos_raw: torch.Tensor | None = None
    dsin_raw: torch.Tensor | None = None
    with torch.amp.autocast("cuda", enabled=False):
        dq_in, dk_in, dv_in_raw, dv0_raw, dqw_raw, dkw_raw, dvlam_raw = _vos_fa3d_qkv_prep_v1_bwd(
            q, k, v, v0_arg, qw_arg, kw_arg, vlam_arg, rstd_q, rstd_k, cos_arg, sin_arg,
            dqo, dko, dvo,
            n_prefix, use_qn_bwd, use_kn_bwd, use_rope, proc_v_bwd, has_v0_bwd, has_vlam_bwd, out_bhld,
        )
        if need_dcos or need_dsin:
            dcos_raw, dsin_raw = _vos_fa3d_rope_cs_bwd_v1(
                q, k, qw_arg, kw_arg, rstd_q, rstd_k, cos_arg, sin_arg,
                dqo, dko, eps, n_prefix, use_q_norm, use_k_norm, out_bhld,
                has_dq, has_dk,
            )

    dq_ret = (dq_in if has_dq else torch.zeros_like(q)) if ctx.needs_input_grad[0] else None
    dk_ret = (dk_in if has_dk else torch.zeros_like(k)) if ctx.needs_input_grad[1] else None
    if process_v and ctx.needs_input_grad[2]:
        dv_ret = dv_in_raw if proc_v_bwd else torch.zeros_like(v)
    else:
        dv_ret = None
    if process_v and has_v0 and ctx.needs_input_grad[3]:
        dv0_ret = dv0_raw if has_v0_bwd else torch.zeros_like(v0_arg)
    else:
        dv0_ret = None
    dqw_ret = (dqw_raw if use_qn_bwd else torch.zeros_like(qw_arg)) if (use_q_norm and ctx.needs_input_grad[4]) else None
    dkw_ret = (dkw_raw if use_kn_bwd else torch.zeros_like(kw_arg)) if (use_k_norm and ctx.needs_input_grad[5]) else None
    dvlam_ret = (
        (dvlam_raw if has_vlam_bwd else torch.zeros_like(vlam_arg))
        if (process_v and has_v0 and has_v_lam and ctx.needs_input_grad[6])
        else None
    )
    return (
        dq_ret, dk_ret, dv_ret, dv0_ret, dqw_ret, dkw_ret, dvlam_ret,
        dcos_raw if need_dcos else None,
        dsin_raw if need_dsin else None,
        None, None, None, None, None, None, None, None, None,
    )


_vos_fa3d_qkv_prep_v1_fwd.register_autograd(
    _vos_fa3d_qkv_prep_v1_autograd_bwd,
    setup_context=_vos_fa3d_qkv_prep_v1_setup_ctx,
)


@torch.library.custom_op("gb300_lab::mxfp8_quant_bhld_to_blc_v1", mutates_args=())
def _mxfp8_quant_bhld_to_blc_v1(
    x_bhld: torch.Tensor,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x_bhld.ndim != 4:
        raise ValueError(f"Expected 4D [B, H, L, D] tensor, got shape {tuple(x_bhld.shape)}")
    target_dtype = _fa3d_resolve_cuda_compute_dtype(x_bhld)
    xc = _resolve_neg(x_bhld.to(dtype=target_dtype) if x_bhld.dtype != target_dtype else x_bhld)
    if xc.stride(-1) != 1 or any(s < 0 for s in xc.stride()):
        xc = xc.contiguous()
    B, H, L, D = xc.shape
    C = H * D
    if D % 32 != 0 or C % 32 != 0:
        raise ValueError(f"mxfp8_quant_bhld_to_blc_v1 requires D%32==0 and H*D%32==0, got H={H}, D={D}")
    R = B * L
    R_pad = _pad_up(R, 32)
    out_fp8 = torch.float8_e4m3fn
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)

    if R == 0 or C == 0:
        return (
            torch.empty((R_pad, C), device=xc.device, dtype=out_fp8),
            torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=xc.device, dtype=torch.float8_e8m0fnu),
            torch.empty((C, R_pad), device=xc.device, dtype=out_fp8) if dual_axis else torch.empty((0,), device=xc.device, dtype=out_fp8),
            torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=xc.device, dtype=torch.float8_e8m0fnu) if dual_axis else torch.empty((0,), device=xc.device, dtype=torch.float8_e8m0fnu),
        )

    if _HAS_TRITON and xc.is_cuda and xc.dtype in _LOWER_PRECISION_FP_DTYPES:
        q_row = torch.empty((R_pad, C), device=xc.device, dtype=out_fp8)
        s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=xc.device, dtype=torch.uint8)
        if dual_axis:
            q_col_t = torch.empty((C, R_pad), device=xc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=xc.device, dtype=torch.uint8)
        else:
            q_col_t = torch.empty((0,), device=xc.device, dtype=out_fp8)
            s_col_u8 = torch.empty((0,), device=xc.device, dtype=torch.uint8)

        sb, sh, sl, _ = xc.stride()
        with _cuda_dev_ctx(xc):
            _mxfp8_quant_bhld_to_blc_kernel[(num_r_tiles, num_c_tiles)](
                xc,
                q_row,
                s_row_u8.view(-1),
                q_col_t if dual_axis else q_row,
                s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
                sb, sh, sl,
                L, R, R_pad, C,
                D=D,
                num_r_tiles=num_r_tiles,
                num_c_tiles=num_c_tiles,
                FP8_MAX=FP8_E4M3_MAX,
                DUAL_AXIS=dual_axis,
                num_warps=8,
            )
        return q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu)

    x_2d = xc.transpose(1, 2).reshape(R, C).contiguous()
    x_pad = F.pad(x_2d, (0, 0, 0, R_pad - R)) if R_pad != R else x_2d
    q_row, s_row = _quantize_mxfp8_axis_pytorch(x_pad, out_is_e5m2=False)
    if dual_axis:
        q_col_t, s_col = _quantize_mxfp8_axis_pytorch(x_pad.t().contiguous(), out_is_e5m2=False)
    else:
        q_col_t = torch.empty((0,), device=xc.device, dtype=out_fp8)
        s_col = torch.empty((0,), device=xc.device, dtype=torch.float8_e8m0fnu)
    return q_row, s_row, q_col_t, s_col


@_mxfp8_quant_bhld_to_blc_v1.register_fake
def _(x_bhld: torch.Tensor, dual_axis: bool):
    B, H, L, D = x_bhld.shape
    R = B * L
    C = H * D
    R_pad = _pad_up(R, 32)
    out_fp8 = torch.float8_e4m3fn
    num_r_tiles = _ceil_div(R_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    q_row = torch.empty((R_pad, C), device=x_bhld.device, dtype=out_fp8)
    s_row = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=x_bhld.device, dtype=torch.float8_e8m0fnu)
    if dual_axis:
        q_col_t = torch.empty((C, R_pad), device=x_bhld.device, dtype=out_fp8)
        s_col = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=x_bhld.device, dtype=torch.float8_e8m0fnu)
    else:
        q_col_t = torch.empty((0,), device=x_bhld.device, dtype=out_fp8)
        s_col = torch.empty((0,), device=x_bhld.device, dtype=torch.float8_e8m0fnu)
    return q_row, s_row, q_col_t, s_col


def _mxfp8_quant_bhld_to_blc_autocast_cuda(_keyset, x_bhld: torch.Tensor, dual_axis: bool):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False), torch._C._ExcludeDispatchKeyGuard(
        torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA)
    ):
        x_c = (
            x_bhld.to(dtype=dt)
            if (x_bhld.is_cuda and x_bhld.dtype in _LOWER_PRECISION_FP_DTYPES and x_bhld.dtype != dt)
            else x_bhld
        )
        return _mxfp8_quant_bhld_to_blc_v1._opoverload(x_c, dual_axis)


_mxfp8_quant_bhld_to_blc_v1._lib.impl(
    _mxfp8_quant_bhld_to_blc_v1._name,
    _mxfp8_quant_bhld_to_blc_autocast_cuda,
    "AutocastCUDA",
    with_keyset=True,
)

# Public aliases
mxfp8_quant_bhld_to_blc_v1 = _mxfp8_quant_bhld_to_blc_v1


# =============================================================================
# Autograd Wrappers: vos_fa3d_qkv_prep_v1 & fused_bhld_out_proj_mxfp8
# =============================================================================


def _is_tracing_or_compiling() -> bool:
    if torch.compiler.is_compiling():
        return True
    pm = sys.modules.get("torch.fx.experimental.proxy_tensor")
    return pm is not None and pm.get_proxy_mode() is not None


def _has_oob_initialized_cuda_fake(*tensors: Any) -> bool:
    if torch.compiler.is_compiling() or not torch.cuda.is_initialized():
        return False
    n_dev = int(torch.cuda.device_count())
    for t in tensors:
        if isinstance(t, torch.Tensor) and _is_fake_tensor(t) and t.device.type == "cuda":
            idx = 0 if t.device.index is None else int(t.device.index)
            if idx < 0 or idx >= n_dev:
                return True
    return False


def _fake_mode_ctx(*tensors: Any):
    if torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is not None:
        return contextlib.nullcontext()
    for t in tensors:
        if isinstance(t, torch.Tensor):
            fmode = getattr(t, "fake_mode", None)
            if fmode is not None:
                return fmode
    return contextlib.nullcontext()


def _make_oob_fake_out(
    ref: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype, want_grad: bool
) -> torch.Tensor:
    with torch.no_grad(), _fake_mode_ctx(ref):
        return ref.new_empty(shape, dtype=dtype, requires_grad=bool(want_grad))


class _FusedFA3DQKVPrepFnImpl(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        v0: torch.Tensor | None,
        q_norm_w: torch.Tensor | None,
        k_norm_w: torch.Tensor | None,
        v_logit: torch.Tensor | None,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        n_prefix: int,
        out_bhld: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        use_q_norm = q_norm_w is not None
        use_k_norm = k_norm_w is not None
        use_rope = cos is not None and sin is not None
        has_v0 = v0 is not None
        has_v_lam = has_v0 and (v_logit is not None)
        process_v = bool(has_v0 or out_bhld)

        q_orig_dt, k_orig_dt, v_orig_dt = q.dtype, k.dtype, v.dtype
        v0_orig_dt = v0.dtype if v0 is not None else q.dtype
        if q.is_cuda and torch.is_autocast_enabled("cuda"):
            ac_dt = torch.get_autocast_dtype("cuda")
            q_eff = q.to(dtype=ac_dt) if (q.dtype in _LOWER_PRECISION_FP_DTYPES and q.dtype != ac_dt) else q
            k_eff = k.to(dtype=ac_dt) if (k.dtype in _LOWER_PRECISION_FP_DTYPES and k.dtype != ac_dt) else k
            v_eff = v.to(dtype=ac_dt) if (v.dtype in _LOWER_PRECISION_FP_DTYPES and v.dtype != ac_dt) else v
            v0_eff = (
                (v0.to(dtype=ac_dt) if (v0.dtype in _LOWER_PRECISION_FP_DTYPES and v0.dtype != ac_dt) else v0)
                if v0 is not None
                else None
            )
        else:
            q_eff, k_eff, v_eff, v0_eff = q, k, v, v0

        B, L, H_Q, D = q_eff.shape
        H_KV = k_eff.shape[2]
        dummy_w = q_eff.new_empty((D,), dtype=torch.float32)
        dummy_v = q_eff.new_empty((0,), dtype=q_eff.dtype)
        dummy_lam = q_eff.new_empty((H_KV,), dtype=torch.float32)
        dummy_cs = q_eff.new_empty((1, D // 2), dtype=torch.float32)

        v0_arg = v0_eff if (has_v0 and v0_eff is not None) else dummy_v
        qw_arg = q_norm_w if use_q_norm else dummy_w
        kw_arg = k_norm_w if use_k_norm else dummy_w
        vlam_arg = v_logit if has_v_lam else dummy_lam
        cos_arg = cos if use_rope else dummy_cs
        sin_arg = sin if use_rope else dummy_cs

        with torch.amp.autocast("cuda", enabled=False):
            q_out, k_out, v_out_raw, rstd_q, rstd_k = _vos_fa3d_qkv_prep_v1_fwd(
                q_eff, k_eff, v_eff, v0_arg, qw_arg, kw_arg, vlam_arg, cos_arg, sin_arg,
                float(eps), int(n_prefix),
                use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, bool(out_bhld),
            )
        if process_v:
            v_out = v_out_raw
        else:
            v_out = v_eff.to(dtype=q_out.dtype) if v_eff.dtype != q_out.dtype else v_eff

        # #1882-3d: clone inference-mode operands under `inference_mode(False)` so later autograd unpack succeeds.
        ctx.save_for_backward(
            _prep_save_for_bwd(q_eff),
            _prep_save_for_bwd(k_eff),
            _prep_save_for_bwd(v_eff),
            _prep_save_for_bwd(v0_arg),
            _prep_save_for_bwd(qw_arg),
            _prep_save_for_bwd(kw_arg),
            _prep_save_for_bwd(vlam_arg),
            _prep_save_for_bwd(rstd_q),
            _prep_save_for_bwd(rstd_k),
            _prep_save_for_bwd(cos_arg),
            _prep_save_for_bwd(sin_arg),
        )
        ctx.meta = (
            float(eps),
            int(n_prefix),
            use_q_norm,
            use_k_norm,
            use_rope,
            process_v,
            has_v0,
            has_v_lam,
            bool(out_bhld),
            q_out.dtype,
            q_orig_dt,
            k_orig_dt,
            v_orig_dt,
            v0_orig_dt,
        )
        return q_out, k_out, v_out

    @staticmethod
    def backward(
        ctx: Any,
        dq_out: torch.Tensor | None,
        dk_out: torch.Tensor | None,
        dv_out: torch.Tensor | None,
    ):
        if dq_out is None and dk_out is None and dv_out is None:
            return (None,) * 12
        if not any(bool(ctx.needs_input_grad[i]) for i in range(9)):
            return (None,) * 12

        q, k, v, v0_arg, qw_arg, kw_arg, vlam_arg, rstd_q, rstd_k, cos_arg, sin_arg = ctx.saved_tensors
        (
            eps,
            n_prefix,
            use_q_norm,
            use_k_norm,
            use_rope,
            process_v,
            has_v0,
            has_v_lam,
            out_bhld,
            out_dtype,
            q_orig_dt,
            k_orig_dt,
            v_orig_dt,
            v0_orig_dt,
        ) = ctx.meta

        B, L, H_Q, D = q.shape
        H_KV = k.shape[2]
        q_sh = (B, H_Q, L, D) if out_bhld else (B, L, H_Q, D)
        kv_sh = (B, H_KV, L, D) if out_bhld else (B, L, H_KV, D)

        # #1882-3c: never evaluate norm/v0 backward on branches with `None` upstream grad (prevents `0 * NaN = NaN`).
        has_dq = dq_out is not None
        has_dk = dk_out is not None
        has_dv = bool(process_v and dv_out is not None)
        use_qn_bwd = bool(use_q_norm and has_dq)
        use_kn_bwd = bool(use_k_norm and has_dk)
        proc_v_bwd = bool(process_v and has_dv)
        has_v0_bwd = bool(proc_v_bwd and has_v0)
        has_vlam_bwd = bool(has_v0_bwd and has_v_lam)

        dqo = dq_out if has_dq else torch.zeros(q_sh, device=q.device, dtype=out_dtype)
        dko = dk_out if has_dk else torch.zeros(kv_sh, device=k.device, dtype=out_dtype)
        dvo = dv_out if proc_v_bwd else dko

        need_dcos = bool(use_rope and ctx.needs_input_grad[7])
        need_dsin = bool(use_rope and ctx.needs_input_grad[8])
        dcos_raw: torch.Tensor | None = None
        dsin_raw: torch.Tensor | None = None
        with torch.amp.autocast("cuda", enabled=False):
            dq_in, dk_in, dv_in_raw, dv0_raw, dqw_raw, dkw_raw, dvlam_raw = _vos_fa3d_qkv_prep_v1_bwd(
                q, k, v, v0_arg, qw_arg, kw_arg, vlam_arg, rstd_q, rstd_k, cos_arg, sin_arg,
                dqo, dko, dvo,
                n_prefix, use_qn_bwd, use_kn_bwd, use_rope, proc_v_bwd, has_v0_bwd, has_vlam_bwd, out_bhld,
            )
            if need_dcos or need_dsin:
                dcos_raw, dsin_raw = _vos_fa3d_rope_cs_bwd_v1(
                    q, k, qw_arg, kw_arg, rstd_q, rstd_k, cos_arg, sin_arg,
                    dqo, dko, eps, n_prefix, use_q_norm, use_k_norm, out_bhld,
                    has_dq, has_dk,
                )

        if not ctx.needs_input_grad[2]:
            dv_in = None
        elif process_v:
            if proc_v_bwd:
                dv_in = dv_in_raw.to(dtype=v_orig_dt) if dv_in_raw.dtype != v_orig_dt else dv_in_raw
            else:
                dv_in = torch.zeros_like(v, dtype=v_orig_dt)
        elif dv_out is None:
            dv_in = None
        else:
            dv_in = dv_out.to(dtype=v_orig_dt) if dv_out.dtype != v_orig_dt else dv_out
        if ctx.needs_input_grad[0]:
            dq_ret = (dq_in.to(dtype=q_orig_dt) if dq_in.dtype != q_orig_dt else dq_in) if has_dq else torch.zeros_like(q, dtype=q_orig_dt)
        else:
            dq_ret = None
        if ctx.needs_input_grad[1]:
            dk_ret = (dk_in.to(dtype=k_orig_dt) if dk_in.dtype != k_orig_dt else dk_in) if has_dk else torch.zeros_like(k, dtype=k_orig_dt)
        else:
            dk_ret = None
        if process_v and has_v0 and ctx.needs_input_grad[3]:
            if has_v0_bwd:
                dv0_ret: torch.Tensor | None = dv0_raw.to(dtype=v0_orig_dt) if dv0_raw.dtype != v0_orig_dt else dv0_raw
            else:
                dv0_ret = torch.zeros_like(v0_arg, dtype=v0_orig_dt)
        else:
            dv0_ret = None
        dqw_ret = (dqw_raw if use_qn_bwd else torch.zeros_like(qw_arg)) if (use_q_norm and ctx.needs_input_grad[4]) else None
        dkw_ret = (dkw_raw if use_kn_bwd else torch.zeros_like(kw_arg)) if (use_k_norm and ctx.needs_input_grad[5]) else None
        dvlam_ret = (
            (dvlam_raw if has_vlam_bwd else torch.zeros_like(vlam_arg))
            if (process_v and has_v0 and has_v_lam and ctx.needs_input_grad[6])
            else None
        )
        return (
            dq_ret,
            dk_ret,
            dv_in,
            dv0_ret,
            dqw_ret,
            dkw_ret,
            dvlam_ret,
            dcos_raw if need_dcos else None,
            dsin_raw if need_dsin else None,
            None,
            None,
            None,
        )


_FusedFA3DQKVPrepFnImpl.__name__ = "_FusedFA3DQKVPrepFn"


class _FusedFA3DQKVPrepFn:
    forward = staticmethod(_FusedFA3DQKVPrepFnImpl.forward)
    backward = staticmethod(_FusedFA3DQKVPrepFnImpl.backward)

    @staticmethod
    def apply(*args: Any):
        if (not _is_tracing_or_compiling()) and any(_is_fake_tensor(a) for a in args if isinstance(a, torch.Tensor)):
            q, k, v, v0, q_norm_w, k_norm_w, v_logit, cos, sin, eps, n_prefix, out_bhld = args
            return vos_fa3d_qkv_prep_v1(
                q,
                k,
                v,
                v0_resid=v0,
                q_norm_w=q_norm_w,
                k_norm_w=k_norm_w,
                v_resid_lambda=v_logit,
                cos=cos,
                sin=sin,
                eps=float(eps),
                n_prefix_tokens=int(n_prefix),
                out_bhld=bool(out_bhld),
            )
        with (torch.no_grad() if _has_oob_initialized_cuda_fake(*args) else contextlib.nullcontext()):
            return _FusedFA3DQKVPrepFnImpl.apply(*args)


def vos_fa3d_qkv_prep_v1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_norm_w: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    eps: float = 1e-6,
    n_prefix_tokens: int = 0,
    out_bhld: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Q/K RMSNorm + 2D/3D-RoPE (1x cos/sin load!) + `v0_resid` + optional `BLHD->BHLD`."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D [B, L, H, D] Q/K/V tensors, got Q={tuple(q.shape)}, K={tuple(k.shape)}, V={tuple(v.shape)}"
        )
    if q.device != k.device or q.device != v.device:
        raise ValueError(f"Q/K/V must share one device; got {q.device}, {k.device}, {v.device}")
    B, L = q.shape[0], q.shape[1]
    H_Q = int(q.shape[2])
    D = int(q.shape[3])
    H_KV = int(k.shape[2])
    if H_Q <= 0 or H_KV <= 0 or D <= 0:
        raise ValueError(f"Expected positive H_Q, H_KV, D for FA3D QKV prep; got H_Q={H_Q}, H_KV={H_KV}, D={D}")
    if k.shape[0] != B or k.shape[1] != L or int(k.shape[3]) != D:
        raise ValueError(f"Expected K shape {(B, L, H_KV, D)}, got {tuple(k.shape)}")
    if tuple(v.shape) != (B, L, H_KV, D):
        raise ValueError(f"Expected V shape {(B, L, H_KV, D)}, got {tuple(v.shape)}")
    if (not _is_tracing_or_compiling()) and _has_oob_initialized_cuda_fake(q, k, v, v0_resid, q_norm_w, k_norm_w, v_resid_lambda, cos, sin):
        with torch.no_grad():
            if v0_resid is not None:
                _validate_and_expand_v0(v0_resid.detach(), (B, L, H_KV, D), q.device)
            if v0_resid is not None and isinstance(v_resid_lambda, torch.Tensor):
                if v_resid_lambda.device != q.device:
                    raise ValueError(f"v_resid_lambda device {v_resid_lambda.device} must match Q/K/V device {q.device}")
                if v_resid_lambda.ndim > 1 or (v_resid_lambda.ndim == 1 and v_resid_lambda.shape[0] not in (1, H_KV)):
                    raise ValueError(f"Invalid v_resid_lambda shape {tuple(v_resid_lambda.shape)}")
        target_dt = _fa3d_resolve_cuda_compute_dtype(q)
        process_v_oob = bool((v0_resid is not None) or out_bhld)
        q_sh = (B, H_Q, L, D) if out_bhld else (B, L, H_Q, D)
        kv_sh = (B, H_KV, L, D) if out_bhld else (B, L, H_KV, D)
        v_sh = kv_sh if process_v_oob else (B, L, H_KV, D)
        ge = torch.is_grad_enabled()
        want_q = bool(ge and (q.requires_grad or (q_norm_w is not None and q_norm_w.requires_grad)))
        want_k = bool(ge and (k.requires_grad or (k_norm_w is not None and k_norm_w.requires_grad)))
        want_v = bool(
            ge
            and (
                v.requires_grad
                or (v0_resid is not None and v0_resid.requires_grad)
                or (isinstance(v_resid_lambda, torch.Tensor) and v_resid_lambda.requires_grad)
            )
        )
        return (
            _make_oob_fake_out(q, q_sh, target_dt, want_q),
            _make_oob_fake_out(q, kv_sh, target_dt, want_k),
            _make_oob_fake_out(q, v_sh, target_dt if process_v_oob else v.dtype, want_v),
        )
    oob_make_fx_ctx = (
        torch.no_grad()
        if _has_oob_initialized_cuda_fake(q, k, v, v0_resid, q_norm_w, k_norm_w, v_resid_lambda, cos, sin)
        else contextlib.nullcontext()
    )
    with oob_make_fx_ctx:
        if v0_resid is not None:
            v0_resid = _validate_and_expand_v0(v0_resid, (B, L, H_KV, D), q.device)

        v_logit_1d: torch.Tensor | None = None
        if v0_resid is not None and v_resid_lambda is not None:
            if isinstance(v_resid_lambda, torch.Tensor):
                if v_resid_lambda.device != q.device:
                    raise ValueError(f"v_resid_lambda device {v_resid_lambda.device} must match Q/K/V device {q.device}")
                lf = v_resid_lambda.double() if q.dtype == torch.float64 else v_resid_lambda.float()
                if lf.ndim == 0:
                    v_logit_1d = lf.expand(H_KV)
                elif lf.ndim == 1:
                    if lf.shape[0] == H_KV:
                        v_logit_1d = lf
                    elif lf.shape[0] == 1:
                        v_logit_1d = lf.expand(H_KV)
                    else:
                        raise ValueError(f"v_resid_lambda 1D length {lf.shape[0]} must be 1 or H_KV={H_KV}")
                else:
                    raise ValueError(f"Expected 0D or 1D v_resid_lambda, got shape {tuple(lf.shape)}")
            else:
                with _fake_mode_ctx(v):
                    v_logit_1d = v.new_full((H_KV,), float(v_resid_lambda), dtype=torch.float32)

    if _is_fake_tensor(q):
        # #1891: under `torch.compile`, trace `_vos_fa3d_qkv_prep_v1_fwd`; standalone `FakeTensor` (`not is_compiling()`)
        # uses pure ATen math so `register_autograd`'s `Generated.apply` -> C++ `THPFunction_apply` never queries
        # `getCurrentCUDAStream(dev_idx)` when `dev_idx >= device_count()`.
        use_q_norm = q_norm_w is not None
        use_k_norm = k_norm_w is not None
        use_rope = cos is not None and sin is not None
        has_v0 = v0_resid is not None
        has_v_lam = has_v0 and (v_logit_1d is not None)
        process_v = bool(has_v0 or out_bhld)
        dummy_w = q.new_empty((D,), dtype=torch.float32)
        dummy_v = q.new_empty((0,), dtype=q.dtype)
        dummy_lam = q.new_empty((H_KV,), dtype=torch.float32)
        dummy_cs = q.new_empty((1, max(1, D // 2)), dtype=torch.float32)
        v0_arg = v0_resid if (has_v0 and v0_resid is not None) else dummy_v
        qw_arg = q_norm_w if use_q_norm else dummy_w
        kw_arg = k_norm_w if use_k_norm else dummy_w
        vlam_arg = v_logit_1d if has_v_lam else dummy_lam
        cos_arg = cos if use_rope else dummy_cs
        sin_arg = sin if use_rope else dummy_cs
        if _is_tracing_or_compiling():
            with oob_make_fx_ctx:
                q_o, k_o, v_o_raw, _, _ = _vos_fa3d_qkv_prep_v1_fwd(
                    q, k, v, v0_arg, qw_arg, kw_arg, vlam_arg, cos_arg, sin_arg,
                    float(eps), int(n_prefix_tokens),
                    use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam, bool(out_bhld),
                )
                v_o = v_o_raw if process_v else (v.to(dtype=q_o.dtype) if v.dtype != q_o.dtype else v)
                return q_o, k_o, v_o
        _check_fa3d_prep_fwd_operands(
            q, k, v, v0_arg, qw_arg, kw_arg, vlam_arg, cos_arg, sin_arg,
            int(n_prefix_tokens), use_q_norm, use_k_norm, use_rope, process_v, has_v0, has_v_lam,
        )
        with torch.amp.autocast("cuda", enabled=False):
            target_dtype = _fa3d_resolve_cuda_compute_dtype(q)
            acc_dt = torch.float64 if target_dtype == torch.float64 else torch.float32
            qf, kf = q.to(dtype=acc_dt), k.to(dtype=acc_dt)
            if use_q_norm:
                xh_q, _ = _fa3d_norm_and_rstd(qf, float(eps))
                qf = xh_q * qw_arg.to(dtype=acc_dt)
            if use_k_norm:
                xh_k, _ = _fa3d_norm_and_rstd(kf, float(eps))
                kf = xh_k * kw_arg.to(dtype=acc_dt)
            np_i = int(n_prefix_tokens)
            if use_rope and np_i < L:
                l_pat = L - np_i
                c_t = cos_arg[:l_pat].to(dtype=acc_dt)[None, :, None, :]
                s_t = sin_arg[:l_pat].to(dtype=acc_dt)[None, :, None, :]

                def _rot_fk(t: torch.Tensor) -> torch.Tensor:
                    if np_i > 0:
                        pre, pat = t[:, :np_i], t[:, np_i:]
                        p1, p2 = pat.chunk(2, dim=-1)
                        return torch.cat([pre, torch.cat([p1 * c_t - p2 * s_t, p1 * s_t + p2 * c_t], dim=-1)], dim=1)
                    p1, p2 = t.chunk(2, dim=-1)
                    return torch.cat([p1 * c_t - p2 * s_t, p1 * s_t + p2 * c_t], dim=-1)

                qf = _rot_fk(qf)
                kf = _rot_fk(kf)
            q_o = qf.to(dtype=target_dtype)
            k_o = kf.to(dtype=target_dtype)
            if process_v:
                v_acc_dt = (
                    torch.float64
                    if (target_dtype == torch.float64 or v.dtype == torch.float64 or (has_v0 and v0_arg.dtype == torch.float64))
                    else torch.float32
                )
                vf = v.to(dtype=v_acc_dt)
                if has_v0:
                    lam = torch.sigmoid(vlam_arg.to(dtype=v_acc_dt)).view(1, 1, H_KV, 1) if has_v_lam else 0.5
                    vf = (1.0 - lam) * vf + lam * v0_arg.to(dtype=v_acc_dt)
                v_o = vf.to(dtype=target_dtype)
            else:
                v_o = v.to(dtype=target_dtype) if v.dtype != target_dtype else v
            if out_bhld:
                q_o = q_o.transpose(1, 2).contiguous()
                k_o = k_o.transpose(1, 2).contiguous()
                if process_v:
                    v_o = v_o.transpose(1, 2).contiguous()
            return q_o.contiguous(), k_o.contiguous(), v_o

    return _FusedFA3DQKVPrepFn.apply(
        q, k, v, v0_resid, q_norm_w, k_norm_w, v_logit_1d, cos, sin,
        float(eps), int(n_prefix_tokens), bool(out_bhld),
    )


class _FusedBHLDOutProjMXFP8FnImpl(torch.autograd.Function):
    """Fused `[B, H, L, D]` strided MXFP8 quant + `wo` projection (zero `.transpose(1,2).contiguous()` copy!)."""

    @staticmethod
    def forward(
        ctx: Any,
        attn_bhld: torch.Tensor,   # [B, H, L, D] arbitrary strides (sd == 1)
        wo: torch.Tensor,          # [d_model, H * D]
        need_dx: bool,
        need_dw: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        B, H, L, D = attn_bhld.shape
        M = B * L
        need_bwd = bool(need_dx or need_dw)

        with _cuda_dev_ctx(attn_bhld), torch.amp.autocast("cuda", enabled=False):
            a_row, sa_row, a_col_t, sa_col = _mxfp8_quant_bhld_to_blc_v1(_resolve_neg(attn_bhld), bool(need_dw))
            wo_r = _resolve_neg(wo)
            w_row, sw_row, w_col_t, sw_col = quantize_mxfp8_swizzled(
                wo_r if wo_r.is_contiguous() else wo_r.contiguous(), False, bool(need_dx)
            )
            y = F.scaled_mm(
                a_row, w_row.t(), sa_row, F.ScalingType.BlockWise1x32,
                sw_row, F.ScalingType.BlockWise1x32,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16, use_fast_accum=False,
            )
            if y.shape[0] != M:
                y = y.narrow(0, 0, M)
            y_blc = y.view(B, L, wo.shape[0])

        if need_bwd:
            empty = _prep_save_for_bwd(attn_bhld.new_empty((0,)))
            ctx.save_for_backward(
                _prep_save_for_bwd(a_col_t) if need_dw else empty,
                _prep_save_for_bwd(sa_col) if need_dw else empty,
                _prep_save_for_bwd(w_col_t) if need_dx else empty,
                _prep_save_for_bwd(sw_col) if need_dx else empty,
            )
            ctx.meta = (B, H, L, D, attn_bhld.dtype, wo.dtype)
        return y_blc

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if not (need_dx or need_dw):
            return None, None, None, None

        a_col_t, sa_col, w_col_t, sw_col = ctx.saved_tensors
        B, H, L, D, x_dtype, w_dtype = ctx.meta
        M = B * L
        dy_2d = _resolve_neg(grad_out).reshape(M, grad_out.shape[-1]).contiguous()

        dx = None
        dw = None
        with _cuda_dev_ctx(grad_out), torch.amp.autocast("cuda", enabled=False):
            dy_row, sdy_row, dy_col_t, sdy_col = quantize_mxfp8_swizzled(dy_2d, False, need_dw)
            if need_dx:
                dx_2d = F.scaled_mm(
                    dy_row, w_col_t.t(), sdy_row, F.ScalingType.BlockWise1x32,
                    sw_col, F.ScalingType.BlockWise1x32,
                    swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=torch.bfloat16, use_fast_accum=False,
                )
                if dx_2d.shape[0] != M:
                    dx_2d = dx_2d.narrow(0, 0, M)
                if dx_2d.dtype != x_dtype:
                    dx_2d = dx_2d.to(dtype=x_dtype)
                # Zero-copy view back to [B, H, L, D] (matches cuDNN SDPA backward BLHD_transposed fast path!)
                dx = dx_2d.view(B, L, H, D).transpose(1, 2)

            if need_dw:
                out_dt = torch.float32 if w_dtype == torch.float32 else torch.bfloat16
                dw = F.scaled_mm(
                    dy_col_t, a_col_t.t(), sdy_col, F.ScalingType.BlockWise1x32,
                    sa_col, F.ScalingType.BlockWise1x32,
                    swizzle_a=F.SwizzleType.SWIZZLE_32_4_4, swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                    output_dtype=out_dt, use_fast_accum=False,
                )
                if dw.dtype != w_dtype:
                    dw = dw.to(dtype=w_dtype)

        return dx, dw, None, None


_FusedBHLDOutProjMXFP8FnImpl.__name__ = "_FusedBHLDOutProjMXFP8Fn"


class _FusedBHLDOutProjMXFP8Fn:
    forward = staticmethod(_FusedBHLDOutProjMXFP8FnImpl.forward)
    backward = staticmethod(_FusedBHLDOutProjMXFP8FnImpl.backward)

    @staticmethod
    def apply(*args: Any):
        if (not _is_tracing_or_compiling()) and any(_is_fake_tensor(a) for a in args if isinstance(a, torch.Tensor)):
            attn_bhld, wo, *_rest = args
            return fused_bhld_out_proj_mxfp8(attn_bhld, wo)
        with (torch.no_grad() if _has_oob_initialized_cuda_fake(*args) else contextlib.nullcontext()):
            return _FusedBHLDOutProjMXFP8FnImpl.apply(*args)


def fused_bhld_out_proj_mxfp8(attn_bhld: torch.Tensor, wo: torch.Tensor) -> torch.Tensor:
    """Functional strided `[B, H, L, D]` -> MXFP8 `wo` projection returning `[B, L, d_model]`."""
    if (not _is_tracing_or_compiling()) and (_is_fake_tensor(attn_bhld) or _is_fake_tensor(wo)):
        B, H, L, D = attn_bhld.shape
        if _has_oob_initialized_cuda_fake(attn_bhld, wo):
            want_g = bool(torch.is_grad_enabled() and (attn_bhld.requires_grad or wo.requires_grad))
            return _make_oob_fake_out(attn_bhld, (int(B), int(L), int(wo.shape[0])), torch.bfloat16, want_g)
        ac = _prep_save_for_bwd(attn_bhld)
        wc = _prep_save_for_bwd(wo)
        x_2d = ac.transpose(1, 2).reshape(B * L, H * D).to(dtype=torch.float32)
        return (x_2d @ wc.to(dtype=torch.float32).t()).to(dtype=torch.bfloat16).view(B, L, wc.shape[0])
    with (torch.no_grad() if _has_oob_initialized_cuda_fake(attn_bhld, wo) else contextlib.nullcontext()):
        wo_r = _resolve_neg(wo)
        woc = wo_r if wo_r.is_contiguous() else wo_r.contiguous()
        grad_en = torch.is_grad_enabled()
        return _FusedBHLDOutProjMXFP8Fn.apply(
            attn_bhld,
            woc,
            bool(grad_en and attn_bhld.requires_grad),
            bool(grad_en and woc.requires_grad),
        )


# =============================================================================
# Drop-In FlashAttention3D Subclass & Patcher (Stacks Cleanly with M1 & M2b!)
# =============================================================================

_FA3D_OWNER_SEQ = itertools.count(1)
# Maps `tok.uid -> {id(replica): weakref.ref(replica, cleanup)}` (unhashable- & pickle-safe, #1882-6a,b,c).
_FA3D_PREP_DP_REPLICAS: dict[int, dict[int, weakref.ref[Any]]] = {}


def _fa3d_reconstruct_owner_token(orig_order: int) -> _FA3DPrepOwnerToken:
    return _FA3DPrepOwnerToken(_order_hint=orig_order, _alive=False)


class _FA3DPrepOwnerToken:
    __slots__ = ("uid", "order", "alive")

    def __init__(self, *, _order_hint: int | None = None, _alive: bool = False) -> None:
        seq = next(_FA3D_OWNER_SEQ)
        self.uid: int = seq
        self.order: tuple[int, int] = (int(_order_hint) if _order_hint is not None else seq, seq)
        self.alive: bool = bool(_alive)

    def __deepcopy__(self, memo: dict[int, Any]) -> _FA3DPrepOwnerToken:
        dup = _FA3DPrepOwnerToken(_order_hint=self.order[0], _alive=False)
        memo[id(self)] = dup
        return dup

    def __reduce__(self) -> tuple[Any, ...]:
        return (_fa3d_reconstruct_owner_token, (self.order[0],))


class _FA3DPrepRootAnchor:
    """Stored on `root.__dict__["_fa3d_prep_root_anchor"]`; marks `tok.alive = True` across `deepcopy` & `pickle`."""

    __slots__ = ("tok", "_owner_ref", "__weakref__")

    def __init__(self, tok: _FA3DPrepOwnerToken, owner: Any = None) -> None:
        self.tok = tok
        self._owner_ref = weakref.ref(owner) if owner is not None else None
        tok.alive = True
        weakref.finalize(self, setattr, tok, "alive", False)

    def matches_root(self, root: Any) -> bool:
        return self._owner_ref is None or self._owner_ref() is root

    def __deepcopy__(self, memo: dict[int, Any]) -> _FA3DPrepRootAnchor:
        tok_cp = _py_copy.deepcopy(self.tok, memo)
        anc = _FA3DPrepRootAnchor(tok_cp)
        memo[id(self)] = anc
        return anc

    def __reduce__(self) -> tuple[Any, ...]:
        return (_FA3DPrepRootAnchor, (self.tok,))


def _fa3d_register_dp_replica(tok_uid: int, rep: Any) -> None:
    bucket = _FA3D_PREP_DP_REPLICAS.get(tok_uid)
    if bucket is None:
        bucket = {}
        _FA3D_PREP_DP_REPLICAS[tok_uid] = bucket
    rid = id(rep)

    def _cleanup(_ref: Any, _tuid: int = tok_uid, _rid: int = rid) -> None:
        b = _FA3D_PREP_DP_REPLICAS.get(_tuid)
        if b is not None:
            b.pop(_rid, None)
            if not b:
                _FA3D_PREP_DP_REPLICAS.pop(_tuid, None)

    bucket[rid] = weakref.ref(rep, _cleanup)


def _fa3d_prune_live_owners(owners: dict[_FA3DPrepOwnerToken, bool]) -> dict[_FA3DPrepOwnerToken, bool]:
    dead = [t for t in owners if not t.alive]
    for t in dead:
        owners.pop(t, None)
    return owners


def _fa3d_effective_pref(owners: dict[_FA3DPrepOwnerToken, bool]) -> bool:
    best_tok = max(owners.keys(), key=lambda t: t.order)
    return bool(owners[best_tok])


def _fa3d_restore_single_mod(mod: nn.Module) -> bool:
    has_saved = (
        ("_orig_fa3d_cls" in mod.__dict__)
        or ("_orig_fa3d_prefer_bhld" in mod.__dict__)
        or ("_fa3d_prep_owners" in mod.__dict__)
    )
    if not (has_saved or type(mod) is FusedPrepFlashAttention3D):
        return False
    mod.__dict__.pop("_fa3d_prep_owners", None)
    mod.__dict__.pop("_fa3d_unpatched_self_root", None)
    if type(mod) is not FusedPrepFlashAttention3D:
        if not getattr(mod, "_fa3d_fused_prep_disarmed", False):
            mod._fa3d_fused_prep_disarmed = True  # type: ignore[attr-defined]
            if "_orig_fa3d_prefer_bhld" in mod.__dict__:
                had_pref, old_pref = mod.__dict__["_orig_fa3d_prefer_bhld"]
                if had_pref:
                    mod._prefer_bhld_prep = old_pref  # type: ignore[attr-defined]
                elif "_prefer_bhld_prep" in mod.__dict__:
                    delattr(mod, "_prefer_bhld_prep")
            return True
        return False
    orig_cls = mod.__dict__.get("_orig_fa3d_cls", FlashAttention3D)
    mod.__class__ = orig_cls
    had_pref, old_pref = mod.__dict__.pop("_orig_fa3d_prefer_bhld", (False, None))
    mod.__dict__.pop("_orig_fa3d_cls", None)
    mod.__dict__.pop("_fa3d_fused_prep_disarmed", None)
    if had_pref:
        mod._prefer_bhld_prep = old_pref  # type: ignore[attr-defined]
    elif "_prefer_bhld_prep" in mod.__dict__:
        delattr(mod, "_prefer_bhld_prep")
    return True


class FusedPrepFlashAttention3D(FlashAttention3D):
    """Drop-in `FlashAttention3D` fusing Q/K-Norm + 2D/3D-RoPE + `v0_resid` & strided `wo` MXFP8 quant.

    - Exposes `_forward_from_qkv` so M1 (`FusedRMSNormMXFP8HybridBlock`) stacks cleanly in either order!
    - Keeps `BLHD` layout into `F.scaled_dot_product_attention` by default (honoring Diag A #14
      cuDNN `1.288 ms` / `4.276 ms` `BLHD_transposed` fast-path on `sm_103`).
    - Supports pluggable `_sdpa_override` hook so M2b (`triton_fp8_fa_sm103.py`) composes seamlessly!
    """

    def _replicate_for_data_parallel(self) -> Any:
        rep = super()._replicate_for_data_parallel()
        owners = self.__dict__.get("_fa3d_prep_owners")
        if isinstance(owners, dict):
            live_owners = {t: v for t, v in owners.items() if t.alive}
            rep.__dict__["_fa3d_prep_owners"] = live_owners
            for tok in live_owners:
                _fa3d_register_dp_replica(tok.uid, rep)
        rep.__dict__.pop("_fa3d_prep_root_anchor", None)
        rep.__dict__.pop("_fa3d_unpatched_self_root", None)
        return rep

    def __copy__(self) -> Any:
        base_copy = getattr(super(), "__copy__", None)
        if callable(base_copy):
            dup = base_copy()
        else:
            rv = super().__reduce_ex__(4)
            dup = _py_copy._reconstruct(self, None, *rv)  # type: ignore[attr-defined]
        dup.__dict__.pop("_fa3d_prep_root_anchor", None)
        dup.__dict__.pop("_fa3d_unpatched_self_root", None)
        if "_fa3d_prep_owners" in dup.__dict__:
            # Isolate shallow copy ownership so `unpatch(dup)` never mutates `self`'s owners dict.
            dup.__dict__["_fa3d_prep_owners"] = {}
        return dup

    def _can_use_fused_wo_mxfp8(self, attn_bhld: torch.Tensor, M: int) -> bool:
        if getattr(self, "_fa3d_fused_prep_disarmed", False):
            return False
        wo = self.wo
        if not isinstance(wo, FP8Linear) or wo.bias is not None or wo.fp8_cfg.recipe != "mxfp8":
            return False
        if _has_hooks_or_custom_fwd(wo, FP8Linear):
            return False
        if (self.head_dim % 32 != 0) or (self.d_attn % 32 != 0):
            return False
        return wo._can_use_fp8(attn_bhld, M)

    def _run_out_proj(
        self,
        attn_out: torch.Tensor,
        B: int,
        L: int,
        *,
        bhld_wo_fn: Any = None,
    ) -> torch.Tensor:
        """Project SDPA output `attn_out [B, H, L, D]` through `self.wo` with zero-copy MXFP8 when eligible."""
        if self.wo is None:
            return attn_out.transpose(1, 2).reshape(B, L, self.d_attn)
        if bhld_wo_fn is not None:
            return bhld_wo_fn(attn_out)
        M = B * L
        if self._can_use_fused_wo_mxfp8(attn_out, M):
            target_dtype = _fa3d_resolve_cuda_compute_dtype(attn_out)
            a_in = (
                attn_out.to(dtype=target_dtype)
                if (
                    attn_out.is_cuda
                    and attn_out.dtype in _LOWER_PRECISION_FP_DTYPES
                    and attn_out.dtype != target_dtype
                    and torch.is_autocast_enabled("cuda")
                )
                else attn_out
            )
            return fused_bhld_out_proj_mxfp8(a_in, self.wo.weight)
        return self.wo(attn_out.transpose(1, 2).reshape(B, L, self.d_attn))

    def _forward_from_qkv(
        self,
        q: torch.Tensor,            # [B, L, H_Q, D] or 1716a62 3D [B, L, d_attn]
        k: torch.Tensor,            # [B, L, H_KV, D] or 1716a62 3D [B, L_kv, kv_dim]
        v: torch.Tensor,            # [B, L, H_KV, D] or 1716a62 3D [B, L_kv, kv_dim]
        *,
        B: int,
        L: int,
        thw: tuple[int, int, int] | None,
        is_5d: bool,
        is_causal: bool | None = None,
        attn_mask: torch.Tensor | None = None,
        n_prefix_tokens: int = 0,
        return_kv: bool = False,
        v0_resid: torch.Tensor | None = None,
        v_resid_lambda: torch.Tensor | float | None = None,
        kv_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        bhld_wo_fn: Any = None,
        salience_map: torch.Tensor | None = None,
    ) -> Any:
        # `salience_map` is consumed upstream (native AsymKV-TopK K/V selection); accepted here so the
        # native `_forward_from_qkv(..., salience_map=...)` call contract never raises `TypeError`.
        _ = salience_map
        if (not isinstance(self, FusedPrepFlashAttention3D)) or getattr(self, "_fa3d_fused_prep_disarmed", False):
            return FlashAttention3D._forward_from_qkv(
                self,
                q,
                k,
                v,
                B=B,
                L=L,
                thw=thw,
                is_5d=is_5d,
                is_causal=is_causal,
                attn_mask=attn_mask,
                n_prefix_tokens=n_prefix_tokens,
                return_kv=return_kv,
                v0_resid=v0_resid,
                v_resid_lambda=v_resid_lambda,
                kv_cos_sin=kv_cos_sin,
                bhld_wo_fn=bhld_wo_fn,
            )
        # Asymmetric K/V (pooled `L_kv != L`, or AsymKV `kv_cos_sin`) goes to the native path for BOTH 3D
        # `[B, L, C]` and 4D `[B, L, H, D]` operands (the fused-prep kernel assumes `L_kv == L` + shared RoPE).
        if k.shape[1] != L or kv_cos_sin is not None:
            return FlashAttention3D._forward_from_qkv(
                self,
                q,
                k,
                v,
                B=B,
                L=L,
                thw=thw,
                is_5d=is_5d,
                is_causal=is_causal,
                attn_mask=attn_mask,
                n_prefix_tokens=n_prefix_tokens,
                return_kv=return_kv,
                v0_resid=v0_resid,
                v_resid_lambda=v_resid_lambda,
                kv_cos_sin=kv_cos_sin,
                bhld_wo_fn=bhld_wo_fn,
            )
        if q.ndim == 3:
            q = q.view(B, L, self.n_heads, self.head_dim)
            k = k.view(B, L, self.n_kv_heads, self.head_dim)
            v = v.view(B, L, self.n_kv_heads, self.head_dim)

        v0_exp = (
            _validate_and_expand_v0(v0_resid, (B, L, self.n_kv_heads, self.head_dim), q.device)
            if v0_resid is not None
            else None
        )
        causal_flag = self.is_causal if is_causal is None else bool(is_causal)
        eff_causal = causal_flag and attn_mask is None and (L == k.shape[1])

        # Preserve native S15 (`FlashAttention3D(use_fp8_sdpa=True)`) when active and unoverridden.
        if (
            (self.backend != "pytorch")
            and _HAS_TRITON
            and q.is_cuda
            and ("_run_sdpa" not in self.__dict__)
            and hasattr(self, "_can_use_s15")
            and self._can_use_s15(
                q, k, v, v0_resid=v0_resid, attn_mask=attn_mask, is_causal=eff_causal
            )
        ):
            return FlashAttention3D._forward_from_qkv(
                self,
                q,
                k,
                v,
                B=B,
                L=L,
                thw=thw,
                is_5d=is_5d,
                is_causal=is_causal,
                attn_mask=attn_mask,
                n_prefix_tokens=n_prefix_tokens,
                return_kv=return_kv,
                v0_resid=v0_resid,
                v_resid_lambda=v_resid_lambda,
                kv_cos_sin=kv_cos_sin,
                bhld_wo_fn=bhld_wo_fn,
            )

        v0_resid = v0_exp
        use_triton = (
            (self.backend != "pytorch")
            and _HAS_TRITON
            and q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and (self.head_dim % 2 == 0)
            and (self.head_dim <= 512)
        )
        cos: torch.Tensor | None = None
        sin: torch.Tensor | None = None
        if self.use_3d_rope:
            assert thw is not None
            cos, sin = self._get_rope(thw, q.device, t_offset=0)

        want_bhld = bool(getattr(self, "_prefer_bhld_prep", False))

        if use_triton and (self.use_3d_rope or self.use_qk_norm or v0_resid is not None or want_bhld):
            q_p, k_p, v_p = vos_fa3d_qkv_prep_v1(
                q, k, v,
                q_norm_w=self.q_norm_w if self.use_qk_norm else None,
                k_norm_w=self.k_norm_w if self.use_qk_norm else None,
                cos=cos,
                sin=sin,
                v0_resid=v0_resid,
                v_resid_lambda=v_resid_lambda,
                eps=self.rms_norm_eps,
                n_prefix_tokens=n_prefix_tokens,
                out_bhld=want_bhld,
            )
            if want_bhld:
                q_sdpa, k_sdpa, v_sdpa = q_p, k_p, v_p
                k_ret = k_p.transpose(1, 2) if return_kv else None
                v_ret = v_p.transpose(1, 2) if return_kv else None
            else:
                q_sdpa, k_sdpa, v_sdpa = q_p.transpose(1, 2), k_p.transpose(1, 2), v_p.transpose(1, 2)
                k_ret, v_ret = (k_p, v_p) if return_kv else (None, None)
        else:
            if self.use_3d_rope:
                q = _apply_norm_and_3d_rope(q, self.q_norm_w, cos, sin, self.rms_norm_eps, use_triton, n_prefix_tokens)
                k = _apply_norm_and_3d_rope(k, self.k_norm_w, cos, sin, self.rms_norm_eps, use_triton, n_prefix_tokens)
            elif self.use_qk_norm:
                q = _apply_norm_and_3d_rope(q, self.q_norm_w, None, None, self.rms_norm_eps, use_triton)
                k = _apply_norm_and_3d_rope(k, self.k_norm_w, None, None, self.rms_norm_eps, use_triton)
            if v0_resid is not None:
                if v_resid_lambda is None:
                    v = (0.5 * v.float() + 0.5 * v0_resid.float()).to(v.dtype)
                else:
                    lam = (
                        torch.sigmoid(v_resid_lambda.float())
                        if isinstance(v_resid_lambda, torch.Tensor)
                        else torch.sigmoid(torch.tensor(float(v_resid_lambda), device=v.device, dtype=torch.float32))
                    )
                    lam = lam.view(1, 1, -1 if lam.ndim == 1 and lam.shape[0] == self.n_kv_heads else 1, 1)
                    v = ((1.0 - lam) * v.float() + lam * v0_resid.float()).to(v.dtype)
            q_sdpa, k_sdpa, v_sdpa = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            k_ret, v_ret = (k, v) if return_kv else (None, None)

        eff_causal_sdpa = causal_flag and attn_mask is None and (L == k_sdpa.shape[2])
        if hasattr(self, "_run_sdpa"):
            attn_out = self._run_sdpa(
                q_sdpa,
                k_sdpa,
                v_sdpa,
                attn_mask=attn_mask,
                is_causal=eff_causal_sdpa,
            )
        else:
            sdpa_override = getattr(self, "_sdpa_override", None)
            if sdpa_override is not None:
                attn_out = sdpa_override(
                    self, q_sdpa, k_sdpa, v_sdpa,
                    attn_mask=attn_mask,
                    is_causal=eff_causal_sdpa,
                    enable_gqa=self.enable_gqa,
                )
            else:
                attn_out = F.scaled_dot_product_attention(
                    q_sdpa, k_sdpa, v_sdpa,
                    attn_mask=attn_mask,
                    is_causal=eff_causal_sdpa,
                    enable_gqa=self.enable_gqa,
                )

        out = self._run_out_proj(attn_out, B, L, bhld_wo_fn=bhld_wo_fn)
        if is_5d:
            assert thw is not None
            out_dim = self.d_model if self.wo is not None else self.d_attn
            out = out.view(B, thw[0], thw[1], thw[2], out_dim)
        if return_kv:
            assert k_ret is not None and v_ret is not None
            return out, (k_ret, v_ret)
        return out

    def forward(
        self,
        x: torch.Tensor,
        *,
        grid_thw: tuple[int, int, int] | None = None,
        is_causal: bool | None = None,
        attn_mask: torch.Tensor | None = None,
        n_prefix_tokens: int = 0,
        external_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
        v0_resid: torch.Tensor | None = None,
        v_resid_lambda: torch.Tensor | float | None = None,
        salience_map: torch.Tensor | None = None,
    ) -> Any:
        # Native-only features (#935-2): `asym_kv_pool` (pooled K/V + AsymKV RoPE) and `AsymKV-TopK`
        # (`salience_map`) live in native `FlashAttention3D.forward`; delegate instead of silently
        # projecting dense K/V (or raising `TypeError` on `salience_map`). Native forward re-enters our
        # `_forward_from_qkv`, which routes pooled `L_kv != L` / `kv_cos_sin` back to the native path.
        if (
            (not isinstance(self, FusedPrepFlashAttention3D))
            or bool(getattr(self, "_fa3d_fused_prep_disarmed", False))
            or external_kv is not None
            or not self.has_kv_proj
            or self.wk is None
            or self.wv is None
            or bool(getattr(self, "asym_kv_pool", False))
            or salience_map is not None
        ):
            native_kw: dict[str, Any] = {}
            if salience_map is not None:
                native_kw["salience_map"] = salience_map
            return FlashAttention3D.forward(
                self,
                x,
                grid_thw=grid_thw,
                is_causal=is_causal,
                attn_mask=attn_mask,
                n_prefix_tokens=n_prefix_tokens,
                external_kv=external_kv,
                return_kv=return_kv,
                v0_resid=v0_resid,
                v_resid_lambda=v_resid_lambda,
                **native_kw,
            )

        is_5d = x.ndim == 5
        if is_5d:
            B, T, H, W, C_in = x.shape
            L = T * H * W
            x_flat = x.reshape(B, L, C_in)
            thw: tuple[int, int, int] | None = (T, H, W)
        elif x.ndim == 3:
            B, L, C_in = x.shape
            thw = grid_thw
            if self.use_3d_rope:
                if thw is None:
                    raise ValueError("grid_thw=(T, H, W) is required for 3D input [B, L, C] when use_3d_rope=True")
                if L != int(n_prefix_tokens) + thw[0] * thw[1] * thw[2]:
                    raise ValueError(f"L={L} does not match n_prefix_tokens={n_prefix_tokens} + grid_thw={thw}")
            x_flat = x
        else:
            raise ValueError(f"Expected 5D [B, T, H, W, C] or 3D [B, L, C], got {tuple(x.shape)}")
        if C_in != self.d_in:
            raise ValueError(f"Expected input channels C_in={self.d_in}, got {C_in}")

        q = self.wq(x_flat).view(B, L, self.n_heads, self.head_dim)
        k = self.wk(x_flat).view(B, L, self.n_kv_heads, self.head_dim)
        v = self.wv(x_flat).view(B, L, self.n_kv_heads, self.head_dim)

        return self._forward_from_qkv(
            q, k, v,
            B=B, L=L, thw=thw, is_5d=is_5d,
            is_causal=is_causal, attn_mask=attn_mask,
            n_prefix_tokens=n_prefix_tokens,
            return_kv=return_kv,
            v0_resid=v0_resid, v_resid_lambda=v_resid_lambda,
        )


def patch_fa3d_fused_prep(model: nn.Module, *, prefer_bhld: bool = False) -> dict[str, int]:
    """Patch eligible `FlashAttention3D` modules in-place with `FusedPrepFlashAttention3D`.

    Skips subclasses with `_skip_fused_shared_qkv=True` (e.g. `AsymKVFlashAttention3D`), foreign subclasses,
    and non-lab custom `forward` overrides. Tracks multi-root ownership + DP replicas and rolls back atomically on error.
    """
    root_ui = _unwrap_known_wrappers(model)
    had_anchor = "_fa3d_prep_root_anchor" in root_ui.__dict__
    old_anchor = root_ui.__dict__.get("_fa3d_prep_root_anchor")
    had_unp_self = "_fa3d_unpatched_self_root" in root_ui.__dict__
    old_unp_self = root_ui.__dict__.get("_fa3d_unpatched_self_root")

    undo_ops: list[Any] = []
    try:
        mods = _iter_unique_raw_modules(model)
        if isinstance(old_anchor, _FA3DPrepRootAnchor) and old_anchor.matches_root(root_ui):
            anchor = old_anchor
            anchor._owner_ref = weakref.ref(root_ui)
            root_tok = anchor.tok
            prev_order = root_tok.order
            seq_new = next(_FA3D_OWNER_SEQ)
            root_tok.order = (seq_new, seq_new)
            undo_ops.append(lambda _rt=root_tok, _po=prev_order: setattr(_rt, "order", _po))
        else:
            root_tok = _FA3DPrepOwnerToken(_alive=True)
            anchor = _FA3DPrepRootAnchor(root_tok, root_ui)
            root_ui._fa3d_prep_root_anchor = anchor  # type: ignore[attr-defined]

            def _undo_anchor() -> None:
                if had_anchor:
                    root_ui.__dict__["_fa3d_prep_root_anchor"] = old_anchor
                else:
                    root_ui.__dict__.pop("_fa3d_prep_root_anchor", None)
                root_tok.alive = False

            undo_ops.append(_undo_anchor)

        if had_unp_self:
            root_ui.__dict__.pop("_fa3d_unpatched_self_root", None)
            undo_ops.append(lambda: root_ui.__dict__.__setitem__("_fa3d_unpatched_self_root", old_unp_self))

        patched = 0
        skipped = 0
        pref_bool = bool(prefer_bhld)
        for mod in mods:
            if not isinstance(mod, FlashAttention3D):
                continue
            cls_now = type(mod)
            is_exact_ours = cls_now is FusedPrepFlashAttention3D
            exp_cls = FusedPrepFlashAttention3D if is_exact_ours else FlashAttention3D
            if (
                getattr(mod, "_skip_fused_shared_qkv", False)
                or (cls_now is not FlashAttention3D and not is_exact_ours)
                or _has_custom_instance_or_cls_fwd(mod, exp_cls)
            ):
                skipped += 1
                continue

            d = mod.__dict__
            snap_keys = (
                "_orig_fa3d_prefer_bhld",
                "_orig_fa3d_cls",
                "_fa3d_fused_prep_disarmed",
                "_prefer_bhld_prep",
                "_fa3d_prep_owners",
            )
            snap_dict = {k: (True, ( dict(d[k]) if k == "_fa3d_prep_owners" and isinstance(d[k], dict) else d[k] )) if k in d else (False, None) for k in snap_keys}
            snap_cls = cls_now

            def _undo_mod(_m: nn.Module = mod, _sc: type = snap_cls, _sd: dict[str, Any] = snap_dict) -> None:
                if _m.__class__ is not _sc:
                    _m.__class__ = _sc
                for _k, (_present, _val) in _sd.items():
                    if _present:
                        _m.__dict__[_k] = dict(_val) if _k == "_fa3d_prep_owners" and isinstance(_val, dict) else _val
                    elif _k in _m.__dict__:
                        if _k == "_prefer_bhld_prep":
                            delattr(_m, _k)
                        else:
                            _m.__dict__.pop(_k, None)

            undo_ops.append(_undo_mod)

            if "_orig_fa3d_prefer_bhld" not in d:
                if "_prefer_bhld_prep" in d:
                    mod._orig_fa3d_prefer_bhld = (True, d["_prefer_bhld_prep"])  # type: ignore[attr-defined]
                else:
                    mod._orig_fa3d_prefer_bhld = (False, None)  # type: ignore[attr-defined]
            if not is_exact_ours:
                mod._orig_fa3d_cls = cls_now  # type: ignore[attr-defined]
                mod.__class__ = FusedPrepFlashAttention3D
            d.pop("_fa3d_fused_prep_disarmed", None)
            owners_raw = d.get("_fa3d_prep_owners")
            owners = _fa3d_prune_live_owners(dict(owners_raw)) if isinstance(owners_raw, dict) else {}
            owners[root_tok] = pref_bool
            d["_fa3d_prep_owners"] = owners
            mod._prefer_bhld_prep = _fa3d_effective_pref(owners)  # type: ignore[attr-defined]
            patched += 1
        return {"patched": patched, "skipped": skipped}
    except BaseException:
        for undo_fn in reversed(undo_ops):
            undo_fn()
        raise


def unpatch_fa3d_fused_prep(model: nn.Module) -> int:
    """Restore patched `FusedPrepFlashAttention3D` modules back to their exact prior class and `_prefer_bhld_prep` state.

    Respects multi-root ownership, disarms live `nn.parallel.replicate` DP descendants, and disarms foreign outer
    class wrappers via `_fa3d_fused_prep_disarmed = True` while preserving `_orig_fa3d_*` and the outer class intact.
    """
    root_ui = _unwrap_known_wrappers(model)
    anchor = root_ui.__dict__.pop("_fa3d_prep_root_anchor", None)
    root_tok: _FA3DPrepOwnerToken | None = (
        anchor.tok if (isinstance(anchor, _FA3DPrepRootAnchor) and anchor.matches_root(root_ui)) else None
    )
    if root_tok is not None:
        root_tok.alive = False
        rep_bucket = _FA3D_PREP_DP_REPLICAS.pop(root_tok.uid, None)
        if rep_bucket:
            for rref in list(rep_bucket.values()):
                rep = rref()
                if rep is None or not isinstance(rep, nn.Module):
                    continue
                rep_owners = rep.__dict__.get("_fa3d_prep_owners")
                if isinstance(rep_owners, dict):
                    rep_owners.pop(root_tok, None)
                    _fa3d_prune_live_owners(rep_owners)
                    if rep_owners:
                        rep._prefer_bhld_prep = _fa3d_effective_pref(rep_owners)  # type: ignore[attr-defined]
                        continue
                _fa3d_restore_single_mod(rep)

    restored = 0
    for mod in _iter_unique_raw_modules(model):
        has_saved = (
            ("_orig_fa3d_cls" in mod.__dict__)
            or ("_orig_fa3d_prefer_bhld" in mod.__dict__)
            or ("_fa3d_prep_owners" in mod.__dict__)
        )
        if not (has_saved or type(mod) is FusedPrepFlashAttention3D):
            continue
        owners_raw = mod.__dict__.get("_fa3d_prep_owners")
        if isinstance(owners_raw, dict):
            if root_tok is not None:
                owners_raw.pop(root_tok, None)
                _fa3d_prune_live_owners(owners_raw)
                if owners_raw:
                    if mod is root_ui:
                        root_ui._fa3d_unpatched_self_root = True  # type: ignore[attr-defined]
                    mod._prefer_bhld_prep = _fa3d_effective_pref(owners_raw)  # type: ignore[attr-defined]
                    continue
            else:
                _fa3d_prune_live_owners(owners_raw)
                if owners_raw and mod is root_ui and bool(mod.__dict__.get("_fa3d_unpatched_self_root", False)):
                    continue
                if owners_raw and mod is not root_ui:
                    # `root_ui` was never patched (or already unpatched); do not strip live sibling/ancestor owners.
                    continue
        if _fa3d_restore_single_mod(mod):
            restored += 1
    return restored


__all__ = [
    "FusedPrepFlashAttention3D",
    "fused_bhld_out_proj_mxfp8",
    "mxfp8_quant_bhld_to_blc_v1",
    "patch_fa3d_fused_prep",
    "unpatch_fa3d_fused_prep",
    "vos_fa3d_qkv_prep_v1",
]
