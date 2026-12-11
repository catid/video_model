#!/usr/bin/env python3
"""Task G28-A2: live-KD loss + 128M causal AsymKV attention speedups on sm_103a (cleanroom).

Part A -- staircase (block-causal) AsymKV FA3D without the materialised 2D bool mask.
  Upstream `VOSHybridBlock._get_block_causal_mask` (U-FV3-1 corrected math) builds a dense `[1, 1, Lq, Lkv]` bool mask
  `tq[:, None] >= tk[None, :]` with `tq = [0]*R ++ arange(T).repeat_interleave(HW)` and
  `tk = [0]*R ++ [0]*HW ++ arange(1, T).repeat_interleave(khw)` (1.28 GB at 1024:16) that sends SDPA to the slow cuDNN
  masked kernel (~290 TFLOP/s).  Keys are laid out frame-major, so the keys a frame-`t` query may see are exactly the
  key PREFIX `[0, R + HW + t*khw)` (prefix-register queries see `[0, R + HW)`, same as frame 0).  The staircase op runs
  one unmasked cuDNN flash call per query frame on that key prefix (identical softmax support => same math as the
  masked reference, no mask memory, causal tile skipping for free); backward runs the per-frame cuDNN backward and
  accumulates the dK/dV prefix partials in FP32 (single BF16 rounding at the end), 0 atomics.
  Plumbing: on installed causal blocks the instance attribute `_get_block_causal_mask` returns a `StaircaseMask`
  descriptor (a NamedTuple with the mask's `shape`, never a tensor: any consumer that would hand it to SDPA without
  this patch fails loudly instead of silently attending non-causally) and the class-level `FlashAttention3D._run_sdpa`
  wrapper routes descriptors to the staircase op (ineligible calls materialise the exact dense mask and take the
  original path; non-descriptor calls are passed through untouched).

Part B -- fused one-pass Self-KD loss (`second_opt.vos.self_kd.compute_self_kd_loss`, mask_kd + occ_kd + feat_kd).
"""
from __future__ import annotations

import copy
import hashlib
import os
import threading
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

_HERE = Path(__file__).resolve().parent

OWN_FILES = ("g28_live_kd_loss_and_128m_causal_sm103.py", "tests/test_g28_live_kd_loss_and_128m_causal_sm103.py")
AUDITED_CC = (10, 3)


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in OWN_FILES if (_HERE / f).exists()}


G28A2_STATS: dict[str, int] = {}


def _stat(key: str, n: int = 1) -> None:
    if not torch.compiler.is_compiling():
        G28A2_STATS[key] = G28A2_STATS.get(key, 0) + n


def reset_g28a2_stats() -> None:
    G28A2_STATS.clear()


# =====================================================================================================================
# Part A: staircase block-causal AsymKV attention
# =====================================================================================================================


class StaircaseMask(NamedTuple):
    """Descriptor of the U-FV3-1 block-causal mask (`shape` mirrors the dense `[1, 1, Lq, Lkv]` bool mask)."""

    T: int
    HW: int
    khw: int
    R: int
    shape: tuple[int, int, int, int]


def make_staircase_mask(T: int, HW: int, khw: int | None = None, R: int = 0) -> StaircaseMask:
    T, HW, R = int(T), int(HW), int(R)
    k = HW if khw is None else int(khw)
    if T < 1 or HW < 1 or k < 1 or R < 0:
        raise ValueError(f"invalid staircase geometry T={T} HW={HW} khw={k} R={R}")
    l_kv = R + (HW + (T - 1) * k if (k != HW and T > 1) else T * k)      # == the U-FV3-1 dense mask's width
    return StaircaseMask(T, HW, k, R, (1, 1, R + T * HW, l_kv))


def dense_block_causal_mask(desc: StaircaseMask, device: torch.device | str) -> torch.Tensor:
    """The exact dense bool mask the descriptor stands for (U-FV3-1 corrected `_get_block_causal_mask` math)."""
    T, HW, khw, R = desc.T, desc.HW, desc.khw, desc.R
    with torch.inference_mode(False):
        tq = torch.arange(T, device=device).repeat_interleave(HW)
        if khw != HW and T > 1:
            tk = torch.cat([torch.zeros(HW, device=device, dtype=torch.long),
                            torch.arange(1, T, device=device, dtype=torch.long).repeat_interleave(khw)], dim=0)
        else:
            tk = torch.arange(T, device=device).repeat_interleave(khw)
        if R > 0:
            zp = torch.zeros(R, device=device, dtype=torch.long)
            tq = torch.cat([zp, tq], dim=0)
            tk = torch.cat([zp, tk], dim=0)
        return (tq[:, None] >= tk[None, :]).view(desc.shape)


def staircase_frame_ranges(T: int, HW: int, khw: int, R: int) -> list[tuple[int, int, int]]:
    """[(q_start, q_end, kv_len)] per query group: group 0 = prefix registers + frame 0 (keys [0, R+HW)); group t>=1 =
    frame t queries (keys [0, R + HW + t*khw))."""
    if T == 1:                                     # single frame: every query sees every key (incl. khw != HW)
        return [(0, R + HW, R + khw)]
    out = [(0, R + HW, R + HW)]
    for t in range(1, T):
        out.append((R + t * HW, R + (t + 1) * HW, R + HW + t * khw))
    return out


_CUDNN_FWD = torch.ops.aten._scaled_dot_product_cudnn_attention.default
_CUDNN_BWD = torch.ops.aten._scaled_dot_product_cudnn_attention_backward.default


def _blhd_empty(B: int, L: int, H: int, D: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.empty((B, L, H, D), dtype=dtype, device=device).transpose(1, 2)


def _as_blhd(x: torch.Tensor) -> torch.Tensor:
    """[B, H, L, D] view whose memory is contiguous [B, L, H, D] (no copy when it already is)."""
    return x.transpose(1, 2).contiguous().transpose(1, 2)


def _cudnn_ready(x: torch.Tensor) -> torch.Tensor:
    """Raw cuDNN SDPA wants 16-byte-aligned storage, non-broadcast strides and a unit last stride (the
    F.scaled_dot_product_attention wrapper normally preprocesses this). ZeroTensor / neg / conj views are resolved and
    offending operands are copied to contiguous BLHD; production BLHD / BHLD tensors pass through without a copy."""
    if x._is_zerotensor():
        return _blhd_empty(*(int(d) for d in (x.shape[0], x.shape[2], x.shape[1], x.shape[3])), dtype=x.dtype,
                           device=x.device).zero_()
    if x.is_neg() or x.is_conj():
        x = x.resolve_conj().resolve_neg()
    bad = (x.stride(-1) != 1 or any(st == 0 and sz > 1 for st, sz in zip(x.stride(), x.shape))
           or (x.numel() > 0 and x.data_ptr() % 16 != 0) or any(st % 8 != 0 for st in x.stride()[:-1]))
    if bad:
        y = _blhd_empty(int(x.shape[0]), int(x.shape[2]), int(x.shape[1]), int(x.shape[3]), dtype=x.dtype,
                        device=x.device)
        y.copy_(x)
        return y
    return x


@triton.jit(do_not_specialize=["Lkv"])     # Lkv may be 1 (constexpr-specialised ints have no .to)
def _g28_stair_dkv_sum_kernel(ptr_tab, out_k, out_v, Lkv, T, HD, KL0, KHW,
                              BLOCK_L: tl.constexpr, BLOCK_HD: tl.constexpr):
    """dK / dV = FP32 sum of the per-frame BF16 prefix partials (fixed order t = 0..T-1), one rounding at the end.
    Partial t is contiguous [B, kl_t, H*D] at address ptr_tab[which * T + t] with kl_t = KL0 + t * KHW
    (KL0 = R + HW; T > 1); output contiguous [B, Lkv, H*D]."""
    pid_l = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    which = tl.program_id(2)
    l0 = pid_l * BLOCK_L
    rows = l0 + tl.arange(0, BLOCK_L)
    cols = tl.arange(0, BLOCK_HD)
    HD64 = HD.to(tl.int64)
    rows64 = rows.to(tl.int64)
    out_ptr = out_k if which == 0 else out_v
    for c0 in range(0, HD, BLOCK_HD):
        cm = (c0 + cols) < HD
        acc = tl.zeros([BLOCK_L, BLOCK_HD], dtype=tl.float32)
        for t in range(0, T):
            kl = KL0 + t * KHW
            if l0 < kl:
                base = tl.load(ptr_tab + which * T + t).to(tl.pointer_type(out_k.dtype.element_ty), bitcast=True)
                m = (rows < kl)[:, None] & cm[None, :]
                x = tl.load(base + b * kl.to(tl.int64) * HD64 + rows64[:, None] * HD64 + (c0 + cols)[None, :],
                            mask=m, other=0.0)
                acc += x.to(tl.float32)
        om = (rows < Lkv)[:, None] & cm[None, :]
        tl.store(out_ptr + b * Lkv.to(tl.int64) * HD64 + rows64[:, None] * HD64 + (c0 + cols)[None, :],
                 acc.to(out_ptr.dtype.element_ty), mask=om)


STAIR_SUM_CFG = {"BLOCK_L": 16, "BLOCK_HD": 1024, "num_warps": 8}


def _check_stair_geometry(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, T: int, HW: int, khw: int,
                          R: int) -> StaircaseMask:
    """Raw-op argument validation (the ops are public through torch.ops): shapes must match the descriptor."""
    desc = make_staircase_mask(T, HW, khw, R)
    if q.dim() != 4 or k.dim() != 4 or tuple(k.shape) != tuple(v.shape) or q.shape[0] != k.shape[0] \
            or q.shape[1] != k.shape[1] or q.shape[3] != k.shape[3]:
        raise ValueError(f"g28a2 staircase: bad q/k/v shapes {tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)}")
    if int(q.shape[2]) != desc.shape[2] or int(k.shape[2]) != desc.shape[3]:
        raise ValueError(f"g28a2 staircase: Lq/Lkv {int(q.shape[2])}/{int(k.shape[2])} != descriptor {desc.shape}")
    D, B, H = int(q.shape[3]), int(q.shape[0]), int(q.shape[1])
    if D <= 0 or D % 8 != 0 or D > 128 or not (1 <= B <= 65535) or not (1 <= H <= 65535) or desc.R + desc.HW < 2 \
            or desc.shape[2] >= 2**31 or desc.shape[3] >= 2**31:
        raise ValueError(f"g28a2 staircase: unsupported B/H/D/geometry {B}/{H}/{D}/{desc}")
    if q.dtype not in (torch.bfloat16, torch.float16) or k.dtype != q.dtype or v.dtype != q.dtype \
            or not (q.device == k.device == v.device) or q.device.type != "cuda":
        raise ValueError("g28a2 staircase: q/k/v must be same-device CUDA bf16/fp16")
    return desc


def _cudnn_lse_layout_ok() -> bool:
    # TORCH_CUDNN_SDPA_AVOID_RECOMPILE=1 switches cuDNN SDPA to the ragged (sequence-major) LSE layout: not handled.
    return os.environ.get("TORCH_CUDNN_SDPA_AVOID_RECOMPILE", "0") != "1"


def _cudnn_backend_ok() -> bool:
    """SDPA would pick cuDNN for the masked reference call: cuDNN enabled (sdpa_kernel(...) context), and under
    sdpa_kernel(..., set_priority=True) cuDNN is ordered before every enabled mask-capable backend (MATH, EFFICIENT);
    plus the default LSE layout. Evaluated per call in eager mode."""
    if not torch.backends.cuda.cudnn_sdp_enabled() or not _cudnn_lse_layout_ok():
        return False
    import torch.nn.attention as _attn

    uses_prio = getattr(_attn, "_sdpa_kernel_uses_priority", None)
    if uses_prio is not None and bool(uses_prio.get()):
        order = [int(x) for x in torch._C._get_sdp_priority_order()]
        SB = _attn.SDPBackend
        i_cudnn = order.index(int(SB.CUDNN_ATTENTION))
        if torch.backends.cuda.math_sdp_enabled() and order.index(int(SB.MATH)) < i_cudnn:
            return False
        if torch.backends.cuda.mem_efficient_sdp_enabled() and order.index(int(SB.EFFICIENT_ATTENTION)) < i_cudnn:
            return False
    return True


@torch.library.custom_op("g28a2::staircase_attn_fwd", mutates_args=(), device_types="cuda")
def _staircase_attn_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, T: int, HW: int, khw: int,
                        R: int) -> tuple[torch.Tensor, torch.Tensor]:
    _stat("stair_op_fwd")
    _check_stair_geometry(q, k, v, T, HW, khw, R)
    B, H, Lq, D = q.shape
    outs, lses = [], []
    with torch.cuda.device(q.device):
        q, k, v = _cudnn_ready(q), _cudnn_ready(k), _cudnn_ready(v)
        for q0, q1, kl in staircase_frame_ranges(T, HW, khw, R):
            r = _CUDNN_FWD(q[:, :, q0:q1], k[:, :, :kl], v[:, :, :kl], None, True)
            outs.append(r[0].transpose(1, 2))
            lses.append(r[1].reshape(B, H, q1 - q0))
        out = torch.cat(outs, dim=1).transpose(1, 2)       # [B, H, Lq, D] over contiguous [B, Lq, H, D]
        lse = torch.cat(lses, dim=2)
    return out, lse


@_staircase_attn_fwd.register_fake
def _(q, k, v, T, HW, khw, R):
    B, H, Lq, D = q.shape
    return _blhd_empty(B, Lq, H, D, dtype=q.dtype, device=q.device), q.new_empty((B, H, Lq), dtype=torch.float32)


@torch.library.custom_op("g28a2::staircase_attn_bwd", mutates_args=(), device_types="cuda")
def _staircase_attn_bwd(dout: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor,
                        lse: torch.Tensor, T: int, HW: int, khw: int,
                        R: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _stat("stair_op_bwd")
    _check_stair_geometry(q, k, v, T, HW, khw, R)
    if tuple(dout.shape) != tuple(q.shape) or tuple(out.shape) != tuple(q.shape) \
            or tuple(lse.shape) != (q.shape[0], q.shape[1], q.shape[2]):
        raise ValueError("g28a2 staircase bwd: dout/out/lse shapes do not match q")
    if dout.device != q.device or out.device != q.device or lse.device != q.device or dout.dtype != q.dtype \
            or out.dtype != q.dtype or lse.dtype != torch.float32:
        raise ValueError("g28a2 staircase bwd: dout/out must match q's device/dtype and lse must be FP32 on it")
    B, H, Lq, D = q.shape
    Lkv = int(k.shape[2])
    with torch.cuda.device(q.device):
        dout, q, k, v, out = (_cudnn_ready(x) for x in (dout, q, k, v, out))
        lse = _materialize(lse)
        seed = torch.zeros((), dtype=torch.int64, device=q.device)
        offs = torch.zeros((), dtype=torch.int64, device=q.device)
        ranges = staircase_frame_ranges(T, HW, khw, R)
        capturing = torch.cuda.is_current_stream_capturing()
        dqs, dks, dvs = [], [], []
        dk_acc = dv_acc = None
        if capturing:                                      # CUDA-graph capture: no host tables, in-graph FP32 sums
            dk_acc = torch.zeros((B, Lkv, H, D), dtype=torch.float32, device=q.device).transpose(1, 2)
            dv_acc = torch.zeros((B, Lkv, H, D), dtype=torch.float32, device=q.device).transpose(1, 2)
        for q0, q1, kl in ranges:
            lq = q1 - q0
            g = _CUDNN_BWD(dout[:, :, q0:q1], q[:, :, q0:q1], k[:, :, :kl], v[:, :, :kl], out[:, :, q0:q1],
                           lse[:, :, q0:q1].contiguous().view(B, H, lq, 1), seed, offs, None, None, None, lq, kl,
                           0.0, False)
            dqs.append(g[0].transpose(1, 2))
            if capturing:
                dk_acc[:, :, :kl].add_(g[1])
                dv_acc[:, :, :kl].add_(g[2])
            else:
                dks.append(_as_blhd(g[1]))
                dvs.append(_as_blhd(g[2]))
        dq = torch.cat(dqs, dim=1).transpose(1, 2)
        if capturing:
            return dq, _as_blhd(dk_acc.to(k.dtype)), _as_blhd(dv_acc.to(v.dtype))
        if len(ranges) == 1:                               # T == 1: one full-prefix call, nothing to sum
            dk1 = _blhd_empty(B, Lkv, H, D, dtype=k.dtype, device=q.device)
            dv1 = _blhd_empty(B, Lkv, H, D, dtype=v.dtype, device=q.device)
            dk1.copy_(dks[0])
            dv1.copy_(dvs[0])
            return dq, dk1, dv1
        dk = _blhd_empty(B, Lkv, H, D, dtype=k.dtype, device=q.device)
        dv = _blhd_empty(B, Lkv, H, D, dtype=v.dtype, device=q.device)
        # pinned host staging + non_blocking H2D: no host sync (the caching host allocator keeps the staging block alive
        # until the copy has executed); not used under CUDA-graph capture (branch above)
        ptr_tab = torch.tensor([x.data_ptr() for x in dks] + [x.data_ptr() for x in dvs], dtype=torch.int64,
                               device="cpu").pin_memory().to(q.device, non_blocking=True)
        BL = int(STAIR_SUM_CFG["BLOCK_L"])
        _g28_stair_dkv_sum_kernel[(triton.cdiv(Lkv, BL), B, 2)](
            ptr_tab, dk, dv, Lkv, len(ranges), H * D, R + HW, khw, BLOCK_L=BL,
            BLOCK_HD=int(STAIR_SUM_CFG["BLOCK_HD"]), num_warps=int(STAIR_SUM_CFG["num_warps"]))
        del dks, dvs                                       # stream-ordered: the allocator recycles after the kernel
    return dq, dk, dv


@_staircase_attn_bwd.register_fake
def _(dout, q, k, v, out, lse, T, HW, khw, R):
    B, H, Lq, D = q.shape
    Lkv = k.shape[2]
    return (_blhd_empty(B, Lq, H, D, dtype=q.dtype, device=q.device),
            _blhd_empty(B, Lkv, H, D, dtype=k.dtype, device=q.device),
            _blhd_empty(B, Lkv, H, D, dtype=v.dtype, device=q.device))


def _stair_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    q, k, v, T, HW, khw, R = inputs
    out, lse = output
    ctx.mark_non_differentiable(lse)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(q, k, v, out, lse)
    ctx.geom = (int(T), int(HW), int(khw), int(R))


def _stair_backward(ctx: Any, dout: torch.Tensor, dlse: torch.Tensor | None) -> tuple[Any, ...]:
    q, k, v, out, lse = ctx.saved_tensors
    T, HW, khw, R = ctx.geom
    if dout is None:
        return None, None, None, None, None, None, None
    dq, dk, dv = torch.ops.g28a2.staircase_attn_bwd(dout, q, k, v, out, lse, T, HW, khw, R)
    return dq, dk, dv, None, None, None, None


torch.library.register_autograd("g28a2::staircase_attn_fwd", _stair_backward, setup_context=_stair_setup_context)


def staircase_eligible(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, desc: StaircaseMask) -> bool:
    if not (isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor)):
        return False
    if not (q.is_cuda and k.is_cuda and v.is_cuda) or q.device != k.device or q.device != v.device:
        return False
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        return False
    if q.dtype not in (torch.bfloat16, torch.float16) or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    if q.dtype == torch.float16 and torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        return False          # FP16 per-frame dK/dV partials can overflow where the dense FP32-accumulated sum does not
    B, H, Lq, D = (int(x) for x in q.shape)
    if tuple(k.shape) != tuple(v.shape) or int(k.shape[0]) != B or int(k.shape[1]) != H or int(k.shape[3]) != D:
        return False
    if D <= 0 or D % 8 != 0 or D > 128 or min(B, H, Lq) <= 0 or B > 65535 or H > 65535:   # sum-kernel grid y = B
        return False
    if Lq != desc.shape[2] or int(k.shape[2]) != desc.shape[3] or Lq >= 2**31 or int(k.shape[2]) >= 2**31:
        return False
    if desc.R + desc.HW < 2:                                 # cuDNN SDPA rejects s_q == s_kv == 1 (group 0)
        return False
    if torch.compiler.is_compiling():
        # The SDPA backend selection (sdpa_kernel / env) is runtime state Dynamo cannot guard: compiled graphs take the
        # exact dense-mask path (identical to upstream, backend chosen at run time by SDPA itself). The production
        # 128M A-blocks run eagerly under regional compile and keep the staircase (gate: stair_op hits).
        return False
    if not _cudnn_backend_ok():                               # honour sdpa_kernel(...) / cuDNN LSE layout env
        return False
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        return False
    if torch.cuda.get_device_capability(q.device) != AUDITED_CC:
        return False
    return True


def _autocast_like_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """SDPA's CUDA autocast policy (lower-precision op), per operand: only CUDA fp32 / fp16 / bf16 tensors are cast to
    the autocast dtype; anything else (fp64, complex, ...) is left as is (and then fails eligibility)."""
    if not torch.is_autocast_enabled("cuda"):
        return q, k, v
    dt = torch.get_autocast_dtype("cuda")

    def c(x: torch.Tensor) -> torch.Tensor:
        ok = isinstance(x, torch.Tensor) and x.is_cuda and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
        return x.to(dt) if ok and x.dtype != dt else x

    return c(q), c(k), c(v)


def staircase_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, desc: StaircaseMask) -> torch.Tensor:
    """`F.scaled_dot_product_attention(q, k, v, attn_mask=dense_block_causal_mask(desc))`; ineligible inputs take
    exactly that dense call on the ORIGINAL operands."""
    q2, k2, v2 = _autocast_like_sdpa(q, k, v)
    if not staircase_eligible(q2, k2, v2, desc):
        _stat("stair_fallback_direct")
        return F.scaled_dot_product_attention(q, k, v, attn_mask=dense_block_causal_mask(desc, q.device))
    out, _lse = torch.ops.g28a2.staircase_attn_fwd(q2, k2, v2, desc.T, desc.HW, desc.khw, desc.R)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Part A lifecycle: per-block instance shim (`_get_block_causal_mask` -> descriptor) + class-level `_run_sdpa` wrapper
# ---------------------------------------------------------------------------------------------------------------------


class _BlockMaskShim:
    """Instance-level `_get_block_causal_mask` of an installed causal block (called WITHOUT `self`).
    live  -> `StaircaseMask` descriptor (consumed by the `_run_sdpa` wrapper);
    dead  -> the exact dense U-FV3-1 mask (copies / pickles / released-but-still-referenced shims never hand a descriptor
             to an unpatched SDPA path)."""

    def __init__(self, owner: Any = None) -> None:
        import weakref

        self.live = False
        self.refs = 0
        self._owner = weakref.ref(owner) if owner is not None else None
        self._dense_cache: dict[tuple[Any, ...], torch.Tensor] = {}

    def owned_by(self, blk: Any) -> bool:
        return self._owner is not None and self._owner() is blk

    def __call__(self, T: int, HW: int, device: Any = None, *, n_prefix_tokens: int = 0,
                 kv_hw: int | None = None) -> Any:
        desc = make_staircase_mask(T, HW, kv_hw, n_prefix_tokens)
        if self.live:
            return desc
        dev = torch.device(device) if device is not None else torch.device("cpu")
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        key = (desc, dev.type, dev.index)
        from torch._guards import detect_fake_mode

        cacheable = not torch.compiler.is_compiling() and detect_fake_mode() is None
        m = self._dense_cache.get(key) if cacheable else None
        if m is None:
            m = dense_block_causal_mask(desc, dev)
            if cacheable and type(m) is torch.Tensor and not m.is_meta and not m.is_inference():
                self._dense_cache = {key: m}      # at most one cached real mask per dead shim
        return m

    def _dead_copy(self) -> "_BlockMaskShim":
        return _BlockMaskShim()

    def __copy__(self) -> "_BlockMaskShim":
        return self._dead_copy()

    def __deepcopy__(self, memo: dict) -> "_BlockMaskShim":
        return self._dead_copy()

    def __reduce__(self) -> Any:
        return (_BlockMaskShim, ())

    def __getstate__(self) -> Any:            # weakrefs are not picklable; copies are dead and unowned anyway
        return {}


def _staircase_dispatch(mod: Any, orig: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, desc: StaircaseMask,
                        is_causal: bool, extra: dict[str, Any]) -> torch.Tensor:
    ok = (not is_causal and not extra and getattr(mod, "_sdpa_override", None) is None
          and not bool(getattr(mod, "enable_gqa", False)))
    if ok:
        q2, k2, v2 = _autocast_like_sdpa(q, k, v)
        if staircase_eligible(q2, k2, v2, desc):
            _stat("stair_hit")
            out, _lse = torch.ops.g28a2.staircase_attn_fwd(q2, k2, v2, desc.T, desc.HW, desc.khw, desc.R)
            return out
    _stat("stair_fallback")
    return orig(mod, q, k, v, attn_mask=dense_block_causal_mask(desc, q.device), is_causal=is_causal, **extra)


def _make_run_sdpa_wrapper(orig: Any) -> Any:
    def _g28a2_run_sdpa(self: Any, q_sdpa: torch.Tensor, k_sdpa: torch.Tensor, v_sdpa: torch.Tensor, *,
                        attn_mask: Any = None, is_causal: bool = False, **extra: Any) -> torch.Tensor:
        if isinstance(attn_mask, StaircaseMask):
            return _staircase_dispatch(self, orig, q_sdpa, k_sdpa, v_sdpa, attn_mask, is_causal, extra)
        return orig(self, q_sdpa, k_sdpa, v_sdpa, attn_mask=attn_mask, is_causal=is_causal, **extra)

    _g28a2_run_sdpa._g28a2_orig = orig  # type: ignore[attr-defined]
    _g28a2_run_sdpa.__qualname__ = "_g28a2_run_sdpa"
    return _g28a2_run_sdpa


def _make_forward_wrapper(orig: Any) -> Any:
    """FA3D.forward(external_kv=...) calls F.scaled_dot_product_attention directly (not `_run_sdpa`): a descriptor
    arriving there is materialised to the exact dense mask; every other call passes through untouched."""
    def _g28a2_fa3d_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        am = kwargs.get("attn_mask")
        if isinstance(am, StaircaseMask) and kwargs.get("external_kv") is not None:
            x = args[0] if args else kwargs.get("x")
            kwargs["attn_mask"] = dense_block_causal_mask(am, x.device)
            _stat("stair_fallback_external_kv")
        return orig(self, *args, **kwargs)

    _g28a2_fa3d_forward._g28a2_orig = orig  # type: ignore[attr-defined]
    _g28a2_fa3d_forward.__qualname__ = "_g28a2_fa3d_forward"
    return _g28a2_fa3d_forward


# Whitelisted upstream classes (module, qualname): the block class that DEFINES `_get_block_causal_mask` and the mixer
# class that DEFINES `_run_sdpa` / `forward`. Subclass overrides and foreign class-level wrappers are skipped.
_KNOWN_BLOCK_CLASSES: set[tuple[str, str]] = {("second_opt.vos.models", "VOSHybridBlock")}
_KNOWN_MIXER_CLASSES: set[tuple[str, str]] = {("second_opt.vos.attention_3d", "FlashAttention3D")}


def allow_causal_classes(block_cls: type | None = None, mixer_cls: type | None = None) -> None:
    """Extend the whitelist (tests / other trees exposing the same block-causal + `_run_sdpa` contract)."""
    if block_cls is not None:
        _KNOWN_BLOCK_CLASSES.add((block_cls.__module__, block_cls.__qualname__))
    if mixer_cls is not None:
        _KNOWN_MIXER_CLASSES.add((mixer_cls.__module__, mixer_cls.__qualname__))


_ALOCK = threading.RLock()
# cls_refs: owner class -> refcount; wrappers: owner class -> our live wrapper; buried: owner class -> foreign object on top
_ASTATE: dict[str, Any] = {"cls_refs": {}, "wrappers": {}, "buried": {}, "fwd_wrappers": {}, "fwd_buried": {},
                           "epoch": 0, "live_tokens": set()}


def _unwrap_model(model: Any) -> Any:
    m = model
    for _ in range(8):
        nxt = getattr(m, "module", None) if isinstance(getattr(m, "module", None), torch.nn.Module) else None
        nxt = nxt if nxt is not None else getattr(m, "_orig_mod", None)
        if not isinstance(nxt, torch.nn.Module):
            break
        m = nxt
    return m


def _definer(obj: Any, name: str) -> type | None:
    for c in type(obj).__mro__:
        if name in c.__dict__:
            return c
    return None


def _sdpa_owner(mixer: Any) -> type | None:
    return _definer(mixer, "_run_sdpa")


def _is_original_function(fn: Any, module_name: str, name: str) -> bool:
    """`fn` is the function object defined in `module_name`'s source as `name` (functools.wraps wrappers copy
    __module__ / __qualname__ but not the code object, and carry __wrapped__)."""
    import sys
    import types

    mod = sys.modules.get(module_name)
    code = getattr(fn, "__code__", None)
    return (type(fn) is types.FunctionType and not hasattr(fn, "__wrapped__") and code is not None
            and code.co_name == name and mod is not None and getattr(mod, "__file__", None) is not None
            and os.path.abspath(code.co_filename) == os.path.abspath(mod.__file__))


def _pristine(owner: type, name: str) -> bool:
    fn = owner.__dict__.get(name)
    return (getattr(fn, "__qualname__", None) == f"{owner.__qualname__}.{name}"
            and _is_original_function(fn, owner.__module__, name))


def _owner_ok(owner: type) -> str | None:
    """None if the owner class may be (or already is) routed by us; else the skip reason."""
    for name, wkey in (("_run_sdpa", "wrappers"), ("forward", "fwd_wrappers")):
        cur = owner.__dict__.get(name)
        ours = _ASTATE[wkey].get(owner)
        # only the pristine upstream method or our own live router on top: a foreign wrapper (incl. one that buried
        # ours earlier) may not forward descriptors, so it is never trusted
        if _pristine(owner, name) or (ours is not None and cur is ours):
            continue
        return f"foreign class-level {owner.__qualname__}.{name} wrapper"
    return None


_ALLOWED_MASK_FNS: list[Any] = []
_RECOGNISED_MASK_SHIMS = {("g28_flagship_v3_compat_fast_teacher_sm103.py", "_vhb_block_causal_mask_shim")}


def allow_block_mask_impl(fn: Any) -> None:
    """Whitelist a class-level `_get_block_causal_mask` implementation with the U-FV3-1 block-causal semantics."""
    if not any(fn is f for f in _ALLOWED_MASK_FNS):
        _ALLOWED_MASK_FNS.append(fn)


def _mask_impl_ok(fn: Any, bdef: type, depth: int = 0) -> bool:
    """The class-level mask builder has the U-FV3-1 block-causal semantics: the pristine upstream method, a recognised
    U-FV3-1 shim (G28-A1), a registered implementation, or the G18 inference-mode guard wrapping one of those."""
    code = getattr(fn, "__code__", None)
    if code is None or depth > 4:
        return False
    if any(fn is f for f in _ALLOWED_MASK_FNS):
        return True
    base = os.path.basename(code.co_filename)
    if (base, code.co_name) in _RECOGNISED_MASK_SHIMS:
        return True
    if (base, code.co_name) == ("g18_inference_mode_cache_fixes.py", "g18_inference_safe_getter"):
        inner = getattr(fn, "__wrapped__", None)
        return inner is not None and _mask_impl_ok(inner, bdef, depth + 1)
    return _is_original_function(fn, bdef.__module__, "_get_block_causal_mask")


_BLOCK_MASK_CONSUMERS = ("forward", "forward_flat_registers", "forward_flat_registers_pending", "forward_5d_pending",
                         "forward_mixer_delta_flat_registers", "forward_mixer_delta_5d", "_run_norm1_qkv_pending",
                         "_can_run_asym_topk_salience", "_forward_fa_asym_topk")


def _instance_overrides(m: Any) -> list[str]:
    return sorted(k for k in m.__dict__ if k == "__call__" or k == "forward" or k.startswith("forward_")
                  or k in ("_run_norm1_qkv_pending", "_can_run_asym_topk_salience", "_forward_fa_asym_topk"))


def _candidate_blocks(model: Any) -> tuple[list[tuple[str, Any, type]], list[dict[str, Any]]]:
    picked: list[tuple[str, Any, type]] = []
    skipped: list[dict[str, Any]] = []
    for name, m in _unwrap_model(model).named_modules():
        bdef = _definer(m, "_get_block_causal_mask")
        if bdef is None or not callable(getattr(type(m), "_get_block_causal_mask", None)):
            continue
        if not bool(getattr(m, "causal_temporal", False)):
            continue
        mixer = getattr(m, "mixer", None)
        owner = _sdpa_owner(mixer) if mixer is not None else None
        if owner is None:
            continue
        if (bdef.__module__, bdef.__qualname__) not in _KNOWN_BLOCK_CLASSES:
            skipped.append({"block": name, "reason": f"_get_block_causal_mask defined by unknown {bdef.__qualname__}"})
            continue
        if (type(m).__module__, type(m).__qualname__) not in _KNOWN_BLOCK_CLASSES:
            # exact type only: a subclass may re-implement any forward path / mask consumer differently
            skipped.append({"block": name, "reason": f"block type {type(m).__qualname__} is not whitelisted"})
            continue
        odd_cls = [meth for meth in _BLOCK_MASK_CONSUMERS if meth in bdef.__dict__ and not _pristine(bdef, meth)]
        if odd_cls:
            skipped.append({"block": name, "reason": f"class-level replaced block methods {odd_cls}"})
            continue
        if not _mask_impl_ok(bdef.__dict__["_get_block_causal_mask"], bdef):
            skipped.append({"block": name, "reason": "class-level _get_block_causal_mask is not a recognised "
                                                     "U-FV3-1 implementation"})
            continue
        ov = _instance_overrides(m)
        if ov:
            skipped.append({"block": name, "reason": f"instance-level overrides {ov}"})
            continue
        fdef = _definer(mixer, "forward")
        if (owner.__module__, owner.__qualname__) not in _KNOWN_MIXER_CLASSES or fdef is not owner:
            skipped.append({"block": name, "reason": f"mixer _run_sdpa/forward defined by unknown class "
                                                     f"{owner.__qualname__}/{getattr(fdef, '__qualname__', None)}"})
            continue
        inst = m.__dict__.get("_get_block_causal_mask")
        if inst is not None and not isinstance(inst, _BlockMaskShim):
            skipped.append({"block": name, "reason": "foreign instance-level _get_block_causal_mask"})
            continue
        if "_run_sdpa" in mixer.__dict__ or "forward" in mixer.__dict__:
            skipped.append({"block": name, "reason": "foreign instance-level mixer._run_sdpa/forward"})
            continue
        why = _owner_ok(owner)
        if why is not None:
            skipped.append({"block": name, "reason": why})
            continue
        picked.append((name, m, owner))
    return picked, skipped


class G28A2CausalHandle:
    """Single-release, weakref-only (0 strong refs to the model), copy/deepcopy/pickle-safe handle of one
    `install_g28a2_causal(model)` call. If the model is garbage-collected first, a `weakref.finalize(atexit=False)` on
    the model root releases the class-level router reference."""

    def __init__(self, report: dict[str, Any], *, _blocks: list[tuple[Any, _BlockMaskShim]] | None = None,
                 _owners: list[type] | None = None, _token: object | None = None, _fin: Any = None) -> None:
        self.report = report
        self._blocks = _blocks or []           # [(weakref(block), shim)]
        self._owners = _owners or []
        self._token = _token
        self._fin = _fin

    def uninstall(self) -> dict[str, Any]:
        with _ALOCK:
            tok, self._token = self._token, None
            fin, self._fin = self._fin, None
            if fin is not None:
                fin.detach()
            if tok is None or tok not in _ASTATE["live_tokens"]:
                return {"released": False}
            _ASTATE["live_tokens"].discard(tok)
            blocks, owners = self._blocks, self._owners
            self._blocks, self._owners = [], []
            return _release(blocks, owners)

    @property
    def live(self) -> bool:
        return self._token is not None and self._token in _ASTATE["live_tokens"]

    def __copy__(self) -> "G28A2CausalHandle":
        return G28A2CausalHandle(copy.deepcopy(self.report))

    def __deepcopy__(self, memo: dict) -> "G28A2CausalHandle":
        return G28A2CausalHandle(copy.deepcopy(self.report, memo))

    def __reduce__(self) -> Any:
        return (G28A2CausalHandle, (copy.deepcopy(self.report),))

    def __enter__(self) -> "G28A2CausalHandle":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.uninstall()


_OWNER_ATTRS = (("_run_sdpa", "wrappers", "buried", _make_run_sdpa_wrapper),
                ("forward", "fwd_wrappers", "fwd_buried", _make_forward_wrapper))


def _acquire_owner(owner: type) -> None:
    refs = _ASTATE["cls_refs"].get(owner, 0)
    if refs > 0:
        _ASTATE["cls_refs"][owner] = refs + 1
        return
    done: list[tuple[str, Any]] = []
    try:
        for name, wkey, bkey, make in _OWNER_ATTRS:
            cur = owner.__dict__[name]
            w = _ASTATE[wkey].get(owner)
            if w is not None and cur is w:
                pass                             # ours is still on top
            else:
                w = make(cur)
                setattr(owner, name, w)
                done.append((name, cur))
            _ASTATE[wkey][owner] = w
            _ASTATE[bkey].pop(owner, None)
    except BaseException:
        for name, prev in reversed(done):
            setattr(owner, name, prev)
        raise
    _ASTATE["cls_refs"][owner] = 1


def _release_owner(owner: type) -> str:
    refs = _ASTATE["cls_refs"].get(owner, 0)
    if refs > 1:
        _ASTATE["cls_refs"][owner] = refs - 1
        return "decref"
    if refs <= 0:
        return "noop"
    _ASTATE["cls_refs"].pop(owner, None)
    states = []
    for name, wkey, bkey, _make in _OWNER_ATTRS:
        w = _ASTATE[wkey].get(owner)
        cur = owner.__dict__.get(name)
        if w is not None and cur is w:
            setattr(owner, name, w._g28a2_orig)
            _ASTATE[wkey].pop(owner, None)
            _ASTATE[bkey].pop(owner, None)
            states.append("restored")
        else:
            _ASTATE[bkey][owner] = cur            # a foreign wrapper sits on top: ours stays a descriptor-only router
            states.append("buried")
    return "restored" if all(x == "restored" for x in states) else "buried"


def _release(blocks: list[tuple[Any, _BlockMaskShim]], owners: list[type]) -> dict[str, Any]:
    rep: dict[str, Any] = {"released": True, "blocks_restored": 0, "blocks_decref": 0, "blocks_buried": 0,
                           "blocks_gone": 0, "owners": {}}
    for blk_ref, shim in blocks:                  # kill descriptors first (dead shims emit the dense mask)
        shim.refs -= 1
        if shim.refs > 0:
            rep["blocks_decref"] += 1
            continue
        shim.live = False
        blk = blk_ref()
        if blk is None:
            rep["blocks_gone"] += 1
        elif blk.__dict__.get("_get_block_causal_mask") is shim:
            del blk.__dict__["_get_block_causal_mask"]
            rep["blocks_restored"] += 1
        else:
            rep["blocks_buried"] += 1
    for owner in owners:
        rep["owners"][owner.__qualname__] = _release_owner(owner)
    return rep


def _on_model_gc(blocks: list[tuple[Any, _BlockMaskShim]], owners: list[type], tok: object) -> None:
    with _ALOCK:
        if tok in _ASTATE["live_tokens"]:
            _ASTATE["live_tokens"].discard(tok)
            _release(blocks, owners)


def install_g28a2_causal(model: Any) -> G28A2CausalHandle:
    """Route every causal FA3D block of `model` through the staircase op. Atomic (preflight, commit, rollback)."""
    import weakref

    with _ALOCK:
        root = _unwrap_model(model)
        picked, skipped = _candidate_blocks(model)
        owners = sorted({o for _, _, o in picked}, key=lambda c: c.__module__ + "." + c.__qualname__)
        done_owners: list[type] = []
        done_blocks: list[tuple[Any, _BlockMaskShim]] = []
        try:
            for o in owners:
                _acquire_owner(o)
                done_owners.append(o)
            for _name, blk, _o in picked:
                shim = blk.__dict__.get("_get_block_causal_mask")
                if not isinstance(shim, _BlockMaskShim) or not shim.owned_by(blk):
                    shim = _BlockMaskShim(blk)        # a shim shared through copy.copy(block) is never adopted
                    blk.__dict__["_get_block_causal_mask"] = shim
                shim.refs += 1
                shim.live = True
                done_blocks.append((weakref.ref(blk), shim))
        except BaseException:
            _release(done_blocks, done_owners)
            raise
        tok = object()
        try:
            fin = weakref.finalize(root, _on_model_gc, list(done_blocks), list(done_owners), tok)
            fin.atexit = False
        except BaseException:
            _release(done_blocks, done_owners)
            raise
        _ASTATE["live_tokens"].add(tok)
        _ASTATE["epoch"] += 1
        rep = {"blocks": [n for n, _, _ in picked], "skipped": skipped,
               "owners": [o.__module__ + "." + o.__qualname__ for o in owners], "epoch": _ASTATE["epoch"]}
        return G28A2CausalHandle(rep, _blocks=done_blocks, _owners=done_owners, _token=tok, _fin=fin)


def causal_state() -> dict[str, Any]:
    with _ALOCK:
        return {"cls_refs": {c.__qualname__: r for c, r in _ASTATE["cls_refs"].items()},
                "buried": sorted({c.__qualname__ for c in list(_ASTATE["buried"]) + list(_ASTATE["fwd_buried"])}),
                "live_handles": len(_ASTATE["live_tokens"])}


# =====================================================================================================================
# Part B: fused one-pass Self-KD (mask_kd + feat_kd pixel/token passes; frame-level gating stays exact torch FP64)
# =====================================================================================================================
# The eager reference evaluates every per-pixel / per-token quantity UNGATED by the per-frame gates (vis_gate is a
# function of per-frame teacher statistics; w_feat_bt > 0 is per frame), then zeroes whole frames. So one pass computes,
# per (b, t>=1, k) frame, the teacher statistics AND the ungated ROI / BG KL sums + counts; the torch epilogue applies
# the frame gates with the reference's own FP64 formulas. Pixel math replicates ATen op-for-op (IEEE div, libdevice
# exp/log1p, no FMA contraction), so the per-pixel KL values and the dZ_s gradient match the eager graph.

_INF = float("inf")


@triton.jit
def _g28_sigmoid(x):
    return tl.math.div_rn(1.0, 1.0 + libdevice.exp(-x))


@triton.jit
def _g28_bce_logits(x, p):
    # ATen: (1 - target) * input - log_sigmoid(input); log_sigmoid(x) = min(x, 0) - log1p(exp(-|x|))
    return (1.0 - p) * x - (tl.minimum(x, 0.0) - libdevice.log1p(libdevice.exp(-tl.abs(x))))


@triton.jit
def _g28_kd_pixel(s_ptr, t_ptr, y_ptr, ig_ptr, s_base, t_base, y_base, i_base, idx, m,
                  inv_T, agree_min, roi_lo, roi_hi, HAS_IG: tl.constexpr, Y_BOOL: tl.constexpr,
                  IG_BOOL: tl.constexpr):
    y_raw = tl.load(y_ptr + y_base + idx, mask=m, other=0)
    if Y_BOOL:                                       # bool storage viewed as uint8: torch's bool->float is (byte != 0)
        y = tl.where(y_raw != 0, 1.0, 0.0)
    else:
        y = y_raw.to(tl.float32)
    pix_ok = m & (tl.abs(y) < float("inf")) & (y >= -0.5) & (y <= 1.5)
    if HAS_IG:
        ig_raw = tl.load(ig_ptr + i_base + idx, mask=m, other=0)
        if IG_BOOL:
            ig = tl.where(ig_raw != 0, 1.0, 0.0)
        else:
            ig = ig_raw.to(tl.float32)
        pix_ok = pix_ok & (tl.abs(ig) < float("inf")) & (ig <= 0.5)
    ypos = pix_ok & (y > 0.5)
    ybin = ypos.to(tl.float32)
    tm = tl.load(t_ptr + t_base + idx, mask=m, other=0.0).to(tl.float32)
    t_fin = tl.abs(tm) < float("inf")
    t_safe = tl.where(t_fin, tm, 0.0)
    p_t1 = _g28_sigmoid(t_safe)
    pok_t = pix_ok & t_fin
    zs = tl.load(s_ptr + s_base + idx, mask=m, other=0.0).to(tl.float32)
    s_fin = tl.abs(zs) < float("inf")
    c_agree = ybin * p_t1 + (1.0 - ybin) * (1.0 - p_t1)
    pg = pok_t & s_fin & (c_agree >= agree_min)
    roi = pg & ((ybin > 0.5) | ((p_t1 > roi_lo) & (p_t1 < roi_hi)))
    bg = pg & (roi == 0)
    x_t = t_safe * inv_T
    p_tT = _g28_sigmoid(x_t)
    x_s = tl.where(pg, zs, 0.0) * inv_T
    return ypos, ybin, pix_ok, pok_t, p_t1, roi, bg, pg, x_t, p_tT, x_s


@triton.jit(do_not_specialize=["T1", "K"])
def _g28_kd_mask_fwd_kernel(s_ptr, t_ptr, y_ptr, ig_ptr, part_ptr, ptt_ptr, code_ptr,
                            T1, K, HW, CHUNK,
                            s_sb, s_st, s_sk, s_t0, t_sb, t_st, t_sk, t_t0,
                            y_sb, y_st, y_sk, y_t0, i_sb, i_st, i_sk, i_t0,
                            inv_T, T2, agree_min, roi_lo, roi_hi,
                            HAS_IG: tl.constexpr, Y_BOOL: tl.constexpr, IG_BOOL: tl.constexpr,
                            STORE_BWD: tl.constexpr, BLOCK: tl.constexpr):
    """Per (b, t>=1, k) frame chunk: teacher stats + ungated ROI/BG KL partials; with STORE_BWD also the backward
    coefficients p_tT (FP32) and code (0 none, 1 ROI, 2 BG) per pixel, so the backward never re-reads teacher / GT /
    ignore (nothing teacher-side is saved for autograd)."""
    f = tl.program_id(0)
    c = tl.program_id(1)
    n_ch = tl.num_programs(1)
    k = f % K
    bt = f // K
    t1 = bt % T1
    b = (bt // T1).to(tl.int64)
    k64 = k.to(tl.int64)
    s_base = b * s_sb + (t1 + s_t0).to(tl.int64) * s_st + k64 * s_sk
    t_base = b * t_sb + (t1 + t_t0).to(tl.int64) * t_st + k64 * t_sk
    y_base = b * y_sb + (t1 + y_t0).to(tl.int64) * y_st + k64 * y_sk
    i_base = b * i_sb + (t1 + i_t0).to(tl.int64) * i_st + k64 * i_sk
    a_inter = tl.zeros([BLOCK], dtype=tl.float64)
    a_union = tl.zeros([BLOCK], dtype=tl.float64)
    a_kr = tl.zeros([BLOCK], dtype=tl.float64)
    a_kb = tl.zeros([BLOCK], dtype=tl.float64)
    n_pokt = tl.zeros([BLOCK], dtype=tl.int32)
    n_fg = tl.zeros([BLOCK], dtype=tl.int32)
    n_ypos = tl.zeros([BLOCK], dtype=tl.int32)
    n_pok = tl.zeros([BLOCK], dtype=tl.int32)
    n_roi = tl.zeros([BLOCK], dtype=tl.int32)
    n_bg = tl.zeros([BLOCK], dtype=tl.int32)
    start = c * CHUNK
    end = tl.minimum(start + CHUNK, HW)
    for off in range(start, end, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < end
        ypos, ybin, pix_ok, pok_t, p_t1, roi, bg, pg, x_t, p_tT, x_s = _g28_kd_pixel(
            s_ptr, t_ptr, y_ptr, ig_ptr, s_base, t_base, y_base, i_base, idx, m,
            inv_T, agree_min, roi_lo, roi_hi, HAS_IG, Y_BOOL, IG_BOOL)
        p_t_v = tl.where(pok_t, p_t1, 0.0)
        y_v = tl.where(pok_t, ybin, 0.0)
        pv_yv = p_t_v * y_v
        a_inter += pv_yv.to(tl.float64)
        a_union += ((p_t_v + y_v) - pv_yv).to(tl.float64)
        n_pokt += pok_t.to(tl.int32)
        n_fg += (p_t_v > 0.5).to(tl.int32)
        n_ypos += ypos.to(tl.int32)
        n_pok += pix_ok.to(tl.int32)
        h_t = _g28_bce_logits(x_t, p_tT)
        kl = T2 * (_g28_bce_logits(x_s, p_tT) - h_t)
        a_kr += tl.where(roi, kl, 0.0).to(tl.float64)
        a_kb += tl.where(bg, kl, 0.0).to(tl.float64)
        n_roi += roi.to(tl.int32)
        n_bg += bg.to(tl.int32)
        if STORE_BWD:
            cb = f.to(tl.int64) * HW
            tl.store(ptt_ptr + cb + idx, p_tT, mask=m)
            tl.store(code_ptr + cb + idx, tl.where(roi, 1, tl.where(bg, 2, 0)).to(tl.uint8), mask=m)
    pb = (f.to(tl.int64) * n_ch + c) * 10
    tl.store(part_ptr + pb + 0, tl.sum(a_inter, axis=0))
    tl.store(part_ptr + pb + 1, tl.sum(a_union, axis=0))
    tl.store(part_ptr + pb + 2, tl.sum(n_pokt, axis=0).to(tl.float64))
    tl.store(part_ptr + pb + 3, tl.sum(n_fg, axis=0).to(tl.float64))
    tl.store(part_ptr + pb + 4, tl.sum(n_ypos, axis=0).to(tl.float64))
    tl.store(part_ptr + pb + 5, tl.sum(n_pok, axis=0).to(tl.float64))
    tl.store(part_ptr + pb + 6, tl.sum(n_roi, axis=0).to(tl.float64))
    tl.store(part_ptr + pb + 7, tl.sum(n_bg, axis=0).to(tl.float64))
    tl.store(part_ptr + pb + 8, tl.sum(a_kr, axis=0))
    tl.store(part_ptr + pb + 9, tl.sum(a_kb, axis=0))


@triton.jit(do_not_specialize=["T", "K"])
def _g28_kd_mask_bwd_kernel(s_ptr, ptt_ptr, code_ptr, g_ptr, ds_ptr, T, K, HW, CHUNK, s_sb, s_st, s_sk, inv_T, T2,
                            BLOCK: tl.constexpr):
    """dZ_s of the mask KL from the student logits + the forward's per-pixel coefficients (same op order as the eager
    autograd graph: ((g * T^2) * (sigmoid(z_s / T) - p_tT)) * (1 / T)). Grid over ALL (b, t, k) frames of s (ds is
    contiguous like s): t == 0 frames are written as zeros."""
    f = tl.program_id(0)
    c = tl.program_id(1)
    k = f % K
    bt = f // K
    tt = bt % T
    b = (bt // T).to(tl.int64)
    k64 = k.to(tl.int64)
    ds_base = f.to(tl.int64) * HW
    start = c * CHUNK
    end = tl.minimum(start + CHUNK, HW)
    if tt == 0:
        for off in range(start, end, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            tl.store(ds_ptr + ds_base + idx, tl.zeros([BLOCK], dtype=tl.float32).to(ds_ptr.dtype.element_ty),
                     mask=idx < end)
    else:
        t1 = tt - 1
        fs = (b * (T - 1) + t1) * K + k64          # (b, t1, k) frame index into g / ptt / code
        g_roi = tl.load(g_ptr + fs * 2 + 0)
        g_bg = tl.load(g_ptr + fs * 2 + 1)
        s_base = b * s_sb + tt.to(tl.int64) * s_st + k64 * s_sk
        c_base = fs * HW
        for off in range(start, end, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            m = idx < end
            zs = tl.load(s_ptr + s_base + idx, mask=m, other=0.0).to(tl.float32)
            code = tl.load(code_ptr + c_base + idx, mask=m, other=0)
            p_tT = tl.load(ptt_ptr + c_base + idx, mask=m, other=0.0)
            on = code != 0
            g = tl.where(code == 1, g_roi, tl.where(code == 2, g_bg, 0.0))
            gk = g * T2
            x_s = tl.where(on, zs, 0.0) * inv_T
            gb = gk * (_g28_sigmoid(x_s) - p_tT)
            gz = tl.where(on, gb * inv_T, 0.0)
            tl.store(ds_ptr + ds_base + idx, gz.to(ds_ptr.dtype.element_ty), mask=m)


@triton.jit
def _g28_kd_feat_token(hs_ptr, ht_ptr, hs_base, ht_base, toks, tm, dofs, dm, D):
    offs = toks[:, None].to(tl.int64) * D + dofs[None, :]
    m2 = tm[:, None] & dm[None, :]
    hs = tl.load(hs_ptr + hs_base + offs, mask=m2, other=0.0).to(tl.float32)
    ht = tl.load(ht_ptr + ht_base + offs, mask=m2, other=0.0).to(tl.float32)
    ht_fin = tl.sum(((tl.abs(ht) < float("inf")) == 0).to(tl.int32), axis=1) == 0
    ht_safe = tl.where(ht_fin[:, None], ht, 0.0)
    ht_nsq = tl.sum(ht_safe * ht_safe, axis=1)
    ht_nz = tm & ht_fin & (tl.abs(ht_nsq) < float("inf")) & (ht_nsq > 1e-8)
    r_t = libdevice.rsqrt(tl.where(ht_nz, tl.maximum(ht_nsq, 1e-8), 1.0))
    ht_n = tl.where(ht_nz[:, None], ht_safe * r_t[:, None], 0.0)
    hs_fin = tl.sum(((tl.abs(hs) < float("inf")) == 0).to(tl.int32), axis=1) == 0
    hs_ok = ht_nz & hs_fin
    hs_safe = tl.where(hs_ok[:, None], hs, 0.0)
    hs_nsq = tl.sum(hs_safe * hs_safe, axis=1)
    both = hs_ok & (tl.abs(hs_nsq) < float("inf")) & (hs_nsq > 1e-8)
    r_s = libdevice.rsqrt(tl.where(both, tl.maximum(hs_nsq, 1e-8), 1.0))
    hs_n = tl.where(both[:, None], hs_safe * r_s[:, None], 0.0)
    cosv = tl.sum(hs_n * ht_n, axis=1)
    return both, cosv, r_s, hs_n, ht_n, offs, m2


@triton.jit(do_not_specialize=["T1", "NTOK"])
def _g28_kd_feat_fwd_kernel(hs_ptr, ht_ptr, part_ptr, T1, NTOK, CHUNK, D, hs_sb, hs_st, ht_sb, ht_st,
                            BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):
    f = tl.program_id(0)
    c = tl.program_id(1)
    n_ch = tl.num_programs(1)
    t1 = f % T1
    b = (f // T1).to(tl.int64)
    hs_base = b * hs_sb + (t1 + 1).to(tl.int64) * hs_st
    ht_base = b * ht_sb + (t1 + 1).to(tl.int64) * ht_st
    dofs = tl.arange(0, BLOCK_D)
    dm = dofs < D
    a_err = tl.zeros([BLOCK_T], dtype=tl.float64)
    a_n = tl.zeros([BLOCK_T], dtype=tl.int32)
    start = c * CHUNK
    end = tl.minimum(start + CHUNK, NTOK)
    for tok0 in range(start, end, BLOCK_T):
        toks = tok0 + tl.arange(0, BLOCK_T)
        tm = toks < end
        both, cosv, r_s, hs_n, ht_n, offs, m2 = _g28_kd_feat_token(hs_ptr, ht_ptr, hs_base, ht_base, toks, tm,
                                                                   dofs, dm, D)
        a_err += tl.where(both, 1.0 - cosv, 0.0).to(tl.float64)
        a_n += both.to(tl.int32)
    pb = (f.to(tl.int64) * n_ch + c) * 2
    tl.store(part_ptr + pb + 0, tl.sum(a_err, axis=0))
    tl.store(part_ptr + pb + 1, tl.sum(a_n, axis=0).to(tl.float64))


@triton.jit(do_not_specialize=["T", "NTOK"])
def _g28_kd_feat_bwd_kernel(hs_ptr, ht_ptr, g_ptr, dhs_ptr, T, NTOK, CHUNK, D, hs_sb, hs_st, ht_sb, ht_st,
                            BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):
    # grid over ALL (b, t) frames; dhs is contiguous [B, T, NTOK, D]; t == 0 frames are written as zeros.
    f = tl.program_id(0)
    c = tl.program_id(1)
    tt = f % T
    b = (f // T).to(tl.int64)
    d_base = f.to(tl.int64) * NTOK * D
    dofs = tl.arange(0, BLOCK_D)
    dm = dofs < D
    start = c * CHUNK
    end = tl.minimum(start + CHUNK, NTOK)
    if tt == 0:
        for tok0 in range(start, end, BLOCK_T):
            toks = tok0 + tl.arange(0, BLOCK_T)
            offs = toks[:, None].to(tl.int64) * D + dofs[None, :]
            m2 = (toks < end)[:, None] & dm[None, :]
            tl.store(dhs_ptr + d_base + offs, tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32).to(
                dhs_ptr.dtype.element_ty), mask=m2)
    else:
        g = tl.load(g_ptr + b * (T - 1) + (tt - 1))
        hs_base = b * hs_sb + tt.to(tl.int64) * hs_st
        ht_base = b * ht_sb + tt.to(tl.int64) * ht_st
        for tok0 in range(start, end, BLOCK_T):
            toks = tok0 + tl.arange(0, BLOCK_T)
            tm = toks < end
            both, cosv, r_s, hs_n, ht_n, offs, m2 = _g28_kd_feat_token(hs_ptr, ht_ptr, hs_base, ht_base, toks, tm,
                                                                       dofs, dm, D)
            coef = tl.where(both, -g * r_s, 0.0)
            dh = coef[:, None] * (ht_n - cosv[:, None] * hs_n)
            tl.store(dhs_ptr + d_base + offs, dh.to(dhs_ptr.dtype.element_ty), mask=m2)


def _materialize(x: torch.Tensor) -> torch.Tensor:
    """Plain dense storage for raw kernels: ZeroTensor -> real zeros; lazy neg / conj views resolved; stride-0
    (expanded) or misaligned tensors copied. No copy for ordinary production tensors. Under torch.compile tracing
    the operands are fake (functionalization resolves lazy views) and the custom-op bodies re-check real tensors."""
    if torch.compiler.is_compiling():
        return x
    if x._is_zerotensor():
        z = torch.zeros(x.shape, dtype=x.dtype, device=x.device)
        return z + x if x.requires_grad else z            # keep the autograd edge to a grad-requiring ZeroTensor
    if x.is_neg() or x.is_conj():
        x = x.resolve_conj().resolve_neg()
    if any(st == 0 and sz > 1 for st, sz in zip(x.stride(), x.shape)) or (x.numel() > 0 and x.data_ptr() % 16 != 0):
        y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        y.copy_(x)
        return y
    return x


KD_MASK_CFG = {"BLOCK": 512, "CHUNK": 16384, "num_warps": 8}
_KD_FLOAT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_KD_LABEL_DTYPES = (torch.float32, torch.bfloat16, torch.float16, torch.bool, torch.uint8)


def _zero_anchor_value(x: torch.Tensor) -> torch.Tensor:
    """Forward value of `phase6_hygiene.nan_safe_zero_anchor(x)` for ndim >= 1, numel > 0 (exact +-0.0)."""
    return torch.nan_to_num(x[(0,) * x.ndim].float(), nan=0.0, posinf=0.0, neginf=0.0) * 0.0


def _add_zero_anchor_grad(dx: torch.Tensor, x: torch.Tensor, g_anchor: torch.Tensor) -> None:
    """Add the anchor's exact gradient to element 0 of `dx` in place: autograd of `nan_to_num(x0.float()) * 0.0` gives
    `(g * 0.0) * isfinite(x0)` cast to x.dtype (+-0.0, or NaN for a non-finite upstream grad), accumulated in x.dtype --
    instead of the reference's full-size select_backward zeros + full-size grad add."""
    idx = (0,) * x.ndim
    c = ((g_anchor.float() * 0.0) * torch.isfinite(x[idx].float())).to(dx.dtype)
    dx[idx] = dx[idx] + c
KD_FEAT_CFG = {"BLOCK_T": 2, "CHUNK": 64, "num_warps": 8}


def _bt_geo(x: torch.Tensor, t0: int) -> list[int]:
    """(stride_b, stride_t, stride_k, t_offset) of a [B, T, K, H, W] tensor whose (H, W) block is flat."""
    return [int(x.stride(0)), int(x.stride(1)), int(x.stride(2)) if int(x.shape[2]) > 1 else 0, int(t0)]


def _same_cuda(*xs: torch.Tensor | None) -> bool:
    ts = [x for x in xs if x is not None]
    return all(x.device.type == "cuda" and x.device == ts[0].device for x in ts)


def _kd_mask_shapes(s: torch.Tensor, t: torch.Tensor, y: torch.Tensor, ig: torch.Tensor | None, meta: list[int],
                    fp: list[float]) -> tuple[int, int, int, int]:
    """Shape / device / dtype validation (shared by the real and the fake impls): returns (B, T1, K, HW)."""
    if len(meta) != 6 or len(fp) != 5:
        raise ValueError("g28a2 kd_mask: meta must have 6 ints and fp 5 floats")
    if not _same_cuda(s, t, y, ig) or s.dtype not in _KD_FLOAT_DTYPES or t.dtype not in _KD_FLOAT_DTYPES \
            or y.dtype not in _KD_LABEL_DTYPES or (ig is not None and ig.dtype not in _KD_LABEL_DTYPES):
        raise ValueError("g28a2 kd_mask: operands must be same-device CUDA tensors of the supported dtypes")
    if s.ndim != 5:
        raise ValueError("g28a2 kd_mask: student must be [B, T, K, H, W]")
    B, T, K, H, W = (int(v) for v in s.shape)
    T1, HW = T - 1, H * W
    if min(B, T1, K) < 1 or HW < 2 or B * T * K >= 2**31 or HW >= 2**31 \
            or triton.cdiv(HW, int(KD_MASK_CFG["CHUNK"])) > 65535:
        raise ValueError(f"g28a2 kd_mask: unsupported geometry B={B} T={T} K={K} HW={HW}")
    for x, t0, kk in ((t, meta[0], K), (y, meta[1], K)) + (((ig, meta[2], None),) if ig is not None else ()):
        if t0 not in (0, 1) or x.ndim != 5 or int(x.shape[0]) != B or int(x.shape[1]) != T1 + t0 \
                or tuple(int(v) for v in x.shape[-2:]) != (H, W) \
                or int(x.shape[2]) not in ((K,) if kk is not None else (1, K)):
            raise ValueError("g28a2 kd_mask: teacher / target / ignore shape does not match the student")
    return B, T1, K, HW


def _kd_mask_real_operands(s: torch.Tensor, t: torch.Tensor, y: torch.Tensor, ig: torch.Tensor | None,
                           meta: list[int]) -> tuple[Any, ...]:
    """Runtime canonicalisation INSIDE the op body (real tensors, after any functionalisation): plain storage, flat
    (H, W) blocks, contiguous student; the stride geometry is derived here, never baked in at trace time."""
    s_r = _materialize(s)
    s_r = s_r if s_r.is_contiguous() else s_r.contiguous()
    t_r, y_r = _hw_contig(t), _hw_contig(y)
    i_r = _hw_contig(ig) if ig is not None else None
    geo = _bt_geo(s_r, 1) + _bt_geo(t_r, meta[0]) + _bt_geo(y_r, meta[1]) + (
        _bt_geo(i_r, meta[2]) if i_r is not None else [0, 0, 0, 0])
    flags = (bool(meta[3]) and y_r.dtype == torch.uint8, i_r is not None and bool(meta[4]) and i_r.dtype == torch.uint8)
    return s_r, t_r, y_r, i_r, geo, flags


@torch.library.custom_op("g28a2::kd_mask_fwd", mutates_args=(), device_types="cuda")
def _kd_mask_fwd(s: torch.Tensor, t: torch.Tensor, y: torch.Tensor, ig: torch.Tensor | None, meta: list[int],
                 fp: list[float]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> (stats [Fn, 8] f64, kl [Fn, 2] f64, anchor f32, p_tT [Fn, HW*] f32, code [Fn, HW*] u8); HW* = HW when
    meta[5] (backward coefficients requested) else 0."""
    _stat("kd_mask_fwd")
    B, T1, K, HW = _kd_mask_shapes(s, t, y, ig, meta, fp)
    Fn = B * T1 * K
    CH = int(KD_MASK_CFG["CHUNK"])
    n_ch = triton.cdiv(HW, CH)
    hw_b = HW if meta[5] else 0
    with torch.cuda.device(s.device):
        s_r, t_r, y_r, i_r, geo, (yb, ib) = _kd_mask_real_operands(s, t, y, ig, meta)
        part = torch.empty((Fn, n_ch, 10), dtype=torch.float64, device=s.device)
        ptt = torch.empty((Fn, hw_b), dtype=torch.float32, device=s.device)
        code = torch.empty((Fn, hw_b), dtype=torch.uint8, device=s.device)
        _g28_kd_mask_fwd_kernel[(Fn, n_ch)](
            s_r, t_r, y_r, i_r if i_r is not None else y_r, part, ptt, code, T1, K, HW, CH, *geo,
            float(fp[0]), float(fp[1]), float(fp[2]), float(fp[3]), float(fp[4]),
            HAS_IG=i_r is not None, Y_BOOL=yb, IG_BOOL=ib, STORE_BWD=bool(meta[5]), BLOCK=int(KD_MASK_CFG["BLOCK"]),
            num_warps=int(KD_MASK_CFG["num_warps"]), enable_fp_fusion=False)
        tot = part.sum(dim=1)
        cf = torch.contiguous_format       # fresh, contiguous storage per output (no aliasing even when Fn == 1)
        return (tot[:, :8].clone(memory_format=cf), tot[:, 8:].clone(memory_format=cf), _zero_anchor_value(s_r),
                ptt, code)


@_kd_mask_fwd.register_fake
def _(s, t, y, ig, meta, fp):
    B, T1, K, HW = _kd_mask_shapes(s, t, y, ig, meta, fp)
    Fn = B * T1 * K
    hw_b = HW if meta[5] else 0
    return (s.new_empty((Fn, 8), dtype=torch.float64), s.new_empty((Fn, 2), dtype=torch.float64),
            s.new_empty((), dtype=torch.float32), s.new_empty((Fn, hw_b), dtype=torch.float32),
            s.new_empty((Fn, hw_b), dtype=torch.uint8))


def _kd_mask_bwd_shapes(s: torch.Tensor, ptt: torch.Tensor, code: torch.Tensor, g_kl: torch.Tensor,
                        g_anchor: torch.Tensor, fp: list[float]) -> tuple[int, int, int, int]:
    if s.ndim != 5 or len(fp) != 5:
        raise ValueError("g28a2 kd_mask_bwd: student must be [B, T, K, H, W] and fp 5 floats")
    if not _same_cuda(s, ptt, code, g_kl, g_anchor) or s.dtype not in _KD_FLOAT_DTYPES \
            or not g_kl.is_floating_point() or not g_anchor.is_floating_point():
        raise ValueError("g28a2 kd_mask_bwd: operands must be same-device CUDA tensors of the supported dtypes")
    B, T, K, H, W = (int(v) for v in s.shape)
    Fn, HW = B * (T - 1) * K, H * W
    if min(B, T - 1, K) < 1 or HW < 2 or B * T * K >= 2**31 or triton.cdiv(HW, int(KD_MASK_CFG["CHUNK"])) > 65535:
        raise ValueError("g28a2 kd_mask_bwd: unsupported geometry")
    if tuple(ptt.shape) != (Fn, HW) or tuple(code.shape) != (Fn, HW) or ptt.dtype != torch.float32 \
            or code.dtype != torch.uint8 or tuple(g_kl.shape) != (Fn, 2) or g_anchor.numel() != 1:
        raise ValueError("g28a2 kd_mask_bwd: coefficient / upstream grad shapes do not match the student")
    return B, T, K, HW


@torch.library.custom_op("g28a2::kd_mask_bwd", mutates_args=(), device_types="cuda")
def _kd_mask_bwd(s: torch.Tensor, ptt: torch.Tensor, code: torch.Tensor, g_kl: torch.Tensor, g_anchor: torch.Tensor,
                 fp: list[float]) -> torch.Tensor:
    _stat("kd_mask_bwd")
    B, T, K, HW = _kd_mask_bwd_shapes(s, ptt, code, g_kl, g_anchor, fp)
    CH = int(KD_MASK_CFG["CHUNK"])
    n_ch = triton.cdiv(HW, CH)
    with torch.cuda.device(s.device):
        s_r = _materialize(s)
        s_r = s_r if s_r.is_contiguous() else s_r.contiguous()
        ptt_r = _materialize(ptt).contiguous()
        code_r = _materialize(code).contiguous()
        ds = torch.empty(s.shape, dtype=s.dtype, device=s.device)
        gk = _materialize(g_kl).to(torch.float32).contiguous()
        sk = int(s_r.stride(2)) if K > 1 else 0
        _g28_kd_mask_bwd_kernel[(B * T * K, n_ch)](
            s_r, ptt_r, code_r, gk, ds, T, K, HW, CH, int(s_r.stride(0)), int(s_r.stride(1)), sk,
            float(fp[0]), float(fp[1]), BLOCK=int(KD_MASK_CFG["BLOCK"]), num_warps=int(KD_MASK_CFG["num_warps"]),
            enable_fp_fusion=False)
        _add_zero_anchor_grad(ds, s_r, _materialize(g_anchor))
    return ds


@_kd_mask_bwd.register_fake
def _(s, ptt, code, g_kl, g_anchor, fp):
    _kd_mask_bwd_shapes(s, ptt, code, g_kl, g_anchor, fp)
    return torch.empty(s.shape, dtype=s.dtype, device=s.device)


def _kd_mask_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    s, t, y, ig, meta, fp = inputs
    ctx.mark_non_differentiable(output[0], output[3], output[4])
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(s, output[3], output[4])          # student + forward coefficients (no teacher-side tensor)
    ctx.fp = list(fp)
    ctx.has_coef = bool(meta[5])


def _kd_mask_backward(ctx: Any, g_stats: Any, g_kl: Any, g_anchor: Any, g_ptt: Any, g_code: Any) -> tuple[Any, ...]:
    s, ptt, code = ctx.saved_tensors
    if (g_kl is None and g_anchor is None) or not ctx.needs_input_grad[0]:
        return None, None, None, None, None, None
    if not ctx.has_coef:
        raise RuntimeError("g28a2 kd_mask_fwd ran without backward coefficients (meta[5] == 0) but a gradient is "
                           "required")
    Fn = int(s.shape[0]) * (int(s.shape[1]) - 1) * int(s.shape[2])
    g_kl = g_kl if g_kl is not None else s.new_zeros((Fn, 2), dtype=torch.float64)
    g_anchor = g_anchor if g_anchor is not None else s.new_zeros((), dtype=torch.float32)
    ds = torch.ops.g28a2.kd_mask_bwd(s, ptt, code, g_kl, g_anchor, ctx.fp)
    return ds, None, None, None, None, None


torch.library.register_autograd("g28a2::kd_mask_fwd", _kd_mask_backward, setup_context=_kd_mask_setup)


def _kd_feat_shapes(hs: torch.Tensor, ht: torch.Tensor) -> tuple[int, int, int, int]:
    if hs.ndim != 5 or tuple(hs.shape) != tuple(ht.shape):
        raise ValueError("g28a2 kd_feat: features must be matching [B, T, Hp, Wp, D]")
    if not _same_cuda(hs, ht) or hs.dtype not in _KD_FLOAT_DTYPES or ht.dtype not in _KD_FLOAT_DTYPES:
        raise ValueError("g28a2 kd_feat: features must be same-device CUDA fp32/bf16/fp16")
    B, T, Hp, Wp, D = (int(v) for v in hs.shape)
    NTOK = Hp * Wp
    if min(B, T - 1, NTOK) < 1 or D % 16 != 0 or D <= 0 or D > 4096 or B * T >= 2**31 \
            or triton.cdiv(NTOK, int(KD_FEAT_CFG["CHUNK"])) > 65535:
        raise ValueError(f"g28a2 kd_feat: unsupported geometry {tuple(hs.shape)}")
    return B, T - 1, NTOK, D


def _kd_feat_real_operands(hs: torch.Tensor, ht: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    hs_r = _materialize(hs)
    hs_r = hs_r if hs_r.is_contiguous() else hs_r.contiguous()
    ht_r = _materialize(ht)
    Hp, Wp, D = int(ht_r.shape[2]), int(ht_r.shape[3]), int(ht_r.shape[4])
    if ht_r.stride(4) != 1 or (Wp > 1 and ht_r.stride(3) != D) or (Hp > 1 and ht_r.stride(2) != Wp * D):
        ht_r = ht_r.contiguous()
    return hs_r, ht_r, [int(hs_r.stride(0)), int(hs_r.stride(1)), int(ht_r.stride(0)), int(ht_r.stride(1))]


@torch.library.custom_op("g28a2::kd_feat_fwd", mutates_args=(), device_types="cuda")
def _kd_feat_fwd(hs: torch.Tensor, ht: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _stat("kd_feat_fwd")
    B, T1, NTOK, D = _kd_feat_shapes(hs, ht)
    Fn = B * T1
    CH = int(KD_FEAT_CFG["CHUNK"])
    n_ch = triton.cdiv(NTOK, CH)
    with torch.cuda.device(hs.device):
        hs_r, ht_r, st = _kd_feat_real_operands(hs, ht)
        part = torch.empty((Fn, n_ch, 2), dtype=torch.float64, device=hs.device)
        _g28_kd_feat_fwd_kernel[(Fn, n_ch)](
            hs_r, ht_r, part, T1, NTOK, CH, D, *st,
            BLOCK_T=int(KD_FEAT_CFG["BLOCK_T"]), BLOCK_D=triton.next_power_of_2(D),
            num_warps=int(KD_FEAT_CFG["num_warps"]), enable_fp_fusion=False)
        tot = part.sum(dim=1)
        cf = torch.contiguous_format
        return tot[:, 0].clone(memory_format=cf), tot[:, 1].clone(memory_format=cf), _zero_anchor_value(hs_r)


@_kd_feat_fwd.register_fake
def _(hs, ht):
    B, T1, NTOK, D = _kd_feat_shapes(hs, ht)
    Fn = B * T1
    return (hs.new_empty((Fn,), dtype=torch.float64), hs.new_empty((Fn,), dtype=torch.float64),
            hs.new_empty((), dtype=torch.float32))


@torch.library.custom_op("g28a2::kd_feat_bwd", mutates_args=(), device_types="cuda")
def _kd_feat_bwd(hs: torch.Tensor, ht: torch.Tensor, g: torch.Tensor, g_anchor: torch.Tensor) -> torch.Tensor:
    _stat("kd_feat_bwd")
    B, T1, NTOK, D = _kd_feat_shapes(hs, ht)
    T = T1 + 1
    if tuple(g.shape) != (B * T1,) or g_anchor.numel() != 1 or not _same_cuda(hs, g, g_anchor) \
            or not g.is_floating_point() or not g_anchor.is_floating_point():
        raise ValueError("g28a2 kd_feat_bwd: bad upstream grads")
    CH = int(KD_FEAT_CFG["CHUNK"])
    n_ch = triton.cdiv(NTOK, CH)
    with torch.cuda.device(hs.device):
        hs_r, ht_r, st = _kd_feat_real_operands(hs, ht)
        dhs = torch.empty(hs.shape, dtype=hs.dtype, device=hs.device)
        _g28_kd_feat_bwd_kernel[(B * T, n_ch)](
            hs_r, ht_r, _materialize(g).to(torch.float32).contiguous(), dhs, T, NTOK, CH, D, *st,
            BLOCK_T=int(KD_FEAT_CFG["BLOCK_T"]), BLOCK_D=triton.next_power_of_2(D),
            num_warps=int(KD_FEAT_CFG["num_warps"]), enable_fp_fusion=False)
        _add_zero_anchor_grad(dhs, hs_r, _materialize(g_anchor))
    return dhs


@_kd_feat_bwd.register_fake
def _(hs, ht, g, g_anchor):
    _kd_feat_shapes(hs, ht)
    return torch.empty(hs.shape, dtype=hs.dtype, device=hs.device)


def _kd_feat_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    hs, ht = inputs
    ctx.mark_non_differentiable(output[1])
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(hs, ht)


def _kd_feat_backward(ctx: Any, g_err: Any, g_n: Any, g_anchor: Any) -> tuple[Any, ...]:
    hs, ht = ctx.saved_tensors
    if (g_err is None and g_anchor is None) or not ctx.needs_input_grad[0]:
        return None, None
    Fn = int(hs.shape[0]) * (int(hs.shape[1]) - 1)
    g_err = g_err if g_err is not None else hs.new_zeros((Fn,), dtype=torch.float64)
    g_anchor = g_anchor if g_anchor is not None else hs.new_zeros((), dtype=torch.float32)
    return torch.ops.g28a2.kd_feat_bwd(hs, ht, g_err, g_anchor), None


torch.library.register_autograd("g28a2::kd_feat_fwd", _kd_feat_backward, setup_context=_kd_feat_setup)


def _hw_contig(x: torch.Tensor) -> torch.Tensor:
    """[B, T, K, H, W] operand with plain storage (ZeroTensor / neg / conj / stride-0 resolved) whose (H, W) block is
    contiguous (copy only if needed)."""
    x = _materialize(x)
    if _hw_flat(x):
        return x
    return x.contiguous()


def _hw_flat(x: torch.Tensor) -> bool:
    """True iff element (h, w) of the trailing (H, W) block sits at offset h * W + w."""
    H, W = int(x.shape[-2]), int(x.shape[-1])
    return (W == 1 or x.stride(-1) == 1) and (H == 1 or x.stride(-2) == W)


def _saveable(x: torch.Tensor | None, need: bool) -> torch.Tensor | None:
    """Inference-mode tensors cannot be saved for backward: clone them (outside inference mode) when autograd will
    record the op (the reference only reads them under no_grad, so it accepts inference teachers / GT)."""
    if x is None or not need:
        return x
    if torch.compiler.is_compiling():                 # is_inference() is not traceable: an explicit traced clone
        return x.clone()                              # gives the custom op an ordinary (saveable) tensor
    if not x.is_inference():
        return x
    with torch.inference_mode(False):
        return x.clone()


def _kd_fast_eligible(s5: torch.Tensor, t5: torch.Tensor, y5: torch.Tensor, ig: torch.Tensor | None,
                      student_feat: torch.Tensor | None, teacher_feat: torch.Tensor | None, use_feat: bool) -> bool:
    if not (s5.is_cuda and t5.is_cuda and y5.is_cuda) or s5.ndim != 5 or t5.ndim != 5 or y5.ndim != 5:
        return False
    if torch.cuda.get_device_capability(s5.device) != AUDITED_CC:
        return False
    if t5.device != s5.device or y5.device != s5.device:
        return False
    if s5.dtype not in _KD_FLOAT_DTYPES or t5.dtype not in _KD_FLOAT_DTYPES or y5.dtype not in _KD_LABEL_DTYPES:
        return False
    B, T, K, H, W = (int(v) for v in s5.shape)
    if min(B, T, K, H, W) <= 0 or H * W < 2 or H * W >= 2**31 or B * T * K >= 2**31 \
            or triton.cdiv(H * W, int(KD_MASK_CFG["CHUNK"])) > 65535:
        return False                  # HW == 1 (1x1 masks) stays on the reference (avoids the HW==1 specialisation)
    if tuple(t5.shape[:3]) != (B, T, K) or tuple(y5.shape[:3]) != (B, T, K):
        return False
    if ig is not None:
        if not ig.is_cuda or ig.device != s5.device or ig.ndim != 5 or int(ig.shape[0]) != B or int(ig.shape[1]) != T \
                or int(ig.shape[2]) not in (1, K) or ig.dtype not in _KD_LABEL_DTYPES:
            return False
    if use_feat:
        hs, ht = student_feat, teacher_feat
        if hs is None or ht is None or tuple(hs.shape) != tuple(ht.shape) or hs.ndim != 5:
            return False
        if not hs.is_cuda or not ht.is_cuda or hs.device != s5.device or ht.device != s5.device:
            return False
        if hs.dtype not in _KD_FLOAT_DTYPES or ht.dtype not in _KD_FLOAT_DTYPES:
            return False
        D = int(hs.shape[-1])
        if int(hs.shape[0]) != B or int(hs.shape[1]) != T or D <= 0 or D % 16 != 0 or D > 4096 or hs.numel() == 0:
            return False                       # D % 16 == 0, D <= 4096: the PTX-audited (0-spill) feat specialisations
        if triton.cdiv(int(hs.shape[2]) * int(hs.shape[3]), int(KD_FEAT_CFG["CHUNK"])) > 65535:   # grid axis 1
            return False
    return True


def _uint8_view(x: torch.Tensor) -> torch.Tensor:
    return x.view(torch.uint8) if x.dtype == torch.bool else x


def make_g28_compute_self_kd_loss(orig: Any, skd: Any = None) -> Any:
    """Build the drop-in for `orig` (the live `second_opt.vos.self_kd.compute_self_kd_loss`). The reference helpers are
    taken from the `second_opt.vos.self_kd` module itself (or `skd`), never from `orig.__module__`."""
    import importlib

    skd = skd if skd is not None else importlib.import_module("second_opt.vos.self_kd")
    nan_safe_zero_anchor = skd.nan_safe_zero_anchor
    unknown_void_to_flags = skd.unknown_void_to_flags
    _bt_valid_bool = skd._bt_valid_bool
    dist = skd.dist

    def g28_compute_self_kd_loss(student_mask_logits: torch.Tensor, teacher_mask_logits: torch.Tensor,
                                 target_masks: torch.Tensor, *, cfg: Any,
                                 student_occ_logits: torch.Tensor | None = None,
                                 teacher_occ_logits: torch.Tensor | None = None,
                                 student_feat: torch.Tensor | None = None, teacher_feat: torch.Tensor | None = None,
                                 valid_frame_mask: torch.Tensor | None = None,
                                 supervise_frame_mask: torch.Tensor | None = None,
                                 ignore_pixel_mask: torch.Tensor | None = None, unknown_void_frames: Any = None,
                                 sample_weights: torch.Tensor | None = None, valid_objects: torch.Tensor | None = None,
                                 sync_ddp_denoms: bool = True, world_size: int | None = None,
                                 den_global: torch.Tensor | None = None,
                                 den_floor: float = 1e-6) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        kw = dict(cfg=cfg, student_occ_logits=student_occ_logits, teacher_occ_logits=teacher_occ_logits,
                  student_feat=student_feat, teacher_feat=teacher_feat, valid_frame_mask=valid_frame_mask,
                  supervise_frame_mask=supervise_frame_mask, ignore_pixel_mask=ignore_pixel_mask,
                  unknown_void_frames=unknown_void_frames, sample_weights=sample_weights, valid_objects=valid_objects,
                  sync_ddp_denoms=sync_ddp_denoms, world_size=world_size, den_global=den_global, den_floor=den_floor)
        def _fallback() -> Any:
            _stat("kd_fallback")
            return orig(student_mask_logits, teacher_mask_logits, target_masks, **kw)

        tensors = (student_mask_logits, teacher_mask_logits, target_masks)
        if not all(isinstance(x, torch.Tensor) and x.ndim in (4, 5) for x in tensors):
            return _fallback()
        s_mask_5d = student_mask_logits.unsqueeze(2) if student_mask_logits.ndim == 4 else student_mask_logits
        if int(s_mask_5d.shape[1]) <= 1 or float(cfg.mask_weight) <= 0.0:      # T <= 1 / no mask term: reference
            return _fallback()
        t_mask_5d = teacher_mask_logits.detach()
        t_mask_5d = t_mask_5d.unsqueeze(2) if t_mask_5d.ndim == 4 else t_mask_5d
        y_5d = (target_masks.unsqueeze(2) if target_masks.ndim == 4 else target_masks).detach()
        ig5 = None
        if ignore_pixel_mask is not None:
            if not isinstance(ignore_pixel_mask, torch.Tensor) or ignore_pixel_mask.ndim not in (4, 5):
                return _fallback()
            ig5 = (ignore_pixel_mask if ignore_pixel_mask.ndim == 5 else ignore_pixel_mask.unsqueeze(2)).detach()
        use_feat = bool(cfg.feat_weight > 0.0 and student_feat is not None and teacher_feat is not None)
        import math as _math

        if not (_math.isfinite(float(cfg.temp)) and float(cfg.temp) != 0.0
                and _math.isfinite(float(cfg.temp) * float(cfg.temp))):
            return _fallback()
        if not _kd_fast_eligible(s_mask_5d, t_mask_5d, y_5d, ig5, student_feat, teacher_feat, use_feat):
            return _fallback()
        _stat("kd_fast")
        return _g28_self_kd_body(s_mask_5d, t_mask_5d, y_5d, ig5, use_feat, cfg=cfg, **{
            k: v for k, v in kw.items() if k not in ("cfg", "ignore_pixel_mask")},
            _helpers=(nan_safe_zero_anchor, unknown_void_to_flags, _bt_valid_bool, dist))

    g28_compute_self_kd_loss._g28a2_orig = orig  # type: ignore[attr-defined]
    return g28_compute_self_kd_loss


def _g28_self_kd_body(s_mask_5d: torch.Tensor, t_mask_5d: torch.Tensor, y_5d: torch.Tensor,
                      ig5: torch.Tensor | None, use_feat: bool, *, cfg: Any, student_occ_logits: Any,
                      teacher_occ_logits: Any, student_feat: Any, teacher_feat: Any, valid_frame_mask: Any,
                      supervise_frame_mask: Any, unknown_void_frames: Any, sample_weights: Any, valid_objects: Any,
                      sync_ddp_denoms: bool, world_size: Any, den_global: Any, den_floor: float,
                      _helpers: tuple[Any, ...]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    nan_safe_zero_anchor, unknown_void_to_flags, _bt_valid_bool, dist = _helpers
    dev = s_mask_5d.device
    B, T, K, H, W = (int(x) for x in s_mask_5d.shape)
    T1 = T - 1
    with torch.autocast(device_type=dev.type, enabled=False):
        zero_f64 = torch.zeros((), device=dev, dtype=torch.float64)

        # ---- operands: only resized teacher / GT / ignore are materialised here (exactly as the reference); layout
        # canonicalisation + stride geometry happen inside the custom ops on the real tensors ----
        need_save = torch.is_grad_enabled() and (s_mask_5d.requires_grad or (
            use_feat and student_feat.requires_grad))
        t_sub_raw = t_mask_5d[:, 1:]
        if tuple(t_sub_raw.shape[-2:]) != (H, W):
            t_k = F.interpolate(t_sub_raw.float().reshape(B * T1 * K, 1, t_sub_raw.shape[-2], t_sub_raw.shape[-1]),
                                size=(H, W), mode="bilinear", align_corners=False).reshape(B, T1, K, H, W)
            t_t0 = 0
        else:
            t_k, t_t0 = t_mask_5d, 1
        y_bool = y_5d.dtype == torch.bool
        ig_bool = ig5 is not None and ig5.dtype == torch.bool
        y_sub = y_5d[:, 1:]
        if tuple(y_sub.shape[-2:]) != (H, W):
            y_k = F.interpolate(y_sub.float().reshape(B * T1 * K, 1, y_sub.shape[-2], y_sub.shape[-1]),
                                size=(H, W), mode="nearest").reshape(B, T1, K, H, W)
            y_t0 = 0
        else:
            y_k, y_t0 = _uint8_view(y_5d), 1
        i_k, i_t0 = None, 0
        if ig5 is not None:
            ig_sub = ig5[:, 1:]
            if tuple(ig_sub.shape[-2:]) != (H, W):
                ig_c = int(ig_sub.shape[2])
                i_k = F.interpolate(_uint8_view(ig_sub).float().reshape(B * T1 * ig_c, 1, ig_sub.shape[-2],
                                                                        ig_sub.shape[-1]),
                                    size=(H, W), mode="nearest").reshape(B, T1, ig_c, H, W)
            else:
                i_k, i_t0 = _uint8_view(ig5), 1
        meta = [t_t0, y_t0, i_t0, int(y_bool and y_k.dtype == torch.uint8),
                int(ig_bool and i_k is not None and i_k.dtype == torch.uint8),
                int(torch.is_grad_enabled() and s_mask_5d.requires_grad)]
        T_m = float(cfg.temp)
        inv_T_m = 1.0 / T_m
        fp = [inv_T_m, T_m * T_m, float(cfg.pix_agree_min), float(cfg.roi_unc_lo), float(cfg.roi_unc_hi)]
        stats, kl, anchor_s, _ptt, _code = torch.ops.g28a2.kd_mask_fwd(s_mask_5d, t_k, y_k, i_k, meta, fp)
        feat_ops = None
        if use_feat:
            ht_in = teacher_feat.detach()
            if need_save:                 # independent storage: a caller reusing its teacher buffer in place after
                with torch.inference_mode(False):     # the forward (static-buffer / CUDA-graph teachers) cannot
                    ht_in = ht_in.clone()             # invalidate the saved tensor (the reference normalises a copy)
            feat_ops = torch.ops.g28a2.kd_feat_fwd(student_feat, ht_in)
        # anchor: same values, same FP64 summation order as the reference (mask, occ, feat)
        anchor = anchor_s.to(torch.float64)
        if student_occ_logits is not None and cfg.occ_weight > 0.0:
            anchor = anchor + nan_safe_zero_anchor(student_occ_logits).to(torch.float64)
        if student_feat is not None and cfg.feat_weight > 0.0:
            a_f = feat_ops[2] if feat_ops is not None else nan_safe_zero_anchor(student_feat)
            anchor = anchor + a_f.to(torch.float64)
        st = stats.view(B, T1, K, 8)
        inter, union, n_pix_ok_t, n_fg = st[..., 0], st[..., 1], st[..., 2], st[..., 3]
        n_ypos, n_pok, n_roi_u, n_bg_u = st[..., 4], st[..., 5], st[..., 6], st[..., 7]
        klv = kl.view(B, T1, K, 2)
        kl_roi_u, kl_bg_u = klv[..., 0], klv[..., 1]

        with torch.no_grad():
            gt_vis = n_ypos > 0.0
            all_pix_ok = n_pok == float(H * W)
            not_void_unknown = gt_vis | all_pix_ok

            vf_ok = _bt_valid_bool(valid_frame_mask, (B, T), dev)[:, 1:]
            sf_ok = _bt_valid_bool(supervise_frame_mask, (B, T), dev)[:, 1:]
            frame_ok = (vf_ok & sf_ok).unsqueeze(-1).expand(B, T1, K)
            uv_flags = unknown_void_to_flags(unknown_void_frames, B, T, dev)
            if uv_flags is not None:
                uv_f = uv_flags.to(device=dev, dtype=torch.float32).reshape(B, T)[:, 1:]
                uv_bad = (~torch.isfinite(uv_f)) | (uv_f > 0.5)
                frame_ok = frame_ok & (~uv_bad).unsqueeze(-1)
            if valid_objects is not None:
                vo_ok = _bt_valid_bool(valid_objects, (B, K), dev).unsqueeze(1)
                frame_ok = frame_ok & vo_ok
            if sample_weights is not None:
                sw_in = sample_weights.to(device=dev, dtype=torch.float64)
                sw_clean = torch.where(torch.isfinite(sw_in) & (sw_in > 0.0), sw_in, torch.zeros_like(sw_in))
                sw_btk = (sw_clean.reshape(B, 1, 1).expand(B, T1, K) if sw_clean.numel() == B
                          else sw_clean.reshape(B, 1, K).expand(B, T1, K))
            else:
                sw_btk = torch.ones((B, T1, K), device=dev, dtype=torch.float64)
            frame_ok = frame_ok & (sw_btk > 0.0)

            iou_t = (inter / union.clamp_min(1e-6)).float()
            t_fg_area_frac = (n_fg / n_pix_ok_t.clamp_min(1.0)).float()

            has_occ = (student_occ_logits is not None) and (teacher_occ_logits is not None)
            if teacher_occ_logits is not None:
                t_occ_sub = teacher_occ_logits.detach().float().reshape(B, T, K)[:, 1:]
                t_occ_fin = torch.isfinite(t_occ_sub)
                t_occ_safe = torch.where(t_occ_fin, t_occ_sub, torch.zeros_like(t_occ_sub))
                p_occ_t1 = torch.sigmoid(t_occ_safe)
                occ_t_agrees_vis = t_occ_fin & (p_occ_t1 >= float(cfg.occ_vis_min))
                occ_t_agrees_abs = (t_occ_fin & (n_pix_ok_t > 0.0) & (p_occ_t1 <= float(cfg.occ_abs_max))
                                    & (t_fg_area_frac < float(cfg.abs_fg_area_max)))
            else:
                t_occ_safe = None
                occ_t_agrees_vis = torch.ones((B, T1, K), dtype=torch.bool, device=dev)
                occ_t_agrees_abs = torch.zeros((B, T1, K), dtype=torch.bool, device=dev)

            iou_span = float(cfg.iou_ramp_hi) - float(cfg.iou_ramp_lo)
            iou_ramp = ((iou_t - float(cfg.iou_ramp_lo)) / iou_span).clamp(0.0, 1.0)
            vis_gate_mask = frame_ok & gt_vis & occ_t_agrees_vis & (iou_ramp > 0.0)
            w_vis_frame = torch.where(vis_gate_mask, iou_ramp.to(torch.float64) * sw_btk,
                                      torch.zeros((B, T1, K), device=dev, dtype=torch.float64))
            occ_eligible = frame_ok & not_void_unknown
            occ_vis_pass = occ_eligible & gt_vis & occ_t_agrees_vis
            occ_abs_pass = occ_eligible & (~gt_vis) & occ_t_agrees_abs
            occ_gate_mask = occ_vis_pass | occ_abs_pass
            w_occ_frame = torch.where(occ_gate_mask, sw_btk, torch.zeros((B, T1, K), device=dev, dtype=torch.float64))
            vis_elig_cnt = (frame_ok & gt_vis).to(torch.float32).sum()
            mask_gate_frac = vis_gate_mask.to(torch.float32).sum() / vis_elig_cnt.clamp_min(1.0)
            occ_elig_cnt = occ_eligible.to(torch.float32).sum()
            occ_gate_frac = occ_gate_mask.to(torch.float32).sum() / occ_elig_cnt.clamp_min(1.0)

        # ---- Term 1: mask KL (frame gate applied to the ungated per-frame kernel sums) ----
        zf = torch.zeros_like(n_roi_u)
        n_roi = torch.where(vis_gate_mask, n_roi_u, zf)
        n_bg = torch.where(vis_gate_mask, n_bg_u, zf)
        n_tot = n_roi + n_bg
        has_roi = n_roi > 0.0
        has_bg = n_bg > 0.0
        has_any_pix = n_tot > 0.0
        kl_roi_sum = torch.where(vis_gate_mask, kl_roi_u, torch.zeros_like(kl_roi_u))
        kl_bg_sum = torch.where(vis_gate_mask, kl_bg_u, torch.zeros_like(kl_bg_u))
        if cfg.band_balance:
            kl_roi = kl_roi_sum / n_roi.clamp_min(1.0)
            kl_bg = kl_bg_sum / n_bg.clamp_min(1.0)
            kl_frame = torch.where(has_roi & has_bg, 0.5 * (kl_roi + kl_bg),
                                   torch.where(has_roi, kl_roi, torch.where(has_bg, kl_bg, torch.zeros_like(kl_roi))))
        else:
            kl_frame = (kl_roi_sum + kl_bg_sum) / n_tot.clamp_min(1.0)
        w_mask_eff = torch.where(has_any_pix, w_vis_frame, torch.zeros_like(w_vis_frame))
        mask_num = (kl_frame * w_mask_eff).sum()
        mask_den = w_mask_eff.sum()

        # ---- Term 2: occ KL (tiny [B, T-1, K]; the reference's own torch ops) ----
        occ_num = zero_f64
        occ_den = zero_f64
        if cfg.occ_weight > 0.0 and has_occ and t_occ_safe is not None:
            T_o = float(cfg.occ_temp)
            inv_T_o = 1.0 / T_o
            with torch.no_grad():
                z_to_T = t_occ_safe * inv_T_o
                p_to_T = torch.sigmoid(z_to_T)
                h_to = F.binary_cross_entropy_with_logits(z_to_T, p_to_T, reduction="none")
            z_so_all = student_occ_logits.float().reshape(B, T, K)[:, 1:]
            occ_term_gate = occ_gate_mask & torch.isfinite(z_so_all.detach())
            z_so_safe = torch.where(occ_term_gate, z_so_all, torch.zeros_like(z_so_all))
            bce_so = F.binary_cross_entropy_with_logits(z_so_safe * inv_T_o, p_to_T, reduction="none")
            kl_occ = (T_o * T_o) * (bce_so - h_to)
            w_occ_eff = torch.where(occ_term_gate, w_occ_frame, torch.zeros_like(w_occ_frame))
            occ_num = (torch.where(occ_term_gate, kl_occ.to(torch.float64), torch.zeros_like(w_occ_frame))
                       * w_occ_eff).sum()
            occ_den = w_occ_eff.sum()

        # ---- Term 3: feature cosine KD (one token pass; frame gate w_feat_bt > 0 applied to the sums) ----
        feat_num = zero_f64
        feat_den = zero_f64
        if use_feat:
            assert feat_ops is not None
            w_feat_bt = w_vis_frame.mean(dim=-1)
            err_u, ntok_u = feat_ops[0], feat_ops[1]
            gate = (w_feat_bt > 0.0).reshape(B * T1)
            n_tok = torch.where(gate, ntok_u, torch.zeros_like(ntok_u)).view(B, T1)
            err_sum = torch.where(gate, err_u, torch.zeros_like(err_u)).view(B, T1)
            has_tok = n_tok > 0.0
            w_feat_eff = torch.where(has_tok, w_feat_bt, torch.zeros_like(w_feat_bt))
            feat_frame = err_sum / n_tok.clamp_min(1.0)
            feat_num = (feat_frame * w_feat_eff).sum()
            feat_den = w_feat_eff.sum()

        # ---- single unconditional batched DDP denominator sync (reference semantics) ----
        local_dens = torch.stack([mask_den.detach(), occ_den.detach(), feat_den.detach()])
        if den_global is not None:
            global_dens = den_global.to(device=dev, dtype=torch.float64).detach().reshape(3)
            ws = int(world_size or 1)
        elif world_size is not None:
            if int(world_size) != 1:
                raise ValueError("compute_self_kd_loss: world_size > 1 requires den_global (or initialized dist "
                                 "process group)")
            global_dens, ws = local_dens, 1
        elif (sync_ddp_denoms and torch.is_grad_enabled() and dist.is_available() and dist.is_initialized()
              and dist.get_world_size() > 1):
            ws = dist.get_world_size()
            global_dens = local_dens.clone()
            dist.all_reduce(global_dens)
        else:
            global_dens, ws = local_dens, 1

        floor_f = float(den_floor)
        ws_f = float(ws)

        def _norm_term(num_t: torch.Tensor, g_den: torch.Tensor) -> torch.Tensor:
            eff_den = g_den.clamp_min(floor_f) / ws_f
            return torch.where(g_den > 0.0, num_t / eff_den, anchor)

        loss_mask = _norm_term(mask_num, global_dens[0])
        loss_occ = _norm_term(occ_num, global_dens[1]) if (cfg.occ_weight > 0.0 and has_occ) else anchor
        loss_feat = _norm_term(feat_num, global_dens[2]) if use_feat else anchor
        total_f64 = (float(cfg.mask_weight) * loss_mask + float(cfg.occ_weight) * loss_occ
                     + float(cfg.feat_weight) * loss_feat + anchor)
        total_f32 = total_f64.to(dtype=torch.float32)
        metrics = {
            "kd_total": total_f32.detach(),
            "kd_mask": loss_mask.detach().to(torch.float32),
            "kd_occ": loss_occ.detach().to(torch.float32),
            "kd_feat": loss_feat.detach().to(torch.float32),
            "kd_mask_gate_frac": mask_gate_frac.detach(),
            "kd_occ_gate_frac": occ_gate_frac.detach(),
            "kd_denoms": global_dens.detach(),
        }
        return total_f32, metrics


# ---------------------------------------------------------------------------------------------------------------------
# Part B lifecycle: process-wide, refcounted, buried-safe swap of `second_opt.vos.self_kd.compute_self_kd_loss`
# ---------------------------------------------------------------------------------------------------------------------


class _KDShim:
    """Callable stand-in for the upstream function: active -> the G28 drop-in (which itself falls back to `orig` for
    ineligible calls), inactive -> `orig` (pass-through, e.g. while buried under a later wrapper)."""

    def __init__(self, orig: Any, skd: Any = None) -> None:
        self.orig = orig
        self.new = make_g28_compute_self_kd_loss(orig, skd)
        self.active = True
        self.__wrapped__ = orig
        self.__name__ = getattr(orig, "__name__", "compute_self_kd_loss")
        self.__qualname__ = getattr(orig, "__qualname__", self.__name__)
        self.__module__ = getattr(orig, "__module__", __name__)
        self.__doc__ = getattr(orig, "__doc__", None)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.active:
            return self.new(*args, **kwargs)
        return self.orig(*args, **kwargs)

    def __copy__(self) -> "_KDShim":
        return self

    def __deepcopy__(self, memo: dict) -> "_KDShim":
        return self


_KLOCK = threading.RLock()
_KSTATE: dict[str, Any] = {"refs": 0, "shim": None, "buried": None, "epoch": 0, "live_tokens": set(), "module": None}


def _self_kd_module() -> Any:
    import importlib

    return importlib.import_module("second_opt.vos.self_kd")


def _kd_acquire() -> dict[str, Any]:
    if _KSTATE["refs"] > 0:
        mod0 = _KSTATE["module"]
        if mod0 is None or getattr(mod0, "compute_self_kd_loss", None) is not _KSTATE["shim"]:
            return {"refs": _KSTATE["refs"], "epoch": _KSTATE["epoch"],
                    "skipped": "a foreign wrapper sits above the live G28-A2 shim"}
        _KSTATE["refs"] += 1
        return _kd_report()
    mod = _self_kd_module()
    cur = getattr(mod, "compute_self_kd_loss")
    shim = _KSTATE["shim"]
    pristine = (getattr(cur, "__qualname__", None) == "compute_self_kd_loss" and not isinstance(cur, _KDShim)
                and _is_original_function(cur, mod.__name__, "compute_self_kd_loss"))
    if shim is not None and _KSTATE["module"] is mod and cur is shim:
        pass                                          # our shim on top
    elif shim is not None and _KSTATE["module"] is mod and cur is shim.orig:
        setattr(mod, "compute_self_kd_loss", shim)
    elif isinstance(cur, _KDShim):
        shim = cur
    elif pristine:
        shim = _KDShim(cur, mod)
        setattr(mod, "compute_self_kd_loss", shim)
    else:                                             # foreign wrapper: never hijack it (whitelist = upstream only)
        return {"refs": _KSTATE["refs"], "epoch": _KSTATE["epoch"], "skipped": f"foreign compute_self_kd_loss {cur!r}"}
    shim.active = True
    _KSTATE.update(shim=shim, buried=None, module=mod, refs=1)
    return _kd_report()


def _kd_report() -> dict[str, Any]:
    return {"refs": _KSTATE["refs"], "epoch": _KSTATE["epoch"], "module": getattr(_KSTATE["module"], "__file__", None),
            "mask_cfg": dict(KD_MASK_CFG), "feat_cfg": dict(KD_FEAT_CFG)}


def _kd_release() -> dict[str, Any]:
    if _KSTATE["refs"] == 0:
        return {"refs": 0, "restored": 0, "buried": 0}
    if _KSTATE["refs"] > 1:
        _KSTATE["refs"] -= 1
        return {"refs": _KSTATE["refs"], "restored": 0, "buried": 0}
    shim, mod = _KSTATE["shim"], _KSTATE["module"]
    shim.active = False
    _KSTATE["refs"] = 0
    _KSTATE["epoch"] += 1
    cur = getattr(mod, "compute_self_kd_loss", None)
    if cur is shim:
        setattr(mod, "compute_self_kd_loss", shim.orig)
        _KSTATE.update(shim=None, buried=None)
        return {"refs": 0, "restored": 1, "buried": 0}
    _KSTATE["buried"] = cur
    return {"refs": 0, "restored": 0, "buried": 1}


class G28A2SelfKDHandle:
    """Single-release, epoch-stamped, copy/deepcopy-safe handle of one `install_g28a2_self_kd()` call."""

    def __init__(self, report: dict[str, Any], *, _token: object | None = None) -> None:
        self.report = report
        self._epoch = int(report["epoch"])
        self._token = _token

    def uninstall(self) -> dict[str, Any]:
        with _KLOCK:
            tok, self._token = self._token, None
            if tok is None or _KSTATE["refs"] <= 0 or self._epoch != int(_KSTATE["epoch"]) \
                    or tok not in _KSTATE["live_tokens"]:
                return {"refs": int(_KSTATE["refs"]), "released": False}
            _KSTATE["live_tokens"].discard(tok)
            return _kd_release()

    def __copy__(self) -> "G28A2SelfKDHandle":
        return G28A2SelfKDHandle(copy.deepcopy(self.report))

    def __deepcopy__(self, memo: dict) -> "G28A2SelfKDHandle":
        return G28A2SelfKDHandle(copy.deepcopy(self.report, memo))

    def __reduce__(self) -> Any:
        return (G28A2SelfKDHandle, (copy.deepcopy(self.report),))

    def __enter__(self) -> "G28A2SelfKDHandle":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.uninstall()


def install_g28a2_self_kd() -> G28A2SelfKDHandle:
    with _KLOCK:
        rep = _kd_acquire()
        if "skipped" in rep:                          # nothing installed: inert handle
            return G28A2SelfKDHandle(rep, _token=None)
        tok = object()
        _KSTATE["live_tokens"].add(tok)
        return G28A2SelfKDHandle(rep, _token=tok)


class G28A2Handle:
    """Combined handle: `install_g28a2(model)` = causal staircase on `model` (if given) + Self-KD drop-in."""

    def __init__(self, parts: list[Any]) -> None:
        self.parts = parts
        self.report = {type(p).__name__: p.report for p in parts}

    def uninstall(self) -> list[Any]:
        out = []
        for p in reversed(self.parts):
            out.append(p.uninstall())
        self.parts = []
        return out

    def __copy__(self) -> "G28A2Handle":
        return G28A2Handle([copy.copy(p) for p in self.parts])

    def __deepcopy__(self, memo: dict) -> "G28A2Handle":
        return G28A2Handle([copy.deepcopy(p, memo) for p in self.parts])

    def __enter__(self) -> "G28A2Handle":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.uninstall()


def install_g28a2(model: Any = None, *, causal: bool = True, self_kd: bool = True) -> G28A2Handle:
    parts: list[Any] = []
    try:
        if causal and model is not None:
            parts.append(install_g28a2_causal(model))
        if self_kd:
            parts.append(install_g28a2_self_kd())
    except BaseException:
        for p in reversed(parts):
            p.uninstall()
        raise
    return G28A2Handle(parts)


__all__ = ["AUDITED_CC", "G28A2CausalHandle", "G28A2Handle", "G28A2SelfKDHandle", "G28A2_STATS", "KD_FEAT_CFG",
           "KD_MASK_CFG", "StaircaseMask", "causal_state", "dense_block_causal_mask", "files_sha256",
           "install_g28a2", "install_g28a2_causal", "install_g28a2_self_kd", "make_g28_compute_self_kd_loss",
           "make_staircase_mask", "reset_g28a2_stats", "staircase_attention", "staircase_eligible",
           "staircase_frame_ranges"]
