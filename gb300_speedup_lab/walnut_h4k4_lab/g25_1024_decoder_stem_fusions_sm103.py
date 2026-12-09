#!/usr/bin/env python3
"""Task G25-B1: 1024^2 compiled Decoder (5/0) + Stem (0/0) hotspot fusions for Walnut 400M H4-K4 on GB300 (sm_103a).

Targets identified from the G25-B production 1024:16 mbs=2 ga=2 trace & Inductor FX-graph X-ray (#2957 / #2958 §1):

1. Rank #2A.1 -- Prototype affinity / reduction `bmm` bottlenecks in `DualPathS4PromptSkip` & `DecoderIterCorr2Pass`:
   * `DualPathS4PromptSkip` (`decoder.s4_prompt_skip`): upstream materialises `e_f = emb_5d.float()` (`536 MB` FP32 at
     `B=2, T=16, 256^2, C=64`) and runs two `batch=2, K=1,048,576` `bmm`s whose backwards launch `nvjet_sm103` with
     `grid=[4, 1, 1]` (2.6 % SM occupancy, `3.94 ms/step` + `536 MB` FP32 HBM + `268 MB` BF16 transpose).
     `g25_sm103::s4_proto_aff_{fwd,bwd}` computes `e0_f = emb_5d[:, 0].float()` on frame `t=0` only (`33.5 MB`) and
     streams BF16 `emb_5d` directly in one fused Triton pass (exact IEEE FP32 dot product & `sim_fg - sim_bg`,
     deterministic split-M `d_proto` reduction with 0 atomics, `4.82 -> 0.91 ms` standalone).
   * `DecoderIterCorr2Pass` (`decoder.iter_corr`, `fast_v2=True` on H4-K4): upstream `sims4` runs `bmm([2, 262144, 64],
     [2, 64, 4])` whose backward launches `cutlass_80` with `grid=[1, 1, 2]` (1.3 % SM occupancy, `3.40 ms/step`), plus
     non-split-K `proto_dyn_sum` (`K=245,760, batch=2`).  `chunked_bmm_split_m` / `chunked_bmm_split_k` re-batches `M`
     / `K` across `B * S` (`~128` batches) via zero-copy views so cuBLAS saturates all 152 SMs while preserving
     Inductor's `F.rms_norm` backward gradient-accumulation fusion (`3.87 -> 1.49 ms` standalone, `rel_l2 ~ 1.1e-4`).

2. Rank #2A.2 -- `SobelBoundaryConvexUpsample2x.mask_head_s2` `Conv2d(48, 1, 1)` (`[32, 48, 512, 512]` NHWC):
   * `gb300_s19::conv1x1_c1_fwd` only admits power-of-two `C in {32, 64, 128, 256}`, skipping `C=48`.  Inductor emits a
     hybrid-stride transpose (`0.54 ms`) that forces ATen `cudnn_convolution` into an uncoalesced `768 MB` `aten::copy_`
     (`3.02 ms` fwd + `~1.98 ms` bwd = `5.54 ms/step`).
   * `g25_sm103::conv1x1_c1_{fwd,bwd}` masks `BLOCK_C = next_power_of_2(C)` to cover any `1 <= C <= 256` (including
     `C=48`), preserves exact `channels_last` / `NCHW` 4D output & weight-grad strides (`0` DDP grad-stride warnings),
     and uses a deterministic persistent split-M wgrad/bgrad (`0` atomics, `5.31 -> 1.24 ms`).

3. Rank #2B -- `ConvNeXtBlock2D` `PW1 + exact-GELU + PW2 + resid` across `C in {64, 128, 256}` in `stem` & `decoder`:
   * `C in {32, 64}, MID = 2*C` (`stem.s2_blk` `512^2`, `M = 8,388,608`): replaces `gb300_dec_g9`'s 226-reg `BM=32`
     persistent kernel (`7.91 ms/step`) with `g25_sm103::cnx64_pw_mlp_resid_{fwd,bwd}` (`BM=64` `tcgen05`, 2 CTAs/SM
     persistent + register double-buffered prefetch + 1-launch 2-weight partial reduction, `0 B` `[M, 2C]` HBM,
     `98` regs fwd / `197` regs bwd, `7.91 -> 6.84 ms`).
   * `C > 64` (`C in {128, 256}, MID = 2*C`: `stem.s4_blk` `256^2` + 4 `decoder` blocks, previously unfused cuDNN `1x1`
     conv + standalone GELU + standalone residual add): Rule-2 pilots (`PILOT_ABLATIONS`) showed 1-CTA Triton/TMA
     GEMM mainloops (`21.44 ms` on `3x 256^2`) lose to `nvjet_sm103`'s 2-CTA cluster `tcgen05` (`2.0 PF/s`).
     `g25_sm103::cnx_wide_pw_mlp_resid_{fwd,bwd}` pairs zero-copy NHWC 2D `nvjet_sm103` `torch.mm` + 1-pass `0`-SMEM
     `35/32`-reg fast-erf Triton `_g25_fast_gelu_{fwd,bwd}_1d_kernel` + `nvjet_sm103` `beta=1 torch.addmm` residual
     epilogue + zero-copy `dx = dy` (`24.19 -> 20.75 ms` across the 5 wide blocks, `0/0/0 B` spills).

Public API:
    handle = install_g25b1(model)          # refcounted, reversible, buried-safe; install BEFORE apply_regional_compile
    uninstall_g25b1(model)                 # or handle.uninstall() / `with install_g25b1(model): ...`
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import math
import threading
import types
import weakref
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

TOUCHED: tuple[str, ...] = (
    "g25_1024_decoder_stem_fusions_sm103.py",
    "tests/test_g25_1024_decoder_stem_fusions_sm103.py",
)

PILOT_ABLATIONS: dict[str, Any] = {
    "2A1a_s4_prompt_skip_ga2_ms": {"base_fp32_2x_bmm": 4.819, "chunk_bmm_S64": 1.919, "g25_fused_triton_zero_fp32_ef": 0.914},
    "2A1b_iter_corr_ga2_ms": {"base_batch2_bmm": 3.866, "g25_chunk_bmm": 1.494},
    "2A2_mask_head_s2_c48_ga2_ms": {"base_cudnn_copy": 5.306, "g25_conv1x1_c1_masked64": 1.237},
    "2B_stem_512_c64_ga2_ms": {"unfused_compiled": 13.095, "g9_persist_226reg": 7.909, "g25_cnx64_persist_prefetch": 6.839},
    "2B_wide_c128_3blocks_ga2_ms": {
        "unfused_compiled": 18.894,
        "tma_1cta_w8_savedz": 21.442,
        "persist_splitn_savedz": 21.591,
        "g25_mm_fastgelu_addmm": 16.224,
        "decision": "nvjet_sm103 2-CTA mm + 0-SMEM Triton fast-erf gelu + beta=1 addmm wins on C>=128; 1-CTA Triton GEMMs dropped",
    },
    "2B_wide_c256_2blocks_ga2_ms": {"unfused_compiled": 5.292, "g25_mm_fastgelu_addmm": 4.528},
}

_CODE_TO_DTYPE: dict[int, torch.dtype] = {
    0: torch.float32,
    1: torch.bfloat16,
    2: torch.float16,
    3: torch.float64,
}
_DTYPE_TO_CODE: dict[torch.dtype, int] = {v: k for k, v in _CODE_TO_DTYPE.items()}
_GELU_EXACT: int = 1
_GELU_TANH: int = 2
_SUPPORTED_S4_C: tuple[int, ...] = (32, 64, 128)
_MAX_CONV1X1_C: int = 256
_MAX_TRITON_M: int = (1 << 31) - 256
_CNX64_C_MID: tuple[tuple[int, int], ...] = ((32, 64), (64, 128))
_SM_CACHE: dict[int, int] = {}


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in TOUCHED if (_HERE / f).exists()}


def _num_sms(dev: torch.device) -> int:
    if dev.type != "cuda":
        return 152
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    s = _SM_CACHE.get(idx)
    if s is None:
        s = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        if not torch.compiler.is_compiling():
            _SM_CACHE[idx] = s
    return s


def _resolve_compute_dtype(x: torch.Tensor) -> torch.dtype:
    if x.dtype == torch.float64:
        return torch.float64
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    if x.device.type == "cpu" and torch.is_autocast_enabled("cpu"):
        return torch.get_autocast_dtype("cpu")
    return x.dtype


def _is_cl_4d(x: torch.Tensor) -> bool:
    if x.ndim != 4:
        return False
    N, C, H, W = x.shape
    if C > 1 and (H > 1 or W > 1):
        return bool(x.is_contiguous(memory_format=torch.channels_last))
    if C > 1 and H == 1 and W == 1:
        # Distinguish explicit channels_last (stride (C, 1, C, C)) from NCHW contiguous (stride (C, 1, 1, 1))
        st = x.stride()
        return bool(x.is_contiguous(memory_format=torch.channels_last) and (st[2] == C or st[3] == C))
    return bool(x.is_contiguous(memory_format=torch.channels_last) and x.stride(1) == 1 and not (H > 1 and W > 1 and x.stride(1) == H * W))


def _contig_strides(shape: tuple[Any, ...]) -> tuple[Any, ...]:
    n = len(shape)
    if n == 0:
        return ()
    out: list[Any] = [1] * n
    acc: Any = 1
    for i in range(n - 1, -1, -1):
        out[i] = acc
        d = shape[i]
        if isinstance(d, torch.SymInt):
            acc = acc * torch.sym_max(1, d)
        elif int(d) > 1:
            acc = acc * int(d)
    return tuple(out)


def _cl4d_strides(N: Any, C: Any, H: Any, W: Any) -> tuple[Any, Any, Any, Any]:
    _ = N
    return (C * H * W, 1, C * W, C)


def _target_4d_strides(shape: tuple[Any, Any, Any, Any], is_cl: bool) -> tuple[Any, Any, Any, Any]:
    if is_cl:
        return _cl4d_strides(shape[0], shape[1], shape[2], shape[3])
    s = _contig_strides(shape)
    return (s[0], s[1], s[2], s[3])


def _empty_4d_layout(shape: tuple[Any, Any, Any, Any], device: torch.device, dtype: torch.dtype, is_cl: bool) -> torch.Tensor:
    mf = torch.channels_last if is_cl else torch.contiguous_format
    return torch.empty(shape, device=device, dtype=dtype, memory_format=mf)


def _mat_triton(t: torch.Tensor) -> torch.Tensor:
    """Materialize ZeroTensor (`data_ptr() == 0`), conj, or lazy neg views before raw kernel pointer handoff.

    Invoked strictly inside opaque `@torch.library.custom_op` bodies (never inside Dynamo-traced module wrappers).
    """
    if t.numel() > 0 and (torch._is_zerotensor(t) or t.is_neg() or t.is_conj() or t.data_ptr() == 0):
        mf = torch.channels_last if _is_cl_4d(t) else torch.contiguous_format
        return t.clone(memory_format=mf)
    return t


def _canon_contig(t: torch.Tensor) -> torch.Tensor:
    if torch.compiler.is_compiling():
        return t.contiguous(memory_format=torch.contiguous_format)
    sh = tuple(t.shape)
    t_st = _contig_strides(sh)
    if t.is_contiguous() and t._base is None and t.storage_offset() == 0:
        return t if t.stride() == t_st else t.as_strided(sh, t_st)
    target = torch.empty(sh, device=t.device, dtype=t.dtype, memory_format=torch.contiguous_format)
    target.copy_(t)
    return target


def _match_4d_layout(t: torch.Tensor, is_cl: bool) -> torch.Tensor:
    mf = torch.channels_last if is_cl else torch.contiguous_format
    if torch.compiler.is_compiling():
        return t.contiguous(memory_format=mf)
    sh = (t.shape[0], t.shape[1], t.shape[2], t.shape[3])
    t_st = _target_4d_strides(sh, is_cl)
    if t.is_contiguous(memory_format=mf) and t.storage_offset() == 0 and t._base is None:
        return t if t.stride() == t_st else t.as_strided(sh, t_st)
    target = torch.empty(sh, device=t.device, dtype=t.dtype, memory_format=mf)
    target.copy_(t)
    return target


def _nhwc_2d(t: torch.Tensor) -> torch.Tensor:
    p = t.permute(0, 2, 3, 1)
    return p.reshape(-1, t.shape[1]) if p.is_contiguous() else p.contiguous().view(-1, t.shape[1])


def _2d_to_4d(t2d: torch.Tensor, N: Any, C: Any, H: Any, W: Any, is_cl: bool) -> torch.Tensor:
    if N == 0 or C == 0 or H == 0 or W == 0:
        return _empty_4d_layout((N, C, H, W), t2d.device, t2d.dtype, is_cl)
    t_st = _target_4d_strides((N, C, H, W), is_cl)
    tc = t2d if t2d.is_contiguous() else t2d.contiguous()
    v = tc.view(N, H, W, C).permute(0, 3, 1, 2)
    if is_cl:
        return v if v.stride() == t_st else v.as_strided((N, C, H, W), t_st)
    vc = v.contiguous()
    return vc if vc.stride() == t_st else vc.as_strided((N, C, H, W), t_st)


def _has_overlapping_or_nonpositive_stride(w_ref: torch.Tensor) -> bool:
    from torch.fx.experimental.symbolic_shapes import statically_known_true

    concrete_active: list[tuple[int, int]] = []
    sym_strides: list[Any] = []
    for d, s in zip(w_ref.shape, w_ref.stride()):
        if statically_known_true(d <= 1):
            continue
        if statically_known_true(s <= 0):
            return True
        if isinstance(d, torch.SymInt) or isinstance(s, torch.SymInt):
            sym_strides.append(s)
        else:
            concrete_active.append((int(s), int(d)))
    if sym_strides:
        all_st: list[Any] = sym_strides + [st for st, _ in concrete_active]
        for i in range(len(all_st)):
            for j in range(i + 1, len(all_st)):
                if statically_known_true(all_st[i] == all_st[j]):
                    return True
        return False
    if len(concrete_active) <= 1:
        return False
    concrete_active.sort()
    if len(concrete_active) == 2:
        (s0, d0), (s1, d1) = concrete_active
        g = math.gcd(s0, s1)
        return (s0 // g) < d1 and (s1 // g) < d0
    min_stride = 1
    for si, di in concrete_active:
        if si < min_stride:
            return True
        min_stride = si * di
    return False


def _match_1x1_weight_grad(dw_2d: torch.Tensor, w_ref: torch.Tensor) -> torch.Tensor:
    co, ci = w_ref.shape[0], w_ref.shape[1]
    dw4 = dw_2d.reshape(co, ci, 1, 1)
    if dw4.dtype != w_ref.dtype:
        dw4 = dw4.to(dtype=w_ref.dtype)
    if _has_overlapping_or_nonpositive_stride(w_ref):
        return _canon_contig(dw4)
    if co > 0 and ci > 0 and dw4.is_contiguous() and dw4.storage_offset() == 0 and w_ref.stride()[:2] == (ci, 1):
        return dw4.as_strided(w_ref.shape, w_ref.stride())
    out = torch.empty_strided(w_ref.shape, w_ref.stride(), device=w_ref.device, dtype=w_ref.dtype)
    out.copy_(dw4)
    return out


def _fake_match_weight_grad(w_ref: torch.Tensor) -> torch.Tensor:
    if _has_overlapping_or_nonpositive_stride(w_ref):
        return torch.empty(w_ref.shape, device=w_ref.device, dtype=w_ref.dtype, memory_format=torch.contiguous_format)
    return torch.empty_strided(w_ref.shape, w_ref.stride(), device=w_ref.device, dtype=w_ref.dtype)


def _has_any_hooks(*mods: Any) -> bool:
    for m in mods:
        if isinstance(m, nn.Module):
            if m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks:
                return True
    return False


# =============================================================================
# 1. Rank #2A.1: Chunked Prototype BMM Helpers + Fused S4 Prototype Affinity Op
# =============================================================================


def _pick_chunks(length: int, batch: int, *, target_batches: int = 128, min_chunk: int = 1024) -> int:
    if length < 2 * min_chunk or batch >= target_batches:
        return 1
    max_s = min(128, length // min_chunk)
    best = 1
    best_dist = abs(batch - target_batches)
    for s in (128, 96, 64, 60, 48, 40, 32, 30, 24, 20, 16, 15, 12, 10, 8, 6, 5, 4, 3, 2):
        if s <= max_s and (length % s) == 0:
            dist = abs(batch * s - target_batches)
            if best == 1 or dist < best_dist:
                best = s
                best_dist = dist
    return best


def chunked_bmm_split_m(phi_bmc: torch.Tensor, proto_bcp: torch.Tensor, *, min_chunk: int = 1024) -> torch.Tensor:
    """`[B, M, C] @ [B, C, P] -> [B, M, P]` re-batched over `B * S` so `d_proto` backward saturates all 152 SMs."""
    if phi_bmc.ndim != 3 or proto_bcp.ndim != 3:
        raise ValueError(f"Expected 3D tensors, got {tuple(phi_bmc.shape)} and {tuple(proto_bcp.shape)}")
    B, M, C = phi_bmc.shape
    if proto_bcp.shape[0] != B or proto_bcp.shape[1] != C:
        raise ValueError(f"BMM shape mismatch: phi_bmc={tuple(phi_bmc.shape)} vs proto_bcp={tuple(proto_bcp.shape)}")
    if phi_bmc.device != proto_bcp.device:
        raise ValueError(f"Device mismatch in chunked_bmm_split_m: {phi_bmc.device} vs {proto_bcp.device}")
    P = proto_bcp.shape[2]
    if B == 0 or M == 0 or C == 0 or P == 0:
        return torch.bmm(phi_bmc, proto_bcp)
    S = _pick_chunks(int(M), int(B), target_batches=128, min_chunk=min_chunk) if not isinstance(M, torch.SymInt) and not isinstance(B, torch.SymInt) else 1
    if S <= 1:
        return torch.bmm(phi_bmc, proto_bcp)
    phi_s = phi_bmc.reshape(B * S, M // S, C)
    proto_s = proto_bcp.unsqueeze(1).expand(B, S, C, P).reshape(B * S, C, P)
    return torch.bmm(phi_s, proto_s).reshape(B, M, P)


def chunked_bmm_split_k(w_bpk: torch.Tensor, phi_bkc: torch.Tensor, *, min_chunk: int = 1024) -> torch.Tensor:
    """`[B, P, K] @ [B, K, C] -> [B, P, C]` split-K over `B * S` batches with deterministic `.sum(dim=1)` reduction."""
    if w_bpk.ndim != 3 or phi_bkc.ndim != 3:
        raise ValueError(f"Expected 3D tensors, got {tuple(w_bpk.shape)} and {tuple(phi_bkc.shape)}")
    B, P, K = w_bpk.shape
    if phi_bkc.shape[0] != B or phi_bkc.shape[1] != K:
        raise ValueError(f"BMM shape mismatch: w_bpk={tuple(w_bpk.shape)} vs phi_bkc={tuple(phi_bkc.shape)}")
    if w_bpk.device != phi_bkc.device:
        raise ValueError(f"Device mismatch in chunked_bmm_split_k: {w_bpk.device} vs {phi_bkc.device}")
    C = phi_bkc.shape[2]
    if B == 0 or P == 0 or K == 0 or C == 0:
        return torch.bmm(w_bpk, phi_bkc)
    S = _pick_chunks(int(K), int(B), target_batches=128, min_chunk=min_chunk) if not isinstance(K, torch.SymInt) and not isinstance(B, torch.SymInt) else 1
    if S <= 1:
        return torch.bmm(w_bpk, phi_bkc)
    Ks = K // S
    w_s = w_bpk.reshape(B, P, S, Ks).permute(0, 2, 1, 3).reshape(B * S, P, Ks)
    phi_s = phi_bkc.reshape(B * S, Ks, C)
    return torch.bmm(w_s, phi_s).reshape(B, S, P, C).sum(dim=1)


def s4_proto_aff_reference(
    emb_5d: torch.Tensor,
    fg_proto: torch.Tensor,
    bg_proto: torch.Tensor,
    *,
    out_channels_last: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Exact IEEE FP32/FP64 reference for `DualPathS4PromptSkip` prototype cosine & margin tensor."""
    B, T, H, W, _ = _validate_s4_proto_aff_inputs(emb_5d, fg_proto, bg_proto)
    acc_dt = torch.float64 if emb_5d.dtype == torch.float64 else torch.float32
    ef = emb_5d.to(dtype=acc_dt)
    fg = fg_proto.to(dtype=acc_dt)
    bg = bg_proto.to(dtype=acc_dt)
    sim_fg = torch.einsum("bthwc,bc->bthw", ef, fg)
    sim_bg = torch.einsum("bthwc,bc->bthw", ef, bg)
    sim_diff = sim_fg - sim_bg
    if out_channels_last:
        aff = torch.stack([sim_fg, sim_bg, sim_diff], dim=-1).reshape(B * T, H, W, 3).permute(0, 3, 1, 2).to(dtype=out_dtype)
    else:
        aff = torch.stack([sim_fg, sim_bg, sim_diff], dim=2).reshape(B * T, 3, H, W).to(dtype=out_dtype)
    return _match_4d_layout(aff, out_channels_last)


if _HAS_TRITON:

    @triton.jit
    def _g25_s4_proto_aff_fwd_kernel(
        emb_ptr,        # [B, M, C] contiguous
        fg_ptr,         # [B, C] FP32
        bg_ptr,         # [B, C] FP32
        aff_ptr,        # [B*T, 3, H, W] channels_last or NCHW
        M_per_b,
        HW,
        C: tl.constexpr,
        BM: tl.constexpr,
        OUT_CL: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        M64 = tl.full((), M_per_b, tl.int64)
        m_u32 = pid_m.to(tl.uint32) * BM + tl.arange(0, BM).to(tl.uint32)
        m_offs = m_u32.to(tl.int64)
        mm = m_offs < M64
        c_offs = tl.arange(0, C).to(tl.int64)

        fg = tl.load(fg_ptr + b * C + c_offs).to(tl.float32)
        bg = tl.load(bg_ptr + b * C + c_offs).to(tl.float32)
        g_idx = b * M64 + m_offs
        e = tl.load(emb_ptr + g_idx[:, None] * C + c_offs[None, :], mask=mm[:, None], other=0.0).to(tl.float32)

        s_fg = tl.sum(e * fg[None, :], axis=1)
        s_bg = tl.sum(e * bg[None, :], axis=1)
        s_df = s_fg - s_bg

        if OUT_CL:
            base = g_idx * 3
            tl.store(aff_ptr + base + 0, s_fg, mask=mm)
            tl.store(aff_ptr + base + 1, s_bg, mask=mm)
            tl.store(aff_ptr + base + 2, s_df, mask=mm)
        else:
            hw_u32 = tl.full((), HW, tl.uint32)
            HW64 = tl.full((), HW, tl.int64)
            t_idx = (m_u32 // hw_u32).to(tl.int64)
            base = b * (3 * M64) + m_offs + t_idx * (2 * HW64)
            tl.store(aff_ptr + base + 0 * HW64, s_fg, mask=mm)
            tl.store(aff_ptr + base + 1 * HW64, s_bg, mask=mm)
            tl.store(aff_ptr + base + 2 * HW64, s_df, mask=mm)

    @triton.jit
    def _g25_s4_proto_aff_bwd_kernel(
        daff_ptr,       # [B*T, 3, H, W] channels_last or NCHW
        emb_ptr,        # [B, M, C] contiguous
        fg_ptr,         # [B, C] FP32
        bg_ptr,         # [B, C] FP32
        demb_ptr,       # [B, M, C] contiguous
        dfg_part_ptr,   # [B, n_splits, C] FP32
        dbg_part_ptr,   # [B, n_splits, C] FP32
        M_per_b,
        HW,
        n_splits,
        C: tl.constexpr,
        BM: tl.constexpr,
        IN_CL: tl.constexpr,
        NEED_DEMB: tl.constexpr,
        NEED_DPROTO: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        M64 = tl.full((), M_per_b, tl.int64)
        c_offs = tl.arange(0, C).to(tl.int64)

        fg = tl.load(fg_ptr + b * C + c_offs).to(tl.float32)
        bg = tl.load(bg_ptr + b * C + c_offs).to(tl.float32)
        acc_fg = tl.zeros((C,), dtype=tl.float32)
        acc_bg = tl.zeros((C,), dtype=tl.float32)

        n_tiles = tl.cdiv(M_per_b, BM)
        m_loc_u32 = tl.arange(0, BM).to(tl.uint32)

        for tid in tl.range(pid_s, n_tiles, n_splits, num_stages=1):
            m_u32 = tid.to(tl.uint32) * BM + m_loc_u32
            m_offs = m_u32.to(tl.int64)
            mm = m_offs < M64
            g_idx = b * M64 + m_offs
            if IN_CL:
                base = g_idx * 3
                d0 = tl.load(daff_ptr + base + 0, mask=mm, other=0.0).to(tl.float32)
                d1 = tl.load(daff_ptr + base + 1, mask=mm, other=0.0).to(tl.float32)
                d2 = tl.load(daff_ptr + base + 2, mask=mm, other=0.0).to(tl.float32)
            else:
                hw_u32 = tl.full((), HW, tl.uint32)
                HW64 = tl.full((), HW, tl.int64)
                t_idx = (m_u32 // hw_u32).to(tl.int64)
                base = b * (3 * M64) + m_offs + t_idx * (2 * HW64)
                d0 = tl.load(daff_ptr + base + 0 * HW64, mask=mm, other=0.0).to(tl.float32)
                d1 = tl.load(daff_ptr + base + 1 * HW64, mask=mm, other=0.0).to(tl.float32)
                d2 = tl.load(daff_ptr + base + 2 * HW64, mask=mm, other=0.0).to(tl.float32)
            g_fg = d0 + d2
            g_bg = d1 - d2
            if NEED_DEMB:
                de = g_fg[:, None] * fg[None, :] + g_bg[:, None] * bg[None, :]
                tl.store(demb_ptr + g_idx[:, None] * C + c_offs[None, :], de, mask=mm[:, None])
            if NEED_DPROTO:
                e = tl.load(emb_ptr + g_idx[:, None] * C + c_offs[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
                acc_fg += tl.sum(e * g_fg[:, None], axis=0)
                acc_bg += tl.sum(e * g_bg[:, None], axis=0)

        if NEED_DPROTO:
            p_off = (b * tl.full((), n_splits, tl.int64) + pid_s.to(tl.int64)) * C + c_offs
            tl.store(dfg_part_ptr + p_off, acc_fg)
            tl.store(dbg_part_ptr + p_off, acc_bg)


def _validate_s4_proto_aff_inputs(
    emb_5d: torch.Tensor,
    fg_proto: torch.Tensor,
    bg_proto: torch.Tensor,
    daff: torch.Tensor | None = None,
) -> tuple[Any, Any, Any, Any, Any]:
    if emb_5d.ndim != 5:
        raise ValueError(f"Expected 5D emb_5d (B, T, H, W, C), got {tuple(emb_5d.shape)}")
    B, T, H, W, C = emb_5d.shape
    if fg_proto.ndim != 2 or tuple(fg_proto.shape) != (B, C):
        raise ValueError(f"Expected fg_proto shape ({B}, {C}), got {tuple(fg_proto.shape)}")
    if bg_proto.ndim != 2 or tuple(bg_proto.shape) != (B, C):
        raise ValueError(f"Expected bg_proto shape ({B}, {C}), got {tuple(bg_proto.shape)}")
    if fg_proto.device != emb_5d.device or bg_proto.device != emb_5d.device:
        raise ValueError(
            f"Device mismatch in s4_proto_aff: emb_5d={emb_5d.device}, fg_proto={fg_proto.device}, bg_proto={bg_proto.device}"
        )
    if daff is not None:
        if daff.ndim != 4 or tuple(daff.shape) != (B * T, 3, H, W):
            raise ValueError(f"Expected daff shape ({B * T}, 3, {H}, {W}), got {tuple(daff.shape)}")
        if daff.device != emb_5d.device:
            raise ValueError(f"Device mismatch in s4_proto_aff_bwd: daff={daff.device}, emb_5d={emb_5d.device}")
    return B, T, H, W, C


@torch.library.custom_op("g25_sm103::s4_proto_aff_fwd", mutates_args=())
def _s4_proto_aff_fwd_op(
    emb_5d: torch.Tensor,
    fg_proto: torch.Tensor,
    bg_proto: torch.Tensor,
    out_channels_last: bool,
    out_dtype_code: int,
) -> torch.Tensor:
    Bs, Ts, Hs, Ws, Cs = _validate_s4_proto_aff_inputs(emb_5d, fg_proto, bg_proto)
    B, T, H, W, C = int(Bs), int(Ts), int(Hs), int(Ws), int(Cs)
    out_dt = _CODE_TO_DTYPE[int(out_dtype_code)]
    if B == 0 or T == 0 or H == 0 or W == 0:
        return _empty_4d_layout((B * T, 3, H, W), emb_5d.device, out_dt, bool(out_channels_last))
    if C == 0:
        return _empty_4d_layout((B * T, 3, H, W), emb_5d.device, out_dt, bool(out_channels_last)).zero_()
    emb_5d = _mat_triton(emb_5d)
    fg_proto = _mat_triton(fg_proto)
    bg_proto = _mat_triton(bg_proto)
    M = T * H * W
    if (
        not _HAS_TRITON
        or not emb_5d.is_cuda
        or emb_5d.dtype == torch.float64
        or out_dt == torch.float64
        or C not in _SUPPORTED_S4_C
        or B > 65535
        or M > _MAX_TRITON_M
    ):
        return s4_proto_aff_reference(
            emb_5d, fg_proto, bg_proto, out_channels_last=bool(out_channels_last), out_dtype=out_dt
        )

    emb_c = emb_5d if emb_5d.is_contiguous() else emb_5d.contiguous()
    fg_c = fg_proto.float().contiguous()
    bg_c = bg_proto.float().contiguous()
    aff = _empty_4d_layout((B * T, 3, H, W), emb_5d.device, out_dt, bool(out_channels_last))
    BM = 128 if C <= 64 else 64
    with torch.cuda.device(emb_5d.device):
        _g25_s4_proto_aff_fwd_kernel[(triton.cdiv(M, BM), B)](
            emb_c, fg_c, bg_c, aff, M, H * W, C=C, BM=BM, OUT_CL=bool(out_channels_last), num_warps=4, maxnreg=128
        )
    return aff


@_s4_proto_aff_fwd_op.register_fake
def _s4_proto_aff_fwd_fake(
    emb_5d: torch.Tensor,
    fg_proto: torch.Tensor,
    bg_proto: torch.Tensor,
    out_channels_last: bool,
    out_dtype_code: int,
) -> torch.Tensor:
    B, T, H, W, _ = _validate_s4_proto_aff_inputs(emb_5d, fg_proto, bg_proto)
    out_dt = _CODE_TO_DTYPE[int(out_dtype_code)]
    return _empty_4d_layout((B * T, 3, H, W), emb_5d.device, out_dt, bool(out_channels_last))


@torch.library.custom_op("g25_sm103::s4_proto_aff_bwd", mutates_args=())
def _s4_proto_aff_bwd_op(
    daff: torch.Tensor,
    emb_5d: torch.Tensor,
    fg_proto: torch.Tensor,
    bg_proto: torch.Tensor,
    need_demb: bool,
    need_dfg: bool,
    need_dbg: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    Bs, Ts, Hs, Ws, Cs = _validate_s4_proto_aff_inputs(emb_5d, fg_proto, bg_proto, daff)
    B, T, H, W, C = int(Bs), int(Ts), int(Hs), int(Ws), int(Cs)
    need_dp = bool(need_dfg or need_dbg)
    if B == 0 or T == 0 or H == 0 or W == 0 or C == 0 or not (need_demb or need_dp):
        de = torch.zeros(emb_5d.shape, device=emb_5d.device, dtype=emb_5d.dtype) if need_demb else torch.empty((0,), device=emb_5d.device, dtype=emb_5d.dtype)
        dfg = torch.zeros(fg_proto.shape, device=fg_proto.device, dtype=fg_proto.dtype) if need_dfg else torch.empty((0,), device=emb_5d.device, dtype=fg_proto.dtype)
        dbg = torch.zeros(bg_proto.shape, device=bg_proto.device, dtype=bg_proto.dtype) if need_dbg else torch.empty((0,), device=emb_5d.device, dtype=bg_proto.dtype)
        return de, dfg, dbg

    daff = _mat_triton(daff)
    emb_5d = _mat_triton(emb_5d)
    fg_proto = _mat_triton(fg_proto)
    bg_proto = _mat_triton(bg_proto)
    M = T * H * W
    if (
        not _HAS_TRITON
        or not emb_5d.is_cuda
        or emb_5d.dtype == torch.float64
        or daff.dtype == torch.float64
        or C not in _SUPPORTED_S4_C
        or B > 65535
        or M > _MAX_TRITON_M
    ):
        acc_dt = torch.float64 if emb_5d.dtype == torch.float64 else torch.float32
        d_nchw = daff.to(dtype=acc_dt).reshape(B, T, 3, H, W)
        g_fg = (d_nchw[:, :, 0] + d_nchw[:, :, 2]).unsqueeze(-1)
        g_bg = (d_nchw[:, :, 1] - d_nchw[:, :, 2]).unsqueeze(-1)
        fg_f = fg_proto.to(dtype=acc_dt).view(B, 1, 1, 1, C)
        bg_f = bg_proto.to(dtype=acc_dt).view(B, 1, 1, 1, C)
        de = _canon_contig((g_fg * fg_f + g_bg * bg_f).to(dtype=emb_5d.dtype)) if need_demb else torch.empty((0,), device=emb_5d.device, dtype=emb_5d.dtype)
        ef = emb_5d.to(dtype=acc_dt)
        dfg = _canon_contig((ef * g_fg).sum(dim=(1, 2, 3)).to(dtype=fg_proto.dtype)) if need_dfg else torch.empty((0,), device=emb_5d.device, dtype=fg_proto.dtype)
        dbg = _canon_contig((ef * g_bg).sum(dim=(1, 2, 3)).to(dtype=bg_proto.dtype)) if need_dbg else torch.empty((0,), device=emb_5d.device, dtype=bg_proto.dtype)
        return de, dfg, dbg

    is_cl = _is_cl_4d(daff)
    if is_cl:
        daff_c = daff
        in_cl = True
    elif daff.is_contiguous():
        daff_c = daff
        in_cl = False
    else:
        daff_c = daff.contiguous(memory_format=torch.channels_last)
        in_cl = True

    emb_c = emb_5d if emb_5d.is_contiguous() else emb_5d.contiguous()
    fg_c = fg_proto.float().contiguous()
    bg_c = bg_proto.float().contiguous()
    BM = 128 if C <= 64 else (16 if (not in_cl or emb_5d.dtype == torch.float32 or daff.dtype == torch.float32) else 32)
    n_tiles = (M + BM - 1) // BM
    n_splits = min(_num_sms(emb_5d.device), max(1, n_tiles))
    demb_buf = torch.empty((B, T, H, W, C), device=emb_5d.device, dtype=emb_5d.dtype) if need_demb else torch.empty((1,), device=emb_5d.device, dtype=emb_5d.dtype)
    dfg_p = torch.empty((B, n_splits, C), device=emb_5d.device, dtype=torch.float32) if need_dp else torch.empty((1,), device=emb_5d.device, dtype=torch.float32)
    dbg_p = torch.empty((B, n_splits, C), device=emb_5d.device, dtype=torch.float32) if need_dp else torch.empty((1,), device=emb_5d.device, dtype=torch.float32)

    with torch.cuda.device(emb_5d.device):
        _g25_s4_proto_aff_bwd_kernel[(n_splits, B)](
            daff_c, emb_c, fg_c, bg_c, demb_buf, dfg_p, dbg_p, M, H * W, n_splits,
            C=C, BM=BM, IN_CL=in_cl, NEED_DEMB=bool(need_demb), NEED_DPROTO=need_dp, num_warps=4, maxnreg=255,
        )

    de_out = _canon_contig(demb_buf) if need_demb else torch.empty((0,), device=emb_5d.device, dtype=emb_5d.dtype)
    dfg_out = _canon_contig(dfg_p.sum(dim=1).to(dtype=fg_proto.dtype)) if need_dfg else torch.empty((0,), device=emb_5d.device, dtype=fg_proto.dtype)
    dbg_out = _canon_contig(dbg_p.sum(dim=1).to(dtype=bg_proto.dtype)) if need_dbg else torch.empty((0,), device=emb_5d.device, dtype=bg_proto.dtype)
    return de_out, dfg_out, dbg_out


@_s4_proto_aff_bwd_op.register_fake
def _s4_proto_aff_bwd_fake(
    daff: torch.Tensor,
    emb_5d: torch.Tensor,
    fg_proto: torch.Tensor,
    bg_proto: torch.Tensor,
    need_demb: bool,
    need_dfg: bool,
    need_dbg: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _validate_s4_proto_aff_inputs(emb_5d, fg_proto, bg_proto, daff)
    de = torch.empty(emb_5d.shape, device=emb_5d.device, dtype=emb_5d.dtype) if need_demb else torch.empty((0,), device=emb_5d.device, dtype=emb_5d.dtype)
    dfg = torch.empty(fg_proto.shape, device=fg_proto.device, dtype=fg_proto.dtype) if need_dfg else torch.empty((0,), device=emb_5d.device, dtype=fg_proto.dtype)
    dbg = torch.empty(bg_proto.shape, device=bg_proto.device, dtype=bg_proto.dtype) if need_dbg else torch.empty((0,), device=emb_5d.device, dtype=bg_proto.dtype)
    return de, dfg, dbg


def _s4_proto_aff_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    emb_5d, fg_proto, bg_proto, _cl, _dt = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(emb_5d, fg_proto, bg_proto)


def _s4_proto_aff_autograd_bwd(ctx: Any, daff: torch.Tensor | None) -> tuple[Any, Any, Any, None, None]:
    if daff is None:
        return None, None, None, None, None
    emb_5d, fg_proto, bg_proto = ctx.saved_tensors
    ne = bool(ctx.needs_input_grad[0])
    nfg = bool(ctx.needs_input_grad[1])
    nbg = bool(ctx.needs_input_grad[2])
    de, dfg, dbg = _s4_proto_aff_bwd_op(daff, emb_5d, fg_proto, bg_proto, ne, nfg, nbg)
    return (de if ne else None), (dfg if nfg else None), (dbg if nbg else None), None, None


_s4_proto_aff_fwd_op.register_autograd(_s4_proto_aff_autograd_bwd, setup_context=_s4_proto_aff_setup)


def s4_proto_aff(
    emb_5d: torch.Tensor,
    fg_proto: torch.Tensor,
    bg_proto: torch.Tensor,
    *,
    out_channels_last: bool = True,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    dt = _resolve_compute_dtype(emb_5d) if out_dtype is None else out_dtype
    dev_t = emb_5d.device.type if emb_5d.device.type in ("cuda", "cpu") else "cuda"
    with torch.amp.autocast(device_type=dev_t, enabled=False):
        return _s4_proto_aff_fwd_op(emb_5d, fg_proto, bg_proto, bool(out_channels_last), _DTYPE_TO_CODE[dt])


# =============================================================================
# 2. Rank #2A.2: General C_in (1 <= C <= 256, incl. C=48) conv1x1_c1_{fwd,bwd}
# =============================================================================


def conv1x1_c1_reference(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    N, C, H, W = _validate_conv1x1_c1_inputs(x, weight, bias)
    out_dt = _resolve_compute_dtype(x)
    acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    is_cl = _is_cl_4d(x)
    if N == 0 or H == 0 or W == 0:
        return _empty_4d_layout((N, 1, H, W), x.device, out_dt, is_cl)
    if C == 0:
        if bias is not None:
            return _match_4d_layout(bias.to(dtype=acc_dt).to(dtype=out_dt).view(1, 1, 1, 1).expand(N, 1, H, W).clone(), is_cl)
        return _empty_4d_layout((N, 1, H, W), x.device, out_dt, is_cl).zero_()
    b_f = bias.to(dtype=acc_dt) if bias is not None else None
    y = F.conv2d(x.to(dtype=acc_dt), weight.to(dtype=acc_dt), b_f).to(dtype=out_dt)
    return _match_4d_layout(y, is_cl)


if _HAS_TRITON:

    @triton.jit
    def _g25_conv1x1_c1_fwd_kernel(
        x_ptr, w_ptr, b_ptr, y_ptr, M,
        C: tl.constexpr, BLOCK_C: tl.constexpr, HAS_BIAS: tl.constexpr, BM: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        m_offs = pid * BM + tl.arange(0, BM).to(tl.int64)
        mm = m_offs < M64
        c_offs = tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C
        w = tl.load(w_ptr + c_offs, mask=cm, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + m_offs[:, None] * C + c_offs[None, :], mask=mm[:, None] & cm[None, :], other=0.0).to(tl.float32)
        acc = tl.sum(x * w[None, :], axis=1)
        if HAS_BIAS:
            acc = acc + tl.load(b_ptr).to(tl.float32)
        tl.store(y_ptr + m_offs, acc, mask=mm)

    @triton.jit
    def _g25_conv1x1_c1_bwd_kernel(
        dy_ptr, x_ptr, w_ptr, dx_ptr, dw_part_ptr, db_part_ptr, M, n_ctas,
        C: tl.constexpr, BLOCK_C: tl.constexpr,
        NEED_DX: tl.constexpr, NEED_DW: tl.constexpr, NEED_DB: tl.constexpr, BM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        M64 = tl.full((), M, tl.int64)
        c_offs = tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C
        w = tl.load(w_ptr + c_offs, mask=cm, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        db_acc = tl.zeros((), dtype=tl.float32)

        n_tiles = tl.cdiv(M, BM)
        m_loc = tl.arange(0, BM).to(tl.int64)

        for tid in tl.range(pid, n_tiles, n_ctas, num_stages=1):
            m_offs = tid.to(tl.int64) * BM + m_loc
            mm = m_offs < M64
            dy = tl.load(dy_ptr + m_offs, mask=mm, other=0.0).to(tl.float32)
            if NEED_DB:
                db_acc += tl.sum(dy, axis=0)
            if NEED_DX:
                dx = dy[:, None] * w[None, :]
                tl.store(dx_ptr + m_offs[:, None] * C + c_offs[None, :], dx, mask=mm[:, None] & cm[None, :])
            if NEED_DW:
                x = tl.load(x_ptr + m_offs[:, None] * C + c_offs[None, :], mask=mm[:, None] & cm[None, :], other=0.0).to(tl.float32)
                dw_acc += tl.sum(x * dy[:, None], axis=0)

        pid64 = pid.to(tl.int64)
        if NEED_DW:
            tl.store(dw_part_ptr + pid64 * C + c_offs, dw_acc, mask=cm)
        if NEED_DB:
            tl.store(db_part_ptr + pid64, db_acc)


def _validate_conv1x1_c1_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    dy: torch.Tensor | None = None,
) -> tuple[Any, Any, Any, Any]:
    if x.ndim != 4:
        raise ValueError(f"Expected 4D x (N, C, H, W), got {tuple(x.shape)}")
    N, C, H, W = x.shape
    if weight.ndim != 4 or tuple(weight.shape) != (1, C, 1, 1):
        raise ValueError(f"Expected weight shape (1, {C}, 1, 1), got {tuple(weight.shape)}")
    if weight.device != x.device:
        raise ValueError(f"Device mismatch in conv1x1_c1: x={x.device}, weight={weight.device}")
    if bias is not None:
        if bias.ndim != 1 or bias.shape[0] != 1:
            raise ValueError(f"Expected bias shape (1,), got {tuple(bias.shape)}")
        if bias.device != x.device:
            raise ValueError(f"Device mismatch in conv1x1_c1: x={x.device}, bias={bias.device}")
    if dy is not None:
        if dy.ndim != 4 or tuple(dy.shape) != (N, 1, H, W):
            raise ValueError(f"Expected dy shape ({N}, 1, {H}, {W}), got {tuple(dy.shape)}")
        if dy.device != x.device:
            raise ValueError(f"Device mismatch in conv1x1_c1_bwd: dy={dy.device}, x={x.device}")
    return N, C, H, W


@torch.library.custom_op("g25_sm103::conv1x1_c1_fwd", mutates_args=())
def _conv1x1_c1_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    Ns, Cs, Hs, Ws = _validate_conv1x1_c1_inputs(x, weight, bias)
    N, C, H, W = int(Ns), int(Cs), int(Hs), int(Ws)
    comp_dt = _resolve_compute_dtype(x)
    is_cl = _is_cl_4d(x)
    if N == 0 or H == 0 or W == 0:
        return _empty_4d_layout((N, 1, H, W), x.device, comp_dt, is_cl)
    if C == 0:
        out = _empty_4d_layout((N, 1, H, W), x.device, comp_dt, is_cl)
        if bias is not None:
            acc_dt = torch.float64 if comp_dt == torch.float64 else torch.float32
            out.copy_(_mat_triton(bias).to(dtype=acc_dt).to(dtype=comp_dt).view(1, 1, 1, 1))
        else:
            out.zero_()
        return out
    x = _mat_triton(x)
    weight = _mat_triton(weight)
    bias = _mat_triton(bias) if bias is not None else None
    M = N * H * W
    if (
        not _HAS_TRITON
        or not x.is_cuda
        or comp_dt == torch.float64
        or C > _MAX_CONV1X1_C
        or M > _MAX_TRITON_M
    ):
        return conv1x1_c1_reference(x, weight, bias)

    x_in = x if x.dtype == comp_dt else x.to(dtype=comp_dt)
    x_2d = _nhwc_2d(x_in)
    BC = max(16, triton.next_power_of_2(C))
    w_1d = weight.reshape(C).contiguous()
    hb = bias is not None
    b_1d = bias.reshape(1).contiguous() if hb else w_1d
    y = _empty_4d_layout((N, 1, H, W), x.device, comp_dt, is_cl)
    BM = 128 if BC <= 64 else (64 if BC <= 128 else 32)
    with torch.cuda.device(x.device):
        _g25_conv1x1_c1_fwd_kernel[(triton.cdiv(M, BM),)](
            x_2d, w_1d, b_1d, y, M, C=C, BLOCK_C=BC, HAS_BIAS=hb, BM=BM, num_warps=4, maxnreg=128
        )
    return y


@_conv1x1_c1_fwd_op.register_fake
def _conv1x1_c1_fwd_fake(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    N, _C, H, W = _validate_conv1x1_c1_inputs(x, weight, bias)
    comp_dt = _resolve_compute_dtype(x)
    return _empty_4d_layout((N, 1, H, W), x.device, comp_dt, _is_cl_4d(x))


@torch.library.custom_op("g25_sm103::conv1x1_c1_bwd", mutates_args=())
def _conv1x1_c1_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    has_bias: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
    b_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    Ns, Cs, Hs, Ws = _validate_conv1x1_c1_inputs(x, weight, None, dy)
    N, C, H, W = int(Ns), int(Cs), int(Hs), int(Ws)
    is_cl = _is_cl_4d(x)
    b_dt = _CODE_TO_DTYPE.get(int(b_dtype_code), weight.dtype)
    if N == 0 or H == 0 or W == 0 or not (need_dx or need_dw or (has_bias and need_db)):
        dx_e = _match_4d_layout(torch.zeros_like(x), is_cl) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
        dw_e = _match_1x1_weight_grad(torch.zeros((1, C), device=x.device, dtype=weight.dtype), weight) if need_dw else torch.empty((0,), device=x.device, dtype=weight.dtype)
        db_e = torch.zeros((1,), device=x.device, dtype=b_dt) if (has_bias and need_db) else torch.empty((0,), device=x.device, dtype=b_dt)
        return dx_e, dw_e, db_e
    if C == 0:
        dx_0 = _empty_4d_layout((N, 0, H, W), x.device, x.dtype, is_cl) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
        dw_0 = _match_1x1_weight_grad(torch.zeros((1, 0), device=x.device, dtype=weight.dtype), weight) if need_dw else torch.empty((0,), device=x.device, dtype=weight.dtype)
        if has_bias and need_db:
            acc_dt = torch.float64 if dy.dtype == torch.float64 else torch.float32
            db_0 = _canon_contig(_mat_triton(dy).to(dtype=acc_dt).sum().reshape(1).to(dtype=b_dt))
        else:
            db_0 = torch.empty((0,), device=x.device, dtype=b_dt)
        return dx_0, dw_0, db_0

    dy = _mat_triton(dy)
    x = _mat_triton(x)
    weight = _mat_triton(weight)
    M = N * H * W
    if (
        not _HAS_TRITON
        or not x.is_cuda
        or x.dtype == torch.float64
        or dy.dtype == torch.float64
        or C > _MAX_CONV1X1_C
        or M > _MAX_TRITON_M
    ):
        acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        dy_f = dy.to(dtype=acc_dt)
        x_f = x.to(dtype=acc_dt)
        w_f = weight.to(dtype=acc_dt)
        dx = _match_4d_layout((dy_f * w_f.reshape(1, C, 1, 1)).to(dtype=x.dtype), is_cl) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
        dw = _match_1x1_weight_grad((dy_f * x_f).sum(dim=(0, 2, 3)).reshape(1, C), weight) if need_dw else torch.empty((0,), device=x.device, dtype=weight.dtype)
        db = _canon_contig(dy_f.sum(dim=(0, 2, 3)).reshape(1).to(dtype=b_dt)) if (has_bias and need_db) else torch.empty((0,), device=x.device, dtype=b_dt)
        return dx, dw, db

    BC = max(16, triton.next_power_of_2(C))
    fp32_in = x.dtype == torch.float32 or dy.dtype == torch.float32
    if BC <= 32:
        BM = 128
    elif BC == 64:
        BM = 64 if fp32_in else 128
    elif BC == 128:
        BM = 32 if fp32_in else 64
    else:
        BM = 16
    n_ctas = min(2 * _num_sms(x.device), max(1, triton.cdiv(M, BM)))
    dy_1d = dy.reshape(M).contiguous()
    x_2d = _nhwc_2d(x)
    w_1d = weight.reshape(C).contiguous()
    dx_2d = torch.empty((M, C), device=x.device, dtype=x.dtype) if need_dx else torch.empty((1,), device=x.device, dtype=x.dtype)
    dw_p = torch.empty((n_ctas, C), device=x.device, dtype=torch.float32) if need_dw else torch.empty((1,), device=x.device, dtype=torch.float32)
    db_p = torch.empty((n_ctas,), device=x.device, dtype=torch.float32) if (has_bias and need_db) else torch.empty((1,), device=x.device, dtype=torch.float32)

    with torch.cuda.device(x.device):
        _g25_conv1x1_c1_bwd_kernel[(n_ctas,)](
            dy_1d, x_2d, w_1d, dx_2d, dw_p, db_p, M, n_ctas,
            C=C, BLOCK_C=BC, NEED_DX=bool(need_dx), NEED_DW=bool(need_dw), NEED_DB=bool(has_bias and need_db),
            BM=BM, num_warps=4, maxnreg=255,
        )

    dx_out = _2d_to_4d(dx_2d, N, C, H, W, is_cl) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
    dw_out = _match_1x1_weight_grad(dw_p.sum(dim=0), weight) if need_dw else torch.empty((0,), device=x.device, dtype=weight.dtype)
    db_out = _canon_contig(db_p.sum(dim=0, keepdim=True).to(dtype=b_dt)) if (has_bias and need_db) else torch.empty((0,), device=x.device, dtype=b_dt)
    return dx_out, dw_out, db_out


@_conv1x1_c1_bwd_op.register_fake
def _conv1x1_c1_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    has_bias: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
    b_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = _validate_conv1x1_c1_inputs(x, weight, None, dy)
    b_dt = _CODE_TO_DTYPE.get(int(b_dtype_code), weight.dtype)
    dx = _empty_4d_layout((N, C, H, W), x.device, x.dtype, _is_cl_4d(x)) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
    dw = _fake_match_weight_grad(weight) if need_dw else torch.empty((0,), device=x.device, dtype=weight.dtype)
    db = torch.empty((1,), device=x.device, dtype=b_dt) if (has_bias and need_db) else torch.empty((0,), device=x.device, dtype=b_dt)
    return dx, dw, db


def _conv1x1_c1_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x, weight, bias = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, weight)
    ctx.has_bias = bias is not None
    ctx.b_dtype_code = _DTYPE_TO_CODE.get(bias.dtype if bias is not None else weight.dtype, 0)


def _conv1x1_c1_autograd_bwd(ctx: Any, dy: torch.Tensor | None) -> tuple[Any, Any, Any]:
    if dy is None:
        return None, None, None
    x, weight = ctx.saved_tensors
    ndx = bool(ctx.needs_input_grad[0])
    ndw = bool(ctx.needs_input_grad[1])
    ndb = bool(ctx.has_bias and ctx.needs_input_grad[2])
    dx, dw, db = _conv1x1_c1_bwd_op(dy, x, weight, ctx.has_bias, ndx, ndw, ndb, ctx.b_dtype_code)
    return (dx if ndx else None), (dw if ndw else None), (db if ndb else None)


_conv1x1_c1_fwd_op.register_autograd(_conv1x1_c1_autograd_bwd, setup_context=_conv1x1_c1_setup)


@contextlib.contextmanager
def _disable_all_autocast() -> Any:
    with torch.amp.autocast(device_type="cuda", enabled=False), torch.amp.autocast(device_type="cpu", enabled=False):
        yield


def _conv1x1_c1_fwd_autocast(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    dt = _resolve_compute_dtype(x)
    with _disable_all_autocast():
        return _conv1x1_c1_fwd_op(x if x.dtype == dt else x.to(dtype=dt), weight, bias)


def _conv1x1_c1_bwd_autocast(
    dy: torch.Tensor, x: torch.Tensor, weight: torch.Tensor,
    has_bias: bool, need_dx: bool, need_dw: bool, need_db: bool, b_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with _disable_all_autocast():
        return _conv1x1_c1_bwd_op(dy, x, weight, has_bias, need_dx, need_dw, need_db, b_dtype_code)


def _s4_proto_aff_fwd_autocast(
    emb_5d: torch.Tensor, fg_proto: torch.Tensor, bg_proto: torch.Tensor,
    out_channels_last: bool, out_dtype_code: int,
) -> torch.Tensor:
    with _disable_all_autocast():
        return _s4_proto_aff_fwd_op(emb_5d, fg_proto, bg_proto, out_channels_last, out_dtype_code)


def _s4_proto_aff_bwd_autocast(
    daff: torch.Tensor, emb_5d: torch.Tensor, fg_proto: torch.Tensor, bg_proto: torch.Tensor,
    need_demb: bool, need_dfg: bool, need_dbg: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with _disable_all_autocast():
        return _s4_proto_aff_bwd_op(daff, emb_5d, fg_proto, bg_proto, need_demb, need_dfg, need_dbg)


_G25_AUTOCAST_LIB = torch.library.Library("g25_sm103", "IMPL")
for _ac_key in ("AutocastCUDA", "AutocastCPU"):
    _G25_AUTOCAST_LIB.impl("s4_proto_aff_fwd", _s4_proto_aff_fwd_autocast, _ac_key)
    _G25_AUTOCAST_LIB.impl("s4_proto_aff_bwd", _s4_proto_aff_bwd_autocast, _ac_key)
    _G25_AUTOCAST_LIB.impl("conv1x1_c1_fwd", _conv1x1_c1_fwd_autocast, _ac_key)
    _G25_AUTOCAST_LIB.impl("conv1x1_c1_bwd", _conv1x1_c1_bwd_autocast, _ac_key)


def g25_conv1x1_c1(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    return _conv1x1_c1_fwd_op(x, weight, bias)


# =============================================================================
# 3. Rank #2B: Fused sm_103a ConvNeXt PW-MLP + Resid (C in {64, 128, 256})
# =============================================================================


def _parse_gelu_mode(approximate: str | None) -> int:
    s = "none" if approximate is None else str(approximate).lower().strip()
    if s in ("none", "exact"):
        return _GELU_EXACT
    if s == "tanh":
        return _GELU_TANH
    raise ValueError(f"Unsupported GELU approximate mode: {approximate!r}")


def _validate_gelu_mode(gelu_mode: int) -> int:
    gm = int(gelu_mode)
    if gm not in (_GELU_EXACT, _GELU_TANH):
        raise ValueError(f"Expected gelu_mode in ({_GELU_EXACT}, {_GELU_TANH}), got {gelu_mode!r}")
    return gm


def convnext_pw_mlp_resid_reference(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    gelu_approximate: str = "none",
) -> torch.Tensor:
    N, C, H, W, MID = _validate_cnx_pw_inputs(h, w1, w2, x=x)
    _parse_gelu_mode(gelu_approximate)
    out_dt = _resolve_compute_dtype(h)
    acc_dt = torch.float64 if h.dtype == torch.float64 else torch.float32
    is_cl = _is_cl_4d(h)
    if N * H * W == 0 or C == 0:
        return _empty_4d_layout((N, C, H, W), h.device, out_dt, is_cl)
    if MID == 0:
        return _match_4d_layout((x if x.dtype == out_dt else x.to(dtype=out_dt)).clone(), is_cl)
    z = F.conv2d(h.to(dtype=acc_dt), w1.to(dtype=acc_dt))
    a = F.gelu(z, approximate=gelu_approximate)
    y = (x.to(dtype=acc_dt) + F.conv2d(a, w2.to(dtype=acc_dt))).to(dtype=out_dt)
    return _match_4d_layout(y, is_cl)


if _HAS_TRITON:

    @triton.jit
    def _g25_gelu_exact_fwd(z):
        e = tl.math.exp2((-0.5 * 1.4426950408889634) * (z * z))
        au = tl.abs(z) * 0.7071067811865476
        t = 1.0 / (1.0 + 0.3275911 * au)
        poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t)
        pe = 0.5 * poly * e
        cdf = tl.where(z >= 0.0, 1.0 - pe, pe)
        return z * cdf

    @triton.jit
    def _g25_gelu_exact_fwd_bwd(z):
        e = tl.math.exp2((-0.5 * 1.4426950408889634) * (z * z))
        au = tl.abs(z) * 0.7071067811865476
        t = 1.0 / (1.0 + 0.3275911 * au)
        poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t)
        pe = 0.5 * poly * e
        cdf = tl.where(z >= 0.0, 1.0 - pe, pe)
        pdf = 0.3989422804014327 * e
        return z * cdf, cdf + z * pdf

    @triton.jit
    def _g25_gelu_tanh_fwd_bwd(z):
        k0 = 0.7978845608028654
        k1 = 0.044715
        z2 = z * z
        u = k0 * (z + k1 * z * z2)
        ax = tl.abs(u)
        e = tl.math.exp2(-2.0 * 1.4426950408889634 * ax)
        th = tl.where(u >= 0.0, (1.0 - e) / (1.0 + e), (e - 1.0) / (1.0 + e))
        val = 0.5 * z * (1.0 + th)
        deriv = 0.5 * (1.0 + th) + 0.5 * z * (1.0 - th * th) * k0 * (1.0 + 3.0 * k1 * z2)
        return val, deriv

    # --- 3a. Persistent 2-CTA/SM + Register Double-Buffered Prefetch (C in {32, 64}) ---

    @triton.jit(do_not_specialize=("NUM_CTAS",))
    def _g25_cnx64_fwd_kernel(
        h_ptr, x_ptr, w1_ptr, w2_ptr, y_ptr, M, NUM_CTAS,
        C: tl.constexpr, MID: tl.constexpr, BM: tl.constexpr, PREFETCH: tl.constexpr,
    ):
        pid = tl.program_id(0)
        M64 = tl.full((), M, tl.int64)
        oc = tl.arange(0, C)
        ok = tl.arange(0, MID)
        w1t = tl.trans(tl.load(w1_ptr + ok[:, None] * C + oc[None, :]))
        w2t = tl.trans(tl.load(w2_ptr + oc[:, None] * MID + ok[None, :]))
        ntiles = tl.cdiv(M64, BM).to(tl.int32)
        rloc = tl.arange(0, BM).to(tl.int64)
        offs = rloc[:, None] * C + oc[None, :]
        if PREFETCH:
            pid64 = pid.to(tl.int64)
            rm0 = (pid64 * BM + rloc) < M64
            h_n = tl.load(h_ptr + pid64 * BM * C + offs, mask=rm0[:, None], other=0.0)
            x_n = tl.load(x_ptr + pid64 * BM * C + offs, mask=rm0[:, None], other=0.0)
        for tile in tl.range(pid, ntiles, NUM_CTAS, num_stages=1):
            t64 = tile.to(tl.int64)
            base = t64 * BM * C
            rm = (t64 * BM + rloc) < M64
            if PREFETCH:
                h = h_n
                x = x_n.to(tl.float32)
                nt64 = t64 + NUM_CTAS
                rmn = (nt64 * BM + rloc) < M64
                h_n = tl.load(h_ptr + nt64 * BM * C + offs, mask=rmn[:, None], other=0.0)
                x_n = tl.load(x_ptr + nt64 * BM * C + offs, mask=rmn[:, None], other=0.0)
            else:
                h = tl.load(h_ptr + base + offs, mask=rm[:, None], other=0.0)
                x = tl.load(x_ptr + base + offs, mask=rm[:, None], other=0.0).to(tl.float32)
            a_q = _g25_gelu_exact_fwd(tl.dot(h, w1t)).to(h.dtype)
            y = tl.dot(a_q, w2t, x)
            tl.store(y_ptr + base + offs, y, mask=rm[:, None])

    @triton.jit
    def _g25_cnx64_bwd_half(h, dy, w1j, w2j, dw1j, dw2j, dh, rm, NEED_DH: tl.constexpr, NEED_DW: tl.constexpr):
        z = tl.dot(h, tl.trans(w1j))
        a, gp = _g25_gelu_exact_fwd_bwd(z)
        da = tl.dot(dy, w2j)
        dz_q = tl.where(rm[:, None], da * gp, 0.0).to(h.dtype)
        if NEED_DW:
            a_q = tl.where(rm[:, None], a, 0.0).to(h.dtype)
            dw2j = tl.dot(tl.trans(dy), a_q, dw2j)
            dw1j = tl.dot(tl.trans(dz_q), h, dw1j)
        if NEED_DH:
            dh = tl.dot(dz_q, w1j, dh)
        return dw1j, dw2j, dh

    @triton.jit(do_not_specialize=("NUM_CTAS",))
    def _g25_cnx64_bwd_kernel(
        h_ptr, dy_ptr, w1_ptr, w2_ptr, dh_ptr, dw1p_ptr, dw2p_ptr, M, NUM_CTAS,
        C: tl.constexpr, MID: tl.constexpr, BM: tl.constexpr,
        NEED_DH: tl.constexpr, NEED_DW: tl.constexpr, PREFETCH: tl.constexpr,
    ):
        HM: tl.constexpr = MID // 2
        pid = tl.program_id(0)
        M64 = tl.full((), M, tl.int64)
        oc = tl.arange(0, C)
        ok = tl.arange(0, HM)
        w1a = tl.load(w1_ptr + ok[:, None] * C + oc[None, :])
        w1b = tl.load(w1_ptr + (HM + ok)[:, None] * C + oc[None, :])
        w2a = tl.load(w2_ptr + oc[:, None] * MID + ok[None, :])
        w2b = tl.load(w2_ptr + oc[:, None] * MID + (HM + ok)[None, :])
        dw1a = tl.zeros([HM, C], dtype=tl.float32)
        dw1b = tl.zeros([HM, C], dtype=tl.float32)
        dw2a = tl.zeros([C, HM], dtype=tl.float32)
        dw2b = tl.zeros([C, HM], dtype=tl.float32)
        ntiles = tl.cdiv(M64, BM).to(tl.int32)
        rloc = tl.arange(0, BM).to(tl.int64)
        offs = rloc[:, None] * C + oc[None, :]
        if PREFETCH:
            pid64 = pid.to(tl.int64)
            rm0 = (pid64 * BM + rloc) < M64
            h_n = tl.load(h_ptr + pid64 * BM * C + offs, mask=rm0[:, None], other=0.0)
            dy_n = tl.load(dy_ptr + pid64 * BM * C + offs, mask=rm0[:, None], other=0.0)
        for tile in tl.range(pid, ntiles, NUM_CTAS, num_stages=1):
            t64 = tile.to(tl.int64)
            base = t64 * BM * C
            rm = (t64 * BM + rloc) < M64
            if PREFETCH:
                h = h_n
                dy = dy_n
                nt64 = t64 + NUM_CTAS
                rmn = (nt64 * BM + rloc) < M64
                h_n = tl.load(h_ptr + nt64 * BM * C + offs, mask=rmn[:, None], other=0.0)
                dy_n = tl.load(dy_ptr + nt64 * BM * C + offs, mask=rmn[:, None], other=0.0)
            else:
                h = tl.load(h_ptr + base + offs, mask=rm[:, None], other=0.0)
                dy = tl.load(dy_ptr + base + offs, mask=rm[:, None], other=0.0)
            dh = tl.zeros([BM, C], dtype=tl.float32)
            dw1a, dw2a, dh = _g25_cnx64_bwd_half(h, dy, w1a, w2a, dw1a, dw2a, dh, rm, NEED_DH, NEED_DW)
            dw1b, dw2b, dh = _g25_cnx64_bwd_half(h, dy, w1b, w2b, dw1b, dw2b, dh, rm, NEED_DH, NEED_DW)
            if NEED_DH:
                tl.store(dh_ptr + base + offs, dh, mask=rm[:, None])
        if NEED_DW:
            p1 = dw1p_ptr + pid.to(tl.int64) * MID * C
            tl.store(p1 + ok[:, None] * C + oc[None, :], dw1a)
            tl.store(p1 + (HM + ok)[:, None] * C + oc[None, :], dw1b)
            p2 = dw2p_ptr + pid.to(tl.int64) * C * MID
            tl.store(p2 + oc[:, None] * MID + ok[None, :], dw2a)
            tl.store(p2 + oc[:, None] * MID + (HM + ok)[None, :], dw2b)

    @triton.jit(do_not_specialize=("NP",))
    def _g25_cnx_reduce_2w_kernel(
        p1_ptr, p2_ptr, o1_ptr, o2_ptr, NP,
        NE: tl.constexpr, BLOCK: tl.constexpr, RP: tl.constexpr,
    ):
        pid = tl.program_id(0)
        which = tl.program_id(1)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        em = offs < NE
        acc = tl.zeros([RP, BLOCK], dtype=tl.float32)
        src = p1_ptr if which == 0 else p2_ptr
        for p0 in range(0, NP, RP):
            rows = p0 + tl.arange(0, RP)
            m = (rows < NP)[:, None] & em[None, :]
            acc += tl.load(src + rows[:, None].to(tl.int64) * NE + offs[None, :], mask=m, other=0.0)
        out = tl.sum(acc, axis=0)
        if which == 0:
            tl.store(o1_ptr + offs, out, mask=em)
        else:
            tl.store(o2_ptr + offs, out, mask=em)

    # --- 3b. 0-SMEM Vectorized Fast-Erf / Tanh GELU 1D Kernels for Wide PW-MLP ---

    @triton.jit
    def _g25_fast_gelu_fwd_1d_kernel(z_ptr, a_ptr, N_EL, BLOCK: tl.constexpr, MODE: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = offs < N_EL
        z = tl.load(z_ptr + offs, mask=m, other=0.0).to(tl.float32)
        if MODE == 1:
            a = _g25_gelu_exact_fwd(z)
        else:
            a, _gp = _g25_gelu_tanh_fwd_bwd(z)
        tl.store(a_ptr + offs, a, mask=m)

    @triton.jit
    def _g25_fast_gelu_bwd_1d_kernel(da_ptr, z_ptr, dz_ptr, N_EL, BLOCK: tl.constexpr, MODE: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = offs < N_EL
        da = tl.load(da_ptr + offs, mask=m, other=0.0).to(tl.float32)
        z = tl.load(z_ptr + offs, mask=m, other=0.0).to(tl.float32)
        if MODE == 1:
            _a, gp = _g25_gelu_exact_fwd_bwd(z)
        else:
            _a, gp = _g25_gelu_tanh_fwd_bwd(z)
        tl.store(dz_ptr + offs, da * gp, mask=m)


def _can_use_cnx64(h: torch.Tensor, comp_dt: torch.dtype, C: int, MID: int, M: Any, gelu_mode: int) -> bool:
    return bool(
        _HAS_TRITON
        and h.is_cuda
        and comp_dt in (torch.bfloat16, torch.float16)
        and (C, MID) in _CNX64_C_MID
        and gelu_mode == _GELU_EXACT
        and M >= 64
        and M <= _MAX_TRITON_M
        and (M % 16 == 0)
    )


def _validate_cnx_pw_inputs(
    h: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    x: torch.Tensor | None = None,
    dy: torch.Tensor | None = None,
    z2: torch.Tensor | None = None,
) -> tuple[Any, Any, Any, Any, Any]:
    if h.ndim != 4:
        raise ValueError(f"Expected 4D h (N, C, H, W), got {tuple(h.shape)}")
    N, C, H, W = h.shape
    if x is not None:
        if x.ndim != 4 or tuple(x.shape) != (N, C, H, W):
            raise ValueError(f"Expected matching 4D x ({N}, {C}, {H}, {W}), got {tuple(x.shape)}")
        if x.device != h.device:
            raise ValueError(f"Device mismatch in ConvNeXt PW: h={h.device}, x={x.device}")
    if w1.ndim != 4 or tuple(w1.shape[1:]) != (C, 1, 1):
        raise ValueError(f"Expected w1 shape (MID, {C}, 1, 1), got {tuple(w1.shape)}")
    MID = w1.shape[0]
    if w2.ndim != 4 or tuple(w2.shape) != (C, MID, 1, 1):
        raise ValueError(f"Expected w2 shape ({C}, {MID}, 1, 1), got {tuple(w2.shape)}")
    if w1.device != h.device or w2.device != h.device:
        raise ValueError(f"Device mismatch in ConvNeXt PW: h={h.device}, w1={w1.device}, w2={w2.device}")
    if dy is not None:
        if dy.ndim != 4 or tuple(dy.shape) != (N, C, H, W):
            raise ValueError(f"Expected dy shape ({N}, {C}, {H}, {W}), got {tuple(dy.shape)}")
        if dy.device != h.device:
            raise ValueError(f"Device mismatch in ConvNeXt PW bwd: dy={dy.device}, h={h.device}")
    M = N * H * W
    if z2 is not None:
        if z2.ndim != 2 or tuple(z2.shape) != (M, MID) or z2.device != h.device:
            raise ValueError(f"Expected z2 shape ({M}, {MID}) on {h.device}, got {tuple(z2.shape)} on {z2.device}")
    return N, C, H, W, MID


@torch.library.custom_op("g25_sm103::cnx64_pw_mlp_resid_fwd", mutates_args=())
def _cnx64_fwd_op(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    Ns, Cs, Hs, Ws, MIDs = _validate_cnx_pw_inputs(h, w1, w2, x=x)
    N, C, H, W, MID = int(Ns), int(Cs), int(Hs), int(Ws), int(MIDs)
    comp_dt = _resolve_compute_dtype(h)
    is_cl = _is_cl_4d(h)
    M = N * H * W
    if M == 0 or C == 0:
        return _empty_4d_layout((N, C, H, W), h.device, comp_dt, is_cl)
    if MID == 0:
        xc = _mat_triton(x)
        return _match_4d_layout((xc if xc.dtype == comp_dt else xc.to(dtype=comp_dt)).clone(), is_cl)
    h = _mat_triton(h)
    x = _mat_triton(x)
    w1 = _mat_triton(w1)
    w2 = _mat_triton(w2)
    hc = h if h.dtype == comp_dt else h.to(dtype=comp_dt)
    xc = x if x.dtype == comp_dt else x.to(dtype=comp_dt)
    w1_dt = w1 if w1.dtype == comp_dt else w1.to(dtype=comp_dt)
    w2_dt = w2 if w2.dtype == comp_dt else w2.to(dtype=comp_dt)
    if not _can_use_cnx64(h, comp_dt, C, MID, M, _GELU_EXACT):
        return convnext_pw_mlp_resid_reference(hc, xc, w1_dt, w2_dt, gelu_approximate="none")

    h2 = _nhwc_2d(hc)
    x2 = _nhwc_2d(xc)
    w1c = w1_dt.reshape(MID, C)
    if not w1c.is_contiguous():
        w1c = w1c.contiguous()
    w2c = w2_dt.reshape(C, MID)
    if not w2c.is_contiguous():
        w2c = w2c.contiguous()
    y2 = torch.empty((M, C), device=h.device, dtype=comp_dt)
    BM = 64
    nct = min(triton.cdiv(M, BM), 2 * _num_sms(h.device))
    with torch.cuda.device(h.device):
        _g25_cnx64_fwd_kernel[(nct,)](
            h2, x2, w1c, w2c, y2, M, nct, C=C, MID=MID, BM=BM, PREFETCH=(M > nct * BM), num_warps=8, maxnreg=128
        )
    return _2d_to_4d(y2, N, C, H, W, is_cl)


@_cnx64_fwd_op.register_fake
def _cnx64_fwd_fake(h: torch.Tensor, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    N, C, H, W, _MID = _validate_cnx_pw_inputs(h, w1, w2, x=x)
    return _empty_4d_layout((N, C, H, W), h.device, _resolve_compute_dtype(h), _is_cl_4d(h))


@torch.library.custom_op("g25_sm103::cnx64_pw_mlp_resid_bwd", mutates_args=())
def _cnx64_bwd_op(
    dy: torch.Tensor,
    h: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    need_dh: bool,
    need_dw1: bool,
    need_dw2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    Ns, Cs, Hs, Ws, MIDs = _validate_cnx_pw_inputs(h, w1, w2, dy=dy)
    N, C, H, W, MID = int(Ns), int(Cs), int(Hs), int(Ws), int(MIDs)
    is_cl = _is_cl_4d(h)
    M = N * H * W
    need_dw = bool(need_dw1 or need_dw2)
    if M == 0 or C == 0 or MID == 0 or not (need_dh or need_dw):
        dh_e = _match_4d_layout(torch.zeros_like(h), is_cl) if need_dh else torch.empty((0,), device=h.device, dtype=h.dtype)
        dw1_e = _match_1x1_weight_grad(torch.zeros((MID, C), device=h.device, dtype=w1.dtype), w1) if need_dw1 else torch.empty((0,), device=h.device, dtype=w1.dtype)
        dw2_e = _match_1x1_weight_grad(torch.zeros((C, MID), device=h.device, dtype=w2.dtype), w2) if need_dw2 else torch.empty((0,), device=h.device, dtype=w2.dtype)
        return dh_e, dw1_e, dw2_e

    dy = _mat_triton(dy)
    h = _mat_triton(h)
    w1 = _mat_triton(w1)
    w2 = _mat_triton(w2)
    fwd_dt = h.dtype
    comp_dt = h.dtype if h.dtype in (torch.bfloat16, torch.float16) else dy.dtype
    if not _can_use_cnx64(h, comp_dt, C, MID, M, _GELU_EXACT) or h.dtype == torch.float64 or dy.dtype == torch.float64:
        acc_dt = torch.float64 if (h.dtype == torch.float64 or dy.dtype == torch.float64) else torch.float32
        w1_c = w1 if w1.dtype == fwd_dt else w1.to(dtype=fwd_dt)
        w2_c = w2 if w2.dtype == fwd_dt else w2.to(dtype=fwd_dt)
        dy_c = dy if (dy.dtype == fwd_dt or dy.dtype == torch.float64) else dy.to(dtype=fwd_dt)
        h2_f = _nhwc_2d(h).to(dtype=acc_dt)
        dy2_f = _nhwc_2d(dy_c).to(dtype=acc_dt)
        w1_f = w1_c.reshape(MID, C).to(dtype=acc_dt)
        w2_f = w2_c.reshape(C, MID).to(dtype=acc_dt)
        z = h2_f @ w1_f.t()
        dw2_out = _match_1x1_weight_grad(dy2_f.t() @ F.gelu(z, approximate="none"), w2) if need_dw2 else torch.empty((0,), device=h.device, dtype=w2.dtype)
        if need_dh or need_dw1:
            cdf = 0.5 * (1.0 + torch.erf(z * 0.7071067811865476))
            pdf = 0.3989422804014327 * torch.exp(-0.5 * z * z)
            dz = (dy2_f @ w2_f) * (cdf + z * pdf)
            dh_out = _2d_to_4d((dz @ w1_f).to(dtype=h.dtype), N, C, H, W, is_cl) if need_dh else torch.empty((0,), device=h.device, dtype=h.dtype)
            dw1_out = _match_1x1_weight_grad(dz.t() @ h2_f, w1) if need_dw1 else torch.empty((0,), device=h.device, dtype=w1.dtype)
        else:
            dh_out = torch.empty((0,), device=h.device, dtype=h.dtype)
            dw1_out = torch.empty((0,), device=h.device, dtype=w1.dtype)
        return dh_out, dw1_out, dw2_out

    h2 = _nhwc_2d(h if h.dtype == comp_dt else h.to(dtype=comp_dt))
    dy2 = _nhwc_2d(dy if dy.dtype == comp_dt else dy.to(dtype=comp_dt))
    w1c = (w1 if w1.dtype == comp_dt else w1.to(dtype=comp_dt)).reshape(MID, C)
    if not w1c.is_contiguous():
        w1c = w1c.contiguous()
    w2c = (w2 if w2.dtype == comp_dt else w2.to(dtype=comp_dt)).reshape(C, MID)
    if not w2c.is_contiguous():
        w2c = w2c.contiguous()
    BM = 64
    nct = min(triton.cdiv(M, BM), 2 * _num_sms(h.device))
    dh2 = torch.empty((M, C), device=h.device, dtype=h.dtype) if need_dh else torch.empty((1,), device=h.device, dtype=h.dtype)
    NE = MID * C
    p1 = torch.empty((nct, NE), device=h.device, dtype=torch.float32) if need_dw else torch.empty((1,), device=h.device, dtype=torch.float32)
    p2 = torch.empty((nct, NE), device=h.device, dtype=torch.float32) if need_dw else torch.empty((1,), device=h.device, dtype=torch.float32)

    with torch.cuda.device(h.device):
        _g25_cnx64_bwd_kernel[(nct,)](
            h2, dy2, w1c, w2c, dh2, p1, p2, M, nct,
            C=C, MID=MID, BM=BM, NEED_DH=bool(need_dh), NEED_DW=need_dw,
            PREFETCH=(M > nct * BM), num_warps=4, maxnreg=255,
        )
        if need_dw:
            o1 = torch.empty((MID, C), device=h.device, dtype=w1.dtype)
            o2 = torch.empty((C, MID), device=h.device, dtype=w2.dtype)
            _g25_cnx_reduce_2w_kernel[(triton.cdiv(NE, 256), 2)](
                p1, p2, o1, o2, nct, NE=NE, BLOCK=256, RP=16, num_warps=4, maxnreg=128
            )

    dh_out = _2d_to_4d(dh2, N, C, H, W, is_cl) if need_dh else torch.empty((0,), device=h.device, dtype=h.dtype)
    dw1_out = _match_1x1_weight_grad(o1, w1) if need_dw1 else torch.empty((0,), device=h.device, dtype=w1.dtype)
    dw2_out = _match_1x1_weight_grad(o2, w2) if need_dw2 else torch.empty((0,), device=h.device, dtype=w2.dtype)
    return dh_out, dw1_out, dw2_out


@_cnx64_bwd_op.register_fake
def _cnx64_bwd_fake(
    dy: torch.Tensor,
    h: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    need_dh: bool,
    need_dw1: bool,
    need_dw2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W, _MID = _validate_cnx_pw_inputs(h, w1, w2, dy=dy)
    dh = _empty_4d_layout((N, C, H, W), h.device, h.dtype, _is_cl_4d(h)) if need_dh else torch.empty((0,), device=h.device, dtype=h.dtype)
    dw1 = _fake_match_weight_grad(w1) if need_dw1 else torch.empty((0,), device=h.device, dtype=w1.dtype)
    dw2 = _fake_match_weight_grad(w2) if need_dw2 else torch.empty((0,), device=h.device, dtype=w2.dtype)
    return dh, dw1, dw2


def _cnx64_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    h, x, w1, w2 = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(h, w1, w2)
    ctx.x_dtype = x.dtype
    ctx.x_is_cl = _is_cl_4d(x)


def _cnx64_autograd_bwd(ctx: Any, dy: torch.Tensor | None) -> tuple[Any, Any, Any, Any]:
    if dy is None:
        return None, None, None, None
    h, w1, w2 = ctx.saved_tensors
    ndh = bool(ctx.needs_input_grad[0])
    ndx = bool(ctx.needs_input_grad[1])
    ndw1 = bool(ctx.needs_input_grad[2])
    ndw2 = bool(ctx.needs_input_grad[3])
    dh = dw1 = dw2 = None
    if ndh or ndw1 or ndw2:
        dh_t, dw1_t, dw2_t = _cnx64_bwd_op(dy, h, w1, w2, ndh, ndw1, ndw2)
        dh = dh_t if ndh else None
        dw1 = dw1_t if ndw1 else None
        dw2 = dw2_t if ndw2 else None
    dx = None
    if ndx:
        dx_raw = dy if dy.dtype == ctx.x_dtype else dy.to(dtype=ctx.x_dtype)
        mf_x = torch.channels_last if ctx.x_is_cl else torch.contiguous_format
        dx = dx_raw if (_is_cl_4d(dx_raw) == ctx.x_is_cl and dx_raw.is_contiguous(memory_format=mf_x)) else dx_raw.contiguous(memory_format=mf_x)
    return dh, dx, dw1, dw2


_cnx64_fwd_op.register_autograd(_cnx64_autograd_bwd, setup_context=_cnx64_setup)


def _cnx64_fwd_autocast(h: torch.Tensor, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    dt = _resolve_compute_dtype(h)
    with _disable_all_autocast():
        return _cnx64_fwd_op(
            h if h.dtype == dt else h.to(dtype=dt),
            x if x.dtype == dt else x.to(dtype=dt),
            w1 if w1.dtype == dt else w1.to(dtype=dt),
            w2 if w2.dtype == dt else w2.to(dtype=dt),
        )


def _cnx64_bwd_autocast(
    dy: torch.Tensor, h: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    need_dh: bool, need_dw1: bool, need_dw2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with _disable_all_autocast():
        return _cnx64_bwd_op(dy, h, w1, w2, need_dh, need_dw1, need_dw2)


for _ac_key in ("AutocastCUDA", "AutocastCPU"):
    _G25_AUTOCAST_LIB.impl("cnx64_pw_mlp_resid_fwd", _cnx64_fwd_autocast, _ac_key)
    _G25_AUTOCAST_LIB.impl("cnx64_pw_mlp_resid_bwd", _cnx64_bwd_autocast, _ac_key)


# --- 3c. Wide ConvNeXt PW-MLP + Resid (`C in {128, 256}`): nvjet_sm103 mm + 0-SMEM fast-erf GELU + beta=1 addmm ---


@torch.library.custom_op("g25_sm103::cnx_wide_pw_mlp_resid_fwd", mutates_args=())
def _cnx_wide_fwd_op(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    gm = _validate_gelu_mode(gelu_mode)
    Ns, Cs, Hs, Ws, MIDs = _validate_cnx_pw_inputs(h, w1, w2, x=x)
    N, C, H, W, MID = int(Ns), int(Cs), int(Hs), int(Ws), int(MIDs)
    comp_dt = _resolve_compute_dtype(h)
    is_cl = _is_cl_4d(h)
    M = N * H * W
    if M == 0:
        return (
            _empty_4d_layout((N, C, H, W), h.device, comp_dt, is_cl),
            torch.empty((0, MID), device=h.device, dtype=comp_dt),
        )
    if C == 0 or MID == 0:
        xc = _mat_triton(x)
        xc = xc if xc.dtype == comp_dt else xc.to(dtype=comp_dt)
        return (
            _match_4d_layout(xc.clone(), is_cl),
            torch.zeros((M, MID), device=h.device, dtype=comp_dt),
        )

    h = _mat_triton(h)
    x = _mat_triton(x)
    w1 = _mat_triton(w1)
    w2 = _mat_triton(w2)
    approx = "tanh" if gm == _GELU_TANH else "none"
    hc = h if h.dtype == comp_dt else h.to(dtype=comp_dt)
    xc = x if x.dtype == comp_dt else x.to(dtype=comp_dt)
    w1c = (w1 if w1.dtype == comp_dt else w1.to(dtype=comp_dt)).reshape(MID, C)
    if not w1c.is_contiguous():
        w1c = w1c.contiguous()
    w2c = (w2 if w2.dtype == comp_dt else w2.to(dtype=comp_dt)).reshape(C, MID)
    if not w2c.is_contiguous():
        w2c = w2c.contiguous()

    h2 = _nhwc_2d(hc)
    x2 = _nhwc_2d(xc)
    if hc.is_cuda and _HAS_TRITON and comp_dt in (torch.bfloat16, torch.float16, torch.float32):
        with torch.cuda.device(hc.device):
            z2 = torch.mm(h2, w1c.t())
            a2 = torch.empty_like(z2)
            nel = z2.numel()
            _g25_fast_gelu_fwd_1d_kernel[(triton.cdiv(nel, 2048),)](
                z2, a2, nel, BLOCK=2048, MODE=gm, num_warps=4, maxnreg=128
            )
            y2 = torch.addmm(x2, a2, w2c.t())
            del a2
    else:
        acc_dt = torch.float64 if comp_dt == torch.float64 else torch.float32
        z2 = _canon_contig((h2.to(acc_dt) @ w1c.to(acc_dt).t()).to(comp_dt))
        a2 = F.gelu(z2.to(acc_dt), approximate=approx)
        y2 = (x2.to(acc_dt) + a2 @ w2c.to(acc_dt).t()).to(comp_dt)
        del a2
    return _2d_to_4d(y2, N, C, H, W, is_cl), _canon_contig(z2)


@_cnx_wide_fwd_op.register_fake
def _cnx_wide_fwd_fake(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_mode: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_gelu_mode(gelu_mode)
    N, C, H, W, MID = _validate_cnx_pw_inputs(h, w1, w2, x=x)
    comp_dt = _resolve_compute_dtype(h)
    M = N * H * W
    return (
        _empty_4d_layout((N, C, H, W), h.device, comp_dt, _is_cl_4d(h)),
        torch.empty((M, MID), device=h.device, dtype=comp_dt),
    )


@torch.library.custom_op("g25_sm103::cnx_wide_pw_mlp_resid_bwd", mutates_args=())
def _cnx_wide_bwd_op(
    dy: torch.Tensor,
    h: torch.Tensor,
    z2: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_mode: int,
    need_dh: bool,
    need_dw1: bool,
    need_dw2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gm = _validate_gelu_mode(gelu_mode)
    Ns, Cs, Hs, Ws, MIDs = _validate_cnx_pw_inputs(h, w1, w2, dy=dy, z2=z2)
    N, C, H, W, MID = int(Ns), int(Cs), int(Hs), int(Ws), int(MIDs)
    is_cl = _is_cl_4d(h)
    M = N * H * W
    if M == 0 or C == 0 or MID == 0 or not (need_dh or need_dw1 or need_dw2):
        dh_e = _match_4d_layout(torch.zeros_like(h), is_cl) if need_dh else torch.empty((0,), device=h.device, dtype=h.dtype)
        dw1_e = _match_1x1_weight_grad(torch.zeros((MID, C), device=h.device, dtype=w1.dtype), w1) if need_dw1 else torch.empty((0,), device=h.device, dtype=w1.dtype)
        dw2_e = _match_1x1_weight_grad(torch.zeros((C, MID), device=h.device, dtype=w2.dtype), w2) if need_dw2 else torch.empty((0,), device=h.device, dtype=w2.dtype)
        return dh_e, dw1_e, dw2_e

    dy = _mat_triton(dy)
    h = _mat_triton(h)
    z2 = _mat_triton(z2)
    w1 = _mat_triton(w1)
    w2 = _mat_triton(w2)
    comp_dt = z2.dtype if z2.dtype in (torch.bfloat16, torch.float16, torch.float32) else dy.dtype
    if (
        h.is_cuda
        and _HAS_TRITON
        and comp_dt in (torch.bfloat16, torch.float16, torch.float32)
        and h.dtype != torch.float64
        and dy.dtype != torch.float64
    ):
        dy2 = _nhwc_2d(dy if dy.dtype == comp_dt else dy.to(dtype=comp_dt))
        h2 = _nhwc_2d(h if h.dtype == comp_dt else h.to(dtype=comp_dt))
        z2c = (z2 if z2.dtype == comp_dt else z2.to(dtype=comp_dt)).contiguous()
        w1c = (w1 if w1.dtype == comp_dt else w1.to(dtype=comp_dt)).reshape(MID, C)
        if not w1c.is_contiguous():
            w1c = w1c.contiguous()
        w2c = (w2 if w2.dtype == comp_dt else w2.to(dtype=comp_dt)).reshape(C, MID)
        if not w2c.is_contiguous():
            w2c = w2c.contiguous()

        nel = z2c.numel()
        with torch.cuda.device(h.device):
            if need_dw2:
                a2_tmp = torch.empty_like(z2c)
                _g25_fast_gelu_fwd_1d_kernel[(triton.cdiv(nel, 2048),)](
                    z2c, a2_tmp, nel, BLOCK=2048, MODE=gm, num_warps=4, maxnreg=128
                )
                dw2_out = _match_1x1_weight_grad(torch.mm(dy2.t(), a2_tmp), w2)
                del a2_tmp
            else:
                dw2_out = torch.empty((0,), device=h.device, dtype=w2.dtype)
            if need_dh or need_dw1:
                da2 = torch.mm(dy2, w2c)
                _g25_fast_gelu_bwd_1d_kernel[(triton.cdiv(nel, 2048),)](
                    da2, z2c, da2, nel, BLOCK=2048, MODE=gm, num_warps=4, maxnreg=128
                )
                if need_dh:
                    dh2 = torch.mm(da2, w1c)
                    dh_out = _2d_to_4d(dh2 if dh2.dtype == h.dtype else dh2.to(dtype=h.dtype), N, C, H, W, is_cl)
                else:
                    dh_out = torch.empty((0,), device=h.device, dtype=h.dtype)
                dw1_out = _match_1x1_weight_grad(torch.mm(da2.t(), h2), w1) if need_dw1 else torch.empty((0,), device=h.device, dtype=w1.dtype)
            else:
                dh_out = torch.empty((0,), device=h.device, dtype=h.dtype)
                dw1_out = torch.empty((0,), device=h.device, dtype=w1.dtype)
        return dh_out, dw1_out, dw2_out

    acc_dt = torch.float64 if (h.dtype == torch.float64 or dy.dtype == torch.float64 or z2.dtype == torch.float64) else torch.float32
    approx = "tanh" if gm == _GELU_TANH else "none"
    fwd_dt = z2.dtype
    dy_c = dy if (dy.dtype == fwd_dt or dy.dtype == torch.float64) else dy.to(dtype=fwd_dt)
    h_c = h if h.dtype == fwd_dt else h.to(dtype=fwd_dt)
    w1_c = w1 if w1.dtype == fwd_dt else w1.to(dtype=fwd_dt)
    w2_c = w2 if w2.dtype == fwd_dt else w2.to(dtype=fwd_dt)
    dy2_f = _nhwc_2d(dy_c).to(dtype=acc_dt)
    h2_f = _nhwc_2d(h_c).to(dtype=acc_dt)
    z_f = z2.to(dtype=acc_dt)
    w1_f = w1_c.reshape(MID, C).to(dtype=acc_dt)
    w2_f = w2_c.reshape(C, MID).to(dtype=acc_dt)
    if need_dw2:
        a_f = F.gelu(z_f, approximate=approx)
        dw2_out = _match_1x1_weight_grad(dy2_f.t() @ a_f, w2)
    else:
        dw2_out = torch.empty((0,), device=h.device, dtype=w2.dtype)
    if need_dh or need_dw1:
        if gm == _GELU_TANH:
            k0, k1 = 0.7978845608028654, 0.044715
            u = k0 * (z_f + k1 * z_f * z_f * z_f)
            th = torch.tanh(u)
            gp = 0.5 * (1.0 + th) + 0.5 * z_f * (1.0 - th * th) * k0 * (1.0 + 3.0 * k1 * z_f * z_f)
        else:
            cdf = 0.5 * (1.0 + torch.erf(z_f * 0.7071067811865476))
            pdf = 0.3989422804014327 * torch.exp(-0.5 * z_f * z_f)
            gp = cdf + z_f * pdf
        dz = (dy2_f @ w2_f) * gp
        dh_out = _2d_to_4d((dz @ w1_f).to(dtype=h.dtype), N, C, H, W, is_cl) if need_dh else torch.empty((0,), device=h.device, dtype=h.dtype)
        dw1_out = _match_1x1_weight_grad(dz.t() @ h2_f, w1) if need_dw1 else torch.empty((0,), device=h.device, dtype=w1.dtype)
    else:
        dh_out = torch.empty((0,), device=h.device, dtype=h.dtype)
        dw1_out = torch.empty((0,), device=h.device, dtype=w1.dtype)
    return dh_out, dw1_out, dw2_out


@_cnx_wide_bwd_op.register_fake
def _cnx_wide_bwd_fake(
    dy: torch.Tensor,
    h: torch.Tensor,
    z2: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_mode: int,
    need_dh: bool,
    need_dw1: bool,
    need_dw2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _validate_gelu_mode(gelu_mode)
    N, C, H, W, _MID = _validate_cnx_pw_inputs(h, w1, w2, dy=dy, z2=z2)
    dh = _empty_4d_layout((N, C, H, W), h.device, h.dtype, _is_cl_4d(h)) if need_dh else torch.empty((0,), device=h.device, dtype=h.dtype)
    dw1 = _fake_match_weight_grad(w1) if need_dw1 else torch.empty((0,), device=h.device, dtype=w1.dtype)
    dw2 = _fake_match_weight_grad(w2) if need_dw2 else torch.empty((0,), device=h.device, dtype=w2.dtype)
    return dh, dw1, dw2


def _cnx_wide_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    h, x, w1, w2, gelu_mode = inputs
    _y, z2 = output
    ctx.mark_non_differentiable(z2)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(h, z2, w1, w2)
    ctx.gelu_mode = int(gelu_mode)
    ctx.x_dtype = x.dtype
    ctx.x_is_cl = _is_cl_4d(x)


def _cnx_wide_autograd_bwd(
    ctx: Any, dy: torch.Tensor | None, _dz: torch.Tensor | None
) -> tuple[Any, Any, Any, Any, None]:
    if dy is None:
        return None, None, None, None, None
    h, z2, w1, w2 = ctx.saved_tensors
    ndh = bool(ctx.needs_input_grad[0])
    ndx = bool(ctx.needs_input_grad[1])
    ndw1 = bool(ctx.needs_input_grad[2])
    ndw2 = bool(ctx.needs_input_grad[3])
    dh = dw1 = dw2 = None
    if ndh or ndw1 or ndw2:
        dh_t, dw1_t, dw2_t = _cnx_wide_bwd_op(dy, h, z2, w1, w2, ctx.gelu_mode, ndh, ndw1, ndw2)
        dh = dh_t if ndh else None
        dw1 = dw1_t if ndw1 else None
        dw2 = dw2_t if ndw2 else None
    dx = None
    if ndx:
        dx_raw = dy if dy.dtype == ctx.x_dtype else dy.to(dtype=ctx.x_dtype)
        mf_x = torch.channels_last if ctx.x_is_cl else torch.contiguous_format
        dx = dx_raw if (_is_cl_4d(dx_raw) == ctx.x_is_cl and dx_raw.is_contiguous(memory_format=mf_x)) else dx_raw.contiguous(memory_format=mf_x)
    return dh, dx, dw1, dw2, None


_cnx_wide_fwd_op.register_autograd(_cnx_wide_autograd_bwd, setup_context=_cnx_wide_setup)


def _cnx_wide_fwd_autocast(
    h: torch.Tensor, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, gelu_mode: int
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = _resolve_compute_dtype(h)
    with _disable_all_autocast():
        return _cnx_wide_fwd_op(
            h if h.dtype == dt else h.to(dtype=dt),
            x if x.dtype == dt else x.to(dtype=dt),
            w1 if w1.dtype == dt else w1.to(dtype=dt),
            w2 if w2.dtype == dt else w2.to(dtype=dt),
            gelu_mode,
        )


def _cnx_wide_bwd_autocast(
    dy: torch.Tensor, h: torch.Tensor, z2: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    gelu_mode: int, need_dh: bool, need_dw1: bool, need_dw2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with _disable_all_autocast():
        return _cnx_wide_bwd_op(dy, h, z2, w1, w2, gelu_mode, need_dh, need_dw1, need_dw2)


for _ac_key in ("AutocastCUDA", "AutocastCPU"):
    _G25_AUTOCAST_LIB.impl("cnx_wide_pw_mlp_resid_fwd", _cnx_wide_fwd_autocast, _ac_key)
    _G25_AUTOCAST_LIB.impl("cnx_wide_pw_mlp_resid_bwd", _cnx_wide_bwd_autocast, _ac_key)


def g25_convnext_pw_mlp_resid(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    gelu_approximate: str = "none",
) -> torch.Tensor:
    """Unified `y = x + pw2(GELU(pw1(h)))` covering `C in {32, 64, 128, 256}` (and general fallback)."""
    N, C, H, W, MID = _validate_cnx_pw_inputs(h, w1, w2, x=x)
    gmode = _parse_gelu_mode(gelu_approximate)
    comp_dt = _resolve_compute_dtype(h)
    M = N * H * W
    if not isinstance(C, torch.SymInt) and not isinstance(MID, torch.SymInt) and _can_use_cnx64(h, comp_dt, int(C), int(MID), M, gmode):
        return _cnx64_fwd_op(h, x, w1, w2)
    return _cnx_wide_fwd_op(h, x, w1, w2, gmode)[0]


# =============================================================================
# 4. Patched Module Forwards (`DualPathS4PromptSkip`, `DecoderIterCorr2Pass`, `Conv2d(C,1,1)`, `ConvNeXtBlock2D`)
# =============================================================================


def _extract_unbound_prev(orig: nn.Module) -> tuple[bool, Any, Any, str]:
    """Return `(had_instance_fwd, raw_prev_fwd, unbound_prev_fn, prev_func_name)` without closing over `orig`!

    Using an unbound `unbound_prev_fn(self_mod, *args, **kwargs)` ensures `copy.deepcopy(patched_mod)` invokes the
    copied module's own weights (`self_mod`) rather than aliasing `orig`'s bound `self`.
    """
    had_f = "forward" in orig.__dict__
    if not had_f:
        cls_f = type(orig).forward
        return False, None, cls_f, getattr(cls_f, "__name__", "")
    raw_f = orig.__dict__["forward"]
    if isinstance(raw_f, types.MethodType) and raw_f.__self__ is orig:
        fn = raw_f.__func__
        return True, raw_f, fn, getattr(fn, "__name__", "")
    orig_id = id(orig)
    fname = getattr(raw_f, "__name__", "")

    def _unbound_custom(self_m: nn.Module, *a: Any, **kw: Any) -> Any:
        if id(self_m) == orig_id:
            return raw_f(*a, **kw)
        return type(self_m).forward(self_m, *a, **kw)

    return True, raw_f, _unbound_custom, fname


def _make_s4_prompt_skip_forward(slot_state: list[Any]) -> Any:
    def _g25_s4_prompt_skip_forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
        prev_fn = slot_state[0]
        if not slot_state[1]:
            return prev_fn(self, *args, **kwargs)
        if len(args) == 4 and not kwargs:
            f_s4, prompt_mask, B, T = args
        else:
            try:
                f_s4 = kwargs["f_s4"] if "f_s4" in kwargs else args[0]
                prompt_mask = kwargs["prompt_mask"] if "prompt_mask" in kwargs else args[1]
                B = kwargs["B"] if "B" in kwargs else args[2]
                T = kwargs["T"] if "T" in kwargs else args[3]
            except (IndexError, KeyError):
                return prev_fn(self, *args, **kwargs)

        if (
            not isinstance(f_s4, torch.Tensor)
            or not isinstance(prompt_mask, torch.Tensor)
            or not f_s4.is_cuda
            or not prompt_mask.is_cuda
            or f_s4.ndim != 4
            or prompt_mask.ndim != 4
            or f_s4.dtype == torch.float64
            or int(B) <= 0
            or int(T) <= 0
            or int(f_s4.shape[0]) != int(B) * int(T)
            or _has_any_hooks(self, getattr(self, "sim_proj", None), getattr(self, "aff_fuse", None))
        ):
            return prev_fn(self, *args, **kwargs)

        from second_opt.vos.models import _extract_s4_fg_bg_masks

        Bi, Ti = int(B), int(T)
        H4, W4 = int(f_s4.shape[-2]), int(f_s4.shape[-1])
        out_dtype = _resolve_compute_dtype(f_s4)
        is_cl = _is_cl_4d(f_s4)
        m_fg, m_bg = _extract_s4_fg_bg_masks(prompt_mask, H4, W4)

        emb_raw = self.sim_proj(f_s4).to(dtype=out_dtype)  # type: ignore[operator]
        sim_dim = int(emb_raw.shape[1])
        emb_nhwc = emb_raw.permute(0, 2, 3, 1)
        if not emb_nhwc.is_contiguous():
            emb_nhwc = emb_nhwc.contiguous()

        inv_sqrt_d = 1.0 / math.sqrt(float(sim_dim))
        with torch.amp.autocast(device_type="cuda", enabled=False):
            emb_norm = F.rms_norm(emb_nhwc, (sim_dim,), None, 1e-12 / float(sim_dim)) * inv_sqrt_d
            emb_5d = emb_norm.view(Bi, Ti, H4, W4, sim_dim)
            e0_f = emb_5d[:, 0].float()
            m_fg_hw = m_fg[:, 0].unsqueeze(-1)
            m_bg_hw = m_bg[:, 0].unsqueeze(-1)
            fg_proto = F.normalize((e0_f * m_fg_hw).sum(dim=(1, 2)) / m_fg_hw.sum(dim=(1, 2)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
            bg_proto = F.normalize((e0_f * m_bg_hw).sum(dim=(1, 2)) / m_bg_hw.sum(dim=(1, 2)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)

            if sim_dim in _SUPPORTED_S4_C and _HAS_TRITON:
                aff = _s4_proto_aff_fwd_op(emb_5d, fg_proto, bg_proto, is_cl, _DTYPE_TO_CODE[out_dtype])
            else:
                ef_3d = emb_5d.float().reshape(Bi, Ti * H4 * W4, sim_dim)
                sims2 = chunked_bmm_split_m(ef_3d, torch.stack([fg_proto, bg_proto], dim=-1)).view(Bi, Ti, H4, W4, 2)
                sfg, sbg = sims2[..., 0], sims2[..., 1]
                if is_cl:
                    aff = torch.stack([sfg, sbg, sfg - sbg], dim=-1).reshape(Bi * Ti, H4, W4, 3).permute(0, 3, 1, 2).to(dtype=out_dtype)
                else:
                    aff = torch.stack([sfg, sbg, sfg - sbg], dim=2).reshape(Bi * Ti, 3, H4, W4).to(dtype=out_dtype)

        return f_s4 + self.aff_fuse(aff).to(dtype=f_s4.dtype)  # type: ignore[operator]

    return _g25_s4_prompt_skip_forward


def _make_iter_corr_forward(slot_state: list[Any], prev_was_g9: bool) -> Any:
    def _g25_iter_corr_forward(
        self: nn.Module,
        f4_1: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        occ_logits: torch.Tensor,
        *,
        B: int,
        T: int,
        ring_proto_fn: Any | None = None,
    ) -> Any:
        prev_fn = slot_state[0]
        if not slot_state[1]:
            kw0: dict[str, Any] = {"B": B, "T": T}
            if ring_proto_fn is not None:
                kw0["ring_proto_fn"] = ring_proto_fn
            return prev_fn(self, f4_1, prompt_mask, occ_logits, **kw0)
        fast_v2 = bool(getattr(self, "fast_v2", False))
        if (
            not isinstance(f4_1, torch.Tensor)
            or not f4_1.is_cuda
            or f4_1.ndim != 4
            or f4_1.dtype == torch.float64
            or int(B) <= 0
            or int(T) <= 0
            or int(f4_1.shape[0]) != int(B) * int(T)
            or (not fast_v2 and prev_was_g9)
            or _has_any_hooks(
                self,
                getattr(self, "pass1_mask_head", None),
                getattr(self, "unc_head", None),
                getattr(self, "s8_sem_proj", None),
                getattr(self, "adj_s8_conv", None),
                getattr(self, "adj_s8_mlp", None),
                getattr(self, "iter_fb_s4", None),
            )
        ):
            kw: dict[str, Any] = {"B": B, "T": T}
            if ring_proto_fn is not None:
                kw["ring_proto_fn"] = ring_proto_fn
            return prev_fn(self, f4_1, prompt_mask, occ_logits, **kw)

        from second_opt.vos.models import (
            _autocast_compute_dtype,
            _bilinear_keep_dtype,
            _dual_area_max_prompt,
            _extract_s4_fg_bg_masks,
            _get_corr_kernels,
            _get_fused_gn,
            _seq_forward_zero_cat,
            _spatial_grad_mag,
        )

        Bi, Ti = int(B), int(T)
        N, _, H4, W4 = (int(s) for s in f4_1.shape)
        comp_dtype = _autocast_compute_dtype(f4_1)
        f4_1_t = f4_1 if f4_1.dtype == comp_dtype else f4_1.to(dtype=comp_dtype)

        logits_s4_1 = self.pass1_mask_head(f4_1_t)  # type: ignore[operator]
        p1_raw = torch.sigmoid(logits_s4_1.detach().float())
        p1_ent = p1_raw * (1.0 - p1_raw)
        p1_grad = _spatial_grad_mag(p1_raw)
        if fast_v2:
            p_cues_8 = f4_1_t.new_zeros((N, 8, H4, W4))
            p_cues_8[:, 0:1] = p1_raw.to(dtype=comp_dtype)
            p_cues_8[:, 1:2] = p1_ent.to(dtype=comp_dtype)
            p_cues_8[:, 2:3] = p1_grad.to(dtype=comp_dtype)
            unc_logits_flat = _seq_forward_zero_cat(self.unc_head, f4_1_t, p_cues_8)
        else:
            p_cues_3 = torch.cat([p1_raw, p1_ent, p1_grad], dim=1).to(dtype=comp_dtype)
            unc_logits_flat = _seq_forward_zero_cat(self.unc_head, f4_1_t, p_cues_3)
        u1_raw = torch.sigmoid(unc_logits_flat.detach().float())

        occ_p = torch.sigmoid(occ_logits.detach().float()).view(Bi, Ti, 1, 1, 1)
        occ_1 = torch.cat([torch.ones_like(occ_p[:, :1]), occ_p[:, 1:]], dim=1) if Ti > 1 else torch.ones_like(occ_p)

        if prompt_mask is not None:
            m0_s4 = _dual_area_max_prompt(prompt_mask, H4, W4).float()[:, 0:1]
        else:
            m0_s4 = p1_raw.view(Bi, Ti, 1, H4, W4)[:, 0]

        p1_bt = p1_raw.view(Bi, Ti, 1, H4, W4)
        u1_bt = u1_raw.view(Bi, Ti, 1, H4, W4)
        if Ti > 1:
            p1_eff = torch.cat([m0_s4.unsqueeze(1), p1_bt[:, 1:]], dim=1)
            u1_eff = torch.cat([torch.zeros_like(u1_bt[:, :1]), u1_bt[:, 1:]], dim=1)
        else:
            p1_eff = m0_s4.unsqueeze(1)
            u1_eff = torch.zeros_like(u1_bt)

        sem_s8 = self.s8_sem_proj(f4_1_t)  # type: ignore[operator]
        H8, W8 = int(sem_s8.shape[-2]), int(sem_s8.shape[-1])
        c_corr = int(self.c_corr)  # type: ignore[arg-type]

        if prompt_mask is not None:
            m_fg0, m_bg0 = _extract_s4_fg_bg_masks(prompt_mask, H8, W8)
        else:
            m_fg0 = sem_s8.new_zeros((Bi, 1, H8, W8), dtype=torch.float32)
            m_bg0 = sem_s8.new_ones((Bi, 1, H8, W8), dtype=torch.float32)

        has_fg0 = m_fg0.sum(dim=(-2, -1), keepdim=True) > 0.5
        has_bg0 = m_bg0.sum(dim=(-2, -1), keepdim=True) > 0.5
        p1_s8 = F.interpolate(p1_eff.reshape(N, 1, H4, W4), size=(H8, W8), mode="area").view(Bi, Ti, 1, H8, W8)
        u1_s8 = F.interpolate(u1_eff.reshape(N, 1, H4, W4), size=(H8, W8), mode="area").view(Bi, Ti, 1, H8, W8)

        use_bf16_rms_proto = bool(sem_s8.is_cuda and comp_dtype in (torch.bfloat16, torch.float16))
        if use_bf16_rms_proto:
            sem_nhwc = sem_s8.permute(0, 2, 3, 1)
            if sem_nhwc.dtype != comp_dtype:
                sem_nhwc = sem_nhwc.to(dtype=comp_dtype)
            sem_nhwc = sem_nhwc.contiguous()
            with torch.amp.autocast(device_type="cuda", enabled=False):
                phi_bhwc = (
                    F.rms_norm(sem_nhwc, (c_corr,), eps=1e-12 / float(c_corr)) * (float(c_corr) ** -0.5)
                ).view(Bi, Ti, H8, W8, c_corr)
                phi_bhwc_f = phi_bhwc.float()

                m0_2 = torch.cat([m_fg0, m_bg0], dim=1).reshape(Bi, 2, H8 * W8)
                proto0_sum = chunked_bmm_split_k(m0_2, phi_bhwc_f[:, 0].reshape(Bi, H8 * W8, c_corr))
                e_fg0 = F.normalize(proto0_sum[:, 0] / m_fg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
                e_bg0 = F.normalize(proto0_sum[:, 1] / m_bg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
                z_aff = phi_bhwc_f.new_zeros((Bi, Ti, 1, H8, W8))

                if Ti > 1:
                    p1_rest = p1_s8[:, 1:]
                    cert_rest = 1.0 - u1_s8[:, 1:]
                    w_fg = p1_rest * cert_rest * occ_1[:, 1:]
                    p1_dil = F.max_pool2d(
                        p1_rest.reshape(Bi * (Ti - 1), 1, H8, W8), kernel_size=9, stride=1, padding=4
                    ).view(Bi, Ti - 1, 1, H8, W8)
                    w_bg = (p1_dil - p1_rest).clamp(0.0, 1.0) * cert_rest

                    fg_den = w_fg.sum(dim=(1, 3, 4))
                    bg_den = w_bg.sum(dim=(1, 3, 4))
                    has_fg_dyn = fg_den > 1e-3
                    has_bg_dyn = bg_den > 1e-3
                    w_dyn_2 = torch.cat([w_fg, w_bg], dim=2).permute(0, 2, 1, 3, 4).reshape(Bi, 2, (Ti - 1) * H8 * W8)
                    proto_dyn_sum = chunked_bmm_split_k(w_dyn_2, phi_bhwc_f[:, 1:].reshape(Bi, (Ti - 1) * H8 * W8, c_corr))
                    e_fg_dyn_raw = F.normalize(proto_dyn_sum[:, 0] / fg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
                    e_bg_dyn_raw = F.normalize(proto_dyn_sum[:, 1] / bg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
                    e_fg_dyn = torch.where(has_fg_dyn, e_fg_dyn_raw, e_fg0)
                    e_bg_dyn = torch.where(has_bg_dyn, e_bg_dyn_raw, e_bg0)
                    valid_fg_dyn = has_fg_dyn.view(Bi, 1, 1, 1, 1) | has_fg0.unsqueeze(1)
                    valid_bg_dyn = has_bg_dyn.view(Bi, 1, 1, 1, 1) | has_bg0.unsqueeze(1)

                    proto_mat = torch.stack([e_fg0, e_bg0, e_fg_dyn, e_bg_dyn], dim=2)
                    sims4 = chunked_bmm_split_m(phi_bhwc_f.reshape(Bi, Ti * H8 * W8, c_corr), proto_mat).view(Bi, Ti, H8, W8, 4)
                    sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims4[..., 0].unsqueeze(2), z_aff)
                    sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims4[..., 1].unsqueeze(2), z_aff)
                    sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
                    sim_fg_dyn = torch.where(valid_fg_dyn, sims4[..., 2].unsqueeze(2), z_aff)
                    sim_bg_dyn = torch.where(valid_bg_dyn, sims4[..., 3].unsqueeze(2), z_aff)
                    sim_diff_dyn = torch.where(valid_fg_dyn & valid_bg_dyn, sim_fg_dyn - sim_bg_dyn, z_aff)
                else:
                    proto_mat2 = torch.stack([e_fg0, e_bg0], dim=2)
                    sims2 = chunked_bmm_split_m(phi_bhwc_f.reshape(Bi, Ti * H8 * W8, c_corr), proto_mat2).view(Bi, Ti, H8, W8, 2)
                    sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims2[..., 0].unsqueeze(2), z_aff)
                    sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims2[..., 1].unsqueeze(2), z_aff)
                    sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
                    sim_fg_dyn, sim_bg_dyn, sim_diff_dyn = sim_fg0, sim_bg0, sim_diff0

                proto_aff_6 = (
                    torch.cat([sim_fg0, sim_bg0, sim_diff0, sim_fg_dyn, sim_bg_dyn, sim_diff_dyn], dim=2)
                    .reshape(N, 6, H8, W8)
                    .to(dtype=comp_dtype)
                )
        else:
            with torch.amp.autocast(device_type="cuda", enabled=False):
                phi_s8_f = F.normalize(sem_s8.float(), p=2.0, dim=1, eps=1e-6).view(Bi, Ti, c_corr, H8, W8)
                phi0 = phi_s8_f[:, 0]
                e_fg0 = F.normalize((phi0 * m_fg0).sum(dim=(-2, -1)) / m_fg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
                e_bg0 = F.normalize((phi0 * m_bg0).sum(dim=(-2, -1)) / m_bg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
                phi_bhwc_f = phi_s8_f.permute(0, 1, 3, 4, 2).contiguous()
                z_aff = phi_s8_f.new_zeros((Bi, Ti, 1, H8, W8))
                if Ti > 1:
                    p1_rest = p1_s8[:, 1:]
                    cert_rest = 1.0 - u1_s8[:, 1:]
                    w_fg = p1_rest * cert_rest * occ_1[:, 1:]
                    p1_dil = F.max_pool2d(
                        p1_rest.reshape(Bi * (Ti - 1), 1, H8, W8), kernel_size=9, stride=1, padding=4
                    ).view(Bi, Ti - 1, 1, H8, W8)
                    w_bg = (p1_dil - p1_rest).clamp(0.0, 1.0) * cert_rest
                    fg_den = w_fg.sum(dim=(1, 3, 4))
                    bg_den = w_bg.sum(dim=(1, 3, 4))
                    has_fg_dyn = fg_den > 1e-3
                    has_bg_dyn = bg_den > 1e-3
                    w_dyn_2 = torch.cat([w_fg, w_bg], dim=2).permute(0, 2, 1, 3, 4).reshape(Bi, 2, (Ti - 1) * H8 * W8)
                    proto_dyn_sum = chunked_bmm_split_k(w_dyn_2, phi_bhwc_f[:, 1:].reshape(Bi, (Ti - 1) * H8 * W8, c_corr))
                    e_fg_dyn_raw = F.normalize(proto_dyn_sum[:, 0] / fg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
                    e_bg_dyn_raw = F.normalize(proto_dyn_sum[:, 1] / bg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
                    e_fg_dyn = torch.where(has_fg_dyn, e_fg_dyn_raw, e_fg0)
                    e_bg_dyn = torch.where(has_bg_dyn, e_bg_dyn_raw, e_bg0)
                    valid_fg_dyn = has_fg_dyn.view(Bi, 1, 1, 1, 1) | has_fg0.unsqueeze(1)
                    valid_bg_dyn = has_bg_dyn.view(Bi, 1, 1, 1, 1) | has_bg0.unsqueeze(1)
                    proto_mat = torch.stack([e_fg0, e_bg0, e_fg_dyn, e_bg_dyn], dim=2)
                    sims4 = chunked_bmm_split_m(phi_bhwc_f.reshape(Bi, Ti * H8 * W8, c_corr), proto_mat).view(Bi, Ti, H8, W8, 4)
                    sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims4[..., 0].unsqueeze(2), z_aff)
                    sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims4[..., 1].unsqueeze(2), z_aff)
                    sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
                    sim_fg_dyn = torch.where(valid_fg_dyn, sims4[..., 2].unsqueeze(2), z_aff)
                    sim_bg_dyn = torch.where(valid_bg_dyn, sims4[..., 3].unsqueeze(2), z_aff)
                    sim_diff_dyn = torch.where(valid_fg_dyn & valid_bg_dyn, sim_fg_dyn - sim_bg_dyn, z_aff)
                else:
                    proto_mat2 = torch.stack([e_fg0, e_bg0], dim=2)
                    sims2 = chunked_bmm_split_m(phi_bhwc_f.reshape(Bi, Ti * H8 * W8, c_corr), proto_mat2).view(Bi, Ti, H8, W8, 2)
                    sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims2[..., 0].unsqueeze(2), z_aff)
                    sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims2[..., 1].unsqueeze(2), z_aff)
                    sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
                    sim_fg_dyn, sim_bg_dyn, sim_diff_dyn = sim_fg0, sim_bg0, sim_diff0
                proto_aff_6 = torch.cat(
                    [sim_fg0, sim_bg0, sim_diff0, sim_fg_dyn, sim_bg_dyn, sim_diff_dyn], dim=2
                ).reshape(N, 6, H8, W8).to(dtype=comp_dtype)
                phi_bhwc = phi_bhwc_f.to(dtype=comp_dtype)

        phi_prev = torch.cat([phi_bhwc[:, :1], phi_bhwc[:, :-1]], dim=1).contiguous() if Ti > 1 else phi_bhwc
        ck = _get_corr_kernels()
        fgn = _get_fused_gn()
        radius = int(self.radius)  # type: ignore[arg-type]
        k2 = (2 * radius + 1) ** 2
        if fast_v2:
            if fgn is not None and hasattr(fgn, "triton_local_2d_corr_only") and phi_bhwc.is_cuda:
                c2d = fgn.triton_local_2d_corr_only(phi_bhwc, phi_prev, radius=radius)
            elif ck is not None and hasattr(ck, "triton_local_4d_corr") and phi_bhwc.is_cuda:
                _, c2d = ck.triton_local_4d_corr(phi_bhwc, phi_prev, radius=radius, return_c2d=True)
            else:
                with torch.amp.autocast(device_type="cuda", enabled=False):
                    pa_n = phi_bhwc.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                    pb_n = phi_prev.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                    pb_u = F.pad(pb_n, (radius, radius, radius, radius)).unfold(2, H8, 1).unfold(3, W8, 1)
                    c2d_n = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(N, k2, H8, W8).to(dtype=comp_dtype)
                c2d = c2d_n.permute(0, 2, 3, 1).contiguous().reshape(Bi, Ti, H8, W8, k2)
            c2d_nchw = c2d.reshape(N, H8, W8, k2).permute(0, 3, 1, 2)
            e_adj = self.adj_s8_conv(c2d_nchw).to(dtype=comp_dtype)  # type: ignore[operator]
        else:
            if ck is not None and hasattr(ck, "triton_local_4d_corr") and phi_bhwc.is_cuda:
                c4d, c2d = ck.triton_local_4d_corr(phi_bhwc, phi_prev, radius=radius, return_c2d=True)
            else:
                with torch.amp.autocast(device_type="cuda", enabled=False):
                    pa_n = phi_bhwc.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                    pb_n = phi_prev.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                    pb_u = F.pad(pb_n, (radius, radius, radius, radius)).unfold(2, H8, 1).unfold(3, W8, 1)
                    c2d_n = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(N, k2, H8, W8).to(dtype=comp_dtype)
                c4d = F.unfold(c2d_n, kernel_size=3, padding=1).transpose(1, 2).reshape(Bi, Ti, H8, W8, 9 * k2)
                c2d = c2d_n.permute(0, 2, 3, 1).contiguous().reshape(Bi, Ti, H8, W8, k2)
            e_adj = self.adj_s8_mlp(c4d).permute(0, 1, 4, 2, 3).reshape(N, 32, H8, W8).to(dtype=comp_dtype)  # type: ignore[operator]

        if ck is not None and hasattr(ck, "triton_ic2_c2d_stats_warp") and c2d.is_cuda:
            stats_3 = ck.triton_ic2_c2d_stats_warp(c2d, p1_s8, radius=radius, temp=10.0)
        else:
            c2d_f = c2d.reshape(N, H8, W8, k2).permute(0, 3, 1, 2).float()
            top2 = torch.topk(c2d_f, k=2, dim=1).values
            c2d_max = top2[:, 0:1]
            c2d_margin = top2[:, 0:1] - top2[:, 1:2]
            p1_prev_s8 = torch.cat([p1_s8[:, :1], p1_s8[:, :-1]], dim=1).reshape(N, 1, H8, W8) if Ti > 1 else p1_s8.reshape(N, 1, H8, W8)
            p1_prev_u = F.pad(p1_prev_s8, (radius, radius, radius, radius)).unfold(2, H8, 1).unfold(3, W8, 1).reshape(N, k2, H8, W8)
            w_adj = torch.softmax(10.0 * c2d_f, dim=1)
            p1_warp_adj = (w_adj * p1_prev_u).sum(dim=1, keepdim=True)
            stats_3 = torch.cat([p1_warp_adj, c2d_max, c2d_margin], dim=1).to(dtype=comp_dtype)

        if fast_v2:
            cat_s8_41 = torch.cat([e_adj, proto_aff_6.to(dtype=comp_dtype), stats_3.to(dtype=comp_dtype)], dim=1)
            if H4 == H8 * 2 and W4 == W8 * 2 and fgn is not None and hasattr(fgn, "triton_bilinear_2x") and cat_s8_41.is_cuda:
                up_41 = fgn.triton_bilinear_2x(cat_s8_41)
            else:
                up_41 = _bilinear_keep_dtype(cat_s8_41, size=(H4, W4))
            e_adj_s4 = up_41[:, :32]
            aux_s4_9 = up_41[:, 32:]
        else:
            e_adj_s4 = _bilinear_keep_dtype(e_adj, size=(H4, W4))
            aux_s8_9 = torch.cat([proto_aff_6.to(dtype=comp_dtype), stats_3.to(dtype=comp_dtype)], dim=1)
            aux_s4_9 = _bilinear_keep_dtype(aux_s8_9, size=(H4, W4))

        p1_eff_flat = p1_eff.reshape(N, 1, H4, W4)
        u1_eff_flat = u1_eff.reshape(N, 1, H4, W4)
        occ_map = occ_1.reshape(N, 1, 1, 1).expand(N, 1, H4, W4)
        s4_cues_5 = torch.cat(
            [p1_eff_flat, p1_eff_flat * (1.0 - p1_eff_flat), u1_eff_flat, _spatial_grad_mag(p1_eff_flat), occ_map],
            dim=1,
        ).to(dtype=comp_dtype)

        delta_ring: torch.Tensor | None = None
        if fast_v2:
            if ring_proto_fn is not None:
                ring_2, delta_ring = ring_proto_fn(f4_1_t, p1_eff_flat)
                ring_2 = ring_2.to(dtype=comp_dtype)
            else:
                ring_2 = f4_1_t.new_zeros((N, 2, H4, W4))
            tail_16 = torch.cat([aux_s4_9, s4_cues_5, ring_2], dim=1)
            delta_f4 = _seq_forward_zero_cat(self.iter_fb_s4, e_adj_s4, tail_16)
        else:
            tail_14 = torch.cat([aux_s4_9, s4_cues_5], dim=1)
            delta_f4 = _seq_forward_zero_cat(self.iter_fb_s4, e_adj_s4, tail_14)
            if ring_proto_fn is not None:
                _, delta_ring = ring_proto_fn(f4_1_t, p1_eff_flat)

        gate_map = (0.25 + 0.75 * u1_eff_flat) * self._pass2_gate  # type: ignore[operator]
        f4_2 = f4_1 + (gate_map.to(dtype=delta_f4.dtype) * delta_f4).to(dtype=f4_1.dtype)
        if delta_ring is not None:
            f4_2 = f4_2 + delta_ring.to(dtype=f4_1.dtype)
        return f4_2, logits_s4_1.view(Bi, Ti, 1, H4, W4), unc_logits_flat.view(Bi, Ti, 1, H4, W4)

    return _g25_iter_corr_forward


def _make_conv1x1_c1_forward(slot_state: list[Any]) -> Any:
    def _g25_conv1x1_c1_module_forward(self: nn.Conv2d, input: torch.Tensor) -> torch.Tensor:
        prev_fn = slot_state[0]
        if (
            not slot_state[1]
            or not isinstance(input, torch.Tensor)
            or not input.is_cuda
            or not _HAS_TRITON
            or input.ndim != 4
            or input.dtype == torch.float64
            or int(input.shape[1]) != int(self.in_channels)
            or int(self.in_channels) < 1
            or int(self.in_channels) > _MAX_CONV1X1_C
            or int(self.out_channels) != 1
            or tuple(self.kernel_size) != (1, 1)
            or tuple(self.stride) != (1, 1)
            or tuple(self.padding) != (0, 0)
            or tuple(self.dilation) != (1, 1)
            or int(self.groups) != 1
            or self.padding_mode != "zeros"
            or _has_any_hooks(self)
        ):
            return prev_fn(self, input)
        return _conv1x1_c1_fwd_op(input, self.weight, self.bias)

    return _g25_conv1x1_c1_module_forward


def _make_convnext_forward(slot_state: list[Any]) -> Any:
    def _g25_convnext_block_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
        prev_fn = slot_state[0]
        if (
            not slot_state[1]
            or not isinstance(x, torch.Tensor)
            or not x.is_cuda
            or not _HAS_TRITON
            or x.ndim != 4
            or x.dtype == torch.float64
            or not getattr(self, "_use_fused_convnext_pw", True)
            or not isinstance(getattr(self, "pw1", None), nn.Conv2d)
            or not isinstance(getattr(self, "pw2", None), nn.Conv2d)
            or not isinstance(getattr(self, "act", None), nn.GELU)
            or "forward" in self.pw1.__dict__  # type: ignore[union-attr]
            or "forward" in self.pw2.__dict__  # type: ignore[union-attr]
            or "forward" in self.act.__dict__  # type: ignore[union-attr]
            or self.pw1.bias is not None  # type: ignore[union-attr]
            or self.pw2.bias is not None  # type: ignore[union-attr]
            or tuple(self.pw1.kernel_size) != (1, 1)  # type: ignore[union-attr]
            or tuple(self.pw2.kernel_size) != (1, 1)  # type: ignore[union-attr]
            or tuple(self.pw1.stride) != (1, 1)  # type: ignore[union-attr]
            or tuple(self.pw2.stride) != (1, 1)  # type: ignore[union-attr]
            or tuple(self.pw1.padding) != (0, 0)  # type: ignore[union-attr]
            or tuple(self.pw2.padding) != (0, 0)  # type: ignore[union-attr]
            or tuple(self.pw1.dilation) != (1, 1)  # type: ignore[union-attr]
            or tuple(self.pw2.dilation) != (1, 1)  # type: ignore[union-attr]
            or self.pw1.padding_mode != "zeros"  # type: ignore[union-attr]
            or self.pw2.padding_mode != "zeros"  # type: ignore[union-attr]
            or int(self.pw1.groups) != 1  # type: ignore[union-attr]
            or int(self.pw2.groups) != 1  # type: ignore[union-attr]
            or int(self.pw1.in_channels) != int(x.shape[1])  # type: ignore[union-attr]
            or int(self.pw2.out_channels) != int(x.shape[1])  # type: ignore[union-attr]
            or int(self.pw1.out_channels) != int(self.pw2.in_channels)  # type: ignore[union-attr]
            or getattr(self.act, "approximate", "none") not in ("none", "tanh")
            or _has_any_hooks(self, getattr(self, "dwconv", None), getattr(self, "norm", None), self.pw1, self.act, self.pw2)
        ):
            return prev_fn(self, x)

        from second_opt.vos.models import _get_fused_gn

        dw_mod = self.dwconv  # type: ignore[attr-defined]
        norm_mod = self.norm  # type: ignore[attr-defined]
        fgn = _get_fused_gn() if getattr(self, "_use_fused_gn_gelu", True) else None
        if (
            fgn is not None
            and hasattr(fgn, "fused_dw3x3_gn")
            and isinstance(dw_mod, nn.Conv2d)
            and isinstance(norm_mod, nn.GroupNorm)
            and "forward" not in dw_mod.__dict__
            and "forward" not in norm_mod.__dict__
            and tuple(dw_mod.kernel_size) == (3, 3)
            and tuple(dw_mod.stride) == (1, 1)
            and tuple(dw_mod.padding) == (1, 1)
            and tuple(dw_mod.dilation) == (1, 1)
            and int(dw_mod.groups) == int(dw_mod.in_channels)
            and dw_mod.bias is None
        ):
            h = fgn.fused_dw3x3_gn(
                x, dw_mod.weight, norm_mod.weight, norm_mod.bias, num_groups=norm_mod.num_groups, eps=norm_mod.eps
            )
        else:
            h = dw_mod(x)
            if (
                fgn is not None
                and hasattr(fgn, "fused_groupnorm")
                and isinstance(norm_mod, nn.GroupNorm)
                and "forward" not in norm_mod.__dict__
            ):
                h = fgn.fused_groupnorm(
                    h, norm_mod.weight, norm_mod.bias, num_groups=norm_mod.num_groups, eps=norm_mod.eps
                )
            else:
                h = norm_mod(h)

        return g25_convnext_pw_mlp_resid(
            h, x, self.pw1.weight, self.pw2.weight, gelu_approximate=getattr(self.act, "approximate", "none")  # type: ignore[arg-type]
        )

    return _g25_convnext_block_forward


# =============================================================================
# 5. Refcounted, Reversible, Buried-Safe Patch Lifecycle (`install_g25b1` / `uninstall_g25b1`)
# =============================================================================


def _unwrap_model(model: nn.Module) -> nn.Module:
    m = model
    for _ in range(8):
        nxt = None
        if isinstance(m, nn.Module):
            nxt = m._modules.get("module") if "module" in m._modules else m._modules.get("_orig_mod")
        if not isinstance(nxt, nn.Module):
            return m
        m = nxt
    return m


@dataclasses.dataclass
class _ModuleSlot:
    mod: nn.Module
    had_instance_fwd: bool
    prev_fwd: Any
    slot_state: list[Any]
    our_fwd: Any
    kind: str


@dataclasses.dataclass
class _ModelPatchState:
    gen_id: int
    refs: int
    opts: tuple[bool, bool, bool]
    slots: list[_ModuleSlot]
    report: dict[str, Any]


_LOCK = threading.RLock()
_GEN_SEQ: int = 0
_MODEL_STATES: weakref.WeakKeyDictionary[nn.Module, _ModelPatchState] = weakref.WeakKeyDictionary()


class G25B1Handle:
    """Reversible, refcounted, generation-guarded handle returned by `install_g25b1(model)`."""

    def __init__(self, model: nn.Module, report: dict[str, Any], gen_id: int) -> None:
        self._model_ref = weakref.ref(_unwrap_model(model))
        self.report = copy.deepcopy(report)
        self._gen_id = int(gen_id)
        self._release_token: list[bool] = [False]

    def __copy__(self) -> "G25B1Handle":
        out = G25B1Handle.__new__(G25B1Handle)
        out._model_ref = self._model_ref
        out.report = copy.deepcopy(self.report)
        out._gen_id = self._gen_id
        out._release_token = self._release_token
        return out

    def __deepcopy__(self, memo: dict[int, Any]) -> "G25B1Handle":
        out = self.__copy__()
        memo[id(self)] = out
        return out

    def uninstall(self) -> dict[str, Any]:
        with _LOCK:
            if self._release_token[0]:
                return {"already_released": True, "refs": self._current_refs()}
            self._release_token[0] = True
            m = self._model_ref()
            if m is None:
                return {"model_collected": True, "refs": 0}
            st = _MODEL_STATES.get(m)
            if st is None or st.gen_id != self._gen_id:
                return {"stale_handle": True, "refs": int(st.refs) if st is not None else 0}
            return _release_one_locked(m)

    def _current_refs(self) -> int:
        m = self._model_ref()
        if m is None:
            return 0
        st = _MODEL_STATES.get(m)
        return int(st.refs) if (st is not None and st.gen_id == self._gen_id) else 0

    def __enter__(self) -> "G25B1Handle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.uninstall()


def _release_one_locked(raw: nn.Module) -> dict[str, Any]:
    st = _MODEL_STATES.get(raw)
    if st is None:
        return {"uninstalled": 0, "refs": 0}
    st.refs -= 1
    if st.refs > 0:
        return {"uninstalled": 0, "refs": st.refs}

    restored = 0
    buried = 0
    for sl in reversed(st.slots):
        sl.slot_state[1] = False
        cur = sl.mod.__dict__.get("forward")
        if cur is sl.our_fwd:
            if sl.had_instance_fwd:
                sl.mod.forward = sl.prev_fwd  # type: ignore[method-assign]
            else:
                delattr(sl.mod, "forward")
            restored += 1
        else:
            # Foreign wrapper sits above `our_fwd`: `slot_state[1] = False` turns `our_fwd` into a zero-residue passthrough!
            buried += 1
    _MODEL_STATES.pop(raw, None)
    return {"uninstalled": restored, "buried": buried, "refs": 0}


def install_g25b1(
    model: nn.Module,
    *,
    enable_proto_bmm: bool = True,
    enable_conv1x1_c1: bool = True,
    enable_convnext_pw: bool = True,
) -> G25B1Handle:
    """Install G25-B1 Rank #2A + Rank #2B decoder & stem fusions onto `model` (before `apply_regional_compile`).

    Note: Patch state is keyed weakly on the unwrapped root `model` to prevent parameter memory leaks; keep the root
    `model` alive for as long as its patched submodules remain in use so `uninstall_g25b1` / `handle.uninstall()` can
    restore them cleanly.
    """
    global _GEN_SEQ
    from second_opt.vos.models import ConvNeXtBlock2D, DecoderIterCorr2Pass, DualPathS4PromptSkip

    if not isinstance(model, nn.Module):
        raise TypeError(f"Expected nn.Module, got {type(model)!r}")
    raw = _unwrap_model(model)
    opts = (bool(enable_proto_bmm), bool(enable_conv1x1_c1), bool(enable_convnext_pw))

    with _LOCK:
        existing = _MODEL_STATES.get(raw)
        if existing is not None:
            if existing.opts != opts:
                raise ValueError(
                    f"install_g25b1 options mismatch on already-patched model: {opts} != {existing.opts}"
                )
            existing.refs += 1
            rep = {**existing.report, "refs": existing.refs}
            return G25B1Handle(raw, rep, existing.gen_id)

        _GEN_SEQ += 1
        gen_id = _GEN_SEQ
        slots: list[_ModuleSlot] = []
        counts = {
            "s4_prompt_skip": 0,
            "iter_corr": 0,
            "conv1x1_c1": 0,
            "conv1x1_c1_skipped_s19": 0,
            "convnext_pw": 0,
        }
        seen: set[int] = set()
        for sub in raw.modules():
            orig = _unwrap_model(sub)
            oid = id(orig)
            if oid in seen:
                continue
            seen.add(oid)

            if enable_proto_bmm and isinstance(orig, DualPathS4PromptSkip):
                had_f, raw_f, unbound_f, _fname = _extract_unbound_prev(orig)
                sstate = [unbound_f, True]
                fn = _make_s4_prompt_skip_forward(sstate)
                bound = types.MethodType(fn, orig)
                orig.forward = bound  # type: ignore[method-assign]
                slots.append(_ModuleSlot(orig, had_f, raw_f, sstate, bound, "s4_prompt_skip"))
                counts["s4_prompt_skip"] += 1

            elif enable_proto_bmm and isinstance(orig, DecoderIterCorr2Pass):
                had_f, raw_f, unbound_f, fname = _extract_unbound_prev(orig)
                prev_is_g9 = fname in ("_g9_iter_corr_2pass_forward", "_g9_iter_corr_forward")
                sstate = [unbound_f, True]
                fn = _make_iter_corr_forward(sstate, prev_is_g9)
                bound = types.MethodType(fn, orig)
                orig.forward = bound  # type: ignore[method-assign]
                slots.append(_ModuleSlot(orig, had_f, raw_f, sstate, bound, "iter_corr"))
                counts["iter_corr"] += 1

            elif (
                enable_conv1x1_c1
                and isinstance(orig, nn.Conv2d)
                and int(orig.out_channels) == 1
                and 1 <= int(orig.in_channels) <= _MAX_CONV1X1_C
                and tuple(orig.kernel_size) == (1, 1)
                and tuple(orig.stride) == (1, 1)
                and tuple(orig.padding) == (0, 0)
                and tuple(orig.dilation) == (1, 1)
                and int(orig.groups) == 1
                and orig.padding_mode == "zeros"
            ):
                if getattr(orig, "_s19_c1k1_patched", False):
                    counts["conv1x1_c1_skipped_s19"] += 1
                else:
                    had_f, raw_f, unbound_f, _fname = _extract_unbound_prev(orig)
                    sstate = [unbound_f, True]
                    fn = _make_conv1x1_c1_forward(sstate)
                    bound = types.MethodType(fn, orig)
                    orig.forward = bound  # type: ignore[method-assign]
                    slots.append(_ModuleSlot(orig, had_f, raw_f, sstate, bound, "conv1x1_c1"))
                    counts["conv1x1_c1"] += 1

            elif enable_convnext_pw and isinstance(orig, ConvNeXtBlock2D):
                had_f, raw_f, unbound_f, _fname = _extract_unbound_prev(orig)
                sstate = [unbound_f, True]
                fn = _make_convnext_forward(sstate)
                bound = types.MethodType(fn, orig)
                orig.forward = bound  # type: ignore[method-assign]
                slots.append(_ModuleSlot(orig, had_f, raw_f, sstate, bound, "convnext_pw"))
                counts["convnext_pw"] += 1

        report: dict[str, Any] = {
            **counts,
            "total_patched": sum(counts[k] for k in ("s4_prompt_skip", "iter_corr", "conv1x1_c1", "convnext_pw")),
            "opts": {
                "enable_proto_bmm": opts[0],
                "enable_conv1x1_c1": opts[1],
                "enable_convnext_pw": opts[2],
            },
            "refs": 1,
        }
        _MODEL_STATES[raw] = _ModelPatchState(gen_id=gen_id, refs=1, opts=opts, slots=slots, report=report)
        return G25B1Handle(raw, report, gen_id)


def uninstall_g25b1(model: nn.Module) -> dict[str, Any]:
    """Release one reference of G25-B1 on `model` (unpatches all bound forwards when refs reach 0)."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"Expected nn.Module, got {type(model)!r}")
    with _LOCK:
        return _release_one_locked(_unwrap_model(model))


def g25b1_status(model: nn.Module) -> dict[str, Any]:
    raw = _unwrap_model(model)
    with _LOCK:
        st = _MODEL_STATES.get(raw)
        if st is None:
            return {"installed": False, "refs": 0}
        return {"installed": True, "refs": st.refs, "report": copy.deepcopy(st.report)}


__all__ = [
    "G25B1Handle",
    "PILOT_ABLATIONS",
    "TOUCHED",
    "chunked_bmm_split_k",
    "chunked_bmm_split_m",
    "conv1x1_c1_reference",
    "convnext_pw_mlp_resid_reference",
    "files_sha256",
    "g25_conv1x1_c1",
    "g25_convnext_pw_mlp_resid",
    "g25b1_status",
    "install_g25b1",
    "s4_proto_aff",
    "s4_proto_aff_reference",
    "uninstall_g25b1",
]
