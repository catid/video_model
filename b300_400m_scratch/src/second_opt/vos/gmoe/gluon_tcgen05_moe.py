"""Blackwell `sm_103` Persistent Gluon (`tcgen05` + TMA + TMEM) MoE Kernels (Training + Inference).

Owner: ``@gluon-moe-kernels`` (disjoint file under namespace ``moe_sm103_gluon``).

Pillar 2 — Training Kernels (Drop-in compatible with ``expert_ops.expert_ffn`` + ``GroupedMoE`` prologue):
  1. ``gluon_gather_fc1_act``      : Persistent ``128x128`` ``tcgen05_mma`` + hardware ``tma.async_gather``
                                     (``tile::gather4``) + double-buffered TMA weights + full-F TMEM +
                                     CroissAttn-F1 BF16-replayed SwiGLU / ReLU^2 epilogue with concurrent
                                     3-way TMA stores (``68.1 KiB`` SMEM, ``0`` spills).
  2. ``gluon_gather_dau_act_bwd``  : Persistent ``128x128`` ``tcgen05_mma`` + ``tma.async_gather`` on ``dY``
                                     + TMA ``W2`` + TMA ``H`` epilogue + in-thread FP32 ``dgate`` row-dot +
                                     concurrent 3-way TMA stores for ``dH`` / ``Aw`` (``84.1 KiB`` SMEM,
                                     ``2 CTAs/SM``, ``0`` spills).
  3. ``gluon_fc2_combine_fwd`` /   : Persistent ``128x128`` ``tcgen05_mma`` + TMA ``fc2`` / ``dgrad_fc1``
     ``gluon_dgrad_fc1_combine_bwd`` with selectable epilogues: TMA-store + coalesced combine, slot-scattered
                                     combine, or Single-Launch Last-Writer-Reduces (LWR) deterministic FP32
                                     combine (``atom.global.gpu.acq_rel.add``, fixed ``j=0..k-1`` sum order).
  4. ``gluon_wgrad``               : 1D persistent K-grouped ``tcgen05_mma`` + TMA ``async_load``/``async_gather``
                                     with zero-cost SMEM transpose, full-expert TMEM accumulation, dynamic OOB
                                     tile skipping (``-25%`` FLOPs on ``M=384``), NaN-safe TMA-gather tail
                                     masking, zero grid-Y overflow, and direct BF16 or FP32 output.
  5. ``gluon_proj_rmsnorm_scale``  : Fused ``W_proj -> RMSNorm * sqrt(G)`` forward (holding full ``[128, D]``
                                     BF16 ``z_pre`` on-chip in Blackwell TMEM -> zero HBM read-back) +
                                     single-pass persistent deterministic ``rmsnorm_scale_bwd``.

Pillar 3 — Single-Launch Expert-Resident Inference Kernel:
  6. ``expert_resident_infer_fwd`` : Single-launch ``X -> W1 -> Act -> W2 -> LWR deterministic FP32 combine``
                                     with ZERO HBM writes of ``H`` or ``A``:
                                     - ``BF=128`` ``128x128`` ``tcgen05_mma`` ReLU^2 hero kernel for
                                       ``CorrGDN2-128M`` ``GMoE-FS`` (``96.1 KiB`` SMEM, ``0`` spills,
                                       ZERO ``gather_active_expert_weights`` HBM copy!).
                                     - ``BF=64`` SwiGLU/general Gluon kernel for ``T128`` (``64.1 KiB`` SMEM).
                                     - ``BM=16`` low-batch decode specialization for ``B=1..64``.

Safety & Bug-Gate Invariants:
  - 100% ``int64`` global pointer arithmetic (zero ``int32`` stride overflow).
  - ``0`` spills, ``SMEM <= 99 KiB`` across all specializations.
  - CroissAttn F1/F2/F3/F7 compliant: BF16-rounded ``H`` replay, FP32 ``dgate`` & combine, zero float atomics,
    100% bitwise deterministic.
  - Public ``torch.library.Library("moe_sm103_gluon", "IMPL")`` ``AutocastCUDA`` (FP64-preserving) +
    stride-exact non-aliasing ``register_fake`` + ``ctx.mark_non_differentiable`` / ``set_materialize_grads(False)``.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as ttgl
    from triton.experimental.gluon.language.nvidia.blackwell import (
        TensorMemoryLayout,
        allocate_tensor_memory,
        fence_async_shared,
        mbarrier,
        tcgen05_mma,
        tma,
    )
    from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor

    _HAS_GLUON = True
except Exception:  # pragma: no cover
    gluon = None  # type: ignore[assignment]
    ttgl = None  # type: ignore[assignment]
    TensorMemoryLayout = None  # type: ignore[assignment]
    allocate_tensor_memory = None  # type: ignore[assignment]
    fence_async_shared = None  # type: ignore[assignment]
    mbarrier = None  # type: ignore[assignment]
    tcgen05_mma = None  # type: ignore[assignment]
    tma = None  # type: ignore[assignment]
    TensorDescriptor = None  # type: ignore[assignment]
    _HAS_GLUON = False


NS = "second_opt"
SMEM_CAP = 99 * 1024
ACT_SWIGLU, ACT_RELU2 = 0, 1
ACTS = {"swiglu": ACT_SWIGLU, "relu2": ACT_RELU2}

COMBINE_MODE = "tma_combine"
LWR_MAX_BYTES = 64 * 1024 * 1024  # <= 64 MiB fits cleanly inside GB300 115.5 MiB L2

_BLACKWELL_CACHE: dict[tuple[str, int | None], bool] = {}
_SM_COUNT_CACHE: dict[tuple[str, int | None], int] = {}
_COMPILED_AUDIT: dict[Any, Any] = {}
_LWR_WORKSPACE: dict[tuple[str, int | None, int], torch.Tensor] = {}

if _HAS_GLUON:
    _LAY_128x64_BF16 = ttgl.NVMMASharedLayout.get_default_for([128, 64], ttgl.bfloat16)
    _LAY_64x64_BF16 = ttgl.NVMMASharedLayout.get_default_for([64, 64], ttgl.bfloat16)
    _LAY_64x128_BF16 = ttgl.NVMMASharedLayout.get_default_for([64, 128], ttgl.bfloat16)
    _LAY_128x128_BF16 = ttgl.NVMMASharedLayout.get_default_for([128, 128], ttgl.bfloat16)
else:
    _LAY_128x64_BF16 = _LAY_64x64_BF16 = _LAY_64x128_BF16 = _LAY_128x128_BF16 = None


def _is_cuda_capturing(device: torch.device | None = None) -> bool:
    if device is not None and device.type != "cuda":
        return False
    return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


def _device_key(device: torch.device) -> tuple[str, int | None]:
    if device.type == "cuda" and device.index is None:
        return ("cuda", int(torch.cuda.current_device()))
    return (device.type, device.index)


def is_gluon_moe_available(device: torch.device | None = None) -> bool:
    """Return True iff Blackwell (`sm_100+`) CUDA + Triton 3.9 Gluon `tcgen05`/`tma` is available."""
    if not (_HAS_TRITON and _HAS_GLUON):
        return False
    if device is not None:
        if device.type != "cuda":
            return False
    else:
        if not torch.cuda.is_available():
            return False
        device = torch.device("cuda", torch.cuda.current_device())
    key = _device_key(device)
    cached = _BLACKWELL_CACHE.get(key)
    if cached is not None:
        return cached
    major, _ = torch.cuda.get_device_capability(device)
    ok = (major == 10)
    if not _is_cuda_capturing(device):
        _BLACKWELL_CACHE[key] = ok
    return ok


def _num_sms(device: torch.device) -> int:
    key = _device_key(device)
    n = _SM_COUNT_CACHE.get(key)
    if n is None:
        n = int(torch.cuda.get_device_properties(device).multi_processor_count)
        if not _is_cuda_capturing(device):
            _SM_COUNT_CACHE[key] = n
    return n


def _record_compiled(key: Any, ck: Any) -> None:
    if ck is not None and (not _is_cuda_capturing()):
        _COMPILED_AUDIT[key] = ck


def get_gluon_moe_compiled_kernels() -> dict[Any, Any]:
    """Return recorded Triton/Gluon CompiledKernel objects for 0-spill & <=99 KiB SMEM audits."""
    return dict(_COMPILED_AUDIT)


def clear_gluon_moe_caches() -> None:
    """Clear internal kernel audit and workspace caches."""
    _COMPILED_AUDIT.clear()
    _LWR_WORKSPACE.clear()


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _tma_2d_ok(t: torch.Tensor) -> bool:
    """True iff 2D tensor satisfies TMA 16B base/stride alignment, positive dims, and int32 row bound."""
    if (not t.is_cuda) or t.dtype != torch.bfloat16 or t.ndim != 2:
        return False
    r, c = t.shape
    if r <= 0 or c <= 0 or r >= (1 << 31) - 128 or c >= (1 << 31) - 128:
        return False
    if t.stride(1) != 1:
        return False
    if (t.data_ptr() & 15) != 0:
        return False
    stride_bytes = t.stride(0) * 2
    if ((stride_bytes & 15) != 0) or (stride_bytes >= (1 << 40)):
        return False
    return True


def _get_lwr_buffers(device: torch.device, s: int, k: int, d: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (o_slot [S, k, D] bf16, ready_cnt [S] int32 zeroed). Safe under compile, multi-stream & CUDA graphs."""
    need_o = s * k * d
    ready = torch.zeros((s,), device=device, dtype=torch.int32)
    if torch.compiler.is_compiling() or _is_cuda_capturing(device):
        return torch.empty((s, k, d), device=device, dtype=torch.bfloat16), ready
    stream_id = int(torch.cuda.current_stream(device).cuda_stream) if device.type == "cuda" else 0
    dk = _device_key(device)
    key = (dk[0], dk[1], stream_id)
    o_buf = _LWR_WORKSPACE.get(key)
    if o_buf is None or o_buf.numel() < need_o:
        with torch.inference_mode(False):  # G18-C: never cache an inference tensor
            o_buf = torch.empty((max(need_o, 1),), device=device, dtype=torch.bfloat16)
        _LWR_WORKSPACE[key] = o_buf
    return o_buf[:need_o].view(s, k, d), ready


# =============================================================================
# 1. Triton Helper Kernels (Tile Map + Route Meta + Fast Combine + Decode)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _tile_map_with_count_kernel(
        offs_ptr, te_ptr, ts_ptr, ntiles_ptr, E, P,
        BM: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_J: tl.constexpr,
    ):
        e = tl.program_id(0).to(tl.int64)
        i = tl.arange(0, BLOCK_E)
        m = i < E
        i64 = i.to(tl.int64)
        o = tl.load(offs_ptr + i64, mask=m, other=0).to(tl.int64)
        prev = tl.load(offs_ptr + (i64 - 1), mask=m & (i > 0), other=0).to(tl.int64)
        tiles = tl.where(m, (o - prev + BM - 1) // BM, 0)
        tiles = tl.maximum(tiles, 0)  # decreasing/malformed offs never yield negative tile counts
        incl = tl.cumsum(tiles, 0)
        total = tl.sum(tiles, 0)
        P64 = tl.full((), 0, tl.int64) + P
        if e == 0:
            # Clamp to the allocated tile-map length P so malformed offs (offs[-1] > R) can never drive OOB reads.
            tl.store(ntiles_ptr, tl.minimum(total, P64).to(tl.int32))
        sel = i64 == e
        my_tiles = tl.sum(tl.where(sel, tiles, 0), 0)
        start = tl.sum(tl.where(sel, incl, 0), 0) - my_tiles
        row0 = tl.sum(tl.where(sel, prev, 0), 0)
        j0 = tl.full((), 0, tl.int64)
        while j0 < my_tiles:
            j = j0 + tl.arange(0, BLOCK_J).to(tl.int64)
            dst = start + j
            jm = (j < my_tiles) & (dst < P64)
            tl.store(te_ptr + dst, tl.zeros([BLOCK_J], dtype=tl.int32) + e.to(tl.int32), mask=jm)
            tl.store(ts_ptr + dst, (row0 + j * BM).to(tl.int32), mask=jm)
            j0 += BLOCK_J
        pad = total + e
        if (pad >= 0) & (pad < P64):
            tl.store(te_ptr + pad, -1)
            tl.store(ts_ptr + pad, 0)

    @triton.jit
    def _perm_to_src_slot_inv_kernel(perm_ptr, src_ptr, slot_ptr, inv_ptr, R, K: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        r = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        m = r < R
        p = tl.load(perm_ptr + r, mask=m, other=0).to(tl.int64)
        tl.store(src_ptr + r, (p // K).to(tl.int32), mask=m)
        tl.store(slot_ptr + r, (p % K).to(tl.int32), mask=m)
        tl.store(inv_ptr + p, r.to(tl.int32), mask=m)

    @triton.jit
    def _combine_gather_kernel(
        o_ptr, inv_ptr, gate_ptr, offs_ptr, out_ptr, S, D, E, R_O, stride_o, stride_out,
        K: tl.constexpr, HAS_GATE: tl.constexpr, HAS_OFFS: tl.constexpr,
        BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr, F64: tl.constexpr,
    ):
        pid_s = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        rows = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        rm = rows < S
        cm = cols < D
        so64 = tl.full((), 0, tl.int64) + stride_o
        sout64 = tl.full((), 0, tl.int64) + stride_out
        r_o64 = tl.full((), R_O, tl.int64)
        r_valid = (
            tl.minimum(tl.load(offs_ptr + (tl.full((), E, tl.int64) - 1)).to(tl.int64), r_o64)
            if HAS_OFFS
            else r_o64
        )
        acc = tl.zeros([BLOCK_S, BLOCK_D], dtype=tl.float64 if F64 else tl.float32)
        for j in range(K):
            src = tl.load(inv_ptr + rows * K + j, mask=rm, other=r_valid).to(tl.int64)
            vm = rm & (src >= 0) & (src < r_valid)
            v = tl.load(o_ptr + src[:, None] * so64 + cols[None, :], mask=vm[:, None] & cm[None, :], other=0.0)
            v = v.to(tl.float64) if F64 else v.to(tl.float32)
            if HAS_GATE:
                gw = tl.load(gate_ptr + rows * K + j, mask=vm, other=0.0)
                gw = gw.to(tl.float64) if F64 else gw.to(tl.float32)
                v = tl.where(gw[:, None] == 0.0, 0.0, v * gw[:, None])
            acc += v
        tl.store(out_ptr + rows[:, None] * sout64 + cols[None, :], acc.to(out_ptr.dtype.element_ty), mask=rm[:, None] & cm[None, :])

    @triton.jit
    def _combine_slot_kernel(
        oslot_ptr, gate_ptr, out_ptr, S, D, stride_os, stride_oj, stride_out,
        K: tl.constexpr, HAS_GATE: tl.constexpr,
        BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_s = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        rows = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        rm = rows < S
        m = rm[:, None] & (cols[None, :] < D)
        sos64 = tl.full((), 0, tl.int64) + stride_os
        soj64 = tl.full((), 0, tl.int64) + stride_oj
        sout64 = tl.full((), 0, tl.int64) + stride_out
        acc = tl.zeros([BLOCK_S, BLOCK_D], dtype=tl.float32)
        base = oslot_ptr + rows[:, None] * sos64 + cols[None, :]
        for j in range(K):
            v = tl.load(base + j * soj64, mask=m, other=0.0).to(tl.float32)
            if HAS_GATE:
                gw = tl.load(gate_ptr + rows * K + j, mask=rm, other=0.0).to(tl.float32)
                v = tl.where(gw[:, None] == 0.0, 0.0, v * gw[:, None])
            acc += v
        tl.store(out_ptr + rows[:, None] * sout64 + cols[None, :], acc.to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _rmsnorm_scale_bwd_partial_kernel(
        z_pre_ptr, inv_rms_ptr, norm_w_ptr, dy_fp32_ptr, dy_bf16_ptr,
        dz_pre_ptr, dw_part_ptr,
        T, D, scale,
        stride_zp, stride_dyf, stride_dyb, stride_dzp, stride_dwp,
        HAS_DY_FP32: tl.constexpr, HAS_DY_BF16: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        cid = tl.program_id(0).to(tl.int64)
        num_ctas = tl.num_programs(0).to(tl.int64)
        T64 = tl.full((), 0, tl.int64) + T
        per_cta = (T64 + num_ctas - 1) // num_ctas
        t_beg = cid * per_cta
        t_end = tl.minimum(t_beg + per_cta, T64)

        cols = tl.arange(0, BLOCK_D).to(tl.int64)
        cm = cols < D
        nw = tl.load(norm_w_ptr + cols, mask=cm, other=0.0).to(tl.float32)
        dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        inv_D = 1.0 / D

        szp64 = tl.full((), 0, tl.int64) + stride_zp
        sdyf64 = tl.full((), 0, tl.int64) + stride_dyf
        sdyb64 = tl.full((), 0, tl.int64) + stride_dyb
        sdzp64 = tl.full((), 0, tl.int64) + stride_dzp
        sdwp64 = tl.full((), 0, tl.int64) + stride_dwp

        t0 = t_beg
        while t0 < t_end:
            rows = t0 + tl.arange(0, BLOCK_T).to(tl.int64)
            rm = rows < t_end
            m = rm[:, None] & cm[None, :]
            zp = tl.load(z_pre_ptr + rows[:, None] * szp64 + cols[None, :], mask=m, other=0.0).to(tl.float32)
            ir = tl.load(inv_rms_ptr + rows, mask=rm, other=0.0).to(tl.float32)
            dy = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)
            if HAS_DY_FP32:
                dy += tl.load(dy_fp32_ptr + rows[:, None] * sdyf64 + cols[None, :], mask=m, other=0.0).to(tl.float32)
            if HAS_DY_BF16:
                dy += tl.load(dy_bf16_ptr + rows[:, None] * sdyb64 + cols[None, :], mask=m, other=0.0).to(tl.float32)
            dy_s = dy * scale
            z_hat = zp * ir[:, None]
            dw_acc += tl.sum(tl.where(m, dy_s * z_hat, 0.0), axis=0)
            g = dy_s * nw[None, :]
            dot = tl.sum(tl.where(m, g * z_hat, 0.0), axis=1) * inv_D
            dzp = ir[:, None] * (g - z_hat * dot[:, None])
            tl.store(dz_pre_ptr + rows[:, None] * sdzp64 + cols[None, :], dzp.to(dz_pre_ptr.dtype.element_ty), mask=m)
            t0 += BLOCK_T

        tl.store(dw_part_ptr + cid * sdwp64 + cols, dw_acc, mask=cm)

    @triton.jit
    def _decode_fused_expert_kernel(
        x_ptr, src_ptr, slot_ptr, gate_ptr, w1_ptr, w2_ptr, offs_ptr,
        te_ptr, ts_ptr, ntiles_ptr, act_exp_ptr,
        oslot_ptr, out_ptr,
        D, Fdim, Hdim, Dout, K_TOP, N_PER_GROUP, M_PER_GROUP,
        stride_x, stride_w1e, stride_w2e, stride_os, stride_oj, stride_out,
        BM: tl.constexpr, BD: tl.constexpr, BF: tl.constexpr,
        ACT: tl.constexpr, USE_ACTIVE_MAP: tl.constexpr,
    ):
        """Low-batch (B=1..64 decode) fused W1 -> Act -> W2 -> O_slot (zero HBM writes of H or A)."""
        pid = tl.program_id(0).to(tl.int64)
        n_tiles = tl.load(ntiles_ptr)
        if pid >= n_tiles:
            return
        e_loc = tl.load(te_ptr + pid)
        if e_loc < 0:
            return
        if USE_ACTIVE_MAP:
            lut_v = tl.load(act_exp_ptr + e_loc.to(tl.int64))
            if (lut_v < 0) | (lut_v >= N_PER_GROUP):
                return
            g_id = e_loc // M_PER_GROUP
            e_glob = g_id * N_PER_GROUP + lut_v
        else:
            e_glob = e_loc
        r0 = tl.load(ts_ptr + pid)
        r1 = tl.load(offs_ptr + e_loc.to(tl.int64))
        rows = (r0 + tl.arange(0, BM)).to(tl.int64)
        rm = rows < r1
        src = tl.load(src_ptr + rows, mask=rm, other=0).to(tl.int64)
        slot = tl.load(slot_ptr + rows, mask=rm, other=0).to(tl.int64)

        d_ar = tl.arange(0, BD).to(tl.int64)
        dm = d_ar < D
        dom = d_ar < Dout
        sx64 = tl.full((), 0, tl.int64) + stride_x
        sw1e64 = tl.full((), 0, tl.int64) + stride_w1e
        sw2e64 = tl.full((), 0, tl.int64) + stride_w2e
        D64 = tl.full((), 0, tl.int64) + D
        F64_i = tl.full((), 0, tl.int64) + Fdim

        x_tile = tl.load(x_ptr + src[:, None] * sx64 + d_ar[None, :], mask=rm[:, None] & dm[None, :], other=0.0)
        w1_base = w1_ptr + e_glob.to(tl.int64) * sw1e64
        w2_base = w2_ptr + e_glob.to(tl.int64) * sw2e64

        acc_o = tl.zeros([BM, BD], dtype=tl.float32)
        for f0 in range(0, Fdim, BF):
            ff = (f0 + tl.arange(0, BF)).to(tl.int64)
            fm = ff < Fdim
            w1g = tl.load(w1_base + ff[None, :] * D64 + d_ar[:, None], mask=dm[:, None] & fm[None, :], other=0.0)
            hg = tl.dot(x_tile, w1g).to(tl.bfloat16).to(tl.float32)
            if ACT == 0:
                w1u = tl.load(w1_base + (ff + F64_i)[None, :] * D64 + d_ar[:, None], mask=dm[:, None] & fm[None, :], other=0.0)
                hu = tl.dot(x_tile, w1u).to(tl.bfloat16).to(tl.float32)
                sl_d = hg * tl.sigmoid(hg)
                a = tl.where((sl_d == 0.0) | (hu == 0.0), 0.0, sl_d * hu).to(tl.bfloat16)
            else:
                rl = tl.where(hg <= 0.0, 0.0, hg)
                a = (rl * rl).to(tl.bfloat16)
            w2t = tl.load(w2_base + d_ar[None, :] * F64_i + ff[:, None], mask=fm[:, None] & dom[None, :], other=0.0)
            acc_o = tl.dot(a, w2t, acc_o)

        o_bf16 = acc_o.to(tl.bfloat16)
        sos64 = tl.full((), 0, tl.int64) + stride_os
        soj64 = tl.full((), 0, tl.int64) + stride_oj
        sout64 = tl.full((), 0, tl.int64) + stride_out

        if K_TOP == 1:
            gw = tl.load(gate_ptr + src, mask=rm, other=0.0).to(tl.float32)
            res = tl.where(gw[:, None] == 0.0, 0.0, o_bf16.to(tl.float32) * gw[:, None]).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + src[:, None] * sout64 + d_ar[None, :], res, mask=rm[:, None] & dom[None, :])
        else:
            tl.store(oslot_ptr + src[:, None] * sos64 + slot[:, None] * soj64 + d_ar[None, :],
                     o_bf16, mask=rm[:, None] & dom[None, :])


# =============================================================================
# 2. Blackwell sm_103 Gluon (tcgen05 + TMA + TMEM) Kernels
# =============================================================================

if _HAS_GLUON:

    @gluon.jit
    def _load_tmem128_4_slice64(c0, c1, c2, c3, idx: ttgl.constexpr, lay: ttgl.constexpr):
        blk: ttgl.constexpr = idx // 2
        half: ttgl.constexpr = (idx % 2) * 64
        c = c0 if blk == 0 else (c1 if blk == 1 else (c2 if blk == 2 else c3))
        return ttgl.convert_layout(c.slice(half, 64).load(), lay)

    @gluon.jit
    def _load_tmem128_4_slice32(c0, c1, c2, c3, idx32: ttgl.constexpr, lay: ttgl.constexpr):
        blk: ttgl.constexpr = idx32 // 4
        col: ttgl.constexpr = (idx32 % 4) * 32
        c = c0 if blk == 0 else (c1 if blk == 1 else (c2 if blk == 2 else c3))
        return ttgl.convert_layout(c.slice(col, 32).load(), lay)

    @gluon.jit
    def _load_tmem128_2_slice64(c0, c1, idx: ttgl.constexpr, lay: ttgl.constexpr):
        blk: ttgl.constexpr = idx // 2
        half: ttgl.constexpr = (idx % 2) * 64
        c = c0 if blk == 0 else c1
        return ttgl.convert_layout(c.slice(half, 64).load(), lay)

    @gluon.jit
    def _load_tmem128_2_slice32(c0, c1, idx32: ttgl.constexpr, lay: ttgl.constexpr):
        blk: ttgl.constexpr = idx32 // 4
        col: ttgl.constexpr = (idx32 % 4) * 32
        c = c0 if blk == 0 else c1
        return ttgl.convert_layout(c.slice(col, 32).load(), lay)

    @gluon.jit
    def _w2_resident_step(a_tmem, w2c, o0, o1, step: ttgl.constexpr, ND_OUT_128: ttgl.constexpr, use_acc_o, bar_mma):
        kh: ttgl.constexpr = step // ND_OUT_128
        db: ttgl.constexpr = step % ND_OUT_128
        acc_o = o0 if db == 0 else o1
        a_sub = a_tmem.slice(kh * 64, 64)
        tcgen05_mma(a_sub, w2c.permute((1, 0)), acc_o, use_acc=(use_acc_o | (kh > 0)), mbarriers=[bar_mma])

    @gluon.jit
    def _load_tmem128_1_slice32(c, sc: ttgl.constexpr, sub: ttgl.constexpr, lay: ttgl.constexpr):
        col: ttgl.constexpr = sc * 64 + sub * 32
        return ttgl.convert_layout(c.slice(col, 32).load(), lay)

    @gluon.jit
    def _load_tmem128_1_slice16(c, sc: ttgl.constexpr, sub: ttgl.constexpr, lay: ttgl.constexpr):
        col: ttgl.constexpr = sc * 64 + sub * 16
        return ttgl.convert_layout(c.slice(col, 16).load(), lay)

    @gluon.jit
    def _load_tmem128_2_slice16(c0, c1, idx16: ttgl.constexpr, lay: ttgl.constexpr):
        blk: ttgl.constexpr = idx16 // 8
        col: ttgl.constexpr = (idx16 % 8) * 16
        c = c0 if blk == 0 else c1
        return ttgl.convert_layout(c.slice(col, 16).load(), lay)

    @gluon.jit
    def _load_tmem128_1_slice16_dyn(c, sc: ttgl.constexpr, sub, lay: ttgl.constexpr):
        base: ttgl.constexpr = sc * 64
        if sub == 0:
            return ttgl.convert_layout(c.slice(base, 16).load(), lay)
        elif sub == 1:
            return ttgl.convert_layout(c.slice(base + 16, 16).load(), lay)
        elif sub == 2:
            return ttgl.convert_layout(c.slice(base + 32, 16).load(), lay)
        else:
            return ttgl.convert_layout(c.slice(base + 48, 16).load(), lay)

    @gluon.jit
    def _load_tmem128_2_slice16_dyn(c0, c1, sc: ttgl.constexpr, sub, lay: ttgl.constexpr):
        blk: ttgl.constexpr = sc // 2
        base: ttgl.constexpr = (sc % 2) * 64
        c = c0 if blk == 0 else c1
        if sub == 0:
            return ttgl.convert_layout(c.slice(base, 16).load(), lay)
        elif sub == 1:
            return ttgl.convert_layout(c.slice(base + 16, 16).load(), lay)
        elif sub == 2:
            return ttgl.convert_layout(c.slice(base + 32, 16).load(), lay)
        else:
            return ttgl.convert_layout(c.slice(base + 48, 16).load(), lay)

    @gluon.jit
    def _load_tmem128_2_slice8(c0, c1, idx8: ttgl.constexpr, lay: ttgl.constexpr):
        blk: ttgl.constexpr = idx8 // 16
        col: ttgl.constexpr = (idx8 % 16) * 8
        c = c0 if blk == 0 else c1
        return ttgl.convert_layout(c.slice(col, 8).load(), lay)

    @gluon.jit
    def _load_tmem128_2_slice8_dyn(c0, c1, c_blk: ttgl.constexpr, sub, lay: ttgl.constexpr):
        blk: ttgl.constexpr = c_blk // 2
        base: ttgl.constexpr = (c_blk % 2) * 64
        d = c0 if blk == 0 else c1
        if sub == 0:
            return ttgl.convert_layout(d.slice(base, 8).load(), lay)
        elif sub == 1:
            return ttgl.convert_layout(d.slice(base + 8, 8).load(), lay)
        elif sub == 2:
            return ttgl.convert_layout(d.slice(base + 16, 8).load(), lay)
        elif sub == 3:
            return ttgl.convert_layout(d.slice(base + 24, 8).load(), lay)
        elif sub == 4:
            return ttgl.convert_layout(d.slice(base + 32, 8).load(), lay)
        elif sub == 5:
            return ttgl.convert_layout(d.slice(base + 40, 8).load(), lay)
        elif sub == 6:
            return ttgl.convert_layout(d.slice(base + 48, 8).load(), lay)
        else:
            return ttgl.convert_layout(d.slice(base + 56, 8).load(), lay)

    @gluon.jit
    def _w2_resident_prefetch(
        w2_desc, w2_base, f0, next_step: ttgl.constexpr, ND_OUT_128: ttgl.constexpr,
        bar, smem, W_BYTES: ttgl.constexpr,
    ):
        nkh: ttgl.constexpr = next_step // ND_OUT_128
        ndb: ttgl.constexpr = next_step % ND_OUT_128
        mbarrier.expect(bar, W_BYTES)
        tma.async_load(w2_desc, [w2_base + ndb * 128, f0 + nkh * 64], bar, smem)

    # -------------------------------------------------------------------------
    # 2A0. Pillar 2 — 2-CTA/SM X-Resident Overlapped-MMA FC1 + SwiGLU/ReLU^2
    #      (TMEM=256 -> 2 CTAs/SM = 304 CTAs! SMEM=80.1K (D=192) / 96.1K (D=256), 0 spills!)
    # -------------------------------------------------------------------------
    @gluon.jit
    def _gluon_fc1_2cta_kernel(
        x_desc,          # 2D [S, D] bf16, block [1, 64] (TMA gather4!)
        w1_desc,         # 2D [E * Hdim, D] bf16, block [128, 64]
        w1_desc64,       # 2D [E * Hdim, D] bf16, block [64, 64] (exact 64-col tail pass for F=192!)
        src_ptr, offs_ptr, te_ptr, ts_ptr, ntiles_ptr, h_ptr, a_ptr,
        S, D, Fdim, Hdim, stride_h, stride_a,
        ND: ttgl.constexpr,      # cdiv(D, 64) in {1, 2, 3, 4}
        NF_128: ttgl.constexpr,  # cdiv(Fdim, 128) in {1, 2}
        NF_64: ttgl.constexpr,   # Fdim // 64 in {1, 2, 3, 4}
        SAVE_H: ttgl.constexpr,
        ACT: ttgl.constexpr,
    ):
        """2-CTA/SM (TMEM=256) X-resident overlapped-MMA FC1 + SwiGLU/ReLU^2 (exact 64-col tail pass for F=192)."""
        x_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [ND, 128, 64], x_desc.layout)
        w_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [2, 128, 64], w1_desc.layout)

        tm128: ttgl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        c0 = allocate_tensor_memory(ttgl.float32, [128, 128], tm128)
        DO_C1: ttgl.constexpr = (ACT == 0) or (NF_128 > 1)
        c1 = allocate_tensor_memory(ttgl.float32, [128, 128], tm128) if DO_C1 else c0

        bar_x = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_w0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_w1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_mma0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_mma1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_x, count=1); mbarrier.init(bar_w0, count=1); mbarrier.init(bar_w1, count=1)
        mbarrier.init(bar_mma0, count=1); mbarrier.init(bar_mma1, count=1)
        ttgl.barrier()

        g_lay: ttgl.constexpr = ttgl.SliceLayout(1, ttgl.BlockedLayout([32, 1], [1, 32], [4, 1], [0, 1]))
        epi16_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 16], [32, 1], [4, 1], [1, 0])
        ar_g = ttgl.arange(0, 128, layout=g_lay)
        ar_r_e16 = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, epi16_lay)).to(ttgl.int64)
        ar_c_e16 = ttgl.arange(0, 16, layout=ttgl.SliceLayout(0, epi16_lay))

        sh64 = ttgl.full((), stride_h, ttgl.int64)
        sa64 = ttgl.full((), stride_a, ttgl.int64)
        F64_i = ttgl.full((), Fdim, ttgl.int64)
        n_tiles = ttgl.load(ntiles_ptr); num_ctas = ttgl.num_programs(0); cid = ttgl.program_id(0)
        per_cta = (n_tiles + num_ctas - 1) // num_ctas
        t_beg = cid * per_cta; t_end = ttgl.minimum(t_beg + per_cta, n_tiles)

        px = 0; pw0 = 0; pw1 = 0; pm0 = 0; pm1 = 0
        X_BYTES: ttgl.constexpr = ND * 128 * 64 * 2
        W_BYTES: ttgl.constexpr = 128 * 64 * 2
        W64_BYTES: ttgl.constexpr = 64 * 64 * 2
        N_PASSES: ttgl.constexpr = NF_128 if ACT == 0 else 1

        for t_idx in range(t_beg, t_end):
            t64 = t_idx.to(ttgl.int64)
            e = ttgl.load(te_ptr + t64)
            if e >= 0:
                r0 = ttgl.load(ts_ptr + t64); r1 = ttgl.load(offs_ptr + e.to(ttgl.int64))
                rows_g = r0 + ar_g; rm_g = rows_g < r1
                src_g = ttgl.load(src_ptr + rows_g.to(ttgl.int64), mask=rm_g, other=0).to(ttgl.int32)
                x_offs = ttgl.where(rm_g, src_g, S)
                w_base = e * Hdim

                # Overlap full X gather with first W1 TMA load!
                mbarrier.expect(bar_x, X_BYTES)
                for kd in ttgl.static_range(ND):
                    tma.async_gather(x_desc, x_offs, kd * 64, bar_x, x_smem.index(kd))
                FIRST_HALF: ttgl.constexpr = (NF_64 == 1)
                if FIRST_HALF:
                    mbarrier.expect(bar_w0, W64_BYTES)
                    tma.async_load(w1_desc64, [w_base, 0], bar_w0, w_smem.index(0).slice(0, 64, dim=0))
                else:
                    mbarrier.expect(bar_w0, W_BYTES)
                    tma.async_load(w1_desc, [w_base, 0], bar_w0, w_smem.index(0))
                mbarrier.wait(bar_x, px); px ^= 1

                r0_64 = r0.to(ttgl.int64); r1_64 = r1.to(ttgl.int64)
                rows_e16 = r0_64 + ar_r_e16; rm_e16 = rows_e16 < r1_64
                row_a = a_ptr + rows_e16[:, None] * sa64
                row_h = h_ptr + rows_e16[:, None] * sh64

                for p in ttgl.static_range(N_PASSES):
                    p_off = p * 128
                    w0_row = w_base + p_off
                    w1_row = (w_base + Fdim + p_off) if ACT == 0 else (w_base + 128)
                    IS_HALF_PASS = (ACT == 0) and ((p * 2 + 1) == NF_64)
                    IS_HALF_C1 = (ACT == 1) and (NF_64 == 3)

                    if p > 0:
                        if IS_HALF_PASS:
                            mbarrier.expect(bar_w0, W64_BYTES)
                            tma.async_load(w1_desc64, [w0_row, 0], bar_w0, w_smem.index(0).slice(0, 64, dim=0))
                        else:
                            mbarrier.expect(bar_w0, W_BYTES)
                            tma.async_load(w1_desc, [w0_row, 0], bar_w0, w_smem.index(0))

                    for kd in ttgl.static_range(ND):
                        k0 = kd * 64
                        use_acc = kd > 0
                        if DO_C1:
                            mbarrier.wait(bar_w0, pw0); pw0 ^= 1
                            if IS_HALF_PASS or IS_HALF_C1:
                                mbarrier.expect(bar_w1, W64_BYTES)
                                tma.async_load(w1_desc64, [w1_row, k0], bar_w1, w_smem.index(1).slice(0, 64, dim=0))
                            else:
                                mbarrier.expect(bar_w1, W_BYTES)
                                tma.async_load(w1_desc, [w1_row, k0], bar_w1, w_smem.index(1))
                            if IS_HALF_PASS:
                                tcgen05_mma(x_smem.index(kd), w_smem.index(0).slice(0, 64, dim=0).permute((1, 0)),
                                            c0.slice(0, 64), use_acc=use_acc, mbarriers=[bar_mma0])
                            else:
                                tcgen05_mma(x_smem.index(kd), w_smem.index(0).permute((1, 0)), c0,
                                            use_acc=use_acc, mbarriers=[bar_mma0])
                            mbarrier.wait(bar_w1, pw1); pw1 ^= 1
                            if IS_HALF_PASS or IS_HALF_C1:
                                tcgen05_mma(x_smem.index(kd), w_smem.index(1).slice(0, 64, dim=0).permute((1, 0)),
                                            c1.slice(0, 64), use_acc=use_acc, mbarriers=[bar_mma1])
                            else:
                                tcgen05_mma(x_smem.index(kd), w_smem.index(1).permute((1, 0)), c1,
                                            use_acc=use_acc, mbarriers=[bar_mma1])
                            mbarrier.wait(bar_mma0, pm0); pm0 ^= 1
                            if kd + 1 < ND:
                                if IS_HALF_PASS:
                                    mbarrier.expect(bar_w0, W64_BYTES)
                                    tma.async_load(w1_desc64, [w0_row, (kd + 1) * 64], bar_w0, w_smem.index(0).slice(0, 64, dim=0))
                                else:
                                    mbarrier.expect(bar_w0, W_BYTES)
                                    tma.async_load(w1_desc, [w0_row, (kd + 1) * 64], bar_w0, w_smem.index(0))
                            mbarrier.wait(bar_mma1, pm1); pm1 ^= 1
                        else:
                            if (kd & 1) == 0:
                                mbarrier.wait(bar_w0, pw0); pw0 ^= 1
                                if kd + 1 < ND:
                                    if FIRST_HALF:
                                        mbarrier.expect(bar_w1, W64_BYTES)
                                        tma.async_load(w1_desc64, [w0_row, (kd + 1) * 64], bar_w1, w_smem.index(1).slice(0, 64, dim=0))
                                    else:
                                        mbarrier.expect(bar_w1, W_BYTES)
                                        tma.async_load(w1_desc, [w0_row, (kd + 1) * 64], bar_w1, w_smem.index(1))
                                if FIRST_HALF:
                                    tcgen05_mma(x_smem.index(kd), w_smem.index(0).slice(0, 64, dim=0).permute((1, 0)),
                                                c0.slice(0, 64), use_acc=use_acc, mbarriers=[bar_mma0])
                                else:
                                    tcgen05_mma(x_smem.index(kd), w_smem.index(0).permute((1, 0)), c0,
                                                use_acc=use_acc, mbarriers=[bar_mma0])
                            else:
                                mbarrier.wait(bar_w1, pw1); pw1 ^= 1
                                if kd + 1 < ND:
                                    if FIRST_HALF:
                                        mbarrier.expect(bar_w0, W64_BYTES)
                                        tma.async_load(w1_desc64, [w0_row, (kd + 1) * 64], bar_w0, w_smem.index(0).slice(0, 64, dim=0))
                                    else:
                                        mbarrier.expect(bar_w0, W_BYTES)
                                        tma.async_load(w1_desc, [w0_row, (kd + 1) * 64], bar_w0, w_smem.index(0))
                                if FIRST_HALF:
                                    tcgen05_mma(x_smem.index(kd), w_smem.index(1).slice(0, 64, dim=0).permute((1, 0)),
                                                c0.slice(0, 64), use_acc=use_acc, mbarriers=[bar_mma0])
                                else:
                                    tcgen05_mma(x_smem.index(kd), w_smem.index(1).permute((1, 0)), c0,
                                                use_acc=use_acc, mbarriers=[bar_mma0])
                            mbarrier.wait(bar_mma0, pm0); pm0 ^= 1

                    # Coalesced 32B/thread epilogue with runtime sub-loop (0 spills under L2 + 1 barrier per 64-col block!)
                    if ACT == 0:
                        for sc in ttgl.static_range(2):
                            if (sc == 0) or (not IS_HALF_PASS):
                                col0 = p * 128 + sc * 64
                                for sub in range(0, 4):
                                    hg_bf16 = _load_tmem128_1_slice16_dyn(c0, sc, sub, epi16_lay).to(ttgl.bfloat16)
                                    hu_bf16 = _load_tmem128_1_slice16_dyn(c1, sc, sub, epi16_lay).to(ttgl.bfloat16)
                                    gf = hg_bf16.to(ttgl.float32); uf = hu_bf16.to(ttgl.float32)
                                    av_bf16 = ttgl.where(((gf * (1.0 / (1.0 + ttgl.exp(-gf)))) == 0.0) | (uf == 0.0), 0.0, gf * (1.0 / (1.0 + ttgl.exp(-gf))) * uf).to(ttgl.bfloat16)
                                    c_off = (col0 + sub * 16) + ar_c_e16
                                    ttgl.store(row_a + c_off[None, :], av_bf16, mask=rm_e16[:, None])
                                    if SAVE_H:
                                        ttgl.store(row_h + c_off[None, :], hg_bf16, mask=rm_e16[:, None])
                                        ttgl.store(row_h + (F64_i + c_off[None, :]), hu_bf16, mask=rm_e16[:, None])
                                ttgl.barrier()
                    else:
                        for sc in ttgl.static_range(NF_64):
                            col0 = sc * 64
                            for sub in range(0, 4):
                                hg_bf16 = _load_tmem128_2_slice16_dyn(c0, c1, sc, sub, epi16_lay).to(ttgl.bfloat16)
                                gf = hg_bf16.to(ttgl.float32)
                                rl = ttgl.where(gf <= 0.0, 0.0, gf)
                                av_bf16 = (rl * rl).to(ttgl.bfloat16)
                                c_off = (col0 + sub * 16) + ar_c_e16
                                ttgl.store(row_a + c_off[None, :], av_bf16, mask=rm_e16[:, None])
                                if SAVE_H:
                                    ttgl.store(row_h + c_off[None, :], hg_bf16, mask=rm_e16[:, None])
                            ttgl.barrier()

        mbarrier.invalidate(bar_x); mbarrier.invalidate(bar_w0); mbarrier.invalidate(bar_w1)
        mbarrier.invalidate(bar_mma0); mbarrier.invalidate(bar_mma1)

    # -------------------------------------------------------------------------
    # 2A. Pillar 2 — Persistent BN=128 Gluon tcgen05 + TMA-Gather FC1 + Act
    #     (68.1 KiB SMEM, 0 spills, 128x128 MMAs, concurrent 3-way TMA store!)
    # -------------------------------------------------------------------------
    @gluon.jit
    def _gluon_fc1_bn128_kernel(
        x_desc,          # 2D [S, D] bf16, block [1, 64] (TMA gather4!)
        w1_desc,         # 2D [E * Hdim, D] bf16, block [128, 64]
        h_desc,          # 2D [R, Hdim] bf16, block [128, 64]
        a_desc,          # 2D [R, Fdim] bf16, block [128, 64]
        src_ptr,         # [R] int32
        offs_ptr,        # [E] int32
        te_ptr,          # [P] int32
        ts_ptr,          # [P] int32
        ntiles_ptr,      # [1] int32
        h_ptr,           # [R, Hdim] bf16
        a_ptr,           # [R, Fdim] bf16
        S,
        D,
        Fdim,
        Hdim,
        stride_h,
        stride_a,
        NH_128: ttgl.constexpr,  # cdiv(Hdim, 128): SwiGLU F=64/128/192/256 -> 1/2/3/4; ReLU^2 -> 1/2
        NF_64: ttgl.constexpr,   # Fdim // 64 in {1, 2, 3, 4}
        SAVE_H: ttgl.constexpr,
        ACT: ttgl.constexpr,
    ):
        """Persistent sm_103 Gluon BN=128 Full-F FC1 + SwiGLU/ReLU^2 (68.1 KiB SMEM, 0 spills)."""
        a_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [2, 128, 64], x_desc.layout)
        w_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [2, 128, 64], w1_desc.layout)

        tm128: ttgl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        c0 = allocate_tensor_memory(ttgl.float32, [128, 128], tm128)
        c1 = allocate_tensor_memory(ttgl.float32, [128, 128], tm128) if NH_128 > 1 else c0
        c2 = allocate_tensor_memory(ttgl.float32, [128, 128], tm128) if NH_128 > 2 else c0
        c3 = allocate_tensor_memory(ttgl.float32, [128, 128], tm128) if NH_128 > 3 else c0

        bar_a0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_a1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_w0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_w1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_mma = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_a0, count=1)
        mbarrier.init(bar_a1, count=1)
        mbarrier.init(bar_w0, count=1)
        mbarrier.init(bar_w1, count=1)
        mbarrier.init(bar_mma, count=1)
        ttgl.barrier()

        g_lay: ttgl.constexpr = ttgl.SliceLayout(1, ttgl.BlockedLayout([32, 1], [1, 32], [4, 1], [0, 1]))
        epi32_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 32], [32, 1], [4, 1], [1, 0])
        ar_g = ttgl.arange(0, 128, layout=g_lay)
        ar_r_e32 = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, epi32_lay)).to(ttgl.int64)
        ar_c_e32 = ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, epi32_lay)).to(ttgl.int64)

        sh64 = ttgl.full((), stride_h, ttgl.int64)
        sa64 = ttgl.full((), stride_a, ttgl.int64)
        F64_i = ttgl.full((), Fdim, ttgl.int64)
        n_k = (D + 63) // 64
        n_tiles = ttgl.load(ntiles_ptr)
        num_ctas = ttgl.num_programs(0)
        cid = ttgl.program_id(0)
        per_cta = (n_tiles + num_ctas - 1) // num_ctas
        t_beg = cid * per_cta
        t_end = ttgl.minimum(t_beg + per_cta, n_tiles)

        pa0 = 0
        pa1 = 0
        pw0 = 0
        pw1 = 0
        pmma = 0
        A_BYTES: ttgl.constexpr = 128 * 64 * 2
        W_BYTES: ttgl.constexpr = 128 * 64 * 2

        for t_idx in range(t_beg, t_end):
            t64 = t_idx.to(ttgl.int64)
            e = ttgl.load(te_ptr + t64)
            if e >= 0:
                r0 = ttgl.load(ts_ptr + t64)
                r1 = ttgl.load(offs_ptr + e.to(ttgl.int64))
                rows_g = r0 + ar_g
                rm_g = rows_g < r1
                src_g = ttgl.load(src_ptr + rows_g.to(ttgl.int64), mask=rm_g, other=0).to(ttgl.int32)
                x_offs = ttgl.where(rm_g, src_g, S)
                w_row_base = e * Hdim

                mbarrier.expect(bar_a0, A_BYTES)
                tma.async_gather(x_desc, x_offs, 0, bar_a0, a_smem.index(0))
                mbarrier.expect(bar_w0, W_BYTES)
                tma.async_load(w1_desc, [w_row_base, 0], bar_w0, w_smem.index(0))
                w_slot = 0

                for ki in range(0, n_k):
                    k0 = ki * 64
                    k_slot = ki & 1
                    use_acc = ki > 0
                    if k_slot == 0:
                        mbarrier.wait(bar_a0, pa0)
                        pa0 ^= 1
                        a_cur = a_smem.index(0)
                    else:
                        mbarrier.wait(bar_a1, pa1)
                        pa1 ^= 1
                        a_cur = a_smem.index(1)

                    if ki + 1 < n_k:
                        k_nxt = (ki + 1) * 64
                        if k_slot == 0:
                            mbarrier.expect(bar_a1, A_BYTES)
                            tma.async_gather(x_desc, x_offs, k_nxt, bar_a1, a_smem.index(1))
                        else:
                            mbarrier.expect(bar_a0, A_BYTES)
                            tma.async_gather(x_desc, x_offs, k_nxt, bar_a0, a_smem.index(0))

                    for s in ttgl.static_range(NH_128):
                        if w_slot == 0:
                            mbarrier.wait(bar_w0, pw0)
                            pw0 ^= 1
                            w_cur = w_smem.index(0)
                        else:
                            mbarrier.wait(bar_w1, pw1)
                            pw1 ^= 1
                            w_cur = w_smem.index(1)

                        if s + 1 < NH_128:
                            n_off_next = (s + 1) * 128
                            if w_slot == 0:
                                mbarrier.expect(bar_w1, W_BYTES)
                                tma.async_load(w1_desc, [w_row_base + n_off_next, k0], bar_w1, w_smem.index(1))
                            else:
                                mbarrier.expect(bar_w0, W_BYTES)
                                tma.async_load(w1_desc, [w_row_base + n_off_next, k0], bar_w0, w_smem.index(0))
                        elif ki + 1 < n_k:
                            k_nxt = (ki + 1) * 64
                            if w_slot == 0:
                                mbarrier.expect(bar_w1, W_BYTES)
                                tma.async_load(w1_desc, [w_row_base, k_nxt], bar_w1, w_smem.index(1))
                            else:
                                mbarrier.expect(bar_w0, W_BYTES)
                                tma.async_load(w1_desc, [w_row_base, k_nxt], bar_w0, w_smem.index(0))

                        acc_dst = c0 if s == 0 else (c1 if s == 1 else (c2 if s == 2 else c3))
                        tcgen05_mma(a_cur, w_cur.permute((1, 0)), acc_dst, use_acc=use_acc, mbarriers=[bar_mma])
                        mbarrier.wait(bar_mma, pmma)
                        pmma ^= 1
                        w_slot ^= 1

                # Epilogue: CroissAttn F1 bit-exact + 32-col zero-spill slicing + concurrent 3-way TMA stores!
                is_full = (r0 + 128) <= r1
                r0_64 = r0.to(ttgl.int64)
                r1_64 = r1.to(ttgl.int64)
                rows_e32 = r0_64 + ar_r_e32
                rm_e32 = rows_e32 < r1_64

                for sc in ttgl.static_range(NF_64):
                    col0 = sc * 64
                    if is_full:
                        tma.store_wait(0)
                        ttgl.barrier()
                    for sub in ttgl.static_range(2):
                        hg_bf16 = _load_tmem128_4_slice32(c0, c1, c2, c3, sc * 2 + sub, epi32_lay).to(ttgl.bfloat16)
                        gf = hg_bf16.to(ttgl.float32)
                        if ACT == 0:
                            hu_bf16 = _load_tmem128_4_slice32(c0, c1, c2, c3, (sc + NF_64) * 2 + sub, epi32_lay).to(ttgl.bfloat16)
                            uf = hu_bf16.to(ttgl.float32)
                            av_bf16 = ttgl.where(((gf * (1.0 / (1.0 + ttgl.exp(-gf)))) == 0.0) | (uf == 0.0), 0.0, gf * (1.0 / (1.0 + ttgl.exp(-gf))) * uf).to(ttgl.bfloat16)
                        else:
                            rl = ttgl.where(gf <= 0.0, 0.0, gf)
                            av_bf16 = (rl * rl).to(ttgl.bfloat16)

                        if is_full:
                            a_smem.index(0).slice(sub * 32, 32, dim=1).store(av_bf16)
                            if SAVE_H:
                                a_smem.index(1).slice(sub * 32, 32, dim=1).store(hg_bf16)
                                if ACT == 0:
                                    w_smem.index(0).slice(sub * 32, 32, dim=1).store(hu_bf16)
                        else:
                            cols_e32 = (col0 + sub * 32) + ar_c_e32
                            om = rm_e32[:, None] & (cols_e32[None, :] < F64_i)
                            ttgl.store(a_ptr + rows_e32[:, None] * sa64 + cols_e32[None, :], av_bf16, mask=om)
                            if SAVE_H:
                                hp = h_ptr + rows_e32[:, None] * sh64 + cols_e32[None, :]
                                ttgl.store(hp, hg_bf16, mask=om)
                                if ACT == 0:
                                    ttgl.store(hp + F64_i, hu_bf16, mask=om)

                    if is_full:
                        fence_async_shared()
                        ttgl.barrier()
                        tma.async_store(a_desc, [r0, col0], a_smem.index(0))
                        if SAVE_H:
                            tma.async_store(h_desc, [r0, col0], a_smem.index(1))
                            if ACT == 0:
                                tma.async_store(h_desc, [r0, Fdim + col0], w_smem.index(0))

                tma.store_wait(0)
                ttgl.barrier()

        mbarrier.invalidate(bar_a0)
        mbarrier.invalidate(bar_a1)
        mbarrier.invalidate(bar_w0)
        mbarrier.invalidate(bar_w1)
        mbarrier.invalidate(bar_mma)

    # General BN=64 FC1 fallback for non-multiple-of-64 Fdim (e.g. F=96, F=40)
    @gluon.jit
    def _gluon_fc1_act_full_kernel(
        x_desc, w1_desc, h_desc, a_desc,
        src_ptr, offs_ptr, te_ptr, ts_ptr, ntiles_ptr, h_ptr, a_ptr,
        S, D, Fdim, Hdim, stride_h, stride_a,
        NF: ttgl.constexpr, SAVE_H: ttgl.constexpr, ACT: ttgl.constexpr,
    ):
        a_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [2, 128, 64], x_desc.layout)
        w_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [2, 64, 64], w1_desc.layout)

        tmem_lay: ttgl.constexpr = TensorMemoryLayout([128, 64], col_stride=1)
        g0 = allocate_tensor_memory(ttgl.float32, [128, 64], tmem_lay)
        g1 = allocate_tensor_memory(ttgl.float32, [128, 64], tmem_lay) if NF > 1 else g0
        g2 = allocate_tensor_memory(ttgl.float32, [128, 64], tmem_lay) if NF > 2 else g0
        g3 = allocate_tensor_memory(ttgl.float32, [128, 64], tmem_lay) if NF > 3 else g0
        u0 = allocate_tensor_memory(ttgl.float32, [128, 64], tmem_lay) if ACT == 0 else g0
        u1 = allocate_tensor_memory(ttgl.float32, [128, 64], tmem_lay) if (ACT == 0 and NF > 1) else g0
        u2 = allocate_tensor_memory(ttgl.float32, [128, 64], tmem_lay) if (ACT == 0 and NF > 2) else g0
        u3 = allocate_tensor_memory(ttgl.float32, [128, 64], tmem_lay) if (ACT == 0 and NF > 3) else g0

        bar_a0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_a1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_w0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_w1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_mma = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_a0, count=1); mbarrier.init(bar_a1, count=1)
        mbarrier.init(bar_w0, count=1); mbarrier.init(bar_w1, count=1); mbarrier.init(bar_mma, count=1)
        ttgl.barrier()

        g_lay: ttgl.constexpr = ttgl.SliceLayout(1, ttgl.BlockedLayout([32, 1], [1, 32], [4, 1], [0, 1]))
        epi32_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 32], [32, 1], [4, 1], [1, 0])
        ar_g = ttgl.arange(0, 128, layout=g_lay)
        ar_r_e32 = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, epi32_lay)).to(ttgl.int64)
        ar_c_e32 = ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, epi32_lay)).to(ttgl.int64)

        sh64 = ttgl.full((), stride_h, ttgl.int64); sa64 = ttgl.full((), stride_a, ttgl.int64)
        F64_i = ttgl.full((), Fdim, ttgl.int64)
        n_k = (D + 63) // 64
        n_tiles = ttgl.load(ntiles_ptr); num_ctas = ttgl.num_programs(0); cid = ttgl.program_id(0)
        per_cta = (n_tiles + num_ctas - 1) // num_ctas
        t_beg = cid * per_cta; t_end = ttgl.minimum(t_beg + per_cta, n_tiles)

        pa0 = 0; pa1 = 0; pw0 = 0; pw1 = 0; pmma = 0
        A_BYTES: ttgl.constexpr = 128 * 64 * 2
        W_BYTES: ttgl.constexpr = 64 * 64 * 2
        N_SUB: ttgl.constexpr = NF * (2 if ACT == 0 else 1)

        for t_idx in range(t_beg, t_end):
            t64 = t_idx.to(ttgl.int64)
            e = ttgl.load(te_ptr + t64)
            if e >= 0:
                r0 = ttgl.load(ts_ptr + t64); r1 = ttgl.load(offs_ptr + e.to(ttgl.int64))
                rows_g = r0 + ar_g; rm_g = rows_g < r1
                src_g = ttgl.load(src_ptr + rows_g.to(ttgl.int64), mask=rm_g, other=0).to(ttgl.int32)
                x_offs = ttgl.where(rm_g, src_g, S)
                w_row_base = e * Hdim

                mbarrier.expect(bar_a0, A_BYTES); tma.async_gather(x_desc, x_offs, 0, bar_a0, a_smem.index(0))
                mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w1_desc, [w_row_base, 0], bar_w0, w_smem.index(0))
                w_slot = 0

                for ki in range(0, n_k):
                    k0 = ki * 64; k_slot = ki & 1; use_acc = ki > 0
                    if k_slot == 0:
                        mbarrier.wait(bar_a0, pa0); pa0 ^= 1; a_cur = a_smem.index(0)
                    else:
                        mbarrier.wait(bar_a1, pa1); pa1 ^= 1; a_cur = a_smem.index(1)
                    if ki + 1 < n_k:
                        k_nxt = (ki + 1) * 64
                        if k_slot == 0:
                            mbarrier.expect(bar_a1, A_BYTES); tma.async_gather(x_desc, x_offs, k_nxt, bar_a1, a_smem.index(1))
                        else:
                            mbarrier.expect(bar_a0, A_BYTES); tma.async_gather(x_desc, x_offs, k_nxt, bar_a0, a_smem.index(0))

                    for s in ttgl.static_range(N_SUB):
                        if w_slot == 0:
                            mbarrier.wait(bar_w0, pw0); pw0 ^= 1; w_cur = w_smem.index(0)
                        else:
                            mbarrier.wait(bar_w1, pw1); pw1 ^= 1; w_cur = w_smem.index(1)
                        if s + 1 < N_SUB:
                            ns = s + 1
                            n_off_next = ((ns // 2) * 64 + (Fdim if (ns % 2) == 1 else 0)) if ACT == 0 else (ns * 64)
                            if w_slot == 0:
                                mbarrier.expect(bar_w1, W_BYTES); tma.async_load(w1_desc, [w_row_base + n_off_next, k0], bar_w1, w_smem.index(1))
                            else:
                                mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w1_desc, [w_row_base + n_off_next, k0], bar_w0, w_smem.index(0))
                        elif ki + 1 < n_k:
                            k_nxt = (ki + 1) * 64
                            if w_slot == 0:
                                mbarrier.expect(bar_w1, W_BYTES); tma.async_load(w1_desc, [w_row_base, k_nxt], bar_w1, w_smem.index(1))
                            else:
                                mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w1_desc, [w_row_base, k_nxt], bar_w0, w_smem.index(0))

                        if ACT == 0:
                            acc_dst = (
                                g0 if s == 0 else (u0 if s == 1 else (
                                g1 if s == 2 else (u1 if s == 3 else (
                                g2 if s == 4 else (u2 if s == 5 else (
                                g3 if s == 6 else u3))))))
                            )
                        else:
                            acc_dst = g0 if s == 0 else (g1 if s == 1 else (g2 if s == 2 else g3))
                        tcgen05_mma(a_cur, w_cur.permute((1, 0)), acc_dst, use_acc=use_acc, mbarriers=[bar_mma])
                        mbarrier.wait(bar_mma, pmma); pmma ^= 1; w_slot ^= 1

                is_full_row = (r0 + 128) <= r1
                r0_64 = r0.to(ttgl.int64); r1_64 = r1.to(ttgl.int64)
                rows_e32 = r0_64 + ar_r_e32; rm_e32 = rows_e32 < r1_64

                for c in ttgl.static_range(NF):
                    c0 = c * 64
                    acc_g = g0 if c == 0 else (g1 if c == 1 else (g2 if c == 2 else g3))
                    col_full = is_full_row & ((c0 + 64) <= Fdim)
                    if col_full:
                        tma.store_wait(0); ttgl.barrier()
                    for sub in ttgl.static_range(2):
                        hg_bf16 = ttgl.convert_layout(acc_g.slice(sub * 32, 32).load(), epi32_lay).to(ttgl.bfloat16)
                        gf = hg_bf16.to(ttgl.float32)
                        if ACT == 0:
                            acc_u = u0 if c == 0 else (u1 if c == 1 else (u2 if c == 2 else u3))
                            hu_bf16 = ttgl.convert_layout(acc_u.slice(sub * 32, 32).load(), epi32_lay).to(ttgl.bfloat16)
                            uf = hu_bf16.to(ttgl.float32)
                            av_bf16 = ttgl.where(((gf * (1.0 / (1.0 + ttgl.exp(-gf)))) == 0.0) | (uf == 0.0), 0.0, gf * (1.0 / (1.0 + ttgl.exp(-gf))) * uf).to(ttgl.bfloat16)
                        else:
                            rl = ttgl.where(gf <= 0.0, 0.0, gf)
                            av_bf16 = (rl * rl).to(ttgl.bfloat16)
                        if col_full:
                            a_smem.index(0).slice(sub * 32, 32, dim=1).store(av_bf16)
                            if SAVE_H:
                                a_smem.index(1).slice(sub * 32, 32, dim=1).store(hg_bf16)
                        else:
                            cols_e32 = (c0 + sub * 32) + ar_c_e32
                            om = rm_e32[:, None] & (cols_e32[None, :] < F64_i)
                            ttgl.store(a_ptr + rows_e32[:, None] * sa64 + cols_e32[None, :], av_bf16, mask=om)
                            if SAVE_H:
                                hp = h_ptr + rows_e32[:, None] * sh64 + cols_e32[None, :]
                                ttgl.store(hp, hg_bf16, mask=om)
                                if ACT == 0:
                                    ttgl.store(hp + F64_i, hu_bf16, mask=om)
                    if col_full:
                        fence_async_shared(); ttgl.barrier()
                        tma.async_store(a_desc, [r0, c0], a_smem.index(0))
                        if SAVE_H:
                            tma.async_store(h_desc, [r0, c0], a_smem.index(1))
                            if ACT == 0:
                                tma.store_wait(0); ttgl.barrier()
                                acc_u = u0 if c == 0 else (u1 if c == 1 else (u2 if c == 2 else u3))
                                for sub in ttgl.static_range(2):
                                    hu_bf16 = ttgl.convert_layout(acc_u.slice(sub * 32, 32).load(), epi32_lay).to(ttgl.bfloat16)
                                    a_smem.index(1).slice(sub * 32, 32, dim=1).store(hu_bf16)
                                fence_async_shared(); ttgl.barrier()
                                tma.async_store(h_desc, [r0, Fdim + c0], a_smem.index(1))

                tma.store_wait(0); ttgl.barrier()

        mbarrier.invalidate(bar_a0); mbarrier.invalidate(bar_a1)
        mbarrier.invalidate(bar_w0); mbarrier.invalidate(bar_w1); mbarrier.invalidate(bar_mma)

    # -------------------------------------------------------------------------
    # 2B. Pillar 2 — Persistent BN=128 Gluon tcgen05 + TMA-Gather dAu + Act Bwd
    #     (68.1 KiB SMEM, 2 CTAs/SM, 128x128 MMAs, coalesced 64B epilogue, 0 spills!)
    # -------------------------------------------------------------------------
    @gluon.jit
    def _gluon_dau_bn128_kernel(
        dy_desc,         # 2D [S, Dout] bf16, block [1, 64] (TMA gather4!)
        w2_desc,         # 2D [E * Dout, Fdim] bf16, block [64, 128]
        src_ptr, offs_ptr, te_ptr, ts_ptr, ntiles_ptr, gate_r_ptr,
        h_ptr, dh_ptr, aw_ptr, dg_ptr,
        S, Dout, Fdim, stride_h, stride_dh, stride_aw,
        NF_128: ttgl.constexpr,  # cdiv(Fdim, 128) in {1, 2}
        NF_64: ttgl.constexpr,   # cdiv(Fdim, 64) in {1, 2, 3, 4}
        F_ALIGN64: ttgl.constexpr,
        ACT: ttgl.constexpr,
    ):
        """Persistent sm_103 Gluon BN=128 dAu + SwiGLU/ReLU^2 Bwd + FP32 dgate (68.1 KiB SMEM, 2 CTAs/SM, 0 spills)."""
        dy_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [2, 128, 64], dy_desc.layout)
        w_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [2, 64, 128], w2_desc.layout)

        tm128: ttgl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        d0 = allocate_tensor_memory(ttgl.float32, [128, 128], tm128)
        d1 = allocate_tensor_memory(ttgl.float32, [128, 128], tm128) if NF_128 > 1 else d0

        bar_a0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_a1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_w0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_w1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_mma0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_mma1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_a0, count=1); mbarrier.init(bar_a1, count=1)
        mbarrier.init(bar_w0, count=1); mbarrier.init(bar_w1, count=1)
        mbarrier.init(bar_mma0, count=1); mbarrier.init(bar_mma1, count=1)
        ttgl.barrier()

        g_lay: ttgl.constexpr = ttgl.SliceLayout(1, ttgl.BlockedLayout([32, 1], [1, 32], [4, 1], [0, 1]))
        epi8_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [32, 1], [4, 1], [1, 0])
        r_e8_lay: ttgl.constexpr = ttgl.SliceLayout(1, epi8_lay)
        c_e8_lay: ttgl.constexpr = ttgl.SliceLayout(0, epi8_lay)
        ar_g = ttgl.arange(0, 128, layout=g_lay)
        ar_r_e8 = ttgl.arange(0, 128, layout=r_e8_lay).to(ttgl.int64)
        ar_c_e8 = ttgl.arange(0, 8, layout=c_e8_lay)

        sh64 = ttgl.full((), stride_h, ttgl.int64); sdh64 = ttgl.full((), stride_dh, ttgl.int64); saw64 = ttgl.full((), stride_aw, ttgl.int64)
        n_k = (Dout + 63) // 64
        n_tiles = ttgl.load(ntiles_ptr); num_ctas = ttgl.num_programs(0); cid = ttgl.program_id(0)
        per_cta = (n_tiles + num_ctas - 1) // num_ctas
        t_beg = cid * per_cta; t_end = ttgl.minimum(t_beg + per_cta, n_tiles)

        pa0 = 0; pa1 = 0; pw0 = 0; pw1 = 0; pm0 = 0; pm1 = 0
        A_BYTES: ttgl.constexpr = 128 * 64 * 2
        W_BYTES: ttgl.constexpr = 64 * 128 * 2

        for t_idx in range(t_beg, t_end):
            t64 = t_idx.to(ttgl.int64)
            e = ttgl.load(te_ptr + t64)
            if e >= 0:
                r0 = ttgl.load(ts_ptr + t64); r1 = ttgl.load(offs_ptr + e.to(ttgl.int64))
                rows_g = r0 + ar_g; rm_g = rows_g < r1
                src_g = ttgl.load(src_ptr + rows_g.to(ttgl.int64), mask=rm_g, other=0).to(ttgl.int32)
                dy_offs = ttgl.where(rm_g, src_g, S)
                w_row_base = e * Dout

                mbarrier.expect(bar_a0, A_BYTES); tma.async_gather(dy_desc, dy_offs, 0, bar_a0, dy_smem.index(0))
                mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w2_desc, [w_row_base, 0], bar_w0, w_smem.index(0))

                for ki in range(0, n_k):
                    k0 = ki * 64; k_slot = ki & 1; use_acc = ki > 0
                    if k_slot == 0:
                        mbarrier.wait(bar_a0, pa0); pa0 ^= 1; a_cur = dy_smem.index(0)
                    else:
                        mbarrier.wait(bar_a1, pa1); pa1 ^= 1; a_cur = dy_smem.index(1)
                    if ki + 1 < n_k:
                        k_nxt = (ki + 1) * 64
                        if k_slot == 0:
                            mbarrier.expect(bar_a1, A_BYTES); tma.async_gather(dy_desc, dy_offs, k_nxt, bar_a1, dy_smem.index(1))
                        else:
                            mbarrier.expect(bar_a0, A_BYTES); tma.async_gather(dy_desc, dy_offs, k_nxt, bar_a0, dy_smem.index(0))

                    if NF_128 == 2:
                        mbarrier.wait(bar_w0, pw0); pw0 ^= 1
                        mbarrier.expect(bar_w1, W_BYTES); tma.async_load(w2_desc, [w_row_base + k0, 128], bar_w1, w_smem.index(1))
                        tcgen05_mma(a_cur, w_smem.index(0), d0, use_acc=use_acc, mbarriers=[bar_mma0])
                        mbarrier.wait(bar_w1, pw1); pw1 ^= 1
                        tcgen05_mma(a_cur, w_smem.index(1), d1, use_acc=use_acc, mbarriers=[bar_mma1])
                        mbarrier.wait(bar_mma0, pm0); pm0 ^= 1
                        if ki + 1 < n_k:
                            mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w2_desc, [w_row_base + (ki + 1) * 64, 0], bar_w0, w_smem.index(0))
                        mbarrier.wait(bar_mma1, pm1); pm1 ^= 1
                    else:
                        if k_slot == 0:
                            mbarrier.wait(bar_w0, pw0); pw0 ^= 1
                            if ki + 1 < n_k:
                                mbarrier.expect(bar_w1, W_BYTES); tma.async_load(w2_desc, [w_row_base + (ki + 1) * 64, 0], bar_w1, w_smem.index(1))
                            tcgen05_mma(a_cur, w_smem.index(0), d0, use_acc=use_acc, mbarriers=[bar_mma0])
                        else:
                            mbarrier.wait(bar_w1, pw1); pw1 ^= 1
                            if ki + 1 < n_k:
                                mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w2_desc, [w_row_base + (ki + 1) * 64, 0], bar_w0, w_smem.index(0))
                            tcgen05_mma(a_cur, w_smem.index(1), d0, use_acc=use_acc, mbarriers=[bar_mma0])
                        mbarrier.wait(bar_mma0, pm0); pm0 ^= 1

                # Epilogue: 8-col (16B = full LDG/STG.E.128) zero-spill coalesced epilogue + FP32 dgate
                r0_64 = r0.to(ttgl.int64); r1_64 = r1.to(ttgl.int64)
                rows_e8 = r0_64 + ar_r_e8; rm_e8 = rows_e8 < r1_64

                gr = ttgl.load(gate_r_ptr + rows_e8, mask=rm_e8, other=0.0).to(ttgl.float32)
                dsum = ttgl.zeros([128], dtype=ttgl.float32, layout=r_e8_lay)

                for c in ttgl.static_range(NF_64):
                    c0 = c * 64
                    for sub in range(0, 8):
                        col_base = c0 + sub * 8
                        if F_ALIGN64 or (col_base < Fdim):
                            dau = _load_tmem128_2_slice8_dyn(d0, d1, c, sub, epi8_lay)
                            c_off = col_base + ar_c_e8
                            om_e8 = rm_e8[:, None]
                            row_h = h_ptr + rows_e8[:, None] * sh64
                            gf = ttgl.load(row_h + c_off[None, :], mask=om_e8, other=0.0).to(ttgl.float32)
                            if ACT == 0:
                                uf = ttgl.load(row_h + (Fdim + c_off[None, :]), mask=om_e8, other=0.0).to(ttgl.float32)
                                sg = 1.0 / (1.0 + ttgl.exp(-gf))
                                silu = gf * sg
                                av_f = ttgl.where((silu == 0.0) | (uf == 0.0), 0.0, silu * uf).to(ttgl.bfloat16).to(ttgl.float32)
                                dsum += ttgl.sum(ttgl.where(om_e8 & (av_f != 0.0) & (dau != 0.0), dau * av_f, 0.0), axis=1)
                                aw_bf16 = ttgl.where(gr[:, None] == 0.0, 0.0, av_f * gr[:, None]).to(ttgl.bfloat16)
                                ttgl.store(aw_ptr + rows_e8[:, None] * saw64 + c_off[None, :], aw_bf16, mask=om_e8)
                                da_ = ttgl.where(gr[:, None] == 0.0, 0.0, dau * gr[:, None])
                                dg_bf16 = ttgl.where((da_ == 0.0) | (uf == 0.0), 0.0, da_ * (uf * (sg * (1.0 + gf * (1.0 - sg))))).to(ttgl.bfloat16)
                                du_bf16 = ttgl.where((da_ == 0.0) | (silu == 0.0), 0.0, da_ * silu).to(ttgl.bfloat16)
                                row_dh = dh_ptr + rows_e8[:, None] * sdh64
                                ttgl.store(row_dh + c_off[None, :], dg_bf16, mask=om_e8)
                                ttgl.store(row_dh + (Fdim + c_off[None, :]), du_bf16, mask=om_e8)
                            else:
                                rl = ttgl.where(gf <= 0.0, 0.0, gf)
                                av_f = (rl * rl).to(ttgl.bfloat16).to(ttgl.float32)
                                dsum += ttgl.sum(ttgl.where(om_e8 & (av_f != 0.0) & (dau != 0.0), dau * av_f, 0.0), axis=1)
                                aw_bf16 = ttgl.where(gr[:, None] == 0.0, 0.0, av_f * gr[:, None]).to(ttgl.bfloat16)
                                ttgl.store(aw_ptr + rows_e8[:, None] * saw64 + c_off[None, :], aw_bf16, mask=om_e8)
                                da_ = ttgl.where(gr[:, None] == 0.0, 0.0, dau * gr[:, None])
                                dg_bf16 = ttgl.where((gf <= 0.0) | (da_ == 0.0), 0.0, da_ * (2.0 * rl)).to(ttgl.bfloat16)
                                ttgl.store(dh_ptr + rows_e8[:, None] * sdh64 + c_off[None, :], dg_bf16, mask=om_e8)
                    ttgl.barrier()

                ttgl.store(dg_ptr + rows_e8, dsum, mask=rm_e8)
                ttgl.barrier()

        mbarrier.invalidate(bar_a0); mbarrier.invalidate(bar_a1)
        mbarrier.invalidate(bar_w0); mbarrier.invalidate(bar_w1)
        mbarrier.invalidate(bar_mma0); mbarrier.invalidate(bar_mma1)

    # -------------------------------------------------------------------------
    # 2C. Pillar 2 — Persistent BN=128 Gluon tcgen05 + TMA Row-Grouped GEMM
    #     (FC2 / dgrad_FC1, 68.1 KiB SMEM, 2 CTAs/SM, 3 Epilogues: TMA/Slot/LWR!)
    # -------------------------------------------------------------------------
    @gluon.jit
    def _gluon_grouped_rows_bn128_kernel(
        a_desc,          # 2D [R, K] bf16, block [128, 64]
        w_desc,          # 2D [E*N, K] block [128,64] (W_TRANSPOSE) OR [E*K, N] block [64,128] (not W_TRANSPOSE)
        o_desc,          # 2D [R, N] bf16, block [128, 64]
        offs_ptr, te_ptr, ts_ptr, ntiles_ptr,
        src_ptr, slot_ptr, gate_ptr, oslot_ptr, ready_ptr, out_ptr,
        K, N, K_TOP, stride_o, stride_os, stride_oj,
        NN_128: ttgl.constexpr,      # cdiv(N, 128) in {1, 2}
        NN_64: ttgl.constexpr,       # cdiv(N, 64) in {1, 2, 3, 4}
        W_TRANSPOSE: ttgl.constexpr,
        EPI_MODE: ttgl.constexpr,    # 0=TMA-store O[R,N], 1=scatter O_slot, 2=Single-Launch LWR
        HAS_GATE: ttgl.constexpr,
    ):
        """Persistent sm_103 Gluon BN=128 FC2 / dgrad_FC1 (68.1 KiB SMEM, 2 CTAs/SM, 0 spills)."""
        a_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [2, 128, 64], a_desc.layout)
        w_smem = ttgl.allocate_shared_memory(
            ttgl.bfloat16,
            [2, 128, 64] if W_TRANSPOSE else [2, 64, 128],
            w_desc.layout,
        )

        tm128: ttgl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        o0 = allocate_tensor_memory(ttgl.float32, [128, 128], tm128)
        o1 = allocate_tensor_memory(ttgl.float32, [128, 128], tm128) if NN_128 > 1 else o0

        bar_a0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_a1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_w0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_w1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_mma0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_mma1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_a0, count=1); mbarrier.init(bar_a1, count=1)
        mbarrier.init(bar_w0, count=1); mbarrier.init(bar_w1, count=1)
        mbarrier.init(bar_mma0, count=1); mbarrier.init(bar_mma1, count=1)
        ttgl.barrier()

        epi_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 64], [32, 1], [4, 1], [1, 0])
        r_epi_lay: ttgl.constexpr = ttgl.SliceLayout(1, epi_lay)
        c_epi_lay: ttgl.constexpr = ttgl.SliceLayout(0, epi_lay)
        st_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
        ar_r_epi = ttgl.arange(0, 128, layout=r_epi_lay).to(ttgl.int64)
        ar_c_epi = ttgl.arange(0, 64, layout=c_epi_lay).to(ttgl.int64)
        ar_r_st = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, st_lay)).to(ttgl.int64)
        ar_c_st = ttgl.arange(0, 64, layout=ttgl.SliceLayout(0, st_lay)).to(ttgl.int64)

        so64 = ttgl.full((), stride_o, ttgl.int64)
        sos64 = ttgl.full((), stride_os, ttgl.int64)
        soj64 = ttgl.full((), stride_oj, ttgl.int64)
        N64 = ttgl.full((), N, ttgl.int64)
        K_TOP64 = ttgl.full((), K_TOP, ttgl.int64)
        n_k = (K + 63) // 64
        n_tiles = ttgl.load(ntiles_ptr); num_ctas = ttgl.num_programs(0); cid = ttgl.program_id(0)
        per_cta = (n_tiles + num_ctas - 1) // num_ctas
        t_beg = cid * per_cta; t_end = ttgl.minimum(t_beg + per_cta, n_tiles)

        pa0 = 0; pa1 = 0; pw0 = 0; pw1 = 0; pm0 = 0; pm1 = 0
        A_BYTES: ttgl.constexpr = 128 * 64 * 2
        W_BYTES: ttgl.constexpr = 128 * 64 * 2

        for t_idx in range(t_beg, t_end):
            t64 = t_idx.to(ttgl.int64)
            e = ttgl.load(te_ptr + t64)
            if e >= 0:
                r0 = ttgl.load(ts_ptr + t64); r1 = ttgl.load(offs_ptr + e.to(ttgl.int64))
                w_row_base = e * (N if W_TRANSPOSE else K)

                mbarrier.expect(bar_a0, A_BYTES); tma.async_load(a_desc, [r0, 0], bar_a0, a_smem.index(0))
                mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w_desc, [w_row_base, 0], bar_w0, w_smem.index(0))

                for ki in range(0, n_k):
                    k0 = ki * 64; k_slot = ki & 1; use_acc = ki > 0
                    if k_slot == 0:
                        mbarrier.wait(bar_a0, pa0); pa0 ^= 1; a_cur = a_smem.index(0)
                    else:
                        mbarrier.wait(bar_a1, pa1); pa1 ^= 1; a_cur = a_smem.index(1)
                    if ki + 1 < n_k:
                        k_nxt = (ki + 1) * 64
                        if k_slot == 0:
                            mbarrier.expect(bar_a1, A_BYTES); tma.async_load(a_desc, [r0, k_nxt], bar_a1, a_smem.index(1))
                        else:
                            mbarrier.expect(bar_a0, A_BYTES); tma.async_load(a_desc, [r0, k_nxt], bar_a0, a_smem.index(0))

                    if NN_128 == 2:
                        mbarrier.wait(bar_w0, pw0); pw0 ^= 1
                        wx1 = (w_row_base + 128) if W_TRANSPOSE else (w_row_base + k0)
                        wy1 = k0 if W_TRANSPOSE else 128
                        mbarrier.expect(bar_w1, W_BYTES); tma.async_load(w_desc, [wx1, wy1], bar_w1, w_smem.index(1))
                        b0 = w_smem.index(0).permute((1, 0)) if W_TRANSPOSE else w_smem.index(0)
                        tcgen05_mma(a_cur, b0, o0, use_acc=use_acc, mbarriers=[bar_mma0])
                        mbarrier.wait(bar_w1, pw1); pw1 ^= 1
                        b1 = w_smem.index(1).permute((1, 0)) if W_TRANSPOSE else w_smem.index(1)
                        tcgen05_mma(a_cur, b1, o1, use_acc=use_acc, mbarriers=[bar_mma1])
                        mbarrier.wait(bar_mma0, pm0); pm0 ^= 1
                        if ki + 1 < n_k:
                            k_nxt = (ki + 1) * 64
                            wx0 = w_row_base if W_TRANSPOSE else (w_row_base + k_nxt)
                            wy0 = k_nxt if W_TRANSPOSE else 0
                            mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w_desc, [wx0, wy0], bar_w0, w_smem.index(0))
                        mbarrier.wait(bar_mma1, pm1); pm1 ^= 1
                    else:
                        if k_slot == 0:
                            mbarrier.wait(bar_w0, pw0); pw0 ^= 1
                            if ki + 1 < n_k:
                                k_nxt = (ki + 1) * 64
                                wx = w_row_base if W_TRANSPOSE else (w_row_base + k_nxt)
                                wy = k_nxt if W_TRANSPOSE else 0
                                mbarrier.expect(bar_w1, W_BYTES); tma.async_load(w_desc, [wx, wy], bar_w1, w_smem.index(1))
                            b0 = w_smem.index(0).permute((1, 0)) if W_TRANSPOSE else w_smem.index(0)
                            tcgen05_mma(a_cur, b0, o0, use_acc=use_acc, mbarriers=[bar_mma0])
                        else:
                            mbarrier.wait(bar_w1, pw1); pw1 ^= 1
                            if ki + 1 < n_k:
                                k_nxt = (ki + 1) * 64
                                wx = w_row_base if W_TRANSPOSE else (w_row_base + k_nxt)
                                wy = k_nxt if W_TRANSPOSE else 0
                                mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w_desc, [wx, wy], bar_w0, w_smem.index(0))
                            b1 = w_smem.index(1).permute((1, 0)) if W_TRANSPOSE else w_smem.index(1)
                            tcgen05_mma(a_cur, b1, o0, use_acc=use_acc, mbarriers=[bar_mma0])
                        mbarrier.wait(bar_mma0, pm0); pm0 ^= 1

                r0_64 = r0.to(ttgl.int64); r1_64 = r1.to(ttgl.int64)

                if EPI_MODE == 0:
                    is_full_row = (r0 + 128) <= r1
                    rows_st = r0_64 + ar_r_st; rm_st = rows_st < r1_64
                    for c in ttgl.static_range(NN_64):
                        c0 = c * 64
                        v_bf16 = _load_tmem128_2_slice64(o0, o1, c, epi_lay).to(ttgl.bfloat16)
                        if is_full_row & ((c0 + 64) <= N):
                            buf_idx = c & 1
                            if (c == 0) | (c == 2):
                                tma.store_wait(0); ttgl.barrier()
                            a_smem.index(buf_idx).store(v_bf16)
                            fence_async_shared(); ttgl.barrier()
                            tma.async_store(o_desc, [r0, c0], a_smem.index(buf_idx))
                        else:
                            cols_st = c0 + ar_c_st
                            om = rm_st[:, None] & (cols_st[None, :] < N64)
                            ttgl.store(out_ptr + rows_st[:, None] * so64 + cols_st[None, :],
                                       ttgl.convert_layout(v_bf16, st_lay), mask=om)
                    tma.store_wait(0); ttgl.barrier()

                elif EPI_MODE == 1:
                    rows_st = r0_64 + ar_r_st; rm_st = rows_st < r1_64
                    src_st = ttgl.load(src_ptr + rows_st, mask=rm_st, other=0).to(ttgl.int64)
                    slot_st = ttgl.load(slot_ptr + rows_st, mask=rm_st, other=0).to(ttgl.int64)
                    base_st = oslot_ptr + src_st[:, None] * sos64 + slot_st[:, None] * soj64
                    for c in ttgl.static_range(NN_64):
                        c0 = c * 64
                        v_bf16 = _load_tmem128_2_slice64(o0, o1, c, st_lay).to(ttgl.bfloat16)
                        cols_st = c0 + ar_c_st
                        om = rm_st[:, None] & (cols_st[None, :] < N64)
                        ttgl.store(base_st + cols_st[None, :], v_bf16, mask=om)
                    ttgl.barrier()

                else:
                    rows_epi = r0_64 + ar_r_epi; rm_epi = rows_epi < r1_64
                    src_epi = ttgl.load(src_ptr + rows_epi, mask=rm_epi, other=0).to(ttgl.int64)
                    slot_epi = ttgl.load(slot_ptr + rows_epi, mask=rm_epi, other=0).to(ttgl.int64)
                    if K_TOP == 1:
                        if HAS_GATE:
                            gw = ttgl.load(gate_ptr + src_epi, mask=rm_epi, other=0.0).to(ttgl.float32)
                        for c in ttgl.static_range(NN_64):
                            c0 = c * 64
                            v_bf16 = _load_tmem128_2_slice64(o0, o1, c, epi_lay).to(ttgl.bfloat16)
                            cols_epi = c0 + ar_c_epi
                            om = rm_epi[:, None] & (cols_epi[None, :] < N64)
                            v_out = ttgl.where(gw[:, None] == 0.0, 0.0, v_bf16.to(ttgl.float32) * gw[:, None]).to(ttgl.bfloat16) if HAS_GATE else v_bf16
                            ttgl.store(out_ptr + src_epi[:, None] * so64 + cols_epi[None, :], v_out, mask=om)
                    else:
                        base_epi = oslot_ptr + src_epi[:, None] * sos64 + slot_epi[:, None] * soj64
                        for c in ttgl.static_range(NN_64):
                            c0 = c * 64
                            v_bf16 = _load_tmem128_2_slice64(o0, o1, c, epi_lay).to(ttgl.bfloat16)
                            cols_epi = c0 + ar_c_epi
                            om = rm_epi[:, None] & (cols_epi[None, :] < N64)
                            ttgl.store(base_epi + cols_epi[None, :], v_bf16, mask=om)
                        prev = ttgl.atomic_add(ready_ptr + src_epi, 1, mask=rm_epi, sem="acq_rel", scope="gpu")
                        is_last = rm_epi & (prev == (K_TOP - 1))
                        src_base = oslot_ptr + src_epi[:, None] * sos64
                        for c in ttgl.static_range(NN_64):
                            c0 = c * 64
                            cols_epi = c0 + ar_c_epi
                            om_l = is_last[:, None] & (cols_epi[None, :] < N64)
                            comb = ttgl.zeros([128, 64], dtype=ttgl.float32, layout=epi_lay)
                            for j in range(0, K_TOP):
                                vj = ttgl.load(src_base + j * soj64 + cols_epi[None, :], mask=om_l, other=0.0).to(ttgl.float32)
                                if HAS_GATE:
                                    gj = ttgl.load(gate_ptr + src_epi * K_TOP64 + j, mask=is_last, other=0.0).to(ttgl.float32)
                                    vj = ttgl.where(gj[:, None] == 0.0, 0.0, vj * gj[:, None])
                                comb += vj
                            ttgl.store(out_ptr + src_epi[:, None] * so64 + cols_epi[None, :], comb.to(ttgl.bfloat16), mask=om_l)
                        ttgl.store(ready_ptr + src_epi, 0, mask=is_last)
                    ttgl.barrier()

        mbarrier.invalidate(bar_a0); mbarrier.invalidate(bar_a1)
        mbarrier.invalidate(bar_w0); mbarrier.invalidate(bar_w1)
        mbarrier.invalidate(bar_mma0); mbarrier.invalidate(bar_mma1)

    # -------------------------------------------------------------------------
    # 2D. Pillar 2 — Persistent 1D K-Grouped Gluon tcgen05 + TMA wgrad
    #     (with dynamic do_m1/do_n1 OOB skip -> -25% FLOPs on T128 M=384!)
    # -------------------------------------------------------------------------
    @gluon.jit
    def _gluon_wgrad_persistent_kernel(
        a_desc_load, a_desc_gath, b_desc_load, b_desc_gath,
        srca_ptr, srcb_ptr, offs_ptr, out_ptr,
        Ra, Rb, E, M, N, stride_oe, stride_om,
        GA: ttgl.constexpr, GB: ttgl.constexpr,
        NM_SUB: ttgl.constexpr, NN_SUB: ttgl.constexpr,
        OUT_FP32: ttgl.constexpr,
    ):
        a_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [2, 64, 128], a_desc_load.layout)
        b_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [2, 64, 128], b_desc_load.layout)

        tmem_lay: ttgl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        c00 = allocate_tensor_memory(ttgl.float32, [128, 128], tmem_lay)
        c01 = allocate_tensor_memory(ttgl.float32, [128, 128], tmem_lay) if NN_SUB > 1 else c00
        c10 = allocate_tensor_memory(ttgl.float32, [128, 128], tmem_lay) if NM_SUB > 1 else c00
        c11 = allocate_tensor_memory(ttgl.float32, [128, 128], tmem_lay) if (NM_SUB > 1 and NN_SUB > 1) else c00

        bar_tma0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_tma1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_mma = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_tma0, count=1); mbarrier.init(bar_tma1, count=1); mbarrier.init(bar_mma, count=1)
        ttgl.barrier()

        g64_lay: ttgl.constexpr = ttgl.SliceLayout(1, ttgl.BlockedLayout([16, 1], [1, 32], [4, 1], [0, 1]))
        ar64_g = ttgl.arange(0, 64, layout=g64_lay)
        st_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
        ar_r_st = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, st_lay)).to(ttgl.int64)
        ar_c_st = ttgl.arange(0, 64, layout=ttgl.SliceLayout(0, st_lay)).to(ttgl.int64)

        soe64 = ttgl.full((), stride_oe, ttgl.int64); som64 = ttgl.full((), stride_om, ttgl.int64)
        M64 = ttgl.full((), M, ttgl.int64); N64 = ttgl.full((), N, ttgl.int64)
        BM_WORK: ttgl.constexpr = NM_SUB * 128
        BN_WORK: ttgl.constexpr = NN_SUB * 128
        nt_m = (M + BM_WORK - 1) // BM_WORK
        nt_n = (N + BN_WORK - 1) // BN_WORK
        tiles_per_e = nt_m * nt_n
        total_work = E * tiles_per_e

        cid = ttgl.program_id(0); num_ctas = ttgl.num_programs(0)
        pt0 = 0; pt1 = 0; pmma = 0
        TILE_BYTES: ttgl.constexpr = 64 * 128 * 2

        work_id = cid
        while work_id < total_work:
            e = work_id // tiles_per_e
            rem = work_id % tiles_per_e
            pm = rem // nt_n
            pn = rem % nt_n
            m_base = pm * BM_WORK
            n_base = pn * BN_WORK

            e64 = e.to(ttgl.int64)
            r_end = ttgl.load(offs_ptr + e64)
            r_beg = ttgl.load(offs_ptr + (e64 - 1), mask=e > 0, other=0)
            n_rows = r_end - r_beg

            do_m1 = (NM_SUB > 1) & ((m_base + 128) < M)
            do_n1 = (NN_SUB > 1) & ((n_base + 128) < N)
            has_extra = do_m1 | do_n1

            if n_rows > 0:
                n_k = (n_rows + 63) // 64
                for ki in range(0, n_k):
                    r0 = r_beg + ki * 64
                    is_full_k = (r0 + 64) <= r_end
                    use_acc = ki > 0
                    rows_g = r0 + ar64_g
                    rk_g = rows_g < r_end

                    if GA:
                        sa_g = ttgl.load(srca_ptr + rows_g.to(ttgl.int64), mask=rk_g, other=0).to(ttgl.int32)
                        a_offs = ttgl.where(rk_g, sa_g, Ra)
                    else:
                        a_offs = ttgl.where(rk_g, rows_g, Ra)
                    if GB:
                        sb_g = ttgl.load(srcb_ptr + rows_g.to(ttgl.int64), mask=rk_g, other=0).to(ttgl.int32)
                        b_offs = ttgl.where(rk_g, sb_g, Rb)
                    else:
                        b_offs = ttgl.where(rk_g, rows_g, Rb)

                    # Stage 0: A0 & B0 (always needed)
                    mbarrier.expect(bar_tma0, 2 * TILE_BYTES)
                    if GA | (not is_full_k):
                        tma.async_gather(a_desc_gath, a_offs, m_base, bar_tma0, a_smem.index(0))
                    else:
                        tma.async_load(a_desc_load, [r0, m_base], bar_tma0, a_smem.index(0))
                    if GB | (not is_full_k):
                        tma.async_gather(b_desc_gath, b_offs, n_base, bar_tma0, b_smem.index(0))
                    else:
                        tma.async_load(b_desc_load, [r0, n_base], bar_tma0, b_smem.index(0))

                    # Stage 1: ONLY load in-bounds M1 / N1 tiles (single expect_tx per phase!)
                    if do_m1 & do_n1:
                        mbarrier.expect(bar_tma1, 2 * TILE_BYTES)
                    elif has_extra:
                        mbarrier.expect(bar_tma1, TILE_BYTES)
                    if do_m1:
                        if GA | (not is_full_k):
                            tma.async_gather(a_desc_gath, a_offs, m_base + 128, bar_tma1, a_smem.index(1))
                        else:
                            tma.async_load(a_desc_load, [r0, m_base + 128], bar_tma1, a_smem.index(1))
                    if do_n1:
                        if GB | (not is_full_k):
                            tma.async_gather(b_desc_gath, b_offs, n_base + 128, bar_tma1, b_smem.index(1))
                        else:
                            tma.async_load(b_desc_load, [r0, n_base + 128], bar_tma1, b_smem.index(1))

                    mbarrier.wait(bar_tma0, pt0); pt0 ^= 1
                    if not has_extra:
                        tcgen05_mma(a_smem.index(0).permute((1, 0)), b_smem.index(0), c00,
                                    use_acc=use_acc, mbarriers=[bar_mma])
                    else:
                        tcgen05_mma(a_smem.index(0).permute((1, 0)), b_smem.index(0), c00, use_acc=use_acc)
                        mbarrier.wait(bar_tma1, pt1); pt1 ^= 1
                        if do_m1 & do_n1:
                            tcgen05_mma(a_smem.index(0).permute((1, 0)), b_smem.index(1), c01, use_acc=use_acc)
                            tcgen05_mma(a_smem.index(1).permute((1, 0)), b_smem.index(0), c10, use_acc=use_acc)
                            tcgen05_mma(a_smem.index(1).permute((1, 0)), b_smem.index(1), c11,
                                        use_acc=use_acc, mbarriers=[bar_mma])
                        elif do_n1:
                            tcgen05_mma(a_smem.index(0).permute((1, 0)), b_smem.index(1), c01,
                                        use_acc=use_acc, mbarriers=[bar_mma])
                        else:
                            tcgen05_mma(a_smem.index(1).permute((1, 0)), b_smem.index(0), c10,
                                        use_acc=use_acc, mbarriers=[bar_mma])
                    mbarrier.wait(bar_mma, pmma); pmma ^= 1

                ebase = out_ptr + e64 * soe64
                for mi in ttgl.static_range(NM_SUB):
                    if (mi == 0) | do_m1:
                        rm_loc = (m_base + mi * 128) + ar_r_st
                        mm = rm_loc < M64
                        for ni in ttgl.static_range(NN_SUB):
                            if (ni == 0) | do_n1:
                                acc_blk = (
                                    c00 if (mi == 0 and ni == 0) else (
                                    c01 if (mi == 0 and ni == 1) else (
                                    c10 if (mi == 1 and ni == 0) else c11))
                                )
                                for h in ttgl.static_range(2):
                                    cols = (n_base + ni * 128 + h * 64) + ar_c_st
                                    om = mm[:, None] & (cols[None, :] < N64)
                                    v = ttgl.convert_layout(acc_blk.slice(h * 64, 64).load(), st_lay)
                                    if not OUT_FP32:
                                        v = v.to(ttgl.bfloat16)
                                    ttgl.store(ebase + rm_loc[:, None] * som64 + cols[None, :], v, mask=om)
            else:
                ebase = out_ptr + e64 * soe64
                z64 = ttgl.zeros([128, 64], dtype=ttgl.float32 if OUT_FP32 else ttgl.bfloat16, layout=st_lay)
                for mi in ttgl.static_range(NM_SUB):
                    if (mi == 0) | do_m1:
                        rm_loc = (m_base + mi * 128) + ar_r_st
                        mm = rm_loc < M64
                        for ni in ttgl.static_range(NN_SUB):
                            if (ni == 0) | do_n1:
                                for h in ttgl.static_range(2):
                                    cols = (n_base + ni * 128 + h * 64) + ar_c_st
                                    om = mm[:, None] & (cols[None, :] < N64)
                                    ttgl.store(ebase + rm_loc[:, None] * som64 + cols[None, :], z64, mask=om)

            work_id += num_ctas

        mbarrier.invalidate(bar_tma0); mbarrier.invalidate(bar_tma1); mbarrier.invalidate(bar_mma)

    # -------------------------------------------------------------------------
    # 2E. Pillar 2 — Fused W_proj -> RMSNorm * sqrt(G) Prologue (D=768 / D=1024)
    # -------------------------------------------------------------------------
    @gluon.jit
    def _gluon_proj_rmsnorm_scale_fwd_kernel(
        x_desc, w_desc, norm_w_ptr, z_fp32_ptr, z_bf16_ptr, z_pre_ptr, inv_rms_ptr,
        T, scale, eps, stride_zf, stride_zb, stride_zp,
        D: ttgl.constexpr, SAVE_PRE: ttgl.constexpr,
    ):
        a_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [2, 128, 64], x_desc.layout)
        w_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [2, 128, 64], w_desc.layout)

        N_BLKS: ttgl.constexpr = D // 128
        tm_acc_lay: ttgl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        tm_z_lay: ttgl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        acc = allocate_tensor_memory(ttgl.float32, [128, 128], tm_acc_lay)
        z0 = allocate_tensor_memory(ttgl.bfloat16, [128, 128], tm_z_lay)
        z1 = allocate_tensor_memory(ttgl.bfloat16, [128, 128], tm_z_lay) if N_BLKS > 1 else z0
        z2 = allocate_tensor_memory(ttgl.bfloat16, [128, 128], tm_z_lay) if N_BLKS > 2 else z0
        z3 = allocate_tensor_memory(ttgl.bfloat16, [128, 128], tm_z_lay) if N_BLKS > 3 else z0
        z4 = allocate_tensor_memory(ttgl.bfloat16, [128, 128], tm_z_lay) if N_BLKS > 4 else z0
        z5 = allocate_tensor_memory(ttgl.bfloat16, [128, 128], tm_z_lay) if N_BLKS > 5 else z0

        bar_tma0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_tma1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_mma = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_tma0, count=1); mbarrier.init(bar_tma1, count=1); mbarrier.init(bar_mma, count=1)
        ttgl.barrier()

        epi32_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 16], [32, 1], [4, 2], [1, 0])
        r_e32_lay: ttgl.constexpr = ttgl.SliceLayout(1, epi32_lay)
        c_e32_lay: ttgl.constexpr = ttgl.SliceLayout(0, epi32_lay)
        ar_r_e32 = ttgl.arange(0, 128, layout=r_e32_lay).to(ttgl.int64)
        ar_c_e32 = ttgl.arange(0, 32, layout=c_e32_lay).to(ttgl.int64)

        T64 = ttgl.full((), T, ttgl.int64)
        szf64 = ttgl.full((), stride_zf, ttgl.int64); szb64 = ttgl.full((), stride_zb, ttgl.int64); szp64 = ttgl.full((), stride_zp, ttgl.int64)
        n_k: ttgl.constexpr = D // 64
        STEP_BYTES: ttgl.constexpr = 128 * 64 * 2 * 2
        total_tiles = (T + 127) // 128
        cid = ttgl.program_id(0); num_ctas = ttgl.num_programs(0)
        pt0 = 0; pt1 = 0; pmma = 0
        inv_D: ttgl.constexpr = 1.0 / D

        tile_id = cid
        while tile_id < total_tiles:
            r0 = tile_id * 128
            r0_64 = r0.to(ttgl.int64)
            rows_e32 = r0_64 + ar_r_e32; rm_e32 = rows_e32 < T64
            ssq = ttgl.zeros([128], dtype=ttgl.float32, layout=r_e32_lay)

            for nb in ttgl.static_range(N_BLKS):
                n0 = nb * 128
                if nb < 7:
                    mbarrier.expect(bar_tma0, STEP_BYTES)
                    tma.async_load(x_desc, [r0, 0], bar_tma0, a_smem.index(0))
                    tma.async_load(w_desc, [n0, 0], bar_tma0, w_smem.index(0))
                    for ki in range(0, n_k):
                        st = ki & 1
                        if st == 0:
                            mbarrier.wait(bar_tma0, pt0); pt0 ^= 1
                        else:
                            mbarrier.wait(bar_tma1, pt1); pt1 ^= 1
                        if ki + 1 < n_k:
                            k_nxt = (ki + 1) * 64
                            if st == 0:
                                mbarrier.expect(bar_tma1, STEP_BYTES)
                                tma.async_load(x_desc, [r0, k_nxt], bar_tma1, a_smem.index(1))
                                tma.async_load(w_desc, [n0, k_nxt], bar_tma1, w_smem.index(1))
                            else:
                                mbarrier.expect(bar_tma0, STEP_BYTES)
                                tma.async_load(x_desc, [r0, k_nxt], bar_tma0, a_smem.index(0))
                                tma.async_load(w_desc, [n0, k_nxt], bar_tma0, w_smem.index(0))
                        if st == 0:
                            tcgen05_mma(a_smem.index(0), w_smem.index(0).permute((1, 0)), acc,
                                        use_acc=(ki > 0), mbarriers=[bar_mma])
                        else:
                            tcgen05_mma(a_smem.index(1), w_smem.index(1).permute((1, 0)), acc,
                                        use_acc=(ki > 0), mbarriers=[bar_mma])
                        mbarrier.wait(bar_mma, pmma); pmma ^= 1
                else:
                    for ki in range(0, n_k):
                        k0 = ki * 64
                        mbarrier.expect(bar_tma0, STEP_BYTES)
                        tma.async_load(x_desc, [r0, k0], bar_tma0, a_smem.index(0))
                        tma.async_load(w_desc, [n0, k0], bar_tma0, w_smem.index(0))
                        mbarrier.wait(bar_tma0, pt0); pt0 ^= 1
                        tcgen05_mma(a_smem.index(0), w_smem.index(0).permute((1, 0)), acc,
                                    use_acc=(ki > 0), mbarriers=[bar_mma])
                        mbarrier.wait(bar_mma, pmma); pmma ^= 1

                for sub in ttgl.static_range(4):
                    v_tmem = acc.slice(sub * 32, 32).load().to(ttgl.bfloat16)
                    if nb < 6:
                        z_dst = z0 if nb == 0 else (z1 if nb == 1 else (z2 if nb == 2 else (z3 if nb == 3 else (z4 if nb == 4 else z5))))
                        z_dst.slice(sub * 32, 32).store(v_tmem)
                    v_bf16 = ttgl.convert_layout(v_tmem, epi32_lay)
                    v_f = v_bf16.to(ttgl.float32)
                    ssq += ttgl.sum(v_f * v_f, axis=1)
                    if SAVE_PRE:
                        cols_e32 = (n0 + sub * 32) + ar_c_e32
                        ttgl.store(z_pre_ptr + rows_e32[:, None] * szp64 + cols_e32[None, :], v_bf16, mask=rm_e32[:, None])
                    if nb == 6:
                        if sub < 2:
                            a_smem.index(1).slice(sub * 32, 32, dim=1).store(v_bf16)
                        else:
                            w_smem.index(1).slice((sub - 2) * 32, 32, dim=1).store(v_bf16)
                if nb == 6:
                    ttgl.barrier()

            inv_rms = ttgl.rsqrt(ssq * inv_D + eps)
            if SAVE_PRE:
                ttgl.store(inv_rms_ptr + rows_e32, inv_rms, mask=rm_e32)
            row_sc = inv_rms * scale

            for nb in ttgl.static_range(N_BLKS):
                n0 = nb * 128
                for sub in ttgl.static_range(4):
                    if nb < 6:
                        z_src = z0 if nb == 0 else (z1 if nb == 1 else (z2 if nb == 2 else (z3 if nb == 3 else (z4 if nb == 4 else z5))))
                        b_f = ttgl.convert_layout(z_src.slice(sub * 32, 32).load(), epi32_lay).to(ttgl.float32)
                    elif nb == 6:
                        if sub < 2:
                            b_f = a_smem.index(1).slice(sub * 32, 32, dim=1).load(epi32_lay).to(ttgl.float32)
                        else:
                            b_f = w_smem.index(1).slice((sub - 2) * 32, 32, dim=1).load(epi32_lay).to(ttgl.float32)
                    else:
                        b_f = ttgl.convert_layout(acc.slice(sub * 32, 32).load(), epi32_lay).to(ttgl.bfloat16).to(ttgl.float32)
                    cols_e32 = (n0 + sub * 32) + ar_c_e32
                    w_f = ttgl.load(norm_w_ptr + cols_e32).to(ttgl.float32)
                    y_f = b_f * row_sc[:, None] * w_f[None, :]
                    ttgl.store(z_fp32_ptr + rows_e32[:, None] * szf64 + cols_e32[None, :], y_f, mask=rm_e32[:, None])
                    ttgl.store(z_bf16_ptr + rows_e32[:, None] * szb64 + cols_e32[None, :], y_f.to(ttgl.bfloat16), mask=rm_e32[:, None])

            ttgl.barrier()
            tile_id += num_ctas

        mbarrier.invalidate(bar_tma0); mbarrier.invalidate(bar_tma1); mbarrier.invalidate(bar_mma)

    # -------------------------------------------------------------------------
    # 2F. Pillar 3 — Single-Launch Expert-Resident BF=128 ReLU^2 Hero Kernel
    #     (CorrGDN2-128M GMoE-FS: 96.1 KiB SMEM, 0 spills, 128x128 tcgen05!)
    # -------------------------------------------------------------------------
    @gluon.jit
    def _gluon_expert_resident_relu2_bf128_kernel(
        x_desc, w1_desc, w2_desc, o_desc,
        src_ptr, slot_ptr, gate_ptr, offs_ptr, te_ptr, ts_ptr, ntiles_ptr, act_exp_ptr,
        oslot_ptr, ready_ptr, out_ptr,
        S, Din, Fdim, Hdim, Dout, K_TOP, N_PER_GROUP, M_PER_GROUP, stride_out, stride_os, stride_oj,
        ND_IN: ttgl.constexpr, ND_OUT_128: ttgl.constexpr, ND_OUT_64: ttgl.constexpr,
        USE_ACTIVE_MAP: ttgl.constexpr, EPI_MODE: ttgl.constexpr,
    ):
        """Single-Launch sm_103 Expert-Resident BF=128 ReLU^2 W1->Act->W2 (96.1 KiB SMEM, 0 spills, TMA/Slot/LWR)."""
        x_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [ND_IN, 128, 64], x_desc.layout)
        w_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [2, 128, 64], w1_desc.layout)
        tm128: ttgl.constexpr = TensorMemoryLayout([128, 128], col_stride=1)
        o0 = allocate_tensor_memory(ttgl.float32, [128, 128], tm128)
        o1 = allocate_tensor_memory(ttgl.float32, [128, 128], tm128) if ND_OUT_128 > 1 else o0
        h_tmem = allocate_tensor_memory(ttgl.float32, [128, 128], tm128)
        a_tmem = allocate_tensor_memory(ttgl.bfloat16, [128, 128], tm128)

        bar_x = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_w0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_w1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_mma0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_mma1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_x, count=1); mbarrier.init(bar_w0, count=1); mbarrier.init(bar_w1, count=1)
        mbarrier.init(bar_mma0, count=1); mbarrier.init(bar_mma1, count=1)
        ttgl.barrier()

        g_lay: ttgl.constexpr = ttgl.SliceLayout(1, ttgl.BlockedLayout([32, 1], [1, 32], [4, 1], [0, 1]))
        epi32_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 32], [32, 1], [4, 1], [1, 0])
        r_e32_lay: ttgl.constexpr = ttgl.SliceLayout(1, epi32_lay)
        c_e32_lay: ttgl.constexpr = ttgl.SliceLayout(0, epi32_lay)
        ar_g = ttgl.arange(0, 128, layout=g_lay)
        ar_r_e32 = ttgl.arange(0, 128, layout=r_e32_lay).to(ttgl.int64)
        ar_c_e32 = ttgl.arange(0, 32, layout=c_e32_lay)

        sout64 = ttgl.full((), stride_out, ttgl.int64); sos64 = ttgl.full((), stride_os, ttgl.int64); soj64 = ttgl.full((), stride_oj, ttgl.int64)
        K_TOP64 = ttgl.full((), K_TOP, ttgl.int64)
        n_f = Fdim // 128
        n_tiles = ttgl.load(ntiles_ptr); num_ctas = ttgl.num_programs(0); cid = ttgl.program_id(0)
        per_cta = (n_tiles + num_ctas - 1) // num_ctas
        t_beg = cid * per_cta; t_end = ttgl.minimum(t_beg + per_cta, n_tiles)
        px = 0; pw0 = 0; pw1 = 0; pm0 = 0; pm1 = 0
        X_BYTES: ttgl.constexpr = ND_IN * 128 * 64 * 2
        W_BYTES: ttgl.constexpr = 128 * 64 * 2
        N_W2: ttgl.constexpr = ND_OUT_128 * 2

        for t_idx in range(t_beg, t_end):
            t64 = t_idx.to(ttgl.int64)
            e_loc = ttgl.load(te_ptr + t64)
            lut_v = ttgl.load(act_exp_ptr + e_loc.to(ttgl.int64), mask=(e_loc >= 0), other=-1) if USE_ACTIVE_MAP else 0
            lut_ok = ((lut_v >= 0) & (lut_v < N_PER_GROUP)) if USE_ACTIVE_MAP else True
            if (e_loc >= 0) & lut_ok:
                e_glob = ((e_loc // M_PER_GROUP) * N_PER_GROUP + lut_v) if USE_ACTIVE_MAP else e_loc
                r0 = ttgl.load(ts_ptr + t64); r1 = ttgl.load(offs_ptr + e_loc.to(ttgl.int64))
                rows_g = r0 + ar_g; rm_g = rows_g < r1
                src_g = ttgl.load(src_ptr + rows_g.to(ttgl.int64), mask=rm_g, other=0).to(ttgl.int32)
                x_offs = ttgl.where(rm_g, src_g, S)
                w1_base = e_glob * Hdim; w2_base = e_glob * Dout; w_slot = 0

                # Overlap X TMA gather with first W1 TMA load!
                mbarrier.expect(bar_x, X_BYTES)
                for kd in ttgl.static_range(ND_IN):
                    tma.async_gather(x_desc, x_offs, kd * 64, bar_x, x_smem.index(kd))
                mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w1_desc, [w1_base, 0], bar_w0, w_smem.index(0))
                mbarrier.wait(bar_x, px); px ^= 1

                for fi in range(0, n_f):
                    f0 = fi * 128; use_acc_o = fi > 0
                    if fi > 0:
                        if w_slot == 0:
                            mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w1_desc, [w1_base + f0, 0], bar_w0, w_smem.index(0))
                        else:
                            mbarrier.expect(bar_w1, W_BYTES); tma.async_load(w1_desc, [w1_base + f0, 0], bar_w1, w_smem.index(1))
                    for kd in ttgl.static_range(ND_IN):
                        if w_slot == 0:
                            mbarrier.wait(bar_w0, pw0); pw0 ^= 1; wg = w_smem.index(0)
                        else:
                            mbarrier.wait(bar_w1, pw1); pw1 ^= 1; wg = w_smem.index(1)
                        if kd + 1 < ND_IN:
                            if w_slot == 0:
                                mbarrier.expect(bar_w1, W_BYTES); tma.async_load(w1_desc, [w1_base + f0, (kd + 1) * 64], bar_w1, w_smem.index(1))
                            else:
                                mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w1_desc, [w1_base + f0, (kd + 1) * 64], bar_w0, w_smem.index(0))
                        tcgen05_mma(x_smem.index(kd), wg.permute((1, 0)), h_tmem, use_acc=(kd > 0), mbarriers=[bar_mma0])
                        mbarrier.wait(bar_mma0, pm0); pm0 ^= 1; w_slot ^= 1

                    if w_slot == 0:
                        mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w2_desc, [w2_base, f0], bar_w0, w_smem.index(0))
                    else:
                        mbarrier.expect(bar_w1, W_BYTES); tma.async_load(w2_desc, [w2_base, f0], bar_w1, w_smem.index(1))

                    for sub in ttgl.static_range(4):
                        hs = ttgl.convert_layout(h_tmem.slice(sub * 32, 32).load(), epi32_lay).to(ttgl.bfloat16).to(ttgl.float32)
                        rls = ttgl.where(hs <= 0.0, 0.0, hs)
                        fms = (f0 + sub * 32 + ar_c_e32) < Fdim
                        a_tmem.slice(sub * 32, 32).store(ttgl.where(fms[None, :], rls * rls, 0.0).to(ttgl.bfloat16))
                    ttgl.barrier()

                    if ND_OUT_128 == 2:
                        # 2-slot overlapped MMA pipe across o0 and o1 (hides MMA latency behind W2 TMA!)
                        for kh in ttgl.static_range(2):
                            a_sub = a_tmem.slice(kh * 64, 64)
                            ua = use_acc_o | (kh > 0)
                            if w_slot == 0:
                                mbarrier.wait(bar_w0, pw0); pw0 ^= 1
                                mbarrier.expect(bar_w1, W_BYTES); tma.async_load(w2_desc, [w2_base + 128, f0 + kh * 64], bar_w1, w_smem.index(1))
                                tcgen05_mma(a_sub, w_smem.index(0).permute((1, 0)), o0, use_acc=ua, mbarriers=[bar_mma0])
                                mbarrier.wait(bar_w1, pw1); pw1 ^= 1
                                tcgen05_mma(a_sub, w_smem.index(1).permute((1, 0)), o1, use_acc=ua, mbarriers=[bar_mma1])
                                mbarrier.wait(bar_mma0, pm0); pm0 ^= 1
                                if kh == 0:
                                    mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w2_desc, [w2_base, f0 + 64], bar_w0, w_smem.index(0))
                                mbarrier.wait(bar_mma1, pm1); pm1 ^= 1
                            else:
                                mbarrier.wait(bar_w1, pw1); pw1 ^= 1
                                mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w2_desc, [w2_base + 128, f0 + kh * 64], bar_w0, w_smem.index(0))
                                tcgen05_mma(a_sub, w_smem.index(1).permute((1, 0)), o0, use_acc=ua, mbarriers=[bar_mma0])
                                mbarrier.wait(bar_w0, pw0); pw0 ^= 1
                                tcgen05_mma(a_sub, w_smem.index(0).permute((1, 0)), o1, use_acc=ua, mbarriers=[bar_mma1])
                                mbarrier.wait(bar_mma0, pm0); pm0 ^= 1
                                if kh == 0:
                                    mbarrier.expect(bar_w1, W_BYTES); tma.async_load(w2_desc, [w2_base, f0 + 64], bar_w1, w_smem.index(1))
                                mbarrier.wait(bar_mma1, pm1); pm1 ^= 1
                    else:
                        for step in ttgl.static_range(N_W2):
                            if w_slot == 0:
                                mbarrier.wait(bar_w0, pw0); pw0 ^= 1; w2c = w_smem.index(0)
                            else:
                                mbarrier.wait(bar_w1, pw1); pw1 ^= 1; w2c = w_smem.index(1)
                            if step + 1 < N_W2:
                                if w_slot == 0:
                                    _w2_resident_prefetch(w2_desc, w2_base, f0, step + 1, ND_OUT_128, bar_w1, w_smem.index(1), W_BYTES)
                                else:
                                    _w2_resident_prefetch(w2_desc, w2_base, f0, step + 1, ND_OUT_128, bar_w0, w_smem.index(0), W_BYTES)
                            _w2_resident_step(a_tmem, w2c, o0, o1, step, ND_OUT_128, use_acc_o, bar_mma0)
                            mbarrier.wait(bar_mma0, pm0); pm0 ^= 1; w_slot ^= 1

                r0_64 = r0.to(ttgl.int64); r1_64 = r1.to(ttgl.int64)
                rows_e32 = r0_64 + ar_r_e32; rm_e32 = rows_e32 < r1_64
                if EPI_MODE == 0:
                    # Contiguous TMA store O[R, Dout] using ping-pong w_smem[0..1] (ZERO scattered writes, ZERO atomics!)
                    is_full_r = (r0 + 128) <= r1
                    if is_full_r:
                        for sc in ttgl.static_range(ND_OUT_64):
                            slot_s = sc & 1
                            if sc >= 2:
                                tma.store_wait(1); ttgl.barrier()
                            for sub in ttgl.static_range(2):
                                v_bf16 = _load_tmem128_2_slice32(o0, o1, sc * 2 + sub, epi32_lay).to(ttgl.bfloat16)
                                w_smem.index(slot_s).slice(sub * 32, 32, dim=1).store(v_bf16)
                            fence_async_shared(); ttgl.barrier()
                            tma.async_store(o_desc, [r0, sc * 64], w_smem.index(slot_s))
                        tma.store_wait(0); ttgl.barrier()
                    else:
                        for sc in ttgl.static_range(ND_OUT_64):
                            for sub in ttgl.static_range(2):
                                v_bf16 = _load_tmem128_2_slice32(o0, o1, sc * 2 + sub, epi32_lay).to(ttgl.bfloat16)
                                cols_e32 = (sc * 64 + sub * 32) + ar_c_e32
                                ttgl.store(out_ptr + rows_e32[:, None] * sout64 + cols_e32[None, :],
                                           v_bf16, mask=rm_e32[:, None] & (cols_e32[None, :] < Dout))
                        ttgl.barrier()
                elif EPI_MODE == 2:
                    src_e32 = ttgl.load(src_ptr + rows_e32, mask=rm_e32, other=0).to(ttgl.int64)
                    slot_e32 = ttgl.load(slot_ptr + rows_e32, mask=rm_e32, other=0).to(ttgl.int64)
                    if K_TOP == 1:
                        gw = ttgl.load(gate_ptr + src_e32, mask=rm_e32, other=0.0).to(ttgl.float32)
                        for sc in ttgl.static_range(ND_OUT_64):
                            for sub in ttgl.static_range(2):
                                v_bf16 = _load_tmem128_2_slice32(o0, o1, sc * 2 + sub, epi32_lay).to(ttgl.bfloat16)
                                cols_e32 = (sc * 64 + sub * 32) + ar_c_e32
                                v_out = ttgl.where(gw[:, None] == 0.0, 0.0, v_bf16.to(ttgl.float32) * gw[:, None]).to(ttgl.bfloat16)
                                ttgl.store(out_ptr + src_e32[:, None] * sout64 + cols_e32[None, :],
                                           v_out, mask=rm_e32[:, None] & (cols_e32[None, :] < Dout))
                    else:
                        base_e32 = oslot_ptr + src_e32[:, None] * sos64 + slot_e32[:, None] * soj64
                        for sc in ttgl.static_range(ND_OUT_64):
                            for sub in ttgl.static_range(2):
                                v_bf16 = _load_tmem128_2_slice32(o0, o1, sc * 2 + sub, epi32_lay).to(ttgl.bfloat16)
                                cols_e32 = (sc * 64 + sub * 32) + ar_c_e32
                                ttgl.store(base_e32 + cols_e32[None, :], v_bf16, mask=rm_e32[:, None] & (cols_e32[None, :] < Dout))
                        prev = ttgl.atomic_add(ready_ptr + src_e32, 1, mask=rm_e32, sem="acq_rel", scope="gpu")
                        is_last = rm_e32 & (prev == (K_TOP - 1))
                        src_base = oslot_ptr + src_e32[:, None] * sos64
                        for sc in ttgl.static_range(ND_OUT_64):
                            for sub in ttgl.static_range(2):
                                cols_e32 = (sc * 64 + sub * 32) + ar_c_e32
                                om_l = is_last[:, None] & (cols_e32[None, :] < Dout)
                                comb = ttgl.zeros([128, 32], dtype=ttgl.float32, layout=epi32_lay)
                                for j in range(0, K_TOP):
                                    vj = ttgl.load(src_base + j * soj64 + cols_e32[None, :], mask=om_l, other=0.0).to(ttgl.float32)
                                    gj = ttgl.load(gate_ptr + src_e32 * K_TOP64 + j, mask=is_last, other=0.0).to(ttgl.float32)
                                    comb += ttgl.where(gj[:, None] == 0.0, 0.0, vj * gj[:, None])
                                ttgl.store(out_ptr + src_e32[:, None] * sout64 + cols_e32[None, :], comb.to(ttgl.bfloat16), mask=om_l)
                        ttgl.store(ready_ptr + src_e32, 0, mask=is_last)
                    ttgl.barrier()
                else:
                    src_e32 = ttgl.load(src_ptr + rows_e32, mask=rm_e32, other=0).to(ttgl.int64)
                    slot_e32 = ttgl.load(slot_ptr + rows_e32, mask=rm_e32, other=0).to(ttgl.int64)
                    base_e32 = oslot_ptr + src_e32[:, None] * sos64 + slot_e32[:, None] * soj64
                    for sc in ttgl.static_range(ND_OUT_64):
                        for sub in ttgl.static_range(2):
                            v_bf16 = _load_tmem128_2_slice32(o0, o1, sc * 2 + sub, epi32_lay).to(ttgl.bfloat16)
                            cols_e32 = (sc * 64 + sub * 32) + ar_c_e32
                            ttgl.store(base_e32 + cols_e32[None, :], v_bf16, mask=rm_e32[:, None] & (cols_e32[None, :] < Dout))
                    ttgl.barrier()

        mbarrier.invalidate(bar_x); mbarrier.invalidate(bar_w0); mbarrier.invalidate(bar_w1)
        mbarrier.invalidate(bar_mma0); mbarrier.invalidate(bar_mma1)

    # -------------------------------------------------------------------------
    # 2G. Pillar 3 — Single-Launch Expert-Resident SwiGLU / General BF=64 Kernel
    # -------------------------------------------------------------------------
    @gluon.jit
    def _gluon_expert_resident_infer_kernel(
        x_desc, w1_desc, w2_desc, o_desc,
        src_ptr, slot_ptr, gate_ptr, offs_ptr, te_ptr, ts_ptr, ntiles_ptr, act_exp_ptr,
        oslot_ptr, ready_ptr, out_ptr,
        S, Din, Fdim, Hdim, Dout, K_TOP, N_PER_GROUP, M_PER_GROUP, stride_out, stride_os, stride_oj,
        ND_IN: ttgl.constexpr, ND_OUT: ttgl.constexpr, ACT: ttgl.constexpr,
        USE_ACTIVE_MAP: ttgl.constexpr, EPI_MODE: ttgl.constexpr,
    ):
        x_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [ND_IN, 128, 64], x_desc.layout)
        w_smem = ttgl.allocate_shared_memory(ttgl.bfloat16, [2, 64, 64], w1_desc.layout)

        tmem64_lay: ttgl.constexpr = TensorMemoryLayout([128, 64], col_stride=1)
        o0 = allocate_tensor_memory(ttgl.float32, [128, 64], tmem64_lay)
        o1 = allocate_tensor_memory(ttgl.float32, [128, 64], tmem64_lay) if ND_OUT > 1 else o0
        o2 = allocate_tensor_memory(ttgl.float32, [128, 64], tmem64_lay) if ND_OUT > 2 else o0
        o3 = allocate_tensor_memory(ttgl.float32, [128, 64], tmem64_lay) if ND_OUT > 3 else o0
        hg_tmem = allocate_tensor_memory(ttgl.float32, [128, 64], tmem64_lay)
        hu_tmem = allocate_tensor_memory(ttgl.float32, [128, 64], tmem64_lay) if ACT == 0 else hg_tmem
        a_tmem = allocate_tensor_memory(ttgl.bfloat16, [128, 64], tmem64_lay)

        bar_x = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_w0 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_w1 = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        bar_mma = ttgl.allocate_shared_memory(ttgl.int64, [1], mbarrier.MBarrierLayout())
        mbarrier.init(bar_x, count=1); mbarrier.init(bar_w0, count=1); mbarrier.init(bar_w1, count=1); mbarrier.init(bar_mma, count=1)
        ttgl.barrier()

        g_lay: ttgl.constexpr = ttgl.SliceLayout(1, ttgl.BlockedLayout([32, 1], [1, 32], [4, 1], [0, 1]))
        epi32_lay: ttgl.constexpr = ttgl.BlockedLayout([1, 32], [32, 1], [4, 1], [1, 0])
        r_e32_lay: ttgl.constexpr = ttgl.SliceLayout(1, epi32_lay)
        c_e32_lay: ttgl.constexpr = ttgl.SliceLayout(0, epi32_lay)
        ar_g = ttgl.arange(0, 128, layout=g_lay)
        ar_r_e32 = ttgl.arange(0, 128, layout=r_e32_lay).to(ttgl.int64)
        ar_c_e32 = ttgl.arange(0, 32, layout=c_e32_lay)

        sout64 = ttgl.full((), stride_out, ttgl.int64); sos64 = ttgl.full((), stride_os, ttgl.int64); soj64 = ttgl.full((), stride_oj, ttgl.int64)
        K_TOP64 = ttgl.full((), K_TOP, ttgl.int64)
        n_f = (Fdim + 63) // 64
        n_tiles = ttgl.load(ntiles_ptr); num_ctas = ttgl.num_programs(0); cid = ttgl.program_id(0)
        per_cta = (n_tiles + num_ctas - 1) // num_ctas
        t_beg = cid * per_cta; t_end = ttgl.minimum(t_beg + per_cta, n_tiles)

        px = 0; pw0 = 0; pw1 = 0; pmma = 0
        X_BYTES: ttgl.constexpr = ND_IN * 128 * 64 * 2
        W_BYTES: ttgl.constexpr = 64 * 64 * 2

        for t_idx in range(t_beg, t_end):
            t64 = t_idx.to(ttgl.int64)
            e_loc = ttgl.load(te_ptr + t64)
            lut_v = ttgl.load(act_exp_ptr + e_loc.to(ttgl.int64), mask=(e_loc >= 0), other=-1) if USE_ACTIVE_MAP else 0
            lut_ok = ((lut_v >= 0) & (lut_v < N_PER_GROUP)) if USE_ACTIVE_MAP else True
            if (e_loc >= 0) & lut_ok:
                e_glob = ((e_loc // M_PER_GROUP) * N_PER_GROUP + lut_v) if USE_ACTIVE_MAP else e_loc
                r0 = ttgl.load(ts_ptr + t64); r1 = ttgl.load(offs_ptr + e_loc.to(ttgl.int64))
                rows_g = r0 + ar_g; rm_g = rows_g < r1
                src_g = ttgl.load(src_ptr + rows_g.to(ttgl.int64), mask=rm_g, other=0).to(ttgl.int32)
                x_offs = ttgl.where(rm_g, src_g, S)

                mbarrier.expect(bar_x, X_BYTES)
                for kd in ttgl.static_range(ND_IN):
                    tma.async_gather(x_desc, x_offs, kd * 64, bar_x, x_smem.index(kd))
                mbarrier.wait(bar_x, px); px ^= 1

                w1_base = e_glob * Hdim; w2_base = e_glob * Dout; w_slot = 0
                for fi in range(0, n_f):
                    f0 = fi * 64; use_acc_o = fi > 0
                    if w_slot == 0:
                        mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w1_desc, [w1_base + f0, 0], bar_w0, w_smem.index(0))
                    else:
                        mbarrier.expect(bar_w1, W_BYTES); tma.async_load(w1_desc, [w1_base + f0, 0], bar_w1, w_smem.index(1))

                    for kd in ttgl.static_range(ND_IN):
                        k0 = kd * 64
                        if w_slot == 0:
                            mbarrier.wait(bar_w0, pw0); pw0 ^= 1; wg = w_smem.index(0)
                        else:
                            mbarrier.wait(bar_w1, pw1); pw1 ^= 1; wg = w_smem.index(1)
                        if ACT == 0:
                            if w_slot == 0:
                                mbarrier.expect(bar_w1, W_BYTES); tma.async_load(w1_desc, [w1_base + Fdim + f0, k0], bar_w1, w_smem.index(1))
                            else:
                                mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w1_desc, [w1_base + Fdim + f0, k0], bar_w0, w_smem.index(0))
                        elif kd + 1 < ND_IN:
                            if w_slot == 0:
                                mbarrier.expect(bar_w1, W_BYTES); tma.async_load(w1_desc, [w1_base + f0, (kd + 1) * 64], bar_w1, w_smem.index(1))
                            else:
                                mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w1_desc, [w1_base + f0, (kd + 1) * 64], bar_w0, w_smem.index(0))
                        tcgen05_mma(x_smem.index(kd), wg.permute((1, 0)), hg_tmem, use_acc=(kd > 0), mbarriers=[bar_mma])
                        mbarrier.wait(bar_mma, pmma); pmma ^= 1; w_slot ^= 1

                        if ACT == 0:
                            if w_slot == 0:
                                mbarrier.wait(bar_w0, pw0); pw0 ^= 1; wu = w_smem.index(0)
                            else:
                                mbarrier.wait(bar_w1, pw1); pw1 ^= 1; wu = w_smem.index(1)
                            if kd + 1 < ND_IN:
                                if w_slot == 0:
                                    mbarrier.expect(bar_w1, W_BYTES); tma.async_load(w1_desc, [w1_base + f0, (kd + 1) * 64], bar_w1, w_smem.index(1))
                                else:
                                    mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w1_desc, [w1_base + f0, (kd + 1) * 64], bar_w0, w_smem.index(0))
                            tcgen05_mma(x_smem.index(kd), wu.permute((1, 0)), hu_tmem, use_acc=(kd > 0), mbarriers=[bar_mma])
                            mbarrier.wait(bar_mma, pmma); pmma ^= 1; w_slot ^= 1

                    if w_slot == 0:
                        mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w2_desc, [w2_base, f0], bar_w0, w_smem.index(0))
                    else:
                        mbarrier.expect(bar_w1, W_BYTES); tma.async_load(w2_desc, [w2_base, f0], bar_w1, w_smem.index(1))

                    for sub in ttgl.static_range(2):
                        hg_f = ttgl.convert_layout(hg_tmem.slice(sub * 32, 32).load(), epi32_lay).to(ttgl.bfloat16).to(ttgl.float32)
                        if ACT == 0:
                            hu_f = ttgl.convert_layout(hu_tmem.slice(sub * 32, 32).load(), epi32_lay).to(ttgl.bfloat16).to(ttgl.float32)
                            sl_f = hg_f * (1.0 / (1.0 + ttgl.exp(-hg_f)))
                            av_f = ttgl.where((sl_f == 0.0) | (hu_f == 0.0), 0.0, sl_f * hu_f)
                        else:
                            rl = ttgl.where(hg_f <= 0.0, 0.0, hg_f)
                            av_f = rl * rl
                        fm_e32 = (f0 + sub * 32 + ar_c_e32) < Fdim
                        a_tmem.slice(sub * 32, 32).store(ttgl.where(fm_e32[None, :], av_f, 0.0).to(ttgl.bfloat16))
                    ttgl.barrier()

                    for d_blk in ttgl.static_range(ND_OUT):
                        if w_slot == 0:
                            mbarrier.wait(bar_w0, pw0); pw0 ^= 1; w2c = w_smem.index(0)
                        else:
                            mbarrier.wait(bar_w1, pw1); pw1 ^= 1; w2c = w_smem.index(1)
                        if d_blk + 1 < ND_OUT:
                            nd_nxt = (d_blk + 1) * 64
                            if w_slot == 0:
                                mbarrier.expect(bar_w1, W_BYTES); tma.async_load(w2_desc, [w2_base + nd_nxt, f0], bar_w1, w_smem.index(1))
                            else:
                                mbarrier.expect(bar_w0, W_BYTES); tma.async_load(w2_desc, [w2_base + nd_nxt, f0], bar_w0, w_smem.index(0))
                        acc_o = o0 if d_blk == 0 else (o1 if d_blk == 1 else (o2 if d_blk == 2 else o3))
                        tcgen05_mma(a_tmem, w2c.permute((1, 0)), acc_o, use_acc=use_acc_o, mbarriers=[bar_mma])
                        mbarrier.wait(bar_mma, pmma); pmma ^= 1; w_slot ^= 1

                r0_64 = r0.to(ttgl.int64); r1_64 = r1.to(ttgl.int64)
                rows_e32 = r0_64 + ar_r_e32; rm_e32 = rows_e32 < r1_64
                if EPI_MODE == 0:
                    # Contiguous TMA store O[R, Dout] via x_smem[0..1] (already dead!) — ZERO scattered writes/atomics!
                    is_full_r = (r0 + 128) <= r1
                    if is_full_r:
                        for c in ttgl.static_range(ND_OUT):
                            acc_c = o0 if c == 0 else (o1 if c == 1 else (o2 if c == 2 else o3))
                            if c > 0:
                                tma.store_wait(0); ttgl.barrier()
                            for sub in ttgl.static_range(2):
                                v_bf16 = ttgl.convert_layout(acc_c.slice(sub * 32, 32).load(), epi32_lay).to(ttgl.bfloat16)
                                x_smem.index(0).slice(sub * 32, 32, dim=1).store(v_bf16)
                            fence_async_shared(); ttgl.barrier()
                            tma.async_store(o_desc, [r0, c * 64], x_smem.index(0))
                        tma.store_wait(0); ttgl.barrier()
                    else:
                        for c in ttgl.static_range(ND_OUT):
                            acc_c = o0 if c == 0 else (o1 if c == 1 else (o2 if c == 2 else o3))
                            for sub in ttgl.static_range(2):
                                v_bf16 = ttgl.convert_layout(acc_c.slice(sub * 32, 32).load(), epi32_lay).to(ttgl.bfloat16)
                                cols_e32 = (c * 64 + sub * 32) + ar_c_e32
                                ttgl.store(out_ptr + rows_e32[:, None] * sout64 + cols_e32[None, :],
                                           v_bf16, mask=rm_e32[:, None] & (cols_e32[None, :] < Dout))
                        ttgl.barrier()
                elif EPI_MODE == 2:
                    src_e32 = ttgl.load(src_ptr + rows_e32, mask=rm_e32, other=0).to(ttgl.int64)
                    slot_e32 = ttgl.load(slot_ptr + rows_e32, mask=rm_e32, other=0).to(ttgl.int64)
                    if K_TOP == 1:
                        gw = ttgl.load(gate_ptr + src_e32, mask=rm_e32, other=0.0).to(ttgl.float32)
                        for c in ttgl.static_range(ND_OUT):
                            acc_c = o0 if c == 0 else (o1 if c == 1 else (o2 if c == 2 else o3))
                            for sub in ttgl.static_range(2):
                                v_bf16 = ttgl.convert_layout(acc_c.slice(sub * 32, 32).load(), epi32_lay).to(ttgl.bfloat16)
                                cols_e32 = (c * 64 + sub * 32) + ar_c_e32
                                v_out = ttgl.where(gw[:, None] == 0.0, 0.0, v_bf16.to(ttgl.float32) * gw[:, None]).to(ttgl.bfloat16)
                                ttgl.store(out_ptr + src_e32[:, None] * sout64 + cols_e32[None, :],
                                           v_out, mask=rm_e32[:, None] & (cols_e32[None, :] < Dout))
                    else:
                        base_e32 = oslot_ptr + src_e32[:, None] * sos64 + slot_e32[:, None] * soj64
                        for c in ttgl.static_range(ND_OUT):
                            acc_c = o0 if c == 0 else (o1 if c == 1 else (o2 if c == 2 else o3))
                            for sub in ttgl.static_range(2):
                                v_bf16 = ttgl.convert_layout(acc_c.slice(sub * 32, 32).load(), epi32_lay).to(ttgl.bfloat16)
                                cols_e32 = (c * 64 + sub * 32) + ar_c_e32
                                ttgl.store(base_e32 + cols_e32[None, :], v_bf16, mask=rm_e32[:, None] & (cols_e32[None, :] < Dout))
                        prev = ttgl.atomic_add(ready_ptr + src_e32, 1, mask=rm_e32, sem="acq_rel", scope="gpu")
                        is_last = rm_e32 & (prev == (K_TOP - 1))
                        src_base = oslot_ptr + src_e32[:, None] * sos64
                        for c in ttgl.static_range(ND_OUT):
                            for sub in ttgl.static_range(2):
                                cols_e32 = (c * 64 + sub * 32) + ar_c_e32
                                om_l = is_last[:, None] & (cols_e32[None, :] < Dout)
                                comb = ttgl.zeros([128, 32], dtype=ttgl.float32, layout=epi32_lay)
                                for j in range(0, K_TOP):
                                    vj = ttgl.load(src_base + j * soj64 + cols_e32[None, :], mask=om_l, other=0.0).to(ttgl.float32)
                                    gj = ttgl.load(gate_ptr + src_e32 * K_TOP64 + j, mask=is_last, other=0.0).to(ttgl.float32)
                                    comb += ttgl.where(gj[:, None] == 0.0, 0.0, vj * gj[:, None])
                                ttgl.store(out_ptr + src_e32[:, None] * sout64 + cols_e32[None, :], comb.to(ttgl.bfloat16), mask=om_l)
                        ttgl.store(ready_ptr + src_e32, 0, mask=is_last)
                    ttgl.barrier()
                else:
                    src_e32 = ttgl.load(src_ptr + rows_e32, mask=rm_e32, other=0).to(ttgl.int64)
                    slot_e32 = ttgl.load(slot_ptr + rows_e32, mask=rm_e32, other=0).to(ttgl.int64)
                    base_e32 = oslot_ptr + src_e32[:, None] * sos64 + slot_e32[:, None] * soj64
                    for c in ttgl.static_range(ND_OUT):
                        acc_c = o0 if c == 0 else (o1 if c == 1 else (o2 if c == 2 else o3))
                        for sub in ttgl.static_range(2):
                            v_bf16 = ttgl.convert_layout(acc_c.slice(sub * 32, 32).load(), epi32_lay).to(ttgl.bfloat16)
                            cols_e32 = (c * 64 + sub * 32) + ar_c_e32
                            ttgl.store(base_e32 + cols_e32[None, :], v_bf16, mask=rm_e32[:, None] & (cols_e32[None, :] < Dout))
                    ttgl.barrier()

        mbarrier.invalidate(bar_x); mbarrier.invalidate(bar_w0); mbarrier.invalidate(bar_w1); mbarrier.invalidate(bar_mma)


# =============================================================================
# 3. Python Dispatchers (Gluon BN=128 Fastpath + Exact Fallbacks)
# =============================================================================

def gluon_build_tile_map(offs: torch.Tensor, r: int, bm: int = 128) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Device-only tile map returning (te [P], ts [P], ntiles [1]) with zero host sync."""
    if r > (1 << 31) - bm:
        raise ValueError(f"gluon_build_tile_map requires r <= 2^31 - {bm}, got r={r}")
    e = offs.numel()
    p = _cdiv(r, bm) + e
    te = torch.full((p,), -1, device=offs.device, dtype=torch.int32)
    ts = torch.zeros(p, device=offs.device, dtype=torch.int32)
    ntiles = torch.zeros(1, device=offs.device, dtype=torch.int32)
    if e == 0:
        return te, ts, ntiles
    offs = offs.contiguous()  # kernel reads offs with unit stride
    if _HAS_TRITON and offs.is_cuda and e <= 4096:
        # BLOCK_E=8192 @ 4 warps spills 428 B on sm_103a; cap at 4096 and use 8 warps for the 4096 bucket.
        be = _next_pow2(e)
        nw_tm = 8 if be >= 4096 else 4
        ck = _tile_map_with_count_kernel[(e,)](
            offs, te, ts, ntiles, e, p, BM=bm, BLOCK_E=be, BLOCK_J=128, num_warps=nw_tm,
        )
        _record_compiled(("tile_map", bm, be), ck)
        return te, ts, ntiles
    # Zero-host-sync torch fallback (e > 4096 or CPU). Clamp per-expert counts at 0 (malformed decreasing offs)
    # and cap the total tile count at P so the map can never point past its allocation.
    counts = torch.diff(offs, prepend=offs.new_zeros(1)).clamp_min(0)
    tiles = (counts + bm - 1) // bm
    tile_offs = torch.cumsum(tiles, 0, dtype=torch.int32)
    ntiles = tile_offs[-1:].clamp_max(p).contiguous()
    pid = torch.arange(p, device=offs.device, dtype=torch.int32)
    te = torch.searchsorted(tile_offs, pid, right=True).to(torch.int32)
    valid = te < e
    te_c = te.clamp_max(e - 1).long()
    prev_tiles = (tile_offs - tiles)[te_c]
    prev_rows = (offs - counts)[te_c]
    ts = (prev_rows + (pid - prev_tiles) * bm).to(torch.int32)
    te = torch.where(valid, te, torch.full_like(te, -1))
    ts = torch.where(valid, ts, torch.zeros_like(ts))
    return te, ts, ntiles


def _route_meta_fast(idx: torch.Tensor, e: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stable argsort route metadata returning (perm i64, src i32, slot i32, inv i32, offs i32). Sentinel-safe for idx < 0 or idx >= e."""
    s, k = idx.shape
    flat = idx.reshape(-1).to(torch.int64)
    r = flat.numel()
    if r == 0 or e == 0:
        dev = idx.device
        return (
            torch.empty(0, device=dev, dtype=torch.int64),
            torch.empty(0, device=dev, dtype=torch.int32),
            torch.empty(0, device=dev, dtype=torch.int32),
            torch.empty(0, device=dev, dtype=torch.int32),
            torch.zeros(e, device=dev, dtype=torch.int32),
        )
    valid = (flat >= 0) & (flat < e)
    safe_flat = torch.where(valid, flat, torch.full_like(flat, e))
    perm = torch.argsort(safe_flat, stable=True)
    counts = torch.zeros(e + 1, device=idx.device, dtype=torch.int32).scatter_add_(
        0, safe_flat, torch.ones(r, device=idx.device, dtype=torch.int32),
    )
    offs = torch.cumsum(counts[:e], 0, dtype=torch.int32)
    if _HAS_TRITON and idx.is_cuda:
        src = torch.empty(r, device=idx.device, dtype=torch.int32)
        slot = torch.empty(r, device=idx.device, dtype=torch.int32)
        inv = torch.empty(r, device=idx.device, dtype=torch.int32)
        B = 256
        ck = _perm_to_src_slot_inv_kernel[(_cdiv(r, B),)](perm, src, slot, inv, r, K=k, BLOCK=B, num_warps=4)
        _record_compiled(("perm_meta", k), ck)
        return perm, src, slot, inv, offs
    src = (perm // k).to(torch.int32)
    slot = (perm % k).to(torch.int32)
    inv = torch.empty(r, device=idx.device, dtype=torch.int32)
    inv[perm] = torch.arange(r, device=idx.device, dtype=torch.int32)
    return perm, src, slot, inv, offs


def gluon_combine(
    o: torch.Tensor,
    inv: torch.Tensor,
    gate: torch.Tensor | None,
    s: int,
    k: int,
    out_dtype: torch.dtype,
    offs: torch.Tensor | None = None,
) -> torch.Tensor:
    d = o.shape[1]
    out = torch.empty(s, d, device=o.device, dtype=out_dtype)
    if s == 0 or d == 0:
        return out
    if o.shape[0] == 0:
        return out.zero_()
    f64 = (o.dtype == torch.float64) or (out_dtype == torch.float64)
    has_offs = (offs is not None) and (offs.numel() > 0)
    if _HAS_TRITON and o.is_cuda:
        # Kernel assumes unit column stride on o and unit stride on inv/gate/offs -> fix strided views here.
        if o.stride(1) != 1:
            o = o.contiguous()
        inv = inv.contiguous()
        if gate is not None:
            gate = gate.contiguous()
        if has_offs:
            offs = offs.contiguous()
        BS, BD = (8, 64) if f64 else (16, 128)
        ck = _combine_gather_kernel[(_cdiv(s, BS), _cdiv(d, BD))](
            o, inv, gate if gate is not None else inv, offs if has_offs else inv, out,
            s, d, offs.numel() if has_offs else 1, o.shape[0], o.stride(0), out.stride(0),
            K=k, HAS_GATE=gate is not None, HAS_OFFS=has_offs,
            BLOCK_S=BS, BLOCK_D=BD, F64=f64, num_warps=4,
        )
        _record_compiled(("combine_gather", k, gate is not None, has_offs, f64), ck)
        return out
    idx_l = inv.long().view(s, k)
    v_dt = torch.float64 if f64 else torch.float32
    r_valid = min(int(offs[-1].item()), o.shape[0]) if has_offs else o.shape[0]
    vm = (idx_l >= 0) & (idx_l < r_valid)
    safe_idx = idx_l.clamp(0, max(o.shape[0] - 1, 0))
    v = torch.where(vm.unsqueeze(-1), o[safe_idx].to(v_dt), torch.zeros((), device=o.device, dtype=v_dt))
    if gate is not None:
        g = torch.where(vm.unsqueeze(-1), gate.view(s, k, 1).to(v_dt), torch.zeros((), device=o.device, dtype=v_dt))
        v = torch.where(g == 0.0, torch.zeros((), device=o.device, dtype=v_dt), v * g)
    return v.sum(dim=1).to(out_dtype)


def gluon_combine_slot(oslot: torch.Tensor, gate: torch.Tensor | None, out_dtype: torch.dtype) -> torch.Tensor:
    s, k, d = oslot.shape
    out = torch.empty(s, d, device=oslot.device, dtype=out_dtype)
    if s == 0 or d == 0:
        return out
    if _HAS_TRITON and oslot.is_cuda and oslot.dtype == torch.bfloat16:
        if oslot.stride(2) != 1:
            oslot = oslot.contiguous()
        if gate is not None:
            gate = gate.contiguous()
        BS, BD = 32, 128
        ck = _combine_slot_kernel[(_cdiv(s, BS), _cdiv(d, BD))](
            oslot, gate if gate is not None else oslot, out, s, d,
            oslot.stride(0), oslot.stride(1), out.stride(0),
            K=k, HAS_GATE=gate is not None, BLOCK_S=BS, BLOCK_D=BD, num_warps=4,
        )
        _record_compiled(("combine_slot", k, gate is not None), ck)
        return out
    v_dt = torch.float64 if (oslot.dtype == torch.float64 or out_dtype == torch.float64) else torch.float32
    v = oslot.to(v_dt)
    if gate is not None:
        g = gate.view(s, k, 1).to(v_dt)
        v = torch.where(g == 0.0, torch.zeros((), device=v.device, dtype=v_dt), v * g)
    return v.sum(dim=1).to(out_dtype)


def _can_use_gluon_fc1(x: torch.Tensor, w1: torch.Tensor, f: int) -> bool:
    if not is_gluon_moe_available(x.device):
        return False
    e, hdim, d = w1.shape
    # Fast 2-CTA/SM X-resident Gluon FC1 requires d <= 256; at d=512 (GMoE-G4 D=2048),
    # triton_grouped.gather_fc1_swiglu is 2.1x faster with 0 spills.
    if f <= 0 or f > 256 or e <= 0 or d <= 0 or d > 256:
        return False
    if not (w1.is_contiguous() and _tma_2d_ok(x) and _tma_2d_ok(w1.view(e * hdim, d))):
        return False
    return (f % 8) == 0 and (hdim % 8) == 0


def gluon_gather_fc1_act(
    x: torch.Tensor,
    src: torch.Tensor,
    w1: torch.Tensor,
    offs: torch.Tensor,
    save_h: bool = True,
    tile_map: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    act: int = ACT_SWIGLU,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Fused gather + FC1 + SwiGLU/ReLU^2 using Blackwell sm_103 Gluon BN=128 tcgen05 + TMA gather4."""
    r = src.numel()
    e, hdim, d = w1.shape
    f = hdim // 2 if act == ACT_SWIGLU else hdim
    a = x.new_empty(r, f)
    h = x.new_empty(r, hdim) if save_h else a
    if r == 0:
        return (h if save_h else None), a

    if _can_use_gluon_fc1(x, w1, f) and r < (1 << 31) - 128:
        te, ts, ntiles = tile_map if tile_map is not None else gluon_build_tile_map(offs, r, 128)
        src_i32 = src if src.dtype == torch.int32 else src.to(torch.int32)
        x_desc = TensorDescriptor.from_tensor(x, [1, 64], _LAY_128x64_BF16)
        w1_2d = w1.view(e * hdim, d)
        a_desc = TensorDescriptor.from_tensor(a, [128, 64], _LAY_128x64_BF16)
        h_desc = TensorDescriptor.from_tensor(h, [128, 64], _LAY_128x64_BF16) if save_h else a_desc

        # Prefer 2-CTA/SM X-resident overlapped-MMA FC1 whenever F % 64 == 0 and D <= 256!
        if (f % 64) == 0 and d <= 256:
            nd = _cdiv(d, 64)
            nf_128 = _cdiv(f, 128)
            nf_64 = f // 64
            w1_desc = TensorDescriptor.from_tensor(w1_2d, [128, 64], _LAY_128x64_BF16)
            w1_desc64 = TensorDescriptor.from_tensor(w1_2d, [64, 64], _LAY_64x64_BF16)
            grid = (min(te.numel(), 2 * _num_sms(x.device)),)
            ck = _gluon_fc1_2cta_kernel[grid](
                x_desc, w1_desc, w1_desc64,
                src_i32, offs, te, ts, ntiles,
                h, a, x.shape[0], d, f, hdim, h.stride(0), a.stride(0),
                ND=nd, NF_128=nf_128, NF_64=nf_64, SAVE_H=save_h, ACT=act, num_warps=4, maxnreg=252,
            )
            _record_compiled(("gluon_fc1_2cta", nd, nf_128, nf_64, save_h, act), ck)
            return (h if save_h else None), a

        if (f % 64) == 0:
            nh_128 = _cdiv(hdim, 128)
            nf_64 = f // 64
            w1_desc = TensorDescriptor.from_tensor(w1_2d, [128, 64], _LAY_128x64_BF16)
            occ = 1 if nh_128 >= 3 else 2
            grid = (min(te.numel(), occ * _num_sms(x.device)),)
            ck = _gluon_fc1_bn128_kernel[grid](
                x_desc, w1_desc, h_desc, a_desc,
                src_i32, offs, te, ts, ntiles,
                h, a, x.shape[0], d, f, hdim, h.stride(0), a.stride(0),
                NH_128=nh_128, NF_64=nf_64, SAVE_H=save_h, ACT=act, num_warps=4, maxnreg=252,
            )
            _record_compiled(("gluon_fc1_bn128", nh_128, nf_64, save_h, act), ck)
            return (h if save_h else None), a

        nf = _cdiv(f, 64)
        w1_desc = TensorDescriptor.from_tensor(w1_2d, [64, 64], _LAY_64x64_BF16)
        occ = 1 if (act == ACT_SWIGLU and nf >= 3) else 2
        grid = (min(te.numel(), occ * _num_sms(x.device)),)
        ck = _gluon_fc1_act_full_kernel[grid](
            x_desc, w1_desc, h_desc, a_desc,
            src_i32, offs, te, ts, ntiles,
            h, a, x.shape[0], d, f, hdim, h.stride(0), a.stride(0),
            NF=nf, SAVE_H=save_h, ACT=act, num_warps=4,
        )
        _record_compiled(("gluon_fc1_bn64", nf, save_h, act), ck)
        return (h if save_h else None), a

    if x.is_cuda and x.dtype == torch.bfloat16:
        from .triton_grouped import gather_fc1_swiglu
        tm2 = (tile_map[0], tile_map[1]) if tile_map is not None else None
        return gather_fc1_swiglu(x, src, w1, offs, save_h=save_h, tile_map=tm2, act=act)
    return _fallback_fc1_act(x, src, w1, offs, save_h, act)


def _can_use_gluon_dau(dy: torch.Tensor, w2: torch.Tensor, h: torch.Tensor) -> bool:
    if not is_gluon_moe_available(dy.device):
        return False
    e, dout, f = w2.shape
    if f <= 0 or f > 256 or e <= 0 or dout <= 0:
        return False
    if not (w2.is_contiguous() and _tma_2d_ok(dy) and _tma_2d_ok(w2.view(e * dout, f)) and _tma_2d_ok(h)):
        return False
    return (f % 8) == 0 and (dout % 64) == 0


def gluon_gather_dau_act_bwd(
    dy: torch.Tensor,
    src: torch.Tensor,
    w2: torch.Tensor,
    offs: torch.Tensor,
    h: torch.Tensor,
    gate_r: torch.Tensor,
    tile_map: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    act: int = ACT_SWIGLU,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused gather dY + W2 dgrad + SwiGLU/ReLU^2 bwd + FP32 dgate via sm_103 Gluon BN=128."""
    r = src.numel()
    e, dout, f = w2.shape
    dh = torch.empty_like(h)
    aw = h.new_empty(r, f)
    dgate_r = torch.zeros(r, device=h.device, dtype=torch.float64 if h.dtype == torch.float64 else torch.float32)
    if r == 0:
        return dh, aw, dgate_r

    if _can_use_gluon_dau(dy, w2, h) and r < (1 << 31) - 128:
        te, ts, ntiles = tile_map if tile_map is not None else gluon_build_tile_map(offs, r, 128)
        nf_128 = _cdiv(f, 128)
        nf_64 = _cdiv(f, 64)
        src_i32 = src if src.dtype == torch.int32 else src.to(torch.int32)
        dy_desc = TensorDescriptor.from_tensor(dy, [1, 64], _LAY_128x64_BF16)
        w2_desc = TensorDescriptor.from_tensor(w2.view(e * dout, f), [64, 128], _LAY_64x128_BF16)
        grid = (min(te.numel(), 2 * _num_sms(dy.device)),)
        f_align64 = (f % 64) == 0
        ck = _gluon_dau_bn128_kernel[grid](
            dy_desc, w2_desc,
            src_i32, offs, te, ts, ntiles,
            gate_r, h, dh, aw, dgate_r,
            dy.shape[0], dout, f, h.stride(0), dh.stride(0), aw.stride(0),
            NF_128=nf_128, NF_64=nf_64, F_ALIGN64=f_align64, ACT=act, num_warps=4, maxnreg=252,
        )
        _record_compiled(("gluon_dau_bn128", nf_128, nf_64, f_align64, act), ck)
        return dh, aw, dgate_r

    if dy.is_cuda and dy.dtype == torch.bfloat16:
        from .triton_grouped import gather_dau_dswiglu
        tm2 = (tile_map[0], tile_map[1]) if tile_map is not None else None
        dh_t, aw_t, dg_t = gather_dau_dswiglu(dy, src, w2, offs, h, gate_r, tile_map=tm2, act=act)
        # Upstream fallback leaves dgate rows >= offs[-1] uninitialized on partial routes -> zero them (no host sync).
        live = torch.arange(r, device=dy.device, dtype=torch.int64) < offs[-1].to(torch.int64)
        dg_t = torch.where(live, dg_t, torch.zeros((), device=dg_t.device, dtype=dg_t.dtype))
        return dh_t, aw_t, dg_t
    return _fallback_dau_act_bwd(dy, src, w2, offs, h, gate_r, act)


def _can_use_gluon_rows(a: torch.Tensor, w: torch.Tensor, w_transpose: bool) -> bool:
    if not is_gluon_moe_available(a.device):
        return False
    e = w.shape[0]
    n_out = w.shape[1] if w_transpose else w.shape[2]
    k_dim = w.shape[2] if w_transpose else w.shape[1]
    if n_out <= 0 or n_out > 256 or e <= 0 or k_dim <= 0:
        return False
    if not _tma_2d_ok(a):
        return False
    w_rows = n_out if w_transpose else k_dim
    w_cols = k_dim if w_transpose else n_out
    if not (w.is_contiguous() and _tma_2d_ok(w.view(e * w_rows, w_cols))):
        return False
    if (n_out % 8) != 0:
        return False
    if (not w_transpose) and ((k_dim % 64) != 0):
        return False
    if w_transpose and ((n_out % 64) != 0):
        return False
    return True


def _resolve_combine_mode(s: int, k: int, n_out: int, mode: str, all_valid: bool = False) -> str:
    # LWR (EPI_MODE=2: atomic ready-counter last-writer-reduces) is RETIRED on GB300: measured 0.51-0.55x of the
    # Triton baseline (vs 1.25x for TMA-store + combine_gather) AND it spills 20-110 B under runtime integer
    # specialization. "lwr" and "auto" therefore both resolve to the deterministic zero-atomic "tma_combine".
    if mode in ("auto", "lwr"):
        return "tma_combine"
    if mode not in ("tma_combine", "slot_combine"):
        raise ValueError(f"unknown combine mode {mode!r}; expected 'auto', 'tma_combine', 'slot_combine' (or retired 'lwr')")
    return mode


def gluon_fc2_combine_fwd(
    a: torch.Tensor,
    w2: torch.Tensor,
    offs: torch.Tensor,
    src: torch.Tensor,
    slot: torch.Tensor,
    inv: torch.Tensor,
    gate: torch.Tensor,
    s: int,
    k: int,
    tile_map: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    mode: str | None = None,
    all_valid: bool = False,
) -> torch.Tensor:
    """FC2 BN=128 grouped GEMM + deterministic FP32 gate-weighted combine."""
    e, dout, f = w2.shape
    r = a.shape[0]
    # Resolve (and validate) the combine mode BEFORE any early return so bad modes always fail closed.
    eff_mode = _resolve_combine_mode(s, k, dout, COMBINE_MODE if mode is None else mode, all_valid=all_valid)
    if s == 0 or dout == 0:
        return a.new_empty(s, dout)
    if r == 0:
        return a.new_zeros(s, dout)

    if _can_use_gluon_rows(a, w2, w_transpose=True) and r < (1 << 31) - 128:
        te, ts, ntiles = tile_map if tile_map is not None else gluon_build_tile_map(offs, r, 128)
        nn_128 = _cdiv(dout, 128)
        nn_64 = _cdiv(dout, 64)
        a_desc = TensorDescriptor.from_tensor(a, [128, 64], _LAY_128x64_BF16)
        w2_desc = TensorDescriptor.from_tensor(w2.view(e * dout, f), [128, 64], _LAY_128x64_BF16)
        grid = (min(te.numel(), 2 * _num_sms(a.device)),)
        gate_flat = gate.reshape(-1).contiguous()

        if eff_mode == "slot_combine":
            oslot = torch.empty(s, k, dout, device=a.device, dtype=a.dtype) if all_valid else torch.zeros(s, k, dout, device=a.device, dtype=a.dtype)
            ck = _gluon_grouped_rows_bn128_kernel[grid](
                a_desc, w2_desc, a_desc, offs, te, ts, ntiles,
                src, slot, gate_flat, oslot, offs, oslot,
                f, dout, k, oslot.stride(1), oslot.stride(0), oslot.stride(1),
                NN_128=nn_128, NN_64=nn_64, W_TRANSPOSE=True, EPI_MODE=1, HAS_GATE=True, num_warps=4,
            )
            _record_compiled(("gluon_fc2_bn128_slot", nn_128, nn_64), ck)
            return gluon_combine_slot(oslot, gate_flat, a.dtype)

        o = a.new_empty(r, dout)
        o_desc = TensorDescriptor.from_tensor(o, [128, 64], _LAY_128x64_BF16)
        ck = _gluon_grouped_rows_bn128_kernel[grid](
            a_desc, w2_desc, o_desc, offs, te, ts, ntiles,
            src, slot, gate_flat, o, offs, o,
            f, dout, k, o.stride(0), 0, 0,
            NN_128=nn_128, NN_64=nn_64, W_TRANSPOSE=True, EPI_MODE=0, HAS_GATE=True, num_warps=4,
        )
        _record_compiled(("gluon_fc2_bn128_tma", nn_128, nn_64), ck)
        return gluon_combine(o, inv, gate_flat, s, k, a.dtype, offs=offs)

    if a.is_cuda and a.dtype == torch.bfloat16:
        from .triton_grouped import fc2_rows
        tm2 = (tile_map[0], tile_map[1]) if tile_map is not None else None
        o = fc2_rows(a, w2, offs, tile_map=tm2)
        return gluon_combine(o, inv, gate.reshape(-1).contiguous(), s, k, a.dtype, offs=offs)
    o = _fallback_grouped_rows(a, w2.transpose(1, 2), offs)
    return gluon_combine(o, inv, gate.reshape(-1).contiguous(), s, k, a.dtype, offs=offs)


def gluon_dgrad_fc1_combine_bwd(
    dh: torch.Tensor,
    w1: torch.Tensor,
    offs: torch.Tensor,
    src: torch.Tensor,
    slot: torch.Tensor,
    inv: torch.Tensor,
    s: int,
    k: int,
    tile_map: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    mode: str | None = None,
    all_valid: bool = False,
) -> torch.Tensor:
    """dgrad FC1 (dXs = dH @ W1) BN=128 + deterministic FP32 dx combine."""
    e, hdim, din = w1.shape
    r = dh.shape[0]
    eff_mode = _resolve_combine_mode(s, k, din, COMBINE_MODE if mode is None else mode, all_valid=all_valid)
    if s == 0 or din == 0:
        return dh.new_empty(s, din)
    if r == 0:
        return dh.new_zeros(s, din)

    if _can_use_gluon_rows(dh, w1, w_transpose=False) and r < (1 << 31) - 128:
        te, ts, ntiles = tile_map if tile_map is not None else gluon_build_tile_map(offs, r, 128)
        nn_128 = _cdiv(din, 128)
        nn_64 = _cdiv(din, 64)
        a_desc = TensorDescriptor.from_tensor(dh, [128, 64], _LAY_128x64_BF16)
        w1_desc = TensorDescriptor.from_tensor(w1.view(e * hdim, din), [64, 128], _LAY_64x128_BF16)
        grid = (min(te.numel(), 2 * _num_sms(dh.device)),)

        if eff_mode == "slot_combine":
            oslot = torch.empty(s, k, din, device=dh.device, dtype=dh.dtype) if all_valid else torch.zeros(s, k, din, device=dh.device, dtype=dh.dtype)
            ck = _gluon_grouped_rows_bn128_kernel[grid](
                a_desc, w1_desc, a_desc, offs, te, ts, ntiles,
                src, slot, offs, oslot, offs, oslot,
                hdim, din, k, oslot.stride(1), oslot.stride(0), oslot.stride(1),
                NN_128=nn_128, NN_64=nn_64, W_TRANSPOSE=False, EPI_MODE=1, HAS_GATE=False, num_warps=4,
            )
            _record_compiled(("gluon_dgrad1_bn128_slot", nn_128, nn_64), ck)
            return gluon_combine_slot(oslot, None, dh.dtype)

        dxs = dh.new_empty(r, din)
        o_desc = TensorDescriptor.from_tensor(dxs, [128, 64], _LAY_128x64_BF16)
        ck = _gluon_grouped_rows_bn128_kernel[grid](
            a_desc, w1_desc, o_desc, offs, te, ts, ntiles,
            src, slot, offs, dxs, offs, dxs,
            hdim, din, k, dxs.stride(0), 0, 0,
            NN_128=nn_128, NN_64=nn_64, W_TRANSPOSE=False, EPI_MODE=0, HAS_GATE=False, num_warps=4,
        )
        _record_compiled(("gluon_dgrad1_bn128_tma", nn_128, nn_64), ck)
        return gluon_combine(dxs, inv, None, s, k, dh.dtype, offs=offs)

    if dh.is_cuda and dh.dtype == torch.bfloat16:
        from .triton_grouped import dgrad_fc1_rows
        tm2 = (tile_map[0], tile_map[1]) if tile_map is not None else None
        dxs = dgrad_fc1_rows(dh, w1, offs, tile_map=tm2)
        return gluon_combine(dxs, inv, None, s, k, dh.dtype, offs=offs)
    dxs = _fallback_grouped_rows(dh, w1, offs)
    return gluon_combine(dxs, inv, None, s, k, dh.dtype, offs=offs)


def _can_use_gluon_wgrad(a: torch.Tensor, b: torch.Tensor) -> bool:
    # At max(M, N) > 256 (e.g. GMoE-G4 d_g=512: 512x192 / 384x512), triton_grouped.wgrad is
    # 1.27x faster on B300 sm_103 with 0 spills and direct in-kernel src_a/src_b gather.
    if max(a.shape[1], b.shape[1]) > 256:
        return False
    return is_gluon_moe_available(b.device) and _tma_2d_ok(a) and _tma_2d_ok(b)


def gluon_wgrad(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    e: int,
    src_a: torch.Tensor | None = None,
    src_b: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    *,
    safe_src_b: bool = False,
) -> torch.Tensor:
    """1D Persistent Blackwell Gluon K-grouped wgrad: dW[e] = sum_{r in e} A[ga(r)]^T @ B[gb(r)]."""
    m_dim, n_dim = a.shape[1], b.shape[1]
    odt = out_dtype or b.dtype
    out = torch.empty(e, m_dim, n_dim, device=b.device, dtype=odt)
    if e == 0 or m_dim == 0 or n_dim == 0:
        return out
    if a.shape[0] == 0 or b.shape[0] == 0:
        return out.zero_()

    if _can_use_gluon_wgrad(a, b) and odt in (torch.bfloat16, torch.float32):
        nm_sub = 2 if m_dim > 128 else 1
        nn_sub = 2 if n_dim > 128 else 1
        a_desc_l = TensorDescriptor.from_tensor(a, [64, 128], _LAY_64x128_BF16)
        a_desc_g = TensorDescriptor.from_tensor(a, [1, 128], _LAY_64x128_BF16)
        b_desc_l = TensorDescriptor.from_tensor(b, [64, 128], _LAY_64x128_BF16)
        b_desc_g = TensorDescriptor.from_tensor(b, [1, 128], _LAY_64x128_BF16)
        srca_i32 = offs if src_a is None else (src_a if src_a.dtype == torch.int32 else src_a.to(torch.int32))
        srcb_i32 = offs if src_b is None else (src_b if src_b.dtype == torch.int32 else src_b.to(torch.int32))
        nt_m = _cdiv(m_dim, nm_sub * 128)
        nt_n = _cdiv(n_dim, nn_sub * 128)
        total_work = e * nt_m * nt_n
        occ = 1 if (nm_sub == 2 and nn_sub == 2) else 2
        grid = (min(total_work, occ * _num_sms(b.device)),)
        ck = _gluon_wgrad_persistent_kernel[grid](
            a_desc_l, a_desc_g, b_desc_l, b_desc_g,
            srca_i32, srcb_i32, offs, out,
            a.shape[0], b.shape[0], e, m_dim, n_dim, out.stride(0), out.stride(1),
            GA=src_a is not None, GB=src_b is not None,
            NM_SUB=nm_sub, NN_SUB=nn_sub, OUT_FP32=(odt == torch.float32),
            num_warps=4,
        )
        _record_compiled(("gluon_wgrad", src_a is not None, src_b is not None, nm_sub, nn_sub, odt == torch.float32), ck)
        return out

    if b.is_cuda and b.dtype == torch.bfloat16:
        from .triton_grouped import wgrad as tg_wgrad
        # triton_grouped._wgrad_kernel natively masks src_a outside [0, a.shape[0]) as 0.0 -> zero HBM gather copy!
        a_use, sa_use = a, src_a
        if src_b is not None and not safe_src_b:
            vb = (src_b >= 0) & (src_b < b.shape[0])
            b_use = torch.where(
                vb.unsqueeze(1),
                b.index_select(0, src_b.clamp(0, max(b.shape[0] - 1, 0)).long()),
                torch.zeros((), device=b.device, dtype=b.dtype),
            )
            sb_use = None
        else:
            b_use, sb_use = b, src_b
        return tg_wgrad(a_use, b_use, offs, e, src_a=sa_use, src_b=sb_use, out_dtype=odt)
    return _fallback_wgrad(a, b, offs, e, src_a, src_b, odt)


# =============================================================================
# 4. Pillar 2 — Fused W_proj -> RMSNorm * sqrt(G) Prologue Custom Op
# =============================================================================

@torch.library.custom_op(f"{NS}::gmoe_gluon_proj_rmsnorm_scale_fwd", mutates_args=())
def proj_rmsnorm_scale_fwd(
    x: torch.Tensor,
    w_proj: torch.Tensor,
    norm_w: torch.Tensor,
    scale: float,
    eps: float,
    save_pre: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t, d = _validate_proj_args(x, w_proj, norm_w, "proj_rmsnorm_scale_fwd")
    eff_save_pre = bool(save_pre) or (
        torch.is_grad_enabled() and (x.requires_grad or w_proj.requires_grad or norm_w.requires_grad)
    )
    w_proj_x = w_proj if w_proj.dtype == x.dtype else w_proj.to(x.dtype)
    if (
        is_gluon_moe_available(x.device)
        and _tma_2d_ok(x)
        and _tma_2d_ok(w_proj_x)
        and w_proj_x.shape == (d, d)
        and d in (128, 256, 384, 512, 640, 768, 1024)
        and t > 0
    ):
        z_fp32 = torch.empty((t, d), device=x.device, dtype=torch.float32)
        z_bf16 = torch.empty((t, d), device=x.device, dtype=torch.bfloat16)
        z_pre = torch.empty((t, d), device=x.device, dtype=torch.bfloat16) if eff_save_pre else torch.empty((0, d), device=x.device, dtype=torch.bfloat16)
        inv_rms = torch.empty((t,), device=x.device, dtype=torch.float32) if eff_save_pre else torch.empty((0,), device=x.device, dtype=torch.float32)
        nw_f32 = (norm_w if norm_w.dtype == torch.float32 else norm_w.float()).contiguous()
        x_desc = TensorDescriptor.from_tensor(x, [128, 64], _LAY_128x64_BF16)
        w_desc = TensorDescriptor.from_tensor(w_proj_x, [128, 64], _LAY_128x64_BF16)
        n_tiles = _cdiv(t, 128)
        grid = (min(n_tiles, _num_sms(x.device)),)
        ck = _gluon_proj_rmsnorm_scale_fwd_kernel[grid](
            x_desc, w_desc, nw_f32, z_fp32, z_bf16, z_pre, inv_rms,
            t, float(scale), float(eps),
            z_fp32.stride(0), z_bf16.stride(0), z_pre.stride(0) if eff_save_pre else d,
            D=d, SAVE_PRE=eff_save_pre, num_warps=8, maxnreg=252,
        )
        _record_compiled(("gluon_proj_rmsnorm", d, eff_save_pre), ck)
        return z_fp32, z_bf16, z_pre, inv_rms

    z_pre = F.linear(x, w_proj_x)
    fdt = torch.float64 if x.dtype == torch.float64 else torch.float32
    zf = z_pre.to(fdt)
    inv_rms = torch.rsqrt(zf.pow(2).mean(dim=-1) + eps)
    z_out_f = (zf * inv_rms.unsqueeze(-1)) * norm_w.to(fdt) * scale
    z_out_x = z_out_f.clone() if z_out_f.dtype == x.dtype else z_out_f.to(x.dtype)
    if not eff_save_pre:
        z_pre = x.new_empty(0, d)
        inv_rms = z_out_f.new_empty(0)
    return z_out_f, z_out_x, z_pre, inv_rms


def _validate_proj_args(x: torch.Tensor, w_proj: torch.Tensor, norm_w: torch.Tensor, who: str) -> tuple[int, int]:
    """Shape/device contract shared by real ops AND fakes (also prevents the kernel's unmasked norm_w OOB read)."""
    if x.ndim != 2:
        raise ValueError(f"{who} expects x [T, D], got {tuple(x.shape)}")
    t, d = x.shape
    if tuple(w_proj.shape) != (d, d):
        raise ValueError(f"{who} expects w_proj [{d}, {d}], got {tuple(w_proj.shape)}")
    if tuple(norm_w.shape) != (d,):
        raise ValueError(f"{who} expects norm_w [{d}], got {tuple(norm_w.shape)}")
    if w_proj.device != x.device or norm_w.device != x.device:
        raise ValueError(f"{who} requires x/w_proj/norm_w on one device, got {x.device}/{w_proj.device}/{norm_w.device}")
    return t, d


@proj_rmsnorm_scale_fwd.register_fake
def _(x, w_proj, norm_w, scale, eps, save_pre):
    t, d = _validate_proj_args(x, w_proj, norm_w, "proj_rmsnorm_scale_fwd")
    eff_save_pre = bool(save_pre) or (
        torch.is_grad_enabled() and (x.requires_grad or w_proj.requires_grad or norm_w.requires_grad)
    )
    fdt = torch.float64 if x.dtype == torch.float64 else torch.float32
    z_fp32 = x.new_empty((t, d), dtype=fdt)
    z_bf16 = x.new_empty((t, d), dtype=x.dtype)
    z_pre = x.new_empty((t, d), dtype=x.dtype) if eff_save_pre else x.new_empty((0, d), dtype=x.dtype)
    inv_rms = x.new_empty((t,), dtype=fdt) if eff_save_pre else x.new_empty((0,), dtype=fdt)
    return z_fp32, z_bf16, z_pre, inv_rms


@torch.library.custom_op(f"{NS}::gmoe_gluon_proj_rmsnorm_scale_bwd", mutates_args=())
def proj_rmsnorm_scale_bwd(
    dz_fp32: torch.Tensor,
    dz_bf16: torch.Tensor,
    has_dz_fp32: bool,
    has_dz_bf16: bool,
    x: torch.Tensor,
    w_proj: torch.Tensor,
    norm_w: torch.Tensor,
    z_pre: torch.Tensor,
    inv_rms: torch.Tensor,
    scale: float,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t, d = _validate_proj_args(x, w_proj, norm_w, "proj_rmsnorm_scale_bwd")
    if t == 0:
        return x.new_zeros(x.shape), w_proj.new_zeros(w_proj.shape), norm_w.new_zeros(norm_w.shape)
    w_proj_x = w_proj if w_proj.dtype == x.dtype else w_proj.to(x.dtype)
    if z_pre.shape != (t, d) or inv_rms.shape != (t,):
        # Safe recompute if low-level proj_rmsnorm_scale_fwd was called with save_pre=False
        z_pre = F.linear(x, w_proj_x).contiguous()
        fdt_r = torch.float64 if x.dtype == torch.float64 else torch.float32
        inv_rms = torch.rsqrt(z_pre.to(fdt_r).pow(2).mean(dim=-1) + eps).contiguous()

    if _HAS_TRITON and x.is_cuda and x.dtype != torch.float64 and d <= 2048:
        # Kernel assumes unit column stride on every row-major operand -> force contiguity at the op boundary.
        z_pre = z_pre.contiguous()
        inv_rms = inv_rms.contiguous()
        if has_dz_fp32:
            dz_fp32 = dz_fp32.contiguous()
        if has_dz_bf16:
            dz_bf16 = dz_bf16.contiguous()
        dz_pre = torch.empty_like(z_pre, memory_format=torch.contiguous_format)
        bd = _next_pow2(max(d, 32))
        bt = 2 if bd >= 2048 else (4 if bd >= 1024 else 8)
        nw = 8 if bd >= 2048 else 4
        n_ctas = min(_cdiv(t, bt), _num_sms(x.device))
        dw_part = torch.empty((n_ctas, d), device=x.device, dtype=torch.float32)
        nw_f32 = (norm_w if norm_w.dtype == torch.float32 else norm_w.float()).contiguous()
        ck = _rmsnorm_scale_bwd_partial_kernel[(n_ctas,)](
            z_pre, inv_rms, nw_f32, dz_fp32, dz_bf16, dz_pre, dw_part,
            t, d, float(scale),
            z_pre.stride(0), dz_fp32.stride(0) if has_dz_fp32 else d,
            dz_bf16.stride(0) if has_dz_bf16 else d, dz_pre.stride(0), dw_part.stride(0),
            HAS_DY_FP32=has_dz_fp32, HAS_DY_BF16=has_dz_bf16,
            BLOCK_T=bt, BLOCK_D=bd, num_warps=nw,
        )
        _record_compiled(("rmsnorm_scale_bwd", bd, bt, has_dz_fp32, has_dz_bf16), ck)
        d_norm_w = dw_part.sum(dim=0).to(norm_w.dtype)
        dx = dz_pre @ w_proj_x
        dw_proj = (dz_pre.t() @ x).to(w_proj.dtype)
        return dx, dw_proj, d_norm_w

    fdt = torch.float64 if x.dtype == torch.float64 else torch.float32
    dy = torch.zeros((t, d), device=x.device, dtype=fdt)
    if has_dz_fp32:
        dy = dy + dz_fp32.to(fdt)
    if has_dz_bf16:
        dy = dy + dz_bf16.to(fdt)
    dy_s = dy * scale
    z_hat = z_pre.to(fdt) * inv_rms.to(fdt).unsqueeze(-1)
    d_norm_w = (dy_s * z_hat).sum(dim=0).to(norm_w.dtype)
    g = dy_s * norm_w.to(fdt).unsqueeze(0)
    dot = (g * z_hat).mean(dim=-1, keepdim=True)
    dz_pre = (inv_rms.to(fdt).unsqueeze(-1) * (g - z_hat * dot)).to(x.dtype)
    dx = dz_pre @ w_proj_x
    dw_proj = (dz_pre.t() @ x).to(w_proj.dtype)
    return dx, dw_proj, d_norm_w


@proj_rmsnorm_scale_bwd.register_fake
def _(dz_fp32, dz_bf16, has_dz_fp32, has_dz_bf16, x, w_proj, norm_w, z_pre, inv_rms, scale, eps=1e-6):
    _validate_proj_args(x, w_proj, norm_w, "proj_rmsnorm_scale_bwd")
    return x.new_empty(x.shape), w_proj.new_empty(w_proj.shape), norm_w.new_empty(norm_w.shape)


def _proj_setup_ctx(ctx, inputs, output):
    x, w_proj, norm_w, scale, eps, save_pre = inputs
    _, _, z_pre, inv_rms = output
    ctx.mark_non_differentiable(z_pre, inv_rms)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, w_proj, norm_w, z_pre, inv_rms)
    ctx.scale = float(scale)
    ctx.eps = float(eps)


def _proj_backward(ctx, dz_fp32, dz_bf16, _dzp, _dir):
    x, w_proj, norm_w, z_pre, inv_rms = ctx.saved_tensors
    has_f = dz_fp32 is not None
    has_b = dz_bf16 is not None
    if not (has_f or has_b):
        return None, None, None, None, None, None
    dzf = dz_fp32.contiguous() if has_f else x.new_empty((0, x.shape[1]), dtype=torch.float32)
    dzb = dz_bf16.contiguous() if has_b else x.new_empty((0, x.shape[1]), dtype=x.dtype)
    dx, dw_proj, d_norm_w = proj_rmsnorm_scale_bwd(
        dzf, dzb, has_f, has_b, x, w_proj, norm_w, z_pre, inv_rms, ctx.scale, ctx.eps,
    )
    return dx, dw_proj, d_norm_w, None, None, None


proj_rmsnorm_scale_fwd.register_autograd(_proj_backward, setup_context=_proj_setup_ctx)


def gluon_proj_rmsnorm_scale(
    x: torch.Tensor,
    w_proj: torch.Tensor,
    norm_w: torch.Tensor,
    scale: float,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused W_proj -> RMSNorm * scale returning (z_fp32_for_router, z_bf16_for_experts)."""
    need_grad = torch.is_grad_enabled() and (x.requires_grad or w_proj.requires_grad or norm_w.requires_grad)
    zf, zb, _, _ = proj_rmsnorm_scale_fwd(
        x.contiguous(), w_proj.contiguous(), norm_w.contiguous(), float(scale), float(eps), bool(need_grad),
    )
    return zf, zb


# =============================================================================
# 5. Pillar 2 — Full Routed-Expert Training Custom Op (Drop-in for expert_ffn)
# =============================================================================

def _validate_idx_args(x, idx, gate, w1, w2, act) -> None:
    if x.ndim != 2 or idx.ndim != 2 or gate.ndim != 2 or w1.ndim != 3 or w2.ndim != 3:
        raise ValueError(
            f"gluon_expert_ffn_fwd expects x [S,D], idx [S,K], gate [S,K], w1 [E,H,D], w2 [E,Dout,F]; got "
            f"{tuple(x.shape)}, {tuple(idx.shape)}, {tuple(gate.shape)}, {tuple(w1.shape)}, {tuple(w2.shape)}"
        )
    s, k = idx.shape
    if x.shape[0] != s or tuple(gate.shape) != (s, k):
        raise ValueError(f"gluon_expert_ffn_fwd x rows {x.shape[0]} / gate {tuple(gate.shape)} must match idx {tuple(idx.shape)}")
    if idx.is_floating_point() or idx.dtype == torch.bool or idx.is_complex():
        raise TypeError(f"gluon_expert_ffn_fwd idx must be integer, got {idx.dtype}")
    if not (idx.device == gate.device == w1.device == w2.device == x.device):
        raise ValueError(f"gluon_expert_ffn_fwd requires x/idx/gate/w1/w2 on one device, got "
                         f"{x.device}/{idx.device}/{gate.device}/{w1.device}/{w2.device}")
    e = w1.shape[0]
    if w1.shape[2] != x.shape[1]:
        raise ValueError(f"gluon_expert_ffn_fwd w1.shape[2]={w1.shape[2]} != x.shape[1]={x.shape[1]}")
    f_exp = w1.shape[1] // 2 if int(act) == ACT_SWIGLU else w1.shape[1]
    if int(act) == ACT_SWIGLU and (w1.shape[1] % 2) != 0:
        raise ValueError(f"gluon_expert_ffn_fwd SwiGLU requires even w1.shape[1], got {w1.shape[1]}")
    if w2.shape[0] != e or w2.shape[2] != f_exp:
        raise ValueError(f"gluon_expert_ffn_fwd w2 shape {tuple(w2.shape)} incompatible with E={e}, F={f_exp}")


@torch.library.custom_op(f"{NS}::gmoe_gluon_expert_ffn_fwd", mutates_args=())
def gluon_expert_ffn_fwd(
    x: torch.Tensor,
    idx: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    act: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _validate_idx_args(x, idx, gate, w1, w2, act)
    s, k = idx.shape
    e = w1.shape[0]
    if e == 0 or s == 0 or k == 0:
        dev = x.device
        return (
            x.new_zeros(s, w2.shape[1]),
            x.new_empty(0, w1.shape[1]),
            torch.empty(0, device=dev, dtype=torch.int64),
            torch.empty(0, device=dev, dtype=torch.int32),
            torch.empty(0, device=dev, dtype=torch.int32),
            torch.full((s * k,), -1, device=dev, dtype=torch.int32),
            torch.zeros(e, device=dev, dtype=torch.int32),
            torch.full((e,), -1, device=dev, dtype=torch.int32),
            torch.zeros(e, device=dev, dtype=torch.int32),
            torch.zeros(1, device=dev, dtype=torch.int32),
        )
    w1_x = (w1 if w1.dtype == x.dtype else w1.to(x.dtype)).contiguous()
    w2_x = (w2 if w2.dtype == x.dtype else w2.to(x.dtype)).contiguous()
    x = x.contiguous()
    gate = gate.contiguous()
    perm, src, slot, inv, offs = _route_meta_fast(idx.contiguous(), e)
    te, ts, ntiles = gluon_build_tile_map(offs, src.numel(), 128)
    h, a = gluon_gather_fc1_act(x, src, w1_x, offs, save_h=True, tile_map=(te, ts, ntiles), act=act)
    out = gluon_fc2_combine_fwd(a, w2_x, offs, src, slot, inv, gate, s, k, tile_map=(te, ts, ntiles))
    return out, h, perm, src, slot, inv, offs, te, ts, ntiles


@gluon_expert_ffn_fwd.register_fake
def _(x, idx, gate, w1, w2, act):
    _validate_idx_args(x, idx, gate, w1, w2, act)
    s, k = idx.shape
    e = w1.shape[0]
    r_eff = 0 if (e == 0 or s == 0 or k == 0) else (s * k)
    p = _cdiv(r_eff, 128) + e
    return (
        x.new_empty(s, w2.shape[1]),
        x.new_empty(r_eff, w1.shape[1]),
        idx.new_empty(r_eff, dtype=torch.int64),
        idx.new_empty(r_eff, dtype=torch.int32),
        idx.new_empty(r_eff, dtype=torch.int32),
        idx.new_empty(s * k, dtype=torch.int32),
        idx.new_empty(e, dtype=torch.int32),
        idx.new_empty(p, dtype=torch.int32),
        idx.new_empty(p, dtype=torch.int32),
        idx.new_empty(1, dtype=torch.int32),
    )


@torch.library.custom_op(f"{NS}::gmoe_gluon_expert_ffn_bwd", mutates_args=())
def gluon_expert_ffn_bwd(
    dout: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    h: torch.Tensor,
    perm: torch.Tensor,
    src: torch.Tensor,
    slot: torch.Tensor,
    inv: torch.Tensor,
    offs: torch.Tensor,
    te: torch.Tensor,
    ts: torch.Tensor,
    ntiles: torch.Tensor,
    k: int,
    act: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s = dout.shape[0]
    e = w1.shape[0]
    if e == 0 or s == 0 or k == 0 or h.shape[0] == 0:
        return x.new_zeros(x.shape), gate.new_zeros(gate.shape), w1.new_zeros(w1.shape), w2.new_zeros(w2.shape)
    dout = dout.to(x.dtype).contiguous()
    w1_x = (w1 if w1.dtype == x.dtype else w1.to(x.dtype)).contiguous()
    w2_x = (w2 if w2.dtype == x.dtype else w2.to(x.dtype)).contiguous()
    # Saved route metadata may come from direct routed-op callers as int64 / strided views.
    src = _narrow_route_i32(src).contiguous()
    slot = _narrow_route_i32(slot).contiguous()
    inv = _narrow_route_i32(inv).contiguous()
    offs = _narrow_route_i32(offs).contiguous()
    x = x.contiguous()
    # Partial pre-sorted routes may carry -1 / out-of-range perm sentinels in the tail beyond offs[-1].
    gate_flat = gate.reshape(-1)
    r_g = gate_flat.numel()
    perm_l = perm.long()
    perm_ok = (perm_l >= 0) & (perm_l < r_g)
    gate_r = torch.where(
        perm_ok, gate_flat.index_select(0, perm_l.clamp(0, max(r_g - 1, 0))),
        torch.zeros((), device=gate.device, dtype=gate.dtype),
    ).contiguous()
    tm = (te, ts, ntiles)
    # "Dead" sorted rows contribute exactly 0 to every gradient: gate == 0 (dh == 0 by construction) or an
    # all-zero dout row (dau == 0). Folding them into the per-row gate the dau kernel already reads makes it emit
    # aw == 0 and dh == 0 for those rows at zero extra cost (dgate = <dau, a> is gate-independent and already
    # guarded on dau == 0), so 0 * Inf can never reach dW2 / dX when the forward activation overflowed.
    r_rows = src.numel()
    src_cl = src.long().clamp(0, max(s - 1, 0))
    dout_zero_tok = (dout == 0).all(dim=1)
    dead_r = (gate_r == 0.0) | dout_zero_tok.index_select(0, src_cl)
    gate_r_eff = torch.where(dead_r, torch.zeros((), device=gate_r.device, dtype=gate_r.dtype), gate_r)
    dh, aw, dgate_r = gluon_gather_dau_act_bwd(dout, src, w2_x, offs, h, gate_r_eff, tile_map=tm, act=act)
    src_a_w2 = torch.where(dead_r, torch.full_like(src, s), src)
    dw2 = gluon_wgrad(dout, aw, offs, e, src_a=src_a_w2, out_dtype=w2.dtype)
    inv_l0 = inv.long()
    inv_in = (inv_l0 >= 0) & (inv_l0 < r_rows)
    dead_at_inv = dead_r.index_select(0, inv_l0.clamp(0, max(r_rows - 1, 0)))
    inv_dx = torch.where(inv_in & ~dead_at_inv, inv, torch.full_like(inv, -1))
    dx = gluon_dgrad_fc1_combine_bwd(dh, w1_x, offs, src, slot, inv_dx, s, k, tile_map=tm, mode="tma_combine")
    dw1 = gluon_wgrad(dh, x, offs, e, src_b=src, out_dtype=w1.dtype, safe_src_b=True)
    inv_l = inv.long()
    r_valid_t = offs[-1].to(torch.int64).clamp(max=dgate_r.shape[0])
    valid_inv = (inv_l >= 0) & (inv_l < r_valid_t)
    dgate_flat = torch.where(
        valid_inv,
        dgate_r.index_select(0, inv_l.clamp(0, max(dgate_r.shape[0] - 1, 0))),
        torch.zeros((), device=dgate_r.device, dtype=dgate_r.dtype),
    )
    dgate = dgate_flat.view(s, k).to(gate.dtype)
    return dx, dgate, dw1, dw2


@gluon_expert_ffn_bwd.register_fake
def _(dout, x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, ntiles, k, act):
    return x.new_empty(x.shape), gate.new_empty(gate.shape), w1.new_empty(w1.shape), w2.new_empty(w2.shape)


def _ffn_setup_ctx(ctx, inputs, output):
    x, idx, gate, w1, w2, act = inputs
    _, h, perm, src, slot, inv, offs, te, ts, ntiles = output
    ctx.mark_non_differentiable(h, perm, src, slot, inv, offs, te, ts, ntiles)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, ntiles)
    ctx.k = idx.shape[1]
    ctx.act = act


def _ffn_backward(ctx, dout, _dh, _dperm, _dsrc, _dslot, _dinv, _doffs, _dte, _dts, _dnt):
    x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, ntiles = ctx.saved_tensors
    if dout is None:
        return None, None, None, None, None, None
    dx, dgate, dw1, dw2 = gluon_expert_ffn_bwd(
        dout, x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, ntiles, ctx.k, ctx.act,
    )
    return dx, None, dgate, dw1, dw2, None


gluon_expert_ffn_fwd.register_autograd(_ffn_backward, setup_context=_ffn_setup_ctx)


def _route_check(cond: torch.Tensor, msg: str) -> None:
    """Zero-host-sync structural check: device-side assert on CUDA, eager raise on CPU."""
    if cond.device.type == "cpu":
        if not bool(cond):
            raise ValueError(msg)
    else:
        torch._assert_async(cond, msg)


def _validate_route_values(perm, src, slot, inv, offs, s: int, k: int, r: int) -> None:
    """Validate pre-sorted route VALUES (monotone in-bounds offs; in-range src/slot/perm for routed rows)."""
    if r == 0 or offs.numel() == 0:
        return
    o64 = offs.to(torch.int64)
    _route_check(
        (o64[0] >= 0) & (o64[-1] <= r) & ((o64[1:] >= o64[:-1]).all() if o64.numel() > 1 else torch.ones((), dtype=torch.bool, device=o64.device)),
        f"route offs must be non-decreasing with 0 <= offs[0] <= offs[-1] <= S*K={r}",
    )
    live = torch.arange(r, device=offs.device, dtype=torch.int64) < o64[-1]
    s64, sl64, p64 = src.to(torch.int64), slot.to(torch.int64), perm.to(torch.int64)
    _route_check(
        ((~live) | ((s64 >= 0) & (s64 < s) & (sl64 >= 0) & (sl64 < k) & (p64 >= 0) & (p64 < r))).all(),
        f"route sorted_tok/sorted_slot/perm out of range for routed rows (S={s}, K={k}, R={r})",
    )
    i64 = inv.to(torch.int64)
    _route_check(((i64 >= -1) & (i64 < r)).all(), f"route inv must lie in [-1, S*K={r})")
    # Bijection on the live prefix: perm[j] == src[j]*K + slot[j] and inv[perm[j]] == j; conversely every
    # non-negative inv entry must point at a live row whose perm points back. (Prevents y/grad inconsistency.)
    j_ar = torch.arange(r, device=offs.device, dtype=torch.int64)
    p_cl = p64.clamp(0, r - 1)
    fwd_ok = (p64 == s64 * k + sl64) & (i64.index_select(0, p_cl) == j_ar)
    _route_check(((~live) | fwd_ok).all(), "route perm/sorted_tok/sorted_slot/inv are not a consistent bijection on routed rows")
    inv_live = i64 >= 0
    i_cl = i64.clamp(0, r - 1)
    back_ok = (i64 < o64[-1]) & (p64.index_select(0, i_cl) == j_ar)
    _route_check(((~inv_live) | back_ok).all(), "route inv entries must point at routed rows whose perm points back")


def _narrow_route_i32(t: torch.Tensor) -> torch.Tensor:
    """Narrow an integer route tensor to int32 WITHOUT wrapping: out-of-int32 values become the -1 sentinel.

    Promotes to int64 first so unsigned dtypes (uint8/uint16/...) compare and fill correctly. Callers that need
    to reject out-of-range values must run ``_validate_route_values`` on the RAW tensors before narrowing.
    """
    if t.dtype == torch.int32:
        return t
    if t.is_floating_point() or t.dtype == torch.bool or t.is_complex():
        raise TypeError(f"route tensors must be integer, got {t.dtype}")
    t64 = t.to(torch.int64)
    lim = (1 << 31) - 1
    return torch.where((t64 >= -1) & (t64 <= lim), t64, torch.full_like(t64, -1)).to(torch.int32)


def _validate_routed_args(x, gate, w1, w2, perm, src, slot, inv, offs, act) -> tuple[int, int, int, int]:
    if x.ndim != 2 or gate.ndim != 2 or w1.ndim != 3 or w2.ndim != 3:
        raise ValueError(
            f"gluon_expert_ffn_routed_fwd expects x [S,D], gate [S,K], w1 [E,H,D], w2 [E,Dout,F]; got "
            f"{tuple(x.shape)}, {tuple(gate.shape)}, {tuple(w1.shape)}, {tuple(w2.shape)}"
        )
    s, k = gate.shape
    e = w1.shape[0]
    r = s * k
    if x.shape[0] != s:
        raise ValueError(f"gluon_expert_ffn_routed_fwd x.shape[0]={x.shape[0]} != gate.shape[0]={s}")
    if not (gate.device == w1.device == w2.device == x.device):
        raise ValueError(f"gluon_expert_ffn_routed_fwd requires x/gate/w1/w2 on one device, got "
                         f"{x.device}/{gate.device}/{w1.device}/{w2.device}")
    if w1.shape[2] != x.shape[1]:
        raise ValueError(f"gluon_expert_ffn_routed_fwd w1.shape[2]={w1.shape[2]} != x.shape[1]={x.shape[1]}")
    f_exp = w1.shape[1] // 2 if int(act) == ACT_SWIGLU else w1.shape[1]
    if int(act) == ACT_SWIGLU and (w1.shape[1] % 2) != 0:
        raise ValueError(f"gluon_expert_ffn_routed_fwd SwiGLU requires even w1.shape[1], got {w1.shape[1]}")
    if w2.shape[0] != e or w2.shape[2] != f_exp:
        raise ValueError(f"gluon_expert_ffn_routed_fwd w2 shape {tuple(w2.shape)} incompatible with E={e}, F={f_exp}")
    for nm, t in (("perm", perm), ("src", src), ("slot", slot), ("inv", inv), ("offs", offs)):
        if t.ndim != 1:
            raise ValueError(f"gluon_expert_ffn_routed_fwd route tensor {nm} must be 1-D, got {tuple(t.shape)}")
        if t.is_floating_point() or t.dtype == torch.bool or t.is_complex():
            raise TypeError(f"gluon_expert_ffn_routed_fwd route tensor {nm} must be integer, got {t.dtype}")
        if t.device != x.device:
            raise ValueError(f"gluon_expert_ffn_routed_fwd route tensor {nm} on {t.device}, expected {x.device}")
    if offs.numel() != e:
        raise ValueError(f"gluon_expert_ffn_routed_fwd expects offs.numel()=={e}, got {offs.numel()}")
    if perm.numel() != r or src.numel() != r or slot.numel() != r or inv.numel() != r:
        raise ValueError(
            f"gluon_expert_ffn_routed_fwd route tensors must have numel==S*K ({r}), "
            f"got perm={perm.numel()}, src={src.numel()}, slot={slot.numel()}, inv={inv.numel()}"
        )
    return s, k, e, r


@torch.library.custom_op(f"{NS}::gmoe_gluon_expert_ffn_routed_fwd", mutates_args=())
def gluon_expert_ffn_routed_fwd(
    x: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    perm: torch.Tensor,
    src: torch.Tensor,
    slot: torch.Tensor,
    inv: torch.Tensor,
    offs: torch.Tensor,
    act: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-sort routed-expert forward consuming pre-sorted (perm, src, slot, inv, offs) from fused_router_sort."""
    s, k, e, r = _validate_routed_args(x, gate, w1, w2, perm, src, slot, inv, offs, act)
    if e == 0 or s == 0 or k == 0:
        dev = x.device
        return (
            x.new_zeros(s, w2.shape[1]),
            x.new_empty(0, w1.shape[1]),
            torch.full((e,), -1, device=dev, dtype=torch.int32),
            torch.zeros(e, device=dev, dtype=torch.int32),
            torch.zeros(1, device=dev, dtype=torch.int32),
        )
    w1_x = (w1 if w1.dtype == x.dtype else w1.to(x.dtype)).contiguous()
    w2_x = (w2 if w2.dtype == x.dtype else w2.to(x.dtype)).contiguous()
    # Direct op callers may pass int64 / strided metadata: validate the RAW route VALUES first (so out-of-range
    # int64 entries are rejected rather than clamped to the -1 sentinel), then narrow + force unit stride.
    # Zero host syncs: device-side assert on CUDA.
    _validate_route_values(perm, src, slot, inv, offs, s, k, r)
    perm_c = perm.to(torch.int64).contiguous()
    src_c = _narrow_route_i32(src).contiguous()
    slot_c = _narrow_route_i32(slot).contiguous()
    inv_c = _narrow_route_i32(inv).contiguous()
    offs_c = _narrow_route_i32(offs).contiguous()
    x_c = x.contiguous()
    gate_c = gate.contiguous()
    te, ts, ntiles = gluon_build_tile_map(offs_c, r, 128)
    h, a = gluon_gather_fc1_act(x_c, src_c, w1_x, offs_c, save_h=True, tile_map=(te, ts, ntiles), act=act)
    out = gluon_fc2_combine_fwd(a, w2_x, offs_c, src_c, slot_c, inv_c, gate_c, s, k, tile_map=(te, ts, ntiles))
    return out, h, te, ts, ntiles


@gluon_expert_ffn_routed_fwd.register_fake
def _(x, gate, w1, w2, perm, src, slot, inv, offs, act):
    s, k, e, r = _validate_routed_args(x, gate, w1, w2, perm, src, slot, inv, offs, act)
    r_eff = 0 if (e == 0 or s == 0 or k == 0) else r
    p = _cdiv(r_eff, 128) + e
    return (
        x.new_empty(s, w2.shape[1]),
        x.new_empty(r_eff, w1.shape[1]),
        offs.new_empty(p, dtype=torch.int32),
        offs.new_empty(p, dtype=torch.int32),
        offs.new_empty(1, dtype=torch.int32),
    )


def _ffn_routed_setup_ctx(ctx, inputs, output):
    x, gate, w1, w2, perm, src, slot, inv, offs, act = inputs
    _, h, te, ts, ntiles = output
    ctx.mark_non_differentiable(h, te, ts, ntiles)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, ntiles)
    ctx.k = gate.shape[1]
    ctx.act = act


def _ffn_routed_backward(ctx, dout, _dh, _dte, _dts, _dnt):
    x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, ntiles = ctx.saved_tensors
    if dout is None:
        return (None,) * 10
    dx, dgate, dw1, dw2 = gluon_expert_ffn_bwd(
        dout, x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, ntiles, ctx.k, ctx.act,
    )
    return dx, dgate, dw1, dw2, None, None, None, None, None, None


gluon_expert_ffn_routed_fwd.register_autograd(_ffn_routed_backward, setup_context=_ffn_routed_setup_ctx)


# ---- Public AutocastCUDA registrations (FP64-preserving) ----
_AUTOCAST_LIB = torch.library.Library(NS, "IMPL")


def _ac_cast(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dt) if t.dtype in (torch.float16, torch.bfloat16, torch.float32) else t


def _ffn_fwd_autocast(x, idx, gate, w1, w2, act):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return gluon_expert_ffn_fwd(
            _ac_cast(x, dt), idx, gate if gate.dtype == torch.float64 else gate.float(),
            _ac_cast(w1, dt), _ac_cast(w2, dt), act,
        )


def _ffn_routed_fwd_autocast(x, gate, w1, w2, perm, src, slot, inv, offs, act):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return gluon_expert_ffn_routed_fwd(
            _ac_cast(x, dt), gate if gate.dtype == torch.float64 else gate.float(),
            _ac_cast(w1, dt), _ac_cast(w2, dt), perm, src, slot, inv, offs, act,
        )


def _ffn_bwd_autocast(dout, x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, ntiles, k, act):
    with torch.amp.autocast("cuda", enabled=False):
        return gluon_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, ntiles, k, act)


def _proj_fwd_autocast(x, w_proj, norm_w, scale, eps, save_pre):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        nw = norm_w if norm_w.dtype == torch.float64 else norm_w.float()
        return proj_rmsnorm_scale_fwd(_ac_cast(x, dt), _ac_cast(w_proj, dt), nw, scale, eps, save_pre)


def _proj_bwd_autocast(dz_fp32, dz_bf16, has_dz_fp32, has_dz_bf16, x, w_proj, norm_w, z_pre, inv_rms, scale, eps=1e-6):
    with torch.amp.autocast("cuda", enabled=False):
        return proj_rmsnorm_scale_bwd(dz_fp32, dz_bf16, has_dz_fp32, has_dz_bf16, x, w_proj, norm_w, z_pre, inv_rms, scale, eps)


_AUTOCAST_LIB.impl("gmoe_gluon_expert_ffn_fwd", _ffn_fwd_autocast, "AutocastCUDA")
_AUTOCAST_LIB.impl("gmoe_gluon_expert_ffn_routed_fwd", _ffn_routed_fwd_autocast, "AutocastCUDA")
_AUTOCAST_LIB.impl("gmoe_gluon_expert_ffn_bwd", _ffn_bwd_autocast, "AutocastCUDA")
_AUTOCAST_LIB.impl("gmoe_gluon_proj_rmsnorm_scale_fwd", _proj_fwd_autocast, "AutocastCUDA")
_AUTOCAST_LIB.impl("gmoe_gluon_proj_rmsnorm_scale_bwd", _proj_bwd_autocast, "AutocastCUDA")


# ---- Public AutocastCPU registrations (same FP64-preserving semantics on CPU autocast) ----
def _ffn_fwd_autocast_cpu(x, idx, gate, w1, w2, act):
    dt = torch.get_autocast_dtype("cpu")
    with torch.amp.autocast("cpu", enabled=False):
        return gluon_expert_ffn_fwd(
            _ac_cast(x, dt), idx, gate if gate.dtype == torch.float64 else gate.float(),
            _ac_cast(w1, dt), _ac_cast(w2, dt), act,
        )


def _ffn_routed_fwd_autocast_cpu(x, gate, w1, w2, perm, src, slot, inv, offs, act):
    dt = torch.get_autocast_dtype("cpu")
    with torch.amp.autocast("cpu", enabled=False):
        return gluon_expert_ffn_routed_fwd(
            _ac_cast(x, dt), gate if gate.dtype == torch.float64 else gate.float(),
            _ac_cast(w1, dt), _ac_cast(w2, dt), perm, src, slot, inv, offs, act,
        )


def _ffn_bwd_autocast_cpu(dout, x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, ntiles, k, act):
    with torch.amp.autocast("cpu", enabled=False):
        return gluon_expert_ffn_bwd(dout, x, gate, w1, w2, h, perm, src, slot, inv, offs, te, ts, ntiles, k, act)


def _proj_fwd_autocast_cpu(x, w_proj, norm_w, scale, eps, save_pre):
    dt = torch.get_autocast_dtype("cpu")
    with torch.amp.autocast("cpu", enabled=False):
        nw = norm_w if norm_w.dtype == torch.float64 else norm_w.float()
        return proj_rmsnorm_scale_fwd(_ac_cast(x, dt), _ac_cast(w_proj, dt), nw, scale, eps, save_pre)


def _proj_bwd_autocast_cpu(dz_fp32, dz_bf16, has_dz_fp32, has_dz_bf16, x, w_proj, norm_w, z_pre, inv_rms, scale, eps=1e-6):
    with torch.amp.autocast("cpu", enabled=False):
        return proj_rmsnorm_scale_bwd(dz_fp32, dz_bf16, has_dz_fp32, has_dz_bf16, x, w_proj, norm_w, z_pre, inv_rms, scale, eps)


_AUTOCAST_LIB.impl("gmoe_gluon_expert_ffn_fwd", _ffn_fwd_autocast_cpu, "AutocastCPU")
_AUTOCAST_LIB.impl("gmoe_gluon_expert_ffn_routed_fwd", _ffn_routed_fwd_autocast_cpu, "AutocastCPU")
_AUTOCAST_LIB.impl("gmoe_gluon_expert_ffn_bwd", _ffn_bwd_autocast_cpu, "AutocastCPU")
_AUTOCAST_LIB.impl("gmoe_gluon_proj_rmsnorm_scale_fwd", _proj_fwd_autocast_cpu, "AutocastCPU")
_AUTOCAST_LIB.impl("gmoe_gluon_proj_rmsnorm_scale_bwd", _proj_bwd_autocast_cpu, "AutocastCPU")


def gluon_expert_ffn(
    x: torch.Tensor,
    idx: torch.Tensor | None,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    act: str | int = "swiglu",
    *,
    route: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Drop-in replacement for ``expert_ops.expert_ffn`` backed by Blackwell sm_103 Gluon kernels.

    Pass ``route`` containing pre-sorted ``(perm, sorted_tok, sorted_slot, inv, offs)`` (e.g. from
    ``fused_router_sort.fused_grouped_topk_route(..., compute_sort=True)``) to skip re-sorting completely.
    """
    a = ACTS[act] if isinstance(act, str) else int(act)
    if route is not None:
        missing = [kk for kk in ("perm", "sorted_tok", "sorted_slot", "inv", "offs") if kk not in route]
        if missing:
            raise ValueError(
                f"gluon_expert_ffn route dict is missing {missing}; pass route=None to sort from idx, "
                f"or a complete pre-sorted route (e.g. fused_router_sort ... compute_sort=True)"
            )
        perm = route["perm"].detach()
        if perm.is_floating_point() or perm.dtype == torch.bool:
            raise TypeError(f"route perm must be integer, got {perm.dtype}")
        # Pass RAW integer route tensors: the op validates values before any narrowing (no silent clamping).
        src = route["sorted_tok"].detach()
        slot = route["sorted_slot"].detach()
        inv = route["inv"].detach()
        offs = route["offs"].detach()
        return gluon_expert_ffn_routed_fwd(
            x.contiguous(), gate.contiguous(), w1.contiguous(), w2.contiguous(),
            perm.contiguous(), src.contiguous(), slot.contiguous(), inv.contiguous(), offs.contiguous(), a,
        )[0]
    if idx is None:
        raise ValueError("gluon_expert_ffn requires idx or pre-sorted route dict")
    if idx.dtype != torch.int32:
        if idx.is_floating_point() or idx.dtype == torch.bool or idx.is_complex():
            raise TypeError(f"gluon_expert_ffn idx must be integer, got {idx.dtype}")
        e_lim = w1.shape[0]
        idx64 = idx.to(torch.int64)  # promote first: unsigned dtypes must not wrap the -1 sentinel
        idx = torch.where((idx64 >= 0) & (idx64 < e_lim), idx64, torch.full_like(idx64, -1)).to(torch.int32)
    return gluon_expert_ffn_fwd(
        x.contiguous(), idx.contiguous(), gate.contiguous(), w1.contiguous(), w2.contiguous(), a,
    )[0]


# =============================================================================
# 6. Pillar 3 — Single-Launch Expert-Resident Inference Kernel API
# =============================================================================

@torch.no_grad()
def expert_resident_infer_fwd(
    x: torch.Tensor,
    idx: torch.Tensor | None,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    act: str | int = "relu2",
    *,
    route: dict[str, torch.Tensor] | None = None,
    active_experts: torch.Tensor | None = None,
    experts_per_group: int = 0,
    use_lwr: bool | None = None,
    all_valid: bool = False,
) -> torch.Tensor:
    """Single-launch Blackwell sm_103 Expert-Resident W1 -> Act -> W2 -> Deterministic FP32 Combine.

    Zero HBM writes of H or A. Supports GMoE-FS (`active_experts`, zero weight copy!),
    video prefill (512^2 / 640^2 / 1080p), text prefill (2k), and low-batch decode (B=1..64).
    """
    a = ACTS[act] if isinstance(act, str) else int(act)
    s, k = gate.shape
    e_tot, hdim, din = w1.shape
    _, dout, f = w2.shape
    if s == 0 or dout == 0:
        return x.new_empty(s, dout)
    r = s * k
    if r == 0:
        return x.new_zeros(s, dout)

    # Resolve GMoE-FS active_experts mapping cleanly (honoring explicit sort_is_compact & multi-frame B_f > 1!)
    use_active = active_experts is not None
    if use_active:
        if route is not None and "sort_is_compact" in route:
            use_active = bool(route["sort_is_compact"])
        elif active_experts.ndim == 3 and active_experts.shape[0] > 1:
            if route is not None and (
                (route.get("sort_num_experts") is not None and int(route["sort_num_experts"]) == e_tot)
                or route["offs"].numel() == e_tot
            ):
                use_active = False
            else:
                raise ValueError(
                    f"expert_resident_infer_fwd active_experts expects single-frame [G, M] or [1, G, M] "
                    f"(or multi-frame global-sorted route with sort_is_compact=False / sort_num_experts=={e_tot}), "
                    f"got {tuple(active_experts.shape)}"
                )
        elif route is not None and route.get("sort_num_experts") is not None:
            if int(route["sort_num_experts"]) == e_tot and active_experts.numel() != e_tot:
                use_active = False
            elif (
                int(route["sort_num_experts"]) == e_tot
                and active_experts.numel() == e_tot
                and "compact_idx" not in route
                and "global_idx" in route
            ):
                use_active = False

    if use_active:
        if active_experts.ndim == 3 and active_experts.shape[0] != 1:
            raise ValueError(
                f"expert_resident_infer_fwd active_experts expects single-frame [G, M] or [1, G, M] "
                f"(or multi-frame global-sorted route with sort_is_compact=False / sort_num_experts=={e_tot}), "
                f"got {tuple(active_experts.shape)}"
            )
        if active_experts.ndim not in (2, 3):
            raise ValueError(f"active_experts must be 2D [G, M] or 3D [1, G, M], got {tuple(active_experts.shape)}")
        act_raw = active_experts.reshape(-1)
        e_active = act_raw.numel()
        m_per_g = int(active_experts.shape[-1])
        g_cnt = e_active // max(m_per_g, 1)
        n_per_g = int(experts_per_group) if int(experts_per_group) > 0 else (e_tot // max(g_cnt, 1))
        if g_cnt * n_per_g > e_tot:
            raise ValueError(f"active_experts G*N'={g_cnt}*{n_per_g} exceeds w1 experts {e_tot}")
        if route is not None and route["offs"].numel() != e_active:
            raise ValueError(
                f"route['offs'].numel()={route['offs'].numel()} != active_experts.numel()={e_active}"
            )
        if act_raw.dtype != torch.int32:
            act_flat = torch.where(
                (act_raw >= 0) & (act_raw < n_per_g),
                act_raw,
                torch.full_like(act_raw, -1),
            ).to(torch.int32).contiguous()
        else:
            act_flat = act_raw.contiguous()
    else:
        act_flat = torch.empty(1, device=x.device, dtype=torch.int32)
        e_active = e_tot
        m_per_g = 1
        n_per_g = e_tot

    if e_active == 0 or e_tot == 0:
        return x.new_zeros(s, dout)

    if not x.is_cuda:
        w1_r = (w1 if w1.dtype == x.dtype else w1.to(x.dtype)).contiguous()
        w2_r = (w2 if w2.dtype == x.dtype else w2.to(x.dtype)).contiguous()
        idx_cpu = None
        map_active_cpu = use_active
        if route is not None:
            # Resolve `route` FIRST (exactly like the CUDA path, which never reads `idx` when a route is given).
            has_sorted = "offs" in route and "sorted_tok" in route and "sorted_slot" in route
            if use_active and "compact_idx" in route:
                # Compact ids must go through the active_experts LUT (matches the CUDA kernels exactly).
                idx_cpu = route["compact_idx"]
            elif (not use_active) and "global_idx" in route:
                idx_cpu = route["global_idx"]
                map_active_cpu = False
            elif "idx" in route:
                idx_cpu = route["idx"]
            elif has_sorted:
                idx_cpu = torch.full((s, k), -1, device=x.device, dtype=torch.int64)
                offs_l = [0] + route["offs"].tolist()
                st_l = route["sorted_tok"].long()
                ss_l = route["sorted_slot"].long()
                for ex_i in range(len(offs_l) - 1):
                    r0_i, r1_i = offs_l[ex_i], offs_l[ex_i + 1]
                    if r1_i > r0_i:
                        idx_cpu[st_l[r0_i:r1_i], ss_l[r0_i:r1_i]] = ex_i
            elif "compact_idx" in route:
                idx_cpu = route["compact_idx"]
        if idx_cpu is None:
            idx_cpu = idx  # only when no usable route metadata was supplied
        if idx_cpu is None:
            raise ValueError("idx or route containing global_idx/compact_idx/sorted metadata is required on CPU")
        if map_active_cpu:
            idx_l = idx_cpu.long()
            valid_a = (idx_l >= 0) & (idx_l < e_active)
            safe_l = idx_l.clamp(0, max(e_active - 1, 0))
            lut_v = act_flat.to(idx_l.device).long()[safe_l]
            valid_lut = valid_a & (lut_v >= 0) & (lut_v < n_per_g)
            mapped = (safe_l // m_per_g) * n_per_g + lut_v.clamp(0, max(n_per_g - 1, 0))
            idx_cpu = torch.where(valid_lut, mapped, torch.full_like(idx_l, -1))
        idx_l2 = idx_cpu.long()
        idx_i32 = torch.where((idx_l2 >= 0) & (idx_l2 < e_tot), idx_l2, torch.full_like(idx_l2, -1)).to(torch.int32).contiguous()
        return gluon_expert_ffn_fwd(x.contiguous(), idx_i32, gate.contiguous(), w1_r, w2_r, a)[0]

    x_c = x.contiguous()
    w1_c = (w1 if w1.dtype == x_c.dtype else w1.to(x_c.dtype)).contiguous()
    w2_c = (w2 if w2.dtype == x_c.dtype else w2.to(x_c.dtype)).contiguous()
    gate_f = gate.float().reshape(-1).contiguous()

    if route is not None:
        # Caller-supplied metadata: safe (non-wrapping) int32 narrowing + unit stride for the raw-pointer kernels.
        offs = _narrow_route_i32(route["offs"]).contiguous()
        src = _narrow_route_i32(route["sorted_tok"]).contiguous()
        slot = _narrow_route_i32(route["sorted_slot"]).contiguous()
        inv = _narrow_route_i32(route["inv"]).contiguous()
    else:
        if idx is None:
            raise ValueError("either idx or route must be provided")
        _, src, slot, inv, offs = _route_meta_fast(idx.contiguous(), e_active)

    src_i32 = src if src.dtype == torch.int32 else src.to(torch.int32)
    slot_i32 = slot if slot.dtype == torch.int32 else slot.to(torch.int32)
    has_partial_route = bool(route is not None and (route.get("has_zero_experts", False) or route.get("all_valid") is False))
    is_known_complete = bool(
        (not has_partial_route)
        and (not use_active)
        and (all_valid or (route is not None and route.get("all_valid") is True))
    )

    # Low-batch decode specialization (B=1..64: R <= 2048 & avg rows/expert <= 16)
    if (
        _HAS_TRITON
        and x_c.dtype == torch.bfloat16
        and r <= 2048
        and (r // max(e_active, 1)) <= 16
        and din <= 256
        and dout <= 256
        and din == dout
    ):
        te, ts, ntiles = gluon_build_tile_map(offs, r, 16)
        bd = max(16, _next_pow2(max(din, dout)))
        bf = 16 if a == ACT_SWIGLU else 32
        oslot = torch.zeros(s, k, dout, device=x.device, dtype=x_c.dtype) if k > 1 else torch.empty(1, 1, dout, device=x.device, dtype=x_c.dtype)
        out = torch.zeros(s, dout, device=x.device, dtype=x_c.dtype)
        ck = _decode_fused_expert_kernel[(te.numel(),)](
            x_c, src_i32, slot_i32, gate_f, w1_c, w2_c, offs,
            te, ts, ntiles, act_flat, oslot, out,
            din, f, hdim, dout, k, n_per_g, m_per_g,
            x_c.stride(0), w1_c.stride(0), w2_c.stride(0), oslot.stride(0), oslot.stride(1), out.stride(0),
            BM=16, BD=bd, BF=bf, ACT=a, USE_ACTIVE_MAP=use_active, num_warps=8, num_stages=2,
        )
        _record_compiled(("decode_fused_infer", bd, bf, a, use_active), ck)
        return out if k == 1 else gluon_combine_slot(oslot, gate_f, x_c.dtype)

    can_gluon = (
        is_gluon_moe_available(x.device)
        and _tma_2d_ok(x_c)
        and _tma_2d_ok(w1_c.view(e_tot * hdim, din))
        and _tma_2d_ok(w2_c.view(e_tot * dout, f))
        and din <= 256
        and dout <= 256
        and (f % 64) == 0
        and (dout % 64) == 0
        and r < (1 << 31) - 128
    )
    if can_gluon:
        te, ts, ntiles = gluon_build_tile_map(offs, r, 128)
        nd_in = _cdiv(din, 64)
        x_desc = TensorDescriptor.from_tensor(x_c, [1, 64], _LAY_128x64_BF16)
        # Default (use_lwr is None): contiguous TMA-store O[R, Dout] + gluon_combine (zero atomics / scattered writes).
        # The resident LWR epilogue (EPI_MODE=2) is RETIRED: measured 3.0x slower than TMA+combine on GB300 AND it
        # spills (32-110 B) under runtime integer-divisibility specialization. Explicit use_lwr=True/False therefore
        # both map to the deterministic zero-atomic slot epilogue (EPI_MODE=1) + gluon_combine_slot.
        epi_mode = 1 if use_lwr is not None else 0
        grid = (min(te.numel(), _num_sms(x.device)),)

        # Hero BF=128 ReLU^2 path (CorrGDN2-128M GMoE-FS: 128x128 tcgen05_mma, 96.1 KiB SMEM!)
        if a == ACT_RELU2 and (f % 128) == 0:
            nd_out_128 = _cdiv(dout, 128)
            nd_out_64 = _cdiv(dout, 64)
            w1_desc = TensorDescriptor.from_tensor(w1_c.view(e_tot * hdim, din), [128, 64], _LAY_128x64_BF16)
            w2_desc = TensorDescriptor.from_tensor(w2_c.view(e_tot * dout, f), [128, 64], _LAY_128x64_BF16)
            if epi_mode == 1:
                oslot = torch.empty(s, k, dout, device=x.device, dtype=x_c.dtype) if is_known_complete else torch.zeros(s, k, dout, device=x.device, dtype=x_c.dtype)
                ck = _gluon_expert_resident_relu2_bf128_kernel[grid](
                    x_desc, w1_desc, w2_desc, w1_desc,
                    src_i32, slot_i32, gate_f, offs, te, ts, ntiles, act_flat,
                    oslot, offs, oslot,
                    s, din, f, hdim, dout, k, n_per_g, m_per_g,
                    oslot.stride(1), oslot.stride(0), oslot.stride(1),
                    ND_IN=nd_in, ND_OUT_128=nd_out_128, ND_OUT_64=nd_out_64,
                    USE_ACTIVE_MAP=use_active, EPI_MODE=1, num_warps=4,
                )
                _record_compiled(("gluon_resident_bf128_slot", nd_in, nd_out_128, use_active), ck)
                return gluon_combine_slot(oslot, gate_f, x_c.dtype)
            o_row = torch.zeros(r, dout, device=x.device, dtype=x_c.dtype) if use_active else x_c.new_empty(r, dout)
            o_desc = TensorDescriptor.from_tensor(o_row, [128, 64], _LAY_128x64_BF16)
            ck = _gluon_expert_resident_relu2_bf128_kernel[grid](
                x_desc, w1_desc, w2_desc, o_desc,
                src_i32, slot_i32, gate_f, offs, te, ts, ntiles, act_flat,
                o_row, offs, o_row,
                s, din, f, hdim, dout, k, n_per_g, m_per_g,
                o_row.stride(0), 0, 0,
                ND_IN=nd_in, ND_OUT_128=nd_out_128, ND_OUT_64=nd_out_64,
                USE_ACTIVE_MAP=use_active, EPI_MODE=0, num_warps=4,
            )
            _record_compiled(("gluon_resident_bf128_tma", nd_in, nd_out_128, use_active), ck)
            return gluon_combine(o_row, inv, gate_f, s, k, x_c.dtype, offs=offs)

        # SwiGLU / general BF=64 Expert-Resident Gluon path (T128 192x192)
        nd_out = _cdiv(dout, 64)
        w1_desc = TensorDescriptor.from_tensor(w1_c.view(e_tot * hdim, din), [64, 64], _LAY_64x64_BF16)
        w2_desc = TensorDescriptor.from_tensor(w2_c.view(e_tot * dout, f), [64, 64], _LAY_64x64_BF16)
        if epi_mode == 1:
            oslot = torch.empty(s, k, dout, device=x.device, dtype=x_c.dtype) if is_known_complete else torch.zeros(s, k, dout, device=x.device, dtype=x_c.dtype)
            ck = _gluon_expert_resident_infer_kernel[grid](
                x_desc, w1_desc, w2_desc, x_desc,
                src_i32, slot_i32, gate_f, offs, te, ts, ntiles, act_flat,
                oslot, offs, oslot,
                s, din, f, hdim, dout, k, n_per_g, m_per_g,
                oslot.stride(1), oslot.stride(0), oslot.stride(1),
                ND_IN=nd_in, ND_OUT=nd_out, ACT=a, USE_ACTIVE_MAP=use_active, EPI_MODE=1, num_warps=4, maxnreg=252,
            )
            _record_compiled(("gluon_resident_bf64_slot", nd_in, nd_out, a, use_active), ck)
            return gluon_combine_slot(oslot, gate_f, x_c.dtype)
        o_row = torch.zeros(r, dout, device=x.device, dtype=x_c.dtype) if use_active else x_c.new_empty(r, dout)
        o_desc = TensorDescriptor.from_tensor(o_row, [128, 64], _LAY_128x64_BF16)
        ck = _gluon_expert_resident_infer_kernel[grid](
            x_desc, w1_desc, w2_desc, o_desc,
            src_i32, slot_i32, gate_f, offs, te, ts, ntiles, act_flat,
            o_row, offs, o_row,
            s, din, f, hdim, dout, k, n_per_g, m_per_g,
            o_row.stride(0), 0, 0,
            ND_IN=nd_in, ND_OUT=nd_out, ACT=a, USE_ACTIVE_MAP=use_active, EPI_MODE=0, num_warps=4,
        )
        _record_compiled(("gluon_resident_bf64_tma", nd_in, nd_out, a, use_active), ck)
        return gluon_combine(o_row, inv, gate_f, s, k, x_c.dtype, offs=offs)

    if use_active:
        g_cnt = e_active // m_per_g
        g_offs = (torch.arange(g_cnt, device=x.device, dtype=torch.int64) * n_per_g).unsqueeze(1)
        lut_2d = act_flat.view(g_cnt, m_per_g).long()
        valid_lut = (lut_2d >= 0) & (lut_2d < n_per_g)
        flat_ids = (lut_2d.clamp(0, max(n_per_g - 1, 0)) + g_offs).reshape(-1)
        vm3 = valid_lut.reshape(-1, 1, 1)
        w1_use = torch.where(vm3, w1_c.index_select(0, flat_ids), torch.zeros((), device=x.device, dtype=w1_c.dtype))
        w2_use = torch.where(vm3, w2_c.index_select(0, flat_ids), torch.zeros((), device=x.device, dtype=w2_c.dtype))
    else:
        w1_use, w2_use = w1_c, w2_c
    tm = gluon_build_tile_map(offs, r, 128)
    _, a_act = gluon_gather_fc1_act(x_c, src_i32, w1_use, offs, save_h=False, tile_map=tm, act=a)
    return gluon_fc2_combine_fwd(a_act, w2_use, offs, src_i32, slot_i32, inv, gate_f, s, k, tile_map=tm)


# =============================================================================
# 7. Exact FP32 / FP64 Reference Fallbacks (Gradcheck & Non-Aligned Shapes)
# =============================================================================

def _fallback_grouped_rows(a: torch.Tensor, b_ekn: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    r, n = a.shape[0], b_ekn.shape[2]
    out = a.new_zeros(r, n)
    starts = [0] + offs.tolist()
    for e in range(b_ekn.shape[0]):
        s0, s1 = starts[e], starts[e + 1]
        if s1 > s0:
            out[s0:s1] = a[s0:s1] @ b_ekn[e]
    return out


def _fallback_fc1_act(x, src, w1, offs, save_h, act):
    # Only rows < offs[-1] are routed; the tail of a partial pre-sorted route may hold -1 sentinels.
    r_tot = src.numel()
    r_valid = min(int(offs[-1].item()), r_tot) if offs.numel() > 0 else 0
    src_v = src[:r_valid].long()
    xs = x.new_zeros(r_tot, x.shape[1])
    if r_valid > 0:
        ok = (src_v >= 0) & (src_v < x.shape[0])
        xs[:r_valid] = torch.where(
            ok.unsqueeze(1), x.index_select(0, src_v.clamp(0, max(x.shape[0] - 1, 0))),
            torch.zeros((), device=x.device, dtype=x.dtype),
        )
    h = _fallback_grouped_rows(xs, w1.transpose(1, 2), offs)
    if act == ACT_SWIGLU:
        f = h.shape[1] // 2
        hf = h.to(torch.float64 if h.dtype == torch.float64 else torch.float32)
        g_h, u_h = hf[:, :f], hf[:, f:]
        silu_g = F.silu(g_h)
        a = torch.where((silu_g == 0.0) | (u_h == 0.0), torch.zeros_like(silu_g), silu_g * u_h).to(x.dtype)
    else:
        hf = h.to(torch.float64 if h.dtype == torch.float64 else torch.float32)
        rl = torch.where(hf <= 0.0, torch.zeros_like(hf), hf)
        a = (rl * rl).to(x.dtype)
    return (h if save_h else None), a


def _fallback_dau_act_bwd(dy, src, w2, offs, h, gate_r, act):
    r_tot = h.shape[0]
    r_valid = int(offs[-1].item()) if offs.numel() > 0 else 0
    fdt = torch.float64 if h.dtype == torch.float64 else torch.float32
    f = h.shape[1] // 2 if act == ACT_SWIGLU else h.shape[1]
    dh = torch.zeros_like(h)
    aw = h.new_zeros(r_tot, f)
    dgate_r = torch.zeros(r_tot, device=h.device, dtype=fdt)
    if r_valid <= 0:
        return dh, aw, dgate_r
    dog = dy.index_select(0, src[:r_valid].long())
    dau = _fallback_grouped_rows(dog, w2, offs)
    hf = h[:r_valid].to(fdt)
    dauf = dau.to(fdt)
    gr = gate_r[:r_valid].to(fdt)
    if act == ACT_SWIGLU:
        g, u = hf[:, :f], hf[:, f:]
        s = torch.sigmoid(g)
        silu = g * s
        a = torch.where((silu == 0.0) | (u == 0.0), torch.zeros_like(silu), silu * u)
        a_r = a.to(h.dtype).to(fdt) if h.dtype == torch.bfloat16 else a
        dgate_r[:r_valid] = torch.where((a_r != 0.0) & (dauf != 0.0), dauf * a_r, torch.zeros_like(dauf)).sum(dim=1)
        da = torch.where(gr.unsqueeze(1) == 0.0, torch.zeros_like(dauf), dauf * gr.unsqueeze(1))
        dg = torch.where((da == 0.0) | (u == 0.0), torch.zeros_like(dauf), da * (u * (s * (1.0 + g * (1.0 - s)))))
        du = torch.where((da == 0.0) | (silu == 0.0), torch.zeros_like(dauf), da * silu)
        dh[:r_valid] = torch.cat([dg, du], dim=1).to(h.dtype)
        aw[:r_valid] = torch.where(gr.unsqueeze(1) == 0.0, torch.zeros_like(a_r), a_r * gr.unsqueeze(1)).to(h.dtype)
    else:
        rl = torch.where(hf <= 0.0, torch.zeros_like(hf), hf)
        a = rl * rl
        a_r = a.to(h.dtype).to(fdt) if h.dtype == torch.bfloat16 else a
        dgate_r[:r_valid] = torch.where((a_r != 0.0) & (dauf != 0.0), dauf * a_r, torch.zeros_like(dauf)).sum(dim=1)
        da = torch.where(gr.unsqueeze(1) == 0.0, torch.zeros_like(dauf), dauf * gr.unsqueeze(1))
        dh[:r_valid] = torch.where((hf <= 0.0) | (da == 0.0), torch.zeros_like(hf), da * (2.0 * rl)).to(h.dtype)
        aw[:r_valid] = torch.where(gr.unsqueeze(1) == 0.0, torch.zeros_like(a_r), a_r * gr.unsqueeze(1)).to(h.dtype)
    return dh, aw, dgate_r


def _fallback_wgrad(a, b, offs, e, src_a, src_b, out_dtype):
    if src_a is not None:
        va = (src_a >= 0) & (src_a < a.shape[0])
        aa = torch.where(va.unsqueeze(1), a.index_select(0, src_a.clamp(0, max(a.shape[0] - 1, 0)).long()), torch.zeros((), device=a.device, dtype=a.dtype))
    else:
        aa = a
    if src_b is not None:
        vb = (src_b >= 0) & (src_b < b.shape[0])
        bb = torch.where(vb.unsqueeze(1), b.index_select(0, src_b.clamp(0, max(b.shape[0] - 1, 0)).long()), torch.zeros((), device=b.device, dtype=b.dtype))
    else:
        bb = b
    out = b.new_zeros(e, aa.shape[1], bb.shape[1], dtype=out_dtype)
    acc_f32 = (out_dtype == torch.float32) and (aa.dtype in (torch.bfloat16, torch.float16) or bb.dtype in (torch.bfloat16, torch.float16))
    starts = [0] + offs.tolist()
    for ex in range(e):
        s0, s1 = starts[ex], starts[ex + 1]
        if s1 > s0:
            if acc_f32:
                out[ex] = (aa[s0:s1].float().t() @ bb[s0:s1].float()).to(out_dtype)
            else:
                out[ex] = (aa[s0:s1].t() @ bb[s0:s1]).to(out_dtype)
    return out
