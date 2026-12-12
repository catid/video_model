"""Blackwell (`sm_103`) Custom Triton 3.9 `AttnRes` Kernel Suite (`arXiv:2603.15031`).

Provides the exact, zero-spill, `0.0`-deterministic `AttnResSession` runtime and pure-functional
`second_opt::attnres_*` `torch.library.custom_op` suite powering `Block AttnRes (N=4, S=4)`,
`Block AttnRes (N=8, S=2)`, `Full AttnRes (N=16, S_sched=2)`, and fused `Dual-Tap` readout
(`taps = [rms_norm(h_tap0), norm_f(h_tap1)]`) on `8x NVIDIA B300` (`sm_103`).

Key mathematical & systems invariants (Gate-A FP64-verified to `<= 7.11e-15`):
  1. **Exact Key-RMSNorm Backward (`r^2 / D`, NEVER `r^3 / D`):**
     Since `s_{q,k} = r_k * (w_q · b_k)` already carries one factor of `r_k`,
     `ds_{q,k} / db_k = r_k * w_q - (r_k^2 / D) * s_{q,k} * b_k`.
  2. **Saturation-Safe Two-Phase Online-Softmax Merge:**
     Saves BOTH `alpha_p = sigmoid(Delta)` and `one_m_a = sigmoid(-Delta)` in FP32 so `Delta = +20`
     never wipes out the history gradient (`1 - sigmoid(+20) == 0.0` in FP32, `sigmoid(-20) = 2.06e-9`).
  3. **Exact Phase-2 -> Phase-1 Coupling & FP32 Softmax Centering:**
     Propagates `dL^(1) = -ds_p`, includes outer consumer `rstd_h` in fused Pre-RMSNorm backward,
     and accumulates `D_q^(1) = sum_k alpha_{q,k} * (dh_q^(1) · b_k)` strictly in FP32.
  4. **Zero-RMW Eager `AttnResTape` + Fullgraph Compiled Fallback:**
     - Eager / CUDA-Graph trunk threads a `[1]` `chain_tok` topological spine over `AttnResTape`
       (detaching `b_k` inside `gather` so `commit_k.backward` executes ONE fused single-pass
       source-gather backward per source `k`, eliminating `55` `[M, D]` `InputBuffer::add` RMWs;
       pops `tape.p1_grads[k]` on exit for `retain_graph=True` & `gradcheck` safety!).
     - Under `torch.compiler.is_compiling()`, dispatches seamlessly to pure-functional
       `second_opt::attnres_*` `custom_op`s (`mutates_args=()`, non-aliasing `register_fake`,
       `register_autograd`, public `Library("second_opt", "IMPL")` `AutocastCUDA` preserving FP64).
  5. **Direct Wave-6 Stage-2 NVFP4 + Gluon MLP Fusion (`phase2_merge_mlp`):**
     Kernel 3 (`OUT_MODE=2`) writes L2-hot `x_sum_buf` (`[regs, h]`), `rstd_buf`, and exact zero-pass
     `s_global_row/col` directly into `nvfp4_mlp._rmsnorm_nvfp4_single_load_128x128_kernel` ->
     Gluon `W1+ReLU^2` -> `W2`, with fused Kernel 4 backward and automatic MXFP8 / BF16 / CPU fallback.
  6. **Hardware Discipline:** `n_spills == 0`, `SMEM <= 48 KiB`, `0.0` bitwise determinism (zero
     global atomics via 2-stage deterministic reductions), device-keyed CG/compile/hook-guarded
     C-level `_fast_triton_launch`, zero H2D copies during steady-state or CUDA-Graph capture.
"""

from __future__ import annotations

import math
import os
from typing import Any, Sequence

import torch
import torch.nn as nn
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
    from second_opt.vos import nvfp4_mlp as _NV4
except Exception:  # pragma: no cover
    _NV4 = None  # type: ignore[assignment]


MAX_ATTNRES_SOURCES: int = 18
MAX_ATTNRES_BATCH_Q: int = 4
SUPPORTS_STRIDED_SPATIAL_VIEW: bool = True
_ENABLE_FAST_TRITON_LAUNCH: bool = os.environ.get("SECOND_OPT_ATTNRES_FAST_LAUNCH", "1") != "0"

# Device-keyed C-level launcher cache & kernel metadata registry (for spill/SMEM audits)
_TRITON_CK_CACHE: dict[Any, tuple[Any, Any, Any]] = {}
_COMPILED_KERNELS_META: dict[str, Any] = {}
# Device-keyed cached int64 query-index tensors (zero H2D syncs during steady-state / CG capture!)
_Q_IDX_TENSOR_CACHE: dict[tuple[str, int | None, tuple[int, ...]], torch.Tensor] = {}


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _int_spec_tag(v: int) -> int:
    """Exact match to Triton 3.9 `native_specialize_impl`: `1` -> constexpr, `% 16 == 0` -> `'D'`, else `''`."""
    return 1 if v == 1 else (2 if (v % 16 == 0) else 0)


def _ptr_align_mask(*tensors: torch.Tensor) -> int:
    """Bitmask of 16-byte pointer alignments matching Triton 3.9 tensor divisibility specialization."""
    mask = 0
    for i, t in enumerate(tensors):
        if (t.data_ptr() & 15) == 0:
            mask |= 1 << i
    return mask


def _has_triton_hooks() -> bool:
    if not _HAS_TRITON:
        return False
    rt = getattr(triton, "knobs", None)
    rt = getattr(rt, "runtime", None) if rt is not None else None
    if rt is None:
        return False
    eh = getattr(rt, "launch_enter_hook", None)
    if eh is not None and bool(getattr(eh, "calls", True)):
        return True
    xh = getattr(rt, "launch_exit_hook", None)
    if xh is not None and bool(getattr(xh, "calls", True)):
        return True
    return False


def _is_stream_capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _fast_triton_launch(
    jit_fn: Any,
    cache_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
) -> None:
    """Device-keyed zero-binder Triton C-launcher bypassed on compile, CG capture, or active hooks."""
    can_fast = (
        _ENABLE_FAST_TRITON_LAUNCH
        and (not torch.compiler.is_compiling())
        and (not _is_stream_capturing())
        and (not _has_triton_hooks())
    )
    if can_fast:
        entry = _TRITON_CK_CACHE.get(cache_key)
        if entry is not None:
            run_fn, fn_handle, packed_meta = entry
            g0 = grid[0]
            g1 = grid[1] if len(grid) > 1 else 1
            g2 = grid[2] if len(grid) > 2 else 1
            run_fn(
                g0,
                g1,
                g2,
                torch.cuda.current_stream(device).cuda_stream,
                fn_handle,
                packed_meta,
                None,
                None,
                None,
                *runtime_args,
            )
            return
        ck = jit_fn[grid](*runtime_args, **constexpr_kwargs)
        if (
            ck is not None
            and hasattr(ck, "run")
            and hasattr(ck, "function")
            and hasattr(ck, "packed_metadata")
        ):
            _TRITON_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata)
            _COMPILED_KERNELS_META[repr(cache_key)] = ck
        return
    ck = jit_fn[grid](*runtime_args, **constexpr_kwargs)
    if ck is not None and (not _is_stream_capturing()) and (not torch.compiler.is_compiling()):
        _COMPILED_KERNELS_META[repr(cache_key)] = ck


def get_compiled_triton_kernels() -> dict[str, Any]:
    """Return dict mapping cache-key repr -> compiled Triton `CompiledKernel` for spill/SMEM audits."""
    return dict(_COMPILED_KERNELS_META)


def clear_triton_kernel_cache() -> None:
    """Clear C-launcher handle cache and kernel audit registry."""
    _TRITON_CK_CACHE.clear()
    _COMPILED_KERNELS_META.clear()


def _get_cached_q_idx_tensor(device: torch.device, q_indices: tuple[int, ...]) -> torch.Tensor:
    key = (device.type, device.index, q_indices)
    t = _Q_IDX_TENSOR_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            t = torch.tensor(q_indices, device=device, dtype=torch.int64)
        _Q_IDX_TENSOR_CACHE[key] = t
    return t


def _is_contiguous_range(indices: tuple[int, ...]) -> bool:
    if not indices:
        return True
    start = indices[0]
    for i, val in enumerate(indices):
        if val != start + i:
            return False
    return True


def _select_queries_rows(queries: torch.Tensor, q_indices: tuple[int, ...]) -> torch.Tensor:
    """Select `[len(q_indices), D]` rows from `queries` with zero H2D copies."""
    if not q_indices:
        return queries.narrow(0, 0, 0)
    if _is_contiguous_range(q_indices):
        return queries.narrow(0, q_indices[0], len(q_indices))
    idx_t = _get_cached_q_idx_tensor(queries.device, q_indices)
    return queries.index_select(0, idx_t)


def _can_use_triton_tensor(x: torch.Tensor, flag: bool | None = None) -> bool:
    if flag is False:
        return False
    if not _HAS_TRITON:
        return False
    if not x.is_cuda:
        return False
    # Never run BF16/FP32 Triton kernels on FP64 tensors (preserves exact FP64 gradcheck!)
    if x.dtype == torch.float64:
        return False
    return x.dtype in (torch.bfloat16, torch.float16, torch.float32)


def _acc_dtype_for(x: torch.Tensor) -> torch.dtype:
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def _extract_spatial_layout(
    x: torch.Tensor,
    *,
    reg_prefix: int = 0,
    target_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, int, int, int, int]:
    """Normalize spatial input `[M, D]`, `[B, L, D]`, or strided `[B, L, D]` (`stride=((R+L)*D, D, 1)`) ZERO-COPY.

    Returns `(t_eff, M, D, L_str, gap_rows)` where:
      - If `gap_rows == 0`, `t_eff` is contiguous 2D `[M, D]`.
      - If `gap_rows > 0`, `t_eff` is a zero-copy 3D `[B, L_str, D]` strided view whose row `m` lives at
        physical row `m + (m // L_str) * gap_rows` (stride `(L_str + gap_rows) * D` along dim 0, `D` along dim 1, `1` along dim 2).
    """
    t = x[:, int(reg_prefix) :, :] if int(reg_prefix) > 0 else x
    if target_dtype is not None and t.dtype != target_dtype:
        t = t.to(dtype=target_dtype)
    D = int(t.shape[-1])
    if t.ndim == 2:
        tc = t if t.is_contiguous() else t.contiguous()
        return tc, int(tc.shape[0]), D, int(tc.shape[0]), 0
    if t.ndim == 3:
        B_x, L_x, _ = int(t.shape[0]), int(t.shape[1]), D
        M_x = B_x * L_x
        s0, s1, s2 = int(t.stride(0)), int(t.stride(1)), int(t.stride(2))
        if s2 == 1 and (L_x <= 1 or s1 == D):
            if B_x <= 1 or s0 == L_x * D:
                return t.reshape(M_x, D), M_x, D, M_x, 0
            if D > 0 and s0 > L_x * D and (s0 % D == 0):
                gap_rows = (s0 // D) - L_x
                if gap_rows > 0:
                    return t, M_x, D, L_x, gap_rows
        tc = t.contiguous().view(M_x, D)
        return tc, M_x, D, M_x, 0
    tc = t.reshape(-1, D)
    if not tc.is_contiguous():
        tc = tc.contiguous()
    return tc, int(tc.shape[0]), D, int(tc.shape[0]), 0


def _spatial_to_2d(x: torch.Tensor) -> torch.Tensor:
    """Convert 2D `[M, D]` or 3D `[B, L, D]` (possibly strided) to 2D `[M, D]` for pure-PyTorch ref paths."""
    if x.ndim == 2:
        return x
    return x.reshape(-1, int(x.shape[-1]))


def _spatial_md(x: torch.Tensor) -> tuple[int, int]:
    D = int(x.shape[-1])
    return int(x.numel() // max(D, 1)), D


# =============================================================================
# 1. Pure-PyTorch Exact FP32/FP64 Reference Functions (CPU + Gradcheck Oracle)
# =============================================================================


def attnres_depth_attn_ref(
    sources: Sequence[torch.Tensor],
    w_q: torch.Tensor,
    *,
    eps: float = 1e-6,
    inv_rms_list: Sequence[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Exact single-query reference AttnRes aggregation matching `arXiv:2603.15031` Eqs. (18)-(29)."""
    out_dtype = sources[0].dtype
    acc_dt = _acc_dtype_for(sources[0])
    V = torch.stack([_spatial_to_2d(s).to(dtype=acc_dt) for s in sources], dim=0)  # [K, M, D]
    if inv_rms_list is not None:
        r = torch.stack([ir.to(dtype=acc_dt) for ir in inv_rms_list], dim=0)  # [K, M]
    else:
        r = torch.rsqrt(V.square().mean(dim=-1) + eps)
    w = w_q.to(dtype=acc_dt)
    logits = torch.einsum("d,kmd->km", w, V) * r
    alpha = torch.softmax(logits, dim=0)
    return torch.einsum("km,kmd->md", alpha, V).to(dtype=out_dtype)


def attnres_commit_ref(
    a: torch.Tensor,
    c: torch.Tensor | None,
    w_rem: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch reference for Op 1 (`commit`): `b = a + c`, `r = inv_rms(b)`, `S = r * (W_rem @ b^T)`."""
    a_2d = _spatial_to_2d(a)
    acc_dt = _acc_dtype_for(a_2d)
    a_acc = a_2d.to(dtype=acc_dt)
    if c is not None:
        b_acc = a_acc + _spatial_to_2d(c).to(dtype=acc_dt)
        b_out = b_acc.to(dtype=a_2d.dtype)
        # Re-read quantized `b_out` when computing key stats so forward/backward match stored `b` exactly.
        b_key = b_out.to(dtype=acc_dt)
    else:
        b_out = a_2d
        b_key = a_acc
    r = torch.rsqrt(b_key.square().mean(dim=-1) + eps)  # [M]
    if w_rem.shape[0] == 0:
        S = b_key.new_empty((0, b_key.shape[0]))
    else:
        w_acc = w_rem.to(dtype=acc_dt)
        S = torch.matmul(w_acc, b_key.t()) * r.unsqueeze(0)  # [Q_rem, M]
    return b_out, r, S


def attnres_gather_ref(
    sources: Sequence[torch.Tensor],
    S_blk: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch reference for Op 2 (`gather`): returns `(h_out [S,M,D], L_out [S,M], alpha [S,K,M])`."""
    out_dtype = sources[0].dtype
    acc_dt = _acc_dtype_for(sources[0])
    S_acc = S_blk.to(dtype=acc_dt)  # [S, K, M]
    # [GB-P2-11] Exact `exp(S - max) / sum_exp` prevents sum(alpha)=2 on large equal finite logits (e.g. 2**24).
    m_max = S_acc.max(dim=1, keepdim=True).values
    e_shift = torch.exp(S_acc - m_max)
    se = e_shift.sum(dim=1, keepdim=True)
    L_out = (m_max + torch.log(se)).squeeze(1)  # [S, M]
    alpha = e_shift / se  # [S, K, M]
    V = torch.stack([_spatial_to_2d(s).to(dtype=acc_dt) for s in sources], dim=0)  # [K, M, D]
    h_out = torch.einsum("skm,kmd->smd", alpha, V).to(dtype=out_dtype)
    return h_out, L_out, alpha


def _rms_norm_exact_ref(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    acc_dt = _acc_dtype_for(x)
    x_acc = x.to(dtype=acc_dt)
    rstd = torch.rsqrt(x_acc.square().mean(dim=-1, keepdim=True) + eps)
    y = x_acc * rstd
    if weight is not None:
        y = y * weight.to(dtype=acc_dt)
    return y.to(dtype=x.dtype)


def attnres_merge_norm_ref(
    h_p1: torch.Tensor,
    L_p1: torch.Tensor,
    p: torch.Tensor,
    w_q: torch.Tensor,
    norm_weight: torch.Tensor | None = None,
    regs: torch.Tensor | None = None,
    *,
    eps_ar: float = 1e-6,
    norm_eps: float = 1e-6,
    B: int = 1,
    L_tok: int = 0,
) -> torch.Tensor:
    """Exact pure-PyTorch reference for Op 3 (`merge_norm`) with saturation-safe `sigmoid(-Delta)`."""
    out_dtype = h_p1.dtype
    acc_dt = _acc_dtype_for(h_p1)
    h1_acc = _spatial_to_2d(h_p1).to(dtype=acc_dt)
    # [GB-P0-1 / GB-P2-3] Match forward quantization boundary on `p` and pre-RMSNorm `h_spatial`
    p_acc = _spatial_to_2d(p).to(dtype=out_dtype).to(dtype=acc_dt)
    L1_acc = L_p1.to(dtype=acc_dt)
    w_acc = w_q.to(dtype=acc_dt)
    r_p = torch.rsqrt(p_acc.square().mean(dim=-1) + eps_ar)
    s_p = r_p * torch.sum(p_acc * w_acc.unsqueeze(0), dim=-1)
    delta = s_p - L1_acc
    alpha_p = torch.sigmoid(delta)
    one_m_a = torch.sigmoid(-delta)
    h_acc = one_m_a.unsqueeze(-1) * h1_acc + alpha_p.unsqueeze(-1) * p_acc
    h_spatial = h_acc.to(dtype=out_dtype)

    if regs is not None:
        b_eff = int(regs.shape[0])
        l_eff = int(h_spatial.shape[0] // b_eff) if L_tok <= 0 else int(L_tok)
        combined = torch.cat([regs.to(dtype=out_dtype), h_spatial.view(b_eff, l_eff, -1)], dim=1)
        if norm_weight is not None:
            return _rms_norm_exact_ref(combined, norm_weight, norm_eps)
        return combined

    if norm_weight is not None:
        return _rms_norm_exact_ref(h_spatial, norm_weight, norm_eps)
    return h_spatial


# =============================================================================
# 2. Blackwell (`sm_103`) Triton 3.9 Kernels (0 Spills, SMEM <= 48 KiB, 0 Atomics)
# =============================================================================

if _HAS_TRITON:

    # -------------------------------------------------------------------------
    # Kernel 1: `_attnres_commit_source_kernel`
    # Fuses optional `b = a + c` (zero-copy skip write when `WRITE_B_OUT=False`),
    # supports native strided `[B, L, D]` views (`A_STRIDED`/`C_STRIDED`), computes
    # FP32 `r_k[m]` & inline future logits `S[q, m]` when `Q_rem <= 4`.
    # -------------------------------------------------------------------------
    @triton.jit
    def _attnres_commit_source_kernel(
        a_ptr,          # [M, D] or strided [B, L_a, D] (gap R_a)
        c_ptr,          # [M, D] or strided [B, L_c, D] (unused if not HAS_ADD)
        w_rem_ptr,      # [Q_rem, D] fp32 contiguous
        b_out_ptr,      # [M, D] output (unused if not WRITE_B_OUT)
        r_out_ptr,      # [M] fp32
        s_out_ptr,      # [Q_rem, M] fp32 (unused if not HAS_LOGITS)
        M,
        Q_rem,
        L_a, R_a,
        L_c, R_c,
        eps_ar: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_ADD: tl.constexpr,
        HAS_LOGITS: tl.constexpr,
        WRITE_B_OUT: tl.constexpr,
        A_STRIDED: tl.constexpr,
        C_STRIDED: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        D64 = tl.full((), D, tl.int64)
        m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        m_mask = m_offs < M64
        d_mask = d_offs < D64
        mask = m_mask[:, None] & d_mask[None, :]
        out_offs = m_offs[:, None] * D64 + d_offs[None, :]

        if A_STRIDED:
            La64 = tl.full((), L_a, tl.int64)
            Ra64 = tl.full((), R_a, tl.int64)
            a_row = m_offs + (m_offs // La64) * Ra64
            a_offs = a_row[:, None] * D64 + d_offs[None, :]
        else:
            a_offs = out_offs

        bv = tl.load(a_ptr + a_offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_ADD:
            if C_STRIDED:
                Lc64 = tl.full((), L_c, tl.int64)
                Rc64 = tl.full((), R_c, tl.int64)
                c_row = m_offs + (m_offs // Lc64) * Rc64
                c_offs = c_row[:, None] * D64 + d_offs[None, :]
            else:
                c_offs = out_offs
            cv = tl.load(c_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)
            bv = bv + cv
            bv_cast = bv.to(b_out_ptr.dtype.element_ty)
            if WRITE_B_OUT:
                tl.store(b_out_ptr + out_offs, bv_cast, mask=mask)
            bv = bv_cast.to(tl.float32)
        else:
            if WRITE_B_OUT:
                bv_cast = bv.to(b_out_ptr.dtype.element_ty)
                tl.store(b_out_ptr + out_offs, bv_cast, mask=mask)
                bv = bv_cast.to(tl.float32)

        sum_sq = tl.sum(bv * bv, axis=1)
        r = tl.where(m_mask, tl.math.rsqrt(sum_sq * (1.0 / D) + eps_ar), 0.0)
        tl.store(r_out_ptr + m_offs, r, mask=m_mask)

        if HAS_LOGITS:
            for qi in range(Q_rem):
                wq = tl.load(w_rem_ptr + tl.full((), qi, tl.int64) * D64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                dot = tl.sum(bv * wq[None, :], axis=1)
                tl.store(s_out_ptr + tl.full((), qi, tl.int64) * M64 + m_offs, dot * r, mask=m_mask)

    # -------------------------------------------------------------------------
    # Kernel 1b: `_attnres_commit_logits_kernel`
    # Fast Blackwell 1x `tf32` TC projection (10-bit > 7-bit BF16; `tf32x3` for FP32)
    # with native strided `[B, L_b, D]` support!
    # -------------------------------------------------------------------------
    @triton.jit
    def _attnres_commit_logits_kernel(
        b_ptr,          # [M, D] or strided [B, L_b, D]
        r_ptr,          # [M] fp32
        w_rem_ptr,      # [Q_rem, D] fp32
        s_out_ptr,      # [Q_rem, M] fp32
        M, D, Q_rem, L_b, R_b,
        BLOCK_M: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_D: tl.constexpr,
        B_STRIDED: tl.constexpr,
        USE_TF32: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_q = tl.program_id(1).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        D64 = tl.full((), D, tl.int64)
        Q64 = tl.full((), Q_rem, tl.int64)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        q_offs = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        m_mask = m_offs < M64
        q_mask = q_offs < Q64

        if B_STRIDED:
            Lb64 = tl.full((), L_b, tl.int64)
            Rb64 = tl.full((), R_b, tl.int64)
            b_rows = m_offs + (m_offs // Lb64) * Rb64
        else:
            b_rows = m_offs

        acc = tl.zeros((BLOCK_Q, BLOCK_M), tl.float32)
        d0 = 0
        while d0 < D:
            d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
            d_mask = d_offs < D64
            w_tile = tl.load(
                w_rem_ptr + q_offs[:, None] * D64 + d_offs[None, :],
                mask=q_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            b_tile = tl.load(
                b_ptr + b_rows[None, :] * D64 + d_offs[:, None],
                mask=d_mask[:, None] & m_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            if USE_TF32:
                acc = tl.dot(w_tile, b_tile, acc=acc, input_precision="tf32")
            else:
                acc = tl.dot(w_tile, b_tile, acc=acc, input_precision="tf32x3")
            d0 += BLOCK_D

        rv = tl.load(r_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
        s_tile = acc * rv[None, :]
        tl.store(
            s_out_ptr + q_offs[:, None] * M64 + m_offs[None, :],
            s_tile,
            mask=q_mask[:, None] & m_mask[None, :],
        )

    # -------------------------------------------------------------------------
    # Kernel 2a: `_attnres_p1_softmax_kernel`
    # Exact `[GB-P2-11]` coalesced FP32 `logsumexp` + `exp(s - max) / sum_exp`.
    # -------------------------------------------------------------------------
    @triton.jit
    def _attnres_p1_softmax_kernel(
        s_blk_ptr,      # [S, K, M] fp32
        L_out_ptr,      # [S, M] fp32
        alpha_out_ptr,  # [S, K, M] fp32
        M,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M64
        s_base = pid_s * K * M64

        m_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        for k in tl.static_range(K):
            sv = tl.load(s_blk_ptr + s_base + tl.full((), k, tl.int64) * M64 + m_offs, mask=m_mask, other=-float("inf")).to(tl.float32)
            m_max = tl.maximum(m_max, sv)

        se = tl.zeros((BLOCK_M,), tl.float32)
        for k in tl.static_range(K):
            sv = tl.load(s_blk_ptr + s_base + tl.full((), k, tl.int64) * M64 + m_offs, mask=m_mask, other=-float("inf")).to(tl.float32)
            se += tl.exp(sv - m_max)

        inv_se = 1.0 / se
        L_val = m_max + tl.log(se)
        tl.store(L_out_ptr + pid_s * M64 + m_offs, L_val, mask=m_mask)
        for k in tl.static_range(K):
            k64 = tl.full((), k, tl.int64)
            sv = tl.load(s_blk_ptr + s_base + k64 * M64 + m_offs, mask=m_mask, other=-float("inf")).to(tl.float32)
            tl.store(alpha_out_ptr + s_base + k64 * M64 + m_offs, tl.exp(sv - m_max) * inv_se, mask=m_mask)

    # -------------------------------------------------------------------------
    # Kernel 2b: `_attnres_phase1_batched_fwd_kernel`
    # Pure single-pass coalesced `V`-gather (`~5.42 TB/s`) over `K in 2..18` sources
    # with native per-source strided `[B, L, D]` support (`SRC_STRIDED_MASK`)!
    # -------------------------------------------------------------------------
    @triton.jit
    def _attnres_phase1_batched_fwd_kernel(
        alpha_ptr,      # [S, K, M] fp32 (precomputed by Kernel 2a)
        h0_out_ptr,     # [M, D] or [B, R+L_tok, D] if INTERLEAVE_FIRST_REGS
        h1_out_ptr,     # [M, D] (unused if S < 2)
        h2_out_ptr,     # [M, D] (unused if S < 3)
        h3_out_ptr,     # [M, D] (unused if S < 4)
        first_regs_ptr, # [B, R, D] (unused if not INTERLEAVE_FIRST_REGS)
        b0_ptr, b1_ptr, b2_ptr, b3_ptr, b4_ptr, b5_ptr,
        b6_ptr, b7_ptr, b8_ptr, b9_ptr, b10_ptr, b11_ptr,
        b12_ptr, b13_ptr, b14_ptr, b15_ptr, b16_ptr, b17_ptr,
        M, D, L_tok, R_prefix, num_m_tiles, L_src, R_src,
        K: tl.constexpr,
        S_Q: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        INTERLEAVE_FIRST_REGS: tl.constexpr,
        SRC_STRIDED_MASK: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        D64 = tl.full((), D, tl.int64)
        L64 = tl.full((), L_tok, tl.int64)
        R64 = tl.full((), R_prefix, tl.int64)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D64

        if INTERLEAVE_FIRST_REGS:
            if pid_m >= num_m_tiles:
                b_idx = pid_m - num_m_tiles
                for r_i in range(R_prefix):
                    r64 = tl.full((), r_i, tl.int64)
                    reg_val = tl.load(first_regs_ptr + (b_idx * R64 + r64) * D64 + d_offs, mask=d_mask, other=0.0)
                    tl.store(h0_out_ptr + (b_idx * (R64 + L64) + r64) * D64 + d_offs, reg_val, mask=d_mask)
                return

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M64
        mask = m_mask[:, None] & d_mask[None, :]
        v_offs = m_offs[:, None] * D64 + d_offs[None, :]
        if SRC_STRIDED_MASK != 0:
            Ls64 = tl.full((), L_src, tl.int64)
            Rs64 = tl.full((), R_src, tl.int64)
            v_offs_str = (m_offs + (m_offs // Ls64) * Rs64)[:, None] * D64 + d_offs[None, :]

        acc0 = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
        if S_Q >= 2:
            acc1 = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
        if S_Q >= 3:
            acc2 = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
        if S_Q >= 4:
            acc3 = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

        b_ptrs = (
            b0_ptr, b1_ptr, b2_ptr, b3_ptr, b4_ptr, b5_ptr,
            b6_ptr, b7_ptr, b8_ptr, b9_ptr, b10_ptr, b11_ptr,
            b12_ptr, b13_ptr, b14_ptr, b15_ptr, b16_ptr, b17_ptr,
        )
        for k in tl.static_range(K):
            k64 = tl.full((), k, tl.int64)
            if (SRC_STRIDED_MASK & (1 << k)) != 0:
                vk = tl.load(b_ptrs[k] + v_offs_str, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            else:
                vk = tl.load(b_ptrs[k] + v_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            a0 = tl.load(alpha_ptr + k64 * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            acc0 += a0[:, None] * vk
            if S_Q >= 2:
                a1 = tl.load(alpha_ptr + (K + k64) * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
                acc1 += a1[:, None] * vk
            if S_Q >= 3:
                a2 = tl.load(alpha_ptr + (2 * K + k64) * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
                acc2 += a2[:, None] * vk
            if S_Q >= 4:
                a3 = tl.load(alpha_ptr + (3 * K + k64) * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
                acc3 += a3[:, None] * vk

        if INTERLEAVE_FIRST_REGS:
            b_m = m_offs // L64
            l_m = m_offs - b_m * L64
            h0_row = b_m * (R64 + L64) + R64 + l_m
            tl.store(h0_out_ptr + h0_row[:, None] * D64 + d_offs[None, :], acc0.to(h0_out_ptr.dtype.element_ty), mask=mask)
        else:
            tl.store(h0_out_ptr + v_offs, acc0.to(h0_out_ptr.dtype.element_ty), mask=mask)
        if S_Q >= 2:
            tl.store(h1_out_ptr + v_offs, acc1.to(h1_out_ptr.dtype.element_ty), mask=mask)
        if S_Q >= 3:
            tl.store(h2_out_ptr + v_offs, acc2.to(h2_out_ptr.dtype.element_ty), mask=mask)
        if S_Q >= 4:
            tl.store(h3_out_ptr + v_offs, acc3.to(h3_out_ptr.dtype.element_ty), mask=mask)

    # -------------------------------------------------------------------------
    # Kernel 2c: `_attnres_readout_norm_fwd_kernel`
    # Fast L2-hot 1- or 2-tap RMSNorm over `K2b` outputs (`h0`, `h1`) — fixes
    # `[GB-P1-2]` (computes `rstd` on exact saved pre-norm `h0`/`h1`!) & Carbon Rank 7!
    # -------------------------------------------------------------------------
    @triton.jit
    def _attnres_readout_norm_fwd_kernel(
        h0_ptr,         # [M, D] (or strided [B, L_h0, D] when K==1 strided)
        y0_out_ptr,     # [M, D]
        rstd0_out_ptr,  # [M] fp32
        w0_ptr,         # [D] (used if NORM0_MODE == 2)
        h1_ptr,         # [M, D] (unused if not HAS_Q1)
        y1_out_ptr,     # [M, D] (unused if not HAS_Q1)
        rstd1_out_ptr,  # [M] fp32 (unused if not HAS_Q1)
        w1_ptr,         # [D] (used if HAS_Q1)
        M, L_h0, R_h0,
        norm_eps: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NORM0_MODE: tl.constexpr,  # 1=param-free rms_norm, 2=weighted rms_norm
        HAS_Q1: tl.constexpr,
        H0_STRIDED: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        D64 = tl.full((), D, tl.int64)
        m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        m_mask = m_offs < M64
        d_mask = d_offs < D64
        mask = m_mask[:, None] & d_mask[None, :]
        out_offs = m_offs[:, None] * D64 + d_offs[None, :]
        if H0_STRIDED:
            Lh64 = tl.full((), L_h0, tl.int64)
            Rh64 = tl.full((), R_h0, tl.int64)
            h0_offs = (m_offs + (m_offs // Lh64) * Rh64)[:, None] * D64 + d_offs[None, :]
        else:
            h0_offs = out_offs

        h0 = tl.load(h0_ptr + h0_offs, mask=mask, other=0.0).to(tl.float32)
        rstd0 = tl.where(m_mask, tl.math.rsqrt(tl.sum(h0 * h0, axis=1) * (1.0 / D) + norm_eps), 0.0)
        tl.store(rstd0_out_ptr + m_offs, rstd0, mask=m_mask)
        y0 = h0 * rstd0[:, None]
        if NORM0_MODE == 2:
            w0 = tl.load(w0_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            y0 = y0 * w0[None, :]
        tl.store(y0_out_ptr + out_offs, y0.to(y0_out_ptr.dtype.element_ty), mask=mask)

        if HAS_Q1:
            h1 = tl.load(h1_ptr + (h0_offs if H0_STRIDED else out_offs), mask=mask, other=0.0).to(tl.float32)
            rstd1 = tl.where(m_mask, tl.math.rsqrt(tl.sum(h1 * h1, axis=1) * (1.0 / D) + norm_eps), 0.0)
            tl.store(rstd1_out_ptr + m_offs, rstd1, mask=m_mask)
            w1 = tl.load(w1_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            y1 = (h1 * rstd1[:, None]) * w1[None, :]
            tl.store(y1_out_ptr + out_offs, y1.to(y1_out_ptr.dtype.element_ty), mask=mask)

    # -------------------------------------------------------------------------
    # Kernel 3: `_attnres_p2_rmsnorm_stats_kernel`
    # Phase-2 exact sigmoid online-softmax merge (saving BOTH `alpha_p` and
    # `one_m_a = sigmoid(-Delta)`!) + optional fused Pre-RMSNorm + optional
    # `[regs, h]` interleave + optional Wave-6 NVFP4 `s_global_row/col` + native
    # strided `p` (`P_STRIDED`) + zero `h_save` write when `WRITE_H_SAVE=False`!
    # -------------------------------------------------------------------------
    @triton.jit
    def _attnres_p2_rmsnorm_stats_kernel(
        h_p1_ptr,         # [M, D]
        L_p1_ptr,         # [M] fp32
        p_ptr,            # [M, D] or strided [B, L_p, D]
        w_q_ptr,          # [D] fp32
        norm_w_ptr,       # [D] (used if OUT_MODE in (1, 2))
        regs_ptr,         # [B, R, D] (used if HAS_REGS)
        out_ptr,          # [M, D] or [B*(R+L_tok), D] (y_norm for OUT_MODE=1; h/x_sum for OUT_MODE in (0,2))
        h_save_ptr,       # [M, D] unnormalized h_spatial (written only if OUT_MODE==1 and WRITE_H_SAVE)
        rstd_out_ptr,     # [M] or [B*(R+L_tok)] fp32 (written if OUT_MODE in (1, 2))
        alpha_p_out_ptr,  # [M] fp32 (written if SAVE_BWD)
        one_m_a_out_ptr,  # [M] fp32 (written if SAVE_BWD)
        r_p_out_ptr,      # [M] fp32 (written if SAVE_BWD)
        s_p_out_ptr,      # [M] fp32 (written if SAVE_BWD)
        s_glob_row_ptr,   # [1] fp32 (written if OUT_MODE == 2)
        s_glob_col_ptr,   # [1] fp32 (written if OUT_MODE == 2)
        M, L_tok, R_prefix, num_m_tiles, L_p, R_p,
        eps_ar: tl.constexpr,
        norm_eps: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        SQRT_D_OVER_MAX: tl.constexpr,
        OUT_MODE: tl.constexpr,   # 0=raw h, 1=normed y, 2=Wave-6 x_sum + rstd + s_global
        HAS_REGS: tl.constexpr,
        SAVE_BWD: tl.constexpr,
        USE_RHT: tl.constexpr,
        P_STRIDED: tl.constexpr,
        WRITE_H_SAVE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        D64 = tl.full((), D, tl.int64)
        L64 = tl.full((), L_tok, tl.int64)
        R64 = tl.full((), R_prefix, tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D64

        if OUT_MODE == 2:
            if pid == 0:
                nw0 = tl.load(norm_w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                w_amax = tl.max(tl.abs(nw0), axis=0)
                s_row = tl.maximum(w_amax * SQRT_D_OVER_MAX, 1e-12)
                s_col = tl.maximum(w_amax * ((4.0 * SQRT_D_OVER_MAX) if USE_RHT else SQRT_D_OVER_MAX), 1e-12)
                tl.store(s_glob_row_ptr, s_row)
                tl.store(s_glob_col_ptr, s_col)

        if HAS_REGS:
            if pid >= num_m_tiles:
                b_idx = pid - num_m_tiles
                if OUT_MODE == 1:
                    nw = tl.load(norm_w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                for r_i in range(R_prefix):
                    r64 = tl.full((), r_i, tl.int64)
                    rv_raw = tl.load(regs_ptr + (b_idx * R64 + r64) * D64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                    rv_cast = rv_raw.to(out_ptr.dtype.element_ty)
                    rv = rv_cast.to(tl.float32)
                    out_row = b_idx * (R64 + L64) + r64
                    if OUT_MODE == 0:
                        tl.store(out_ptr + out_row * D64 + d_offs, rv_cast, mask=d_mask)
                    elif OUT_MODE == 1:
                        rstd_r = tl.math.rsqrt(tl.sum(rv * rv, axis=0) * (1.0 / D) + norm_eps)
                        tl.store(rstd_out_ptr + out_row, rstd_r)
                        yv = (rv * rstd_r) * nw
                        tl.store(out_ptr + out_row * D64 + d_offs, yv.to(out_ptr.dtype.element_ty), mask=d_mask)
                    else:
                        tl.store(out_ptr + out_row * D64 + d_offs, rv_cast, mask=d_mask)
                        rstd_r = tl.math.rsqrt(tl.sum(rv * rv, axis=0) * (1.0 / D) + norm_eps)
                        tl.store(rstd_out_ptr + out_row, rstd_r)
                return

        m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M64
        mask = m_mask[:, None] & d_mask[None, :]
        in_offs = m_offs[:, None] * D64 + d_offs[None, :]
        if P_STRIDED:
            Lp64 = tl.full((), L_p, tl.int64)
            Rp64 = tl.full((), R_p, tl.int64)
            p_offs = (m_offs + (m_offs // Lp64) * Rp64)[:, None] * D64 + d_offs[None, :]
        else:
            p_offs = in_offs

        h1 = tl.load(h_p1_ptr + in_offs, mask=mask, other=0.0).to(tl.float32)
        pv = tl.load(p_ptr + p_offs, mask=mask, other=0.0).to(tl.float32)
        wq = tl.load(w_q_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        L1 = tl.load(L_p1_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)

        r_p = tl.where(m_mask, tl.math.rsqrt(tl.sum(pv * pv, axis=1) * (1.0 / D) + eps_ar), 0.0)
        s_p = r_p * tl.sum(pv * wq[None, :], axis=1)
        delta = s_p - L1
        alpha_p = tl.sigmoid(delta)
        one_m_a = tl.sigmoid(-delta)
        hv = one_m_a[:, None] * h1 + alpha_p[:, None] * pv

        if SAVE_BWD:
            tl.store(alpha_p_out_ptr + m_offs, alpha_p, mask=m_mask)
            tl.store(one_m_a_out_ptr + m_offs, one_m_a, mask=m_mask)
            tl.store(r_p_out_ptr + m_offs, r_p, mask=m_mask)
            tl.store(s_p_out_ptr + m_offs, s_p, mask=m_mask)

        if HAS_REGS:
            b_m = m_offs // L64
            l_m = m_offs - b_m * L64
            out_row = b_m * (R64 + L64) + R64 + l_m
            out_offs = out_row[:, None] * D64 + d_offs[None, :]
        else:
            out_row = m_offs
            out_offs = in_offs

        if OUT_MODE == 0:
            tl.store(out_ptr + out_offs, hv.to(out_ptr.dtype.element_ty), mask=mask)
        elif OUT_MODE == 1:
            hv_cast = hv.to(out_ptr.dtype.element_ty)
            if WRITE_H_SAVE and SAVE_BWD:
                tl.store(h_save_ptr + in_offs, hv_cast, mask=mask)
            hv_q = hv_cast.to(tl.float32)
            rstd_h = tl.where(m_mask, tl.math.rsqrt(tl.sum(hv_q * hv_q, axis=1) * (1.0 / D) + norm_eps), 0.0)
            tl.store(rstd_out_ptr + out_row, rstd_h, mask=m_mask)
            nw = tl.load(norm_w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            yv = (hv_q * rstd_h[:, None]) * nw[None, :]
            tl.store(out_ptr + out_offs, yv.to(out_ptr.dtype.element_ty), mask=mask)
        else:
            # OUT_MODE == 2: Wave-6 Stage-1 (`x_sum_buf`, `rstd_buf`)
            hv_cast = hv.to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + out_offs, hv_cast, mask=mask)
            hv_q = hv_cast.to(tl.float32)
            rstd_h = tl.where(m_mask, tl.math.rsqrt(tl.sum(hv_q * hv_q, axis=1) * (1.0 / D) + norm_eps), 0.0)
            tl.store(rstd_out_ptr + out_row, rstd_h, mask=m_mask)

    # -------------------------------------------------------------------------
    # Kernel 4: `_attnres_p2_rmsnorm_bwd_kernel`
    # Un-serialized (`BLOCK_M=2`, `n_ctas <= 592`, 0 spills, 0 atomics!):
    # Reconstructs exact quantized `hv` in-register when `RECONSTRUCT_H=True`
    # (`-1.07 GiB` VRAM & `-2.0 GiB` HBM!), supports strided `p` (`P_STRIDED`),
    # fuses Pre-RMSNorm bwd + Phase-2 merge bwd + prefix `regs` split.
    # -------------------------------------------------------------------------
    @triton.jit
    def _attnres_p2_rmsnorm_bwd_kernel(
        dy_ptr,           # [M, D] or [B*(R+L_tok), D] if HAS_REGS
        h_save_ptr,       # [M, D] (unused when RECONSTRUCT_H=True)
        rstd_ptr,         # [M] or [B*(R+L_tok)] fp32 (used if HAS_NORM)
        norm_w_ptr,       # [D] (used if HAS_NORM)
        regs_ptr,         # [B, R, D] (used if HAS_REGS and HAS_NORM and not H_SAVE_IS_INTERLEAVED)
        h_p1_ptr,         # [M, D]
        p_ptr,            # [M, D] or strided [B, L_p, D]
        w_q_ptr,          # [D] fp32
        alpha_p_ptr,      # [M] fp32
        one_m_a_ptr,      # [M] fp32
        r_p_ptr,          # [M] fp32
        s_p_ptr,          # [M] fp32
        dh_p1_out_ptr,    # [M, D]
        dL_p1_out_ptr,    # [M] fp32
        dp_out_ptr,       # [M, D]
        d_regs_out_ptr,   # [B, R, D] (written if HAS_REGS)
        dw_q_part_ptr,    # [N_CTAS, D] fp32
        d_nw_part_ptr,    # [N_CTAS, D] fp32 (written if HAS_NORM)
        M, B, L_tok, R_prefix, n_ctas, L_p, R_p,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_NORM: tl.constexpr,
        HAS_REGS: tl.constexpr,
        H_SAVE_IS_INTERLEAVED: tl.constexpr,
        RECONSTRUCT_H: tl.constexpr,
        P_STRIDED: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        D64 = tl.full((), D, tl.int64)
        L64 = tl.full((), L_tok, tl.int64)
        R64 = tl.full((), R_prefix, tl.int64)
        n_ctas64 = tl.full((), n_ctas, tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D64

        wq = tl.load(w_q_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        dw_q_acc = tl.zeros((BLOCK_D,), tl.float32)
        if HAS_NORM:
            nw = tl.load(norm_w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            d_nw_acc = tl.zeros((BLOCK_D,), tl.float32)

        # Handle tiny `B * R` prefix rows deterministically on CTA 0 (zero atomics!)
        if HAS_REGS:
            if pid == 0:
                for b_i in range(B):
                    b64 = tl.full((), b_i, tl.int64)
                    for r_i in range(R_prefix):
                        r64 = tl.full((), r_i, tl.int64)
                        in_row = b64 * (R64 + L64) + r64
                        dy_r = tl.load(dy_ptr + in_row * D64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        if HAS_NORM:
                            if H_SAVE_IS_INTERLEAVED:
                                rv = tl.load(h_save_ptr + in_row * D64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                            else:
                                rv = tl.load(regs_ptr + (b64 * R64 + r64) * D64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                            rstd_r = tl.load(rstd_ptr + in_row).to(tl.float32)
                            xhat_r = rv * rstd_r
                            wdy_r = nw * dy_r
                            c_r = tl.sum(wdy_r * xhat_r, axis=0) * (1.0 / D)
                            d_reg = (wdy_r - xhat_r * c_r) * rstd_r
                            d_nw_acc += dy_r * xhat_r
                            tl.store(d_regs_out_ptr + (b64 * R64 + r64) * D64 + d_offs, d_reg.to(d_regs_out_ptr.dtype.element_ty), mask=d_mask)
                        else:
                            tl.store(d_regs_out_ptr + (b64 * R64 + r64) * D64 + d_offs, dy_r.to(d_regs_out_ptr.dtype.element_ty), mask=d_mask)

        # Persistent tiled loop (`BLOCK_M` rows per iteration -> cuts CTA barriers `BLOCK_M`x!)
        total_tiles = (M64 + BLOCK_M - 1) // BLOCK_M
        tiles_per_prog = (total_tiles + n_ctas64 - 1) // n_ctas64
        t_start = pid * tiles_per_prog
        t_end = tl.minimum(t_start + tiles_per_prog, total_tiles)
        bm_arange = tl.arange(0, BLOCK_M).to(tl.int64)

        for ti in range(t_start, t_end):
            m_offs = ti * BLOCK_M + bm_arange
            m_mask = m_offs < M64
            mask = m_mask[:, None] & d_mask[None, :]
            in_offs = m_offs[:, None] * D64 + d_offs[None, :]

            if HAS_REGS:
                b_m = m_offs // L64
                l_m = m_offs - b_m * L64
                dy_row = b_m * (R64 + L64) + R64 + l_m
                dy_offs = dy_row[:, None] * D64 + d_offs[None, :]
            else:
                dy_row = m_offs
                dy_offs = in_offs

            if P_STRIDED:
                Lp64 = tl.full((), L_p, tl.int64)
                Rp64 = tl.full((), R_p, tl.int64)
                p_offs = (m_offs + (m_offs // Lp64) * Rp64)[:, None] * D64 + d_offs[None, :]
            else:
                p_offs = in_offs

            dy = tl.load(dy_ptr + dy_offs, mask=mask, other=0.0).to(tl.float32)
            h1 = tl.load(h_p1_ptr + in_offs, mask=mask, other=0.0).to(tl.float32)
            pv = tl.load(p_ptr + p_offs, mask=mask, other=0.0).to(tl.float32)
            ap = tl.load(alpha_p_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            oma = tl.load(one_m_a_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            rp = tl.load(r_p_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            sp = tl.load(s_p_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)

            if HAS_NORM:
                if RECONSTRUCT_H:
                    hv = (oma[:, None] * h1 + ap[:, None] * pv).to(h_p1_ptr.dtype.element_ty).to(tl.float32)
                else:
                    h_offs = dy_offs if H_SAVE_IS_INTERLEAVED else in_offs
                    hv = tl.load(h_save_ptr + h_offs, mask=mask, other=0.0).to(tl.float32)
                rstd_h = tl.load(rstd_ptr + dy_row, mask=m_mask, other=0.0).to(tl.float32)
                xhat = hv * rstd_h[:, None]
                wdy = nw[None, :] * dy
                c_rn = tl.sum(wdy * xhat, axis=1) * (1.0 / D)
                dh = (wdy - xhat * c_rn[:, None]) * rstd_h[:, None]
                d_nw_acc += tl.sum(tl.where(mask, dy * xhat, 0.0), axis=0)
            else:
                dh = dy

            g1 = tl.sum(dh * h1, axis=1)
            gp = tl.sum(dh * pv, axis=1)
            ds_p = ap * oma * (gp - g1)
            tl.store(dL_p1_out_ptr + m_offs, -ds_p, mask=m_mask)
            tl.store(dh_p1_out_ptr + in_offs, (oma[:, None] * dh).to(dh_p1_out_ptr.dtype.element_ty), mask=mask)

            coeff_w = rp * ds_p
            coeff_p = -(rp * rp * (1.0 / D)) * ds_p * sp
            dp = ap[:, None] * dh + coeff_w[:, None] * wq[None, :] + coeff_p[:, None] * pv
            tl.store(dp_out_ptr + in_offs, dp.to(dp_out_ptr.dtype.element_ty), mask=mask)
            dw_q_acc += tl.sum(tl.where(mask, coeff_w[:, None] * pv, 0.0), axis=0)

        tl.store(dw_q_part_ptr + pid * D64 + d_offs, dw_q_acc, mask=d_mask)
        if HAS_NORM:
            tl.store(d_nw_part_ptr + pid * D64 + d_offs, d_nw_acc, mask=d_mask)

    # -------------------------------------------------------------------------
    # Kernel 4b: `_attnres_reduce_partial_d_kernel`
    # Deterministic Stage-2 sum over `[N_CTAS, D]` -> `[D]`.
    # -------------------------------------------------------------------------
    @triton.jit
    def _attnres_reduce_partial_d_kernel(
        part0_ptr,      # [N_CTAS, D] fp32
        out0_ptr,       # [D] fp32/bf16
        part1_ptr,      # [N_CTAS, D] fp32 (unused if not HAS_SECOND)
        out1_ptr,       # [D] fp32/bf16 (unused if not HAS_SECOND)
        n_ctas,
        D,
        BLOCK_S: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_SECOND: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        D64 = tl.full((), D, tl.int64)
        ns64 = tl.full((), n_ctas, tl.int64)
        d_offs = pid * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D64
        acc0 = tl.zeros((BLOCK_D,), tl.float32)
        if HAS_SECOND:
            acc1 = tl.zeros((BLOCK_D,), tl.float32)
        s_ar = tl.arange(0, BLOCK_S).to(tl.int64)
        for s0 in range(0, n_ctas, BLOCK_S):
            s_offs = s0 + s_ar
            sm = (s_offs < ns64)[:, None] & d_mask[None, :]
            offs = s_offs[:, None] * D64 + d_offs[None, :]
            acc0 += tl.sum(tl.load(part0_ptr + offs, mask=sm, other=0.0), axis=0)
            if HAS_SECOND:
                acc1 += tl.sum(tl.load(part1_ptr + offs, mask=sm, other=0.0), axis=0)
        tl.store(out0_ptr + d_offs, acc0.to(out0_ptr.dtype.element_ty), mask=d_mask)
        if HAS_SECOND:
            tl.store(out1_ptr + d_offs, acc1.to(out1_ptr.dtype.element_ty), mask=d_mask)

    # -------------------------------------------------------------------------
    # Kernel 5a (Barrier-Free 1-Warp Fused Single-Pass): `_attnres_p1_bwd_scores_1w_kernel`
    # Astra SASS Barrier Purge: `num_warps=1`, `BLOCK_M=1`, `BLOCK_D <= 512` chunked loop ->
    # **0 `BAR.SYNC`**, **0 SMEM**, **0 register spills**, **0 `g_part` HBM (`-358 MiB`!)**,
    # **0 finalize kernel**, pure intra-warp `SHFL.SYNC.BFLY`, ALL `S_Q in 1..4` & ALL `D`!
    # -------------------------------------------------------------------------
    @triton.jit
    def _attnres_p1_bwd_scores_1w_kernel(
        alpha_ptr,      # [S, K, M] fp32
        dL_ptr,         # [S, M] fp32
        dS_out_ptr,     # [S, K, M] fp32
        dh0_ptr, dh1_ptr, dh2_ptr, dh3_ptr,  # [M, D] (dh0 may be [B*(R+L_tok), D] if DH0_HAS_REGS)
        b0_ptr, b1_ptr, b2_ptr, b3_ptr, b4_ptr, b5_ptr,
        b6_ptr, b7_ptr, b8_ptr, b9_ptr, b10_ptr, b11_ptr,
        b12_ptr, b13_ptr, b14_ptr, b15_ptr, b16_ptr, b17_ptr,
        M, D, L_tok, R_prefix, L_src, R_src,
        K: tl.constexpr,
        S_Q: tl.constexpr,
        BLOCK_D: tl.constexpr,
        DH0_HAS_REGS: tl.constexpr,
        DH_ACTIVE_MASK: tl.constexpr,
        DL_ACTIVE_MASK: tl.constexpr,
        SRC_STRIDED_MASK: tl.constexpr,
    ):
        m_idx = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        if m_idx >= M64:
            return
        D64 = tl.full((), D, tl.int64)
        row_base = m_idx * D64
        if SRC_STRIDED_MASK != 0:
            Ls64 = tl.full((), L_src, tl.int64)
            Rs64 = tl.full((), R_src, tl.int64)
            src_row_base = (m_idx + (m_idx // Ls64) * Rs64) * D64
        if DH0_HAS_REGS:
            L64 = tl.full((), L_tok, tl.int64)
            R64 = tl.full((), R_prefix, tl.int64)
            b_m = m_idx // L64
            l_m = m_idx - b_m * L64
            dh0_row_base = (b_m * (R64 + L64) + R64 + l_m) * D64

        b_ptrs = (
            b0_ptr, b1_ptr, b2_ptr, b3_ptr, b4_ptr, b5_ptr,
            b6_ptr, b7_ptr, b8_ptr, b9_ptr, b10_ptr, b11_ptr,
            b12_ptr, b13_ptr, b14_ptr, b15_ptr, b16_ptr, b17_ptr,
        )

        # 32-lane 1-warp vector accumulator: 1 VGPR per thread per query (`4 VGPRs` total for S_Q=4)!
        k_lanes = tl.arange(0, 32)
        g0_vec = tl.zeros((32,), tl.float32)
        if S_Q >= 2:
            g1_vec = tl.zeros((32,), tl.float32)
        if S_Q >= 3:
            g2_vec = tl.zeros((32,), tl.float32)
        if S_Q >= 4:
            g3_vec = tl.zeros((32,), tl.float32)

        d_arange = tl.arange(0, BLOCK_D).to(tl.int64)
        for d0 in range(0, D, BLOCK_D):
            d_offs = d0 + d_arange
            d_mask = d_offs < D64
            v_offs = row_base + d_offs
            if SRC_STRIDED_MASK != 0:
                v_offs_str = src_row_base + d_offs

            if (DH_ACTIVE_MASK & 1) != 0:
                if DH0_HAS_REGS:
                    dh0 = tl.load(dh0_ptr + dh0_row_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                else:
                    dh0 = tl.load(dh0_ptr + v_offs, mask=d_mask, other=0.0).to(tl.float32)
            if S_Q >= 2 and ((DH_ACTIVE_MASK & 2) != 0):
                dh1 = tl.load(dh1_ptr + v_offs, mask=d_mask, other=0.0).to(tl.float32)
            if S_Q >= 3 and ((DH_ACTIVE_MASK & 4) != 0):
                dh2 = tl.load(dh2_ptr + v_offs, mask=d_mask, other=0.0).to(tl.float32)
            if S_Q >= 4 and ((DH_ACTIVE_MASK & 8) != 0):
                dh3 = tl.load(dh3_ptr + v_offs, mask=d_mask, other=0.0).to(tl.float32)

            for k in tl.static_range(K):
                if (SRC_STRIDED_MASK & (1 << k)) != 0:
                    vk = tl.load(b_ptrs[k] + v_offs_str, mask=d_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                else:
                    vk = tl.load(b_ptrs[k] + v_offs, mask=d_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
                is_k = k_lanes == k
                if (DH_ACTIVE_MASK & 1) != 0:
                    g0_vec = tl.where(is_k, g0_vec + tl.sum(dh0 * vk, axis=0), g0_vec)
                if S_Q >= 2 and ((DH_ACTIVE_MASK & 2) != 0):
                    g1_vec = tl.where(is_k, g1_vec + tl.sum(dh1 * vk, axis=0), g1_vec)
                if S_Q >= 3 and ((DH_ACTIVE_MASK & 4) != 0):
                    g2_vec = tl.where(is_k, g2_vec + tl.sum(dh2 * vk, axis=0), g2_vec)
                if S_Q >= 4 and ((DH_ACTIVE_MASK & 8) != 0):
                    g3_vec = tl.where(is_k, g3_vec + tl.sum(dh3 * vk, axis=0), g3_vec)

        k_mask = k_lanes < K
        k64 = k_lanes.to(tl.int64)
        a0 = tl.load(alpha_ptr + k64 * M64 + m_idx, mask=k_mask, other=0.0).to(tl.float32)
        dL0 = tl.load(dL_ptr + m_idx).to(tl.float32) if ((DL_ACTIVE_MASK & 1) != 0) else tl.full((), 0.0, tl.float32)
        D1_0 = tl.sum(a0 * g0_vec, axis=0)
        tl.store(dS_out_ptr + k64 * M64 + m_idx, a0 * (g0_vec - D1_0 + dL0), mask=k_mask)

        if S_Q >= 2:
            a1 = tl.load(alpha_ptr + (K + k64) * M64 + m_idx, mask=k_mask, other=0.0).to(tl.float32)
            dL1 = tl.load(dL_ptr + M64 + m_idx).to(tl.float32) if ((DL_ACTIVE_MASK & 2) != 0) else tl.full((), 0.0, tl.float32)
            D1_1 = tl.sum(a1 * g1_vec, axis=0)
            tl.store(dS_out_ptr + (K + k64) * M64 + m_idx, a1 * (g1_vec - D1_1 + dL1), mask=k_mask)

        if S_Q >= 3:
            a2 = tl.load(alpha_ptr + (2 * K + k64) * M64 + m_idx, mask=k_mask, other=0.0).to(tl.float32)
            dL2 = tl.load(dL_ptr + 2 * M64 + m_idx).to(tl.float32) if ((DL_ACTIVE_MASK & 4) != 0) else tl.full((), 0.0, tl.float32)
            D1_2 = tl.sum(a2 * g2_vec, axis=0)
            tl.store(dS_out_ptr + (2 * K + k64) * M64 + m_idx, a2 * (g2_vec - D1_2 + dL2), mask=k_mask)

        if S_Q >= 4:
            a3 = tl.load(alpha_ptr + (3 * K + k64) * M64 + m_idx, mask=k_mask, other=0.0).to(tl.float32)
            dL3 = tl.load(dL_ptr + 3 * M64 + m_idx).to(tl.float32) if ((DL_ACTIVE_MASK & 8) != 0) else tl.full((), 0.0, tl.float32)
            D1_3 = tl.sum(a3 * g3_vec, axis=0)
            tl.store(dS_out_ptr + (3 * K + k64) * M64 + m_idx, a3 * (g3_vec - D1_3 + dL3), mask=k_mask)

    # -------------------------------------------------------------------------
    # Kernel 5a (Barrier-Free 1-Warp Split-D for `S_Q > 2` or `D > 2048`):
    # `_attnres_p1_bwd_dots_kernel` (`num_warps=1, BLOCK_M=1, BLOCK_D=512` -> **0 BAR.SYNC**!)
    # + `_attnres_p1_bwd_finalize_kernel`.
    # -------------------------------------------------------------------------
    @triton.jit
    def _attnres_p1_bwd_dots_kernel(
        g_part_ptr,     # [S, K, num_d_tiles, M] fp32
        dh0_ptr, dh1_ptr, dh2_ptr, dh3_ptr,  # [M, D] (dh0 may be [B*(R+L_tok), D] if DH0_HAS_REGS)
        b0_ptr, b1_ptr, b2_ptr, b3_ptr, b4_ptr, b5_ptr,
        b6_ptr, b7_ptr, b8_ptr, b9_ptr, b10_ptr, b11_ptr,
        b12_ptr, b13_ptr, b14_ptr, b15_ptr, b16_ptr, b17_ptr,
        M, D, L_tok, R_prefix, num_d_tiles, L_src, R_src,
        K: tl.constexpr,
        S_Q: tl.constexpr,
        BLOCK_D: tl.constexpr,
        DH0_HAS_REGS: tl.constexpr,
        DH_ACTIVE_MASK: tl.constexpr,
        SRC_STRIDED_MASK: tl.constexpr,
    ):
        m_idx = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        if m_idx >= M64:
            return
        D64 = tl.full((), D, tl.int64)
        nd64 = tl.full((), num_d_tiles, tl.int64)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D64
        v_offs = m_idx * D64 + d_offs
        if SRC_STRIDED_MASK != 0:
            Ls64 = tl.full((), L_src, tl.int64)
            Rs64 = tl.full((), R_src, tl.int64)
            v_offs_str = (m_idx + (m_idx // Ls64) * Rs64) * D64 + d_offs

        if (DH_ACTIVE_MASK & 1) != 0:
            if DH0_HAS_REGS:
                L64 = tl.full((), L_tok, tl.int64)
                R64 = tl.full((), R_prefix, tl.int64)
                b_m = m_idx // L64
                l_m = m_idx - b_m * L64
                dh0_row = b_m * (R64 + L64) + R64 + l_m
                dh0 = tl.load(dh0_ptr + dh0_row * D64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            else:
                dh0 = tl.load(dh0_ptr + v_offs, mask=d_mask, other=0.0).to(tl.float32)
        if S_Q >= 2 and ((DH_ACTIVE_MASK & 2) != 0):
            dh1 = tl.load(dh1_ptr + v_offs, mask=d_mask, other=0.0).to(tl.float32)
        if S_Q >= 3 and ((DH_ACTIVE_MASK & 4) != 0):
            dh2 = tl.load(dh2_ptr + v_offs, mask=d_mask, other=0.0).to(tl.float32)
        if S_Q >= 4 and ((DH_ACTIVE_MASK & 8) != 0):
            dh3 = tl.load(dh3_ptr + v_offs, mask=d_mask, other=0.0).to(tl.float32)

        b_ptrs = (
            b0_ptr, b1_ptr, b2_ptr, b3_ptr, b4_ptr, b5_ptr,
            b6_ptr, b7_ptr, b8_ptr, b9_ptr, b10_ptr, b11_ptr,
            b12_ptr, b13_ptr, b14_ptr, b15_ptr, b16_ptr, b17_ptr,
        )
        stride_k = nd64 * M64
        stride_s = K * stride_k
        d_base = pid_d * M64 + m_idx

        for k in tl.static_range(K):
            k64 = tl.full((), k, tl.int64)
            if (SRC_STRIDED_MASK & (1 << k)) != 0:
                vk = tl.load(b_ptrs[k] + v_offs_str, mask=d_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            else:
                vk = tl.load(b_ptrs[k] + v_offs, mask=d_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            k_base = k64 * stride_k + d_base
            if (DH_ACTIVE_MASK & 1) != 0:
                tl.store(g_part_ptr + k_base, tl.sum(dh0 * vk, axis=0))
            if S_Q >= 2 and ((DH_ACTIVE_MASK & 2) != 0):
                tl.store(g_part_ptr + stride_s + k_base, tl.sum(dh1 * vk, axis=0))
            if S_Q >= 3 and ((DH_ACTIVE_MASK & 4) != 0):
                tl.store(g_part_ptr + 2 * stride_s + k_base, tl.sum(dh2 * vk, axis=0))
            if S_Q >= 4 and ((DH_ACTIVE_MASK & 8) != 0):
                tl.store(g_part_ptr + 3 * stride_s + k_base, tl.sum(dh3 * vk, axis=0))

    @triton.jit
    def _attnres_p1_bwd_finalize_kernel(
        g_part_ptr,     # [S, K, num_d_tiles, M] fp32
        alpha_ptr,      # [S, K, M] fp32
        dL_ptr,         # [S, M] fp32
        dS_out_ptr,     # [S, K, M] fp32
        M, num_d_tiles,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        DH_ACTIVE_MASK: tl.constexpr,
        DL_ACTIVE_MASK: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        nd64 = tl.full((), num_d_tiles, tl.int64)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M64

        has_dh = (DH_ACTIVE_MASK & (1 << pid_s)) != 0
        has_dL = (DL_ACTIVE_MASK & (1 << pid_s)) != 0
        s_base = pid_s * K * M64
        gp_s_base = pid_s * K * nd64 * M64

        D1 = tl.zeros((BLOCK_M,), tl.float32)
        if has_dh:
            for k in tl.static_range(K):
                k64 = tl.full((), k, tl.int64)
                g_k = tl.zeros((BLOCK_M,), tl.float32)
                for di in range(num_d_tiles):
                    di64 = tl.full((), di, tl.int64)
                    g_k += tl.load(g_part_ptr + gp_s_base + (k64 * nd64 + di64) * M64 + m_offs, mask=m_mask, other=0.0)
                a_k = tl.load(alpha_ptr + s_base + k64 * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
                D1 += a_k * g_k
                tl.store(dS_out_ptr + s_base + k64 * M64 + m_offs, g_k, mask=m_mask)

        dL = tl.load(dL_ptr + pid_s * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32) if has_dL else tl.zeros((BLOCK_M,), tl.float32)
        for k in tl.static_range(K):
            k64 = tl.full((), k, tl.int64)
            a_k = tl.load(alpha_ptr + s_base + k64 * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            g_k = tl.load(dS_out_ptr + s_base + k64 * M64 + m_offs, mask=m_mask, other=0.0) if has_dh else tl.zeros((BLOCK_M,), tl.float32)
            tl.store(dS_out_ptr + s_base + k64 * M64 + m_offs, a_k * (g_k - D1 + dL), mask=m_mask)

    # -------------------------------------------------------------------------
    # Kernel 5b-i: `_attnres_source_db_bwd_kernel`
    # Carbon Rank 2: Folds `w_sum` directly into `db_acc` (`-32` VGPRs -> 2x occupancy!),
    # `BLOCK_M=8, BLOCK_D=128, nw=4`, `evict_first` on `dh_c`, native `B_STRIDED`!
    # -------------------------------------------------------------------------
    @triton.jit
    def _attnres_source_db_bwd_kernel(
        b_k_ptr,          # [M, D] or strided [B, L_b, D]
        r_k_ptr,          # [M] fp32
        w_act_ptr,        # [N_C, D] fp32
        dS_act_ptr,       # [N_C, M] fp32
        s_act_ptr,        # [N_C, M] fp32
        alpha_act_ptr,    # [N_C, M] fp32 (unused if not HAS_VAL_GATHER)
        init_db_ptr,      # [M, D] (added if HAS_INIT_DB)
        grad_r_ptr,       # [M] fp32 (added if HAS_GRAD_R: -(r^3/D)*grad_r*b_k)
        db_out_ptr,       # [M, D]
        dh0_ptr, dh1_ptr, dh2_ptr, dh3_ptr, dh4_ptr, dh5_ptr,
        dh6_ptr, dh7_ptr, dh8_ptr, dh9_ptr, dh10_ptr, dh11_ptr,
        dh12_ptr, dh13_ptr, dh14_ptr, dh15_ptr, dh16_ptr, dh17_ptr,
        M, D, L_tok, R_prefix, L_b, R_b,
        N_C: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_VAL_GATHER: tl.constexpr,
        HAS_INIT_DB: tl.constexpr,
        HAS_GRAD_R: tl.constexpr,
        DH_VALID_MASK: tl.constexpr,
        REG_STRIDE_MASK: tl.constexpr,
        B_STRIDED: tl.constexpr,
    ):
        pid_d = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        D64 = tl.full((), D, tl.int64)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        m_mask = m_offs < M64
        d_mask = d_offs < D64
        mask = m_mask[:, None] & d_mask[None, :]
        v_offs = m_offs[:, None] * D64 + d_offs[None, :]

        if REG_STRIDE_MASK != 0:
            m_i32 = m_offs.to(tl.int32)
            b_m = m_i32 // L_tok
            l_m = m_i32 - b_m * L_tok
            reg_row = (b_m * (R_prefix + L_tok) + R_prefix + l_m).to(tl.int64)

        if HAS_INIT_DB:
            db_acc = tl.load(init_db_ptr + v_offs, mask=mask, other=0.0).to(tl.float32)
        else:
            db_acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

        rk = tl.load(r_k_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
        s_dot = tl.zeros((BLOCK_M,), tl.float32)

        dh_ptrs = (
            dh0_ptr, dh1_ptr, dh2_ptr, dh3_ptr, dh4_ptr, dh5_ptr,
            dh6_ptr, dh7_ptr, dh8_ptr, dh9_ptr, dh10_ptr, dh11_ptr,
            dh12_ptr, dh13_ptr, dh14_ptr, dh15_ptr, dh16_ptr, dh17_ptr,
        )

        for c in tl.static_range(N_C):
            c64 = tl.full((), c, tl.int64)
            ds_c = tl.load(dS_act_ptr + c64 * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            s_c = tl.load(s_act_ptr + c64 * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            w_c = tl.load(w_act_ptr + c64 * D64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            # Fold `rk * ds_c * w_c` directly into `db_acc` (eliminates duplicate [BLOCK_M, BLOCK_D] `w_sum`!)
            db_acc += (rk * ds_c)[:, None] * w_c[None, :]
            s_dot += ds_c * s_c

            if HAS_VAL_GATHER and ((DH_VALID_MASK & (1 << c)) != 0):
                a_c = tl.load(alpha_act_ptr + c64 * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
                if (REG_STRIDE_MASK & (1 << c)) != 0:
                    dh_c = tl.load(
                        dh_ptrs[c] + reg_row[:, None] * D64 + d_offs[None, :],
                        mask=mask, other=0.0, eviction_policy="evict_first",
                    ).to(tl.float32)
                else:
                    dh_c = tl.load(
                        dh_ptrs[c] + v_offs,
                        mask=mask, other=0.0, eviction_policy="evict_first",
                    ).to(tl.float32)
                db_acc += a_c[:, None] * dh_c

        if B_STRIDED:
            Lb64 = tl.full((), L_b, tl.int64)
            Rb64 = tl.full((), R_b, tl.int64)
            b_offs = (m_offs + (m_offs // Lb64) * Rb64)[:, None] * D64 + d_offs[None, :]
        else:
            b_offs = v_offs
        bk = tl.load(b_k_ptr + b_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        coeff_b = -(rk * rk * (1.0 / D)) * s_dot
        if HAS_GRAD_R:
            gr = tl.load(grad_r_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            coeff_b -= (rk * rk * rk * (1.0 / D)) * gr
        db_acc += coeff_b[:, None] * bk
        tl.store(db_out_ptr + v_offs, db_acc.to(db_out_ptr.dtype.element_ty), mask=mask)

    # -------------------------------------------------------------------------
    # Kernel 5b-pair: `_attnres_source_db_pair_bwd_kernel`
    # Astra §3.3 Same-Consumer Pairing (`(f_mix, f_mlp)` in Full `N=16`):
    # Loads each `dh_c` (`evict_first`) and `w_c` ONCE to accumulate BOTH `db_a`
    # and `db_b` simultaneously (`-9.50 GiB` HBM, `0` spills, `0.0` determinism!).
    # -------------------------------------------------------------------------
    @triton.jit
    def _attnres_source_db_pair_bwd_kernel(
        ba_ptr, ra_ptr, dSa_ptr, sa_ptr, aa_ptr, dba_out_ptr,
        bb_ptr, rb_ptr, dSb_ptr, sb_ptr, ab_ptr, dbb_out_ptr,
        w_act_ptr,        # [N_C, D] fp32 (shared!)
        dh0_ptr, dh1_ptr, dh2_ptr, dh3_ptr, dh4_ptr, dh5_ptr,
        dh6_ptr, dh7_ptr, dh8_ptr, dh9_ptr, dh10_ptr, dh11_ptr,
        dh12_ptr, dh13_ptr, dh14_ptr, dh15_ptr, dh16_ptr, dh17_ptr,
        M, D, L_tok, R_prefix, L_ba, R_ba, L_bb, R_bb,
        N_C: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        DH_VALID_MASK: tl.constexpr,
        REG_STRIDE_MASK: tl.constexpr,
        BA_STRIDED: tl.constexpr,
        BB_STRIDED: tl.constexpr,
    ):
        pid_d = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        D64 = tl.full((), D, tl.int64)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        m_mask = m_offs < M64
        d_mask = d_offs < D64
        mask = m_mask[:, None] & d_mask[None, :]
        v_offs = m_offs[:, None] * D64 + d_offs[None, :]

        if REG_STRIDE_MASK != 0:
            m_i32 = m_offs.to(tl.int32)
            b_m = m_i32 // L_tok
            l_m = m_i32 - b_m * L_tok
            reg_row = (b_m * (R_prefix + L_tok) + R_prefix + l_m).to(tl.int64)

        dba_acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
        dbb_acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
        rka = tl.load(ra_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
        rkb = tl.load(rb_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
        sdot_a = tl.zeros((BLOCK_M,), tl.float32)
        sdot_b = tl.zeros((BLOCK_M,), tl.float32)

        dh_ptrs = (
            dh0_ptr, dh1_ptr, dh2_ptr, dh3_ptr, dh4_ptr, dh5_ptr,
            dh6_ptr, dh7_ptr, dh8_ptr, dh9_ptr, dh10_ptr, dh11_ptr,
            dh12_ptr, dh13_ptr, dh14_ptr, dh15_ptr, dh16_ptr, dh17_ptr,
        )

        for c in tl.static_range(N_C):
            c64 = tl.full((), c, tl.int64)
            w_c = tl.load(w_act_ptr + c64 * D64 + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dsa = tl.load(dSa_ptr + c64 * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            sa_v = tl.load(sa_ptr + c64 * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            dsb = tl.load(dSb_ptr + c64 * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            sb_v = tl.load(sb_ptr + c64 * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)

            dba_acc += (rka * dsa)[:, None] * w_c[None, :]
            dbb_acc += (rkb * dsb)[:, None] * w_c[None, :]
            sdot_a += dsa * sa_v
            sdot_b += dsb * sb_v

            if (DH_VALID_MASK & (1 << c)) != 0:
                aa_c = tl.load(aa_ptr + c64 * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
                ab_c = tl.load(ab_ptr + c64 * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
                if (REG_STRIDE_MASK & (1 << c)) != 0:
                    dh_c = tl.load(
                        dh_ptrs[c] + reg_row[:, None] * D64 + d_offs[None, :],
                        mask=mask, other=0.0, eviction_policy="evict_first",
                    ).to(tl.float32)
                else:
                    dh_c = tl.load(
                        dh_ptrs[c] + v_offs,
                        mask=mask, other=0.0, eviction_policy="evict_first",
                    ).to(tl.float32)
                dba_acc += aa_c[:, None] * dh_c
                dbb_acc += ab_c[:, None] * dh_c

        if BA_STRIDED:
            ba_offs = (m_offs + (m_offs // tl.full((), L_ba, tl.int64)) * tl.full((), R_ba, tl.int64))[:, None] * D64 + d_offs[None, :]
        else:
            ba_offs = v_offs
        bka = tl.load(ba_ptr + ba_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dba_acc += (-(rka * rka * (1.0 / D)) * sdot_a)[:, None] * bka
        tl.store(dba_out_ptr + v_offs, dba_acc.to(dba_out_ptr.dtype.element_ty), mask=mask)

        if BB_STRIDED:
            bb_offs = (m_offs + (m_offs // tl.full((), L_bb, tl.int64)) * tl.full((), R_bb, tl.int64))[:, None] * D64 + d_offs[None, :]
        else:
            bb_offs = v_offs
        bkb = tl.load(bb_ptr + bb_offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        dbb_acc += (-(rkb * rkb * (1.0 / D)) * sdot_b)[:, None] * bkb
        tl.store(dbb_out_ptr + v_offs, dbb_acc.to(dbb_out_ptr.dtype.element_ty), mask=mask)

    # -------------------------------------------------------------------------
    # Kernel 5b-ii: `_attnres_dw_stage1_kernel` + `_attnres_dw_stage2_kernel`
    # Deterministic 2-stage TC GEMM (`1x tf32` for BF16/FP16, `tf32x3` for FP32),
    # widened `BLOCK_M=128`, native `B_STRIDED`, `evict_first`, 0 atomics!
    # -------------------------------------------------------------------------
    @triton.jit
    def _attnres_dw_stage1_kernel(
        dS_ptr,         # [N_C, M] fp32
        r_k_ptr,        # [M] fp32
        b_k_ptr,        # [M, D] or strided [B, L_b, D]
        part_out_ptr,   # [N_SPLIT, N_C, D] fp32
        M, D, N_C, n_split, L_b, R_b,
        BLOCK_C: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        B_STRIDED: tl.constexpr,
        USE_TF32: tl.constexpr,
    ):
        pid_s = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        D64 = tl.full((), D, tl.int64)
        NC64 = tl.full((), N_C, tl.int64)
        ns64 = tl.full((), n_split, tl.int64)

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        c_mask = c_offs < NC64
        d_mask = d_offs < D64

        rows_per_split = (M64 + ns64 - 1) // ns64
        m_start = pid_s * rows_per_split
        m_end = tl.minimum(m_start + rows_per_split, M64)

        acc = tl.zeros((BLOCK_C, BLOCK_D), tl.float32)
        m_step = m_start
        while m_step < m_end:
            m_offs = m_step + tl.arange(0, BLOCK_M).to(tl.int64)
            m_mask = m_offs < m_end
            rk = tl.load(r_k_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            p_tile = tl.load(
                dS_ptr + c_offs[:, None] * M64 + m_offs[None, :],
                mask=c_mask[:, None] & m_mask[None, :],
                other=0.0,
            ).to(tl.float32) * rk[None, :]
            if B_STRIDED:
                b_rows = m_offs + (m_offs // tl.full((), L_b, tl.int64)) * tl.full((), R_b, tl.int64)
            else:
                b_rows = m_offs
            b_tile = tl.load(
                b_k_ptr + b_rows[:, None] * D64 + d_offs[None, :],
                mask=m_mask[:, None] & d_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            if USE_TF32:
                acc = tl.dot(p_tile, b_tile, acc=acc, input_precision="tf32")
            else:
                acc = tl.dot(p_tile, b_tile, acc=acc, input_precision="tf32x3")
            m_step += BLOCK_M

        out_offs = (pid_s * NC64 + c_offs[:, None]) * D64 + d_offs[None, :]
        tl.store(part_out_ptr + out_offs, acc, mask=c_mask[:, None] & d_mask[None, :])

    @triton.jit
    def _attnres_dw_stage2_kernel(
        part_ptr,       # [N_SPLIT, N_C, D] fp32
        dw_out_ptr,     # [N_C, D] fp32
        N_C, D, n_split,
        BLOCK_D: tl.constexpr,
    ):
        pid_d = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        D64 = tl.full((), D, tl.int64)
        NC64 = tl.full((), N_C, tl.int64)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D64
        acc = tl.zeros((BLOCK_D,), tl.float32)
        for s in range(n_split):
            s64 = tl.full((), s, tl.int64)
            acc += tl.load(part_ptr + (s64 * NC64 + pid_c) * D64 + d_offs, mask=d_mask, other=0.0)
        tl.store(dw_out_ptr + pid_c * D64 + d_offs, acc, mask=d_mask)

    # -------------------------------------------------------------------------
    # Kernel 5c: `_attnres_p1_bwd_val_kernel` (for compiled `second_opt::attnres_gather` bwd)
    # -------------------------------------------------------------------------
    @triton.jit
    def _attnres_p1_bwd_val_kernel(
        alpha_ptr,      # [S, K, M] fp32
        dh0_ptr, dh1_ptr, dh2_ptr, dh3_ptr,
        db_out_ptr,     # [M, D]
        k_idx,
        M, D,
        K: tl.constexpr,
        S_Q: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        DH_ACTIVE_MASK: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        D64 = tl.full((), D, tl.int64)
        k64 = tl.full((), k_idx, tl.int64)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        m_mask = m_offs < M64
        d_mask = d_offs < D64
        mask = m_mask[:, None] & d_mask[None, :]
        v_offs = m_offs[:, None] * D64 + d_offs[None, :]

        acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
        if (DH_ACTIVE_MASK & 1) != 0:
            a0 = tl.load(alpha_ptr + k64 * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            acc += a0[:, None] * tl.load(dh0_ptr + v_offs, mask=mask, other=0.0).to(tl.float32)
        if S_Q >= 2 and ((DH_ACTIVE_MASK & 2) != 0):
            a1 = tl.load(alpha_ptr + (K + k64) * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            acc += a1[:, None] * tl.load(dh1_ptr + v_offs, mask=mask, other=0.0).to(tl.float32)
        if S_Q >= 3 and ((DH_ACTIVE_MASK & 4) != 0):
            a2 = tl.load(alpha_ptr + (2 * K + k64) * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            acc += a2[:, None] * tl.load(dh2_ptr + v_offs, mask=mask, other=0.0).to(tl.float32)
        if S_Q >= 4 and ((DH_ACTIVE_MASK & 8) != 0):
            a3 = tl.load(alpha_ptr + (3 * K + k64) * M64 + m_offs, mask=m_mask, other=0.0).to(tl.float32)
            acc += a3[:, None] * tl.load(dh3_ptr + v_offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(db_out_ptr + v_offs, acc.to(db_out_ptr.dtype.element_ty), mask=mask)

    # -------------------------------------------------------------------------
    # Kernel 6: `_attnres_readout_bwd_norm_kernel`
    # `[GB-P1-2]` FIXED + Un-Serialized (`BLOCK_M=2`, `n_ctas <= 592`):
    # Computes `xhat0 = h0 * r0` from exact saved pre-norm `h0` for BOTH
    # `NORM0_MODE == 1` (param-free) and `NORM0_MODE == 2` (weighted)!
    # -------------------------------------------------------------------------
    @triton.jit
    def _attnres_readout_bwd_norm_kernel(
        dy0_ptr,        # [M, D] (unused if not NEED_Q0)
        h0_ptr,         # [M, D] (or strided [B, L_h0, D]) exact saved pre-norm h_0!
        rstd0_ptr,      # [M] fp32
        w0_ptr,         # [D] (used if NORM0_MODE==2)
        dh0_out_ptr,    # [M, D]
        dw0_part_ptr,   # [N_CTAS, D] fp32 (written if NORM0_MODE==2 and NEED_Q0)
        dy1_ptr,        # [M, D] (unused if not HAS_Q1)
        h1_ptr,         # [M, D] (or strided [B, L_h0, D] if H1_STRIDED) exact saved pre-norm h_1!
        rstd1_ptr,      # [M] fp32
        w1_ptr,         # [D]
        dh1_out_ptr,    # [M, D]
        dw1_part_ptr,   # [N_CTAS, D] fp32 (written if HAS_Q1 and NEED_Q1)
        M, n_ctas, L_h0, R_h0,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NORM0_MODE: tl.constexpr,  # 0=raw, 1=param-free, 2=weighted
        HAS_Q1: tl.constexpr,
        NEED_Q0: tl.constexpr,
        NEED_Q1: tl.constexpr,
        H0_STRIDED: tl.constexpr,
        H1_STRIDED: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        D64 = tl.full((), D, tl.int64)
        n_ctas64 = tl.full((), n_ctas, tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D64

        if NORM0_MODE == 2 and NEED_Q0:
            w0 = tl.load(w0_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dw0_acc = tl.zeros((BLOCK_D,), tl.float32)
        if HAS_Q1 and NEED_Q1:
            w1 = tl.load(w1_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dw1_acc = tl.zeros((BLOCK_D,), tl.float32)

        total_tiles = (M64 + BLOCK_M - 1) // BLOCK_M
        tiles_per_prog = (total_tiles + n_ctas64 - 1) // n_ctas64
        t_start = pid * tiles_per_prog
        t_end = tl.minimum(t_start + tiles_per_prog, total_tiles)
        bm_arange = tl.arange(0, BLOCK_M).to(tl.int64)

        for ti in range(t_start, t_end):
            m_offs = ti * BLOCK_M + bm_arange
            m_mask = m_offs < M64
            mask = m_mask[:, None] & d_mask[None, :]
            out_offs = m_offs[:, None] * D64 + d_offs[None, :]
            if H0_STRIDED or H1_STRIDED:
                h_str_offs = (m_offs + (m_offs // tl.full((), L_h0, tl.int64)) * tl.full((), R_h0, tl.int64))[:, None] * D64 + d_offs[None, :]

            if NEED_Q0:
                dy0 = tl.load(dy0_ptr + out_offs, mask=mask, other=0.0).to(tl.float32)
                h0 = tl.load(h0_ptr + (h_str_offs if H0_STRIDED else out_offs), mask=mask, other=0.0).to(tl.float32)
                r0 = tl.load(rstd0_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
                xhat0 = h0 * r0[:, None]
                if NORM0_MODE == 1:
                    c0 = tl.sum(dy0 * xhat0, axis=1) * (1.0 / D)
                    dh0 = (dy0 - xhat0 * c0[:, None]) * r0[:, None]
                    tl.store(dh0_out_ptr + out_offs, dh0.to(dh0_out_ptr.dtype.element_ty), mask=mask)
                elif NORM0_MODE == 2:
                    wdy0 = w0[None, :] * dy0
                    c0 = tl.sum(wdy0 * xhat0, axis=1) * (1.0 / D)
                    dh0 = (wdy0 - xhat0 * c0[:, None]) * r0[:, None]
                    dw0_acc += tl.sum(tl.where(mask, dy0 * xhat0, 0.0), axis=0)
                    tl.store(dh0_out_ptr + out_offs, dh0.to(dh0_out_ptr.dtype.element_ty), mask=mask)
            if HAS_Q1 and NEED_Q1:
                dy1 = tl.load(dy1_ptr + out_offs, mask=mask, other=0.0).to(tl.float32)
                h1 = tl.load(h1_ptr + (h_str_offs if H1_STRIDED else out_offs), mask=mask, other=0.0).to(tl.float32)
                r1 = tl.load(rstd1_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
                xhat1 = h1 * r1[:, None]
                wdy1 = w1[None, :] * dy1
                c1 = tl.sum(wdy1 * xhat1, axis=1) * (1.0 / D)
                dh1 = (wdy1 - xhat1 * c1[:, None]) * r1[:, None]
                dw1_acc += tl.sum(tl.where(mask, dy1 * xhat1, 0.0), axis=0)
                tl.store(dh1_out_ptr + out_offs, dh1.to(dh1_out_ptr.dtype.element_ty), mask=mask)

        if NORM0_MODE == 2 and NEED_Q0:
            tl.store(dw0_part_ptr + pid * D64 + d_offs, dw0_acc, mask=d_mask)
        if HAS_Q1 and NEED_Q1:
            tl.store(dw1_part_ptr + pid * D64 + d_offs, dw1_acc, mask=d_mask)


# =============================================================================
# 3. Triton Host Launchers (Device-Keyed, CG/Compile-Safe, Exact Fallback)
# =============================================================================


def _launch_commit_fwd(
    a: torch.Tensor,
    c: torch.Tensor | None,
    w_rem: torch.Tensor,
    eps_ar: float,
    *,
    allow_alias: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ac, M, D, L_a, R_a = _extract_spatial_layout(a)
    Q_rem = int(w_rem.shape[0])
    has_add = c is not None
    if has_add:
        assert c is not None
        cc, _, _, L_c, R_c = _extract_spatial_layout(c, target_dtype=ac.dtype)
    else:
        cc, L_c, R_c = ac, L_a, R_a
    w_f32 = w_rem.to(dtype=torch.float32).contiguous() if Q_rem > 0 else ac.new_empty((0, D), dtype=torch.float32)

    write_b_out = has_add or (not allow_alias)
    b_out = torch.empty((M, D), device=ac.device, dtype=ac.dtype) if write_b_out else ac.detach()
    r_out = torch.empty((M,), device=ac.device, dtype=torch.float32)
    s_out = torch.empty((Q_rem, M), device=ac.device, dtype=torch.float32)

    block_d = triton.next_power_of_2(D)
    if block_d > 4096:
        return attnres_commit_ref(ac, cc if has_add else None, w_f32, eps=eps_ar)
    block_m = 2 if block_d >= 4096 else 4
    nw = 8 if block_d >= 2048 else 4
    use_tc_logits = (Q_rem > 4) and (D >= 64)
    has_logits_inline = (Q_rem > 0) and (not use_tc_logits)
    a_strided = R_a > 0
    c_strided = has_add and (R_c > 0)
    args = (ac, cc, w_f32, b_out, r_out, s_out, M, Q_rem, L_a, R_a, L_c, R_c)
    kw = {
        "eps_ar": float(eps_ar),
        "D": D,
        "BLOCK_M": block_m,
        "BLOCK_D": block_d,
        "HAS_ADD": has_add,
        "HAS_LOGITS": has_logits_inline,
        "WRITE_B_OUT": write_b_out,
        "A_STRIDED": a_strided,
        "C_STRIDED": c_strided,
        "num_warps": nw,
    }
    key = (
        "ar_commit",
        ac.device.index,
        ac.dtype,
        cc.dtype,
        w_f32.dtype,
        b_out.dtype,
        _ptr_align_mask(ac, cc, w_f32, b_out, r_out, s_out),
        _int_spec_tag(M),
        _int_spec_tag(Q_rem),
        _int_spec_tag(L_a),
        _int_spec_tag(R_a),
        _int_spec_tag(L_c),
        _int_spec_tag(R_c),
        float(eps_ar),
        D,
        block_m,
        block_d,
        has_add,
        has_logits_inline,
        write_b_out,
        a_strided,
        c_strided,
        nw,
    )
    _fast_triton_launch(_attnres_commit_source_kernel, key, (_ceil_div(M, block_m),), args, kw, ac.device)

    if use_tc_logits:
        b_strided = (not write_b_out) and a_strided
        L_b = L_a if b_strided else M
        R_b = R_a if b_strided else 0
        # Autotuned Blackwell `sm_103` K1b: `66.5 us` (3x faster) on BF16/FP16 (`1x tf32`, 0 spills, 12 KB SMEM)
        # and `127 us` (`tf32x3`, 0 spills, 16 KB SMEM) on FP32!
        use_tf32 = b_out.dtype in (torch.bfloat16, torch.float16)
        bm_l = 64 if use_tf32 else (128 if M >= 128 else 64)
        bq_l, bd_l = 16, 64
        l_args = (b_out, r_out, w_f32, s_out, M, D, Q_rem, L_b, R_b)
        l_kw = {
            "BLOCK_M": bm_l,
            "BLOCK_Q": bq_l,
            "BLOCK_D": bd_l,
            "B_STRIDED": b_strided,
            "USE_TF32": use_tf32,
            "num_warps": 4,
        }
        l_key = (
            "ar_commit_logits",
            ac.device.index,
            b_out.dtype,
            r_out.dtype,
            w_f32.dtype,
            s_out.dtype,
            _ptr_align_mask(b_out, r_out, w_f32, s_out),
            _int_spec_tag(M),
            _int_spec_tag(D),
            _int_spec_tag(Q_rem),
            _int_spec_tag(L_b),
            _int_spec_tag(R_b),
            bm_l,
            bq_l,
            bd_l,
            b_strided,
            use_tf32,
        )
        _fast_triton_launch(
            _attnres_commit_logits_kernel,
            l_key,
            (_ceil_div(M, bm_l), _ceil_div(Q_rem, bq_l)),
            l_args,
            l_kw,
            ac.device,
        )
    return b_out, r_out, s_out


def _prepare_18_sources(
    sources: Sequence[torch.Tensor],
) -> tuple[tuple[torch.Tensor, ...], int, int, int, int, int, tuple[torch.dtype, ...]]:
    """Normalize `1..18` source tensors preserving common strided `[B, L, D]` views zero-copy."""
    n = len(sources)
    assert 1 <= n <= MAX_ATTNRES_SOURCES, f"Expected 1..{MAX_ATTNRES_SOURCES} tensors, got {n}"
    out: list[torch.Tensor] = []
    strided_mask = 0
    M = 0
    D = 0
    common_L = 0
    common_R = 0
    for k, src in enumerate(sources):
        tc, mk, dk, lk, rk = _extract_spatial_layout(src)
        if k == 0:
            M, D = mk, dk
        if rk > 0:
            if common_R == 0:
                common_L, common_R = lk, rk
                strided_mask |= 1 << k
                out.append(tc)
            elif lk == common_L and rk == common_R:
                strided_mask |= 1 << k
                out.append(tc)
            else:
                out.append(tc.contiguous().view(mk, dk))
        else:
            out.append(tc)
    src_dtypes = tuple(t.dtype for t in out)
    t0 = out[0]
    while len(out) < MAX_ATTNRES_SOURCES:
        out.append(t0)
    return tuple(out), strided_mask, M, D, (common_L if strided_mask != 0 else M), common_R, src_dtypes


def _launch_phase1_gather_fwd(
    sources: Sequence[torch.Tensor],
    S_blk: torch.Tensor,
    *,
    first_regs: torch.Tensor | None = None,
    L_tok: int = 0,
    store_alpha: bool = True,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    K = len(sources)
    S_Q = int(S_blk.shape[0])
    assert 2 <= K <= MAX_ATTNRES_SOURCES
    assert 1 <= S_Q <= MAX_ATTNRES_BATCH_Q
    b_padded, src_strided_mask, M, D, L_src, R_src, src_dtypes = _prepare_18_sources(sources)
    b0 = b_padded[0]
    S_f32 = S_blk.to(dtype=torch.float32).contiguous()

    interleave = first_regs is not None
    if interleave:
        assert first_regs is not None
        regs_c = first_regs.to(dtype=b0.dtype).contiguous()
        B_eff = int(regs_c.shape[0])
        R_prefix = int(regs_c.shape[1])
        L_eff = int(M // B_eff) if L_tok <= 0 else int(L_tok)
        h0_out = torch.empty((B_eff, R_prefix + L_eff, D), device=b0.device, dtype=b0.dtype)
    else:
        regs_c = b0
        B_eff = 0
        R_prefix = 0
        L_eff = M
        h0_out = torch.empty((M, D), device=b0.device, dtype=b0.dtype)

    h_list = [h0_out]
    for _ in range(1, S_Q):
        h_list.append(torch.empty((M, D), device=b0.device, dtype=b0.dtype))
    h_args = [h_list[i] if i < S_Q else h0_out for i in range(4)]

    L_out = torch.empty((S_Q, M), device=b0.device, dtype=torch.float32)
    alpha_out = torch.empty((S_Q, K, M), device=b0.device, dtype=torch.float32)

    bm_sm = 128
    sm_args = (S_f32, L_out, alpha_out, M)
    sm_kw = {"K": K, "BLOCK_M": bm_sm, "num_warps": 4}
    sm_key = (
        "ar_p1_sm",
        b0.device.index,
        _ptr_align_mask(S_f32, L_out, alpha_out),
        _int_spec_tag(M),
        K,
        bm_sm,
    )
    _fast_triton_launch(_attnres_p1_softmax_kernel, sm_key, (_ceil_div(M, bm_sm), S_Q), sm_args, sm_kw, b0.device)

    block_m = 4 if S_Q <= 2 else 2
    block_d = 256 if D >= 256 else triton.next_power_of_2(D)
    nw = 4
    num_m_tiles = _ceil_div(M, block_m)
    grid = (num_m_tiles + (B_eff if interleave else 0), _ceil_div(D, block_d))

    args = (
        alpha_out,
        h_args[0], h_args[1], h_args[2], h_args[3],
        regs_c,
        *b_padded,
        M, D, L_eff, R_prefix, num_m_tiles, L_src, R_src,
    )
    kw = {
        "K": K,
        "S_Q": S_Q,
        "BLOCK_M": block_m,
        "BLOCK_D": block_d,
        "INTERLEAVE_FIRST_REGS": interleave,
        "SRC_STRIDED_MASK": src_strided_mask,
        "num_warps": nw,
    }
    key = (
        "ar_p1_fwd",
        b0.device.index,
        src_dtypes,
        h_args[0].dtype,
        regs_c.dtype,
        _ptr_align_mask(alpha_out, h_args[0], h_args[1], h_args[2], h_args[3], regs_c, *b_padded),
        _int_spec_tag(M),
        _int_spec_tag(D),
        _int_spec_tag(L_eff),
        _int_spec_tag(R_prefix),
        _int_spec_tag(num_m_tiles),
        _int_spec_tag(L_src),
        _int_spec_tag(R_src),
        K,
        S_Q,
        block_m,
        block_d,
        interleave,
        src_strided_mask,
        nw,
    )
    _fast_triton_launch(_attnres_phase1_batched_fwd_kernel, key, grid, args, kw, b0.device)
    return h_list, L_out, alpha_out


def _launch_readout_norm_fwd(
    h0: torch.Tensor,
    norm0_mode: int,
    w0: torch.Tensor | None,
    h1: torch.Tensor | None,
    has_q1: bool,
    w1: torch.Tensor | None,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    h0_c, M, D, L_h0, R_h0 = _extract_spatial_layout(h0)
    h0_strided = R_h0 > 0
    y0 = torch.empty((M, D), device=h0_c.device, dtype=h0_c.dtype)
    rstd0 = torch.empty((M,), device=h0_c.device, dtype=torch.float32)
    w0_c = w0.contiguous() if (norm0_mode == 2 and w0 is not None) else y0

    if has_q1:
        assert h1 is not None and w1 is not None
        h1_c, _, _, L_h1, R_h1 = _extract_spatial_layout(h1)
        if (R_h1 > 0) != h0_strided or (R_h1 > 0 and (L_h1 != L_h0 or R_h1 != R_h0)):
            h1_c = h1_c.contiguous().view(M, D)
            if h0_strided:
                h0_c = h0_c.contiguous().view(M, D)
                h0_strided = False
                L_h0, R_h0 = M, 0
        y1 = torch.empty((M, D), device=h0_c.device, dtype=h1_c.dtype)
        rstd1 = torch.empty((M,), device=h0_c.device, dtype=torch.float32)
        w1_c = w1.contiguous()
    else:
        h1_c, y1, rstd1, w1_c = h0_c, y0, rstd0, y0

    block_d = triton.next_power_of_2(D)
    block_m = 2 if block_d >= 4096 else 4
    nw = 8 if block_d >= 2048 else 4
    args = (h0_c, y0, rstd0, w0_c, h1_c, y1, rstd1, w1_c, M, L_h0, R_h0)
    kw = {
        "norm_eps": float(norm_eps),
        "D": D,
        "BLOCK_M": block_m,
        "BLOCK_D": block_d,
        "NORM0_MODE": int(norm0_mode),
        "HAS_Q1": bool(has_q1),
        "H0_STRIDED": h0_strided,
        "num_warps": nw,
    }
    key = (
        "ar_ro_norm_fwd",
        h0_c.device.index,
        h0_c.dtype,
        y0.dtype,
        w0_c.dtype,
        h1_c.dtype,
        y1.dtype,
        w1_c.dtype,
        _ptr_align_mask(h0_c, y0, rstd0, w0_c, h1_c, y1, rstd1, w1_c),
        _int_spec_tag(M),
        _int_spec_tag(L_h0),
        _int_spec_tag(R_h0),
        float(norm_eps),
        D,
        block_m,
        block_d,
        int(norm0_mode),
        bool(has_q1),
        h0_strided,
        nw,
    )
    _fast_triton_launch(_attnres_readout_norm_fwd_kernel, key, (_ceil_div(M, block_m),), args, kw, h0_c.device)
    return y0, rstd0, y1, rstd1


def _launch_readout_fused_fwd(
    sources: Sequence[torch.Tensor],
    S_blk: torch.Tensor,
    *,
    norm0_mode: int,
    w0: torch.Tensor | None,
    has_q1: bool,
    w1: torch.Tensor | None,
    norm_eps: float,
    save_h0: bool,
    save_h1: bool,
    store_alpha: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """2-stage fast readout: 5.42 TB/s `K2b` gather (or zero-copy `K==1` alias) + L2-hot `K2c` RMSNorm!

    Fixes `[GB-P1-2]` (computes `rstd` on exact saved pre-norm `h0`/`h1` in target dtype) AND `[GB-P2-11]`.
    """
    K = len(sources)
    b0 = sources[0]
    M, D = _spatial_md(b0)
    S_Q = 2 if has_q1 else 1

    if K == 1:
        h0_raw = b0
        h1_raw = b0 if has_q1 else b0
        alpha_out = (
            torch.ones((S_Q, 1, M), device=b0.device, dtype=torch.float32)
            if store_alpha
            else torch.empty((1,), device=b0.device, dtype=torch.float32)
        )
    else:
        h_list, _L, alpha_out = _launch_phase1_gather_fwd(sources, S_blk, store_alpha=True)
        h0_raw = h_list[0]
        h1_raw = h_list[1] if has_q1 else h0_raw

    if norm0_mode == 0 and (not has_q1):
        y0 = h0_raw if h0_raw.ndim == 2 and h0_raw.is_contiguous() else _spatial_to_2d(h0_raw).contiguous()
        rstd0 = torch.empty((1,), device=b0.device, dtype=torch.float32)
        return y0, h0_raw, rstd0, y0, h0_raw, rstd0, alpha_out

    y0, rstd0, y1, rstd1 = _launch_readout_norm_fwd(
        h0_raw, norm0_mode, w0, h1_raw if has_q1 else None, has_q1, w1, norm_eps
    )
    h0_save = h0_raw if save_h0 else y0
    h1_save = h1_raw if (has_q1 and save_h1) else y0
    return y0, h0_save, rstd0, y1, h1_save, rstd1, alpha_out


def _launch_p2_rmsnorm_fwd(
    h_p1: torch.Tensor,
    L_p1: torch.Tensor,
    p: torch.Tensor,
    w_q: torch.Tensor,
    *,
    norm_weight: torch.Tensor | None,
    regs: torch.Tensor | None,
    eps_ar: float,
    norm_eps: float,
    L_tok: int,
    out_mode: int,  # 0=raw h, 1=normed y, 2=Wave-6 x_sum+rstd+s_global
    save_bwd: bool,
    use_rht: bool = True,
    write_h_save: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    h1_c = h_p1.contiguous()
    p_c, _, _, L_p, R_p = _extract_spatial_layout(p, target_dtype=h1_c.dtype)
    p_strided = R_p > 0
    L1_c = L_p1.to(dtype=torch.float32).contiguous()
    wq_c = w_q.to(dtype=torch.float32).contiguous()
    M, D = int(h1_c.shape[0]), int(h1_c.shape[1])

    has_regs = regs is not None
    if has_regs:
        assert regs is not None
        regs_c = regs.to(dtype=h1_c.dtype).contiguous()
        B_eff = int(regs_c.shape[0])
        R_prefix = int(regs_c.shape[1])
        L_eff = int(M // B_eff) if L_tok <= 0 else int(L_tok)
        M_out = B_eff * (R_prefix + L_eff)
        out = torch.empty((B_eff, R_prefix + L_eff, D), device=h1_c.device, dtype=h1_c.dtype)
    else:
        regs_c = h1_c
        B_eff = 0
        R_prefix = 0
        L_eff = M
        M_out = M
        out = torch.empty((M, D), device=h1_c.device, dtype=h1_c.dtype)

    nw_c = norm_weight.contiguous() if (out_mode in (1, 2) and norm_weight is not None) else h1_c
    do_write_hs = bool(write_h_save and out_mode == 1 and save_bwd)
    h_save = (
        torch.empty((M, D), device=h1_c.device, dtype=h1_c.dtype)
        if do_write_hs
        else torch.empty((0, D), device=h1_c.device, dtype=h1_c.dtype)
    )
    rstd_out = (
        torch.empty((M_out,), device=h1_c.device, dtype=torch.float32)
        if out_mode in (1, 2)
        else torch.empty((1,), device=h1_c.device, dtype=torch.float32)
    )
    if save_bwd:
        alpha_p = torch.empty((M,), device=h1_c.device, dtype=torch.float32)
        one_m_a = torch.empty((M,), device=h1_c.device, dtype=torch.float32)
        r_p = torch.empty((M,), device=h1_c.device, dtype=torch.float32)
        s_p = torch.empty((M,), device=h1_c.device, dtype=torch.float32)
    else:
        alpha_p = rstd_out
        one_m_a = rstd_out
        r_p = rstd_out
        s_p = rstd_out

    s_glob_row = torch.empty((1,), device=h1_c.device, dtype=torch.float32) if out_mode == 2 else rstd_out
    s_glob_col = torch.empty((1,), device=h1_c.device, dtype=torch.float32) if out_mode == 2 else rstd_out

    block_d = triton.next_power_of_2(D)
    block_m = 1 if block_d >= 4096 else 2
    nw = 8 if block_d >= 2048 else 4
    num_m_tiles = _ceil_div(M, block_m)
    grid = (num_m_tiles + (B_eff if has_regs else 0),)
    sqrt_d_over_max = math.sqrt(float(D)) / 2688.0

    args = (
        h1_c, L1_c, p_c, wq_c, nw_c, regs_c,
        out, h_save, rstd_out, alpha_p, one_m_a, r_p, s_p,
        s_glob_row, s_glob_col,
        M, L_eff, R_prefix, num_m_tiles, L_p, R_p,
    )
    kw = {
        "eps_ar": float(eps_ar),
        "norm_eps": float(norm_eps),
        "D": D,
        "BLOCK_M": block_m,
        "BLOCK_D": block_d,
        "SQRT_D_OVER_MAX": float(sqrt_d_over_max),
        "OUT_MODE": int(out_mode),
        "HAS_REGS": has_regs,
        "SAVE_BWD": bool(save_bwd),
        "USE_RHT": bool(use_rht),
        "P_STRIDED": p_strided,
        "WRITE_H_SAVE": do_write_hs,
        "num_warps": nw,
    }
    key = (
        "ar_p2_fwd",
        h1_c.device.index,
        h1_c.dtype,
        p_c.dtype,
        nw_c.dtype,
        regs_c.dtype,
        out.dtype,
        h_save.dtype,
        _ptr_align_mask(
            h1_c, L1_c, p_c, wq_c, nw_c, regs_c,
            out, h_save, rstd_out, alpha_p, one_m_a, r_p, s_p, s_glob_row, s_glob_col,
        ),
        _int_spec_tag(M),
        _int_spec_tag(L_eff),
        _int_spec_tag(R_prefix),
        _int_spec_tag(num_m_tiles),
        _int_spec_tag(L_p),
        _int_spec_tag(R_p),
        float(eps_ar),
        float(norm_eps),
        D,
        block_m,
        block_d,
        int(out_mode),
        has_regs,
        bool(save_bwd),
        bool(use_rht),
        p_strided,
        do_write_hs,
        nw,
    )
    _fast_triton_launch(_attnres_p2_rmsnorm_stats_kernel, key, grid, args, kw, h1_c.device)
    return out, h_save, rstd_out, alpha_p, one_m_a, r_p, s_p, s_glob_row, s_glob_col


def _launch_reduce_partial_d(
    part0: torch.Tensor,
    out0_dtype: torch.dtype,
    part1: torch.Tensor | None = None,
    out1_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n_ctas, D = int(part0.shape[0]), int(part0.shape[1])
    out0 = torch.empty((D,), device=part0.device, dtype=out0_dtype)
    has_second = part1 is not None
    p1 = part1 if has_second else part0
    out1 = torch.empty((D,), device=part0.device, dtype=out1_dtype or out0_dtype) if has_second else out0
    block_d = 32 if D >= 32 else triton.next_power_of_2(D)
    block_s = 64
    args = (part0, out0, p1, out1, n_ctas, D)
    kw = {"BLOCK_S": block_s, "BLOCK_D": block_d, "HAS_SECOND": has_second, "num_warps": 4}
    key = (
        "ar_red_d",
        part0.device.index,
        out0_dtype,
        out1.dtype,
        _ptr_align_mask(part0, out0, p1, out1),
        _int_spec_tag(n_ctas),
        _int_spec_tag(D),
        block_s,
        block_d,
        has_second,
    )
    _fast_triton_launch(_attnres_reduce_partial_d_kernel, key, (_ceil_div(D, block_d),), args, kw, part0.device)
    return out0, (out1 if has_second else None)


def _launch_p2_rmsnorm_bwd(
    dy: torch.Tensor,
    h_save: torch.Tensor | None,
    rstd: torch.Tensor,
    norm_weight: torch.Tensor | None,
    regs: torch.Tensor | None,
    h_p1: torch.Tensor,
    p: torch.Tensor,
    w_q: torch.Tensor,
    alpha_p: torch.Tensor,
    one_m_a: torch.Tensor,
    r_p: torch.Tensor,
    s_p: torch.Tensor,
    *,
    B: int,
    L_tok: int,
    R_prefix: int,
    has_norm: bool,
    has_regs: bool,
    h_save_is_interleaved: bool,
    reconstruct_h: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    dy_c = dy.contiguous()
    h1_c = h_p1.contiguous()
    p_c, _, _, L_p, R_p = _extract_spatial_layout(p)
    p_strided = R_p > 0
    wq_c = w_q.to(dtype=torch.float32).contiguous()
    M, D = int(h1_c.shape[0]), int(h1_c.shape[1])
    nw_c = norm_weight.contiguous() if (has_norm and norm_weight is not None) else h1_c
    regs_c = regs.contiguous() if (has_regs and regs is not None) else h1_c
    use_reconstruct = bool(has_norm and (reconstruct_h or h_save is None or h_save.numel() == 0))
    hs_c = h_save.contiguous() if (has_norm and not use_reconstruct and h_save is not None) else h1_c
    rstd_c = rstd.contiguous() if has_norm else alpha_p

    dh_p1_out = torch.empty_like(h1_c)
    dL_p1_out = torch.empty((M,), device=h1_c.device, dtype=torch.float32)
    dp_out = torch.empty((M, D), device=h1_c.device, dtype=p_c.dtype)
    d_regs_out = (
        torch.empty((B, R_prefix, D), device=h1_c.device, dtype=regs_c.dtype)
        if has_regs
        else h1_c
    )

    block_d = triton.next_power_of_2(D)
    block_m = 1 if block_d >= 4096 else (2 if block_d >= 2048 else 4)
    nw = 8 if block_d >= 2048 else 4
    n_ctas = min(592, max(1, _ceil_div(M, block_m)))
    dw_q_part = torch.empty((n_ctas, D), device=h1_c.device, dtype=torch.float32)
    d_nw_part = torch.empty((n_ctas, D), device=h1_c.device, dtype=torch.float32) if has_norm else dw_q_part

    L_eff = int(M // B) if (has_regs and L_tok <= 0) else (int(L_tok) if has_regs else M)
    eff_interleaved = bool(h_save_is_interleaved and (not use_reconstruct))

    args = (
        dy_c, hs_c, rstd_c, nw_c, regs_c,
        h1_c, p_c, wq_c, alpha_p, one_m_a, r_p, s_p,
        dh_p1_out, dL_p1_out, dp_out, d_regs_out,
        dw_q_part, d_nw_part,
        M, B if has_regs else 0, L_eff, R_prefix if has_regs else 0, n_ctas, L_p, R_p,
    )
    kw = {
        "D": D,
        "BLOCK_M": block_m,
        "BLOCK_D": block_d,
        "HAS_NORM": has_norm,
        "HAS_REGS": has_regs,
        "H_SAVE_IS_INTERLEAVED": eff_interleaved,
        "RECONSTRUCT_H": use_reconstruct,
        "P_STRIDED": p_strided,
        "num_warps": nw,
    }
    # [GB-P0-1] Include EVERY pointer argument's dtype in the launcher cache key!
    key = (
        "ar_p2_bwd",
        h1_c.device.index,
        dy_c.dtype,
        hs_c.dtype,
        nw_c.dtype,
        regs_c.dtype,
        h1_c.dtype,
        p_c.dtype,
        dh_p1_out.dtype,
        dp_out.dtype,
        d_regs_out.dtype,
        _ptr_align_mask(
            dy_c, hs_c, rstd_c, nw_c, regs_c, h1_c, p_c, wq_c,
            alpha_p, one_m_a, r_p, s_p, dh_p1_out, dL_p1_out, dp_out, d_regs_out, dw_q_part, d_nw_part,
        ),
        _int_spec_tag(M),
        _int_spec_tag(B if has_regs else 0),
        _int_spec_tag(L_eff),
        _int_spec_tag(R_prefix if has_regs else 0),
        _int_spec_tag(n_ctas),
        _int_spec_tag(L_p),
        _int_spec_tag(R_p),
        D,
        block_m,
        block_d,
        has_norm,
        has_regs,
        eff_interleaved,
        use_reconstruct,
        p_strided,
        nw,
    )
    _fast_triton_launch(_attnres_p2_rmsnorm_bwd_kernel, key, (n_ctas,), args, kw, h1_c.device)

    dw_q, d_nw = _launch_reduce_partial_d(
        dw_q_part,
        w_q.dtype,
        d_nw_part if has_norm else None,
        norm_weight.dtype if (has_norm and norm_weight is not None) else None,
    )
    return dh_p1_out, dL_p1_out, dp_out, dw_q, d_nw, (d_regs_out if has_regs else None)


def _launch_p1_bwd_scores(
    sources: Sequence[torch.Tensor],
    alpha: torch.Tensor,
    dh_list: Sequence[torch.Tensor | None],
    dL_list: Sequence[torch.Tensor | None],
    *,
    dh0_has_regs: bool = False,
    L_tok: int = 0,
    R_prefix: int = 0,
) -> torch.Tensor:
    K = len(sources)
    S_Q = len(dh_list)
    b_padded, src_strided_mask, M, D, L_src, R_src, src_dtypes = _prepare_18_sources(sources)
    b0 = b_padded[0]

    dh_active_mask = 0
    dh_args: list[torch.Tensor] = []
    for s in range(4):
        if s < S_Q and dh_list[s] is not None:
            dh_active_mask |= 1 << s
            dh_args.append(dh_list[s].contiguous())  # type: ignore[union-attr]
        else:
            dh_args.append(b0)

    dl_active_mask = 0
    dL_buf = torch.zeros((S_Q, M), device=b0.device, dtype=torch.float32)
    for s in range(S_Q):
        if dL_list[s] is not None:
            dl_active_mask |= 1 << s
            dL_buf[s].copy_(dL_list[s].to(dtype=torch.float32))  # type: ignore[union-attr]

    dS_out = torch.empty((S_Q, K, M), device=b0.device, dtype=torch.float32)
    if dh_active_mask == 0 and dl_active_mask == 0:
        dS_out.zero_()
        return dS_out

    alpha_c = alpha.to(dtype=torch.float32).contiguous()
    L_eff = int(L_tok) if dh0_has_regs else M
    # Barrier-free 1-warp single-pass fused K5a for ALL `S_Q in 1..4` and ALL `D` (`BLOCK_D <= 128`, `num_stages=1`):
    # **5.29 TB/s HBM3e**, **0 BAR.SYNC**, **0 B SMEM**, **0 spills**, **0 `g_part` (`-358 MiB`)**, **0 finalize launch**!
    block_d_chunk = 128 if D >= 128 else max(32, triton.next_power_of_2(D))
    dh_dtypes4 = tuple(dh_args[s].dtype for s in range(4))
    args_1w = (
        alpha_c, dL_buf, dS_out,
        dh_args[0], dh_args[1], dh_args[2], dh_args[3],
        *b_padded,
        M, D, L_eff, R_prefix if dh0_has_regs else 0, L_src, R_src,
    )
    kw_1w = {
        "K": K,
        "S_Q": S_Q,
        "BLOCK_D": block_d_chunk,
        "DH0_HAS_REGS": bool(dh0_has_regs),
        "DH_ACTIVE_MASK": dh_active_mask,
        "DL_ACTIVE_MASK": dl_active_mask,
        "SRC_STRIDED_MASK": src_strided_mask,
        "num_warps": 1,
        "num_stages": 1,
    }
    key_1w = (
        "ar_p1_bwd_1w",
        b0.device.index,
        src_dtypes,
        dh_dtypes4,
        _ptr_align_mask(alpha_c, dL_buf, dS_out, dh_args[0], dh_args[1], dh_args[2], dh_args[3], *b_padded),
        _int_spec_tag(M),
        _int_spec_tag(D),
        _int_spec_tag(L_eff),
        _int_spec_tag(R_prefix if dh0_has_regs else 0),
        _int_spec_tag(L_src),
        _int_spec_tag(R_src),
        K,
        S_Q,
        block_d_chunk,
        bool(dh0_has_regs),
        dh_active_mask,
        dl_active_mask,
        src_strided_mask,
    )
    _fast_triton_launch(_attnres_p1_bwd_scores_1w_kernel, key_1w, (M,), args_1w, kw_1w, b0.device)
    return dS_out


def _launch_dw_deterministic(
    dS_act: torch.Tensor,
    r_k: torch.Tensor,
    b_k: torch.Tensor,
) -> torch.Tensor:
    """Deterministic 2-stage TC GEMM (`1x tf32` BF16/FP16, `tf32x3` FP32): `dW[c, d] = sum_m (dS*r_k)*b_k`."""
    bk_c, M, D, L_b, R_b = _extract_spatial_layout(b_k)
    b_strided = R_b > 0
    N_C = int(dS_act.shape[0])
    if N_C == 0:
        return bk_c.new_empty((0, D), dtype=torch.float32)

    dS_c = dS_act.to(dtype=torch.float32).contiguous()
    rk_c = r_k.to(dtype=torch.float32).contiguous()

    use_tf32 = bk_c.dtype in (torch.bfloat16, torch.float16)
    block_c = 16
    block_m = (128 if M >= 128 else 64) if use_tf32 else 64
    block_d = (128 if D >= 128 else (64 if D >= 64 else 16)) if use_tf32 else (64 if D >= 64 else 16)
    n_split = min(32, max(1, _ceil_div(M, block_m * 4)))
    part = torch.empty((n_split, N_C, D), device=bk_c.device, dtype=torch.float32)

    grid1 = (n_split, _ceil_div(D, block_d), _ceil_div(N_C, block_c))
    args1 = (dS_c, rk_c, bk_c, part, M, D, N_C, n_split, L_b, R_b)
    kw1 = {
        "BLOCK_C": block_c,
        "BLOCK_M": block_m,
        "BLOCK_D": block_d,
        "B_STRIDED": b_strided,
        "USE_TF32": use_tf32,
        "num_warps": 4,
    }
    key1 = (
        "ar_dw_s1",
        bk_c.device.index,
        dS_c.dtype,
        rk_c.dtype,
        bk_c.dtype,
        _ptr_align_mask(dS_c, rk_c, bk_c, part),
        _int_spec_tag(M),
        _int_spec_tag(D),
        _int_spec_tag(N_C),
        _int_spec_tag(n_split),
        _int_spec_tag(L_b),
        _int_spec_tag(R_b),
        block_c,
        block_m,
        block_d,
        b_strided,
        use_tf32,
    )
    _fast_triton_launch(_attnres_dw_stage1_kernel, key1, grid1, args1, kw1, bk_c.device)

    dw_out = torch.empty((N_C, D), device=bk_c.device, dtype=torch.float32)
    block_d2 = 128 if D >= 128 else triton.next_power_of_2(D)
    args2 = (part, dw_out, N_C, D, n_split)
    kw2 = {"BLOCK_D": block_d2, "num_warps": 4}
    key2 = (
        "ar_dw_s2",
        bk_c.device.index,
        _ptr_align_mask(part, dw_out),
        _int_spec_tag(N_C),
        _int_spec_tag(D),
        _int_spec_tag(n_split),
        block_d2,
    )
    _fast_triton_launch(_attnres_dw_stage2_kernel, key2, (_ceil_div(D, block_d2), N_C), args2, kw2, bk_c.device)
    return dw_out


def _launch_source_db_bwd_chunk(
    b_k: torch.Tensor,
    r_k: torch.Tensor,
    w_act: torch.Tensor,
    dS_act: torch.Tensor,
    s_act: torch.Tensor,
    alpha_act: torch.Tensor | None,
    dh_list: Sequence[torch.Tensor | None],
    reg_stride_mask: int,
    *,
    init_db: torch.Tensor | None = None,
    grad_r: torch.Tensor | None = None,
    L_tok: int = 0,
    R_prefix: int = 0,
) -> torch.Tensor:
    N_C = int(w_act.shape[0])
    assert 0 <= N_C <= MAX_ATTNRES_SOURCES
    bk_c, M, D, L_b, R_b = _extract_spatial_layout(b_k)
    b_strided = R_b > 0
    rk_c = r_k.to(dtype=torch.float32).contiguous()

    has_val = alpha_act is not None
    has_init = init_db is not None
    has_gr = grad_r is not None

    dh_valid_mask = 0
    dh_padded: list[torch.Tensor] = []
    for c in range(MAX_ATTNRES_SOURCES):
        if has_val and c < N_C and dh_list[c] is not None:
            dh_valid_mask |= 1 << c
            dh_padded.append(dh_list[c].contiguous())  # type: ignore[union-attr]
        else:
            dh_padded.append(bk_c)

    w_c = w_act.to(dtype=torch.float32).contiguous() if N_C > 0 else rk_c
    dS_c = dS_act.to(dtype=torch.float32).contiguous() if N_C > 0 else rk_c
    s_c = s_act.to(dtype=torch.float32).contiguous() if N_C > 0 else rk_c
    a_c = alpha_act.to(dtype=torch.float32).contiguous() if (has_val and N_C > 0) else rk_c
    init_c = init_db.contiguous() if has_init else bk_c
    gr_c = grad_r.to(dtype=torch.float32).contiguous() if has_gr else rk_c
    db_out = torch.empty((M, D), device=bk_c.device, dtype=bk_c.dtype)

    block_m = 4 if (bk_c.dtype == torch.float32) else 8
    block_d = 128 if D >= 128 else triton.next_power_of_2(D)
    nw = 4
    L_eff = int(L_tok) if reg_stride_mask != 0 else M
    dh_dtypes = tuple(dh_padded[c].dtype for c in range(N_C))

    args = (
        bk_c, rk_c, w_c, dS_c, s_c, a_c, init_c, gr_c, db_out,
        *dh_padded,
        M, D, L_eff, R_prefix if reg_stride_mask != 0 else 0, L_b, R_b,
    )
    kw = {
        "N_C": N_C,
        "BLOCK_M": block_m,
        "BLOCK_D": block_d,
        "HAS_VAL_GATHER": has_val,
        "HAS_INIT_DB": has_init,
        "HAS_GRAD_R": has_gr,
        "DH_VALID_MASK": dh_valid_mask,
        "REG_STRIDE_MASK": reg_stride_mask,
        "B_STRIDED": b_strided,
        "num_warps": nw,
    }
    key = (
        "ar_src_db",
        bk_c.device.index,
        bk_c.dtype,
        init_c.dtype,
        db_out.dtype,
        dh_dtypes,
        _ptr_align_mask(bk_c, rk_c, w_c, dS_c, s_c, a_c, init_c, gr_c, db_out, *dh_padded),
        _int_spec_tag(M),
        _int_spec_tag(D),
        _int_spec_tag(L_eff),
        _int_spec_tag(R_prefix if reg_stride_mask != 0 else 0),
        _int_spec_tag(L_b),
        _int_spec_tag(R_b),
        N_C,
        block_m,
        block_d,
        has_val,
        has_init,
        has_gr,
        dh_valid_mask,
        reg_stride_mask,
        b_strided,
        nw,
    )
    _fast_triton_launch(
        _attnres_source_db_bwd_kernel,
        key,
        (_ceil_div(D, block_d), _ceil_div(M, block_m)),
        args,
        kw,
        bk_c.device,
    )
    return db_out


def _launch_source_db_pair_bwd(
    b_a: torch.Tensor,
    r_a: torch.Tensor,
    dS_a: torch.Tensor,
    s_a: torch.Tensor,
    alpha_a: torch.Tensor,
    b_b: torch.Tensor,
    r_b: torch.Tensor,
    dS_b: torch.Tensor,
    s_b: torch.Tensor,
    alpha_b: torch.Tensor,
    w_act: torch.Tensor,
    dh_list: Sequence[torch.Tensor | None],
    reg_flags: Sequence[bool],
    *,
    L_tok: int = 0,
    R_prefix: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Astra §3.3 paired same-consumer `K5b` (`N_C <= 18`): reads each `dh_c` & `w_c` ONCE for BOTH slots!"""
    N_C = int(w_act.shape[0])
    assert 1 <= N_C <= MAX_ATTNRES_SOURCES
    ba_c, M, D, L_ba, R_ba = _extract_spatial_layout(b_a)
    bb_c, _, _, L_bb, R_bb = _extract_spatial_layout(b_b)
    ba_strided = R_ba > 0
    bb_strided = R_bb > 0

    ra_c = r_a.to(dtype=torch.float32).contiguous()
    rb_c = r_b.to(dtype=torch.float32).contiguous()
    dSa_c = dS_a.to(dtype=torch.float32).contiguous()
    dSb_c = dS_b.to(dtype=torch.float32).contiguous()
    sa_c = s_a.to(dtype=torch.float32).contiguous()
    sb_c = s_b.to(dtype=torch.float32).contiguous()
    aa_c = alpha_a.to(dtype=torch.float32).contiguous()
    ab_c = alpha_b.to(dtype=torch.float32).contiguous()
    w_c = w_act.to(dtype=torch.float32).contiguous()

    dba_out = torch.empty((M, D), device=ba_c.device, dtype=ba_c.dtype)
    dbb_out = torch.empty((M, D), device=bb_c.device, dtype=bb_c.dtype)

    dh_valid_mask = 0
    reg_stride_mask = 0
    dh_padded: list[torch.Tensor] = []
    for c in range(MAX_ATTNRES_SOURCES):
        if c < N_C and dh_list[c] is not None:
            dh_valid_mask |= 1 << c
            if reg_flags[c]:
                reg_stride_mask |= 1 << c
            dh_padded.append(dh_list[c].contiguous())  # type: ignore[union-attr]
        else:
            dh_padded.append(ba_c)

    block_m = 4 if (ba_c.dtype == torch.float32) else 8
    block_d = 128 if D >= 128 else triton.next_power_of_2(D)
    nw = 4
    L_eff = int(L_tok) if reg_stride_mask != 0 else M
    dh_dtypes = tuple(dh_padded[c].dtype for c in range(N_C))

    args = (
        ba_c, ra_c, dSa_c, sa_c, aa_c, dba_out,
        bb_c, rb_c, dSb_c, sb_c, ab_c, dbb_out,
        w_c, *dh_padded,
        M, D, L_eff, R_prefix if reg_stride_mask != 0 else 0, L_ba, R_ba, L_bb, R_bb,
    )
    kw = {
        "N_C": N_C,
        "BLOCK_M": block_m,
        "BLOCK_D": block_d,
        "DH_VALID_MASK": dh_valid_mask,
        "REG_STRIDE_MASK": reg_stride_mask,
        "BA_STRIDED": ba_strided,
        "BB_STRIDED": bb_strided,
        "num_warps": nw,
    }
    key = (
        "ar_src_db_pair",
        ba_c.device.index,
        ba_c.dtype,
        bb_c.dtype,
        dba_out.dtype,
        dbb_out.dtype,
        dh_dtypes,
        _ptr_align_mask(
            ba_c, ra_c, dSa_c, sa_c, aa_c, dba_out,
            bb_c, rb_c, dSb_c, sb_c, ab_c, dbb_out,
            w_c, *dh_padded,
        ),
        _int_spec_tag(M),
        _int_spec_tag(D),
        _int_spec_tag(L_eff),
        _int_spec_tag(R_prefix if reg_stride_mask != 0 else 0),
        _int_spec_tag(L_ba),
        _int_spec_tag(R_ba),
        _int_spec_tag(L_bb),
        _int_spec_tag(R_bb),
        N_C,
        block_m,
        block_d,
        dh_valid_mask,
        reg_stride_mask,
        ba_strided,
        bb_strided,
        nw,
    )
    _fast_triton_launch(
        _attnres_source_db_pair_bwd_kernel,
        key,
        (_ceil_div(D, block_d), _ceil_div(M, block_m)),
        args,
        kw,
        ba_c.device,
    )
    return dba_out, dbb_out


def _launch_source_gather_bwd(
    b_k: torch.Tensor,
    r_k: torch.Tensor,
    w_act: torch.Tensor,
    dS_act: torch.Tensor,
    s_act: torch.Tensor,
    alpha_act: torch.Tensor | None,
    dh_list: Sequence[torch.Tensor | None],
    reg_flags: Sequence[bool],
    *,
    init_db: torch.Tensor | None = None,
    grad_r: torch.Tensor | None = None,
    L_tok: int = 0,
    R_prefix: int = 0,
    need_db: bool = True,
    need_dw: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Full per-source backward (supports arbitrary `N_C` by linear chunking in blocks of `<= 18`)."""
    N_C = int(w_act.shape[0])
    db_out: torch.Tensor | None = None
    if need_db:
        if N_C == 0:
            db_out = _launch_source_db_bwd_chunk(
                b_k, r_k, w_act, dS_act, s_act, None, [], 0,
                init_db=init_db, grad_r=grad_r, L_tok=L_tok, R_prefix=R_prefix,
            )
        else:
            acc = init_db
            for start in range(0, N_C, MAX_ATTNRES_SOURCES):
                end = min(N_C, start + MAX_ATTNRES_SOURCES)
                sub_dh = dh_list[start:end] if alpha_act is not None else []
                sub_mask = 0
                if alpha_act is not None:
                    for idx_local, is_reg in enumerate(reg_flags[start:end]):
                        if is_reg:
                            sub_mask |= 1 << idx_local
                acc = _launch_source_db_bwd_chunk(
                    b_k,
                    r_k,
                    w_act[start:end],
                    dS_act[start:end],
                    s_act[start:end],
                    alpha_act[start:end] if alpha_act is not None else None,
                    sub_dh,
                    sub_mask,
                    init_db=acc,
                    grad_r=grad_r if start == 0 else None,
                    L_tok=L_tok,
                    R_prefix=R_prefix,
                )
            db_out = acc

    dw_out: torch.Tensor | None = None
    if need_dw:
        dw_out = _launch_dw_deterministic(dS_act, r_k, b_k)
    return db_out, dw_out


def _launch_p1_bwd_val(
    alpha: torch.Tensor,
    dh_list: Sequence[torch.Tensor | None],
    k_idx: int,
    K: int,
    out_dtype: torch.dtype,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    S_Q = len(dh_list)
    first_dh = next(t for t in dh_list if t is not None)
    M, D = int(first_dh.shape[0]), int(first_dh.shape[1])
    dh_active_mask = 0
    dh_args: list[torch.Tensor] = []
    for s in range(4):
        if s < S_Q and dh_list[s] is not None:
            dh_active_mask |= 1 << s
            dh_args.append(dh_list[s].contiguous())  # type: ignore[union-attr]
        else:
            dh_args.append(first_dh)
    alpha_c = alpha.to(dtype=torch.float32).contiguous()
    db_out = out if (out is not None and out.is_contiguous() and out.dtype == out_dtype) else torch.empty((M, D), device=first_dh.device, dtype=out_dtype)
    block_m = 4
    block_d = 256 if D >= 256 else triton.next_power_of_2(D)
    dh_dtypes = tuple(dh_args[s].dtype for s in range(4))
    args = (alpha_c, dh_args[0], dh_args[1], dh_args[2], dh_args[3], db_out, k_idx, M, D)
    kw = {
        "K": K,
        "S_Q": S_Q,
        "BLOCK_M": block_m,
        "BLOCK_D": block_d,
        "DH_ACTIVE_MASK": dh_active_mask,
        "num_warps": 4,
    }
    key = (
        "ar_p1_bwd_val",
        first_dh.device.index,
        db_out.dtype,
        dh_dtypes,
        _ptr_align_mask(alpha_c, dh_args[0], dh_args[1], dh_args[2], dh_args[3], db_out),
        _int_spec_tag(k_idx),
        _int_spec_tag(M),
        _int_spec_tag(D),
        K,
        S_Q,
        block_m,
        block_d,
        dh_active_mask,
    )
    _fast_triton_launch(
        _attnres_p1_bwd_val_kernel,
        key,
        (_ceil_div(M, block_m), _ceil_div(D, block_d)),
        args,
        kw,
        first_dh.device,
    )
    return db_out


def _launch_readout_bwd_norm(
    dy0: torch.Tensor | None,
    h0: torch.Tensor,
    rstd0: torch.Tensor,
    w0: torch.Tensor | None,
    norm0_mode: int,
    dy1: torch.Tensor | None,
    h1: torch.Tensor | None,
    rstd1: torch.Tensor | None,
    w1: torch.Tensor | None,
    has_q1: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    ref_t = dy0 if dy0 is not None else dy1
    assert ref_t is not None
    M, D = int(ref_t.shape[0]), int(ref_t.shape[1])
    need_q0 = dy0 is not None and norm0_mode > 0
    need_q1 = has_q1 and dy1 is not None

    dh0: torch.Tensor | None = dy0 if (dy0 is not None and norm0_mode == 0) else None
    dw0: torch.Tensor | None = None
    dh1: torch.Tensor | None = None
    dw1: torch.Tensor | None = None

    if not (need_q0 or need_q1):
        return dh0, dw0, dh1, dw1

    block_d = triton.next_power_of_2(D)
    block_m = 1 if block_d >= 4096 else (2 if block_d >= 2048 else 4)
    nw = 8 if block_d >= 2048 else 4
    n_ctas = min(592, max(1, _ceil_div(M, block_m)))

    if need_q0:
        h0_c, _, _, L_h0, R_h0 = _extract_spatial_layout(h0)
        h0_strided = R_h0 > 0
    else:
        h0_c, L_h0, R_h0, h0_strided = ref_t, M, 0, False

    if need_q1 and h1 is not None:
        h1_c, _, _, L_h1, R_h1 = _extract_spatial_layout(h1)
        h1_strided = R_h1 > 0
        if h0_strided and h1_strided and (L_h1 != L_h0 or R_h1 != R_h0):
            h1_c = h1_c.contiguous().view(M, D)
            h1_strided = False
        elif h1_strided and not h0_strided:
            L_h0, R_h0 = L_h1, R_h1
    else:
        h1_c, h1_strided = ref_t, False

    dy0_c = dy0.contiguous() if need_q0 else ref_t
    r0_c = rstd0.contiguous() if need_q0 else ref_t
    w0_c = w0.contiguous() if (need_q0 and norm0_mode == 2 and w0 is not None) else ref_t
    dh0_out = torch.empty((M, D), device=ref_t.device, dtype=ref_t.dtype) if need_q0 else ref_t
    dw0_part = torch.empty((n_ctas, D), device=ref_t.device, dtype=torch.float32) if (need_q0 and norm0_mode == 2) else r0_c

    dy1_c = dy1.contiguous() if need_q1 else ref_t
    r1_c = rstd1.contiguous() if (need_q1 and rstd1 is not None) else ref_t
    w1_c = w1.contiguous() if (need_q1 and w1 is not None) else ref_t
    dh1_out = torch.empty((M, D), device=ref_t.device, dtype=ref_t.dtype) if need_q1 else ref_t
    dw1_part = torch.empty((n_ctas, D), device=ref_t.device, dtype=torch.float32) if need_q1 else dw0_part

    args = (
        dy0_c, h0_c, r0_c, w0_c, dh0_out, dw0_part,
        dy1_c, h1_c, r1_c, w1_c, dh1_out, dw1_part,
        M, n_ctas, L_h0, R_h0,
    )
    kw = {
        "D": D,
        "BLOCK_M": block_m,
        "BLOCK_D": block_d,
        "NORM0_MODE": int(norm0_mode),
        "HAS_Q1": bool(has_q1),
        "NEED_Q0": bool(need_q0),
        "NEED_Q1": bool(need_q1),
        "H0_STRIDED": h0_strided,
        "H1_STRIDED": h1_strided,
        "num_warps": nw,
    }
    key = (
        "ar_ro_bwd_rn",
        ref_t.device.index,
        dy0_c.dtype,
        h0_c.dtype,
        w0_c.dtype,
        dh0_out.dtype,
        dy1_c.dtype,
        h1_c.dtype,
        w1_c.dtype,
        dh1_out.dtype,
        _ptr_align_mask(
            dy0_c, h0_c, r0_c, w0_c, dh0_out, dw0_part,
            dy1_c, h1_c, r1_c, w1_c, dh1_out, dw1_part,
        ),
        _int_spec_tag(M),
        _int_spec_tag(n_ctas),
        _int_spec_tag(L_h0),
        _int_spec_tag(R_h0),
        D,
        block_m,
        block_d,
        int(norm0_mode),
        bool(has_q1),
        bool(need_q0),
        bool(need_q1),
        h0_strided,
        h1_strided,
        nw,
    )
    _fast_triton_launch(_attnres_readout_bwd_norm_kernel, key, (n_ctas,), args, kw, ref_t.device)

    if need_q0:
        dh0 = dh0_out
    if need_q1:
        dh1 = dh1_out

    if need_q0 and norm0_mode == 2 and need_q1:
        assert w0 is not None and w1 is not None
        dw0, dw1 = _launch_reduce_partial_d(dw0_part, w0.dtype, dw1_part, w1.dtype)
    elif need_q0 and norm0_mode == 2:
        assert w0 is not None
        dw0, _ = _launch_reduce_partial_d(dw0_part, w0.dtype)
    elif need_q1:
        assert w1 is not None
        dw1, _ = _launch_reduce_partial_d(dw1_part, w1.dtype)
    return dh0, dw0, dh1, dw1


# =============================================================================
# 4. Pure-PyTorch Exact Backward Helpers (CPU + FP64 Gradcheck Parity)
# =============================================================================


def _p2_rmsnorm_bwd_ref(
    dy: torch.Tensor,
    h_save: torch.Tensor | None,
    rstd: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    regs: torch.Tensor | None,
    h_p1: torch.Tensor,
    p: torch.Tensor,
    w_q: torch.Tensor,
    alpha_p: torch.Tensor,
    one_m_a: torch.Tensor,
    r_p: torch.Tensor,
    s_p: torch.Tensor,
    *,
    has_norm: bool,
    has_regs: bool,
    norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    acc_dt = _acc_dtype_for(h_p1)
    M, D = int(h_p1.shape[0]), int(h_p1.shape[1])
    d_regs: torch.Tensor | None = None
    d_nw: torch.Tensor | None = None

    if has_regs:
        assert regs is not None
        B_eff, R_prefix = int(regs.shape[0]), int(regs.shape[1])
        dy_3d = dy.view(B_eff, R_prefix + M // B_eff, D)
        dy_regs = dy_3d[:, :R_prefix, :].to(dtype=acc_dt)
        dy_sp = dy_3d[:, R_prefix:, :].reshape(M, D).to(dtype=acc_dt)
    else:
        dy_regs = None
        dy_sp = dy.reshape(M, D).to(dtype=acc_dt)

    if has_norm:
        assert norm_weight is not None
        nw_acc = norm_weight.to(dtype=acc_dt)
        if h_save is not None and h_save.numel() > 0:
            h_acc = h_save.to(dtype=acc_dt)
        else:
            h_acc = (
                one_m_a.to(dtype=acc_dt).unsqueeze(-1) * h_p1.to(dtype=acc_dt)
                + alpha_p.to(dtype=acc_dt).unsqueeze(-1) * _spatial_to_2d(p).to(dtype=h_p1.dtype).to(dtype=acc_dt)
            ).to(dtype=h_p1.dtype).to(dtype=acc_dt)
        rstd_sp = (
            torch.rsqrt(h_acc.square().mean(dim=-1) + norm_eps)
            if rstd is None
            else (
                rstd.view(int(regs.shape[0]), -1)[:, int(regs.shape[1]):].reshape(M).to(dtype=acc_dt)
                if has_regs and regs is not None
                else rstd.to(dtype=acc_dt)
            )
        )
        xhat_sp = h_acc * rstd_sp.unsqueeze(-1)
        wdy_sp = dy_sp * nw_acc.unsqueeze(0)
        c_sp = (wdy_sp * xhat_sp).mean(dim=-1, keepdim=True)
        dh = (wdy_sp - xhat_sp * c_sp) * rstd_sp.unsqueeze(-1)
        d_nw_acc = (dy_sp * xhat_sp).sum(dim=0)

        if has_regs and regs is not None and dy_regs is not None:
            regs_acc = regs.to(dtype=h_p1.dtype).to(dtype=acc_dt)
            rstd_r = torch.rsqrt(regs_acc.square().mean(dim=-1, keepdim=True) + norm_eps)
            xhat_r = regs_acc * rstd_r
            wdy_r = dy_regs * nw_acc.view(1, 1, D)
            c_r = (wdy_r * xhat_r).mean(dim=-1, keepdim=True)
            d_regs = ((wdy_r - xhat_r * c_r) * rstd_r).to(dtype=regs.dtype)
            d_nw_acc = d_nw_acc + (dy_regs * xhat_r).sum(dim=(0, 1))
        d_nw = d_nw_acc.to(dtype=norm_weight.dtype)
    else:
        dh = dy_sp
        if has_regs and regs is not None and dy_regs is not None:
            d_regs = dy_regs.to(dtype=regs.dtype).clone()

    h1_acc = h_p1.to(dtype=acc_dt)
    p_acc = _spatial_to_2d(p).to(dtype=h_p1.dtype).to(dtype=acc_dt)
    w_acc = w_q.to(dtype=acc_dt)
    ap = alpha_p.to(dtype=acc_dt)
    oma = one_m_a.to(dtype=acc_dt)
    rp = r_p.to(dtype=acc_dt)
    sp = s_p.to(dtype=acc_dt)

    g1 = (dh * h1_acc).sum(dim=-1)
    gp = (dh * p_acc).sum(dim=-1)
    ds_p = ap * oma * (gp - g1)
    dL_p1 = (-ds_p).to(dtype=acc_dt)
    dh_p1 = (oma.unsqueeze(-1) * dh).to(dtype=h_p1.dtype)
    coeff_w = rp * ds_p
    coeff_p = -(rp * rp / float(D)) * ds_p * sp
    dp = (ap.unsqueeze(-1) * dh + coeff_w.unsqueeze(-1) * w_acc.unsqueeze(0) + coeff_p.unsqueeze(-1) * p_acc).to(dtype=p.dtype)
    dw_q = (coeff_w.unsqueeze(-1) * p_acc).sum(dim=0).to(dtype=w_q.dtype)
    return dh_p1, dL_p1, dp, dw_q, d_nw, d_regs


def _source_bwd_ref(
    b_k: torch.Tensor,
    r_k: torch.Tensor,
    w_act: torch.Tensor,
    dS_act: torch.Tensor,
    s_act: torch.Tensor,
    alpha_act: torch.Tensor | None,
    dh_list: Sequence[torch.Tensor | None],
    reg_flags: Sequence[bool],
    *,
    init_db: torch.Tensor | None = None,
    grad_r: torch.Tensor | None = None,
    B: int = 1,
    L_tok: int = 0,
    R_prefix: int = 0,
    need_db: bool = True,
    need_dw: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    bk_2d = _spatial_to_2d(b_k)
    acc_dt = _acc_dtype_for(bk_2d)
    M, D = int(bk_2d.shape[0]), int(bk_2d.shape[1])
    N_C = int(w_act.shape[0])
    bk_acc = bk_2d.to(dtype=acc_dt)
    rk_acc = r_k.to(dtype=acc_dt)

    db_out: torch.Tensor | None = None
    if need_db:
        db_acc = init_db.to(dtype=acc_dt).clone() if init_db is not None else torch.zeros_like(bk_acc)
        if N_C > 0:
            dS_acc = dS_act.to(dtype=acc_dt)  # [N_C, M]
            s_acc = s_act.to(dtype=acc_dt)    # [N_C, M]
            w_acc = w_act.to(dtype=acc_dt)    # [N_C, D]
            w_sum = torch.matmul(dS_acc.t(), w_acc)  # [M, D]
            s_dot = (dS_acc * s_acc).sum(dim=0)      # [M]
            db_acc = db_acc + rk_acc.unsqueeze(-1) * w_sum - ((rk_acc * rk_acc / float(D)) * s_dot).unsqueeze(-1) * bk_acc
            if alpha_act is not None:
                a_acc = alpha_act.to(dtype=acc_dt)
                for c in range(N_C):
                    dh_c = dh_list[c]
                    if dh_c is not None:
                        if reg_flags[c]:
                            l_eff = M // B if L_tok <= 0 else L_tok
                            dh_sp = dh_c.view(B, R_prefix + l_eff, D)[:, R_prefix:, :].reshape(M, D).to(dtype=acc_dt)
                        else:
                            dh_sp = dh_c.reshape(M, D).to(dtype=acc_dt)
                        db_acc = db_acc + a_acc[c].unsqueeze(-1) * dh_sp
        if grad_r is not None:
            gr_acc = grad_r.to(dtype=acc_dt)
            db_acc = db_acc - ((rk_acc * rk_acc * rk_acc / float(D)) * gr_acc).unsqueeze(-1) * bk_acc
        db_out = db_acc.to(dtype=b_k.dtype)

    dw_out: torch.Tensor | None = None
    if need_dw:
        if N_C == 0:
            dw_out = bk_acc.new_empty((0, D))
        else:
            dS_acc = dS_act.to(dtype=acc_dt)
            dw_out = torch.matmul(dS_acc * rk_acc.unsqueeze(0), bk_acc).to(dtype=w_act.dtype)
    return db_out, dw_out


# =============================================================================
# 5. Public `second_opt::attnres_*` Pure-Functional Custom Ops (`torch.compile`)
# =============================================================================


@torch.library.custom_op("second_opt::attnres_commit", mutates_args=())
def _attnres_commit_op(
    a: torch.Tensor,
    c: torch.Tensor | None,
    w_rem: torch.Tensor,
    eps_ar: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _can_use_triton_tensor(a):
        return _launch_commit_fwd(a, c, w_rem, float(eps_ar))
    b_out, r_out, S_out = attnres_commit_ref(a, c, w_rem, eps=float(eps_ar))
    if c is None:
        b_out = b_out.clone()
    return b_out, r_out, S_out


@_attnres_commit_op.register_fake
def _(
    a: torch.Tensor,
    c: torch.Tensor | None,
    w_rem: torch.Tensor,
    eps_ar: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M, D = a.shape
    Q_rem = w_rem.shape[0]
    acc_dt = _acc_dtype_for(a)
    return (
        torch.empty((M, D), device=a.device, dtype=a.dtype),
        torch.empty((M,), device=a.device, dtype=acc_dt),
        torch.empty((Q_rem, M), device=a.device, dtype=acc_dt),
    )


def _attnres_commit_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    a, c, w_rem, eps_ar = inputs
    b_out, r_out, s_out = output
    ctx.save_for_backward(b_out, r_out, s_out, w_rem)
    ctx.has_c = c is not None
    ctx.a_dtype = a.dtype
    ctx.c_dtype = c.dtype if c is not None else a.dtype
    ctx.w_dtype = w_rem.dtype


@torch.library.custom_op("second_opt::attnres_commit_bwd", mutates_args=())
def _attnres_commit_bwd_op(
    b_out: torch.Tensor,
    r_out: torch.Tensor,
    s_out: torch.Tensor,
    w_rem: torch.Tensor,
    grad_b: torch.Tensor | None,
    grad_r: torch.Tensor | None,
    grad_S: torch.Tensor | None,
    need_db: bool,
    need_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    Q_rem = int(w_rem.shape[0])
    M, D = int(b_out.shape[0]), int(b_out.shape[1])
    dS = s_out.new_zeros((Q_rem, M)) if grad_S is None else grad_S
    if _can_use_triton_tensor(b_out):
        db, dw = _launch_source_gather_bwd(
            b_out, r_out, w_rem, dS, s_out, None, [], [],
            init_db=grad_b, grad_r=grad_r, need_db=bool(need_db), need_dw=bool(need_dw),
        )
    else:
        db, dw = _source_bwd_ref(
            b_out, r_out, w_rem, dS, s_out, None, [], [],
            init_db=grad_b, grad_r=grad_r, need_db=bool(need_db), need_dw=bool(need_dw),
        )
    db_t = db if db is not None else b_out.new_empty((0, D))
    dw_t = dw if dw is not None else w_rem.new_empty((0, D))
    return db_t, dw_t


@_attnres_commit_bwd_op.register_fake
def _(
    b_out: torch.Tensor,
    r_out: torch.Tensor,
    s_out: torch.Tensor,
    w_rem: torch.Tensor,
    grad_b: torch.Tensor | None,
    grad_r: torch.Tensor | None,
    grad_S: torch.Tensor | None,
    need_db: bool,
    need_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, D = b_out.shape
    Q_rem = w_rem.shape[0]
    db_t = torch.empty((M, D), device=b_out.device, dtype=b_out.dtype) if need_db else torch.empty((0, D), device=b_out.device, dtype=b_out.dtype)
    dw_t = torch.empty((Q_rem, D), device=w_rem.device, dtype=w_rem.dtype) if need_dw else torch.empty((0, D), device=w_rem.device, dtype=w_rem.dtype)
    return db_t, dw_t


def _attnres_commit_bwd(
    ctx: Any,
    grad_b: torch.Tensor | None,
    grad_r: torch.Tensor | None,
    grad_S: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
    b_out, r_out, s_out, w_rem = ctx.saved_tensors
    need_a = bool(ctx.needs_input_grad[0])
    need_c = bool(ctx.has_c and ctx.needs_input_grad[1])
    need_w = bool(ctx.needs_input_grad[2])
    need_db = need_a or need_c
    if not (need_db or need_w):
        return None, None, None, None

    db, dw = _attnres_commit_bwd_op(b_out, r_out, s_out, w_rem, grad_b, grad_r, grad_S, need_db, need_w)
    da = db.to(dtype=ctx.a_dtype) if need_a else None
    dc = db.to(dtype=ctx.c_dtype) if need_c else None
    dw_out = dw.to(dtype=ctx.w_dtype) if need_w else None
    return da, dc, dw_out, None


_attnres_commit_op.register_autograd(_attnres_commit_bwd, setup_context=_attnres_commit_setup_context)


@torch.library.custom_op("second_opt::attnres_gather", mutates_args=())
def _attnres_gather_op(
    S_blk: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor | None,
    b2: torch.Tensor | None,
    b3: torch.Tensor | None,
    b4: torch.Tensor | None,
    b5: torch.Tensor | None,
    b6: torch.Tensor | None,
    b7: torch.Tensor | None,
    b8: torch.Tensor | None,
    b9: torch.Tensor | None,
    b10: torch.Tensor | None,
    b11: torch.Tensor | None,
    b12: torch.Tensor | None,
    b13: torch.Tensor | None,
    b14: torch.Tensor | None,
    b15: torch.Tensor | None,
    b16: torch.Tensor | None,
    b17: torch.Tensor | None,
    num_sources: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    all_b = (b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17)
    sources = [all_b[i] for i in range(int(num_sources))]
    assert all(s is not None for s in sources)
    K = len(sources)
    S_Q = int(S_blk.shape[0])
    if K == 1:
        b0_c = b0.contiguous()
        h_out = b0_c.unsqueeze(0).expand(S_Q, b0_c.shape[0], b0_c.shape[1]).clone()
        L_out = S_blk[:, 0, :].clone()
        alpha_out = torch.ones((S_Q, 1, b0_c.shape[0]), device=b0.device, dtype=S_blk.dtype)
        return h_out, L_out, alpha_out
    if _can_use_triton_tensor(b0) and S_Q <= MAX_ATTNRES_BATCH_Q:
        h_list, L_out, alpha_out = _launch_phase1_gather_fwd(sources, S_blk, store_alpha=True)  # type: ignore[arg-type]
        return torch.stack(h_list, dim=0), L_out, alpha_out
    return attnres_gather_ref(sources, S_blk)  # type: ignore[arg-type]


@_attnres_gather_op.register_fake
def _(
    S_blk: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor | None,
    b2: torch.Tensor | None,
    b3: torch.Tensor | None,
    b4: torch.Tensor | None,
    b5: torch.Tensor | None,
    b6: torch.Tensor | None,
    b7: torch.Tensor | None,
    b8: torch.Tensor | None,
    b9: torch.Tensor | None,
    b10: torch.Tensor | None,
    b11: torch.Tensor | None,
    b12: torch.Tensor | None,
    b13: torch.Tensor | None,
    b14: torch.Tensor | None,
    b15: torch.Tensor | None,
    b16: torch.Tensor | None,
    b17: torch.Tensor | None,
    num_sources: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    S_Q, K, M = S_blk.shape
    D = b0.shape[1]
    acc_dt = _acc_dtype_for(b0)
    return (
        torch.empty((S_Q, M, D), device=b0.device, dtype=b0.dtype),
        torch.empty((S_Q, M), device=b0.device, dtype=acc_dt),
        torch.empty((S_Q, K, M), device=b0.device, dtype=acc_dt),
    )


def _attnres_gather_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    S_blk = inputs[0]
    num_sources = int(inputs[19])
    sources = [inputs[1 + i] for i in range(num_sources)]
    _h_out, _L_out, alpha_out = output
    # [GB-P2-12] Mark auxiliary non-differentiable output `alpha_out` explicitly.
    ctx.mark_non_differentiable(alpha_out)
    ctx.save_for_backward(alpha_out, *sources)
    ctx.num_sources = num_sources
    ctx.s_dtype = S_blk.dtype
    ctx.b_dtypes = tuple(s.dtype for s in sources)


@torch.library.custom_op("second_opt::attnres_gather_bwd", mutates_args=())
def _attnres_gather_bwd_op(
    alpha: torch.Tensor,
    grad_h: torch.Tensor | None,
    grad_L: torch.Tensor | None,
    b0: torch.Tensor,
    b1: torch.Tensor | None,
    b2: torch.Tensor | None,
    b3: torch.Tensor | None,
    b4: torch.Tensor | None,
    b5: torch.Tensor | None,
    b6: torch.Tensor | None,
    b7: torch.Tensor | None,
    b8: torch.Tensor | None,
    b9: torch.Tensor | None,
    b10: torch.Tensor | None,
    b11: torch.Tensor | None,
    b12: torch.Tensor | None,
    b13: torch.Tensor | None,
    b14: torch.Tensor | None,
    b15: torch.Tensor | None,
    b16: torch.Tensor | None,
    b17: torch.Tensor | None,
    num_sources: int,
    need_dS: bool,
    need_db_mask: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_b = (b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17)
    K = int(num_sources)
    sources = [all_b[i] for i in range(K)]
    assert all(s is not None for s in sources)
    S_Q, _, M = int(alpha.shape[0]), int(alpha.shape[1]), int(alpha.shape[2])
    D = int(b0.shape[1])

    if _can_use_triton_tensor(b0) and S_Q <= MAX_ATTNRES_BATCH_Q:
        dh_list = [grad_h[s] if grad_h is not None else None for s in range(S_Q)]
        dL_list = [grad_L[s] if grad_L is not None else None for s in range(S_Q)]
        dS_out = (
            _launch_p1_bwd_scores(sources, alpha, dh_list, dL_list).to(dtype=alpha.dtype)  # type: ignore[arg-type]
            if need_dS
            else alpha.new_empty((0, K, M))
        )
        if need_db_mask != 0:
            db_stack = torch.empty((K, M, D), device=b0.device, dtype=b0.dtype)
            for k in range(K):
                if (need_db_mask & (1 << k)) != 0:
                    if grad_h is not None:
                        # Direct write into `db_stack[k]` deletes `4.50 GiB` copy traffic at K=18!
                        _launch_p1_bwd_val(alpha, dh_list, k, K, b0.dtype, out=db_stack[k])
                    else:
                        db_stack[k].zero_()
        else:
            db_stack = b0.new_empty((0, M, D))
        return dS_out, db_stack

    acc_dt = _acc_dtype_for(b0)
    a_acc = alpha.to(dtype=acc_dt)
    V = torch.stack([s.to(dtype=acc_dt) for s in sources], dim=0)  # type: ignore[union-attr]
    if grad_h is not None:
        dh_acc = grad_h.to(dtype=acc_dt)
        g = torch.einsum("smd,kmd->skm", dh_acc, V)
        D1 = (a_acc * g).sum(dim=1, keepdim=True)
    else:
        dh_acc = None
        g = a_acc.new_zeros((S_Q, K, M))
        D1 = a_acc.new_zeros((S_Q, 1, M))
    dL_term = grad_L.to(dtype=acc_dt).unsqueeze(1) if grad_L is not None else 0.0
    dS_out = (a_acc * (g - D1 + dL_term)).to(dtype=alpha.dtype) if need_dS else alpha.new_empty((0, K, M))
    if need_db_mask != 0:
        if dh_acc is not None:
            db_stack = torch.einsum("skm,smd->kmd", a_acc, dh_acc).to(dtype=b0.dtype)
        else:
            db_stack = b0.new_zeros((K, M, D))
    else:
        db_stack = b0.new_empty((0, M, D))
    return dS_out, db_stack


@_attnres_gather_bwd_op.register_fake
def _(
    alpha: torch.Tensor,
    grad_h: torch.Tensor | None,
    grad_L: torch.Tensor | None,
    b0: torch.Tensor,
    b1: torch.Tensor | None,
    b2: torch.Tensor | None,
    b3: torch.Tensor | None,
    b4: torch.Tensor | None,
    b5: torch.Tensor | None,
    b6: torch.Tensor | None,
    b7: torch.Tensor | None,
    b8: torch.Tensor | None,
    b9: torch.Tensor | None,
    b10: torch.Tensor | None,
    b11: torch.Tensor | None,
    b12: torch.Tensor | None,
    b13: torch.Tensor | None,
    b14: torch.Tensor | None,
    b15: torch.Tensor | None,
    b16: torch.Tensor | None,
    b17: torch.Tensor | None,
    num_sources: int,
    need_dS: bool,
    need_db_mask: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    S_Q, K, M = alpha.shape
    D = b0.shape[1]
    dS_out = torch.empty((S_Q, K, M), device=alpha.device, dtype=alpha.dtype) if need_dS else torch.empty((0, K, M), device=alpha.device, dtype=alpha.dtype)
    db_stack = torch.empty((K, M, D), device=b0.device, dtype=b0.dtype) if need_db_mask != 0 else torch.empty((0, M, D), device=b0.device, dtype=b0.dtype)
    return dS_out, db_stack


def _attnres_gather_bwd(
    ctx: Any,
    grad_h: torch.Tensor | None,
    grad_L: torch.Tensor | None,
    _grad_alpha: torch.Tensor | None,
):
    saved = ctx.saved_tensors
    alpha = saved[0]
    sources = list(saved[1:])
    K = ctx.num_sources
    S_Q = alpha.shape[0]
    M = alpha.shape[2]

    need_dS = bool(ctx.needs_input_grad[0])
    need_b = [bool(ctx.needs_input_grad[1 + k]) for k in range(K)]
    if not (need_dS or any(need_b)):
        return (None,) * 20

    if K == 1:
        dS = (
            grad_L.unsqueeze(1).to(dtype=ctx.s_dtype)
            if (need_dS and grad_L is not None)
            else (alpha.new_zeros((S_Q, 1, M), dtype=ctx.s_dtype) if need_dS else None)
        )
        db0 = (
            grad_h.sum(dim=0).to(dtype=ctx.b_dtypes[0])
            if (need_b[0] and grad_h is not None)
            else (torch.zeros_like(sources[0]) if need_b[0] else None)
        )
        return (dS, db0) + (None,) * 18

    need_db_mask = 0
    for k in range(K):
        if need_b[k]:
            need_db_mask |= 1 << k
    b_slots: list[torch.Tensor | None] = list(sources) + [None] * (MAX_ATTNRES_SOURCES - K)
    dS_raw, db_stack = _attnres_gather_bwd_op(alpha, grad_h, grad_L, *b_slots, K, need_dS, need_db_mask)
    dS_out = dS_raw.to(dtype=ctx.s_dtype) if need_dS else None
    db_list: list[torch.Tensor | None] = [
        db_stack[k].to(dtype=ctx.b_dtypes[k]) if need_b[k] else None for k in range(K)
    ]
    while len(db_list) < MAX_ATTNRES_SOURCES:
        db_list.append(None)
    return (dS_out, *db_list, None)


_attnres_gather_op.register_autograd(_attnres_gather_bwd, setup_context=_attnres_gather_setup_context)


@torch.library.custom_op("second_opt::attnres_merge_norm", mutates_args=())
def _attnres_merge_norm_op(
    h_p1: torch.Tensor,
    L_p1: torch.Tensor,
    p: torch.Tensor,
    w_q: torch.Tensor,
    norm_weight: torch.Tensor | None,
    regs: torch.Tensor | None,
    eps_ar: float,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    has_norm = norm_weight is not None
    has_regs = regs is not None
    if _can_use_triton_tensor(h_p1):
        B_eff = int(regs.shape[0]) if has_regs and regs is not None else 1
        L_tok = int(h_p1.shape[0] // B_eff) if has_regs else int(h_p1.shape[0])
        out, h_save, rstd_out, alpha_p, one_m_a, r_p, s_p, _, _ = _launch_p2_rmsnorm_fwd(
            h_p1,
            L_p1,
            p,
            w_q,
            norm_weight=norm_weight,
            regs=regs,
            eps_ar=float(eps_ar),
            norm_eps=float(norm_eps),
            L_tok=L_tok,
            out_mode=1 if has_norm else 0,
            save_bwd=True,
            write_h_save=False,
        )
        return out, h_save, rstd_out, alpha_p, one_m_a, r_p, s_p

    # Pure-PyTorch exact FP32/FP64 path
    acc_dt = _acc_dtype_for(h_p1)
    h1_acc = h_p1.to(dtype=acc_dt)
    p_acc = _spatial_to_2d(p).to(dtype=h_p1.dtype).to(dtype=acc_dt)
    L1_acc = L_p1.to(dtype=acc_dt)
    w_acc = w_q.to(dtype=acc_dt)
    r_p = torch.rsqrt(p_acc.square().mean(dim=-1) + float(eps_ar))
    s_p = r_p * torch.sum(p_acc * w_acc.unsqueeze(0), dim=-1)
    delta = s_p - L1_acc
    alpha_p = torch.sigmoid(delta)
    one_m_a = torch.sigmoid(-delta)
    h_spatial = (one_m_a.unsqueeze(-1) * h1_acc + alpha_p.unsqueeze(-1) * p_acc).to(dtype=h_p1.dtype)
    if has_regs and regs is not None:
        B_eff = int(regs.shape[0])
        R_prefix = int(regs.shape[1])
        L_tok = int(h_spatial.shape[0] // B_eff)
        combined = torch.cat([regs.to(dtype=h_p1.dtype), h_spatial.view(B_eff, L_tok, -1)], dim=1)
        if has_norm and norm_weight is not None:
            comb_acc = combined.to(dtype=acc_dt)
            rstd_all = torch.rsqrt(comb_acc.square().mean(dim=-1) + float(norm_eps))
            out = (comb_acc * rstd_all.unsqueeze(-1) * norm_weight.to(dtype=acc_dt).view(1, 1, -1)).to(dtype=h_p1.dtype)
            rstd_out = rstd_all.reshape(-1)
        else:
            out = combined
            rstd_out = torch.empty((1,), device=h_p1.device, dtype=acc_dt)
    else:
        if has_norm and norm_weight is not None:
            h_acc = h_spatial.to(dtype=acc_dt)
            rstd_out = torch.rsqrt(h_acc.square().mean(dim=-1) + float(norm_eps))
            out = (h_acc * rstd_out.unsqueeze(-1) * norm_weight.to(dtype=acc_dt).unsqueeze(0)).to(dtype=h_p1.dtype)
        else:
            out = h_spatial
            rstd_out = torch.empty((1,), device=h_p1.device, dtype=acc_dt)
    h_save = h_p1.new_empty((0, h_p1.shape[1]))
    return out, h_save, rstd_out, alpha_p, one_m_a, r_p, s_p


@_attnres_merge_norm_op.register_fake
def _(
    h_p1: torch.Tensor,
    L_p1: torch.Tensor,
    p: torch.Tensor,
    w_q: torch.Tensor,
    norm_weight: torch.Tensor | None,
    regs: torch.Tensor | None,
    eps_ar: float,
    norm_eps: float,
):
    M, D = h_p1.shape
    acc_dt = _acc_dtype_for(h_p1)
    has_norm = norm_weight is not None
    if regs is not None:
        B_eff, R_prefix = regs.shape[0], regs.shape[1]
        L_tok = M // B_eff
        out = torch.empty((B_eff, R_prefix + L_tok, D), device=h_p1.device, dtype=h_p1.dtype)
        M_out = B_eff * (R_prefix + L_tok)
    else:
        out = torch.empty((M, D), device=h_p1.device, dtype=h_p1.dtype)
        M_out = M
    h_save = torch.empty((0, D), device=h_p1.device, dtype=h_p1.dtype)
    rstd_out = torch.empty((M_out,), device=h_p1.device, dtype=acc_dt) if has_norm else torch.empty((1,), device=h_p1.device, dtype=acc_dt)
    return (
        out,
        h_save,
        rstd_out,
        torch.empty((M,), device=h_p1.device, dtype=acc_dt),
        torch.empty((M,), device=h_p1.device, dtype=acc_dt),
        torch.empty((M,), device=h_p1.device, dtype=acc_dt),
        torch.empty((M,), device=h_p1.device, dtype=acc_dt),
    )


@torch.library.custom_op("second_opt::attnres_merge_norm_bwd", mutates_args=())
def _attnres_merge_norm_bwd_op(
    grad_out: torch.Tensor,
    h_save: torch.Tensor,
    rstd_out: torch.Tensor,
    norm_w: torch.Tensor | None,
    regs: torch.Tensor | None,
    h_p1: torch.Tensor,
    p: torch.Tensor,
    w_q: torch.Tensor,
    alpha_p: torch.Tensor,
    one_m_a: torch.Tensor,
    r_p: torch.Tensor,
    s_p: torch.Tensor,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    has_norm = norm_w is not None
    has_regs = regs is not None
    B_eff = int(regs.shape[0]) if (has_regs and regs is not None) else 1
    R_prefix = int(regs.shape[1]) if (has_regs and regs is not None) else 0
    L_tok = int(h_p1.shape[0] // B_eff) if has_regs else int(h_p1.shape[0])
    # [GB-P0-1] Use forward-rounded `p` & `regs` in K4, then cast grads back to original dtypes/shapes.
    p_orig_dtype = p.dtype
    p_orig_shape = p.shape
    p_fwd = p if p.dtype == h_p1.dtype else p.to(dtype=h_p1.dtype)
    regs_orig_dtype = regs.dtype if (has_regs and regs is not None) else h_p1.dtype
    regs_fwd = (regs if regs.dtype == h_p1.dtype else regs.to(dtype=h_p1.dtype)) if (has_regs and regs is not None) else None
    if _can_use_triton_tensor(h_p1):
        dh_p1, dL_p1, dp, dw_q, d_nw, d_regs = _launch_p2_rmsnorm_bwd(
            grad_out, h_save if h_save.numel() > 0 else None, rstd_out, norm_w, regs_fwd, h_p1, p_fwd, w_q,
            alpha_p, one_m_a, r_p, s_p,
            B=B_eff, L_tok=L_tok, R_prefix=R_prefix,
            has_norm=has_norm, has_regs=has_regs, h_save_is_interleaved=False, reconstruct_h=True,
        )
    else:
        dh_p1, dL_p1, dp, dw_q, d_nw, d_regs = _p2_rmsnorm_bwd_ref(
            grad_out, h_save if (has_norm and h_save.numel() > 0) else None, rstd_out if has_norm else None,
            norm_w, regs_fwd, h_p1, p_fwd, w_q, alpha_p, one_m_a, r_p, s_p,
            has_norm=has_norm, has_regs=has_regs, norm_eps=float(norm_eps),
        )
    if dp.dtype != p_orig_dtype:
        dp = dp.to(dtype=p_orig_dtype)
    if dp.shape != p_orig_shape:
        dp = dp.view(p_orig_shape)
    if d_regs is not None and d_regs.dtype != regs_orig_dtype:
        d_regs = d_regs.to(dtype=regs_orig_dtype)
    d_nw_t = d_nw if d_nw is not None else w_q.new_empty((0,))
    d_regs_t = d_regs if d_regs is not None else h_p1.new_empty((0, 0, h_p1.shape[1]))
    return dh_p1, dL_p1, dp, dw_q, d_nw_t, d_regs_t


@_attnres_merge_norm_bwd_op.register_fake
def _(
    grad_out: torch.Tensor,
    h_save: torch.Tensor,
    rstd_out: torch.Tensor,
    norm_w: torch.Tensor | None,
    regs: torch.Tensor | None,
    h_p1: torch.Tensor,
    p: torch.Tensor,
    w_q: torch.Tensor,
    alpha_p: torch.Tensor,
    one_m_a: torch.Tensor,
    r_p: torch.Tensor,
    s_p: torch.Tensor,
    norm_eps: float,
):
    M, D = h_p1.shape
    acc_dt = _acc_dtype_for(h_p1)
    d_nw = torch.empty((D,), device=norm_w.device, dtype=norm_w.dtype) if norm_w is not None else torch.empty((0,), device=w_q.device, dtype=w_q.dtype)
    d_regs = torch.empty_like(regs) if regs is not None else torch.empty((0, 0, D), device=h_p1.device, dtype=h_p1.dtype)
    return (
        torch.empty_like(h_p1),
        torch.empty((M,), device=h_p1.device, dtype=acc_dt),
        torch.empty(p.shape, device=p.device, dtype=p.dtype),
        torch.empty_like(w_q),
        d_nw,
        d_regs,
    )


def _attnres_merge_norm_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    h_p1, L_p1, p, w_q, norm_weight, regs, eps_ar, norm_eps = inputs
    _out, h_save, rstd_out, alpha_p, one_m_a, r_p, s_p = output
    # [GB-P2-12] Mark auxiliary saved outputs non-differentiable!
    ctx.mark_non_differentiable(h_save, rstd_out, alpha_p, one_m_a, r_p, s_p)
    empty = h_p1.new_empty((0,))
    ctx.save_for_backward(
        h_p1,
        p,
        w_q,
        norm_weight if norm_weight is not None else empty,
        regs if regs is not None else empty,
        h_save,
        rstd_out,
        alpha_p,
        one_m_a,
        r_p,
        s_p,
    )
    ctx.has_norm = norm_weight is not None
    ctx.has_regs = regs is not None
    ctx.L_dtype = L_p1.dtype
    ctx.norm_eps = float(norm_eps)


def _attnres_merge_norm_bwd(
    ctx: Any,
    grad_out: torch.Tensor | None,
    _grad_h_save: torch.Tensor | None,
    _grad_rstd: torch.Tensor | None,
    _grad_ap: torch.Tensor | None,
    _grad_oma: torch.Tensor | None,
    _grad_rp: torch.Tensor | None,
    _grad_sp: torch.Tensor | None,
):
    if grad_out is None:
        return (None,) * 8
    h_p1, p, w_q, norm_w, regs, h_save, rstd_out, alpha_p, one_m_a, r_p, s_p = ctx.saved_tensors
    nw_opt = norm_w if ctx.has_norm else None
    regs_opt = regs if ctx.has_regs else None
    dh_p1, dL_p1, dp, dw_q, d_nw, d_regs = _attnres_merge_norm_bwd_op(
        grad_out, h_save, rstd_out, nw_opt, regs_opt, h_p1, p, w_q,
        alpha_p, one_m_a, r_p, s_p, float(ctx.norm_eps),
    )
    return (
        dh_p1 if ctx.needs_input_grad[0] else None,
        dL_p1.to(dtype=ctx.L_dtype) if ctx.needs_input_grad[1] else None,
        dp if ctx.needs_input_grad[2] else None,
        dw_q if ctx.needs_input_grad[3] else None,
        d_nw if (ctx.has_norm and ctx.needs_input_grad[4]) else None,
        d_regs if (ctx.has_regs and ctx.needs_input_grad[5]) else None,
        None,
        None,
    )


_attnres_merge_norm_op.register_autograd(_attnres_merge_norm_bwd, setup_context=_attnres_merge_norm_setup_context)


# Public AutocastCUDA registrations (preserving torch.float64 & FP32 queries!)
_SECOND_OPT_ATTNRES_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")


def _attnres_commit_autocast_cuda(
    a: torch.Tensor,
    c: torch.Tensor | None,
    w_rem: torch.Tensor,
    eps_ar: float,
):
    dt = torch.get_autocast_dtype("cuda")
    a_c = a.to(dtype=dt) if (a.is_cuda and a.dtype == torch.float32) else a
    c_c = c.to(dtype=dt) if (c is not None and c.is_cuda and c.dtype == torch.float32) else c
    with torch.amp.autocast("cuda", enabled=False):
        return _attnres_commit_op(a_c, c_c, w_rem, eps_ar)


def _attnres_gather_autocast_cuda(S_blk: torch.Tensor, *rest: Any):
    dt = torch.get_autocast_dtype("cuda")
    b_args = list(rest[:-1])
    num_sources = rest[-1]
    for i in range(int(num_sources)):
        bi = b_args[i]
        if bi is not None and bi.is_cuda and bi.dtype == torch.float32:
            b_args[i] = bi.to(dtype=dt)
    with torch.amp.autocast("cuda", enabled=False):
        return _attnres_gather_op(S_blk, *b_args, num_sources)


def _attnres_merge_norm_autocast_cuda(
    h_p1: torch.Tensor,
    L_p1: torch.Tensor,
    p: torch.Tensor,
    w_q: torch.Tensor,
    norm_weight: torch.Tensor | None,
    regs: torch.Tensor | None,
    eps_ar: float,
    norm_eps: float,
):
    dt = torch.get_autocast_dtype("cuda")
    h1_c = h_p1.to(dtype=dt) if (h_p1.is_cuda and h_p1.dtype == torch.float32) else h_p1
    p_c = p.to(dtype=dt) if (p.is_cuda and p.dtype == torch.float32) else p
    r_c = regs.to(dtype=dt) if (regs is not None and regs.is_cuda and regs.dtype == torch.float32) else regs
    with torch.amp.autocast("cuda", enabled=False):
        return _attnres_merge_norm_op(h1_c, L_p1, p_c, w_q, norm_weight, r_c, eps_ar, norm_eps)


_SECOND_OPT_ATTNRES_AUTOCAST_LIB.impl("attnres_commit", _attnres_commit_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_ATTNRES_AUTOCAST_LIB.impl("attnres_gather", _attnres_gather_autocast_cuda, "AutocastCUDA")
_SECOND_OPT_ATTNRES_AUTOCAST_LIB.impl("attnres_merge_norm", _attnres_merge_norm_autocast_cuda, "AutocastCUDA")


# =============================================================================
# 6. Eager `AttnResTape` Autograd Functions (`chain_tok` Topological Spine)
#    Zero `InputBuffer::add` RMWs, `retain_graph=True` & `gradcheck` Safe!
# =============================================================================


class _AttnResTape:
    """Per-forward tape holding detached source slabs and backward Phase-1 gradient deposits."""

    __slots__ = (
        "queries",
        "queries_det",
        "eps",
        "B",
        "L_tok",
        "M",
        "D",
        "use_triton_pref",
        "record_stats",
        "sources",
        "inv_rms",
        "logits_by_source",
        "future_qs_by_source",
        "p1_grads",
        "precomputed_slot_bwd",
        "_clear_cb_queued",
        "gather_counter",
        "stats",
        "_gather_alphas",
        "compiled_mode",
        "compiled_sources",
        "compiled_S_maps",
    )

    def __init__(
        self,
        queries: torch.Tensor,
        *,
        eps: float,
        B: int,
        L_tok: int,
        use_triton: bool | None,
        record_stats: bool,
    ) -> None:
        self.queries = queries
        self.queries_det = queries.detach()
        self.eps = float(eps)
        self.B = int(B)
        self.L_tok = int(L_tok)
        self.M = int(B * L_tok) if L_tok > 0 else 0
        self.D = int(queries.shape[-1])
        self.use_triton_pref = use_triton
        self.record_stats = bool(record_stats)
        self.sources: list[torch.Tensor] = []
        self.inv_rms: list[torch.Tensor] = []
        self.logits_by_source: list[dict[int, torch.Tensor]] = []
        self.future_qs_by_source: list[tuple[int, ...]] = []
        # NOTE: `chain_tok` lives strictly on `AttnResSession` (NEVER on `_AttnResTape`) to avoid
        # a `tape -> chain_tok -> grad_fn(ctx) -> tape` reference cycle that would hold slabs until GC!
        # Maps slot `k` -> dict[(gather_id, local_idx) -> (q_idx, dh, dS, alpha_or_None, has_regs, R_prefix)]
        self.p1_grads: dict[int, dict[tuple[int, int], tuple[int, torch.Tensor | None, torch.Tensor, torch.Tensor | None, bool, int]]] = {}
        self.precomputed_slot_bwd: dict[int, tuple[tuple[tuple[int, int], ...], torch.Tensor]] = {}
        self._clear_cb_queued: bool = False
        self.gather_counter: int = 0
        self.stats: dict[int, dict[str, Any]] = {}
        self._gather_alphas: dict[int, list[torch.Tensor]] = {}
        # Pure-functional state used when `torch.compiler.is_compiling()` is True
        self.compiled_mode: bool = bool(torch.compiler.is_compiling())
        self.compiled_sources: list[torch.Tensor] = []
        self.compiled_S_maps: list[dict[int, torch.Tensor]] = []


def _record_alpha_stat(tape: _AttnResTape, q_idx: int, alpha_km: torch.Tensor) -> None:
    """Record exact `_PyTorchAttnResSession`-compatible telemetry (`[CARBON-GB-P1-3 / GB-P3-1]`)."""
    if not tape.record_stats or torch.compiler.is_compiling():
        return
    with torch.no_grad():
        a_f = alpha_km.detach().float()
        mean_a = a_f.mean(dim=-1).tolist()
        ent = float(-(a_f * a_f.clamp_min(1e-12).log()).sum(dim=0).mean().item())
        tape.stats[int(q_idx)] = {
            "mean_alpha": mean_a,
            "entropy": ent,
            "n_sources": int(a_f.shape[0]),
        }


def _ensure_tape_clear_callback(tape: _AttnResTape) -> None:
    """Register guaranteed end-of-backward tape cleanup (`[GB-P1-3 / CARBON-GB-P1-4]`)."""
    if not tape._clear_cb_queued:
        tape._clear_cb_queued = True

        def _clear_cb() -> None:
            tape.p1_grads.clear()
            tape.precomputed_slot_bwd.clear()
            tape._clear_cb_queued = False

        torch.autograd.Variable._execution_engine.queue_callback(_clear_cb)


def _deposit_p1_grad(
    tape: _AttnResTape,
    slot_k: int,
    key: tuple[int, int],
    entry: tuple[int, torch.Tensor | None, torch.Tensor, torch.Tensor | None, bool, int],
) -> None:
    _ensure_tape_clear_callback(tape)
    tape.p1_grads.setdefault(slot_k, {})[key] = entry


class _TapeCommitFn(torch.autograd.Function):
    """Commits source `k` (`b_k = a + c`) onto `AttnResTape` and owns 1-pass (or paired!) `source_gather_bwd`."""

    @staticmethod
    def forward(
        ctx: Any,
        a_in: torch.Tensor,
        c_in: torch.Tensor | None,
        queries: torch.Tensor,
        prev_chain_tok: torch.Tensor | None,
        tape: _AttnResTape,
        slot_k: int,
        future_q_indices: tuple[int, ...],
        use_triton: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        w_rem = _select_queries_rows(queries.detach(), future_q_indices)
        with torch.no_grad():
            if use_triton:
                b_k, r_k, S_k = _launch_commit_fwd(a_in, c_in, w_rem, tape.eps, allow_alias=True)
            else:
                b_k, r_k, S_k = attnres_commit_ref(a_in, c_in, w_rem, eps=tape.eps)

        tape.sources.append(b_k.detach())
        tape.inv_rms.append(r_k)
        s_map: dict[int, torch.Tensor] = {}
        for i, q_idx in enumerate(future_q_indices):
            s_map[int(q_idx)] = S_k[i]
        tape.logits_by_source.append(s_map)
        tape.future_qs_by_source.append(future_q_indices)

        ctx.tape = tape
        ctx.slot_k = int(slot_k)
        ctx.future_q_indices = future_q_indices
        ctx.has_c = c_in is not None
        ctx.has_prev_chain = prev_chain_tok is not None
        ctx.use_triton = bool(use_triton)
        ctx.a_dtype = a_in.dtype
        ctx.a_shape = a_in.shape
        ctx.c_dtype = c_in.dtype if c_in is not None else a_in.dtype
        ctx.c_shape = c_in.shape if c_in is not None else a_in.shape
        ctx.q_dtype = queries.dtype
        ctx.q_shape = queries.shape
        return a_in.new_zeros((1,), dtype=torch.float32)

    @staticmethod
    def backward(ctx: Any, _grad_chain: torch.Tensor | None):
        tape: _AttnResTape = ctx.tape
        slot_k: int = ctx.slot_k
        entries_dict = tape.p1_grads.pop(slot_k, None)
        db_pre_entry = tape.precomputed_slot_bwd.pop(slot_k, None)
        if slot_k == 0:
            tape.p1_grads.clear()
            tape.precomputed_slot_bwd.clear()

        need_a = bool(ctx.needs_input_grad[0])
        need_c = bool(ctx.has_c and ctx.needs_input_grad[1])
        need_q = bool(ctx.needs_input_grad[2])
        need_prev = bool(ctx.has_prev_chain and ctx.needs_input_grad[3])
        b_k = tape.sources[slot_k]
        d_prev = torch.zeros((1,), device=b_k.device, dtype=torch.float32) if need_prev else None

        if not entries_dict or not (need_a or need_c or need_q):
            return (
                torch.zeros(ctx.a_shape, device=b_k.device, dtype=ctx.a_dtype) if need_a else None,
                torch.zeros(ctx.c_shape, device=b_k.device, dtype=ctx.c_dtype) if need_c else None,
                torch.zeros(ctx.q_shape, device=b_k.device, dtype=ctx.q_dtype) if need_q else None,
                d_prev,
                None,
                None,
                None,
                None,
            )

        r_k = tape.inv_rms[slot_k]
        s_map = tape.logits_by_source[slot_k]
        M, _D = _spatial_md(b_k)
        acc_dt = _acc_dtype_for(b_k)

        ordered_keys = sorted(entries_dict.keys())
        ordered = [entries_dict[key] for key in ordered_keys]
        q_list = tuple(item[0] for item in ordered)
        dh_list = [item[1] for item in ordered]
        dS_list = [item[2] for item in ordered]
        alpha_list = [
            item[3] if item[3] is not None else torch.ones((M,), device=b_k.device, dtype=acc_dt)
            for item in ordered
        ]
        reg_flags = [item[4] for item in ordered]
        r_prefix = max((item[5] for item in ordered if item[4]), default=0)

        w_act = _select_queries_rows(tape.queries_det, q_list)
        dS_act = torch.stack(dS_list, dim=0)
        s_act = torch.stack([s_map[q] for q in q_list], dim=0)
        alpha_act = torch.stack(alpha_list, dim=0)

        need_db = need_a or need_c
        db: torch.Tensor | None = None
        dw_act: torch.Tensor | None = None
        ordered_keys_tup = tuple(ordered_keys)
        db_precomputed = db_pre_entry[1] if (db_pre_entry is not None and db_pre_entry[0] == ordered_keys_tup) else None

        if db_precomputed is not None:
            db = db_precomputed if need_db else None
            if need_q:
                if ctx.use_triton:
                    dw_act = _launch_dw_deterministic(dS_act, r_k, b_k)
                else:
                    _, dw_act = _source_bwd_ref(
                        b_k, r_k, w_act, dS_act, s_act, None, [], [],
                        need_db=False, need_dw=True,
                    )
        elif ctx.use_triton:
            # Astra §3.3 automatic same-consumer `(f_mix, f_mlp)` pairing (`-9.50 GiB` HBM in Full N=16!):
            # Require identical `future_qs_by_source` (blocks premature pairing across mid/tap/group boundaries!)
            # AND exact sorted consumer keys + `dh_c` tensor identity, plus save `(ordered_keys_tup, db_prev)`.
            paired_ok = False
            if (
                need_db
                and slot_k > 0
                and 2 <= len(ordered_keys) <= MAX_ATTNRES_SOURCES
                and tape.future_qs_by_source[slot_k - 1] == tape.future_qs_by_source[slot_k]
                and (slot_k - 1) in tape.p1_grads
                and (slot_k - 1) not in tape.precomputed_slot_bwd
            ):
                prev_dict = tape.p1_grads[slot_k - 1]
                if len(prev_dict) == len(ordered_keys) and sorted(prev_dict.keys()) == ordered_keys:
                    prev_ord = [prev_dict[k] for k in ordered_keys]
                    if all(
                        prev_ord[i][0] == ordered[i][0]
                        and prev_ord[i][1] is ordered[i][1]
                        and prev_ord[i][4] == ordered[i][4]
                        and prev_ord[i][5] == ordered[i][5]
                        for i in range(len(ordered_keys))
                    ):
                        b_prev = tape.sources[slot_k - 1]
                        r_prev = tape.inv_rms[slot_k - 1]
                        s_map_prev = tape.logits_by_source[slot_k - 1]
                        if b_prev.device == b_k.device and b_prev.dtype == b_k.dtype:
                            dS_prev = torch.stack([it[2] for it in prev_ord], dim=0)
                            s_prev = torch.stack([s_map_prev[q] for q in q_list], dim=0)
                            alpha_prev = torch.stack(
                                [it[3] if it[3] is not None else torch.ones((M,), device=b_k.device, dtype=acc_dt) for it in prev_ord],
                                dim=0,
                            )
                            db_prev, db = _launch_source_db_pair_bwd(
                                b_prev, r_prev, dS_prev, s_prev, alpha_prev,
                                b_k, r_k, dS_act, s_act, alpha_act,
                                w_act, dh_list, reg_flags,
                                L_tok=tape.L_tok, R_prefix=r_prefix,
                            )
                            _ensure_tape_clear_callback(tape)
                            tape.precomputed_slot_bwd[slot_k - 1] = (ordered_keys_tup, db_prev)
                            if need_q:
                                dw_act = _launch_dw_deterministic(dS_act, r_k, b_k)
                            paired_ok = True
            if not paired_ok:
                db, dw_act = _launch_source_gather_bwd(
                    b_k,
                    r_k,
                    w_act,
                    dS_act,
                    s_act,
                    alpha_act,
                    dh_list,
                    reg_flags,
                    L_tok=tape.L_tok,
                    R_prefix=r_prefix,
                    need_db=need_db,
                    need_dw=need_q,
                )
        else:
            db, dw_act = _source_bwd_ref(
                b_k,
                r_k,
                w_act,
                dS_act,
                s_act,
                alpha_act,
                dh_list,
                reg_flags,
                B=tape.B,
                L_tok=tape.L_tok,
                R_prefix=r_prefix,
                need_db=need_db,
                need_dw=need_q,
            )

        da = db.to(dtype=ctx.a_dtype).view(ctx.a_shape) if (need_a and db is not None) else None
        dc = db.to(dtype=ctx.c_dtype).view(ctx.c_shape) if (need_c and db is not None) else None
        dqueries: torch.Tensor | None = None
        if need_q:
            dqueries = torch.zeros(ctx.q_shape, device=b_k.device, dtype=ctx.q_dtype)
            if dw_act is not None and len(q_list) > 0:
                dw_cast = dw_act.to(dtype=ctx.q_dtype)
                if len(set(q_list)) == len(q_list):
                    if _is_contiguous_range(q_list):
                        dqueries.narrow(0, q_list[0], len(q_list)).copy_(dw_cast)
                    else:
                        idx_t = _get_cached_q_idx_tensor(b_k.device, q_list)
                        dqueries.index_copy_(0, idx_t, dw_cast)
                else:
                    idx_t = _get_cached_q_idx_tensor(b_k.device, q_list)
                    dqueries.index_add_(0, idx_t, dw_cast)
        return da, dc, dqueries, d_prev, None, None, None, None


class _TapeGatherFn(torch.autograd.Function):
    """Batched Phase-1 gather over `K in 1..18` tape sources for `S in 1..4` queries (zero `[M,D]` fan-out edges!)."""

    @staticmethod
    def forward(
        ctx: Any,
        chain_tok: torch.Tensor,
        first_regs: torch.Tensor | None,
        tape: _AttnResTape,
        q_indices: tuple[int, ...],
        num_sources: int,
        gather_id: int,
        use_triton: bool,
    ):
        ctx.set_materialize_grads(False)
        K = int(num_sources)
        S_Q = len(q_indices)
        sources = tape.sources[:K]
        b0 = sources[0]
        M, D = _spatial_md(b0)

        s_rows: list[torch.Tensor] = []
        for q_idx in q_indices:
            q_sources: list[torch.Tensor] = []
            for k in range(K):
                s_map = tape.logits_by_source[k]
                if q_idx not in s_map:
                    raise ValueError(
                        f"Query q={q_idx} was not included in future_q_indices for committed source slot k={k} "
                        f"(available={tape.future_qs_by_source[k]})."
                    )
                q_sources.append(s_map[q_idx])
            s_rows.append(torch.stack(q_sources, dim=0))
        S_blk = torch.stack(s_rows, dim=0)  # [S_Q, K, M]

        has_first_regs = first_regs is not None
        R_prefix = int(first_regs.shape[1]) if (has_first_regs and first_regs is not None) else 0

        with torch.no_grad():
            if K == 1:
                L_out = S_blk[:, 0, :]  # [S_Q, M]
                alpha_out: torch.Tensor | None = None
                b0_2d = b0 if (b0.ndim == 2 and b0.is_contiguous()) else _spatial_to_2d(b0).contiguous()
                if has_first_regs and first_regs is not None:
                    B_eff = int(first_regs.shape[0])
                    L_eff = M // B_eff if tape.L_tok <= 0 else tape.L_tok
                    h0 = torch.cat([first_regs.to(dtype=b0_2d.dtype), b0_2d.view(B_eff, L_eff, D)], dim=1)
                else:
                    # Zero-clone K=1 eager singleton alias (`-402 MB` HBM!) with distinct autograd view edges.
                    h0 = b0_2d.view_as(b0_2d)
                h_list = [h0] + [b0_2d.view_as(b0_2d) for _ in range(1, S_Q)]
            elif use_triton and S_Q <= MAX_ATTNRES_BATCH_Q:
                h_list, L_out, alpha_out = _launch_phase1_gather_fwd(
                    sources,
                    S_blk,
                    first_regs=first_regs,
                    L_tok=tape.L_tok,
                    store_alpha=True,
                )
            else:
                h_stk, L_out, alpha_out = attnres_gather_ref(sources, S_blk)
                h_list = [h_stk[s] for s in range(S_Q)]
                if has_first_regs and first_regs is not None:
                    B_eff = int(first_regs.shape[0])
                    L_eff = M // B_eff if tape.L_tok <= 0 else tape.L_tok
                    h_list[0] = torch.cat([first_regs.to(dtype=b0.dtype), h_list[0].view(B_eff, L_eff, D)], dim=1)

            if tape.record_stats:
                a_stat_list: list[torch.Tensor] = []
                for s, q_idx in enumerate(q_indices):
                    if K == 1:
                        a_km = torch.ones((1, M), device=b0.device, dtype=torch.float32)
                    else:
                        assert alpha_out is not None
                        a_km = alpha_out[s].detach().float()
                    _record_alpha_stat(tape, q_idx, a_km)
                    a_stat_list.append(a_km)
                tape._gather_alphas[int(gather_id)] = a_stat_list

        L_list = [L_out[s] for s in range(S_Q)]
        new_chain = chain_tok.new_zeros((1,), dtype=torch.float32)

        ctx.tape = tape
        ctx.q_indices = q_indices
        ctx.num_sources = K
        ctx.gather_id = int(gather_id)
        ctx.use_triton = bool(use_triton)
        ctx.has_first_regs = has_first_regs
        ctx.R_prefix = R_prefix
        ctx.first_regs_dtype = first_regs.dtype if (has_first_regs and first_regs is not None) else b0.dtype
        ctx.alpha = alpha_out
        return (*h_list, *L_list, new_chain)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None):
        tape: _AttnResTape = ctx.tape
        q_indices: tuple[int, ...] = ctx.q_indices
        K: int = ctx.num_sources
        S_Q = len(q_indices)
        grad_h = list(grad_outputs[:S_Q])
        grad_L = list(grad_outputs[S_Q : 2 * S_Q])
        sources = tape.sources[:K]
        b0 = sources[0]
        M, _D = _spatial_md(b0)
        acc_dt = _acc_dtype_for(b0)

        d_first_regs: torch.Tensor | None = None
        if ctx.has_first_regs and ctx.needs_input_grad[1]:
            if grad_h[0] is not None:
                d_first_regs = grad_h[0][:, : ctx.R_prefix, :].to(dtype=ctx.first_regs_dtype).contiguous()
            else:
                d_first_regs = b0.new_zeros((tape.B, ctx.R_prefix, tape.D), dtype=ctx.first_regs_dtype)

        any_active = any(g is not None for g in grad_h) or any(g is not None for g in grad_L)
        if any_active:
            if K == 1:
                for s, q_idx in enumerate(q_indices):
                    gh = grad_h[s]
                    gl = grad_L[s]
                    if gh is None and gl is None:
                        continue
                    dS_s = gl.to(dtype=acc_dt) if gl is not None else b0.new_zeros((M,), dtype=acc_dt)
                    is_reg = bool(s == 0 and ctx.has_first_regs)
                    _deposit_p1_grad(
                        tape, 0, (ctx.gather_id, s), (q_idx, gh, dS_s, None, is_reg, ctx.R_prefix if is_reg else 0)
                    )
            else:
                alpha: torch.Tensor = ctx.alpha
                if ctx.use_triton and S_Q <= MAX_ATTNRES_BATCH_Q:
                    dS_blk = _launch_p1_bwd_scores(
                        sources,
                        alpha,
                        grad_h,
                        grad_L,
                        dh0_has_regs=ctx.has_first_regs,
                        L_tok=tape.L_tok,
                        R_prefix=ctx.R_prefix,
                    )
                else:
                    a_acc = alpha.to(dtype=acc_dt)
                    V = torch.stack([_spatial_to_2d(src).to(dtype=acc_dt) for src in sources], dim=0)  # [K, M, D]
                    dS_rows: list[torch.Tensor] = []
                    for s in range(S_Q):
                        gh = grad_h[s]
                        gl = grad_L[s]
                        if gh is not None:
                            if s == 0 and ctx.has_first_regs:
                                gh_sp = gh[:, ctx.R_prefix :, :].reshape(M, -1).to(dtype=acc_dt)
                            else:
                                gh_sp = gh.reshape(M, -1).to(dtype=acc_dt)
                            g_s = torch.einsum("md,kmd->km", gh_sp, V)
                            D1_s = (a_acc[s] * g_s).sum(dim=0, keepdim=True)
                        else:
                            g_s = a_acc.new_zeros((K, M))
                            D1_s = a_acc.new_zeros((1, M))
                        dL_s = gl.to(dtype=acc_dt).unsqueeze(0) if gl is not None else 0.0
                        dS_rows.append(a_acc[s] * (g_s - D1_s + dL_s))
                    dS_blk = torch.stack(dS_rows, dim=0)

                for k in range(K):
                    for s, q_idx in enumerate(q_indices):
                        gh = grad_h[s]
                        gl = grad_L[s]
                        if gh is None and gl is None:
                            continue
                        is_reg = bool(s == 0 and ctx.has_first_regs)
                        _deposit_p1_grad(
                            tape,
                            k,
                            (ctx.gather_id, s),
                            (q_idx, gh, dS_blk[s, k], alpha[s, k], is_reg, ctx.R_prefix if is_reg else 0),
                        )

        d_chain = torch.zeros((1,), device=b0.device, dtype=torch.float32) if ctx.needs_input_grad[0] else None
        return d_chain, d_first_regs, None, None, None, None, None


class _TapeReadoutFn(torch.autograd.Function):
    """Fused 1- or 2-query readout (`[rms_norm(h_tap0), norm_f(h_tap1)]`) on `AttnResTape` (`[GB-P1-2]` fixed!)."""

    @staticmethod
    def forward(
        ctx: Any,
        chain_tok: torch.Tensor,
        w0: torch.Tensor | None,
        w1: torch.Tensor | None,
        tape: _AttnResTape,
        q_indices: tuple[int, ...],
        num_sources: int,
        gather_id: int,
        norm0_mode: int,  # 0=raw, 1=param-free rms_norm, 2=weighted rms_norm
        norm_eps: float,
        use_triton: bool,
    ):
        ctx.set_materialize_grads(False)
        K = int(num_sources)
        has_q1 = len(q_indices) == 2
        sources = tape.sources[:K]
        b0 = sources[0]
        M, D = _spatial_md(b0)
        acc_dt = _acc_dtype_for(b0)

        s_rows: list[torch.Tensor] = []
        for q_idx in q_indices:
            q_sources: list[torch.Tensor] = []
            for k in range(K):
                s_map = tape.logits_by_source[k]
                if q_idx not in s_map:
                    raise ValueError(f"Query q={q_idx} not in future_q_indices for slot k={k}.")
                q_sources.append(s_map[q_idx])
            s_rows.append(torch.stack(q_sources, dim=0))
        S_blk = torch.stack(s_rows, dim=0)  # [S, K, M]

        can_fused_triton = use_triton and triton.next_power_of_2(D) <= 4096

        with torch.no_grad():
            if can_fused_triton:
                # [GB-P1-2] Save exact pre-norm `h0_save` for BOTH `norm0_mode == 1` & `2` (0 extra bytes when K==1!)
                y0, h0_save, rstd0, y1, h1_save, rstd1, alpha_out = _launch_readout_fused_fwd(
                    sources,
                    S_blk,
                    norm0_mode=norm0_mode,
                    w0=w0,
                    has_q1=has_q1,
                    w1=w1,
                    norm_eps=norm_eps,
                    save_h0=(norm0_mode > 0),
                    save_h1=has_q1,
                    store_alpha=True,
                )
            else:
                h_stk, _L, alpha_out = attnres_gather_ref(sources, S_blk)
                h0 = h_stk[0]
                if norm0_mode == 0:
                    y0 = h0
                    h0_save = h0
                    rstd0 = b0.new_empty((1,), dtype=acc_dt)
                else:
                    h0_acc = h0.to(dtype=acc_dt)
                    rstd0 = torch.rsqrt(h0_acc.square().mean(dim=-1) + norm_eps)
                    xhat0 = h0_acc * rstd0.unsqueeze(-1)
                    if norm0_mode == 2:
                        assert w0 is not None
                        y0 = (xhat0 * w0.to(dtype=acc_dt).unsqueeze(0)).to(dtype=b0.dtype)
                    else:
                        y0 = xhat0.to(dtype=b0.dtype)
                    # [GB-P1-2] Always save exact pre-norm `h0` (never post-norm BF16 `y0`!)
                    h0_save = h0
                if has_q1:
                    assert w1 is not None
                    h1 = h_stk[1]
                    h1_acc = h1.to(dtype=acc_dt)
                    rstd1 = torch.rsqrt(h1_acc.square().mean(dim=-1) + norm_eps)
                    y1 = (h1_acc * rstd1.unsqueeze(-1) * w1.to(dtype=acc_dt).unsqueeze(0)).to(dtype=b0.dtype)
                    h1_save = h1
                else:
                    y1 = y0
                    h1_save = y0
                    rstd1 = rstd0

            if tape.record_stats:
                for s, q_idx in enumerate(q_indices):
                    _record_alpha_stat(tape, q_idx, alpha_out[s])

        empty = b0.new_empty((0,))
        ctx.save_for_backward(
            h0_save if norm0_mode > 0 else empty,
            rstd0 if norm0_mode > 0 else empty,
            w0 if (norm0_mode == 2 and w0 is not None) else empty,
            h1_save if has_q1 else empty,
            rstd1 if has_q1 else empty,
            w1 if (has_q1 and w1 is not None) else empty,
            alpha_out,
        )
        ctx.tape = tape
        ctx.q_indices = q_indices
        ctx.num_sources = K
        ctx.gather_id = int(gather_id)
        ctx.norm0_mode = int(norm0_mode)
        ctx.has_q1 = has_q1
        ctx.use_triton = bool(can_fused_triton)
        ctx.w0_dtype = w0.dtype if w0 is not None else b0.dtype
        ctx.w1_dtype = w1.dtype if w1 is not None else b0.dtype

        if has_q1:
            return y0, y1
        return y0

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None):
        tape: _AttnResTape = ctx.tape
        q_indices: tuple[int, ...] = ctx.q_indices
        K: int = ctx.num_sources
        has_q1: bool = ctx.has_q1
        norm0_mode: int = ctx.norm0_mode
        dy0 = grad_outputs[0]
        dy1 = grad_outputs[1] if has_q1 else None
        sources = tape.sources[:K]
        b0 = sources[0]
        M, _D = _spatial_md(b0)
        acc_dt = _acc_dtype_for(b0)

        h0_saved, rstd0, w0_saved, h1_saved, rstd1, w1_saved, alpha = ctx.saved_tensors
        w0_opt = w0_saved if norm0_mode == 2 else None
        w1_opt = w1_saved if has_q1 else None

        dh0: torch.Tensor | None = None
        dw0: torch.Tensor | None = None
        dh1: torch.Tensor | None = None
        dw1: torch.Tensor | None = None

        if dy0 is not None or dy1 is not None:
            if ctx.use_triton:
                dh0, dw0, dh1, dw1 = _launch_readout_bwd_norm(
                    dy0, h0_saved, rstd0, w0_opt, norm0_mode,
                    dy1, h1_saved if has_q1 else None, rstd1 if has_q1 else None, w1_opt, has_q1,
                )
            else:
                if dy0 is not None:
                    dy0_acc = dy0.to(dtype=acc_dt)
                    if norm0_mode == 0:
                        dh0 = dy0
                    elif norm0_mode == 1:
                        # [GB-P1-2] Reconstruct exact `xhat0 = h0 * r0` from pre-norm `h0_saved`!
                        h0_acc = _spatial_to_2d(h0_saved).to(dtype=acc_dt)
                        r0 = rstd0.to(dtype=acc_dt).unsqueeze(-1)
                        xhat0 = h0_acc * r0
                        c0 = (dy0_acc * xhat0).mean(dim=-1, keepdim=True)
                        dh0 = ((dy0_acc - xhat0 * c0) * r0).to(dtype=b0.dtype)
                    else:
                        assert w0_opt is not None
                        h0_acc = _spatial_to_2d(h0_saved).to(dtype=acc_dt)
                        r0 = rstd0.to(dtype=acc_dt).unsqueeze(-1)
                        xhat0 = h0_acc * r0
                        wdy0 = dy0_acc * w0_opt.to(dtype=acc_dt).unsqueeze(0)
                        c0 = (wdy0 * xhat0).mean(dim=-1, keepdim=True)
                        dh0 = ((wdy0 - xhat0 * c0) * r0).to(dtype=b0.dtype)
                        dw0 = (dy0_acc * xhat0).sum(dim=0).to(dtype=ctx.w0_dtype)
                if has_q1 and dy1 is not None:
                    assert w1_opt is not None
                    dy1_acc = dy1.to(dtype=acc_dt)
                    h1_acc = _spatial_to_2d(h1_saved).to(dtype=acc_dt)
                    r1 = rstd1.to(dtype=acc_dt).unsqueeze(-1)
                    xhat1 = h1_acc * r1
                    wdy1 = dy1_acc * w1_opt.to(dtype=acc_dt).unsqueeze(0)
                    c1 = (wdy1 * xhat1).mean(dim=-1, keepdim=True)
                    dh1 = ((wdy1 - xhat1 * c1) * r1).to(dtype=b0.dtype)
                    dw1 = (dy1_acc * xhat1).sum(dim=0).to(dtype=ctx.w1_dtype)

            grad_h = [dh0, dh1] if has_q1 else [dh0]
            grad_L: list[torch.Tensor | None] = [None, None] if has_q1 else [None]
            if K == 1:
                for s, q_idx in enumerate(q_indices):
                    if grad_h[s] is not None:
                        _deposit_p1_grad(
                            tape, 0, (ctx.gather_id, s), (q_idx, grad_h[s], b0.new_zeros((M,), dtype=acc_dt), None, False, 0)
                        )
            else:
                if ctx.use_triton:
                    dS_blk = _launch_p1_bwd_scores(sources, alpha, grad_h, grad_L)
                else:
                    a_acc = alpha.to(dtype=acc_dt)
                    V = torch.stack([_spatial_to_2d(src).to(dtype=acc_dt) for src in sources], dim=0)
                    dS_rows = []
                    for s in range(len(q_indices)):
                        gh = grad_h[s]
                        if gh is not None:
                            g_s = torch.einsum("md,kmd->km", gh.to(dtype=acc_dt), V)
                            D1_s = (a_acc[s] * g_s).sum(dim=0, keepdim=True)
                            dS_rows.append(a_acc[s] * (g_s - D1_s))
                        else:
                            dS_rows.append(a_acc.new_zeros((K, M)))
                    dS_blk = torch.stack(dS_rows, dim=0)
                for k in range(K):
                    for s, q_idx in enumerate(q_indices):
                        if grad_h[s] is not None:
                            _deposit_p1_grad(
                                tape, k, (ctx.gather_id, s), (q_idx, grad_h[s], dS_blk[s, k], alpha[s, k], False, 0)
                            )

        d_chain = torch.zeros((1,), device=b0.device, dtype=torch.float32) if ctx.needs_input_grad[0] else None
        dw0_out = dw0 if (norm0_mode == 2 and ctx.needs_input_grad[1]) else None
        dw1_out = dw1 if (has_q1 and ctx.needs_input_grad[2]) else None
        return d_chain, dw0_out, dw1_out, None, None, None, None, None, None, None


class _TapeMergeNVFP4MLPFn(torch.autograd.Function):
    """Fused Phase-2 AttnRes Merge + Wave-6 Stage-2 NVFP4 + Gluon ReLU^2 MLP (0 BF16 `h_norm` HBM round-trip!)."""

    @staticmethod
    def forward(
        ctx: Any,
        h_p1: torch.Tensor,
        L_p1: torch.Tensor,
        p: torch.Tensor,
        w_q: torch.Tensor,
        nw: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        regs: torch.Tensor | None,
        amax_ring: torch.Tensor | None,
        eps_ar: float,
        norm_eps: float,
        B: int,
        L_tok: int,
        use_rht: bool,
        use_bwd_sr: bool,
        use_gluon_fwd: bool,
        use_gluon_bwd: bool,
        save_hpre_fp8: bool,
        headrooms: tuple[float, ...],
        grad_en: bool,
        stats_sink: list[Any] | None,
    ) -> torch.Tensor:
        assert _NV4 is not None
        ctx.set_materialize_grads(False)
        has_regs = regs is not None
        R_prefix = int(regs.shape[1]) if (has_regs and regs is not None) else 0
        M_sp, D = int(h_p1.shape[0]), int(h_p1.shape[1])
        M_total = int(B * (R_prefix + L_tok)) if has_regs else M_sp

        # [GB-P2-7 / Stage-0 P5#4] Respect effective grad state (including reentrant checkpoint pass-1)
        # so `torch.no_grad()` inference NEVER mutates `amax_ring` while reentrant checkpoint pass-1 matches recompute!
        g_en = bool(grad_en)
        reentrant_p1 = bool(g_en and (not torch.is_grad_enabled()) and _NV4._is_checkpoint_first_pass())
        need_h1 = bool(g_en and (reentrant_p1 or ctx.needs_input_grad[0] or ctx.needs_input_grad[1]))
        need_p = bool(g_en and (reentrant_p1 or ctx.needs_input_grad[2]))
        need_wq = bool(g_en and ctx.needs_input_grad[3])
        need_nw = bool(g_en and ctx.needs_input_grad[4])
        need_w1 = bool(g_en and ctx.needs_input_grad[5])
        need_w2 = bool(g_en and ctx.needs_input_grad[6])
        need_regs = bool(g_en and has_regs and (reentrant_p1 or ctx.needs_input_grad[7]))
        need_norm_bwd = need_h1 or need_p or need_wq or need_nw or need_regs
        need_dh = need_norm_bwd or need_w1
        need_bwd = need_dh or need_w2
        empty = h_p1.new_empty((0,))
        delayed = bool(amax_ring is not None and need_bwd)

        # [GB-P0-1] Align `p` & `regs` to forward `h_p1.dtype` (zero-copy when already matching!)
        p_orig_dtype = p.dtype
        p_orig_shape = p.shape
        p_fwd = p if p.dtype == h_p1.dtype else p.to(dtype=h_p1.dtype)
        regs_orig_dtype = regs.dtype if (has_regs and regs is not None) else h_p1.dtype
        regs_fwd = (regs if regs.dtype == h_p1.dtype else regs.to(dtype=h_p1.dtype)) if (has_regs and regs is not None) else None

        with torch.amp.autocast("cuda", enabled=False):
            if amax_ring is not None and need_bwd and (not _NV4._is_checkpoint_recomputing()):
                _NV4._nvfp4_rotate_amax_ring_v1(amax_ring)
            elif (
                (not delayed)
                and _NV4._fwd_col_sr(use_bwd_sr)
                and need_w1
                and h_p1.is_cuda
                and (not _NV4._is_checkpoint_recomputing())
            ):
                _NV4._advance_gpu_sr_seed(h_p1.device)

            # Stage 1 (Kernel 3 OUT_MODE=2): Phase-2 merge + optional [regs, h] + rstd + zero-pass s_global!
            need_p2_stats = need_norm_bwd or (stats_sink is not None)
            x_sum_raw, _hs, rstd_buf, alpha_p, one_m_a, r_p, s_p, s_glob_row, s_glob_col = _launch_p2_rmsnorm_fwd(
                h_p1,
                L_p1,
                p_fwd,
                w_q,
                norm_weight=nw,
                regs=regs_fwd,
                eps_ar=float(eps_ar),
                norm_eps=float(norm_eps),
                L_tok=L_tok,
                out_mode=2,
                save_bwd=need_p2_stats,
                use_rht=bool(use_rht),
            )
            if stats_sink is not None:
                stats_sink.append((alpha_p.detach(), one_m_a.detach()))
            x_sum_2d = x_sum_raw.reshape(M_total, D)
            nw_c = nw.contiguous()

            # Stage 2: L2-hot 128x128 single-load tcgen05 Q64 RHT + SWIZZLE_32_4_4 NVFP4 quant!
            need_row = True
            need_col = bool(need_w1)
            R_pad = _NV4._pad_up(M_total, 64) if need_col else _NV4._pad_up(M_total, 16)
            num_r_tiles = _ceil_div(R_pad, 128)
            num_c_tiles = _ceil_div(D, 128)
            num_c_atoms = D // 64
            num_r_atoms = R_pad // 64 if need_col else 1

            q_row_u8 = torch.empty((R_pad, D // 2), device=x_sum_2d.device, dtype=torch.uint8)
            s_row_u8 = torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=x_sum_2d.device, dtype=torch.uint8)
            if need_col:
                q_col_u8 = torch.empty((D, R_pad // 2), device=x_sum_2d.device, dtype=torch.uint8)
                s_col_u8 = torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=x_sum_2d.device, dtype=torch.uint8)
            else:
                q_col_u8 = torch.empty((0,), device=x_sum_2d.device, dtype=torch.uint8)
                s_col_u8 = torch.empty((0,), device=x_sum_2d.device, dtype=torch.uint8)

            q64_mat = _NV4.get_rht64_block_diag_bf16(x_sum_2d.device) if use_rht else x_sum_2d
            use_ptx = _NV4._is_blackwell_cuda(x_sum_2d.device)
            q_row_u16 = q_row_u8.view(torch.uint16)
            s_row_u32 = s_row_u8.view(-1).view(torch.uint32)
            q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
            s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

            # [CARBON-GB-P1-2 / GB-P2-8 / Stage-0 P4#12] Record/replay host+GPU col-SR seed across checkpoint recompute!
            sr_col_on = bool(_NV4._fwd_col_sr(use_bwd_sr) and need_col)
            recomputing_ar = _NV4._is_checkpoint_recomputing()
            ckpt_pass1_ar = _NV4._is_checkpoint_first_pass()
            replay_ar = (
                _NV4._ckpt_pop("attnres_gluon_x")
                if (recomputing_ar and sr_col_on and not torch.compiler.is_compiling())
                else None
            )
            if replay_ar is not None:
                col_seed, sr_seed_ov = replay_ar
                sr_seed_buf = sr_seed_ov if sr_seed_ov is not None else _NV4._get_gpu_sr_seed_buf(x_sum_2d.device)
            else:
                col_seed = (_NV4._next_sr_seed() & 0x7FFFFFFF) if sr_col_on else 0
                sr_seed_buf = _NV4._get_gpu_sr_seed_buf(x_sum_2d.device)
                if ckpt_pass1_ar and sr_col_on and (not torch.compiler.is_compiling()):
                    gpu_snap_ar = sr_seed_buf.clone() if x_sum_2d.is_cuda else None
                    _NV4._ckpt_record("attnres_gluon_x", (col_seed, gpu_snap_ar))
            s2_args = (
                x_sum_2d, rstd_buf, nw_c, q64_mat, s_glob_row, s_glob_col,
                q_row_u16, s_row_u32, q_col_u16, s_col_u32, sr_seed_buf,
                M_total, R_pad, D, num_c_atoms, num_r_atoms, col_seed,
            )
            s2_kw = {
                "USE_RHT": bool(use_rht),
                "USE_PTX": use_ptx,
                "NEED_ROW": need_row,
                "NEED_COL": need_col,
                "SR_COL": sr_col_on,
                "USE_GPU_SEED": sr_col_on,
                "num_warps": 4,
            }
            s2_key = (
                "ar_mlp_rn_s2",
                x_sum_2d.device.index,
                x_sum_2d.dtype,
                nw_c.dtype,
                q64_mat.dtype,
                _ptr_align_mask(
                    x_sum_2d, rstd_buf, nw_c, q64_mat, s_glob_row, s_glob_col,
                    q_row_u16, s_row_u32, q_col_u16, s_col_u32, sr_seed_buf,
                ),
                _int_spec_tag(M_total),
                _int_spec_tag(R_pad),
                _int_spec_tag(D),
                _int_spec_tag(num_c_atoms),
                _int_spec_tag(num_r_atoms),
                bool(use_rht),
                use_ptx,
                need_row,
                need_col,
                sr_col_on,
            )
            _fast_triton_launch(
                _NV4._rmsnorm_nvfp4_single_load_128x128_kernel,
                s2_key,
                (num_r_tiles, num_c_tiles),
                s2_args,
                s2_kw,
                x_sum_2d.device,
            )
            # Free `x_sum` immediately! Backward reconstructs `hv` bit-exact in K4 (`-1.07 GiB` VRAM @ mbs=4!).
            del x_sum_raw, x_sum_2d

            h2_row = q_row_u8.view(torch.float4_e2m1fn_x2)
            sh2_row = s_row_u8.view(torch.float8_e4m3fn)
            h2_col_t = q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else empty
            sh2_col = s_col_u8.view(torch.float8_e4m3fn) if need_col else empty

            w1c = w1.contiguous()
            w2c = w2.contiguous()
            fwd_col_sr = _NV4._fwd_col_sr(use_bwd_sr)

            if delayed:
                assert amax_ring is not None
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _NV4._nvfp4_single_load_delayed_v1(
                    w1c, empty, amax_ring, _NV4.SITE_W1, float(headrooms[_NV4.SITE_W1]), 0,
                    bool(use_rht), False, True, 0, True, need_norm_bwd, False,
                    use_sr_col=fwd_col_sr, is_weight=True, advance_sr_seed=False,
                )
            else:
                w1_row, sw1_row, w1_col_t, sw1_col, sw1_g = _NV4._nvfp4_quant_dual_auto_sr_v1(
                    w1c, empty, 0, bool(use_rht), False, True, need_norm_bwd,
                    use_sr_col=fwd_col_sr, is_weight=True,
                )

            _gluon_nv4 = _NV4._get_nvfp4_gluon_sm103() if (delayed and use_gluon_fwd) else None
            M_pad_h2 = int(h2_row.shape[0])
            K_h2 = int(h2_row.shape[1]) * 2
            N_ff_w1 = int(w1c.shape[0])
            gluon_br_replay = (
                _NV4._ckpt_pop("attnres_gluon_br")
                if (recomputing_ar and amax_ring is not None and not torch.compiler.is_compiling())
                else None
            )
            if gluon_br_replay is not None:
                use_gluon_ar_a = bool(gluon_br_replay)
            else:
                use_gluon_ar_a = bool(
                    _gluon_nv4 is not None
                    and amax_ring is not None
                    and _gluon_nv4._can_use_gluon_nvfp4_mlp(M_pad_h2, K_h2, N_ff_w1, amax_ring, _NV4.SITE_A)
                )
                if ckpt_pass1_ar and amax_ring is not None and (not torch.compiler.is_compiling()):
                    _NV4._ckpt_record("attnres_gluon_br", use_gluon_ar_a)
            if use_gluon_ar_a and _gluon_nv4 is not None and amax_ring is not None:
                h_pre_pad, a_row, sa_row, a_col_t, sa_col, sa_g = _gluon_nv4.nvfp4_gluon_w1_relu2_quant_fwd(
                    h2_row, sh2_row, s_glob_row, w1_row, sw1_row, sw1_g, amax_ring,
                    M=M_total, headroom=float(headrooms[_NV4.SITE_A]), use_rht=bool(use_rht),
                    need_row=True, need_col=bool(need_w2), save_hpre=need_dh,
                    save_hpre_fp8=bool(save_hpre_fp8), return_padded_hpre=True, track_next_amax=True,
                    **_NV4._gluon_sr_col_kw(_gluon_nv4, fwd_col_sr),
                )
                del h2_row, sh2_row, w1_row, sw1_row
                w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _NV4._nvfp4_single_load_delayed_v1(
                    w2c, empty, amax_ring, _NV4.SITE_W2, float(headrooms[_NV4.SITE_W2]), 0,
                    bool(use_rht), False, True, 0, True, need_dh, False,
                    use_sr_col=fwd_col_sr, is_weight=True, advance_sr_seed=False,
                )
            else:
                h_pre_pad = _NV4._nvfp4_scaled_mm(h2_row, sh2_row, s_glob_row, w1_row.t(), sw1_row, sw1_g)
                del h2_row, sh2_row, w1_row, sw1_row
                h_pre = h_pre_pad.narrow(0, 0, M_total) if h_pre_pad.shape[0] != M_total else h_pre_pad
                if delayed:
                    assert amax_ring is not None
                    a_row, sa_row, a_col_t, sa_col, sa_g = _NV4._nvfp4_single_load_delayed_v1(
                        h_pre, empty, amax_ring, _NV4.SITE_A, float(headrooms[_NV4.SITE_A]), 1,
                        bool(use_rht), False, True, 0, True, bool(need_w2), False,
                        use_sr_col=fwd_col_sr, advance_sr_seed=False,
                    )
                    w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _NV4._nvfp4_single_load_delayed_v1(
                        w2c, empty, amax_ring, _NV4.SITE_W2, float(headrooms[_NV4.SITE_W2]), 0,
                        bool(use_rht), False, True, 0, True, need_dh, False,
                        use_sr_col=fwd_col_sr, is_weight=True, advance_sr_seed=False,
                    )
                else:
                    a_row, sa_row, a_col_t, sa_col, sa_g = _NV4._nvfp4_quant_dual_auto_sr_v1(
                        h_pre, empty, 1, bool(use_rht), False, True, bool(need_w2),
                        use_sr_col=fwd_col_sr,
                    )
                    w2_row, sw2_row, w2_col_t, sw2_col, sw2_g = _NV4._nvfp4_quant_dual_auto_sr_v1(
                        w2c, empty, 0, bool(use_rht), False, True, need_dh,
                        use_sr_col=fwd_col_sr, is_weight=True,
                    )

            mlp_out = _NV4._nvfp4_scaled_mm(a_row, sa_row, sa_g, w2_row.t(), sw2_row, sw2_g)
            del a_row, sa_row, w2_row, sw2_row
            if mlp_out.shape[0] != M_total:
                mlp_out = mlp_out.narrow(0, 0, M_total)

        if need_bwd:
            ctx.save_for_backward(
                regs_fwd if (need_norm_bwd and has_regs and regs_fwd is not None) else empty,
                rstd_buf if need_norm_bwd else empty,
                nw_c if need_norm_bwd else empty,
                h_p1 if need_norm_bwd else empty,
                p_fwd if need_norm_bwd else empty,
                w_q if need_norm_bwd else empty,
                alpha_p if need_norm_bwd else empty,
                one_m_a if need_norm_bwd else empty,
                r_p if need_norm_bwd else empty,
                s_p if need_norm_bwd else empty,
                h_pre_pad if need_dh else empty,
                h2_col_t, sh2_col, s_glob_col,
                w1_col_t, sw1_col, sw1_g,
                a_col_t, sa_col, sa_g,
                w2_col_t, sw2_col, sw2_g,
            )
            ctx.amax_ring = amax_ring
            ctx.meta = (
                M_total, B, L_tok, R_prefix, has_regs,
                bool(use_rht), bool(use_bwd_sr), bool(use_gluon_bwd), delayed, headrooms,
                L_p1.dtype, p_orig_dtype, p_orig_shape, nw.dtype, w1.dtype, w2.dtype, regs_orig_dtype,
            )

        if has_regs:
            return mlp_out.view(B, R_prefix + L_tok, w2c.shape[0])
        return mlp_out

    @staticmethod
    def backward(ctx: Any, grad_mlp_out: torch.Tensor | None):
        assert _NV4 is not None
        if grad_mlp_out is None:
            return (None,) * 21

        need_h1 = bool(ctx.needs_input_grad[0])
        need_L1 = bool(ctx.needs_input_grad[1])
        need_p = bool(ctx.needs_input_grad[2])
        need_wq = bool(ctx.needs_input_grad[3])
        need_nw = bool(ctx.needs_input_grad[4])
        need_w1 = bool(ctx.needs_input_grad[5])
        need_w2 = bool(ctx.needs_input_grad[6])
        (
            M_total, B, L_tok, R_prefix, has_regs,
            use_rht, use_bwd_sr, use_gluon_bwd, delayed, headrooms,
            L_dtype, p_dtype, p_shape, nw_dtype, w1_dtype, w2_dtype, regs_dtype,
        ) = ctx.meta
        need_regs = bool(has_regs and ctx.needs_input_grad[7])
        need_norm_bwd = need_h1 or need_L1 or need_p or need_wq or need_nw or need_regs
        need_dh = need_norm_bwd or need_w1
        if not (need_dh or need_w2):
            return (None,) * 21

        (
            regs_fwd, rstd_buf, nw_c, h_p1, p_fwd, w_q, alpha_p, one_m_a, r_p, s_p,
            h_pre_pad,
            h2_col_t, sh2_col, sh2_g,
            w1_col_t, sw1_col, sw1_g,
            a_col_t, sa_col, sa_g,
            w2_col_t, sw2_col, sw2_g,
        ) = ctx.saved_tensors
        amax_ring = ctx.amax_ring

        dy = grad_mlp_out.reshape(M_total, -1).contiguous()
        empty = dy.new_empty((0,))

        dh_p1_out = dL_p1_out = dp_out = dw_q_out = dnw_out = dw1_out = dw2_out = dregs_out = None

        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _NV4._nvfp4_single_load_delayed_v1(
                    dy, empty, amax_ring, _NV4.SITE_DY, float(headrooms[_NV4.SITE_DY]), 0,
                    use_rht, use_bwd_sr, True, 0, need_dh, need_w2, False, advance_sr_seed=False,
                )
            else:
                dy_row, sdy_row, dy_col_t, sdy_col, sdy_g = _NV4._nvfp4_quant_dual_auto_sr_v1(
                    dy, empty, 0, use_rht, use_bwd_sr, need_dh, need_w2,
                )

            if need_w2:
                dw2_dt = w2_dtype if w2_dtype in (torch.float32, torch.bfloat16) else torch.bfloat16
                dw2_raw = _NV4._nvfp4_scaled_mm(dy_col_t, sdy_col, sdy_g, a_col_t.t(), sa_col, sa_g, output_dtype=dw2_dt)
                dw2_out = dw2_raw.to(dtype=w2_dtype) if dw2_raw.dtype != w2_dtype else dw2_raw
            del dy_col_t, sdy_col

            if need_dh:
                _gluon_nv4 = _NV4._get_nvfp4_gluon_sm103() if (delayed and use_gluon_bwd) else None
                M_pad_dy = int(dy_row.shape[0])
                K_dy = int(dy_row.shape[1]) * 2
                N_ff_w2 = int(w2_col_t.shape[0])
                if (
                    _gluon_nv4 is not None
                    and amax_ring is not None
                    and _gluon_nv4._can_use_gluon_nvfp4_mlp(M_pad_dy, K_dy, N_ff_w2, amax_ring, _NV4.SITE_DH)
                ):
                    dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _gluon_nv4.nvfp4_gluon_da_drelu2_quant_bwd(
                        dy_row, sdy_row, sdy_g, w2_col_t, sw2_col, sw2_g, h_pre_pad, amax_ring,
                        M=M_total, headroom=float(headrooms[_NV4.SITE_DH]),
                        use_rht=use_rht, use_sr=use_bwd_sr,
                        need_row=need_norm_bwd, need_col=need_w1, track_next_amax=True,
                    )
                    del dy_row, sdy_row
                else:
                    da_pad = _NV4._nvfp4_scaled_mm(dy_row, sdy_row, sdy_g, w2_col_t.t(), sw2_col, sw2_g)
                    del dy_row, sdy_row
                    da = da_pad.narrow(0, 0, M_total) if da_pad.shape[0] != M_total else da_pad
                    h_pre = h_pre_pad.narrow(0, 0, M_total) if h_pre_pad.shape[0] != M_total else h_pre_pad
                    if h_pre.dtype == torch.float8_e4m3fn:
                        h_pre = h_pre.to(dtype=da.dtype)
                    if delayed:
                        assert amax_ring is not None
                        dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _NV4._nvfp4_single_load_delayed_v1(
                            h_pre, da, amax_ring, _NV4.SITE_DH, float(headrooms[_NV4.SITE_DH]), 2,
                            use_rht, use_bwd_sr, True, 0, need_norm_bwd, need_w1, False, advance_sr_seed=False,
                        )
                    else:
                        dh_row, sdh_row, dh_col_t, sdh_col, sdh_g = _NV4._nvfp4_quant_dual_auto_sr_v1(
                            h_pre, da, 2, use_rht, use_bwd_sr, need_norm_bwd, need_w1,
                        )
                    del da, da_pad

                if need_w1:
                    dw1_dt = w1_dtype if w1_dtype in (torch.float32, torch.bfloat16) else torch.bfloat16
                    dw1_raw = _NV4._nvfp4_scaled_mm(dh_col_t, sdh_col, sdh_g, h2_col_t.t(), sh2_col, sh2_g, output_dtype=dw1_dt)
                    dw1_out = dw1_raw.to(dtype=w1_dtype) if dw1_raw.dtype != w1_dtype else dw1_raw
                del dh_col_t, sdh_col

                if need_norm_bwd:
                    dh2_pad = _NV4._nvfp4_scaled_mm(dh_row, sdh_row, sdh_g, w1_col_t.t(), sw1_col, sw1_g)
                    del dh_row, sdh_row
                    dh2 = dh2_pad.narrow(0, 0, M_total) if dh2_pad.shape[0] != M_total else dh2_pad
                    dh1_r, dL1_r, dp_r, dwq_r, dnw_r, dregs_r = _launch_p2_rmsnorm_bwd(
                        dh2,
                        None,
                        rstd_buf,
                        nw_c,
                        regs_fwd if has_regs else None,
                        h_p1,
                        p_fwd,
                        w_q,
                        alpha_p,
                        one_m_a,
                        r_p,
                        s_p,
                        B=B,
                        L_tok=L_tok,
                        R_prefix=R_prefix,
                        has_norm=True,
                        has_regs=has_regs,
                        h_save_is_interleaved=False,
                        reconstruct_h=True,
                    )
                    del dh2, dh2_pad
                    if need_h1:
                        dh_p1_out = dh1_r
                    if need_L1:
                        dL_p1_out = dL1_r.to(dtype=L_dtype)
                    if need_p:
                        dp_out = (dp_r.to(dtype=p_dtype) if dp_r.dtype != p_dtype else dp_r).view(p_shape)
                    if need_wq:
                        dw_q_out = dwq_r
                    if need_nw and dnw_r is not None:
                        dnw_out = dnw_r.to(dtype=nw_dtype)
                    if need_regs and dregs_r is not None:
                        dregs_out = dregs_r.to(dtype=regs_dtype)

        return (
            dh_p1_out, dL_p1_out, dp_out, dw_q_out, dnw_out, dw1_out, dw2_out, dregs_out,
        ) + (None,) * 13


# =============================================================================
# 7. Public `AttnResSession` & `AttnResPhase1Handle` API (`#1088` + Pass-2 `#1120`)
# =============================================================================


class AttnResPhase1Handle:
    """Handle returned by `session.phase1(q_indices)` holding batched `(h_p1, L_p1)` slots."""

    __slots__ = (
        "_h_list",
        "_L_list",
        "q_indices",
        "num_sources",
        "_B",
        "_L_tok",
        "_first_regs_fused",
        "_first_regs_ref",
        "_alpha_list",
    )

    def __init__(
        self,
        h_list: list[torch.Tensor],
        L_list: list[torch.Tensor],
        q_indices: tuple[int, ...],
        num_sources: int,
        *,
        B: int,
        L_tok: int,
        first_regs_fused: bool = False,
        first_regs_ref: torch.Tensor | None = None,
        alpha_list: list[torch.Tensor] | None = None,
    ) -> None:
        self._h_list = h_list
        self._L_list = L_list
        self.q_indices = q_indices
        self.num_sources = int(num_sources)
        self._B = int(B)
        self._L_tok = int(L_tok)
        self._first_regs_fused = bool(first_regs_fused)
        self._first_regs_ref = first_regs_ref
        self._alpha_list = alpha_list

    def get(self, local_idx: int, regs: torch.Tensor | None = None) -> torch.Tensor:
        """Return Phase-1 output `h_p1[local_idx]` (`[M, D]`), optionally interleaved with `regs` (`[B, R+L_tok, D]`)."""
        idx = int(local_idx)
        h = self._h_list[idx]
        if idx == 0 and self._first_regs_fused:
            if regs is not None and self._first_regs_ref is not None and regs is not self._first_regs_ref:
                raise ValueError(
                    "AttnResPhase1Handle.get(0, regs=...) received a different `regs` tensor than "
                    "`phase1(..., first_regs=...)`."
                )
            return h
        if regs is None:
            return h
        B_eff = int(regs.shape[0])
        L_eff = int(h.shape[0] // B_eff) if self._L_tok <= 0 else self._L_tok
        return torch.cat([regs.to(dtype=h.dtype), h.view(B_eff, L_eff, -1)], dim=1)


class AttnResSession:
    """Stateful per-forward AttnRes driver supporting Block `N=4`/`N=8`, Full `S_sched=2`, & Dual-Tap.

    Automatically uses the zero-RMW eager `AttnResTape` spine in eager / CUDA-Graph execution and
    the pure-functional `second_opt::attnres_*` custom ops under `torch.compiler.is_compiling()`.
    Natively accepts zero-copy strided `[B, L_tok, D]` spatial views (`stride == ((R+L)*D, D, 1)`).
    """

    SUPPORTS_STRIDED_SPATIAL_VIEW: bool = True

    def __init__(
        self,
        queries: torch.Tensor,
        *,
        eps: float = 1e-6,
        B: int = 1,
        L_tok: int = 0,
        use_triton: bool | None = None,
        record_stats: bool = False,
    ) -> None:
        if queries.ndim != 2:
            raise ValueError(f"Expected 2D `queries` [Q, D], got shape {tuple(queries.shape)}")
        self._tape = _AttnResTape(
            queries,
            eps=float(eps),
            B=int(B),
            L_tok=int(L_tok),
            use_triton=use_triton,
            record_stats=bool(record_stats),
        )
        self._chain_tok: torch.Tensor | None = None

    @property
    def num_sources(self) -> int:
        return len(self._tape.compiled_sources) if self._tape.compiled_mode else len(self._tape.sources)

    def get_stats(self) -> dict[int, dict[str, Any]]:
        """Return exact `_PyTorchAttnResSession`-compatible telemetry (`dict[q_idx, {mean_alpha, entropy, n_sources}]`)."""
        return dict(self._tape.stats)

    def _prepare_spatial_input(self, x: torch.Tensor, *, reg_prefix: int = 0) -> torch.Tensor:
        """Preserve zero-copy 3D strided `[B, L_tok, D]` views without triggering `.contiguous()` copies."""
        t = x[:, int(reg_prefix) :, :] if int(reg_prefix) > 0 else x
        D = int(t.shape[-1])
        if t.ndim == 2:
            out = t
            M_x = int(t.shape[0])
        elif t.ndim == 3:
            B_x, L_x = int(t.shape[0]), int(t.shape[1])
            if self._tape.L_tok <= 0:
                self._tape.B = B_x
                self._tape.L_tok = L_x
            M_x = B_x * L_x
            s0, s1, s2 = int(t.stride(0)), int(t.stride(1)), int(t.stride(2))
            if s2 == 1 and (L_x <= 1 or s1 == D):
                if B_x <= 1 or s0 == L_x * D:
                    out = t.view(M_x, D)
                elif D > 0 and s0 > L_x * D and (s0 % D == 0):
                    # Keep zero-copy 3D strided view!
                    out = t
                else:
                    out = t.reshape(M_x, D)
            else:
                out = t.reshape(M_x, D)
        else:
            out = t.reshape(-1, D)
            M_x = int(out.shape[0])
        if self._tape.M == 0:
            self._tape.M = M_x
            if self._tape.L_tok <= 0:
                self._tape.L_tok = int(M_x // max(self._tape.B, 1))
        return out

    def _flatten_spatial(self, x: torch.Tensor) -> torch.Tensor:
        return _spatial_to_2d(self._prepare_spatial_input(x))

    def commit(
        self,
        a: torch.Tensor,
        c: torch.Tensor | None = None,
        *,
        future_q_indices: tuple[int, ...] | None = None,
        a_reg_prefix: int = 0,
        c_reg_prefix: int = 0,
    ) -> int:
        """Commit `b = a + c` (or `a`), cache FP32 `inv_rms` & future logits `S[k, q]`, return slot `k`."""
        tape = self._tape
        if future_q_indices is None:
            q_tuple = tuple(range(int(tape.queries.shape[0])))
        else:
            q_tuple = tuple(int(q) for q in future_q_indices)

        if tape.compiled_mode:
            a_2d = _spatial_to_2d(self._prepare_spatial_input(a, reg_prefix=a_reg_prefix))
            c_2d = _spatial_to_2d(self._prepare_spatial_input(c, reg_prefix=c_reg_prefix)) if c is not None else None
            w_rem = _select_queries_rows(tape.queries, q_tuple)
            b_k, _r_k, S_k = _attnres_commit_op(a_2d, c_2d, w_rem, tape.eps)
            slot_k = len(tape.compiled_sources)
            tape.compiled_sources.append(b_k)
            tape.compiled_S_maps.append({q_idx: S_k[i] for i, q_idx in enumerate(q_tuple)})
            return slot_k

        a_in = self._prepare_spatial_input(a, reg_prefix=a_reg_prefix)
        c_in = self._prepare_spatial_input(c, reg_prefix=c_reg_prefix) if c is not None else None
        slot_k = len(tape.sources)
        use_triton = _can_use_triton_tensor(a_in, tape.use_triton_pref)

        if not torch.is_grad_enabled():
            w_rem = _select_queries_rows(tape.queries_det, q_tuple)
            if use_triton:
                b_k, r_k, S_k = _launch_commit_fwd(a_in, c_in, w_rem, tape.eps, allow_alias=True)
            else:
                b_k, r_k, S_k = attnres_commit_ref(a_in, c_in, w_rem, eps=tape.eps)
            tape.sources.append(b_k.detach())
            tape.inv_rms.append(r_k)
            tape.logits_by_source.append({q_idx: S_k[i] for i, q_idx in enumerate(q_tuple)})
            tape.future_qs_by_source.append(q_tuple)
            return slot_k

        # Resolve CUDA autocast cleanly (preserving float64!)
        if a_in.is_cuda and torch.is_autocast_enabled("cuda") and a_in.dtype == torch.float32:
            dt = torch.get_autocast_dtype("cuda")
            a_in = a_in.to(dtype=dt)
            if c_in is not None and c_in.dtype == torch.float32:
                c_in = c_in.to(dtype=dt)
            use_triton = _can_use_triton_tensor(a_in, tape.use_triton_pref)

        new_chain = _TapeCommitFn.apply(
            a_in,
            c_in,
            tape.queries,
            self._chain_tok,
            tape,
            slot_k,
            q_tuple,
            use_triton,
        )
        self._chain_tok = new_chain
        return slot_k

    def _gather_compiled(self, q_tuple: tuple[int, ...]) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        tape = self._tape
        K = len(tape.compiled_sources)
        if K == 0:
            raise RuntimeError("AttnResSession.phase1 called before any source was committed.")
        if K > MAX_ATTNRES_SOURCES:
            raise ValueError(f"AttnRes supports up to {MAX_ATTNRES_SOURCES} sources, got {K}")
        s_rows = []
        for q_idx in q_tuple:
            q_src = [tape.compiled_S_maps[k][q_idx] for k in range(K)]
            s_rows.append(torch.stack(q_src, dim=0))
        S_blk = torch.stack(s_rows, dim=0)  # [S, K, M]
        b_slots: list[torch.Tensor | None] = list(tape.compiled_sources) + [None] * (MAX_ATTNRES_SOURCES - K)
        h_all: list[torch.Tensor] = []
        L_all: list[torch.Tensor] = []
        alpha_chunks: list[torch.Tensor] = []
        for start in range(0, len(q_tuple), MAX_ATTNRES_BATCH_Q):
            end = min(len(q_tuple), start + MAX_ATTNRES_BATCH_Q)
            h_stk, L_stk, a_stk = _attnres_gather_op(S_blk[start:end], *b_slots, K)
            for i in range(end - start):
                h_all.append(h_stk[i])
                L_all.append(L_stk[i])
            alpha_chunks.append(a_stk)
        return h_all, L_all, torch.cat(alpha_chunks, dim=0)

    def phase1(
        self,
        q_indices: tuple[int, ...],
        *,
        first_regs: torch.Tensor | None = None,
    ) -> AttnResPhase1Handle:
        """Batched Phase-1 gather over all committed slots `0..K-1` (`K in 1..18`, arbitrary `S >= 1`)."""
        tape = self._tape
        q_tuple = tuple(int(q) for q in q_indices)
        if not q_tuple:
            raise ValueError("phase1 requires at least one query index.")

        if tape.compiled_mode:
            K = len(tape.compiled_sources)
            h_list, L_list, a_all = self._gather_compiled(q_tuple)
            fused_regs = False
            if first_regs is not None:
                B_eff = int(first_regs.shape[0])
                L_eff = int(h_list[0].shape[0] // B_eff) if tape.L_tok <= 0 else tape.L_tok
                h_list[0] = torch.cat([first_regs.to(dtype=h_list[0].dtype), h_list[0].view(B_eff, L_eff, -1)], dim=1)
                fused_regs = True
            return AttnResPhase1Handle(
                h_list, L_list, q_tuple, K,
                B=tape.B, L_tok=tape.L_tok,
                first_regs_fused=fused_regs, first_regs_ref=first_regs,
                alpha_list=None,
            )

        K = len(tape.sources)
        if K == 0:
            raise RuntimeError("AttnResSession.phase1 called before any source was committed.")
        if K > MAX_ATTNRES_SOURCES:
            raise ValueError(f"AttnRes supports up to {MAX_ATTNRES_SOURCES} sources, got {K}")

        b0 = tape.sources[0]
        M, D = _spatial_md(b0)
        use_triton = _can_use_triton_tensor(b0, tape.use_triton_pref)

        if not torch.is_grad_enabled():
            h_all: list[torch.Tensor] = []
            L_all: list[torch.Tensor] = []
            alpha_all: list[torch.Tensor] | None = [] if tape.record_stats else None
            for start in range(0, len(q_tuple), MAX_ATTNRES_BATCH_Q):
                sub_q = q_tuple[start : start + MAX_ATTNRES_BATCH_Q]
                sub_regs = first_regs if start == 0 else None
                s_rows = [torch.stack([tape.logits_by_source[k][q] for k in range(K)], dim=0) for q in sub_q]
                S_blk = torch.stack(s_rows, dim=0)
                if K == 1:
                    L_sub = S_blk[:, 0, :]
                    b0_2d = b0 if (b0.ndim == 2 and b0.is_contiguous()) else _spatial_to_2d(b0).contiguous()
                    if sub_regs is not None:
                        B_eff = int(sub_regs.shape[0])
                        L_eff = int(M // B_eff) if tape.L_tok <= 0 else tape.L_tok
                        h0 = torch.cat([sub_regs.to(dtype=b0_2d.dtype), b0_2d.view(B_eff, L_eff, D)], dim=1)
                    else:
                        h0 = b0_2d
                    h_sub = [h0] + [b0_2d for _ in range(1, len(sub_q))]
                    if tape.record_stats and alpha_all is not None:
                        for q_idx in sub_q:
                            a_km = torch.ones((1, M), device=b0.device, dtype=torch.float32)
                            _record_alpha_stat(tape, q_idx, a_km)
                            alpha_all.append(a_km)
                elif use_triton:
                    h_sub, L_sub, a_sub = _launch_phase1_gather_fwd(
                        tape.sources[:K], S_blk, first_regs=sub_regs, L_tok=tape.L_tok, store_alpha=True,
                    )
                    if tape.record_stats and alpha_all is not None:
                        for si, q_idx in enumerate(sub_q):
                            a_km = a_sub[si].detach().float()
                            _record_alpha_stat(tape, q_idx, a_km)
                            alpha_all.append(a_km)
                else:
                    h_stk, L_sub, a_sub = attnres_gather_ref(tape.sources[:K], S_blk)
                    h_sub = [h_stk[i] for i in range(len(sub_q))]
                    if sub_regs is not None:
                        B_eff = int(sub_regs.shape[0])
                        L_eff = int(M // B_eff) if tape.L_tok <= 0 else tape.L_tok
                        h_sub[0] = torch.cat([sub_regs.to(dtype=b0.dtype), h_sub[0].view(B_eff, L_eff, D)], dim=1)
                    if tape.record_stats and alpha_all is not None:
                        for si, q_idx in enumerate(sub_q):
                            a_km = a_sub[si].detach().float()
                            _record_alpha_stat(tape, q_idx, a_km)
                            alpha_all.append(a_km)
                h_all.extend(h_sub)
                L_all.extend([L_sub[i] for i in range(len(sub_q))])
            return AttnResPhase1Handle(
                h_all, L_all, q_tuple, K,
                B=tape.B, L_tok=tape.L_tok,
                first_regs_fused=(first_regs is not None), first_regs_ref=first_regs,
                alpha_list=alpha_all,
            )

        assert self._chain_tok is not None
        h_all = []
        L_all = []
        alpha_all = [] if tape.record_stats else None
        for start in range(0, len(q_tuple), MAX_ATTNRES_BATCH_Q):
            sub_q = q_tuple[start : start + MAX_ATTNRES_BATCH_Q]
            sub_regs = first_regs if start == 0 else None
            gid = tape.gather_counter
            tape.gather_counter += 1
            outs = _TapeGatherFn.apply(
                self._chain_tok, sub_regs, tape, sub_q, K, gid, use_triton,
            )
            sq = len(sub_q)
            h_all.extend(outs[:sq])
            L_all.extend(outs[sq : 2 * sq])
            self._chain_tok = outs[2 * sq]
            if tape.record_stats and alpha_all is not None:
                alpha_all.extend(tape._gather_alphas.pop(gid, []))

        return AttnResPhase1Handle(
            h_all, L_all, q_tuple, K,
            B=tape.B, L_tok=tape.L_tok,
            first_regs_fused=(first_regs is not None), first_regs_ref=first_regs,
            alpha_list=alpha_all,
        )

    def _record_phase2_stat(
        self,
        p1: AttnResPhase1Handle,
        idx: int,
        q_idx: int,
        alpha_p: torch.Tensor,
        one_m_a: torch.Tensor,
    ) -> None:
        tape = self._tape
        if not tape.record_stats or p1._alpha_list is None or idx >= len(p1._alpha_list):
            return
        with torch.no_grad():
            a_p1 = p1._alpha_list[idx]
            full_alpha = torch.cat(
                [a_p1 * one_m_a.detach().float().unsqueeze(0), alpha_p.detach().float().unsqueeze(0)],
                dim=0,
            )
            _record_alpha_stat(tape, q_idx, full_alpha)

    def phase2_merge(
        self,
        p1: AttnResPhase1Handle,
        local_idx: int,
        partial: torch.Tensor,
        *,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
        regs: torch.Tensor | None = None,
        partial_reg_prefix: int = 0,
    ) -> torch.Tensor:
        """Exact binary online-softmax merge saving BOTH `alpha_p` & `one_m_a`, with optional fused Pre-RMSNorm & `[regs, h]`."""
        tape = self._tape
        idx = int(local_idx)
        q_idx = p1.q_indices[idx]
        h_p1 = p1._h_list[idx]
        if idx == 0 and p1._first_regs_fused:
            raise ValueError("phase2_merge cannot consume a Phase-1 slot that was already interleaved with `first_regs`.")
        L_p1 = p1._L_list[idx]
        p_in = self._prepare_spatial_input(partial, reg_prefix=partial_reg_prefix)
        w_q = tape.queries[q_idx]

        if not torch.is_grad_enabled() and (not tape.compiled_mode):
            use_triton = _can_use_triton_tensor(h_p1, tape.use_triton_pref)
            if use_triton and triton.next_power_of_2(int(h_p1.shape[1])) <= 4096:
                out, _hs, _rstd, alpha_p, one_m_a, *_ = _launch_p2_rmsnorm_fwd(
                    h_p1, L_p1, p_in, w_q.detach(),
                    norm_weight=norm_weight, regs=regs,
                    eps_ar=tape.eps, norm_eps=float(norm_eps),
                    L_tok=tape.L_tok, out_mode=1 if norm_weight is not None else 0,
                    save_bwd=tape.record_stats,
                )
                if tape.record_stats:
                    self._record_phase2_stat(p1, idx, q_idx, alpha_p, one_m_a)
                return out
            if tape.record_stats:
                with torch.no_grad():
                    acc_dt = _acc_dtype_for(h_p1)
                    p_a = _spatial_to_2d(p_in).to(dtype=h_p1.dtype).to(dtype=acc_dt)
                    rp = torch.rsqrt(p_a.square().mean(dim=-1) + tape.eps)
                    sp = rp * torch.sum(p_a * w_q.detach().to(dtype=acc_dt).unsqueeze(0), dim=-1)
                    delta = sp - L_p1.to(dtype=acc_dt)
                    self._record_phase2_stat(p1, idx, q_idx, torch.sigmoid(delta), torch.sigmoid(-delta))
            return attnres_merge_norm_ref(
                h_p1, L_p1, p_in, w_q, norm_weight, regs,
                eps_ar=tape.eps, norm_eps=float(norm_eps), B=tape.B, L_tok=tape.L_tok,
            )

        if (not tape.compiled_mode) and tape.use_triton_pref is False:
            if tape.record_stats:
                with torch.no_grad():
                    acc_dt = _acc_dtype_for(h_p1)
                    p_a = _spatial_to_2d(p_in).to(dtype=h_p1.dtype).to(dtype=acc_dt)
                    rp = torch.rsqrt(p_a.square().mean(dim=-1) + tape.eps)
                    sp = rp * torch.sum(p_a * w_q.detach().to(dtype=acc_dt).unsqueeze(0), dim=-1)
                    delta = sp - L_p1.detach().to(dtype=acc_dt)
                    self._record_phase2_stat(p1, idx, q_idx, torch.sigmoid(delta), torch.sigmoid(-delta))
            return attnres_merge_norm_ref(
                h_p1, L_p1, p_in, w_q, norm_weight, regs,
                eps_ar=tape.eps, norm_eps=float(norm_eps), B=tape.B, L_tok=tape.L_tok,
            )

        p_op_in = _spatial_to_2d(p_in) if tape.compiled_mode else p_in
        out, _hs, _rstd, alpha_p, one_m_a, _rp, _sp = _attnres_merge_norm_op(
            h_p1, L_p1, p_op_in, w_q, norm_weight, regs, float(tape.eps), float(norm_eps),
        )
        if tape.record_stats:
            self._record_phase2_stat(p1, idx, q_idx, alpha_p, one_m_a)
        return out

    def phase2_merge_mlp(
        self,
        p1: AttnResPhase1Handle,
        local_idx: int,
        partial: torch.Tensor,
        norm2: nn.Module,
        mlp: nn.Module,
        *,
        regs: torch.Tensor | None = None,
        partial_reg_prefix: int = 0,
    ) -> torch.Tensor:
        """Zero-copy Phase-2 merge + Wave-6 Stage-2 NVFP4 + Gluon ReLU^2 MLP, auto-falling back to `mlp(phase2_merge(...))`."""
        tape = self._tape
        idx = int(local_idx)
        # [GB-P1-7] Guard against interleaved `first_regs` slots & validate 2D `[M, D]` spatial shape!
        if idx == 0 and p1._first_regs_fused:
            raise ValueError(
                "phase2_merge_mlp cannot consume a Phase-1 slot that was already interleaved with `first_regs`."
            )
        h_p1 = p1._h_list[idx]
        if h_p1.ndim != 2 or int(h_p1.shape[1]) != tape.D:
            raise ValueError(f"Expected 2D Phase-1 tensor [M, {tape.D}], got {tuple(h_p1.shape)}")

        p_in = self._prepare_spatial_input(partial, reg_prefix=partial_reg_prefix)
        norm_w = getattr(norm2, "weight", None)
        # [GB-P2-5] Support `nn.RMSNorm(D)` where `norm2.eps` is `None` AND honor forward/backward hooks!
        raw_eps = getattr(norm2, "eps", 1e-6)
        norm_eps = float(1e-6 if raw_eps is None else raw_eps)
        norm2_has_hooks = bool(
            getattr(norm2, "_forward_hooks", None)
            or getattr(norm2, "_forward_pre_hooks", None)
            or getattr(norm2, "_backward_hooks", None)
            or getattr(norm2, "_backward_pre_hooks", None)
        )

        M_sp = int(h_p1.shape[0])
        if regs is not None:
            B_eff = int(regs.shape[0])
            R_prefix = int(regs.shape[1])
            L_eff = M_sp // B_eff if tape.L_tok <= 0 else tape.L_tok
            M_total = B_eff * (R_prefix + L_eff)
        else:
            B_eff = tape.B
            L_eff = tape.L_tok if tape.L_tok > 0 else M_sp
            M_total = M_sp

        use_triton = _can_use_triton_tensor(h_p1, tape.use_triton_pref)
        can_nvfp4 = (
            use_triton
            and (not tape.compiled_mode)
            and (not norm2_has_hooks)
            and _NV4 is not None
            and norm_w is not None
            and _NV4.can_use_fused_add_rmsnorm_nvfp4_mlp(norm2, mlp, h_p1, M=M_total)
            and triton.next_power_of_2(int(h_p1.shape[1])) <= 4096
        )
        if can_nvfp4:
            assert _NV4 is not None and norm_w is not None
            q_idx = p1.q_indices[idx]
            L_p1 = p1._L_list[idx]
            w_q = tape.queries[q_idx]
            amax_ring = getattr(mlp, "_nvfp4_amax_ring", None)
            use_rht = bool(getattr(mlp, "_nvfp4_use_rht", True))
            use_bwd_sr = bool(getattr(mlp, "_nvfp4_use_bwd_sr", True))
            use_gluon_fwd = bool(getattr(mlp, "_nvfp4_use_gluon_fwd", False))
            use_gluon_bwd = bool(getattr(mlp, "_nvfp4_use_gluon_bwd", True))
            save_hpre_fp8 = bool(getattr(mlp, "_nvfp4_save_hpre_fp8", False))
            headrooms = _NV4.DEFAULT_SITE_HEADROOMS

            h1_in = h_p1
            p_arg = p_in
            r_in = regs
            if h1_in.is_cuda and torch.is_autocast_enabled("cuda") and h1_in.dtype == torch.float32:
                dt = torch.get_autocast_dtype("cuda")
                h1_in = h1_in.to(dtype=dt)
                p_arg = p_arg.to(dtype=dt) if p_arg.dtype == torch.float32 else p_arg
                if r_in is not None and r_in.dtype == torch.float32:
                    r_in = r_in.to(dtype=dt)
            stats_sink: list[Any] | None = [] if tape.record_stats else None
            out = _TapeMergeNVFP4MLPFn.apply(
                h1_in,
                L_p1,
                p_arg,
                w_q,
                norm_w,
                mlp.w1.weight,
                mlp.w2.weight,
                r_in,
                amax_ring,
                float(tape.eps),
                norm_eps,
                B_eff,
                L_eff,
                use_rht,
                use_bwd_sr,
                use_gluon_fwd,
                use_gluon_bwd,
                save_hpre_fp8,
                headrooms,
                bool(_NV4._is_effective_grad_enabled()),
                stats_sink,
            )
            if stats_sink:
                ap_s, oma_s = stats_sink[0]
                self._record_phase2_stat(p1, idx, q_idx, ap_s, oma_s)
            return out

        # Fallback: Block 7 MXFP8, 256^2 (M < min_m), BF16 cooldown, eval, compiled, hooks, or CPU!
        if norm2_has_hooks or norm_w is None:
            h_raw = self.phase2_merge(p1, idx, p_in, norm_weight=None, regs=regs)
            return mlp(norm2(h_raw))
        h_norm = self.phase2_merge(
            p1, idx, p_in, norm_weight=norm_w, norm_eps=norm_eps, regs=regs,
        )
        return mlp(h_norm)

    def readout_single(
        self,
        q_idx: int,
        *,
        apply_rms_norm: bool = False,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
    ) -> torch.Tensor:
        """1-query readout over all committed slots `0..K-1` with optional fused param-free or weighted RMSNorm."""
        tape = self._tape
        qi = int(q_idx)
        norm0_mode = 2 if norm_weight is not None else (1 if apply_rms_norm else 0)

        if tape.compiled_mode:
            h_list, _, _ = self._gather_compiled((qi,))
            h0 = h_list[0]
            if norm0_mode == 0:
                return h0
            # [GB-P2-4] Preserve FP64 under `torch.compile` via dtype-aware `_rms_norm_exact_ref`!
            return _rms_norm_exact_ref(h0, norm_weight, float(norm_eps))

        K = len(tape.sources)
        if K == 0:
            raise RuntimeError("AttnResSession.readout_single called before any source was committed.")
        b0 = tape.sources[0]
        _M, D = _spatial_md(b0)
        use_triton = _can_use_triton_tensor(b0, tape.use_triton_pref)

        if not torch.is_grad_enabled():
            S_blk = torch.stack([tape.logits_by_source[k][qi] for k in range(K)], dim=0).unsqueeze(0)
            if use_triton and triton.next_power_of_2(D) <= 4096:
                y0, _, _, _, _, _, a_out = _launch_readout_fused_fwd(
                    tape.sources[:K], S_blk,
                    norm0_mode=norm0_mode, w0=norm_weight, has_q1=False, w1=None,
                    norm_eps=float(norm_eps), save_h0=False, save_h1=False, store_alpha=tape.record_stats,
                )
                if tape.record_stats:
                    _record_alpha_stat(tape, qi, a_out[0])
                return y0
            h_stk, _, a_out = attnres_gather_ref(tape.sources[:K], S_blk)
            if tape.record_stats:
                _record_alpha_stat(tape, qi, a_out[0])
            h0 = h_stk[0]
            return _rms_norm_exact_ref(h0, norm_weight, float(norm_eps)) if norm0_mode > 0 else h0

        assert self._chain_tok is not None
        gid = tape.gather_counter
        tape.gather_counter += 1
        return _TapeReadoutFn.apply(
            self._chain_tok, norm_weight, None, tape, (qi,), K, gid, norm0_mode, float(norm_eps), use_triton,
        )

    def readout_taps(
        self,
        q_tap0: int,
        q_tap1: int,
        *,
        norm_f_weight: torch.Tensor,
        norm_eps: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused 2-query readout returning `(rms_norm(h_tap0), rms_norm(h_tap1, norm_f_weight))` (`[CARBON-ARCH-P0-1]`)."""
        tape = self._tape
        q0, q1 = int(q_tap0), int(q_tap1)

        if tape.compiled_mode:
            h_list, _, _ = self._gather_compiled((q0, q1))
            # [GB-P2-4] Preserve FP64 under `torch.compile`!
            tap0 = _rms_norm_exact_ref(h_list[0], None, float(norm_eps))
            tap1 = _rms_norm_exact_ref(h_list[1], norm_f_weight, float(norm_eps))
            return tap0, tap1

        K = len(tape.sources)
        if K == 0:
            raise RuntimeError("AttnResSession.readout_taps called before any source was committed.")
        b0 = tape.sources[0]
        _M, D = _spatial_md(b0)
        use_triton = _can_use_triton_tensor(b0, tape.use_triton_pref)

        if not torch.is_grad_enabled():
            S_blk = torch.stack(
                [
                    torch.stack([tape.logits_by_source[k][q0] for k in range(K)], dim=0),
                    torch.stack([tape.logits_by_source[k][q1] for k in range(K)], dim=0),
                ],
                dim=0,
            )
            if use_triton and triton.next_power_of_2(D) <= 4096:
                y0, _, _, y1, _, _, a_out = _launch_readout_fused_fwd(
                    tape.sources[:K], S_blk,
                    norm0_mode=1, w0=None, has_q1=True, w1=norm_f_weight,
                    norm_eps=float(norm_eps), save_h0=False, save_h1=False, store_alpha=tape.record_stats,
                )
                if tape.record_stats:
                    _record_alpha_stat(tape, q0, a_out[0])
                    _record_alpha_stat(tape, q1, a_out[1])
                return y0, y1
            h_stk, _, a_out = attnres_gather_ref(tape.sources[:K], S_blk)
            if tape.record_stats:
                _record_alpha_stat(tape, q0, a_out[0])
                _record_alpha_stat(tape, q1, a_out[1])
            return (
                _rms_norm_exact_ref(h_stk[0], None, float(norm_eps)),
                _rms_norm_exact_ref(h_stk[1], norm_f_weight, float(norm_eps)),
            )

        assert self._chain_tok is not None
        gid = tape.gather_counter
        tape.gather_counter += 1
        y0, y1 = _TapeReadoutFn.apply(
            self._chain_tok, None, norm_f_weight, tape, (q0, q1), K, gid, 1, float(norm_eps), use_triton,
        )
        return y0, y1


def create_attnres_session(
    queries: torch.Tensor,
    *,
    eps: float = 1e-6,
    B: int = 1,
    L_tok: int = 0,
    use_triton: bool | None = None,
    record_stats: bool = False,
) -> AttnResSession:
    """Create a per-forward `AttnResSession` bound to packed FP32 `queries [Q, D]`."""
    return AttnResSession(
        queries,
        eps=float(eps),
        B=int(B),
        L_tok=int(L_tok),
        use_triton=use_triton,
        record_stats=bool(record_stats),
    )


# =============================================================================
# 8. Explicit Source-to-Query Incidence Schedule Builder (`N=4`, `N=8`, `Full`)
# =============================================================================


def build_vos_attnres_schedule(
    num_blocks: int = 8,
    *,
    mode: str = "full",
    block_layers: int = 1,
    tap_mode: str = "mid_and_final",
    use_mid_slot: bool = True,
    mid_after_block: int | None = None,
) -> dict[str, Any]:
    """Build exact static source->query incidence tables for VOS trunks (`L_b=8` or debug `L_b=4`).

    Query layout (`Q = 2 * L_b + 2`, i.e. `Q = 18` for `L_b = 8`, `Q = 10` for `L_b = 4`):
      - `q = 0`: Block 0 MLP (`K = 1` singleton `{B_0}` + partial `f_0`)
      - `q = 2*b - 1, 2*b` for `b = 1..mid_after_block`: lower-half `(mix, mlp)`
      - `q_mid = 2 * mid_after_block + 1`: `MidPointRequery` input `h_mid`
      - `q = 2*b, 2*b + 1` for `b = mid_after_block + 1 .. num_blocks - 1`: upper-half `(mix, mlp)`
      - `q_tap0 = 2 * num_blocks`, `q_tap1 = 2 * num_blocks + 1`: decoder `(tap0, tap1)`
    """
    if mode not in ("block", "full"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'block' or 'full'")
    if tap_mode not in ("mid_and_final", "dual_all"):
        raise ValueError(f"Unsupported tap_mode={tap_mode!r}")
    L_b = int(num_blocks)
    mid_b = (L_b // 2 - 1) if mid_after_block is None else int(mid_after_block)
    q_mid = 2 * mid_b + 1
    q_tap0 = 2 * L_b
    q_tap1 = 2 * L_b + 1
    Q = 2 * L_b + 2

    def _q_mix(b: int) -> int | None:
        if b == 0:
            return None
        return (2 * b - 1) if b <= mid_b else (2 * b)

    def _q_mlp(b: int) -> int:
        return (2 * b) if b <= mid_b else (2 * b + 1)

    all_queries = tuple(range(Q))
    future_by_commit: dict[str, tuple[int, ...]] = {}

    if mode == "full":
        # S_sched = 2 (per VOS block): commit B_0, then (f_mix, f_mlp) after each block, plus B_mid
        future_by_commit["B_0"] = all_queries
        for b in range(L_b):
            after_qs: list[int] = []
            if b <= mid_b:
                for b2 in range(b + 1, mid_b + 1):
                    qm = _q_mix(b2)
                    if qm is not None:
                        after_qs.append(qm)
                    after_qs.append(_q_mlp(b2))
                after_qs.append(q_mid)
                for b2 in range(mid_b + 1, L_b):
                    qm = _q_mix(b2)
                    if qm is not None:
                        after_qs.append(qm)
                    after_qs.append(_q_mlp(b2))
                after_qs.extend([q_tap0, q_tap1])
            else:
                for b2 in range(b + 1, L_b):
                    qm = _q_mix(b2)
                    if qm is not None:
                        after_qs.append(qm)
                    after_qs.append(_q_mlp(b2))
                if tap_mode == "dual_all":
                    after_qs.append(q_tap0)
                after_qs.append(q_tap1)
            t_after = tuple(after_qs)
            future_by_commit[f"f_mix_{b}"] = t_after
            future_by_commit[f"f_mlp_{b}"] = t_after
        if use_mid_slot:
            mid_qs = []
            for b2 in range(mid_b + 1, L_b):
                qm = _q_mix(b2)
                if qm is not None:
                    mid_qs.append(qm)
                mid_qs.append(_q_mlp(b2))
            mid_qs.extend([q_tap0, q_tap1])
            future_by_commit["B_mid"] = tuple(mid_qs)
    else:
        bl = max(1, int(block_layers))
        future_by_commit["B_0"] = all_queries
        # Partition lower [0..mid_b] and upper [mid_b+1..L_b-1] into chunks of size `bl`
        lower_groups = [list(range(s, min(mid_b + 1, s + bl))) for s in range(0, mid_b + 1, bl)]
        upper_groups = [list(range(s, min(L_b, s + bl))) for s in range(mid_b + 1, L_b, bl)]
        for gi, grp in enumerate(lower_groups):
            last_b = grp[-1]
            after_qs = []
            for b2 in range(last_b + 1, mid_b + 1):
                qm = _q_mix(b2)
                if qm is not None:
                    after_qs.append(qm)
                after_qs.append(_q_mlp(b2))
            after_qs.append(q_mid)
            for b2 in range(mid_b + 1, L_b):
                qm = _q_mix(b2)
                if qm is not None:
                    after_qs.append(qm)
                after_qs.append(_q_mlp(b2))
            after_qs.extend([q_tap0, q_tap1])
            future_by_commit[f"B_lo_{gi}"] = tuple(after_qs)
        if use_mid_slot:
            mid_qs = []
            for b2 in range(mid_b + 1, L_b):
                qm = _q_mix(b2)
                if qm is not None:
                    mid_qs.append(qm)
                mid_qs.append(_q_mlp(b2))
            mid_qs.extend([q_tap0, q_tap1])
            future_by_commit["B_mid"] = tuple(mid_qs)
        for gi, grp in enumerate(upper_groups):
            last_b = grp[-1]
            after_qs = []
            for b2 in range(last_b + 1, L_b):
                qm = _q_mix(b2)
                if qm is not None:
                    after_qs.append(qm)
                after_qs.append(_q_mlp(b2))
            if tap_mode == "dual_all":
                after_qs.append(q_tap0)
            after_qs.append(q_tap1)
            future_by_commit[f"B_hi_{gi}"] = tuple(after_qs)

    return {
        "Q": Q,
        "num_blocks": L_b,
        "mid_after_block": mid_b,
        "q_mid": q_mid,
        "q_tap0": q_tap0,
        "q_tap1": q_tap1,
        "q_mix": [_q_mix(b) for b in range(L_b)],
        "q_mlp": [_q_mlp(b) for b in range(L_b)],
        "future_by_commit": future_by_commit,
    }


__all__ = [
    "MAX_ATTNRES_BATCH_Q",
    "MAX_ATTNRES_SOURCES",
    "AttnResPhase1Handle",
    "AttnResSession",
    "attnres_commit_ref",
    "attnres_depth_attn_ref",
    "attnres_gather_ref",
    "attnres_merge_norm_ref",
    "build_vos_attnres_schedule",
    "clear_triton_kernel_cache",
    "create_attnres_session",
    "get_compiled_triton_kernels",
]
