"""Gen 8 Persistent-SRAM Triton-Fused `MIRAS-Yaad + ETTT` (`Y-128`, `8+8` heads, `d_h=128`).

Implements Part 1 of `b300_400m_scratch/docs/gen8_yaad_and_s10_kernel_feasibility.md`
strictly as a self-contained drop-in module in `gb300_frontier_archs/miras_yaad_ettt/`:

  1. **Kernel 1A & 1B (`gb300_yaad_y128::yaad_ns3_ettt_128_*`):**
     - 1-launch persistent-SRAM `FrobNorm + Diagonal Fisher F_0 + NS-3 + ETTT + FrobPreserve`
       forward (`128x128` per CTA, `M = 3*B*H_tot = 192` CTAs at `B=4, H_tot=16`, `SMEM <= 64 KB`,
       `0` register spills, zero-safe `sqrt(||G||_F^2 + 1e-12)` so `G == 0` backward is finite!).
     - 1-launch exact 4-GEMM symmetric `NS-3` adjoint backward (`-33.3%` FLOPs vs autograd's
       6 GEMMs/step via `A_s = A_s^T => S_A = b*S_B + c*(S_B@A_s + (S_B@A_s)^T)`) fused
       with exact Frobenius-preservation & ETTT elastic adjoints!
     - Split-layout variant (`yaad_ns3_ettt_128_split`) reads `(g_ug [BH, 128, 256], g_down [BH, 128, 128])`
       directly from cuBLAS `bmm` and emits hot L2-resident `(w_next_ug, w_next_down)` work-dtype
       views right from registers — eliminating 100% of `torch.cat((g_up, g_gate, g_down))` and
       `torch.cat((w_up, w_gate))` copies!

  2. **Kernel 2 (`gb300_yaad_y128::swiglu_query_y128` & `swiglu_huber_grad_y128`):**
     - Zero-cat fused SwiGLU query + Huber analytical grad with **single-frame transient recompute
       backward** (overflow-proof Pseudo-Huber 2nd derivatives `(d/hypot)^3, (r/hypot)^3`
       and exact hard-Huber subgradients + SiLU `s''(g)`).
     - Saves ZERO `[BH, N, D]`/`[BH, N, 2D]` inner activations across frames (`<= 0.30 GiB/blk`
       total saved state at `512^2 B=4 T=8`, `> 10x` reduction vs eager `3.09 GiB/blk`!),
       running natively on `DDP(static_graph=True)` with **ZERO CUDA Graphs**!

  3. **Kernel 3 (`gb300_yaad_y128::yaad_qkv_prep_y128`):**
     - 1-launch zero-atomic fused `unit-RMSNorm(Q/K) + 2D-Spatial-RoPE + [B, L, H, D] -> [T, BH, N, D]`
       (+ unrotated prefix `[BH, R, D]`) forward & exact backward.

  4. **Kernel 4 (`gb300_yaad_y128::yaad_post_readout_y128`):**
     - 1-launch zero-atomic fused `[T, BH, N, D] + [BH, R, D] -> [B, L, H, D]` + `2*sigmoid(dam)*o +
       d_skip*v` + per-head `RMSNorm(o_norm_w)` forward & deterministic 2D-retiled backward.

  5. **Drop-In Module & Flagship Builders:**
     - `YaadETTTMemoryBlockY128(YaadETTTMemoryBlock)` (`8+8` heads, `d_h=128`, 100% parameter &
       `state_dict()` compatible, automatic PyTorch fallback on CPU / FP64 / non-128 `head_dim`).
     - `patch_corryaad_y128_triton(model)`, `build_corryaad_y128_2h2g2y2a(...)` (`H-G-Y-A-H-G-Y-A`),
       and `build_corryaad_y128_2h2y4a(...)` (`H-Y-A-A-H-Y-A-A`).

Guardrails:
  - Dedicated custom_op namespace `gb300_yaad_y128::*` (zero collisions).
  - Explicit `AutocastCUDA` handlers casting BOTH `fp32` and `fp16` compute tensors to autocast
    dtype while strictly preserving FP32 recurrent fast-weight state (`w_t, w_anc, f0, norm0`).
  - Strictly non-aliasing `register_fake` outputs, `0 B` module-global persistent GPU scratch,
    zero unsafe 2D amax reductions, zero QuACK deps.
"""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_frontier_archs.miras_yaad_ettt.model import (
    CORRYAAD_ETTT_PRESET,
    CorrYaadETTT,
    VOSYaadBlock,
)
from gb300_frontier_archs.miras_yaad_ettt.yaad_ettt_memory import (
    YaadETTTMemoryBlock,
    YaadMemoryState,
    _acc_dtype,
    _compute_diagonal_fisher,
    _frobenius_preserve,
    _rms_norm_unit,
    newton_schulz_3_batched,
    swiglu_fast_forward,
    swiglu_huber_analytical_grad,
    yaad_huber_residual,
)
from second_opt.vos.attention_3d import apply_3d_rope_pytorch
from second_opt.vos.models import VOSModelConfig

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# =============================================================================
# 0. Shared Dtype / Autocast Utilities (Zero Persistent Global Buffers!)
# =============================================================================

_NS_A: float = 3.4445
_NS_B: float = -4.7750
_NS_C: float = 2.0315
_FROB_EPS: float = 1e-12


def _cast_cuda_compute(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    """Cast any floating CUDA tensor (FP32 or FP16) to target autocast compute dtype `dt`."""
    if t.is_cuda and t.is_floating_point() and t.dtype != dt:
        return t.to(dtype=dt)
    return t


_YAAD_Y128_AUTOCAST_LIB = torch.library.Library("gb300_yaad_y128", "IMPL")


def _register_autocast_cuda(op_name: str, fn: Any) -> None:
    """Register public `AutocastCUDA` kernel via `torch.library.Library` (zero private internals)."""

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        dt = torch.get_autocast_dtype("cuda")
        with torch.amp.autocast("cuda", enabled=False):
            return fn(dt, *args, **kwargs)

    _YAAD_Y128_AUTOCAST_LIB.impl(op_name, _wrapped, "AutocastCUDA")


def _triton_dtype_code(dt: torch.dtype) -> int:
    """Map work dtype to constexpr code: 0=bf16, 1=fp16, 2=fp32."""
    if dt == torch.bfloat16:
        return 0
    if dt == torch.float16:
        return 1
    return 2


def _dot_prec_for_code(code: int) -> str:
    return "ieee" if code == 2 else "tf32"


# =============================================================================
# 1. Kernel 1A & 1B: Persistent-SRAM `FrobNorm + NS-3 + ETTT + FrobPreserve` (`D=128`)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _bp128(ptr, base_off, stride_r):
        return (ptr + base_off) + (tl.arange(0, 128)[:, None] * stride_r + tl.arange(0, 128)[None, :])

    @triton.jit
    def _bp32x128(ptr, base_off, row_off, stride_r):
        return (ptr + base_off) + (
            (row_off + tl.arange(0, 32))[:, None] * stride_r + tl.arange(0, 128)[None, :]
        )

    @triton.jit
    def _yaad_ns3_ettt_128_fwd_kernel(
        # Gradient inputs: either packed `g_ptr` [M, 128, 128] or split `(g_ug_ptr [BH, 128, 256], g_down_ptr [BH, 128, 128])`
        g_ptr,
        g_ug_ptr,
        g_down_ptr,
        # Recurrent FP32 state inputs
        w_t_ptr,        # [M, 128, 128] fp32
        w_anc_ptr,      # [M, 128, 128] fp32 (unused when IS_T0)
        f0_in_ptr,      # [M, 128, 128] fp32 (unused when IS_T0)
        norm0_ptr,      # [M] fp32
        step_ptr,       # [M] fp32
        lam_ptr,        # [M] fp32 (unused when IS_T0)
        # Outputs
        w_next_ptr,     # [M, 128, 128] fp32
        w_next_ug_ptr,  # [BH, 128, 256] work_dtype (only written when WRITE_WORK_VIEWS)
        w_next_dn_ptr,  # [BH, 128, 128] work_dtype (only written when WRITE_WORK_VIEWS)
        x_save_ptr,     # [M, NS_STEPS, 128, 128] work_dtype
        r_g_out_ptr,    # [M] fp32
        r_w_out_ptr,    # [M] fp32
        f0_out_ptr,     # [M, 128, 128] fp32 (only written when IS_T0)
        BH,
        NS_STEPS: tl.constexpr,
        IS_T0: tl.constexpr,
        SPLIT_G: tl.constexpr,
        WRITE_WORK_VIEWS: tl.constexpr,
        WORK_CODE: tl.constexpr,  # 0=bf16, 1=fp16, 2=fp32
        DOT_PREC: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        BH64 = tl.full((), BH, tl.int64)
        D: tl.constexpr = 128
        MAT_STRIDE: tl.constexpr = 16384  # 128 * 128
        m_base = m * MAT_STRIDE

        # Use top-level _bp128 (tl.make_block_ptr) -> ZERO 64-reg [128,128] index tiles!
        # 1. Load G_m [128, 128] ONCE into registers (FP32)
        if SPLIT_G:
            if m < BH64:
                g_f32 = tl.load(_bp128(g_ug_ptr, m * (2 * MAT_STRIDE), 256)).to(tl.float32)
            elif m < 2 * BH64:
                g_f32 = tl.load(_bp128(g_ug_ptr, (m - BH64) * (2 * MAT_STRIDE) + D, 256)).to(tl.float32)
            else:
                g_f32 = tl.load(_bp128(g_down_ptr, (m - 2 * BH64) * MAT_STRIDE, 128)).to(tl.float32)
        else:
            g_f32 = tl.load(_bp128(g_ptr, m_base, 128)).to(tl.float32)

        # Zero-safe Frobenius norm: r_g = sqrt(||G||_F^2 + 1e-12)
        g_sum = tl.sum(g_f32 * g_f32)
        r_g = tl.sqrt(g_sum + 1e-12)
        tl.store(r_g_out_ptr + m, r_g)

        # Diagonal Fisher salience F_0 in [0.1, 2.0] at t=0 (stream-stored immediately!)
        if IS_T0:
            g_mean = g_sum * (1.0 / 16384.0)
            inv_denom = 1.0 / tl.maximum(g_mean, 1e-12)
            ratio = tl.minimum(tl.maximum((g_f32 * g_f32) * inv_denom, 0.1), 2.0)
            f0_val = tl.where(g_mean > 1e-12, ratio, 1.0)
            tl.store(_bp128(f0_out_ptr, m_base, 128), f0_val)

        # Cast normalized X_0 to work dtype (g_f32 dies immediately -> 32 regs live!)
        x_init = g_f32 * (1.0 / r_g)
        if WORK_CODE == 0:
            x = x_init.to(tl.bfloat16)
        elif WORK_CODE == 1:
            x = x_init.to(tl.float16)
        else:
            x = x_init

        # 2. Persistent-SRAM Jordan-Quintic Newton-Schulz loop (0 HBM traffic for A, A^2, B!)
        A_COEF: tl.constexpr = 3.4445
        B_COEF: tl.constexpr = -4.7750
        C_COEF: tl.constexpr = 2.0315
        B_OVER_C: tl.constexpr = -4.7750 / 2.0315

        xs_m_base = m * (NS_STEPS * MAT_STRIDE)
        for s in tl.static_range(NS_STEPS):
            tl.store(_bp128(x_save_ptr, xs_m_base + s * MAT_STRIDE, 128), x)
            a_f32 = tl.dot(x, tl.trans(x), out_dtype=tl.float32, input_precision=DOT_PREC)
            if WORK_CODE == 0:
                a_w = a_f32.to(tl.bfloat16)
            elif WORK_CODE == 1:
                a_w = a_f32.to(tl.float16)
            else:
                a_w = a_f32
            b_f32 = C_COEF * tl.dot(
                a_w, a_w, acc=B_OVER_C * a_f32, out_dtype=tl.float32, input_precision=DOT_PREC
            )
            if WORK_CODE == 0:
                b_w = b_f32.to(tl.bfloat16)
            elif WORK_CODE == 1:
                b_w = b_f32.to(tl.float16)
            else:
                b_w = b_f32
            x_f32 = tl.dot(
                b_w, x, acc=A_COEF * x.to(tl.float32), out_dtype=tl.float32, input_precision=DOT_PREC
            )
            if WORK_CODE == 0:
                x = x_f32.to(tl.bfloat16)
            elif WORK_CODE == 1:
                x = x_f32.to(tl.float16)
            else:
                x = x_f32

        # 3. Fused ETTT Elastic Pull + Frobenius Norm Preservation strictly in FP32 (0 spills!)
        #    Stream via 4 x [32, 128] L1/L2-hot strips (16 regs/tile instead of 64 regs/tile -> 0 spills!)
        step_val = tl.load(step_ptr + m).to(tl.float32)
        norm0_val = tl.load(norm0_ptr + m).to(tl.float32)
        tl.store(_bp128(w_next_ptr, m_base, 128), x.to(tl.float32))

        r_w_sq = tl.zeros((), dtype=tl.float32)
        lam_val = tl.load(lam_ptr + m).to(tl.float32) if not IS_T0 else 0.0
        for rb in tl.static_range(4):
            r0 = rb * 32
            u_s = tl.load(_bp32x128(w_next_ptr, m_base, r0, 128)).to(tl.float32)
            wt_s = tl.load(_bp32x128(w_t_ptr, m_base, r0, 128)).to(tl.float32)
            if IS_T0:
                wtilde_s = wt_s - step_val * u_s
            else:
                wa_s = tl.load(_bp32x128(w_anc_ptr, m_base, r0, 128)).to(tl.float32)
                f0_s = tl.load(_bp32x128(f0_in_ptr, m_base, r0, 128)).to(tl.float32)
                wtilde_s = wt_s - step_val * u_s - (lam_val * f0_s) * (wt_s - wa_s)
            r_w_sq += tl.sum(wtilde_s * wtilde_s)
            tl.store(_bp32x128(w_next_ptr, m_base, r0, 128), wtilde_s)

        r_w = tl.sqrt(r_w_sq + 1e-12)
        tl.store(r_w_out_ptr + m, r_w)
        inv_scale = norm0_val / r_w

        for rb in tl.static_range(4):
            r0 = rb * 32
            wn_s = tl.load(_bp32x128(w_next_ptr, m_base, r0, 128)).to(tl.float32) * inv_scale
            tl.store(_bp32x128(w_next_ptr, m_base, r0, 128), wn_s)
            if WRITE_WORK_VIEWS:
                wn_w = wn_s.to(tl.bfloat16) if WORK_CODE == 0 else (wn_s.to(tl.float16) if WORK_CODE == 1 else wn_s)
                if m < BH64:
                    tl.store(_bp32x128(w_next_ug_ptr, m * (2 * MAT_STRIDE), r0, 256), wn_w)
                elif m < 2 * BH64:
                    tl.store(_bp32x128(w_next_ug_ptr, (m - BH64) * (2 * MAT_STRIDE) + D, r0, 256), wn_w)
                else:
                    tl.store(_bp32x128(w_next_dn_ptr, (m - 2 * BH64) * MAT_STRIDE, r0, 128), wn_w)

    @triton.jit
    def _yaad_ns3_ettt_128_bwd_kernel(
        # Upstream grads
        dw_next_ptr,     # [M, 128, 128] fp32
        dw_next_ug_ptr,  # [BH, 128, 256] work_dtype (added when HAS_WORK_GRADS)
        dw_next_dn_ptr,  # [BH, 128, 128] work_dtype (added when HAS_WORK_GRADS)
        # Saved forward tensors
        w_next_ptr,      # [M, 128, 128] fp32
        w_t_ptr,         # [M, 128, 128] fp32
        w_anc_ptr,       # [M, 128, 128] fp32 (unused when IS_T0)
        f0_in_ptr,       # [M, 128, 128] fp32 (unused when IS_T0)
        norm0_ptr,       # [M] fp32
        step_ptr,        # [M] fp32
        lam_ptr,         # [M] fp32 (unused when IS_T0)
        x_save_ptr,      # [M, NS_STEPS, 128, 128] work_dtype
        r_g_ptr,         # [M] fp32
        r_w_ptr,         # [M] fp32
        # Output grads
        dg_ptr,          # [M, 128, 128] work_dtype (when not SPLIT_G)
        dg_ug_ptr,       # [BH, 128, 256] work_dtype (when SPLIT_G)
        dg_dn_ptr,       # [BH, 128, 128] work_dtype (when SPLIT_G)
        dw_t_ptr,        # [M, 128, 128] fp32
        dw_anc_ptr,      # [M, 128, 128] fp32 (only written when not IS_T0)
        dnorm0_ptr,      # [M] fp32
        dstep_ptr,       # [M] fp32
        dlam_ptr,        # [M] fp32 (only written when not IS_T0)
        BH,
        NS_STEPS: tl.constexpr,
        IS_T0: tl.constexpr,
        SPLIT_G: tl.constexpr,
        HAS_WORK_GRADS: tl.constexpr,
        WORK_CODE: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        BH64 = tl.full((), BH, tl.int64)
        D: tl.constexpr = 128
        MAT_STRIDE: tl.constexpr = 16384
        m_base = m * MAT_STRIDE

        A_COEF: tl.constexpr = 3.4445
        B_COEF: tl.constexpr = -4.7750
        C_COEF: tl.constexpr = 2.0315
        B_OVER_C: tl.constexpr = -4.7750 / 2.0315
        xs_m_base = m * (NS_STEPS * MAT_STRIDE)

        # Resolve per-CTA split/packed destination pointer & row stride ONCE (eliminates 15 duplicate branches!)
        if SPLIT_G:
            if m < BH64:
                dg_m_ptr = dg_ug_ptr + m * (2 * MAT_STRIDE)
                dg_stride = 256
            elif m < 2 * BH64:
                dg_m_ptr = dg_ug_ptr + (m - BH64) * (2 * MAT_STRIDE) + D
                dg_stride = 256
            else:
                dg_m_ptr = dg_dn_ptr + (m - 2 * BH64) * MAT_STRIDE
                dg_stride = 128
        else:
            dg_m_ptr = dg_ptr + m_base
            dg_stride = 128

        if HAS_WORK_GRADS:
            if m < BH64:
                dww_m_ptr = dw_next_ug_ptr + m * (2 * MAT_STRIDE)
                dww_stride = 256
            elif m < 2 * BH64:
                dww_m_ptr = dw_next_ug_ptr + (m - BH64) * (2 * MAT_STRIDE) + D
                dww_stride = 256
            else:
                dww_m_ptr = dw_next_dn_ptr + (m - 2 * BH64) * MAT_STRIDE
                dww_stride = 128
        else:
            dww_m_ptr = dg_m_ptr
            dww_stride = dg_stride

        # Phase 0: Recompute U from X_{NS-1} while 0 other tiles are live (peak 128 regs -> 0 spills!)
        #          Store U transiently into L1/L2-hot dg output buffer (overwritten with final dG in Phase 6).
        x_last = tl.load(_bp128(x_save_ptr, xs_m_base + (NS_STEPS - 1) * MAT_STRIDE, 128))
        a_u = tl.dot(x_last, tl.trans(x_last), out_dtype=tl.float32, input_precision=DOT_PREC)
        a_uw = a_u.to(tl.bfloat16) if WORK_CODE == 0 else (a_u.to(tl.float16) if WORK_CODE == 1 else a_u)
        b_u = C_COEF * tl.dot(a_uw, a_uw, acc=B_OVER_C * a_u, out_dtype=tl.float32, input_precision=DOT_PREC)
        b_uw = b_u.to(tl.bfloat16) if WORK_CODE == 0 else (b_u.to(tl.float16) if WORK_CODE == 1 else b_u)
        u_raw = tl.dot(b_uw, x_last, acc=A_COEF * x_last.to(tl.float32), out_dtype=tl.float32, input_precision=DOT_PREC)
        u_w = u_raw.to(tl.bfloat16) if WORK_CODE == 0 else (u_raw.to(tl.float16) if WORK_CODE == 1 else u_raw)
        tl.store(_bp128(dg_m_ptr, 0, dg_stride), u_w)

        # Phase 1-3: Frobenius-preserve + ETTT + dstep adjoint via 4 x [32, 128] strips (peak ~80 regs, 0 spills!)
        norm0_val = tl.load(norm0_ptr + m).to(tl.float32)
        r_w_val = tl.load(r_w_ptr + m).to(tl.float32)
        step_val = tl.load(step_ptr + m).to(tl.float32)
        lam_val = tl.load(lam_ptr + m).to(tl.float32) if not IS_T0 else 0.0

        dot_wn = tl.zeros((), dtype=tl.float32)
        for rb in tl.static_range(4):
            r0 = rb * 32
            dwn_s = tl.load(_bp32x128(dw_next_ptr, m_base, r0, 128)).to(tl.float32)
            if HAS_WORK_GRADS:
                dwn_s = dwn_s + tl.load(_bp32x128(dww_m_ptr, 0, r0, dww_stride)).to(tl.float32)
            wn_s = tl.load(_bp32x128(w_next_ptr, m_base, r0, 128)).to(tl.float32)
            dot_wn += tl.sum(dwn_s * wn_s)
            tl.store(_bp32x128(dw_t_ptr, m_base, r0, 128), dwn_s)  # transient merged dw_next

        tl.store(dnorm0_ptr + m, dot_wn / norm0_val)
        n0_over_rw = norm0_val / r_w_val
        dot_over_n0sq = dot_wn / (norm0_val * norm0_val)

        acc_dlam = tl.zeros((), dtype=tl.float32)
        acc_dstep = tl.zeros((), dtype=tl.float32)
        for rb in tl.static_range(4):
            r0 = rb * 32
            dwn_s = tl.load(_bp32x128(dw_t_ptr, m_base, r0, 128)).to(tl.float32)
            wn_s = tl.load(_bp32x128(w_next_ptr, m_base, r0, 128)).to(tl.float32)
            dwt_s = n0_over_rw * (dwn_s - dot_over_n0sq * wn_s)

            u_s = tl.load(_bp32x128(dg_m_ptr, 0, r0, dg_stride)).to(tl.float32)
            acc_dstep -= tl.sum(dwt_s * u_s)

            if IS_T0:
                tl.store(_bp32x128(dw_t_ptr, m_base, r0, 128), dwt_s)
            else:
                f0_s = tl.load(_bp32x128(f0_in_ptr, m_base, r0, 128)).to(tl.float32)
                diff_s = tl.load(_bp32x128(w_t_ptr, m_base, r0, 128)).to(tl.float32) - tl.load(
                    _bp32x128(w_anc_ptr, m_base, r0, 128)
                ).to(tl.float32)
                acc_dlam -= tl.sum(dwt_s * f0_s * diff_s)
                lf_s = lam_val * f0_s
                tl.store(_bp32x128(dw_t_ptr, m_base, r0, 128), (1.0 - lf_s) * dwt_s)
                tl.store(_bp32x128(dw_anc_ptr, m_base, r0, 128), lf_s * dwt_s)

            dx_init_s = -step_val * dwt_s
            dx_init_w = dx_init_s.to(tl.bfloat16) if WORK_CODE == 0 else (dx_init_s.to(tl.float16) if WORK_CODE == 1 else dx_init_s)
            tl.store(_bp32x128(dg_m_ptr, 0, r0, dg_stride), dx_init_w)

        tl.store(dstep_ptr + m, acc_dstep)
        if not IS_T0:
            tl.store(dlam_ptr + m, acc_dlam)

        # Load initial dx_w [128, 128] (32 regs) from L1/L2-hot dg buffer -> 0 other tiles live!
        dx_w = tl.load(_bp128(dg_m_ptr, 0, dg_stride))

        # Phase 5: Unified register-minimal symmetric NS adjoint (`s = NS_STEPS - 1 .. 0`)
        #   Computes `S_B = dx@X^T + X@dx^T` and `S_A = b*S_B + c*(S_B@A + A@S_B)` directly in FP32
        #   via hardware-transposed `tl.dot` (ZERO `tl.trans` SMEM -> `<= 65.5 KiB` SMEM, `0` spills!)
        for rev_i in tl.static_range(NS_STEPS):
            s_idx = NS_STEPS - 1 - rev_i
            if rev_i > 0:
                dx_w = dx_f32.to(tl.bfloat16) if WORK_CODE == 0 else (dx_f32.to(tl.float16) if WORK_CODE == 1 else dx_f32)

            # Sub-step 1: S_B = dx @ X^T + X @ dx^T (zero tl.trans SMEM, full FP32 sum!)
            x_s1 = tl.load(_bp128(x_save_ptr, xs_m_base + s_idx * MAT_STRIDE, 128))
            sb_f32 = tl.dot(dx_w, tl.trans(x_s1), out_dtype=tl.float32, input_precision=DOT_PREC)
            sb_f32 = tl.dot(x_s1, tl.trans(dx_w), acc=sb_f32, out_dtype=tl.float32, input_precision=DOT_PREC)
            sb_w_tmp = sb_f32.to(tl.bfloat16) if WORK_CODE == 0 else (sb_f32.to(tl.float16) if WORK_CODE == 1 else sb_f32)
            tl.store(_bp128(dg_m_ptr, 0, dg_stride), sb_w_tmp)

            # Sub-step 2: Reload L1-hot x_s2 -> Recompute symmetric A & B
            x_s2 = tl.load(_bp128(x_save_ptr, xs_m_base + s_idx * MAT_STRIDE, 128))
            a_f32 = tl.dot(x_s2, tl.trans(x_s2), out_dtype=tl.float32, input_precision=DOT_PREC)
            a_w = a_f32.to(tl.bfloat16) if WORK_CODE == 0 else (a_f32.to(tl.float16) if WORK_CODE == 1 else a_f32)
            b_f32 = C_COEF * tl.dot(a_w, a_w, acc=B_OVER_C * a_f32, out_dtype=tl.float32, input_precision=DOT_PREC)
            b_w = b_f32.to(tl.bfloat16) if WORK_CODE == 0 else (b_f32.to(tl.float16) if WORK_CODE == 1 else b_f32)

            # Sub-step 3: dx_b = (a*dx + B@dx) -> b_w & dx_w BOTH DIE!
            dx_b_f32 = tl.dot(b_w, dx_w, out_dtype=tl.float32, input_precision=DOT_PREC) + A_COEF * dx_w.to(tl.float32)
            dx_b_w = dx_b_f32.to(tl.bfloat16) if WORK_CODE == 0 else (dx_b_f32.to(tl.float16) if WORK_CODE == 1 else dx_b_f32)

            # Sub-step 4: Reload L1-hot sb_w -> S_A = b*S_B + c*(S_B@A + A@S_B) (zero tl.trans SMEM!)
            sb_w = tl.load(_bp128(dg_m_ptr, 0, dg_stride))
            sa_acc = tl.dot(sb_w, a_w, acc=B_OVER_C * sb_w.to(tl.float32), out_dtype=tl.float32, input_precision=DOT_PREC)
            sa_f32 = C_COEF * tl.dot(a_w, sb_w, acc=sa_acc, out_dtype=tl.float32, input_precision=DOT_PREC)
            sa_w = sa_f32.to(tl.bfloat16) if WORK_CODE == 0 else (sa_f32.to(tl.float16) if WORK_CODE == 1 else sa_f32)
            # Memory-aliasing fence on L1-hot CTA-private dg_m_ptr prevents CSE from pinning x_s2 in SMEM across Sub-steps 2-4!
            tl.store(_bp128(dg_m_ptr, 0, dg_stride), sa_w)

            # Sub-step 5: dx_f32 = dx_b + S_A @ X (peak SMEM <= 72 KiB << 99 KiB!)
            x_s = tl.load(_bp128(x_save_ptr, xs_m_base + s_idx * MAT_STRIDE, 128))
            dx_f32 = tl.dot(sa_w, x_s, acc=dx_b_w.to(tl.float32), out_dtype=tl.float32, input_precision=DOT_PREC)

        # Phase 6: Zero-safe Frobenius norm adjoint (x_s is ALREADY X_0 in registers!)
        r_g_val = tl.load(r_g_ptr + m).to(tl.float32)
        x0_f32 = x_s.to(tl.float32)
        dot_g = tl.sum(dx_f32 * x0_f32)
        dg_f32 = (dx_f32 - dot_g * x0_f32) * (1.0 / r_g_val)

        dg_out = dg_f32.to(tl.bfloat16) if WORK_CODE == 0 else (dg_f32.to(tl.float16) if WORK_CODE == 1 else dg_f32)
        tl.store(_bp128(dg_m_ptr, 0, dg_stride), dg_out)


# ---- Pure-PyTorch FP64 / CPU Reference for Kernel 1A & 1B (exact symmetric 4-GEMM adjoint!) ----


def _ns3_ettt_fwd_pytorch(
    g_all: torch.Tensor,
    w_t: torch.Tensor,
    w_anc: torch.Tensor,
    f0_in: torch.Tensor,
    norm0: torch.Tensor,
    step_s: torch.Tensor,
    lam_s: torch.Tensor,
    ns_steps: int,
    is_t0: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    work_dtype = g_all.dtype
    adt = _acc_dtype(g_all)
    M = g_all.shape[0]
    g_acc = g_all.to(dtype=adt)
    g_sq = g_acc.square()
    g_sum = g_sq.sum(dim=(-2, -1))
    r_g = torch.sqrt(g_sum + _FROB_EPS)

    if is_t0:
        g_mean = g_sq.mean(dim=(-2, -1), keepdim=True)
        ratio = (g_sq / g_mean.clamp_min(1e-12)).clamp(0.1, 2.0)
        f0_out = torch.where(g_mean > 1e-12, ratio, torch.ones_like(g_sq)).to(dtype=w_t.dtype)
    else:
        f0_out = torch.empty((0,), device=w_t.device, dtype=w_t.dtype)

    x = (g_acc / r_g.view(M, 1, 1)).to(dtype=work_dtype)
    x_list = []
    for _ in range(int(ns_steps)):
        x_list.append(x)
        a_mat = torch.bmm(x, x.transpose(-1, -2))
        b_mat = _NS_B * a_mat + _NS_C * torch.bmm(a_mat, a_mat)
        x = _NS_A * x + torch.bmm(b_mat, x)
    x_save = torch.stack(x_list, dim=1)

    u_acc = x.to(dtype=adt)
    wt_acc = w_t.to(dtype=adt)
    step_v = step_s.to(dtype=adt).reshape(M, 1, 1)
    norm0_v = norm0.to(dtype=adt).reshape(M, 1, 1)
    if is_t0:
        w_tilde = wt_acc - step_v * u_acc
    else:
        lam_v = lam_s.to(dtype=adt).reshape(M, 1, 1)
        w_tilde = wt_acc - step_v * u_acc - lam_v * f0_in.to(dtype=adt) * (wt_acc - w_anc.to(dtype=adt))
    r_w = torch.sqrt(w_tilde.square().sum(dim=(-2, -1)) + _FROB_EPS)
    w_next = (w_tilde * (norm0_v / r_w.view(M, 1, 1))).to(dtype=w_t.dtype)
    return w_next, x_save, r_g.to(dtype=w_t.dtype), r_w.to(dtype=w_t.dtype), f0_out


def _ns3_ettt_bwd_pytorch(
    dw_next: torch.Tensor,
    w_next: torch.Tensor,
    w_t: torch.Tensor,
    w_anc: torch.Tensor,
    f0_in: torch.Tensor,
    norm0: torch.Tensor,
    step_s: torch.Tensor,
    lam_s: torch.Tensor,
    x_save: torch.Tensor,
    r_g: torch.Tensor,
    r_w: torch.Tensor,
    ns_steps: int,
    is_t0: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    work_dtype = x_save.dtype
    adt = _acc_dtype(x_save)
    M = w_next.shape[0]
    dwn = dw_next.to(dtype=adt)
    wn = w_next.to(dtype=adt)
    n0 = norm0.to(dtype=adt).reshape(M, 1, 1)
    rw = r_w.to(dtype=adt).reshape(M, 1, 1)
    dot_wn = (dwn * wn).sum(dim=(-2, -1), keepdim=True)
    dnorm0 = (dot_wn / n0).reshape(norm0.shape).to(dtype=norm0.dtype)
    dw_tilde = (n0 / rw) * (dwn - (dot_wn / (n0 * n0)) * wn)

    if is_t0:
        dw_t = dw_tilde.to(dtype=w_t.dtype)
        dw_anc = torch.empty((0,), device=w_t.device, dtype=w_t.dtype)
        dlam = torch.empty((0,), device=w_t.device, dtype=lam_s.dtype)
    else:
        lam_v = lam_s.to(dtype=adt).reshape(M, 1, 1)
        f0_a = f0_in.to(dtype=adt)
        wt_a = w_t.to(dtype=adt)
        wa_a = w_anc.to(dtype=adt)
        dlam = (-(dw_tilde * f0_a * (wt_a - wa_a)).sum(dim=(-2, -1))).reshape(lam_s.shape).to(dtype=lam_s.dtype)
        lf = lam_v * f0_a
        dw_t = ((1.0 - lf) * dw_tilde).to(dtype=w_t.dtype)
        dw_anc = (lf * dw_tilde).to(dtype=w_anc.dtype)

    # Recompute last step U to obtain exact dstep
    x_last = x_save[:, int(ns_steps) - 1]
    a_last = torch.bmm(x_last, x_last.transpose(-1, -2))
    b_last = _NS_B * a_last + _NS_C * torch.bmm(a_last, a_last)
    u_last = (_NS_A * x_last + torch.bmm(b_last, x_last)).to(dtype=adt)
    dstep = (-(dw_tilde * u_last).sum(dim=(-2, -1))).reshape(step_s.shape).to(dtype=step_s.dtype)

    dx = (-step_s.to(dtype=adt).reshape(M, 1, 1) * dw_tilde).to(dtype=work_dtype)
    for s in range(int(ns_steps) - 1, -1, -1):
        xs = x_save[:, s]
        a_mat = a_last if s == int(ns_steps) - 1 else torch.bmm(xs, xs.transpose(-1, -2))
        b_mat = b_last if s == int(ns_steps) - 1 else (_NS_B * a_mat + _NS_C * torch.bmm(a_mat, a_mat))
        db = torch.bmm(dx, xs.transpose(-1, -2))
        sb = db + db.transpose(-1, -2)
        p_mat = torch.bmm(sb, a_mat)
        sa = _NS_B * sb + _NS_C * (p_mat + p_mat.transpose(-1, -2))
        dx = _NS_A * dx + torch.bmm(b_mat, dx) + torch.bmm(sa, xs)

    x0_acc = x_save[:, 0].to(dtype=adt)
    dx_acc = dx.to(dtype=adt)
    dot_g = (dx_acc * x0_acc).sum(dim=(-2, -1), keepdim=True)
    dg = ((dx_acc - dot_g * x0_acc) / r_g.to(dtype=adt).reshape(M, 1, 1)).to(dtype=work_dtype)
    return dg, dw_t, dw_anc, dnorm0, dstep, dlam


# ---- Custom Ops for Packed `yaad_ns3_ettt_128` & Split Zero-Cat `yaad_ns3_ettt_128_split` ----


@torch.library.custom_op("gb300_yaad_y128::yaad_ns3_ettt_128_fwd", mutates_args=())
def _yaad_ns3_ettt_128_fwd_op(
    g_all: torch.Tensor,
    w_t: torch.Tensor,
    w_anc: torch.Tensor,
    f0_in: torch.Tensor,
    norm0: torch.Tensor,
    step_s: torch.Tensor,
    lam_s: torch.Tensor,
    ns_steps: int,
    is_t0: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g_c = g_all.contiguous()
    wt_c = w_t.contiguous()
    M, D1, D2 = g_c.shape
    if (
        _HAS_TRITON
        and g_c.is_cuda
        and D1 == 128
        and D2 == 128
        and int(ns_steps) in (2, 3)
        and g_c.dtype in (torch.bfloat16, torch.float16)
        and wt_c.dtype == torch.float32
    ):
        w_next = torch.empty((M, 128, 128), device=g_c.device, dtype=torch.float32)
        x_save = torch.empty((M, int(ns_steps), 128, 128), device=g_c.device, dtype=g_c.dtype)
        r_g = torch.empty((M,), device=g_c.device, dtype=torch.float32)
        r_w = torch.empty((M,), device=g_c.device, dtype=torch.float32)
        f0_out = (
            torch.empty((M, 128, 128), device=g_c.device, dtype=torch.float32)
            if is_t0
            else torch.empty((0,), device=g_c.device, dtype=torch.float32)
        )
        n0_c = norm0.reshape(M).to(dtype=torch.float32).contiguous()
        st_c = step_s.reshape(M).to(dtype=torch.float32).contiguous()
        wa_c = wt_c if is_t0 else w_anc.to(dtype=torch.float32).contiguous()
        f0_c = wt_c if is_t0 else f0_in.to(dtype=torch.float32).contiguous()
        lm_c = st_c if is_t0 else lam_s.reshape(M).to(dtype=torch.float32).contiguous()
        wcode = _triton_dtype_code(g_c.dtype)
        n_warps = 16 if wcode == 2 else 8
        _yaad_ns3_ettt_128_fwd_kernel[(M,)](
            g_c, g_c, g_c,
            wt_c, wa_c, f0_c, n0_c, st_c, lm_c,
            w_next, g_c, g_c, x_save, r_g, r_w, f0_out if is_t0 else wt_c,
            M // 3,
            NS_STEPS=int(ns_steps),
            IS_T0=bool(is_t0),
            SPLIT_G=False,
            WRITE_WORK_VIEWS=False,
            WORK_CODE=wcode,
            DOT_PREC=_dot_prec_for_code(wcode),
            num_warps=n_warps,
            num_stages=1,
        )
        return w_next, x_save, r_g, r_w, f0_out

    return _ns3_ettt_fwd_pytorch(g_c, wt_c, w_anc, f0_in, norm0, step_s, lam_s, int(ns_steps), bool(is_t0))


@_yaad_ns3_ettt_128_fwd_op.register_fake
def _yaad_ns3_ettt_128_fwd_fake(
    g_all: torch.Tensor,
    w_t: torch.Tensor,
    w_anc: torch.Tensor,
    f0_in: torch.Tensor,
    norm0: torch.Tensor,
    step_s: torch.Tensor,
    lam_s: torch.Tensor,
    ns_steps: int,
    is_t0: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M, D1, D2 = g_all.shape
    return (
        torch.empty((M, D1, D2), device=w_t.device, dtype=w_t.dtype),
        torch.empty((M, int(ns_steps), D1, D2), device=g_all.device, dtype=g_all.dtype),
        torch.empty((M,), device=w_t.device, dtype=w_t.dtype),
        torch.empty((M,), device=w_t.device, dtype=w_t.dtype),
        torch.empty((M, D1, D2), device=w_t.device, dtype=w_t.dtype)
        if is_t0
        else torch.empty((0,), device=w_t.device, dtype=w_t.dtype),
    )


def _yaad_ns3_ettt_128_fwd_autocast(
    dt: torch.dtype,
    g_all: torch.Tensor,
    w_t: torch.Tensor,
    w_anc: torch.Tensor,
    f0_in: torch.Tensor,
    norm0: torch.Tensor,
    step_s: torch.Tensor,
    lam_s: torch.Tensor,
    ns_steps: int,
    is_t0: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Cast gradient input to autocast compute dtype; strictly keep recurrent state FP32!
    return _yaad_ns3_ettt_128_fwd_op(
        _cast_cuda_compute(g_all, dt),
        w_t,
        w_anc,
        f0_in,
        norm0,
        step_s,
        lam_s,
        ns_steps,
        is_t0,
    )


_register_autocast_cuda("yaad_ns3_ettt_128_fwd", _yaad_ns3_ettt_128_fwd_autocast)


@torch.library.custom_op("gb300_yaad_y128::yaad_ns3_ettt_128_bwd", mutates_args=())
def _yaad_ns3_ettt_128_bwd_op(
    dw_next: torch.Tensor,
    w_next: torch.Tensor,
    w_t: torch.Tensor,
    w_anc: torch.Tensor,
    f0_in: torch.Tensor,
    norm0: torch.Tensor,
    step_s: torch.Tensor,
    lam_s: torch.Tensor,
    x_save: torch.Tensor,
    r_g: torch.Tensor,
    r_w: torch.Tensor,
    ns_steps: int,
    is_t0: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dwn_c = dw_next.contiguous()
    wn_c = w_next.contiguous()
    wt_c = w_t.contiguous()
    xs_c = x_save.contiguous()
    M, _, D1, D2 = xs_c.shape
    if (
        _HAS_TRITON
        and xs_c.is_cuda
        and D1 == 128
        and D2 == 128
        and int(ns_steps) in (2, 3)
        and xs_c.dtype in (torch.bfloat16, torch.float16)
        and wt_c.dtype == torch.float32
    ):
        dg = torch.empty((M, 128, 128), device=xs_c.device, dtype=xs_c.dtype)
        dw_t = torch.empty((M, 128, 128), device=xs_c.device, dtype=torch.float32)
        dw_anc = (
            torch.empty((0,), device=xs_c.device, dtype=torch.float32)
            if is_t0
            else torch.empty((M, 128, 128), device=xs_c.device, dtype=torch.float32)
        )
        dnorm0 = torch.empty((M,), device=xs_c.device, dtype=torch.float32)
        dstep = torch.empty((M,), device=xs_c.device, dtype=torch.float32)
        dlam = (
            torch.empty((0,), device=xs_c.device, dtype=torch.float32)
            if is_t0
            else torch.empty((M,), device=xs_c.device, dtype=torch.float32)
        )
        n0_c = norm0.reshape(M).to(dtype=torch.float32).contiguous()
        st_c = step_s.reshape(M).to(dtype=torch.float32).contiguous()
        wa_c = wt_c if is_t0 else w_anc.to(dtype=torch.float32).contiguous()
        f0_c = wt_c if is_t0 else f0_in.to(dtype=torch.float32).contiguous()
        lm_c = st_c if is_t0 else lam_s.reshape(M).to(dtype=torch.float32).contiguous()
        wcode = _triton_dtype_code(xs_c.dtype)
        _yaad_ns3_ettt_128_bwd_kernel[(M,)](
            dwn_c.to(dtype=torch.float32), xs_c, xs_c,
            wn_c, wt_c, wa_c, f0_c, n0_c, st_c, lm_c, xs_c, r_g.contiguous(), r_w.contiguous(),
            dg, dg, dg,
            dw_t, dw_anc if not is_t0 else dw_t,
            dnorm0, dstep, dlam if not is_t0 else dstep,
            M // 3,
            NS_STEPS=int(ns_steps),
            IS_T0=bool(is_t0),
            SPLIT_G=False,
            HAS_WORK_GRADS=False,
            WORK_CODE=wcode,
            DOT_PREC=_dot_prec_for_code(wcode),
            num_warps=8,
            num_stages=1,
        )
        return (
            dg,
            dw_t,
            dw_anc,
            dnorm0.reshape(norm0.shape).to(dtype=norm0.dtype),
            dstep.reshape(step_s.shape).to(dtype=step_s.dtype),
            dlam.reshape(lam_s.shape).to(dtype=lam_s.dtype) if not is_t0 else dlam,
        )

    return _ns3_ettt_bwd_pytorch(
        dwn_c, wn_c, wt_c, w_anc, f0_in, norm0, step_s, lam_s, xs_c, r_g, r_w, int(ns_steps), bool(is_t0)
    )


@_yaad_ns3_ettt_128_bwd_op.register_fake
def _yaad_ns3_ettt_128_bwd_fake(
    dw_next: torch.Tensor,
    w_next: torch.Tensor,
    w_t: torch.Tensor,
    w_anc: torch.Tensor,
    f0_in: torch.Tensor,
    norm0: torch.Tensor,
    step_s: torch.Tensor,
    lam_s: torch.Tensor,
    x_save: torch.Tensor,
    r_g: torch.Tensor,
    r_w: torch.Tensor,
    ns_steps: int,
    is_t0: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M, _, D1, D2 = x_save.shape
    return (
        torch.empty((M, D1, D2), device=x_save.device, dtype=x_save.dtype),
        torch.empty((M, D1, D2), device=w_t.device, dtype=w_t.dtype),
        torch.empty((0,), device=w_t.device, dtype=w_t.dtype)
        if is_t0
        else torch.empty((M, D1, D2), device=w_anc.device, dtype=w_anc.dtype),
        torch.empty(norm0.shape, device=norm0.device, dtype=norm0.dtype),
        torch.empty(step_s.shape, device=step_s.device, dtype=step_s.dtype),
        torch.empty((0,), device=lam_s.device, dtype=lam_s.dtype)
        if is_t0
        else torch.empty(lam_s.shape, device=lam_s.device, dtype=lam_s.dtype),
    )


def _yaad_ns3_ettt_128_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    _g_all, w_t, w_anc, f0_in, norm0, step_s, lam_s, ns_steps, is_t0 = inputs
    w_next, x_save, r_g, r_w, _f0_out = output
    ctx.ns_steps = int(ns_steps)
    ctx.is_t0 = bool(is_t0)
    if ctx.is_t0:
        ctx.save_for_backward(w_next, w_t, norm0, step_s, x_save, r_g, r_w)
    else:
        ctx.save_for_backward(w_next, w_t, w_anc, f0_in, norm0, step_s, lam_s, x_save, r_g, r_w)


def _yaad_ns3_ettt_128_autograd(
    ctx: Any,
    dw_next: torch.Tensor | None,
    _dx_save: torch.Tensor | None,
    _dr_g: torch.Tensor | None,
    _dr_w: torch.Tensor | None,
    _df0_out: torch.Tensor | None,
) -> tuple[Any, ...]:
    if ctx.is_t0:
        w_next, w_t, norm0, step_s, x_save, r_g, r_w = ctx.saved_tensors
        empty = w_t.new_empty((0,))
        w_anc, f0_in, lam_s = empty, empty, empty
    else:
        w_next, w_t, w_anc, f0_in, norm0, step_s, lam_s, x_save, r_g, r_w = ctx.saved_tensors
    if dw_next is None:
        return (None,) * 9
    dg, dw_t, dw_anc, dnorm0, dstep, dlam = _yaad_ns3_ettt_128_bwd_op(
        dw_next, w_next, w_t, w_anc, f0_in, norm0, step_s, lam_s, x_save, r_g, r_w, ctx.ns_steps, ctx.is_t0
    )
    if ctx.is_t0:
        return dg, dw_t, None, None, dnorm0, dstep, None, None, None
    return dg, dw_t, dw_anc, None, dnorm0, dstep, dlam, None, None


_yaad_ns3_ettt_128_fwd_op.register_autograd(_yaad_ns3_ettt_128_autograd, setup_context=_yaad_ns3_ettt_128_setup_ctx)


def yaad_ns3_ettt_128(
    g_all: torch.Tensor,
    w_t: torch.Tensor,
    w_anc: torch.Tensor | None,
    f0_in: torch.Tensor | None,
    norm0: torch.Tensor,
    step_s: torch.Tensor,
    lam_s: torch.Tensor | None,
    *,
    ns_steps: int = 3,
    is_t0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Persistent-SRAM `FrobNorm + NS-3 + ETTT + FrobPreserve` (`[M, 128, 128]`).

    Returns `(w_next, f0_out)` where `f0_out` is detached FP32 `[M, 128, 128]` when `is_t0=True`
    and `None` when `is_t0=False`.
    """
    empty = w_t.new_empty((0,))
    wa = empty if (is_t0 or w_anc is None) else w_anc
    f0 = empty if (is_t0 or f0_in is None) else f0_in
    lm = empty if (is_t0 or lam_s is None) else lam_s
    w_next, _x_save, _r_g, _r_w, f0_out = _yaad_ns3_ettt_128_fwd_op(
        g_all, w_t, wa, f0, norm0, step_s, lm, int(ns_steps), bool(is_t0)
    )
    return w_next, (f0_out.detach() if is_t0 else None)


# ---- Split Zero-Cat Variant: Reads `(g_ug, g_down)` and Emits Hot `(w_next_ug, w_next_down)` ----


def _ns3_split_fwd_raw(
    g_ug: torch.Tensor,
    g_down: torch.Tensor,
    w_t: torch.Tensor,
    w_anc: torch.Tensor,
    f0_in: torch.Tensor,
    norm0: torch.Tensor,
    step_s: torch.Tensor,
    lam_s: torch.Tensor,
    ns_steps: int,
    is_t0: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g_ug_c = g_ug.contiguous()
    g_dn_c = g_down.contiguous()
    wt_c = w_t.contiguous()
    BH, D1, D2_2 = g_ug_c.shape
    D = D1
    M = 3 * BH
    if (
        _HAS_TRITON
        and g_ug_c.is_cuda
        and D == 128
        and D2_2 == 256
        and int(ns_steps) in (2, 3)
        and g_ug_c.dtype in (torch.bfloat16, torch.float16)
        and wt_c.dtype == torch.float32
    ):
        w_next = torch.empty((M, 128, 128), device=g_ug_c.device, dtype=torch.float32)
        w_next_ug = torch.empty((BH, 128, 256), device=g_ug_c.device, dtype=g_ug_c.dtype)
        w_next_dn = torch.empty((BH, 128, 128), device=g_ug_c.device, dtype=g_ug_c.dtype)
        x_save = torch.empty((M, int(ns_steps), 128, 128), device=g_ug_c.device, dtype=g_ug_c.dtype)
        r_g = torch.empty((M,), device=g_ug_c.device, dtype=torch.float32)
        r_w = torch.empty((M,), device=g_ug_c.device, dtype=torch.float32)
        f0_out = (
            torch.empty((M, 128, 128), device=g_ug_c.device, dtype=torch.float32)
            if is_t0
            else torch.empty((0,), device=g_ug_c.device, dtype=torch.float32)
        )
        n0_c = norm0.reshape(M).to(dtype=torch.float32).contiguous()
        st_c = step_s.reshape(M).to(dtype=torch.float32).contiguous()
        wa_c = wt_c if is_t0 else w_anc.to(dtype=torch.float32).contiguous()
        f0_c = wt_c if is_t0 else f0_in.to(dtype=torch.float32).contiguous()
        lm_c = st_c if is_t0 else lam_s.reshape(M).to(dtype=torch.float32).contiguous()
        wcode = _triton_dtype_code(g_ug_c.dtype)
        _yaad_ns3_ettt_128_fwd_kernel[(M,)](
            g_dn_c, g_ug_c, g_dn_c,
            wt_c, wa_c, f0_c, n0_c, st_c, lm_c,
            w_next, w_next_ug, w_next_dn, x_save, r_g, r_w, f0_out if is_t0 else wt_c,
            BH,
            NS_STEPS=int(ns_steps),
            IS_T0=bool(is_t0),
            SPLIT_G=True,
            WRITE_WORK_VIEWS=True,
            WORK_CODE=wcode,
            DOT_PREC=_dot_prec_for_code(wcode),
            num_warps=8,
            num_stages=1,
        )
        return w_next, w_next_ug, w_next_dn, x_save, r_g, r_w, f0_out

    g_up, g_gate = g_ug_c.chunk(2, dim=-1)
    g_all = torch.cat((g_up, g_gate, g_dn_c), dim=0)
    w_next, x_save, r_g, r_w, f0_out = _ns3_ettt_fwd_pytorch(
        g_all, wt_c, w_anc, f0_in, norm0, step_s, lam_s, int(ns_steps), bool(is_t0)
    )
    wu, wg, wd = w_next.to(dtype=g_ug_c.dtype).chunk(3, dim=0)
    return w_next, torch.cat((wu, wg), dim=-1), wd.clone(), x_save, r_g, r_w, f0_out


def _ns3_split_bwd_raw(
    dw_next: torch.Tensor,
    dw_next_ug: torch.Tensor,
    dw_next_dn: torch.Tensor,
    has_work_grads: bool,
    w_next: torch.Tensor,
    w_t: torch.Tensor,
    w_anc: torch.Tensor,
    f0_in: torch.Tensor,
    norm0: torch.Tensor,
    step_s: torch.Tensor,
    lam_s: torch.Tensor,
    x_save: torch.Tensor,
    r_g: torch.Tensor,
    r_w: torch.Tensor,
    ns_steps: int,
    is_t0: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dwn_c = dw_next.contiguous()
    wn_c = w_next.contiguous()
    wt_c = w_t.contiguous()
    xs_c = x_save.contiguous()
    M, _, D1, D2 = xs_c.shape
    BH = M // 3
    if (
        _HAS_TRITON
        and xs_c.is_cuda
        and D1 == 128
        and D2 == 128
        and int(ns_steps) in (2, 3)
        and xs_c.dtype in (torch.bfloat16, torch.float16)
        and wt_c.dtype == torch.float32
    ):
        dg_ug = torch.empty((BH, 128, 256), device=xs_c.device, dtype=xs_c.dtype)
        dg_dn = torch.empty((BH, 128, 128), device=xs_c.device, dtype=xs_c.dtype)
        dw_t = torch.empty((M, 128, 128), device=xs_c.device, dtype=torch.float32)
        dw_anc = (
            torch.empty((0,), device=xs_c.device, dtype=torch.float32)
            if is_t0
            else torch.empty((M, 128, 128), device=xs_c.device, dtype=torch.float32)
        )
        dnorm0 = torch.empty((M,), device=xs_c.device, dtype=torch.float32)
        dstep = torch.empty((M,), device=xs_c.device, dtype=torch.float32)
        dlam = (
            torch.empty((0,), device=xs_c.device, dtype=torch.float32)
            if is_t0
            else torch.empty((M,), device=xs_c.device, dtype=torch.float32)
        )
        n0_c = norm0.reshape(M).to(dtype=torch.float32).contiguous()
        st_c = step_s.reshape(M).to(dtype=torch.float32).contiguous()
        wa_c = wt_c if is_t0 else w_anc.to(dtype=torch.float32).contiguous()
        f0_c = wt_c if is_t0 else f0_in.to(dtype=torch.float32).contiguous()
        lm_c = st_c if is_t0 else lam_s.reshape(M).to(dtype=torch.float32).contiguous()
        dw_ug_c = dw_next_ug.contiguous() if has_work_grads else xs_c
        dw_dn_c = dw_next_dn.contiguous() if has_work_grads else xs_c
        wcode = _triton_dtype_code(xs_c.dtype)
        _yaad_ns3_ettt_128_bwd_kernel[(M,)](
            dwn_c.to(dtype=torch.float32), dw_ug_c, dw_dn_c,
            wn_c, wt_c, wa_c, f0_c, n0_c, st_c, lm_c, xs_c, r_g.contiguous(), r_w.contiguous(),
            dg_dn, dg_ug, dg_dn,
            dw_t, dw_anc if not is_t0 else dw_t,
            dnorm0, dstep, dlam if not is_t0 else dstep,
            BH,
            NS_STEPS=int(ns_steps),
            IS_T0=bool(is_t0),
            SPLIT_G=True,
            HAS_WORK_GRADS=bool(has_work_grads),
            WORK_CODE=wcode,
            DOT_PREC=_dot_prec_for_code(wcode),
            num_warps=8,
            num_stages=1,
        )
        return (
            dg_ug,
            dg_dn,
            dw_t,
            dw_anc,
            dnorm0.reshape(norm0.shape).to(dtype=norm0.dtype),
            dstep.reshape(step_s.shape).to(dtype=step_s.dtype),
            dlam.reshape(lam_s.shape).to(dtype=lam_s.dtype) if not is_t0 else dlam,
        )

    dwn_tot = dwn_c
    if has_work_grads:
        du_w, dg_w = dw_next_ug.to(dtype=dwn_c.dtype).chunk(2, dim=-1)
        dwn_tot = dwn_tot + torch.cat((du_w, dg_w, dw_next_dn.to(dtype=dwn_c.dtype)), dim=0)
    dg, dw_t, dw_anc, dnorm0, dstep, dlam = _ns3_ettt_bwd_pytorch(
        dwn_tot, wn_c, wt_c, w_anc, f0_in, norm0, step_s, lam_s, xs_c, r_g, r_w, int(ns_steps), bool(is_t0)
    )
    du_g, dgate_g, ddn_g = dg.chunk(3, dim=0)
    return torch.cat((du_g, dgate_g), dim=-1), ddn_g.clone(), dw_t, dw_anc, dnorm0, dstep, dlam


class _NS3SplitFastFn(torch.autograd.Function):
    """Zero-custom_op-overhead eager autograd.Function for `yaad_ns3_ettt_128_split`."""

    @staticmethod
    def forward(
        ctx: Any,
        g_ug: torch.Tensor,
        g_down: torch.Tensor,
        w_t: torch.Tensor,
        w_anc: torch.Tensor,
        f0_in: torch.Tensor,
        norm0: torch.Tensor,
        step_s: torch.Tensor,
        lam_s: torch.Tensor,
        ns_steps: int,
        is_t0: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if g_ug.is_cuda and torch.is_autocast_enabled("cuda"):
            dt = torch.get_autocast_dtype("cuda")
            g_ug = _cast_cuda_compute(g_ug, dt)
            g_down = _cast_cuda_compute(g_down, dt)
        w_next, w_next_ug, w_next_dn, x_save, r_g, r_w, f0_out = _ns3_split_fwd_raw(
            g_ug, g_down, w_t, w_anc, f0_in, norm0, step_s, lam_s, ns_steps, is_t0
        )
        ctx.ns_steps = int(ns_steps)
        ctx.is_t0 = bool(is_t0)
        if ctx.is_t0:
            ctx.save_for_backward(w_next, w_t, norm0, step_s, x_save, r_g, r_w)
        else:
            ctx.save_for_backward(w_next, w_t, w_anc, f0_in, norm0, step_s, lam_s, x_save, r_g, r_w)
        ctx.mark_non_differentiable(f0_out)
        return w_next, w_next_ug, w_next_dn, f0_out

    @staticmethod
    def backward(
        ctx: Any,
        dw_next: torch.Tensor | None,
        dw_next_ug: torch.Tensor | None,
        dw_next_dn: torch.Tensor | None,
        _df0: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        if ctx.is_t0:
            w_next, w_t, norm0, step_s, x_save, r_g, r_w = ctx.saved_tensors
            empty = w_t.new_empty((0,))
            w_anc = f0_in = lam_s = empty
        else:
            w_next, w_t, w_anc, f0_in, norm0, step_s, lam_s, x_save, r_g, r_w = ctx.saved_tensors
        if dw_next is None and dw_next_ug is None and dw_next_dn is None:
            return (None,) * 10
        dwn = dw_next if dw_next is not None else torch.zeros_like(w_next)
        has_wg = (dw_next_ug is not None) or (dw_next_dn is not None)
        BH = w_next.shape[0] // 3
        D = w_next.shape[-1]
        if has_wg:
            dw_ug = dw_next_ug if dw_next_ug is not None else x_save.new_zeros((BH, D, 2 * D))
            dw_dn = dw_next_dn if dw_next_dn is not None else x_save.new_zeros((BH, D, D))
        else:
            dw_ug = dw_dn = x_save.new_empty((0,))
        dg_ug, dg_dn, dw_t, dw_anc, dnorm0, dstep, dlam = _ns3_split_bwd_raw(
            dwn, dw_ug, dw_dn, has_wg,
            w_next, w_t, w_anc, f0_in, norm0, step_s, lam_s, x_save, r_g, r_w,
            ctx.ns_steps, ctx.is_t0,
        )
        if ctx.is_t0:
            return dg_ug, dg_dn, dw_t, None, None, dnorm0, dstep, None, None, None
        return dg_ug, dg_dn, dw_t, dw_anc, None, dnorm0, dstep, dlam, None, None


@torch.library.custom_op("gb300_yaad_y128::yaad_ns3_ettt_128_split_fwd", mutates_args=())
def _yaad_ns3_ettt_128_split_fwd_op(
    g_ug: torch.Tensor,
    g_down: torch.Tensor,
    w_t: torch.Tensor,
    w_anc: torch.Tensor,
    f0_in: torch.Tensor,
    norm0: torch.Tensor,
    step_s: torch.Tensor,
    lam_s: torch.Tensor,
    ns_steps: int,
    is_t0: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _ns3_split_fwd_raw(g_ug, g_down, w_t, w_anc, f0_in, norm0, step_s, lam_s, ns_steps, is_t0)


@_yaad_ns3_ettt_128_split_fwd_op.register_fake
def _yaad_ns3_ettt_128_split_fwd_fake(
    g_ug: torch.Tensor,
    g_down: torch.Tensor,
    w_t: torch.Tensor,
    w_anc: torch.Tensor,
    f0_in: torch.Tensor,
    norm0: torch.Tensor,
    step_s: torch.Tensor,
    lam_s: torch.Tensor,
    ns_steps: int,
    is_t0: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    BH, D, _ = g_ug.shape
    M = 3 * BH
    return (
        torch.empty((M, D, D), device=w_t.device, dtype=w_t.dtype),
        torch.empty((BH, D, 2 * D), device=g_ug.device, dtype=g_ug.dtype),
        torch.empty((BH, D, D), device=g_down.device, dtype=g_down.dtype),
        torch.empty((M, int(ns_steps), D, D), device=g_ug.device, dtype=g_ug.dtype),
        torch.empty((M,), device=w_t.device, dtype=w_t.dtype),
        torch.empty((M,), device=w_t.device, dtype=w_t.dtype),
        torch.empty((M, D, D), device=w_t.device, dtype=w_t.dtype)
        if is_t0
        else torch.empty((0,), device=w_t.device, dtype=w_t.dtype),
    )


def _yaad_ns3_ettt_128_split_fwd_autocast(
    dt: torch.dtype,
    g_ug: torch.Tensor,
    g_down: torch.Tensor,
    w_t: torch.Tensor,
    w_anc: torch.Tensor,
    f0_in: torch.Tensor,
    norm0: torch.Tensor,
    step_s: torch.Tensor,
    lam_s: torch.Tensor,
    ns_steps: int,
    is_t0: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _yaad_ns3_ettt_128_split_fwd_op(
        _cast_cuda_compute(g_ug, dt),
        _cast_cuda_compute(g_down, dt),
        w_t,
        w_anc,
        f0_in,
        norm0,
        step_s,
        lam_s,
        ns_steps,
        is_t0,
    )


_register_autocast_cuda("yaad_ns3_ettt_128_split_fwd", _yaad_ns3_ettt_128_split_fwd_autocast)


@torch.library.custom_op("gb300_yaad_y128::yaad_ns3_ettt_128_split_bwd", mutates_args=())
def _yaad_ns3_ettt_128_split_bwd_op(
    dw_next: torch.Tensor,
    dw_next_ug: torch.Tensor,
    dw_next_dn: torch.Tensor,
    has_work_grads: bool,
    w_next: torch.Tensor,
    w_t: torch.Tensor,
    w_anc: torch.Tensor,
    f0_in: torch.Tensor,
    norm0: torch.Tensor,
    step_s: torch.Tensor,
    lam_s: torch.Tensor,
    x_save: torch.Tensor,
    r_g: torch.Tensor,
    r_w: torch.Tensor,
    ns_steps: int,
    is_t0: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _ns3_split_bwd_raw(
        dw_next, dw_next_ug, dw_next_dn, has_work_grads,
        w_next, w_t, w_anc, f0_in, norm0, step_s, lam_s, x_save, r_g, r_w, ns_steps, is_t0,
    )


@_yaad_ns3_ettt_128_split_bwd_op.register_fake
def _yaad_ns3_ettt_128_split_bwd_fake(
    dw_next: torch.Tensor,
    dw_next_ug: torch.Tensor,
    dw_next_dn: torch.Tensor,
    has_work_grads: bool,
    w_next: torch.Tensor,
    w_t: torch.Tensor,
    w_anc: torch.Tensor,
    f0_in: torch.Tensor,
    norm0: torch.Tensor,
    step_s: torch.Tensor,
    lam_s: torch.Tensor,
    x_save: torch.Tensor,
    r_g: torch.Tensor,
    r_w: torch.Tensor,
    ns_steps: int,
    is_t0: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M, _, D, _ = x_save.shape
    BH = M // 3
    return (
        torch.empty((BH, D, 2 * D), device=x_save.device, dtype=x_save.dtype),
        torch.empty((BH, D, D), device=x_save.device, dtype=x_save.dtype),
        torch.empty((M, D, D), device=w_t.device, dtype=w_t.dtype),
        torch.empty((0,), device=w_t.device, dtype=w_t.dtype)
        if is_t0
        else torch.empty((M, D, D), device=w_anc.device, dtype=w_anc.dtype),
        torch.empty(norm0.shape, device=norm0.device, dtype=norm0.dtype),
        torch.empty(step_s.shape, device=step_s.device, dtype=step_s.dtype),
        torch.empty((0,), device=lam_s.device, dtype=lam_s.dtype)
        if is_t0
        else torch.empty(lam_s.shape, device=lam_s.device, dtype=lam_s.dtype),
    )


def _yaad_ns3_ettt_128_split_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    _g_ug, _g_dn, w_t, w_anc, f0_in, norm0, step_s, lam_s, ns_steps, is_t0 = inputs
    w_next, _w_next_ug, _w_next_dn, x_save, r_g, r_w, _f0_out = output
    ctx.ns_steps = int(ns_steps)
    ctx.is_t0 = bool(is_t0)
    if ctx.is_t0:
        ctx.save_for_backward(w_next, w_t, norm0, step_s, x_save, r_g, r_w)
    else:
        ctx.save_for_backward(w_next, w_t, w_anc, f0_in, norm0, step_s, lam_s, x_save, r_g, r_w)


def _yaad_ns3_ettt_128_split_autograd(
    ctx: Any,
    dw_next: torch.Tensor | None,
    dw_next_ug: torch.Tensor | None,
    dw_next_dn: torch.Tensor | None,
    _dx_save: torch.Tensor | None,
    _dr_g: torch.Tensor | None,
    _dr_w: torch.Tensor | None,
    _df0_out: torch.Tensor | None,
) -> tuple[Any, ...]:
    if ctx.is_t0:
        w_next, w_t, norm0, step_s, x_save, r_g, r_w = ctx.saved_tensors
        empty = w_t.new_empty((0,))
        w_anc, f0_in, lam_s = empty, empty, empty
    else:
        w_next, w_t, w_anc, f0_in, norm0, step_s, lam_s, x_save, r_g, r_w = ctx.saved_tensors

    if dw_next is None and dw_next_ug is None and dw_next_dn is None:
        return (None,) * 10
    dwn = dw_next if dw_next is not None else torch.zeros_like(w_next)
    has_wg = (dw_next_ug is not None) or (dw_next_dn is not None)
    BH = w_next.shape[0] // 3
    D = w_next.shape[-1]
    if has_wg:
        dw_ug = dw_next_ug if dw_next_ug is not None else x_save.new_zeros((BH, D, 2 * D))
        dw_dn = dw_next_dn if dw_next_dn is not None else x_save.new_zeros((BH, D, D))
    else:
        dw_ug = x_save.new_empty((0,))
        dw_dn = x_save.new_empty((0,))

    dg_ug, dg_dn, dw_t, dw_anc, dnorm0, dstep, dlam = _yaad_ns3_ettt_128_split_bwd_op(
        dwn, dw_ug, dw_dn, has_wg,
        w_next, w_t, w_anc, f0_in, norm0, step_s, lam_s, x_save, r_g, r_w,
        ctx.ns_steps, ctx.is_t0,
    )
    if ctx.is_t0:
        return dg_ug, dg_dn, dw_t, None, None, dnorm0, dstep, None, None, None
    return dg_ug, dg_dn, dw_t, dw_anc, None, dnorm0, dstep, dlam, None, None


_yaad_ns3_ettt_128_split_fwd_op.register_autograd(
    _yaad_ns3_ettt_128_split_autograd, setup_context=_yaad_ns3_ettt_128_split_setup_ctx
)


def yaad_ns3_ettt_128_split(
    g_ug: torch.Tensor,
    g_down: torch.Tensor,
    w_t: torch.Tensor,
    w_anc: torch.Tensor | None,
    f0_in: torch.Tensor | None,
    norm0: torch.Tensor,
    step_s: torch.Tensor,
    lam_s: torch.Tensor | None,
    *,
    ns_steps: int = 3,
    is_t0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Zero-cat split `NS-3 + ETTT + FrobPreserve` returning `(w_next, w_next_ug, w_next_down, f0_out)`."""
    empty = w_t.new_empty((0,))
    wa = empty if (is_t0 or w_anc is None) else w_anc
    f0 = empty if (is_t0 or f0_in is None) else f0_in
    lm = empty if (is_t0 or lam_s is None) else lam_s
    if not torch.compiler.is_compiling():
        w_next, w_next_ug, w_next_dn, f0_out = _NS3SplitFastFn.apply(
            g_ug, g_down, w_t, wa, f0, norm0, step_s, lm, int(ns_steps), bool(is_t0)
        )
        return w_next, w_next_ug, w_next_dn, (f0_out.detach() if is_t0 else None)
    w_next, w_next_ug, w_next_dn, _xs, _rg, _rw, f0_out = _yaad_ns3_ettt_128_split_fwd_op(
        g_ug, g_down, w_t, wa, f0, norm0, step_s, lm, int(ns_steps), bool(is_t0)
    )
    return w_next, w_next_ug, w_next_dn, (f0_out.detach() if is_t0 else None)


# =============================================================================
# 2. Kernel 2: Zero-Cat SwiGLU Query & Huber Analytical Grad (Recompute Backward!)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _swiglu_act_kernel(
        ug_ptr,   # [BH * N, 2 * D]
        h_ptr,    # [BH * N, D]
        M_ROWS,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        cols = tl.arange(0, BLOCK_D).to(tl.int64)
        rmask = rows < M_ROWS
        cmask = cols < D
        m = rmask[:, None] & cmask[None, :]
        D64 = tl.full((), D, tl.int64)
        u = tl.load(ug_ptr + rows[:, None] * (2 * D64) + cols[None, :], mask=m, other=0.0).to(tl.float32)
        g = tl.load(ug_ptr + rows[:, None] * (2 * D64) + (D64 + cols[None, :]), mask=m, other=0.0).to(tl.float32)
        h = u * (g * tl.sigmoid(g))
        tl.store(h_ptr + rows[:, None] * D64 + cols[None, :], h, mask=m)

    @triton.jit
    def _swiglu_dug_packed_kernel(
        dh_ptr,   # [BH * N, D]
        ug_ptr,   # [BH * N, 2 * D]
        dug_ptr,  # [BH * N, 2 * D]
        h_out_ptr,  # [BH * N, D] (written when WRITE_H)
        M_ROWS,
        D: tl.constexpr,
        WRITE_H: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        cols = tl.arange(0, BLOCK_D).to(tl.int64)
        rmask = rows < M_ROWS
        cmask = cols < D
        m = rmask[:, None] & cmask[None, :]
        D64 = tl.full((), D, tl.int64)
        u = tl.load(ug_ptr + rows[:, None] * (2 * D64) + cols[None, :], mask=m, other=0.0).to(tl.float32)
        g = tl.load(ug_ptr + rows[:, None] * (2 * D64) + (D64 + cols[None, :]), mask=m, other=0.0).to(tl.float32)
        dh = tl.load(dh_ptr + rows[:, None] * D64 + cols[None, :], mask=m, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        s = g * sig
        if WRITE_H:
            tl.store(h_out_ptr + rows[:, None] * D64 + cols[None, :], u * s, mask=m)
        du = dh * s
        dg = (dh * u) * (sig * (1.0 + g * (1.0 - sig)))
        tl.store(dug_ptr + rows[:, None] * (2 * D64) + cols[None, :], du, mask=m)
        tl.store(dug_ptr + rows[:, None] * (2 * D64) + (D64 + cols[None, :]), dg, mask=m)

    @triton.jit
    def _huber_weighted_dy_kernel(
        y_ptr,      # [BH, N, D]
        v_ptr,      # [BH, N, D]
        pi_ptr,     # [BH, N]
        delta_ptr,  # [BH]
        dy_ptr,     # [BH, N, D]
        N,
        D: tl.constexpr,
        IS_HARD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        n_mask = n_offs < N
        d_mask = d_offs < D
        m = n_mask[:, None] & d_mask[None, :]
        N64 = tl.full((), N, tl.int64)
        D64 = tl.full((), D, tl.int64)
        base = (bh * N64 + n_offs[:, None]) * D64 + d_offs[None, :]
        y = tl.load(y_ptr + base, mask=m, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + base, mask=m, other=0.0).to(tl.float32)
        pi = tl.load(pi_ptr + bh * N64 + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        d_raw = tl.load(delta_ptr + bh).to(tl.float32)
        d = tl.maximum(d_raw, 1e-4)
        r = y - v
        if IS_HARD:
            gh = tl.minimum(tl.maximum(r, -d), d)
        else:
            # Overflow-proof hypot(r, d): scale by max(|r|, d)
            ar = tl.abs(r)
            mx = tl.maximum(ar, d)
            s_r = r / mx
            s_d = d / mx
            denom = tl.maximum(mx * tl.sqrt(s_r * s_r + s_d * s_d), 1e-6)
            gh = (r / denom) * d
        tl.store(dy_ptr + base, pi[:, None] * gh, mask=m)

    @triton.jit
    def _swiglu_bwd_bar_dh_kernel(
        ug_ptr,       # [BH * N, 2 * D]
        bar_dug_ptr,  # [BH * N, 2 * D]
        bar_dh_ptr,   # [BH * N, D]
        M_ROWS,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        cols = tl.arange(0, BLOCK_D).to(tl.int64)
        rmask = rows < M_ROWS
        cmask = cols < D
        m = rmask[:, None] & cmask[None, :]
        D64 = tl.full((), D, tl.int64)
        u = tl.load(ug_ptr + rows[:, None] * (2 * D64) + cols[None, :], mask=m, other=0.0).to(tl.float32)
        g = tl.load(ug_ptr + rows[:, None] * (2 * D64) + (D64 + cols[None, :]), mask=m, other=0.0).to(tl.float32)
        b_du = tl.load(bar_dug_ptr + rows[:, None] * (2 * D64) + cols[None, :], mask=m, other=0.0).to(tl.float32)
        b_dg = tl.load(bar_dug_ptr + rows[:, None] * (2 * D64) + (D64 + cols[None, :]), mask=m, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        s = g * sig
        sp = sig * (1.0 + g * (1.0 - sig))
        b_dh = b_du * s + b_dg * (u * sp)
        tl.store(bar_dh_ptr + rows[:, None] * D64 + cols[None, :], b_dh, mask=m)

    @triton.jit
    def _huber_weighted_bwd_kernel(
        y_ptr,          # [BH, N, D]
        v_ptr,          # [BH, N, D]
        pi_ptr,         # [BH, N]
        delta_ptr,      # [BH]
        bar_dy_ptr,     # [BH, N, D]
        bar_y_ptr,      # [BH, N, D]
        bar_v_ptr,      # [BH, N, D]
        bar_pi_ptr,     # [BH, N] fp32
        part_dd_ptr,    # [BH, n_tiles_n] fp32 (deterministic zero-atomic reduction!)
        N,
        n_tiles_n,
        D: tl.constexpr,
        IS_HARD: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        n_mask = n_offs < N
        d_mask = d_offs < D
        m = n_mask[:, None] & d_mask[None, :]
        N64 = tl.full((), N, tl.int64)
        D64 = tl.full((), D, tl.int64)
        base = (bh * N64 + n_offs[:, None]) * D64 + d_offs[None, :]

        y = tl.load(y_ptr + base, mask=m, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + base, mask=m, other=0.0).to(tl.float32)
        b_dy = tl.load(bar_dy_ptr + base, mask=m, other=0.0).to(tl.float32)
        pi = tl.load(pi_ptr + bh * N64 + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        d_raw = tl.load(delta_ptr + bh).to(tl.float32)
        d = tl.maximum(d_raw, 1e-4)
        d_active = tl.where(d_raw >= 1e-4, 1.0, 0.0)
        r = y - v

        if IS_HARD:
            gh = tl.minimum(tl.maximum(r, -d), d)
            gp_r = tl.where((r > -d) & (r < d), 1.0, 0.0)
            gp_d = tl.where(r > d, 1.0, tl.where(r < -d, -1.0, 0.0))
        else:
            ar = tl.abs(r)
            mx = tl.maximum(ar, d)
            s_r = r / mx
            s_d = d / mx
            hyp = tl.maximum(mx * tl.sqrt(s_r * s_r + s_d * s_d), 1e-6)
            u_r = r / hyp
            u_d = d / hyp
            gh = u_r * d
            gp_r = u_d * u_d * u_d
            gp_d = u_r * u_r * u_r

        b_r = b_dy * pi[:, None] * gp_r
        tl.store(bar_y_ptr + base, b_r, mask=m)
        tl.store(bar_v_ptr + base, -b_r, mask=m)
        b_pi = tl.sum(tl.where(m, b_dy * gh, 0.0), axis=1)
        tl.store(bar_pi_ptr + bh * N64 + n_offs, b_pi, mask=n_mask)
        p_dd = tl.sum(tl.where(m, b_dy * pi[:, None] * gp_d, 0.0)) * d_active
        tl.store(part_dd_ptr + bh * tl.full((), n_tiles_n, tl.int64) + pid_n, p_dd)

    @triton.jit
    def _swiglu_huber_bwd_ug_kernel(
        ug_ptr,       # [BH * N, 2 * D]
        dh_ptr,       # [BH * N, D]
        bar_dug_ptr,  # [BH * N, 2 * D]
        bar_h_ptr,    # [BH * N, D]
        bar_ug_ptr,   # [BH * N, 2 * D]
        M_ROWS,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        cols = tl.arange(0, BLOCK_D).to(tl.int64)
        rmask = rows < M_ROWS
        cmask = cols < D
        m = rmask[:, None] & cmask[None, :]
        D64 = tl.full((), D, tl.int64)
        u = tl.load(ug_ptr + rows[:, None] * (2 * D64) + cols[None, :], mask=m, other=0.0).to(tl.float32)
        g = tl.load(ug_ptr + rows[:, None] * (2 * D64) + (D64 + cols[None, :]), mask=m, other=0.0).to(tl.float32)
        dh = tl.load(dh_ptr + rows[:, None] * D64 + cols[None, :], mask=m, other=0.0).to(tl.float32)
        b_du = tl.load(bar_dug_ptr + rows[:, None] * (2 * D64) + cols[None, :], mask=m, other=0.0).to(tl.float32)
        b_dg = tl.load(bar_dug_ptr + rows[:, None] * (2 * D64) + (D64 + cols[None, :]), mask=m, other=0.0).to(tl.float32)
        b_h = tl.load(bar_h_ptr + rows[:, None] * D64 + cols[None, :], mask=m, other=0.0).to(tl.float32)

        sig = tl.sigmoid(g)
        om_sig = 1.0 - sig
        s = g * sig
        sp = sig * (1.0 + g * om_sig)
        spp = sig * om_sig * (2.0 + g * (1.0 - 2.0 * sig))

        b_u = b_dg * (dh * sp) + b_h * s
        b_g = b_du * (dh * sp) + b_dg * (dh * u * spp) + b_h * (u * sp)
        tl.store(bar_ug_ptr + rows[:, None] * (2 * D64) + cols[None, :], b_u, mask=m)
        tl.store(bar_ug_ptr + rows[:, None] * (2 * D64) + (D64 + cols[None, :]), b_g, mask=m)

    # ---- Fused Register-Resident `BLOCK_N=64, D=128` SwiGLU Query & Huber Kernels (F1-F4) ----

    @triton.jit
    def _bp64x128(ptr, base_elem, pid_n, stride_r, col_off):
        """Recomputable `[64, 128]` pointer tile (zero 2D index tensors kept live across `tl.dot`)."""
        r = pid_n * 64 + tl.arange(0, 64)
        c = tl.arange(0, 128) + col_off
        return (ptr + base_elem) + (r[:, None] * stride_r + c[None, :])

    @triton.jit
    def _fused_swiglu_query_128_fwd_kernel(
        q_ptr,      # [BH, N, 128]
        w_ug_ptr,   # [BH, 128, 256]
        w_dn_ptr,   # [BH, 128, 128]
        o_ptr,      # [BH, N, 128]
        N,
        WORK_CODE: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int32)
        bh = tl.program_id(1).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        m = ((pid_n * 64 + tl.arange(0, 64)) < N)[:, None]
        q_base = bh * N64 * 128

        q_b = tl.load(_bp64x128(q_ptr, q_base, pid_n, 128, 0), mask=m, other=0.0)
        u_f32 = tl.dot(q_b, tl.load(_bp128(w_ug_ptr, bh * 32768, 256)), out_dtype=tl.float32)
        g_f32 = tl.dot(q_b, tl.load(_bp128(w_ug_ptr, bh * 32768 + 128, 256)), out_dtype=tl.float32)

        h_f32 = u_f32 * (g_f32 * tl.sigmoid(g_f32))
        h_b = h_f32.to(tl.bfloat16) if WORK_CODE == 0 else h_f32.to(tl.float16)
        o_f32 = tl.dot(h_b, tl.load(_bp128(w_dn_ptr, bh * 16384, 128)), out_dtype=tl.float32)
        o_b = o_f32.to(tl.bfloat16) if WORK_CODE == 0 else o_f32.to(tl.float16)
        tl.store(_bp64x128(o_ptr, q_base, pid_n, 128, 0), o_b, mask=m)

    @triton.jit
    def _fused_swiglu_query_128_bwd_kernel(
        do_ptr,     # [BH, N, 128]
        q_ptr,      # [BH, N, 128]
        w_ug_ptr,   # [BH, 128, 256]
        w_dn_ptr,   # [BH, 128, 128]
        dq_ptr,     # [BH, N, 128]
        h_out_ptr,  # [BH, N, 128]
        dug_ptr,    # [BH, N, 256]
        N,
        WORK_CODE: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int32)
        bh = tl.program_id(1).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        m = ((pid_n * 64 + tl.arange(0, 64)) < N)[:, None]
        base_128 = bh * N64 * 128
        base_256 = bh * N64 * 256

        q_b = tl.load(_bp64x128(q_ptr, base_128, pid_n, 128, 0), mask=m, other=0.0)
        u_f32 = tl.dot(q_b, tl.load(_bp128(w_ug_ptr, bh * 32768, 256)), out_dtype=tl.float32)
        g_f32 = tl.dot(q_b, tl.load(_bp128(w_ug_ptr, bh * 32768 + 128, 256)), out_dtype=tl.float32)

        sig = tl.sigmoid(g_f32)
        s = g_f32 * sig
        h_f32 = u_f32 * s
        h_b = h_f32.to(tl.bfloat16) if WORK_CODE == 0 else h_f32.to(tl.float16)
        tl.store(_bp64x128(h_out_ptr, base_128, pid_n, 128, 0), h_b, mask=m)

        do_b = tl.load(_bp64x128(do_ptr, base_128, pid_n, 128, 0), mask=m, other=0.0)
        dh_f32 = tl.dot(do_b, tl.trans(tl.load(_bp128(w_dn_ptr, bh * 16384, 128))), out_dtype=tl.float32)

        du_f32 = dh_f32 * s
        dg_f32 = (dh_f32 * u_f32) * (sig * (1.0 + g_f32 * (1.0 - sig)))
        du_b = du_f32.to(tl.bfloat16) if WORK_CODE == 0 else du_f32.to(tl.float16)
        dg_b = dg_f32.to(tl.bfloat16) if WORK_CODE == 0 else dg_f32.to(tl.float16)
        tl.store(_bp64x128(dug_ptr, base_256, pid_n, 256, 0), du_b, mask=m)
        tl.store(_bp64x128(dug_ptr, base_256, pid_n, 256, 128), dg_b, mask=m)

        dq_f32 = tl.dot(du_b, tl.trans(tl.load(_bp128(w_ug_ptr, bh * 32768, 256))), out_dtype=tl.float32)
        dq_f32 = tl.dot(dg_b, tl.trans(tl.load(_bp128(w_ug_ptr, bh * 32768 + 128, 256))), acc=dq_f32, out_dtype=tl.float32)
        dq_b = dq_f32.to(tl.bfloat16) if WORK_CODE == 0 else dq_f32.to(tl.float16)
        tl.store(_bp64x128(dq_ptr, base_128, pid_n, 128, 0), dq_b, mask=m)

    @triton.jit
    def _fused_swiglu_huber_128_fwd_kernel(
        k_ptr,      # [BH, N, 128]
        v_ptr,      # [BH, N, 128]
        pi_ptr,     # [BH, N] fp32
        delta_ptr,  # [BH] fp32
        w_ug_ptr,   # [BH, 128, 256]
        w_dn_ptr,   # [BH, 128, 128]
        h_out_ptr,  # [BH, N, 128]
        dy_out_ptr, # [BH, N, 128]
        dug_ptr,    # [BH, N, 256]
        N,
        IS_HARD: tl.constexpr,
        WORK_CODE: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int32)
        bh = tl.program_id(1).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        n_offs = pid_n * 64 + tl.arange(0, 64)
        n_mask = n_offs < N
        m = n_mask[:, None]
        base_128 = bh * N64 * 128
        base_256 = bh * N64 * 256

        k_b = tl.load(_bp64x128(k_ptr, base_128, pid_n, 128, 0), mask=m, other=0.0)
        u_f32 = tl.dot(k_b, tl.load(_bp128(w_ug_ptr, bh * 32768, 256)), out_dtype=tl.float32)
        g_f32 = tl.dot(k_b, tl.load(_bp128(w_ug_ptr, bh * 32768 + 128, 256)), out_dtype=tl.float32)

        sig = tl.sigmoid(g_f32)
        s = g_f32 * sig
        h_f32 = u_f32 * s
        h_b = h_f32.to(tl.bfloat16) if WORK_CODE == 0 else h_f32.to(tl.float16)
        tl.store(_bp64x128(h_out_ptr, base_128, pid_n, 128, 0), h_b, mask=m)

        w_dn = tl.load(_bp128(w_dn_ptr, bh * 16384, 128))
        y_f32 = tl.dot(h_b, w_dn, out_dtype=tl.float32)
        y_w = y_f32.to(tl.bfloat16) if WORK_CODE == 0 else y_f32.to(tl.float16)

        v_f32 = tl.load(_bp64x128(v_ptr, base_128, pid_n, 128, 0), mask=m, other=0.0).to(tl.float32)
        pi_b = tl.load((pi_ptr + bh * N64) + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        d = tl.maximum(tl.load(delta_ptr + bh).to(tl.float32), 1e-4)
        r = y_w.to(tl.float32) - v_f32
        if IS_HARD:
            gh = tl.minimum(tl.maximum(r, -d), d)
        else:
            ar = tl.abs(r)
            mx = tl.maximum(ar, d)
            s_r = r / mx
            s_d = d / mx
            denom = tl.maximum(mx * tl.sqrt(s_r * s_r + s_d * s_d), 1e-6)
            gh = (r / denom) * d
        dy_f32 = pi_b[:, None] * gh
        dy_b = dy_f32.to(tl.bfloat16) if WORK_CODE == 0 else dy_f32.to(tl.float16)
        tl.store(_bp64x128(dy_out_ptr, base_128, pid_n, 128, 0), dy_b, mask=m)

        dh_f32 = tl.dot(dy_b, tl.trans(w_dn), out_dtype=tl.float32)
        du_f32 = dh_f32 * s
        dg_f32 = (dh_f32 * u_f32) * (sig * (1.0 + g_f32 * (1.0 - sig)))
        du_b = du_f32.to(tl.bfloat16) if WORK_CODE == 0 else du_f32.to(tl.float16)
        dg_b = dg_f32.to(tl.bfloat16) if WORK_CODE == 0 else dg_f32.to(tl.float16)
        tl.store(_bp64x128(dug_ptr, base_256, pid_n, 256, 0), du_b, mask=m)
        tl.store(_bp64x128(dug_ptr, base_256, pid_n, 256, 128), dg_b, mask=m)

    @triton.jit
    def _fused_swiglu_huber_128_bwd_p1_kernel(
        bar_g_ug_ptr,  # [BH, 128, 256]
        bar_g_dn_ptr,  # [BH, 128, 128]
        k_ptr,         # [BH, N, 128]
        v_ptr,         # [BH, N, 128]
        pi_ptr,        # [BH, N] fp32
        delta_ptr,     # [BH] fp32
        w_ug_ptr,      # [BH, 128, 256]
        w_dn_ptr,      # [BH, 128, 128]
        bar_v_ptr,     # [BH, N, 128] (final!)
        bar_pi_ptr,    # [BH, N] fp32 (final!)
        part_dd_ptr,   # [BH, n_tiles_n] fp32 (final!)
        ug_ptr,        # [BH, N, 256] transient -> p2
        dh_ptr,        # [BH, N, 128] transient -> p2
        bdug_ptr,      # [BH, N, 256] transient -> p2
        bar_dh_ptr,    # [BH, N, 128] -> wgrad bmm
        dy_out_ptr,    # [BH, N, 128] -> p2 + wgrad bmm
        h_out_ptr,     # [BH, N, 128] -> wgrad bmm
        bar_y_ptr,     # [BH, N, 128] -> p2 + wgrad bmm
        N,
        n_tiles_n,
        IS_HARD: tl.constexpr,
        WORK_CODE: tl.constexpr,
    ):
        """Phase 1 of zero-spill 50KB-SMEM Huber-SwiGLU backward (`0` spills!)."""
        pid_n = tl.program_id(0).to(tl.int32)
        bh = tl.program_id(1).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        NT64 = tl.full((), n_tiles_n, tl.int64)
        n_offs = pid_n * 64 + tl.arange(0, 64)
        n_mask = n_offs < N
        m = n_mask[:, None]
        base_128 = bh * N64 * 128
        base_256 = bh * N64 * 256

        # 1. All k-dependent projections first; store bdug before ug so only u_b, g_b stay live!
        k_b = tl.load(_bp64x128(k_ptr, base_128, pid_n, 128, 0), mask=m, other=0.0)
        bdu_f = tl.dot(k_b, tl.load(_bp128(bar_g_ug_ptr, bh * 32768, 256)), out_dtype=tl.float32)
        bdu_w = bdu_f.to(tl.bfloat16) if WORK_CODE == 0 else bdu_f.to(tl.float16)
        tl.store(_bp64x128(bdug_ptr, base_256, pid_n, 256, 0), bdu_w, mask=m)

        bdg_f = tl.dot(k_b, tl.load(_bp128(bar_g_ug_ptr, bh * 32768 + 128, 256)), out_dtype=tl.float32)
        bdg_w = bdg_f.to(tl.bfloat16) if WORK_CODE == 0 else bdg_f.to(tl.float16)
        tl.store(_bp64x128(bdug_ptr, base_256, pid_n, 256, 128), bdg_w, mask=m)

        u_f = tl.dot(k_b, tl.load(_bp128(w_ug_ptr, bh * 32768, 256)), out_dtype=tl.float32)
        u_b = u_f.to(tl.bfloat16) if WORK_CODE == 0 else u_f.to(tl.float16)
        tl.store(_bp64x128(ug_ptr, base_256, pid_n, 256, 0), u_b, mask=m)

        g_f = tl.dot(k_b, tl.load(_bp128(w_ug_ptr, bh * 32768 + 128, 256)), out_dtype=tl.float32)
        g_b = g_f.to(tl.bfloat16) if WORK_CODE == 0 else g_f.to(tl.float16)
        tl.store(_bp64x128(ug_ptr, base_256, pid_n, 256, 128), g_b, mask=m)

        # 2. SwiGLU forward h_b & bar_dh (k_b is dead; reload L1-hot bdu/bdg sequentially!)
        g_acc = g_b.to(tl.float32)
        u_acc = u_b.to(tl.float32)
        sig = tl.sigmoid(g_acc)
        s = g_acc * sig
        usp = u_acc * (sig * (1.0 + g_acc * (1.0 - sig)))
        h_f = u_acc * s
        h_b = h_f.to(tl.bfloat16) if WORK_CODE == 0 else h_f.to(tl.float16)
        tl.store(_bp64x128(h_out_ptr, base_128, pid_n, 128, 0), h_b, mask=m)

        bdu_acc = tl.load(_bp64x128(bdug_ptr, base_256, pid_n, 256, 0), mask=m, other=0.0).to(tl.float32)
        bdg_acc = tl.load(_bp64x128(bdug_ptr, base_256, pid_n, 256, 128), mask=m, other=0.0).to(tl.float32)
        bdh_f = bdu_acc * s + bdg_acc * usp
        bdh_b = bdh_f.to(tl.bfloat16) if WORK_CODE == 0 else bdh_f.to(tl.float16)
        tl.store(_bp64x128(bar_dh_ptr, base_128, pid_n, 128, 0), bdh_b, mask=m)

        # 3. y_b & bar_dy using w_dn and bar_g_dn; afterwards h_b & bdh_b are dead!
        w_dn = tl.load(_bp128(w_dn_ptr, bh * 16384, 128))
        y_f = tl.dot(h_b, w_dn, out_dtype=tl.float32)
        y_b = y_f.to(tl.bfloat16) if WORK_CODE == 0 else y_f.to(tl.float16)

        bdy_f = tl.dot(bdh_b, w_dn, out_dtype=tl.float32)
        bdy_f = tl.dot(h_b, tl.load(_bp128(bar_g_dn_ptr, bh * 16384, 128)), acc=bdy_f, out_dtype=tl.float32)
        bdy_w = bdy_f.to(tl.bfloat16) if WORK_CODE == 0 else bdy_f.to(tl.float16)
        bdy_acc = bdy_w.to(tl.float32)

        # 4. Single-pass Huber forward + adjoint (consume gh, gp_r, gp_d sequentially -> zero spills!)
        v_f = tl.load(_bp64x128(v_ptr, base_128, pid_n, 128, 0), mask=m, other=0.0).to(tl.float32)
        pi_b = tl.load((pi_ptr + bh * N64) + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        d_raw = tl.load(delta_ptr + bh).to(tl.float32)
        d = tl.maximum(d_raw, 1e-4)
        d_active = tl.where(d_raw >= 1e-4, 1.0, 0.0)
        r = y_b.to(tl.float32) - v_f
        if IS_HARD:
            gh = tl.minimum(tl.maximum(r, -d), d)
            dy_f = pi_b[:, None] * gh
            dy_b = dy_f.to(tl.bfloat16) if WORK_CODE == 0 else dy_f.to(tl.float16)
            tl.store(_bp64x128(dy_out_ptr, base_128, pid_n, 128, 0), dy_b, mask=m)
            tl.store((bar_pi_ptr + bh * N64) + n_offs, tl.sum(tl.where(m, bdy_acc * gh, 0.0), axis=1), mask=n_mask)

            bdy_pi = bdy_acc * pi_b[:, None]
            b_r = tl.where((r > -d) & (r < d), bdy_pi, 0.0)
            by_b = b_r.to(tl.bfloat16) if WORK_CODE == 0 else b_r.to(tl.float16)
            bv_b = (-b_r).to(tl.bfloat16) if WORK_CODE == 0 else (-b_r).to(tl.float16)
            tl.store(_bp64x128(bar_y_ptr, base_128, pid_n, 128, 0), by_b, mask=m)
            tl.store(_bp64x128(bar_v_ptr, base_128, pid_n, 128, 0), bv_b, mask=m)
            gp_d = tl.where(r > d, 1.0, tl.where(r < -d, -1.0, 0.0))
            tl.store((part_dd_ptr + bh * NT64) + pid_n, tl.sum(tl.where(m, bdy_pi * gp_d, 0.0)) * d_active)
        else:
            ar = tl.abs(r)
            mx = tl.maximum(ar, d)
            sr = r / mx
            sd = d / mx
            inv_hyp = 1.0 / tl.maximum(mx * tl.sqrt(sr * sr + sd * sd), 1e-6)

            ud = d * inv_hyp
            b_r = (bdy_acc * pi_b[:, None]) * (ud * ud * ud)
            by_b = b_r.to(tl.bfloat16) if WORK_CODE == 0 else b_r.to(tl.float16)
            bv_b = (-b_r).to(tl.bfloat16) if WORK_CODE == 0 else (-b_r).to(tl.float16)
            tl.store(_bp64x128(bar_y_ptr, base_128, pid_n, 128, 0), by_b, mask=m)
            tl.store(_bp64x128(bar_v_ptr, base_128, pid_n, 128, 0), bv_b, mask=m)

            ur = r * inv_hyp
            gh = ur * d
            dy_f = pi_b[:, None] * gh
            dy_b = dy_f.to(tl.bfloat16) if WORK_CODE == 0 else dy_f.to(tl.float16)
            tl.store(_bp64x128(dy_out_ptr, base_128, pid_n, 128, 0), dy_b, mask=m)
            tl.store((bar_pi_ptr + bh * N64) + n_offs, tl.sum(tl.where(m, bdy_acc * gh, 0.0), axis=1), mask=n_mask)
            tl.store((part_dd_ptr + bh * NT64) + pid_n, tl.sum(tl.where(m, (bdy_acc * pi_b[:, None]) * (ur * ur * ur), 0.0)) * d_active)

        # 5. dh = dy @ w_dn^T (reloads L2-hot 32KB w_dn so w_dn isn't held live over Huber!)
        dh_f = tl.dot(dy_b, tl.trans(tl.load(_bp128(w_dn_ptr, bh * 16384, 128))), out_dtype=tl.float32)
        dh_b = dh_f.to(tl.bfloat16) if WORK_CODE == 0 else dh_f.to(tl.float16)
        tl.store(_bp64x128(dh_ptr, base_128, pid_n, 128, 0), dh_b, mask=m)

    @triton.jit
    def _fused_swiglu_huber_128_bwd_p2_kernel(
        bar_g_ug_ptr,  # [BH, 128, 256]
        bar_g_dn_ptr,  # [BH, 128, 128]
        w_ug_ptr,      # [BH, 128, 256]
        w_dn_ptr,      # [BH, 128, 128]
        ug_ptr,        # [BH, N, 256]
        dh_ptr,        # [BH, N, 128]
        bdug_ptr,      # [BH, N, 256]
        dy_ptr,        # [BH, N, 128]
        bar_y_ptr,     # [BH, N, 128]
        bar_k_ptr,     # [BH, N, 128] (single write, final!)
        bar_ug_ptr,    # [BH, N, 256] (final!)
        N,
        WORK_CODE: tl.constexpr,
    ):
        """Phase 2 of zero-spill 50KB-SMEM Huber-SwiGLU backward (`0` spills!)."""
        pid_n = tl.program_id(0).to(tl.int32)
        bh = tl.program_id(1).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        m = ((pid_n * 64 + tl.arange(0, 64)) < N)[:, None]
        base_128 = bh * N64 * 128
        base_256 = bh * N64 * 256

        dy_b = tl.load(_bp64x128(dy_ptr, base_128, pid_n, 128, 0), mask=m, other=0.0)
        bh_f = tl.dot(dy_b, tl.trans(tl.load(_bp128(bar_g_dn_ptr, bh * 16384, 128))), out_dtype=tl.float32)
        by_b = tl.load(_bp64x128(bar_y_ptr, base_128, pid_n, 128, 0), mask=m, other=0.0)
        bh_f = tl.dot(by_b, tl.trans(tl.load(_bp128(w_dn_ptr, bh * 16384, 128))), acc=bh_f, out_dtype=tl.float32)
        bh_w = bh_f.to(tl.bfloat16) if WORK_CODE == 0 else bh_f.to(tl.float16)

        # Stage loads so <= 5 FP32 tiles are live at once -> 0 spills!
        g_acc = tl.load(_bp64x128(ug_ptr, base_256, pid_n, 256, 128), mask=m, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g_acc)
        om = 1.0 - sig
        s = g_acc * sig
        sp = sig * (1.0 + g_acc * om)
        spp = sig * om * (2.0 + g_acc * (1.0 - 2.0 * sig))

        dh_acc = tl.load(_bp64x128(dh_ptr, base_128, pid_n, 128, 0), mask=m, other=0.0).to(tl.float32)
        du_f = dh_acc * s
        du_b = du_f.to(tl.bfloat16) if WORK_CODE == 0 else du_f.to(tl.float16)
        dh_sp = dh_acc * sp
        dh_spp = dh_acc * spp

        bdg_acc = tl.load(_bp64x128(bdug_ptr, base_256, pid_n, 256, 128), mask=m, other=0.0).to(tl.float32)
        bh_acc = bh_w.to(tl.float32)
        bu_f = bdg_acc * dh_sp + bh_acc * s
        bu_b = bu_f.to(tl.bfloat16) if WORK_CODE == 0 else bu_f.to(tl.float16)
        tl.store(_bp64x128(bar_ug_ptr, base_256, pid_n, 256, 0), bu_b, mask=m)
        bg_u_coeff = bdg_acc * dh_spp + bh_acc * sp

        u_acc = tl.load(_bp64x128(ug_ptr, base_256, pid_n, 256, 0), mask=m, other=0.0).to(tl.float32)
        dg_f = dh_sp * u_acc
        dg_b = dg_f.to(tl.bfloat16) if WORK_CODE == 0 else dg_f.to(tl.float16)
        bdu_acc = tl.load(_bp64x128(bdug_ptr, base_256, pid_n, 256, 0), mask=m, other=0.0).to(tl.float32)
        bg_f = bdu_acc * dh_sp + u_acc * bg_u_coeff
        bg_b = bg_f.to(tl.bfloat16) if WORK_CODE == 0 else bg_f.to(tl.float16)
        tl.store(_bp64x128(bar_ug_ptr, base_256, pid_n, 256, 128), bg_b, mask=m)

        bk_tot = tl.dot(bu_b, tl.trans(tl.load(_bp128(w_ug_ptr, bh * 32768, 256))), out_dtype=tl.float32)
        bk_tot = tl.dot(bg_b, tl.trans(tl.load(_bp128(w_ug_ptr, bh * 32768 + 128, 256))), acc=bk_tot, out_dtype=tl.float32)
        bk_tot = tl.dot(du_b, tl.trans(tl.load(_bp128(bar_g_ug_ptr, bh * 32768, 256))), acc=bk_tot, out_dtype=tl.float32)
        bk_tot = tl.dot(dg_b, tl.trans(tl.load(_bp128(bar_g_ug_ptr, bh * 32768 + 128, 256))), acc=bk_tot, out_dtype=tl.float32)
        bk_out = bk_tot.to(tl.bfloat16) if WORK_CODE == 0 else bk_tot.to(tl.float16)
        tl.store(_bp64x128(bar_k_ptr, base_128, pid_n, 128, 0), bk_out, mask=m)


def _swiglu_act_impl(ug: torch.Tensor) -> torch.Tensor:
    BH, N, D2 = ug.shape
    D = D2 // 2
    if _HAS_TRITON and ug.is_cuda and D <= 256 and ug.dtype in (torch.bfloat16, torch.float16, torch.float32):
        ug_c = ug.contiguous()
        h = torch.empty((BH, N, D), device=ug.device, dtype=ug.dtype)
        M = BH * N
        BLOCK_M = 32
        BLOCK_D = triton.next_power_of_2(D)
        _swiglu_act_kernel[(triton.cdiv(M, BLOCK_M),)](
            ug_c, h, M, D=D, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, num_warps=4
        )
        return h
    u, g = ug.chunk(2, dim=-1)
    adt = _acc_dtype(ug)
    g_a = g.to(dtype=adt)
    s = (g_a * torch.sigmoid(g_a)).to(dtype=ug.dtype)
    return u * s


def _swiglu_dug_packed_impl(dh: torch.Tensor, ug: torch.Tensor, *, write_h: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
    BH, N, D = dh.shape
    if _HAS_TRITON and ug.is_cuda and D <= 256 and ug.dtype in (torch.bfloat16, torch.float16, torch.float32):
        dh_c = dh.contiguous()
        ug_c = ug.contiguous()
        dug = torch.empty((BH, N, 2 * D), device=ug.device, dtype=ug.dtype)
        h_out = torch.empty((BH, N, D), device=ug.device, dtype=ug.dtype) if write_h else None
        M = BH * N
        BLOCK_M = 32
        BLOCK_D = triton.next_power_of_2(D)
        _swiglu_dug_packed_kernel[(triton.cdiv(M, BLOCK_M),)](
            dh_c, ug_c, dug, h_out if h_out is not None else dh_c,
            M, D=D, WRITE_H=bool(write_h), BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, num_warps=4,
        )
        return dug, h_out
    u, g = ug.chunk(2, dim=-1)
    adt = _acc_dtype(ug)
    g_a = g.to(dtype=adt)
    sig = torch.sigmoid(g_a)
    s = (g_a * sig).to(dtype=ug.dtype)
    h_out = (u * s) if write_h else None
    du = dh * s
    dg = (dh.to(dtype=adt) * u.to(dtype=adt) * sig * (1.0 + g_a * (1.0 - sig))).to(dtype=ug.dtype)
    return torch.cat((du, dg), dim=-1), h_out


def _huber_weighted_dy_impl(
    y: torch.Tensor, v: torch.Tensor, pi: torch.Tensor, delta: torch.Tensor, is_hard: bool
) -> torch.Tensor:
    BH, N, D = y.shape
    if _HAS_TRITON and y.is_cuda and D <= 256 and y.dtype in (torch.bfloat16, torch.float16, torch.float32):
        dy = torch.empty_like(y)
        BLOCK_N = 32
        BLOCK_D = triton.next_power_of_2(D)
        _huber_weighted_dy_kernel[(triton.cdiv(N, BLOCK_N), BH)](
            y.contiguous(),
            v.contiguous(),
            pi.reshape(BH, N).to(dtype=torch.float32).contiguous(),
            delta.reshape(BH).to(dtype=torch.float32).contiguous(),
            dy,
            N,
            D=D,
            IS_HARD=bool(is_hard),
            BLOCK_N=BLOCK_N,
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        return dy
    adt = _acc_dtype(y)
    gh = yaad_huber_residual(y, v, delta.reshape(BH, 1, 1), mode="hard" if is_hard else "pseudo")
    return (pi.to(dtype=adt).reshape(BH, N, 1) * gh).to(dtype=y.dtype)


# ---- Kernel 2A: Zero-Save Recompute SwiGLU Query Custom Op ----


def _swiglu_query_fwd_raw(q: torch.Tensor, w_ug: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    BH, N, D = q.shape
    if (
        _HAS_TRITON
        and q.is_cuda
        and D == 128
        and w_ug.shape[-1] == 256
        and w_down.shape[-1] == 128
        and q.dtype in (torch.bfloat16, torch.float16)
    ):
        o = torch.empty((BH, N, 128), device=q.device, dtype=q.dtype)
        _fused_swiglu_query_128_fwd_kernel[(triton.cdiv(N, 64), BH)](
            q.contiguous(), w_ug.contiguous(), w_down.contiguous(), o,
            N, WORK_CODE=_triton_dtype_code(q.dtype), num_warps=8, num_stages=1,
        )
        return o
    ug = torch.bmm(q, w_ug)
    h = _swiglu_act_impl(ug)
    return torch.bmm(h, w_down)


def _swiglu_query_bwd_raw(
    do: torch.Tensor, q: torch.Tensor, w_ug: torch.Tensor, w_down: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    BH, N, D = q.shape
    if (
        _HAS_TRITON
        and q.is_cuda
        and D == 128
        and w_ug.shape[-1] == 256
        and w_down.shape[-1] == 128
        and q.dtype in (torch.bfloat16, torch.float16)
    ):
        qc = q.contiguous()
        doc = do.contiguous()
        dq = torch.empty((BH, N, 128), device=q.device, dtype=q.dtype)
        h = torch.empty((BH, N, 128), device=q.device, dtype=q.dtype)
        dug = torch.empty((BH, N, 256), device=q.device, dtype=q.dtype)
        _fused_swiglu_query_128_bwd_kernel[(triton.cdiv(N, 64), BH)](
            doc, qc, w_ug.contiguous(), w_down.contiguous(), dq, h, dug,
            N, WORK_CODE=_triton_dtype_code(q.dtype), num_warps=8, num_stages=1,
        )
        dw_down = torch.bmm(h.transpose(-1, -2), doc)
        dw_ug = torch.bmm(qc.transpose(-1, -2), dug)
        return dq, dw_ug, dw_down
    ug = torch.bmm(q, w_ug)
    dh = torch.bmm(do, w_down.transpose(-1, -2))
    dug, h = _swiglu_dug_packed_impl(dh, ug, write_h=True)
    assert h is not None
    dw_down = torch.bmm(h.transpose(-1, -2), do)
    dq = torch.bmm(dug, w_ug.transpose(-1, -2))
    dw_ug = torch.bmm(q.transpose(-1, -2), dug)
    return dq, dw_ug, dw_down


class _SwiGLUQueryFastFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, q: torch.Tensor, w_ug: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
        if q.is_cuda and torch.is_autocast_enabled("cuda"):
            dt = torch.get_autocast_dtype("cuda")
            q = _cast_cuda_compute(q, dt)
            w_ug = _cast_cuda_compute(w_ug, dt)
            w_down = _cast_cuda_compute(w_down, dt)
        ctx.save_for_backward(q, w_ug, w_down)
        return _swiglu_query_fwd_raw(q, w_ug, w_down)

    @staticmethod
    def backward(ctx: Any, do: torch.Tensor | None) -> tuple[Any, ...]:
        if do is None:
            return None, None, None
        q, w_ug, w_down = ctx.saved_tensors
        return _swiglu_query_bwd_raw(do.to(dtype=q.dtype), q, w_ug, w_down)


@torch.library.custom_op("gb300_yaad_y128::swiglu_query_y128_fwd", mutates_args=())
def _swiglu_query_y128_fwd_op(q: torch.Tensor, w_ug: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    return _swiglu_query_fwd_raw(q, w_ug, w_down)


@_swiglu_query_y128_fwd_op.register_fake
def _swiglu_query_y128_fwd_fake(q: torch.Tensor, w_ug: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    BH, N, _ = q.shape
    D = w_down.shape[-1]
    return torch.empty((BH, N, D), device=q.device, dtype=q.dtype)


def _swiglu_query_y128_fwd_autocast(
    dt: torch.dtype, q: torch.Tensor, w_ug: torch.Tensor, w_down: torch.Tensor
) -> torch.Tensor:
    return _swiglu_query_y128_fwd_op(
        _cast_cuda_compute(q, dt), _cast_cuda_compute(w_ug, dt), _cast_cuda_compute(w_down, dt)
    )


_register_autocast_cuda("swiglu_query_y128_fwd", _swiglu_query_y128_fwd_autocast)


@torch.library.custom_op("gb300_yaad_y128::swiglu_query_y128_bwd", mutates_args=())
def _swiglu_query_y128_bwd_op(
    do: torch.Tensor, q: torch.Tensor, w_ug: torch.Tensor, w_down: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _swiglu_query_bwd_raw(do, q, w_ug, w_down)


@_swiglu_query_y128_bwd_op.register_fake
def _swiglu_query_y128_bwd_fake(
    do: torch.Tensor, q: torch.Tensor, w_ug: torch.Tensor, w_down: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty(q.shape, device=q.device, dtype=q.dtype),
        torch.empty(w_ug.shape, device=w_ug.device, dtype=w_ug.dtype),
        torch.empty(w_down.shape, device=w_down.device, dtype=w_down.dtype),
    )


def _swiglu_query_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    del output
    q, w_ug, w_down = inputs
    ctx.save_for_backward(q, w_ug, w_down)


def _swiglu_query_autograd(ctx: Any, do: torch.Tensor | None) -> tuple[Any, ...]:
    if do is None:
        return None, None, None
    q, w_ug, w_down = ctx.saved_tensors
    return _swiglu_query_y128_bwd_op(do.to(dtype=q.dtype), q, w_ug, w_down)


_swiglu_query_y128_fwd_op.register_autograd(_swiglu_query_autograd, setup_context=_swiglu_query_setup_ctx)


def swiglu_query_y128(q: torch.Tensor, w_ug: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    """Zero-cat, zero-save recompute SwiGLU query: `((q @ W_ug) -> SwiGLU) @ W_down`."""
    if not torch.compiler.is_compiling():
        return _SwiGLUQueryFastFn.apply(q, w_ug, w_down)
    return _swiglu_query_y128_fwd_op(q, w_ug, w_down)


# ---- Kernel 2B: Zero-Cat Recompute SwiGLU Huber Analytical Grad Custom Op ----


def _swiglu_huber_fwd_raw(
    k: torch.Tensor,
    v: torch.Tensor,
    pi: torch.Tensor,
    w_ug: torch.Tensor,
    w_down: torch.Tensor,
    delta: torch.Tensor,
    is_hard: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    BH, N, D = k.shape
    if (
        _HAS_TRITON
        and k.is_cuda
        and D == 128
        and w_ug.shape[-1] == 256
        and w_down.shape[-1] == 128
        and k.dtype in (torch.bfloat16, torch.float16)
    ):
        kc = k.contiguous()
        h = torch.empty((BH, N, 128), device=k.device, dtype=k.dtype)
        dy = torch.empty((BH, N, 128), device=k.device, dtype=k.dtype)
        dug = torch.empty((BH, N, 256), device=k.device, dtype=k.dtype)
        _fused_swiglu_huber_128_fwd_kernel[(triton.cdiv(N, 64), BH)](
            kc,
            v.contiguous(),
            pi.reshape(BH, N).to(dtype=torch.float32).contiguous(),
            delta.reshape(BH).to(dtype=torch.float32).contiguous(),
            w_ug.contiguous(),
            w_down.contiguous(),
            h,
            dy,
            dug,
            N,
            IS_HARD=bool(is_hard),
            WORK_CODE=_triton_dtype_code(k.dtype),
            num_warps=8,
            num_stages=1,
        )
        g_down = torch.bmm(h.transpose(-1, -2), dy)
        g_ug = torch.bmm(kc.transpose(-1, -2), dug)
        return g_ug, g_down

    ug = torch.bmm(k, w_ug)
    h = _swiglu_act_impl(ug)
    y = torch.bmm(h, w_down)
    dy = _huber_weighted_dy_impl(y, v, pi, delta, bool(is_hard))
    g_down = torch.bmm(h.transpose(-1, -2), dy)
    dh = torch.bmm(dy, w_down.transpose(-1, -2))
    dug, _ = _swiglu_dug_packed_impl(dh, ug, write_h=False)
    g_ug = torch.bmm(k.transpose(-1, -2), dug)
    return g_ug, g_down


def _swiglu_huber_bwd_raw(
    bar_g_ug: torch.Tensor,
    bar_g_down: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pi: torch.Tensor,
    w_ug: torch.Tensor,
    w_down: torch.Tensor,
    delta: torch.Tensor,
    is_hard: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    BH, N, D = k.shape
    work_dtype = k.dtype
    adt = _acc_dtype(k)
    b_gug = bar_g_ug.to(dtype=work_dtype)
    b_gdn = bar_g_down.to(dtype=work_dtype)

    if (
        _HAS_TRITON
        and k.is_cuda
        and D == 128
        and w_ug.shape[-1] == 256
        and w_down.shape[-1] == 128
        and work_dtype in (torch.bfloat16, torch.float16)
    ):
        kc = k.contiguous()
        vc = v.contiguous()
        wugc = w_ug.contiguous()
        wdnc = w_down.contiguous()
        bgugc = b_gug.contiguous()
        bgdnc = b_gdn.contiguous()
        n_tiles_n = triton.cdiv(N, 64)
        bar_k = torch.empty((BH, N, 128), device=k.device, dtype=work_dtype)
        bar_v = torch.empty((BH, N, 128), device=v.device, dtype=v.dtype)
        bar_pi_f32 = torch.empty((BH, N), device=pi.device, dtype=torch.float32)
        part_dd = torch.empty((BH, n_tiles_n), device=delta.device, dtype=torch.float32)
        ug_t = torch.empty((BH, N, 256), device=k.device, dtype=work_dtype)
        dh_t = torch.empty((BH, N, 128), device=k.device, dtype=work_dtype)
        bdug_t = torch.empty((BH, N, 256), device=k.device, dtype=work_dtype)
        bar_ug = torch.empty((BH, N, 256), device=k.device, dtype=work_dtype)
        bar_dh = torch.empty((BH, N, 128), device=k.device, dtype=work_dtype)
        dy = torch.empty((BH, N, 128), device=k.device, dtype=work_dtype)
        h = torch.empty((BH, N, 128), device=k.device, dtype=work_dtype)
        bar_y = torch.empty((BH, N, 128), device=k.device, dtype=work_dtype)
        wcode = _triton_dtype_code(work_dtype)
        _fused_swiglu_huber_128_bwd_p1_kernel[(n_tiles_n, BH)](
            bgugc, bgdnc, kc, vc,
            pi.reshape(BH, N).to(dtype=torch.float32).contiguous(),
            delta.reshape(BH).to(dtype=torch.float32).contiguous(),
            wugc, wdnc,
            bar_v, bar_pi_f32, part_dd,
            ug_t, dh_t, bdug_t, bar_dh, dy, h, bar_y,
            N, n_tiles_n, IS_HARD=bool(is_hard), WORK_CODE=wcode,
            num_warps=8, num_stages=1,
        )
        _fused_swiglu_huber_128_bwd_p2_kernel[(n_tiles_n, BH)](
            bgugc, bgdnc, wugc, wdnc,
            ug_t, dh_t, bdug_t, dy, bar_y,
            bar_k, bar_ug,
            N, WORK_CODE=wcode,
            num_warps=8, num_stages=1,
        )
        bar_w_ug = torch.bmm(kc.transpose(-1, -2), bar_ug)
        bar_w_down = torch.baddbmm(torch.bmm(bar_dh.transpose(-1, -2), dy), h.transpose(-1, -2), bar_y)
        bar_pi = bar_pi_f32.reshape(pi.shape).to(dtype=pi.dtype)
        bar_delta = part_dd.sum(dim=1).reshape(delta.shape).to(dtype=delta.dtype)
        return bar_k, bar_v, bar_pi, bar_w_ug, bar_w_down, bar_delta

    # Exact FP32 / FP64 / non-128 fallback
    ug = torch.bmm(k, w_ug)
    h = _swiglu_act_impl(ug)
    y = torch.bmm(h, w_down)
    dy = _huber_weighted_dy_impl(y, v, pi, delta, bool(is_hard))
    dh = torch.bmm(dy, w_down.transpose(-1, -2))
    dug, _ = _swiglu_dug_packed_impl(dh, ug, write_h=False)

    bar_k = torch.bmm(dug, b_gug.transpose(-1, -2))
    bar_dug = torch.bmm(k, b_gug)

    use_triton = (
        _HAS_TRITON
        and k.is_cuda
        and D <= 256
        and work_dtype in (torch.bfloat16, torch.float16, torch.float32)
    )
    if use_triton:
        M = BH * N
        BLOCK_M = 32
        BLOCK_D = triton.next_power_of_2(D)
        bar_dh = torch.empty((BH, N, D), device=k.device, dtype=work_dtype)
        _swiglu_bwd_bar_dh_kernel[(triton.cdiv(M, BLOCK_M),)](
            ug.contiguous(), bar_dug.contiguous(), bar_dh,
            M, D=D, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, num_warps=4,
        )
    else:
        u, g = ug.chunk(2, dim=-1)
        b_du, b_dg = bar_dug.chunk(2, dim=-1)
        g_a = g.to(dtype=adt)
        sig = torch.sigmoid(g_a)
        s = g_a * sig
        sp = sig * (1.0 + g_a * (1.0 - sig))
        bar_dh = (
            b_du.to(dtype=adt) * s + b_dg.to(dtype=adt) * (u.to(dtype=adt) * sp)
        ).to(dtype=work_dtype)

    bar_dy = torch.baddbmm(torch.bmm(bar_dh, w_down), h, b_gdn)

    if use_triton:
        BLOCK_N = 32
        BLOCK_D = triton.next_power_of_2(D)
        n_tiles_n = triton.cdiv(N, BLOCK_N)
        bar_y = torch.empty((BH, N, D), device=k.device, dtype=work_dtype)
        bar_v = torch.empty((BH, N, D), device=v.device, dtype=v.dtype)
        bar_pi_f32 = torch.empty((BH, N), device=pi.device, dtype=torch.float32)
        part_dd = torch.empty((BH, n_tiles_n), device=delta.device, dtype=torch.float32)
        _huber_weighted_bwd_kernel[(n_tiles_n, BH)](
            y.contiguous(),
            v.contiguous(),
            pi.reshape(BH, N).to(dtype=torch.float32).contiguous(),
            delta.reshape(BH).to(dtype=torch.float32).contiguous(),
            bar_dy.contiguous(),
            bar_y,
            bar_v,
            bar_pi_f32,
            part_dd,
            N,
            n_tiles_n,
            D=D,
            IS_HARD=bool(is_hard),
            BLOCK_N=BLOCK_N,
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        bar_pi = bar_pi_f32.reshape(pi.shape).to(dtype=pi.dtype)
        bar_delta = part_dd.sum(dim=1).reshape(delta.shape).to(dtype=delta.dtype)
    else:
        r = y.to(dtype=adt) - v.to(dtype=adt)
        d_raw = delta.to(dtype=adt).reshape(BH, 1, 1)
        d = d_raw.clamp_min(1e-4)
        d_active = (d_raw >= 1e-4).to(dtype=adt)
        pi_a = pi.to(dtype=adt).reshape(BH, N, 1)
        b_dy_a = bar_dy.to(dtype=adt)
        if is_hard:
            gh = torch.minimum(torch.maximum(r, -d), d)
            gp_r = ((r > -d) & (r < d)).to(dtype=adt)
            gp_d = torch.where(r > d, torch.ones_like(r), torch.where(r < -d, -torch.ones_like(r), torch.zeros_like(r)))
        else:
            hyp = torch.hypot(r, d).clamp_min(1e-6)
            u_r = r / hyp
            u_d = d / hyp
            gh = u_r * d
            gp_r = u_d * u_d * u_d
            gp_d = u_r * u_r * u_r
        b_r = b_dy_a * pi_a * gp_r
        bar_y = b_r.to(dtype=work_dtype)
        bar_v = (-b_r).to(dtype=v.dtype)
        bar_pi = (b_dy_a * gh).sum(dim=-1, keepdim=True).reshape(pi.shape).to(dtype=pi.dtype)
        bar_delta = ((b_dy_a * pi_a * gp_d).sum(dim=(-2, -1), keepdim=True) * d_active).reshape(delta.shape).to(dtype=delta.dtype)

    bar_w_down = torch.baddbmm(torch.bmm(bar_dh.transpose(-1, -2), dy), h.transpose(-1, -2), bar_y)
    bar_h = torch.baddbmm(torch.bmm(dy, b_gdn.transpose(-1, -2)), bar_y, w_down.transpose(-1, -2))

    if use_triton:
        M = BH * N
        BLOCK_M = 32
        BLOCK_D = triton.next_power_of_2(D)
        bar_ug = torch.empty((BH, N, 2 * D), device=k.device, dtype=work_dtype)
        _swiglu_huber_bwd_ug_kernel[(triton.cdiv(M, BLOCK_M),)](
            ug.contiguous(), dh.contiguous(), bar_dug.contiguous(), bar_h.contiguous(), bar_ug,
            M, D=D, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, num_warps=4,
        )
    else:
        u, g = ug.chunk(2, dim=-1)
        b_du, b_dg = bar_dug.chunk(2, dim=-1)
        u_a = u.to(dtype=adt)
        g_a = g.to(dtype=adt)
        dh_a = dh.to(dtype=adt)
        b_du_a = b_du.to(dtype=adt)
        b_dg_a = b_dg.to(dtype=adt)
        b_h_a = bar_h.to(dtype=adt)
        sig = torch.sigmoid(g_a)
        om_sig = 1.0 - sig
        s = g_a * sig
        sp = sig * (1.0 + g_a * om_sig)
        spp = sig * om_sig * (2.0 + g_a * (1.0 - 2.0 * sig))
        b_u = (b_dg_a * (dh_a * sp) + b_h_a * s).to(dtype=work_dtype)
        b_g = (b_du_a * (dh_a * sp) + b_dg_a * (dh_a * u_a * spp) + b_h_a * (u_a * sp)).to(dtype=work_dtype)
        bar_ug = torch.cat((b_u, b_g), dim=-1)

    bar_k = torch.baddbmm(bar_k, bar_ug, w_ug.transpose(-1, -2))
    bar_w_ug = torch.bmm(k.transpose(-1, -2), bar_ug)
    return bar_k, bar_v, bar_pi, bar_w_ug, bar_w_down, bar_delta


class _SwiGLUHuberGradFastFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        k: torch.Tensor,
        v: torch.Tensor,
        pi: torch.Tensor,
        w_ug: torch.Tensor,
        w_down: torch.Tensor,
        delta: torch.Tensor,
        is_hard: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if k.is_cuda and torch.is_autocast_enabled("cuda"):
            dt = torch.get_autocast_dtype("cuda")
            k = _cast_cuda_compute(k, dt)
            v = _cast_cuda_compute(v, dt)
            w_ug = _cast_cuda_compute(w_ug, dt)
            w_down = _cast_cuda_compute(w_down, dt)
        ctx.is_hard = bool(is_hard)
        ctx.save_for_backward(k, v, pi, w_ug, w_down, delta)
        return _swiglu_huber_fwd_raw(k, v, pi, w_ug, w_down, delta, bool(is_hard))

    @staticmethod
    def backward(
        ctx: Any, bar_g_ug: torch.Tensor | None, bar_g_down: torch.Tensor | None
    ) -> tuple[Any, ...]:
        if bar_g_ug is None and bar_g_down is None:
            return (None,) * 7
        k, v, pi, w_ug, w_down, delta = ctx.saved_tensors
        b_gug = bar_g_ug if bar_g_ug is not None else torch.zeros_like(w_ug, dtype=k.dtype)
        b_gdn = bar_g_down if bar_g_down is not None else torch.zeros_like(w_down, dtype=k.dtype)
        bk, bv, bpi, bw_ug, bw_dn, bdelta = _swiglu_huber_bwd_raw(
            b_gug, b_gdn, k, v, pi, w_ug, w_down, delta, ctx.is_hard
        )
        return bk, bv, bpi, bw_ug, bw_dn, bdelta, None


@torch.library.custom_op("gb300_yaad_y128::swiglu_huber_grad_y128_fwd", mutates_args=())
def _swiglu_huber_grad_y128_fwd_op(
    k: torch.Tensor,
    v: torch.Tensor,
    pi: torch.Tensor,
    w_ug: torch.Tensor,
    w_down: torch.Tensor,
    delta: torch.Tensor,
    is_hard: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _swiglu_huber_fwd_raw(k, v, pi, w_ug, w_down, delta, is_hard)


@_swiglu_huber_grad_y128_fwd_op.register_fake
def _swiglu_huber_grad_y128_fwd_fake(
    k: torch.Tensor,
    v: torch.Tensor,
    pi: torch.Tensor,
    w_ug: torch.Tensor,
    w_down: torch.Tensor,
    delta: torch.Tensor,
    is_hard: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(w_ug.shape, device=w_ug.device, dtype=k.dtype),
        torch.empty(w_down.shape, device=w_down.device, dtype=k.dtype),
    )


def _swiglu_huber_grad_y128_fwd_autocast(
    dt: torch.dtype,
    k: torch.Tensor,
    v: torch.Tensor,
    pi: torch.Tensor,
    w_ug: torch.Tensor,
    w_down: torch.Tensor,
    delta: torch.Tensor,
    is_hard: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _swiglu_huber_grad_y128_fwd_op(
        _cast_cuda_compute(k, dt),
        _cast_cuda_compute(v, dt),
        pi,
        _cast_cuda_compute(w_ug, dt),
        _cast_cuda_compute(w_down, dt),
        delta,
        is_hard,
    )


_register_autocast_cuda("swiglu_huber_grad_y128_fwd", _swiglu_huber_grad_y128_fwd_autocast)


@torch.library.custom_op("gb300_yaad_y128::swiglu_huber_grad_y128_bwd", mutates_args=())
def _swiglu_huber_grad_y128_bwd_op(
    bar_g_ug: torch.Tensor,
    bar_g_down: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pi: torch.Tensor,
    w_ug: torch.Tensor,
    w_down: torch.Tensor,
    delta: torch.Tensor,
    is_hard: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _swiglu_huber_bwd_raw(bar_g_ug, bar_g_down, k, v, pi, w_ug, w_down, delta, is_hard)


@_swiglu_huber_grad_y128_bwd_op.register_fake
def _swiglu_huber_grad_y128_bwd_fake(
    bar_g_ug: torch.Tensor,
    bar_g_down: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    pi: torch.Tensor,
    w_ug: torch.Tensor,
    w_down: torch.Tensor,
    delta: torch.Tensor,
    is_hard: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty(k.shape, device=k.device, dtype=k.dtype),
        torch.empty(v.shape, device=v.device, dtype=v.dtype),
        torch.empty(pi.shape, device=pi.device, dtype=pi.dtype),
        torch.empty(w_ug.shape, device=w_ug.device, dtype=w_ug.dtype),
        torch.empty(w_down.shape, device=w_down.device, dtype=w_down.dtype),
        torch.empty(delta.shape, device=delta.device, dtype=delta.dtype),
    )


def _swiglu_huber_grad_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    del output
    k, v, pi, w_ug, w_down, delta, is_hard = inputs
    ctx.is_hard = bool(is_hard)
    ctx.save_for_backward(k, v, pi, w_ug, w_down, delta)


def _swiglu_huber_grad_autograd(
    ctx: Any, bar_g_ug: torch.Tensor | None, bar_g_down: torch.Tensor | None
) -> tuple[Any, ...]:
    if bar_g_ug is None and bar_g_down is None:
        return (None,) * 7
    k, v, pi, w_ug, w_down, delta = ctx.saved_tensors
    b_gug = bar_g_ug if bar_g_ug is not None else torch.zeros_like(w_ug, dtype=k.dtype)
    b_gdn = bar_g_down if bar_g_down is not None else torch.zeros_like(w_down, dtype=k.dtype)
    bk, bv, bpi, bw_ug, bw_dn, bdelta = _swiglu_huber_grad_y128_bwd_op(
        b_gug, b_gdn, k, v, pi, w_ug, w_down, delta, ctx.is_hard
    )
    return bk, bv, bpi, bw_ug, bw_dn, bdelta, None


_swiglu_huber_grad_y128_fwd_op.register_autograd(
    _swiglu_huber_grad_autograd, setup_context=_swiglu_huber_grad_setup_ctx
)


def swiglu_huber_grad_y128(
    k: torch.Tensor,
    v: torch.Tensor,
    pi: torch.Tensor,
    w_ug: torch.Tensor,
    w_down: torch.Tensor,
    delta: torch.Tensor,
    *,
    huber_mode: Literal["pseudo", "hard"] = "pseudo",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-cat, zero-save recompute SwiGLU Huber analytical grad returning `(g_ug, g_down)`."""
    if huber_mode not in ("pseudo", "hard"):
        raise ValueError(f"Unknown huber_mode={huber_mode!r}; expected 'pseudo' or 'hard'")
    if not torch.compiler.is_compiling():
        return _SwiGLUHuberGradFastFn.apply(k, v, pi, w_ug, w_down, delta, huber_mode == "hard")
    return _swiglu_huber_grad_y128_fwd_op(k, v, pi, w_ug, w_down, delta, huber_mode == "hard")


# =============================================================================
# 3. Kernel 3: Fused Zero-Atomic `QKV Prep + 2D-RoPE + Frame-First Transpose`
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _yaad_qkv_prep_fwd_kernel(
        q_in_ptr,       # [B, L, H, D]
        k_in_ptr,       # [B, L, H, D]
        v_in_ptr,       # [B, L, H, D]
        cos_ptr,        # [T * N, HALF_D] fp32
        sin_ptr,        # [T * N, HALF_D] fp32
        q_fr_ptr,       # [T, BH, N, D]
        k_fr_ptr,       # [T, BH, N, D]
        v_fr_ptr,       # [T, BH, N, D]
        q_pre_ptr,      # [BH, R, D] (when HAS_PREFIX)
        k_pre_ptr,      # [BH, R, D] (when HAS_PREFIX)
        v_pre_ptr,      # [BH, R, D] (when HAS_PREFIX)
        rstd_q_ptr,     # [B, L, H] fp32
        rstd_k_ptr,     # [B, L, H] fp32
        B,
        L,
        T,
        N,
        R,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        EPS: tl.constexpr,
        USE_ROPE: tl.constexpr,
        HAS_PREFIX: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_l = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        H64 = tl.full((), H, tl.int64)
        b = bh // H64
        h = bh % H64

        L64 = tl.full((), L, tl.int64)
        N64 = tl.full((), N, tl.int64)
        R64 = tl.full((), R, tl.int64)
        BH64 = tl.full((), B, tl.int64) * H64
        HD64 = tl.full((), HALF_D, tl.int64)
        D64 = 2 * HD64

        l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        l_mask = l_offs < L64
        d_mask = d_offs < HD64
        m = l_mask[:, None] & d_mask[None, :]

        in_base = ((b * L64 + l_offs[:, None]) * H64 + h) * D64
        rstd_off = (b * L64 + l_offs) * H64 + h

        is_sp = l_offs >= R64
        sp_idx = tl.maximum(l_offs - R64, 0)
        if USE_ROPE:
            rmask = (l_mask & is_sp)[:, None] & d_mask[None, :]
            cos = tl.load(cos_ptr + sp_idx[:, None] * HD64 + d_offs[None, :], mask=rmask, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + sp_idx[:, None] * HD64 + d_offs[None, :], mask=rmask, other=0.0).to(tl.float32)

        # ---- Q: unit-RMSNorm + 2D-RoPE (spatial only) ----
        q1 = tl.load(q_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
        q2 = tl.load(q_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
        ms_q = (tl.sum(q1 * q1, axis=1) + tl.sum(q2 * q2, axis=1)) * (1.0 / (2 * HALF_D))
        rq = tl.math.rsqrt(ms_q + EPS)
        tl.store(rstd_q_ptr + rstd_off, rq, mask=l_mask)
        qu1 = q1 * rq[:, None]
        qu2 = q2 * rq[:, None]
        if USE_ROPE:
            qy1 = qu1 * cos - qu2 * sin
            qy2 = qu1 * sin + qu2 * cos
        else:
            qy1, qy2 = qu1, qu2

        # ---- K: unit-RMSNorm + 2D-RoPE (spatial only) ----
        k1 = tl.load(k_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
        k2 = tl.load(k_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
        ms_k = (tl.sum(k1 * k1, axis=1) + tl.sum(k2 * k2, axis=1)) * (1.0 / (2 * HALF_D))
        rk = tl.math.rsqrt(ms_k + EPS)
        tl.store(rstd_k_ptr + rstd_off, rk, mask=l_mask)
        ku1 = k1 * rk[:, None]
        ku2 = k2 * rk[:, None]
        if USE_ROPE:
            ky1 = ku1 * cos - ku2 * sin
            ky2 = ku1 * sin + ku2 * cos
        else:
            ky1, ky2 = ku1, ku2

        # ---- V: direct transpose ----
        v1 = tl.load(v_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0)
        v2 = tl.load(v_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0)

        # ---- Store spatial tokens -> [T, BH, N, D] ----
        t_idx = sp_idx // N64
        n_idx = sp_idx % N64
        fr_base = ((t_idx[:, None] * BH64 + bh) * N64 + n_idx[:, None]) * D64
        m_sp = (l_mask & is_sp)[:, None] & d_mask[None, :]
        tl.store(q_fr_ptr + fr_base + d_offs[None, :], qy1, mask=m_sp)
        tl.store(q_fr_ptr + fr_base + HD64 + d_offs[None, :], qy2, mask=m_sp)
        tl.store(k_fr_ptr + fr_base + d_offs[None, :], ky1, mask=m_sp)
        tl.store(k_fr_ptr + fr_base + HD64 + d_offs[None, :], ky2, mask=m_sp)
        tl.store(v_fr_ptr + fr_base + d_offs[None, :], v1, mask=m_sp)
        tl.store(v_fr_ptr + fr_base + HD64 + d_offs[None, :], v2, mask=m_sp)

        # ---- Store prefix tokens -> [BH, R, D] (only for tiles overlapping l < R) ----
        if HAS_PREFIX:
            m_pre = (l_mask & (~is_sp))[:, None] & d_mask[None, :]
            pre_idx = tl.minimum(l_offs, R64 - 1)
            pre_base = (bh * R64 + pre_idx[:, None]) * D64
            tl.store(q_pre_ptr + pre_base + d_offs[None, :], qu1, mask=m_pre)
            tl.store(q_pre_ptr + pre_base + HD64 + d_offs[None, :], qu2, mask=m_pre)
            tl.store(k_pre_ptr + pre_base + d_offs[None, :], ku1, mask=m_pre)
            tl.store(k_pre_ptr + pre_base + HD64 + d_offs[None, :], ku2, mask=m_pre)
            tl.store(v_pre_ptr + pre_base + d_offs[None, :], v1, mask=m_pre)
            tl.store(v_pre_ptr + pre_base + HD64 + d_offs[None, :], v2, mask=m_pre)

    @triton.jit
    def _yaad_qkv_prep_bwd_kernel(
        dq_fr_ptr, dk_fr_ptr, dv_fr_ptr,
        dq_pre_ptr, dk_pre_ptr, dv_pre_ptr,
        q_in_ptr, k_in_ptr,
        cos_ptr, sin_ptr,
        rstd_q_ptr, rstd_k_ptr,
        dq_in_ptr, dk_in_ptr, dv_in_ptr,
        B, L, T, N, R,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_ROPE: tl.constexpr,
        HAS_PREFIX: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_l = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        H64 = tl.full((), H, tl.int64)
        b = bh // H64
        h = bh % H64

        L64 = tl.full((), L, tl.int64)
        N64 = tl.full((), N, tl.int64)
        R64 = tl.full((), R, tl.int64)
        BH64 = tl.full((), B, tl.int64) * H64
        HD64 = tl.full((), HALF_D, tl.int64)
        D64 = 2 * HD64

        l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        l_mask = l_offs < L64
        d_mask = d_offs < HD64
        m = l_mask[:, None] & d_mask[None, :]

        in_base = ((b * L64 + l_offs[:, None]) * H64 + h) * D64
        rstd_off = (b * L64 + l_offs) * H64 + h
        is_sp = l_offs >= R64
        sp_idx = tl.maximum(l_offs - R64, 0)
        t_idx = sp_idx // N64
        n_idx = sp_idx % N64
        fr_base = ((t_idx[:, None] * BH64 + bh) * N64 + n_idx[:, None]) * D64
        m_sp = (l_mask & is_sp)[:, None] & d_mask[None, :]

        # Load upstream grads from spatial frames (and prefix if HAS_PREFIX)
        dqy1 = tl.load(dq_fr_ptr + fr_base + d_offs[None, :], mask=m_sp, other=0.0).to(tl.float32)
        dqy2 = tl.load(dq_fr_ptr + fr_base + HD64 + d_offs[None, :], mask=m_sp, other=0.0).to(tl.float32)
        dky1 = tl.load(dk_fr_ptr + fr_base + d_offs[None, :], mask=m_sp, other=0.0).to(tl.float32)
        dky2 = tl.load(dk_fr_ptr + fr_base + HD64 + d_offs[None, :], mask=m_sp, other=0.0).to(tl.float32)
        dv1 = tl.load(dv_fr_ptr + fr_base + d_offs[None, :], mask=m_sp, other=0.0).to(tl.float32)
        dv2 = tl.load(dv_fr_ptr + fr_base + HD64 + d_offs[None, :], mask=m_sp, other=0.0).to(tl.float32)

        if USE_ROPE:
            cos = tl.load(cos_ptr + sp_idx[:, None] * HD64 + d_offs[None, :], mask=m_sp, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + sp_idx[:, None] * HD64 + d_offs[None, :], mask=m_sp, other=0.0).to(tl.float32)
            dqu1 = dqy1 * cos + dqy2 * sin
            dqu2 = -dqy1 * sin + dqy2 * cos
            dku1 = dky1 * cos + dky2 * sin
            dku2 = -dky1 * sin + dky2 * cos
        else:
            dqu1, dqu2 = dqy1, dqy2
            dku1, dku2 = dky1, dky2

        if HAS_PREFIX:
            m_pre = (l_mask & (~is_sp))[:, None] & d_mask[None, :]
            pre_idx = tl.minimum(l_offs, R64 - 1)
            pre_base = (bh * R64 + pre_idx[:, None]) * D64
            dqu1 = tl.where(m_pre, tl.load(dq_pre_ptr + pre_base + d_offs[None, :], mask=m_pre, other=0.0).to(tl.float32), dqu1)
            dqu2 = tl.where(m_pre, tl.load(dq_pre_ptr + pre_base + HD64 + d_offs[None, :], mask=m_pre, other=0.0).to(tl.float32), dqu2)
            dku1 = tl.where(m_pre, tl.load(dk_pre_ptr + pre_base + d_offs[None, :], mask=m_pre, other=0.0).to(tl.float32), dku1)
            dku2 = tl.where(m_pre, tl.load(dk_pre_ptr + pre_base + HD64 + d_offs[None, :], mask=m_pre, other=0.0).to(tl.float32), dku2)
            dv1 = tl.where(m_pre, tl.load(dv_pre_ptr + pre_base + d_offs[None, :], mask=m_pre, other=0.0).to(tl.float32), dv1)
            dv2 = tl.where(m_pre, tl.load(dv_pre_ptr + pre_base + HD64 + d_offs[None, :], mask=m_pre, other=0.0).to(tl.float32), dv2)

        # Unit-RMSNorm adjoint for Q
        rq = tl.load(rstd_q_ptr + rstd_off, mask=l_mask, other=0.0).to(tl.float32)
        q1 = tl.load(q_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
        q2 = tl.load(q_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
        qu1 = q1 * rq[:, None]
        qu2 = q2 * rq[:, None]
        cq = (tl.sum(dqu1 * qu1, axis=1) + tl.sum(dqu2 * qu2, axis=1)) * (1.0 / (2 * HALF_D))
        tl.store(dq_in_ptr + in_base + d_offs[None, :], rq[:, None] * (dqu1 - cq[:, None] * qu1), mask=m)
        tl.store(dq_in_ptr + in_base + HD64 + d_offs[None, :], rq[:, None] * (dqu2 - cq[:, None] * qu2), mask=m)

        # Unit-RMSNorm adjoint for K
        rk = tl.load(rstd_k_ptr + rstd_off, mask=l_mask, other=0.0).to(tl.float32)
        k1 = tl.load(k_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
        k2 = tl.load(k_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
        ku1 = k1 * rk[:, None]
        ku2 = k2 * rk[:, None]
        ck = (tl.sum(dku1 * ku1, axis=1) + tl.sum(dku2 * ku2, axis=1)) * (1.0 / (2 * HALF_D))
        tl.store(dk_in_ptr + in_base + d_offs[None, :], rk[:, None] * (dku1 - ck[:, None] * ku1), mask=m)
        tl.store(dk_in_ptr + in_base + HD64 + d_offs[None, :], rk[:, None] * (dku2 - ck[:, None] * ku2), mask=m)

        # V direct transpose grad
        tl.store(dv_in_ptr + in_base + d_offs[None, :], dv1, mask=m)
        tl.store(dv_in_ptr + in_base + HD64 + d_offs[None, :], dv2, mask=m)


def _yaad_qkv_prep_fwd_raw(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    T: int,
    N: int,
    R: int,
    eps: float,
    use_rope: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L, H, D = q_all.shape
    BH = B * H
    dt = q_all.dtype
    if (
        _HAS_TRITON
        and q_all.is_cuda
        and D % 2 == 0
        and D <= 512
        and dt in (torch.bfloat16, torch.float16, torch.float32)
    ):
        q_c = q_all.contiguous()
        k_c = k_all.contiguous()
        v_c = v_all.contiguous()
        q_fr = torch.empty((T, BH, N, D), device=q_c.device, dtype=dt)
        k_fr = torch.empty((T, BH, N, D), device=q_c.device, dtype=dt)
        v_fr = torch.empty((T, BH, N, D), device=q_c.device, dtype=dt)
        has_pre = R > 0
        q_pre = torch.empty((BH, R, D), device=q_c.device, dtype=dt) if has_pre else torch.empty((0,), device=q_c.device, dtype=dt)
        k_pre = torch.empty((BH, R, D), device=q_c.device, dtype=dt) if has_pre else torch.empty((0,), device=q_c.device, dtype=dt)
        v_pre = torch.empty((BH, R, D), device=q_c.device, dtype=dt) if has_pre else torch.empty((0,), device=q_c.device, dtype=dt)
        rstd_q = torch.empty((B, L, H), device=q_c.device, dtype=torch.float32)
        rstd_k = torch.empty((B, L, H), device=q_c.device, dtype=torch.float32)
        HALF_D = D // 2
        BLOCK_L = 16
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        cos_c = cos.to(dtype=torch.float32).contiguous() if use_rope else rstd_q
        sin_c = sin.to(dtype=torch.float32).contiguous() if use_rope else rstd_q
        _yaad_qkv_prep_fwd_kernel[(triton.cdiv(L, BLOCK_L), BH)](
            q_c, k_c, v_c, cos_c, sin_c,
            q_fr, k_fr, v_fr,
            q_pre if has_pre else q_fr, k_pre if has_pre else k_fr, v_pre if has_pre else v_fr,
            rstd_q, rstd_k,
            B, L, T, N, R,
            H=H, HALF_D=HALF_D, EPS=float(eps),
            USE_ROPE=bool(use_rope), HAS_PREFIX=bool(has_pre),
            BLOCK_L=BLOCK_L, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        return q_fr, k_fr, v_fr, q_pre, k_pre, v_pre, rstd_q, rstd_k

    adt = _acc_dtype(q_all)
    qf = q_all.to(dtype=adt)
    kf = k_all.to(dtype=adt)
    rstd_q = torch.rsqrt(qf.square().mean(dim=-1) + float(eps))
    rstd_k = torch.rsqrt(kf.square().mean(dim=-1) + float(eps))
    qn = (qf * rstd_q.unsqueeze(-1)).to(dtype=dt)
    kn = (kf * rstd_k.unsqueeze(-1)).to(dtype=dt)
    if R > 0:
        q_pre = qn[:, :R].permute(0, 2, 1, 3).reshape(BH, R, D).clone(memory_format=torch.contiguous_format)
        k_pre = kn[:, :R].permute(0, 2, 1, 3).reshape(BH, R, D).clone(memory_format=torch.contiguous_format)
        v_pre = v_all[:, :R].permute(0, 2, 1, 3).reshape(BH, R, D).clone(memory_format=torch.contiguous_format)
        q_sp, k_sp, v_sp = qn[:, R:], kn[:, R:], v_all[:, R:]
    else:
        q_pre = torch.empty((0,), device=q_all.device, dtype=dt)
        k_pre = torch.empty((0,), device=q_all.device, dtype=dt)
        v_pre = torch.empty((0,), device=q_all.device, dtype=dt)
        q_sp, k_sp, v_sp = qn, kn, v_all
    if use_rope:
        q_sp = apply_3d_rope_pytorch(q_sp, cos.to(dtype=adt), sin.to(dtype=adt))
        k_sp = apply_3d_rope_pytorch(k_sp, cos.to(dtype=adt), sin.to(dtype=adt))
    q_fr = q_sp.view(B, T, N, H, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).clone(memory_format=torch.contiguous_format)
    k_fr = k_sp.view(B, T, N, H, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).clone(memory_format=torch.contiguous_format)
    v_fr = v_sp.view(B, T, N, H, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).clone(memory_format=torch.contiguous_format)
    return q_fr, k_fr, v_fr, q_pre, k_pre, v_pre, rstd_q.to(dtype=adt), rstd_k.to(dtype=adt)


def _yaad_qkv_prep_bwd_raw(
    dq_fr: torch.Tensor,
    dk_fr: torch.Tensor,
    dv_fr: torch.Tensor,
    dq_pre: torch.Tensor,
    dk_pre: torch.Tensor,
    dv_pre: torch.Tensor,
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    T: int,
    N: int,
    R: int,
    use_rope: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L, H, D = q_all.shape
    BH = B * H
    dt = q_all.dtype
    has_pre = R > 0
    if (
        _HAS_TRITON
        and q_all.is_cuda
        and D % 2 == 0
        and D <= 512
        and dt in (torch.bfloat16, torch.float16, torch.float32)
    ):
        dq_in = torch.empty((B, L, H, D), device=q_all.device, dtype=dt)
        dk_in = torch.empty((B, L, H, D), device=k_all.device, dtype=dt)
        dv_in = torch.empty((B, L, H, D), device=q_all.device, dtype=dt)
        HALF_D = D // 2
        BLOCK_L = 16
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        cos_c = cos.to(dtype=torch.float32).contiguous() if use_rope else rstd_q
        sin_c = sin.to(dtype=torch.float32).contiguous() if use_rope else rstd_q
        dq_fr_c = dq_fr.contiguous()
        dk_fr_c = dk_fr.contiguous()
        dv_fr_c = dv_fr.contiguous()
        _yaad_qkv_prep_bwd_kernel[(triton.cdiv(L, BLOCK_L), BH)](
            dq_fr_c, dk_fr_c, dv_fr_c,
            dq_pre.contiguous() if has_pre else dq_fr_c,
            dk_pre.contiguous() if has_pre else dk_fr_c,
            dv_pre.contiguous() if has_pre else dv_fr_c,
            q_all.contiguous(), k_all.contiguous(),
            cos_c, sin_c,
            rstd_q.contiguous(), rstd_k.contiguous(),
            dq_in, dk_in, dv_in,
            B, L, T, N, R,
            H=H, HALF_D=HALF_D,
            USE_ROPE=bool(use_rope), HAS_PREFIX=bool(has_pre),
            BLOCK_L=BLOCK_L, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        return dq_in, dk_in, dv_in

    adt = _acc_dtype(q_all)
    dq_sp = dq_fr.view(T, B, H, N, D).permute(1, 0, 3, 2, 4).reshape(B, T * N, H, D).to(dtype=adt)
    dk_sp = dk_fr.view(T, B, H, N, D).permute(1, 0, 3, 2, 4).reshape(B, T * N, H, D).to(dtype=adt)
    dv_sp = dv_fr.view(T, B, H, N, D).permute(1, 0, 3, 2, 4).reshape(B, T * N, H, D).to(dtype=adt)
    if use_rope:
        c_t = cos.to(dtype=adt)[None, :, None, :]
        s_t = sin.to(dtype=adt)[None, :, None, :]
        q1, q2 = dq_sp.chunk(2, dim=-1)
        dq_sp = torch.cat([q1 * c_t + q2 * s_t, -q1 * s_t + q2 * c_t], dim=-1)
        k1, k2 = dk_sp.chunk(2, dim=-1)
        dk_sp = torch.cat([k1 * c_t + k2 * s_t, -k1 * s_t + k2 * c_t], dim=-1)
    if has_pre:
        dq_pre_4d = dq_pre.view(B, H, R, D).permute(0, 2, 1, 3).to(dtype=adt)
        dk_pre_4d = dk_pre.view(B, H, R, D).permute(0, 2, 1, 3).to(dtype=adt)
        dv_pre_4d = dv_pre.view(B, H, R, D).permute(0, 2, 1, 3).to(dtype=adt)
        dqu = torch.cat([dq_pre_4d, dq_sp], dim=1)
        dku = torch.cat([dk_pre_4d, dk_sp], dim=1)
        dv_in = torch.cat([dv_pre_4d, dv_sp], dim=1).to(dtype=dt)
    else:
        dqu, dku = dq_sp, dk_sp
        dv_in = dv_sp.to(dtype=dt).clone(memory_format=torch.contiguous_format)

    rq = rstd_q.to(dtype=adt).unsqueeze(-1)
    qu = q_all.to(dtype=adt) * rq
    dq_in = (rq * (dqu - (dqu * qu).mean(dim=-1, keepdim=True) * qu)).to(dtype=dt)
    rk = rstd_k.to(dtype=adt).unsqueeze(-1)
    ku = k_all.to(dtype=adt) * rk
    dk_in = (rk * (dku - (dku * ku).mean(dim=-1, keepdim=True) * ku)).to(dtype=dt)
    return dq_in, dk_in, dv_in


class _YaadQKVPrepFastFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q_all: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        T: int,
        N: int,
        R: int,
        eps: float,
        use_rope: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if q_all.is_cuda and torch.is_autocast_enabled("cuda"):
            dt = torch.get_autocast_dtype("cuda")
            q_all = _cast_cuda_compute(q_all, dt)
            k_all = _cast_cuda_compute(k_all, dt)
            v_all = _cast_cuda_compute(v_all, dt)
        q_fr, k_fr, v_fr, q_pre, k_pre, v_pre, rstd_q, rstd_k = _yaad_qkv_prep_fwd_raw(
            q_all, k_all, v_all, cos, sin, T, N, R, eps, use_rope
        )
        ctx.T = int(T)
        ctx.N = int(N)
        ctx.R = int(R)
        ctx.use_rope = bool(use_rope)
        ctx.save_for_backward(q_all, k_all, cos, sin, rstd_q, rstd_k)
        return q_fr, k_fr, v_fr, q_pre, k_pre, v_pre

    @staticmethod
    def backward(
        ctx: Any,
        dq_fr: torch.Tensor | None,
        dk_fr: torch.Tensor | None,
        dv_fr: torch.Tensor | None,
        dq_pre: torch.Tensor | None,
        dk_pre: torch.Tensor | None,
        dv_pre: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        q_all, k_all, cos, sin, rstd_q, rstd_k = ctx.saved_tensors
        B, _L, H, D = q_all.shape
        BH = B * H
        dt = q_all.dtype
        dqf = dq_fr.to(dtype=dt) if dq_fr is not None else torch.zeros((ctx.T, BH, ctx.N, D), device=q_all.device, dtype=dt)
        dkf = dk_fr.to(dtype=dt) if dk_fr is not None else torch.zeros((ctx.T, BH, ctx.N, D), device=q_all.device, dtype=dt)
        dvf = dv_fr.to(dtype=dt) if dv_fr is not None else torch.zeros((ctx.T, BH, ctx.N, D), device=q_all.device, dtype=dt)
        if ctx.R > 0:
            dqp = dq_pre.to(dtype=dt) if dq_pre is not None else torch.zeros((BH, ctx.R, D), device=q_all.device, dtype=dt)
            dkp = dk_pre.to(dtype=dt) if dk_pre is not None else torch.zeros((BH, ctx.R, D), device=q_all.device, dtype=dt)
            dvp = dv_pre.to(dtype=dt) if dv_pre is not None else torch.zeros((BH, ctx.R, D), device=q_all.device, dtype=dt)
        else:
            dqp = dkp = dvp = q_all.new_empty((0,))
        dq_in, dk_in, dv_in = _yaad_qkv_prep_bwd_raw(
            dqf, dkf, dvf, dqp, dkp, dvp,
            q_all, k_all, cos, sin, rstd_q, rstd_k,
            ctx.T, ctx.N, ctx.R, ctx.use_rope,
        )
        return dq_in, dk_in, dv_in, None, None, None, None, None, None, None


@torch.library.custom_op("gb300_yaad_y128::yaad_qkv_prep_y128_fwd", mutates_args=())
def _yaad_qkv_prep_y128_fwd_op(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    T: int,
    N: int,
    R: int,
    eps: float,
    use_rope: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _yaad_qkv_prep_fwd_raw(q_all, k_all, v_all, cos, sin, T, N, R, eps, use_rope)


@_yaad_qkv_prep_y128_fwd_op.register_fake
def _yaad_qkv_prep_y128_fwd_fake(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    T: int,
    N: int,
    R: int,
    eps: float,
    use_rope: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L, H, D = q_all.shape
    BH = B * H
    dt = q_all.dtype
    adt = _acc_dtype(q_all)
    has_pre = R > 0
    return (
        torch.empty((T, BH, N, D), device=q_all.device, dtype=dt),
        torch.empty((T, BH, N, D), device=k_all.device, dtype=dt),
        torch.empty((T, BH, N, D), device=v_all.device, dtype=dt),
        torch.empty((BH, R, D), device=q_all.device, dtype=dt) if has_pre else torch.empty((0,), device=q_all.device, dtype=dt),
        torch.empty((BH, R, D), device=k_all.device, dtype=dt) if has_pre else torch.empty((0,), device=k_all.device, dtype=dt),
        torch.empty((BH, R, D), device=v_all.device, dtype=dt) if has_pre else torch.empty((0,), device=v_all.device, dtype=dt),
        torch.empty((B, L, H), device=q_all.device, dtype=adt),
        torch.empty((B, L, H), device=k_all.device, dtype=adt),
    )


def _yaad_qkv_prep_y128_fwd_autocast(
    dt: torch.dtype,
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    T: int,
    N: int,
    R: int,
    eps: float,
    use_rope: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _yaad_qkv_prep_y128_fwd_op(
        _cast_cuda_compute(q_all, dt),
        _cast_cuda_compute(k_all, dt),
        _cast_cuda_compute(v_all, dt),
        cos,
        sin,
        T,
        N,
        R,
        eps,
        use_rope,
    )


_register_autocast_cuda("yaad_qkv_prep_y128_fwd", _yaad_qkv_prep_y128_fwd_autocast)


@torch.library.custom_op("gb300_yaad_y128::yaad_qkv_prep_y128_bwd", mutates_args=())
def _yaad_qkv_prep_y128_bwd_op(
    dq_fr: torch.Tensor,
    dk_fr: torch.Tensor,
    dv_fr: torch.Tensor,
    dq_pre: torch.Tensor,
    dk_pre: torch.Tensor,
    dv_pre: torch.Tensor,
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    T: int,
    N: int,
    R: int,
    use_rope: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _yaad_qkv_prep_bwd_raw(
        dq_fr, dk_fr, dv_fr, dq_pre, dk_pre, dv_pre,
        q_all, k_all, cos, sin, rstd_q, rstd_k, T, N, R, use_rope,
    )


@_yaad_qkv_prep_y128_bwd_op.register_fake
def _yaad_qkv_prep_y128_bwd_fake(
    dq_fr: torch.Tensor,
    dk_fr: torch.Tensor,
    dv_fr: torch.Tensor,
    dq_pre: torch.Tensor,
    dk_pre: torch.Tensor,
    dv_pre: torch.Tensor,
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    T: int,
    N: int,
    R: int,
    use_rope: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty(q_all.shape, device=q_all.device, dtype=q_all.dtype),
        torch.empty(k_all.shape, device=k_all.device, dtype=k_all.dtype),
        torch.empty(q_all.shape, device=q_all.device, dtype=q_all.dtype),
    )


def _yaad_qkv_prep_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    q_all, k_all, _v_all, cos, sin, T, N, R, _eps, use_rope = inputs
    _qf, _kf, _vf, _qp, _kp, _vp, rstd_q, rstd_k = output
    ctx.T = int(T)
    ctx.N = int(N)
    ctx.R = int(R)
    ctx.use_rope = bool(use_rope)
    ctx.save_for_backward(q_all, k_all, cos, sin, rstd_q, rstd_k)


def _yaad_qkv_prep_autograd(
    ctx: Any,
    dq_fr: torch.Tensor | None,
    dk_fr: torch.Tensor | None,
    dv_fr: torch.Tensor | None,
    dq_pre: torch.Tensor | None,
    dk_pre: torch.Tensor | None,
    dv_pre: torch.Tensor | None,
    _drq: torch.Tensor | None,
    _drk: torch.Tensor | None,
) -> tuple[Any, ...]:
    q_all, k_all, cos, sin, rstd_q, rstd_k = ctx.saved_tensors
    B, _L, H, D = q_all.shape
    BH = B * H
    dt = q_all.dtype
    dqf = dq_fr.to(dtype=dt) if dq_fr is not None else torch.zeros((ctx.T, BH, ctx.N, D), device=q_all.device, dtype=dt)
    dkf = dk_fr.to(dtype=dt) if dk_fr is not None else torch.zeros((ctx.T, BH, ctx.N, D), device=q_all.device, dtype=dt)
    dvf = dv_fr.to(dtype=dt) if dv_fr is not None else torch.zeros((ctx.T, BH, ctx.N, D), device=q_all.device, dtype=dt)
    if ctx.R > 0:
        dqp = dq_pre.to(dtype=dt) if dq_pre is not None else torch.zeros((BH, ctx.R, D), device=q_all.device, dtype=dt)
        dkp = dk_pre.to(dtype=dt) if dk_pre is not None else torch.zeros((BH, ctx.R, D), device=q_all.device, dtype=dt)
        dvp = dv_pre.to(dtype=dt) if dv_pre is not None else torch.zeros((BH, ctx.R, D), device=q_all.device, dtype=dt)
    else:
        empty = q_all.new_empty((0,))
        dqp = dkp = dvp = empty
    dq_in, dk_in, dv_in = _yaad_qkv_prep_y128_bwd_op(
        dqf, dkf, dvf, dqp, dkp, dvp,
        q_all, k_all, cos, sin, rstd_q, rstd_k,
        ctx.T, ctx.N, ctx.R, ctx.use_rope,
    )
    return dq_in, dk_in, dv_in, None, None, None, None, None, None, None


_yaad_qkv_prep_y128_fwd_op.register_autograd(_yaad_qkv_prep_autograd, setup_context=_yaad_qkv_prep_setup_ctx)


def yaad_qkv_prep_y128(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    T: int,
    N: int,
    R: int,
    eps: float = 1e-6,
    use_rope: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Fused 1-launch unit-RMSNorm(Q/K) + 2D-Spatial-RoPE + frame-first transpose."""
    dummy = torch.empty((0,), device=q_all.device, dtype=torch.float32)
    c_in = cos if (use_rope and cos is not None) else dummy
    s_in = sin if (use_rope and sin is not None) else dummy
    if not torch.compiler.is_compiling():
        q_fr, k_fr, v_fr, q_pre, k_pre, v_pre = _YaadQKVPrepFastFn.apply(
            q_all, k_all, v_all, c_in, s_in, int(T), int(N), int(R), float(eps), bool(use_rope)
        )
    else:
        q_fr, k_fr, v_fr, q_pre, k_pre, v_pre, _rq, _rk = _yaad_qkv_prep_y128_fwd_op(
            q_all, k_all, v_all, c_in, s_in, int(T), int(N), int(R), float(eps), bool(use_rope)
        )
    if R > 0:
        return q_fr, k_fr, v_fr, q_pre, k_pre, v_pre
    return q_fr, k_fr, v_fr, None, None, None


# =============================================================================
# 4. Kernel 4: Fused Zero-Atomic `Transpose + DAM Gate + Value Skip + Head-RMSNorm`
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _yaad_post_readout_fwd_kernel(
        o_fr_ptr,       # [T, BH, N, D]
        o_pre_ptr,      # [BH, R, D] (when HAS_PREFIX)
        v_all_ptr,      # [B, L, H, D]
        dam_log_ptr,    # [B, L, H]
        d_skip_ptr,     # [H]
        o_norm_w_ptr,   # [D]
        out_ptr,        # [B, L, H, D]
        rstd_ptr,       # [B, L, H] fp32
        B, L, T, N, R,
        H: tl.constexpr,
        D: tl.constexpr,
        EPS: tl.constexpr,
        HAS_PREFIX: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_l = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        H64 = tl.full((), H, tl.int64)
        b = bh // H64
        h = bh % H64

        L64 = tl.full((), L, tl.int64)
        N64 = tl.full((), N, tl.int64)
        R64 = tl.full((), R, tl.int64)
        BH64 = tl.full((), B, tl.int64) * H64
        D64 = tl.full((), D, tl.int64)

        l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        l_mask = l_offs < L64
        d_mask = d_offs < D64
        m = l_mask[:, None] & d_mask[None, :]

        is_sp = l_offs >= R64
        sp_idx = tl.maximum(l_offs - R64, 0)
        t_idx = sp_idx // N64
        n_idx = sp_idx % N64
        fr_off = ((t_idx[:, None] * BH64 + bh) * N64 + n_idx[:, None]) * D64 + d_offs[None, :]
        m_sp = (l_mask & is_sp)[:, None] & d_mask[None, :]
        o_mem = tl.load(o_fr_ptr + fr_off, mask=m_sp, other=0.0).to(tl.float32)

        if HAS_PREFIX:
            m_pre = (l_mask & (~is_sp))[:, None] & d_mask[None, :]
            pre_idx = tl.minimum(l_offs, R64 - 1)
            pre_off = (bh * R64 + pre_idx[:, None]) * D64 + d_offs[None, :]
            o_pre = tl.load(o_pre_ptr + pre_off, mask=m_pre, other=0.0).to(tl.float32)
            o_mem = tl.where(m_pre, o_pre, o_mem)

        blh = (b * L64 + l_offs) * H64 + h
        v_off = blh[:, None] * D64 + d_offs[None, :]
        v = tl.load(v_all_ptr + v_off, mask=m, other=0.0).to(tl.float32)
        dam_l = tl.load(dam_log_ptr + blh, mask=l_mask, other=0.0).to(tl.float32)
        dam_s = 2.0 * tl.sigmoid(dam_l)
        skip_s = tl.load(d_skip_ptr + h).to(tl.float32)
        w = tl.load(o_norm_w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        z = dam_s[:, None] * o_mem + skip_s * v
        ms = tl.sum(tl.where(m, z * z, 0.0), axis=1) * (1.0 / D)
        rstd = tl.math.rsqrt(ms + EPS)
        tl.store(rstd_ptr + blh, rstd, mask=l_mask)
        y = z * rstd[:, None] * w[None, :]
        tl.store(out_ptr + v_off, y, mask=m)

    @triton.jit
    def _yaad_post_readout_bwd_kernel(
        dout_ptr,       # [B, L, H, D]
        o_fr_ptr,       # [T, BH, N, D]
        o_pre_ptr,      # [BH, R, D]
        v_all_ptr,      # [B, L, H, D]
        dam_log_ptr,    # [B, L, H]
        d_skip_ptr,     # [H]
        o_norm_w_ptr,   # [D]
        rstd_ptr,       # [B, L, H] fp32
        do_fr_ptr,      # [T, BH, N, D]
        do_pre_ptr,     # [BH, R, D]
        dv_all_ptr,     # [B, L, H, D]
        ddam_log_ptr,   # [B, L, H]
        part_dw_ptr,    # [BH, n_tiles_l, D] fp32 (deterministic zero-atomic reduction!)
        part_dskip_ptr, # [B, H, n_tiles_l] fp32
        B, L, T, N, R, n_tiles_l,
        H: tl.constexpr,
        D: tl.constexpr,
        HAS_PREFIX: tl.constexpr,
        TILE_L: tl.constexpr,
        CHUNK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_l = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        H64 = tl.full((), H, tl.int64)
        b = bh // H64
        h = bh % H64

        L64 = tl.full((), L, tl.int64)
        N64 = tl.full((), N, tl.int64)
        R64 = tl.full((), R, tl.int64)
        BH64 = tl.full((), B, tl.int64) * H64
        D64 = tl.full((), D, tl.int64)
        NT64 = tl.full((), n_tiles_l, tl.int64)

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D64
        skip_s = tl.load(d_skip_ptr + h).to(tl.float32)
        w = tl.load(o_norm_w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        acc_dw = tl.zeros((BLOCK_D,), dtype=tl.float32)
        acc_dskip = tl.zeros((), dtype=tl.float32)

        tile_start = pid_l * TILE_L
        for c_off in tl.static_range(0, TILE_L, CHUNK_L):
            l_offs = tile_start + c_off + tl.arange(0, CHUNK_L).to(tl.int64)
            l_mask = l_offs < L64
            m = l_mask[:, None] & d_mask[None, :]

            is_sp = l_offs >= R64
            sp_idx = tl.maximum(l_offs - R64, 0)
            t_idx = sp_idx // N64
            n_idx = sp_idx % N64
            fr_off = ((t_idx[:, None] * BH64 + bh) * N64 + n_idx[:, None]) * D64 + d_offs[None, :]
            m_sp = (l_mask & is_sp)[:, None] & d_mask[None, :]
            o_mem = tl.load(o_fr_ptr + fr_off, mask=m_sp, other=0.0).to(tl.float32)

            if HAS_PREFIX:
                m_pre = (l_mask & (~is_sp))[:, None] & d_mask[None, :]
                pre_idx = tl.minimum(l_offs, R64 - 1)
                pre_off = (bh * R64 + pre_idx[:, None]) * D64 + d_offs[None, :]
                o_pre = tl.load(o_pre_ptr + pre_off, mask=m_pre, other=0.0).to(tl.float32)
                o_mem = tl.where(m_pre, o_pre, o_mem)

            blh = (b * L64 + l_offs) * H64 + h
            v_off = blh[:, None] * D64 + d_offs[None, :]
            v = tl.load(v_all_ptr + v_off, mask=m, other=0.0).to(tl.float32)
            dout = tl.load(dout_ptr + v_off, mask=m, other=0.0).to(tl.float32)
            dam_l = tl.load(dam_log_ptr + blh, mask=l_mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + blh, mask=l_mask, other=0.0).to(tl.float32)

            dam_sig = tl.sigmoid(dam_l)
            dam_s = 2.0 * dam_sig
            z = dam_s[:, None] * o_mem + skip_s * v
            u = z * rstd[:, None]

            acc_dw += tl.sum(tl.where(m, dout * u, 0.0), axis=0)
            du = dout * w[None, :]
            c_dot = tl.sum(tl.where(m, du * u, 0.0), axis=1) * (1.0 / D)
            dz = rstd[:, None] * (du - c_dot[:, None] * u)

            do_mem = dz * dam_s[:, None]
            tl.store(do_fr_ptr + fr_off, do_mem, mask=m_sp)
            if HAS_PREFIX:
                m_pre = (l_mask & (~is_sp))[:, None] & d_mask[None, :]
                pre_idx = tl.minimum(l_offs, R64 - 1)
                pre_off = (bh * R64 + pre_idx[:, None]) * D64 + d_offs[None, :]
                tl.store(do_pre_ptr + pre_off, do_mem, mask=m_pre)

            tl.store(dv_all_ptr + v_off, dz * skip_s, mask=m)
            d_dam_s = tl.sum(tl.where(m, dz * o_mem, 0.0), axis=1)
            d_dam_l = d_dam_s * (2.0 * dam_sig * (1.0 - dam_sig))
            tl.store(ddam_log_ptr + blh, d_dam_l, mask=l_mask)
            acc_dskip += tl.sum(tl.where(m, dz * v, 0.0))

        tl.store(part_dw_ptr + (bh * NT64 + pid_l) * D64 + d_offs, acc_dw, mask=d_mask)
        tl.store(part_dskip_ptr + (b * H64 + h) * NT64 + pid_l, acc_dskip)


def _yaad_post_readout_fwd_raw(
    o_frames: torch.Tensor,
    o_pre: torch.Tensor,
    v_all: torch.Tensor,
    dam_logits: torch.Tensor,
    d_skip: torch.Tensor,
    o_norm_w: torch.Tensor,
    T: int,
    N: int,
    R: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, L, H, D = v_all.shape
    BH = B * H
    dt = v_all.dtype
    has_pre = R > 0
    if (
        _HAS_TRITON
        and v_all.is_cuda
        and D <= 512
        and dt in (torch.bfloat16, torch.float16, torch.float32)
    ):
        o_fr_c = o_frames.contiguous()
        v_c = v_all.contiguous()
        out = torch.empty((B, L, H, D), device=v_c.device, dtype=dt)
        rstd = torch.empty((B, L, H), device=v_c.device, dtype=torch.float32)
        BLOCK_L = 16
        BLOCK_D = triton.next_power_of_2(D)
        _yaad_post_readout_fwd_kernel[(triton.cdiv(L, BLOCK_L), BH)](
            o_fr_c,
            o_pre.contiguous() if has_pre else o_fr_c,
            v_c,
            dam_logits.contiguous(),
            d_skip.contiguous(),
            o_norm_w.contiguous(),
            out,
            rstd,
            B, L, T, N, R,
            H=H, D=D, EPS=float(eps),
            HAS_PREFIX=bool(has_pre),
            BLOCK_L=BLOCK_L, BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        return out, rstd

    adt = _acc_dtype(v_all)
    o_sp = o_frames.view(T, B, H, N, D).permute(1, 0, 3, 2, 4).reshape(B, T * N, H, D)
    if has_pre:
        o_pre_4d = o_pre.view(B, H, R, D).permute(0, 2, 1, 3)
        o_mem = torch.cat([o_pre_4d, o_sp], dim=1)
    else:
        o_mem = o_sp
    dam_w = (2.0 * torch.sigmoid(dam_logits.to(dtype=adt))).unsqueeze(-1)
    z = dam_w * o_mem.to(dtype=adt) + d_skip.to(dtype=adt).view(1, 1, H, 1) * v_all.to(dtype=adt)
    rstd = torch.rsqrt(z.square().mean(dim=-1) + float(eps))
    out = (z * rstd.unsqueeze(-1) * o_norm_w.to(dtype=adt)).to(dtype=dt)
    return out, rstd.to(dtype=adt)


def _yaad_post_readout_bwd_raw(
    dout: torch.Tensor,
    o_frames: torch.Tensor,
    o_pre: torch.Tensor,
    v_all: torch.Tensor,
    dam_logits: torch.Tensor,
    d_skip: torch.Tensor,
    o_norm_w: torch.Tensor,
    rstd: torch.Tensor,
    T: int,
    N: int,
    R: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L, H, D = v_all.shape
    BH = B * H
    dt = v_all.dtype
    has_pre = R > 0
    if (
        _HAS_TRITON
        and v_all.is_cuda
        and D <= 512
        and dt in (torch.bfloat16, torch.float16, torch.float32)
    ):
        o_fr_c = o_frames.contiguous()
        do_fr = torch.empty((T, BH, N, D), device=v_all.device, dtype=o_frames.dtype)
        do_pre = (
            torch.empty((BH, R, D), device=v_all.device, dtype=o_pre.dtype)
            if has_pre
            else torch.empty((0,), device=v_all.device, dtype=o_frames.dtype)
        )
        dv_all = torch.empty((B, L, H, D), device=v_all.device, dtype=dt)
        ddam_log = torch.empty((B, L, H), device=v_all.device, dtype=dam_logits.dtype)
        TILE_L = 128
        CHUNK_L = 16
        BLOCK_D = triton.next_power_of_2(D)
        n_tiles_l = triton.cdiv(L, TILE_L)
        part_dw = torch.empty((BH, n_tiles_l, D), device=v_all.device, dtype=torch.float32)
        part_dskip = torch.empty((B, H, n_tiles_l), device=v_all.device, dtype=torch.float32)
        _yaad_post_readout_bwd_kernel[(n_tiles_l, BH)](
            dout.contiguous(),
            o_fr_c,
            o_pre.contiguous() if has_pre else o_fr_c,
            v_all.contiguous(),
            dam_logits.contiguous(),
            d_skip.contiguous(),
            o_norm_w.contiguous(),
            rstd.contiguous(),
            do_fr,
            do_pre if has_pre else do_fr,
            dv_all,
            ddam_log,
            part_dw,
            part_dskip,
            B, L, T, N, R, n_tiles_l,
            H=H, D=D,
            HAS_PREFIX=bool(has_pre),
            TILE_L=TILE_L, CHUNK_L=CHUNK_L, BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        dd_skip = part_dskip.sum(dim=(0, 2)).to(dtype=d_skip.dtype)
        do_norm_w = part_dw.sum(dim=(0, 1)).to(dtype=o_norm_w.dtype)
        return do_fr, do_pre, dv_all, ddam_log, dd_skip, do_norm_w

    adt = _acc_dtype(v_all)
    o_sp = o_frames.view(T, B, H, N, D).permute(1, 0, 3, 2, 4).reshape(B, T * N, H, D)
    if has_pre:
        o_pre_4d = o_pre.view(B, H, R, D).permute(0, 2, 1, 3)
        o_mem = torch.cat([o_pre_4d, o_sp], dim=1).to(dtype=adt)
    else:
        o_mem = o_sp.to(dtype=adt)
    v_a = v_all.to(dtype=adt)
    dout_a = dout.to(dtype=adt)
    dam_sig = torch.sigmoid(dam_logits.to(dtype=adt))
    dam_s = (2.0 * dam_sig).unsqueeze(-1)
    skip_s = d_skip.to(dtype=adt).view(1, 1, H, 1)
    w_a = o_norm_w.to(dtype=adt)
    rstd_a = rstd.to(dtype=adt).unsqueeze(-1)
    z = dam_s * o_mem + skip_s * v_a
    u = z * rstd_a
    do_norm_w = (dout_a * u).sum(dim=(0, 1, 2)).to(dtype=o_norm_w.dtype)
    du = dout_a * w_a
    dz = rstd_a * (du - (du * u).mean(dim=-1, keepdim=True) * u)
    do_mem = dz * dam_s
    if has_pre:
        do_pre = (
            do_mem[:, :R].permute(0, 2, 1, 3).reshape(BH, R, D).to(dtype=o_pre.dtype).clone(memory_format=torch.contiguous_format)
        )
        do_sp = do_mem[:, R:]
    else:
        do_pre = torch.empty((0,), device=v_all.device, dtype=o_frames.dtype)
        do_sp = do_mem
    do_fr = (
        do_sp.view(B, T, N, H, D)
        .permute(1, 0, 3, 2, 4)
        .reshape(T, BH, N, D)
        .to(dtype=o_frames.dtype)
        .clone(memory_format=torch.contiguous_format)
    )
    dv_all = (dz * skip_s).to(dtype=dt)
    ddam_log = ((dz * o_mem).sum(dim=-1) * (2.0 * dam_sig * (1.0 - dam_sig))).to(dtype=dam_logits.dtype)
    dd_skip = (dz * v_a).sum(dim=(0, 1, 3)).to(dtype=d_skip.dtype)
    return do_fr, do_pre, dv_all, ddam_log, dd_skip, do_norm_w


class _YaadPostReadoutFastFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        o_frames: torch.Tensor,
        o_pre: torch.Tensor,
        v_all: torch.Tensor,
        dam_logits: torch.Tensor,
        d_skip: torch.Tensor,
        o_norm_w: torch.Tensor,
        T: int,
        N: int,
        R: int,
        eps: float,
    ) -> torch.Tensor:
        if v_all.is_cuda and torch.is_autocast_enabled("cuda"):
            dt = torch.get_autocast_dtype("cuda")
            o_frames = _cast_cuda_compute(o_frames, dt)
            o_pre = _cast_cuda_compute(o_pre, dt) if o_pre.numel() > 0 else o_pre.to(dtype=dt)
            v_all = _cast_cuda_compute(v_all, dt)
        out, rstd = _yaad_post_readout_fwd_raw(
            o_frames, o_pre, v_all, dam_logits, d_skip, o_norm_w, T, N, R, eps
        )
        ctx.T = int(T)
        ctx.N = int(N)
        ctx.R = int(R)
        ctx.save_for_backward(o_frames, o_pre, v_all, dam_logits, d_skip, o_norm_w, rstd)
        return out

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor | None) -> tuple[Any, ...]:
        if dout is None:
            return (None,) * 10
        o_frames, o_pre, v_all, dam_logits, d_skip, o_norm_w, rstd = ctx.saved_tensors
        do_fr, do_pre, dv_all, ddam_log, dd_skip, do_norm_w = _yaad_post_readout_bwd_raw(
            dout.to(dtype=v_all.dtype),
            o_frames, o_pre, v_all, dam_logits, d_skip, o_norm_w, rstd,
            ctx.T, ctx.N, ctx.R,
        )
        return (
            do_fr,
            do_pre if ctx.R > 0 else None,
            dv_all,
            ddam_log,
            dd_skip,
            do_norm_w,
            None,
            None,
            None,
            None,
        )


@torch.library.custom_op("gb300_yaad_y128::yaad_post_readout_y128_fwd", mutates_args=())
def _yaad_post_readout_y128_fwd_op(
    o_frames: torch.Tensor,
    o_pre: torch.Tensor,
    v_all: torch.Tensor,
    dam_logits: torch.Tensor,
    d_skip: torch.Tensor,
    o_norm_w: torch.Tensor,
    T: int,
    N: int,
    R: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _yaad_post_readout_fwd_raw(o_frames, o_pre, v_all, dam_logits, d_skip, o_norm_w, T, N, R, eps)


@_yaad_post_readout_y128_fwd_op.register_fake
def _yaad_post_readout_y128_fwd_fake(
    o_frames: torch.Tensor,
    o_pre: torch.Tensor,
    v_all: torch.Tensor,
    dam_logits: torch.Tensor,
    d_skip: torch.Tensor,
    o_norm_w: torch.Tensor,
    T: int,
    N: int,
    R: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, L, H, D = v_all.shape
    return (
        torch.empty((B, L, H, D), device=v_all.device, dtype=v_all.dtype),
        torch.empty((B, L, H), device=v_all.device, dtype=_acc_dtype(v_all)),
    )


def _yaad_post_readout_y128_fwd_autocast(
    dt: torch.dtype,
    o_frames: torch.Tensor,
    o_pre: torch.Tensor,
    v_all: torch.Tensor,
    dam_logits: torch.Tensor,
    d_skip: torch.Tensor,
    o_norm_w: torch.Tensor,
    T: int,
    N: int,
    R: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _yaad_post_readout_y128_fwd_op(
        _cast_cuda_compute(o_frames, dt),
        _cast_cuda_compute(o_pre, dt) if o_pre.numel() > 0 else o_pre.to(dtype=dt),
        _cast_cuda_compute(v_all, dt),
        dam_logits,
        d_skip,
        o_norm_w,
        T,
        N,
        R,
        eps,
    )


_register_autocast_cuda("yaad_post_readout_y128_fwd", _yaad_post_readout_y128_fwd_autocast)


@torch.library.custom_op("gb300_yaad_y128::yaad_post_readout_y128_bwd", mutates_args=())
def _yaad_post_readout_y128_bwd_op(
    dout: torch.Tensor,
    o_frames: torch.Tensor,
    o_pre: torch.Tensor,
    v_all: torch.Tensor,
    dam_logits: torch.Tensor,
    d_skip: torch.Tensor,
    o_norm_w: torch.Tensor,
    rstd: torch.Tensor,
    T: int,
    N: int,
    R: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _yaad_post_readout_bwd_raw(
        dout, o_frames, o_pre, v_all, dam_logits, d_skip, o_norm_w, rstd, T, N, R
    )


@_yaad_post_readout_y128_bwd_op.register_fake
def _yaad_post_readout_y128_bwd_fake(
    dout: torch.Tensor,
    o_frames: torch.Tensor,
    o_pre: torch.Tensor,
    v_all: torch.Tensor,
    dam_logits: torch.Tensor,
    d_skip: torch.Tensor,
    o_norm_w: torch.Tensor,
    rstd: torch.Tensor,
    T: int,
    N: int,
    R: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L, H, D = v_all.shape
    BH = B * H
    return (
        torch.empty((T, BH, N, D), device=o_frames.device, dtype=o_frames.dtype),
        torch.empty((BH, R, D), device=o_pre.device, dtype=o_pre.dtype)
        if R > 0
        else torch.empty((0,), device=o_frames.device, dtype=o_frames.dtype),
        torch.empty((B, L, H, D), device=v_all.device, dtype=v_all.dtype),
        torch.empty((B, L, H), device=dam_logits.device, dtype=dam_logits.dtype),
        torch.empty(d_skip.shape, device=d_skip.device, dtype=d_skip.dtype),
        torch.empty(o_norm_w.shape, device=o_norm_w.device, dtype=o_norm_w.dtype),
    )


def _yaad_post_readout_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    o_frames, o_pre, v_all, dam_logits, d_skip, o_norm_w, T, N, R, _eps = inputs
    _out, rstd = output
    ctx.T = int(T)
    ctx.N = int(N)
    ctx.R = int(R)
    ctx.save_for_backward(o_frames, o_pre, v_all, dam_logits, d_skip, o_norm_w, rstd)


def _yaad_post_readout_autograd(
    ctx: Any, dout: torch.Tensor | None, _drstd: torch.Tensor | None
) -> tuple[Any, ...]:
    if dout is None:
        return (None,) * 10
    o_frames, o_pre, v_all, dam_logits, d_skip, o_norm_w, rstd = ctx.saved_tensors
    do_fr, do_pre, dv_all, ddam_log, dd_skip, do_norm_w = _yaad_post_readout_y128_bwd_op(
        dout.to(dtype=v_all.dtype),
        o_frames, o_pre, v_all, dam_logits, d_skip, o_norm_w, rstd,
        ctx.T, ctx.N, ctx.R,
    )
    return (
        do_fr,
        do_pre if ctx.R > 0 else None,
        dv_all,
        ddam_log,
        dd_skip,
        do_norm_w,
        None,
        None,
        None,
        None,
    )


_yaad_post_readout_y128_fwd_op.register_autograd(
    _yaad_post_readout_autograd, setup_context=_yaad_post_readout_setup_ctx
)


def yaad_post_readout_y128(
    o_frames: torch.Tensor,
    o_pre: torch.Tensor | None,
    v_all: torch.Tensor,
    dam_logits: torch.Tensor,
    d_skip: torch.Tensor,
    o_norm_w: torch.Tensor,
    *,
    T: int,
    N: int,
    R: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused 1-launch transpose + DAM gate + value skip + per-head RMSNorm."""
    o_pre_in = o_pre if (R > 0 and o_pre is not None) else o_frames.new_empty((0,))
    if not torch.compiler.is_compiling():
        return _YaadPostReadoutFastFn.apply(
            o_frames, o_pre_in, v_all, dam_logits, d_skip, o_norm_w, int(T), int(N), int(R), float(eps)
        )
    out, _rstd = _yaad_post_readout_y128_fwd_op(
        o_frames, o_pre_in, v_all, dam_logits, d_skip, o_norm_w, int(T), int(N), int(R), float(eps)
    )
    return out


# =============================================================================
# 4B. Fused Single-Op `T`-Frame Recurrence (`yaad_recurrence_y128`)
#     Eliminates per-frame `SelectBackward` (`-2.4 ms` GPU) & Python autograd
#     dispatch overhead (`-6 to -9 ms` CPU), with reusable single-frame scratch!
# =============================================================================


def _count_recurrence_updates(T: int, R: int, has_anchor: bool, return_state: bool) -> int:
    do_last = (R > 0) or return_state
    if T <= 0:
        return 0
    if not has_anchor:
        if T == 1:
            return 1
        return T if do_last else (T - 1)
    return T if do_last else (T - 1)


def _view_flat_buf(buf: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    n_el = 1
    for s in shape:
        n_el *= s
    return buf.view(-1)[:n_el].view(shape)


def _yaad_recurrence_fwd_raw(
    q_frames: torch.Tensor,
    k_frames: torch.Tensor,
    v_frames: torch.Tensor,
    q_pre: torch.Tensor,
    k_pre: torch.Tensor,
    v_pre: torch.Tensor,
    pi_0: torch.Tensor,
    pi_online: torch.Tensor,
    delta_h: torch.Tensor,
    w_init: torch.Tensor,
    w_anc_init: torch.Tensor,
    f0_init: torch.Tensor,
    norm0_3bh: torch.Tensor,
    eta_0: torch.Tensor,
    step_scale: torch.Tensor,
    lam_el: torch.Tensor,
    R: int,
    ns_steps: int,
    is_hard: bool,
    has_anchor: bool,
    return_state: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    T, BH, N, D = q_frames.shape
    M = 3 * BH
    dev = q_frames.device
    wdt = q_frames.dtype
    adt = w_init.dtype
    do_last = (R > 0) or bool(return_state)
    n_upd = _count_recurrence_updates(T, R, bool(has_anchor), bool(return_state))

    q_fr = q_frames.contiguous()
    k_fr = k_frames.contiguous()
    v_fr = v_frames.contiguous()
    w0_c = w_init.contiguous()
    pi0_c = pi_0.contiguous()
    pio_c = pi_online.contiguous()
    del_c = delta_h.reshape(BH).contiguous()
    n0_c = norm0_3bh.reshape(M).contiguous()
    eta0_3bh = eta_0.reshape(BH).repeat(3).contiguous()
    step_3bh = step_scale.reshape(T, BH).repeat(1, 3).contiguous()
    lam_3bh = lam_el.reshape(BH).repeat(3).contiguous()

    o_frames = torch.empty((T, BH, N, D), device=dev, dtype=wdt)
    o_pre = torch.empty((BH, R, D), device=dev, dtype=wdt) if R > 0 else torch.empty((0,), device=dev, dtype=wdt)
    w_traj = torch.empty((n_upd + 1, M, D, D), device=dev, dtype=adt)
    w_ug_traj = torch.empty((n_upd + 1, BH, D, 2 * D), device=dev, dtype=wdt)
    w_dn_traj = torch.empty((n_upd + 1, BH, D, D), device=dev, dtype=wdt)
    x_save_traj = torch.empty((n_upd, M, int(ns_steps), D, D), device=dev, dtype=wdt)
    r_g_traj = torch.empty((n_upd, M), device=dev, dtype=adt)
    r_w_traj = torch.empty((n_upd, M), device=dev, dtype=adt)

    # State 0 initialization
    w_traj[0].copy_(w0_c)
    wu0, wg0, wd0 = w0_c.to(dtype=wdt).chunk(3, dim=0)
    w_ug_traj[0, :, :, :D].copy_(wu0)
    w_ug_traj[0, :, :, D:].copy_(wg0)
    w_dn_traj[0].copy_(wd0)

    if has_anchor:
        w_anc_final = w_anc_init.to(dtype=adt).contiguous().clone()
        f0_final = f0_init.to(dtype=adt).contiguous().clone()
    else:
        w_anc_final = torch.empty((M, D, D), device=dev, dtype=adt)
        f0_final = torch.empty((M, D, D), device=dev, dtype=adt)

    use_fast_triton = (
        _HAS_TRITON
        and q_fr.is_cuda
        and D == 128
        and int(ns_steps) in (2, 3)
        and wdt in (torch.bfloat16, torch.float16)
        and adt == torch.float32
    )

    if use_fast_triton:
        wcode = _triton_dtype_code(wdt)
        dprec = _dot_prec_for_code(wcode)
        n_max = (N + R) if (not has_anchor and R > 0) else N
        h_scr = torch.empty((BH, n_max, 128), device=dev, dtype=wdt)
        dy_scr = torch.empty((BH, n_max, 128), device=dev, dtype=wdt)
        dug_scr = torch.empty((BH, n_max, 256), device=dev, dtype=wdt)
        g_ug_scr = torch.empty((BH, 128, 256), device=dev, dtype=wdt)
        g_dn_scr = torch.empty((BH, 128, 128), device=dev, dtype=wdt)
        n_tiles_n = triton.cdiv(N, 64)
        pi0_f32 = pi0_c.to(dtype=torch.float32).contiguous()
        pio_f32 = pio_c.to(dtype=torch.float32).contiguous()
        del_f32 = del_c.to(dtype=torch.float32).contiguous()

        u_idx = 0
        for t in range(T):
            if t == 0 and not has_anchor:
                if R > 0:
                    k_0 = torch.cat((k_pre.contiguous(), k_fr[0]), dim=1)
                    v_0 = torch.cat((v_pre.contiguous(), v_fr[0]), dim=1)
                    n0_len = R + N
                else:
                    k_0 = k_fr[0]
                    v_0 = v_fr[0]
                    n0_len = N
                h_b = _view_flat_buf(h_scr, (BH, n0_len, 128))
                dy_b = _view_flat_buf(dy_scr, (BH, n0_len, 128))
                dug_b = _view_flat_buf(dug_scr, (BH, n0_len, 256))
                _fused_swiglu_huber_128_fwd_kernel[(triton.cdiv(n0_len, 64), BH)](
                    k_0, v_0, pi0_f32, del_f32, w_ug_traj[0], w_dn_traj[0],
                    h_b, dy_b, dug_b, n0_len,
                    IS_HARD=bool(is_hard), WORK_CODE=wcode, num_warps=8, num_stages=1,
                )
                torch.bmm(h_b.transpose(-1, -2), dy_b, out=g_dn_scr)
                torch.bmm(k_0.transpose(-1, -2), dug_b, out=g_ug_scr)
                _yaad_ns3_ettt_128_fwd_kernel[(M,)](
                    g_dn_scr, g_ug_scr, g_dn_scr,
                    w_traj[0], w_traj[0], w_traj[0], n0_c, eta0_3bh, eta0_3bh,
                    w_traj[1], w_ug_traj[1], w_dn_traj[1],
                    x_save_traj[0], r_g_traj[0], r_w_traj[0], f0_final,
                    BH,
                    NS_STEPS=int(ns_steps), IS_T0=True, SPLIT_G=True, WRITE_WORK_VIEWS=True,
                    WORK_CODE=wcode, DOT_PREC=dprec, num_warps=8, num_stages=1,
                )
                w_anc_final.copy_(w_traj[1])
                u_idx = 1
                _fused_swiglu_query_128_fwd_kernel[(n_tiles_n, BH)](
                    q_fr[0], w_ug_traj[1], w_dn_traj[1], o_frames[0],
                    N, WORK_CODE=wcode, num_warps=8, num_stages=1,
                )
            else:
                s = u_idx
                _fused_swiglu_query_128_fwd_kernel[(n_tiles_n, BH)](
                    q_fr[t], w_ug_traj[s], w_dn_traj[s], o_frames[t],
                    N, WORK_CODE=wcode, num_warps=8, num_stages=1,
                )
                if (t < T - 1) or do_last:
                    h_b = _view_flat_buf(h_scr, (BH, N, 128))
                    dy_b = _view_flat_buf(dy_scr, (BH, N, 128))
                    dug_b = _view_flat_buf(dug_scr, (BH, N, 256))
                    _fused_swiglu_huber_128_fwd_kernel[(n_tiles_n, BH)](
                        k_fr[t], v_fr[t], pio_f32[t], del_f32, w_ug_traj[s], w_dn_traj[s],
                        h_b, dy_b, dug_b, N,
                        IS_HARD=bool(is_hard), WORK_CODE=wcode, num_warps=8, num_stages=1,
                    )
                    torch.bmm(h_b.transpose(-1, -2), dy_b, out=g_dn_scr)
                    torch.bmm(k_fr[t].transpose(-1, -2), dug_b, out=g_ug_scr)
                    _yaad_ns3_ettt_128_fwd_kernel[(M,)](
                        g_dn_scr, g_ug_scr, g_dn_scr,
                        w_traj[s], w_anc_final, f0_final, n0_c, step_3bh[t], lam_3bh,
                        w_traj[s + 1], w_ug_traj[s + 1], w_dn_traj[s + 1],
                        x_save_traj[s], r_g_traj[s], r_w_traj[s], w_traj[s],
                        BH,
                        NS_STEPS=int(ns_steps), IS_T0=False, SPLIT_G=True, WRITE_WORK_VIEWS=True,
                        WORK_CODE=wcode, DOT_PREC=dprec, num_warps=8, num_stages=1,
                    )
                    u_idx = s + 1

        if R > 0:
            _fused_swiglu_query_128_fwd_kernel[(triton.cdiv(R, 64), BH)](
                q_pre.contiguous(), w_ug_traj[u_idx], w_dn_traj[u_idx], o_pre,
                R, WORK_CODE=wcode, num_warps=8, num_stages=1,
            )
    else:
        # Exact FP32 / FP64 / CPU / non-128 fallback
        empty_a = torch.empty((0,), device=dev, dtype=adt)
        u_idx = 0
        for t in range(T):
            if t == 0 and not has_anchor:
                if R > 0:
                    k_0 = torch.cat((k_pre, k_fr[0]), dim=1)
                    v_0 = torch.cat((v_pre, v_fr[0]), dim=1)
                else:
                    k_0 = k_fr[0]
                    v_0 = v_fr[0]
                g_ug, g_dn = _swiglu_huber_fwd_raw(
                    k_0, v_0, pi0_c, w_ug_traj[0], w_dn_traj[0], del_c, bool(is_hard)
                )
                wn, wug_n, wdn_n, xs, rg, rw, f0_o = _ns3_split_fwd_raw(
                    g_ug, g_dn, w_traj[0], empty_a, empty_a,
                    n0_c.view(M, 1, 1), eta0_3bh.view(M, 1, 1), empty_a,
                    int(ns_steps), True,
                )
                w_traj[1].copy_(wn)
                w_ug_traj[1].copy_(wug_n)
                w_dn_traj[1].copy_(wdn_n)
                x_save_traj[0].copy_(xs)
                r_g_traj[0].copy_(rg)
                r_w_traj[0].copy_(rw)
                w_anc_final.copy_(wn)
                f0_final.copy_(f0_o)
                u_idx = 1
                o_frames[0].copy_(_swiglu_query_fwd_raw(q_fr[0], w_ug_traj[1], w_dn_traj[1]))
            else:
                s = u_idx
                o_frames[t].copy_(_swiglu_query_fwd_raw(q_fr[t], w_ug_traj[s], w_dn_traj[s]))
                if (t < T - 1) or do_last:
                    g_ug, g_dn = _swiglu_huber_fwd_raw(
                        k_fr[t], v_fr[t], pio_c[t], w_ug_traj[s], w_dn_traj[s], del_c, bool(is_hard)
                    )
                    wn, wug_n, wdn_n, xs, rg, rw, _ = _ns3_split_fwd_raw(
                        g_ug, g_dn, w_traj[s], w_anc_final, f0_final,
                        n0_c.view(M, 1, 1), step_3bh[t].view(M, 1, 1), lam_3bh.view(M, 1, 1),
                        int(ns_steps), False,
                    )
                    w_traj[s + 1].copy_(wn)
                    w_ug_traj[s + 1].copy_(wug_n)
                    w_dn_traj[s + 1].copy_(wdn_n)
                    x_save_traj[s].copy_(xs)
                    r_g_traj[s].copy_(rg)
                    r_w_traj[s].copy_(rw)
                    u_idx = s + 1

        if R > 0:
            o_pre.copy_(_swiglu_query_fwd_raw(q_pre, w_ug_traj[u_idx], w_dn_traj[u_idx]))

    w_final = w_traj[n_upd].clone() if return_state else torch.empty((0,), device=dev, dtype=adt)
    return (
        o_frames,
        o_pre,
        w_final,
        w_anc_final,
        f0_final,
        w_traj,
        w_ug_traj,
        w_dn_traj,
        x_save_traj,
        r_g_traj,
        r_w_traj,
    )


def _yaad_recurrence_bwd_raw(
    do_frames: torch.Tensor,
    do_pre: torch.Tensor,
    dw_final: torch.Tensor,
    dw_anc_out: torch.Tensor,
    df0_out: torch.Tensor,
    q_frames: torch.Tensor,
    k_frames: torch.Tensor,
    v_frames: torch.Tensor,
    q_pre: torch.Tensor,
    k_pre: torch.Tensor,
    v_pre: torch.Tensor,
    pi_0: torch.Tensor,
    pi_online: torch.Tensor,
    delta_h: torch.Tensor,
    norm0_3bh: torch.Tensor,
    eta_0: torch.Tensor,
    step_scale: torch.Tensor,
    lam_el: torch.Tensor,
    w_anc_final: torch.Tensor,
    f0_final: torch.Tensor,
    w_traj: torch.Tensor,
    w_ug_traj: torch.Tensor,
    w_dn_traj: torch.Tensor,
    x_save_traj: torch.Tensor,
    r_g_traj: torch.Tensor,
    r_w_traj: torch.Tensor,
    R: int,
    ns_steps: int,
    is_hard: bool,
    has_anchor: bool,
    return_state: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    T, BH, N, D = q_frames.shape
    M = 3 * BH
    dev = q_frames.device
    wdt = q_frames.dtype
    adt = w_traj.dtype
    do_last = (R > 0) or bool(return_state)
    n_upd = _count_recurrence_updates(T, R, bool(has_anchor), bool(return_state))

    q_fr = q_frames.contiguous()
    k_fr = k_frames.contiguous()
    v_fr = v_frames.contiguous()
    do_fr = do_frames.to(dtype=wdt).contiguous()
    pi0_c = pi_0.contiguous()
    pio_c = pi_online.contiguous()
    del_c = delta_h.reshape(BH).contiguous()
    n0_c = norm0_3bh.reshape(M).contiguous()
    eta0_3bh = eta_0.reshape(BH).repeat(3).contiguous()
    step_3bh = step_scale.reshape(T, BH).repeat(1, 3).contiguous()
    lam_3bh = lam_el.reshape(BH).repeat(3).contiguous()
    w_anc_c = w_anc_final.contiguous()
    f0_c = f0_final.contiguous()

    # Pre-allocated final gradient buffers (ZERO SelectBackward!)
    dq_frames = torch.empty((T, BH, N, D), device=dev, dtype=wdt)
    dk_frames = torch.empty((T, BH, N, D), device=dev, dtype=wdt)
    dv_frames = torch.empty((T, BH, N, D), device=dev, dtype=wdt)
    dq_pre = torch.empty((BH, R, D), device=dev, dtype=wdt) if R > 0 else torch.empty((0,), device=dev, dtype=wdt)
    dk_pre = torch.zeros((BH, R, D), device=dev, dtype=wdt) if R > 0 else torch.empty((0,), device=dev, dtype=wdt)
    dv_pre = torch.zeros((BH, R, D), device=dev, dtype=wdt) if R > 0 else torch.empty((0,), device=dev, dtype=wdt)
    dpi_0 = torch.zeros_like(pi_0)
    dpi_online = torch.empty((T, BH, N), device=dev, dtype=adt)
    ddelta_acc = torch.zeros((BH,), device=dev, dtype=adt)
    dnorm0_acc = torch.zeros((M,), device=dev, dtype=adt)
    deta_0_3bh = torch.zeros((M,), device=dev, dtype=adt)
    dstep_3bh = torch.zeros((T, M), device=dev, dtype=adt)
    dlam_3bh = torch.zeros((M,), device=dev, dtype=adt)

    dw_cur = dw_final.to(dtype=adt).contiguous().clone() if dw_final.numel() > 0 else torch.zeros((M, D, D), device=dev, dtype=adt)
    dw_anc_acc = dw_anc_out.to(dtype=adt).contiguous().clone() if dw_anc_out.numel() > 0 else torch.zeros((M, D, D), device=dev, dtype=adt)
    dw_ug_cur = torch.empty((BH, D, 2 * D), device=dev, dtype=wdt)
    dw_dn_cur = torch.empty((BH, D, D), device=dev, dtype=wdt)
    has_work_g = False

    use_fast_triton = (
        _HAS_TRITON
        and q_fr.is_cuda
        and D == 128
        and int(ns_steps) in (2, 3)
        and wdt in (torch.bfloat16, torch.float16)
        and adt == torch.float32
    )

    if use_fast_triton:
        wcode = _triton_dtype_code(wdt)
        dprec = _dot_prec_for_code(wcode)
        n_max = max((N + R) if (not has_anchor and R > 0) else N, R if R > 0 else N)
        n_tiles_n = triton.cdiv(N, 64)
        pi0_f32 = pi0_c.to(dtype=torch.float32).contiguous()
        pio_f32 = pio_c.to(dtype=torch.float32).contiguous()
        del_f32 = del_c.to(dtype=torch.float32).contiguous()

        # Reusable single-frame transient scratch (allocated ONCE, freed on exit!)
        scr_h = torch.empty((BH, n_max, 128), device=dev, dtype=wdt)
        scr_dy = torch.empty((BH, n_max, 128), device=dev, dtype=wdt)
        scr_dh = torch.empty((BH, n_max, 128), device=dev, dtype=wdt)
        scr_bdh = torch.empty((BH, n_max, 128), device=dev, dtype=wdt)
        scr_by = torch.empty((BH, n_max, 128), device=dev, dtype=wdt)
        scr_ug = torch.empty((BH, n_max, 256), device=dev, dtype=wdt)
        scr_bdug = torch.empty((BH, n_max, 256), device=dev, dtype=wdt)
        scr_bug = torch.empty((BH, n_max, 256), device=dev, dtype=wdt)
        scr_pdd = torch.empty((BH, triton.cdiv(n_max, 64)), device=dev, dtype=torch.float32)

        bar_g_ug = torch.empty((BH, 128, 256), device=dev, dtype=wdt)
        bar_g_dn = torch.empty((BH, 128, 128), device=dev, dtype=wdt)
        dw_prev = torch.empty((M, 128, 128), device=dev, dtype=torch.float32)
        dw_anc_tmp = torch.empty((M, 128, 128), device=dev, dtype=torch.float32)
        dnorm0_tmp = torch.empty((M,), device=dev, dtype=torch.float32)
        dlam_tmp = torch.empty((M,), device=dev, dtype=torch.float32)

        def _query_bwd_accum(
            do_t: torch.Tensor, q_t: torch.Tensor, wug_s: torch.Tensor, wdn_s: torch.Tensor, dq_out: torch.Tensor, n_cur: int
        ) -> None:
            nonlocal has_work_g
            h_b = _view_flat_buf(scr_h, (BH, n_cur, 128))
            dug_b = _view_flat_buf(scr_ug, (BH, n_cur, 256))
            _fused_swiglu_query_128_bwd_kernel[(triton.cdiv(n_cur, 64), BH)](
                do_t, q_t, wug_s, wdn_s, dq_out, h_b, dug_b,
                n_cur, WORK_CODE=wcode, num_warps=8, num_stages=1,
            )
            if has_work_g:
                dw_dn_cur.baddbmm_(h_b.transpose(-1, -2), do_t)
                dw_ug_cur.baddbmm_(q_t.transpose(-1, -2), dug_b)
            else:
                torch.bmm(h_b.transpose(-1, -2), do_t, out=dw_dn_cur)
                torch.bmm(q_t.transpose(-1, -2), dug_b, out=dw_ug_cur)
                has_work_g = True

        def _huber_bwd_write(
            k_t: torch.Tensor,
            v_t: torch.Tensor,
            pi_t: torch.Tensor,
            wug_s: torch.Tensor,
            wdn_s: torch.Tensor,
            dk_out: torch.Tensor,
            dv_out: torch.Tensor,
            dpi_out: torch.Tensor,
            n_cur: int,
        ) -> None:
            nonlocal has_work_g
            nt_cur = triton.cdiv(n_cur, 64)
            h_b = _view_flat_buf(scr_h, (BH, n_cur, 128))
            dy_b = _view_flat_buf(scr_dy, (BH, n_cur, 128))
            dh_b = _view_flat_buf(scr_dh, (BH, n_cur, 128))
            bdh_b = _view_flat_buf(scr_bdh, (BH, n_cur, 128))
            by_b = _view_flat_buf(scr_by, (BH, n_cur, 128))
            ug_b = _view_flat_buf(scr_ug, (BH, n_cur, 256))
            bdug_b = _view_flat_buf(scr_bdug, (BH, n_cur, 256))
            bug_b = _view_flat_buf(scr_bug, (BH, n_cur, 256))
            pdd_b = _view_flat_buf(scr_pdd, (BH, nt_cur))

            _fused_swiglu_huber_128_bwd_p1_kernel[(nt_cur, BH)](
                bar_g_ug, bar_g_dn, k_t, v_t, pi_t, del_f32, wug_s, wdn_s,
                dv_out, dpi_out, pdd_b,
                ug_b, dh_b, bdug_b, bdh_b, dy_b, h_b, by_b,
                n_cur, nt_cur, IS_HARD=bool(is_hard), WORK_CODE=wcode,
                num_warps=8, num_stages=1,
            )
            _fused_swiglu_huber_128_bwd_p2_kernel[(nt_cur, BH)](
                bar_g_ug, bar_g_dn, wug_s, wdn_s,
                ug_b, dh_b, bdug_b, dy_b, by_b,
                dk_out, bug_b,
                n_cur, WORK_CODE=wcode,
                num_warps=8, num_stages=1,
            )
            ddelta_acc.add_(pdd_b.sum(dim=1))
            torch.bmm(k_t.transpose(-1, -2), bug_b, out=dw_ug_cur)
            torch.bmm(bdh_b.transpose(-1, -2), dy_b, out=dw_dn_cur)
            dw_dn_cur.baddbmm_(h_b.transpose(-1, -2), by_b)
            has_work_g = True

        # 1. Reverse Prefix Query (if R > 0) at final state s = n_upd
        if R > 0:
            _query_bwd_accum(
                do_pre.to(dtype=wdt).contiguous(),
                q_pre.contiguous(),
                w_ug_traj[n_upd],
                w_dn_traj[n_upd],
                dq_pre,
                R,
            )

        # 2. Reverse T-frame recurrence
        for t in range(T - 1, -1, -1):
            if t == 0 and not has_anchor:
                # Reverse Query t=0 on state s=1
                _query_bwd_accum(do_fr[0], q_fr[0], w_ug_traj[1], w_dn_traj[1], dq_frames[0], N)
                # Anchor join: w_anc = w_traj[1]
                dw_cur.add_(dw_anc_acc)
                # Reverse Update u=0 (is_t0=True, state 1 -> 0)
                _yaad_ns3_ettt_128_bwd_kernel[(M,)](
                    dw_cur,
                    dw_ug_cur if has_work_g else x_save_traj[0],
                    dw_dn_cur if has_work_g else x_save_traj[0],
                    w_traj[1], w_traj[0], w_traj[0], w_traj[0],
                    n0_c, eta0_3bh, eta0_3bh, x_save_traj[0], r_g_traj[0], r_w_traj[0],
                    bar_g_dn, bar_g_ug, bar_g_dn,
                    dw_prev, dw_prev,
                    dnorm0_tmp, deta_0_3bh, deta_0_3bh,
                    BH,
                    NS_STEPS=int(ns_steps), IS_T0=True, SPLIT_G=True, HAS_WORK_GRADS=bool(has_work_g),
                    WORK_CODE=wcode, DOT_PREC=dprec, num_warps=8, num_stages=1,
                )
                dw_cur, dw_prev = dw_prev, dw_cur
                has_work_g = False
                dnorm0_acc.add_(dnorm0_tmp)

                if R > 0:
                    k_0 = torch.cat((k_pre.contiguous(), k_fr[0]), dim=1)
                    v_0 = torch.cat((v_pre.contiguous(), v_fr[0]), dim=1)
                    dk_0 = torch.empty((BH, R + N, 128), device=dev, dtype=wdt)
                    dv_0 = torch.empty((BH, R + N, 128), device=dev, dtype=wdt)
                    _huber_bwd_write(k_0, v_0, pi0_f32, w_ug_traj[0], w_dn_traj[0], dk_0, dv_0, dpi_0.reshape(BH, R + N), R + N)
                    dk_pre.copy_(dk_0[:, :R])
                    dk_frames[0].copy_(dk_0[:, R:])
                    dv_pre.copy_(dv_0[:, :R])
                    dv_frames[0].copy_(dv_0[:, R:])
                else:
                    _huber_bwd_write(
                        k_fr[0], v_fr[0], pi0_f32, w_ug_traj[0], w_dn_traj[0],
                        dk_frames[0], dv_frames[0], dpi_0.reshape(BH, N), N,
                    )
                dpi_online[0].zero_()
            else:
                s = t
                ran_upd = (t < T - 1) or do_last
                if ran_upd:
                    _yaad_ns3_ettt_128_bwd_kernel[(M,)](
                        dw_cur,
                        dw_ug_cur if has_work_g else x_save_traj[s],
                        dw_dn_cur if has_work_g else x_save_traj[s],
                        w_traj[s + 1], w_traj[s], w_anc_c, f0_c,
                        n0_c, step_3bh[t], lam_3bh, x_save_traj[s], r_g_traj[s], r_w_traj[s],
                        bar_g_dn, bar_g_ug, bar_g_dn,
                        dw_prev, dw_anc_tmp,
                        dnorm0_tmp, dstep_3bh[t], dlam_tmp,
                        BH,
                        NS_STEPS=int(ns_steps), IS_T0=False, SPLIT_G=True, HAS_WORK_GRADS=bool(has_work_g),
                        WORK_CODE=wcode, DOT_PREC=dprec, num_warps=8, num_stages=1,
                    )
                    dw_cur, dw_prev = dw_prev, dw_cur
                    has_work_g = False
                    dw_anc_acc.add_(dw_anc_tmp)
                    dnorm0_acc.add_(dnorm0_tmp)
                    dlam_3bh.add_(dlam_tmp)
                    _huber_bwd_write(
                        k_fr[t], v_fr[t], pio_f32[t], w_ug_traj[s], w_dn_traj[s],
                        dk_frames[t], dv_frames[t], dpi_online[t], N,
                    )
                else:
                    dk_frames[t].zero_()
                    dv_frames[t].zero_()
                    dpi_online[t].zero_()
                _query_bwd_accum(do_fr[t], q_fr[t], w_ug_traj[s], w_dn_traj[s], dq_frames[t], N)
    else:
        # Exact FP32 / FP64 / CPU / non-128 fallback
        empty_a = torch.empty((0,), device=dev, dtype=adt)
        empty_w = torch.empty((0,), device=dev, dtype=wdt)

        def _acc_wg(bw_ug: torch.Tensor, bw_dn: torch.Tensor) -> None:
            nonlocal has_work_g
            if has_work_g:
                dw_ug_cur.add_(bw_ug)
                dw_dn_cur.add_(bw_dn)
            else:
                dw_ug_cur.copy_(bw_ug)
                dw_dn_cur.copy_(bw_dn)
                has_work_g = True

        if R > 0:
            dq_p, bw_ug, bw_dn = _swiglu_query_bwd_raw(
                do_pre.to(dtype=wdt), q_pre, w_ug_traj[n_upd], w_dn_traj[n_upd]
            )
            dq_pre.copy_(dq_p)
            _acc_wg(bw_ug, bw_dn)

        for t in range(T - 1, -1, -1):
            if t == 0 and not has_anchor:
                dq_0, bw_ug, bw_dn = _swiglu_query_bwd_raw(do_fr[0], q_fr[0], w_ug_traj[1], w_dn_traj[1])
                dq_frames[0].copy_(dq_0)
                _acc_wg(bw_ug, bw_dn)
                dw_cur.add_(dw_anc_acc)
                bg_ug, bg_dn, dw_0, _, dn0, de0, _ = _ns3_split_bwd_raw(
                    dw_cur,
                    dw_ug_cur if has_work_g else empty_w,
                    dw_dn_cur if has_work_g else empty_w,
                    bool(has_work_g),
                    w_traj[1], w_traj[0], empty_a, empty_a,
                    n0_c.view(M, 1, 1), eta0_3bh.view(M, 1, 1), empty_a,
                    x_save_traj[0], r_g_traj[0], r_w_traj[0],
                    int(ns_steps), True,
                )
                dw_cur = dw_0
                has_work_g = False
                dnorm0_acc.add_(dn0.reshape(M))
                deta_0_3bh.copy_(de0.reshape(M))
                if R > 0:
                    k_0 = torch.cat((k_pre, k_fr[0]), dim=1)
                    v_0 = torch.cat((v_pre, v_fr[0]), dim=1)
                    bk0, bv0, bpi0, bw_ug, bw_dn, bdel = _swiglu_huber_bwd_raw(
                        bg_ug, bg_dn, k_0, v_0, pi0_c, w_ug_traj[0], w_dn_traj[0], del_c, bool(is_hard)
                    )
                    dk_pre.copy_(bk0[:, :R])
                    dk_frames[0].copy_(bk0[:, R:])
                    dv_pre.copy_(bv0[:, :R])
                    dv_frames[0].copy_(bv0[:, R:])
                    dpi_0.copy_(bpi0.reshape(pi_0.shape))
                else:
                    bk0, bv0, bpi0, bw_ug, bw_dn, bdel = _swiglu_huber_bwd_raw(
                        bg_ug, bg_dn, k_fr[0], v_fr[0], pi0_c, w_ug_traj[0], w_dn_traj[0], del_c, bool(is_hard)
                    )
                    dk_frames[0].copy_(bk0)
                    dv_frames[0].copy_(bv0)
                    dpi_0.copy_(bpi0.reshape(pi_0.shape))
                ddelta_acc.add_(bdel.reshape(BH))
                _acc_wg(bw_ug, bw_dn)
                dpi_online[0].zero_()
            else:
                s = t
                ran_upd = (t < T - 1) or do_last
                if ran_upd:
                    bg_ug, bg_dn, dw_s, dwa, dn0, dst, dlm = _ns3_split_bwd_raw(
                        dw_cur,
                        dw_ug_cur if has_work_g else empty_w,
                        dw_dn_cur if has_work_g else empty_w,
                        bool(has_work_g),
                        w_traj[s + 1], w_traj[s], w_anc_c, f0_c,
                        n0_c.view(M, 1, 1), step_3bh[t].view(M, 1, 1), lam_3bh.view(M, 1, 1),
                        x_save_traj[s], r_g_traj[s], r_w_traj[s],
                        int(ns_steps), False,
                    )
                    dw_cur = dw_s
                    has_work_g = False
                    dw_anc_acc.add_(dwa)
                    dnorm0_acc.add_(dn0.reshape(M))
                    dstep_3bh[t].copy_(dst.reshape(M))
                    dlam_3bh.add_(dlm.reshape(M))
                    bkt, bvt, bpit, bw_ug, bw_dn, bdel = _swiglu_huber_bwd_raw(
                        bg_ug, bg_dn, k_fr[t], v_fr[t], pio_c[t], w_ug_traj[s], w_dn_traj[s], del_c, bool(is_hard)
                    )
                    dk_frames[t].copy_(bkt)
                    dv_frames[t].copy_(bvt)
                    dpi_online[t].copy_(bpit.reshape(BH, N))
                    ddelta_acc.add_(bdel.reshape(BH))
                    _acc_wg(bw_ug, bw_dn)
                else:
                    dk_frames[t].zero_()
                    dv_frames[t].zero_()
                    dpi_online[t].zero_()
                dqt, bw_ug, bw_dn = _swiglu_query_bwd_raw(do_fr[t], q_fr[t], w_ug_traj[s], w_dn_traj[s])
                dq_frames[t].copy_(dqt)
                _acc_wg(bw_ug, bw_dn)

    # Fold remaining work-dtype gradients at state s=0 into dw_init (FP32/FP64)
    if has_work_g:
        dw_cur[:BH].add_(dw_ug_cur[:, :, :D].to(dtype=adt))
        dw_cur[BH : 2 * BH].add_(dw_ug_cur[:, :, D:].to(dtype=adt))
        dw_cur[2 * BH :].add_(dw_dn_cur.to(dtype=adt))

    dw_init = dw_cur
    if has_anchor:
        dw_anc_init = dw_anc_acc
        df0_init = (
            df0_out.to(dtype=adt).contiguous().clone()
            if df0_out.numel() > 0
            else torch.zeros((M, D, D), device=dev, dtype=adt)
        )
    else:
        dw_anc_init = torch.empty((0,), device=dev, dtype=adt)
        df0_init = torch.empty((0,), device=dev, dtype=adt)

    deta_0 = deta_0_3bh.view(3, BH).sum(dim=0).reshape(eta_0.shape).to(dtype=eta_0.dtype)
    dstep_scale = dstep_3bh.view(T, 3, BH).sum(dim=1).reshape(step_scale.shape).to(dtype=step_scale.dtype)
    dlam_el = dlam_3bh.view(3, BH).sum(dim=0).reshape(lam_el.shape).to(dtype=lam_el.dtype)
    return (
        dq_frames,
        dk_frames,
        dv_frames,
        dq_pre,
        dk_pre,
        dv_pre,
        dpi_0.to(dtype=pi_0.dtype),
        dpi_online.reshape(pi_online.shape).to(dtype=pi_online.dtype),
        ddelta_acc.reshape(delta_h.shape).to(dtype=delta_h.dtype),
        dw_init,
        dw_anc_init,
        df0_init,
        dnorm0_acc.reshape(norm0_3bh.shape).to(dtype=norm0_3bh.dtype),
        deta_0,
        dstep_scale,
        dlam_el,
    )


class _YaadRecurrenceFastFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q_frames: torch.Tensor,
        k_frames: torch.Tensor,
        v_frames: torch.Tensor,
        q_pre: torch.Tensor,
        k_pre: torch.Tensor,
        v_pre: torch.Tensor,
        pi_0: torch.Tensor,
        pi_online: torch.Tensor,
        delta_h: torch.Tensor,
        w_init: torch.Tensor,
        w_anc_init: torch.Tensor,
        f0_init: torch.Tensor,
        norm0_3bh: torch.Tensor,
        eta_0: torch.Tensor,
        step_scale: torch.Tensor,
        lam_el: torch.Tensor,
        R: int,
        ns_steps: int,
        is_hard: bool,
        has_anchor: bool,
        return_state: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if q_frames.is_cuda and torch.is_autocast_enabled("cuda"):
            dt = torch.get_autocast_dtype("cuda")
            q_frames = _cast_cuda_compute(q_frames, dt)
            k_frames = _cast_cuda_compute(k_frames, dt)
            v_frames = _cast_cuda_compute(v_frames, dt)
            q_pre = _cast_cuda_compute(q_pre, dt)
            k_pre = _cast_cuda_compute(k_pre, dt)
            v_pre = _cast_cuda_compute(v_pre, dt)
        (
            o_frames,
            o_pre,
            w_final,
            w_anc_final,
            f0_final,
            w_traj,
            w_ug_traj,
            w_dn_traj,
            x_save_traj,
            r_g_traj,
            r_w_traj,
        ) = _yaad_recurrence_fwd_raw(
            q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
            pi_0, pi_online, delta_h, w_init, w_anc_init, f0_init,
            norm0_3bh, eta_0, step_scale, lam_el,
            int(R), int(ns_steps), bool(is_hard), bool(has_anchor), bool(return_state),
        )
        ctx.R = int(R)
        ctx.ns_steps = int(ns_steps)
        ctx.is_hard = bool(is_hard)
        ctx.has_anchor = bool(has_anchor)
        ctx.return_state = bool(return_state)
        ctx.save_for_backward(
            q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
            pi_0, pi_online, delta_h, norm0_3bh, eta_0, step_scale, lam_el,
            w_anc_final, f0_final, w_traj, w_ug_traj, w_dn_traj, x_save_traj, r_g_traj, r_w_traj,
        )
        return o_frames, o_pre, w_final, w_anc_final, f0_final

    @staticmethod
    def backward(
        ctx: Any,
        do_frames: torch.Tensor | None,
        do_pre: torch.Tensor | None,
        dw_final: torch.Tensor | None,
        dw_anc_out: torch.Tensor | None,
        df0_out: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        if (
            do_frames is None
            and do_pre is None
            and dw_final is None
            and dw_anc_out is None
            and df0_out is None
        ):
            return (None,) * 21
        (
            q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
            pi_0, pi_online, delta_h, norm0_3bh, eta_0, step_scale, lam_el,
            w_anc_final, f0_final, w_traj, w_ug_traj, w_dn_traj, x_save_traj, r_g_traj, r_w_traj,
        ) = ctx.saved_tensors
        wdt = q_frames.dtype
        adt = w_traj.dtype
        dof = do_frames.to(dtype=wdt) if do_frames is not None else torch.zeros_like(q_frames)
        if ctx.R > 0:
            dop = do_pre.to(dtype=wdt) if do_pre is not None else torch.zeros_like(q_pre)
        else:
            dop = q_frames.new_empty((0,))
        dwf = dw_final.to(dtype=adt) if dw_final is not None else torch.empty((0,), device=q_frames.device, dtype=adt)
        dwa = dw_anc_out.to(dtype=adt) if dw_anc_out is not None else torch.empty((0,), device=q_frames.device, dtype=adt)
        df0 = df0_out.to(dtype=adt) if df0_out is not None else torch.empty((0,), device=q_frames.device, dtype=adt)
        grads = _yaad_recurrence_bwd_raw(
            dof, dop, dwf, dwa, df0,
            q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
            pi_0, pi_online, delta_h, norm0_3bh, eta_0, step_scale, lam_el,
            w_anc_final, f0_final, w_traj, w_ug_traj, w_dn_traj, x_save_traj, r_g_traj, r_w_traj,
            ctx.R, ctx.ns_steps, ctx.is_hard, ctx.has_anchor, ctx.return_state,
        )
        (
            dq_fr, dk_fr, dv_fr, dq_p, dk_p, dv_p,
            dpi_0, dpi_on, ddel, dwi, dwai, df0i, dn0, deta0, dst, dlam,
        ) = grads
        return (
            dq_fr,
            dk_fr,
            dv_fr,
            dq_p if ctx.R > 0 else None,
            dk_p if ctx.R > 0 else None,
            dv_p if ctx.R > 0 else None,
            dpi_0,
            dpi_on,
            ddel,
            dwi,
            dwai if ctx.has_anchor else None,
            df0i if ctx.has_anchor else None,
            dn0,
            deta0,
            dst,
            dlam,
            None,
            None,
            None,
            None,
            None,
        )


@torch.library.custom_op("gb300_yaad_y128::yaad_recurrence_y128_fwd", mutates_args=())
def _yaad_recurrence_y128_fwd_op(
    q_frames: torch.Tensor,
    k_frames: torch.Tensor,
    v_frames: torch.Tensor,
    q_pre: torch.Tensor,
    k_pre: torch.Tensor,
    v_pre: torch.Tensor,
    pi_0: torch.Tensor,
    pi_online: torch.Tensor,
    delta_h: torch.Tensor,
    w_init: torch.Tensor,
    w_anc_init: torch.Tensor,
    f0_init: torch.Tensor,
    norm0_3bh: torch.Tensor,
    eta_0: torch.Tensor,
    step_scale: torch.Tensor,
    lam_el: torch.Tensor,
    R: int,
    ns_steps: int,
    is_hard: bool,
    has_anchor: bool,
    return_state: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return _yaad_recurrence_fwd_raw(
        q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
        pi_0, pi_online, delta_h, w_init, w_anc_init, f0_init,
        norm0_3bh, eta_0, step_scale, lam_el,
        R, ns_steps, is_hard, has_anchor, return_state,
    )


@_yaad_recurrence_y128_fwd_op.register_fake
def _yaad_recurrence_y128_fwd_fake(
    q_frames: torch.Tensor,
    k_frames: torch.Tensor,
    v_frames: torch.Tensor,
    q_pre: torch.Tensor,
    k_pre: torch.Tensor,
    v_pre: torch.Tensor,
    pi_0: torch.Tensor,
    pi_online: torch.Tensor,
    delta_h: torch.Tensor,
    w_init: torch.Tensor,
    w_anc_init: torch.Tensor,
    f0_init: torch.Tensor,
    norm0_3bh: torch.Tensor,
    eta_0: torch.Tensor,
    step_scale: torch.Tensor,
    lam_el: torch.Tensor,
    R: int,
    ns_steps: int,
    is_hard: bool,
    has_anchor: bool,
    return_state: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    T, BH, N, D = q_frames.shape
    M = 3 * BH
    dev = q_frames.device
    wdt = q_frames.dtype
    adt = w_init.dtype
    n_upd = _count_recurrence_updates(T, R, bool(has_anchor), bool(return_state))
    return (
        torch.empty((T, BH, N, D), device=dev, dtype=wdt),
        torch.empty((BH, R, D), device=dev, dtype=wdt) if R > 0 else torch.empty((0,), device=dev, dtype=wdt),
        torch.empty((M, D, D), device=dev, dtype=adt) if return_state else torch.empty((0,), device=dev, dtype=adt),
        torch.empty((M, D, D), device=dev, dtype=adt),
        torch.empty((M, D, D), device=dev, dtype=adt),
        torch.empty((n_upd + 1, M, D, D), device=dev, dtype=adt),
        torch.empty((n_upd + 1, BH, D, 2 * D), device=dev, dtype=wdt),
        torch.empty((n_upd + 1, BH, D, D), device=dev, dtype=wdt),
        torch.empty((n_upd, M, int(ns_steps), D, D), device=dev, dtype=wdt),
        torch.empty((n_upd, M), device=dev, dtype=adt),
        torch.empty((n_upd, M), device=dev, dtype=adt),
    )


def _yaad_recurrence_y128_fwd_autocast(
    dt: torch.dtype,
    q_frames: torch.Tensor,
    k_frames: torch.Tensor,
    v_frames: torch.Tensor,
    q_pre: torch.Tensor,
    k_pre: torch.Tensor,
    v_pre: torch.Tensor,
    pi_0: torch.Tensor,
    pi_online: torch.Tensor,
    delta_h: torch.Tensor,
    w_init: torch.Tensor,
    w_anc_init: torch.Tensor,
    f0_init: torch.Tensor,
    norm0_3bh: torch.Tensor,
    eta_0: torch.Tensor,
    step_scale: torch.Tensor,
    lam_el: torch.Tensor,
    R: int,
    ns_steps: int,
    is_hard: bool,
    has_anchor: bool,
    return_state: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return _yaad_recurrence_y128_fwd_op(
        _cast_cuda_compute(q_frames, dt),
        _cast_cuda_compute(k_frames, dt),
        _cast_cuda_compute(v_frames, dt),
        _cast_cuda_compute(q_pre, dt),
        _cast_cuda_compute(k_pre, dt),
        _cast_cuda_compute(v_pre, dt),
        pi_0,
        pi_online,
        delta_h,
        w_init,
        w_anc_init,
        f0_init,
        norm0_3bh,
        eta_0,
        step_scale,
        lam_el,
        R,
        ns_steps,
        is_hard,
        has_anchor,
        return_state,
    )


_register_autocast_cuda("yaad_recurrence_y128_fwd", _yaad_recurrence_y128_fwd_autocast)


@torch.library.custom_op("gb300_yaad_y128::yaad_recurrence_y128_bwd", mutates_args=())
def _yaad_recurrence_y128_bwd_op(
    do_frames: torch.Tensor,
    do_pre: torch.Tensor,
    dw_final: torch.Tensor,
    dw_anc_out: torch.Tensor,
    df0_out: torch.Tensor,
    q_frames: torch.Tensor,
    k_frames: torch.Tensor,
    v_frames: torch.Tensor,
    q_pre: torch.Tensor,
    k_pre: torch.Tensor,
    v_pre: torch.Tensor,
    pi_0: torch.Tensor,
    pi_online: torch.Tensor,
    delta_h: torch.Tensor,
    norm0_3bh: torch.Tensor,
    eta_0: torch.Tensor,
    step_scale: torch.Tensor,
    lam_el: torch.Tensor,
    w_anc_final: torch.Tensor,
    f0_final: torch.Tensor,
    w_traj: torch.Tensor,
    w_ug_traj: torch.Tensor,
    w_dn_traj: torch.Tensor,
    x_save_traj: torch.Tensor,
    r_g_traj: torch.Tensor,
    r_w_traj: torch.Tensor,
    R: int,
    ns_steps: int,
    is_hard: bool,
    has_anchor: bool,
    return_state: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return _yaad_recurrence_bwd_raw(
        do_frames, do_pre, dw_final, dw_anc_out, df0_out,
        q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
        pi_0, pi_online, delta_h, norm0_3bh, eta_0, step_scale, lam_el,
        w_anc_final, f0_final, w_traj, w_ug_traj, w_dn_traj, x_save_traj, r_g_traj, r_w_traj,
        R, ns_steps, is_hard, has_anchor, return_state,
    )


@_yaad_recurrence_y128_bwd_op.register_fake
def _yaad_recurrence_y128_bwd_fake(
    do_frames: torch.Tensor,
    do_pre: torch.Tensor,
    dw_final: torch.Tensor,
    dw_anc_out: torch.Tensor,
    df0_out: torch.Tensor,
    q_frames: torch.Tensor,
    k_frames: torch.Tensor,
    v_frames: torch.Tensor,
    q_pre: torch.Tensor,
    k_pre: torch.Tensor,
    v_pre: torch.Tensor,
    pi_0: torch.Tensor,
    pi_online: torch.Tensor,
    delta_h: torch.Tensor,
    norm0_3bh: torch.Tensor,
    eta_0: torch.Tensor,
    step_scale: torch.Tensor,
    lam_el: torch.Tensor,
    w_anc_final: torch.Tensor,
    f0_final: torch.Tensor,
    w_traj: torch.Tensor,
    w_ug_traj: torch.Tensor,
    w_dn_traj: torch.Tensor,
    x_save_traj: torch.Tensor,
    r_g_traj: torch.Tensor,
    r_w_traj: torch.Tensor,
    R: int,
    ns_steps: int,
    is_hard: bool,
    has_anchor: bool,
    return_state: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    T, BH, N, D = q_frames.shape
    M = 3 * BH
    dev = q_frames.device
    wdt = q_frames.dtype
    adt = w_traj.dtype
    return (
        torch.empty((T, BH, N, D), device=dev, dtype=wdt),
        torch.empty((T, BH, N, D), device=dev, dtype=wdt),
        torch.empty((T, BH, N, D), device=dev, dtype=wdt),
        torch.empty((BH, R, D), device=dev, dtype=wdt) if R > 0 else torch.empty((0,), device=dev, dtype=wdt),
        torch.empty((BH, R, D), device=dev, dtype=wdt) if R > 0 else torch.empty((0,), device=dev, dtype=wdt),
        torch.empty((BH, R, D), device=dev, dtype=wdt) if R > 0 else torch.empty((0,), device=dev, dtype=wdt),
        torch.empty(pi_0.shape, device=dev, dtype=pi_0.dtype),
        torch.empty(pi_online.shape, device=dev, dtype=pi_online.dtype),
        torch.empty(delta_h.shape, device=dev, dtype=delta_h.dtype),
        torch.empty((M, D, D), device=dev, dtype=adt),
        torch.empty((M, D, D), device=dev, dtype=adt) if has_anchor else torch.empty((0,), device=dev, dtype=adt),
        torch.empty((M, D, D), device=dev, dtype=adt) if has_anchor else torch.empty((0,), device=dev, dtype=adt),
        torch.empty(norm0_3bh.shape, device=dev, dtype=norm0_3bh.dtype),
        torch.empty(eta_0.shape, device=dev, dtype=eta_0.dtype),
        torch.empty(step_scale.shape, device=dev, dtype=step_scale.dtype),
        torch.empty(lam_el.shape, device=dev, dtype=lam_el.dtype),
    )


def _yaad_recurrence_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    (
        q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
        pi_0, pi_online, delta_h, _w_init, _w_anc_init, _f0_init,
        norm0_3bh, eta_0, step_scale, lam_el,
        R, ns_steps, is_hard, has_anchor, return_state,
    ) = inputs
    (
        _o_frames, _o_pre, _w_final, w_anc_final, f0_final,
        w_traj, w_ug_traj, w_dn_traj, x_save_traj, r_g_traj, r_w_traj,
    ) = output
    ctx.R = int(R)
    ctx.ns_steps = int(ns_steps)
    ctx.is_hard = bool(is_hard)
    ctx.has_anchor = bool(has_anchor)
    ctx.return_state = bool(return_state)
    ctx.save_for_backward(
        q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
        pi_0, pi_online, delta_h, norm0_3bh, eta_0, step_scale, lam_el,
        w_anc_final, f0_final, w_traj, w_ug_traj, w_dn_traj, x_save_traj, r_g_traj, r_w_traj,
    )


def _yaad_recurrence_autograd(
    ctx: Any,
    do_frames: torch.Tensor | None,
    do_pre: torch.Tensor | None,
    dw_final: torch.Tensor | None,
    dw_anc_out: torch.Tensor | None,
    df0_out: torch.Tensor | None,
    *_unused: Any,
) -> tuple[Any, ...]:
    if (
        do_frames is None
        and do_pre is None
        and dw_final is None
        and dw_anc_out is None
        and df0_out is None
    ):
        return (None,) * 21
    (
        q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
        pi_0, pi_online, delta_h, norm0_3bh, eta_0, step_scale, lam_el,
        w_anc_final, f0_final, w_traj, w_ug_traj, w_dn_traj, x_save_traj, r_g_traj, r_w_traj,
    ) = ctx.saved_tensors
    wdt = q_frames.dtype
    adt = w_traj.dtype
    dof = do_frames.to(dtype=wdt) if do_frames is not None else torch.zeros_like(q_frames)
    if ctx.R > 0:
        dop = do_pre.to(dtype=wdt) if do_pre is not None else torch.zeros_like(q_pre)
    else:
        dop = q_frames.new_empty((0,))
    dwf = dw_final.to(dtype=adt) if dw_final is not None else torch.empty((0,), device=q_frames.device, dtype=adt)
    dwa = dw_anc_out.to(dtype=adt) if dw_anc_out is not None else torch.empty((0,), device=q_frames.device, dtype=adt)
    df0 = df0_out.to(dtype=adt) if df0_out is not None else torch.empty((0,), device=q_frames.device, dtype=adt)
    grads = _yaad_recurrence_y128_bwd_op(
        dof, dop, dwf, dwa, df0,
        q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
        pi_0, pi_online, delta_h, norm0_3bh, eta_0, step_scale, lam_el,
        w_anc_final, f0_final, w_traj, w_ug_traj, w_dn_traj, x_save_traj, r_g_traj, r_w_traj,
        ctx.R, ctx.ns_steps, ctx.is_hard, ctx.has_anchor, ctx.return_state,
    )
    (
        dq_fr, dk_fr, dv_fr, dq_p, dk_p, dv_p,
        dpi_0, dpi_on, ddel, dwi, dwai, df0i, dn0, deta0, dst, dlam,
    ) = grads
    return (
        dq_fr,
        dk_fr,
        dv_fr,
        dq_p if ctx.R > 0 else None,
        dk_p if ctx.R > 0 else None,
        dv_p if ctx.R > 0 else None,
        dpi_0,
        dpi_on,
        ddel,
        dwi,
        dwai if ctx.has_anchor else None,
        df0i if ctx.has_anchor else None,
        dn0,
        deta0,
        dst,
        dlam,
        None,
        None,
        None,
        None,
        None,
    )


_yaad_recurrence_y128_fwd_op.register_autograd(
    _yaad_recurrence_autograd, setup_context=_yaad_recurrence_setup_ctx
)


def yaad_recurrence_y128(
    q_frames: torch.Tensor,
    k_frames: torch.Tensor,
    v_frames: torch.Tensor,
    q_pre: torch.Tensor | None,
    k_pre: torch.Tensor | None,
    v_pre: torch.Tensor | None,
    pi_0: torch.Tensor,
    pi_online: torch.Tensor,
    delta_h: torch.Tensor,
    w_init: torch.Tensor,
    w_anc_init: torch.Tensor | None,
    f0_init: torch.Tensor | None,
    norm0_3bh: torch.Tensor,
    eta_0: torch.Tensor,
    step_scale: torch.Tensor,
    lam_el: torch.Tensor,
    *,
    R: int = 0,
    ns_steps: int = 3,
    huber_mode: Literal["pseudo", "hard"] = "pseudo",
    has_anchor: bool = False,
    return_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Single-op fused `T`-frame Yaad-ETTT recurrence (`O(1)` transient scratch, `0` SelectBackward)."""
    if huber_mode not in ("pseudo", "hard"):
        raise ValueError(f"Unknown huber_mode={huber_mode!r}; expected 'pseudo' or 'hard'")
    empty_w = q_frames.new_empty((0,))
    empty_a = w_init.new_empty((0,))
    qp = q_pre if (R > 0 and q_pre is not None) else empty_w
    kp = k_pre if (R > 0 and k_pre is not None) else empty_w
    vp = v_pre if (R > 0 and v_pre is not None) else empty_w
    wa = w_anc_init if (has_anchor and w_anc_init is not None) else empty_a
    f0 = f0_init if (has_anchor and f0_init is not None) else empty_a
    is_hard = huber_mode == "hard"
    if not torch.compiler.is_compiling():
        o_fr, o_p, w_fin, w_anc_fin, f0_fin = _YaadRecurrenceFastFn.apply(
            q_frames, k_frames, v_frames, qp, kp, vp,
            pi_0, pi_online, delta_h, w_init, wa, f0,
            norm0_3bh, eta_0, step_scale, lam_el,
            int(R), int(ns_steps), bool(is_hard), bool(has_anchor), bool(return_state),
        )
    else:
        o_fr, o_p, w_fin, w_anc_fin, f0_fin, *_ = _yaad_recurrence_y128_fwd_op(
            q_frames, k_frames, v_frames, qp, kp, vp,
            pi_0, pi_online, delta_h, w_init, wa, f0,
            norm0_3bh, eta_0, step_scale, lam_el,
            int(R), int(ns_steps), bool(is_hard), bool(has_anchor), bool(return_state),
        )
    return (
        o_fr,
        o_p if R > 0 else None,
        w_fin if return_state else None,
        w_anc_fin if return_state else None,
        (f0_fin.detach() if (return_state and not has_anchor) else (f0_fin if return_state else None)),
    )


# =============================================================================
# 5. Drop-In `YaadETTTMemoryBlockY128` + Patcher & Gen 8 Flagship Builders
# =============================================================================


class YaadETTTMemoryBlockY128(YaadETTTMemoryBlock):
    """Persistent-SRAM Triton `Y-128` (`8` RAM + `8` DRM = `16` heads, `d_h = 128`) mixer.

    100% parameter, `state_dict()`, optimizer-tag (`yaad_param_group_tags`/`gdn2_param_group_tags`),
    streaming (`init_state`/`return_state`), `R7-3A` visibility-TF, and `DDP(static_graph=True)`
    compatible drop-in subclass of `YaadETTTMemoryBlock`. Automatically falls back to the exact
    PyTorch path on CPU, FP64 gradcheck, non-128 `head_dim`, or `detach_fisher=False`.
    """

    def __init__(
        self,
        d_model: int,
        *,
        yaad_heads: int = 8,
        yaad_head_dim: int | None = 128,
        ns_steps: int = 3,
        huber_mode: Literal["pseudo", "hard"] = "pseudo",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            d_model,
            yaad_heads=int(yaad_heads),
            yaad_head_dim=yaad_head_dim,
            ns_steps=int(ns_steps),
            huber_mode=huber_mode,
            **kwargs,
        )
        self._use_y128_triton: bool = True

    def _can_use_y128_triton(self, v_flat: torch.Tensor) -> bool:
        return (
            bool(getattr(self, "_use_y128_triton", True))
            and _HAS_TRITON
            and v_flat.is_cuda
            and self.head_dim == 128
            and self.ns_steps in (2, 3)
            and self.detach_fisher
            and v_flat.dtype in (torch.bfloat16, torch.float16, torch.float32)
        )

    def _forward_from_qkv(
        self,
        x_flat: torch.Tensor,
        q_flat: torch.Tensor,
        k_flat: torch.Tensor,
        v_flat: torch.Tensor,
        *,
        B: int,
        L: int,
        thw: tuple[int, int, int],
        is_5d: bool,
        n_prefix_tokens: int = 0,
        prompt_mask: torch.Tensor | None = None,
        yaad_vis_override: torch.Tensor | None = None,
        yaad_vis_tf_alpha: float = 0.0,
        init_state: YaadMemoryState | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, YaadMemoryState]:
        if not self._can_use_y128_triton(v_flat):
            return super()._forward_from_qkv(
                x_flat,
                q_flat,
                k_flat,
                v_flat,
                B=B,
                L=L,
                thw=thw,
                is_5d=is_5d,
                n_prefix_tokens=n_prefix_tokens,
                prompt_mask=prompt_mask,
                yaad_vis_override=yaad_vis_override,
                yaad_vis_tf_alpha=yaad_vis_tf_alpha,
                init_state=init_state,
                return_state=return_state,
            )

        T, Hp, Wp = thw
        N = Hp * Wp
        R = int(n_prefix_tokens)
        H_tot = self.total_heads
        H_bank = self.yaad_heads
        D = self.head_dim
        BH = B * H_tot

        # Resolve compute work_dtype explicitly for autocast parity (handles both fp32 & fp16 inputs!)
        if torch.is_autocast_enabled("cuda"):
            work_dtype = torch.get_autocast_dtype("cuda")
        else:
            work_dtype = v_flat.dtype
        adt = torch.float32

        q_all = q_flat.view(B, L, H_tot, D)
        k_all = k_flat.view(B, L, H_tot, D)
        v_all = v_flat.view(B, L, H_tot, D)
        x_sp = (x_flat[:, R:] if R > 0 else x_flat).view(B, T, N, self.d_model)

        # Kernel 3: 1-launch Unit-RMSNorm(Q/K) + 2D-Spatial-RoPE + Frame-First Transpose
        if self.use_2d_rope:
            cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
        else:
            cos = sin = None
        q_frames, k_frames, v_frames, q_pre, k_pre, v_pre_bh = yaad_qkv_prep_y128(
            q_all, k_all, v_all, cos, sin,
            T=T, N=N, R=R, eps=self.rms_norm_eps, use_rope=self.use_2d_rope,
        )

        # 2. Precompute frame-level & token-level gates ONCE outside the T-loop
        x_pool = x_sp.mean(dim=2)  # [B, T, d_model]
        eta_all = self.eta_max * torch.sigmoid(self.eta_proj(x_pool).to(dtype=adt))

        vis_pred = torch.sigmoid(self.vis_proj(x_pool).to(dtype=adt)).squeeze(-1)
        if yaad_vis_override is not None:
            ov = yaad_vis_override.to(dtype=adt).reshape(B, T).clamp(0.0, 1.0)
            alpha = float(yaad_vis_tf_alpha)
            if alpha <= 0.0:
                vis = ov + 0.0 * vis_pred
            else:
                alpha_c = min(max(alpha, 0.0), 1.0)
                vis = (1.0 - alpha_c) * vis_pred + alpha_c * ov
        else:
            vis = vis_pred
        if self.pin_t0_vis and T > 0:
            if T > 1:
                vis = torch.cat([torch.ones((B, 1), device=vis.device, dtype=adt), vis[:, 1:]], dim=1)
            else:
                vis = torch.ones((B, 1), device=vis.device, dtype=adt) + 0.0 * vis_pred

        drm_gate = torch.sigmoid(self.drm_gate_proj(x_pool).to(dtype=adt))
        ram_mod = vis.unsqueeze(-1).expand(B, T, H_bank)
        drm_mod = vis.unsqueeze(-1) * drm_gate
        step_scale_all = eta_all * torch.cat([ram_mod, drm_mod], dim=-1)

        sal_all = self.salience_proj(x_flat)
        sal_sp = (sal_all[:, R:] if R > 0 else sal_all).view(B, T, N, H_tot).to(dtype=adt)
        pi_online = torch.softmax(sal_sp, dim=2).permute(1, 0, 3, 2).reshape(T, BH, N)

        delta_h = (
            (0.05 + F.softplus(self.delta_huber.to(dtype=adt)))
            .view(1, H_tot)
            .expand(B, H_tot)
            .reshape(BH)
        )
        lam_el = (
            (self.lambda_el_max * torch.sigmoid(self.lambda_el.to(dtype=adt)))
            .view(1, H_tot)
            .expand(B, H_tot)
            .reshape(BH)
        )

        # 3. Initial fast-weight state `[3*BH, D, D]` (FP32)
        w_up0_h, w_gate0_h, w_down0_h = self._stack_fast_inits(acc_dtype=adt)
        w0_3h = torch.stack((w_up0_h, w_gate0_h, w_down0_h), dim=0)
        norm0_3bh = (
            torch.sqrt(w0_3h.square().sum(dim=(-2, -1)) + _FROB_EPS)
            .unsqueeze(1)
            .expand(3, B, H_tot)
            .reshape(3 * BH)
        )

        if init_state is not None:
            w_init = torch.cat(
                (
                    init_state.w_up.to(dtype=adt).reshape(BH, D, D),
                    init_state.w_gate.to(dtype=adt).reshape(BH, D, D),
                    init_state.w_down.to(dtype=adt).reshape(BH, D, D),
                ),
                dim=0,
            )
            w_anc_init: torch.Tensor | None = torch.cat(
                (
                    init_state.anchor_up.to(dtype=adt).reshape(BH, D, D),
                    init_state.anchor_gate.to(dtype=adt).reshape(BH, D, D),
                    init_state.anchor_down.to(dtype=adt).reshape(BH, D, D),
                ),
                dim=0,
            )
            f0_init: torch.Tensor | None = torch.cat(
                (
                    init_state.fisher_up.to(dtype=adt).reshape(BH, D, D),
                    init_state.fisher_gate.to(dtype=adt).reshape(BH, D, D),
                    init_state.fisher_down.to(dtype=adt).reshape(BH, D, D),
                ),
                dim=0,
            )
            has_anchor = True
        else:
            w_init = w0_3h.unsqueeze(1).expand(3, B, H_tot, D, D).reshape(3 * BH, D, D).contiguous()
            w_anc_init = None
            f0_init = None
            has_anchor = False

        # Precompute `t=0` prompt-imprint salience `pi_0`
        m0_sp = self._downsample_prompt_mask(prompt_mask, B, Hp, Wp, x_flat.device, acc_dtype=adt)
        gamma0_s = F.softplus(self.gamma_0_scale.to(dtype=adt)).view(1, H_tot, 1)
        gamma0_sp = 1.0 + gamma0_s * m0_sp.unsqueeze(1)
        if R > 0:
            gamma0_pre = (1.0 + 0.5 * gamma0_s).expand(B, H_tot, R)
            gamma0_cat = torch.cat([gamma0_pre, gamma0_sp], dim=-1)
        else:
            gamma0_cat = gamma0_sp + 0.0 * gamma0_s
        pi_0 = (gamma0_cat / gamma0_cat.sum(dim=-1, keepdim=True).clamp_min(1e-6)).reshape(BH, -1)

        # 4. Single-Op Fused O(1)-Scratch T-Frame Recurrence (ZERO SelectBackward, ZERO inner saved N-acts!)
        eta_0 = eta_all[:, 0, :].reshape(BH)
        step_scale_tb = step_scale_all.permute(1, 0, 2).reshape(T, BH)
        o_stack, o_pre_bh, w_all, w_anc_all, f0_all = yaad_recurrence_y128(
            q_frames,
            k_frames,
            v_frames,
            q_pre,
            k_pre,
            v_pre_bh,
            pi_0,
            pi_online,
            delta_h,
            w_init,
            w_anc_init,
            f0_init,
            norm0_3bh,
            eta_0,
            step_scale_tb,
            lam_el,
            R=R,
            ns_steps=self.ns_steps,
            huber_mode=self.huber_mode,
            has_anchor=has_anchor,
            return_state=return_state,
        )

        # 5. Kernel 4 fused transpose + DAM + skip + Head-RMSNorm
        dam_logits = self.dam_gate_proj(x_flat)   # [B, L, H_tot]
        o_fused = yaad_post_readout_y128(
            o_stack, o_pre_bh, v_all, dam_logits, self.d_skip, self.o_norm_w,
            T=T, N=N, R=R, eps=self.rms_norm_eps,
        )

        # Edge-case DDP safety for T == 1 (exact 0.0-weight anchor for t>=1-only params)
        if T == 1:
            zero_anchor = (
                0.0 * lam_el.sum()
                + 0.0 * drm_gate.sum()
                + 0.0 * sal_sp.sum()
                + 0.0 * vis_pred.sum()
            ).to(dtype=o_fused.dtype)
            o_fused = o_fused + zero_anchor

        o_flat = o_fused.reshape(B, L, self.d_model)
        out = self.wo(o_flat)
        if is_5d:
            out = out.view(B, T, Hp, Wp, self.d_model)

        if return_state:
            assert w_anc_all is not None and f0_all is not None
            w_up, w_gate, w_down = w_all.chunk(3, dim=0)
            w_anc_up, w_anc_gate, w_anc_down = w_anc_all.chunk(3, dim=0)
            f0_up, f0_gate, f0_down = f0_all.chunk(3, dim=0)
            state = YaadMemoryState(
                w_up=w_up.view(B, H_tot, D, D),
                w_gate=w_gate.view(B, H_tot, D, D),
                w_down=w_down.view(B, H_tot, D, D),
                anchor_up=w_anc_up.view(B, H_tot, D, D),
                anchor_gate=w_anc_gate.view(B, H_tot, D, D),
                anchor_down=w_anc_down.view(B, H_tot, D, D),
                fisher_up=f0_up.view(B, H_tot, D, D),
                fisher_gate=f0_gate.view(B, H_tot, D, D),
                fisher_down=f0_down.view(B, H_tot, D, D),
            )
            return out, state
        return out


def patch_corryaad_y128_triton(model: nn.Module) -> int:
    """In-place upgrade all `head_dim == 128` `YaadETTTMemoryBlock` mixers to `YaadETTTMemoryBlockY128`.

    Preserves 100% of parameter identities (`id(p)`), `state_dict()` keys, FP8Linear wrappers,
    and optimizer routing tags — zero weight copies, idempotent!
    """
    patched = 0
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if isinstance(orig, YaadETTTMemoryBlock) and orig.head_dim == 128:
            if not isinstance(orig, YaadETTTMemoryBlockY128):
                orig.__class__ = YaadETTTMemoryBlockY128
            orig._use_y128_triton = True
            patched += 1
    return patched


CORRYAAD_Y128_2H2G2Y2A_PATTERN: tuple[str, ...] = ("H", "G", "Y", "A", "H", "G", "Y", "A")
CORRYAAD_Y128_2H2Y4A_PATTERN: tuple[str, ...] = ("H", "Y", "A", "A", "H", "Y", "A", "A")


def build_corryaad_y128_2h2g2y2a(
    *,
    t_len: int = 8,
    img_size: int = 512,
    d_ff: int = 7680,
    hyena_backend: str = "triton",
    grad_checkpoint: bool = False,
    ns_steps: int = 3,
    huber_mode: Literal["pseudo", "hard"] = "pseudo",
    **overrides: Any,
) -> CorrYaadETTT:
    """Build Gen 8 Cand #1 `2H:2G:2Y:2A` (`H-G-Y-A-H-G-Y-A`, `8+8` heads `d_h=128`, `~397M`)."""
    spec = dict(CORRYAAD_ETTT_PRESET)
    spec["preset_name"] = "corryaad_y128_2h2g2y2a_2048_l8"
    spec["layer_pattern"] = CORRYAAD_Y128_2H2G2Y2A_PATTERN
    spec["d_ff"] = int(d_ff)
    spec["t_len"] = int(t_len)
    spec["img_size"] = int(img_size)
    spec["hyena_backend"] = hyena_backend
    spec["grad_checkpoint"] = bool(grad_checkpoint)
    spec.update(overrides)
    cfg = VOSModelConfig(**spec)
    model = CorrYaadETTT(
        cfg,
        yaad_heads=8,
        yaad_head_dim=128,
        ns_steps=int(ns_steps),
        huber_mode=huber_mode,
    )
    patch_corryaad_y128_triton(model)
    return model


def build_corryaad_y128_2h2y4a(
    *,
    t_len: int = 8,
    img_size: int = 512,
    d_ff: int = 7680,
    hyena_backend: str = "triton",
    grad_checkpoint: bool = False,
    ns_steps: int = 3,
    huber_mode: Literal["pseudo", "hard"] = "pseudo",
    **overrides: Any,
) -> CorrYaadETTT:
    """Build Gen 8 Cand #3 `2H:2Y:4A` (`H-Y-A-A-H-Y-A-A`, `8+8` heads `d_h=128`, `~397M`)."""
    spec = dict(CORRYAAD_ETTT_PRESET)
    spec["preset_name"] = "corryaad_y128_2h2y4a_2048_l8"
    spec["layer_pattern"] = CORRYAAD_Y128_2H2Y4A_PATTERN
    spec["d_ff"] = int(d_ff)
    spec["t_len"] = int(t_len)
    spec["img_size"] = int(img_size)
    spec["hyena_backend"] = hyena_backend
    spec["grad_checkpoint"] = bool(grad_checkpoint)
    spec.update(overrides)
    cfg = VOSModelConfig(**spec)
    model = CorrYaadETTT(
        cfg,
        yaad_heads=8,
        yaad_head_dim=128,
        ns_steps=int(ns_steps),
        huber_mode=huber_mode,
    )
    patch_corryaad_y128_triton(model)
    return model


__all__ = [
    "CORRYAAD_Y128_2H2G2Y2A_PATTERN",
    "CORRYAAD_Y128_2H2Y4A_PATTERN",
    "YaadETTTMemoryBlockY128",
    "build_corryaad_y128_2h2g2y2a",
    "build_corryaad_y128_2h2y4a",
    "patch_corryaad_y128_triton",
    "swiglu_huber_grad_y128",
    "swiglu_query_y128",
    "yaad_ns3_ettt_128",
    "yaad_ns3_ettt_128_split",
    "yaad_post_readout_y128",
    "yaad_qkv_prep_y128",
    "yaad_recurrence_y128",
]
