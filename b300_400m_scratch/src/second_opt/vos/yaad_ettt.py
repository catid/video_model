"""Persistent SRAM Triton-Fused `CorrYaad-ETTT` (`Y-128`, Gen 8 Native Drop-In).

Implements Generation 8 Persistent SRAM Triton 3.9 `YaadETTTMemoryBlock` (`docs/gen8_yaad_and_s10_kernel_feasibility.md`
§1.3-1.5) with 100% mathematical parity to the reference MIRAS-Yaad + ETTT specification:

  1. **1-Launch Persistent SRAM `FrobNorm + NS-3 + ETTT + FrobPreserve` (`D == 128`):**
     - `second_opt::yaad_ns3_ettt_128_fwd_v1` & `second_opt::yaad_ns3_ettt_128_bwd_v1`
     - 1 CTA per matrix `m in [0..M-1]` (`M = 3 * B * H_tot`, `num_warps=8`, `<= 64 KB` SMEM,
       `0` register spills): loads `G_m [128,128]` once, computes zero-safe `r_g = sqrt(||G||_F^2 + eps)`,
       optional detached `t=0` diagonal Fisher `F_0 in [0.1, 2.0]`, runs all `NS_STEPS` (`3` or `2`)
       Jordan-Quintic Newton-Schulz iterations (`a=3.4445, b=-4.7750, c=2.0315`) in SRAM saving compact
       `X_save [M, NS_STEPS, 128, 128]`, and fuses ETTT elastic pull + exact Frobenius norm preservation.
     - Backward: 1 CTA per matrix `m`, exact 4-GEMM symmetric `NS` adjoint (`S_B = dB + dB^T`,
       `P = S_B A`, `S_A = b S_B + c (P + P^T)`, `dX <- a dX + B dX + S_A X`) + exact ETTT,
       Frobenius preservation, and zero-safe Frobenius normalization adjoints.
     - Clean PyTorch fallback for `D != 128`, CPU, FP64 gradcheck, or `detach_fisher=False`.

  2. **Zero-Cat Recompute-Backward `SwiGLU + Pseudo-Huber` Custom Ops (`~0.25 GiB/blk`):**
     - `second_opt::yaad_swiglu_query_v1_{fwd,bwd}`, `second_opt::yaad_swiglu_huber_v1_{fwd,bwd}`,
       `second_opt::yaad_swiglu_query_huber_v1_{fwd,bwd}`.
     - Packed `[BH, D, 3*D]` fast-weight / gradient layout (`W_ug = W[:, :, :2D]`, `W_dn = W[:, :, 2D:]`)
       + fused Triton `_swiglu_act_kernel`, `_huber_weighted_dy_kernel`, `_swiglu_dug_packed_kernel`
       eliminate ALL `torch.cat((w_up, w_gate))`, `torch.cat((du, dg))`, and `torch.cat((g_up, g_gate, g_down))`.
     - Saves ZERO `[BH, N, D]` or `[BH, N, 2D]` intermediates across frames, recomputing single-frame
       transient activations during outer-BPTT backward with exact overflow-proof Pseudo-Huber 2nd
       derivatives `(delta / hypot(r, delta))^3`, `(r / hypot(r, delta))^3` and SiLU 2nd derivative.

  3. **Fused Zero-Atomic Invertible `QKV Prep` & `DAM + Skip + Head-RMSNorm`:**
     - `second_opt::yaad_qkv_prep_v1_{fwd,bwd}`: unit-RMSNorm + 2D-Spatial-RoPE + frame-first transpose
       in 1 launch; backward inverts orthogonal RoPE + unit-RMSNorm directly from `q_frames`/`k_frames`
       without saving `q_flat`, `k_flat`, or `v_flat` (`-384 MiB` VRAM saved!).
     - `second_opt::yaad_post_readout_v1_{fwd,bwd}`: fuses `[T, BH, N, D] -> [B, L, H_tot, D]` transpose,
       `2 * sigmoid(dam_logits) * o_mem + d_skip * v`, and per-head `RMSNorm(o_norm_w)` in 1 launch.

  4. **Native Gen 8 `VOSHybridBlock` / `DDP(static_graph=True)` / `NorOKLS` Contract:**
     - ZERO `YaadCUDAGraph`, ZERO persistent global scratch, public `torch.library.Library("second_opt", "IMPL")`
       `AutocastCUDA` registrations only, 100% finite non-None grads across all params, and automatic
       `yaad_param_group_tags` (`gdn2_param_group_tags` alias) routing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.attention_3d import _RoPECacheMixin, apply_3d_rope_pytorch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


_NS_A: float = 3.4445
_NS_B: float = -4.7750
_NS_C: float = 2.0315

_HUBER_PSEUDO: int = 0
_HUBER_HARD: int = 1


def _huber_mode_to_int(mode: str) -> int:
    if mode == "pseudo":
        return _HUBER_PSEUDO
    if mode == "hard":
        return _HUBER_HARD
    raise ValueError(f"Unknown huber mode={mode!r}; expected 'pseudo' or 'hard'")


# =============================================================================
# 1. Exact PyTorch Mathematical Primitives & Fallbacks
# =============================================================================


@dataclass
class YaadMemoryState:
    """Constant `O(1)` recurrent fast-weight memory state for streaming long-horizon VOS.

    Holds FP32 `[B, H_tot, D, D]` current weights `W_cur`, frozen `t=0` prompt anchor
    `W_anchor`, and detached diagonal Fisher salience `F_0 in [0.1, 2.0]` for all 3 SwiGLU
    matrices (`up`, `gate`, `down`).
    """

    w_up: torch.Tensor
    w_gate: torch.Tensor
    w_down: torch.Tensor
    anchor_up: torch.Tensor
    anchor_gate: torch.Tensor
    anchor_down: torch.Tensor
    fisher_up: torch.Tensor
    fisher_gate: torch.Tensor
    fisher_down: torch.Tensor


def _inv_sigmoid(y: float) -> float:
    y_c = min(max(float(y), 1e-5), 1.0 - 1e-5)
    return math.log(y_c / (1.0 - y_c))


def _inv_softplus(y: float) -> float:
    y_c = max(float(y), 1e-5)
    if y_c > 20.0:
        return y_c
    return math.log(math.expm1(y_c))


def _init_orthogonal_heads_(param: nn.Parameter, gain: float = 1.0) -> None:
    """Initialize 3D `[H, D, D]` fast-weight parameter with per-head orthogonal matrices."""
    if param.device.type == "meta":
        return
    with torch.no_grad():
        H, D1, D2 = param.shape
        for h in range(H):
            mat = torch.empty((D1, D2), device="cpu", dtype=torch.float32)
            nn.init.orthogonal_(mat, gain=float(gain))
            param[h].copy_(mat.to(device=param.device, dtype=param.dtype))


def _acc_dtype(t: torch.Tensor) -> torch.dtype:
    """High-precision accumulation dtype: FP32 for BF16/FP16/FP32, FP64 preserved for gradcheck."""
    return torch.float64 if t.dtype == torch.float64 else torch.float32


def _rms_norm_unit(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free unit-RMS normalization along last dim (preserves `O(1)` SwiGLU scale)."""
    xf = x.to(dtype=_acc_dtype(x))
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps))
    return (xf * rstd).to(dtype=x.dtype)


def yaad_huber_residual(
    pred: torch.Tensor,
    target: torch.Tensor,
    delta: torch.Tensor,
    *,
    mode: Literal["pseudo", "hard"] = "pseudo",
) -> torch.Tensor:
    """Compute MIRAS-Yaad Huber-clipped residual derivative `dH_delta(pred - target)/d(pred)`."""
    adt = _acc_dtype(pred)
    r = pred.to(dtype=adt) - target.to(dtype=adt)
    d = delta.to(dtype=adt).clamp_min(1e-4)
    if mode == "hard":
        return torch.minimum(torch.maximum(r, -d), d)
    if mode == "pseudo":
        denom = torch.hypot(r, d).clamp_min(1e-6)
        return (r / denom) * d
    raise ValueError(f"Unknown huber mode={mode!r}; expected 'pseudo' or 'hard'")


def swiglu_fast_forward(
    x: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Batched SwiGLU fast-weight forward: `M_W(X) = ((X W_up) * SiLU(X W_gate)) W_down`."""
    w_ug = torch.cat((w_up, w_gate), dim=-1)
    u, g = torch.bmm(x, w_ug).chunk(2, dim=-1)
    h = u * F.silu(g)
    return torch.bmm(h, w_down)


def swiglu_huber_analytical_grad(
    k: torch.Tensor,
    v: torch.Tensor,
    pi: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor,
    w_down: torch.Tensor,
    delta: torch.Tensor,
    *,
    huber_mode: Literal["pseudo", "hard"] = "pseudo",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact analytical inner gradient of weighted Huber loss wrt `(W_up, W_gate, W_down)`."""
    work_dtype = k.dtype
    adt = _acc_dtype(k)
    w_ug = torch.cat((w_up, w_gate), dim=-1)
    u, g = torch.bmm(k, w_ug).chunk(2, dim=-1)
    g_acc = g.to(dtype=adt)
    sig_g = torch.sigmoid(g_acc)
    s = (g_acc * sig_g).to(dtype=work_dtype)
    h = u * s
    y = torch.bmm(h, w_down)

    g_huber = yaad_huber_residual(y, v, delta, mode=huber_mode)
    dy = (pi.to(dtype=adt) * g_huber).to(dtype=work_dtype)

    dw_down = torch.bmm(h.transpose(-1, -2), dy)
    dh = torch.bmm(dy, w_down.transpose(-1, -2))
    du = dh * s
    ds_acc = dh.to(dtype=adt) * u.to(dtype=adt)
    dg = (ds_acc * sig_g * (1.0 + g_acc * (1.0 - sig_g))).to(dtype=work_dtype)

    dug = torch.cat((du, dg), dim=-1)
    dw_up, dw_gate = torch.bmm(k.transpose(-1, -2), dug).chunk(2, dim=-1)
    return dw_up, dw_gate, dw_down


def newton_schulz_3_batched(
    g_stacked: torch.Tensor,
    *,
    steps: int = 3,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Zero-safe Jordan-Quintic Newton-Schulz orthogonalization on `[M, D, D]` matrices."""
    work_dtype = g_stacked.dtype
    adt = _acc_dtype(g_stacked)
    g_acc = g_stacked.to(dtype=adt)
    frob = torch.sqrt(g_acc.square().sum(dim=(-2, -1), keepdim=True) + float(eps))
    x = (g_acc / frob).to(dtype=work_dtype)

    a, b, c = _NS_A, _NS_B, _NS_C
    for _ in range(int(steps)):
        a_mat = torch.bmm(x, x.transpose(-1, -2))
        b_mat = b * a_mat + c * torch.bmm(a_mat, a_mat)
        x = a * x + torch.bmm(b_mat, x)
    return x


def _frobenius_preserve(
    w_tilde: torch.Tensor,
    norm_target: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Preserve exact per-head Frobenius norm `||W_{t+1}||_F == ||W^(0)||_F` in FP32/FP64."""
    cur_norm = torch.sqrt(w_tilde.square().sum(dim=(-2, -1), keepdim=True) + float(eps))
    return w_tilde * (norm_target / cur_norm)


def _compute_diagonal_fisher(
    g_up: torch.Tensor,
    g_gate: torch.Tensor,
    g_down: torch.Tensor,
    *,
    f_min: float = 0.1,
    f_max: float = 2.0,
    detach: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ETTT diagonal Fisher salience `F_0 in [0.1, 2.0]` from `t=0` grads."""
    adt = _acc_dtype(g_up)
    out: list[torch.Tensor] = []
    for g in (g_up, g_gate, g_down):
        g_src = g.detach() if detach else g
        g_sq = g_src.to(dtype=adt).square()
        g_mean = g_sq.mean(dim=(-2, -1), keepdim=True)
        ratio = (g_sq / g_mean.clamp_min(1e-12)).clamp(float(f_min), float(f_max))
        f0 = torch.where(g_mean > 1e-12, ratio, torch.ones_like(g_sq))
        out.append(f0)
    return out[0], out[1], out[2]


def _unpack_3d_to_m(t: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Convert `[BH, D, 3*D]` packed layout -> `[3*BH, D, D]` (no-op if already `[M, D, D]`)."""
    D = int(t.shape[-2])
    if t.shape[-1] == 3 * D:
        BH = int(t.shape[0])
        out = torch.cat((t[:, :, :D], t[:, :, D : 2 * D], t[:, :, 2 * D :]), dim=0)
        assert out.shape == (3 * BH, D, D)
        return out, True
    return t, False


def _pack_m_to_3d(t: torch.Tensor, was_packed: bool) -> torch.Tensor:
    if not was_packed:
        return t
    u, g, d = t.chunk(3, dim=0)
    return torch.cat((u, g, d), dim=-1)


def yaad_ns3_ettt_pytorch(
    G: torch.Tensor,
    W_t: torch.Tensor,
    W_anc: torch.Tensor | None,
    F0: torch.Tensor | None,
    step: torch.Tensor,
    lam: torch.Tensor | None,
    norm0: torch.Tensor,
    *,
    eps: float = 1e-12,
    is_t0: bool = False,
    ns_steps: int = 3,
    detach_fisher: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact PyTorch reference for `FrobNorm + NS + ETTT + FrobPreserve` (any `D`, CPU/CUDA/FP64).

    Supports both standard `[M, D, D]` and packed `[BH, D, 3*D]` (`M = 3 * BH`) layouts.
    Returns `(W_next, F0_out)` where `F0_out` is `[M, D, D]` when `is_t0=True` else `None`.
    """
    G_m, packed = _unpack_3d_to_m(G)
    Wt_m, _ = _unpack_3d_to_m(W_t)
    adt = _acc_dtype(Wt_m)
    step_v = step.to(dtype=adt).reshape(-1, 1, 1)
    norm0_v = norm0.to(dtype=adt).reshape(-1, 1, 1)

    F0_out: torch.Tensor | None = None
    if is_t0:
        g_src = G_m.detach() if detach_fisher else G_m
        g_sq = g_src.to(dtype=adt).square()
        g_mean = g_sq.mean(dim=(-2, -1), keepdim=True)
        ratio = (g_sq / g_mean.clamp_min(1e-12)).clamp(0.1, 2.0)
        F0_out = torch.where(g_mean > 1e-12, ratio, torch.ones_like(g_sq))

    U_m = newton_schulz_3_batched(G_m, steps=int(ns_steps), eps=float(eps)).to(dtype=adt)
    Wt_acc = Wt_m.to(dtype=adt)
    if is_t0:
        w_tilde = Wt_acc - step_v * U_m
    else:
        assert W_anc is not None and F0 is not None and lam is not None
        Wanc_m, _ = _unpack_3d_to_m(W_anc)
        lam_v = lam.to(dtype=adt).reshape(-1, 1, 1)
        w_tilde = Wt_acc - step_v * U_m - lam_v * F0.to(dtype=adt) * (Wt_acc - Wanc_m.to(dtype=adt))

    W_next_m = _frobenius_preserve(w_tilde, norm0_v, eps=float(eps))
    return _pack_m_to_3d(W_next_m, packed), F0_out


def _swiglu_query_packed_pytorch(X: torch.Tensor, W_all: torch.Tensor) -> torch.Tensor:
    D = int(X.shape[-1])
    W_w = W_all.to(dtype=X.dtype)
    UG = torch.bmm(X, W_w[:, :, : 2 * D])
    u, g = UG[:, :, :D], UG[:, :, D:]
    h = u * F.silu(g)
    return torch.bmm(h, W_w[:, :, 2 * D :])


def _swiglu_huber_packed_pytorch(
    K: torch.Tensor,
    V: torch.Tensor,
    pi: torch.Tensor,
    W_all: torch.Tensor,
    delta: torch.Tensor,
    huber_mode: Literal["pseudo", "hard"] = "pseudo",
) -> torch.Tensor:
    D = int(K.shape[-1])
    W_w = W_all.to(dtype=K.dtype)
    w_up = W_w[:, :, :D]
    w_gate = W_w[:, :, D : 2 * D]
    w_down = W_w[:, :, 2 * D :]
    g_up, g_gate, g_down = swiglu_huber_analytical_grad(
        K, V, pi, w_up, w_gate, w_down, delta, huber_mode=huber_mode
    )
    return torch.cat((g_up, g_gate, g_down), dim=-1)


# =============================================================================
# 2. Persistent SRAM Triton 3.9 Kernels & torch.library Custom Ops
# =============================================================================

if _HAS_TRITON:

    _SECOND_OPT_YAAD_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")

    # -------------------------------------------------------------------------
    # Kernel 1: 1-Launch Persistent SRAM `FrobNorm + NS + ETTT + FrobPreserve` (D == 128)
    # -------------------------------------------------------------------------

    @triton.jit
    def _yaad_ns3_ettt_128_fwd_kernel(
        G_ptr, W_t_ptr, W_anc_ptr, F0_ptr,
        step_ptr, lam_ptr, norm0_ptr,
        W_next_ptr, X_save_ptr, r_g_ptr, F0_out_ptr,
        BH,
        NS_STEPS,
        EPS: tl.constexpr,
        IS_T0: tl.constexpr,
        PACKED_3D: tl.constexpr,
        D: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        ns64 = tl.full((), NS_STEPS, tl.int64)
        offs = tl.arange(0, D)
        contig_idx2d = offs[:, None] * D + offs[None, :]
        if PACKED_3D:
            BH64 = tl.full((), BH, tl.int64)
            k = m // BH64
            bh = m - k * BH64
            mat_off = bh * (D * 3 * D) + k * D
            idx2d = offs[:, None] * (3 * D) + offs[None, :]
        else:
            mat_off = m * (D * D)
            idx2d = contig_idx2d

        # 1. Load G_m ONCE -> FP32 Frobenius norm (eps inside sqrt -> G==0 safe!) + optional F_0
        g_f32 = tl.load(G_ptr + mat_off + idx2d).to(tl.float32)
        g_sq = g_f32 * g_f32
        g_sum = tl.sum(tl.sum(g_sq, axis=1), axis=0)
        r_g = tl.sqrt(g_sum + EPS)
        tl.store(r_g_ptr + m, r_g)

        if IS_T0:
            g_mean = g_sum * (1.0 / (D * D))
            ratio = tl.minimum(tl.maximum(g_sq / tl.maximum(g_mean, 1e-12), 0.1), 2.0)
            ones = tl.full((D, D), 1.0, dtype=tl.float32)
            f0_val = tl.where(g_mean > 1e-12, ratio, ones)
            tl.store(F0_out_ptr + m * (D * D) + contig_idx2d, f0_val.to(tl.bfloat16))

        # 2. Persistent SRAM BF16 Jordan-Quintic Newton-Schulz (ZERO HBM roundtrips between steps!)
        x_bf = (g_f32 * (1.0 / r_g)).to(tl.bfloat16)
        for s in range(0, NS_STEPS):
            s64 = tl.full((), 1, tl.int64) * s
            tl.store(X_save_ptr + (m * ns64 + s64) * (D * D) + contig_idx2d, x_bf)
            a_bf = tl.dot(x_bf, tl.trans(x_bf), out_dtype=tl.float32).to(tl.bfloat16)
            a2_f32 = tl.dot(a_bf, a_bf, out_dtype=tl.float32)
            b_bf = (-4.7750 * a_bf.to(tl.float32) + 2.0315 * a2_f32).to(tl.bfloat16)
            x_bf = (3.4445 * x_bf.to(tl.float32) + tl.dot(b_bf, x_bf, out_dtype=tl.float32)).to(tl.bfloat16)
        u_f32 = x_bf.to(tl.float32)

        # 3. Fused ETTT Fisher-Anchored Elastic Pull + Exact Frobenius Norm Preservation in FP32
        w_t = tl.load(W_t_ptr + mat_off + idx2d).to(tl.float32)
        step_s = tl.load(step_ptr + m).to(tl.float32)
        norm0_s = tl.load(norm0_ptr + m).to(tl.float32)

        if IS_T0:
            w_tilde = w_t - step_s * u_f32
        else:
            w_anc = tl.load(W_anc_ptr + mat_off + idx2d).to(tl.float32)
            f0 = tl.load(F0_ptr + m * (D * D) + contig_idx2d).to(tl.float32)
            lam_s = tl.load(lam_ptr + m).to(tl.float32)
            w_tilde = w_t - step_s * u_f32 - lam_s * f0 * (w_t - w_anc)

        r_w = tl.sqrt(tl.sum(tl.sum(w_tilde * w_tilde, axis=1), axis=0) + EPS)
        w_next = w_tilde * (norm0_s / r_w)
        tl.store(W_next_ptr + mat_off + idx2d, w_next)

    @triton.jit
    def _yaad_ns3_ettt_128_bwd_kernel(
        dW_next_ptr, X_save_ptr, r_g_ptr,
        W_t_ptr, W_anc_ptr, F0_ptr,
        step_ptr, lam_ptr, norm0_ptr,
        dG_ptr, dW_t_ptr, dW_anc_ptr,
        dstep_ptr, dlam_ptr, dnorm0_ptr,
        BH,
        NS_STEPS,
        EPS: tl.constexpr,
        IS_T0: tl.constexpr,
        PACKED_3D: tl.constexpr,
        D: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        ns64 = tl.full((), NS_STEPS, tl.int64)
        offs = tl.arange(0, D)
        contig_idx2d = offs[:, None] * D + offs[None, :]
        if PACKED_3D:
            BH64 = tl.full((), BH, tl.int64)
            k = m // BH64
            bh = m - k * BH64
            mat_off = bh * (D * 3 * D) + k * D
            idx2d = offs[:, None] * (3 * D) + offs[None, :]
        else:
            mat_off = m * (D * D)
            idx2d = contig_idx2d

        # 1. Recompute U = X_{NS_STEPS} from saved X_{NS_STEPS - 1} in SRAM, stage in L1-hot dG_ptr
        last_off = (m * ns64 + (ns64 - 1)) * (D * D) + contig_idx2d
        x_last = tl.load(X_save_ptr + last_off).to(tl.bfloat16)
        a_l_bf = tl.dot(x_last, tl.trans(x_last), out_dtype=tl.float32).to(tl.bfloat16)
        a2_l = tl.dot(a_l_bf, a_l_bf, out_dtype=tl.float32)
        b_l_bf = (-4.7750 * a_l_bf.to(tl.float32) + 2.0315 * a2_l).to(tl.bfloat16)
        u_bf = (3.4445 * x_last.to(tl.float32) + tl.dot(b_l_bf, x_last, out_dtype=tl.float32)).to(tl.bfloat16)
        tl.store(dG_ptr + mat_off + idx2d, u_bf)

        # 2. Exact ETTT + Frobenius Norm Preservation Adjoint (<=2 FP32 tiles live; zero div-by-norm0!)
        step_s = tl.load(step_ptr + m).to(tl.float32)

        if IS_T0:
            w_tilde = tl.load(W_t_ptr + mat_off + idx2d).to(tl.float32)
            w_tilde = w_tilde - step_s * tl.load(dG_ptr + mat_off + idx2d).to(tl.float32)
        else:
            lam_s = tl.load(lam_ptr + m).to(tl.float32)
            alpha = lam_s * tl.load(F0_ptr + m * (D * D) + contig_idx2d).to(tl.float32)
            w_tilde = (1.0 - alpha) * tl.load(W_t_ptr + mat_off + idx2d).to(tl.float32)
            w_tilde = w_tilde + alpha * tl.load(W_anc_ptr + mat_off + idx2d).to(tl.float32)
            w_tilde = w_tilde - step_s * tl.load(dG_ptr + mat_off + idx2d).to(tl.float32)

        r_w = tl.sqrt(tl.sum(tl.sum(w_tilde * w_tilde, axis=1), axis=0) + EPS)
        inv_rw = 1.0 / r_w
        dw_next = tl.load(dW_next_ptr + mat_off + idx2d).to(tl.float32)
        dot_wt = tl.sum(tl.sum(dw_next * w_tilde, axis=1), axis=0)
        dnorm0 = dot_wt * inv_rw
        tl.store(dnorm0_ptr + m, dnorm0)

        norm0_s = tl.load(norm0_ptr + m).to(tl.float32)
        dw_tilde = (norm0_s * inv_rw) * (dw_next - (dot_wt * inv_rw * inv_rw) * w_tilde)
        dstep = -tl.sum(tl.sum(dw_tilde * tl.load(dG_ptr + mat_off + idx2d).to(tl.float32), axis=1), axis=0)
        tl.store(dstep_ptr + m, dstep)

        if IS_T0:
            tl.store(dW_t_ptr + mat_off + idx2d, dw_tilde)
        else:
            lam_s_b = tl.load(lam_ptr + m).to(tl.float32)
            f0_dw = tl.load(F0_ptr + m * (D * D) + contig_idx2d).to(tl.float32) * dw_tilde
            dlam = tl.sum(tl.sum(f0_dw * tl.load(W_anc_ptr + mat_off + idx2d).to(tl.float32), axis=1), axis=0)
            dlam = dlam - tl.sum(tl.sum(f0_dw * tl.load(W_t_ptr + mat_off + idx2d).to(tl.float32), axis=1), axis=0)
            tl.store(dlam_ptr + m, dlam)
            dw_anc_val = lam_s_b * f0_dw
            tl.store(dW_anc_ptr + mat_off + idx2d, dw_anc_val)
            tl.store(dW_t_ptr + mat_off + idx2d, dw_tilde - dw_anc_val)

        dx = -tl.load(step_ptr + m).to(tl.float32) * dw_tilde

        # 3. Exact 4-GEMM Symmetric Adjoint across NS steps s = NS_STEPS-1 .. 0
        for s_rev in range(0, NS_STEPS):
            s64 = ns64 - 1 - tl.full((), 1, tl.int64) * s_rev
            xs_off = (m * ns64 + s64) * (D * D) + contig_idx2d
            x_bf = tl.load(X_save_ptr + xs_off).to(tl.bfloat16)
            a_bf = tl.dot(x_bf, tl.trans(x_bf), out_dtype=tl.float32).to(tl.bfloat16)
            a2_f32 = tl.dot(a_bf, a_bf, out_dtype=tl.float32)
            b_bf = (-4.7750 * a_bf.to(tl.float32) + 2.0315 * a2_f32).to(tl.bfloat16)

            dx_bf = dx.to(tl.bfloat16)
            dx = 3.4445 * dx + tl.dot(b_bf, dx_bf, out_dtype=tl.float32)
            dB_bf = tl.dot(dx_bf, tl.trans(x_bf), out_dtype=tl.float32).to(tl.bfloat16)
            S_B_bf = (dB_bf.to(tl.float32) + tl.trans(dB_bf).to(tl.float32)).to(tl.bfloat16)
            P_bf = tl.dot(S_B_bf, a_bf, out_dtype=tl.float32).to(tl.bfloat16)
            S_A_bf = (-4.7750 * S_B_bf.to(tl.float32) + 2.0315 * (P_bf.to(tl.float32) + tl.trans(P_bf).to(tl.float32))).to(tl.bfloat16)
            dx = dx + tl.dot(S_A_bf, x_bf, out_dtype=tl.float32)

        # 4. Zero-Safe Frobenius Norm Adjoint: dG = (dX - <dX, X_0> X_0) / r_g
        x0_f32 = tl.load(X_save_ptr + (m * ns64) * (D * D) + contig_idx2d).to(tl.float32)
        r_g = tl.load(r_g_ptr + m).to(tl.float32)
        dot_gx = tl.sum(tl.sum(dx * x0_f32, axis=1), axis=0)
        dg = (dx - dot_gx * x0_f32) * (1.0 / r_g)
        tl.store(dG_ptr + mat_off + idx2d, dg.to(tl.bfloat16))

    @torch.library.custom_op("second_opt::yaad_ns3_ettt_128_fwd_v1", mutates_args=())
    def _yaad_ns3_ettt_128_fwd_op(
        G: torch.Tensor,
        W_t: torch.Tensor,
        W_anc: torch.Tensor,
        F0: torch.Tensor,
        step: torch.Tensor,
        lam: torch.Tensor,
        norm0: torch.Tensor,
        eps: float,
        is_t0: bool,
        ns_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        D = 128
        assert G.shape[-2] == D and (G.shape[-1] == D or G.shape[-1] == 3 * D)
        assert G.dtype == torch.bfloat16, f"yaad_ns3_ettt_128_fwd_v1 requires BF16 G, got {G.dtype}"
        packed_3d = int(G.shape[-1]) == 3 * D
        BH = int(G.shape[0])
        M = 3 * BH if packed_3d else BH

        Gc = G.contiguous()
        Wtc = W_t.float().contiguous()
        Wac = W_anc.float().contiguous() if not is_t0 else Wtc.new_empty(1)
        F0c = F0.to(dtype=torch.bfloat16).contiguous() if not is_t0 else Gc.new_empty(1)
        stepc = step.float().reshape(M).contiguous()
        lamc = lam.float().reshape(M).contiguous() if not is_t0 else stepc.new_empty(1)
        norm0c = norm0.float().reshape(M).contiguous()

        W_next = torch.empty_like(Wtc)
        X_save = torch.empty((M, int(ns_steps), D, D), device=Gc.device, dtype=torch.bfloat16)
        r_g = torch.empty((M,), device=Gc.device, dtype=torch.float32)
        F0_out = (
            torch.empty((M, D, D), device=Gc.device, dtype=torch.bfloat16)
            if is_t0
            else Gc.new_empty(1)
        )

        _yaad_ns3_ettt_128_fwd_kernel[(M,)](
            Gc, Wtc, Wac, F0c,
            stepc, lamc, norm0c,
            W_next, X_save, r_g, F0_out,
            BH,
            int(ns_steps),
            EPS=float(eps),
            IS_T0=bool(is_t0),
            PACKED_3D=packed_3d,
            D=D,
            num_warps=8,
            num_stages=1,
        )
        return W_next, X_save, r_g, F0_out

    @_yaad_ns3_ettt_128_fwd_op.register_fake
    def _(G, W_t, W_anc, F0, step, lam, norm0, eps, is_t0, ns_steps):
        D = 128
        packed_3d = int(G.shape[-1]) == 3 * D
        M = 3 * int(G.shape[0]) if packed_3d else int(G.shape[0])
        return (
            torch.empty(W_t.shape, device=G.device, dtype=torch.float32),
            torch.empty((M, int(ns_steps), D, D), device=G.device, dtype=torch.bfloat16),
            torch.empty((M,), device=G.device, dtype=torch.float32),
            torch.empty((M, D, D), device=G.device, dtype=torch.bfloat16) if is_t0 else G.new_empty(1),
        )

    @torch.library.custom_op("second_opt::yaad_ns3_ettt_128_bwd_v1", mutates_args=())
    def _yaad_ns3_ettt_128_bwd_op(
        dW_next: torch.Tensor,
        X_save: torch.Tensor,
        r_g: torch.Tensor,
        W_t: torch.Tensor,
        W_anc: torch.Tensor,
        F0: torch.Tensor,
        step: torch.Tensor,
        lam: torch.Tensor,
        norm0: torch.Tensor,
        eps: float,
        is_t0: bool,
        ns_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        D = 128
        packed_3d = int(W_t.shape[-1]) == 3 * D
        BH = int(W_t.shape[0])
        M = 3 * BH if packed_3d else BH

        dWnc = dW_next.float().contiguous()
        Xsc = X_save.to(dtype=torch.bfloat16).contiguous()
        rgc = r_g.float().contiguous()
        Wtc = W_t.float().contiguous()
        Wac = W_anc.float().contiguous() if not is_t0 else Wtc.new_empty(1)
        F0c = F0.to(dtype=torch.bfloat16).contiguous() if not is_t0 else Xsc.new_empty(1)
        stepc = step.float().reshape(M).contiguous()
        lamc = lam.float().reshape(M).contiguous() if not is_t0 else stepc.new_empty(1)
        norm0c = norm0.float().reshape(M).contiguous()

        dG = torch.empty(W_t.shape, device=Wtc.device, dtype=torch.bfloat16)
        dW_t = torch.empty_like(Wtc)
        dW_anc = torch.empty_like(Wtc) if not is_t0 else Wtc.new_empty(1)
        dstep = torch.empty((M,), device=Wtc.device, dtype=torch.float32)
        dlam = torch.empty((M,), device=Wtc.device, dtype=torch.float32) if not is_t0 else stepc.new_empty(1)
        dnorm0 = torch.empty((M,), device=Wtc.device, dtype=torch.float32)

        _yaad_ns3_ettt_128_bwd_kernel[(M,)](
            dWnc, Xsc, rgc,
            Wtc, Wac, F0c,
            stepc, lamc, norm0c,
            dG, dW_t, dW_anc,
            dstep, dlam, dnorm0,
            BH,
            int(ns_steps),
            EPS=float(eps),
            IS_T0=bool(is_t0),
            PACKED_3D=packed_3d,
            D=D,
            num_warps=8,
            num_stages=1,
        )
        return dG, dW_t, dW_anc, dstep.view(step.shape), (dlam.view(lam.shape) if not is_t0 else dlam), dnorm0.view(norm0.shape)

    @_yaad_ns3_ettt_128_bwd_op.register_fake
    def _(dW_next, X_save, r_g, W_t, W_anc, F0, step, lam, norm0, eps, is_t0, ns_steps):
        return (
            torch.empty(W_t.shape, device=W_t.device, dtype=torch.bfloat16),
            torch.empty(W_t.shape, device=W_t.device, dtype=torch.float32),
            torch.empty(W_t.shape, device=W_t.device, dtype=torch.float32) if not is_t0 else W_t.new_empty(1),
            torch.empty(step.shape, device=W_t.device, dtype=torch.float32),
            torch.empty(lam.shape, device=W_t.device, dtype=torch.float32) if not is_t0 else step.new_empty(1),
            torch.empty(norm0.shape, device=W_t.device, dtype=torch.float32),
        )

    def _yaad_ns3_ettt_128_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        _G, W_t, W_anc, F0, step, lam, norm0, eps, is_t0, ns_steps = inputs
        _W_next, X_save, r_g, _F0_out = output
        ctx.save_for_backward(X_save, r_g, W_t, W_anc, F0, step, lam, norm0)
        ctx.meta = (float(eps), bool(is_t0), int(ns_steps))

    def _yaad_ns3_ettt_128_bwd(
        ctx: Any,
        dW_next: torch.Tensor | None,
        _dX_save: torch.Tensor | None,
        _dr_g: torch.Tensor | None,
        _dF0_out: torch.Tensor | None,
    ):
        X_save, r_g, W_t, W_anc, F0, step, lam, norm0 = ctx.saved_tensors
        eps, is_t0, ns_steps = ctx.meta
        dWn = dW_next if dW_next is not None else torch.zeros_like(W_t)
        dG, dW_t, dW_anc, dstep, dlam, dnorm0 = _yaad_ns3_ettt_128_bwd_op(
            dWn, X_save, r_g, W_t, W_anc, F0, step, lam, norm0, eps, is_t0, ns_steps
        )
        return (
            dG,
            dW_t,
            (None if is_t0 else dW_anc),
            None,
            dstep,
            (None if is_t0 else dlam),
            dnorm0,
            None,
            None,
            None,
        )

    _yaad_ns3_ettt_128_fwd_op.register_autograd(
        _yaad_ns3_ettt_128_bwd, setup_context=_yaad_ns3_ettt_128_setup_ctx
    )

    def _yaad_ns3_ettt_128_fwd_autocast_cuda(G, W_t, W_anc, F0, step, lam, norm0, eps, is_t0, ns_steps):
        with torch.amp.autocast("cuda", enabled=False):
            return _yaad_ns3_ettt_128_fwd_op(G, W_t, W_anc, F0, step, lam, norm0, eps, is_t0, ns_steps)

    def _yaad_ns3_ettt_128_bwd_autocast_cuda(dW_next, X_save, r_g, W_t, W_anc, F0, step, lam, norm0, eps, is_t0, ns_steps):
        with torch.amp.autocast("cuda", enabled=False):
            return _yaad_ns3_ettt_128_bwd_op(dW_next, X_save, r_g, W_t, W_anc, F0, step, lam, norm0, eps, is_t0, ns_steps)

    _SECOND_OPT_YAAD_AUTOCAST_LIB.impl("yaad_ns3_ettt_128_fwd_v1", _yaad_ns3_ettt_128_fwd_autocast_cuda, "AutocastCUDA")
    _SECOND_OPT_YAAD_AUTOCAST_LIB.impl("yaad_ns3_ettt_128_bwd_v1", _yaad_ns3_ettt_128_bwd_autocast_cuda, "AutocastCUDA")

    # -------------------------------------------------------------------------
    # Kernel 2: Zero-Cat Recompute-Backward `SwiGLU + Pseudo-Huber` Kernels & Ops
    # -------------------------------------------------------------------------

    @triton.jit
    def _swiglu_act_kernel(
        ug_ptr,         # [M_rows, 2*D]
        h_ptr,          # [M_rows, D]
        M_rows,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        m_mask = m_offs < M_rows
        d_mask = d_offs < D
        mask = m_mask[:, None] & d_mask[None, :]

        ug_row = m_offs[:, None] * (2 * D)
        u_raw = tl.load(ug_ptr + ug_row + d_offs[None, :], mask=mask, other=0.0)
        g_raw = tl.load(ug_ptr + ug_row + D + d_offs[None, :], mask=mask, other=0.0)

        g_f32 = g_raw.to(tl.float32)
        s_f32 = g_f32 * tl.sigmoid(g_f32)
        s_cast = s_f32.to(u_raw.dtype).to(tl.float32)
        h_val = u_raw.to(tl.float32) * s_cast
        tl.store(h_ptr + m_offs[:, None] * D + d_offs[None, :], h_val.to(u_raw.dtype), mask=mask)

    @triton.jit
    def _huber_weighted_dy_kernel(
        y_ptr,          # [BH, N, D]
        v_ptr,          # [BH, N, D]
        pi_ptr,         # [BH, N] fp32
        delta_ptr,      # [BH] fp32
        dy_ptr,         # [BH, N, D]
        N,
        D: tl.constexpr,
        HUBER_MODE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        N64 = tl.full((), N, tl.int64)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < D
        mask = n_mask[:, None] & d_mask[None, :]

        base = (bh * N64 + n_offs[:, None]) * D + d_offs[None, :]
        y_raw = tl.load(y_ptr + base, mask=mask, other=0.0)
        v_raw = tl.load(v_ptr + base, mask=mask, other=0.0)
        pi = tl.load(pi_ptr + bh * N64 + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        d_s = tl.maximum(tl.load(delta_ptr + bh).to(tl.float32), 1e-4)

        r = y_raw.to(tl.float32) - v_raw.to(tl.float32)
        if HUBER_MODE == 0:
            ar = tl.abs(r)
            mx = tl.maximum(ar, d_s)
            mn = tl.minimum(ar, d_s)
            t = mn / mx
            denom = tl.maximum(mx * tl.sqrt(1.0 + t * t), 1e-6)
            g_hub = (r / denom) * d_s
        else:
            g_hub = tl.minimum(tl.maximum(r, -d_s), d_s)

        dy = pi[:, None] * g_hub
        tl.store(dy_ptr + base, dy.to(y_raw.dtype), mask=mask)

    @triton.jit
    def _swiglu_dug_packed_kernel(
        dh_ptr,         # [M_rows, D]
        ug_ptr,         # [M_rows, 2*D]
        dug_ptr,        # [M_rows, 2*D]
        M_rows,
        D: tl.constexpr,
        ACCUM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        m_mask = m_offs < M_rows
        d_mask = d_offs < D
        mask = m_mask[:, None] & d_mask[None, :]

        ug_row = m_offs[:, None] * (2 * D)
        dh_raw = tl.load(dh_ptr + m_offs[:, None] * D + d_offs[None, :], mask=mask, other=0.0)
        u_raw = tl.load(ug_ptr + ug_row + d_offs[None, :], mask=mask, other=0.0)
        g_raw = tl.load(ug_ptr + ug_row + D + d_offs[None, :], mask=mask, other=0.0)

        dh = dh_raw.to(tl.float32)
        u = u_raw.to(tl.float32)
        g = g_raw.to(tl.float32)
        sig = tl.sigmoid(g)
        s = (g * sig).to(u_raw.dtype).to(tl.float32)
        sp = sig * (1.0 + g * (1.0 - sig))

        du = dh * s
        dg = (dh * u) * sp
        if ACCUM:
            old_du = tl.load(dug_ptr + ug_row + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            old_dg = tl.load(dug_ptr + ug_row + D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            du = old_du + du
            dg = old_dg + dg
        tl.store(dug_ptr + ug_row + d_offs[None, :], du.to(u_raw.dtype), mask=mask)
        tl.store(dug_ptr + ug_row + D + d_offs[None, :], dg.to(u_raw.dtype), mask=mask)

    @triton.jit
    def _swiglu_dug_bwd_kernel(
        dh_ptr,         # [M_rows, D] inner dH
        ug_ptr,         # [M_rows, 2*D] [U, G]
        bar_dug_ptr,    # [M_rows, 2*D] [bar_dU, bar_dG]
        bar_dh_ptr,     # [M_rows, D] output bar_dH
        bar_ug_ptr,     # [M_rows, 2*D] output [bar_U^(1), bar_G^(1)]
        M_rows,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        m_mask = m_offs < M_rows
        d_mask = d_offs < D
        mask = m_mask[:, None] & d_mask[None, :]

        ug_row = m_offs[:, None] * (2 * D)
        h_off = m_offs[:, None] * D + d_offs[None, :]
        dh_raw = tl.load(dh_ptr + h_off, mask=mask, other=0.0)
        u_raw = tl.load(ug_ptr + ug_row + d_offs[None, :], mask=mask, other=0.0)
        g_raw = tl.load(ug_ptr + ug_row + D + d_offs[None, :], mask=mask, other=0.0)
        bdu_raw = tl.load(bar_dug_ptr + ug_row + d_offs[None, :], mask=mask, other=0.0)
        bdg_raw = tl.load(bar_dug_ptr + ug_row + D + d_offs[None, :], mask=mask, other=0.0)

        dh = dh_raw.to(tl.float32)
        u = u_raw.to(tl.float32)
        g = g_raw.to(tl.float32)
        bdu = bdu_raw.to(tl.float32)
        bdg = bdg_raw.to(tl.float32)

        sig = tl.sigmoid(g)
        om_sig = 1.0 - sig
        s = g * sig
        sp = sig * (1.0 + g * om_sig)
        spp = sig * om_sig * (2.0 + g * (1.0 - 2.0 * sig))

        bar_dh = bdu * s + bdg * u * sp
        bar_u = bdg * dh * sp
        bar_g = bdu * dh * sp + bdg * dh * u * spp

        tl.store(bar_dh_ptr + h_off, bar_dh.to(u_raw.dtype), mask=mask)
        tl.store(bar_ug_ptr + ug_row + d_offs[None, :], bar_u.to(u_raw.dtype), mask=mask)
        tl.store(bar_ug_ptr + ug_row + D + d_offs[None, :], bar_g.to(u_raw.dtype), mask=mask)

    @triton.jit
    def _huber_weighted_dy_bwd_kernel(
        y_ptr,              # [BH, N, D]
        v_ptr,              # [BH, N, D]
        pi_ptr,             # [BH, N] fp32
        delta_ptr,          # [BH] fp32
        bar_dy_ptr,         # [BH, N, D]
        bar_y_ptr,          # [BH, N, D]
        bar_v_ptr,          # [BH, N, D]
        bar_pi_ptr,         # [BH, N] fp32
        bar_delta_part_ptr, # [BH, N_TILES] fp32
        N,
        N_TILES,
        D: tl.constexpr,
        HUBER_MODE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        NT64 = tl.full((), N_TILES, tl.int64)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < D
        mask = n_mask[:, None] & d_mask[None, :]

        base = (bh * N64 + n_offs[:, None]) * D + d_offs[None, :]
        y_raw = tl.load(y_ptr + base, mask=mask, other=0.0)
        v_raw = tl.load(v_ptr + base, mask=mask, other=0.0)
        bdy_raw = tl.load(bar_dy_ptr + base, mask=mask, other=0.0)
        pi = tl.load(pi_ptr + bh * N64 + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        d_in = tl.load(delta_ptr + bh).to(tl.float32)
        d_s = tl.maximum(d_in, 1e-4)
        d_active = d_in >= 1e-4

        r = y_raw.to(tl.float32) - v_raw.to(tl.float32)
        bdy = bdy_raw.to(tl.float32)

        if HUBER_MODE == 0:
            ar = tl.abs(r)
            mx = tl.maximum(ar, d_s)
            mn = tl.minimum(ar, d_s)
            t = mn / mx
            h = mx * tl.sqrt(1.0 + t * t)
            a = d_s / h
            b = r / h
            g_hub = b * d_s
            dg_dr = a * a * a
            dg_dd = tl.where(d_active, b * b * b, 0.0)
        else:
            g_hub = tl.minimum(tl.maximum(r, -d_s), d_s)
            dg_dr = tl.where((r >= -d_s) & (r <= d_s), 1.0, 0.0)
            dg_dd_raw = tl.where(r > d_s, 1.0, tl.where(r < -d_s, -1.0, 0.0))
            dg_dd = tl.where(d_active, dg_dd_raw, 0.0)

        bar_y = bdy * pi[:, None] * dg_dr
        tl.store(bar_y_ptr + base, bar_y.to(y_raw.dtype), mask=mask)
        tl.store(bar_v_ptr + base, (-bar_y).to(y_raw.dtype), mask=mask)

        bar_pi = tl.sum(tl.where(mask, bdy * g_hub, 0.0), axis=1)
        tl.store(bar_pi_ptr + bh * N64 + n_offs, bar_pi, mask=n_mask)

        bar_d_tile = tl.sum(tl.sum(tl.where(mask, bdy * pi[:, None] * dg_dd, 0.0), axis=1), axis=0)
        tl.store(bar_delta_part_ptr + bh * NT64 + pid_n, bar_d_tile)

    def _launch_swiglu_act(UG: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        BH, N, D2 = UG.shape
        D = D2 // 2
        M_rows = BH * N
        H_out = out if out is not None else torch.empty((BH, N, D), device=UG.device, dtype=UG.dtype)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_M = 32 if BLOCK_D <= 128 else 8
        nw = 8 if BLOCK_M == 32 else 4
        _swiglu_act_kernel[(triton.cdiv(M_rows, BLOCK_M),)](
            UG, H_out, M_rows, D=D, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, num_warps=nw
        )
        return H_out

    def _launch_huber_weighted_dy(
        Y: torch.Tensor,
        V: torch.Tensor,
        pi: torch.Tensor,
        delta: torch.Tensor,
        huber_mode: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        BH, N, D = Y.shape
        dY = out if out is not None else torch.empty_like(Y)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_N = 32 if BLOCK_D <= 128 else 8
        nw = 8 if BLOCK_N == 32 else 4
        _huber_weighted_dy_kernel[(triton.cdiv(N, BLOCK_N), BH)](
            Y, V, pi.contiguous(), delta.contiguous(), dY,
            N, D=D, HUBER_MODE=int(huber_mode), BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D, num_warps=nw
        )
        return dY

    def _launch_swiglu_dug_packed(
        dH: torch.Tensor, UG: torch.Tensor, out: torch.Tensor | None = None, accum: bool = False
    ) -> torch.Tensor:
        BH, N, D = dH.shape
        M_rows = BH * N
        dUG = out if out is not None else torch.empty_like(UG)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_M = 32 if BLOCK_D <= 128 else 8
        nw = 8 if BLOCK_M == 32 else 4
        _swiglu_dug_packed_kernel[(triton.cdiv(M_rows, BLOCK_M),)](
            dH, UG, dUG, M_rows, D=D, ACCUM=bool(accum), BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, num_warps=nw
        )
        return dUG

    def _launch_swiglu_dug_bwd(
        dH: torch.Tensor,
        UG: torch.Tensor,
        bar_dUG: torch.Tensor,
        bar_dH_out: torch.Tensor | None = None,
        bar_UG_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        BH, N, D = dH.shape
        M_rows = BH * N
        bar_dH = bar_dH_out if bar_dH_out is not None else torch.empty_like(dH)
        bar_UG = bar_UG_out if bar_UG_out is not None else torch.empty_like(UG)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_M = 32 if BLOCK_D <= 128 else 8
        nw = 8 if BLOCK_M == 32 else 4
        _swiglu_dug_bwd_kernel[(triton.cdiv(M_rows, BLOCK_M),)](
            dH, UG, bar_dUG, bar_dH, bar_UG, M_rows, D=D, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, num_warps=nw
        )
        return bar_dH, bar_UG

    def _launch_huber_weighted_dy_bwd(
        Y: torch.Tensor,
        V: torch.Tensor,
        pi: torch.Tensor,
        delta: torch.Tensor,
        bar_dY: torch.Tensor,
        huber_mode: int,
        bar_Y_out: torch.Tensor | None = None,
        bar_V_out: torch.Tensor | None = None,
        bar_pi_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        BH, N, D = Y.shape
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_N = 32 if BLOCK_D <= 128 else 8
        nw = 8 if BLOCK_N == 32 else 4
        n_tiles = triton.cdiv(N, BLOCK_N)
        bar_Y = bar_Y_out if bar_Y_out is not None else torch.empty_like(Y)
        bar_V = bar_V_out if bar_V_out is not None else torch.empty_like(V)
        bar_pi = bar_pi_out if bar_pi_out is not None else torch.empty((BH, N, 1), device=Y.device, dtype=torch.float32)
        bar_delta_part = torch.empty((BH, n_tiles), device=Y.device, dtype=torch.float32)
        _huber_weighted_dy_bwd_kernel[(n_tiles, BH)](
            Y, V, pi.contiguous(), delta.contiguous(), bar_dY,
            bar_Y, bar_V, bar_pi, bar_delta_part,
            N, n_tiles, D=D, HUBER_MODE=int(huber_mode), BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D, num_warps=nw
        )
        bar_delta = bar_delta_part.sum(dim=1).view(delta.shape)
        return bar_Y, bar_V, bar_pi, bar_delta

    # ---- Op 2A: Recompute-Backward SwiGLU Query (`yaad_swiglu_query_v1`) ----

    @torch.library.custom_op("second_opt::yaad_swiglu_query_v1_fwd", mutates_args=())
    def _yaad_swiglu_query_fwd_op(X: torch.Tensor, W_all: torch.Tensor) -> torch.Tensor:
        D = int(X.shape[-1])
        Xc = X.contiguous()
        W_w = W_all.to(dtype=Xc.dtype).contiguous()
        UG = torch.bmm(Xc, W_w[:, :, : 2 * D])
        H = _launch_swiglu_act(UG)
        return torch.bmm(H, W_w[:, :, 2 * D :])

    @_yaad_swiglu_query_fwd_op.register_fake
    def _(X, W_all):
        return torch.empty_like(X)

    @torch.library.custom_op("second_opt::yaad_swiglu_query_v1_bwd", mutates_args=())
    def _yaad_swiglu_query_bwd_op(
        dO: torch.Tensor, X: torch.Tensor, W_all: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        BH, _N, D = X.shape
        Xc = X.contiguous()
        dOc = dO.to(dtype=Xc.dtype).contiguous()
        W_w = W_all.to(dtype=Xc.dtype).contiguous()
        W_ug = W_w[:, :, : 2 * D]
        W_dn = W_w[:, :, 2 * D :]

        UG = torch.bmm(Xc, W_ug)
        H = _launch_swiglu_act(UG)

        dW_w = torch.empty((BH, D, 3 * D), device=Xc.device, dtype=Xc.dtype)
        torch.bmm(H.transpose(-1, -2), dOc, out=dW_w[:, :, 2 * D :])
        dH = torch.bmm(dOc, W_dn.transpose(-1, -2))
        dUG = _launch_swiglu_dug_packed(dH, UG)
        torch.bmm(Xc.transpose(-1, -2), dUG, out=dW_w[:, :, : 2 * D])
        dX = torch.bmm(dUG, W_ug.transpose(-1, -2))
        return dX, dW_w.to(dtype=W_all.dtype)

    @_yaad_swiglu_query_bwd_op.register_fake
    def _(dO, X, W_all):
        return torch.empty_like(X), torch.empty_like(W_all)

    def _yaad_swiglu_query_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        del output
        X, W_all = inputs
        ctx.save_for_backward(X, W_all)

    def _yaad_swiglu_query_bwd(ctx: Any, dO: torch.Tensor | None):
        X, W_all = ctx.saved_tensors
        dOa = dO if dO is not None else torch.zeros_like(X)
        return _yaad_swiglu_query_bwd_op(dOa, X, W_all)

    _yaad_swiglu_query_fwd_op.register_autograd(
        _yaad_swiglu_query_bwd, setup_context=_yaad_swiglu_query_setup_ctx
    )

    def _yaad_swiglu_query_fwd_autocast_cuda(X, W_all):
        with torch.amp.autocast("cuda", enabled=False):
            return _yaad_swiglu_query_fwd_op(X, W_all)

    def _yaad_swiglu_query_bwd_autocast_cuda(dO, X, W_all):
        with torch.amp.autocast("cuda", enabled=False):
            return _yaad_swiglu_query_bwd_op(dO, X, W_all)

    _SECOND_OPT_YAAD_AUTOCAST_LIB.impl("yaad_swiglu_query_v1_fwd", _yaad_swiglu_query_fwd_autocast_cuda, "AutocastCUDA")
    _SECOND_OPT_YAAD_AUTOCAST_LIB.impl("yaad_swiglu_query_v1_bwd", _yaad_swiglu_query_bwd_autocast_cuda, "AutocastCUDA")

    # ---- Op 2B: Recompute-Backward SwiGLU + Huber Analytical Grad (`yaad_swiglu_huber_v1`) ----

    def _swiglu_huber_fwd_core(
        Kc: torch.Tensor,
        Vc: torch.Tensor,
        pic: torch.Tensor,
        W_w: torch.Tensor,
        deltac: torch.Tensor,
        huber_mode: int,
    ) -> torch.Tensor:
        BH, _N, D = Kc.shape
        W_ug = W_w[:, :, : 2 * D]
        W_dn = W_w[:, :, 2 * D :]

        UG_k = torch.bmm(Kc, W_ug)
        H_k = _launch_swiglu_act(UG_k)
        Y_k = torch.bmm(H_k, W_dn)
        dY = _launch_huber_weighted_dy(Y_k, Vc, pic, deltac, huber_mode)

        G_all = torch.empty((BH, D, 3 * D), device=Kc.device, dtype=Kc.dtype)
        torch.bmm(H_k.transpose(-1, -2), dY, out=G_all[:, :, 2 * D :])
        dH = torch.bmm(dY, W_dn.transpose(-1, -2))
        dUG = _launch_swiglu_dug_packed(dH, UG_k)
        torch.bmm(Kc.transpose(-1, -2), dUG, out=G_all[:, :, : 2 * D])
        return G_all

    def _swiglu_huber_bwd_core(
        bar_Gc: torch.Tensor,
        Kc: torch.Tensor,
        Vc: torch.Tensor,
        pic: torch.Tensor,
        W_w: torch.Tensor,
        w_out_dtype: torch.dtype,
        deltac: torch.Tensor,
        huber_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        BH, _N, D = Kc.shape
        W_ug = W_w[:, :, : 2 * D]
        W_dn = W_w[:, :, 2 * D :]
        bar_G_ug = bar_Gc[:, :, : 2 * D]
        bar_G_dn = bar_Gc[:, :, 2 * D :]

        # Stage 1: Recompute single-frame forward intermediates (immediately freed on return!)
        UG_k = torch.bmm(Kc, W_ug)
        H_k = _launch_swiglu_act(UG_k)
        Y_k = torch.bmm(H_k, W_dn)
        dY = _launch_huber_weighted_dy(Y_k, Vc, pic, deltac, huber_mode)
        dH = torch.bmm(dY, W_dn.transpose(-1, -2))
        dUG = _launch_swiglu_dug_packed(dH, UG_k)

        # Stage 2: Backprop G_ug = K^T dUG and G_dn = H_k^T dY
        bar_K = torch.bmm(dUG, bar_G_ug.transpose(-1, -2))
        bar_dUG = torch.bmm(Kc, bar_G_ug)
        bar_H = torch.bmm(dY, bar_G_dn.transpose(-1, -2))
        bar_dY = torch.bmm(H_k, bar_G_dn)

        # Stage 3: Backprop dUG = packed(dH * s(G), dH * U * s'(G)) via exact SiLU 2nd derivative
        bar_dH, bar_UG = _launch_swiglu_dug_bwd(dH, UG_k, bar_dUG)

        # Stage 4: Backprop dH = dY W_dn^T
        bar_dY.baddbmm_(bar_dH, W_dn)
        bar_W_dn_1 = torch.bmm(bar_dH.transpose(-1, -2), dY)

        # Stage 5: Backprop dY = pi * g_hub(Y_k - V, delta) via exact overflow-proof Huber 2nd derivs
        bar_Y, bar_V, bar_pi, bar_delta = _launch_huber_weighted_dy_bwd(
            Y_k, Vc, pic, deltac, bar_dY, huber_mode
        )

        # Stage 6: Backprop Y_k = H_k W_dn
        bar_W_dn_2 = torch.bmm(H_k.transpose(-1, -2), bar_Y)
        bar_H.baddbmm_(bar_Y, W_dn.transpose(-1, -2))

        # Stage 7: Backprop H_k = U * s(G) -> accumulate in-place into bar_UG!
        _launch_swiglu_dug_packed(bar_H, UG_k, out=bar_UG, accum=True)

        # Stage 8: Backprop UG_k = K W_ug
        bar_K.baddbmm_(bar_UG, W_ug.transpose(-1, -2))
        bar_W_ug = torch.bmm(Kc.transpose(-1, -2), bar_UG)

        bar_W_all = torch.empty((BH, D, 3 * D), device=Kc.device, dtype=w_out_dtype)
        bar_W_all[:, :, : 2 * D].copy_(bar_W_ug)
        bar_W_all[:, :, 2 * D :].copy_(bar_W_dn_1.to(dtype=w_out_dtype) + bar_W_dn_2.to(dtype=w_out_dtype))
        return bar_K, bar_V, bar_pi, bar_W_all, bar_delta

    @torch.library.custom_op("second_opt::yaad_swiglu_huber_v1_fwd", mutates_args=())
    def _yaad_swiglu_huber_fwd_op(
        K: torch.Tensor,
        V: torch.Tensor,
        pi: torch.Tensor,
        W_all: torch.Tensor,
        delta: torch.Tensor,
        huber_mode: int,
    ) -> torch.Tensor:
        Kc = K.contiguous()
        Vc = V.to(dtype=Kc.dtype).contiguous()
        pic = pi.float().contiguous()
        W_w = W_all.to(dtype=Kc.dtype).contiguous()
        deltac = delta.float().contiguous()
        return _swiglu_huber_fwd_core(Kc, Vc, pic, W_w, deltac, int(huber_mode))

    @_yaad_swiglu_huber_fwd_op.register_fake
    def _(K, V, pi, W_all, delta, huber_mode):
        BH, _N, D = K.shape
        return torch.empty((BH, D, 3 * D), device=K.device, dtype=K.dtype)

    @torch.library.custom_op("second_opt::yaad_swiglu_huber_v1_bwd", mutates_args=())
    def _yaad_swiglu_huber_bwd_op(
        bar_G: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        pi: torch.Tensor,
        W_all: torch.Tensor,
        delta: torch.Tensor,
        huber_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        Kc = K.contiguous()
        Vc = V.to(dtype=Kc.dtype).contiguous()
        pic = pi.float().contiguous()
        W_w = W_all.to(dtype=Kc.dtype).contiguous()
        deltac = delta.float().contiguous()
        bar_Gc = bar_G.to(dtype=Kc.dtype).contiguous()
        return _swiglu_huber_bwd_core(
            bar_Gc, Kc, Vc, pic, W_w, W_all.dtype, deltac, int(huber_mode)
        )

    @_yaad_swiglu_huber_bwd_op.register_fake
    def _(bar_G, K, V, pi, W_all, delta, huber_mode):
        return (
            torch.empty_like(K),
            torch.empty_like(V),
            torch.empty(pi.shape, device=K.device, dtype=torch.float32),
            torch.empty_like(W_all),
            torch.empty(delta.shape, device=K.device, dtype=torch.float32),
        )

    def _yaad_swiglu_huber_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        del output
        K, V, pi, W_all, delta, huber_mode = inputs
        ctx.save_for_backward(K, V, pi, W_all, delta)
        ctx.huber_mode = int(huber_mode)

    def _yaad_swiglu_huber_bwd(ctx: Any, bar_G: torch.Tensor | None):
        K, V, pi, W_all, delta = ctx.saved_tensors
        bar_Ga = (
            bar_G
            if bar_G is not None
            else torch.zeros(W_all.shape, device=K.device, dtype=K.dtype)
        )
        bK, bV, bpi, bW, bd = _yaad_swiglu_huber_bwd_op(
            bar_Ga, K, V, pi, W_all, delta, ctx.huber_mode
        )
        return bK, bV, bpi, bW, bd, None

    _yaad_swiglu_huber_fwd_op.register_autograd(
        _yaad_swiglu_huber_bwd, setup_context=_yaad_swiglu_huber_setup_ctx
    )

    def _yaad_swiglu_huber_fwd_autocast_cuda(K, V, pi, W_all, delta, huber_mode):
        with torch.amp.autocast("cuda", enabled=False):
            return _yaad_swiglu_huber_fwd_op(K, V, pi, W_all, delta, huber_mode)

    def _yaad_swiglu_huber_bwd_autocast_cuda(bar_G, K, V, pi, W_all, delta, huber_mode):
        with torch.amp.autocast("cuda", enabled=False):
            return _yaad_swiglu_huber_bwd_op(bar_G, K, V, pi, W_all, delta, huber_mode)

    _SECOND_OPT_YAAD_AUTOCAST_LIB.impl("yaad_swiglu_huber_v1_fwd", _yaad_swiglu_huber_fwd_autocast_cuda, "AutocastCUDA")
    _SECOND_OPT_YAAD_AUTOCAST_LIB.impl("yaad_swiglu_huber_v1_bwd", _yaad_swiglu_huber_bwd_autocast_cuda, "AutocastCUDA")

    # ---- Op 2C: Combined `t >= 1` SwiGLU Query + Huber Grad (1 W_bf cast, shared dW!) ----

    @torch.library.custom_op("second_opt::yaad_swiglu_query_huber_v1_fwd", mutates_args=())
    def _yaad_swiglu_query_huber_fwd_op(
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        pi: torch.Tensor,
        W_all: torch.Tensor,
        delta: torch.Tensor,
        huber_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        D = int(Q.shape[-1])
        Qc = Q.contiguous()
        Kc = K.to(dtype=Qc.dtype).contiguous()
        Vc = V.to(dtype=Qc.dtype).contiguous()
        pic = pi.float().contiguous()
        W_w = W_all.to(dtype=Qc.dtype).contiguous()
        deltac = delta.float().contiguous()

        UG_q = torch.bmm(Qc, W_w[:, :, : 2 * D])
        H_q = _launch_swiglu_act(UG_q)
        O_t = torch.bmm(H_q, W_w[:, :, 2 * D :])

        G_all = _swiglu_huber_fwd_core(Kc, Vc, pic, W_w, deltac, int(huber_mode))
        return O_t, G_all

    @_yaad_swiglu_query_huber_fwd_op.register_fake
    def _(Q, K, V, pi, W_all, delta, huber_mode):
        BH, _N, D = Q.shape
        return (
            torch.empty_like(Q),
            torch.empty((BH, D, 3 * D), device=Q.device, dtype=Q.dtype),
        )

    @torch.library.custom_op("second_opt::yaad_swiglu_query_huber_v1_bwd", mutates_args=())
    def _yaad_swiglu_query_huber_bwd_op(
        dO: torch.Tensor,
        bar_G: torch.Tensor,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        pi: torch.Tensor,
        W_all: torch.Tensor,
        delta: torch.Tensor,
        huber_mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        D = int(Q.shape[-1])
        Qc = Q.contiguous()
        Kc = K.to(dtype=Qc.dtype).contiguous()
        Vc = V.to(dtype=Qc.dtype).contiguous()
        pic = pi.float().contiguous()
        W_w = W_all.to(dtype=Qc.dtype).contiguous()
        deltac = delta.float().contiguous()
        dOc = dO.to(dtype=Qc.dtype).contiguous()
        bar_Gc = bar_G.to(dtype=Qc.dtype).contiguous()

        # 1. Huber grad backward (computes bK, bV, bpi, bar_W_all, bdelta)
        bK, bV, bpi, bar_W_all, bdelta = _swiglu_huber_bwd_core(
            bar_Gc, Kc, Vc, pic, W_w, W_all.dtype, deltac, int(huber_mode)
        )

        # 2. Query backward (shares W_w, accumulates directly into bar_W_all!)
        W_ug = W_w[:, :, : 2 * D]
        W_dn = W_w[:, :, 2 * D :]
        UG_q = torch.bmm(Qc, W_ug)
        H_q = _launch_swiglu_act(UG_q)
        dW_q_dn = torch.bmm(H_q.transpose(-1, -2), dOc)
        dH_q = torch.bmm(dOc, W_dn.transpose(-1, -2))
        dUG_q = _launch_swiglu_dug_packed(dH_q, UG_q)
        dW_q_ug = torch.bmm(Qc.transpose(-1, -2), dUG_q)
        bQ = torch.bmm(dUG_q, W_ug.transpose(-1, -2))

        bar_W_all[:, :, : 2 * D].add_(dW_q_ug.to(dtype=W_all.dtype))
        bar_W_all[:, :, 2 * D :].add_(dW_q_dn.to(dtype=W_all.dtype))
        return bQ, bK, bV, bpi, bar_W_all, bdelta

    @_yaad_swiglu_query_huber_bwd_op.register_fake
    def _(dO, bar_G, Q, K, V, pi, W_all, delta, huber_mode):
        return (
            torch.empty_like(Q),
            torch.empty_like(K),
            torch.empty_like(V),
            torch.empty(pi.shape, device=Q.device, dtype=torch.float32),
            torch.empty_like(W_all),
            torch.empty(delta.shape, device=Q.device, dtype=torch.float32),
        )

    def _yaad_swiglu_qh_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        del output
        Q, K, V, pi, W_all, delta, huber_mode = inputs
        ctx.save_for_backward(Q, K, V, pi, W_all, delta)
        ctx.huber_mode = int(huber_mode)

    def _yaad_swiglu_qh_bwd(ctx: Any, dO: torch.Tensor | None, bar_G: torch.Tensor | None):
        Q, K, V, pi, W_all, delta = ctx.saved_tensors
        dOa = dO if dO is not None else torch.zeros_like(Q)
        bar_Ga = bar_G if bar_G is not None else torch.zeros(W_all.shape, device=Q.device, dtype=Q.dtype)
        bQ, bK, bV, bpi, bW, bd = _yaad_swiglu_query_huber_bwd_op(
            dOa, bar_Ga, Q, K, V, pi, W_all, delta, ctx.huber_mode
        )
        return bQ, bK, bV, bpi, bW, bd, None

    _yaad_swiglu_query_huber_fwd_op.register_autograd(
        _yaad_swiglu_qh_bwd, setup_context=_yaad_swiglu_qh_setup_ctx
    )

    def _yaad_swiglu_qh_fwd_autocast_cuda(Q, K, V, pi, W_all, delta, huber_mode):
        with torch.amp.autocast("cuda", enabled=False):
            return _yaad_swiglu_query_huber_fwd_op(Q, K, V, pi, W_all, delta, huber_mode)

    def _yaad_swiglu_qh_bwd_autocast_cuda(dO, bar_G, Q, K, V, pi, W_all, delta, huber_mode):
        with torch.amp.autocast("cuda", enabled=False):
            return _yaad_swiglu_query_huber_bwd_op(dO, bar_G, Q, K, V, pi, W_all, delta, huber_mode)

    _SECOND_OPT_YAAD_AUTOCAST_LIB.impl("yaad_swiglu_query_huber_v1_fwd", _yaad_swiglu_qh_fwd_autocast_cuda, "AutocastCUDA")
    _SECOND_OPT_YAAD_AUTOCAST_LIB.impl("yaad_swiglu_query_huber_v1_bwd", _yaad_swiglu_qh_bwd_autocast_cuda, "AutocastCUDA")

    # -------------------------------------------------------------------------
    # Kernel 3: Fused Zero-Atomic Invertible QKV Prep (`yaad_qkv_prep_v1`)
    #   Unit-RMSNorm(Q/K) + 2D-Spatial-RoPE + [B, R+T*N, H, D] -> [T, B*H, N, D]
    #   Backward reconstructs unit-RMSNorm input from q_frames/k_frames + rstd ->
    #   SAVES ZERO q_all, k_all, v_all (-384 MiB VRAM at B=4, T=8, 512^2)!
    # -------------------------------------------------------------------------

    @triton.jit
    def _yaad_qkv_prep_fwd_kernel(
        q_in_ptr, k_in_ptr, v_in_ptr,       # [B, L, H, D]
        cos_ptr, sin_ptr,                   # [T*N, HALF_D] fp32
        q_out_ptr, k_out_ptr, v_out_ptr,    # [T, B*H, N, D] contiguous
        rstd_q_ptr, rstd_k_ptr,             # [T, B*H, N] fp32
        B, L, R, T, N,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        eps: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        B64 = tl.full((), B, tl.int64)
        L64 = tl.full((), L, tl.int64)
        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)

        b = bt // T64
        t = bt - b * T64

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < HD64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        l_offs = R64 + tn_offs
        if USE_ROPE:
            cos = tl.load(cos_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

        in_bl = (b * L64 + l_offs[:, None]) * (H64 * D64)
        tb = t * B64 + b

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                in_base = in_bl + h64 * D64
                tbh = tb * H64 + h64
                out_base = (tbh * N64 + n_offs[:, None]) * D64
                rstd_base = tbh * N64 + n_offs

                # Q: unit-RMSNorm + 2D-RoPE -> [T, B*H, N, D]
                q1_r = tl.load(q_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0)
                q2_r = tl.load(q_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0)
                q1 = q1_r.to(tl.float32)
                q2 = q2_r.to(tl.float32)
                ms_q = (tl.sum(q1 * q1, axis=1) + tl.sum(q2 * q2, axis=1)) / (2 * HALF_D)
                rq = tl.math.rsqrt(ms_q + eps)
                tl.store(rstd_q_ptr + rstd_base, rq, mask=n_mask)
                uq1 = (q1 * rq[:, None]).to(q1_r.dtype).to(tl.float32)
                uq2 = (q2 * rq[:, None]).to(q1_r.dtype).to(tl.float32)
                if USE_ROPE:
                    oq1 = uq1 * cos - uq2 * sin
                    oq2 = uq1 * sin + uq2 * cos
                else:
                    oq1, oq2 = uq1, uq2
                tl.store(q_out_ptr + out_base + d_offs[None, :], oq1.to(q1_r.dtype), mask=m)
                tl.store(q_out_ptr + out_base + HD64 + d_offs[None, :], oq2.to(q1_r.dtype), mask=m)

                # K: unit-RMSNorm + 2D-RoPE -> [T, B*H, N, D]
                k1_r = tl.load(k_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0)
                k2_r = tl.load(k_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0)
                k1 = k1_r.to(tl.float32)
                k2 = k2_r.to(tl.float32)
                ms_k = (tl.sum(k1 * k1, axis=1) + tl.sum(k2 * k2, axis=1)) / (2 * HALF_D)
                rk = tl.math.rsqrt(ms_k + eps)
                tl.store(rstd_k_ptr + rstd_base, rk, mask=n_mask)
                uk1 = (k1 * rk[:, None]).to(k1_r.dtype).to(tl.float32)
                uk2 = (k2 * rk[:, None]).to(k1_r.dtype).to(tl.float32)
                if USE_ROPE:
                    ok1 = uk1 * cos - uk2 * sin
                    ok2 = uk1 * sin + uk2 * cos
                else:
                    ok1, ok2 = uk1, uk2
                tl.store(k_out_ptr + out_base + d_offs[None, :], ok1.to(k1_r.dtype), mask=m)
                tl.store(k_out_ptr + out_base + HD64 + d_offs[None, :], ok2.to(k1_r.dtype), mask=m)

                # V: pure transpose -> [T, B*H, N, D]
                v1 = tl.load(v_in_ptr + in_base + d_offs[None, :], mask=m, other=0.0)
                v2 = tl.load(v_in_ptr + in_base + HD64 + d_offs[None, :], mask=m, other=0.0)
                tl.store(v_out_ptr + out_base + d_offs[None, :], v1, mask=m)
                tl.store(v_out_ptr + out_base + HD64 + d_offs[None, :], v2, mask=m)

    @triton.jit
    def _yaad_qkv_prep_bwd_kernel(
        q_out_ptr, k_out_ptr,               # [T, B*H, N, D] (saved output!)
        rstd_q_ptr, rstd_k_ptr,             # [T, B*H, N] fp32
        cos_ptr, sin_ptr,                   # [T*N, HALF_D] fp32
        dq_out_ptr, dk_out_ptr, dv_out_ptr, # [T, B*H, N, D]
        dq_in_ptr, dk_in_ptr, dv_in_ptr,    # [B, L, H, D]
        B, L, R, T, N,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        B64 = tl.full((), B, tl.int64)
        L64 = tl.full((), L, tl.int64)
        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)

        b = bt // T64
        t = bt - b * T64

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < HD64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        l_offs = R64 + tn_offs
        if USE_ROPE:
            cos = tl.load(cos_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

        in_bl = (b * L64 + l_offs[:, None]) * (H64 * D64)
        tb = t * B64 + b

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                in_base = in_bl + h64 * D64
                tbh = tb * H64 + h64
                out_base = (tbh * N64 + n_offs[:, None]) * D64
                rstd_base = tbh * N64 + n_offs

                # Q backward via exact inverse 2D-RoPE + exact unit-RMSNorm Jacobian
                oq1_r = tl.load(q_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0)
                oq2_r = tl.load(q_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0)
                doq1 = tl.load(dq_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                doq2 = tl.load(dq_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                rq = tl.load(rstd_q_ptr + rstd_base, mask=n_mask, other=0.0).to(tl.float32)
                oq1 = oq1_r.to(tl.float32)
                oq2 = oq2_r.to(tl.float32)
                if USE_ROPE:
                    uq1 = oq1 * cos + oq2 * sin
                    uq2 = -oq1 * sin + oq2 * cos
                    duq1 = doq1 * cos + doq2 * sin
                    duq2 = -doq1 * sin + doq2 * cos
                else:
                    uq1, uq2 = oq1, oq2
                    duq1, duq2 = doq1, doq2
                cq = (tl.sum(duq1 * uq1, axis=1) + tl.sum(duq2 * uq2, axis=1)) / (2 * HALF_D)
                dq1 = (duq1 - uq1 * cq[:, None]) * rq[:, None]
                dq2 = (duq2 - uq2 * cq[:, None]) * rq[:, None]
                tl.store(dq_in_ptr + in_base + d_offs[None, :], dq1.to(oq1_r.dtype), mask=m)
                tl.store(dq_in_ptr + in_base + HD64 + d_offs[None, :], dq2.to(oq1_r.dtype), mask=m)

                # K backward via exact inverse 2D-RoPE + exact unit-RMSNorm Jacobian
                ok1_r = tl.load(k_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0)
                ok2_r = tl.load(k_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0)
                dok1 = tl.load(dk_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dok2 = tl.load(dk_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                rk = tl.load(rstd_k_ptr + rstd_base, mask=n_mask, other=0.0).to(tl.float32)
                ok1 = ok1_r.to(tl.float32)
                ok2 = ok2_r.to(tl.float32)
                if USE_ROPE:
                    uk1 = ok1 * cos + ok2 * sin
                    uk2 = -ok1 * sin + ok2 * cos
                    duk1 = dok1 * cos + dok2 * sin
                    duk2 = -dok1 * sin + dok2 * cos
                else:
                    uk1, uk2 = ok1, ok2
                    duk1, duk2 = dok1, dok2
                ck = (tl.sum(duk1 * uk1, axis=1) + tl.sum(duk2 * uk2, axis=1)) / (2 * HALF_D)
                dk1 = (duk1 - uk1 * ck[:, None]) * rk[:, None]
                dk2 = (duk2 - uk2 * ck[:, None]) * rk[:, None]
                tl.store(dk_in_ptr + in_base + d_offs[None, :], dk1.to(ok1_r.dtype), mask=m)
                tl.store(dk_in_ptr + in_base + HD64 + d_offs[None, :], dk2.to(ok1_r.dtype), mask=m)

                # V backward: pure inverse transpose
                dv1 = tl.load(dv_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0)
                dv2 = tl.load(dv_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0)
                tl.store(dv_in_ptr + in_base + d_offs[None, :], dv1, mask=m)
                tl.store(dv_in_ptr + in_base + HD64 + d_offs[None, :], dv2, mask=m)

    @torch.library.custom_op("second_opt::yaad_qkv_prep_v1_fwd", mutates_args=())
    def _yaad_qkv_prep_fwd_op(
        q_all: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        R: int,
        T: int,
        N: int,
        use_rope: bool,
        eps: float,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        B, L, H, D = q_all.shape
        BH = B * H
        HALF_D = D // 2
        qc = q_all.contiguous()
        kc = k_all.contiguous()
        vc = v_all.contiguous()
        cosc = cos.float().contiguous()
        sinc = sin.float().contiguous()

        q_frames = torch.empty((T, BH, N, D), device=qc.device, dtype=qc.dtype)
        k_frames = torch.empty((T, BH, N, D), device=qc.device, dtype=qc.dtype)
        v_frames = torch.empty((T, BH, N, D), device=qc.device, dtype=qc.dtype)
        rstd_q = torch.empty((T, BH, N), device=qc.device, dtype=torch.float32)
        rstd_k = torch.empty((T, BH, N), device=qc.device, dtype=torch.float32)

        BLOCK_N = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(H, BLOCK_H), B * T)
        _yaad_qkv_prep_fwd_kernel[grid](
            qc, kc, vc, cosc, sinc,
            q_frames, k_frames, v_frames, rstd_q, rstd_k,
            B, L, int(R), int(T), int(N),
            H=H, HALF_D=HALF_D, eps=float(eps), USE_ROPE=bool(use_rope),
            BLOCK_N=BLOCK_N, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )

        if R > 0:
            qp_f = qc[:, :R].float()
            kp_f = kc[:, :R].float()
            rstd_qp = torch.rsqrt(qp_f.square().mean(dim=-1) + float(eps))  # [B, R, H]
            rstd_kp = torch.rsqrt(kp_f.square().mean(dim=-1) + float(eps))
            q_pre = (qp_f * rstd_qp.unsqueeze(-1)).to(dtype=qc.dtype).permute(0, 2, 1, 3).reshape(BH, R, D).contiguous()
            k_pre = (kp_f * rstd_kp.unsqueeze(-1)).to(dtype=kc.dtype).permute(0, 2, 1, 3).reshape(BH, R, D).contiguous()
            v_pre = vc[:, :R].permute(0, 2, 1, 3).reshape(BH, R, D).contiguous()
            rstd_q_pre = rstd_qp.permute(0, 2, 1).reshape(BH, R).contiguous()
            rstd_k_pre = rstd_kp.permute(0, 2, 1).reshape(BH, R).contiguous()
        else:
            q_pre = qc.new_empty(0)
            k_pre = kc.new_empty(0)
            v_pre = vc.new_empty(0)
            rstd_q_pre = rstd_q.new_empty(0)
            rstd_k_pre = rstd_k.new_empty(0)

        return q_frames, k_frames, v_frames, q_pre, k_pre, v_pre, rstd_q, rstd_k, rstd_q_pre, rstd_k_pre

    @_yaad_qkv_prep_fwd_op.register_fake
    def _(q_all, k_all, v_all, cos, sin, R, T, N, use_rope, eps):
        B, _L, H, D = q_all.shape
        BH = B * H
        dev = q_all.device
        dt = q_all.dtype
        return (
            torch.empty((T, BH, N, D), device=dev, dtype=dt),
            torch.empty((T, BH, N, D), device=dev, dtype=dt),
            torch.empty((T, BH, N, D), device=dev, dtype=dt),
            torch.empty((BH, R, D), device=dev, dtype=dt) if R > 0 else q_all.new_empty(0),
            torch.empty((BH, R, D), device=dev, dtype=dt) if R > 0 else k_all.new_empty(0),
            torch.empty((BH, R, D), device=dev, dtype=dt) if R > 0 else v_all.new_empty(0),
            torch.empty((T, BH, N), device=dev, dtype=torch.float32),
            torch.empty((T, BH, N), device=dev, dtype=torch.float32),
            torch.empty((BH, R), device=dev, dtype=torch.float32) if R > 0 else torch.empty((0,), device=dev, dtype=torch.float32),
            torch.empty((BH, R), device=dev, dtype=torch.float32) if R > 0 else torch.empty((0,), device=dev, dtype=torch.float32),
        )

    @torch.library.custom_op("second_opt::yaad_qkv_prep_v1_bwd", mutates_args=())
    def _yaad_qkv_prep_bwd_op(
        q_frames: torch.Tensor,
        k_frames: torch.Tensor,
        q_pre: torch.Tensor,
        k_pre: torch.Tensor,
        rstd_q: torch.Tensor,
        rstd_k: torch.Tensor,
        rstd_q_pre: torch.Tensor,
        rstd_k_pre: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        dq_frames: torch.Tensor,
        dk_frames: torch.Tensor,
        dv_frames: torch.Tensor,
        dq_pre: torch.Tensor,
        dk_pre: torch.Tensor,
        dv_pre: torch.Tensor,
        B: int,
        H: int,
        R: int,
        T: int,
        N: int,
        use_rope: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        D = int(q_frames.shape[-1])
        HALF_D = D // 2
        L = int(R) + int(T) * int(N)
        dev = q_frames.device
        dt = q_frames.dtype

        dq_in = torch.empty((B, L, H, D), device=dev, dtype=dt)
        dk_in = torch.empty((B, L, H, D), device=dev, dtype=dt)
        dv_in = torch.empty((B, L, H, D), device=dev, dtype=dt)

        BLOCK_N = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(H, BLOCK_H), B * T)
        _yaad_qkv_prep_bwd_kernel[grid](
            q_frames.contiguous(), k_frames.contiguous(),
            rstd_q.contiguous(), rstd_k.contiguous(),
            cos.float().contiguous(), sin.float().contiguous(),
            dq_frames.contiguous(), dk_frames.contiguous(), dv_frames.contiguous(),
            dq_in, dk_in, dv_in,
            int(B), L, int(R), int(T), int(N),
            H=H, HALF_D=HALF_D, USE_ROPE=bool(use_rope),
            BLOCK_N=BLOCK_N, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )

        if R > 0:
            uq = q_pre.float()
            duq = dq_pre.float()
            cq = (duq * uq).mean(dim=-1, keepdim=True)
            dqp = ((duq - uq * cq) * rstd_q_pre.unsqueeze(-1)).to(dtype=dt)
            dq_in[:, :R].copy_(dqp.view(B, H, R, D).permute(0, 2, 1, 3))

            uk = k_pre.float()
            duk = dk_pre.float()
            ck = (duk * uk).mean(dim=-1, keepdim=True)
            dkp = ((duk - uk * ck) * rstd_k_pre.unsqueeze(-1)).to(dtype=dt)
            dk_in[:, :R].copy_(dkp.view(B, H, R, D).permute(0, 2, 1, 3))

            dv_in[:, :R].copy_(dv_pre.view(B, H, R, D).permute(0, 2, 1, 3))

        return dq_in, dk_in, dv_in

    @_yaad_qkv_prep_bwd_op.register_fake
    def _(
        q_frames, k_frames, q_pre, k_pre, rstd_q, rstd_k, rstd_q_pre, rstd_k_pre,
        cos, sin, dq_frames, dk_frames, dv_frames, dq_pre, dk_pre, dv_pre,
        B, H, R, T, N, use_rope,
    ):
        D = int(q_frames.shape[-1])
        L = int(R) + int(T) * int(N)
        dev = q_frames.device
        dt = q_frames.dtype
        return (
            torch.empty((B, L, H, D), device=dev, dtype=dt),
            torch.empty((B, L, H, D), device=dev, dtype=dt),
            torch.empty((B, L, H, D), device=dev, dtype=dt),
        )

    def _yaad_qkv_prep_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        q_all, _k_all, _v_all, cos, sin, R, T, N, use_rope, _eps = inputs
        q_frames, k_frames, _v_frames, q_pre, k_pre, _v_pre, rstd_q, rstd_k, rstd_q_pre, rstd_k_pre = output
        B, _L, H, _D = q_all.shape
        ctx.save_for_backward(q_frames, k_frames, q_pre, k_pre, rstd_q, rstd_k, rstd_q_pre, rstd_k_pre, cos, sin)
        ctx.meta = (int(B), int(H), int(R), int(T), int(N), bool(use_rope))

    def _yaad_qkv_prep_bwd(
        ctx: Any,
        dq_frames: torch.Tensor | None,
        dk_frames: torch.Tensor | None,
        dv_frames: torch.Tensor | None,
        dq_pre: torch.Tensor | None,
        dk_pre: torch.Tensor | None,
        dv_pre: torch.Tensor | None,
        _drq: Any,
        _drk: Any,
        _drqp: Any,
        _drkp: Any,
    ):
        q_frames, k_frames, q_pre, k_pre, rstd_q, rstd_k, rstd_q_pre, rstd_k_pre, cos, sin = ctx.saved_tensors
        B, H, R, T, N, use_rope = ctx.meta
        dqf = dq_frames if dq_frames is not None else torch.zeros_like(q_frames)
        dkf = dk_frames if dk_frames is not None else torch.zeros_like(k_frames)
        dvf = dv_frames if dv_frames is not None else torch.zeros_like(q_frames)
        dqp = dq_pre if (R > 0 and dq_pre is not None) else (torch.zeros_like(q_pre) if R > 0 else q_pre)
        dkp = dk_pre if (R > 0 and dk_pre is not None) else (torch.zeros_like(k_pre) if R > 0 else k_pre)
        dvp = dv_pre if (R > 0 and dv_pre is not None) else (torch.zeros_like(q_pre) if R > 0 else q_pre)
        dq, dk, dv = _yaad_qkv_prep_bwd_op(
            q_frames, k_frames, q_pre, k_pre, rstd_q, rstd_k, rstd_q_pre, rstd_k_pre,
            cos, sin, dqf, dkf, dvf, dqp, dkp, dvp, B, H, R, T, N, use_rope,
        )
        return dq, dk, dv, None, None, None, None, None, None, None

    _yaad_qkv_prep_fwd_op.register_autograd(
        _yaad_qkv_prep_bwd, setup_context=_yaad_qkv_prep_setup_ctx
    )

    def _yaad_qkv_prep_fwd_autocast_cuda(q_all, k_all, v_all, cos, sin, R, T, N, use_rope, eps):
        with torch.amp.autocast("cuda", enabled=False):
            return _yaad_qkv_prep_fwd_op(q_all, k_all, v_all, cos, sin, R, T, N, use_rope, eps)

    def _yaad_qkv_prep_bwd_autocast_cuda(
        q_frames, k_frames, q_pre, k_pre, rstd_q, rstd_k, rstd_q_pre, rstd_k_pre,
        cos, sin, dq_frames, dk_frames, dv_frames, dq_pre, dk_pre, dv_pre,
        B, H, R, T, N, use_rope,
    ):
        with torch.amp.autocast("cuda", enabled=False):
            return _yaad_qkv_prep_bwd_op(
                q_frames, k_frames, q_pre, k_pre, rstd_q, rstd_k, rstd_q_pre, rstd_k_pre,
                cos, sin, dq_frames, dk_frames, dv_frames, dq_pre, dk_pre, dv_pre,
                B, H, R, T, N, use_rope,
            )

    _SECOND_OPT_YAAD_AUTOCAST_LIB.impl("yaad_qkv_prep_v1_fwd", _yaad_qkv_prep_fwd_autocast_cuda, "AutocastCUDA")
    _SECOND_OPT_YAAD_AUTOCAST_LIB.impl("yaad_qkv_prep_v1_bwd", _yaad_qkv_prep_bwd_autocast_cuda, "AutocastCUDA")

    # -------------------------------------------------------------------------
    # Kernel 4: Fused Zero-Atomic `DAM + Skip + Head-RMSNorm + Transpose` (`yaad_post_readout_v1`)
    # -------------------------------------------------------------------------

    @triton.jit
    def _yaad_post_readout_fwd_kernel(
        o_sp_ptr,           # [T, B*H, N, D]
        v_sp_ptr,           # [T, B*H, N, D]
        dam_ptr,            # [B, L, H]
        w_ptr,              # [D] fp32
        ds_ptr,             # [H] fp32
        out_ptr,            # [B, L, H, D]
        rstd_ptr,           # [B, L, H] fp32
        B, L, R, T, N,
        H: tl.constexpr,
        D: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        B64 = tl.full((), B, tl.int64)
        L64 = tl.full((), L, tl.int64)
        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), D, tl.int64)

        b = bt // T64
        t = bt - b * T64

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < D64
        m = n_mask[:, None] & d_mask[None, :]

        wn = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        bl_offs = b * L64 + (R64 + t * N64 + n_offs)
        tb = t * B64 + b

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                tbh = tb * H64 + h64
                sp_base = (tbh * N64 + n_offs[:, None]) * D64
                blh = bl_offs * H64 + h64
                out_base = blh[:, None] * D64

                om_r = tl.load(o_sp_ptr + sp_base + d_offs[None, :], mask=m, other=0.0)
                vs_r = tl.load(v_sp_ptr + sp_base + d_offs[None, :], mask=m, other=0.0)
                dam_l = tl.load(dam_ptr + blh, mask=n_mask, other=0.0).to(tl.float32)
                ds = tl.load(ds_ptr + h64).to(tl.float32)

                dam_w = 2.0 * tl.sigmoid(dam_l)
                z = dam_w[:, None] * om_r.to(tl.float32) + ds * vs_r.to(tl.float32)
                ms = tl.sum(z * z, axis=1) / D
                rstd = tl.math.rsqrt(ms + eps)
                tl.store(rstd_ptr + blh, rstd, mask=n_mask)
                y = z * rstd[:, None] * wn[None, :]
                tl.store(out_ptr + out_base + d_offs[None, :], y.to(om_r.dtype), mask=m)

    @triton.jit
    def _yaad_post_readout_bwd_kernel(
        o_sp_ptr, v_sp_ptr, dam_ptr, w_ptr, ds_ptr, dy_ptr, rstd_ptr,
        do_sp_ptr, dv_sp_ptr, ddam_ptr,
        dw_part_ptr, dds_part_ptr,
        B, L, R, T, N, N_TILES, N_SPLITS_N, N_H_TILES, BT,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-atomic striped backward streaming along N per head."""
        pid_ns = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        B64 = tl.full((), B, tl.int64)
        L64 = tl.full((), L, tl.int64)
        R64 = tl.full((), R, tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), D, tl.int64)
        BT64 = tl.full((), BT, tl.int64)
        NH64 = tl.full((), N_H_TILES, tl.int64)

        b = bt // T64
        t = bt - b * T64
        tb = t * B64 + b

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D64
        wn = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                ds = tl.load(ds_ptr + h64).to(tl.float32)
                dds_h = tl.zeros((), dtype=tl.float32)
                tbh = tb * H64 + h64
                sp_head = tbh * (N64 * D64)

                for tile_n in range(pid_ns, N_TILES, N_SPLITS_N):
                    n_offs = tl.full((), 1, tl.int64) * tile_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
                    n_mask = n_offs < N64
                    m = n_mask[:, None] & d_mask[None, :]

                    sp_base = sp_head + n_offs[:, None] * D64
                    bl_offs = b * L64 + (R64 + t * N64 + n_offs)
                    blh = bl_offs * H64 + h64
                    out_base = blh[:, None] * D64

                    om_r = tl.load(o_sp_ptr + sp_base + d_offs[None, :], mask=m, other=0.0)
                    vs_r = tl.load(v_sp_ptr + sp_base + d_offs[None, :], mask=m, other=0.0)
                    dy_r = tl.load(dy_ptr + out_base + d_offs[None, :], mask=m, other=0.0)
                    dam_l = tl.load(dam_ptr + blh, mask=n_mask, other=0.0).to(tl.float32)
                    rstd = tl.load(rstd_ptr + blh, mask=n_mask, other=0.0).to(tl.float32)

                    om = om_r.to(tl.float32)
                    vs = vs_r.to(tl.float32)
                    dy = dy_r.to(tl.float32)
                    dam_sig = tl.sigmoid(dam_l)
                    dam_w = 2.0 * dam_sig

                    z = dam_w[:, None] * om + ds * vs
                    zh = z * rstd[:, None]
                    dw_acc += tl.sum(tl.where(m, dy * zh, 0.0), axis=0)
                    wdy = dy * wn[None, :]
                    c = tl.sum(wdy * zh, axis=1) / D
                    dz = (wdy - zh * c[:, None]) * rstd[:, None]

                    dds_h += tl.sum(tl.sum(tl.where(m, dz * vs, 0.0), axis=1), axis=0)
                    ddam_w = tl.sum(tl.where(m, dz * om, 0.0), axis=1)
                    ddam_l = ddam_w * (2.0 * dam_sig * (1.0 - dam_sig))

                    tl.store(ddam_ptr + blh, ddam_l.to(dam_ptr.dtype.element_ty), mask=n_mask)
                    tl.store(do_sp_ptr + sp_base + d_offs[None, :], (dz * dam_w[:, None]).to(om_r.dtype), mask=m)
                    tl.store(dv_sp_ptr + sp_base + d_offs[None, :], (dz * ds).to(vs_r.dtype), mask=m)

                tl.store(dds_part_ptr + (pid_ns * BT64 + bt) * H64 + h64, dds_h)

        prog_id = (pid_ns * BT64 + bt) * NH64 + pid_h
        tl.store(dw_part_ptr + prog_id * D64 + d_offs, dw_acc, mask=d_mask)

    @torch.library.custom_op("second_opt::yaad_post_readout_v1_fwd", mutates_args=())
    def _yaad_post_readout_fwd_op(
        o_frames: torch.Tensor,     # [T, BH, N, D]
        v_frames: torch.Tensor,     # [T, BH, N, D]
        o_pre: torch.Tensor,        # [BH, R, D] (empty if R==0)
        v_pre: torch.Tensor,        # [BH, R, D] (empty if R==0)
        dam_logits: torch.Tensor,   # [B, L, H]
        o_norm_w: torch.Tensor,     # [D]
        d_skip: torch.Tensor,       # [H]
        eps: float,
        R: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, H = dam_logits.shape
        T, _BH, N, D = o_frames.shape
        oc = o_frames.contiguous()
        vc = v_frames.contiguous()
        damc = dam_logits.contiguous()
        wc = o_norm_w.float().contiguous()
        dsc = d_skip.float().contiguous()

        out = torch.empty((B, L, H, D), device=oc.device, dtype=oc.dtype)
        rstd = torch.empty((B, L, H), device=oc.device, dtype=torch.float32)

        BLOCK_N = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_D = triton.next_power_of_2(D)
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(H, BLOCK_H), B * T)
        _yaad_post_readout_fwd_kernel[grid](
            oc, vc, damc, wc, dsc, out, rstd,
            B, L, int(R), T, N,
            H=H, D=D, eps=float(eps),
            BLOCK_N=BLOCK_N, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D,
            num_warps=4,
        )

        if R > 0:
            op_4d = o_pre.view(B, H, R, D).permute(0, 2, 1, 3).float()
            vp_4d = v_pre.view(B, H, R, D).permute(0, 2, 1, 3).float()
            dam_w_pre = (2.0 * torch.sigmoid(damc[:, :R].float())).unsqueeze(-1)
            z_pre = dam_w_pre * op_4d + dsc.view(1, 1, H, 1) * vp_4d
            rstd_pre = torch.rsqrt(z_pre.square().mean(dim=-1) + float(eps))
            y_pre = (z_pre * rstd_pre.unsqueeze(-1) * wc.view(1, 1, 1, D)).to(dtype=oc.dtype)
            out[:, :R].copy_(y_pre)
            rstd[:, :R].copy_(rstd_pre)

        return out, rstd

    @_yaad_post_readout_fwd_op.register_fake
    def _(o_frames, v_frames, o_pre, v_pre, dam_logits, o_norm_w, d_skip, eps, R):
        B, L, H = dam_logits.shape
        D = int(o_frames.shape[-1])
        return (
            torch.empty((B, L, H, D), device=o_frames.device, dtype=o_frames.dtype),
            torch.empty((B, L, H), device=o_frames.device, dtype=torch.float32),
        )

    @torch.library.custom_op("second_opt::yaad_post_readout_v1_bwd", mutates_args=())
    def _yaad_post_readout_bwd_op(
        dy: torch.Tensor,
        o_frames: torch.Tensor,
        v_frames: torch.Tensor,
        o_pre: torch.Tensor,
        v_pre: torch.Tensor,
        dam_logits: torch.Tensor,
        o_norm_w: torch.Tensor,
        d_skip: torch.Tensor,
        rstd: torch.Tensor,
        R: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, H = dam_logits.shape
        T, BH, N, D = o_frames.shape
        BT = B * T
        oc = o_frames.contiguous()
        vc = v_frames.contiguous()
        damc = dam_logits.contiguous()
        wc = o_norm_w.float().contiguous()
        dsc = d_skip.float().contiguous()
        dyc = dy.contiguous()
        rstdc = rstd.contiguous()

        do_sp = torch.empty_like(oc)
        dv_sp = torch.empty_like(vc)
        ddam = torch.empty_like(damc)

        BLOCK_N = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_D = triton.next_power_of_2(D)
        n_tiles = triton.cdiv(N, BLOCK_N)
        n_h_tiles = triton.cdiv(H, BLOCK_H)
        n_splits_n = min(n_tiles, max(1, 592 // max(1, BT * n_h_tiles)))

        dw_part = torch.empty((n_splits_n * BT * n_h_tiles, D), device=oc.device, dtype=torch.float32)
        dds_part = torch.empty((n_splits_n * BT, H), device=oc.device, dtype=torch.float32)

        grid = (n_splits_n, n_h_tiles, BT)
        _yaad_post_readout_bwd_kernel[grid](
            oc, vc, damc, wc, dsc, dyc, rstdc,
            do_sp, dv_sp, ddam, dw_part, dds_part,
            B, L, int(R), T, N, n_tiles, n_splits_n, n_h_tiles, BT,
            H=H, D=D, BLOCK_N=BLOCK_N, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D,
            num_warps=4,
        )

        dw = dw_part.sum(dim=0)
        dds = dds_part.sum(dim=0)

        if R > 0:
            op_4d = o_pre.view(B, H, R, D).permute(0, 2, 1, 3).float()
            vp_4d = v_pre.view(B, H, R, D).permute(0, 2, 1, 3).float()
            dy_pre = dyc[:, :R].float()
            rstd_pre = rstdc[:, :R].unsqueeze(-1)
            dam_sig_p = torch.sigmoid(damc[:, :R].float())
            dam_w_p = (2.0 * dam_sig_p).unsqueeze(-1)
            z_p = dam_w_p * op_4d + dsc.view(1, 1, H, 1) * vp_4d
            zh_p = z_p * rstd_pre
            dw = dw + (dy_pre * zh_p).sum(dim=(0, 1, 2))
            wdy_p = dy_pre * wc.view(1, 1, 1, D)
            c_p = (wdy_p * zh_p).mean(dim=-1, keepdim=True)
            dz_p = (wdy_p - zh_p * c_p) * rstd_pre
            dds = dds + (dz_p * vp_4d).sum(dim=(0, 1, 3))
            ddam_p = (dz_p * op_4d).sum(dim=-1) * (2.0 * dam_sig_p * (1.0 - dam_sig_p))
            ddam[:, :R].copy_(ddam_p.to(dtype=damc.dtype))
            do_pre = (dz_p * dam_w_p).to(dtype=oc.dtype).permute(0, 2, 1, 3).reshape(BH, R, D).contiguous()
            dv_pre = (dz_p * dsc.view(1, 1, H, 1)).to(dtype=vc.dtype).permute(0, 2, 1, 3).reshape(BH, R, D).contiguous()
        else:
            do_pre = oc.new_empty(0)
            dv_pre = vc.new_empty(0)

        return do_sp, dv_sp, do_pre, dv_pre, ddam, dw.to(dtype=o_norm_w.dtype), dds.to(dtype=d_skip.dtype)

    @_yaad_post_readout_bwd_op.register_fake
    def _(dy, o_frames, v_frames, o_pre, v_pre, dam_logits, o_norm_w, d_skip, rstd, R):
        return (
            torch.empty_like(o_frames),
            torch.empty_like(v_frames),
            torch.empty_like(o_pre) if R > 0 else o_frames.new_empty(0),
            torch.empty_like(v_pre) if R > 0 else v_frames.new_empty(0),
            torch.empty_like(dam_logits),
            torch.empty_like(o_norm_w),
            torch.empty_like(d_skip),
        )

    def _yaad_post_readout_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        o_frames, v_frames, o_pre, v_pre, dam_logits, o_norm_w, d_skip, _eps, R = inputs
        _out, rstd = output
        ctx.save_for_backward(o_frames, v_frames, o_pre, v_pre, dam_logits, o_norm_w, d_skip, rstd)
        ctx.R = int(R)

    def _yaad_post_readout_bwd(ctx: Any, dy: torch.Tensor | None, _drstd: Any):
        o_frames, v_frames, o_pre, v_pre, dam_logits, o_norm_w, d_skip, rstd = ctx.saved_tensors
        R = ctx.R
        B, L, H = dam_logits.shape
        D = int(o_frames.shape[-1])
        dya = dy if dy is not None else torch.zeros((B, L, H, D), device=o_frames.device, dtype=o_frames.dtype)
        do_sp, dv_sp, do_pre, dv_pre, ddam, dw, dds = _yaad_post_readout_bwd_op(
            dya, o_frames, v_frames, o_pre, v_pre, dam_logits, o_norm_w, d_skip, rstd, R
        )
        return do_sp, dv_sp, (do_pre if R > 0 else None), (dv_pre if R > 0 else None), ddam, dw, dds, None, None

    _yaad_post_readout_fwd_op.register_autograd(
        _yaad_post_readout_bwd, setup_context=_yaad_post_readout_setup_ctx
    )

    def _yaad_post_readout_fwd_autocast_cuda(o_frames, v_frames, o_pre, v_pre, dam_logits, o_norm_w, d_skip, eps, R):
        with torch.amp.autocast("cuda", enabled=False):
            return _yaad_post_readout_fwd_op(o_frames, v_frames, o_pre, v_pre, dam_logits, o_norm_w, d_skip, eps, R)

    def _yaad_post_readout_bwd_autocast_cuda(dy, o_frames, v_frames, o_pre, v_pre, dam_logits, o_norm_w, d_skip, rstd, R):
        with torch.amp.autocast("cuda", enabled=False):
            return _yaad_post_readout_bwd_op(dy, o_frames, v_frames, o_pre, v_pre, dam_logits, o_norm_w, d_skip, rstd, R)

    _SECOND_OPT_YAAD_AUTOCAST_LIB.impl("yaad_post_readout_v1_fwd", _yaad_post_readout_fwd_autocast_cuda, "AutocastCUDA")
    _SECOND_OPT_YAAD_AUTOCAST_LIB.impl("yaad_post_readout_v1_bwd", _yaad_post_readout_bwd_autocast_cuda, "AutocastCUDA")

    # -------------------------------------------------------------------------
    # Kernel 5: Single-Dispatch Fused T-Frame `Y-128` Recurrence Op (`yaad_recurrence_v1`)
    #   Eliminates per-frame Python autograd dispatch, SelectBackward0 zero_/add_
    #   bloat (-2.3 ms GPU, -0.5 GiB peak bwd VRAM), and per-frame allocator churn!
    # -------------------------------------------------------------------------

    def _recurrence_n_upd(T: int, has_anchor: bool, R: int, return_state: bool) -> int:
        if R > 0 or return_state:
            return T
        if not has_anchor:
            return max(1, T - 1)
        return max(0, T - 1)

    @torch.library.custom_op("second_opt::yaad_recurrence_v1_fwd", mutates_args=())
    def _yaad_recurrence_fwd_op(
        q_frames: torch.Tensor,     # [T, BH, N, 128] bf16
        k_frames: torch.Tensor,     # [T, BH, N, 128] bf16
        v_frames: torch.Tensor,     # [T, BH, N, 128] bf16
        q_pre: torch.Tensor,        # [BH, R, 128] bf16 (empty if R==0)
        k_pre: torch.Tensor,        # [BH, R, 128] bf16 (empty if R==0)
        v_pre: torch.Tensor,        # [BH, R, 128] bf16 (empty if R==0)
        pi_0: torch.Tensor,         # [BH, R+N, 1] fp32
        pi_online: torch.Tensor,    # [T, BH, N, 1] fp32
        eta_0: torch.Tensor,        # [3*BH] fp32
        step_all: torch.Tensor,     # [T, 3*BH] fp32
        lam_el: torch.Tensor,       # [3*BH] fp32
        delta_h: torch.Tensor,      # [BH, 1, 1] fp32
        norm0: torch.Tensor,        # [3*BH] fp32
        w_init: torch.Tensor,       # [BH, 128, 384] fp32
        w_anc_init: torch.Tensor,   # [BH, 128, 384] fp32 (empty if not has_anchor)
        f0_init: torch.Tensor,      # [3*BH, 128, 128] bf16 (empty if not has_anchor)
        has_anchor: bool,
        R: int,
        return_state: bool,
        ns_steps: int,
        huber_mode: int,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        T, BH, N, D = q_frames.shape
        M = 3 * BH
        dev = q_frames.device
        qf = q_frames.contiguous()
        kf = k_frames.contiguous()
        vf = v_frames.contiguous()
        pi0c = pi_0.float().contiguous()
        pioc = pi_online.float().contiguous()
        eta0c = eta_0.float().reshape(M).contiguous()
        stepc = step_all.float().reshape(T, M).contiguous()
        lamc = lam_el.float().reshape(M).contiguous()
        deltac = delta_h.float().contiguous()
        norm0c = norm0.float().reshape(M).contiguous()
        w_cur = w_init.float().contiguous()

        n_upd = _recurrence_n_upd(T, has_anchor, R, return_state)
        n_upd_alloc = max(1, n_upd)
        o_frames = torch.empty_like(qf)
        W_hist = torch.empty((T, BH, D, 3 * D), device=dev, dtype=torch.float32)
        X_hist = torch.empty((n_upd_alloc, M, int(ns_steps), D, D), device=dev, dtype=torch.bfloat16)
        r_g_hist = torch.empty((n_upd_alloc, M), device=dev, dtype=torch.float32)
        need_w_final = (R > 0) or return_state or (T == 1 and not has_anchor)
        W_final = torch.empty((BH, D, 3 * D), device=dev, dtype=torch.float32) if need_w_final else w_cur.new_empty(1)
        F0_out = torch.empty((M, D, D), device=dev, dtype=torch.bfloat16) if not has_anchor else qf.new_empty(1)

        # Single-frame transient scratch buffers reused across all T frames (zero per-frame allocs!)
        W_bf = torch.empty((BH, D, 3 * D), device=dev, dtype=torch.bfloat16)
        UG_buf = torch.empty((BH, N, 2 * D), device=dev, dtype=torch.bfloat16)
        H_buf = torch.empty((BH, N, D), device=dev, dtype=torch.bfloat16)
        Y_buf = torch.empty((BH, N, D), device=dev, dtype=torch.bfloat16)
        dY_buf = torch.empty((BH, N, D), device=dev, dtype=torch.bfloat16)
        dH_buf = torch.empty((BH, N, D), device=dev, dtype=torch.bfloat16)
        dUG_buf = torch.empty((BH, N, 2 * D), device=dev, dtype=torch.bfloat16)
        G_buf = torch.empty((BH, D, 3 * D), device=dev, dtype=torch.bfloat16)
        dummy_f32 = w_cur.new_empty(1)
        dummy_bf = qf.new_empty(1)

        w_anc_ref = w_anc_init.float().contiguous() if has_anchor else dummy_f32
        f0_ref = f0_init.to(dtype=torch.bfloat16).contiguous() if has_anchor else F0_out
        has_anc = bool(has_anchor)

        for t in range(T):
            W_hist[t].copy_(w_cur)
            if t == 0 and not has_anc:
                W_bf.copy_(w_cur)
                if R > 0:
                    k_0 = torch.cat([k_pre, kf[0]], dim=1)
                    v_0 = torch.cat([v_pre, vf[0]], dim=1)
                    G_0 = _swiglu_huber_fwd_core(k_0, v_0, pi0c, W_bf, deltac, int(huber_mode))
                else:
                    W_ug = W_bf[:, :, : 2 * D]
                    W_dn = W_bf[:, :, 2 * D :]
                    torch.bmm(kf[0], W_ug, out=UG_buf)
                    _launch_swiglu_act(UG_buf, out=H_buf)
                    torch.bmm(H_buf, W_dn, out=Y_buf)
                    _launch_huber_weighted_dy(Y_buf, vf[0], pi0c, deltac, int(huber_mode), out=dY_buf)
                    torch.bmm(H_buf.transpose(-1, -2), dY_buf, out=G_buf[:, :, 2 * D :])
                    torch.bmm(dY_buf, W_dn.transpose(-1, -2), out=dH_buf)
                    _launch_swiglu_dug_packed(dH_buf, UG_buf, out=dUG_buf)
                    torch.bmm(kf[0].transpose(-1, -2), dUG_buf, out=G_buf[:, :, : 2 * D])
                    G_0 = G_buf

                w_next = W_hist[1] if T > 1 else W_final
                _yaad_ns3_ettt_128_fwd_kernel[(M,)](
                    G_0, W_hist[0], dummy_f32, dummy_bf,
                    eta0c, dummy_f32, norm0c,
                    w_next, X_hist[0], r_g_hist[0], F0_out,
                    BH, int(ns_steps),
                    EPS=1e-12, IS_T0=True, PACKED_3D=True, D=128,
                    num_warps=8, num_stages=1,
                )
                w_cur = w_next
                w_anc_ref = w_next
                f0_ref = F0_out
                has_anc = True

                # Query at t=0 uses W_1 (after prompt imprinting!)
                W_bf.copy_(w_cur)
                torch.bmm(qf[0], W_bf[:, :, : 2 * D], out=UG_buf)
                _launch_swiglu_act(UG_buf, out=H_buf)
                torch.bmm(H_buf, W_bf[:, :, 2 * D :], out=o_frames[0])
            else:
                W_bf.copy_(w_cur)
                W_ug = W_bf[:, :, : 2 * D]
                W_dn = W_bf[:, :, 2 * D :]

                # Causal query on W_t
                torch.bmm(qf[t], W_ug, out=UG_buf)
                _launch_swiglu_act(UG_buf, out=H_buf)
                torch.bmm(H_buf, W_dn, out=o_frames[t])

                if (t == T - 1) and (R == 0) and (not return_state):
                    continue

                # Huber grad on W_t -> NS-3 + ETTT + FrobPreserve -> W_{t+1}
                torch.bmm(kf[t], W_ug, out=UG_buf)
                _launch_swiglu_act(UG_buf, out=H_buf)
                torch.bmm(H_buf, W_dn, out=Y_buf)
                _launch_huber_weighted_dy(Y_buf, vf[t], pioc[t], deltac, int(huber_mode), out=dY_buf)
                torch.bmm(H_buf.transpose(-1, -2), dY_buf, out=G_buf[:, :, 2 * D :])
                torch.bmm(dY_buf, W_dn.transpose(-1, -2), out=dH_buf)
                _launch_swiglu_dug_packed(dH_buf, UG_buf, out=dUG_buf)
                torch.bmm(kf[t].transpose(-1, -2), dUG_buf, out=G_buf[:, :, : 2 * D])

                w_next = W_hist[t + 1] if (t + 1 < T) else W_final
                _yaad_ns3_ettt_128_fwd_kernel[(M,)](
                    G_buf, W_hist[t], w_anc_ref, f0_ref,
                    stepc[t], lamc, norm0c,
                    w_next, X_hist[t], r_g_hist[t], dummy_bf,
                    BH, int(ns_steps),
                    EPS=1e-12, IS_T0=False, PACKED_3D=True, D=128,
                    num_warps=8, num_stages=1,
                )
                w_cur = w_next

        if R > 0:
            W_bf.copy_(W_final)
            UG_pre = torch.bmm(q_pre.contiguous(), W_bf[:, :, : 2 * D])
            H_pre = _launch_swiglu_act(UG_pre)
            o_pre = torch.bmm(H_pre, W_bf[:, :, 2 * D :])
        else:
            o_pre = qf.new_empty(0)

        W_anc_out = w_anc_ref.clone() if return_state else w_cur.new_empty(1)
        return o_frames, o_pre, W_final, W_anc_out, F0_out, W_hist, X_hist, r_g_hist

    @_yaad_recurrence_fwd_op.register_fake
    def _(
        q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
        pi_0, pi_online, eta_0, step_all, lam_el, delta_h, norm0,
        w_init, w_anc_init, f0_init,
        has_anchor, R, return_state, ns_steps, huber_mode,
    ):
        T, BH, N, D = q_frames.shape
        M = 3 * BH
        dev = q_frames.device
        n_upd = max(1, _recurrence_n_upd(T, has_anchor, R, return_state))
        need_w_final = (R > 0) or return_state or (T == 1 and not has_anchor)
        return (
            torch.empty((T, BH, N, D), device=dev, dtype=q_frames.dtype),
            torch.empty((BH, R, D), device=dev, dtype=q_frames.dtype) if R > 0 else q_frames.new_empty(0),
            torch.empty((BH, D, 3 * D), device=dev, dtype=torch.float32) if need_w_final else torch.empty((1,), device=dev, dtype=torch.float32),
            torch.empty((BH, D, 3 * D), device=dev, dtype=torch.float32) if return_state else torch.empty((1,), device=dev, dtype=torch.float32),
            torch.empty((M, D, D), device=dev, dtype=torch.bfloat16) if not has_anchor else q_frames.new_empty(1),
            torch.empty((T, BH, D, 3 * D), device=dev, dtype=torch.float32),
            torch.empty((n_upd, M, int(ns_steps), D, D), device=dev, dtype=torch.bfloat16),
            torch.empty((n_upd, M), device=dev, dtype=torch.float32),
        )

    @torch.library.custom_op("second_opt::yaad_recurrence_v1_bwd", mutates_args=())
    def _yaad_recurrence_bwd_op(
        do_frames: torch.Tensor,
        do_pre: torch.Tensor,
        dW_final_ext: torch.Tensor,
        dW_anc_ext: torch.Tensor,
        has_dW_fin: bool,
        has_dW_anc: bool,
        q_frames: torch.Tensor,
        k_frames: torch.Tensor,
        v_frames: torch.Tensor,
        q_pre: torch.Tensor,
        k_pre: torch.Tensor,
        v_pre: torch.Tensor,
        pi_0: torch.Tensor,
        pi_online: torch.Tensor,
        eta_0: torch.Tensor,
        step_all: torch.Tensor,
        lam_el: torch.Tensor,
        delta_h: torch.Tensor,
        norm0: torch.Tensor,
        w_anc_init: torch.Tensor,
        f0_init: torch.Tensor,
        W_final: torch.Tensor,
        F0_out: torch.Tensor,
        W_hist: torch.Tensor,
        X_hist: torch.Tensor,
        r_g_hist: torch.Tensor,
        has_anchor: bool,
        R: int,
        return_state: bool,
        ns_steps: int,
        huber_mode: int,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        T, BH, N, D = q_frames.shape
        M = 3 * BH
        dev = q_frames.device
        qf = q_frames.contiguous()
        kf = k_frames.contiguous()
        vf = v_frames.contiguous()
        dof = do_frames.to(dtype=torch.bfloat16).contiguous()
        pi0c = pi_0.float().contiguous()
        pioc = pi_online.float().contiguous()
        eta0c = eta_0.float().reshape(M).contiguous()
        stepc = step_all.float().reshape(T, M).contiguous()
        lamc = lam_el.float().reshape(M).contiguous()
        deltac = delta_h.float().contiguous()
        norm0c = norm0.float().reshape(M).contiguous()

        dq_frames = torch.empty_like(qf)
        dk_frames = torch.empty_like(kf)
        dv_frames = torch.empty_like(vf)
        dq_pre = torch.zeros_like(q_pre) if R > 0 else qf.new_empty(0)
        dk_pre = torch.zeros_like(k_pre) if R > 0 else qf.new_empty(0)
        dv_pre = torch.zeros_like(v_pre) if R > 0 else qf.new_empty(0)
        dpi_0 = torch.zeros_like(pi0c)
        dpi_online = torch.zeros_like(pioc)
        deta_0 = torch.zeros((M,), device=dev, dtype=torch.float32)
        dstep_all = torch.zeros((T, M), device=dev, dtype=torch.float32)
        dlam_acc = torch.zeros((M,), device=dev, dtype=torch.float32)
        ddelta_acc = torch.zeros_like(deltac)
        dnorm0_acc = torch.zeros((M,), device=dev, dtype=torch.float32)

        use_dwf = bool(has_dW_fin) and (dW_final_ext.ndim == 3)
        use_dwa = bool(has_dW_anc) and (dW_anc_ext.ndim == 3)
        dW_cur = dW_final_ext.float().clone() if use_dwf else torch.zeros((BH, D, 3 * D), device=dev, dtype=torch.float32)
        dW_anc_acc = dW_anc_ext.float().clone() if use_dwa else torch.zeros((BH, D, 3 * D), device=dev, dtype=torch.float32)

        # Single-frame transient scratch reused across all T frames (zero per-frame allocs!)
        W_bf = torch.empty((BH, D, 3 * D), device=dev, dtype=torch.bfloat16)
        UG_buf = torch.empty((BH, N, 2 * D), device=dev, dtype=torch.bfloat16)
        H_buf = torch.empty((BH, N, D), device=dev, dtype=torch.bfloat16)
        Y_buf = torch.empty((BH, N, D), device=dev, dtype=torch.bfloat16)
        dY_buf = torch.empty((BH, N, D), device=dev, dtype=torch.bfloat16)
        dH_buf = torch.empty((BH, N, D), device=dev, dtype=torch.bfloat16)
        dUG_buf = torch.empty((BH, N, 2 * D), device=dev, dtype=torch.bfloat16)
        bar_dUG_buf = torch.empty((BH, N, 2 * D), device=dev, dtype=torch.bfloat16)
        bar_dH_buf = torch.empty((BH, N, D), device=dev, dtype=torch.bfloat16)
        bar_UG_buf = torch.empty((BH, N, 2 * D), device=dev, dtype=torch.bfloat16)
        bar_H_buf = torch.empty((BH, N, D), device=dev, dtype=torch.bfloat16)
        bar_dY_buf = torch.empty((BH, N, D), device=dev, dtype=torch.bfloat16)
        bar_Y_buf = torch.empty((BH, N, D), device=dev, dtype=torch.bfloat16)
        bar_G_buf = torch.empty((BH, D, 3 * D), device=dev, dtype=torch.bfloat16)
        dW_bf_tmp = torch.empty((BH, D, 3 * D), device=dev, dtype=torch.bfloat16)
        dW_ns_buf = torch.empty((BH, D, 3 * D), device=dev, dtype=torch.float32)
        dW_anc_tmp = torch.empty((BH, D, 3 * D), device=dev, dtype=torch.float32)
        dlam_tmp = torch.empty((M,), device=dev, dtype=torch.float32)
        dnorm0_tmp = torch.empty((M,), device=dev, dtype=torch.float32)
        dummy_f32 = dW_cur.new_empty(1)
        dummy_bf = qf.new_empty(1)

        if has_anchor:
            w_anc_ref = w_anc_init.float().contiguous()
            f0_ref = f0_init.to(dtype=torch.bfloat16).contiguous()
        else:
            w_anc_ref = W_hist[1] if T > 1 else W_final
            f0_ref = F0_out

        # Prefix readout backward (R > 0)
        if R > 0:
            W_bf.copy_(W_final)
            W_ug = W_bf[:, :, : 2 * D]
            W_dn = W_bf[:, :, 2 * D :]
            qpc = q_pre.contiguous()
            dopc = do_pre.to(dtype=torch.bfloat16).contiguous()
            UG_p = torch.bmm(qpc, W_ug)
            H_p = _launch_swiglu_act(UG_p)
            torch.bmm(H_p.transpose(-1, -2), dopc, out=dW_bf_tmp[:, :, 2 * D :])
            dH_p = torch.bmm(dopc, W_dn.transpose(-1, -2))
            dUG_p = _launch_swiglu_dug_packed(dH_p, UG_p)
            torch.bmm(qpc.transpose(-1, -2), dUG_p, out=dW_bf_tmp[:, :, : 2 * D])
            torch.bmm(dUG_p, W_ug.transpose(-1, -2), out=dq_pre)
            dW_cur.add_(dW_bf_tmp)

        # Reverse loop t = T-1 .. 0
        for t in range(T - 1, -1, -1):
            if t == 0 and not has_anchor:
                # 1. Query backward at t=0 on W_1 (= w_anc_ref)
                W_bf.copy_(w_anc_ref)
                W_ug = W_bf[:, :, : 2 * D]
                W_dn = W_bf[:, :, 2 * D :]
                torch.bmm(qf[0], W_ug, out=UG_buf)
                _launch_swiglu_act(UG_buf, out=H_buf)
                torch.bmm(H_buf.transpose(-1, -2), dof[0], out=dW_bf_tmp[:, :, 2 * D :])
                torch.bmm(dof[0], W_dn.transpose(-1, -2), out=dH_buf)
                _launch_swiglu_dug_packed(dH_buf, UG_buf, out=dUG_buf)
                torch.bmm(qf[0].transpose(-1, -2), dUG_buf, out=dW_bf_tmp[:, :, : 2 * D])
                torch.bmm(dUG_buf, W_ug.transpose(-1, -2), out=dq_frames[0])
                dW_cur.add_(dW_bf_tmp)

                # 2. Fold anchor adjoint into W_1 before t=0 NS-3 backward
                dW_cur.add_(dW_anc_acc)

                # 3. NS-3 + FrobPreserve backward at t=0 (IS_T0=True)
                _yaad_ns3_ettt_128_bwd_kernel[(M,)](
                    dW_cur, X_hist[0], r_g_hist[0],
                    W_hist[0], dummy_f32, dummy_bf,
                    eta0c, dummy_f32, norm0c,
                    bar_G_buf, dW_ns_buf, dummy_f32,
                    deta_0, dummy_f32, dnorm0_tmp,
                    BH, int(ns_steps),
                    EPS=1e-12, IS_T0=True, PACKED_3D=True, D=128,
                    num_warps=8, num_stages=1,
                )
                dnorm0_acc.add_(dnorm0_tmp)

                # 4. Huber grad backward at t=0 on W_0
                W_bf.copy_(W_hist[0])
                if R > 0:
                    k_0 = torch.cat([k_pre, kf[0]], dim=1)
                    v_0 = torch.cat([v_pre, vf[0]], dim=1)
                    bK0, bV0, bpi0, bW0, bd0 = _swiglu_huber_bwd_core(
                        bar_G_buf, k_0, v_0, pi0c, W_bf, torch.float32, deltac, int(huber_mode)
                    )
                    dk_pre.copy_(bK0[:, :R])
                    dk_frames[0].copy_(bK0[:, R:])
                    dv_pre.copy_(bV0[:, :R])
                    dv_frames[0].copy_(bV0[:, R:])
                    dpi_0.copy_(bpi0)
                    ddelta_acc.add_(bd0)
                    dW_cur = dW_ns_buf + bW0
                else:
                    W_ug = W_bf[:, :, : 2 * D]
                    W_dn = W_bf[:, :, 2 * D :]
                    bar_G_ug = bar_G_buf[:, :, : 2 * D]
                    bar_G_dn = bar_G_buf[:, :, 2 * D :]

                    torch.bmm(kf[0], W_ug, out=UG_buf)
                    _launch_swiglu_act(UG_buf, out=H_buf)
                    torch.bmm(H_buf, W_dn, out=Y_buf)
                    _launch_huber_weighted_dy(Y_buf, vf[0], pi0c, deltac, int(huber_mode), out=dY_buf)
                    torch.bmm(dY_buf, W_dn.transpose(-1, -2), out=dH_buf)
                    _launch_swiglu_dug_packed(dH_buf, UG_buf, out=dUG_buf)

                    torch.bmm(dUG_buf, bar_G_ug.transpose(-1, -2), out=dk_frames[0])
                    torch.bmm(kf[0], bar_G_ug, out=bar_dUG_buf)
                    torch.bmm(dY_buf, bar_G_dn.transpose(-1, -2), out=bar_H_buf)
                    torch.bmm(H_buf, bar_G_dn, out=bar_dY_buf)
                    _launch_swiglu_dug_bwd(dH_buf, UG_buf, bar_dUG_buf, bar_dH_out=bar_dH_buf, bar_UG_out=bar_UG_buf)
                    bar_dY_buf.baddbmm_(bar_dH_buf, W_dn)
                    torch.bmm(bar_dH_buf.transpose(-1, -2), dY_buf, out=dW_bf_tmp[:, :, 2 * D :])
                    _, _, _, bd0 = _launch_huber_weighted_dy_bwd(
                        Y_buf, vf[0], pi0c, deltac, bar_dY_buf, int(huber_mode),
                        bar_Y_out=bar_Y_buf, bar_V_out=dv_frames[0], bar_pi_out=dpi_0,
                    )
                    ddelta_acc.add_(bd0)
                    dW_bf_tmp[:, :, 2 * D :].baddbmm_(H_buf.transpose(-1, -2), bar_Y_buf)
                    bar_H_buf.baddbmm_(bar_Y_buf, W_dn.transpose(-1, -2))
                    _launch_swiglu_dug_packed(bar_H_buf, UG_buf, out=bar_UG_buf, accum=True)
                    dk_frames[0].baddbmm_(bar_UG_buf, W_ug.transpose(-1, -2))
                    torch.bmm(kf[0].transpose(-1, -2), bar_UG_buf, out=dW_bf_tmp[:, :, : 2 * D])
                    dW_cur = dW_ns_buf + dW_bf_tmp
            else:
                W_bf.copy_(W_hist[t])
                W_ug = W_bf[:, :, : 2 * D]
                W_dn = W_bf[:, :, 2 * D :]

                if (t == T - 1) and (R == 0) and (not return_state):
                    # Query-only backward on W_{T-1}
                    dk_frames[t].zero_()
                    dv_frames[t].zero_()
                    torch.bmm(qf[t], W_ug, out=UG_buf)
                    _launch_swiglu_act(UG_buf, out=H_buf)
                    torch.bmm(H_buf.transpose(-1, -2), dof[t], out=dW_bf_tmp[:, :, 2 * D :])
                    torch.bmm(dof[t], W_dn.transpose(-1, -2), out=dH_buf)
                    _launch_swiglu_dug_packed(dH_buf, UG_buf, out=dUG_buf)
                    torch.bmm(qf[t].transpose(-1, -2), dUG_buf, out=dW_bf_tmp[:, :, : 2 * D])
                    torch.bmm(dUG_buf, W_ug.transpose(-1, -2), out=dq_frames[t])
                    dW_cur.add_(dW_bf_tmp)
                    continue

                # 1. NS-3 + ETTT + FrobPreserve backward at t
                _yaad_ns3_ettt_128_bwd_kernel[(M,)](
                    dW_cur, X_hist[t], r_g_hist[t],
                    W_hist[t], w_anc_ref, f0_ref,
                    stepc[t], lamc, norm0c,
                    bar_G_buf, dW_ns_buf, dW_anc_tmp,
                    dstep_all[t], dlam_tmp, dnorm0_tmp,
                    BH, int(ns_steps),
                    EPS=1e-12, IS_T0=False, PACKED_3D=True, D=128,
                    num_warps=8, num_stages=1,
                )
                dW_anc_acc.add_(dW_anc_tmp)
                dlam_acc.add_(dlam_tmp)
                dnorm0_acc.add_(dnorm0_tmp)

                # 2. Huber grad backward at t (reusing single-frame scratch!)
                bar_G_ug = bar_G_buf[:, :, : 2 * D]
                bar_G_dn = bar_G_buf[:, :, 2 * D :]
                torch.bmm(kf[t], W_ug, out=UG_buf)
                _launch_swiglu_act(UG_buf, out=H_buf)
                torch.bmm(H_buf, W_dn, out=Y_buf)
                _launch_huber_weighted_dy(Y_buf, vf[t], pioc[t], deltac, int(huber_mode), out=dY_buf)
                torch.bmm(dY_buf, W_dn.transpose(-1, -2), out=dH_buf)
                _launch_swiglu_dug_packed(dH_buf, UG_buf, out=dUG_buf)

                torch.bmm(dUG_buf, bar_G_ug.transpose(-1, -2), out=dk_frames[t])
                torch.bmm(kf[t], bar_G_ug, out=bar_dUG_buf)
                torch.bmm(dY_buf, bar_G_dn.transpose(-1, -2), out=bar_H_buf)
                torch.bmm(H_buf, bar_G_dn, out=bar_dY_buf)
                _launch_swiglu_dug_bwd(dH_buf, UG_buf, bar_dUG_buf, bar_dH_out=bar_dH_buf, bar_UG_out=bar_UG_buf)
                bar_dY_buf.baddbmm_(bar_dH_buf, W_dn)
                torch.bmm(bar_dH_buf.transpose(-1, -2), dY_buf, out=dW_bf_tmp[:, :, 2 * D :])
                _, _, _, bd_t = _launch_huber_weighted_dy_bwd(
                    Y_buf, vf[t], pioc[t], deltac, bar_dY_buf, int(huber_mode),
                    bar_Y_out=bar_Y_buf, bar_V_out=dv_frames[t], bar_pi_out=dpi_online[t],
                )
                ddelta_acc.add_(bd_t)
                dW_bf_tmp[:, :, 2 * D :].baddbmm_(H_buf.transpose(-1, -2), bar_Y_buf)
                bar_H_buf.baddbmm_(bar_Y_buf, W_dn.transpose(-1, -2))
                _launch_swiglu_dug_packed(bar_H_buf, UG_buf, out=bar_UG_buf, accum=True)
                dk_frames[t].baddbmm_(bar_UG_buf, W_ug.transpose(-1, -2))
                torch.bmm(kf[t].transpose(-1, -2), bar_UG_buf, out=dW_bf_tmp[:, :, : 2 * D])

                # 3. Query backward at t (shares W_bf, accumulates directly into dW_ns_buf + dW_bf_tmp!)
                torch.bmm(qf[t], W_ug, out=UG_buf)
                _launch_swiglu_act(UG_buf, out=H_buf)
                dW_bf_tmp[:, :, 2 * D :].baddbmm_(H_buf.transpose(-1, -2), dof[t])
                torch.bmm(dof[t], W_dn.transpose(-1, -2), out=dH_buf)
                _launch_swiglu_dug_packed(dH_buf, UG_buf, out=dUG_buf)
                dW_bf_tmp[:, :, : 2 * D].baddbmm_(qf[t].transpose(-1, -2), dUG_buf)
                torch.bmm(dUG_buf, W_ug.transpose(-1, -2), out=dq_frames[t])

                dW_cur.copy_(dW_ns_buf)
                dW_cur.add_(dW_bf_tmp)

        dW_anc_ret = dW_anc_acc if has_anchor else dW_cur.new_empty(1)
        return (
            dq_frames, dk_frames, dv_frames,
            dq_pre, dk_pre, dv_pre,
            dpi_0, dpi_online, deta_0,
            dstep_all, dlam_acc, ddelta_acc, dnorm0_acc,
            dW_cur, dW_anc_ret,
        )

    @_yaad_recurrence_bwd_op.register_fake
    def _(
        do_frames, do_pre, dW_final_ext, dW_anc_ext, has_dW_fin, has_dW_anc,
        q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
        pi_0, pi_online, eta_0, step_all, lam_el, delta_h, norm0,
        w_anc_init, f0_init, W_final, F0_out, W_hist, X_hist, r_g_hist,
        has_anchor, R, return_state, ns_steps, huber_mode,
    ):
        T, BH, N, D = q_frames.shape
        M = 3 * BH
        dev = q_frames.device
        return (
            torch.empty_like(q_frames),
            torch.empty_like(k_frames),
            torch.empty_like(v_frames),
            torch.empty_like(q_pre) if R > 0 else q_frames.new_empty(0),
            torch.empty_like(k_pre) if R > 0 else k_frames.new_empty(0),
            torch.empty_like(v_pre) if R > 0 else v_frames.new_empty(0),
            torch.empty(pi_0.shape, device=dev, dtype=torch.float32),
            torch.empty(pi_online.shape, device=dev, dtype=torch.float32),
            torch.empty((M,), device=dev, dtype=torch.float32),
            torch.empty((T, M), device=dev, dtype=torch.float32),
            torch.empty((M,), device=dev, dtype=torch.float32),
            torch.empty(delta_h.shape, device=dev, dtype=torch.float32),
            torch.empty((M,), device=dev, dtype=torch.float32),
            torch.empty((BH, D, 3 * D), device=dev, dtype=torch.float32),
            torch.empty((BH, D, 3 * D), device=dev, dtype=torch.float32) if has_anchor else torch.empty((1,), device=dev, dtype=torch.float32),
        )

    def _yaad_recurrence_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        (
            q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
            pi_0, pi_online, eta_0, step_all, lam_el, delta_h, norm0,
            _w_init, w_anc_init, f0_init,
            has_anchor, R, return_state, ns_steps, huber_mode,
        ) = inputs
        _o_frames, _o_pre, W_final, _W_anc_out, F0_out, W_hist, X_hist, r_g_hist = output
        ctx.save_for_backward(
            q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
            pi_0, pi_online, eta_0, step_all, lam_el, delta_h, norm0,
            w_anc_init, f0_init, W_final, F0_out, W_hist, X_hist, r_g_hist,
        )
        ctx.meta = (bool(has_anchor), int(R), bool(return_state), int(ns_steps), int(huber_mode))

    def _yaad_recurrence_bwd(
        ctx: Any,
        do_frames: torch.Tensor | None,
        do_pre: torch.Tensor | None,
        dW_final: torch.Tensor | None,
        dW_anc: torch.Tensor | None,
        *_unused: Any,
    ):
        (
            q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
            pi_0, pi_online, eta_0, step_all, lam_el, delta_h, norm0,
            w_anc_init, f0_init, W_final, F0_out, W_hist, X_hist, r_g_hist,
        ) = ctx.saved_tensors
        has_anchor, R, return_state, ns_steps, huber_mode = ctx.meta
        dof = do_frames if do_frames is not None else torch.zeros_like(q_frames)
        dop = do_pre if (R > 0 and do_pre is not None) else (torch.zeros_like(q_pre) if R > 0 else q_pre)
        has_dwf = (dW_final is not None) and (dW_final.ndim == 3)
        dwf = dW_final if has_dwf else W_hist.new_empty(1)
        has_dwa = (dW_anc is not None) and (dW_anc.ndim == 3)
        dwa = dW_anc if has_dwa else W_hist.new_empty(1)
        (
            dqf, dkf, dvf, dqp, dkp, dvp,
            dpi0, dpio, deta0, dstep, dlam, ddelta, dnorm0,
            dW_init, dW_anc_in,
        ) = _yaad_recurrence_bwd_op(
            dof, dop, dwf, dwa, has_dwf, has_dwa,
            q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
            pi_0, pi_online, eta_0, step_all, lam_el, delta_h, norm0,
            w_anc_init, f0_init, W_final, F0_out, W_hist, X_hist, r_g_hist,
            has_anchor, R, return_state, ns_steps, huber_mode,
        )
        return (
            dqf, dkf, dvf,
            (dqp if R > 0 else None),
            (dkp if R > 0 else None),
            (dvp if R > 0 else None),
            dpi0, dpio, deta0, dstep, dlam, ddelta, dnorm0,
            dW_init,
            (dW_anc_in if has_anchor else None),
            None,
            None, None, None, None, None,
        )

    _yaad_recurrence_fwd_op.register_autograd(
        _yaad_recurrence_bwd, setup_context=_yaad_recurrence_setup_ctx
    )

    def _yaad_recurrence_fwd_autocast_cuda(
        q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
        pi_0, pi_online, eta_0, step_all, lam_el, delta_h, norm0,
        w_init, w_anc_init, f0_init,
        has_anchor, R, return_state, ns_steps, huber_mode,
    ):
        with torch.amp.autocast("cuda", enabled=False):
            return _yaad_recurrence_fwd_op(
                q_frames, k_frames, v_frames, q_pre, k_pre, v_pre,
                pi_0, pi_online, eta_0, step_all, lam_el, delta_h, norm0,
                w_init, w_anc_init, f0_init,
                has_anchor, R, return_state, ns_steps, huber_mode,
            )

    def _yaad_recurrence_bwd_autocast_cuda(*args):
        with torch.amp.autocast("cuda", enabled=False):
            return _yaad_recurrence_bwd_op(*args)

    _SECOND_OPT_YAAD_AUTOCAST_LIB.impl("yaad_recurrence_v1_fwd", _yaad_recurrence_fwd_autocast_cuda, "AutocastCUDA")
    _SECOND_OPT_YAAD_AUTOCAST_LIB.impl("yaad_recurrence_v1_bwd", _yaad_recurrence_bwd_autocast_cuda, "AutocastCUDA")


# =============================================================================
# 3. Unified Public Functional Dispatch Wrappers (Triton + Exact PyTorch Fallback)
# =============================================================================


def yaad_ns3_ettt(
    G: torch.Tensor,
    W_t: torch.Tensor,
    W_anc: torch.Tensor | None,
    F0: torch.Tensor | None,
    step: torch.Tensor,
    lam: torch.Tensor | None,
    norm0: torch.Tensor,
    *,
    eps: float = 1e-12,
    is_t0: bool = False,
    ns_steps: int = 3,
    detach_fisher: bool = True,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Persistent SRAM Triton `FrobNorm + NS + ETTT + FrobPreserve` (`D == 128`) with PyTorch fallback."""
    D = int(G.shape[-2])
    can_triton = (
        use_triton
        and _HAS_TRITON
        and G.is_cuda
        and D == 128
        and (G.shape[-1] == 128 or G.shape[-1] == 384)
        and G.dtype == torch.bfloat16
        and W_t.dtype in (torch.float32, torch.bfloat16)
        and (not is_t0 or detach_fisher)
        and 1 <= int(ns_steps) <= 6
    )
    if not can_triton:
        return yaad_ns3_ettt_pytorch(
            G, W_t, W_anc, F0, step, lam, norm0,
            eps=eps, is_t0=is_t0, ns_steps=ns_steps, detach_fisher=detach_fisher,
        )

    W_anc_arg = W_anc if (not is_t0 and W_anc is not None) else W_t.new_empty(1, dtype=torch.float32)
    F0_arg = F0 if (not is_t0 and F0 is not None) else G.new_empty(1)
    lam_arg = lam if (not is_t0 and lam is not None) else step.new_empty(1, dtype=torch.float32)
    W_next, _X_save, _r_g, F0_out = _yaad_ns3_ettt_128_fwd_op(
        G, W_t.float(), W_anc_arg.float(), F0_arg,
        step.float(), lam_arg.float(), norm0.float(),
        float(eps), bool(is_t0), int(ns_steps),
    )
    return W_next, (F0_out if is_t0 else None)


def yaad_swiglu_query(
    X: torch.Tensor,
    W_all: torch.Tensor,
    *,
    use_triton: bool = True,
) -> torch.Tensor:
    """Zero-cat recompute-backward SwiGLU query `M_W(X)` on packed `W_all [BH, D, 3*D]`."""
    D = int(X.shape[-1])
    if (
        use_triton
        and _HAS_TRITON
        and X.is_cuda
        and X.dtype in (torch.bfloat16, torch.float32)
        and D <= 256
    ):
        return _yaad_swiglu_query_fwd_op(X, W_all)
    return _swiglu_query_packed_pytorch(X, W_all)


def yaad_swiglu_huber_grad(
    K: torch.Tensor,
    V: torch.Tensor,
    pi: torch.Tensor,
    W_all: torch.Tensor,
    delta: torch.Tensor,
    *,
    huber_mode: Literal["pseudo", "hard"] = "pseudo",
    use_triton: bool = True,
) -> torch.Tensor:
    """Zero-cat recompute-backward SwiGLU + Huber analytical grad returning packed `G_all [BH, D, 3*D]`."""
    D = int(K.shape[-1])
    if (
        use_triton
        and _HAS_TRITON
        and K.is_cuda
        and K.dtype in (torch.bfloat16, torch.float32)
        and D <= 256
    ):
        return _yaad_swiglu_huber_fwd_op(K, V, pi, W_all, delta, _huber_mode_to_int(huber_mode))
    return _swiglu_huber_packed_pytorch(K, V, pi, W_all, delta, huber_mode=huber_mode)


def yaad_swiglu_query_huber(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    pi: torch.Tensor,
    W_all: torch.Tensor,
    delta: torch.Tensor,
    *,
    huber_mode: Literal["pseudo", "hard"] = "pseudo",
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combined zero-cat recompute-backward SwiGLU query + Huber grad for `t >= 1`."""
    D = int(Q.shape[-1])
    if (
        use_triton
        and _HAS_TRITON
        and Q.is_cuda
        and Q.dtype in (torch.bfloat16, torch.float32)
        and D <= 256
    ):
        return _yaad_swiglu_query_huber_fwd_op(
            Q, K, V, pi, W_all, delta, _huber_mode_to_int(huber_mode)
        )
    O_t = _swiglu_query_packed_pytorch(Q, W_all)
    G_all = _swiglu_huber_packed_pytorch(K, V, pi, W_all, delta, huber_mode=huber_mode)
    return O_t, G_all


# =============================================================================
# 4. YaadETTTMemoryBlock (Gen 8 Flagship Y-128 & General Drop-In Mixer)
# =============================================================================


class YaadETTTMemoryBlock(nn.Module, _RoPECacheMixin):
    """Persistent SRAM Triton-Fused MIRAS-Yaad + ETTT Dual Fast-Weight Test-Time Memory Mixer.

    Drop-in peer to `FrameChunkGatedDeltaNet2`, `FlashAttention3D`, & `HyenaND3D`:
      - Default Gen 8 Flagship `Y-128`: `yaad_heads=8` (`8` RAM + `8` DRM = `16` heads × `d_h=128`
        at `d_model=2048`), executing Persistent SRAM 1-launch `NS-3 + ETTT + FrobPreserve` and
        Zero-Cat Recompute-Backward `SwiGLU + Pseudo-Huber`.
      - Also supports arbitrary debug/parity sizes (e.g. `d_model=64, yaad_heads=1 -> d_h=32`,
        or `Y-256: d_model=2048, yaad_heads=4 -> d_h=256`) cleanly via PyTorch fallback.
      - Exact `4 x d_model^2` bias-free Tier-1 projections (`wq, wk, wv, wo`) -> `100%` `FP8Linear`/
        `MXFP8`, `P0-K3`, and `NorOKLS` compatible.
      - Exposes `yaad_param_group_tags` (aliased as `gdn2_param_group_tags`) for automatic
        `partition_vos_model` routing (`wq/wk/wv/wo` -> `NorOKLS`, ALL `fast_w*` & inner gates ->
        `aux_no_wd` with `_no_weight_decay=True`, `_cautious=False`, `_lr_scale=inner_lr_scale`).
    """

    def __init__(
        self,
        d_model: int,
        *,
        yaad_heads: int = 8,
        yaad_head_dim: int | None = None,
        ns_steps: int = 3,
        huber_mode: Literal["pseudo", "hard"] = "pseudo",
        eta_max: float = 0.25,
        lambda_el_max: float = 0.45,
        init_eta_ram: float = 0.06,
        init_eta_drm: float = 0.04,
        init_delta_huber: float = 0.50,
        init_lambda_el_ram: float = 0.05,
        init_lambda_el_drm: float = 0.35,
        init_gamma_0: float = 3.0,
        inner_lr_scale: float = 0.5,
        use_2d_rope: bool = True,
        rope_theta: float = 10000.0,
        default_grid_thw: tuple[int, int, int] | None = (8, 32, 32),
        fov_norm_rope: bool = True,
        rope_ref_hw: tuple[int, int] | None = None,
        pin_t0_vis: bool = True,
        detach_fisher: bool = True,
        rms_norm_eps: float = 1e-6,
        backend: Literal["auto", "triton", "pytorch"] = "auto",
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.yaad_heads = int(yaad_heads)
        self.total_heads = 2 * self.yaad_heads  # [0..H-1] = W_RAM, [H..2H-1] = W_DRM
        if yaad_head_dim is None:
            if self.d_model % self.total_heads != 0:
                raise ValueError(
                    f"d_model={self.d_model} must be divisible by 2*yaad_heads={self.total_heads}"
                )
            yaad_head_dim = self.d_model // self.total_heads
        self.head_dim = int(yaad_head_dim)
        self.d_attn = self.total_heads * self.head_dim
        if self.d_attn != self.d_model:
            raise ValueError(
                f"Expected 2*yaad_heads*head_dim == d_model ({self.d_model}), got {self.d_attn}"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"yaad_head_dim must be even for 2D RoPE, got {self.head_dim}")
        if backend not in ("auto", "triton", "pytorch"):
            raise ValueError(f"Unknown backend={backend!r}; expected 'auto', 'triton', or 'pytorch'")

        self.ns_steps = int(ns_steps)
        self.huber_mode: Literal["pseudo", "hard"] = huber_mode
        self.eta_max = float(eta_max)
        self.lambda_el_max = float(lambda_el_max)
        self.inner_lr_scale = float(inner_lr_scale)
        self.use_2d_rope = bool(use_2d_rope)
        self.pin_t0_vis = bool(pin_t0_vis)
        self.detach_fisher = bool(detach_fisher)
        self.rms_norm_eps = float(rms_norm_eps)
        self.backend: Literal["auto", "triton", "pytorch"] = backend

        # 1. Exact 4 x d_model^2 Tier-1 static projections (MXFP8 & NorOKLS parity)
        self.wq = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wk = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wo = nn.Linear(self.d_model, self.d_model, bias=False)

        # 2. Dual O(1) SwiGLU Meta-Init Fast-Weight Banks (`W_RAM || W_DRM`)
        H = self.yaad_heads
        D = self.head_dim
        self.fast_w_ram_up_init = nn.Parameter(torch.empty(H, D, D))
        self.fast_w_ram_gate_init = nn.Parameter(torch.empty(H, D, D))
        self.fast_w_ram_down_init = nn.Parameter(torch.empty(H, D, D))
        self.fast_w_drm_up_init = nn.Parameter(torch.empty(H, D, D))
        self.fast_w_drm_gate_init = nn.Parameter(torch.empty(H, D, D))
        self.fast_w_drm_down_init = nn.Parameter(torch.empty(H, D, D))
        for p_fw in (
            self.fast_w_ram_up_init,
            self.fast_w_ram_gate_init,
            self.fast_w_ram_down_init,
            self.fast_w_drm_up_init,
            self.fast_w_drm_gate_init,
            self.fast_w_drm_down_init,
        ):
            _init_orthogonal_heads_(p_fw, gain=1.0)
            self._tag_inner_param(p_fw, lr_scale=self.inner_lr_scale)

        # 3. Inner Test-Time Update Step Size `eta_t` (per head, bounded in (0, eta_max))
        self.eta_proj = nn.Linear(self.d_model, self.total_heads, bias=True)
        nn.init.zeros_(self.eta_proj.weight)
        with torch.no_grad():
            self.eta_proj.bias[:H].fill_(_inv_sigmoid(init_eta_ram / self.eta_max))
            self.eta_proj.bias[H:].fill_(_inv_sigmoid(init_eta_drm / self.eta_max))
        self._tag_inner_param(self.eta_proj.weight, lr_scale=self.inner_lr_scale)
        self._tag_inner_param(self.eta_proj.bias, lr_scale=self.inner_lr_scale)

        # 4. Yaad Huber Residual Clip Threshold `delta = 0.05 + softplus(delta_huber)`
        delta_init_raw = _inv_softplus(max(1e-3, float(init_delta_huber) - 0.05))
        self.delta_huber = nn.Parameter(torch.full((self.total_heads,), delta_init_raw))
        self._tag_inner_param(self.delta_huber, lr_scale=self.inner_lr_scale)

        # 5. ETTT Fisher-Anchored Elastic Pull `lambda_el = lambda_el_max * sigmoid(raw)`
        lam_init = torch.empty((self.total_heads,), dtype=torch.float32)
        lam_init[:H].fill_(_inv_sigmoid(init_lambda_el_ram / self.lambda_el_max))
        lam_init[H:].fill_(_inv_sigmoid(init_lambda_el_drm / self.lambda_el_max))
        self.lambda_el = nn.Parameter(lam_init)
        self._tag_inner_param(self.lambda_el, lr_scale=self.inner_lr_scale)

        # 6. Prompt-Imprinting Foreground Elevation `gamma_0 = 1 + softplus(gamma_0_scale) * M_0`
        self.gamma_0_scale = nn.Parameter(
            torch.full((self.total_heads,), _inv_softplus(float(init_gamma_0)))
        )
        self._tag_inner_param(self.gamma_0_scale, lr_scale=self.inner_lr_scale)

        # 7. Frame Visibility Gate `v_t` (`t=0` pinned to 1.0; R7-3A teacher-forcing blend hook)
        self.vis_proj = nn.Linear(self.d_model, 1, bias=True)
        nn.init.zeros_(self.vis_proj.weight)
        nn.init.constant_(self.vis_proj.bias, 2.2)
        self._tag_inner_param(self.vis_proj.weight, lr_scale=self.inner_lr_scale)
        self._tag_inner_param(self.vis_proj.bias, lr_scale=self.inner_lr_scale)

        # 8. Distractor-Resolving Write Gate `drm_gate_t` (modulates W_DRM updates on t >= 1)
        self.drm_gate_proj = nn.Linear(self.d_model, H, bias=True)
        nn.init.zeros_(self.drm_gate_proj.weight)
        nn.init.zeros_(self.drm_gate_proj.bias)
        self._tag_inner_param(self.drm_gate_proj.weight, lr_scale=self.inner_lr_scale)
        self._tag_inner_param(self.drm_gate_proj.bias, lr_scale=self.inner_lr_scale)

        # 9. Per-Token Online Write Salience `pi_t = softmax(salience_proj(x_t))`
        self.salience_proj = nn.Linear(self.d_model, self.total_heads, bias=False)
        nn.init.zeros_(self.salience_proj.weight)
        self._tag_inner_param(self.salience_proj.weight, lr_scale=self.inner_lr_scale)

        # 10. Dual-Bank Readout Fusion Gate (`dam_gate`, biased +1.0 RAM / -1.0 DRM)
        self.dam_gate_proj = nn.Linear(self.d_model, self.total_heads, bias=True)
        nn.init.zeros_(self.dam_gate_proj.weight)
        with torch.no_grad():
            self.dam_gate_proj.bias[:H].fill_(1.0)
            self.dam_gate_proj.bias[H:].fill_(-1.0)
        self._tag_inner_param(self.dam_gate_proj.weight, lr_scale=self.inner_lr_scale)
        self._tag_inner_param(self.dam_gate_proj.bias, lr_scale=self.inner_lr_scale)

        # 11. Per-head output RMSNorm & intra-token value skip
        self.o_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self._tag_inner_param(self.o_norm_w, lr_scale=self.inner_lr_scale)
        self.d_skip = nn.Parameter(torch.full((self.total_heads,), 0.5))
        self._tag_inner_param(self.d_skip, lr_scale=self.inner_lr_scale)

        # 12. Shift-Invariant 2D-Spatial-RoPE (`fov_norm_rope=True`)
        if self.use_2d_rope:
            self._init_rope_cache(
                self.head_dim,
                None,
                rope_theta,
                None,
                default_grid_thw,
                temporal_rope=False,
                rope_mode="2d_spatial",
                fov_norm_rope=fov_norm_rope,
                rope_ref_hw=rope_ref_hw,
            )
        else:
            self.rope_dims = (0, 0, 0)
            self._rope_tables = {}
            self._default_grid_thw = None
            self._fov_norm_rope = bool(fov_norm_rope)
            self._rope_ref_hw = (
                (int(rope_ref_hw[0]), int(rope_ref_hw[1]))
                if rope_ref_hw is not None
                else (
                    (int(default_grid_thw[1]), int(default_grid_thw[2]))
                    if default_grid_thw is not None
                    else None
                )
            )

    @staticmethod
    def _tag_inner_param(p: nn.Parameter, *, lr_scale: float | None = None) -> None:
        """Strictly tag inner fast-weight/gate params for `aux_no_wd` (`wd=0.0, cautious=False`)."""
        p._no_weight_decay = True  # type: ignore[attr-defined]
        p._cautious = False  # type: ignore[attr-defined]
        if lr_scale is not None:
            p._lr_scale = float(lr_scale)  # type: ignore[attr-defined]

    def _use_triton_for(self, x: torch.Tensor) -> bool:
        if self.backend == "pytorch":
            return False
        if not (_HAS_TRITON and x.is_cuda and x.dtype in (torch.bfloat16, torch.float32)):
            return False
        return self.head_dim <= 256

    def _head_rms_norm(self, x: torch.Tensor) -> torch.Tensor:
        adt = _acc_dtype(x)
        xf = x.to(dtype=adt)
        rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        return (xf * rstd * self.o_norm_w.to(dtype=adt)).to(dtype=x.dtype)

    def _stack_fast_inits(
        self, acc_dtype: torch.dtype = torch.float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Concatenate RAM + DRM meta-init templates into `[H_tot, D, D]` `acc_dtype` tensors."""
        w_up0 = torch.cat([self.fast_w_ram_up_init, self.fast_w_drm_up_init], dim=0).to(dtype=acc_dtype)
        w_gate0 = torch.cat([self.fast_w_ram_gate_init, self.fast_w_drm_gate_init], dim=0).to(dtype=acc_dtype)
        w_down0 = torch.cat([self.fast_w_ram_down_init, self.fast_w_drm_down_init], dim=0).to(dtype=acc_dtype)
        return w_up0, w_gate0, w_down0

    def _downsample_prompt_mask(
        self,
        prompt_mask: torch.Tensor | None,
        B: int,
        Hp: int,
        Wp: int,
        device: torch.device,
        acc_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Tiny-object-preserving `[B, Hp*Wp]` mask in `[0, 1]` (1px prompt -> exact 1.0!)."""
        if prompt_mask is None:
            return torch.zeros((B, Hp * Wp), device=device, dtype=acc_dtype)
        pm = prompt_mask.to(dtype=acc_dtype)
        if pm.ndim == 3:
            pm = pm.unsqueeze(1)
        elif pm.ndim == 2:
            pm = pm.unsqueeze(0).unsqueeze(0)
        if pm.shape[-2:] != (Hp, Wp):
            pm = F.adaptive_max_pool2d(pm, (Hp, Wp))
        return pm.reshape(B, Hp * Wp).clamp(0.0, 1.0)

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
        """Execute post-QKV dual fast-weight Yaad-ETTT recurrence (shared by eager & P0-K3 MXFP8)."""
        T, Hp, Wp = thw
        N = Hp * Wp
        R = int(n_prefix_tokens)
        H_tot = self.total_heads
        H_bank = self.yaad_heads
        D = self.head_dim
        BH = B * H_tot
        work_dtype = v_flat.dtype
        adt = _acc_dtype(v_flat)
        use_tri = self._use_triton_for(v_flat)

        q_all = q_flat.view(B, L, H_tot, D)
        k_all = k_flat.view(B, L, H_tot, D)
        v_all = v_flat.view(B, L, H_tot, D)
        x_sp = (x_flat[:, R:] if R > 0 else x_flat).view(B, T, N, self.d_model)

        # 1. Unit-RMS normalize Q/K + 2D-Spatial-RoPE + frame-first [T, BH, N, D] layout
        if self.use_2d_rope:
            cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
        else:
            cos = torch.empty((1,), device=x_flat.device, dtype=torch.float32)
            sin = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

        if use_tri:
            (
                q_frames, k_frames, v_frames,
                q_pre, k_pre, v_pre_bh,
                _rq, _rk, _rqp, _rkp,
            ) = _yaad_qkv_prep_fwd_op(
                q_all, k_all, v_all, cos, sin, R, T, N, self.use_2d_rope, self.rms_norm_eps
            )
            if R == 0:
                q_pre = k_pre = v_pre_bh = None
        else:
            if R > 0:
                q_pre_raw, k_pre_raw, v_pre_raw = q_all[:, :R], k_all[:, :R], v_all[:, :R]
                q_sp_raw, k_sp_raw, v_sp_raw = q_all[:, R:], k_all[:, R:], v_all[:, R:]
            else:
                q_pre_raw = k_pre_raw = v_pre_raw = None
                q_sp_raw, k_sp_raw, v_sp_raw = q_all, k_all, v_all

            q_sp = _rms_norm_unit(q_sp_raw, eps=self.rms_norm_eps)
            k_sp = _rms_norm_unit(k_sp_raw, eps=self.rms_norm_eps)
            if self.use_2d_rope:
                q_sp = apply_3d_rope_pytorch(q_sp, cos.to(dtype=adt), sin.to(dtype=adt))
                k_sp = apply_3d_rope_pytorch(k_sp, cos.to(dtype=adt), sin.to(dtype=adt))

            q_frames = q_sp.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()
            k_frames = k_sp.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()
            v_frames = v_sp_raw.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()

            if R > 0:
                assert q_pre_raw is not None and k_pre_raw is not None and v_pre_raw is not None
                q_pre = _rms_norm_unit(q_pre_raw, eps=self.rms_norm_eps).permute(0, 2, 1, 3).reshape(BH, R, D).contiguous()
                k_pre = _rms_norm_unit(k_pre_raw, eps=self.rms_norm_eps).permute(0, 2, 1, 3).reshape(BH, R, D).contiguous()
                v_pre_bh = v_pre_raw.permute(0, 2, 1, 3).reshape(BH, R, D).contiguous()
            else:
                q_pre = k_pre = v_pre_bh = None

        # 2. Precompute all frame-level & token-level gates ONCE outside the T-loop
        x_pool = x_sp.mean(dim=2)  # [B, T, d_model]
        eta_all = self.eta_max * torch.sigmoid(self.eta_proj(x_pool).to(dtype=adt))  # [B, T, H_tot]

        vis_pred = torch.sigmoid(self.vis_proj(x_pool).to(dtype=adt)).squeeze(-1)  # [B, T]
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

        drm_gate = torch.sigmoid(self.drm_gate_proj(x_pool).to(dtype=adt))  # [B, T, H_bank]
        ram_mod = vis.unsqueeze(-1).expand(B, T, H_bank)
        drm_mod = vis.unsqueeze(-1) * drm_gate
        step_scale_all = eta_all * torch.cat([ram_mod, drm_mod], dim=-1)  # [B, T, H_tot]

        sal_all = self.salience_proj(x_flat)  # [B, L, H_tot]
        sal_sp = (sal_all[:, R:] if R > 0 else sal_all).view(B, T, N, H_tot).to(dtype=adt)
        pi_online = torch.softmax(sal_sp, dim=2).permute(1, 0, 3, 2).reshape(T, BH, N, 1).contiguous()

        delta_h = (0.05 + F.softplus(self.delta_huber.to(dtype=adt))).view(1, H_tot, 1, 1).expand(B, H_tot, 1, 1).reshape(BH, 1, 1).contiguous()
        lam_el = (self.lambda_el_max * torch.sigmoid(self.lambda_el.to(dtype=adt))).view(1, H_tot).expand(B, H_tot).reshape(BH)
        lam_el_3bh = lam_el.repeat(3).contiguous()  # [3*BH]

        # 3. Meta-init fast weights & Frobenius norm targets in packed [BH, D, 3*D] layout!
        w_up0_h, w_gate0_h, w_down0_h = self._stack_fast_inits(acc_dtype=adt)  # [H_tot, D, D]
        w0_3h = torch.stack((w_up0_h, w_gate0_h, w_down0_h), dim=0)            # [3, H_tot, D, D]
        norm0_3bh = (
            torch.sqrt(w0_3h.square().sum(dim=(-2, -1)) + 1e-12)
            .unsqueeze(1)
            .expand(3, B, H_tot)
            .reshape(3 * BH)
            .contiguous()
        )

        if init_state is not None:
            w_all = torch.cat(
                (
                    init_state.w_up.to(dtype=adt).reshape(BH, D, D),
                    init_state.w_gate.to(dtype=adt).reshape(BH, D, D),
                    init_state.w_down.to(dtype=adt).reshape(BH, D, D),
                ),
                dim=-1,
            ).contiguous()
            w_anc_all: torch.Tensor | None = torch.cat(
                (
                    init_state.anchor_up.to(dtype=adt).reshape(BH, D, D),
                    init_state.anchor_gate.to(dtype=adt).reshape(BH, D, D),
                    init_state.anchor_down.to(dtype=adt).reshape(BH, D, D),
                ),
                dim=-1,
            ).contiguous()
            f0_all: torch.Tensor | None = torch.cat(
                (
                    init_state.fisher_up.to(dtype=adt).reshape(BH, D, D),
                    init_state.fisher_gate.to(dtype=adt).reshape(BH, D, D),
                    init_state.fisher_down.to(dtype=adt).reshape(BH, D, D),
                ),
                dim=0,
            ).contiguous()
            if use_tri and work_dtype == torch.bfloat16:
                f0_all = f0_all.to(dtype=torch.bfloat16)
            has_anchor = True
        else:
            w0_pack_h = torch.cat((w_up0_h, w_gate0_h, w_down0_h), dim=-1)  # [H_tot, D, 3*D]
            w_all = w0_pack_h.unsqueeze(0).expand(B, H_tot, D, 3 * D).reshape(BH, D, 3 * D).contiguous()
            w_anc_all = None
            f0_all = None
            has_anchor = False

        # Precompute `t=0` foreground-elevated prompt-imprint weights `pi_0`
        m0_sp = self._downsample_prompt_mask(prompt_mask, B, Hp, Wp, x_flat.device, acc_dtype=adt)
        gamma0_s = F.softplus(self.gamma_0_scale.to(dtype=adt)).view(1, H_tot, 1)
        gamma0_sp = 1.0 + gamma0_s * m0_sp.unsqueeze(1)
        if R > 0:
            gamma0_pre = (1.0 + 0.5 * gamma0_s).expand(B, H_tot, R)
            gamma0_cat = torch.cat([gamma0_pre, gamma0_sp], dim=-1)
        else:
            gamma0_cat = gamma0_sp + 0.0 * gamma0_s
        pi_0 = (gamma0_cat / gamma0_cat.sum(dim=-1, keepdim=True).clamp_min(1e-6)).reshape(BH, -1, 1).contiguous()

        # 4. Sequential O(1)-State Test-Time Memory Loop over frames t = 0 .. T-1
        can_fused_rec = (
            use_tri
            and D == 128
            and work_dtype == torch.bfloat16
            and self.detach_fisher
            and 1 <= self.ns_steps <= 6
        )
        if can_fused_rec:
            eta_0_3bh = eta_all[:, 0, :].reshape(BH).repeat(3).contiguous()
            step_all_t3bh = step_scale_all.permute(1, 0, 2).reshape(T, BH).repeat(1, 3).contiguous()
            q_pre_arg = q_pre if (R > 0 and q_pre is not None) else q_frames.new_empty(0)
            k_pre_arg = k_pre if (R > 0 and k_pre is not None) else k_frames.new_empty(0)
            v_pre_arg = v_pre_bh if (R > 0 and v_pre_bh is not None) else v_frames.new_empty(0)
            w_anc_arg = w_anc_all if (has_anchor and w_anc_all is not None) else w_all.new_empty(1)
            f0_arg = f0_all if (has_anchor and f0_all is not None) else q_frames.new_empty(1)
            did_t0_imprint = not has_anchor
            did_online_update = (
                (T >= 2 and (R > 0 or return_state or T >= 3))
                or (has_anchor and (T >= 2 or R > 0 or return_state))
            )
            o_frames, o_pre_bh, w_all, w_anc_all, f0_rec, _wh, _xh, _rgh = _yaad_recurrence_fwd_op(
                q_frames, k_frames, v_frames,
                q_pre_arg, k_pre_arg, v_pre_arg,
                pi_0, pi_online, eta_0_3bh, step_all_t3bh, lam_el_3bh, delta_h, norm0_3bh,
                w_all, w_anc_arg, f0_arg,
                has_anchor, R, return_state, self.ns_steps, _huber_mode_to_int(self.huber_mode),
            )
            if not has_anchor:
                f0_all = f0_rec
        else:
            q_list = q_frames.unbind(0)
            k_list = k_frames.unbind(0)
            v_list = v_frames.unbind(0)
            pi_list = pi_online.unbind(0)
            out_frames: list[torch.Tensor] = []
            did_t0_imprint = False
            did_online_update = False

            for t in range(T):
                if t == 0 and not has_anchor:
                    did_t0_imprint = True
                    if R > 0:
                        assert k_pre is not None and v_pre_bh is not None
                        k_0 = torch.cat([k_pre, k_list[0]], dim=1)
                        v_0 = torch.cat([v_pre_bh, v_list[0]], dim=1)
                    else:
                        k_0 = k_list[0]
                        v_0 = v_list[0]

                    eta_0_3bh = eta_all[:, 0, :].reshape(BH).repeat(3).contiguous()
                    g_0 = yaad_swiglu_huber_grad(
                        k_0, v_0, pi_0, w_all, delta_h,
                        huber_mode=self.huber_mode, use_triton=use_tri,
                    )
                    w_all, f0_all = yaad_ns3_ettt(
                        g_0, w_all, None, None, eta_0_3bh, None, norm0_3bh,
                        eps=1e-12, is_t0=True, ns_steps=self.ns_steps,
                        detach_fisher=self.detach_fisher, use_triton=use_tri,
                    )
                    w_anc_all = w_all.view_as(w_all)
                    has_anchor = True
                    o_t = yaad_swiglu_query(q_list[0], w_all, use_triton=use_tri)
                    out_frames.append(o_t)
                else:
                    if (t == T - 1) and (R == 0) and (not return_state):
                        out_frames.append(yaad_swiglu_query(q_list[t], w_all, use_triton=use_tri))
                        continue

                    did_online_update = True
                    step_t_3bh = step_scale_all[:, t, :].reshape(BH).repeat(3).contiguous()
                    assert w_anc_all is not None and f0_all is not None
                    o_t, g_t = yaad_swiglu_query_huber(
                        q_list[t], k_list[t], v_list[t], pi_list[t], w_all, delta_h,
                        huber_mode=self.huber_mode, use_triton=use_tri,
                    )
                    w_all, _ = yaad_ns3_ettt(
                        g_t, w_all, w_anc_all, f0_all, step_t_3bh, lam_el_3bh, norm0_3bh,
                        eps=1e-12, is_t0=False, ns_steps=self.ns_steps,
                        detach_fisher=self.detach_fisher, use_triton=use_tri,
                    )
                    out_frames.append(o_t)

            # 5. Stack spatial readouts + prefix readout
            o_frames = torch.stack(out_frames, dim=0)  # [T, BH, N, D]
            if R > 0:
                assert q_pre is not None and v_pre_bh is not None
                o_pre_bh = yaad_swiglu_query(q_pre, w_all, use_triton=use_tri)  # [BH, R, D]
            else:
                o_pre_bh = o_frames.new_empty(0)

        dam_logits = self.dam_gate_proj(x_flat)  # [B, L, H_tot]
        if use_tri:
            v_pre_arg = v_pre_bh if (R > 0 and v_pre_bh is not None) else v_frames.new_empty(0)
            o_fused, _rstd_o = _yaad_post_readout_fwd_op(
                o_frames, v_frames, o_pre_bh, v_pre_arg,
                dam_logits, self.o_norm_w, self.d_skip, self.rms_norm_eps, R,
            )
        else:
            o_sp_t = o_frames.view(T, B, H_tot, N, D).permute(1, 0, 3, 2, 4).reshape(B, T * N, H_tot, D)
            if R > 0:
                o_pre_4d = o_pre_bh.view(B, H_tot, R, D).permute(0, 2, 1, 3)
                o_mem_all = torch.cat([o_pre_4d, o_sp_t], dim=1)
            else:
                o_mem_all = o_sp_t
            dam_w = (2.0 * torch.sigmoid(dam_logits.to(dtype=adt))).unsqueeze(-1)
            skip_s = self.d_skip.to(dtype=adt).view(1, 1, H_tot, 1)
            o_fused = self._head_rms_norm(
                dam_w * o_mem_all.to(dtype=adt) + skip_s * v_all.to(dtype=adt)
            ).to(dtype=work_dtype)

        # Edge-case DDP safety: keep ALL parameters attached to autograd with exact 0.0 weight
        if (not did_online_update) or (not did_t0_imprint):
            zero_anchor = (
                0.0 * lam_el.sum()
                + 0.0 * drm_gate.sum()
                + 0.0 * sal_sp.sum()
                + 0.0 * vis_pred.sum()
                + 0.0 * gamma0_s.sum()
                + 0.0 * delta_h.sum()
                + 0.0 * eta_all.sum()
                + 0.0 * w0_3h.sum()
            ).to(dtype=work_dtype)
            o_fused = o_fused + zero_anchor

        o_flat = o_fused.reshape(B, L, self.d_model)
        out = self.wo(o_flat)
        if is_5d:
            out = out.view(B, T, Hp, Wp, self.d_model)

        if return_state:
            assert w_anc_all is not None and f0_all is not None
            w_up = w_all[:, :, :D]
            w_gate = w_all[:, :, D : 2 * D]
            w_down = w_all[:, :, 2 * D :]
            w_anc_up = w_anc_all[:, :, :D]
            w_anc_gate = w_anc_all[:, :, D : 2 * D]
            w_anc_down = w_anc_all[:, :, 2 * D :]
            f0_f = f0_all.to(dtype=adt)
            f0_up, f0_gate, f0_down = f0_f.chunk(3, dim=0)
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

    def forward(
        self,
        x: torch.Tensor,
        *,
        grid_thw: tuple[int, int, int] | None = None,
        n_prefix_tokens: int = 0,
        prompt_mask: torch.Tensor | None = None,
        yaad_vis_override: torch.Tensor | None = None,
        yaad_vis_tf_alpha: float = 0.0,
        init_state: YaadMemoryState | None = None,
        return_state: bool = False,
        conditioning: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        v_resid_lambda: torch.Tensor | float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, YaadMemoryState]:
        del conditioning, v0_resid, v_resid_lambda
        is_5d = x.ndim == 5
        R = int(n_prefix_tokens)
        if is_5d:
            B, T, Hp, Wp, C_in = x.shape
            L = T * Hp * Wp
            x_flat = x.reshape(B, L, C_in)
            thw = (T, Hp, Wp)
            R = 0
        elif x.ndim == 3:
            B, L, C_in = x.shape
            if grid_thw is None:
                raise ValueError("grid_thw=(T, H, W) is required for 3D input [B, L, C]")
            T, Hp, Wp = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
            if L != R + T * Hp * Wp:
                raise ValueError(f"L={L} != n_prefix_tokens={R} + T*H*W={T*Hp*Wp}")
            x_flat = x
            thw = (T, Hp, Wp)
        else:
            raise ValueError(f"Expected 5D [B, T, H, W, C] or 3D [B, L, C], got {tuple(x.shape)}")
        if C_in != self.d_model:
            raise ValueError(f"Expected C_in={self.d_model}, got {C_in}")

        q_flat = self.wq(x_flat)
        k_flat = self.wk(x_flat)
        v_flat = self.wv(x_flat)
        return self._forward_from_qkv(
            x_flat,
            q_flat,
            k_flat,
            v_flat,
            B=B,
            L=L,
            thw=thw,
            is_5d=is_5d,
            n_prefix_tokens=R,
            prompt_mask=prompt_mask,
            yaad_vis_override=yaad_vis_override,
            yaad_vis_tf_alpha=yaad_vis_tf_alpha,
            init_state=init_state,
            return_state=return_state,
        )

    def yaad_param_group_tags(self, prefix: str = "") -> dict[str, Any]:
        """Exact 100% parameter routing contract: 4 Tier-1 linears -> matrix_params, all inner -> aux_no_wd."""
        p = f"{prefix}." if prefix else ""
        matrix_params: list[tuple[str, nn.Parameter, nn.Linear]] = [
            (f"{p}wq.weight", self.wq.weight, self.wq),
            (f"{p}wk.weight", self.wk.weight, self.wk),
            (f"{p}wv.weight", self.wv.weight, self.wv),
            (f"{p}wo.weight", self.wo.weight, self.wo),
        ]
        aux_no_wd: list[tuple[str, nn.Parameter]] = [
            (f"{p}fast_w_ram_up_init", self.fast_w_ram_up_init),
            (f"{p}fast_w_ram_gate_init", self.fast_w_ram_gate_init),
            (f"{p}fast_w_ram_down_init", self.fast_w_ram_down_init),
            (f"{p}fast_w_drm_up_init", self.fast_w_drm_up_init),
            (f"{p}fast_w_drm_gate_init", self.fast_w_drm_gate_init),
            (f"{p}fast_w_drm_down_init", self.fast_w_drm_down_init),
            (f"{p}eta_proj.weight", self.eta_proj.weight),
            (f"{p}eta_proj.bias", self.eta_proj.bias),
            (f"{p}delta_huber", self.delta_huber),
            (f"{p}lambda_el", self.lambda_el),
            (f"{p}gamma_0_scale", self.gamma_0_scale),
            (f"{p}vis_proj.weight", self.vis_proj.weight),
            (f"{p}vis_proj.bias", self.vis_proj.bias),
            (f"{p}drm_gate_proj.weight", self.drm_gate_proj.weight),
            (f"{p}drm_gate_proj.bias", self.drm_gate_proj.bias),
            (f"{p}salience_proj.weight", self.salience_proj.weight),
            (f"{p}dam_gate_proj.weight", self.dam_gate_proj.weight),
            (f"{p}dam_gate_proj.bias", self.dam_gate_proj.bias),
            (f"{p}o_norm_w", self.o_norm_w),
            (f"{p}d_skip", self.d_skip),
        ]
        return {
            "matrix_params": matrix_params,
            "aux_no_wd": aux_no_wd,
            "aux_decay": [],
        }

    # Duck-typed alias discovered automatically by stock unmodified `partition_vos_model`
    gdn2_param_group_tags = yaad_param_group_tags

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, banks=2 (RAM+DRM), yaad_heads={self.yaad_heads}/bank, "
            f"head_dim={self.head_dim}, ns_steps={self.ns_steps}, huber={self.huber_mode!r}, "
            f"use_2d_rope={self.use_2d_rope}, backend={self.backend!r}"
        )


# =============================================================================
# 5. Optimizer Hygiene Auditor (Verifies Zero WD / Cautious / NorMuon Leaks)
# =============================================================================


def audit_yaad_param_routing(optimizer: Any, model: nn.Module) -> dict[str, Any]:
    """Assert EVERY `YaadETTTMemoryBlock` `fast_w*` & inner gate param is strictly in `aux_no_wd`."""
    vos = model.module if hasattr(model, "module") else model
    if hasattr(vos, "_orig_mod"):
        vos = vos._orig_mod

    yaad_tier1_ids: dict[int, str] = {}
    yaad_inner_ids: dict[int, str] = {}
    for mod_name, mod in vos.named_modules():
        orig = getattr(mod, "_orig_mod", mod)
        if isinstance(orig, YaadETTTMemoryBlock):
            tags = orig.yaad_param_group_tags(prefix=mod_name)
            for pname, p, _lin in tags["matrix_params"]:
                yaad_tier1_ids[id(p)] = pname
            for pname, p in tags["aux_no_wd"]:
                yaad_inner_ids[id(p)] = pname

    if not yaad_inner_ids:
        raise AssertionError("No YaadETTTMemoryBlock modules found in model!")

    param_routing: dict[int, tuple[str, dict[str, Any]]] = {}

    def _collect_opt(opt_obj: Any, kind: str) -> None:
        if opt_obj is None:
            return
        if hasattr(opt_obj, "sub_optimizers"):
            for sub in opt_obj.sub_optimizers:
                _collect_opt(sub, f"{kind}:{type(sub).__name__}")
            return
        if hasattr(opt_obj, "attn_opt") or hasattr(opt_obj, "mlp_opt"):
            _collect_opt(getattr(opt_obj, "attn_opt", None), f"{kind}:attn")
            _collect_opt(getattr(opt_obj, "mlp_opt", None), f"{kind}:mlp")
            return
        for g in getattr(opt_obj, "param_groups", []):
            for p in g.get("params", []):
                param_routing[id(p)] = (f"{kind}:{type(opt_obj).__name__}", g)

    _collect_opt(getattr(optimizer, "matrix_opt", None), "matrix")
    _collect_opt(getattr(optimizer, "aux_opt", None), "aux")
    if not param_routing:
        _collect_opt(optimizer, "opt")

    for pid, pname in yaad_tier1_ids.items():
        if pid not in param_routing:
            raise AssertionError(f"Yaad Tier-1 param missing from optimizer: {pname}")
        owner, _g = param_routing[pid]
        if not owner.startswith("matrix"):
            raise AssertionError(f"Yaad Tier-1 param {pname} misrouted to {owner!r} (expected matrix)")

    inner_lrs: dict[str, float] = {}
    for pid, pname in yaad_inner_ids.items():
        if pid not in param_routing:
            raise AssertionError(f"Yaad inner param missing from optimizer: {pname}")
        owner, g = param_routing[pid]
        if "Muon" in owner or "OKLS" in owner or owner.startswith("matrix"):
            raise AssertionError(
                f"CRITICAL ROUTING LEAK: Yaad inner param {pname} entered matrix/Muon optimizer {owner!r}!"
            )
        wd = float(g.get("weight_decay", 0.0))
        if wd != 0.0:
            raise AssertionError(
                f"CRITICAL WD LEAK: Yaad inner param {pname} has weight_decay={wd} (MUST be 0.0)!"
            )
        if bool(g.get("cautious", False)):
            raise AssertionError(
                f"CRITICAL CAUTIOUS LEAK: Yaad inner param {pname} has cautious=True (MUST be False)!"
            )
        if bool(g.get("cautious_wd", False)):
            raise AssertionError(
                f"CRITICAL CAUTIOUS_WD LEAK: Yaad inner param {pname} has cautious_wd=True (MUST be False)!"
            )
        inner_lrs[pname] = float(g.get("lr", 0.0))

    return {
        "n_yaad_tier1_params": len(yaad_tier1_ids),
        "n_yaad_inner_params": len(yaad_inner_ids),
        "all_inner_wd_zero": True,
        "all_inner_cautious_false": True,
        "zero_muon_leaks": True,
        "inner_lrs_unique": sorted(set(inner_lrs.values())),
    }


__all__ = [
    "YaadETTTMemoryBlock",
    "YaadMemoryState",
    "audit_yaad_param_routing",
    "newton_schulz_3_batched",
    "swiglu_fast_forward",
    "swiglu_huber_analytical_grad",
    "yaad_huber_residual",
    "yaad_ns3_ettt",
    "yaad_ns3_ettt_pytorch",
    "yaad_swiglu_huber_grad",
    "yaad_swiglu_query",
    "yaad_swiglu_query_huber",
]
