"""Track 1 Wave 7C: Gen 8 `Q3` `HyenaND3D` Pre/Post-FFT Zero-Saved-Intermediate Fusion.

Builds strictly on top of live `060f16e` `second_opt.vos.hyena_nd` (preserving its built-in
Wave-3 zero-HBM-spectra `FFTConv2D` completely untouched!) and fuses BOTH pre-FFT and post-FFT
seams under the isolated `gb300_hyena_q3::*` custom_op namespace:

1. **Seam 1 (`gb300_hyena_q3::pre_fft_{fwd,bwd}`):**
   Fuses `dwconv2d_3x3(Q, K, V) + dwconv1d_t_3(Q, K, V) + inner_gate(Q, K -> z_bhl)` with
   **ZERO saved `(qs, ks, vs)` intermediates** (`-402.7 MiB/blk` @ `512^2 T=8`,
   `-805.3 MiB/blk` @ `512^2 T=16`, i.e., `-805 MiB` / `-1.61 GiB` across `2xH`).
   - Forward: zero-spill `int32`-offset 3-stream `dwconv2d` -> 1-pass `dwconv1d_t(Q, K)` +
     unnormalized `q * silu(k)` + `BLH->BHL` -> `dwconv1d_t(V)` -> immediately frees `(qs, ks, vs)`
     -> contiguous `[B, N, n_c]` in-place `L2Norm + RMSNorm` scaling of `z_bhl`.
   - Backward: exploits ALREADY-saved `z_bhl` (`c_rms = mean(z_bhl * dz_bhl)`, exact even when
     `in_norm_w[c] == 0`, and `dot_q = C * eps * rstd^2 * c_rms` gated for `||q||_2 < 1e-12`) to
     eliminate the entire 2nd pass over `(qs, ks, dz)` AND uses 1-pass temporal accumulator sliding
     to emit `(dqs, dks)` directly in registers (zero `dq_tmp`/`dk_tmp` HBM!).

2. **Seam 2 (`gb300_hyena_q3::post_fft_{fwd,bwd}`):**
   Fuses `conv1d_t(h_hw, kern_t, shortcut_t) + outer_gate_norm(h_tot, v_blh, out_norm_w) -> y_blh`
   with **ZERO saved `h_tot` activation** (`-134.2 MiB/blk` @ `512^2 T=8`,
   `-268.4 MiB/blk` @ `512^2 T=16`, i.e., `-268 MiB` / `-537 MiB` across `2xH`).
   - Forward: Tensor-Core `tl.dot` `conv1d_t` (`num_warps=2`) -> 1-pass `outer_gate` (`BN=32, BC=64`)
     -> immediately frees `h_tot` -> contiguous `[N, n_c]` in-place `RMSNorm` scaling of `y_blh`.
   - Backward: exploits ALREADY-saved `y_blh` (`c_rms = mean(y_blh * dy_blh)`, exact even when
     `out_norm_w[c] == 0`) to replace 2-pass `outer_gate` bwd with 1-pass `outer_gate` bwd
     (`BN=32, BC=64, nw=4`) + single-split `N_SPLITS=1` `num_warps=2` `conv1d_t` bwd + fused
     zero-scratch `dM -> (dkt, dst)` Triton projection (handles both shared & FiLM-batched `kern_t`).

All kernels obey Blackwell `sm_103` invariants:
- `SMEM <= 99 KiB` fixed-tile (actual max `<= 20 KiB`), `0` register spills, `0 B` persistent
  scratch, `0` atomics (`0.0` bit-for-bit determinism), explicit `AutocastCUDA` (FP32/FP16/BF16),
  stride-exact non-aliasing `register_fake` + `register_autograd`, `torch.compile(fullgraph=True)`
  (`0` graph breaks), and `DDP(static_graph=True)` native (zero `TrunkCUDAGraph` required).
"""

from __future__ import annotations

from dataclasses import dataclass
import types
from typing import Any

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

from second_opt.vos.hyena_nd import (
    HyenaND3D,
    _hyena_dwconv1d_t_qkv_fwd_op,
    _hyena_dwconv2d_qkv_fwd_op,
    _hyena_dwconv3d_qkv_fwd_op,
    _hyena_fftconv2d_v1_fwd_op,
    _hyena_fftconv3d_fwd_op,
    _hyena_inner_gate_fwd_op,
    _hyena_outer_gate_fwd_op,
)

__all__ = [
    "HyenaQ3Wave7PatchReport",
    "hyena_q3_pre_fft",
    "hyena_q3_post_fft",
    "patch_hyena_q3_wave7",
    "get_q3_compiled_kernels",
]

# Track compiled Triton kernel handles for programmatic SMEM / spill verification in tests.
_COMPILED_KERNELS: dict[str, Any] = {}


def get_q3_compiled_kernels() -> dict[str, Any]:
    """Return dict of `{name: CompiledKernel}` populated on CUDA launches for audit tests."""
    return dict(_COMPILED_KERNELS)


def _record_kernel(name: str, compiled: Any) -> None:
    if compiled is not None:
        _COMPILED_KERNELS[name] = compiled


def _dot_prec_for_dtype(dtype: torch.dtype) -> str:
    # TF32 Tensor Cores for BF16/FP16 (<3e-3 vs 7.8e-3 BF16 ULP), exact IEEE FP32 FMA for FP32!
    return "tf32" if dtype in (torch.bfloat16, torch.float16) else "ieee"


# =============================================================================
# 1. Pure-PyTorch Exact Reference Fallbacks (CPU / FP64 / non-Triton)
# =============================================================================

def _rmsnorm_cf_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float() if x.dtype in (torch.bfloat16, torch.float16) else x
    wf = w.to(dtype=xf.dtype).view(1, -1, 1, 1, 1)
    rstd = torch.rsqrt(xf.pow(2).mean(dim=1, keepdim=True) + eps)
    return xf * rstd * wf


def _pre_fft_ref_fwd(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, W, C = q_proj.shape
    out_dtype = q_proj.dtype
    work_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32

    qkv = torch.cat((q_proj, k_proj, v_proj), dim=-1).to(dtype=work_dtype).movedim(-1, 1).contiguous()
    w2 = w_2d.to(dtype=work_dtype)
    wt = w_t.to(dtype=work_dtype)
    qkv = F.conv3d(qkv, w2, bias=None, stride=1, padding=(0, 1, 1), groups=3 * C)
    if causal_temporal:
        qkv = F.pad(qkv, (0, 0, 0, 0, 2, 0))
        qkv = F.conv3d(qkv, wt, bias=None, stride=1, padding=(0, 0, 0), groups=3 * C)
    else:
        qkv = F.conv3d(qkv, wt, bias=None, stride=1, padding=(1, 0, 0), groups=3 * C)
    q, k, v = qkv.chunk(3, dim=1)  # [B, C, T, H, W]

    q_norm = torch.linalg.vector_norm(q, ord=2, dim=1, keepdim=True).clamp_min(1e-12)
    inv_ql2 = (1.0 / q_norm).squeeze(1).reshape(B, T, H * W).to(torch.float32)
    q_hat = q / q_norm
    u = q_hat * F.silu(k)
    rstd_5d = torch.rsqrt(u.pow(2).mean(dim=1, keepdim=True) + eps)
    rstd = rstd_5d.squeeze(1).reshape(B, T, H * W).to(torch.float32)
    z_bhl = (u * rstd_5d * in_norm_w.to(dtype=work_dtype).view(1, C, 1, 1, 1)).to(dtype=out_dtype)
    v_blh = v.movedim(1, -1).contiguous().to(dtype=out_dtype)
    return z_bhl, v_blh, inv_ql2, rstd


def _pre_fft_ref_bwd(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    dz_bhl: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    work_dtype = torch.float64 if q_proj.dtype == torch.float64 else torch.float32
    with torch.enable_grad():
        q = q_proj.detach().to(work_dtype).requires_grad_(True)
        k = k_proj.detach().to(work_dtype).requires_grad_(True)
        v = v_proj.detach().to(work_dtype).requires_grad_(True)
        w2 = w_2d.detach().to(work_dtype).requires_grad_(True)
        wt = w_t.detach().to(work_dtype).requires_grad_(True)
        inw = in_norm_w.detach().to(work_dtype).requires_grad_(True)
        z_f, v_f, _, _ = _pre_fft_ref_fwd(q, k, v, w2, wt, inw, eps, causal_temporal)
        grads = torch.autograd.grad(
            (z_f, v_f),
            (q, k, v, w2, wt, inw),
            (dz_bhl.to(work_dtype), dv_blh.to(work_dtype)),
        )
    return (
        grads[0].to(q_proj.dtype),
        grads[1].to(k_proj.dtype),
        grads[2].to(v_proj.dtype),
        grads[3].to(w_2d.dtype),
        grads[4].to(w_t.dtype),
        grads[5].to(in_norm_w.dtype),
    )


def _post_fft_ref_fwd(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, C, T, H, W = h_hw.shape
    out_dtype = h_hw.dtype
    work_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32

    hf = h_hw.to(work_dtype)
    ktf = kern_t.to(work_dtype)
    stf = shortcut_t.to(work_dtype)
    vf = v_blh.to(work_dtype).movedim(-1, 1)  # [B, C, T, H, W]
    owf = out_norm_w.to(work_dtype)

    C_k = ktf.shape[1]
    G = C // C_k
    KT = ktf.shape[2]
    crop_t = 0 if causal_temporal else (T - 1)
    ot = torch.arange(T, device=h_hw.device)
    it = torch.arange(T, device=h_hw.device)
    lag = crop_t + ot[:, None] - it[None, :]
    valid = (lag >= 0) & (lag < KT)
    lag_safe = lag.clamp(0, KT - 1)

    # M: [Bk, C_k, T, T]
    M_k = ktf[:, :, lag_safe] * valid.to(work_dtype).view(1, 1, T, T)
    if M_k.shape[0] == 1 and B > 1:
        M_k = M_k.expand(B, C_k, T, T)
    M_c = M_k if G == 1 else M_k.repeat_interleave(G, dim=1)  # [B, C, T, T]
    eye = torch.eye(T, device=h_hw.device, dtype=work_dtype).view(1, 1, T, T)
    M_c = M_c + stf.view(1, C, 1, 1) * eye

    h_tot = torch.matmul(M_c, hf.reshape(B, C, T, H * W)).reshape(B, C, T, H, W)
    y_pre = torch.sigmoid(vf) * h_tot
    rstd_5d = torch.rsqrt(y_pre.pow(2).mean(dim=1, keepdim=True) + eps)
    y_cf = y_pre * rstd_5d * owf.view(1, C, 1, 1, 1)
    y_blh = y_cf.movedim(1, -1).contiguous().to(dtype=out_dtype)
    rstd_out = rstd_5d.squeeze(1).reshape(B, T, H * W).to(torch.float32)
    return y_blh, rstd_out


def _post_fft_ref_bwd(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    dy_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    work_dtype = torch.float64 if h_hw.dtype == torch.float64 else torch.float32
    with torch.enable_grad():
        h = h_hw.detach().to(work_dtype).requires_grad_(True)
        kt = kern_t.detach().to(work_dtype).requires_grad_(True)
        st = shortcut_t.detach().to(work_dtype).requires_grad_(True)
        v = v_blh.detach().to(work_dtype).requires_grad_(True)
        ow = out_norm_w.detach().to(work_dtype).requires_grad_(True)
        y_f, _ = _post_fft_ref_fwd(h, kt, st, v, ow, eps, causal_temporal)
        grads = torch.autograd.grad(y_f, (h, kt, st, v, ow), dy_blh.to(work_dtype))
    return (
        grads[0].to(h_hw.dtype),
        grads[1].to(kern_t.dtype),
        grads[2].to(shortcut_t.dtype),
        grads[3].to(v_blh.dtype),
        grads[4].to(out_norm_w.dtype),
    )


# =============================================================================
# 2. Triton 3.9 Kernels — Seam 1 (Pre-FFT) & Seam 2 (Post-FFT)
#    All fixed-tile SMEM <= 20 KiB, 0 spills, 0 atomics, 0.0 determinism.
# =============================================================================

if _HAS_TRITON:

    # -------------------------------------------------------------------------
    # Seam 1 Kernels
    # -------------------------------------------------------------------------

    @triton.jit
    def _q3_dw2d_qkv_3stream_conv_kernel(
        q_ptr, k_ptr, v_ptr,            # [BT, H, W, C] contiguous
        w_ptr,                          # [3, 9, C] contiguous
        oq_ptr, ok_ptr, ov_ptr,         # [BT, H, W, C] contiguous
        BT, H, W, C, n_w,
        SIGN: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-spill `int32`-offset 3-stream 3x3 depthwise spatial conv (SIGN=1 fwd, -1 bwd)."""
        pid_cw = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_sbt = tl.program_id(2).to(tl.int64)

        pid_w = pid_cw % n_w
        pid_c = pid_cw // n_w
        BT64 = tl.full((), BT, tl.int64)
        s = pid_sbt // BT64
        bt = pid_sbt % BT64
        C64 = tl.full((), C, tl.int64)
        WC = W * C
        bt_base = bt * (tl.full((), H, tl.int64) * WC)

        x_ptr = tl.where(s == 0, q_ptr, tl.where(s == 1, k_ptr, v_ptr))
        y_ptr = tl.where(s == 0, oq_ptr, tl.where(s == 1, ok_ptr, ov_ptr))

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        cm = c_offs < C
        wb = s * (9 * C64)
        if SIGN == 1:
            w00 = tl.load(w_ptr + wb + 0 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w01 = tl.load(w_ptr + wb + 1 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w02 = tl.load(w_ptr + wb + 2 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w10 = tl.load(w_ptr + wb + 3 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w11 = tl.load(w_ptr + wb + 4 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w12 = tl.load(w_ptr + wb + 5 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w20 = tl.load(w_ptr + wb + 6 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w21 = tl.load(w_ptr + wb + 7 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w22 = tl.load(w_ptr + wb + 8 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
        else:
            w00 = tl.load(w_ptr + wb + 8 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w01 = tl.load(w_ptr + wb + 7 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w02 = tl.load(w_ptr + wb + 6 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w10 = tl.load(w_ptr + wb + 5 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w11 = tl.load(w_ptr + wb + 4 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w12 = tl.load(w_ptr + wb + 3 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w20 = tl.load(w_ptr + wb + 2 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w21 = tl.load(w_ptr + wb + 1 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w22 = tl.load(w_ptr + wb + 0 * C + c_offs, mask=cm, other=0.0).to(tl.float32)

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        wm_0 = w_offs < W
        wm_m1 = wm_0 & (w_offs > 0)
        wm_p1 = (w_offs + 1) < W
        m_m1 = wm_m1[:, None] & cm[None, :]
        m_0 = wm_0[:, None] & cm[None, :]
        m_p1 = wm_p1[:, None] & cm[None, :]
        off_0 = w_offs[:, None] * C + c_offs[None, :]

        h0 = pid_h * BLOCK_H
        h_end = tl.minimum(h0 + BLOCK_H, H)

        acc_cur = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        if h0 > 0:
            rb = bt_base + (h0 - 1) * WC
            acc_cur += tl.load(x_ptr + rb + (off_0 - C), mask=m_m1, other=0.0).to(tl.float32) * w00[None, :]
            acc_cur += tl.load(x_ptr + rb + off_0,       mask=m_0,  other=0.0).to(tl.float32) * w01[None, :]
            acc_cur += tl.load(x_ptr + rb + (off_0 + C), mask=m_p1, other=0.0).to(tl.float32) * w02[None, :]
        acc_prev = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

        for dr in range(0, BLOCK_H):
            r = h0 + dr
            if r < h_end:
                rb = bt_base + r * WC
                x = tl.load(x_ptr + rb + (off_0 - C), mask=m_m1, other=0.0).to(tl.float32)
                y_prev = acc_prev + x * w20[None, :]
                next_prev = acc_cur + x * w10[None, :]
                next_cur = x * w00[None, :]

                x = tl.load(x_ptr + rb + off_0, mask=m_0, other=0.0).to(tl.float32)
                y_prev += x * w21[None, :]
                next_prev += x * w11[None, :]
                next_cur += x * w01[None, :]

                x = tl.load(x_ptr + rb + (off_0 + C), mask=m_p1, other=0.0).to(tl.float32)
                y_prev += x * w22[None, :]
                next_prev += x * w12[None, :]
                next_cur += x * w02[None, :]

                if dr > 0:
                    tl.store(y_ptr + bt_base + (r - 1) * WC + off_0, y_prev, mask=m_0)
                acc_prev = next_prev
                acc_cur = next_cur

        if h_end > h0:
            if h_end < H:
                rb = bt_base + h_end * WC
                acc_prev += tl.load(x_ptr + rb + (off_0 - C), mask=m_m1, other=0.0).to(tl.float32) * w20[None, :]
                acc_prev += tl.load(x_ptr + rb + off_0,       mask=m_0,  other=0.0).to(tl.float32) * w21[None, :]
                acc_prev += tl.load(x_ptr + rb + (off_0 + C), mask=m_p1, other=0.0).to(tl.float32) * w22[None, :]
            tl.store(y_ptr + bt_base + (h_end - 1) * WC + off_0, acc_prev, mask=m_0)

    @triton.jit
    def _q3_dw2d_qkv_dw_nobarrier_kernel(
        q_ptr, k_ptr, v_ptr,            # [BT, H, W, C] contiguous
        dq_ptr, dk_ptr, dv_ptr,         # [BT, H, W, C] contiguous
        dw_part_ptr,                    # [3, BT, 9, C] FP32
        BT, H, W, C,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-launch 3-stream zero-barrier `dw_2d` kernel (zero `tl.sum` inside H/W loops)."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_kh = tl.program_id(1).to(tl.int64)
        pid_sbt = tl.program_id(2).to(tl.int64)

        BT64 = tl.full((), BT, tl.int64)
        s = pid_sbt // BT64
        bt = pid_sbt % BT64
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        WC64 = W64 * C64
        bt_base = bt * H64 * WC64

        x_ptr = tl.where(s == 0, q_ptr, tl.where(s == 1, k_ptr, v_ptr))
        dy_ptr = tl.where(s == 0, dq_ptr, tl.where(s == 1, dk_ptr, dv_ptr))

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C64
        acc0 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

        dh = pid_kh - 1
        r_end = tl.maximum(tl.full((), 0, tl.int64), tl.minimum(H64, H64 - dh))
        r_start = tl.minimum(tl.maximum(tl.full((), 0, tl.int64), -dh), r_end)

        for w0 in range(0, W, BLOCK_W):
            w_offs = tl.full((), 1, tl.int64) * w0 + tl.arange(0, BLOCK_W).to(tl.int64)
            wm = w_offs < W64
            iw_m1 = w_offs - 1
            iw_p1 = w_offs + 1
            m_m1 = (wm & (iw_m1 >= 0))[:, None] & cm[None, :]
            m_0 = wm[:, None] & cm[None, :]
            m_p1 = (wm & (iw_p1 < W64))[:, None] & cm[None, :]
            off_m1 = iw_m1[:, None] * C64 + c_offs[None, :]
            off_0 = w_offs[:, None] * C64 + c_offs[None, :]
            off_p1 = iw_p1[:, None] * C64 + c_offs[None, :]

            for r in range(r_start, r_end):
                rb_dy = bt_base + r * WC64
                rb_x = bt_base + (r + dh) * WC64
                dy0 = tl.load(dy_ptr + rb_dy + off_0, mask=m_0, other=0.0).to(tl.float32)
                xm1 = tl.load(x_ptr + rb_x + off_m1, mask=m_m1, other=0.0).to(tl.float32)
                x0 = tl.load(x_ptr + rb_x + off_0, mask=m_0, other=0.0).to(tl.float32)
                xp1 = tl.load(x_ptr + rb_x + off_p1, mask=m_p1, other=0.0).to(tl.float32)
                acc0 += xm1 * dy0
                acc1 += x0 * dy0
                acc2 += xp1 * dy0

        dw_base = (s * BT64 + bt) * (9 * C64) + (pid_kh * 3) * C64
        tl.store(dw_part_ptr + dw_base + 0 * C64 + c_offs, tl.sum(acc0, axis=0), mask=cm)
        tl.store(dw_part_ptr + dw_base + 1 * C64 + c_offs, tl.sum(acc1, axis=0), mask=cm)
        tl.store(dw_part_ptr + dw_base + 2 * C64 + c_offs, tl.sum(acc2, axis=0), mask=cm)

    @triton.jit
    def _q3_dw1d_qk_unnorm_fwd_kernel(
        qs_ptr, ks_ptr,                 # [B, T, S, C]
        wt_ptr,                         # [3, 3, C]
        z_ptr,                          # [B, C, T, S] (unnorm output)
        ql2_part_ptr,                   # [B, T, S, n_c] FP32
        u2_part_ptr,                    # [B, T, S, n_c] FP32
        T, S, C, n_c,
        T_SHIFT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass fused dwconv1d_t(Q, K) + q*silu(k) + BLH->BHL + contiguous partial norms."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        pid_bt = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        C64 = tl.full((), C, tl.int64)
        SC64 = S64 * C64
        TS64 = T64 * S64
        b = pid_bt // T64
        t = pid_bt % T64

        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        sm = s_offs < S64
        cm = c_offs < C64
        m_sc = sm[:, None] & cm[None, :]
        m_cs = cm[:, None] & sm[None, :]
        sc = s_offs[:, None] * C64 + c_offs[None, :]

        wtq0 = tl.load(wt_ptr + 0 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtq1 = tl.load(wt_ptr + 1 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtq2 = tl.load(wt_ptr + 2 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk0 = tl.load(wt_ptr + 3 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk1 = tl.load(wt_ptr + 4 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk2 = tl.load(wt_ptr + 5 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)

        t0 = t - T_SHIFT
        t1 = t + 1 - T_SHIFT
        t2 = t + 2 - T_SHIFT
        qv = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        kv = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        if (t0 >= 0) & (t0 < T64):
            off = (b * T64 + t0) * SC64 + sc
            qv += tl.load(qs_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtq0[None, :]
            kv += tl.load(ks_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtk0[None, :]
        if (t1 >= 0) & (t1 < T64):
            off = (b * T64 + t1) * SC64 + sc
            qv += tl.load(qs_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtq1[None, :]
            kv += tl.load(ks_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtk1[None, :]
        if (t2 >= 0) & (t2 < T64):
            off = (b * T64 + t2) * SC64 + sc
            qv += tl.load(qs_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtq2[None, :]
            kv += tl.load(ks_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtk2[None, :]

        uv = qv * (kv * tl.sigmoid(kv))
        z_off = (b * C64 + c_offs[:, None]) * TS64 + t * S64 + s_offs[None, :]
        tl.store(z_ptr + z_off, tl.trans(uv), mask=m_cs)
        p_off = (pid_bt * S64 + s_offs) * n_c + pid_c
        tl.store(ql2_part_ptr + p_off, tl.sum(tl.where(m_sc, qv * qv, 0.0), axis=1), mask=sm)
        tl.store(u2_part_ptr + p_off, tl.sum(tl.where(m_sc, uv * uv, 0.0), axis=1), mask=sm)

    @triton.jit
    def _q3_dw1d_v_fwd_kernel(
        vs_ptr,                         # [B, T, S, C]
        wv_ptr,                         # [3, C]
        v_out_ptr,                      # [B, T, S, C]
        T, S, C,
        T_SHIFT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """3-tap temporal depthwise conv for V in BLH layout."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        pid_bt = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        C64 = tl.full((), C, tl.int64)
        SC64 = S64 * C64
        b = pid_bt // T64
        t = pid_bt % T64

        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C64
        m = (s_offs < S64)[:, None] & cm[None, :]
        sc = s_offs[:, None] * C64 + c_offs[None, :]

        w0 = tl.load(wv_ptr + 0 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w1 = tl.load(wv_ptr + 1 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w2 = tl.load(wv_ptr + 2 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)

        t0 = t - T_SHIFT
        t1 = t + 1 - T_SHIFT
        t2 = t + 2 - T_SHIFT
        acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        if (t0 >= 0) & (t0 < T64):
            acc += tl.load(vs_ptr + (b * T64 + t0) * SC64 + sc, mask=m, other=0.0).to(tl.float32) * w0[None, :]
        if (t1 >= 0) & (t1 < T64):
            acc += tl.load(vs_ptr + (b * T64 + t1) * SC64 + sc, mask=m, other=0.0).to(tl.float32) * w1[None, :]
        if (t2 >= 0) & (t2 < T64):
            acc += tl.load(vs_ptr + (b * T64 + t2) * SC64 + sc, mask=m, other=0.0).to(tl.float32) * w2[None, :]
        tl.store(v_out_ptr + pid_bt * SC64 + sc, acc, mask=m)

    @triton.jit
    def _q3_in_norm_bhl_inplace_kernel(
        z_ptr,                          # [B, C, N] in-place
        ql2_part_ptr,                   # [B, N, n_c] FP32 contiguous
        u2_part_ptr,                    # [B, N, n_c] FP32 contiguous
        inw_ptr,                        # [C]
        inv_ql2_ptr,                    # [B, N] FP32
        rstd_ptr,                       # [B, N] FP32
        C, N, n_c,
        NC_PAD: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Contiguous partial-norm reduction + in-place L2Norm*RMSNorm scaling of `z_bhl`."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        C64 = tl.full((), C, tl.int64)
        N64 = tl.full((), N, tl.int64)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        nm = n_offs < N64
        k_offs = tl.arange(0, NC_PAD).to(tl.int64)
        m_nk = nm[:, None] & (k_offs < n_c)[None, :]
        p_off = (pid_b * N64 + n_offs[:, None]) * n_c + k_offs[None, :]
        q_sq = tl.sum(tl.load(ql2_part_ptr + p_off, mask=m_nk, other=0.0), axis=1)
        u_sq = tl.sum(tl.load(u2_part_ptr + p_off, mask=m_nk, other=0.0), axis=1)

        inv_ql2 = 1.0 / tl.maximum(tl.sqrt(q_sq), 1e-12)
        rstd = tl.math.rsqrt((u_sq * inv_ql2 * inv_ql2) / C + eps)
        bn_off = pid_b * N64 + n_offs
        tl.store(inv_ql2_ptr + bn_off, inv_ql2, mask=nm)
        tl.store(rstd_ptr + bn_off, rstd, mask=nm)

        comb = inv_ql2 * rstd
        z_b_base = pid_b * C64 * N64
        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            cm = c_offs < C64
            m_cn = cm[:, None] & nm[None, :]
            off = z_b_base + c_offs[:, None] * N64 + n_offs[None, :]
            z = tl.load(z_ptr + off, mask=m_cn, other=0.0).to(tl.float32)
            w = tl.load(inw_ptr + c_offs, mask=cm, other=0.0).to(tl.float32)
            tl.store(z_ptr + off, z * (w[:, None] * comb[None, :]), mask=m_cn)

    @triton.jit
    def _q3_crms_bhl_kernel(
        z_ptr,                          # [B, C, N] ALREADY saved by FFTConv2D!
        dz_ptr,                         # [B, C, N]
        inv_ql2_ptr,                    # [B, N] FP32
        rstd_ptr,                       # [B, N] FP32
        crms_ptr,                       # [B, N] FP32
        dotq_ptr,                       # [B, N] FP32
        C, N,
        eps: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Exact `c_rms = mean(z_bhl * dz_bhl)` & gated `dot_q` (zero division by `in_norm_w`!)."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        C64 = tl.full((), C, tl.int64)
        N64 = tl.full((), N, tl.int64)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        nm = n_offs < N64
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        b_base = pid_b * C64 * N64
        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            m_cn = (c_offs < C64)[:, None] & nm[None, :]
            off = b_base + c_offs[:, None] * N64 + n_offs[None, :]
            z = tl.load(z_ptr + off, mask=m_cn, other=0.0).to(tl.float32)
            dz = tl.load(dz_ptr + off, mask=m_cn, other=0.0).to(tl.float32)
            acc += tl.sum(tl.where(m_cn, z * dz, 0.0), axis=0)

        c_rms = acc / C
        bn_off = pid_b * N64 + n_offs
        inv_ql2 = tl.load(inv_ql2_ptr + bn_off, mask=nm, other=0.0)
        rstd = tl.load(rstd_ptr + bn_off, mask=nm, other=0.0)
        dot_q = tl.where(inv_ql2 < 0.999999e12, c_rms * (C * eps) * (rstd * rstd), 0.0)
        tl.store(crms_ptr + bn_off, c_rms, mask=nm)
        tl.store(dotq_ptr + bn_off, dot_q, mask=nm)

    @triton.jit
    def _q3_dw1d_qk_gate_1pass_bwd_kernel(
        qs_ptr, ks_ptr,                 # [B, T, S, C]
        wt_ptr,                         # [3, 3, C]
        inw_ptr,                        # [C]
        dz_ptr,                         # [B, C, T*S]
        inv_ql2_ptr, rstd_ptr,          # [B, T*S] FP32
        crms_ptr, dotq_ptr,             # [B, T*S] FP32
        dqs_ptr, dks_ptr,               # [B, T, S, C]
        dwt_part_ptr,                   # [B * n_s, 2, 3, C] FP32
        dinw_part_ptr,                  # [B * n_s, C] FP32
        T, S, C, n_s,
        T_SHIFT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass zero-spill QK inner_gate + dw1d_t bwd emitting (dqs, dks) directly (0 dq_tmp/dk_tmp!)."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        C64 = tl.full((), C, tl.int64)
        SC64 = S64 * C64
        TS64 = T64 * S64
        b_sc_base = pid_b * T64 * SC64

        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        sm = s_offs < S64
        cm = c_offs < C64
        m_sc = sm[:, None] & cm[None, :]
        m_cs = cm[:, None] & sm[None, :]
        sc = s_offs[:, None] * C64 + c_offs[None, :]

        wtq0 = tl.load(wt_ptr + 0 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtq1 = tl.load(wt_ptr + 1 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtq2 = tl.load(wt_ptr + 2 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk0 = tl.load(wt_ptr + 3 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk1 = tl.load(wt_ptr + 4 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk2 = tl.load(wt_ptr + 5 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        inw = tl.load(inw_ptr + c_offs, mask=cm, other=0.0).to(tl.float32)

        dz_b_base = (pid_b * C64 + c_offs[:, None]) * TS64 + s_offs[None, :]
        stat_b_base = pid_b * TS64 + s_offs

        dwq0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dwq1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dwq2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dwk0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dwk1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dwk2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dinw = tl.zeros((BLOCK_C,), dtype=tl.float32)

        adqs_prev = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        adqs_cur = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        adks_prev = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        adks_cur = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)

        if T_SHIFT == 1:
            qs_prev = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            ks_prev = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            qs_cur = tl.load(qs_ptr + b_sc_base + sc, mask=m_sc, other=0.0).to(tl.float32)
            ks_cur = tl.load(ks_ptr + b_sc_base + sc, mask=m_sc, other=0.0).to(tl.float32)

            for t in range(0, T):
                t64 = tl.full((), 1, tl.int64) * t
                if t + 1 < T:
                    nxt = b_sc_base + (t64 + 1) * SC64 + sc
                    qs_next = tl.load(qs_ptr + nxt, mask=m_sc, other=0.0).to(tl.float32)
                    ks_next = tl.load(ks_ptr + nxt, mask=m_sc, other=0.0).to(tl.float32)
                else:
                    qs_next = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
                    ks_next = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)

                qv = qs_prev * wtq0[None, :] + qs_cur * wtq1[None, :] + qs_next * wtq2[None, :]
                kv = ks_prev * wtk0[None, :] + ks_cur * wtk1[None, :] + ks_next * wtk2[None, :]

                dz_sc = tl.trans(tl.load(dz_ptr + dz_b_base + t64 * S64, mask=m_cs, other=0.0).to(tl.float32))
                so = stat_b_base + t64 * S64
                iq = tl.load(inv_ql2_ptr + so, mask=sm, other=0.0)
                rs = tl.load(rstd_ptr + so, mask=sm, other=0.0)
                cr = tl.load(crms_ptr + so, mask=sm, other=0.0)
                dq_s = tl.load(dotq_ptr + so, mask=sm, other=0.0)

                sig = tl.sigmoid(kv)
                sk = kv * sig
                qh = qv * iq[:, None]
                uh = qh * sk * rs[:, None]
                dinw += tl.sum(tl.where(m_sc, dz_sc * uh, 0.0), axis=0)
                du = (dz_sc * inw[None, :] - uh * cr[:, None]) * rs[:, None]
                dq_t = (du * sk - qh * dq_s[:, None]) * iq[:, None]
                dk_t = du * qh * (sig * (1.0 + kv * (1.0 - sig)))

                dwq0 += tl.sum(tl.where(m_sc, dq_t * qs_prev, 0.0), axis=0)
                dwq1 += tl.sum(tl.where(m_sc, dq_t * qs_cur, 0.0), axis=0)
                dwq2 += tl.sum(tl.where(m_sc, dq_t * qs_next, 0.0), axis=0)
                dwk0 += tl.sum(tl.where(m_sc, dk_t * ks_prev, 0.0), axis=0)
                dwk1 += tl.sum(tl.where(m_sc, dk_t * ks_cur, 0.0), axis=0)
                dwk2 += tl.sum(tl.where(m_sc, dk_t * ks_next, 0.0), axis=0)

                if t > 0:
                    em = b_sc_base + (t64 - 1) * SC64 + sc
                    tl.store(dqs_ptr + em, adqs_prev + dq_t * wtq0[None, :], mask=m_sc)
                    tl.store(dks_ptr + em, adks_prev + dk_t * wtk0[None, :], mask=m_sc)
                adqs_prev = adqs_cur + dq_t * wtq1[None, :]
                adqs_cur = dq_t * wtq2[None, :]
                adks_prev = adks_cur + dk_t * wtk1[None, :]
                adks_cur = dk_t * wtk2[None, :]

                qs_prev, qs_cur = qs_cur, qs_next
                ks_prev, ks_cur = ks_cur, ks_next

            em = b_sc_base + (T64 - 1) * SC64 + sc
            tl.store(dqs_ptr + em, adqs_prev, mask=m_sc)
            tl.store(dks_ptr + em, adks_prev, mask=m_sc)
        else:
            qs_m2 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            qs_m1 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            ks_m2 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            ks_m1 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)

            for t in range(0, T):
                t64 = tl.full((), 1, tl.int64) * t
                cur = b_sc_base + t64 * SC64 + sc
                qs_cur = tl.load(qs_ptr + cur, mask=m_sc, other=0.0).to(tl.float32)
                ks_cur = tl.load(ks_ptr + cur, mask=m_sc, other=0.0).to(tl.float32)

                qv = qs_m2 * wtq0[None, :] + qs_m1 * wtq1[None, :] + qs_cur * wtq2[None, :]
                kv = ks_m2 * wtk0[None, :] + ks_m1 * wtk1[None, :] + ks_cur * wtk2[None, :]

                dz_sc = tl.trans(tl.load(dz_ptr + dz_b_base + t64 * S64, mask=m_cs, other=0.0).to(tl.float32))
                so = stat_b_base + t64 * S64
                iq = tl.load(inv_ql2_ptr + so, mask=sm, other=0.0)
                rs = tl.load(rstd_ptr + so, mask=sm, other=0.0)
                cr = tl.load(crms_ptr + so, mask=sm, other=0.0)
                dq_s = tl.load(dotq_ptr + so, mask=sm, other=0.0)

                sig = tl.sigmoid(kv)
                sk = kv * sig
                qh = qv * iq[:, None]
                uh = qh * sk * rs[:, None]
                dinw += tl.sum(tl.where(m_sc, dz_sc * uh, 0.0), axis=0)
                du = (dz_sc * inw[None, :] - uh * cr[:, None]) * rs[:, None]
                dq_t = (du * sk - qh * dq_s[:, None]) * iq[:, None]
                dk_t = du * qh * (sig * (1.0 + kv * (1.0 - sig)))

                dwq0 += tl.sum(tl.where(m_sc, dq_t * qs_m2, 0.0), axis=0)
                dwq1 += tl.sum(tl.where(m_sc, dq_t * qs_m1, 0.0), axis=0)
                dwq2 += tl.sum(tl.where(m_sc, dq_t * qs_cur, 0.0), axis=0)
                dwk0 += tl.sum(tl.where(m_sc, dk_t * ks_m2, 0.0), axis=0)
                dwk1 += tl.sum(tl.where(m_sc, dk_t * ks_m1, 0.0), axis=0)
                dwk2 += tl.sum(tl.where(m_sc, dk_t * ks_cur, 0.0), axis=0)

                if t >= 2:
                    em = b_sc_base + (t64 - 2) * SC64 + sc
                    tl.store(dqs_ptr + em, adqs_prev + dq_t * wtq0[None, :], mask=m_sc)
                    tl.store(dks_ptr + em, adks_prev + dk_t * wtk0[None, :], mask=m_sc)
                adqs_prev = adqs_cur + dq_t * wtq1[None, :]
                adqs_cur = dq_t * wtq2[None, :]
                adks_prev = adks_cur + dk_t * wtk1[None, :]
                adks_cur = dk_t * wtk2[None, :]

                qs_m2, qs_m1 = qs_m1, qs_cur
                ks_m2, ks_m1 = ks_m1, ks_cur

            if T >= 2:
                em2 = b_sc_base + (T64 - 2) * SC64 + sc
                tl.store(dqs_ptr + em2, adqs_prev, mask=m_sc)
                tl.store(dks_ptr + em2, adks_prev, mask=m_sc)
            em1 = b_sc_base + (T64 - 1) * SC64 + sc
            tl.store(dqs_ptr + em1, adqs_cur, mask=m_sc)
            tl.store(dks_ptr + em1, adks_cur, mask=m_sc)

        prog_id = pid_b * tl.full((), n_s, tl.int64) + pid_s
        tl.store(dinw_part_ptr + prog_id * C64 + c_offs, dinw, mask=cm)
        dwt_base = prog_id * (6 * C64)
        tl.store(dwt_part_ptr + dwt_base + 0 * C64 + c_offs, dwq0, mask=cm)
        tl.store(dwt_part_ptr + dwt_base + 1 * C64 + c_offs, dwq1, mask=cm)
        tl.store(dwt_part_ptr + dwt_base + 2 * C64 + c_offs, dwq2, mask=cm)
        tl.store(dwt_part_ptr + dwt_base + 3 * C64 + c_offs, dwk0, mask=cm)
        tl.store(dwt_part_ptr + dwt_base + 4 * C64 + c_offs, dwk1, mask=cm)
        tl.store(dwt_part_ptr + dwt_base + 5 * C64 + c_offs, dwk2, mask=cm)

    @triton.jit
    def _q3_dw1d_v_bwd_fused_kernel(
        vs_ptr, dv_ptr,                 # [B, T, S, C]
        wv_ptr,                         # [3, C]
        dvs_ptr,                        # [B, T, S, C]
        dwv_part_ptr,                   # [B * T, 3, C] FP32
        T, S, C,
        T_SHIFT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-launch zero-atomic fused dx + dw backward for 3-tap temporal depthwise conv on V."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        C64 = tl.full((), C, tl.int64)
        SC64 = S64 * C64
        b = pid_bt // T64
        t = pid_bt % T64

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C64
        wv0 = tl.load(wv_ptr + 0 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wv1 = tl.load(wv_ptr + 1 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wv2 = tl.load(wv_ptr + 2 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)

        dw0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

        in0 = t - T_SHIFT
        in1 = t + 1 - T_SHIFT
        in2 = t + 2 - T_SHIFT
        ok_in0 = (in0 >= 0) & (in0 < T64)
        ok_in1 = (in1 >= 0) & (in1 < T64)
        ok_in2 = (in2 >= 0) & (in2 < T64)
        rin0 = (b * T64 + tl.maximum(tl.minimum(in0, T64 - 1), 0)) * SC64
        rin1 = (b * T64 + tl.maximum(tl.minimum(in1, T64 - 1), 0)) * SC64
        rin2 = (b * T64 + tl.maximum(tl.minimum(in2, T64 - 1), 0)) * SC64

        r_cur = pid_bt * SC64
        ok_tp1 = (t + 1) < T64
        r_tp1 = (b * T64 + tl.minimum(t + 1, T64 - 1)) * SC64
        ok_tm1 = (t - 1) >= 0
        r_tm1 = (b * T64 + tl.maximum(t - 1, 0)) * SC64
        ok_tp2 = (t + 2) < T64
        r_tp2 = (b * T64 + tl.minimum(t + 2, T64 - 1)) * SC64

        for s0 in range(0, S, BLOCK_S):
            s_offs = tl.full((), 1, tl.int64) * s0 + tl.arange(0, BLOCK_S).to(tl.int64)
            m = (s_offs < S64)[:, None] & cm[None, :]
            sc = s_offs[:, None] * C64 + c_offs[None, :]
            dv_cur = tl.load(dv_ptr + r_cur + sc, mask=m, other=0.0).to(tl.float32)
            if ok_in0:
                dw0 += tl.sum(tl.where(m, tl.load(vs_ptr + rin0 + sc, mask=m, other=0.0).to(tl.float32) * dv_cur, 0.0), axis=0)
            if ok_in1:
                dw1 += tl.sum(tl.where(m, tl.load(vs_ptr + rin1 + sc, mask=m, other=0.0).to(tl.float32) * dv_cur, 0.0), axis=0)
            if ok_in2:
                dw2 += tl.sum(tl.where(m, tl.load(vs_ptr + rin2 + sc, mask=m, other=0.0).to(tl.float32) * dv_cur, 0.0), axis=0)
            if T_SHIFT == 1:
                acc = dv_cur * wv1[None, :]
                if ok_tp1:
                    acc += tl.load(dv_ptr + r_tp1 + sc, mask=m, other=0.0).to(tl.float32) * wv0[None, :]
                if ok_tm1:
                    acc += tl.load(dv_ptr + r_tm1 + sc, mask=m, other=0.0).to(tl.float32) * wv2[None, :]
            else:
                acc = dv_cur * wv2[None, :]
                if ok_tp1:
                    acc += tl.load(dv_ptr + r_tp1 + sc, mask=m, other=0.0).to(tl.float32) * wv1[None, :]
                if ok_tp2:
                    acc += tl.load(dv_ptr + r_tp2 + sc, mask=m, other=0.0).to(tl.float32) * wv0[None, :]
            tl.store(dvs_ptr + r_cur + sc, acc, mask=m)

        dw_base = pid_bt * (3 * C64)
        tl.store(dwv_part_ptr + dw_base + 0 * C64 + c_offs, dw0, mask=cm)
        tl.store(dwv_part_ptr + dw_base + 1 * C64 + c_offs, dw1, mask=cm)
        tl.store(dwv_part_ptr + dw_base + 2 * C64 + c_offs, dw2, mask=cm)

    # -------------------------------------------------------------------------
    # Seam 2 Kernels
    # -------------------------------------------------------------------------

    @triton.jit
    def _q3_conv1d_t_bhl_fwd_kernel(
        x_ptr,                          # [B, C, T, S]
        kt_ptr,                         # [Bk, C_k, KT]
        st_ptr,                         # [C]
        y_ptr,                          # [B, C, T, S]
        C, C_k, S,
        T: tl.constexpr, KT: tl.constexpr, CROP_T: tl.constexpr,
        T_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        BLOCK_S: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Zero-transpose 1D-T temporal conv in BHL via `[T_PAD, T_PAD] x [T_PAD, BLOCK_S]` `tl.dot`."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_bc = tl.program_id(1).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        S64 = tl.full((), S, tl.int64)
        b = pid_bc // C64
        c = pid_bc % C64
        ck = c // GROUP_SIZE
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

        ot = tl.arange(0, T_PAD)
        it = tl.arange(0, T_PAD)
        lag = CROP_T + ot[:, None] - it[None, :]
        valid = (ot[:, None] < T) & (it[None, :] < T) & (lag >= 0) & (lag < KT)
        k_base = (bk * Ck64 + ck) * KT
        M = tl.load(kt_ptr + k_base + lag.to(tl.int64), mask=valid, other=0.0).to(tl.float32)
        s_c = tl.load(st_ptr + c).to(tl.float32)
        diag = (ot[:, None] == it[None, :]) & (ot[:, None] < T)
        M = tl.where(diag, M + s_c, M)

        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        sm = (it[:, None] < T) & (s_offs[None, :] < S64)
        base = pid_bc * T * S64
        x_tile = tl.load(x_ptr + base + it[:, None].to(tl.int64) * S64 + s_offs[None, :], mask=sm, other=0.0).to(tl.float32)
        y_tile = tl.dot(M, x_tile, input_precision=PREC)
        tl.store(y_ptr + base + ot[:, None].to(tl.int64) * S64 + s_offs[None, :], y_tile, mask=sm)

    @triton.jit
    def _q3_conv1d_t_bhl_bwd_nosp_kernel(
        x_ptr, dy_ptr,                  # [B, C, T, S]
        kt_ptr,                         # [Bk, C_k, KT]
        st_ptr,                         # [C]
        dx_ptr,                         # [B, C, T, S]
        dM_out_ptr,                     # [B * C, T, T] FP32 (N_SPLITS=1 -> zero split sum!)
        C, C_k, S,
        T: tl.constexpr, KT: tl.constexpr, CROP_T: tl.constexpr,
        T_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        BLOCK_S: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Single-split (`num_warps=2`) `conv1d_t` bwd emitting `dx` + exact `dM [B*C, T, T]`."""
        pid_bc = tl.program_id(0).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        S64 = tl.full((), S, tl.int64)
        b = pid_bc // C64
        c = pid_bc % C64
        ck = c // GROUP_SIZE
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

        ot = tl.arange(0, T_PAD)
        it = tl.arange(0, T_PAD)
        lag = CROP_T + ot[:, None] - it[None, :]
        valid = (ot[:, None] < T) & (it[None, :] < T) & (lag >= 0) & (lag < KT)
        k_base = (bk * Ck64 + ck) * KT
        M = tl.load(kt_ptr + k_base + lag.to(tl.int64), mask=valid, other=0.0).to(tl.float32)
        s_c = tl.load(st_ptr + c).to(tl.float32)
        diag = (ot[:, None] == it[None, :]) & (ot[:, None] < T)
        M = tl.where(diag, M + s_c, M)
        M_T = tl.trans(M)

        base = pid_bc * T * S64
        dM_acc = tl.zeros((T_PAD, T_PAD), dtype=tl.float32)
        for s0 in range(0, S, BLOCK_S):
            s_offs = tl.full((), 1, tl.int64) * s0 + tl.arange(0, BLOCK_S).to(tl.int64)
            sm = (ot[:, None] < T) & (s_offs[None, :] < S64)
            off = base + ot[:, None].to(tl.int64) * S64 + s_offs[None, :]
            x_tile = tl.load(x_ptr + off, mask=sm, other=0.0).to(tl.float32)
            dy_tile = tl.load(dy_ptr + off, mask=sm, other=0.0).to(tl.float32)
            dx_tile = tl.dot(M_T, dy_tile, input_precision=PREC)
            tl.store(dx_ptr + off, dx_tile, mask=sm)
            dM_acc += tl.dot(dy_tile, tl.trans(x_tile), input_precision=PREC)

        dm_base = pid_bc * (T * T)
        dm_mask = (ot[:, None] < T) & (it[None, :] < T)
        tl.store(dM_out_ptr + dm_base + ot[:, None] * T + it[None, :], dM_acc, mask=dm_mask)

    @triton.jit
    def _q3_dM_to_dst_kernel(
        dM_ptr,                         # [B, C, T, T] FP32
        dst_ptr,                        # [C]
        B, C,
        T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-atomic exact trace reduction `dst[c] = sum_{b, t} dM[b, c, t, t]`."""
        pid_c = tl.program_id(0).to(tl.int64)
        C64 = tl.full((), C, tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C64
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        TT = T * T
        for b in range(0, B):
            bc_base = (b * C64 + c_offs) * TT
            for t in range(0, T):
                acc += tl.load(dM_ptr + bc_base + t * (T + 1), mask=cm, other=0.0)
        tl.store(dst_ptr + c_offs, acc, mask=cm)

    @triton.jit
    def _q3_dM_to_dkt_kernel(
        dM_ptr,                         # [B, C, T, T] FP32
        dkt_ptr,                        # [Bk, C_k, KT]
        B, C, C_k,
        T: tl.constexpr, KT: tl.constexpr, CROP_T: tl.constexpr,
        GROUP_SIZE: tl.constexpr, G_PAD: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
    ):
        """Zero-scratch zero-atomic diagonal projection `dM [B, C, T, T] -> dkt [Bk, C_k, KT]`."""
        lag = tl.program_id(0)
        ck = tl.program_id(1).to(tl.int64)
        bk = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        TT = T * T

        g_offs = tl.arange(0, G_PAD).to(tl.int64)
        gm = g_offs < GROUP_SIZE
        c_offs = ck * GROUP_SIZE + g_offs

        b_start = bk if FILM_BATCHED else tl.full((), 0, tl.int64)
        b_end = (bk + 1) if FILM_BATCHED else tl.full((), B, tl.int64)

        acc = tl.zeros((G_PAD,), dtype=tl.float32)
        for ot in range(0, T):
            it = CROP_T + ot - lag
            if (it >= 0) & (it < T):
                ot_it = ot * T + it
                for b in range(b_start, b_end):
                    acc += tl.load(dM_ptr + (b * C64 + c_offs) * TT + ot_it, mask=gm, other=0.0)
        val = tl.sum(acc, axis=0)
        tl.store(dkt_ptr + (bk * Ck64 + ck) * KT + lag, val)

    @triton.jit
    def _q3_outer_gate_1pass_fwd_kernel(
        h_tot_ptr,                      # [B, C, N]
        v_ptr,                          # [B, N, C]
        y_ptr,                          # [B, N, C] (unnorm)
        ms_part_ptr,                    # [B * N, n_c] FP32
        C, N, n_c,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass fused `sigmoid(v) * h_tot` + BHL->BLH + contiguous partial mean-square."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        N64 = tl.full((), N, tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        nm = n_offs < N64
        cm = c_offs < C64
        m_cn = cm[:, None] & nm[None, :]
        m_nc = nm[:, None] & cm[None, :]

        h = tl.trans(
            tl.load(h_tot_ptr + (pid_b * C64 + c_offs[:, None]) * N64 + n_offs[None, :], mask=m_cn, other=0.0).to(tl.float32)
        )
        vy_off = (pid_b * N64 + n_offs[:, None]) * C64 + c_offs[None, :]
        v = tl.load(v_ptr + vy_off, mask=m_nc, other=0.0).to(tl.float32)
        yp = tl.sigmoid(v) * h
        tl.store(y_ptr + vy_off, yp, mask=m_nc)
        tl.store(ms_part_ptr + (pid_b * N64 + n_offs) * n_c + pid_c, tl.sum(tl.where(m_nc, yp * yp, 0.0), axis=1), mask=nm)

    @triton.jit
    def _q3_rms_scale_blh_inplace_kernel(
        y_ptr,                          # [N_tot, C] in-place
        ms_part_ptr,                    # [N_tot, n_c] FP32 contiguous
        ow_ptr,                         # [C]
        rstd_ptr,                       # [N_tot] FP32
        N_tot, C, n_c,
        NC_PAD: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Contiguous partial-ms reduction + in-place RMSNorm scaling of `y_blh`."""
        pid_n = tl.program_id(0).to(tl.int64)
        N64 = tl.full((), N_tot, tl.int64)
        C64 = tl.full((), C, tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        nm = n_offs < N64

        k_offs = tl.arange(0, NC_PAD).to(tl.int64)
        m_nk = nm[:, None] & (k_offs < n_c)[None, :]
        ms = tl.sum(tl.load(ms_part_ptr + n_offs[:, None] * n_c + k_offs[None, :], mask=m_nk, other=0.0), axis=1)
        rstd = tl.math.rsqrt(ms / C + eps)
        tl.store(rstd_ptr + n_offs, rstd, mask=nm)

        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            cm = c_offs < C64
            m_nc = nm[:, None] & cm[None, :]
            off = n_offs[:, None] * C64 + c_offs[None, :]
            y = tl.load(y_ptr + off, mask=m_nc, other=0.0).to(tl.float32)
            ow = tl.load(ow_ptr + c_offs, mask=cm, other=0.0).to(tl.float32)
            tl.store(y_ptr + off, y * rstd[:, None] * ow[None, :], mask=m_nc)

    @triton.jit
    def _q3_crms_blh_kernel(
        y_ptr,                          # [N_tot, C] ALREADY saved by `self.wo`!
        dy_ptr,                         # [N_tot, C]
        crms_ptr,                       # [N_tot] FP32
        N_tot, C,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Exact `c_rms = mean(y_blh * dy_blh)` (zero division by `out_norm_w`!)."""
        pid_n = tl.program_id(0).to(tl.int64)
        N64 = tl.full((), N_tot, tl.int64)
        C64 = tl.full((), C, tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        nm = n_offs < N64
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            m_nc = nm[:, None] & (c_offs < C64)[None, :]
            off = n_offs[:, None] * C64 + c_offs[None, :]
            y = tl.load(y_ptr + off, mask=m_nc, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + off, mask=m_nc, other=0.0).to(tl.float32)
            acc += tl.sum(tl.where(m_nc, y * dy, 0.0), axis=1)
        tl.store(crms_ptr + n_offs, acc / C, mask=nm)

    @triton.jit
    def _q3_outer_gate_1pass_bwd_kernel(
        h_tot_ptr,                      # [B, C, N]
        v_ptr,                          # [B, N, C]
        ow_ptr,                         # [C]
        dy_ptr,                         # [B, N, C]
        rstd_ptr,                       # [B, N] FP32
        crms_ptr,                       # [B, N] FP32
        dh_tot_ptr,                     # [B, C, N]
        dv_ptr,                         # [B, N, C]
        dow_part_ptr,                   # [B * n_n, C] FP32
        C, N, n_n,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass `outer_gate` backward (reads `h_tot, v, dy` ONCE -> emits `dh_tot, dv, dow_part`)."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        N64 = tl.full((), N, tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        nm = n_offs < N64
        cm = c_offs < C64
        m_cn = cm[:, None] & nm[None, :]
        m_nc = nm[:, None] & cm[None, :]

        h_off = (pid_b * C64 + c_offs[:, None]) * N64 + n_offs[None, :]
        vy_off = (pid_b * N64 + n_offs[:, None]) * C64 + c_offs[None, :]
        bn_off = pid_b * N64 + n_offs

        h = tl.trans(tl.load(h_tot_ptr + h_off, mask=m_cn, other=0.0).to(tl.float32))
        v = tl.load(v_ptr + vy_off, mask=m_nc, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + vy_off, mask=m_nc, other=0.0).to(tl.float32)
        ow = tl.load(ow_ptr + c_offs, mask=cm, other=0.0).to(tl.float32)
        rs = tl.load(rstd_ptr + bn_off, mask=nm, other=0.0)
        cr = tl.load(crms_ptr + bn_off, mask=nm, other=0.0)

        sig_v = tl.sigmoid(v)
        y_hat = (sig_v * h) * rs[:, None]
        dow = tl.sum(tl.where(m_nc, dy * y_hat, 0.0), axis=0)
        dy_pre = (dy * ow[None, :] - y_hat * cr[:, None]) * rs[:, None]
        tl.store(dv_ptr + vy_off, dy_pre * h * sig_v * (1.0 - sig_v), mask=m_nc)
        tl.store(dh_tot_ptr + h_off, tl.trans(dy_pre * sig_v), mask=m_cn)
        prog_id = pid_b * tl.full((), n_n, tl.int64) + pid_n
        tl.store(dow_part_ptr + prog_id * C64 + c_offs, dow, mask=cm)


# =============================================================================
# 3. Kernel Launchers (CUDA Triton + CPU Fallback)
# =============================================================================

def _pre_fft_fwd_impl(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not (_HAS_TRITON and q_proj.is_cuda and q_proj.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        return _pre_fft_ref_fwd(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal)

    B, T, H, W, C = q_proj.shape
    S = H * W
    BT = B * T
    N_per_b = T * S
    out_dtype = q_proj.dtype
    t_shift = 2 if causal_temporal else 1

    qc = q_proj.contiguous()
    kc = k_proj.contiguous()
    vc = v_proj.contiguous()
    w2d_3_9_c = w_2d.contiguous().view(3, C, 9).transpose(1, 2).contiguous()
    wt_3_3_c = w_t.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
    inwc = in_norm_w.contiguous()

    # Transient (qs, ks, vs) — freed immediately before return (ZERO saved VRAM!)
    qs = torch.empty_like(qc)
    ks = torch.empty_like(kc)
    vs = torch.empty_like(vc)

    BH_2D = 24 if (H % 24 == 0 and H % 16 != 0) else 16
    BW_2D, BC_2D = 16, 64
    nw_2d = triton.cdiv(W, BW_2D)
    nh_2d = triton.cdiv(H, BH_2D)
    c_2d = _q3_dw2d_qkv_3stream_conv_kernel[(triton.cdiv(C, BC_2D) * nw_2d, nh_2d, 3 * BT)](
        qc, kc, vc, w2d_3_9_c, qs, ks, vs,
        BT, H, W, C, nw_2d, SIGN=1, BLOCK_H=BH_2D, BLOCK_W=BW_2D, BLOCK_C=BC_2D, num_warps=2,
    )
    _record_kernel("s1_dw2d_fwd", c_2d)

    z_bhl = torch.empty((B, C, T, H, W), device=qc.device, dtype=out_dtype)
    v_blh = torch.empty((B, T, H, W, C), device=qc.device, dtype=out_dtype)
    inv_ql2 = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)
    rstd = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)

    BS_QK, BC_QK = 32, 64
    n_c_qk = triton.cdiv(C, BC_QK)
    nc_pad = max(16, triton.next_power_of_2(n_c_qk))
    ql2_part = torch.empty((B, T, S, n_c_qk), device=qc.device, dtype=torch.float32)
    u2_part = torch.empty((B, T, S, n_c_qk), device=qc.device, dtype=torch.float32)

    c_qk = _q3_dw1d_qk_unnorm_fwd_kernel[(triton.cdiv(S, BS_QK), n_c_qk, BT)](
        qs.view(B, T, S, C), ks.view(B, T, S, C), wt_3_3_c,
        z_bhl.view(B, C, T, S), ql2_part, u2_part,
        T, S, C, n_c_qk, T_SHIFT=t_shift, BLOCK_S=BS_QK, BLOCK_C=BC_QK, num_warps=2,
    )
    _record_kernel("s1_dw1d_qk_fwd", c_qk)
    del qs, ks

    BS_V, BC_V = 32, 128 if C >= 128 else 64
    c_v = _q3_dw1d_v_fwd_kernel[(triton.cdiv(S, BS_V), triton.cdiv(C, BC_V), BT)](
        vs.view(B, T, S, C), wt_3_3_c[2], v_blh.view(B, T, S, C),
        T, S, C, T_SHIFT=t_shift, BLOCK_S=BS_V, BLOCK_C=BC_V, num_warps=2,
    )
    _record_kernel("s1_dw1d_v_fwd", c_v)
    del vs

    c_in = _q3_in_norm_bhl_inplace_kernel[(triton.cdiv(N_per_b, 32), B)](
        z_bhl.view(B, C, N_per_b), ql2_part.view(B, N_per_b, n_c_qk), u2_part.view(B, N_per_b, n_c_qk),
        inwc, inv_ql2.view(B, N_per_b), rstd.view(B, N_per_b),
        C, N_per_b, n_c_qk, NC_PAD=nc_pad, eps=float(eps), BLOCK_N=32, BLOCK_C=64, num_warps=2,
    )
    _record_kernel("s1_in_norm_bhl", c_in)
    return z_bhl, v_blh, inv_ql2, rstd


def _pre_fft_bwd_impl(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    z_bhl: torch.Tensor,
    inv_ql2: torch.Tensor,
    rstd: torch.Tensor,
    dz_bhl: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not (_HAS_TRITON and q_proj.is_cuda and q_proj.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        return _pre_fft_ref_bwd(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, dz_bhl, dv_blh, eps, causal_temporal)

    B, T, H, W, C = q_proj.shape
    S = H * W
    BT = B * T
    N_per_b = T * S
    t_shift = 2 if causal_temporal else 1

    qc = q_proj.contiguous()
    kc = k_proj.contiguous()
    vc = v_proj.contiguous()
    zc = z_bhl.contiguous()
    dzc = dz_bhl.contiguous()
    dvc = dv_blh.contiguous()
    w2d_3_9_c = w_2d.contiguous().view(3, C, 9).transpose(1, 2).contiguous()
    wt_3_3_c = w_t.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
    inwc = in_norm_w.contiguous()
    iqc = inv_ql2.contiguous()
    rsc = rstd.contiguous()

    # Step 1: exact c_rms & gated dot_q directly from already-saved z_bhl!
    crms = torch.empty((B, N_per_b), device=qc.device, dtype=torch.float32)
    dotq = torch.empty((B, N_per_b), device=qc.device, dtype=torch.float32)
    c_cr = _q3_crms_bhl_kernel[(triton.cdiv(N_per_b, 32), B)](
        zc.view(B, C, N_per_b), dzc.view(B, C, N_per_b),
        iqc.view(B, N_per_b), rsc.view(B, N_per_b),
        crms, dotq, C, N_per_b, eps=float(eps), BLOCK_N=32, BLOCK_C=64, num_warps=2,
    )
    _record_kernel("s1_crms_bhl", c_cr)

    # Step 2: transient recompute of (qs, ks, vs)
    qs = torch.empty_like(qc)
    ks = torch.empty_like(kc)
    vs = torch.empty_like(vc)
    BH_2D = 24 if (H % 24 == 0 and H % 16 != 0) else 16
    BW_2D, BC_2D = 16, 64
    nw_2d = triton.cdiv(W, BW_2D)
    nh_2d = triton.cdiv(H, BH_2D)
    _q3_dw2d_qkv_3stream_conv_kernel[(triton.cdiv(C, BC_2D) * nw_2d, nh_2d, 3 * BT)](
        qc, kc, vc, w2d_3_9_c, qs, ks, vs,
        BT, H, W, C, nw_2d, SIGN=1, BLOCK_H=BH_2D, BLOCK_W=BW_2D, BLOCK_C=BC_2D, num_warps=2,
    )

    # Step 3: 1-pass QK inner_gate + dw1d_t bwd -> (dqs, dks, dwt_qk, dinw) (ZERO dq_tmp/dk_tmp!)
    dqs = torch.empty_like(qc)
    dks = torch.empty_like(kc)
    dvs = torch.empty_like(vc)

    BS_QK_B, BC_QK_B = 16, 32
    n_s_b = triton.cdiv(S, BS_QK_B)
    n_c_b = triton.cdiv(C, BC_QK_B)
    dwt_qk_part = torch.empty((B * n_s_b, 2, 3, C), device=qc.device, dtype=torch.float32)
    dinw_part = torch.empty((B * n_s_b, C), device=qc.device, dtype=torch.float32)
    c_qkb = _q3_dw1d_qk_gate_1pass_bwd_kernel[(n_s_b, n_c_b, B)](
        qs.view(B, T, S, C), ks.view(B, T, S, C), wt_3_3_c, inwc,
        dzc.view(B, C, N_per_b), iqc.view(B, N_per_b), rsc.view(B, N_per_b), crms, dotq,
        dqs.view(B, T, S, C), dks.view(B, T, S, C), dwt_qk_part, dinw_part,
        T, S, C, n_s_b, T_SHIFT=t_shift, BLOCK_S=BS_QK_B, BLOCK_C=BC_QK_B, num_warps=2,
    )
    _record_kernel("s1_dw1d_qk_gate_bwd", c_qkb)
    del qs, ks, crms, dotq

    # Step 4: V dw1d_t fused bwd -> (dvs, dwt_v)
    BS_VB, BC_VB = 32, 64
    dwt_v_part = torch.empty((BT, 3, C), device=qc.device, dtype=torch.float32)
    c_vb = _q3_dw1d_v_bwd_fused_kernel[(triton.cdiv(C, BC_VB), BT)](
        vs.view(B, T, S, C), dvc.view(B, T, S, C), wt_3_3_c[2],
        dvs.view(B, T, S, C), dwt_v_part,
        T, S, C, T_SHIFT=t_shift, BLOCK_S=BS_VB, BLOCK_C=BC_VB, num_warps=2,
    )
    _record_kernel("s1_dw1d_v_bwd", c_vb)
    del vs

    # Step 5: 3-stream dw2d dx + dw_2d
    dq_proj = torch.empty_like(qc)
    dk_proj = torch.empty_like(kc)
    dv_proj = torch.empty_like(vc)
    c_2db = _q3_dw2d_qkv_3stream_conv_kernel[(triton.cdiv(C, BC_2D) * nw_2d, nh_2d, 3 * BT)](
        dqs, dks, dvs, w2d_3_9_c, dq_proj, dk_proj, dv_proj,
        BT, H, W, C, nw_2d, SIGN=-1, BLOCK_H=BH_2D, BLOCK_W=BW_2D, BLOCK_C=BC_2D, num_warps=2,
    )
    _record_kernel("s1_dw2d_bwd_dx", c_2db)

    BW_DW = 32 if W >= 16 else max(16, triton.next_power_of_2(max(W, 1)))
    BC_DW = 128 if C >= 128 else 64
    nw_dw = 4 if BC_DW >= 128 else 2
    dw2_part = torch.empty((3, BT, 9, C), device=qc.device, dtype=torch.float32)
    c_2dw = _q3_dw2d_qkv_dw_nobarrier_kernel[(triton.cdiv(C, BC_DW), 3, 3 * BT)](
        qc, kc, vc, dqs, dks, dvs, dw2_part,
        BT, H, W, C, BLOCK_W=BW_DW, BLOCK_C=BC_DW, num_warps=nw_dw,
    )
    _record_kernel("s1_dw2d_bwd_dw", c_2dw)
    del dqs, dks, dvs

    dw_2d = dw2_part.sum(dim=1).transpose(1, 2).contiguous().view_as(w_2d).to(dtype=w_2d.dtype)
    dw_t_3_3_c = torch.cat((dwt_qk_part.sum(dim=0), dwt_v_part.sum(dim=0, keepdim=True)), dim=0)
    dw_t = dw_t_3_3_c.transpose(1, 2).contiguous().view_as(w_t).to(dtype=w_t.dtype)
    d_inw = dinw_part.sum(dim=0).to(dtype=in_norm_w.dtype)
    return dq_proj, dk_proj, dv_proj, dw_2d, dw_t, d_inw


def _post_fft_fwd_impl(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, C, T, H, W = h_hw.shape
    if not (
        _HAS_TRITON
        and h_hw.is_cuda
        and T <= 32
        and h_hw.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _post_fft_ref_fwd(h_hw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal)

    S = H * W
    N_per_b = T * S
    N_tot = B * N_per_b
    out_dtype = h_hw.dtype
    C_k = kern_t.shape[1]
    G = C // C_k
    KT = kern_t.shape[2]
    crop_t = 0 if causal_temporal else (T - 1)
    T_PAD = 16 if T <= 16 else 32
    film_batched = kern_t.shape[0] > 1
    prec = _dot_prec_for_dtype(out_dtype)

    hc = h_hw.contiguous()
    ktc = kern_t.contiguous()
    stc = shortcut_t.contiguous()
    vc = v_blh.contiguous()
    owc = out_norm_w.contiguous()

    # Transient h_tot — freed immediately before return (ZERO saved h_tot VRAM!)
    h_tot = torch.empty((B, C, T, S), device=hc.device, dtype=out_dtype)
    BS_CT = 128 if S >= 128 else max(16, triton.next_power_of_2(max(S, 1)))
    c_c1d = _q3_conv1d_t_bhl_fwd_kernel[(triton.cdiv(S, BS_CT), B * C)](
        hc.view(B, C, T, S), ktc, stc, h_tot,
        C, C_k, S, T=T, KT=KT, CROP_T=crop_t, T_PAD=T_PAD,
        GROUP_SIZE=G, FILM_BATCHED=film_batched, BLOCK_S=BS_CT, PREC=prec, num_warps=2,
    )
    _record_kernel("s2_conv1d_t_fwd", c_c1d)

    y_blh = torch.empty((B, T, H, W, C), device=hc.device, dtype=out_dtype)
    rstd_out = torch.empty((B, T, S), device=hc.device, dtype=torch.float32)

    BN_O, BC_O = 32, 64
    n_n = triton.cdiv(N_per_b, BN_O)
    n_c = triton.cdiv(C, BC_O)
    nc_pad = max(16, triton.next_power_of_2(n_c))
    ms_part = torch.empty((N_tot, n_c), device=hc.device, dtype=torch.float32)

    c_og = _q3_outer_gate_1pass_fwd_kernel[(n_n, n_c, B)](
        h_tot.view(B, C, N_per_b), vc.view(B, N_per_b, C),
        y_blh.view(B, N_per_b, C), ms_part,
        C, N_per_b, n_c, BLOCK_N=BN_O, BLOCK_C=BC_O, num_warps=2,
    )
    _record_kernel("s2_outer_gate_fwd", c_og)
    del h_tot

    BC_SC = 128 if C >= 128 else 64
    c_sc = _q3_rms_scale_blh_inplace_kernel[(triton.cdiv(N_tot, 16),)](
        y_blh.view(N_tot, C), ms_part, owc, rstd_out.view(N_tot),
        N_tot, C, n_c, NC_PAD=nc_pad, eps=float(eps), BLOCK_N=16, BLOCK_C=BC_SC, num_warps=2,
    )
    _record_kernel("s2_rms_scale_blh", c_sc)
    return y_blh, rstd_out


def _post_fft_bwd_impl(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    y_blh: torch.Tensor,
    rstd_out: torch.Tensor,
    dy_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, C, T, H, W = h_hw.shape
    if not (
        _HAS_TRITON
        and h_hw.is_cuda
        and T <= 32
        and h_hw.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _post_fft_ref_bwd(h_hw, kern_t, shortcut_t, v_blh, out_norm_w, dy_blh, eps, causal_temporal)

    S = H * W
    N_per_b = T * S
    N_tot = B * N_per_b
    out_dtype = h_hw.dtype
    C_k = kern_t.shape[1]
    G = C // C_k
    KT = kern_t.shape[2]
    crop_t = 0 if causal_temporal else (T - 1)
    T_PAD = 16 if T <= 16 else 32
    Bk = kern_t.shape[0]
    film_batched = Bk > 1
    prec = _dot_prec_for_dtype(out_dtype)

    hc = h_hw.contiguous()
    ktc = kern_t.contiguous()
    stc = shortcut_t.contiguous()
    vc = v_blh.contiguous()
    owc = out_norm_w.contiguous()
    yc = y_blh.contiguous()
    rsc = rstd_out.contiguous()
    dyc = dy_blh.contiguous()

    # Step 1: exact c_rms directly from already-saved y_blh!
    crms = torch.empty((N_tot,), device=hc.device, dtype=torch.float32)
    BC_CR = 128 if C >= 128 else 64
    c_cr = _q3_crms_blh_kernel[(triton.cdiv(N_tot, 16),)](
        yc.view(N_tot, C), dyc.view(N_tot, C), crms,
        N_tot, C, BLOCK_N=16, BLOCK_C=BC_CR, num_warps=2,
    )
    _record_kernel("s2_crms_blh", c_cr)

    # Step 2: recompute transient h_tot via Tensor Core conv1d_t_fwd
    h_tot = torch.empty((B, C, T, S), device=hc.device, dtype=out_dtype)
    BS_CT = 128 if S >= 128 else max(16, triton.next_power_of_2(max(S, 1)))
    _q3_conv1d_t_bhl_fwd_kernel[(triton.cdiv(S, BS_CT), B * C)](
        hc.view(B, C, T, S), ktc, stc, h_tot,
        C, C_k, S, T=T, KT=KT, CROP_T=crop_t, T_PAD=T_PAD,
        GROUP_SIZE=G, FILM_BATCHED=film_batched, BLOCK_S=BS_CT, PREC=prec, num_warps=2,
    )

    # Step 3: 1-pass outer_gate bwd -> (dh_tot, dv_blh, dow_part)
    dh_tot = torch.empty((B, C, T, S), device=hc.device, dtype=out_dtype)
    dv_blh = torch.empty_like(vc)
    BN_O, BC_O = 32, 64
    n_n = triton.cdiv(N_per_b, BN_O)
    n_c = triton.cdiv(C, BC_O)
    dow_part = torch.empty((B * n_n, C), device=hc.device, dtype=torch.float32)
    c_ogb = _q3_outer_gate_1pass_bwd_kernel[(n_n, n_c, B)](
        h_tot.view(B, C, N_per_b), vc.view(B, N_per_b, C), owc,
        dyc.view(B, N_per_b, C), rsc.view(B, N_per_b), crms.view(B, N_per_b),
        dh_tot.view(B, C, N_per_b), dv_blh.view(B, N_per_b, C), dow_part,
        C, N_per_b, n_n, BLOCK_N=BN_O, BLOCK_C=BC_O, num_warps=4,
    )
    _record_kernel("s2_outer_gate_bwd", c_ogb)
    del h_tot, crms

    # Step 4: single-split (num_warps=2) conv1d_t bwd -> (dh_hw, dM)
    dh_hw = torch.empty_like(hc)
    dM = torch.empty((B * C, T, T), device=hc.device, dtype=torch.float32)
    c_c1db = _q3_conv1d_t_bhl_bwd_nosp_kernel[(B * C,)](
        hc.view(B, C, T, S), dh_tot, ktc, stc, dh_hw.view(B, C, T, S), dM,
        C, C_k, S, T=T, KT=KT, CROP_T=crop_t, T_PAD=T_PAD,
        GROUP_SIZE=G, FILM_BATCHED=film_batched, BLOCK_S=BS_CT, PREC=prec, num_warps=2,
    )
    _record_kernel("s2_conv1d_t_bwd", c_c1db)
    del dh_tot

    # Step 5: zero-scratch zero-atomic dM -> (dkt, dst) projection
    dst = torch.empty_like(stc)
    c_dst = _q3_dM_to_dst_kernel[(triton.cdiv(C, 64),)](
        dM, dst, B, C, T=T, BLOCK_C=64, num_warps=2,
    )
    _record_kernel("s2_dM_to_dst", c_dst)

    dkt = torch.empty_like(ktc)
    g_pad = max(1, triton.next_power_of_2(G))
    # Ensure G_PAD >= 16 only if needed? Triton supports power-of-2 >= 1; clamp >= 16 for safe layout!
    g_pad = max(16, g_pad)
    c_dkt = _q3_dM_to_dkt_kernel[(KT, C_k, Bk)](
        dM, dkt, B, C, C_k, T=T, KT=KT, CROP_T=crop_t,
        GROUP_SIZE=G, G_PAD=g_pad, FILM_BATCHED=film_batched, num_warps=2,
    )
    _record_kernel("s2_dM_to_dkt", c_dkt)
    del dM

    dow = dow_part.sum(dim=0).to(dtype=out_norm_w.dtype)
    return dh_hw, dkt, dst, dv_blh, dow


# =============================================================================
# 4. Custom Ops (`gb300_hyena_q3::*`), `register_fake`, `register_autograd`,
#    Explicit `AutocastCUDA` (FP32 / FP16 / BF16), and Eager Autograd Wrappers
# =============================================================================

@torch.library.custom_op("gb300_hyena_q3::pre_fft_fwd", mutates_args=())
def _hyena_q3_pre_fft_fwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _pre_fft_fwd_impl(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal)


@_hyena_q3_pre_fft_fwd_op.register_fake
def _hyena_q3_pre_fft_fwd_fake(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, W, C = q_proj.shape
    return (
        torch.empty((B, C, T, H, W), device=q_proj.device, dtype=q_proj.dtype),
        torch.empty((B, T, H, W, C), device=q_proj.device, dtype=q_proj.dtype),
        torch.empty((B, T, H * W), device=q_proj.device, dtype=torch.float32),
        torch.empty((B, T, H * W), device=q_proj.device, dtype=torch.float32),
    )


@torch.library.custom_op("gb300_hyena_q3::pre_fft_bwd", mutates_args=())
def _hyena_q3_pre_fft_bwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    z_bhl: torch.Tensor,
    inv_ql2: torch.Tensor,
    rstd: torch.Tensor,
    dz_bhl: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _pre_fft_bwd_impl(
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd, dz_bhl, dv_blh, eps, causal_temporal
    )


@_hyena_q3_pre_fft_bwd_op.register_fake
def _hyena_q3_pre_fft_bwd_fake(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    z_bhl: torch.Tensor,
    inv_ql2: torch.Tensor,
    rstd: torch.Tensor,
    dz_bhl: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty(q_proj.shape, device=q_proj.device, dtype=q_proj.dtype),
        torch.empty(k_proj.shape, device=k_proj.device, dtype=k_proj.dtype),
        torch.empty(v_proj.shape, device=v_proj.device, dtype=v_proj.dtype),
        torch.empty(w_2d.shape, device=w_2d.device, dtype=w_2d.dtype),
        torch.empty(w_t.shape, device=w_t.device, dtype=w_t.dtype),
        torch.empty(in_norm_w.shape, device=in_norm_w.device, dtype=in_norm_w.dtype),
    )


def _pre_fft_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal = inputs
    z_bhl, _v_blh, inv_ql2, rstd = output
    ctx.save_for_backward(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd)
    ctx.meta = (float(eps), bool(causal_temporal))


def _pre_fft_bwd_dispatch(
    ctx: Any,
    dz_bhl: torch.Tensor | None,
    dv_blh: torch.Tensor | None,
    _dinv: torch.Tensor | None,
    _drstd: torch.Tensor | None,
):
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd = ctx.saved_tensors
    eps, causal_temporal = ctx.meta
    dz_arg = dz_bhl if dz_bhl is not None else torch.zeros_like(z_bhl)
    dv_arg = dv_blh if dv_blh is not None else torch.zeros(v_proj.shape, device=v_proj.device, dtype=v_proj.dtype)
    dq, dk, dv, dw2, dwt, dinw = _hyena_q3_pre_fft_bwd_op(
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd, dz_arg, dv_arg, eps, causal_temporal
    )
    return dq, dk, dv, dw2, dwt, dinw, None, None


_hyena_q3_pre_fft_fwd_op.register_autograd(_pre_fft_bwd_dispatch, setup_context=_pre_fft_setup_ctx)


@torch.library.custom_op("gb300_hyena_q3::post_fft_fwd", mutates_args=())
def _hyena_q3_post_fft_fwd_op(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _post_fft_fwd_impl(h_hw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal)


@_hyena_q3_post_fft_fwd_op.register_fake
def _hyena_q3_post_fft_fwd_fake(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, C, T, H, W = h_hw.shape
    return (
        torch.empty((B, T, H, W, C), device=h_hw.device, dtype=h_hw.dtype),
        torch.empty((B, T, H * W), device=h_hw.device, dtype=torch.float32),
    )


@torch.library.custom_op("gb300_hyena_q3::post_fft_bwd", mutates_args=())
def _hyena_q3_post_fft_bwd_op(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    y_blh: torch.Tensor,
    rstd_out: torch.Tensor,
    dy_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _post_fft_bwd_impl(
        h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_blh, eps, causal_temporal
    )


@_hyena_q3_post_fft_bwd_op.register_fake
def _hyena_q3_post_fft_bwd_fake(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    y_blh: torch.Tensor,
    rstd_out: torch.Tensor,
    dy_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty(h_hw.shape, device=h_hw.device, dtype=h_hw.dtype),
        torch.empty(kern_t.shape, device=kern_t.device, dtype=kern_t.dtype),
        torch.empty(shortcut_t.shape, device=shortcut_t.device, dtype=shortcut_t.dtype),
        torch.empty(v_blh.shape, device=v_blh.device, dtype=v_blh.dtype),
        torch.empty(out_norm_w.shape, device=out_norm_w.device, dtype=out_norm_w.dtype),
    )


def _post_fft_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    h_hw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal = inputs
    y_blh, rstd_out = output
    ctx.save_for_backward(h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out)
    ctx.meta = (float(eps), bool(causal_temporal))


def _post_fft_bwd_dispatch(
    ctx: Any,
    dy_blh: torch.Tensor | None,
    _drstd: torch.Tensor | None,
):
    h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out = ctx.saved_tensors
    eps, causal_temporal = ctx.meta
    dy_arg = dy_blh if dy_blh is not None else torch.zeros_like(y_blh)
    dh, dkt, dst, dv, dow = _hyena_q3_post_fft_bwd_op(
        h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_arg, eps, causal_temporal
    )
    return dh, dkt, dst, dv, dow, None, None


_hyena_q3_post_fft_fwd_op.register_autograd(_post_fft_bwd_dispatch, setup_context=_post_fft_setup_ctx)


# Explicit AutocastCUDA registrations (honors FP32, FP16, and BF16 under CUDA autocast!)
_Q3_AUTOCAST_LIB = torch.library.Library("gb300_hyena_q3", "IMPL")


def _cast_cuda_ac(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dtype=dt) if (t.is_cuda and t.is_floating_point() and t.dtype != dt) else t


def _pre_fft_fwd_autocast(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_pre_fft_fwd_op(
            _cast_cuda_ac(q_proj, dt),
            _cast_cuda_ac(k_proj, dt),
            _cast_cuda_ac(v_proj, dt),
            w_2d,
            w_t,
            in_norm_w,
            eps,
            causal_temporal,
        )


def _post_fft_fwd_autocast(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_post_fft_fwd_op(
            _cast_cuda_ac(h_hw, dt),
            _cast_cuda_ac(kern_t, dt),
            shortcut_t,
            _cast_cuda_ac(v_blh, dt),
            out_norm_w,
            eps,
            causal_temporal,
        )


def _pre_fft_bwd_autocast(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    z_bhl: torch.Tensor,
    inv_ql2: torch.Tensor,
    rstd: torch.Tensor,
    dz_bhl: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_pre_fft_bwd_op(
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w,
            z_bhl, inv_ql2, rstd, dz_bhl, dv_blh, eps, causal_temporal,
        )


def _post_fft_bwd_autocast(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    y_blh: torch.Tensor,
    rstd_out: torch.Tensor,
    dy_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_post_fft_bwd_op(
            h_hw, kern_t, shortcut_t, v_blh, out_norm_w,
            y_blh, rstd_out, dy_blh, eps, causal_temporal,
        )


_Q3_AUTOCAST_LIB.impl("pre_fft_fwd", _pre_fft_fwd_autocast, "AutocastCUDA")
_Q3_AUTOCAST_LIB.impl("pre_fft_bwd", _pre_fft_bwd_autocast, "AutocastCUDA")
_Q3_AUTOCAST_LIB.impl("post_fft_fwd", _post_fft_fwd_autocast, "AutocastCUDA")
_Q3_AUTOCAST_LIB.impl("post_fft_bwd", _post_fft_bwd_autocast, "AutocastCUDA")


class _HyenaQ3PreFFTFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q_proj: torch.Tensor,
        k_proj: torch.Tensor,
        v_proj: torch.Tensor,
        w_2d: torch.Tensor,
        w_t: torch.Tensor,
        in_norm_w: torch.Tensor,
        eps: float,
        causal_temporal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_bhl, v_blh, inv_ql2, rstd = _pre_fft_fwd_impl(
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal
        )
        ctx.save_for_backward(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd)
        ctx.meta = (float(eps), bool(causal_temporal))
        return z_bhl, v_blh

    @staticmethod
    def backward(ctx: Any, dz_bhl: torch.Tensor | None, dv_blh: torch.Tensor | None):
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd = ctx.saved_tensors
        eps, causal_temporal = ctx.meta
        dz_arg = dz_bhl if dz_bhl is not None else torch.zeros_like(z_bhl)
        dv_arg = dv_blh if dv_blh is not None else torch.zeros(v_proj.shape, device=v_proj.device, dtype=v_proj.dtype)
        dq, dk, dv, dw2, dwt, dinw = _pre_fft_bwd_impl(
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd, dz_arg, dv_arg, eps, causal_temporal
        )
        return dq, dk, dv, dw2, dwt, dinw, None, None


class _HyenaQ3PostFFTFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        h_hw: torch.Tensor,
        kern_t: torch.Tensor,
        shortcut_t: torch.Tensor,
        v_blh: torch.Tensor,
        out_norm_w: torch.Tensor,
        eps: float,
        causal_temporal: bool,
    ) -> torch.Tensor:
        y_blh, rstd_out = _post_fft_fwd_impl(
            h_hw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal
        )
        ctx.save_for_backward(h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out)
        ctx.meta = (float(eps), bool(causal_temporal))
        return y_blh

    @staticmethod
    def backward(ctx: Any, dy_blh: torch.Tensor | None):
        h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out = ctx.saved_tensors
        eps, causal_temporal = ctx.meta
        dy_arg = dy_blh if dy_blh is not None else torch.zeros_like(y_blh)
        dh, dkt, dst, dv, dow = _post_fft_bwd_impl(
            h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_arg, eps, causal_temporal
        )
        return dh, dkt, dst, dv, dow, None, None


def hyena_q3_pre_fft(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Seam 1: `dwconv2d_3x3 + dwconv1d_t_3 + inner_gate` with zero saved `(qs, ks, vs)`."""
    if q_proj.is_cuda and torch.is_autocast_enabled("cuda"):
        dt = torch.get_autocast_dtype("cuda")
        q_in = _cast_cuda_ac(q_proj, dt)
        k_in = _cast_cuda_ac(k_proj, dt)
        v_in = _cast_cuda_ac(v_proj, dt)
    else:
        q_in, k_in, v_in = q_proj, k_proj, v_proj
    if torch.compiler.is_compiling():
        z_bhl, v_blh, _, _ = _hyena_q3_pre_fft_fwd_op(
            q_in, k_in, v_in, w_2d, w_t, in_norm_w, float(eps), bool(causal_temporal)
        )
        return z_bhl, v_blh
    return _HyenaQ3PreFFTFn.apply(
        q_in, k_in, v_in, w_2d, w_t, in_norm_w, float(eps), bool(causal_temporal)
    )


def hyena_q3_post_fft(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> torch.Tensor:
    """Fused Seam 2: `conv1d_t + outer_gate_norm` with zero saved `h_tot` activation."""
    if h_hw.is_cuda and torch.is_autocast_enabled("cuda"):
        dt = torch.get_autocast_dtype("cuda")
        h_in = _cast_cuda_ac(h_hw, dt)
        kt_in = _cast_cuda_ac(kern_t, dt)
        v_in = _cast_cuda_ac(v_blh, dt)
    else:
        h_in, kt_in, v_in = h_hw, kern_t, v_blh
    if torch.compiler.is_compiling():
        y_blh, _ = _hyena_q3_post_fft_fwd_op(
            h_in, kt_in, shortcut_t, v_in, out_norm_w, float(eps), bool(causal_temporal)
        )
        return y_blh
    return _HyenaQ3PostFFTFn.apply(
        h_in, kt_in, shortcut_t, v_in, out_norm_w, float(eps), bool(causal_temporal)
    )


# =============================================================================
# 5. Drop-In Composable `HyenaND3D` Patcher (`patch_hyena_q3_wave7`)
# =============================================================================

@dataclass(frozen=True)
class HyenaQ3Wave7PatchReport:
    patched_modules: int
    skipped_already_patched: int
    total_hyena_modules: int
    seam1_eligible: int
    seam2_eligible: int


def _hyena_q3_forward_from_qkv(
    self: HyenaND3D,
    x_5d: torch.Tensor | None,
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    *,
    is_flat: bool = False,
    conditioning: torch.Tensor | None = None,
    prompt_mask: torch.Tensor | None = None,
    z_fg: torch.Tensor | None = None,
    wo_fn: Any = None,
) -> torch.Tensor:
    """Gen 8 `Q3` post-QKV pipeline on top of `060f16e`'s built-in Wave-3 `FFTConv2D`."""
    from gb300_speedup_lab.loss_corr.corr_hyena_fast import (
        hyena_delegate_upstream_post_qkv,
        hyena_post_qkv_needs_upstream,
    )

    # `wo_fn` (NVFP4/MXFP8 fused out-proj from VOSHybridBlock) and `film_mode="external"` are not mirrored here.
    # (`is_flat` IS handled below via the final `.view`, so it does not force delegation.)
    if hyena_post_qkv_needs_upstream(self, is_flat=False, wo_fn=wo_fn):
        return hyena_delegate_upstream_post_qkv(
            self, x_5d, q_proj, k_proj, v_proj, is_flat=is_flat,
            conditioning=conditioning, prompt_mask=prompt_mask, z_fg=z_fg, wo_fn=wo_fn,
        )
    B, T, H, W, C = q_proj.shape
    use_triton = self._use_triton(q_proj)
    if self.film_mode == "none":
        cond = None
    elif self.film_mode == "external":
        cond = conditioning
    else:
        if x_5d is None:
            raise ValueError(f"x_5d is required for HyenaND3D._forward_from_qkv when film_mode={self.film_mode!r}")
        cond = self._resolve_conditioning(x_5d, conditioning, prompt_mask, z_fg)

    # 1 & 2. Short convolutions + inner gate (Seam 1 when separable 3x3 + 3-tap!)
    if use_triton:
        if self.short_conv_mode == "3d":
            assert self.short_conv is not None
            q, k, v = _hyena_dwconv3d_qkv_fwd_op(
                q_proj, k_proj, v_proj, self.short_conv.weight, self.causal_temporal
            )
            z, _, _ = _hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)
        elif self.short_conv_mode == "spatial_2d":
            assert self.short_conv is not None
            q, k, v = _hyena_dwconv2d_qkv_fwd_op(q_proj, k_proj, v_proj, self.short_conv.weight)
            z, _, _ = _hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)
        elif self.short_conv_mode == "separable":
            assert self.short_conv is not None and self.short_conv_t is not None
            if self.short_conv.weight.shape[-2:] == (3, 3) and self.short_conv_t.weight.shape[2] == 3:
                z, v = hyena_q3_pre_fft(
                    q_proj,
                    k_proj,
                    v_proj,
                    self.short_conv.weight,
                    self.short_conv_t.weight,
                    self.in_norm_w,
                    self.rms_norm_eps,
                    self.causal_temporal,
                )
            else:
                qs, ks, vs = _hyena_dwconv2d_qkv_fwd_op(q_proj, k_proj, v_proj, self.short_conv.weight)
                q, k, v = _hyena_dwconv1d_t_qkv_fwd_op(
                    qs, ks, vs, self.short_conv_t.weight, self.causal_temporal
                )
                z, _, _ = _hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)
        else:
            q, k, v = q_proj, k_proj, v_proj
            z, _, _ = _hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)
    else:
        if self.short_conv_mode == "none":
            q = q_proj.movedim(-1, 1).contiguous()
            k = k_proj.movedim(-1, 1).contiguous()
            v = v_proj.movedim(-1, 1).contiguous()
            qkv_dtype = q.dtype
        else:
            assert self.short_conv is not None
            qkv = torch.cat((q_proj, k_proj, v_proj), dim=-1).movedim(-1, 1).contiguous()
            if self.short_conv_mode == "3d":
                if self.causal_temporal:
                    qkv = F.pad(qkv, (0, 0, 0, 0, 2, 0))
                qkv = self.short_conv(qkv)
            elif self.short_conv_mode == "spatial_2d":
                qkv = self.short_conv(qkv)
            else:
                assert self.short_conv_t is not None
                qkv = self.short_conv(qkv)
                if self.causal_temporal:
                    qkv = F.pad(qkv, (0, 0, 0, 0, 2, 0))
                qkv = self.short_conv_t(qkv)
            q, k, v = qkv.chunk(3, dim=1)
            qkv_dtype = qkv.dtype
        q_hat = F.normalize(q.float(), p=2.0, dim=1, eps=1e-12)
        z = self._rmsnorm_cf_pytorch(q_hat * F.silu(k.float()), self.in_norm_w, self.rms_norm_eps).to(qkv_dtype)

    use_eval_cache = (
        (not self.training)
        and (not torch.is_grad_enabled())
        and self._eval_filter_cache_enabled
        and (cond is None)
        and (not torch.compiler.is_compiling())
    )

    # 3, 4 & 5. Factorized 2D-HW FFT-Conv (060f16e native Wave-3!) + Seam 2 (conv1d_t + outer_gate)
    if self.spatial_temporal_mode != "3d":
        assert self.temporal_kernel is not None
        k_spec: tuple[Any, ...] | None = None
        if use_eval_cache:
            # Delegate eval-cache population/hit cleanly via upstream helpers!
            from second_opt.vos.hyena_nd import (
                _can_use_nyq64,
                _dot_prec_for_dtype as _up_dot_prec,
                _get_spatial_2d_dft_tables,
                _next_pow2_min16,
                _rfft2_64_s32_kernel,
                _run_triton_rfft2,
            )

            cache_key = ("2d1d", T, H, W, self.causal_temporal, use_triton, z.device.type, z.device.index, z.dtype)
            cached = self._eval_filter_cache.get(cache_key)
            if cached is not None:
                kern_hw, kern_t, k_spec = cached
            else:
                with torch.inference_mode(False), torch.no_grad():
                    kern_blh, coords = self.kernel_gen((1, H, W), conditioning=None, use_triton=use_triton)
                    kern_hw = self.mask.apply_and_to_bhl(kern_blh, coords, use_triton=use_triton).squeeze(2).contiguous()
                    kern_t = self.temporal_kernel(
                        T, conditioning=None, causal=self.causal_temporal, out_dtype=z.dtype
                    ).contiguous()
                    if use_triton:
                        KH, KW = kern_hw.shape[-2], kern_hw.shape[-1]
                        prec = _up_dot_prec(z.dtype)
                        if _can_use_nyq64(H, W, KH, KW, H - 1, W - 1):
                            C_k = self.kernel_channels
                            tabk = _get_spatial_2d_dft_tables(KH, KW, 64, 64, 0, 0, KH, KW, z.device)
                            Kr = torch.empty((C_k, 64, 32), device=z.device, dtype=torch.float32)
                            Ki = torch.empty((C_k, 64, 32), device=z.device, dtype=torch.float32)
                            Knr = torch.empty((C_k, 64), device=z.device, dtype=torch.float32)
                            Kni = torch.empty((C_k, 64), device=z.device, dtype=torch.float32)
                            _rfft2_64_s32_kernel[(C_k,)](
                                kern_hw.view(C_k, KH, KW),
                                tabk["Wr_re32"], tabk["Wr_im32"], tabk["w_sign"],
                                tabk["Wh_re"], tabk["Wh_im"],
                                Kr, Ki, Knr, Kni,
                                H_in=KH, W_in=KW,
                                H_in_pad=_next_pow2_min16(KH), W_in_pad=_next_pow2_min16(KW),
                                PREC=prec, num_warps=4,
                            )
                            k_spec = ("nyq64", Kr, Ki, Knr, Kni)
                        elif (2 * H) <= 32 and (2 * W) <= 32:
                            FH, FW = 2 * H, 2 * W
                            FW_half = FW // 2 + 1
                            C_k = self.kernel_channels
                            Kr, Ki = _run_triton_rfft2(kern_hw, FH, FW, prec, spec_dtype=torch.float32)
                            k_spec = ("small", Kr.view(C_k, FH, FW_half), Ki.view(C_k, FH, FW_half))
                if len(self._eval_filter_cache) >= 8:
                    self._eval_filter_cache.pop(next(iter(self._eval_filter_cache)))
                self._eval_filter_cache[cache_key] = (kern_hw, kern_t, k_spec)
        else:
            kern_blh, coords = self.kernel_gen((1, H, W), conditioning=cond, use_triton=use_triton)
            kern_hw = self.mask.apply_and_to_bhl(kern_blh, coords, use_triton=use_triton).squeeze(2)
            kern_t = self.temporal_kernel(
                T, conditioning=cond, causal=self.causal_temporal, out_dtype=z.dtype
            )

        # 4a. Spatial 2D-HW FFT-Conv + spatial shortcut (060f16e native Wave-3!)
        if use_triton:
            if k_spec is not None:
                h_hw = self._run_fftconv2d_eval_cached(z, k_spec, H - 1, W - 1)
            else:
                h_hw = _hyena_fftconv2d_v1_fwd_op(
                    z,
                    kern_hw,
                    self.shortcut,
                    H - 1,
                    W - 1,
                    self.save_fft_cache and torch.is_grad_enabled(),
                )
        else:
            k_exp = (
                kern_hw
                if self.kernel_group_size == 1
                else kern_hw.repeat_interleave(self.kernel_group_size, dim=1)
            )
            fft_hw = (2 * H, 2 * W)
            fx = torch.fft.rfft2(z.float(), s=fft_hw, dim=(3, 4))
            fk = torch.fft.rfft2(k_exp.float(), s=fft_hw, dim=(2, 3)).unsqueeze(2)
            h_full = torch.fft.irfft2(fx * fk, s=fft_hw, dim=(3, 4))
            h_hw = (
                h_full[:, :, :, H - 1 : 2 * H - 1, W - 1 : 2 * W - 1]
                + self.shortcut.float().view(1, C, 1, 1, 1) * z.float()
            ).to(z.dtype)

        # 4b & 5. Seam 2 fused conv1d_t + outer_gate_norm (zero saved h_tot!)
        if use_triton and T <= 32:
            y_blh = hyena_q3_post_fft(
                h_hw,
                kern_t,
                self.temporal_kernel.shortcut_t,
                v,
                self.out_norm_w,
                self.rms_norm_eps,
                self.causal_temporal,
            )
        else:
            h_tot = self._conv1d_t_pytorch(
                h_hw, kern_t, self.temporal_kernel.shortcut_t, self.causal_temporal, self.kernel_group_size
            )
            if use_triton:
                y_blh, _ = _hyena_outer_gate_fwd_op(
                    h_tot, h_tot, v, self.shortcut, self.out_norm_w, self.rms_norm_eps, False
                )
            else:
                y_cf = self._rmsnorm_cf_pytorch(
                    torch.sigmoid(v.float()) * h_tot.float(), self.out_norm_w, self.rms_norm_eps
                ).to(z.dtype)
                y_blh = y_cf.movedim(1, -1).contiguous()
    else:
        # Joint 3D mode (100% backward-compatible fallback)
        if use_eval_cache:
            cache_key = ("3d", T, H, W, self.causal_temporal, use_triton, z.device.type, z.device.index, z.dtype)
            cached = self._eval_filter_cache.get(cache_key)
            if cached is not None:
                kern_bhl, crop_t, crop_h, crop_w = cached
            else:
                with torch.inference_mode(False), torch.no_grad():
                    kern_blh, coords = self.kernel_gen((T, H, W), conditioning=None, use_triton=use_triton)
                    kern_bhl = self.mask.apply_and_to_bhl(kern_blh, coords, use_triton=use_triton)
                    if self.causal_temporal:
                        kern_bhl = kern_bhl[:, :, T - 1 :, :, :].contiguous()
                        crop_t, crop_h, crop_w = 0, H - 1, W - 1
                    else:
                        kern_bhl = kern_bhl.contiguous()
                        crop_t, crop_h, crop_w = T - 1, H - 1, W - 1
                if len(self._eval_filter_cache) >= 8:
                    self._eval_filter_cache.pop(next(iter(self._eval_filter_cache)))
                self._eval_filter_cache[cache_key] = (kern_bhl, crop_t, crop_h, crop_w)
        else:
            kern_blh, coords = self.kernel_gen((T, H, W), conditioning=cond, use_triton=use_triton)
            kern_bhl = self.mask.apply_and_to_bhl(kern_blh, coords, use_triton=use_triton)
            if self.causal_temporal:
                kern_bhl = kern_bhl[:, :, T - 1 :, :, :].contiguous()
                crop_t, crop_h, crop_w = 0, H - 1, W - 1
            else:
                crop_t, crop_h, crop_w = T - 1, H - 1, W - 1

        if use_triton and (2 * T) <= 64:
            chunk = self.fft_chunk_size
            if chunk == 0:
                if kern_bhl.shape[0] == B and B > 1 and (B * C * T * H * W) >= 8_000_000:
                    chunk = -1
                elif (H >= 128 or W >= 128) and C > 128 and self.kernel_group_size == 1:
                    chunk = 128
            h_conv = _hyena_fftconv3d_fwd_op(
                z,
                kern_bhl,
                crop_t,
                crop_h,
                crop_w,
                chunk,
                self.save_fft_cache and torch.is_grad_enabled(),
            )
        else:
            k_exp = (
                kern_bhl
                if self.kernel_group_size == 1
                else kern_bhl.repeat_interleave(self.kernel_group_size, dim=1)
            )
            fft_shape = (2 * T, 2 * H, 2 * W)
            fx = torch.fft.rfftn(z.float(), s=fft_shape, dim=(2, 3, 4))
            fk = torch.fft.rfftn(k_exp.float(), s=fft_shape, dim=(2, 3, 4))
            h_full = torch.fft.irfftn(fx * fk, s=fft_shape, dim=(2, 3, 4))
            h_conv = h_full[
                :, :, crop_t : crop_t + T, crop_h : crop_h + H, crop_w : crop_w + W
            ].to(z.dtype)

        if use_triton:
            y_blh, _ = _hyena_outer_gate_fwd_op(
                h_conv, z, v, self.shortcut, self.out_norm_w, self.rms_norm_eps, True
            )
        else:
            h_tot = h_conv + self.shortcut.to(z.dtype).view(1, C, 1, 1, 1) * z
            y_cf = self._rmsnorm_cf_pytorch(
                torch.sigmoid(v.float()) * h_tot.float(), self.out_norm_w, self.rms_norm_eps
            ).to(z.dtype)
            y_blh = y_cf.movedim(1, -1).contiguous()

    out = self.wo(y_blh) if self.wo is not None else y_blh
    return out.view(B, T * H * W, C) if is_flat else out


def patch_hyena_q3_wave7(model: nn.Module) -> HyenaQ3Wave7PatchReport:
    """Idempotently patch all `HyenaND3D` modules with Gen 8 `Q3` Pre/Post-FFT zero-saved-intermediate fusion.

    Order-invariant with `patch_hyena_wave3`, `patch_hyena_fused_dw1d_gate`, `fp8_trunk`,
    `regional_compile`, and `VOSHybridBlock` fused QKV dispatch. Preserves `100%` of
    `nn.Parameter` IDs and `state_dict()` keys, requires zero `TrunkCUDAGraph`, and is
    `DDP(static_graph=True)` native.
    """
    patched = 0
    skipped = 0
    total = 0
    s1_elig = 0
    s2_elig = 0

    from gb300_speedup_lab.loss_corr.corr_hyena_fast import (
        hyena_upstream_native_gen10,
        restore_upstream_hyena_methods,
    )

    native = hyena_upstream_native_gen10()
    for mod in model.modules():
        if isinstance(mod, HyenaND3D):
            total += 1
            if (
                mod.short_conv_mode == "separable"
                and mod.short_conv is not None
                and mod.short_conv_t is not None
                and mod.short_conv.weight.shape[-2:] == (3, 3)
                and mod.short_conv_t.weight.shape[2] == 3
            ):
                s1_elig += 1
            if mod.spatial_temporal_mode != "3d" and mod.temporal_kernel is not None:
                s2_elig += 1

            if native:
                # bb0530a+: upstream natively runs Q3 pre/post-FFT (+ wo_fn, fused SIREN3, MXFP8-wo, W10, gridZ).
                # Native check BEFORE the legacy marker (#1378 [P1-5]): strip stale lab overrides first.
                stripped = restore_upstream_hyena_methods(mod)
                if getattr(mod, "_hyena_q3_wave7_patched", False) and not stripped:
                    skipped += 1
                    continue
                mod._hyena_fused_dw1d_gate_patched = True  # type: ignore[attr-defined]
                mod._hyena_wave3_patched = True  # type: ignore[attr-defined]
                mod._hyena_q3_wave7_patched = True  # type: ignore[attr-defined]
                mod._hyena_delegated_upstream_native = True  # type: ignore[attr-defined]
                patched += 1
                continue
            if getattr(mod, "_hyena_q3_wave7_patched", False):
                skipped += 1
                continue
            # Re-bind forward -> HyenaND3D.forward (which delegates to self._forward_from_qkv)
            # so even if patch_hyena_wave3 ran earlier, both forward() and _forward_from_qkv()
            # execute Q3!
            mod.forward = types.MethodType(HyenaND3D.forward, mod)  # type: ignore[method-assign]
            mod._forward_from_qkv = types.MethodType(_hyena_q3_forward_from_qkv, mod)  # type: ignore[attr-defined]
            mod._hyena_fused_dw1d_gate_patched = True  # type: ignore[attr-defined]
            mod._hyena_wave3_patched = True  # type: ignore[attr-defined]
            mod._hyena_q3_wave7_patched = True  # type: ignore[attr-defined]
            patched += 1

    return HyenaQ3Wave7PatchReport(
        patched_modules=patched,
        skipped_already_patched=skipped,
        total_hyena_modules=total,
        seam1_eligible=s1_elig,
        seam2_eligible=s2_elig,
    )
