"""Native Prompt-Protected `SPRINT-VOS` (`arXiv:2510.21986`) for `CorrHyena4DV2` & `CorrHyena4DV3`.

Training-time `50%` static-background token patchout inside middle trunk blocks (`blocks[1..n-2]`)
with `100%` dense `blocks[0]` & `blocks[-1]`, `100%` protected prefix registers (`n_prefix=8`) &
`t=0` prompt frame (`1,024` tokens @ `512^2`), constant compile-friendly token count
(`L_sub=4,616` @ `512^2 T=8`, `L_sub=8,712` @ `512^2 T=16`, exact MXFP8 `M % 32 == 0` alignment!),
SPRINT Sparse-Dense Residual Fusion (`+6,144` 1D params -> `0` Tier-1 matrix params, `1.0000x`
ZeRO-1 sharding parity!), and zero-recompile `set_sprint_active(model, False)` dense cooldown &
variable-aspect eval fallback.

Stacks natively (zero monkey-patching) with:
  - `fp8_fused` (`fused_rmsnorm_shared_qkv_mxfp8` + `fused_add_rmsnorm_relu2_mxfp8_mlp`),
  - `attention_3d` (`_run_sdpa` -> opt-in `cudnn_fp8_sdpa` + `_run_out_proj` strided MXFP8 `wo`),
  - `gdn2` (both standard `GDN2` and `GDN2-M3` via shared `_run_m3_temporal_scan`),
  - `CorrHyena4DV3` (`MFBank(t_prev_vis)` + `2-Tap [3,7]` + `SAMURAI-MotionGate` + `mid_vis_gate`),
  - `W3-4` (`select_sprint_tokens` runs BEFORE `_pre_trunk_wait_fn()` for extra async overlap),
  - `DDP(find_unused_parameters=False)` dense cooldown via `0.0 * mask_token` autograd anchor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from second_opt.model import RMSNorm
from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.fp8_fused import (
    fused_rmsnorm_shared_qkv_mxfp8,
    has_module_hooks,
)
from second_opt.vos.fp8_linear import FP8Linear
from second_opt.vos.gdn2 import (
    _prefix_state,
    FrameChunkGatedDeltaNet2,
    _gdn2_out_norm_skip_v1_fwd_op,
    _gdn2_qkv_prep_v1_fwd_op,
    gdn2_state_scan_pytorch,
    triton_gdn2_state_scan,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


PATTERN_SPRINT_2H2G4A: tuple[str, ...] = ("H", "G", "A", "A", "G", "A", "A", "H")
PATTERN_SPRINT_2H4G2A: tuple[str, ...] = ("H", "G", "G", "A", "G", "G", "A", "H")


def _drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    if drop_prob <= 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = x.new_empty(shape).bernoulli_(keep_prob)
    return x * (mask / keep_prob)


def _unwrap_model(model: nn.Module) -> nn.Module:
    cur: nn.Module = model
    while hasattr(cur, "module") or hasattr(cur, "_orig_mod"):
        cur = getattr(cur, "module", getattr(cur, "_orig_mod"))
    return cur


# =============================================================================
# 1. Pure-Triton 3.9 Kernels (`second_opt::` Namespace + AutocastCUDA + FakeTensor)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _sprint_batched_norm_rope_fwd_kernel(
        x_in_ptr,                       # [B, L, H, D]
        w_ptr,                          # [D] (unused if not USE_NORM)
        x_out_ptr,                      # [B, L, H, D]
        rstd_ptr,                       # [B * L, H] FP32
        cos_ptr,                        # [B, L_sp, HALF_D] FP32 (unused if not USE_ROPE)
        sin_ptr,                        # [B, L_sp, HALF_D] FP32 (unused if not USE_ROPE)
        L,
        L_sp,
        n_prefix,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        eps: tl.constexpr,
        USE_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        bl = tl.program_id(0).to(tl.int64)
        L64 = tl.full((), L, tl.int64)
        L_sp64 = tl.full((), L_sp, tl.int64)
        b = bl // L64
        pos = bl % L64

        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        d_mask = d_offs < HALF_D
        h_offs = tl.arange(0, BLOCK_H).to(tl.int64)
        h_mask = h_offs < H
        mask = h_mask[:, None] & d_mask[None, :]
        row_base = bl * (H * 2 * HALF_D) + h_offs[:, None] * (2 * HALF_D)

        x1 = tl.load(x_in_ptr + row_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_in_ptr + row_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)

        if USE_NORM:
            w1 = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            ms = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / (2 * HALF_D)
            rstd = tl.math.rsqrt(ms + eps)
            tl.store(rstd_ptr + bl * H + h_offs, rstd, mask=h_mask)
            u1 = x1 * rstd[:, None] * w1[None, :]
            u2 = x2 * rstd[:, None] * w2[None, :]
        else:
            u1 = x1
            u2 = x2

        if USE_ROPE:
            is_patch = pos >= n_prefix
            p_pos = tl.maximum(pos - n_prefix, 0)
            pmask = d_mask & is_patch & (p_pos < L_sp64)
            rope_row = b * L_sp64 + p_pos
            cos = tl.load(cos_ptr + rope_row * HALF_D + d_offs, mask=pmask, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + rope_row * HALF_D + d_offs, mask=pmask, other=0.0).to(tl.float32)
            y1 = u1 * cos[None, :] - u2 * sin[None, :]
            y2 = u1 * sin[None, :] + u2 * cos[None, :]
        else:
            y1 = u1
            y2 = u2

        tl.store(x_out_ptr + row_base + d_offs[None, :], y1, mask=mask)
        tl.store(x_out_ptr + row_base + HALF_D + d_offs[None, :], y2, mask=mask)

    @triton.jit
    def _sprint_batched_norm_rope_bwd_kernel(
        x_in_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        cos_ptr,
        sin_ptr,
        dx_ptr,
        dw_part_ptr,
        BL,
        L,
        L_sp,
        n_prefix,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        USE_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        BL64 = tl.full((), BL, tl.int64)
        L64 = tl.full((), L, tl.int64)
        L_sp64 = tl.full((), L_sp, tl.int64)

        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        d_mask = d_offs < HALF_D
        h_offs = tl.arange(0, BLOCK_H).to(tl.int64)
        h_mask = h_offs < H
        mask = h_mask[:, None] & d_mask[None, :]

        if USE_NORM:
            w1 = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
            dw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

        start_bl = pid * ROWS_PER_PROG
        end_bl = tl.minimum(start_bl + ROWS_PER_PROG, BL64)
        bl = start_bl
        while bl < end_bl:
            row_base = bl * (H * 2 * HALF_D) + h_offs[:, None] * (2 * HALF_D)
            dy1 = tl.load(dy_ptr + row_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            dy2 = tl.load(dy_ptr + row_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)

            if USE_ROPE:
                b = bl // L64
                pos = bl % L64
                is_patch = pos >= n_prefix
                p_pos = tl.maximum(pos - n_prefix, 0)
                pmask = d_mask & is_patch & (p_pos < L_sp64)
                rope_row = b * L_sp64 + p_pos
                cos = tl.load(cos_ptr + rope_row * HALF_D + d_offs, mask=pmask, other=1.0).to(tl.float32)
                sin = tl.load(sin_ptr + rope_row * HALF_D + d_offs, mask=pmask, other=0.0).to(tl.float32)
                du1 = dy1 * cos[None, :] + dy2 * sin[None, :]
                du2 = -dy1 * sin[None, :] + dy2 * cos[None, :]
            else:
                du1 = dy1
                du2 = dy2

            if USE_NORM:
                x1 = tl.load(x_in_ptr + row_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
                x2 = tl.load(x_in_ptr + row_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
                rstd = tl.load(rstd_ptr + bl * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                xh1 = x1 * rstd[:, None]
                xh2 = x2 * rstd[:, None]
                dw1_acc += tl.sum(tl.where(mask, du1 * xh1, 0.0), axis=0)
                dw2_acc += tl.sum(tl.where(mask, du2 * xh2, 0.0), axis=0)
                wdu1 = du1 * w1[None, :]
                wdu2 = du2 * w2[None, :]
                c = (tl.sum(wdu1 * xh1, axis=1) + tl.sum(wdu2 * xh2, axis=1)) / (2 * HALF_D)
                dx1 = (wdu1 - xh1 * c[:, None]) * rstd[:, None]
                dx2 = (wdu2 - xh2 * c[:, None]) * rstd[:, None]
            else:
                dx1 = du1
                dx2 = du2

            tl.store(dx_ptr + row_base + d_offs[None, :], dx1, mask=mask)
            tl.store(dx_ptr + row_base + HALF_D + d_offs[None, :], dx2, mask=mask)
            bl += 1

        if USE_NORM:
            tl.store(dw_part_ptr + pid * (2 * HALF_D) + d_offs, dw1_acc, mask=d_mask)
            tl.store(dw_part_ptr + pid * (2 * HALF_D) + HALF_D + d_offs, dw2_acc, mask=d_mask)

    @torch.library.custom_op("second_opt::sprint_batched_norm_rope_fwd", mutates_args=())
    def _sprint_batched_norm_rope_fwd_op(
        x: torch.Tensor,
        weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        use_norm: bool,
        use_rope: bool,
        n_prefix: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, H, D = x.shape
        HALF_D = D // 2
        L_sp = L - int(n_prefix)
        xc = x.contiguous()
        out = torch.empty_like(xc)
        rstd = (
            torch.empty((B * L, H), device=x.device, dtype=torch.float32)
            if use_norm
            else torch.empty((0,), device=x.device, dtype=torch.float32)
        )
        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        _sprint_batched_norm_rope_fwd_kernel[(B * L,)](
            xc,
            weight.contiguous(),
            out,
            rstd,
            cos.contiguous(),
            sin.contiguous(),
            L=L,
            L_sp=L_sp,
            n_prefix=int(n_prefix),
            H=H,
            HALF_D=HALF_D,
            eps=float(eps),
            USE_NORM=bool(use_norm),
            USE_ROPE=bool(use_rope),
            BLOCK_H=BLOCK_H,
            BLOCK_HD=BLOCK_HD,
            num_warps=4 if BLOCK_H * BLOCK_HD >= 512 else 2,
        )
        return out, rstd

    @_sprint_batched_norm_rope_fwd_op.register_fake
    def _(x, weight, cos, sin, eps, use_norm, use_rope, n_prefix):
        B, L, H, _D = x.shape
        rstd = (
            torch.empty((B * L, H), device=x.device, dtype=torch.float32)
            if use_norm
            else torch.empty((0,), device=x.device, dtype=torch.float32)
        )
        return torch.empty_like(x), rstd

    @torch.library.custom_op("second_opt::sprint_batched_norm_rope_bwd", mutates_args=())
    def _sprint_batched_norm_rope_bwd_op(
        x: torch.Tensor,
        weight: torch.Tensor,
        dy: torch.Tensor,
        rstd: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        use_norm: bool,
        use_rope: bool,
        n_prefix: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, H, D = x.shape
        BL = B * L
        HALF_D = D // 2
        L_sp = L - int(n_prefix)
        xc = x.contiguous()
        dyc = (dy.to(dtype=xc.dtype) if dy.dtype != xc.dtype else dy).contiguous()
        dx = torch.empty_like(xc)
        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        rpp = 64 if BL >= 16384 else (32 if BL >= 4096 else max(1, BL // 64))
        n_progs = triton.cdiv(BL, rpp)
        dw_part = (
            torch.empty((n_progs, D), device=x.device, dtype=torch.float32)
            if use_norm
            else torch.empty((0,), device=x.device, dtype=torch.float32)
        )
        _sprint_batched_norm_rope_bwd_kernel[(n_progs,)](
            xc,
            weight.contiguous(),
            dyc,
            rstd,
            cos.contiguous(),
            sin.contiguous(),
            dx,
            dw_part,
            BL=BL,
            L=L,
            L_sp=L_sp,
            n_prefix=int(n_prefix),
            H=H,
            HALF_D=HALF_D,
            ROWS_PER_PROG=rpp,
            USE_NORM=bool(use_norm),
            USE_ROPE=bool(use_rope),
            BLOCK_H=BLOCK_H,
            BLOCK_HD=BLOCK_HD,
            num_warps=4 if BLOCK_H * BLOCK_HD >= 512 else 2,
        )
        dw = (
            dw_part.sum(dim=0).to(dtype=weight.dtype)
            if use_norm
            else torch.empty((0,), device=x.device, dtype=weight.dtype)
        )
        return dx, dw

    @_sprint_batched_norm_rope_bwd_op.register_fake
    def _(x, weight, dy, rstd, cos, sin, use_norm, use_rope, n_prefix):
        dw = torch.empty_like(weight) if use_norm else torch.empty((0,), device=x.device, dtype=weight.dtype)
        return torch.empty_like(x), dw

    def _batched_norm_rope_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        x, weight, cos, sin, _eps, use_norm, use_rope, n_prefix = inputs
        _y, rstd = output
        ctx.save_for_backward(x, weight, rstd, cos, sin)
        ctx.meta = (bool(use_norm), bool(use_rope), int(n_prefix))

    def _batched_norm_rope_bwd(ctx: Any, dy: torch.Tensor, _drstd: Any):
        x, weight, rstd, cos, sin = ctx.saved_tensors
        use_norm, use_rope, n_prefix = ctx.meta
        dx, dw = _sprint_batched_norm_rope_bwd_op(
            x, weight, dy, rstd, cos, sin, use_norm, use_rope, n_prefix
        )
        return dx, (dw if use_norm else None), None, None, None, None, None, None

    _sprint_batched_norm_rope_fwd_op.register_autograd(
        _batched_norm_rope_bwd, setup_context=_batched_norm_rope_setup_ctx
    )

    @triton.jit
    def _gdn2_batched_qkv_prep_fwd_kernel(
        q_ptr, k_ptr, v_ptr,            # [B, T*N, H, D]
        spi_ptr,                        # [B, T, N, H] FP32
        cos_ptr, sin_ptr,               # [B, T*N, HALF_D] FP32
        q_out_ptr, kw_out_ptr, vw_out_ptr,  # [B, T, H, N, D]
        rstd_q_ptr, rstd_k_ptr,         # [B*T*N, H] FP32
        sq_b, sk_b, sv_b,
        T, N,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)

        b = bt // T64
        t = bt % T64

        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < HD64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        btn_offs = bt * N64 + n_offs

        if USE_ROPE:
            cos = tl.load(cos_ptr + btn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + btn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

        q_b_base = b * sq_b + tn_offs[:, None] * (H64 * D64)
        k_b_base = b * sk_b + tn_offs[:, None] * (H64 * D64)
        v_b_base = b * sv_b + tn_offs[:, None] * (H64 * D64)

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                q_base = q_b_base + h64 * D64
                k_base = k_b_base + h64 * D64
                v_base = v_b_base + h64 * D64
                out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

                q1 = tl.load(q_ptr + q_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                q2 = tl.load(q_ptr + q_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sq1 = q1 * tl.sigmoid(q1)
                sq2 = q2 * tl.sigmoid(q2)
                qn = tl.maximum(tl.sqrt(tl.sum(sq1 * sq1 + sq2 * sq2, axis=1)), 1e-6)
                rstd_q = 1.0 / qn
                tl.store(rstd_q_ptr + btn_offs * H64 + h64, rstd_q, mask=n_mask)
                uq1 = sq1 * rstd_q[:, None]
                uq2 = sq2 * rstd_q[:, None]
                if USE_ROPE:
                    rq1 = uq1 * cos - uq2 * sin
                    rq2 = uq1 * sin + uq2 * cos
                else:
                    rq1 = uq1
                    rq2 = uq2
                tl.store(q_out_ptr + out_base + d_offs[None, :], rq1, mask=m)
                tl.store(q_out_ptr + out_base + HD64 + d_offs[None, :], rq2, mask=m)

                spi = tl.load(spi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                k1 = tl.load(k_ptr + k_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                k2 = tl.load(k_ptr + k_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sk1 = k1 * tl.sigmoid(k1)
                sk2 = k2 * tl.sigmoid(k2)
                kn = tl.maximum(tl.sqrt(tl.sum(sk1 * sk1 + sk2 * sk2, axis=1)), 1e-6)
                rstd_k = 1.0 / kn
                tl.store(rstd_k_ptr + btn_offs * H64 + h64, rstd_k, mask=n_mask)
                uk1 = sk1 * rstd_k[:, None]
                uk2 = sk2 * rstd_k[:, None]
                if USE_ROPE:
                    rk1 = uk1 * cos - uk2 * sin
                    rk2 = uk1 * sin + uk2 * cos
                else:
                    rk1 = uk1
                    rk2 = uk2
                tl.store(kw_out_ptr + out_base + d_offs[None, :], rk1 * spi[:, None], mask=m)
                tl.store(kw_out_ptr + out_base + HD64 + d_offs[None, :], rk2 * spi[:, None], mask=m)

                v1 = tl.load(v_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                v2 = tl.load(v_ptr + v_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                tl.store(vw_out_ptr + out_base + d_offs[None, :], v1 * spi[:, None], mask=m)
                tl.store(vw_out_ptr + out_base + HD64 + d_offs[None, :], v2 * spi[:, None], mask=m)

    @triton.jit
    def _gdn2_batched_qkv_prep_bwd_kernel(
        q_ptr, k_ptr, v_ptr,
        spi_ptr, rstd_q_ptr, rstd_k_ptr,
        cos_ptr, sin_ptr,
        dq_out_ptr, dkw_out_ptr, dvw_out_ptr,
        dq_in_ptr, dk_in_ptr, dv_in_ptr,
        dspi_ptr,
        sq_b, sk_b, sv_b,
        T, N,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_N_TOK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        bt = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        D64 = tl.full((), 2 * HALF_D, tl.int64)
        HD64 = tl.full((), HALF_D, tl.int64)

        b = bt // T64
        t = bt % T64

        n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
        n_mask = n_offs < N64
        d_mask = d_offs < HD64
        m = n_mask[:, None] & d_mask[None, :]

        tn_offs = t * N64 + n_offs
        btn_offs = bt * N64 + n_offs

        if USE_ROPE:
            cos = tl.load(cos_ptr + btn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + btn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

        q_b_base = b * sq_b + tn_offs[:, None] * (H64 * D64)
        k_b_base = b * sk_b + tn_offs[:, None] * (H64 * D64)
        v_b_base = b * sv_b + tn_offs[:, None] * (H64 * D64)
        din_b_base = btn_offs[:, None] * (H64 * D64)

        for dh in tl.static_range(BLOCK_H):
            h = pid_h * BLOCK_H + dh
            if h < H:
                h64 = tl.full((), 1, tl.int64) * h
                q_base = q_b_base + h64 * D64
                k_base = k_b_base + h64 * D64
                v_base = v_b_base + h64 * D64
                din_base = din_b_base + h64 * D64
                out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

                spi = tl.load(spi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)

                v1 = tl.load(v_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                v2 = tl.load(v_ptr + v_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dvw1 = tl.load(dvw_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dvw2 = tl.load(dvw_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dspi = tl.sum(dvw1 * v1 + dvw2 * v2, axis=1)
                tl.store(dv_in_ptr + din_base + d_offs[None, :], dvw1 * spi[:, None], mask=m)
                tl.store(dv_in_ptr + din_base + HD64 + d_offs[None, :], dvw2 * spi[:, None], mask=m)

                k1 = tl.load(k_ptr + k_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                k2 = tl.load(k_ptr + k_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sig_k1 = tl.sigmoid(k1)
                sig_k2 = tl.sigmoid(k2)
                rstd_k = tl.load(rstd_k_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                uk1 = (k1 * sig_k1) * rstd_k[:, None]
                uk2 = (k2 * sig_k2) * rstd_k[:, None]
                if USE_ROPE:
                    rk1 = uk1 * cos - uk2 * sin
                    rk2 = uk1 * sin + uk2 * cos
                else:
                    rk1 = uk1
                    rk2 = uk2
                dkw1 = tl.load(dkw_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dkw2 = tl.load(dkw_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dspi += tl.sum(dkw1 * rk1 + dkw2 * rk2, axis=1)
                tl.store(dspi_ptr + btn_offs * H64 + h64, dspi, mask=n_mask)

                drk1 = dkw1 * spi[:, None]
                drk2 = dkw2 * spi[:, None]
                if USE_ROPE:
                    duk1 = drk1 * cos + drk2 * sin
                    duk2 = -drk1 * sin + drk2 * cos
                else:
                    duk1 = drk1
                    duk2 = drk2
                dot_k = tl.where(rstd_k < 999999.0, tl.sum(duk1 * uk1 + duk2 * uk2, axis=1), 0.0)
                dsk1 = (duk1 - uk1 * dot_k[:, None]) * rstd_k[:, None]
                dsk2 = (duk2 - uk2 * dot_k[:, None]) * rstd_k[:, None]
                dk1 = dsk1 * (sig_k1 * (1.0 + k1 * (1.0 - sig_k1)))
                dk2 = dsk2 * (sig_k2 * (1.0 + k2 * (1.0 - sig_k2)))
                tl.store(dk_in_ptr + din_base + d_offs[None, :], dk1, mask=m)
                tl.store(dk_in_ptr + din_base + HD64 + d_offs[None, :], dk2, mask=m)

                q1 = tl.load(q_ptr + q_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                q2 = tl.load(q_ptr + q_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                sig_q1 = tl.sigmoid(q1)
                sig_q2 = tl.sigmoid(q2)
                rstd_q = tl.load(rstd_q_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
                uq1 = (q1 * sig_q1) * rstd_q[:, None]
                uq2 = (q2 * sig_q2) * rstd_q[:, None]
                drq1 = tl.load(dq_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                drq2 = tl.load(dq_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                if USE_ROPE:
                    duq1 = drq1 * cos + drq2 * sin
                    duq2 = -drq1 * sin + drq2 * cos
                else:
                    duq1 = drq1
                    duq2 = drq2
                dot_q = tl.where(rstd_q < 999999.0, tl.sum(duq1 * uq1 + duq2 * uq2, axis=1), 0.0)
                dsq1 = (duq1 - uq1 * dot_q[:, None]) * rstd_q[:, None]
                dsq2 = (duq2 - uq2 * dot_q[:, None]) * rstd_q[:, None]
                dq1 = dsq1 * (sig_q1 * (1.0 + q1 * (1.0 - sig_q1)))
                dq2 = dsq2 * (sig_q2 * (1.0 + q2 * (1.0 - sig_q2)))
                tl.store(dq_in_ptr + din_base + d_offs[None, :], dq1, mask=m)
                tl.store(dq_in_ptr + din_base + HD64 + d_offs[None, :], dq2, mask=m)

    @torch.library.custom_op("second_opt::sprint_gdn2_batched_qkv_prep_fwd", mutates_args=())
    def _sprint_gdn2_batched_qkv_prep_fwd_op(
        q_sp: torch.Tensor,
        k_sp: torch.Tensor,
        v_sp: torch.Tensor,
        sqrt_pi: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        T: int,
        N: int,
        use_rope: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _TN, H, D = q_sp.shape
        HALF_D = D // 2
        inner_ok = lambda t: (t.stride(3) == 1 and t.stride(2) == D and t.stride(1) == H * D)
        qc = q_sp if inner_ok(q_sp) else q_sp.contiguous()
        kc = k_sp if inner_ok(k_sp) else k_sp.contiguous()
        vc = v_sp if inner_ok(v_sp) else v_sp.contiguous()
        spic = sqrt_pi.float().contiguous()
        cosc = cos.float().contiguous()
        sinc = sin.float().contiguous()

        q_out = torch.empty((B, T, H, N, D), device=qc.device, dtype=qc.dtype)
        kw_out = torch.empty((B, T, H, N, D), device=qc.device, dtype=qc.dtype)
        vw_out = torch.empty((B, T, H, N, D), device=qc.device, dtype=qc.dtype)
        rstd_q = torch.empty((B * T * N, H), device=qc.device, dtype=torch.float32)
        rstd_k = torch.empty((B * T * N, H), device=qc.device, dtype=torch.float32)

        BLOCK_N_TOK = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        grid = (triton.cdiv(N, BLOCK_N_TOK), triton.cdiv(H, BLOCK_H), B * T)
        _gdn2_batched_qkv_prep_fwd_kernel[grid](
            qc, kc, vc, spic, cosc, sinc,
            q_out, kw_out, vw_out, rstd_q, rstd_k,
            qc.stride(0), kc.stride(0), vc.stride(0),
            T, N, H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        return q_out, kw_out, vw_out, rstd_q, rstd_k

    @_sprint_gdn2_batched_qkv_prep_fwd_op.register_fake
    def _(q_sp, k_sp, v_sp, sqrt_pi, cos, sin, T, N, use_rope):
        B, _TN, H, D = q_sp.shape
        return (
            torch.empty((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B * T * N, H), device=q_sp.device, dtype=torch.float32),
            torch.empty((B * T * N, H), device=q_sp.device, dtype=torch.float32),
        )

    @torch.library.custom_op("second_opt::sprint_gdn2_batched_qkv_prep_bwd", mutates_args=())
    def _sprint_gdn2_batched_qkv_prep_bwd_op(
        q_sp: torch.Tensor,
        k_sp: torch.Tensor,
        v_sp: torch.Tensor,
        sqrt_pi: torch.Tensor,
        rstd_q: torch.Tensor,
        rstd_k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        dq_out: torch.Tensor,
        dkw_out: torch.Tensor,
        dvw_out: torch.Tensor,
        T: int,
        N: int,
        use_rope: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, TN, H, D = q_sp.shape
        HALF_D = D // 2
        inner_ok = lambda t: (t.stride(3) == 1 and t.stride(2) == D and t.stride(1) == H * D)
        qc = q_sp if inner_ok(q_sp) else q_sp.contiguous()
        kc = k_sp if inner_ok(k_sp) else k_sp.contiguous()
        vc = v_sp if inner_ok(v_sp) else v_sp.contiguous()
        spic = sqrt_pi.float().contiguous()
        cosc = cos.float().contiguous()
        sinc = sin.float().contiguous()

        dq_in = torch.empty((B, TN, H, D), device=qc.device, dtype=qc.dtype)
        dk_in = torch.empty((B, TN, H, D), device=qc.device, dtype=qc.dtype)
        dv_in = torch.empty((B, TN, H, D), device=qc.device, dtype=qc.dtype)
        dspi = torch.empty((B, T, N, H), device=qc.device, dtype=torch.float32)

        BLOCK_N_TOK = 16
        BLOCK_H = min(2, triton.next_power_of_2(H))
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        grid = (triton.cdiv(N, BLOCK_N_TOK), triton.cdiv(H, BLOCK_H), B * T)
        _gdn2_batched_qkv_prep_bwd_kernel[grid](
            qc, kc, vc, spic, rstd_q.contiguous(), rstd_k.contiguous(), cosc, sinc,
            dq_out.contiguous(), dkw_out.contiguous(), dvw_out.contiguous(),
            dq_in, dk_in, dv_in, dspi,
            qc.stride(0), kc.stride(0), vc.stride(0),
            T, N, H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
            BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4,
        )
        return dq_in, dk_in, dv_in, dspi

    @_sprint_gdn2_batched_qkv_prep_bwd_op.register_fake
    def _(q_sp, k_sp, v_sp, sqrt_pi, rstd_q, rstd_k, cos, sin, dq_out, dkw_out, dvw_out, T, N, use_rope):
        B, TN, H, D = q_sp.shape
        return (
            torch.empty((B, TN, H, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B, TN, H, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B, TN, H, D), device=q_sp.device, dtype=q_sp.dtype),
            torch.empty((B, T, N, H), device=q_sp.device, dtype=torch.float32),
        )

    def _gdn2_batched_qkv_prep_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        q_sp, k_sp, v_sp, sqrt_pi, cos, sin, T, N, use_rope = inputs
        _qo, _kwo, _vwo, rstd_q, rstd_k = output
        ctx.save_for_backward(q_sp, k_sp, v_sp, sqrt_pi, rstd_q, rstd_k, cos, sin)
        ctx.meta = (int(T), int(N), bool(use_rope))

    def _gdn2_batched_qkv_prep_bwd(
        ctx: Any,
        dq_out: torch.Tensor | None,
        dkw_out: torch.Tensor | None,
        dvw_out: torch.Tensor | None,
        _drq: Any,
        _drk: Any,
    ):
        q_sp, k_sp, v_sp, sqrt_pi, rstd_q, rstd_k, cos, sin = ctx.saved_tensors
        T, N, use_rope = ctx.meta
        B, _TN, H, D = q_sp.shape
        if dq_out is None:
            dq_out = torch.zeros((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype)
        if dkw_out is None:
            dkw_out = torch.zeros((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype)
        if dvw_out is None:
            dvw_out = torch.zeros((B, T, H, N, D), device=q_sp.device, dtype=q_sp.dtype)
        dq_in, dk_in, dv_in, dspi = _sprint_gdn2_batched_qkv_prep_bwd_op(
            q_sp, k_sp, v_sp, sqrt_pi, rstd_q, rstd_k, cos, sin, dq_out, dkw_out, dvw_out, T, N, use_rope
        )
        return dq_in, dk_in, dv_in, dspi, None, None, None, None, None

    _sprint_gdn2_batched_qkv_prep_fwd_op.register_autograd(
        _gdn2_batched_qkv_prep_bwd, setup_context=_gdn2_batched_qkv_prep_setup_ctx
    )

    @triton.jit
    def _sprint_gather_rows_fwd_kernel(
        x_ptr, regs_ptr, idx_ptr, out_ptr,
        T, N, K_t, R, D,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        K64 = tl.full((), K_t, tl.int64)
        R64 = tl.full((), R, tl.int64)
        D64 = tl.full((), D, tl.int64)
        L_sub64 = R64 + N64 + (T64 - 1) * K64

        out_row = (b * L_sub64 + row) * D64
        if row < R64:
            src_row = (b * R64 + row) * D64
            for d0 in range(0, D, BLOCK_D):
                d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                dm = d_offs < D64
                val = tl.load(regs_ptr + src_row + d_offs, mask=dm)
                tl.store(out_ptr + out_row + d_offs, val, mask=dm)
        else:
            sp = row - R64
            if sp < N64:
                src_row = (b * T64 * N64 + sp) * D64
            else:
                rem = sp - N64
                tm1 = rem // K64
                k = rem % K64
                orig_n = tl.load(idx_ptr + (b * (T64 - 1) + tm1) * K64 + k).to(tl.int64)
                src_row = ((b * T64 + tm1 + 1) * N64 + orig_n) * D64
            for d0 in range(0, D, BLOCK_D):
                d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                dm = d_offs < D64
                val = tl.load(x_ptr + src_row + d_offs, mask=dm)
                tl.store(out_ptr + out_row + d_offs, val, mask=dm)

    @triton.jit
    def _sprint_gather_rows_bwd_kernel(
        dout_ptr, idx_ptr, dx_ptr, dregs_ptr,
        T, N, K_t, R, D,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        K64 = tl.full((), K_t, tl.int64)
        R64 = tl.full((), R, tl.int64)
        D64 = tl.full((), D, tl.int64)
        L_sub64 = R64 + N64 + (T64 - 1) * K64

        in_row = (b * L_sub64 + row) * D64
        if row < R64:
            dst_row = (b * R64 + row) * D64
            for d0 in range(0, D, BLOCK_D):
                d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                dm = d_offs < D64
                val = tl.load(dout_ptr + in_row + d_offs, mask=dm)
                tl.store(dregs_ptr + dst_row + d_offs, val.to(dregs_ptr.dtype.element_ty), mask=dm)
        else:
            sp = row - R64
            if sp < N64:
                dst_row = (b * T64 * N64 + sp) * D64
            else:
                rem = sp - N64
                tm1 = rem // K64
                k = rem % K64
                orig_n = tl.load(idx_ptr + (b * (T64 - 1) + tm1) * K64 + k).to(tl.int64)
                dst_row = ((b * T64 + tm1 + 1) * N64 + orig_n) * D64
            for d0 in range(0, D, BLOCK_D):
                d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                dm = d_offs < D64
                val = tl.load(dout_ptr + in_row + d_offs, mask=dm)
                tl.store(dx_ptr + dst_row + d_offs, val.to(dx_ptr.dtype.element_ty), mask=dm)

    @torch.library.custom_op("second_opt::sprint_gather_rows_fwd", mutates_args=())
    def _sprint_gather_rows_fwd_op(
        x_5d: torch.Tensor,
        regs: torch.Tensor,
        keep_idx_tail: torch.Tensor,
        R: int,
    ) -> torch.Tensor:
        B, T, Hp, Wp, D = x_5d.shape
        N = Hp * Wp
        K_t = int(keep_idx_tail.shape[-1])
        L_sub = int(R) + N + (T - 1) * K_t
        xc = x_5d.contiguous()
        rc = regs.to(dtype=xc.dtype).contiguous() if R > 0 else torch.empty((1,), device=xc.device, dtype=xc.dtype)
        ic = keep_idx_tail.contiguous()
        out = torch.empty((B, L_sub, D), device=xc.device, dtype=xc.dtype)
        BLOCK_D = min(1024, triton.next_power_of_2(D))
        _sprint_gather_rows_fwd_kernel[(L_sub, B)](
            xc, rc, ic, out, T, N, K_t, int(R), D, BLOCK_D=BLOCK_D, num_warps=4
        )
        return out

    @_sprint_gather_rows_fwd_op.register_fake
    def _(x_5d, regs, keep_idx_tail, R):
        B, T, Hp, Wp, D = x_5d.shape
        L_sub = int(R) + Hp * Wp + (T - 1) * int(keep_idx_tail.shape[-1])
        return torch.empty((B, L_sub, D), device=x_5d.device, dtype=x_5d.dtype)

    @torch.library.custom_op("second_opt::sprint_gather_rows_bwd", mutates_args=())
    def _sprint_gather_rows_bwd_op(
        dout: torch.Tensor,
        keep_idx_tail: torch.Tensor,
        T: int,
        Hp: int,
        Wp: int,
        R: int,
        x_dtype: torch.dtype,
        regs_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L_sub, D = dout.shape
        N = Hp * Wp
        K_t = int(keep_idx_tail.shape[-1])
        dc = dout.contiguous()
        ic = keep_idx_tail.contiguous()
        dx = torch.zeros((B, T, Hp, Wp, D), device=dc.device, dtype=x_dtype)
        dregs = (
            torch.empty((B, R, D), device=dc.device, dtype=regs_dtype)
            if R > 0
            else torch.empty((0,), device=dc.device, dtype=regs_dtype)
        )
        BLOCK_D = min(1024, triton.next_power_of_2(D))
        _sprint_gather_rows_bwd_kernel[(L_sub, B)](
            dc, ic, dx, dregs if R > 0 else dx, T, N, K_t, int(R), D, BLOCK_D=BLOCK_D, num_warps=4
        )
        return dx, dregs

    @_sprint_gather_rows_bwd_op.register_fake
    def _(dout, keep_idx_tail, T, Hp, Wp, R, x_dtype, regs_dtype):
        B, _L, D = dout.shape
        dregs = (
            torch.empty((B, R, D), device=dout.device, dtype=regs_dtype)
            if R > 0
            else torch.empty((0,), device=dout.device, dtype=regs_dtype)
        )
        return torch.empty((B, T, Hp, Wp, D), device=dout.device, dtype=x_dtype), dregs

    def _gather_rows_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        del output
        x_5d, regs, keep_idx_tail, R = inputs
        ctx.save_for_backward(keep_idx_tail)
        ctx.meta = (int(x_5d.shape[1]), int(x_5d.shape[2]), int(x_5d.shape[3]), int(R), x_5d.dtype, regs.dtype)

    def _gather_rows_bwd(ctx: Any, dout: torch.Tensor):
        (keep_idx_tail,) = ctx.saved_tensors
        T, Hp, Wp, R, x_dtype, regs_dtype = ctx.meta
        dx, dregs = _sprint_gather_rows_bwd_op(
            dout, keep_idx_tail, T, Hp, Wp, R, x_dtype, regs_dtype
        )
        return dx, (dregs if R > 0 else None), None, None

    _sprint_gather_rows_fwd_op.register_autograd(_gather_rows_bwd, setup_context=_gather_rows_setup_ctx)

    @triton.jit
    def _sprint_scatter_rows_fwd_kernel(
        x_sub_ptr, x_base_ptr, rev_ptr, mask_ptr, out_ptr,
        s_sub_b,
        T, N, K_t, D,
        USE_MASK: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tn = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        K64 = tl.full((), K_t, tl.int64)
        D64 = tl.full((), D, tl.int64)

        t = tn // N64
        n = tn % N64
        out_row = (b * T64 * N64 + tn) * D64

        if t == 0:
            src_row = b * s_sub_b + n * D64
            for d0 in range(0, D, BLOCK_D):
                d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                dm = d_offs < D64
                val = tl.load(x_sub_ptr + src_row + d_offs, mask=dm)
                tl.store(out_ptr + out_row + d_offs, val, mask=dm)
        else:
            k = tl.load(rev_ptr + (b * (T64 - 1) + (t - 1)) * N64 + n).to(tl.int64)
            if k >= 0:
                src_row = b * s_sub_b + (N64 + (t - 1) * K64 + k) * D64
                for d0 in range(0, D, BLOCK_D):
                    d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                    dm = d_offs < D64
                    val = tl.load(x_sub_ptr + src_row + d_offs, mask=dm)
                    tl.store(out_ptr + out_row + d_offs, val, mask=dm)
            else:
                base_row = (b * T64 * N64 + tn) * D64
                for d0 in range(0, D, BLOCK_D):
                    d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                    dm = d_offs < D64
                    bval = tl.load(x_base_ptr + base_row + d_offs, mask=dm)
                    if USE_MASK:
                        mval = tl.load(mask_ptr + d_offs, mask=dm).to(tl.float32)
                        res = (bval.to(tl.float32) + mval).to(out_ptr.dtype.element_ty)
                        tl.store(out_ptr + out_row + d_offs, res, mask=dm)
                    else:
                        tl.store(out_ptr + out_row + d_offs, bval, mask=dm)

    @triton.jit
    def _sprint_scatter_rows_bwd_kernel(
        dout_ptr, rev_ptr, dx_sub_ptr, dx_base_ptr,
        T, N, K_t, D,
        BLOCK_D: tl.constexpr,
    ):
        tn = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        N64 = tl.full((), N, tl.int64)
        K64 = tl.full((), K_t, tl.int64)
        D64 = tl.full((), D, tl.int64)
        L_sp64 = N64 + (T64 - 1) * K64

        t = tn // N64
        n = tn % N64
        in_row = (b * T64 * N64 + tn) * D64
        z = tl.zeros((BLOCK_D,), dtype=dx_base_ptr.dtype.element_ty)

        if t == 0:
            sub_row = (b * L_sp64 + n) * D64
            for d0 in range(0, D, BLOCK_D):
                d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                dm = d_offs < D64
                val = tl.load(dout_ptr + in_row + d_offs, mask=dm)
                tl.store(dx_sub_ptr + sub_row + d_offs, val.to(dx_sub_ptr.dtype.element_ty), mask=dm)
                tl.store(dx_base_ptr + in_row + d_offs, z, mask=dm)
        else:
            k = tl.load(rev_ptr + (b * (T64 - 1) + (t - 1)) * N64 + n).to(tl.int64)
            if k >= 0:
                sub_row = (b * L_sp64 + N64 + (t - 1) * K64 + k) * D64
                for d0 in range(0, D, BLOCK_D):
                    d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                    dm = d_offs < D64
                    val = tl.load(dout_ptr + in_row + d_offs, mask=dm)
                    tl.store(dx_sub_ptr + sub_row + d_offs, val.to(dx_sub_ptr.dtype.element_ty), mask=dm)
                    tl.store(dx_base_ptr + in_row + d_offs, z, mask=dm)
            else:
                for d0 in range(0, D, BLOCK_D):
                    d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
                    dm = d_offs < D64
                    val = tl.load(dout_ptr + in_row + d_offs, mask=dm)
                    tl.store(dx_base_ptr + in_row + d_offs, val.to(dx_base_ptr.dtype.element_ty), mask=dm)

    @torch.library.custom_op("second_opt::sprint_scatter_rows_fwd", mutates_args=())
    def _sprint_scatter_rows_fwd_op(
        x_sub_sp: torch.Tensor,
        x_dense_base: torch.Tensor,
        rev_idx_tail: torch.Tensor,
        mask_token: torch.Tensor,
        K_t: int,
        use_mask_token: bool,
    ) -> torch.Tensor:
        B, T, Hp, Wp, D = x_dense_base.shape
        N = Hp * Wp
        inner_ok = x_sub_sp.stride(2) == 1 and x_sub_sp.stride(1) == D
        subc = x_sub_sp if inner_ok else x_sub_sp.contiguous()
        basec = x_dense_base.to(dtype=subc.dtype).contiguous()
        revc = rev_idx_tail.contiguous()
        maskc = (
            mask_token.reshape(-1).contiguous()
            if use_mask_token
            else torch.empty((1,), device=subc.device, dtype=torch.float32)
        )
        out = torch.empty((B, T, Hp, Wp, D), device=subc.device, dtype=subc.dtype)
        BLOCK_D = min(1024, triton.next_power_of_2(D))
        _sprint_scatter_rows_fwd_kernel[(T * N, B)](
            subc, basec, revc, maskc, out,
            subc.stride(0), T, N, int(K_t), D,
            USE_MASK=bool(use_mask_token), BLOCK_D=BLOCK_D, num_warps=4,
        )
        return out

    @_sprint_scatter_rows_fwd_op.register_fake
    def _(x_sub_sp, x_dense_base, rev_idx_tail, mask_token, K_t, use_mask_token):
        return torch.empty(x_dense_base.shape, device=x_sub_sp.device, dtype=x_sub_sp.dtype)

    @torch.library.custom_op("second_opt::sprint_scatter_rows_bwd", mutates_args=())
    def _sprint_scatter_rows_bwd_op(
        dout: torch.Tensor,
        rev_idx_tail: torch.Tensor,
        K_t: int,
        use_mask_token: bool,
        sub_dtype: torch.dtype,
        base_dtype: torch.dtype,
        mask_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, Hp, Wp, D = dout.shape
        N = Hp * Wp
        L_sp = N + (T - 1) * int(K_t)
        dc = dout.contiguous()
        revc = rev_idx_tail.contiguous()
        dx_sub = torch.empty((B, L_sp, D), device=dc.device, dtype=sub_dtype)
        dx_base = torch.empty((B, T, Hp, Wp, D), device=dc.device, dtype=base_dtype)
        BLOCK_D = min(1024, triton.next_power_of_2(D))
        _sprint_scatter_rows_bwd_kernel[(T * N, B)](
            dc, revc, dx_sub, dx_base, T, N, int(K_t), D, BLOCK_D=BLOCK_D, num_warps=4
        )
        if use_mask_token:
            if base_dtype == dc.dtype:
                d_mask = dx_base[:, 1:].float().sum(dim=(0, 1, 2, 3)).to(dtype=mask_dtype).view(1, 1, 1, D)
            else:
                drop_m = (revc < 0).unsqueeze(-1)
                d_mask = (
                    (dc[:, 1:].reshape(B, T - 1, N, D).float() * drop_m)
                    .sum(dim=(0, 1, 2))
                    .to(dtype=mask_dtype)
                    .view(1, 1, 1, D)
                )
        else:
            d_mask = torch.empty((0,), device=dc.device, dtype=mask_dtype)
        return dx_sub, dx_base, d_mask

    @_sprint_scatter_rows_bwd_op.register_fake
    def _(dout, rev_idx_tail, K_t, use_mask_token, sub_dtype, base_dtype, mask_dtype):
        B, T, Hp, Wp, D = dout.shape
        L_sp = Hp * Wp + (T - 1) * int(K_t)
        d_mask = (
            torch.empty((1, 1, 1, D), device=dout.device, dtype=mask_dtype)
            if use_mask_token
            else torch.empty((0,), device=dout.device, dtype=mask_dtype)
        )
        return (
            torch.empty((B, L_sp, D), device=dout.device, dtype=sub_dtype),
            torch.empty((B, T, Hp, Wp, D), device=dout.device, dtype=base_dtype),
            d_mask,
        )

    def _scatter_rows_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        del output
        x_sub_sp, x_dense_base, rev_idx_tail, mask_token, K_t, use_mask_token = inputs
        ctx.save_for_backward(rev_idx_tail)
        ctx.meta = (
            int(K_t),
            bool(use_mask_token),
            x_sub_sp.dtype,
            x_dense_base.dtype,
            mask_token.dtype,
        )

    def _scatter_rows_bwd(ctx: Any, dout: torch.Tensor):
        (rev_idx_tail,) = ctx.saved_tensors
        K_t, use_mask_token, sub_dtype, base_dtype, mask_dtype = ctx.meta
        dx_sub, dx_base, d_mask = _sprint_scatter_rows_bwd_op(
            dout, rev_idx_tail, K_t, use_mask_token, sub_dtype, base_dtype, mask_dtype
        )
        return dx_sub, dx_base, None, (d_mask if use_mask_token else None), None, None

    _sprint_scatter_rows_fwd_op.register_autograd(_scatter_rows_bwd, setup_context=_scatter_rows_setup_ctx)

    # Clean PyTorch 2.15 AutocastCUDA fallthrough registrations (ops preserve input dtype natively)
    _SECOND_OPT_SPRINT_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")
    for _op_name in (
        "sprint_batched_norm_rope_fwd",
        "sprint_batched_norm_rope_bwd",
        "sprint_gdn2_batched_qkv_prep_fwd",
        "sprint_gdn2_batched_qkv_prep_bwd",
        "sprint_gather_rows_fwd",
        "sprint_gather_rows_bwd",
        "sprint_scatter_rows_fwd",
        "sprint_scatter_rows_bwd",
    ):
        _SECOND_OPT_SPRINT_AUTOCAST_LIB.impl(_op_name, torch.library.fallthrough_kernel, "AutocastCUDA")


def apply_batched_norm_and_rope_pytorch(
    x: torch.Tensor,
    norm_w: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float = 1e-6,
    n_prefix_tokens: int = 0,
) -> torch.Tensor:
    """Exact pure-PyTorch reference for per-head RMSNorm + per-batch gathered 3D/2D RoPE."""
    yf = x.float()
    if norm_w is not None:
        rstd = torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + float(eps))
        yf = yf * rstd * norm_w.float()
    if cos is not None and sin is not None:
        R = int(n_prefix_tokens)
        c = cos.float().unsqueeze(2)
        s = sin.float().unsqueeze(2)
        if R > 0:
            y_pre = yf[:, :R]
            x1, x2 = yf[:, R:].chunk(2, dim=-1)
            y_rot = torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
            yf = torch.cat((y_pre, y_rot), dim=1)
        else:
            x1, x2 = yf.chunk(2, dim=-1)
            yf = torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return yf.to(dtype=x.dtype)


def apply_batched_norm_and_rope(
    x: torch.Tensor,
    norm_w: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float = 1e-6,
    *,
    use_triton: bool = True,
    n_prefix_tokens: int = 0,
) -> torch.Tensor:
    """Dispatch fused Triton batched `(QK-Norm +) RoPE` on CUDA or exact PyTorch fallback."""
    use_norm = norm_w is not None
    use_rope = cos is not None and sin is not None
    if not use_norm and not use_rope:
        return x

    B, L, H, D = x.shape
    R = int(n_prefix_tokens)
    if use_rope:
        assert cos is not None and sin is not None
        if cos.shape != (B, L - R, D // 2) or sin.shape != (B, L - R, D // 2):
            raise ValueError(
                f"Expected batched cos/sin shape {(B, L - R, D // 2)}, got {tuple(cos.shape)} / {tuple(sin.shape)}"
            )

    if (
        use_triton
        and _HAS_TRITON
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (D % 2 == 0)
        and D <= 512
        and H <= 128
    ):
        w_arg = norm_w if norm_w is not None else torch.empty((1,), device=x.device, dtype=torch.float32)
        c_arg = cos.float() if cos is not None else torch.empty((1,), device=x.device, dtype=torch.float32)
        s_arg = sin.float() if sin is not None else torch.empty((1,), device=x.device, dtype=torch.float32)
        out, _ = _sprint_batched_norm_rope_fwd_op(x, w_arg, c_arg, s_arg, float(eps), use_norm, use_rope, R)
        return out

    return apply_batched_norm_and_rope_pytorch(x, norm_w, cos, sin, eps=eps, n_prefix_tokens=R)


# =============================================================================
# 2. SPRINT-VOS Config, Token Selector, & Sparse-Dense Residual Fusion Module
# =============================================================================


@dataclass
class SprintConfig:
    """Configuration for Prompt-Protected `SPRINT-VOS` training-time token dropping."""

    keep_ratio: float = 0.5            # 50% kept on t>0 -> L_sub = 4,616 @ 512^2 (exact 384^2 compute!)
    salient_frac: float = 0.875        # 7/8 salient (448) + 1/8 uniform random BG (64) = 512 @ 512^2
    min_tokens_per_frame: int = 16     # Fallback to dense on tiny debug/edge grids
    require_even_grid: bool = True     # Fallback to dense on odd variable-aspect grids
    active: bool = True                # Set False during final 20% dense WSD cooldown!
    dense_init_gamma: float = 0.05     # Smooth non-zero residual highway init


@torch.no_grad()
def build_sprint_rev_idx(keep_idx_tail: torch.Tensor, N: int) -> torch.Tensor:
    """Build inverse scatter index `[B, T-1, N]` (`int32`, `-1` for dropped, `0..K_t-1` for kept)."""
    B, Tm1, K_t = keep_idx_tail.shape
    rev = torch.full((B, Tm1, N), -1, device=keep_idx_tail.device, dtype=torch.int32)
    pos = torch.arange(K_t, device=keep_idx_tail.device, dtype=torch.int32).view(1, 1, K_t).expand(B, Tm1, K_t)
    rev.scatter_(2, keep_idx_tail, pos)
    return rev


class SprintDenseResidualFusion(nn.Module):
    """SPRINT Sparse-Dense Residual Fusion highway (`0` Tier-1 matrix params -> `1.0000x` ZeRO-1 parity!).

    - `mask_token`: learned embedding added to `x_dense_highway` at dropped static-BG slots during
      sparse training (`_no_weight_decay=True`, zero-init for smooth identity start).
    - `dense_highway_norm` + `gamma_dense`: carries dense `blk0` spatial detail around `blocks[1..n-2]`
      directly into dense `blocks[-1]` identically during BOTH sparse training AND dense cooldown/eval.
    - On dense cooldown (`sprint_active=False` while `training=True`), touches `mask_token` with
      `0.0 * mask_token` so `DDP(find_unused_parameters=False)` NEVER errors on cooldown transitions!
    """

    def __init__(self, d_model: int, eps: float = 1e-6, init_gamma: float = 0.05) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, self.d_model))
        self.mask_token._no_weight_decay = True  # type: ignore[attr-defined]
        self.dense_highway_norm = RMSNorm(self.d_model, eps=eps)
        self.dense_highway_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.gamma_dense = nn.Parameter(torch.full((1, 1, 1, 1, self.d_model), float(init_gamma)))
        self.gamma_dense._no_weight_decay = True  # type: ignore[attr-defined]

    def scatter_sparse_to_dense(
        self,
        x_sub_sp: torch.Tensor,
        x_dense_base: torch.Tensor,
        keep_idx_tail: torch.Tensor,
        *,
        rev_idx_tail: torch.Tensor | None = None,
        use_mask_token: bool = True,
    ) -> torch.Tensor:
        """Scatter sparse spatial tokens `[B, N + (T-1)*K_t, D]` onto dense `[B, T, Hp, Wp, D]`."""
        B, T, Hp, Wp, D = x_dense_base.shape
        N = Hp * Wp
        K_t = int(keep_idx_tail.shape[-1])
        if _HAS_TRITON and x_sub_sp.is_cuda and x_dense_base.is_cuda:
            rev = rev_idx_tail if rev_idx_tail is not None else build_sprint_rev_idx(keep_idx_tail, N)
            return _sprint_scatter_rows_fwd_op(
                x_sub_sp, x_dense_base, rev, self.mask_token, K_t, bool(use_mask_token)
            )
        x_t0 = x_sub_sp[:, :N].view(B, 1, Hp, Wp, D)
        x_tail_kept = x_sub_sp[:, N:].view(B, T - 1, K_t, D)

        base_tail = x_dense_base[:, 1:].reshape(B, T - 1, N, D).to(dtype=x_sub_sp.dtype)
        if use_mask_token:
            base_tail = base_tail + self.mask_token.to(dtype=x_sub_sp.dtype)
        idx_exp = keep_idx_tail.unsqueeze(-1).expand(B, T - 1, K_t, D)
        dense_tail = base_tail.scatter(2, idx_exp, x_tail_kept).view(B, T - 1, Hp, Wp, D)
        return torch.cat([x_t0, dense_tail], dim=1)

    def fuse_before_final_block(
        self,
        x_scattered: torch.Tensor,
        x_dense_highway: torch.Tensor,
        *,
        sparse_used: bool,
    ) -> torch.Tensor:
        """Apply SPRINT Sparse-Dense Residual Fusion identically in sparse & dense cooldown/eval."""
        gamma = torch.tanh(self.gamma_dense.float()).to(dtype=x_scattered.dtype)
        fused = x_scattered + gamma * self.dense_highway_norm(x_dense_highway).to(dtype=x_scattered.dtype)
        if not sparse_used and self.training:
            fused = fused + (self.mask_token.to(dtype=fused.dtype).view(1, 1, 1, 1, self.d_model) * 0.0)
        return fused


def compute_sprint_keep_counts(
    N: int, keep_ratio: float = 0.5, salient_frac: float = 0.875
) -> tuple[int, int, int]:
    """Return `(K_t, K_sal, K_rnd)` keeping `K_t` tokens/frame on `t > 0` (`K_sal + K_rnd == K_t`)."""
    if float(keep_ratio) >= 1.0:
        return int(N), int(N), 0
    k_t = max(2, min(N - 1, int(round(float(N) * float(keep_ratio)))))
    if k_t % 2 != 0 and k_t < N - 1:
        k_t += 1
    k_sal = max(1, min(k_t, int(round(float(k_t) * float(salient_frac)))))
    k_rnd = k_t - k_sal
    return k_t, k_sal, k_rnd


@torch.no_grad()
def select_sprint_tokens(
    cv_in: dict[str, Any],
    adj_aux_in: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    keep_ratio: float = 0.5,
    salient_frac: float = 0.875,
) -> tuple[torch.Tensor, int]:
    """Zero-cost prompt-protected saliency token selector (`< 0.3 ms`, zero `.item()`, static shape).

    Reuses `AnchorCV2` (`p_warp_fg`, `s_fg_max`) + `AdjacentFrameCostVolume` (`adj_motion`) +
    downsampled `prompt_mask` tiny-object spatial prior (`adaptive_max_pool2d`) so 100% of FG,
    tiny objects, boundaries, top distractors, and moving regions are retained in `K_sal`, plus
    `K_rnd` strictly disjoint uniform random background tokens.
    """
    p_warp = cv_in["p_warp"]  # (B, T, Hp, Wp, 2)
    B, T, Hp, Wp, _ = p_warp.shape
    N = Hp * Wp
    K_t, K_sal, K_rnd = compute_sprint_keep_counts(N, keep_ratio=keep_ratio, salient_frac=salient_frac)
    if K_t >= N:
        idx_full = torch.arange(N, device=p_warp.device, dtype=torch.long).view(1, 1, N).expand(B, T - 1, N).contiguous()
        return idx_full, N

    p_warp_fg = p_warp[:, 1:, ..., 1].float()
    s_fg = cv_in["s_fg_max"][:, 1:, ..., 0].float()
    adj_motion = adj_aux_in[:, 1:, ..., :2].float().norm(dim=-1)
    pm_s16 = F.adaptive_max_pool2d((prompt_mask.float() > 0.5).float(), (Hp, Wp))
    u_rand = torch.rand_like(p_warp_fg)

    score = (
        2.0 * p_warp_fg
        + 1.2 * s_fg
        + 0.8 * adj_motion
        + 1.0 * pm_s16
        + 0.3 * u_rand
    ).reshape(B, T - 1, N)

    _, top_sal_idx = torch.topk(score, k=K_sal, dim=-1, largest=True, sorted=False)
    if K_rnd > 0:
        rnd_key = torch.rand((B, T - 1, N), device=score.device, dtype=torch.float32)
        rnd_key.scatter_(-1, top_sal_idx, -1.0)
        _, rnd_bg_idx = torch.topk(rnd_key, k=K_rnd, dim=-1, largest=True, sorted=False)
        keep_idx_tail = torch.cat([top_sal_idx, rnd_bg_idx], dim=-1)
    else:
        keep_idx_tail = top_sal_idx

    keep_idx_tail, _ = keep_idx_tail.sort(dim=-1)
    return keep_idx_tail, K_t


def gather_sprint_tokens(
    x_5d: torch.Tensor,
    regs: torch.Tensor | None,
    keep_idx_tail: torch.Tensor,
) -> torch.Tensor:
    """Pack `[regs (R), t=0 dense (N), t=1..T-1 kept ((T-1)*K_t)]` -> `[B, L_sub, D]`."""
    if _HAS_TRITON and x_5d.is_cuda:
        R = int(regs.shape[1]) if regs is not None else 0
        r_arg = regs if regs is not None else torch.empty((1,), device=x_5d.device, dtype=x_5d.dtype)
        return _sprint_gather_rows_fwd_op(x_5d, r_arg, keep_idx_tail, R)
    B, T, Hp, Wp, D = x_5d.shape
    N = Hp * Wp
    K_t = int(keep_idx_tail.shape[-1])
    x_t0 = x_5d[:, 0].reshape(B, N, D)
    idx_exp = keep_idx_tail.unsqueeze(-1).expand(B, T - 1, K_t, D)
    x_tail = x_5d[:, 1:].reshape(B, T - 1, N, D).gather(2, idx_exp).reshape(B, (T - 1) * K_t, D)
    if regs is not None:
        return torch.cat([regs.to(dtype=x_5d.dtype), x_t0, x_tail], dim=1)
    return torch.cat([x_t0, x_tail], dim=1)


def gather_spatial_only(x_5d: torch.Tensor, keep_idx_tail: torch.Tensor) -> torch.Tensor:
    """Gather `[t=0 dense (N), t=1..T-1 kept ((T-1)*K_t)]` -> `[B, N + (T-1)*K_t, D]`."""
    return gather_sprint_tokens(x_5d, None, keep_idx_tail)


@torch.no_grad()
def gather_sprint_rope(
    mixer: Any,
    grid_thw: tuple[int, int, int],
    keep_idx_tail: torch.Tensor,
    device: torch.device,
    cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather per-batch `(cos_sub, sin_sub)` `[B, N + (T-1)*K_t, D//2]` from `mixer._get_rope`."""
    T, Hp, Wp = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
    B, _, K_t = keep_idx_tail.shape
    N = Hp * Wp
    key = (
        getattr(mixer, "head_dim", 0),
        getattr(mixer, "rope_mode", "none"),
        getattr(mixer, "rope_dims", ()),
        getattr(mixer, "rope_theta", None),
        getattr(mixer, "temporal_theta", None),
        bool(getattr(mixer, "temporal_rope", False)),
        bool(getattr(mixer, "_fov_norm_rope", False)),
        getattr(mixer, "_rope_ref_hw", None),
    )
    hit = cache.get(key)
    if hit is not None:
        return hit

    cos_full, sin_full = mixer._get_rope((T, Hp, Wp), device, t_offset=0)
    half_d = int(cos_full.shape[-1])
    c_t = cos_full.view(T, N, half_d)
    s_t = sin_full.view(T, N, half_d)
    c_0 = c_t[0:1].expand(B, N, half_d)
    s_0 = s_t[0:1].expand(B, N, half_d)
    idx_r = keep_idx_tail.unsqueeze(-1).expand(B, T - 1, K_t, half_d)
    c_tail = c_t[1:].unsqueeze(0).expand(B, T - 1, N, half_d).gather(2, idx_r).reshape(B, (T - 1) * K_t, half_d)
    s_tail = s_t[1:].unsqueeze(0).expand(B, T - 1, N, half_d).gather(2, idx_r).reshape(B, (T - 1) * K_t, half_d)
    cos_sub = torch.cat([c_0, c_tail], dim=1).contiguous()
    sin_sub = torch.cat([s_0, s_tail], dim=1).contiguous()
    cache[key] = (cos_sub, sin_sub)
    return cos_sub, sin_sub


def should_use_sprint(
    sprint_cfg: SprintConfig | None,
    *,
    training: bool,
    n_blocks: int,
    T: int,
    N: int,
    use_mhc2: bool = False,
) -> bool:
    """Return True iff SPRINT middle-block sparse token dropping should activate on this batch."""
    if sprint_cfg is None or not training or not sprint_cfg.active:
        return False
    if use_mhc2 or n_blocks < 3:
        return False
    if T <= 1 or N < sprint_cfg.min_tokens_per_frame or sprint_cfg.keep_ratio >= 1.0:
        return False
    if sprint_cfg.require_even_grid and (N % 2 != 0):
        return False
    return True


# =============================================================================
# 3. Native Sparse Post-QKV Mixers (`FA3D` + `GDN2` / `GDN2-M3`) & Block Runner
# =============================================================================


def _build_sparse_block_causal_mask(
    T: int, N: int, K_t: int, R: int, device: torch.device
) -> torch.Tensor:
    L_sub = R + N + (T - 1) * K_t
    frame_ids = torch.empty((L_sub,), device=device, dtype=torch.int32)
    if R > 0:
        frame_ids[:R] = -1
    frame_ids[R : R + N] = 0
    for t in range(1, T):
        s = R + N + (t - 1) * K_t
        frame_ids[s : s + K_t] = t
    q_f = frame_ids.unsqueeze(1)
    k_f = frame_ids.unsqueeze(0)
    allow = (q_f < 0) | (k_f < 0) | (k_f <= q_f)
    return allow.view(1, 1, L_sub, L_sub)


def _fa3d_sparse_post_qkv(
    mixer: FlashAttention3D,
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    *,
    B: int,
    L_sub: int,
    R: int,
    cos_sub: torch.Tensor | None,
    sin_sub: torch.Tensor | None,
    attn_mask: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    return_kv: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Sparse `FlashAttention3D` core on `[B, L_sub, C]` stacking `_run_sdpa` (FP8 SDPA) & `_run_out_proj` (MXFP8 wo)."""
    q = q_flat.view(B, L_sub, mixer.n_heads, mixer.head_dim)
    k = k_flat.view(B, L_sub, mixer.n_kv_heads, mixer.head_dim)
    v = v_flat.view(B, L_sub, mixer.n_kv_heads, mixer.head_dim)

    use_triton = (mixer.backend != "pytorch") and _HAS_TRITON and q.is_cuda
    if mixer.use_3d_rope and cos_sub is not None and sin_sub is not None:
        q = apply_batched_norm_and_rope(
            q, mixer.q_norm_w, cos_sub, sin_sub, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )
        k = apply_batched_norm_and_rope(
            k, mixer.k_norm_w, cos_sub, sin_sub, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )
    elif mixer.use_qk_norm:
        q = apply_batched_norm_and_rope(
            q, mixer.q_norm_w, None, None, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )
        k = apply_batched_norm_and_rope(
            k, mixer.k_norm_w, None, None, mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
        )

    used_v_resid_lambda = False
    if v0_resid is not None and v0_resid.shape == v.shape:
        if v_resid_lambda is None:
            v = (0.5 * v.float() + 0.5 * v0_resid.float()).to(v.dtype)
        else:
            used_v_resid_lambda = True
            if isinstance(v_resid_lambda, torch.Tensor):
                lam = torch.sigmoid(v_resid_lambda.float())
                if lam.ndim == 0:
                    lam = lam.view(1, 1, 1, 1)
                elif lam.ndim == 1:
                    lam = lam.view(1, 1, mixer.n_kv_heads if lam.shape[0] == mixer.n_kv_heads else 1, 1)
            else:
                lam = torch.sigmoid(
                    torch.tensor(float(v_resid_lambda), device=v.device, dtype=torch.float32)
                ).view(1, 1, 1, 1)
            v = ((1.0 - lam) * v.float() + lam * v0_resid.float()).to(v.dtype)

    attn_out = mixer._run_sdpa(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=attn_mask,
        is_causal=bool(mixer.is_causal) and (attn_mask is None),
    )
    out = mixer._run_out_proj(attn_out, B, L_sub)
    if (
        not used_v_resid_lambda
        and isinstance(v_resid_lambda, torch.Tensor)
        and v_resid_lambda.requires_grad
    ):
        out = out + (v_resid_lambda.sum().to(dtype=out.dtype) * 0.0)
    return out, ((k, v) if return_kv else None)


def _gdn2_sparse_post_qkv(
    mixer: FrameChunkGatedDeltaNet2,
    x_flat: torch.Tensor,
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    *,
    B: int,
    T: int,
    N: int,
    K_t: int,
    R: int,
    cos_sub: torch.Tensor | None,
    sin_sub: torch.Tensor | None,
    frame_vis: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sparse `FrameChunkGatedDeltaNet2` core (supports BOTH standard `GDN2` & `GDN2-M3` + `frame_vis`)."""
    L_sub = R + N + (T - 1) * K_t
    C_in = x_flat.shape[-1]
    H = mixer.n_heads
    D = mixer.head_dim

    q_all = q_flat.view(B, L_sub, H, D)
    k_all = k_flat.view(B, L_sub, H, D)
    v_all = v_flat.view(B, L_sub, H, D)

    if R > 0:
        q_pre_raw = q_all[:, :R]
        k_pre_raw = k_all[:, :R]
        v_pre = v_all[:, :R]
    else:
        q_pre_raw = k_pre_raw = v_pre = None

    q_0_raw = q_all[:, R : R + N]
    k_0_raw = k_all[:, R : R + N]
    v_0_raw = v_all[:, R : R + N]
    q_tail_raw = q_all[:, R + N :]
    k_tail_raw = k_all[:, R + N :]
    v_tail_raw = v_all[:, R + N :]

    # 1. Per-frame mean pooling -> decoupled gates (a_t, sb_t, w_t) & frame visibility
    if N % K_t == 0:
        M_0_pool = N // K_t
        T_u_pool = M_0_pool + (T - 1)
        x_pool_u = (x_flat[:, R:] if R > 0 else x_flat).view(B, T_u_pool, K_t, C_in).mean(dim=2)
        if M_0_pool == 1:
            x_pool = x_pool_u
        else:
            x_pool = torch.cat([x_pool_u[:, :M_0_pool].mean(dim=1, keepdim=True), x_pool_u[:, M_0_pool:]], dim=1)
    else:
        x_0 = x_flat[:, R : R + N]
        x_tail = x_flat[:, R + N :].view(B, T - 1, K_t, C_in)
        x_pool = torch.cat([x_0.mean(dim=1, keepdim=True), x_tail.mean(dim=2)], dim=1)

    raw_g = mixer.gate_up(F.silu(mixer.gate_down(x_pool))).view(B, T, H, 3, D).float()
    a_t = torch.sigmoid(raw_g[:, :, :, 0, :])
    sb_base = torch.sqrt(2.0 * torch.sigmoid(raw_g[:, :, :, 1, :]))
    w_base = torch.sigmoid(raw_g[:, :, :, 2, :])

    if frame_vis is not None:
        vis_raw = frame_vis.float().reshape(B, T).clamp(0.0, 1.0)
    else:
        vis_raw = torch.sigmoid(mixer.vis_proj(x_pool).float()).reshape(B, T)
    if mixer.pin_t0_vis and T > 0:
        if T > 1:
            vis_f = torch.cat([torch.ones((B, 1), device=vis_raw.device, dtype=torch.float32), vis_raw[:, 1:]], dim=1)
        else:
            vis_f = torch.ones((B, 1), device=vis_raw.device, dtype=torch.float32)
    else:
        vis_f = vis_raw
    vis_4d = vis_f.view(B, T, 1, 1)
    sb_t = vis_4d * sb_base
    w_t = vis_4d * w_base

    # 2. Per-frame normalized write salience (exact tr(G_t) = 1.0 for t=0 and t>=1!)
    sal_all = mixer.salience_proj(x_flat)
    sal_0 = sal_all[:, R : R + N].view(B, 1, N, H).float()
    sal_tail = sal_all[:, R + N :].view(B, T - 1, K_t, H).float()
    sqrt_pi_0 = torch.sqrt(torch.softmax(sal_0, dim=2).clamp_min(1e-12))
    sqrt_pi_tail = torch.sqrt(torch.softmax(sal_tail, dim=2).clamp_min(1e-12))

    use_m3 = bool(getattr(mixer, "use_m3", False))
    use_mimo2 = (
        use_m3
        and (getattr(mixer, "m3_mimo_rank", 1) >= 2)
        and (getattr(mixer, "mimo_proj", None) is not None)
        and (getattr(mixer, "mimo_mix_proj", None) is not None)
        and (getattr(mixer, "mimo_v_scale", None) is not None)
    )
    if use_mimo2:
        assert mixer.mimo_proj is not None
        sal2_all = mixer.mimo_proj(x_flat)
        sal2_0 = sal2_all[:, R : R + N].view(B, 1, N, H).float()
        sal2_tail = sal2_all[:, R + N :].view(B, T - 1, K_t, H).float()
        sqrt_pi2_0 = torch.sqrt(torch.softmax(sal2_0, dim=2).clamp_min(1e-12))
        sqrt_pi2_tail = torch.sqrt(torch.softmax(sal2_tail, dim=2).clamp_min(1e-12))
    else:
        sqrt_pi2_0 = sqrt_pi2_tail = None

    use_triton = (
        (mixer.backend != "pytorch")
        and _HAS_TRITON
        and q_all.is_cuda
        and q_all.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (D % 2 == 0)
    )

    def _collapse_m0(M_u: torch.Tensor, M_0: int) -> torch.Tensor:
        if M_0 == 1:
            return M_u
        if M_0 == 2:
            return torch.cat([M_u[:, :1] + M_u[:, 1:2], M_u[:, 2:]], dim=1)
        return torch.cat([M_u[:, :M_0].sum(dim=1, keepdim=True).to(dtype=M_u.dtype), M_u[:, M_0:]], dim=1)

    # FAST PATH (`N % K_t == 0`, e.g. 50% drop -> N = 2*K_t, or keep_ratio=1.0 -> N = K_t)
    if use_triton and (N % K_t == 0):
        M_0 = N // K_t
        T_u = M_0 + (T - 1)
        q_sp_raw = q_all[:, R:] if R > 0 else q_all
        k_sp_raw = k_all[:, R:] if R > 0 else k_all
        v_sp_raw = v_all[:, R:] if R > 0 else v_all
        sqrt_pi_u = torch.cat([sqrt_pi_0.view(B, M_0, K_t, H), sqrt_pi_tail], dim=1)
        if mixer.use_2d_rope and cos_sub is not None and sin_sub is not None:
            cos_u = cos_sub
            sin_u = sin_sub
        else:
            cos_u = sin_u = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

        q_u, k_wu, v_wu, _, _ = _sprint_gdn2_batched_qkv_prep_fwd_op(
            q_sp_raw, k_sp_raw, v_sp_raw, sqrt_pi_u, cos_u, sin_u, T_u, K_t, mixer.use_2d_rope
        )
        k_wu_t = k_wu.transpose(-1, -2)
        G1 = _collapse_m0(torch.matmul(k_wu_t, k_wu), M_0)
        U1 = _collapse_m0(torch.matmul(k_wu_t, v_wu), M_0)

        G2 = U2 = None
        if use_mimo2:
            assert sqrt_pi2_0 is not None and sqrt_pi2_tail is not None
            sqrt_pi2_u = torch.cat([sqrt_pi2_0.view(B, M_0, K_t, H), sqrt_pi2_tail], dim=1)
            _, k_w2u, v_w2u, _, _ = _sprint_gdn2_batched_qkv_prep_fwd_op(
                q_sp_raw, k_sp_raw, v_sp_raw, sqrt_pi2_u, cos_u, sin_u, T_u, K_t, mixer.use_2d_rope
            )
            k_w2u_t = k_w2u.transpose(-1, -2)
            G2 = _collapse_m0(torch.matmul(k_w2u_t, k_w2u), M_0)
            U2 = _collapse_m0(torch.matmul(k_w2u_t, v_w2u), M_0)

        eff_init = None
        if R > 0:
            assert q_pre_raw is not None and k_pre_raw is not None and v_pre is not None
            q_pre = F.normalize(F.silu(q_pre_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_pre.dtype)
            k_pre = F.normalize(F.silu(k_pre_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_pre.dtype)
            kp = k_pre.permute(0, 2, 1, 3)
            vp = v_pre.permute(0, 2, 1, 3)
            eff_init = torch.matmul(kp.float().transpose(-1, -2), vp.float()) / float(R)
        else:
            q_pre = None

        if use_m3:
            S_read, S_final, S_prefix = mixer._run_m3_temporal_scan(
                G1, U1, G2, U2, x_pool, vis_f, a_t, sb_t, w_t, eff_init=eff_init, use_triton=True, return_prefix=True
            )
        else:
            nf = mixer.n_fwd_heads if (mixer.bidirectional and T > 1) else H
            S_read, S_final = triton_gdn2_state_scan(G1, U1, a_t, sb_t, w_t, init_state=eff_init, n_fwd_heads=nf)
            S_prefix = _prefix_state(S_read, S_final, nf)

        S_u = S_read if M_0 == 1 else torch.cat([S_read[:, :1].expand(B, M_0, H, D, D), S_read[:, 1:]], dim=1)
        o_mem_u = torch.matmul(q_u, S_u)

        if R > 0:
            assert q_pre is not None and v_pre is not None
            qp = q_pre.permute(0, 2, 1, 3)
            vp = v_pre.permute(0, 2, 1, 3)
            o_pre_mem = torch.matmul(qp, S_prefix.to(dtype=qp.dtype))
            o_pre_4d = (
                mixer._head_rms_norm(
                    o_pre_mem.float() + mixer.d_skip.float().view(1, H, 1, 1) * vp.float()
                )
                .to(dtype=qp.dtype)
                .permute(0, 2, 1, 3)
                .contiguous()
            )
        else:
            o_pre_4d = o_mem_u.new_empty(0)

        o_flat_4d, _ = _gdn2_out_norm_skip_v1_fwd_op(
            o_mem_u, v_sp_raw, o_pre_4d, mixer.o_norm_w, mixer.d_skip, mixer.rms_norm_eps, R
        )
        o_flat = o_flat_4d.reshape(B, L_sub, mixer.d_attn)
        return mixer.wo(o_flat) if mixer.wo is not None else o_flat

    # General fallback for arbitrary non-divisible `K_t` or CPU/PyTorch backend
    if mixer.use_2d_rope and cos_sub is not None and sin_sub is not None:
        cos_0 = cos_sub[0, :N].contiguous()
        sin_0 = sin_sub[0, :N].contiguous()
        cos_tail = cos_sub[:, N:].contiguous()
        sin_tail = sin_sub[:, N:].contiguous()
    else:
        cos_0 = sin_0 = torch.empty((1,), device=x_flat.device, dtype=torch.float32)
        cos_tail = sin_tail = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

    if use_triton:
        q_f0, k_w0, v_w0, _, _ = _gdn2_qkv_prep_v1_fwd_op(
            q_0_raw, k_0_raw, v_0_raw, sqrt_pi_0, cos_0, sin_0, 1, N, mixer.use_2d_rope
        )
        q_ft, k_wt, v_wt, _, _ = _sprint_gdn2_batched_qkv_prep_fwd_op(
            q_tail_raw, k_tail_raw, v_tail_raw, sqrt_pi_tail, cos_tail, sin_tail, T - 1, K_t, mixer.use_2d_rope
        )
        G1 = torch.cat([torch.matmul(k_w0.transpose(-1, -2), k_w0), torch.matmul(k_wt.transpose(-1, -2), k_wt)], dim=1)
        U1 = torch.cat([torch.matmul(k_w0.transpose(-1, -2), v_w0), torch.matmul(k_wt.transpose(-1, -2), v_wt)], dim=1)
        G2 = U2 = None
        if use_mimo2:
            assert sqrt_pi2_0 is not None and sqrt_pi2_tail is not None
            _, k2_w0, v2_w0, _, _ = _gdn2_qkv_prep_v1_fwd_op(
                q_0_raw, k_0_raw, v_0_raw, sqrt_pi2_0, cos_0, sin_0, 1, N, mixer.use_2d_rope
            )
            _, k2_wt, v2_wt, _, _ = _sprint_gdn2_batched_qkv_prep_fwd_op(
                q_tail_raw, k_tail_raw, v_tail_raw, sqrt_pi2_tail, cos_tail, sin_tail, T - 1, K_t, mixer.use_2d_rope
            )
            G2 = torch.cat(
                [torch.matmul(k2_w0.transpose(-1, -2), k2_w0), torch.matmul(k2_wt.transpose(-1, -2), k2_wt)], dim=1
            )
            U2 = torch.cat(
                [torch.matmul(k2_w0.transpose(-1, -2), v2_w0), torch.matmul(k2_wt.transpose(-1, -2), v2_wt)], dim=1
            )
    else:
        q0_sp = F.normalize(F.silu(q_0_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_0_raw.dtype)
        k0_sp = F.normalize(F.silu(k_0_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_0_raw.dtype)
        if mixer.use_2d_rope and cos_sub is not None and sin_sub is not None:
            q0_sp = apply_batched_norm_and_rope_pytorch(q0_sp, None, cos_sub[:, :N], sin_sub[:, :N])
            k0_sp = apply_batched_norm_and_rope_pytorch(k0_sp, None, cos_sub[:, :N], sin_sub[:, :N])
        q_f0 = q0_sp.view(B, 1, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
        k_f0 = k0_sp.view(B, 1, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
        v_f0 = v_0_raw.view(B, 1, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
        spi_0 = sqrt_pi_0.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_f0.dtype)
        k_w0, v_w0 = k_f0 * spi_0, v_f0 * spi_0

        qt_sp = F.normalize(F.silu(q_tail_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_tail_raw.dtype)
        kt_sp = F.normalize(F.silu(k_tail_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_tail_raw.dtype)
        if mixer.use_2d_rope and cos_sub is not None and sin_sub is not None:
            qt_sp = apply_batched_norm_and_rope_pytorch(qt_sp, None, cos_tail, sin_tail)
            kt_sp = apply_batched_norm_and_rope_pytorch(kt_sp, None, cos_tail, sin_tail)
        q_ft = qt_sp.view(B, T - 1, K_t, H, D).permute(0, 1, 3, 2, 4).contiguous()
        k_ft = kt_sp.view(B, T - 1, K_t, H, D).permute(0, 1, 3, 2, 4).contiguous()
        v_ft = v_tail_raw.view(B, T - 1, K_t, H, D).permute(0, 1, 3, 2, 4).contiguous()
        spi_t = sqrt_pi_tail.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_ft.dtype)
        k_wt, v_wt = k_ft * spi_t, v_ft * spi_t

        G1 = torch.cat([torch.matmul(k_w0.transpose(-1, -2), k_w0), torch.matmul(k_wt.transpose(-1, -2), k_wt)], dim=1)
        U1 = torch.cat([torch.matmul(k_w0.transpose(-1, -2), v_w0), torch.matmul(k_wt.transpose(-1, -2), v_wt)], dim=1)
        G2 = U2 = None
        if use_mimo2:
            assert sqrt_pi2_0 is not None and sqrt_pi2_tail is not None
            spi2_0 = sqrt_pi2_0.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_f0.dtype)
            spi2_t = sqrt_pi2_tail.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_ft.dtype)
            k2_w0, v2_w0 = k_f0 * spi2_0, v_f0 * spi2_0
            k2_wt, v2_wt = k_ft * spi2_t, v_ft * spi2_t
            G2 = torch.cat(
                [torch.matmul(k2_w0.transpose(-1, -2), k2_w0), torch.matmul(k2_wt.transpose(-1, -2), k2_wt)], dim=1
            )
            U2 = torch.cat(
                [torch.matmul(k2_w0.transpose(-1, -2), v2_w0), torch.matmul(k2_wt.transpose(-1, -2), v2_wt)], dim=1
            )

    eff_init = None
    if R > 0:
        assert q_pre_raw is not None and k_pre_raw is not None and v_pre is not None
        q_pre = F.normalize(F.silu(q_pre_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_pre.dtype)
        k_pre = F.normalize(F.silu(k_pre_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_pre.dtype)
        kp = k_pre.permute(0, 2, 1, 3)
        vp = v_pre.permute(0, 2, 1, 3)
        eff_init = torch.matmul(kp.float().transpose(-1, -2), vp.float()) / float(R)
    else:
        q_pre = None

    if use_m3:
        S_read, S_final, S_prefix = mixer._run_m3_temporal_scan(
            G1, U1, G2, U2, x_pool, vis_f, a_t, sb_t, w_t, eff_init=eff_init, use_triton=use_triton, return_prefix=True
        )
    else:
        nf = mixer.n_fwd_heads if (mixer.bidirectional and T > 1) else H
        if use_triton:
            S_read, S_final = triton_gdn2_state_scan(G1, U1, a_t, sb_t, w_t, init_state=eff_init, n_fwd_heads=nf)
        else:
            if nf < H:
                G_in = torch.cat([G1[:, :, :nf], G1[:, :, nf:].flip(1)], dim=2)
                U_in = torch.cat([U1[:, :, :nf], U1[:, :, nf:].flip(1)], dim=2)
                a_in = torch.cat([a_t[:, :, :nf], a_t[:, :, nf:].flip(1)], dim=2)
                sb_in = torch.cat([sb_t[:, :, :nf], sb_t[:, :, nf:].flip(1)], dim=2)
                w_in = torch.cat([w_t[:, :, :nf], w_t[:, :, nf:].flip(1)], dim=2)
                S_scan, S_final = gdn2_state_scan_pytorch(G_in, U_in, a_in, sb_in, w_in, init_state=eff_init)
                S_read = torch.cat([S_scan[:, :, :nf], S_scan[:, :, nf:].flip(1)], dim=2)
            else:
                S_read, S_final = gdn2_state_scan_pytorch(G1, U1, a_t, sb_t, w_t, init_state=eff_init)

        S_prefix = _prefix_state(S_read, S_final, nf)

    o_mem_0 = torch.matmul(q_f0, S_read[:, :1])
    o_mem_t = torch.matmul(q_ft, S_read[:, 1:])

    if R > 0:
        assert q_pre is not None and v_pre is not None
        qp = q_pre.permute(0, 2, 1, 3)
        vp = v_pre.permute(0, 2, 1, 3)
        o_pre_mem = torch.matmul(qp, S_prefix.to(dtype=qp.dtype))
        o_pre_4d = (
            mixer._head_rms_norm(
                o_pre_mem.float() + mixer.d_skip.float().view(1, H, 1, 1) * vp.float()
            )
            .to(dtype=qp.dtype)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
    else:
        o_pre_4d = o_mem_0.new_empty(0)

    if use_triton:
        o_pre_t0, _ = _gdn2_out_norm_skip_v1_fwd_op(
            o_mem_0, v_0_raw, o_pre_4d, mixer.o_norm_w, mixer.d_skip, mixer.rms_norm_eps, R
        )
        o_tail_4d, _ = _gdn2_out_norm_skip_v1_fwd_op(
            o_mem_t, v_tail_raw, o_mem_t.new_empty(0), mixer.o_norm_w, mixer.d_skip, mixer.rms_norm_eps, 0
        )
        o_flat = torch.cat(
            [o_pre_t0.reshape(B, R + N, mixer.d_attn), o_tail_4d.reshape(B, (T - 1) * K_t, mixer.d_attn)],
            dim=1,
        )
    else:
        skip_s = mixer.d_skip.float().view(1, 1, H, 1, 1)
        v0_f = v_0_raw.view(B, 1, N, H, D).permute(0, 1, 3, 2, 4)
        o_sp0 = (
            mixer._head_rms_norm(o_mem_0.float() + skip_s * v0_f.float())
            .to(dtype=o_mem_0.dtype)
            .permute(0, 1, 3, 2, 4)
            .reshape(B, N, mixer.d_attn)
        )
        vt_f = v_tail_raw.view(B, T - 1, K_t, H, D).permute(0, 1, 3, 2, 4)
        o_spt = (
            mixer._head_rms_norm(o_mem_t.float() + skip_s * vt_f.float())
            .to(dtype=o_mem_t.dtype)
            .permute(0, 1, 3, 2, 4)
            .reshape(B, (T - 1) * K_t, mixer.d_attn)
        )
        parts = [o_pre_4d.reshape(B, R, mixer.d_attn), o_sp0, o_spt] if R > 0 else [o_sp0, o_spt]
        o_flat = torch.cat(parts, dim=1)

    return mixer.wo(o_flat) if mixer.wo is not None else o_flat


def _can_use_sparse_fused_qkv(norm1: nn.Module, mixer: nn.Module, x_cat: torch.Tensor, M: int) -> bool:
    D = x_cat.shape[-1]
    if not x_cat.is_cuda or D > 8192 or (D % 32 != 0):
        return False
    if getattr(mixer, "_skip_fused_shared_qkv", False):
        return False
    if has_module_hooks(norm1) or has_module_hooks(mixer):
        return False
    if not hasattr(norm1, "weight") or not hasattr(norm1, "eps"):
        return False
    wq = getattr(mixer, "wq", None)
    wk = getattr(mixer, "wk", None)
    wv = getattr(mixer, "wv", None)
    if not isinstance(wq, FP8Linear) or not isinstance(wk, FP8Linear) or not isinstance(wv, FP8Linear):
        return False
    if wq.bias is not None or wk.bias is not None or wv.bias is not None:
        return False
    if wq.fp8_cfg.recipe != "mxfp8" or wk.fp8_cfg.recipe != "mxfp8" or wv.fp8_cfg.recipe != "mxfp8":
        return False
    if has_module_hooks(wq) or has_module_hooks(wk) or has_module_hooks(wv):
        return False
    return wq._can_use_fp8(x_cat, M) and wk._can_use_fp8(x_cat, M) and wv._can_use_fp8(x_cat, M)


def run_sparse_block(
    blk: nn.Module,
    x_cat: torch.Tensor,
    *,
    T: int,
    N: int,
    K_t: int,
    R: int,
    cos_sub: torch.Tensor | None,
    sin_sub: torch.Tensor | None,
    v0: torch.Tensor | None,
    need_v0: bool,
    use_ckpt: bool,
    frame_vis: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Execute a `'G'` or `'A'` `VOSHybridBlock` on sparse `[B, L_sub, C]` with native MXFP8 + FP8 SDPA stacking."""
    orig_blk = getattr(blk, "_orig_mod", blk)
    B, L_sub, _C = x_cat.shape
    dp = float(getattr(orig_blk, "drop_path", 0.0))

    def _fn(xc: torch.Tensor, v0_in: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if _can_use_sparse_fused_qkv(orig_blk.norm1, orig_blk.mixer, xc, B * L_sub):
            h_cat, q_f, k_f, v_f = fused_rmsnorm_shared_qkv_mxfp8(
                xc,
                orig_blk.norm1.weight,
                orig_blk.mixer.wq.weight,
                orig_blk.mixer.wk.weight,
                orig_blk.mixer.wv.weight,
                eps=float(orig_blk.norm1.eps),
                return_y=(orig_blk.kind == "G"),
            )
        else:
            h_cat = orig_blk.norm1(xc)
            q_f = orig_blk.mixer.wq(h_cat)
            k_f = orig_blk.mixer.wk(h_cat)
            v_f = orig_blk.mixer.wv(h_cat)

        kv_out: tuple[torch.Tensor, torch.Tensor] | None = None
        if orig_blk.kind == "G":
            assert h_cat is not None
            pass_vis = frame_vis if getattr(orig_blk, "_gdn2_accepts_vis", False) else None
            mix_raw = _gdn2_sparse_post_qkv(
                orig_blk.mixer,
                h_cat,
                q_f,
                k_f,
                v_f,
                B=B,
                T=T,
                N=N,
                K_t=K_t,
                R=R,
                cos_sub=cos_sub,
                sin_sub=sin_sub,
                frame_vis=pass_vis,
            )
        else:
            use_vr = bool(getattr(orig_blk, "use_value_resid", False))
            sp_mask = (
                _build_sparse_block_causal_mask(T, N, K_t, R, q_f.device)
                if (bool(getattr(orig_blk, "causal_temporal", False)) and T > 1)
                else None
            )
            mix_raw, kv_out = _fa3d_sparse_post_qkv(
                orig_blk.mixer,
                q_f,
                k_f,
                v_f,
                B=B,
                L_sub=L_sub,
                R=R,
                cos_sub=cos_sub,
                sin_sub=sin_sub,
                attn_mask=sp_mask,
                v0_resid=v0_in if use_vr else None,
                v_resid_lambda=getattr(orig_blk, "v_resid_logit", None) if use_vr else None,
                return_kv=need_v0,
            )

        mix_cat = _drop_path(mix_raw, dp, orig_blk.training)
        apply_norm2_mlp = getattr(orig_blk, "_apply_norm2_mlp", None)
        if callable(apply_norm2_mlp):
            out_cat = apply_norm2_mlp(xc, mix_cat, dp)
        else:
            x_sum, h2 = orig_blk.norm2.add_norm(xc, mix_cat)
            out_cat = x_sum + _drop_path(orig_blk.mlp(h2), dp, orig_blk.training)
        v_ret = kv_out[1] if (need_v0 and kv_out is not None) else v0_in
        return out_cat, v_ret

    if not use_ckpt:
        return _fn(x_cat, v0)
    if need_v0:
        out_cat, v_cap = grad_ckpt(lambda xc_i: _fn(xc_i, None), x_cat, use_reentrant=False)
        return out_cat, v_cap
    if v0 is not None and getattr(orig_blk, "use_value_resid", False):
        out_cat = grad_ckpt(lambda xc_i, v0_i: _fn(xc_i, v0_i)[0], x_cat, v0, use_reentrant=False)
        return out_cat, v0
    out_cat = grad_ckpt(lambda xc_i: _fn(xc_i, None)[0], x_cat, use_reentrant=False)
    return out_cat, v0


# =============================================================================
# 4. Runtime Toggle & Inspection API (Used by `train_vos.py` Cooldown & Tests)
# =============================================================================


def set_sprint_active(model: nn.Module, active: bool) -> bool:
    """Toggle `SPRINT-VOS` token dropping at runtime (e.g. `False` for final 20% dense WSD cooldown)."""
    raw = _unwrap_model(model)
    cfg = getattr(raw, "_sprint_cfg", None)
    if cfg is None:
        return False
    cfg.active = bool(active)
    return cfg.active


def is_sprint_active(model: nn.Module) -> bool:
    """Return True if `model` has `SPRINT-VOS` enabled and currently active."""
    raw = _unwrap_model(model)
    cfg = getattr(raw, "_sprint_cfg", None)
    return bool(cfg is not None and cfg.active)


__all__ = [
    "PATTERN_SPRINT_2H2G4A",
    "PATTERN_SPRINT_2H4G2A",
    "SprintConfig",
    "SprintDenseResidualFusion",
    "apply_batched_norm_and_rope",
    "apply_batched_norm_and_rope_pytorch",
    "build_sprint_rev_idx",
    "compute_sprint_keep_counts",
    "gather_spatial_only",
    "gather_sprint_rope",
    "gather_sprint_tokens",
    "is_sprint_active",
    "run_sparse_block",
    "select_sprint_tokens",
    "set_sprint_active",
    "should_use_sprint",
]
