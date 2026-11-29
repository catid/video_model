"""B300-optimized 3D FlashAttention & Memory Cross-Attention with 3D-RoPE and QK-Norm.

Designed as the exact companion block to `HyenaND3D` for hybrid ~400M Video Object
Segmentation (VOS) architectures on 8x NVIDIA B300 (`sm_103`):

  - Separate 2D `nn.Linear` projections (`wq, wk, wv, wo`, bias=False) matching
    `HyenaND3D` shape buckets and K-FAC forward/backward hook contracts.
  - B300-aligned `head_dim=128` default with asymmetric even 3D-RoPE `(d_T, d_H, d_W)`
    (e.g., `(32, 48, 48)` for `head_dim=128`, `(16, 24, 24)` for `head_dim=64`, or
    equal `(D/3, D/3, D/3)` when `head_dim % 6 == 0`).
  - Per-head RMSNorm QK-Norm fused directly with 3D-RoPE in a single B300 Triton
    kernel (`second_opt::vos_qk_norm_rope_3d_fwd/bwd`), with exact PyTorch fallback.
  - Native B300 Flash / cuDNN SDPA (`F.scaled_dot_product_attention`, `enable_gqa`).
  - `MemoryCrossAttention3D` for SAM2 / Cutie-style streaming memory-bank architectures
    (supports arbitrary query & memory 3D coordinate grids with temporal frame offsets).
"""

from __future__ import annotations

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


# =============================================================================
# 3D Axial RoPE Helpers (Asymmetric Even Split Supporting head_dim=128)
# =============================================================================


def resolve_3d_rope_dims(
    head_dim: int,
    rope_dims: tuple[int, int, int] | None = None,
    *,
    rope_mode: str = "3d",
) -> tuple[int, int, int]:
    """Choose even `(d_T, d_H, d_W)` summing to `head_dim`.

    - ``rope_mode="3d"``: `(32, 48, 48)` for 128, `(16, 24, 24)` for 64, `(D/3, D/3, D/3)` when `D % 6 == 0`.
    - ``rope_mode="2d_spatial"``: `(0, D/2, D/2)` (e.g. `(0, 64, 64)` for 128) — exact 2D-Spatial-RoPE
      + shift-invariant Temporal-NoPE across arbitrary temporal strides/lengths!
    """
    if rope_dims is not None:
        dt, dh, dw = (int(rope_dims[0]), int(rope_dims[1]), int(rope_dims[2]))
        if dt + dh + dw != head_dim or any(d < 0 or d % 2 != 0 for d in (dt, dh, dw)) or (dh == 0 and dw == 0):
            raise ValueError(
                f"rope_dims={rope_dims} must be 3 non-negative even ints summing to head_dim={head_dim}"
            )
        return (dt, dh, dw)
    if head_dim % 2 != 0 or head_dim < 4:
        raise ValueError(f"head_dim={head_dim} must be even and >= 4 for RoPE")
    if rope_mode == "2d_spatial":
        pairs = head_dim // 2
        p_h = pairs // 2
        p_w = pairs - p_h
        return (0, 2 * p_h, 2 * p_w)
    if head_dim < 6:
        raise ValueError(f"head_dim={head_dim} must be even and >= 6 for 3D RoPE")
    if head_dim == 128:
        return (32, 48, 48)
    if head_dim == 64:
        return (16, 24, 24)
    if head_dim % 6 == 0:
        d3 = head_dim // 3
        return (d3, d3, d3)
    # General balanced even split giving equal spatial dims (d_H == d_W)
    pairs = head_dim // 2
    p_hw = pairs // 3 + (1 if pairs % 3 == 2 else 0)
    p_t = pairs - 2 * p_hw
    return (2 * p_t, 2 * p_hw, 2 * p_hw)


def build_3d_rope_cos_sin(
    grid_thw: tuple[int, int, int],
    head_dim: int,
    *,
    rope_dims: tuple[int, int, int] | None = None,
    rope_mode: str = "3d",
    rope_theta: float = 10000.0,
    temporal_theta: float | None = None,
    temporal_rope: bool = True,
    t_offset: int = 0,
    ref_hw: tuple[int, int] | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute flattened 3D/2D-Spatial RoPE tables `(cos, sin)` of shape `[T*H*W, head_dim // 2]` (FP32).

    Split-half pairing convention per axis: for each axis `a` with dimension `d_a`,
    its `d_a // 2` frequencies rotate pair `(x[i], x[i + half_dim])` identically to
    `apply_rope` / `_single_norm_rope_fwd_kernel` when concatenated as
    `[cos_T, cos_H, cos_W]` along the `head_dim // 2` axis!
    When `rope_mode="2d_spatial"` (or `temporal_rope=False` with `rope_dims=None`),
    all `head_dim` channels go to `(H, W)` (`(0, 64, 64)` at `head_dim=128`), giving
    shift-invariant Temporal-NoPE + `+33%` finer 2D spatial RoPE.
    When `ref_hw=(H_ref, W_ref)` is provided (FOV-normalized spatial RoPE for progressive
    resolution e.g. `384² -> 512²`), spatial positions use `linspace(0, ref-1, L)` so
    coordinates align across resolutions with zero OOD frequency shock (and remain
    bit-identical to `arange(L)` when `(H, W) == ref_hw`).
    """
    T, H, W = (int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2]))
    eff_mode = "2d_spatial" if (rope_mode == "2d_spatial" or (not temporal_rope and rope_dims is None)) else rope_mode
    d_t, d_h, d_w = resolve_3d_rope_dims(head_dim, rope_dims, rope_mode=eff_mode)
    t_base = float(rope_theta if temporal_theta is None else temporal_theta)
    s_base = float(rope_theta)

    def _axis_angles(
        length: int, dim: int, base: float, offset: int = 0, ref_len: int | None = None
    ) -> torch.Tensor:
        if dim == 0:
            return torch.empty((length, 0), device=device, dtype=torch.float32)
        half = dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
        if ref_len is not None and ref_len != length:
            if length <= 1:
                pos = torch.zeros((length,), device=device, dtype=torch.float32)
            else:
                pos = torch.linspace(0.0, float(ref_len - 1), length, device=device, dtype=torch.float32)
        else:
            pos = torch.arange(offset, offset + length, device=device, dtype=torch.float32)
        return torch.outer(pos, inv_freq)  # [length, half]

    if d_t == 0:
        ang_t = torch.empty((T, 0), device=device, dtype=torch.float32)
    elif temporal_rope and eff_mode != "2d_spatial":
        ang_t = _axis_angles(T, d_t, t_base, offset=t_offset)  # [T, d_t//2]
    else:
        ang_t = torch.zeros((T, d_t // 2), device=device, dtype=torch.float32)
    ref_h = None if ref_hw is None else int(ref_hw[0])
    ref_w = None if ref_hw is None else int(ref_hw[1])
    ang_h = _axis_angles(H, d_h, s_base, offset=0, ref_len=ref_h)  # [H, d_h//2]
    ang_w = _axis_angles(W, d_w, s_base, offset=0, ref_len=ref_w)  # [W, d_w//2]

    ang_3d = torch.cat(
        (
            ang_t[:, None, None, :].expand(T, H, W, d_t // 2),
            ang_h[None, :, None, :].expand(T, H, W, d_h // 2),
            ang_w[None, None, :, :].expand(T, H, W, d_w // 2),
        ),
        dim=-1,
    ).reshape(T * H * W, head_dim // 2)
    return ang_3d.cos().contiguous(), ang_3d.sin().contiguous()


def apply_3d_rope_pytorch(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply split-half 3D RoPE to `x: [B, L, H, D]` using `cos, sin: [L, D//2]`."""
    c = cos.to(dtype=x.dtype)[None, :, None, :]
    s = sin.to(dtype=x.dtype)[None, :, None, :]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


# =============================================================================
# B300 Fused Triton QK-Norm + 3D-RoPE Kernels (Self-Attention & Cross-Attention)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _single_norm_rope_fwd_kernel(
        x_in_ptr,                       # [B, L, H, D]
        w_ptr,                          # [D] (unused if not USE_NORM)
        x_out_ptr,                      # [B, L, H, D]
        rstd_ptr,                       # [B * L, H] FP32
        cos_ptr, sin_ptr,               # [L - n_prefix, HALF_D] FP32 (unused if not USE_ROPE)
        L,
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
        pos = bl % L

        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D
        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        mask = h_mask[:, None] & d_mask[None, :]
        row_base = bl * (H * 2 * HALF_D) + h_offs[:, None].to(tl.int64) * (2 * HALF_D)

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
            pmask = d_mask & is_patch
            cos = tl.load(cos_ptr + p_pos * HALF_D + d_offs, mask=pmask, other=1.0).to(tl.float32)
            sin = tl.load(sin_ptr + p_pos * HALF_D + d_offs, mask=pmask, other=0.0).to(tl.float32)
            y1 = u1 * cos[None, :] - u2 * sin[None, :]
            y2 = u1 * sin[None, :] + u2 * cos[None, :]
        else:
            y1 = u1
            y2 = u2

        tl.store(x_out_ptr + row_base + d_offs[None, :], y1, mask=mask)
        tl.store(x_out_ptr + row_base + HALF_D + d_offs[None, :], y2, mask=mask)

    @triton.jit
    def _single_norm_rope_bwd_kernel(
        x_in_ptr,
        w_ptr,
        dy_ptr,
        rstd_ptr,
        cos_ptr, sin_ptr,
        dx_ptr,
        dw_part_ptr,
        BL, L,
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
        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D
        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        mask = h_mask[:, None] & d_mask[None, :]

        if USE_NORM:
            w1 = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
            dw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

        start_bl = pid * ROWS_PER_PROG
        end_bl = tl.minimum(start_bl + ROWS_PER_PROG, BL)
        for bl in range(start_bl, end_bl):
            row_base = bl * (H * 2 * HALF_D) + h_offs[:, None].to(tl.int64) * (2 * HALF_D)
            dy1 = tl.load(dy_ptr + row_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
            dy2 = tl.load(dy_ptr + row_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)

            if USE_ROPE:
                pos = bl % L
                is_patch = pos >= n_prefix
                p_pos = tl.maximum(pos - n_prefix, 0)
                pmask = d_mask & is_patch
                cos = tl.load(cos_ptr + p_pos * HALF_D + d_offs, mask=pmask, other=1.0).to(tl.float32)
                sin = tl.load(sin_ptr + p_pos * HALF_D + d_offs, mask=pmask, other=0.0).to(tl.float32)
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

        if USE_NORM:
            tl.store(dw_part_ptr + pid * (2 * HALF_D) + d_offs, dw1_acc, mask=d_mask)
            tl.store(dw_part_ptr + pid * (2 * HALF_D) + HALF_D + d_offs, dw2_acc, mask=d_mask)

    @torch.library.custom_op("second_opt::vos_norm_rope_3d_v2_fwd", mutates_args=())
    def _vos_norm_rope_3d_fwd_op(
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
        xc = x.contiguous()
        out = torch.empty_like(xc)
        rstd = torch.empty((B * L, H), device=x.device, dtype=torch.float32)
        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        _single_norm_rope_fwd_kernel[(B * L,)](
            xc, weight.contiguous(), out, rstd,
            cos.contiguous(), sin.contiguous(),
            L=L, n_prefix=n_prefix, H=H, HALF_D=HALF_D, eps=eps,
            USE_NORM=use_norm, USE_ROPE=use_rope,
            BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4 if BLOCK_H * BLOCK_HD >= 512 else 2,
        )
        return out, rstd

    @_vos_norm_rope_3d_fwd_op.register_fake
    def _(x, weight, cos, sin, eps, use_norm, use_rope, n_prefix):
        B, L, H, _D = x.shape
        return torch.empty_like(x), torch.empty((B * L, H), device=x.device, dtype=torch.float32)

    @torch.library.custom_op("second_opt::vos_norm_rope_3d_v2_bwd", mutates_args=())
    def _vos_norm_rope_3d_bwd_op(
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
        dx = torch.empty_like(x)
        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_HD = triton.next_power_of_2(HALF_D)
        rpp = 64 if BL >= 16384 else (32 if BL >= 4096 else max(1, BL // 64))
        n_progs = triton.cdiv(BL, rpp)
        dw_part = torch.empty((n_progs, D), device=x.device, dtype=torch.float32)
        _single_norm_rope_bwd_kernel[(n_progs,)](
            x.contiguous(), weight.contiguous(), dy.contiguous(), rstd,
            cos.contiguous(), sin.contiguous(),
            dx, dw_part,
            BL=BL, L=L, n_prefix=n_prefix, H=H, HALF_D=HALF_D, ROWS_PER_PROG=rpp,
            USE_NORM=use_norm, USE_ROPE=use_rope,
            BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
            num_warps=4 if BLOCK_H * BLOCK_HD >= 512 else 2,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype) if use_norm else torch.zeros_like(weight)
        return dx, dw

    @_vos_norm_rope_3d_bwd_op.register_fake
    def _(x, weight, dy, rstd, cos, sin, use_norm, use_rope, n_prefix):
        return torch.empty_like(x), torch.empty_like(weight)

    def _norm_rope_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        x, weight, cos, sin, _eps, use_norm, use_rope, n_prefix = inputs
        _y, rstd = output
        ctx.save_for_backward(x, weight, rstd, cos, sin)
        ctx.meta = (use_norm, use_rope, n_prefix)

    def _norm_rope_bwd(ctx: Any, dy: torch.Tensor, _drstd: Any):
        x, weight, rstd, cos, sin = ctx.saved_tensors
        use_norm, use_rope, n_prefix = ctx.meta
        dx, dw = _vos_norm_rope_3d_bwd_op(x, weight, dy, rstd, cos, sin, use_norm, use_rope, n_prefix)
        return dx, dw if use_norm else None, None, None, None, None, None, None

    _vos_norm_rope_3d_fwd_op.register_autograd(_norm_rope_bwd, setup_context=_norm_rope_setup_ctx)


def _apply_norm_and_3d_rope(
    x: torch.Tensor,
    norm_w: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    use_triton: bool,
    n_prefix_tokens: int = 0,
) -> torch.Tensor:
    """Apply optional per-head RMSNorm + optional 3D-RoPE on `[B, L, H, D]`.

    Passing `cos=None, sin=None` runs zero-overhead NoPE (fused Triton QK-Norm only,
    or pure identity when `norm_w is None`). When `n_prefix_tokens > 0` (e.g. `4`
    ViT-5 registers), RoPE rotates only tokens `[n_prefix_tokens:]` while normalizing
    all tokens identically.
    """
    use_norm = norm_w is not None
    use_rope = cos is not None and sin is not None
    if not use_norm and not use_rope:
        return x

    B, L, H, D = x.shape
    if (
        use_triton
        and _HAS_TRITON
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and D <= 512
        and H <= 128
    ):
        w_arg = norm_w if norm_w is not None else x.new_empty((D,))
        if use_rope:
            assert cos is not None and sin is not None
            c_arg, s_arg = cos, sin
        else:
            c_arg = x.new_empty((1, D // 2), dtype=torch.float32)
            s_arg = c_arg
        out, _ = _vos_norm_rope_3d_fwd_op(x, w_arg, c_arg, s_arg, eps, use_norm, use_rope, int(n_prefix_tokens))
        return out

    if norm_w is not None:
        orig_dtype = x.dtype
        xf = x.float()
        rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        x = (xf * rstd * norm_w.float()).to(orig_dtype)
    if use_rope:
        assert cos is not None and sin is not None
        if n_prefix_tokens > 0:
            x_pre = x[:, :n_prefix_tokens]
            x_pat = apply_3d_rope_pytorch(x[:, n_prefix_tokens:], cos, sin)
            return torch.cat((x_pre, x_pat), dim=1)
        return apply_3d_rope_pytorch(x, cos, sin)
    return x


# =============================================================================
# FlashAttention3D & MemoryCrossAttention3D
# =============================================================================


class _RoPECacheMixin:
    """CUDA-graph-safe non-persistent cache of 3D RoPE tables keyed by `(T, H, W, t_offset, ref_hw)`."""

    _rope_tables: dict[
        tuple[int, int, int, int, tuple[int, int] | None, str, int | None],
        tuple[torch.Tensor, torch.Tensor],
    ]

    def _init_rope_cache(
        self,
        head_dim: int,
        rope_dims: tuple[int, int, int] | None,
        rope_theta: float,
        temporal_theta: float | None,
        default_grid_thw: tuple[int, int, int] | None,
        temporal_rope: bool = True,
        rope_mode: str = "3d",
        fov_norm_rope: bool = False,
        rope_ref_hw: tuple[int, int] | None = None,
    ) -> None:
        eff_mode = "2d_spatial" if (rope_mode == "2d_spatial" or (not temporal_rope and rope_dims is None)) else rope_mode
        self.rope_dims = resolve_3d_rope_dims(head_dim, rope_dims, rope_mode=eff_mode)
        self.rope_theta = float(rope_theta)
        self.temporal_theta = temporal_theta
        self.temporal_rope = bool(temporal_rope and eff_mode != "2d_spatial")
        self.rope_mode = eff_mode
        self._fov_norm_rope = bool(fov_norm_rope)
        if rope_ref_hw is not None:
            self._rope_ref_hw: tuple[int, int] | None = (int(rope_ref_hw[0]), int(rope_ref_hw[1]))
        elif default_grid_thw is not None:
            self._rope_ref_hw = (int(default_grid_thw[1]), int(default_grid_thw[2]))
        else:
            self._rope_ref_hw = None
        self._rope_tables = {}
        eff_ref_hw = self._rope_ref_hw if self._fov_norm_rope else None
        if default_grid_thw is not None:
            dgrid = (int(default_grid_thw[0]), int(default_grid_thw[1]), int(default_grid_thw[2]))
            norm_ref = None if (eff_ref_hw is None or eff_ref_hw == (dgrid[1], dgrid[2])) else eff_ref_hw
            cos, sin = build_3d_rope_cos_sin(
                dgrid,
                head_dim,
                rope_dims=self.rope_dims,
                rope_mode=self.rope_mode,
                rope_theta=self.rope_theta,
                temporal_theta=self.temporal_theta,
                temporal_rope=self.temporal_rope,
                ref_hw=norm_ref,
            )
            self._default_grid_thw: tuple[int, int, int] | None = dgrid
            self._default_rope_ref_hw: tuple[int, int] | None = norm_ref
            self.register_buffer("_default_rope_cos", cos, persistent=False)  # type: ignore[attr-defined]
            self.register_buffer("_default_rope_sin", sin, persistent=False)  # type: ignore[attr-defined]
        else:
            self._default_grid_thw = None
            self._default_rope_ref_hw = None

    def set_fov_norm_rope(self, enabled: bool, ref_hw: tuple[int, int] | None = None) -> None:
        """Toggle FOV-normalized 2D spatial RoPE (`linspace(0, ref-1, L)`) and refresh cached tables."""
        self._fov_norm_rope = bool(enabled)
        if ref_hw is not None:
            self._rope_ref_hw = (int(ref_hw[0]), int(ref_hw[1]))
        elif self._fov_norm_rope and self._rope_ref_hw is None:
            if getattr(self, "_default_grid_thw", None) is not None:
                dgrid = self._default_grid_thw
                assert dgrid is not None
                self._rope_ref_hw = (int(dgrid[1]), int(dgrid[2]))
            else:
                self._rope_ref_hw = (32, 32)
        self._rope_tables.clear()
        if (
            getattr(self, "use_3d_rope", False)
            and getattr(self, "_default_grid_thw", None) is not None
            and hasattr(self, "_default_rope_cos")
        ):
            dgrid = self._default_grid_thw
            assert dgrid is not None
            eff_ref_hw = self._rope_ref_hw if self._fov_norm_rope else None
            norm_ref = None if (eff_ref_hw is None or eff_ref_hw == (dgrid[1], dgrid[2])) else eff_ref_hw
            if norm_ref != getattr(self, "_default_rope_ref_hw", None):
                dev = self._default_rope_cos.device  # type: ignore[attr-defined]
                with torch.inference_mode(False), torch.no_grad():
                    cos, sin = build_3d_rope_cos_sin(
                        dgrid,
                        self.head_dim,  # type: ignore[attr-defined]
                        rope_dims=self.rope_dims,
                        rope_mode=self.rope_mode,
                        rope_theta=self.rope_theta,
                        temporal_theta=self.temporal_theta,
                        temporal_rope=self.temporal_rope,
                        ref_hw=norm_ref,
                        device=dev,
                    )
                self._default_rope_cos.copy_(cos)  # type: ignore[attr-defined]
                self._default_rope_sin.copy_(sin)  # type: ignore[attr-defined]
                self._default_rope_ref_hw = norm_ref

    def _get_rope(
        self, grid_thw: tuple[int, int, int], device: torch.device, t_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            t_offset == 0
            and self._default_grid_thw is not None
            and grid_thw == self._default_grid_thw
            and self._default_rope_cos.device == device  # type: ignore[attr-defined]
        ):
            return self._default_rope_cos, self._default_rope_sin  # type: ignore[attr-defined]
        eff_ref_hw = self._rope_ref_hw if getattr(self, "_fov_norm_rope", False) else None
        key = (grid_thw[0], grid_thw[1], grid_thw[2], int(t_offset), eff_ref_hw, device.type, device.index)
        pair = self._rope_tables.get(key)
        if pair is None:
            with torch.inference_mode(False), torch.no_grad():
                pair = build_3d_rope_cos_sin(
                    grid_thw,
                    self.head_dim,  # type: ignore[attr-defined]
                    rope_dims=self.rope_dims,
                    rope_mode=self.rope_mode,
                    rope_theta=self.rope_theta,
                    temporal_theta=self.temporal_theta,
                    temporal_rope=self.temporal_rope,
                    t_offset=t_offset,
                    ref_hw=eff_ref_hw,
                    device=device,
                )
            self._rope_tables[key] = pair
        return pair


class FlashAttention3D(nn.Module, _RoPECacheMixin):
    """B300-optimized 3D Self-Attention with optional 3D-RoPE / 2D-Spatial-RoPE / NoPE,
    per-head RMSNorm QK-Norm, GQA, CLA-2 KV sharing, ResFormer value residual,
    FOV-normalized spatial RoPE, and register-prefix support.

    Accepts `[B, T, H, W, C_in]` (or `[B, L, C_in]` with optional `grid_thw=(T, H, W)` when
    `use_3d_rope=True`, and optional `n_prefix_tokens` for unrotated register tokens)
    and returns the same spatial layout (`[..., d_model]` when `use_out_proj=True` or
    `[..., d_attn]` when `use_out_proj=False`). When `return_kv=True`, returns
    `(out, (k_normed_roped, v_eff))`.
    """

    def __init__(
        self,
        d_model: int,
        *,
        d_in: int | None = None,
        use_out_proj: bool = True,
        has_kv_proj: bool = True,
        n_heads: int | None = None,
        n_kv_heads: int | None = None,
        head_dim: int | None = 128,
        qk_norm: bool = True,
        use_3d_rope: bool = True,
        temporal_rope: bool = True,
        rope_mode: str | None = None,
        rope_dims: tuple[int, int, int] | None = None,
        rope_theta: float = 10000.0,
        temporal_theta: float | None = None,
        default_grid_thw: tuple[int, int, int] | None = (8, 32, 32),
        fov_norm_rope: bool = False,
        rope_ref_hw: tuple[int, int] | None = None,
        is_causal: bool = False,
        rms_norm_eps: float = 1e-6,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_in = self.d_model if d_in is None else int(d_in)
        self.use_out_proj = bool(use_out_proj)
        self.has_kv_proj = bool(has_kv_proj)
        if n_heads is None:
            if head_dim is None:
                head_dim = 128 if d_model % 128 == 0 else 64
            if d_model % head_dim != 0:
                raise ValueError(f"d_model={d_model} not divisible by head_dim={head_dim}")
            n_heads = d_model // head_dim
        else:
            if head_dim is None:
                if d_model % n_heads != 0:
                    raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
                head_dim = d_model // n_heads

        if rope_mode is not None:
            if rope_mode not in ("3d", "2d_spatial", "none"):
                raise ValueError(f"Unsupported rope_mode={rope_mode!r}; choose '3d', '2d_spatial', or 'none'")
            eff_rope_mode = rope_mode
            eff_use_rope = rope_mode != "none"
            eff_temporal_rope = rope_mode == "3d"
        else:
            eff_use_rope = bool(use_3d_rope)
            eff_temporal_rope = bool(temporal_rope) if eff_use_rope else False
            eff_rope_mode = "none" if not eff_use_rope else ("3d" if eff_temporal_rope else "2d_spatial")

        self.n_heads = int(n_heads)
        self.n_kv_heads = self.n_heads if n_kv_heads is None else int(n_kv_heads)
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads={self.n_heads} must be divisible by n_kv_heads={self.n_kv_heads}")
        self.head_dim = int(head_dim)
        self.d_attn = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.enable_gqa = self.n_kv_heads != self.n_heads
        self.use_qk_norm = bool(qk_norm)
        self.use_3d_rope = eff_use_rope
        self.temporal_rope = eff_temporal_rope
        self.rope_mode = eff_rope_mode
        self.is_causal = bool(is_causal)
        self.rms_norm_eps = float(rms_norm_eps)
        self.backend = backend

        # Separate 2D nn.Linear modules for MatrixParamSpec & K-FAC hook parity
        self.wq = nn.Linear(self.d_in, self.d_attn, bias=False)
        self.wk: nn.Linear | None
        self.wv: nn.Linear | None
        if self.has_kv_proj:
            self.wk = nn.Linear(self.d_in, self.kv_dim, bias=False)
            self.wv = nn.Linear(self.d_in, self.kv_dim, bias=False)
        else:
            self.register_module("wk", None)
            self.register_module("wv", None)
        self.wo: nn.Linear | None
        if self.use_out_proj:
            self.wo = nn.Linear(self.d_attn, self.d_model, bias=False)
        else:
            self.register_module("wo", None)

        if self.use_qk_norm:
            self.q_norm_w: nn.Parameter | None = nn.Parameter(torch.ones(self.head_dim))
            self.q_norm_w._no_weight_decay = True  # type: ignore[attr-defined]
            if self.has_kv_proj:
                self.k_norm_w: nn.Parameter | None = nn.Parameter(torch.ones(self.head_dim))
                self.k_norm_w._no_weight_decay = True  # type: ignore[attr-defined]
            else:
                self.register_parameter("k_norm_w", None)
        else:
            self.register_parameter("q_norm_w", None)
            self.register_parameter("k_norm_w", None)

        if self.use_3d_rope:
            self._init_rope_cache(
                self.head_dim,
                rope_dims,
                rope_theta,
                temporal_theta,
                default_grid_thw,
                temporal_rope=self.temporal_rope,
                rope_mode=self.rope_mode,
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
                else ((int(default_grid_thw[1]), int(default_grid_thw[2])) if default_grid_thw is not None else None)
            )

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
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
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
                    raise ValueError(
                        f"L={L} does not match n_prefix_tokens={n_prefix_tokens} + grid_thw={thw}"
                    )
            x_flat = x
        else:
            raise ValueError(f"Expected 5D [B, T, H, W, C] or 3D [B, L, C], got {tuple(x.shape)}")
        if C_in != self.d_in:
            raise ValueError(f"Expected input channels C_in={self.d_in}, got {C_in}")

        use_triton = (self.backend != "pytorch") and _HAS_TRITON and x_flat.is_cuda

        q = self.wq(x_flat).view(B, L, self.n_heads, self.head_dim)
        if external_kv is not None:
            k, v = external_kv
            if self.use_3d_rope:
                assert thw is not None
                cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
                q = _apply_norm_and_3d_rope(q, self.q_norm_w, cos, sin, self.rms_norm_eps, use_triton, n_prefix_tokens)
            elif self.use_qk_norm:
                q = _apply_norm_and_3d_rope(q, self.q_norm_w, None, None, self.rms_norm_eps, use_triton)
        else:
            if self.wk is None or self.wv is None:
                raise ValueError("external_kv=(k, v) is required when has_kv_proj=False")
            k = self.wk(x_flat).view(B, L, self.n_kv_heads, self.head_dim)
            v = self.wv(x_flat).view(B, L, self.n_kv_heads, self.head_dim)
            if self.use_3d_rope:
                assert thw is not None
                cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
                q = _apply_norm_and_3d_rope(q, self.q_norm_w, cos, sin, self.rms_norm_eps, use_triton, n_prefix_tokens)
                k = _apply_norm_and_3d_rope(k, self.k_norm_w, cos, sin, self.rms_norm_eps, use_triton, n_prefix_tokens)
            elif self.use_qk_norm:
                q = _apply_norm_and_3d_rope(q, self.q_norm_w, None, None, self.rms_norm_eps, use_triton)
                k = _apply_norm_and_3d_rope(k, self.k_norm_w, None, None, self.rms_norm_eps, use_triton)

            if v0_resid is not None:
                if v_resid_lambda is None:
                    v = (0.5 * v.float() + 0.5 * v0_resid.float()).to(v.dtype)
                else:
                    if isinstance(v_resid_lambda, torch.Tensor):
                        lam = torch.sigmoid(v_resid_lambda.float())
                        if lam.ndim == 0:
                            lam = lam.view(1, 1, 1, 1)
                        elif lam.ndim == 1:
                            if lam.shape[0] == self.n_kv_heads:
                                lam = lam.view(1, 1, self.n_kv_heads, 1)
                            elif lam.shape[0] == 1:
                                lam = lam.view(1, 1, 1, 1)
                            else:
                                raise ValueError(
                                    f"v_resid_lambda 1D length {lam.shape[0]} must be 1 or n_kv_heads={self.n_kv_heads}"
                                )
                    else:
                        lam = torch.sigmoid(
                            torch.tensor(float(v_resid_lambda), device=v.device, dtype=torch.float32)
                        ).view(1, 1, 1, 1)
                    v = ((1.0 - lam) * v.float() + lam * v0_resid.float()).to(v.dtype)

        causal_flag = self.is_causal if is_causal is None else bool(is_causal)
        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=attn_mask,
            is_causal=causal_flag and attn_mask is None,
            enable_gqa=self.enable_gqa,
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, L, self.d_attn)
        out = self.wo(attn_out) if self.wo is not None else attn_out
        if is_5d:
            assert thw is not None
            out_dim = self.d_model if self.wo is not None else self.d_attn
            out = out.view(B, thw[0], thw[1], thw[2], out_dim)
        if return_kv:
            return out, (k, v)
        return out

    def attention_param_group_tags(self, prefix: str = "") -> dict[str, Any]:
        """Partition 100% of parameters into `matrix_params` (present wq/wk/wv/wo) vs `aux_no_wd` (q/k norm)."""
        p = f"{prefix}." if prefix else ""
        matrix_params: list[tuple[str, nn.Parameter, nn.Linear]] = []
        for role in ("wq", "wk", "wv", "wo"):
            lin = getattr(self, role)
            if lin is not None:
                matrix_params.append((f"{p}{role}.weight", lin.weight, lin))
        aux_no_wd: list[tuple[str, nn.Parameter]] = []
        if self.q_norm_w is not None:
            aux_no_wd.append((f"{p}q_norm_w", self.q_norm_w))
        if self.k_norm_w is not None:
            aux_no_wd.append((f"{p}k_norm_w", self.k_norm_w))
        return {
            "matrix_params": matrix_params,
            "aux_no_wd": aux_no_wd,
        }


class MemoryCrossAttention3D(nn.Module, _RoPECacheMixin):
    """3D Cross-Attention for SAM2 / Cutie-style memory-bank VOS architectures.

    Queries attend from current frame(s) `x_q` (`[B, T_q, H_q, W_q, C]` or `[B, L_q, C]`)
    into past memory-bank tokens `x_mem` (`[B, T_m, H_m, W_m, C]` or `[B, L_m, C]`), with
    per-head RMSNorm QK-Norm, GQA, optional 3D-RoPE with temporal offsets (`q_t_offset`,
    `mem_t_offset`), FOV-normalized spatial RoPE, and native B300 Flash/cuDNN SDPA.
    """

    def __init__(
        self,
        d_model: int,
        *,
        d_mem: int | None = None,
        n_heads: int | None = None,
        n_kv_heads: int | None = None,
        head_dim: int | None = 128,
        qk_norm: bool = True,
        use_3d_rope: bool = True,
        temporal_rope: bool = True,
        rope_mode: str | None = None,
        rope_dims: tuple[int, int, int] | None = None,
        rope_theta: float = 10000.0,
        temporal_theta: float | None = None,
        fov_norm_rope: bool = False,
        rope_ref_hw: tuple[int, int] | None = None,
        rms_norm_eps: float = 1e-6,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_mem = self.d_model if d_mem is None else int(d_mem)
        if n_heads is None:
            if head_dim is None:
                head_dim = 128 if d_model % 128 == 0 else 64
            if d_model % head_dim != 0:
                raise ValueError(f"d_model={d_model} not divisible by head_dim={head_dim}")
            n_heads = d_model // head_dim
        else:
            if head_dim is None:
                if d_model % n_heads != 0:
                    raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
                head_dim = d_model // n_heads

        if rope_mode is not None:
            if rope_mode not in ("3d", "2d_spatial", "none"):
                raise ValueError(f"Unsupported rope_mode={rope_mode!r}; choose '3d', '2d_spatial', or 'none'")
            eff_rope_mode = rope_mode
            eff_use_rope = rope_mode != "none"
            eff_temporal_rope = rope_mode == "3d"
        else:
            eff_use_rope = bool(use_3d_rope)
            eff_temporal_rope = bool(temporal_rope) if eff_use_rope else False
            eff_rope_mode = "none" if not eff_use_rope else ("3d" if eff_temporal_rope else "2d_spatial")

        self.n_heads = int(n_heads)
        self.n_kv_heads = self.n_heads if n_kv_heads is None else int(n_kv_heads)
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads={self.n_heads} must be divisible by n_kv_heads={self.n_kv_heads}")
        self.head_dim = int(head_dim)
        self.d_attn = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.enable_gqa = self.n_kv_heads != self.n_heads
        self.use_qk_norm = bool(qk_norm)
        self.use_3d_rope = eff_use_rope
        self.temporal_rope = eff_temporal_rope
        self.rope_mode = eff_rope_mode
        self.rms_norm_eps = float(rms_norm_eps)
        self.backend = backend

        self.wq = nn.Linear(self.d_model, self.d_attn, bias=False)
        self.wk = nn.Linear(self.d_mem, self.kv_dim, bias=False)
        self.wv = nn.Linear(self.d_mem, self.kv_dim, bias=False)
        self.wo = nn.Linear(self.d_attn, self.d_model, bias=False)

        if self.use_qk_norm:
            self.q_norm_w: nn.Parameter | None = nn.Parameter(torch.ones(self.head_dim))
            self.k_norm_w: nn.Parameter | None = nn.Parameter(torch.ones(self.head_dim))
            self.q_norm_w._no_weight_decay = True  # type: ignore[attr-defined]
            self.k_norm_w._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("q_norm_w", None)
            self.register_parameter("k_norm_w", None)

        if self.use_3d_rope:
            self._init_rope_cache(
                self.head_dim,
                rope_dims,
                rope_theta,
                temporal_theta,
                None,
                temporal_rope=self.temporal_rope,
                rope_mode=self.rope_mode,
                fov_norm_rope=fov_norm_rope,
                rope_ref_hw=rope_ref_hw,
            )
        else:
            self.rope_dims = (0, 0, 0)
            self._rope_tables = {}
            self._default_grid_thw = None
            self._fov_norm_rope = bool(fov_norm_rope)
            self._rope_ref_hw = (int(rope_ref_hw[0]), int(rope_ref_hw[1])) if rope_ref_hw is not None else None

    def forward(
        self,
        x_q: torch.Tensor,
        x_mem: torch.Tensor,
        *,
        q_grid_thw: tuple[int, int, int] | None = None,
        mem_grid_thw: tuple[int, int, int] | None = None,
        q_t_offset: int = 0,
        mem_t_offset: int = 0,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_is_5d = x_q.ndim == 5
        if q_is_5d:
            B, Tq, Hq, Wq, Cq = x_q.shape
            Lq = Tq * Hq * Wq
            qf = x_q.reshape(B, Lq, Cq)
            q_thw: tuple[int, int, int] | None = (Tq, Hq, Wq)
        elif x_q.ndim == 3:
            B, Lq, Cq = x_q.shape
            qf = x_q
            q_thw = q_grid_thw
        else:
            raise ValueError(f"Expected 5D or 3D x_q, got {tuple(x_q.shape)}")

        if x_mem.ndim == 5:
            Bm, Tm, Hm, Wm, Cm = x_mem.shape
            Lm = Tm * Hm * Wm
            mf = x_mem.reshape(Bm, Lm, Cm)
            m_thw: tuple[int, int, int] | None = (Tm, Hm, Wm)
        elif x_mem.ndim == 3:
            Bm, Lm, Cm = x_mem.shape
            mf = x_mem
            m_thw = mem_grid_thw
        else:
            raise ValueError(f"Expected 5D or 3D x_mem, got {tuple(x_mem.shape)}")

        if Bm != B:
            raise ValueError(f"Batch mismatch: x_q batch={B}, x_mem batch={Bm}")

        use_triton = (self.backend != "pytorch") and _HAS_TRITON and qf.is_cuda
        q = self.wq(qf).view(B, Lq, self.n_heads, self.head_dim)
        k = self.wk(mf).view(B, Lm, self.n_kv_heads, self.head_dim)
        v = self.wv(mf).view(B, Lm, self.n_kv_heads, self.head_dim)

        if self.use_3d_rope and q_thw is not None and m_thw is not None:
            q_cos, q_sin = self._get_rope(q_thw, qf.device, t_offset=q_t_offset)
            m_cos, m_sin = self._get_rope(m_thw, mf.device, t_offset=mem_t_offset)
            q = _apply_norm_and_3d_rope(q, self.q_norm_w, q_cos, q_sin, self.rms_norm_eps, use_triton)
            k = _apply_norm_and_3d_rope(k, self.k_norm_w, m_cos, m_sin, self.rms_norm_eps, use_triton)
        elif self.use_qk_norm:
            q = _apply_norm_and_3d_rope(q, self.q_norm_w, None, None, self.rms_norm_eps, use_triton)
            k = _apply_norm_and_3d_rope(k, self.k_norm_w, None, None, self.rms_norm_eps, use_triton)

        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=attn_mask,
            is_causal=False,
            enable_gqa=self.enable_gqa,
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, Lq, self.d_attn)
        out = self.wo(attn_out)
        if q_is_5d:
            assert q_thw is not None
            return out.view(B, q_thw[0], q_thw[1], q_thw[2], self.d_model)
        return out

    def attention_param_group_tags(self, prefix: str = "") -> dict[str, Any]:
        p = f"{prefix}." if prefix else ""
        matrix_params = [
            (f"{p}{role}.weight", getattr(self, role).weight, getattr(self, role))
            for role in ("wq", "wk", "wv", "wo")
        ]
        aux_no_wd: list[tuple[str, nn.Parameter]] = []
        if self.q_norm_w is not None:
            aux_no_wd.append((f"{p}q_norm_w", self.q_norm_w))
        if self.k_norm_w is not None:
            aux_no_wd.append((f"{p}k_norm_w", self.k_norm_w))
        return {
            "matrix_params": matrix_params,
            "aux_no_wd": aux_no_wd,
        }


def set_fov_norm_rope(
    model: nn.Module,
    enabled: bool,
    ref_hw: tuple[int, int] | None = None,
) -> int:
    """Enable or disable FOV-normalized 2D spatial RoPE across all attention modules in `model`.

    Returns the number of `_RoPECacheMixin` (`FlashAttention3D` / `MemoryCrossAttention3D`)
    modules updated. Safe to call before or during progressive-resolution training (`384² -> 512²`).
    """
    count = 0
    for mod in model.modules():
        if isinstance(mod, _RoPECacheMixin):
            mod.set_fov_norm_rope(enabled, ref_hw=ref_hw)
            count += 1
    return count


__all__ = [
    "FlashAttention3D",
    "MemoryCrossAttention3D",
    "apply_3d_rope_pytorch",
    "build_3d_rope_cos_sin",
    "resolve_3d_rope_dims",
    "set_fov_norm_rope",
]
