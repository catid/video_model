"""Gen 9A Pillar-5 (`g9a_5`): `HR64-RidgeLDA` Closed-Form `64×64` Discriminative Matcher + `AsymKV-TopK` (`S15b` FP8 SDPA).

Implements Upgrade `B2` from `b300_400m_scratch/docs/gen9_trunk_speed_and_sav_lvos_leap.md` §B.3 as a
100% from-scratch, drop-in, reversible module & model patcher without modifying `b300_400m_scratch/`.

Architecture & Invariants:
1. **`HR64RidgeLDAMatcher` (`s=8` High-Resolution Closed-Form `64×64` Discriminative Matcher):**
   - Projects stem `f_s4` (`c4=128`) -> `d_lda=64` via `avg_pool2d(2) + 1×1 Conv + nn.GroupNorm + GELU`
     (**100% original `nn.GroupNorm`**, zero `RMSNorm2D`!) + L2 normalization (`[B, T, 64, H8, W8]`, `64×64` @ `512²`, `80×80` @ `640²`).
   - On `t = 0`, computes weighted FG mean `μ_fg`, strict-BG mean `μ_bg`, and PSD background covariance
     `Σ_bg + λI` (`[B, 64, 64]`), solving `w_disc = (Σ_bg + λI)^{-1} (μ_fg - μ_bg)` in FP32 via our 1-CTA
     Pure-Triton SPD Cholesky op `gen9_hr64_asymkv::cholesky_solve_64_v1` (with `torch.linalg.cholesky_ex`
     fallback for CPU/FP64 `gradcheck`; `0` D2H syncs, 100% differentiable into stem!).
   - Extracts `K_fg = 4` target-centered quadrant FG prototypes (multi-part SA-V objects, empty-quadrant safe)
     and `K_neg = 8` hardest `t = 0` background distractors (highest-`s_lda` pixels where `m_0 == 0`).
   - Computes ALL `13` global prototype scores across `t = 0..T-1` in ONE batched `torch.bmm`, emitting the
     `6` crisp `s=8` feature maps `[s_lda, s_fg_max, s_fg_mean, s_neg_max, margin_64, p_norm_64]` (fused into
     `2-Tap`'s `f8` via zero-init `3×3 Conv + nn.GroupNorm + GELU -> 1×1 Conv`) AND the `4` `OccHead-v2` stats
     `[max(s_lda), p99(s_lda), max(margin_64), norm_entropy(p_norm_64)]` (with optional zero-init `occ_logits` residual).
2. **`AsymKV-TopK` (`L_kv = 3272` @ `512²` / `5080` @ `640²` on Deep Layers `6, 7` + `S15b` FP8 SDPA):**
   - Uses mid-trunk saliency `score_tok = p_mid + 0.5 * sigmoid(fg_bg_margin)` (`t = 1..T-1`) to preserve the
     top-`K` full-resolution `32×32` (`K=64 -> L_kv=3272`) or `40×40` (`K=96 -> L_kv=5080`) tiny-object &
     distractor tokens alongside the `2×2` pooled `AsymKV` bank.
   - **Pure-Triton 3.9 Fused Kernels** in isolated namespace `gen9_hr64_asymkv` (`AutocastCUDA`, stride-exact
     non-aliasing `register_fake`, `register_autograd`, CPU/FP64 fallbacks for `torch.autograd.gradcheck`,
     `0` register spills, `SMEM <= 32 KiB`, `0.0` bitwise determinism):
     - `gen9_hr64_asymkv::asymkv_topk_pool_gather_v1`: Single-pass zero-transpose channel-last `2×2` pool +
       Top-K gather fwd (`1` launch instead of `4` permute/pool/cat copies!) + zero-atomic deterministic bwd.
     - `gen9_hr64_asymkv::asymkv_topk_k_norm_rope_v1`: Single-pass per-head RMSNorm + exact hybrid 3D-RoPE
       (unrotated prefix `R` + pooled base `AsymKV` RoPE + per-clip batched full-res RoPE on Top-K tail)
       writing directly in cuDNN-ready `BHLD` layout + zero-atomic deterministic chunk-reduced bwd.
   - Whitelists `(8200, 3272)` @ `512²` and `(12808, 5080)` @ `640²` on deep attention layers `6, 7` for
     native Blackwell `S15b` cuDNN FP8 SDPA (`_fp8_sdpa_static_ls` / `_fp8_sdpa_static_kv_ls`), while
     preserving `48/48` Tier-1 MXFP8/NVFP4 GEMMs, `1.0000×` ZeRO-1 parity, and zero CUDAGraphs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos import attention_3d as a3d
from second_opt.vos.models import _drop_path, _dual_area_max_prompt
from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import (
    DEFAULT_S15_HEADROOMS,
    _s15_get_or_init_ring,
)
from gb300_speedup_lab.loss_corr.s15b_asymkv_topk_sdpa import (
    asymkv_topk_bf16_qkv_prep,
    can_use_s15_asymkv_topk_on_fa3d,
    s15_asymkv_topk_qkv_prep_fp8_sdpa,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# =============================================================================
# Constants, Config & `S15b` FP8 SDPA Whitelists
# =============================================================================

ASYMKV_TOPK_FP8_SDPA_QLS: frozenset[int] = frozenset({8200, 12808, 16392})
ASYMKV_TOPK_FP8_SDPA_KVLS: frozenset[int] = frozenset({2824, 3272, 4408, 4872, 5080, 5832})

_TRITON_CK_CACHE: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}


def _has_triton_hooks() -> bool:
    if not _HAS_TRITON:
        return False
    knobs = getattr(triton, "knobs", None)
    rt = getattr(knobs, "runtime", None) if knobs is not None else None
    if rt is None:
        return False
    for attr in ("launch_enter_hook", "launch_exit_hook"):
        hk = getattr(rt, attr, None)
        if hk is None:
            continue
        if callable(hk):
            return True
        for sub in ("calls", "hooks", "_hooks"):
            coll = getattr(hk, sub, None)
            if coll:
                return True
    return False


def _fast_triton_launch(
    kernel: Any,
    grid: tuple[int, int, int],
    ckey: tuple[Any, ...],
    *args: Any,
    **kwargs: Any,
) -> None:
    """Fast `CompiledKernel.run` launch bypassing Triton Python launcher overhead when no hooks are active."""
    if (
        _has_triton_hooks()
        or torch.compiler.is_compiling()
        or any(isinstance(a, int) and not isinstance(a, bool) and a == 1 for a in args)
    ):
        kernel[grid](*args, **kwargs)
        return
    # Guard Triton 3.9 specialization invariants (tensor dtype + 16B alignment + int == 1 / %16 / i32-range)!
    spec_sig = tuple(
        (a.dtype, (a.data_ptr() & 15) == 0)
        if isinstance(a, torch.Tensor)
        else (
            ("bool",)
            if isinstance(a, bool)
            else (
                ("int", a == 1, (a & 15) == 0, -2147483648 <= a <= 2147483647)
                if isinstance(a, int)
                else type(a)
            )
        )
        for a in args
    )
    full_key = (ckey, spec_sig)
    entry = _TRITON_CK_CACHE.get(full_key)
    if entry is None:
        ck = kernel[grid](*args, **kwargs)
        if hasattr(ck, "run") and hasattr(ck, "function") and hasattr(ck, "packed_metadata"):
            _TRITON_CK_CACHE[full_key] = (ck.run, ck.function, ck.packed_metadata)
        return
    run_fn, fn_handle, packed_meta = entry
    stream = torch.cuda.current_stream().cuda_stream
    run_fn(grid[0], grid[1], grid[2], stream, fn_handle, packed_meta, None, None, None, *args)


def resolve_asymkv_topk_k(h: int, w: int, *, k_512: int = 64, k_640: int = 96) -> int:
    """Resolve Top-K full-res tokens/frame (`64` @ `32×32` -> `L_kv=3272`, `96` @ `40×40` -> `L_kv=5080`).

    Always returns a multiple of `8` (or `h * w` if `h * w < 8`) so `L_kv % 8 == 0` for cuDNN FP8 SDPA!
    """
    hw = int(h) * int(w)
    if hw <= 0:
        return 0
    if int(h) == 32 and int(w) == 32:
        return min(hw, int(k_512))
    if int(h) == 40 and int(w) == 40:
        return min(hw, int(k_640))
    if hw < 8:
        return hw
    raw = max(8, int(round(0.0625 * float(hw))))
    aligned = ((raw + 7) // 8) * 8
    return min(hw, aligned)


def compute_asymkv_topk_lkv(
    thw: tuple[int, int, int],
    *,
    n_prefix_tokens: int = 8,
    stride: int = 2,
    k_per_frame: int | None = None,
) -> int:
    """Compute exact `L_kv = R + H*W + (T-1)*(H_k*W_k + K)`."""
    t_len, h, w = int(thw[0]), int(thw[1]), int(thw[2])
    r = int(n_prefix_tokens)
    s = max(1, int(stride))
    hw = h * w
    if t_len <= 1:
        return r + hw
    hk = (h + s - 1) // s
    wk = (w + s - 1) // s
    k = resolve_asymkv_topk_k(h, w) if k_per_frame is None else min(hw, max(0, int(k_per_frame)))
    return r + hw + (t_len - 1) * (hk * wk + k)


@dataclass(frozen=True)
class HR64AsymTopKConfig:
    """Configuration for Gen 9A Pillar-5 (`HR64-RidgeLDA` + `AsymKV-TopK`)."""

    # HR64-RidgeLDA settings
    enable_hr64_ridgelda: bool = True
    d_lda: int = 64
    k_fg: int = 4
    k_neg: int = 8
    init_ridge_lambda: float = 0.10
    min_ridge_lambda: float = 1e-3
    init_tau: float = 12.0
    fuse_hidden: int = 32
    inject_occ_residual: bool = False
    # AsymKV-TopK settings
    enable_asymkv_topk: bool = True
    topk_layers: tuple[int, ...] = (6, 7)
    k_512: int = 64
    k_640: int = 96
    asym_kv_stride: int = 2
    asym_kv_min_hw: int = 24
    margin_weight: float = 0.50
    enable_fp8_sdpa_whitelist: bool = True

    def validate(self) -> None:
        if self.d_lda <= 0 or self.d_lda > 256:
            raise ValueError(f"d_lda must be in (0, 256], got {self.d_lda}")
        if self.k_fg != 4:
            raise ValueError(f"HR64-RidgeLDA requires 4-quadrant k_fg=4, got {self.k_fg}")
        if self.k_neg <= 0 or self.k_neg > 64:
            raise ValueError(f"k_neg must be in [1, 64], got {self.k_neg}")
        if self.min_ridge_lambda <= 0.0 or self.init_ridge_lambda < self.min_ridge_lambda:
            raise ValueError("Invalid ridge lambda bounds")
        if self.k_512 <= 0 or self.k_512 % 8 != 0:
            raise ValueError(f"k_512 must be positive multiple of 8, got {self.k_512}")
        if self.k_640 <= 0 or self.k_640 % 8 != 0:
            raise ValueError(f"k_640 must be positive multiple of 8, got {self.k_640}")
        if self.asym_kv_stride < 2:
            raise ValueError(f"asym_kv_stride must be >= 2, got {self.asym_kv_stride}")


# =============================================================================
# Part 1: Pure-Triton 3.9 Kernels + Isolated Custom Ops (`gen9_hr64_asymkv`)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _asymkv_topk_pool_gather_fwd_kernel(
        x_ptr,              # [B, L_q, C]
        topk_ptr,           # [B, T-1, K] int64 (may be dummy when K==0)
        out_ptr,            # [B, L_kv, C]
        stride_xb, stride_xl,
        stride_tb, stride_tt, stride_tk,
        stride_ob, stride_ol,
        L_q, L_base, L_kv,
        R, H, W, HW,
        H_k, W_k, HK_WK,
        K, C,
        STRIDE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_bl = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        b = pid_bl // L_kv
        l = pid_bl - b * L_kv
        out_row = out_ptr + b * stride_ob + l * stride_ol + c_offs

        r_hw = R + HW
        if l < r_hw:
            val = tl.load(x_ptr + b * stride_xb + l * stride_xl + c_offs, mask=c_mask, other=0.0)
            tl.store(out_row, val, mask=c_mask)
        elif l < L_base:
            p_idx = l - r_hw
            t_rel = p_idx // HK_WK
            rem = p_idx - t_rel * HK_WK
            hy = rem // W_k
            wx = rem - hy * W_k
            y0 = hy * STRIDE
            x0 = wx * STRIDE
            y_end = tl.minimum(y0 + STRIDE, H)
            x_end = tl.minimum(x0 + STRIDE, W)
            cnt = ((y_end - y0) * (x_end - x0)).to(tl.float32)
            inv_cnt = 1.0 / tl.maximum(cnt, 1.0)

            frame_base = b * stride_xb + (r_hw + t_rel * HW) * stride_xl
            acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for dy in tl.static_range(STRIDE):
                yy = y0 + dy
                y_ok = yy < H
                for dx in tl.static_range(STRIDE):
                    xx = x0 + dx
                    xy_ok = y_ok & (xx < W)
                    m = c_mask & xy_ok
                    src_off = frame_base + (yy * W + xx) * stride_xl + c_offs
                    v = tl.load(x_ptr + src_off, mask=m, other=0.0).to(tl.float32)
                    acc += v
            acc = acc * inv_cnt
            tl.store(out_row, acc.to(out_ptr.dtype.element_ty), mask=c_mask)
        else:
            tk_idx = l - L_base
            t_rel = tk_idx // K
            k_i = tk_idx - t_rel * K
            src_tok = tl.load(topk_ptr + b * stride_tb + t_rel * stride_tt + k_i * stride_tk).to(tl.int64)
            src_tok = tl.maximum(tl.minimum(src_tok, HW - 1), 0)
            src_l = r_hw + t_rel * HW + src_tok
            val = tl.load(x_ptr + b * stride_xb + src_l * stride_xl + c_offs, mask=c_mask, other=0.0)
            tl.store(out_row, val, mask=c_mask)

    @triton.jit
    def _asymkv_pool_bwd_kernel(
        gkv_ptr,            # [B, L_kv, C]
        gx_ptr,             # [B, L_q, C]
        stride_gb, stride_gl,
        stride_xb, stride_xl,
        L_q,
        R, H, W, HW,
        H_k, W_k, HK_WK,
        C,
        STRIDE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_bl = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        b = pid_bl // L_q
        l = pid_bl - b * L_q
        gx_row = gx_ptr + b * stride_xb + l * stride_xl + c_offs

        r_hw = R + HW
        if l < r_hw:
            val = tl.load(gkv_ptr + b * stride_gb + l * stride_gl + c_offs, mask=c_mask, other=0.0)
            tl.store(gx_row, val, mask=c_mask)
        else:
            rel = l - r_hw
            t_rel = rel // HW
            sp = rel - t_rel * HW
            yy = sp // W
            xx = sp - yy * W
            hy = yy // STRIDE
            wx = xx // STRIDE
            y0 = hy * STRIDE
            x0 = wx * STRIDE
            cnt_h = tl.minimum(y0 + STRIDE, H) - y0
            cnt_w = tl.minimum(x0 + STRIDE, W) - x0
            inv_cnt = 1.0 / tl.maximum((cnt_h * cnt_w).to(tl.float32), 1.0)
            parent_l = r_hw + t_rel * HK_WK + hy * W_k + wx
            gv = tl.load(gkv_ptr + b * stride_gb + parent_l * stride_gl + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            tl.store(gx_row, (gv * inv_cnt).to(gx_ptr.dtype.element_ty), mask=c_mask)

    @triton.jit
    def _asymkv_topk_scatter_bwd_unique_kernel(
        gkv_ptr,            # [B, L_kv, C]
        topk_ptr,           # [B, T-1, K] int64 (unique per (b, t_rel)!)
        gx_ptr,             # [B, L_q, C] (in-place add!)
        stride_gb, stride_gl,
        stride_tb, stride_tt, stride_tk,
        stride_xb, stride_xl,
        L_base, R, HW,
        T_rest, K, C,
        BLOCK_C: tl.constexpr,
    ):
        pid_btk = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        tk_per_b = T_rest * K
        b = pid_btk // tk_per_b
        rem = pid_btk - b * tk_per_b
        t_rel = rem // K
        k_i = rem - t_rel * K

        src_tok = tl.load(topk_ptr + b * stride_tb + t_rel * stride_tt + k_i * stride_tk).to(tl.int64)
        src_tok = tl.maximum(tl.minimum(src_tok, HW - 1), 0)
        dst_l = R + HW + t_rel * HW + src_tok
        kv_l = L_base + t_rel * K + k_i

        gx_row = gx_ptr + b * stride_xb + dst_l * stride_xl + c_offs
        cur = tl.load(gx_row, mask=c_mask, other=0.0).to(tl.float32)
        add = tl.load(gkv_ptr + b * stride_gb + kv_l * stride_gl + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        tl.store(gx_row, (cur + add).to(gx_ptr.dtype.element_ty), mask=c_mask)

    @triton.jit
    def _asymkv_topk_k_norm_rope_fwd_kernel(
        k_in_ptr,           # [B, L_kv, H, D]
        w_ptr,              # [D]
        k_base_cos_ptr,     # [L_base - R, HALF_D] FP32
        k_base_sin_ptr,     # [L_base - R, HALF_D] FP32
        q_cos_ptr,          # [T * HW, HALF_D] FP32
        q_sin_ptr,          # [T * HW, HALF_D] FP32
        topk_ptr,           # [B, T-1, K] int64
        k_out_ptr,          # [B, H, L_kv, D] (BHLD!)
        rstd_ptr,           # [B * L_kv, H] FP32
        stride_tb, stride_tt, stride_tk,
        L_kv, L_base, R, HW, K,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        eps: tl.constexpr,
        USE_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        HAS_TOPK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        bl = tl.program_id(0).to(tl.int64)
        b = bl // L_kv
        pos = bl - b * L_kv

        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D
        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        mask = h_mask[:, None] & d_mask[None, :]
        D_full = 2 * HALF_D
        in_base = bl * (H * D_full) + h_offs[:, None].to(tl.int64) * D_full

        x1 = tl.load(k_in_ptr + in_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(k_in_ptr + in_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)

        if USE_NORM:
            w1 = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            ms = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / D_full
            rstd = tl.math.rsqrt(ms + eps)
            tl.store(rstd_ptr + bl * H + h_offs, rstd, mask=h_mask)
            u1 = x1 * rstd[:, None] * w1[None, :]
            u2 = x2 * rstd[:, None] * w2[None, :]
        else:
            u1 = x1
            u2 = x2

        if USE_ROPE:
            if pos < R:
                y1 = u1
                y2 = u2
            elif (not HAS_TOPK) or (pos < L_base):
                p_pos = pos - R
                cos = tl.load(k_base_cos_ptr + p_pos * HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)
                sin = tl.load(k_base_sin_ptr + p_pos * HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                y1 = u1 * cos[None, :] - u2 * sin[None, :]
                y2 = u1 * sin[None, :] + u2 * cos[None, :]
            else:
                tk_idx = pos - L_base
                t_rel = tk_idx // K
                k_i = tk_idx - t_rel * K
                src_tok = tl.load(topk_ptr + b * stride_tb + t_rel * stride_tt + k_i * stride_tk).to(tl.int64)
                src_tok = tl.maximum(tl.minimum(src_tok, HW - 1), 0)
                q_row = (t_rel + 1) * HW + src_tok
                cos = tl.load(q_cos_ptr + q_row * HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)
                sin = tl.load(q_sin_ptr + q_row * HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                y1 = u1 * cos[None, :] - u2 * sin[None, :]
                y2 = u1 * sin[None, :] + u2 * cos[None, :]
        else:
            y1 = u1
            y2 = u2

        # Direct BHLD output write: [B, H, L_kv, D]
        out_base = b * (H * L_kv * D_full) + h_offs[:, None].to(tl.int64) * (L_kv * D_full) + pos * D_full
        tl.store(k_out_ptr + out_base + d_offs[None, :], y1.to(k_out_ptr.dtype.element_ty), mask=mask)
        tl.store(k_out_ptr + out_base + HALF_D + d_offs[None, :], y2.to(k_out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _asymkv_topk_k_norm_rope_bwd_kernel(
        k_in_ptr,           # [B, L_kv, H, D]
        w_ptr,              # [D]
        dy_bhld_ptr,        # [B, H, L_kv, D]
        rstd_ptr,           # [B * L_kv, H] FP32
        k_base_cos_ptr,     # [L_base - R, HALF_D] FP32
        k_base_sin_ptr,     # [L_base - R, HALF_D] FP32
        q_cos_ptr,          # [T * HW, HALF_D] FP32
        q_sin_ptr,          # [T * HW, HALF_D] FP32
        topk_ptr,           # [B, T-1, K] int64
        dx_ptr,             # [B, L_kv, H, D]
        dw_part_ptr,        # [N_CHUNKS, D] FP32 (zero-atomic deterministic reduction!)
        stride_tb, stride_tt, stride_tk,
        B_tot_L, L_kv, L_base, R, HW, K,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        CHUNK_L: tl.constexpr,
        USE_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        HAS_TOPK: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        bl_start = pid * CHUNK_L
        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D
        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        mask = h_mask[:, None] & d_mask[None, :]
        D_full = 2 * HALF_D

        if USE_NORM:
            w1 = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            w2 = tl.load(w_ptr + HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            dw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
            dw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

        for step in range(CHUNK_L):
            bl = bl_start + step
            if bl < B_tot_L:
                b = bl // L_kv
                pos = bl - b * L_kv
                dy_base = b * (H * L_kv * D_full) + h_offs[:, None].to(tl.int64) * (L_kv * D_full) + pos * D_full
                dy1 = tl.load(dy_bhld_ptr + dy_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
                dy2 = tl.load(dy_bhld_ptr + dy_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)

                if USE_ROPE:
                    if pos < R:
                        du1 = dy1
                        du2 = dy2
                    elif (not HAS_TOPK) or (pos < L_base):
                        p_pos = pos - R
                        cos = tl.load(k_base_cos_ptr + p_pos * HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)
                        sin = tl.load(k_base_sin_ptr + p_pos * HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        du1 = dy1 * cos[None, :] + dy2 * sin[None, :]
                        du2 = -dy1 * sin[None, :] + dy2 * cos[None, :]
                    else:
                        tk_idx = pos - L_base
                        t_rel = tk_idx // K
                        k_i = tk_idx - t_rel * K
                        src_tok = tl.load(topk_ptr + b * stride_tb + t_rel * stride_tt + k_i * stride_tk).to(tl.int64)
                        src_tok = tl.maximum(tl.minimum(src_tok, HW - 1), 0)
                        q_row = (t_rel + 1) * HW + src_tok
                        cos = tl.load(q_cos_ptr + q_row * HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)
                        sin = tl.load(q_sin_ptr + q_row * HALF_D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                        du1 = dy1 * cos[None, :] + dy2 * sin[None, :]
                        du2 = -dy1 * sin[None, :] + dy2 * cos[None, :]
                else:
                    du1 = dy1
                    du2 = dy2

                in_base = bl * (H * D_full) + h_offs[:, None].to(tl.int64) * D_full
                if USE_NORM:
                    x1 = tl.load(k_in_ptr + in_base + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
                    x2 = tl.load(k_in_ptr + in_base + HALF_D + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
                    rstd = tl.load(rstd_ptr + bl * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                    xh1 = x1 * rstd[:, None]
                    xh2 = x2 * rstd[:, None]
                    wdu1 = du1 * w1[None, :]
                    wdu2 = du2 * w2[None, :]
                    c = (tl.sum(wdu1 * xh1, axis=1) + tl.sum(wdu2 * xh2, axis=1)) / D_full
                    dx1 = (wdu1 - xh1 * c[:, None]) * rstd[:, None]
                    dx2 = (wdu2 - xh2 * c[:, None]) * rstd[:, None]
                    dw1_acc += tl.sum(tl.where(mask, du1 * xh1, 0.0), axis=0)
                    dw2_acc += tl.sum(tl.where(mask, du2 * xh2, 0.0), axis=0)
                else:
                    dx1 = du1
                    dx2 = du2

                tl.store(dx_ptr + in_base + d_offs[None, :], dx1.to(dx_ptr.dtype.element_ty), mask=mask)
                tl.store(dx_ptr + in_base + HALF_D + d_offs[None, :], dx2.to(dx_ptr.dtype.element_ty), mask=mask)

        if USE_NORM:
            tl.store(dw_part_ptr + pid * D_full + d_offs, dw1_acc, mask=d_mask)
            tl.store(dw_part_ptr + pid * D_full + HALF_D + d_offs, dw2_acc, mask=d_mask)

    @triton.jit
    def _cholesky_solve_64_fwd_kernel(
        a_ptr,          # [B, D, D] FP32 SPD (symmetrized in-kernel: 0.5*(A + A^T))
        rhs_ptr,        # [B, D] FP32
        l_out_ptr,      # [B, D, D] FP32 lower-triangular Cholesky factor
        x_out_ptr,      # [B, D] FP32 solution A^{-1} rhs
        ok_ptr,         # [B] int32 (1 if SPD succeeded else 0)
        D,
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        r_offs = tl.arange(0, BLOCK_D)
        c_offs = tl.arange(0, BLOCK_D)
        r_mask = r_offs < D
        mat_mask = r_mask[:, None] & (c_offs[None, :] < D)

        a_base = a_ptr + b * (D * D)
        A_rc = tl.load(a_base + r_offs[:, None].to(tl.int64) * D + c_offs[None, :].to(tl.int64), mask=mat_mask, other=0.0).to(tl.float32)
        A_cr = tl.load(a_base + c_offs[None, :].to(tl.int64) * D + r_offs[:, None].to(tl.int64), mask=mat_mask, other=0.0).to(tl.float32)
        M = 0.5 * (A_rc + A_cr)
        M = tl.where((r_offs[:, None] == c_offs[None, :]) & (r_offs[:, None] >= D), 1.0, M)

        is_ok = tl.full((), 1, dtype=tl.int32)
        for k in range(D):
            col_k = tl.sum(tl.where(c_offs[None, :] == k, M, 0.0), axis=1)
            diag_k = tl.sum(tl.where(r_offs == k, col_k, 0.0))
            is_ok = tl.where(diag_k > 1e-12, is_ok, 0)
            safe_d = tl.maximum(diag_k, 1e-12)
            lkk = tl.sqrt(safe_d)
            inv_lkk = 1.0 / lkk
            lk = tl.where(r_offs == k, lkk, tl.where(r_offs > k, col_k * inv_lkk, 0.0))
            M = tl.where(
                c_offs[None, :] == k,
                lk[:, None],
                tl.where((r_offs[:, None] > k) & (c_offs[None, :] > k), M - lk[:, None] * lk[None, :], M),
            )

        # Clean strictly upper triangle of L and write to L1-resident output buffer
        L_mat = tl.where(r_offs[:, None] >= c_offs[None, :], M, 0.0)
        l_base = l_out_ptr + b * (D * D)
        tl.store(l_base + r_offs[:, None].to(tl.int64) * D + c_offs[None, :].to(tl.int64), L_mat, mask=mat_mask)
        # Synchronize all warps in the CTA before reading columns back from l_base (prevents intra-CTA RAW race!)
        tl.debug_barrier()

        # Forward & backward triangular solves using fast L1 1D column loads (64x fewer ops than 2D reductions!)
        rhs_v = tl.load(rhs_ptr + b * D + r_offs, mask=r_mask, other=0.0).to(tl.float32)
        y = rhs_v
        for k in range(D):
            lk = tl.load(l_base + r_offs.to(tl.int64) * D + k, mask=r_mask, other=0.0).to(tl.float32)
            lkk = tl.maximum(tl.load(l_base + k * D + k).to(tl.float32), 1e-12)
            yk = tl.sum(tl.where(r_offs == k, y, 0.0)) / lkk
            y = tl.where(r_offs == k, yk, tl.where(r_offs > k, y - yk * lk, y))

        x = y
        for rev in range(D):
            k = D - 1 - rev
            lk = tl.load(l_base + r_offs.to(tl.int64) * D + k, mask=r_mask, other=0.0).to(tl.float32)
            lkk = tl.maximum(tl.load(l_base + k * D + k).to(tl.float32), 1e-12)
            dot_above = tl.sum(tl.where(r_offs > k, lk * x, 0.0))
            xk = (tl.sum(tl.where(r_offs == k, x, 0.0)) - dot_above) / lkk
            x = tl.where(r_offs == k, xk, x)

        x_out = tl.where(is_ok == 1, x, rhs_v)
        tl.store(x_out_ptr + b * D + r_offs, x_out, mask=r_mask)
        tl.store(ok_ptr + b, is_ok)

    @triton.jit
    def _cholesky_solve_64_bwd_kernel(
        l_ptr,          # [B, D, D] FP32 saved Cholesky factor L
        x_ptr,          # [B, D] FP32 saved forward solution x = A^{-1} rhs
        gx_ptr,         # [B, D] FP32 upstream grad_x
        ok_ptr,         # [B] int32
        ga_out_ptr,     # [B, D, D] FP32 symmetrized grad_A = -0.5 * (v x^T + x v^T)
        grhs_out_ptr,   # [B, D] FP32 grad_rhs = v = A^{-1} gx
        D,
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        r_offs = tl.arange(0, BLOCK_D)
        c_offs = tl.arange(0, BLOCK_D)
        r_mask = r_offs < D
        mat_mask = r_mask[:, None] & (c_offs[None, :] < D)

        is_ok = tl.load(ok_ptr + b)
        l_base = l_ptr + b * (D * D)
        x_v = tl.load(x_ptr + b * D + r_offs, mask=r_mask, other=0.0).to(tl.float32)
        gx_v = tl.load(gx_ptr + b * D + r_offs, mask=r_mask, other=0.0).to(tl.float32)

        y = gx_v
        for k in range(D):
            lk = tl.load(l_base + r_offs.to(tl.int64) * D + k, mask=r_mask, other=0.0).to(tl.float32)
            lkk = tl.maximum(tl.load(l_base + k * D + k).to(tl.float32), 1e-12)
            yk = tl.sum(tl.where(r_offs == k, y, 0.0)) / lkk
            y = tl.where(r_offs == k, yk, tl.where(r_offs > k, y - yk * lk, y))

        v = y
        for rev in range(D):
            k = D - 1 - rev
            lk = tl.load(l_base + r_offs.to(tl.int64) * D + k, mask=r_mask, other=0.0).to(tl.float32)
            lkk = tl.maximum(tl.load(l_base + k * D + k).to(tl.float32), 1e-12)
            dot_above = tl.sum(tl.where(r_offs > k, lk * v, 0.0))
            vk = (tl.sum(tl.where(r_offs == k, v, 0.0)) - dot_above) / lkk
            v = tl.where(r_offs == k, vk, v)

        grhs = tl.where(is_ok == 1, v, gx_v)
        ga = tl.where(is_ok == 1, -0.5 * (v[:, None] * x_v[None, :] + x_v[:, None] * v[None, :]), 0.0)
        tl.store(grhs_out_ptr + b * D + r_offs, grhs, mask=r_mask)
        tl.store(ga_out_ptr + b * (D * D) + r_offs[:, None].to(tl.int64) * D + c_offs[None, :].to(tl.int64), ga, mask=mat_mask)


# ---------------------------------------------------------------------------
# Pure-PyTorch Exact References (CPU / FP64 gradcheck / fallback)
# ---------------------------------------------------------------------------

def asymkv_topk_pool_gather_pytorch_ref(
    x_flat: torch.Tensor,
    topk_idx: torch.Tensor,
    T: int,
    H: int,
    W: int,
    n_prefix_tokens: int,
    stride: int,
) -> torch.Tensor:
    """Exact differentiable PyTorch reference for channel-last `AsymKV` 2×2 pool + Top-K gather."""
    B, L_q, C = x_flat.shape
    R = int(n_prefix_tokens)
    HW = int(H) * int(W)
    s = max(1, int(stride))
    if T <= 1 or s <= 1:
        return x_flat.clone()
    prefix_and_t0 = x_flat[:, : R + HW]
    x_rest = x_flat[:, R + HW :]  # [B, (T-1)*HW, C]
    x_rest_4d = x_rest.reshape(B * (T - 1), H, W, C).permute(0, 3, 1, 2).contiguous()
    # Compute avg_pool2d in FP32 when BF16/FP16 for exact parity with Triton FP32 accumulation
    pool_in = x_rest_4d.float() if x_rest_4d.dtype in (torch.bfloat16, torch.float16) else x_rest_4d
    pooled_4d = F.avg_pool2d(pool_in, kernel_size=s, stride=s, ceil_mode=True, count_include_pad=False).to(x_flat.dtype)
    H_k, W_k = pooled_4d.shape[-2], pooled_4d.shape[-1]
    pooled_flat = pooled_4d.permute(0, 2, 3, 1).reshape(B, (T - 1) * H_k * W_k, C)
    K = int(topk_idx.shape[-1])
    if K > 0:
        x_rest_bt = x_rest.reshape(B, T - 1, HW, C)
        idx_clamped = topk_idx.to(device=x_flat.device, dtype=torch.long).clamp(0, HW - 1)
        gathered = x_rest_bt.gather(2, idx_clamped.unsqueeze(-1).expand(B, T - 1, K, C)).reshape(B, (T - 1) * K, C)
        return torch.cat((prefix_and_t0, pooled_flat, gathered), dim=1).contiguous()
    return torch.cat((prefix_and_t0, pooled_flat), dim=1).contiguous()


def asymkv_topk_k_norm_rope_pytorch_ref(
    k: torch.Tensor,
    k_norm_w: torch.Tensor | None,
    k_base_cos: torch.Tensor | None,
    k_base_sin: torch.Tensor | None,
    q_cos: torch.Tensor | None,
    q_sin: torch.Tensor | None,
    topk_idx: torch.Tensor,
    n_prefix_tokens: int,
    l_base: int,
    hw: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact differentiable PyTorch reference for `K` RMSNorm + hybrid AsymKV/TopK 3D-RoPE -> `BHLD`."""
    B, L_kv, H_kv, D = k.shape
    orig_dtype = k.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    x = k.to(dtype=work_dtype)
    if k_norm_w is not None:
        ms = x.pow(2).mean(dim=-1, keepdim=True)
        rstd = torch.rsqrt(ms + float(eps))
        x = x * rstd * k_norm_w.to(dtype=work_dtype).view(1, 1, 1, D)
    if k_base_cos is not None and k_base_sin is not None:
        R = int(n_prefix_tokens)
        L_b = int(l_base)
        K_tok = int(topk_idx.shape[-1]) if topk_idx.numel() > 0 else 0
        parts: list[torch.Tensor] = []
        if R > 0:
            parts.append(x[:, :R])
        if L_b > R:
            xb = x[:, R:L_b]
            cb = k_base_cos[: L_b - R].to(dtype=work_dtype)[None, :, None, :]
            sb = k_base_sin[: L_b - R].to(dtype=work_dtype)[None, :, None, :]
            xb1, xb2 = xb.chunk(2, dim=-1)
            parts.append(torch.cat((xb1 * cb - xb2 * sb, xb1 * sb + xb2 * cb), dim=-1))
        if L_kv > L_b and K_tok > 0:
            assert q_cos is not None and q_sin is not None
            xt = x[:, L_b:]  # [B, (T-1)*K, H_kv, D]
            t_rest = int(topk_idx.shape[1])
            t_off = (torch.arange(1, t_rest + 1, device=k.device, dtype=torch.long) * int(hw)).view(1, t_rest, 1)
            q_rows = (t_off + topk_idx.to(device=k.device, dtype=torch.long).clamp(0, int(hw) - 1)).reshape(-1)
            ct = q_cos.index_select(0, q_rows).view(B, t_rest * K_tok, 1, D // 2).to(dtype=work_dtype)
            st = q_sin.index_select(0, q_rows).view(B, t_rest * K_tok, 1, D // 2).to(dtype=work_dtype)
            xt1, xt2 = xt.chunk(2, dim=-1)
            parts.append(torch.cat((xt1 * ct - xt2 * st, xt1 * st + xt2 * ct), dim=-1))
        x = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
    return x.to(dtype=orig_dtype).transpose(1, 2).contiguous()


# ---------------------------------------------------------------------------
# Isolated Custom Op Registrations (`gen9_hr64_asymkv`)
# ---------------------------------------------------------------------------

def _use_triton_pool(x: torch.Tensor, stride: int) -> bool:
    return (
        _HAS_TRITON
        and x.is_cuda
        and x.numel() > 0
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and int(stride) >= 2
        and int(stride) <= 4
    )


def _use_triton_k_rope(k: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and k.is_cuda
        and k.numel() > 0
        and k.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (k.shape[-1] % 2 == 0)
        and (k.shape[-1] <= 512)
        and (k.shape[-2] <= 64)
    )


@torch.library.custom_op("gen9_hr64_asymkv::asymkv_topk_pool_gather_v1", mutates_args=())
def _asymkv_topk_pool_gather_fwd_op(
    x_flat: torch.Tensor,
    topk_idx: torch.Tensor,
    T: int,
    H: int,
    W: int,
    n_prefix_tokens: int,
    stride: int,
    unique_indices: bool = True,
) -> torch.Tensor:
    B, L_q, C = x_flat.shape
    R = int(n_prefix_tokens)
    HW = int(H) * int(W)
    s = max(1, int(stride))
    if T <= 1 or s <= 1:
        return x_flat.clone()
    H_k = (int(H) + s - 1) // s
    W_k = (int(W) + s - 1) // s
    K = int(topk_idx.shape[-1]) if topk_idx.ndim == 3 else 0
    L_base = R + HW + (int(T) - 1) * H_k * W_k
    L_kv = L_base + (int(T) - 1) * K
    if x_flat.numel() == 0 or B == 0 or C == 0:
        return x_flat.new_empty((B, L_kv, C))
    if not _use_triton_pool(x_flat, s):
        return asymkv_topk_pool_gather_pytorch_ref(x_flat, topk_idx, T, H, W, R, s)

    x_c = x_flat.contiguous()
    tk_c = topk_idx.contiguous() if K > 0 else x_flat.new_zeros((B, max(1, int(T) - 1), 1), dtype=torch.long)
    out = x_c.new_empty((B, L_kv, C))
    BLOCK_C = 128
    grid = (B * L_kv, triton.cdiv(C, BLOCK_C), 1)
    ckey = ("pool_fwd", x_c.device.index, x_c.dtype, s, BLOCK_C, B, L_q, L_base, L_kv, R, int(H), int(W), K, C)
    _fast_triton_launch(
        _asymkv_topk_pool_gather_fwd_kernel,
        grid,
        ckey,
        x_c,
        tk_c,
        out,
        x_c.stride(0),
        x_c.stride(1),
        tk_c.stride(0),
        tk_c.stride(1),
        tk_c.stride(2),
        out.stride(0),
        out.stride(1),
        L_q,
        L_base,
        L_kv,
        R,
        int(H),
        int(W),
        HW,
        H_k,
        W_k,
        H_k * W_k,
        K,
        C,
        STRIDE=s,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return out


@_asymkv_topk_pool_gather_fwd_op.register_fake
def _asymkv_topk_pool_gather_fwd_fake(
    x_flat: torch.Tensor,
    topk_idx: torch.Tensor,
    T: int,
    H: int,
    W: int,
    n_prefix_tokens: int,
    stride: int,
    unique_indices: bool = True,
) -> torch.Tensor:
    B, L_q, C = x_flat.shape
    R = int(n_prefix_tokens)
    s = max(1, int(stride))
    if T <= 1 or s <= 1:
        return x_flat.new_empty((B, L_q, C))
    H_k = (int(H) + s - 1) // s
    W_k = (int(W) + s - 1) // s
    K = int(topk_idx.shape[-1]) if topk_idx.ndim == 3 else 0
    L_kv = R + int(H) * int(W) + (int(T) - 1) * (H_k * W_k + K)
    return x_flat.new_empty((B, L_kv, C))


@torch.library.custom_op("gen9_hr64_asymkv::asymkv_topk_pool_gather_v1_bwd", mutates_args=())
def _asymkv_topk_pool_gather_bwd_op(
    grad_kv: torch.Tensor,
    topk_idx: torch.Tensor,
    L_q: int,
    T: int,
    H: int,
    W: int,
    n_prefix_tokens: int,
    stride: int,
    unique_indices: bool = True,
) -> torch.Tensor:
    B, L_kv, C = grad_kv.shape
    R = int(n_prefix_tokens)
    HW = int(H) * int(W)
    s = max(1, int(stride))
    if T <= 1 or s <= 1:
        return grad_kv.clone()
    if grad_kv.numel() == 0 or B == 0 or C == 0:
        return grad_kv.new_empty((B, int(L_q), C))
    H_k = (int(H) + s - 1) // s
    W_k = (int(W) + s - 1) // s
    K = int(topk_idx.shape[-1]) if topk_idx.ndim == 3 else 0
    L_base = R + HW + (int(T) - 1) * H_k * W_k

    if not _use_triton_pool(grad_kv, s):
        # Exact closed-form analytic PyTorch backward (works inside custom_op dispatcher & FP64 gradcheck!)
        work_dt = torch.float64 if grad_kv.dtype == torch.float64 else torch.float32
        gk = grad_kv.to(dtype=work_dt)
        gx = gk.new_zeros((B, int(L_q), C))
        gx[:, : R + HW] = gk[:, : R + HW]
        y_idx = torch.arange(int(H), device=grad_kv.device, dtype=torch.long)
        x_idx = torch.arange(int(W), device=grad_kv.device, dtype=torch.long)
        hy = y_idx // s
        wx = x_idx // s
        cnt_h = (torch.minimum((hy + 1) * s, torch.full_like(hy, int(H))) - hy * s).to(work_dt)
        cnt_w = (torch.minimum((wx + 1) * s, torch.full_like(wx, int(W))) - wx * s).to(work_dt)
        inv_cnt = 1.0 / (cnt_h[:, None] * cnt_w[None, :])  # (H, W)
        g_pool_hw = gk[:, R + HW : L_base].reshape(B, int(T) - 1, H_k, W_k, C)
        gx_rest = g_pool_hw[:, :, hy][:, :, :, wx] * inv_cnt.view(1, 1, int(H), int(W), 1)
        gx_bt = gx_rest.reshape(B, int(T) - 1, HW, C)
        if K > 0:
            g_tk = gk[:, L_base:].reshape(B, int(T) - 1, K, C)
            idx_c = topk_idx.to(device=grad_kv.device, dtype=torch.long).clamp(0, HW - 1)
            gx_bt = gx_bt.scatter_add(2, idx_c.unsqueeze(-1).expand(B, int(T) - 1, K, C), g_tk)
        gx[:, R + HW :] = gx_bt.reshape(B, (int(T) - 1) * HW, C)
        return gx.to(dtype=grad_kv.dtype)

    gkv_c = grad_kv.contiguous()
    gx = gkv_c.new_empty((B, int(L_q), C))
    BLOCK_C = 128
    grid_pool = (B * int(L_q), triton.cdiv(C, BLOCK_C), 1)
    ckey_p = ("pool_bwd", gkv_c.device.index, gkv_c.dtype, s, BLOCK_C, B, int(L_q), L_kv, R, int(H), int(W), C)
    _fast_triton_launch(
        _asymkv_pool_bwd_kernel,
        grid_pool,
        ckey_p,
        gkv_c,
        gx,
        gkv_c.stride(0),
        gkv_c.stride(1),
        gx.stride(0),
        gx.stride(1),
        int(L_q),
        R,
        int(H),
        int(W),
        HW,
        H_k,
        W_k,
        H_k * W_k,
        C,
        STRIDE=s,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    if K > 0:
        if unique_indices:
            tk_c = topk_idx.contiguous()
            grid_tk = (B * (int(T) - 1) * K, triton.cdiv(C, BLOCK_C), 1)
            ckey_tk = ("topk_bwd_u", gkv_c.device.index, gkv_c.dtype, BLOCK_C, B, int(L_q), L_kv, L_base, R, HW, int(T) - 1, K, C)
            _fast_triton_launch(
                _asymkv_topk_scatter_bwd_unique_kernel,
                grid_tk,
                ckey_tk,
                gkv_c,
                tk_c,
                gx,
                gkv_c.stride(0),
                gkv_c.stride(1),
                tk_c.stride(0),
                tk_c.stride(1),
                tk_c.stride(2),
                gx.stride(0),
                gx.stride(1),
                L_base,
                R,
                HW,
                int(T) - 1,
                K,
                C,
                BLOCK_C=BLOCK_C,
                num_warps=4,
            )
        else:
            g_tk = gkv_c[:, L_base:].float().reshape(B, int(T) - 1, K, C)
            gx_bt = gx[:, R + HW :].float().reshape(B, int(T) - 1, HW, C)
            idx_c = topk_idx.to(device=grad_kv.device, dtype=torch.long).clamp(0, HW - 1)
            gx_bt.scatter_add_(2, idx_c.unsqueeze(-1).expand(B, int(T) - 1, K, C), g_tk)
            gx[:, R + HW :] = gx_bt.reshape(B, (int(T) - 1) * HW, C).to(dtype=gx.dtype)
    return gx


@_asymkv_topk_pool_gather_bwd_op.register_fake
def _asymkv_topk_pool_gather_bwd_fake(
    grad_kv: torch.Tensor,
    topk_idx: torch.Tensor,
    L_q: int,
    T: int,
    H: int,
    W: int,
    n_prefix_tokens: int,
    stride: int,
    unique_indices: bool = True,
) -> torch.Tensor:
    B, _, C = grad_kv.shape
    return grad_kv.new_empty((B, int(L_q), C))


def _asymkv_pool_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x_flat, topk_idx, T, H, W, n_prefix_tokens, stride, unique_indices = inputs
    ctx.save_for_backward(topk_idx)
    ctx.L_q = int(x_flat.shape[1])
    ctx.T = int(T)
    ctx.H = int(H)
    ctx.W = int(W)
    ctx.R = int(n_prefix_tokens)
    ctx.stride = int(stride)
    ctx.unique_indices = bool(unique_indices)
    ctx.x_dtype = x_flat.dtype


def _asymkv_pool_autograd_bwd(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
    (topk_idx,) = ctx.saved_tensors
    g_in = grad_out.to(dtype=ctx.x_dtype) if grad_out.dtype != ctx.x_dtype else grad_out
    gx = _asymkv_topk_pool_gather_bwd_op(
        g_in, topk_idx, ctx.L_q, ctx.T, ctx.H, ctx.W, ctx.R, ctx.stride, ctx.unique_indices
    )
    return gx, None, None, None, None, None, None, None


_asymkv_topk_pool_gather_fwd_op.register_autograd(_asymkv_pool_autograd_bwd, setup_context=_asymkv_pool_setup_ctx)


@torch.library.custom_op("gen9_hr64_asymkv::asymkv_topk_k_norm_rope_v1", mutates_args=())
def _asymkv_topk_k_norm_rope_fwd_op(
    k: torch.Tensor,
    k_norm_w: torch.Tensor | None,
    k_base_cos: torch.Tensor | None,
    k_base_sin: torch.Tensor | None,
    q_cos: torch.Tensor | None,
    q_sin: torch.Tensor | None,
    topk_idx: torch.Tensor,
    n_prefix_tokens: int,
    l_base: int,
    hw: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, L_kv, H_kv, D = k.shape
    rstd = k.new_empty((B * L_kv, H_kv), dtype=torch.float32)
    if k.numel() == 0 or B == 0 or L_kv == 0:
        return k.new_empty((B, H_kv, L_kv, D)), rstd
    if not _use_triton_k_rope(k):
        if k_norm_w is not None:
            work_dt = torch.float64 if k.dtype == torch.float64 else torch.float32
            ms = k.to(dtype=work_dt).pow(2).mean(dim=-1)
            rstd = torch.rsqrt(ms + float(eps)).reshape(B * L_kv, H_kv).to(dtype=torch.float32)
        out_bhld = asymkv_topk_k_norm_rope_pytorch_ref(
            k, k_norm_w, k_base_cos, k_base_sin, q_cos, q_sin, topk_idx, n_prefix_tokens, l_base, hw, eps
        )
        return out_bhld, rstd

    k_c = k.contiguous()
    use_norm = k_norm_w is not None
    use_rope = (k_base_cos is not None) and (k_base_sin is not None)
    K_tok = int(topk_idx.shape[-1]) if topk_idx.numel() > 0 else 0
    has_topk = use_rope and (L_kv > int(l_base)) and (K_tok > 0) and (q_cos is not None) and (q_sin is not None)

    w_c = k_norm_w.contiguous() if use_norm else k_c.new_empty((1,))
    kbc = k_base_cos.contiguous() if use_rope else k_c.new_empty((1,), dtype=torch.float32)
    kbs = k_base_sin.contiguous() if use_rope else k_c.new_empty((1,), dtype=torch.float32)
    qc = q_cos.contiguous() if has_topk else kbc
    qs = q_sin.contiguous() if has_topk else kbs
    tk_c = topk_idx.contiguous() if has_topk else k_c.new_zeros((B, 1, 1), dtype=torch.long)

    out_bhld = k_c.new_empty((B, H_kv, L_kv, D))
    HALF_D = D // 2
    BLOCK_H = max(1, 1 << (H_kv - 1).bit_length())
    BLOCK_HD = max(16, 1 << (HALF_D - 1).bit_length())
    grid = (B * L_kv, 1, 1)
    ckey = (
        "k_nr_fwd",
        k_c.device.index,
        k_c.dtype,
        w_c.dtype if use_norm else None,
        B,
        L_kv,
        int(l_base),
        int(n_prefix_tokens),
        int(hw),
        K_tok,
        H_kv,
        HALF_D,
        float(eps),
        use_norm,
        use_rope,
        has_topk,
    )
    _fast_triton_launch(
        _asymkv_topk_k_norm_rope_fwd_kernel,
        grid,
        ckey,
        k_c,
        w_c,
        kbc,
        kbs,
        qc,
        qs,
        tk_c,
        out_bhld,
        rstd,
        tk_c.stride(0),
        tk_c.stride(1),
        tk_c.stride(2),
        L_kv,
        int(l_base),
        int(n_prefix_tokens),
        int(hw),
        max(1, K_tok),
        H=H_kv,
        HALF_D=HALF_D,
        eps=float(eps),
        USE_NORM=use_norm,
        USE_ROPE=use_rope,
        HAS_TOPK=has_topk,
        BLOCK_H=BLOCK_H,
        BLOCK_HD=BLOCK_HD,
        num_warps=4,
    )
    return out_bhld, rstd


@_asymkv_topk_k_norm_rope_fwd_op.register_fake
def _asymkv_topk_k_norm_rope_fwd_fake(
    k: torch.Tensor,
    k_norm_w: torch.Tensor | None,
    k_base_cos: torch.Tensor | None,
    k_base_sin: torch.Tensor | None,
    q_cos: torch.Tensor | None,
    q_sin: torch.Tensor | None,
    topk_idx: torch.Tensor,
    n_prefix_tokens: int,
    l_base: int,
    hw: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, L_kv, H_kv, D = k.shape
    return k.new_empty((B, H_kv, L_kv, D)), k.new_empty((B * L_kv, H_kv), dtype=torch.float32)


@torch.library.custom_op("gen9_hr64_asymkv::asymkv_topk_k_norm_rope_v1_bwd", mutates_args=())
def _asymkv_topk_k_norm_rope_bwd_op(
    grad_bhld: torch.Tensor,
    k: torch.Tensor,
    rstd: torch.Tensor,
    k_norm_w: torch.Tensor | None,
    k_base_cos: torch.Tensor | None,
    k_base_sin: torch.Tensor | None,
    q_cos: torch.Tensor | None,
    q_sin: torch.Tensor | None,
    topk_idx: torch.Tensor,
    n_prefix_tokens: int,
    l_base: int,
    hw: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, L_kv, H_kv, D = k.shape
    use_norm = k_norm_w is not None
    w_dtype = k_norm_w.dtype if use_norm else k.dtype
    if k.numel() == 0 or B == 0 or L_kv == 0:
        return k.new_empty((B, L_kv, H_kv, D)), k.new_zeros((D,), dtype=w_dtype)

    if not _use_triton_k_rope(k):
        # Exact closed-form analytic PyTorch backward (works inside custom_op dispatcher & FP64 gradcheck!)
        work_dt = torch.float64 if k.dtype == torch.float64 else torch.float32
        dy = grad_bhld.transpose(1, 2).to(dtype=work_dt)  # [B, L_kv, H_kv, D]
        if k_base_cos is not None and k_base_sin is not None:
            R = int(n_prefix_tokens)
            L_b = int(l_base)
            K_tok = int(topk_idx.shape[-1]) if topk_idx.numel() > 0 else 0
            parts: list[torch.Tensor] = []
            if R > 0:
                parts.append(dy[:, :R])
            if L_b > R:
                dyb = dy[:, R:L_b]
                cb = k_base_cos[: L_b - R].to(dtype=work_dt)[None, :, None, :]
                sb = k_base_sin[: L_b - R].to(dtype=work_dt)[None, :, None, :]
                dyb1, dyb2 = dyb.chunk(2, dim=-1)
                parts.append(torch.cat((dyb1 * cb + dyb2 * sb, -dyb1 * sb + dyb2 * cb), dim=-1))
            if L_kv > L_b and K_tok > 0:
                assert q_cos is not None and q_sin is not None
                dyt = dy[:, L_b:]
                t_rest = int(topk_idx.shape[1])
                t_off = (torch.arange(1, t_rest + 1, device=k.device, dtype=torch.long) * int(hw)).view(1, t_rest, 1)
                q_rows = (t_off + topk_idx.to(device=k.device, dtype=torch.long).clamp(0, int(hw) - 1)).reshape(-1)
                ct = q_cos.index_select(0, q_rows).view(B, t_rest * K_tok, 1, D // 2).to(dtype=work_dt)
                st = q_sin.index_select(0, q_rows).view(B, t_rest * K_tok, 1, D // 2).to(dtype=work_dt)
                dyt1, dyt2 = dyt.chunk(2, dim=-1)
                parts.append(torch.cat((dyt1 * ct + dyt2 * st, -dyt1 * st + dyt2 * ct), dim=-1))
            du = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        else:
            du = dy

        if use_norm:
            assert k_norm_w is not None
            x = k.to(dtype=work_dt)
            w = k_norm_w.to(dtype=work_dt).view(1, 1, 1, D)
            rs = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + float(eps))
            xh = x * rs
            wdu = du * w
            c = (wdu * xh).mean(dim=-1, keepdim=True)
            dk = ((wdu - xh * c) * rs).to(dtype=k.dtype)
            dw = (du * xh).sum(dim=(0, 1, 2)).to(dtype=w_dtype)
        else:
            dk = du.to(dtype=k.dtype)
            dw = k.new_zeros((D,), dtype=w_dtype)
        return dk, dw

    k_c = k.contiguous()
    dy_c = grad_bhld.to(dtype=k_c.dtype).contiguous() if grad_bhld.dtype != k_c.dtype else grad_bhld.contiguous()
    rstd_c = rstd.contiguous()
    use_rope = (k_base_cos is not None) and (k_base_sin is not None)
    K_tok = int(topk_idx.shape[-1]) if topk_idx.numel() > 0 else 0
    has_topk = use_rope and (L_kv > int(l_base)) and (K_tok > 0) and (q_cos is not None) and (q_sin is not None)

    w_c = k_norm_w.contiguous() if use_norm else k_c.new_empty((1,))
    kbc = k_base_cos.contiguous() if use_rope else k_c.new_empty((1,), dtype=torch.float32)
    kbs = k_base_sin.contiguous() if use_rope else k_c.new_empty((1,), dtype=torch.float32)
    qc = q_cos.contiguous() if has_topk else kbc
    qs = q_sin.contiguous() if has_topk else kbs
    tk_c = topk_idx.contiguous() if has_topk else k_c.new_zeros((B, 1, 1), dtype=torch.long)

    dx = k_c.new_empty((B, L_kv, H_kv, D))
    B_tot_L = B * L_kv
    CHUNK_L = 64
    n_chunks = triton.cdiv(B_tot_L, CHUNK_L)
    dw_part = k_c.new_empty((n_chunks, D), dtype=torch.float32) if use_norm else k_c.new_empty((1, 1), dtype=torch.float32)

    HALF_D = D // 2
    BLOCK_H = max(1, 1 << (H_kv - 1).bit_length())
    BLOCK_HD = max(16, 1 << (HALF_D - 1).bit_length())
    grid = (n_chunks, 1, 1)
    ckey = (
        "k_nr_bwd",
        k_c.device.index,
        k_c.dtype,
        w_c.dtype if use_norm else None,
        B,
        L_kv,
        int(l_base),
        int(n_prefix_tokens),
        int(hw),
        K_tok,
        H_kv,
        HALF_D,
        CHUNK_L,
        use_norm,
        use_rope,
        has_topk,
    )
    _fast_triton_launch(
        _asymkv_topk_k_norm_rope_bwd_kernel,
        grid,
        ckey,
        k_c,
        w_c,
        dy_c,
        rstd_c,
        kbc,
        kbs,
        qc,
        qs,
        tk_c,
        dx,
        dw_part,
        tk_c.stride(0),
        tk_c.stride(1),
        tk_c.stride(2),
        B_tot_L,
        L_kv,
        int(l_base),
        int(n_prefix_tokens),
        int(hw),
        max(1, K_tok),
        H=H_kv,
        HALF_D=HALF_D,
        CHUNK_L=CHUNK_L,
        USE_NORM=use_norm,
        USE_ROPE=use_rope,
        HAS_TOPK=has_topk,
        BLOCK_H=BLOCK_H,
        BLOCK_HD=BLOCK_HD,
        num_warps=4,
    )
    dw = dw_part.sum(dim=0).to(dtype=w_dtype) if use_norm else k_c.new_zeros((D,), dtype=w_dtype)
    return dx, dw


@_asymkv_topk_k_norm_rope_bwd_op.register_fake
def _asymkv_topk_k_norm_rope_bwd_fake(
    grad_bhld: torch.Tensor,
    k: torch.Tensor,
    rstd: torch.Tensor,
    k_norm_w: torch.Tensor | None,
    k_base_cos: torch.Tensor | None,
    k_base_sin: torch.Tensor | None,
    q_cos: torch.Tensor | None,
    q_sin: torch.Tensor | None,
    topk_idx: torch.Tensor,
    n_prefix_tokens: int,
    l_base: int,
    hw: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, L_kv, H_kv, D = k.shape
    w_dtype = k_norm_w.dtype if k_norm_w is not None else k.dtype
    return k.new_empty((B, L_kv, H_kv, D)), k.new_empty((D,), dtype=w_dtype)


def _k_norm_rope_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    k, k_norm_w, k_base_cos, k_base_sin, q_cos, q_sin, topk_idx, R, l_base, hw, eps = inputs
    _, rstd = output
    ctx.save_for_backward(k, rstd, k_norm_w, k_base_cos, k_base_sin, q_cos, q_sin, topk_idx)
    ctx.R = int(R)
    ctx.l_base = int(l_base)
    ctx.hw = int(hw)
    ctx.eps = float(eps)
    ctx.has_w = k_norm_w is not None


def _k_norm_rope_autograd_bwd(ctx: Any, grad_bhld: torch.Tensor, _grad_rstd: torch.Tensor | None) -> tuple[Any, ...]:
    k, rstd, k_norm_w, k_base_cos, k_base_sin, q_cos, q_sin, topk_idx = ctx.saved_tensors
    dk, dw = _asymkv_topk_k_norm_rope_bwd_op(
        grad_bhld, k, rstd, k_norm_w, k_base_cos, k_base_sin, q_cos, q_sin, topk_idx, ctx.R, ctx.l_base, ctx.hw, ctx.eps
    )
    return dk, (dw if ctx.has_w else None), None, None, None, None, None, None, None, None, None


_asymkv_topk_k_norm_rope_fwd_op.register_autograd(_k_norm_rope_autograd_bwd, setup_context=_k_norm_rope_setup_ctx)

# Explicit `AutocastCUDA` registrations (matches active CUDA autocast dtype cleanly with 0 fallback warnings!)
_GEN9_HR64_AUTOCAST_LIB = torch.library.Library("gen9_hr64_asymkv", "IMPL")


def _pool_fwd_autocast(
    x_flat: torch.Tensor,
    topk_idx: torch.Tensor,
    T: int,
    H: int,
    W: int,
    n_prefix_tokens: int,
    stride: int,
    unique_indices: bool = True,
) -> torch.Tensor:
    dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x_flat.dtype
    x_in = x_flat.to(dtype=dt) if (x_flat.is_cuda and x_flat.dtype != dt) else x_flat
    with torch.amp.autocast("cuda", enabled=False):
        return _asymkv_topk_pool_gather_fwd_op(x_in, topk_idx, T, H, W, n_prefix_tokens, stride, unique_indices)


def _pool_bwd_autocast(
    grad_kv: torch.Tensor,
    topk_idx: torch.Tensor,
    L_q: int,
    T: int,
    H: int,
    W: int,
    n_prefix_tokens: int,
    stride: int,
    unique_indices: bool = True,
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _asymkv_topk_pool_gather_bwd_op(
            grad_kv, topk_idx, L_q, T, H, W, n_prefix_tokens, stride, unique_indices
        )


def _k_rope_fwd_autocast(
    k: torch.Tensor,
    k_norm_w: torch.Tensor | None,
    k_base_cos: torch.Tensor | None,
    k_base_sin: torch.Tensor | None,
    q_cos: torch.Tensor | None,
    q_sin: torch.Tensor | None,
    topk_idx: torch.Tensor,
    n_prefix_tokens: int,
    l_base: int,
    hw: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else k.dtype
    k_in = k.to(dtype=dt) if (k.is_cuda and k.dtype != dt) else k
    with torch.amp.autocast("cuda", enabled=False):
        return _asymkv_topk_k_norm_rope_fwd_op(
            k_in, k_norm_w, k_base_cos, k_base_sin, q_cos, q_sin, topk_idx, n_prefix_tokens, l_base, hw, eps
        )


def _k_rope_bwd_autocast(
    grad_bhld: torch.Tensor,
    k: torch.Tensor,
    rstd: torch.Tensor,
    k_norm_w: torch.Tensor | None,
    k_base_cos: torch.Tensor | None,
    k_base_sin: torch.Tensor | None,
    q_cos: torch.Tensor | None,
    q_sin: torch.Tensor | None,
    topk_idx: torch.Tensor,
    n_prefix_tokens: int,
    l_base: int,
    hw: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _asymkv_topk_k_norm_rope_bwd_op(
            grad_bhld, k, rstd, k_norm_w, k_base_cos, k_base_sin, q_cos, q_sin, topk_idx, n_prefix_tokens, l_base, hw, eps
        )


_GEN9_HR64_AUTOCAST_LIB.impl("asymkv_topk_pool_gather_v1", _pool_fwd_autocast, "AutocastCUDA")
_GEN9_HR64_AUTOCAST_LIB.impl("asymkv_topk_pool_gather_v1_bwd", _pool_bwd_autocast, "AutocastCUDA")
_GEN9_HR64_AUTOCAST_LIB.impl("asymkv_topk_k_norm_rope_v1", _k_rope_fwd_autocast, "AutocastCUDA")
_GEN9_HR64_AUTOCAST_LIB.impl("asymkv_topk_k_norm_rope_v1_bwd", _k_rope_bwd_autocast, "AutocastCUDA")


def _use_triton_chol64(a: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and a.is_cuda
        and a.numel() > 0
        and a.dtype == torch.float32
        and a.ndim == 3
        and a.shape[1] == a.shape[2]
        and 1 <= int(a.shape[1]) <= 64
    )


@torch.library.custom_op("gen9_hr64_asymkv::cholesky_solve_64_v1", mutates_args=())
def _cholesky_solve_64_fwd_op(a: torch.Tensor, rhs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, D, _ = a.shape
    if a.numel() == 0 or B == 0 or D == 0:
        return rhs.new_empty((B, D)), a.new_empty((B, D, D)), a.new_ones((B,), dtype=torch.int32)
    if not _use_triton_chol64(a):
        work_dt = torch.float64 if (a.dtype == torch.float64 or rhs.dtype == torch.float64) else torch.float32
        a_w = a.to(dtype=work_dt)
        rhs_w = rhs.to(dtype=work_dt)
        a_sym = 0.5 * (a_w + a_w.transpose(-1, -2))
        L_chol, info = torch.linalg.cholesky_ex(a_sym, check_errors=False)
        x_raw = torch.cholesky_solve(rhs_w.unsqueeze(-1), L_chol).squeeze(-1)
        ok_bool = info == 0
        x = torch.where(ok_bool.unsqueeze(-1), x_raw, rhs_w)
        return x.to(dtype=rhs.dtype), L_chol.to(dtype=a.dtype), ok_bool.to(dtype=torch.int32)

    a_c = a.contiguous()
    rhs_c = rhs.to(dtype=torch.float32).contiguous()
    L_out = a_c.new_empty((B, D, D))
    x_out = a_c.new_empty((B, D))
    ok_out = a_c.new_empty((B,), dtype=torch.int32)
    BLOCK_D = max(16, 1 << (D - 1).bit_length())
    nw = 8 if BLOCK_D >= 64 else 4
    grid = (B, 1, 1)
    ckey = ("chol64_fwd", a_c.device.index, B, D, BLOCK_D, nw)
    _fast_triton_launch(
        _cholesky_solve_64_fwd_kernel,
        grid,
        ckey,
        a_c,
        rhs_c,
        L_out,
        x_out,
        ok_out,
        D,
        BLOCK_D=BLOCK_D,
        num_warps=nw,
    )
    x_ret = x_out.to(dtype=rhs.dtype) if rhs.dtype != x_out.dtype else x_out
    return x_ret, L_out, ok_out


@_cholesky_solve_64_fwd_op.register_fake
def _cholesky_solve_64_fwd_fake(a: torch.Tensor, rhs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, D, _ = a.shape
    return rhs.new_empty((B, D)), a.new_empty((B, D, D)), a.new_empty((B,), dtype=torch.int32)


@torch.library.custom_op("gen9_hr64_asymkv::cholesky_solve_64_v1_bwd", mutates_args=())
def _cholesky_solve_64_bwd_op(
    grad_x: torch.Tensor,
    L_chol: torch.Tensor,
    x_sol: torch.Tensor,
    ok: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, D, _ = L_chol.shape
    if L_chol.numel() == 0 or B == 0 or D == 0:
        return L_chol.new_empty((B, D, D)), grad_x.new_empty((B, D))
    if not _use_triton_chol64(L_chol):
        work_dt = torch.float64 if (L_chol.dtype == torch.float64 or grad_x.dtype == torch.float64) else torch.float32
        L_w = L_chol.to(dtype=work_dt)
        x_w = x_sol.to(dtype=work_dt)
        gx_w = grad_x.to(dtype=work_dt)
        v = torch.cholesky_solve(gx_w.unsqueeze(-1), L_w).squeeze(-1)
        ok_b = (ok == 1)
        grhs = torch.where(ok_b.unsqueeze(-1), v, gx_w)
        ga_sym = -0.5 * (v.unsqueeze(-1) * x_w.unsqueeze(-2) + x_w.unsqueeze(-1) * v.unsqueeze(-2))
        ga = torch.where(ok_b.view(B, 1, 1), ga_sym, torch.zeros_like(L_w))
        return ga.to(dtype=L_chol.dtype), grhs.to(dtype=grad_x.dtype)

    L_c = L_chol.contiguous()
    x_c = x_sol.to(dtype=torch.float32).contiguous()
    gx_c = grad_x.to(dtype=torch.float32).contiguous()
    ok_c = ok.contiguous()
    ga_out = L_c.new_empty((B, D, D))
    grhs_out = L_c.new_empty((B, D))
    BLOCK_D = max(16, 1 << (D - 1).bit_length())
    nw = 8 if BLOCK_D >= 64 else 4
    grid = (B, 1, 1)
    ckey = ("chol64_bwd", L_c.device.index, B, D, BLOCK_D, nw)
    _fast_triton_launch(
        _cholesky_solve_64_bwd_kernel,
        grid,
        ckey,
        L_c,
        x_c,
        gx_c,
        ok_c,
        ga_out,
        grhs_out,
        D,
        BLOCK_D=BLOCK_D,
        num_warps=nw,
    )
    grhs_ret = grhs_out.to(dtype=grad_x.dtype) if grad_x.dtype != grhs_out.dtype else grhs_out
    return ga_out, grhs_ret


@_cholesky_solve_64_bwd_op.register_fake
def _cholesky_solve_64_bwd_fake(
    grad_x: torch.Tensor,
    L_chol: torch.Tensor,
    x_sol: torch.Tensor,
    ok: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, D, _ = L_chol.shape
    return L_chol.new_empty((B, D, D)), grad_x.new_empty((B, D))


def _chol64_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x_sol, L_chol, ok = output
    ctx.save_for_backward(L_chol, x_sol, ok)


def _chol64_autograd_bwd(
    ctx: Any, grad_x: torch.Tensor, _grad_L: torch.Tensor | None, _grad_ok: torch.Tensor | None
) -> tuple[Any, ...]:
    L_chol, x_sol, ok = ctx.saved_tensors
    ga, grhs = _cholesky_solve_64_bwd_op(grad_x, L_chol, x_sol, ok)
    return ga, grhs


_cholesky_solve_64_fwd_op.register_autograd(_chol64_autograd_bwd, setup_context=_chol64_setup_ctx)


def _chol64_fwd_autocast(a: torch.Tensor, rhs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        a_in = a if a.dtype in (torch.float32, torch.float64) else a.float()
        rhs_in = rhs if rhs.dtype in (torch.float32, torch.float64) else rhs.float()
        return _cholesky_solve_64_fwd_op(a_in, rhs_in)


def _chol64_bwd_autocast(
    grad_x: torch.Tensor, L_chol: torch.Tensor, x_sol: torch.Tensor, ok: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        gx_in = grad_x if grad_x.dtype in (torch.float32, torch.float64) else grad_x.float()
        L_in = L_chol if L_chol.dtype in (torch.float32, torch.float64) else L_chol.float()
        x_in = x_sol if x_sol.dtype in (torch.float32, torch.float64) else x_sol.float()
        return _cholesky_solve_64_bwd_op(gx_in, L_in, x_in, ok)


_GEN9_HR64_AUTOCAST_LIB.impl("cholesky_solve_64_v1", _chol64_fwd_autocast, "AutocastCUDA")
_GEN9_HR64_AUTOCAST_LIB.impl("cholesky_solve_64_v1_bwd", _chol64_bwd_autocast, "AutocastCUDA")


def cholesky_solve_64_spd(a: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """1-CTA Pure-Triton SPD `D<=64` Cholesky solve `A^{-1} rhs` (`~80x` faster than cuSOLVER on B=4, 64x64!)."""
    x_sol, _, _ = _cholesky_solve_64_fwd_op(a, rhs)
    return x_sol


def asymkv_topk_pool_gather(
    x_flat: torch.Tensor,
    topk_idx: torch.Tensor,
    thw: tuple[int, int, int],
    *,
    n_prefix_tokens: int = 8,
    stride: int = 2,
    unique_indices: bool = True,
) -> torch.Tensor:
    """Fused zero-transpose channel-last `AsymKV` 2×2 pool + Top-K full-res token gather."""
    return _asymkv_topk_pool_gather_fwd_op(
        x_flat, topk_idx, int(thw[0]), int(thw[1]), int(thw[2]), int(n_prefix_tokens), int(stride), bool(unique_indices)
    )


def asymkv_topk_k_norm_rope(
    k: torch.Tensor,
    *,
    k_norm_w: torch.Tensor | None = None,
    k_base_cos: torch.Tensor | None = None,
    k_base_sin: torch.Tensor | None = None,
    q_cos: torch.Tensor | None = None,
    q_sin: torch.Tensor | None = None,
    topk_idx: torch.Tensor | None = None,
    n_prefix_tokens: int = 8,
    l_base: int | None = None,
    hw: int = 1024,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused per-head RMSNorm + hybrid AsymKV/TopK 3D-RoPE writing directly into `BHLD` `[B, H, L, D]`."""
    eff_l_base = int(k.shape[1]) if l_base is None else int(l_base)
    tk = topk_idx if topk_idx is not None else k.new_empty((int(k.shape[0]), 0, 0), dtype=torch.long)
    out_bhld, _ = _asymkv_topk_k_norm_rope_fwd_op(
        k, k_norm_w, k_base_cos, k_base_sin, q_cos, q_sin, tk, int(n_prefix_tokens), eff_l_base, int(hw), float(eps)
    )
    return out_bhld


# =============================================================================
# Part 2: `HR64RidgeLDAMatcher` (`s=8` Closed-Form `64×64` Ridge-LDA + 4-FG/8-Neg)
# =============================================================================

def hr64_ridgelda_match_core(
    phi: torch.Tensor,
    m0_area: torch.Tensor,
    m0_max: torch.Tensor,
    *,
    ridge_lambda: torch.Tensor | float,
    tau: torch.Tensor | float,
    k_neg: int = 8,
    use_bf16_tc_bmm: bool = False,
    compute_stats: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable closed-form `64×64` Ridge-LDA + `4-FG / 8-Neg` global matcher (FP32/FP64 safe!).

    Args:
        phi: L2-normalized features `(B, T, D, H8, W8)` (BF16/FP32/FP64).
        m0_area: Soft area-pooled `t=0` prompt mask `(B, H8, W8)` in `[0, 1]`.
        m0_max: Max-pooled `t=0` prompt mask `(B, H8, W8)` in `[0, 1]`.
        ridge_lambda: Strictly positive scalar ridge regularizer `λ` (`>= 1e-3`).
        tau: Positive temperature scalar for `p_norm_64 = softmax_hw(τ * s_lda)`.
        k_neg: Number of hardest `t=0` background distractors (default `8`).
        use_bf16_tc_bmm: Run high-throughput unit-norm `(13, D) × (D, T*N8)` & `Σ_bg` batched GEMMs
            on Blackwell BF16 Tensor Cores (`~30x` faster than FP32 SIMT `gemmSN_NN`, keeping Cholesky
            and `log_softmax` strictly in FP32!).

    Returns:
        maps_6: `(B, T, 6, H8, W8)` = `[s_lda, s_fg_max, s_fg_mean, s_neg_max, margin_64, p_norm_64]`
        stats_4: `(B, T, 4)` = `[max(s_lda), p99(s_lda), max(margin_64), norm_entropy(p_norm_64)]`
    """
    B, T, D, H8, W8 = phi.shape
    N8 = H8 * W8
    work_dt = torch.float64 if phi.dtype == torch.float64 else torch.float32
    tc_bf16 = bool(use_bf16_tc_bmm and phi.is_cuda and work_dt == torch.float32)

    # Zero-copy channels-last view `(B, T, H8, W8, D)` so normalize/bmm/gather/fuse stay 100% stride-1 contiguous!
    phi_cl = phi.permute(0, 1, 3, 4, 2)
    # Only t=0 (1/T of memory!) is converted to FP32 for exact covariance/Cholesky/prototype estimation!
    phi0 = phi_cl[:, 0].reshape(B, N8, D).to(dtype=work_dt)  # (B, N8, D)

    m_area_f = m0_area.to(dtype=work_dt).reshape(B, N8).clamp(0.0, 1.0)
    m_max_f = m0_max.to(dtype=work_dt).reshape(B, N8).clamp(0.0, 1.0)
    # Tiny-object fallback: if area pool is tiny (<0.25 px mass), blend to max pool so sub-pixel targets survive!
    use_max_fg = (m_area_f.sum(dim=-1, keepdim=True) < 0.25)
    w_fg = torch.where(use_max_fg, m_max_f, m_area_f)  # (B, N8)
    w_bg = (1.0 - m_max_f).clamp(0.0, 1.0)  # (B, N8) strict background (no boundary contamination)

    n_fg = w_fg.sum(dim=-1, keepdim=True)  # (B, 1)
    n_bg = w_bg.sum(dim=-1, keepdim=True)  # (B, 1)
    has_fg = n_fg > 1e-4  # (B, 1)
    has_bg = n_bg > 1e-4  # (B, 1)
    valid_clip = has_fg & has_bg  # (B, 1)

    w_fg_norm = w_fg / n_fg.clamp(min=1e-4)  # (B, N8)
    w_bg_norm = w_bg / n_bg.clamp(min=1e-4)  # (B, N8)

    # 1. Target-centroid quadrant masks + SINGLE batched GEMM for [mu_fg, mu_bg, 4x FG quadrant prototypes]!
    ys = torch.arange(H8, device=phi.device, dtype=work_dt).view(1, H8, 1)
    xs = torch.arange(W8, device=phi.device, dtype=work_dt).view(1, 1, W8)
    w_fg_hw = w_fg_norm.view(B, H8, W8)
    cy0 = (w_fg_hw.sum(dim=-1) * ys.view(1, H8)).sum(dim=-1).view(B, 1, 1)
    cx0 = (w_fg_hw.sum(dim=-2) * xs.view(1, W8)).sum(dim=-1).view(B, 1, 1)
    top = ys <= cy0
    lft = xs <= cx0
    q_masks = torch.stack(
        [
            (top & lft),
            (top & (~lft)),
            ((~top) & lft),
            ((~top) & (~lft)),
        ],
        dim=1,
    ).to(dtype=work_dt).reshape(B, 4, N8)  # (B, 4, N8)
    q_w = q_masks * w_fg.unsqueeze(1)  # (B, 4, N8)
    q_mass = q_w.sum(dim=-1, keepdim=True)  # (B, 4, 1)
    q_has = q_mass > 1e-4  # (B, 4, 1)
    q_w_norm = q_w / q_mass.clamp(min=1e-4)  # (B, 4, N8)

    w_all6 = torch.cat([w_fg_norm.unsqueeze(1), w_bg_norm.unsqueeze(1), q_w_norm], dim=1)  # (B, 6, N8)
    proto6 = torch.bmm(w_all6, phi0)  # (B, 6, D) — 1 batched GEMM instead of 3!
    mu_fg = proto6[:, 0]      # (B, D)
    mu_bg = proto6[:, 1]      # (B, D)
    p_fg_raw = proto6[:, 2:]  # (B, 4, D)

    p_fg = torch.where(q_has, p_fg_raw, mu_fg.unsqueeze(1).expand(B, 4, D))
    p_fg = F.normalize(p_fg, p=2.0, dim=-1, eps=1e-6)
    p_fg = torch.where(has_fg.unsqueeze(-1), p_fg, torch.zeros_like(p_fg))

    # 2. Regularized SPD background covariance Σ_bg + λI ([B, D, D]) & 1-CTA Pure-Triton Cholesky solve
    phi0_bg_c = (phi0 - mu_bg.unsqueeze(1)) * torch.sqrt(w_bg_norm).unsqueeze(-1)  # (B, N8, D)
    if tc_bf16:
        phi0_bg_bf = phi0_bg_c.to(dtype=torch.bfloat16)
        sigma_bg = torch.bmm(phi0_bg_bf.transpose(1, 2), phi0_bg_bf).float()
    else:
        sigma_bg = torch.bmm(phi0_bg_c.transpose(1, 2), phi0_bg_c)  # (B, D, D) PSD
    eye_d = torch.eye(D, device=phi.device, dtype=work_dt).unsqueeze(0)
    lam_t = (
        ridge_lambda.to(device=phi.device, dtype=work_dt)
        if isinstance(ridge_lambda, torch.Tensor)
        else phi0.new_tensor(float(ridge_lambda))
    )
    A = sigma_bg + lam_t * eye_d

    # 1-CTA Pure-Triton SPD Cholesky solve (1 launch fwd + 1 launch bwd, ~80x faster than cuSOLVER!)
    diff_mu = mu_fg - mu_bg  # (B, D)
    if D <= 64 and work_dt == torch.float32 and phi.is_cuda:
        w_disc = cholesky_solve_64_spd(A, diff_mu)
    else:
        L_chol, info = torch.linalg.cholesky_ex(A, check_errors=False)
        w_disc_raw = torch.cholesky_solve(diff_mu.unsqueeze(-1), L_chol).squeeze(-1)
        w_disc = torch.where((info == 0).unsqueeze(-1), w_disc_raw, diff_mu)
    w_hat = F.normalize(w_disc, p=2.0, dim=-1, eps=1e-6)  # (B, D)
    w_hat = torch.where(valid_clip, w_hat, torch.zeros_like(w_hat))

    # 3. K_neg Hardest Background Distractors on t=0 (fused pointwise dot + coalesced row gather!)
    s_lda_0 = (phi0 * w_hat.unsqueeze(1)).sum(dim=-1)  # (B, N8)
    strict_bg = m_max_f <= 0.05  # (B, N8)
    bg_scores = torch.where(strict_bg, s_lda_0, torch.full_like(s_lda_0, -1e4))
    k_eff = min(int(k_neg), N8)
    neg_vals, neg_idx = torch.topk(bg_scores, k=k_eff, dim=-1, largest=True, sorted=True)  # (B, k_eff)
    p_neg = phi0.gather(1, neg_idx.unsqueeze(-1).expand(B, k_eff, D))  # (B, k_eff, D)
    p_neg = F.normalize(p_neg, p=2.0, dim=-1, eps=1e-6)
    neg_valid = (neg_vals > -1e3) & has_bg  # (B, k_eff)
    p_neg = torch.where(neg_valid.unsqueeze(-1), p_neg, torch.zeros_like(p_neg))

    # 4. Global matching across ALL T frames in ONE batched GEMM (zero-transpose BF16 Tensor Cores -> NHWC!)
    p_all = torch.cat([w_hat.unsqueeze(1), p_fg, p_neg], dim=1)  # (B, 5+k_eff, D)
    m_proto = 1 + 4 + k_eff
    if tc_bf16:
        # Align prototype count to multiple of 8 (e.g. 13 -> 16) so BOTH fwd AND bwd stay 100% on Blackwell
        # `sm_103` `nvjet` BF16 Tensor Cores instead of falling back to unaligned Turing `cutlass_75` (`-0.71 ms`!)
        pad_p = (-m_proto) % 8
        p_all_bf = (
            F.pad(p_all, (0, 0, 0, pad_p)).to(dtype=torch.bfloat16)
            if pad_p > 0
            else p_all.to(dtype=torch.bfloat16)
        )
        phi_all_bf = phi_cl.to(dtype=torch.bfloat16).reshape(B, T * N8, D)
        scores_pad = torch.bmm(phi_all_bf, p_all_bf.transpose(1, 2)).float().view(
            B, T, N8, m_proto + pad_p
        )
        scores_nhwc = scores_pad[..., :m_proto] if pad_p > 0 else scores_pad
    else:
        phi_all = phi_cl.to(dtype=work_dt).reshape(B, T * N8, D)
        scores_nhwc = torch.bmm(phi_all, p_all.transpose(1, 2)).view(B, T, N8, m_proto)

    s_lda = scores_nhwc[..., 0]       # (B, T, N8)
    s_fg_4 = scores_nhwc[..., 1:5]    # (B, T, N8, 4)
    s_neg_k = scores_nhwc[..., 5:]    # (B, T, N8, k_eff)

    s_fg_max = s_fg_4.amax(dim=-1)    # (B, T, N8)
    s_fg_mean = s_fg_4.mean(dim=-1)   # (B, T, N8)
    # Mask invalid neg slots (when a clip has fewer than k_eff bg pixels) before taking max
    neg_mask_bt = neg_valid[:, None, None, :].expand(B, T, N8, k_eff)
    s_neg_masked = torch.where(neg_mask_bt, s_neg_k, torch.full_like(s_neg_k, -1e4))
    has_any_neg = neg_valid.any(dim=-1, keepdim=True).unsqueeze(-1)  # (B, 1, 1)
    s_neg_max = torch.where(has_any_neg, s_neg_masked.amax(dim=-1), torch.zeros_like(s_fg_max))

    vc_bt = valid_clip.unsqueeze(-1)  # (B, 1, 1)
    margin_64 = torch.where(vc_bt, s_fg_max - s_neg_max, torch.zeros_like(s_fg_max))

    tau_t = (
        tau.to(device=phi.device, dtype=work_dt)
        if isinstance(tau, torch.Tensor)
        else phi0.new_tensor(float(tau))
    )
    log_p = F.log_softmax(s_lda * tau_t, dim=-1)  # (B, T, N8) — 0*log(0) NaN-proof!
    p_norm_64 = log_p.exp()  # (B, T, N8)

    # Stack in channels-last `(B, T, H8, W8, 6)` and return zero-copy `(B, T, 6, H8, W8)` view!
    maps_6 = (
        torch.stack([s_lda, s_fg_max, s_fg_mean, s_neg_max, margin_64, p_norm_64], dim=-1)
        .reshape(B, T, H8, W8, 6)
        .permute(0, 1, 4, 2, 3)
    )
    if not compute_stats:
        return maps_6, maps_6.new_zeros((B, T, 4))

    # 5. Four calibrated OccHead-v2 summary stats: [max(s_lda), p99(s_lda), max(margin_64), norm_entropy(p_norm_64)]
    max_s_lda = s_lda.amax(dim=-1)  # (B, T)
    k99 = max(1, min(N8, int(round(0.01 * float(N8)))))
    p99_s_lda = torch.topk(s_lda, k=k99, dim=-1, largest=True, sorted=True).values[:, :, -1]  # (B, T)
    max_margin = margin_64.amax(dim=-1)  # (B, T)
    log_n = math.log(max(2, N8))
    norm_ent = (-(p_norm_64 * log_p).sum(dim=-1) / log_n).clamp(0.0, 1.0)  # (B, T)
    stats_4 = torch.stack([max_s_lda, p99_s_lda, max_margin, norm_ent], dim=-1)  # (B, T, 4)
    return maps_6, stats_4


def _make_conv_gn_gelu(cin: int, cout: int, *, k: int = 1, pad: int = 0, max_groups: int = 8) -> nn.Sequential:
    """100% original `nn.GroupNorm` + `nn.GELU` conv block (Inductor-fusable, zero `RMSNorm2D`!)."""
    g = min(int(max_groups), int(cout))
    while g > 1 and (int(cout) % g) != 0:
        g //= 2
    return nn.Sequential(
        nn.Conv2d(int(cin), int(cout), kernel_size=int(k), stride=1, padding=int(pad), bias=False),
        nn.GroupNorm(g, int(cout)),
        nn.GELU(),
    )


class HR64RidgeLDAMatcher(nn.Module):
    """High-resolution `s=8` (`64×64` @ `512²`, `80×80` @ `640²`) Closed-Form Ridge-LDA + 4-FG/8-Neg Matcher.

    Strictly uses `100%` original `nn.GroupNorm` (zero `RMSNorm2D`!) and zero-initializes both
    `fuse[1]` (`hid -> dec_dim`) and `occ_proj` (`4 -> 1`) for exact step-0 identity!
    """

    def __init__(
        self,
        c4: int = 128,
        dec_dim: int = 256,
        *,
        d_lda: int = 64,
        k_neg: int = 8,
        init_ridge_lambda: float = 0.10,
        min_ridge_lambda: float = 1e-3,
        init_tau: float = 12.0,
        fuse_hidden: int = 32,
        inject_occ_residual: bool = False,
    ) -> None:
        super().__init__()
        self.c4 = int(c4)
        self.dec_dim = int(dec_dim)
        self.d_lda = int(d_lda)
        self.k_neg = int(k_neg)
        self.min_ridge_lambda = float(min_ridge_lambda)
        self.inject_occ_residual = bool(inject_occ_residual)

        # 100% original nn.GroupNorm lightweight 1x1 projection at s=8 (`avg_pool2d(s=2)` + `1x1 Conv+GN+GELU`)
        self.s8_proj = _make_conv_gn_gelu(self.c4, self.d_lda, k=1, pad=0)
        # Inverse softplus for clean learned ridge lambda >= min_ridge_lambda
        lam_delta = max(1e-4, float(init_ridge_lambda) - self.min_ridge_lambda)
        init_raw_lam = math.log(math.expm1(lam_delta)) if lam_delta < 20.0 else lam_delta
        self.log_lambda = nn.Parameter(torch.tensor(init_raw_lam, dtype=torch.float32))
        self.log_lambda._no_weight_decay = True  # type: ignore[attr-defined]
        self.log_tau = nn.Parameter(torch.tensor(math.log(float(init_tau)), dtype=torch.float32))
        self.log_tau._no_weight_decay = True  # type: ignore[attr-defined]

        # Zero-init 8-channel-aligned residual fusion into 2-Tap's s=8 feature map (100% original nn.GroupNorm!)
        hid = max(32, ((int(fuse_hidden) + 7) // 8) * 8)
        self.fuse = nn.Sequential(
            _make_conv_gn_gelu(8, hid, k=3, pad=1),
            nn.Conv2d(hid, self.dec_dim, kernel_size=1, bias=False),
        )
        nn.init.zeros_(self.fuse[1].weight)

        self.occ_proj: nn.Linear | None = (
            nn.Linear(4, 1, bias=False) if self.inject_occ_residual else None
        )
        if self.occ_proj is not None:
            nn.init.zeros_(self.occ_proj.weight)

    def effective_ridge_lambda(self) -> torch.Tensor:
        return F.softplus(self.log_lambda.float()).clamp(max=10.0) + self.min_ridge_lambda

    def effective_tau(self) -> torch.Tensor:
        return self.log_tau.float().exp().clamp(min=1.0, max=40.0)

    def forward(
        self,
        f8: torch.Tensor,
        f_s4: torch.Tensor,
        prompt_mask: torch.Tensor,
        B: int,
        T: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `f8_out`, `hr64_lda_stats (B, T, 4)`, and `maps_6 (B, T, 6, H8, W8)`."""
        H8, W8 = int(f8.shape[-2]), int(f8.shape[-1])
        out_dt = (
            torch.get_autocast_dtype("cuda")
            if (f8.is_cuda and torch.is_autocast_enabled("cuda"))
            else f8.dtype
        )
        if int(f_s4.shape[-2]) == 2 * H8 and int(f_s4.shape[-1]) == 2 * W8:
            f_s4_s8 = F.avg_pool2d(f_s4, kernel_size=2, stride=2)
        elif int(f_s4.shape[-2]) != H8 or int(f_s4.shape[-1]) != W8:
            f_s4_s8 = F.interpolate(f_s4, size=(H8, W8), mode="bilinear", align_corners=False)
        else:
            f_s4_s8 = f_s4
        f_64 = self.s8_proj(f_s4_s8)

        work_dt = torch.float64 if f_64.dtype == torch.float64 else torch.float32
        phi_dtype = out_dt if (f_64.is_cuda and out_dt == torch.bfloat16) else work_dt
        # Normalize along innermost stride-1 channel dim in channels-last layout (zero transpose!)
        f_64_cl = f_64.permute(0, 2, 3, 1)  # (B*T, H8, W8, D)
        phi_cl = F.normalize(f_64_cl.to(dtype=work_dt), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_dtype)
        phi = phi_cl.view(B, T, H8, W8, self.d_lda).permute(0, 1, 4, 2, 3)  # zero-copy (B, T, D, H8, W8)
        m0_s8 = _dual_area_max_prompt(prompt_mask, H8, W8)  # (B, 2, H8, W8)
        maps_6, stats_4 = hr64_ridgelda_match_core(
            phi,
            m0_s8[:, 0],
            m0_s8[:, 1],
            ridge_lambda=self.effective_ridge_lambda(),
            tau=self.effective_tau(),
            k_neg=self.k_neg,
            use_bf16_tc_bmm=(f_64.is_cuda and out_dt == torch.bfloat16),
            compute_stats=bool(self.inject_occ_residual),
        )
        # Zero-transpose channels-last pad 6 -> 8 channels so fuse runs 100% on Blackwell BF16 Tensor Cores!
        maps_bt_6_cl = maps_6.permute(0, 1, 3, 4, 2).reshape(B * T, H8, W8, 6).to(dtype=out_dt)
        maps_bt_8 = F.pad(maps_bt_6_cl, (0, 2)).permute(0, 3, 1, 2)  # channels_last (B*T, 8, H8, W8)
        delta_f8 = self.fuse(maps_bt_8)
        f8_out = f8 + delta_f8.to(dtype=f8.dtype)
        return f8_out, stats_4.to(dtype=out_dt), maps_6.to(dtype=out_dt)


# =============================================================================
# Part 3: `AsymKV-TopK` Saliency Selector & `FlashAttention3D` Execution Helper
# =============================================================================

def select_asymkv_topk_indices(
    p_mid: torch.Tensor,
    fg_bg_margin: torch.Tensor,
    *,
    k_512: int = 64,
    k_640: int = 96,
    k_override: int | None = None,
    margin_weight: float = 0.50,
) -> tuple[torch.Tensor, int]:
    """Select deterministic top-`K` full-res token indices `(B, T-1, K)` per `t >= 1` frame!

    Score: `score_tok = p_mid + margin_weight * sigmoid(fg_bg_margin)` (detached indices; gradients flow
    cleanly through the gathered trunk tokens `x_flat` into `wk`/`wv` and upstream layers!).
    """
    p = p_mid.detach().float()
    m = fg_bg_margin.detach().float()
    if p.ndim == 5:
        if p.shape[-1] == 1:
            p = p.squeeze(-1)
        elif p.shape[2] == 1:
            p = p.squeeze(2)
    if m.ndim == 5:
        if m.shape[-1] == 1:
            m = m.squeeze(-1)
        elif m.shape[2] == 1:
            m = m.squeeze(2)
    B, T, H, W = p.shape
    if T <= 1:
        return p.new_empty((B, 0, 0), dtype=torch.long), 0
    HW = H * W
    K = resolve_asymkv_topk_k(H, W, k_512=k_512, k_640=k_640) if k_override is None else min(HW, int(k_override))
    if K <= 0:
        return p.new_empty((B, T - 1, 0), dtype=torch.long), 0
    score = (p[:, 1:] + float(margin_weight) * torch.sigmoid(m[:, 1:])).reshape(B, T - 1, HW)
    # sorted=True guarantees 100% deterministic token ordering across CUDA runs!
    topk_idx = torch.topk(score, k=K, dim=-1, largest=True, sorted=True).indices
    return topk_idx, K


def _hr64_unpatched_attn_call(attn: nn.Module) -> Callable[..., Any]:
    """Pre-`AsymKV-TopK` bound forward of `attn` (falls back to a plain module call when unpatched)."""
    orig = attn.__dict__.get("_hr64_orig_mixer_forward")
    return orig if orig is not None else attn


def forward_fa3d_asymkv_topk(
    attn: a3d.FlashAttention3D,
    x_flat: torch.Tensor,
    *,
    thw: tuple[int, int, int],
    n_prefix_tokens: int,
    topk_idx: torch.Tensor,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    return_kv: bool = False,
    bhld_wo_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    is_causal: bool | None = None,
    attn_mask: torch.Tensor | None = None,
    stride_override: int | None = None,
) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Run `FlashAttention3D` with `AsymKV-TopK` (`L_kv = 3272` @ `512²` / `5080` @ `640²`) + `S15b` FP8 SDPA!

    - Uses fused `asymkv_topk_pool_gather` (0 `NCHW` permutes!) and fused `asymkv_topk_k_norm_rope`
      (direct `BHLD` write + exact batched 3D-RoPE on Top-K tail!).
    - Keeps `wq`, `wk`, `wv`, `wo` on `100%` original `FP8Linear` MXFP8/NVFP4 modules and routes SDPA
      through `attn._run_sdpa` (hitting native Blackwell `S15b` cuDNN FP8 SDPA on whitelisted shapes!).
    """
    B, L_q, _ = x_flat.shape
    T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
    R = int(n_prefix_tokens)
    HW = H * W
    s = int(stride_override) if stride_override is not None else int(getattr(attn, "asym_kv_stride", 2))
    K = int(topk_idx.shape[-1]) if (topk_idx is not None and topk_idx.numel() > 0) else 0

    if T <= 1 or s <= 1 or K <= 0 or (L_q != R + T * HW) or min(H, W) < int(getattr(attn, "asym_kv_min_hw", 24)):
        # #933-11: call the pre-patch forward; `attn(...)` would re-enter the patched mixer (RecursionError).
        return _hr64_unpatched_attn_call(attn)(
            x_flat,
            grid_thw=thw,
            n_prefix_tokens=R,
            is_causal=is_causal,
            attn_mask=attn_mask,
            return_kv=return_kv,
            v0_resid=v0_resid,
            v_resid_lambda=v_resid_lambda,
        )

    H_k = (H + s - 1) // s
    W_k = (W + s - 1) // s
    L_base = R + HW + (T - 1) * H_k * W_k
    L_kv = L_base + (T - 1) * K
    if attn_mask is not None and int(attn_mask.shape[-1]) != L_kv:
        # #933-11: call the pre-patch forward; `attn(...)` would re-enter the patched mixer (RecursionError).
        return _hr64_unpatched_attn_call(attn)(
            x_flat,
            grid_thw=thw,
            n_prefix_tokens=R,
            is_causal=is_causal,
            attn_mask=attn_mask,
            return_kv=return_kv,
            v0_resid=v0_resid,
            v_resid_lambda=v_resid_lambda,
        )

    # 1. Q projection on full L_q; K/V projections on fused channel-last pooled + Top-K x_kv [B, L_kv, C]!
    want_causal = bool(attn.is_causal if is_causal is None else is_causal)
    if want_causal and attn_mask is None and L_q != L_kv:
        # #933-11 / #1035: the pooled + Top-K KV set has no causal mask for `L_q != L_kv`; never silently drop it.
        raise NotImplementedError(
            f"AsymKV-TopK compressed KV (L_q={L_q}, L_kv={L_kv}) cannot honor is_causal=True; "
            "disable AsymKV-TopK on causal layers or pass an explicit attn_mask"
        )
    q_flat = attn.wq(x_flat)
    x_kv = asymkv_topk_pool_gather(x_flat, topk_idx, thw, n_prefix_tokens=R, stride=s, unique_indices=True)
    assert attn.wk is not None and attn.wv is not None
    k_flat = attn.wk(x_kv)
    v_flat = attn.wv(x_kv)

    q = q_flat.view(B, L_q, attn.n_heads, attn.head_dim)
    k = k_flat.view(B, L_kv, attn.n_kv_heads, attn.head_dim)
    v = v_flat.view(B, L_kv, attn.n_kv_heads, attn.head_dim)

    # 2. Fetch 3D-RoPE tables once + normalize `v0_resid` (partial `L_v0 == L_base` handled natively in-kernel!)
    q_cos: torch.Tensor | None = None
    q_sin: torch.Tensor | None = None
    k_base_cos: torch.Tensor | None = None
    k_base_sin: torch.Tensor | None = None
    if attn.use_3d_rope:
        q_cos, q_sin = attn._get_rope(thw, x_flat.device, t_offset=0)
        k_base_cos, k_base_sin = attn._get_asym_kv_rope(thw, x_flat.device, stride=s, t_offset=0)

    v0_eff: torch.Tensor | None = None
    build_v0 = getattr(attn, "build_v0_asym_topk", None)
    v0_mode = getattr(attn, "asym_kv_v0_resid_mode", None)
    if v0_resid is not None and callable(build_v0) and v0_mode is not None:
        # `bb0530a` Gen 10: Top-K tokens take their `s×s` parent's `v0` (`parent_gather`), the exact full-res
        # token (`exact_gather`), or no residual at all (`off`), exactly as upstream `FlashAttention3D.forward`.
        v0_eff = build_v0(v0_resid, topk_idx, B, thw, R, stride=s, mode=v0_mode)
    elif v0_resid is not None:
        L_v0 = int(v0_resid.shape[1])
        if L_v0 in (L_kv, L_base):
            v0_eff = v0_resid
        elif L_v0 == L_q:
            v0_flat = v0_resid.reshape(B, L_q, attn.n_kv_heads * attn.head_dim)
            v0_eff = asymkv_topk_pool_gather(
                v0_flat, topk_idx, thw, n_prefix_tokens=R, stride=s, unique_indices=True
            ).view(B, L_kv, attn.n_kv_heads, attn.head_dim)
        else:
            raise ValueError(f"AsymKV-TopK v0_resid length {L_v0} matches none of L_kv={L_kv}, L_base={L_base}, L_q={L_q}")

    causal_flag = (attn.is_causal if is_causal is None else bool(is_causal)) and (attn_mask is None) and (L_q == L_kv)

    # 3a. Fast Path 1: `S15b` 1-Pass Delayed-Amax FP8 SDPA (ZERO BF16 Q/K/V round-trips, native partial-L_v0!)
    if can_use_s15_asymkv_topk_on_fa3d(
        attn, q, k, v, v0_resid=v0_eff, l_base=L_base, attn_mask=attn_mask, is_causal=causal_flag
    ):
        use_delayed = bool(getattr(attn, "_s15_use_delayed_amax", True))
        ring = _s15_get_or_init_ring(attn, q.device) if use_delayed else None
        s15_res = s15_asymkv_topk_qkv_prep_fp8_sdpa(
            q,
            k,
            v,
            q_norm_w=attn.q_norm_w if attn.use_qk_norm else None,
            k_norm_w=attn.k_norm_w if attn.use_qk_norm else None,
            cos_q=q_cos,
            sin_q=q_sin,
            cos_k_base=k_base_cos,
            sin_k_base=k_base_sin,
            topk_idx=topk_idx,
            v0_resid=v0_eff,
            v_resid_lambda=v_resid_lambda,
            amax_ring=ring,
            eps=float(attn.rms_norm_eps),
            ds_scale_coef=float(getattr(attn, "_s15_ds_scale_coef", 0.25)),
            n_prefix_tokens=R,
            l_base=L_base,
            hw=HW,
            out_bhld=bool(getattr(attn, "_prefer_bhld_prep", False)),
            return_kv=return_kv,
            use_delayed_amax=use_delayed,
            headrooms=tuple(getattr(attn, "_s15_headrooms", DEFAULT_S15_HEADROOMS)),
        )
        if return_kv:
            attn_out, kv_ret = s15_res
        else:
            attn_out, kv_ret = s15_res, None
        out = attn._run_out_proj(attn_out, B, L_q, bhld_wo_fn=bhld_wo_fn)
        if return_kv:
            assert kv_ret is not None
            return out, kv_ret
        return out

    # 3b. Fast Path 2: 1-Pass Fused BF16/FP32 QKV-Prep -> `BHLD` (`384²`, Step-90% BF16 Cooldown, `eval()`, CPU!)
    if attn.n_heads == attn.n_kv_heads and (attn.head_dim % 2 == 0) and (attn.head_dim <= 256):
        q_bhld, k_bhld, v_bhld = asymkv_topk_bf16_qkv_prep(
            q,
            k,
            v,
            q_norm_w=attn.q_norm_w if attn.use_qk_norm else None,
            k_norm_w=attn.k_norm_w if attn.use_qk_norm else None,
            cos_q=q_cos,
            sin_q=q_sin,
            cos_k_base=k_base_cos,
            sin_k_base=k_base_sin,
            topk_idx=topk_idx,
            v0_resid=v0_eff,
            v_resid_lambda=v_resid_lambda,
            eps=float(attn.rms_norm_eps),
            n_prefix_tokens=R,
            l_base=L_base,
            hw=HW,
        )
        attn_out = attn._run_sdpa(
            q_bhld,
            k_bhld,
            v_bhld,
            attn_mask=attn_mask,
            is_causal=causal_flag,
        )
        out = attn._run_out_proj(attn_out, B, L_q, bhld_wo_fn=bhld_wo_fn)
        if return_kv:
            return out, (k_bhld.transpose(1, 2), v_bhld.transpose(1, 2))
        return out

    # 3c. General GQA / D>256 fallback (separate Q/K norm+rope + eager v0_resid)
    q_bhld = asymkv_topk_k_norm_rope(
        q,
        k_norm_w=attn.q_norm_w if attn.use_qk_norm else None,
        k_base_cos=q_cos,
        k_base_sin=q_sin,
        q_cos=None,
        q_sin=None,
        topk_idx=None,
        n_prefix_tokens=R,
        l_base=L_q,
        hw=HW,
        eps=attn.rms_norm_eps,
    )
    k_bhld = asymkv_topk_k_norm_rope(
        k,
        k_norm_w=attn.k_norm_w if attn.use_qk_norm else None,
        k_base_cos=k_base_cos,
        k_base_sin=k_base_sin,
        q_cos=q_cos,
        q_sin=q_sin,
        topk_idx=topk_idx,
        n_prefix_tokens=R,
        l_base=L_base,
        hw=HW,
        eps=attn.rms_norm_eps,
    )

    if v0_eff is not None:
        if int(v0_eff.shape[1]) == L_kv:
            v = attn._apply_v0_resid(v, v0_eff, v_resid_lambda)
        else:
            v_base = attn._apply_v0_resid(v[:, :L_base], v0_eff, v_resid_lambda)
            v = torch.cat((v_base, v[:, L_base:]), dim=1)
    v_bhld = v.transpose(1, 2).contiguous()

    attn_out = attn._run_sdpa(
        q_bhld,
        k_bhld,
        v_bhld,
        attn_mask=attn_mask,
        is_causal=causal_flag,
    )
    out = attn._run_out_proj(attn_out, B, L_q, bhld_wo_fn=bhld_wo_fn)
    if return_kv:
        return out, (k_bhld.transpose(1, 2), v)
    return out


# =============================================================================
# Part 4: Drop-In Reversible Model Patcher (`CorrHyena4DV3` `2-Tap` / `PS4x`)
# =============================================================================

class _S8CorrWithHR64RidgeLDA(nn.Module):
    """Wraps optional existing `FlowGuidedS8AnchorCorr` + `HR64RidgeLDAMatcher` at `decoder.s8_anchor_corr`."""

    def __init__(self, orig_s8_corr: nn.Module | None, hr64: HR64RidgeLDAMatcher) -> None:
        super().__init__()
        self.orig_s8_corr = orig_s8_corr
        self.hr64 = hr64
        self._last_hr64_stats: torch.Tensor | None = None

    def forward(
        self,
        f8: torch.Tensor,
        f_s4: torch.Tensor,
        prompt_mask: torch.Tensor,
        u_flow_s16: torch.Tensor | None,
        B: int,
        T: int,
    ) -> torch.Tensor:
        if self.orig_s8_corr is not None:
            f8 = self.orig_s8_corr(f8, f_s4, prompt_mask, u_flow_s16, B, T)
        f8, stats_4, _ = self.hr64(f8, f_s4, prompt_mask, B, T)
        self._last_hr64_stats = stats_4
        return f8


def enable_asymkv_topk_fp8_sdpa_whitelist(
    model: nn.Module,
    *,
    layers: Sequence[int] = (6, 7),
    extra_q_ls: frozenset[int] = ASYMKV_TOPK_FP8_SDPA_QLS,
    extra_kv_ls: frozenset[int] = ASYMKV_TOPK_FP8_SDPA_KVLS,
) -> list[int]:
    """Extend `_fp8_sdpa_static_ls` & `_fp8_sdpa_static_kv_ls` on target attention layers for `S15b` FP8 SDPA."""
    updated: list[int] = []
    blocks = getattr(model, "blocks", None)
    if blocks is None:
        return updated
    for idx in layers:
        if 0 <= int(idx) < len(blocks):
            blk = getattr(blocks[int(idx)], "_orig_mod", blocks[int(idx)])
            mixer = getattr(blk, "mixer", None)
            if isinstance(mixer, a3d.FlashAttention3D):
                cur_q = getattr(mixer, "_fp8_sdpa_static_ls", a3d.STATIC_FP8_SDPA_TRAIN_LS)
                cur_kv = getattr(mixer, "_fp8_sdpa_static_kv_ls", a3d.STATIC_FP8_SDPA_ASYM_KV_LS)
                mixer._fp8_sdpa_static_ls = frozenset(cur_q) | frozenset(extra_q_ls)
                mixer._fp8_sdpa_static_kv_ls = frozenset(cur_kv) | frozenset(extra_kv_ls)
                if hasattr(mixer, "_s15_static_ls"):
                    mixer._s15_static_ls = frozenset(mixer._s15_static_ls) | frozenset(extra_q_ls)
                if hasattr(mixer, "_s15_static_kv_ls"):
                    mixer._s15_static_kv_ls = frozenset(mixer._s15_static_kv_ls) | frozenset(extra_kv_ls)
                updated.append(int(idx))
    return updated


def patch_model_hr64_ridgelda_asymtopk_gen9(
    model: nn.Module,
    cfg: HR64AsymTopKConfig | None = None,
) -> dict[str, Any]:
    """Reversibly install `HR64-RidgeLDA` (`2-Tap` `s=8`) + `AsymKV-TopK` (layers `6, 7`) on a `CorrHyena4DV3` model!

    - Preserves `100%` original `nn.GroupNorm` (zero `RMSNorm2D`), `48/48` Tier-1 MXFP8/NVFP4 GEMMs,
      `1.0000×` ZeRO-1 parity, and exact step-0 output parity on `HR64-RidgeLDA` (zero-init residual).
    - Compatible with `S14 L2` deferred residuals (`forward_flat_registers_pending`), `S14 Q1` `bhld_wo_fn`,
      `S15b` cuDNN FP8 SDPA (`(8200, 3272)` @ `512²` and `(12808, 5080)` @ `640²`), and `eval()` arbitrary shapes!
    """
    c = cfg if cfg is not None else HR64AsymTopKConfig()
    c.validate()
    # Validate BEFORE touching an existing install, so a rejected re-config leaves the working patch intact (#1054).
    dec_chk = getattr(model, "decoder", None)
    if c.enable_hr64_ridgelda and dec_chk is not None:
        if getattr(getattr(dec_chk, "_orig_mod", dec_chk), "hr64_ridgelda", None) is not None:
            # #933-11: post-`a077ac9` decoders can carry a native `HR64RidgeLDAMatcher`; adding ours would run two.
            raise ValueError(
                "decoder already has a native `hr64_ridgelda` matcher; use "
                "HR64AsymTopKConfig(enable_hr64_ridgelda=False) to add only AsymKV-TopK"
            )
    if getattr(model, "_gen9_hr64_asymtopk_patched", False):
        prev_saved = model._gen9_hr64_asymtopk_saved
        if prev_saved.get("cfg") == c and "report" in prev_saved:
            # #933-11: identical re-apply is a no-op (keeps trained matcher weights + optimizer references).
            return dict(prev_saved["report"])
        unpatch_model_hr64_ridgelda_asymtopk_gen9(model)

    # Determine device & param dtype cleanly
    first_p = next(model.parameters(), None)
    dev = first_p.device if first_p is not None else torch.device("cpu")
    p_dtype = first_p.dtype if first_p is not None else torch.float32

    saved: dict[str, Any] = {
        "cfg": c,
        "hr64_installed": False,
        "decoder_orig_s8_corr": None,
        "decoder_post_hook": None,
        "mid_corr_orig_forward": None,
        "anchor_cv_mid_hook": None,
        "patched_blocks": {},
        "fp8_ls_backup": {},
    }
    state_bus: dict[str, Any] = {
        "topk_idx": None,
        "topk_thw": None,
        "topk_calls": 0,
        "p_mid": None,
        "fg_bg_margin": None,
    }
    model._gen9_hr64_state_bus = state_bus  # type: ignore[attr-defined]

    # --- 1. Install `HR64RidgeLDAMatcher` into `model.decoder.s8_anchor_corr` ---
    hr64_added_params = 0
    dec = getattr(model, "decoder", None)
    if c.enable_hr64_ridgelda and dec is not None:
        dec_orig = getattr(dec, "_orig_mod", dec)
        c4 = int(getattr(dec_orig, "c4", getattr(getattr(model, "config", None), "stem_c4", 128)))
        dec_dim = int(getattr(dec_orig, "dec_dim", getattr(getattr(model, "config", None), "dec_dim", 256)))
        hr64 = HR64RidgeLDAMatcher(
            c4=c4,
            dec_dim=dec_dim,
            d_lda=c.d_lda,
            k_neg=c.k_neg,
            init_ridge_lambda=c.init_ridge_lambda,
            min_ridge_lambda=c.min_ridge_lambda,
            init_tau=c.init_tau,
            fuse_hidden=c.fuse_hidden,
            inject_occ_residual=c.inject_occ_residual,
        ).to(device=dev, dtype=p_dtype)
        # Keep scalar log_lambda / log_tau in FP32 for optimizer stability
        hr64.log_lambda.data = hr64.log_lambda.data.float()
        hr64.log_tau.data = hr64.log_tau.data.float()
        hr64_added_params = sum(p.numel() for p in hr64.parameters())

        orig_s8 = getattr(dec_orig, "s8_anchor_corr", None)
        saved["decoder_orig_s8_corr"] = orig_s8
        wrapper_s8 = _S8CorrWithHR64RidgeLDA(orig_s8, hr64)
        dec_orig.s8_anchor_corr = wrapper_s8
        saved["hr64_installed"] = True

        def _dec_post_hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            stats = wrapper_s8._last_hr64_stats
            if isinstance(out, dict) and stats is not None:
                out["hr64_lda_stats"] = stats
                if hr64.occ_proj is not None and "occ_logits" in out and out["occ_logits"] is not None:
                    occ_l = out["occ_logits"]
                    occ_delta = hr64.occ_proj(stats.to(dtype=hr64.occ_proj.weight.dtype)).to(dtype=occ_l.dtype)
                    if occ_delta.shape != occ_l.shape:
                        # `bb0530a` Gen 10 K>1: decoder stats are `[B*K, T, 1]` while `occ_logits` is `[B, T, K]`;
                        # mirror upstream's `occ_logits.view(B, K, T).permute(0, 2, 1)` exactly.
                        if occ_l.ndim != 3 or occ_delta.numel() != occ_l.numel():
                            raise RuntimeError(
                                f"HR64 occ residual shape {tuple(occ_delta.shape)} incompatible with occ_logits "
                                f"{tuple(occ_l.shape)}"
                            )
                        b_o, t_o, k_o = (int(v) for v in occ_l.shape)
                        occ_delta = occ_delta.reshape(b_o, k_o, t_o).permute(0, 2, 1)
                    out["occ_logits"] = occ_l + occ_delta
            wrapper_s8._last_hr64_stats = None
            state_bus["topk_idx"] = None
            state_bus["topk_thw"] = None
            state_bus["p_mid"] = None
            state_bus["fg_bg_margin"] = None
            return out

        saved["decoder_post_hook"] = dec_orig.register_forward_hook(_dec_post_hook)
    elif c.enable_asymkv_topk and dec is not None:
        dec_orig = getattr(dec, "_orig_mod", dec)

        def _dec_drain_hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            state_bus["topk_idx"] = None
            state_bus["topk_thw"] = None
            state_bus["p_mid"] = None
            state_bus["fg_bg_margin"] = None
            return out

        saved["decoder_post_hook"] = dec_orig.register_forward_hook(_dec_drain_hook)

    # --- 2. Capture `(p_mid, fg_bg_margin)` from `mid_corr_block` and wire `AsymKV-TopK` onto deep layers ---
    patched_layer_indices: list[int] = []
    if c.enable_asymkv_topk:
        mid_blk = getattr(model, "mid_corr_block", None)
        if mid_blk is not None:
            mid_orig = getattr(mid_blk, "_orig_mod", mid_blk)
            acv_mid = getattr(mid_orig, "anchor_cv_mid", None)
            if acv_mid is not None:
                def _acv_mid_hook(_m: nn.Module, _inp: Any, out: Any) -> None:
                    if isinstance(out, dict) and "fg_bg_margin" in out:
                        state_bus["fg_bg_margin"] = out["fg_bg_margin"].detach()
                        if state_bus["p_mid"] is None and "p_warp" in out:
                            state_bus["p_mid"] = out["p_warp"][..., 0].detach()

                saved["anchor_cv_mid_hook"] = acv_mid.register_forward_hook(_acv_mid_hook)

            orig_mid_fwd = mid_orig.forward
            saved["mid_corr_orig_forward"] = orig_mid_fwd

            def _wrapped_mid_fwd(*args: Any, **kwargs: Any) -> dict[str, Any]:
                pm_arg = kwargs.get("prompt_mask", args[1] if len(args) > 1 else None)
                if isinstance(pm_arg, torch.Tensor) and pm_arg.ndim == 4 and int(pm_arg.shape[1]) > 1:
                    # `bb0530a` Gen 10 multi-object: the per-object `[B*K]` mid-corr salience cannot drive the shared
                    # `[B]` trunk TopK; fail closed instead of silently disabling AsymKV-TopK.
                    raise NotImplementedError(
                        "HR64 AsymKV-TopK does not support Gen 10 multi-object (K>1) prompts; "
                        "use enable_asymkv_topk=False for multi_obj_k > 1 runs"
                    )
                state_bus["p_mid"] = None
                state_bus["fg_bg_margin"] = None
                state_bus["topk_idx"] = None
                state_bus["topk_thw"] = None
                state_bus["topk_calls"] = 0
                res = orig_mid_fwd(*args, **kwargs)
                ml = res.get("mid_mask_logits", None)
                if ml is not None:
                    p_mid = torch.sigmoid(ml.detach().float())
                else:
                    p_mid = state_bus["p_mid"]
                mrg = state_bus["fg_bg_margin"]
                state_bus["p_mid"] = None
                state_bus["fg_bg_margin"] = None
                if p_mid is not None and mrg is not None:
                    t_cur = int(p_mid.shape[1])
                    hp_cur, wp_cur = int(p_mid.shape[-2]), int(p_mid.shape[-1])
                    if t_cur > 1 and min(hp_cur, wp_cur) >= int(c.asym_kv_min_hw):
                        tk_idx, _ = select_asymkv_topk_indices(
                            p_mid, mrg, k_512=c.k_512, k_640=c.k_640, margin_weight=c.margin_weight
                        )
                        state_bus["topk_idx"] = tk_idx
                        state_bus["topk_thw"] = (t_cur, hp_cur, wp_cur)
                return res

            mid_orig.forward = _wrapped_mid_fwd

        blocks = getattr(model, "blocks", None)
        if blocks is not None:
            for layer_i in c.topk_layers:
                if not (0 <= int(layer_i) < len(blocks)):
                    continue
                blk_raw = blocks[int(layer_i)]
                blk = getattr(blk_raw, "_orig_mod", blk_raw)
                mixer = getattr(blk, "mixer", None)
                if getattr(blk, "kind", None) != "A" or not isinstance(mixer, a3d.FlashAttention3D):
                    continue
                if not getattr(mixer, "asym_kv_pool", False):
                    continue

                saved["fp8_ls_backup"][int(layer_i)] = (
                    getattr(mixer, "_fp8_sdpa_static_ls", a3d.STATIC_FP8_SDPA_TRAIN_LS),
                    getattr(mixer, "_fp8_sdpa_static_kv_ls", a3d.STATIC_FP8_SDPA_ASYM_KV_LS),
                    getattr(mixer, "_s15_static_ls", None),
                    getattr(mixer, "_s15_static_kv_ls", None),
                )
                if c.enable_fp8_sdpa_whitelist:
                    enable_asymkv_topk_fp8_sdpa_whitelist(model, layers=(int(layer_i),))

                orig_ffrp = getattr(blk, "forward_flat_registers_pending", None)
                orig_ffr = getattr(blk, "forward_flat_registers", None)
                orig_mixer_fwd = mixer.forward
                saved["patched_blocks"][int(layer_i)] = {
                    "blk": blk,
                    "mixer": mixer,
                    "forward_flat_registers_pending": orig_ffrp,
                    "forward_flat_registers": orig_ffr,
                    "mixer_forward": orig_mixer_fwd,
                }

                # 2a. Patch `mixer.forward` (covers standard `forward`, `grad_checkpoint=True`, & `forward_flat_registers`!)
                def _make_mixer_fwd(m: a3d.FlashAttention3D, orig_fn: Callable[..., Any]) -> Callable[..., Any]:
                    def _patched_mixer_fwd(
                        x_in: torch.Tensor,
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
                        tk = state_bus["topk_idx"]
                        tk_thw = state_bus["topk_thw"]
                        if (
                            tk is None
                            or external_kv is not None
                            or grid_thw is None
                            or tk.numel() == 0
                            or int(tk.shape[0]) != int(x_in.shape[0])
                            or (tk_thw is not None and tuple(int(v) for v in grid_thw) != tk_thw)
                            # `a077ac9` compat: upstream native salience-driven AsymKV-TopK owns this call.
                            or salience_map is not None
                        ):
                            # Forward `salience_map` only when set so pre-`a077ac9` `orig_fn` keeps working.
                            sal_kw: dict[str, Any] = {"salience_map": salience_map} if salience_map is not None else {}
                            return orig_fn(
                                x_in,
                                grid_thw=grid_thw,
                                is_causal=is_causal,
                                attn_mask=attn_mask,
                                n_prefix_tokens=n_prefix_tokens,
                                external_kv=external_kv,
                                return_kv=return_kv,
                                v0_resid=v0_resid,
                                v_resid_lambda=v_resid_lambda,
                                **sal_kw,
                            )
                        is_5d = x_in.ndim == 5
                        x_fl = x_in.reshape(x_in.shape[0], -1, x_in.shape[-1]) if is_5d else x_in
                        state_bus["topk_calls"] = int(state_bus["topk_calls"]) + 1
                        res = forward_fa3d_asymkv_topk(
                            m,
                            x_fl,
                            thw=grid_thw,
                            n_prefix_tokens=n_prefix_tokens,
                            topk_idx=tk,
                            v0_resid=v0_resid,
                            v_resid_lambda=v_resid_lambda,
                            return_kv=return_kv,
                            is_causal=is_causal,
                            attn_mask=attn_mask,
                            stride_override=c.asym_kv_stride,
                        )
                        if is_5d:
                            if return_kv:
                                out_t, kv_t = res
                                return out_t.view(x_in.shape[0], grid_thw[0], grid_thw[1], grid_thw[2], -1), kv_t
                            return res.view(x_in.shape[0], grid_thw[0], grid_thw[1], grid_thw[2], -1)
                        return res

                    return _patched_mixer_fwd

                mixer._hr64_orig_mixer_forward = orig_mixer_fwd  # type: ignore[attr-defined]
                mixer.forward = _make_mixer_fwd(mixer, orig_mixer_fwd)  # type: ignore[method-assign]

                # 2b. Patch `forward_flat_registers_pending` (S14 L2 deferred-residual fast path!)
                if orig_ffrp is not None:
                    def _make_ffrp(b_mod: nn.Module, m: a3d.FlashAttention3D, orig_fn: Callable[..., Any]) -> Callable[..., Any]:
                        def _patched_ffrp(
                            x_cat: torch.Tensor,
                            pending_res: torch.Tensor | None = None,
                            *,
                            grid_thw: tuple[int, int, int],
                            n_prefix_tokens: int,
                            prompt_mask: torch.Tensor | None = None,
                            v0_resid: torch.Tensor | None = None,
                            occ_logit: torch.Tensor | None = None,
                            salience_map: torch.Tensor | None = None,
                            return_kv: bool = False,
                            defer_output_residual: bool = False,
                            return_x_in_sum: bool = False,
                        ) -> Any:
                            tk = state_bus["topk_idx"]
                            tk_thw = state_bus["topk_thw"]
                            if (
                                tk is None
                                or tk.numel() == 0
                                or int(tk.shape[0]) != int(x_cat.shape[0])
                                or (tk_thw is not None and tuple(int(v) for v in grid_thw) != tk_thw)
                                # `a077ac9` compat: upstream native salience-driven AsymKV-TopK owns this call.
                                or salience_map is not None
                            ):
                                # `a077ac9` compat: forward upstream-only kwargs only when set (pre-`a077ac9`
                                # `orig_fn` does not accept them). `occ_logit` is only consumed by kind-`G`
                                # blocks upstream, so it is a no-op on these kind-`A` blocks.
                                new_kw: dict[str, Any] = {}
                                if occ_logit is not None:
                                    new_kw["occ_logit"] = occ_logit
                                if salience_map is not None:
                                    new_kw["salience_map"] = salience_map
                                return orig_fn(
                                    x_cat,
                                    pending_res,
                                    grid_thw=grid_thw,
                                    n_prefix_tokens=n_prefix_tokens,
                                    prompt_mask=prompt_mask,
                                    v0_resid=v0_resid,
                                    return_kv=return_kv,
                                    defer_output_residual=defer_output_residual,
                                    return_x_in_sum=return_x_in_sum,
                                    **new_kw,
                                )
                            B_c, L_cat, _ = x_cat.shape
                            M = B_c * L_cat
                            if pending_res is not None:
                                x_sum, h_cat = b_mod.norm1.add_norm(x_cat, pending_res)
                            else:
                                x_sum = x_cat
                                h_cat = b_mod.norm1(x_cat)
                            bhld_wo_fn = b_mod._make_q1_bhld_wo_fn(x_sum, M) if hasattr(b_mod, "_make_q1_bhld_wo_fn") else None
                            use_vr = bool(getattr(b_mod, "use_value_resid", False)) and (v0_resid is not None)
                            state_bus["topk_calls"] = int(state_bus["topk_calls"]) + 1
                            fa_res = forward_fa3d_asymkv_topk(
                                m,
                                h_cat,
                                thw=grid_thw,
                                n_prefix_tokens=n_prefix_tokens,
                                topk_idx=tk,
                                v0_resid=(v0_resid if use_vr else None),
                                v_resid_lambda=(getattr(b_mod, "v_resid_logit", None) if use_vr else None),
                                return_kv=return_kv,
                                bhld_wo_fn=bhld_wo_fn,
                                stride_override=c.asym_kv_stride,
                            )
                            if return_kv:
                                mix_raw, kv_out = fa_res
                            else:
                                mix_raw, kv_out = fa_res, None
                            dp = float(getattr(b_mod, "drop_path", 0.0))
                            mix_cat = _drop_path(mix_raw, dp, b_mod.training)
                            out_base, out_delta = b_mod._apply_norm2_mlp_pair(x_sum, mix_cat, dp)
                            out_v: Any = (out_base, out_delta) if defer_output_residual else (out_base + out_delta)
                            if return_x_in_sum:
                                return (out_v, kv_out, x_sum) if return_kv else (out_v, x_sum)
                            return (out_v, kv_out) if return_kv else out_v

                        return _patched_ffrp

                    blk.forward_flat_registers_pending = _make_ffrp(blk, mixer, orig_ffrp)  # type: ignore[method-assign]

                patched_layer_indices.append(int(layer_i))

    model._gen9_hr64_asymtopk_saved = saved  # type: ignore[attr-defined]
    model._gen9_hr64_asymtopk_patched = True  # type: ignore[attr-defined]

    # Count norm types across the entire patched model to prove 100% original nn.GroupNorm (0 RMSNorm2D!)
    gn_count = sum(1 for m in model.modules() if isinstance(m, nn.GroupNorm))
    rmsnorm2d_count = sum(1 for m in model.modules() if type(m).__name__ == "RMSNorm2D")

    report = {
        "patched": True,
        "hr64_installed": saved["hr64_installed"],
        "hr64_added_params": hr64_added_params,
        "asymkv_topk_layers": patched_layer_indices,
        "l_kv_512": compute_asymkv_topk_lkv((8, 32, 32), n_prefix_tokens=8, stride=c.asym_kv_stride, k_per_frame=c.k_512),
        "l_kv_640": compute_asymkv_topk_lkv((8, 40, 40), n_prefix_tokens=8, stride=c.asym_kv_stride, k_per_frame=c.k_640),
        "groupnorm_count": gn_count,
        "rmsnorm2d_count": rmsnorm2d_count,
    }
    saved["report"] = dict(report)
    return report


def unpatch_model_hr64_ridgelda_asymtopk_gen9(model: nn.Module) -> bool:
    """Restore a `CorrHyena4DV3` model to its exact pre-`HR64-RidgeLDA + AsymKV-TopK` state."""
    if not getattr(model, "_gen9_hr64_asymtopk_patched", False):
        return False
    saved = model._gen9_hr64_asymtopk_saved
    if saved["decoder_post_hook"] is not None:
        saved["decoder_post_hook"].remove()
    if saved["hr64_installed"]:
        dec_orig = getattr(model.decoder, "_orig_mod", model.decoder)
        prev = saved["decoder_orig_s8_corr"]
        if prev is None or isinstance(prev, nn.Module):
            dec_orig.s8_anchor_corr = prev
        else:
            # #933-11: a plain callable (e.g. S8-fusion lambda) cannot be assigned over a registered child module.
            dec_orig._modules.pop("s8_anchor_corr", None)
            object.__setattr__(dec_orig, "s8_anchor_corr", prev)
    if saved["anchor_cv_mid_hook"] is not None:
        saved["anchor_cv_mid_hook"].remove()
    if saved["mid_corr_orig_forward"] is not None:
        mid_orig = getattr(model.mid_corr_block, "_orig_mod", model.mid_corr_block)
        mid_orig.forward = saved["mid_corr_orig_forward"]
    for idx, entry in saved["patched_blocks"].items():
        blk = entry["blk"]
        mixer = entry["mixer"]
        mixer.forward = entry["mixer_forward"]
        mixer.__dict__.pop("_hr64_orig_mixer_forward", None)
        if entry["forward_flat_registers_pending"] is not None:
            blk.forward_flat_registers_pending = entry["forward_flat_registers_pending"]
        if idx in saved["fp8_ls_backup"]:
            q_ls, kv_ls, s15_q, s15_kv = saved["fp8_ls_backup"][idx]
            mixer._fp8_sdpa_static_ls = q_ls
            mixer._fp8_sdpa_static_kv_ls = kv_ls
            if s15_q is not None:
                mixer._s15_static_ls = s15_q
            if s15_kv is not None:
                mixer._s15_static_kv_ls = s15_kv
    model._gen9_hr64_asymtopk_patched = False  # type: ignore[attr-defined]
    delattr(model, "_gen9_hr64_asymtopk_saved")
    delattr(model, "_gen9_hr64_state_bus")
    return True


__all__ = [
    "ASYMKV_TOPK_FP8_SDPA_KVLS",
    "ASYMKV_TOPK_FP8_SDPA_QLS",
    "HR64AsymTopKConfig",
    "HR64RidgeLDAMatcher",
    "asymkv_topk_k_norm_rope",
    "asymkv_topk_k_norm_rope_pytorch_ref",
    "asymkv_topk_pool_gather",
    "asymkv_topk_pool_gather_pytorch_ref",
    "cholesky_solve_64_spd",
    "compute_asymkv_topk_lkv",
    "enable_asymkv_topk_fp8_sdpa_whitelist",
    "forward_fa3d_asymkv_topk",
    "hr64_ridgelda_match_core",
    "patch_model_hr64_ridgelda_asymtopk_gen9",
    "resolve_asymkv_topk_k",
    "select_asymkv_topk_indices",
    "unpatch_model_hr64_ridgelda_asymtopk_gen9",
]
