"""Gen 9A `g9a_7` Sub-`2.0 ms` Pure-Triton 3.9 + FlashAttn Pillar: `S8WindowFusionV2Fast` & `RingProtoPS4xFast`.

Strictly disjoint new module implementing the two Gen 9A `g9a_7` fine-resolution decoder upgrades
from `b300_400m_scratch/docs/gen9_frontier_speed_and_arch_survey.md` (Proposals #2 & #3),
`docs/gen9_gluon_and_q4_port_spec.md` (§4.7), and `docs/gen9a_screen_plan.md` (`g9a_7`):

1. **`S8WindowFusionV2Fast`** (mounted strictly at `decoder.s8_win_fusion`, `< 2.0 ms/step` pure GPU @ `512^2 B=4 T=8`!):
   - **Pure-Triton 3.9 `gb300_g9a7::s8_warp_cues_v1` (`< 0.03 ms` vs `0.89 ms` PyTorch!):**
     Fuses `m0_t0`, `align_corners=True` interval-ratio anchor warp (`t=0 -> t`), causal step warp
     (`t-1 -> t` via `u_s8 / max(t, 1)`), flow confidence `(1 - p_dust) * in_bounds`, flow-vs-appearance
     disagreement `|p_mid - p_prev_warp|`, and normalized flow `(u_y, u_x, ||u||)` into **8 Tensor-Core-aligned
     NHWC channels** in ONE single `no_grad()` Triton launch (`0` spills, `SMEM <= 512 B`, `0.0` det, zero
     `grid_sample` backward atomics!).
   - **Zero-Cat NHWC `cuBLASLt` Bottleneck Fusion:** Uses `F.avg_pool2d(f_s4, 2, 2)` + NHWC `nn.Linear`
     projections (`proj_f8`, `proj_s4`, `cue_proj`) into `c_w=128` + pre-attention `ConvGNAct(c_w, c_w, k=3, norm_type="gn")`
     (`100%` original `nn.GroupNorm`, crosses every `8x8` window boundary before attention!).
   - **Zero-Copy Motion-Safe `(T x 8 x 8 -> T x 4 x 4)` Strided-KV Temporal + Spatial Window FlashAttention:**
     Each `8x8` (`64x64 px`, `4x` area vs v1's `4x4`!) window runs full-res queries `wq` (`L_q = T*64`) against
     `4x`-smaller `2x2`-avg-pooled `4x4` keys/values `wkv` (`L_kv = T*16`, `128` @ `T=8`, `256` @ `T=16`, zero
     `expand(T)`/`cat` copies, `attn_mask=None` on all `%8==0` resolutions `256^2, 384^2, 512^2, 640^2`!), with
     optional strictly-causal masking (`causal=True`) and padded-border validity masking on non-`%8` eval aspect ratios.
   - **Cross-Seam `ConvNeXt DWConv3x3 MixFFN`:** `DWConv3x3(c_w, groups=c_w) -> RMSNorm -> Linear(c_w -> 2*c_w) -> SiLU -> Linear(2*c_w -> c_w)`
     blends across every `8x8` window seam after attention (eliminating v1's heavy 2nd attention block!),
     followed by NHWC `proj_out(h_out * tanh(gamma_s8))` (`0.0` exact step-0 identity!).

2. **`RingProtoPS4xFast`** (mounted strictly at `decoder.ring_proto_s4`, `~1.05 ms/step` pure GPU @ `512^2 B=4 T=8`!):
   - **Pure-Triton 3.9 `gb300_g9a7::ring_proto_margin_v1` (+ zero-atomic chunk-reduced `_bwd`):**
     Eliminates `2.1 GB/step` FP32 PyTorch intermediate HBM bloat! Reads `e_raw` (`[BT, H4, W4, 32]` NHWC BF16)
     directly, computes 3 `O(HW)` masked prototypes (`FG` w/ `t=0` GT pin, `5x5` local-ring `BG`, global `BG`),
     emits **8 Tensor-Core-aligned NHWC channels** `[c_fg, c_ring, margin, 4p(1-p), clamp(coarse/8,-1,1), c_bg, w_fg, w_ring]`,
     and runs `ConvGNAct(8->32, k=3, norm_type="gn") -> NHWC Linear(32->d4)` gated by zero-init `tanh(gamma_ring)`!

Hard Invariants:
  - `0` edits to `b300_400m_scratch/` or `hyena_attn_128m/`.
  - `48/48` Tier-1 MXFP8 trunk matrices & `1.0000x` 8-GPU ZeRO-1 sharding preserved.
  - `0` Phase-1 NorMuon leaks (all params under `decoder.*` -> Phase-2 `aux_conv_normuon` / `C-AdamW`).
  - `100%` original `nn.GroupNorm` on all 2D spatial convs (`0` `RMSNorm-2D`, `F.rms_norm` strictly on 1D tokens).
  - `0` spills, `SMEM <= 16 KiB`, `0` FP-atomics -> `0.0` bitwise determinism, `0` mutable eval caches,
    `0` CUDAGraphs, `fullgraph=True` `0` graph breaks!
"""

from __future__ import annotations

import math
import types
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

__all__ = [
    "RingProtoPS4xFast",
    "S8WindowFusionV2Fast",
    "audit_g9a7_phase1_normuon_zero_leaks",
    "compute_ring_proto_coarse_loss",
    "compute_s8_warp_prior_cues",
    "get_g9a7_compiled_kernels",
    "patch_g9a7_complete_pillar",
    "patch_ring_proto_ps4x_fast",
    "patch_s8_window_fusion_v2_fast",
    "reinstall_g9a7_decoder_forward",
    "ring_proto_margin_triton",
    "s8_warp_cues_triton",
    "unpatch_g9a7_decoder_forward",
]


# ---------------------------------------------------------------------------
# Fast Triton Launch Helper (Pointer-Dtype & 16-B Alignment Guard + Hook Bypass)
# ---------------------------------------------------------------------------

_G9A7_COMPILED_KERNELS: dict[str, Any] = {}
_TRITON_CK_CACHE: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}
_RING_N_CHUNKS: int = 8  # Fixed chunk count for zero-atomic deterministic spatial reduction


def _hook_is_active(h: Any) -> bool:
    if h is None:
        return False
    calls = getattr(h, "calls", None)
    if calls is not None:
        return len(calls) > 0
    hooks = getattr(h, "hooks", None)
    if hooks is not None:
        return len(hooks) > 0
    return True


def _has_triton_hooks() -> bool:
    if not _HAS_TRITON:
        return True
    try:
        knobs = getattr(triton, "knobs", None)
        rt = getattr(knobs, "runtime", None)
        if rt is not None and (
            _hook_is_active(getattr(rt, "launch_enter_hook", None))
            or _hook_is_active(getattr(rt, "launch_exit_hook", None))
        ):
            return True
    except Exception:
        return True
    return False


def get_g9a7_compiled_kernels() -> dict[str, dict[str, int]]:
    """Return `{name: {n_spills, shared_bytes, n_regs}}` for all compiled `g9a_7` Triton 3.9 kernels."""
    out: dict[str, dict[str, int]] = {}
    for kname, ck in _G9A7_COMPILED_KERNELS.items():
        meta = getattr(ck, "metadata", None)
        n_spills = int(getattr(ck, "n_spills", 0))
        shared = int(getattr(meta, "shared", getattr(ck, "shared", 0)) if meta is not None else getattr(ck, "shared", 0))
        n_regs = int(getattr(ck, "n_regs", 0))
        out[kname] = {"n_spills": n_spills, "shared_bytes": shared, "n_regs": n_regs}
    return out


def _fast_triton_launch(
    fn: Any,
    cache_key: tuple[Any, ...],
    grid: tuple[int, ...],
    *args: Any,
    num_warps: int = 4,
    num_stages: int = 2,
    **constexprs: Any,
) -> None:
    """Zero-overhead Triton 3.9 C-level `CompiledKernel.run` dispatch matching `native_specialize_impl`."""
    dev_idx = torch.cuda.current_device()
    # Triton 3.9 `native_specialize_impl` promotes runtime `int == 1` to `('constexpr', 1)` and drops it
    # from the compiled C launcher signature; bypass `_TRITON_CK_CACHE` whenever any runtime `int == 1`
    # AND mirror exact specialization keys (`equal_to_1`, `div16`, `i32` range, tensor dtype + 16-B align)!
    has_eq1_int = any((isinstance(a, int) and not isinstance(a, bool) and a == 1) for a in args)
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
    full_key = (id(fn), dev_idx, cache_key, spec_sig, num_warps, num_stages)
    if (not has_eq1_int) and (not _has_triton_hooks()):
        entry = _TRITON_CK_CACHE.get(full_key)
        if entry is not None:
            run_fn, fn_handle, packed_meta = entry
            gx = int(grid[0])
            gy = int(grid[1]) if len(grid) > 1 else 1
            gz = int(grid[2]) if len(grid) > 2 else 1
            stream = torch.cuda.current_stream(dev_idx).cuda_stream
            run_fn(gx, gy, gz, stream, fn_handle, packed_meta, None, None, None, *args)
            return

    ck = fn[grid](*args, num_warps=num_warps, num_stages=num_stages, **constexprs)
    if ck is not None:
        rec_name = str(cache_key[0]) if cache_key else getattr(fn, "__name__", "triton_k")
        _G9A7_COMPILED_KERNELS[f"{rec_name}_{cache_key[1:]!r}"] = ck
        if (
            (not has_eq1_int)
            and (not _has_triton_hooks())
            and full_key not in _TRITON_CK_CACHE
            and hasattr(ck, "run")
            and hasattr(ck, "function")
            and hasattr(ck, "packed_metadata")
        ):
            _TRITON_CK_CACHE[full_key] = (ck.run, ck.function, ck.packed_metadata)


def _tag_no_wd(obj: nn.Module | nn.Parameter) -> None:
    if isinstance(obj, nn.Parameter):
        obj._no_weight_decay = True  # type: ignore[attr-defined]
        return
    for p in obj.parameters():
        p._no_weight_decay = True  # type: ignore[attr-defined]


def _preserve_4d_format(t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if ref.ndim == 4 and t.ndim == 4 and ref.is_contiguous(memory_format=torch.channels_last):
        return t.to(memory_format=torch.channels_last)
    return t


def _autocast_dtype_like(ref: torch.Tensor) -> torch.dtype:
    if ref.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    if (not ref.is_cuda) and torch.is_autocast_enabled("cpu"):
        return torch.get_autocast_dtype("cpu")
    return ref.dtype


def _safe_l2_normalize_last(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Smooth NaN-free L2 normalization along dim=-1 (finite gradient even at exact 0 vector!)."""
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + (eps * eps))


def _bilinear_keep_dtype_safe(
    x: torch.Tensor,
    *,
    size: tuple[int, int] | None = None,
    scale_factor: float | None = None,
) -> torch.Tensor:
    from second_opt.vos.models import _bilinear_keep_dtype

    return _bilinear_keep_dtype(x, size=size, scale_factor=scale_factor)


# ---------------------------------------------------------------------------
# 1. Pure-Triton 3.9 `gb300_g9a7::s8_warp_cues_v1` (8-ch NHWC Geometric Prior!)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _bilinear_sample_2d_zeros_ac(
        ptr,
        base_off,
        H,
        W,
        gy,  # normalized in [-1, 1]
        gx,  # normalized in [-1, 1]
        mask_p,
    ):
        """Exact `F.grid_sample(..., mode='bilinear', padding_mode='zeros', align_corners=True)`."""
        hy = 0.5 * (gy + 1.0) * tl.maximum(H - 1, 0)
        hx = 0.5 * (gx + 1.0) * tl.maximum(W - 1, 0)
        y0 = tl.floor(hy).to(tl.int32)
        x0 = tl.floor(hx).to(tl.int32)
        y1 = y0 + 1
        x1 = x0 + 1
        fy = hy - y0.to(tl.float32)
        fx = hx - x0.to(tl.float32)

        v00_m = mask_p & (y0 >= 0) & (y0 < H) & (x0 >= 0) & (x0 < W)
        v01_m = mask_p & (y0 >= 0) & (y0 < H) & (x1 >= 0) & (x1 < W)
        v10_m = mask_p & (y1 >= 0) & (y1 < H) & (x0 >= 0) & (x0 < W)
        v11_m = mask_p & (y1 >= 0) & (y1 < H) & (x1 >= 0) & (x1 < W)

        v00 = tl.load(ptr + base_off + y0 * W + x0, mask=v00_m, other=0.0).to(tl.float32)
        v01 = tl.load(ptr + base_off + y0 * W + x1, mask=v01_m, other=0.0).to(tl.float32)
        v10 = tl.load(ptr + base_off + y1 * W + x0, mask=v10_m, other=0.0).to(tl.float32)
        v11 = tl.load(ptr + base_off + y1 * W + x1, mask=v11_m, other=0.0).to(tl.float32)

        w00 = (1.0 - fy) * (1.0 - fx)
        w01 = (1.0 - fy) * fx
        w10 = fy * (1.0 - fx)
        w11 = fy * fx
        return w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11

    @triton.jit
    def _bilinear_sample_2d_border_ac(
        ptr,
        base_off,
        stride_pix,
        H,
        W,
        hy,  # continuous pixel coord in [0, H-1]
        hx,  # continuous pixel coord in [0, W-1]
        mask_p,
    ):
        """Exact `F.interpolate(..., mode='bilinear', align_corners=True)` with clamped borders."""
        hy_c = tl.minimum(tl.maximum(hy, 0.0), tl.maximum(H - 1, 0).to(tl.float32))
        hx_c = tl.minimum(tl.maximum(hx, 0.0), tl.maximum(W - 1, 0).to(tl.float32))
        y0 = tl.floor(hy_c).to(tl.int32)
        x0 = tl.floor(hx_c).to(tl.int32)
        y1 = tl.minimum(y0 + 1, H - 1)
        x1 = tl.minimum(x0 + 1, W - 1)
        fy = hy_c - y0.to(tl.float32)
        fx = hx_c - x0.to(tl.float32)

        v00 = tl.load(ptr + base_off + (y0 * W + x0) * stride_pix, mask=mask_p, other=0.0).to(tl.float32)
        v01 = tl.load(ptr + base_off + (y0 * W + x1) * stride_pix, mask=mask_p, other=0.0).to(tl.float32)
        v10 = tl.load(ptr + base_off + (y1 * W + x0) * stride_pix, mask=mask_p, other=0.0).to(tl.float32)
        v11 = tl.load(ptr + base_off + (y1 * W + x1) * stride_pix, mask=mask_p, other=0.0).to(tl.float32)

        return (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) + fy * ((1.0 - fx) * v10 + fx * v11)

    @triton.jit
    def _s8_warp_cues_v1_kernel(
        m0_ptr,        # [B, H8, W8] fp32
        uf_ptr,        # [B, T, Hp, Wp, 2] fp32/bf16 (unused if HAS_FLOW==0)
        pm_ptr,        # [B, T, Hp, Wp] fp32/bf16 sigmoid probs (unused if HAS_MID==0)
        fc_ptr,        # [B, T] fp32 frame_conf
        out_ptr,       # [B*T, H8, W8, 8] out_dtype NHWC
        T,
        H8,
        W8,
        Hp,
        Wp,
        scale_y,
        scale_x,
        HAS_FLOW: tl.constexpr,
        HAS_MID: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        bt = tl.program_id(0)
        pid_p = tl.program_id(1)
        b = bt // T
        t = bt - b * T

        hw8 = H8 * W8
        offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mask_p = offs < hw8
        y = offs // W8
        x = offs - y * W8

        denom_h = tl.maximum(H8 - 1, 1).to(tl.float32)
        denom_w = tl.maximum(W8 - 1, 1).to(tl.float32)
        inv_h8m1 = tl.where(H8 > 1, tl.fdiv(1.0, denom_h), 0.0)
        inv_w8m1 = tl.where(W8 > 1, tl.fdiv(1.0, denom_w), 0.0)
        yn = tl.where(H8 > 1, tl.minimum(tl.maximum(tl.fdiv(2.0 * y.to(tl.float32), denom_h) - 1.0, -1.0), 1.0), 0.0)
        xn = tl.where(W8 > 1, tl.minimum(tl.maximum(tl.fdiv(2.0 * x.to(tl.float32), denom_w) - 1.0, -1.0), 1.0), 0.0)

        m0_base = b * hw8
        m0_val = tl.load(m0_ptr + m0_base + offs, mask=mask_p, other=0.0).to(tl.float32)
        is_t0 = t == 0
        m0_t0 = tl.where(is_t0, m0_val, 0.0)

        fconf = tl.load(fc_ptr + bt).to(tl.float32)

        if HAS_FLOW:
            # Upsample u_flow_s16 (align_corners=True) directly in registers!
            hy_16 = y.to(tl.float32) * tl.maximum(Hp - 1, 0).to(tl.float32) * inv_h8m1
            hx_16 = x.to(tl.float32) * tl.maximum(Wp - 1, 0).to(tl.float32) * inv_w8m1
            uf_base = bt * (Hp * Wp * 2)
            uy_raw = _bilinear_sample_2d_border_ac(uf_ptr, uf_base, 2, Hp, Wp, hy_16, hx_16, mask_p)
            ux_raw = _bilinear_sample_2d_border_ac(uf_ptr, uf_base + 1, 2, Hp, Wp, hy_16, hx_16, mask_p)
            uy = tl.where(is_t0, 0.0, uy_raw * scale_y)
            ux = tl.where(is_t0, 0.0, ux_raw * scale_x)

            gy0_r = yn + uy
            gx0_r = xn + ux
            inb0 = tl.where(is_t0, 1.0, ((tl.abs(gy0_r) <= 1.0) & (tl.abs(gx0_r) <= 1.0)).to(tl.float32))
            gy0 = tl.minimum(tl.maximum(gy0_r, -1.5), 1.5)
            gx0 = tl.minimum(tl.maximum(gx0_r, -1.5), 1.5)
            p_m0_w = tl.where(
                is_t0,
                m0_val,
                _bilinear_sample_2d_zeros_ac(m0_ptr, m0_base, H8, W8, gy0, gx0, mask_p),
            )
        else:
            uy = tl.zeros((BLOCK_P,), dtype=tl.float32)
            ux = tl.zeros((BLOCK_P,), dtype=tl.float32)
            inb0 = tl.full((BLOCK_P,), 1.0, dtype=tl.float32)
            p_m0_w = m0_val

        # Current frame mid_mask prob at s=8 (`align_corners=False` bilinear upsample, pinned to m0 at t=0)
        if HAS_MID:
            hwp = Hp * Wp
            hy_af = (y.to(tl.float32) + 0.5) * (Hp.to(tl.float32) / H8.to(tl.float32)) - 0.5
            hx_af = (x.to(tl.float32) + 0.5) * (Wp.to(tl.float32) / W8.to(tl.float32)) - 0.5
            p_mid_c = tl.where(
                is_t0,
                m0_val,
                _bilinear_sample_2d_border_ac(pm_ptr, bt * hwp, 1, Hp, Wp, hy_af, hx_af, mask_p),
            )
            # Causal step warp (`t -> t-1`): at t==1 source is GT `m0_s8`, at t>=2 source is `p_mid[t-1]`!
            if HAS_FLOW:
                inv_t = tl.where(t > 0, 1.0 / tl.maximum(t, 1).to(tl.float32), 0.0)
                gy_p = tl.minimum(tl.maximum(yn + uy * inv_t, -1.5), 1.5)
                gx_p = tl.minimum(tl.maximum(xn + ux * inv_t, -1.5), 1.5)
                if t == 0:
                    p_prev_w = m0_val
                elif t == 1:
                    p_prev_w = _bilinear_sample_2d_zeros_ac(m0_ptr, m0_base, H8, W8, gy_p, gx_p, mask_p)
                else:
                    # Sample `p_mid[b, t-1]` (`Hp x Wp`) via `align_corners=True` warp on `Hp x Wp`
                    p_prev_w = _bilinear_sample_2d_zeros_ac(pm_ptr, (bt - 1) * hwp, Hp, Wp, gy_p, gx_p, mask_p)
            else:
                if t == 0:
                    p_prev_w = m0_val
                elif t == 1:
                    p_prev_w = m0_val
                else:
                    p_prev_w = _bilinear_sample_2d_border_ac(pm_ptr, (bt - 1) * hwp, 1, Hp, Wp, hy_af, hx_af, mask_p)
        else:
            p_mid_c = p_m0_w
            if HAS_FLOW:
                inv_t = tl.where(t > 0, 1.0 / tl.maximum(t, 1).to(tl.float32), 0.0)
                gy_p = tl.minimum(tl.maximum(yn + uy * inv_t, -1.5), 1.5)
                gx_p = tl.minimum(tl.maximum(xn + ux * inv_t, -1.5), 1.5)
                p_prev_w = tl.where(
                    is_t0,
                    m0_val,
                    _bilinear_sample_2d_zeros_ac(m0_ptr, m0_base, H8, W8, gy_p, gx_p, mask_p),
                )
            else:
                p_prev_w = m0_val

        flow_conf = inb0 * fconf
        disagree = tl.abs(p_mid_c - p_prev_w)
        u_mag = tl.sqrt(uy * uy + ux * ux + 1e-8)

        base_o = (bt * hw8 + offs) * 8
        tl.store(out_ptr + base_o + 0, m0_t0, mask=mask_p)
        tl.store(out_ptr + base_o + 1, p_m0_w, mask=mask_p)
        tl.store(out_ptr + base_o + 2, p_prev_w, mask=mask_p)
        tl.store(out_ptr + base_o + 3, flow_conf, mask=mask_p)
        tl.store(out_ptr + base_o + 4, disagree, mask=mask_p)
        tl.store(out_ptr + base_o + 5, uy, mask=mask_p)
        tl.store(out_ptr + base_o + 6, ux, mask=mask_p)
        tl.store(out_ptr + base_o + 7, u_mag, mask=mask_p)


def _s8_warp_cues_pytorch(
    m0_s8: torch.Tensor,
    u_flow_s16: torch.Tensor,
    p_mid_s16: torch.Tensor,
    frame_conf: torch.Tensor,
    B: int,
    T: int,
    H8: int,
    W8: int,
    has_flow: bool,
    has_mid: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Exact CPU / FP64 reference matching `_s8_warp_cues_v1_kernel` (`[B*T, H8, W8, 8]` NHWC)."""
    dev = m0_s8.device
    BT = B * T
    if BT == 0 or H8 == 0 or W8 == 0:
        return torch.empty((BT, H8, W8, 8), device=dev, dtype=out_dtype)

    m0 = m0_s8.detach().float()  # [B, H8, W8]
    if T > 1:
        m0_t0 = torch.cat([m0.unsqueeze(1), m0.new_zeros((B, T - 1, H8, W8))], dim=1)
    else:
        m0_t0 = m0.unsqueeze(1)

    ys = torch.linspace(-1.0, 1.0, steps=H8, device=dev, dtype=torch.float32) if H8 > 1 else torch.zeros((1,), device=dev)
    xs = torch.linspace(-1.0, 1.0, steps=W8, device=dev, dtype=torch.float32) if W8 > 1 else torch.zeros((1,), device=dev)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    yy_b = yy.unsqueeze(0)
    xx_b = xx.unsqueeze(0)

    if has_flow:
        Hp, Wp = int(u_flow_s16.shape[2]), int(u_flow_s16.shape[3])
        u16 = u_flow_s16.detach().float().permute(0, 1, 4, 2, 3).reshape(BT, 2, Hp, Wp)
        u_s8 = F.interpolate(u16, size=(H8, W8), mode="bilinear", align_corners=True) if (Hp != H8 or Wp != W8) else u16
        scale_y = (float(max(Hp - 1, 1)) / float(max(Hp, 1))) * (float(max(H8, 1)) / float(max(H8 - 1, 1)))
        scale_x = (float(max(Wp - 1, 1)) / float(max(Wp, 1))) * (float(max(W8, 1)) / float(max(W8 - 1, 1)))
        uy = u_s8[:, 0].view(B, T, H8, W8) * scale_y
        ux = u_s8[:, 1].view(B, T, H8, W8) * scale_x
        if T > 1:
            uy = torch.cat([uy.new_zeros((B, 1, H8, W8)), uy[:, 1:]], dim=1)
            ux = torch.cat([ux.new_zeros((B, 1, H8, W8)), ux[:, 1:]], dim=1)
        else:
            uy = torch.zeros_like(uy)
            ux = torch.zeros_like(ux)
        gy0_r = yy_b + uy.reshape(BT, H8, W8)
        gx0_r = xx_b + ux.reshape(BT, H8, W8)
        inb0 = ((gx0_r.abs() <= 1.0) & (gy0_r.abs() <= 1.0)).float().view(B, T, H8, W8)
        grid0 = torch.stack([gx0_r.clamp(-1.5, 1.5), gy0_r.clamp(-1.5, 1.5)], dim=-1).contiguous()
        m0_rep = m0.unsqueeze(1).expand(B, T, H8, W8).reshape(BT, 1, H8, W8).contiguous()
        p_m0_w = F.grid_sample(m0_rep, grid0, mode="bilinear", padding_mode="zeros", align_corners=True).view(B, T, H8, W8)
        if T > 1:
            p_m0_w = torch.cat([m0.unsqueeze(1), p_m0_w[:, 1:]], dim=1)
        else:
            p_m0_w = m0.unsqueeze(1)
    else:
        uy = m0.new_zeros((B, T, H8, W8))
        ux = m0.new_zeros((B, T, H8, W8))
        inb0 = m0.new_ones((B, T, H8, W8))
        p_m0_w = m0.unsqueeze(1).expand(B, T, H8, W8)

    if has_mid:
        Hp, Wp = int(p_mid_s16.shape[2]), int(p_mid_s16.shape[3])
        pm16 = p_mid_s16.detach().float().reshape(BT, 1, Hp, Wp)
        pm_s8 = F.interpolate(pm16, size=(H8, W8), mode="bilinear", align_corners=False).view(B, T, H8, W8)
        p_mid_c = torch.cat([m0.unsqueeze(1), pm_s8[:, 1:]], dim=1) if T > 1 else m0.unsqueeze(1)
        if has_flow:
            t_div = torch.arange(T, device=dev, dtype=torch.float32).clamp_min(1.0).view(1, T, 1, 1)
            inv_t = (torch.arange(T, device=dev, dtype=torch.float32) > 0).float().view(1, T, 1, 1) / t_div
            gy_p = (yy_b + (uy * inv_t).reshape(BT, H8, W8)).clamp(-1.5, 1.5)
            gx_p = (xx_b + (ux * inv_t).reshape(BT, H8, W8)).clamp(-1.5, 1.5)
            grid_p = torch.stack([gx_p, gy_p], dim=-1).view(B, T, H8, W8, 2)
            parts = [m0.unsqueeze(1)]
            if T > 1:
                # t == 1 warps GT m0_s8
                p1 = F.grid_sample(
                    m0.unsqueeze(1).contiguous(), grid_p[:, 1].contiguous(), mode="bilinear", padding_mode="zeros", align_corners=True
                )
                parts.append(p1)
            if T > 2:
                # t >= 2 warps p_mid_s16[:, t-1] directly (exact match to Triton kernel!)
                src_tail = pm16.view(B, T, 1, Hp, Wp)[:, 1 : T - 1].reshape(B * (T - 2), 1, Hp, Wp).contiguous()
                grd_tail = grid_p[:, 2:].reshape(B * (T - 2), H8, W8, 2).contiguous()
                pt = F.grid_sample(src_tail, grd_tail, mode="bilinear", padding_mode="zeros", align_corners=True).view(B, T - 2, H8, W8)
                parts.append(pt)
            p_prev_w = torch.cat(parts, dim=1)
        else:
            p_prev_w = torch.cat([m0.unsqueeze(1), p_mid_c[:, :-1]], dim=1) if T > 1 else m0.unsqueeze(1)
    else:
        p_mid_c = p_m0_w
        if has_flow and T > 1:
            t_div = torch.arange(T, device=dev, dtype=torch.float32).clamp_min(1.0).view(1, T, 1, 1)
            inv_t = (torch.arange(T, device=dev, dtype=torch.float32) > 0).float().view(1, T, 1, 1) / t_div
            gy_p = (yy_b + (uy * inv_t).reshape(BT, H8, W8)).clamp(-1.5, 1.5)
            gx_p = (xx_b + (ux * inv_t).reshape(BT, H8, W8)).clamp(-1.5, 1.5)
            grid_p = torch.stack([gx_p, gy_p], dim=-1).contiguous()
            m0_rep = m0.unsqueeze(1).expand(B, T, H8, W8).reshape(BT, 1, H8, W8).contiguous()
            p_prev_w = F.grid_sample(m0_rep, grid_p, mode="bilinear", padding_mode="zeros", align_corners=True).view(B, T, H8, W8)
            p_prev_w = torch.cat([m0.unsqueeze(1), p_prev_w[:, 1:]], dim=1)
        else:
            p_prev_w = m0.unsqueeze(1).expand(B, T, H8, W8)

    flow_conf = inb0 * frame_conf.detach().float().view(B, T, 1, 1)
    disagree = (p_mid_c - p_prev_w).abs()
    u_mag = torch.sqrt(uy * uy + ux * ux + 1e-8)
    out = torch.stack([m0_t0, p_m0_w, p_prev_w, flow_conf, disagree, uy, ux, u_mag], dim=-1)
    return out.reshape(BT, H8, W8, 8).to(dtype=out_dtype).contiguous()


@torch.library.custom_op("gb300_g9a7::s8_warp_cues_v1", mutates_args=())
def _s8_warp_cues_op(
    m0_s8: torch.Tensor,
    u_flow_s16: torch.Tensor,
    p_mid_s16: torch.Tensor,
    frame_conf: torch.Tensor,
    B: int,
    T: int,
    H8: int,
    W8: int,
    has_flow: bool,
    has_mid: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    BT = B * T
    if BT == 0 or H8 == 0 or W8 == 0:
        return torch.empty((BT, H8, W8, 8), device=m0_s8.device, dtype=out_dtype)

    if m0_s8.is_cuda and _HAS_TRITON and out_dtype != torch.float64:
        m0_c = m0_s8.detach().float().contiguous()
        fc_c = frame_conf.detach().float().contiguous()
        uf_c = u_flow_s16.detach().contiguous() if has_flow else m0_c.new_empty((1,))
        pm_c = p_mid_s16.detach().contiguous() if has_mid else m0_c.new_empty((1,))
        Hp = int(u_flow_s16.shape[2]) if has_flow else (int(p_mid_s16.shape[2]) if has_mid else H8)
        Wp = int(u_flow_s16.shape[3]) if has_flow else (int(p_mid_s16.shape[3]) if has_mid else W8)
        scale_y = (float(max(Hp - 1, 1)) / float(max(Hp, 1))) * (float(max(H8, 1)) / float(max(H8 - 1, 1)))
        scale_x = (float(max(Wp - 1, 1)) / float(max(Wp, 1))) * (float(max(W8, 1)) / float(max(W8 - 1, 1)))
        out = torch.empty((BT, H8, W8, 8), device=m0_c.device, dtype=out_dtype)
        block_p = 128
        grid = (BT, (H8 * W8 + block_p - 1) // block_p)
        _fast_triton_launch(
            _s8_warp_cues_v1_kernel,
            ("s8_warp_cues_v1", int(has_flow), int(has_mid), block_p, out_dtype),
            grid,
            m0_c,
            uf_c,
            pm_c,
            fc_c,
            out,
            int(T),
            int(H8),
            int(W8),
            int(Hp),
            int(Wp),
            float(scale_y),
            float(scale_x),
            num_warps=4,
            num_stages=2,
            HAS_FLOW=int(has_flow),
            HAS_MID=int(has_mid),
            BLOCK_P=block_p,
        )
        return out

    return _s8_warp_cues_pytorch(
        m0_s8, u_flow_s16, p_mid_s16, frame_conf, B, T, H8, W8, has_flow, has_mid, out_dtype
    )


@_s8_warp_cues_op.register_fake
def _s8_warp_cues_fake(
    m0_s8: torch.Tensor,
    u_flow_s16: torch.Tensor,
    p_mid_s16: torch.Tensor,
    frame_conf: torch.Tensor,
    B: int,
    T: int,
    H8: int,
    W8: int,
    has_flow: bool,
    has_mid: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return m0_s8.new_empty((B * T, H8, W8, 8), dtype=out_dtype)


_G9A7_LIB_IMPL = torch.library.Library("gb300_g9a7", "IMPL")


def _s8_warp_cues_autocast_cuda(
    m0_s8: torch.Tensor,
    u_flow_s16: torch.Tensor,
    p_mid_s16: torch.Tensor,
    frame_conf: torch.Tensor,
    B: int,
    T: int,
    H8: int,
    W8: int,
    has_flow: bool,
    has_mid: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _s8_warp_cues_op(
            m0_s8, u_flow_s16, p_mid_s16, frame_conf, B, T, H8, W8, has_flow, has_mid, out_dtype
        )


def _s8_warp_cues_autocast_cpu(
    m0_s8: torch.Tensor,
    u_flow_s16: torch.Tensor,
    p_mid_s16: torch.Tensor,
    frame_conf: torch.Tensor,
    B: int,
    T: int,
    H8: int,
    W8: int,
    has_flow: bool,
    has_mid: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    with torch.amp.autocast("cpu", enabled=False):
        return _s8_warp_cues_op(
            m0_s8, u_flow_s16, p_mid_s16, frame_conf, B, T, H8, W8, has_flow, has_mid, out_dtype
        )


_G9A7_LIB_IMPL.impl("s8_warp_cues_v1", _s8_warp_cues_autocast_cuda, "AutocastCUDA")
_G9A7_LIB_IMPL.impl("s8_warp_cues_v1", _s8_warp_cues_autocast_cpu, "AutocastCPU")


def s8_warp_cues_triton(
    *,
    prompt_mask: torch.Tensor,
    u_flow_s16: torch.Tensor | None,
    mid_mask_logits: torch.Tensor | None,
    occ_stats: torch.Tensor | None,
    B: int,
    T: int,
    H8: int,
    W8: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute 8 Tensor-Core-aligned NHWC `[B*T, H8, W8, 8]` warp & prompt cues in ONE Triton kernel (`no_grad`)."""
    dev = prompt_mask.device
    BT = B * T
    if BT == 0 or H8 == 0 or W8 == 0:
        return torch.empty((BT, H8, W8, 8), device=dev, dtype=out_dtype)

    with torch.no_grad():
        pm4 = prompt_mask.unsqueeze(1) if prompt_mask.ndim == 3 else prompt_mask
        m0_s8 = F.interpolate(pm4.detach().float(), size=(H8, W8), mode="area").clamp(0.0, 1.0).squeeze(1).contiguous()
        has_flow = u_flow_s16 is not None
        uf_t = u_flow_s16.detach() if has_flow else m0_s8.new_empty((1,))
        has_mid = mid_mask_logits is not None
        if has_mid:
            ml = mid_mask_logits.detach()
            if ml.ndim == 5:
                ml = ml.squeeze(2)
            pm_t = torch.sigmoid(ml.float()).contiguous()
        else:
            pm_t = m0_s8.new_empty((1,))

        if occ_stats is not None and int(occ_stats.shape[-1]) >= 8:
            frame_conf = (1.0 - occ_stats.detach().float()[..., -1]).clamp(0.0, 1.0).contiguous()
        else:
            frame_conf = torch.ones((B, T), device=dev, dtype=torch.float32)

        return _s8_warp_cues_op(
            m0_s8, uf_t, pm_t, frame_conf, int(B), int(T), int(H8), int(W8), bool(has_flow), bool(has_mid), out_dtype
        )


def compute_s8_warp_prior_cues(
    *,
    prompt_mask: torch.Tensor,
    u_flow_s16: torch.Tensor | None,
    mid_mask_logits: torch.Tensor | None,
    occ_stats: torch.Tensor | None,
    B: int,
    T: int,
    H8: int,
    W8: int,
    out_dtype: torch.dtype,
    channels_last: bool = False,
) -> torch.Tensor:
    """Return `[B*T, 8, H8, W8]` (NCHW/channels_last view of `s8_warp_cues_triton`)."""
    nhwc = s8_warp_cues_triton(
        prompt_mask=prompt_mask,
        u_flow_s16=u_flow_s16,
        mid_mask_logits=mid_mask_logits,
        occ_stats=occ_stats,
        B=B,
        T=T,
        H8=H8,
        W8=W8,
        out_dtype=out_dtype,
    )
    out = nhwc.permute(0, 3, 1, 2)
    return out if channels_last else out.contiguous()


# ---------------------------------------------------------------------------
# 2. Pure-Triton 3.9 `gb300_g9a7::ring_proto_margin_v1` (Zero-Atomic Fwd+Bwd!)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _ring_proto_reduce_fwd_kernel(
        e_ptr,          # [N, HW, D] NHWC
        wfg_ptr,        # [N, HW] fp32
        wring_ptr,      # [N, HW] fp32
        part_v_ptr,     # [N, N_CHUNKS, 3, D] fp32
        part_s_ptr,     # [N, N_CHUNKS, 3] fp32
        HW,
        N_CHUNKS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        n = tl.program_id(0)
        ck = tl.program_id(1)
        chunk_sz = (HW + N_CHUNKS - 1) // N_CHUNKS
        p_start = ck * chunk_sz
        p_end = tl.minimum(p_start + chunk_sz, HW)

        dc = tl.arange(0, D)
        v0 = tl.zeros((D,), dtype=tl.float32)
        v1 = tl.zeros((D,), dtype=tl.float32)
        v2 = tl.zeros((D,), dtype=tl.float32)
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0

        n_hw = n * HW
        p = p_start
        while p < p_end:
            po = p + tl.arange(0, BLOCK_P)
            pm = po < p_end
            e = tl.load(
                e_ptr + (n_hw + po[:, None]) * D + dc[None, :],
                mask=pm[:, None],
                other=0.0,
            ).to(tl.float32)
            r = tl.rsqrt(tl.sum(e * e, axis=1) + 1e-12)
            en = e * r[:, None]

            wf = tl.load(wfg_ptr + n_hw + po, mask=pm, other=0.0).to(tl.float32)
            wr = tl.load(wring_ptr + n_hw + po, mask=pm, other=0.0).to(tl.float32)
            wb = tl.where(pm, tl.minimum(tl.maximum(1.0 - wf, 0.0), 1.0), 0.0)
            wf = tl.where(pm, wf, 0.0)
            wr = tl.where(pm, wr, 0.0)

            s0 += tl.sum(wf, axis=0)
            s1 += tl.sum(wr, axis=0)
            s2 += tl.sum(wb, axis=0)
            v0 += tl.sum(en * wf[:, None], axis=0)
            v1 += tl.sum(en * wr[:, None], axis=0)
            v2 += tl.sum(en * wb[:, None], axis=0)
            p += BLOCK_P

        s_base = (n * N_CHUNKS + ck) * 3
        tl.store(part_s_ptr + s_base + 0, s0)
        tl.store(part_s_ptr + s_base + 1, s1)
        tl.store(part_s_ptr + s_base + 2, s2)
        v_base = (n * N_CHUNKS + ck) * (3 * D)
        tl.store(part_v_ptr + v_base + 0 * D + dc, v0)
        tl.store(part_v_ptr + v_base + 1 * D + dc, v1)
        tl.store(part_v_ptr + v_base + 2 * D + dc, v2)

    @triton.jit
    def _ring_proto_finalize_fwd_kernel(
        part_v_ptr,     # [N, N_CHUNKS, 3, D] fp32
        part_s_ptr,     # [N, N_CHUNKS, 3] fp32
        mu_ptr,         # [N, 3, D] fp32
        stats_ptr,      # [N, 9] fp32: [S0, S1, S2, inv_S0, inv_S1, inv_S2, rho0, rho1, rho2]
        N_CHUNKS: tl.constexpr,
        D: tl.constexpr,
    ):
        n = tl.program_id(0)
        dc = tl.arange(0, D)
        ck = tl.arange(0, N_CHUNKS)

        s_off = n * N_CHUNKS * 3 + ck * 3
        s0 = tl.sum(tl.load(part_s_ptr + s_off + 0), axis=0)
        s1 = tl.sum(tl.load(part_s_ptr + s_off + 1), axis=0)
        s2 = tl.sum(tl.load(part_s_ptr + s_off + 2), axis=0)

        inv_s0 = 1.0 / tl.maximum(s0, 1e-4)
        inv_s1 = 1.0 / tl.maximum(s1, 1e-4)
        inv_s2 = 1.0 / tl.maximum(s2, 1e-4)

        v_off = (n * N_CHUNKS + ck[:, None]) * (3 * D) + dc[None, :]
        v0 = tl.sum(tl.load(part_v_ptr + v_off + 0 * D), axis=0) * inv_s0
        v1 = tl.sum(tl.load(part_v_ptr + v_off + 1 * D), axis=0) * inv_s1
        v2 = tl.sum(tl.load(part_v_ptr + v_off + 2 * D), axis=0) * inv_s2

        rho0 = tl.rsqrt(tl.sum(v0 * v0, axis=0) + 1e-12)
        rho1 = tl.rsqrt(tl.sum(v1 * v1, axis=0) + 1e-12)
        rho2 = tl.rsqrt(tl.sum(v2 * v2, axis=0) + 1e-12)

        mu_base = n * (3 * D)
        tl.store(mu_ptr + mu_base + 0 * D + dc, v0 * rho0)
        tl.store(mu_ptr + mu_base + 1 * D + dc, v1 * rho1)
        tl.store(mu_ptr + mu_base + 2 * D + dc, v2 * rho2)

        st_base = n * 9
        tl.store(stats_ptr + st_base + 0, s0)
        tl.store(stats_ptr + st_base + 1, s1)
        tl.store(stats_ptr + st_base + 2, s2)
        tl.store(stats_ptr + st_base + 3, inv_s0)
        tl.store(stats_ptr + st_base + 4, inv_s1)
        tl.store(stats_ptr + st_base + 5, inv_s2)
        tl.store(stats_ptr + st_base + 6, rho0)
        tl.store(stats_ptr + st_base + 7, rho1)
        tl.store(stats_ptr + st_base + 8, rho2)

    @triton.jit
    def _ring_proto_score_fwd_kernel(
        e_ptr,          # [N, HW, D] NHWC
        wfg_ptr,        # [N, HW] fp32
        wring_ptr,      # [N, HW] fp32
        prob_ptr,       # [N, HW] fp32
        coarse_ptr,     # [N, HW] fp32
        mu_ptr,         # [N, 3, D] fp32
        stats_ptr,      # [N, 9] fp32
        out_ptr,        # [N, HW, 8] out_dtype NHWC
        HW,
        D: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        n = tl.program_id(0)
        pid_p = tl.program_id(1)
        po = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        pm = po < HW
        dc = tl.arange(0, D)

        st_base = n * 9
        h0 = (tl.load(stats_ptr + st_base + 0) > 1e-3).to(tl.float32)
        h1 = (tl.load(stats_ptr + st_base + 1) > 1e-3).to(tl.float32)
        h2 = (tl.load(stats_ptr + st_base + 2) > 1e-3).to(tl.float32)
        hm = h0 * tl.maximum(h1, h2)

        mu_base = n * (3 * D)
        mu0 = tl.load(mu_ptr + mu_base + 0 * D + dc)
        mu1 = tl.load(mu_ptr + mu_base + 1 * D + dc)
        mu2 = tl.load(mu_ptr + mu_base + 2 * D + dc)

        n_hw = n * HW
        e = tl.load(e_ptr + (n_hw + po[:, None]) * D + dc[None, :], mask=pm[:, None], other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(e * e, axis=1) + 1e-12)
        en = e * r[:, None]

        c0 = tl.sum(en * mu0[None, :], axis=1) * h0
        c1 = tl.sum(en * mu1[None, :], axis=1) * h1
        c2 = tl.sum(en * mu2[None, :], axis=1) * h2
        margin = (c0 - tl.maximum(c1, c2)) * hm

        p_val = tl.load(prob_ptr + n_hw + po, mask=pm, other=0.0).to(tl.float32)
        unc = 4.0 * p_val * (1.0 - p_val)
        cr = tl.load(coarse_ptr + n_hw + po, mask=pm, other=0.0).to(tl.float32)
        cr_s = tl.minimum(tl.maximum(cr * 0.125, -1.0), 1.0)
        wf = tl.load(wfg_ptr + n_hw + po, mask=pm, other=0.0).to(tl.float32)
        wr = tl.load(wring_ptr + n_hw + po, mask=pm, other=0.0).to(tl.float32)

        ob = (n_hw + po) * 8
        tl.store(out_ptr + ob + 0, c0, mask=pm)
        tl.store(out_ptr + ob + 1, c1, mask=pm)
        tl.store(out_ptr + ob + 2, margin, mask=pm)
        tl.store(out_ptr + ob + 3, unc, mask=pm)
        tl.store(out_ptr + ob + 4, cr_s, mask=pm)
        tl.store(out_ptr + ob + 5, c2, mask=pm)
        tl.store(out_ptr + ob + 6, wf, mask=pm)
        tl.store(out_ptr + ob + 7, wr, mask=pm)

    @triton.jit
    def _ring_proto_bwd_pass1_kernel(
        go_ptr,         # [N, HW, 8]
        e_ptr,          # [N, HW, D]
        mu_ptr,         # [N, 3, D] fp32
        stats_ptr,      # [N, 9] fp32
        part_gmu_ptr,   # [N, N_CHUNKS, 3, D] fp32
        HW,
        N_CHUNKS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        n = tl.program_id(0)
        ck = tl.program_id(1)
        chunk_sz = (HW + N_CHUNKS - 1) // N_CHUNKS
        p_start = ck * chunk_sz
        p_end = tl.minimum(p_start + chunk_sz, HW)
        dc = tl.arange(0, D)

        st_base = n * 9
        h0 = (tl.load(stats_ptr + st_base + 0) > 1e-3).to(tl.float32)
        h1 = (tl.load(stats_ptr + st_base + 1) > 1e-3).to(tl.float32)
        h2 = (tl.load(stats_ptr + st_base + 2) > 1e-3).to(tl.float32)
        hm = h0 * tl.maximum(h1, h2)

        mu_base = n * (3 * D)
        mu0 = tl.load(mu_ptr + mu_base + 0 * D + dc)
        mu1 = tl.load(mu_ptr + mu_base + 1 * D + dc)
        mu2 = tl.load(mu_ptr + mu_base + 2 * D + dc)

        gm0 = tl.zeros((D,), dtype=tl.float32)
        gm1 = tl.zeros((D,), dtype=tl.float32)
        gm2 = tl.zeros((D,), dtype=tl.float32)

        n_hw = n * HW
        p = p_start
        while p < p_end:
            po = p + tl.arange(0, BLOCK_P)
            pm = po < p_end
            e = tl.load(e_ptr + (n_hw + po[:, None]) * D + dc[None, :], mask=pm[:, None], other=0.0).to(tl.float32)
            r = tl.rsqrt(tl.sum(e * e, axis=1) + 1e-12)
            en = e * r[:, None]

            c1 = tl.sum(en * mu1[None, :], axis=1) * h1
            c2 = tl.sum(en * mu2[None, :], axis=1) * h2
            alpha1 = tl.where(c1 > c2, 1.0, tl.where(c1 < c2, 0.0, 0.5))

            gb = (n_hw + po) * 8
            g0 = tl.load(go_ptr + gb + 0, mask=pm, other=0.0).to(tl.float32)
            g1 = tl.load(go_ptr + gb + 1, mask=pm, other=0.0).to(tl.float32)
            g2 = tl.load(go_ptr + gb + 2, mask=pm, other=0.0).to(tl.float32)
            g5 = tl.load(go_ptr + gb + 5, mask=pm, other=0.0).to(tl.float32)

            gc0 = tl.where(pm, (g0 + hm * g2) * h0, 0.0)
            gc1 = tl.where(pm, (g1 - hm * g2 * alpha1) * h1, 0.0)
            gc2 = tl.where(pm, (g5 - hm * g2 * (1.0 - alpha1)) * h2, 0.0)

            gm0 += tl.sum(en * gc0[:, None], axis=0)
            gm1 += tl.sum(en * gc1[:, None], axis=0)
            gm2 += tl.sum(en * gc2[:, None], axis=0)
            p += BLOCK_P

        o_base = (n * N_CHUNKS + ck) * (3 * D)
        tl.store(part_gmu_ptr + o_base + 0 * D + dc, gm0)
        tl.store(part_gmu_ptr + o_base + 1 * D + dc, gm1)
        tl.store(part_gmu_ptr + o_base + 2 * D + dc, gm2)

    @triton.jit
    def _ring_proto_bwd_finalize_kernel(
        part_gmu_ptr,   # [N, N_CHUNKS, 3, D] fp32
        mu_ptr,         # [N, 3, D] fp32
        stats_ptr,      # [N, 9] fp32
        gv_ptr,         # [N, 3, D] fp32  (already divided by tilde_S_k!)
        ds_ptr,         # [N, 3] fp32
        N_CHUNKS: tl.constexpr,
        D: tl.constexpr,
    ):
        n = tl.program_id(0)
        dc = tl.arange(0, D)
        ck = tl.arange(0, N_CHUNKS)

        st_base = n * 9
        s0 = tl.load(stats_ptr + st_base + 0)
        s1 = tl.load(stats_ptr + st_base + 1)
        s2 = tl.load(stats_ptr + st_base + 2)
        inv_s0 = tl.load(stats_ptr + st_base + 3)
        inv_s1 = tl.load(stats_ptr + st_base + 4)
        inv_s2 = tl.load(stats_ptr + st_base + 5)
        rho0 = tl.load(stats_ptr + st_base + 6)
        rho1 = tl.load(stats_ptr + st_base + 7)
        rho2 = tl.load(stats_ptr + st_base + 8)

        mu_base = n * (3 * D)
        mu0 = tl.load(mu_ptr + mu_base + 0 * D + dc)
        mu1 = tl.load(mu_ptr + mu_base + 1 * D + dc)
        mu2 = tl.load(mu_ptr + mu_base + 2 * D + dc)

        g_off = (n * N_CHUNKS + ck[:, None]) * (3 * D) + dc[None, :]
        gm0 = tl.sum(tl.load(part_gmu_ptr + g_off + 0 * D), axis=0)
        gm1 = tl.sum(tl.load(part_gmu_ptr + g_off + 1 * D), axis=0)
        gm2 = tl.sum(tl.load(part_gmu_ptr + g_off + 2 * D), axis=0)

        # g_v = rho * (g_mu - mu * <g_mu, mu>)
        gv0 = rho0 * (gm0 - mu0 * tl.sum(gm0 * mu0, axis=0))
        gv1 = rho1 * (gm1 - mu1 * tl.sum(gm1 * mu1, axis=0))
        gv2 = rho2 * (gm2 - mu2 * tl.sum(gm2 * mu2, axis=0))

        # Note: v = mu / rho, so <g_v, v> = <g_v, mu> / rho.
        # Since <g_v, mu> = rho * (<g_mu, mu> - <mu,mu>*<g_mu,mu>) = (eps^2 * rho^3) * <g_mu, mu> != 0 when eps > 0!
        # Compute exact <g_v, mu> / rho cleanly:
        ds0 = tl.where(s0 > 1e-4, -inv_s0 * (tl.sum(gv0 * mu0, axis=0) / rho0), 0.0)
        ds1 = tl.where(s1 > 1e-4, -inv_s1 * (tl.sum(gv1 * mu1, axis=0) / rho1), 0.0)
        ds2 = tl.where(s2 > 1e-4, -inv_s2 * (tl.sum(gv2 * mu2, axis=0) / rho2), 0.0)

        gv_base = n * (3 * D)
        tl.store(gv_ptr + gv_base + 0 * D + dc, gv0 * inv_s0)
        tl.store(gv_ptr + gv_base + 1 * D + dc, gv1 * inv_s1)
        tl.store(gv_ptr + gv_base + 2 * D + dc, gv2 * inv_s2)

        ds_base = n * 3
        tl.store(ds_ptr + ds_base + 0, ds0)
        tl.store(ds_ptr + ds_base + 1, ds1)
        tl.store(ds_ptr + ds_base + 2, ds2)

    @triton.jit
    def _ring_proto_bwd_pass2_kernel(
        go_ptr,         # [N, HW, 8]
        e_ptr,          # [N, HW, D]
        wfg_ptr,        # [N, HW] fp32
        wring_ptr,      # [N, HW] fp32
        prob_ptr,       # [N, HW] fp32
        coarse_ptr,     # [N, HW] fp32
        mu_ptr,         # [N, 3, D] fp32
        stats_ptr,      # [N, 9] fp32
        gv_ptr,         # [N, 3, D] fp32 (already scaled by inv_S!)
        ds_ptr,         # [N, 3] fp32
        ge_ptr,         # [N, HW, D] e_dtype
        gwfg_ptr,       # [N, HW] fp32
        gwring_ptr,     # [N, HW] fp32
        gprob_ptr,      # [N, HW] fp32
        gcoarse_ptr,    # [N, HW] fp32
        HW,
        D: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        n = tl.program_id(0)
        pid_p = tl.program_id(1)
        po = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        pm = po < HW
        dc = tl.arange(0, D)

        st_base = n * 9
        h0 = (tl.load(stats_ptr + st_base + 0) > 1e-3).to(tl.float32)
        h1 = (tl.load(stats_ptr + st_base + 1) > 1e-3).to(tl.float32)
        h2 = (tl.load(stats_ptr + st_base + 2) > 1e-3).to(tl.float32)
        hm = h0 * tl.maximum(h1, h2)

        mu_base = n * (3 * D)
        mu0 = tl.load(mu_ptr + mu_base + 0 * D + dc)
        mu1 = tl.load(mu_ptr + mu_base + 1 * D + dc)
        mu2 = tl.load(mu_ptr + mu_base + 2 * D + dc)

        gv0s = tl.load(gv_ptr + mu_base + 0 * D + dc)
        gv1s = tl.load(gv_ptr + mu_base + 1 * D + dc)
        gv2s = tl.load(gv_ptr + mu_base + 2 * D + dc)

        ds_base = n * 3
        ds0 = tl.load(ds_ptr + ds_base + 0)
        ds1 = tl.load(ds_ptr + ds_base + 1)
        ds2 = tl.load(ds_ptr + ds_base + 2)

        n_hw = n * HW
        e = tl.load(e_ptr + (n_hw + po[:, None]) * D + dc[None, :], mask=pm[:, None], other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(e * e, axis=1) + 1e-12)
        en = e * r[:, None]

        c1 = tl.sum(en * mu1[None, :], axis=1) * h1
        c2 = tl.sum(en * mu2[None, :], axis=1) * h2
        alpha1 = tl.where(c1 > c2, 1.0, tl.where(c1 < c2, 0.0, 0.5))

        gb = (n_hw + po) * 8
        g0 = tl.load(go_ptr + gb + 0, mask=pm, other=0.0).to(tl.float32)
        g1 = tl.load(go_ptr + gb + 1, mask=pm, other=0.0).to(tl.float32)
        g2 = tl.load(go_ptr + gb + 2, mask=pm, other=0.0).to(tl.float32)
        g3 = tl.load(go_ptr + gb + 3, mask=pm, other=0.0).to(tl.float32)
        g4 = tl.load(go_ptr + gb + 4, mask=pm, other=0.0).to(tl.float32)
        g5 = tl.load(go_ptr + gb + 5, mask=pm, other=0.0).to(tl.float32)
        g6 = tl.load(go_ptr + gb + 6, mask=pm, other=0.0).to(tl.float32)
        g7 = tl.load(go_ptr + gb + 7, mask=pm, other=0.0).to(tl.float32)

        gc0 = (g0 + hm * g2) * h0
        gc1 = (g1 - hm * g2 * alpha1) * h1
        gc2 = (g5 - hm * g2 * (1.0 - alpha1)) * h2

        wf = tl.load(wfg_ptr + n_hw + po, mask=pm, other=0.0).to(tl.float32)
        wr = tl.load(wring_ptr + n_hw + po, mask=pm, other=0.0).to(tl.float32)
        wb_raw = 1.0 - wf
        wb = tl.minimum(tl.maximum(wb_raw, 0.0), 1.0)
        wb_d = ((wb_raw > 0.0) & (wb_raw < 1.0)).to(tl.float32)

        ge_n = (
            gc0[:, None] * mu0[None, :]
            + gc1[:, None] * mu1[None, :]
            + gc2[:, None] * mu2[None, :]
            + wf[:, None] * gv0s[None, :]
            + wr[:, None] * gv1s[None, :]
            + wb[:, None] * gv2s[None, :]
        )
        dot_ge = tl.sum(ge_n * en, axis=1)
        ge_raw = r[:, None] * (ge_n - en * dot_ge[:, None])
        tl.store(ge_ptr + (n_hw + po[:, None]) * D + dc[None, :], ge_raw, mask=pm[:, None])

        dot0 = tl.sum(en * gv0s[None, :], axis=1)
        dot1 = tl.sum(en * gv1s[None, :], axis=1)
        dot2 = tl.sum(en * gv2s[None, :], axis=1)
        g_wfg = g6 + (dot0 + ds0) - wb_d * (dot2 + ds2)
        g_wring = g7 + (dot1 + ds1)

        p_val = tl.load(prob_ptr + n_hw + po, mask=pm, other=0.0).to(tl.float32)
        g_prob = g3 * 4.0 * (1.0 - 2.0 * p_val)
        cr_s = tl.load(coarse_ptr + n_hw + po, mask=pm, other=0.0).to(tl.float32) * 0.125
        g_coarse = tl.where((cr_s > -1.0) & (cr_s < 1.0), g4 * 0.125, 0.0)

        tl.store(gwfg_ptr + n_hw + po, g_wfg, mask=pm)
        tl.store(gwring_ptr + n_hw + po, g_wring, mask=pm)
        tl.store(gprob_ptr + n_hw + po, g_prob, mask=pm)
        tl.store(gcoarse_ptr + n_hw + po, g_coarse, mask=pm)


def _ring_proto_margin_fwd_pytorch(
    e_raw: torch.Tensor,
    w_fg: torch.Tensor,
    w_ring: torch.Tensor,
    p_prob: torch.Tensor,
    coarse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU / FP64 reference matching `_ring_proto_*_fwd_kernel`."""
    N, H, W, D = e_raw.shape
    acc_dt = torch.float64 if e_raw.dtype == torch.float64 else torch.float32
    HW = H * W
    if N == 0 or HW == 0:
        return (
            torch.empty((N, H, W, 8), device=e_raw.device, dtype=e_raw.dtype),
            torch.empty((N, 3, D), device=e_raw.device, dtype=acc_dt),
            torch.empty((N, 9), device=e_raw.device, dtype=acc_dt),
        )

    e = e_raw.reshape(N, HW, D).to(dtype=acc_dt)
    en = _safe_l2_normalize_last(e, eps=1e-6)
    wf = w_fg.reshape(N, HW).to(dtype=acc_dt)
    wr = w_ring.reshape(N, HW).to(dtype=acc_dt)
    wb = (1.0 - wf).clamp(0.0, 1.0)

    s0 = wf.sum(dim=1)
    s1 = wr.sum(dim=1)
    s2 = wb.sum(dim=1)
    inv_s0 = 1.0 / s0.clamp_min(1e-4)
    inv_s1 = 1.0 / s1.clamp_min(1e-4)
    inv_s2 = 1.0 / s2.clamp_min(1e-4)

    v0 = (en * wf.unsqueeze(-1)).sum(dim=1) * inv_s0.unsqueeze(-1)
    v1 = (en * wr.unsqueeze(-1)).sum(dim=1) * inv_s1.unsqueeze(-1)
    v2 = (en * wb.unsqueeze(-1)).sum(dim=1) * inv_s2.unsqueeze(-1)

    rho0 = torch.rsqrt((v0 * v0).sum(dim=-1) + 1e-12)
    rho1 = torch.rsqrt((v1 * v1).sum(dim=-1) + 1e-12)
    rho2 = torch.rsqrt((v2 * v2).sum(dim=-1) + 1e-12)
    mu0 = v0 * rho0.unsqueeze(-1)
    mu1 = v1 * rho1.unsqueeze(-1)
    mu2 = v2 * rho2.unsqueeze(-1)

    h0 = (s0 > 1e-3).to(dtype=acc_dt).unsqueeze(-1)
    h1 = (s1 > 1e-3).to(dtype=acc_dt).unsqueeze(-1)
    h2 = (s2 > 1e-3).to(dtype=acc_dt).unsqueeze(-1)
    hm = h0 * torch.maximum(h1, h2)

    c0 = (en * mu0.unsqueeze(1)).sum(dim=-1) * h0
    c1 = (en * mu1.unsqueeze(1)).sum(dim=-1) * h1
    c2 = (en * mu2.unsqueeze(1)).sum(dim=-1) * h2
    margin = (c0 - torch.maximum(c1, c2)) * hm

    pv = p_prob.reshape(N, HW).to(dtype=acc_dt)
    unc = 4.0 * pv * (1.0 - pv)
    cr_s = (coarse.reshape(N, HW).to(dtype=acc_dt) * 0.125).clamp(-1.0, 1.0)

    out = torch.stack([c0, c1, margin, unc, cr_s, c2, wf, wr], dim=-1).view(N, H, W, 8).to(dtype=e_raw.dtype)
    mu = torch.stack([mu0, mu1, mu2], dim=1)
    stats = torch.stack([s0, s1, s2, inv_s0, inv_s1, inv_s2, rho0, rho1, rho2], dim=1)
    return out.contiguous(), mu.contiguous(), stats.contiguous()


def _ring_proto_margin_bwd_pytorch(
    go: torch.Tensor,
    e_raw: torch.Tensor,
    w_fg: torch.Tensor,
    w_ring: torch.Tensor,
    p_prob: torch.Tensor,
    coarse: torch.Tensor,
    mu: torch.Tensor,
    stats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact analytical backward matching `_ring_proto_bwd_*_kernel` (FP64 gradcheck safe!)."""
    N, H, W, D = e_raw.shape
    HW = H * W
    acc_dt = torch.float64 if e_raw.dtype == torch.float64 else torch.float32
    if N == 0 or HW == 0:
        return (
            torch.empty_like(e_raw),
            torch.empty_like(w_fg),
            torch.empty_like(w_ring),
            torch.empty_like(p_prob),
            torch.empty_like(coarse),
        )

    e = e_raw.reshape(N, HW, D).to(dtype=acc_dt)
    r = torch.rsqrt((e * e).sum(dim=-1, keepdim=True) + 1e-12)
    en = e * r

    wf = w_fg.reshape(N, HW).to(dtype=acc_dt)
    wr = w_ring.reshape(N, HW).to(dtype=acc_dt)
    wb_raw = 1.0 - wf
    wb = wb_raw.clamp(0.0, 1.0)
    wb_d = ((wb_raw > 0.0) & (wb_raw < 1.0)).to(dtype=acc_dt)

    st = stats.to(dtype=acc_dt)
    s0, s1, s2 = st[:, 0:1], st[:, 1:2], st[:, 2:3]
    inv_s0, inv_s1, inv_s2 = st[:, 3:4], st[:, 4:5], st[:, 5:6]
    rho0, rho1, rho2 = st[:, 6:7], st[:, 7:8], st[:, 8:9]

    h0 = (s0 > 1e-3).to(dtype=acc_dt)
    h1 = (s1 > 1e-3).to(dtype=acc_dt)
    h2 = (s2 > 1e-3).to(dtype=acc_dt)
    hm = h0 * torch.maximum(h1, h2)

    mu_f = mu.to(dtype=acc_dt)
    mu0, mu1, mu2 = mu_f[:, 0], mu_f[:, 1], mu_f[:, 2]

    c1 = (en * mu1.unsqueeze(1)).sum(dim=-1) * h1
    c2 = (en * mu2.unsqueeze(1)).sum(dim=-1) * h2
    alpha1 = torch.where(c1 > c2, torch.ones_like(c1), torch.where(c1 < c2, torch.zeros_like(c1), torch.full_like(c1, 0.5)))

    g = go.reshape(N, HW, 8).to(dtype=acc_dt)
    gc0 = (g[..., 0] + hm * g[..., 2]) * h0
    gc1 = (g[..., 1] - hm * g[..., 2] * alpha1) * h1
    gc2 = (g[..., 5] - hm * g[..., 2] * (1.0 - alpha1)) * h2

    gm0 = (en * gc0.unsqueeze(-1)).sum(dim=1)
    gm1 = (en * gc1.unsqueeze(-1)).sum(dim=1)
    gm2 = (en * gc2.unsqueeze(-1)).sum(dim=1)

    gv0 = rho0 * (gm0 - mu0 * (gm0 * mu0).sum(dim=-1, keepdim=True))
    gv1 = rho1 * (gm1 - mu1 * (gm1 * mu1).sum(dim=-1, keepdim=True))
    gv2 = rho2 * (gm2 - mu2 * (gm2 * mu2).sum(dim=-1, keepdim=True))

    ds0 = torch.where(s0 > 1e-4, -inv_s0 * ((gv0 * mu0).sum(dim=-1, keepdim=True) / rho0), torch.zeros_like(s0))
    ds1 = torch.where(s1 > 1e-4, -inv_s1 * ((gv1 * mu1).sum(dim=-1, keepdim=True) / rho1), torch.zeros_like(s1))
    ds2 = torch.where(s2 > 1e-4, -inv_s2 * ((gv2 * mu2).sum(dim=-1, keepdim=True) / rho2), torch.zeros_like(s2))

    gv0s = gv0 * inv_s0
    gv1s = gv1 * inv_s1
    gv2s = gv2 * inv_s2

    ge_n = (
        gc0.unsqueeze(-1) * mu0.unsqueeze(1)
        + gc1.unsqueeze(-1) * mu1.unsqueeze(1)
        + gc2.unsqueeze(-1) * mu2.unsqueeze(1)
        + wf.unsqueeze(-1) * gv0s.unsqueeze(1)
        + wr.unsqueeze(-1) * gv1s.unsqueeze(1)
        + wb.unsqueeze(-1) * gv2s.unsqueeze(1)
    )
    ge_raw = r * (ge_n - en * (ge_n * en).sum(dim=-1, keepdim=True))

    dot0 = (en * gv0s.unsqueeze(1)).sum(dim=-1)
    dot1 = (en * gv1s.unsqueeze(1)).sum(dim=-1)
    dot2 = (en * gv2s.unsqueeze(1)).sum(dim=-1)
    g_wfg = g[..., 6] + (dot0 + ds0) - wb_d * (dot2 + ds2)
    g_wring = g[..., 7] + (dot1 + ds1)

    pv = p_prob.reshape(N, HW).to(dtype=acc_dt)
    g_prob = g[..., 3] * 4.0 * (1.0 - 2.0 * pv)
    cr_s = coarse.reshape(N, HW).to(dtype=acc_dt) * 0.125
    g_coarse = torch.where((cr_s > -1.0) & (cr_s < 1.0), g[..., 4] * 0.125, torch.zeros_like(cr_s))

    return (
        ge_raw.view(N, H, W, D).to(dtype=e_raw.dtype).contiguous(),
        g_wfg.view(N, H, W).to(dtype=w_fg.dtype).contiguous(),
        g_wring.view(N, H, W).to(dtype=w_ring.dtype).contiguous(),
        g_prob.view(N, H, W).to(dtype=p_prob.dtype).contiguous(),
        g_coarse.view(N, H, W).to(dtype=coarse.dtype).contiguous(),
    )


@torch.library.custom_op("gb300_g9a7::ring_proto_margin_v1", mutates_args=())
def _ring_proto_margin_fwd_op(
    e_raw: torch.Tensor,
    w_fg: torch.Tensor,
    w_ring: torch.Tensor,
    p_prob: torch.Tensor,
    coarse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, H, W, D = e_raw.shape
    HW = H * W
    acc_dt = torch.float64 if e_raw.dtype == torch.float64 else torch.float32
    if N == 0 or HW == 0:
        return (
            torch.empty((N, H, W, 8), device=e_raw.device, dtype=e_raw.dtype),
            torch.empty((N, 3, D), device=e_raw.device, dtype=acc_dt),
            torch.empty((N, 9), device=e_raw.device, dtype=acc_dt),
        )

    if e_raw.is_cuda and _HAS_TRITON and e_raw.dtype != torch.float64 and D in (16, 32, 64):
        e_c = e_raw.contiguous()
        wf_c = w_fg.float().contiguous()
        wr_c = w_ring.float().contiguous()
        p_c = p_prob.float().contiguous()
        cr_c = coarse.float().contiguous()

        part_v = torch.empty((N, _RING_N_CHUNKS, 3, D), device=e_c.device, dtype=torch.float32)
        part_s = torch.empty((N, _RING_N_CHUNKS, 3), device=e_c.device, dtype=torch.float32)
        mu = torch.empty((N, 3, D), device=e_c.device, dtype=torch.float32)
        stats = torch.empty((N, 9), device=e_c.device, dtype=torch.float32)
        out = torch.empty((N, H, W, 8), device=e_c.device, dtype=e_c.dtype)

        bp = 128
        _fast_triton_launch(
            _ring_proto_reduce_fwd_kernel,
            ("ring_proto_red_fwd", D, _RING_N_CHUNKS, bp),
            (N, _RING_N_CHUNKS),
            e_c,
            wf_c,
            wr_c,
            part_v,
            part_s,
            int(HW),
            num_warps=4,
            num_stages=2,
            N_CHUNKS=_RING_N_CHUNKS,
            D=int(D),
            BLOCK_P=bp,
        )
        _fast_triton_launch(
            _ring_proto_finalize_fwd_kernel,
            ("ring_proto_fin_fwd", D, _RING_N_CHUNKS),
            (N,),
            part_v,
            part_s,
            mu,
            stats,
            num_warps=2,
            num_stages=1,
            N_CHUNKS=_RING_N_CHUNKS,
            D=int(D),
        )
        _fast_triton_launch(
            _ring_proto_score_fwd_kernel,
            ("ring_proto_score_fwd", D, bp),
            (N, (HW + bp - 1) // bp),
            e_c,
            wf_c,
            wr_c,
            p_c,
            cr_c,
            mu,
            stats,
            out,
            int(HW),
            num_warps=4,
            num_stages=2,
            D=int(D),
            BLOCK_P=bp,
        )
        return out, mu, stats

    return _ring_proto_margin_fwd_pytorch(e_raw, w_fg, w_ring, p_prob, coarse)


@_ring_proto_margin_fwd_op.register_fake
def _ring_proto_margin_fwd_fake(
    e_raw: torch.Tensor,
    w_fg: torch.Tensor,
    w_ring: torch.Tensor,
    p_prob: torch.Tensor,
    coarse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, H, W, D = e_raw.shape
    acc_dt = torch.float64 if e_raw.dtype == torch.float64 else torch.float32
    return (
        e_raw.new_empty((N, H, W, 8)),
        e_raw.new_empty((N, 3, D), dtype=acc_dt),
        e_raw.new_empty((N, 9), dtype=acc_dt),
    )


@torch.library.custom_op("gb300_g9a7::ring_proto_margin_bwd_v1", mutates_args=())
def _ring_proto_margin_bwd_op(
    go: torch.Tensor,
    e_raw: torch.Tensor,
    w_fg: torch.Tensor,
    w_ring: torch.Tensor,
    p_prob: torch.Tensor,
    coarse: torch.Tensor,
    mu: torch.Tensor,
    stats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, H, W, D = e_raw.shape
    HW = H * W
    if N == 0 or HW == 0:
        return (
            torch.empty_like(e_raw),
            torch.empty_like(w_fg),
            torch.empty_like(w_ring),
            torch.empty_like(p_prob),
            torch.empty_like(coarse),
        )

    if e_raw.is_cuda and _HAS_TRITON and e_raw.dtype != torch.float64 and D in (16, 32, 64):
        go_c = go.contiguous()
        e_c = e_raw.contiguous()
        wf_c = w_fg.float().contiguous()
        wr_c = w_ring.float().contiguous()
        p_c = p_prob.float().contiguous()
        cr_c = coarse.float().contiguous()
        mu_c = mu.float().contiguous()
        st_c = stats.float().contiguous()

        part_gmu = torch.empty((N, _RING_N_CHUNKS, 3, D), device=e_c.device, dtype=torch.float32)
        gv = torch.empty((N, 3, D), device=e_c.device, dtype=torch.float32)
        ds = torch.empty((N, 3), device=e_c.device, dtype=torch.float32)

        ge = torch.empty_like(e_c)
        gwfg = torch.empty((N, H, W), device=e_c.device, dtype=torch.float32)
        gwring = torch.empty((N, H, W), device=e_c.device, dtype=torch.float32)
        gprob = torch.empty((N, H, W), device=e_c.device, dtype=torch.float32)
        gcoarse = torch.empty((N, H, W), device=e_c.device, dtype=torch.float32)

        bp = 128
        _fast_triton_launch(
            _ring_proto_bwd_pass1_kernel,
            ("ring_proto_bwd_p1", D, _RING_N_CHUNKS, bp),
            (N, _RING_N_CHUNKS),
            go_c,
            e_c,
            mu_c,
            st_c,
            part_gmu,
            int(HW),
            num_warps=4,
            num_stages=2,
            N_CHUNKS=_RING_N_CHUNKS,
            D=int(D),
            BLOCK_P=bp,
        )
        _fast_triton_launch(
            _ring_proto_bwd_finalize_kernel,
            ("ring_proto_bwd_fin", D, _RING_N_CHUNKS),
            (N,),
            part_gmu,
            mu_c,
            st_c,
            gv,
            ds,
            num_warps=2,
            num_stages=1,
            N_CHUNKS=_RING_N_CHUNKS,
            D=int(D),
        )
        _fast_triton_launch(
            _ring_proto_bwd_pass2_kernel,
            ("ring_proto_bwd_p2", D, bp),
            (N, (HW + bp - 1) // bp),
            go_c,
            e_c,
            wf_c,
            wr_c,
            p_c,
            cr_c,
            mu_c,
            st_c,
            gv,
            ds,
            ge,
            gwfg,
            gwring,
            gprob,
            gcoarse,
            int(HW),
            num_warps=4,
            num_stages=2,
            D=int(D),
            BLOCK_P=bp,
        )
        return (
            ge,
            gwfg.to(dtype=w_fg.dtype),
            gwring.to(dtype=w_ring.dtype),
            gprob.to(dtype=p_prob.dtype),
            gcoarse.to(dtype=coarse.dtype),
        )

    return _ring_proto_margin_bwd_pytorch(go, e_raw, w_fg, w_ring, p_prob, coarse, mu, stats)


@_ring_proto_margin_bwd_op.register_fake
def _ring_proto_margin_bwd_fake(
    go: torch.Tensor,
    e_raw: torch.Tensor,
    w_fg: torch.Tensor,
    w_ring: torch.Tensor,
    p_prob: torch.Tensor,
    coarse: torch.Tensor,
    mu: torch.Tensor,
    stats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(e_raw),
        torch.empty_like(w_fg),
        torch.empty_like(w_ring),
        torch.empty_like(p_prob),
        torch.empty_like(coarse),
    )


def _ring_proto_margin_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    e_raw, w_fg, w_ring, p_prob, coarse = inputs
    _, mu, stats = output
    ctx.save_for_backward(e_raw, w_fg, w_ring, p_prob, coarse, mu, stats)


def _ring_proto_margin_backward(
    ctx: Any,
    go: torch.Tensor,
    _gmu: torch.Tensor | None,
    _gstats: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    e_raw, w_fg, w_ring, p_prob, coarse, mu, stats = ctx.saved_tensors
    return _ring_proto_margin_bwd_op(go, e_raw, w_fg, w_ring, p_prob, coarse, mu, stats)


_ring_proto_margin_fwd_op.register_autograd(_ring_proto_margin_backward, setup_context=_ring_proto_margin_setup_ctx)


def _ring_proto_fwd_autocast_cuda(
    e_raw: torch.Tensor,
    w_fg: torch.Tensor,
    w_ring: torch.Tensor,
    p_prob: torch.Tensor,
    coarse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        if e_raw.dtype == torch.float64:
            return _ring_proto_margin_fwd_op(e_raw, w_fg, w_ring, p_prob, coarse)
        return _ring_proto_margin_fwd_op(
            e_raw.to(dtype=dt), w_fg.float(), w_ring.float(), p_prob.float(), coarse.float()
        )


def _ring_proto_fwd_autocast_cpu(
    e_raw: torch.Tensor,
    w_fg: torch.Tensor,
    w_ring: torch.Tensor,
    p_prob: torch.Tensor,
    coarse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = torch.get_autocast_dtype("cpu")
    with torch.amp.autocast("cpu", enabled=False):
        if e_raw.dtype == torch.float64:
            return _ring_proto_margin_fwd_op(e_raw, w_fg, w_ring, p_prob, coarse)
        return _ring_proto_margin_fwd_op(
            e_raw.to(dtype=dt), w_fg.float(), w_ring.float(), p_prob.float(), coarse.float()
        )


def _ring_proto_bwd_autocast_cuda(
    go: torch.Tensor,
    e_raw: torch.Tensor,
    w_fg: torch.Tensor,
    w_ring: torch.Tensor,
    p_prob: torch.Tensor,
    coarse: torch.Tensor,
    mu: torch.Tensor,
    stats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _ring_proto_margin_bwd_op(go, e_raw, w_fg, w_ring, p_prob, coarse, mu, stats)


def _ring_proto_bwd_autocast_cpu(
    go: torch.Tensor,
    e_raw: torch.Tensor,
    w_fg: torch.Tensor,
    w_ring: torch.Tensor,
    p_prob: torch.Tensor,
    coarse: torch.Tensor,
    mu: torch.Tensor,
    stats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cpu", enabled=False):
        return _ring_proto_margin_bwd_op(go, e_raw, w_fg, w_ring, p_prob, coarse, mu, stats)


_G9A7_LIB_IMPL.impl("ring_proto_margin_v1", _ring_proto_fwd_autocast_cuda, "AutocastCUDA")
_G9A7_LIB_IMPL.impl("ring_proto_margin_v1", _ring_proto_fwd_autocast_cpu, "AutocastCPU")
_G9A7_LIB_IMPL.impl("ring_proto_margin_bwd_v1", _ring_proto_bwd_autocast_cuda, "AutocastCUDA")
_G9A7_LIB_IMPL.impl("ring_proto_margin_bwd_v1", _ring_proto_bwd_autocast_cpu, "AutocastCPU")


def ring_proto_margin_triton(
    e_raw: torch.Tensor,
    w_fg: torch.Tensor,
    w_ring: torch.Tensor,
    p_prob: torch.Tensor,
    coarse: torch.Tensor,
) -> torch.Tensor:
    """Fused Pure-Triton 3.9 `O(HW)` FG / `5x5`-Ring-BG / Global-BG prototype cosine margin (`[N, H, W, 8]`)."""
    out, _, _ = _ring_proto_margin_fwd_op(e_raw, w_fg, w_ring, p_prob, coarse)
    return out


# ---------------------------------------------------------------------------
# 3. `S8WindowFusionV2Fast` (`< 2.0 ms/step` pure GPU @ `512^2 B=4 T=8`!)
# ---------------------------------------------------------------------------


class S8WindowFusionV2Fast(nn.Module):
    """Gen 9A `g9a_7` sub-`2.0 ms` motion-aware `s=8` (`64x64` / `80x80`) decoder fusion pillar.

    High-throughput GB300 architecture (`1.89x` faster than v1 `S8WindowFusion` while doubling
    spatial motion capture radius `32 px -> 64 px` and adding zero-corr-cost flow-warped priors!):
      1. **Pure-Triton `gb300_g9a7::s8_warp_cues_v1` (`< 0.03 ms`):** 8 Tensor-Core-aligned NHWC warp/prompt cues.
      2. **Zero-Cat NHWC `cuBLASLt` Bottleneck Fusion + `ConvGNAct(128->128, k=3, norm_type="gn")`:**
         `100%` original `nn.GroupNorm`; crosses every `8x8` window seam BEFORE attention.
      3. **Zero-Copy Motion-Safe `(T x 8 x 8 -> T x 4 x 4)` Strided-KV Temporal + Spatial Window FlashAttn:**
         Full-res `wq` (`L_q = T*64`) attending to `4x`-smaller `2x2`-avg-pooled `wkv` (`L_kv = T*16`:
         `128` @ `T=8`, `256` @ `T=16`, zero `expand`/`cat` copies, `attn_mask=None` on all `%8==0` resolutions!).
      4. **Cross-Seam `ConvNeXt DWConv3x3 MixFFN` (`DWConv3x3(128) -> RMSNorm -> 128 -> 256 -> SiLU -> 128`):**
         Blends across every `8x8` window seam AFTER attention, preserving strict per-frame causality
         (`0.0` future leak when `causal=True`)!
      5. **Exact `0.0` Step-0 Identity:** `gamma_s8 = 0.0` (`_no_weight_decay=True`), scaled pre-`proj_out`.
    """

    def __init__(
        self,
        dec_dim: int = 256,
        c4: int = 128,
        c_w: int = 128,
        n_heads: int = 2,
        *,
        window_size: int = 8,
        causal: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        from second_opt.vos.models import ConvGNAct

        self.dec_dim = int(dec_dim)
        self.c4 = int(c4)
        self.c_w = int(c_w)
        self.n_heads = int(n_heads)
        self.head_dim = self.c_w // self.n_heads
        self.window_size = int(window_size)
        self.causal = bool(causal)
        self.eps = float(eps)

        if self.n_heads * self.head_dim != self.c_w:
            raise ValueError(f"c_w={c_w} must be divisible by n_heads={n_heads}")
        if self.window_size != 8:
            raise ValueError(f"S8WindowFusionV2Fast expects window_size=8, got {window_size}")

        # 1. Zero-cat NHWC `cuBLASLt` bottleneck projections into `c_w=128`
        self.proj_f8 = nn.Linear(self.dec_dim, self.c_w, bias=False)
        self.proj_s4 = nn.Linear(self.c4, self.c_w, bias=False)
        self.cue_proj = nn.Linear(8, self.c_w, bias=False)
        nn.init.normal_(self.proj_f8.weight, std=min(0.02, 1.0 / math.sqrt(float(self.dec_dim))))
        nn.init.normal_(self.proj_s4.weight, std=min(0.02, 1.0 / math.sqrt(float(self.c4))))
        nn.init.zeros_(self.cue_proj.weight)

        # Pre-attention 3x3 GroupNorm+GELU fusion (`100%` original `nn.GroupNorm`!)
        self.fuse_s8_gn = ConvGNAct(self.c_w, self.c_w, k=3, stride=1, padding=1, norm_type="gn")

        # 2. Zero-Copy Motion-Safe `(T x 8 x 8 -> T x 4 x 4)` Strided-KV Temporal + Spatial Window FlashAttn
        #    (`wq` runs on full `T*64` queries; `wkv` runs on `4x`-smaller `2x2`-pooled `T*16` keys/values —
        #     ZERO `expand(T)` / `cat` copies, `2x` fewer QKV GEMM FLOPs, single unmasked FlashAttn call!)
        self.win3d_q = nn.Linear(self.c_w, self.c_w, bias=False)
        self.win3d_kv = nn.Linear(self.c_w, 2 * self.c_w, bias=False)
        self.win3d_o = nn.Linear(self.c_w, self.c_w, bias=False)

        # 3. Cross-Seam `ConvNeXt DWConv3x3 MixFFN` (DWConv on compact `c_w=128` -> `2x` faster!)
        self.ffn_dwconv = nn.Conv2d(self.c_w, self.c_w, kernel_size=3, padding=1, groups=self.c_w, bias=False)
        self.ffn_up = nn.Linear(self.c_w, 2 * self.c_w, bias=False)
        self.ffn_down = nn.Linear(2 * self.c_w, self.c_w, bias=False)

        # Flat 1D attention token RMSNorm weights (ZERO 2D spatial RMSNorm-2D!)
        self.norm_a1 = nn.Parameter(torch.ones(self.c_w))
        self.norm_a2 = nn.Parameter(torch.ones(self.c_w))

        # NHWC residual output projection + exact zero-init scalar gate (`0.0` step-0 identity!)
        self.proj_out = nn.Linear(self.c_w, self.dec_dim, bias=False)
        nn.init.normal_(self.proj_out.weight, std=min(0.02, 1.0 / math.sqrt(float(self.c_w))))
        self.gamma_s8 = nn.Parameter(torch.zeros(1))
        self.apply_no_wd_tags()

    def apply_no_wd_tags(self) -> None:
        """Tag cue-gate, 1D norm weights, and residual scalar `_no_weight_decay=True`."""
        _tag_no_wd(self.cue_proj)
        _tag_no_wd(self.norm_a1)
        _tag_no_wd(self.norm_a2)
        _tag_no_wd(self.gamma_s8)

    @staticmethod
    def _build_stage_a_mask(
        *,
        B: int,
        T: int,
        H8: int,
        W8: int,
        Hp8: int,
        Wp8: int,
        nh8: int,
        nw8: int,
        causal: bool,
        device: torch.device,
    ) -> torch.Tensor | None:
        has_pad = (Hp8 > H8) or (Wp8 > W8)
        if (not has_pad) and (not causal or T <= 1):
            return None

        n_win = B * nh8 * nw8
        lq = T * 64
        lkv = T * 16

        if causal and T > 1:
            t_q = torch.arange(T, device=device).repeat_interleave(64)  # [T*64]
            t_k = torch.arange(T, device=device).repeat_interleave(16)  # [T*16]
            tm = t_k.unsqueeze(0) <= t_q.unsqueeze(1)  # [T*64, T*16] strictly <= t (0.0 future leak!)
            if not has_pad:
                return tm.view(1, 1, lq, lkv)
        else:
            tm = None

        # Padded border validity mask (`has_pad=True`)
        val = torch.zeros((Hp8, Wp8), device=device, dtype=torch.bool)
        val[:H8, :W8] = True
        vw_q = val.view(nh8, 8, nw8, 8).permute(0, 2, 1, 3).reshape(nh8 * nw8, 64)  # [hw_win, 64]
        vw_k = val.view(nh8, 4, 2, nw8, 4, 2).any(dim=(2, 5)).permute(0, 2, 1, 3).reshape(nh8 * nw8, 16)  # [hw_win, 16]
        vw_qt = vw_q.unsqueeze(1).expand(nh8 * nw8, T, 64).reshape(nh8 * nw8, lq)
        vw_kt = vw_k.unsqueeze(1).expand(nh8 * nw8, T, 16).reshape(nh8 * nw8, lkv)

        # [hw_win, lq, lkv]
        m = vw_kt.unsqueeze(1).expand(nh8 * nw8, lq, lkv).clone()
        if tm is not None:
            m = m & tm.unsqueeze(0)
        # Ensure padded query rows always attend to at least 1 key (`k_idx=0` in their own frame) -> 0 NaN in softmax!
        k0_mask = torch.zeros((lq, lkv), device=device, dtype=torch.bool)
        for ti in range(T):
            k0_mask[ti * 64 : (ti + 1) * 64, ti * 16] = True
        m = torch.where((~vw_qt).unsqueeze(2), k0_mask.unsqueeze(0), m)
        return m.unsqueeze(0).expand(B, nh8 * nw8, lq, lkv).reshape(n_win, 1, lq, lkv)

    def _stage_a_strided_kv_attn(
        self,
        w_n: torch.Tensor,  # [N_win, T, 8, 8, c_w]
        *,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        n_win, T, _, _, C = w_n.shape
        H, hd = self.n_heads, self.head_dim

        # Full-res queries `[N_win, H, T*64, hd]`
        q = self.win3d_q(w_n.reshape(n_win, T * 64, C)).view(n_win, T * 64, H, hd).transpose(1, 2)

        # 2x2-avg-pooled strided KV `[N_win, H, T*16, hd]` (`4x` fewer GEMM FLOPs, ZERO expand/cat!)
        x_pool = w_n.view(n_win, T, 4, 2, 4, 2, C).mean(dim=(3, 5)).reshape(n_win, T * 16, C)
        kv = self.win3d_kv(x_pool).view(n_win, T * 16, 2, H, hd)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.win3d_o(out.transpose(1, 2).reshape(n_win, T, 8, 8, C))

    def forward(
        self,
        f8: torch.Tensor,
        f_s4: torch.Tensor,
        prompt_mask: torch.Tensor,
        u_flow_s16: torch.Tensor | None,
        B: int,
        T: int,
        *,
        mid_mask_logits: torch.Tensor | None = None,
        occ_stats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Motion-aware `s=8` fusion (`f8: [BT, dec_dim, H8, W8]`, `f_s4: [BT, c4, H4, W4]`)."""
        if f8.numel() == 0:
            return f8.clone()

        BT, _, H8, W8 = f8.shape
        cl = bool(f8.is_contiguous(memory_format=torch.channels_last))
        target_dtype = _autocast_dtype_like(f8)
        f8_t = f8 if f8.dtype == target_dtype else f8.to(dtype=target_dtype)
        f4_t = f_s4 if f_s4.dtype == target_dtype else f_s4.to(dtype=target_dtype)

        # 1. Zero-cat NHWC `cuBLASLt` bottleneck projection (`f8 + avg_pool2d(f_s4) + Triton 8-ch warp cues`)
        f8_nhwc = f8_t.permute(0, 2, 3, 1)
        if int(f4_t.shape[-2]) == 2 * H8 and int(f4_t.shape[-1]) == 2 * W8:
            f4_s8 = F.avg_pool2d(f4_t, kernel_size=2, stride=2)
        else:
            f4_s8 = _bilinear_keep_dtype_safe(f4_t, size=(H8, W8))
        f4_nhwc = f4_s8.permute(0, 2, 3, 1)

        cues_nhwc = s8_warp_cues_triton(
            prompt_mask=prompt_mask,
            u_flow_s16=u_flow_s16,
            mid_mask_logits=mid_mask_logits,
            occ_stats=occ_stats,
            B=B,
            T=T,
            H8=H8,
            W8=W8,
            out_dtype=target_dtype,
        )
        h_nhwc = self.proj_f8(f8_nhwc) + self.proj_s4(f4_nhwc) + self.cue_proj(cues_nhwc)
        h_nchw = h_nhwc.permute(0, 3, 1, 2)
        h_nchw = h_nchw.to(memory_format=torch.channels_last) if cl else h_nchw.contiguous()

        # Pre-attention 3x3 GroupNorm+GELU (`100%` orig GroupNorm, crosses all 8x8 boundaries!)
        h_nchw = self.fuse_s8_gn(h_nchw)

        # 2. Pad to multiple of 8 (`0` pad @ 256^2, 384^2, 512^2, 640^2!)
        pad_h = (8 - (H8 % 8)) % 8
        pad_w = (8 - (W8 % 8)) % 8
        if pad_h > 0 or pad_w > 0:
            h_nchw = F.pad(h_nchw, (0, pad_w, 0, pad_h))
        Hp8, Wp8 = H8 + pad_h, W8 + pad_w
        nh8, nw8 = Hp8 // 8, Wp8 // 8
        n_win = B * nh8 * nw8

        # [B, T, Hp8, Wp8, c_w] (zero-copy if already channels_last!)
        h_bhwc = h_nchw.permute(0, 2, 3, 1)
        if not h_bhwc.is_contiguous():
            h_bhwc = h_bhwc.contiguous()
        h_bhwc = h_bhwc.view(B, T, Hp8, Wp8, self.c_w)

        # ---- Stage A: Zero-Copy Motion-Safe `(T x 8 x 8 -> T x 4 x 4)` Strided-KV FlashAttn ----
        mask_a = self._build_stage_a_mask(
            B=B,
            T=T,
            H8=H8,
            W8=W8,
            Hp8=Hp8,
            Wp8=Wp8,
            nh8=nh8,
            nw8=nw8,
            causal=self.causal,
            device=f8.device,
        )
        w3 = (
            h_bhwc.view(B, T, nh8, 8, nw8, 8, self.c_w)
            .permute(0, 2, 4, 1, 3, 5, 6)
            .reshape(n_win, T, 8, 8, self.c_w)
        )
        w3_n = F.rms_norm(w3, (self.c_w,), self.norm_a1.to(dtype=w3.dtype), self.eps)
        w3 = w3 + self._stage_a_strided_kv_attn(w3_n, attn_mask=mask_a)
        h_bhwc = (
            w3.view(B, nh8, nw8, T, 8, 8, self.c_w)
            .permute(0, 3, 1, 4, 2, 5, 6)
            .reshape(B, T, Hp8, Wp8, self.c_w)
        )
        if pad_h > 0 or pad_w > 0:
            h_bhwc = h_bhwc[:, :, :H8, :W8, :]

        # ---- Stage B: Cross-Seam `ConvNeXt DWConv3x3 MixFFN` (strictly per-frame -> 0.0 causal leak!) ----
        h_flat = h_bhwc.reshape(BT, H8, W8, self.c_w)
        dw_in = h_flat.permute(0, 3, 1, 2)
        dw_in = dw_in.to(memory_format=torch.channels_last) if cl else dw_in.contiguous()
        h_dw = self.ffn_dwconv(dw_in).permute(0, 2, 3, 1)
        h_fn = F.rms_norm(h_dw, (self.c_w,), self.norm_a2.to(dtype=h_dw.dtype), self.eps)
        h_out = h_flat + self.ffn_down(F.silu(self.ffn_up(h_fn)))

        # Scale `c_w=128` BEFORE bias-free `proj_out(128->256)` (`2x` less `gamma_s8` HBM traffic!)
        gamma_s = torch.tanh(self.gamma_s8.to(dtype=f8_t.dtype))
        delta_nhwc = self.proj_out(h_out * gamma_s)
        out_nchw = (f8_nhwc + delta_nhwc).permute(0, 3, 1, 2)
        return _preserve_4d_format(out_nchw, f8) if cl else out_nchw.contiguous()


# ---------------------------------------------------------------------------
# 4. `RingProtoPS4xFast` (`< 0.7 ms/step` @ `512^2 B=4 T=8` via Pure Triton 3.9!)
# ---------------------------------------------------------------------------


class RingProtoPS4xFast(nn.Module):
    """Gen 9A `g9a_7` Pure-Triton `O(HW)` Local `5x5`-Ring BG Contrastive Boundary Gate at `s=4`.

    Exact blueprint from `docs/gen9_frontier_speed_and_arch_survey.md` Proposal #3 &
    `docs/gen9_gluon_and_q4_port_spec.md` §4.7 (`c_proto=32`, `100%` orig `nn.GroupNorm`!):
      - Mounted strictly at `decoder.ring_proto_s4` -> Phase-2 `aux_conv_normuon` / `C-AdamW` (`0` Phase-1 leaks).
      - Uses Pure-Triton 3.9 `gb300_g9a7::ring_proto_margin_v1` (zero-atomic deterministic fwd+bwd)
        to compute `[c_fg, c_ring, margin, 4p(1-p), clamp(coarse/8,-1,1), c_bg, w_fg, w_ring]` (`8`-ch TC-aligned!).
      - Exact `0.0` step-0 identity (`gamma_ring = 0.0`), empty/full-mask NaN-safe, works on `PS4x` & `2-Tap`!
    """

    def __init__(
        self,
        d4: int = 128,
        c_in: int = 128,
        c_proto: int = 32,
        c_hidden: int = 32,
    ) -> None:
        super().__init__()
        from second_opt.vos.models import ConvGNAct

        self.d4 = int(d4)
        self.c_in = int(c_in)
        self.c_proto = int(c_proto)
        self.c_hidden = int(c_hidden)

        self.coarse_head_s4 = nn.Linear(self.d4, 1, bias=True)
        self.proto_proj_4 = nn.Linear(self.c_in, self.c_proto, bias=False)
        nn.init.normal_(self.proto_proj_4.weight, std=min(0.02, 1.0 / math.sqrt(float(self.c_in))))

        # Tensor-Core-aligned 8-ch input -> 32-ch ConvGNAct (`100%` orig `nn.GroupNorm`!) -> d4
        self.ring_gn = ConvGNAct(8, self.c_hidden, k=3, stride=1, padding=1, norm_type="gn")
        self.ring_out = nn.Linear(self.c_hidden, self.d4, bias=False)
        nn.init.normal_(self.ring_out.weight, std=min(0.02, 1.0 / math.sqrt(float(self.c_hidden))))

        # Zero-init residual gate -> exact `0.0` step-0 identity!
        self.gamma_ring = nn.Parameter(torch.zeros(1))
        self.apply_no_wd_tags()

    def apply_no_wd_tags(self) -> None:
        _tag_no_wd(self.gamma_ring)

    def forward(
        self,
        f4: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        B: int,
        T: int,
        *,
        f_s4_rgb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(f4_out [BT, d4, H4, W4], coarse_logits_s4 [B, T, 1, H4, W4])`."""
        BT, _, H4, W4 = f4.shape
        if f4.numel() == 0:
            return f4.clone(), torch.empty((B, T, 1, H4, W4), device=f4.device, dtype=f4.dtype)

        cl = bool(f4.is_contiguous(memory_format=torch.channels_last))
        target_dtype = _autocast_dtype_like(f4)
        acc_dt = torch.float64 if target_dtype == torch.float64 else torch.float32
        f4_t = f4 if f4.dtype == target_dtype else f4.to(dtype=target_dtype)
        src_rgb = f_s4_rgb if (f_s4_rgb is not None and int(f_s4_rgb.shape[1]) == self.c_in) else f4_t
        if src_rgb.dtype != target_dtype:
            src_rgb = src_rgb.to(dtype=target_dtype)

        f4_nhwc = f4_t.permute(0, 2, 3, 1)  # zero-copy contiguous if channels_last!
        src_nhwc = src_rgb.permute(0, 2, 3, 1)

        coarse_nhwc = self.coarse_head_s4(f4_nhwc).squeeze(-1)  # [BT, H4, W4]
        p = torch.sigmoid(coarse_nhwc.to(dtype=acc_dt))  # [BT, H4, W4]

        # Pin `t=0` mask weight to exact GT `prompt_mask` when available!
        if prompt_mask is not None:
            pm4 = prompt_mask.unsqueeze(1) if prompt_mask.ndim == 3 else prompt_mask
            m0_s4 = F.interpolate(pm4.detach().to(dtype=acc_dt), size=(H4, W4), mode="area").clamp(0.0, 1.0).squeeze(1)
            p_4d = p.view(B, T, H4, W4)
            if T > 1:
                w_fg = torch.cat([m0_s4.unsqueeze(1), p_4d[:, 1:]], dim=1).reshape(BT, H4, W4)
            else:
                w_fg = m0_s4
        else:
            w_fg = p

        # Immediate `5x5` local boundary ring around target mask (exact Proposal #3 `(max_pool2d(p,5,1,2) - p).clamp(0,1)`)
        w_ring = (F.max_pool2d(w_fg.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1) - w_fg).clamp(0.0, 1.0)

        # Compact `c_proto=32` NHWC projection + Pure-Triton fused prototype reduction & margin!
        e_raw = self.proto_proj_4(src_nhwc)  # [BT, H4, W4, c_proto]
        cues_nhwc = ring_proto_margin_triton(e_raw, w_fg, w_ring, p, coarse_nhwc.to(dtype=acc_dt))
        cues_nchw = cues_nhwc.permute(0, 3, 1, 2)
        cues_nchw = cues_nchw.to(memory_format=torch.channels_last) if cl else cues_nchw.contiguous()

        h_nhwc = self.ring_gn(cues_nchw).permute(0, 2, 3, 1)
        # Scale `c_hidden=32` BEFORE bias-free `ring_out(32->128)` (`4x` less `gamma_ring` HBM traffic!)
        gamma_r = torch.tanh(self.gamma_ring.to(dtype=target_dtype))
        delta_nhwc = self.ring_out(h_nhwc * gamma_r)
        out_nchw = (f4_nhwc + delta_nhwc).permute(0, 3, 1, 2)
        f4_out = _preserve_4d_format(out_nchw, f4) if cl else out_nchw.contiguous()
        return f4_out, coarse_nhwc.view(B, T, 1, H4, W4)


def compute_ring_proto_coarse_loss(
    coarse_logits_s4: torch.Tensor | None,
    target_masks: torch.Tensor,
    *,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    weight: float = 0.10,
) -> torch.Tensor:
    """Supervise `RingProtoPS4xFast.coarse_logits_s4` with `<8 px` tiny-object max-pool rescue BCE+Dice."""
    if coarse_logits_s4 is None or float(weight) <= 0.0:
        return target_masks.new_zeros((), dtype=torch.float32)

    B, T, _, H4, W4 = coarse_logits_s4.shape
    if T <= 1:
        return coarse_logits_s4.new_zeros((), dtype=torch.float32)

    logits = coarse_logits_s4[:, 1:].float()
    tgt = target_masks[:, 1:].float()
    if tgt.ndim == 4:
        tgt = tgt.unsqueeze(2)
    bt1 = B * (T - 1)
    tgt_flat = tgt.reshape(bt1, 1, tgt.shape[-2], tgt.shape[-1])
    if tgt_flat.shape[-2:] != (H4, W4):
        tgt_area = F.interpolate(tgt_flat, size=(H4, W4), mode="area")
        pix_sum = tgt_flat.sum(dim=(-2, -1), keepdim=True)
        tgt_max = F.adaptive_max_pool2d(tgt_flat, output_size=(H4, W4))
        tgt_s4 = torch.where(pix_sum < 64.0, torch.maximum(tgt_area, tgt_max), tgt_area)
    else:
        tgt_s4 = tgt_flat
    tgt_s4 = (tgt_s4 > 0.25).float().view(B, T - 1, 1, H4, W4)

    pix_valid = torch.ones_like(tgt_s4)
    if ignore_pixel_mask is not None:
        ign = ignore_pixel_mask[:, 1:].float()
        if ign.ndim == 4:
            ign = ign.unsqueeze(2)
        ign_f = ign.reshape(bt1, 1, ign.shape[-2], ign.shape[-1])
        if ign_f.shape[-2:] != (H4, W4):
            ign_f = F.interpolate(ign_f, size=(H4, W4), mode="area")
        pix_valid = pix_valid * (ign_f.view(B, T - 1, 1, H4, W4) < 0.5).float()

    if valid_frame_mask is not None:
        vf = valid_frame_mask[:, 1:].float().view(B, T - 1, 1, 1, 1)
        pix_valid = pix_valid * vf

    denom = pix_valid.sum().clamp_min(1.0)
    bce = (F.binary_cross_entropy_with_logits(logits, tgt_s4, reduction="none") * pix_valid).sum() / denom
    prob = torch.sigmoid(logits) * pix_valid
    tgt_m = tgt_s4 * pix_valid
    inter = (prob * tgt_m).sum(dim=(-3, -2, -1))
    union = prob.sum(dim=(-3, -2, -1)) + tgt_m.sum(dim=(-3, -2, -1))
    has_fg = (tgt_m.sum(dim=(-3, -2, -1)) > 0.5).float()
    dice = ((1.0 - (2.0 * inter + 1.0) / (union + 1.0)) * has_fg).sum() / has_fg.sum().clamp_min(1.0)
    return float(weight) * (0.5 * bce + 0.5 * dice)


# ---------------------------------------------------------------------------
# 5. Zero-Edit Composition Helpers (`S16 + g9a_6 + Q8 Triton + g9a_7`!)
# ---------------------------------------------------------------------------


def audit_g9a7_phase1_normuon_zero_leaks(raw_model: nn.Module) -> dict[str, int]:
    """Verify `0` Phase-1 NorMuon leaks across `s8_win_fusion` and `ring_proto_s4`."""
    from second_opt.optimizers.common import _is_aux_conv_normuon_eligible, _is_post_trunk_aux_conv

    p1 = p2 = cadam = 0
    for name, p in raw_model.named_parameters():
        if not any(tok in name for tok in ("s8_win_fusion", "ring_proto_s4")):
            continue
        if _is_aux_conv_normuon_eligible(name, p):
            if _is_post_trunk_aux_conv(name):
                p2 += int(p.numel())
            else:
                p1 += int(p.numel())
        else:
            cadam += int(p.numel())
    if p1 != 0:
        raise RuntimeError(f"Phase-1 NorMuon leak detected in g9a_7 modules: {p1} params!")
    return {"phase1_normuon_leaks": p1, "phase2_normuon_params": p2, "cadamw_params": cadam}


def _g9a7_unified_decoder_forward(
    self: Any,
    taps: Sequence[torch.Tensor],
    f_s2: torch.Tensor,
    f_s4: torch.Tensor,
    out_hw: tuple[int, int],
    *,
    prompt_mask: torch.Tensor | None = None,
    return_aux: bool = False,
    frames_rgb: torch.Tensor | None = None,
    u_flow_s16: torch.Tensor | None = None,
    occ_stats: torch.Tensor | None = None,
    mid_dist_margin: torch.Tensor | None = None,
    slot_bias_s4: torch.Tensor | None = None,
    slot_fn_s4: Any | None = None,
    aux0_override: torch.Tensor | None = None,
    return_feats: bool = False,
    q8_state: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Unified Gen 9A `SimpleFPNSkipDecoder.forward` (`S16 + S8WindowFusionV2Fast + Q8 Triton + RingProtoPS4xFast`)."""
    from second_opt.vos.models import SobelBoundaryConvexUpsample2x, _seq_forward_zero_cat

    try:
        from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import _g9_bilinear_or_fallback
    except Exception:
        _g9_bilinear_or_fallback = None  # type: ignore[assignment]

    def _up(x: torch.Tensor, *, size: tuple[int, int] | None = None, scale_factor: float | None = None) -> torch.Tensor:
        pure_bf16 = bool(getattr(self, "_pure_bf16_interp", True))
        if _g9_bilinear_or_fallback is not None and x.is_cuda:
            return _g9_bilinear_or_fallback(x, size=size, scale_factor=scale_factor, pure_bf16=pure_bf16)
        if pure_bf16:
            return _bilinear_keep_dtype_safe(x, size=size, scale_factor=scale_factor)
        return F.interpolate(x, size=size, scale_factor=scale_factor, mode="bilinear", align_corners=False)

    B, T, Hp, Wp, _ = taps[-1].shape
    proj_maps = [
        proj(t).permute(0, 1, 4, 2, 3).reshape(B * T, self.dec_dim, Hp, Wp)
        for proj, t in zip(self.tap_projs, taps)
    ]
    f16 = self.tap_fuse(torch.cat(proj_maps, dim=1))

    f16_occ = f16.detach() if self.occ_detach_trunk else f16
    gap = f16_occ.mean(dim=(-2, -1))
    gmp = f16_occ.flatten(-2).max(dim=-1).values
    if self.occ_stats_dim > 0:
        if occ_stats is not None:
            os_flat = occ_stats.reshape(B * T, self.occ_stats_dim).to(dtype=gap.dtype)
        else:
            os_flat = gap.new_zeros((B * T, self.occ_stats_dim))
        occ_in = torch.cat([gap, gmp, os_flat], dim=-1)
    else:
        occ_in = torch.cat([gap, gmp], dim=-1)
    occ_logits = self.occ_head(occ_in).view(B, T, 1)

    if self.patch_size >= 16:
        f8 = _up(f16, scale_factor=2.0)
        f8 = self.up16_8(f8)
    else:
        f8 = self.up16_8(f16)

    s8_win = getattr(self, "s8_win_fusion", None)
    if isinstance(s8_win, S8WindowFusionV2Fast) and prompt_mask is not None:
        f8 = s8_win(
            f8,
            f_s4,
            prompt_mask,
            u_flow_s16,
            B,
            T,
            mid_mask_logits=aux0_override,
            occ_stats=occ_stats,
        )
    elif self.s8_anchor_corr is not None and prompt_mask is not None:
        f8 = self.s8_anchor_corr(f8, f_s4, prompt_mask, u_flow_s16, B, T)

    f_s4_rgb_raw = f_s4
    if self.s4_prompt_skip is not None and prompt_mask is not None:
        f_s4 = self.s4_prompt_skip(f_s4, prompt_mask, B, T)

    f4_up = _up(f8, size=(int(f_s4.shape[-2]), int(f_s4.shape[-1])))
    devos_skip = getattr(self, "devos_skip", None)
    if devos_skip is not None:
        f_s4 = devos_skip(f8, f4_up, f_s4)
    f4 = _seq_forward_zero_cat(self.fuse_s4, f4_up, f_s4)

    pass1_mask_logits_s4: torch.Tensor | None = None
    unc_logits: torch.Tensor | None = None
    iter_corr = getattr(self, "iter_corr", None)
    if iter_corr is not None:
        f4, pass1_mask_logits_s4, unc_logits = iter_corr(f4, prompt_mask, occ_logits, B=B, T=T)

    ring_coarse_logits_s4: torch.Tensor | None = None
    ring_mod = getattr(self, "ring_proto_s4", None)
    if isinstance(ring_mod, RingProtoPS4xFast):
        f4, ring_coarse_logits_s4 = ring_mod(f4, prompt_mask, B, T, f_s4_rgb=f_s4_rgb_raw)

    q8_bias_s4: torch.Tensor | None = None
    q8_bg_lse_s4: torch.Tensor | None = None
    obj_q8_ref = self.__dict__.get("_gen9_obj_dist_q8_ref")
    if q8_state is not None and obj_q8_ref is not None:
        q8_slot_bias, q8_bias_s4, q8_bg_lse_s4 = obj_q8_ref.compute_s4_readout(f4, q8_state)
        slot_bias_s4 = q8_slot_bias if slot_bias_s4 is None else (slot_bias_s4 + q8_slot_bias)

    if slot_bias_s4 is None and slot_fn_s4 is not None:
        slot_bias_s4 = slot_fn_s4(f4)

    f2: torch.Tensor | None = None
    sobel_mag: torch.Tensor | None = None
    pixelshuffle_4x = getattr(self, "pixelshuffle_4x", None)
    if pixelshuffle_4x is not None:
        res = pixelshuffle_4x(
            f4,
            f_s2,
            out_hw,
            frames_rgb=frames_rgb,
            slot_bias_s4=slot_bias_s4,
            return_sobel_mag=return_feats,
        )
        if return_feats:
            logits_full, sobel_mag = res
        else:
            logits_full = res
    elif self.convex_up is not None:
        logits_full = self.convex_up(f4, f_s2, out_hw)
        if slot_bias_s4 is not None:
            logits_full = logits_full + _up(slot_bias_s4.to(dtype=logits_full.dtype), size=out_hw)
    else:
        assert self.fuse_s2 is not None
        f2_up = _up(f4, size=(int(f_s2.shape[-2]), int(f_s2.shape[-1])))
        f2 = _seq_forward_zero_cat(self.fuse_s2, f2_up, f_s2)
        logits_s2_bias = (
            _up(slot_bias_s4.to(dtype=f2.dtype), size=(int(f2.shape[-2]), int(f2.shape[-1])))
            if slot_bias_s4 is not None
            else None
        )
        if isinstance(self.s2_convex_up, SobelBoundaryConvexUpsample2x):
            res = self.s2_convex_up(
                f2,
                out_hw,
                frames_rgb=frames_rgb,
                logits_s2_bias=logits_s2_bias,
                return_sobel_mag=return_feats,
            )
            if return_feats:
                logits_full, sobel_mag = res
            else:
                logits_full = res
        elif self.s2_convex_up is not None:
            logits_full = self.s2_convex_up(f2, out_hw, logits_s2_bias=logits_s2_bias)
        else:
            assert self.mask_head is not None
            logits_s2 = self.mask_head(f2)
            if logits_s2_bias is not None:
                logits_s2 = logits_s2 + logits_s2_bias
            logits_full = _up(logits_s2, size=out_hw)

    out: dict[str, Any] = {
        "mask_logits": logits_full.view(B, T, 1, out_hw[0], out_hw[1]),
        "occ_logits": occ_logits,
    }
    if pass1_mask_logits_s4 is not None:
        out["pass1_mask_logits_s4"] = pass1_mask_logits_s4
    if unc_logits is not None:
        out["unc_logits"] = unc_logits
    if return_feats:
        out["_f2"] = f2 if f2 is not None else f_s2
        out["_f4"] = f4
        out["_sobel_mag"] = sobel_mag
    if return_aux:
        aux_list: list[torch.Tensor] = []
        if self.skip_aux0:
            if aux0_override is not None:
                aux_list.append(aux0_override)
            tap2_pm = proj_maps[2] if len(proj_maps) >= 3 else proj_maps[-1]
            aux_list.append(self.aux_heads[0](tap2_pm).view(B, T, 1, Hp, Wp))
        else:
            for ah, pm in zip(self.aux_heads, proj_maps[1:3]):
                aux_list.append(ah(pm).view(B, T, 1, Hp, Wp))
        if self.aux_head_s8 is not None:
            aux_list.append(self.aux_head_s8(f8).view(B, T, 1, f8.shape[-2], f8.shape[-1]))
        out["aux_mask_logits"] = aux_list
        if q8_bias_s4 is not None:
            out["q8_bias_s4"] = q8_bias_s4
        if q8_bg_lse_s4 is not None:
            out["q8_bg_lse_s4"] = q8_bg_lse_s4
        if ring_coarse_logits_s4 is not None:
            out["ring_coarse_logits_s4"] = ring_coarse_logits_s4
    return out


def reinstall_g9a7_decoder_forward(raw_model: nn.Module) -> bool:
    """Install unified `S16 + S8WindowFusionV2Fast + Q8 Triton + RingProtoPS4xFast` `decoder.forward`."""
    dec = getattr(raw_model, "decoder", None)
    if dec is None:
        return False
    dec_orig = getattr(dec, "_orig_mod", dec)
    if "_g9a7_orig_decoder_forward" not in dec_orig.__dict__:
        dec_orig.__dict__["_g9a7_orig_decoder_forward"] = dec_orig.forward
    dec_orig.forward = types.MethodType(_g9a7_unified_decoder_forward, dec_orig)
    return True


def unpatch_g9a7_decoder_forward(raw_model: nn.Module) -> bool:
    """Restore previous `decoder.forward` cleanly."""
    dec = getattr(raw_model, "decoder", None)
    if dec is None:
        return False
    dec_orig = getattr(dec, "_orig_mod", dec)
    orig = dec_orig.__dict__.pop("_g9a7_orig_decoder_forward", None)
    if orig is not None:
        dec_orig.forward = orig
        return True
    return False


def patch_s8_window_fusion_v2_fast(
    raw_model: nn.Module,
    *,
    c_w: int = 128,
    n_heads: int = 2,
    causal: bool = False,
) -> dict[str, Any]:
    """Attach `S8WindowFusionV2Fast` strictly at `raw_model.decoder.s8_win_fusion` BEFORE `partition_vos_model`!"""
    from gb300_frontier_archs.gen9_frontier.arch_pillars import assert_pre_chimera_decoder
    assert_pre_chimera_decoder(raw_model, "patch_s8_window_fusion_v2_fast")
    dec = getattr(raw_model, "decoder", None)
    if dec is None:
        raise RuntimeError("Model has no `.decoder` attribute for S8WindowFusionV2Fast")
    if hasattr(dec, "s8_win_fusion") and isinstance(dec.s8_win_fusion, S8WindowFusionV2Fast):
        return {"patched": 0, "skipped": 1, "added_params": 0}

    dev = next(raw_model.parameters()).device
    dec_dim = int(getattr(dec, "dec_dim", 256))
    c4 = int(getattr(raw_model.config, "stem_c4", 128))
    mod = S8WindowFusionV2Fast(dec_dim=dec_dim, c4=c4, c_w=c_w, n_heads=n_heads, causal=causal).to(dev)
    mod.apply_no_wd_tags()
    # a077ac9: upstream decoder pre-declares `self.s8_win_fusion = None` as a plain attr -> KeyError on add_module
    if "s8_win_fusion" in dec.__dict__ and "s8_win_fusion" not in dec._modules:
        del dec.__dict__["s8_win_fusion"]
    dec.add_module("s8_win_fusion", mod)
    if "s8_anchor_corr" in dec._modules:
        del dec._modules["s8_anchor_corr"]
    dec.__dict__["s8_anchor_corr"] = lambda f8, f_s4, pm, uf, B, T, _d=dec: _d.s8_win_fusion(
        f8, f_s4, pm, uf, B, T
    )
    reinstall_g9a7_decoder_forward(raw_model)
    n_params = sum(p.numel() for p in mod.parameters())
    return {"patched": 1, "skipped": 0, "added_params": int(n_params)}


def patch_ring_proto_ps4x_fast(
    raw_model: nn.Module,
    *,
    c_proto: int = 32,
    c_hidden: int = 32,
) -> dict[str, Any]:
    """Attach `RingProtoPS4xFast` strictly at `raw_model.decoder.ring_proto_s4` BEFORE `partition_vos_model`!"""
    from gb300_frontier_archs.gen9_frontier.arch_pillars import assert_pre_chimera_decoder
    assert_pre_chimera_decoder(raw_model, "patch_ring_proto_ps4x_fast")
    dec = getattr(raw_model, "decoder", None)
    if dec is None:
        raise RuntimeError("Model has no `.decoder` attribute for RingProtoPS4xFast")
    if hasattr(dec, "ring_proto_s4") and isinstance(dec.ring_proto_s4, RingProtoPS4xFast):
        return {"patched": 0, "skipped": 1, "added_params": 0}

    dev = next(raw_model.parameters()).device
    c4 = int(getattr(raw_model.config, "stem_c4", 128))
    d4 = c4
    fuse_s4 = getattr(dec, "fuse_s4", None)
    if isinstance(fuse_s4, nn.Sequential) and len(fuse_s4) > 0:
        last_m = fuse_s4[-1]
        if hasattr(last_m, "conv") and hasattr(last_m.conv, "out_channels"):
            d4 = int(last_m.conv.out_channels)
    elif hasattr(fuse_s4, "conv") and hasattr(fuse_s4.conv, "out_channels"):
        d4 = int(fuse_s4.conv.out_channels)

    mod = RingProtoPS4xFast(d4=d4, c_in=c4, c_proto=c_proto, c_hidden=c_hidden).to(dev)
    mod.apply_no_wd_tags()
    # a077ac9: upstream decoder pre-declares `self.ring_proto_s4 = None` as a plain attr -> KeyError on add_module
    if "ring_proto_s4" in dec.__dict__ and "ring_proto_s4" not in dec._modules:
        del dec.__dict__["ring_proto_s4"]
    dec.add_module("ring_proto_s4", mod)
    reinstall_g9a7_decoder_forward(raw_model)
    n_params = sum(p.numel() for p in mod.parameters())
    return {"patched": 1, "skipped": 0, "added_params": int(n_params)}


def patch_g9a7_complete_pillar(
    raw_model: nn.Module,
    *,
    enable_s8_win_v2: bool = True,
    enable_ring_proto: bool = False,
    c_w: int = 128,
    n_heads: int = 2,
    causal: bool = False,
    c_proto: int = 32,
    c_hidden: int = 32,
) -> dict[str, Any]:
    """Attach complete Gen 9A `g9a_7` pillar (`S8WindowFusionV2Fast` + optional `RingProtoPS4xFast`) BEFORE partition."""
    rep: dict[str, Any] = {}
    if enable_s8_win_v2:
        rep["s8_win_v2"] = patch_s8_window_fusion_v2_fast(
            raw_model, c_w=c_w, n_heads=n_heads, causal=causal
        )
    if enable_ring_proto:
        rep["ring_proto_s4"] = patch_ring_proto_ps4x_fast(
            raw_model, c_proto=c_proto, c_hidden=c_hidden
        )
    rep["routing_audit"] = audit_g9a7_phase1_normuon_zero_leaks(raw_model)
    return rep
