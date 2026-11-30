"""Track 1 Wave 13 (`S19`): Pure-Lossless `2-Tap` Champion (`ad1f0a1`) & Stem/Decoder Hotspot Smasher.

Silicon-driven pure-lossless kernel suite engineered on NVIDIA GB300 (`sm_103`, PyTorch `2.15+cu132`,
Triton `3.9.0`) targeting the measured live `S18` (`2a665dc`) hotspots across `Arm 11d` (`2-Tap + PtrBank`),
`2-Tap + DeVOS + IC2`, and `PS4x + PtrBank` — keeping **`100%` original `nn.GroupNorm`** (`0` `RMSNorm2D`),
`0` added/removed parameters, exact `nn.Parameter` IDs & `channels_last` DDP grad strides, `0` CUDAGraphs,
`0` register spills across `100%` of compiled kernels, `SMEM <= 81 KiB << 99 KiB`, `0.0` bitwise determinism
(zero atomics), FP64-preserving public `AutocastCUDA`, stride-exact non-aliasing `register_fake`, and
`torch.compile(fullgraph=True)` cleanliness:

1. **Pillar 1 (`S19-P1` — `PromptPatchEmbed` Patchify-GEMM + Fused Frame-Emb Add):**
   - Eliminates Ampere `sm_80` `cutlass__5x_cudnn` fallback on `rgb_proj` (`Conv2d(3, 2048, k=16, s=16)`)
     and `prompt_proj` (`Conv2d(1, 2048, k=16, s=16)`) plus `permute().contiguous()` & `torch.cat([t0, t_rest])`
     copies via 1-pass coalesced Triton patchify (`0` spills, `0 B` SMEM) + Blackwell BF16 cuBLAS `F.linear`
     (`6.18x` faster standalone, preserving exact `channels_last`/contiguous weight grad strides!).
2. **Pillar 2 (`S19-P2` — Zero-`c1_k1` & Zero-`sm_80` `2-Tap` Decoder Boundary Convs):**
   - `P2a` (`gb300_s19::conv1x1_c1_{fwd,bwd}`): Eliminates slow cuDNN `conv2d_c1_k1_nhwc_specialized` +
     `wgrad2d_c1_k1_nhwc` on `SobelBoundaryConvexUpsample2x.mask_head_s2` (`64->1 @ 320^2`), `mask_head_s4`,
     and `aux_heads` (`0` spills, `<= 1 KiB` SMEM, `0` atomics!).
   - `P2b` (`gb300_s19::conv3x3_smallcin_nogradx_{fwd,wgrad}`): Eliminates `sm80_xmma_fprop_implicit_gemm`
     fallback on `SobelBoundaryConvexUpsample2x.weight_net`'s `no_grad` `edges_s2` (`16->64, k=3 @ 320^2`)
     branch (`4.21x` faster standalone, `0` spills, `<= 10.2 KiB` SMEM, `0` atomics!).
3. **Pillar 3 (`S19-P3` — Opt-In Blackwell `ConvNeXtBlock2D` `dwconv3x3` `H4` + Split-N `pw_mlp_resid` `C=64 & C=128`):**
   - `P3a` (`gb300_s19::dwconv3x3_nhwc_{fwd,bwd}`): 1-read `H4` horizontal-shift Triton NHWC `3x3` depthwise
     conv + 3D-grid zero-atomic wgrad (`0` spills, `0 B` SMEM; disabled by default after live 400M compiled
     ablation showed cuDNN `sm_100` beating Triton `dwconv3x3` by `1.68 ms`).
   - `P3b` (`gb300_s19::convnext_pw_mlp_resid_{fwd,bwd}`): High-occupancy non-persistent fwd/dh + 2D Split-N
     zero-atomic wgrad (`C=64` & `C=128`, `0` spills, `<= 81 KiB` SMEM; opt-in `enable_convnext_fast=True,
     enable_pw_mlp_c128=True` saves `-1.56 GiB` VRAM at `640^2` while default leaves `S16` `C=64` active).
4. **Pillar 4 (`S19-P4` — Fast-Erf `constexpr-C` Vectorized NHWC `GroupNorm (+ GELU)` + 2-FMA `bwd_pass2`):**
   - Replaces slow `libdevice.__nv_erff` (`tl.math.erf`) with exact A&S 7.1.26 minimax `exp2` erf
     (`max_err < 1.5e-7`), high-occupancy `BLOCK_HW=32/16, SPLIT_HW<=64` Blackwell schedule, DC-safe
     pre-folded 2-FMA `bwd_pass2`, and optional zero-cat fused `add2` (`enable_add2_gn_fusion=False` by
     default to keep `0` extra peak VRAM, `100%` orig `nn.GroupNorm`, `0` spills, `<= 16 KiB` SMEM!).
"""

from __future__ import annotations

import math
import types
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    libdevice = None  # type: ignore[assignment]
    _HAS_TRITON = False


# =============================================================================
# 0. Public AutocastCUDA Library, Fast C-Launcher, Guards, & Metadata Helpers
# =============================================================================

_S19_AUTOCAST_LIB = torch.library.Library("gb300_s19", "IMPL")

_COMPILED_KERNELS: dict[str, Any] = {}
_TRITON_CK_CACHE: dict[Any, tuple[Any, Any, Any]] = {}
_ENABLE_FAST_TRITON_LAUNCH: bool = True
_S17_MOD: Any = None
_TRITON_RT_KNOBS: Any = (
    getattr(getattr(triton, "knobs", None), "runtime", None) if _HAS_TRITON else None
)
_TORCH_TENSOR_CLS = torch.Tensor

_GELU_NONE: int = 0
_GELU_EXACT: int = 1
_GELU_TANH: int = 2

_DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
    torch.float64: 3,
}
_CODE_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}

_SUPPORTED_FAST_GN_C: tuple[int, ...] = (32, 64, 128, 256)
_SUPPORTED_DW3X3_C: tuple[int, ...] = (32, 64, 128, 256)
_SUPPORTED_C1_K1_C: tuple[int, ...] = (32, 64, 128, 256)
_SUPPORTED_PW_MLP_C: tuple[int, ...] = (64, 128)


def _get_s17() -> Any:
    global _S17_MOD
    if _S17_MOD is None:
        from gb300_speedup_lab.loss_corr import s17_stem_gdn2_640_fast as _m
        _S17_MOD = _m
    return _S17_MOD


def _has_triton_hooks() -> bool:
    rt = _TRITON_RT_KNOBS
    if rt is None:
        return True
    if rt.debug or getattr(rt, "interpret", False):
        return True
    eh = rt.launch_enter_hook
    if eh is not None and bool(getattr(eh, "calls", True)):
        return True
    xh = rt.launch_exit_hook
    if xh is not None and bool(getattr(xh, "calls", True)):
        return True
    return False


def _triton_spec_bits(rt_args: tuple[Any, ...]) -> int:
    """Exact zero-alloc Triton 3.9 specialization signature (`divisible_by_16`, `equal_to_1`, pointer align)."""
    bits = 0
    t_cls = _TORCH_TENSOR_CLS
    for i, a in enumerate(rt_args):
        ta = type(a)
        if ta is t_cls or isinstance(a, t_cls):
            if (a.data_ptr() & 15) != 0:
                return -1
        elif ta is int:
            code = 2 if a == 1 else (1 if (a & 15) == 0 else 0)
            bits |= code << (2 * i)
    return bits


def _try_fast_run(
    base_key: tuple[Any, ...],
    gx: int,
    gy: int,
    gz: int,
    stream_h: int,
    rt_args: tuple[Any, ...],
) -> bool:
    """Zero-dict-alloc hot-path C-level `CompiledKernel.run` dispatch; returns True on hit."""
    if not _ENABLE_FAST_TRITON_LAUNCH or _has_triton_hooks() or torch.compiler.is_compiling():
        return False
    sb = _triton_spec_bits(rt_args)
    if sb < 0:
        return False
    entry = _TRITON_CK_CACHE.get((base_key, sb))
    if entry is None:
        return False
    run_fn, fn_handle, packed_meta = entry
    run_fn(gx, gy, gz, stream_h, fn_handle, packed_meta, None, None, None, *rt_args)
    return True


def _fast_triton_launch(
    kernel: Any,
    spec_tag: str,
    base_key: tuple[Any, ...],
    grid: tuple[int, ...],
    rt_args: tuple[Any, ...],
    const_kwargs: dict[str, Any],
    device: torch.device,
    stream_h: int = 0,
) -> Any:
    """Zero-overhead C-level `CompiledKernel.run` dispatch with exact Triton 3.9 spec_bits & safety guards."""
    use_fast = (
        _ENABLE_FAST_TRITON_LAUNCH
        and (not _has_triton_hooks())
        and (not torch.compiler.is_compiling())
    )
    sb = _triton_spec_bits(rt_args) if use_fast else -1
    if sb >= 0:
        entry = _TRITON_CK_CACHE.get((base_key, sb))
        if entry is not None:
            run_fn, fn_handle, packed_meta = entry
            gx = int(grid[0])
            gy = int(grid[1]) if len(grid) > 1 else 1
            gz = int(grid[2]) if len(grid) > 2 else 1
            sh = stream_h if stream_h != 0 else torch.cuda.current_stream(device).cuda_stream
            run_fn(gx, gy, gz, sh, fn_handle, packed_meta, None, None, None, *rt_args)
            return None

    ck = kernel[grid](*rt_args, **const_kwargs)
    if ck is not None:
        _COMPILED_KERNELS[f"{spec_tag}:{base_key}"] = ck
        if (
            sb >= 0
            and (not torch.cuda.is_current_stream_capturing())
            and hasattr(ck, "run")
            and hasattr(ck, "function")
            and hasattr(ck, "packed_metadata")
        ):
            full_key = (base_key, sb)
            if full_key not in _TRITON_CK_CACHE:
                _TRITON_CK_CACHE[full_key] = (ck.run, ck.function, ck.packed_metadata)
    return ck


def get_s19_compiled_kernels() -> dict[str, Any]:
    """Return all recorded Triton 3.9 `CompiledKernel` objects for Blackwell SMEM/spill audits."""
    return dict(_COMPILED_KERNELS)


def _submod_has_hooks(*mods: nn.Module) -> bool:
    for m in mods:
        if (
            m._forward_hooks
            or m._forward_pre_hooks
            or m._backward_hooks
            or m._backward_pre_hooks
        ):
            return True
    return False


def _resolve_compute_dtype(x: torch.Tensor) -> torch.dtype:
    """Honor CUDA autocast while strictly preserving FP64 inputs for `torch.autograd.gradcheck`."""
    if x.dtype == torch.float64:
        return torch.float64
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _dtype_to_code(dt: torch.dtype) -> int:
    return _DTYPE_TO_CODE.get(dt, 0)


def _code_to_dtype(code: int, fallback: torch.dtype) -> torch.dtype:
    return _CODE_TO_DTYPE.get(int(code), fallback)


def _gelu_mode_from_str(approximate: str | None) -> int:
    if approximate is None:
        return _GELU_NONE
    s = str(approximate).lower().strip()
    if s in ("none", "exact"):
        return _GELU_EXACT
    if s == "tanh":
        return _GELU_TANH
    raise ValueError(f"Unsupported GELU approximate mode: {approximate!r}")


def _is_channels_last_4d(x: torch.Tensor) -> bool:
    """Deterministic 4D layout detector exact across all shapes (including `C==1`, `H==W==1`, `FakeTensor`)."""
    if x.ndim != 4 or x.stride(1) != 1:
        return False
    _, C, H, W = x.shape
    cl_stride = (C * H * W, 1, W * C, C)
    nchw_stride = (C * H * W, H * W, W, 1)
    if x.stride() == cl_stride and cl_stride != nchw_stride:
        return True
    if x.is_contiguous(memory_format=torch.channels_last) and not x.is_contiguous():
        return True
    return False


def _empty_like_layout(shape: tuple[int, ...], device: torch.device, dtype: torch.dtype, is_cl: bool) -> torch.Tensor:
    if len(shape) == 4 and is_cl:
        return torch.empty(shape, device=device, dtype=dtype, memory_format=torch.channels_last)
    return torch.empty(shape, device=device, dtype=dtype)


def _to_nhwc_contig(x: torch.Tensor) -> torch.Tensor:
    return x.permute(0, 2, 3, 1).contiguous()


def _from_nhwc_to_layout(x_nhwc: torch.Tensor, is_cl: bool) -> torch.Tensor:
    y = x_nhwc.permute(0, 3, 1, 2)
    return y if is_cl else y.contiguous()


def _match_4d_grad_layout(g_contig: torch.Tensor, ref_w: torch.Tensor) -> torch.Tensor:
    """Return a freshly allocated gradient tensor with exact `ref_w.stride()` for dense weights (zero DDP stride drift!)."""
    if g_contig.stride() == ref_w.stride():
        return g_contig
    # Only mirror exact stride for dense (contiguous or channels_last) weights; slices (e.g. w[:, 64:]) stay contiguous.
    if not (ref_w.is_contiguous() or ref_w.is_contiguous(memory_format=torch.channels_last)):
        return g_contig
    if _is_channels_last_4d(ref_w):
        out = torch.empty(ref_w.shape, device=g_contig.device, dtype=g_contig.dtype, memory_format=torch.channels_last)
        if out.stride() == ref_w.stride():
            out.copy_(g_contig)
            return out
    out = torch.empty_strided(ref_w.shape, ref_w.stride(), device=g_contig.device, dtype=g_contig.dtype)
    out.copy_(g_contig)
    return out


def _fake_match_4d_grad_layout(ref_w: torch.Tensor) -> torch.Tensor:
    """FakeTensor companion matching `_match_4d_grad_layout` for dense AND non-dense sliced weights."""
    if ref_w.is_contiguous() or ref_w.is_contiguous(memory_format=torch.channels_last):
        return torch.empty_strided(ref_w.shape, ref_w.stride(), device=ref_w.device, dtype=ref_w.dtype)
    return torch.empty(ref_w.shape, device=ref_w.device, dtype=ref_w.dtype)


# =============================================================================
# 1. Exact FP64-Safe PyTorch References (CPU Fallback / Gradcheck / Parity Oracle)
# =============================================================================


def patchify_16_pytorch(x: torch.Tensor, patch_size: int = 16, *, layout_nhwc: bool = False) -> torch.Tensor:
    """Exact reference for `(N, C, H, W) -> (N*Hp*Wp, C*P*P)` patchification (`[C,P,P]` or `[P,P,C]`)."""
    N, C, H, W = x.shape
    P = int(patch_size)
    Hp, Wp = H // P, W // P
    v = x.reshape(N, C, Hp, P, Wp, P)
    if layout_nhwc:
        return v.permute(0, 2, 4, 3, 5, 1).reshape(N * Hp * Wp, P * P * C).contiguous()
    return v.permute(0, 2, 4, 1, 3, 5).reshape(N * Hp * Wp, C * P * P).contiguous()


def patch_embed_add_emb_pytorch(
    x: torch.Tensor,            # [B, T, Hp, Wp, D]
    pm: torch.Tensor,           # [B, Hp, Wp, D]
    prompt_emb: torch.Tensor,   # [1, 1, 1, 1, D]
    prop_emb: torch.Tensor,     # [1, 1, 1, 1, D]
) -> torch.Tensor:
    """Exact reference for `PromptPatchEmbed` `t=0` prompt+emb & `t>0` prop_emb injection."""
    T = int(x.shape[1])
    t0 = x[:, :1] + pm.unsqueeze(1) + prompt_emb.to(dtype=x.dtype)
    if T > 1:
        t_rest = x[:, 1:] + prop_emb.to(dtype=x.dtype)
        return torch.cat([t0, t_rest], dim=1)
    return t0


def conv1x1_c1_pytorch(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Exact reference for `1x1` `C_out=1` convolution (`[N, C, H, W] -> [N, 1, H, W]`)."""
    comp_dt = _resolve_compute_dtype(x)
    x_in = x if x.dtype == comp_dt else x.to(dtype=comp_dt)
    w_in = weight if weight.dtype == comp_dt else weight.to(dtype=comp_dt)
    b_in = None if bias is None else (bias if bias.dtype == comp_dt else bias.to(dtype=comp_dt))
    return F.conv2d(x_in, w_in, b_in)


def conv3x3_smallcin_pytorch(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Exact reference for `3x3` `padding=1, stride=1, bias=None` convolution."""
    comp_dt = _resolve_compute_dtype(x)
    x_in = x if x.dtype == comp_dt else x.to(dtype=comp_dt)
    w_in = weight if weight.dtype == comp_dt else weight.to(dtype=comp_dt)
    return F.conv2d(x_in, w_in, None, stride=1, padding=1)


def dwconv3x3_nhwc_pytorch(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Exact reference for `3x3` depthwise `padding=1, groups=C, bias=None` convolution."""
    comp_dt = _resolve_compute_dtype(x)
    C = int(x.shape[1])
    x_in = x if x.dtype == comp_dt else x.to(dtype=comp_dt)
    w_in = weight if weight.dtype == comp_dt else weight.to(dtype=comp_dt)
    return F.conv2d(x_in, w_in, None, stride=1, padding=1, groups=C)


def convnext_pw_mlp_resid_pytorch(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    """Exact reference for `x + pw2(GELU(pw1(h)))` (`1x1` convs, exact GELU, bias-free)."""
    comp_dt = _resolve_compute_dtype(h)
    h_in = h if h.dtype == comp_dt else h.to(dtype=comp_dt)
    x_in = x if x.dtype == comp_dt else x.to(dtype=comp_dt)
    w1_in = w1 if w1.dtype == comp_dt else w1.to(dtype=comp_dt)
    w2_in = w2 if w2.dtype == comp_dt else w2.to(dtype=comp_dt)
    z = F.conv2d(h_in, w1_in)
    a = F.gelu(z, approximate="none")
    return x_in + F.conv2d(a, w2_in)


def s19_groupnorm_gelu_pytorch(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    num_groups: int,
    eps: float = 1e-5,
    gelu_approximate: str | None = "none",
) -> torch.Tensor:
    """Exact FP64-safe reference for `GroupNorm` + optional `GELU`."""
    out_dt = _resolve_compute_dtype(x)
    acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(dtype=acc_dt)
    wf = None if weight is None else weight.to(dtype=acc_dt)
    bf = None if bias is None else bias.to(dtype=acc_dt)
    y = F.group_norm(xf, int(num_groups), wf, bf, float(eps))
    gm = _gelu_mode_from_str(gelu_approximate)
    if gm == _GELU_EXACT:
        y = F.gelu(y, approximate="none")
    elif gm == _GELU_TANH:
        y = F.gelu(y, approximate="tanh")
    y = y.to(dtype=out_dt)
    if _is_channels_last_4d(x):
        y = y.contiguous(memory_format=torch.channels_last)
    return y


def s19_add2_groupnorm_gelu_pytorch(
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    num_groups: int,
    eps: float = 1e-5,
    gelu_approximate: str | None = "none",
) -> torch.Tensor:
    """Exact FP64-safe reference for `GroupNorm(+GELU)(a + b)`."""
    if a.shape != b.shape or a.dtype != b.dtype:
        # Broadcasting / mixed dtypes follow native PyTorch promotion of `a + b` (#988 [P2]).
        return s19_groupnorm_gelu_pytorch(
            a + b, weight, bias, num_groups=num_groups, eps=eps, gelu_approximate=gelu_approximate
        )
    out_dt = _resolve_compute_dtype(a)
    acc_dt = torch.float64 if a.dtype == torch.float64 else torch.float32
    s = (a.to(dtype=acc_dt) + b.to(dtype=acc_dt)).to(dtype=out_dt)
    if _is_channels_last_4d(a):
        s = s.contiguous(memory_format=torch.channels_last)
    return s19_groupnorm_gelu_pytorch(
        s, weight, bias, num_groups=num_groups, eps=eps, gelu_approximate=gelu_approximate
    )


# =============================================================================
# 2. Pillar 1 (`S19-P1`): `PromptPatchEmbed` Patchify-GEMM + Fused Frame-Emb Add
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _s19_patchify_16_nchw_fwd_kernel(
        x_ptr,          # [N, C, H, W] contiguous NCHW
        out_ptr,        # [N * Hp * Wp, C * P * P] contiguous
        H, W, Hp, Wp,
        C: tl.constexpr,
        P: tl.constexpr,
        OUT_NHWC: tl.constexpr,
    ):
        """1-pass coalesced patchify `[N, C, H, W] -> [N*Hp*Wp, C*P*P]` (`0` spills, `0 B` SMEM!)."""
        pid_tok = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)

        Hp64 = tl.full((), Hp, tl.int64)
        Wp64 = tl.full((), Wp, tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)

        hw_p = Hp64 * Wp64
        n = pid_tok // hw_p
        rem = pid_tok % hw_p
        hp = rem // Wp64
        wp = rem % Wp64

        r = tl.arange(0, P).to(tl.int64)
        c_off = tl.arange(0, P).to(tl.int64)
        in_base = ((n * C + pid_c) * H64 + hp * P) * W64 + wp * P
        vals = tl.load(x_ptr + in_base + r[:, None] * W64 + c_off[None, :])

        out_tok = pid_tok * (C * P * P)
        if OUT_NHWC:
            tl.store(out_ptr + out_tok + (r[:, None] * P + c_off[None, :]) * C + pid_c, vals)
        else:
            tl.store(out_ptr + out_tok + pid_c * (P * P) + r[:, None] * P + c_off[None, :], vals)

    @triton.jit
    def _s19_patchify_16_nhwc_fwd_kernel(
        x_ptr,          # [N, H, W, C] contiguous NHWC
        out_ptr,        # [N * Hp * Wp, C * P * P] contiguous
        H, W, Hp, Wp,
        C: tl.constexpr,
        P: tl.constexpr,
        OUT_NHWC: tl.constexpr,
    ):
        """1-pass coalesced patchify from NHWC `[N, H, W, C]` (`0` spills, `0 B` SMEM!)."""
        pid_tok = tl.program_id(0).to(tl.int64)
        Hp64 = tl.full((), Hp, tl.int64)
        Wp64 = tl.full((), Wp, tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)

        hw_p = Hp64 * Wp64
        n = pid_tok // hw_p
        rem = pid_tok % hw_p
        hp = rem // Wp64
        wp = rem % Wp64

        r = tl.arange(0, P).to(tl.int64)
        c_off = tl.arange(0, P).to(tl.int64)
        in_base = (n * H64 + hp * P) * W64 * C + (wp * P) * C
        out_tok = pid_tok * (C * P * P)
        for ch in tl.static_range(C):
            vals = tl.load(x_ptr + in_base + (r[:, None] * W64 + c_off[None, :]) * C + ch)
            if OUT_NHWC:
                tl.store(out_ptr + out_tok + (r[:, None] * P + c_off[None, :]) * C + ch, vals)
            else:
                tl.store(out_ptr + out_tok + ch * (P * P) + r[:, None] * P + c_off[None, :], vals)

    @triton.jit
    def _s19_patchify_16_nchw_bwd_kernel(
        dout_ptr,       # [N * Hp * Wp, C * P * P] contiguous
        dx_ptr,         # [N, C, H, W] contiguous NCHW
        H, W, Hp, Wp,
        C: tl.constexpr,
        P: tl.constexpr,
        OUT_NHWC: tl.constexpr,
    ):
        """Exact unpatchify backward into contiguous NCHW `dx` (only launched when `frames.requires_grad`)."""
        pid_tok = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)

        Hp64 = tl.full((), Hp, tl.int64)
        Wp64 = tl.full((), Wp, tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)

        hw_p = Hp64 * Wp64
        n = pid_tok // hw_p
        rem = pid_tok % hw_p
        hp = rem // Wp64
        wp = rem % Wp64

        r = tl.arange(0, P).to(tl.int64)
        c_off = tl.arange(0, P).to(tl.int64)
        out_tok = pid_tok * (C * P * P)
        if OUT_NHWC:
            vals = tl.load(dout_ptr + out_tok + (r[:, None] * P + c_off[None, :]) * C + pid_c)
        else:
            vals = tl.load(dout_ptr + out_tok + pid_c * (P * P) + r[:, None] * P + c_off[None, :])

        dx_base = ((n * C + pid_c) * H64 + hp * P) * W64 + wp * P
        tl.store(dx_ptr + dx_base + r[:, None] * W64 + c_off[None, :], vals)

    @triton.jit
    def _s19_patch_embed_add_emb_fwd_kernel(
        x_ptr,          # [B, T, HWp, D] contiguous
        pm_ptr,         # [B, HWp, D] contiguous
        ep_ptr,         # [D] prompt_frame_emb
        er_ptr,         # [D] prop_frame_emb
        out_ptr,        # [B, T, HWp, D] contiguous
        T, HWp, D,
        BLOCK_D: tl.constexpr,
    ):
        """1-pass fused `t=0: x + pm + ep; t>0: x + er` (eliminates 210 MiB `torch.cat` copy, `0` spills!)."""
        pid_d = tl.program_id(0).to(tl.int64)
        pid_hw = tl.program_id(1).to(tl.int64)
        pid_bt = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        HW64 = tl.full((), HWp, tl.int64)
        D64 = tl.full((), D, tl.int64)
        b = pid_bt // T64
        t = pid_bt % T64

        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        dm = d_offs < D64
        x_off = (pid_bt * HW64 + pid_hw) * D64 + d_offs
        xv = tl.load(x_ptr + x_off, mask=dm, other=0.0).to(tl.float32)
        if t == 0:
            pm_off = (b * HW64 + pid_hw) * D64 + d_offs
            pv = tl.load(pm_ptr + pm_off, mask=dm, other=0.0).to(tl.float32)
            ev = tl.load(ep_ptr + d_offs, mask=dm, other=0.0).to(tl.float32)
            yv = xv + pv + ev
        else:
            ev = tl.load(er_ptr + d_offs, mask=dm, other=0.0).to(tl.float32)
            yv = xv + ev
        tl.store(out_ptr + x_off, yv, mask=dm)

    @triton.jit
    def _s19_patch_embed_add_emb_bwd_demb_kernel(
        dy_ptr,         # [B, T, HWp, D] contiguous
        dep_part_ptr,   # [B, D] fp32
        der_part_ptr,   # [B * max(T-1, 1), D] fp32
        T, HWp, D,
        BLOCK_HW: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-atomic per-(b, t) reduction of `dy` for `d_prompt_emb` & `d_prop_emb` (`0` spills!)."""
        pid_d = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        HW64 = tl.full((), HWp, tl.int64)
        D64 = tl.full((), D, tl.int64)
        b = pid_bt // T64
        t = pid_bt % T64

        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
        dm = d_offs < D64
        base = pid_bt * HW64 * D64
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        hw_r = tl.arange(0, BLOCK_HW).to(tl.int64)
        for hw0 in range(0, HWp, BLOCK_HW):
            hw_offs = hw0 + hw_r
            hm = hw_offs < HW64
            vals = tl.load(dy_ptr + base + hw_offs[:, None] * D64 + d_offs[None, :], mask=hm[:, None] & dm[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(vals, axis=0)
        if t == 0:
            tl.store(dep_part_ptr + b * D64 + d_offs, acc, mask=dm)
        else:
            tm1 = tl.maximum(T64 - 1, 1)
            tl.store(der_part_ptr + (b * tm1 + (t - 1)) * D64 + d_offs, acc, mask=dm)


@torch.library.custom_op("gb300_s19::patchify_16_fwd", mutates_args=())
def _s19_patchify_16_fwd_op(x: torch.Tensor, patch_size: int, layout_nhwc: bool) -> torch.Tensor:
    N, C, H, W = x.shape
    P = int(patch_size)
    if P <= 0 or (H % P) != 0 or (W % P) != 0:
        raise ValueError(f"s19_patchify_16 requires H and W divisible by patch_size={P}, got (H={H}, W={W})")
    Hp, Wp = H // P, W // P
    comp_dt = _resolve_compute_dtype(x)
    x_in = x if x.dtype == comp_dt else x.to(dtype=comp_dt)
    if N == 0 or Hp == 0 or Wp == 0 or C == 0:
        return torch.empty((N * Hp * Wp, C * P * P), device=x.device, dtype=comp_dt)
    if (not x_in.is_cuda) or (not _HAS_TRITON) or comp_dt == torch.float64 or P != 16 or C not in (1, 3):
        return patchify_16_pytorch(x_in, P, layout_nhwc=layout_nhwc)

    out = torch.empty((N * Hp * Wp, C * P * P), device=x_in.device, dtype=comp_dt)
    if x_in.is_contiguous():
        _fast_triton_launch(
            _s19_patchify_16_nchw_fwd_kernel,
            "s19_patchify16_nchw_fwd",
            ("p16_nchw_f", C, P, bool(layout_nhwc), comp_dt),
            (N * Hp * Wp, C),
            (x_in, out, H, W, Hp, Wp),
            {"C": C, "P": P, "OUT_NHWC": bool(layout_nhwc), "num_warps": 4},
            x_in.device,
        )
    else:
        x_nhwc = _to_nhwc_contig(x_in)
        _fast_triton_launch(
            _s19_patchify_16_nhwc_fwd_kernel,
            "s19_patchify16_nhwc_fwd",
            ("p16_nhwc_f", C, P, bool(layout_nhwc), comp_dt),
            (N * Hp * Wp,),
            (x_nhwc, out, H, W, Hp, Wp),
            {"C": C, "P": P, "OUT_NHWC": bool(layout_nhwc), "num_warps": 4},
            x_in.device,
        )
    return out


@_s19_patchify_16_fwd_op.register_fake
def _s19_patchify_16_fwd_fake(x: torch.Tensor, patch_size: int, layout_nhwc: bool) -> torch.Tensor:
    N, C, H, W = x.shape
    P = int(patch_size)
    if P <= 0 or (H % P) != 0 or (W % P) != 0:
        raise ValueError(f"s19_patchify_16 requires H and W divisible by patch_size={P}, got (H={H}, W={W})")
    Hp, Wp = H // P, W // P
    comp_dt = _resolve_compute_dtype(x)
    return torch.empty((N * Hp * Wp, C * P * P), device=x.device, dtype=comp_dt)


@torch.library.custom_op("gb300_s19::patchify_16_bwd", mutates_args=())
def _s19_patchify_16_bwd_op(
    dout: torch.Tensor,
    N: int,
    C: int,
    H: int,
    W: int,
    patch_size: int,
    layout_nhwc: bool,
    in_is_cl: bool,
    in_dtype_code: int,
) -> torch.Tensor:
    out_dt = _code_to_dtype(in_dtype_code, dout.dtype)
    P = int(patch_size)
    if P <= 0 or (H % P) != 0 or (W % P) != 0:
        raise ValueError(f"s19_patchify_16_bwd requires H and W divisible by patch_size={P}, got (H={H}, W={W})")
    Hp, Wp = H // P, W // P
    if N == 0 or Hp == 0 or Wp == 0 or C == 0:
        return _empty_like_layout((N, C, H, W), dout.device, out_dt, in_is_cl)
    if (not dout.is_cuda) or (not _HAS_TRITON) or out_dt == torch.float64 or P != 16 or C not in (1, 3):
        if layout_nhwc:
            dx = dout.reshape(N, Hp, Wp, P, P, C).permute(0, 5, 1, 3, 2, 4).reshape(N, C, H, W)
        else:
            dx = dout.reshape(N, Hp, Wp, C, P, P).permute(0, 3, 1, 4, 2, 5).reshape(N, C, H, W)
        dx = dx.to(dtype=out_dt)
        return dx.contiguous(memory_format=torch.channels_last) if in_is_cl else dx.contiguous()

    dout_c = dout.contiguous()
    dx_nchw = torch.empty((N, C, H, W), device=dout.device, dtype=out_dt)
    _fast_triton_launch(
        _s19_patchify_16_nchw_bwd_kernel,
        "s19_patchify16_nchw_bwd",
        ("p16_nchw_b", C, P, bool(layout_nhwc), dout_c.dtype, out_dt),
        (N * Hp * Wp, C),
        (dout_c, dx_nchw, H, W, Hp, Wp),
        {"C": C, "P": P, "OUT_NHWC": bool(layout_nhwc), "num_warps": 4},
        dout.device,
    )
    return dx_nchw.contiguous(memory_format=torch.channels_last) if in_is_cl else dx_nchw


@_s19_patchify_16_bwd_op.register_fake
def _s19_patchify_16_bwd_fake(
    dout: torch.Tensor,
    N: int,
    C: int,
    H: int,
    W: int,
    patch_size: int,
    layout_nhwc: bool,
    in_is_cl: bool,
    in_dtype_code: int,
) -> torch.Tensor:
    P = int(patch_size)
    if P <= 0 or (H % P) != 0 or (W % P) != 0:
        raise ValueError(f"s19_patchify_16_bwd requires H and W divisible by patch_size={P}, got (H={H}, W={W})")
    out_dt = _code_to_dtype(in_dtype_code, dout.dtype)
    return _empty_like_layout((N, C, H, W), dout.device, out_dt, in_is_cl)


def _s19_patchify_16_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x, patch_size, layout_nhwc = inputs
    ctx.x_shape = tuple(int(s) for s in x.shape)
    ctx.patch_size = int(patch_size)
    ctx.layout_nhwc = bool(layout_nhwc)
    ctx.in_is_cl = _is_channels_last_4d(x)
    ctx.in_dtype_code = _dtype_to_code(x.dtype)


def _s19_patchify_16_backward(ctx: Any, dout: torch.Tensor) -> tuple[Any, None, None]:
    if not ctx.needs_input_grad[0]:
        return None, None, None
    N, C, H, W = ctx.x_shape
    dx = _s19_patchify_16_bwd_op(
        dout, N, C, H, W, ctx.patch_size, ctx.layout_nhwc, ctx.in_is_cl, ctx.in_dtype_code
    )
    return dx, None, None


_s19_patchify_16_fwd_op.register_autograd(
    _s19_patchify_16_backward, setup_context=_s19_patchify_16_setup_context
)


def _s19_patchify_16_fwd_autocast(x: torch.Tensor, patch_size: int, layout_nhwc: bool) -> torch.Tensor:
    dt = _resolve_compute_dtype(x)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _s19_patchify_16_fwd_op(x if x.dtype == dt else x.to(dtype=dt), patch_size, layout_nhwc)


def _s19_patchify_16_bwd_autocast(
    dout: torch.Tensor,
    N: int,
    C: int,
    H: int,
    W: int,
    patch_size: int,
    layout_nhwc: bool,
    in_is_cl: bool,
    in_dtype_code: int,
) -> torch.Tensor:
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _s19_patchify_16_bwd_op(dout, N, C, H, W, patch_size, layout_nhwc, in_is_cl, in_dtype_code)


_S19_AUTOCAST_LIB.impl("patchify_16_fwd", _s19_patchify_16_fwd_autocast, "AutocastCUDA")
_S19_AUTOCAST_LIB.impl("patchify_16_bwd", _s19_patchify_16_bwd_autocast, "AutocastCUDA")


@torch.library.custom_op("gb300_s19::patch_embed_add_emb_fwd", mutates_args=())
def _s19_patch_embed_add_emb_fwd_op(
    x: torch.Tensor,
    pm: torch.Tensor,
    prompt_emb: torch.Tensor,
    prop_emb: torch.Tensor,
) -> torch.Tensor:
    B, T, Hp, Wp, D = x.shape
    comp_dt = _resolve_compute_dtype(x)
    x_in = (x if x.dtype == comp_dt else x.to(dtype=comp_dt)).contiguous()
    pm_in = (pm if pm.dtype == comp_dt else pm.to(dtype=comp_dt)).contiguous()
    if B == 0 or T == 0 or Hp == 0 or Wp == 0 or D == 0:
        return torch.empty((B, T, Hp, Wp, D), device=x.device, dtype=comp_dt)
    if (not x_in.is_cuda) or (not _HAS_TRITON) or comp_dt == torch.float64:
        return patch_embed_add_emb_pytorch(x_in, pm_in, prompt_emb, prop_emb)

    ep = prompt_emb.reshape(D).contiguous()
    er = prop_emb.reshape(D).contiguous()
    out = torch.empty((B, T, Hp, Wp, D), device=x_in.device, dtype=comp_dt)
    HWp = Hp * Wp
    BLOCK_D = 256 if D >= 256 else 64
    _fast_triton_launch(
        _s19_patch_embed_add_emb_fwd_kernel,
        "s19_pe_add_emb_fwd",
        ("pe_add_f", BLOCK_D, comp_dt, ep.dtype, er.dtype),
        (triton.cdiv(D, BLOCK_D), HWp, B * T),
        (x_in, pm_in, ep, er, out, T, HWp, D),
        {"BLOCK_D": BLOCK_D, "num_warps": 4},
        x_in.device,
    )
    return out


@_s19_patch_embed_add_emb_fwd_op.register_fake
def _s19_patch_embed_add_emb_fwd_fake(
    x: torch.Tensor,
    pm: torch.Tensor,
    prompt_emb: torch.Tensor,
    prop_emb: torch.Tensor,
) -> torch.Tensor:
    comp_dt = _resolve_compute_dtype(x)
    return torch.empty(x.shape, device=x.device, dtype=comp_dt)


@torch.library.custom_op("gb300_s19::patch_embed_add_emb_bwd", mutates_args=())
def _s19_patch_embed_add_emb_bwd_op(
    dy: torch.Tensor,
    ep_dtype_code: int,
    er_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(dpm [B, Hp, Wp, D], d_prompt_emb [1,1,1,1,D], d_prop_emb [1,1,1,1,D])` (`dx == dy`)."""
    B, T, Hp, Wp, D = dy.shape
    ep_dt = _code_to_dtype(ep_dtype_code, dy.dtype)
    er_dt = _code_to_dtype(er_dtype_code, dy.dtype)
    if B == 0 or T == 0 or Hp == 0 or Wp == 0 or D == 0:
        return (
            torch.zeros((B, Hp, Wp, D), device=dy.device, dtype=dy.dtype),
            torch.zeros((1, 1, 1, 1, D), device=dy.device, dtype=ep_dt),
            torch.zeros((1, 1, 1, 1, D), device=dy.device, dtype=er_dt),
        )
    dy_c = dy.contiguous()
    dpm = dy_c[:, 0].clone()
    if (not dy_c.is_cuda) or (not _HAS_TRITON) or dy_c.dtype == torch.float64:
        acc_dt = torch.float64 if dy_c.dtype == torch.float64 else torch.float32
        dep = dy_c[:, :1].to(dtype=acc_dt).sum(dim=(0, 1, 2, 3), keepdim=True).to(dtype=ep_dt)
        if T > 1:
            der = dy_c[:, 1:].to(dtype=acc_dt).sum(dim=(0, 1, 2, 3), keepdim=True).to(dtype=er_dt)
        else:
            der = torch.zeros((1, 1, 1, 1, D), device=dy.device, dtype=er_dt)
        return dpm, dep, der

    HWp = Hp * Wp
    BLOCK_D = 128 if D >= 128 else 64
    BLOCK_HW = 32
    dep_part = torch.empty((B, D), device=dy_c.device, dtype=torch.float32)
    der_part = torch.empty((B * max(T - 1, 1), D), device=dy_c.device, dtype=torch.float32)
    _fast_triton_launch(
        _s19_patch_embed_add_emb_bwd_demb_kernel,
        "s19_pe_add_emb_bwd",
        ("pe_add_b", BLOCK_HW, BLOCK_D, dy_c.dtype),
        (triton.cdiv(D, BLOCK_D), B * T),
        (dy_c, dep_part, der_part, T, HWp, D),
        {"BLOCK_HW": BLOCK_HW, "BLOCK_D": BLOCK_D, "num_warps": 4},
        dy_c.device,
    )
    dep = dep_part.sum(dim=0).view(1, 1, 1, 1, D).to(dtype=ep_dt)
    if T > 1:
        der = der_part.sum(dim=0).view(1, 1, 1, 1, D).to(dtype=er_dt)
    else:
        der = torch.zeros((1, 1, 1, 1, D), device=dy_c.device, dtype=er_dt)
    return dpm, dep, der


@_s19_patch_embed_add_emb_bwd_op.register_fake
def _s19_patch_embed_add_emb_bwd_fake(
    dy: torch.Tensor,
    ep_dtype_code: int,
    er_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, Hp, Wp, D = dy.shape
    ep_dt = _code_to_dtype(ep_dtype_code, dy.dtype)
    er_dt = _code_to_dtype(er_dtype_code, dy.dtype)
    return (
        torch.empty((B, Hp, Wp, D), device=dy.device, dtype=dy.dtype),
        torch.empty((1, 1, 1, 1, D), device=dy.device, dtype=ep_dt),
        torch.empty((1, 1, 1, 1, D), device=dy.device, dtype=er_dt),
    )


def _s19_patch_embed_add_emb_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x, pm, ep, er = inputs
    ctx.T = int(x.shape[1])
    ctx.x_dtype = x.dtype
    ctx.pm_dtype = pm.dtype
    ctx.ep_dtype_code = _dtype_to_code(ep.dtype)
    ctx.er_dtype_code = _dtype_to_code(er.dtype)


def _s19_patch_embed_add_emb_backward(ctx: Any, dy: torch.Tensor) -> tuple[Any, Any, Any, Any]:
    dx = (dy if dy.dtype == ctx.x_dtype else dy.to(dtype=ctx.x_dtype)) if ctx.needs_input_grad[0] else None
    need_er = bool(ctx.needs_input_grad[3] and ctx.T > 1)
    if ctx.needs_input_grad[1] or ctx.needs_input_grad[2] or need_er:
        dpm, dep, der = _s19_patch_embed_add_emb_bwd_op(dy, ctx.ep_dtype_code, ctx.er_dtype_code)
        dpm_out = (dpm if dpm.dtype == ctx.pm_dtype else dpm.to(dtype=ctx.pm_dtype)) if ctx.needs_input_grad[1] else None
        dep_out = dep if ctx.needs_input_grad[2] else None
        der_out = der if need_er else None
        return dx, dpm_out, dep_out, der_out
    return dx, None, None, None


_s19_patch_embed_add_emb_fwd_op.register_autograd(
    _s19_patch_embed_add_emb_backward, setup_context=_s19_patch_embed_add_emb_setup_context
)


def _s19_patch_embed_add_emb_fwd_autocast(
    x: torch.Tensor,
    pm: torch.Tensor,
    prompt_emb: torch.Tensor,
    prop_emb: torch.Tensor,
) -> torch.Tensor:
    dt = _resolve_compute_dtype(x)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _s19_patch_embed_add_emb_fwd_op(
            x if x.dtype == dt else x.to(dtype=dt),
            pm if pm.dtype == dt else pm.to(dtype=dt),
            prompt_emb,
            prop_emb,
        )


def _s19_patch_embed_add_emb_bwd_autocast(
    dy: torch.Tensor,
    ep_dtype_code: int,
    er_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _s19_patch_embed_add_emb_bwd_op(dy, ep_dtype_code, er_dtype_code)


_S19_AUTOCAST_LIB.impl("patch_embed_add_emb_fwd", _s19_patch_embed_add_emb_fwd_autocast, "AutocastCUDA")
_S19_AUTOCAST_LIB.impl("patch_embed_add_emb_bwd", _s19_patch_embed_add_emb_bwd_autocast, "AutocastCUDA")


def s19_patchify_16(x: torch.Tensor, patch_size: int = 16, *, layout_nhwc: bool = False) -> torch.Tensor:
    return _s19_patchify_16_fwd_op(x, int(patch_size), bool(layout_nhwc))


def s19_patch_embed_add_emb(
    x: torch.Tensor,
    pm: torch.Tensor,
    prompt_emb: torch.Tensor,
    prop_emb: torch.Tensor,
) -> torch.Tensor:
    return _s19_patch_embed_add_emb_fwd_op(x, pm, prompt_emb, prop_emb)


# =============================================================================
# 3. Pillar 2 (`S19-P2`): Zero-`c1_k1` `Conv1x1(C->1)` & Zero-`sm_80` `Conv3x3(16->64)`
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _s19_conv1x1_c1_fwd_kernel(
        x_ptr,          # [M, C] contiguous
        w_ptr,          # [C]
        b_ptr,          # [1] (or dummy)
        y_ptr,          # [M] contiguous
        M,
        C: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BM: tl.constexpr,
    ):
        """1-pass NHWC dot-product `[M, C] . [C] + b -> [M]` (0 spills, <= 512 B SMEM!)."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        m_offs = pid * BM + tl.arange(0, BM).to(tl.int64)
        mm = m_offs < M64
        c_offs = tl.arange(0, C).to(tl.int64)
        w = tl.load(w_ptr + c_offs).to(tl.float32)
        x = tl.load(x_ptr + m_offs[:, None] * C + c_offs[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        y = tl.sum(x * w[None, :], axis=1)
        if HAS_BIAS:
            y = y + tl.load(b_ptr).to(tl.float32)
        tl.store(y_ptr + m_offs, y, mask=mm)

    @triton.jit
    def _s19_conv1x1_c1_bwd_kernel(
        dy_ptr,         # [M]
        x_ptr,          # [M, C]
        w_ptr,          # [C]
        dx_ptr,         # [M, C]
        dw_part_ptr,    # [n_ctas, C] fp32
        db_part_ptr,    # [n_ctas] fp32
        M, n_ctas,
        C: tl.constexpr,
        NEED_DX: tl.constexpr,
        NEED_DW: tl.constexpr,
        NEED_DB: tl.constexpr,
        BM: tl.constexpr,
    ):
        """Single-pass zero-atomic persistent `dx` + `(dw, db)` for `1x1 C_out=1` conv (`0` spills!)."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        step = tl.full((), n_ctas, tl.int64)
        c_offs = tl.arange(0, C).to(tl.int64)
        if NEED_DX:
            w = tl.load(w_ptr + c_offs).to(tl.float32)
        dw_acc = tl.zeros((C,), dtype=tl.float32)
        db_acc = tl.full((), 0.0, tl.float32)
        n_tiles = (M64 + BM - 1) // BM
        m_loc = tl.arange(0, BM).to(tl.int64)
        for tid in range(pid, n_tiles, step):
            m_offs = tid * BM + m_loc
            mm = m_offs < M64
            dy = tl.load(dy_ptr + m_offs, mask=mm, other=0.0).to(tl.float32)
            if NEED_DX:
                tl.store(dx_ptr + m_offs[:, None] * C + c_offs[None, :], dy[:, None] * w[None, :], mask=mm[:, None])
            if NEED_DW:
                x = tl.load(x_ptr + m_offs[:, None] * C + c_offs[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
                dw_acc += tl.sum(dy[:, None] * x, axis=0)
            if NEED_DB:
                db_acc += tl.sum(dy, axis=0)
        if NEED_DW:
            tl.store(dw_part_ptr + pid * C + c_offs, dw_acc)
        if NEED_DB:
            tl.store(db_part_ptr + pid, db_acc)

    @triton.jit
    def _s19_conv3x3_smallcin_fwd_kernel(
        x_ptr,          # [N, H, W, CIN] contiguous NHWC
        w_ptr,          # [9, CIN, COUT] contiguous
        y_ptr,          # [N, H, W, COUT] contiguous NHWC
        H, W,
        CIN: tl.constexpr,
        COUT: tl.constexpr,
        BW: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Blackwell TC `3x3` NHWC conv for small `CIN=16 -> COUT=64` (eliminates `sm80_xmma`, `0` spills!)."""
        pid_w = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        n = tl.program_id(2).to(tl.int64)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        w_offs = pid_w * BW + tl.arange(0, BW).to(tl.int64)
        wm = w_offs < W64
        ci = tl.arange(0, CIN).to(tl.int64)
        co = tl.arange(0, COUT).to(tl.int64)

        x_n = x_ptr + n * H64 * W64 * CIN
        acc = tl.zeros((BW, COUT), dtype=tl.float32)
        for kh in tl.static_range(3):
            hy = pid_h + (kh - 1)
            hok = (hy >= 0) & (hy < H64)
            hy_s = tl.maximum(tl.minimum(hy, H64 - 1), 0)
            x_row = x_n + hy_s * W64 * CIN
            for kw in tl.static_range(3):
                wx = w_offs + (kw - 1)
                ok = hok & wm & (wx >= 0) & (wx < W64)
                wx_s = tl.maximum(tl.minimum(wx, W64 - 1), 0)
                xt = tl.load(x_row + wx_s[:, None] * CIN + ci[None, :], mask=ok[:, None], other=0.0)
                wt = tl.load(w_ptr + (kh * 3 + kw) * (CIN * COUT) + ci[:, None] * COUT + co[None, :])
                acc = tl.dot(xt, wt, acc=acc, input_precision=PREC)
        y_row = y_ptr + (n * H64 + pid_h) * W64 * COUT
        tl.store(y_row + w_offs[:, None] * COUT + co[None, :], acc, mask=wm[:, None])

    @triton.jit
    def _s19_conv3x3_smallcin_wgrad_kernel(
        x_ptr,          # [N, H, W, CIN] contiguous NHWC
        dy_ptr,         # [N, H, W, COUT] contiguous NHWC
        dw_part_ptr,    # [n_ctas, 9, CIN, COUT] fp32
        N, H, W, n_ctas,
        CIN: tl.constexpr,
        COUT: tl.constexpr,
        BW: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Persistent zero-atomic `wgrad` for `3x3` `CIN=16 -> COUT=64` (`0` spills, `<= 10.2 KiB` SMEM!)."""
        pid = tl.program_id(0).to(tl.int64)
        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        n_wb = (W64 + BW - 1) // BW
        total_tiles = N64 * H64 * n_wb
        step = tl.full((), n_ctas, tl.int64)

        ci = tl.arange(0, CIN).to(tl.int64)
        co = tl.arange(0, COUT).to(tl.int64)
        w_loc = tl.arange(0, BW).to(tl.int64)

        dw0 = tl.zeros((CIN, COUT), dtype=tl.float32)
        dw1 = tl.zeros((CIN, COUT), dtype=tl.float32)
        dw2 = tl.zeros((CIN, COUT), dtype=tl.float32)
        dw3 = tl.zeros((CIN, COUT), dtype=tl.float32)
        dw4 = tl.zeros((CIN, COUT), dtype=tl.float32)
        dw5 = tl.zeros((CIN, COUT), dtype=tl.float32)
        dw6 = tl.zeros((CIN, COUT), dtype=tl.float32)
        dw7 = tl.zeros((CIN, COUT), dtype=tl.float32)
        dw8 = tl.zeros((CIN, COUT), dtype=tl.float32)

        for tid in range(pid, total_tiles, step):
            pw = tid % n_wb
            rem = tid // n_wb
            ph = rem % H64
            n = rem // H64

            w_offs = pw * BW + w_loc
            wm = w_offs < W64
            dy = tl.load(
                dy_ptr + (n * H64 + ph) * W64 * COUT + w_offs[:, None] * COUT + co[None, :],
                mask=wm[:, None],
                other=0.0,
            )
            x_n = x_ptr + n * H64 * W64 * CIN
            w_m = w_offs - 1
            w_p = w_offs + 1
            wm_l = wm & (w_m >= 0)
            wm_r = wm & (w_p < W64)
            w_ms = tl.maximum(w_m, 0)
            w_ps = tl.minimum(w_p, W64 - 1)

            if ph > 0:
                xr = x_n + (ph - 1) * W64 * CIN
                x0 = tl.load(xr + w_ms[:, None] * CIN + ci[None, :], mask=wm_l[:, None], other=0.0)
                x1 = tl.load(xr + w_offs[:, None] * CIN + ci[None, :], mask=wm[:, None], other=0.0)
                x2 = tl.load(xr + w_ps[:, None] * CIN + ci[None, :], mask=wm_r[:, None], other=0.0)
                dw0 = tl.dot(tl.trans(x0), dy, acc=dw0, input_precision=PREC)
                dw1 = tl.dot(tl.trans(x1), dy, acc=dw1, input_precision=PREC)
                dw2 = tl.dot(tl.trans(x2), dy, acc=dw2, input_precision=PREC)

            xr = x_n + ph * W64 * CIN
            x3 = tl.load(xr + w_ms[:, None] * CIN + ci[None, :], mask=wm_l[:, None], other=0.0)
            x4 = tl.load(xr + w_offs[:, None] * CIN + ci[None, :], mask=wm[:, None], other=0.0)
            x5 = tl.load(xr + w_ps[:, None] * CIN + ci[None, :], mask=wm_r[:, None], other=0.0)
            dw3 = tl.dot(tl.trans(x3), dy, acc=dw3, input_precision=PREC)
            dw4 = tl.dot(tl.trans(x4), dy, acc=dw4, input_precision=PREC)
            dw5 = tl.dot(tl.trans(x5), dy, acc=dw5, input_precision=PREC)

            if ph < H64 - 1:
                xr = x_n + (ph + 1) * W64 * CIN
                x6 = tl.load(xr + w_ms[:, None] * CIN + ci[None, :], mask=wm_l[:, None], other=0.0)
                x7 = tl.load(xr + w_offs[:, None] * CIN + ci[None, :], mask=wm[:, None], other=0.0)
                x8 = tl.load(xr + w_ps[:, None] * CIN + ci[None, :], mask=wm_r[:, None], other=0.0)
                dw6 = tl.dot(tl.trans(x6), dy, acc=dw6, input_precision=PREC)
                dw7 = tl.dot(tl.trans(x7), dy, acc=dw7, input_precision=PREC)
                dw8 = tl.dot(tl.trans(x8), dy, acc=dw8, input_precision=PREC)

        base = pid * (9 * CIN * COUT)
        off2d = ci[:, None] * COUT + co[None, :]
        tl.store(dw_part_ptr + base + 0 * (CIN * COUT) + off2d, dw0)
        tl.store(dw_part_ptr + base + 1 * (CIN * COUT) + off2d, dw1)
        tl.store(dw_part_ptr + base + 2 * (CIN * COUT) + off2d, dw2)
        tl.store(dw_part_ptr + base + 3 * (CIN * COUT) + off2d, dw3)
        tl.store(dw_part_ptr + base + 4 * (CIN * COUT) + off2d, dw4)
        tl.store(dw_part_ptr + base + 5 * (CIN * COUT) + off2d, dw5)
        tl.store(dw_part_ptr + base + 6 * (CIN * COUT) + off2d, dw6)
        tl.store(dw_part_ptr + base + 7 * (CIN * COUT) + off2d, dw7)
        tl.store(dw_part_ptr + base + 8 * (CIN * COUT) + off2d, dw8)


@torch.library.custom_op("gb300_s19::conv1x1_c1_fwd", mutates_args=())
def _s19_conv1x1_c1_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    N, C, H, W = x.shape
    comp_dt = _resolve_compute_dtype(x)
    is_cl = _is_channels_last_4d(x)
    if N == 0 or H == 0 or W == 0 or C == 0:
        return _empty_like_layout((N, 1, H, W), x.device, comp_dt, is_cl)
    if (not x.is_cuda) or (not _HAS_TRITON) or comp_dt == torch.float64 or C not in _SUPPORTED_C1_K1_C:
        y_ref = conv1x1_c1_pytorch(x, weight, bias)
        return y_ref.contiguous(memory_format=torch.channels_last) if is_cl else y_ref.contiguous()

    x_in = x if x.dtype == comp_dt else x.to(dtype=comp_dt)
    x_nhwc = _to_nhwc_contig(x_in)
    M = N * H * W
    x_2d = x_nhwc.reshape(M, C)
    w_1d = weight.reshape(C).contiguous()
    has_bias = bias is not None
    b_1d = bias.reshape(1).contiguous() if has_bias else w_1d
    y = _empty_like_layout((N, 1, H, W), x.device, comp_dt, is_cl)
    BM = 64 if C <= 128 else 32
    _fast_triton_launch(
        _s19_conv1x1_c1_fwd_kernel,
        "s19_conv1x1_c1_fwd",
        ("c1k1_f", C, has_bias, BM, comp_dt, w_1d.dtype, b_1d.dtype),
        (triton.cdiv(M, BM),),
        (x_2d, w_1d, b_1d, y, M),
        {"C": C, "HAS_BIAS": has_bias, "BM": BM, "num_warps": 4},
        x.device,
    )
    return y


@_s19_conv1x1_c1_fwd_op.register_fake
def _s19_conv1x1_c1_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    N, C, H, W = x.shape
    comp_dt = _resolve_compute_dtype(x)
    return _empty_like_layout((N, 1, H, W), x.device, comp_dt, _is_channels_last_4d(x))


@torch.library.custom_op("gb300_s19::conv1x1_c1_bwd", mutates_args=())
def _s19_conv1x1_c1_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    has_bias: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
    b_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    is_cl = _is_channels_last_4d(x)
    b_dt = _code_to_dtype(b_dtype_code, weight.dtype)
    if N == 0 or H == 0 or W == 0 or C == 0:
        dx_e = _empty_like_layout((N, C, H, W), x.device, x.dtype, is_cl) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
        dw_e = torch.zeros_like(weight) if need_dw else torch.empty((0,), device=x.device, dtype=weight.dtype)
        db_e = torch.zeros((1,), device=x.device, dtype=b_dt) if (has_bias and need_db) else torch.empty((0,), device=x.device, dtype=b_dt)
        return dx_e, dw_e, db_e

    if (not x.is_cuda) or (not _HAS_TRITON) or x.dtype == torch.float64 or C not in _SUPPORTED_C1_K1_C:
        acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        dy_f = dy.to(dtype=acc_dt)
        x_f = x.to(dtype=acc_dt)
        w_f = weight.to(dtype=acc_dt)
        if need_dx:
            dx = (dy_f * w_f.reshape(1, C, 1, 1)).to(dtype=x.dtype)
            dx = dx.contiguous(memory_format=torch.channels_last) if is_cl else dx.contiguous()
        else:
            dx = torch.empty((0,), device=x.device, dtype=x.dtype)
        if need_dw:
            dw = _match_4d_grad_layout((dy_f * x_f).sum(dim=(0, 2, 3)).reshape(1, C, 1, 1).to(dtype=weight.dtype), weight)
        else:
            dw = torch.empty((0,), device=x.device, dtype=weight.dtype)
        if has_bias and need_db:
            db = dy_f.sum(dim=(0, 2, 3)).reshape(1).to(dtype=b_dt)
        else:
            db = torch.empty((0,), device=x.device, dtype=b_dt)
        return dx, dw, db

    M = N * H * W
    dy_1d = dy.reshape(M).contiguous()
    x_nhwc = _to_nhwc_contig(x)
    x_2d = x_nhwc.reshape(M, C)
    w_1d = weight.reshape(C).contiguous()

    BM = 64 if C <= 128 else 32
    n_tiles = (M + BM - 1) // BM
    n_ctas = min(296, max(1, n_tiles))
    dx_nhwc = torch.empty((N, H, W, C), device=x.device, dtype=x.dtype) if need_dx else torch.empty((1,), device=x.device, dtype=x.dtype)
    dw_part = torch.empty((n_ctas, C), device=x.device, dtype=torch.float32) if need_dw else torch.empty((1,), device=x.device, dtype=torch.float32)
    db_part = torch.empty((n_ctas,), device=x.device, dtype=torch.float32) if (has_bias and need_db) else torch.empty((1,), device=x.device, dtype=torch.float32)

    _fast_triton_launch(
        _s19_conv1x1_c1_bwd_kernel,
        "s19_conv1x1_c1_bwd",
        ("c1k1_b", C, bool(need_dx), bool(need_dw), bool(has_bias and need_db), BM, dy_1d.dtype, x.dtype, w_1d.dtype),
        (n_ctas,),
        (dy_1d, x_2d, w_1d, dx_nhwc, dw_part, db_part, M, n_ctas),
        {"C": C, "NEED_DX": bool(need_dx), "NEED_DW": bool(need_dw), "NEED_DB": bool(has_bias and need_db), "BM": BM, "num_warps": 4},
        x.device,
    )
    dx_out = _from_nhwc_to_layout(dx_nhwc, is_cl) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
    if need_dw:
        dw_c = dw_part.sum(dim=0).reshape(1, C, 1, 1).to(dtype=weight.dtype)
        dw_out = _match_4d_grad_layout(dw_c, weight)
    else:
        dw_out = torch.empty((0,), device=x.device, dtype=weight.dtype)
    db_out = db_part.sum(dim=0, keepdim=True).to(dtype=b_dt) if (has_bias and need_db) else torch.empty((0,), device=x.device, dtype=b_dt)
    return dx_out, dw_out, db_out


@_s19_conv1x1_c1_bwd_op.register_fake
def _s19_conv1x1_c1_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    has_bias: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
    b_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    is_cl = _is_channels_last_4d(x)
    b_dt = _code_to_dtype(b_dtype_code, weight.dtype)
    dx = _empty_like_layout(tuple(x.shape), x.device, x.dtype, is_cl) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
    dw = _fake_match_4d_grad_layout(weight) if need_dw else torch.empty((0,), device=x.device, dtype=weight.dtype)
    db = torch.empty((1,), device=x.device, dtype=b_dt) if (has_bias and need_db) else torch.empty((0,), device=x.device, dtype=b_dt)
    return dx, dw, db


def _s19_conv1x1_c1_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x, weight, bias = inputs
    ctx.save_for_backward(x, weight)
    ctx.has_bias = bias is not None
    ctx.b_dtype_code = _dtype_to_code(bias.dtype if bias is not None else weight.dtype)


def _s19_conv1x1_c1_backward(ctx: Any, dy: torch.Tensor) -> tuple[Any, Any, Any]:
    x, weight = ctx.saved_tensors
    need_dx = bool(ctx.needs_input_grad[0])
    need_dw = bool(ctx.needs_input_grad[1])
    need_db = bool(ctx.has_bias and ctx.needs_input_grad[2])
    dx, dw, db = _s19_conv1x1_c1_bwd_op(dy, x, weight, ctx.has_bias, need_dx, need_dw, need_db, ctx.b_dtype_code)
    return (dx if need_dx else None), (dw if need_dw else None), (db if need_db else None)


_s19_conv1x1_c1_fwd_op.register_autograd(
    _s19_conv1x1_c1_backward, setup_context=_s19_conv1x1_c1_setup_context
)


def _s19_conv1x1_c1_fwd_autocast(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    dt = _resolve_compute_dtype(x)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _s19_conv1x1_c1_fwd_op(x if x.dtype == dt else x.to(dtype=dt), weight, bias)


def _s19_conv1x1_c1_bwd_autocast(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    has_bias: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
    b_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _s19_conv1x1_c1_bwd_op(dy, x, weight, has_bias, need_dx, need_dw, need_db, b_dtype_code)


_S19_AUTOCAST_LIB.impl("conv1x1_c1_fwd", _s19_conv1x1_c1_fwd_autocast, "AutocastCUDA")
_S19_AUTOCAST_LIB.impl("conv1x1_c1_bwd", _s19_conv1x1_c1_bwd_autocast, "AutocastCUDA")


def s19_conv1x1_c1(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    return _s19_conv1x1_c1_fwd_op(x, weight, bias)


# --- P2b: Small-Cin 3x3 Conv (`CIN=16 -> COUT=64`, `no_grad` input `edges_s2`) ---

@torch.library.custom_op("gb300_s19::conv3x3_smallcin_nogradx_fwd", mutates_args=())
def _s19_conv3x3_smallcin_fwd_op(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    N, CIN, H, W = x.shape
    COUT = int(weight.shape[0])
    comp_dt = _resolve_compute_dtype(x)
    is_cl = _is_channels_last_4d(x)
    if N == 0 or H == 0 or W == 0 or CIN == 0 or COUT == 0:
        return _empty_like_layout((N, COUT, H, W), x.device, comp_dt, is_cl)
    if (
        (not x.is_cuda)
        or (not _HAS_TRITON)
        or comp_dt == torch.float64
        or CIN != 16
        or COUT != 64
        or tuple(weight.shape[2:]) != (3, 3)
    ):
        y = conv3x3_smallcin_pytorch(x, weight)
        return y.contiguous(memory_format=torch.channels_last) if is_cl else y

    x_in = x if x.dtype == comp_dt else x.to(dtype=comp_dt)
    x_nhwc = _to_nhwc_contig(x_in)
    wt = weight.to(dtype=comp_dt).permute(2, 3, 1, 0).reshape(9, CIN, COUT).contiguous()
    y_nhwc = torch.empty((N, H, W, COUT), device=x.device, dtype=comp_dt)
    prec = "ieee" if comp_dt == torch.float32 else "tf32"
    BW = 64
    _fast_triton_launch(
        _s19_conv3x3_smallcin_fwd_kernel,
        "s19_conv3x3_smallcin_fwd",
        ("c3x3_s_f", CIN, COUT, BW, comp_dt, prec),
        (triton.cdiv(W, BW), H, N),
        (x_nhwc, wt, y_nhwc, H, W),
        {"CIN": CIN, "COUT": COUT, "BW": BW, "PREC": prec, "num_warps": 4, "num_stages": 2},
        x.device,
    )
    return _from_nhwc_to_layout(y_nhwc, is_cl)


@_s19_conv3x3_smallcin_fwd_op.register_fake
def _s19_conv3x3_smallcin_fwd_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    N, CIN, H, W = x.shape
    COUT = int(weight.shape[0])
    comp_dt = _resolve_compute_dtype(x)
    return _empty_like_layout((N, COUT, H, W), x.device, comp_dt, _is_channels_last_4d(x))


@torch.library.custom_op("gb300_s19::conv3x3_smallcin_nogradx_wgrad", mutates_args=())
def _s19_conv3x3_smallcin_wgrad_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight_shape: list[int],
    w_is_cl: bool,
    w_dtype_code: int,
) -> torch.Tensor:
    N, CIN, H, W = x.shape
    COUT = int(weight_shape[0])
    w_dt = _code_to_dtype(w_dtype_code, dy.dtype)
    if N == 0 or H == 0 or W == 0 or CIN == 0 or COUT == 0:
        return torch.zeros(tuple(weight_shape), device=x.device, dtype=w_dt, memory_format=(torch.channels_last if w_is_cl else torch.contiguous_format))
    if (not x.is_cuda) or (not _HAS_TRITON) or x.dtype == torch.float64 or CIN != 16 or COUT != 64:
        acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        dw = torch.nn.grad.conv2d_weight(
            x.to(dtype=acc_dt), tuple(weight_shape), dy.to(dtype=acc_dt), stride=1, padding=1
        ).to(dtype=w_dt)
        return dw.contiguous(memory_format=torch.channels_last) if w_is_cl else dw.contiguous()

    comp_dt = dy.dtype
    x_nhwc = _to_nhwc_contig(x if x.dtype == comp_dt else x.to(dtype=comp_dt))
    dy_nhwc = _to_nhwc_contig(dy)
    BW = 64
    n_wb = (W + BW - 1) // BW
    total_tiles = N * H * n_wb
    n_ctas = min(296, max(1, total_tiles))
    dw_part = torch.empty((n_ctas, 9, CIN, COUT), device=x.device, dtype=torch.float32)
    prec = "ieee" if comp_dt == torch.float32 else "tf32"
    _fast_triton_launch(
        _s19_conv3x3_smallcin_wgrad_kernel,
        "s19_conv3x3_smallcin_wgrad",
        ("c3x3_s_w", CIN, COUT, BW, comp_dt, prec),
        (n_ctas,),
        (x_nhwc, dy_nhwc, dw_part, N, H, W, n_ctas),
        {"CIN": CIN, "COUT": COUT, "BW": BW, "PREC": prec, "num_warps": 4, "num_stages": 2},
        x.device,
    )
    dw = dw_part.sum(dim=0).view(3, 3, CIN, COUT).permute(3, 2, 0, 1).to(dtype=w_dt)
    return dw.contiguous(memory_format=torch.channels_last) if w_is_cl else dw.contiguous()


@_s19_conv3x3_smallcin_wgrad_op.register_fake
def _s19_conv3x3_smallcin_wgrad_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight_shape: list[int],
    w_is_cl: bool,
    w_dtype_code: int,
) -> torch.Tensor:
    w_dt = _code_to_dtype(w_dtype_code, dy.dtype)
    return _empty_like_layout(tuple(int(s) for s in weight_shape), x.device, w_dt, w_is_cl)


def _s19_conv3x3_smallcin_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x, weight = inputs
    ctx.save_for_backward(x, weight)
    ctx.weight_shape = [int(s) for s in weight.shape]
    ctx.w_is_cl = _is_channels_last_4d(weight)
    ctx.w_dtype_code = _dtype_to_code(weight.dtype)


def _s19_conv3x3_smallcin_backward(ctx: Any, dy: torch.Tensor) -> tuple[Any, Any]:
    x, weight = ctx.saved_tensors
    dx = None
    if ctx.needs_input_grad[0]:
        # Clean exact fallback if a caller unexpectedly requires_grad on x
        acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        dx = torch.nn.grad.conv2d_input(
            x.shape, weight.to(dtype=acc_dt), dy.to(dtype=acc_dt), stride=1, padding=1
        ).to(dtype=x.dtype)
        if _is_channels_last_4d(x):
            dx = dx.contiguous(memory_format=torch.channels_last)
    dw = None
    if ctx.needs_input_grad[1]:
        dw_raw = _s19_conv3x3_smallcin_wgrad_op(dy, x, ctx.weight_shape, ctx.w_is_cl, ctx.w_dtype_code)
        dw = _match_4d_grad_layout(dw_raw, weight)
    return dx, dw


_s19_conv3x3_smallcin_fwd_op.register_autograd(
    _s19_conv3x3_smallcin_backward, setup_context=_s19_conv3x3_smallcin_setup_context
)


def _s19_conv3x3_smallcin_fwd_autocast(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    dt = _resolve_compute_dtype(x)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _s19_conv3x3_smallcin_fwd_op(x if x.dtype == dt else x.to(dtype=dt), weight)


def _s19_conv3x3_smallcin_wgrad_autocast(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight_shape: list[int],
    w_is_cl: bool,
    w_dtype_code: int,
) -> torch.Tensor:
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _s19_conv3x3_smallcin_wgrad_op(dy, x, weight_shape, w_is_cl, w_dtype_code)


_S19_AUTOCAST_LIB.impl("conv3x3_smallcin_nogradx_fwd", _s19_conv3x3_smallcin_fwd_autocast, "AutocastCUDA")
_S19_AUTOCAST_LIB.impl("conv3x3_smallcin_nogradx_wgrad", _s19_conv3x3_smallcin_wgrad_autocast, "AutocastCUDA")


def s19_conv3x3_smallcin_nogradx(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _s19_conv3x3_smallcin_fwd_op(x, weight)


# =============================================================================
# 4. Pillar 3 (`S19-P3`): 1-Read `H4` NHWC `dwconv3x3` & Split-N `pw_mlp_resid`
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _gelu_fwd_exact_f32(x):
        """Exact GELU (`approximate='none'`) via A&S 7.1.26 minimax erf (`max_err < 1.5e-7`, 0 SFU stalls!)."""
        u = x * 0.7071067811865475
        ax = tl.abs(u)
        t = 1.0 / (1.0 + 0.3275911 * ax)
        poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
        exp_neg = tl.math.exp2((-1.4426950408889634) * (u * u))
        erf_u = tl.where(u >= 0.0, 1.0 - poly * exp_neg, poly * exp_neg - 1.0)
        return 0.5 * x * (1.0 + erf_u)

    @triton.jit
    def _gelu_fwd_bwd_exact_f32(x):
        """Simultaneous exact GELU value + derivative sharing 1 `exp2` (`max_err < 1.5e-7`)."""
        u = x * 0.7071067811865475
        ax = tl.abs(u)
        t = 1.0 / (1.0 + 0.3275911 * ax)
        poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
        exp_neg = tl.math.exp2((-1.4426950408889634) * (u * u))
        erf_u = tl.where(u >= 0.0, 1.0 - poly * exp_neg, poly * exp_neg - 1.0)
        cdf = 0.5 * (1.0 + erf_u)
        pdf = 0.3989422804014327 * exp_neg
        return x * cdf, cdf + x * pdf

    @triton.jit
    def _s19_stable_tanh(u):
        neg = u < 0.0
        a = tl.where(neg, u, -u)
        e = tl.math.exp2(2.8853900817779268 * a)
        t_pos = (1.0 - e) / (1.0 + e)
        return tl.where(neg, -t_pos, t_pos)

    # --- P3a: 1-Read H4 Horizontal-Shift NHWC Depthwise 3x3 Conv ---

    @triton.jit
    def _s19_dwconv3x3_h4_fwd_kernel(
        x_ptr,          # [N, H, W, C] contiguous NHWC
        w_ptr,          # [9, C] contiguous
        y_ptr,          # [N, H, W, C] contiguous NHWC
        H, W,
        C: tl.constexpr,
        H_STEP: tl.constexpr,   # 4 -> 6 rows loaded for 4 outputs (1.5x vs 3x!)
        BW: tl.constexpr,       # 16 or 32
        FLIP: tl.constexpr,     # False for fwd, True for dx
    ):
        """1-read `H4` horizontal-shift NHWC `3x3` depthwise conv (`fwd` & `dx`, `0` spills, `0 B` SMEM!)."""
        pid_w = tl.program_id(0).to(tl.int64)
        pid_hb = tl.program_id(1).to(tl.int64)
        n = tl.program_id(2).to(tl.int64)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        h0 = pid_hb * H_STEP
        w0 = pid_w * BW
        c_offs = tl.arange(0, C).to(tl.int64)

        if FLIP:
            w00 = tl.load(w_ptr + 8 * C + c_offs).to(tl.float32)
            w01 = tl.load(w_ptr + 7 * C + c_offs).to(tl.float32)
            w02 = tl.load(w_ptr + 6 * C + c_offs).to(tl.float32)
            w10 = tl.load(w_ptr + 5 * C + c_offs).to(tl.float32)
            w11 = tl.load(w_ptr + 4 * C + c_offs).to(tl.float32)
            w12 = tl.load(w_ptr + 3 * C + c_offs).to(tl.float32)
            w20 = tl.load(w_ptr + 2 * C + c_offs).to(tl.float32)
            w21 = tl.load(w_ptr + 1 * C + c_offs).to(tl.float32)
            w22 = tl.load(w_ptr + 0 * C + c_offs).to(tl.float32)
        else:
            w00 = tl.load(w_ptr + 0 * C + c_offs).to(tl.float32)
            w01 = tl.load(w_ptr + 1 * C + c_offs).to(tl.float32)
            w02 = tl.load(w_ptr + 2 * C + c_offs).to(tl.float32)
            w10 = tl.load(w_ptr + 3 * C + c_offs).to(tl.float32)
            w11 = tl.load(w_ptr + 4 * C + c_offs).to(tl.float32)
            w12 = tl.load(w_ptr + 5 * C + c_offs).to(tl.float32)
            w20 = tl.load(w_ptr + 6 * C + c_offs).to(tl.float32)
            w21 = tl.load(w_ptr + 7 * C + c_offs).to(tl.float32)
            w22 = tl.load(w_ptr + 8 * C + c_offs).to(tl.float32)

        x_n = x_ptr + n * H64 * W64 * C
        y_n = y_ptr + n * H64 * W64 * C

        hm1 = (h0 - 1 >= 0) & (h0 - 1 < H64)
        h_0 = (h0 + 0 >= 0) & (h0 + 0 < H64)
        h_1 = (h0 + 1 >= 0) & (h0 + 1 < H64)
        h_2 = (h0 + 2 >= 0) & (h0 + 2 < H64)
        h_3 = (h0 + 3 >= 0) & (h0 + 3 < H64)
        hp4 = (h0 + 4 >= 0) & (h0 + 4 < H64)

        r_m1 = x_n + tl.maximum(tl.minimum(h0 - 1, H64 - 1), 0) * W64 * C
        r_0  = x_n + tl.maximum(tl.minimum(h0 + 0, H64 - 1), 0) * W64 * C
        r_1  = x_n + tl.maximum(tl.minimum(h0 + 1, H64 - 1), 0) * W64 * C
        r_2  = x_n + tl.maximum(tl.minimum(h0 + 2, H64 - 1), 0) * W64 * C
        r_3  = x_n + tl.maximum(tl.minimum(h0 + 3, H64 - 1), 0) * W64 * C
        r_p4 = x_n + tl.maximum(tl.minimum(h0 + 4, H64 - 1), 0) * W64 * C

        wm1 = (w0 - 1 >= 0) & (w0 - 1 < W64)
        wp0 = tl.maximum(w0 - 1, 0) * C + c_offs
        l_m1 = tl.load(r_m1 + wp0, mask=hm1 & wm1, other=0.0).to(tl.float32)
        l_0  = tl.load(r_0  + wp0, mask=h_0 & wm1, other=0.0).to(tl.float32)
        l_1  = tl.load(r_1  + wp0, mask=h_1 & wm1, other=0.0).to(tl.float32)
        l_2  = tl.load(r_2  + wp0, mask=h_2 & wm1, other=0.0).to(tl.float32)
        l_3  = tl.load(r_3  + wp0, mask=h_3 & wm1, other=0.0).to(tl.float32)
        l_p4 = tl.load(r_p4 + wp0, mask=hp4 & wm1, other=0.0).to(tl.float32)

        w0_ok = w0 < W64
        wp1 = tl.minimum(w0, W64 - 1) * C + c_offs
        c_m1 = tl.load(r_m1 + wp1, mask=hm1 & w0_ok, other=0.0).to(tl.float32)
        c_0  = tl.load(r_0  + wp1, mask=h_0 & w0_ok, other=0.0).to(tl.float32)
        c_1  = tl.load(r_1  + wp1, mask=h_1 & w0_ok, other=0.0).to(tl.float32)
        c_2  = tl.load(r_2  + wp1, mask=h_2 & w0_ok, other=0.0).to(tl.float32)
        c_3  = tl.load(r_3  + wp1, mask=h_3 & w0_ok, other=0.0).to(tl.float32)
        c_p4 = tl.load(r_p4 + wp1, mask=hp4 & w0_ok, other=0.0).to(tl.float32)

        y_0 = y_n + tl.minimum(h0 + 0, H64 - 1) * W64 * C
        y_1 = y_n + tl.minimum(h0 + 1, H64 - 1) * W64 * C
        y_2 = y_n + tl.minimum(h0 + 2, H64 - 1) * W64 * C
        y_3 = y_n + tl.minimum(h0 + 3, H64 - 1) * W64 * C

        for dw in range(0, BW):
            wx = w0 + dw
            wok = wx < W64
            wr = wx + 1
            wrok = wr < W64
            wpr = tl.minimum(wr, W64 - 1) * C + c_offs

            n_m1 = tl.load(r_m1 + wpr, mask=hm1 & wrok, other=0.0).to(tl.float32)
            n_0  = tl.load(r_0  + wpr, mask=h_0 & wrok, other=0.0).to(tl.float32)
            n_1  = tl.load(r_1  + wpr, mask=h_1 & wrok, other=0.0).to(tl.float32)
            n_2  = tl.load(r_2  + wpr, mask=h_2 & wrok, other=0.0).to(tl.float32)
            n_3  = tl.load(r_3  + wpr, mask=h_3 & wrok, other=0.0).to(tl.float32)
            n_p4 = tl.load(r_p4 + wpr, mask=hp4 & wrok, other=0.0).to(tl.float32)

            o0 = w00*l_m1 + w01*c_m1 + w02*n_m1 + w10*l_0 + w11*c_0 + w12*n_0 + w20*l_1 + w21*c_1 + w22*n_1
            o1 = w00*l_0  + w01*c_0  + w02*n_0  + w10*l_1 + w11*c_1 + w12*n_1 + w20*l_2 + w21*c_2 + w22*n_2
            o2 = w00*l_1  + w01*c_1  + w02*n_1  + w10*l_2 + w11*c_2 + w12*n_2 + w20*l_3 + w21*c_3 + w22*n_3
            o3 = w00*l_2  + w01*c_2  + w02*n_2  + w10*l_3 + w11*c_3 + w12*n_3 + w20*l_p4 + w21*c_p4 + w22*n_p4

            wpo = wx * C + c_offs
            if h_0 & wok:
                tl.store(y_0 + wpo, o0)
            if h_1 & wok:
                tl.store(y_1 + wpo, o1)
            if h_2 & wok:
                tl.store(y_2 + wpo, o2)
            if h_3 & wok:
                tl.store(y_3 + wpo, o3)

            l_m1 = c_m1; c_m1 = n_m1
            l_0  = c_0;  c_0  = n_0
            l_1  = c_1;  c_1  = n_1
            l_2  = c_2;  c_2  = n_2
            l_3  = c_3;  c_3  = n_3
            l_p4 = c_p4; c_p4 = n_p4

    @triton.jit
    def _s19_dwconv3x3_dw_hshift_kernel(
        x_ptr,          # [N, H, W, C] contiguous NHWC
        dy_ptr,         # [N, H, W, C] contiguous NHWC
        dw_part_ptr,    # [N * n_hb * n_wb, 9, C] fp32
        H, W,
        C: tl.constexpr,
        H_STEP: tl.constexpr,
        BW: tl.constexpr,
    ):
        """High-occupancy 3D-grid zero-atomic 1-read horizontal-shift depthwise `3x3` wgrad (`0` spills, `0 B` SMEM!)."""
        pid_w = tl.program_id(0).to(tl.int64)
        pid_hb = tl.program_id(1).to(tl.int64)
        n = tl.program_id(2).to(tl.int64)
        n_wb = tl.num_programs(0).to(tl.int64)
        n_hb = tl.num_programs(1).to(tl.int64)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        h0 = pid_hb * H_STEP
        w0 = pid_w * BW
        c_offs = tl.arange(0, C).to(tl.int64)

        x_n = x_ptr + n * H64 * W64 * C
        dy_n = dy_ptr + n * H64 * W64 * C

        a00 = tl.zeros((C,), dtype=tl.float32); a01 = tl.zeros((C,), dtype=tl.float32); a02 = tl.zeros((C,), dtype=tl.float32)
        a10 = tl.zeros((C,), dtype=tl.float32); a11 = tl.zeros((C,), dtype=tl.float32); a12 = tl.zeros((C,), dtype=tl.float32)
        a20 = tl.zeros((C,), dtype=tl.float32); a21 = tl.zeros((C,), dtype=tl.float32); a22 = tl.zeros((C,), dtype=tl.float32)

        for dh in range(0, H_STEP):
            hy = h0 + dh
            if hy < H64:
                hm1 = hy - 1 >= 0
                hp1 = hy + 1 < H64
                rm1 = x_n + tl.maximum(hy - 1, 0) * W64 * C
                r0  = x_n + hy * W64 * C
                rp1 = x_n + tl.minimum(hy + 1, H64 - 1) * W64 * C
                dyr = dy_n + hy * W64 * C

                wm1 = (w0 - 1 >= 0) & (w0 - 1 < W64)
                wp0 = tl.maximum(w0 - 1, 0) * C + c_offs
                l0 = tl.load(rm1 + wp0, mask=hm1 & wm1, other=0.0).to(tl.float32)
                l1 = tl.load(r0  + wp0, mask=wm1, other=0.0).to(tl.float32)
                l2 = tl.load(rp1 + wp0, mask=hp1 & wm1, other=0.0).to(tl.float32)

                w0_ok = w0 < W64
                wp1 = tl.minimum(w0, W64 - 1) * C + c_offs
                c0 = tl.load(rm1 + wp1, mask=hm1 & w0_ok, other=0.0).to(tl.float32)
                c1 = tl.load(r0  + wp1, mask=w0_ok, other=0.0).to(tl.float32)
                c2 = tl.load(rp1 + wp1, mask=hp1 & w0_ok, other=0.0).to(tl.float32)

                for dw in range(0, BW):
                    wx = w0 + dw
                    if wx < W64:
                        wr = wx + 1
                        wrok = wr < W64
                        wpr = tl.minimum(wr, W64 - 1) * C + c_offs
                        n0 = tl.load(rm1 + wpr, mask=hm1 & wrok, other=0.0).to(tl.float32)
                        n1 = tl.load(r0  + wpr, mask=wrok, other=0.0).to(tl.float32)
                        n2 = tl.load(rp1 + wpr, mask=hp1 & wrok, other=0.0).to(tl.float32)
                        g = tl.load(dyr + wx * C + c_offs).to(tl.float32)
                        a00 += g * l0; a01 += g * c0; a02 += g * n0
                        a10 += g * l1; a11 += g * c1; a12 += g * n1
                        a20 += g * l2; a21 += g * c2; a22 += g * n2
                        l0 = c0; c0 = n0
                        l1 = c1; c1 = n1
                        l2 = c2; c2 = n2

        tid = (n * n_hb + pid_hb) * n_wb + pid_w
        base = tid * (9 * C) + c_offs
        tl.store(dw_part_ptr + base + 0 * C, a00)
        tl.store(dw_part_ptr + base + 1 * C, a01)
        tl.store(dw_part_ptr + base + 2 * C, a02)
        tl.store(dw_part_ptr + base + 3 * C, a10)
        tl.store(dw_part_ptr + base + 4 * C, a11)
        tl.store(dw_part_ptr + base + 5 * C, a12)
        tl.store(dw_part_ptr + base + 6 * C, a20)
        tl.store(dw_part_ptr + base + 7 * C, a21)
        tl.store(dw_part_ptr + base + 8 * C, a22)

    # --- P3b: Blackwell Split-N ConvNeXt pw_mlp_resid (`C=64` & `C=128`, `0` spills!) ---

    @triton.jit
    def _s19_pw_mlp_fwd_kernel(
        h_ptr,          # [M, C] contiguous
        x_ptr,          # [M, C] contiguous
        w1_t_ptr,       # [C, C2] contiguous
        w2_t_ptr,       # [C2, C] contiguous
        y_ptr,          # [M, C] contiguous
        M,
        C: tl.constexpr,
        C2: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """High-occupancy non-persistent Blackwell `x + pw2(GELU(pw1(h)))` (`0` spills, `<= 49.2 KiB` SMEM!)."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        m_offs = pid * BM + tl.arange(0, BM).to(tl.int64)
        mm = m_offs < M64
        c_offs = tl.arange(0, C).to(tl.int64)
        h = tl.load(h_ptr + m_offs[:, None] * C + c_offs[None, :], mask=mm[:, None], other=0.0)
        acc = tl.load(x_ptr + m_offs[:, None] * C + c_offs[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        for n0 in tl.static_range(0, C2, BN):
            n_offs = n0 + tl.arange(0, BN).to(tl.int64)
            w1 = tl.load(w1_t_ptr + c_offs[:, None] * C2 + n_offs[None, :])
            w2 = tl.load(w2_t_ptr + n_offs[:, None] * C + c_offs[None, :])
            z = tl.dot(h, w1, input_precision=PREC)
            a = _gelu_fwd_exact_f32(z).to(h.dtype)
            acc = tl.dot(a, w2, acc=acc, input_precision=PREC)
        tl.store(y_ptr + m_offs[:, None] * C + c_offs[None, :], acc, mask=mm[:, None])

    @triton.jit
    def _s19_pw_mlp_bwd_dh_kernel(
        h_ptr,          # [M, C] contiguous
        dy_ptr,         # [M, C] contiguous
        w1_t_ptr,       # [C, C2] contiguous
        w2_t_ptr,       # [C2, C] contiguous
        dh_ptr,         # [M, C] contiguous
        M,
        C: tl.constexpr,
        C2: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """High-occupancy pure `dh` backward (`0` spills, `<= 66.6 KiB` SMEM!)."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        m_offs = pid * BM + tl.arange(0, BM).to(tl.int64)
        mm = m_offs < M64
        c_offs = tl.arange(0, C).to(tl.int64)
        h = tl.load(h_ptr + m_offs[:, None] * C + c_offs[None, :], mask=mm[:, None], other=0.0)
        dy = tl.load(dy_ptr + m_offs[:, None] * C + c_offs[None, :], mask=mm[:, None], other=0.0)
        dh = tl.zeros((BM, C), dtype=tl.float32)
        for n0 in tl.static_range(0, C2, BN):
            n_offs = n0 + tl.arange(0, BN).to(tl.int64)
            w1 = tl.load(w1_t_ptr + c_offs[:, None] * C2 + n_offs[None, :])
            w2 = tl.load(w2_t_ptr + n_offs[:, None] * C + c_offs[None, :])
            z = tl.dot(h, w1, input_precision=PREC)
            _, gp = _gelu_fwd_bwd_exact_f32(z)
            dz = (tl.dot(dy, tl.trans(w2), input_precision=PREC) * gp).to(h.dtype)
            dh = tl.dot(dz, tl.trans(w1), acc=dh, input_precision=PREC)
        tl.store(dh_ptr + m_offs[:, None] * C + c_offs[None, :], dh, mask=mm[:, None])

    @triton.jit
    def _s19_pw_mlp_bwd_dw_splitn_kernel(
        h_ptr,          # [M, C] contiguous
        dy_ptr,         # [M, C] contiguous
        w1_t_ptr,       # [C, C2] contiguous
        w2_t_ptr,       # [C2, C] contiguous
        dw1_part_ptr,   # [n_m_splits, C, C2] fp32
        dw2_part_ptr,   # [n_m_splits, C2, C] fp32
        M, n_m_splits,
        C: tl.constexpr,
        C2: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """2D `(split_m, split_n)` zero-atomic `wgrad`: 1 `BN` slice/CTA -> `0` spills, `<= 65.5 KiB` SMEM!"""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        c_offs = tl.arange(0, C).to(tl.int64)
        n_offs = pid_n * BN + tl.arange(0, BN).to(tl.int64)

        w1 = tl.load(w1_t_ptr + c_offs[:, None] * C2 + n_offs[None, :])
        w2 = tl.load(w2_t_ptr + n_offs[:, None] * C + c_offs[None, :])
        dw1 = tl.zeros((C, BN), dtype=tl.float32)
        dw2 = tl.zeros((BN, C), dtype=tl.float32)

        total_tiles = (M64 + BM - 1) // BM
        tiles_per_s = (total_tiles + n_m_splits - 1) // n_m_splits
        t_start = pid_s * tiles_per_s
        t_end = tl.minimum(t_start + tiles_per_s, total_tiles)
        m_loc = tl.arange(0, BM).to(tl.int64)

        for tid in range(t_start, t_end):
            m_offs = tid * BM + m_loc
            mm = m_offs < M64
            h = tl.load(h_ptr + m_offs[:, None] * C + c_offs[None, :], mask=mm[:, None], other=0.0)
            dy = tl.load(dy_ptr + m_offs[:, None] * C + c_offs[None, :], mask=mm[:, None], other=0.0)
            z = tl.dot(h, w1, input_precision=PREC)
            a_f, gp = _gelu_fwd_bwd_exact_f32(z)
            a = a_f.to(h.dtype)
            dz = (tl.dot(dy, tl.trans(w2), input_precision=PREC) * gp).to(h.dtype)
            dw2 = tl.dot(tl.trans(a), dy, acc=dw2, input_precision=PREC)
            dw1 = tl.dot(tl.trans(h), dz, acc=dw1, input_precision=PREC)

        tl.store(dw1_part_ptr + pid_s * (C * C2) + c_offs[:, None] * C2 + n_offs[None, :], dw1)
        tl.store(dw2_part_ptr + pid_s * (C2 * C) + n_offs[:, None] * C + c_offs[None, :], dw2)


# --- Pillar 3a Custom Ops (`gb300_s19::dwconv3x3_nhwc_{fwd,bwd}`) ---

@torch.library.custom_op("gb300_s19::dwconv3x3_nhwc_fwd", mutates_args=())
def _s19_dwconv3x3_fwd_op(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    N, C, H, W = x.shape
    comp_dt = _resolve_compute_dtype(x)
    is_cl = _is_channels_last_4d(x)
    if N == 0 or H == 0 or W == 0 or C == 0:
        return _empty_like_layout((N, C, H, W), x.device, comp_dt, is_cl)
    if (
        (not x.is_cuda)
        or (not _HAS_TRITON)
        or comp_dt == torch.float64
        or C not in _SUPPORTED_DW3X3_C
        or tuple(weight.shape) != (C, 1, 3, 3)
    ):
        y = dwconv3x3_nhwc_pytorch(x, weight)
        return y.contiguous(memory_format=torch.channels_last) if is_cl else y

    x_in = x if x.dtype == comp_dt else x.to(dtype=comp_dt)
    x_nhwc = _to_nhwc_contig(x_in)
    w9 = weight.reshape(C, 9).T.contiguous()
    y_nhwc = torch.empty((N, H, W, C), device=x.device, dtype=comp_dt)
    BW = 16 if C <= 64 else 32
    nw = 2 if C <= 64 else 4
    _fast_triton_launch(
        _s19_dwconv3x3_h4_fwd_kernel,
        "s19_dw3x3_h4_fwd",
        ("dw3_f", C, BW, nw, comp_dt, w9.dtype),
        (triton.cdiv(W, BW), triton.cdiv(H, 4), N),
        (x_nhwc, w9, y_nhwc, H, W),
        {"C": C, "H_STEP": 4, "BW": BW, "FLIP": False, "num_warps": nw},
        x.device,
    )
    return _from_nhwc_to_layout(y_nhwc, is_cl)


@_s19_dwconv3x3_fwd_op.register_fake
def _s19_dwconv3x3_fwd_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    comp_dt = _resolve_compute_dtype(x)
    return _empty_like_layout(tuple(x.shape), x.device, comp_dt, _is_channels_last_4d(x))


@torch.library.custom_op("gb300_s19::dwconv3x3_nhwc_bwd", mutates_args=())
def _s19_dwconv3x3_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    is_cl = _is_channels_last_4d(x)
    if N == 0 or H == 0 or W == 0 or C == 0:
        dx_e = _empty_like_layout((N, C, H, W), x.device, x.dtype, is_cl) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
        dw_e = torch.zeros_like(weight) if need_dw else torch.empty((0,), device=x.device, dtype=weight.dtype)
        return dx_e, dw_e

    if (
        (not x.is_cuda)
        or (not _HAS_TRITON)
        or x.dtype == torch.float64
        or C not in _SUPPORTED_DW3X3_C
        or tuple(weight.shape) != (C, 1, 3, 3)
    ):
        acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        dx_out = torch.empty((0,), device=x.device, dtype=x.dtype)
        dw_out = torch.empty((0,), device=x.device, dtype=weight.dtype)
        if need_dx:
            dx_out = torch.nn.grad.conv2d_input(
                x.shape, weight.to(dtype=acc_dt), dy.to(dtype=acc_dt), stride=1, padding=1, groups=C
            ).to(dtype=x.dtype)
            dx_out = dx_out.contiguous(memory_format=torch.channels_last) if is_cl else dx_out.contiguous()
        if need_dw:
            dw_raw = torch.nn.grad.conv2d_weight(
                x.to(dtype=acc_dt), weight.shape, dy.to(dtype=acc_dt), stride=1, padding=1, groups=C
            ).to(dtype=weight.dtype)
            dw_out = _match_4d_grad_layout(dw_raw, weight)
        return dx_out, dw_out

    dy_nhwc = _to_nhwc_contig(dy)
    BW = 16 if C <= 64 else 32
    nw = 2 if C <= 64 else 4

    if need_dx:
        w9 = weight.reshape(C, 9).T.contiguous()
        dx_nhwc = torch.empty((N, H, W, C), device=x.device, dtype=x.dtype)
        _fast_triton_launch(
            _s19_dwconv3x3_h4_fwd_kernel,
            "s19_dw3x3_h4_dx",
            ("dw3_dx", C, BW, nw, dy_nhwc.dtype, x.dtype, w9.dtype),
            (triton.cdiv(W, BW), triton.cdiv(H, 4), N),
            (dy_nhwc, w9, dx_nhwc, H, W),
            {"C": C, "H_STEP": 4, "BW": BW, "FLIP": True, "num_warps": nw},
            x.device,
        )
        dx_out = _from_nhwc_to_layout(dx_nhwc, is_cl)
    else:
        dx_out = torch.empty((0,), device=x.device, dtype=x.dtype)

    if need_dw:
        x_nhwc = _to_nhwc_contig(x)
        h_step_dw = 16 if H <= 512 else 32
        bw_dw = 32 if W >= 256 else 16
        nw_dw = 8 if C >= 256 else nw
        n_hb = (H + h_step_dw - 1) // h_step_dw
        n_wb = (W + bw_dw - 1) // bw_dw
        total_tiles = N * n_hb * n_wb
        dw_part = torch.empty((total_tiles, 9, C), device=x.device, dtype=torch.float32)
        _fast_triton_launch(
            _s19_dwconv3x3_dw_hshift_kernel,
            "s19_dw3x3_dw_hshift",
            ("dw3_dw", C, h_step_dw, bw_dw, nw_dw, x_nhwc.dtype, dy_nhwc.dtype),
            (n_wb, n_hb, N),
            (x_nhwc, dy_nhwc, dw_part, H, W),
            {"C": C, "H_STEP": h_step_dw, "BW": bw_dw, "num_warps": nw_dw},
            x.device,
        )
        dw_raw = dw_part.sum(dim=0).T.reshape(C, 1, 3, 3).to(dtype=weight.dtype).contiguous()
        dw_out = _match_4d_grad_layout(dw_raw, weight)
    else:
        dw_out = torch.empty((0,), device=x.device, dtype=weight.dtype)

    return dx_out, dw_out


@_s19_dwconv3x3_bwd_op.register_fake
def _s19_dwconv3x3_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dx = _empty_like_layout(tuple(x.shape), x.device, x.dtype, _is_channels_last_4d(x)) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
    dw = _fake_match_4d_grad_layout(weight) if need_dw else torch.empty((0,), device=x.device, dtype=weight.dtype)
    return dx, dw


def _s19_dwconv3x3_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x, weight = inputs
    ctx.save_for_backward(x, weight)


def _s19_dwconv3x3_backward(ctx: Any, dy: torch.Tensor) -> tuple[Any, Any]:
    x, weight = ctx.saved_tensors
    need_dx = bool(ctx.needs_input_grad[0])
    need_dw = bool(ctx.needs_input_grad[1])
    dx, dw = _s19_dwconv3x3_bwd_op(dy, x, weight, need_dx, need_dw)
    return (dx if need_dx else None), (dw if need_dw else None)


_s19_dwconv3x3_fwd_op.register_autograd(
    _s19_dwconv3x3_backward, setup_context=_s19_dwconv3x3_setup_context
)


def _s19_dwconv3x3_fwd_autocast(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    dt = _resolve_compute_dtype(x)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _s19_dwconv3x3_fwd_op(x if x.dtype == dt else x.to(dtype=dt), weight)


def _s19_dwconv3x3_bwd_autocast(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    need_dx: bool,
    need_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _s19_dwconv3x3_bwd_op(dy, x, weight, need_dx, need_dw)


_S19_AUTOCAST_LIB.impl("dwconv3x3_nhwc_fwd", _s19_dwconv3x3_fwd_autocast, "AutocastCUDA")
_S19_AUTOCAST_LIB.impl("dwconv3x3_nhwc_bwd", _s19_dwconv3x3_bwd_autocast, "AutocastCUDA")


def s19_dwconv3x3_nhwc(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _s19_dwconv3x3_fwd_op(x, weight)


# --- Pillar 3b Custom Ops (`gb300_s19::convnext_pw_mlp_resid_{fwd,bwd}`) ---

@torch.library.custom_op("gb300_s19::convnext_pw_mlp_resid_fwd", mutates_args=())
def _s19_pw_mlp_fwd_op(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    N, C, H, W = h.shape
    C2 = int(w1.shape[0])
    comp_dt = _resolve_compute_dtype(h)
    is_cl = _is_channels_last_4d(h)
    if N == 0 or H == 0 or W == 0 or C == 0 or C2 == 0:
        return _empty_like_layout((N, C, H, W), h.device, comp_dt, is_cl)
    if (
        (not h.is_cuda)
        or (not _HAS_TRITON)
        or comp_dt not in (torch.bfloat16, torch.float16)
        or C not in _SUPPORTED_PW_MLP_C
        or C2 != 2 * C
    ):
        y = convnext_pw_mlp_resid_pytorch(h, x, w1, w2)
        return y.contiguous(memory_format=torch.channels_last) if is_cl else y

    M = N * H * W
    h_2d = _to_nhwc_contig(h if h.dtype == comp_dt else h.to(dtype=comp_dt)).reshape(M, C)
    x_2d = _to_nhwc_contig(x if x.dtype == comp_dt else x.to(dtype=comp_dt)).reshape(M, C)
    w1_t = w1.to(dtype=comp_dt).reshape(C2, C).T.contiguous()
    w2_t = w2.to(dtype=comp_dt).reshape(C, C2).T.contiguous()
    y_nhwc = torch.empty((N, H, W, C), device=h.device, dtype=comp_dt)
    BM = 64
    BN = 64
    ns = 2 if C == 64 else 1
    _fast_triton_launch(
        _s19_pw_mlp_fwd_kernel,
        "s19_pw_mlp_fwd",
        ("pw_f", C, C2, BM, BN, ns, comp_dt),
        (triton.cdiv(M, BM),),
        (h_2d, x_2d, w1_t, w2_t, y_nhwc.reshape(M, C), M),
        {"C": C, "C2": C2, "BM": BM, "BN": BN, "PREC": "tf32", "num_warps": 4, "num_stages": ns},
        h.device,
    )
    return _from_nhwc_to_layout(y_nhwc, is_cl)


@_s19_pw_mlp_fwd_op.register_fake
def _s19_pw_mlp_fwd_fake(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    comp_dt = _resolve_compute_dtype(h)
    return _empty_like_layout(tuple(h.shape), h.device, comp_dt, _is_channels_last_4d(h))


@torch.library.custom_op("gb300_s19::convnext_pw_mlp_resid_bwd", mutates_args=())
def _s19_pw_mlp_bwd_op(
    dy: torch.Tensor,
    h: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    need_dh: bool,
    need_dw1: bool,
    need_dw2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = h.shape
    C2 = int(w1.shape[0])
    is_cl = _is_channels_last_4d(h)
    if N == 0 or H == 0 or W == 0 or C == 0 or C2 == 0:
        dh_e = _empty_like_layout((N, C, H, W), h.device, h.dtype, is_cl) if need_dh else torch.empty((0,), device=h.device, dtype=h.dtype)
        dw1_e = torch.zeros_like(w1) if need_dw1 else torch.empty((0,), device=h.device, dtype=w1.dtype)
        dw2_e = torch.zeros_like(w2) if need_dw2 else torch.empty((0,), device=h.device, dtype=w2.dtype)
        return dh_e, dw1_e, dw2_e

    comp_dt = dy.dtype
    if (
        (not h.is_cuda)
        or (not _HAS_TRITON)
        or comp_dt not in (torch.bfloat16, torch.float16)
        or C not in _SUPPORTED_PW_MLP_C
        or C2 != 2 * C
    ):
        acc_dt = torch.float64 if h.dtype == torch.float64 else torch.float32
        M = N * H * W
        h_2d = _to_nhwc_contig(h).reshape(M, C).to(dtype=acc_dt)
        dy_2d = _to_nhwc_contig(dy).reshape(M, C).to(dtype=acc_dt)
        w1_2d = w1.reshape(C2, C).to(dtype=acc_dt)
        w2_2d = w2.reshape(C, C2).to(dtype=acc_dt)
        z = h_2d @ w1_2d.T
        a = F.gelu(z, approximate="none")
        cdf = 0.5 * (1.0 + torch.erf(z * 0.7071067811865475))
        pdf = 0.3989422804014327 * torch.exp(-0.5 * z * z)
        gp = cdf + z * pdf
        dz = (dy_2d @ w2_2d) * gp
        if need_dh:
            dh_nhwc = (dz @ w1_2d).reshape(N, H, W, C).to(dtype=h.dtype)
            dh_out = _from_nhwc_to_layout(dh_nhwc, is_cl)
        else:
            dh_out = torch.empty((0,), device=h.device, dtype=h.dtype)
        if need_dw1:
            dw1_raw = (dz.T @ h_2d).reshape(C2, C, 1, 1).to(dtype=w1.dtype)
            dw1_out = _match_4d_grad_layout(dw1_raw, w1)
        else:
            dw1_out = torch.empty((0,), device=h.device, dtype=w1.dtype)
        if need_dw2:
            dw2_raw = (dy_2d.T @ a).reshape(C, C2, 1, 1).to(dtype=w2.dtype)
            dw2_out = _match_4d_grad_layout(dw2_raw, w2)
        else:
            dw2_out = torch.empty((0,), device=h.device, dtype=w2.dtype)
        return dh_out, dw1_out, dw2_out

    M = N * H * W
    h_2d = _to_nhwc_contig(h if h.dtype == comp_dt else h.to(dtype=comp_dt)).reshape(M, C)
    dy_2d = _to_nhwc_contig(dy).reshape(M, C)
    w1_t = w1.to(dtype=comp_dt).reshape(C2, C).T.contiguous()
    w2_t = w2.to(dtype=comp_dt).reshape(C, C2).T.contiguous()
    BM = 64
    BN = 64
    ns = 2 if C == 64 else 1

    if need_dh:
        dh_nhwc = torch.empty((N, H, W, C), device=h.device, dtype=h.dtype)
        _fast_triton_launch(
            _s19_pw_mlp_bwd_dh_kernel,
            "s19_pw_mlp_bwd_dh",
            ("pw_dh", C, C2, BM, BN, ns, comp_dt, h.dtype),
            (triton.cdiv(M, BM),),
            (h_2d, dy_2d, w1_t, w2_t, dh_nhwc.reshape(M, C), M),
            {"C": C, "C2": C2, "BM": BM, "BN": BN, "PREC": "tf32", "num_warps": 4, "num_stages": ns},
            h.device,
        )
        dh_out = _from_nhwc_to_layout(dh_nhwc, is_cl)
    else:
        dh_out = torch.empty((0,), device=h.device, dtype=h.dtype)

    if need_dw1 or need_dw2:
        total_tiles = (M + BM - 1) // BM
        target_splits = 148 if C == 64 else 74
        n_m_splits = min(target_splits, max(1, total_tiles))
        dw1_p = torch.empty((n_m_splits, C, C2), device=h.device, dtype=torch.float32)
        dw2_p = torch.empty((n_m_splits, C2, C), device=h.device, dtype=torch.float32)
        _fast_triton_launch(
            _s19_pw_mlp_bwd_dw_splitn_kernel,
            "s19_pw_mlp_bwd_dw",
            ("pw_dw", C, C2, BM, BN, ns, comp_dt),
            (n_m_splits, C2 // BN),
            (h_2d, dy_2d, w1_t, w2_t, dw1_p, dw2_p, M, n_m_splits),
            {"C": C, "C2": C2, "BM": BM, "BN": BN, "PREC": "tf32", "num_warps": 4, "num_stages": ns},
            h.device,
        )
        if need_dw1:
            dw1_raw = dw1_p.sum(dim=0).T.reshape(C2, C, 1, 1).to(dtype=w1.dtype).contiguous()
            dw1_out = _match_4d_grad_layout(dw1_raw, w1)
        else:
            dw1_out = torch.empty((0,), device=h.device, dtype=w1.dtype)
        if need_dw2:
            dw2_raw = dw2_p.sum(dim=0).T.reshape(C, C2, 1, 1).to(dtype=w2.dtype).contiguous()
            dw2_out = _match_4d_grad_layout(dw2_raw, w2)
        else:
            dw2_out = torch.empty((0,), device=h.device, dtype=w2.dtype)
    else:
        dw1_out = torch.empty((0,), device=h.device, dtype=w1.dtype)
        dw2_out = torch.empty((0,), device=h.device, dtype=w2.dtype)

    return dh_out, dw1_out, dw2_out


@_s19_pw_mlp_bwd_op.register_fake
def _s19_pw_mlp_bwd_fake(
    dy: torch.Tensor,
    h: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    need_dh: bool,
    need_dw1: bool,
    need_dw2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dh = _empty_like_layout(tuple(h.shape), h.device, h.dtype, _is_channels_last_4d(h)) if need_dh else torch.empty((0,), device=h.device, dtype=h.dtype)
    dw1 = _fake_match_4d_grad_layout(w1) if need_dw1 else torch.empty((0,), device=h.device, dtype=w1.dtype)
    dw2 = _fake_match_4d_grad_layout(w2) if need_dw2 else torch.empty((0,), device=h.device, dtype=w2.dtype)
    return dh, dw1, dw2


def _s19_pw_mlp_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    h, x, w1, w2 = inputs
    ctx.save_for_backward(h, w1, w2)
    ctx.x_dtype = x.dtype
    ctx.x_is_cl = _is_channels_last_4d(x)


def _s19_pw_mlp_backward(ctx: Any, dy: torch.Tensor) -> tuple[Any, Any, Any, Any]:
    h, w1, w2 = ctx.saved_tensors
    need_dh = bool(ctx.needs_input_grad[0])
    need_dx = bool(ctx.needs_input_grad[1])
    need_dw1 = bool(ctx.needs_input_grad[2])
    need_dw2 = bool(ctx.needs_input_grad[3])
    dh, dw1, dw2 = _s19_pw_mlp_bwd_op(dy, h, w1, w2, need_dh, need_dw1, need_dw2)
    dx = None
    if need_dx:
        dx = dy if dy.dtype == ctx.x_dtype else dy.to(dtype=ctx.x_dtype)
        if ctx.x_is_cl and not _is_channels_last_4d(dx):
            dx = dx.contiguous(memory_format=torch.channels_last)
        elif (not ctx.x_is_cl) and not dx.is_contiguous():
            dx = dx.contiguous()
    return (dh if need_dh else None), dx, (dw1 if need_dw1 else None), (dw2 if need_dw2 else None)


_s19_pw_mlp_fwd_op.register_autograd(
    _s19_pw_mlp_backward, setup_context=_s19_pw_mlp_setup_context
)


def _s19_pw_mlp_fwd_autocast(h: torch.Tensor, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    dt = _resolve_compute_dtype(h)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _s19_pw_mlp_fwd_op(
            h if h.dtype == dt else h.to(dtype=dt),
            x if x.dtype == dt else x.to(dtype=dt),
            w1,
            w2,
        )


def _s19_pw_mlp_bwd_autocast(
    dy: torch.Tensor,
    h: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    need_dh: bool,
    need_dw1: bool,
    need_dw2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _s19_pw_mlp_bwd_op(dy, h, w1, w2, need_dh, need_dw1, need_dw2)


_S19_AUTOCAST_LIB.impl("convnext_pw_mlp_resid_fwd", _s19_pw_mlp_fwd_autocast, "AutocastCUDA")
_S19_AUTOCAST_LIB.impl("convnext_pw_mlp_resid_bwd", _s19_pw_mlp_bwd_autocast, "AutocastCUDA")


def s19_convnext_pw_mlp_resid(
    h: torch.Tensor, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> torch.Tensor:
    return _s19_pw_mlp_fwd_op(h, x, w1, w2)


# =============================================================================
# 5. Pillar 4 (`S19-P4`): Fast-Erf `constexpr-C` NHWC `GroupNorm (+ GELU)` + Fused `Add2`
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _s19_gn_stats_add2_pass1_kernel(
        a_ptr,          # [N, HW, C] contiguous NHWC
        b_ptr,          # [N, HW, C] contiguous NHWC
        h_out_ptr,      # [N, HW, C] contiguous NHWC (stores h = a + b ONCE -> 0 extra add launch!)
        part_cnt_ptr,   # [N, SPLIT_HW] FP32
        part_mean_ptr,  # [N, SPLIT_HW, C] FP32
        part_m2_ptr,    # [N, SPLIT_HW, C] FP32
        HW,
        C: tl.constexpr,
        SPLIT_HW: tl.constexpr,
        BLOCK_HW: tl.constexpr,
    ):
        """Fused `h = a + b` + overflow-proof median-of-3 shifted GN stats pass 1 (`0` spills, `<= 16 KiB`!)."""
        pid_s = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        HW64 = tl.full((), HW, tl.int64)

        a_n = a_ptr + n * HW64 * C
        b_n = b_ptr + n * HW64 * C
        h_n = h_out_ptr + n * HW64 * C
        c_offs = tl.arange(0, C)

        total_tiles = tl.cdiv(HW, BLOCK_HW)
        tiles_per_s = tl.cdiv(total_tiles, SPLIT_HW)
        t_start = pid_s * tiles_per_s
        t_end = tl.minimum(t_start + tiles_per_s, total_tiles)

        hw_start = t_start * BLOCK_HW
        hw_end_excl = tl.minimum(t_end * BLOCK_HW, HW)
        cnt_i = tl.maximum(hw_end_excl - hw_start, 0)
        cnt = cnt_i.to(tl.float32)

        ns_idx = n * SPLIT_HW + pid_s.to(tl.int64)
        tl.store(part_cnt_ptr + ns_idx, cnt)

        if cnt_i > 0:
            out_ty = h_out_ptr.dtype.element_ty
            p0 = tl.full((), hw_start, tl.int64)
            p2 = tl.full((), hw_end_excl - 1, tl.int64)
            p1 = (p0 + p2) >> 1
            s0 = (tl.load(a_n + p0 * C + c_offs).to(tl.float32) + tl.load(b_n + p0 * C + c_offs).to(tl.float32)).to(out_ty).to(tl.float32)
            s1 = (tl.load(a_n + p1 * C + c_offs).to(tl.float32) + tl.load(b_n + p1 * C + c_offs).to(tl.float32)).to(out_ty).to(tl.float32)
            s2 = (tl.load(a_n + p2 * C + c_offs).to(tl.float32) + tl.load(b_n + p2 * C + c_offs).to(tl.float32)).to(out_ty).to(tl.float32)
            shift_c = tl.maximum(tl.minimum(s0, s1), tl.minimum(tl.maximum(s0, s1), s2))

            sum_tile = tl.zeros((BLOCK_HW, C), dtype=tl.float32)
            sq_tile = tl.zeros((BLOCK_HW, C), dtype=tl.float32)
            hw_r = tl.arange(0, BLOCK_HW)

            full_end = tl.maximum(t_start, tl.minimum(t_end, HW // BLOCK_HW))
            for ti in range(t_start, full_end):
                hw_offs = ti * BLOCK_HW + hw_r
                offs = hw_offs[:, None].to(tl.int64) * C + c_offs[None, :]
                h_val = (tl.load(a_n + offs).to(tl.float32) + tl.load(b_n + offs).to(tl.float32)).to(out_ty)
                tl.store(h_n + offs, h_val)
                # Compute stats on exact stored `h_val` so pass2 & backward share bit-identical `x_hat` statistics.
                xf = h_val.to(tl.float32)
                d = xf - shift_c[None, :]
                sum_tile += d
                sq_tile += d * d

            for ti in range(full_end, t_end):
                hw_offs = ti * BLOCK_HW + hw_r
                hm = hw_offs < HW
                offs = hw_offs[:, None].to(tl.int64) * C + c_offs[None, :]
                h_val = (tl.load(a_n + offs, mask=hm[:, None], other=0.0).to(tl.float32) + tl.load(b_n + offs, mask=hm[:, None], other=0.0).to(tl.float32)).to(out_ty)
                tl.store(h_n + offs, h_val, mask=hm[:, None])
                xf = h_val.to(tl.float32)
                d = tl.where(hm[:, None], xf - shift_c[None, :], 0.0)
                sum_tile += d
                sq_tile += d * d

            s1_sum = tl.sum(sum_tile, axis=0)
            s2_sum = tl.sum(sq_tile, axis=0)
            mean_s = s1_sum / cnt
            m2_c = tl.maximum(s2_sum - s1_sum * mean_s, 0.0)
            mean_c = shift_c + mean_s
        else:
            mean_c = tl.zeros((C,), dtype=tl.float32)
            m2_c = tl.zeros((C,), dtype=tl.float32)

        out_base = ns_idx * C + c_offs.to(tl.int64)
        tl.store(part_mean_ptr + out_base, mean_c)
        tl.store(part_m2_ptr + out_base, m2_c)

    @triton.jit
    def _s19_gn_fwd_pass2_vec_kernel(
        x_ptr,          # [N, HW, C] contiguous NHWC
        w_ptr,          # [C]
        b_ptr,          # [C]
        mean_ptr,       # [N, G] FP32
        rstd_ptr,       # [N, G] FP32
        y_ptr,          # [N, HW, C] contiguous NHWC
        HW,
        C: tl.constexpr,
        G: tl.constexpr,
        C_PER_G: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        TILES_PER_CTA: tl.constexpr,
    ):
        """Constexpr-C 128-bit vectorized + fast A&S minimax `exp2` erf GroupNorm+GELU pass 2 (`1.40x`!)."""
        pid_blk = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        HW64 = tl.full((), HW, tl.int64)

        c_offs = tl.arange(0, C)
        g_offs = (c_offs // C_PER_G).to(tl.int64)
        mean_c = tl.load(mean_ptr + n * G + g_offs)
        rstd_c = tl.load(rstd_ptr + n * G + g_offs)
        scale_c = rstd_c * tl.load(w_ptr + c_offs).to(tl.float32) if HAS_WEIGHT else rstd_c
        if HAS_BIAS:
            b_c = tl.load(b_ptr + c_offs).to(tl.float32)

        x_n = x_ptr + n * HW64 * C
        y_n = y_ptr + n * HW64 * C
        hw_r = tl.arange(0, BLOCK_HW)
        base_tile = pid_blk * TILES_PER_CTA

        for dt in range(0, TILES_PER_CTA):
            hw_offs = (base_tile + dt) * BLOCK_HW + hw_r
            hm = hw_offs < HW
            offs = hw_offs[:, None].to(tl.int64) * C + c_offs[None, :]
            xf = tl.load(x_n + offs, mask=hm[:, None], other=0.0).to(tl.float32)
            z = (xf - mean_c[None, :]) * scale_c[None, :]
            if HAS_BIAS:
                z = z + b_c[None, :]
            if GELU_MODE == 1:
                y = _gelu_fwd_exact_f32(z)
            elif GELU_MODE == 2:
                u = 0.7978845608028654 * (z + 0.044715 * z * z * z)
                y = 0.5 * z * (1.0 + _s19_stable_tanh(u))
            else:
                y = z
            tl.store(y_n + offs, y, mask=hm[:, None])

    @triton.jit
    def _s19_gn_bwd_pass1_vec_kernel(
        dy_ptr,         # [N, HW, C]
        x_ptr,          # [N, HW, C]
        w_ptr,          # [C]
        b_ptr,          # [C]
        mean_ptr,       # [N, G] FP32
        rstd_ptr,       # [N, G] FP32
        part_ds_ptr,    # [N, SPLIT_HW, C] FP32
        part_db_ptr,    # [N, SPLIT_HW, C] FP32
        dz_out_ptr,     # [N, HW, C]
        HW,
        C: tl.constexpr,
        G: tl.constexpr,
        C_PER_G: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        STORE_DZ: tl.constexpr,
        SPLIT_HW: tl.constexpr,
        BLOCK_HW: tl.constexpr,
    ):
        """Constexpr-C 128-bit vectorized + fast A&S minimax `exp2` erf GroupNorm+GELU bwd pass 1 (`1.96x`!)."""
        pid_s = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        HW64 = tl.full((), HW, tl.int64)

        c_offs = tl.arange(0, C)
        g_offs = (c_offs // C_PER_G).to(tl.int64)
        mean_c = tl.load(mean_ptr + n * G + g_offs)
        rstd_c = tl.load(rstd_ptr + n * G + g_offs)
        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(b_ptr + c_offs).to(tl.float32)

        total_tiles = tl.cdiv(HW, BLOCK_HW)
        tiles_per_s = tl.cdiv(total_tiles, SPLIT_HW)
        t_start = pid_s * tiles_per_s
        t_end = tl.minimum(t_start + tiles_per_s, total_tiles)

        ds_tile = tl.zeros((BLOCK_HW, C), dtype=tl.float32)
        db_tile = tl.zeros((BLOCK_HW, C), dtype=tl.float32)
        x_n = x_ptr + n * HW64 * C
        dy_n = dy_ptr + n * HW64 * C
        dz_n = dz_out_ptr + n * HW64 * C
        hw_r = tl.arange(0, BLOCK_HW)

        full_end = tl.maximum(t_start, tl.minimum(t_end, HW // BLOCK_HW))
        for ti in range(t_start, full_end):
            hw_offs = ti * BLOCK_HW + hw_r
            offs = hw_offs[:, None].to(tl.int64) * C + c_offs[None, :]
            xf = tl.load(x_n + offs).to(tl.float32)
            dyf = tl.load(dy_n + offs).to(tl.float32)
            x_hat = (xf - mean_c[None, :]) * rstd_c[None, :]
            if GELU_MODE != 0:
                z = x_hat * w_c[None, :] if HAS_WEIGHT else x_hat
                if HAS_BIAS:
                    z = z + b_c[None, :]
                if GELU_MODE == 1:
                    _, gp = _gelu_fwd_bwd_exact_f32(z)
                    dz = dyf * gp
                else:
                    k0 = 0.7978845608028654
                    k1 = 0.044715
                    z2 = z * z
                    u = k0 * (z + k1 * z * z2)
                    t = _s19_stable_tanh(u)
                    dz = dyf * (0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2))
                # Round to storage dtype BEFORE reducing so Pass 2 is self-consistent (#933-7) and `dW/dB`
                # do not depend on whether `dx` is requested (#1054).
                dz = dz.to(dz_out_ptr.dtype.element_ty).to(tl.float32)
                if STORE_DZ:
                    tl.store(dz_n + offs, dz)
            else:
                dz = dyf
            ds_tile += dz * x_hat
            db_tile += dz

        for ti in range(full_end, t_end):
            hw_offs = ti * BLOCK_HW + hw_r
            hm = hw_offs < HW
            offs = hw_offs[:, None].to(tl.int64) * C + c_offs[None, :]
            xf = tl.load(x_n + offs, mask=hm[:, None], other=0.0).to(tl.float32)
            dyf = tl.load(dy_n + offs, mask=hm[:, None], other=0.0).to(tl.float32)
            x_hat = (xf - mean_c[None, :]) * rstd_c[None, :]
            if GELU_MODE != 0:
                z = x_hat * w_c[None, :] if HAS_WEIGHT else x_hat
                if HAS_BIAS:
                    z = z + b_c[None, :]
                if GELU_MODE == 1:
                    _, gp = _gelu_fwd_bwd_exact_f32(z)
                    dz = dyf * gp
                else:
                    k0 = 0.7978845608028654
                    k1 = 0.044715
                    z2 = z * z
                    u = k0 * (z + k1 * z * z2)
                    t = _s19_stable_tanh(u)
                    dz = dyf * (0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2))
                dz = dz.to(dz_out_ptr.dtype.element_ty).to(tl.float32)
                if STORE_DZ:
                    tl.store(dz_n + offs, dz, mask=hm[:, None])
            else:
                dz = dyf
            dz = tl.where(hm[:, None], dz, 0.0)
            ds_tile += dz * x_hat
            db_tile += dz

        out_base = (n * SPLIT_HW + pid_s.to(tl.int64)) * C + c_offs.to(tl.int64)
        tl.store(part_ds_ptr + out_base, tl.sum(ds_tile, axis=0))
        tl.store(part_db_ptr + out_base, tl.sum(db_tile, axis=0))

    @triton.jit
    def _s19_gn_bwd_pass2_vec_kernel(
        dz_ptr,         # [N, HW, C]
        x_ptr,          # [N, HW, C]
        w_ptr,          # [C]
        mean_ptr,       # [N, G] FP32
        rstd_ptr,       # [N, G] FP32
        c1_ptr,         # [N, G] FP32
        c2_ptr,         # [N, G] FP32
        dx_ptr,         # [N, HW, C]
        HW,
        C: tl.constexpr,
        G: tl.constexpr,
        C_PER_G: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        TILES_PER_CTA: tl.constexpr,
    ):
        """`dx = (dz * w - c2) * rstd + (x - mean) * b_c` with constexpr-C 128-bit vec (`0` spills, `0 B` SMEM!)."""
        pid_blk = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        HW64 = tl.full((), HW, tl.int64)

        c_offs = tl.arange(0, C)
        g_offs = (c_offs // C_PER_G).to(tl.int64)
        mean_c = tl.load(mean_ptr + n * G + g_offs)
        rstd_c = tl.load(rstd_ptr + n * G + g_offs)
        c1_c = tl.load(c1_ptr + n * G + g_offs)
        c2_c = tl.load(c2_ptr + n * G + g_offs)
        w_c = tl.load(w_ptr + c_offs).to(tl.float32) if HAS_WEIGHT else tl.full((C,), 1.0, tl.float32)
        b_c = -c1_c * rstd_c * rstd_c

        x_n = x_ptr + n * HW64 * C
        dz_n = dz_ptr + n * HW64 * C
        dx_n = dx_ptr + n * HW64 * C
        hw_r = tl.arange(0, BLOCK_HW)
        base_tile = pid_blk * TILES_PER_CTA

        for dt in range(0, TILES_PER_CTA):
            hw_offs = (base_tile + dt) * BLOCK_HW + hw_r
            hm = hw_offs < HW
            offs = hw_offs[:, None].to(tl.int64) * C + c_offs[None, :]
            xf = tl.load(x_n + offs, mask=hm[:, None], other=0.0).to(tl.float32)
            dzf = tl.load(dz_n + offs, mask=hm[:, None], other=0.0).to(tl.float32)
            # Subtract mean_c BEFORE scaling to avoid catastrophic cancellation at high DC offsets!
            # `(dz * w - c2)` first: with `c2` the exact group mean this cancels to an exact 0 on constant
            # groups regardless of FMA contraction (#933-7).
            dx = (libdevice.mul_rn(dzf, w_c[None, :]) - c2_c[None, :]) * rstd_c[None, :] + (xf - mean_c[None, :]) * b_c[None, :]
            tl.store(dx_n + offs, dx, mask=hm[:, None])


def _s19_choose_gn_tile(HW: int, C: int) -> tuple[int, int, int, int]:
    """Blackwell high-occupancy GroupNorm schedule (`BLOCK_HW=32/16`, pow2 `SPLIT_HW<=64`, `TILES_PER_CTA<=8`)."""
    block_hw = 32 if C <= 64 else 16
    total_tiles = (HW + block_hw - 1) // block_hw
    if total_tiles >= 1024:
        target_sp = 64
    elif total_tiles >= 256:
        target_sp = 32
    elif total_tiles >= 64:
        target_sp = 16
    elif total_tiles >= 16:
        target_sp = 8
    elif total_tiles >= 4:
        target_sp = 4
    else:
        target_sp = 1
    split_hw = 1
    while split_hw * 2 <= min(target_sp, max(1, total_tiles)):
        split_hw *= 2
    tpc = 8 if total_tiles >= 512 else (4 if total_tiles >= 64 else 1)
    nw = 4 if C <= 128 else 8
    return block_hw, split_hw, tpc, nw


def _s19_gn_fwd_pytorch_with_stats(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    G: int,
    eps: float,
    gelu_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    out_dt = _resolve_compute_dtype(x)
    acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    is_cl = _is_channels_last_4d(x)
    xf = x.to(dtype=acc_dt)
    xg = xf.reshape(N, G, C // G, H, W)
    mean = xg.mean(dim=(2, 3, 4))
    var = xg.var(dim=(2, 3, 4), unbiased=False)
    rstd = torch.rsqrt(var + float(eps))
    x_hat = ((xg - mean[:, :, None, None, None]) * rstd[:, :, None, None, None]).reshape(N, C, H, W)
    z = x_hat
    if weight is not None:
        z = z * weight.to(dtype=acc_dt).reshape(1, C, 1, 1)
    if bias is not None:
        z = z + bias.to(dtype=acc_dt).reshape(1, C, 1, 1)
    if gelu_mode == _GELU_EXACT:
        y = F.gelu(z, approximate="none")
    elif gelu_mode == _GELU_TANH:
        y = F.gelu(z, approximate="tanh")
    else:
        y = z
    y_out = y.to(dtype=out_dt)
    if is_cl:
        y_out = y_out.contiguous(memory_format=torch.channels_last)
    return y_out, mean.to(dtype=torch.float32).contiguous(), rstd.to(dtype=torch.float32).contiguous()


def _s19_gn_bwd_pytorch(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    G: int,
    eps: float,
    gelu_mode: int,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    is_cl = _is_channels_last_4d(x)
    xf = x.to(dtype=acc_dt)
    dyf = dy.to(dtype=acc_dt)
    xg = xf.reshape(N, G, C // G, H, W)
    if acc_dt == torch.float64:
        m_acc = xg.mean(dim=(2, 3, 4))
        v_acc = xg.var(dim=(2, 3, 4), unbiased=False)
        r_acc = torch.rsqrt(v_acc + float(eps))
    else:
        m_acc = mean.to(dtype=acc_dt)
        r_acc = rstd.to(dtype=acc_dt)
    x_hat = ((xg - m_acc[:, :, None, None, None]) * r_acc[:, :, None, None, None]).reshape(N, C, H, W)
    if gelu_mode != _GELU_NONE:
        z = x_hat
        if weight is not None:
            z = z * weight.to(dtype=acc_dt).reshape(1, C, 1, 1)
        if bias is not None:
            z = z + bias.to(dtype=acc_dt).reshape(1, C, 1, 1)
        if gelu_mode == _GELU_EXACT:
            cdf = 0.5 * (1.0 + torch.erf(z * 0.7071067811865475))
            pdf = 0.3989422804014327 * torch.exp(-0.5 * z * z)
            dz = dyf * (cdf + z * pdf)
        else:
            k0 = math.sqrt(2.0 / math.pi)
            k1 = 0.044715
            z2 = z * z
            t = torch.tanh(k0 * (z + k1 * z * z2))
            dz = dyf * (0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2))
        # Match the Triton path: round `dz` to the activation dtype before any reduction (#933-7, #1148).
        dz = dz.to(dtype=x.dtype).to(dtype=acc_dt)
    else:
        dz = dyf
    if need_dx:
        dx_hat = dz * weight.to(dtype=acc_dt).reshape(1, C, 1, 1) if weight is not None else dz
        dx_hat_g = dx_hat.reshape(N, G, C // G, H, W)
        x_hat_g = x_hat.reshape(N, G, C // G, H, W)
        c1 = (dx_hat_g * x_hat_g).mean(dim=(2, 3, 4), keepdim=True)
        c2 = dx_hat_g.mean(dim=(2, 3, 4), keepdim=True)
        dx_out = ((dx_hat_g - x_hat_g * c1 - c2) * r_acc[:, :, None, None, None]).reshape(N, C, H, W).to(dtype=x.dtype)
        dx_out = dx_out.contiguous(memory_format=torch.channels_last) if is_cl else dx_out.contiguous()
    else:
        dx_out = torch.empty((0,), device=x.device, dtype=x.dtype)
    dw_out = (dz * x_hat).sum(dim=(0, 2, 3)).to(dtype=weight.dtype).contiguous() if (weight is not None and need_dw) else torch.empty((0,), device=x.device, dtype=x.dtype)
    db_out = dz.sum(dim=(0, 2, 3)).to(dtype=bias.dtype).contiguous() if (bias is not None and need_db) else torch.empty((0,), device=x.device, dtype=x.dtype)
    return dx_out, dw_out, db_out


def _s19_gn_fwd_core(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    G = int(num_groups)
    HW = H * W
    out_dt = _resolve_compute_dtype(x)
    is_cl = _is_channels_last_4d(x)
    if N == 0 or HW == 0 or C == 0:
        return (
            _empty_like_layout((N, C, H, W), x.device, out_dt, is_cl),
            torch.empty((N, G), device=x.device, dtype=torch.float32),
            torch.empty((N, G), device=x.device, dtype=torch.float32),
        )
    if (
        (not x.is_cuda)
        or (not _HAS_TRITON)
        or out_dt == torch.float64
        or C not in _SUPPORTED_FAST_GN_C
        or (C % G) != 0
    ):
        return _s19_gn_fwd_pytorch_with_stats(x, weight, bias, G, eps, gelu_mode)

    dev = x.device
    stream_h = torch.cuda.current_stream(dev).cuda_stream
    x_in = x if x.dtype == out_dt else x.to(dtype=out_dt)
    x_nhwc = _to_nhwc_contig(x_in)
    c_per_g = C // G
    block_hw, split_hw, tpc, nw = _s19_choose_gn_tile(HW, C)
    cpg_tile = min(32, 1 << (max(1, c_per_g) - 1).bit_length())

    part_cnt = torch.empty((N, split_hw), device=dev, dtype=torch.float32)
    part_mean = torch.empty((N, split_hw, C), device=dev, dtype=torch.float32)
    part_m2 = torch.empty((N, split_hw, C), device=dev, dtype=torch.float32)
    mean_out = torch.empty((N, G), device=dev, dtype=torch.float32)
    rstd_out = torch.empty((N, G), device=dev, dtype=torch.float32)

    block_c_p1 = 128 if C > 128 else C
    nw_p1 = 4
    gz_p1 = C // block_c_p1
    k_p1 = ("gn_sp1", split_hw, block_hw, block_c_p1, nw_p1, out_dt)
    a_p1 = (x_nhwc, part_cnt, part_mean, part_m2, HW, C)
    if not _try_fast_run(k_p1, split_hw, N, gz_p1, stream_h, a_p1):
        _fast_triton_launch(
            _get_s17()._s17_gn_stats_pass1_kernel,
            "s19_gn_stats_p1",
            k_p1,
            (split_hw, N, gz_p1),
            a_p1,
            {"SPLIT_HW": split_hw, "BLOCK_HW": block_hw, "BLOCK_C": block_c_p1, "num_warps": nw_p1},
            dev,
            stream_h,
        )

    k_sm = ("gn_sm", c_per_g, split_hw, cpg_tile)
    a_sm = (part_cnt, part_mean, part_m2, mean_out, rstd_out, C, G, float(eps))
    if not _try_fast_run(k_sm, N, G, 1, stream_h, a_sm):
        _fast_triton_launch(
            _get_s17()._s17_gn_stats_merge_vec_kernel,
            "s19_gn_stats_merge",
            k_sm,
            (N, G),
            a_sm,
            {"C_PER_G": c_per_g, "SPLIT_HW": split_hw, "CPG_TILE": cpg_tile, "num_warps": 4},
            dev,
            stream_h,
        )

    has_w = weight is not None
    has_b = bias is not None
    w_t = weight.contiguous() if has_w else mean_out
    b_t = bias.contiguous() if has_b else mean_out
    y_nhwc = torch.empty((N, H, W, C), device=dev, dtype=out_dt)
    n_blk = (((HW + block_hw - 1) // block_hw) + tpc - 1) // tpc
    k_fp2 = ("gn_fp2", C, G, has_w, has_b, gelu_mode, block_hw, tpc, nw, out_dt, w_t.dtype, b_t.dtype)
    a_fp2 = (x_nhwc, w_t, b_t, mean_out, rstd_out, y_nhwc, HW)
    if not _try_fast_run(k_fp2, n_blk, N, 1, stream_h, a_fp2):
        _fast_triton_launch(
            _s19_gn_fwd_pass2_vec_kernel,
            "s19_gn_fwd_p2_vec",
            k_fp2,
            (n_blk, N),
            a_fp2,
            {
                "C": C, "G": G, "C_PER_G": c_per_g, "HAS_WEIGHT": has_w, "HAS_BIAS": has_b,
                "GELU_MODE": gelu_mode, "BLOCK_HW": block_hw, "TILES_PER_CTA": tpc, "num_warps": nw,
            },
            dev,
            stream_h,
        )
    return _from_nhwc_to_layout(y_nhwc, is_cl), mean_out, rstd_out


def _s19_gn_bwd_core(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    G = int(num_groups)
    HW = H * W
    is_cl = _is_channels_last_4d(x)
    if N == 0 or HW == 0 or C == 0:
        return (
            _empty_like_layout((N, C, H, W), x.device, x.dtype, is_cl) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype),
            torch.zeros_like(weight) if (weight is not None and need_dw) else torch.empty((0,), device=x.device, dtype=x.dtype),
            torch.zeros_like(bias) if (bias is not None and need_db) else torch.empty((0,), device=x.device, dtype=x.dtype),
        )
    if (
        (not x.is_cuda)
        or (not _HAS_TRITON)
        or x.dtype == torch.float64
        or C not in _SUPPORTED_FAST_GN_C
        or (C % G) != 0
    ):
        return _s19_gn_bwd_pytorch(dy, x, weight, bias, mean, rstd, G, eps, gelu_mode, need_dx, need_dw, need_db)

    dev = x.device
    stream_h = torch.cuda.current_stream(dev).cuda_stream
    x_nhwc = _to_nhwc_contig(x)
    dy_nhwc = _to_nhwc_contig(dy if dy.dtype == x.dtype else dy.to(dtype=x.dtype))
    c_per_g = C // G
    block_hw, split_hw, tpc, nw = _s19_choose_gn_tile(HW, C)
    cpg_tile = min(32, 1 << (max(1, c_per_g) - 1).bit_length())

    has_w = weight is not None
    has_b = bias is not None
    w_t = weight.contiguous() if has_w else mean
    b_t = bias.contiguous() if has_b else mean
    store_dz = bool(need_dx and gelu_mode != 0)
    dx_nhwc = torch.empty((N, H, W, C), device=dev, dtype=x.dtype) if need_dx else torch.empty((1,), device=dev, dtype=x.dtype)
    part_ds = torch.empty((N, split_hw, C), device=dev, dtype=torch.float32)
    part_db = torch.empty((N, split_hw, C), device=dev, dtype=torch.float32)

    # 8 warps for tanh at `BLOCK_HW*C >= 2048` (FP16 tanh `C=128` spilled 4 B at 4 warps, #1148).
    nw_bp1 = 8 if (gelu_mode == _GELU_TANH and block_hw * C >= 2048) else nw
    k_bp1 = ("gn_bp1", C, G, has_w, has_b, gelu_mode, store_dz, split_hw, block_hw, nw_bp1, x.dtype, w_t.dtype, b_t.dtype)
    a_bp1 = (dy_nhwc, x_nhwc, w_t, b_t, mean, rstd, part_ds, part_db, dx_nhwc, HW)
    if not _try_fast_run(k_bp1, split_hw, N, 1, stream_h, a_bp1):
        _fast_triton_launch(
            _s19_gn_bwd_pass1_vec_kernel,
            "s19_gn_bwd_p1_vec",
            k_bp1,
            (split_hw, N),
            a_bp1,
            {
                "C": C, "G": G, "C_PER_G": c_per_g, "HAS_WEIGHT": has_w, "HAS_BIAS": has_b,
                "GELU_MODE": gelu_mode, "STORE_DZ": store_dz, "SPLIT_HW": split_hw, "BLOCK_HW": block_hw,
                "num_warps": nw_bp1,
            },
            dev,
            stream_h,
        )

    ds_nc = torch.empty((N, C), device=dev, dtype=torch.float32)
    db_nc = torch.empty((N, C), device=dev, dtype=torch.float32)
    c1 = torch.empty((N, G), device=dev, dtype=torch.float32)
    c2 = torch.empty((N, G), device=dev, dtype=torch.float32)
    k_c1 = ("gn_c1c2", c_per_g, has_w, split_hw, cpg_tile, w_t.dtype)
    a_c1 = (part_ds, part_db, w_t, ds_nc, db_nc, c1, c2, HW, C, G)
    if not _try_fast_run(k_c1, N, G, 1, stream_h, a_c1):
        _fast_triton_launch(
            _get_s17()._s17_gn_bwd_reduce_c1c2_vec_kernel,
            "s19_gn_bwd_c1c2",
            k_c1,
            (N, G),
            a_c1,
            {"C_PER_G": c_per_g, "HAS_WEIGHT": has_w, "SPLIT_HW": split_hw, "CPG_TILE": cpg_tile, "num_warps": 4},
            dev,
            stream_h,
        )

    if need_dx:
        dz_src = dx_nhwc if store_dz else dy_nhwc
        n_blk = (((HW + block_hw - 1) // block_hw) + tpc - 1) // tpc
        k_bp2 = ("gn_bp2", C, G, has_w, block_hw, tpc, nw, x.dtype, dz_src.dtype, w_t.dtype)
        a_bp2 = (dz_src, x_nhwc, w_t, mean, rstd, c1, c2, dx_nhwc, HW)
        if not _try_fast_run(k_bp2, n_blk, N, 1, stream_h, a_bp2):
            _fast_triton_launch(
                _s19_gn_bwd_pass2_vec_kernel,
                "s19_gn_bwd_p2_vec",
                k_bp2,
                (n_blk, N),
                a_bp2,
                {
                    "C": C, "G": G, "C_PER_G": c_per_g, "HAS_WEIGHT": has_w,
                    "BLOCK_HW": block_hw, "TILES_PER_CTA": tpc, "num_warps": nw,
                },
                dev,
                stream_h,
            )
        dx_out = _from_nhwc_to_layout(dx_nhwc, is_cl)
    else:
        dx_out = torch.empty((0,), device=dev, dtype=x.dtype)

    do_dw = bool(has_w and need_dw)
    do_db = bool(has_b and need_db)
    dw_out = torch.empty((C,), device=dev, dtype=weight.dtype) if do_dw else torch.empty((0,), device=dev, dtype=x.dtype)
    db_out = torch.empty((C,), device=dev, dtype=bias.dtype) if do_db else torch.empty((0,), device=dev, dtype=x.dtype)
    if do_dw or do_db:
        dw_arg = dw_out if do_dw else ds_nc
        db_arg = db_out if do_db else db_nc
        k_dw = ("gn_dwdb", do_dw, do_db, C, dw_arg.dtype, db_arg.dtype)
        a_dw = (ds_nc, db_nc, dw_arg, db_arg, N, C)
        if not _try_fast_run(k_dw, 1, 1, 1, stream_h, a_dw):
            _fast_triton_launch(
                _get_s17()._s17_gn_bwd_dwdb_kernel,
                "s19_gn_bwd_dwdb",
                k_dw,
                (1,),
                a_dw,
                {"NEEDS_DW": do_dw, "NEEDS_DB": do_db, "BLOCK_C": C, "num_warps": 4},
                dev,
                stream_h,
            )
    return dx_out, dw_out, db_out


@torch.library.custom_op("gb300_s19::gn_gelu_fast_fwd", mutates_args=())
def _s19_gn_gelu_fast_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _s19_gn_fwd_core(x, weight, bias, num_groups, eps, gelu_mode)


@_s19_gn_gelu_fast_fwd_op.register_fake
def _s19_gn_gelu_fast_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = int(x.shape[0])
    out_dt = _resolve_compute_dtype(x)
    return (
        _empty_like_layout(tuple(x.shape), x.device, out_dt, _is_channels_last_4d(x)),
        torch.empty((N, int(num_groups)), device=x.device, dtype=torch.float32),
        torch.empty((N, int(num_groups)), device=x.device, dtype=torch.float32),
    )


@torch.library.custom_op("gb300_s19::gn_gelu_fast_bwd", mutates_args=())
def _s19_gn_gelu_fast_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _s19_gn_bwd_core(dy, x, weight, bias, mean, rstd, num_groups, eps, gelu_mode, need_dx, need_dw, need_db)


@_s19_gn_gelu_fast_bwd_op.register_fake
def _s19_gn_gelu_fast_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dx = _empty_like_layout(tuple(x.shape), x.device, x.dtype, _is_channels_last_4d(x)) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
    dw = torch.empty(weight.shape, device=weight.device, dtype=weight.dtype) if (weight is not None and need_dw) else torch.empty((0,), device=x.device, dtype=x.dtype)
    db = torch.empty(bias.shape, device=bias.device, dtype=bias.dtype) if (bias is not None and need_db) else torch.empty((0,), device=x.device, dtype=x.dtype)
    return dx, dw, db


def _s19_gn_fast_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    x, weight, bias, num_groups, eps, gelu_mode = inputs
    _, mean, rstd = output
    ctx.save_for_backward(x, weight, bias, mean, rstd)
    ctx.num_groups = int(num_groups)
    ctx.eps = float(eps)
    ctx.gelu_mode = int(gelu_mode)


def _s19_gn_fast_backward(ctx: Any, dy: torch.Tensor, _dmean: Any, _drstd: Any) -> tuple[Any, ...]:
    x, weight, bias, mean, rstd = ctx.saved_tensors
    need_dx = bool(ctx.needs_input_grad[0])
    need_dw = bool(weight is not None and ctx.needs_input_grad[1])
    need_db = bool(bias is not None and ctx.needs_input_grad[2])
    dx, dw, db = _s19_gn_gelu_fast_bwd_op(
        dy, x, weight, bias, mean, rstd, ctx.num_groups, ctx.eps, ctx.gelu_mode, need_dx, need_dw, need_db
    )
    return (dx if need_dx else None), (dw if need_dw else None), (db if need_db else None), None, None, None


_s19_gn_gelu_fast_fwd_op.register_autograd(
    _s19_gn_fast_backward, setup_context=_s19_gn_fast_setup_context
)


def _s19_gn_fast_fwd_autocast(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = _resolve_compute_dtype(x)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _s19_gn_gelu_fast_fwd_op(x if x.dtype == dt else x.to(dtype=dt), weight, bias, num_groups, eps, gelu_mode)


def _s19_gn_fast_bwd_autocast(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    eps: float,
    gelu_mode: int,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _s19_gn_gelu_fast_bwd_op(dy, x, weight, bias, mean, rstd, num_groups, eps, gelu_mode, need_dx, need_dw, need_db)


_S19_AUTOCAST_LIB.impl("gn_gelu_fast_fwd", _s19_gn_fast_fwd_autocast, "AutocastCUDA")
_S19_AUTOCAST_LIB.impl("gn_gelu_fast_bwd", _s19_gn_fast_bwd_autocast, "AutocastCUDA")


# --- Fused `h = a + b` + `GroupNorm + GELU` (Eliminates Zero-Cat `triton_poi_fused_add`!) ---

@torch.library.custom_op("gb300_s19::gn_gelu_add2_fast_fwd", mutates_args=())
def _s19_gn_gelu_add2_fast_fwd_op(
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(y, h_sum, mean, rstd)` — fuses `h = a + b` directly into stats pass 1 (`0` extra add launch!)."""
    N, C, H, W = a.shape
    G = int(num_groups)
    HW = H * W
    out_dt = _resolve_compute_dtype(a)
    is_cl = _is_channels_last_4d(a)
    if N == 0 or HW == 0 or C == 0:
        return (
            _empty_like_layout((N, C, H, W), a.device, out_dt, is_cl),
            _empty_like_layout((N, C, H, W), a.device, out_dt, is_cl),
            torch.empty((N, G), device=a.device, dtype=torch.float32),
            torch.empty((N, G), device=a.device, dtype=torch.float32),
        )
    if (
        (not a.is_cuda)
        or (not _HAS_TRITON)
        or out_dt == torch.float64
        or C not in _SUPPORTED_FAST_GN_C
        or (C % G) != 0
    ):
        a_in = a if a.dtype == out_dt else a.to(dtype=out_dt)
        b_in = b if b.dtype == out_dt else b.to(dtype=out_dt)
        h_sum = (a_in + b_in)
        if is_cl:
            h_sum = h_sum.contiguous(memory_format=torch.channels_last)
        y, m, r = _s19_gn_fwd_core(h_sum, weight, bias, G, eps, gelu_mode)
        return y, h_sum, m, r

    dev = a.device
    stream_h = torch.cuda.current_stream(dev).cuda_stream
    a_nhwc = _to_nhwc_contig(a if a.dtype == out_dt else a.to(dtype=out_dt))
    b_nhwc = _to_nhwc_contig(b if b.dtype == out_dt else b.to(dtype=out_dt))
    h_nhwc = torch.empty((N, H, W, C), device=dev, dtype=out_dt)
    c_per_g = C // G
    block_hw, split_hw, tpc, nw = _s19_choose_gn_tile(HW, C)
    cpg_tile = min(32, 1 << (max(1, c_per_g) - 1).bit_length())

    part_cnt = torch.empty((N, split_hw), device=dev, dtype=torch.float32)
    part_mean = torch.empty((N, split_hw, C), device=dev, dtype=torch.float32)
    part_m2 = torch.empty((N, split_hw, C), device=dev, dtype=torch.float32)
    mean_out = torch.empty((N, G), device=dev, dtype=torch.float32)
    rstd_out = torch.empty((N, G), device=dev, dtype=torch.float32)

    _fast_triton_launch(
        _s19_gn_stats_add2_pass1_kernel,
        "s19_gn_stats_add2_p1",
        ("gn_a2p1", C, split_hw, block_hw, nw, out_dt),
        (split_hw, N),
        (a_nhwc, b_nhwc, h_nhwc, part_cnt, part_mean, part_m2, HW),
        {"C": C, "SPLIT_HW": split_hw, "BLOCK_HW": block_hw, "num_warps": nw},
        dev,
        stream_h,
    )
    _fast_triton_launch(
        _get_s17()._s17_gn_stats_merge_vec_kernel,
        "s19_gn_stats_merge",
        ("gn_sm", c_per_g, split_hw, cpg_tile),
        (N, G),
        (part_cnt, part_mean, part_m2, mean_out, rstd_out, C, G, float(eps)),
        {"C_PER_G": c_per_g, "SPLIT_HW": split_hw, "CPG_TILE": cpg_tile, "num_warps": 4},
        dev,
        stream_h,
    )

    has_w = weight is not None
    has_b = bias is not None
    w_t = weight.contiguous() if has_w else mean_out
    b_t = bias.contiguous() if has_b else mean_out
    y_nhwc = torch.empty((N, H, W, C), device=dev, dtype=out_dt)
    n_blk = (((HW + block_hw - 1) // block_hw) + tpc - 1) // tpc
    _fast_triton_launch(
        _s19_gn_fwd_pass2_vec_kernel,
        "s19_gn_fwd_p2_vec",
        ("gn_fp2", C, G, has_w, has_b, gelu_mode, block_hw, tpc, nw, out_dt, w_t.dtype, b_t.dtype),
        (n_blk, N),
        (h_nhwc, w_t, b_t, mean_out, rstd_out, y_nhwc, HW),
        {
            "C": C, "G": G, "C_PER_G": c_per_g, "HAS_WEIGHT": has_w, "HAS_BIAS": has_b,
            "GELU_MODE": gelu_mode, "BLOCK_HW": block_hw, "TILES_PER_CTA": tpc, "num_warps": nw,
        },
        dev,
        stream_h,
    )
    return _from_nhwc_to_layout(y_nhwc, is_cl), _from_nhwc_to_layout(h_nhwc, is_cl), mean_out, rstd_out


@_s19_gn_gelu_add2_fast_fwd_op.register_fake
def _s19_gn_gelu_add2_fast_fwd_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N = int(a.shape[0])
    out_dt = _resolve_compute_dtype(a)
    is_cl = _is_channels_last_4d(a)
    return (
        _empty_like_layout(tuple(a.shape), a.device, out_dt, is_cl),
        _empty_like_layout(tuple(a.shape), a.device, out_dt, is_cl),
        torch.empty((N, int(num_groups)), device=a.device, dtype=torch.float32),
        torch.empty((N, int(num_groups)), device=a.device, dtype=torch.float32),
    )


def _s19_gn_add2_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    a, b, weight, bias, num_groups, eps, gelu_mode = inputs
    _, h_sum, mean, rstd = output
    # Save ONLY `h_sum` (NOT both `a` and `b`!) -> saves 419 MiB VRAM per 320^2 zero-cat layer!
    ctx.save_for_backward(h_sum, weight, bias, mean, rstd)
    ctx.num_groups = int(num_groups)
    ctx.eps = float(eps)
    ctx.gelu_mode = int(gelu_mode)
    ctx.a_dtype = a.dtype
    ctx.b_dtype = b.dtype
    ctx.a_is_cl = _is_channels_last_4d(a)
    ctx.b_is_cl = _is_channels_last_4d(b)


def _s19_gn_add2_backward(ctx: Any, dy: torch.Tensor, _dh: Any, _dm: Any, _dr: Any) -> tuple[Any, ...]:
    h_sum, weight, bias, mean, rstd = ctx.saved_tensors
    need_da = bool(ctx.needs_input_grad[0])
    need_db_in = bool(ctx.needs_input_grad[1])
    need_dx = need_da or need_db_in
    need_dw = bool(weight is not None and ctx.needs_input_grad[2])
    need_db = bool(bias is not None and ctx.needs_input_grad[3])
    dx, dw, db = _s19_gn_gelu_fast_bwd_op(
        dy, h_sum, weight, bias, mean, rstd, ctx.num_groups, ctx.eps, ctx.gelu_mode, need_dx, need_dw, need_db
    )
    da = None
    if need_da:
        da = dx if dx.dtype == ctx.a_dtype else dx.to(dtype=ctx.a_dtype)
        if ctx.a_is_cl and not _is_channels_last_4d(da):
            da = da.contiguous(memory_format=torch.channels_last)
        elif (not ctx.a_is_cl) and not da.is_contiguous():
            da = da.contiguous()
    db_in = None
    if need_db_in:
        db_in = dx if dx.dtype == ctx.b_dtype else dx.to(dtype=ctx.b_dtype)
        if ctx.b_is_cl and not _is_channels_last_4d(db_in):
            db_in = db_in.contiguous(memory_format=torch.channels_last)
        elif (not ctx.b_is_cl) and not db_in.is_contiguous():
            db_in = db_in.contiguous()
    return da, db_in, (dw if need_dw else None), (db if need_db else None), None, None, None


_s19_gn_gelu_add2_fast_fwd_op.register_autograd(
    _s19_gn_add2_backward, setup_context=_s19_gn_add2_setup_context
)


def _s19_gn_add2_fwd_autocast(
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float,
    gelu_mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = _resolve_compute_dtype(a)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return _s19_gn_gelu_add2_fast_fwd_op(
            a if a.dtype == dt else a.to(dtype=dt),
            b if b.dtype == dt else b.to(dtype=dt),
            weight,
            bias,
            num_groups,
            eps,
            gelu_mode,
        )


_S19_AUTOCAST_LIB.impl("gn_gelu_add2_fast_fwd", _s19_gn_add2_fwd_autocast, "AutocastCUDA")


def s19_fused_groupnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    num_groups: int,
    eps: float = 1e-5,
) -> torch.Tensor:
    y, _, _ = _s19_gn_gelu_fast_fwd_op(x, weight, bias, int(num_groups), float(eps), _GELU_NONE)
    return y


def s19_fused_groupnorm_gelu(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    num_groups: int,
    eps: float = 1e-5,
    gelu_approximate: str = "none",
) -> torch.Tensor:
    gm = _gelu_mode_from_str(gelu_approximate)
    y, _, _ = _s19_gn_gelu_fast_fwd_op(x, weight, bias, int(num_groups), float(eps), gm)
    return y


def s19_fused_add2_groupnorm_gelu(
    a: torch.Tensor,
    b: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    num_groups: int,
    eps: float = 1e-5,
    gelu_approximate: str = "none",
) -> torch.Tensor:
    # The fused kernel indexes `b` with `a`'s shape/strides and computes in `a`'s dtype: broadcasting or
    # mixed-dtype residuals (e.g. FP64 `b`) must take the exact reference path (#933).
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        # Exact reference path (normalizes `gelu_approximate` aliases like "exact"/None, #988 [P2]).
        return s19_groupnorm_gelu_pytorch(
            a + b, weight, bias, num_groups=int(num_groups), eps=float(eps), gelu_approximate=gelu_approximate
        )
    gm = _gelu_mode_from_str(gelu_approximate)
    y, _, _, _ = _s19_gn_gelu_add2_fast_fwd_op(a, b, weight, bias, int(num_groups), float(eps), gm)
    return y


# =============================================================================
# 6. Drop-In Bound Forward Wrappers & Order-Invariant Patcher / Unpatcher
# =============================================================================


def _s19_prompt_patch_embed_forward(
    self: Any,
    frames: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    id_emb_s16: torch.Tensor | None = None,
    id_emb_s16_max: torch.Tensor | None = None,
    valid_objects: torch.Tensor | None = None,
    id_gamma_s16: torch.Tensor | None = None,
) -> torch.Tensor:
    """`S19-P1` `PromptPatchEmbed.forward`: Patchify + Blackwell cuBLAS GEMM + fused emb add (`6.18x`!).

    `bb0530a` Gen 10 signature: the K-object prompt union (`valid_objects` masking + `amax` over K) is mirrored
    exactly; the ID-embedding path (`id_emb_s16 is not None`) delegates to the original upstream forward.
    """
    B, T, C, H, W = frames.shape
    P = int(self.patch_size)
    gen10_kw: dict[str, Any] = {
        k: v
        for k, v in (
            ("id_emb_s16", id_emb_s16),
            ("id_emb_s16_max", id_emb_s16_max),
            ("valid_objects", valid_objects),
            ("id_gamma_s16", id_gamma_s16),
        )
        if v is not None
    }
    if id_emb_s16 is not None:
        return self._orig_s19_pe_forward(frames, prompt_mask, **gen10_kw)
    if prompt_mask.ndim == 4 and (int(prompt_mask.shape[1]) > 1 or valid_objects is not None):
        # Exact mirror of upstream `pm_union` (FP mask multiply by {0,1} + exact `amax`).
        if valid_objects is not None:
            v_mask = valid_objects.to(device=prompt_mask.device, dtype=prompt_mask.dtype)[:, :, None, None]
            prompt_mask = prompt_mask * v_mask
        prompt_mask = prompt_mask.amax(dim=1, keepdim=True)
        gen10_kw = {}
    if (
        (not frames.is_cuda)
        or (not _HAS_TRITON)
        or P != 16
        or C != 3
        or (H % P) != 0
        or (W % P) != 0
        or prompt_mask.ndim != 4
        or int(prompt_mask.shape[0]) != B
        or tuple(prompt_mask.shape[-2:]) != (H, W)
        or int(prompt_mask.shape[1]) != 1
        or tuple(self.rgb_proj.kernel_size) != (P, P)
        or tuple(self.rgb_proj.stride) != (P, P)
        or tuple(self.rgb_proj.padding) != (0, 0)
        or tuple(self.rgb_proj.dilation) != (1, 1)
        or self.rgb_proj.groups != 1
        or tuple(self.prompt_proj.kernel_size) != (P, P)
        or tuple(self.prompt_proj.stride) != (P, P)
        or tuple(self.prompt_proj.padding) != (0, 0)
        or tuple(self.prompt_proj.dilation) != (1, 1)
        or self.prompt_proj.groups != 1
        or (
            self.prompt_max_proj is not None
            and (
                tuple(self.prompt_max_proj.kernel_size) != (1, 1)
                or tuple(self.prompt_max_proj.stride) != (1, 1)
                or tuple(self.prompt_max_proj.padding) != (0, 0)
                or self.prompt_max_proj.groups != 1
            )
        )
        or _submod_has_hooks(self.rgb_proj, self.prompt_proj)
        or (self.prompt_max_proj is not None and _submod_has_hooks(self.prompt_max_proj))
    ):
        return self._orig_s19_pe_forward(frames, prompt_mask, **gen10_kw)

    Hp, Wp = H // P, W // P
    D = int(self.rgb_proj.out_channels)
    comp_dt = _resolve_compute_dtype(frames)

    # 1. `rgb_proj`: patchify `(B*T, 3, H, W) -> (B*T*Hp*Wp, 768)` + zero-copy weight view preserving exact grad stride!
    w_rgb = self.rgb_proj.weight
    rgb_cl = _is_channels_last_4d(w_rgb)
    xp = s19_patchify_16(frames.reshape(B * T, C, H, W), P, layout_nhwc=rgb_cl)
    w_rgb_2d = w_rgb.permute(0, 2, 3, 1).reshape(D, P * P * C) if rgb_cl else w_rgb.reshape(D, C * P * P)
    b_rgb = self.rgb_proj.bias
    if not (xp.is_cuda and torch.is_autocast_enabled("cuda")):
        if w_rgb_2d.dtype != comp_dt:
            w_rgb_2d = w_rgb_2d.to(dtype=comp_dt)
        if b_rgb is not None and b_rgb.dtype != comp_dt:
            b_rgb = b_rgb.to(dtype=comp_dt)
    x = F.linear(xp, w_rgb_2d, b_rgb).view(B, T, Hp, Wp, D)

    # 2. `prompt_proj`: patchify `(B, 1, H, W) -> (B*Hp*Wp, 256)` + `F.linear`!
    pm_in = prompt_mask if prompt_mask.dtype == x.dtype else prompt_mask.to(dtype=x.dtype)
    w_pm = self.prompt_proj.weight
    pm_cl = _is_channels_last_4d(w_pm)
    pp = s19_patchify_16(pm_in, P, layout_nhwc=pm_cl)
    w_pm_2d = w_pm.permute(0, 2, 3, 1).reshape(D, P * P) if pm_cl else w_pm.reshape(D, P * P)
    b_pm = self.prompt_proj.bias
    if not (pp.is_cuda and torch.is_autocast_enabled("cuda")):
        if w_pm_2d.dtype != x.dtype:
            w_pm_2d = w_pm_2d.to(dtype=x.dtype)
        if b_pm is not None and b_pm.dtype != x.dtype:
            b_pm = b_pm.to(dtype=x.dtype)
    pm = F.linear(pp, w_pm_2d, b_pm).view(B, Hp, Wp, D)

    if self.prompt_max_proj is not None:
        pm_max = F.max_pool2d(pm_in.float(), kernel_size=(P, P), stride=(P, P)).to(dtype=x.dtype)
        w_mx = self.prompt_max_proj.weight
        mx_cl = _is_channels_last_4d(w_mx)
        w_mx_2d = w_mx.permute(0, 2, 3, 1).reshape(D, 1) if mx_cl else w_mx.reshape(D, 1)
        b_mx = self.prompt_max_proj.bias
        if not (pm_max.is_cuda and torch.is_autocast_enabled("cuda")):
            if w_mx_2d.dtype != x.dtype:
                w_mx_2d = w_mx_2d.to(dtype=x.dtype)
            if b_mx is not None and b_mx.dtype != x.dtype:
                b_mx = b_mx.to(dtype=x.dtype)
        pm = pm + F.linear(pm_max.permute(0, 2, 3, 1).reshape(B * Hp * Wp, 1), w_mx_2d, b_mx).view(B, Hp, Wp, D)

    # 3. Fused `t=0: x + pm + prompt_frame_emb; t>0: x + prop_frame_emb` (ZERO `torch.cat` 210 MiB copy!)
    return s19_patch_embed_add_emb(x, pm, self.prompt_frame_emb, self.prop_frame_emb)


def _s19_conv1x1_c1_module_forward(self: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """`S19-P2a` `nn.Conv2d(C, 1, k=1)` fast path eliminating `conv2d_c1_k1_nhwc_specialized`."""
    if (
        (not x.is_cuda)
        or (not _HAS_TRITON)
        or x.shape[1] not in _SUPPORTED_C1_K1_C
        or self.out_channels != 1
        or tuple(self.kernel_size) != (1, 1)
        or tuple(self.stride) != (1, 1)
        or tuple(self.padding) != (0, 0)
        or tuple(self.dilation) != (1, 1)
        or self.groups != 1
        or _submod_has_hooks(self)
    ):
        return self._orig_s19_c1k1_forward(x)  # type: ignore[attr-defined]
    return s19_conv1x1_c1(x, self.weight, self.bias)


def _s19_convnext_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
    """`S19-P3` `ConvNeXtBlock2D.forward`: 1-read `H4` `dwconv3x3` + `S19` orig `GroupNorm` + Split-N `pw_mlp_resid`."""
    if (
        (not x.is_cuda)
        or (not _HAS_TRITON)
        or _submod_has_hooks(self.dwconv, self.norm, self.pw1, self.act, self.pw2)
    ):
        return self._orig_s19_convnext_forward(x)

    C = int(x.shape[1])
    # 1. `dwconv3x3` 1-read H4 (eliminates `sm80_xmma_depthwise_convolution_dgrad`!)
    if (
        getattr(self, "_s19_enable_dw3x3", True)
        and C in _SUPPORTED_DW3X3_C
        and isinstance(self.dwconv, nn.Conv2d)
        and self.dwconv.groups == C
        and self.dwconv.bias is None
        and tuple(self.dwconv.kernel_size) == (3, 3)
        and tuple(self.dwconv.stride) == (1, 1)
        and tuple(self.dwconv.padding) == (1, 1)
        and tuple(self.dwconv.dilation) == (1, 1)
    ):
        h = s19_dwconv3x3_nhwc(x, self.dwconv.weight)
    else:
        h = self.dwconv(x)

    # 2. Original `nn.GroupNorm` (dispatches straight to `S19` fast `GroupNorm`!)
    h = self.norm(h)

    # 3. Blackwell Split-N `pw_mlp_resid` (`C=64` & `C=128`, `0` spills!)
    comp_dt = _resolve_compute_dtype(h)
    use_pw = (C == 64 and getattr(self, "_s19_enable_pw_c64", True)) or (
        C == 128 and getattr(self, "_s19_enable_pw_c128", True)
    )
    if (
        use_pw
        and C in _SUPPORTED_PW_MLP_C
        and comp_dt in (torch.bfloat16, torch.float16)
        and x.dtype == comp_dt
        and isinstance(self.pw1, nn.Conv2d)
        and isinstance(self.pw2, nn.Conv2d)
        and tuple(self.pw1.kernel_size) == (1, 1)
        and tuple(self.pw1.stride) == (1, 1)
        and tuple(self.pw1.padding) == (0, 0)
        and tuple(self.pw1.dilation) == (1, 1)
        and self.pw1.groups == 1
        and tuple(self.pw2.kernel_size) == (1, 1)
        and tuple(self.pw2.stride) == (1, 1)
        and tuple(self.pw2.padding) == (0, 0)
        and tuple(self.pw2.dilation) == (1, 1)
        and self.pw2.groups == 1
        and self.pw1.out_channels == 2 * C
        and self.pw2.in_channels == 2 * C
        and self.pw2.out_channels == C
        and self.pw1.bias is None
        and self.pw2.bias is None
        and isinstance(self.act, nn.GELU)
        and getattr(self.act, "approximate", "none") == "none"
    ):
        return s19_convnext_pw_mlp_resid(h, x, self.pw1.weight, self.pw2.weight)

    return x + self.pw2(self.act(self.pw1(h)))


def _s19_groupnorm_forward(self: nn.GroupNorm, x: torch.Tensor) -> torch.Tensor:
    if (
        (not x.is_cuda)
        or (not _HAS_TRITON)
        or x.ndim != 4
        or int(x.shape[1]) not in _SUPPORTED_FAST_GN_C
        or (int(x.shape[1]) % int(self.num_groups)) != 0
    ):
        return self._orig_s19_gn_forward(x)  # type: ignore[attr-defined]
    return s19_fused_groupnorm(x, self.weight, self.bias, num_groups=self.num_groups, eps=self.eps)


def _s19_conv_gn_act_apply_norm_act(self: Any, h: torch.Tensor) -> torch.Tensor:
    if (
        h.is_cuda
        and _HAS_TRITON
        and h.ndim == 4
        and isinstance(self.norm, nn.GroupNorm)
        and isinstance(self.act, nn.GELU)
        and int(h.shape[1]) in _SUPPORTED_FAST_GN_C
        and (int(h.shape[1]) % int(self.norm.num_groups)) == 0
        and (not _submod_has_hooks(self.norm, self.act))
    ):
        return s19_fused_groupnorm_gelu(
            h,
            self.norm.weight,
            self.norm.bias,
            num_groups=self.norm.num_groups,
            eps=self.norm.eps,
            gelu_approximate=getattr(self.act, "approximate", "none"),
        )
    if self._orig_s19_cga_apply_norm_act is not None:
        return self._orig_s19_cga_apply_norm_act(h)
    return self.act(self.norm(h))


def _s19_conv_gn_act_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
    return self._apply_norm_act(self.conv(x))


def _s19_conv_gn_act_forward_zero_cat(self: Any, *xs: torch.Tensor) -> torch.Tensor:
    """`S19-P2b + P4` `ConvGNAct.forward_zero_cat`: zero-`sm_80` `16->64` conv + fused `add2 + GN + GELU`!"""
    if (
        len(xs) == 2
        and xs[0].is_cuda
        and xs[1].is_cuda
        and xs[0].ndim == 4
        and xs[1].ndim == 4
        and int(xs[0].shape[0]) == int(xs[1].shape[0])
        and tuple(xs[0].shape[2:]) == tuple(xs[1].shape[2:])
        and _HAS_TRITON
        and isinstance(self.conv, nn.Conv2d)
        and self.conv.groups == 1
        and self.conv.padding_mode == "zeros"
        and int(xs[0].shape[1]) + int(xs[1].shape[1]) == int(self.conv.in_channels)
        and isinstance(self.norm, nn.GroupNorm)
        and isinstance(self.act, nn.GELU)
        and (not _submod_has_hooks(self.conv, self.norm, self.act))
    ):
        comp_dt = _resolve_compute_dtype(xs[0])
        w = self.conv.weight
        b = self.conv.bias
        stride = self.conv.stride
        padding = self.conv.padding
        dilation = self.conv.dilation
        c0 = int(xs[0].shape[1])
        c1 = int(xs[1].shape[1])
        w0 = w[:, :c0]
        w1 = w[:, c0 : c0 + c1]
        if not (xs[0].is_cuda and torch.is_autocast_enabled("cuda")):
            if w0.dtype != comp_dt:
                w0 = w0.to(dtype=comp_dt)
            if w1.dtype != comp_dt:
                w1 = w1.to(dtype=comp_dt)
            if b is not None and b.dtype != comp_dt:
                b = b.to(dtype=comp_dt)

        t0 = xs[0] if xs[0].dtype == comp_dt else xs[0].to(dtype=comp_dt)
        t1 = xs[1] if xs[1].dtype == comp_dt else xs[1].to(dtype=comp_dt)
        part0 = F.conv2d(t0, w0, b, stride, padding, dilation, 1)

        # Pillar 2b: eliminate `sm80_xmma` on `edges_s2` (`16 -> 64, k=3, no_grad` input!)
        if (
            getattr(self, "_s19_enable_edges16", True)
            and (not t1.requires_grad)
            and c1 == 16
            and int(self.conv.out_channels) == 64
            and tuple(self.conv.kernel_size) == (3, 3)
            and tuple(stride) == (1, 1)
            and tuple(padding) == (1, 1)
            and tuple(dilation) == (1, 1)
        ):
            part1 = s19_conv3x3_smallcin_nogradx(t1, w1)
        else:
            part1 = F.conv2d(t1, w1, None, stride, padding, dilation, 1)

        # Pillar 4: optionally fuse `h = part0 + part1` directly into `S19` fast-erf `GroupNorm + GELU`
        if (
            getattr(self, "_s19_enable_gn_fast", True)
            and getattr(self, "_s19_enable_add2_gn", False)
            and int(self.conv.out_channels) in _SUPPORTED_FAST_GN_C
            and (int(self.conv.out_channels) % int(self.norm.num_groups)) == 0
        ):
            return s19_fused_add2_groupnorm_gelu(
                part0,
                part1,
                self.norm.weight,
                self.norm.bias,
                num_groups=self.norm.num_groups,
                eps=self.norm.eps,
                gelu_approximate=getattr(self.act, "approximate", "none"),
            )
        return self._apply_norm_act(part0 + part1)

    return self._orig_s19_cga_forward_zero_cat(*xs)


@dataclass
class S19TwoTapFastPatchReport:
    patched_patch_embed: int = 0
    patched_conv1x1_c1: int = 0
    patched_convnext: int = 0
    patched_conv_gn_act: int = 0
    patched_groupnorms: int = 0
    skipped_already_patched: int = 0


def patch_s19_2tap_vosloss_fast(
    model: nn.Module,
    *,
    enable_patch_embed: bool = True,
    enable_conv1x1_c1: bool = True,
    enable_edges16_conv3x3: bool = True,
    enable_convnext_fast: bool = False,
    enable_dwconv3x3: bool = False,
    enable_pw_mlp_c64: bool = True,
    enable_pw_mlp_c128: bool = True,
    enable_gn_fast: bool = True,
    enable_add2_gn_fusion: bool = False,
) -> S19TwoTapFastPatchReport:
    """Idempotently apply `S19` Wave-13 pure-lossless speedups across `2-Tap` / `PS4x` / `DeVOS+IC2` models.

    Preserves `100%` original `nn.GroupNorm` modules (`0` `RMSNorm2D`), `0` added/removed params,
    exact `nn.Parameter` IDs & `channels_last` DDP grad strides, `state_dict()`, `partition_vos_model()`,
    `DDP(static_graph=True)`, `regional_compile(fullgraph=True)`, and order-invariance with `S16`/`S17`/`S18`.
    """
    from second_opt.vos.models import (
        ConvGNAct,
        ConvNeXtBlock2D,
        PromptPatchEmbed,
    )

    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = raw.module if hasattr(raw, "module") else raw._orig_mod

    rep = S19TwoTapFastPatchReport()
    seen: set[int] = set()

    for mod in raw.modules():
        orig = mod
        while hasattr(orig, "_orig_mod"):
            orig = orig._orig_mod
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)

        # Pillar 1: `PromptPatchEmbed` Patchify-GEMM + fused frame-emb add
        if enable_patch_embed and isinstance(orig, PromptPatchEmbed):
            if getattr(orig, "_s19_pe_patched", False):
                rep.skipped_already_patched += 1
            elif int(orig.patch_size) == 16:
                orig._orig_s19_pe_forward = orig.forward
                orig.forward = types.MethodType(_s19_prompt_patch_embed_forward, orig)  # type: ignore[method-assign]
                orig._s19_pe_patched = True  # type: ignore[attr-defined]
                rep.patched_patch_embed += 1

        # Pillar 2a: Zero-`c1_k1` `Conv2d(C, 1, k=1)` (`mask_head_s2`, `mask_head_s4`, `aux_heads`, `pass1/unc/coarse`)
        if (
            enable_conv1x1_c1
            and isinstance(orig, nn.Conv2d)
            and orig.in_channels in _SUPPORTED_C1_K1_C
            and orig.out_channels == 1
            and tuple(orig.kernel_size) == (1, 1)
            and tuple(orig.stride) == (1, 1)
            and tuple(orig.padding) == (0, 0)
            and tuple(orig.dilation) == (1, 1)
            and orig.groups == 1
        ):
            if getattr(orig, "_s19_c1k1_patched", False):
                rep.skipped_already_patched += 1
            else:
                orig._orig_s19_c1k1_forward = orig.forward
                orig.forward = types.MethodType(_s19_conv1x1_c1_module_forward, orig)  # type: ignore[method-assign]
                orig._s19_c1k1_patched = True  # type: ignore[attr-defined]
                rep.patched_conv1x1_c1 += 1

        # Pillar 3: `ConvNeXtBlock2D` (`dwconv3x3` H4 + Split-N `pw_mlp_resid` `C=64 & C=128`)
        if enable_convnext_fast and (enable_dwconv3x3 or enable_pw_mlp_c64 or enable_pw_mlp_c128) and isinstance(orig, ConvNeXtBlock2D):
            if getattr(orig, "_s19_convnext_patched", False):
                rep.skipped_already_patched += 1
            else:
                orig._orig_s19_convnext_forward = orig.forward
                orig._orig_s19_cn_had_use_flag = hasattr(orig, "_use_fused_gn_gelu")
                orig._orig_s19_cn_prev_use_flag = getattr(orig, "_use_fused_gn_gelu", None)
                orig._use_fused_gn_gelu = False  # type: ignore[attr-defined]
                orig._s19_enable_dw3x3 = bool(enable_dwconv3x3)  # type: ignore[attr-defined]
                orig._s19_enable_pw_c64 = bool(enable_pw_mlp_c64)  # type: ignore[attr-defined]
                orig._s19_enable_pw_c128 = bool(enable_pw_mlp_c128)  # type: ignore[attr-defined]
                orig.forward = types.MethodType(_s19_convnext_forward, orig)  # type: ignore[method-assign]
                orig._s19_convnext_patched = True  # type: ignore[attr-defined]
                rep.patched_convnext += 1

        # Pillar 2b + 4: `ConvGNAct` (fast-erf GN+GELU + zero-cat fused add2 + zero-`sm80` `16->64` conv!)
        if (
            (enable_gn_fast or enable_edges16_conv3x3)
            and isinstance(orig, ConvGNAct)
            and isinstance(getattr(orig, "norm", None), nn.GroupNorm)
            and isinstance(getattr(orig, "act", None), nn.GELU)
        ):
            if getattr(orig, "_s19_cga_patched", False):
                rep.skipped_already_patched += 1
            else:
                orig._orig_s19_cga_forward = orig.forward
                orig._orig_s19_cga_apply_norm_act = getattr(orig, "_apply_norm_act", None)
                orig._orig_s19_cga_forward_zero_cat = orig.forward_zero_cat
                orig._s19_enable_edges16 = bool(enable_edges16_conv3x3)  # type: ignore[attr-defined]
                orig._s19_enable_gn_fast = bool(enable_gn_fast)  # type: ignore[attr-defined]
                orig._s19_enable_add2_gn = bool(enable_add2_gn_fusion)  # type: ignore[attr-defined]
                if enable_gn_fast:
                    orig.forward = types.MethodType(_s19_conv_gn_act_forward, orig)  # type: ignore[method-assign]
                    orig._apply_norm_act = types.MethodType(_s19_conv_gn_act_apply_norm_act, orig)  # type: ignore[attr-defined]
                orig.forward_zero_cat = types.MethodType(_s19_conv_gn_act_forward_zero_cat, orig)  # type: ignore[method-assign]
                orig._s19_cga_patched = True  # type: ignore[attr-defined]
                rep.patched_conv_gn_act += 1

        # Pillar 4: Standalone `nn.GroupNorm` (100% original `nn.GroupNorm` preserved!)
        if enable_gn_fast and isinstance(orig, nn.GroupNorm):
            if getattr(orig, "_s19_gn_patched", False):
                rep.skipped_already_patched += 1
            else:
                orig._orig_s19_gn_forward = orig.forward
                orig.forward = types.MethodType(_s19_groupnorm_forward, orig)  # type: ignore[method-assign]
                orig._s19_gn_patched = True  # type: ignore[attr-defined]
                rep.patched_groupnorms += 1

    return rep


def unpatch_s19_2tap_vosloss_fast(model: nn.Module) -> int:
    """Cleanly restore all `S19`-patched modules to their exact pre-`S19` methods and attributes."""
    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = raw.module if hasattr(raw, "module") else raw._orig_mod

    restored = 0
    seen: set[int] = set()
    for mod in raw.modules():
        orig = mod
        while hasattr(orig, "_orig_mod"):
            orig = orig._orig_mod
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)

        if getattr(orig, "_s19_pe_patched", False):
            orig.forward = orig._orig_s19_pe_forward  # type: ignore[method-assign]
            for a in ("_s19_pe_patched", "_orig_s19_pe_forward"):
                if hasattr(orig, a):
                    delattr(orig, a)
            restored += 1

        if getattr(orig, "_s19_c1k1_patched", False):
            orig.forward = orig._orig_s19_c1k1_forward  # type: ignore[method-assign]
            for a in ("_s19_c1k1_patched", "_orig_s19_c1k1_forward"):
                if hasattr(orig, a):
                    delattr(orig, a)
            restored += 1

        if getattr(orig, "_s19_convnext_patched", False):
            orig.forward = orig._orig_s19_convnext_forward  # type: ignore[method-assign]
            if orig._orig_s19_cn_had_use_flag:
                orig._use_fused_gn_gelu = orig._orig_s19_cn_prev_use_flag  # type: ignore[attr-defined]
            elif hasattr(orig, "_use_fused_gn_gelu"):
                delattr(orig, "_use_fused_gn_gelu")
            for a in (
                "_s19_convnext_patched",
                "_orig_s19_convnext_forward",
                "_orig_s19_cn_had_use_flag",
                "_orig_s19_cn_prev_use_flag",
                "_s19_enable_dw3x3",
                "_s19_enable_pw_c64",
                "_s19_enable_pw_c128",
            ):
                if hasattr(orig, a):
                    delattr(orig, a)
            restored += 1

        if getattr(orig, "_s19_cga_patched", False):
            orig.forward = orig._orig_s19_cga_forward  # type: ignore[method-assign]
            orig.forward_zero_cat = orig._orig_s19_cga_forward_zero_cat  # type: ignore[method-assign]
            if orig._orig_s19_cga_apply_norm_act is not None:
                orig._apply_norm_act = orig._orig_s19_cga_apply_norm_act  # type: ignore[attr-defined]
            elif "_apply_norm_act" in orig.__dict__:
                delattr(orig, "_apply_norm_act")
            for a in (
                "_s19_cga_patched",
                "_orig_s19_cga_forward",
                "_orig_s19_cga_apply_norm_act",
                "_orig_s19_cga_forward_zero_cat",
                "_s19_enable_edges16",
                "_s19_enable_gn_fast",
                "_s19_enable_add2_gn",
            ):
                if hasattr(orig, a):
                    delattr(orig, a)
            restored += 1

        if getattr(orig, "_s19_gn_patched", False):
            orig.forward = orig._orig_s19_gn_forward  # type: ignore[method-assign]
            for a in ("_s19_gn_patched", "_orig_s19_gn_forward"):
                if hasattr(orig, a):
                    delattr(orig, a)
            restored += 1

    return restored


__all__ = [
    "S19TwoTapFastPatchReport",
    "conv1x1_c1_pytorch",
    "conv3x3_smallcin_pytorch",
    "convnext_pw_mlp_resid_pytorch",
    "dwconv3x3_nhwc_pytorch",
    "get_s19_compiled_kernels",
    "patch_embed_add_emb_pytorch",
    "patch_s19_2tap_vosloss_fast",
    "patchify_16_pytorch",
    "s19_add2_groupnorm_gelu_pytorch",
    "s19_conv1x1_c1",
    "s19_conv3x3_smallcin_nogradx",
    "s19_convnext_pw_mlp_resid",
    "s19_dwconv3x3_nhwc",
    "s19_fused_add2_groupnorm_gelu",
    "s19_fused_groupnorm",
    "s19_fused_groupnorm_gelu",
    "s19_groupnorm_gelu_pytorch",
    "s19_patch_embed_add_emb",
    "s19_patchify_16",
    "unpatch_s19_2tap_vosloss_fast",
]
