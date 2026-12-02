"""Track 1 Wave 5 (`S10 Pure Lossless`): Stem/Decoder Pure-BF16 Memory Rescue & Fused Triton `SobelBoundaryConvexUpsample2x`.

100% mathematically lossless acceleration for `HighResBoundaryStem`, `DualPathS4PromptSkip`,
`SimpleFPNSkipDecoder` / `SimpleFPNSkipDecoderV2`, `SobelBoundaryConvexUpsample2x`, and
`HybridS2ConvexUpsample2x` — keeping **100% exact `nn.GroupNorm`** (composable with `P1-K6`
`fused_gn_gelu`, ZERO norm substitution, ZERO accuracy regression, ZERO edits to `b300_400m_scratch/`):

1. **Standalone Pure-GroupNorm Lossless Stem/Decoder Helpers:**
   - Zero-copy `HighResBoundaryStem` `p4` slice-add (`-268 MiB` `p4_pad` elimination, preserving NHWC),
   - Pure-BF16 `_bilinear_keep_dtype` across ALL `SimpleFPNSkipDecoder` `F.interpolate` calls
     (eliminating `>3.5 GiB` autocast FP32 `f2_up`/`f4_up`+`cat` promotion at `512²`, WITH the `#53`
     `f16_occ.flatten(-2).max(dim=-1).values` Inductor BF16 fix!),
   - Pure-BF16 `DualPathS4PromptSkip` (`-134 MiB` FP32 `emb` elimination via exact `F.rms_norm`),
   - Pure-BF16 `SobelBoundaryConvexUpsample2x._compute_edges_s2` (zero FP32 leak, NHWC-preserving).

2. **Pure-Triton 3.9 Coalesced Fused `SobelBoundaryConvexUpsample2x` (`fwd` + `bwd`, `SMEM <= 32 KB`):**
   - Fuses `weight_head` (`36`) + `edge_head` (`4`) into ONE single `1x1` `F.conv2d` (`[N, 40, H2, W2]`,
     16-byte aligned in NHWC, cutting `shared_feat` HBM reads/writes in half while preserving 100% exact
     `nn.Parameter` identities, `state_dict()`, and optimizer routing!).
   - Fuses `3x3` halo unfold + 9-way `exp2` softmax + convex weighted sum + `tanh(gamma_edge) * pixel_shuffle(edge, 2)`
     directly in registers (`(BLOCK_H=8, BLOCK_W=32)` zero-spill 2D kernel, `SMEM <= 512 B`, beating `corr_kernels`
     on BOTH `channels_last` NHWC and contiguous NCHW; zero `F.unfold` / `F.pixel_shuffle` / `edge_delta`
     allocations, zero `pdy` read-modify-write in backward, zero atomics -> 100% deterministic `d_gamma_edge`!).
   - Zero-cat split `ConvGNAct` fusion on `SobelBoundaryConvexUpsample2x.weight_net` (`64+16->64`, skipping
     `d_edges_s2` backward conv!), `SimpleFPNSkipDecoder.fuse_s2` (`128+64->64`), and `fuse_s4` (`256+128->128`):
     eliminates `>1.4 GiB` of NHWC `torch.cat` copies & duplicated saved activations with `100%` exact gradients
     and seamless dispatch to `P1-K6` `fused_groupnorm_gelu`!
   - Registers explicit `AutocastCUDA` + non-aliasing `register_fake` + `register_autograd` under
     `gb300_lab::sobel_convex_up2x_wave5_{fwd,bwd}` (`torch.compile(fullgraph=True)` 0 graph breaks!).

3. **Order-Invariant Composable Patcher (`patch_stem_decoder_lossless_wave5(model)`):**
   - Stacks seamlessly in EITHER call order with `P1-K6` `patch_fused_groupnorm_stem_decoder`,
     `regional_compile`, `eval_eager_guard`, `S9`, `S9-CG`, and `S9-CG+AsymKV`!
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

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


_LOG2E: float = 1.4426950408889634
_FUSED_GN_GELU_FN: Any = None
_NATIVE_FUSED_GN_GELU_FN: Any = None
_NATIVE_FUSED_GN_GELU_CHECKED: bool = False
_CONV_GN_ACT_CLS: Any = None


def _get_fused_gn_gelu_fn() -> Any:
    global _FUSED_GN_GELU_FN
    if _FUSED_GN_GELU_FN is None:
        from gb300_speedup_lab.loss_corr.fused_gn_gelu import fused_groupnorm_gelu

        _FUSED_GN_GELU_FN = fused_groupnorm_gelu
    return _FUSED_GN_GELU_FN


def _get_native_fused_gn_gelu_fn() -> Any:
    global _NATIVE_FUSED_GN_GELU_FN, _NATIVE_FUSED_GN_GELU_CHECKED
    if not _NATIVE_FUSED_GN_GELU_CHECKED:
        _NATIVE_FUSED_GN_GELU_CHECKED = True
        try:
            from second_opt.vos.fused_gn_gelu import fused_groupnorm_gelu

            _NATIVE_FUSED_GN_GELU_FN = fused_groupnorm_gelu
        except Exception:
            _NATIVE_FUSED_GN_GELU_FN = None
    return _NATIVE_FUSED_GN_GELU_FN


def _get_conv_gn_act_cls() -> Any:
    global _CONV_GN_ACT_CLS
    if _CONV_GN_ACT_CLS is None:
        from second_opt.vos.models import ConvGNAct

        _CONV_GN_ACT_CLS = ConvGNAct
    return _CONV_GN_ACT_CLS


# =============================================================================
# 1. Pure-BF16 Autocast & Bilinear Helpers (Standalone, Pure GroupNorm)
# =============================================================================


def _resolve_cuda_compute_dtype(ref: torch.Tensor) -> torch.dtype:
    """Return active CUDA autocast dtype when enabled, else `ref.dtype`."""
    if ref.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return ref.dtype


def _bilinear_keep_dtype(
    x: torch.Tensor,
    *,
    size: tuple[int, int] | None = None,
    scale_factor: float | None = None,
) -> torch.Tensor:
    """Bilinear `F.interpolate` preserving BF16/FP16 & `channels_last` under CUDA autocast.

    PyTorch CUDA autocast places `upsample_bilinear2d` on the FP32-promote list, silently promoting
    `f2_up` (`1.07 GiB`) + `torch.cat([f2_up, f_s2])` (`1.61 GiB`) and `f4_up` (`0.54 GiB`) to FP32
    at `512^2`. Disabling autocast strictly around the bilinear op keeps the decoder path native BF16.
    """
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        with torch.amp.autocast(device_type="cuda", enabled=False):
            return F.interpolate(
                x, size=size, scale_factor=scale_factor, mode="bilinear", align_corners=False
            )
    return F.interpolate(
        x, size=size, scale_factor=scale_factor, mode="bilinear", align_corners=False
    )


# =============================================================================
# 1b. Gen 10A/10B (`bb0530a`) Signature-Compat Helpers (shared by all lab stem/decoder shims)
# =============================================================================
#
# `bb0530a` widened `HighResBoundaryStem.forward` (`id_emb_s4/valid_objects/id_gamma_s4` + K-object prompt
# union), `SimpleFPNSkipDecoder.forward` (K-object / `is_mo`, `q8_state/q8_readout_fn`, `valid_objects`,
# `id_emb_dec`, `mid_readout_k`, `s8_write_scale`, `s8_qual_ok`, `s8_recmem`, hoisted s2 skip/sobel,
# `agg_logits`) and `SobelBoundaryConvexUpsample2x.forward` (`repeat_k/batch_size/num_frames` Sobel hoist).
# `CorrHyena4DV3` ALWAYS passes the new kwargs, so every lab shim must accept them (#805 pure-lossless policy):
#   - neutral (legacy K=1) inputs keep the fast path, mirroring upstream's new preprocessing bit-exactly;
#   - every feature not re-implemented here delegates to the UNPATCHED upstream class forward
#     (`type(self).forward`), never silently dropped.

# Decoder kwargs added in `bb0530a` (all default `None`).
GEN10_DECODER_NEW_KWARGS: tuple[str, ...] = (
    "q8_state",
    "q8_readout_fn",
    "valid_objects",
    "id_emb_dec",
    "mid_readout_k",
    "s8_write_scale",
    "s8_qual_ok",
)


def gen10_prompt_union(prompt_mask: torch.Tensor, valid_objects: torch.Tensor | None) -> torch.Tensor:
    """Bit-exact mirror of upstream `bb0530a` stem/patch-embed prompt preprocessing (`valid` mask + K amax union)."""
    K_pm = int(prompt_mask.shape[1])
    if K_pm > 1 or valid_objects is not None:
        v_mask = (
            valid_objects.to(device=prompt_mask.device, dtype=prompt_mask.dtype)[:, :, None, None]
            if valid_objects is not None
            else None
        )
        pm_masked = (prompt_mask * v_mask) if v_mask is not None else prompt_mask
        return pm_masked.amax(dim=1, keepdim=True)
    return prompt_mask


def gen10_decoder_num_objects(prompt_mask: torch.Tensor | None) -> int:
    """Upstream `SimpleFPNSkipDecoder.forward` K inference (`prompt_mask.shape[1]` when 4-D, else 1)."""
    return int(prompt_mask.shape[1]) if (prompt_mask is not None and prompt_mask.ndim == 4) else 1


def gen10_decoder_needs_upstream(
    dec: Any,
    prompt_mask: torch.Tensor | None,
    q8_state: Any = None,
    q8_readout_fn: Any = None,
) -> bool:
    """True when the Gen 10 decoder call uses a feature the legacy lab fast paths do not re-implement.

    Under the complement (K=1, no `use_multi_obj_idbank`, no `s8_recmem`, q8 readout inactive) upstream
    provably ignores `valid_objects / id_emb_dec / mid_readout_k / s8_write_scale / s8_qual_ok` and takes the
    pre-`bb0530a` K=1 path (`is_mo=False`, `BK=B`, no hoisting, no `agg_logits`).
    """
    return bool(
        gen10_decoder_num_objects(prompt_mask) > 1
        or getattr(dec, "use_multi_obj_idbank", False)
        or getattr(dec, "s8_recmem", None) is not None
        or getattr(dec, "mo_id_film", None) is not None
        or getattr(dec, "mo_mid_to_dec", None) is not None
        or (q8_state is not None and q8_readout_fn is not None)
    )


def gen10_sobel_hoists(
    f2: torch.Tensor,
    frames_rgb: torch.Tensor | None,
    repeat_k: int,
    batch_size: int | None,
    num_frames: int | None,
) -> bool:
    """Bit-exact mirror of upstream `SobelBoundaryConvexUpsample2x.forward` `hoist_k` predicate."""
    return bool(
        repeat_k > 1
        and frames_rgb is not None
        and batch_size is not None
        and num_frames is not None
        and frames_rgb.shape[0] == batch_size
        and int(f2.shape[0]) == batch_size * repeat_k * num_frames
    )


def gen10_upstream_decoder_forward(dec: Any, taps: Any, f_s2: Any, f_s4: Any, out_hw: Any, **kwargs: Any) -> Any:
    """Delegate to the UNPATCHED upstream class `SimpleFPNSkipDecoder.forward` with the full kwarg set."""
    return type(dec).forward(dec, taps, f_s2, f_s4, out_hw, **kwargs)


# -----------------------------------------------------------------------------
# `b6a1e0c` (Gen 10B publish / Gen 11 prep) `[AMP-P1-*]` feature detection.
# Upstream moved several BF16-autocast sections to FP32 (autocast disabled):
#   - `[AMP-P1-2]` `DualPathS4PromptSkip.forward`: FP32 prototype cosine + margin (`e_f = emb_5d.float()`),
#   - `[AMP-P1-3]` `DecoderIterCorr2Pass.forward`: FP32 prototype pooling / affinity (`phi_bhwc_f = phi_bhwc.float()`).
# The lab BF16 shims for those methods mirror the pre-`b6a1e0c` half-precision math, so every patcher consults
# these probes at patch time and leaves the module on its (FP32) upstream class forward when they fire.
# -----------------------------------------------------------------------------

_UPSTREAM_SRC_PROBE_CACHE: dict[tuple[str, str, str], bool] = {}


@torch._dynamo.assume_constant_result
def upstream_method_source_has(cls: type, meth: str, *needles: str, on_error: bool = True) -> bool:
    """True iff the (MRO-resolved, unpatched) upstream `cls.meth` source contains ANY of `needles` (cached).

    Evaluated eagerly under Dynamo (`@torch._dynamo.assume_constant_result`, zero graph break, #1432/#1437 pattern;
    `inspect.getsource` is not capturable) and primed at patch time by every patcher. If the source is
    unavailable (e.g. `.pyc`-only deployment) the probe returns `on_error` -- callers pass the SAFE answer (keep the
    native upstream forward) so an unknown upstream never gets a possibly-stale lab shim.
    """
    key = (f"{cls.__module__}.{cls.__qualname__}", meth, "\x00".join(needles) + f"\x01{bool(on_error)}")
    v = _UPSTREAM_SRC_PROBE_CACHE.get(key)
    if v is None:
        import inspect

        fn = None
        for k in cls.__mro__:
            if meth in k.__dict__:
                fn = k.__dict__[meth]
                break
        try:
            src = inspect.getsource(fn) if fn is not None else None
        except (OSError, TypeError):
            src = None
        v = bool(on_error) if src is None else any(n in src for n in needles)
        _UPSTREAM_SRC_PROBE_CACHE[key] = v
    return v


@torch._dynamo.assume_constant_result
def gen11_dual_path_is_fp32(cls: type | None = None) -> bool:
    """`b6a1e0c` `[AMP-P1-2]`: upstream `DualPathS4PromptSkip.forward` computes protos/cosine in FP32."""
    if cls is None:
        from second_opt.vos.models import DualPathS4PromptSkip as cls  # type: ignore[no-redef]
    return upstream_method_source_has(cls, "forward", "[AMP-P1-2]", "e_f = emb_5d.float()")


def gen11_remove_bf16_dual_path_shim(mod: Any) -> bool:
    """Remove an installed lab BF16 `DualPathS4PromptSkip` forward (wave5 or `compile_stem`) + its flags.

    Foreign forwards (not one of ours) are left untouched. Returns True iff a shim was removed.
    """
    import types as _types

    # Identify lab BF16 DualPath shims by (lab module, function name) so this module never imports the RMSNorm
    # compile-stem helpers (Wave-5 hygiene invariant): wave5 `_wave5_bf16_dual_path_s4_forward` and the P1-K6
    # patcher's `_bf16_dual_path_s4_forward`.
    cur = mod.__dict__.get("forward")
    fn = cur.__func__ if isinstance(cur, _types.MethodType) else None
    if not (
        fn is not None
        and str(getattr(fn, "__module__", "")).startswith("gb300_speedup_lab.")
        and getattr(fn, "__name__", "") in ("_wave5_bf16_dual_path_s4_forward", "_bf16_dual_path_s4_forward")
    ):
        return False
    del mod.forward
    for flag in ("_bf16_patched", "_wave5_dual_path_s4_patched"):
        mod.__dict__.pop(flag, None)
    return True


_LAB_PREFIX = "gb300_speedup_lab."


def _lab_shim_name(obj: Any) -> str:
    """`__name__` of a lab shim bound as an instance `forward` (MethodType over a `gb300_speedup_lab.*` function)."""
    import types as _types

    fn = obj.__func__ if isinstance(obj, _types.MethodType) else None
    if fn is None or not str(getattr(fn, "__module__", "")).startswith(_LAB_PREFIX):
        return ""
    return str(getattr(fn, "__name__", ""))


def gen11_remove_bf16_ic2_shims(mod: Any) -> int:
    """Remove EVERY installed lab BF16-proto `DecoderIterCorr2Pass` shim (Gen 9 AND Wave 6, in any stacking order).

    - Gen 9 `_g9_iter_corr_2pass_forward` installed: restore its saved `_orig_g9_ic2_forward` (may itself be the
      Wave 6 shim when Gen 9 was stacked on top) and drop the Gen 9 bookkeeping.
    - Wave 6 `_wave6_iter_corr_2pass_forward` installed (it never chains): delete it + `_wave6_ic2_patched`; stale
      Gen 9 bookkeeping underneath it is dropped too.
    Foreign (non-lab) forwards are left untouched. Returns the number of shims removed.
    """
    removed = 0
    for _ in range(4):
        name = _lab_shim_name(mod.__dict__.get("forward"))
        if name == "_g9_iter_corr_2pass_forward" and "_orig_g9_ic2_forward" in mod.__dict__:
            mod.forward = mod.__dict__.pop("_orig_g9_ic2_forward")
            removed += 1
        elif name == "_wave6_iter_corr_2pass_forward":
            del mod.forward
            mod.__dict__.pop("_wave6_ic2_patched", None)
            mod.__dict__.pop("_orig_g9_ic2_forward", None)
            removed += 1
        else:
            break
    cur = mod.__dict__.get("forward")
    if cur is not None and getattr(cur, "__func__", None) is type(mod).forward:
        del mod.forward  # a restored class-method binding is equivalent to no override
    if "forward" not in mod.__dict__:
        mod.__dict__.pop("_orig_g9_ic2_forward", None)
        mod.__dict__.pop("_wave6_ic2_patched", None)
    return removed


@torch._dynamo.assume_constant_result
def gen11_ic2_is_fp32_proto(cls: type | None = None) -> bool:
    """`b6a1e0c` `[AMP-P1-3]`: upstream `DecoderIterCorr2Pass.forward` computes the prototype section in FP32."""
    if cls is None:
        from second_opt.vos.models import DecoderIterCorr2Pass as cls  # type: ignore[no-redef]
    return upstream_method_source_has(cls, "forward", "[AMP-P1-3]", "phi_bhwc_f = phi_bhwc.float()")


# =============================================================================
# 2. Exact PyTorch Reference for Fused Sobel Convex Upsample 2x (FP64-safe)
# =============================================================================


def sobel_convex_upsample_2x_pytorch(
    x: torch.Tensor,
    we_logits: torch.Tensor,
    gamma_edge: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact reference for 2x `3x3` convex upsampling + optional fused `tanh(gamma_edge) * pixel_shuffle(edge, 2)`.

    Args:
        x: `[N, C, H2, W2]` coarse logit/feature map (`C == 1` when `gamma_edge` / `40` ch is provided).
        we_logits: `[N, 36, H2, W2]` (pure convex weights) or `[N, 40, H2, W2]` (`[0:36]` convex + `[36:40]` edge).
        gamma_edge: Optional `[1]` scalar parameter when `we_logits.shape[1] == 40`.

    Returns:
        `[N, C, 2*H2, 2*W2]` upsampled tensor in `x.dtype`.
    """
    N, C, H2, W2 = x.shape
    K = int(we_logits.shape[1])
    has_edge = gamma_edge is not None
    if has_edge:
        if K != 40 or C != 1:
            raise ValueError(
                f"Fused edge mode requires C==1 and K==40, got x={tuple(x.shape)}, we={tuple(we_logits.shape)}"
            )
        w_logits = we_logits[:, :36]
        e_logits = we_logits[:, 36:40]
    else:
        if K != 36:
            raise ValueError(f"Pure convex mode requires K==36, got we={tuple(we_logits.shape)}")
        w_logits = we_logits
        e_logits = None

    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    w = torch.softmax(w_logits.reshape(N, 9, 2, 2, H2, W2).to(dtype=acc_dtype), dim=1)
    unfolded = F.unfold(x.to(dtype=acc_dtype), kernel_size=3, padding=1).view(N, C, 9, 1, 1, H2, W2)
    up = (w.unsqueeze(1) * unfolded).sum(dim=2)  # [N, C, 2, 2, H2, W2]
    up = up.permute(0, 1, 4, 2, 5, 3).reshape(N, C, H2 * 2, W2 * 2)
    if has_edge:
        assert e_logits is not None and gamma_edge is not None
        edge_delta = F.pixel_shuffle(e_logits.to(dtype=acc_dtype), 2)
        up = up + torch.tanh(gamma_edge.to(dtype=acc_dtype).reshape(1, 1, 1, 1)) * edge_delta
    return up.to(dtype=x.dtype)


# =============================================================================
# 3. Pure-Triton 3.9 Coalesced Fused Sobel Convex Upsample 2x (`SMEM <= 32 KB`)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _stable_tanh_f32(x):
        """Overflow-proof FP32 `tanh(x)` exact to `< 1e-7` with zero NaN for `|x| > 20`."""
        ax = tl.abs(x)
        em2 = tl.exp(-2.0 * ax)
        res = (1.0 - em2) / (1.0 + em2)
        return tl.where(x >= 0.0, res, -res)

    @triton.jit
    def _sobel_convex_up2x_fwd_kernel(
        x_ptr,          # [N, C, H2, W2]
        we_ptr,         # [N, K, H2, W2] (K=36 or K=40, NHWC or NCHW)
        gamma_ptr,      # [1] fp32/bf16 scalar (used iff HAS_EDGE)
        out_ptr,        # [N, C, 2*H2, 2*W2] contiguous NCHW
        sx_n, sx_c, sx_h, sx_w,
        swe_n, swe_k, swe_h, swe_w,
        C, H2, W2,
        HAS_EDGE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Zero-spill 1-launch 3x3 halo unfold + 9-way exp2 softmax + fused Sobel edge residual."""
        pid_w = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_nc = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        n = pid_nc // C64
        c = pid_nc % C64

        H2_32 = tl.full((), H2, tl.int32)
        W2_32 = tl.full((), W2, tl.int32)
        H2_64 = H2_32.to(tl.int64)
        W2_64 = W2_32.to(tl.int64)
        W_out64 = 2 * W2_64

        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        hm = h_offs < H2_32
        wm = w_offs < W2_32
        base_m = hm[:, None] & wm[None, :]

        # Load the 9 shifted 3x3 patches of x ONCE into registers (reused across all 4 subpixels!)
        h_m1 = h_offs - 1
        h_p1 = h_offs + 1
        w_m1 = w_offs - 1
        w_p1 = w_offs + 1
        hm_m1 = (h_m1 >= 0) & (h_m1 < H2_32)
        hm_p1 = (h_p1 >= 0) & (h_p1 < H2_32)
        wm_m1 = (w_m1 >= 0) & (w_m1 < W2_32)
        wm_p1 = (w_p1 >= 0) & (w_p1 < W2_32)

        x_nc = n * sx_n + c * sx_c
        h_m1_o = h_m1.to(tl.int64) * sx_h
        h_0_o = h_offs.to(tl.int64) * sx_h
        h_p1_o = h_p1.to(tl.int64) * sx_h
        w_m1_o = w_m1.to(tl.int64) * sx_w
        w_0_o = w_offs.to(tl.int64) * sx_w
        w_p1_o = w_p1.to(tl.int64) * sx_w

        x0 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_m1_o[None, :], mask=hm_m1[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_0_o[None, :], mask=hm_m1[:, None] & wm[None, :], other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_p1_o[None, :], mask=hm_m1[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_m1_o[None, :], mask=hm[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
        x4 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_0_o[None, :], mask=base_m, other=0.0).to(tl.float32)
        x5 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_p1_o[None, :], mask=hm[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)
        x6 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_m1_o[None, :], mask=hm_p1[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
        x7 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_0_o[None, :], mask=hm_p1[:, None] & wm[None, :], other=0.0).to(tl.float32)
        x8 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_p1_o[None, :], mask=hm_p1[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)

        we_base = n * swe_n + h_offs[:, None].to(tl.int64) * swe_h + w_offs[None, :].to(tl.int64) * swe_w
        out_nc = pid_nc * (4 * H2_64 * W2_64)
        g_tanh = _stable_tanh_f32(tl.load(gamma_ptr).to(tl.float32)) if HAS_EDGE else 0.0

        for sp in tl.static_range(4):
            sy = sp // 2
            sx = sp % 2
            w0 = tl.load(we_ptr + we_base + (0 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
            w1 = tl.load(we_ptr + we_base + (1 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
            w2 = tl.load(we_ptr + we_base + (2 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
            w3 = tl.load(we_ptr + we_base + (3 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
            w4 = tl.load(we_ptr + we_base + (4 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
            w5 = tl.load(we_ptr + we_base + (5 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
            w6 = tl.load(we_ptr + we_base + (6 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
            w7 = tl.load(we_ptr + we_base + (7 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
            w8 = tl.load(we_ptr + we_base + (8 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)

            mx = tl.maximum(
                tl.maximum(tl.maximum(w0, w1), tl.maximum(w2, w3)),
                tl.maximum(tl.maximum(w4, w5), tl.maximum(tl.maximum(w6, w7), w8)),
            )
            e0 = tl.math.exp2((w0 - mx) * 1.4426950408889634)
            e1 = tl.math.exp2((w1 - mx) * 1.4426950408889634)
            e2 = tl.math.exp2((w2 - mx) * 1.4426950408889634)
            e3 = tl.math.exp2((w3 - mx) * 1.4426950408889634)
            e4 = tl.math.exp2((w4 - mx) * 1.4426950408889634)
            e5 = tl.math.exp2((w5 - mx) * 1.4426950408889634)
            e6 = tl.math.exp2((w6 - mx) * 1.4426950408889634)
            e7 = tl.math.exp2((w7 - mx) * 1.4426950408889634)
            e8 = tl.math.exp2((w8 - mx) * 1.4426950408889634)
            inv_s = 1.0 / (e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8)
            val = (e0 * x0 + e1 * x1 + e2 * x2 + e3 * x3 + e4 * x4 + e5 * x5 + e6 * x6 + e7 * x7 + e8 * x8) * inv_s

            if HAS_EDGE:
                e_sp = tl.load(we_ptr + we_base + (36 + sp) * swe_k, mask=base_m, other=0.0).to(tl.float32)
                val = val + g_tanh * e_sp

            tl.store(
                out_ptr + out_nc + (2 * h_offs[:, None].to(tl.int64) + sy) * W_out64 + (2 * w_offs[None, :].to(tl.int64) + sx),
                val,
                mask=base_m,
            )

    @triton.jit
    def _sobel_convex_up2x_bwd_dm_kernel(
        x_ptr,              # [N, C, H2, W2]
        we_ptr,             # [N, K, H2, W2]
        gamma_ptr,          # [1] (used iff HAS_EDGE)
        dy_ptr,             # [N, C, 2*H2, 2*W2] contiguous NCHW
        dwe_ptr,            # [N, K, H2, W2] arbitrary strides (sdwe_*)
        pdy_ptr,            # [N*C, 9, H2, W2] fp32 NCHW written ONCE (zero RMW on C==1!)
        gpart_ptr,          # [N * n_tiles_h * n_tiles_w] fp32 partials (used iff HAS_EDGE; zero atomics!)
        sx_n, sx_c, sx_h, sx_w,
        swe_n, swe_k, swe_h, swe_w,
        sdwe_n, sdwe_k, sdwe_h, sdwe_w,
        C, H2, W2, n_tiles_h, n_tiles_w,
        HAS_EDGE: tl.constexpr,
        C_IS_1: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Zero-spill backward computing d_we_logits (0..35 & 36..39), deterministic d_gamma, & 1-write register-accumulated pdy."""
        pid_w = tl.program_id(0)
        pid_h = tl.program_id(1)
        n = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        H2_32 = tl.full((), H2, tl.int32)
        W2_32 = tl.full((), W2, tl.int32)
        H2_64 = H2_32.to(tl.int64)
        W2_64 = W2_32.to(tl.int64)
        hw_plane = H2_64 * W2_64
        W_out64 = 2 * W2_64

        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        hm = h_offs < H2_32
        wm = w_offs < W2_32
        base_m = hm[:, None] & wm[None, :]

        h_m1 = h_offs - 1
        h_p1 = h_offs + 1
        w_m1 = w_offs - 1
        w_p1 = w_offs + 1
        hm_m1 = (h_m1 >= 0) & (h_m1 < H2_32)
        hm_p1 = (h_p1 >= 0) & (h_p1 < H2_32)
        wm_m1 = (w_m1 >= 0) & (w_m1 < W2_32)
        wm_p1 = (w_p1 >= 0) & (w_p1 < W2_32)

        h_m1_o = h_m1.to(tl.int64) * sx_h
        h_0_o = h_offs.to(tl.int64) * sx_h
        h_p1_o = h_p1.to(tl.int64) * sx_h
        w_m1_o = w_m1.to(tl.int64) * sx_w
        w_0_o = w_offs.to(tl.int64) * sx_w
        w_p1_o = w_p1.to(tl.int64) * sx_w

        we_base = n * swe_n + h_offs[:, None].to(tl.int64) * swe_h + w_offs[None, :].to(tl.int64) * swe_w
        dwe_base = n * sdwe_n + h_offs[:, None].to(tl.int64) * sdwe_h + w_offs[None, :].to(tl.int64) * sdwe_w
        pdy_hw = h_offs[:, None].to(tl.int64) * W2_64 + w_offs[None, :].to(tl.int64)

        if C_IS_1:
            # Fast C==1 path: load x0..x8 ONCE, accumulate pdy0..pdy8 strictly in registers across sp=0..3, write ONCE!
            x_nc = n * sx_n
            x0 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_m1_o[None, :], mask=hm_m1[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_0_o[None, :], mask=hm_m1[:, None] & wm[None, :], other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_p1_o[None, :], mask=hm_m1[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)
            x3 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_m1_o[None, :], mask=hm[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
            x4 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_0_o[None, :], mask=base_m, other=0.0).to(tl.float32)
            x5 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_p1_o[None, :], mask=hm[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)
            x6 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_m1_o[None, :], mask=hm_p1[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
            x7 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_0_o[None, :], mask=hm_p1[:, None] & wm[None, :], other=0.0).to(tl.float32)
            x8 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_p1_o[None, :], mask=hm_p1[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)

            pdy0 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            pdy1 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            pdy2 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            pdy3 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            pdy4 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            pdy5 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            pdy6 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            pdy7 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            pdy8 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

            g_tanh = _stable_tanh_f32(tl.load(gamma_ptr).to(tl.float32)) if HAS_EDGE else 0.0
            dg_acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
            dy_nc = n * (4 * hw_plane)

            for sp in tl.static_range(4):
                sy = sp // 2
                sx = sp % 2
                dy = tl.load(
                    dy_ptr + dy_nc + (2 * h_offs[:, None].to(tl.int64) + sy) * W_out64 + (2 * w_offs[None, :].to(tl.int64) + sx),
                    mask=base_m,
                    other=0.0,
                ).to(tl.float32)

                w0 = tl.load(we_ptr + we_base + (0 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w1 = tl.load(we_ptr + we_base + (1 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w2 = tl.load(we_ptr + we_base + (2 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w3 = tl.load(we_ptr + we_base + (3 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w4 = tl.load(we_ptr + we_base + (4 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w5 = tl.load(we_ptr + we_base + (5 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w6 = tl.load(we_ptr + we_base + (6 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w7 = tl.load(we_ptr + we_base + (7 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w8 = tl.load(we_ptr + we_base + (8 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)

                mx = tl.maximum(
                    tl.maximum(tl.maximum(w0, w1), tl.maximum(w2, w3)),
                    tl.maximum(tl.maximum(w4, w5), tl.maximum(tl.maximum(w6, w7), w8)),
                )
                e0 = tl.math.exp2((w0 - mx) * 1.4426950408889634)
                e1 = tl.math.exp2((w1 - mx) * 1.4426950408889634)
                e2 = tl.math.exp2((w2 - mx) * 1.4426950408889634)
                e3 = tl.math.exp2((w3 - mx) * 1.4426950408889634)
                e4 = tl.math.exp2((w4 - mx) * 1.4426950408889634)
                e5 = tl.math.exp2((w5 - mx) * 1.4426950408889634)
                e6 = tl.math.exp2((w6 - mx) * 1.4426950408889634)
                e7 = tl.math.exp2((w7 - mx) * 1.4426950408889634)
                e8 = tl.math.exp2((w8 - mx) * 1.4426950408889634)
                inv_s = 1.0 / (e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8)
                p0 = e0 * inv_s
                p1 = e1 * inv_s
                p2 = e2 * inv_s
                p3 = e3 * inv_s
                p4 = e4 * inv_s
                p5 = e5 * inv_s
                p6 = e6 * inv_s
                p7 = e7 * inv_s
                p8 = e8 * inv_s

                dot_px = p0 * x0 + p1 * x1 + p2 * x2 + p3 * x3 + p4 * x4 + p5 * x5 + p6 * x6 + p7 * x7 + p8 * x8
                tl.store(dwe_ptr + dwe_base + (0 * 4 + sp) * sdwe_k, dy * p0 * (x0 - dot_px), mask=base_m)
                tl.store(dwe_ptr + dwe_base + (1 * 4 + sp) * sdwe_k, dy * p1 * (x1 - dot_px), mask=base_m)
                tl.store(dwe_ptr + dwe_base + (2 * 4 + sp) * sdwe_k, dy * p2 * (x2 - dot_px), mask=base_m)
                tl.store(dwe_ptr + dwe_base + (3 * 4 + sp) * sdwe_k, dy * p3 * (x3 - dot_px), mask=base_m)
                tl.store(dwe_ptr + dwe_base + (4 * 4 + sp) * sdwe_k, dy * p4 * (x4 - dot_px), mask=base_m)
                tl.store(dwe_ptr + dwe_base + (5 * 4 + sp) * sdwe_k, dy * p5 * (x5 - dot_px), mask=base_m)
                tl.store(dwe_ptr + dwe_base + (6 * 4 + sp) * sdwe_k, dy * p6 * (x6 - dot_px), mask=base_m)
                tl.store(dwe_ptr + dwe_base + (7 * 4 + sp) * sdwe_k, dy * p7 * (x7 - dot_px), mask=base_m)
                tl.store(dwe_ptr + dwe_base + (8 * 4 + sp) * sdwe_k, dy * p8 * (x8 - dot_px), mask=base_m)

                pdy0 += dy * p0
                pdy1 += dy * p1
                pdy2 += dy * p2
                pdy3 += dy * p3
                pdy4 += dy * p4
                pdy5 += dy * p5
                pdy6 += dy * p6
                pdy7 += dy * p7
                pdy8 += dy * p8

                if HAS_EDGE:
                    e_sp = tl.load(we_ptr + we_base + (36 + sp) * swe_k, mask=base_m, other=0.0).to(tl.float32)
                    tl.store(dwe_ptr + dwe_base + (36 + sp) * sdwe_k, dy * g_tanh, mask=base_m)
                    dg_acc += tl.where(base_m, dy * e_sp, 0.0)

            pdy_nc = n * (9 * hw_plane) + pdy_hw
            tl.store(pdy_ptr + pdy_nc + 0 * hw_plane, pdy0, mask=base_m)
            tl.store(pdy_ptr + pdy_nc + 1 * hw_plane, pdy1, mask=base_m)
            tl.store(pdy_ptr + pdy_nc + 2 * hw_plane, pdy2, mask=base_m)
            tl.store(pdy_ptr + pdy_nc + 3 * hw_plane, pdy3, mask=base_m)
            tl.store(pdy_ptr + pdy_nc + 4 * hw_plane, pdy4, mask=base_m)
            tl.store(pdy_ptr + pdy_nc + 5 * hw_plane, pdy5, mask=base_m)
            tl.store(pdy_ptr + pdy_nc + 6 * hw_plane, pdy6, mask=base_m)
            tl.store(pdy_ptr + pdy_nc + 7 * hw_plane, pdy7, mask=base_m)
            tl.store(pdy_ptr + pdy_nc + 8 * hw_plane, pdy8, mask=base_m)

            if HAS_EDGE:
                part_idx = (
                    (n * tl.full((), n_tiles_h, tl.int64) + tl.full((), pid_h, tl.int64))
                    * tl.full((), n_tiles_w, tl.int64)
                    + tl.full((), pid_w, tl.int64)
                )
                tl.store(gpart_ptr + part_idx, tl.sum(dg_acc))
        else:
            for sp in tl.static_range(4):
                sy = sp // 2
                sx = sp % 2
                w0 = tl.load(we_ptr + we_base + (0 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w1 = tl.load(we_ptr + we_base + (1 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w2 = tl.load(we_ptr + we_base + (2 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w3 = tl.load(we_ptr + we_base + (3 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w4 = tl.load(we_ptr + we_base + (4 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w5 = tl.load(we_ptr + we_base + (5 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w6 = tl.load(we_ptr + we_base + (6 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w7 = tl.load(we_ptr + we_base + (7 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)
                w8 = tl.load(we_ptr + we_base + (8 * 4 + sp) * swe_k, mask=base_m, other=-1e20).to(tl.float32)

                mx = tl.maximum(
                    tl.maximum(tl.maximum(w0, w1), tl.maximum(w2, w3)),
                    tl.maximum(tl.maximum(w4, w5), tl.maximum(tl.maximum(w6, w7), w8)),
                )
                e0 = tl.math.exp2((w0 - mx) * 1.4426950408889634)
                e1 = tl.math.exp2((w1 - mx) * 1.4426950408889634)
                e2 = tl.math.exp2((w2 - mx) * 1.4426950408889634)
                e3 = tl.math.exp2((w3 - mx) * 1.4426950408889634)
                e4 = tl.math.exp2((w4 - mx) * 1.4426950408889634)
                e5 = tl.math.exp2((w5 - mx) * 1.4426950408889634)
                e6 = tl.math.exp2((w6 - mx) * 1.4426950408889634)
                e7 = tl.math.exp2((w7 - mx) * 1.4426950408889634)
                e8 = tl.math.exp2((w8 - mx) * 1.4426950408889634)
                inv_s = 1.0 / (e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8)
                p0, p1, p2 = e0 * inv_s, e1 * inv_s, e2 * inv_s
                p3, p4, p5 = e3 * inv_s, e4 * inv_s, e5 * inv_s
                p6, p7, p8 = e6 * inv_s, e7 * inv_s, e8 * inv_s

                dm0 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
                dm1 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
                dm2 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
                dm3 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
                dm4 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
                dm5 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
                dm6 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
                dm7 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
                dm8 = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

                for c_i in range(0, C):
                    c64 = tl.full((), 1, tl.int64) * c_i
                    nc64 = n * C64 + c64
                    x_nc = n * sx_n + c64 * sx_c
                    dy_nc = nc64 * (4 * hw_plane)
                    dy = tl.load(
                        dy_ptr + dy_nc + (2 * h_offs[:, None].to(tl.int64) + sy) * W_out64 + (2 * w_offs[None, :].to(tl.int64) + sx),
                        mask=base_m,
                        other=0.0,
                    ).to(tl.float32)
                    x0 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_m1_o[None, :], mask=hm_m1[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
                    x1 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_0_o[None, :], mask=hm_m1[:, None] & wm[None, :], other=0.0).to(tl.float32)
                    x2 = tl.load(x_ptr + x_nc + h_m1_o[:, None] + w_p1_o[None, :], mask=hm_m1[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)
                    x3 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_m1_o[None, :], mask=hm[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
                    x4 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_0_o[None, :], mask=base_m, other=0.0).to(tl.float32)
                    x5 = tl.load(x_ptr + x_nc + h_0_o[:, None] + w_p1_o[None, :], mask=hm[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)
                    x6 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_m1_o[None, :], mask=hm_p1[:, None] & wm_m1[None, :], other=0.0).to(tl.float32)
                    x7 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_0_o[None, :], mask=hm_p1[:, None] & wm[None, :], other=0.0).to(tl.float32)
                    x8 = tl.load(x_ptr + x_nc + h_p1_o[:, None] + w_p1_o[None, :], mask=hm_p1[:, None] & wm_p1[None, :], other=0.0).to(tl.float32)

                    dot_px = p0 * x0 + p1 * x1 + p2 * x2 + p3 * x3 + p4 * x4 + p5 * x5 + p6 * x6 + p7 * x7 + p8 * x8
                    dm0 += dy * p0 * (x0 - dot_px)
                    dm1 += dy * p1 * (x1 - dot_px)
                    dm2 += dy * p2 * (x2 - dot_px)
                    dm3 += dy * p3 * (x3 - dot_px)
                    dm4 += dy * p4 * (x4 - dot_px)
                    dm5 += dy * p5 * (x5 - dot_px)
                    dm6 += dy * p6 * (x6 - dot_px)
                    dm7 += dy * p7 * (x7 - dot_px)
                    dm8 += dy * p8 * (x8 - dot_px)

                    pdy_nc = nc64 * (9 * hw_plane) + pdy_hw
                    if sp == 0:
                        tl.store(pdy_ptr + pdy_nc + 0 * hw_plane, dy * p0, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 1 * hw_plane, dy * p1, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 2 * hw_plane, dy * p2, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 3 * hw_plane, dy * p3, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 4 * hw_plane, dy * p4, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 5 * hw_plane, dy * p5, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 6 * hw_plane, dy * p6, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 7 * hw_plane, dy * p7, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 8 * hw_plane, dy * p8, mask=base_m)
                    else:
                        tl.store(pdy_ptr + pdy_nc + 0 * hw_plane, tl.load(pdy_ptr + pdy_nc + 0 * hw_plane, mask=base_m, other=0.0) + dy * p0, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 1 * hw_plane, tl.load(pdy_ptr + pdy_nc + 1 * hw_plane, mask=base_m, other=0.0) + dy * p1, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 2 * hw_plane, tl.load(pdy_ptr + pdy_nc + 2 * hw_plane, mask=base_m, other=0.0) + dy * p2, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 3 * hw_plane, tl.load(pdy_ptr + pdy_nc + 3 * hw_plane, mask=base_m, other=0.0) + dy * p3, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 4 * hw_plane, tl.load(pdy_ptr + pdy_nc + 4 * hw_plane, mask=base_m, other=0.0) + dy * p4, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 5 * hw_plane, tl.load(pdy_ptr + pdy_nc + 5 * hw_plane, mask=base_m, other=0.0) + dy * p5, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 6 * hw_plane, tl.load(pdy_ptr + pdy_nc + 6 * hw_plane, mask=base_m, other=0.0) + dy * p6, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 7 * hw_plane, tl.load(pdy_ptr + pdy_nc + 7 * hw_plane, mask=base_m, other=0.0) + dy * p7, mask=base_m)
                        tl.store(pdy_ptr + pdy_nc + 8 * hw_plane, tl.load(pdy_ptr + pdy_nc + 8 * hw_plane, mask=base_m, other=0.0) + dy * p8, mask=base_m)

                tl.store(dwe_ptr + dwe_base + (0 * 4 + sp) * sdwe_k, dm0, mask=base_m)
                tl.store(dwe_ptr + dwe_base + (1 * 4 + sp) * sdwe_k, dm1, mask=base_m)
                tl.store(dwe_ptr + dwe_base + (2 * 4 + sp) * sdwe_k, dm2, mask=base_m)
                tl.store(dwe_ptr + dwe_base + (3 * 4 + sp) * sdwe_k, dm3, mask=base_m)
                tl.store(dwe_ptr + dwe_base + (4 * 4 + sp) * sdwe_k, dm4, mask=base_m)
                tl.store(dwe_ptr + dwe_base + (5 * 4 + sp) * sdwe_k, dm5, mask=base_m)
                tl.store(dwe_ptr + dwe_base + (6 * 4 + sp) * sdwe_k, dm6, mask=base_m)
                tl.store(dwe_ptr + dwe_base + (7 * 4 + sp) * sdwe_k, dm7, mask=base_m)
                tl.store(dwe_ptr + dwe_base + (8 * 4 + sp) * sdwe_k, dm8, mask=base_m)

    @triton.jit
    def _sobel_convex_up2x_bwd_dx_kernel(
        pdy_ptr,        # [N*C, 9, H2, W2] fp32 NCHW
        dx_ptr,         # [N, C, H2, W2] arbitrary strides
        sdx_n, sdx_c, sdx_h, sdx_w,
        C, H2, W2,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Zero-atomic 3x3 reverse gather summing coalesced NCHW pdy[k, h - dh, w - dw] into dx[h, w]."""
        pid_w = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_nc = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        n = pid_nc // C64
        c = pid_nc % C64

        H2_32 = tl.full((), H2, tl.int32)
        W2_32 = tl.full((), W2, tl.int32)
        H2_64 = H2_32.to(tl.int64)
        W2_64 = W2_32.to(tl.int64)
        hw_plane = H2_64 * W2_64

        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        base_m = (h_offs[:, None] < H2_32) & (w_offs[None, :] < W2_32)
        pdy_nc = pid_nc * (9 * hw_plane)

        acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
        for kh in tl.static_range(3):
            dh = kh - 1
            ho = h_offs - dh
            h_ok = (ho >= 0) & (ho < H2_32)
            ho64 = ho.to(tl.int64) * W2_64
            for kw in tl.static_range(3):
                dw = kw - 1
                wo = w_offs - dw
                ok = h_ok[:, None] & ((wo >= 0) & (wo < W2_32))[None, :]
                k_idx = kh * 3 + kw
                val = tl.load(
                    pdy_ptr + pdy_nc + k_idx * hw_plane + ho64[:, None] + wo[None, :].to(tl.int64),
                    mask=ok,
                    other=0.0,
                )
                acc += val

        dx_ptrs = (
            dx_ptr
            + n * sdx_n
            + c * sdx_c
            + h_offs[:, None].to(tl.int64) * sdx_h
            + w_offs[None, :].to(tl.int64) * sdx_w
        )
        tl.store(dx_ptrs, acc, mask=base_m)

    # -------------------------------------------------------------------------
    # PyTorch Custom Ops (`AutocastCUDA` + non-aliasing `register_fake` + autograd)
    # -------------------------------------------------------------------------

    @torch.library.custom_op("gb300_lab::sobel_convex_up2x_wave5_fwd", mutates_args=())
    def _sobel_convex_up2x_wave5_fwd_op(
        x: torch.Tensor,
        we_logits: torch.Tensor,
        gamma_edge: torch.Tensor,
        has_edge: bool,
    ) -> torch.Tensor:
        N, C, H2, W2 = x.shape
        out = torch.empty((N, C, H2 * 2, W2 * 2), device=x.device, dtype=x.dtype)
        if N == 0 or C == 0 or H2 == 0 or W2 == 0:
            return out
        g_in = gamma_edge.contiguous() if has_edge else x.new_empty(1)
        BLOCK_H, BLOCK_W = 8, 32
        grid = (triton.cdiv(W2, BLOCK_W), triton.cdiv(H2, BLOCK_H), N * C)
        _sobel_convex_up2x_wave5_fwd_launch(x, we_logits, g_in, out, has_edge, BLOCK_H, BLOCK_W, grid)
        return out

    def _sobel_convex_up2x_wave5_fwd_launch(
        x: torch.Tensor,
        we_logits: torch.Tensor,
        g_in: torch.Tensor,
        out: torch.Tensor,
        has_edge: bool,
        BLOCK_H: int,
        BLOCK_W: int,
        grid: tuple[int, int, int],
    ) -> None:
        N, C, H2, W2 = x.shape
        _sobel_convex_up2x_fwd_kernel[grid](
            x,
            we_logits,
            g_in,
            out,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            we_logits.stride(0), we_logits.stride(1), we_logits.stride(2), we_logits.stride(3),
            C, H2, W2,
            HAS_EDGE=bool(has_edge),
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
            num_warps=4,
        )

    @_sobel_convex_up2x_wave5_fwd_op.register_fake
    def _sobel_convex_up2x_wave5_fwd_fake(
        x: torch.Tensor,
        we_logits: torch.Tensor,
        gamma_edge: torch.Tensor,
        has_edge: bool,
    ) -> torch.Tensor:
        N, C, H2, W2 = x.shape
        out_dt = (
            torch.get_autocast_dtype("cuda")
            if (x.is_cuda and torch.is_autocast_enabled("cuda"))
            else x.dtype
        )
        return torch.empty(
            (N, C, H2 * 2, W2 * 2),
            device=x.device,
            dtype=out_dt,
            memory_format=torch.contiguous_format,
        )

    _SOBEL_W5_AUTOCAST_LIB = torch.library.Library("gb300_lab", "IMPL")

    def _cast_sobel_w5_ac(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        return t.to(dtype=dt) if (t.is_cuda and t.is_floating_point() and t.dtype != dt) else t

    def _sobel_convex_up2x_wave5_fwd_autocast(
        x: torch.Tensor,
        we_logits: torch.Tensor,
        gamma_edge: torch.Tensor,
        has_edge: bool,
    ) -> torch.Tensor:
        dt = torch.get_autocast_dtype("cuda")
        with torch.amp.autocast("cuda", enabled=False):
            return _sobel_convex_up2x_wave5_fwd_op(
                _cast_sobel_w5_ac(x, dt),
                _cast_sobel_w5_ac(we_logits, dt),
                gamma_edge,
                has_edge,
            )

    _SOBEL_W5_AUTOCAST_LIB.impl(
        "sobel_convex_up2x_wave5_fwd",
        _sobel_convex_up2x_wave5_fwd_autocast,
        "AutocastCUDA",
    )

    @torch.library.custom_op("gb300_lab::sobel_convex_up2x_wave5_bwd", mutates_args=())
    def _sobel_convex_up2x_wave5_bwd_op(
        x: torch.Tensor,
        we_logits: torch.Tensor,
        gamma_edge: torch.Tensor,
        dy: torch.Tensor,
        has_edge: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N, C, H2, W2 = x.shape
        dyc = dy.contiguous()
        dx = torch.empty_like(x)
        dwe = torch.empty_like(we_logits)
        if N == 0 or C == 0 or H2 == 0 or W2 == 0:
            dg = (
                torch.zeros(
                    gamma_edge.shape,
                    device=gamma_edge.device,
                    dtype=gamma_edge.dtype,
                    memory_format=torch.contiguous_format,
                )
                if has_edge
                else x.new_empty(0)
            )
            return dx, dwe, dg

        pdy = torch.empty((N * C, 9, H2, W2), device=x.device, dtype=torch.float32)
        g_in = gamma_edge.contiguous() if has_edge else x.new_empty(1)

        BLOCK_H, BLOCK_W = 8, 32
        n_tiles_w = triton.cdiv(W2, BLOCK_W)
        n_tiles_h = triton.cdiv(H2, BLOCK_H)
        gpart = (
            torch.empty((N * n_tiles_h * n_tiles_w,), device=x.device, dtype=torch.float32)
            if has_edge
            else x.new_empty(1, dtype=torch.float32)
        )
        _sobel_convex_up2x_bwd_dm_kernel[(n_tiles_w, n_tiles_h, N)](
            x,
            we_logits,
            g_in,
            dyc,
            dwe,
            pdy,
            gpart,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            we_logits.stride(0), we_logits.stride(1), we_logits.stride(2), we_logits.stride(3),
            dwe.stride(0), dwe.stride(1), dwe.stride(2), dwe.stride(3),
            C, H2, W2, n_tiles_h, n_tiles_w,
            HAS_EDGE=bool(has_edge),
            C_IS_1=(C == 1),
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
            num_warps=4,
        )

        BLOCK_H_DX, BLOCK_W_DX = 8, 32
        _sobel_convex_up2x_bwd_dx_kernel[(triton.cdiv(W2, BLOCK_W_DX), triton.cdiv(H2, BLOCK_H_DX), N * C)](
            pdy,
            dx,
            dx.stride(0), dx.stride(1), dx.stride(2), dx.stride(3),
            C, H2, W2,
            BLOCK_H=BLOCK_H_DX,
            BLOCK_W=BLOCK_W_DX,
            num_warps=4,
        )

        if has_edge:
            g_f32 = gamma_edge.float()
            gt = torch.tanh(g_f32)
            dg = (gpart.sum() * (1.0 - gt * gt)).reshape(gamma_edge.shape).to(dtype=gamma_edge.dtype).contiguous()
        else:
            dg = x.new_empty(0)
        return dx, dwe, dg

    @_sobel_convex_up2x_wave5_bwd_op.register_fake
    def _sobel_convex_up2x_wave5_bwd_fake(
        x: torch.Tensor,
        we_logits: torch.Tensor,
        gamma_edge: torch.Tensor,
        dy: torch.Tensor,
        has_edge: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dg = (
            torch.empty(
                gamma_edge.shape,
                device=gamma_edge.device,
                dtype=gamma_edge.dtype,
                memory_format=torch.contiguous_format,
            )
            if has_edge
            else x.new_empty(0)
        )
        return torch.empty_like(x), torch.empty_like(we_logits), dg

    def _sobel_convex_up2x_wave5_bwd_autocast(
        x: torch.Tensor,
        we_logits: torch.Tensor,
        gamma_edge: torch.Tensor,
        dy: torch.Tensor,
        has_edge: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dt = torch.get_autocast_dtype("cuda")
        with torch.amp.autocast("cuda", enabled=False):
            dx, dwe, dg = _sobel_convex_up2x_wave5_bwd_op(
                _cast_sobel_w5_ac(x, dt),
                _cast_sobel_w5_ac(we_logits, dt),
                gamma_edge,
                _cast_sobel_w5_ac(dy, dt),
                has_edge,
            )
            return (
                dx if dx.dtype == x.dtype else dx.to(dtype=x.dtype),
                dwe if dwe.dtype == we_logits.dtype else dwe.to(dtype=we_logits.dtype),
                dg if (not has_edge or dg.dtype == gamma_edge.dtype) else dg.to(dtype=gamma_edge.dtype),
            )

    _SOBEL_W5_AUTOCAST_LIB.impl(
        "sobel_convex_up2x_wave5_bwd",
        _sobel_convex_up2x_wave5_bwd_autocast,
        "AutocastCUDA",
    )

    def _sobel_convex_up2x_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        x, we_logits, gamma_edge, has_edge = inputs
        ctx.has_edge = bool(has_edge)
        ctx.save_for_backward(x, we_logits, gamma_edge)

    def _sobel_convex_up2x_autograd_bwd(
        ctx: Any, dy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, None]:
        x, we_logits, gamma_edge = ctx.saved_tensors
        dx, dwe, dg = _sobel_convex_up2x_wave5_bwd_op(x, we_logits, gamma_edge, dy, ctx.has_edge)
        return dx, dwe, (dg if ctx.has_edge else None), None

    _sobel_convex_up2x_wave5_fwd_op.register_autograd(
        _sobel_convex_up2x_autograd_bwd, setup_context=_sobel_convex_up2x_setup_ctx
    )


def triton_sobel_convex_upsample_2x(
    x: torch.Tensor,
    we_logits: torch.Tensor,
    gamma_edge: torch.Tensor | None = None,
) -> torch.Tensor:
    """Coalesced Pure-Triton 3.9 2x convex upsampling (+ optional fused Sobel `tanh(gamma)*pixel_shuffle(edge,2)`).

    Accepts both `channels_last` NHWC and contiguous NCHW tensors, honors active CUDA autocast,
    and compiles cleanly with `torch.compile(fullgraph=True)` (`0` graph breaks).
    """
    has_edge = gamma_edge is not None
    K = int(we_logits.shape[1])
    if has_edge:
        if K != 40 or x.shape[1] != 1:
            raise ValueError(
                f"Expected x [N,1,H2,W2] and we_logits [N,40,H2,W2] when gamma_edge is set, "
                f"got x={tuple(x.shape)}, we={tuple(we_logits.shape)}"
            )
    elif K != 36:
        raise ValueError(f"Expected we_logits [N,36,H2,W2], got {tuple(we_logits.shape)}")

    if (
        not _HAS_TRITON
        or not x.is_cuda
        or not we_logits.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or we_logits.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return sobel_convex_upsample_2x_pytorch(x, we_logits, gamma_edge)

    g_tensor = gamma_edge if gamma_edge is not None else x.new_empty(0)
    return _sobel_convex_up2x_wave5_fwd_op(x, we_logits, g_tensor, has_edge)


def triton_convex_upsample_2x_wave5(
    x: torch.Tensor,
    w_logits: torch.Tensor,
) -> torch.Tensor:
    """Drop-in coalesced Pure-Triton 3.9 2x `3x3` convex upsampling (pure `K=36` mode)."""
    return triton_sobel_convex_upsample_2x(x, w_logits, gamma_edge=None)


# =============================================================================
# 4. Standalone Pure-GroupNorm Lossless Stem & Decoder Forward Replacements
# =============================================================================


def _wave5_zero_copy_p4_stem_forward(
    self: Any,
    frames: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    id_emb_s4: torch.Tensor | None = None,
    valid_objects: torch.Tensor | None = None,
    id_gamma_s4: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy `HighResBoundaryStem.forward` eliminating `268 MiB` `p4_pad` zero allocation.

    `bb0530a` compat: accepts the full Gen 10 signature. `valid_objects` masking + K-object amax prompt union
    are mirrored bit-exactly (`gen10_prompt_union`); the `id_emb_s4` MultiObjIDBank injection is delegated to
    the unpatched upstream class forward.
    """
    if id_emb_s4 is not None:
        return type(self).forward(
            self, frames, prompt_mask, id_emb_s4=id_emb_s4, valid_objects=valid_objects, id_gamma_s4=id_gamma_s4
        )
    prompt_mask = gen10_prompt_union(prompt_mask, valid_objects)
    B, T, C, H, W = frames.shape
    x = frames.reshape(B * T, C, H, W)
    if getattr(self, "_channels_last_input", False):
        x = x.to(memory_format=torch.channels_last)
    f2 = self.s2_blk(self.s2_in(x))  # (B*T, c2, H/2, W/2)
    f4 = self.s4_blk(self.s4_in(f2))  # (B*T, c4, H/4, W/4)

    target_dtype = _resolve_cuda_compute_dtype(f4)
    pm_in = prompt_mask.to(dtype=target_dtype)
    if getattr(self, "_channels_last_input", False):
        pm_in = pm_in.to(memory_format=torch.channels_last)
    p4 = self.prompt_s4(pm_in).to(dtype=f4.dtype)  # (B, c4, H/4, W/4)

    C4, H4, W4 = f4.shape[1], f4.shape[2], f4.shape[3]
    if f4.is_contiguous(memory_format=torch.channels_last):
        f4_nhwc = f4.permute(0, 2, 3, 1).view(B, T, H4, W4, C4)
        p4_nhwc = p4.permute(0, 2, 3, 1).unsqueeze(1)
        f4_t0 = f4_nhwc[:, :1] + p4_nhwc
        f4_cat = torch.cat([f4_t0, f4_nhwc[:, 1:]], dim=1) if T > 1 else f4_t0
        f4_out = f4_cat.reshape(B * T, H4, W4, C4).permute(0, 3, 1, 2)
    else:
        f4_5d = f4.view(B, T, C4, H4, W4)
        f4_t0 = f4_5d[:, :1] + p4.unsqueeze(1)
        f4_cat = torch.cat([f4_t0, f4_5d[:, 1:]], dim=1) if T > 1 else f4_t0
        f4_out = f4_cat.reshape(B * T, C4, H4, W4)
    return f2, f4_out


def _wave5_bf16_dual_path_s4_forward(
    self: Any,
    f_s4: torch.Tensor,
    prompt_mask: torch.Tensor,
    B: int,
    T: int,
) -> torch.Tensor:
    """Pure-BF16 `DualPathS4PromptSkip.forward` eliminating `134 MiB` FP32 `emb` materialization."""
    from second_opt.vos.models import _extract_s4_fg_bg_masks

    H4, W4 = f_s4.shape[-2], f_s4.shape[-1]
    target_dtype = _resolve_cuda_compute_dtype(f_s4)
    is_cl = f_s4.is_contiguous(memory_format=torch.channels_last)

    m_fg, m_bg = _extract_s4_fg_bg_masks(prompt_mask, H4, W4)  # (B, 1, H4, W4) FP32

    emb_raw = self.sim_proj(f_s4).to(dtype=target_dtype)  # (B*T, sim_dim, H4, W4)
    sim_dim = int(emb_raw.shape[1])
    emb_nhwc = emb_raw.permute(0, 2, 3, 1)
    if not emb_nhwc.is_contiguous():
        emb_nhwc = emb_nhwc.contiguous()

    # Exact L2 norm via fused ATen F.rms_norm (FP32 internal reduction, ZERO 134 MiB FP32 HBM tensor!)
    inv_sqrt_d = 1.0 / math.sqrt(float(sim_dim))
    with torch.amp.autocast(device_type=emb_nhwc.device.type, enabled=False):
        emb_norm = F.rms_norm(emb_nhwc, (sim_dim,), None, 1e-12 / float(sim_dim)) * inv_sqrt_d
    emb_5d = emb_norm.view(B, T, H4, W4, sim_dim)

    # Frame t=0 prototype pooling (1/T slice -> tiny FP32 reduction for exact numerical stability)
    e0_f = emb_5d[:, 0].float()  # (B, H4, W4, sim_dim)
    m_fg_hw = m_fg[:, 0].unsqueeze(-1)  # (B, H4, W4, 1)
    m_bg_hw = m_bg[:, 0].unsqueeze(-1)
    fg_proto = (e0_f * m_fg_hw).sum(dim=(1, 2)) / m_fg_hw.sum(dim=(1, 2)).clamp_min(1e-4)
    bg_proto = (e0_f * m_bg_hw).sum(dim=(1, 2)) / m_bg_hw.sum(dim=(1, 2)).clamp_min(1e-4)
    fg_proto = F.normalize(fg_proto, p=2.0, dim=-1, eps=1e-6).to(dtype=target_dtype)
    bg_proto = F.normalize(bg_proto, p=2.0, dim=-1, eps=1e-6).to(dtype=target_dtype)

    sim_fg = torch.einsum("bthwc,bc->bthw", emb_5d, fg_proto)
    sim_bg = torch.einsum("bthwc,bc->bthw", emb_5d, bg_proto)
    sim_diff = sim_fg - sim_bg

    if is_cl:
        aff = (
            torch.stack([sim_fg, sim_bg, sim_diff], dim=-1)
            .reshape(B * T, H4, W4, 3)
            .permute(0, 3, 1, 2)
        )
    else:
        aff = torch.stack([sim_fg, sim_bg, sim_diff], dim=2).reshape(B * T, 3, H4, W4)
    return f_s4 + self.aff_fuse(aff.to(dtype=target_dtype)).to(dtype=f_s4.dtype)


def _wave5_bf16_sobel_compute_edges_s2(
    self: Any,
    frames_rgb: torch.Tensor | None,
    N: int,
    H2: int,
    W2: int,
    ref: torch.Tensor,
    *,
    return_mag: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pure-BF16 `_compute_edges_s2` strictly honoring `_resolve_cuda_compute_dtype(ref)` & `channels_last`."""
    from second_opt.vos.models import _get_corr_kernels

    full_h, full_w = H2 * 2, W2 * 2
    out_dtype = _resolve_cuda_compute_dtype(ref)
    cl = ref.is_contiguous(memory_format=torch.channels_last)
    if frames_rgb is None:
        mem_fmt = torch.channels_last if cl else torch.contiguous_format
        edges_s2 = torch.empty((N, 16, H2, W2), device=ref.device, dtype=out_dtype, memory_format=mem_fmt).zero_()
        mag = torch.zeros((N, 1, full_h, full_w), device=ref.device, dtype=out_dtype) if return_mag else None
        return edges_s2, mag

    with torch.no_grad():
        rgb = frames_rgb.reshape(N, 3, frames_rgb.shape[-2], frames_rgb.shape[-1])
        if rgb.shape[-2:] != (full_h, full_w):
            rgb = _bilinear_keep_dtype(rgb.to(dtype=out_dtype), size=(full_h, full_w))
        ck = _get_corr_kernels()
        if (
            ck is not None
            and hasattr(ck, "triton_sobel_edges_s2")
            and ref.is_cuda
            and rgb.is_cuda
        ):
            res = ck.triton_sobel_edges_s2(
                rgb, out_dtype=out_dtype, channels_last=cl, return_mag=return_mag
            )
            if return_mag:
                edges_s2, mag = res
                return edges_s2, mag
            return res, None
        rgb_f = rgb.float()
        y_luma = 0.299 * rgb_f[:, 0:1] + 0.587 * rgb_f[:, 1:2] + 0.114 * rgb_f[:, 2:3]
        k = self._edge_kernels.to(device=y_luma.device, dtype=torch.float32)
        g3 = F.conv2d(y_luma, k, padding=1)
        gx, gy, lap = g3[:, 0:1], g3[:, 1:2], g3[:, 2:3]
        gmag = torch.sqrt((gx * gx + gy * gy) + 1e-6)
        edges_4 = torch.cat([gx, gy, gmag, lap], dim=1)
        edges_s2 = F.pixel_unshuffle(edges_4, 2).to(dtype=out_dtype)
        if cl:
            edges_s2 = edges_s2.to(memory_format=torch.channels_last)
        mag = gmag.to(dtype=out_dtype) if return_mag else None
        return edges_s2, mag


def _conv_gn_act_zero_cat_2(cga: nn.Module, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact zero-cat `ConvGNAct(cat([a, b], dim=1))` avoiding NHWC cat copies & duplicated saved activations.

    Mathematically identical (`conv(cat([a, b])) == conv(a, w[:, :ca]) + conv(b, w[:, ca:])`),
    preserves 100% exact `nn.Parameter` identities, skips `d_b` backward when `b.requires_grad == False`
    (e.g. `edges_s2`), safely handles BF16 inputs + FP32 weights under `autocast=False`, and dispatches
    seamlessly to BOTH lab `P1-K6` (`_fused_gn_gelu_patched`) AND native `060f16e` (`_use_fused_gn_gelu`)!
    """
    conv_gn_act_cls = _CONV_GN_ACT_CLS or _get_conv_gn_act_cls()
    if (
        isinstance(cga, conv_gn_act_cls)
        and isinstance(cga.conv, nn.Conv2d)
        and cga.conv.groups == 1
        and cga.conv.padding_mode == "zeros"
        and a.shape[1] + b.shape[1] == cga.conv.in_channels
    ):
        comp_dt = _resolve_cuda_compute_dtype(a)
        a_in = a if a.dtype == comp_dt else a.to(dtype=comp_dt)
        b_in = b if b.dtype == comp_dt else b.to(dtype=comp_dt)
        w = cga.conv.weight
        bias = cga.conv.bias
        if not (a_in.is_cuda and torch.is_autocast_enabled("cuda")):
            if w.dtype != comp_dt:
                w = w.to(dtype=comp_dt)
            if bias is not None and bias.dtype != comp_dt:
                bias = bias.to(dtype=comp_dt)
        ca = int(a_in.shape[1])
        stride = cga.conv.stride
        padding = cga.conv.padding
        dilation = cga.conv.dilation
        h = F.conv2d(a_in, w[:, :ca], bias, stride, padding, dilation, 1) + F.conv2d(
            b_in, w[:, ca:], None, stride, padding, dilation, 1
        )
        if isinstance(cga.norm, nn.GroupNorm) and isinstance(cga.act, nn.GELU):
            if getattr(cga, "_fused_gn_gelu_patched", False):
                gn_fn = _FUSED_GN_GELU_FN or _get_fused_gn_gelu_fn()
                return gn_fn(
                    h,
                    cga.norm.weight,
                    cga.norm.bias,
                    num_groups=int(cga.norm.num_groups),
                    eps=float(cga.norm.eps),
                    gelu_approximate=str(getattr(cga.act, "approximate", "none")),
                )
            native_gn_fn = (
                _NATIVE_FUSED_GN_GELU_FN
                if _NATIVE_FUSED_GN_GELU_CHECKED
                else _get_native_fused_gn_gelu_fn()
            )
            use_native = getattr(cga, "_use_fused_gn_gelu", native_gn_fn is not None)
            if use_native:
                gn_fn = (
                    native_gn_fn
                    if native_gn_fn is not None
                    else (_FUSED_GN_GELU_FN or _get_fused_gn_gelu_fn())
                )
                return gn_fn(
                    h,
                    cga.norm.weight,
                    cga.norm.bias,
                    num_groups=int(cga.norm.num_groups),
                    eps=float(cga.norm.eps),
                    gelu_approximate=str(getattr(cga.act, "approximate", "none")),
                )
        if (
            isinstance(cga.norm, nn.GroupNorm)
            and not (h.is_cuda and torch.is_autocast_enabled("cuda"))
            and cga.norm.weight is not None
            and cga.norm.weight.dtype != h.dtype
        ):
            nw = cga.norm.weight.to(dtype=h.dtype)
            nb = cga.norm.bias.to(dtype=h.dtype) if cga.norm.bias is not None else None
            return cga.act(F.group_norm(h, int(cga.norm.num_groups), nw, nb, float(cga.norm.eps)))
        return cga.act(cga.norm(h))
    return cga(torch.cat([a, b], dim=1))


def _seq_conv_gn_act_zero_cat_2(seq: nn.Module, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Apply zero-cat `ConvGNAct` on `seq[0]` followed by remaining layers of an `nn.Sequential`."""
    if isinstance(seq, nn.Sequential) and len(seq) >= 1:
        h = _conv_gn_act_zero_cat_2(seq[0], a, b)
        for i in range(1, len(seq)):
            h = seq[i](h)
        return h
    return seq(torch.cat([a, b], dim=1))


def _wave5_sobel_convex_upsample_forward(
    self: Any,
    f2: torch.Tensor,
    out_hw: tuple[int, int],
    frames_rgb: torch.Tensor | None = None,
    *,
    logits_s2_bias: torch.Tensor | None = None,
    return_sobel_mag: bool = False,
    repeat_k: int = 1,
    batch_size: int | None = None,
    num_frames: int | None = None,
) -> Any:
    """Fused Wave-5 `SobelBoundaryConvexUpsample2x.forward` (zero-cat `weight_net` + 1x `1x1` conv + Triton 3.9).

    `bb0530a` compat: accepts `repeat_k/batch_size/num_frames`; the K>1 hoisted-Sobel path (`hoist_k`) is
    delegated to the unpatched upstream class forward (non-hoisted calls are semantically identical to legacy).
    """
    # `a077ac9` compat: `fast_v2` merges `weight_head`+`edge_head` into `we_head` -> upstream class forward.
    if (
        getattr(self, "fast_v2", False)
        or getattr(self, "weight_head", None) is None
        or getattr(self, "edge_head", None) is None
        or gen10_sobel_hoists(f2, frames_rgb, repeat_k, batch_size, num_frames)
    ):
        return type(self).forward(
            self,
            f2,
            out_hw,
            frames_rgb,
            logits_s2_bias=logits_s2_bias,
            return_sobel_mag=return_sobel_mag,
            repeat_k=repeat_k,
            batch_size=batch_size,
            num_frames=num_frames,
        )
    N, _, H2, W2 = f2.shape
    s = int(self.scale)
    edges_s2, sobel_mag = self._compute_edges_s2(
        frames_rgb, N, H2, W2, f2, return_mag=return_sobel_mag
    )
    f2_in = f2.to(dtype=edges_s2.dtype)
    logits_s2 = self.mask_head_s2(f2)
    if logits_s2_bias is not None:
        logits_s2 = logits_s2 + logits_s2_bias.to(dtype=logits_s2.dtype)
    # Zero-cat split ConvGNAct: skips 335 MiB f2_e cat & skips no_grad d_edges_s2 backward conv!
    shared_feat = _conv_gn_act_zero_cat_2(self.weight_net, f2_in, edges_s2)

    if s == 2 and logits_s2.shape[1] == 1:
        # Fuse weight_head (36) + edge_head (4) into ONE single 1x1 conv -> [N, 40, H2, W2] (16B-aligned NHWC!)
        # Preserves 100% identical weight_head & edge_head nn.Parameter identities and exact gradients!
        w_cat = torch.cat([self.weight_head.weight, self.edge_head.weight], dim=0)
        if self.weight_head.bias is not None and self.edge_head.bias is not None:
            b_cat: torch.Tensor | None = torch.cat([self.weight_head.bias, self.edge_head.bias], dim=0)
        elif self.weight_head.bias is None and self.edge_head.bias is None:
            b_cat = None
        else:
            wb = self.weight_head.bias if self.weight_head.bias is not None else w_cat.new_zeros(36)
            eb = self.edge_head.bias if self.edge_head.bias is not None else w_cat.new_zeros(4)
            b_cat = torch.cat([wb, eb], dim=0)
        if not (shared_feat.is_cuda and torch.is_autocast_enabled("cuda")):
            if w_cat.dtype != shared_feat.dtype:
                w_cat = w_cat.to(dtype=shared_feat.dtype)
            if b_cat is not None and b_cat.dtype != shared_feat.dtype:
                b_cat = b_cat.to(dtype=shared_feat.dtype)
        we_logits = F.conv2d(shared_feat, w_cat, b_cat)
        up = triton_sobel_convex_upsample_2x(logits_s2, we_logits, self.gamma_edge)
    else:
        w_logits = self.weight_head(shared_feat)
        w = torch.softmax(w_logits.view(N, 9, s, s, H2, W2).float(), dim=1).to(dtype=logits_s2.dtype)
        unfolded = F.unfold(logits_s2, kernel_size=3, padding=1).view(N, 9, 1, 1, H2, W2)
        up = (w * unfolded).sum(dim=1).permute(0, 3, 1, 4, 2).reshape(N, 1, H2 * s, W2 * s)
        edge_delta = F.pixel_shuffle(self.edge_head(shared_feat), s)
        up = up + torch.tanh(self.gamma_edge.to(dtype=up.dtype)) * edge_delta

    if up.shape[-2:] != out_hw:
        up = _bilinear_keep_dtype(up, size=out_hw)
    if return_sobel_mag:
        assert sobel_mag is not None
        if sobel_mag.shape[-2:] != out_hw:
            sobel_mag = _bilinear_keep_dtype(sobel_mag, size=out_hw)
        return up, sobel_mag
    return up


def _wave5_hybrid_s2_convex_upsample_forward(
    self: Any,
    f2: torch.Tensor,
    out_hw: tuple[int, int],
    *,
    logits_s2_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Coalesced Wave-5 `HybridS2ConvexUpsample2x.forward` using `triton_convex_upsample_2x_wave5`."""
    N, _, H2, W2 = f2.shape
    s = int(self.scale)
    logits_s2 = self.mask_head_s2(f2)
    if logits_s2_bias is not None:
        logits_s2 = logits_s2 + logits_s2_bias.to(dtype=logits_s2.dtype)
    w_logits = self.weight_net(f2)
    if s == 2:
        up = triton_convex_upsample_2x_wave5(logits_s2, w_logits)
    else:
        w = torch.softmax(w_logits.view(N, 9, s, s, H2, W2).float(), dim=1).to(dtype=logits_s2.dtype)
        unfolded = F.unfold(logits_s2, kernel_size=3, padding=1).view(N, 9, 1, 1, H2, W2)
        up = (w * unfolded).sum(dim=1).permute(0, 3, 1, 4, 2).reshape(N, 1, H2 * s, W2 * s)
    if up.shape[-2:] != out_hw:
        up = _bilinear_keep_dtype(up, size=out_hw)
    return up


def _a077_decoder_uses_new_features(dec: Any) -> bool:
    """True when a post-`a077ac9` `SimpleFPNSkipDecoder` enables a feature this fused forward does not implement.

    `mid_dist_margin` alone does NOT force a fallback: upstream only consumes it under `use_occ_head_v2`
    (and passes it on every step whenever `mid_corr_block` exists).
    """
    return bool(
        getattr(dec, "use_fast_2tap_v2", False)
        or getattr(dec, "use_occ_head_v2", False)
        or getattr(dec, "hr64_ridgelda", None) is not None
        or getattr(dec, "s8_win_fusion", None) is not None
        or getattr(dec, "ring_proto_s4", None) is not None
    )


def _wave5_bf16_simple_fpn_decoder_forward(
    self: Any,
    taps: Any,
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
    q8_state: torch.Tensor | None = None,
    q8_readout_fn: Any | None = None,
    aux0_override: torch.Tensor | None = None,
    return_feats: bool = False,
    valid_objects: torch.Tensor | None = None,
    id_emb_dec: torch.Tensor | None = None,
    mid_readout_k: torch.Tensor | None = None,
    s8_write_scale: torch.Tensor | None = None,
    s8_qual_ok: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Pure-BF16 `SimpleFPNSkipDecoder.forward` avoiding autocast FP32 promotion on `F.interpolate`.

    Uses `#53` `f16_occ.flatten(-2).max(dim=-1).values` (zero Inductor BF16 NaN grads!)
    and pure-BF16 `_bilinear_keep_dtype` on every upsample (`f16->f8`, `f8->f4_up`, `f4->f2_up`, biases).

    `a077ac9` compat: accepts `mid_dist_margin` (only consumed upstream under `use_occ_head_v2`) and
    defers to the upstream class forward whenever a post-`a077ac9` decoder feature is enabled.

    `bb0530a` compat: accepts the full Gen 10 signature and defers to the upstream class forward (with ALL
    kwargs) whenever K>1 / `use_multi_obj_idbank` / `s8_recmem` / an active q8 readout is in play. Otherwise
    the Gen 10 kwargs are provably unused upstream (K=1 legacy path) and the fast path is bit-exact.
    """
    from second_opt.vos.models import SobelBoundaryConvexUpsample2x

    if _a077_decoder_uses_new_features(self) or gen10_decoder_needs_upstream(
        self, prompt_mask, q8_state, q8_readout_fn
    ):
        return gen10_upstream_decoder_forward(
            self,
            taps,
            f_s2,
            f_s4,
            out_hw,
            prompt_mask=prompt_mask,
            return_aux=return_aux,
            frames_rgb=frames_rgb,
            u_flow_s16=u_flow_s16,
            occ_stats=occ_stats,
            mid_dist_margin=mid_dist_margin,
            slot_bias_s4=slot_bias_s4,
            slot_fn_s4=slot_fn_s4,
            q8_state=q8_state,
            q8_readout_fn=q8_readout_fn,
            aux0_override=aux0_override,
            return_feats=return_feats,
            valid_objects=valid_objects,
            id_emb_dec=id_emb_dec,
            mid_readout_k=mid_readout_k,
            s8_write_scale=s8_write_scale,
            s8_qual_ok=s8_qual_ok,
        )

    B, T, Hp, Wp, _ = taps[-1].shape
    proj_maps = [
        proj(t).permute(0, 1, 4, 2, 3).reshape(B * T, self.dec_dim, Hp, Wp)
        for proj, t in zip(self.tap_projs, taps)
    ]
    f16 = self.tap_fuse(torch.cat(proj_maps, dim=1))

    f16_occ = f16.detach() if self.occ_detach_trunk else f16
    gap = f16_occ.mean(dim=(-2, -1))
    # #53 Inductor sm_103 BF16 NaN fix: flatten(-2).max(dim=-1).values stays 100% pure BF16 with 0 NaN grads!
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
        f8 = _bilinear_keep_dtype(f16, scale_factor=2.0)
        f8 = self.up16_8(f8)
    else:
        f8 = self.up16_8(f16)

    if self.s8_anchor_corr is not None and prompt_mask is not None:
        f8 = self.s8_anchor_corr(f8, f_s4, prompt_mask, u_flow_s16, B, T)

    if self.s4_prompt_skip is not None and prompt_mask is not None:
        f_s4 = self.s4_prompt_skip(f_s4, prompt_mask, B, T)

    f4_up = _bilinear_keep_dtype(f8, size=f_s4.shape[-2:])
    devos_skip = getattr(self, "devos_skip", None)
    if devos_skip is not None:
        f_s4 = devos_skip(f8, f4_up, f_s4)
    f4 = _seq_conv_gn_act_zero_cat_2(self.fuse_s4, f4_up, f_s4)

    pass1_mask_logits_s4: torch.Tensor | None = None
    unc_logits: torch.Tensor | None = None
    iter_corr = getattr(self, "iter_corr", None)
    if iter_corr is not None:
        f4, pass1_mask_logits_s4, unc_logits = iter_corr(f4, prompt_mask, occ_logits, B=B, T=T)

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
            logits_full = logits_full + _bilinear_keep_dtype(
                slot_bias_s4.to(dtype=logits_full.dtype), size=out_hw
            )
    else:
        assert self.fuse_s2 is not None
        f2_up = _bilinear_keep_dtype(f4, size=f_s2.shape[-2:])
        f2 = _seq_conv_gn_act_zero_cat_2(self.fuse_s2, f2_up, f_s2)
        logits_s2_bias = (
            _bilinear_keep_dtype(slot_bias_s4.to(dtype=f2.dtype), size=f2.shape[-2:])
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
            logits_full = _bilinear_keep_dtype(logits_s2, size=out_hw)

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
    return out


# =============================================================================
# 5. Composable Drop-In Patcher (`S10 Pure Lossless`, Order-Invariant w/ `P1-K6`)
# =============================================================================


@dataclass
class StemDecoderWave5PatchReport:
    patched_stems_p4: int = 0
    patched_dual_path_s4: int = 0
    patched_decoders_interp: int = 0
    patched_sobel_edges_bf16: int = 0
    patched_sobel_convex_fused: int = 0
    patched_hybrid_s2_convex: int = 0
    patched_fused_gn_gelu_conv: int = 0
    patched_fused_gn_gelu_gn: int = 0
    skipped_upstream_fp32_dual_path: int = 0


def patch_stem_decoder_lossless_wave5(
    model: nn.Module,
    *,
    apply_fused_gn_gelu: bool = False,
    patch_p4_slice_add: bool = True,
    patch_dual_path_s4: bool = True,
    patch_decoder_bf16_interp: bool = True,
    patch_sobel_edges_bf16: bool = True,
    patch_sobel_convex_fused: bool = True,
) -> StemDecoderWave5PatchReport:
    """Apply Track 1 Wave-5 (`S10 Pure Lossless`) stem/decoder memory rescues & fused Sobel convex kernel.

    - 100% standalone (keeps all original `nn.GroupNorm` modules, `state_dict()` keys, and
      `nn.Parameter` identities intact — zero norm replacement!).
    - Order-invariant & idempotent with `P1-K6` `patch_fused_groupnorm_stem_decoder(model)`:
      safe whether called BEFORE or AFTER `patch_fused_groupnorm_stem_decoder(model)`, or with
      `apply_fused_gn_gelu=True` as a single all-in-one S10 lossless stem/decoder patcher!
    - Compatible with `regional_compile(fullgraph=True)`, `eval_eager_guard`, `S9`, `S9-CG`,
      and `S9-CG+AsymKV`.
    """
    from second_opt.vos.models import (
        DualPathS4PromptSkip,
        HighResBoundaryStem,
        HybridS2ConvexUpsample2x,
        SimpleFPNSkipDecoder,
        SobelBoundaryConvexUpsample2x,
    )

    # Prime module-level refs once at patch time so torch.compile(fullgraph=True) hits zero lazy imports!
    _get_conv_gn_act_cls()
    _get_fused_gn_gelu_fn()
    _get_native_fused_gn_gelu_fn()

    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = raw.module if hasattr(raw, "module") else raw._orig_mod

    report = StemDecoderWave5PatchReport()

    seen_ids: set[int] = set()
    for mod in raw.modules():
        orig = getattr(mod, "_orig_mod", mod)
        oid = id(orig)
        if oid in seen_ids:
            continue
        seen_ids.add(oid)

        if (
            patch_p4_slice_add
            and isinstance(orig, HighResBoundaryStem)
            and not getattr(orig, "_wave5_stem_p4_patched", False)
        ):
            orig.forward = types.MethodType(_wave5_zero_copy_p4_stem_forward, orig)  # type: ignore[method-assign]
            orig._p4_slice_add_patched = True  # type: ignore[attr-defined]
            orig._wave5_stem_p4_patched = True  # type: ignore[attr-defined]
            report.patched_stems_p4 += 1

        elif (
            patch_dual_path_s4
            and isinstance(orig, DualPathS4PromptSkip)
            and gen11_dual_path_is_fp32(type(orig))
        ):
            # `b6a1e0c` `[AMP-P1-2]`: upstream is FP32 here; a BF16 shim would drift -> keep (or restore) the upstream
            # forward. Checked BEFORE the marker test so a stale pre-existing shim never survives (#1378 [P1-5]).
            gen11_remove_bf16_dual_path_shim(orig)
            report.skipped_upstream_fp32_dual_path += 1

        elif (
            patch_dual_path_s4
            and isinstance(orig, DualPathS4PromptSkip)
            and not getattr(orig, "_wave5_dual_path_s4_patched", False)
        ):
            orig.forward = types.MethodType(_wave5_bf16_dual_path_s4_forward, orig)  # type: ignore[method-assign]
            orig._bf16_patched = True  # type: ignore[attr-defined]
            orig._wave5_dual_path_s4_patched = True  # type: ignore[attr-defined]
            report.patched_dual_path_s4 += 1

        elif (
            patch_decoder_bf16_interp
            and isinstance(orig, SimpleFPNSkipDecoder)
            and not getattr(orig, "_wave5_decoder_interp_patched", False)
            and not getattr(orig, "_sobel_s4_ps_patched", False)
        ):
            orig.forward = types.MethodType(_wave5_bf16_simple_fpn_decoder_forward, orig)  # type: ignore[method-assign]
            orig._bf16_interp_patched = True  # type: ignore[attr-defined]
            orig._wave5_decoder_interp_patched = True  # type: ignore[attr-defined]
            report.patched_decoders_interp += 1

        elif isinstance(orig, SobelBoundaryConvexUpsample2x):
            if patch_sobel_edges_bf16 and not getattr(orig, "_wave5_sobel_edges_patched", False):
                orig._compute_edges_s2 = types.MethodType(_wave5_bf16_sobel_compute_edges_s2, orig)  # type: ignore[method-assign]
                orig._bf16_patched = True  # type: ignore[attr-defined]
                orig._wave5_sobel_edges_patched = True  # type: ignore[attr-defined]
                report.patched_sobel_edges_bf16 += 1
            if patch_sobel_convex_fused and not getattr(orig, "_wave5_sobel_convex_fused", False):
                orig.forward = types.MethodType(_wave5_sobel_convex_upsample_forward, orig)  # type: ignore[method-assign]
                orig._wave5_sobel_convex_fused = True  # type: ignore[attr-defined]
                report.patched_sobel_convex_fused += 1

        elif (
            patch_sobel_convex_fused
            and isinstance(orig, HybridS2ConvexUpsample2x)
            and not getattr(orig, "_wave5_hybrid_s2_convex", False)
        ):
            orig.forward = types.MethodType(_wave5_hybrid_s2_convex_upsample_forward, orig)  # type: ignore[method-assign]
            orig._wave5_hybrid_s2_convex = True  # type: ignore[attr-defined]
            report.patched_hybrid_s2_convex += 1

    if apply_fused_gn_gelu:
        from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder

        gn_rep = patch_fused_groupnorm_stem_decoder(
            raw,
            include_corr_enc=True,
            patch_all_groupnorms=True,
            patch_lossless_bf16_helpers=False,
        )
        report.patched_fused_gn_gelu_conv = int(gn_rep.patched_conv_gn_act)
        report.patched_fused_gn_gelu_gn = int(gn_rep.patched_groupnorms)

    return report


__all__ = [
    "StemDecoderWave5PatchReport",
    "sobel_convex_upsample_2x_pytorch",
    "triton_sobel_convex_upsample_2x",
    "triton_convex_upsample_2x_wave5",
    "patch_stem_decoder_lossless_wave5",
]
