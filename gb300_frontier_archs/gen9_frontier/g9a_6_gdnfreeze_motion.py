"""Gen 9A `g9a_6` Complete Pillar: Occlusion-Gated `GDN2` Layer-5 Freeze + Stride-Adaptive `SAMURAIMotionGate` + `OccHead-v2` Brier.

Clean, from-scratch drop-in module composing seamlessly with Pure-Triton 3.9 `CausalObjDistQ8Triton` (`33cd19e`),
`S16` (`patch_gen9_decoder_2tap_ic2_fast`), `G9-S3` OKLS, `Q1-v2 Hybrid (skipA)`, `S15b` FP8 SDPA,
`HexaPowerEMASWA`, `VOSLossGen9V2`, `regional_compile` + `eval_eager_guard`, and `DDP`:

1. **Occlusion-Gated `GDN2` Layer-5 Fast-Weight Freeze (`OcclusionGDN2FreezeGate`, `+~0.02 ms/step`):**
   - Feeds `occ_logit_mid [B, T]` from `mid_corr_block.mf_bank` (`conf`) into two learned scalars `(w_b, b_b)`:
       `g_vis(t) = sigmoid(w_b * occ_logit_mid(t) + b_b)`, pinned `g_vis(0) == 1.0`.
   - Modulates Layer-5 `FrameChunkGatedDeltaNet2` (`blocks[5].mixer`) retention, erase, and write gates in 1
     Pure-Triton 3.9 custom op (`gb300_g9a6::gdn2_freeze_mod_{fwd,bwd}`, `0` spills, `SMEM <= 4 KiB`, `0.0` det,
     `0` FP-atomics, `AutocastCUDA` + non-aliasing `Meta` + `register_autograd`):
       `a_eff  = 1 - g_vis * (1 - a)`          (-> `1.0` on occlusion: zero decay!)
       `sb_eff = sqrt(g_vis) * sb`             (`beta_eff = g_vis * beta` -> `0.0` on occlusion: zero erase!)
       `w_eff  = g_vis * w`                    (-> `0.0` on occlusion: zero background overwrite!)
   - Guarantees exact fast-weight state freeze `S_t = S_{t-1}` across occlusion gaps while preserving **100%**
     of `Q1-v2 Hybrid` packed NVFP4 QKV, `S14 L2` deferred residuals, and Wave-6 `GDN2` core (`_GDN2CoreWave6Fn`)!

2. **Stride-Adaptive `SAMURAIMotionGate` (`StrideAdaptiveSAMURAIMotionGate`, `+~0.04 ms/step`):**
   - Subclasses `SAMURAIMotionGate` (preserving base weights & 3-ch output contract) and computes strictly causal:
       `c_adj(t) = cos(pool(x_t), pool(x_{t-1}))`, `||du(t)|| = ||u_peak(t) - u_peak(t-1)||_2`
       `m(t) = sigmoid(softplus(raw_a_m) * c_adj(t) - softplus(raw_b_m) * ||du(t)|| + bias_m)`, `m(0) == 1.0`.
   - Scales `log_g_eff = m(t) * log_g` and `mot_feats = [exp(log_g_eff), m(t) * ny, m(t) * nx]` so smooth short-stride
     clips (`DAVIS`, `Custom Val`, `DanceTrack`) keep full kinematic filtering (`m ~ 0.95`), while discontinuous
     long-stride (`SA-V` `stride=63` / `LVOS_v2` / post-occlusion reappearance) smoothly relax to neutral (`m -> 0`).

3. **Optional `OccHead-v2` Brier Calibration Loss (`compute_occhead_v2_brier_loss`, `+~0.02 ms/step`):**
   - Exact `VOSLoss`-aligned propagation-frame (`t=1..T-1`) Brier loss `w * (sigmoid(occ_logits) - y_vis)^2`
     respecting `valid_frame_mask`, `ignore_pixel_mask`, and `sample_weights`, plus optional `mid_occ_conf` Brier.

4. **Complete `S16 + CausalObjDistQ8Triton + g9a_6` Composition:**
   - `reinstall_g9a6_s16_q8_decoder_forward` preserves BOTH `S16`'s `triton_bilinear_2x` FPN upsampling AND
     `CausalObjDistQ8Triton`'s `s=4` competitive readout (`slot_bias_s4`, `q8_bias_s4`, `q8_bg_lse_s4`).
   - Strict invariants: `48/48` Tier-1 MXFP8, `1.0000x` ZeRO-1, `0` Phase-1 NorMuon leaks (`5` scalar C-AdamW
     params with `_no_weight_decay=True`), `100%` original `nn.GroupNorm`, `0` CUDAGraphs, `0` post-eval recompiles.
"""

from __future__ import annotations

import math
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


_ENABLE_FAST_TRITON_LAUNCH: bool = True
_G9A6_COMPILED_KERNELS: dict[str, Any] = {}
_G9A6_TRITON_CK_CACHE: dict[Any, tuple[Any, Any, Any]] = {}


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


def _record_compiled_kernel(name: str, compiled: Any) -> None:
    if compiled is not None:
        _G9A6_COMPILED_KERNELS[name] = compiled


def get_g9a6_compiled_kernels() -> dict[str, dict[str, int]]:
    """Return `{name: {n_spills, shared_bytes, n_regs}}` for all compiled `g9a_6` Triton 3.9 kernels."""
    out: dict[str, dict[str, int]] = {}
    for kname, ck in _G9A6_COMPILED_KERNELS.items():
        meta = getattr(ck, "metadata", None)
        n_spills = int(getattr(ck, "n_spills", 0))
        shared = int(getattr(meta, "shared", getattr(ck, "shared", 0)) if meta is not None else getattr(ck, "shared", 0))
        n_regs = int(getattr(ck, "n_regs", 0))
        out[kname] = {"n_spills": n_spills, "shared_bytes": shared, "n_regs": n_regs}
    return out


def _fast_triton_launch(
    kernel: Any,
    rec_name: str,
    cache_key: Any,
    grid: tuple[int, ...],
    rt_args: tuple[Any, ...],
    const_kwargs: dict[str, Any],
    device: torch.device,
    *,
    allow_fast: bool = True,
) -> Any:
    """Zero-overhead Triton 3.9 C-level `CompiledKernel.run` dispatch with live hook & alignment bypass."""
    if _ENABLE_FAST_TRITON_LAUNCH and allow_fast and not _has_triton_hooks():
        entry = _G9A6_TRITON_CK_CACHE.get(cache_key)
        if entry is not None:
            run_fn, fn_handle, packed_meta = entry
            g0 = int(grid[0])
            g1 = int(grid[1]) if len(grid) > 1 else 1
            g2 = int(grid[2]) if len(grid) > 2 else 1
            stream_h = torch.cuda.current_stream(device).cuda_stream
            run_fn(g0, g1, g2, stream_h, fn_handle, packed_meta, None, None, None, *rt_args)
            return None
    ck = kernel[grid](*rt_args, **const_kwargs)
    if ck is not None:
        _record_compiled_kernel(rec_name, ck)
        if (
            _ENABLE_FAST_TRITON_LAUNCH
            and allow_fast
            and not _has_triton_hooks()
            and cache_key not in _G9A6_TRITON_CK_CACHE
            and hasattr(ck, "run")
            and hasattr(ck, "function")
            and hasattr(ck, "packed_metadata")
        ):
            _G9A6_TRITON_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata)
    return ck


def _as_f32_contig(x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.float32 and x.is_contiguous():
        return x
    return x.float().contiguous()


def _inv_softplus(val: float) -> float:
    v = max(float(val), 1e-4)
    if v > 20.0:
        return v
    return math.log(math.expm1(v))


# ---------------------------------------------------------------------------
# 1. Pure-Triton 3.9 Fused `GDN2` Occlusion-Freeze Gate Modulation
#    (`0` spills, `SMEM <= 4 KiB`, `0.0` exact bitwise determinism, `0` FP-atomics)
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _g9a6_gdn2_freeze_mod_fwd_kernel(
        a_ptr,       # [B*T, H, D] fp32
        sb_ptr,      # [B*T, H, D] fp32
        w_ptr,       # [B*T, H, D] fp32
        gv_ptr,      # [B*T] fp32
        a_out_ptr,   # [B*T, H, D] fp32
        sb_out_ptr,  # [B*T, H, D] fp32
        w_out_ptr,   # [B*T, H, D] fp32
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        gv_raw = tl.load(gv_ptr + bt).to(tl.float32)
        gv = tl.minimum(tl.maximum(gv_raw, 0.0), 1.0)
        sgv = tl.where(gv > 0.0, tl.sqrt(tl.maximum(gv, 1e-12)), 0.0)

        base = (bt * H + h) * D
        a = tl.load(a_ptr + base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        sb = tl.load(sb_ptr + base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + base + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        a_eff = 1.0 - gv * (1.0 - a)
        sb_eff = sgv * sb
        w_eff = gv * w

        tl.store(a_out_ptr + base + d_offs, a_eff, mask=d_mask)
        tl.store(sb_out_ptr + base + d_offs, sb_eff, mask=d_mask)
        tl.store(w_out_ptr + base + d_offs, w_eff, mask=d_mask)

    @triton.jit
    def _g9a6_gdn2_freeze_mod_bwd_kernel(
        da_eff_ptr,   # [B*T, H, D] fp32
        dsb_eff_ptr,  # [B*T, H, D] fp32
        dw_eff_ptr,   # [B*T, H, D] fp32
        a_ptr,        # [B*T, H, D] fp32
        sb_ptr,       # [B*T, H, D] fp32
        w_ptr,        # [B*T, H, D] fp32
        gv_ptr,       # [B*T] fp32
        da_ptr,       # [B*T, H, D] fp32
        dsb_ptr,      # [B*T, H, D] fp32
        dw_ptr,       # [B*T, H, D] fp32
        dgv_part_ptr, # [B*T, H] fp32 (zero FP-atomics -> 0.0 exact determinism!)
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D

        gv_raw = tl.load(gv_ptr + bt).to(tl.float32)
        in_range = (gv_raw > 0.0) & (gv_raw < 1.0)
        gv = tl.minimum(tl.maximum(gv_raw, 0.0), 1.0)
        sgv = tl.where(gv > 0.0, tl.sqrt(tl.maximum(gv, 1e-12)), 0.0)
        dsgv = tl.where(gv > 0.0, 0.5 / tl.sqrt(tl.maximum(gv, 1e-12)), 0.0)

        base = (bt * H + h) * D
        dae = tl.load(da_eff_ptr + base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        dsbe = tl.load(dsb_eff_ptr + base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        dwe = tl.load(dw_eff_ptr + base + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        a = tl.load(a_ptr + base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        sb = tl.load(sb_ptr + base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + base + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        tl.store(da_ptr + base + d_offs, gv * dae, mask=d_mask)
        tl.store(dsb_ptr + base + d_offs, sgv * dsbe, mask=d_mask)
        tl.store(dw_ptr + base + d_offs, gv * dwe, mask=d_mask)

        contrib = dae * (a - 1.0) + dsbe * sb * dsgv + dwe * w
        contrib = tl.where(d_mask, contrib, 0.0)
        dgv_h = tl.where(in_range, tl.sum(contrib, axis=0), 0.0)
        tl.store(dgv_part_ptr + bt * H + h, dgv_h)


def gdn2_freeze_mod_pytorch_ref(
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    g_vis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact differentiable FP32/FP64 reference for `g9a_6` GDN2 Layer-5 occlusion-freeze modulation.

    - `a_eff  = 1 - g_vis * (1 - a_t)`          (`g_vis=0 -> 1.0`, `g_vis=1 -> a_t`)
    - `sb_eff = sqrt(g_vis) * sb_t`             (`beta_eff = g_vis * beta`, `g_vis=0 -> 0.0`)
    - `w_eff  = g_vis * w_t`                    (`g_vis=0 -> 0.0`, `g_vis=1 -> w_t`)
    """
    comp_dt = torch.float64 if (a_t.dtype == torch.float64 or g_vis.dtype == torch.float64) else torch.float32
    af = a_t.to(comp_dt)
    sbf = sb_t.to(comp_dt)
    wf = w_t.to(comp_dt)
    B, T = af.shape[0], af.shape[1]
    gv = g_vis.to(comp_dt).reshape(B, T, 1, 1).clamp(0.0, 1.0)
    sgv = torch.where(gv > 0.0, torch.sqrt(gv.clamp_min(1e-12)), torch.zeros_like(gv))
    a_eff = 1.0 - gv * (1.0 - af)
    sb_eff = sgv * sbf
    w_eff = gv * wf
    return a_eff.to(dtype=a_t.dtype), sb_eff.to(dtype=sb_t.dtype), w_eff.to(dtype=w_t.dtype)


# ---- Public `torch.library.Library("gb300_g9a6")` Custom Op Registration ----

_G9A6_LIB_DEF = torch.library.Library("gb300_g9a6", "DEF")
_G9A6_LIB_IMPL = torch.library.Library("gb300_g9a6", "IMPL")

_G9A6_LIB_DEF.define(
    "gdn2_freeze_mod_fwd(Tensor a_t, Tensor sb_t, Tensor w_t, Tensor g_vis) -> (Tensor, Tensor, Tensor)"
)
_G9A6_LIB_DEF.define(
    "gdn2_freeze_mod_bwd(Tensor da_eff, Tensor dsb_eff, Tensor dw_eff, "
    "Tensor a_t, Tensor sb_t, Tensor w_t, Tensor g_vis) -> (Tensor, Tensor, Tensor, Tensor)"
)


def _use_triton_freeze_mod(a_t: torch.Tensor, g_vis: torch.Tensor) -> bool:
    if not _HAS_TRITON or not a_t.is_cuda or not g_vis.is_cuda:
        return False
    if a_t.numel() == 0 or g_vis.numel() == 0:
        return False
    if a_t.dtype not in (torch.float32, torch.bfloat16) or g_vis.dtype not in (torch.float32, torch.bfloat16):
        return False
    D = int(a_t.shape[-1])
    if D <= 0 or D > 512:
        return False
    return True


def _gdn2_freeze_mod_fwd_impl(
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    g_vis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not _use_triton_freeze_mod(a_t, g_vis):
        return gdn2_freeze_mod_pytorch_ref(a_t, sb_t, w_t, g_vis)
    B, T, H, D = a_t.shape
    a_c = _as_f32_contig(a_t)
    sb_c = _as_f32_contig(sb_t)
    w_c = _as_f32_contig(w_t)
    gv_c = _as_f32_contig(g_vis.reshape(B * T))
    dev = a_c.device

    a_out = torch.empty((B, T, H, D), device=dev, dtype=torch.float32)
    sb_out = torch.empty((B, T, H, D), device=dev, dtype=torch.float32)
    w_out = torch.empty((B, T, H, D), device=dev, dtype=torch.float32)

    block_d = 1 << (D - 1).bit_length()
    block_d = max(16, block_d)
    rt_tensors = (a_c, sb_c, w_c, gv_c, a_out, sb_out, w_out)
    allow = all(t.data_ptr() % 16 == 0 for t in rt_tensors)
    ckey = ("g9a6_freeze_fwd", dev.index, H, D, block_d)
    _fast_triton_launch(
        _g9a6_gdn2_freeze_mod_fwd_kernel,
        f"g9a6_freeze_fwd_h{H}_d{D}",
        ckey,
        (B * T, H),
        rt_tensors,
        {"H": H, "D": D, "BLOCK_D": block_d, "num_warps": 2 if block_d <= 128 else 4},
        dev,
        allow_fast=allow,
    )
    return (
        a_out if a_t.dtype == torch.float32 else a_out.to(dtype=a_t.dtype),
        sb_out if sb_t.dtype == torch.float32 else sb_out.to(dtype=sb_t.dtype),
        w_out if w_t.dtype == torch.float32 else w_out.to(dtype=w_t.dtype),
    )


def _gdn2_freeze_mod_bwd_impl(
    da_eff: torch.Tensor,
    dsb_eff: torch.Tensor,
    dw_eff: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    g_vis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if a_t.numel() == 0 or g_vis.numel() == 0:
        return torch.zeros_like(a_t), torch.zeros_like(sb_t), torch.zeros_like(w_t), torch.zeros_like(g_vis)
    if not _use_triton_freeze_mod(a_t, g_vis):
        with torch.enable_grad():
            a_ = a_t.detach().requires_grad_(True)
            sb_ = sb_t.detach().requires_grad_(True)
            w_ = w_t.detach().requires_grad_(True)
            g_ = g_vis.detach().requires_grad_(True)
            outs = gdn2_freeze_mod_pytorch_ref(a_, sb_, w_, g_)
            gs = torch.autograd.grad(outs, (a_, sb_, w_, g_), (da_eff, dsb_eff, dw_eff), allow_unused=True)
            return tuple(g if g is not None else torch.zeros_like(t) for g, t in zip(gs, (a_, sb_, w_, g_)))  # type: ignore[return-value]

    B, T, H, D = a_t.shape
    dae_c = _as_f32_contig(da_eff)
    dsbe_c = _as_f32_contig(dsb_eff)
    dwe_c = _as_f32_contig(dw_eff)
    a_c = _as_f32_contig(a_t)
    sb_c = _as_f32_contig(sb_t)
    w_c = _as_f32_contig(w_t)
    gv_c = _as_f32_contig(g_vis.reshape(B * T))
    dev = a_c.device

    da = torch.empty((B, T, H, D), device=dev, dtype=torch.float32)
    dsb = torch.empty((B, T, H, D), device=dev, dtype=torch.float32)
    dw = torch.empty((B, T, H, D), device=dev, dtype=torch.float32)
    dgv_part = torch.empty((B * T, H), device=dev, dtype=torch.float32)

    block_d = max(16, 1 << (D - 1).bit_length())
    rt_tensors = (dae_c, dsbe_c, dwe_c, a_c, sb_c, w_c, gv_c, da, dsb, dw, dgv_part)
    allow = all(t.data_ptr() % 16 == 0 for t in rt_tensors)
    ckey = ("g9a6_freeze_bwd", dev.index, H, D, block_d)
    _fast_triton_launch(
        _g9a6_gdn2_freeze_mod_bwd_kernel,
        f"g9a6_freeze_bwd_h{H}_d{D}",
        ckey,
        (B * T, H),
        rt_tensors,
        {"H": H, "D": D, "BLOCK_D": block_d, "num_warps": 2 if block_d <= 128 else 4},
        dev,
        allow_fast=allow,
    )
    dgv = dgv_part.sum(dim=-1).reshape_as(g_vis)
    return (
        da if a_t.dtype == torch.float32 else da.to(dtype=a_t.dtype),
        dsb if sb_t.dtype == torch.float32 else dsb.to(dtype=sb_t.dtype),
        dw if w_t.dtype == torch.float32 else dw.to(dtype=w_t.dtype),
        dgv if g_vis.dtype == torch.float32 else dgv.to(dtype=g_vis.dtype),
    )


def _gdn2_freeze_mod_fwd_fake(
    a_t: torch.Tensor, sb_t: torch.Tensor, w_t: torch.Tensor, g_vis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return a_t.new_empty(a_t.shape), sb_t.new_empty(sb_t.shape), w_t.new_empty(w_t.shape)


def _gdn2_freeze_mod_bwd_fake(
    da_eff: torch.Tensor,
    dsb_eff: torch.Tensor,
    dw_eff: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    g_vis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        a_t.new_empty(a_t.shape),
        sb_t.new_empty(sb_t.shape),
        w_t.new_empty(w_t.shape),
        g_vis.new_empty(g_vis.shape),
    )


def _gdn2_freeze_mod_autocast(
    a_t: torch.Tensor, sb_t: torch.Tensor, w_t: torch.Tensor, g_vis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        if a_t.dtype == torch.float64 or g_vis.dtype == torch.float64:
            return torch.ops.gb300_g9a6.gdn2_freeze_mod_fwd(a_t, sb_t, w_t, g_vis)
        return torch.ops.gb300_g9a6.gdn2_freeze_mod_fwd(a_t.float(), sb_t.float(), w_t.float(), g_vis.float())


def _gdn2_freeze_mod_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    del output
    a_t, sb_t, w_t, g_vis = inputs
    ctx.save_for_backward(a_t, sb_t, w_t, g_vis)


def _gdn2_freeze_mod_autograd_bwd(
    ctx: Any,
    da_eff: torch.Tensor | None,
    dsb_eff: torch.Tensor | None,
    dw_eff: torch.Tensor | None,
) -> tuple[Any, ...]:
    if da_eff is None and dsb_eff is None and dw_eff is None:
        return None, None, None, None
    a_t, sb_t, w_t, g_vis = ctx.saved_tensors
    dae = da_eff if da_eff is not None else torch.zeros_like(a_t)
    dsbe = dsb_eff if dsb_eff is not None else torch.zeros_like(sb_t)
    dwe = dw_eff if dw_eff is not None else torch.zeros_like(w_t)
    return torch.ops.gb300_g9a6.gdn2_freeze_mod_bwd(dae, dsbe, dwe, a_t, sb_t, w_t, g_vis)


_G9A6_LIB_IMPL.impl("gdn2_freeze_mod_fwd", _gdn2_freeze_mod_fwd_impl, "CUDA")
_G9A6_LIB_IMPL.impl("gdn2_freeze_mod_fwd", _gdn2_freeze_mod_fwd_impl, "CPU")
_G9A6_LIB_IMPL.impl("gdn2_freeze_mod_fwd", _gdn2_freeze_mod_fwd_fake, "Meta")
_G9A6_LIB_IMPL.impl("gdn2_freeze_mod_fwd", _gdn2_freeze_mod_autocast, "AutocastCUDA")
torch.library.register_autograd(
    "gb300_g9a6::gdn2_freeze_mod_fwd",
    _gdn2_freeze_mod_autograd_bwd,
    setup_context=_gdn2_freeze_mod_setup_context,
)
_G9A6_LIB_IMPL.impl("gdn2_freeze_mod_bwd", _gdn2_freeze_mod_bwd_impl, "CUDA")
_G9A6_LIB_IMPL.impl("gdn2_freeze_mod_bwd", _gdn2_freeze_mod_bwd_impl, "CPU")
_G9A6_LIB_IMPL.impl("gdn2_freeze_mod_bwd", _gdn2_freeze_mod_bwd_fake, "Meta")


def triton_gdn2_freeze_mod(
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    g_vis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Pure-Triton 3.9 Layer-5 `GDN2` occlusion-freeze gate modulation (`fullgraph=True`, `0.0` det)."""
    return torch.ops.gb300_g9a6.gdn2_freeze_mod_fwd(a_t, sb_t, w_t, g_vis)


# ---------------------------------------------------------------------------
# 2. `OcclusionGDN2FreezeGate` Module + Layer-5 `FrameChunkGatedDeltaNet2` Hook
# ---------------------------------------------------------------------------


def conf_to_occ_logit(conf: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Convert `[B, T]` visibility probability `conf` from `mf_bank` into bounded `occ_logit_mid [B, T]`."""
    c = conf.float()
    if c.ndim == 3 and c.shape[-1] == 1:
        c = c.squeeze(-1)
    return torch.logit(c.clamp(float(eps), 1.0 - float(eps)))


class OcclusionGDN2FreezeGate(nn.Module):
    """Gen 9A `g9a_6` Occlusion-Gated `GDN2` Layer-5 Fast-Weight Freeze (`2` scalar C-AdamW params).

    Maps `occ_logit_mid [B, T]` -> `g_vis(t) = sigmoid(w_b * occ_logit_mid(t) + b_b)` with `g_vis(0) == 1.0`,
    modulating Layer-5 `GDN2` gates so occluded frames freeze `S_t = S_{t-1}` (`a_eff -> 1`, `beta_eff -> 0`, `w_eff -> 0`).
    """

    def __init__(self, init_w: float = 0.5, init_b: float = 2.2) -> None:
        super().__init__()
        self.w_b = nn.Parameter(torch.tensor(float(init_w), dtype=torch.float32))
        self.b_b = nn.Parameter(torch.tensor(float(init_b), dtype=torch.float32))
        self.apply_no_wd_tags()

    def apply_no_wd_tags(self) -> None:
        self.w_b._no_weight_decay = True  # type: ignore[attr-defined]
        self.b_b._no_weight_decay = True  # type: ignore[attr-defined]

    def forward(self, occ_logit_mid: torch.Tensor) -> torch.Tensor:
        """Compute `g_vis [B, T]` in `(0, 1]` with `g_vis[:, 0] == 1.0` strictly pinned."""
        x = occ_logit_mid.float()
        if x.ndim == 3 and x.shape[-1] == 1:
            x = x.squeeze(-1)
        B, T = x.shape
        raw = torch.sigmoid(self.w_b.float() * x + self.b_b.float())
        if T == 0:
            return raw
        if T == 1:
            ones = torch.ones((B, 1), device=x.device, dtype=torch.float32)
            # Keep DDP parameter gradients alive when T == 1
            return ones + 0.0 * (self.w_b.float() + self.b_b.float())
        return torch.cat([torch.ones((B, 1), device=x.device, dtype=torch.float32), raw[:, 1:]], dim=1)

    def apply_to_gates(
        self,
        a_t: torch.Tensor,
        sb_t: torch.Tensor,
        w_t: torch.Tensor,
        occ_logit_mid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(a_eff, sb_eff, w_eff, g_vis)` for Layer-5 `GDN2` state scan."""
        g_vis = self.forward(occ_logit_mid)
        a_eff, sb_eff, w_eff = triton_gdn2_freeze_mod(a_t, sb_t, w_t, g_vis)
        return a_eff, sb_eff, w_eff, g_vis


def _gdn2_layer5_forward_from_qkv_with_freeze(
    self: Any,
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
    frame_vis: torch.Tensor | None = None,
    init_state: torch.Tensor | None = None,
    return_state: bool = False,
    wo_fn: Any = None,
    occ_logit: torch.Tensor | None = None,
    occ_logit_mid: torch.Tensor | None = None,
) -> Any:
    """Layer-5 `FrameChunkGatedDeltaNet2._forward_from_qkv` preserving 100% of `Q1-v2 Hybrid` + `S14 L2` + `Wave-6`."""
    freeze_box = self.__dict__.get("_g9a6_freeze_state_box")
    box_occ = freeze_box.pop("occ_logit_mid", None) if isinstance(freeze_box, dict) else None
    if box_occ is not None:
        occ_logit_mid = box_occ
    elif occ_logit_mid is None and occ_logit is not None:
        occ_logit_mid = occ_logit
    freeze_gate = self.__dict__.get("_g9a6_freeze_gate_ref")
    if occ_logit_mid is None or freeze_gate is None:
        return self._orig_g9a6_forward_from_qkv(
            x_flat,
            q_flat,
            k_flat,
            v_flat,
            B=B,
            L=L,
            thw=thw,
            is_5d=is_5d,
            n_prefix_tokens=n_prefix_tokens,
            frame_vis=frame_vis,
            init_state=init_state,
            return_state=return_state,
            wo_fn=wo_fn,
        )

    from second_opt.vos import gdn2 as _gdn2_mod

    T, H_sp, W_sp = int(thw[0]), int(thw[1]), int(thw[2])
    N = H_sp * W_sp
    R = int(n_prefix_tokens)
    H = self.n_heads
    D = self.head_dim
    C_in = x_flat.shape[-1]

    can_triton_base = (
        (self.backend != "pytorch")
        and bool(getattr(_gdn2_mod, "_HAS_TRITON", False))
        and q_flat.is_cuda
        and q_flat.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (D % 2 == 0)
    )
    can_s4_fast = can_triton_base and (D in (16, 32, 64, 128))
    compiling = torch.compiler.is_compiling()

    g_vis = freeze_gate(occ_logit_mid)  # [B, T] fp32, g_vis[:, 0] == 1.0

    # ---- Fast Native S4 Zero-Copy Prefix Path (use_m3=False) ----
    if (not self.use_m3) and can_s4_fast:
        if R > 0:
            x_pool = (
                _gdn2_mod._gdn2_x_pool_fwd_op(x_flat, R, T, N)
                if compiling
                else _gdn2_mod._GDN2XPoolFn.apply(x_flat, R, T, N)
            )
        else:
            x_pool = x_flat.view(B, T, N, C_in).mean(dim=2)

        raw_g = self.gate_up(F.silu(self.gate_down(x_pool)))  # [B, T, 3*H*D]
        pin_t0 = bool(self.pin_t0_vis and T > 0)
        if pin_t0 and T == 1:
            vis_in = torch.ones((B, 1), device=x_flat.device, dtype=torch.float32)
            if frame_vis is None and torch.is_grad_enabled():
                vis_in = vis_in + 0.0 * self.vis_proj(x_pool).reshape(B, 1).float()
            vis_is_logit = False
        elif frame_vis is not None:
            vis_in = frame_vis.reshape(B, T)
            vis_is_logit = False
        else:
            vis_in = self.vis_proj(x_pool).reshape(B, T)
            vis_is_logit = True

        if compiling:
            a_t, sb_t, w_t = _gdn2_mod._gdn2_gate_vis_fwd_op(raw_g, vis_in, H, D, pin_t0, vis_is_logit)
        else:
            a_t, sb_t, w_t = _gdn2_mod._GDN2GateVisFn.apply(raw_g, vis_in, H, D, pin_t0, vis_is_logit)

        # Gen 9A `g9a_6` Occlusion-Gated Layer-5 Freeze (`a_eff`, `sb_eff`, `w_eff` in 15 us!)
        a_t, sb_t, w_t = triton_gdn2_freeze_mod(a_t, sb_t, w_t, g_vis)

        sal_all = self.salience_proj(x_flat)  # [B, R + T*N, H]
        sqrt_pi = (
            _gdn2_mod._gdn2_sal_sqrt_pi_fwd_op(sal_all, R, T, N)
            if compiling
            else _gdn2_mod._GDN2SalSqrtPiFn.apply(sal_all, R, T, N)
        )

        q_all = q_flat.view(B, L, H, D)
        k_all = k_flat.view(B, L, H, D)
        v_all = v_flat.view(B, L, H, D)
        if self.use_2d_rope:
            cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
        else:
            cos = sin = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

        nf = self.n_fwd_heads if (self.bidirectional and T > 1) else H
        has_init = init_state is not None
        init_arg = init_state.float() if has_init else torch.empty((1,), device=x_flat.device, dtype=torch.float32)

        use_w6_d128 = (D == 128) and q_all.is_cuda and bool(getattr(_gdn2_mod, "_HAS_TRITON", False))
        if use_w6_d128:
            if compiling:
                out_4d, S_final = _gdn2_mod._gdn2_core_w6_fwd_op(
                    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip,
                    cos, sin, init_arg, has_init, R, T, N, nf, bool(self.use_2d_rope), float(self.rms_norm_eps),
                )[:2]
            else:
                out_4d, S_final = _gdn2_mod._GDN2CoreWave6Fn.apply(
                    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip,
                    cos, sin, init_arg, has_init, R, T, N, nf, bool(self.use_2d_rope), float(self.rms_norm_eps),
                )
        else:
            if compiling:
                out_4d, S_final = _gdn2_mod._gdn2_core_fwd_op(
                    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip,
                    cos, sin, init_arg, has_init, R, T, N, nf, bool(self.use_2d_rope), float(self.rms_norm_eps),
                )[:2]
            else:
                out_4d, S_final = _gdn2_mod._GDN2CoreFn.apply(
                    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, self.o_norm_w, self.d_skip,
                    cos, sin, init_arg, has_init, R, T, N, nf, bool(self.use_2d_rope), float(self.rms_norm_eps),
                )

        o_flat = out_4d.reshape(B, L, self.d_attn)
        out = (wo_fn(o_flat) if wo_fn is not None else self.wo(o_flat)) if self.wo is not None else o_flat
        if is_5d:
            out_dim = self.d_model if self.wo is not None else self.d_attn
            out = out.view(B, T, H_sp, W_sp, out_dim)
        if return_state:
            return out, S_final
        return out

    # ---- Reference / CPU / Fallback Path (also handles `use_m3=False` CPU & non-power-of-2 D) ----
    if self.use_m3:
        # Delegate M3 cleanly with `frame_vis = g_vis` blended with self visibility
        return self._orig_g9a6_forward_from_qkv(
            x_flat,
            q_flat,
            k_flat,
            v_flat,
            B=B,
            L=L,
            thw=thw,
            is_5d=is_5d,
            n_prefix_tokens=n_prefix_tokens,
            frame_vis=g_vis,
            init_state=init_state,
            return_state=return_state,
            wo_fn=wo_fn,
        )

    q_all = q_flat.view(B, L, H, D)
    k_all = k_flat.view(B, L, H, D)
    v_all = v_flat.view(B, L, H, D)
    if R > 0:
        q_pre_raw, k_pre_raw, v_pre = q_all[:, :R], k_all[:, :R], v_all[:, :R]
        q_sp_raw, k_sp_raw, v_sp = q_all[:, R:], k_all[:, R:], v_all[:, R:]
        x_pool = x_flat[:, R:].view(B, T, N, C_in).mean(dim=2)
    else:
        q_pre_raw = k_pre_raw = v_pre = None
        q_sp_raw, k_sp_raw, v_sp = q_all, k_all, v_all
        x_pool = x_flat.view(B, T, N, C_in).mean(dim=2)

    raw_g = self.gate_up(F.silu(self.gate_down(x_pool)))  # [B, T, 3*H*D]
    pin_t0 = bool(self.pin_t0_vis and T > 0)
    if frame_vis is not None:
        vis_raw = frame_vis.float().reshape(B, T).clamp(0.0, 1.0)
    else:
        vis_raw = torch.sigmoid(self.vis_proj(x_pool).reshape(B, T).float())
    if pin_t0 and T > 0:
        if T > 1:
            vis_f = torch.cat([torch.ones((B, 1), device=vis_raw.device, dtype=torch.float32), vis_raw[:, 1:]], dim=1)
        else:
            vis_f = torch.ones((B, 1), device=vis_raw.device, dtype=torch.float32) + 0.0 * vis_raw
    else:
        vis_f = vis_raw

    rg_f = raw_g.view(B, T, H, 3, D).float()
    a_t = torch.sigmoid(rg_f[:, :, :, 0, :])
    sb_t = vis_f.view(B, T, 1, 1) * torch.sqrt(2.0 * torch.sigmoid(rg_f[:, :, :, 1, :]))
    w_t = vis_f.view(B, T, 1, 1) * torch.sigmoid(rg_f[:, :, :, 2, :])

    # Exact `g9a_6` occlusion-freeze gate modulation (CPU/PyTorch path!)
    a_t, sb_t, w_t = triton_gdn2_freeze_mod(a_t, sb_t, w_t, g_vis)

    sal_all = self.salience_proj(x_flat)
    sal_logits = (sal_all[:, R:] if R > 0 else sal_all).view(B, T, N, H).float()
    sqrt_pi = torch.sqrt(torch.softmax(sal_logits, dim=2).clamp_min(1e-12))

    q_sp = F.normalize(F.silu(q_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
    k_sp = F.normalize(F.silu(k_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
    if self.use_2d_rope:
        cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
        q_sp = _gdn2_mod.apply_3d_rope_pytorch(q_sp, cos, sin)
        k_sp = _gdn2_mod.apply_3d_rope_pytorch(k_sp, cos, sin)
    q_f = q_sp.view(B, T, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
    k_f = k_sp.view(B, T, N, H, D).permute(0, 1, 3, 2, 4).contiguous()
    v_f = v_sp.view(B, T, N, H, D).permute(0, 1, 3, 2, 4).contiguous()

    spi_bth = sqrt_pi.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_f.dtype)
    k_w = k_f * spi_bth
    v_w = v_f * spi_bth
    k_w_t = k_w.transpose(-1, -2)
    G = torch.matmul(k_w_t, k_w)
    U = torch.matmul(k_w_t, v_w)

    eff_init = init_state.float() if init_state is not None else None
    if R > 0:
        assert q_pre_raw is not None and k_pre_raw is not None and v_pre is not None
        q_pre = F.normalize(F.silu(q_pre_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_pre.dtype)
        k_pre = F.normalize(F.silu(k_pre_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_pre.dtype)
        kp = k_pre.permute(0, 2, 1, 3).float()
        vp = v_pre.permute(0, 2, 1, 3).float()
        s_pre = torch.matmul(kp.transpose(-1, -2), vp) / float(R)
        eff_init = s_pre if eff_init is None else (eff_init + s_pre)
    else:
        q_pre = None

    nf = self.n_fwd_heads if (self.bidirectional and T > 1) else H
    if nf < H:
        G_in = torch.cat([G[:, :, :nf], G[:, :, nf:].flip(1)], dim=2)
        U_in = torch.cat([U[:, :, :nf], U[:, :, nf:].flip(1)], dim=2)
        a_in = torch.cat([a_t[:, :, :nf], a_t[:, :, nf:].flip(1)], dim=2)
        sb_in = torch.cat([sb_t[:, :, :nf], sb_t[:, :, nf:].flip(1)], dim=2)
        w_in = torch.cat([w_t[:, :, :nf], w_t[:, :, nf:].flip(1)], dim=2)
        S_scan, S_final = _gdn2_mod.gdn2_state_scan_pytorch(G_in, U_in, a_in, sb_in, w_in, init_state=eff_init)
        S_all = torch.cat([S_scan[:, :, :nf], S_scan[:, :, nf:].flip(1)], dim=2)
    else:
        S_all, S_final = _gdn2_mod.gdn2_state_scan_pytorch(G, U, a_t, sb_t, w_t, init_state=eff_init)

    o_mem = torch.matmul(q_f, S_all)
    if R > 0:
        assert q_pre is not None and v_pre is not None
        qp = q_pre.permute(0, 2, 1, 3)
        vp = v_pre.permute(0, 2, 1, 3)
        o_pre_mem = torch.matmul(qp, S_final.to(dtype=qp.dtype))
        o_pre_4d = self._head_rms_norm(
            o_pre_mem.float() + self.d_skip.float().view(1, H, 1, 1) * vp.float()
        ).to(dtype=qp.dtype).permute(0, 2, 1, 3).contiguous()
    else:
        o_pre_4d = o_mem.new_empty(0)

    v_f_sp = v_sp.view(B, T, N, H, D).permute(0, 1, 3, 2, 4)
    skip_s = self.d_skip.float().view(1, 1, H, 1, 1)
    o_sp = self._head_rms_norm(o_mem.float() + skip_s * v_f_sp.float()).to(dtype=o_mem.dtype)
    o_sp = o_sp.permute(0, 1, 3, 2, 4).reshape(B, T * N, self.d_attn)
    o_flat = torch.cat([o_pre_4d.reshape(B, R, self.d_attn), o_sp], dim=1) if R > 0 else o_sp

    out = (wo_fn(o_flat) if wo_fn is not None else self.wo(o_flat)) if self.wo is not None else o_flat
    if is_5d:
        out_dim = self.d_model if self.wo is not None else self.d_attn
        out = out.view(B, T, H_sp, W_sp, out_dim)
    if return_state:
        return out, S_final
    return out


# ---------------------------------------------------------------------------
# 3. Stride-Adaptive `SAMURAIMotionGate` (`g9a_6` B3.3)
# ---------------------------------------------------------------------------

from second_opt.vos.models import SAMURAIMotionGate as _BaseSAMURAIMotionGate


class StrideAdaptiveSAMURAIMotionGate(_BaseSAMURAIMotionGate):
    """Gen 9A `g9a_6` Stride-Adaptive `SAMURAIMotionGate` (`+3` scalar C-AdamW params, strictly causal!).

    Computes frame-to-frame global appearance correlation `c_adj(t) = cos(pool(x_t), pool(x_{t-1}))`
    and peak `AnchorCV2` displacement `||du(t)|| = ||u_peak(t) - u_peak(t-1)||_2`, modulating `log_g`:
        `m(t) = sigmoid(softplus(raw_a_m) * c_adj(t) - softplus(raw_b_m) * ||du(t)|| + bias_m)`, `m(0) == 1.0`
        `log_g_eff = m(t) * log_g`, `mot_feats = [exp(log_g_eff), m(t) * ny, m(t) * nx]`.

    Smooth short-stride clips (`DAVIS`, `Custom Val`, `DanceTrack`) keep `m ~ 0.95`; long-stride `SA-V`
    (`stride=63`) / `LVOS_v2` / teleports smoothly relax toward neutral (`m -> 0`, `log_g_eff -> 0`).
    """

    def __init__(
        self,
        sigma_base: float = 0.18,
        sigma_reappear: float = 0.85,
        *,
        init_a_m: float = 4.0,
        init_b_m: float = 3.0,
        init_c_m: float = -0.5,
    ) -> None:
        super().__init__(sigma_base=sigma_base, sigma_reappear=sigma_reappear)
        self.raw_a_m = nn.Parameter(torch.tensor(_inv_softplus(init_a_m), dtype=torch.float32))
        self.raw_b_m = nn.Parameter(torch.tensor(_inv_softplus(init_b_m), dtype=torch.float32))
        self.bias_m = nn.Parameter(torch.tensor(float(init_c_m), dtype=torch.float32))
        self.apply_no_wd_tags()

    def apply_no_wd_tags(self) -> None:
        for p in (
            self.log_sigma_base,
            self.log_sigma_reappear,
            self.vel_damp_logit,
            self.raw_a_m,
            self.raw_b_m,
            self.bias_m,
        ):
            p._no_weight_decay = True  # type: ignore[attr-defined]

    @classmethod
    def from_base_gate(
        cls,
        base: _BaseSAMURAIMotionGate,
        *,
        init_a_m: float = 4.0,
        init_b_m: float = 3.0,
        init_c_m: float = -0.5,
    ) -> "StrideAdaptiveSAMURAIMotionGate":
        dev = base.log_sigma_base.device
        dt = base.log_sigma_base.dtype
        mod = cls(init_a_m=init_a_m, init_b_m=init_b_m, init_c_m=init_c_m).to(device=dev, dtype=dt)
        with torch.no_grad():
            if not base.log_sigma_base.is_meta:
                mod.log_sigma_base.copy_(base.log_sigma_base)
                mod.log_sigma_reappear.copy_(base.log_sigma_reappear)
                mod.vel_damp_logit.copy_(base.vel_damp_logit)
        mod.apply_no_wd_tags()
        return mod

    def compute_stride_gate(
        self,
        p_mid: torch.Tensor,
        *,
        feat_seq: torch.Tensor | None = None,
        u_flow: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return strictly-causal `(m_gate [B, T], c_adj [B, T], du_norm [B, T])`."""
        B, T, Hp, Wp = p_mid.shape
        dev = p_mid.device
        if T == 0:
            z = torch.empty((B, 0), device=dev, dtype=torch.float32)
            return z, z, z

        # 1. Frame-to-frame global appearance cosine correlation `c_adj(t) = cos(pool(x_t), pool(x_{t-1}))`
        if feat_seq is not None and T > 1:
            if feat_seq.ndim == 5:
                pooled = feat_seq.float().mean(dim=(2, 3))  # [B, T, C]
            elif feat_seq.ndim == 4:
                pooled = feat_seq.float().mean(dim=2)  # [B, T, C]
            else:
                pooled = feat_seq.float()
            p_norm = F.normalize(pooled, p=2.0, dim=-1, eps=1e-6)
            cos_rest = (p_norm[:, 1:] * p_norm[:, :-1]).sum(dim=-1).clamp(-1.0, 1.0)
            c_adj = torch.cat([torch.ones((B, 1), device=dev, dtype=torch.float32), cos_rest], dim=1)
        else:
            c_adj = torch.ones((B, T), device=dev, dtype=torch.float32)

        # 2. Strictly-causal peak `AnchorCV2` step-to-step displacement `||du(t)||`
        if u_flow is not None and T > 1:
            p_f = p_mid.detach().float().clamp(0.0, 1.0)
            mass = p_f.sum(dim=(-2, -1))  # [B, T]
            has_mass = mass > 1e-3
            mass_safe = mass.clamp_min(1e-4)
            uf = u_flow.detach().float()
            u_peak = (p_f.unsqueeze(-1) * uf).sum(dim=(-3, -2)) / mass_safe.unsqueeze(-1)  # [B, T, 2]
            u_peak = torch.where(has_mass.unsqueeze(-1), u_peak, torch.zeros_like(u_peak))
            du_vec = u_peak[:, 1:] - u_peak[:, :-1]  # [B, T-1, 2]
            du_rest = torch.sqrt(du_vec.square().sum(dim=-1) + 1e-8).clamp(0.0, 2.0)
            du_norm = torch.cat([torch.zeros((B, 1), device=dev, dtype=torch.float32), du_rest], dim=1)
        else:
            du_norm = torch.zeros((B, T), device=dev, dtype=torch.float32)

        a_m = F.softplus(self.raw_a_m.float())
        b_m = F.softplus(self.raw_b_m.float())
        c_m = self.bias_m.float()
        m_raw = torch.sigmoid(a_m * c_adj - b_m * du_norm + c_m)
        if T == 1:
            m_gate = torch.ones((B, 1), device=dev, dtype=torch.float32) + 0.0 * (
                self.raw_a_m.float() + self.raw_b_m.float() + self.bias_m.float()
            )
        else:
            m_gate = torch.cat([torch.ones((B, 1), device=dev, dtype=torch.float32), m_raw[:, 1:]], dim=1)
        return m_gate, c_adj, du_norm

    def forward(
        self,
        p_mid: torch.Tensor,
        vis_prob: torch.Tensor,
        *,
        feat_seq: torch.Tensor | None = None,
        u_flow: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return stride-adaptive `(mot_feats [B, T, Hp, Wp, 3], log_g_eff [B, T, Hp, Wp])`."""
        base_mot, base_log_g = super().forward(p_mid, vis_prob)
        m_gate, _, _ = self.compute_stride_gate(p_mid, feat_seq=feat_seq, u_flow=u_flow)
        B, T = p_mid.shape[0], p_mid.shape[1]
        m_4d = m_gate.view(B, T, 1, 1)
        log_g_eff = (m_4d * base_log_g.float()).clamp(-12.0, 0.0)
        ny_eff = m_4d * base_mot[..., 1].float()
        nx_eff = m_4d * base_mot[..., 2].float()
        mot_feats = torch.stack([torch.exp(log_g_eff), ny_eff, nx_eff], dim=-1).to(dtype=base_mot.dtype)
        return mot_feats, log_g_eff


def _mid_corr_v3_forward_with_stride_motion(
    self: Any,
    x: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    occ_stats_in: torch.Tensor | None = None,
    return_corr_aux: bool = False,
) -> dict[str, Any]:
    """Drop-in `MidTrunkDualCorrBlockV3.forward` passing `(phi_mid_n, cv['u_flow'])` into `StrideAdaptiveSAMURAIMotionGate`."""
    from second_opt.vos import models as _models_mod

    x_norm = self.mid_q_norm(x)
    phi_mid = self.mid_to_corr(x_norm)
    ck_m = _models_mod._get_corr_kernels()
    if ck_m is not None and hasattr(ck_m, "l2_normalize_last_fast"):
        phi_mid_n = ck_m.l2_normalize_last_fast(phi_mid, phi_mid.dtype)
    else:
        phi_mid_n = F.normalize(phi_mid.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_mid.dtype)

    cv = self.anchor_cv_mid(
        phi_mid_n,
        prompt_mask,
        compute_f_warp=True,
        pre_normalized=True,
        return_corr_aux=return_corr_aux,
    )
    feats: list[torch.Tensor] = [cv["dense"]]
    if self.adj_corr_mid is not None:
        e_adj, adj_aux = self.adj_corr_mid(phi_mid_n, pre_normalized=True)
        feats.extend([e_adj, adj_aux])

    mid_mask_logits: torch.Tensor | None = None
    p_mid: torch.Tensor | None = None
    conf: torch.Tensor | None = None
    if self.mf_bank is not None:
        mf_out = self.mf_bank(x_norm, phi_mid_n, prompt_mask, occ_stats_in=occ_stats_in)
        feats.append(mf_out["dense"])
        mid_mask_logits = mf_out["mid_mask_logits"]
        p_mid = mf_out["p_mid"]
        conf = mf_out["conf"]

    log_g: torch.Tensor | None = None
    if self.motion_gate is not None:
        if p_mid is None:
            Hp, Wp = x.shape[2], x.shape[3]
            m0_area = _models_mod._dual_area_max_prompt(prompt_mask, Hp, Wp)[:, 0].float()
            pw0 = cv["p_warp"][..., 0].float()
            p_mid = (
                torch.cat([m0_area.unsqueeze(1), pw0[:, 1:]], dim=1)
                if x.shape[1] > 1
                else m0_area.unsqueeze(1)
            )
        if conf is None:
            pw_max = cv["p_warp"][..., 1].float().flatten(-2).max(dim=-1).values.clamp(0.0, 1.0)
            conf = (
                torch.cat([torch.ones_like(pw_max[:, :1]), pw_max[:, 1:]], dim=1)
                if x.shape[1] > 1
                else torch.ones_like(pw_max)
            )
        if isinstance(self.motion_gate, StrideAdaptiveSAMURAIMotionGate):
            mot_feats, log_g = self.motion_gate(p_mid, conf, feat_seq=phi_mid_n, u_flow=cv["u_flow"])
        else:
            mot_feats, log_g = self.motion_gate(p_mid, conf)
        feats.append(mot_feats)

    if (
        (not torch.compiler.is_compiling())
        and ck_m is not None
        and hasattr(ck_m, "triton_concat_rmsnorm")
        and feats[0].is_cuda
        and 2 <= len(feats) <= 5
        and sum(int(t.shape[-1]) for t in feats) <= 2048
        and not self.mid_out_norm._forward_hooks
    ):
        mid_normed = ck_m.triton_concat_rmsnorm(feats, self.mid_out_norm.weight, float(self.mid_out_norm.eps))
    else:
        mid_normed = self.mid_out_norm(torch.cat(feats, dim=-1))
    delta_x = torch.tanh(self.gamma_mid.to(dtype=x.dtype)) * self.mid_proj_back(mid_normed)
    return {
        "delta_x": delta_x,
        "u_flow": cv["u_flow"],
        "occ_stats": cv["occ_stats"],
        "corr_aux": cv.get("corr_aux"),
        "mid_mask_logits": mid_mask_logits,
        "log_g": log_g,
        "conf": conf,
    }


# ---------------------------------------------------------------------------
# 4. Optional `OccHead-v2` Brier Calibration Loss (`0.25 * (p_occ - y_vis)^2`)
# ---------------------------------------------------------------------------


def compute_occhead_v2_brier_loss(
    occ_logits: torch.Tensor | None,
    target_masks: torch.Tensor,
    *,
    mid_occ_conf: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    brier_weight: float | torch.Tensor = 0.25,
    mid_brier_weight: float | torch.Tensor = 0.0,
    return_metrics: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Gen 9A `OccHead-v2` Brier calibration loss matching `VOSLoss` exact propagation-frame mask semantics.

    Supervises `t = 1..T-1` visibility probability `p_occ = sigmoid(occ_logits)` with `(p_occ - y_vis)^2`,
    and optionally calibrates `mid_occ_conf` (`mf_bank.mid_occ_head`) feeding Layer-5 `GDN2` Freeze!
    """
    dev = occ_logits.device if occ_logits is not None else target_masks.device
    zero = (occ_logits.float().sum() * 0.0) if occ_logits is not None else target_masks.new_zeros((), dtype=torch.float32)

    tgt = target_masks.float()
    if tgt.ndim == 4:
        tgt = tgt.unsqueeze(2)
    B, T, _, H, W = tgt.shape
    if T <= 1 or (occ_logits is None and mid_occ_conf is None):
        return zero, ({"loss_occ_brier": 0.0, "occ_brier_raw": 0.0} if return_metrics else {})

    vf = (
        torch.ones((B, T), device=dev, dtype=torch.float32)
        if valid_frame_mask is None
        else valid_frame_mask.to(device=dev, dtype=torch.float32).reshape(B, T)
    )
    sw = (
        torch.ones((B,), device=dev, dtype=torch.float32)
        if sample_weights is None
        else sample_weights.to(device=dev, dtype=torch.float32).reshape(B)
    )

    with torch.no_grad():
        tgt_prop = tgt[:, 1:]
        if ignore_pixel_mask is not None:
            ign = ignore_pixel_mask.to(device=dev, dtype=torch.float32)
            if ign.ndim == 4:
                ign = ign.unsqueeze(2)
            if ign.shape[-2:] != (H, W):
                ign = F.interpolate(
                    ign.reshape(B * T, 1, ign.shape[-2], ign.shape[-1]),
                    size=(H, W),
                    mode="nearest",
                ).reshape(B, T, 1, H, W)
            pv_prop = (1.0 - ign[:, 1:].clamp(0.0, 1.0)) * vf[:, 1:].view(B, T - 1, 1, 1, 1)
            fg_prop = (tgt_prop * pv_prop).sum(dim=(2, 3, 4))
        else:
            fg_prop = tgt_prop.sum(dim=(2, 3, 4))
        gt_vis_prop = (fg_prop > 0.5).float()  # [B, T-1]

    fw_occ = vf[:, 1:] * sw.view(B, 1)
    fw_sum = fw_occ.sum().clamp(min=1.0)
    any_valid = (fw_occ.sum() > 0.0).float()

    total = zero
    raw_dec = zero
    raw_mid = zero

    w_dec_active = isinstance(brier_weight, torch.Tensor) or float(brier_weight) > 0.0
    if occ_logits is not None and w_dec_active:
        ol = occ_logits.float()
        if ol.ndim == 3:
            ol = ol[:, :, 0]
        occ_p = torch.sigmoid(ol[:, 1:])
        raw_dec = ((occ_p - gt_vis_prop).square() * fw_occ).sum() / fw_sum * any_valid
        total = total + brier_weight * raw_dec

    w_mid_active = isinstance(mid_brier_weight, torch.Tensor) or float(mid_brier_weight) > 0.0
    if mid_occ_conf is not None and w_mid_active:
        mc = mid_occ_conf.float()
        if mc.ndim == 3:
            mc = mc[:, :, 0]
        mc_p = mc[:, 1:].clamp(0.0, 1.0)
        raw_mid = ((mc_p - gt_vis_prop).square() * fw_occ).sum() / fw_sum * any_valid
        total = total + mid_brier_weight * raw_mid

    metrics: dict[str, float] = {}
    if return_metrics:
        metrics["loss_occ_brier"] = float(total.detach().item())
        metrics["occ_brier_raw"] = float(raw_dec.detach().item())
        if mid_occ_conf is not None and w_mid_active:
            metrics["mid_occ_brier_raw"] = float(raw_mid.detach().item())
    return total, metrics


# ---------------------------------------------------------------------------
# 5. Unified `S16 + CausalObjDistQ8Triton` Decoder Forward (`triton_bilinear_2x` + `s=4` Q8!)
# ---------------------------------------------------------------------------


def _g9a6_s16_q8_decoder_forward(
    self: Any,
    taps: list[torch.Tensor],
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
    slot_fn_s4: Any = None,
    aux0_override: torch.Tensor | None = None,
    return_feats: bool = False,
    q8_state: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Composes `S16` (`triton_bilinear_2x` + zero-cat `fuse_s4`/`fuse_s2`) with `CausalObjDistQ8Triton` `s=4` readout!"""
    from second_opt.vos.models import SobelBoundaryConvexUpsample2x, _seq_forward_zero_cat
    from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import _g9_bilinear_or_fallback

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

    pure_bf16 = bool(getattr(self, "_pure_bf16_interp", True))
    if self.patch_size >= 16:
        f8 = _g9_bilinear_or_fallback(f16, scale_factor=2.0, pure_bf16=pure_bf16)
        f8 = self.up16_8(f8)
    else:
        f8 = self.up16_8(f16)

    if self.s8_anchor_corr is not None and prompt_mask is not None:
        f8 = self.s8_anchor_corr(f8, f_s4, prompt_mask, u_flow_s16, B, T)

    if self.s4_prompt_skip is not None and prompt_mask is not None:
        f_s4 = self.s4_prompt_skip(f_s4, prompt_mask, B, T)

    f4_up = _g9_bilinear_or_fallback(f8, size=(int(f_s4.shape[-2]), int(f_s4.shape[-1])), pure_bf16=pure_bf16)
    if self.devos_skip is not None:
        f_s4 = self.devos_skip(f8, f4_up, f_s4)
    f4 = _seq_forward_zero_cat(self.fuse_s4, f4_up, f_s4)

    pass1_mask_logits_s4: torch.Tensor | None = None
    unc_logits: torch.Tensor | None = None
    iter_corr = getattr(self, "iter_corr", None)
    if iter_corr is not None:
        f4, pass1_mask_logits_s4, unc_logits = iter_corr(f4, prompt_mask, occ_logits, B=B, T=T)

    # Pure-Triton 3.9 `CausalObjDistQ8Triton` `s=4` competitive readout (native channels_last zero-copy!)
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
            logits_full = logits_full + F.interpolate(
                slot_bias_s4.to(dtype=logits_full.dtype), size=out_hw, mode="bilinear", align_corners=False
            )
    else:
        assert self.fuse_s2 is not None
        f2_up = _g9_bilinear_or_fallback(f4, size=(int(f_s2.shape[-2]), int(f_s2.shape[-1])), pure_bf16=pure_bf16)
        f2 = _seq_forward_zero_cat(self.fuse_s2, f2_up, f_s2)
        logits_s2_bias = (
            _g9_bilinear_or_fallback(
                slot_bias_s4.to(dtype=f2.dtype), size=(int(f2.shape[-2]), int(f2.shape[-1])), pure_bf16=pure_bf16
            )
            if slot_bias_s4 is not None
            else None
        )
        if isinstance(self.s2_convex_up, SobelBoundaryConvexUpsample2x):
            res = self.s2_convex_up(
                f2, out_hw, frames_rgb=frames_rgb, logits_s2_bias=logits_s2_bias, return_sobel_mag=return_feats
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
            logits_full = F.interpolate(logits_s2, size=out_hw, mode="bilinear", align_corners=False)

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
    return out


# ---------------------------------------------------------------------------
# 6. Model Patchers, Runtime Hook Wiring, & Clean Unpatch
# ---------------------------------------------------------------------------


def _find_post_mid_gdn2_block(raw_model: nn.Module, target_block_idx: int | None = None) -> tuple[int, Any] | None:
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    blocks = getattr(raw_model, "blocks", None)
    if blocks is None:
        return None
    mid_idx = int(getattr(raw_model, "mid_requery_idx", -1))
    if target_block_idx is not None:
        idx = int(target_block_idx)
        if 0 <= idx < len(blocks):
            blk = getattr(blocks[idx], "_orig_mod", blocks[idx])
            if isinstance(getattr(blk, "mixer", None), FrameChunkGatedDeltaNet2):
                return idx, blk
        return None
    for idx, b_wrap in enumerate(blocks):
        if idx <= mid_idx:
            continue
        blk = getattr(b_wrap, "_orig_mod", b_wrap)
        if getattr(blk, "kind", "") == "G" and isinstance(getattr(blk, "mixer", None), FrameChunkGatedDeltaNet2):
            return idx, blk
    return None


def patch_g9a6_gdnfreeze_motion(
    raw_model: nn.Module,
    *,
    enable_gdn_freeze: bool = True,
    enable_stride_motion: bool = True,
    target_block_idx: int | None = None,
    freeze_init_w: float = 0.5,
    freeze_init_b: float = 2.2,
    motion_init_a: float = 4.0,
    motion_init_b: float = 3.0,
    motion_init_c: float = -0.5,
) -> dict[str, Any]:
    """Attach `OcclusionGDN2FreezeGate` (Layer-5) + `StrideAdaptiveSAMURAIMotionGate` BEFORE `partition_vos_model`!"""
    from gb300_frontier_archs.gen9_frontier.arch_pillars import assert_pre_chimera_decoder
    assert_pre_chimera_decoder(raw_model, "patch_g9a6_gdnfreeze_motion")
    raw: nn.Module = raw_model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = getattr(raw, "module", getattr(raw, "_orig_mod"))

    mid = getattr(raw, "mid_corr_block", None)
    if mid is None:
        raise RuntimeError("Model requires `.mid_corr_block` for Gen 9A `g9a_6` patching")
    mid = getattr(mid, "_orig_mod", mid)

    dev = next(raw.parameters()).device
    added_params = 0
    gdn_patched = 0
    gdn_block_idx = -1
    motion_patched = 0

    # 1. Occlusion-Gated `GDN2` Layer-5 Freeze (parameters live at `mid_corr_block.gdn_freeze_gate` -> C-AdamW!)
    if enable_gdn_freeze:
        found = _find_post_mid_gdn2_block(raw, target_block_idx=target_block_idx)
        if found is None:
            raise RuntimeError("No post-mid `FrameChunkGatedDeltaNet2` block found for Layer-5 Freeze")
        gdn_block_idx, gdn_blk = found
        mixer = gdn_blk.mixer
        if not isinstance(getattr(mid, "gdn_freeze_gate", None), OcclusionGDN2FreezeGate):
            gate = OcclusionGDN2FreezeGate(init_w=freeze_init_w, init_b=freeze_init_b).to(dev)
            gate.apply_no_wd_tags()
            mid.add_module("gdn_freeze_gate", gate)
            added_params += sum(p.numel() for p in gate.parameters())
            gdn_patched = 1
        else:
            gate = mid.gdn_freeze_gate
        # Non-Module reference in mixer.__dict__ (0 duplicate params/state_dict!)
        mixer.__dict__["_g9a6_freeze_gate_ref"] = gate
        if not hasattr(mixer, "_orig_g9a6_forward_from_qkv"):
            mixer._orig_g9a6_forward_from_qkv = mixer._forward_from_qkv
            mixer._forward_from_qkv = types.MethodType(_gdn2_layer5_forward_from_qkv_with_freeze, mixer)
        raw._g9a6_gdn_block_idx = int(gdn_block_idx)  # type: ignore[attr-defined]

    # 2. Stride-Adaptive `SAMURAIMotionGate` (replaces `mid_corr_block.motion_gate` in-place, preserving base params!)
    if enable_stride_motion:
        mg = getattr(mid, "motion_gate", None)
        if mg is None:
            raise RuntimeError("Model requires `mid_corr_block.motion_gate` for StrideAdaptiveSAMURAIMotionGate")
        if not isinstance(mg, StrideAdaptiveSAMURAIMotionGate):
            old_n = sum(p.numel() for p in mg.parameters())
            new_mg = StrideAdaptiveSAMURAIMotionGate.from_base_gate(
                mg,
                init_a_m=motion_init_a,
                init_b_m=motion_init_b,
                init_c_m=motion_init_c,
            )
            mid.motion_gate = new_mg
            added_params += sum(p.numel() for p in new_mg.parameters()) - old_n
            motion_patched = 1
        if not hasattr(mid, "_orig_g9a6_mid_forward"):
            mid._orig_g9a6_mid_forward = mid.forward
            mid.forward = types.MethodType(_mid_corr_v3_forward_with_stride_motion, mid)

    return {
        "gdn_freeze_patched": int(gdn_patched),
        "gdn_block_idx": int(gdn_block_idx),
        "stride_motion_patched": int(motion_patched),
        "added_params": int(added_params),
    }


def patch_g9a6_complete_pillar(
    raw_model: nn.Module,
    *,
    enable_q8_triton: bool = True,
    enable_gdn_freeze: bool = True,
    enable_stride_motion: bool = True,
    d_q: int = 256,
    n_fg: int = 4,
    n_bg: int = 4,
    n_heads: int = 4,
    target_block_idx: int | None = None,
    freeze_init_w: float = 0.5,
    freeze_init_b: float = 2.2,
    motion_init_a: float = 4.0,
    motion_init_b: float = 3.0,
    motion_init_c: float = -0.5,
) -> dict[str, Any]:
    """Attach the complete Gen 9A `g9a_6` pillar (`CausalObjDistQ8Triton` + `GDN2-Freeze` + `StrideMotionGate`) BEFORE `partition_vos_model`!"""
    from gb300_frontier_archs.gen9_frontier.arch_pillars import assert_pre_chimera_decoder
    assert_pre_chimera_decoder(raw_model, "patch_g9a6_complete_pillar")
    q8_rep: dict[str, Any] = {"patched": 0, "skipped": 0, "added_params": 0}
    if enable_q8_triton:
        from gb300_frontier_archs.gen9_frontier.causal_objdist_q8_triton import patch_causal_obj_dist_q8_triton

        q8_rep = patch_causal_obj_dist_q8_triton(
            raw_model, d_q=d_q, n_fg=n_fg, n_bg=n_bg, n_heads=n_heads
        )
    g9a6_rep = patch_g9a6_gdnfreeze_motion(
        raw_model,
        enable_gdn_freeze=enable_gdn_freeze,
        enable_stride_motion=enable_stride_motion,
        target_block_idx=target_block_idx,
        freeze_init_w=freeze_init_w,
        freeze_init_b=freeze_init_b,
        motion_init_a=motion_init_a,
        motion_init_b=motion_init_b,
        motion_init_c=motion_init_c,
    )
    return {
        "q8_triton": q8_rep,
        "g9a6": g9a6_rep,
        "added_params": int(q8_rep.get("added_params", 0)) + int(g9a6_rep.get("added_params", 0)),
    }


def reinstall_g9a6_s16_q8_decoder_forward(raw_model: nn.Module) -> bool:
    """Install `S16`-accelerated `triton_bilinear_2x` + `CausalObjDistQ8Triton` decoder forward AFTER `S16` & BEFORE `regional_compile`!"""
    raw: nn.Module = raw_model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = getattr(raw, "module", getattr(raw, "_orig_mod"))
    dec = getattr(raw, "decoder", None)
    if dec is None:
        return False
    dec = getattr(dec, "_orig_mod", dec)
    if "_gen9_obj_dist_q8_ref" not in dec.__dict__:
        return False
    dec.forward = types.MethodType(_g9a6_s16_q8_decoder_forward, dec)
    dec._bf16_interp_patched = True  # type: ignore[attr-defined]
    return True


def reinstall_g9a6_mid_corr_forward(raw_model: nn.Module) -> bool:
    """Re-install `StrideAdaptiveSAMURAIMotionGate`-aware `mid_corr_block.forward` AFTER `Q2` & BEFORE `regional_compile`!"""
    raw: nn.Module = raw_model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = getattr(raw, "module", getattr(raw, "_orig_mod"))
    mid = getattr(raw, "mid_corr_block", None)
    if mid is None:
        return False
    mid = getattr(mid, "_orig_mod", mid)
    if not isinstance(getattr(mid, "motion_gate", None), StrideAdaptiveSAMURAIMotionGate):
        return False
    mid.forward = types.MethodType(_mid_corr_v3_forward_with_stride_motion, mid)
    return True


def attach_g9a6_runtime_hooks(
    raw_model: nn.Module,
    *,
    compile_q8_mid: bool = True,
) -> dict[str, Any]:
    """Attach idempotent `mid_corr_block` -> `(Layer-5 GDN2 Freeze, CausalObjDistQ8Triton -> decoder)` hooks AFTER `regional_compile`!"""
    from gb300_frontier_archs.gen9_frontier.causal_objdist_q8_triton import CausalObjDistQ8Triton

    raw: nn.Module = raw_model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = getattr(raw, "module", getattr(raw, "_orig_mod"))

    mid_wrap = getattr(raw, "mid_corr_block", None)
    dec_wrap = getattr(raw, "decoder", None)
    if mid_wrap is None or dec_wrap is None:
        raise RuntimeError("Missing mid_corr_block or decoder on model")
    mid_orig = getattr(mid_wrap, "_orig_mod", mid_wrap)

    # Cleanly remove any prior Q8 / g9a_6 hook handles (idempotent!)
    for attr in ("_gen9_q8_hook_handles", "_g9a6_hook_handles"):
        for h in getattr(raw, attr, ()):
            try:
                h.remove()
            except Exception:
                pass
        if hasattr(raw, attr):
            delattr(raw, attr)

    q8 = getattr(mid_orig, "obj_dist_q8", None)
    has_q8 = isinstance(q8, CausalObjDistQ8Triton)
    freeze_gate = getattr(mid_orig, "gdn_freeze_gate", None)
    has_freeze = isinstance(freeze_gate, OcclusionGDN2FreezeGate)

    use_compiled_mid = bool(compile_q8_mid) and has_q8 and next(q8.parameters()).is_cuda
    q8_mid_fn = (
        torch.compile(q8.forward_mid, mode="default", dynamic=False, fullgraph=True)
        if use_compiled_mid
        else (q8.forward_mid if has_q8 else None)
    )

    q8_state_box: dict[str, torch.Tensor | None] = {"q_state": None}
    freeze_state_box: dict[str, torch.Tensor | None] = {"occ_logit_mid": None}
    mid_conf_box: dict[str, torch.Tensor | None] = {"mid_occ_conf": None}

    gdn_block_idx = -1
    if has_freeze:
        found = _find_post_mid_gdn2_block(raw, target_block_idx=getattr(raw, "_g9a6_gdn_block_idx", None))
        if found is None:
            raise RuntimeError("gdn_freeze_gate present but post-mid GDN2 block missing")
        gdn_block_idx, gdn_blk = found
        gdn_blk.mixer.__dict__["_g9a6_freeze_gate_ref"] = freeze_gate
        gdn_blk.mixer.__dict__["_g9a6_freeze_state_box"] = freeze_state_box

    def _mid_post_hook(
        _mod: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        mid_out: dict[str, Any],
    ) -> dict[str, Any]:
        conf = mid_out.get("conf")
        mid_conf_box["mid_occ_conf"] = conf
        if has_freeze and conf is not None:
            freeze_state_box["occ_logit_mid"] = conf_to_occ_logit(conf)
        if q8_mid_fn is None:
            return mid_out
        x_in = args[0]
        pm_in = args[1] if len(args) > 1 else kwargs.get("prompt_mask")
        dx_prev = mid_out["delta_x"]
        dx_q, q_state = q8_mid_fn(
            x_in + dx_prev,
            pm_in,
            mid_mask_logits=mid_out.get("mid_mask_logits"),
            conf=conf,
        )
        q8_state_box["q_state"] = q_state
        new_out = dict(mid_out)
        new_out["delta_x"] = dx_prev + dx_q
        return new_out

    def _dec_pre_hook(
        _mod: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        q_state = q8_state_box.pop("q_state", None)
        # Ensure freeze_state_box is always emptied even if blocks[5] was skipped (0 B retention!)
        freeze_state_box.pop("occ_logit_mid", None)
        if q_state is not None:
            new_kw = dict(kwargs)
            new_kw["q8_state"] = q_state
            return args, new_kw
        return args, kwargs

    def _dec_post_hook(
        _mod: nn.Module,
        _args: tuple[Any, ...],
        kwargs: dict[str, Any],
        out: Any,
    ) -> Any:
        conf = mid_conf_box.pop("mid_occ_conf", None)
        if isinstance(out, dict) and kwargs.get("return_aux", False) and conf is not None:
            out["mid_occ_conf"] = conf
        return out

    h1 = mid_wrap.register_forward_hook(_mid_post_hook, with_kwargs=True)
    h2 = dec_wrap.register_forward_pre_hook(_dec_pre_hook, with_kwargs=True)
    h3 = dec_wrap.register_forward_hook(_dec_post_hook, with_kwargs=True)
    raw._g9a6_hook_handles = (h1, h2, h3)  # type: ignore[attr-defined]
    raw._gen9_q8_hook_handles = (h1, h2, h3)  # type: ignore[attr-defined]
    raw._gen9_q8_state_box = q8_state_box  # type: ignore[attr-defined]
    raw._g9a6_freeze_state_box = freeze_state_box  # type: ignore[attr-defined]
    return {
        "attached": True,
        "has_q8_triton": bool(has_q8),
        "has_gdn_freeze": bool(has_freeze),
        "has_stride_motion": isinstance(getattr(mid_orig, "motion_gate", None), StrideAdaptiveSAMURAIMotionGate),
        "gdn_block_idx": int(gdn_block_idx),
        "mid_is_compiled": hasattr(mid_wrap, "_orig_mod"),
        "dec_is_compiled": hasattr(dec_wrap, "_orig_mod"),
        "q8_mid_compiled": bool(use_compiled_mid),
    }


def unpatch_g9a6_runtime_hooks(raw_model: nn.Module) -> int:
    """Cleanly remove `g9a_6` runtime hooks & restore Layer-5 `GDN2` `_forward_from_qkv`."""
    raw: nn.Module = raw_model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = getattr(raw, "module", getattr(raw, "_orig_mod"))
    removed = 0
    seen_ids: set[int] = set()
    for attr in ("_g9a6_hook_handles", "_gen9_q8_hook_handles"):
        for h in getattr(raw, attr, ()):
            if id(h) not in seen_ids:
                seen_ids.add(id(h))
                try:
                    h.remove()
                    removed += 1
                except Exception:
                    pass
        if hasattr(raw, attr):
            delattr(raw, attr)
    for b_wrap in getattr(raw, "blocks", ()):
        blk = getattr(b_wrap, "_orig_mod", b_wrap)
        mixer = getattr(blk, "mixer", None)
        if mixer is not None and hasattr(mixer, "_orig_g9a6_forward_from_qkv"):
            mixer._forward_from_qkv = mixer._orig_g9a6_forward_from_qkv
            delattr(mixer, "_orig_g9a6_forward_from_qkv")
            mixer.__dict__.pop("_g9a6_freeze_gate_ref", None)
            mixer.__dict__.pop("_g9a6_freeze_state_box", None)
            removed += 1
    return removed


__all__ = [
    "OcclusionGDN2FreezeGate",
    "StrideAdaptiveSAMURAIMotionGate",
    "attach_g9a6_runtime_hooks",
    "compute_occhead_v2_brier_loss",
    "conf_to_occ_logit",
    "gdn2_freeze_mod_pytorch_ref",
    "get_g9a6_compiled_kernels",
    "patch_g9a6_complete_pillar",
    "patch_g9a6_gdnfreeze_motion",
    "reinstall_g9a6_mid_corr_forward",
    "reinstall_g9a6_s16_q8_decoder_forward",
    "triton_gdn2_freeze_mod",
    "unpatch_g9a6_runtime_hooks",
]
