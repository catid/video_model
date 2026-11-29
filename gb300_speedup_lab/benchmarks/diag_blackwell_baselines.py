#!/usr/bin/env python3
"""Urgent Blackwell GB300 (`sm_103`) Phase-1 Diagnostics:

Diag A (`FA3D` cuDNN `L=8200` & `L=4616` audit):
  - Checks `can_use_cudnn_attention`, `can_use_flash_attention`, `can_use_efficient_attention`
    on `(4, 16, 8200, 128)` and `(4, 16, 4616, 128)` BF16 for BOTH:
      (1) contiguous `BHLD` `(4, 16, L, 128)`
      (2) transposed `BLHD` `(4, L, 16, 128).transpose(1, 2)` (current `FlashAttention3D`)
  - Times fwd, bwd, and fwd+bwd under default SDPA + each explicit SDPBackend.
  - Captures exact launched CUDA kernel names via `torch.profiler`.

Diag B (P0-3 `384^2` `bwd` anomaly bisect):
  - Solo 1x GB300 (`world_size=1`, no DDP) comparison of:
      * `corrgdn2_v2_2048_l8` (`H-G-A-A-H-G-A-A`, `use_s8_anchor_corr=False, use_s8_aux=False`)
      * `corr4d_v2_2048_l8_1to3` (`nos8`: `use_s8_anchor_corr=False, use_s8_aux=False`)
    at BOTH `384x384` (`N=576`, `L=4616`) and `512x512` (`N=1024`, `L=8200`), `B=4, T=8`,
    with `48/48` MXFP8 + `--channels-last-2d`.
  - Reports p10 / p50 / p90 fwd & bwd times (spread/jitter) + per-block (`blocks.0..7`)
    fwd & bwd CUDA-event timings + standalone `GDN2` mixer fwd/bwd at `N=576` vs `N=640` vs `N=1024`
    + top CUDA kernels inside `GDN2` backward via `torch.profiler`.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p / 100.0
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _check_sdpa_caps(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> dict[str, Any]:
    out: dict[str, Any] = {}
    params_cls = getattr(torch.backends.cuda, "SDPAParams", None)
    if params_cls is None:
        return {"error": "SDPAParams unavailable"}
    # PyTorch 2.15 SDPAParams(q, k, v, attn_mask, dropout, is_causal, enable_gqa)
    try:
        params = params_cls(q, k, v, None, 0.0, False, False)
    except TypeError:
        params = params_cls(q, k, v, None, 0.0, False)

    for fn_name in (
        "can_use_cudnn_attention",
        "can_use_flash_attention",
        "can_use_efficient_attention",
    ):
        fn = getattr(torch.backends.cuda, fn_name, None)
        if fn is None:
            out[fn_name] = None
            continue
        try:
            out[fn_name] = bool(fn(params, debug=False))
        except TypeError:
            out[fn_name] = bool(fn(params))
        except Exception as exc:
            out[fn_name] = f"err:{exc}"
    return out


def _profile_sdpa_kernels(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> dict[str, list[str]]:
    q_p = q.detach().clone().requires_grad_(True)
    k_p = k.detach().clone().requires_grad_(True)
    v_p = v.detach().clone().requires_grad_(True)
    # Warmup 1 call
    o = F.scaled_dot_product_attention(q_p, k_p, v_p, is_causal=False)
    go = torch.randn_like(o)
    o.backward(go)
    torch.cuda.synchronize()

    fwd_kernels: list[str] = []
    bwd_kernels: list[str] = []

    q_p.grad = k_p.grad = v_p.grad = None
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
    ) as prof_fwd:
        o = F.scaled_dot_product_attention(q_p, k_p, v_p, is_causal=False)
        torch.cuda.synchronize()
    for evt in prof_fwd.key_averages():
        if getattr(evt, "device_time_total", 0) > 0 or getattr(evt, "self_device_time_total", 0) > 0:
            if not evt.key.startswith("aten::"):
                fwd_kernels.append(f"{evt.key} ({evt.self_device_time_total / 1000.0:.3f}ms)")

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
    ) as prof_bwd:
        o.backward(go)
        torch.cuda.synchronize()
    for evt in prof_bwd.key_averages():
        if getattr(evt, "device_time_total", 0) > 0 or getattr(evt, "self_device_time_total", 0) > 0:
            if not evt.key.startswith("aten::"):
                bwd_kernels.append(f"{evt.key} ({evt.self_device_time_total / 1000.0:.3f}ms)")

    return {"fwd_kernels": fwd_kernels[:8], "bwd_kernels": bwd_kernels[:8]}


def _bench_sdpa_case(
    B: int,
    H: int,
    L: int,
    D: int,
    layout: str,
    backend: SDPBackend | None,
    warmup: int = 5,
    iters: int = 20,
) -> dict[str, Any]:
    dev = torch.device("cuda")
    if layout == "BHLD_contig":
        q = torch.randn(B, H, L, D, device=dev, dtype=torch.bfloat16)
        k = torch.randn(B, H, L, D, device=dev, dtype=torch.bfloat16)
        v = torch.randn(B, H, L, D, device=dev, dtype=torch.bfloat16)
    elif layout == "BLHD_transposed":
        q = torch.randn(B, L, H, D, device=dev, dtype=torch.bfloat16).transpose(1, 2)
        k = torch.randn(B, L, H, D, device=dev, dtype=torch.bfloat16).transpose(1, 2)
        v = torch.randn(B, L, H, D, device=dev, dtype=torch.bfloat16).transpose(1, 2)
    else:
        raise ValueError(layout)

    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    go = torch.randn(B, H, L, D, device=dev, dtype=torch.bfloat16)

    import contextlib

    def _ctx():
        return sdpa_kernel([backend]) if backend is not None else contextlib.nullcontext()

    try:
        for _ in range(warmup):
            q.grad = k.grad = v.grad = None
            with _ctx():
                o = F.scaled_dot_product_attention(q, k, v, is_causal=False)
                o.backward(go)
        torch.cuda.synchronize()
    except Exception as exc:
        return {"supported": False, "error": f"{type(exc).__name__}: {exc}"}

    evs: list[tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]] = []
    for _ in range(iters):
        q.grad = k.grad = v.grad = None
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        e0.record()
        with _ctx():
            o = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        e1.record()
        with _ctx():
            o.backward(go)
        e2.record()
        evs.append((e0, e1, e2))
    torch.cuda.synchronize()

    fwd_ms = [e0.elapsed_time(e1) for e0, e1, _ in evs]
    bwd_ms = [e1.elapsed_time(e2) for _, e1, e2 in evs]
    tot_ms = [e0.elapsed_time(e2) for e0, _, e2 in evs]
    # Exact attention FLOPs: fwd = 4 * B * H * L^2 * D, bwd = 10 * B * H * L^2 * D (2.5x fwd)
    fwd_flops = 4.0 * B * H * (L**2) * D
    bwd_flops = 10.0 * B * H * (L**2) * D
    fwd_med = statistics.median(fwd_ms)
    bwd_med = statistics.median(bwd_ms)
    return {
        "supported": True,
        "q_stride": list(q.stride()),
        "q_contig": bool(q.is_contiguous()),
        "fwd_ms_med": round(fwd_med, 4),
        "bwd_ms_med": round(bwd_med, 4),
        "tot_ms_med": round(statistics.median(tot_ms), 4),
        "tot_ms_p90": round(_pct(tot_ms, 90), 4),
        "fwd_tflops": round(fwd_flops / (fwd_med * 1e-3) / 1e12, 1),
        "bwd_tflops": round(bwd_flops / (bwd_med * 1e-3) / 1e12, 1),
    }


def run_diag_a() -> dict[str, Any]:
    print("\n================ DIAG A: FA3D cuDNN SDPA AUDIT (sm_103) ================", flush=True)
    dev = torch.device("cuda")
    results: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0),
        "cases": {},
    }

    for L in (8200, 4616):
        for layout in ("BHLD_contig", "BLHD_transposed"):
            key = f"L{L}_{layout}"
            if layout == "BHLD_contig":
                q = torch.randn(4, 16, L, 128, device=dev, dtype=torch.bfloat16)
                k = torch.randn(4, 16, L, 128, device=dev, dtype=torch.bfloat16)
                v = torch.randn(4, 16, L, 128, device=dev, dtype=torch.bfloat16)
            else:
                q = torch.randn(4, L, 16, 128, device=dev, dtype=torch.bfloat16).transpose(1, 2)
                k = torch.randn(4, L, 16, 128, device=dev, dtype=torch.bfloat16).transpose(1, 2)
                v = torch.randn(4, L, 16, 128, device=dev, dtype=torch.bfloat16).transpose(1, 2)
            caps = _check_sdpa_caps(q, k, v)
            kernels = _profile_sdpa_kernels(q, k, v)
            del q, k, v
            torch.cuda.empty_cache()

            timings: dict[str, Any] = {}
            for bname, backend in (
                ("default", None),
                ("cudnn", SDPBackend.CUDNN_ATTENTION),
                ("flash", SDPBackend.FLASH_ATTENTION),
                ("efficient", SDPBackend.EFFICIENT_ATTENTION),
            ):
                timings[bname] = _bench_sdpa_case(4, 16, L, 128, layout, backend)
                torch.cuda.empty_cache()

            results["cases"][key] = {
                "caps": caps,
                "default_kernels": kernels,
                "timings": timings,
            }
            d_t = timings["default"]
            c_t = timings["cudnn"]
            f_t = timings["flash"]
            def _fmt_t(t: dict[str, Any]) -> str:
                if not t.get("supported"):
                    return str(t)
                return f"fwd={t['fwd_ms_med']}ms bwd={t['bwd_ms_med']}ms tot={t['tot_ms_med']}ms"

            print(
                f"[{key}] caps={caps}\n"
                f"  default: fwd={d_t.get('fwd_ms_med')}ms ({d_t.get('fwd_tflops')} TF) | "
                f"bwd={d_t.get('bwd_ms_med')}ms ({d_t.get('bwd_tflops')} TF) | tot={d_t.get('tot_ms_med')}ms\n"
                f"  cudnn  : {_fmt_t(c_t)}\n"
                f"  flash  : {_fmt_t(f_t)}\n"
                f"  default_fwd_kernels: {kernels['fwd_kernels'][:3]}\n"
                f"  default_bwd_kernels: {kernels['bwd_kernels'][:3]}",
                flush=True,
            )
    return results


def _build_diag_b_model(preset: str, img_size: int, model_overrides: dict[str, Any] | None = None) -> nn.Module:
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.models import build_vos_model

    overrides = dict(model_overrides or {})
    overrides.setdefault("fov_norm_rope", True)
    model = build_vos_model(
        preset,
        t_len=8,
        img_size=img_size,
        hyena_backend="triton",
        grad_checkpoint=False,
        **overrides,
    ).to("cuda")

    fp8_cfg = FP8Config(
        enabled=True,
        recipe="mxfp8",
        min_m=4096,
        min_dim=int(model.config.min_matrix_dim),
        grad_dtype="e4m3fn",
        fp8_eval=False,
    )
    convert_vos_trunk_to_fp8(model, fp8_cfg)
    if hasattr(model, "enable_channels_last_conv"):
        model.enable_channels_last_conv()
    return model


def _bench_model_per_block(
    preset: str,
    img_size: int,
    model_overrides: dict[str, Any] | None = None,
    warmup: int = 5,
    iters: int = 15,
) -> dict[str, Any]:
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.train_vos import SyntheticVOSPrefetcher, _enrich_corr_aux_bwd_warp

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model = _build_diag_b_model(preset, img_size, model_overrides)
    model.train()

    criterion = VOSLoss(
        loss_version="v2",
        bce_weight=1.0,
        focal_weight=2.0,
        dice_weight=1.0,
        occ_weight=0.5,
        prompt_recon_weight=0.05,
        aux_weight=0.35,
        lovasz_weight=0.45,
        boundary_tversky_weight=0.10,
        corr_aux_weight=0.10,
        occ_focal_gamma=1.5,
        occ_pos_weight=0.50,
        joint_empty_weight=0.15,
        empty_max_logit_weight=0.30,
    )
    criterion.set_ohem_top_frac(0.35)

    prefetcher = SyntheticVOSPrefetcher(4, 8, img_size, img_size, "cuda", dtype=torch.bfloat16, seed=42)
    # Pre-generate a fixed realistic batch (with ~20% empty frames on t>0 so empty-loss path runs)
    batch = prefetcher.next_batch()
    batch.target_masks[:, 5:] = 0.0

    # Per-block fwd/bwd event hooks
    n_blocks = len(model.blocks)
    block_kinds = [getattr(b, "kind", "?") for b in model.blocks]
    active_recording = {"on": False}
    cur_blk_fwd: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    cur_blk_bwd: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    blk_fwd_by_step: list[list[tuple[torch.cuda.Event, torch.cuda.Event]]] = []
    blk_bwd_by_step: list[list[tuple[torch.cuda.Event, torch.cuda.Event]]] = []

    handles: list[Any] = []
    fwd_starts: list[torch.cuda.Event | None] = [None] * n_blocks
    bwd_starts: list[torch.cuda.Event | None] = [None] * n_blocks

    for bi, blk in enumerate(model.blocks):
        def _mk_fpre(idx: int):
            def _hook(_mod, _inp):
                if active_recording["on"]:
                    ev = torch.cuda.Event(enable_timing=True)
                    ev.record()
                    fwd_starts[idx] = ev
            return _hook

        def _mk_fpost(idx: int):
            def _hook(_mod, _inp, _out):
                if active_recording["on"] and fwd_starts[idx] is not None:
                    ev = torch.cuda.Event(enable_timing=True)
                    ev.record()
                    cur_blk_fwd[idx] = (fwd_starts[idx], ev)  # type: ignore[assignment]
            return _hook

        def _mk_bpre(idx: int):
            def _hook(_mod, _grad_out):
                if active_recording["on"]:
                    ev = torch.cuda.Event(enable_timing=True)
                    ev.record()
                    bwd_starts[idx] = ev
            return _hook

        def _mk_bpost(idx: int):
            def _hook(_mod, _grad_in, _grad_out):
                if active_recording["on"] and bwd_starts[idx] is not None:
                    ev = torch.cuda.Event(enable_timing=True)
                    ev.record()
                    cur_blk_bwd[idx] = (bwd_starts[idx], ev)  # type: ignore[assignment]
            return _hook

        handles.append(blk.register_forward_pre_hook(_mk_fpre(bi)))
        handles.append(blk.register_forward_hook(_mk_fpost(bi)))
        handles.append(blk.register_full_backward_pre_hook(_mk_bpre(bi)))
        handles.append(blk.register_full_backward_hook(_mk_bpost(bi)))

    def _run_step() -> None:
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch.frames, batch.prompt_mask.contiguous(), return_aux=True)
            corr_aux = out.get("corr_aux")
            if corr_aux:
                corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
            loss, _ = criterion(
                out["mask_logits"],
                batch.target_masks,
                occ_logits=out.get("occ_logits"),
                valid_frame_mask=batch.valid_frame_mask,
                ignore_pixel_mask=batch.ignore_pixel_mask,
                sample_weights=batch.sample_weights,
                aux_mask_logits=out.get("aux_mask_logits"),
                corr_aux_dict=corr_aux,
                corr_aux_weight=0.10,
                return_metrics=False,
            )
        loss.backward()

    for _ in range(warmup):
        _run_step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    step_evs: list[tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]] = []
    active_recording["on"] = True
    for _ in range(iters):
        cur_blk_fwd = [(None, None)] * n_blocks  # type: ignore[list-item]
        cur_blk_bwd = [(None, None)] * n_blocks  # type: ignore[list-item]
        model.zero_grad(set_to_none=True)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        e0.record()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch.frames, batch.prompt_mask.contiguous(), return_aux=True)
            corr_aux = out.get("corr_aux")
            if corr_aux:
                corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
            loss, _ = criterion(
                out["mask_logits"],
                batch.target_masks,
                occ_logits=out.get("occ_logits"),
                valid_frame_mask=batch.valid_frame_mask,
                ignore_pixel_mask=batch.ignore_pixel_mask,
                sample_weights=batch.sample_weights,
                aux_mask_logits=out.get("aux_mask_logits"),
                corr_aux_dict=corr_aux,
                corr_aux_weight=0.10,
                return_metrics=False,
            )
        e1.record()
        loss.backward()
        e2.record()
        step_evs.append((e0, e1, e2))
        blk_fwd_by_step.append(list(cur_blk_fwd))
        blk_bwd_by_step.append(list(cur_blk_bwd))
    torch.cuda.synchronize()
    active_recording["on"] = False

    for h in handles:
        h.remove()

    fwd_ms = [e0.elapsed_time(e1) for e0, e1, _ in step_evs]
    bwd_ms = [e1.elapsed_time(e2) for _, e1, e2 in step_evs]
    tot_ms = [e0.elapsed_time(e2) for e0, _, e2 in step_evs]

    per_block: dict[str, dict[str, float]] = {}
    for bi in range(n_blocks):
        bf = [
            st[bi][0].elapsed_time(st[bi][1])
            for st in blk_fwd_by_step
            if st[bi][0] is not None and st[bi][1] is not None
        ]
        bb = [
            st[bi][0].elapsed_time(st[bi][1])
            for st in blk_bwd_by_step
            if st[bi][0] is not None and st[bi][1] is not None
        ]
        per_block[f"blk{bi}_{block_kinds[bi]}"] = {
            "fwd_med": round(statistics.median(bf), 3) if bf else 0.0,
            "bwd_med": round(statistics.median(bb), 3) if bb else 0.0,
            "bwd_p90": round(_pct(bb, 90), 3) if bb else 0.0,
        }

    peak_gib = torch.cuda.max_memory_allocated() / (1024**3)
    res = {
        "preset": preset,
        "img_size": img_size,
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "fwd_p10_p50_p90": [round(_pct(fwd_ms, 10), 2), round(_pct(fwd_ms, 50), 2), round(_pct(fwd_ms, 90), 2)],
        "bwd_p10_p50_p90": [round(_pct(bwd_ms, 10), 2), round(_pct(bwd_ms, 50), 2), round(_pct(bwd_ms, 90), 2)],
        "tot_p50": round(_pct(tot_ms, 50), 2),
        "peak_vram_gib": round(peak_gib, 2),
        "per_block": per_block,
    }
    del model, batch, criterion
    gc.collect()
    torch.cuda.empty_cache()
    return res


def _bench_gdn2_isolated() -> dict[str, Any]:
    """Isolate GDN2 mixer fwd/bwd at 384^2 (N=576), 512^2 (N=1024), and padded 24x28 (N=672)."""
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.models import build_vos_model

    model = build_vos_model("corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="triton").to("cuda")
    fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=int(model.config.min_matrix_dim))
    convert_vos_trunk_to_fp8(model, fp8_cfg)
    gdn2 = model.blocks[1].mixer
    gdn2.train()

    out: dict[str, Any] = {}
    for label, (Hp, Wp) in (("384_N576", (24, 24)), ("pad_N640", (20, 32)), ("512_N1024", (32, 32))):
        B, T, R, C = 4, 8, 8, 2048
        L = R + T * Hp * Wp
        x = torch.randn(B, L, C, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        go = torch.randn(B, L, C, device="cuda", dtype=torch.bfloat16)

        for _ in range(5):
            gdn2.zero_grad(set_to_none=True)
            x.grad = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = gdn2(x, grid_thw=(T, Hp, Wp), n_prefix_tokens=R)
            y.backward(go)
        torch.cuda.synchronize()

        evs = []
        for _ in range(20):
            gdn2.zero_grad(set_to_none=True)
            x.grad = None
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            e0.record()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = gdn2(x, grid_thw=(T, Hp, Wp), n_prefix_tokens=R)
            e1.record()
            y.backward(go)
            e2.record()
            evs.append((e0, e1, e2))
        torch.cuda.synchronize()

        fms = [a.elapsed_time(b) for a, b, _ in evs]
        bms = [b.elapsed_time(c) for _, b, c in evs]

        # Profile top backward kernels on 1 step
        gdn2.zero_grad(set_to_none=True)
        x.grad = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = gdn2(x, grid_thw=(T, Hp, Wp), n_prefix_tokens=R)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            y.backward(go)
            torch.cuda.synchronize()
        bwd_top = []
        for evt in sorted(prof.key_averages(), key=lambda e: getattr(e, "self_device_time_total", 0), reverse=True):
            t_ms = getattr(evt, "self_device_time_total", 0) / 1000.0
            if t_ms > 0.02 and not evt.key.startswith("aten::"):
                bwd_top.append(f"{evt.key[:70]}: {t_ms:.3f}ms")
            if len(bwd_top) >= 8:
                break

        out[label] = {
            "grid_thw": [T, Hp, Wp],
            "N": Hp * Wp,
            "L": L,
            "fwd_med_ms": round(statistics.median(fms), 3),
            "bwd_p10_p50_p90_ms": [round(_pct(bms, 10), 3), round(_pct(bms, 50), 3), round(_pct(bms, 90), 3)],
            "bwd_top_kernels": bwd_top,
        }
        print(
            f"[GDN2 isolated {label}] fwd={out[label]['fwd_med_ms']}ms | "
            f"bwd p10/p50/p90={out[label]['bwd_p10_p50_p90_ms']}ms\n"
            f"  top bwd kernels: {bwd_top[:5]}",
            flush=True,
        )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def run_diag_b() -> dict[str, Any]:
    print("\n================ DIAG B: P0-3 384^2 BWD ANOMALY BISECT (1x GB300) ================", flush=True)
    res: dict[str, Any] = {"models": {}, "gdn2_isolated": {}}
    configs = [
        ("corrgdn2_v2_384", "corrgdn2_v2_2048_l8", 384, None),
        ("corr4d_nos8_384", "corr4d_v2_2048_l8_1to3", 384, {"use_s8_anchor_corr": False, "use_s8_aux": False}),
        ("corrgdn2_v2_512", "corrgdn2_v2_2048_l8", 512, None),
        ("corr4d_nos8_512", "corr4d_v2_2048_l8_1to3", 512, {"use_s8_anchor_corr": False, "use_s8_aux": False}),
    ]
    for label, preset, sz, ov in configs:
        r = _bench_model_per_block(preset, sz, ov)
        res["models"][label] = r
        print(
            f"[{label}] fwd={r['fwd_p10_p50_p90']}ms | bwd={r['bwd_p10_p50_p90']}ms | "
            f"tot_p50={r['tot_p50']}ms | vram={r['peak_vram_gib']}GiB",
            flush=True,
        )
        blk_str = " | ".join(
            f"{k}:f={v['fwd_med']}/b={v['bwd_med']}" for k, v in r["per_block"].items()
        )
        print(f"  blocks: {blk_str}", flush=True)

    res["gdn2_isolated"] = _bench_gdn2_isolated()
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Blackwell GB300 Phase-1 Diagnostics A & B")
    p.add_argument("--only", choices=["all", "a", "b"], default="all")
    p.add_argument(
        "--out",
        type=str,
        default="/home/catid/video_model/gb300_speedup_lab/benchmarks/diag_blackwell_baselines.json",
    )
    args = p.parse_args()

    out: dict[str, Any] = {}
    if args.only in ("all", "a"):
        out["diag_a"] = run_diag_a()
    if args.only in ("all", "b"):
        out["diag_b"] = run_diag_b()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved diagnostics JSON to {out_path}", flush=True)


if __name__ == "__main__":
    main()
