"""Benchmark all 6 ~128M video-native HyenaND + Full Attention VOS models on Blackwell GPU.

Measures for every architecture (`bf16`, warmed-up + torch.cuda.synchronize()):
  - Exact parameter breakdown (total / backbone / neck / propagator / mask enc+dec)
  - Training step throughput & VRAM at `384x640, T=8, B=2, K=3` (fwd+bwd, eager)
  - Inference latency, FPS, peak VRAM, and streaming state MB at:
      1. `384x640` (clip T=8 + causal streaming T=1 uncached vs static-filter-cached!)
      2. `480x854` (DAVIS 480p streaming T=1 static-filter-cached + clip T=8)
      3. `1080x1920` (Full HD native streaming T=1 static-filter-cached, OOM-guarded!)
  - Saves atomic JSON to `/home/catid/distill_vos/src/models/bench_models_128m.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models import (
    DISTILL_ARCH_NAMES,
    SUPPORTED_DISTILL_ARCH_NAMES,
    WAVE6_DISTILL_ARCH_NAMES,
    WAVE7_DISTILL_ARCH_NAMES,
    WAVE11_DISTILL_ARCH_NAMES,
    BaseDistillVOS,
    build_distill_vos_model,
    tensor_tree_nbytes,
)
from src.models.st_blocks import _BLOCK_CAUSAL_MASK_CACHE, _SPATIAL_ROPE_ANGLES_CACHE


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _param_breakdown(model: BaseDistillVOS) -> Dict[str, float]:
    n_tot = sum(p.numel() for p in model.parameters())
    n_bb = sum(p.numel() for p in model.backbone.parameters())
    n_neck = sum(p.numel() for p in model.neck.parameters())
    n_prop = sum(p.numel() for p in model.propagator.parameters())
    n_ed = sum(p.numel() for p in model.mask_encoder.parameters()) + sum(
        p.numel() for p in model.mask_decoder.parameters()
    )
    return {
        "total_m": round(n_tot / 1e6, 3),
        "backbone_m": round(n_bb / 1e6, 3),
        "neck_m": round(n_neck / 1e6, 3),
        "propagator_m": round(n_prop / 1e6, 3),
        "mask_enc_dec_m": round(n_ed / 1e6, 3),
    }


def _bench_train_step(
    arch: str,
    hw: Tuple[int, int] = (384, 640),
    batch_size: int = 2,
    clip_t: int = 8,
    num_objects: int = 3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    """Measure eager bf16 fwd+bwd training latency & peak VRAM at production clip shape."""
    h, w = hw
    model = None
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model = build_distill_vos_model(arch, ref_hw=hw, ref_t=clip_t, window_t=8).to(device).train()
        frames = torch.randn(batch_size, clip_t, 3, h, w, device=device)
        pmasks = torch.zeros(batch_size, clip_t, num_objects, h, w, device=device)
        pmasks[:, 0, :, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1.0
        hp = torch.zeros(batch_size, clip_t, num_objects, device=device, dtype=torch.bool)
        hp[:, 0] = True
        valid = torch.ones(batch_size, num_objects, device=device, dtype=torch.bool)

        def _one_step() -> None:
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
                loss = out["logits"].float().pow(2).mean() + out["aux_logits_8"].float().pow(2).mean()
            loss.backward()

        for _ in range(2):
            _one_step()
        torch.cuda.synchronize(device)
        iters = 5
        t0 = time.perf_counter()
        for _ in range(iters):
            _one_step()
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        return {
            "status": "ok",
            "batch_size": batch_size,
            "clip_T": clip_t,
            "num_objects": num_objects,
            "step_ms": round(ms, 2),
            "clips_per_sec": round(1000.0 * batch_size / ms, 2),
            "peak_vram_gb": round(peak_gb, 2),
        }
    except torch.cuda.OutOfMemoryError as exc:
        return {"status": "oom", "error": str(exc).splitlines()[0][:180]}
    finally:
        if model is not None:
            del model
        _BLOCK_CAUSAL_MASK_CACHE.clear()
        _SPATIAL_ROPE_ANGLES_CACHE.clear()
        gc.collect()
        torch.cuda.empty_cache()


@torch.no_grad()
def _bench_eval_res(
    arch: str,
    hw: Tuple[int, int],
    clip_t: int = 8,
    measure_uncached: bool = False,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    """Measure clip T=8 & steady-state streaming T=1 (static-filter-cached + optional uncached)."""
    h, w = hw
    k = 1
    out: Dict[str, Any] = {"hw": f"{h}x{w}"}
    model = None
    try:
        torch.cuda.empty_cache()
        model = build_distill_vos_model(arch, ref_hw=hw, ref_t=clip_t, window_t=8).to(device).eval()

        # 1. Clip inference (with static filter cache) — skip huge T=8 at 1080p for non-3D models to save time
        if (h * w <= 480 * 960) or (not model.supports_streaming):
            model.enable_static_filter_cache()
            try:
                frames = torch.randn(1, clip_t, 3, h, w, device=device, dtype=torch.bfloat16)
                pmasks = torch.zeros(1, clip_t, k, h, w, device=device, dtype=torch.bfloat16)
                pmasks[:, 0, 0, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1.0
                hp = torch.zeros(1, clip_t, k, device=device, dtype=torch.bool)
                hp[:, 0] = True
                valid = torch.ones(1, k, device=device, dtype=torch.bool)

                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for _ in range(2):
                        _ = model.forward_clip(
                            frames, pmasks, hp, valid_objects=valid, return_aux=False, return_features=False
                        )
                    torch.cuda.synchronize(device)
                    iters = 6 if h * w <= 480 * 960 else 3
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        _ = model.forward_clip(
                            frames, pmasks, hp, valid_objects=valid, return_aux=False, return_features=False
                        )
                    torch.cuda.synchronize(device)
                    clip_ms = (time.perf_counter() - t0) * 1000.0 / iters
                out["clip_T"] = clip_t
                out["clip_ms_per_frame"] = round(clip_ms / clip_t, 2)
                out["clip_fps"] = round(1000.0 * clip_t / clip_ms, 2)
                out["clip_peak_vram_mb"] = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
            except torch.cuda.OutOfMemoryError as exc:
                out["clip_status"] = "oom"
                out["clip_error"] = str(exc).splitlines()[0][:160]
            finally:
                _BLOCK_CAUSAL_MASK_CACHE.clear()
                gc.collect()
                torch.cuda.empty_cache()

        # 2. Causal Streaming T=1 (full W_t=8 KV/FIFO + M=6 MemAttn steady state)
        if model.supports_streaming:
            frame = torch.randn(1, 3, h, w, device=device, dtype=torch.bfloat16)
            pm = torch.zeros(1, k, h, w, device=device, dtype=torch.bfloat16)
            pm[:, 0, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1.0
            hp0 = torch.ones(1, k, device=device, dtype=torch.bool)
            hp1 = torch.zeros(1, k, device=device, dtype=torch.bool)
            valid = torch.ones(1, k, device=device, dtype=torch.bool)

            def _run_stream(use_cache: bool) -> Dict[str, Any]:
                if use_cache:
                    model.enable_static_filter_cache()
                else:
                    model.disable_static_filter_cache()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    st = model.init_streaming_state(1, k, h, w, device, torch.bfloat16)
                    _, _, st = model.streaming_step(frame, pm, hp0, st, valid_objects=valid)
                    # Fill full window_t=8 backbone state + M=6 MemAttn bank
                    for _ in range(9):
                        _, _, st = model.streaming_step(frame, None, hp1, st, valid_objects=valid)
                    torch.cuda.synchronize(device)
                    tp0 = time.perf_counter()
                    _, _, st = model.streaming_step(frame, None, hp1, st, valid_objects=valid)
                    torch.cuda.synchronize(device)
                    probe_ms = (time.perf_counter() - tp0) * 1000.0
                    iters = 20 if probe_ms < 50.0 else (10 if probe_ms < 180.0 else 5)

                    bb_mb = tensor_tree_nbytes(st.backbone_state) / (1024**2)
                    mem_mb = tensor_tree_nbytes(st.mem_state) / (1024**2)
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        _, _, st = model.streaming_step(frame, None, hp1, st, valid_objects=valid)
                    torch.cuda.synchronize(device)
                    ms = (time.perf_counter() - t0) * 1000.0 / iters
                peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
                return {
                    "stream_ms_per_frame": round(ms, 2),
                    "stream_fps": round(1000.0 / ms, 2),
                    "stream_peak_vram_mb": round(peak_mb, 1),
                    "backbone_state_mb_bf16": round(bb_mb, 2),
                    "mem_state_mb_per_obj_bf16": round(mem_mb, 2),
                    "total_state_mb_k1_bf16": round(bb_mb + mem_mb, 2),
                }

            try:
                cached = _run_stream(use_cache=True)
                out.update(cached)
                if measure_uncached:
                    uncached = _run_stream(use_cache=False)
                    out["stream_uncached_ms_per_frame"] = uncached["stream_ms_per_frame"]
                    out["stream_uncached_fps"] = uncached["stream_fps"]
                    out["static_cache_speedup"] = round(
                        uncached["stream_ms_per_frame"] / max(cached["stream_ms_per_frame"], 1e-3), 2
                    )
            except torch.cuda.OutOfMemoryError as exc:
                out["stream_status"] = "oom"
                out["stream_error"] = str(exc).splitlines()[0][:160]
        else:
            out["stream_fps"] = None
            out["stream_ms_per_frame"] = None
    finally:
        if model is not None:
            del model
        _BLOCK_CAUSAL_MASK_CACHE.clear()
        _SPATIAL_ROPE_ANGLES_CACHE.clear()
        gc.collect()
        torch.cuda.empty_cache()
    return out


def _bench_regional_train_step(
    arch: str,
    hw: Tuple[int, int] = (384, 640),
    batch_size: int = 4,
    clip_t: int = 8,
    num_objects: int = 3,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    """Measure regional-compiled bf16 fwd+bwd training latency, VRAM, and steady-state recompiles."""
    from src.train_distill import DistillTrainWrapper, _apply_regional_compile, _get_dynamo_frame_count

    h, w = hw
    wrapper = None
    model = None
    try:
        torch._dynamo.reset()
        _BLOCK_CAUSAL_MASK_CACHE.clear()
        _SPATIAL_ROPE_ANGLES_CACHE.clear()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model = build_distill_vos_model(
            arch, drop_path_rate=0.05, ref_hw=hw, ref_t=clip_t, window_t=8
        ).to(device).train()
        wrapper = DistillTrainWrapper(student=model, projectors=None).to(device).train()
        n_comp = _apply_regional_compile(wrapper, mode="default", fullgraph=False)

        frames = torch.randn(batch_size, clip_t, 3, h, w, device=device)
        pmasks = torch.zeros(batch_size, clip_t, num_objects, h, w, device=device)
        pmasks[:, 0, :, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1.0
        hp = torch.zeros(batch_size, clip_t, num_objects, device=device, dtype=torch.bool)
        hp[:, 0] = True
        valid = torch.ones(batch_size, num_objects, device=device, dtype=torch.bool)

        def _one_step() -> None:
            wrapper.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out, _ = wrapper(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
                loss = out["logits"].float().pow(2).mean() + out["aux_logits_8"].float().pow(2).mean()
            loss.backward()

        tw0 = time.perf_counter()
        for _ in range(3):
            _one_step()
        torch.cuda.synchronize(device)
        warmup_s = time.perf_counter() - tw0
        c_warm = _get_dynamo_frame_count()

        torch.cuda.reset_peak_memory_stats(device)
        iters = 8
        t0 = time.perf_counter()
        for _ in range(iters):
            _one_step()
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        c_end = _get_dynamo_frame_count()
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        return {
            "status": "ok",
            "batch_size": batch_size,
            "clip_T": clip_t,
            "num_objects": num_objects,
            "compiled_regions": n_comp,
            "warmup_sec": round(warmup_s, 1),
            "steady_recompiles": c_end - c_warm,
            "step_ms": round(ms, 2),
            "clips_per_sec_1gpu": round(1000.0 * batch_size / ms, 2),
            "est_clips_per_sec_4gpu": round(4000.0 * batch_size / ms, 2),
            "peak_vram_gb": round(peak_gb, 2),
        }
    except torch.cuda.OutOfMemoryError as exc:
        return {"status": "oom", "error": str(exc).splitlines()[0][:180]}
    finally:
        if wrapper is not None:
            del wrapper
        if model is not None:
            del model
        _BLOCK_CAUSAL_MASK_CACHE.clear()
        _SPATIAL_ROPE_ANGLES_CACHE.clear()
        gc.collect()
        torch.cuda.empty_cache()


@torch.no_grad()
def _bench_mose_k20(
    arch: str,
    hw: Tuple[int, int] = (480, 854),
    num_objects: int = 20,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    """Measure MOSE worst-case K=20 @ 480x854 steady-state streaming VRAM & FPS."""
    h, w = hw
    model = None
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(device).eval()
        if not model.supports_streaming:
            return {"status": "not_streaming"}
        model.enable_static_filter_cache()
        frame = torch.randn(1, 3, h, w, device=device, dtype=torch.bfloat16)
        pm = torch.zeros(1, num_objects, h, w, device=device, dtype=torch.bfloat16)
        for i in range(num_objects):
            y0, x0 = (i * 20) % (h - 40), (i * 37) % (w - 40)
            pm[:, i, y0 : y0 + 32, x0 : x0 + 32] = 1.0
        hp0 = torch.ones(1, num_objects, device=device, dtype=torch.bool)
        hp1 = torch.zeros(1, num_objects, device=device, dtype=torch.bool)
        valid = torch.ones(1, num_objects, device=device, dtype=torch.bool)

        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            st = model.init_streaming_state(1, num_objects, h, w, device, torch.bfloat16)
            _, _, st = model.streaming_step(frame, pm, hp0, st, valid_objects=valid)
            for _ in range(9):
                _, _, st = model.streaming_step(frame, None, hp1, st, valid_objects=valid)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(5):
                _, _, st = model.streaming_step(frame, None, hp1, st, valid_objects=valid)
            torch.cuda.synchronize(device)
            ms = (time.perf_counter() - t0) * 1000.0 / 5.0
            mem_mb_total = tensor_tree_nbytes(st.mem_state) / (1024**2)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        return {
            "status": "ok",
            "hw": f"{h}x{w}",
            "K": num_objects,
            "stream_ms_per_frame": round(ms, 2),
            "stream_fps": round(1000.0 / ms, 2),
            "peak_vram_gb": round(peak_gb, 2),
            "mem_state_mb_total": round(mem_mb_total, 2),
        }
    except torch.cuda.OutOfMemoryError as exc:
        return {"status": "oom", "error": str(exc).splitlines()[0][:180]}
    finally:
        if model is not None:
            del model
        _BLOCK_CAUSAL_MASK_CACHE.clear()
        _SPATIAL_ROPE_ANGLES_CACHE.clear()
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ~128M video VOS models (baseline + Wave 6)")
    parser.add_argument(
        "--out-json",
        type=str,
        default=str(REPO_ROOT / "src/models/bench_models_128m.json"),
    )
    parser.add_argument(
        "--arches",
        type=str,
        default="baseline",
        help="Preset ('baseline', 'wave6', 'wave6_plus_champs', 'wave7', 'wave7_plus_champs', 'wave11', 'wave11_plus_champs', 'all') or comma-separated arch names",
    )
    parser.add_argument(
        "--bench-regional",
        action="store_true",
        help="Also benchmark regional-compiled bs=4, T=8, K=3 training step & MOSE K=20 streaming",
    )
    parser.add_argument(
        "--bench-stage2-448",
        action="store_true",
        help="Also benchmark eager bf16 Stage-2 high-res 448x768 (B=2, T=8, K=3) training step",
    )
    parser.add_argument(
        "--merge-json",
        action="store_true",
        help="Merge benchmarked models into existing --out-json if present",
    )
    args = parser.parse_args()

    preset = args.arches.strip()
    if preset == "baseline":
        arches = list(DISTILL_ARCH_NAMES)
    elif preset == "wave6":
        arches = list(WAVE6_DISTILL_ARCH_NAMES)
    elif preset == "wave6_plus_champs":
        arches = ["vid_hhha_st_heavy_128m", "vid_vit5_ha_3d_iso_128m", *WAVE6_DISTILL_ARCH_NAMES]
    elif preset == "wave7":
        arches = list(WAVE7_DISTILL_ARCH_NAMES)
    elif preset == "wave7_plus_champs":
        arches = [
            "vid_vit5_hhha_3d_iso_128m",
            "vid_hhha_memv2_128m",
            "vid_hhha_st_heavy_128m",
            *WAVE7_DISTILL_ARCH_NAMES,
        ]
    elif preset == "wave11":
        arches = list(WAVE11_DISTILL_ARCH_NAMES)
    elif preset == "wave11_plus_champs":
        arches = [
            "vid_hhha_st_heavy_128m",
            "vid_vit5_hhha_3d_iso_128m",
            *WAVE11_DISTILL_ARCH_NAMES,
        ]
    elif preset == "all":
        arches = list(SUPPORTED_DISTILL_ARCH_NAMES)
    else:
        arches = [a.strip() for a in preset.split(",") if a.strip()]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== {len(arches)}x ~128M Video-Native VOS Benchmark on {gpu_name} (PyTorch {torch.__version__}) ===")

    out_path = Path(args.out_json)
    if args.merge_json and out_path.is_file():
        with open(out_path, "r", encoding="utf-8") as fh:
            results = json.load(fh)
        results["gpu"] = gpu_name
        results["torch_version"] = torch.__version__
        results.setdefault("models", {})
    else:
        results = {
            "gpu": gpu_name,
            "torch_version": torch.__version__,
            "models": {},
        }

    for arch in arches:
        print(f"\n--- {arch} ---", flush=True)
        m_cpu = build_distill_vos_model(arch)
        params = _param_breakdown(m_cpu)
        supports_streaming = m_cpu.supports_streaming
        del m_cpu

        train_384 = _bench_train_step(arch, hw=(384, 640), batch_size=2, clip_t=8, num_objects=3, device=device)
        train_448 = (
            _bench_train_step(arch, hw=(448, 768), batch_size=2, clip_t=8, num_objects=3, device=device)
            if args.bench_stage2_448
            else None
        )
        train_reg = (
            _bench_regional_train_step(arch, hw=(384, 640), batch_size=4, clip_t=8, num_objects=3, device=device)
            if args.bench_regional
            else None
        )
        res_384 = _bench_eval_res(arch, hw=(384, 640), clip_t=8, measure_uncached=True, device=device)
        res_480 = _bench_eval_res(arch, hw=(480, 854), clip_t=8, measure_uncached=False, device=device)
        res_1080 = _bench_eval_res(arch, hw=(1080, 1920), clip_t=8, measure_uncached=False, device=device)
        mose_k20 = _bench_mose_k20(arch, hw=(480, 854), num_objects=20, device=device) if args.bench_regional else None

        entry: Dict[str, Any] = {
            "supports_streaming": supports_streaming,
            "params": params,
            "train_384x640_b2_t8_k3": train_384,
            "resolutions": {
                "384x640": res_384,
                "480x854": res_480,
                "1080x1920": res_1080,
            },
        }
        if train_448 is not None:
            entry["train_448x768_b2_t8_k3"] = train_448
        if train_reg is not None:
            entry["train_regional_384x640_b4_t8_k3"] = train_reg
        if mose_k20 is not None:
            entry["mose_k20_480x854"] = mose_k20
        results["models"][arch] = entry

        print(
            f"  params={params['total_m']:.2f}M (bb={params['backbone_m']:.2f}M, neck={params['neck_m']:.2f}M, prop={params['propagator_m']:.2f}M) | "
            f"eager(B2,T8)={train_384.get('step_ms')}ms ({train_384.get('clips_per_sec')} c/s, {train_384.get('peak_vram_gb')}G)",
            flush=True,
        )
        if train_448 is not None:
            print(
                f"  eager_448x768(B2,T8): {train_448.get('step_ms')}ms ({train_448.get('clips_per_sec')} c/s, {train_448.get('peak_vram_gb')}G)",
                flush=True,
            )
        if train_reg is not None:
            print(
                f"  regional(B4,T8): {train_reg.get('step_ms')}ms ({train_reg.get('clips_per_sec_1gpu')} c/s 1G, "
                f"~{train_reg.get('est_clips_per_sec_4gpu')} c/s 4G, {train_reg.get('peak_vram_gb')}G, "
                f"recomp={train_reg.get('steady_recompiles')}, warm={train_reg.get('warmup_sec')}s)",
                flush=True,
            )
        print(
            f"  384x640: clip={res_384.get('clip_fps')} FPS | stream_cached={res_384.get('stream_fps')} FPS "
            f"(uncached={res_384.get('stream_uncached_fps')}, speedup={res_384.get('static_cache_speedup')}x) | "
            f"VRAM={res_384.get('stream_peak_vram_mb', res_384.get('clip_peak_vram_mb'))}MB | "
            f"state={res_384.get('total_state_mb_k1_bf16')}MB (mem={res_384.get('mem_state_mb_per_obj_bf16')}MB/obj)",
            flush=True,
        )
        print(
            f"  480x854: clip={res_480.get('clip_fps')} FPS | stream={res_480.get('stream_fps')} FPS "
            f"({res_480.get('stream_ms_per_frame')}ms, VRAM={res_480.get('stream_peak_vram_mb', res_480.get('clip_peak_vram_mb'))}MB)",
            flush=True,
        )
        print(
            f"  1080p  : clip={res_1080.get('clip_fps')} FPS | stream={res_1080.get('stream_fps')} FPS "
            f"({res_1080.get('stream_ms_per_frame')}ms, VRAM={res_1080.get('stream_peak_vram_mb', res_1080.get('clip_peak_vram_mb'))}MB)",
            flush=True,
        )
        if mose_k20 is not None:
            print(
                f"  MOSE K=20 480p: {mose_k20.get('stream_fps')} FPS ({mose_k20.get('stream_ms_per_frame')}ms, "
                f"VRAM={mose_k20.get('peak_vram_gb')}G, mem_state={mose_k20.get('mem_state_mb_total')}MB)",
                flush=True,
            )

    _atomic_write_json(Path(args.out_json), results)
    print(f"\nSaved benchmark JSON to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
