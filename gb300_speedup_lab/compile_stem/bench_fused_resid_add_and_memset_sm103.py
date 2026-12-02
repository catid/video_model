"""GB300 (`sm_103`) Live Benchmark for Priority 5b (`fused_resid_add_and_memset_sm103.py`).

Measures end-to-end training step latency (`fwd + VOSLoss + bwd`) and CUPTI kernel breakdown
(`CUDAFunctor_add<c10::BFloat16>`, `Memset (Device)`, `direct_copy_kernel_cuda`, peak VRAM)
at BOTH `512^2 T=8 mbs=4` AND `512^2 T=8 mbs=8` on `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_2048_l8`.
"""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
import statistics
import tempfile
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
from second_opt.vos.metrics import VOSLoss
from second_opt.vos.models import build_vos_model

from gb300_speedup_lab.compile_stem.fused_resid_add_and_memset_sm103 import (
    FusedResidMemsetConfig,
    audit_sm103_spills,
    patch_fused_resid_add_and_memset_sm103,
    unpatch_fused_resid_add_and_memset_sm103,
)
from gb300_speedup_lab.compile_stem.regional_compile import (
    apply_regional_compile,
    make_compilable_vos_loss,
    patch_channels_last_1x1,
)

DEFAULT_PRESET = "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_2048_l8"
DEFAULT_OUT_JSON = "/home/catid/gb300_runs/compile_stem/bench_5b_sm103.json"


def _build_synthetic_batch(
    mbs: int, T: int, H: int, W: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(20261130 + mbs)
    frames = torch.randn((mbs, T, 3, H, W), generator=g, dtype=torch.bfloat16).to(device, non_blocking=True)
    # Smooth synthetic target blob so boundary + Lovasz + BCE + occ losses exercise real branches
    yy = torch.linspace(-1.0, 1.0, H).view(1, 1, 1, H, 1)
    xx = torch.linspace(-1.0, 1.0, W).view(1, 1, 1, 1, W)
    tt = torch.linspace(-0.2, 0.2, T).view(1, T, 1, 1, 1)
    gt_masks = (((xx - tt) ** 2 + yy ** 2) < 0.18).to(dtype=torch.bfloat16).expand(mbs, T, 1, H, W).contiguous().to(device)
    prompt_mask = gt_masks[:, 0]  # [B, 1, H, W]
    gt_vis = torch.ones((mbs, T, 1), device=device, dtype=torch.bfloat16)
    return frames, prompt_mask, gt_masks, gt_vis


def _extract_cupti_metrics(prof_obj: Any) -> dict[str, float | int]:
    total_gpu_us = 0.0
    bf16_add_us = 0.0
    bf16_add_calls = 0
    all_add_us = 0.0
    all_add_calls = 0
    memset_us = 0.0
    memset_calls = 0
    copy_us = 0.0
    copy_calls = 0

    for evt in prof_obj.key_averages():
        k = evt.key
        cuda_us = float(getattr(evt, "device_time_total", getattr(evt, "cuda_time_total", 0.0)))
        self_cuda_us = float(getattr(evt, "self_device_time_total", getattr(evt, "self_cuda_time_total", cuda_us)))
        total_gpu_us += self_cuda_us
        cnt = int(evt.count)
        if "CUDAFunctor_add" in k or "CUDAFunctorOnSelf_add" in k:
            all_add_us += cuda_us
            all_add_calls += cnt
            if "BFloat16" in k:
                bf16_add_us += cuda_us
                bf16_add_calls += cnt
        elif "Memset" in k:
            memset_us += cuda_us
            memset_calls += cnt
        elif "direct_copy_kernel_cuda" in k:
            copy_us += cuda_us
            copy_calls += cnt

    return {
        "cupti_total_gpu_ms": round(total_gpu_us / 1000.0, 3),
        "cupti_bf16_add_ms": round(bf16_add_us / 1000.0, 3),
        "cupti_bf16_add_calls": bf16_add_calls,
        "cupti_all_add_ms": round(all_add_us / 1000.0, 3),
        "cupti_all_add_calls": all_add_calls,
        "cupti_memset_ms": round(memset_us / 1000.0, 3),
        "cupti_memset_calls": memset_calls,
        "cupti_direct_copy_ms": round(copy_us / 1000.0, 3),
        "cupti_direct_copy_calls": copy_calls,
    }


def _compute_total_grad_norm(model: nn.Module) -> float:
    norms = [p.grad.detach().float().norm(2) for p in model.parameters() if p.grad is not None]
    if not norms:
        return 0.0
    return float(torch.linalg.vector_norm(torch.stack(norms)).cpu().item())


def _bench_single_arm(
    *,
    preset: str,
    mbs: int,
    T: int,
    H: int,
    W: int,
    use_compile: bool,
    apply_5b: bool,
    warmup: int,
    iters: int,
    ref_logits: torch.Tensor | None = None,
    model_mode: str = "train",
) -> tuple[dict[str, Any], dict[str, Any]]:
    dev = torch.device("cuda")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    from second_opt.vos import nvfp4_mlp as nv4m, nvfp4_qkv as nv4q

    model = build_vos_model(preset).to(dev)
    if hasattr(model, "enable_channels_last_conv"):
        model.enable_channels_last_conv()
    patch_channels_last_1x1(model)
    convert_vos_trunk_to_fp8(model, FP8Config(enabled=True, recipe="mxfp8"))
    nv4m.enable_nvfp4_mlp(model, skip_last_n_blocks=1)
    nv4q.enable_nvfp4_qkv(model)
    nv4m.seed_nvfp4_sr_rank(0, 42)
    model.train(model_mode == "train")

    criterion: nn.Module = VOSLoss(loss_version="v2", aux_weight=0.25).to(dev)
    if apply_5b:
        patch_fused_resid_add_and_memset_sm103(model, FusedResidMemsetConfig())

    if use_compile:
        criterion = make_compilable_vos_loss(criterion, device=dev)
        apply_regional_compile(model, criterion=criterion, mode="default", dynamic=False)

    frames, prompt_mask, gt_masks, _gt_vis = _build_synthetic_batch(mbs, T, H, W, dev)

    def _run_step() -> tuple[torch.Tensor, torch.Tensor]:
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(frames, prompt_mask, return_aux=True)
            loss_res = criterion(
                out["mask_logits"],
                gt_masks,
                occ_logits=out.get("occ_logits"),
                aux_mask_logits=out.get("aux_mask_logits"),
                return_metrics=False,
            )
            loss = loss_res[0] if isinstance(loss_res, tuple) else loss_res
        loss.backward()
        return loss.detach(), out["mask_logits"].detach()

    # Warmup (populates NVFP4 delayed amax_ring + Triton/Inductor caches; step 0 captures untimed parity ref)
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    last_loss = torch.zeros((), device=dev)
    first_logits_cpu: torch.Tensor | None = None
    first_loss_val = float("nan")
    first_grad_norm = 0.0
    for step_idx in range(max(1, warmup)):
        last_loss, logits_cur = _run_step()
        if step_idx == 0:
            first_logits_cpu = logits_cur.detach().cpu()
            first_loss_val = float(last_loss.detach().cpu().item())
            first_grad_norm = _compute_total_grad_norm(model)
        del logits_cur
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.reset_peak_memory_stats(dev)

    # Timed CUDA-event iterations (disable CPython cyclic GC during timed window to avoid 8-15 ms host pauses)
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        # Re-prime GB300 SM boost clocks & steady-state stream queue after gc.collect() idle pause
        for _ in range(2):
            _run_step()
        for i in range(iters):
            starts[i].record()
            last_loss, _ = _run_step()
            ends[i].record()
        torch.cuda.synchronize()
    finally:
        if gc_was_enabled:
            gc.enable()

    times_ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    times_sorted = sorted(times_ms)
    median_ms = statistics.median(times_sorted)
    p90_ms = times_sorted[min(len(times_sorted) - 1, int(0.9 * len(times_sorted)))]
    mean_ms = statistics.fmean(times_sorted)
    peak_gib = torch.cuda.max_memory_allocated(dev) / float(1024**3)

    # 1-step CUPTI profile pass
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        _run_step()
    torch.cuda.synchronize()
    cupti = _extract_cupti_metrics(prof)

    assert first_logits_cpu is not None
    if not math.isfinite(first_loss_val):
        raise AssertionError(f"Non-finite first-step loss: {first_loss_val}")
    if model_mode == "train" and (not math.isfinite(first_grad_norm) or first_grad_norm <= 0.0):
        raise AssertionError(f"Invalid first-step backward grad norm: {first_grad_norm}")
    cos_val = 1.0
    logit_norm_ratio = 1.0
    if ref_logits is not None:
        ref_cpu = ref_logits.detach().cpu() if ref_logits.is_cuda else ref_logits
        cos_val = float(
            F.cosine_similarity(first_logits_cpu.double().flatten(), ref_cpu.double().flatten(), dim=0).item()
        )
        logit_norm_ratio = float(
            first_logits_cpu.double().norm().item() / max(1e-12, ref_cpu.double().norm().item())
        )

    if apply_5b:
        unpatch_fused_resid_add_and_memset_sm103(model)
    if use_compile:
        torch._dynamo.reset()

    res = {
        "preset": preset,
        "mbs": mbs,
        "resolution": f"{H}x{W}",
        "T": T,
        "compile_regions": use_compile,
        "model_mode": model_mode,
        "priority_5b_patched": apply_5b,
        "median_ms": round(median_ms, 3),
        "p90_ms": round(p90_ms, 3),
        "mean_ms": round(mean_ms, 3),
        "min_ms": round(times_sorted[0], 3),
        "loss": round(float(last_loss.item()), 5),
        "first_step_loss": round(first_loss_val, 6),
        "first_step_grad_norm": round(first_grad_norm, 6),
        "logits_cos_vs_ref": round(cos_val, 6),
        "logit_norm_ratio_vs_ref": round(logit_norm_ratio, 6),
        "loss_abs_diff_vs_ref": 0.0,
        "grad_norm_ratio_vs_ref": 1.0,
        "peak_alloc_gib": round(peak_gib, 3),
        **cupti,
    }

    saved_ref = {
        "logits": first_logits_cpu
        if ref_logits is None
        else (ref_logits.detach().cpu() if ref_logits.is_cuda else ref_logits),
        "loss": first_loss_val,
        "grad_norm": first_grad_norm,
    }
    del model, criterion, frames, prompt_mask, gt_masks, _gt_vis, prof
    gc.collect()
    torch.cuda.empty_cache()
    return res, saved_ref


def main() -> None:
    """Each arm runs in its own process (`--arm base` / `--arm opt`) so allocator / Triton-cache /
    Dynamo state from one arm can never bias the other. Wrap EACH invocation in `gpu_lock.sh`.
    `--arm opt` reads the matching base record + first-step logits written by `--arm base`."""
    ap = argparse.ArgumentParser()
    torch.set_num_threads(4)
    ap.add_argument("--preset", default=DEFAULT_PRESET)
    ap.add_argument("--mbs", type=int, default=None)
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--H", type=int, default=512)
    ap.add_argument("--W", type=int, default=512)
    ap.add_argument("--mode", choices=["eager", "compiled"], default=None)
    ap.add_argument("--arm", choices=["base", "opt"], default=None)
    ap.add_argument("--model-mode", choices=["train", "eval"], default="train")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--skip-spill-audit", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    abs_out_json = os.path.abspath(args.out_json)
    if args.dry_run:
        dry_payload = {
            "status": "dry_run_ok",
            "preset": args.preset,
            "mbs": 4 if args.mbs is None else args.mbs,
            "T": args.T,
            "resolution": f"{args.H}x{args.W}",
            "mode": args.mode or "compiled",
            "arm": args.arm or "opt",
            "model_mode": args.model_mode,
            "warmup": args.warmup,
            "iters": args.iters,
            "out_json": abs_out_json,
        }
        print(json.dumps(dry_payload, indent=2), flush=True)
        return
    if args.mbs is None or args.mode is None or args.arm is None:
        ap.error("--mbs, --mode, and --arm are required unless --dry-run is set")
    out_dir = os.path.dirname(abs_out_json)
    os.makedirs(out_dir, exist_ok=True)
    comp_flag = args.mode == "compiled"
    preset_slug = "".join(c if (c.isalnum() or c in "_-") else "_" for c in args.preset)
    out_stem = os.path.splitext(os.path.basename(abs_out_json))[0]
    out_stem_slug = "".join(c if (c.isalnum() or c in "_-") else "_" for c in out_stem)
    out_hash8 = hashlib.sha256(abs_out_json.encode("utf-8")).hexdigest()[:8]
    res_str = f"{args.H}x{args.W}"
    key = f"{preset_slug}_T{args.T}_{res_str}_mbs{args.mbs}_{args.mode}_{args.model_mode}"
    ref_path = os.path.join(out_dir, f"bench5b_ref_logits_{out_stem_slug}_{out_hash8}_{key}.pt")
    legacy_ref_path = os.path.join(out_dir, f"bench5b_ref_logits_{key}.pt")

    computed_spill_audit: dict[str, Any] | None = None
    if not args.skip_spill_audit:
        computed_spill_audit = audit_sm103_spills()

    apply_5b = args.arm == "opt"
    res, first_step_bundle = _bench_single_arm(
        preset=args.preset, mbs=args.mbs, T=args.T, H=args.H, W=args.W,
        use_compile=comp_flag, apply_5b=apply_5b, warmup=args.warmup, iters=args.iters,
        ref_logits=None, model_mode=args.model_mode,
    )
    first_logits_cpu = first_step_bundle["logits"]
    first_loss_val = float(first_step_bundle["loss"])
    first_grad_norm = float(first_step_bundle["grad_norm"])
    if apply_5b:
        eff_ref_path = ref_path
        if (
            not os.path.exists(eff_ref_path)
            and abs_out_json == os.path.abspath(DEFAULT_OUT_JSON)
            and os.path.exists(legacy_ref_path)
        ):
            eff_ref_path = legacy_ref_path
        if not os.path.exists(eff_ref_path):
            raise SystemExit(f"run --arm base first (missing {ref_path})")
        loaded_ref = torch.load(eff_ref_path, map_location="cpu", weights_only=True)
        if not isinstance(loaded_ref, dict) or not all(k in loaded_ref for k in ("logits", "loss", "grad_norm")):
            raise RuntimeError(
                f"Stale or malformed reference bundle {eff_ref_path} (got {type(loaded_ref).__name__}); re-run `--arm base` first."
            )
        ref_logits_cpu = loaded_ref["logits"]
        ref_loss_val = float(loaded_ref["loss"])
        ref_grad_norm = float(loaded_ref["grad_norm"])
        cos_val = float(
            F.cosine_similarity(first_logits_cpu.double().flatten(), ref_logits_cpu.double().flatten(), dim=0).item()
        )
        logit_norm_ratio = float(
            first_logits_cpu.double().norm().item() / max(1e-12, ref_logits_cpu.double().norm().item())
        )
        loss_abs_diff = abs(first_loss_val - ref_loss_val)
        grad_norm_ratio = (
            float(first_grad_norm / max(1e-12, ref_grad_norm)) if args.model_mode == "train" else 1.0
        )
        res["logits_cos_vs_ref"] = round(cos_val, 6)
        res["logit_norm_ratio_vs_ref"] = round(logit_norm_ratio, 6)
        res["loss_abs_diff_vs_ref"] = round(loss_abs_diff, 6)
        res["grad_norm_ratio_vs_ref"] = round(grad_norm_ratio, 6)
        # Under 4-bit NVFP4 (`E2M1`, 8 non-zero levels), a 1-ULP BF16 cuBLASLt-vs-cuDNN reassociation
        # in `corr_enc` (`cos=0.999986`) shifts ~0.4%/layer of 4-bit midpoint roundings in eager (`cos≈0.9916`,
        # `logit_norm_ratio≈0.9998`, `|Δloss|≈5e-4`, `grad_norm_ratio≈0.998`), whereas regional-compiled runs
        # execute identical Inductor `ConvNeXtBlock2D` graphs (`cos=1.000000`).
        min_cos = 0.999 if comp_flag else 0.990
        if cos_val < min_cos:
            raise AssertionError(f"Parity check failed: logits_cos_vs_ref={cos_val:.6f} < {min_cos:.3f}")
        if not (0.98 <= logit_norm_ratio <= 1.02):
            raise AssertionError(f"Parity check failed: logit_norm_ratio_vs_ref={logit_norm_ratio:.6f} out of [0.98, 1.02]")
        if loss_abs_diff > 0.02:
            raise AssertionError(
                f"Parity check failed: |opt_loss({first_loss_val:.6f}) - ref_loss({ref_loss_val:.6f})| = {loss_abs_diff:.6f} > 0.02"
            )
        if args.model_mode == "train" and not (0.95 <= grad_norm_ratio <= 1.05):
            raise AssertionError(
                f"Parity check failed: grad_norm_ratio_vs_ref={grad_norm_ratio:.6f} "
                f"(opt={first_grad_norm:.6f}, ref={ref_grad_norm:.6f}) out of [0.95, 1.05]"
            )
    else:
        tmp_rfd, tmp_ref_path = tempfile.mkstemp(prefix=".bench5b_ref_", suffix=".pt.tmp", dir=out_dir)
        os.close(tmp_rfd)
        try:
            torch.save(first_step_bundle, tmp_ref_path)
            os.replace(tmp_ref_path, ref_path)
        except BaseException:
            try:
                os.unlink(tmp_ref_path)
            except OSError:
                pass
            raise

    def _same_cell(r: dict[str, Any]) -> bool:
        return (
            r.get("preset", args.preset) == args.preset
            and r.get("T") == args.T
            and r.get("resolution") == res_str
            and r.get("mbs") == args.mbs
            and r.get("compile_regions") == comp_flag
            and r.get("model_mode", "train") == args.model_mode
        )

    lock_path = f"{abs_out_json}.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            records: list[dict[str, Any]] = []
            spill_audit: dict[str, Any] = {}
            if os.path.exists(abs_out_json):
                try:
                    with open(abs_out_json, "r", encoding="utf-8") as f:
                        prev = json.load(f)
                    records = list(prev.get("arms", []))
                    spill_audit = dict(prev.get("sm103a_ptxas_spills", {}))
                except Exception:
                    records = []
            if computed_spill_audit is not None:
                spill_audit = computed_spill_audit

            records = [r for r in records if not (_same_cell(r) and r.get("priority_5b_patched") == apply_5b)]
            records.append(res)
            tag = f"[mbs={args.mbs} {args.mode} {args.model_mode} {args.arm}]"
            print(f"{tag} median={res['median_ms']:.2f} ms min={res['min_ms']:.2f} gpu={res['cupti_total_gpu_ms']:.2f} ms "
                  f"BF16_add={res['cupti_bf16_add_ms']:.2f} ms ({res['cupti_bf16_add_calls']}) "
                  f"memset={res['cupti_memset_ms']:.2f} ms ({res['cupti_memset_calls']}) "
                  f"copy={res['cupti_direct_copy_ms']:.2f} ms VRAM={res['peak_alloc_gib']:.2f} GiB "
                  f"cos={res['logits_cos_vs_ref']:.6f}", flush=True)
            if apply_5b:
                base = next((r for r in records if _same_cell(r) and not r.get("priority_5b_patched")), None)
                if base is not None:
                    print(f"{tag} DELTA step {base['median_ms']:.2f}->{res['median_ms']:.2f} ms "
                          f"({res['median_ms'] - base['median_ms']:+.2f} ms) | "
                          f"gpu {base['cupti_total_gpu_ms']:.2f}->{res['cupti_total_gpu_ms']:.2f} ms "
                          f"({res['cupti_total_gpu_ms'] - base['cupti_total_gpu_ms']:+.2f} ms) | "
                          f"BF16_add {base['cupti_bf16_add_ms']:.2f}->{res['cupti_bf16_add_ms']:.2f} ms "
                          f"({base['cupti_bf16_add_calls']}->{res['cupti_bf16_add_calls']}) | "
                          f"memset {base['cupti_memset_ms']:.2f}->{res['cupti_memset_ms']:.2f} ms "
                          f"({base['cupti_memset_calls']}->{res['cupti_memset_calls']}) | "
                          f"VRAM {base['peak_alloc_gib']:.2f}->{res['peak_alloc_gib']:.2f} GiB", flush=True)

            payload = {
                "device": torch.cuda.get_device_name(0),
                "capability": list(torch.cuda.get_device_capability(0)),
                "preset": args.preset,
                "methodology": "one process per arm; reseed(1234) before warmup; CUDA-event median over iters",
                "sm103_ptxas_spill_audit_count": len(spill_audit),
                "sm103_ptxas_max_spill_bytes": max(
                    [v.get("spill_stores_bytes", 0) + v.get("spill_loads_bytes", 0) for v in spill_audit.values()] or [0]
                ),
                "sm103a_ptxas_spills": spill_audit,
                "arms": records,
            }

            tmp_fd, tmp_json_path = tempfile.mkstemp(prefix=".bench5b_", suffix=".json.tmp", dir=out_dir)
            try:
                with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_json_path, abs_out_json)
            except BaseException:
                try:
                    os.unlink(tmp_json_path)
                except OSError:
                    pass
                raise
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    main()
