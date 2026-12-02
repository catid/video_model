#!/usr/bin/env python3
"""GB300 (1,300 W TDP / 256 GiB) Power & Throughput Sweep for 128M SlimB+IC2 Baseline vs ALF.

Implements `AGENTS.md` Rule 2 (optimize & pilot-benchmark throughput + power before any long training run).
Measures synchronized 10 Hz `nvidia-smi` GPU power (`mean / p50 / p95 / max W`, `% TDP`, `SwPowerCap %`,
`uGPU %`, SM clocks) alongside zero-host-sync CUDA-event step latency (`ms/step`, `clips/s`, `peak VRAM GiB`).
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from second_opt.distributed import build_sharding_plan
from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
from second_opt.vos.models import partition_vos_model
from second_opt.vos.nvfp4_mlp import enable_nvfp4_mlp
from second_opt.vos.nvfp4_qkv import enable_nvfp4_qkv
from second_opt.vos.sm103_speedups import apply_sm103_loss_corr_pack
from second_opt.vos.train_vos import VOSLoss, create_vos_optimizer, set_lr_scale

from gb300_speedup_lab.alf_128m.alf_module import (
    ALFConfig,
    build_slimb_ic2_128m,
    compute_alf_losses,
)
from gb300_speedup_lab.alf_128m.alf_triton_sm103 import audit_alf_triton_kernels
from gb300_speedup_lab.alf_128m.power_profiler import GB300PowerMonitor
from gb300_speedup_lab.compile_stem.fused_resid_add_and_memset_sm103 import (
    FusedResidMemsetConfig,
    patch_fused_resid_add_and_memset_sm103,
)
from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import VOSLossGen9V2
from gb300_speedup_lab.loss_corr.gdn2_gluon_wy_sm103 import patch_gdn2_gluon_wy
from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer


def apply_full_sm103_stack(
    model: nn.Module,
    *,
    use_fp8_nvfp4: bool = True,
    precision: str | None = None,
    use_sm103_pack: bool = True,
    use_compile_conv_heads: bool = True,
    nvfp4_min_m: int = 8192,
) -> dict[str, Any]:
    """Apply the audited Blackwell `sm_103` stack cleanly onto 128M SlimB+IC2 (with or without ALF).

    `precision` overrides `use_fp8_nvfp4` when set:
      - `"nvfp4"`: MXFP8 trunk + NVFP4 MLP/QKV + cuDNN FP8 SDPA
      - `"mxfp8"`: MXFP8 trunk + cuDNN FP8 SDPA (no NVFP4)
      - `"bf16"`:  Pure BF16 GEMMs + BF16 FlashAttention (no FP8/FP4 quantization)
    """
    eff_prec = precision if precision is not None else ("nvfp4" if use_fp8_nvfp4 else "bf16")
    info: dict[str, Any] = {"precision": eff_prec}
    if hasattr(model, "enable_channels_last_conv"):
        model.enable_channels_last_conv()
        info["channels_last"] = True
    if eff_prec in ("nvfp4", "mxfp8"):
        convert_vos_trunk_to_fp8(model, FP8Config(recipe="mxfp8"))
        info["mxfp8_trunk"] = True
        if eff_prec == "nvfp4":
            enable_nvfp4_mlp(model, min_m=int(nvfp4_min_m), skip_last_n_blocks=1)
            enable_nvfp4_qkv(model, min_m=int(nvfp4_min_m), skip_first_n_blocks=1, skip_last_n_blocks=1)
            info["fp8_nvfp4"] = True
    if use_sm103_pack:
        info["sm103_loss_corr_pack"] = apply_sm103_loss_corr_pack(model)
        r_wy = patch_gdn2_gluon_wy(model, override_foreign=False)
        info["gdn2_gluon_wy"] = int(r_wy.patched_modules)
        r_5b = patch_fused_resid_add_and_memset_sm103(
            model, FusedResidMemsetConfig(enable_rmsnorm_zero_memset=True)
        )
        info["fused_resid_memset"] = int(r_5b.patched_rmsnorms)
    if use_compile_conv_heads:
        # Compile conv stem/decoder/corr heads cleanly without wrapping ALF's top-level forward
        apply_regional_compile(
            model,
            mode="default",
            fullgraph=False,
            compile_gdn2_prologue=True,
        )
        info["compile_conv_heads"] = True
    return info


def build_walnut_vos_criterion(device: torch.device | str) -> nn.Module:
    """Exact Walnut locked R6* `VOSLoss(v2)` + `VOSLossGen9V2` (`L_dist v2`, `L_proto`, `corr_aux`, `joint_empty`)."""
    dev = torch.device(device)
    base = VOSLoss(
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
    base.set_ohem_top_frac(0.35)
    return VOSLossGen9V2(
        base,
        device=dev,
        use_dist_v2=True,
        distractor_loss_weight=0.15,
        proto_loss_weight=0.05,
    ).to(dev)


def build_walnut_128m_optimizer(
    model: nn.Module,
    *,
    lr: float = 0.025,
    aux_lr: float = 0.0011,
    weight_decay: float = 0.0046,
    mlp_lr: float = 0.00095,
    mlp_wd: float = 0.017,
    aux_conv_lr: float = 0.001,
    aux_conv_wd: float = 0.02,
    embed_weight_decay: float = 0.027,
    seed: int = 42,
    opt_name: str = "hyb_norokls_normuon_v3",
) -> Any:
    """Create Walnut's exact Gen 17/18 `hyb_norokls_normuon_v3` optimizer with `#831` ALF AdamW routing."""
    part = partition_vos_model(model)
    # Hard safety invariant: ZERO ALF parameters may enter NorMuon/OKLS matrix_params!
    alf_leaks = [s.name for s in part.matrix_params if "alf." in s.name]
    if alf_leaks:
        raise AssertionError(f"ALF params leaked into matrix_params: {alf_leaks}")
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    opt_kwargs: dict[str, Any] = {
        "mlp_lr": float(mlp_lr),
        "mlp_wd": float(mlp_wd),
        "mlp_ns_precond": "aol",
        "mlp_syrk_ns_mode": "auto",
        "aux_conv_lr": float(aux_conv_lr),
        "aux_conv_wd": float(aux_conv_wd),
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": 1.5,
        "nesterov_alpha": 0.5,
        "sketch_seed": int(seed),
        "use_tma_syrk": True,
        "exact_cov_every": 1,
        "staggered_refresh": True,
        "refresh_freq": 20,
        "stag_max_chunks": 8,
        "schur_min_block": 256,
        "split_pole_streams": True,
        "max_refresh_streams": 2,
        "bg_staggered_refresh": True,
    }
    return create_vos_optimizer(
        name=opt_name,
        partition=part,
        sharding=sharding,
        lr=float(lr),
        aux_lr=float(aux_lr),
        weight_decay=float(weight_decay),
        embed_weight_decay=float(embed_weight_decay),
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )


def benchmark_point(
    tag: str,
    *,
    img_size: int,
    t_len: int,
    mbs: int,
    alf_mode: str,
    use_triton: bool,
    pass1_detach: bool,
    use_fp8_nvfp4: bool = True,
    precision: str | None = None,
    pass1_loss_weight: float = 0.5,
    pass2_loss_weight: float = 0.5,
    use_sm103_pack: bool = True,
    use_compile_conv_heads: bool = True,
    warmup: int = 8,
    steps: int = 24,
    min_measure_s: float = 6.0,
) -> dict[str, Any]:
    dev = torch.device("cuda")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.reset_peak_memory_stats(dev)

    eff_prec = precision if precision is not None else ("nvfp4" if use_fp8_nvfp4 else "bf16")
    alf_cfg = (
        ALFConfig(
            mode=alf_mode,  # type: ignore[arg-type]
            proj_rank=64,
            use_triton=use_triton,
            pass1_detach=pass1_detach,
            pass1_loss_weight=float(pass1_loss_weight),
            pass2_loss_weight=float(pass2_loss_weight),
            train_passes=2,
            eval_passes=2,
        )
        if alf_mode != "none"
        else None
    )

    model = build_slimb_ic2_128m(
        d_model=1024,
        d_ff=5120,
        kernel_groups=128,
        img_size=img_size,
        t_len=t_len,
        alf_cfg=alf_cfg,
        device=dev,
        extra_model_kwargs={"use_fp8_sdpa": (eff_prec in ("nvfp4", "mxfp8"))},
    )
    stack_info = apply_full_sm103_stack(
        model,
        precision=eff_prec,
        use_sm103_pack=use_sm103_pack,
        use_compile_conv_heads=use_compile_conv_heads,
    )
    opt = build_walnut_128m_optimizer(
        model,
        lr=0.025,
        aux_lr=0.0011,
        weight_decay=0.0046,
        mlp_lr=0.00095,
        mlp_wd=0.017,
    )
    zclip = FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
    attach_clip_scale_to_optimizer(opt, zclip)
    criterion = build_walnut_vos_criterion(dev)

    # Pre-allocate synthetic GPU batch (mimics async prefetcher with zero host I/O wait)
    frames = torch.randn(mbs, t_len, 3, img_size, img_size, device=dev, dtype=torch.bfloat16)
    prompt = torch.zeros(mbs, 1, img_size, img_size, device=dev, dtype=torch.float32)
    prompt[:, :, img_size // 4 : (3 * img_size) // 4, img_size // 4 : (3 * img_size) // 4] = 1.0
    target = prompt.unsqueeze(1).expand(mbs, t_len, 1, img_size, img_size).contiguous()
    valid_fm = torch.ones(mbs, t_len, device=dev, dtype=torch.bool)
    sample_w = torch.ones(mbs, device=dev, dtype=torch.float32)

    model.train()

    def _one_step() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(frames, prompt, return_aux=True)
            loss, _ = compute_alf_losses(
                criterion,
                out,
                target,
                valid_frame_mask=valid_fm,
                sample_weights=sample_w,
                pass1_weight=float(pass1_loss_weight),
                pass2_weight=float(pass2_loss_weight),
                return_metrics=False,
            )
        loss.backward()
        _ = zclip.clip(model.parameters())
        opt.step()
        return loss

    # Warmup (JIT + autotune + compile)
    for _ in range(warmup):
        last_loss = _one_step()
    torch.cuda.synchronize(dev)
    assert torch.isfinite(last_loss), f"Non-finite warmup loss in {tag}: {last_loss.item()}"
    torch.cuda.reset_peak_memory_stats(dev)

    # Timed window with 10 Hz power sampling & zero in-loop CPU sync!
    mon = GB300PowerMonitor(interval_s=0.1).start()
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    step_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    t_wall0 = time.perf_counter()
    start_ev.record()
    n_run = 0
    while n_run < steps or (time.perf_counter() - t_wall0) < min_measure_s:
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        last_loss = _one_step()
        e1.record()
        step_events.append((e0, e1))
        n_run += 1
        if n_run >= max(steps * 4, 160):
            break
    end_ev.record()
    torch.cuda.synchronize(dev)
    pwr = mon.stop()

    total_gpu_ms = float(start_ev.elapsed_time(end_ev))
    per_step_ms = [float(e0.elapsed_time(e1)) for e0, e1 in step_events]
    med_ms = statistics.median(per_step_ms)
    mean_ms = total_gpu_ms / max(n_run, 1)
    clips_per_s = (mbs * 1000.0) / mean_ms
    peak_vram_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)
    fwd_flops = model.estimate_fwd_flops(t_len, img_size, img_size) * mbs
    # Approx 3x fwd for 1-pass (fwd+bwd), ~5.5x for 2-pass BPTT, ~4.0x for 2-pass detached
    pass_mult = 3.0 if alf_mode == "none" else (4.0 if pass1_detach else 5.5)
    est_tflops = (fwd_flops * pass_mult) / (mean_ms * 1e-3) / 1e12

    n_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    row = {
        "tag": tag,
        "params_m": round(n_params_m, 2),
        "img_size": img_size,
        "t_len": t_len,
        "mbs": mbs,
        "alf_mode": alf_mode,
        "use_triton": use_triton,
        "pass1_detach": pass1_detach,
        "n_steps": n_run,
        "mean_step_ms": round(mean_ms, 2),
        "median_step_ms": round(med_ms, 2),
        "clips_per_s": round(clips_per_s, 1),
        "est_tflops": round(est_tflops, 1),
        "peak_vram_gib": round(peak_vram_gib, 2),
        "last_loss": round(float(last_loss.item()), 4),
        "power": pwr,
        "stack": stack_info,
    }
    print(
        f"  [{tag:30s}] mbs={mbs:2d} {img_size}x{img_size} T={t_len} | "
        f"{mean_ms:6.2f} ms/st | {clips_per_s:6.1f} cl/s | {est_tflops:6.1f} TF | "
        f"PWR mean={pwr.get('mean_power_w', 0):6.1f}W p95={pwr.get('p95_power_w', 0):6.1f}W "
        f"({pwr.get('pct_tdp_mean', 0):4.1f}% TDP, cap={pwr.get('sw_power_cap_pct', 0):4.1f}%) | "
        f"uGPU={pwr.get('mean_gpu_util_pct', 0):4.1f}% | VRAM={peak_vram_gib:5.2f} GiB",
        flush=True,
    )

    del model, opt, zclip, criterion, frames, prompt, target
    gc.collect()
    torch.cuda.empty_cache()
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=str, default="/home/catid/gb300_runs/alf_128m/power_sweep_sm103.json")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--filter", type=str, default="", help="Comma-separated substring filter on point tags")
    args = ap.parse_args()

    points = [
        # 1. Baseline unoptimized BF16 eager mbs=4 (starting point)
        dict(tag="B0_eager_bf16_mbs4", img_size=512, t_len=8, mbs=4, alf_mode="none", use_triton=True, pass1_detach=False, precision="bf16", use_sm103_pack=False, use_compile_conv_heads=False),
        # 2. Precision sweep at 128M (D=1024) mbs=16 (BF16 vs MXFP8 vs NVFP4)
        dict(tag="B1_bf16_mbs16",  img_size=512, t_len=8, mbs=16, alf_mode="none", use_triton=True, pass1_detach=False, precision="bf16",  use_sm103_pack=True, use_compile_conv_heads=True),
        dict(tag="B1_mxfp8_mbs16", img_size=512, t_len=8, mbs=16, alf_mode="none", use_triton=True, pass1_detach=False, precision="mxfp8", use_sm103_pack=True, use_compile_conv_heads=True),
        dict(tag="B1_nvfp4_mbs16", img_size=512, t_len=8, mbs=16, alf_mode="none", use_triton=True, pass1_detach=False, precision="nvfp4", use_sm103_pack=True, use_compile_conv_heads=True),
        dict(tag="B1_nvfp4_mbs24", img_size=512, t_len=8, mbs=24, alf_mode="none", use_triton=True, pass1_detach=False, precision="nvfp4", use_sm103_pack=True, use_compile_conv_heads=True),
        dict(tag="B1_nvfp4_mbs32", img_size=512, t_len=8, mbs=32, alf_mode="none", use_triton=True, pass1_detach=False, precision="nvfp4", use_sm103_pack=True, use_compile_conv_heads=True),
        # 3. ALF optimization comparison at mbs=16 & mbs=24 (512^2 T=8)
        dict(tag="ALF_full_tri_mbs16",     img_size=512, t_len=8, mbs=16, alf_mode="alf_full", use_triton=True, pass1_detach=False, precision="nvfp4", use_sm103_pack=True, use_compile_conv_heads=True),
        dict(tag="ALF_win4_tri_mbs16",     img_size=512, t_len=8, mbs=16, alf_mode="alf_win4", use_triton=True, pass1_detach=False, precision="nvfp4", use_sm103_pack=True, use_compile_conv_heads=True),
        dict(tag="ALF_p1nograd_tri_mbs16", img_size=512, t_len=8, mbs=16, alf_mode="alf_full", use_triton=True, pass1_detach=True,  pass1_loss_weight=0.0, pass2_loss_weight=1.0, precision="nvfp4", use_sm103_pack=True, use_compile_conv_heads=True),
        dict(tag="ALF_w4_nograd_mbs16",    img_size=512, t_len=8, mbs=16, alf_mode="alf_win4", use_triton=True, pass1_detach=True,  pass1_loss_weight=0.0, pass2_loss_weight=1.0, precision="nvfp4", use_sm103_pack=True, use_compile_conv_heads=True),
        dict(tag="ALF_full_tri_mbs24",     img_size=512, t_len=8, mbs=24, alf_mode="alf_full", use_triton=True, pass1_detach=False, precision="nvfp4", use_sm103_pack=True, use_compile_conv_heads=True),
        dict(tag="ALF_win4_tri_mbs24",     img_size=512, t_len=8, mbs=24, alf_mode="alf_win4", use_triton=True, pass1_detach=False, precision="nvfp4", use_sm103_pack=True, use_compile_conv_heads=True),
        dict(tag="ALF_p1nograd_tri_mbs24", img_size=512, t_len=8, mbs=24, alf_mode="alf_full", use_triton=True, pass1_detach=True,  pass1_loss_weight=0.0, pass2_loss_weight=1.0, precision="nvfp4", use_sm103_pack=True, use_compile_conv_heads=True),
        # 4. ProgRes high-mbs points (256^2 & 384^2)
        dict(tag="B1_256_mbs48",          img_size=256, t_len=8, mbs=48, alf_mode="none",     use_triton=True, pass1_detach=False, precision="nvfp4", use_sm103_pack=True, use_compile_conv_heads=True),
        dict(tag="B1_384_mbs24",          img_size=384, t_len=8, mbs=24, alf_mode="none",     use_triton=True, pass1_detach=False, precision="nvfp4", use_sm103_pack=True, use_compile_conv_heads=True),
    ]
    if args.filter:
        toks = [t.strip() for t in args.filter.split(",") if t.strip()]
        points = [p for p in points if any(t in p["tag"] for t in toks)]
    elif args.quick:
        points = points[1:4] + points[6:11] + points[13:]

    results: list[dict[str, Any]] = []
    print(f"\n=== Running {len(points)} GB300 Power & Throughput Points ===", flush=True)
    for pt in points:
        try:
            row = benchmark_point(**pt)
            results.append(row)
        except Exception as exc:
            print(f"  [ERR] {pt['tag']}: {exc}", flush=True)
            results.append({"tag": pt["tag"], "error": str(exc)})
            gc.collect()
            torch.cuda.empty_cache()

    hw = audit_alf_triton_kernels()
    payload = {"results": results, "alf_triton_hw_audit": hw}
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved power sweep to {out_p} | Triton HW gate PASS={hw['passed_hw_gate']} (spills={hw['max_spills']}, smem={hw['max_smem_kib']} KiB)", flush=True)


if __name__ == "__main__":
    main()
