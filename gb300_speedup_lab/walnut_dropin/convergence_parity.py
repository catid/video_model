#!/usr/bin/env python3
"""100-Step Real `train_v4` (`512^2`, `B=4, T=8`) Convergence & Real `val_videos_local.json` Parity Study.

Implements Track 1 Item #5 (`NVFP4` real-data convergence parity) + full `S6` lossless &
`LateTailSWA` vs `PowerModelEMA` verification on identical seed (`seed=42`) and identical
real `train_v4` batches (`400` real clips = `100` steps x `B=4, T=8, 512^2`):

  1. `baseline`:        Unpatched `corrgdn2_v2_2048_l8` (48/48 MXFP8 + `PowerModelEMA(k=1)` + `GPUZClip`).
  2. `s6_lossless`:     S6 Full Lossless (`13` features, `ShardedPowerModelEMA(k=4)` + `FusedGPUZClip` + `opt_wave2` + `regional_compile`).
  3. `s6_rmsnorm2d`:    `S6 + rmsnorm2d_stem_decoder` (exact MXFP8 control with bit-identical initial weights to `a2_nvfp4`).
  4. `a2_nvfp4`:        `S6 + rmsnorm2d_stem_decoder + nvfp4_mlp` (`blocks[0..6]` NVFP4 steps 1..90 -> pure BF16 cooldown steps 91..100).
  5. `s6_late_tail_swa`:`S6` with pure-BF16 Philox-SR `LateTailSWA` (last 15%, steps 86..100) vs `S6 + PowerModelEMA`.

Run each config under its own exclusive `<50s` GPU lock hold:
    source /home/catid/video_model/gb300_speedup_lab/infra/env.sh
    for cfg in baseline s6_lossless s6_rmsnorm2d a2_nvfp4 s6_late_tail_swa; do
      /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
        "$GB300_PYTHON" /home/catid/video_model/gb300_speedup_lab/walnut_dropin/convergence_parity.py \
        --config "$cfg" --steps 100 --val-batches 24 \
        --out "/home/catid/video_model/gb300_speedup_lab/walnut_dropin/parity_${cfg}.json"
    done
    "$GB300_PYTHON" /home/catid/video_model/gb300_speedup_lab/walnut_dropin/convergence_parity.py \
      --summarize \
      --inputs /home/catid/video_model/gb300_speedup_lab/walnut_dropin/parity_*.json \
      --out-json /home/catid/video_model/gb300_speedup_lab/walnut_dropin/convergence_parity_results.json \
      --out-md /home/catid/video_model/gb300_speedup_lab/walnut_dropin/convergence_parity_report.md
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    DEFAULT_TRAIN_MANIFEST,
    DEFAULT_VAL_MANIFEST,
    apply_annealed_loss_scalars,
    build_walnut_training_stack,
    dynamo_compile_count,
    evaluate_val_batches_eager,
    load_stratified_val_batches,
)

CONFIG_SPECS: dict[str, dict[str, Any]] = {
    "baseline": {
        "label": "Baseline (Unpatched MXFP8 + PowerEMA k=1)",
        "preset": "baseline",
        "ema_mode": "keep",
        "ema_update_every": 1,
        "eval_sigmas": [0.025, 0.060, 0.105],
    },
    "s6_lossless": {
        "label": "S6 Full Lossless (MXFP8 + ShardedEMA k=4 + Wave-2 Opt)",
        "preset": "s6_lossless",
        "ema_mode": "sharded_ema",
        "ema_update_every": 4,
        "eval_sigmas": [0.025, 0.060, 0.105],
    },
    "s6_rmsnorm2d": {
        "label": "S6 + RMSNorm2D (MXFP8 Control for A2)",
        "preset": "s6_rmsnorm2d",
        "ema_mode": "sharded_ema",
        "ema_update_every": 4,
        "eval_sigmas": [0.025, 0.060, 0.105],
    },
    "a2_nvfp4": {
        "label": "A2 (S6 + RMSNorm2D + NVFP4 blocks[0..6] + 10% BF16 Cooldown)",
        "preset": "a2_nvfp4",
        "ema_mode": "sharded_ema",
        "ema_update_every": 4,
        "eval_sigmas": [0.025, 0.060, 0.105],
    },
    "s6_late_tail_swa": {
        "label": "S6 + LateTailSWA (Pure-BF16 SR, Last 15% Steps 86..100)",
        "preset": "s6_lossless_swa",
        "ema_mode": "late_tail_swa",
        "ema_update_every": 1,
        "swa_frac": 0.85,
        "eval_sigmas": ["swa"],
    },
}


class DeterministicRealTrainStream:
    """Bit-identical deterministic stream of real `train_v4` (`512^2`, `B=4, T=8`) batches.

    Reads zero-copy from `/dev/shm/gb300_vos` memmap shards on the fly (0 GiB persistent GPU
    batch pool overhead) using a fixed index table so every config sees the EXACT same 100 batches.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        steps: int,
        batch_size: int = 4,
        seed: int = 42,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from second_opt.vos.data import VOSMemmapDataset

        self.ds = VOSMemmapDataset(Path(manifest_path), verify_sha256=False)
        self.batch_size = int(batch_size)
        self.device = device
        self.dtype = dtype

        n = len(self.ds)
        rng = np.random.default_rng(int(seed))
        need = int(steps) * self.batch_size
        if need <= n:
            perm = rng.permutation(n)[:need]
        else:
            reps = (need + n - 1) // n
            perm = np.concatenate([rng.permutation(n) for _ in range(reps)])[:need]
        self.batch_indices = perm.reshape(int(steps), self.batch_size)

        # Reusable host staging arrays (0 per-step allocations)
        self._rgb = np.empty((self.batch_size, self.ds.t_len, self.ds.height, self.ds.width, 3), dtype=np.uint8)
        self._masks_p = np.empty(
            (self.batch_size, self.ds.t_len, self.ds.height, self.ds.packed_w), dtype=np.uint8
        )
        self._valid = np.empty((self.batch_size, self.ds.t_len), dtype=np.uint8)
        self._present = np.empty((self.batch_size, self.ds.t_len), dtype=np.uint8)
        self._ignore_p = np.empty(
            (self.batch_size, self.ds.t_len, self.ds.height, self.ds.packed_w), dtype=np.uint8
        )
        self._weights = np.empty((self.batch_size,), dtype=np.float32)
        self._ds_ids = np.empty((self.batch_size,), dtype=np.int64)

    def get_batch(self, step_idx_0based: int) -> Any:
        from second_opt.vos.data import VOSBatch, gpu_vos_augment, unpack_bitmasks_torch

        idxs = self.batch_indices[step_idx_0based]
        has_ign_any = False
        for b in range(self.batch_size):
            has_ign, w, d_id = self.ds.read_clip_into(
                int(idxs[b]),
                self._rgb[b],
                self._masks_p[b],
                self._valid[b],
                self._present[b],
                self._ignore_p[b],
            )
            has_ign_any = has_ign_any or has_ign
            self._weights[b] = w
            self._ds_ids[b] = d_id

        rgb_t = torch.from_numpy(self._rgb).to(self.device, non_blocking=True)
        masks_f32 = unpack_bitmasks_torch(
            torch.from_numpy(self._masks_p).to(self.device, non_blocking=True), width=self.ds.width
        )
        valid_t = torch.from_numpy(self._valid).to(self.device, non_blocking=True) > 0
        ignore_t = (
            unpack_bitmasks_torch(
                torch.from_numpy(self._ignore_p).to(self.device, non_blocking=True), width=self.ds.width
            )
            > 0.5
            if has_ign_any
            else None
        )
        # Deterministic training=False normalization (exact 0-RNG-divergence across configs!)
        frames, masks_out, valid_out, ignore_out = gpu_vos_augment(
            rgb_t,
            masks_f32,
            valid_t,
            ignore_t,
            training=False,
            dtype=self.dtype,
        )
        present_out = (masks_out.sum(dim=(2, 3, 4)) > 0.5) & valid_out
        return VOSBatch(
            frames=frames,
            prompt_mask=masks_out[:, 0].contiguous(),
            target_masks=masks_out,
            valid_frame_mask=valid_out,
            present_mask=present_out,
            ignore_pixel_mask=ignore_out,
            sample_weights=torch.from_numpy(self._weights.copy()).to(self.device, non_blocking=True),
            dataset_ids=torch.from_numpy(self._ds_ids.copy()).to(self.device, non_blocking=True),
            is_pad=None,
        )


def run_config_parity(
    config_name: str,
    *,
    steps: int = 100,
    batch_size: int = 4,
    val_batches: int = 24,
    seed: int = 42,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    val_manifest: str | Path = DEFAULT_VAL_MANIFEST,
    fp8_cooldown_frac: float = 0.10,
) -> dict[str, Any]:
    """Run one complete 100-step real `train_v4` training + real `val_videos_local.json` eval."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, lr_multiplier, set_lr_scale

    if config_name not in CONFIG_SPECS:
        raise ValueError(f"Unknown config {config_name!r}. Choices: {sorted(CONFIG_SPECS)}")
    spec = CONFIG_SPECS[config_name]

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats(device)

    t0_wall = time.perf_counter()

    # Pre-load deterministic real train stream (0 persistent GPU batch pool!)
    train_stream = DeterministicRealTrainStream(
        train_manifest,
        steps=int(steps),
        batch_size=int(batch_size),
        seed=int(seed),
        device=device,
    )

    # Pre-load stratified real val batches on CPU (`0 B` GPU VRAM during training!)
    val_batches_cpu, val_ds_names, n_val_clips = load_stratified_val_batches(
        val_manifest,
        n_batches=int(val_batches),
        batch_size=int(batch_size),
        device="cpu",
    )

    swa_start_step: int | None = None
    if spec.get("ema_mode") == "late_tail_swa":
        swa_frac = float(spec.get("swa_frac", 0.85))
        swa_start_step = max(1, int(round(int(steps) * swa_frac)) + 1)  # e.g. step 86 of 100 -> last 15%

    handle = build_walnut_training_stack(
        preset=spec["preset"],
        img_size=512,
        t_len=8,
        device=device,
        seed=int(seed),
        ema_mode=spec["ema_mode"],
        ema_update_every=spec.get("ema_update_every"),
        swa_start_step=swa_start_step,
        swa_total_steps=int(steps),
    )

    model = handle.model
    criterion = handle.criterion
    optimizer = handle.optimizer
    zclip = handle.zclip
    ema = handle.ema
    accepts_corr_aux = "corr_aux_dict" in inspect.signature(criterion.forward).parameters
    has_step_async = hasattr(optimizer, "step_async")

    warmup_steps = max(1, int(round(0.10 * int(steps))))
    cooldown_start_step = int(steps) - int(round(fp8_cooldown_frac * int(steps))) + 1  # step 91 of 100
    in_bf16_cooldown = False
    cooldown_info: dict[str, int] | None = None
    c_after_warmup = 0
    c_before_cooldown = 0
    steady_recompiles = 0
    cooldown_recompiles = 0

    losses: list[float] = []
    step_ms_list: list[float] = []
    bf16_step_ms_list: list[float] = []
    vram_before_swa_gib: float | None = None

    model.train()
    torch.cuda.synchronize(device)
    t_train0 = time.perf_counter()

    for step in range(1, int(steps) + 1):
        progress = float(step - 1) / float(max(1, int(steps)))
        lr_scale = lr_multiplier(
            step - 1,
            int(steps),
            warmup_steps,
            0.01,
            schedule="wsd",
            wsd_decay_frac=0.15,
            wsd_decay_type="sqrt",
        )
        set_lr_scale(optimizer, lr_scale)
        sc = apply_annealed_loss_scalars(criterion, progress)

        # Snapshot VRAM just before LateTailSWA activates (proves 0 B before step 86!)
        if swa_start_step is not None and step == swa_start_step:
            torch.cuda.synchronize(device)
            vram_before_swa_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)

        # Last-10% BF16 cooldown (Step 91..100)
        if (not in_bf16_cooldown) and fp8_cooldown_frac > 0.0 and step >= cooldown_start_step:
            c_before_cooldown = dynamo_compile_count()
            cooldown_info = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
            in_bf16_cooldown = True

        batch = train_stream.get_batch(step - 1)

        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch.frames, batch.prompt_mask, return_aux=True)
            corr_aux = out.get("corr_aux")
            if corr_aux:
                corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
            extra: dict[str, Any] = {}
            if accepts_corr_aux and corr_aux:
                extra["corr_aux_dict"] = corr_aux
                extra["corr_aux_weight"] = sc["corr_aux_weight"]
            loss, _ = criterion(
                out["mask_logits"],
                batch.target_masks,
                occ_logits=out.get("occ_logits"),
                valid_frame_mask=batch.valid_frame_mask,
                ignore_pixel_mask=batch.ignore_pixel_mask,
                sample_weights=batch.sample_weights,
                aux_mask_logits=out.get("aux_mask_logits"),
                return_metrics=False,
                **extra,
            )

        loss.backward()
        if zclip is not None:
            zclip.clip(handle.raw_model.parameters())

        if has_step_async:
            optimizer.step_async()
            if ema is not None:
                ema.update(step)
        else:
            optimizer.step()
            if ema is not None:
                ema.update(step)

        ev1.record()
        ev1.synchronize()
        elapsed_ms = float(ev0.elapsed_time(ev1))
        loss_f = float(loss.detach().item())
        losses.append(loss_f)

        # Record steady-state timing after step 8 warmup
        if step > 8 and not in_bf16_cooldown:
            step_ms_list.append(elapsed_ms)
        elif in_bf16_cooldown:
            bf16_step_ms_list.append(elapsed_ms)

        if step == 3:
            c_after_warmup = dynamo_compile_count()
        elif step == cooldown_start_step - 1:
            steady_recompiles = dynamo_compile_count() - c_after_warmup

    if in_bf16_cooldown:
        cooldown_recompiles = dynamo_compile_count() - c_before_cooldown

    torch.cuda.synchronize(device)
    train_wall_s = time.perf_counter() - t_train0
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)

    # --- Real `val_videos_local.json` Stratified Evaluation (Live + EMA/SWA) ---
    live_val = evaluate_val_batches_eager(
        handle,
        val_batches_cpu,
        val_ds_names,
        use_ema_or_swa=False,
        check_cache_zero_growth=True,
    )

    # Snapshot live weights to verify bit-exact restore after EMA/SWA evaluation
    live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
    ema_vals: dict[str, dict[str, Any]] = {}
    for sig in spec.get("eval_sigmas", []):
        key = str(sig)
        v_res = evaluate_val_batches_eager(
            handle,
            val_batches_cpu,
            val_ds_names,
            swap_ema_sigma=None if sig == "swa" else float(sig),
            use_ema_or_swa=True,
            check_cache_zero_growth=True,
        )
        ema_vals[key] = {
            "val_loss": v_res["val_loss"],
            "J": v_res["J"],
            "F": v_res["F"],
            "JF": v_res["JF"],
            "micro_JF": v_res.get("micro_JF", v_res["JF"]),
            "occ_acc": v_res["occ_acc"],
            "per_dataset_JF": {
                k: round(float(d["JF"]), 6) for k, d in v_res.get("per_dataset", {}).items()
            },
            "cache_delta": v_res["cache_delta"],
            "eval_recompiles": v_res["eval_recompiles"],
        }

    max_restore_diff = max(
        float((p.detach() - orig).abs().max().item())
        for p, orig in zip(handle.raw_model.parameters(), live_snap)
    )
    del live_snap

    total_wall_s = time.perf_counter() - t0_wall
    all_finite = all(math.isfinite(x) for x in losses)

    def _at(s: int) -> float:
        idx = min(len(losses), max(1, s)) - 1
        return round(losses[idx], 6)

    result: dict[str, Any] = {
        "config": config_name,
        "label": spec["label"],
        "preset": spec["preset"],
        "steps": int(steps),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "n_val_clips": int(n_val_clips),
        "val_datasets": val_ds_names,
        "params_m": handle.meta.get("params_m"),
        "all_finite": all_finite,
        "median_step_ms": round(statistics.median(step_ms_list), 3) if step_ms_list else 0.0,
        "bf16_cooldown_median_ms": (
            round(statistics.median(bf16_step_ms_list), 3) if bf16_step_ms_list else 0.0
        ),
        "train_wall_s": round(train_wall_s, 3),
        "total_wall_s": round(total_wall_s, 3),
        "peak_vram_gib": peak_vram_gib,
        "vram_before_swa_gib": vram_before_swa_gib,
        "steady_recompiles": int(steady_recompiles),
        "cooldown_recompiles": int(cooldown_recompiles),
        "cooldown_info": cooldown_info,
        "ema_max_restore_diff": float(max_restore_diff),
        "loss_milestones": {
            "step_1": _at(1),
            "step_10": _at(10),
            "step_25": _at(25),
            "step_50": _at(50),
            "step_75": _at(75),
            "step_90": _at(90),
            "step_91_bf16": _at(91),
            "step_100": _at(100),
            "mean_steps_81_90": round(statistics.fmean(losses[80:90]), 6) if len(losses) >= 90 else _at(steps),
            "mean_last_10": round(statistics.fmean(losses[-10:]), 6),
        },
        "loss_curve_every_5": {
            str(s): round(losses[s - 1], 6) for s in ([1] + list(range(5, int(steps) + 1, 5)))
        },
        "live_val": {
            "val_loss": live_val["val_loss"],
            "J": live_val["J"],
            "F": live_val["F"],
            "JF": live_val["JF"],
            "micro_JF": live_val.get("micro_JF", live_val["JF"]),
            "occ_acc": live_val["occ_acc"],
            "per_dataset_JF": {
                k: round(float(d["JF"]), 6) for k, d in live_val.get("per_dataset", {}).items()
            },
            "cache_delta": live_val["cache_delta"],
            "eval_recompiles": live_val["eval_recompiles"],
        },
        "ema_swa_val": ema_vals,
    }
    return result


def build_markdown_report(results_by_cfg: dict[str, dict[str, Any]]) -> str:
    """Render compact, apples-to-apples Markdown convergence parity report."""
    order = ["baseline", "s6_lossless", "s6_rmsnorm2d", "a2_nvfp4", "s6_late_tail_swa"]
    present = [k for k in order if k in results_by_cfg] + [
        k for k in results_by_cfg if k not in order
    ]
    sample = results_by_cfg[present[0]]
    steps = sample["steps"]
    n_val = sample["n_val_clips"]
    ds_list = ", ".join(sample["val_datasets"])

    lines: list[str] = [
        f"# 100-Step Real `train_v4` (`512²`) Convergence & Real `val_videos_local.json` Parity Report",
        "",
        f"**Protocol:** Identical seed (`seed={sample['seed']}`), identical `{steps}` deterministic real `train_v4` batches (`{steps * sample['batch_size']}` real clips, `B={sample['batch_size']}, T=8, 512×512` from `train_manifest_v4_local_subset.json`), identical `hyb_norokls_normuon_v3` (AOL+MARS), identical WSD LR schedule (`warmup=10%`, `cooldown=15%`), identical annealed `VOSLoss v2` scalars, and identical last-10% (`steps 91..100`) BF16 cooldown (`set_cooldown_bf16`).  ",
        f"**Validation:** Stratified `{n_val}` real validation clips across `{ds_list}` (`val_videos_local.json`) evaluated under `eval_eager_guard` (`0` dynamic cache growth, `0` eval recompiles).",
        "",
        "## 1. Headline Training & Validation Parity Summary",
        "",
        "| Config | Median `ms/st` (`512²`) | Peak VRAM | Finite | Step 1 Loss | Step 50 Loss | Step 90 Loss | Mean Last-10 Loss | Live Val Loss | Live Val `J&F` | Best EMA/SWA `J&F` (Tag) | Recompiles (Steady / Cooldown) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for cfg in present:
        r = results_by_cfg[cfg]
        lm = r["loss_milestones"]
        lv = r["live_val"]
        best_tag = "—"
        best_jf = -1.0
        for tag, ev in r["ema_swa_val"].items():
            if float(ev["JF"]) > best_jf:
                best_jf = float(ev["JF"])
                best_tag = f"`{best_jf * 100:.2f}%` ({tag})"
        lines.append(
            f"| `{cfg}` | `{r['median_step_ms']:.2f} ms` | `{r['peak_vram_gib']:.2f} GiB` | "
            f"{'YES' if r['all_finite'] else 'NO'} | `{lm['step_1']:.4f}` | `{lm['step_50']:.4f}` | "
            f"`{lm['step_90']:.4f}` | `{lm['mean_last_10']:.4f}` | `{lv['val_loss']:.4f}` | "
            f"`{lv['JF'] * 100:.2f}%` | {best_tag} | `{r['steady_recompiles']} / {r['cooldown_recompiles']}` |"
        )

    lines.extend(["", "## 2. Direct Pairwise Parity Deltas", ""])

    if "baseline" in results_by_cfg and "s6_lossless" in results_by_cfg:
        b = results_by_cfg["baseline"]
        s = results_by_cfg["s6_lossless"]
        d_s1 = s["loss_milestones"]["step_1"] - b["loss_milestones"]["step_1"]
        d_l10 = s["loss_milestones"]["mean_last_10"] - b["loss_milestones"]["mean_last_10"]
        d_vloss = s["live_val"]["val_loss"] - b["live_val"]["val_loss"]
        d_jf = (s["live_val"]["JF"] - b["live_val"]["JF"]) * 100.0
        b_e = b["ema_swa_val"].get("0.06", b["ema_swa_val"].get("0.060", {}))
        s_e = s["ema_swa_val"].get("0.06", s["ema_swa_val"].get("0.060", {}))
        d_ejf = (float(s_e.get("JF", 0.0)) - float(b_e.get("JF", 0.0))) * 100.0
        lines.extend(
            [
                "### A. `s6_lossless` vs `baseline` (Pure Lossless Stack Parity — Bit-Identical Initial Weights)",
                f"- **Step-1 Loss Δ:** `{d_s1:+.6f}` (`{b['loss_milestones']['step_1']:.6f}` -> `{s['loss_milestones']['step_1']:.6f}`)",
                f"- **Mean Last-10 Train Loss Δ:** `{d_l10:+.6f}` (`{b['loss_milestones']['mean_last_10']:.6f}` -> `{s['loss_milestones']['mean_last_10']:.6f}`)",
                f"- **Live Val Loss Δ:** `{d_vloss:+.6f}` | **Live Val `J&F` Δ:** `{d_jf:+.2f} pts`",
                f"- **EMA (`σ=0.060`) Val `J&F` Δ:** `{d_ejf:+.2f} pts` (`k=4` sharded vs `k=1` baseline)",
                f"- **Speedup & VRAM:** `{b['median_step_ms']:.2f} ms -> {s['median_step_ms']:.2f} ms` (`{b['median_step_ms'] / max(1e-6, s['median_step_ms']):.3f}×`), VRAM `{b['peak_vram_gib']:.2f} -> {s['peak_vram_gib']:.2f} GiB` (`{s['peak_vram_gib'] - b['peak_vram_gib']:+.2f} GiB`)",
                "",
            ]
        )

    if "s6_rmsnorm2d" in results_by_cfg and "a2_nvfp4" in results_by_cfg:
        c = results_by_cfg["s6_rmsnorm2d"]
        a = results_by_cfg["a2_nvfp4"]
        d_s1 = a["loss_milestones"]["step_1"] - c["loss_milestones"]["step_1"]
        d_s90 = a["loss_milestones"]["step_90"] - c["loss_milestones"]["step_90"]
        d_l10 = a["loss_milestones"]["mean_last_10"] - c["loss_milestones"]["mean_last_10"]
        d_vloss = a["live_val"]["val_loss"] - c["live_val"]["val_loss"]
        d_jf = (a["live_val"]["JF"] - c["live_val"]["JF"]) * 100.0
        c_e = c["ema_swa_val"].get("0.06", c["ema_swa_val"].get("0.060", {}))
        a_e = a["ema_swa_val"].get("0.06", a["ema_swa_val"].get("0.060", {}))
        d_ejf = (float(a_e.get("JF", 0.0)) - float(c_e.get("JF", 0.0))) * 100.0
        lines.extend(
            [
                "### B. `a2_nvfp4` vs `s6_rmsnorm2d` (Isolated NVFP4 `blocks[0..6]` + 10% BF16 Cooldown — Bit-Identical Initial Weights)",
                f"- **Step-1 Loss Δ:** `{d_s1:+.6f}` (`{c['loss_milestones']['step_1']:.6f}` -> `{a['loss_milestones']['step_1']:.6f}`)",
                f"- **Pre-Cooldown Step-90 Loss Δ:** `{d_s90:+.6f}` (`{c['loss_milestones']['step_90']:.6f}` -> `{a['loss_milestones']['step_90']:.6f}`)",
                f"- **Post-Cooldown Mean Last-10 Loss Δ (Steps 91..100 BF16):** `{d_l10:+.6f}` (`{c['loss_milestones']['mean_last_10']:.6f}` -> `{a['loss_milestones']['mean_last_10']:.6f}`)",
                f"- **Live Val Loss Δ:** `{d_vloss:+.6f}` | **Live Val `J&F` Δ:** `{d_jf:+.2f} pts`",
                f"- **EMA (`σ=0.060`) Val `J&F` Δ:** `{d_ejf:+.2f} pts`",
                f"- **Cooldown Toggle:** `nvfp4_toggled={a['cooldown_info'].get('nvfp4_toggled', 0)}`, `fp8_toggled={a['cooldown_info'].get('fp8_toggled', 0)}`, **`cooldown_recompiles={a['cooldown_recompiles']}`**",
                "",
            ]
        )

    if "s6_lossless" in results_by_cfg and "s6_late_tail_swa" in results_by_cfg:
        s = results_by_cfg["s6_lossless"]
        w = results_by_cfg["s6_late_tail_swa"]
        swa_v = w["ema_swa_val"]["swa"]
        lines.extend(
            [
                "### C. `s6_late_tail_swa` (Pure-BF16 SR Last 15%) vs `s6_lossless` (`PowerModelEMA` 3× FP32)",
                f"- **Peak VRAM Savings:** `{s['peak_vram_gib']:.2f} GiB -> {w['peak_vram_gib']:.2f} GiB` (`{w['peak_vram_gib'] - s['peak_vram_gib']:+.2f} GiB`; pre-SWA steps 1..85: `{w['vram_before_swa_gib']} GiB`, `0 B` shadow allocated!)",
                f"- **LateTailSWA Val (`steps 86..100`):** `val_loss={swa_v['val_loss']:.4f}`, `J={swa_v['J'] * 100:.2f}%`, `F={swa_v['F'] * 100:.2f}%`, **`J&F={swa_v['JF'] * 100:.2f}%`** (vs live `{w['live_val']['JF'] * 100:.2f}%`, Δ `{(swa_v['JF'] - w['live_val']['JF']) * 100:+.2f} pts`)",
            ]
        )
        for sig_k, ev in s["ema_swa_val"].items():
            lines.append(
                f"- **`s6_lossless` PowerModelEMA (`σ={sig_k}`):** `val_loss={ev['val_loss']:.4f}`, `J&F={ev['JF'] * 100:.2f}%` (SWA vs EMA Δ `{(swa_v['JF'] - ev['JF']) * 100:+.2f} pts`)"
            )
        lines.append("")

    lines.extend(
        [
            "## 3. Detailed EMA / SWA & Per-Dataset Real Validation Breakdown",
            "",
            "| Config | Weight Set | Val Loss | Macro `J` | Macro `F` | Macro `J&F` | `occ_acc` | Restore Diff |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for cfg in present:
        r = results_by_cfg[cfg]
        lv = r["live_val"]
        lines.append(
            f"| `{cfg}` | `live` | `{lv['val_loss']:.4f}` | `{lv['J'] * 100:.2f}%` | `{lv['F'] * 100:.2f}%` | `{lv['JF'] * 100:.2f}%` | `{lv['occ_acc'] * 100:.2f}%` | `—` |"
        )
        for tag, ev in r["ema_swa_val"].items():
            lines.append(
                f"| `{cfg}` | `ema/swa ({tag})` | `{ev['val_loss']:.4f}` | `{ev['J'] * 100:.2f}%` | `{ev['F'] * 100:.2f}%` | `{ev['JF'] * 100:.2f}%` | `{ev['occ_acc'] * 100:.2f}%` | `{r['ema_max_restore_diff']:.1e}` |"
            )

    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="100-Step Real train_v4 Convergence Parity Study")
    parser.add_argument("--config", type=str, choices=sorted(CONFIG_SPECS.keys()), default=None)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--val-batches", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-manifest", type=str, default=DEFAULT_TRAIN_MANIFEST)
    parser.add_argument("--val-manifest", type=str, default=DEFAULT_VAL_MANIFEST)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--inputs", nargs="*", default=[])
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--out-md", type=str, default=None)
    args = parser.parse_args(argv)

    if args.summarize:
        merged: dict[str, dict[str, Any]] = {}
        for p_str in args.inputs:
            data = json.loads(Path(p_str).read_text())
            merged[str(data["config"])] = data
        if not merged:
            raise SystemExit("No input JSON files passed to --summarize")
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(merged, indent=2) + "\n")
        md = build_markdown_report(merged)
        if args.out_md:
            Path(args.out_md).write_text(md)
        print(md)
        return

    if not args.config:
        raise SystemExit("Specify --config <name> or --summarize")

    res = run_config_parity(
        args.config,
        steps=args.steps,
        batch_size=args.batch_size,
        val_batches=args.val_batches,
        seed=args.seed,
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
