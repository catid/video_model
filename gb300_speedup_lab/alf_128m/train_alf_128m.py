#!/usr/bin/env python3
"""Production 128M Walnut-Aligned SlimB+IC2 + Attention Latent Feedback (`ALF`, arXiv:2611.31154) Trainer.

Supports:
  1. Single-pass `128M` SlimB+IC2 baseline (`--alf-mode none`) and all ALF variants
     (`alf_full`, `alf_win4`, `alf_win4_attn`, `alf_sublayer_only`, `alf_inject_only`).
  2. Exact shared-checkpoint late-branching (`--save-ckpt` / `--init-from-ckpt`, mirroring §4.1 of
     `arXiv:2611.31154` with partial restore for zero-init ALF parameters) AND from-scratch ALF
     (`--alf-start-frac 0.0`) or in-run activation (`--alf-start-frac 0.5 / 0.75`).
  3. Full Blackwell `sm_103` optimization stack (`channels_last`, `MXFP8 Linear`, `NVFP4 MLP/QKV`,
     `cuDNN FP8 SDPA`, `sm103_loss_corr_pack`, `gdn2_gluon_wy`, `fused_resid_add_and_memset`,
     `compile_conv_heads`, `VOSLossGen9V2`, `FusedGPUZClip`, fused `sm_103` ALF Triton kernels).
  4. Progressive resolution + dynamic `mbs` staging (`--prog-res-stages`, `--prog-res-mbs`) to keep
     GB300 power saturated near TDP (`1,300 W`) across `256^2 -> 384^2 -> 512^2`.
  5. Strict zero-leakage `quarantine_vos_train_dataset` (dual blocklist: `cross_dataset_leak_blocklist.json`
     + `/models/video_scaleup/manifests/eval_blocklist.json`).
  6. Full `Dual-Val` (`598` Pri DAVIS/LVOS/SA-V + `1,285` Cust 26-domain) across Live + `HexaPowerEMASWA`,
     `T=16` Long-Horizon `reappear_J`, ALF Multi-Pass Eval (`eval_passes=1,2,3`), 10 Hz GB300 power
     telemetry, and visual overlay PNG spot-checks (`AGENTS.md` Rule 1).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn

from second_opt.vos.data import DistributedVOSLoader, VOSMemmapDataset
from second_opt.vos.train_vos import VOSLoss, set_lr_scale

from gb300_frontier_archs.gen8a_frontier.gen8b_r14_horizon_runner import GEN8B_BASE_AUG
from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import R14VOSBatchPrefetcher
from gb300_frontier_archs.moe_video.corrgdn2_128m_moe_runner import quarantine_vos_train_dataset
from gb300_frontier_archs.synthetic_t16.evaluator import evaluate_long_horizon_t16
from gb300_frontier_archs.transfer_ablations.dual_val import (
    DEFAULT_CUSTOM_VAL_MANIFEST,
    DEFAULT_PRIMARY_VAL_MANIFEST,
    CachedVOSValSplit,
    evaluate_full_dual_val,
)
from gb300_frontier_archs.transfer_ablations.recipes import DEFAULT_TRAIN_MANIFEST
from gb300_frontier_archs.transfer_ablations.schedules import SCHEDULE_PRESETS, compute_lr_scale

from gb300_speedup_lab.alf_128m.alf_module import (
    ALFConfig,
    AttentionLatentFeedback,
    build_slimb_ic2_128m,
    compute_alf_losses,
)
from gb300_speedup_lab.alf_128m.alf_triton_sm103 import audit_alf_triton_kernels
from gb300_speedup_lab.alf_128m.bench_alf_power_sm103 import (
    apply_full_sm103_stack,
    build_walnut_128m_optimizer,
    build_walnut_vos_criterion,
)
from gb300_speedup_lab.alf_128m.power_profiler import GB300PowerMonitor
from gb300_speedup_lab.compile_stem.regional_compile import eval_eager_guard
from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import VOSLossGen9V2
from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import build_gen9_hexa_ema_swa


class HexaAveragerAdapter:
    """`DualAveragerTracker`-compatible wrapper around `HexaPowerEMASWA` (`ema + swa + blend`)."""

    def __init__(
        self,
        hexa: Any,
        *,
        blend_pair: tuple[str, str, float] = ("ema_0.030", "swa_95", 0.5),
    ) -> None:
        self.hexa = hexa
        self.blend_a, self.blend_b, self.blend_alpha = str(blend_pair[0]), str(blend_pair[1]), float(blend_pair[2])
        self.blend_tag = f"blend_{self.blend_a}_{self.blend_b}"

    def active_tags(self) -> list[str]:
        keys = list(self.hexa.available_keys())
        if self.blend_a in keys and self.blend_b in keys:
            keys.append(self.blend_tag)
        return keys

    @contextlib.contextmanager
    def swap_in_tag(self, tag: str) -> Iterator[bool]:
        t = str(tag)
        keys = set(self.hexa.available_keys())
        if t == self.blend_tag:
            if self.blend_a not in keys or self.blend_b not in keys:
                yield False
                return
            with self.hexa.blend_eval_context(self.blend_a, self.blend_b, alpha=self.blend_alpha):
                yield True
            return
        if t not in keys:
            yield False
            return
        with self.hexa.eval_context(t):
            yield True


def _set_opt_lr_scale(opt: Any, scale: float) -> None:
    s = float(scale)
    for g in opt.param_groups:
        if "base_lr" not in g:
            g["base_lr"] = float(g["lr"])
        g["lr"] = float(g["base_lr"]) * s


def _parse_prog_res(stages_str: str, mbs_str: str, default_img_size: int, default_mbs: int) -> list[tuple[int, int, float, int]]:
    """Parse `256:8:0.15,384:8:0.25,512:8:0.60` + `32,24,16` into `(img_size, t_len, cum_frac, mbs)` list."""
    if not stages_str.strip():
        return [(int(default_img_size), 8, 1.0, int(default_mbs))]
    raw_stages = [s.strip() for s in stages_str.split(",") if s.strip()]
    raw_mbs = [int(x.strip()) for x in mbs_str.split(",") if x.strip()] if mbs_str.strip() else [default_mbs] * len(raw_stages)
    if len(raw_mbs) == 1 and len(raw_stages) > 1:
        raw_mbs = raw_mbs * len(raw_stages)
    assert len(raw_mbs) == len(raw_stages), f"Mismatch between stages ({len(raw_stages)}) and mbs ({len(raw_mbs)})"
    out: list[tuple[int, int, float, int]] = []
    cum = 0.0
    for st, mb in zip(raw_stages, raw_mbs):
        parts = st.split(":")
        hw = int(parts[0])
        t_len = int(parts[1])
        frac = float(parts[2])
        cum += frac
        out.append((hw, t_len, cum, int(mb)))
    # Normalize final stage to 1.0
    if out:
        hw, tl, _, mb = out[-1]
        out[-1] = (hw, tl, 1.0, mb)
    return out


def _save_visual_overlay_check(
    model: nn.Module,
    val_split: CachedVOSValSplit,
    device: torch.device,
    out_dir: Path,
    tag: str,
    n_clips: int = 3,
) -> list[str]:
    """Render visual RGB + GT-contour + Pred-mask contact sheets on real decoded val clips (`AGENTS.md` Rule 1)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    model.eval()

    with torch.inference_mode():
        batch_gpu = next(val_split.iter_gpu_batches(device=device, dtype=torch.bfloat16))
        rgb_np = val_split._batches_host[0].rgb[:n_clips]  # [B, T, H, W, 3] uint8
        frames = batch_gpu.frames[:n_clips]
        prompt = batch_gpu.prompt_mask[:n_clips]
        masks_gt = batch_gpu.target_masks[:n_clips]
        with eval_eager_guard(model), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(frames, prompt.float(), return_aux=False)
        probs = torch.sigmoid(out["mask_logits"].float()).cpu().numpy()  # [B, T, 1, H, W]
        gt_np = masks_gt.float().cpu().numpy()  # [B, T, 1, H, W] or [B, T, H, W]
        if gt_np.ndim == 4:
            gt_np = gt_np[:, :, None, :, :]

        B, T = probs.shape[0], probs.shape[1]
        for ci in range(B):
            fig, axes = plt.subplots(1, T, figsize=(2.2 * T, 2.4), dpi=110)
            if T == 1:
                axes = [axes]
            for ti in range(T):
                raw_img = rgb_np[ci, ti]
                if raw_img.ndim == 3 and raw_img.shape[0] == 3 and raw_img.shape[-1] != 3:
                    raw_img = np.transpose(raw_img, (1, 2, 0))
                img = raw_img.astype(np.float32) / 255.0
                gt = gt_np[ci, ti, 0] > 0.5
                pr = probs[ci, ti, 0] > 0.5
                ov = img.copy()
                # Red = pred, Green = GT, Yellow = overlap
                ov[pr, 0] = np.clip(ov[pr, 0] * 0.55 + 0.45, 0.0, 1.0)
                ov[gt, 1] = np.clip(ov[gt, 1] * 0.55 + 0.45, 0.0, 1.0)
                inter = float((gt & pr).sum())
                union = float((gt | pr).sum())
                iou = 1.0 if union == 0 else (inter / union)
                axes[ti].imshow(ov)
                axes[ti].set_title(f"t={ti} J={iou:.2f}", fontsize=8)
                axes[ti].axis("off")
            plt.tight_layout(pad=0.3)
            p_out = out_dir / f"{tag}_clip{ci}.png"
            fig.savefig(p_out)
            plt.close(fig)
            saved.append(str(p_out))
    return saved


def _evaluate_alf_multipass(
    model: nn.Module,
    criterion: Any,
    pri_val: CachedVOSValSplit,
    device: torch.device,
    pass_counts: tuple[int, ...] = (1, 2, 3),
) -> dict[str, Any]:
    """Reproduce `arXiv:2611.31154` §6.3: compare eval Pass 1 (plain) vs Pass 2 vs Pass 3 on Primary Val."""
    alf: AttentionLatentFeedback | None = getattr(model, "alf", None)
    if alf is None or not alf.active:
        return {}
    orig_eval_passes = int(alf.cfg.eval_passes)
    out: dict[str, Any] = {}
    try:
        for k in pass_counts:
            alf.cfg.eval_passes = int(k)
            ev = evaluate_full_dual_val(
                model,
                criterion=criterion,
                primary_split=pri_val,
                custom_split=None,
                averagers=None,
                device=device,
            )
            hl = ev.get("headline") or {}
            ws = ev.get("weight_sets") or ev.get("models") or {}
            live_pri = ws.get("live", {}).get("primary", {})
            out[f"pass_{k}"] = {
                "pri_raw_jf": hl.get("best_pri_raw_JF", hl.get("best_pri_raw_jf")),
                "pri_hmm_jf": hl.get("best_pri_hmm_JF", hl.get("best_pri_hmm_jf")),
                "pri_val_loss": live_pri.get("val_loss"),
                "pri_reappear_j": live_pri.get("reappear_J") or live_pri.get("hmm_reappear_J"),
            }
    finally:
        alf.cfg.eval_passes = orig_eval_passes
    return out


def run_train(args: argparse.Namespace) -> dict[str, Any]:
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # 1. Fail-closed zero-leakage dataset quarantine (`AGENTS.md` Rule 4)
    train_ds = VOSMemmapDataset(DEFAULT_TRAIN_MANIFEST, load_siblings=True)
    quarantine_info = quarantine_vos_train_dataset(train_ds, manifest_path=DEFAULT_TRAIN_MANIFEST)
    print(
        f"[data] quarantined={quarantine_info['quarantined_clips']} -> "
        f"{quarantine_info['remaining_clips']} strictly zero-leak clips",
        flush=True,
    )

    stages = _parse_prog_res(args.prog_res_stages, args.prog_res_mbs, args.img_size, args.mbs)
    init_hw = stages[0][0]

    alf_cfg = (
        ALFConfig(
            mode=args.alf_mode,  # type: ignore[arg-type]
            proj_rank=int(args.alf_proj_rank),
            init_share=float(args.alf_init_share),
            embed_inject_kappa=float(args.alf_kappa),
            train_passes=int(args.alf_train_passes),
            eval_passes=int(args.alf_eval_passes),
            pass1_detach=bool(args.alf_pass1_detach),
            pass1_loss_weight=float(args.alf_pass1_weight),
            pass2_loss_weight=float(args.alf_pass2_weight),
            win_size=int(args.alf_win_size),
            use_triton=(not bool(args.alf_no_triton)),
            alf_lr_scale=float(args.alf_lr_scale),
            active=(float(args.alf_start_frac) <= 0.0),
            use_cmm_sink=bool(args.alf_use_cmm_sink),
            sink_init_logit=float(args.alf_sink_init_logit),
            sink_init_scale=float(args.alf_sink_init_scale),
        )
        if args.alf_mode != "none"
        else None
    )

    # 2. Build 128M Walnut-aligned SlimB+IC2 (+ optional ALF) & full Blackwell sm_103 stack
    eff_prec = str(args.precision) if args.precision else ("bf16" if args.no_fp8_nvfp4 else "nvfp4")
    model = build_slimb_ic2_128m(
        d_model=int(args.d_model),
        d_ff=int(args.d_ff),
        kernel_groups=int(args.kernel_groups),
        img_size=512,
        t_len=8,
        causal_temporal=bool(args.causal_temporal),
        alf_cfg=alf_cfg,
        device=dev,
        extra_model_kwargs={"use_fp8_sdpa": (eff_prec in ("nvfp4", "mxfp8"))},
    )

    def _clean_state_dict(sd: dict[str, Any]) -> dict[str, Any]:
        """Strip `torch.compile` `_orig_mod.` wrappers so checkpoints load cleanly before/after compile."""
        cleaned: dict[str, Any] = {}
        for k, v in sd.items():
            ck = k.replace("._orig_mod.", ".")
            if ck.startswith("_orig_mod."):
                ck = ck[len("_orig_mod.") :]
            cleaned[ck] = v
        return cleaned

    # Optional shared-checkpoint restore (`--init-from-ckpt`, partial restore for zero-init ALF leaves!)
    start_step = 0
    start_elapsed_s = 0.0
    loaded_ckpt: dict[str, Any] | None = None
    if args.init_from_ckpt:
        loaded_ckpt = torch.load(args.init_from_ckpt, map_location=dev, weights_only=False)
        clean_sd = _clean_state_dict(loaded_ckpt["model"])
        if bool(args.reset_alf_on_branch):
            clean_sd = {k: v for k, v in clean_sd.items() if not k.startswith("alf.")}
        missing, unexpected = model.load_state_dict(clean_sd, strict=False)
        non_alf_missing = [k for k in missing if not k.startswith("alf.")]
        non_alf_unexpected = [k for k in unexpected if not k.startswith("alf.")]
        if non_alf_missing or non_alf_unexpected:
            raise RuntimeError(
                f"Unexpected checkpoint key mismatch: missing={non_alf_missing}, unexpected={non_alf_unexpected}"
            )
        start_step = int(loaded_ckpt.get("step", 0))
        start_elapsed_s = float(loaded_ckpt.get("elapsed_s", 0.0))
        if args.schedule_total_s is None and loaded_ckpt.get("schedule_total_s") is not None:
            args.schedule_total_s = float(loaded_ckpt["schedule_total_s"])
        if args.schedule_total_steps is None and loaded_ckpt.get("schedule_total_steps") is not None:
            args.schedule_total_steps = int(loaded_ckpt["schedule_total_steps"])
        print(
            f"[branch] Loaded shared base ckpt {args.init_from_ckpt} (step={start_step}, "
            f"elapsed={start_elapsed_s:.1f}s, new_alf_leaves={len(missing)}, "
            f"sched_steps={args.schedule_total_steps}, sched_s={args.schedule_total_s})",
            flush=True,
        )

    stack_info = apply_full_sm103_stack(
        model,
        precision=eff_prec,
        use_sm103_pack=(not bool(args.no_sm103_pack)),
        use_compile_conv_heads=(not bool(args.no_compile_conv_heads)),
        nvfp4_min_m=int(args.nvfp4_min_m),
    )

    # Horizon-aware weight decay & optimizer (NorMuon + AdamW for aux/ALF)
    est_steps = (
        int(args.schedule_total_steps)
        if args.schedule_total_steps is not None
        else (int(args.max_steps) if args.max_steps is not None else max(200, int(round(args.budget_s / 0.12))))
    )
    mlp_wd = float(args.mlp_wd) if args.mlp_wd is not None else min(0.08, max(0.008, 109.9 / max(float(est_steps), 100.0)))
    opt = build_walnut_128m_optimizer(
        model,
        lr=float(args.lr),
        aux_lr=float(args.aux_lr),
        weight_decay=float(args.weight_decay),
        mlp_lr=float(args.mlp_lr),
        mlp_wd=mlp_wd,
        seed=int(args.seed),
    )
    zclip = FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
    attach_clip_scale_to_optimizer(opt, zclip)
    ema = build_gen9_hexa_ema_swa(model, preset="gen9_cd10", update_every=int(args.ema_update_every))
    criterion = build_walnut_vos_criterion(dev)
    sched_cfg = SCHEDULE_PRESETS.get(args.schedule, SCHEDULE_PRESETS["cos_wsd_30_d2z"])

    # Prewarm Triton/Inductor JIT outside the timed clock so iso-time comparisons have ZERO compile noise!
    if int(args.prewarm_steps) > 0:
        print(f"[prewarm] Warming up kernels on {len(stages)} stage(s)...", flush=True)
        saved_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.train()
        alf_mod_pw = getattr(model, "alf", None)
        orig_active_pw = alf_mod_pw.active if alf_mod_pw is not None else False
        for hw_s, tl_s, _, mb_s in stages:
            # Warm both plain and ALF (if configured) shapes cleanly
            modes_to_warm = [False, True] if (alf_mod_pw is not None and not orig_active_pw) else [orig_active_pw]
            for act_flag in modes_to_warm:
                if alf_mod_pw is not None:
                    alf_mod_pw.active = act_flag
                sf = torch.randn(mb_s, tl_s, 3, hw_s, hw_s, device=dev, dtype=torch.bfloat16)
                sp = torch.zeros(mb_s, 1, hw_s, hw_s, device=dev, dtype=torch.float32)
                sp[:, :, hw_s // 4 : (3 * hw_s) // 4, hw_s // 4 : (3 * hw_s) // 4] = 1.0
                st_m = sp.unsqueeze(1).expand(mb_s, tl_s, 1, hw_s, hw_s).contiguous()
                st_ign = torch.zeros(mb_s, tl_s, 1, hw_s, hw_s, device=dev, dtype=torch.bool)
                st_dist = torch.zeros(mb_s, tl_s, 1, hw_s, hw_s, device=dev, dtype=torch.bool)
                for pw_i in range(max(2, int(args.prewarm_steps))):
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        o_w = model(sf, sp, return_aux=True)
                        l_w, _ = compute_alf_losses(
                            criterion,
                            o_w,
                            st_m,
                            ignore_pixel_mask=(st_ign if pw_i == 0 else None),
                            distractor_mask=(st_dist if pw_i == 0 else None),
                            pass1_weight=float(args.alf_pass1_weight),
                            pass2_weight=float(args.alf_pass2_weight),
                        )
                    l_w.backward()
                    _ = zclip.clip(model.parameters())
                    opt.step()
                del sf, sp, st_m, st_ign, st_dist
        torch.cuda.synchronize(dev)
        if alf_mod_pw is not None:
            alf_mod_pw.active = orig_active_pw
        model.load_state_dict(saved_state, strict=True)
        del saved_state
        # Rebuild fresh optimizer, zclip, and EMA after prewarm so zero prewarm state leaks!
        opt = build_walnut_128m_optimizer(
            model,
            lr=float(args.lr),
            aux_lr=float(args.aux_lr),
            weight_decay=float(args.weight_decay),
            mlp_lr=float(args.mlp_lr),
            mlp_wd=mlp_wd,
            seed=int(args.seed),
        )
        zclip = FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
        attach_clip_scale_to_optimizer(opt, zclip)
        ema = build_gen9_hexa_ema_swa(model, preset="gen9_cd10", update_every=int(args.ema_update_every))
        gc.collect()
        torch.cuda.empty_cache()

    # Optional opt/ema warm-restore from shared base checkpoint (exact match when dormant ALF base is used!)
    if loaded_ckpt is not None:
        if loaded_ckpt.get("opt") is not None and (not bool(args.reset_alf_on_branch)):
            try:
                opt.load_state_dict(loaded_ckpt["opt"])
                print("[branch] Restored exact optimizer state from shared branch checkpoint!", flush=True)
            except Exception as exc:
                print(f"[branch] Fresh optimizer state on branch (param groups changed: {exc})", flush=True)
        if loaded_ckpt.get("ema") is not None and hasattr(ema, "load_state_dict") and (not bool(args.reset_alf_on_branch)):
            try:
                ema.load_state_dict(loaded_ckpt["ema"])
                print("[branch] Restored exact HexaPowerEMASWA state from shared branch checkpoint!", flush=True)
            except Exception as exc:
                print(f"[branch] Fresh EMA state anchored at branch weights ({exc})", flush=True)
        del loaded_ckpt

    # 3. Main training loop with live 10 Hz GB300 Power Telemetry!
    model.train()
    total_budget_s = float(args.budget_s)
    total_target_steps = int(args.max_steps) if args.max_steps is not None else None
    sched_total_steps = int(args.schedule_total_steps) if args.schedule_total_steps is not None else (
        total_target_steps if total_target_steps is not None else 1000
    )

    # Determine initial ProgRes stage directly from resumed progress so we never waste a batch on stage 0!
    if total_target_steps is not None:
        init_prog = min(1.0, start_step / max(sched_total_steps, 1))
    else:
        denom_init = float(args.schedule_total_s) if args.schedule_total_s is not None else total_budget_s
        init_prog = min(1.0, start_elapsed_s / max(denom_init, 1e-6))
    stage_idx = 0
    while stage_idx + 1 < len(stages) and init_prog >= stages[stage_idx][2]:
        stage_idx += 1
    cur_hw, cur_t, _cur_cum, cur_mbs = stages[stage_idx]
    resume_seed_off = 1009 if args.init_from_ckpt else 0

    def _make_prefetcher(s_idx: int, mb: int, hw: int, tl: int = 8) -> R14VOSBatchPrefetcher:
        ak = dict(GEN8B_BASE_AUG)
        if hw != 512:
            ak["target_hw"] = hw
        if tl != 8:
            ak["target_t_len"] = tl
        # Use deterministic data seed matching base vs ALF branches (offset on resume to avoid repeating batch 0!)
        ldr = DistributedVOSLoader(
            train_ds,
            batch_size=mb,
            rank=0,
            world_size=1,
            seed=int(args.data_seed) + resume_seed_off + s_idx * 17,
        )
        return R14VOSBatchPrefetcher(ldr, dev, **ak)

    prefetcher = _make_prefetcher(stage_idx, cur_mbs, cur_hw, cur_t)
    step = start_step
    local_steps = 0
    total_clips = 0
    skipped_nonfinite = 0
    consec_nonfinite = 0
    step_times_ms: list[float] = []
    loss_history: list[tuple[int, float]] = []
    alf_activated_step: int | None = (start_step if (alf_cfg is not None and alf_cfg.active) else None)
    saved_branch_ckpt_done = False

    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    pwr_mon = GB300PowerMonitor(interval_s=0.1).start()
    t_start = time.perf_counter()

    try:
        while True:
            elapsed_local = time.perf_counter() - t_start
            elapsed_tot = start_elapsed_s + elapsed_local
            if total_target_steps is not None and step >= total_target_steps:
                break
            if total_target_steps is None and elapsed_local >= total_budget_s:
                break

            next_step = step + 1
            if total_target_steps is not None:
                progress = min(1.0, next_step / max(sched_total_steps, 1))
                lr_sc = compute_lr_scale(sched_cfg, min(next_step, sched_total_steps), sched_total_steps)
            else:
                denom_s = float(args.schedule_total_s) if args.schedule_total_s is not None else total_budget_s
                progress = min(1.0, elapsed_tot / max(denom_s, 1e-6))
                sched_step = 1 + int(round(progress * 999))
                lr_sc = compute_lr_scale(sched_cfg, sched_step, 1000)

            # Optional mid-run checkpoint save for exact shared-base branching!
            if (
                args.save_branch_ckpt
                and (not saved_branch_ckpt_done)
                and progress >= float(args.save_branch_frac)
            ):
                torch.cuda.synchronize(dev)
                ckpt_p = Path(args.save_branch_ckpt)
                ckpt_p.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model": _clean_state_dict(model.state_dict()),
                        "opt": opt.state_dict() if hasattr(opt, "state_dict") else None,
                        "ema": ema.state_dict() if hasattr(ema, "state_dict") else None,
                        "step": step,
                        "elapsed_s": elapsed_tot,
                        "progress": progress,
                        "schedule_total_steps": sched_total_steps if total_target_steps is not None else None,
                        "schedule_total_s": (
                            float(args.schedule_total_s) if args.schedule_total_s is not None else total_budget_s
                        )
                        if total_target_steps is None
                        else None,
                    },
                    ckpt_p,
                )
                saved_branch_ckpt_done = True
                print(f"[ckpt] Saved shared branch checkpoint at step={step} (progress={progress:.3f}) -> {ckpt_p}", flush=True)
                if args.stop_after_branch_ckpt:
                    break

            # Progressive resolution stage switching
            new_stage_idx = stage_idx
            while new_stage_idx + 1 < len(stages) and progress >= stages[new_stage_idx][2]:
                new_stage_idx += 1
            if new_stage_idx != stage_idx:
                stage_idx = new_stage_idx
                cur_hw, cur_t, _cur_cum, cur_mbs = stages[stage_idx]
                prefetcher.close()
                prefetcher = _make_prefetcher(stage_idx, cur_mbs, cur_hw, cur_t)
                print(f"[progres] step={step} progress={progress:.3f} -> stage {stage_idx}: {cur_hw}x{cur_hw} mbs={cur_mbs}", flush=True)

            # In-run ALF activation (`--alf-start-frac`)
            alf_mod = getattr(model, "alf", None)
            if alf_mod is not None and (not alf_mod.active) and progress >= float(args.alf_start_frac):
                alf_mod.active = True
                alf_activated_step = next_step
                print(f"[alf] Activated Attention Latent Feedback ({alf_mod.cfg.mode}) at step={next_step} (progress={progress:.3f})!", flush=True)

            set_lr_scale(opt, lr_sc)
            batch = prefetcher.next_batch()

            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch.frames, batch.prompt_mask, return_aux=True)
                loss, _ = compute_alf_losses(
                    criterion,
                    out,
                    batch.target_masks,
                    ignore_pixel_mask=batch.ignore_pixel_mask,
                    distractor_mask=batch.distractor_mask,
                    valid_frame_mask=batch.valid_frame_mask,
                    sample_weights=batch.sample_weights,
                    pass1_weight=float(args.alf_pass1_weight),
                    pass2_weight=float(args.alf_pass2_weight),
                    return_metrics=False,
                )
            loss.backward()
            grad_norm = zclip.clip(model.parameters())
            # Zero-sync fast path: FusedGPUZClip(guard_nonfinite=True) + attach_clip_scale_to_optimizer
            # zeros the GPU clip scale automatically on NaN/Inf without blocking CPU every step!
            step = next_step
            local_steps += 1
            total_clips += int(batch.frames.shape[0])
            opt.step()
            ema.update(step=step, progress=progress)

            dt_ms = (time.perf_counter() - t0) * 1000.0
            step_times_ms.append(dt_ms)
            if local_steps == 1 or (local_steps % int(args.log_every)) == 0:
                if not bool(torch.isfinite(grad_norm).item()):
                    skipped_nonfinite += 1
                    consec_nonfinite += 1
                    if consec_nonfinite > 5:
                        raise FloatingPointError(f"Aborting after {consec_nonfinite} consecutive nonfinite grad norms")
                else:
                    consec_nonfinite = 0
                lv = float(loss.item())
                loss_history.append((step, round(lv, 4)))
                print(
                    f"  [step {step:4d} | p={progress:.2f} | {cur_hw} mbs={cur_mbs} | alf={'ON' if (alf_mod and alf_mod.active) else 'OFF'}] "
                    f"loss={lv:.4f} lr_sc={lr_sc:.3f} {dt_ms:.1f} ms/st",
                    flush=True,
                )
    finally:
        prefetcher.close()

    torch.cuda.synchronize(dev)
    train_wall_s = time.perf_counter() - t_start
    pwr_summary = pwr_mon.stop()
    peak_vram_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)
    alf_diag = model.alf.collect_diagnostics() if hasattr(model, "alf") else {"mode": "none", "active": False}

    print(
        f"\n[train done] tag={args.tag} steps={local_steps} (global={step}) clips={total_clips} "
        f"wall={train_wall_s:.1f}s ({total_clips/max(train_wall_s,1e-6):.1f} cl/s) | "
        f"PWR mean={pwr_summary.get('mean_power_w')}W p95={pwr_summary.get('p95_power_w')}W "
        f"({pwr_summary.get('pct_tdp_mean')}% TDP, cap={pwr_summary.get('sw_power_cap_pct')}%) | "
        f"VRAM={peak_vram_gib:.2f} GiB",
        flush=True,
    )

    if args.skip_eval:
        result = {
            "tag": args.tag,
            "steps_local": local_steps,
            "step_final": step,
            "total_clips": total_clips,
            "train_wall_s": round(train_wall_s, 2),
            "clips_per_s": round(total_clips / max(train_wall_s, 1e-6), 2),
            "median_step_ms": round(statistics.median(step_times_ms), 2) if step_times_ms else 0.0,
            "peak_vram_gib": round(peak_vram_gib, 2),
            "power": pwr_summary,
            "alf_diag": alf_diag,
            "loss_history": loss_history,
        }
        if args.save_final_ckpt:
            ckpt_p = Path(args.save_final_ckpt)
            ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model": _clean_state_dict(model.state_dict()),
                    "step": int(step),
                    "elapsed_s": float(train_wall_s),
                    "alf_cfg": alf_cfg.to_dict() if alf_cfg is not None else None,
                    "model_kwargs": {
                        "d_model": int(args.d_model),
                        "d_ff": int(args.d_ff),
                        "kernel_groups": int(args.kernel_groups),
                        "img_size": int(args.img_size),
                        "causal_temporal": bool(args.causal_temporal),
                    },
                    "best_pri_tag": "live",
                },
                ckpt_p,
            )
            print(f"[saved-ckpt] {ckpt_p} (skip-eval live)", flush=True)
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(result, indent=2, default=str))
        return result

    # 4. Full Dual-Val (`598` Pri + `1,285` Cust) + Long-Horizon `T=16` + ALF Multi-Pass Eval + Visual Overlays!
    print("[eval] Loading cached Dual-Val splits...", flush=True)
    pri_val = CachedVOSValSplit(DEFAULT_PRIMARY_VAL_MANIFEST, batch_size=16)
    cust_val = None if args.skip_custom_val else CachedVOSValSplit(DEFAULT_CUSTOM_VAL_MANIFEST, batch_size=16)
    averagers = None if args.eval_live_only else HexaAveragerAdapter(ema)
    model.eval()

    eval_res = evaluate_full_dual_val(
        model,
        criterion=criterion,
        primary_split=pri_val,
        custom_split=cust_val,
        averagers=averagers,
        device=dev,
    )
    headline = eval_res.get("headline") or {}
    best_pri_tag = str(headline.get("best_pri_hmm_tag", "live"))

    def _run_with_best_pri(fn: Any) -> Any:
        if averagers is not None and best_pri_tag != "live" and best_pri_tag in set(averagers.active_tags()):
            with averagers.swap_in_tag(best_pri_tag) as ok:
                if ok:
                    return fn()
        return fn()

    t16_res = None
    if not args.skip_t16:
        t16_res = _run_with_best_pri(lambda: evaluate_long_horizon_t16(model, pri_val, device=dev))

    multipass_res = {}
    if hasattr(model, "alf") and model.alf.active and not args.skip_multipass_eval:
        multipass_res = _run_with_best_pri(
            lambda: _evaluate_alf_multipass(model, criterion, pri_val, dev, pass_counts=(1, 2, 3))
        )

    visual_files: list[str] = []
    if args.save_visual_overlays:
        visual_files = _run_with_best_pri(
            lambda: _save_visual_overlay_check(
                model, pri_val, dev, Path(args.save_visual_overlays), tag=args.tag, n_clips=3
            )
        )

    # Compact headline printout
    ws = eval_res.get("weight_sets") or eval_res.get("models") or {}
    live_pri = ws.get("live", {}).get("primary", {})
    best_pri_m = ws.get(best_pri_tag, {}).get("primary", {})
    pri_hmm = headline.get("best_pri_hmm_JF", headline.get("best_pri_hmm_jf"))
    pri_raw = headline.get("best_pri_raw_JF", headline.get("best_pri_raw_jf"))
    cust_mac = headline.get("best_cust_macro_JF", headline.get("best_cust_raw_jf"))
    t16_reapp = (t16_res or {}).get("hmm_bayes_best_reappear_J", (t16_res or {}).get("raw_reappear_J"))
    t16_jf = (t16_res or {}).get("hmm_bayes_best_JF", (t16_res or {}).get("raw_JF"))
    def _fmt_pct(v: Any) -> str:
        return f"{100.0 * float(v):.2f}%" if isinstance(v, (int, float)) else "N/A"

    print(
        f"[eval headline] tag={args.tag} | "
        f"Pri HMM={_fmt_pct(pri_hmm)} ({best_pri_tag}) | "
        f"Pri Raw={_fmt_pct(pri_raw)} | "
        f"Pri vLoss={best_pri_m.get('val_loss', live_pri.get('val_loss'))} | "
        f"Cust Macro={_fmt_pct(cust_mac)} | "
        f"T16 JF={_fmt_pct(t16_jf)} ReappJ={_fmt_pct(t16_reapp)}",
        flush=True,
    )
    if multipass_res:
        print(f"[alf multipass] {multipass_res}", flush=True)

    result = {
        "tag": args.tag,
        "seed": int(args.seed),
        "data_seed": int(args.data_seed),
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "alf_mode": args.alf_mode,
        "alf_cfg": alf_cfg.to_dict() if alf_cfg is not None else None,
        "alf_activated_step": alf_activated_step,
        "alf_diag": alf_diag,
        "init_from_ckpt": args.init_from_ckpt,
        "stages": stages,
        "lr": float(args.lr),
        "aux_lr": float(args.aux_lr),
        "mlp_lr": float(args.mlp_lr),
        "mlp_wd": float(mlp_wd),
        "steps_local": local_steps,
        "step_final": step,
        "total_clips": total_clips,
        "skipped_nonfinite": skipped_nonfinite,
        "train_wall_s": round(train_wall_s, 2),
        "clips_per_s": round(total_clips / max(train_wall_s, 1e-6), 2),
        "median_step_ms": round(statistics.median(step_times_ms), 2) if step_times_ms else 0.0,
        "peak_vram_gib": round(peak_vram_gib, 2),
        "power": pwr_summary,
        "leak_quarantine": {k: v for k, v in quarantine_info.items() if k != "dropped_clip_ids"},
        "stack": stack_info,
        "alf_triton_hw_audit": audit_alf_triton_kernels() if hasattr(model, "alf") else None,
        "loss_history": loss_history,
        "headline": headline,
        "dual_val": eval_res,
        "t16_eval": t16_res,
        "alf_multipass_eval": multipass_res,
        "visual_overlays": visual_files,
    }
    if args.save_final_ckpt:
        ckpt_p = Path(args.save_final_ckpt)
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        # Save both live and best EMA weights cleanly so Request #4 streaming can load EMA directly!
        save_payload: dict[str, Any] = {
            "model": _clean_state_dict(model.state_dict()),
            "step": int(step),
            "elapsed_s": float(train_wall_s),
            "alf_cfg": alf_cfg.to_dict() if alf_cfg is not None else None,
            "model_kwargs": {
                "d_model": int(args.d_model),
                "d_ff": int(args.d_ff),
                "kernel_groups": int(args.kernel_groups),
                "img_size": int(args.img_size),
                "causal_temporal": bool(args.causal_temporal),
            },
            "best_pri_tag": best_pri_tag,
        }
        if averagers is not None and best_pri_tag != "live" and best_pri_tag in set(averagers.active_tags()):
            try:
                with averagers.swap_in_tag(best_pri_tag) as ok:
                    if ok:
                        save_payload["ema_best"] = _clean_state_dict(model.state_dict())
            except Exception as exc:
                print(f"[warn] Could not extract ema_best ({best_pri_tag}): {exc}", flush=True)
        torch.save(save_payload, ckpt_p)
        print(f"[saved-ckpt] {ckpt_p} (best_pri_tag={best_pri_tag})", flush=True)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2, default=str))
        print(f"[saved] {out_p}", flush=True)
    return result


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="128M Walnut-Aligned SlimB+IC2 + ALF Trainer")
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--out-json", type=str, default="")
    # Model size (~128M)
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--d-ff", type=int, default=5120)
    ap.add_argument("--kernel-groups", type=int, default=128)
    ap.add_argument("--causal-temporal", action="store_true")
    # ALF config
    ap.add_argument(
        "--alf-mode",
        type=str,
        default="none",
        choices=("none", "alf_full", "alf_win4", "alf_win4_attn", "alf_sublayer_only", "alf_inject_only"),
    )
    ap.add_argument("--alf-proj-rank", type=int, default=64)
    ap.add_argument("--alf-init-share", type=float, default=0.01)
    ap.add_argument("--alf-kappa", type=float, default=7.68)
    ap.add_argument("--alf-train-passes", type=int, default=2)
    ap.add_argument("--alf-eval-passes", type=int, default=2)
    ap.add_argument("--alf-pass1-detach", action="store_true")
    ap.add_argument("--alf-pass1-weight", type=float, default=0.5)
    ap.add_argument("--alf-pass2-weight", type=float, default=0.5)
    ap.add_argument("--alf-win-size", type=int, default=4)
    ap.add_argument("--alf-lr-scale", type=float, default=1.0)
    ap.add_argument("--alf-start-frac", type=float, default=0.0)
    ap.add_argument("--alf-no-triton", action="store_true")
    ap.add_argument("--alf-use-cmm-sink", action="store_true")
    ap.add_argument("--alf-sink-init-logit", type=float, default=-2.5)
    ap.add_argument("--alf-sink-init-scale", type=float, default=2.0)
    # Shared-base branching & final checkpoint saving
    ap.add_argument("--init-from-ckpt", type=str, default="")
    ap.add_argument("--reset-alf-on-branch", action="store_true")
    ap.add_argument("--save-branch-ckpt", type=str, default="")
    ap.add_argument("--save-branch-frac", type=float, default=0.75)
    ap.add_argument("--stop-after-branch-ckpt", action="store_true")
    ap.add_argument("--save-final-ckpt", type=str, default="")
    # Training budget / schedule / batching
    ap.add_argument("--budget-s", type=float, default=300.0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--schedule-total-steps", type=int, default=None)
    ap.add_argument("--schedule-total-s", type=float, default=None)
    ap.add_argument("--schedule", type=str, default="cos_wsd_30_d2z")
    ap.add_argument("--img-size", type=int, default=512)
    ap.add_argument("--mbs", type=int, default=16)
    ap.add_argument("--prog-res-stages", type=str, default="")
    ap.add_argument("--prog-res-mbs", type=str, default="")
    ap.add_argument("--lr", type=float, default=0.025)
    ap.add_argument("--aux-lr", type=float, default=0.0011)
    ap.add_argument("--mlp-lr", type=float, default=0.00095)
    ap.add_argument("--weight-decay", type=float, default=0.004)
    ap.add_argument("--mlp-wd", type=float, default=None)
    ap.add_argument("--ema-update-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-seed", type=int, default=42)
    ap.add_argument("--prewarm-steps", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=50)
    # Speed stack toggles
    ap.add_argument("--precision", type=str, default="nvfp4", choices=("nvfp4", "mxfp8", "bf16"))
    ap.add_argument("--no-fp8-nvfp4", action="store_true")
    ap.add_argument("--no-sm103-pack", action="store_true")
    ap.add_argument("--no-compile-conv-heads", action="store_true")
    ap.add_argument("--nvfp4-min-m", type=int, default=8192)
    # Eval toggles
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--eval-live-only", action="store_true")
    ap.add_argument("--skip-custom-val", action="store_true")
    ap.add_argument("--skip-t16", action="store_true")
    ap.add_argument("--skip-multipass-eval", action="store_true")
    ap.add_argument("--save-visual-overlays", type=str, default="")
    return ap.parse_args()


if __name__ == "__main__":
    run_train(parse_args())
