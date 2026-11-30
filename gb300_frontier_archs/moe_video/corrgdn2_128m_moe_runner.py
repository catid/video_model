#!/usr/bin/env python3
"""Stage-2 sVOS `CorrGDN2-128M` Iso-Active MoE Runner (`SPEC_VIDEO_MOE.md §2, §5–§8`).

Supports all ranked iso-active (`128.23M`) Stage-2 sVOS arms on `CorrGDN2-128M` (`D=1024, L=8`,
Block `0` dense `VOSMLP`, Blocks `1..7` ReLU^2 MoE, `17/17` orig `nn.GroupNorm`, `0` `RMSNorm2D`):
  - `V0`      : Dense `CorrGDN2-128M` (`d_ff=5376`, `128.23M` total/active)
  - `V1`      : Fine-Grained MoE (`N'=128, k'=12, d_e=256, I_s=2240`, `553.95M` total)
  - `V2`      : `LatentMoE alpha=4` (`E=512, k=48, l=256, d_e=256, I_s=1792`, `553.95M`)
  - `V2b`     : `LatentMoE-aligned` (`latent_norm=True, latent_scale=2.0`, `553.96M`)
  - `V3`      : Primary `GMoE-G4 N'=128` (`4x128 / 4x12, d_sub=256, I_s=1216`, `553.96M`)
  - `V3_n256` : Full-routing `GMoE-G4 N'=256` control (`4x256 / 4x12, I_s=1152`, `1023.72M`)
  - `A1`      : Ranked #1 **`GMoE-G4-FS`** (`N'=256, M=32, I_s=1152`, `1023.72M`, `0` extra params,
                matches `Dense-128M` per-frame latency at `512^2` & `640^2`!)
  - `A2`      : Ranked #2 **`GMoE-G4 + Zero-Experts`** (`128 FFN + 128 zero/grp`, target `8/12`
                nonzero, `-1/3` routed FLOPs, `fg/bg/boundary` zero-pick diagnostic!)
  - `V5_g8`   : `GMoE-G8 N'=128` (`8x128 / 8x12, d_sub=128, I_s=1216`, `553.96M`)

Modes:
  - `--dry-run`: `$0` meta-device audit (exact param counts, `#831` optimizer partition invariants,
    `17/17` orig `GroupNorm`, and analytical B300/GB300 per-frame roofline!). Zero GPU needed.
  - `--bench-opt`: Short `<20s` GPU micro-benchmark comparing `BatchedExpertNorMuon` (FP32/BF16 mom,
    eager/CG, PE-6/AOL-5) vs `AdamW(fused=True)` on `554M` & `1.02B` + Triton 0-spill/SMEM audit!
  - `--smoke`: 4-step end-to-end training & routing-bias verification (CPU or CUDA).
  - `--train`: Iso-time (`--budget-s 180` or `600`) sVOS training + Dual-Val / Eval-v3 / T=16 +
    optional `A3` eval-only sticky-subset (`--a3-eval-sticky-k 1,4,8`) & static-patch reuse sweep!

Strict Policy Compliance:
  - Zero edits to `b300_400m_scratch/`, `hyena_attn_128m/`, or peer files.
  - All scratch/JSON artifacts live under `/dev/shm/moe_2611_36205/` (`0` `/home` checkpoints).
  - Always `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1` + `gpu_lock.sh` for GPU runs.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import json
import math
import os
import shutil
import statistics
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn

from second_opt.vos.models import RMSNorm2D, build_vos_model

from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import (
    DEFAULT_PROP_BIAS_RATE,
    VALID_BIAS_MODES,
    VIDEO_MOE_ARMS,
    VideoGroupedMoE,
    VideoMoEArmSpec,
    _validate_bias_mode,
    clear_all_moe_pending_counts,
    collect_moe_aux_loss,
    collect_moe_routing_stats,
    compute_fg_vs_bg_zero_expert_stats,
    compute_moe_param_breakdown,
    iter_moe_ffn_modules,
    patch_corrgdn2_with_moe_ffn,
    resolve_video_moe_arm,
    set_a3_eval_mode,
    update_all_moe_biases,
)
from gb300_frontier_archs.moe_video.expert_normuon import (
    BatchedExpertNorMuon,
    HybridMoEVOSOptimizer,
    benchmark_expert_optimizers,
    create_moe_vos_optimizer,
    get_expert_normuon_compiled_kernels,
    partition_moe_vos_model,
)

DEFAULT_SHM_DIR = Path("/dev/shm/moe_2611_36205/stage2_svos")
EXPECTED_ORIG_GROUPNORM = 17  # corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8 has 17 orig nn.GroupNorm


# =============================================================================
# 1. Analytical B300 / GB300 Single-Frame Roofline Model (`SPEC_VIDEO_MOE.md §3, §8.2`)
# =============================================================================


def compute_single_frame_roofline(
    spec: VideoMoEArmSpec,
    param_info: dict[str, Any],
    *,
    peak_bf16_tflops: float = 2250.0,
    peak_nvfp4_tflops: float = 9000.0,
    hbm_bw_tb_s: float = 8.0,
) -> dict[str, Any]:
    """Compute B300/GB300 analytical single-frame (`B=1, T=1`) roofline for `512^2`, `640^2`, `1080p`.

    Uses `SPEC_VIDEO_MOE.md §8.2` coupon-collector & `GMoE-FS` `M`-subset read-bytes model:
      - Dense: reads `active_params`
      - Full routing: reads `non_routed + routed * (1 - (1 - k'/N')^{N_tok})`
      - `GMoE-FS` (`M`): reads at most `non_routed + routed * (M / N')`, independent of `N'`!
      - NVFP4 bytes/param = `0.5625 B` (`4.5` bits incl. block-16 FP8 scales); BF16 = `2.0 B`.
    """
    active_p = float(param_info["active_params"])
    total_p = float(param_info["total_params"])
    routed_p = float(param_info["routed_params"])
    non_routed_p = total_p - routed_p

    # Exact CorrGDN2 patch-16 (stride=16, padding=0) spatial tokens + 8 prefix tokens (4 anchors + 4 registers)
    resolutions = {
        "512x512": (512 // 16) * (512 // 16) + 8,      # 1,032 tokens/frame (32x32 + 8)
        "640x640": (640 // 16) * (640 // 16) + 8,      # 1,608 tokens/frame (40x40 + 8)
        "1080p": (1080 // 16) * (1920 // 16) + 8,      # 8,048 tokens/frame (67x120 + 8)
    }

    per_res: dict[str, Any] = {}
    for res_name, n_tok in resolutions.items():
        if spec.arch_kind == "dense" or routed_p <= 0:
            touched_frac = 0.0
            params_read = active_p
            tok_per_exp = None
        else:
            if spec.frame_subset_m is not None:
                # Frame-subset cap: at most M / N'_real of routed bank read per frame!
                eff_n = float(spec.frame_subset_m)
                eff_k = float(spec.target_nonzero if (spec.num_zero_experts > 0 and spec.target_nonzero) else spec.top_k)
                inner_touch = 1.0 - ((1.0 - min(eff_k / eff_n, 1.0)) ** n_tok)
                touched_frac = (eff_n / float(spec.experts_per_group)) * inner_touch
                tok_per_exp = round(n_tok * eff_k / eff_n, 1)
            else:
                eff_n = float(spec.experts_per_group)
                eff_k = float(spec.target_nonzero if (spec.num_zero_experts > 0 and spec.target_nonzero) else spec.top_k)
                touched_frac = 1.0 - ((1.0 - min(eff_k / eff_n, 1.0)) ** n_tok)
                tok_per_exp = round(n_tok * eff_k / eff_n, 1)
            params_read = non_routed_p + routed_p * touched_frac

        # Forward matmul FLOPs approx `2 * active_p * n_tok`
        flops = 2.0 * active_p * n_tok
        bf16_compute_us = (flops / (peak_bf16_tflops * 1e12)) * 1e6
        bf16_bw_us = (params_read * 2.0 / (hbm_bw_tb_s * 1e12)) * 1e6
        nvfp4_compute_us = (flops / (peak_nvfp4_tflops * 1e12)) * 1e6
        nvfp4_bw_us = (params_read * 0.5625 / (hbm_bw_tb_s * 1e12)) * 1e6

        per_res[res_name] = {
            "tokens_per_frame": n_tok,
            "params_read_m": round(params_read / 1e6, 2),
            "routed_touched_frac": round(touched_frac, 4),
            "tok_per_active_expert": tok_per_exp,
            "bf16_us": round(max(bf16_compute_us, bf16_bw_us), 2),
            "nvfp4_us": round(max(nvfp4_compute_us, nvfp4_bw_us), 2),
            "bf16_regime": "compute" if bf16_compute_us >= bf16_bw_us else "bandwidth",
            "nvfp4_regime": "compute" if nvfp4_compute_us >= nvfp4_bw_us else "bandwidth",
        }

    # L2 working set for GMoE-FS (`L_moe * G * M` NVFP4 experts * 74 KB each)
    l2_working_set_mb: float | None = None
    if spec.arch_kind == "gmoe" and spec.frame_subset_m is not None:
        l_moe = 8 - spec.first_k_dense
        bytes_per_expert_nvfp4 = 2.0 * spec.latent_dim * spec.expert_ffn * 0.5625
        l2_working_set_mb = round((l_moe * spec.groups * spec.frame_subset_m * bytes_per_expert_nvfp4) / (1024**2), 2)

    return {
        "arm": spec.name,
        "l2_expert_working_set_nvfp4_mb": l2_working_set_mb,
        "resolutions": per_res,
    }


# =============================================================================
# 2. Model Builder & Compliance Audit
# =============================================================================


def build_corrgdn2_128m_moe_model(
    spec: VideoMoEArmSpec,
    *,
    img_size: int = 512,
    device: str | torch.device = "meta",
    use_ptr_dist_bank: bool | None = None,
    expert_backend: str = "auto",
) -> tuple[nn.Module, dict[str, Any]]:
    """Build `CorrGDN2-128M` (`D=1024, L=8, d_ff=5376`) and swap Blocks `1..7` to `spec`'s MoE FFN."""
    dev = torch.device(device)
    ptr_flag = spec.use_ptr_dist_bank if use_ptr_dist_bank is None else bool(use_ptr_dist_bank)
    model_kw: dict[str, Any] = {
        "img_size": int(img_size),
        "d_model": int(spec.d_model),
        "d_ff": int(spec.d_ff_dense),
        "use_ptr_dist_bank": ptr_flag,
    }
    if ptr_flag:
        model_kw["ptr_dist_k_fg"] = 4
        model_kw["ptr_dist_k_neg"] = 4

    if dev.type == "meta":
        with torch.device("meta"):
            model = build_vos_model(spec.preset, **model_kw)
    else:
        model = build_vos_model(spec.preset, **model_kw).to(dev)

    patch_info = patch_corrgdn2_with_moe_ffn(model, spec, expert_backend=expert_backend)
    return model, patch_info


def audit_moe_model_and_partition(
    model: nn.Module,
    spec: VideoMoEArmSpec,
    *,
    check_spec_budget: bool = True,
) -> dict[str, Any]:
    """Run full compliance & `#831` optimizer partition audit on a meta or live model."""
    gn_cnt = sum(1 for m in model.modules() if isinstance(m, nn.GroupNorm))
    rmsnorm2d_cnt = sum(1 for m in model.modules() if isinstance(m, RMSNorm2D))
    if gn_cnt != EXPECTED_ORIG_GROUPNORM:
        raise AssertionError(f"Expected {EXPECTED_ORIG_GROUPNORM} orig nn.GroupNorm, got {gn_cnt}")
    if rmsnorm2d_cnt != 0:
        raise AssertionError(f"Expected 0 RMSNorm2D, got {rmsnorm2d_cnt}")

    # Hard `#831` §7.2 contract: no MoE block exposes direct w1/w2/w3!
    for bi, moe_m in iter_moe_ffn_modules(model):
        for attr in ("w1", "w2", "w3"):
            if hasattr(moe_m, attr):
                raise AssertionError(f"Block {bi} MoE violates #831 §7.2: exposes direct {attr!r}")

    moe_part = partition_moe_vos_model(model)
    param_info = compute_moe_param_breakdown(model, spec)
    roofline = compute_single_frame_roofline(spec, param_info)

    if check_spec_budget and not spec.use_ptr_dist_bank:
        tot_err = abs(param_info["total_m"] - spec.expected_total_m) / max(spec.expected_total_m, 1.0)
        act_err = abs(param_info["active_m"] - spec.expected_active_m) / max(spec.expected_active_m, 1.0)
        if tot_err > 0.002:
            raise AssertionError(
                f"Arm {spec.name} total_m={param_info['total_m']}M deviates >0.2% from spec {spec.expected_total_m}M"
            )
        if act_err > 0.002:
            raise AssertionError(
                f"Arm {spec.name} active_m={param_info['active_m']}M deviates >0.2% from spec {spec.expected_active_m}M"
            )

    from gb300_frontier_archs.moe_video.expert_normuon import _is_trunk_block_mlp_leak

    return {
        "arm": spec.name,
        "short": spec.short,
        "groupnorm_count": gn_cnt,
        "rmsnorm2d_count": rmsnorm2d_cnt,
        "params": param_info,
        "partition": moe_part.summary(),
        "roofline": roofline,
        "embedding_mlp_leaks": sum(1 for nm, _ in moe_part.embedding_params if _is_trunk_block_mlp_leak(nm)),
        "matrix_router_leaks": sum(1 for s in moe_part.matrix_params if ".router" in s.name.lower()),
    }


def _apply_arm_overrides(
    spec: VideoMoEArmSpec,
    *,
    norm_affine: bool | None = None,
    bias_mode: str | None = None,
    bias_rate: float | None = None,
) -> VideoMoEArmSpec:
    updates: dict[str, Any] = {}
    if norm_affine is not None:
        updates["norm_affine"] = bool(norm_affine)
        updates["latent_norm_affine"] = bool(norm_affine)
    if bias_mode is not None:
        bm = _validate_bias_mode(bias_mode)
        updates["bias_mode"] = bm
        if bm == "prop" and bias_rate is None:
            updates["bias_rate"] = DEFAULT_PROP_BIAS_RATE
            updates["frame_bias_rate"] = DEFAULT_PROP_BIAS_RATE
    if bias_rate is not None:
        updates["bias_rate"] = float(bias_rate)
        updates["frame_bias_rate"] = float(bias_rate)
    return dataclasses.replace(spec, **updates) if updates else spec


def quarantine_vos_train_dataset(
    train_ds: Any,
    *,
    manifest_path: str | Path | None = None,
    blocklist_path: str | Path | None = None,
) -> dict[str, Any]:
    """Hard cross-dataset eval-leakage quarantine (`#1100 [P0]`).

    Completely DROPS every blocklisted clip (and any sibling-mask edges pointing to them!) from
    `train_ds` BEFORE `DistributedVOSLoader` is constructed so blocked clips are NEVER sampled into
    batches, MoE router counts, or aux loss. Re-scans and raises `RuntimeError` if ANY blocked clip
    survives or if `len(train_ds) == 0`.
    """
    from gb300_frontier_archs.data_hygiene.cross_dataset_leak_quarantine import (
        DEFAULT_BLOCKLIST,
        is_blocked,
        load_blocklist,
    )

    bl = load_blocklist(blocklist_path if blocklist_path is not None else DEFAULT_BLOCKLIST)
    mp_raw = manifest_path if manifest_path is not None else getattr(train_ds, "manifest_path", None)
    mp = Path(mp_raw) if mp_raw is not None else None

    # #1147 [P1] #3: Mirror `VOSMemmapDataset` per shard (reading inline `clips` OR shard `meta.json`)
    # and FAIL CLOSED if any manifest/shard metadata cannot be read — never fail open on empty/renamed `recording_key`!
    manifest_blocked_cids: set[str] = set()
    manifest_blocked_pos: set[int] = set()
    manifest_total_clips = 0
    if mp is not None:
        if not mp.exists():
            raise FileNotFoundError(f"Cross-dataset leak quarantine manifest not found: {mp}")
        m_data = json.loads(mp.read_text())
        if not isinstance(m_data, dict) or "shards" not in m_data:
            raise ValueError(f"Cross-dataset leak quarantine malformed manifest (missing 'shards'): {mp}")
        base_root = Path(m_data.get("cache_root", mp.parent))
        for s_entry in m_data["shards"]:
            n_c_raw = s_entry.get("num_clips")
            if n_c_raw is not None and int(n_c_raw) <= 0:
                continue
            meta_clips = s_entry.get("clips")
            if meta_clips is None:
                if "path" not in s_entry:
                    raise ValueError(f"Shard entry missing both inline 'clips' and 'path' in {mp}")
                rel = Path(s_entry["path"])
                s_dir = rel if rel.is_absolute() else (base_root / rel)
                meta_path = s_dir / "meta.json"
                if not meta_path.exists():
                    raise FileNotFoundError(f"Cross-dataset leak quarantine missing shard meta.json: {meta_path}")
                meta_clips = json.loads(meta_path.read_text())["clips"]
            if n_c_raw is not None and len(meta_clips) != int(n_c_raw):
                raise ValueError(
                    f"Cross-dataset leak quarantine shard clip count mismatch: {len(meta_clips)} != {int(n_c_raw)}"
                )
            for cinfo in meta_clips:
                g_pos = manifest_total_clips
                manifest_total_clips += 1
                c_ds = str(cinfo.get("dataset", ""))
                c_vid = str(cinfo.get("video", ""))
                c_rk = str(cinfo.get("recording_key", ""))
                c_cid = str(cinfo.get("clip_id", ""))
                if is_blocked(bl, c_ds, c_vid, c_rk, c_cid):
                    manifest_blocked_pos.add(g_pos)
                    if c_cid:
                        manifest_blocked_cids.add(c_cid)

    n_orig = int(len(train_ds))
    use_pos_blocked = bool(mp is not None and manifest_total_clips == n_orig)

    def _clip_is_blocked(idx: int, orig_pos: int | None = None) -> bool:
        cid = str(train_ds.clip_ids[idx])
        rk = str(train_ds.recording_keys[idx])
        ds_id = int(train_ds.dataset_ids[idx])
        ds_name = str(train_ds.dataset_names[ds_id]) if 0 <= ds_id < len(train_ds.dataset_names) else ""
        vid = rk.split(":", 1)[1] if ":" in rk else ""
        return (
            (orig_pos is not None and orig_pos in manifest_blocked_pos)
            or (cid in manifest_blocked_cids)
            or is_blocked(bl, ds_name, vid, rk, cid)
        )

    dropped_indices: set[int] = set()
    dropped_cids: list[str] = []
    for i in range(n_orig):
        if _clip_is_blocked(i, i if use_pos_blocked else None):
            dropped_indices.add(i)
            dropped_cids.append(str(train_ds.clip_ids[i]))

    keep_idx = [i for i in range(n_orig) if i not in dropped_indices]
    if dropped_indices:
        if not keep_idx:
            raise RuntimeError("Cross-dataset leak quarantine dropped 100% of training clips!")
        keep_arr = np.asarray(keep_idx, dtype=np.int64)
        train_ds.shard_ids = train_ds.shard_ids[keep_arr]
        train_ds.local_ids = train_ds.local_ids[keep_arr]
        train_ds.dataset_ids = train_ds.dataset_ids[keep_arr]
        train_ds.sample_weights = train_ds.sample_weights[keep_arr]
        train_ds.clip_ids = [train_ds.clip_ids[i] for i in keep_idx]
        train_ds.recording_keys = [train_ds.recording_keys[i] for i in keep_idx]
        if hasattr(train_ds, "_sib_offsets") and hasattr(train_ds, "_sib_indices"):
            old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_idx)}
            old_offs = train_ds._sib_offsets
            old_sibs = train_ds._sib_indices
            new_offs = np.zeros((len(keep_idx) + 1,), dtype=np.int32)
            new_sibs: list[int] = []
            n_with = 0
            for new_i, old_i in enumerate(keep_idx):
                new_offs[new_i] = len(new_sibs)
                lo, hi = int(old_offs[old_i]), int(old_offs[old_i + 1])
                kept_s = [
                    old_to_new[int(old_sibs[pos])]
                    for pos in range(lo, hi)
                    if int(old_sibs[pos]) in old_to_new
                ]
                if kept_s:
                    n_with += 1
                    new_sibs.extend(kept_s)
            new_offs[len(keep_idx)] = len(new_sibs)
            train_ds._sib_offsets = new_offs
            train_ds._sib_indices = np.asarray(new_sibs, dtype=np.int32)
            train_ds._num_clips_with_siblings = n_with

    # Hard post-condition verification: ZERO blocked clips may remain!
    n_rem = int(len(train_ds))
    if n_rem <= 0:
        raise RuntimeError("Training dataset is empty after cross-dataset leak quarantine!")
    for i in range(n_rem):
        if _clip_is_blocked(i, keep_idx[i] if use_pos_blocked else None):
            raise RuntimeError(
                f"Quarantine invariant violation: blocked clip {train_ds.clip_ids[i]!r} survived filtering!"
            )

    return {
        "manifest": str(mp) if mp is not None else None,
        "orig_clips": n_orig,
        "quarantined_clips": len(dropped_indices),
        "remaining_clips": n_rem,
        "dropped_clip_ids": dropped_cids,
    }


def run_dry_run_audit(
    arm_names: list[str],
    *,
    norm_affine: bool | None = None,
    bias_mode: str | None = None,
    bias_rate: float | None = None,
    out_json: Path | None = None,
) -> list[dict[str, Any]]:
    """Run `$0` meta-device audit across requested arms and print summary table."""
    reports: list[dict[str, Any]] = []
    for raw_name in arm_names:
        spec = _apply_arm_overrides(
            resolve_video_moe_arm(raw_name),
            norm_affine=norm_affine,
            bias_mode=bias_mode,
            bias_rate=bias_rate,
        )
        model, _ = build_corrgdn2_128m_moe_model(spec, img_size=512, device="meta", use_ptr_dist_bank=False)
        rep = audit_moe_model_and_partition(model, spec, check_spec_budget=True)
        reports.append(rep)
        del model

    header = (
        f"{'Arm':8s} | {'TotalM':>8s} | {'ActM':>7s} | {'Ratio':>6s} | {'ExpBnk':>6s} | {'Rtr':>3s} | "
        f"{'512_BF16':>8s} | {'512_FP4':>7s} | {'640_BF16':>8s} | {'L2_MB':>6s} | {'Leaks':>5s}"
    )
    print(header)
    print("-" * len(header))
    for r in reports:
        p = r["params"]
        pt = r["partition"]
        rf = r["roofline"]
        r512 = rf["resolutions"]["512x512"]
        r640 = rf["resolutions"]["640x640"]
        l2_s = f"{rf['l2_expert_working_set_nvfp4_mb']:.1f}" if rf["l2_expert_working_set_nvfp4_mb"] is not None else "-"
        leaks = r["embedding_mlp_leaks"] + r["matrix_router_leaks"]
        print(
            f"{r['arm']:8s} | {p['total_m']:8.2f} | {p['active_m']:7.2f} | {p['capacity_ratio']:5.2f}x | "
            f"{pt['expert_bank_count']:6d} | {pt['moe_router_count']:3d} | "
            f"{r512['bf16_us']:7.1f}u | {r512['nvfp4_us']:6.1f}u | {r640['bf16_us']:7.1f}u | "
            f"{l2_s:>6s} | {leaks:5d}"
        )

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(reports, indent=2))
    return reports


# =============================================================================
# 3. Triton Spill & SMEM Hardware Audit (`0` Spills, `SMEM <= 99 KiB`)
# =============================================================================


def audit_expert_normuon_triton_kernels() -> dict[str, Any]:
    """Inspect every compiled `BatchedExpertNorMuon` Triton kernel for `0` spills & `SMEM <= 99 KiB`.

    Walks Triton 3.9+ `device_caches` (and legacy `cache`), invokes `_init_handles()` so `n_spills`
    and `n_regs` are populated, and requires `compiled_entries > 0` for `passed_hw_gate=True`.
    """
    kernels = get_expert_normuon_compiled_kernels()
    entries: list[dict[str, Any]] = []
    max_spills = 0
    max_smem_bytes = 0

    for kname, jitted in sorted(kernels.items()):
        compiled_objs: list[Any] = []
        dev_caches = getattr(jitted, "device_caches", None)
        if isinstance(dev_caches, dict):
            for dev_entry in dev_caches.values():
                sub = dev_entry[0] if isinstance(dev_entry, (tuple, list)) and len(dev_entry) > 0 else dev_entry
                if isinstance(sub, dict):
                    compiled_objs.extend(sub.values())
        legacy_cache = getattr(jitted, "cache", None)
        if not compiled_objs and isinstance(legacy_cache, dict):
            for sub in legacy_cache.values():
                if isinstance(sub, dict):
                    compiled_objs.extend(sub.values())
                else:
                    compiled_objs.append(sub)

        for compiled in compiled_objs:
            init_ok = True
            init_fn = getattr(compiled, "_init_handles", None)
            if callable(init_fn):
                try:
                    init_fn()
                except Exception:
                    init_ok = False
            meta = getattr(compiled, "metadata", None)
            raw_spills = getattr(compiled, "n_spills", getattr(meta, "n_spills", None))
            raw_smem = getattr(meta, "shared", None) if meta is not None else None
            if (not init_ok) or raw_spills is None or raw_smem is None:
                entries.append(
                    {
                        "kernel": kname,
                        "n_spills": None,
                        "n_regs": getattr(compiled, "n_regs", None),
                        "shared_bytes": None,
                        "shared_kib": None,
                        "measurement_error": True,
                    }
                )
                continue
            n_spills = int(raw_spills)
            smem = int(raw_smem)
            n_regs = int(getattr(compiled, "n_regs", 0) or 0)
            max_spills = max(max_spills, n_spills)
            max_smem_bytes = max(max_smem_bytes, smem)
            entries.append(
                {
                    "kernel": kname,
                    "n_spills": n_spills,
                    "n_regs": n_regs,
                    "shared_bytes": smem,
                    "shared_kib": round(smem / 1024.0, 2),
                    "measurement_error": False,
                }
            )
    any_err = any(e.get("measurement_error", False) for e in entries)
    return {
        "compiled_entries": len(entries),
        "max_spills": max_spills,
        "max_smem_kib": round(max_smem_bytes / 1024.0, 2),
        "passed_hw_gate": (len(entries) > 0) and (not any_err) and (max_spills == 0) and (max_smem_bytes <= 99 * 1024),
        "entries": entries,
    }


def run_bench_opt(
    *,
    device: str = "cuda",
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run `<20s` optimizer scaling benchmark on `554M` (`N'=128`) & `1.02B` (`N'=256`) expert banks."""
    r_554m = benchmark_expert_optimizers(
        num_layers=7, num_experts=512, m=256, n=256, warmup=4, iters=15, device=device, chunk_size=512
    )
    r_1024m = benchmark_expert_optimizers(
        num_layers=7, num_experts=1024, m=256, n=256, warmup=4, iters=15, device=device, chunk_size=512
    )
    r_g8 = benchmark_expert_optimizers(
        num_layers=7, num_experts=1024, m=256, n=128, warmup=4, iters=15, device=device, chunk_size=512
    )
    hw_audit = audit_expert_normuon_triton_kernels()
    payload = {
        "v3_554m_n128": r_554m,
        "a1_1024m_n256": r_1024m,
        "v5_554m_g8_n128": r_g8,
        "triton_hw_audit": hw_audit,
    }
    for tag, res in (("V3 554M (7x512x2x256x256)", r_554m), ("A1 1.02B (7x1024x2x256x256)", r_1024m), ("V5_g8 554M (7x1024x2x256x128)", r_g8)):
        print(f"\n=== {tag} ===")
        for row in res["results"]:
            print(
                f"  {row['name']:36s}: {row['step_ms']:7.3f} ms/step "
                f"(8-GPU ZeRO-1 proj: {row['proj_8gpu_zero1_ms']:6.3f} ms) | "
                f"state={row['state_gib']:.3f} GiB | peak={row['peak_gib']:.3f} GiB | cg={row['cg_captures']}"
            )
    print(
        f"\nTriton HW Audit: entries={hw_audit['compiled_entries']}, "
        f"max_spills={hw_audit['max_spills']}, max_smem={hw_audit['max_smem_kib']:.2f} KiB, "
        f"PASS={hw_audit['passed_hw_gate']}"
    )
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2))
    return payload


# =============================================================================
# 4. Synthetic Smoke & Stage-2 sVOS Training Loop
# =============================================================================


def _compute_horizon_mlp_wd(total_steps: int, *, base_steps: int = 2550, base_wd: float = 0.043) -> float:
    """Gen-9 Horizon-Law `mlp_wd = 109.9 / T` clamped safely for smoke tests."""
    return min(0.25, max(0.005, 109.9 / max(float(total_steps), 100.0)))


def _set_optimizer_lr_scale(opt: HybridMoEVOSOptimizer, scale: float) -> None:
    s = float(scale)
    for g in opt.param_groups:
        g["lr"] = float(g.get("base_lr", g["lr"])) * s


class MoEHexaAveragerAdapter:
    """Self-contained `DualAveragerTracker`-compatible wrapper around `HexaPowerEMASWA` (`ema + swa + blend`)."""

    def __init__(
        self,
        hexa: Any,
        *,
        blend_pair: tuple[str, str, float] = ("ema_0.030", "swa_95", 0.5),
    ) -> None:
        self.hexa = hexa
        self.blend_a = str(blend_pair[0])
        self.blend_b = str(blend_pair[1])
        self.blend_alpha = float(blend_pair[2])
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


def run_smoke_test(
    arm_name: str,
    *,
    opt_mode: str = "expert_normuon",
    device: str = "cuda",
    steps: int = 4,
    img_size: int = 128,
    num_frames: int = 4,
    batch_size: int = 1,
    expert_momentum_bf16: bool = False,
    norm_affine: bool | None = None,
    bias_mode: str | None = None,
    bias_rate: float | None = None,
) -> dict[str, Any]:
    """Run an end-to-end multi-step training smoke verifying loss, grads, routing, & bias updates."""
    spec = _apply_arm_overrides(
        resolve_video_moe_arm(arm_name),
        norm_affine=norm_affine,
        bias_mode=bias_mode,
        bias_rate=bias_rate,
    )
    dev = torch.device(device)
    torch.manual_seed(42)

    model, patch_info = build_corrgdn2_128m_moe_model(
        spec,
        img_size=img_size,
        device=dev,
        use_ptr_dist_bank=False,
        expert_backend="reference" if dev.type == "cpu" else "auto",
    )
    if dev.type == "cuda" and hasattr(model, "enable_channels_last_conv"):
        model.enable_channels_last_conv()
    audit = audit_moe_model_and_partition(model, spec, check_spec_budget=True)

    opt = create_moe_vos_optimizer(
        model,
        expert_opt_mode=opt_mode,
        mlp_wd=_compute_horizon_mlp_wd(max(steps, 1000)),
        expert_momentum_dtype=torch.bfloat16 if expert_momentum_bf16 else torch.float32,
        expert_use_cudagraph=(dev.type == "cuda"),
    )

    model.train()
    losses: list[float] = []
    aux_losses: list[float] = []
    step_ms_list: list[float] = []
    fg_bg_stats: dict[str, float] | None = None

    use_amp = dev.type == "cuda"
    for st in range(1, steps + 1):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        frames = torch.randn(batch_size, num_frames, 3, img_size, img_size, device=dev)
        prompt = torch.zeros(batch_size, 1, img_size, img_size, device=dev)
        prompt[:, :, img_size // 4 : (3 * img_size) // 4, img_size // 4 : (3 * img_size) // 4] = 1.0
        target = prompt.unsqueeze(1).expand(batch_size, num_frames, 1, img_size, img_size).contiguous()

        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(frames, prompt)
            logits = out["mask_logits"] if isinstance(out, dict) else out
            task_loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), target.float())
            moe_aux = collect_moe_aux_loss(model, device=dev)
            loss = task_loss + moe_aux

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at smoke step {st}: task={task_loss.item()}, aux={moe_aux.item()}")
        loss.backward()

        # Verify gradients flow to expert banks and routers
        if st == 1 and opt.moe_partition.expert_bank_params:
            has_exp_grad = any(
                s.param.grad is not None and float(s.param.grad.abs().max().item()) > 0.0
                for s in opt.moe_partition.expert_bank_params
            )
            has_rtr_grad = any(
                p.grad is not None and float(p.grad.abs().max().item()) > 0.0
                for _, p in opt.moe_partition.moe_router_params
            )
            if not has_exp_grad:
                raise AssertionError("Zero gradient reached 3D expert banks!")
            if not has_rtr_grad:
                raise AssertionError("Zero gradient reached MoE routers!")

        opt.update_expert_load_counts(model)
        opt.step()
        update_all_moe_biases(model, ddp_all_reduce=False)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        step_ms_list.append((time.perf_counter() - t0) * 1000.0)
        losses.append(float(loss.item()))
        aux_losses.append(float(moe_aux.item()))

        if st == steps and spec.num_zero_experts > 0:
            fg_bg_stats = compute_fg_vs_bg_zero_expert_stats(model, target)

    routing_stats = collect_moe_routing_stats(model)

    # Also test A3 eval-only hooks cleanly on A1 (or any GMoE-FS arm)
    a3_eval_check: dict[str, Any] | None = None
    if spec.frame_subset_m is not None:
        model.eval()
        a3_eval_check = {}
        frames_e = torch.randn(1, num_frames, 3, img_size, img_size, device=dev)
        prompt_e = torch.zeros(1, 1, img_size, img_size, device=dev)
        prompt_e[:, :, img_size // 4 : img_size // 2, img_size // 4 : img_size // 2] = 1.0
        for k_sticky in (1, 4):
            set_a3_eval_mode(model, sticky_subset_k=k_sticky, sticky_hysteresis=0.05 if k_sticky > 1 else 0.0)
            with torch.no_grad(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                _ = model(frames_e, prompt_e)
            rs_k = collect_moe_routing_stats(model)
            a3_eval_check[f"sticky_k{k_sticky}"] = {
                "mean_subset_miss_rate": rs_k["mean_subset_miss_rate"],
                "mean_max_vio": rs_k["mean_max_vio"],
            }
        set_a3_eval_mode(model, sticky_subset_k=1, sticky_hysteresis=0.0, eval_static_patch_tau=0.0)

    del opt, model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": spec.name,
        "opt_mode": opt_mode,
        "device": str(dev),
        "steps": steps,
        "losses": [round(x, 5) for x in losses],
        "aux_losses": [round(x, 6) for x in aux_losses],
        "median_step_ms": round(statistics.median(step_ms_list), 2),
        "routing_stats": routing_stats,
        "fg_bg_zero_stats": fg_bg_stats,
        "a3_eval_check": a3_eval_check,
        "audit": audit,
        "patch_info": patch_info,
    }


def run_stage2_svos_train(
    arm_name: str,
    *,
    opt_mode: str = "expert_normuon",
    device: str = "cuda",
    budget_s: float = 180.0,
    max_steps: int | None = None,
    seed: int = 42,
    use_ptr_dist_bank: bool | None = None,
    expert_momentum_bf16: bool = True,
    expert_load_damping_power: float = 0.0,
    norm_affine: bool | None = None,
    bias_mode: str | None = None,
    bias_rate: float | None = None,
    prewarm_steps: int = 2,
    a3_eval_sticky_ks: tuple[int, ...] = (1, 4, 8),
    a3_eval_static_taus: tuple[float, ...] = (0.0,),
    run_eval_v3: bool = True,
    run_t16: bool = True,
    out_dir: Path = DEFAULT_SHM_DIR,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Full iso-time Stage-2 `CorrGDN2-128M` sVOS training & Dual-Val / Eval-v3 / T=16 / A3 evaluation.

    All temporary state & outputs stay strictly under `/dev/shm/moe_2611_36205/` (`try/finally` cleanup).
    """
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise RuntimeError(
            "run_stage2_svos_train is currently single-GPU only (WORLD_SIZE > 1 rejected until full DDP "
            "loader/all-reduce wiring is enabled)."
        )
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"run_stage2_svos_train requires a CUDA device, got device={device!r}.")
    from second_opt.vos.data import DistributedVOSLoader, VOSMemmapDataset
    from second_opt.vos.train_vos import VOSLoss

    from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import VOSLossGen9V2
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import build_gen9_hexa_ema_swa
    from gb300_frontier_archs.gen8a_frontier.gen8b_r14_horizon_runner import GEN8B_BASE_AUG
    from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import R14VOSBatchPrefetcher
    from gb300_frontier_archs.gen9_frontier.eval_v3_and_recipe_cure import evaluate_gen9_eval_v3_manifest
    try:
        from gb300_frontier_archs.gen9_frontier.arch_pillars import (
            patch_siren_640_coord_step,
            unpatch_siren_640_coord_step,
        )
    except Exception:
        patch_siren_640_coord_step = None  # type: ignore[assignment]
        unpatch_siren_640_coord_step = None  # type: ignore[assignment]
    from gb300_frontier_archs.synthetic_t16.evaluator import evaluate_long_horizon_t16
    from gb300_frontier_archs.transfer_ablations.dual_val import (
        DEFAULT_CUSTOM_VAL_MANIFEST,
        DEFAULT_PRIMARY_VAL_MANIFEST,
        CachedVOSValSplit,
        evaluate_full_dual_val,
    )
    from gb300_frontier_archs.transfer_ablations.recipes import DEFAULT_TRAIN_MANIFEST
    from gb300_frontier_archs.transfer_ablations.schedules import SCHEDULE_PRESETS, compute_lr_scale

    spec = _apply_arm_overrides(
        resolve_video_moe_arm(arm_name),
        norm_affine=norm_affine,
        bias_mode=bias_mode,
        bias_rate=bias_rate,
    )
    ptr_flag = spec.use_ptr_dist_bank if use_ptr_dist_bank is None else bool(use_ptr_dist_bank)

    run_ts = int(time.time())
    run_scratch = out_dir / f"tmp_{spec.short}_{opt_mode}_s{seed}_{run_ts}"
    run_scratch.mkdir(parents=True, exist_ok=True)
    prefetcher = None

    try:
        # #1100 [P0]: Build & strictly quarantine train_ds BEFORE creating loader/prefetcher (drops all
        # blocklisted eval-overlap clips & sibling edges so they can NEVER enter batches/routers/aux loss!).
        train_ds = VOSMemmapDataset(DEFAULT_TRAIN_MANIFEST, load_siblings=True)
        quarantine_info = quarantine_vos_train_dataset(train_ds, manifest_path=DEFAULT_TRAIN_MANIFEST)

        est_total_steps = max_steps if max_steps is not None else max(100, int(round(budget_s / 0.145)))
        mlp_wd = _compute_horizon_mlp_wd(est_total_steps)
        base_criterion = VOSLoss(loss_version="v2")
        criterion = VOSLossGen9V2(base_criterion, device=dev).to(dev)
        sched_cfg = SCHEDULE_PRESETS.get("cos_wsd_30_d2z", next(iter(SCHEDULE_PRESETS.values())))

        def _build_fresh_train_state() -> tuple[nn.Module, dict[str, Any], dict[str, Any], HybridMoEVOSOptimizer, FusedGPUZClip, Any]:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            m, p_info = build_corrgdn2_128m_moe_model(
                spec,
                img_size=512,
                device=dev,
                use_ptr_dist_bank=ptr_flag,
                expert_backend="auto",
            )
            # #1075/#1076: Eliminate ~5.1 ms/step NCHW<->NHWC conv transposes in stems/decoders/corr subtrees!
            if hasattr(m, "enable_channels_last_conv"):
                m.enable_channels_last_conv()
            aud = audit_moe_model_and_partition(m, spec, check_spec_budget=(not ptr_flag))
            o = create_moe_vos_optimizer(
                m,
                expert_opt_mode=opt_mode,
                mlp_wd=mlp_wd,
                expert_momentum_dtype=torch.bfloat16 if expert_momentum_bf16 else torch.float32,
                expert_load_damping_power=expert_load_damping_power,
                expert_use_cudagraph=True,
            )
            o.set_profile_timings(False)
            # Note: apply_scale=True on FusedGPUZClip when expert_opt is standard AdamW (doesn't read clip_scale_ptr);
            # zero-sync fused clip_scale_ptr when expert_opt is BatchedExpertNorMuon!
            use_ptr = isinstance(o.expert_opt, BatchedExpertNorMuon) or o.expert_opt is None
            zc = FusedGPUZClip(
                dev,
                zmax=2.5,
                max_norm=1.0,
                apply_scale=(not use_ptr),
                guard_nonfinite=True,
            )
            if use_ptr:
                # #903 [P1] #2: Bind clip_scale on BOTH base_opt (via helper) AND expert_opt (via hybrid setter)!
                attach_clip_scale_to_optimizer(o.base_opt, zc)
                o.set_fused_clip_scale(zc.clip_scale)
            em = build_gen9_hexa_ema_swa(m, preset="gen9_cd10")
            return m, p_info, aud, o, zc, em

        # #1100 [P1] #1: Prewarm Triton JIT / autotune / cuDNN kernels on disposable state BEFORE starting
        # the 180s iso-time clock, then rebuild clean identical-seed model/opt/zclip/ema/loader!
        # #1100/#1147 [P1] #1: Disposable prewarm inside its own lexical scope so ZERO warmup locals
        # (`w_out`, `w_tloss`, `w_loss`, autograd graph, or warmup params/grads) can leak into the 180s run!
        if int(prewarm_steps) > 0:
            def _run_disposable_prewarm() -> None:
                w_model, _, _, w_opt, w_zclip, w_ema = _build_fresh_train_state()
                w_model.train()
                syn_frames = torch.randn(4, 8, 3, 512, 512, device=dev, dtype=torch.bfloat16)
                syn_prompt = torch.zeros(4, 1, 512, 512, device=dev, dtype=torch.float32)
                syn_prompt[:, :, 128:384, 128:384] = 1.0
                syn_target = syn_prompt.unsqueeze(1).expand(4, 8, 1, 512, 512).contiguous()
                syn_ignore = torch.zeros(4, 8, 1, 512, 512, device=dev, dtype=torch.bool)
                for w_st in range(1, int(prewarm_steps) + 1):
                    w_opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        w_out = w_model(syn_frames, syn_prompt, return_aux=True)
                        w_tloss, _ = criterion(
                            w_out["mask_logits"],
                            syn_target,
                            occ_logits=w_out.get("occ_logits"),
                            aux_mask_logits=w_out.get("aux_mask_logits"),
                            # #1147 [P2]: Exercise BOTH ignore_pixel_mask=bool (step 1) & None (step 2)
                            # so `g9_flicker_fwd_r3_ig1` also prewarms before `t_start`!
                            ignore_pixel_mask=(syn_ignore if w_st == 1 else None),
                            return_metrics=False,
                        )
                        w_loss = w_tloss + collect_moe_aux_loss(w_model, device=dev)
                    w_loss.backward()
                    _ = w_zclip.clip(w_model.parameters())
                    w_opt.update_expert_load_counts(w_model)
                    _ = w_opt.step_async(ema=w_ema, ema_step=w_st, ema_progress=0.0)()
                    update_all_moe_biases(w_model, ddp_all_reduce=False)
                torch.cuda.synchronize(dev)

            _run_disposable_prewarm()
            gc.collect()
            torch.cuda.empty_cache()

        model, patch_info, audit, opt, zclip, ema = _build_fresh_train_state()
        train_loader = DistributedVOSLoader(train_ds, batch_size=4, rank=0, world_size=1, seed=seed)
        prefetcher = R14VOSBatchPrefetcher(
            train_loader,
            dev,
            **dict(GEN8B_BASE_AUG),
        )

        model.train()
        torch.cuda.synchronize(dev)
        t_start = time.perf_counter()
        step = 0
        skipped_nonfinite = 0
        consec_nonfinite = 0
        step_times_ms: list[float] = []
        last_fg_bg: dict[str, float] | None = None
        last_target_masks: torch.Tensor | None = None
        last_token_zero_fracs: list[torch.Tensor | None] | None = None
        sched_grid = 1000

        while True:
            elapsed = time.perf_counter() - t_start
            if max_steps is not None and step >= max_steps:
                break
            if max_steps is None and elapsed >= budget_s:
                break

            next_step = step + 1
            if max_steps is not None:
                progress = min(1.0, next_step / max(max_steps, 1))
                lr_sc = compute_lr_scale(sched_cfg, min(next_step, max_steps), max_steps)
            else:
                # #909 [P1] #6 & #988 [P2]: Continuous wall-clock progress schedule (no sub-second clamp to 1.0)!
                progress = min(1.0, elapsed / max(float(budget_s), 1e-6))
                sched_step = 1 + int(round(progress * (sched_grid - 1)))
                lr_sc = compute_lr_scale(sched_cfg, sched_step, sched_grid)
            _set_optimizer_lr_scale(opt, lr_sc)

            batch = prefetcher.next_batch()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # #909 [P1] #3: Pass return_aux=True + aux_mask_logits so VOSLoss v2 aux_weight=0.4 is active!
                out = model(batch.frames, batch.prompt_mask, return_aux=True)
                task_loss, _loss_metrics = criterion(
                    out["mask_logits"],
                    batch.target_masks,
                    occ_logits=out.get("occ_logits"),
                    aux_mask_logits=out.get("aux_mask_logits"),
                    ignore_pixel_mask=batch.ignore_pixel_mask,
                    distractor_mask=batch.distractor_mask,
                    valid_frame_mask=batch.valid_frame_mask,
                    sample_weights=batch.sample_weights,
                    return_metrics=False,
                )
                moe_aux = collect_moe_aux_loss(model, device=dev)
                total_loss = task_loss + moe_aux

            total_loss.backward()
            grad_norm = zclip.clip(model.parameters())
            # #909 [P1] #4: Skip optimizer/EMA/bias completely on nonfinite grad norm!
            if not torch.isfinite(grad_norm):
                skipped_nonfinite += 1
                consec_nonfinite += 1
                clear_all_moe_pending_counts(model)
                opt.zero_grad(set_to_none=True)
                if consec_nonfinite > 5:
                    raise FloatingPointError(
                        f"Aborting after {consec_nonfinite} consecutive nonfinite global gradient norms"
                    )
                continue
            consec_nonfinite = 0
            step = next_step
            opt.update_expert_load_counts(model)
            resolve = opt.step_async(ema=ema, ema_step=step, ema_progress=progress)
            _ = resolve()
            update_all_moe_biases(model, ddp_all_reduce=False)
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)
            if spec.num_zero_experts > 0:
                # Retain GPU tensor refs ONLY (0 D2H syncs inside the timed 180s loop, #1100 [P1] #1;
                # snapshot detached `last_token_zero_frac` on finite steps ONLY, #1134/#1147 [P2]!)
                last_target_masks = batch.target_masks
                last_token_zero_fracs = [
                    (tz.detach() if isinstance(tz, torch.Tensor) else None)
                    for _bi, moe_m in iter_moe_ffn_modules(model)
                    for tz in (getattr(moe_m, "last_token_zero_frac", None),)
                ]

        torch.cuda.synchronize(dev)
        train_wall_s = time.perf_counter() - t_start
        if spec.num_zero_experts > 0 and last_target_masks is not None:
            last_fg_bg = compute_fg_vs_bg_zero_expert_stats(
                model, last_target_masks, token_zero_fracs=last_token_zero_fracs
            )
        routing_stats = collect_moe_routing_stats(model)

        # Dual-Val evaluation on live weights + ALL Hexa EMA/SWA/blend shadows (#909 [P1] #7)
        pri_val = CachedVOSValSplit(DEFAULT_PRIMARY_VAL_MANIFEST, batch_size=16)
        cust_val = CachedVOSValSplit(DEFAULT_CUSTOM_VAL_MANIFEST, batch_size=16)
        averagers = MoEHexaAveragerAdapter(ema)
        model.eval()
        eval_res = evaluate_full_dual_val(
            model,
            criterion=criterion,
            primary_split=pri_val,
            custom_split=cust_val,
            averagers=averagers,
            device=dev,
        )

        # #984 [P1]: Swap in best Hexa EMA/SWA/blend shadow (`best_pri_tag`/`best_cust_tag`) for Eval-v3 & T=16,
        # and apply reversible 640^2 SIREN coord_step patch strictly around Eval-v3 MS640!
        headline = eval_res.get("headline") or {}
        best_pri_tag = str(headline.get("best_pri_hmm_tag", "live"))
        best_cust_tag = str(headline.get("best_cust_raw_tag", "live"))
        active_tags = set(averagers.active_tags())

        def _run_with_tag(tag: str, fn: Any) -> Any:
            if tag != "live" and tag in active_tags:
                with averagers.swap_in_tag(tag) as swapped:
                    if swapped:
                        return fn()
            return fn()

        # Eval-v3 & Long-Horizon T=16 evaluation (#909 [P1] #7, #984 [P1])
        eval_v3_res: dict[str, Any] | None = None
        if run_eval_v3:
            siren_patched = False
            if patch_siren_640_coord_step is not None:
                patch_siren_640_coord_step(model)
                siren_patched = True
            try:
                eval_v3_res = {
                    "best_pri_tag": best_pri_tag,
                    "best_cust_tag": best_cust_tag,
                    "primary": _run_with_tag(
                        best_pri_tag,
                        lambda: evaluate_gen9_eval_v3_manifest(
                            model,
                            DEFAULT_PRIMARY_VAL_MANIFEST,
                            device=dev,
                            eval_v3_ms640_tta=bool(siren_patched),
                        ),
                    ),
                    "custom": _run_with_tag(
                        best_cust_tag,
                        lambda: evaluate_gen9_eval_v3_manifest(
                            model,
                            DEFAULT_CUSTOM_VAL_MANIFEST,
                            device=dev,
                            eval_v3_ms640_tta=bool(siren_patched),
                        ),
                    ),
                }
            finally:
                if siren_patched and unpatch_siren_640_coord_step is not None:
                    unpatch_siren_640_coord_step(model)

        t16_res: dict[str, Any] | None = None
        if run_t16:
            t16_res = _run_with_tag(
                best_pri_tag,
                lambda: evaluate_long_horizon_t16(model, pri_val, device=dev),
            )

        # Optional A3 eval-only sticky-subset & static-patch reuse sweep on A1 checkpoint (passing averagers!)
        a3_results: dict[str, Any] = {}
        if spec.frame_subset_m is not None:
            for k_st in a3_eval_sticky_ks:
                for tau in a3_eval_static_taus:
                    set_a3_eval_mode(
                        model,
                        sticky_subset_k=k_st,
                        sticky_hysteresis=0.05 if k_st > 1 else 0.0,
                        eval_static_patch_tau=tau,
                    )
                    tag = f"K{k_st}_tau{tau:g}"
                    a3_eval = evaluate_full_dual_val(
                        model,
                        criterion=criterion,
                        primary_split=pri_val,
                        custom_split=cust_val,
                        averagers=averagers,
                        device=dev,
                    )
                    a3_results[tag] = {
                        "dual_val": a3_eval,
                        "last_custom_batch_routing": collect_moe_routing_stats(model),
                    }
            set_a3_eval_mode(model, sticky_subset_k=1, sticky_hysteresis=0.0, eval_static_patch_tau=0.0)

        result = {
            "arm": spec.name,
            "short": spec.short,
            "opt_mode": opt_mode,
            "bias_mode": spec.bias_mode,
            "bias_rate": spec.bias_rate,
            "seed": seed,
            "use_ptr_dist_bank": ptr_flag,
            "leak_quarantine": quarantine_info,
            "steps": step,
            "skipped_nonfinite_steps": skipped_nonfinite,
            "train_wall_s": round(train_wall_s, 2),
            "median_step_ms": round(statistics.median(step_times_ms), 2) if step_times_ms else 0.0,
            "audit": audit,
            "patch_info": patch_info,
            "routing_stats": routing_stats,
            "fg_bg_zero_stats": last_fg_bg,
            "dual_val": eval_res,
            "eval_v3": eval_v3_res,
            "t16_eval": t16_res,
            "a3_eval": a3_results,
            "triton_hw_audit": audit_expert_normuon_triton_kernels(),
        }
        if out_json is not None:
            out_file = out_json
            out_file.parent.mkdir(parents=True, exist_ok=True)
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
            horizon_tag = f"{max_steps}st" if max_steps is not None else f"{budget_s:g}s"
            out_file = out_dir / f"result_{spec.short}_{opt_mode}_{horizon_tag}_s{seed}_{run_ts}.json"
        out_file.write_text(json.dumps(result, indent=2, default=str))
        return result
    finally:
        if prefetcher is not None and hasattr(prefetcher, "close"):
            prefetcher.close()
        shutil.rmtree(run_scratch, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# =============================================================================
# 5. CLI Entrypoint
# =============================================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-2 sVOS CorrGDN2-128M Iso-Active MoE Runner")
    p.add_argument(
        "--arm",
        type=str,
        default="all",
        help="Arm name (V0, V1, V2, V2b, V3, V3_n256, A1, A2, V5_g8, or 'all' for --dry-run).",
    )
    p.add_argument(
        "--opt-mode",
        type=str,
        default="expert_normuon",
        choices=("expert_normuon", "expert_adamw", "cautious_adamw"),
    )
    p.add_argument("--dry-run", action="store_true", help="$0 meta-device param + #831 partition + roofline audit.")
    p.add_argument("--bench-opt", action="store_true", help="Short <20s GPU expert optimizer scaling micro-benchmark.")
    p.add_argument("--smoke", action="store_true", help="4-step end-to-end training & routing smoke test.")
    p.add_argument("--train", action="store_true", help="Run Stage-2 sVOS iso-time training + Dual-Val + A3 eval.")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--budget-s", type=float, default=180.0)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--smoke-steps", type=int, default=4)
    p.add_argument("--smoke-img-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use-ptr-dist-bank", action="store_true", default=None, help="Enable PtrBank (+0.045M) on --train.")
    p.add_argument(
        "--expert-momentum-bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Store BatchedExpertNorMuon momentum in BF16 (default True; pass --no-expert-momentum-bf16 for FP32).",
    )
    p.add_argument(
        "--norm-affine",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable learnable inner/latent RMSNorm gain (default False per #1009 to lock z̃_g RMS at sqrt(G)).",
    )
    p.add_argument(
        "--bias-mode",
        type=str,
        default="sign",
        choices=VALID_BIAS_MODES,
        help="Loss-free bias controller: 'sign' (DeepSeek-V3 default) or 'prop' (LongCat-Flash arXiv:2509.01322 #1098).",
    )
    p.add_argument(
        "--bias-rate",
        type=float,
        default=None,
        help="Override loss-free bias update rate (defaults to spec u for 'sign', 0.01 for 'prop').",
    )
    p.add_argument("--prewarm-steps", type=int, default=2, help="Disposable prewarm steps before iso-time clock.")
    p.add_argument("--expert-load-damping", type=float, default=0.0)
    p.add_argument("--a3-eval-sticky-k", type=str, default="1,4,8")
    p.add_argument("--a3-eval-static-tau", type=str, default="0.0")
    p.add_argument("--skip-eval-v3", action="store_true")
    p.add_argument("--skip-t16", action="store_true")
    p.add_argument("--out-json", type=str, default="")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_json = Path(args.out_json) if args.out_json else None

    if args.dry_run:
        arms = list(VIDEO_MOE_ARMS.keys()) if args.arm.lower() == "all" else [a.strip() for a in args.arm.split(",")]
        run_dry_run_audit(
            arms,
            norm_affine=args.norm_affine,
            bias_mode=args.bias_mode,
            bias_rate=args.bias_rate,
            out_json=out_json,
        )
        return

    if args.bench_opt:
        run_bench_opt(device=args.device, out_json=out_json)
        return

    if args.smoke:
        arm_one = "A1" if args.arm.lower() == "all" else args.arm
        res = run_smoke_test(
            arm_one,
            opt_mode=args.opt_mode,
            device=args.device,
            steps=args.smoke_steps,
            img_size=args.smoke_img_size,
            expert_momentum_bf16=args.expert_momentum_bf16,
            norm_affine=args.norm_affine,
            bias_mode=args.bias_mode,
            bias_rate=args.bias_rate,
        )
        print(json.dumps(res, indent=2, default=str))
        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(res, indent=2, default=str))
        return

    if args.train:
        if args.arm.lower() == "all":
            raise ValueError("--train requires a single specific --arm (e.g. V0, V3, A1, A2).")
        if torch.device(args.device).type != "cuda":
            raise ValueError(f"--train currently requires a CUDA device, got --device {args.device!r}.")
        sticky_ks = tuple(int(x) for x in args.a3_eval_sticky_k.split(",") if x.strip())
        static_taus = tuple(float(x) for x in args.a3_eval_static_tau.split(",") if x.strip())
        res = run_stage2_svos_train(
            args.arm,
            opt_mode=args.opt_mode,
            device=args.device,
            budget_s=args.budget_s,
            max_steps=args.max_steps,
            seed=args.seed,
            use_ptr_dist_bank=args.use_ptr_dist_bank,
            expert_momentum_bf16=args.expert_momentum_bf16,
            expert_load_damping_power=args.expert_load_damping,
            norm_affine=args.norm_affine,
            bias_mode=args.bias_mode,
            bias_rate=args.bias_rate,
            prewarm_steps=args.prewarm_steps,
            a3_eval_sticky_ks=sticky_ks,
            a3_eval_static_taus=static_taus,
            run_eval_v3=(not args.skip_eval_v3),
            run_t16=(not args.skip_t16),
            out_json=out_json,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "dual_val"}, indent=2, default=str))
        return

    # Default to dry-run if no mode flag was specified
    arms = list(VIDEO_MOE_ARMS.keys()) if args.arm.lower() == "all" else [a.strip() for a in args.arm.split(",")]
    run_dry_run_audit(
        arms,
        norm_affine=args.norm_affine,
        bias_mode=args.bias_mode,
        bias_rate=args.bias_rate,
        out_json=out_json,
    )


if __name__ == "__main__":
    main()
