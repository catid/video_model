#!/usr/bin/env python3
"""Track 2 Wave 4A: `yaad_arm7_s10_nvfp4_cudnn_fp8_t16` Runner (`#318`).

Combines our #1 Fast-Weight Memory architecture **`CorrYaad-ETTT` (`corryaad_ettt_2048_l8`)** with:
  1. **`S10` Pure Lossless (`7285e23` + `bba28c3`):** `patch_stem_decoder_lossless_wave5` (`17/17`
     original `nn.GroupNorm` intact, `0` `RMSNorm2D`, fused Triton `SobelBoundaryConvexUpsample2x`,
     zero-cat `fuse_s4`/`fuse_s2`, zero-copy `p4` slice-add) + `enable_syrk_ns_wave3(mode="auto")`;
  2. **`FusedAsymKV(min_hw=24)` + Blackwell `NVFP4[0..6]` (`min_m=10000`, RHT+SR) + `4x` Native
     `cuDNN 9.26` FP8 SDPA (`T=8 (8200,2824)` & `T=16 (16392,4872)`) + Step-90% BF16 Cooldown:**
     - `2x` `'H'` blocks (`[0, 4]`): `FusedNorm2NVFP4HybridBlock`,
     - `2x` `'Y'` blocks (`[1, 5]`): `VOSYaadBlock` with `NVFP4ReLU2MLP` + zero-pass fused
       `Add+RMSNorm+NVFP4` inside `YaadCUDAGraph`,
     - `3x` `'A'` blocks (`[2, 3, 6]`): `_FusedAsymKVNorm2NVFP4HybridBlock` MRO + `cuDNN 9.26` FP8 SDPA,
     - `1x` `'A'` block (`[7]`): `FusedAsymKVHybridBlock` (MXFP8) + `cuDNN 9.26` FP8 SDPA;
  3. **Unified `T=8 + T=16` `fwd_interleave50` (`r7_4stage_15_25_45_15_fwd_interleave50`) +
     `YaadCUDAGraph(max_cached_stages=2)` + `vos_loss_wave3(max_graph_entries=4)`** + `R7-3A` smooth
     visibility TF + `paired` EMA/SWA, evaluated on BOTH full `1,883`-track `T=8` Dual-Val AND
     `598`-clip native `T=16` Long-Horizon Stress Eval (`live` + `best_pri_hmm_tag`).

Zero checkpoints saved on `/home` (all transient scratch strictly under `/dev/shm/gb300_tmp`).

Examples:
    # 1. Zero-GPU dry-run leakage, GroupNorm, S10, NVFP4/AsymKV/FP8-SDPA, routing, & geometry audit:
    "$GB300_PYTHON" gb300_frontier_archs/miras_yaad_ettt/yaad_arm7_s10_runner.py --dry-run

    # 2. Fast GPU smoke (~20s under gpu_lock.sh) exercising 256/384/512 T=8<->T=16 + CD + eval:
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/miras_yaad_ettt/yaad_arm7_s10_runner.py --smoke

    # 3. Full 180s iso-time Dual-Val + T=16 Stress Eval run (AFTER @bug-hunter pre-audit!):
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
      "$GB300_PYTHON" gb300_frontier_archs/miras_yaad_ettt/yaad_arm7_s10_runner.py \
      --budget-s 180 --seed 42 \
      --out gb300_frontier_archs/miras_yaad_ettt/results/yaad_arm7_s10_nvfp4_cudnn_fp8_t16.json
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import shutil
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from gb300_speedup_lab.compile_stem.arch_speedups import patch_asymkv_fa3d
from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile, eval_eager_guard
from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _cudnn_fp8_mod
from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import patch_asymkv_fused_mxfp8
from gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe import (
    STATIC_ASYM_KV_LS,
    STATIC_TRAIN_LS,
    clear_cudnn_fp8_sdpa_cache,
    patch_fa3d_cudnn_fp8,
    set_cudnn_fp8_attn_enabled,
)
from gb300_speedup_lab.fp8_trunk.fused_relu2_mxfp8 import patch_vos_mlp_fused_relu2
from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import patch_trunk_fused_rmsnorm_mxfp8
from gb300_speedup_lab.fp8_trunk.nvfp4_fused_rmsnorm import (
    FusedNorm2NVFP4HybridBlock,
    patch_trunk_fused_nvfp4_rmsnorm,
)
from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import NVFP4ReLU2MLP, patch_vos_mlp_nvfp4
from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_hyena_wave3, patch_vos_loss_v2_wave3
from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import patch_stem_decoder_lossless_wave5
from gb300_speedup_lab.opt_ema.opt_wave3_syrk_ns import enable_syrk_ns_wave3
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    apply_annealed_loss_scalars,
    dynamo_compile_count,
    set_cooldown_bf16,
    snapshot_dynamic_caches,
)

from gb300_frontier_archs.deltatok_v5_active.iso_comparison import (
    _build_train_prefetcher,
    _ensure_clean_shm_tmp,
    _extract_tiny_object_summary,
)
from gb300_frontier_archs.deltatok_v5_active.ultimate_s9_showdown import (
    _count_norm_types,
    _upgrade_asymkv_nvfp4_blocks,
)
from gb300_frontier_archs.miras_yaad_ettt import (
    audit_yaad_param_routing,
    build_corryaad_ettt_2048_l8,
    build_corryaad_training_stack,
    compile_yaad_inner_steps,
    convert_corryaad_trunk_to_fp8,
)
from gb300_frontier_archs.miras_yaad_ettt.yaad_cudagraph import (
    clear_corryaad_graphs,
    get_corryaad_cudagraph_stats,
    patch_corryaad_cudagraph,
)
from gb300_frontier_archs.synthetic_t16.curriculum import (
    HORIZON_PRESETS,
    HorizonCurriculum,
    SyntheticT16BatchAdapter,
    build_model_forward_kwargs,
    compute_calibrated_steps_multistage,
)
from gb300_frontier_archs.synthetic_t16.evaluator import evaluate_long_horizon_t16
from gb300_frontier_archs.synthetic_t16.generator import verify_zero_eval_leakage
from gb300_frontier_archs.transfer_ablations.dual_val import (
    DEFAULT_CUSTOM_VAL_MANIFEST,
    DEFAULT_PRIMARY_VAL_MANIFEST,
    CachedVOSValSplit,
    evaluate_full_dual_val,
)
from gb300_frontier_archs.transfer_ablations.recipes import (
    DEFAULT_TRAIN_MANIFEST,
    R6_STAR_BASE_AUG,
    audit_model_compliance,
)
from gb300_frontier_archs.transfer_ablations.schedules import (
    SCHEDULE_PRESETS,
    compute_lr_scale,
)

YAAD_ARM7_NAME = "yaad_arm7_s10_nvfp4_cudnn_fp8_t16"
YAAD_ARM7_CURRICULUM_NAME = "r7_4stage_15_25_45_15_fwd_interleave50"
YAAD_ARM7_SCHEDULE_NAME = "cos_wsd_30_d2z"
YAAD_ARM7_VIS_TF_FRAC = 0.25
YAAD_ARM7_VIS_TF_ALPHA_MAX = 0.70
YAAD_ARM7_NVFP4_MIN_M = 10000
YAAD_ARM7_ASYMKV_MIN_HW = 24
DEFAULT_YAAD_ARM7_TMP_DIR = "/dev/shm/gb300_tmp/yaad_arm7_s10"


def _cleanup_yaad_arm7_graphs(
    raw_model: nn.Module,
    criterion: Any | None = None,
    *,
    clear_fp8_sdpa: bool = True,
) -> None:
    clear_corryaad_graphs(raw_model)
    if criterion is not None and hasattr(criterion, "clear_graphs") and callable(criterion.clear_graphs):
        criterion.clear_graphs()
    if clear_fp8_sdpa:
        clear_cudnn_fp8_sdpa_cache()


def build_yaad_arm7_stack(
    *,
    total_steps: int,
    device: torch.device | str = "cuda",
    seed: int = 42,
    use_cudagraph: bool = True,
    trunk_cg_max_stages: int = 2,
    loss_cg_max_entries: int = 4,
    fp8_enabled: bool = True,
) -> dict[str, Any]:
    """Build full `CorrYaad-ETTT` + `S10` + `FusedAsymKV(min_hw=24)` + `NVFP4[0..6]` + `4x cuDNN FP8 SDPA` stack."""
    dev = torch.device(device)
    curriculum: HorizonCurriculum = HORIZON_PRESETS[YAAD_ARM7_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[YAAD_ARM7_SCHEDULE_NAME]
    curriculum.validate_with_schedule(sched)
    geom = curriculum.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    stack = build_corryaad_training_stack(
        total_steps=int(total_steps),
        batch_size=4,
        t_len=8,
        device=dev,
        seed=int(seed),
        use_s7_lossless=True,
        use_rmsnorm2d_stem_decoder=False,
        use_asymkv_fa3d=True,
        fp8_enabled=bool(fp8_enabled),
        channels_last_2d=True,
        attn_lr=0.03,
        attn_wd=0.008,
        aux_lr=0.00135,
        embed_wd=0.0,
        mlp_lr=1.05e-3,
        mlp_wd=0.043,
        aux_conv_lr=1.0e-3,
        aux_conv_wd=0.03,
        aux_corr_lr_scale=0.5,
        nesterov_alpha=0.10,
        schedule_name=YAAD_ARM7_SCHEDULE_NAME,
        progres_name="three_stage_safe",
        averager_mode="paired",
        hyena_backend=("triton" if dev.type == "cuda" else "pytorch"),
        grad_checkpoint=False,
        compile_regions=False,
    )
    raw_model = stack["raw_model"]
    optimizer = stack["optimizer"]
    pre_param_ids = [id(p) for p in raw_model.parameters()]

    # 1. S10 Pure Lossless Stem/Decoder (17/17 original GroupNorm intact, 0 RMSNorm2D!)
    s10_rep = patch_stem_decoder_lossless_wave5(raw_model, apply_fused_gn_gelu=True)
    norm_counts = _count_norm_types(raw_model)
    if norm_counts["groupnorm_count"] != 17 or norm_counts["rmsnorm2d_count"] != 0:
        raise RuntimeError(f"GroupNorm-intact guardrail violated: {norm_counts}")

    # 2. S10 Wave 5B Optimizer (`opt_wave3_syrk_ns` exact BF16 2D-TMA SYRK + fused A^2+Poly)
    syrk_rep = enable_syrk_ns_wave3(optimizer, mode="auto")

    # 3. Blackwell NVFP4[0..6] (`min_m=10000`, RHT+SR) across 2H + 2Y + 3A (skip block 7!)
    nvfp4_info = patch_vos_mlp_nvfp4(
        raw_model,
        skip_last_n_blocks=1,
        use_rht=True,
        use_bwd_sr=True,
        min_m=YAAD_ARM7_NVFP4_MIN_M,
        min_dim=512,
    )
    nvfp4_norm2_info = patch_trunk_fused_nvfp4_rmsnorm(raw_model, fuse_norm2=True)

    # 4. FusedAsymKV(min_hw=24) + MRO `_FusedAsymKVNorm2NVFP4HybridBlock` on 3x 'A' blocks[2,3,6]
    asym_info = patch_asymkv_fused_mxfp8(raw_model, min_hw=YAAD_ARM7_ASYMKV_MIN_HW, fuse_norm2=True)
    asym_nvfp4_upgraded = int(_upgrade_asymkv_nvfp4_blocks(raw_model))

    # 5. 4x Native cuDNN 9.26 FP8 SDPA firing on BOTH T=8 (8200, 2824) & T=16 (16392, 4872)
    eff_kv_ls = STATIC_ASYM_KV_LS | frozenset({2824})
    fp8_sdpa_info = patch_fa3d_cudnn_fp8(
        raw_model,
        static_train_ls=STATIC_TRAIN_LS,
        static_kv_ls=eff_kv_ls,
    )

    # 6. Wave 3 Hyena + VOSLoss CUDA Graphs (max_graph_entries=4 for 256/384/512-T8/512-T16)
    hyena_w3 = patch_hyena_wave3(raw_model)
    stack["criterion"] = patch_vos_loss_v2_wave3(
        stack["criterion"],
        lovasz_mode="hist_exact",
        use_cudagraph=(dev.type == "cuda" and bool(use_cudagraph)),
        max_graph_entries=max(1, int(loss_cg_max_entries)),
        device=dev,
    )

    # 7. Strictly LAST: regional compile + Yaad inner steps + YaadCUDAGraph(max_cached_stages=2)
    if dev.type == "cuda":
        stack["model"], stack["criterion"] = apply_regional_compile(
            raw_model,
            stack["criterion"],
            mode="default",
            dynamic=False,
            fullgraph=True,
            compile_gdn2_prologue=False,
            patch_1x1_channels_last=False,
        )
        stack["yaad_inner_compiled"] = compile_yaad_inner_steps(
            raw_model, mode="default", fullgraph=True
        )
        if use_cudagraph:
            stack["yaad_cg_info"] = patch_corryaad_cudagraph(
                raw_model,
                num_warmup_iters=2,
                max_cached_stages=max(2, int(trunk_cg_max_stages)),
                checkpoint_yaad_blocks=False,
            )
        else:
            stack["yaad_cg_info"] = None
    else:
        stack["model"] = raw_model
        stack["yaad_inner_compiled"] = 0
        stack["yaad_cg_info"] = None

    post_param_ids = [id(p) for p in raw_model.parameters()]
    if post_param_ids != pre_param_ids:
        raise RuntimeError("Post-optimizer patching mutated nn.Parameter identities!")

    n_nvfp4 = sum(1 for m in raw_model.modules() if isinstance(m, NVFP4ReLU2MLP))
    n_fused_norm2_nvfp4 = sum(1 for m in raw_model.modules() if isinstance(m, FusedNorm2NVFP4HybridBlock))

    stack["curriculum"] = curriculum
    stack["horizon_geometry"] = geom
    stack["norm_counts"] = norm_counts
    stack["yaad_routing"] = audit_yaad_param_routing(optimizer, raw_model)
    stack["s10_nvfp4_info"] = {
        "stem_decoder_wave5": asdict(s10_rep),
        "opt_wave3_syrk_ns": syrk_rep,
        "nvfp4_mlp": nvfp4_info,
        "nvfp4_block_count": int(n_nvfp4),
        "fused_norm2_nvfp4_hybrid_blocks": int(n_fused_norm2_nvfp4),
        "nvfp4_norm2_upgrade": nvfp4_norm2_info,
        "asymkv_fused_mxfp8": dict(asym_info),
        "asymkv_nvfp4_blocks_upgraded": int(asym_nvfp4_upgraded),
        "cudnn_fp8_sdpa": dict(fp8_sdpa_info),
        "cudnn_fp8_static_kv_ls": sorted(eff_kv_ls),
        "hyena_wave3_patched": int(hyena_w3),
    }
    return stack


def run_yaad_arm7_dry_run_audit(
    *,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
) -> dict[str, Any]:
    """$0.00 / zero-GPU audit of `yaad_arm7_s10_nvfp4_cudnn_fp8_t16` on `meta` device + leakage check."""
    from second_opt.vos.fp8_linear import FP8Config
    from second_opt.vos.models import partition_vos_model

    curr: HorizonCurriculum = HORIZON_PRESETS[YAAD_ARM7_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[YAAD_ARM7_SCHEDULE_NAME]
    curr.validate_with_schedule(sched)
    geom = curr.validate_mxfp8_geometry(patch_size=16, n_prefix=8, fp8_min_m=4096)

    eff_kv_ls = STATIC_ASYM_KV_LS | frozenset({2824})
    asymkv_t_geom = []
    for st in curr.stages:
        hw = st.img_size // 16
        l_q = int(st.t_len) * (hw * hw) + 8
        m_q = int(st.mbs) * l_q
        if hw >= YAAD_ARM7_ASYMKV_MIN_HW:
            l_kv = (hw * hw) + (int(st.t_len) - 1) * ((hw // 2) * (hw // 2)) + 8
        else:
            l_kv = l_q
        m_kv = int(st.mbs) * l_kv
        asymkv_t_geom.append({
            "img_size": int(st.img_size),
            "t_len": int(st.t_len),
            "mbs": int(st.mbs),
            "frac": float(st.frac),
            "use_synth_t16": bool(st.use_synth_t16),
            "synth_interleave_prob": float(st.synth_interleave_prob),
            "L_q": l_q,
            "M_q": m_q,
            "M_q_mod_32": m_q % 32,
            "L_kv": l_kv,
            "M_kv": m_kv,
            "M_kv_mod_32": m_kv % 32,
            "cudnn_fp8_expected": bool(l_q in STATIC_TRAIN_LS and l_kv in eff_kv_ls),
        })

    with torch.device("meta"):
        m = build_corryaad_ettt_2048_l8(t_len=8, img_size=512, hyena_backend="pytorch")
        patch_asymkv_fa3d(m, pool_mode="avg")
        s10_rep = patch_stem_decoder_lossless_wave5(m, apply_fused_gn_gelu=True)
        norm_counts = _count_norm_types(m)
        fp8_conv = convert_corryaad_trunk_to_fp8(
            m,
            FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn"),
        )
        patch_vos_mlp_fused_relu2(m)
        nvfp4_info = patch_vos_mlp_nvfp4(
            m,
            skip_last_n_blocks=1,
            use_rht=True,
            use_bwd_sr=True,
            min_m=YAAD_ARM7_NVFP4_MIN_M,
            min_dim=512,
        )
        patch_trunk_fused_rmsnorm_mxfp8(m, fuse_norm2=True)
        nvfp4_norm2_info = patch_trunk_fused_nvfp4_rmsnorm(m, fuse_norm2=True)
        asym_info = patch_asymkv_fused_mxfp8(m, min_hw=YAAD_ARM7_ASYMKV_MIN_HW, fuse_norm2=True)
        asym_nvfp4_upgraded = int(_upgrade_asymkv_nvfp4_blocks(m))
        fp8_sdpa_info = patch_fa3d_cudnn_fp8(
            m, static_train_ls=STATIC_TRAIN_LS, static_kv_ls=eff_kv_ls
        )
        part = partition_vos_model(m)
        comp = audit_model_compliance(m, part)
        n_nvfp4 = sum(1 for mod in m.modules() if isinstance(mod, NVFP4ReLU2MLP))
        n_fused_norm2_nvfp4 = sum(1 for mod in m.modules() if isinstance(mod, FusedNorm2NVFP4HybridBlock))

    leak_report = verify_zero_eval_leakage(
        train_manifest,
        [primary_val_manifest, custom_val_manifest],
        raise_on_leak=True,
    )
    return {
        "arm": YAAD_ARM7_NAME,
        "model_name": "corryaad_ettt_2048_l8",
        "curriculum": YAAD_ARM7_CURRICULUM_NAME,
        "schedule": YAAD_ARM7_SCHEDULE_NAME,
        "zero_leakage": bool(leak_report["zero_leakage_verified"]),
        "train_clips": int(leak_report.get("train_clips", 0)),
        "norm_counts": norm_counts,
        "stem_decoder_wave5": asdict(s10_rep),
        "compliance": comp,
        "fp8_conversion": fp8_conv,
        "nvfp4_mlp": nvfp4_info,
        "nvfp4_block_count": int(n_nvfp4),
        "fused_norm2_nvfp4_hybrid_blocks": int(n_fused_norm2_nvfp4),
        "nvfp4_norm2_upgrade": nvfp4_norm2_info,
        "asymkv_fused_mxfp8": dict(asym_info),
        "asymkv_nvfp4_blocks_upgraded": int(asym_nvfp4_upgraded),
        "cudnn_fp8_sdpa": dict(fp8_sdpa_info),
        "cudnn_fp8_static_kv_ls": sorted(eff_kv_ls),
        "horizon_geometry": geom,
        "asymkv_t_geometry": asymkv_t_geom,
    }


def run_yaad_arm7_gpu_smoke(
    *,
    device: torch.device | str = "cuda",
    use_cudagraph: bool = True,
) -> dict[str, Any]:
    """~20s GB300 smoke test proving `256^2 -> 384^2 -> 512^2 T=8 <-> T=16` + BF16 CD + eval (`0` recompiles!)."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    dev = torch.device(device)
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats(dev)

    stack = build_yaad_arm7_stack(
        total_steps=40,
        device=dev,
        seed=42,
        use_cudagraph=use_cudagraph,
        trunk_cg_max_stages=2,
        loss_cg_max_entries=4,
    )
    model = stack["model"]
    raw_model = stack["raw_model"]
    crit = stack["criterion"]
    opt = stack["optimizer"]
    zclip = stack["zclip"]
    accepts_corr_aux = "corr_aux_dict" in inspect.signature(crit.forward).parameters
    has_step_async = hasattr(opt, "step_async")
    set_lr_scale(opt, 1.0)
    model.train()

    def _synth(sz: int, t_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        fr = torch.randn(4, t_len, 3, sz, sz, device=dev, dtype=torch.bfloat16)
        pm = torch.zeros(4, 1, sz, sz, device=dev, dtype=torch.bfloat16)
        pm[:, :, sz // 4 : sz // 2, sz // 4 : sz // 2] = 1.0
        tm = pm.unsqueeze(1).expand(4, t_len, 1, sz, sz).contiguous()
        vf = torch.ones(4, t_len, device=dev, dtype=torch.bool)
        sw = torch.ones(4, device=dev, dtype=torch.float32)
        return fr, pm, tm, vf, sw

    all_finite = True

    def _one_step(fr: torch.Tensor, pm: torch.Tensor, tm: torch.Tensor, vf: torch.Tensor, sw: torch.Tensor) -> float:
        nonlocal all_finite
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(fr, pm, return_aux=True)
            corr_aux = out.get("corr_aux")
            if corr_aux:
                corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, tm)
            extra: dict[str, Any] = {}
            if accepts_corr_aux and corr_aux:
                extra["corr_aux_dict"] = corr_aux
                extra["corr_aux_weight"] = 0.10
            loss, _ = crit(
                out["mask_logits"],
                tm,
                occ_logits=out.get("occ_logits"),
                valid_frame_mask=vf,
                sample_weights=sw,
                aux_mask_logits=out.get("aux_mask_logits"),
                return_metrics=False,
                **extra,
            )
        loss.backward()
        zclip.clip(raw_model.parameters())
        if has_step_async:
            opt.step_async()
        else:
            opt.step()
        ev1.record()
        ev1.synchronize()
        if not math.isfinite(float(loss.detach().item())):
            all_finite = False
        return float(ev0.elapsed_time(ev1))

    stage_ms: dict[str, float] = {}
    for sz, t_len in ((256, 8), (384, 8), (512, 8), (512, 16)):
        b_in = _synth(sz, t_len)
        ts = [_one_step(*b_in) for _ in range(6)]
        stage_ms[f"{sz}_T{t_len}"] = round(statistics.median(ts[3:]), 3)

    # Interleave 512^2 T=8 <-> 512^2 T=16 -> 0 evictions & 0 Dynamo recompiles!
    b8 = _synth(512, 8)
    b16 = _synth(512, 16)
    evict_before = int(get_corryaad_cudagraph_stats(raw_model).get("total_stage_evictions", 0))
    comp_before_il = dynamo_compile_count()
    for _ in range(2):
        _one_step(*b8)
        _one_step(*b16)
    interleave_recompiles = int(dynamo_compile_count() - comp_before_il)
    evict_after = int(get_corryaad_cudagraph_stats(raw_model).get("total_stage_evictions", 0))
    interleave_evictions = int(evict_after - evict_before)

    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    # Step-90% BF16 cooldown (MXFP8 + NVFP4 + 4x cuDNN FP8 SDPA -> BF16 + OKLS refresh!)
    c_before_cd = dynamo_compile_count()
    cooldown_info = set_cooldown_bf16(raw_model, enabled=False, optimizer=opt, flush_okls=True)
    _one_step(*b8)
    _one_step(*b16)
    cooldown_recompiles = int(dynamo_compile_count() - c_before_cd)

    cg_stats_train = {k: v for k, v in get_corryaad_cudagraph_stats(raw_model).items() if k != "stage_keys"}
    peak_vram_gib = round(torch.cuda.max_memory_allocated(dev) / (1024.0**3), 3)

    # Eval eager guard check on BOTH T=8 & T=16 (0 eval recompiles, 0 CG captures, 0 cache delta!)
    set_cudnn_fp8_attn_enabled(raw_model, False)
    _cleanup_yaad_arm7_graphs(raw_model, crit, clear_fp8_sdpa=True)
    raw_model.eval()
    c_before_eval = dynamo_compile_count()
    cache_before, _ = snapshot_dynamic_caches(raw_model)
    cap_before_eval = int(get_corryaad_cudagraph_stats(raw_model).get("total_captures", 0))
    with torch.inference_mode(), eval_eager_guard(raw_model), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o8 = raw_model(b8[0][:2], b8[1][:2], return_aux=False)
        o16 = raw_model(b16[0][:2], b16[1][:2], return_aux=False)
    eval_recompiles = int(dynamo_compile_count() - c_before_eval)
    cache_after, _ = snapshot_dynamic_caches(raw_model)
    eval_cache_delta = int(cache_after - cache_before)
    eval_cg_captures = int(get_corryaad_cudagraph_stats(raw_model).get("total_captures", 0) - cap_before_eval)
    eval_shapes_ok = (
        tuple(o8["mask_logits"].shape) == (2, 8, 1, 512, 512)
        and tuple(o16["mask_logits"].shape) == (2, 16, 1, 512, 512)
        and bool(torch.isfinite(o8["mask_logits"]).all().item())
        and bool(torch.isfinite(o16["mask_logits"]).all().item())
    )

    del stack, model, raw_model, crit, opt, zclip, b8, b16, o8, o16
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "arm": YAAD_ARM7_NAME,
        "all_finite": bool(all_finite),
        "stage_median_ms": stage_ms,
        "peak_vram_gib": peak_vram_gib,
        "interleave_recompiles": interleave_recompiles,
        "interleave_stage_evictions": interleave_evictions,
        "cooldown_recompiles": cooldown_recompiles,
        "cooldown_info": cooldown_info,
        "cudnn_fp8_fwd_plan_lens": [list(x) for x in cudnn_fp8_fwd_lens],
        "cudnn_fp8_bwd_plan_lens": [list(x) for x in cudnn_fp8_bwd_lens],
        "yaad_cg_stats": cg_stats_train,
        "eval_recompiles": eval_recompiles,
        "eval_cache_delta": eval_cache_delta,
        "eval_cg_captures": eval_cg_captures,
        "eval_shapes_ok": bool(eval_shapes_ok),
    }


def run_yaad_arm7_iso_time(
    *,
    steps: int | None = None,
    budget_s: float | None = 180.0,
    seed: int = 42,
    train_manifest: str | Path = DEFAULT_TRAIN_MANIFEST,
    primary_val_manifest: str | Path = DEFAULT_PRIMARY_VAL_MANIFEST,
    custom_val_manifest: str | Path = DEFAULT_CUSTOM_VAL_MANIFEST,
    val_batch_size: int = 16,
    t16_val_batch_size: int = 8,
    val_max_batches: int | None = None,
    augment: bool = True,
    use_cudagraph: bool = True,
    trunk_cg_max_stages: int = 2,
    loss_cg_max_entries: int = 4,
    tmp_dir: str | Path = DEFAULT_YAAD_ARM7_TMP_DIR,
    skip_val: bool = False,
) -> dict[str, Any]:
    """Execute `yaad_arm7_s10_nvfp4_cudnn_fp8_t16` iso-time Dual-Val + native `T=16` Stress Eval."""
    from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp, set_lr_scale

    if steps is None and budget_s is None:
        raise ValueError("Specify --steps or --budget-s")

    curriculum: HorizonCurriculum = HORIZON_PRESETS[YAAD_ARM7_CURRICULUM_NAME]
    sched = SCHEDULE_PRESETS[YAAD_ARM7_SCHEDULE_NAME]
    curriculum.validate_with_schedule(sched)
    leak_report = verify_zero_eval_leakage(
        train_manifest,
        [primary_val_manifest, custom_val_manifest],
        raise_on_leak=True,
    )

    tmp_path = _ensure_clean_shm_tmp(tmp_dir)
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gc.collect()

    # ---- Phase 1: Multi-Stage Iso-Time Calibration (Disposable Probe) ----
    calib_ms: dict[tuple[Any, ...], float] | None = None
    blended_calib_ms: float | None = None
    if steps is not None:
        total_steps = int(steps)
    else:
        assert budget_s is not None
        probe = build_yaad_arm7_stack(
            total_steps=100,
            device=device,
            seed=seed,
            use_cudagraph=use_cudagraph,
            trunk_cg_max_stages=trunk_cg_max_stages,
            loss_cg_max_entries=loss_cg_max_entries,
        )
        pref_p = _build_train_prefetcher(
            train_manifest, batch_size=4, device=device, seed=seed + 777, augment=augment
        )
        adapter_p = SyntheticT16BatchAdapter(pref_p, seed=seed + 999)
        try:
            set_lr_scale(probe["optimizer"], 0.0)
            probe["model"].train()
            accepts_corr_aux_p = "corr_aux_dict" in inspect.signature(probe["criterion"].forward).parameters
            has_step_async_p = hasattr(probe["optimizer"], "step_async")

            def _bench_stage_once(st: Any, *, force_synth: bool, n_warm: int = 4, n_timed: int = 5) -> float:
                times: list[float] = []
                for it in range(n_warm + n_timed):
                    batch, meta = adapter_p.next_stage_batch(
                        st, return_metadata=True, force_synth=force_synth
                    )
                    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                    if it >= n_warm:
                        ev0.record()
                    probe["optimizer"].zero_grad(set_to_none=True)
                    fwd_kw = build_model_forward_kwargs(
                        probe["raw_model"],
                        batch,
                        return_aux=True,
                        progress=0.0,
                        meta=meta,
                        yaad_vis_tf_frac=YAAD_ARM7_VIS_TF_FRAC,
                        yaad_vis_tf_alpha_max=YAAD_ARM7_VIS_TF_ALPHA_MAX,
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = probe["model"](batch.frames, batch.prompt_mask, **fwd_kw)
                        corr_aux = out.get("corr_aux")
                        if corr_aux:
                            corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                        extra: dict[str, Any] = {}
                        if accepts_corr_aux_p and corr_aux:
                            extra["corr_aux_dict"] = corr_aux
                            extra["corr_aux_weight"] = 0.10
                        loss, _ = probe["criterion"](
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
                    probe["zclip"].clip(probe["raw_model"].parameters())
                    if has_step_async_p:
                        probe["optimizer"].step_async()
                    else:
                        probe["optimizer"].step()
                    if it >= n_warm:
                        ev1.record()
                        ev1.synchronize()
                        times.append(float(ev0.elapsed_time(ev1)))
                return round(statistics.median(times), 3) if times else 180.0

            calib_ms = {}
            seen_k: set[tuple[int, int]] = set()
            for st in curriculum.stages:
                key = (int(st.img_size), int(st.t_len))
                if key not in seen_k:
                    seen_k.add(key)
                    calib_ms[key] = _bench_stage_once(st, force_synth=bool(st.use_synth_t16))
        finally:
            pref_p.close()
            _cleanup_yaad_arm7_graphs(probe["raw_model"], probe["criterion"], clear_fp8_sdpa=True)
            del probe
            torch.cuda.empty_cache()
            gc.collect()
        total_steps, blended_calib_ms = compute_calibrated_steps_multistage(
            float(budget_s),
            calib_ms,
            curriculum,
            sprint_dense_cooldown_frac=0.0,
        )

    # ---- Phase 2: Fresh Seed=42 Iso-Time Training Run ----
    torch.cuda.reset_peak_memory_stats(device)
    t_wall0 = time.perf_counter()

    stack = build_yaad_arm7_stack(
        total_steps=total_steps,
        device=device,
        seed=seed,
        use_cudagraph=use_cudagraph,
        trunk_cg_max_stages=trunk_cg_max_stages,
        loss_cg_max_entries=loss_cg_max_entries,
    )
    pref = _build_train_prefetcher(
        train_manifest, batch_size=4, device=device, seed=seed, augment=augment
    )
    adapter = SyntheticT16BatchAdapter(pref, seed=seed + 17)

    model = stack["model"]
    raw_model = stack["raw_model"]
    criterion = stack["criterion"]
    optimizer = stack["optimizer"]
    zclip = stack["zclip"]
    averagers = stack["averagers"]
    accepts_corr_aux = "corr_aux_dict" in inspect.signature(criterion.forward).parameters
    has_step_async = hasattr(optimizer, "step_async")

    bf16_cooldown_start = (
        total_steps - max(1, int(round(sched.fp8_cooldown_frac * total_steps))) + 1
        if sched.fp8_cooldown_frac > 0.0
        else total_steps + 1
    )
    in_bf16_cooldown = False
    c_before_bf16_cd = 0
    bf16_cooldown_recompiles = 0
    cooldown_info: dict[str, int] | None = None

    horizon_switches = 0
    synth_t16_steps = 0
    stage3_native_t8_steps = 0
    prev_progress: float | None = None

    stage_step_ms: dict[str, list[float]] = {}
    stage_steady_recompiles: dict[str, int] = {}
    stage_seen_steps: dict[str, int] = {}
    stage_lock_compile: dict[str, int] = {}
    losses: list[float] = []

    model.train()
    torch.cuda.synchronize(device)
    t_train0 = time.perf_counter()

    try:
        for step in range(1, total_steps + 1):
            progress = float(step - 1) / float(max(1, total_steps))
            set_lr_scale(optimizer, compute_lr_scale(sched, step, total_steps))
            sc = apply_annealed_loss_scalars(criterion, progress)
            _, cur_st = curriculum.stage_for_progress(progress)
            aug_p = curriculum.stage_aug_params(
                progress,
                R6_STAR_BASE_AUG,
                aug_cooldown_frac=sched.aug_cooldown_frac,
                base_empty_max_logit_weight=0.30,
            )
            if hasattr(criterion, "set_empty_max_logit_weight"):
                criterion.set_empty_max_logit_weight(float(aug_p["empty_max_logit_weight"]))
            if augment and hasattr(pref, "set_aug_probs"):
                pref.set_aug_probs(
                    occ_aug_prob=float(aug_p["occ_aug_prob"]),
                    copy_paste_prob=float(aug_p["copy_paste_prob"]),
                    tiny_zoom_prob=float(aug_p["tiny_zoom_prob"]),
                    tiny_zoom_in_prob=float(aug_p["tiny_zoom_in_prob"]),
                    aniso_ar_prob=float(aug_p["aniso_ar_prob"]),
                    anchor_swap_prob=float(aug_p["anchor_swap_prob"]),
                    temporal_stride_prob=float(aug_p["temporal_stride_prob"]),
                    prompt_jitter_prob=float(aug_p["prompt_jitter_prob"]),
                    prompt_jitter_radius=int(aug_p["prompt_jitter_radius"]),
                    prompt_part_drop_prob=float(aug_p["prompt_part_drop_prob"]),
                )

            # G6 Guardrail: flush OKLS curvature cleanly once at 85% T=8 -> T=16 transition
            if curriculum.is_horizon_transition(prev_progress, progress):
                if hasattr(optimizer, "on_precision_switch"):
                    optimizer.on_precision_switch()
                horizon_switches += 1

            # Step-90% BF16 cooldown (MXFP8 + NVFP4[0..6] + 4x cuDNN FP8 SDPA -> 100% BF16 + OKLS refresh!)
            if (not in_bf16_cooldown) and step >= bf16_cooldown_start:
                c_before_bf16_cd = dynamo_compile_count()
                cooldown_info = set_cooldown_bf16(
                    raw_model, enabled=False, optimizer=optimizer, flush_okls=True
                )
                in_bf16_cooldown = True
            prev_progress = progress

            batch, meta = adapter.next_stage_batch(cur_st, return_metadata=True)
            if cur_st.use_synth_t16:
                if meta is not None:
                    synth_t16_steps += 1
                else:
                    stage3_native_t8_steps += 1

            ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
            ev0.record()
            optimizer.zero_grad(set_to_none=True)
            fwd_kw = build_model_forward_kwargs(
                raw_model,
                batch,
                return_aux=True,
                progress=progress,
                meta=meta,
                yaad_vis_tf_frac=YAAD_ARM7_VIS_TF_FRAC,
                yaad_vis_tf_alpha_max=YAAD_ARM7_VIS_TF_ALPHA_MAX,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch.frames, batch.prompt_mask, **fwd_kw)
                corr_aux = out.get("corr_aux")
                if corr_aux:
                    corr_aux = _enrich_corr_aux_bwd_warp(corr_aux, batch.target_masks)
                extra = {}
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
            zclip.clip(raw_model.parameters())
            if has_step_async:
                optimizer.step_async()
            else:
                optimizer.step()
            averagers.update(step)

            ev1.record()
            ev1.synchronize()
            step_ms = float(ev0.elapsed_time(ev1))
            t_cur = int(batch.frames.shape[1])
            skey = f"{cur_st.img_size}_T{t_cur}"
            loss_f = float(loss.detach().item())
            if not math.isfinite(loss_f):
                raise RuntimeError(f"Non-finite loss on {YAAD_ARM7_NAME} at step {step} ({skey}): {loss_f}")
            losses.append(loss_f)

            stage_seen_steps[skey] = stage_seen_steps.get(skey, 0) + 1
            seen = stage_seen_steps[skey]
            if seen == 2:
                stage_lock_compile[skey] = dynamo_compile_count()
                stage_steady_recompiles.setdefault(skey, 0)
            elif seen > 2 and not in_bf16_cooldown:
                if (not cur_st.use_synth_t16) or (t_cur == 16):
                    stage_steady_recompiles[skey] = max(
                        stage_steady_recompiles.get(skey, 0),
                        dynamo_compile_count() - stage_lock_compile[skey],
                    )
                stage_step_ms.setdefault(skey, []).append(step_ms)

        if in_bf16_cooldown:
            bf16_cooldown_recompiles = int(dynamo_compile_count() - c_before_bf16_cd)
    finally:
        pref.close()

    torch.cuda.synchronize(device)
    train_s = time.perf_counter() - t_train0
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024.0**3), 3)
    cg_stats_train = {k: v for k, v in get_corryaad_cudagraph_stats(raw_model).items() if k != "stage_keys"}
    cudnn_fp8_fwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._FWD_PLAN_CACHE})
    cudnn_fp8_bwd_lens = sorted({(int(k[3]), int(k[4])) for k in _cudnn_fp8_mod._BWD_PLAN_CACHE})

    # Clean pre-eval teardown + guaranteed BF16 eval guard!
    set_cudnn_fp8_attn_enabled(raw_model, False)
    _cleanup_yaad_arm7_graphs(raw_model, criterion, clear_fp8_sdpa=True)
    torch.cuda.empty_cache()

    # ---- Phase 3: Full Dual-Val (`1,883` Tracks) + Native `T=16` Stress Eval (`598` Clips) ----
    dual_val_res = None
    t16_eval_res = None
    if not skip_val:
        pri_split = CachedVOSValSplit(
            primary_val_manifest, batch_size=val_batch_size, max_batches=val_max_batches
        )
        cust_split = CachedVOSValSplit(
            custom_val_manifest, batch_size=val_batch_size, max_batches=val_max_batches
        )
        dual_val_res = evaluate_full_dual_val(
            raw_model,
            criterion=criterion,
            averagers=averagers,
            primary_split=pri_split,
            custom_split=cust_split,
            device=device,
        )
        t16_pri_split = (
            pri_split
            if int(t16_val_batch_size) == int(val_batch_size)
            else CachedVOSValSplit(
                primary_val_manifest, batch_size=t16_val_batch_size, max_batches=val_max_batches
            )
        )
        t16_eval_res = {
            "live": evaluate_long_horizon_t16(
                raw_model,
                val_split=t16_pri_split,
                synth_config="default_r7",
                target_t=16,
                seed=2026,
                device=device,
            )
        }
        best_tag = str(dual_val_res["headline"]["best_pri_hmm_tag"])
        if best_tag != "live" and best_tag in averagers.active_tags():
            with averagers.swap_in_tag(best_tag) as swapped:
                if swapped:
                    t16_eval_res[best_tag] = evaluate_long_horizon_t16(
                        raw_model,
                        val_split=t16_pri_split,
                        synth_config="default_r7",
                        target_t=16,
                        seed=2026,
                        device=device,
                    )

    cg_stats_after_val = {
        k: v for k, v in get_corryaad_cudagraph_stats(raw_model).items() if k != "stage_keys"
    }
    wall_s = time.perf_counter() - t_wall0
    if tmp_path.exists():
        shutil.rmtree(tmp_path, ignore_errors=True)

    return {
        "arm": YAAD_ARM7_NAME,
        "description": (
            "Track 2 Wave 4A CorrYaad-ETTT + S10 (stem_decoder_lossless_wave5 + opt_wave3_syrk_ns) "
            "+ FusedAsymKV(min_hw=24) + NVFP4[0..6](min_m=10000, RHT+SR, fused norm2 on 2H+2Y+3A) "
            "+ 4x cuDNN 9.26 FP8 SDPA (T=8 8200x2824 & T=16 16392x4872) + Step-90% BF16 CD "
            "+ r7_4stage_15_25_45_15_fwd_interleave50 + YaadCUDAGraph(max_stages=2) + R7-3A vis TF + paired EMA/SWA"
        ),
        "model_name": "corryaad_ettt_2048_l8",
        "curriculum": YAAD_ARM7_CURRICULUM_NAME,
        "schedule": YAAD_ARM7_SCHEDULE_NAME,
        "use_rmsnorm2d_stem_decoder": False,
        "norm_counts": stack["norm_counts"],
        "s10_nvfp4_info": stack["s10_nvfp4_info"],
        "compliance": stack["compliance"],
        "fp8_info": stack["fp8_info"],
        "yaad_routing": stack["yaad_routing"],
        "opt_hyperparams": stack["opt_hyperparams"],
        "zero_leakage": bool(leak_report["zero_leakage_verified"]),
        "total_steps": int(total_steps),
        "budget_s": budget_s,
        "seed": int(seed),
        "train_s": round(train_s, 3),
        "wall_s": round(wall_s, 3),
        "peak_vram_gib": peak_vram_gib,
        "horizon_switches": int(horizon_switches),
        "synth_t16_steps": int(synth_t16_steps),
        "stage3_native_t8_steps": int(stage3_native_t8_steps),
        "cooldown_recompiles": int(bf16_cooldown_recompiles),
        "cooldown_info": cooldown_info,
        "cudnn_fp8_fwd_plan_lens": [list(x) for x in cudnn_fp8_fwd_lens],
        "cudnn_fp8_bwd_plan_lens": [list(x) for x in cudnn_fp8_bwd_lens],
        "yaad_cg_stats": cg_stats_train,
        "yaad_cg_eval_captures": int(
            cg_stats_after_val.get("total_captures", 0) - cg_stats_train.get("total_captures", 0)
        ),
        "calib_ms": ({f"{k[0]}_T{k[1]}": v for k, v in calib_ms.items()} if calib_ms else None),
        "blended_calib_ms": round(blended_calib_ms, 3) if blended_calib_ms is not None else None,
        "stage_steps": stage_seen_steps,
        "stage_steady_recompiles": stage_steady_recompiles,
        "stage_median_ms": {
            k: round(statistics.median(v), 3) if v else 0.0 for k, v in stage_step_ms.items()
        },
        "all_finite": True,
        "loss_first": round(losses[0], 5) if losses else None,
        "loss_last10_mean": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 5) if losses else None,
        "tiny_object_JF": _extract_tiny_object_summary(dual_val_res),
        "dual_val": dual_val_res,
        "long_horizon_t16_eval": t16_eval_res,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Track 2 Wave 4A: yaad_arm7_s10_nvfp4_cudnn_fp8_t16 Runner")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--budget-s", type=float, default=180.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-batch-size", type=int, default=16)
    ap.add_argument("--t16-val-batch-size", type=int, default=8)
    ap.add_argument("--val-max-batches", type=int, default=None)
    ap.add_argument("--no-cudagraph", action="store_true")
    ap.add_argument("--skip-val", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        rep = run_yaad_arm7_dry_run_audit()
    elif args.smoke:
        rep = run_yaad_arm7_gpu_smoke(use_cudagraph=(not args.no_cudagraph))
    else:
        rep = run_yaad_arm7_iso_time(
            steps=args.steps,
            budget_s=(None if args.steps is not None else args.budget_s),
            seed=int(args.seed),
            val_batch_size=int(args.val_batch_size),
            t16_val_batch_size=int(args.t16_val_batch_size),
            val_max_batches=args.val_max_batches,
            use_cudagraph=(not args.no_cudagraph),
            skip_val=bool(args.skip_val),
        )
    txt = json.dumps(rep, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt + "\n")
    print(txt)
    return 0


__all__ = [
    "YAAD_ARM7_CURRICULUM_NAME",
    "YAAD_ARM7_NAME",
    "build_yaad_arm7_stack",
    "run_yaad_arm7_dry_run_audit",
    "run_yaad_arm7_gpu_smoke",
    "run_yaad_arm7_iso_time",
]


if __name__ == "__main__":
    raise SystemExit(main())
