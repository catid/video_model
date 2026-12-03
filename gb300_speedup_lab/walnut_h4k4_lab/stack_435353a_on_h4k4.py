"""Request #1 Drop-In Integration: Stack `435353a` + `9136849` + `50a720d` + `S19` Dense-Trunk Speedups onto Walnut `H4-K4` (`D=2048`).

Targets Walnut's exact next-generation sparse model:
  - `H4-K4`: `corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a_2048_l8`
    with `gmoe_layer_indices=(4, 5, 6, 7)`, `gmoe_groups=4` (`d_g=512`), `gmoe_experts_per_group=64`,
    `gmoe_top_k=4`, `gmoe_expert_ffn=384`, `gmoe_shared_ffn=2176`,
    `gmoe_score="sigmoid"`, `gmoe_norm_topk=True`, `gmoe_bias_mode="prop"`, `gmoe_bias_clip=0.40`,
    `gmoe_routed_scale=1.5` (`964.47M` total / `398.24M` active!).

Zero edits to `b300_400m_scratch/` or `hyena_attn_128m/`.
Provides:
  1. `build_walnut_h4k4_model(...)` — exact `964.5M / 398.2M`-active `H4-K4` constructor.
  2. `apply_walnut_h4k4_dense_trunk_stack(model, ...)` — clean 1-call composable drop-in combining:
       - `convert_vos_trunk_to_fp8` (MXFP8 on dense MLPs + all 8 mixers; keeps MoE `proj`/`merge` in lossless BF16)
       - `enable_nvfp4_mlp(skip_last_n_blocks=0)` (enables all 4 dense `L0..L3` MLPs, skips `[4..7]` MoE cleanly!)
       - `enable_nvfp4_qkv(skip_first_n_blocks=1, skip_last_n_blocks=1)` (all eligible `L1..L6` QKV/O)
       - `fa3d_fused_fp8_sdpa` (cuDNN FP8 SDPA on all 4 `FA3D` layers `L2, L3, L6, L7`)
       - `#1340 ConvGNAct` (`9136849`, `fused_gn_gelu`) + `stem_decoder_wave5` + `gen9_decoder_2tap_ic2_fast`
       - `ptr_distractor_mfbank_wave8` + `mfbank_corr_q2_wave7` + `hyena_640_wave10` + `ps4x_sobel_wave8`
       - `S17` (`s17_stem_gdn2_640_fast`) + `S18` (`s18_corr_loss_640_fast`) + `S19` (`s19_2tap_vosloss_fast`)
       - `compile_stem` Priority 5b (`50a720d`, `patch_fused_resid_add_and_memset_sm103`)
       - `435353a` Gluon v2 + Opt2 (`patch_trunk_gluon_sm103` + `patch_trunk_gluon_opt2_fp8_hpre`)
       - `435353a` Wave-13 TMA MXFP8 quantizer (`patch_trunk_wave13_mxfp8_sm103`)
       - `channels_last_1x1` + `regional_compile` (compiles dense subregions cleanly, zero MoE graph breaks!)
       - Optional `VOSLossGen9V2` + `OptW2..W6` (`opt_wave6_fused_step`) + `FusedGPUZClip`!
  3. Additive + full-stack CLI benchmark at Walnut shapes (`mbs=8 T=8` & `mbs=4 T=16`) with 10 Hz power & VRAM.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn


WALNUT_H4K4_BASE_PRESET = "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a_2048_l8"


@dataclass
class WalnutH4K4Config:
    """Exact Walnut Gen-19B `H4-K4` architecture (`964.47M` total / `398.24M` active)."""

    preset: str = WALNUT_H4K4_BASE_PRESET
    gmoe_layer_indices: tuple[int, ...] = (4, 5, 6, 7)
    gmoe_groups: int = 4
    gmoe_experts_per_group: int = 64
    gmoe_top_k: int = 4
    gmoe_expert_ffn: int = 384
    gmoe_shared_ffn: int = 2176
    gmoe_score: str = "sigmoid"
    gmoe_norm_topk: bool = True
    gmoe_bias_mode: str = "prop"
    gmoe_bias_clip: float = 0.40
    gmoe_routed_scale: float = 1.5
    gmoe_w2_mult: float = 4.0
    gmoe_aux_coef: float = 0.0
    gmoe_router_z_loss_coef: float = 1e-3
    img_size: int = 512
    t_len: int = 8
    grad_checkpoint: bool = False


@dataclass
class H4K4DenseTrunkStackConfig:
    """Composable feature toggles for stacking dense-trunk speedups onto `H4-K4`."""

    # Precision foundation (dense L0..L3 MLPs + all 8 mixers; MoE proj/merge stays BF16!)
    enable_mxfp8_trunk: bool = True
    enable_nvfp4_mlp_dense: bool = True
    nvfp4_mlp_min_m: int = 8000
    nvfp4_mlp_skip_last_n: int = 0  # L4..L7 are GMoE, so 0 enables all 4 dense L0..L3 MLPs!
    enable_nvfp4_qkv: bool = True
    nvfp4_qkv_min_m: int = 8000
    nvfp4_qkv_skip_first_n: int = 1
    nvfp4_qkv_skip_last_n: int = 1
    enable_fa3d_fp8_sdpa: bool = True
    # Optional GMoE shared MLP precision (proj/merge ALWAYS remain lossless BF16!)
    gmoe_shared_mxfp8: bool = False

    # Pure-lossless stem / decoder / corr / Hyena / GDN2 bundles (#1340 9136849 + S16/S17/S18/S19)
    enable_fused_gn_gelu_1340: bool = True
    enable_s16_decoder_corr_hyena: bool = True
    enable_s17_s18_s19: bool = True

    # Priority 5b (`50a720d`) fused residual-add & zero-memset eliminators
    enable_compile_stem_5b: bool = True
    compile_stem_5b_order: Literal["after_s19", "before_1340"] = "after_s19"

    # `435353a` Gluon v2 + Opt2 + Wave-13 TMA MXFP8 quantizer
    enable_gluon_v2: bool = True
    enable_gluon_opt2_hpre: bool = True
    enable_wave13_tma_mxfp8: bool = True

    # Layout + regional compile + optimizer/loss wave packs
    enable_channels_last: bool = True
    enable_regional_compile: bool = True
    enable_vos_loss_gen9_v2: bool = True
    enable_opt_wave6: bool = True


def build_walnut_h4k4_model(
    cfg: WalnutH4K4Config | None = None,
    *,
    device: str | torch.device = "cuda",
    extra_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    """Build Walnut's exact `H4-K4` (`964.47M / 398.24M` active) `CorrHyena4DV3` model."""
    from second_opt.vos.models import build_vos_model

    c = cfg or WalnutH4K4Config()
    kw: dict[str, Any] = {
        "gmoe_layer_indices": tuple(c.gmoe_layer_indices),
        "gmoe_groups": int(c.gmoe_groups),
        "gmoe_experts_per_group": int(c.gmoe_experts_per_group),
        "gmoe_top_k": int(c.gmoe_top_k),
        "gmoe_expert_ffn": int(c.gmoe_expert_ffn),
        "gmoe_shared_ffn": int(c.gmoe_shared_ffn),
        "gmoe_score": str(c.gmoe_score),
        "gmoe_norm_topk": bool(c.gmoe_norm_topk),
        "gmoe_bias_mode": str(c.gmoe_bias_mode),
        "gmoe_bias_clip": float(c.gmoe_bias_clip),
        "gmoe_routed_scale": float(c.gmoe_routed_scale),
        "gmoe_w2_mult": float(c.gmoe_w2_mult),
        "gmoe_aux_coef": float(c.gmoe_aux_coef),
        "gmoe_router_z_loss_coef": float(c.gmoe_router_z_loss_coef),
        "img_size": int(c.img_size),
        "t_len": int(c.t_len),
        "grad_checkpoint": bool(c.grad_checkpoint),
    }
    if extra_kwargs:
        kw.update(extra_kwargs)

    dev = torch.device(device)
    if dev.type == "meta":
        with torch.device("meta"):
            return build_vos_model(c.preset, **kw)
    return build_vos_model(c.preset, **kw).to(dev)


def count_h4k4_params(model: nn.Module) -> dict[str, float]:
    """Compute exact total and active parameter counts (in millions) for `H4-K4`."""
    total = 0
    active = 0
    for name, p in model.named_parameters():
        n = int(p.numel())
        total += n
        if ".mlp.experts." in name:
            # Find owning VideoGroupedMoE to get exact top_k / experts_per_group
            parts = name.split(".")
            mod: nn.Module = model
            for attr in parts[:-2]:
                mod = getattr(mod, attr)
            k = int(getattr(mod, "top_k", 4))
            epg = int(getattr(mod, "experts_per_group", 64))
            active += n * k // max(epg, 1)
        else:
            active += n
    return {
        "total_params": total,
        "active_params": active,
        "total_M": round(total / 1e6, 2),
        "active_M": round(active / 1e6, 2),
    }


def _convert_gmoe_shared_to_mxfp8(model: nn.Module, fp8_cfg: Any) -> int:
    """Optionally convert `VideoGroupedMoE.shared.{fc1,fc2}` to `FP8Linear` while keeping `proj`/`merge` in BF16."""
    from second_opt.vos.fp8_linear import FP8Linear
    from second_opt.vos.gmoe import collect_gmoe_layers

    converted = 0
    for gl in collect_gmoe_layers(model):
        sh = getattr(gl, "shared", None)
        if sh is None:
            continue
        for attr in ("fc1", "fc2"):
            lin = getattr(sh, attr, None)
            if isinstance(lin, nn.Linear) and not isinstance(lin, FP8Linear):
                fp8_lin = FP8Linear.from_linear(lin, fp8_cfg)
                setattr(sh, attr, fp8_lin)
                converted += 1
    return converted


def apply_walnut_h4k4_dense_trunk_stack(
    model: nn.Module,
    cfg: H4K4DenseTrunkStackConfig | None = None,
    *,
    criterion: Any | None = None,
    optimizer: Any | None = None,
    zclip: Any | None = None,
) -> dict[str, Any]:
    """Clean 1-call drop-in stacking Walnut's dense-trunk sm_103 speedups onto `H4-K4`.

    Order of operations is carefully verified to avoid hook collisions while maximizing
    non-MoE trunk coverage (`L0..L3` + all 8 mixers + stem + corr + decoder + loss + opt):
      1. MXFP8 trunk conversion + NVFP4 dense MLPs `[0..3]` + NVFP4 QKV `[1..6]` + FA3D FP8 SDPA.
      2. Optional MXFP8 on `VideoGroupedMoE.shared.{fc1,fc2}` (`proj`/`merge` strictly BF16!).
      3. Channels-last 2D conv layout + `channels_last_1x1`.
      4. `#1340 ConvGNAct` (`9136849`) + `S16` (`stem_decoder_wave5`, `gen9_decoder_2tap_ic2_fast`,
         `ptr_distractor_mfbank_wave8`, `mfbank_corr_q2_wave7`, `hyena_640_wave10`, `ps4x_sobel_wave8`)
         + `S17/S18/S19` + `50a720d` Priority 5b (`patch_fused_resid_add_and_memset_sm103`).
      5. `435353a` Gluon v2 (`patch_trunk_gluon_sm103`) -> Gluon Opt2 (`patch_trunk_gluon_opt2_fp8_hpre`)
         -> Wave-13 TMA MXFP8 (`patch_trunk_wave13_mxfp8_sm103`).
      6. Optional `VOSLossGen9V2` / `OptW2..W6` / `FusedGPUZClip`.
      7. `apply_regional_compile` (strictly LAST after all forward patches!).
    """
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.nvfp4_mlp import enable_nvfp4_mlp
    from second_opt.vos.nvfp4_qkv import enable_nvfp4_qkv

    c = cfg or H4K4DenseTrunkStackConfig()
    report: dict[str, Any] = {"config": asdict(c), "stages": {}}
    raw = getattr(model, "module", model)

    # 1. Precision foundation (MXFP8 + NVFP4 dense L0..L3 + NVFP4 QKV + FA3D FP8 SDPA)
    fp8_cfg = FP8Config(
        enabled=True,
        recipe="mxfp8",
        min_m=128,
        min_dim=256,
        grad_dtype="e4m3fn",
        fp8_eval=False,
    )
    if c.enable_mxfp8_trunk:
        report["stages"]["mxfp8_trunk"] = convert_vos_trunk_to_fp8(raw, fp8_cfg)
    if c.gmoe_shared_mxfp8:
        report["stages"]["gmoe_shared_mxfp8"] = {
            "converted": _convert_gmoe_shared_to_mxfp8(raw, fp8_cfg)
        }
    if c.enable_nvfp4_mlp_dense:
        report["stages"]["nvfp4_mlp"] = enable_nvfp4_mlp(
            raw,
            min_m=int(c.nvfp4_mlp_min_m),
            skip_last_n_blocks=int(c.nvfp4_mlp_skip_last_n),
        )
    if c.enable_nvfp4_qkv:
        report["stages"]["nvfp4_qkv"] = enable_nvfp4_qkv(
            raw,
            min_m=int(c.nvfp4_qkv_min_m),
            skip_first_n_blocks=int(c.nvfp4_qkv_skip_first_n),
            skip_last_n_blocks=int(c.nvfp4_qkv_skip_last_n),
        )
    if c.enable_fa3d_fp8_sdpa:
        from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import patch_fa3d_fused_fp8_sdpa

        report["stages"]["fa3d_fp8_sdpa"] = patch_fa3d_fused_fp8_sdpa(raw)

    # 2. Channels-last 2D convs
    if c.enable_channels_last and hasattr(raw, "enable_channels_last_conv"):
        raw.enable_channels_last_conv()
        report["stages"]["channels_last_2d"] = True

    def _apply_5b() -> None:
        from gb300_speedup_lab.compile_stem.fused_resid_add_and_memset_sm103 import (
            patch_fused_resid_add_and_memset_sm103,
        )

        rep_5b = patch_fused_resid_add_and_memset_sm103(raw)
        report["stages"]["compile_stem_5b"] = {
            "patched_highres_stems": int(getattr(rep_5b, "patched_highres_stems", 0)),
            "patched_patch_embeds": int(getattr(rep_5b, "patched_patch_embeds", 0)),
            "patched_convnext_blocks": int(getattr(rep_5b, "patched_convnext_blocks", 0)),
            "patched_gdn2_salience_projs": int(getattr(rep_5b, "patched_gdn2_salience_projs", 0)),
            "patched_rmsnorms": int(getattr(rep_5b, "patched_rmsnorms", 0)),
            "patched_dual_path_s4": int(getattr(rep_5b, "patched_dual_path_s4", 0)),
            "patched_sobel_upsamples": int(getattr(rep_5b, "patched_sobel_upsamples", 0)),
        }

    if c.enable_compile_stem_5b and c.compile_stem_5b_order == "before_1340":
        _apply_5b()

    # 3. #1340 ConvGNAct (`9136849`) + S16/S17/S18/S19 pure-lossless stem/corr/decoder/Hyena
    if c.enable_fused_gn_gelu_1340:
        from gb300_speedup_lab.loss_corr.fused_gn_gelu import patch_fused_groupnorm_stem_decoder

        rep_gn = patch_fused_groupnorm_stem_decoder(raw)
        report["stages"]["fused_gn_gelu_1340"] = {
            "patched_conv_gn_act": int(getattr(rep_gn, "patched_conv_gn_act", 0)),
            "patched_groupnorms": int(getattr(rep_gn, "patched_groupnorms", 0)),
            "patched_stems_p4": int(getattr(rep_gn, "patched_stems_p4", 0)),
            "patched_sobel_ups": int(getattr(rep_gn, "patched_sobel_ups", 0)),
            "skipped_native_conv_gn_act": int(getattr(rep_gn, "skipped_native_conv_gn_act", 0)),
        }

    if c.enable_s16_decoder_corr_hyena:
        from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import (
            patch_mfbank_corr_q2_wave7,
        )
        from gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast import (
            patch_gen9_decoder_2tap_ic2_fast,
        )
        from gb300_speedup_lab.loss_corr.hyena_640_gridz_and_fft_wave10 import (
            patch_hyena_640_wave10,
        )
        from gb300_speedup_lab.loss_corr.ps4x_sobel_wave8 import patch_ps4x_sobel_wave8
        from gb300_speedup_lab.loss_corr.ptr_distractor_mfbank_wave8 import (
            patch_ptr_distractor_mfbank_wave8,
        )
        from gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 import (
            patch_stem_decoder_lossless_wave5,
        )

        rep_w5 = patch_stem_decoder_lossless_wave5(raw, apply_fused_gn_gelu=False)
        rep_dec = patch_gen9_decoder_2tap_ic2_fast(raw)
        rep_ptr = patch_ptr_distractor_mfbank_wave8(raw, attach_if_disabled=False)
        rep_q2 = patch_mfbank_corr_q2_wave7(
            raw, patch_mf_bank=True, compile_corr_in=False, compile_mid_corr=False
        )
        rep_h10 = patch_hyena_640_wave10(raw)
        rep_ps4 = patch_ps4x_sobel_wave8(raw, fix_1x1_ddp_grad_stride=True)
        report["stages"]["s16_bundle"] = {
            "stem_decoder_wave5": str(rep_w5),
            "gen9_decoder_2tap_ic2_fast": str(rep_dec),
            "ptr_distractor_mfbank_wave8": str(rep_ptr),
            "mfbank_corr_q2_wave7": str(rep_q2),
            "hyena_640_wave10": str(rep_h10),
            "ps4x_sobel_wave8": str(rep_ps4),
        }

    if c.enable_channels_last:
        from gb300_speedup_lab.compile_stem.regional_compile import patch_channels_last_1x1

        rep_cl = patch_channels_last_1x1(raw)
        report["stages"]["channels_last_1x1"] = str(rep_cl)

    if c.enable_s17_s18_s19:
        from gb300_speedup_lab.loss_corr.s17_stem_gdn2_640_fast import patch_s17_stem_gdn2_640_fast
        from gb300_speedup_lab.loss_corr.s18_corr_loss_640_fast import patch_s18_corr_loss_640_fast
        from gb300_speedup_lab.loss_corr.s19_2tap_vosloss_fast import patch_s19_2tap_vosloss_fast

        rep_s17 = patch_s17_stem_gdn2_640_fast(raw)
        rep_s18 = patch_s18_corr_loss_640_fast(raw)
        rep_s19 = patch_s19_2tap_vosloss_fast(raw)
        report["stages"]["s17_s18_s19"] = {
            "s17": str(rep_s17),
            "s18": str(rep_s18),
            "s19": str(rep_s19),
        }

    if c.enable_compile_stem_5b and c.compile_stem_5b_order == "after_s19":
        _apply_5b()

    # 4. `435353a` Gluon v2 + Gluon Opt2 FP8 h_pre + Wave-13 TMA MXFP8 quantizer
    #    Order: Gluon v2 -> Opt2 -> Wave-13 TMA MXFP8 (applied AFTER hyena_640_wave10 so 512^2 uses Gluon!)
    if c.enable_gluon_v2:
        from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_hyena_sm103 import patch_trunk_gluon_sm103

        report["stages"]["gluon_v2"] = patch_trunk_gluon_sm103(
            raw, enable_nvfp4_gluon=True, enable_hyena_fft64_gluon=True
        )
    if c.enable_gluon_opt2_hpre and c.enable_gluon_v2:
        from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_fp8_hpre_opt2 import (
            patch_trunk_gluon_opt2_fp8_hpre,
        )

        report["stages"]["gluon_opt2_hpre"] = patch_trunk_gluon_opt2_fp8_hpre(raw, save_hpre_fp8=True)
    if c.enable_wave13_tma_mxfp8:
        from gb300_speedup_lab.fp8_trunk.gluon_mxfp8_s15c_sm103 import patch_trunk_wave13_mxfp8_sm103

        report["stages"]["wave13_tma_mxfp8"] = patch_trunk_wave13_mxfp8_sm103(
            raw, enabled=True, patch_fp8_linears=True
        )

    # 5. Optional VOSLossGen9V2 + OptW2..W6 + ZClip
    if criterion is not None and c.enable_vos_loss_gen9_v2:
        from gb300_speedup_lab.integration.stacked_speedups import SpeedupContext, apply_stage

        lctx = SpeedupContext(enabled=["vos_loss_q4_wave7"], model=raw, criterion=criterion)
        apply_stage("post_opt_pre_compile", lctx)
        report["stages"]["vos_loss_q4_wave7"] = lctx.meta.get("vos_loss_q4_wave7", True)

    if optimizer is not None and c.enable_opt_wave6:
        from gb300_speedup_lab.integration.stacked_speedups import SpeedupContext, apply_stage

        opt_feats = [
            "unified_aux_conv_normuon",
            "dual_stream_cg_opt",
            "opt_wave2",
            "opt_wave3_syrk_ns",
            "opt_wave4_okls_tma_syrk",
            "opt_wave5_gen9_okls",
            "opt_wave6_fused_step",
        ]
        if zclip is not None:
            opt_feats.append("fused_zclip")
        octx = SpeedupContext(
            enabled=opt_feats, model=raw, optimizer=optimizer, zclip=zclip
        )
        apply_stage("post_opt_pre_compile", octx)
        report["stages"]["opt_wave6"] = dict(octx.meta)

    # 6. Regional compile (strictly LAST!)
    if c.enable_regional_compile:
        from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

        apply_regional_compile(
            raw,
            None,
            mode="default",
            dynamic=False,
            fullgraph=True,
            compile_gdn2_prologue=True,
            patch_1x1_channels_last=False,
        )
        rep_rc = getattr(raw, "_regional_compile_report", None)
        report["stages"]["regional_compile"] = (
            {
                "regions": list(rep_rc.compiled_regions),
                "gdn2_prologues": int(rep_rc.compiled_gdn2_prologues),
            }
            if rep_rc is not None
            else True
        )

    return report


# =============================================================================
# Additive & Full-Stack GB300 Benchmark Harness (mbs=8 T=8 & mbs=4 T=16)
# =============================================================================


class _PowerSampler:
    """10 Hz nvidia-smi power telemetry sampler for GB300 (PCI index 1)."""

    def __init__(self, gpu_index: int = 1, interval_s: float = 0.1) -> None:
        self.gpu_index = int(gpu_index)
        self.interval_s = float(interval_s)
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thr: threading.Thread | None = None

    def _run(self) -> None:
        cmd = [
            "nvidia-smi",
            "-i",
            str(self.gpu_index),
            "--query-gpu=power.draw",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(cmd, text=True, timeout=1.0).strip()
                if out:
                    self.samples.append(float(out.splitlines()[0]))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thr is not None:
            self._thr.join(timeout=2.0)
        if not self.samples:
            return {"n": 0, "mean_w": 0.0, "p95_w": 0.0, "max_w": 0.0}
        xs = sorted(self.samples)
        p95 = xs[min(len(xs) - 1, int(0.95 * len(xs)))]
        return {
            "n": len(xs),
            "mean_w": round(sum(xs) / len(xs), 1),
            "p95_w": round(p95, 1),
            "max_w": round(xs[-1], 1),
        }


def _build_h4k4_optimizer_and_loss(model: nn.Module, dev: torch.device) -> tuple[Any, Any, Any]:
    from gb300_speedup_lab.alf_128m.train_alf_128m import (
        build_walnut_128m_optimizer,
        build_walnut_vos_criterion,
    )
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer

    opt = build_walnut_128m_optimizer(
        model,
        lr=0.025,
        aux_lr=0.0011,
        weight_decay=0.004,
        mlp_lr=0.00105,
        mlp_wd=0.043,
        seed=42,
    )
    crit = build_walnut_vos_criterion(dev)
    zclip = FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
    attach_clip_scale_to_optimizer(opt, zclip)
    return opt, crit, zclip


def _measure_h4k4_config(
    name: str,
    stack_cfg: H4K4DenseTrunkStackConfig,
    *,
    shapes: list[tuple[int, int]] = [(8, 8), (4, 16)],
    warmup_steps: int = 4,
    bench_steps: int = 10,
    with_alf_win4_sink: bool = False,
) -> dict[str, Any]:
    from second_opt.vos.gmoe import collect_gmoe_layers, gmoe_aux_z_loss_scope

    torch.cuda.empty_cache()
    gc.collect()
    torch._dynamo.reset()

    dev = torch.device("cuda")
    model = build_walnut_h4k4_model(WalnutH4K4Config(img_size=512, t_len=8), device=dev)
    pinfo = count_h4k4_params(model)

    if with_alf_win4_sink:
        from gb300_speedup_lab.alf_128m.alf_module import ALFConfig, patch_corrgdn2_with_alf

        patch_corrgdn2_with_alf(
            model,
            ALFConfig(
                mode="alf_win4",
                proj_rank=64,
                init_share=0.08,
                train_passes=2,
                eval_passes=2,
                pass1_detach=True,
                pass1_loss_weight=0.0,
                pass2_loss_weight=1.0,
                alf_lr_scale=4.0,
                use_cmm_sink=True,
                sink_init_logit=-2.5,
                sink_init_scale=2.0,
            ),
        )

    opt, crit, zclip = _build_h4k4_optimizer_and_loss(model, dev)
    patch_rep = apply_walnut_h4k4_dense_trunk_stack(
        model, stack_cfg, criterion=crit, optimizer=opt, zclip=zclip
    )
    gmoe_layers = collect_gmoe_layers(model)

    # Measure per-component breakdown on forward + full step timing across shapes
    shape_results: dict[str, Any] = {}
    for B, T in shapes:
        tag = f"mbs{B}_T{T}"
        torch.cuda.reset_peak_memory_stats(dev)
        frames = torch.randn(B, T, 3, 512, 512, device=dev, dtype=torch.bfloat16)
        prompt = (torch.rand(B, 1, 512, 512, device=dev) > 0.7).float()
        targets = (torch.rand(B, T, 1, 512, 512, device=dev) > 0.7).float()

        def _one_step() -> tuple[float, float, float, float]:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev2 = torch.cuda.Event(enable_timing=True)
            ev3 = torch.cuda.Event(enable_timing=True)

            opt.zero_grad(set_to_none=True)
            ev0.record()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
                out = model(frames, prompt, return_aux=True)
                loss_vos, _ = crit(
                    out["mask_logits"],
                    targets,
                    occ_logits=out.get("occ_logits"),
                    aux_mask_logits=out.get("aux_mask_logits"),
                    corr_aux_dict=out.get("corr_aux"),
                    pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
                    unc_logits=out.get("unc_logits"),
                    return_metrics=False,
                )
                loss = loss_vos + aux_acc.value(device=dev) / float(max(1, aux_acc.count))
            ev1.record()
            loss.backward()
            ev2.record()
            zclip.clip(model.parameters())
            opt.step()
            for gl in gmoe_layers:
                gl.update_route_biases()
            ev3.record()
            torch.cuda.synchronize(dev)
            assert torch.isfinite(loss).item(), f"Non-finite loss on {name} {tag}: {loss.item()}"
            assert aux_acc.count == len(gmoe_layers), (
                f"Expected aux_acc.count={len(gmoe_layers)}, got {aux_acc.count}"
            )
            return (
                ev0.elapsed_time(ev1),
                ev1.elapsed_time(ev2),
                ev2.elapsed_time(ev3),
                ev0.elapsed_time(ev3),
            )

        for _ in range(warmup_steps):
            _one_step()

        sampler = _PowerSampler(gpu_index=1, interval_s=0.1)
        sampler.start()
        fwds, bwds, opts, tots = [], [], [], []
        for _ in range(bench_steps):
            tf, tb, to, tt = _one_step()
            fwds.append(tf)
            bwds.append(tb)
            opts.append(to)
            tots.append(tt)
        pwr = sampler.stop()
        peak_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)

        def _med(xs: list[float]) -> float:
            s = sorted(xs)
            return round(s[len(s) // 2], 2)

        shape_results[tag] = {
            "fwd_ms": _med(fwds),
            "bwd_ms": _med(bwds),
            "opt_ms": _med(opts),
            "total_ms": _med(tots),
            "peak_gib": round(peak_gib, 2),
            "power": pwr,
        }
        print(
            f"[{name:30s}] {tag:10s} | total={shape_results[tag]['total_ms']:6.2f} ms "
            f"(fwd={shape_results[tag]['fwd_ms']:5.2f}, bwd={shape_results[tag]['bwd_ms']:6.2f}, "
            f"opt={shape_results[tag]['opt_ms']:5.2f}) | peak={peak_gib:5.2f} GiB | "
            f"pwr={pwr['mean_w']:6.1f}W (p95={pwr['p95_w']:6.1f}W)",
            flush=True,
        )
        del frames, prompt, targets
        torch.cuda.empty_cache()

    del model, opt, crit, zclip, gmoe_layers
    torch.cuda.empty_cache()
    gc.collect()
    return {
        "name": name,
        "params": pinfo,
        "with_alf_win4_sink": with_alf_win4_sink,
        "shapes": shape_results,
        "patch_summary": {k: (v if isinstance(v, (dict, bool, int, float)) else str(v)[:140]) for k, v in patch_rep["stages"].items()},
    }


def run_h4k4_ladder_benchmark(
    out_json: str | Path = "/home/catid/gb300_runs/alf_128m/walnut_h4k4_stack_bench.json",
    warmup_steps: int = 4,
    bench_steps: int = 10,
) -> dict[str, Any]:
    """Run exact additive ladder on `D=2048 H4-K4` at `mbs=8 T=8` and `mbs=4 T=16`."""
    ladder: list[tuple[str, H4K4DenseTrunkStackConfig, bool]] = [
        (
            "S0_h4k4_base_compiled",
            H4K4DenseTrunkStackConfig(
                enable_mxfp8_trunk=True,
                enable_nvfp4_mlp_dense=True,
                enable_nvfp4_qkv=True,
                enable_fa3d_fp8_sdpa=False,
                enable_fused_gn_gelu_1340=False,
                enable_s16_decoder_corr_hyena=False,
                enable_s17_s18_s19=False,
                enable_compile_stem_5b=False,
                enable_gluon_v2=False,
                enable_gluon_opt2_hpre=False,
                enable_wave13_tma_mxfp8=False,
                enable_channels_last=True,
                enable_regional_compile=True,
                enable_vos_loss_gen9_v2=False,
                enable_opt_wave6=False,
            ),
            False,
        ),
        (
            "S1_plus_1340_s19_fp8sdpa_optw6",
            H4K4DenseTrunkStackConfig(
                enable_mxfp8_trunk=True,
                enable_nvfp4_mlp_dense=True,
                enable_nvfp4_qkv=True,
                enable_fa3d_fp8_sdpa=True,
                enable_fused_gn_gelu_1340=True,
                enable_s16_decoder_corr_hyena=True,
                enable_s17_s18_s19=True,
                enable_compile_stem_5b=False,
                enable_gluon_v2=False,
                enable_gluon_opt2_hpre=False,
                enable_wave13_tma_mxfp8=False,
                enable_channels_last=True,
                enable_regional_compile=True,
                enable_vos_loss_gen9_v2=True,
                enable_opt_wave6=True,
            ),
            False,
        ),
        (
            "S2_plus_435353a_gluon_opt2",
            H4K4DenseTrunkStackConfig(
                enable_mxfp8_trunk=True,
                enable_nvfp4_mlp_dense=True,
                enable_nvfp4_qkv=True,
                enable_fa3d_fp8_sdpa=True,
                enable_fused_gn_gelu_1340=True,
                enable_s16_decoder_corr_hyena=True,
                enable_s17_s18_s19=True,
                enable_compile_stem_5b=False,
                enable_gluon_v2=True,
                enable_gluon_opt2_hpre=True,
                enable_wave13_tma_mxfp8=False,
                enable_channels_last=True,
                enable_regional_compile=True,
                enable_vos_loss_gen9_v2=True,
                enable_opt_wave6=True,
            ),
            False,
        ),
        (
            "S3_plus_wave13_tma_mxfp8",
            H4K4DenseTrunkStackConfig(
                enable_mxfp8_trunk=True,
                enable_nvfp4_mlp_dense=True,
                enable_nvfp4_qkv=True,
                enable_fa3d_fp8_sdpa=True,
                enable_fused_gn_gelu_1340=True,
                enable_s16_decoder_corr_hyena=True,
                enable_s17_s18_s19=True,
                enable_compile_stem_5b=False,
                enable_gluon_v2=True,
                enable_gluon_opt2_hpre=True,
                enable_wave13_tma_mxfp8=True,
                enable_channels_last=True,
                enable_regional_compile=True,
                enable_vos_loss_gen9_v2=True,
                enable_opt_wave6=True,
            ),
            False,
        ),
        (
            "S4_full_stack_plus_50a720d_5b",
            H4K4DenseTrunkStackConfig(
                enable_mxfp8_trunk=True,
                enable_nvfp4_mlp_dense=True,
                enable_nvfp4_qkv=True,
                enable_fa3d_fp8_sdpa=True,
                enable_fused_gn_gelu_1340=True,
                enable_s16_decoder_corr_hyena=True,
                enable_s17_s18_s19=True,
                enable_compile_stem_5b=True,
                compile_stem_5b_order="after_s19",
                enable_gluon_v2=True,
                enable_gluon_opt2_hpre=True,
                enable_wave13_tma_mxfp8=True,
                enable_channels_last=True,
                enable_regional_compile=True,
                enable_vos_loss_gen9_v2=True,
                enable_opt_wave6=True,
            ),
            False,
        ),
        (
            "S4b_full_plus_shared_mxfp8",
            H4K4DenseTrunkStackConfig(
                enable_mxfp8_trunk=True,
                gmoe_shared_mxfp8=True,
                enable_nvfp4_mlp_dense=True,
                enable_nvfp4_qkv=True,
                enable_fa3d_fp8_sdpa=True,
                enable_fused_gn_gelu_1340=True,
                enable_s16_decoder_corr_hyena=True,
                enable_s17_s18_s19=True,
                enable_compile_stem_5b=True,
                compile_stem_5b_order="after_s19",
                enable_gluon_v2=True,
                enable_gluon_opt2_hpre=True,
                enable_wave13_tma_mxfp8=True,
                enable_channels_last=True,
                enable_regional_compile=True,
                enable_vos_loss_gen9_v2=True,
                enable_opt_wave6=True,
            ),
            False,
        ),
        (
            "S5_full_stack_plus_ALF_Win4_Sink",
            H4K4DenseTrunkStackConfig(
                enable_mxfp8_trunk=True,
                gmoe_shared_mxfp8=True,
                enable_nvfp4_mlp_dense=True,
                enable_nvfp4_qkv=True,
                enable_fa3d_fp8_sdpa=True,
                enable_fused_gn_gelu_1340=True,
                enable_s16_decoder_corr_hyena=True,
                enable_s17_s18_s19=True,
                enable_compile_stem_5b=True,
                compile_stem_5b_order="after_s19",
                enable_gluon_v2=True,
                enable_gluon_opt2_hpre=True,
                enable_wave13_tma_mxfp8=True,
                enable_channels_last=True,
                enable_regional_compile=True,
                enable_vos_loss_gen9_v2=True,
                enable_opt_wave6=True,
            ),
            True,
        ),
    ]

    results: list[dict[str, Any]] = []
    for name, cfg, with_alf in ladder:
        res = _measure_h4k4_config(
            name,
            cfg,
            shapes=[(8, 8), (4, 16)],
            warmup_steps=warmup_steps,
            bench_steps=bench_steps,
            with_alf_win4_sink=with_alf,
        )
        results.append(res)

    base = results[0]["shapes"]
    summary_rows = []
    for r in results:
        row: dict[str, Any] = {"name": r["name"]}
        for tag in ("mbs8_T8", "mbs4_T16"):
            ms = r["shapes"][tag]["total_ms"]
            d_ms = round(ms - base[tag]["total_ms"], 2)
            row[f"{tag}_ms"] = ms
            row[f"{tag}_delta_ms"] = d_ms
            row[f"{tag}_gib"] = r["shapes"][tag]["peak_gib"]
            row[f"{tag}_mean_w"] = r["shapes"][tag]["power"]["mean_w"]
        summary_rows.append(row)

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": torch.cuda.get_device_name(0),
        "summary": summary_rows,
        "runs": results,
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, default=str))
    print("\n=== SUMMARY LADDER (D=2048 H4-K4 964.5M/398.2M active) ===")
    for row in summary_rows:
        print(
            f"  {row['name']:34s} | mbs8_T8: {row['mbs8_T8_ms']:6.2f} ms ({row['mbs8_T8_delta_ms']:+6.2f} ms, {row['mbs8_T8_gib']:5.1f} GiB, {row['mbs8_T8_mean_w']:5.0f}W)"
            f" | mbs4_T16: {row['mbs4_T16_ms']:6.2f} ms ({row['mbs4_T16_delta_ms']:+6.2f} ms, {row['mbs4_T16_gib']:5.1f} GiB, {row['mbs4_T16_mean_w']:5.0f}W)"
        )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark 435353a + 9136849 + 50a720d + S19 stack on D=2048 H4-K4")
    ap.add_argument("--out-json", type=str, default="/home/catid/gb300_runs/alf_128m/walnut_h4k4_stack_bench.json")
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args()
    run_h4k4_ladder_benchmark(out_json=args.out_json, warmup_steps=args.warmup, bench_steps=args.steps)


if __name__ == "__main__":
    main()
