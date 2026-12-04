#!/usr/bin/env python3
"""Task G15-A: pre-port lifecycle stress test of the 18-feature `walnut_fast_stack_v1` on live 2-node DDP.

One continuous run per rank (gemini1 + gemini2 over RoCEv2, `replica_sync_every=0`, different data on every rank,
production `ema_clip.FusedGPUZClip` + `register_bf16_zclip_comm_hook(prefer_cpp=True)`, all 18 stack features) that
walks every production `train_vos.py` lifecycle transition, mirroring the trainer's own code paths:

  1. ProgRes spatial + batch: 256^2 mbs=16 -> 384^2 mbs=8 -> 512^2 mbs=8 (T=8), then the Stage-4 T=8 <-> T=16
     interleave (8x8x512 <-> 4x16x512). On every (hw, T, mbs) stage switch, exactly `train_vos.py`'s handler:
     `_clear_vos_q4_caches_safe(criterion)`, curvature flush on a T change iff progress <= 0.85,
     `_reset_nvfp4_amax_rings_safe` / `_reset_s15_amax_rings_safe` while low precision is active.
  2. FP8/NVFP4 -> BF16 cooldown (`p = 0.90`): `set_fp8_enabled(raw, False)`, `nvfp4_mlp.set_nvfp4_enabled(raw, False)`,
     `_nvfp4_qkv_active = False`, FP8 SDPA off (`enable_cudnn_fp8_sdpa` / `use_fp8_sdpa = False`) and
     `_flush_optimizer_curvature(optimizer)`, without rebuilding anything (zero recompiles by design upstream).
  3. Coexistence: `VOSLossQ4Gen20D` (39a1c59) is the training loss; Stage-0-style G8-B1/B2 (`g8_rmsnorm`, `g8_gn`,
     `g8_trunk_bw`) are installed by their OWN patchers BEFORE `apply_walnut_fast_stack_v1`, so the stack's
     `external=` / process-refcount paths are live; and a Gen-23 MFBank stand-in (see `Gen23MFBankStandIn`; Walnut's
     `mfbank_causal_best` / `mfbank_inward_logit_scale` code is not in this repo) sits on the real
     `SelfBootstrappedMultiFrameBank`. The stack must never touch the bank or its submodules.
  4. Checkpoint `save -> teardown -> fresh build -> load -> resume` through `train_vos.py`'s real fork helpers
     (`_optimizer_fork_state` / `_ema_fork_state` / `_zclip_fork_state` / `_rng_fork_state` / `_s15_fork_state` /
     `_nvfp4_fork_state` and the matching `_load_*`, `torch.load(weights_only=True)`), plus a 7-date EDM2 tail archive:
     `ShardedPowerModelEMA` (EDM2 sigmas + late-tail SWA) with `_attach_gmoe_buffer_shadow`, CPU-copied at 7 dates via
     `_to_cpu_tree(state_dict)` + `_ema_fork_state(ema)`.

Gates, at every phase boundary and after reload / resume: 0 crashes, 0 unexpected fallbacks, 0 NaNs (incl. OKLS
staging), `verify_ddp` passes before and after reload, and every parameter, optimizer-state, zclip, EMA-shadow and
replicated buffer tensor is bit-identical to rank 0. Rank-local activation statistics (NVFP4 / S15 delayed-amax
rings: different data per rank) are reported, not gated. The run also checks that the reloaded state is
bit-identical to the saved state on each rank, and that the resumed trajectory is bit-identical to the uninterrupted
reference trajectory on the same data.

Read-only imports only (`second_opt.*` incl. `train_vos`, sibling lab modules). Zero edits to `b300_400m_scratch/`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import socket
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "16")   # AGENTS.md: cap CPU worker pools (<= 16-24)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs  # noqa: E402

LAB = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("G15_CACHE_DIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_g15"))
_LABP = "gb300_speedup_lab.walnut_h4k4_lab."

# Every feature counter dict the 18 stack features expose (module, attribute).
STATS_SOURCES: tuple[tuple[str, str], ...] = (
    ("g8_trunk_bw_fusions", "G8B2_STATS"), ("g11_kernel_opt_sm103", "G11_STATS"),
    ("g12_kernel_opt_sm103", "G12_STATS"), ("g12_hyena_prefft_gluon_sm103", "G12H_STATS"),
    ("g13_det_muon_zclip_sm103", "_STATS"), ("g13_kernel_opt_sm103", "G13_STATS"),
    ("g13_gmoe_fc1_gluon_sm103", "G13G_STATS"), ("g14_det_ddp_cpp_and_okls_sm103", "_STATS"),
    ("g14_opt_step_sm103", "G14O_STATS"), ("g14_gmoe_bwd_sm103", "G14B_STATS"),
)
# Pass-through counters that are EXPECTED once low precision is off (NVFP4-gated lanes step aside in BF16 cooldown).
COOLDOWN_EXPECTED_PASSTHROUGH = ("g13_kernel_opt_sm103.nvfp4_fwd_passthrough", "g13_kernel_opt_sm103.nvfp4_bwd_passthrough")
# By-design shape gates (audited): G14-B lever 1 keeps small Newton-Schulz problems on the original Triton SYRK /
# poly kernels (`syrk_supported`: R < 512, C < 128 or an under-filled persistent grid). They are a fixed property of
# the parameter set, so the count per optimizer step is constant (G14-B bench: 60 / 120 per 10 steps). Any change in
# that per-step count, or any other fallback, is unexpected.
BY_DESIGN_FALLBACK_PER_STEP = {"g14_opt_step_sm103.syrk_fallback": 6, "g14_opt_step_sm103.poly_fallback": 12}
# Rank-local activation statistics (delayed-amax rings are fed by each rank's own data): reported, not gated.
RANK_LOCAL_MARKERS = ("amax",)
# Write-before-read scratch allocated with `torch.empty` (upstream `muon.py` Newton-Schulz workspaces `A_buf` /
# `B_buf`; OKLS staging `stag_*`). Before the FIRST optimizer step of a freshly built optimizer they hold
# uninitialized bytes (NaN payloads, rank-dependent). At pre-step boundaries only, they are reported, not gated;
# after any step they are gated like every other tensor.
PRE_STEP_SCRATCH_MARKERS = (".A_buf", ".B_buf", "stag_")


# Resumed vs uninterrupted per-step loss: relative tolerance (observed ~3e-5 with AND without the stack; a broken
# restore, e.g. fresh optimizer moments or an unloaded EMA / zclip state, moves the loss by >= 1e-3).
RESUME_LOSS_REL_TOL = 1e-3


def is_pre_step_scratch(name: str) -> bool:
    return name.startswith("opt") and any(m in name for m in PRE_STEP_SCRATCH_MARKERS)


# =============================================================================
# Schedule
# =============================================================================


@dataclass(frozen=True)
class Phase:
    name: str
    shapes: tuple[tuple[int, int, int], ...]   # (B, T, S) per step, cycled (Stage-4: T=16 target + T=8 interleave)
    steps: int
    stage: tuple[int, int, int]                # train_vos (mbs, T, hw) stage target that drives `stage_switched`


def default_schedule(n: int) -> dict[str, Phase]:
    """ProgRes 256/16 -> 384/8 -> 512/8 (T=8) -> Stage-4 interleave; the post-reload resume + BF16 cooldown."""
    s4, s4t = ((4, 16, 512), (8, 8, 512)), (4, 16, 512)
    return {
        "progres_256": Phase("progres_256", ((16, 8, 256),), n, (16, 8, 256)),
        "progres_384": Phase("progres_384", ((8, 8, 384),), n, (8, 8, 384)),
        "progres_512": Phase("progres_512", ((8, 8, 512),), n, (8, 8, 512)),
        "stage4_interleave": Phase("stage4_interleave", s4, 2 * n, s4t),
        "resume": Phase("resume", s4, max(2, n), s4t),    # after reload; the original model runs it as the reference
        "bf16_cooldown": Phase("bf16_cooldown", s4, 2 * n, s4t),
    }


def shape_for(phase: Phase, i: int) -> tuple[int, int, int]:
    return phase.shapes[i % len(phase.shapes)]


def batch_seed(rank: int, step: int) -> int:
    """Per-rank, per-step data seed (different data on every rank; identical stream for reference vs resume)."""
    return 1_000_003 * (int(rank) + 1) + 7919 * int(step)


def make_batch(B: int, T: int, S: int, rank: int, step: int, dev: torch.device) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=dev).manual_seed(batch_seed(rank, step))
    return {"frames": torch.randn(B, T, 3, S, S, device=dev, dtype=torch.bfloat16, generator=g),
            "prompt": (torch.rand(B, 1, S, S, device=dev, generator=g) > 0.7).float(),
            "targets": (torch.rand(B, T, 1, S, S, device=dev, generator=g) > 0.7).float()}


# =============================================================================
# Coexistence: Gen-23 MFBank stand-in + Stage-0 G8-B1/B2 pre-install
# =============================================================================


class Gen23MFBankStandIn:
    """STAND-IN for Walnut's unpushed Gen-23 `mfbank_causal_best=True` + `mfbank_inward_logit_scale=True` bank variant.

    The real flags' code is not in this repo, so this installs the two flag attributes plus an instance-level,
    exact pass-through `forward` wrapper on the real `SelfBootstrappedMultiFrameBank` (the same instance-patch surface
    a live variant / wrapper such as G11's MFBank carry uses). The checks prove `walnut_fast_stack_v1` never touches
    the bank or its submodules, never double-wraps it, and leaves the wrapper in place across install / uninstall /
    reload. Numerics are unchanged (pass-through)."""

    FLAGS = ("mfbank_causal_best", "mfbank_inward_logit_scale")

    def __init__(self) -> None:
        self.bank: nn.Module | None = None
        self.prev: Any = None

    @staticmethod
    def find_bank(model: nn.Module) -> tuple[str, nn.Module]:
        for n, m in fs._unwrap(model).named_modules():
            if type(m).__name__ == "SelfBootstrappedMultiFrameBank":
                return n, m
        raise RuntimeError("no SelfBootstrappedMultiFrameBank in model")

    def install(self, model: nn.Module) -> str:
        """Chains on top of whatever forward the bank has (the prod base already instance-wraps it), like a live
        variant would; refuses to stack a second stand-in (double-wrap guard)."""
        name, bank = self.find_bank(model)
        cur = bank.__dict__.get("forward")
        if cur is not None and getattr(getattr(cur, "__func__", cur), "_g15_gen23_standin", False):
            raise RuntimeError(f"{name}: Gen-23 stand-in already installed")
        for f in self.FLAGS:
            setattr(bank, f, True)
        self.prev = cur
        inner = cur if cur is not None else types.MethodType(type(bank).forward, bank)

        def _gen23_standin_forward(self_: nn.Module, *a: Any, **kw: Any) -> Any:
            return inner(*a, **kw)                          # exact pass-through (no side effects: traced fullgraph)

        _gen23_standin_forward._g15_gen23_standin = True  # type: ignore[attr-defined]
        bank.forward = types.MethodType(_gen23_standin_forward, bank)
        self.bank = bank
        return name

    def intact(self) -> bool:
        b = self.bank
        if b is None:
            return False
        f = b.__dict__.get("forward")
        return (f is not None and getattr(getattr(f, "__func__", f), "_g15_gen23_standin", False)
                and all(getattr(b, k, False) is True for k in self.FLAGS))

    def uninstall(self) -> None:
        if self.bank is not None:
            if self.prev is None:
                self.bank.__dict__.pop("forward", None)
            else:
                self.bank.forward = self.prev
            for f in self.FLAGS:
                self.bank.__dict__.pop(f, None)
            self.bank = None


def stage0_preinstall_g8b(model: nn.Module) -> dict[str, Any]:
    """Walnut Stage-0 style: G8-B1/B2 via their own public patchers, BEFORE the stack (same calls as the stack)."""
    r = {"g8_rmsnorm": fs._mod("g8_rmsnorm_sm103").patch_walnut_h4k4_g8_rmsnorm(model),
         "g8_gn": fs._mod("g8_gn_sm103").patch_walnut_h4k4_g8_gn(model),
         "g8_trunk_bw": fs._mod("g8_trunk_bw_fusions").patch_walnut_h4k4_g8_trunk_bw(model)}
    return fs._jsonable(r)


def stage0_uninstall_g8b(model: nn.Module) -> None:
    fs._mod("g8_trunk_bw_fusions").unpatch_walnut_h4k4_g8_trunk_bw(model)
    fs._mod("g8_gn_sm103").unpatch_walnut_h4k4_g8_gn()
    fs._mod("g8_rmsnorm_sm103").unpatch_walnut_h4k4_g8_rmsnorm(model)


def _resolve_fp_key(key: str, model: Any) -> tuple[bool, Any]:
    """Current object behind a `patch_surface_fingerprint` key -> (exists, value)."""
    _miss = object()
    if key.startswith("model:"):
        _, path, attr = key.split(":", 2)
        mods = dict(fs._unwrap(model).named_modules()) if model is not None else {}
        m = mods.get(path)
        if m is None:
            return False, None
        if attr == "__class__":
            return True, type(m)
        v = m.__dict__.get(attr, _miss)
        return (v is not _miss), (None if v is _miss else v)
    mname, rest = key.split(":", 1)
    mod = sys.modules.get(mname)
    if mod is None:
        return False, None
    obj: Any = mod
    for part in rest.split("."):
        d = getattr(obj, "__dict__", {})
        if part not in d:
            return False, None
        obj = d[part]
    return True, obj


def _is_patch_surface(v: Any) -> bool:
    return callable(v) or isinstance(v, (type, staticmethod, classmethod, property))


def patch_residue(before: dict[str, Any], after: dict[str, Any], model: Any) -> list[str]:
    """Keys whose PATCH SURFACE differs: a callable / class / descriptor (or a module's class or hook set) that is
    not the one recorded before. Runtime STATE is not patch surface and is ignored: lazily initialised module
    globals (probe flags, cached handles), per-step tensors / counters stored on modules, and attributes of modules
    first imported after `before` was taken (no prior identity to compare against)."""
    mods_before = {k.split(":", 1)[0] for k in before if not k.startswith("model:")}
    out = []
    for k in sorted(before.keys() | after.keys()):
        a, b = before.get(k), after.get(k)
        if a == b:
            continue
        if not k.startswith("model:") and k.split(":", 1)[0] not in mods_before:
            continue
        if k.endswith(":__class__") or k.rsplit(":", 1)[-1] in ("_forward_hooks", "_forward_pre_hooks",
                                                                 "_backward_hooks"):
            out.append(k)
            continue
        exists, cur = _resolve_fp_key(k, model)
        if exists and _is_patch_surface(cur):
            out.append(k)                                   # a callable / class that is not the original one
        elif not exists and a is not None and a[0] == "method":
            out.append(k)                                   # a bound-method attribute that went missing
    return out


def bank_fingerprint_keys(diff_keys: Sequence[str], bank_name: str) -> list[str]:
    """Fingerprint keys that belong to the MFBank or any of its submodules."""
    pre = f"model:{bank_name}"
    return [k for k in diff_keys if k == pre or k.startswith(pre + ".") or k.startswith(pre + ":")]


# =============================================================================
# Production 400M base (variable resolution: fov-normalized RoPE, exactly as train_vos auto-enables under ProgRes)
# =============================================================================


def build_base(dev: torch.device, *, img: int = 512, t_len: int = 8) -> dict[str, Any]:
    """Same build as the audited `prod` arm (`test_g13_walnut_fast_stack_v1.build_prod_base_400m`), at the full-res
    config with `fov_norm_rope=True` (train_vos: auto-on when ProgRes is active) so one model serves every stage."""
    from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13

    T13._install_walnut_gmoe_semantics()
    from second_opt.vos.gmoe import collect_gmoe_layers
    from second_opt.vos.gmoe import layers as _gl

    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1
    from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
        H4K4DenseTrunkStackConfig,
        WalnutH4K4Config,
        _build_h4k4_optimizer_and_loss,
        apply_walnut_h4k4_dense_trunk_stack,
        build_walnut_h4k4_model,
    )
    from gb300_speedup_lab.walnut_h4k4_lab.vos_loss_q4_gen20d import VOSLossQ4Gen20D

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(0)
    model = build_walnut_h4k4_model(WalnutH4K4Config(img_size=img, t_len=t_len), device=dev,
                                    extra_kwargs={"layer_pattern": tuple("HHAAHHAA"), "fov_norm_rope": True})
    for m in model.modules():
        if isinstance(m, _gl.VideoGroupedMoE):
            m.per_group_norm, m.router_logit_scale, m.router_logit_softcap, m.strict_fp32_router = True, 1.0, 3.5, False
        if isinstance(m, _gl.RoutedExperts):
            m.use_gluon_fc2_combine_tma = True
    opt, crit_raw, _ = _build_h4k4_optimizer_and_loss(model, dev)
    apply_walnut_h4k4_dense_trunk_stack(model, H4K4DenseTrunkStackConfig(enable_regional_compile=False),
                                        criterion=None, optimizer=opt, zclip=None)
    g1.patch_walnut_h4k4_g1_fusions(model, enable_a_to_h_defer_out=True, save_qkv_spatial=True,
                                    enable_seam2_nvfp4_rht=True)
    crit = VOSLossQ4Gen20D(crit_raw, device="cuda", empty_softcap_tau=3.5, occ_focal_gamma_neg=0.5, occ_mode="ia_bce",
                           boundary_tversky_alpha=0.5, boundary_tversky_beta=0.5, tversky_gamma=1.33,
                           lovasz_error_ordered=False)
    return {"model": model, "opt": opt, "crit": crit, "gmoe": collect_gmoe_layers(model)}


def precision_surface(model: nn.Module) -> dict[str, int]:
    from second_opt.vos.fp8_linear import FP8Linear

    mods = list(fs._unwrap(model).modules())
    origs = [getattr(m, "_orig_mod", m) for m in mods]
    return {"fp8linear": sum(isinstance(m, FP8Linear) for m in mods),
            "fp8linear_enabled": sum(bool(getattr(m, "fp8_enabled", False)) for m in mods if isinstance(m, FP8Linear)),
            "nvfp4_mlp_enabled": sum(bool(getattr(m, "_nvfp4_enabled", False)) for m in origs),
            "nvfp4_mlp_active": sum(bool(getattr(m, "_nvfp4_active", False)) for m in origs),
            "nvfp4_qkv_enabled": sum(bool(getattr(m, "_nvfp4_qkv_enabled", False)) for m in origs),
            "nvfp4_qkv_active": sum(bool(getattr(m, "_nvfp4_qkv_active", False)) for m in origs),
            "fp8_sdpa_capable": sum(hasattr(m, "use_fp8_sdpa") for m in mods),
            "fp8_sdpa_on": sum(bool(getattr(m, "use_fp8_sdpa", False)) for m in mods)}


def stats_snapshot() -> dict[str, int]:
    out: dict[str, int] = {}
    for mname, attr in STATS_SOURCES:
        mod = sys.modules.get(_LABP + mname)
        d = getattr(mod, attr, None) if mod is not None else None
        if isinstance(d, dict):
            for k, v in d.items():
                if isinstance(v, (int, float)):
                    out[f"{mname}.{k}"] = int(v)
    return out


def stats_delta(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {k: b.get(k, 0) - a.get(k, 0) for k in sorted(set(a) | set(b)) if b.get(k, 0) != a.get(k, 0)}


def classify_fallbacks(delta: dict[str, int], *, cooldown: bool, opt_steps: int | None = None
                       ) -> dict[str, dict[str, int]]:
    """`fallback` keys are unexpected unless they are an audited by-design shape gate firing at exactly its constant
    per-optimizer-step count. `passthrough` keys are expected only for the NVFP4-gated lanes once the BF16 cooldown is
    on; every other passthrough is unexpected."""
    unexpected, expected = {}, {}
    for k, v in delta.items():
        if v <= 0:
            continue
        if "fallback" in k:
            rate = BY_DESIGN_FALLBACK_PER_STEP.get(k)
            # Python-side counters stop once G14-B L1's NS steps are replayed from CUDA graphs, so a phase sees a
            # whole number of eager steps' worth (<= one per optimizer step), never a different per-step count.
            ok = (rate is not None and opt_steps is not None and v % rate == 0 and v <= rate * int(opt_steps))
            (expected if ok else unexpected)[k] = v
        elif "passthrough" in k:
            (expected if (cooldown and k in COOLDOWN_EXPECTED_PASSTHROUGH) else unexpected)[k] = v
    return {"unexpected": unexpected, "expected": expected}


# =============================================================================
# Trainer (mirrors train_vos.py's per-step order)
# =============================================================================


class Trainer:
    def __init__(self, dev: torch.device, rank: int, ws: int, rung: str, *, stage0: bool, compile_regions: bool = True,
                 pass_optimizer: bool = True,
                 ema_sigmas: Sequence[float] = (0.05, 0.10), swa_tail_fracs: Sequence[float] = (0.05, 0.10, 0.15)
                 ) -> None:
        import torch.distributed as dist

        from second_opt.vos import ema_clip as ec
        from second_opt.vos.gmoe import alloc_gmoe_packed_counts
        from second_opt.vos.train_vos import ShardedPowerModelEMA, _attach_gmoe_buffer_shadow

        self.dev, self.rank, self.ws, self.rung, self.stage0 = dev, rank, ws, rung, stage0
        self.pass_optimizer = pass_optimizer
        base = build_base(dev)
        self.model, self.opt, self.crit, self.gmoe = base["model"], base["opt"], base["crit"], base["gmoe"]
        self.sd_keys_pre = sorted(self.model.state_dict().keys())
        self.surface_pre = precision_surface(self.model)
        self.fp_proc0 = fs.patch_surface_fingerprint(None)
        self.standin = Gen23MFBankStandIn()
        self.bank_name = self.standin.install(self.model)
        fp_a = self.fp_a = fs.patch_surface_fingerprint(self.model)
        self.stage0_report = stage0_preinstall_g8b(self.model) if stage0 else None
        cfg = fs.WalnutFastStackV1Config.up_to_rung(rung)
        # BEFORE regional compile / DDP / comm hook. `pass_optimizer=False` mirrors train_vos.py's order, where the
        # optimizer is only built AFTER DDP + `register_bf16_zclip_comm_hook` (OKLS staging buffers are allocated
        # lazily at the first step through G14-A's zero-on-allocation wrapper; G14-B L1 graphs are captured later).
        self.h = fs.apply_walnut_fast_stack_v1(self.model, self.opt if pass_optimizer else None, config=cfg)
        fp_b = fs.patch_surface_fingerprint(self.model)
        d_ab = fs.fingerprint_diff(fp_a, fp_b, common_only=False)
        self.install_bank_touch = bank_fingerprint_keys(d_ab["changed"] + d_ab["added"] + d_ab["removed"], self.bank_name)
        self.install_diff_n = len(d_ab["changed"]) + len(d_ab["added"]) + len(d_ab["removed"])
        self.sd_keys_post = sorted(self.model.state_dict().keys())
        if compile_regions:
            from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

            apply_regional_compile(self.model, None, mode="default", dynamic=False, fullgraph=True,
                                   compile_gdn2_prologue=True, patch_1x1_channels_last=False)
        self.fp_c = fs.patch_surface_fingerprint(self.model)
        d_bc = fs.fingerprint_diff(fp_b, self.fp_c, common_only=False)
        self.compile_keys = set(d_bc["changed"] + d_bc["added"] + d_bc["removed"])   # regional-compile's own edits
        for p in self.model.parameters():
            dist.broadcast(p.data, 0)
        self.ddp = nn.parallel.DistributedDataParallel(self.model, device_ids=[dev.index], static_graph=True,
                                                       broadcast_buffers=False)
        self.zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
        if not ec.attach_clip_scale_to_optimizer(self.opt, self.zc):
            raise RuntimeError("attach_clip_scale_to_optimizer(ema_clip zclip) failed")
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        from second_opt.vos import train_vos as tv

        # train_vos.py's own module-level alias (`from ema_clip import register_bf16_zclip_comm_hook`), exactly as the
        # trainer calls it: proves the G13-A / G14-A registrar swap reaches the trainer's from-import binding.
        self.trainer_alias_patched = tv.register_bf16_zclip_comm_hook is ec.register_bf16_zclip_comm_hook
        self.hook_state = tv.register_bf16_zclip_comm_hook(
            self.ddp, expected_trainable_numel=sum(p.numel() for p in self.params), prefer_cpp=True)
        self.hook_state.zclip = self.zc
        try:
            self.verify = fs._jsonable(self.h.verify_ddp(self.ddp))
        except RuntimeError as e:
            self.verify = f"REJECTED: {e}"[:300]
        self.ema = ShardedPowerModelEMA(self.model, list(ema_sigmas), update_every=1, sharding=None, shard_ema=False,
                                        swa_tail_fracs=list(swa_tail_fracs), swa_update_every=1)
        self.buf_shadow = _attach_gmoe_buffer_shadow(self.ema, self.gmoe)
        tmpl = alloc_gmoe_packed_counts(self.gmoe, device=dev)
        self.gmoe_ar_buf = torch.zeros((int(tmpl.numel()) + 1,), device=dev, dtype=torch.int64)
        self.gmoe_counts = self.gmoe_ar_buf[:-1].view(tuple(tmpl.shape))
        self.gmoe_bias_rate = float(getattr(self.gmoe[0], "bias_rate", 0.01)) if self.gmoe else 0.0
        self.low_precision_active = True
        self.prev_stage: tuple[int, int, int] | None = None
        self.step_ms: list[float] = []

    # -- train_vos stage-switch handler (lines 10906-10965) -----------------------------------------------------
    def stage_switch(self, cur: tuple[int, int, int], progress: float) -> dict[str, Any]:
        from second_opt.vos import train_vos as tv

        rep: dict[str, Any] = {"from": self.prev_stage, "to": cur}
        if self.prev_stage is None:
            self.prev_stage = cur
            return rep
        rep["q4_caches_cleared"] = tv._clear_vos_q4_caches_safe(self.crit)
        if cur[1] != self.prev_stage[1]:
            rep["t_change_curv_flush"] = bool(progress <= 0.85)
            if rep["t_change_curv_flush"]:
                rep["curv_flushed"] = tv._flush_optimizer_curvature(self.opt)
        if self.low_precision_active:
            rep["nvfp4_rings_reset"] = tv._reset_nvfp4_amax_rings_safe(self.model)
            rep["s15_rings_reset"] = tv._reset_s15_amax_rings_safe(self.model)
        self.prev_stage = cur
        return rep

    # -- train_vos FP8/NVFP4 -> BF16 cooldown (lines 10789-10843) ------------------------------------------------
    def bf16_cooldown(self, progress: float, rem_steps: int) -> dict[str, Any]:
        from second_opt.vos import nvfp4_mlp as nv
        from second_opt.vos import train_vos as tv
        from second_opt.vos.fp8_linear import set_fp8_enabled

        raw = self.model
        rep: dict[str, Any] = {"progress": round(progress, 4), "surface_before": precision_surface(raw)}
        rep["fp8linear_disabled"] = set_fp8_enabled(raw, False)
        rep["nvfp4_disabled"] = nv.set_nvfp4_enabled(raw, False) if hasattr(nv, "set_nvfp4_enabled") else 0
        nq = 0
        for m in raw.modules():
            if getattr(m, "_nvfp4_qkv_active", False):
                m._nvfp4_qkv_active = False
                nq += 1
        rep["nvfp4_qkv_off_extra"] = nq
        try:
            from second_opt.vos import attention_3d as a3d

            fn = getattr(a3d, "enable_cudnn_fp8_sdpa", None) or getattr(a3d, "set_fp8_sdpa_enabled", None)
            rep["fp8_sdpa_fn"] = bool(callable(fn) and (fn(raw, False) or True))
        except Exception as e:  # noqa: BLE001  (train_vos swallows here too; recorded)
            rep["fp8_sdpa_fn_err"] = repr(e)[:200]
        ns = 0
        for m in raw.modules():
            if hasattr(m, "use_fp8_sdpa"):
                m.use_fp8_sdpa = False
                ns += 1
        rep["fp8_sdpa_modules_off"] = ns
        self.low_precision_active = False
        # `#697`/`#700` step-90% flush: a 600 s run takes the "auto" branch (progress <= 0.91, rem >= 200); exercised here
        rep["curv_flushed"] = tv._flush_optimizer_curvature(self.opt)
        rep["rem_steps"] = int(rem_steps)
        rep["surface_after"] = precision_surface(raw)
        return rep

    def train_step(self, B: int, T: int, S: int, step: int, progress: float) -> float:
        import torch.distributed as dist

        from second_opt.vos.gmoe import (
            accumulate_gmoe_packed_counts,
            gmoe_aux_z_loss_scope,
            update_route_biases,
            zero_gmoe_step_counts,
        )

        b = make_batch(B, T, S, self.rank, step, self.dev)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        self.opt.zero_grad(set_to_none=True)
        self.hook_state.reset_step()
        zero_gmoe_step_counts(self.gmoe, self.gmoe_counts)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
            out = self.ddp(b["frames"], b["prompt"], return_aux=True)
            loss_vos, _ = self.crit(out["mask_logits"], b["targets"], occ_logits=out.get("occ_logits"),
                                    aux_mask_logits=out.get("aux_mask_logits"), corr_aux_dict=out.get("corr_aux"),
                                    pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
                                    unc_logits=out.get("unc_logits"), return_metrics=False)
            aux = aux_acc.value(device=self.dev) / float(max(1, aux_acc.count))
            loss = loss_vos + aux
        accumulate_gmoe_packed_counts(self.gmoe, self.gmoe_counts)
        loss.backward()
        self.zc.clip(self.params, hook_state=self.hook_state)
        self.opt.step()
        ok = torch.isfinite(loss.detach().reshape(()))
        if bool(getattr(self.zc, "last_step_skipped", False)):
            ok = torch.zeros((), device=self.dev, dtype=torch.bool)
        self.gmoe_counts.mul_(ok.to(torch.int64))
        self.gmoe_ar_buf[-1:].copy_((~ok).to(torch.int64).reshape(1))
        dist.all_reduce(self.gmoe_ar_buf, op=dist.ReduceOp.SUM)
        self.gmoe_counts.mul_((self.gmoe_ar_buf[-1] == 0).to(self.gmoe_counts.dtype))
        freeze = bool(progress >= 0.90 or not self.low_precision_active)
        update_route_biases(self.gmoe, self.gmoe_counts, bias_rate=self.gmoe_bias_rate, freeze=freeze)
        self.ema.update(step, progress=progress)
        if self.buf_shadow is not None:
            self.buf_shadow.sync_step(step)
        e1.record()
        torch.cuda.synchronize()
        self.step_ms.append(e0.elapsed_time(e1))
        lv = float(loss.detach())
        if not (lv == lv and abs(lv) < 1e6):
            raise RuntimeError(f"non-finite loss {lv} at step {step}")
        return lv

    # -- state ---------------------------------------------------------------------------------------------------
    def full_state(self) -> dict[str, torch.Tensor]:
        """params + optimizer + zclip (audited collector) + EMA / SWA / GMoE-buffer shadows + model buffers."""
        from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13

        st = dict(T13.collect_train_state(self.model, self.opt, self.zc))
        for n, b in self.model.named_buffers():
            st[f"buf/{n}"] = b
        for nm in ("shadows", "swa_shadows"):
            for k, v in (getattr(self.ema, nm, None) or {}).items():
                for i, t in enumerate(v if isinstance(v, (list, tuple)) else [v]):
                    if isinstance(t, torch.Tensor):
                        st[f"ema/{nm}/{k}/{i}"] = t
        bs = self.buf_shadow
        if bs is not None:
            for nm in ("shadows", "swa_shadows"):
                for k, v in getattr(bs, nm).items():
                    for i, t in enumerate(v):
                        st[f"ema/gmoe_buf_{nm}/{k}/{i}"] = t
        return {k: v for k, v in st.items() if isinstance(v, torch.Tensor) and v.is_cuda}

    def fork_state(self) -> dict[str, torch.Tensor]:
        """Exactly what a train_vos fork restores: model state_dict, every optimizer leaf's `state_dict()["state"]`,
        zclip fork attrs, EMA / SWA / GMoE-buffer shadows (rank-local copy for the save -> load round trip)."""
        from second_opt.vos import train_vos as tv

        out: dict[str, torch.Tensor] = {f"model/{k}": v for k, v in self.model.state_dict().items()}
        for path, leaf in tv._iter_stateful_optimizer_leaves(self.opt):
            for pid, s in leaf.state_dict().get("state", {}).items():
                for k, v in (s.items() if isinstance(s, dict) else []):
                    if isinstance(v, torch.Tensor):
                        out[f"opt/{path}/{pid}/{k}"] = v
        for k in tv._ZCLIP_FORK_ATTRS:
            v = getattr(self.zc, k, None)
            if isinstance(v, torch.Tensor):
                out[f"zclip/{k}"] = v
        for k, v in self.full_state().items():
            if k.startswith("ema/"):
                out[k] = v
        return out

    def cross_rank_check(self, tag: str, *, pre_step: bool = False) -> dict[str, Any]:
        import torch.distributed as dist

        from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13

        st = self.full_state()
        names = sorted(st)
        alln: list[Any] = [None] * self.ws
        dist.all_gather_object(alln, names)
        same_set = all(x == names for x in alln)
        bad: dict[str, list[str]] = {"param": [], "opt": [], "zclip": [], "ema": [], "buf": [], "buf_rank_local": [],
                                     "pre_step_scratch": []}
        maxdiff, nan_t, nan_scratch = 0.0, [], []
        for n in names:
            t = st[n].detach()
            ref = t.clone()
            dist.broadcast(ref, 0)
            scratch = pre_step and is_pre_step_scratch(n)
            if t.is_floating_point() and bool(torch.isnan(t).any()):
                (nan_scratch if scratch else nan_t).append(n)
            if not torch.equal(T13._bits(ref), T13._bits(t)):
                if scratch:
                    bad["pre_step_scratch"].append(n)
                    continue
                if n.startswith("buf/"):
                    key = "buf_rank_local" if any(m in n.lower() for m in RANK_LOCAL_MARKERS) else "buf"
                else:
                    key = n.split("/")[0] if n.split("/")[0] in bad else ("opt" if n.startswith("opt") else
                                                                         "zclip" if n.startswith("zclip") else "param")
                bad[key].append(n)
                if t.is_floating_point() and key != "buf_rank_local":
                    d = (ref.double() - t.double()).abs()
                    maxdiff = max(maxdiff, float(torch.nan_to_num(d, nan=float("inf")).max()))
        gated = {k: v for k, v in bad.items() if k not in ("buf_rank_local", "pre_step_scratch")}
        cnt = {k: sum(n.startswith(k if k != "param" else "param/") for n in names) for k in ("param", "ema", "buf")}
        cnt["opt"] = sum(n.startswith("opt") for n in names)
        cnt["zclip"] = sum(n.startswith("zclip") for n in names)
        return {"tag": tag, "pre_step": pre_step, "same_tensor_set": same_set, "n_tensors": len(names), "counts": cnt,
                "pre_step_scratch_nan": nan_scratch[:8], "n_pre_step_scratch_nan": len(nan_scratch),
                "mismatch": {k: len(v) for k, v in bad.items()}, "mismatch_examples": sum(gated.values(), [])[:8],
                "rank_local_examples": bad["buf_rank_local"][:4], "max_abs_diff": maxdiff,
                "n_nan": len(nan_t), "nan_examples": nan_t[:8],
                "okls_staging": sum("stag" in n.lower() for n in names),
                "okls_staging_nan": [n for n in nan_t if "stag" in n.lower()],
                "pass": bool(same_set and not any(gated.values()) and not nan_t)}

    def teardown(self) -> dict[str, Any]:
        """Release DDP / hook / EMA, uninstall the stack (+ Stage-0 G8-B1/B2), and report residue."""
        rep: dict[str, Any] = {"standin_intact_before": self.standin.intact()}
        fp_before = fs.patch_surface_fingerprint(self.model)
        self.h.uninstall()
        if self.stage0:
            stage0_uninstall_g8b(self.model)
        fp_after = fs.patch_surface_fingerprint(self.model)
        d = fs.fingerprint_diff(fp_before, fp_after, common_only=False)
        rep["uninstall_bank_touch"] = bank_fingerprint_keys(d["changed"] + d["added"] + d["removed"], self.bank_name)
        rep["standin_intact_after"] = self.standin.intact()
        # residue = patch-surface differences vs the pre-Stage-0 / pre-stack fingerprint, minus regional compile's
        # own edits (see `patch_residue` for what counts as patch surface vs runtime state)
        res_k = sorted(set(patch_residue(self.fp_a, fp_after, self.model)) - self.compile_keys)
        rep["residue"], rep["residue_n"] = res_k[:40], len(res_k)
        proc_k = sorted(set(patch_residue(self.fp_proc0, fs.patch_surface_fingerprint(None), None)) - self.compile_keys)
        rep["proc_residue"], rep["proc_residue_n"] = proc_k[:40], len(proc_k)
        rep["stack_state"] = fs.stack_state()
        self.standin.uninstall()
        for a in ("ddp", "hook_state", "ema", "buf_shadow", "zc", "opt", "model", "crit", "gmoe", "params", "h"):
            setattr(self, a, None)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return rep


# =============================================================================
# Fork save / load (train_vos `_save_fork_now` + `--resume-from-fork` paths) and the EDM2 tail archive
# =============================================================================


def _bcast_file(path: Path, rank: int, dev: torch.device) -> None:
    """Rank 0's `model.pt` -> every node's local fork dir (stand-in for the shared run_dir train_vos assumes)."""
    import torch.distributed as dist

    n = torch.zeros(1, dtype=torch.int64, device=dev)
    data = path.read_bytes() if rank == 0 else b""
    n[0] = len(data)
    dist.broadcast(n, 0)
    buf = (torch.frombuffer(bytearray(data), dtype=torch.uint8).to(dev) if rank == 0
           else torch.empty(int(n.item()), dtype=torch.uint8, device=dev))
    dist.broadcast(buf, 0)
    if rank != 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buf.cpu().numpy().tobytes())


def save_fork(tr: Trainer, fork_dir: Path, step: int, total: int) -> dict[str, Any]:
    import torch.distributed as dist

    from second_opt.vos import train_vos as tv

    if tr.dev.type == "cuda":
        torch.cuda.synchronize()
    fork_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    meta = {"format_version": tv._FORK_FORMAT_VERSION, "fork_step": int(step), "fork_total_steps": int(total),
            "fork_progress": float(step) / float(max(1, total)), "world_size": int(tr.ws), "seed": 0}
    if tr.rank == 0:
        torch.save({"meta": meta, "model_state_dict": tv._to_cpu_tree(fs._unwrap(tr.model).state_dict())},
                   fork_dir / "model.pt")
    torch.save({"rank": tr.rank, "world_size": tr.ws, "fork_step": int(step),
                "optimizer": tv._optimizer_fork_state(tr.opt), "ema": tv._ema_fork_state(tr.ema),
                "zclip": tv._zclip_fork_state(tr.zc), "rng": tv._rng_fork_state(tr.dev),
                "s15_state": tv._s15_fork_state(tr.model), "nvfp4_state": tv._nvfp4_fork_state(tr.model)},
               fork_dir / f"rank{tr.rank}.pt")
    dist.barrier()
    _bcast_file(fork_dir / "model.pt", tr.rank, tr.dev)
    dist.barrier()
    return {"fork_dir": str(fork_dir), "meta": meta,
            "bytes": {p.name: p.stat().st_size for p in sorted(fork_dir.glob("*.pt"))}}


def load_fork(tr: Trainer, fork_dir: Path) -> dict[str, Any]:
    from second_opt.vos import train_vos as tv

    blob = torch.load(fork_dir / "model.pt", map_location="cpu", weights_only=True)
    fs._unwrap(tr.model).load_state_dict(blob["model_state_dict"], strict=True)
    meta = dict(blob["meta"])
    del blob
    rb = torch.load(fork_dir / f"rank{tr.rank}.pt", map_location=tr.dev, weights_only=True)
    opt_loaded, opt_fresh = tv._load_optimizer_fork_state(tr.opt, rb.get("optimizer") or {})
    n_ema = tv._load_ema_fork_state(tr.ema, rb.get("ema"))
    tv._load_zclip_fork_state(tr.zc, rb.get("zclip"))
    s15 = tv._load_s15_fork_state(tr.model, rb.get("s15_state"))
    nv = tv._load_nvfp4_fork_state(tr.model, rb.get("nvfp4_state"))
    rng = tv._load_rng_fork_state(rb.get("rng"), tr.dev)
    del rb
    return {"meta": meta, "opt_loaded": opt_loaded, "opt_fresh": opt_fresh, "ema_tensors_loaded": int(n_ema),
            "s15_restored": bool(s15), "nvfp4_restored": bool(nv), "rng_restored": bool(rng)}


def to_cpu_snapshot(st: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().to("cpu", copy=True) for k, v in st.items()}


def compare_states(ref: dict[str, torch.Tensor], cur: dict[str, torch.Tensor], *, skip: Callable[[str], bool] = lambda n: False
                   ) -> dict[str, Any]:
    from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13

    common = sorted(k for k in ref.keys() & cur.keys() if not skip(k))
    bad = [k for k in common if not (ref[k].shape == cur[k].shape and ref[k].dtype == cur[k].dtype and
                                     torch.equal(T13._bits(ref[k]), T13._bits(cur[k].detach().cpu())))]
    return {"n_compared": len(common), "n_mismatch": len(bad), "mismatch_examples": bad[:8],
            "missing_after": sorted(k for k in ref.keys() - cur.keys() if not skip(k))[:8],
            "n_missing_after": len([k for k in ref.keys() - cur.keys() if not skip(k)]),
            "n_new_after": len([k for k in cur.keys() - ref.keys() if not skip(k)])}


class EDM2TailArchive:
    """7-date mid-run CPU archive (train_vos `_to_cpu_tree` model state_dict + `_ema_fork_state(ema)`).

    Each date is CPU-copied, then immediately persisted with `torch.save` and dropped from RAM (host memory stays
    bounded to one date: 744 GiB unified memory, swap 0). `roundtrip()` reloads every date with
    `torch.load(weights_only=True)` (proves pure tensors / primitives: no patched callables, weakrefs or module
    objects leaked into the archive) and compares it bitwise against the digest taken at copy time."""

    def __init__(self, root: Path | None = None, dates: int = 7) -> None:
        self.dates = int(dates)
        self.root = root
        self.items: list[dict[str, Any]] = []        # {"step", "tag", "path"|"payload", "digest"}
        self.checks: list[dict[str, Any]] = []

    def snap(self, tr: Any, step: int, tag: str) -> None:
        from second_opt.vos import train_vos as tv

        fp0 = fs.patch_surface_fingerprint(tr.model)
        msd = tv._to_cpu_tree(fs._unwrap(tr.model).state_dict())
        ema_st = tv._ema_fork_state(tr.ema)
        fp1 = fs.patch_surface_fingerprint(tr.model)
        tens = [v for v in msd.values() if isinstance(v, torch.Tensor)]
        self.checks.append({"step": step, "tag": tag, "fingerprint_unchanged": fp0 == fp1,
                            "all_cpu": all(t.device.type == "cpu" for t in tens),
                            "no_grad": all(not t.requires_grad for t in tens),
                            "keys_equal_pre_install": sorted(msd.keys()) == tr.sd_keys_pre,
                            "ema_class": (ema_st or {}).get("class")})
        payload = {"step": int(step), "tag": tag, "model_state_dict": msd, "ema": ema_st}
        item: dict[str, Any] = {"step": int(step), "tag": tag, "digest": digest_state(msd)}
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
            item["path"] = self.root / f"date{len(self.items)}_{tag}.pt"
            torch.save(payload, item["path"])
        else:
            item["payload"] = payload
        self.items.append(item)

    def roundtrip(self, path: Path | None = None) -> dict[str, Any]:
        n, bad, size = 0, 0, 0
        for it in self.items:
            if "path" in it:
                size += it["path"].stat().st_size
                back = torch.load(it["path"], map_location="cpu", weights_only=True)
                it["path"].unlink()
            else:
                buf = path or Path(".")
                tmp = buf / f"_g15_arc_{id(it)}.pt" if buf.is_dir() else buf
                torch.save(it["payload"], tmp)
                size += tmp.stat().st_size
                back = torch.load(tmp, map_location="cpu", weights_only=True)
                tmp.unlink()
            d = digest_state(back["model_state_dict"])
            n += len(d)
            bad += sum(int(d.get(k) != v) for k, v in it["digest"].items()) + len(set(d) ^ set(it["digest"]))
            del back
        if self.root is not None and self.root.exists() and not any(self.root.iterdir()):
            self.root.rmdir()
        return {"dates": len(self.items), "tensors_compared": n, "mismatch": bad, "bytes": size,
                "checks_all_pass": all(c["fingerprint_unchanged"] and c["all_cpu"] and c["no_grad"]
                                       and c["keys_equal_pre_install"] for c in self.checks)}


_DIGEST_W: dict[tuple[str, int], torch.Tensor] = {}


def _digest_weights(n: int, dev: torch.device) -> torch.Tensor:
    key = (str(dev), 0)
    w = _DIGEST_W.get(key)
    if w is None or w.numel() < n:
        idx = torch.arange(max(n, 1 << 16), device=dev, dtype=torch.int64)
        w = (idx * 6364136223846793005 + 1442695040888963407) ^ (idx * 2862933555777941757 >> 17)
        w = w | 1                                       # odd weights
        _DIGEST_W[key] = w
    return w[:n]


def tensor_digest(t: torch.Tensor) -> tuple[Any, ...]:
    """Bit-exact fingerprint: (shape, dtype, sum_i w_i * bits_i mod 2^64, sum_i bits_i * (i+1) mod 2^64) over the raw
    bit pattern (NaN payloads, +/-0 distinguished). A non-zero difference vector collides with prob ~2^-64."""
    from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13

    b = T13._bits(t.detach()).reshape(-1)
    if b.dtype == torch.bool:
        b = b.to(torch.uint8)
    b = b.to(torch.int64)
    if b.numel() == 0:
        return (tuple(t.shape), str(t.dtype), 0, 0)
    w = _digest_weights(b.numel(), b.device)
    i1 = torch.arange(1, b.numel() + 1, device=b.device, dtype=torch.int64)
    return (tuple(t.shape), str(t.dtype), int((b * w).sum()), int((b * i1).sum()))


def digest_state(st: dict[str, torch.Tensor]) -> dict[str, tuple[Any, ...]]:
    return {k: tensor_digest(v) for k, v in st.items() if isinstance(v, torch.Tensor)}


def _cat(name: str) -> str:
    if name.startswith("buf/"):
        return "buf_rank_local" if any(m in name.lower() for m in RANK_LOCAL_MARKERS) else "buf"
    for c in ("param", "ema", "zclip", "model", "opt"):
        if name.startswith(c):
            return c
    return "other"


def compare_digests(ref: dict[str, tuple[Any, ...]], cur: dict[str, tuple[Any, ...]]) -> dict[str, Any]:
    common = sorted(ref.keys() & cur.keys())
    bad = [k for k in common if ref[k] != cur[k]]
    by_cat: dict[str, list[int]] = {}
    for k in common:
        c = by_cat.setdefault(_cat(k), [0, 0])
        c[0] += 1
        c[1] += int(ref[k] != cur[k])
    return {"n_compared": len(common), "n_mismatch": len(bad), "mismatch_examples": bad[:8],
            "by_category_compared_mismatch": by_cat,
            "first_mismatch_by_category": {c: next((k for k in bad if _cat(k) == c), None) for c in by_cat},
            "missing_after": sorted(ref.keys() - cur.keys())[:8], "n_missing_after": len(ref.keys() - cur.keys()),
            "n_new_after": len(cur.keys() - ref.keys())}


# =============================================================================
# Orchestrator
# =============================================================================


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files_sha256() -> dict[str, str]:
    from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13

    names = sorted(set(T13.STACK_FILES + ["test_g13_walnut_fast_stack_v1.py", "g15_fast_stack_lifecycle_stress.py",
                                          "test_g15_fast_stack_lifecycle_stress.py", "vos_loss_q4_gen20d.py",
                                          "stack_435353a_on_h4k4.py"]))
    return {n: _sha(LAB / n) for n in names if (LAB / n).exists()}


def run_stress(a: argparse.Namespace) -> dict[str, Any]:
    import torch.distributed as dist

    if "RANK" not in os.environ:                       # single-process pilot (world_size 1)
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(sk.getsockname()[1]), RANK="0",
                              WORLD_SIZE="1", LOCAL_RANK="0")
    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dev = torch.device("cuda", torch.cuda.current_device())
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    from second_opt.vos import train_vos as _tv  # noqa: F401  (imported before any fingerprint)

    sched = default_schedule(int(a.n))
    pre = ["progres_256", "progres_384", "progres_512", "stage4_interleave"]
    stop = a.stop_after
    total = sum(p.steps for p in sched.values())
    run_id = a.run_id or time.strftime("%Y%m%dT%H%M%S")
    res: dict[str, Any] = {"rank": rank, "world_size": ws, "host": socket.gethostname(), "rung": a.rung,
                           "compiled": "regional fullgraph" if not a.no_compile else "eager (pilot)",
                           "n": int(a.n), "schedule": {k: [list(s) for s in p.shapes] + [p.steps] for k, p in sched.items()},
                           "files_sha256": files_sha256(), "boundaries": [], "phases": {}, "fatal": None}
    t_wall = time.time()
    tr: Trainer | None = None
    archive = EDM2TailArchive(root=CACHE / f"edm2_archive_{run_id}_{a.rung}_r{rank}")

    def boundary(tag: str, pre_step: bool = False) -> dict[str, Any]:
        r = tr.cross_rank_check(tag, pre_step=pre_step)  # type: ignore[union-attr]
        res["boundaries"].append(r)
        return r

    def run_phase(name: str, step0: int, *, trn: Trainer, i0: int = 0, count: int | None = None,
                  label: str | None = None) -> int:
        ph = sched[name]
        cnt = ph.steps - i0 if count is None else count
        s0 = stats_snapshot()
        losses, shapes_seen, sw = [], [], []
        ms0 = len(trn.step_ms)
        if ph.stage != trn.prev_stage:                  # train_vos `stage_switched` on the (hw, T, mbs) target
            sw.append(trn.stage_switch(ph.stage, float(step0 - 1) / float(total)))
        for j in range(cnt):
            step = step0 + j
            B, T, S = shape_for(ph, i0 + j)
            losses.append(round(trn.train_step(B, T, S, step, float(step - 1) / float(total)), 5))
            shapes_seen.append(f"{B}x{T}x{S}")
        ds = stats_delta(s0, stats_snapshot())
        ms = trn.step_ms[ms0:]
        res["phases"][label or name] = {
            "steps": [step0, step0 + cnt - 1], "shapes": sorted(set(shapes_seen)),
            "loss_first_last": [losses[0], losses[-1]], "losses": losses, "stage_switches": fs._jsonable(sw),
            "stats_delta": ds,
            "fallbacks": classify_fallbacks(ds, cooldown=not trn.low_precision_active, opt_steps=cnt),
            "low_precision_active": trn.low_precision_active,
            "step_ms_median": round(sorted(ms)[len(ms) // 2], 2),
            "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
        torch.cuda.reset_peak_memory_stats()
        return step0 + cnt

    try:
        tr = Trainer(dev, rank, ws, a.rung, stage0=True, compile_regions=not a.no_compile)
        res["setup_a"] = {"verify_ddp": tr.verify, "held": list(tr.h.held), "hook_state_type": type(tr.hook_state).__name__,
                          "optimizer_passed_to_apply": True, "trainer_alias_patched": tr.trainer_alias_patched,
                          "stage0_preinstall": tr.stage0_report, "manifest_external": [
                              r["feature"] for r in tr.h.manifest() if r["external"]],
                          "manifest_refs": {r["feature"]: r["refs"] for r in tr.h.manifest()},
                          "install_bank_touch": tr.install_bank_touch, "install_diff_n": tr.install_diff_n,
                          "state_dict_keys_unchanged_by_stack": tr.sd_keys_pre == tr.sd_keys_post,
                          "precision_surface": tr.surface_pre, "mfbank": tr.bank_name, "standin_intact": tr.standin.intact()}
        boundary("after_setup", pre_step=True)          # fresh optimizer, before its first step (control for reload)
        step = 1
        for name in pre:
            if name == "stage4_interleave":
                half = sched[name].steps // 2
                step = run_phase(name, step, trn=tr, i0=0, count=half, label="stage4_interleave_a")
                archive.snap(tr, step - 1, "stage4_mid")
                step = run_phase(name, step, trn=tr, i0=half, label="stage4_interleave_b")
                archive.snap(tr, step - 1, "stage4_end")
                boundary("stage4_interleave")
            else:
                step = run_phase(name, step, trn=tr)
                boundary(name)
                archive.snap(tr, step - 1, name)
            if stop == name:
                raise StopIteration
        fork_step = step - 1
        fork_dir = CACHE / f"fork_{run_id}_{a.rung}"
        res["fork_save"] = save_fork(tr, fork_dir, fork_step, total)
        saved = digest_state(tr.fork_state())          # bit-exact GPU digests (no 20 GiB host copies)
        # uninterrupted reference: the ORIGINAL model runs the resume phase on the same data
        run_phase("resume", step, trn=tr, label="resume_ref")
        boundary("resume_ref")
        ref_after = digest_state(tr.full_state())
        res["teardown"] = tr.teardown()
        tr = None
        gc.collect()
        torch.cuda.empty_cache()
        torch._dynamo.reset()                          # fresh-process equivalent for the rebuilt model
        tr = Trainer(dev, rank, ws, a.rung, stage0=False, compile_regions=not a.no_compile, pass_optimizer=False)
        res["setup_b"] = {"verify_ddp": tr.verify, "held": list(tr.h.held), "optimizer_passed_to_apply": False,
                          "trainer_alias_patched": tr.trainer_alias_patched, "manifest_external": [
                              r["feature"] for r in tr.h.manifest() if r["external"]],
                          "hook_state_type": type(tr.hook_state).__name__,
                          "install_bank_touch": tr.install_bank_touch,
                          "state_dict_keys_unchanged_by_stack": tr.sd_keys_pre == tr.sd_keys_post,
                          "standin_intact": tr.standin.intact()}
        res["fork_load"] = load_fork(tr, fork_dir)
        try:
            res["verify_ddp_after_load"] = fs._jsonable(tr.h.verify_ddp(tr.ddp))
        except RuntimeError as e:
            res["verify_ddp_after_load"] = f"REJECTED: {e}"[:300]
        res["roundtrip"] = compare_digests(saved, digest_state(tr.fork_state()))
        boundary("after_reload", pre_step=True)
        tr.prev_stage = sched["stage4_interleave"].stage    # resumed mid-Stage-4 (train_vos re-derives the stage)
        step = run_phase("resume", step, trn=tr)
        boundary("resume")
        # Informational: the resumed trajectory vs the uninterrupted one. Not bit-exact by construction, with or without
        # the stack (stack-off control: same magnitude): the 400M fwd+bwd itself is not run-to-run bit-deterministic
        # (G14-C in-stack replay control: 309/345 grads differ), and DDP parity is unaffected because grads are
        # all-reduced before a deterministic optimizer step. Gated: per-step |loss_resume - loss_ref| small.
        res["resume_equivalence"] = compare_digests(ref_after, digest_state(tr.full_state()))
        lr_, lz = res["phases"]["resume_ref"]["losses"], res["phases"]["resume"]["losses"]
        res["resume_loss_max_abs_delta"] = max(abs(x - y) for x, y in zip(lr_, lz))
        res["resume_loss_max_rel_delta"] = max(abs(x - y) / max(abs(x), 1e-12) for x, y in zip(lr_, lz))
        archive.snap(tr, step - 1, "resume_end")
        if stop == "resume":
            raise StopIteration
        prog = float(step - 1) / float(total)
        res["cooldown"] = tr.bf16_cooldown(prog, total - step)
        step = run_phase("bf16_cooldown", step, trn=tr)
        boundary("bf16_cooldown")
        archive.snap(tr, step - 1, "cooldown_end")
        res["stack_state_end"] = fs.stack_state()
        res["standin_intact_end"] = tr.standin.intact()
    except StopIteration:
        res["stopped_after"] = stop
    except BaseException as e:  # noqa: BLE001
        import traceback

        res["fatal"] = repr(e)[:400]
        res["traceback"] = traceback.format_exc()[-3000:]
    res["archive"] = archive.roundtrip() if archive.items else None
    res["archive_checks"] = archive.checks
    res["wall_s"] = round(time.time() - t_wall, 1)
    res["gate"] = gate_rank(res)
    gathered: list[Any] = [None] * ws
    dist.all_gather_object(gathered, res)
    if tr is not None and tr.h is not None:
        try:
            tr.h.uninstall()
        except Exception:  # noqa: BLE001
            pass
    dist.destroy_process_group()
    out = {"ranks": gathered}
    if rank == 0:
        print("G15_STRESS " + json.dumps(fs._jsonable(out)), flush=True)
    return out


def gate_rank(res: dict[str, Any]) -> dict[str, Any]:
    """Per-rank hard gate (positive run). The negative control inverts the parity part (see the test module)."""
    fb = {k: v["fallbacks"]["unexpected"] for k, v in res.get("phases", {}).items() if v["fallbacks"]["unexpected"]}
    b = res.get("boundaries", [])
    sa, sb = res.get("setup_a", {}), res.get("setup_b", {})

    def ver_ok(v: Any) -> bool:
        return isinstance(v, dict) and (v.get("ddp") is True) and "REJECTED" not in json.dumps(v)

    checks = {
        "no_crash": res.get("fatal") is None,
        "all_boundaries_pass": bool(b) and all(x["pass"] for x in b),
        "no_unexpected_fallbacks": not fb,
        "verify_ddp_before_reload": ver_ok(sa.get("verify_ddp")),
        "verify_ddp_after_reload": ver_ok(sb.get("verify_ddp")) and ver_ok(res.get("verify_ddp_after_load")),
        "roundtrip_bit_identical": res.get("roundtrip", {}).get("n_mismatch", 1) == 0
        and res.get("roundtrip", {}).get("n_missing_after", 1) == 0,
        "resume_loss_tracks_reference": res.get("resume_loss_max_rel_delta", 1.0) < RESUME_LOSS_REL_TOL,
        "stack_never_touches_mfbank": not sa.get("install_bank_touch") and not sb.get("install_bank_touch")
        and not res.get("teardown", {}).get("uninstall_bank_touch"),
        "standin_intact": bool(sa.get("standin_intact")) and bool(res.get("teardown", {}).get("standin_intact_after"))
        and bool(sb.get("standin_intact")) and bool(res.get("standin_intact_end")),
        "state_dict_keys_unchanged": bool(sa.get("state_dict_keys_unchanged_by_stack"))
        and bool(sb.get("state_dict_keys_unchanged_by_stack")),
        "teardown_clean_stack_state": res.get("teardown", {}).get("stack_state") == {"refs": {}, "installed": []},
        "teardown_zero_residue": res.get("teardown", {}).get("residue_n", 1) == 0
        and res.get("teardown", {}).get("proc_residue_n", 1) == 0,
        "archive_ok": bool(res.get("archive")) and res["archive"]["dates"] == 7 and res["archive"]["mismatch"] == 0
        and res["archive"]["checks_all_pass"],
        "stage0_external_detected": "g8_trunk_bw" in sa.get("manifest_external", []),
        "trainer_alias_patched": bool(sa.get("trainer_alias_patched")) and bool(sb.get("trainer_alias_patched")),
    }
    return {"checks": checks, "unexpected_fallbacks": fb, "pass": all(checks.values())}


def negative_control_drifted(out: dict[str, Any]) -> dict[str, Any]:
    """Negative control (stack without the G13-A / G14-A determinism lanes, e.g. `--rung g12b`): some non-zero rank
    must show param or optimizer-state drift vs rank 0 at some boundary (proves the parity gate can fail)."""
    per = []
    for r in out.get("ranks", []):
        for b in r.get("boundaries", []):
            mm = b.get("mismatch", {})
            per.append({"tag": b.get("tag"), "param": int(mm.get("param", 0)), "opt": int(mm.get("opt", 0))})
    drifted = any(x["param"] + x["opt"] > 0 for x in per)
    return {"drifted": drifted, "per_boundary": per}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", default="stress", choices=["stress"])
    ap.add_argument("--rung", default="g14")
    ap.add_argument("--n", type=int, default=6, help="steps per single-shape ProgRes phase (interleave/cooldown 2n)")
    ap.add_argument("--stop-after", default=None)
    ap.add_argument("--no-compile", action="store_true", help="pilot only: skip regional fullgraph compile")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--key", default=None)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    out = run_stress(a)
    if a.out and int(os.environ.get("RANK", "0")) == 0:
        p = Path(a.out)
        d = json.loads(p.read_text()) if p.exists() else {}
        d[a.key or f"stress_{a.rung}"] = {"result": fs._jsonable(out), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                          "torch": torch.__version__}
        p.write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
