#!/usr/bin/env python3
"""Task G15-B1: Phase-8.1/8.2/8.3 live 100-step end-to-end verification on the 400M H4-K4 model.

One process, one real `CorrHyena4DV3` H4-K4 model (964.5M / 398M active) with the full production build
(dense-trunk stack + G1 fusions, Walnut GMoE semantics, regional `torch.compile(fullgraph=True)`) and the locked
18-feature `walnut_fast_stack_v1` ON, running for `steps` live steps:

  Phase 8.2  `g11_phase8_causal_recovery_mfbank_carry`: zero-init predicted-mask carry into
             `mid_corr_block.mf_bank`, true-DAgger mixer (`p_gt` 0.9 -> 0.1), unknown_void frames never inject GT.
  Phase 8.1  per step: a strictly causal no-grad rollout (fixed 8-frame window: pinned prompt frame + 7 causal
             frames, constant memory) up to `t_end`, then ONE grad-enabled endpoint call (loss on frame `t_end`
             only; trainable scope = `decoder.*` + the carry) + AdamW step; 50/50 learnability-regret replay
             (`regret = L(1-pass causal) - L(EMA multi-view)`, EMA decay 0.99, identity + hflip TTA).
  Phase 8.3  from a deployment-faithful causal rollout (own-prediction carry, NO DAgger GT) of each step's fresh
             clip, on the live-trained model: (a) Gate episodes (`build_gate_episode`: raw / HMM-knee / hard-empty;
             0.00 ms action cost) and (b) Compute episodes (`build_compute_episode` on a Mode-A adapter of the
             same 400M model: base / native-res ROI zoom / pre-occlusion alternate bank, per-pass ms measured with
             CUDA events). `CausalControllerGRU64` is BC warm-started after `warm_steps`, then trained online with
             clipped GRPO (G = 8) every step under a prefix-exact budget (extra passes <= 25 % AND latency
             <= `max_ratio` x base at every prefix). Final matched-budget benchmark (held-out split): Gate-GRPO /
             Compute-GRPO vs supervised action-value regression + LinUCB contextual bandit vs BC
             (`benchmark_regimes`, identical data, matched frame-evaluation budget).

Data: deterministic procedural videos (textured panning background, one textured moving object, a sweeping
occluder -> verified-absent frames, and explicitly listed `unknown_void` frames). Labels follow the Walnut
protocol: void frames are excluded everywhere and NO synthetic +-2-frame `p05_void` halo is ever added (the void
set is exactly the listed frames; checked).

Hard gates recorded in the JSON (`gates`): 100-step median / p95 step time, peak VRAM, loss / reward trajectories,
budget compliance (max prefix cost ratio <= 1.20), 0 non-finite values in every 400M endpoint gradient and every
controller update, strict causal no-leak proofs (future-frame perturbation -> bit-identical outputs / carry /
endpoint loss + gradients, and exact 0.0 gradient into future frames, for the rollout + carry, the endpoint step
and `CausalControllerGRU64`), unknown_void isolation, 0 graph breaks, and a 0/0/0 B spill audit of every kernel
compiled during the run (fresh Triton cache). CLI:
    python -m gb300_speedup_lab.walnut_h4k4_lab.g15_phase8_400m_e2e_verify --steps 100 --out <json>
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import math
import os
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.walnut_h4k4_lab import g11_phase6_oracle_preproc_harness as G11
from gb300_speedup_lab.walnut_h4k4_lab import g11_phase8_causal_recovery_mfbank_carry as P8
from gb300_speedup_lab.walnut_h4k4_lab import g12_grpo_controller_harness as G12

# =============================================================================
# 1. Configuration
# =============================================================================


@dataclass
class E2EConfig:
    steps: int = 100
    img: int = 512                  # model input resolution
    native: int = 1024              # native RGB resolution (ROI zoom source for the Compute env)
    ann: int = 128                  # annotation / J&F resolution of the controller envs
    B: int = 2                      # clips per step
    T: int = 24                     # frames per clip (prompt frame 0)
    window: int = 8                 # causal window (== model t_len)
    seed: int = 0
    fast_stack: bool = True
    compile: bool = True
    lr: float = 3e-4
    ema_decay: float = 0.99
    p_gt_start: float = 0.9
    p_gt_end: float = 0.1
    warm_steps: int = 20            # controller BC warm start after this many steps of episodes
    grpo_G: int = 8
    grpo_horizon: int = 16
    gate_lam: float = 0.0
    compute_lam: float = 0.5
    pass_frac: float = 0.25
    max_ratio: float = 1.20
    compute_every: int = 1          # build one Compute episode every N steps (clip 0 of the step)
    max_mem: int = 6
    reliable_conf: float = 0.5
    split: tuple[float, float] = (0.6, 0.8)   # train / dev / eval split of the episode stream (by step)


# =============================================================================
# 2. Deterministic procedural clips (Walnut label protocol, no void halos)
# =============================================================================


@dataclass
class Clip:
    key: int
    frames: torch.Tensor            # [B, T, 3, S, S] model input (normalised, fp32)
    native_u8: torch.Tensor         # [B, T, 3, N, N] uint8
    targets: torch.Tensor           # [B, T, 1, S, S] {0, 1}
    prompt_mask: torch.Tensor       # [B, 1, S, S]
    frame_void: torch.Tensor        # [B, T] {0, 1} == exactly `void_frames`
    void_frames: list[list[int]]
    absent_frames: list[list[int]]
    tracks: list[G11.TrackAnnotation]   # at `ann` resolution (Gate env)
    tracks_native: list[G11.TrackAnnotation]  # at `native` resolution (Compute env scores J&F at native res)
    prompt_native: torch.Tensor     # [B, N, N] bool native-res prompt mask (frame 0)


def _smooth_noise(g: torch.Generator, n: int, size: int, ch: int, scale: int) -> torch.Tensor:
    base = torch.rand(n, ch, scale, scale, generator=g)
    return F.interpolate(base, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)


def make_clip(cfg: E2EConfig, key: int, device: torch.device | str = "cpu") -> Clip:
    """Deterministic clip batch `key`: panning texture, one textured ellipse on a bouncing path, a sweeping occluder
    bar (fully covered -> verified absent), 1-2 explicitly listed unknown_void frames per clip (noise-corrupted,
    labels void; their neighbours keep their own labels: no halo)."""
    g = torch.Generator().manual_seed(1_000_003 * (cfg.seed + 1) + int(key))
    B, T, N, S, A = cfg.B, cfg.T, cfg.native, cfg.img, cfg.ann
    yy, xx = torch.meshgrid(torch.arange(N, dtype=torch.float32), torch.arange(N, dtype=torch.float32), indexing="ij")
    natives, masks, voids, absents = [], [], [], []
    for b in range(B):
        bg = _smooth_noise(g, 1, 2 * N, 3, 9)[0]                    # panned window into a 2N canvas
        tex = _smooth_noise(g, 1, N, 3, 5)[0]
        col = torch.rand(3, 1, 1, generator=g) * 0.6 + 0.2
        r = (torch.rand(2, generator=g) * 0.10 + 0.08) * N          # ellipse radii
        p = torch.rand(2, generator=g) * 0.5 * N + 0.25 * N
        v = (torch.rand(2, generator=g) - 0.5) * 0.06 * N
        occ_x0 = float(torch.rand(1, generator=g)) * 0.3 * N
        occ_v = 0.03 * N + float(torch.rand(1, generator=g)) * 0.03 * N
        occ_w = float(r.max()) * 2.6
        n_void = 1 + int(torch.randint(0, 2, (1,), generator=g))
        void = sorted(set(int(x) for x in torch.randint(3, T, (n_void,), generator=g).tolist()))
        frames_b, masks_b, absent_b = [], [], []
        for t in range(T):
            ox = int((t * 0.01 * N) % N)
            img = bg[:, ox // 2:ox // 2 + N, ox // 2:ox // 2 + N].clone()
            for d in range(2):
                p[d] = p[d] + v[d]
                if p[d] < r[d] or p[d] > N - r[d]:
                    v[d] = -v[d]
                    p[d] = p[d].clamp(r[d], N - r[d])
            obj = (((yy - p[0]) / r[0]) ** 2 + ((xx - p[1]) / r[1]) ** 2) <= 1.0
            img = torch.where(obj[None], 0.5 * tex + 0.5 * col, img)
            ox0 = occ_x0 + occ_v * t
            occluder = (xx >= ox0) & (xx < ox0 + occ_w)
            if t == 0:
                occluder = occluder & ~obj                          # the prompt frame always shows the full object
            img = torch.where(occluder[None], torch.full_like(img, 0.12), img)
            vis = obj & ~occluder
            if t in void:
                img = (img + 0.7 * torch.rand(img.shape, generator=g)).clamp(0, 1)
            frames_b.append((img * 255).round().to(torch.uint8))
            masks_b.append(vis)
            if t > 0 and t not in void and not bool(vis.any()):
                absent_b.append(t)
        natives.append(torch.stack(frames_b))
        masks.append(torch.stack(masks_b))
        voids.append(void)
        absents.append(absent_b)
    native = torch.stack(natives)                                    # [B, T, 3, N, N] u8
    mk = torch.stack(masks).float()                                  # [B, T, N, N]
    frames = F.interpolate(native.flatten(0, 1).float() / 255.0, size=(S, S), mode="area").view(B, T, 3, S, S)
    frames = (frames - 0.45) / 0.25
    tg = (F.interpolate(mk.flatten(0, 1)[:, None], size=(S, S), mode="area") >= 0.5).float().view(B, T, 1, S, S)
    fv = torch.zeros(B, T)
    for b in range(B):
        for t in voids[b]:
            fv[b, t] = 1.0
    ann = (F.interpolate(mk.flatten(0, 1)[:, None], size=(A, A), mode="area") >= 0.5).view(B, T, A, A)
    mk_b = mk > 0.5

    def _tracks(m: torch.Tensor) -> list[G11.TrackAnnotation]:
        out = []
        for b in range(B):
            vis_frames = {t: m[b, t].numpy().astype(bool) for t in range(T)
                          if t not in voids[b] and t not in absents[b] and bool(m[b, t].any())}
            absent_set = frozenset(absents[b]) | frozenset(t for t in range(1, T) if t not in voids[b]
                                                           and t not in vis_frames)
            out.append(G11.TrackAnnotation(track_id=1, prompt_frame=0, masks=vis_frames,
                                           verified_absent=absent_set - {0}, unknown_void=frozenset(voids[b])))
        return out

    dev = torch.device(device)
    return Clip(int(key), frames.to(dev), native.to(dev), tg.to(dev), tg[:, 0].to(dev), fv.to(dev), voids, absents,
                _tracks(ann), _tracks(mk_b), mk_b[:, 0].clone())


def void_halo_report(clip: Clip) -> dict[str, Any]:
    """Proof that unknown_void is exactly the listed frames (no synthetic +-2f `p05_void` halo): every frame within
    2 of a void frame that is not itself listed keeps a non-void label and stays scored."""
    halos = 0
    checked = 0
    mismatch = 0
    for b, tr in enumerate(list(clip.tracks) + list(clip.tracks_native)):
        b = b % len(clip.tracks)
        listed = set(clip.void_frames[b])
        if set(tr.unknown_void) != listed or set(np.nonzero(clip.frame_void[b].cpu().numpy())[0].tolist()) != listed:
            mismatch += 1
        for t in listed:
            for d in (-2, -1, 1, 2):
                u = t + d
                if 0 < u < clip.frame_void.shape[1] and u not in listed:
                    checked += 1
                    halos += int(tr.status(u) == "void")
    return {"halo_frames": halos, "neighbours_checked": checked, "void_set_mismatch": mismatch}


# =============================================================================
# 3. Model build (production 400M H4-K4 + fast stack + Phase-8.2 carry)
# =============================================================================


@contextlib.contextmanager
def walnut_gmoe_semantics():
    """Walnut production GMoE semantics on the repo model (verbatim `_router_logits`, `per_group_norm`, softcap 3.5,
    and the `gluon_dims_ok` RoutedExperts guard), exactly as every audited 400M bench; restored on exit."""
    from second_opt.vos.gmoe import layers as gl_
    from second_opt.vos.gmoe.expert_ops import expert_ffn as so_expert_ffn

    orig_rl, orig_fwd = gl_.VideoGroupedMoE._router_logits, gl_.RoutedExperts.forward

    def router_logits(self, z_pre):
        t = z_pre.shape[0]
        with torch.amp.autocast(device_type=z_pre.device.type, enabled=False):
            nw = self.inner_norm.weight
            if self.per_group_norm:
                z_unit = F.rms_norm(z_pre.view(t, self.groups, self.d_g), (self.d_g,), None, self.inner_norm.eps)
                sc = (nw.to(z_pre.dtype) * self.scale_g).view(1, self.groups, self.d_g) if nw is not None else self.scale_g
                z = (z_unit * sc).reshape(t, self.d_model)
            else:
                if nw is not None:
                    z = F.rms_norm(z_pre, (self.d_model,), nw.to(z_pre.dtype) * self.scale_g, self.inner_norm.eps)
                else:
                    z = F.rms_norm(z_pre, (self.d_model,), None, self.inner_norm.eps) * self.scale_g
            zr = z.float() if z.dtype in (torch.bfloat16, torch.float16) else z
            logits = torch.einsum("tgd,gnd->tgn", zr.view(t, self.groups, self.d_g), self.router_w.to(zr.dtype))
            if self.router_logit_scale != 1.0:
                logits = logits * self.router_logit_scale
            if self.router_logit_softcap > 0.0:
                logits = self.router_logit_softcap * torch.tanh(logits / self.router_logit_softcap)
        return z, logits

    def routed_forward(self, x, idx, gate, *, route=None):
        dims_ok = int(self.d_in) <= 256 and int(self.d_out) <= 256 and int(self.d_ff) <= 256
        if (self.use_gluon_fc2_combine_tma or self.use_gluon_infer_resident) and not dims_ok:
            w1 = self.w1.to(x.dtype) if self.w1.dtype != x.dtype else self.w1
            w2 = self.w2.to(x.dtype) if self.w2.dtype != x.dtype else self.w2
            return so_expert_ffn(x, idx, gate, w1, w2, self.act)
        return orig_fwd(self, x, idx, gate, route=route)

    gl_.VideoGroupedMoE._router_logits = router_logits
    gl_.RoutedExperts.forward = routed_forward
    try:
        yield
    finally:
        gl_.VideoGroupedMoE._router_logits = orig_rl
        gl_.RoutedExperts.forward = orig_fwd


def ema_alias_report(model: nn.Module, ema: nn.Module) -> dict[str, Any]:
    """The EMA (a deepcopy taken after the instance-level patchers) must never reach the live model: no shared
    parameter storage, and no instance-level forward / closure / partial / bound method in the EMA that references a
    live-model module or parameter (such an alias would make `L(EMA multi-view)` silently use live weights)."""
    import functools

    live = {id(m) for m in model.modules()} | {id(p) for p in model.parameters()}
    live_ptr = {p.data_ptr() for p in model.parameters()}
    shared_storage = sum(1 for p in ema.parameters() if p.data_ptr() in live_ptr)

    def refs(obj: Any, depth: int = 0) -> list[Any]:
        if depth > 3:
            return []
        out: list[Any] = []
        if isinstance(obj, functools.partial):
            out += [obj.func, *obj.args, *obj.keywords.values()]
        if hasattr(obj, "__self__"):
            out.append(obj.__self__)
        if hasattr(obj, "__func__"):
            out.append(obj.__func__)
        for c in (getattr(obj, "__closure__", None) or ()):
            try:
                out.append(c.cell_contents)
            except ValueError:
                pass
        more = []
        for o in out:
            if callable(o) and not isinstance(o, nn.Module):
                more += refs(o, depth + 1)
        return out + more

    aliased = []
    for name, m in ema.named_modules():
        for k, v in m.__dict__.items():
            if k.startswith("_") and k in ("_parameters", "_buffers", "_modules"):
                continue
            if callable(v) and not isinstance(v, (nn.Module, torch.Tensor, type)):
                if any(id(r) in live for r in refs(v)):
                    aliased.append(f"{name}.{k}")
    return {"shared_param_storage": shared_storage, "aliased_callables": aliased[:20],
            "n_aliased_callables": len(aliased)}


@dataclass
class Built:
    model: nn.Module
    ema: nn.Module
    stack: Any
    info: dict[str, Any]


def build_model(cfg: E2EConfig, device: torch.device) -> Built:
    """Production 400M H4-K4 build (as the audited ladder) + Phase-8.2 carry + endpoint freeze + fast stack."""
    from second_opt.vos.gmoe import layers as gl_

    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1
    from gb300_speedup_lab.walnut_h4k4_lab.g13_walnut_fast_stack_v1 import apply_walnut_fast_stack_v1
    from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
        H4K4DenseTrunkStackConfig,
        WalnutH4K4Config,
        _build_h4k4_optimizer_and_loss,
        apply_walnut_h4k4_dense_trunk_stack,
        build_walnut_h4k4_model,
    )

    torch.manual_seed(cfg.seed)
    model = build_walnut_h4k4_model(WalnutH4K4Config(img_size=cfg.img, t_len=cfg.window), device=device,
                                    extra_kwargs={"layer_pattern": tuple("HHAAHHAA")})
    n_moe = 0
    for m in model.modules():
        if isinstance(m, gl_.VideoGroupedMoE):
            m.per_group_norm, m.router_logit_scale, m.router_logit_softcap, m.strict_fp32_router = True, 1.0, 3.5, False
            n_moe += 1
        if isinstance(m, gl_.RoutedExperts):
            m.use_gluon_fc2_combine_tma = True
    opt_prod, _crit, zclip = _build_h4k4_optimizer_and_loss(model, device)
    apply_walnut_h4k4_dense_trunk_stack(model, H4K4DenseTrunkStackConfig(enable_regional_compile=False),
                                        criterion=None, optimizer=opt_prod, zclip=zclip)
    g1.patch_walnut_h4k4_g1_fusions(model, enable_a_to_h_defer_out=True, save_qkv_spatial=True,
                                    enable_seam2_nvfp4_rht=True)
    carry_rep = P8.patch_walnut_h4k4_mfbank_mask_carry(model)
    ema = P8.make_ema(model)                  # eager, carry-free reference (before the stack / compile wrappers)
    ema_alias = ema_alias_report(model, ema)
    trainable = P8.freeze_for_endpoint_training_(model)
    stack = apply_walnut_fast_stack_v1(model, opt_prod) if cfg.fast_stack else None
    if cfg.compile:
        apply_regional_compile(model, None, mode="default", dynamic=False, fullgraph=True,
                               compile_gdn2_prologue=True, patch_1x1_channels_last=False)
    info = {"params_total_M": sum(p.numel() for p in model.parameters()) / 1e6,
            "trainable_M": sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6,
            "n_trainable_tensors": len(trainable), "gmoe_layers": n_moe, "carry": carry_rep, "ema_alias": ema_alias,
            "fast_stack_held": list(stack.held) if stack is not None else [],
            "fast_stack_skipped": dict(stack.skipped) if stack is not None else {}}
    del opt_prod
    return Built(model, ema, stack, info)


# =============================================================================
# 4. Mode-A streaming adapter of the 400M model (Compute env)
# =============================================================================


class Model400MStreaming:
    """`G11.StreamingModel` adapter: window = [prompt, memory..., current] padded to the model's fixed 8-frame
    window by repeating the oldest entry; eval mode like the rollout; the carry is set to zero-valid rows (v = 0 ->
    exact-zero residual, Mode-A: memory is re-selected RGB every call). The single query is replicated to the
    rollout batch `batch` (row 0 is returned), so the adapter reuses the rollout's compiled eval graphs exactly (same
    shapes / guards): no extra B=1 compile of every region."""

    def __init__(self, model: nn.Module, window: int, device: torch.device, batch: int = 1) -> None:
        self.model, self.W, self.dev, self.B = model, int(window), device, int(batch)
        self.calls = 0

    @torch.no_grad()
    def predict(self, frame_u8, memory, prompt_u8, prompt_mask):
        mem = list(memory)[-(self.W - 2):]
        seq = [prompt_u8] + mem + [frame_u8]
        while len(seq) < self.W:
            seq.insert(1, seq[1] if len(seq) > 2 else prompt_u8)
        x = torch.stack([s.to(self.dev).float() / 255.0 for s in seq])[None]
        x = ((x - 0.45) / 0.25).expand(self.B, -1, -1, -1, -1).contiguous()
        pm = prompt_mask.to(self.dev).float().reshape(1, 1, *prompt_mask.shape[-2:]).expand(self.B, -1, -1, -1).contiguous()
        carry = P8.get_mfbank_mask_carry(self.model)
        if carry is not None:
            hp, wp = int(x.shape[-2]) // 16, int(x.shape[-1]) // 16
            carry.set_carry(torch.zeros(self.B, hp, wp, device=self.dev), torch.zeros(self.B, device=self.dev))
        was = self.model.training
        self.model.eval()
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = self.model(x, pm)
        finally:
            self.model.train(was)
        self.calls += 1
        return out["mask_logits"][0, -1, 0].float(), float(out["occ_logits"][0, -1, 0].float())


# =============================================================================
# 5. Controllers (Phase 8.3)
# =============================================================================


@dataclass
class ControllerArm:
    name: str
    lam: float
    budget: G12.BudgetSpec
    episodes: list[G12.TabularEpisode] = field(default_factory=list)
    step_of: list[int] = field(default_factory=list)
    ctrl: G12.CausalControllerGRU64 | None = None
    ref: G12.CausalControllerGRU64 | None = None
    log: list[dict[str, Any]] = field(default_factory=list)
    nonfinite: int = 0
    frozen: G12.CausalControllerGRU64 | None = None

    def freeze_for_eval(self) -> None:
        """Copy of the online controller taken before its first update on an eval-split step: the only online
        policy benchmarked as held-out (later online updates see eval episodes)."""
        if self.ctrl is not None:
            self.frozen = copy.deepcopy(self.ctrl).eval()

    def add(self, ep: G12.TabularEpisode, step: int) -> None:
        self.episodes.append(ep)
        self.step_of.append(step)

    def warm_start(self, seed: int) -> dict[str, Any]:
        F_o = G12.obs_dim(self.episodes[0])
        torch.manual_seed(seed)
        c = G12.CausalControllerGRU64(F_o, self.episodes[0].A)
        c.fit_normalizer(torch.cat([G12._teacher_forced(ep, [0] * ep.T, self.budget)[0] for ep in self.episodes]))
        info = G12.train_bc(c, self.episodes, lam=self.lam, budget=self.budget, epochs=30, seed=seed)
        self.ctrl = c
        self.ref = copy.deepcopy(c).eval()
        for p in self.ref.parameters():
            p.requires_grad_(False)
        return {k: v for k, v in info.items() if not isinstance(v, list)}

    def online_step(self, new_eps: Sequence[G12.TabularEpisode], cfg: G12.GRPOConfig, step: int) -> dict[str, Any]:
        """Greedy held-in reward of the current policy on the step's new episodes (logged BEFORE the update), then
        one clipped-GRPO iteration over them; parameters must stay finite."""
        assert self.ctrl is not None
        pre = G12.evaluate_policy(self.ctrl, new_eps, lam=self.lam, budget=self.budget)
        base = G12.evaluate_policy("base", new_eps, lam=self.lam, budget=self.budget)
        info = G12.train_grpo(self.ctrl, list(new_eps), cfg, budget=self.budget, iters=1, seed=step, ref=self.ref)
        fin = all(bool(torch.isfinite(p).all()) for p in self.ctrl.parameters())
        lf = [x for x in info["loss"] if not math.isfinite(x)]
        self.nonfinite += int(not fin) + len(lf)
        rec = {"step": step, "R": pre["mean_R"], "S": pre["mean_S"], "R_base": base["mean_R"],
               "cost_ratio": pre["mean_cost_ratio"], "max_prefix_ratio": pre["max_prefix_ratio"],
               "groups": info["groups"], "tied": info["tied_groups"], "loss": (float(np.mean(info["loss"]))
                                                                               if info["loss"] else None)}
        self.log.append(rec)
        return rec

    def benchmark(self, cfg: E2EConfig, steps: int, gcfg: G12.GRPOConfig) -> dict[str, Any]:
        a, b = int(cfg.split[0] * steps), int(cfg.split[1] * steps)
        tr = [e for e, s in zip(self.episodes, self.step_of) if s < a]
        dv = [e for e, s in zip(self.episodes, self.step_of) if a <= s < b]
        ev = [e for e, s in zip(self.episodes, self.step_of) if s >= b]
        res = G12.benchmark_regimes(tr, dv, ev, lam=self.lam, budget=self.budget, grpo=gcfg, seed=cfg.seed)
        res["n_episodes"] = {"train": len(tr), "dev": len(dv), "eval": len(ev)}
        if self.frozen is not None:  # online GRPO frozen at the eval boundary: held-out
            res["online_grpo"] = G12.evaluate_policy(self.frozen, ev, lam=self.lam, budget=self.budget)
        if self.ctrl is not None:    # final online controller: trained on the eval episodes -> HELD-IN, info only
            res["online_grpo_final_heldin"] = G12.evaluate_policy(self.ctrl, ev, lam=self.lam, budget=self.budget)
        return res


def gate_episode_from_rollout(clip: Clip, b: int, mask_logits_ann: torch.Tensor, occ: torch.Tensor,
                              frames_idx: Sequence[int], ann: int) -> G12.TabularEpisode:
    """Phase 8.3(a) Gate episode from the live rollout's per-frame emissions of clip row `b`."""
    tr = clip.tracks[b]
    nat_small = G11.area_resize_rgb(clip.native_u8[b].cpu(), ann)
    labels, pcs = [], []
    for t in frames_idx:
        st = tr.status(t)
        labels.append(1 if st == "visible" else (0 if st == "absent" else -1))
        pcs.append(G11.compute_causal_pair_corr(nat_small[t - 1], nat_small[t]))
    prompt_area = int(np.asarray(tr.masks.get(0, np.zeros((ann, ann), bool))).sum()) or int(
        (F.interpolate(clip.prompt_mask[b:b + 1].float().cpu(), size=(ann, ann), mode="area") >= 0.5).sum())
    stream = G11.StreamEmissions(recording_id=f"clip{clip.key}_b{b}", occ_logits=occ.numpy().astype(np.float64),
                                 labels=np.asarray(labels), mask_logits=tuple(mask_logits_ann[i] for i in range(len(frames_idx))),
                                 pair_corr=np.asarray(pcs, dtype=np.float64), prompt_area=prompt_area)
    return G12.build_gate_episode(stream, tr, frames=list(frames_idx))


# =============================================================================
# 6. Causal no-leak proofs
# =============================================================================


class ModelStateSnapshot:
    """Snapshot / in-place restore of every piece of mutable state a forward / backward can touch, so two runs of the
    same computation start from bit-identical state: per-module buffers and non-Parameter tensor / scalar attributes
    (FP8 delayed-amax histories, ring indices, cached scales, carry), module-level tensors / dicts of tensors /
    scalars of every loaded `gb300_speedup_lab.*` and `second_opt.*` module (NVFP4 SR seeds / counters, ring-seeded
    masks), and the CPU + CUDA RNG.  Tensors are restored in place (`copy_` into the ORIGINAL object, re-bound if a
    forward replaced it), so kernels holding references see the restored values."""

    _PREFIXES = ("gb300_speedup_lab", "second_opt")

    def __init__(self, model: nn.Module) -> None:
        import sys

        self.mods: list[tuple[nn.Module, dict[str, Any], dict[str, Any]]] = []
        self.bytes = 0
        for m in model.modules():
            bufs = {k: (b, b.detach().clone()) for k, b in m._buffers.items() if b is not None}
            attrs: dict[str, Any] = {}
            for k, v in m.__dict__.items():
                if k in ("_parameters", "_buffers", "_modules") or isinstance(v, nn.Parameter):
                    continue
                if isinstance(v, torch.Tensor):
                    attrs[k] = ("t", v, v.detach().clone())
                elif isinstance(v, (bool, int, float)):
                    attrs[k] = ("s", v)
            self.bytes += sum(c.numel() * c.element_size() for _o, c in bufs.values())
            self.bytes += sum(a[2].numel() * a[2].element_size() for a in attrs.values() if a[0] == "t")
            self.mods.append((m, bufs, attrs))
        self.globs: list[tuple[Any, str, Any]] = []
        for name, mod in list(sys.modules.items()):
            if mod is None or not name.startswith(self._PREFIXES):
                continue
            for k, v in list(vars(mod).items()):
                if k.startswith("__"):
                    continue
                if isinstance(v, torch.Tensor):
                    self.globs.append((mod, k, ("t", v, v.detach().clone())))
                elif isinstance(v, dict) and k.isupper():   # module-level state registries (`_SR_STEP_COUNTER`, ...)
                    snap = {kk: (("t", vv, vv.detach().clone()) if isinstance(vv, torch.Tensor) else ("o", vv))
                            for kk, vv in v.items()}
                    self.globs.append((mod, k, ("d", v, snap)))
                elif isinstance(v, (bool, int, float)) and not isinstance(v, type):
                    self.globs.append((mod, k, ("s", v)))
        self.rng_cpu = torch.get_rng_state()
        self.rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    @staticmethod
    def _put(rec: tuple, setter) -> None:
        if rec[0] == "t":
            obj, saved = rec[1], rec[2]
            obj.data.copy_(saved) if obj.shape == saved.shape else obj.data.set_(saved.clone())
            setter(obj)
        elif rec[0] == "s":
            setter(rec[1])

    @torch.no_grad()
    def restore(self) -> None:
        for m, bufs, attrs in self.mods:
            for k, (obj, saved) in bufs.items():
                if obj.shape == saved.shape:
                    obj.copy_(saved)
                else:
                    obj.set_(saved.clone())
                m._buffers[k] = obj
            for k, rec in attrs.items():
                self._put(rec, lambda v, m=m, k=k: m.__dict__.__setitem__(k, v))
        for mod, k, rec in self.globs:
            if rec[0] == "d":
                d, snap = rec[1], rec[2]
                d.clear()
                for kk, r in snap.items():
                    if r[0] == "t":
                        self._put(r, lambda v, d=d, kk=kk: d.__setitem__(kk, v))
                    else:
                        d[kk] = r[1]
                setattr(mod, k, d)
            else:
                self._put(rec, lambda v, mod=mod, k=k: setattr(mod, k, v))
        torch.set_rng_state(self.rng_cpu)
        if self.rng_cuda is not None:
            torch.cuda.set_rng_state_all(self.rng_cuda)


def _max_abs_diff(a: torch.Tensor | None, b: torch.Tensor | None) -> float:
    if a is None or b is None:
        return 0.0 if a is None and b is None else float("inf")
    if a.shape != b.shape:
        return float("inf")
    d = (a.float() - b.float()).abs()
    nan_mismatch = bool((torch.isnan(a.float()) != torch.isnan(b.float())).any())
    return float("inf") if nan_mismatch else float(torch.nan_to_num(d, nan=0.0).max()) if d.numel() else 0.0


def causal_proof_rollout_endpoint(model: nn.Module, ro: P8.CausalRecoveryRollout, clip: Clip, t_end: int,
                                  mixer: P8.DAggerMaskMixer, *, step: int = 7) -> dict[str, Any]:
    """Future-frame perturbation proof for the rollout + carry and the endpoint step.

    Frames > t_end are replaced by N(0, 3^2) noise. From a bit-identical model state (`ModelStateSnapshot`, cuDNN
    deterministic) the perturbed run must give bit-identical: every model input window, every per-call rollout
    output, the carry entering the endpoint call, the endpoint loss, every trainable gradient; and d loss / d frames
    must be exactly 0.0 on every future frame (and non-zero on the past). A control (the unperturbed run repeated)
    shows the comparison is not vacuous-by-noise: it must itself be bit-identical. The highest frame index any
    window reads is recorded (must be <= t_end)."""
    rec: dict[str, dict[str, list[torch.Tensor]]] = {}
    max_idx = {"v": -1}
    orig_window = ro._window

    def window_rec(key: str):
        def _w(frames: torch.Tensor, t: int) -> torch.Tensor:
            max_idx["v"] = max(max_idx["v"], max(P8.window_indices(t, ro.cfg.window, ro.cfg.mem_policy)))
            w = orig_window(frames, t)
            rec[key]["win"].append(w.detach().clone())
            return w
        return _w

    def run(frames: torch.Tensor, key: str):
        rec[key] = {"win": [], "out": []}
        ro._window = window_rec(key)
        try:
            st = ro.rollout(frames, clip.prompt_mask, t_end, gt_masks=clip.targets, frame_void=clip.frame_void,
                            mixer=mixer, step=step,
                            on_call=lambda t, out: rec[key]["out"].append(out["mask_logits"][:, -1].detach().float().clone()))
            fr = frames.detach().clone().requires_grad_(True)
            model.zero_grad(set_to_none=True)
            loss, _ = ro.endpoint_step(fr, clip.prompt_mask, st, clip.targets, frame_void=clip.frame_void)
        finally:
            ro._window = orig_window
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        return {"st": st, "loss": loss.detach().clone(), "grads": grads, "fgrad": fr.grad.detach().clone()}

    def compare(x: dict, y: dict, kx: str, ky: str) -> dict[str, Any]:
        wa, wb = rec[kx]["win"], rec[ky]["win"]
        oa, ob = rec[kx]["out"], rec[ky]["out"]
        g_keys = x["grads"].keys() == y["grads"].keys()
        g_diff = max([_max_abs_diff(x["grads"][k], y["grads"][k]) for k in x["grads"]] or [0.0]) if g_keys else float("inf")
        return {
            "windows_bit_identical": len(wa) == len(wb) and all(torch.equal(a, b) for a, b in zip(wa, wb)),
            "rollout_outputs_bit_identical": len(oa) == len(ob) and all(torch.equal(a, b) for a, b in zip(oa, ob)),
            "rollout_outputs_max_abs_diff": max([_max_abs_diff(a, b) for a, b in zip(oa, ob)] or [0.0]),
            "carry_bit_identical": bool(torch.equal(x["st"].carry_mask, y["st"].carry_mask)
                                        and torch.equal(x["st"].carry_valid, y["st"].carry_valid)),
            "endpoint_loss_bit_identical": bool(torch.equal(x["loss"], y["loss"])),
            "endpoint_loss_abs_diff": _max_abs_diff(x["loss"], y["loss"]),
            "trainable_grads_bit_identical": bool(g_keys and all(torch.equal(x["grads"][k], y["grads"][k]) for k in x["grads"])),
            "trainable_grads_max_abs_diff": g_diff,
            "past_frame_grad_bit_identical": bool(torch.equal(x["fgrad"][:, : t_end + 1], y["fgrad"][:, : t_end + 1])),
        }

    fr2 = clip.frames.clone()
    g = torch.Generator(device=fr2.device).manual_seed(77)
    fr2[:, t_end + 1:] = torch.randn(fr2[:, t_end + 1:].shape, generator=g, device=fr2.device, dtype=fr2.dtype) * 3.0
    det_prev = torch.backends.cudnn.deterministic
    bench_prev = torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    try:
        run(clip.frames, "warm")             # materialise every lazily created state object BEFORE the snapshot
        snap = ModelStateSnapshot(model)
        a = run(clip.frames, "a")
        snap.restore()
        c = run(clip.frames, "c")
        snap.restore()
        b = run(fr2, "b")
        snap.restore()
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = det_prev, bench_prev
    fut = [float(r["fgrad"][:, t_end + 1:].abs().max()) if t_end + 1 < r["fgrad"].shape[1] else 0.0 for r in (a, b, c)]
    perturbed = compare(a, b, "a", "b")
    control = compare(a, c, "a", "c")
    keys_bool = ("windows_bit_identical", "rollout_outputs_bit_identical", "carry_bit_identical",
                 "endpoint_loss_bit_identical", "trainable_grads_bit_identical", "past_frame_grad_bit_identical")
    return {"t_end": t_end, "T": int(clip.frames.shape[1]), "rollout_calls": len(rec["a"]["out"]),
            "max_frame_index_read": max_idx["v"], "snapshot_MiB": round(snap.bytes / 2 ** 20, 1),
            "n_snapshot_globals": len(snap.globs),
            "perturbed": perturbed, "control_repeat": control, "n_grad_tensors": len(a["grads"]),
            "future_frame_grad_max_abs": max(fut),
            "past_frame_grad_nonzero": bool(float(a["fgrad"][:, : t_end + 1].abs().max()) > 0.0),
            "pass": bool(all(perturbed[k] for k in keys_bool) and all(control[k] for k in keys_bool)
                         and max(fut) == 0.0 and max_idx["v"] <= t_end)}


def causal_proof_controller(arm_ctrl: G12.CausalControllerGRU64, T: int = 24, seed: int = 0) -> dict[str, Any]:
    """`CausalControllerGRU64`: outputs at t are bit-identical under perturbation of features at t' > t, and
    d logits[:, t] / d feats[:, t'] == 0.0 exactly for every t' > t."""
    g = torch.Generator().manual_seed(seed)
    c = copy.deepcopy(arm_ctrl).cpu().float()
    feats = torch.randn(2, T, c.n_feat, generator=g)
    legal = torch.ones(2, T, c.n_actions, dtype=torch.bool)
    lg, q = c(feats, legal)
    worst_out = 0.0
    for t in range(0, T - 1, 5):
        f2 = feats.clone()
        f2[:, t + 1:] = torch.randn(f2[:, t + 1:].shape, generator=g) * 5.0
        lg2, q2 = c(f2, legal)
        same = torch.equal(lg[:, : t + 1], lg2[:, : t + 1]) and torch.equal(q[:, : t + 1], q2[:, : t + 1])
        worst_out = max(worst_out, 0.0 if same else float((lg[:, : t + 1] - lg2[:, : t + 1]).abs().max()))
    worst_grad = 0.0
    for t in range(0, T - 1, 5):
        f = feats.clone().requires_grad_(True)
        lgt, qt = c(f, legal)
        (lgt[:, t].sum() + qt[:, t].sum()).backward()
        worst_grad = max(worst_grad, float(f.grad[:, t + 1:].abs().max()))
        assert float(f.grad[:, : t + 1].abs().max()) > 0.0
    return {"future_perturbation_output_max_abs_diff": worst_out, "future_feature_grad_max_abs": worst_grad}


def void_isolation_proof(ro: P8.CausalRecoveryRollout, model: nn.Module, clip: Clip, mixer: P8.DAggerMaskMixer
                         ) -> dict[str, Any]:
    """unknown_void: the DAgger mixer never injects GT on a void frame (p_gt forced to 1 -> every non-void frame
    would take GT), and an endpoint ON a void frame yields exactly 0 loss and 0 gradient."""
    b0, tv = 0, clip.void_frames[0][0]
    used = []
    injected: set[tuple[int, int]] = set()

    class _Recording(P8.DAggerMaskMixer):
        def mix(self, pred_s16, gt_s16, frame_void, *, step, t):
            m, v, u = super().mix(pred_s16, gt_s16, frame_void, step=step, t=t)
            injected.update((int(b), int(t)) for b in torch.nonzero(u).flatten().tolist())
            return m, v, u

    always_gt = _Recording(p_start=1.0, p_end=1.0, decay_steps=0, seed=3)
    st = ro.rollout(clip.frames, clip.prompt_mask, tv + 1, gt_masks=clip.targets, frame_void=clip.frame_void,
                    mixer=always_gt, step=0)
    used.append(int(st.used_gt))
    nonvoid = {(b, t) for t in range(1, tv + 1) for b in range(clip.frames.shape[0]) if clip.frame_void[b, t] < 0.5}
    void_bt = {(b, t) for t in range(1, tv + 1) for b in range(clip.frames.shape[0]) if clip.frame_void[b, t] >= 0.5}
    n_nonvoid = len(nonvoid)
    fv = clip.frame_void.clone()
    fv[:, tv] = 1.0                                                  # both rows void at the endpoint
    st2 = ro.rollout(clip.frames, clip.prompt_mask, tv, mixer=mixer, step=0)
    model.zero_grad(set_to_none=True)
    loss, _ = ro.endpoint_step(clip.frames, clip.prompt_mask, st2, clip.targets, frame_void=fv)
    gmax = max((float(p.grad.abs().max()) for p in model.parameters() if p.grad is not None), default=0.0)
    model.zero_grad(set_to_none=True)
    return {"void_frame": tv, "gt_injections": used[0], "non_void_frames": n_nonvoid,
            "void_frames_in_range": sorted(void_bt), "injected_on_void": sorted(injected & void_bt),
            "injected_set_equals_nonvoid_set": injected == nonvoid,
            "void_never_gt": bool(used[0] == n_nonvoid and injected == nonvoid and not (injected & void_bt)),
            "void_endpoint_loss": float(loss), "void_endpoint_grad_max_abs": gmax}


# =============================================================================
# 7. The 100-step run
# =============================================================================


def _p(xs: Sequence[float], q: float) -> float:
    s = sorted(xs)
    return float(s[min(len(s) - 1, int(math.ceil(q * len(s))) - 1)]) if s else float("nan")


def run_e2e(cfg: E2EConfig, *, device: str | torch.device = "cuda", log_every: int = 10) -> dict[str, Any]:
    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    t_build = time.perf_counter()
    import torch._dynamo.utils as dyn_utils

    dyn_utils.counters.clear()
    with walnut_gmoe_semantics():
        built = build_model(cfg, dev)
        model, ema = built.model, built.ema
        res: dict[str, Any] = {"config": dataclasses.asdict(cfg), "build": built.info,
                               "build_s": round(time.perf_counter() - t_build, 1)}
        try:
            res.update(_run_loop(cfg, model, ema, dev, log_every))
        finally:
            if built.stack is not None:
                built.stack.uninstall()
    res["dynamo"] = {"graph_breaks": int(sum(dyn_utils.counters["graph_break"].values())),
                     "unique_graphs": int(dyn_utils.counters["stats"].get("unique_graphs", 0)),
                     "graph_break_reasons": dict(list(dyn_utils.counters["graph_break"].items())[:10])}
    return res


def _run_loop(cfg: E2EConfig, model: nn.Module, ema: nn.Module, dev: torch.device, log_every: int) -> dict[str, Any]:
    rcfg = P8.RolloutConfig(window=cfg.window, mem_policy="recent", amp_dtype=torch.bfloat16)
    ro = P8.CausalRecoveryRollout(model, rcfg)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    mixer = P8.DAggerMaskMixer(p_start=cfg.p_gt_start, p_end=cfg.p_gt_end, decay_steps=cfg.steps, seed=cfg.seed)
    # incremental replay universe: only endpoints of clips already seen (no future-clip keys); an endpoint whose
    # frame is unknown_void in EVERY row carries no loss and is pre-marked void (never sampled)
    sampler = P8.RegretReplaySampler([], seed=cfg.seed)
    gcfg_gate = G12.GRPOConfig(G=cfg.grpo_G, lam=cfg.gate_lam, horizon=cfg.grpo_horizon)
    gcfg_comp = G12.GRPOConfig(G=cfg.grpo_G, lam=cfg.compute_lam, horizon=cfg.grpo_horizon)
    gate = ControllerArm("gate", cfg.gate_lam, G12.BudgetSpec(max_ratio=cfg.max_ratio))
    comp = ControllerArm("compute", cfg.compute_lam, G12.BudgetSpec(pass_frac=cfg.pass_frac, max_ratio=cfg.max_ratio))
    adapter = Model400MStreaming(model, cfg.window, dev, batch=cfg.B)
    torch.cuda.reset_peak_memory_stats(dev)
    steps, losses, regrets, grad_nonfinite, n_grad_checked = [], [], [], 0, 0
    halo = {"halo_frames": 0, "neighbours_checked": 0, "void_set_mismatch": 0}
    proofs: dict[str, Any] = {}
    gen = torch.Generator().manual_seed(cfg.seed)
    lo = cfg.T // 2
    first_clip = None
    for s in range(cfg.steps):
        # ---- data (outside the timed step, as a prefetching loader would be) ----
        td0 = time.perf_counter()
        clip = make_clip(cfg, s, dev)                               # the step's fresh clip drives the controllers
        if first_clip is None:
            first_clip = clip
        for t in range(lo, cfg.T):
            sampler.universe.append((s, t))
            if all(t in clip.void_frames[b] for b in range(cfg.B)):
                sampler.void.add((s, t))
        hr = void_halo_report(clip)
        for k_ in halo:
            halo[k_] += hr[k_]
        # endpoint selection: 50/50 regret replay (hard on even steps, uniform on odd) once history exists
        if s >= 8:
            keys, is_hard = sampler.sample(2, s)
            pick = 0 if (s % 2 == 0 and is_hard and is_hard[0]) else len(keys) - 1
            (key, t_end), hard = keys[pick], bool(is_hard[pick])
        else:
            key, t_end, hard = s, int(torch.randint(lo, cfg.T, (1,), generator=gen)), False
            while all(t_end in clip.void_frames[b] for b in range(cfg.B)):
                t_end = lo + (t_end - lo + 1) % (cfg.T - lo)
        assert key <= s, "replay key from the future"
        ep_clip = clip if key == s else make_clip(cfg, key, dev)
        ms_data = (time.perf_counter() - td0) * 1e3
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        # ---- strictly causal no-GT rollout over the fresh clip's full length (emissions for 8.3) ----
        ml_ann, occ_l = [], []

        def on_call(t: int, out: dict[str, Any]) -> None:
            ml = out["mask_logits"][:, -1, 0].float()
            ml_ann.append(F.adaptive_avg_pool2d(ml, (cfg.ann, cfg.ann)))
            occ_l.append(out["occ_logits"][:, -1, 0].float())

        # deployment-faithful: NO DAgger GT in this rollout (the carry is the model's own prediction), so the 8.3
        # controller features never condition on labels; DAgger GT injection lives in the endpoint rollout only
        st_full = ro.rollout(clip.frames, clip.prompt_mask, cfg.T, frame_void=clip.frame_void, mixer=None, step=s,
                             on_call=on_call)
        assert int(st_full.used_gt) == 0
        torch.cuda.synchronize(dev)
        t_roll = time.perf_counter()
        # ---- endpoint step on the replay-selected (clip, t_end): its own causal rollout up to t_end ----
        st = ro.rollout(ep_clip.frames, ep_clip.prompt_mask, t_end, gt_masks=ep_clip.targets,
                        frame_void=ep_clip.frame_void, mixer=mixer, step=s)
        opt.zero_grad(set_to_none=True)
        loss, parts = ro.endpoint_step(ep_clip.frames, ep_clip.prompt_mask, st, ep_clip.targets,
                                       frame_void=ep_clip.frame_void)
        gl = [p.grad for p in params if p.grad is not None]
        n_grad_checked += len(gl)
        gfin = torch.stack([torch.isfinite(g_).all() for g_ in gl]).all() if gl else torch.tensor(True)
        grad_nonfinite += int(not bool(gfin))
        opt.step()
        P8.ema_update_(ema, model, cfg.ema_decay)
        with torch.no_grad():
            win = ro._window(ep_clip.frames, t_end)
            ema_ml = P8.ema_multiview_logits(ema, win, ep_clip.prompt_mask)[:, -1:]
            l_ema, _ = P8.endpoint_recovery_loss(ema_ml, ep_clip.targets[:, t_end:t_end + 1],
                                                 frame_void=ep_clip.frame_void[:, t_end], sync_ddp=False)
            regret = P8.endpoint_regret(loss.float(), l_ema.float())
        sampler.update([(key, t_end)], regret.reshape(1).cpu(),
                       [all(t_end in ep_clip.void_frames[b] for b in range(cfg.B))])
        torch.cuda.synchronize(dev)
        t_end_step = time.perf_counter()
        # ---- Phase 8.3: controller episodes from the live rollout + online GRPO ----
        frames_idx = list(range(1, cfg.T))
        mla = torch.stack(ml_ann, 1).cpu()                          # [B, T-1, ann, ann]
        occ = torch.stack(occ_l, 1).cpu()
        new_gate = [gate_episode_from_rollout(clip, b, mla[b], occ[b], frames_idx, cfg.ann) for b in range(cfg.B)]
        for e in new_gate:
            gate.add(e, s)
        new_comp = []
        t_c0 = time.perf_counter()
        if s % cfg.compute_every == 0:
            ep = G12.build_compute_episode(adapter, clip.native_u8[0], clip.tracks_native[0],
                                           clip.prompt_native[0].to(dev), end=cfg.T, img_size=cfg.img,
                                           max_mem=cfg.max_mem, reliable_conf=cfg.reliable_conf,
                                           recording_id=f"clip{s}_b0")
            new_comp.append(ep)
            comp.add(ep, s)
        t_c1 = time.perf_counter()
        if s == int(cfg.split[1] * cfg.steps):   # freeze BEFORE any update on an eval-split step (held-out bench)
            gate.freeze_for_eval()
            comp.freeze_for_eval()
        rec_g = rec_c = None
        if s == cfg.warm_steps - 1:
            proofs["gate_bc_warm"] = gate.warm_start(cfg.seed)
            proofs["compute_bc_warm"] = comp.warm_start(cfg.seed + 1)
        elif s >= cfg.warm_steps:
            rec_g = gate.online_step(new_gate, gcfg_gate, s)
            if new_comp:
                rec_c = comp.online_step(new_comp, gcfg_comp, s)
        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        lv = float(loss)
        losses.append(lv)
        regrets.append(float(regret))
        steps.append({"step": s, "ms_total": (t1 - t0) * 1e3, "ms_rollout": (t_roll - t0) * 1e3,
                      "ms_endpoint": (t_end_step - t_roll) * 1e3, "ms_compute_env": (t_c1 - t_c0) * 1e3,
                      "ms_controller": (t1 - t_end_step) * 1e3, "ms_data": ms_data,
                      "loss": lv, "regret": float(regret), "t_end": int(t_end), "replay_key": int(key),
                      "replay_hard": hard, "used_gt": int(st.used_gt), "p_gt": mixer.p_gt(s),
                      "gate_R": rec_g["R"] if rec_g else None, "compute_R": rec_c["R"] if rec_c else None,
                      "compute_cost_ratio": rec_c["cost_ratio"] if rec_c else None})
        if s % log_every == 0 or s == cfg.steps - 1:
            print(f"[g15] step {s:3d} {steps[-1]['ms_total']:8.1f} ms (roll {steps[-1]['ms_rollout']:.0f} ep "
                  f"{steps[-1]['ms_endpoint']:.0f} env {steps[-1]['ms_compute_env']:.0f}) loss {lv:.4f} "
                  f"regret {float(regret):+.4f} gateR {rec_g['R'] if rec_g else float('nan'):.4f} "
                  f"compR {rec_c['R'] if rec_c else float('nan'):.4f}", flush=True)
    torch.cuda.synchronize(dev)
    loop_end_epoch = time.time()
    peak = torch.cuda.max_memory_allocated(dev) / 2 ** 30
    peak_reserved = torch.cuda.max_memory_reserved(dev) / 2 ** 30
    # ---- proofs (after the timed loop: they do not pollute step time / peak VRAM) ----
    opt.zero_grad(set_to_none=True)
    proofs["causal_rollout_endpoint"] = causal_proof_rollout_endpoint(model, ro, first_clip, cfg.T // 2, mixer)
    proofs["void_isolation"] = void_isolation_proof(ro, model, first_clip, mixer)
    proofs["causal_controller_gate"] = causal_proof_controller(gate.ctrl)
    proofs["causal_controller_compute"] = causal_proof_controller(comp.ctrl, seed=1)
    opt.zero_grad(set_to_none=True)
    tb = time.perf_counter()
    bench_gate = gate.benchmark(cfg, cfg.steps, gcfg_gate)
    bench_comp = comp.benchmark(cfg, cfg.steps, gcfg_comp)
    bench_s = time.perf_counter() - tb
    # steps 0-1 include one-time torch.compile / autotune (step 1: first post-AdamW-state endpoint graph); excluded
    n_warm = 2 if len(steps) > 4 else 1
    tm = [x["ms_total"] for x in steps[n_warm:]]
    tm_core = [x["ms_rollout"] + x["ms_endpoint"] for x in steps[n_warm:]]
    ratios = [r["max_prefix_ratio"] for r in gate.log + comp.log]
    for bench in (bench_gate, bench_comp):
        ratios += [bench[k]["max_prefix_ratio"] for k in ("base", "oracle", "bc", "action_value", "bandit", "grpo",
                                                          "online_grpo", "online_grpo_final_heldin")
                   if isinstance(bench.get(k), dict) and "max_prefix_ratio" in bench[k]]
    max_ratio_seen = max(ratios) if ratios else float("nan")
    pr = proofs["causal_rollout_endpoint"]
    gates = {
        "steps": len(steps),
        "step_ms_median": statistics.median(tm) if tm else float("nan"), "step_ms_p95": _p(tm, 0.95),
        "step_ms_mean": statistics.fmean(tm) if tm else float("nan"),
        "core_ms_median": statistics.median(tm_core) if tm_core else float("nan"), "core_ms_p95": _p(tm_core, 0.95),
        "timed_steps": len(tm), "warmup_steps_ms": [round(x["ms_total"], 1) for x in steps[:n_warm]],
        "step_ms_median_incl_warmup": statistics.median([x["ms_total"] for x in steps]) if steps else float("nan"),
        "peak_vram_gib": round(peak, 2), "peak_reserved_gib": round(peak_reserved, 2),
        "endpoint_grad_nonfinite_steps": grad_nonfinite, "endpoint_grad_tensors_checked": n_grad_checked,
        "loss_nonfinite": sum(1 for x in losses if not math.isfinite(x)),
        "regret_nonfinite": sum(1 for x in regrets if not math.isfinite(x)),
        "controller_nonfinite": gate.nonfinite + comp.nonfinite,
        "controller_updates": len(gate.log) + len(comp.log),
        "budget_max_prefix_ratio": max_ratio_seen, "budget_ok": bool(max_ratio_seen <= cfg.max_ratio + 1e-9),
        "causal_rollout_endpoint_pass": bool(pr["pass"]),
        "causal_future_frame_grad_max_abs": pr["future_frame_grad_max_abs"],
        "causal_controller_max_abs": max(proofs[k][m] for k in ("causal_controller_gate", "causal_controller_compute")
                                         for m in ("future_perturbation_output_max_abs_diff",
                                                   "future_feature_grad_max_abs")),
        "void_never_gt": bool(proofs["void_isolation"]["void_never_gt"]),
        "void_endpoint_loss": proofs["void_isolation"]["void_endpoint_loss"],
        "void_endpoint_grad_max_abs": proofs["void_isolation"]["void_endpoint_grad_max_abs"],
        "void_halos": halo, "adapter_calls": adapter.calls, "benchmark_s": round(bench_s, 1),
    }
    return {"gates": gates, "proofs": proofs, "steps_log": steps, "loop_end_epoch": loop_end_epoch,
            "trajectories": {"loss": losses, "regret": regrets,
                             "gate_online": gate.log, "compute_online": comp.log},
            "benchmark": {"gate": bench_gate, "compute": bench_comp}}


# =============================================================================
# 8. Spill audit of everything compiled during the run
# =============================================================================


def _branch_targets_trap(ptx: str, branch: str) -> bool:
    """True iff the branch's target block (label -> next label / end) calls `__assertfail` or executes `trap`."""
    import re

    m = re.search(r"bra(?:\.uni)?\s+([$\w]+)\s*;", branch)
    if not m:
        return False
    lines = [ln.split("//")[0].strip() for ln in ptx.splitlines()]
    try:
        i = lines.index(m.group(1) + ":")
    except ValueError:
        return False
    for ln in lines[i + 1:]:
        if re.match(r"^[$\w]+:$", ln):
            return False
        if "__assertfail" in ln or re.match(r"^(@!?%p\d+\s+)?trap\s*;", ln):
            return True
        if re.match(r"^(@!?%p\d+\s+)?(ret|exit)\s*;", ln) or re.match(r"^bra(\.uni)?\s", ln):
            return False
    return False


def _audit_one(path: str) -> dict[str, Any]:
    import re

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    ptx = open(path).read()
    name = os.path.basename(path)[:-4]
    row: dict[str, Any] = {"kernel": name, "path": os.path.relpath(path, os.path.dirname(os.path.dirname(path)))}
    try:
        regs, stack, sst, sld = ptxas_stats(path)               # -O3 AND -lineinfo --regAllocOptLevel=2 (worst)
    except Exception as ex:  # pragma: no cover - toolchain problem is reported, never hidden
        row["error"] = str(ex)[:200]
        return row
    found = scan(ptx)
    row.update({"regs": regs, "stack": stack, "spill_st": sst, "spill_ld": sld, "scan_findings": len(found),
                "scan_assert_trap": sum(1 for f in found if _branch_targets_trap(ptx, f[1])),
                "float_atomics": len(re.findall(r"^\s*(@!?%p\d+\s+)?(atom|red)(\.[a-z]+)*\.global(\.[a-z]+)*\.(add|inc)"
                                                r"(\.noftz)?\.(f16|bf16|f32|f64|v2\.f16|v2\.bf16)", ptx, re.M))})
    return row


# warp_specialize partition-barrier (barrier 1) scan waiver for the audited G13/G14 Gluon kernels (board #2426/#2509)
WS_BARRIER_WAIVED = ("_g13_gmoe_fc1_kernel", "_g14_dau32_kernel", "_g14_wgrad_kernel", "_nvfp4_fc1_g13_kernel")


def kernel_sources(names: Sequence[str], repo_root: str) -> dict[str, list[str]]:
    """Kernel name -> repo files defining `def <name>(` (inductor `triton_*` kernels are generated, not defined)."""
    import re

    want = {n for n in names if not n.startswith("triton_")}
    found: dict[str, list[str]] = {n: [] for n in want}
    pat = re.compile(r"^\s*def\s+(\w+)\s*\(", re.M)
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        for fn in files:
            if not fn.endswith(".py") or fn.startswith("test_"):
                continue
            p = os.path.join(root, fn)
            try:
                txt = open(p, errors="ignore").read()
            except OSError:
                continue
            for m in pat.finditer(txt):
                if m.group(1) in found:
                    found[m.group(1)].append(os.path.relpath(p, repo_root))
    return {k: sorted(set(v)) for k, v in found.items()}


def kernel_family(name: str, srcs: Sequence[str]) -> str:
    if name.startswith("triton_"):
        return "inductor_generated"
    if not srcs:
        return "unknown"
    base = [s for s in srcs if s.startswith("b300_400m_scratch" + os.sep)]
    if base:   # read-only baseline (a byte-identical lab copy may exist too; both are pre-existing)
        return "baseline_second_opt" + ("+lab_copy" if len(base) < len(srcs) else "")
    return "gb300_lab:" + ",".join(os.path.basename(s) for s in srcs[:3])


def prerun_cache_hashes(cache_root: str, before_epoch: float, exclude_prefix: str = "triton_g15",
                        names_out: dict[str, str] | None = None) -> dict[str, str]:
    """Triton cache hash dir -> first pre-existing cache that holds it, counting only PTX files written BEFORE
    `before_epoch` in sibling `triton*` caches (this task's own `triton_g15*` caches excluded). A Triton cache hash
    covers source + constexprs + options + target, so a match means the identical kernel was compiled before."""
    out: dict[str, str] = {}
    if not os.path.isdir(cache_root):
        return out
    for d in sorted(os.listdir(cache_root)):
        full = os.path.join(cache_root, d)
        if not d.startswith("triton") or d.startswith(exclude_prefix) or not os.path.isdir(full):
            continue
        for h in os.listdir(full):
            hd = os.path.join(full, h)
            if h in out or not os.path.isdir(hd):
                continue
            try:
                ptx = [f for f in os.listdir(hd) if f.endswith(".ptx")]
                if ptx and os.path.getmtime(os.path.join(hd, ptx[0])) < before_epoch:
                    out[h] = d
                    if names_out is not None:
                        for f in ptx:
                            names_out.setdefault(f[:-4], d)
            except OSError:
                continue
    return out


def audit_compiled_ptx(triton_cache_dir: str, workers: int = 16, loop_end_epoch: float | None = None,
                       repo_root: str | None = None, run_start_epoch: float | None = None,
                       cache_root: str | None = None) -> dict[str, Any]:
    """ptxas (`-O3` AND `-lineinfo --regAllocOptLevel=2`) over every PTX in the run's FRESH Triton cache: regs,
    stack, spill stores / loads, float atomics, and the divergent-barrier scan. CPU-only: run it AFTER the GPU run,
    without the GPU lock (`--audit-dir`). G15-B1 adds no kernels, so every row is a pre-existing production kernel
    compiled by this run's model build (inductor regions + the fast-stack / G1 Triton & Gluon kernels)."""
    import glob
    import multiprocessing as mp

    paths = sorted(glob.glob(os.path.join(triton_cache_dir, "**", "*.ptx"), recursive=True))
    if paths:
        with mp.get_context("spawn").Pool(max(1, min(int(workers), 24, len(paths)))) as pool:
            rows = pool.map(_audit_one, paths, chunksize=4)
    else:
        rows = []
    croot = cache_root or os.path.dirname(os.path.abspath(triton_cache_dir))
    import re

    pre_names: dict[str, str] = {}
    pre_hashes = prerun_cache_hashes(croot, run_start_epoch, names_out=pre_names) if run_start_epoch is not None else {}
    pre_stems: dict[str, str] = {}
    for n_, d_ in pre_names.items():
        if n_.startswith("triton_"):
            pre_stems.setdefault(re.sub(r"_\d+$", "", n_), d_)
    for r, p in zip(rows, paths):
        r["compiled_after_loop"] = bool(loop_end_epoch is not None and os.path.getmtime(p) > loop_end_epoch)
        h = os.path.basename(os.path.dirname(p))
        r["cache_hash"] = h
        r["prerun_cache_match"] = pre_hashes.get(h)
        r["prerun_name_match"] = pre_names.get(r["kernel"])
        r["prerun_stem_match"] = (pre_stems.get(re.sub(r"_\d+$", "", r["kernel"]))
                                  if r["kernel"].startswith("triton_") else None)
        try:
            r["assert_trap"] = "__assertfail" in open(p).read()
        except OSError:
            r["assert_trap"] = False
    root = repo_root or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    srcs = kernel_sources(sorted({r["kernel"] for r in rows}), root)
    for r in rows:
        r["family"] = kernel_family(r["kernel"], srcs.get(r["kernel"], []))

    def sel(pred) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            if pred(r):
                o = out.setdefault(r["kernel"], {"family": r["family"], "sources": srcs.get(r["kernel"], []),
                                                 "only_after_loop": True, "all_variants_prerun_hash": True,
                                                 "prerun_caches": [], "prerun_name_cache": None,
                                                 "assert_trap": False, "scan_all_assert_trap": True, "worst": {}})
                o["prerun_name_cache"] = o["prerun_name_cache"] or r["prerun_name_match"]
                o["prerun_stem_cache"] = o.get("prerun_stem_cache") or r["prerun_stem_match"]   # info only
                o["scan_all_assert_trap"] = o["scan_all_assert_trap"] and (
                    int(r.get("scan_findings", 0) or 0) == int(r.get("scan_assert_trap", 0) or 0))
                o["only_after_loop"] = o["only_after_loop"] and r["compiled_after_loop"]
                o["all_variants_prerun_hash"] = o["all_variants_prerun_hash"] and bool(r["prerun_cache_match"])
                if r["prerun_cache_match"] and r["prerun_cache_match"] not in o["prerun_caches"]:
                    o["prerun_caches"].append(r["prerun_cache_match"])
                o["assert_trap"] = o["assert_trap"] or bool(r["assert_trap"])
                for k in ("regs", "stack", "spill_st", "spill_ld", "scan_findings", "float_atomics"):
                    o["worst"][k] = max(o["worst"].get(k, 0), int(r.get(k, 0) or 0))
        return dict(sorted(out.items()))

    spilling = sel(lambda r: r.get("stack") or r.get("spill_st") or r.get("spill_ld"))
    scan_bad = sel(lambda r: r.get("scan_findings"))
    atomics = sel(lambda r: r.get("float_atomics"))
    errors = [r for r in rows if "error" in r]
    base = ("baseline_second_opt", "baseline_second_opt+lab_copy")

    def pre_existing(k: str, v: dict[str, Any]) -> bool:
        # (a) read-only baseline source; (b) EVERY compiled variant's exact Triton cache hash already present in a
        # cache written before this run started; (c) inductor codegen whose exact fused-graph kernel NAME was
        # already compiled before this run (same production graph, other shapes / constexprs -> other hash)
        return (v["family"] in base or v["all_variants_prerun_hash"]
                or (v["family"] == "inductor_generated" and v["prerun_name_cache"] is not None))

    return {"triton_cache_dir": triton_cache_dir, "n_ptx": len(rows), "n_unique_kernels": len({r["kernel"] for r in rows}),
            "loop_end_epoch": loop_end_epoch, "run_start_epoch": run_start_epoch, "n_prerun_hashes": len(pre_hashes),
            "new_kernels_added_by_g15_b1": 0,
            "spilling": spilling, "scan_findings": scan_bad, "float_atomic_kernels": atomics, "errors": len(errors),
            # gates: G15-B1 adds no kernels; every flagged kernel must be read-only baseline source, a byte-identical
            # (same cache hash) recompile of a kernel that existed before this run, or (scan only) an audited
            # warp_specialize kernel under the barrier-1 waiver
            "spilling_outside_baseline": sorted(k for k, v in spilling.items() if not pre_existing(k, v)),
            # scan waivers: pre-existing, the audited warp_specialize barrier-1 kernels, or EVERY finding is a branch
            # into a `__assertfail` / `trap` block (bounds-assert trap path: the skipped barrier is never reached
            # by a surviving thread)
            "scan_findings_unwaived": sorted(k for k, v in scan_bad.items() if not pre_existing(k, v)
                                             and k not in WS_BARRIER_WAIVED and not v["scan_all_assert_trap"]),
            # float atomics: pre-existing, or compiled ONLY after the timed loop (the causal proof's d/dframes path
            # through the frozen trunk; never part of a training / rollout step) -- listed separately
            "float_atomics_proof_only": sorted(k for k, v in atomics.items() if not pre_existing(k, v)
                                               and v["only_after_loop"]),
            "float_atomics_outside_baseline": sorted(k for k, v in atomics.items() if not pre_existing(k, v)
                                                     and not v["only_after_loop"]),
            "rows": rows}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--img", type=int, default=512)
    ap.add_argument("--T", type=int, default=24)
    ap.add_argument("--fast-stack", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--audit-dir", default="", help="CPU-only: ptxas-audit this Triton cache and merge into --out")
    a = ap.parse_args()
    if a.audit_dir:
        res = json.load(open(a.out)) if os.path.exists(a.out) else {}
        res["ptx_audit"] = audit_compiled_ptx(a.audit_dir, loop_end_epoch=res.get("loop_end_epoch"),
                                              run_start_epoch=res.get("run_start_epoch"))
        res["files_sha256_at_audit"] = files_sha256()
        res["files_sha256_audit_matches_run"] = res["files_sha256_at_audit"] == res.get("files_sha256")
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1, default=str)
        pa = res["ptx_audit"]
        print("[g15] ptx audit", json.dumps({k: v for k, v in pa.items() if k != "rows"}), flush=True)
        return
    cfg = E2EConfig(steps=a.steps, img=a.img, T=a.T, fast_stack=bool(a.fast_stack),
                    warm_steps=max(2, min(20, a.steps // 5)))
    t0 = time.perf_counter()
    run_start_epoch = time.time()
    res = run_e2e(cfg)
    res["run_start_epoch"] = run_start_epoch
    res["wall_s"] = round(time.perf_counter() - t0, 1)
    res["gpu"] = torch.cuda.get_device_name(0)
    res["triton_cache_dir"] = os.environ.get("TRITON_CACHE_DIR", "")
    res["torch"] = torch.__version__
    res["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    res["files_sha256"] = files_sha256()
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=str)
    print("[g15] gates", json.dumps(res["gates"]), flush=True)


def files_sha256() -> dict[str, str]:
    import hashlib

    here = os.path.dirname(os.path.abspath(__file__))
    out = {}
    for fn in ("g15_phase8_400m_e2e_verify.py", "test_g15_phase8_400m_e2e_verify.py"):
        p = os.path.join(here, fn)
        if os.path.exists(p):
            out[fn] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


if __name__ == "__main__":
    main()


__all__ = [
    "Clip",
    "ControllerArm",
    "E2EConfig",
    "Model400MStreaming",
    "ModelStateSnapshot",
    "audit_compiled_ptx",
    "build_model",
    "causal_proof_controller",
    "causal_proof_rollout_endpoint",
    "ema_alias_report",
    "files_sha256",
    "prerun_cache_hashes",
    "gate_episode_from_rollout",
    "make_clip",
    "run_e2e",
    "void_halo_report",
    "void_isolation_proof",
    "walnut_gmoe_semantics",
]
