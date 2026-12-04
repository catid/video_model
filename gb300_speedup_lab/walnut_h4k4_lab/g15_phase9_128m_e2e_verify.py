#!/usr/bin/env python3
"""Task G15-B2 (Phase 9): 128M SPRINT-VOS v2 + QM-K2 -- 100-step live 2-node RoCEv2 DDP E2E verification and the
>= 1,024-frame causal streaming gate.

Part 1 -- `G15Phase9E2E` (one object per rank; `run_e2e` drives it):
  * G12-C `G12E2EHarness` (frozen CUDA-graphed 400M H4-K4 teacher -> 128M SlimB+IC2 + QM-K2 student endpoint KD,
    G11-C MFBank carry + causal no-grad rollout + student DAgger, learnability-regret replay), built with
    `replica_sync_every=0` (no parameter broadcasts at all: every rank must stay bit-identical on its own).
  * Production DDP gradient path: `ema_clip.FusedGPUZClip` bound to EVERY leaf optimizer (Walnut G3 + KD head + carry)
    and `ema_clip.register_bf16_zclip_comm_hook(prefer_cpp=True)` on the DDP unit. With the deterministic stack
    (`install_g13_det_muon_zclip()` then `install_g14_det_ddp_cpp_and_okls()`, BEFORE any model / DDP / hook is built)
    the production registrar resolves to the G14-A C++ deterministic hook and the optimizer kernels to the G13-A
    shims; `det=False` is the negative control (A5-cpp atomic hook + atomic optimizer kernels).
  * Stateful Mem-GRPO: a `CausalControllerGRU64` memory-write controller trained with clipped GRPO on G sibling
    continuations (`run_mem_siblings`, exact state-clone branching) of a `MemControlledStreamer` over the rank's own
    endpoint stream. The streamer runs a stack-free 128M twin whose weights are synced from the live student at every
    Mem-GRPO round (same parameters, inference numerics of the deployment streamer). The controller is replicated:
    its GRPO gradients are all-reduced (SUM / world_size, one flat NCCL collective, identical on every rank) before
    a deterministic Adam step, so controller params + optimizer state stay bit-identical across ranks while every
    rank contributes its own rollouts. Every rank issues the same collectives every round (tied / NaN groups
    contribute zero gradients instead of skipping the collective).
  * Signal caveat (stated, not hidden): with a random-init student and i.i.d. synthetic GT, sibling rewards differ only
    at float-noise level (soft-Jaccard range ~1e-6..1e-5; binary J&F exactly tied), so `group_advantages` normalises
    noise. Part 1 therefore verifies that the replicated Mem-GRPO update path is wired, deterministic and
    replica-identical end to end -- not that the controller learns. Rounds are logged as exactly tied / effectively
    tied (reward range < 1e-4).
  * The lagged twin doubles as the regret replay's EMA reference (`G12E2EHarness.ema_endpoint_loss`); the sampled
    replay key picks the next step's endpoint `t_end` (deterministic per rank).
  * Gate data: `collect_state` (every student / carry / KD-head param, every floating optimizer + zclip tensor) plus
    the controller params, buffers and Adam state, compared bitwise across ranks by the test (`compare_across_ranks`).

Part 2 -- streaming gate (`stream_gate`, `causal_no_leak`, `sibling_isolation`):
  `prepare_g12_fast_stream_model` (BF16 weight pre-cast) + CUDA-graphed `MemControlledStreamer`, >= 1,024 consecutive
  causal frames, allocated / reserved bytes logged at frames 64 / 256 / 512 / 1024 (0 B drift), sustained FPS at
  384^2 / 512^2 for k_mem 8 and 16, exact future-frame no-leak and exact G=8 sibling isolation.

Zero edits to `b300_400m_scratch/` and to every committed lab module.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g11_phase8_causal_recovery_mfbank_carry as g11
from gb300_speedup_lab.walnut_h4k4_lab import g12_grpo_controller_harness as G
from gb300_speedup_lab.walnut_h4k4_lab import g12_phase9_e2e_kd_dagger_polish as g12
from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7

# =============================================================================
# Deterministic stack (G13-A + G14-A)
# =============================================================================


def install_det_stack() -> dict[str, Any]:
    """Canonical order: G13-A first (optimizer kernel shims), then G14-A (C++ deterministic comm hook layered over
    G13-A's registrar + OKLS staging zero-init). Must run before the optimizer / DDP / comm hook are built."""
    from gb300_speedup_lab.walnut_h4k4_lab import g13_det_muon_zclip_sm103 as g13
    from gb300_speedup_lab.walnut_h4k4_lab import g14_det_ddp_cpp_and_okls_sm103 as g14

    g13.install_g13_det_muon_zclip()
    g14.install_g14_det_ddp_cpp_and_okls()
    return {"g13": g13.g13_det_muon_zclip_status()["active"], "g14": g14.g14_status()["active"]}


def uninstall_det_stack() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import g13_det_muon_zclip_sm103 as g13
    from gb300_speedup_lab.walnut_h4k4_lab import g14_det_ddp_cpp_and_okls_sm103 as g14

    g14.uninstall_g14_det_ddp_cpp_and_okls()
    g13.uninstall_g13_det_muon_zclip()


# =============================================================================
# Twin (stack-free inference copy synced from the live student)
# =============================================================================


def _strip(name: str) -> str:
    return name.replace("._orig_mod", "").replace("_orig_mod.", "")


def twin_param_pairs(student: nn.Module, twin: nn.Module) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(twin_param, student_param) pairs by compile-wrapper-stripped name. Every twin parameter must have a
    same-shape student source (the student additionally owns the G11-C carry, which the twin never uses)."""
    src = {_strip(n): p for n, p in student.named_parameters()}
    pairs, missing = [], []
    for n, p in twin.named_parameters():
        s = src.get(_strip(n))
        if s is None or tuple(s.shape) != tuple(p.shape):
            missing.append(n)
        else:
            pairs.append((p, s))
    if missing:
        raise RuntimeError(f"twin params without a same-shape student source: {missing[:8]} (+{len(missing) - 8 if len(missing) > 8 else 0})")
    return pairs


@torch.no_grad()
def sync_twin_(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    for d, s in pairs:
        d.copy_(s.detach())


# =============================================================================
# Replicated Mem-GRPO update
# =============================================================================


def allreduce_mean_grads_(params: list[nn.Parameter], world_size: int, *, local_valid: bool = True) -> int:
    """Flat SUM all-reduce of the grads (missing grads = zeros) plus ONE trailing element carrying this rank's
    `local_valid` flag; grads are divided by world_size and written back. Returns the GLOBAL number of valid ranks
    (identical on every rank: NCCL returns the same reduced buffer everywhere), so callers can skip the optimizer
    step when no rank had a learning signal -- with zero extra collectives."""
    import torch.distributed as dist

    gs = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    flat = torch._utils._flatten_dense_tensors(gs)
    buf = torch.cat([flat, flat.new_full((1,), 1.0 if local_valid else 0.0)])
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.all_reduce(buf)
    n_valid = int(round(float(buf[-1])))
    flat = buf[:-1].div_(float(world_size)) if world_size > 1 else buf[:-1]
    for p, v in zip(params, torch._utils._unflatten_dense_tensors(flat, gs)):
        p.grad = v.clone()
    return n_valid


def mem_grpo_update_replicated(ctrl: G.CausalControllerGRU64, ref: G.CausalControllerGRU64 | None, sibs: list[G.SiblingResult],
                               rewards: torch.Tensor, opt: torch.optim.Optimizer, cfg: G.GRPOConfig, world_size: int
                               ) -> dict[str, Any]:
    """`G.mem_grpo_update` with the controller gradients averaged over ranks before every Adam step. A tied / NaN
    group contributes ZERO gradients (the rank still joins every collective, so no rank ever waits on another); when
    NO rank has a valid group the Adam step is skipped on every rank (same decision everywhere, like G12's skip)."""
    adv, info = G.group_advantages(rewards, std_eps=cfg.std_eps, min_group_std=cfg.min_group_std)
    valid = not (info["tied"] or info["nan_group"])
    obs = torch.stack([s.feats[:, 0] for s in sibs])
    acts = torch.stack([s.actions[:, 0] for s in sibs])
    old = torch.stack([s.logp[:, 0] for s in sibs])
    dec = torch.stack([s.decide for s in sibs]).to(obs.device) & (acts >= 0)
    A = ctrl.n_actions
    legal = dec[..., None].expand(-1, -1, A).clone()
    legal[..., 0] |= ~dec
    acts_c = torch.where(dec, acts, torch.zeros_like(acts))
    h0 = torch.cat([s.h0 for s in sibs], 0)
    params = [p for p in ctrl.parameters() if p.requires_grad]
    stats: dict[str, Any] = {}
    loss_v = 0.0
    n_valid, stepped = 0, 0
    for _ in range(cfg.inner_epochs):
        opt.zero_grad(set_to_none=True)
        if valid:
            loss, stats = G.grpo_loss(ctrl, ref, obs.float(), legal, acts_c, old.float(), adv, clip=cfg.clip,
                                      kl_coef=cfg.kl_coef, h0=h0)
            loss.backward()
            loss_v = float(loss.detach())
        n_valid = allreduce_mean_grads_(params, world_size, local_valid=valid)
        if n_valid > 0:
            opt.step()
            stepped += 1
    opt.zero_grad(set_to_none=True)
    r = rewards.double()
    return {**info, **stats, "loss": loss_v, "local_valid": valid, "global_valid_ranks": n_valid, "adam_steps": stepped,
            "reward_std": float(r.std(unbiased=False)) if bool(torch.isfinite(r).all()) else float("nan"),
            "reward_range": float(r.max() - r.min()) if bool(torch.isfinite(r).all()) else float("nan")}


@torch.no_grad()
def soft_jaccard_rewards(sibs: list[G.SiblingResult], gt: torch.Tensor, scored: torch.Tensor) -> torch.Tensor:
    """Per-sibling mean soft Jaccard `sum(p*g) / sum(p + g - p*g)` (p = sigmoid(logit)) over SCORED ticks only
    (unknown_void / unlabeled ticks excluded, exactly like `mem_sibling_rewards`). A continuous surrogate of the
    binary J&F: on short synthetic horizons the thresholded J&F of all G siblings is frequently identical (tied
    group -> zero advantage -> no GRPO signal), while the soft score still ranks the memory decisions. FP64, B = 1."""
    sc = scored.to(dtype=torch.bool, device=gt.device)
    g = gt.to(torch.float64).reshape(gt.shape[0], -1)
    out = []
    for s in sibs:
        p = torch.sigmoid(s.mask_logits[:, 0].to(torch.float64).reshape(s.mask_logits.shape[0], -1))
        inter = (p * g).sum(1)
        union = (p + g - p * g).sum(1).clamp_min(1e-12)
        j = inter / union
        out.append(j[sc].mean() if bool(sc.any()) else torch.tensor(float("nan"), dtype=torch.float64, device=g.device))
    return torch.stack(out).cpu()


# =============================================================================
# Part 1: E2E harness
# =============================================================================


@dataclass
class G15E2EConfig:
    img: int = 384
    mbs: int = 4
    ep_mbs: int = 2
    ep_len: int = 26                 # endpoint stream length (frames 0 .. ep_len-1)
    t_end_min: int = 10
    student_stack: str = "nvfp4"
    w_endpoint: float = 0.5
    dagger_p_start: float = 0.5
    seed: int = 0
    # Mem-GRPO
    mem_every: int = 10
    mem_k: int = 8
    mem_G: int = 8
    mem_horizon: int = 8
    mem_t_branch: int = 16           # > graph warmup: siblings branch from a captured steady state
    mem_decision_every: int = 2
    mem_lr: float = 1e-3
    mem_kl: float = 0.01
    mem_cuda_graph: bool = True      # graphed Mem streamer (twin weights are synced IN PLACE: replays read them)


class G15Phase9E2E:
    """Per-rank Phase-9 E2E state (see the module docstring). Build AFTER `install_det_stack()` for the det arm."""

    def __init__(self, cfg: G15E2EConfig, device: torch.device, *, rank: int = 0, world_size: int = 1) -> None:
        from second_opt.vos import ema_clip as ec

        self.cfg, self.dev, self.rank, self.ws = cfg, device, int(rank), int(world_size)
        S = int(cfg.img)
        torch.manual_seed(cfg.seed)
        teacher = p7.build_phase7_teacher_400m_h4k4(device, img_size=S, t_len=8)
        student = p7.build_phase7_student_128m(device, img_size=S, t_len=8, with_qm=True, sm103_stack=cfg.student_stack)
        twin = p7.build_phase7_student_128m(device, img_size=S, t_len=8, with_qm=True, sm103_stack="none").eval()
        for p in twin.parameters():
            p.requires_grad_(False)
        self.h = g12.build_g12_e2e_harness(
            student, teacher, device=device, compile_student=True,
            cfg=g12.G12E2EConfig(w_endpoint=cfg.w_endpoint, rollout_window=8, dagger_p_start=cfg.dagger_p_start,
                                 replica_sync_every=0))
        with torch.no_grad():
            g = torch.Generator(device=device).manual_seed(cfg.seed + 17)
            self.h.unit.carry.gamma.copy_(torch.randn(self.h.unit.carry.gamma.shape, device=device, generator=g) * 0.05)
        self._bcast_(self.h.unit.parameters())
        self.twin = twin
        self.twin_pairs = twin_param_pairs(student, twin)
        # production DDP gradient path: ema_clip ZClip on every leaf optimizer + the production comm-hook registrar
        b = self.h.base
        self.zc = ec.FusedGPUZClip(device, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
        for o in b.optimizer.opts:
            if not ec.attach_clip_scale_to_optimizer(o, self.zc):
                raise RuntimeError(f"attach_clip_scale_to_optimizer(ema_clip) failed for {type(o).__name__}")
        b.zclip = None
        self.params = [p for p in self.h.unit.parameters() if p.requires_grad]
        self.n_train = int(sum(p.numel() for p in self.params))
        self.hook_state = ec.register_bf16_zclip_comm_hook(b.student, expected_trainable_numel=self.n_train, prefer_cpp=True)
        self.hook_state.zclip = self.zc
        # Mem-GRPO controller (replicated) + streamer on the twin
        M = int(cfg.mem_k) - 2
        torch.manual_seed(cfg.seed + 101)
        self.ctrl = G.CausalControllerGRU64(G.mem_feat_dim(M), G.mem_n_actions(M)).to(device)
        self._bcast_(self.ctrl.parameters())
        self.ctrl_ref = copy.deepcopy(self.ctrl).eval()
        for p in self.ctrl_ref.parameters():
            p.requires_grad_(False)
        self.ctrl_opt = torch.optim.Adam(self.ctrl.parameters(), lr=float(cfg.mem_lr), foreach=False)
        self.grpo_cfg = G.GRPOConfig(G=int(cfg.mem_G), horizon=int(cfg.mem_horizon), kl_coef=float(cfg.mem_kl))
        scfg = p7.Phase7StreamConfig(k_mem=int(cfg.mem_k), kv_policy="two_timescale", use_qm=True, use_nvsubq_fft=True,
                                     cuda_graph=bool(cfg.mem_cuda_graph))
        self.streamer = G.MemControlledStreamer(twin, scfg, self.ctrl, G.MemControlConfig(
            decision_every=int(cfg.mem_decision_every), default_mode="policy"))
        # regret replay over this rank's endpoint keys
        self.replay = g12.AsyncRegretReplay([(self.rank, t) for t in range(int(cfg.t_end_min), int(cfg.ep_len))],
                                            seed=cfg.seed + 7, lag=1)
        self.t_end = int(cfg.ep_len) - 2
        self.mem_rounds: list[dict[str, Any]] = []
        self.loss_hist: list[torch.Tensor] = []
        self.clip_hist: list[torch.Tensor] = []
        self.step_ms: list[float] = []
        self.wall_step_s: list[float] = []
        self.mem_round_s: list[float] = []

    def _bcast_(self, params: Any) -> None:
        import torch.distributed as dist

        if self.ws > 1 and dist.is_initialized():
            with torch.no_grad():
                for p in params:
                    dist.broadcast(p.data, 0)

    # ---- data (deterministic per (rank, step)) ----------------------------------------------------------------
    def batch(self, step: int) -> dict[str, torch.Tensor]:
        c, S = self.cfg, int(self.cfg.img)
        B, Be, TL = int(c.mbs), int(c.ep_mbs), int(c.ep_len)
        g = torch.Generator(device=self.dev).manual_seed(1_000_003 * (self.rank + 1) + 7919 * step + c.seed)
        r = lambda *s: torch.rand(*s, device=self.dev, generator=g)  # noqa: E731
        pm = torch.zeros(B, 1, S, S, device=self.dev)
        o = (step % 5) * (S // 32)
        pm[:, :, S // 4 + o: S // 2 + o, S // 4: S // 2] = 1.0
        vf = torch.ones(B, 8, device=self.dev)
        vf[(self.rank + step) % B, (2 + step) % 8] = 0.0                       # one unknown_void KD frame
        ev = torch.zeros(Be, TL, device=self.dev)
        ev[0, 3 + (step % 4): 6 + (step % 4)] = 1.0                          # unknown_void endpoint-stream frames
        return {"frames": r(B, 8, 3, S, S), "prompt_mask": pm, "targets": (r(B, 8, 1, S, S) > 0.7).float(),
                "ep_frames": r(Be, TL, 3, S, S), "ep_prompt": pm[:Be].clone(),
                "ep_targets": (r(Be, TL, 1, S, S) > 0.7).float(), "valid_frame_mask": vf, "ep_frame_void": ev}

    # ---- one training step ------------------------------------------------------------------------------------
    def train_step(self, step: int) -> dict[str, Any]:
        w0 = time.perf_counter()
        b = self.batch(step)
        h = self.h
        t_end = int(self.t_end)
        torch.cuda.synchronize(self.dev)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        self.hook_state.reset_step()
        logs = h.forward_backward(b["frames"], b["prompt_mask"], b["targets"], b["ep_frames"], b["ep_prompt"],
                                  b["ep_targets"], t_end, step=step, valid_frame_mask=b["valid_frame_mask"],
                                  ep_frame_void=b["ep_frame_void"])
        self.zc.clip(self.params, hook_state=self.hook_state)
        h.clip_and_step()
        e1.record()
        # learnability-regret replay: lagged twin = EMA multi-view reference; next t_end from the replay sampler
        ema_l = h.ema_endpoint_loss(self.twin, b["ep_frames"], b["ep_prompt"], b["ep_targets"], t_end,
                                    ep_frame_void=b["ep_frame_void"])
        regret = g11.endpoint_regret(logs["ep_loss_per_endpoint"], ema_l)
        keys = [(self.rank, t_end)] * int(regret.numel())
        self.replay.submit(keys, regret, b["ep_frame_void"][:, t_end], step=step)
        nxt, _hard = self.replay.sample(1, step + 1)
        self.t_end = int(min(max(int(nxt[0][1]), int(self.cfg.t_end_min)), int(self.cfg.ep_len) - 1)) if nxt else t_end
        torch.cuda.synchronize(self.dev)
        self.step_ms.append(e0.elapsed_time(e1))
        self.loss_hist.append(logs["loss"].detach().float().reshape(1))
        self.clip_hist.append(self.zc.clip_scale.detach().float().reshape(1).clone())
        self.wall_step_s.append(time.perf_counter() - w0)
        out = {"t_end": t_end}
        if self.cfg.mem_every > 0 and (step + 1) % int(self.cfg.mem_every) == 0:
            m0 = time.perf_counter()
            out["mem"] = self.mem_round(step, b)
            self.mem_round_s.append(time.perf_counter() - m0)
        return out

    # ---- one Mem-GRPO round -----------------------------------------------------------------------------------
    def mem_round(self, step: int, b: dict[str, torch.Tensor]) -> dict[str, Any]:
        c = self.cfg
        sync_twin_(self.twin_pairs)
        st = self.streamer
        H = int(c.mem_horizon)
        # branch only from a CUDA-graph-captured steady state (the streamer captures after `graph_warmup_ticks`)
        tb = max(int(c.mem_t_branch), (int(st.graph_warmup_ticks) + 2) if c.mem_cuda_graph else 0)
        L = tb + H
        # this rank's Mem clip: the endpoint stream's first `ep_len` frames, extended causally by fresh frames
        # (deterministic per (rank, step)) when the branch point needs a longer warmup; unknown_void ticks unscored
        S = int(c.img)
        g = torch.Generator(device=self.dev).manual_seed(7_000_003 * (self.rank + 1) + 104_729 * step + c.seed)
        n_ext = max(0, L - int(b["ep_frames"].shape[1]))
        frames = torch.cat([b["ep_frames"][0:1], torch.rand(1, n_ext, 3, S, S, device=self.dev, generator=g)], 1)[:, :L]
        gt = torch.cat([b["ep_targets"][0, :, 0] > 0.5, torch.rand(n_ext, S, S, device=self.dev, generator=g) > 0.7], 0)[:L]
        scored = torch.cat([b["ep_frame_void"][0] < 0.5, torch.ones(n_ext, dtype=torch.bool, device=self.dev)], 0)[:L]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.inference_mode():
                st.reset(frames[:, 0], b["ep_prompt"][0:1])
                st.set_decide(False)
                st.set_noise(None)
                for t in range(1, tb):
                    st.step(frames[:, t], frame_idx=t)
            gen = torch.Generator().manual_seed(int(c.seed) * 1_000_003 + 101 * self.rank + step)
            graph_at_branch = bool(st.graph_active)
            torch.cuda.synchronize(self.dev)
            m_pre = int(torch.cuda.memory_allocated(self.dev))
            sibs, info = G.run_mem_siblings(st, frames, t_branch=tb, horizon=H, G=int(c.mem_G), gen=gen,
                                            decision_every=int(c.mem_decision_every))
        R_jf = G.mem_sibling_rewards(sibs, gt[tb: tb + H], scored[tb: tb + H], lam=0.0)
        R = soft_jaccard_rewards(sibs, gt[tb: tb + H], scored[tb: tb + H])
        n_distinct = len({tuple(s_.actions[:, 0].tolist()) for s_ in sibs})
        res = mem_grpo_update_replicated(self.ctrl, self.ctrl_ref, sibs, R, self.ctrl_opt, self.grpo_cfg, self.ws)
        del sibs
        torch.cuda.synchronize(self.dev)
        # exact net growth of the whole round (sibling group + rewards + replicated update, logs freed). Round 1 also
        # allocates the controller's Adam moments (+ its flat grad buffers); every later round must be exactly 0 B.
        m_post = int(torch.cuda.memory_allocated(self.dev))
        rec = {"step": int(step), "rewards": [round(float(x), 6) for x in R], "rewards_binary_jf": [round(float(x), 6) for x in R_jf],
               "reward_std": res["reward_std"], "reward_range": res["reward_range"],
               # float-noise-level spread: the update is still taken (deterministically, replica-identically) but it
               # carries no learning signal on a random-init backbone + i.i.d. synthetic GT (see module docstring)
               "effectively_tied_range_lt_1e-4": bool(res["reward_range"] < 1e-4) if math.isfinite(res["reward_range"]) else True,
               "tied": bool(res["tied"]), "nan_group": bool(res["nan_group"]), "loss": round(float(res["loss"]), 6),
               "global_valid_ranks": int(res["global_valid_ranks"]), "adam_steps": int(res["adam_steps"]),
               "n_distinct_action_seqs": n_distinct, "t_branch": int(tb), "graph_at_branch": graph_at_branch,
               "mem_alloc_before_siblings": m_pre, "net_growth_bytes": m_post - m_pre,
               "g12_sibling_spread_metric_bytes": int(info["hbm_drift_bytes"])}
        self.mem_rounds.append(rec)
        return rec

    # ---- gate data ------------------------------------------------------------------------------------------
    def collect_state(self) -> dict[str, torch.Tensor]:
        from gb300_speedup_lab.walnut_h4k4_lab import test_g13_det_muon_zclip_sm103 as T13

        st = dict(T13.collect_state(self.h.unit, self.h.base.optimizer, self.zc))
        for n, p in self.ctrl.named_parameters():
            st[f"ctrl/param/{n}"] = p.data
        for n, bf in self.ctrl.named_buffers():
            st[f"ctrl/buf/{n}"] = bf
        pid = {id(p): n for n, p in self.ctrl.named_parameters()}
        for p, s in self.ctrl_opt.state.items():
            for k, v in s.items():
                if isinstance(v, torch.Tensor) and v.is_cuda:
                    st[f"ctrl/opt/{pid[id(p)]}/{k}"] = v
        return st

    def close(self) -> None:
        self.streamer.close()


def compare_across_ranks(state: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Bitwise compare of every tensor against rank 0's copy (NaN-safe), grouped by family."""
    import torch.distributed as dist

    from gb300_speedup_lab.walnut_h4k4_lab import test_g13_det_muon_zclip_sm103 as T13

    ws = dist.get_world_size()
    names = sorted(state)
    allnames: list[Any] = [None] * ws
    dist.all_gather_object(allnames, names)
    bad: dict[str, list[str]] = {"param": [], "opt": [], "zclip": [], "ctrl": []}
    counts = {k: 0 for k in bad}
    maxdiff, nan_t = 0.0, []
    for n in names:
        fam = "param" if n.startswith("param/") else "zclip" if n.startswith("zclip") else "ctrl" if n.startswith("ctrl/") else "opt"
        counts[fam] += 1
        t = state[n].detach()
        ref = t.clone()
        dist.broadcast(ref, 0)
        if not T13.bitwise_equal(ref, t):
            bad[fam].append(n)
            if t.is_floating_point():
                d = (ref.double() - t.double()).abs()
                maxdiff = max(maxdiff, float(torch.nan_to_num(d, nan=float("inf")).max()))
        if t.is_floating_point() and bool(torch.isnan(t).any()):
            nan_t.append(n)
    return {"same_tensor_set": all(x == names for x in allnames), "counts": counts,
            "mismatch": {k: len(v) for k, v in bad.items()}, "examples": {k: v[:6] for k, v in bad.items() if v},
            "max_abs_diff": maxdiff, "tensors_with_nan": nan_t}


# =============================================================================
# Part 2: streaming gate
# =============================================================================


def build_stream_inputs(S: int, T: int, device: torch.device, seed: int = 1) -> tuple[nn.Module, torch.Tensor, torch.Tensor]:
    """128M SPRINT-VOS v2 + QM-K2 eval model (QM refiner zero-init weights given small noise, as the G12 benches) and
    a fixed random clip + box prompt."""
    torch.manual_seed(seed)
    model = p7.build_phase7_student_128m(device, img_size=S, t_len=8, with_qm=True).eval()
    with torch.no_grad():
        for _n, p in model.qm_refiner.named_parameters():
            if bool((p == 0).all()):
                p.normal_(0.0, 0.02)
    g = torch.Generator(device=device).manual_seed(seed)
    frames = torch.rand(1, T, 3, S, S, device=device, generator=g)
    pm = torch.zeros(1, 1, S, S, device=device)
    pm[:, :, S // 4: S // 2, S // 4: S // 2] = 1.0
    return model, frames, pm


def make_fast_mem_streamer(model: nn.Module, frames: torch.Tensor, pm: torch.Tensor, *, k_mem: int,
                           decision_every: int = 1, default_mode: str = "sliding", seed: int = 3,
                           cuda_graph: bool = True) -> tuple[Any, dict[str, Any], G.CausalControllerGRU64, nn.Module]:
    """BF16 weight pre-cast (`prepare_g12_fast_stream_model`) + `MemControlledStreamer` (CUDA graph)."""
    cfg = p7.Phase7StreamConfig(k_mem=int(k_mem), kv_policy="two_timescale", use_qm=True, use_nvsubq_fft=True)
    fast, info = g12.prepare_g12_fast_stream_model(model, cfg, frames[:, 0], pm, frames[:, 1:20])
    torch.manual_seed(seed)
    M = int(k_mem) - 2
    ctrl = G.CausalControllerGRU64(G.mem_feat_dim(M), G.mem_n_actions(M)).to(frames.device)
    st = G.MemControlledStreamer(fast, dataclasses.replace(cfg, cuda_graph=bool(cuda_graph)), ctrl,
                                 G.MemControlConfig(decision_every=int(decision_every), default_mode=default_mode))
    return st, info, ctrl, fast


def stream_gate(S: int, k_mem: int, *, n_frames: int = 1100, clip_len: int = 121, decision_every: int = 1,
                default_mode: str = "sliding", reps: int = 3, device: torch.device | None = None,
                log_frames: tuple[int, ...] = (64, 256, 512, 1024)) -> dict[str, Any]:
    """`reps` x >= 1,024 consecutive causal frames through the pre-cast graphed Mem streamer (cycling a fixed clip,
    `reset` between reps): allocated / reserved bytes at `log_frames` of every rep. The gate metric is the drift over
    each rep's CONSECUTIVE frames (max over reps of max - min within the rep). Each `reset` drops and re-captures the
    tick CUDA graph, so the steady level can differ by a bounded amount between reps; that cross-reset spread is
    reported separately (`cross_reset_*`), it is not frame-to-frame drift. Sustained wall FPS after warmup per rep
    (median reported, slowest rep too)."""
    dev = device or torch.device("cuda")
    out: dict[str, Any] = {"img": S, "k_mem": k_mem, "frames": n_frames, "decision_every": decision_every,
                           "default_mode": default_mode, "reps": reps}
    with p7.tf32_enabled():
        model, frames, pm = build_stream_inputs(S, clip_len, dev)
        st, info, ctrl, fast = make_fast_mem_streamer(model, frames, pm, k_mem=k_mem, decision_every=decision_every,
                                                      default_mode=default_mode)
        out["precast_params"] = int(info["precast_params"])
        mem_log: dict[str, dict[str, int]] = {}
        walls: list[float] = []
        ctrl_ticks: list[int] = []
        nonfin = torch.zeros((), device=dev, dtype=torch.int64)
        warm = 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for rep in range(int(reps)):
                st.reset(frames[:, 0], pm)
                n0 = int(st.buffers["n_ctrl"])
                warm = max(32, st.graph_warmup_ticks + 4)
                t_w0 = None
                for t in range(1, n_frames + 1):
                    if decision_every > 1:
                        st.set_decide((t % decision_every) == 0)
                    o = st.step(frames[:, t % clip_len], frame_idx=t)
                    nonfin += (~torch.isfinite(o["mask_logits"])).sum()
                    if t == warm:
                        torch.cuda.synchronize(dev)
                        t_w0 = time.perf_counter()
                    if t in log_frames:
                        mem_log[f"rep{rep}_f{t}"] = {"allocated": int(torch.cuda.memory_allocated(dev)),
                                                     "reserved": int(torch.cuda.memory_reserved(dev))}
                torch.cuda.synchronize(dev)
                walls.append((time.perf_counter() - t_w0) * 1e3 / (n_frames - warm))
                ctrl_ticks.append(int(st.buffers["n_ctrl"]) - n0)
        alloc = [v["allocated"] for v in mem_log.values()]
        resv = [v["reserved"] for v in mem_log.values()]

        def _within(kind: str) -> list[int]:
            return [int(max(v) - min(v)) for v in ([mem_log[f"rep{r}_f{f}"][kind] for f in log_frames if f"rep{r}_f{f}" in mem_log]
                                                   for r in range(int(reps))) if v]

        wa, wr = _within("allocated"), _within("reserved")
        wm = sorted(walls)[len(walls) // 2]
        out.update({"mem_log": mem_log,
                    "allocated_drift_bytes": int(max(wa)), "reserved_drift_bytes": int(max(wr)),
                    "allocated_drift_bytes_per_rep": wa, "reserved_drift_bytes_per_rep": wr,
                    "cross_reset_allocated_spread_bytes": int(max(alloc) - min(alloc)),
                    "cross_reset_reserved_spread_bytes": int(max(resv) - min(resv)),
                    "ms_per_frame_wall_reps": [round(w, 4) for w in walls], "ms_per_frame_wall": round(wm, 4),
                    "fps_wall": round(1000.0 / wm, 1), "fps_wall_min_rep": round(1000.0 / max(walls), 1),
                    "cuda_graph": bool(st.graph_active), "controller_ticks_per_rep": ctrl_ticks,
                    "warmup_ticks": int(warm), "nonfinite": int(nonfin)})
        st.close()
        del st, fast, model
    torch.cuda.empty_cache()
    return out


def _run_stream(st: Any, frames: torch.Tensor, pm: torch.Tensor, n: int, *, decision_every: int = 1) -> dict[str, torch.Tensor]:
    S = int(frames.shape[-1])
    ml = torch.zeros(n, 1, S, S, device=frames.device)
    act = torch.full((n,), -2, dtype=torch.long, device=frames.device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        st.reset(frames[:, 0], pm)
        for t in range(1, n):
            if decision_every > 1:
                st.set_decide((t % decision_every) == 0)
            o = st.step(frames[:, t], frame_idx=t)
            ml[t].copy_(o["mask_logits"][0, 0])
            act[t] = st.buffers["last_action"][0]
    torch.cuda.synchronize()
    return {"mask_logits": ml, "actions": act}


def causal_no_leak(S: int = 384, k_mem: int = 8, *, n: int = 200, t0: int = 100, device: torch.device | None = None) -> dict[str, Any]:
    """Future-frame perturbation: frames t' > t0 replaced by independent noise. Every output (mask logits) and every
    controller action at t <= t0 must be bit-identical (exact 0.0); outputs after t0 must change (sanity)."""
    dev = device or torch.device("cuda")
    with p7.tf32_enabled():
        model, frames, pm = build_stream_inputs(S, n, dev)
        st, _info, _c, _f = make_fast_mem_streamer(model, frames, pm, k_mem=k_mem, decision_every=1)
        a = _run_stream(st, frames, pm, n)
        pert = frames.clone()
        g = torch.Generator(device=dev).manual_seed(999)
        pert[:, t0 + 1:] = torch.rand(pert[:, t0 + 1:].shape, device=dev, generator=g)
        b = _run_stream(st, pert, pm, n)
        st.close()
    leak = float((a["mask_logits"][: t0 + 1] - b["mask_logits"][: t0 + 1]).abs().max())
    after = float((a["mask_logits"][t0 + 1:] - b["mask_logits"][t0 + 1:]).abs().max())
    return {"img": S, "k_mem": k_mem, "frames": n, "t0": t0, "max_abs_leak_t_le_t0": leak,
            "actions_identical_t_le_t0": bool(torch.equal(a["actions"][: t0 + 1], b["actions"][: t0 + 1])),
            "max_abs_change_after_t0": after, "controller_decisions": int((a["actions"] >= 0).sum())}


def sibling_isolation(S: int = 384, k_mem: int = 8, *, G_: int = 8, t_branch: int = 64, horizon: int = 16,
                      cont: int = 32, decision_every: int = 1, default_mode: str = "sliding",
                      device: torch.device | None = None) -> dict[str, Any]:
    """Exact G-sibling isolation on the graphed pre-cast Mem streamer:
    (1) `run_mem_siblings` twice with the same noise seed -> bit-identical siblings;
    (2) every sibling re-run ALONE from `restore(snapshot)` in REVERSE order with its own noise -> bit-identical to
        its in-group run (no state leaks between siblings);
    (3) after the group the stream continues bit-identically to a never-branched reference stream;
    (4) exact net HBM growth of two full sibling groups (all device logs dropped) is 0 B. (`run_mem_siblings`' own
        `hbm_drift_bytes` subtracts 512-B-rounded log sizes from `memory_allocated`, which counts whole allocator
        blocks, so it is reported only for reference.)"""
    dev = device or torch.device("cuda")
    T = t_branch + max(horizon, cont) + 1
    with p7.tf32_enabled():
        model, frames, pm = build_stream_inputs(S, T, dev)
        st, _info, ctrl, _f = make_fast_mem_streamer(model, frames, pm, k_mem=k_mem, decision_every=decision_every,
                                                     default_mode=default_mode)
        A = ctrl.n_actions
        de = int(decision_every)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st.reset(frames[:, 0], pm)
            st.set_decide(False)
            for t in range(1, t_branch):
                st.step(frames[:, t], frame_idx=t)
            torch.cuda.synchronize(dev)
            m_pre = int(torch.cuda.memory_allocated(dev))
            sib1, info1 = G.run_mem_siblings(st, frames, t_branch=t_branch, horizon=horizon, G=G_,
                                             gen=torch.Generator().manual_seed(5), decision_every=de)
            sib2, info2 = G.run_mem_siblings(st, frames, t_branch=t_branch, horizon=horizon, G=G_,
                                             gen=torch.Generator().manual_seed(5), decision_every=de)
            rep = all(torch.equal(a.mask_logits, b_.mask_logits) and torch.equal(a.actions, b_.actions) for a, b_ in zip(sib1, sib2))
            # keep only host copies of the logs, drop every device log -> exact net growth of the 2 groups (must be 0 B)
            sib1_ml = [x.mask_logits.cpu() for x in sib1]
            sib1_act = [x.actions.cpu() for x in sib1]
            del sib1, sib2
            torch.cuda.synchronize(dev)
            m_after_groups = int(torch.cuda.memory_allocated(dev))
            gen = torch.Generator().manual_seed(5)
            noises = [[G.gumbel_noise((1, A), gen).to(dev) for _ in range(horizon)] for _ in range(G_)]
            snap = st.snapshot()
            alone: dict[int, torch.Tensor] = {}
            for g_ in reversed(range(G_)):
                st.restore(snap)
                outs = []
                for i in range(horizon):
                    st.set_decide((i % de) == 0)
                    st.set_noise(noises[g_][i])
                    outs.append(st.step(frames[:, t_branch + i], frame_idx=t_branch + i)["mask_logits"].clone())
                alone[g_] = torch.stack(outs)
            st.restore(snap)
            st.set_decide(False)
            st.set_noise(None)
            cont_a = [st.step(frames[:, t_branch + i], frame_idx=t_branch + i)["mask_logits"].clone() for i in range(cont)]
            st.reset(frames[:, 0], pm)                       # never-branched reference stream
            st.set_decide(False)
            for t in range(1, t_branch):
                st.step(frames[:, t], frame_idx=t)
            cont_b = [st.step(frames[:, t_branch + i], frame_idx=t_branch + i)["mask_logits"].clone() for i in range(cont)]
        st.close()
    iso = all(torch.equal(alone[g_].cpu(), sib1_ml[g_]) for g_ in range(G_))
    cont_eq = all(torch.equal(x, y) for x, y in zip(cont_a, cont_b))
    distinct = len({tuple(a[:, 0].tolist()) for a in sib1_act})
    spread = max(float((sib1_ml[0] - m).abs().max()) for m in sib1_ml[1:])
    return {"img": S, "k_mem": k_mem, "G": G_, "t_branch": t_branch, "horizon": horizon, "decision_every": de,
            "default_mode": default_mode, "repeat_bit_identical": bool(rep), "alone_reverse_order_bit_identical": bool(iso),
            "continuation_after_group_bit_identical": bool(cont_eq), "distinct_action_sequences": distinct,
            "max_abs_spread_between_siblings": spread,
            "net_growth_bytes_two_groups": int(m_after_groups - m_pre),
            "g12_sibling_spread_metric_bytes": [int(info1["hbm_drift_bytes"]), int(info2["hbm_drift_bytes"])]}


__all__ = ["install_det_stack", "uninstall_det_stack", "twin_param_pairs", "sync_twin_", "allreduce_mean_grads_",
           "mem_grpo_update_replicated", "soft_jaccard_rewards", "G15E2EConfig", "G15Phase9E2E", "compare_across_ranks", "build_stream_inputs",
           "make_fast_mem_streamer", "stream_gate", "causal_no_leak", "sibling_isolation"]
