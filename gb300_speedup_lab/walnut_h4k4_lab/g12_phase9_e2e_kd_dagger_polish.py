#!/usr/bin/env python3
"""Task G12-C (Phase 9): end-to-end 2x GB300 DDP 400M -> 128M online endpoint KD + student DAgger, and the
CUDA-graphed 128M SPRINT-VOS v2 + QM-K2 streamer polish.

Part 1: E2E harness, built from the shipped pieces with zero edits to them:
  * G10 `Phase7DistillHarness`: frozen fast CUDA-graphed 400M H4-K4 teacher, 128M SlimB+IC2 student + QM K=2,
    `VOSLossQ4Gen20D` GT (+QM aux), Bernoulli-KL / cosine-feature KD, FusedGPUZClip, `DDP(static_graph=True)`.
  * G11-C `MFBankMaskCarry` + `DAggerMaskMixer` + `CausalRecoveryRollout` + `endpoint_recovery_loss` +
    `RegretReplaySampler`.

  One training step is ONE DDP forward/backward, so the reducer sees one static graph:
    1. No-grad, strictly causal rollout of the raw student over the endpoint stream (frames < t_end, bounded
       window memory). DAgger mixes the detached stride-16 prediction with GT; void frames and void pixels never
       inject GT. The result is the per-rank MFBank carry entering the endpoint call.
       - `GraphedRolloutForward` CUDA-graphs each no-grad call: bit-identical, ~13 ms/call at 512^2 vs ~73 ms eager
         (host-bound).
       - Graphs are re-captured after every optimizer step, using raw capture_begin/end in one shared pool; no
         `empty_cache` and no host sync.
    2. `G12E2EUnit.forward` (the DDP unit) runs ONE student call on [KD clip ; endpoint window] (same T, H, W).
       - The KD rows carry zero carry input (exactly zero residual). The endpoint rows carry the rank's own
         rollout carry.
       - This keeps the host enqueue of the step at the G10 level: +16.6 ms/step on 8x8x512 vs ~+180 ms for a
         separate endpoint fwd/bwd.
       - `fuse_batch=False` keeps two separate calls.
    3. loss = w_gt * GT + KD + w_ep * endpoint_recovery_loss, followed by one backward and zclip.
       - unknown_void / void_255 are isolated in BOTH the KD path (G10 masks) and the endpoint path (G11-C
         `where` masking, DDP-global denominators).
       - The carry is per-rank state: it is never broadcast. The unit is wrapped with
         `broadcast_buffers=False`, and the carry FQNs are also on the DDP ignore list.
    4. Learnability-regret replay: `logs["ep_loss_per_endpoint"]` and `ema_endpoint_loss` (EMA multi-view
       reference) give `g11.endpoint_regret`. `AsyncRegretReplay` feeds G11-C's deterministic 50/50
       `RegretReplaySampler` through pinned non_blocking D2H plus event polling, with 0 host syncs.
    5. Every `replica_sync_every` steps, rank 0's params are broadcast. The upstream Walnut optimizer is not bitwise
       replica-deterministic: on 2x GB300, grads were bit-identical after all-reduce, yet 51 params differed after
       12 steps.

  Steady-state host syncs: 0. The base G11-C rollout issued one pageable H2D copy per call (window index list)
  and one per DAgger draw. `ZeroSyncCausalRollout` / `DeviceDAggerMixer` replace these with a single pinned
  `non_blocking` table upload per step, bit-identical in values.

Part 2: streamer polish (`prepare_g12_fast_stream_model`).
  - Autocast-cast stock Linear / Conv weights are stored in BF16 once, instead of being re-cast on every CUDA-graph
    replay (276 cast kernels per tick).
  - The output is bit-exact (0.0) vs the eager BF16 twin on the original FP32 weights.
  - Speed: 384^2 4.94 -> 4.62 ms/frame (202.6 -> 216.7 FPS); 512^2 6.02 -> 5.72 ms/frame (166 -> 175 FPS).

Zero edits to `b300_400m_scratch/`, `phase7_128m_online_distill.py` and `g11_phase8_causal_recovery_mfbank_carry.py`.
"""

from __future__ import annotations

import dataclasses
import math
import os
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g11_phase8_causal_recovery_mfbank_carry as g11
from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7

# =============================================================================
# 1. Zero-sync rollout pieces (bit-identical to the G11-C ones)
# =============================================================================


def _pinned_to(x: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU tensor -> (pinned host copy kept alive by the caller, device tensor via ONE non_blocking H2D)."""
    if device.type != "cuda":
        return x, x.to(device)
    h = x.pin_memory()
    return h, h.to(device, non_blocking=True)


class DeviceDAggerMixer(g11.DAggerMaskMixer):
    """`DAggerMaskMixer` whose draws for a whole rollout come from ONE pinned non_blocking upload.

    `prefetch(B, step, t_lo, t_hi, device)` evaluates the SAME counter-seeded CPU generator per `(seed, step, t)`
    and stacks the rows, so `draws()` values are bit-identical to the base mixer. A `t` outside the prefetched
    range falls back to the base path (one pageable copy)."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self._tab: torch.Tensor | None = None
        self._host: torch.Tensor | None = None
        self._key: tuple | None = None

    def prefetch(self, B: int, step: int, t_lo: int, t_hi: int, device: torch.device | str) -> None:
        dev = torch.device(device)
        key = (int(B), int(step), int(t_lo), int(t_hi), dev)
        if key == self._key:
            return
        rows = [g11.DAggerMaskMixer.draws(self, int(B), int(step), t) for t in range(int(t_lo), int(t_hi))]
        tab = torch.stack(rows) if rows else torch.zeros(0, int(B), dtype=torch.bool)
        self._host, self._tab = _pinned_to(tab, dev)
        self._key = key

    def draws(self, B: int, step: int, t: int) -> torch.Tensor:
        k = self._key
        if k is not None and k[0] == int(B) and k[1] == int(step) and k[2] <= int(t) < k[3] and self._tab is not None:
            return self._tab[int(t) - k[2]]
        return super().draws(B, step, t)


class GraphedRolloutForward(nn.Module):
    """No-grad CUDA-graph replay of the raw student call `module(frames, prompt_mask)` for the causal rollout.

    The rollout's eager per-call cost is dominated by HOST enqueue: a 128M student forward on a Be=2 x W=8 window
    is ~13 ms of GPU work but 60-100 ms of Python and launches. One graph is kept per key:
    (frame / prompt shapes and dtypes, train/eval mode, autocast state, carry row shape). The MFBank carry is
    decoupled from the graph:
      - During capture, private static carry buffers are bound into the carry module, then the original buffers
        are restored.
      - Each replay copies the CURRENT carry values into those static buffers.
    So later re-binds of the carry buffers (e.g. the E2E unit's own `set_carry`) can never make a replay read
    stale memory.
    Grad mode, non-CUDA inputs or extra kwargs take the eager path. Replays are bit-identical to eager (tested).
    Only `mask_logits` / `occ_logits` are returned (cloned out of the graph pool), which is all the rollout reads.
    The graphs bake parameter and derived-weight-cache STORAGE. `G12E2EHarness.clip_and_step` calls
    `clear_graphs()` after every optimizer step: NVFP4 / MXFP8 student stacks re-materialize quantized weight caches
    after an update. A stale replay was observed to read freed memory, so the re-capture is not optional.
    """

    def __init__(self, module: nn.Module, carry: g11.MFBankMaskCarry | None, n_warmup: int = 2) -> None:
        super().__init__()
        self.module = module
        self.__dict__["_carry"] = carry           # plain ref (already a submodule of `module`)
        self.n_warmup = int(n_warmup)
        self._graphs: dict[tuple, tuple] = {}
        self._seen: set[tuple] = set()            # keys warmed up before (autotune done): later re-captures warm once
        self._pool: Any = None                     # ONE private mempool reused by every (re-)capture
        self._retired: list[tuple] = []

    @property
    def training(self) -> bool:                  # type: ignore[override]
        return bool(self.__dict__["_modules"]["module"].training) if "_modules" in self.__dict__ and "module" in self.__dict__["_modules"] else True

    @training.setter
    def training(self, v: bool) -> None:         # mode lives on the wrapped module (train()/eval() recurse into it)
        pass

    def clear_graphs(self) -> None:
        # Retire rather than destroy. A private mempool dies with its last graph, and re-using a dead pool handle trips
        # the caching allocator's use_count assert. The retired graphs (never replayed again) keep the shared pool
        # alive until the next capture into it, which reuses their freed blocks. Then they are dropped.
        self._retired.extend(self._graphs.values())
        self._graphs.clear()

    def forward(self, frames: torch.Tensor, prompt_mask: torch.Tensor, **kw: Any) -> dict[str, torch.Tensor]:
        c = self.__dict__["_carry"]
        if torch.is_grad_enabled() or (not frames.is_cuda) or kw or c is None or c.carry_mask.numel() == 0:
            return self.module(frames, prompt_mask, **kw)
        ac = torch.is_autocast_enabled("cuda")
        key = (tuple(frames.shape), frames.dtype, tuple(prompt_mask.shape), prompt_mask.dtype, frames.device,
               bool(self.module.training), ac, torch.get_autocast_dtype("cuda") if ac else None,
               tuple(c.carry_mask.shape), tuple(c.carry_valid.shape), torch.is_inference_mode_enabled())
        ent = self._graphs.get(key)
        if ent is None:
            s_f, s_p = frames.clone(), prompt_mask.clone()
            s_cm, s_cv = c.carry_mask.clone(), c.carry_valid.clone()
            orig = (c.carry_mask, c.carry_valid)
            c.carry_mask, c.carry_valid = s_cm, s_cv
            try:
                side = torch.cuda.Stream(device=frames.device)
                side.wait_stream(torch.cuda.current_stream(frames.device))
                with torch.cuda.stream(side):
                    for _ in range(1 if key in self._seen else self.n_warmup):   # autotune / lazy inits / weight caches
                        self.module(s_f, s_p)
                torch.cuda.current_stream(frames.device).wait_stream(side)   # stream-ordered: no host sync needed
                g = torch.cuda.CUDAGraph()
                if self._pool is None:
                    self._pool = torch.cuda.graph_pool_handle()
                # Raw capture_begin/end, NOT `with torch.cuda.graph(...)`: that context manager runs
                # `torch.cuda.synchronize(); gc.collect(); torch.cuda.empty_cache()` on entry. The empty_cache freed
                # the training step's cached blocks on every per-step re-capture, so the next step re-cudaMalloc'd
                # ~256 segments (+95 ms/step measured). The side stream is stream-ordered after the warmup.
                side.wait_stream(torch.cuda.current_stream(frames.device))
                with torch.cuda.stream(side):
                    g.capture_begin(pool=self._pool, capture_error_mode="thread_local")
                    try:
                        out = self.module(s_f, s_p)
                        res = {k: out[k] for k in ("mask_logits", "occ_logits") if isinstance(out.get(k), torch.Tensor)}
                    finally:
                        g.capture_end()
                torch.cuda.current_stream(frames.device).wait_stream(side)
                self._retired.clear()                      # the new graph now holds the shared pool
            finally:
                c.carry_mask, c.carry_valid = orig
            ent = (g, s_f, s_p, s_cm, s_cv, res)
            self._graphs[key] = ent
            self._seen.add(key)
        g, s_f, s_p, s_cm, s_cv, res = ent
        s_f.copy_(frames)
        s_p.copy_(prompt_mask)
        s_cm.copy_(c.carry_mask)
        s_cv.copy_(c.carry_valid)
        g.replay()
        return {k: v.clone() for k, v in res.items()}


class ZeroSyncCausalRollout(g11.CausalRecoveryRollout):
    """`CausalRecoveryRollout` with:
    - device-resident window index tables (one pinned upload per `(T, W, policy)`);
    - DAgger draw prefetch;
    - optionally (`cuda_graph=True`), CUDA-graph replay of each no-grad student call.
    Same windows, same values, 0 host syncs per call."""

    def __init__(self, *a: Any, cuda_graph: bool = False, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self._idx: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
        self.graphed: GraphedRolloutForward | None = None
        if cuda_graph:
            self.graphed = GraphedRolloutForward(self.raw, self.carry)
            self.raw = self.graphed                # the base rollout calls / toggles `self.raw`

    def window_table(self, T: int, device: torch.device) -> torch.Tensor:
        key = (int(T), int(self.cfg.window), str(self.cfg.mem_policy), torch.device(device))
        ent = self._idx.get(key)
        if ent is None:
            tab = torch.tensor([g11.window_indices(t, self.cfg.window, self.cfg.mem_policy) for t in range(int(T))],
                               dtype=torch.long)
            ent = _pinned_to(tab, torch.device(device))
            self._idx[key] = ent
        return ent[1]

    def _window(self, frames: torch.Tensor, t: int) -> torch.Tensor:
        return frames.index_select(1, self.window_table(int(frames.shape[1]), frames.device)[int(t)])

    def rollout(self, frames: torch.Tensor, prompt_mask: torch.Tensor, t_end: int, **kw: Any) -> g11.RolloutState:
        mixer = kw.get("mixer")
        if isinstance(mixer, DeviceDAggerMixer):
            gt = kw.get("gt_masks")
            K = int(kw["num_objects"]) if kw.get("num_objects") is not None else (
                int(gt.shape[2]) if isinstance(gt, torch.Tensor) and gt.dim() == 5 else 1)
            mixer.prefetch(int(frames.shape[0]) * K, int(kw.get("step", 0)), int(kw.get("t_start", 1)), int(t_end),
                           frames.device)
        return super().rollout(frames, prompt_mask, t_end, **kw)


# =============================================================================
# 2. E2E DDP unit + harness
# =============================================================================


class G12E2EUnit(nn.Module):
    """DDP unit: `Phase7DistillStudent` (KD clip) + the causal endpoint window, in ONE forward.

    - The KD clip runs carry-free: the carry is cleared, giving zero-input residual rows, so the carry params stay
      in the graph with zero grad.
    - The endpoint window runs with the rank's own rollout carry.
    - Params used by both calls get ONE summed grad per backward (a single AccumulateGrad per param), so
      `DDP(static_graph=True)` sees the same graph every step.
    """

    def __init__(self, distill: p7.Phase7DistillStudent, *, fuse_batch: bool = True) -> None:
        super().__init__()
        self.distill = distill
        self.fuse_batch = bool(fuse_batch)
        if g11.get_mfbank_mask_carry(distill.student) is None:
            raise ValueError("G12E2EUnit needs the G11-C MFBank carry mounted on the student")

    @property
    def carry(self) -> g11.MFBankMaskCarry:
        c = g11.get_mfbank_mask_carry(self.distill.student)
        assert c is not None
        return c

    def forward(
        self,
        frames: torch.Tensor,                    # [B, T, 3, H, W] KD clip
        prompt_mask: torch.Tensor,               # [B, 1, H, W]
        qm_prompt_ignore: torch.Tensor | None,   # [B, 1, H, W] void prompt pixels (or None)
        ep_frames: torch.Tensor,                 # [Be, W, 3, H, W] causal endpoint window (last frame = t_end)
        ep_prompt: torch.Tensor,                 # [Be, 1, H, W]
        ep_carry_mask: torch.Tensor,             # [Be*K, Hp, Wp] detached rollout carry
        ep_carry_valid: torch.Tensor,            # [Be*K]
        ep_prompt_ignore: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        c = self.carry
        if self.fuse_batch and tuple(frames.shape[1:]) == tuple(ep_frames.shape[1:]):
            return self._fused(frames, prompt_mask, qm_prompt_ignore, ep_frames, ep_prompt, ep_carry_mask,
                               ep_carry_valid, ep_prompt_ignore)
        c.clear()
        out = self.distill(frames, prompt_mask, qm_prompt_ignore)
        c.set_carry(ep_carry_mask, ep_carry_valid)
        kw: dict[str, Any] = {"return_aux": False}
        if ep_prompt_ignore is not None:
            kw["qm_prompt_ignore"] = ep_prompt_ignore
        ep = self.distill.student(ep_frames, ep_prompt, **kw)
        self.distill._tap.pop()                  # the endpoint call re-fired the decoder feature tap: discard it
        out["ep_mask_logits"] = ep["mask_logits"][:, -1:]
        ol = ep.get("occ_logits")
        out["ep_occ_logits"] = ol[:, -1:] if isinstance(ol, torch.Tensor) else None
        return out

    def _fused(self, frames: torch.Tensor, prompt_mask: torch.Tensor, qm_prompt_ignore: torch.Tensor | None,
               ep_frames: torch.Tensor, ep_prompt: torch.Tensor, ep_carry_mask: torch.Tensor,
               ep_carry_valid: torch.Tensor, ep_prompt_ignore: torch.Tensor | None) -> dict[str, Any]:
        """ONE student call on `[KD clip ; endpoint window]` (same T, H, W).

        This halves the host enqueue: the separate endpoint fwd + bwd doubled the step's Python and launch cost.
        - The KD rows carry v = 0 / m = 0 carry rows, so their residual input is exactly 0 and their outputs are
          the carry-free KD outputs (up to batch-shape kernel tiling).
        - The endpoint rows carry the rank's rollout carry.
        - Every output tensor is batch-leading and is split back: rows [:B] go to KD/GT, rows [B:] to the
          endpoint. A non-batch-leading output raises instead of being mis-split.
        - The carry buffer alternates between two fixed shapes: Be*K rows during the rollout and (B+Be)*K rows here.
          `set_carry` therefore re-binds it twice per step. That is harmless: DDP ignores the buffer, the rollout
          graphs copy into their own static buffers, and the compiled student regions cache one graph per shape
          (2 variants, no recompiles after warmup).
        """
        from torch.utils._pytree import keystr, tree_map_with_path

        B, Be = int(frames.shape[0]), int(ep_frames.shape[0])
        K = int(ep_carry_mask.shape[0]) // max(1, Be)
        c = self.carry
        c.set_carry(torch.cat([ep_carry_mask.new_zeros((B * K, *ep_carry_mask.shape[1:])), ep_carry_mask.detach()]),
                    torch.cat([ep_carry_valid.new_zeros((B * K,)), ep_carry_valid.detach()]))
        ign = None
        if qm_prompt_ignore is not None or ep_prompt_ignore is not None:
            ign = torch.cat([qm_prompt_ignore if qm_prompt_ignore is not None else torch.zeros_like(prompt_mask),
                             ep_prompt_ignore if ep_prompt_ignore is not None else torch.zeros_like(ep_prompt)])
        out = self.distill(torch.cat([frames, ep_frames]), torch.cat([prompt_mask, ep_prompt]), ign)
        n = B + Be

        def kd_rows(path: Any, x: Any) -> Any:
            if not isinstance(x, torch.Tensor):
                return x
            if x.dim() == 0 and str(getattr(path[-1], "key", "")) in _BATCH_FREE_SCALARS:
                return x                                 # parameter-derived scalar (no batch content)
            if x.dim() == 0 or int(x.shape[0]) != n:
                raise RuntimeError(f"fused E2E call: output {keystr(path)} of shape {tuple(x.shape)} is not "
                                   f"batch-leading ({n})")
            return x[:B]

        res = tree_map_with_path(kd_rows, out)
        res["ep_mask_logits"] = out["mask_logits"][B:, -1:]
        ol = out.get("occ_logits")
        res["ep_occ_logits"] = ol[B:, -1:] if isinstance(ol, torch.Tensor) else None
        return res


# 0-d outputs that are pure functions of parameters (no batch content): safe to share between the KD and endpoint
# rows of a fused call. `corr_aux[i]["logit_scale"]` = the IC2 corr head's learned temperature.
_BATCH_FREE_SCALARS = frozenset({"logit_scale"})


@dataclass
class G12E2EConfig:
    w_endpoint: float = 0.5
    endpoint_occ_weight: float = 0.5
    rollout_window: int = 8
    rollout_mem_policy: str = "recent"
    rollout_eval: bool = True
    dagger_p_start: float = 1.0
    dagger_p_end: float = 0.0
    dagger_decay_steps: int = 10000
    dagger_seed: int = 0
    carry_lr: float = 1e-3
    fuse_batch: bool = True          # KD clip + endpoint window in ONE student call (needs rollout_window == clip T)
    rollout_cuda_graph: bool = True  # CUDA-graph replay of the no-grad rollout calls (bit-identical, host-free)
    replica_sync_every: int = 100
    """Broadcast rank 0's parameters to every rank every N optimizer steps (0 = off). The 2x GB300 run showed
    grads bit-identical after DDP's all-reduce on all 338 params, yet 51 aux conv / matrix params diverged by
    ~1e-6 relative after 12 steps. So the upstream Walnut optimizer (hyb_norokls_normuon_v3, NorMuon / OKLS
    background-refresh path) is not bitwise replica-deterministic. A periodic broadcast bounds the drift: one
    coalesced collective, no host sync."""


def _void_zero_targets(targets: torch.Tensor, ignore_pixel_mask: torch.Tensor | None,
                       valid_frame_mask: torch.Tensor | None) -> torch.Tensor:
    """G10 rule (identical to `Phase7DistillHarness.forward_backward`): void label values are never read."""
    if ignore_pixel_mask is None and valid_frame_mask is None:
        return targets
    void = torch.zeros(targets.shape, dtype=torch.bool, device=targets.device)
    if ignore_pixel_mask is not None:
        ig = ignore_pixel_mask.to(device=targets.device).float()
        ign_t = (~torch.isfinite(ig)) | (ig > 0.5)                       # G17: NaN-marked pixels are void
        void = void | (ign_t.unsqueeze(2) if ign_t.dim() == targets.dim() - 1 else ign_t).expand_as(targets)
    if valid_frame_mask is not None:
        vf_t = valid_frame_mask.to(device=targets.device).float().reshape(targets.shape[0], targets.shape[1])
        bad_f = (~torch.isfinite(vf_t)) | (vf_t <= 0.5)                  # G17: NaN frames are void
        void = void | bad_f.reshape(targets.shape[0], targets.shape[1], *([1] * (targets.dim() - 2)))
    return torch.where(void, torch.zeros_like(targets), targets)


def per_endpoint_bce(
    ep_logits: torch.Tensor,                       # [Be, 1, K, H, W] (or [Be, 1, H, W]) endpoint-frame logits
    targets: torch.Tensor,                         # same layout; void_255 / NaN labels are void
    *,
    ignore_pixel_mask: torch.Tensor | None = None,  # [Be, 1, H, W]
    frame_void: torch.Tensor | None = None,        # [Be]
) -> torch.Tensor:
    """Detached per-endpoint masked BCE `[Be]` for regret bookkeeping.
    - All masking uses `where`; void values never reach the BCE.
    - unknown_void endpoints and endpoints with no valid pixel give NaN, which `endpoint_regret` maps to -inf, so
      they are never sampled as hard."""
    import torch.nn.functional as F

    lg = ep_logits.detach().float()
    tg = targets.detach().float().reshape(lg.shape)
    Be = int(lg.shape[0])
    valid = torch.isfinite(tg) & (tg <= 1.5) & torch.isfinite(lg)
    if ignore_pixel_mask is not None:
        ign = ignore_pixel_mask.to(device=lg.device).reshape(Be, *([1] * (lg.dim() - 3)), *lg.shape[-2:]) > 0.5
        valid = valid & ~ign.expand_as(valid)
    if frame_void is not None:
        fv = frame_void.to(device=lg.device).reshape(Be, *([1] * (lg.dim() - 1))) > 0.5
        valid = valid & ~fv.expand_as(valid)
    z = torch.zeros_like(lg)
    bce = F.binary_cross_entropy_with_logits(torch.where(valid, lg, z), torch.where(valid, tg, z), reduction="none")
    num = torch.where(valid, bce, z).flatten(1).sum(1)
    den = valid.flatten(1).float().sum(1)
    return torch.where(den > 0, num / den.clamp_min(1.0), torch.full_like(num, float("nan")))


class AsyncRegretReplay:
    """G11-C `RegretReplaySampler` (deterministic 50/50 hard / uniform), fed without stalling host syncs and
    DETERMINISTICALLY.
    - `submit(keys, regret, void, step=s)` packs the device regret + void flags, issues ONE `non_blocking` D2H copy
      into pinned memory and records an event.
    - `sample(n, step)` / `advance(step)` apply EXACTLY the submissions with `s <= step - lag`, in submission order.
      The replay table, and therefore every sample, is a pure function of the submit/sample step sequence, so it is
      identical across runs and ranks.
    - A due submission is normally long complete (`event.query()`). Only when it is not do we wait on its event,
      which is rare and bounded by `lag` steps of GPU work.
    - `flush()` applies everything (waits); use it offline / at checkpoints only."""

    def __init__(self, universe: Sequence[Any], *, capacity: int = 65536, seed: int = 0, hard_frac: float = 0.5,
                 lag: int = 1) -> None:
        self.sampler = g11.RegretReplaySampler(universe, capacity=capacity, seed=seed, hard_frac=hard_frac)
        self.lag = max(0, int(lag))
        self._pending: list[tuple[int, list[Any], torch.Tensor, Any]] = []

    def submit(self, keys: Sequence[Any], regret: torch.Tensor, void: torch.Tensor | None = None, *, step: int = 0) -> None:
        keys = list(keys)
        r = regret.detach().float().reshape(-1)
        v = (void.detach().float().reshape(-1).to(r.device) if void is not None else torch.zeros_like(r))
        packed = torch.stack([r, v])
        if packed.is_cuda:
            host = torch.empty(packed.shape, dtype=packed.dtype, pin_memory=True)
            host.copy_(packed, non_blocking=True)
            ev: Any = torch.cuda.Event()
            ev.record()
        else:
            host, ev = packed.clone(), None
        self._pending.append((int(step), keys, host, ev))

    def _apply(self, upto_step: int | None) -> int:
        done = 0
        while self._pending and (upto_step is None or self._pending[0][0] <= upto_step):
            _s, keys, host, ev = self._pending.pop(0)
            if ev is not None and not ev.query():
                ev.synchronize()                     # rare: a due submission still in flight (bounded by `lag`)
            self.sampler.update(keys, host[0].tolist(), void=[x > 0.5 for x in host[1].tolist()])
            done += 1
        return done

    def advance(self, step: int) -> int:
        return self._apply(int(step) - self.lag)

    def flush(self) -> int:
        return self._apply(None)

    def sample(self, n: int, step: int) -> tuple[list[Any], list[bool]]:
        self.advance(step)
        return self.sampler.sample(n, step)


class G12E2EHarness:
    """Zero-sync E2E step = causal rollout (no grad) + ONE DDP fwd (KD clip + endpoint window) + ONE bwd + zclip."""

    def __init__(self, base: p7.Phase7DistillHarness, rollout: ZeroSyncCausalRollout, mixer: DeviceDAggerMixer,
                 cfg: G12E2EConfig) -> None:
        self.base = base
        self.rollout = rollout
        self.mixer = mixer
        self.cfg = cfg
        self.ep_weight = torch.tensor(float(cfg.w_endpoint), device=base.device, dtype=torch.float32)
        self.opt_steps = 0
        # void prompt pixels are handed to the QM query seeding only when the student has a QM refiner (G10 rule)
        self._has_qm = isinstance(getattr(p7._raw_corr(self.unit.distill.student), "qm_refiner", None), nn.Module)

    @property
    def model(self) -> nn.Module:
        return self.base.student

    @property
    def unit(self) -> G12E2EUnit:
        m = self.base.student
        return m.module if isinstance(m, nn.parallel.DistributedDataParallel) else m

    def set_endpoint_weight(self, w: float) -> None:
        with torch.no_grad():
            self.ep_weight.fill_(float(w))       # device buffer: annealing never recompiles / syncs

    def run_rollout(self, ep_frames: torch.Tensor, ep_prompt: torch.Tensor, t_end: int, *, step: int,
                    ep_targets: torch.Tensor | None = None, ep_frame_void: torch.Tensor | None = None,
                    ep_ignore: torch.Tensor | None = None, dagger: bool = True) -> g11.RolloutState:
        try:
            return self.rollout.rollout(
                ep_frames, ep_prompt, int(t_end), gt_masks=ep_targets if dagger else None, frame_void=ep_frame_void,
                ignore_pixel_mask=ep_ignore, mixer=self.mixer if dagger else None, step=int(step),
            )
        finally:
            self.unit.distill._tap.value = None  # rollout calls fire the decoder feature tap: never keep that tensor

    def forward_backward(
        self,
        frames: torch.Tensor,
        prompt_mask: torch.Tensor,
        targets: torch.Tensor,
        ep_frames: torch.Tensor,                 # [Be, T_long, 3, H, W] endpoint stream
        ep_prompt: torch.Tensor,
        ep_targets: torch.Tensor,                # [Be, T_long, K, H, W]
        t_end: int,
        *,
        step: int = 0,
        ignore_pixel_mask: torch.Tensor | None = None,
        valid_frame_mask: torch.Tensor | None = None,
        sample_weights: torch.Tensor | None = None,
        ep_frame_void: torch.Tensor | None = None,   # [Be, T_long] 1 = unknown_void frame
        ep_ignore: torch.Tensor | None = None,       # [Be, T_long, H, W] void pixels
        state: g11.RolloutState | None = None,
    ) -> dict[str, torch.Tensor]:
        b = self.base
        b.optimizer.zero_grad(set_to_none=True)
        t_end = int(t_end)
        if state is None:
            state = self.run_rollout(ep_frames, ep_prompt, t_end, step=step, ep_targets=ep_targets,
                                     ep_frame_void=ep_frame_void, ep_ignore=ep_ignore)
        win = self.rollout._window(ep_frames, t_end)
        masked = ignore_pixel_mask is not None or valid_frame_mask is not None or sample_weights is not None
        if masked:   # G17: NaN-safe canonical void masks shared by GT, QM aux and KD (see p7.sanitize_void_masks)
            ignore_pixel_mask, valid_frame_mask, sample_weights, targets = p7.sanitize_void_masks(
                targets, ignore_pixel_mask, valid_frame_mask, sample_weights)
        crit_masks = {k: v for k, v in (("ignore_pixel_mask", ignore_pixel_mask), ("valid_frame_mask", valid_frame_mask),
                                        ("sample_weights", sample_weights)) if v is not None}
        ign0 = ep_ign0 = None
        if ignore_pixel_mask is not None and self._has_qm:
            ign0 = (ignore_pixel_mask[:, 0] if ignore_pixel_mask.dim() == 4 else ignore_pixel_mask[:, 0, 0]).reshape(prompt_mask.shape)
        if ep_ignore is not None and self._has_qm:
            ep_ign0 = ep_ignore[:, 0].reshape(ep_prompt.shape)
        with torch.amp.autocast("cuda", dtype=b.cfg.amp_dtype, enabled=b.device.type == "cuda"):
            t_out = b.teacher(frames, prompt_mask)
            s_out = b.student(frames, prompt_mask, ign0, win, ep_prompt, state.carry_mask, state.carry_valid, ep_ign0)
            loss_gt, _ = b.criterion(
                s_out["mask_logits"], targets,
                occ_logits=s_out.get("occ_logits"), aux_mask_logits=s_out.get("aux_mask_logits"),
                corr_aux_dict=s_out.get("corr_aux"), pass1_mask_logits_s4=s_out.get("pass1_mask_logits_s4"),
                unc_logits=s_out.get("unc_logits"),
                **({k: s_out[k] for k in ("qm_coarse_logits", "qm_coarse_logits_iter1") if isinstance(s_out.get(k), torch.Tensor)}
                   if b._crit_takes_qm else {}),
                return_metrics=False,
                **crit_masks,
            )
            s_s4, t_s4 = s_out.get("pass1_mask_logits_s4"), t_out.get("pass1_mask_logits_s4")
            if not (isinstance(s_s4, torch.Tensor) and isinstance(t_s4, torch.Tensor) and s_s4.shape == t_s4.shape):
                s_s4, t_s4 = s_out["occ_logits"], s_out["occ_logits"].detach()
            if not masked:
                kd_sum, kd_terms = b.kd_fn(s_out["mask_logits"], t_out["mask_logits"], s_out["occ_logits"], t_out["occ_logits"],
                                           s_s4, t_s4, s_out["phase7_feat"], t_out["feat"], b.kd_weights)
            else:   # G17: void pixels + lane weights + DDP-global denominators (compiled parts, sync outside)
                kd_sum, kd_terms = b.kd_masked(
                    s_out["mask_logits"], t_out["mask_logits"], s_out["occ_logits"], t_out["occ_logits"],
                    s_s4, t_s4, s_out["phase7_feat"], t_out["feat"],
                    valid_frame_mask.reshape(frames.shape[0], frames.shape[1]) if valid_frame_mask is not None else None,
                    ignore_pixel_mask, sample_weights)
            ep_loss, ep_parts = g11.endpoint_recovery_loss(
                s_out["ep_mask_logits"], ep_targets[:, t_end : t_end + 1],
                occ_logits=s_out["ep_occ_logits"],
                ignore_pixel_mask=ep_ignore[:, t_end : t_end + 1] if ep_ignore is not None else None,
                frame_void=ep_frame_void[:, t_end] if ep_frame_void is not None else None,
                occ_weight=float(self.cfg.endpoint_occ_weight),
            )
            loss = float(b.cfg.w_gt) * loss_gt.float() + kd_sum + self.ep_weight * ep_loss
        loss.backward()
        logs = {"loss": loss.detach(), "loss_gt": loss_gt.detach().float(), "kd_terms": kd_terms,
                "ep_loss": ep_loss.detach(), "ep_den": ep_parts["den_eff"].detach(), "dagger_used_gt": state.used_gt.detach(),
                "ep_loss_per_endpoint": per_endpoint_bce(
                    s_out["ep_mask_logits"], ep_targets[:, t_end : t_end + 1],
                    ignore_pixel_mask=ep_ignore[:, t_end : t_end + 1] if ep_ignore is not None else None,
                    frame_void=ep_frame_void[:, t_end] if ep_frame_void is not None else None)}
        if b.zclip is not None:
            b.zclip.clip(b._params())
            cs = getattr(b.zclip, "clip_scale", None)
            if isinstance(cs, torch.Tensor):
                logs["clip_scale"] = cs.detach().clone()
        return logs

    @torch.no_grad()
    def ema_endpoint_loss(self, ema: nn.Module, ep_frames: torch.Tensor, ep_prompt: torch.Tensor, ep_targets: torch.Tensor,
                          t_end: int, *, ep_ignore: torch.Tensor | None = None,
                          ep_frame_void: torch.Tensor | None = None) -> torch.Tensor:
        """Per-endpoint loss `[Be]` of the EMA multi-view reference on the SAME causal window.
        - The EMA is carry-free (G11-C `ema_multiview_logits` default).
        - `regret = endpoint_regret(logs["ep_loss_per_endpoint"], this)` feeds `AsyncRegretReplay.submit`.
        - Build the EMA with `g11.make_ema` from an UNCOMPILED twin of the student."""
        t_end = int(t_end)
        win = self.rollout._window(ep_frames, t_end)
        ml = g11.ema_multiview_logits(ema, win, ep_prompt, amp_dtype=self.base.cfg.amp_dtype)[:, -1:]
        return per_endpoint_bce(
            ml, ep_targets[:, t_end : t_end + 1],
            ignore_pixel_mask=ep_ignore[:, t_end : t_end + 1] if ep_ignore is not None else None,
            frame_void=ep_frame_void[:, t_end] if ep_frame_void is not None else None)

    def sync_replicas_(self) -> bool:
        """Broadcast rank 0's trainable params + floating buffers (not the per-rank carry state) to every rank,
        coalesced and in place. Returns False if world_size == 1. Optimizer state (NorMuon / OKLS / Adam moments)
        stays rank-local, so params re-diverge slowly between syncs. The root cause is a non-deterministic upstream
        optimizer kernel: grads were bit-identical on 2x GB300. That is flagged for upstream."""
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() <= 1:
            return False
        ps = [p.data for p in self.unit.parameters() if p.requires_grad]
        carry_state = set(g11.carry_state_buffer_names(self.unit))
        ps += [b for n_, b in self.unit.named_buffers() if n_ not in carry_state and b.numel() > 0
               and b.is_floating_point()]               # per-rank carry state is never broadcast
        by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
        for t in ps:
            by_dtype.setdefault(t.dtype, []).append(t)      # flat buffers need one dtype; rank-identical order
        with torch.no_grad():
            for _dt, ts in by_dtype.items():
                for i in range(0, len(ts), 64):              # bounded flat buffers (64 tensors per collective)
                    chunk = ts[i : i + 64]
                    flat = torch._utils._flatten_dense_tensors(chunk)
                    dist.broadcast(flat, 0)
                    for t, v in zip(chunk, torch._utils._unflatten_dense_tensors(flat, chunk)):
                        t.copy_(v)
        return True

    def clip_and_step(self) -> None:
        self.base.clip_and_step()
        self.opt_steps += 1
        every = int(self.cfg.replica_sync_every)
        if every > 0 and self.opt_steps % every == 0:
            self.sync_replicas_()
        if self.rollout.graphed is not None:
            # Weights changed. Production student stacks keep derived weight caches (NVFP4 / MXFP8 quantized copies,
            # channels_last views) that are re-materialized after an update, and a replay would read the old
            # buffers: stale weights, or freed memory. So re-capture lazily on the next rollout. That costs ~3
            # eager calls per step, vs ~70 ms of host enqueue on EVERY eager rollout call.
            self.rollout.graphed.clear_graphs()

    def step(self, *a: Any, **kw: Any) -> dict[str, torch.Tensor]:
        logs = self.forward_backward(*a, **kw)
        self.clip_and_step()
        return logs


def build_g12_e2e_harness(
    student: nn.Module,
    teacher: nn.Module,
    *,
    device: torch.device | str = "cuda",
    cfg: G12E2EConfig | None = None,
    distill_cfg: p7.Phase7DistillConfig | None = None,
    ddp: bool = True,
    compile_student: bool = True,
    compile_qm: bool = True,
    fast_teacher: bool = True,
    teacher_fp8: bool = False,
    compile_teacher: bool = True,
    teacher_cuda_graph: bool = True,
) -> G12E2EHarness:
    """G10 production distill wiring + G11-C carry/rollout. `ddp=True` uses the CURRENT process group if one is
    initialized (multi-node), otherwise a world_size=1 group.

    Order matters:
    1. The base harness and its Walnut optimizer are built first.
    2. Then the carry is mounted, so the [out_dim, 3] carry projection never enters the NorMuon/OKLS matrix
       groups. The carry params get their own clip-scaled CautiousAdamW instead.
    3. Then the E2E unit is wrapped in DDP with `broadcast_buffers=False` plus the carry ignore list.
    """
    from second_opt.optimizers.common import CautiousAdamW

    from gb300_speedup_lab.opt_ema.fused_zclip import attach_clip_scale_to_optimizer

    cfg = cfg if cfg is not None else G12E2EConfig()
    dev = torch.device(device)
    base = p7.build_phase7_distill_harness(
        student, teacher, device=dev, cfg=distill_cfg, ddp=False, compile_student=compile_student,
        compile_teacher=compile_teacher, compile_qm=compile_qm, fast_teacher=fast_teacher, teacher_fp8=teacher_fp8,
        teacher_cuda_graph=teacher_cuda_graph,
    )
    distill = base.student
    assert isinstance(distill, p7.Phase7DistillStudent)
    g11.patch_walnut_h4k4_mfbank_mask_carry(student)
    carry = g11.get_mfbank_mask_carry(student)
    assert carry is not None
    opt_carry = CautiousAdamW(list(carry.parameters()), lr=float(cfg.carry_lr), weight_decay=0.0, use_cudagraph=False)
    if not attach_clip_scale_to_optimizer(opt_carry, base.zclip):
        raise RuntimeError("carry CautiousAdamW did not bind the fused zclip clip_scale")
    base.optimizer.opts.append(opt_carry)
    unit = G12E2EUnit(distill, fuse_batch=bool(cfg.fuse_batch))
    g11.prepare_for_ddp_(unit)
    model: nn.Module = unit
    if ddp:
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            if "MASTER_PORT" not in os.environ:          # never collide with another job's fixed default port
                import socket

                with socket.socket() as sk:
                    sk.bind(("127.0.0.1", 0))
                    os.environ["MASTER_PORT"] = str(sk.getsockname()[1])
            p7.init_single_rank_process_group("nccl" if dev.type == "cuda" else "gloo")
        model = p7.wrap_student_ddp(unit, dev)       # static_graph=True, broadcast_buffers=False
    base.student = model
    ro = ZeroSyncCausalRollout(student, g11.RolloutConfig(window=int(cfg.rollout_window), mem_policy=cfg.rollout_mem_policy,
                                                           amp_dtype=base.cfg.amp_dtype, rollout_eval=bool(cfg.rollout_eval)),
                               cuda_graph=bool(cfg.rollout_cuda_graph) and dev.type == "cuda")
    mixer = DeviceDAggerMixer(p_start=cfg.dagger_p_start, p_end=cfg.dagger_p_end, decay_steps=cfg.dagger_decay_steps,
                              seed=cfg.dagger_seed)
    return G12E2EHarness(base, ro, mixer, cfg)


def g12_param_checksum(model: nn.Module) -> torch.Tensor:
    """FP64 `[sum, sum |x|]` over all trainable params (device tensor) for cross-rank equality checks."""
    acc = torch.zeros(2, dtype=torch.float64, device=next(model.parameters()).device)
    for p in model.parameters():
        if p.requires_grad:
            d = p.detach().double()
            acc[0] += d.sum()
            acc[1] += d.abs().sum()
    return acc


# =============================================================================
# 3. Streamer polish: hoist autocast's per-tick FP32 -> BF16 weight casts out of the CUDA graph
# =============================================================================
#
# Profile of the graphed `two_timescale+qm+cached_kf` 384^2 tick (1,926 kernels): the #1 kernel is
# `converting_copy_kernel<float, BFloat16>` at 276 launches / ~0.5 ms. Autocast re-casts every FP32 Linear / Conv
# weight to BF16 on every replay; its weight-cast cache only lives for one autocast region, which is one tick.
# `prepare_g12_fast_stream_model` returns an inference copy with those weights stored in BF16. Autocast's cast of
# an FP32 weight to BF16 is exactly `.to(torch.bfloat16)`, so storing the cast once gives bit-identical outputs.
#
# Safety: a param is precast only if ALL of the following hold during a probe tick (eager, same autocast dtype):
#   (a) it belongs to a module whose forward is the stock `nn.Linear` / `nn.ConvNd` forward (no custom kernels);
#   (b) it reached an `aten._to_copy(float32 -> bfloat16)`, i.e. autocast cast it;
#   (c) it was never consumed directly in FP32 by any other aten op.
# The tests then require a 0.0 max-abs diff between the precast graphed stream and the eager BF16 twin built on
# the ORIGINAL FP32 model.

_STOCK_FWD = {nn.Linear: nn.Linear.forward, nn.Conv1d: nn.Conv1d.forward, nn.Conv2d: nn.Conv2d.forward,
              nn.Conv3d: nn.Conv3d.forward}
# pure aliasing ops: they never consume a param's VALUES (their outputs are tracked through the shared storage)
_VIEW_OPS = {getattr(torch.ops.aten, n) for n in ("view", "select", "slice", "t", "transpose", "permute", "unsqueeze",
                                                   "squeeze", "expand", "as_strided", "detach", "alias", "narrow",
                                                   "split", "chunk")}   # (reshape / flatten may copy: never neutral)


def _stock_module(m: nn.Module) -> bool:
    for cls, fwd in _STOCK_FWD.items():
        if isinstance(m, cls) and type(m).forward is fwd and "forward" not in m.__dict__:
            return not (m._forward_pre_hooks or m._forward_hooks)
    return False


def probe_autocast_weight_casts(model: nn.Module, run_tick: Any, *, dtype: torch.dtype = torch.bfloat16) -> dict[str, Any]:
    """Run `run_tick()` (one or more eager streamer ticks under autocast) inside a dispatch-mode probe.

    Returns `{"cast": set(names), "direct_fp32": set(names), "eligible": [names]}` where eligible = stock-module
    params that were autocast-cast and never used directly in FP32."""
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    by_ptr: dict[int, list[str]] = {}
    for n, p in model.named_parameters():
        if p.dtype == torch.float32 and p.is_cuda:
            by_ptr.setdefault(p.untyped_storage().data_ptr(), []).append(n)
    cast: set[str] = set()
    direct: set[str] = set()
    to_ops = {torch.ops.aten._to_copy.default, torch.ops.aten.to.dtype, torch.ops.aten.to.dtype_layout}

    def _target_dtype(func: Any, args: tuple, kwargs: dict) -> Any:
        if func is torch.ops.aten.to.dtype:              # to(self, dtype, non_blocking, copy, memory_format)
            return args[1] if len(args) > 1 else kwargs.get("dtype")
        return kwargs.get("dtype")                       # _to_copy / to.dtype_layout: dtype is keyword-only

    class _Probe(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: tuple = (), kwargs: dict | None = None) -> Any:
            kwargs = kwargs or {}
            leaves = [t for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)]
            is_cast = (func in to_ops and isinstance(args[0], torch.Tensor) and args[0].dtype == torch.float32
                       and _target_dtype(func, args, kwargs) == dtype)
            for t in leaves:
                if t.dtype != torch.float32 or not t.is_cuda or t.numel() == 0:
                    continue
                names = by_ptr.get(t.untyped_storage().data_ptr())
                if names and not (func.overloadpacket in _VIEW_OPS and not is_cast):
                    (cast if (is_cast and t is args[0]) else direct).update(names)
            return func(*args, **kwargs)

    with _Probe():
        run_tick()
    owner: dict[str, nn.Module] = {}
    for mn, m in model.named_modules():
        for pn, _p in m.named_parameters(recurse=False):
            owner[f"{mn}.{pn}" if mn else pn] = m
    eligible = sorted(n for n in cast - direct if n in owner and _stock_module(owner[n]))
    return {"cast": cast, "direct_fp32": direct, "eligible": eligible,
            "cast_only_nonstock": sorted(n for n in cast - direct if n not in set(eligible))}


def precast_params_(model: nn.Module, names: Sequence[str], dtype: torch.dtype = torch.bfloat16) -> int:
    """In-place: store the named params in `dtype` (`requires_grad=False`; inference copies only)."""
    named = dict(model.named_parameters())
    n = 0
    for name in names:
        p = named[name]
        p.requires_grad_(False)
        p.data = p.data.to(dtype)
        n += 1
    return n


def prepare_g12_fast_stream_model(model: nn.Module, stream_cfg: Any, prompt_frame: torch.Tensor,
                                  prompt_mask: torch.Tensor, probe_frames: torch.Tensor, *,
                                  dtype: torch.dtype = torch.bfloat16) -> tuple[nn.Module, dict[str, Any]]:
    """Deep-copied eval inference model with autocast-cast stock weights pre-stored in `dtype`.

    Scope: the returned copy is ONLY for the probed configuration. That is `Phase7OnlineStreamer` with
    `stream_cfg`, under `torch.autocast("cuda", dtype)`, at the probed resolution, steady-tick and reset paths,
    inference only. Without autocast a BF16 weight would meet an FP32 input and raise. Other resolutions,
    re-prompt paths and training are not covered: re-run this function for them. The copy is tagged
    `fast._g12_precast_autocast_dtype = dtype`.

    The probe runs a throwaway EAGER streamer (same config minus the CUDA graph) for `1 + len(probe_frames)`
    ticks under `autocast(dtype)`, so every code path of a steady tick (bank full, rings full) is seen. The caller's
    model is untouched."""
    import copy

    fast = copy.deepcopy(model).eval()
    cfg_probe = dataclasses.replace(stream_cfg, cuda_graph=False, compile_qm=False)

    def run() -> None:
        st = p7.Phase7OnlineStreamer(fast, cfg_probe)
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
            st.reset(prompt_frame, prompt_mask)
            for t in range(int(probe_frames.shape[1])):
                st.step(probe_frames[:, t])
        st.clear()

    rep = probe_autocast_weight_casts(fast, run, dtype=dtype)
    if bool(getattr(stream_cfg, "compile_qm", False)):
        # an inductor-compiled QM region consumes its weights inside generated kernels (its fused FP32 -> BF16 cast
        # is not an aten cast): keep the QM refiner weights FP32 so the compiled region stays bit-identical
        rep["eligible"] = [n_ for n_ in rep["eligible"] if not n_.startswith("qm_refiner.")]
    n = precast_params_(fast, rep["eligible"], dtype)
    fast._g12_precast_autocast_dtype = dtype
    info = {"precast_params": n, "autocast_cast_params": len(rep["cast"]), "direct_fp32_params": len(rep["direct_fp32"]),
            "cast_only_nonstock": rep["cast_only_nonstock"],
            "precast_numel": int(sum(p.numel() for nm, p in fast.named_parameters() if nm in set(rep["eligible"])))}
    return fast, info


__all__ = [
    "AsyncRegretReplay",
    "DeviceDAggerMixer",
    "GraphedRolloutForward",
    "G12E2EConfig",
    "G12E2EHarness",
    "G12E2EUnit",
    "ZeroSyncCausalRollout",
    "build_g12_e2e_harness",
    "g12_param_checksum",
    "per_endpoint_bce",
    "precast_params_",
    "prepare_g12_fast_stream_model",
    "probe_autocast_weight_casts",
]
