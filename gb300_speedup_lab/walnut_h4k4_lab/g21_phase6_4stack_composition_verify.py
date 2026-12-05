#!/usr/bin/env python3
"""Task G21-B: Phase-6 4-stack composition stress test (G18-A + G18-C + G19-B + G20-A, ALL active together).

One continuous live run per rank (gemini1 + gemini2 over RoCEv2, `cache/tmp_g12_infra/run_2node.sh`; a world-size-1
pilot runs the same code on one node) of the real 400M H4-K4 (`HHAAHHAA`, `walnut_fast_stack_v1` rung g14,
`DDP(static_graph=True)`, regional fullgraph compile, `VOSLossQ4Gen20D`) with a ZeRO-1 SHARDED
`hyb_norokls_normuon_v3` (`build_sharding_plan(rank, world)` + `shard_optimizer=True`, i.e. train_vos's production
8-GPU path) and all four Phase-6 stacks installed simultaneously:

  G18-A  `G18DecoupledZClip` (3-bucket muon / adamw / scalar) bound through G14-A's `decoupled_buckets=True` C++ hook.
  G18-C  `install_g18_inference_mode_cache_guards()` (no manual sanitizer anywhere in this file).
  G19-B  `install_g19_phase6_hygiene(fd_pool=ShardFDLRUPool(16), gmoe_freeze=GMoEBiasFreezeSchedule("auto", ...))`:
         criterion NaN-safe anchors, `gmoe_bias_freeze=auto` re-alignment of the GMoE route-bias freeze, the pooled
         shard FDs (every batch reads its data salt through `VOSShardHandle` + the 16-FD LRU pool) and the
         budget-scaled repeat cap (`DistributedVOSLoader(total_budget_clips=...)` picks the shard row each step).
  G20-A  `install_g20_pre_mem_vis_head` BEFORE the optimizer is built (head params in the aux AdamW groups) and the
         `pre_vis_occ_loss(..., compiled=True)` term at `--vis-pre-occ-weight 0.15`.

Lifecycle (every boundary: cross-rank bitwise check of params, replicated optimizer state, G18 ZClip state, EMA /
SWA shadows and replicated buffers; ZeRO-1 sharded optimizer / EMA state is checked for exact owner placement):
  A   512^2 T=8 (8x8x512) mixed batches: normal / tiny / empty / rank-1 all-void / criterion-drop (pass-1 absent).
  E   mid-run `torch.inference_mode()` eval forward on every rank -> `is_inference()` leak scan over the model (incl.
      the G20 head), criterion, optimizer, ZClip and every `second_opt.*` / `gb300_speedup_lab.*` module-level cache
      (+ G18-C's own audited cache scan) -> back to training (0 backward crashes).
  B   ProgRes stage switch `512^2 T=8 -> 512^2 T=16` (train_vos stage handler + `zclip.reset_stats()`), 4x16x512.
  F   `fork_save` (rank-0 model + per-rank ZeRO-1 optimizer / EMA / G18 `fork_state()` / RNG / S15 / NVFP4, plus the
      harness extensions for findings 1 and 3: the criterion Lovasz seed and every optimizer-internal tensor) ->
      uninterrupted reference continuation on the original trainer -> full teardown (zero-residue uninstall of all
      four stacks + the fast stack) -> fresh rebuild on every rank -> `load_fork_state()` + in-place restore of the
      optimizer internals -> bitwise round trip of every forked tensor, a DEEP round trip of every tensor the trainer
      holds (nothing excluded), bitwise-identical probe-batch forward -> a 2-iteration state-neutral DDP warm-up
      (finding 2) -> continuation on the same data -> cross-rank check -> teardown.
      Controls (each a fresh rebuild): a second exact resume (noise floor), a deliberately broken resume (fresh
      optimizer moments: must exceed the tolerance), and informational arms that each drop one fix (no optimizer
      internals / no DDP warm-up / upstream payload without the Lovasz seed).
      Gated: deep restore bit-identical, the first resumed step's grads + both ZClip norms / scales AND the whole deep
      state bitwise equal to the reference, and the loss within the fixed 1e-3 (G15) while the broken resume is not.
      Reported, not gated: `exact_parity_all_steps` (False, finding 4) and the first diverging step.

Findings for Walnut (upstream, outside the four stacks):
  1. The train_vos fork payload has no criterion state: `VOSLossQ4._py_lov_seed` / `_buf_lov_seed` advance once per
     training call and seed the Lovasz gradient's random tie-break, so a resume restarts that stream. (Carried.)
  2. `DDP(static_graph=True)` runs its first TWO iterations with one delayed-all-reduce bucket and only then rebuilds
     (42 buckets here); the hook-path ZClip norms are summed per DDP bucket into FP32 slots, so the first resumed
     steps of a fresh DDP sum the squared norms in a different grouping (last-bit different muon clip scale).
     (2-iteration state-neutral warm-up on resume.)
  3. The optimizer `state_dict()`s miss persistent plan internals (OKLS dim-bucket `V_buf` / `N_buf` / `omega*` /
     `eta_*` / `Z*` / `rng_seed_*`, NorMuon / Muon super-bucket buffers, `_refresh_reject_counts`, ...): the
     restored-name list is in the JSON (`opt_internals.restored`). (Restored in place by the harness.)
  4. Not closable harness-side: with 1-3 in place every tensor and every numeric Python counter is bitwise equal to
     the uninterrupted run after the first resumed step (world size 1), and the losses stay bitwise equal until the
     rebuilt optimizers start replaying their freshly captured CUDA graphs (capture at the 2nd resumed step; first
     diverging loss 2 steps later). Captured graphs depend on the capture step; two independent resumes stay
     bit-identical.
  5. ZeRO-1 only: after the first resumed step the GMoE expert BF16 sync path differs (the `gmoe_expert_sharding`
     send / recv staging and the NON-owned expert copies; owner masters, grads and everything else bitwise equal),
     so at world size 2 the losses diverge one step after the fork. The gated deep check names exactly this path
     (`expert_sync_path`) and requires every other tensor to be bitwise equal.

Also: the stacked 3-patch worktree gate (`g18_upstream_inference_mode_cache_fixes.patch` ->
`g19_phase6_hygiene_and_manifest.patch` -> `g20_pre_mem_vis_head.patch` on a temporary `/home` worktree of HEAD,
clean imports + core invariants + all three drop-ins detect the native patch), and the combined sm_103a PTX audit
(fresh Triton caches: composed 4-stack run vs the stock fast-stack run; every new kernel through ptxas -O3 and the
RA2 `-lineinfo` build).

Read-only imports only (`second_opt.*`, sibling lab modules). Zero edits to `b300_400m_scratch/` / `hyena_attn_128m/`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import types
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "16")   # AGENTS.md: cap CPU worker pools (<= 16-24)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

LAB = Path(__file__).resolve().parent
REPO = LAB.parents[1]
CACHE = Path(os.environ.get("G21B_CACHE_DIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_g21b"))
OUT_JSON = "/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g21b_phase6_4stack_composition_gb300_bench.json"
PATCH_ORDER = ("g18_upstream_inference_mode_cache_fixes.patch", "g19_phase6_hygiene_and_manifest.patch",
               "g20_pre_mem_vis_head.patch")
STACK_FILES = ("g18_decoupled_zclip_sm103.py", "g18_inference_mode_cache_fixes.py",
               "g19_phase6_hygiene_and_manifest.py", "g20_pre_mem_vis_head.py", "g14_det_ddp_cpp_and_okls_sm103.py",
               "g13_walnut_fast_stack_v1.py", "g15_fast_stack_lifecycle_stress.py") + PATCH_ORDER
OWN_FILES = ("g21_phase6_4stack_composition_verify.py", "test_g21_phase6_4stack_composition_verify.py")

VIS_PRE_OCC_WEIGHT = 0.15
FP8_BF16_COOLDOWN_FRAC = 0.06            # g24b config: "auto" freeze = 1 - 0.06 = 0.94 (legacy 0.90 precedes it)
GMOE_FREEZE_SPEC = "auto"
FD_POOL_CAP = 16
N_SHARDS = 48                            # 96 pooled paths through a 16-FD pool -> real LRU evictions
SHARD_CLIPS, SHARD_T, SHARD_H, SHARD_W = 4, 2, 16, 16
LOADER_DOMAINS = ("sav", "mosev2", "lvos_v2", "tiny")
LOADER_SIZES = (6000, 900, 300, 3)
LOADER_WEIGHTS = {"tiny": 0.5, "sav": 0.3, "mosev2": 0.2}   # tiny-heavy: the 3-row x 5-repeat cap binds
LOADER_BUDGET = 20_000.0
LOADER_REPEAT_LIMIT = 5.0
BATCH_KINDS = ("normal", "tiny", "empty", "void", "drop")
# Resumed vs uninterrupted per-step loss: relative tolerance (G15 precedent: observed ~3e-5 with AND without the
# stack; a broken restore, e.g. fresh optimizer moments or an unloaded EMA / ZClip state, moves the loss by >= 1e-3).
RESUME_LOSS_REL_TOL = 1e-3
# The ONLY tensor allowed to differ right after `load_fork` (deep round trip): G18-A's own hypot output buffer, which
# `clip()` overwrites before anything reads it (its two FusedGPUZClip norms ARE in `fork_state()` and match).
DEEP_RESTORE_ALLOWED = frozenset({"zclip._total_norm_buf"})
RANK_LOCAL_MARKERS = ("amax",)           # delayed-amax rings are fed by each rank's own data (G15)
# Write-before-read scratch allocated with `torch.empty` in a freshly built optimizer (G15: muon.py NS workspaces `A_buf`
# / `B_buf`, OKLS staging `stag_*`; plus muon.py super-bucket `U_flat` (Nesterov scratch, written iff NESTEROV before
# read) and `V_mean_flat` (fully written by `_sb_normuon_vmean_kernel` before `_sb_normuon_vema_kernel` reads it)).
# Before the FIRST step of a fresh optimizer they hold whatever the caching allocator handed out (rank-dependent):
# reported, not gated, at pre-step boundaries only; after any step they are gated like every other tensor.
PRE_STEP_SCRATCH_MARKERS = (".A_buf", ".B_buf", "stag_", ".U_flat", ".V_mean_flat")


# =============================================================================
# Plan (pure; CPU-tested)
# =============================================================================


@dataclass(frozen=True)
class StepSpec:
    phase: str          # "A" | "A_post_eval" | "B" | "cont"
    step: int           # global 1-based optimizer step
    shape: tuple[int, int, int]
    kind_by_rank: tuple[str, ...]


@dataclass(frozen=True)
class Plan:
    n_a: int = 12
    n_post_eval: int = 2
    n_b: int = 8
    n_cont: int = 6
    shape_a: tuple[int, int, int] = (8, 8, 512)
    shape_b: tuple[int, int, int] = (4, 16, 512)
    world: int = 2

    @property
    def total(self) -> int:
        """Notional run length that drives `progress` (EMA / SWA / GMoE freeze): the whole plan incl. continuation."""
        return self.n_a + self.n_post_eval + self.n_b + self.n_cont

    @property
    def fork_step(self) -> int:
        return self.n_a + self.n_post_eval + self.n_b

    def progress(self, step: int) -> float:
        return float(step - 1) / float(self.total)

    def steps(self) -> list[StepSpec]:
        out: list[StepSpec] = []
        s = 1
        for phase, n, shape in (("A", self.n_a, self.shape_a), ("A_post_eval", self.n_post_eval, self.shape_a),
                                ("B", self.n_b, self.shape_b), ("cont", self.n_cont, self.shape_b)):
            for _ in range(n):
                out.append(StepSpec(phase, s, shape, tuple(batch_kind(s, r, self.world) for r in range(self.world))))
                s += 1
        return out


def batch_kind(step: int, rank: int, world: int) -> str:
    """Cycle normal / tiny / empty / void / drop over steps; `void` (all-void batch) only on rank 1 (rank 0 trains a
    normal batch on that step) so the G20 loss / criterion see an asymmetric all-void rank under DDP. world=1: the
    single rank takes the void step itself."""
    k = BATCH_KINDS[(step - 1) % len(BATCH_KINDS)]
    if k == "void" and world > 1 and rank != 1:
        return "normal"
    return k


def batch_seed(rank: int, step: int, salt: int = 0) -> int:
    return (1_000_003 * (int(rank) + 1) + 7919 * int(step) + 104_729 * (int(salt) & 0xFFFF)) & 0x7FFF_FFFF_FFFF


def make_batch(kind: str, B: int, T: int, S: int, rank: int, step: int, dev: torch.device, salt: int = 0
               ) -> dict[str, Any]:
    """Procedural batch of one kind (per-rank, per-step seed; identical stream for the reference and resumed runs)."""
    g = torch.Generator(device=dev).manual_seed(batch_seed(rank, step, salt))
    frames = torch.randn(B, T, 3, S, S, device=dev, dtype=torch.bfloat16, generator=g)
    prompt = (torch.rand(B, 1, S, S, device=dev, generator=g) > 0.7).float()
    if kind == "normal" or kind == "drop":
        targets = (torch.rand(B, T, 1, S, S, device=dev, generator=g) > 0.7).float()
    elif kind == "tiny":                                     # one 2x2 object on every frame
        targets = torch.zeros(B, T, 1, S, S, device=dev)
        y0, x0 = S // 3, S // 2
        targets[..., y0:y0 + 2, x0:x0 + 2] = 1.0
        prompt = torch.zeros_like(prompt)
        prompt[..., y0:y0 + 2, x0:x0 + 2] = 1.0
    elif kind in ("empty", "void"):
        targets = torch.zeros(B, T, 1, S, S, device=dev)
    else:
        raise ValueError(f"unknown batch kind {kind!r}")
    vfm = (torch.zeros if kind == "void" else torch.ones)(B, T, device=dev)
    return {"frames": frames, "prompt": prompt, "targets": targets, "valid_frame_mask": vfm,
            "drop_pass1": kind == "drop", "kind": kind}


def legacy_freeze(progress: float, low_precision_active: bool = True) -> bool:
    """The unpatched train_vos inline rule the G19 schedule re-aligns: `progress >= 0.90 or (fp8 and not active)`."""
    return bool(progress >= 0.90 or not low_precision_active)


def expected_auto_freeze(progress: float, caller_freeze: bool, *, cooldown: float = FP8_BF16_COOLDOWN_FRAC,
                         fp8: bool = True) -> bool:
    """Independent restatement of the patched train_vos rule under `--gmoe-bias-freeze-frac auto` (G19-B):
    freeze at `1 - cooldown` (or the cooldown itself); the legacy caller's freeze below 0.90 is the cooldown term."""
    f = (1.0 - cooldown) if (cooldown > 0.0 and fp8) else 0.90
    return bool(progress >= f or (fp8 and cooldown > 0.0 and progress >= 1.0 - cooldown)
                or (caller_freeze and progress < 0.90))


def loss_dev(ref: Sequence[float], cur: Sequence[float]) -> float:
    """Max per-step |loss - ref| / max(|ref|, 1): relative for O(1) losses, absolute for the near-zero all-void ones
    (a 1e-5 move on a 0.001 void loss is not a 1% error)."""
    if not ref or len(ref) != len(cur):
        return float("inf")
    return max(abs(x - y) / max(abs(x), 1.0) for x, y in zip(ref, cur))


def bitwise_leading(a: Sequence[float], b: Sequence[float]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def resume_metrics(ref: Sequence[float], resume: Sequence[float], replay: Sequence[float],
                   broken: Sequence[float]) -> dict[str, Any]:
    """Resumed-vs-uninterrupted trajectory: exact parity is REPORTED (`exact_parity_all_steps`, first diverging
    step), the fixed-tolerance tracking check (G15 precedent 1e-3) is supplementary, and the deliberately broken
    restore must exceed it. `replay_noise_floor` (a second independent resume) is reported: 0 means every non-zero
    deviation from the reference is systematic, not noise."""
    d_res, d_rep, d_brk = loss_dev(ref, resume), loss_dev(resume, replay), loss_dev(ref, broken)
    lead = bitwise_leading(ref, resume)
    return {"resume_loss_max_rel_delta": d_res, "replay_noise_floor": d_rep, "broken_restore_delta": d_brk,
            "resume_tol": RESUME_LOSS_REL_TOL, "first_step_bitwise": bool(ref and resume and ref[0] == resume[0]),
            "exact_parity_all_steps": bool(ref) and lead == len(ref) == len(resume),
            "first_diverging_step_index": None if lead == len(ref) else lead,
            "resume_ok": bool(d_res <= RESUME_LOSS_REL_TOL), "discriminates": bool(d_brk > RESUME_LOSS_REL_TOL)}


def freeze_log_mismatches(log: Sequence[Sequence[Any]]) -> list[int]:
    """Steps where the live G19 schedule disagreed with the rule, the wrapper was not invoked exactly once, or the
    route biases moved although the step was frozen (`[step, progress, caller, decided, calls, moved]`)."""
    bad = []
    for r in log:
        step, p, caller, decided, calls = r[0], r[1], r[2], r[3], r[4]
        moved = r[5] if len(r) > 5 else False
        if decided != expected_auto_freeze(p, caller) or calls != 1 or (decided and moved):
            bad.append(int(step))
    return bad


# =============================================================================
# G19-B data source: pooled shard FDs + budget-scaled loader (pure CPU; CPU-tested)
# =============================================================================


class _FakeDS:
    """Index-space stand-in for `VOSMemmapDataset` (the loader only needs ids / names / counts)."""

    def __init__(self) -> None:
        import numpy as np

        rng = np.random.default_rng(5)
        self.dataset_names = list(LOADER_DOMAINS)
        self.dataset_ids = np.concatenate([np.full(s, i, dtype=np.int64) for i, s in enumerate(LOADER_SIZES)])
        rng.shuffle(self.dataset_ids)

    def __len__(self) -> int:
        return len(self.dataset_ids)

    def dataset_counts(self) -> dict[str, int]:
        return {n: int((self.dataset_ids == i).sum()) for i, n in enumerate(self.dataset_names)}


def write_synthetic_shards(root: Path, n: int = N_SHARDS) -> list[Path]:
    """Tiny `VOSShardHandle`-layout shards (rgb.bin / masks.bin) with deterministic content, on /home."""
    out = []
    rgb_row = SHARD_T * SHARD_H * SHARD_W * 3
    m_row = SHARD_T * SHARD_H * (SHARD_W // 8)
    for i in range(n):
        d = root / f"s{i:04d}"
        d.mkdir(parents=True, exist_ok=True)
        rgb = bytes(((i * 131 + j * 7) & 0xFF) for j in range(SHARD_CLIPS * rgb_row))
        msk = bytes(((i * 17 + j * 3) & 0xFF) for j in range(SHARD_CLIPS * m_row))
        for name, data in (("rgb.bin", rgb), ("masks.bin", msk)):
            p = d / name
            if not p.exists() or p.read_bytes() != data:
                p.write_bytes(data)
        out.append(d)
    return out


class Phase6DataSource:
    """Every training batch's data salt flows through G19-B: the budget-capped `DistributedVOSLoader` (repeat cap via
    the drop-in's `total_budget_clips` kwarg) picks the row, `VOSShardHandle.advise_willneed(use_fadvise=True)` borrows
    pinned FDs from the installed 16-FD LRU pool, and the row bytes are read with `pool.read_exact` (pread on a pinned
    descriptor). Deterministic: a resumed run fast-forwards the loader to the fork step (`skip_to`)."""

    def __init__(self, root: Path, rank: int, world: int, pool: Any) -> None:
        from second_opt.vos import data

        self.root, self.rank, self.world, self.pool = root, int(rank), int(world), pool
        self.dirs = write_synthetic_shards(root)
        self.handles = [data.VOSShardHandle(d, SHARD_CLIPS, SHARD_T, SHARD_H, SHARD_W) for d in self.dirs]
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.loader = data.DistributedVOSLoader(_FakeDS(), 1, rank=self.rank, world_size=self.world, seed=11,
                                                    dataset_sampling_weights=dict(LOADER_WEIGHTS), num_threads=1,
                                                    total_budget_clips=LOADER_BUDGET,
                                                    domain_repeat_limit=LOADER_REPEAT_LIMIT)
        self.loader_warnings = sorted({type(x.message).__name__ for x in w})
        self.report = getattr(self.loader, "_domain_budget_report", None)
        self.calls = 0
        self.max_open_fds = 0
        self.reads = 0

    def budget_check(self) -> dict[str, Any]:
        """Per-domain expected draws `p_d * budget <= limit * rows_d` (the repeat cap) on the live loader."""
        import numpy as np

        p = self.loader._probs
        ds = self.loader.dataset
        shares = {n: float(np.asarray(p)[ds.dataset_ids == i].sum()) for i, n in enumerate(ds.dataset_names)} \
            if p is not None else {}
        sizes = dict(zip(LOADER_DOMAINS, LOADER_SIZES))
        ok = bool(shares) and all(v * LOADER_BUDGET <= LOADER_REPEAT_LIMIT * sizes[k] * (1 + 1e-12)
                                  for k, v in shares.items())
        return {"applied": bool((self.report or {}).get("applied")), "shares": shares, "cap_holds": ok,
                "tiny_expected_draws": shares.get("tiny", 0.0) * LOADER_BUDGET,
                "tiny_cap": LOADER_REPEAT_LIMIT * sizes["tiny"], "warnings": self.loader_warnings}

    def next_salt(self) -> int:
        idx = int(self.loader.next_indices()[0])
        self.calls += 1
        h = self.handles[idx % len(self.handles)]
        clip = idx % SHARD_CLIPS
        h.advise_willneed(clip, use_fadvise=True)
        h.advise_masks_willneed((clip + 1) % SHARD_CLIPS, use_fadvise=True)
        rgb_row = SHARD_T * SHARD_H * SHARD_W * 3
        raw = self.pool.read_exact(os.fspath(h.shard_dir / "rgb.bin"), rgb_row, clip * rgb_row)
        self.reads += 1
        self.max_open_fds = max(self.max_open_fds, int(self.pool.open_fds()))
        return zlib.crc32(raw) ^ (idx & 0xFFFF_FFFF)

    def skip_to(self, n_calls: int) -> None:
        """Fast-forward the sampler (and the pooled reads) to `n_calls` salts, as a resumed trainer would."""
        while self.calls < n_calls:
            self.next_salt()

    def stats(self) -> dict[str, Any]:
        st = dict(self.pool.stats()) if hasattr(self.pool, "stats") else {}
        return {"calls": self.calls, "reads": self.reads, "max_open_fds": self.max_open_fds, "pool_cap": FD_POOL_CAP,
                "pool": st, "per_handle_fds": sum(int(getattr(h, "_rgb_fd", None) is not None)
                                                 + int(getattr(h, "_masks_fd", None) is not None)
                                                 for h in self.handles)}

    def close(self) -> None:
        for h in self.handles:
            try:
                h.close_fadvise_fds()
            except Exception:  # noqa: BLE001 - best effort
                pass
        try:
            self.loader.close()
        except Exception:  # noqa: BLE001
            pass


# =============================================================================
# State collection / classification (pure helpers CPU-tested)
# =============================================================================


def _has_param_groups(x: Any) -> bool:
    return isinstance(getattr(x, "param_groups", None), list)


def collect_named_state(model: nn.Module, opt: Any, zc: Any) -> dict[str, tuple[torch.Tensor, str | None, int | None]]:
    """name -> (tensor, param name if the tensor is keyed by a parameter (optimizer `state[p]`) else None, id of the
    nearest enclosing optimizer leaf (object with `param_groups`)). Same walk and names as the audited
    `test_g13_walnut_fast_stack_v1.collect_train_state` (pointer / address tables excluded)."""
    pid = {id(p): n for n, p in model.named_parameters()}
    out: dict[str, tuple[torch.Tensor, str | None, int | None]] = {
        f"param/{n}": (p.data, n, None) for n, p in model.named_parameters()}
    seen: set[int] = set(id(p) for p in model.parameters())

    def walk(x: Any, path: str, depth: int, pname: str | None, leaf: int | None) -> None:
        if depth > 14 or id(x) in seen:
            return
        if isinstance(x, torch.Tensor):
            seen.add(id(x))
            low = path.lower()
            if x.is_floating_point() or ("ptr" not in low and "addr" not in low and "off" not in low):
                out[path] = (x, pname, leaf)
            return
        if isinstance(x, (nn.Module, type, types.FunctionType, types.MethodType, types.ModuleType)):
            return
        seen.add(id(x))
        if _has_param_groups(x):
            leaf = id(x)
        if isinstance(x, dict):
            for k, v in x.items():
                kk = pid.get(id(k), None) if isinstance(k, torch.Tensor) else str(k)
                walk(v, f"{path}/{kk}", depth + 1, kk if isinstance(k, torch.Tensor) and kk is not None else pname,
                     leaf)
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, f"{path}/{i}", depth + 1, pname, leaf)
        elif hasattr(x, "__dict__") and not isinstance(x, (str, bytes, int, float, bool)):
            for k, v in vars(x).items():
                if k in ("param_groups_ref", "_model", "model"):
                    continue
                walk(v, f"{path}.{k}", depth + 1, pname, leaf)

    walk(opt, "opt", 0, None, None)
    walk(zc, "zclip", 0, None, None)
    return out


def sharded_leaf_ids(opt: Any, sharded_param_ids: set[int]) -> set[int]:
    """Leaves (objects with `param_groups`) holding any ZeRO-1 sharded parameter."""
    out: set[int] = set()
    seen: set[int] = set()

    def walk(x: Any, depth: int) -> None:
        if depth > 8 or id(x) in seen or isinstance(x, (torch.Tensor, nn.Module, type, types.ModuleType, str, bytes)):
            return
        seen.add(id(x))
        if _has_param_groups(x):
            if any(id(p) in sharded_param_ids for g in x.param_groups for p in g.get("params", [])):
                out.add(id(x))
        if isinstance(x, dict):
            for v in x.values():
                walk(v, depth + 1)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v, depth + 1)
        elif hasattr(x, "__dict__"):
            for k, v in vars(x).items():
                if k not in ("state", "param_groups", "_model", "model"):
                    walk(v, depth + 1)

    walk(opt, 0)
    return out


def classify(name: str, pname: str | None, leaf: int | None, *, sharded_params: set[str],
             sharded_leaves: set[int], ema_sharded_params: set[str] | None = None,
             bf16_synced: set[str] | frozenset[str] = frozenset(), shared: bool = False) -> str:
    """Cross-rank category of one named tensor:
    `replicated`        bitwise identical on every rank (params, replicated optimizer / EMA state, ZClip, buffers),
    `sharded`           ZeRO-1 per-parameter state of a sharded parameter (optimizer state; EMA shadow when the EMA
                        shards it): lives on its owner rank ONLY,
    `shard_local`       rank-local internals of a sharded optimizer leaf (flat workspaces of the owned matrices): no
                        cross-rank meaning; compared in the per-rank fork round trip,
    `bf16_synced_param` GMoE expert param under expert ZeRO-1: non-owner == owner master or bf16(owner master) exactly,
    `bf16_synced_ema`   replicated EMA shadow of such a param (integrates the rank-local values): relative bound,
    `rank_local`        activation statistics fed by each rank's own data (delayed-amax rings): reported only."""
    ema_sh = sharded_params if ema_sharded_params is None else ema_sharded_params
    if name.startswith("param/"):
        return "bf16_synced_param" if pname in bf16_synced else "replicated"
    if name.startswith("buf/"):
        return "rank_local" if any(m in name.lower() for m in RANK_LOCAL_MARKERS) else "replicated"
    if name.startswith("ema/"):
        if pname is not None and pname in ema_sh:
            return "sharded"
        return "bf16_synced_ema" if pname in bf16_synced else "replicated"
    if pname is not None and pname in sharded_params:
        return "sharded"
    if name.startswith("opt") and leaf is not None and leaf in sharded_leaves and pname is None and not shared:
        return "shard_local"                         # `shared`: also reachable from ZClip (e.g. clip_scale): strict
    return "replicated"


def _bitview(t: torch.Tensor) -> torch.Tensor:
    if t.is_floating_point():
        return t.contiguous().view({8: torch.int64, 4: torch.int32, 2: torch.int16, 1: torch.int8}[t.element_size()])
    return t


def bf16_relation_ok(owner_val: torch.Tensor, val: torch.Tensor) -> bool:
    """Non-owner copy of an expert-ZeRO-1 param: bitwise the owner's FP32 master (after an FP32 sync) or bitwise its
    BF16 rounding (after the upstream BF16 all-gather)."""
    if owner_val.shape != val.shape or owner_val.dtype != val.dtype:
        return False
    return bool(torch.equal(_bitview(owner_val), _bitview(val))
                or torch.equal(_bitview(owner_val.to(torch.bfloat16).to(owner_val.dtype)), _bitview(val)))


def normwise_rel(ref: torch.Tensor, t: torch.Tensor) -> float:
    d = (ref.double() - t.double()).abs().max()
    return float(d / ref.double().abs().max().clamp_min(1e-30))


BF16_EMA_REL_BOUND = 2.0 ** -8           # one BF16 ulp (relative): EMA of bf16(master) vs EMA of master


def ownership_check(present: Sequence[set[str]], owner: dict[str, int]) -> dict[str, Any]:
    """`present[r]` = parameter names with sharded state on rank r. Exact placement: every name present on exactly one
    rank, that rank is its owner; owned params without state are reported (state is lazily created at step 1)."""
    world = len(present)
    misplaced, dup = [], []
    for r, names in enumerate(present):
        for n in sorted(names):
            if n not in owner:
                misplaced.append((n, r, None))
            elif owner[n] != r:
                misplaced.append((n, r, owner[n]))
    allnames = set().union(*present) if present else set()
    for n in sorted(allnames):
        c = sum(n in present[r] for r in range(world))
        if c > 1:
            dup.append(n)
    missing = sorted(n for n, r in owner.items() if 0 <= r < world and n not in present[r])
    return {"n_sharded_state_params": len(allnames), "misplaced": misplaced[:8], "n_misplaced": len(misplaced),
            "duplicated": dup[:8], "n_duplicated": len(dup), "owned_without_state": missing[:8],
            "n_owned_without_state": len(missing), "pass": not misplaced and not dup}


# =============================================================================
# Inference-tensor leak scan (pure; CPU-tested)
# =============================================================================


def _scan_obj(x: Any, path: str, out: list[str], seen: set[int], depth: int, max_depth: int) -> None:
    if depth > max_depth or id(x) in seen:
        return
    if isinstance(x, torch.Tensor):
        seen.add(id(x))
        try:
            if x.is_inference():
                out.append(path)
        except Exception:  # noqa: BLE001 - exotic tensor subclasses
            pass
        return
    if isinstance(x, (str, bytes, int, float, bool, type, types.FunctionType, types.BuiltinFunctionType,
                      types.ModuleType)) or x is None:
        return
    seen.add(id(x))
    if isinstance(x, dict):
        for k, v in list(x.items()):
            _scan_obj(v, f"{path}[{str(k)[:60]}]", out, seen, depth + 1, max_depth)
    elif isinstance(x, (list, tuple, set, frozenset)):
        for i, v in enumerate(list(x)):
            _scan_obj(v, f"{path}[{i}]", out, seen, depth + 1, max_depth)
    elif isinstance(x, nn.Module):
        for n, t in list(x.named_parameters(recurse=False)) + list(x.named_buffers(recurse=False)):
            _scan_obj(t, f"{path}.{n}", out, seen, depth + 1, max_depth)
        for k, v in list(vars(x).items()):
            if k in ("_parameters", "_buffers", "_modules"):
                continue
            _scan_obj(v, f"{path}.{k}", out, seen, depth + 1, max_depth)
    elif hasattr(x, "__dict__"):
        for k, v in list(vars(x).items()):
            _scan_obj(v, f"{path}.{k}", out, seen, depth + 1, max_depth)


def scan_inference_leaks(roots: dict[str, Any], *, module_prefixes: Sequence[str] = ("second_opt.", "gb300_speedup_lab."),
                         max_depth: int = 6) -> list[str]:
    """Every inference tensor reachable from `roots` (every submodule's params / buffers / `__dict__`, nested
    containers, optimizer / ZClip objects) and from module-level globals of `module_prefixes` modules (the lazily
    built getter caches of the upstream code and of the lab fast stack)."""
    out: list[str] = []
    seen: set[int] = set()
    for rn, r in roots.items():
        if isinstance(r, nn.Module):
            for mn, m in r.named_modules():
                _scan_obj(m, f"{rn}:{mn or '<root>'}", out, seen, 0, 4)
        else:
            _scan_obj(r, rn, out, seen, 0, max_depth)
    for name, mod in list(sys.modules.items()):
        if mod is None or not any(name.startswith(p) for p in module_prefixes):
            continue
        for k, v in list(vars(mod).items()):
            if isinstance(v, (torch.Tensor, dict, list, tuple, set)) or (
                    hasattr(v, "__dict__") and not isinstance(v, (type, types.ModuleType, types.FunctionType,
                                                                  nn.Module)) and not callable(v)):
                _scan_obj(v, f"{name}.{k}", out, seen, 0, max_depth)
    return sorted(set(out))


# =============================================================================
# Gates (pure; CPU-tested)
# =============================================================================


def gate_rank(res: dict[str, Any]) -> dict[str, Any]:
    b = res.get("boundaries", [])
    ev = res.get("eval", {})
    fk = res.get("fork", {})
    td = res.get("teardowns", [])
    checks = {
        "no_crash": res.get("fatal") is None,
        "all_boundaries_pass": bool(b) and all(x.get("pass") for x in b),
        "zero_graph_breaks": res.get("graph_breaks") == 0,
        "zero_nonfinite_losses": res.get("nonfinite_losses") == 0 and bool(res.get("losses")),
        "eval_zero_inference_leaks": ev.get("n_leaks") == 0 and ev.get("g18c_leaks") == [] and ev.get("ran") is True,
        "leak_scanner_negative_control": ev.get("negative_control_detected") is True,
        "eval_back_to_train_ok": ev.get("post_eval_steps", 0) >= 1,
        "reset_stats_called": res.get("progres", {}).get("reset_stats") is True,
        "progres_t16_steps": res.get("progres", {}).get("t16_steps", 0) >= 8,
        "g18a_rewarmup_from_reset": res.get("progres", {}).get("zclip_steps_after_B")
        == [res.get("progres", {}).get("t16_steps", -1)] * 2
        and min(res.get("progres", {}).get("zclip_steps_before_switch") or [0]) >= 12,
        "fork_roundtrip_bit_identical": fk.get("roundtrip", {}).get("n_mismatch", 1) == 0
        and fk.get("roundtrip", {}).get("n_missing_after", 1) == 0 and fk.get("roundtrip", {}).get("n_compared", 0) > 0,
        "fork_probe_forward_bit_identical": fk.get("probe_bitwise_equal") is True,
        "resume_loss_tracks_reference": fk.get("resume_ok") is True and len(fk.get("resume_losses", [])) >= 6,
        "resume_gate_discriminates_broken_restore": fk.get("discriminates") is True,
        "first_resumed_step_grads_and_zclip_bitwise": fk.get("grads_step1_vs_ref", {}).get("n_mismatch", 1) == 0
        and fk.get("grads_step1_vs_ref", {}).get("n_compared", 0) > 0,
        "fork_deep_restore_bit_identical": set(fk.get("deep_roundtrip", {}).get("mismatch_all", ["?"]))
        <= DEEP_RESTORE_ALLOWED and fk.get("deep_roundtrip", {}).get("n_compared", 0) > 0,
        "first_resumed_step_deep_state_bitwise": fk.get("deep_after_step1_unexplained", ["?"]) == []
        and fk.get("deep_after_step1_vs_ref", {}).get("n_compared", 0) > 0
        and (res.get("world_size", 1) > 1 or fk.get("deep_after_step1_vs_ref", {}).get("n_mismatch", 1) == 0),
        "fork_replay_roundtrip_and_probe": fk.get("replay", {}).get("roundtrip", {}).get("n_mismatch", 1) == 0
        and fk.get("replay", {}).get("roundtrip", {}).get("n_compared", 0) > 0
        and fk.get("replay", {}).get("probe_bitwise_equal") is True,
        "head_params_in_optimizer": all(x.get("head_params_in_optimizer") for x in res.get("setups", [])) and
        bool(res.get("setups")),
        "g18a_hook_path_every_step": res.get("fallback_steps") == 0 and res.get("hook_steps", 0) > 0,
        "g19_fd_pool_bounded": 0 < res.get("data", {}).get("max_open_fds", 0) <= FD_POOL_CAP
        and res.get("data", {}).get("per_handle_fds") == 0,
        "g19_repeat_cap_holds": res.get("data", {}).get("budget", {}).get("cap_holds") is True
        and res.get("data", {}).get("budget", {}).get("applied") is True,
        "g19_freeze_auto_aligned": res.get("freeze", {}).get("resolved") == 1.0 - FP8_BF16_COOLDOWN_FRAC
        and res.get("freeze", {}).get("mismatch_steps") == [],
        "teardown_zero_residue": bool(td) and all(t.get("residue_n") == 0 and t.get("proc_residue_n") == 0
                                                  and t.get("stacks_uninstalled") is True for t in td),
        "verify_ddp_ok": all(_ver_ok(x.get("verify_ddp")) for x in res.get("setups", [])) and bool(res.get("setups")),
    }
    return {"checks": checks, "pass": all(checks.values())}


def _ver_ok(v: Any) -> bool:
    return isinstance(v, dict) and (v.get("ddp") is True) and "REJECTED" not in json.dumps(v, default=str)


def gate_global(ranks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    per = [r.get("gate", {}) for r in ranks]
    own = [b.get("ownership", {}) for r in ranks for b in r.get("boundaries", [])]
    totals = {k: sum(b.get("mismatch", {}).get(k, 0) for r in ranks for b in r.get("boundaries", []))
              for k in ("param", "opt", "ema", "zclip", "buf")}
    return {"world_size": len(ranks), "per_rank_pass": [bool(g.get("pass")) for g in per],
            "mismatch_totals": totals, "max_abs_diff": max((b.get("max_abs_diff", 0.0) for r in ranks
                                                            for b in r.get("boundaries", [])), default=0.0),
            "ownership_pass": all(o.get("pass", False) for o in own) and bool(own),
            "pass": bool(per) and all(g.get("pass") for g in per) and all(v == 0 for v in totals.values())
            and all(o.get("pass", False) for o in own)}


# =============================================================================
# Stacked 3-patch temp worktree gate (CPU)
# =============================================================================


_WT_PROBE = r"""
import importlib, inspect, json, sys
res = {}
from second_opt.vos import models, train_vos as tv
res['imports'] = sorted(m for m in sys.modules if m.startswith('second_opt.vos.'))[:4]
from gb300_speedup_lab.walnut_h4k4_lab import g18_inference_mode_cache_fixes as g18c
from gb300_speedup_lab.walnut_h4k4_lab import g19_phase6_hygiene_and_manifest as g19
from gb300_speedup_lab.walnut_h4k4_lab import g20_pre_mem_vis_head as g20
st = g18c.upstream_patch_status()
res['g18_sites'] = len(st)
res['g18_native_sites'] = sum(1 for v in st.values() if v == 'native')
h18 = g18c.install_g18_inference_mode_cache_guards()
res['g18_dropin_patched_on_native_tree'] = len(h18.report.get('wrapped', []))
res['g18_dropin_native_on_native_tree'] = len(h18.report.get('native', []))
h18.uninstall()
res['g19_native'] = g19.upstream_g19_patch_applied()
h19 = g19.install_g19_phase6_hygiene()
res['g19_dropin_report'] = {k: v for k, v in h19.report.items() if k in ('native', 'patched', 'criteria')}
h19.uninstall()
ph = importlib.import_module('second_opt.vos.phase6_hygiene')
res['g19_core_identical'] = g19.nan_safe_zero_anchor.__code__.co_code == ph.nan_safe_zero_anchor.__code__.co_code
src_models = inspect.getsource(models)
res['g20_models_wired'] = 'vis_pre_block_output' in src_models and 'vis_pre_model_output_hook' in src_models
res['g20_dropin_native_detect'] = 'vis_pre_block_output' in inspect.getsource(models.MidTrunkDualCorrBlockV3.forward)
pmv = importlib.import_module('second_opt.vos.pre_mem_vis')
res['g20_core_identical'] = all(getattr(pmv, f).__code__.co_code == getattr(g20, f).__code__.co_code
                                for f in ('pre_vis_occ_loss', 'build_vis_targets', 'unknown_void_to_flags',
                                          'vis_pre_block_output', 'vis_pre_model_output_hook'))
p = tv.build_vos_arg_parser()
a = p.parse_args(['--run-name', 'x', '--vis-pre-head', '--vis-pre-occ-weight', '0.15', '--gmoe-bias-freeze-frac', 'auto',
                  '--total-budget-clips', '96000'])
res['cli'] = {'vis_pre_head': bool(getattr(a, 'vis_pre_head', False)), 'w': getattr(a, 'vis_pre_occ_weight', None),
              'freeze': getattr(a, 'gmoe_bias_freeze_frac', None), 'budget': getattr(a, 'total_budget_clips', None)}
print('G21WT ' + json.dumps(res))
"""


def stacked_patch_worktree_gate(*, repo: Path = REPO, tmp_root: Path | None = None, python: str = sys.executable,
                                keep: bool = False) -> dict[str, Any]:
    """Apply the three Phase-6 patches in order on a temporary `/home` worktree of HEAD (0 conflicts), import the
    patched upstream with the lab on PYTHONPATH, check the core invariants (G18 sites native, G19 core identical,
    G20 wiring + CLI), and that each drop-in detects the native patch. Always removes the worktree."""
    import shutil
    import uuid

    tmp_root = Path(tmp_root or CACHE / "worktrees")
    tmp_root.mkdir(parents=True, exist_ok=True)
    wt = tmp_root / f"g21b_wt_{uuid.uuid4().hex[:8]}"
    res: dict[str, Any] = {"worktree": str(wt), "patches": [], "head": None}

    def git(*args: str, cwd: Path = repo) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, timeout=600)

    res["head"] = git("rev-parse", "HEAD").stdout.strip()
    r = git("worktree", "add", "--detach", str(wt), "HEAD")
    if r.returncode != 0:
        res["error"] = r.stderr[-800:]
        return res
    try:
        for name in PATCH_ORDER:
            p = LAB / name
            chk = git("apply", "--check", str(p), cwd=wt)
            app = git("apply", "--whitespace=nowarn", str(p), cwd=wt) if chk.returncode == 0 else chk
            res["patches"].append({"patch": name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                   "check_ok": chk.returncode == 0, "applied": app.returncode == 0,
                                   "stderr": (chk.stderr or app.stderr)[-400:]})
            if app.returncode != 0:
                break
        res["all_applied"] = len(res["patches"]) == 3 and all(x["applied"] for x in res["patches"])
        st = git("status", "--porcelain", cwd=wt).stdout.splitlines()
        res["touched"] = sorted(x[3:] for x in st)
        res["touched_only_b300_src"] = all(x[3:].startswith("b300_400m_scratch/") for x in st)
        if res["all_applied"]:
            env = dict(os.environ)
            env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                       PYTHONPATH=f"{wt}:{wt}/b300_400m_scratch/src:{os.environ.get('G21B_PYTEST_PKG', '')}",
                       TMPDIR=str(tmp_root))
            pr = subprocess.run([python, "-c", _WT_PROBE], cwd=str(wt), env=env, capture_output=True, text=True,
                                timeout=900)
            line = next((x for x in pr.stdout.splitlines() if x.startswith("G21WT ")), None)
            res["probe"] = json.loads(line[6:]) if line else {"error": (pr.stderr or pr.stdout)[-1500:]}
            pb = res["probe"]
            res["invariants_ok"] = bool(
                line and pb["g18_sites"] > 0 and pb["g18_native_sites"] == pb["g18_sites"]
                and pb["g18_dropin_patched_on_native_tree"] == 0
                and pb["g18_dropin_native_on_native_tree"] == pb["g18_sites"] and pb["g19_native"] is True
                and pb["g19_dropin_report"].get("native") is True and not pb["g19_dropin_report"].get("patched")
                and pb["g19_core_identical"] is True and pb["g20_models_wired"] is True
                and pb["g20_dropin_native_detect"] is True and pb["g20_core_identical"] is True
                and pb["cli"] == {"vis_pre_head": True, "w": 0.15, "freeze": "auto", "budget": 96000.0})
    finally:
        if not keep:
            rr = git("worktree", "remove", "--force", str(wt))
            if rr.returncode != 0 and wt.exists():
                shutil.rmtree(wt, ignore_errors=True)
                git("worktree", "prune")
            res["cleaned"] = not wt.exists() and str(wt) not in git("worktree", "list").stdout
    res["pass"] = bool(res.get("all_applied") and res.get("invariants_ok") and res.get("touched_only_b300_src")
                       and (keep or res.get("cleaned")))
    return res


# =============================================================================
# GPU: build + trainer
# =============================================================================


OKLS_OPTS: dict[str, bool] = {"bg_staggered_refresh": True, "staggered_refresh": True}   # production defaults


def build_zero1_optimizer(model: nn.Module, rank: int, world: int) -> tuple[Any, Any]:
    """`_build_h4k4_optimizer_and_loss`'s exact `hyb_norokls_normuon_v3` hyper-parameters (bench
    `build_walnut_128m_optimizer`), ZeRO-1 sharded the way train_vos builds it: `build_sharding_plan(matrix_params,
    rank, world)` + `create_vos_optimizer(..., shard_optimizer=True)`."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.models import partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer

    part = partition_vos_model(model)
    sharding = build_sharding_plan(part.matrix_params, rank=int(rank), world_size=int(world))
    kw = {"mlp_lr": 0.00105, "mlp_wd": 0.043, "mlp_ns_precond": "aol", "mlp_syrk_ns_mode": "auto",
          "aux_conv_lr": 0.001, "aux_conv_wd": 0.02, "aux_conv_ns_precond": "aol", "aux_corr_lr_scale": 1.5,
          "nesterov_alpha": 0.5, "sketch_seed": 42, "use_tma_syrk": True, "exact_cov_every": 1,
          "staggered_refresh": bool(OKLS_OPTS["staggered_refresh"]), "refresh_freq": 20, "stag_max_chunks": 8,
          "schur_min_block": 256, "split_pole_streams": True, "max_refresh_streams": 2,
          "bg_staggered_refresh": bool(OKLS_OPTS["bg_staggered_refresh"])}
    opt = create_vos_optimizer(name="hyb_norokls_normuon_v3", partition=part, sharding=sharding, lr=0.025,
                               aux_lr=0.0011, weight_decay=0.004, embed_weight_decay=0.027, betas=(0.9, 0.95),
                               eps=1e-8, shard_optimizer=True, kwargs=kw)
    return opt, sharding


@dataclass
class OwnerMaps:
    """ZeRO-1 ownership by parameter name.
    `opt`      every sharded parameter (matrix plan, aux-conv split, GMoE expert plan): its optimizer state lives on its
               owner rank only.
    `ema`      the subset `ShardedPowerModelEMA(shard_ema=True)` shards (matrix plan + aux-conv split): EMA shadows on the
               owner only; every other EMA shadow is replicated.
    `bf16_synced`  GMoE expert params (Gen 12 whole-tensor expert ZeRO-1): upstream `_CompositeAuxOptimizer` broadcasts the
               owner's FP32 master with a BF16 all-gather (hard-coded `comm_dtype=bfloat16`), so a non-owner holds exactly
               `bf16(owner master)`; an exact-FP32 `sharding.sync_parameters(comm_dtype=float32)` (fork save) makes them
               equal again. Their (replicated) EMA shadows integrate those rank-local values."""
    opt: dict[str, int]
    ema: dict[str, int]
    bf16_synced: dict[str, int]


def sharded_owner_maps(model: nn.Module, opt: Any, sharding: Any) -> OwnerMaps:
    name_of = {id(p): n for n, p in model.named_parameters()}
    plans: list[tuple[Any, str]] = [(sharding, "matrix")]
    gx = getattr(sharding, "gmoe_expert_sharding", None)
    if gx is not None:
        plans.append((gx, "expert"))
    seen: set[int] = {id(sharding)} | ({id(gx)} if gx is not None else set())

    def walk(x: Any, depth: int, role: str) -> None:
        if depth > 6 or isinstance(x, (torch.Tensor, nn.Module, type, types.ModuleType, str, bytes)):
            return
        if id(x) in seen:
            return
        seen.add(id(x))
        if hasattr(x, "owner_of") and hasattr(x, "specs_by_rank"):
            plans.append((x, role))
        if isinstance(x, dict):
            for v in x.values():
                walk(v, depth + 1, role)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v, depth + 1, role)
        elif hasattr(x, "__dict__"):
            for k, v in vars(x).items():
                if k not in ("state", "param_groups"):
                    walk(v, depth + 1, "expert" if "gmoe_expert" in k else role)

    walk(opt, 0, "matrix")
    o_all: dict[int, int] = {}
    o_ema: dict[int, int] = {}
    o_bf: dict[int, int] = {}
    for pl, role in plans:
        if pl is None or int(getattr(pl, "world_size", 1)) <= 1:
            continue
        own = dict(pl.owner_of)
        aux = getattr(pl, "aux_conv_owner_of", None)
        if isinstance(aux, dict):
            own.update(aux)
        o_all.update(own)
        if role == "expert":
            o_bf.update(own)
    if sharding is not None and int(getattr(sharding, "world_size", 1)) > 1:   # exactly ShardedPowerModelEMA's rule
        o_ema.update(dict(sharding.owner_of))
        aux = getattr(sharding, "aux_conv_owner_of", None)
        if isinstance(aux, dict):
            o_ema.update(aux)
    nm = lambda d: {name_of[i]: int(r) for i, r in d.items() if i in name_of}  # noqa: E731
    return OwnerMaps(opt=nm(o_all), ema=nm(o_ema), bf16_synced=nm(o_bf))


def sharded_owner_map(model: nn.Module, opt: Any, sharding: Any) -> dict[str, int]:
    """param name -> owner rank for every ZeRO-1 sharded parameter (all plans)."""
    return sharded_owner_maps(model, opt, sharding).opt


class Trainer4:
    """One rank of the 4-stack run (train_vos per-step order, as `g15_fast_stack_lifecycle_stress.Trainer`)."""

    def __init__(self, dev: torch.device, rank: int, ws: int, plan: Plan, *, compile_regions: bool = True,
                 stacks: bool = True, data_root: Path | None = None, tag: str = "A") -> None:
        import torch.distributed as dist

        from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs
        from gb300_speedup_lab.walnut_h4k4_lab import g18_decoupled_zclip_sm103 as g18a
        from gb300_speedup_lab.walnut_h4k4_lab import g18_inference_mode_cache_fixes as g18c
        from gb300_speedup_lab.walnut_h4k4_lab import g19_phase6_hygiene_and_manifest as g19
        from gb300_speedup_lab.walnut_h4k4_lab import g20_pre_mem_vis_head as g20
        from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1
        from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13
        from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
            H4K4DenseTrunkStackConfig,
            WalnutH4K4Config,
            apply_walnut_h4k4_dense_trunk_stack,
            build_walnut_h4k4_model,
        )
        from gb300_speedup_lab.walnut_h4k4_lab.vos_loss_q4_gen20d import VOSLossQ4Gen20D
        from second_opt.vos import ema_clip as ec
        from second_opt.vos.gmoe import alloc_gmoe_packed_counts, collect_gmoe_layers
        from second_opt.vos.gmoe import layers as _gl
        from second_opt.vos.train_vos import _attach_gmoe_buffer_shadow

        self.dev, self.rank, self.ws, self.plan, self.stacks, self.tag = dev, rank, ws, plan, stacks, tag
        self.fs = fs
        T13._install_walnut_gmoe_semantics()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.manual_seed(0)
        self.model = build_walnut_h4k4_model(WalnutH4K4Config(img_size=512, t_len=8), device=dev,
                                             extra_kwargs={"layer_pattern": tuple("HHAAHHAA"), "fov_norm_rope": True})
        for m in self.model.modules():
            if isinstance(m, _gl.VideoGroupedMoE):
                m.per_group_norm, m.router_logit_scale, m.router_logit_softcap, m.strict_fp32_router = \
                    True, 1.0, 3.5, False
            if isinstance(m, _gl.RoutedExperts):
                m.use_gluon_fc2_combine_tma = True
        self.sd_keys_pre = sorted(self.model.state_dict().keys())
        self.progress_now = 0.0
        self.h18c = self.h19 = self.h20 = None
        self.pool = None
        # Patch-surface windows (teardown residue): fp_m0 -> [G20-A head] -> fp_m1 -> [base: optimizer, dense trunk
        # stack, G1 fusions, Gen20D criterion; permanent, as in G15's `build_base`] -> fp_a / fp_proc0 -> [G18-C, G19-B,
        # walnut_fast_stack_v1, regional compile]. Uninstall order is the exact reverse.
        fp_m0 = fs.patch_surface_fingerprint(self.model)
        if stacks:
            # G20-A BEFORE the optimizer: head params land in the aux AdamW groups
            self.h20 = g20.install_g20_pre_mem_vis_head(self.model)
        fp_m1 = fs.patch_surface_fingerprint(self.model)
        d01 = fs.fingerprint_diff(fp_m0, fp_m1, common_only=False)
        self.g20_keys = set(d01["changed"] + d01["added"] + d01["removed"])
        self.fp_pre_head = {k: fp_m0.get(k) for k in self.g20_keys}
        self.opt, self.sharding = build_zero1_optimizer(self.model, rank, ws)
        from gb300_speedup_lab.alf_128m.train_alf_128m import build_walnut_vos_criterion

        crit_raw = build_walnut_vos_criterion(dev)
        apply_walnut_h4k4_dense_trunk_stack(self.model, H4K4DenseTrunkStackConfig(enable_regional_compile=False),
                                            criterion=None, optimizer=self.opt, zclip=None)
        g1.patch_walnut_h4k4_g1_fusions(self.model, enable_a_to_h_defer_out=True, save_qkv_spatial=True,
                                        enable_seam2_nvfp4_rht=True)
        self.crit = VOSLossQ4Gen20D(crit_raw, device="cuda", empty_softcap_tau=3.5, occ_focal_gamma_neg=0.5,
                                    occ_mode="ia_bce", boundary_tversky_alpha=0.5, boundary_tversky_beta=0.5,
                                    tversky_gamma=1.33, lovasz_error_ordered=False)
        self.fp_a = fs.patch_surface_fingerprint(self.model)
        self.fp_proc0 = fs.patch_surface_fingerprint(None)
        if stacks:
            # G18-C before ANY forward (exact semantics; nothing to sweep), then G19-B (process-wide)
            self.h18c = g18c.install_g18_inference_mode_cache_guards()
            self.pool = g19.ShardFDLRUPool(max_open_fds=FD_POOL_CAP)
            self.freeze_sched = g19.GMoEBiasFreezeSchedule(GMOE_FREEZE_SPEC, FP8_BF16_COOLDOWN_FRAC, True,
                                                           progress_fn=lambda: self.progress_now)
            self.h19 = g19.install_g19_phase6_hygiene(fd_pool=self.pool, gmoe_freeze=self.freeze_sched)
        self.gmoe = collect_gmoe_layers(self.model)
        self.h = fs.apply_walnut_fast_stack_v1(self.model, self.opt, config=fs.WalnutFastStackV1Config.up_to_rung("g14"))
        self.sd_keys_post = sorted(self.model.state_dict().keys())
        fp_b = fs.patch_surface_fingerprint(self.model)
        if compile_regions:
            from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

            apply_regional_compile(self.model, None, mode="default", dynamic=False, fullgraph=True,
                                   compile_gdn2_prologue=True, patch_1x1_channels_last=False)
        fp_c = fs.patch_surface_fingerprint(self.model)
        d_bc = fs.fingerprint_diff(fp_b, fp_c, common_only=False)
        self.compile_keys = set(d_bc["changed"] + d_bc["added"] + d_bc["removed"])
        for p in self.model.parameters():
            dist.broadcast(p.data, 0)
        self.ddp = nn.parallel.DistributedDataParallel(self.model, device_ids=[dev.index], static_graph=True,
                                                       broadcast_buffers=False)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in self.params)
        from gb300_speedup_lab.walnut_h4k4_lab import g14_det_ddp_cpp_and_okls_sm103 as D

        if stacks:
            self.zc = g18a.G18DecoupledZClip.from_optimizer(self.opt, self.params, dev)
            self.attach_rep = self.zc.attach(self.opt)
            self.hook_state = D.register_g14_det_cpp_bf16_zclip_comm_hook(self.ddp, expected_trainable_numel=n_train,
                                                                          decoupled_buckets=True)
            self.hook_state.zclip = self.zc
        else:
            from second_opt.vos import train_vos as tv

            self.zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
            if not ec.attach_clip_scale_to_optimizer(self.opt, self.zc):
                raise RuntimeError("attach_clip_scale_to_optimizer failed")
            self.attach_rep = {}
            self.hook_state = tv.register_bf16_zclip_comm_hook(self.ddp, expected_trainable_numel=n_train,
                                                               prefer_cpp=True)
            self.hook_state.zclip = self.zc
        try:
            self.verify = fs._jsonable(self.h.verify_ddp(self.ddp))
        except RuntimeError as e:
            self.verify = f"REJECTED: {e}"[:300]
        self.ema = ec.ShardedPowerModelEMA(self.model, [0.05, 0.10], update_every=1, sharding=self.sharding,
                                           shard_ema=True, swa_tail_fracs=[0.05, 0.10, 0.15], swa_update_every=1)
        self.buf_shadow = _attach_gmoe_buffer_shadow(self.ema, self.gmoe)
        tmpl = alloc_gmoe_packed_counts(self.gmoe, device=dev)
        self.gmoe_ar_buf = torch.zeros((int(tmpl.numel()) + 1,), device=dev, dtype=torch.int64)
        self.gmoe_counts = self.gmoe_ar_buf[:-1].view(tuple(tmpl.shape))
        self.gmoe_bias_rate = float(getattr(self.gmoe[0], "bias_rate", 0.01)) if self.gmoe else 0.0
        self.owners = sharded_owner_maps(self.model, self.opt, self.sharding)
        self.owner = self.owners.opt
        self.data = Phase6DataSource((data_root or CACHE / "shards") / f"r{rank}", rank, ws, self.pool) \
            if (stacks and self.pool is not None) else None
        self.head_ids = {id(p) for p in g20.g20_head_params(self.model)} if stacks else set()
        self.prev_stage: tuple[int, int, int] | None = None
        self.low_precision_active = True
        self.step_ms: list[float] = []
        self.freeze_log: list[list[Any]] = []
        self.hook_steps = self.fallback_steps = 0

    # -- setup report -------------------------------------------------------------------------------------------
    def setup_report(self) -> dict[str, Any]:
        opt_ids = {id(p) for path_leaf in _iter_leaves(self.opt) for g in path_leaf.param_groups for p in g["params"]}
        zc = self.zc
        rep = {"tag": self.tag, "verify_ddp": self.verify, "hook_state_type": type(self.hook_state).__name__,
               "decoupled_buckets": bool(getattr(self.hook_state, "decoupled_buckets", False)),
               "held": list(self.h.held), "n_params": len(self.params),
               "n_sharded_params": len(self.owner), "n_ema_sharded_params": len(self.owners.ema),
               "n_bf16_synced_expert_params": len(self.owners.bf16_synced), "sharding_world": int(getattr(self.sharding, "world_size", 1)),
               "owned_matrices": len(getattr(self.sharding, "owned_specs", []) or []),
               "state_dict_keys_unchanged_by_fast_stack": True,
               "head_params_in_optimizer": bool(self.head_ids) and self.head_ids <= opt_ids if self.stacks else None,
               "n_head_params": len(self.head_ids)}
        if self.stacks:
            rep.update({"g18a_buckets": {"muon": len(zc.muon_params), "adamw": len(zc.adamw_params),
                                         "scalar": len(zc.scalar_params)},
                        "g18a_bucket_numel": {"muon": int(sum(p.numel() for p in zc.muon_params)),
                                              "adamw": int(sum(p.numel() for p in zc.adamw_params)),
                                              "scalar": int(sum(p.numel() for p in zc.scalar_params))},
                        "g18a_attach": self.attach_rep, "g18a_has_reset_stats": callable(getattr(zc, "reset_stats", None)),
                        "g18c_report": _short(getattr(self.h18c, "report", None)),
                        "g19_report": _short(getattr(self.h19, "report", None)),
                        "g19_freeze_resolved": self.freeze_sched.resolved,
                        "g20_report": _short(getattr(self.h20, "report", None))})
        return rep

    # -- train_vos stage-switch handler (G15) + G18-A reset_stats ------------------------------------------------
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
        fn = getattr(self.zc, "reset_stats", None)
        rep["reset_stats"] = bool(callable(fn))
        if callable(fn):                             # G21-A2 API: `reset_stats(hook_state=st)` between steps
            import inspect

            if "hook_state" in inspect.signature(fn).parameters:
                fn(hook_state=self.hook_state)
                rep["reset_stats_with_hook_state"] = True
            else:
                fn()
        self.prev_stage = cur
        return rep

    def train_step(self, spec: StepSpec) -> tuple[float, dict[str, Any]]:
        import torch.distributed as dist

        from gb300_speedup_lab.walnut_h4k4_lab import g20_pre_mem_vis_head as g20
        from second_opt.vos.gmoe import (
            accumulate_gmoe_packed_counts,
            gmoe_aux_z_loss_scope,
            update_route_biases,
            zero_gmoe_step_counts,
        )

        B, T, S = spec.shape
        kind = spec.kind_by_rank[self.rank] if self.rank < len(spec.kind_by_rank) else "normal"
        salt = self.data.next_salt() if self.data is not None else 0
        b = make_batch(kind, B, T, S, self.rank, spec.step, self.dev, salt)
        self.progress_now = self.plan.progress(spec.step)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        self.opt.zero_grad(set_to_none=True)
        self.hook_state.reset_step()
        zero_gmoe_step_counts(self.gmoe, self.gmoe_counts)
        parts = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
            out = self.ddp(b["frames"], b["prompt"], return_aux=True)
            lv, _ = self.crit(out["mask_logits"], b["targets"], occ_logits=out.get("occ_logits"),
                              valid_frame_mask=b["valid_frame_mask"], aux_mask_logits=out.get("aux_mask_logits"),
                              corr_aux_dict=out.get("corr_aux"),
                              pass1_mask_logits_s4=None if b["drop_pass1"] else out.get("pass1_mask_logits_s4"),
                              unc_logits=out.get("unc_logits"), unc_weight=0.15, pass1_aux_weight=0.25,
                              return_metrics=False)
            loss = lv + aux_acc.value(device=self.dev) / float(max(1, aux_acc.count))
            pre = out.get("pre_occ_logits")
            if self.stacks:
                if pre is None:
                    raise RuntimeError("G20-A head installed but the model output has no pre_occ_logits")
                lvis, parts = g20.pre_vis_occ_loss(pre, b["targets"], valid_frame_mask=b["valid_frame_mask"],
                                                   compiled=True)
                loss = loss + VIS_PRE_OCC_WEIGHT * lvis
        accumulate_gmoe_packed_counts(self.gmoe, self.gmoe_counts)
        loss.backward()
        if getattr(self, "capture_grads", False) and self.stacks:   # hook slot accumulators BEFORE finalize
            torch.cuda.synchronize()
            self.captured_slots = {side: getattr(self.zc, side)._bucket_sq_buf.detach().double().cpu().tolist()
                                   for side in ("muon", "adamw")}
            self.captured_zc_pre = {side: {a: getattr(getattr(self.zc, side), a).detach().double().cpu().reshape(-1).tolist()
                                           for a in ("_mu", "_var", "_step_buf", "_clip_scale_buf", "_total_norm_buf")}
                                    for side in ("muon", "adamw")}
            self.captured_zc_pre["py_step"] = [int(self.zc.muon._step), int(self.zc.adamw._step)]
            self.captured_hook = {"buckets": int(getattr(self.hook_state, "buckets_accumulated", -1)),
                                  "accum_numel": int(getattr(self.hook_state, "accum_numel", -1)),
                                  "max_bucket_idx": int(getattr(self.hook_state, "max_bucket_idx", -1))}
        self.zc.clip(self.params, hook_state=self.hook_state)
        if getattr(self, "capture_grads", False):    # divergence locator: post-hook grads + both bucket norms
            from gb300_speedup_lab.walnut_h4k4_lab import g15_fast_stack_lifecycle_stress as G15

            gs = {f"grad/{n}": p.grad for n, p in self.model.named_parameters() if p.grad is not None}
            if self.stacks:
                gs["norm/muon"] = self.zc.muon.last_total_norm.detach().clone().reshape(1)
                gs["norm/adamw"] = self.zc.adamw.last_total_norm.detach().clone().reshape(1)
                gs["scale/muon"] = self.zc.muon.clip_scale.detach().clone().reshape(1)
                gs["scale/adamw"] = self.zc.adamw.clip_scale.detach().clone().reshape(1)
            self.captured = G15.digest_state(gs)
            self.capture_grads = False
        path = getattr(self.zc, "last_path", "hook")
        if path == "hook":
            self.hook_steps += 1
        else:
            self.fallback_steps += 1
        self.opt.step()
        ok = torch.isfinite(loss.detach().reshape(()))
        self.gmoe_counts.mul_(ok.to(torch.int64))
        self.gmoe_ar_buf[-1:].copy_((~ok).to(torch.int64).reshape(1))
        dist.all_reduce(self.gmoe_ar_buf, op=dist.ReduceOp.SUM)
        self.gmoe_counts.mul_((self.gmoe_ar_buf[-1] == 0).to(self.gmoe_counts.dtype))
        caller_freeze = legacy_freeze(self.progress_now, self.low_precision_active)
        calls0 = self.freeze_sched.calls if self.stacks else 0
        rb0 = [g.route_bias.detach().clone() for g in self.gmoe] if self.stacks else []
        update_route_biases(self.gmoe, self.gmoe_counts, bias_rate=self.gmoe_bias_rate, freeze=caller_freeze)
        if self.stacks:
            changed = any(not torch.equal(x, g.route_bias) for x, g in zip(rb0, self.gmoe))
            # [step, progress, legacy caller freeze, schedule decision, wrapper calls this step, route biases moved]
            self.freeze_log.append([spec.step, round(self.progress_now, 6), caller_freeze,
                                    self.freeze_sched.decide(caller_freeze), self.freeze_sched.calls - calls0,
                                    bool(changed)])
        self.ema.update(spec.step, progress=self.progress_now)
        if self.buf_shadow is not None:
            self.buf_shadow.sync_step(spec.step)
        e1.record()
        torch.cuda.synchronize()
        self.step_ms.append(e0.elapsed_time(e1))
        lvf = float(loss.detach())
        info = {"kind": kind, "salt": int(salt) & 0xFFFF, "path": path,
                "hook_buckets": int(getattr(self.hook_state, "buckets_accumulated", -1)),
                "opt_cg_captures": int(sum(v for k, v in collect_named_scalars(self.opt, "opt").items()
                                           if k.endswith("capture_count") and isinstance(v, int)))}
        if parts is not None:
            info["vis_den"] = float(parts["den"])
            info["vis_den_eff"] = float(parts["den_eff"])
        return lvf, info

    def ddp_warmup(self, iters: int = 2) -> dict[str, Any]:
        """State-neutral DDP warm-up for a RESUMED trainer: `iters` full fwd+bwd passes through DDP on a fixed batch
        (no clip, no optimizer step, no bias / EMA update), then every touched state restored bit-exactly (module
        tensors + NVFP4 globals + RNG via the audited `_Snapshot`, criterion Lovasz seed, GMoE counts, hook / ZClip
        slot accumulators, grads). Purpose: `DDP(static_graph=True)` rebuilds its buckets after its FIRST iteration,
        and the hook-path ZClip norms are summed per DDP bucket in FP32 slots, so a fresh DDP's first step groups the
        squared norms differently from the uninterrupted run (last-bit different muon clip scale). DDP runs its
        first TWO iterations that way (measured: 1, 1, then 42 buckets), hence `iters=2`."""
        from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13

        snap, snapc, lov = T13._Snapshot(self.model), T13._Snapshot(self.crit), crit_fork_state(self.crit)
        B, T, S = self.plan.shape_a                    # the shape of the uninterrupted run's FIRST DDP iteration
        b = make_batch("normal", B, T, S, rank=98, step=4243, dev=self.dev)
        buckets = []
        for _ in range(int(iters)):
            buckets.append(self._warmup_iter(b))
        snap.restore()
        snapc.restore()
        load_crit_fork_state(self.crit, lov)
        torch.cuda.synchronize()
        return {"ran": True, "iters": int(iters), "hook_buckets_per_iter": buckets}

    def _warmup_iter(self, b: dict[str, Any]) -> int:
        from gb300_speedup_lab.walnut_h4k4_lab import g20_pre_mem_vis_head as g20
        from second_opt.vos.gmoe import gmoe_aux_z_loss_scope, zero_gmoe_step_counts

        self.opt.zero_grad(set_to_none=True)
        self.hook_state.reset_step()
        zero_gmoe_step_counts(self.gmoe, self.gmoe_counts)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
            out = self.ddp(b["frames"], b["prompt"], return_aux=True)
            lv, _ = self.crit(out["mask_logits"], b["targets"], occ_logits=out.get("occ_logits"),
                              valid_frame_mask=b["valid_frame_mask"], aux_mask_logits=out.get("aux_mask_logits"),
                              corr_aux_dict=out.get("corr_aux"), pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
                              unc_logits=out.get("unc_logits"), unc_weight=0.15, pass1_aux_weight=0.25,
                              return_metrics=False)
            loss = lv + aux_acc.value(device=self.dev) / float(max(1, aux_acc.count))
            if self.stacks:
                lvis, _ = g20.pre_vis_occ_loss(out["pre_occ_logits"], b["targets"],
                                               valid_frame_mask=b["valid_frame_mask"], compiled=True)
                loss = loss + VIS_PRE_OCC_WEIGHT * lvis
        loss.backward()
        torch.cuda.synchronize()
        del out, loss, lv
        nb = int(getattr(self.hook_state, "buckets_accumulated", -1))
        self.opt.zero_grad(set_to_none=True)
        for z in ((self.zc.muon, self.zc.adamw) if self.stacks else (self.zc,)):
            buf = getattr(z, "_bucket_sq_buf", None)
            if isinstance(buf, torch.Tensor):
                buf.zero_()
        if hasattr(self.hook_state, "_dirty_gpu_accum"):
            self.hook_state._dirty_gpu_accum = False
        self.hook_state.reset_step()
        zero_gmoe_step_counts(self.gmoe, self.gmoe_counts)
        return nb

    # -- state -------------------------------------------------------------------------------------------------
    def named_state(self) -> dict[str, tuple[torch.Tensor, str | None, int | None]]:
        st = collect_named_state(self.model, self.opt, self.zc)
        for n, b in self.model.named_buffers():
            st[f"buf/{n}"] = (b, None, None)
        ema = self.ema
        lp = [self._pname(p) for p in getattr(ema, "_local_param_objs", [])]
        for nm in ("shadows", "swa_shadows"):
            for k, v in (getattr(ema, nm, None) or {}).items():
                vv = v if isinstance(v, (list, tuple)) else [v]
                for i, t in enumerate(vv):
                    if isinstance(t, torch.Tensor):
                        pn = lp[i] if i < len(lp) and len(vv) == len(lp) else None
                        st[f"ema/{nm}/{k}/{pn if pn is not None else i}"] = (t, pn, None)
        bs = self.buf_shadow
        if bs is not None:
            for nm in ("shadows", "swa_shadows"):
                for k, v in getattr(bs, nm).items():
                    for i, t in enumerate(v):
                        st[f"ema/gmoe_buf_{nm}/{k}/{i}"] = (t, None, None)
        return {k: v for k, v in st.items() if isinstance(v[0], torch.Tensor) and v[0].is_cuda}

    def _pname(self, p: Any) -> str | None:
        if not hasattr(self, "_pname_map"):
            self._pname_map = {id(q): n for n, q in self.model.named_parameters()}
        return self._pname_map.get(id(p))

    def fork_state(self) -> dict[str, torch.Tensor]:
        """Exactly what the fork restores: model state_dict (incl. the G20 head + GMoE route biases), every stateful
        optimizer leaf's `state_dict()["state"]` (ZeRO-1: this rank's shard), the G18-A `fork_state()`, EMA / SWA /
        GMoE-buffer shadows (this rank's EMA shard)."""
        from second_opt.vos import train_vos as tv

        out: dict[str, torch.Tensor] = {f"model/{k}": v for k, v in self.model.state_dict().items()}
        for path, leaf in tv._iter_stateful_optimizer_leaves(self.opt):
            for pid, s in leaf.state_dict().get("state", {}).items():
                for k, v in (s.items() if isinstance(s, dict) else []):
                    if isinstance(v, torch.Tensor):
                        out[f"opt/{path}/{pid}/{k}"] = v
        zf = self.zc.fork_state() if hasattr(self.zc, "fork_state") else {}
        for side, d in zf.items():
            for k, v in d.items():
                out[f"zclip/{side}/{k}"] = v if isinstance(v, torch.Tensor) else torch.tensor(float(v))
        for k, (t, _pn, _lf) in self.named_state().items():
            if k.startswith("ema/"):
                out[k] = t
        for pth, d in crit_fork_state(self.crit).items():
            out[f"crit/{pth}/py_lov_seed"] = torch.tensor(d["py"], dtype=torch.int64)
            out[f"crit/{pth}/buf_lov_seed"] = d["buf"]
        return out

    def cross_rank_check(self, tag: str, *, pre_step: bool = False) -> dict[str, Any]:
        import torch.distributed as dist

        from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13

        st = self.named_state()
        sharded_ids = {id(p) for n, p in self.model.named_parameters() if n in self.owner}
        sl = sharded_leaf_ids(self.opt, sharded_ids)
        shared_ids = {id(t) for t, _pn, _lf in collect_named_state(self.model, None, self.zc).values()}
        cats = {n: classify(n, pn, lf, sharded_params=set(self.owner), sharded_leaves=sl,
                            ema_sharded_params=set(self.owners.ema), bf16_synced=set(self.owners.bf16_synced),
                            shared=id(t) in shared_ids)
                for n, (t, pn, lf) in st.items()}
        meta = sorted((n, tuple(st[n][0].shape), str(st[n][0].dtype)) for n, c in cats.items() if c in ("replicated",
                                                                                                        "rank_local"))
        allm: list[Any] = [None] * self.ws
        dist.all_gather_object(allm, meta)
        common = set(meta)
        for m in allm:
            common &= set(m)
        same_set = all(m == meta for m in allm)
        bad: dict[str, list[str]] = {"param": [], "opt": [], "zclip": [], "ema": [], "buf": [], "buf_rank_local": [],
                                     "pre_step_scratch": []}
        maxdiff, nan_t = 0.0, []
        for n, _shape, _dt in sorted(common):
            t = st[n][0].detach()
            ref = t.clone()
            dist.broadcast(ref, 0)
            scratch = pre_step and n.startswith("opt") and any(m in n for m in PRE_STEP_SCRATCH_MARKERS)
            if t.is_floating_point() and bool(torch.isnan(t).any()) and not scratch and "stag_" not in n:
                nan_t.append(n)
            if not torch.equal(T13._bits(ref), T13._bits(t)):
                if scratch:
                    bad["pre_step_scratch"].append(n)
                    continue
                if cats[n] == "rank_local":
                    bad["buf_rank_local"].append(n)
                    continue
                key = ("param" if n.startswith("param/") else "buf" if n.startswith("buf/") else
                       "ema" if n.startswith("ema/") else "zclip" if n.startswith("zclip") else "opt")
                bad[key].append(n)
                if t.is_floating_point():
                    d = (ref.double() - t.double()).abs()
                    maxdiff = max(maxdiff, float(torch.nan_to_num(d, nan=float("inf")).max()))
        # GMoE expert ZeRO-1 params: non-owner == owner master or bf16(owner master), bitwise
        bf_stats = {"n": 0, "exact": 0, "bf16_rounded": 0, "ema_n": 0, "ema_max_rel": 0.0, "ema_bitwise": 0}
        def _common(cat: str) -> list[str]:          # identical iteration order on every rank (no collective skew)
            loc = sorted(k for k, c in cats.items() if c == cat)
            g: list[Any] = [None] * self.ws
            dist.all_gather_object(g, loc)
            com = set(loc)
            for x in g:
                com &= set(x)
            bf_stats[f"{cat}_not_on_all_ranks"] = sum(len(set(x) - com) for x in g)
            return sorted(com)

        for n in _common("bf16_synced_param"):
            t = st[n][0].detach()
            src = int(self.owners.bf16_synced[st[n][1]])
            ref = t.clone()
            dist.broadcast(ref, src)
            bf_stats["n"] += 1
            if self.rank == src or torch.equal(_bitview(ref), _bitview(t)):
                bf_stats["exact"] += 1
            elif bf16_relation_ok(ref, t):
                bf_stats["bf16_rounded"] += 1
            else:
                bad["param"].append(n)
                maxdiff = max(maxdiff, float((ref.double() - t.double()).abs().max()))
        for n in _common("bf16_synced_ema"):
            t = st[n][0].detach()
            ref = t.clone()
            dist.broadcast(ref, 0)
            bf_stats["ema_n"] += 1
            if torch.equal(_bitview(ref), _bitview(t)):
                bf_stats["ema_bitwise"] += 1
                continue
            rel = normwise_rel(ref, t)
            bf_stats["ema_max_rel"] = max(bf_stats["ema_max_rel"], rel)
            if not rel <= BF16_EMA_REL_BOUND:
                bad["ema"].append(n)
        # ZeRO-1 sharded per-parameter state: exact owner placement (optimizer AND EMA shards)
        present_opt = {pn for n, (_t, pn, _lf) in st.items() if cats[n] == "sharded" and n.startswith("opt") and pn}
        present_ema = {pn for n, (_t, pn, _lf) in st.items() if cats[n] == "sharded" and n.startswith("ema/") and pn}
        po: list[Any] = [None] * self.ws
        pe: list[Any] = [None] * self.ws
        dist.all_gather_object(po, sorted(present_opt))
        dist.all_gather_object(pe, sorted(present_ema))
        own_opt = ownership_check([set(x) for x in po], self.owner)
        own_ema = ownership_check([set(x) for x in pe], self.owners.ema)
        if pre_step:      # optimizer state is created lazily at the first step: placement is all that can be checked
            own_opt["owned_without_state_ignored_pre_step"] = True
        gated = {k: v for k, v in bad.items() if k not in ("buf_rank_local", "pre_step_scratch")}
        cnt: dict[str, int] = {}
        for c in cats.values():
            cnt[c] = cnt.get(c, 0) + 1
        own = {"opt": own_opt, "ema": own_ema,
               "pass": own_opt["pass"] and own_ema["pass"] and (self.ws == 1 or own_ema["n_sharded_state_params"] > 0)}
        return {"tag": tag, "pre_step": pre_step, "same_tensor_set": same_set, "n_tensors": len(st),
                "n_compared": len(common), "category_counts": cnt, "mismatch": {k: len(v) for k, v in bad.items()},
                "mismatch_examples": sum(gated.values(), [])[:8], "rank_local_examples": bad["buf_rank_local"][:4],
                "max_abs_diff": maxdiff, "n_nan": len(nan_t), "nan_examples": nan_t[:8], "ownership": own,
                "expert_zero1_bf16": bf_stats,
                "pass": bool(same_set and not any(gated.values()) and not nan_t and own["pass"])}

    # -- probe forward (functional parity of the restored state; no backward, state restored afterwards) -------
    @torch.no_grad()
    def _probe_batch(self) -> dict[str, Any]:
        B, T, S = self.plan.shape_b                    # the compiled T=16 training shape (no extra recompile)
        return make_batch("normal", B, T, S, rank=99, step=4242, dev=self.dev)

    def probe_digest(self) -> dict[str, Any]:
        from gb300_speedup_lab.walnut_h4k4_lab import g15_fast_stack_lifecycle_stress as G15
        from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13

        snap = T13._Snapshot(self.model)
        snapc = T13._Snapshot(self.crit)
        b = self._probe_batch()
        with torch.enable_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.model(b["frames"], b["prompt"], return_aux=True)
        res = {k: G15.tensor_digest(v.detach()) for k, v in sorted(out.items()) if isinstance(v, torch.Tensor)}
        del out
        snap.restore()
        snapc.restore()
        torch.cuda.synchronize()
        return res

    # -- inference-mode eval ------------------------------------------------------------------------------------
    def eval_inference(self) -> dict[str, Any]:
        from gb300_speedup_lab.walnut_h4k4_lab import g18_inference_mode_cache_fixes as g18c

        raw = self.model
        was = raw.training
        raw.eval()
        outs = {}
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i, (B, T, S) in enumerate(((2, 8, 512), (1, 16, 512))):
                b = make_batch("normal", B, T, S, rank=self.rank, step=10_000 + i, dev=self.dev)
                o = raw(b["frames"], b["prompt"])
                outs[f"{B}x{T}x{S}"] = {"keys": sorted(k for k, v in o.items() if isinstance(v, torch.Tensor)),
                                        "mask_finite": bool(torch.isfinite(o["mask_logits"].float()).all()),
                                        "pre_occ": "pre_occ_logits" in o}
                del o
        raw.train(was)
        torch.cuda.synchronize()
        leaks = scan_inference_leaks({"model": raw, "crit": self.crit, "opt": self.opt, "zclip": self.zc,
                                      "hook_state": self.hook_state, "ema": self.ema})
        g18_leaks = g18c.find_inference_mode_cache_leaks([raw, self.crit])
        # negative control: the scanner must flag a planted inference tensor in a module-level cache
        mod = sys.modules[__name__]
        with torch.inference_mode():
            mod._G21_NEG_CONTROL_CACHE = {"planted": torch.ones(2, device=self.dev)}
        neg = any("_G21_NEG_CONTROL_CACHE" in x for x in scan_inference_leaks({}, module_prefixes=(__name__,)))
        del mod._G21_NEG_CONTROL_CACHE
        return {"ran": True, "outputs": outs, "n_leaks": len(leaks), "leaks": leaks[:12], "g18c_leaks": g18_leaks[:12],
                "negative_control_detected": neg}

    # -- teardown -------------------------------------------------------------------------------------------------
    def teardown(self) -> dict[str, Any]:
        from gb300_speedup_lab.walnut_h4k4_lab import g15_fast_stack_lifecycle_stress as G15
        from gb300_speedup_lab.walnut_h4k4_lab import g18_inference_mode_cache_fixes as g18c
        from gb300_speedup_lab.walnut_h4k4_lab import g19_phase6_hygiene_and_manifest as g19

        fs = self.fs
        rep: dict[str, Any] = {"tag": self.tag}
        if self.data is not None:
            rep["data_stats"] = self.data.stats()
            self.data.close()
        self.h.uninstall()
        if self.h19 is not None:
            self.h19.uninstall()
        if self.h18c is not None:
            self.h18c.uninstall()
        if self.h20 is not None:
            self.h20.uninstall()
        rep["stacks_uninstalled"] = bool((not g19.g19_installed()) and (not g18c.g18_guards_installed())
                                         and not hasattr(self.model.mid_corr_block, "_pre_occ_last")
                                         and getattr(self.model.mid_corr_block, "vis_pre_head", None) is None)
        rep["state_dict_keys_restored"] = sorted(self.model.state_dict().keys()) == self.sd_keys_pre
        fp_after = fs.patch_surface_fingerprint(self.model)
        # G18-C / G19-B / fast stack: patch surface back to the post-base fingerprint (minus regional compile's own
        # edits); G20-A: its keys back to the PRE-head fingerprint
        res_k = sorted(set(G15.patch_residue(self.fp_a, fp_after, self.model)) - self.compile_keys - self.g20_keys)
        res_k += sorted(G15.patch_residue(self.fp_pre_head, {k: fp_after.get(k) for k in self.g20_keys}, self.model))
        rep["residue"], rep["residue_n"] = res_k[:40], len(res_k)
        rep["g20_keys_checked"] = len(self.g20_keys)
        proc_k = sorted(set(G15.patch_residue(self.fp_proc0, fs.patch_surface_fingerprint(None), None))
                        - self.compile_keys)
        rep["proc_residue"], rep["proc_residue_n"] = proc_k[:40], len(proc_k)
        rep["stack_state"] = fs.stack_state()
        rep["stacks_uninstalled"] = rep["stacks_uninstalled"] and rep["state_dict_keys_restored"] and \
            rep["stack_state"] == {"refs": {}, "installed": []}
        for a in ("ddp", "hook_state", "ema", "buf_shadow", "zc", "opt", "model", "crit", "gmoe", "params", "h",
                  "data", "pool", "sharding"):
            setattr(self, a, None)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return rep


def _iter_leaves(opt: Any) -> list[Any]:
    out, seen = [], set()

    def walk(x: Any, depth: int) -> None:
        if depth > 8 or id(x) in seen or isinstance(x, (torch.Tensor, nn.Module, type, types.ModuleType, str, bytes)):
            return
        seen.add(id(x))
        if _has_param_groups(x):
            out.append(x)
        if isinstance(x, dict):
            for v in x.values():
                walk(v, depth + 1)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v, depth + 1)
        elif hasattr(x, "__dict__"):
            for k, v in vars(x).items():
                if k not in ("state", "param_groups", "_model", "model"):
                    walk(v, depth + 1)

    walk(opt, 0)
    return out


def _short(x: Any) -> Any:
    try:
        s = json.dumps(x, default=str)
    except Exception:  # noqa: BLE001
        return str(x)[:400]
    return json.loads(s) if len(s) < 4000 else s[:4000]


# =============================================================================
# Fork save / load (train_vos `_save_fork_now` / `--resume-from-fork` helpers + G18-A fork_state)
# =============================================================================


def deep_state_digest(tr: Trainer4) -> dict[str, Any]:
    """Bit-exact digests of EVERY tensor the trainer holds (params, buffers, every optimizer internal reachable by
    attribute walk incl. flat super-bucket / OKLS dim-bucket / `stag_*` state, ZClip, EMA, plain module tensors,
    criterion tensors): the restored trainer must match the forked one here too, not only on the fork payload."""
    from gb300_speedup_lab.walnut_h4k4_lab import g15_fast_stack_lifecycle_stress as G15

    st = {k: t for k, (t, _pn, _lf) in tr.named_state().items()}
    st.update(module_tensor_state(tr.model, "mod"))
    st.update(module_tensor_state(tr.crit, "critmod"))
    return G15.digest_state(st)                      # nothing excluded (no scratch / stag_* / amax carve-outs)


def module_tensor_state(root: nn.Module, prefix: str) -> dict[str, torch.Tensor]:
    """Every NON-parameter, NON-buffer tensor held in a submodule's `__dict__` (or one container level below):
    state that neither `state_dict()` nor `named_buffers()` sees (e.g. delayed-scaling histories, rings stored as plain
    attributes, cached seeds)."""
    out: dict[str, torch.Tensor] = {}
    seen = {id(t) for t in root.parameters()} | {id(t) for t in root.buffers()}
    for mn, m in root.named_modules():
        for k, v in list(vars(m).items()):
            if k in ("_parameters", "_buffers", "_modules"):
                continue
            items = [(k, v)]
            if isinstance(v, dict):
                items = [(f"{k}[{str(kk)[:40]}]", vv) for kk, vv in list(v.items())]
            elif isinstance(v, (list, tuple)):
                items = [(f"{k}[{i}]", vv) for i, vv in enumerate(v)]
            for kk, t in items:
                if isinstance(t, torch.Tensor) and t.is_cuda and id(t) not in seen:
                    seen.add(id(t))
                    out[f"{prefix}/{mn}.{kk}"] = t.detach()
    return out


def deep_compare(ref: dict[str, Any], cur: dict[str, Any]) -> dict[str, Any]:
    """`compare_digests` + the full mismatch / missing name lists (capped at 400) for the deep state."""
    from gb300_speedup_lab.walnut_h4k4_lab import g15_fast_stack_lifecycle_stress as G15

    r = G15.compare_digests(ref, cur)
    bad = sorted(k for k in ref.keys() & cur.keys() if ref[k] != cur[k])
    r["mismatch_all"] = bad[:1500]
    r["mismatch_by_prefix"] = {}
    for k in bad:
        pfx = k.split("/")[0] if not k.startswith("opt") else k.split("/")[0].split(".")[0] + "." + \
            (k.split(".")[1] if "." in k else "")
        r["mismatch_by_prefix"][pfx] = r["mismatch_by_prefix"].get(pfx, 0) + 1
    r["missing_all"] = sorted(ref.keys() - cur.keys())[:400]
    return r


def _lovasz_owners(crit: Any) -> list[tuple[str, Any]]:
    """Every object in the criterion carrying the per-call Lovasz tie-break seed (`VOSLossQ4._py_lov_seed` + the
    `_buf_lov_seed` device mirror), stable names."""
    out, seen = [], set()

    def walk(x: Any, path: str, depth: int) -> None:
        if depth > 3 or id(x) in seen or x is None or isinstance(x, (torch.Tensor, str, bytes, int, float, bool)):
            return
        seen.add(id(x))
        if hasattr(x, "_py_lov_seed") and hasattr(x, "_buf_lov_seed"):
            out.append((path, x))
        if isinstance(x, nn.Module):
            for n, m in x.named_children():
                walk(m, f"{path}.{n}", depth + 1)
        for k, v in list(vars(x).items()) if hasattr(x, "__dict__") else []:
            if not isinstance(v, nn.Module) and hasattr(v, "__dict__") and not isinstance(v, (type, types.ModuleType)):
                walk(v, f"{path}.{k}", depth + 1)

    walk(crit, "crit", 0)
    return out


def crit_fork_state(crit: Any) -> dict[str, dict[str, Any]]:
    """Criterion state the train_vos fork does NOT carry (upstream gap found by G21-B): the Lovasz seed advances by
    one per training call and seeds the Lovasz gradient's random tie-break (`u_rng` / `u_tie` in the fused Q4
    kernels), so a resume that restarts it at its init value changes every later Lovasz gradient while the first
    resumed loss is still bit-identical."""
    return {p: {"py": int(o._py_lov_seed), "buf": o._buf_lov_seed.detach().to("cpu", copy=True)}
            for p, o in _lovasz_owners(crit)}


def load_crit_fork_state(crit: Any, st: dict[str, dict[str, Any]] | None) -> int:
    n = 0
    for p, o in _lovasz_owners(crit):
        if st and p in st:
            o._py_lov_seed = int(st[p]["py"])
            o._buf_lov_seed.copy_(st[p]["buf"].to(o._buf_lov_seed.device))
            n += 1
    return n


def collect_named_scalars(root: Any, prefix: str = "opt", max_depth: int = 10) -> dict[str, Any]:
    """Python scalar state (int / float / bool / str / None-able enums) reachable from an optimizer (or any object)
    by attribute / dict / list walk: step counters, refresh cursors, flags that no tensor digest can see.
    Address-like values (names with ptr / addr / handle / id, or ints >= 2**40) are skipped."""
    out: dict[str, Any] = {}
    seen: set[int] = set()

    def walk(x: Any, path: str, depth: int) -> None:
        if depth > max_depth or id(x) in seen:
            return
        if isinstance(x, bool) or (isinstance(x, (int, float)) and not isinstance(x, bool)):
            low = path.lower()
            if any(m in low for m in ("ptr", "addr", "handle", "_id", "stream", "event", "time", "_ms")):
                return
            if isinstance(x, int) and abs(x) >= 2 ** 40:
                return
            out[path] = x
            return
        if isinstance(x, (str, bytes, torch.Tensor, nn.Module, type, types.FunctionType, types.MethodType,
                          types.ModuleType, torch.dtype, torch.device)) or x is None:
            return
        seen.add(id(x))
        if isinstance(x, dict):
            for k, v in list(x.items()):
                walk(v, f"{path}/{str(k)[:48]}", depth + 1)
        elif isinstance(x, (list, tuple)):
            if len(x) > 4096:
                return
            for i, v in enumerate(x):
                walk(v, f"{path}/{i}", depth + 1)
        elif hasattr(x, "__dict__"):
            for k, v in list(vars(x).items()):
                if k in ("param_groups_ref", "_model", "model", "state"):
                    continue
                walk(v, f"{path}.{k}", depth + 1)

    walk(root, prefix, 0)
    return out


def scalar_diff(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    keys = sorted(a.keys() & b.keys())
    bad = [[k, a[k], b[k]] for k in keys if a[k] != b[k] and not (isinstance(a[k], float) and a[k] != a[k]
                                                                  and b[k] != b[k])]
    return {"n_compared": len(keys), "n_mismatch": len(bad), "mismatch": bad[:200],
            "only_ref": sorted(a.keys() - b.keys())[:80], "only_cur": sorted(b.keys() - a.keys())[:80]}


def _opt_internal_tensors(tr: Trainer4) -> dict[str, torch.Tensor]:
    """Every optimizer tensor that is NOT per-parameter `state[p]` (plan / bucket / sketch internals), by the audited
    `collect_train_state` path names (pointer / address tables excluded)."""
    return {k: t for k, (t, pn, _lf) in collect_named_state(tr.model, tr.opt, tr.zc).items()
            if k.startswith("opt") and pn is None}


def _resolve_dict(root: Any, path: str) -> dict | None:
    """Resolve an `opt...` collector path prefix (`.attr` / `/key` segments) to a live dict in `root`."""
    toks = re.findall(r"[./][^./]+", path[len("opt"):])
    cur = root
    for tk in toks:
        sep, key = tk[0], tk[1:]
        if sep == ".":
            cur = getattr(cur, key, None)
        elif isinstance(cur, dict):
            cand = [k for k in cur if str(k) == key]
            cur = cur[cand[0]] if cand else None
        elif isinstance(cur, (list, tuple)) and key.isdigit() and int(key) < len(cur):
            cur = cur[int(key)]
        else:
            cur = None
        if cur is None:
            return None
    return cur if isinstance(cur, dict) else None


def restore_opt_internals(tr: Trainer4, saved: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Harness deep fork (G21-B finding 3): copy back, IN PLACE, every optimizer-internal tensor whose value differs
    from the forked trainer's (same name / shape / dtype), and recreate lazily-created per-device dict entries
    (`OKLSOptimizer._refresh_reject_counts`). The restored-name list is exactly what the upstream optimizer
    `state_dict()` payloads do not carry."""
    cur = _opt_internal_tensors(tr)
    restored, shape_mismatch, created, missing = [], [], [], []
    with torch.no_grad():
        for k, v in saved.items():
            t = cur.get(k)
            if t is None:
                parent, _, key = k.rpartition("/")
                d = _resolve_dict(tr.opt, parent) if parent else None
                if d is not None and key.startswith("cuda") and not any(str(kk) == key for kk in d):
                    d[torch.device(key)] = v.to(tr.dev).clone()
                    created.append(k)
                else:
                    missing.append(k)
                continue
            if tuple(t.shape) != tuple(v.shape) or t.dtype != v.dtype:
                shape_mismatch.append(k)
                continue
            vv = v.to(t.device)
            if not torch.equal(_bitview(t), _bitview(vv)):
                t.copy_(vv)
                restored.append(k)
    torch.cuda.synchronize()
    return {"n_saved": len(saved), "n_restored": len(restored), "restored": restored[:400],
            "restored_by_leaf_attr": _group_names(restored), "created": created, "missing_not_restorable": missing[:60],
            "n_missing_not_restorable": len(missing), "shape_mismatch": shape_mismatch[:20]}


def _group_names(names: Sequence[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for n in names:
        k = re.sub(r"/\d+", "/#", n)
        k = re.sub(r"\(torch\.[^)]*\)\)", "(...)", k)
        k = k.rsplit(".", 1)[-1] if "." in k else k
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items(), key=lambda x: -x[1]))


def expert_sync_path(name: str, nonowned_experts: set[str]) -> bool:
    """Finding 5 (ZeRO-1 only): the GMoE expert BF16 sync path -- `gmoe_expert_sharding` send / recv staging and the
    NON-owned expert params (+ their replicated EMA shadows) on this rank."""
    if name.startswith("opt.aux_opt.gmoe_expert_sharding."):
        return True
    if name.startswith("param/"):
        return name[len("param/"):] in nonowned_experts
    if name.startswith("ema/"):
        return name.rsplit("/", 1)[-1] in nonowned_experts
    return False


def save_fork(tr: Trainer4, fork_dir: Path, step: int) -> dict[str, Any]:
    import torch.distributed as dist

    from gb300_speedup_lab.walnut_h4k4_lab import g15_fast_stack_lifecycle_stress as G15
    from second_opt.vos import train_vos as tv

    torch.cuda.synchronize()
    if tr.sharding is not None and int(getattr(tr.sharding, "world_size", 1)) > 1 and hasattr(tr.sharding,
                                                                                               "sync_parameters"):
        try:                                        # train_vos `_save_fork_now`: exact-FP32 param sync first
            tr.sharding.sync_parameters(comm_dtype=torch.float32)
        except TypeError:
            tr.sharding.sync_parameters()
        torch.cuda.synchronize()
    fork_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    meta = {"format_version": tv._FORK_FORMAT_VERSION, "fork_step": int(step), "fork_total_steps": tr.plan.total,
            "fork_progress": tr.plan.progress(step + 1), "world_size": int(tr.ws), "seed": 0,
            "data_calls": tr.data.calls if tr.data is not None else 0}
    if tr.rank == 0:
        torch.save({"meta": meta, "model_state_dict": tv._to_cpu_tree(tr.fs._unwrap(tr.model).state_dict())},
                   fork_dir / "model.pt")
    torch.save({"rank": tr.rank, "world_size": tr.ws, "fork_step": int(step),
                "optimizer": tv._optimizer_fork_state(tr.opt), "ema": tv._ema_fork_state(tr.ema),
                "g18a_zclip": tr.zc.fork_state(), "rng": tv._rng_fork_state(tr.dev),
                "s15_state": tv._s15_fork_state(tr.model), "nvfp4_state": tv._nvfp4_fork_state(tr.model),
                "prev_stage": list(tr.prev_stage) if tr.prev_stage else None,
                "crit_lovasz": crit_fork_state(tr.crit)},
               fork_dir / f"rank{tr.rank}.pt")
    torch.save({k: v.detach().to("cpu", copy=True) for k, v in _opt_internal_tensors(tr).items()},
               fork_dir / f"rank{tr.rank}_opt_internals.pt")
    dist.barrier()
    G15._bcast_file(fork_dir / "model.pt", tr.rank, tr.dev)
    dist.barrier()
    return {"fork_dir": str(fork_dir), "meta": meta,
            "bytes": {p.name: p.stat().st_size for p in sorted(fork_dir.glob("*.pt"))}}


def load_fork(tr: Trainer4, fork_dir: Path, *, skip_optimizer: bool = False, skip_crit: bool = False,
              deep_opt: bool = True) -> dict[str, Any]:
    from second_opt.vos import train_vos as tv

    blob = torch.load(fork_dir / "model.pt", map_location="cpu", weights_only=True)
    tr.fs._unwrap(tr.model).load_state_dict(blob["model_state_dict"], strict=True)
    meta = dict(blob["meta"])
    del blob
    rb = torch.load(fork_dir / f"rank{tr.rank}.pt", map_location=tr.dev, weights_only=True)
    opt_loaded, opt_fresh = ([], ["<skipped: negative control>"]) if skip_optimizer else \
        tv._load_optimizer_fork_state(tr.opt, rb.get("optimizer") or {})
    n_ema = tv._load_ema_fork_state(tr.ema, rb.get("ema"))
    tr.zc.load_fork_state(rb["g18a_zclip"])
    s15 = tv._load_s15_fork_state(tr.model, rb.get("s15_state"))
    nv = tv._load_nvfp4_fork_state(tr.model, rb.get("nvfp4_state"))
    rng = tv._load_rng_fork_state(rb.get("rng"), tr.dev)
    tr.prev_stage = tuple(rb["prev_stage"]) if rb.get("prev_stage") else None
    n_crit = 0 if skip_crit else load_crit_fork_state(tr.crit, rb.get("crit_lovasz"))
    del rb
    deep = None
    if deep_opt and not skip_optimizer:
        deep = restore_opt_internals(tr, torch.load(fork_dir / f"rank{tr.rank}_opt_internals.pt", map_location="cpu",
                                                    weights_only=True))
    if tr.data is not None:
        tr.data.skip_to(int(meta.get("data_calls", 0)))
    return {"meta": meta, "opt_loaded": opt_loaded, "opt_fresh": opt_fresh, "ema_tensors_loaded": int(n_ema),
            "s15_restored": bool(s15), "nvfp4_restored": bool(nv), "rng_restored": bool(rng),
            "crit_lovasz_restored": n_crit, "opt_internals": deep,
            "data_calls_restored": tr.data.calls if tr.data is not None else None}


# =============================================================================
# Orchestrator
# =============================================================================


def files_sha256() -> dict[str, str]:
    return {n: hashlib.sha256((LAB / n).read_bytes()).hexdigest() for n in STACK_FILES + OWN_FILES
            if (LAB / n).exists()}


def _init_dist() -> tuple[int, int, torch.device]:
    import torch.distributed as dist

    if "RANK" not in os.environ:                       # single-process pilot (world size 1)
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(sk.getsockname()[1]), RANK="0",
                              WORLD_SIZE="1", LOCAL_RANK="0")
    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    return rank, ws, torch.device("cuda", torch.cuda.current_device())


def run_lifecycle(a: argparse.Namespace) -> dict[str, Any]:
    import torch.distributed as dist
    import torch._dynamo.utils as du

    from gb300_speedup_lab.walnut_h4k4_lab import g15_fast_stack_lifecycle_stress as G15

    rank, ws, dev = _init_dist()
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    from second_opt.vos import train_vos as _tv  # noqa: F401  (imported before any fingerprint)

    plan = Plan(n_a=a.n_a, n_post_eval=a.n_post_eval, n_b=a.n_b, n_cont=a.n_cont, world=ws)
    specs = plan.steps()
    run_id = a.run_id or time.strftime("%Y%m%dT%H%M%S")
    res: dict[str, Any] = {"rank": rank, "world_size": ws, "host": socket.gethostname(), "run_id": run_id,
                           "plan": {"n_a": plan.n_a, "n_post_eval": plan.n_post_eval, "n_b": plan.n_b,
                                    "n_cont": plan.n_cont, "shape_a": plan.shape_a, "shape_b": plan.shape_b,
                                    "total": plan.total, "fork_step": plan.fork_step},
                           "compiled": "regional fullgraph" if not a.no_compile else "eager (pilot)",
                           "okls_opts": dict(OKLS_OPTS),
                           "files_sha256": files_sha256(), "boundaries": [], "setups": [], "teardowns": [],
                           "losses": [], "fatal": None}
    t_wall = time.time()
    tr: Trainer4 | None = None
    du.counters["graph_break"].clear()
    data_root = CACHE / f"shards_{run_id}"
    fork_dir = CACHE / f"fork_{run_id}"

    def boundary(tag: str, pre_step: bool = False) -> dict[str, Any]:
        r = tr.cross_rank_check(tag, pre_step=pre_step)  # type: ignore[union-attr]
        res["boundaries"].append(r)
        if rank == 0:
            print(f"[g21b] boundary {tag}: pass={r['pass']} mismatch={r['mismatch']} own={r['ownership']['pass']}",
                  flush=True)
        return r

    def run_specs(trn: Trainer4, ss: Sequence[StepSpec], label: str) -> list[float]:
        losses = []
        for sp in ss:
            stage = (sp.shape[0], sp.shape[1], sp.shape[2])
            if stage != trn.prev_stage:
                res.setdefault("stage_switches", []).append(
                    {"at_step": sp.step, "label": label, **_short(trn.stage_switch(stage, plan.progress(sp.step)))})
            lv, info = trn.train_step(sp)
            losses.append(lv)
            res["losses"].append([label, sp.step, "x".join(map(str, sp.shape)), info["kind"], lv, info.get("vis_den"),
                                  info.get("vis_den_eff"), info["path"], info["hook_buckets"],
                                  info["opt_cg_captures"]])
            if rank == 0:
                print(f"[g21b] {label} step {sp.step} {info['kind']} {sp.shape} loss {lv:.4f} path {info['path']}",
                      flush=True)
        return losses

    try:
        tr = Trainer4(dev, rank, ws, plan, compile_regions=not a.no_compile, data_root=data_root, tag="A")
        res["setups"].append(tr.setup_report())
        boundary("after_setup", pre_step=True)
        a_specs = [s for s in specs if s.phase == "A"]
        run_specs(tr, a_specs, "A")
        boundary("stage_A")
        res["eval"] = tr.eval_inference()
        dist.barrier()
        pe = [s for s in specs if s.phase == "A_post_eval"]
        run_specs(tr, pe, "A_post_eval")
        res["eval"]["post_eval_steps"] = len(pe)
        boundary("after_eval_resume")
        b_specs = [s for s in specs if s.phase == "B"]
        zsteps_a = [int(tr.zc.muon._step), int(tr.zc.adamw._step)]
        sw0 = len(res.get("stage_switches", []))
        run_specs(tr, b_specs, "B")
        sw = res.get("stage_switches", [])[sw0:]
        res["progres"] = {"reset_stats": bool(sw and sw[0].get("reset_stats")), "t16_steps": len(b_specs),
                          "switch": sw[0] if sw else None,
                          "zclip_steps_before_switch": zsteps_a,
                          "zclip_steps_after_B": [int(tr.zc.muon._step), int(tr.zc.adamw._step)]}
        boundary("stage_B_T16")
        res["fork"] = {"save": save_fork(tr, fork_dir, plan.fork_step)}
        saved = G15.digest_state(tr.fork_state())
        deep_a = deep_state_digest(tr)
        probe_a = tr.probe_digest()
        c_specs = [s for s in specs if s.phase == "cont"]
        tr.capture_grads = True
        ref_losses = run_specs(tr, c_specs[:1], "cont_ref")
        deep1_a = deep_state_digest(tr)                 # after the first continuation step (divergence locator)
        scal1_a = {**collect_named_scalars(tr.opt, "opt"), **collect_named_scalars(tr.zc, "zclip"),
                   **collect_named_scalars(tr.model, "model", 4), **collect_named_scalars(tr.crit, "crit", 4)}
        grads1_a = tr.captured
        slots1_a = (getattr(tr, "captured_slots", None), getattr(tr, "captured_zc_pre", None),
                    getattr(tr, "captured_hook", None))
        ref_losses += run_specs(tr, c_specs[1:], "cont_ref")
        boundary("cont_ref")
        ref_after = G15.digest_state({k: v for k, v in tr.fork_state().items()})
        res["data"] = {**tr.data.stats(), "budget": tr.data.budget_check()} if tr.data is not None else {}
        res["freeze"] = {"resolved": tr.freeze_sched.resolved, "log": tr.freeze_log}
        hook_a, fb_a = tr.hook_steps, tr.fallback_steps
        res["teardowns"].append(tr.teardown())
        tr = None
        gc.collect()
        torch.cuda.empty_cache()
        torch._dynamo.reset()                          # fresh-process equivalent for the rebuilt model
        hook_n, fb_n = hook_a, fb_a

        def resume_arm(tag: str, *, skip_optimizer: bool = False, skip_crit: bool = False, warmup: bool = True,
                       deep_opt: bool = True) -> tuple[list[float], dict[str, Any]]:
            """Fresh rebuild on every rank -> `load_fork` -> round trip + probe -> continuation -> teardown."""
            nonlocal tr, hook_n, fb_n
            gc.collect()
            torch.cuda.empty_cache()
            torch._dynamo.reset()                      # fresh-process equivalent for the rebuilt model
            tr = Trainer4(dev, rank, ws, plan, compile_regions=not a.no_compile, data_root=data_root, tag=tag)
            res["setups"].append(tr.setup_report())
            arm: dict[str, Any] = {"load": load_fork(tr, fork_dir, skip_optimizer=skip_optimizer, skip_crit=skip_crit,
                                                     deep_opt=deep_opt)}
            gated = not (skip_optimizer or skip_crit or not warmup or not deep_opt)
            arm["roundtrip"] = G15.compare_digests(saved, G15.digest_state(tr.fork_state()))
            arm["deep_roundtrip"] = deep_compare(deep_a, deep_state_digest(tr))
            probe = tr.probe_digest()
            arm["probe_bitwise_equal"] = probe_a == probe
            arm["probe_n_outputs"] = len(probe_a)
            arm["probe_mismatch"] = sorted(k for k in probe_a if probe_a.get(k) != probe.get(k))[:8]
            if warmup:
                deep_pre = deep_state_digest(tr)
                arm["ddp_warmup"] = tr.ddp_warmup()
                arm["ddp_warmup"]["state_neutral"] = deep_compare(deep_pre, deep_state_digest(tr))
            if gated:
                boundary(f"after_reload_{tag}", pre_step=True)
            tr.capture_grads = True
            losses = run_specs(tr, c_specs[:1], f"cont_{tag}")
            arm["deep_after_step1_vs_ref"] = deep_compare(deep1_a, deep_state_digest(tr))
            nonowned = {n for n, r_ in tr.owners.bf16_synced.items() if r_ != rank}
            arm["deep_after_step1_upstream_expert_sync"] = [
                n for n in arm["deep_after_step1_vs_ref"]["mismatch_all"] if expert_sync_path(n, nonowned)]
            arm["deep_after_step1_unexplained"] = [
                n for n in arm["deep_after_step1_vs_ref"]["mismatch_all"] if not expert_sync_path(n, nonowned)]
            arm["scalars_after_step1_vs_ref"] = scalar_diff(scal1_a, {
                **collect_named_scalars(tr.opt, "opt"), **collect_named_scalars(tr.zc, "zclip"),
                **collect_named_scalars(tr.model, "model", 4), **collect_named_scalars(tr.crit, "crit", 4)})
            arm["grads_step1_vs_ref"] = deep_compare(grads1_a, tr.captured)
            sa, za, ha = slots1_a
            sb_, zb, hb = (getattr(tr, "captured_slots", None), getattr(tr, "captured_zc_pre", None),
                           getattr(tr, "captured_hook", None))
            if sa is not None and sb_ is not None:
                diff = {side: [[i, j, sa[side][i][j], sb_[side][i][j]] for i in range(len(sa[side]))
                               for j in range(len(sa[side][i])) if sa[side][i][j] != sb_[side][i][j]][:40]
                        for side in ("muon", "adamw")}
                arm["hook_slots_step1_vs_ref"] = {"diff": diff, "zc_pre_equal": za == zb, "zc_pre_ref": za,
                                                  "zc_pre_cur": zb, "hook_ref": ha, "hook_cur": hb,
                                                  "nonzero_slots_ref": {s_: sum(1 for r_ in sa[s_] for v in r_ if v)
                                                                        for s_ in sa}}
            losses += run_specs(tr, c_specs[1:], f"cont_{tag}")
            if gated:
                boundary(f"cont_{tag}")
                arm["state_vs_ref_informational"] = G15.compare_digests(ref_after, G15.digest_state(tr.fork_state()))
                res["freeze"]["log"] += tr.freeze_log
                hook_n += tr.hook_steps
                fb_n += tr.fallback_steps
            arm["losses"] = losses
            res["teardowns"].append(tr.teardown())
            tr = None
            return losses, arm

        res_losses, arm_b = resume_arm("resume")
        res["fork"].update(arm_b)                      # load / roundtrip / probe_* of the gated resumed run
        res["fork"]["ref_losses"] = ref_losses
        res["fork"]["resume_losses"] = res_losses
        # control 1 (noise floor): a SECOND exact resume from the same fork -> pure fwd+bwd nondeterminism
        rep_losses, arm_c = resume_arm("replay")
        res["fork"]["replay"] = {k: v for k, v in arm_c.items() if k != "state_vs_ref_informational"}
        # control 2 (discrimination): a deliberately BROKEN resume (optimizer state not restored: fresh moments)
        brk_losses, arm_d = resume_arm("broken_fresh_opt", skip_optimizer=True)
        res["fork"]["broken"] = {k: v for k, v in arm_d.items() if k in ("losses", "load")}
        # informational: upstream optimizer payload only (no harness optimizer-internals restore) -> finding 3
        uo_losses, arm_uo = resume_arm("no_opt_internals", deep_opt=False)
        res["fork"]["no_opt_internals"] = {
            "losses": uo_losses, "delta_vs_ref": loss_dev(ref_losses, uo_losses),
            "bitwise_leading_steps": bitwise_leading(ref_losses, uo_losses),
            "deep_after_step1_vs_ref": {k: arm_uo.get("deep_after_step1_vs_ref", {}).get(k)
                                        for k in ("n_mismatch", "mismatch_all")}}
        # informational: full payload but NO DDP warm-up (first resumed step = the fresh DDP's first iteration)
        nw_losses, arm_nw = resume_arm("no_ddp_warmup", skip_crit=False, warmup=False)
        res["fork"]["no_ddp_warmup"] = {
            "losses": nw_losses, "delta_vs_ref": loss_dev(ref_losses, nw_losses),
            "bitwise_leading_steps": bitwise_leading(ref_losses, nw_losses),
            "grads_step1_vs_ref": {k: arm_nw.get("grads_step1_vs_ref", {}).get(k) for k in ("n_compared", "n_mismatch",
                                                                                           "mismatch_all")},
            "deep_after_step1_vs_ref_n_mismatch": arm_nw.get("deep_after_step1_vs_ref", {}).get("n_mismatch")}
        # informational: exactly the upstream train_vos fork payload (no criterion Lovasz seed) -> quantifies the gap
        gap_losses, arm_g = resume_arm("upstream_payload_no_crit_seed", skip_crit=True)
        res["fork"]["upstream_gap_no_crit_seed"] = {
            "losses": gap_losses, "delta_vs_ref": loss_dev(ref_losses, gap_losses),
            "bitwise_leading_steps": bitwise_leading(ref_losses, gap_losses),
            "deep_after_step1_vs_ref_n_mismatch": arm_g.get("deep_after_step1_vs_ref", {}).get("n_mismatch")}
        res["fork"].update(resume_metrics(ref_losses, res_losses, rep_losses, brk_losses))
        res["fork"]["resume_bitwise_leading_steps"] = bitwise_leading(ref_losses, res_losses)
        res["fork"]["replay_bitwise_leading_steps"] = bitwise_leading(res_losses, rep_losses)
        res["hook_steps"] = hook_n
        res["fallback_steps"] = fb_n
    except BaseException as e:  # noqa: BLE001
        import traceback

        res["fatal"] = repr(e)[:600]
        res["traceback"] = traceback.format_exc()[-4000:]
    res["graph_breaks"] = int(sum(du.counters["graph_break"].values()))
    lv = [r[4] for r in res["losses"]]
    res["nonfinite_losses"] = sum(1 for x in lv if not math.isfinite(x))
    fl = res.get("freeze", {}).get("log", [])
    res.setdefault("freeze", {})["mismatch_steps"] = freeze_log_mismatches(fl)
    res["freeze"]["legacy_would_freeze_but_auto_trains"] = [r[0] for r in fl if r[2] and not r[3]]
    res["freeze"]["frozen_steps"] = [r[0] for r in fl if r[3]]
    res["wall_s"] = round(time.time() - t_wall, 1)
    res["gate"] = gate_rank(res)
    gathered: list[Any] = [None] * ws
    try:
        dist.all_gather_object(gathered, res)
    except Exception:  # noqa: BLE001 - after a crash the collective state may be broken
        gathered = [res]
    if tr is not None:
        for hname in ("h", "h20", "h19", "h18c"):
            try:
                hh = getattr(tr, hname, None)
                if hh is not None:
                    hh.uninstall()
            except Exception:  # noqa: BLE001
                pass
    out = {"ranks": gathered, "global": gate_global(gathered)}
    if rank == 0:
        print("G21B_LIFECYCLE " + json.dumps(_jsonable(out)), flush=True)
    import shutil                                     # AGENTS.md Rule 3/4 disk hygiene: ~20-35 GB fork per run

    for d in (fork_dir, data_root):
        shutil.rmtree(d, ignore_errors=True)
    try:
        dist.barrier()
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        pass
    return out


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return repr(x)
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


# =============================================================================
# Combined sm_103a PTX audit (fresh Triton caches: composed 4-stack vs stock fast-stack run)
# =============================================================================


def run_ptx_arm(a: argparse.Namespace) -> dict[str, Any]:
    """Compile + run every graph the lifecycle compiles (T=8 + T=16 train steps, inference-mode eval) with the 4
    stacks on (`composed`) or off (`stock`: same fast stack / optimizer / coupled ZClip), into a fresh Triton cache."""
    import torch.distributed as dist

    rank, ws, dev = _init_dist()
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    plan = Plan(n_a=2, n_post_eval=0, n_b=2, n_cont=0, world=ws)
    stacks = a.arm == "composed"
    tr = Trainer4(dev, rank, ws, plan, compile_regions=True, stacks=stacks, data_root=CACHE / "shards_ptx", tag=a.arm)
    out = {"arm": a.arm, "tri": os.environ.get("TRITON_CACHE_DIR"), "losses": []}
    for sp in plan.steps():
        if (sp.shape[0], sp.shape[1], sp.shape[2]) != tr.prev_stage:
            tr.stage_switch((sp.shape[0], sp.shape[1], sp.shape[2]), plan.progress(sp.step))
        out["losses"].append(tr.train_step(sp)[0])
    out["eval_leaks"] = tr.eval_inference()["n_leaks"]     # both arms compile the inference-mode eval graphs
    out["teardown"] = tr.teardown()
    print("G21B_PTXRUN " + json.dumps(_jsonable(out)), flush=True)
    dist.destroy_process_group()
    return out


def barrier_findings_waived(ptx: str) -> tuple[int, int]:
    """(findings, findings whose branch target block is an abort path: `__assertfail` / `trap` -- the audited waived
    class: the branch is only taken when the kernel is about to abort, so no live thread waits at the barrier)."""
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import scan

    lines = [ln.strip() for ln in ptx.splitlines()]
    label_idx = {ln.split("//")[0].strip()[:-1]: i for i, ln in enumerate(lines)
                 if ln.split("//")[0].strip().endswith(":") and ln.startswith("$L__")}
    found = scan(ptx)
    waived = 0
    for _i, body, _bars in found:
        lab = body.rsplit(None, 1)[-1].rstrip(";")
        j = label_idx.get(lab)
        if j is None:
            continue
        blk = []
        for ln in lines[j + 1:j + 64]:
            blk.append(ln)
            if re.match(r"^\s*(bra(?:\.uni)?\s+\$L__\w+;|ret;|exit;)", ln.split("//")[0]) or ln.split("//")[0].strip().endswith(":"):
                break
        if any("__assertfail" in x or re.search(r"\btrap;", x) for x in blk):
            waived += 1
    return len(found), waived


def ptx_diff(base_dir: str, head_dir: str, out: str | None = None) -> dict[str, Any]:
    """New kernels (Triton cache hash dirs only in the composed run): ptxas -O3 AND -lineinfo --regAllocOptLevel=2
    (worst regs / stack / spill stores / spill loads), float atomics, divergent-barrier findings (+ abort-path waiver
    and same-stem baseline family match). Also every spilling kernel of the composed run must pre-exist in the stock
    run (same hash)."""
    import glob

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats

    def kernels(d: str) -> dict[str, str]:
        return {os.path.basename(os.path.dirname(p)): p for p in glob.glob(os.path.join(d, "**", "*.ptx"),
                                                                            recursive=True)}

    fa_re = re.compile(r"\batom\.[^\n;]*\.f(16|32|64)\b|\bred\.[^\n;]*\.f(16|32|64)\b")
    stem = lambda k: re.sub(r"_\d+$", "", k)  # noqa: E731
    kb, kh = kernels(base_dir), kernels(head_dir)
    new = sorted(set(kh) - set(kb))
    rows = []
    for h in new:
        p = kh[h]
        txt = open(p).read()
        regs, stack, st, ld = ptxas_stats(p)
        nb, nw = barrier_findings_waived(txt)
        rows.append({"hash": h, "kernel": os.path.basename(p)[:-4], "regs": regs, "stack": stack, "spill_st": st,
                     "spill_ld": ld, "float_atomics": len(fa_re.findall(txt)), "barrier_findings": nb,
                     "barrier_findings_abort_path": nw})
    base_by_stem: dict[str, list[str]] = {}
    for h, p in kb.items():
        base_by_stem.setdefault(stem(os.path.basename(p)[:-4]), []).append(p)
    def toks(k: str) -> set[str]:
        return set(stem(k).split("_"))

    base_prof: dict[str, tuple[int, int]] = {}
    for r in rows:
        if not (r["float_atomics"] or r["barrier_findings"]):
            continue
        r["baseline_same_stem_same_findings"] = None
        for p in base_by_stem.get(stem(r["kernel"]), []):
            txt = open(p).read()
            if len(fa_re.findall(txt)) == r["float_atomics"] and barrier_findings_waived(txt)[0] == r["barrier_findings"]:
                r["baseline_same_stem_same_findings"] = os.path.basename(p)[:-4]
                break
        if r["baseline_same_stem_same_findings"] is None:
            # re-fused sibling (Triton truncates long fused names, so the stem differs): same kernel kind, fused-op
            # token Jaccard >= 0.7 (e.g. a `nan_to_num` anchor backward fused in), identical float-atomic and barrier-finding
            # counts
            kind, kt, best = r["kernel"].split("_")[1], toks(r["kernel"]), None
            for h, p in kb.items():
                kk = os.path.basename(p)[:-4]
                if kk.split("_")[1] != kind:
                    continue
                bt = toks(kk)
                jac = len(kt & bt) / max(1, len(kt | bt))
                if jac < 0.7 or (best is not None and jac <= best[1]):
                    continue
                if h not in base_prof:
                    txt = open(p).read()
                    base_prof[h] = (len(fa_re.findall(txt)), barrier_findings_waived(txt)[0])
                if base_prof[h] == (r["float_atomics"], r["barrier_findings"]):
                    best = (kk, round(jac, 3))
            r["baseline_refused_sibling_same_findings"] = best
    spill_head = sorted(h for h, p in kh.items() if any(ptxas_stats(p)[1:]))
    res = {"n_base_kernels": len(kb), "n_head_kernels": len(kh), "n_new_kernels": len(new), "rows": rows,
           "new_with_spills": [r["kernel"] for r in rows if r["stack"] or r["spill_st"] or r["spill_ld"]],
           "new_with_float_atomics": [r["kernel"] for r in rows if r["float_atomics"]],
           "new_with_barrier_findings": [r["kernel"] for r in rows if r["barrier_findings"]],
           "new_barrier_findings_total": sum(r["barrier_findings"] for r in rows),
           "new_barrier_findings_abort_path": sum(r["barrier_findings_abort_path"] for r in rows),
           "new_flagged_without_baseline_family": [r["kernel"] for r in rows if (r["float_atomics"] or
                                                   r["barrier_findings"]) and not r.get("baseline_same_stem_same_findings")
                                                   and not r.get("baseline_refused_sibling_same_findings")],
           "max_regs_new": max((r["regs"] for r in rows), default=0),
           "composed_spilling_kernels": len(spill_head),
           "composed_spilling_kernels_not_in_stock": [h for h in spill_head if h not in kb]}
    res["pass"] = bool(not res["new_with_spills"] and not res["composed_spilling_kernels_not_in_stock"])
    if out:
        Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))
    return res


# =============================================================================
# CLI
# =============================================================================


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", default="lifecycle", choices=["lifecycle", "ptx_run", "ptx_diff", "worktree_gate"])
    ap.add_argument("--n-a", type=int, default=12)
    ap.add_argument("--n-post-eval", type=int, default=2)
    ap.add_argument("--n-b", type=int, default=8)
    ap.add_argument("--n-cont", type=int, default=6)
    ap.add_argument("--no-compile", action="store_true", help="pilot only: skip regional fullgraph compile")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--arm", default="composed", choices=["composed", "stock"])
    ap.add_argument("--base-dir", default=None)
    ap.add_argument("--head-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--okls-bg-refresh", type=int, default=1, help="OKLS bg_staggered_refresh (production: 1)")
    ap.add_argument("--okls-staggered", type=int, default=1, help="OKLS staggered_refresh (production: 1)")
    a = ap.parse_args()
    OKLS_OPTS.update(bg_staggered_refresh=bool(a.okls_bg_refresh), staggered_refresh=bool(a.okls_staggered))
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.mode == "worktree_gate":
        r = stacked_patch_worktree_gate()
        print("G21B_WT " + json.dumps(_jsonable(r)), flush=True)
        out: Any = r
    elif a.mode == "ptx_diff":
        out = ptx_diff(a.base_dir, a.head_dir, a.out)
    elif a.mode == "ptx_run":
        out = run_ptx_arm(a)
    else:
        out = run_lifecycle(a)
    if a.out and a.mode != "ptx_diff" and int(os.environ.get("RANK", "0")) == 0:
        p = Path(a.out)
        d = json.loads(p.read_text()) if p.exists() else {}
        d[a.key or a.mode] = {"result": _jsonable(out), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                              "torch": torch.__version__}
        p.write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
