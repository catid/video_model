"""PR-2 Phase-0 Hardened Fast-Grafting Infrastructure (`graft_harness.py`).

Resolves Astra-6.3 Track-3 Phase-0 blockers for grafting Object-Bank modules onto
converged `Flagship v3` (`CorrHyena4DV3` `H4-K4`) fork checkpoints:
  1. Exact `fork_manifest.json` + `gens/g*/{model.pt, fork_meta.json, rank0..7.pt}`
     validator & additive model loader (`missing == declared_new_keys`,
     `unexpected == empty`, `donor[k].shape == live[k].shape`), honoring the true
     donor geometry (`56` 2D matrices, `347,078,656` matrix params, `964.64M` total).
  2. Ordered Optimizer Identity Manifest validating `(leaf_path, optimizer_class,
     group_idx, ordered_canonical_names, shapes, dtypes, rank_ownership)` across all
     6 donor leaves (`matrix_opt.attn_opt`, `matrix_opt.mlp_opt`,
     `aux_opt.post_aux_conv_opt`, `aux_opt.sub0`, `aux_opt.sub1`, `aux_opt.sub3`),
     paired with a replicated `GraftAdamW` (`graft_opt`) integrated across the full
     `HybridOptimizer` + `train_vos.py` lifecycle (strictly BEFORE EMA update).
  3. DDP-safe explicit per-phase donor optimizer update mask (`donor_update_enabled`)
     keeping all eventually-trainable params registered in DDP with `requires_grad=True`
     (`0` `partition_vos_model` `frozen_overlap`, `0` missing DDP reducer hooks).
  4. Split reversible `temporary_graft_freeze` vs irreversible `permanent_cooldown_freeze`
     GMoE router freeze state machine.
  5. Transactional, `detach().clone()`-isolated `SequentialChunkCarryManager` keyed
     strictly by `(video_id, obj_id, aug_id, rank, stream_idx)` with original prompt
     preservation, non-finite step rollback, activation-checkpoint replay safety,
     and `MatchedSequentialChunkSampler` for `A0` donor control parity.
"""

from __future__ import annotations

import argparse
from collections import Counter
import contextlib
from dataclasses import asdict, dataclass, field, is_dataclass
import hashlib
import inspect
import itertools
import json
import math
import operator
import os
from pathlib import Path
import threading
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

# Exact production `Flagship v3` (`F_v3` step 170,900 / `B1_v3` step 179,817) donor invariants
DONOR_EXPECTED_2D_MATRICES: int = 56
DONOR_EXPECTED_MATRIX_NUMEL: int = 347_078_656
DONOR_EXPECTED_TOTAL_NUMEL: int = 964_641_807
DONOR_EXPECTED_OWNED_PER_RANK_8GPU: tuple[int, ...] = (7, 7, 7, 7, 7, 7, 7, 7)

CANONICAL_HYB_DONOR_LEAVES: tuple[str, ...] = (
    "matrix_opt.attn_opt",
    "matrix_opt.mlp_opt",
    "aux_opt.post_aux_conv_opt",
    "aux_opt.sub0",
    "aux_opt.sub1",
    "aux_opt.sub3",
)

_OPTIMIZER_WALK_ATTRS: tuple[str, ...] = (
    "matrix_opt",
    "aux_opt",
    "graft_opt",
    "post_aux_conv_opt",
    "attn_opt",
    "mlp_opt",
    "inner",
    "optimizer",
    "_optimizer",
)

_NORM_MODULE_TYPES: tuple[type[nn.Module], ...] = (
    nn.LayerNorm,
    nn.GroupNorm,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
)


def add_graft_arguments(p: argparse.ArgumentParser) -> None:
    # PR-2 Phase-0 Fast-Grafting Harness & Revised T-Bank-1 (`A1a..A1d`) / Decoder CompIC2 (`A2`) Object-Bank
    p.add_argument(
        "--objbank-mode",
        type=str,
        default="none",
        choices=("none", "writer_aux_only", "prompt_parts", "pos_bank", "pos_provisional_drm", "pos_drm_presence", "decoder_compic2"),
        help="PR-2 Object-Bank ablation switch (none=A0, writer_aux_only=train-only writer aux w/ 0 residual & no cross-window state, prompt_parts=A1a, pos_bank=A1b, pos_provisional_drm=A1c, pos_drm_presence=A1d, decoder_compic2=A2)",
    )
    p.add_argument("--objbank-dim", type=int, default=128, help="Object-Bank descriptor bottleneck width (default: 128)")
    p.add_argument(
        "--objbank-writer-aux-weight",
        type=float,
        default=0.10,
        help="Current-chunk writer contrastive/margin/admission/presence auxiliary loss weight (default: 0.10)",
    )
    p.add_argument(
        "--fork-allow-graft",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable exact additive donor load + optimizer identity validation + 3-phase graft schedule on --resume-from-fork",
    )
    p.add_argument("--graft-lr", type=float, default=3e-4, help="Peak LR for replicated GraftAdamW (default: 3e-4)")
    p.add_argument(
        "--graft-origin", type=int, default=None,
        help="Original donor fork step for legacy same-arm resumes missing graft_origin",
    )
    p.add_argument("--graft-weight-decay", type=float, default=0.02, help="Weight decay for graft_decay group (default: 0.02)")
    p.add_argument(
        "--graft-phase1-freeze-steps",
        type=int,
        default=1500,
        help="Phase-1 DDP-safe frozen-donor graft warmup steps (default: 1500)",
    )
    p.add_argument(
        "--graft-cooldown-steps",
        type=int,
        default=3500,
        help="Phase-3 joint cosine cooldown steps with permanent router freeze (default: 3500)",
    )
    p.add_argument(
        "--graft-donor-lr-scale",
        type=float,
        default=0.15,
        help="Relative per-group donor base_lr multiplier during Phase-2 co-adaptation (default: 0.15)",
    )
    p.add_argument(
        "--graft-donor-router-lr-scale",
        type=float,
        default=0.05,
        help="Relative GMoE aux_router base_lr multiplier during Phase-2 co-adaptation (default: 0.05)",
    )
    p.add_argument(
        "--graft-decouple-router-freeze",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Decouple permanent GMoE router freeze from Phase-3 graft cosine entry; decay router LR with donor_decay until external_cooldown_freeze triggers (default: False)",
    )
    p.add_argument(
        "--objbank-v11-gates",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable PR-2G T-Bank-1 v1.1 standalone admission vetoes & safe DRM negative mining gates (default: False)",
    )
    p.add_argument(
        "--objbank-drm-decay",
        type=float,
        default=None,
        help="Optional override for confirmed DRM per-observation decay (default: 0.90 when --objbank-v11-gates else 0.96)",
    )
    p.add_argument(
        "--objbank-min-confirm-obs",
        type=int,
        default=None,
        help="Optional override for provisional->confirmed DRM observation threshold (default: 3 when --objbank-v11-gates else 2)",
    )
    p.add_argument(
        "--objbank-prov-neg-weight",
        type=float,
        default=None,
        help="Optional override for provisional negative read weight (default: 0.0 when --objbank-v11-gates else 0.15)",
    )
    p.add_argument(
        "--objbank-zero-residual",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="PR-2H opt-in: keep encoder/writer/admission + writer_aux active while hard-zeroing delta_x_bk and disabling cross-window bank carry (default: False)",
    )
    p.add_argument(
        "--objbank-cosine-attn",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="PR-2H opt-in: normalized Q/K cosine cross-attention with learned per-head log-temperature init log(8.0) in RevisedTBank1MidBranch (default: False)",
    )
    p.add_argument(
        "--chunk-carry-frac",
        type=float,
        default=0.0,
        help="Fraction of eligible T16 steps using matched sequential chunks (default: 0.0)",
    )
    p.add_argument(
        "--chunk-carry-len",
        type=int,
        default=3,
        help="Number of sequential T=16 chunks per carry episode (default: 3)",
    )
    p.add_argument(
        "--chunk-carry-frontier", type=int, default=0,
        help="Sliding-window disjoint frontier frames per continuation chunk (0=legacy disjoint t*chunks; e.g. 4 unlocks >=24f recordings)",
    )
    p.add_argument(
        "--chunk-carry-occ-prob", type=float, default=0.0,
        help="Probability of RGB-occluding 1..3 visible frontier frames on continuation carry chunks",
    )


def canonicalize_state_key(raw_key: str) -> str:
    """Strip DDP `module.` and `torch.compile` `_orig_mod` segments from a parameter/buffer name."""
    parts = [seg for seg in str(raw_key).split(".") if seg and seg != "_orig_mod"]
    while parts and parts[0] == "module":
        parts = parts[1:]
    return ".".join(parts)


def unwrap_raw_module(model: nn.Module) -> nn.Module:
    """Unwrap DDP (`module`) and `torch.compile` (`_orig_mod`) wrappers without importing `models.py`."""
    cur: nn.Module = model
    while hasattr(cur, "module") or hasattr(cur, "_orig_mod"):
        if hasattr(cur, "module") and isinstance(getattr(cur, "module"), nn.Module):
            cur = getattr(cur, "module")
        elif hasattr(cur, "_orig_mod") and isinstance(getattr(cur, "_orig_mod"), nn.Module):
            cur = getattr(cur, "_orig_mod")
        else:
            break
    return cur


def tag_graft_module(module: nn.Module) -> nn.Module:
    """Tag `module` and all of its parameters/buffers as grafted (`_graft_param = True`, `_no_muon = True`).

    1D tensors, biases, and normalization parameters are automatically tagged `_no_weight_decay = True`
    so `build_graft_param_groups` splits `graft_decay` vs `graft_no_wd` deterministically.
    """
    module._graft_module = True  # type: ignore[attr-defined]
    for sub in module.modules():
        sub._graft_module = True  # type: ignore[attr-defined]
        is_norm = isinstance(sub, _NORM_MODULE_TYPES) or type(sub).__name__ in ("RMSNorm", "RMSNorm2D")
        is_dw_conv = isinstance(sub, (nn.Conv2d, nn.Conv3d)) and sub.groups > 1
        for local_name, p in sub.named_parameters(recurse=False):
            p._graft_param = True  # type: ignore[attr-defined]
            p._no_muon = True  # type: ignore[attr-defined]
            if is_norm or is_dw_conv or local_name == "bias" or local_name.endswith("_bias") or p.ndim <= 1:
                p._no_weight_decay = True  # type: ignore[attr-defined]
        for _buf_name, buf in sub.named_buffers(recurse=False):
            if isinstance(buf, torch.Tensor):
                try:
                    buf._graft_buffer = True  # type: ignore[attr-defined]
                except AttributeError:
                    pass
    return module


def collect_declared_graft_state_keys(model: nn.Module) -> set[str]:
    """Collect the exact set of `state_dict()` keys belonging to grafted modules, params, and buffers."""
    raw = unwrap_raw_module(model)
    live_sd_keys = set(raw.state_dict().keys())
    declared: set[str] = set()

    graft_mod_prefixes: list[str] = []
    for mod_name, mod in raw.named_modules():
        orig = getattr(mod, "_orig_mod", mod)
        if bool(getattr(mod, "_graft_module", False)) or bool(getattr(orig, "_graft_module", False)):
            canon = canonicalize_state_key(mod_name)
            graft_mod_prefixes.append(canon)

    for key in live_sd_keys:
        canon_k = canonicalize_state_key(key)
        for pref in graft_mod_prefixes:
            if not pref or canon_k == pref or canon_k.startswith(f"{pref}."):
                declared.add(key)
                break

    for p_name, p in raw.named_parameters():
        if bool(getattr(p, "_graft_param", False)):
            canon_p = canonicalize_state_key(p_name)
            if canon_p in live_sd_keys:
                declared.add(canon_p)
            elif p_name in live_sd_keys:
                declared.add(p_name)

    for b_name, b in raw.named_buffers():
        if bool(getattr(b, "_graft_buffer", False)):
            canon_b = canonicalize_state_key(b_name)
            if canon_b in live_sd_keys:
                declared.add(canon_b)
            elif b_name in live_sd_keys:
                declared.add(b_name)

    return declared


# =============================================================================
# 1. Exact Fork-Manifest Validator & Additive Donor Loader
# =============================================================================


@dataclass(frozen=True)
class ForkManifestInfo:
    """Validated generation-pinned fork checkpoint layout (`fork_manifest.json` + `gens/g*/...`)."""

    fork_dir: Path
    manifest_version: int
    fork_gen_id: str
    fork_step: int
    world_size: int
    gen_dir: Path
    model_path: Path
    meta_path: Path
    rank_paths: tuple[Path, ...]
    fork_meta: dict[str, Any]


def _validate_safe_relative_fork_path(
    fork_dir: Path,
    rel_str: str,
    label: str,
    *,
    reject_symlinks: bool = True,
) -> Path:
    if not isinstance(rel_str, str) or not rel_str.strip():
        raise ValueError(f"Empty or non-string fork manifest path for {label}: {rel_str!r}")
    rel_p = Path(rel_str)
    if rel_p.is_absolute() or ".." in rel_p.parts:
        raise ValueError(f"Unsafe fork manifest path for {label} (escapes fork_dir): {rel_str!r}")
    if reject_symlinks:
        cur = fork_dir
        for part in rel_p.parts:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"Refusing symlink inside fork checkpoint for {label}: {cur}")
    full = (fork_dir / rel_p).resolve()
    root_resolved = fork_dir.resolve()
    try:
        full.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Fork manifest path for {label} resolves outside {fork_dir}: {rel_str!r}") from exc
    if not full.is_file():
        raise FileNotFoundError(f"Missing {label} file referenced by fork_manifest.json: {full}")
    return full


def validate_generation_paths(man: Mapping[str, Any] | None) -> None:
    """Check the pinned v1 generation and the exact positional shard list."""
    if not man or man.get("manifest_version") != 1:
        raise ValueError("Grafting requires a v1 fork_manifest.json")
    gen = man.get("fork_gen_id")
    if not isinstance(gen, str) or not gen.startswith("g") or Path(gen).name != gen:
        raise ValueError("Invalid fork generation ID")
    base = f"gens/{gen}"
    size = man.get("world_size")
    if type(size) is not int or size < 1 or type(man.get("fork_step")) is not int:
        raise ValueError("Invalid fork world_size or fork_step")
    if (man.get("gen_dir") != base or man.get("model_file") != f"{base}/model.pt"
            or man.get("meta_file") != f"{base}/fork_meta.json"
            or man.get("rank_files") != [f"{base}/rank{i}.pt" for i in range(size)]):
        raise ValueError("Inconsistent fork generation paths or rank order")


def read_and_validate_fork_manifest(
    fork_dir_or_file: str | os.PathLike[str],
    *,
    expected_world_size: int | None = None,
    reject_symlinks: bool = True,
) -> ForkManifestInfo:
    """Read and validate actual `fork_manifest.json` + `gens/g*/{model.pt, fork_meta.json, rank0..7.pt}`."""
    p = Path(fork_dir_or_file).expanduser()
    if p.is_file() and p.name == "fork_manifest.json":
        fork_dir = p.parent
    else:
        fork_dir = p
    if not fork_dir.is_dir():
        raise FileNotFoundError(f"Fork directory does not exist: {fork_dir}")

    manifest_path = fork_dir / "fork_manifest.json"
    if reject_symlinks and manifest_path.is_symlink():
        raise ValueError(f"Refusing symlink fork_manifest.json: {manifest_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing fork_manifest.json in {fork_dir}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        man = json.load(f)
    if not isinstance(man, dict):
        raise ValueError(f"Invalid fork_manifest.json root type: {type(man).__name__}")

    ver = int(man.get("manifest_version", -1))
    if ver != 1:
        raise ValueError(f"Unsupported fork_manifest.json version: {ver!r} (expected 1)")

    gen_id = man.get("fork_gen_id")
    validate_generation_paths(man)

    fork_step = int(man["fork_step"])
    world_size = int(man["world_size"])
    if world_size < 1:
        raise ValueError(f"Invalid world_size={world_size} in fork_manifest.json")
    if expected_world_size is not None and world_size != int(expected_world_size):
        raise ValueError(
            f"Fork world_size mismatch: manifest={world_size} vs expected={expected_world_size}"
        )

    model_path = _validate_safe_relative_fork_path(
        fork_dir, man.get("model_file", ""), "model_file", reject_symlinks=reject_symlinks
    )
    meta_path = _validate_safe_relative_fork_path(
        fork_dir, man.get("meta_file", ""), "meta_file", reject_symlinks=reject_symlinks
    )
    raw_ranks = man.get("rank_files")
    if not isinstance(raw_ranks, list) or len(raw_ranks) != world_size:
        raise ValueError(
            f"fork_manifest.json rank_files count mismatch: got "
            f"{len(raw_ranks) if isinstance(raw_ranks, list) else type(raw_ranks).__name__}, "
            f"expected {world_size}"
        )
    rank_paths = tuple(
        _validate_safe_relative_fork_path(
            fork_dir, rel_r, f"rank_files[{idx}]", reject_symlinks=reject_symlinks
        )
        for idx, rel_r in enumerate(raw_ranks)
    )

    gen_dir = model_path.parent

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if not isinstance(meta, dict):
        raise ValueError(f"Invalid fork_meta.json root type: {type(meta).__name__}")
    if str(meta.get("fork_gen_id", "")) != gen_id:
        raise ValueError(
            f"Generation mismatch between fork_manifest.json ({gen_id!r}) and "
            f"fork_meta.json ({meta.get('fork_gen_id')!r})"
        )
    if int(meta.get("fork_step", -1)) != fork_step:
        raise ValueError(
            f"Step mismatch between fork_manifest.json ({fork_step}) and "
            f"fork_meta.json ({meta.get('fork_step')})"
        )
    if int(meta.get("world_size", -1)) != world_size:
        raise ValueError(
            f"World-size mismatch between fork_manifest.json ({world_size}) and "
            f"fork_meta.json ({meta.get('world_size')})"
        )

    return ForkManifestInfo(
        fork_dir=fork_dir,
        manifest_version=ver,
        fork_gen_id=gen_id,
        fork_step=fork_step,
        world_size=world_size,
        gen_dir=gen_dir,
        model_path=model_path,
        meta_path=meta_path,
        rank_paths=rank_paths,
        fork_meta=meta,
    )


def load_fork_blobs_cpu(
    fork_dir_or_file: str | os.PathLike[str],
    *,
    rank: int = 0,
    expected_world_size: int | None = None,
    weights_only: bool = False,
) -> tuple[ForkManifestInfo, dict[str, Any], dict[str, Any]]:
    """Load `(manifest_info, model_blob, rank_blob)` strictly onto CPU (`CUDA_VISIBLE_DEVICES=""` safe)."""
    info = read_and_validate_fork_manifest(
        fork_dir_or_file, expected_world_size=expected_world_size
    )
    if not (0 <= int(rank) < info.world_size):
        raise ValueError(f"Rank {rank} out of bounds for fork world_size={info.world_size}")

    model_blob = torch.load(info.model_path, map_location="cpu", weights_only=weights_only)
    rank_blob = torch.load(info.rank_paths[int(rank)], map_location="cpu", weights_only=weights_only)
    if not isinstance(model_blob, dict) or "model_state_dict" not in model_blob:
        raise ValueError(f"Malformed fork model.pt at {info.model_path}")
    if not isinstance(rank_blob, dict):
        raise ValueError(f"Malformed fork rank{rank}.pt at {info.rank_paths[int(rank)]}")

    meta = model_blob.get("meta")
    if (not isinstance(meta, dict) or rank_blob.get("world_size") != info.world_size
            or any(meta.get(k) != info.fork_meta.get(k)
                   for k in ("format_version", "fork_gen_id", "fork_step", "world_size", "model_preset"))):
        raise ValueError("Inconsistent model metadata or rank world_size")
    if str(model_blob.get("fork_gen_id", "")) != info.fork_gen_id:
        raise ValueError(
            f"model.pt fork_gen_id mismatch: {model_blob.get('fork_gen_id')!r} vs {info.fork_gen_id!r}"
        )
    if str(rank_blob.get("fork_gen_id", "")) != info.fork_gen_id:
        raise ValueError(
            f"rank{rank}.pt fork_gen_id mismatch: {rank_blob.get('fork_gen_id')!r} vs {info.fork_gen_id!r}"
        )
    if int(rank_blob.get("rank", -1)) != int(rank):
        raise ValueError(f"rank{rank}.pt rank mismatch: got {rank_blob.get('rank')}")
    if int(rank_blob.get("fork_step", -1)) != info.fork_step:
        raise ValueError(
            f"rank{rank}.pt fork_step mismatch: got {rank_blob.get('fork_step')} vs {info.fork_step}"
        )
    return info, model_blob, rank_blob


def additive_load_donor_model(
    live_model: nn.Module,
    donor_state_dict: Mapping[str, torch.Tensor],
    *,
    declared_new_keys: Iterable[str] | None = None,
    allowed_graft_prefixes: Sequence[str] | None = None,
    expect_same_arm: bool | None = None,
    saved_objbank_mode: str | None = None,
) -> dict[str, Any]:
    """Load `donor_state_dict` into `live_model` enforcing Astra-6.3 T3 §4.11.B exact membership & shape contract.

    Contract enforced BEFORE any weight mutation:
      1. `unexpected == set(donor_state_dict) - set(live_state) == empty`
      2. Exactly the declared keys are missing (new graft), or none (same-arm resume).
      3. `tuple(donor_state_dict[k].shape) == tuple(live_state[k].shape)` for EVERY `k in donor_state_dict`
    """
    raw = unwrap_raw_module(live_model)
    live_state = raw.state_dict()
    live_keys = set(live_state.keys())
    # Nested torch.compile wrappers may differ between the donor and child.
    key_map = {canonicalize_state_key(k): k for k in live_keys}
    mapped = {key_map.get(canonicalize_state_key(k), k): v for k, v in donor_state_dict.items()}
    if len(key_map) != len(live_keys) or len(mapped) != len(donor_state_dict):
        raise ValueError("Ambiguous canonical model state keys")
    donor_state_dict = mapped
    donor_keys = set(mapped)

    declared = (
        {str(k) for k in declared_new_keys}
        if declared_new_keys is not None
        else collect_declared_graft_state_keys(raw)
    )

    if allowed_graft_prefixes is not None:
        prefs = tuple(str(p) for p in allowed_graft_prefixes if str(p))
        disallowed = sorted(
            k for k in declared if not any(k == pf or k.startswith(pf) for pf in prefs)
        )
        if disallowed:
            raise ValueError(
                f"Declared graft keys outside allowed_graft_prefixes={prefs}: {disallowed}"
            )

    unexpected = donor_keys - live_keys
    if unexpected:
        raise ValueError(
            f"Additive donor load rejected {len(unexpected)} unexpected donor key(s): "
            f"{sorted(unexpected)[:20]}"
        )

    missing = live_keys - donor_keys
    same_arm = bool(declared) and not missing and declared <= donor_keys
    if not same_arm and missing != declared:
        undeclared_missing = sorted(missing - declared)
        collided_declared = sorted(declared - missing)
        raise ValueError(
            f"Additive donor load key-membership mismatch: "
            f"undeclared_missing={undeclared_missing[:20]}, "
            f"declared_present_in_donor={collided_declared[:20]}"
        )

    if expect_same_arm is not None and expect_same_arm != same_arm:
        raise ValueError("Graft model keys and saved graft optimizer disagree")
    if same_arm:
        from second_opt.vos.object_bank_v1 import normalize_objbank_mode

        saved_mode = normalize_objbank_mode(saved_objbank_mode)
        live_mode = normalize_objbank_mode(getattr(getattr(raw, "config", None), "objbank_mode", None))
        if saved_mode != live_mode:
            raise ValueError(f"Same-arm resume requires matching objbank_mode: saved={saved_mode}, live={live_mode}")

    shape_mismatches: list[str] = []
    for k in sorted(donor_keys):
        d_t = donor_state_dict[k]
        l_t = live_state[k]
        if not isinstance(d_t, torch.Tensor):
            raise TypeError(f"Donor state entry {k!r} is not a Tensor: {type(d_t).__name__}")
        if tuple(d_t.shape) != tuple(l_t.shape):
            shape_mismatches.append(f"{k}: donor={tuple(d_t.shape)} != live={tuple(l_t.shape)}")
    if shape_mismatches:
        raise ValueError(
            f"Additive donor load rejected {len(shape_mismatches)} shape mismatch(es): "
            f"{shape_mismatches[:20]}"
        )

    inc = raw.load_state_dict(dict(donor_state_dict), strict=False)
    if set(inc.unexpected_keys) or set(inc.missing_keys) != missing:
        raise RuntimeError(
            f"Post-load invariant violation: missing={inc.missing_keys}, unexpected={inc.unexpected_keys}"
        )

    return {
        "loaded_donor_count": len(donor_keys),
        "same_arm_resume": same_arm,
        "missing_graft_count": len(missing),
        "missing_graft_keys": sorted(missing),
        "unexpected_keys": [],
    }


def validate_donor_matrix_partition(
    partition: Any,
    sharding: Any | None = None,
    *,
    expected_num_matrices: int = DONOR_EXPECTED_2D_MATRICES,
    expected_matrix_numel: int = DONOR_EXPECTED_MATRIX_NUMEL,
    expected_owned_per_rank: Sequence[int] | None = DONOR_EXPECTED_OWNED_PER_RANK_8GPU,
) -> dict[str, Any]:
    """Validate donor 2D matrix partition (`56` 2D mats, `347.08M` params, `[7]*8` ZeRO-1 shards)."""
    n_mats = len(partition.matrix_params)
    mat_numel = sum(int(spec.param.numel()) for spec in partition.matrix_params)
    if n_mats != int(expected_num_matrices):
        raise ValueError(
            f"Donor 2D matrix count mismatch: got {n_mats}, expected {expected_num_matrices}"
        )
    if mat_numel != int(expected_matrix_numel):
        raise ValueError(
            f"Donor 2D matrix numel mismatch: got {mat_numel}, expected {expected_matrix_numel}"
        )
    owned_counts: tuple[int, ...] | None = None
    if sharding is not None and hasattr(sharding, "specs_by_rank"):
        owned_counts = tuple(len(specs) for specs in sharding.specs_by_rank)
        if expected_owned_per_rank is not None and owned_counts != tuple(expected_owned_per_rank):
            raise ValueError(
                f"Donor ZeRO-1 owned matrices/rank mismatch: got {owned_counts}, "
                f"expected {tuple(expected_owned_per_rank)}"
            )
    return {
        "num_2d_matrices": n_mats,
        "matrix_2d_numel": mat_numel,
        "owned_matrices_per_rank": owned_counts,
    }


# =============================================================================
# 2. Ordered Optimizer Identity Manifest & Replicated `GraftAdamW` (`graft_opt`)
# =============================================================================


def iter_named_optimizer_leaves(optimizer: Any) -> list[tuple[str, torch.optim.Optimizer]]:
    """Deterministic DFS returning `(leaf_path, torch.optim.Optimizer)` including `graft_opt`."""
    out: list[tuple[str, torch.optim.Optimizer]] = []
    visited: set[int] = set()

    def _walk(node: Any, path: str) -> None:
        if node is None or id(node) in visited:
            return
        visited.add(id(node))
        if isinstance(node, torch.optim.Optimizer):
            out.append((path or "root", node))
        for attr in _OPTIMIZER_WALK_ATTRS:
            child = getattr(node, attr, None)
            if child is not None and child is not node:
                _walk(child, f"{path}.{attr}" if path else attr)
        subs = getattr(node, "sub_optimizers", None)
        if not isinstance(subs, (list, tuple)):
            subs = getattr(node, "optimizers", None)
        if isinstance(subs, (list, tuple)):
            for i, child in enumerate(subs):
                _walk(child, f"{path}.sub{i}" if path else f"sub{i}")

    _walk(optimizer, "")
    return out


@dataclass(frozen=True)
class OptimizerGroupIdentity:
    """Exact positional parameter identity record for one `(leaf_path, group_idx)`."""

    leaf_path: str
    optimizer_class: str
    group_idx: int
    group_name: str
    ordered_canonical_names: tuple[str, ...]
    shapes: tuple[tuple[int, ...], ...]
    dtypes: tuple[str, ...]
    rank_ownership: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "leaf_path": self.leaf_path,
            "optimizer_class": self.optimizer_class,
            "group_idx": self.group_idx,
            "group_name": self.group_name,
            "ordered_canonical_names": list(self.ordered_canonical_names),
            "shapes": [list(s) for s in self.shapes],
            "dtypes": list(self.dtypes),
            "rank_ownership": list(self.rank_ownership),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OptimizerGroupIdentity":
        return cls(
            leaf_path=str(data["leaf_path"]),
            optimizer_class=str(data["optimizer_class"]),
            group_idx=int(data["group_idx"]),
            group_name=str(data.get("group_name", "")),
            ordered_canonical_names=tuple(str(x) for x in data["ordered_canonical_names"]),
            shapes=tuple(tuple(int(d) for d in s) for s in data["shapes"]),
            dtypes=tuple(str(x) for x in data["dtypes"]),
            rank_ownership=tuple(str(x) for x in data["rank_ownership"]),
        )


@dataclass(frozen=True)
class OptimizerIdentityManifest:
    """Complete rank-local ordered optimizer identity manifest across all leaves & groups."""

    rank: int
    world_size: int
    leaf_paths: tuple[str, ...]
    groups: tuple[OptimizerGroupIdentity, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": 1,
            "rank": self.rank,
            "world_size": self.world_size,
            "leaf_paths": list(self.leaf_paths),
            "groups": [g.to_dict() for g in self.groups],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OptimizerIdentityManifest":
        if data.get("format_version") != 1:
            raise ValueError("Unsupported optimizer identity manifest")
        return cls(
            rank=int(data["rank"]),
            world_size=int(data["world_size"]),
            leaf_paths=tuple(str(x) for x in data["leaf_paths"]),
            groups=tuple(OptimizerGroupIdentity.from_dict(g) for g in data["groups"]),
        )

    def groups_by_leaf(self) -> dict[str, list[OptimizerGroupIdentity]]:
        by_leaf: dict[str, list[OptimizerGroupIdentity]] = {}
        for g in self.groups:
            by_leaf.setdefault(g.leaf_path, []).append(g)
        for lst in by_leaf.values():
            lst.sort(key=lambda item: item.group_idx)
        return by_leaf


def _build_param_ownership_lookup(
    model: nn.Module,
    optimizer: Any,
    sharding: Any | None,
    rank: int,
    world_size: int,
) -> tuple[dict[int, str], dict[int, str]]:
    raw = unwrap_raw_module(model)
    id_to_name: dict[int, str] = {}
    for p_name, p in raw.named_parameters():
        id_to_name[id(p)] = canonicalize_state_key(p_name)

    id_to_owner: dict[int, str] = {}
    plans: list[Any] = []
    if sharding is not None:
        plans.append(sharding)
    opt_sh = getattr(optimizer, "sharding", None)
    if opt_sh is not None and opt_sh is not sharding:
        plans.append(opt_sh)
    aux_opt = getattr(optimizer, "aux_opt", None)
    for attr in ("aux_conv_sharding", "gmoe_expert_sharding"):
        sub_sh = getattr(aux_opt, attr, None) if aux_opt is not None else None
        if sub_sh is not None:
            plans.append(sub_sh)
    post_conv = getattr(aux_opt, "post_aux_conv_opt", None) if aux_opt is not None else None
    if post_conv is not None and getattr(post_conv, "_aux_conv_sharding", None) is not None:
        plans.append(getattr(post_conv, "_aux_conv_sharding"))

    for pl in plans:
        specs_by_rank = getattr(pl, "specs_by_rank", None)
        if isinstance(specs_by_rank, (list, tuple)):
            for r_idx, specs in enumerate(specs_by_rank):
                for sp in specs:
                    p_obj = getattr(sp, "param", None)
                    if isinstance(p_obj, torch.Tensor):
                        id_to_owner[id(p_obj)] = f"rank:{r_idx}/{world_size}"

    return id_to_name, id_to_owner


def build_optimizer_identity_manifest(
    optimizer: Any,
    model: nn.Module,
    *,
    sharding: Any | None = None,
    rank: int = 0,
    world_size: int = 1,
) -> OptimizerIdentityManifest:
    """Build exact positional `(leaf_path, group_idx, ordered_canonical_names, shapes, dtypes, rank_ownership)`."""
    id_to_name, id_to_owner = _build_param_ownership_lookup(
        model, optimizer, sharding, int(rank), int(world_size)
    )
    leaves = iter_named_optimizer_leaves(optimizer)
    leaf_paths = tuple(path for path, _ in leaves)
    group_records: list[OptimizerGroupIdentity] = []

    for leaf_path, leaf_opt in leaves:
        opt_cls = type(leaf_opt).__name__
        leaf_sh = getattr(leaf_opt, "_aux_conv_sharding", None)
        if leaf_sh is not None and isinstance(getattr(leaf_sh, "specs_by_rank", None), (list, tuple)):
            for r_idx, specs in enumerate(leaf_sh.specs_by_rank):
                for sp in specs:
                    if isinstance(getattr(sp, "param", None), torch.Tensor):
                        id_to_owner[id(sp.param)] = f"rank:{r_idx}/{world_size}"

        for g_idx, grp in enumerate(leaf_opt.param_groups):
            names: list[str] = []
            shapes: list[tuple[int, ...]] = []
            dtypes: list[str] = []
            owners: list[str] = []

            for pos_i, p in enumerate(grp.get("params", ())):
                parent_p = getattr(p, "_gmoe_parent_param", None)
                slice_rng = getattr(p, "_gmoe_slice_range", None)
                if isinstance(parent_p, torch.Tensor) and slice_rng is not None:
                    base_name = id_to_name.get(id(parent_p), f"<unnamed_parent_{pos_i}>")
                    canon_name = f"{base_name}[{int(slice_rng[0])}:{int(slice_rng[1])}]"
                    owner = f"slice_rank:{int(rank)}/{int(world_size)}[{int(slice_rng[0])}:{int(slice_rng[1])}]"
                else:
                    canon_name = id_to_name.get(id(p), f"<unnamed_{leaf_path}_g{g_idx}_p{pos_i}>")
                    if leaf_path == "graft_opt" or bool(grp.get("is_graft", False)):
                        owner = f"replicated:0..{max(0, int(world_size) - 1)}"
                    else:
                        owner = id_to_owner.get(
                            id(p),
                            f"replicated:0..{max(0, int(world_size) - 1)}"
                            if int(world_size) > 1
                            else "rank:0/1",
                        )
                names.append(canon_name)
                shapes.append(tuple(int(d) for d in p.shape))
                dtypes.append(str(p.dtype).replace("torch.", ""))
                owners.append(owner)

            group_records.append(
                OptimizerGroupIdentity(
                    leaf_path=leaf_path,
                    optimizer_class=opt_cls,
                    group_idx=g_idx,
                    group_name=str(grp.get("group_name", "")),
                    ordered_canonical_names=tuple(names),
                    shapes=tuple(shapes),
                    dtypes=tuple(dtypes),
                    rank_ownership=tuple(owners),
                )
            )

    return OptimizerIdentityManifest(
        rank=int(rank),
        world_size=int(world_size),
        leaf_paths=leaf_paths,
        groups=tuple(group_records),
    )


def validate_optimizer_identity_manifest(
    donor_manifest: OptimizerIdentityManifest | Mapping[str, Any],
    current_manifest: OptimizerIdentityManifest | Mapping[str, Any],
    *,
    allow_fresh_leaves: Sequence[str] = ("graft_opt",),
    require_canonical_6_leaves: bool = False,
) -> dict[str, Any]:
    """Validate that EVERY donor leaf/group preserves 100% identical ordered names, shapes, dtypes & ownership."""
    donor = (
        OptimizerIdentityManifest.from_dict(donor_manifest)
        if isinstance(donor_manifest, Mapping)
        else donor_manifest
    )
    current = (
        OptimizerIdentityManifest.from_dict(current_manifest)
        if isinstance(current_manifest, Mapping)
        else current_manifest
    )

    if donor.rank != current.rank or donor.world_size != current.world_size:
        raise ValueError(
            f"Optimizer manifest rank/world_size mismatch: donor=({donor.rank}/{donor.world_size}) "
            f"vs current=({current.rank}/{current.world_size})"
        )

    if tuple(k for k in current.leaf_paths if k in donor.leaf_paths) != donor.leaf_paths:
        raise ValueError("Inconsistent donor optimizer leaf order")
    for manifest in (donor, current):
        paths = tuple(dict.fromkeys(g.leaf_path for g in manifest.groups))
        if paths != manifest.leaf_paths or not 0 <= manifest.rank < manifest.world_size:
            raise ValueError("Inconsistent optimizer leaf order or rank")
        for path in manifest.leaf_paths:
            groups = [g for g in manifest.groups if g.leaf_path == path]
            if [g.group_idx for g in groups] != list(range(len(groups))):
                raise ValueError("Invalid optimizer group indices")
            for g in groups:
                if (not (len(g.shapes) == len(g.dtypes) == len(g.rank_ownership) == len(g.ordered_canonical_names))
                        or any(n.startswith("<unnamed") for n in g.ordered_canonical_names)):
                    raise ValueError("Incomplete optimizer parameter identity")
    donor_by_leaf = donor.groups_by_leaf()
    cur_by_leaf = current.groups_by_leaf()
    donor_leaves = set(donor_by_leaf.keys())
    cur_leaves = set(cur_by_leaf.keys())

    if require_canonical_6_leaves:
        if donor.leaf_paths != CANONICAL_HYB_DONOR_LEAVES:
            raise ValueError("Expected exactly the six canonical donor optimizer leaves")

    missing_donor_leaves = donor_leaves - cur_leaves
    if missing_donor_leaves:
        raise ValueError(
            f"Current optimizer is missing donor optimizer leaves: {sorted(missing_donor_leaves)}"
        )

    fresh_leaves = cur_leaves - donor_leaves
    allowed_fresh = set(str(x) for x in allow_fresh_leaves)
    unapproved_fresh = fresh_leaves - allowed_fresh
    if unapproved_fresh:
        raise ValueError(
            f"Current optimizer introduced unapproved fresh leaves {sorted(unapproved_fresh)} "
            f"(allowed={sorted(allowed_fresh)})"
        )

    for leaf_path in sorted(donor_leaves):
        d_groups = donor_by_leaf[leaf_path]
        c_groups = cur_by_leaf[leaf_path]
        if len(d_groups) != len(c_groups):
            raise ValueError(
                f"Group count mismatch on donor leaf {leaf_path!r}: "
                f"donor={len(d_groups)} vs current={len(c_groups)}"
            )
        for dg, cg in zip(d_groups, c_groups):
            if (dg.group_idx, dg.group_name) != (cg.group_idx, cg.group_name):
                raise ValueError(f"Optimizer group identity mismatch on {leaf_path!r}")
            if dg.optimizer_class != cg.optimizer_class:
                raise ValueError(
                    f"Optimizer implementation mismatch on {leaf_path!r}[{dg.group_idx}]: "
                    f"donor={dg.optimizer_class!r} vs current={cg.optimizer_class!r}"
                )
            if dg.ordered_canonical_names != cg.ordered_canonical_names:
                raise ValueError(
                    f"Positional parameter order/name misalignment on {leaf_path!r}[{dg.group_idx}] "
                    f"({dg.group_name!r}): donor={dg.ordered_canonical_names[:8]} "
                    f"vs current={cg.ordered_canonical_names[:8]}"
                )
            if dg.shapes != cg.shapes:
                raise ValueError(
                    f"Parameter shape mismatch on {leaf_path!r}[{dg.group_idx}]: "
                    f"donor={dg.shapes[:8]} vs current={cg.shapes[:8]}"
                )
            if dg.dtypes != cg.dtypes:
                raise ValueError(
                    f"Parameter dtype mismatch on {leaf_path!r}[{dg.group_idx}]: "
                    f"donor={dg.dtypes[:8]} vs current={cg.dtypes[:8]}"
                )
            if dg.rank_ownership != cg.rank_ownership:
                raise ValueError(
                    f"Rank ownership mismatch on {leaf_path!r}[{dg.group_idx}]: "
                    f"donor={dg.rank_ownership[:8]} vs current={cg.rank_ownership[:8]}"
                )

    return {
        "validated_donor_leaves": sorted(donor_leaves),
        "fresh_leaves": sorted(fresh_leaves),
        "num_donor_groups": sum(len(donor_by_leaf[k]) for k in donor_leaves),
    }


# Reconstructed from the ungrafted production preset and real ZeRO-1 partition.
# These v1 forks store positional IDs only. Pin the independent ordered topology
# for each rank and also check every saved group, ID and moment below.
_LEGACY_GENERATIONS = {"g170900_eb6080853581": 170900, "g179817_30b7a22887bd": 179817}
_LEGACY_LAYOUT_SHA256 = (
    "ce2b8fc5f74c000ba8f4c12466e9c24baa60e5d46e750851cf0cb0afb5b7b59f",
    "2ce8f4cef00c42a44cf502bddf2bbd729ead97000fc524cc06e63495a9596a16",
    "0be42f7b5fe813ad4121ae5e86296c23e7ec86fe657be0a8610aa2519cd4e243",
    "0fc5708bb8fe52bbe3c04cedb4a4e9e36ddaa61863737b0f759fedc0ec312cdf",
    "b9ed7c08c090b51c902a646079ac0b736a8d58230ff321e142c9e28eb303f9d4",
    "b103192b4e7f9ea01763ed58150223e6134138619f4caba3f43b2aaa70d0c251",
    "cc2887e3da1a88fc16fe34e1fd8942247707e982e3fa5533748eb00a046a007b",
    "3835af3a9eb489ff2c6f1ba9b107a6d3d6d2b6f93ccca60f1d32b2b90ba3368a",
)


def _valid_adam_step(step: Any) -> bool:
    if isinstance(step, torch.Tensor):
        if step.numel() != 1:
            return False
        dtype = step.dtype
        if not dtype.is_floating_point and dtype not in (torch.int32, torch.int64):
            return False
        step = step.item()
        if not dtype.is_floating_point and step == torch.iinfo(dtype).max:
            return False
    # GraftAdamW restores its counter in FP32.
    integral = type(step) is int or (type(step) is float and step.is_integer())
    return integral and 0 <= step <= torch.finfo(torch.float32).max


def _max_weighted_diff_under_cap(
    items_s_w_v: Sequence[tuple[int, int, int]],
    cap: int,
) -> int:
    """Exact integer LP upper bound on `max sum d_i * v_i` subject to `sum d_i * w_i <= cap`,
    for `d_i in [-(s_i - 1), +(s_i - 1)]`, `w_i >= 0`, `v_i > 0`. Returns `-1` if infeasible.
    """
    from fractions import Fraction

    cur_v = sum((s - 1) * v for s, _, v in items_s_w_v)
    cur_w = sum((s - 1) * w for s, w, _ in items_s_w_v)
    deficit = cur_w - cap
    if deficit <= 0:
        return cur_v
    reducible = [(s, w, v) for s, w, v in items_s_w_v if w > 0]
    reducible.sort(key=lambda item: Fraction(item[2], item[1]))
    for s, w, v in reducible:
        max_steps = 2 * (s - 1)
        max_w_drop = max_steps * w
        if max_w_drop >= deficit:
            # Floor of fractional LP drop (`<=` exact integer drop) preserves a sound upper bound.
            cur_v -= (deficit * v) // w
            deficit = 0
            break
        cur_v -= max_steps * v
        deficit -= max_w_drop
    if deficit > 0:
        return -1
    return cur_v


def _is_span_separated_sorted(dims_sorted: Sequence[tuple[int, int]]) -> bool:
    span = 0
    for size, st in dims_sorted:
        if st <= span:
            return False
        span += (size - 1) * st
    return True


def _dims_have_internal_overlap(dims_in: Sequence[tuple[int, int]]) -> bool:
    dims = [(int(s), int(st)) for s, st in dims_in if int(s) > 1]
    if not dims:
        return False
    if any(st <= 0 for _, st in dims):
        return True
    dims.sort(key=lambda pair: (pair[1], pair[0]))

    if _is_span_separated_sorted(dims):
        return False

    # Pairwise exact 2D GCD check: any overlapping pair implies immediate overlap.
    n_d = len(dims)
    for i in range(n_d):
        s_i, st_i = dims[i]
        for j in range(i + 1, n_d):
            s_j, st_j = dims[j]
            g = math.gcd(st_i, st_j)
            if (st_j // g) < s_i and (st_i // g) < s_j:
                return True
    if n_d <= 2:
        return False

    # Iteratively peel dimensions that mathematically must have delta == 0 in any collision.
    rem = list(dims)
    changed = True
    while changed and len(rem) > 2:
        changed = False
        while len(rem) > 2:
            inner_span = sum((s - 1) * st for s, st in rem[:-1])
            if rem[-1][1] > inner_span:
                rem.pop()
                changed = True
            else:
                break
        if len(rem) <= 2:
            break
        g_all = math.gcd(*(st for _, st in rem))
        if g_all > 1:
            rem = [(s, st // g_all) for s, st in rem]
        for k in range(len(rem)):
            g_other = math.gcd(*(rem[j][1] for j in range(len(rem)) if j != k))
            if g_other > 1:
                step_k = g_other // math.gcd(rem[k][1], g_other)
                if step_k >= rem[k][0]:
                    rem.pop(k)
                    changed = True
                    break
    if len(rem) <= 2:
        return False

    # Exact modulo / quotient-bounded shift-peeling across candidate base moduli M = st_i:
    # For `st_i = q_i * M + r_i` (`r_i > 0`), any collision with `sum d_r * r_r = k * M` (`k >= 1`)
    # requires `sum d_r * q_r <= max_zero_q - 1`. If the exact LP upper bound on `sum d_r * r_r`
    # under that quotient budget is `< M`, then `k >= 1` is impossible and any collision forces
    # `sum d_r * r_r == 0` (proving e.g. `(2,)*23` with `(M, M+2**0, ..., M+2**21)` safe all the
    # way down to the exact sharp threshold `M = 4,190,210`, incl. `4,194,303` & `4,194,305`!).
    seen_m: set[int] = set()
    for _, m_base in rem:
        if m_base <= 1 or m_base in seen_m:
            continue
        seen_m.add(m_base)
        zero_dims: list[tuple[int, int]] = []
        rem_pos_qrs: list[tuple[int, int, int]] = []
        rem_neg_swd: list[tuple[int, int, int]] = []
        for s_i, st_i in rem:
            r = st_i % m_base
            if r == 0:
                zero_dims.append((s_i, st_i // m_base))
            else:
                rem_pos_qrs.append((s_i, st_i // m_base, r))
                rem_neg_swd.append((s_i, st_i, m_base - r))
        if not zero_dims or not rem_pos_qrs:
            continue
        max_zero_q = sum((s_z - 1) * q_z for s_z, q_z in zero_dims)

        # Mode 0: positive remainders with exact quotient-budget LP upper bound.
        ub_pos = _max_weighted_diff_under_cap(rem_pos_qrs, max_zero_q - 1)
        if ub_pos < m_base:
            if not _dims_have_internal_overlap([(s_i, r_i) for s_i, _, r_i in rem_pos_qrs]):
                return _dims_have_internal_overlap(zero_dims)

        # Mode 1: negative remainders (`d = M - r`) with exact stride-sum LP upper bound.
        ub_neg = _max_weighted_diff_under_cap(rem_neg_swd, max_zero_q * m_base)
        if ub_neg < m_base:
            if not _dims_have_internal_overlap([(s_i, d_i) for s_i, _, d_i in rem_neg_swd]):
                return _dims_have_internal_overlap(zero_dims)

        # Mode 2: centered mixed-sign remainders when total absolute span `< M`.
        rem_c_abs: list[tuple[int, int]] = []
        span_c = 0
        for s_i, _, r_i in rem_pos_qrs:
            ar = (m_base - r_i) if (r_i * 2 > m_base) else r_i
            span_c += (s_i - 1) * ar
            if span_c >= m_base:
                break
            rem_c_abs.append((s_i, ar))
        else:
            rem_c_abs.sort(key=lambda p: (p[1], p[0]))
            if _is_span_separated_sorted(rem_c_abs):
                return _dims_have_internal_overlap(zero_dims)

    # Exact dominant-dimension residue-bucket & Pigeonhole check (handles arbitrarily large
    # non-overlapping interleaved layouts like `(500001, 2, 2)` stride `(7, 8, 10)` and
    # `(250001, 2, 2, 2)` stride `(11, 12, 13, 15)` in microseconds with zero false positives).
    total_numel = 1
    total_span = 0
    for s, st in rem:
        total_numel *= s
        total_span += (s - 1) * st
    if total_numel > total_span + 1:
        return True

    dom_idx = max(range(len(rem)), key=lambda i: rem[i][0])
    s_p, st_p = rem[dom_idx]
    others = [rem[i] for i in range(len(rem)) if i != dom_idx]
    other_numel = 1
    other_span = 0
    for s, st in others:
        other_numel *= s
        other_span += (s - 1) * st
    if other_numel > st_p and other_span < s_p * st_p:
        return True

    if other_numel <= 4_000_000:
        offsets = torch.zeros((), dtype=torch.int64)
        for s_i, st_i in others:
            offsets = offsets.unsqueeze(-1) + torch.arange(s_i, dtype=torch.int64) * st_i
        flat = offsets.reshape(-1)
        # Two-pass stable sort groups by residue `u % st_p` in ascending `u` order without overflow.
        flat_s = flat[torch.argsort(flat, stable=True)]
        res_s = torch.remainder(flat_s, st_p)
        order_res = torch.argsort(res_s, stable=True)
        flat_g = flat_s[order_res]
        res_g = res_s[order_res]
        same_res = res_g[1:] == res_g[:-1]
        if bool(same_res.any().item()):
            diffs = flat_g[1:][same_res] - flat_g[:-1][same_res]
            if bool(((diffs == 0) | ((diffs // st_p) < s_p)).any().item()):
                return True
        return False
    return True


def _has_internal_storage_overlap(t: torch.Tensor) -> bool:
    """Return True iff two distinct multi-indices in `t` map to the same storage offset (U-FV3-101).

    Exact arithmetic overlap check for arbitrary tensor sizes: permits safe singleton zero strides
    (e.g. shape `(1, 4)` stride `(0, 1)`), large non-overlapping interleaved layouts (e.g.
    shape `(32769, 2)` stride `(2, 3)`), and high-dimensional shifted power-of-two layouts
    (e.g. `(2,)*23` with `(M, M+1, ..., M+2**21)`), while rejecting expanded non-singleton zero
    strides (`(2, 3)` stride `(0, 1)`) and overlapping non-zero strides (`(2, 2)` stride `(1, 1)`).
    """
    if t.numel() <= 1:
        return False
    return _dims_have_internal_overlap([(int(s), int(st)) for s, st in zip(t.shape, t.stride())])


def validate_donor_optimizer_state_dict(
    optimizer: Any,
    saved_leaves_sd: Mapping[str, Any],
    *,
    allow_fresh_leaves: Sequence[str] = ("graft_opt",),
    donor_manifest: OptimizerIdentityManifest | Mapping[str, Any] | None = None,
    current_manifest: OptimizerIdentityManifest | Mapping[str, Any],
    legacy_rank_blob: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail closed for unknown unnamed forks, including shape-compatible layouts."""
    current = (OptimizerIdentityManifest.from_dict(current_manifest)
               if isinstance(current_manifest, Mapping) else current_manifest)
    legacy = donor_manifest is None
    if legacy:
        blob = legacy_rank_blob or {}
        gen = blob.get("fork_gen_id")
        if (gen not in _LEGACY_GENERATIONS or blob.get("fork_step") != _LEGACY_GENERATIONS[gen]
                or blob.get("rank") != current.rank or blob.get("world_size") != current.world_size
                or current.world_size != 8 or not 0 <= current.rank < 8
                or set(saved_leaves_sd) != set(CANONICAL_HYB_DONOR_LEAVES)):
            raise ValueError("Missing optimizer identity manifest for unverified fork")
        donor_manifest = OptimizerIdentityManifest(
            current.rank, current.world_size, CANONICAL_HYB_DONOR_LEAVES,
            tuple(g for g in current.groups if g.leaf_path != "graft_opt"),
        )
        encoded = json.dumps(donor_manifest.to_dict(), sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != _LEGACY_LAYOUT_SHA256[current.rank]:
            raise ValueError("Legacy donor optimizer layout mismatch")
    elif isinstance(donor_manifest, Mapping):
        donor_manifest = OptimizerIdentityManifest.from_dict(donor_manifest)
    if set(donor_manifest.leaf_paths) != set(saved_leaves_sd):
        raise ValueError("Optimizer identity manifest does not cover saved leaves")
    validate_optimizer_identity_manifest(donor_manifest, current, allow_fresh_leaves=allow_fresh_leaves)

    live_leaves = dict(iter_named_optimizer_leaves(optimizer))
    saved_keys = set(saved_leaves_sd.keys())
    live_keys = set(live_leaves.keys())

    unused_saved = saved_keys - live_keys
    if unused_saved:
        raise ValueError(
            f"Saved fork contains donor optimizer leaves absent from live optimizer: {sorted(unused_saved)}"
        )

    fresh = live_keys - saved_keys
    allowed_fresh = set(str(x) for x in allow_fresh_leaves)
    bad_fresh = fresh - allowed_fresh
    if bad_fresh:
        raise ValueError(
            f"Live optimizer has unexpected missing fork state for leaves {sorted(bad_fresh)} "
            f"(allowed fresh={sorted(allowed_fresh)})"
        )

    adam_moments = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
    moment_keys = adam_moments + ("momentum_buffer", "buf")
    for path in sorted(saved_keys):
        sd = saved_leaves_sd[path]
        if not isinstance(sd, Mapping) or "param_groups" not in sd or "state" not in sd:
            raise ValueError(f"Malformed saved optimizer state_dict for leaf {path!r}")
        live_opt = live_leaves[path]
        adam = isinstance(live_opt, (torch.optim.Adam, torch.optim.AdamW)) or type(live_opt).__name__ in (
            "CAdamW", "CautiousAdamW",
        )
        saved_groups = sd["param_groups"]
        live_groups = live_opt.param_groups
        if len(saved_groups) != len(live_groups):
            raise ValueError(
                f"Optimizer leaf {path!r} group count mismatch: "
                f"saved={len(saved_groups)} vs live={len(live_groups)}"
            )
        state_map = sd["state"]
        ids = [pid for group in saved_groups for pid in group["params"]]
        if ids != list(range(len(ids))) or set(state_map) - set(ids):
            raise ValueError(f"Optimizer parameter ID order mismatch on {path!r}")
        for g_idx, (sg, lg) in enumerate(zip(saved_groups, live_groups)):
            if sg.get("group_name") != lg.get("group_name"):
                raise ValueError(f"Saved group name mismatch on {path!r}[{g_idx}]")
            s_pids = sg.get("params", ())
            l_params = lg.get("params", ())
            amsgrad = sg.get("amsgrad", False) or lg.get("amsgrad", False)
            required_moments = adam_moments if amsgrad else adam_moments[:2]
            if len(s_pids) != len(l_params):
                raise ValueError(
                    f"Optimizer leaf {path!r} group[{g_idx}] param count mismatch: "
                    f"saved={len(s_pids)} vs live={len(l_params)}"
                )
            for pos_i, (pid, p_live) in enumerate(zip(s_pids, l_params)):
                st_entry = state_map.get(pid)
                if st_entry is None and not legacy and not adam:
                    continue
                if not isinstance(st_entry, Mapping) or (legacy and not any(
                    isinstance(st_entry.get(k), torch.Tensor) for k in ("exp_avg", "momentum_buffer")
                )):
                    raise ValueError(f"Missing optimizer state on {path!r} parameter {pid}")
                if adam:
                    if not _valid_adam_step(st_entry.get("step")):
                        raise ValueError(f"Missing or invalid Adam step on {path!r} parameter {pid}")
                    for name in required_moments:
                        if not isinstance(st_entry.get(name), torch.Tensor):
                            raise ValueError(f"Missing {name} on {path!r} parameter {pid}")
                for mk in moment_keys:
                    m_t = st_entry.get(mk)
                    if mk in st_entry and (not isinstance(m_t, torch.Tensor) or not torch.isfinite(m_t).all()):
                        raise ValueError(f"Invalid or nonfinite moment {mk!r} on {path!r} parameter {pid}")
                    if m_t is not None and _has_internal_storage_overlap(m_t):
                        raise ValueError(
                            f"Overlapping optimizer moment {mk!r} on {path!r} parameter {pid} "
                            f"(shape={tuple(m_t.shape)}, stride={tuple(m_t.stride())})"
                        )
                    if adam and m_t is not None and mk in adam_moments:
                        dtype = p_live.dtype if p_live.is_floating_point() else torch.float32
                        if m_t.dtype != dtype and not torch.isfinite(m_t.to(dtype)).all():
                            raise ValueError(f"Nonfinite {mk} after cast to {dtype} on {path!r} parameter {pid}")
                    if mk in ("exp_avg_sq", "max_exp_avg_sq") and m_t is not None:
                        if m_t.is_complex() or not (m_t >= 0).all():
                            raise ValueError(f"Invalid second moment {mk!r} on {path!r} parameter {pid}")
                    expected = tuple(p_live.shape)
                    if mk == "momentum_buffer" and type(live_opt).__name__ == "NorMuonOptimizer" and p_live.ndim > 2:
                        expected = (p_live.shape[0], math.prod(p_live.shape[1:]))
                    if isinstance(m_t, torch.Tensor) and tuple(m_t.shape) != expected:
                        raise ValueError(
                            f"Optimizer leaf {path!r} group[{g_idx}] param[{pos_i}] moment {mk!r} "
                            f"shape mismatch: saved={tuple(m_t.shape)} vs expected={expected}"
                        )

    return {
        "loaded_leaves": sorted(saved_keys),
        "fresh_leaves": sorted(fresh),
    }


class GraftAdamW(torch.optim.AdamW):
    """Replicated `graft_opt` AdamW optimizer with full `HybridOptimizer` & non-finite skip integration.

    Being a direct `torch.optim.Optimizer` subclass guarantees `_iter_stateful_optimizer_leaves`
    discovers it at canonical leaf path `"graft_opt"` (`0` `.optimizer` nesting ambiguity).
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.02,
        *,
        skip_on_nonfinite: bool = True,
    ) -> None:
        super().__init__(
            params,
            lr=float(lr),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            weight_decay=float(weight_decay),
            fused=False,
        )
        self.skip_on_nonfinite: bool = bool(skip_on_nonfinite)
        self._fused_clip_scale: torch.Tensor | None = None
        self._skip_next_step: bool = False
        self._preflight_passed = False
        self.last_step_skipped: bool = False
        self.skipped_steps: int = 0
        self.completed_steps: int = 0
        for g in self.param_groups:
            g.setdefault("base_lr", float(g["lr"]))
            g.setdefault("is_graft", True)
            g.setdefault("is_aux", False)

    def _refresh_param_groups(self) -> list[dict[str, Any]]:
        for g in self.param_groups:
            g.setdefault("base_lr", float(g["lr"]))
            g.setdefault("is_graft", True)
            g.setdefault("is_aux", False)
        return self.param_groups

    def set_fused_clip_scale(self, clip_scale: torch.Tensor | None) -> None:
        self._preflight_passed = False
        self._fused_clip_scale = clip_scale

    def set_skip_next_step(self, skip: bool = True) -> None:
        self._preflight_passed = False
        self._skip_next_step = bool(skip)

    def on_precision_switch(self, *_args: Any, **_kwargs: Any) -> int:
        return 0

    def close(self) -> None:
        self._fused_clip_scale = None

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore moments while preserving live `param_groups` dict identities in-place."""
        old_pg_list = self.param_groups
        old_groups = list(old_pg_list)
        hp_before = [{k: v for k, v in g.items() if k != "params"} for g in old_groups]
        super().load_state_dict(state_dict)
        if len(old_groups) == len(self.param_groups):
            for old_g, new_g, hp in zip(old_groups, self.param_groups, hp_before):
                if old_g is not new_g:
                    old_g.clear()
                    old_g.update(new_g)
                old_g.update(hp)
                old_g.setdefault("base_lr", float(old_g["lr"]))
                old_g.setdefault("is_graft", True)
            old_pg_list[:] = old_groups
            self.param_groups = old_pg_list
        else:
            self._refresh_param_groups()

        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                for k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    buf = st.get(k)
                    if isinstance(buf, torch.Tensor):
                        st[k] = buf.detach().to(device=p.device, dtype=p.dtype).clone()
                if "step" in st and isinstance(st["step"], torch.Tensor):
                    st["step"] = st["step"].detach().to(device="cpu", dtype=torch.float32).clone()

    def _finite_checks(self) -> list[torch.Tensor]:
        checks = []
        if self._fused_clip_scale is not None:
            scale = self._fused_clip_scale.detach().reshape(())
            checks.append(torch.isfinite(scale) & (scale > 0))
        if self.skip_on_nonfinite:
            checks.extend(torch.isfinite(p.grad).all() for g in self.param_groups
                          for p in g["params"] if p.grad is not None)
        return checks

    def should_skip(self) -> bool:
        if self._skip_next_step:
            return True
        if self._preflight_passed:
            return False
        checks = self._finite_checks()
        return bool(checks) and not bool(torch.stack(checks).all().item())

    def record_skip(self) -> None:
        self._preflight_passed = False
        self._skip_next_step = False
        self.last_step_skipped = True
        self.skipped_steps += 1

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        loss: float | None = None
        if closure is not None:
            self._preflight_passed = False
            with torch.enable_grad():
                loss = float(closure())

        if self.should_skip():
            self.record_skip()
            return loss

        self._preflight_passed = False
        active = [p for g in self.param_groups for p in g["params"] if p.grad is not None]
        if not active:
            self.last_step_skipped = False
            return loss
        scale = self._fused_clip_scale
        # Use temporary gradients so DDP bucket views are never scaled in place.
        original = [(p, p.grad) for p in active] if scale is not None else []
        try:
            for p, grad in original:
                p.grad = grad * scale
            super().step()
        finally:
            for p, grad in original:
                p.grad = grad
        self.last_step_skipped = False
        self.completed_steps += 1
        return loss


def skip_training_step(graft_opt: GraftAdamW | None, raw_model: nn.Module, loss_accum: torch.Tensor,
                       grad_norm_slot: torch.Tensor | None, clip_scale_slot: torch.Tensor | None,
                       zclip: Any, zclip_pass1_fused: bool, *, distributed: bool) -> bool:
    # All ranks decide before any optimizer, EMA or carry mutation.
    ok = torch.isfinite(loss_accum.reshape(()))
    if grad_norm_slot is not None:
        ok = ok & torch.isfinite(grad_norm_slot)
    else:
        finite_grads = [torch.isfinite(p.grad).all() for p in raw_model.parameters() if p.grad is not None]
        if finite_grads:
            ok = ok & torch.stack(finite_grads).all()
    if clip_scale_slot is not None:
        ok = ok & torch.isfinite(clip_scale_slot) & (clip_scale_slot > 0)
    if graft_opt is not None:
        if getattr(zclip, "is_g18_decoupled", False):
            clip_scale_slot = zclip.adamw.clip_scale
        graft_opt.set_fused_clip_scale(clip_scale_slot if zclip_pass1_fused else None)
        checks = graft_opt._finite_checks()
        if checks:
            ok = ok & torch.stack(checks).all()
        if graft_opt._skip_next_step:
            ok.zero_()
    if getattr(zclip, "last_step_skipped", False):
        ok.zero_()
    bad = (~ok).to(torch.int32)
    if distributed:
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    skip = bool(bad.item())
    if graft_opt is not None:
        # HybridOptimizer checks again before donor mutation, then calls step().
        # Both consume this decision without another device-to-host sync.
        graft_opt._preflight_passed = not skip
    return skip


def build_graft_param_groups(
    partition: Any,
    *,
    lr: float = 3e-4,
    weight_decay: float = 0.02,
) -> list[dict[str, Any]]:
    """Build deterministic `graft_decay` & `graft_no_wd` AdamW parameter groups from `partition.graft_groups`."""
    graft_map: Mapping[str, Sequence[tuple[str, nn.Parameter]]] = (
        getattr(partition, "graft_groups", None) or {}
    )
    decay_entries = list(graft_map.get("graft_decay", ()))
    no_wd_entries = list(graft_map.get("graft_no_wd", ()))

    groups: list[dict[str, Any]] = []
    if decay_entries:
        groups.append(
            {
                "params": [p for _, p in decay_entries],
                "param_names": [n for n, _ in decay_entries],
                "lr": float(lr),
                "base_lr": float(lr),
                "weight_decay": float(weight_decay),
                "group_name": "graft_decay",
                "is_graft": True,
                "is_aux": False,
            }
        )
    if no_wd_entries:
        groups.append(
            {
                "params": [p for _, p in no_wd_entries],
                "param_names": [n for n, _ in no_wd_entries],
                "lr": float(lr),
                "base_lr": float(lr),
                "weight_decay": 0.0,
                "group_name": "graft_no_wd",
                "is_graft": True,
                "is_aux": False,
            }
        )
    return groups


def build_replicated_graft_optimizer(
    partition: Any,
    *,
    lr: float = 3e-4,
    weight_decay: float = 0.02,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    skip_on_nonfinite: bool = True,
) -> GraftAdamW | None:
    """Instantiate replicated `GraftAdamW` if `partition` contains grafted parameters, else `None`."""
    groups = build_graft_param_groups(partition, lr=lr, weight_decay=weight_decay)
    if not groups:
        return None
    return GraftAdamW(
        groups,
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
        skip_on_nonfinite=skip_on_nonfinite,
    )


# =============================================================================
# 3 & 4. DDP-Safe Phase Freeze Mask, Independent Schedules & Split Router Freeze
# =============================================================================


@dataclass
class RouterFreezeStateMachine:
    """Separates reversible `temporary_graft_freeze` from one-way `permanent_cooldown_freeze`.

    Fixes `train_vos.py:17979` where setting `gmoe_bias_frozen_latched = True` during Phase-1
    graft warmup would permanently kill GMoE router & `route_bias` adaptation in Phase 2!
    """

    temporary_graft_freeze: bool = False
    permanent_cooldown_freeze: bool = False

    @property
    def freeze_now(self) -> bool:
        return bool(self.temporary_graft_freeze or self.permanent_cooldown_freeze)

    def set_temporary_graft_freeze(self, active: bool) -> bool:
        self.temporary_graft_freeze = bool(active)
        return self.freeze_now

    def latch_permanent_cooldown_freeze(self) -> bool:
        self.permanent_cooldown_freeze = True
        return True

    def update(self, *, temporary_graft_freeze: bool, cooldown_freeze_trigger: bool) -> bool:
        self.temporary_graft_freeze = bool(temporary_graft_freeze)
        if cooldown_freeze_trigger:
            self.permanent_cooldown_freeze = True
        return self.freeze_now

    def state_dict(self) -> dict[str, bool]:
        return {
            "temporary_graft_freeze": bool(self.temporary_graft_freeze),
            "permanent_cooldown_freeze": bool(self.permanent_cooldown_freeze),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.temporary_graft_freeze = bool(state.get("temporary_graft_freeze", False))
        if bool(state.get("permanent_cooldown_freeze", False)):
            self.permanent_cooldown_freeze = True


@dataclass(frozen=True)
class GraftPhaseScheduleConfig:
    """3-Phase GMoE-safe fast-grafting schedule preserving relative per-group donor `base_lr` ratios."""

    fork_step: int = 0
    added_steps: int = 18_000
    phase1_freeze_steps: int = 1_500
    cooldown_steps: int = 3_500
    donor_lr_scale: float = 0.15
    donor_router_lr_scale: float = 0.05
    graft_min_lr_ratio: float = 1.0 / 30.0
    donor_min_lr_ratio: float = 1.0 / 30.0
    decouple_router_freeze: bool = False

    def __post_init__(self) -> None:
        if self.added_steps < 1:
            raise ValueError(f"added_steps must be >= 1, got {self.added_steps}")
        if self.phase1_freeze_steps < 0 or self.cooldown_steps < 0:
            raise ValueError("phase1_freeze_steps and cooldown_steps must be >= 0")
        if self.phase1_freeze_steps + self.cooldown_steps > self.added_steps:
            raise ValueError(
                f"phase1_freeze_steps ({self.phase1_freeze_steps}) + cooldown_steps "
                f"({self.cooldown_steps}) exceeds added_steps ({self.added_steps})"
            )


def make_graft_schedule(args: argparse.Namespace, fork_step: int, total_steps: int,
                        permanent_freeze: bool) -> GraftScheduleController | None:
    if not args.fork_allow_graft or total_steps <= fork_step:
        return None
    return GraftScheduleController(
        GraftPhaseScheduleConfig(
            fork_step=fork_step,
            added_steps=total_steps - fork_step,
            phase1_freeze_steps=args.graft_phase1_freeze_steps,
            cooldown_steps=args.graft_cooldown_steps,
            donor_lr_scale=args.graft_donor_lr_scale,
            donor_router_lr_scale=args.graft_donor_router_lr_scale,
            graft_min_lr_ratio=args.min_lr_ratio,
            donor_min_lr_ratio=args.min_lr_ratio,
            decouple_router_freeze=bool(getattr(args, "graft_decouple_router_freeze", False)),
        ),
        router_freeze=RouterFreezeStateMachine(permanent_cooldown_freeze=permanent_freeze),
    )


class GraftScheduleController:
    """Drives DDP-safe `donor_update_enabled`, `RouterFreezeStateMachine`, and differential LRs."""

    def __init__(
        self,
        config: GraftPhaseScheduleConfig,
        *,
        router_freeze: RouterFreezeStateMachine | None = None,
    ) -> None:
        self.config = config
        self.router_freeze = router_freeze if router_freeze is not None else RouterFreezeStateMachine()

    def compute_step_factors(self, global_step: int, *, external_cooldown_freeze: bool = False) -> dict[str, Any]:
        cfg = self.config
        local_step = max(1, int(global_step) - int(cfg.fork_step))
        cd_start = cfg.added_steps - cfg.cooldown_steps

        in_phase1 = cfg.phase1_freeze_steps > 0 and local_step <= cfg.phase1_freeze_steps
        in_phase3 = cfg.cooldown_steps > 0 and local_step > cd_start

        if in_phase1:
            phase = "phase1_frozen_warmup"
            donor_update_enabled = False
            graft_mult = float(local_step) / float(max(1, cfg.phase1_freeze_steps))
            donor_mult = 0.0
            router_mult = 0.0
        elif not in_phase3:
            phase = "phase2_coadapt"
            donor_update_enabled = True
            graft_mult = 1.0
            donor_mult = float(cfg.donor_lr_scale)
            router_mult = float(cfg.donor_router_lr_scale)
        else:
            phase = "phase3_cooldown"
            donor_update_enabled = True
            cd_pos = min(1.0, max(0.0, float(local_step - cd_start) / float(max(1, cfg.cooldown_steps))))
            cos_w = 0.5 * (1.0 + math.cos(math.pi * cd_pos))
            graft_mult = float(cfg.graft_min_lr_ratio) + (1.0 - float(cfg.graft_min_lr_ratio)) * cos_w
            donor_decay = float(cfg.donor_min_lr_ratio) + (1.0 - float(cfg.donor_min_lr_ratio)) * cos_w
            donor_mult = float(cfg.donor_lr_scale) * donor_decay
            router_mult = (
                float(cfg.donor_router_lr_scale) * donor_decay
                if cfg.decouple_router_freeze
                else 0.0
            )

        cooldown_trigger = (
            bool(external_cooldown_freeze)
            if cfg.decouple_router_freeze
            else bool(in_phase3 or external_cooldown_freeze)
        )
        freeze_router_now = self.router_freeze.update(
            temporary_graft_freeze=in_phase1,
            cooldown_freeze_trigger=cooldown_trigger,
        )
        if cfg.decouple_router_freeze:
            # Unified router freeze policy: router optimizer moments, route-bias updates, and EMA
            # shadows freeze together whenever router freeze triggers OR router_lr_mult <= 0.0.
            effective_freeze = bool(freeze_router_now or router_mult <= 0.0)
            router_update_enabled = not effective_freeze
            if effective_freeze:
                router_mult = 0.0
        else:
            effective_freeze = freeze_router_now
            router_update_enabled = True
            if freeze_router_now:
                router_mult = 0.0

        return {
            "phase": phase,
            "local_step": local_step,
            "donor_update_enabled": donor_update_enabled,
            "router_update_enabled": router_update_enabled,
            "graft_lr_mult": graft_mult,
            "donor_lr_mult": donor_mult,
            "router_lr_mult": router_mult,
            "freeze_router_now": effective_freeze,
            "temporary_graft_freeze": self.router_freeze.temporary_graft_freeze,
            "permanent_cooldown_freeze": self.router_freeze.permanent_cooldown_freeze,
        }

    def apply_to_optimizer(
        self,
        optimizer: Any,
        global_step: int,
        *,
        stage_lr_mult: float = 1.0,
        external_cooldown_freeze: bool = False,
        gmoe_buf_shadow: Any | None = None,
    ) -> dict[str, Any]:
        """Apply DDP-safe phase freeze mask + independent graft/donor relative group LRs in-place."""
        info = self.compute_step_factors(global_step, external_cooldown_freeze=external_cooldown_freeze)
        donor_en = bool(info["donor_update_enabled"])
        set_donor_fn = getattr(optimizer, "set_donor_update_enabled", None)
        if callable(set_donor_fn):
            set_donor_fn(donor_en)
        elif hasattr(optimizer, "donor_update_enabled"):
            optimizer.donor_update_enabled = donor_en

        router_en = bool(info.get("router_update_enabled", True))
        set_router_fn = getattr(optimizer, "set_router_update_enabled", None)
        if callable(set_router_fn):
            set_router_fn(router_en)
        elif hasattr(optimizer, "router_update_enabled"):
            optimizer.router_update_enabled = router_en

        for pg in getattr(optimizer, "param_groups", ()) or ():
            base_lr = float(pg.setdefault("base_lr", float(pg["lr"])))
            g_name = str(pg.get("group_name", ""))
            is_graft = bool(pg.get("is_graft", False)) or g_name.startswith("graft_")
            if is_graft:
                pg["lr"] = base_lr * float(info["graft_lr_mult"])
            elif g_name == "aux_router":
                # Never multiply `aux_router` by `stage_lr_mult` (`#1178` §1.2)
                pg["lr"] = base_lr * float(info["router_lr_mult"])
            else:
                pg["lr"] = base_lr * float(info["donor_lr_mult"]) * float(stage_lr_mult)

        if gmoe_buf_shadow is not None and hasattr(gmoe_buf_shadow, "set_route_bias_frozen"):
            try:
                gmoe_buf_shadow.set_route_bias_frozen(
                    bool(info["freeze_router_now"]),
                    permanent=bool(info["permanent_cooldown_freeze"]),
                )
            except TypeError:
                if bool(info["permanent_cooldown_freeze"]):
                    gmoe_buf_shadow.set_route_bias_frozen(True)

        return info


# =============================================================================
# 5. Sequential Chunk-Carry Manager & Matched Sequential Sampler (`A0` Parity)
# =============================================================================


@dataclass(frozen=True)
class ChunkStreamKey:
    """Strict 5-tuple recurrent carry key preventing cross-video/object/aug/rank/stream aliasing."""

    video_id: str
    obj_id: int
    aug_id: int
    rank: int
    stream_idx: int

    def to_tuple(self) -> tuple[str, int, int, int, int]:
        return (str(self.video_id), int(self.obj_id), int(self.aug_id), int(self.rank), int(self.stream_idx))

    @classmethod
    def from_tuple(cls, tup: Sequence[Any]) -> "ChunkStreamKey":
        if not isinstance(tup, (tuple, list)) or len(tup) != 5:
            raise ValueError("ChunkStreamKey tuple must have exact arity 5")
        if not isinstance(tup[0], str):
            raise ValueError("ChunkStreamKey video_id must be a string")
        return cls(
            video_id=tup[0],
            obj_id=_require_strict_int(tup[1], "ChunkStreamKey obj_id must be an integer"),
            aug_id=_require_strict_int(tup[2], "ChunkStreamKey aug_id must be an integer"),
            rank=_require_strict_int(tup[3], "ChunkStreamKey rank must be an integer"),
            stream_idx=_require_strict_int(tup[4], "ChunkStreamKey stream_idx must be an integer"),
        )


def clone_detached_tree(obj: Any) -> Any:
    """Recursively `.detach().clone()` all Tensor leaves so carried storage NEVER aliases autograd buffers."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: clone_detached_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clone_detached_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(clone_detached_tree(v) for v in obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        cls = type(obj)
        fields_dict = {f.name: clone_detached_tree(getattr(obj, f.name)) for f in obj.__dataclass_fields__.values()}
        return cls(**fields_dict)
    return obj


def collect_tensor_storage_ptrs(obj: Any) -> set[int]:
    """Return all underlying `untyped_storage().data_ptr()` addresses in `obj` (for aliasing assertions)."""
    ptrs: set[int] = set()

    def _visit(x: Any) -> None:
        if isinstance(x, torch.Tensor):
            ptrs.add(int(x.untyped_storage().data_ptr()))
        elif isinstance(x, Mapping):
            for v in x.values():
                _visit(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                _visit(v)
        elif is_dataclass(x) and not isinstance(x, type):
            for f in x.__dataclass_fields__.values():
                _visit(getattr(x, f.name))

    _visit(obj)
    return ptrs


_REPLAY_TLS = threading.local()


def is_checkpoint_or_aux_replay_active() -> bool:
    """Return `True` inside activation-checkpoint backward recomputation or explicit `replay_guard()`."""
    return int(getattr(_REPLAY_TLS, "depth", 0)) > 0 or torch._C._current_graph_task_id() >= 0


@contextlib.contextmanager
def suppress_carry_staging_guard() -> Iterator[None]:
    """Explicitly suppress recurrent carry staging during auxiliary `no_grad` passes or replay."""
    _REPLAY_TLS.depth = int(getattr(_REPLAY_TLS, "depth", 0)) + 1
    try:
        yield
    finally:
        _REPLAY_TLS.depth = max(0, int(getattr(_REPLAY_TLS, "depth", 1)) - 1)


@dataclass
class CarriedStreamEntry:
    """Rank-local committed recurrent stream entry."""

    key: ChunkStreamKey
    orig_prompt_mask: torch.Tensor
    bank_state: Any | None
    chunk_idx: int
    last_timestamp: int
    updated_at_step: int


class SequentialChunkCarryManager:
    """Transactional rank-local sequential chunk-carry store (`A0` prompt-carry + `A1/A2` state-carry).

    Invariants enforced:
      - Keyed strictly by `ChunkStreamKey(video_id, obj_id, aug_id, rank, stream_idx)`.
      - Preserves chunk-0 `orig_prompt_mask` across all continuation chunks (`0` artificial re-prompting).
      - Every tensor stored AND every tensor returned is `.detach().clone()`d (`0` autograd storage aliasing).
      - Two-phase `stage_outgoing` -> `commit_step` / `rollback_step` discards updates on non-finite steps.
      - Per-`(step_id, micro_step, key)` idempotency + `suppress_carry_staging_guard()` prevents
        activation-checkpoint recomputation or auxiliary `no_grad` passes from committing state twice.
    """

    def __init__(
        self,
        *,
        rank: int = 0,
        carry_state_enabled: bool = True,
        preserve_original_prompt: bool = True,
        max_streams: int = 256,
    ) -> None:
        self.rank: int = int(rank)
        self.carry_state_enabled: bool = bool(carry_state_enabled)
        self.preserve_original_prompt: bool = bool(preserve_original_prompt)
        self.max_streams: int = max(1, int(max_streams))

        self._committed: dict[ChunkStreamKey, CarriedStreamEntry] = {}
        self._staged: dict[ChunkStreamKey, CarriedStreamEntry] = {}
        self._staged_tokens: set[tuple[int, int, ChunkStreamKey]] = set()
        self._active_step_id: int = 0
        self.num_commits: int = 0
        self.num_rollbacks: int = 0
        self.num_replays_ignored: int = 0

    @contextlib.contextmanager
    def replay_guard(self) -> Iterator[None]:
        with suppress_carry_staging_guard():
            yield

    def begin_step(self, step_id: int) -> None:
        self._active_step_id = int(step_id)
        self._staged.clear()
        self._staged_tokens.clear()

    def reset_stream(self, key: ChunkStreamKey) -> None:
        self._committed.pop(key, None)
        self._staged.pop(key, None)

    def clear(self) -> None:
        self._committed.clear()
        self._staged.clear()
        self._staged_tokens.clear()

    def _validate_key_rank(self, key: ChunkStreamKey) -> None:
        if int(key.rank) != self.rank:
            raise ValueError(
                f"Cross-rank carry access forbidden: key.rank={key.rank} != manager.rank={self.rank}"
            )

    def lookup_incoming(
        self,
        key: ChunkStreamKey,
        *,
        current_prompt_mask: torch.Tensor,
        first_frame_timestamp: int | None = None,
        force_new_episode: bool = False,
    ) -> tuple[torch.Tensor, Any | None, bool]:
        """Return `(effective_prompt_mask, cloned_incoming_bank_state, is_continuation)`."""
        self._validate_key_rank(key)
        entry = None if force_new_episode else self._committed.get(key)

        if (
            entry is not None
            and first_frame_timestamp is not None
            and int(first_frame_timestamp) <= int(entry.last_timestamp)
        ):
            # Non-monotonic timestamp indicates a new episode / wrapped video cursor -> reset cleanly!
            entry = None

        if entry is None:
            return current_prompt_mask.detach().clone(), None, False

        eff_prompt = (
            entry.orig_prompt_mask.detach().clone().to(
                device=current_prompt_mask.device, dtype=current_prompt_mask.dtype
            )
            if self.preserve_original_prompt
            else current_prompt_mask.detach().clone()
        )
        carried_state = (
            clone_detached_tree(entry.bank_state)
            if (self.carry_state_enabled and entry.bank_state is not None)
            else None
        )
        return eff_prompt, carried_state, True

    def stage_outgoing(
        self,
        key: ChunkStreamKey,
        next_bank_state: Any | None,
        *,
        prompt_mask: torch.Tensor,
        frame_timestamps: Sequence[int] | torch.Tensor | None = None,
        step_id: int | None = None,
        micro_step: int = 0,
        is_new_episode: bool = False,
    ) -> bool:
        """Stage a detached+cloned carry update for `key`. Returns `False` if suppressed as a replay."""
        self._validate_key_rank(key)
        if is_checkpoint_or_aux_replay_active():
            self.num_replays_ignored += 1
            return False

        eff_step = self._active_step_id if step_id is None else int(step_id)
        dedup_token = (eff_step, int(micro_step), key)
        if dedup_token in self._staged_tokens:
            # Activation checkpoint backward recomputation re-ran forward for the same (step, micro_step, key)!
            self.num_replays_ignored += 1
            return False

        prev = None if is_new_episode else (self._staged.get(key) or self._committed.get(key))
        if frame_timestamps is not None:
            if isinstance(frame_timestamps, torch.Tensor):
                ts_list = [int(v) for v in frame_timestamps.detach().reshape(-1).cpu().tolist()]
            else:
                ts_list = [int(v) for v in frame_timestamps]
            if len(ts_list) >= 2 and any(ts_list[i] <= ts_list[i - 1] for i in range(1, len(ts_list))):
                raise ValueError(f"Non-causal intra-chunk frame_timestamps: {ts_list}")
            first_ts = ts_list[0] if ts_list else 0
            last_ts = ts_list[-1] if ts_list else 0
        else:
            first_ts = 0 if prev is None else (prev.last_timestamp + 1)
            last_ts = first_ts

        if prev is not None and first_ts <= prev.last_timestamp:
            prev = None

        orig_prompt = (
            prev.orig_prompt_mask.detach().clone()
            if (prev is not None and self.preserve_original_prompt)
            else prompt_mask.detach().clone()
        )
        cloned_state = (
            clone_detached_tree(next_bank_state)
            if (self.carry_state_enabled and next_bank_state is not None)
            else None
        )
        next_chunk_idx = 0 if prev is None else (prev.chunk_idx + 1)

        self._staged_tokens.add(dedup_token)
        self._staged[key] = CarriedStreamEntry(
            key=key,
            orig_prompt_mask=orig_prompt,
            bank_state=cloned_state,
            chunk_idx=next_chunk_idx,
            last_timestamp=int(last_ts),
            updated_at_step=eff_step,
        )
        return True

    def commit_step(self) -> int:
        """Atomically promote staged carry entries into `_committed` after a valid finite step."""
        n = len(self._staged)
        for k, entry in self._staged.items():
            self._committed[k] = entry
        self._staged.clear()
        self._staged_tokens.clear()

        while len(self._committed) > self.max_streams:
            oldest_key = min(self._committed, key=lambda kk: self._committed[kk].updated_at_step)
            self._committed.pop(oldest_key, None)

        self.num_commits += 1
        return n

    def rollback_step(self) -> int:
        """Discard all staged carry updates on a skipped/non-finite optimization step."""
        n = len(self._staged)
        self._staged.clear()
        self._staged_tokens.clear()
        self.num_rollbacks += 1
        return n

    def state_dict(self) -> dict[str, Any]:
        entries = []
        for k, ent in self._committed.items():
            entries.append(
                {
                    "key": k.to_tuple(),
                    "orig_prompt_mask": ent.orig_prompt_mask.detach().cpu().clone(),
                    "bank_state": clone_detached_tree(ent.bank_state),
                    "chunk_idx": int(ent.chunk_idx),
                    "last_timestamp": int(ent.last_timestamp),
                    "updated_at_step": int(ent.updated_at_step),
                }
            )
        return {
            "rank": self.rank,
            "carry_state_enabled": self.carry_state_enabled,
            "preserve_original_prompt": self.preserve_original_prompt,
            "num_commits": self.num_commits,
            "num_rollbacks": self.num_rollbacks,
            "entries": entries,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        saved_rank = _require_strict_int(state.get("rank", self.rank), "Carry manager rank invalid on resume")
        if saved_rank != self.rank:
            raise ValueError(
                f"Carry manager rank mismatch: saved={state.get('rank')} vs current={self.rank}"
            )
        num_commits = _require_strict_int(
            state.get("num_commits", 0), "Carry manager num_commits invalid on resume"
        )
        num_rollbacks = _require_strict_int(
            state.get("num_rollbacks", 0), "Carry manager num_rollbacks invalid on resume"
        )
        if num_commits < 0 or num_rollbacks < 0:
            raise ValueError("Carry manager counters must be non-negative")
        parsed_entries: list[tuple[ChunkStreamKey, CarriedStreamEntry]] = []
        for raw_ent in state.get("entries", ()):
            key = ChunkStreamKey.from_tuple(raw_ent["key"])
            self._validate_key_rank(key)
            parsed_entries.append(
                (
                    key,
                    CarriedStreamEntry(
                        key=key,
                        orig_prompt_mask=raw_ent["orig_prompt_mask"].detach().clone(),
                        bank_state=clone_detached_tree(raw_ent.get("bank_state")),
                        chunk_idx=_require_strict_int(raw_ent["chunk_idx"], "Carry entry chunk_idx invalid"),
                        last_timestamp=_require_strict_int(
                            raw_ent["last_timestamp"], "Carry entry last_timestamp invalid"
                        ),
                        updated_at_step=_require_strict_int(
                            raw_ent["updated_at_step"], "Carry entry updated_at_step invalid"
                        ),
                    ),
                )
            )
        self.clear()
        self.num_commits = num_commits
        self.num_rollbacks = num_rollbacks
        for key, ent in parsed_entries:
            self._committed[key] = ent


@dataclass(frozen=True)
class VideoObjectRecord:
    """Metadata record for deterministic multi-chunk sequential sampling."""

    video_id: str
    obj_id: int
    num_frames: int
    # Sampling metadata is absent from old checkpoints. Identity is unchanged.
    dataset_name: str = field(default="", compare=False)
    # Validated maximal contiguous runs `(run_start, run_span)` in absolute recording indices.
    # Empty tuple preserves legacy relative `[0 .. num_frames - 1]` behavior.
    valid_runs: tuple[tuple[int, int], ...] = field(default=(), compare=False)

    def domain(self) -> str:
        if self.dataset_name:
            return self.dataset_name
        try:
            parts = json.loads(self.video_id)
        except ValueError:
            return ""
        return str(parts[0]) if isinstance(parts, list) and parts else ""


def _episode_length(t: int, chunks: int, frontier: int) -> int:
    if not isinstance(frontier, int) or not 0 <= frontier < t:
        raise ValueError(f"Expected 0 <= frontier < {t}, got {frontier}")
    return t + (chunks - 1) * (frontier or t)


def _build_episode_chunks(
    run_start: int,
    total_f: int,
    *,
    t_len: int,
    num_chunks: int,
    frontier: int,
    absolute_runs: bool,
) -> tuple[tuple[int, ...], ...]:
    """Deterministically build the exact chunk index schedule for a run `(run_start, total_f)`."""
    ep_len = _episode_length(t_len, num_chunks, frontier)
    if total_f < ep_len:
        raise ValueError(f"Run span {total_f} < required episode length {ep_len}")

    def spread(lo: int, hi: int, length: int) -> tuple[int, ...]:
        pts = torch.linspace(float(lo), float(hi), steps=length).round().to(torch.int64).tolist()
        for j in range(1, length):
            pts[j] = max(pts[j], pts[j - 1] + 1)
        return tuple(pts)

    if frontier:
        pts = spread(run_start, run_start + total_f - 1, ep_len)
        return tuple(
            (pts[0],) + pts[c * frontier + 1 : c * frontier + t_len]
            for c in range(num_chunks)
        )
    span = total_f // num_chunks
    if absolute_runs:
        return tuple(
            (run_start,)
            + spread(
                run_start + c * span,
                run_start + (total_f if c == num_chunks - 1 else (c + 1) * span) - 1,
                t_len,
            )[1:]
            for c in range(num_chunks)
        )
    return tuple(
        spread(
            c * span,
            (total_f if c == num_chunks - 1 else (c + 1) * span) - 1,
            t_len,
        )
        for c in range(num_chunks)
    )


@dataclass(frozen=True)
class StreamChunkAssignment:
    """Single batch-slot chunk assignment emitted identically for `A0` and `A1a..A2`."""

    key: ChunkStreamKey
    chunk_idx: int
    num_chunks: int
    frame_indices: tuple[int, ...]
    is_continuation: bool


class MatchedSequentialChunkSampler:
    """Deterministic sequential multi-chunk sampler providing exact data-order parity for `A0` vs `A1..A2`.

    Partitions `round(batch_size * carry_frac)` microbatch stream slots per rank into `num_chunks`-step
    monotonically advancing spread windows over the same `(video_id, obj_id, aug_id)` episode, while
    remaining slots draw fresh single-chunk clips (`num_chunks = 1`). Because sampling depends ONLY on
    `(seed, rank, step)`, `A0` (`objbank_mode="none"`) and `A1a..A2` consume the exact same clips in
    the exact same order.
    """

    def __init__(
        self,
        records: Sequence[VideoObjectRecord],
        *,
        rank: int = 0,
        batch_size: int = 2,
        t_len: int = 16,
        num_chunks: int = 3,
        carry_frac: float = 0.5,
        seed: int = 303,
        dataset_weights: Mapping[str, float] | None = None,
        frontier: int = 0,
    ) -> None:
        if not records:
            raise ValueError("MatchedSequentialChunkSampler requires at least one VideoObjectRecord")
        if batch_size < 1 or t_len < 2 or num_chunks < 1:
            raise ValueError(f"Invalid sampler geometry: B={batch_size}, T={t_len}, chunks={num_chunks}")
        self.records: tuple[VideoObjectRecord, ...] = tuple(records)
        self.rank: int = int(rank)
        self.batch_size: int = int(batch_size)
        self.t_len: int = int(t_len)
        self.num_chunks: int = int(num_chunks)
        self.carry_slots: int = min(
            self.batch_size, max(0, int(round(float(self.batch_size) * float(carry_frac))))
        )
        if not 0.0 <= carry_frac <= 1.0:
            raise ValueError("carry_frac must be in [0, 1]")
        self.frontier = frontier
        length = _episode_length(t_len, num_chunks, frontier)
        self._long_records = tuple(r for r in self.records if r.num_frames >= length)
        if self.carry_slots and not self._long_records:
            raise ValueError("No recording is long enough for sequential carry")
        if any(r.num_frames < t_len for r in self.records):
            raise ValueError("Recording shorter than one chunk")
        self.seed: int = int(seed)

        self._domain_pools = {}
        if dataset_weights:
            for multi, pool in ((False, self.records), (True, self._long_records)):
                if not pool:
                    continue
                groups: dict[str, list[VideoObjectRecord]] = {}
                for rec in pool:
                    groups.setdefault(rec.domain(), []).append(rec)
                weights = torch.tensor(
                    [max(0.0, float(dataset_weights.get(d, 0.0))) for d in groups],
                    dtype=torch.float64, device="cpu",
                )
                if weights.sum() <= 0:
                    weights.fill_(1)
                self._domain_pools[multi] = (tuple(groups.values()), weights / weights.sum())

        self._cursor: int = 0
        self._last_chunk_idx: int | None = None
        self._quota_resets: int = 0
        self._reset_cursors: list[int] = []
        self._active_episodes: dict[int, tuple[VideoObjectRecord, int, int, tuple[tuple[int, ...], ...]]] = {}

    def _draw_episode(
        self, slot_idx: int, episode_counter: int, multi_chunk: bool, remaining: Mapping[str, int] | None = None,
    ) -> tuple[VideoObjectRecord, int, tuple[tuple[int, ...], ...]]:
        gen = torch.Generator(device="cpu")
        mix_seed = (
            (self.seed * 1_000_003)
            ^ (self.rank * 97_531)
            ^ (slot_idx * 7_919)
            ^ (episode_counter * 104_729)
        ) & 0x7FFF_FFFF_FFFF_FFFF
        gen.manual_seed(int(mix_seed))

        pool = self._long_records if multi_chunk else self.records
        if self._domain_pools:
            groups, probs = self._domain_pools[multi_chunk]
            if remaining is not None:
                eligible = torch.tensor([remaining[g[0].domain()] > 0 for g in groups], device="cpu")
                probs = probs * eligible
                if not probs.any():
                    probs = eligible.double()
            pool = groups[int(torch.multinomial(probs, 1, generator=gen).item())]
        elif remaining is not None and min(remaining.values()) <= 0:
            pool = tuple(r for r in pool if remaining[r.domain()] > 0)
        rec = pool[int(torch.randint(0, len(pool), (1,), generator=gen).item())]
        aug_id = int(torch.randint(1, 1_000_000, (1,), generator=gen).item())

        n_c = self.num_chunks if multi_chunk else 1
        ep_len = _episode_length(self.t_len, n_c, self.frontier)
        if rec.valid_runs:
            elig_runs = [r for r in rec.valid_runs if r[1] >= ep_len]
            if not elig_runs:
                raise ValueError(f"Record {rec.obj_id} has no validated run with >= {ep_len} frames")
            if len(elig_runs) == 1:
                run_start, total_f = elig_runs[0]
            else:
                run_start, total_f = elig_runs[int(torch.randint(0, len(elig_runs), (1,), generator=gen).item())]
        else:
            run_start, total_f = 0, int(rec.num_frames)

        chunks = _build_episode_chunks(
            run_start,
            total_f,
            t_len=self.t_len,
            num_chunks=n_c,
            frontier=self.frontier,
            absolute_runs=bool(rec.valid_runs),
        )
        return rec, aug_id, chunks

    def next_batch_assignments(self, remaining: dict[str, int] | None = None) -> list[StreamChunkAssignment]:
        """Advance one step, allocating from a private snapshot of available quotas."""
        if remaining is not None:
            needed = Counter(ep[0].domain() for ep in self._active_episodes.values())
            if any(remaining[d] < count for d, count in needed.items()):
                # Carry rows must share one chunk index and one bank layout.
                if self._active_episodes:
                    self._quota_resets += 1
                    self._reset_cursors.append(int(self._cursor))
                self._active_episodes.clear()
        step_idx = self._cursor
        self._cursor += 1
        out: list[StreamChunkAssignment] = []

        for slot in range(self.batch_size):
            is_carry_slot = slot < self.carry_slots and self.num_chunks > 1
            ep = self._active_episodes.get(slot)
            if ep is None:
                rec, aug_id, chunks = self._draw_episode(slot, step_idx, is_carry_slot, remaining)
                c_idx = 0
            else:
                rec, aug_id, prev_c_idx, chunks = ep
                c_idx = prev_c_idx + 1
                if c_idx >= len(chunks):
                    rec, aug_id, chunks = self._draw_episode(slot, step_idx, is_carry_slot, remaining)
                    c_idx = 0

            if remaining is not None:
                remaining[rec.domain()] -= 1
            if len(chunks) > 1 and c_idx + 1 < len(chunks):
                self._active_episodes[slot] = (rec, aug_id, c_idx, chunks)
            else:
                self._active_episodes.pop(slot, None)

            key = ChunkStreamKey(
                video_id=rec.video_id,
                obj_id=rec.obj_id,
                aug_id=aug_id,
                rank=self.rank,
                stream_idx=slot,
            )
            out.append(
                StreamChunkAssignment(
                    key=key,
                    chunk_idx=c_idx,
                    num_chunks=len(chunks),
                    frame_indices=chunks[c_idx],
                    is_continuation=(c_idx > 0),
                )
            )
        if out and self.carry_slots > 0:
            self._last_chunk_idx = int(out[0].chunk_idx)
        return out

    def state_dict(self) -> dict[str, Any]:
        active: dict[int, dict[str, Any]] = {}
        for k, v in self._active_episodes.items():
            rec_dict = asdict(v[0])
            if rec_dict.get("valid_runs"):
                rec_dict["valid_runs"] = [list(r) for r in rec_dict["valid_runs"]]
            else:
                rec_dict.pop("valid_runs", None)
            active[int(k)] = {
                "record": rec_dict,
                "aug_id": int(v[1]),
                "c_idx": int(v[2]),
                "chunks": [list(ch) for ch in v[3]],
            }
        return {
            "cursor": self._cursor,
            "last_chunk_idx": self._last_chunk_idx,
            "quota_resets": self._quota_resets,
            "reset_cursors": list(self._reset_cursors),
            "active_episodes": active,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._cursor = _require_strict_int(state["cursor"], "Sequential carry sampler cursor invalid on resume")
        if self._cursor < 0:
            raise ValueError("Sequential carry sampler cursor invalid on resume")
        if "last_chunk_idx" in state and state["last_chunk_idx"] is not None:
            self._last_chunk_idx = _require_strict_int(
                state["last_chunk_idx"], "Sequential carry sampler last_chunk_idx invalid on resume"
            )
            if not (0 <= self._last_chunk_idx < self.num_chunks):
                raise ValueError("Sequential carry sampler last_chunk_idx out of range on resume")
        else:
            self._last_chunk_idx = None
        if "quota_resets" in state:
            self._quota_resets = _require_strict_int(
                state["quota_resets"], "Sequential carry sampler quota_resets invalid on resume"
            )
            if self._quota_resets < 0 or self._quota_resets > self._cursor:
                raise ValueError("Sequential carry sampler quota_resets out of range on resume")
        else:
            self._quota_resets = 0
        if "reset_cursors" in state:
            raw_rc = state["reset_cursors"]
            if not isinstance(raw_rc, (list, tuple)):
                raise ValueError("Sequential carry sampler reset_cursors invalid on resume")
            parsed_rc: list[int] = []
            prev_start = 0
            for r_raw in raw_rc:
                r_val = _require_strict_int(r_raw, "Sequential carry sampler reset_cursors invalid on resume")
                if self.num_chunks <= 1 or not (prev_start < r_val < self._cursor):
                    raise ValueError("Sequential carry sampler reset_cursors out of range on resume")
                if (r_val - prev_start) % self.num_chunks == 0:
                    raise ValueError("Sequential carry sampler reset_cursors at episode boundary on resume")
                parsed_rc.append(r_val)
                prev_start = r_val
            if "quota_resets" in state and len(parsed_rc) != self._quota_resets:
                raise ValueError("Sequential carry sampler quota_resets disagrees with reset_cursors on resume")
            self._reset_cursors = parsed_rc
            self._quota_resets = len(parsed_rc)
        else:
            self._reset_cursors = []
        self._active_episodes.clear()
        for k_raw, ep_raw in state.get("active_episodes", {}).items():
            slot_i = _require_strict_int(k_raw, "Sequential carry slot key invalid on resume")
            rec_raw = dict(ep_raw["record"])
            if not isinstance(rec_raw.get("video_id"), str):
                raise ValueError("Sequential recording video_id invalid on resume")
            if "dataset_name" in rec_raw and not isinstance(rec_raw["dataset_name"], str):
                raise ValueError("Sequential recording dataset_name invalid on resume")
            rec_raw["obj_id"] = _require_strict_int(rec_raw["obj_id"], "Sequential recording obj_id invalid on resume")
            rec_raw["num_frames"] = _require_strict_int(
                rec_raw["num_frames"], "Sequential recording num_frames invalid on resume"
            )
            if "valid_runs" in rec_raw:
                rec_raw["valid_runs"] = tuple(
                    (
                        _require_strict_int(a, "Sequential recording valid_runs invalid on resume"),
                        _require_strict_int(b, "Sequential recording valid_runs invalid on resume"),
                    )
                    for a, b in rec_raw["valid_runs"]
                )
            rec = VideoObjectRecord(**rec_raw)
            chunks = tuple(
                tuple(_require_strict_int(x, "Sequential recording run offsets invalid on resume") for x in ch)
                for ch in ep_raw["chunks"]
            )
            self._active_episodes[slot_i] = (
                rec,
                _require_strict_int(ep_raw["aug_id"], "Sequential recording aug_id invalid on resume"),
                _require_strict_int(ep_raw["c_idx"], "Sequential recording chunk index invalid on resume"),
                chunks,
            )


def _strict_geometry_equal(a: Sequence[Any], b: Sequence[Any]) -> bool:
    """Strict type-safe geometry tuple equality (rejects bool-vs-int and float-vs-int coercions)."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if isinstance(y, bool):
            if not isinstance(x, bool) or x != y:
                return False
        elif isinstance(y, int):
            if isinstance(x, bool) or not isinstance(x, int) or x != y:
                return False
        elif isinstance(y, float):
            if isinstance(x, bool) or not isinstance(x, (int, float)) or float(x) != float(y):
                return False
        else:
            if type(x) is not type(y) or x != y:
                return False
    return True


def _require_strict_int(val: Any, msg: str) -> int:
    """Require an exact scalar integer (accepting `int` / `np.integer`, rejecting `bool` / `float` / `Tensor`)."""
    if isinstance(val, (bool, torch.Tensor)) or type(val).__name__ == "bool_":
        raise ValueError(msg)
    if isinstance(val, int):
        return val
    try:
        return operator.index(val)
    except TypeError as exc:
        raise ValueError(msg) from exc


def _map_bank_rows(states: Sequence[Any], combine: Callable[[list[torch.Tensor]], torch.Tensor]) -> Any:
    """Split/stack tensor fields of ObjectBankState in stream order."""
    first = states[0]
    if first is None:
        if any(x is not None for x in states):
            raise RuntimeError("Mixed fresh and continuing bank rows")
        return None
    return type(first)(**{
        k: combine([getattr(x, k) for x in states]) if isinstance(v, torch.Tensor) else v
        for k, v in vars(first).items()
    })


def _enumerate_carry_runs(entry: Any, min_length: int = 1) -> tuple[tuple[int, int], ...]:
    """Enumerate all maximal validated contiguous carry runs `(run_prompt_idx, run_span)`.

    Splits recordings on invalid frames, `unknown_void`, `all_ignore`, and timestamp gaps
    (`dt <= 0` or `dt > cadence_tol`), requires a visible prompt frame (`frame_present == True`)
    and a valid full-window query endpoint (`valid_query_indices`) inside each run, and retains
    every maximal run with `run_span >= min_length`.
    """
    import numpy as np

    length = int(getattr(entry, "length", 0))
    base_prompt = int(getattr(entry, "prompt_idx", 0))
    if length <= 0 or base_prompt < 0 or base_prompt >= length:
        return ()

    ts = np.asarray(entry.frame_timestamps, dtype=np.int64)
    if ts.size < length:
        return ()
    tol = getattr(entry, "cadence_tol", np.inf)
    valid_raw = getattr(entry, "frame_valid", None)
    valid = (
        np.asarray(valid_raw[:length], dtype=bool)
        if valid_raw is not None
        else np.ones((length,), dtype=bool)
    )
    present_raw = getattr(entry, "frame_present", None)
    present = (np.asarray(present_raw[:length], dtype=bool) & valid) if present_raw is not None else None
    queries = getattr(entry, "valid_query_indices", None)
    min_len = max(1, int(min_length))

    def _clamp_run(r0: int, r1: int) -> tuple[int, int] | None:
        stop = r1
        if queries is not None:
            n = int(np.searchsorted(queries, stop))
            if n <= 0 or int(queries[n - 1]) < r0:
                return None
            stop = int(queries[n - 1]) + 1
        if stop <= r0:
            return None
        if present is not None:
            vis = np.flatnonzero(present[r0:stop])
            if not vis.size:
                return None
            p_start = r0 + int(vis[0])
        else:
            if not (r0 <= base_prompt < stop):
                return None
            p_start = base_prompt
        span = stop - p_start
        return (p_start, span) if span >= min_len else None

    if present is None:
        if not valid[base_prompt]:
            return ()
        p_stop = length
        inv = np.flatnonzero(~valid[base_prompt:p_stop])
        if inv.size:
            p_stop = base_prompt + int(inv[0])
        gaps = np.diff(ts[base_prompt:p_stop])
        breaks = np.flatnonzero((gaps <= 0) | (gaps > tol))
        if breaks.size:
            p_stop = base_prompt + int(breaks[0]) + 1
        clamped = _clamp_run(base_prompt, p_stop)
        return (clamped,) if clamped is not None else ()

    runs: list[tuple[int, int]] = []
    i = 0
    while i < length:
        if not valid[i]:
            i += 1
            continue
        j = i + 1
        while j < length and valid[j] and 0 < int(ts[j] - ts[j - 1]) <= tol:
            j += 1
        clamped = _clamp_run(i, j)
        if clamped is not None:
            runs.append(clamped)
        i = j
    return tuple(runs)


def _select_carry_run(entry: Any, min_length: int = 1) -> tuple[int, int]:
    """Return `(prompt_idx, span)` for the longest validated contiguous carry run (or `(prompt_idx, 0)`)."""
    runs = _enumerate_carry_runs(entry, min_length=min_length)
    if not runs:
        return int(getattr(entry, "prompt_idx", 0)), 0
    return max(runs, key=lambda r: r[1])


def _carry_span(entry: Any, min_length: int = 1) -> int:
    """Count contiguous, known frames for the longest validated carry run."""
    return _select_carry_run(entry, min_length=min_length)[1]


_SEQ_QUOTA_TX_COUNTER = itertools.count(1)


class SequentialTrainingChunks:
    """Matched K=1 T16 batches from the trainer's quarantined long-recording index.

    A whole microbatch advances together. The same original RGB and mask occupy
    prompt slot zero throughout an episode. Only query timestamps advance.
    """

    def __init__(self, dataset: Any, *, rank: int, seed: int, mode: str, fraction: float,
                 chunks: int, quota_pool: Any = None, dataset_weights: Mapping[str, float] | None = None,
                 frontier: int = 0, objbank_v11_gates: bool = False,
                 objbank_zero_residual: bool = False,
                 max_anchor_sim_cap: float = 0.80, max_pos_sim_cap: float = 0.78,
                 cancel_reacq_sim: float = 0.72) -> None:
        from second_opt.vos.object_bank_v1 import uses_persistent_objbank_state

        if not 0 < fraction <= 1 or chunks < 2:
            raise ValueError("Sequential carry needs 0 < fraction <= 1 and at least two chunks")
        self.mode = mode
        self.objbank_v11_gates = bool(objbank_v11_gates)
        self.objbank_zero_residual = bool(objbank_zero_residual)
        self.max_anchor_sim_cap = float(max_anchor_sim_cap)
        self.max_pos_sim_cap = float(max_pos_sim_cap)
        self.cancel_reacq_sim = float(cancel_reacq_sim)
        self.t = int(dataset.t_len)
        self.chunks = chunks
        self.rank = rank
        self.seed = seed
        self.fraction = fraction
        self.quota_pool = quota_pool
        self.dataset_weights = dataset_weights
        self.frontier = frontier
        carry_enabled = uses_persistent_objbank_state(mode, zero_residual=self.objbank_zero_residual)
        self.manager = SequentialChunkCarryManager(rank=rank, carry_state_enabled=carry_enabled)
        length = _episode_length(self.t, chunks, frontier)
        self.source = dataset.get_long_window_sampler(min_frames=length, t_out=length)
        self.entries = {}
        self.entry_runs: dict[int, tuple[tuple[int, int], ...]] = {}
        self.entry_prompts: dict[int, int] = {}
        self.records = []
        for e in self.source.entries:
            runs = _enumerate_carry_runs(e, min_length=length)
            if not runs:
                continue
            self.entries[e.record_id] = e
            self.entry_runs[e.record_id] = runs
            self.entry_prompts[e.record_id] = runs[0][0]
            self.records.append(VideoObjectRecord(
                json.dumps([e.dataset_name, e.recording_key, e.video, e.track_id]),
                e.record_id,
                max(span for _, span in runs),
                dataset_name=e.dataset_name,
                valid_runs=runs,
            ))
        if not self.records:
            raise ValueError(f"No eligible recordings with {length} ordered observations")
        self.domains = {r.domain() for r in self.records}
        self.samplers: dict[int, MatchedSequentialChunkSampler] = {}
        self.cursor = 0
        self.pending: dict[int, tuple[Any, ...]] = {}
        self.staged_micros: set[int] = set()
        self._pending_commit_rollback: tuple[tuple[tuple[int, bool, int], ...], dict[str, Any]] | None = None
        self._pending_reserve_tx_tags: set[int] = set()
        self._pending_in_flight_dseqs: set[int] = set()
        self._rollback_in_progress: bool = False

    def _usable_domain_caps(self) -> dict[str, int] | None:
        """Return `{domain: static_cap}` for capped pools exposing `_local_caps`, else `None`."""
        pool = self.quota_pool
        if pool is None or not bool(getattr(pool, "capped", False)):
            return None
        dom_map = getattr(pool, "_dom_name_to_idx", None)
        local_caps = getattr(pool, "_local_caps", None)
        if not (isinstance(dom_map, Mapping) and isinstance(local_caps, Sequence)):
            return None
        caps: dict[str, int] = {}
        for d in self.domains:
            if d in dom_map:
                idx = int(dom_map[d])
                if 0 <= idx < len(local_caps) and int(local_caps[idx]) > 0:
                    caps[d] = int(local_caps[idx])
        return caps

    def _can_quota_reset(self) -> bool:
        """Return True iff quota exhaustion can physically force mid-episode domain replacement."""
        pool = self.quota_pool
        if pool is None or not bool(getattr(pool, "capped", False)):
            return False
        if len(self.domains) <= 1:
            return False
        caps = self._usable_domain_caps()
        if caps is not None:
            return len(caps) > 1
        return True

    def _validate_quota_reset_history(
        self,
        sampler: MatchedSequentialChunkSampler,
        expected_draws: int,
        caps_map: dict[str, int] | None,
    ) -> None:
        """Reject saved quota-reset histories unreachable under the pool's static domain caps."""
        if caps_map is None:
            return
        if expected_draws > 0 and sum(caps_map.values()) < expected_draws * sampler.batch_size:
            raise ValueError("Sequential carry cursor exceeds pool domain quota capacity on resume")
        if sampler._active_episodes:
            act_counts = Counter(ep[0].domain() for ep in sampler._active_episodes.values())
            act_chunks = int(next(iter(sampler._active_episodes.values()))[2]) + 1
            for dom, cnt in act_counts.items():
                if dom not in caps_map or caps_map[dom] < cnt * act_chunks:
                    raise ValueError("Sequential carry active episode exceeds domain quota cap on resume")
        if not sampler._reset_cursors:
            return
        if len(caps_map) <= 1:
            raise ValueError("Sequential carry quota_resets impossible for current pool/domain configuration")
        # Exact conservation-law DP over `reset_cursors` (sound even under arbitrary peer prefetch+refunds!).
        # Let `d_big` be the largest-cap domain and `other_cap = sum(caps) - max(caps)` be total capacity of
        # all other domains (with max single other-domain cap `max_other_cap`). At each reset `r_j`:
        # - Resetting a non-`d_big` domain requires `max_other_cap >= len_j` and consumes `len_j` of `other_cap`
        #   (except when immediately preceded by a `d_big` reset in the same episode, whose fallback already paid).
        # - Resetting `d_big` itself forces at least one fallback draw from non-`d_big` domains at `r_j`,
        #   and if all batch slots are carry slots (`carry_slots == batch_size`), that episode runs `after_len_j`
        #   draws without resetting, requiring `max_other_cap >= after_len_j` and consuming `after_len_j`.
        sorted_caps = sorted(caps_map.values())
        other_cap = sum(sorted_caps[:-1])
        max_other_cap = sorted_caps[-2]
        rcs = sampler._reset_cursors
        all_carry = sampler.carry_slots == sampler.batch_size
        ep_start = 0
        reset_info: list[tuple[int, int, bool]] = []
        for idx_r, r_cur in enumerate(rcs):
            len_j = (r_cur - ep_start) % self.chunks
            next_end = rcs[idx_r + 1] if (idx_r + 1 < len(rcs)) else expected_draws
            after_len_j = min(self.chunks, next_end - r_cur) if all_carry else 1
            same_ep_as_prev = idx_r > 0 and (r_cur - rcs[idx_r - 1]) < self.chunks
            reset_info.append((len_j, after_len_j, same_ep_as_prev))
            ep_start = r_cur

        inf_cost = other_cap + 1
        cost_other = 0  # min `other_cap` committed if previous reset was NOT a `d_big` reset in same episode
        cost_dbig = inf_cost  # min `other_cap` committed if previous reset WAS a `d_big` reset in same episode
        for len_j, after_len_j, same_ep_as_prev in reset_info:
            next_other = inf_cost
            if len_j <= max_other_cap:
                cand_a = cost_other + len_j
                cand_b = cost_dbig if same_ep_as_prev else (cost_dbig + len_j)
                next_other = min(cand_a, cand_b)
            next_dbig = inf_cost
            if after_len_j <= max_other_cap:
                next_dbig = min(cost_other, cost_dbig) + after_len_j
            cost_other, cost_dbig = next_other, next_dbig
        if min(cost_other, cost_dbig) > other_cap:
            raise ValueError("Sequential carry quota_resets unreachable under domain quota caps on resume")

    def _make_sampler(self, micro: int, batch_size: int) -> MatchedSequentialChunkSampler:
        return MatchedSequentialChunkSampler(
            self.records, rank=self.rank, seed=self.seed + 7919 * micro, batch_size=batch_size,
            t_len=self.t, num_chunks=self.chunks, carry_frac=1.0,
            dataset_weights=self.dataset_weights, frontier=self.frontier,
        )

    def _base_geometry(self) -> tuple[Any, ...]:
        geometry: tuple[Any, ...] = (self.rank, self.seed, self.mode, self.fraction, self.chunks, self.t)
        return geometry + (self.frontier,) if self.frontier else geometry

    def _geometry(self) -> tuple[Any, ...]:
        geometry = self._base_geometry()
        if self.objbank_v11_gates:
            geometry = geometry + ("v11_gates", True)
        if self.objbank_zero_residual:
            geometry = geometry + ("zero_residual", True)
        if (
            self.max_anchor_sim_cap != 0.80
            or self.max_pos_sim_cap != 0.78
            or self.cancel_reacq_sim != 0.72
        ):
            geometry = geometry + (
                "drm_caps",
                float(self.max_anchor_sim_cap),
                float(self.max_pos_sim_cap),
                float(self.cancel_reacq_sim),
            )
        return geometry

    def state_dict(self) -> dict[str, Any]:
        """Snapshot a committed step using only weights_only-safe CPU tensors and primitives."""
        if (
            self.pending
            or self._pending_commit_rollback is not None
            or self._pending_reserve_tx_tags
            or self._pending_in_flight_dseqs
            or self._rollback_in_progress
        ):
            raise RuntimeError("Finish the sequential step before checkpointing")
        carry = self.manager.state_dict()
        for entry in carry["entries"]:
            bank = entry["bank_state"]
            if bank is not None:
                entry["bank_state"] = {
                    k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in vars(bank).items()
                }
        ser_samplers = (
            {i: s for i, s in self.samplers.items() if s._cursor > 0}
            if int(self.cursor * self.fraction) == 0
            else self.samplers
        )
        return {
            "geometry": self._geometry(),
            "cursor": self.cursor,
            "num_samplers": len(ser_samplers),
            "carry": carry,
            "samplers": {
                i: {"batch_size": s.batch_size, "state": s.state_dict()}
                for i, s in ser_samplers.items()
            },
        }

    def load_state_dict(self, state: Mapping[str, Any], *, device: torch.device | str = "cpu") -> None:
        from second_opt.vos.object_bank_v1 import (
            ObjectBankState,
            purge_anchor_colliding_negatives,
            resolve_drm_similarity_caps,
        )

        raw_geom = state["geometry"]
        if not isinstance(raw_geom, (tuple, list)):
            raise ValueError("Sequential carry configuration mismatch or unfinished step")
        saved_geom = tuple(raw_geom)
        cur_geom = self._geometry()
        # Allow strictly-tightening one-way upgrade from an unversioned pre-v1.1 checkpoint
        # (matching exact base geometry) into `objbank_v11_gates=True` with default caps,
        # where restore-time `purge_anchor_colliding_negatives` enforces the stricter v1.1 cap.
        # Downgrades (`v11_gates=True` -> `False`) and all other geometry mismatches fail closed.
        legacy_v11_upgrade = bool(
            self.objbank_v11_gates
            and not self.objbank_zero_residual
            and self.max_anchor_sim_cap == 0.80
            and self.max_pos_sim_cap == 0.78
            and self.cancel_reacq_sim == 0.72
            and _strict_geometry_equal(saved_geom, self._base_geometry())
        )
        if (
            self.pending
            or self._pending_commit_rollback is not None
            or self._pending_reserve_tx_tags
            or self._pending_in_flight_dseqs
            or self._rollback_in_progress
            or (not _strict_geometry_equal(saved_geom, cur_geom) and not legacy_v11_upgrade)
        ):
            raise ValueError("Sequential carry configuration mismatch or unfinished step")
        saved_cursor = _require_strict_int(state["cursor"], "Sequential carry cursor invalid on resume")
        if saved_cursor < 0:
            raise ValueError("Sequential carry cursor invalid on resume")
        expected_draws = int(saved_cursor * self.fraction)
        if expected_draws > 0 and not state["samplers"]:
            raise ValueError("Sequential carry samplers missing for non-zero cursor on resume")
        saved_num_samplers: int | None = None
        if "num_samplers" in state:
            saved_num_samplers = _require_strict_int(
                state["num_samplers"], "Sequential carry sampler count invalid on resume"
            )
            if saved_num_samplers < 0:
                raise ValueError("Sequential carry sampler count invalid on resume")
        caps_map = self._usable_domain_caps()
        can_reset = self._can_quota_reset()
        ep_len = _episode_length(self.t, self.chunks, self.frontier)
        eff_anchor_cap, eff_pos_cap = resolve_drm_similarity_caps(
            objbank_v11_gates=self.objbank_v11_gates,
            max_anchor_sim_cap=self.max_anchor_sim_cap,
            max_pos_sim_cap=self.max_pos_sim_cap,
            cancel_reacq_sim=self.cancel_reacq_sim,
        )
        live_records_by_id = {(r.video_id, r.obj_id): r for r in self.records}
        samplers = {}
        expected: dict[ChunkStreamKey, tuple[int, int]] = {}
        for micro_raw, saved in state["samplers"].items():
            micro = _require_strict_int(micro_raw, "Sequential carry micro index invalid on resume")
            bsz = _require_strict_int(saved["batch_size"], "Sequential carry batch_size invalid on resume")
            if micro < 0 or bsz < 1:
                raise ValueError("Sequential carry sampler geometry invalid on resume")
            sampler_state = saved["state"]
            s_cursor = _require_strict_int(sampler_state["cursor"], "Sequential carry sampler cursor invalid on resume")
            if s_cursor < 0:
                raise ValueError("Sequential carry sampler cursor invalid on resume")
            sampler = self._make_sampler(micro, bsz)
            sampler.load_state_dict(sampler_state)
            if sampler._cursor != expected_draws:
                raise ValueError("Sequential carry cursor mismatch on resume")
            if expected_draws == 0 and sampler._active_episodes:
                raise ValueError("Sequential carry active episodes present at cursor 0")
            if expected_draws == 0 and sampler._last_chunk_idx is not None:
                raise ValueError("Sequential carry last_chunk_idx present at cursor 0")
            if self.chunks > 1 and 0 < expected_draws < self.chunks and not sampler._active_episodes:
                raise ValueError("Sequential carry missing active episodes before episode completion on resume")

            is_modern_ckpt = (
                saved_num_samplers is not None
                or "last_chunk_idx" in sampler_state
                or "quota_resets" in sampler_state
                or "reset_cursors" in sampler_state
            )
            expected_chunk_exact: int | None = None
            if is_modern_ckpt:
                if (
                    saved_num_samplers is None
                    or "last_chunk_idx" not in sampler_state
                    or "quota_resets" not in sampler_state
                    or "reset_cursors" not in sampler_state
                ):
                    raise ValueError("Sequential carry sampler missing required schedule metadata on resume")
                if not can_reset and (sampler._quota_resets != 0 or sampler._reset_cursors):
                    raise ValueError("Sequential carry quota_resets impossible for current pool/domain configuration")
                if expected_draws == 0:
                    if sampler._quota_resets != 0 or sampler._reset_cursors:
                        raise ValueError("Sequential carry quota_resets non-zero at cursor 0")
                else:
                    if sampler._last_chunk_idx is None:
                        raise ValueError("Sequential carry sampler missing last_chunk_idx for non-zero cursor")
                    ep_start = 0
                    for r_cur in sampler._reset_cursors:
                        if not (ep_start < r_cur < expected_draws):
                            raise ValueError("Sequential carry reset_cursors out of range on resume")
                        if self.chunks > 1 and (r_cur - ep_start) % self.chunks == 0:
                            raise ValueError("Sequential carry reset_cursors at episode boundary on resume")
                        ep_start = r_cur
                    expected_chunk_exact = (expected_draws - 1 - ep_start) % self.chunks
                    if sampler._last_chunk_idx != expected_chunk_exact:
                        raise ValueError("Sequential carry last_chunk_idx schedule mismatch on resume")
                    if self.chunks > 1:
                        if expected_chunk_exact == self.chunks - 1:
                            if sampler._active_episodes:
                                raise ValueError("Sequential carry active episodes should be empty at episode boundary")
                        elif not sampler._active_episodes:
                            raise ValueError("Sequential carry missing active episodes for cursor on resume")
            elif (not can_reset) and self.chunks > 1 and expected_draws > 0:
                # Legacy pre-PR-2H checkpoint where quota resets cannot occur (no pool, uncapped, or <=1 domain).
                expected_chunk_exact = (expected_draws - 1) % self.chunks
                if expected_chunk_exact == self.chunks - 1:
                    if sampler._active_episodes:
                        raise ValueError("Sequential carry active episodes should be empty at episode boundary")
                elif not sampler._active_episodes:
                    raise ValueError("Sequential carry missing active episodes for cursor on resume")
            self._validate_quota_reset_history(sampler, expected_draws, caps_map)

            if sampler._active_episodes and set(sampler._active_episodes.keys()) != set(range(sampler.carry_slots)):
                raise ValueError("Sequential carry active slots incomplete on resume")
            active_chunk: int | None = None
            for slot, (record, aug, chunk, ep_chunks) in list(sampler._active_episodes.items()):
                if not (0 <= int(slot) < sampler.carry_slots):
                    raise ValueError("Sequential recording slot out of range on resume")
                if not (0 <= int(chunk) < self.chunks - 1) or sampler._cursor < int(chunk) + 1:
                    raise ValueError("Sequential carry chunk cursor mismatch on resume")
                if sampler._last_chunk_idx is not None and int(chunk) != sampler._last_chunk_idx:
                    raise ValueError("Sequential carry active chunk disagrees with last_chunk_idx on resume")
                if expected_chunk_exact is not None and int(chunk) != expected_chunk_exact:
                    raise ValueError("Sequential carry chunk cursor mismatch on resume")
                if active_chunk is None:
                    active_chunk = int(chunk)
                elif int(chunk) != active_chunk:
                    raise ValueError("Sequential carry chunk mismatch across slots on resume")
                live_rec = live_records_by_id.get((record.video_id, record.obj_id))
                if live_rec is None or (record.dataset_name and record.dataset_name != live_rec.dataset_name):
                    raise ValueError("Sequential recording changed on resume")
                runs = self.entry_runs[live_rec.obj_id]
                if len(ep_chunks) != self.chunks or any(len(ch) != self.t for ch in ep_chunks):
                    raise ValueError("Sequential recording run offsets changed on resume")
                saved_chunks = tuple(tuple(int(f) for f in ch) for ch in ep_chunks)

                if record.valid_runs:
                    # Modern PR-2G/2H checkpoint: require exact record/runs match AND exact reconstructed offsets
                    # (also accepting the exact deterministic migrated schedule for the original prefix run
                    # so two-generation legacy -> modern -> modern resume never fails at half-integer ties).
                    if record != live_rec or record.valid_runs != runs:
                        raise ValueError("Sequential recording valid runs changed on resume")
                    e = self.entries[live_rec.obj_id]
                    orig_p = int(getattr(e, "prompt_idx", 0))
                    expected_by_run: dict[int, set[tuple[tuple[int, ...], ...]]] = {}
                    for r0, r_span in runs:
                        if r_span < ep_len:
                            continue
                        valid_scheds = {
                            _build_episode_chunks(
                                r0,
                                r_span,
                                t_len=self.t,
                                num_chunks=self.chunks,
                                frontier=self.frontier,
                                absolute_runs=True,
                            )
                        }
                        if r0 == orig_p:
                            leg_sched = _build_episode_chunks(
                                0,
                                r_span,
                                t_len=self.t,
                                num_chunks=self.chunks,
                                frontier=self.frontier,
                                absolute_runs=False,
                            )
                            valid_scheds.add(
                                tuple((orig_p,) + tuple(orig_p + int(f) for f in ch[1:]) for ch in leg_sched)
                            )
                        expected_by_run[r0] = valid_scheds
                    prompt_abs = saved_chunks[0][0]
                    if saved_chunks not in expected_by_run.get(prompt_abs, ()):
                        raise ValueError("Sequential recording run offsets changed on resume")
                    actual_chunks = saved_chunks
                else:
                    # Legacy pre-PR-2G (`HEAD`) checkpoint: `valid_runs == ()`, 0-based relative offsets
                    # (including `frontier=0` continuation chunk starts `[0, 16, 32]`), and `num_frames`
                    # equal to the original prefix run span at `e.prompt_idx`.
                    e = self.entries[live_rec.obj_id]
                    orig_p = int(getattr(e, "prompt_idx", 0))
                    orig_span = int(record.num_frames)
                    if (orig_p, orig_span) not in runs or orig_span < ep_len:
                        raise ValueError("Sequential recording changed on resume")
                    expected_legacy = _build_episode_chunks(
                        0,
                        orig_span,
                        t_len=self.t,
                        num_chunks=self.chunks,
                        frontier=self.frontier,
                        absolute_runs=False,
                    )
                    if saved_chunks != expected_legacy:
                        raise ValueError("Sequential recording run offsets changed on resume")
                    migrated = tuple(
                        (orig_p,) + tuple(orig_p + int(f) for f in ch[1:])
                        for ch in expected_legacy
                    )
                    sampler._active_episodes[slot] = (live_rec, aug, chunk, migrated)
                    actual_chunks = migrated
                key = ChunkStreamKey(live_rec.video_id, live_rec.obj_id, aug, self.rank,
                                     micro * sampler.batch_size + slot)
                exp_last_ts = int(self.entries[live_rec.obj_id].frame_timestamps[actual_chunks[chunk][-1]])
                expected[key] = (chunk, exp_last_ts)
            if not is_modern_ckpt and expected_draws > 0:
                cur_chunk = active_chunk if active_chunk is not None else (self.chunks - 1)
                sampler._last_chunk_idx = cur_chunk
                if self.chunks > 1 and cur_chunk != (expected_draws - 1) % self.chunks:
                    inferred_start = expected_draws - 1 - cur_chunk
                    sampler._reset_cursors = [inferred_start]
                    sampler._quota_resets = 1
                else:
                    sampler._reset_cursors = []
                    sampler._quota_resets = 0
            samplers[micro] = sampler

        if saved_num_samplers is not None and len(samplers) != saved_num_samplers:
            raise ValueError("Sequential carry samplers incomplete on resume")
        if samplers and set(samplers.keys()) != set(range(len(samplers))):
            raise ValueError("Sequential carry sampler indices must be contiguous starting at 0")

        carry = state["carry"]
        if "rank" in carry:
            _require_strict_int(carry["rank"], "Inconsistent sequential carry rank")
        if carry.get("active_step_id") is not None:
            _require_strict_int(carry["active_step_id"], "Inconsistent sequential carry active_step_id")
        if "num_replays_ignored" in carry:
            _require_strict_int(carry["num_replays_ignored"], "Inconsistent sequential carry replay count")
        if "num_commits" in carry:
            saved_num_commits = _require_strict_int(carry["num_commits"], "Inconsistent sequential carry commit count")
            if saved_num_commits != saved_cursor:
                raise ValueError(
                    f"Sequential carry cursor ({saved_cursor}) disagrees with carry num_commits ({saved_num_commits})"
                )
        elif saved_num_samplers is not None:
            raise ValueError("Sequential carry missing num_commits on resume")
        entries = []
        for entry in carry["entries"]:
            key = ChunkStreamKey.from_tuple(entry["key"])
            raw = entry["bank_state"]
            entry_chunk = _require_strict_int(entry["chunk_idx"], "Inconsistent sequential episode or bank")
            entry_ts = _require_strict_int(entry["last_timestamp"], "Inconsistent sequential episode or bank")
            if "updated_at_step" in entry:
                _require_strict_int(entry["updated_at_step"], "Inconsistent sequential episode or bank")
            exp_pair = expected.pop(key, None)
            if (
                exp_pair is None
                or entry_chunk != exp_pair[0]
                or entry_ts != exp_pair[1]
                or (raw is not None) != self.manager.carry_state_enabled
            ):
                raise ValueError("Inconsistent sequential episode or bank")
            bank = None
            if raw is not None:
                bank = ObjectBankState(**{
                    k: v.to(device, copy=True) if isinstance(v, torch.Tensor) else v for k, v in raw.items()
                })
                if bank.mode != self.mode:
                    raise ValueError("Sequential bank mode changed on resume")
                with torch.autocast(device_type=bank.prompt_proto.device.type, enabled=False):
                    purge_anchor_colliding_negatives(
                        bank,
                        max_anchor_sim_cap=eff_anchor_cap,
                        include_live_positives=True,
                        live_pos_sim_cap=eff_pos_cap,
                    )
            entries.append({**entry, "bank_state": bank})
        if expected:
            raise ValueError("Missing sequential predecessor on resume")
        if caps_map is not None and expected_draws > 0:
            total_committed_draws = sum(s.batch_size * expected_draws for s in samplers.values())
            if sum(caps_map.values()) < total_committed_draws:
                raise ValueError("Sequential carry total draws exceed pool domain quota capacity on resume")
        if self.manager.max_streams < len(entries):
            self.manager.max_streams = len(entries)
        self.manager.load_state_dict({**carry, "entries": entries})
        if "num_commits" not in carry:
            self.manager.num_commits = saved_cursor
        self.samplers = samplers
        self.cursor = saved_cursor
        self.staged_micros.clear()

    def begin_step(self, step: int) -> bool:
        if (
            self._pending_commit_rollback is not None
            or self._pending_reserve_tx_tags
            or self._pending_in_flight_dseqs
            or self._rollback_in_progress
            or self.pending
        ):
            self.finish_step(skipped=True)
        self.manager.begin_step(step)
        self.pending.clear()
        self.staged_micros.clear()
        # Use the requested fraction of eligible steps, independently of model RNG.
        return int((self.cursor + 1) * self.fraction) > int(self.cursor * self.fraction)

    def _remaining_quota_locked(self, batch_size: int) -> dict[str, int] | None:
        pool = self.quota_pool
        if pool is None:
            return None
        remaining = {}
        for dom in self.domains:
            available = 0
            if pool.can_consume_domain(dom):
                available = batch_size
                if getattr(pool, "capped", False):
                    available = max(0, int(pool._rem_cap[pool._dom_name_to_idx[dom]]))
            remaining[dom] = available
        if sum(remaining.values()) < batch_size:
            raise RuntimeError("Sequential carry domain quota exhausted for this batch")
        return remaining

    def _recover_pending_reserve_orphans_locked(self, reserved: list[tuple[int, bool, int]] | None = None) -> None:
        pool = self.quota_pool
        if pool is None or (not self._pending_reserve_tx_tags and not self._pending_in_flight_dseqs):
            self._pending_reserve_tx_tags.clear()
            self._pending_in_flight_dseqs.clear()
            return
        uncomm = getattr(pool, "_uncommitted_entries", None)
        if isinstance(uncomm, Mapping):
            tracked: set[int] = set()
            if reserved is not None:
                tracked.update(int(r[2]) for r in reserved)
            for _, _, _, res_list in self.pending.values():
                tracked.update(int(r[2]) for r in res_list)
            orphans: list[tuple[int, bool, int]] = []
            for dseq in sorted(uncomm.keys()):
                dseq_i = int(dseq)
                if dseq_i in tracked:
                    continue
                ent = uncomm[dseq]
                ent_cid = ent[3] if (isinstance(ent, tuple) and len(ent) >= 4) else None
                owned_by_tx = bool(self._pending_reserve_tx_tags) and (ent_cid in self._pending_reserve_tx_tags)
                # `_pending_in_flight_dseqs` only retains sequences confirmed in `uncomm` while
                # this transaction held `pool._lock`, so it is safe even when a wrapper injects
                # its own `consumer_id` while never touching peer threads' reservations.
                owned_by_dseq = dseq_i in self._pending_in_flight_dseqs
                if owned_by_tx or owned_by_dseq:
                    orphans.append((int(ent[0]), bool(ent[2]), dseq_i))
            if orphans:
                self._refund_reservations_locked(orphans)
        self._pending_reserve_tx_tags.clear()
        self._pending_in_flight_dseqs.clear()

    def _reserve_quota_locked(
        self,
        domains: Sequence[str],
        *,
        reserved_out: list[tuple[int, bool, int]] | None = None,
    ) -> list[tuple[int, bool, int]]:
        pool = self.quota_pool
        reserved: list[tuple[int, bool, int]] = reserved_out if reserved_out is not None else []
        if pool is None:
            return reserved
        uncomm = getattr(pool, "_uncommitted_entries", None)
        consume_fn = pool.try_consume_domain_with_info
        accepts_cid = False
        try:
            sig_params = inspect.signature(consume_fn).parameters
            accepts_cid = ("consumer_id" in sig_params) or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
            )
        except (TypeError, ValueError):
            accepts_cid = False
        tx_tag: int | None = None
        if accepts_cid and isinstance(uncomm, Mapping):
            tx_tag = -next(_SEQ_QUOTA_TX_COUNTER)
            self._pending_reserve_tx_tags.add(tx_tag)
        try:
            for dom in domains:
                pre_dseq = getattr(pool, "_draw_seq", None)
                pre_keys = set(uncomm.keys()) if isinstance(uncomm, Mapping) else None
                tentative_dseq: int | None = (
                    (pre_dseq + 1)
                    if (isinstance(uncomm, Mapping) and isinstance(pre_dseq, int))
                    else None
                )
                added_to_reserved = False
                # Durably claim `pre_dseq + 1` BEFORE calling `consume_fn` (under `pool._lock`)
                # so even a `KeyboardInterrupt` inside exception recovery never orphans a published draw.
                if tentative_dseq is not None:
                    self._pending_in_flight_dseqs.add(tentative_dseq)
                try:
                    if tx_tag is not None:
                        ok, dom_idx, used_cap, draw_seq = consume_fn(
                            dom, tracked_prefetch=True, consumer_id=tx_tag
                        )
                    else:
                        ok, dom_idx, used_cap, draw_seq = consume_fn(dom, tracked_prefetch=True)
                    if not ok:
                        raise RuntimeError(f"Sequential carry domain quota exhausted for {dom}")
                    reserved.append((dom_idx, used_cap, draw_seq))
                    added_to_reserved = True
                except BaseException:
                    if not added_to_reserved and isinstance(uncomm, Mapping) and pre_keys is not None:
                        for dk in uncomm.keys():
                            if dk not in pre_keys:
                                self._pending_in_flight_dseqs.add(int(dk))
                    raise
                finally:
                    if tentative_dseq is not None and (
                        added_to_reserved
                        or not (isinstance(uncomm, Mapping) and tentative_dseq in uncomm)
                    ):
                        self._pending_in_flight_dseqs.discard(tentative_dseq)
            if tx_tag is not None:
                self._pending_reserve_tx_tags.discard(tx_tag)
        except BaseException:
            # Refund ONLY this transaction's tracked/tagged reservations; never touch peer threads.
            self._recover_pending_reserve_orphans_locked(reserved)
            self._refund_reservations_locked(reserved)
            reserved.clear()
            raise
        return reserved

    def _refund_reservations_locked(self, reservations: Sequence[tuple[int, bool, int]]) -> None:
        pool = self.quota_pool
        if pool is None or not reservations:
            return
        uncomm = getattr(pool, "_uncommitted_entries", None)
        for dom_idx, used_cap, draw_seq in reversed(reservations):
            if isinstance(uncomm, Mapping) and int(draw_seq) not in uncomm:
                continue
            pool.refund_draw(dom_idx, -1, used_cap, committed=False, draw_seq=draw_seq)

    def _refund_reservations(self, reservations: Sequence[tuple[int, bool, int]]) -> None:
        pool = self.quota_pool
        if pool is None or not reservations:
            return
        with getattr(pool, "_lock", contextlib.nullcontext()):
            self._refund_reservations_locked(reservations)

    def _uncommit_quota_locked(self, attempted: Sequence[tuple[int, bool, int]]) -> None:
        pool = self.quota_pool
        if pool is None or not attempted:
            return
        uncomm = getattr(pool, "_uncommitted_entries", None)
        for dom_idx, used_cap, draw_seq in reversed(attempted):
            if isinstance(uncomm, Mapping) and int(draw_seq) in uncomm:
                continue
            pool.uncommit_draw(dom_idx, -1, used_cap, draw_seq=draw_seq)

    def _commit_quota_locked(
        self,
        all_res: Sequence[tuple[int, bool, int]],
        *,
        attempted_out: list[tuple[int, bool, int]] | None = None,
    ) -> list[tuple[int, bool, int]]:
        pool = self.quota_pool
        attempted: list[tuple[int, bool, int]] = attempted_out if attempted_out is not None else []
        if pool is None or not all_res:
            return attempted
        uncomm = getattr(pool, "_uncommitted_entries", None)
        if isinstance(uncomm, Mapping):
            for dom_idx, _, draw_seq in all_res:
                ent = uncomm.get(int(draw_seq))
                if ent is None or int(ent[0]) != int(dom_idx):
                    raise RuntimeError("Sequential carry quota reservation missing at commit")
        try:
            for item in all_res:
                dom_idx, used_cap, draw_seq = item
                try:
                    ok = bool(pool.commit_draw(dom_idx, used_cap, draw_seq=draw_seq))
                    if not ok:
                        raise RuntimeError("Sequential carry quota reservation missing at commit")
                    attempted.append(item)
                except BaseException:
                    # Recover `item` if `commit_draw` already moved it out of `_uncommitted_entries`
                    # before an interrupt landed anywhere before `attempted.append(item)` completed.
                    if (not attempted or attempted[-1] != item) and not (
                        isinstance(uncomm, Mapping) and int(draw_seq) in uncomm
                    ):
                        attempted.append(item)
                    raise
        except BaseException:
            # When `_uncommitted_entries` exists, uncommit directly against the complete `all_res` set
            # (idempotently skipping still-uncommitted items) so even an interrupt inside receipt
            # recovery BEFORE `attempted.append(item)` never leaves a committed draw orphaned.
            if isinstance(uncomm, Mapping):
                self._uncommit_quota_locked(all_res)
            else:
                self._uncommit_quota_locked(attempted)
            attempted.clear()
            raise
        return attempted

    def _commit_quota(self) -> None:
        pool = self.quota_pool
        if pool is None:
            return
        all_res = [r for _, _, _, reservations in self.pending.values() for r in reservations]
        with getattr(pool, "_lock", contextlib.nullcontext()):
            self._commit_quota_locked(all_res)

    def _occlude(self, batch: Any, micro: int, chunk: int, n_new: int, prob: float,
                 visible: Any) -> None:
        for i, row in enumerate(visible):
            gen = torch.Generator(device="cpu")
            key = (self.seed, self.rank, micro, self.cursor, i, chunk)
            gen.manual_seed(int.from_bytes(hashlib.blake2b(str(key).encode(), digest_size=8).digest(), "little"))
            if torch.rand((), generator=gen, device="cpu").item() >= prob:
                continue
            candidates = row.nonzero()[0]
            if not len(candidates):
                continue
            count = int(torch.randint(1, min(3, len(candidates)) + 1, (), generator=gen, device="cpu"))
            for j in torch.randperm(len(candidates), generator=gen, device="cpu")[:count].tolist():
                f = self.t - n_new + int(candidates[j])
                mask = batch.target_masks[i, f]
                region = F.max_pool2d(mask.float(), kernel_size=15, stride=1, padding=7) > 0.5
                rgb = batch.frames[i, f]
                # Never copy target pixels back into the erased area. A fully
                # covered frame falls back to neutral RGB with subtle noise.
                outside = ~region
                background = (rgb * outside).sum((-2, -1), keepdim=True) / outside.sum().clamp_min(1)
                noise = torch.rand(region.shape, generator=gen, device="cpu").to(rgb.device, non_blocking=True)
                noise.sub_(0.5).mul_(0.04)
                rgb.copy_(torch.where(region, (background + noise).clamp_(-1, 1), rgb))
                mask.zero_()
                batch.present_mask[i, f] = False
                batch.ignore_pixel_mask[i, f].zero_()

    def draw(self, micro: int, batch_size: int, device: torch.device,
             occ_aug_prob: float = 0.0, *, occ_void_absent_guard: bool = False) -> tuple[Any, dict[str, Any]]:
        import numpy as np
        from second_opt.vos.data import VOSBatch, unpack_bitmasks_torch

        if not 0 <= occ_aug_prob <= 1:
            raise ValueError("occ_aug_prob must be in [0, 1]")
        if self._rollback_in_progress:
            raise RuntimeError("Complete interrupted sequential carry rollback via finish_step(True) before drawing")
        micro = _require_strict_int(micro, "Sequential carry microbatch index must be a non-negative integer")
        if micro < 0:
            raise ValueError("Sequential carry microbatch index must be non-negative")
        if int((self.cursor + 1) * self.fraction) <= int(self.cursor * self.fraction):
            raise RuntimeError("Sequential carry cannot draw on an unscheduled step")
        if micro in self.pending:
            raise RuntimeError(f"Sequential carry microbatch {micro} already pending")
        if micro not in self.samplers:
            if int(self.cursor * self.fraction) > 0:
                raise ValueError(
                    f"Sequential carry microbatch {micro} missing from samplers after prior committed draws"
                )
            self.samplers[micro] = self._make_sampler(micro, batch_size)
        sampler = self.samplers[micro]
        if sampler.batch_size != batch_size:
            raise ValueError("Carry episode batch geometry changed")
        snapshot = sampler.state_dict()
        reservations: list[tuple[int, bool, int]] = []
        # Register rollback receipt BEFORE mutating sampler or reserving quota so even a
        # KeyboardInterrupt during error cleanup leaves the snapshot + reservations tracked
        # in `self.pending[micro]` for idempotent recovery via `finish_step(True)`.
        self.pending[micro] = (snapshot, [], [], reservations)
        try:
            pool_lock = getattr(self.quota_pool, "_lock", contextlib.nullcontext()) if self.quota_pool is not None else contextlib.nullcontext()
            with pool_lock:
                rem = self._remaining_quota_locked(batch_size)
                assignments = sampler.next_batch_assignments(rem)
                c0 = assignments[0].chunk_idx
                quota_domains = [self.entries[a.key.obj_id].dataset_name for a in assignments]
                if self.frontier and any(a.chunk_idx != c0 for a in assignments):
                    raise ValueError("Sliding carry requires a uniform chunk_idx across the microbatch")
                self._reserve_quota_locked(quota_domains, reserved_out=reservations)

            ds = self.source.source_dataset
            b, t, h, w = batch_size, self.t, ds.height, ds.width
            n_new = self.frontier if self.frontier and c0 else t - 1
            rgb = np.empty((b, t, h, w, 3), dtype=np.uint8)
            masks = np.zeros((b, t, h, ds.packed_w), dtype=np.uint8)
            ignore = np.zeros_like(masks)
            distractor = np.zeros_like(masks)
            valid = np.empty((b, t), dtype=np.uint8)
            present = np.empty_like(valid)
            weights, domains, rows = [], [], []
            for i, a in enumerate(assignments):
                e = self.entries[a.key.obj_id]
                idx = np.asarray(a.frame_indices, dtype=np.int64)
                has_ig, has_dist, weight, domain = self.source.read_entry_window_into(
                    e, idx, rgb[i], masks[i], valid[i], present[i], ignore[i], distractor_out=distractor[i]
                )
                if not has_ig:
                    ignore[i].fill(0)
                if not has_dist:
                    distractor[i].fill(0)
                weights.append(weight)
                domains.append(domain)
                key = ChunkStreamKey(a.key.video_id, a.key.obj_id, a.key.aug_id, self.rank, micro * b + i)
                frontier_ts = e.frame_timestamps[idx[t - n_new:]].tolist()
                rows.append((key, frontier_ts, a.chunk_idx))

            def unpack(x: Any) -> torch.Tensor:
                return unpack_bitmasks_torch(torch.as_tensor(x, device=device), width=w).unsqueeze(2)

            targets = unpack(masks)
            prompts, states = [], []
            for i, (key, times, chunk) in enumerate(rows):
                prompt, state, cont = self.manager.lookup_incoming(
                    key, current_prompt_mask=targets[i, 0], first_frame_timestamp=times[0],
                    force_new_episode=chunk == 0,
                )
                if cont != (chunk > 0):
                    raise RuntimeError("Missing sequential predecessor")
                prompts.append(prompt)
                states.append(state)
            batch = VOSBatch(
                frames=torch.as_tensor(rgb, device=device).permute(0, 1, 4, 2, 3).float().div_(127.5).sub_(1),
                prompt_mask=torch.stack(prompts), target_masks=targets,
                valid_frame_mask=torch.as_tensor(valid, device=device, dtype=torch.bool),
                present_mask=torch.as_tensor(present, device=device, dtype=torch.bool),
                ignore_pixel_mask=unpack(ignore).bool(), distractor_mask=unpack(distractor).bool(),
                sample_weights=torch.tensor(weights, device=device), dataset_ids=torch.tensor(domains, device=device),
                is_long_window=torch.ones(b, device=device, dtype=torch.bool),
            )
            if self.frontier and c0:
                batch.supervise_frame_mask = torch.ones((b, t), dtype=torch.bool, device=device)
                batch.supervise_frame_mask[:, 1:t - n_new] = False
            if occ_aug_prob and c0:
                # Select on the host from the source masks to avoid a device sync.
                ignored = ignore[:, -n_new:]
                # Match the writer's foreground test. A label hidden entirely by
                # void pixels is never evidence for a synthetic absence.
                packed = masks[:, -n_new:] & ~ignored
                if w % 8:
                    tail = (1 << (w % 8)) - 1
                    packed[..., -1] &= tail
                    ignored[..., -1] &= tail
                visible = present[:, -n_new:].astype(bool) & packed.any(axis=(2, 3))
                if occ_void_absent_guard:
                    visible &= ~ignored.any(axis=(2, 3))
                self._occlude(batch, micro, c0, n_new, occ_aug_prob, visible)
            kwargs: dict[str, Any] = {}
            if self.manager.carry_state_enabled:
                kwargs = dict(objbank_state=_map_bank_rows(states, torch.cat), update_objbank_state=True)
                if self.frontier:
                    kwargs["objbank_update_last_n"] = n_new
            self.pending[micro] = (snapshot, rows, quota_domains, reservations)
        except BaseException:
            # Refund and restore BEFORE popping `self.pending[micro]` so an interrupt anywhere in
            # exception cleanup keeps the receipt tracked for idempotent `finish_step(True)` recovery.
            if (self._pending_reserve_tx_tags or self._pending_in_flight_dseqs) and self.quota_pool is not None:
                with getattr(self.quota_pool, "_lock", contextlib.nullcontext()):
                    self._recover_pending_reserve_orphans_locked(reservations)
            self._refund_reservations(reservations)
            sampler.load_state_dict(snapshot)
            self.pending.pop(micro, None)
            raise
        return batch, kwargs

    def stage(self, micro: int, prompt: torch.Tensor, out: Mapping[str, Any]) -> None:
        if micro not in self.pending:
            raise RuntimeError(f"Cannot stage unknown microbatch {micro}")
        state = out.get("objbank_next_state")
        if self.manager.carry_state_enabled and state is None:
            raise RuntimeError("Missing post-chunk bank state")
        rows = self.pending[micro][1]
        if not rows:
            raise RuntimeError(f"Cannot stage incomplete draw for microbatch {micro}")
        for i, (key, times, chunk) in enumerate(rows):
            row = _map_bank_rows([state], lambda xs: xs[0][i:i+1])
            self.manager.stage_outgoing(key, row, prompt_mask=prompt[i], frame_timestamps=times,
                                        micro_step=micro, is_new_episode=chunk == 0)
        # Only mark microbatch staged when EVERY expected row actually landed in `manager._staged`
        # (never when `stage_outgoing()` was suppressed by replay/checkpoint guards!).
        if all(key in self.manager._staged for key, _, _ in rows):
            self.staged_micros.add(micro)

    def _restore_failed_commit(self, *, lock_held: bool = False) -> None:
        """Idempotently uncommit published quota and restore manager/stream state after an aborted commit."""
        rec = self._pending_commit_rollback
        if rec is None:
            return
        all_res_commit, snap = rec
        pool_ctx = (
            contextlib.nullcontext()
            if lock_held or self.quota_pool is None
            else getattr(self.quota_pool, "_lock", contextlib.nullcontext())
        )
        with pool_ctx:
            if all_res_commit:
                self._uncommit_quota_locked(all_res_commit)
        self.manager._committed = dict(snap["committed"])
        self.manager._staged = dict(snap["staged"])
        self.manager._staged_tokens = set(snap["staged_tokens"])
        self.manager._active_step_id = snap["active_step"]
        self.manager.num_commits = snap["num_commits"]
        self.manager.num_rollbacks = snap["num_rollbacks"]
        self.manager.num_replays_ignored = snap["num_replays"]
        self.manager.max_streams = snap["max_streams"]
        self.cursor = snap["cursor"]
        if self.samplers != snap["samplers"]:
            self.samplers.clear()
            self.samplers.update(snap["samplers"])
        if self.pending != snap["pending"]:
            self.pending.clear()
            self.pending.update(snap["pending"])
        if self.staged_micros != snap["staged_micros"]:
            self.staged_micros.clear()
            self.staged_micros.update(snap["staged_micros"])
        self._pending_commit_rollback = None

    def finish_step(self, skipped: bool) -> None:
        if self._pending_commit_rollback is not None:
            self._restore_failed_commit(lock_held=False)
        if skipped:
            self._rollback_in_progress = True
            if (self._pending_reserve_tx_tags or self._pending_in_flight_dseqs) and self.quota_pool is not None:
                with getattr(self.quota_pool, "_lock", contextlib.nullcontext()):
                    self._recover_pending_reserve_orphans_locked()
            # Refund and restore each microbatch before popping it so an interrupt anywhere
            # leaves remaining reservations tracked in `self.pending` for idempotent retry.
            for micro in list(self.pending.keys()):
                snapshot, _, _, reservations = self.pending[micro]
                self._refund_reservations(reservations)
                reservations.clear()
                if micro in self.samplers:
                    self.samplers[micro].load_state_dict(snapshot)
                self.pending.pop(micro, None)
                self.staged_micros.discard(micro)
            # Prune non-contiguous never-committed initial samplers (e.g., aborted `draw(1)` without `0`)
            # while keeping contiguous `0..` samplers intact for retryable initial-step tests.
            if int(self.cursor * self.fraction) == 0 and self.samplers:
                contig = 0
                while contig in self.samplers:
                    contig += 1
                for m_gap in [m for m, sp in self.samplers.items() if m >= contig and sp._cursor == 0]:
                    self.samplers.pop(m_gap, None)
            self.manager.rollback_step()
            self.staged_micros.clear()
            self._rollback_in_progress = False
            return
        if self._rollback_in_progress:
            raise RuntimeError("Cannot commit while a previous sequential carry rollback is incomplete")
        is_scheduled = int((self.cursor + 1) * self.fraction) > int(self.cursor * self.fraction)
        if is_scheduled and not self.pending:
            raise RuntimeError("Sequential carry cannot commit a scheduled carry step with zero drawn microbatches")
        if not is_scheduled and self.pending:
            raise RuntimeError("Sequential carry cannot commit drawn microbatches on an unscheduled step")
        if self.pending:
            if int(self.cursor * self.fraction) > 0:
                if set(self.pending.keys()) != set(self.samplers.keys()):
                    raise RuntimeError(
                        f"Sequential carry commit missing established microbatches: "
                        f"pending={sorted(self.pending.keys())} != samplers={sorted(self.samplers.keys())}"
                    )
            else:
                expected_init_micros = set(range(len(self.pending)))
                if set(self.pending.keys()) != expected_init_micros:
                    raise RuntimeError(
                        f"Sequential carry initial commit requires contiguous microbatch indices "
                        f"{sorted(expected_init_micros)}, got {sorted(self.pending.keys())}"
                    )
        if self.pending and (
            self.staged_micros != set(self.pending.keys())
            or any(not rows for _, rows, _, _ in self.pending.values())
            or any(
                key not in self.manager._staged
                for _, rows, _, _ in self.pending.values()
                for key, _, _ in rows
            )
        ):
            raise RuntimeError("Sequential carry cannot commit before all drawn microbatches are staged")
        all_res = [r for _, _, _, reservations in self.pending.values() for r in reservations]
        pending_snap = dict(self.pending)
        rollback_snap = {
            "committed": dict(self.manager._committed),
            "staged": dict(self.manager._staged),
            "staged_tokens": set(self.manager._staged_tokens),
            "active_step": self.manager._active_step_id,
            "num_commits": self.manager.num_commits,
            "num_rollbacks": self.manager.num_rollbacks,
            "num_replays": self.manager.num_replays_ignored,
            "max_streams": self.manager.max_streams,
            "cursor": self.cursor,
            "pending": pending_snap,
            "staged_micros": set(self.staged_micros),
            "samplers": dict(self.samplers),
        }
        pool_lock = (
            getattr(self.quota_pool, "_lock", contextlib.nullcontext())
            if self.quota_pool is not None
            else contextlib.nullcontext()
        )
        with pool_lock:
            # Verify ALL reservations are still uncommitted BEFORE arming commit-rollback so a
            # missing/already-refunded draw can never be erroneously uncommitted during recovery.
            if self.quota_pool is not None and all_res:
                uncomm = getattr(self.quota_pool, "_uncommitted_entries", None)
                if isinstance(uncomm, Mapping):
                    for dom_idx, _, draw_seq in all_res:
                        ent = uncomm.get(int(draw_seq))
                        if ent is None or int(ent[0]) != int(dom_idx):
                            raise RuntimeError("Sequential carry quota reservation missing at commit")
            self._pending_commit_rollback = (tuple(all_res), rollback_snap)
            try:
                self._commit_quota_locked(all_res)
                # Retire displaced episodes only on commit, keeping skipped draws retryable.
                for snapshot, rows, _, _ in pending_snap.values():
                    for slot, old in snapshot["active_episodes"].items():
                        key, _, chunk = rows[slot]
                        if chunk == 0:
                            rec = old["record"]
                            prior = ChunkStreamKey(rec["video_id"], rec["obj_id"], old["aug_id"], self.rank, key.stream_idx)
                            if prior != key:
                                self.manager.reset_stream(prior)
                # Auto-grow manager capacity so >256 active carry rows never silently evict required predecessors.
                req_entries = len(self.manager._committed) + len(self.manager._staged)
                if self.manager.max_streams < req_entries:
                    self.manager.max_streams = req_entries
                self.manager.commit_step()
                for _, rows, _, _ in pending_snap.values():
                    for key, _, chunk in rows:
                        if chunk + 1 == self.chunks:
                            self.manager.reset_stream(key)
                self.cursor += 1
                if int(self.cursor * self.fraction) > 0:
                    for m_dead in [m for m, sp in self.samplers.items() if sp._cursor == 0 and m not in pending_snap]:
                        self.samplers.pop(m_dead, None)
                self.pending.clear()
                self.staged_micros.clear()
                self._pending_commit_rollback = None
            except BaseException:
                self._restore_failed_commit(lock_held=True)
                raise


__all__ = [
    "CANONICAL_HYB_DONOR_LEAVES",
    "ChunkStreamKey",
    "SequentialTrainingChunks",
    "CarriedStreamEntry",
    "DONOR_EXPECTED_2D_MATRICES",
    "DONOR_EXPECTED_MATRIX_NUMEL",
    "DONOR_EXPECTED_OWNED_PER_RANK_8GPU",
    "DONOR_EXPECTED_TOTAL_NUMEL",
    "ForkManifestInfo",
    "GraftAdamW",
    "GraftPhaseScheduleConfig",
    "GraftScheduleController",
    "MatchedSequentialChunkSampler",
    "OptimizerGroupIdentity",
    "OptimizerIdentityManifest",
    "RouterFreezeStateMachine",
    "SequentialChunkCarryManager",
    "StreamChunkAssignment",
    "VideoObjectRecord",
    "additive_load_donor_model",
    "build_graft_param_groups",
    "build_optimizer_identity_manifest",
    "build_replicated_graft_optimizer",
    "canonicalize_state_key",
    "clone_detached_tree",
    "collect_declared_graft_state_keys",
    "collect_tensor_storage_ptrs",
    "is_checkpoint_or_aux_replay_active",
    "iter_named_optimizer_leaves",
    "load_fork_blobs_cpu",
    "read_and_validate_fork_manifest",
    "suppress_carry_staging_guard",
    "tag_graft_module",
    "unwrap_raw_module",
    "validate_donor_matrix_partition",
    "validate_donor_optimizer_state_dict",
    "validate_optimizer_identity_manifest",
]
