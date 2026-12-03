"""Zero-train-cost aliased-safe weight-space Model Soup utility for ~128M VOS checkpoints.

Supports:
  - Uniform and custom-weighted averaging of 2+ compatible `best.ckpt` / `last.ckpt` / raw
    `state_dict` checkpoints strictly in FP64 accumulation with exact original dtype restoration.
  - Exact aliased-key reconciliation (`backbone.*` <-> `feature_encoder.backbone.*` plus full
    model-guided `named_parameters(remove_duplicate=False)` & `named_buffers(remove_duplicate=False)`
    reconciliation) guaranteeing `0.0e+00` alias drift and `strict=True` load parity.
  - Wortsman et al. (2022) Greedy Model Soup (`build_greedy_soup`) over an arbitrary validation
    `score_fn(state_dict) -> float`.
  - Atomic PID-tagged checkpoint serialization (`save_checkpoint_atomic`) with zero `/tmp` writes.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from src.security import safe_torch_load

W28_VALID_MEM_RETENTION_POLICIES: Tuple[str, ...] = (
    "fifo",
    "spread",
    "quality",
    "recent_fifo",
    "two_timescale",
)
W28_RETENTION_META_KEYS: Tuple[str, ...] = (
    "mem_retention_policy",
    "mem_retention_num_key",
    "mem_retention_min_gap",
    "asym_kv_pinned_slots",
    "asym_kv_pin_min_gap",
)


def _normalize_w28_policy(policy: Optional[str]) -> str:
    if policy is None:
        return "fifo"
    norm = str(policy).strip().lower()
    if not norm:
        return "fifo"
    if norm not in W28_VALID_MEM_RETENTION_POLICIES:
        raise ValueError(
            f"Unsupported mem_retention_policy={policy!r}; expected one of {W28_VALID_MEM_RETENTION_POLICIES}"
        )
    return norm


def default_w28_retention_config() -> Dict[str, Any]:
    """Return canonical default Wave-28 P2 retention kwargs (exact legacy behavior)."""
    return {
        "mem_retention_policy": "fifo",
        "mem_retention_num_key": 2,
        "mem_retention_min_gap": 4,
        "asym_kv_pinned_slots": 0,
        "asym_kv_pin_min_gap": 4,
    }


def is_w28_retention_active(cfg: Mapping[str, Any]) -> bool:
    """Return True iff any non-legacy Wave-28 P2 retention feature is enabled."""
    pol = _normalize_w28_policy(cfg.get("mem_retention_policy"))
    pin = int(cfg.get("asym_kv_pinned_slots", 0) or 0)
    return (pol != "fifo") or (pin > 0)


def _merge_w28_retention_from_mapping(dst: Dict[str, Any], src: Any) -> None:
    if not isinstance(src, Mapping):
        return
    if src.get("mem_retention_policy") is not None:
        dst["mem_retention_policy"] = _normalize_w28_policy(src["mem_retention_policy"])
    if src.get("mem_retention_num_key") is not None:
        nk = int(src["mem_retention_num_key"])
        if nk < 1:
            raise ValueError(f"mem_retention_num_key must be >= 1, got {nk}")
        dst["mem_retention_num_key"] = nk
    if src.get("mem_retention_min_gap") is not None:
        mg = int(src["mem_retention_min_gap"])
        if mg < 1:
            raise ValueError(f"mem_retention_min_gap must be >= 1, got {mg}")
        dst["mem_retention_min_gap"] = mg
    if src.get("asym_kv_pinned_slots") is not None:
        pin = int(src["asym_kv_pinned_slots"])
        if pin < 0:
            raise ValueError(f"asym_kv_pinned_slots must be >= 0, got {pin}")
        dst["asym_kv_pinned_slots"] = pin
    if src.get("asym_kv_pin_min_gap") is not None:
        pg = int(src["asym_kv_pin_min_gap"])
        if pg < 1:
            raise ValueError(f"asym_kv_pin_min_gap must be >= 1, got {pg}")
        dst["asym_kv_pin_min_gap"] = pg


def extract_w28_retention_config(
    ckpt_obj: Any,
    *,
    ckpt_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Infer Wave-28 P2 retention config from sibling `resolved_config.json`, `ckpt['config']['model']`, and top-level keys.

    Pure-Python (zero `src.models` import) so toy CLI runs without `nvSubquadratic` stay clean.
    Precedence (lowest -> highest): defaults -> sibling `resolved_config.json` -> `ckpt['config']['model']` -> top-level ckpt keys.
    """
    out = default_w28_retention_config()
    if ckpt_path is not None:
        cp = Path(ckpt_path)
        for cand_dir in (cp.parent, cp.parent.parent):
            cfg_p = cand_dir / "resolved_config.json"
            if cfg_p.is_file():
                try:
                    raw = json.loads(cfg_p.read_text(encoding="utf-8"))
                    if isinstance(raw, Mapping) and isinstance(raw.get("model"), Mapping):
                        _merge_w28_retention_from_mapping(out, raw["model"])
                        break
                except Exception:
                    pass
    if isinstance(ckpt_obj, Mapping):
        raw_cfg = ckpt_obj.get("config")
        if isinstance(raw_cfg, Mapping) and isinstance(raw_cfg.get("model"), Mapping):
            _merge_w28_retention_from_mapping(out, raw_cfg["model"])
        _merge_w28_retention_from_mapping(out, ckpt_obj)
    return out


def model_w28_retention_metadata(
    model: Any,
    m_cfg: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Return Wave-28 P2 retention metadata dict for checkpoint persistence (`{}` when legacy default)."""
    out = default_w28_retention_config()
    if m_cfg is not None:
        _merge_w28_retention_from_mapping(out, m_cfg)
    prop = getattr(model, "propagator", None)
    if prop is not None:
        if hasattr(prop, "mem_retention_policy"):
            out["mem_retention_policy"] = _normalize_w28_policy(getattr(prop, "mem_retention_policy"))
        if hasattr(prop, "mem_retention_num_key"):
            nk = int(getattr(prop, "mem_retention_num_key"))
            if nk < 1:
                raise ValueError(f"mem_retention_num_key must be >= 1, got {nk}")
            out["mem_retention_num_key"] = nk
        if hasattr(prop, "mem_retention_min_gap"):
            mg = int(getattr(prop, "mem_retention_min_gap"))
            if mg < 1:
                raise ValueError(f"mem_retention_min_gap must be >= 1, got {mg}")
            out["mem_retention_min_gap"] = mg
    bb = getattr(model, "backbone", None)
    if bb is not None:
        if hasattr(bb, "asym_kv_pinned_slots"):
            pin = int(getattr(bb, "asym_kv_pinned_slots"))
            if pin < 0:
                raise ValueError(f"asym_kv_pinned_slots must be >= 0, got {pin}")
            out["asym_kv_pinned_slots"] = pin
        if hasattr(bb, "asym_kv_pin_min_gap"):
            pg = int(getattr(bb, "asym_kv_pin_min_gap"))
            if pg < 1:
                raise ValueError(f"asym_kv_pin_min_gap must be >= 1, got {pg}")
            out["asym_kv_pin_min_gap"] = pg
    return out if is_w28_retention_active(out) else {}

DEFAULT_ALIAS_PREFIX_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("backbone.", "feature_encoder.backbone."),
    ("neck.", "feature_encoder.neck."),
)
DEFAULT_EMA_SOUP_PREFERRED_SHADOWS: Tuple[str, ...] = ("swa_75", "power_s015", "swa_90")


def strip_wrapper_prefixes(sd: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Strip `_orig_mod.` and `module.` wrapper prefixes from state_dict keys."""
    return {
        str(k).replace("_orig_mod.", "").replace("module.", ""): v
        for k, v in sd.items()
    }


def extract_checkpoint_state_dict(
    ckpt: Any,
    *,
    source: str = "auto",
) -> Tuple[Dict[str, torch.Tensor], str, Dict[str, Any]]:
    """Extract a clean CPU state_dict and metadata from a loaded checkpoint or raw state_dict.

    Args:
        ckpt: Loaded `torch.load(...)` object (checkpoint dict or raw tensor mapping).
        source: `"auto"` (prefers `ema_model -> model -> state_dict`), `"ema_model"`, or `"model"`.

    Returns:
        `(cleaned_state_dict, resolved_source, metadata_dict)`
    """
    if not isinstance(ckpt, Mapping):
        raise TypeError(f"Expected checkpoint mapping, got {type(ckpt).__name__}")

    src_mode = str(source).strip().lower()
    if src_mode not in ("auto", "ema_model", "model", "state_dict"):
        raise ValueError(
            f"Unsupported source={source!r}; expected 'auto', 'ema_model', 'model', or 'state_dict'"
        )

    meta: Dict[str, Any] = {}
    is_ckpt_envelope = any(k in ckpt for k in ("model", "ema_model", "arch", "best_ema", "config"))

    if src_mode == "ema_model":
        raw_sd = ckpt.get("ema_model")
        if not isinstance(raw_sd, Mapping):
            raise KeyError("Requested source='ema_model', but checkpoint has no valid 'ema_model' mapping")
        resolved_src = "ema_model"
    elif src_mode == "model":
        raw_sd = ckpt.get("model")
        if not isinstance(raw_sd, Mapping):
            raise KeyError("Requested source='model', but checkpoint has no valid 'model' mapping")
        resolved_src = "model"
    elif src_mode == "state_dict":
        raw_sd = ckpt
        resolved_src = "state_dict"
    else:
        if isinstance(ckpt.get("ema_model"), Mapping):
            raw_sd = ckpt["ema_model"]
            resolved_src = "ema_model"
        elif isinstance(ckpt.get("model"), Mapping):
            raw_sd = ckpt["model"]
            resolved_src = "model"
        elif not is_ckpt_envelope:
            raw_sd = ckpt
            resolved_src = "state_dict"
        else:
            raise KeyError("Checkpoint dict contains neither 'ema_model' nor 'model' state_dict")

    if is_ckpt_envelope:
        for mk in (
            "arch",
            "ref_hw",
            "window_t",
            "best_ema",
            "step",
            "best_jf",
            "best_davis17_jf",
            "config",
            *W28_RETENTION_META_KEYS,
        ):
            if mk in ckpt:
                meta[mk] = ckpt[mk]

    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in strip_wrapper_prefixes(raw_sd).items():
        if not isinstance(v, torch.Tensor):
            raise TypeError(f"Non-tensor entry in state_dict[{k!r}]: {type(v).__name__}")
        cleaned[k] = v.detach().cpu()

    if not cleaned:
        raise ValueError("Extracted empty state_dict from checkpoint")
    return cleaned, resolved_src, meta


def _collect_alias_pairs(
    keys: Mapping[str, Any],
    *,
    model: Optional[nn.Module] = None,
    alias_prefix_pairs: Sequence[Tuple[str, str]] = DEFAULT_ALIAS_PREFIX_PAIRS,
) -> List[Tuple[str, str]]:
    """Collect deterministic `(canonical_key, alias_key)` pairs present in `keys`."""
    pairs: Dict[Tuple[str, str], None] = {}

    if model is not None:
        canon_param_by_id: Dict[int, str] = {}
        for name, p in model.named_parameters():
            clean_n = name.replace("_orig_mod.", "").replace("module.", "")
            canon_param_by_id[id(p)] = clean_n
        for alias_name, p in model.named_parameters(remove_duplicate=False):
            clean_a = alias_name.replace("_orig_mod.", "").replace("module.", "")
            canon_n = canon_param_by_id.get(id(p))
            if canon_n is not None and canon_n != clean_a and canon_n in keys and clean_a in keys:
                pairs[(canon_n, clean_a)] = None

        canon_buf_by_id: Dict[int, str] = {}
        for name, b in model.named_buffers():
            clean_n = name.replace("_orig_mod.", "").replace("module.", "")
            canon_buf_by_id[id(b)] = clean_n
        for alias_name, b in model.named_buffers(remove_duplicate=False):
            clean_a = alias_name.replace("_orig_mod.", "").replace("module.", "")
            canon_n = canon_buf_by_id.get(id(b))
            if canon_n is not None and canon_n != clean_a and canon_n in keys and clean_a in keys:
                pairs[(canon_n, clean_a)] = None

    for canon_pref, alias_pref in alias_prefix_pairs:
        for k in keys:
            if k.startswith(canon_pref):
                alias_k = alias_pref + k[len(canon_pref) :]
                if alias_k != k and alias_k in keys:
                    pairs[(k, alias_k)] = None

    return list(pairs.keys())


def reconcile_aliased_state_dict(
    sd: Mapping[str, torch.Tensor],
    *,
    model: Optional[nn.Module] = None,
    alias_prefix_pairs: Sequence[Tuple[str, str]] = DEFAULT_ALIAS_PREFIX_PAIRS,
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Ensure every aliased key (e.g. `feature_encoder.backbone.*`) inherits its canonical tensor."""
    out = strip_wrapper_prefixes(sd)
    pairs = _collect_alias_pairs(out, model=model, alias_prefix_pairs=alias_prefix_pairs)
    for canon_k, alias_k in pairs:
        out[alias_k] = out[canon_k]
    return out, len(pairs)


def verify_alias_parity(
    sd: Mapping[str, torch.Tensor],
    *,
    model: Optional[nn.Module] = None,
    alias_prefix_pairs: Sequence[Tuple[str, str]] = DEFAULT_ALIAS_PREFIX_PAIRS,
) -> Tuple[float, int]:
    """Return `(max_abs_diff, num_alias_pairs)` across all aliased keys in `sd`."""
    clean = strip_wrapper_prefixes(sd)
    pairs = _collect_alias_pairs(clean, model=model, alias_prefix_pairs=alias_prefix_pairs)
    max_diff = 0.0
    for canon_k, alias_k in pairs:
        a = clean[canon_k]
        b = clean[alias_k]
        if a.shape != b.shape:
            raise ValueError(
                f"Alias shape mismatch between {canon_k!r} {tuple(a.shape)} and {alias_k!r} {tuple(b.shape)}"
            )
        if a.is_floating_point() or b.is_floating_point():
            diff = float((a.float() - b.float()).abs().max().item()) if a.numel() > 0 else 0.0
        else:
            diff = 0.0 if bool(torch.equal(a, b)) else float("inf")
        if diff > max_diff:
            max_diff = diff
    return max_diff, len(pairs)


def _normalize_soup_weights(n: int, weights: Optional[Sequence[float]]) -> List[float]:
    if n < 1:
        raise ValueError(f"Expected at least 1 state_dict, got {n}")
    if weights is None:
        return [1.0 / float(n)] * n
    if len(weights) != n:
        raise ValueError(f"Length of weights ({len(weights)}) must match number of checkpoints ({n})")
    raw = [float(w) for w in weights]
    for idx, w in enumerate(raw):
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"Soup weight[{idx}] must be finite and >= 0.0, got {w!r}")
    total = sum(raw)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Soup weights must have strictly positive sum, got {raw!r}")
    return [w / total for w in raw]


@torch.no_grad()
def average_state_dicts(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    weights: Optional[Sequence[float]] = None,
    *,
    model: Optional[nn.Module] = None,
    alias_prefix_pairs: Sequence[Tuple[str, str]] = DEFAULT_ALIAS_PREFIX_PAIRS,
    non_float_mode: str = "highest_weight",
    check_finite: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Compute an aliased-safe FP64-accumulated weight-space average of compatible state_dicts.

    Args:
        state_dicts: Sequence of 1+ state_dicts with identical keys and tensor shapes.
        weights: Optional non-negative weights (automatically normalized to sum to 1.0).
        model: Optional reference `nn.Module` for exact `named_parameters`/`named_buffers` alias discovery.
        alias_prefix_pairs: Fallback canonical->alias prefix pairs used even when `model is None`.
        non_float_mode: Strategy for integer/bool buffers (`"highest_weight"`, `"first"`, or `"max"`).
        check_finite: Reject any state_dict containing NaN or Inf floating tensors.

    Returns:
        `(averaged_state_dict, stats_dict)`
    """
    n = len(state_dicts)
    norm_w = _normalize_soup_weights(n, weights)
    nf_mode = str(non_float_mode).strip().lower()
    if nf_mode not in ("highest_weight", "first", "max"):
        raise ValueError(
            f"Unsupported non_float_mode={non_float_mode!r}; expected 'highest_weight', 'first', or 'max'"
        )

    reconciled: List[Dict[str, torch.Tensor]] = []
    input_alias_counts: List[int] = []
    for idx, raw_sd in enumerate(state_dicts):
        rec_sd, n_pairs = reconcile_aliased_state_dict(
            raw_sd, model=model, alias_prefix_pairs=alias_prefix_pairs
        )
        reconciled.append(rec_sd)
        input_alias_counts.append(n_pairs)

    ref_sd = reconciled[0]
    ref_keys = list(ref_sd.keys())
    ref_key_set = set(ref_keys)
    for idx in range(1, n):
        cur_sd = reconciled[idx]
        cur_keys = set(cur_sd.keys())
        if cur_keys != ref_key_set:
            missing = sorted(ref_key_set - cur_keys)[:8]
            extra = sorted(cur_keys - ref_key_set)[:8]
            raise ValueError(
                f"State dict key mismatch at index {idx}: "
                f"missing={missing} (total {len(ref_key_set - cur_keys)}), "
                f"extra={extra} (total {len(cur_keys - ref_key_set)})"
            )
        for k in ref_keys:
            if cur_sd[k].shape != ref_sd[k].shape:
                raise ValueError(
                    f"Tensor shape mismatch for key {k!r} at index {idx}: "
                    f"expected {tuple(ref_sd[k].shape)}, got {tuple(cur_sd[k].shape)}"
                )

    # Identify alias targets so we average canonical tensors once and mirror exact tensor objects to aliases
    alias_pairs = _collect_alias_pairs(ref_sd, model=model, alias_prefix_pairs=alias_prefix_pairs)
    alias_to_canon: Dict[str, str] = {alias_k: canon_k for canon_k, alias_k in alias_pairs}
    best_w_idx = max(range(n), key=lambda i: norm_w[i])

    out_sd: Dict[str, torch.Tensor] = {}
    num_float_keys = 0
    num_non_float_keys = 0

    for k in ref_keys:
        if k in alias_to_canon:
            continue
        ref_t = ref_sd[k]
        if ref_t.is_floating_point():
            num_float_keys += 1
            acc = torch.zeros(ref_t.shape, dtype=torch.float64, device="cpu")
            for idx in range(n):
                wi = norm_w[idx]
                if wi == 0.0:
                    continue
                ti = reconciled[idx][k].detach().cpu()
                if check_finite and ti.numel() > 0 and not bool(torch.isfinite(ti).all().item()):
                    raise ValueError(
                        f"Non-finite values detected in checkpoint index {idx} tensor {k!r}"
                    )
                acc.add_(ti.to(dtype=torch.float64), alpha=wi)
            out_sd[k] = acc.to(dtype=ref_t.dtype)
        else:
            num_non_float_keys += 1
            if nf_mode == "first":
                out_sd[k] = reconciled[0][k].detach().cpu().clone()
            elif nf_mode == "highest_weight":
                out_sd[k] = reconciled[best_w_idx][k].detach().cpu().clone()
            else:
                active = [reconciled[i][k].detach().cpu() for i in range(n) if norm_w[i] > 0.0]
                cur = active[0].clone()
                for nxt in active[1:]:
                    cur = torch.maximum(cur, nxt)
                out_sd[k] = cur

    # Populate aliased keys from their exact averaged canonical tensors (preserving exact key order)
    ordered_out: Dict[str, torch.Tensor] = {}
    for k in ref_keys:
        if k in alias_to_canon:
            ordered_out[k] = out_sd[alias_to_canon[k]]
        else:
            ordered_out[k] = out_sd[k]

    max_alias_diff, n_verified_pairs = verify_alias_parity(
        ordered_out, model=model, alias_prefix_pairs=alias_prefix_pairs
    )
    if max_alias_diff != 0.0:
        raise RuntimeError(
            f"Internal error: souped state_dict alias parity check failed (max_diff={max_alias_diff})"
        )

    stats = {
        "num_inputs": n,
        "normalized_weights": norm_w,
        "num_total_keys": len(ordered_out),
        "num_float_keys": num_float_keys,
        "num_non_float_keys": num_non_float_keys,
        "num_reconciled_aliases": n_verified_pairs,
        "max_alias_diff": max_alias_diff,
        "input_alias_counts": input_alias_counts,
        "non_float_mode": nf_mode,
    }
    return ordered_out, stats


def _load_and_validate_checkpoints(
    ckpt_paths: Sequence[Union[str, Path]],
    *,
    source: str = "auto",
    verify_arch: bool = True,
) -> Tuple[List[Dict[str, torch.Tensor]], List[str], List[Dict[str, Any]], Optional[str]]:
    if len(ckpt_paths) < 2:
        raise ValueError(f"Model soup requires at least 2 checkpoints, got {len(ckpt_paths)}")
    sds: List[Dict[str, torch.Tensor]] = []
    sources: List[str] = []
    metas: List[Dict[str, Any]] = []
    archs: List[Optional[str]] = []
    ret_sigs: List[Tuple[Any, ...]] = []

    for raw_p in ckpt_paths:
        p = Path(raw_p)
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        ckpt = safe_torch_load(p, map_location="cpu")
        sd, res_src, meta = extract_checkpoint_state_dict(ckpt, source=source)
        ret_cfg = extract_w28_retention_config(ckpt, ckpt_path=p)
        if is_w28_retention_active(ret_cfg):
            meta.update(ret_cfg)
        ret_sigs.append(
            (
                ret_cfg["mem_retention_policy"],
                ret_cfg["mem_retention_num_key"] if ret_cfg["mem_retention_policy"] != "fifo" else None,
                ret_cfg["mem_retention_min_gap"] if ret_cfg["mem_retention_policy"] != "fifo" else None,
                ret_cfg["asym_kv_pinned_slots"],
                ret_cfg["asym_kv_pin_min_gap"] if ret_cfg["asym_kv_pinned_slots"] > 0 else None,
            )
        )
        sds.append(sd)
        sources.append(res_src)
        metas.append(meta)
        archs.append(str(meta["arch"]) if meta.get("arch") is not None else None)

    known_archs = [a for a in archs if a is not None]
    resolved_arch: Optional[str] = known_archs[0] if known_archs else None
    if verify_arch and len(set(known_archs)) > 1:
        raise ValueError(
            f"Incompatible checkpoint architectures for model soup: {list(zip([str(p) for p in ckpt_paths], archs))}"
        )
    if verify_arch and len(set(ret_sigs)) > 1:
        raise ValueError(
            f"Incompatible Wave-28 retention configs for model soup: {list(zip([str(p) for p in ckpt_paths], ret_sigs))}"
        )
    return sds, sources, metas, resolved_arch


def _pack_soup_checkpoint(
    soup_sd: Dict[str, torch.Tensor],
    *,
    arch: Optional[str],
    base_meta: Mapping[str, Any],
    soup_metadata: Dict[str, Any],
) -> Dict[str, Any]:
    ckpt_out: Dict[str, Any] = {
        "best_ema": "model_soup",
        "model": soup_sd,
        "ema_model": soup_sd,
        "soup_metadata": soup_metadata,
    }
    if arch is not None:
        ckpt_out["arch"] = arch
    if base_meta.get("ref_hw") is not None:
        ckpt_out["ref_hw"] = list(base_meta["ref_hw"])
    if base_meta.get("window_t") is not None:
        ckpt_out["window_t"] = int(base_meta["window_t"])
    if base_meta.get("config") is not None:
        ckpt_out["config"] = copy.deepcopy(base_meta["config"])
    for rk in W28_RETENTION_META_KEYS:
        if base_meta.get(rk) is not None:
            ckpt_out[rk] = base_meta[rk]
    return ckpt_out


def build_uniform_soup(
    ckpt_paths: Sequence[Union[str, Path]],
    *,
    weights: Optional[Sequence[float]] = None,
    source: str = "auto",
    model: Optional[nn.Module] = None,
    alias_prefix_pairs: Sequence[Tuple[str, str]] = DEFAULT_ALIAS_PREFIX_PAIRS,
    verify_arch: bool = True,
    non_float_mode: str = "highest_weight",
    check_finite: bool = True,
) -> Dict[str, Any]:
    """Build a uniform or weighted aliased-safe Model Soup checkpoint from 2+ checkpoints."""
    sds, sources, metas, arch = _load_and_validate_checkpoints(
        ckpt_paths, source=source, verify_arch=verify_arch
    )
    soup_sd, stats = average_state_dicts(
        sds,
        weights=weights,
        model=model,
        alias_prefix_pairs=alias_prefix_pairs,
        non_float_mode=non_float_mode,
        check_finite=check_finite,
    )
    norm_w: List[float] = stats["normalized_weights"]
    best_w_idx = max(range(len(norm_w)), key=lambda i: norm_w[i])
    meta_payload = {
        "method": "weighted" if weights is not None else "uniform",
        "checkpoints": [str(Path(p)) for p in ckpt_paths],
        "sources": sources,
        "input_weights": [float(w) for w in weights] if weights is not None else None,
        "normalized_weights": norm_w,
        "num_reconciled_aliases": int(stats["num_reconciled_aliases"]),
        "max_alias_diff": float(stats["max_alias_diff"]),
        "num_float_keys": int(stats["num_float_keys"]),
        "num_non_float_keys": int(stats["num_non_float_keys"]),
        "non_float_mode": str(stats["non_float_mode"]),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    return _pack_soup_checkpoint(
        soup_sd, arch=arch, base_meta=metas[best_w_idx], soup_metadata=meta_payload
    )


def build_greedy_soup(
    ckpt_paths: Sequence[Union[str, Path]],
    score_fn: Callable[[Dict[str, torch.Tensor]], float],
    *,
    source: str = "auto",
    model: Optional[nn.Module] = None,
    alias_prefix_pairs: Sequence[Tuple[str, str]] = DEFAULT_ALIAS_PREFIX_PAIRS,
    verify_arch: bool = True,
    min_gain: float = 0.0,
    initial_scores: Optional[Sequence[float]] = None,
    non_float_mode: str = "highest_weight",
    check_finite: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Build a Wortsman et al. (2022) Greedy Model Soup over 2+ compatible checkpoints.

    1. Reconciles aliases & validates arch/key/shape/finiteness across all candidates.
    2. Sorts candidates descending by individual validation score (`initial_scores` or `score_fn`).
    3. Seeds the soup with the top checkpoint, then adds each remaining candidate iff uniform
       averaging with the current ingredients improves `score_fn` by strictly `> min_gain`.
    """
    sds, sources, metas, arch = _load_and_validate_checkpoints(
        ckpt_paths, source=source, verify_arch=verify_arch
    )
    # Upfront compatibility + finiteness validation across all candidates
    _, _ = average_state_dicts(
        sds,
        weights=None,
        model=model,
        alias_prefix_pairs=alias_prefix_pairs,
        non_float_mode=non_float_mode,
        check_finite=check_finite,
    )

    reconciled_sds = [
        reconcile_aliased_state_dict(sd, model=model, alias_prefix_pairs=alias_prefix_pairs)[0]
        for sd in sds
    ]

    if initial_scores is not None:
        if len(initial_scores) != len(ckpt_paths):
            raise ValueError(
                f"len(initial_scores) ({len(initial_scores)}) != len(ckpt_paths) ({len(ckpt_paths)})"
            )
        ind_scores = [float(s) for s in initial_scores]
    else:
        ind_scores = [float(score_fn(sd)) for sd in reconciled_sds]

    order = sorted(range(len(ckpt_paths)), key=lambda i: ind_scores[i], reverse=True)
    selected: List[int] = [order[0]]
    best_score = ind_scores[order[0]]
    best_sd, best_stats = average_state_dicts(
        [reconciled_sds[order[0]]],
        weights=[1.0],
        model=model,
        alias_prefix_pairs=alias_prefix_pairs,
        non_float_mode=non_float_mode,
        check_finite=check_finite,
    )

    trace: List[Dict[str, Any]] = [
        {
            "step": 0,
            "candidate_index": order[0],
            "checkpoint": str(Path(ckpt_paths[order[0]])),
            "individual_score": ind_scores[order[0]],
            "soup_score": best_score,
            "delta": 0.0,
            "accepted": True,
            "num_ingredients": 1,
        }
    ]

    gain_tol = float(min_gain)
    for step_idx, cand_i in enumerate(order[1:], start=1):
        trial_indices = selected + [cand_i]
        cand_sd, cand_stats = average_state_dicts(
            [reconciled_sds[i] for i in trial_indices],
            weights=None,
            model=model,
            alias_prefix_pairs=alias_prefix_pairs,
            non_float_mode=non_float_mode,
            check_finite=check_finite,
        )
        cand_score = float(score_fn(cand_sd))
        delta = cand_score - best_score
        accepted = delta > gain_tol
        if accepted:
            selected = trial_indices
            best_score = cand_score
            best_sd = cand_sd
            best_stats = cand_stats
        trace.append(
            {
                "step": step_idx,
                "candidate_index": cand_i,
                "checkpoint": str(Path(ckpt_paths[cand_i])),
                "individual_score": ind_scores[cand_i],
                "soup_score": cand_score,
                "delta": delta,
                "accepted": accepted,
                "num_ingredients": len(selected),
            }
        )

    meta_payload = {
        "method": "greedy",
        "checkpoints": [str(Path(ckpt_paths[i])) for i in selected],
        "all_candidates": [str(Path(p)) for p in ckpt_paths],
        "selected_indices": list(selected),
        "sources": [sources[i] for i in selected],
        "normalized_weights": list(best_stats["normalized_weights"]),
        "best_score": float(best_score),
        "min_gain": gain_tol,
        "num_reconciled_aliases": int(best_stats["num_reconciled_aliases"]),
        "max_alias_diff": float(best_stats["max_alias_diff"]),
        "num_float_keys": int(best_stats["num_float_keys"]),
        "num_non_float_keys": int(best_stats["num_non_float_keys"]),
        "non_float_mode": str(best_stats["non_float_mode"]),
        "trace": trace,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    soup_ckpt = _pack_soup_checkpoint(
        best_sd, arch=arch, base_meta=metas[selected[0]], soup_metadata=meta_payload
    )
    return soup_ckpt, trace


def save_checkpoint_atomic(ckpt: Mapping[str, Any], out_path: Union[str, Path]) -> Path:
    """Atomically write checkpoint via PID-tagged temp file in `out_path.parent` + `os.replace`."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
    try:
        torch.save(dict(ckpt), tmp_path)
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return dest


def _ema_family_prefix(name: str) -> str:
    low = str(name).strip().lower()
    if low.startswith("swa"):
        return "swa"
    if low.startswith("power"):
        return "power"
    if low.startswith("warmup"):
        return "warmup"
    return low.split("_", 1)[0] or low


def select_diverse_ema_soup_shadows(
    available_shadows: Sequence[str],
    *,
    ema_evals: Optional[Mapping[str, Mapping[str, Any]]] = None,
    preferred: Sequence[str] = DEFAULT_EMA_SOUP_PREFERRED_SHADOWS,
    max_candidates: int = 3,
) -> List[str]:
    """Select up to `max_candidates` diverse in-run EMA/SWA shadows for weight-space souping.

    Prioritizes `preferred` (`("swa_75", "power_s015", "swa_90")` by default — spanning long SWA,
    medium power-EMA, and late SWA horizons) when present in `available_shadows`. Any remaining
    slots up to `max_candidates` are filled from remaining shadows sorted by `JF_mean` descending
    (favoring distinct EMA family prefixes first when scores are available or tied).
    """
    cap = int(max_candidates)
    if cap <= 0:
        return []
    avail_ordered: List[str] = []
    seen_avail: set[str] = set()
    for s in available_shadows:
        sn = str(s).strip()
        if sn and sn != "raw" and sn not in seen_avail:
            seen_avail.add(sn)
            avail_ordered.append(sn)
    if not avail_ordered:
        return []

    selected: List[str] = []
    for pref in preferred:
        p_name = str(pref).strip()
        if p_name in seen_avail and p_name not in selected:
            selected.append(p_name)
            if len(selected) >= cap:
                return selected

    remaining = [s for s in avail_ordered if s not in selected]
    if not remaining:
        return selected

    def _score_of(sname: str) -> float:
        if not isinstance(ema_evals, Mapping):
            return float("-inf")
        entry = ema_evals.get(sname)
        if isinstance(entry, Mapping):
            val = entry.get("JF_mean", entry.get("jf_mean"))
            if val is not None and math.isfinite(float(val)):
                return float(val)
        return float("-inf")

    used_families = {_ema_family_prefix(s) for s in selected}
    # First pick best-scoring candidate from any unrepresented family, then best overall
    remaining_sorted = sorted(remaining, key=lambda s: (-_score_of(s), avail_ordered.index(s)))
    for s in list(remaining_sorted):
        if len(selected) >= cap:
            break
        fam = _ema_family_prefix(s)
        if fam not in used_families:
            selected.append(s)
            used_families.add(fam)
            remaining_sorted.remove(s)
    for s in remaining_sorted:
        if len(selected) >= cap:
            break
        selected.append(s)
    return selected


def compute_state_dict_pairwise_diversity(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute FP64 pairwise L2 distance, relative L2 diff, and global cosine similarity across SDs."""
    n = len(state_dicts)
    if n < 2:
        return {"pairs": [], "mean_rel_l2": 0.0, "max_rel_l2": 0.0, "min_cosine": 1.0}
    names = [str(x) for x in labels] if labels is not None and len(labels) == n else [f"m{i}" for i in range(n)]
    float_keys = sorted(
        k for k, v in state_dicts[0].items() if isinstance(v, torch.Tensor) and v.is_floating_point()
    )
    pairs: List[Dict[str, Any]] = []
    rel_l2s: List[float] = []
    cosines: List[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            sq_diff = 0.0
            sq_i = 0.0
            sq_j = 0.0
            dot_ij = 0.0
            for k in float_keys:
                ti = state_dicts[i][k].detach().to(dtype=torch.float64)
                tj = state_dicts[j][k].detach().to(dtype=torch.float64)
                diff = ti - tj
                sq_diff += float(torch.sum(diff * diff).item())
                sq_i += float(torch.sum(ti * ti).item())
                sq_j += float(torch.sum(tj * tj).item())
                dot_ij += float(torch.sum(ti * tj).item())
            l2_dist = math.sqrt(max(sq_diff, 0.0))
            norm_i = math.sqrt(max(sq_i, 0.0))
            norm_j = math.sqrt(max(sq_j, 0.0))
            rel_l2 = l2_dist / max(norm_i, norm_j, 1e-12)
            cos = dot_ij / max(norm_i * norm_j, 1e-12)
            cos = max(-1.0, min(1.0, cos))
            rel_l2s.append(rel_l2)
            cosines.append(cos)
            pairs.append(
                {
                    "a": names[i],
                    "b": names[j],
                    "l2_dist": round(l2_dist, 6),
                    "rel_l2": round(rel_l2, 6),
                    "cosine": round(cos, 8),
                }
            )
    return {
        "pairs": pairs,
        "mean_rel_l2": round(sum(rel_l2s) / len(rel_l2s), 6),
        "max_rel_l2": round(max(rel_l2s), 6),
        "min_cosine": round(min(cosines), 8),
    }


def discover_ema_soup_candidates(
    run_dir: Union[str, Path],
    *,
    shadow_names: Optional[Sequence[str]] = None,
) -> List[Path]:
    """Discover saved opt-in in-run EMA soup candidate checkpoints under `<run_dir>/ema_soup_candidates/`."""
    cand_dir = Path(run_dir) / "ema_soup_candidates"
    if not cand_dir.is_dir():
        raise FileNotFoundError(
            f"No ema_soup_candidates directory found in {run_dir} "
            "(run training with --save-ema-soup-candidates to emit diverse shadow candidates)"
        )
    wanted = [str(s).strip() for s in shadow_names if str(s).strip()] if shadow_names else None
    manifest_p = cand_dir / "manifest.json"
    ordered: List[Path] = []
    if manifest_p.is_file():
        try:
            man = json.loads(manifest_p.read_text())
            for entry in man.get("candidates", []):
                ename = str(entry.get("ema_name", ""))
                epath = Path(entry.get("path", "")) if entry.get("path") else (cand_dir / f"{ename}.ckpt")
                if not epath.is_file():
                    epath = cand_dir / f"{ename}.ckpt"
                if epath.is_file():
                    if wanted is None or ename in wanted or epath.stem in wanted:
                        ordered.append(epath)
        except Exception:
            ordered = []
    if not ordered:
        for cp in sorted(cand_dir.glob("*.ckpt")):
            if wanted is None or cp.stem in wanted:
                ordered.append(cp)
    if len(ordered) < 2:
        raise ValueError(
            f"Expected >= 2 EMA soup candidate checkpoints in {cand_dir}, found {len(ordered)} "
            f"({[p.name for p in ordered]})"
        )
    return ordered


def build_in_run_ema_soup(
    run_dir_or_ckpts: Union[str, Path, Sequence[Union[str, Path]]],
    *,
    weights: Optional[Sequence[float]] = None,
    shadow_names: Optional[Sequence[str]] = None,
    model: Optional[nn.Module] = None,
    out_path: Optional[Union[str, Path]] = None,
    non_float_mode: str = "highest_weight",
) -> Dict[str, Any]:
    """Build a verified weight-space soup from in-run multi-EMA shadow candidates.

    Accepts either a training `run_dir` containing `ema_soup_candidates/*.ckpt` (emitted via
    `--save-ema-soup-candidates`) or an explicit sequence of 2+ candidate checkpoint paths.
    Computes exact FP64 uniform/weighted averaging, `0.0e+00` alias reconciliation, and
    pairwise L2/cosine shadow diversity diagnostics; optionally saves atomically to `out_path`.
    """
    if isinstance(run_dir_or_ckpts, (str, Path)):
        cand_paths = discover_ema_soup_candidates(run_dir_or_ckpts, shadow_names=shadow_names)
        source_run_dir: Optional[str] = str(Path(run_dir_or_ckpts))
    else:
        cand_paths = [Path(p) for p in run_dir_or_ckpts]
        if len(cand_paths) < 2:
            raise ValueError(f"build_in_run_ema_soup requires >= 2 checkpoints, got {len(cand_paths)}")
        source_run_dir = None

    soup_ckpt = build_uniform_soup(
        cand_paths,
        weights=weights,
        source="auto",
        model=model,
        verify_arch=True,
        non_float_mode=non_float_mode,
    )

    # Extract per-candidate SDs & labels for shadow diversity reporting
    cand_sds: List[Dict[str, torch.Tensor]] = []
    cand_labels: List[str] = []
    for cp in cand_paths:
        raw_ck = safe_torch_load(cp, map_location="cpu")
        sd, _, meta = extract_checkpoint_state_dict(raw_ck, source="auto")
        cand_sds.append(sd)
        lbl = str(raw_ck.get("ema_name") or meta.get("best_ema") or cp.stem) if isinstance(raw_ck, Mapping) else cp.stem
        cand_labels.append(lbl)

    diversity = compute_state_dict_pairwise_diversity(cand_sds, labels=cand_labels)
    sm = soup_ckpt["soup_metadata"]
    sm["method"] = "in_run_ema_soup"
    sm["shadow_names"] = cand_labels
    sm["source_run_dir"] = source_run_dir
    sm["shadow_diversity"] = diversity

    if out_path is not None:
        save_checkpoint_atomic(soup_ckpt, out_path)
    return soup_ckpt


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Zero-train-cost aliased-safe weight-space Model Soup for VOS checkpoints."
    )
    src_grp = parser.add_mutually_exclusive_group(required=True)
    src_grp.add_argument(
        "--ckpts",
        nargs="+",
        default=None,
        help="Paths to 2+ compatible checkpoints (.ckpt/.pt) to average.",
    )
    src_grp.add_argument(
        "--from-run-dir",
        type=str,
        default=None,
        help="Training run_dir containing opt-in ema_soup_candidates/*.ckpt shadows to soup.",
    )
    parser.add_argument(
        "--shadows",
        nargs="+",
        default=None,
        help="Optional subset of shadow names when using --from-run-dir (e.g. swa_75 power_s015 swa_90).",
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Destination path for atomic souped checkpoint.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional non-negative per-checkpoint weights (normalized automatically).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="auto",
        choices=("auto", "ema_model", "model", "state_dict"),
        help="State dict key to extract from each checkpoint (default: auto -> ema_model then model).",
    )
    parser.add_argument(
        "--non-float-mode",
        type=str,
        default="highest_weight",
        choices=("highest_weight", "first", "max"),
        help="Handling for non-floating buffers (default: highest_weight).",
    )
    parser.add_argument(
        "--no-verify-arch",
        action="store_true",
        help="Skip arch metadata equality check across checkpoints (key/shape checks still enforced).",
    )
    parser.add_argument(
        "--verify-model",
        action="store_true",
        help="Instantiate target arch on CPU and verify strict=True load + 0.0 alias parity.",
    )
    args = parser.parse_args(argv)

    ckpt_paths_for_verify: Sequence[Union[str, Path]] = (
        discover_ema_soup_candidates(args.from_run_dir, shadow_names=args.shadows)
        if args.from_run_dir
        else list(args.ckpts)
    )

    ref_model: Optional[nn.Module] = None
    if args.verify_model:
        for extra in ("/home/catid/multidim", "/home/catid/multidim/nvSubquadratic"):
            if Path(extra).is_dir() and extra not in sys.path:
                sys.path.insert(0, extra)
        first_ckpt = safe_torch_load(ckpt_paths_for_verify[0], map_location="cpu")
        arch_name = first_ckpt.get("arch") if isinstance(first_ckpt, Mapping) else None
        if arch_name:
            from src.models import build_distill_vos_model

            mkw: Dict[str, Any] = {"drop_path_rate": 0.0}
            raw_rhw = first_ckpt.get("ref_hw") if isinstance(first_ckpt, Mapping) else None
            if isinstance(raw_rhw, (list, tuple)) and len(raw_rhw) == 2:
                mkw["ref_hw"] = (int(raw_rhw[0]), int(raw_rhw[1]))
            raw_wt = first_ckpt.get("window_t") if isinstance(first_ckpt, Mapping) else None
            if raw_wt is not None:
                mkw["window_t"] = int(raw_wt)
            ret_cfg = extract_w28_retention_config(first_ckpt, ckpt_path=ckpt_paths_for_verify[0])
            if is_w28_retention_active(ret_cfg):
                mkw.update(ret_cfg)
            ref_model = build_distill_vos_model(str(arch_name), **mkw)

    if args.from_run_dir:
        soup_ckpt = build_in_run_ema_soup(
            args.from_run_dir,
            weights=args.weights,
            shadow_names=args.shadows,
            model=ref_model,
            non_float_mode=args.non_float_mode,
        )
    else:
        soup_ckpt = build_uniform_soup(
            args.ckpts,
            weights=args.weights,
            source=args.source,
            model=ref_model,
            verify_arch=(not args.no_verify_arch),
            non_float_mode=args.non_float_mode,
        )
    if ref_model is not None:
        ref_model.load_state_dict(soup_ckpt["ema_model"], strict=True)
        diff, n_pairs = verify_alias_parity(soup_ckpt["ema_model"], model=ref_model)
        if diff != 0.0:
            raise RuntimeError(f"Model-verified alias parity failed: max_diff={diff}")

    saved = save_checkpoint_atomic(soup_ckpt, args.out)
    sm = soup_ckpt["soup_metadata"]
    print(
        f"[model_soup] saved={saved} arch={soup_ckpt.get('arch')} method={sm['method']} "
        f"n={len(sm['checkpoints'])} weights={[round(w, 4) for w in sm['normalized_weights']]} "
        f"aliases={sm['num_reconciled_aliases']} max_alias_diff={sm['max_alias_diff']:.1e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
