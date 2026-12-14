"""FP64 weighted model soup utilities.

``weighted_soup`` averages N state dicts with arbitrary non-negative weights. Floating tensors are
accumulated in float64 and rounded once to their original dtype; non-floating tensors (counters,
integer buffers) are copied from the first state dict. A single state dict with weight 1 round-trips
bit-exactly.

``load_checkpoint_state_dict`` reads ``ema_state_dict`` or ``model_state_dict`` and raises if the
requested key is missing. It never falls back to the other key.

CLI::

    .venv/bin/python -m second_opt.vos.model_soup \
        --ckpt results_vos/gen9b_full/g9b_3_fast2tap_ic2_flagship/checkpoint.pt --weight 0.5 \
        --ckpt results_vos/gen9b_full/g9b_7_ic2_s8win2_v9_chimera/checkpoint.pt --weight 0.5 \
        --which ema --out /tmp/soup.pt
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

STATE_DICT_KEYS: dict[str, str] = {"ema": "ema_state_dict", "raw": "model_state_dict"}

SOUP_COMPAT_CONFIG_KEYS: tuple[str, ...] = (
    "img_size",
    "t_len",
    "fov_norm_rope",
    "mfbank_causal_best",
    "scale_norm_dustbin",
    "s4_occ_scale_norm",
    "use_v_rmsnorm",
    "gmoe_stabilize_v2",
    "gmoe_yg_softcap_c",
    "gmoe_routed_scale",
    "gmoe_router_logit_softcap",
    "mfbank_inward_logit_scale",
)
_SOUP_BOOL_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "fov_norm_rope",
        "mfbank_causal_best",
        "scale_norm_dustbin",
        "s4_occ_scale_norm",
        "use_v_rmsnorm",
        "gmoe_stabilize_v2",
        "mfbank_inward_logit_scale",
    }
)
_SOUP_FLOAT_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "gmoe_yg_softcap_c",
        "gmoe_routed_scale",
        "gmoe_router_logit_softcap",
    }
)
# Outer checkpoint metadata keys that alter inference/training numerics and must match across donors.
SOUP_STRICT_OUTER_META_KEYS: tuple[str, ...] = (
    "rgb_norm",
    "router_rev",
    "tf32_mode",
    "g3_qm_cfg",
    "g5_alf_slim_cfg",
)


def validate_soup_donor_configs(
    ref_cfg: Mapping[str, Any] | None,
    donor_cfg: Mapping[str, Any] | None,
    *,
    donor_label: str = "",
) -> None:
    """Enforce compatible positional-gauge and architecture config across soup donors.

    Prevents silent cross-gauge weight-averaging corruption (e.g. souping a 512^2-ref
    `img_size=512` checkpoint with a 1024^2-ref `img_size=1024` checkpoint whose
    non-persistent RoPE/Hyena buffers live in incompatible coordinate frames).
    """
    ref_is_map = isinstance(ref_cfg, Mapping)
    don_is_map = isinstance(donor_cfg, Mapping)
    if (not ref_is_map) and (not don_is_map):
        return
    ctx = f" ({donor_label})" if donor_label else ""
    if ref_is_map != don_is_map:
        raise ValueError(
            f"model_config presence mismatch across soup donors{ctx}: "
            f"ref_has_config={ref_is_map} vs donor_has_config={don_is_map}"
        )
    assert isinstance(ref_cfg, Mapping) and isinstance(donor_cfg, Mapping)
    mismatches: list[str] = []
    for k in SOUP_COMPAT_CONFIG_KEYS:
        if k in _SOUP_BOOL_CONFIG_KEYS:
            v0 = bool(ref_cfg.get(k, False))
            vi = bool(donor_cfg.get(k, False))
            if v0 != vi:
                mismatches.append(f"{k}: {v0!r} vs {vi!r}")
        elif k in _SOUP_FLOAT_CONFIG_KEYS:
            raw0 = ref_cfg.get(k)
            rawi = donor_cfg.get(k)
            if raw0 is None and rawi is None:
                continue
            if (raw0 is None) != (rawi is None):
                mismatches.append(f"{k}: {raw0!r} vs {rawi!r}")
            else:
                f0, fi = float(raw0), float(rawi)
                if not math.isclose(f0, fi, rel_tol=1e-6, abs_tol=1e-9):
                    mismatches.append(f"{k}: {f0!r} vs {fi!r}")
        else:
            raw0 = ref_cfg.get(k)
            rawi = donor_cfg.get(k)
            if raw0 is None and rawi is None:
                continue
            if (raw0 is None) != (rawi is None):
                mismatches.append(f"{k}: {raw0!r} vs {rawi!r}")
            elif int(raw0) != int(rawi):
                mismatches.append(f"{k}: {int(raw0)} vs {int(rawi)}")
    if mismatches:
        raise ValueError(
            f"Incompatible soup donor model_config{ctx}: {', '.join(mismatches)}. "
            "Refusing to average weights trained under mismatched positional gauges or model configs."
        )


def _outer_meta_equal(a: Any, b: Any) -> bool:
    if a == b:
        return True
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)
    return False


def validate_soup_outer_metadata(
    ref_ckpt: Mapping[str, Any],
    donor_ckpt: Mapping[str, Any],
    *,
    donor_label: str = "",
) -> None:
    """Validate outer checkpoint metadata (`rgb_norm`, `router_rev`, `tf32_mode`, etc.) across soup donors."""
    ctx = f" ({donor_label})" if donor_label else ""
    mismatches: list[str] = []
    for k in SOUP_STRICT_OUTER_META_KEYS:
        v0 = ref_ckpt.get(k)
        vi = donor_ckpt.get(k)
        if v0 is None and vi is None:
            continue
        if (v0 is None) != (vi is None) or (not _outer_meta_equal(v0, vi)):
            mismatches.append(f"{k}: {v0!r} vs {vi!r}")
    if mismatches:
        raise ValueError(
            f"Incompatible soup donor outer metadata{ctx}: {', '.join(mismatches)}. "
            "Refusing to average checkpoints trained under mismatched normalization or runtime metadata."
        )


def load_checkpoint_state_dict(ckpt: str | Path | Mapping[str, Any], which: str = "ema") -> dict[str, torch.Tensor]:
    """Return the ``which`` (``"ema"`` or ``"raw"``) state dict from a checkpoint path or loaded dict."""
    if which not in STATE_DICT_KEYS:
        raise ValueError(f"which must be one of {sorted(STATE_DICT_KEYS)}, got {which!r}")
    if not isinstance(ckpt, Mapping):
        ckpt = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
    key = STATE_DICT_KEYS[which]
    if key not in ckpt:
        avail = sorted(k for k, v in ckpt.items() if isinstance(v, Mapping))
        raise KeyError(f"checkpoint has no {key!r} (dict entries: {avail}); refusing to fall back")
    return dict(ckpt[key])


def normalize_weights(weights: Sequence[float] | None, n: int) -> list[float]:
    """Validate and normalize weights to sum to 1 (overflow/underflow-safe via max scaling). ``None`` means uniform."""
    if n <= 0:
        raise ValueError("need at least one state dict")
    if weights is None:
        return [1.0 / n] * n
    w = [float(x) for x in weights]
    if len(w) != n:
        raise ValueError(f"got {len(w)} weights for {n} state dicts")
    if any((not math.isfinite(x)) or x < 0.0 for x in w):
        raise ValueError(f"weights must be finite and non-negative, got {w}")
    max_w = max(w)
    if max_w <= 0.0:
        raise ValueError("weights must not all be zero")
    scaled = [x / max_w for x in w]
    total = sum(scaled)
    return [x / total for x in scaled]


@torch.no_grad()
def weighted_soup(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float] | None = None,
    *,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """FP64 weighted average of ``state_dicts``. All dicts must have identical keys and shapes."""
    n = len(state_dicts)
    ws = normalize_weights(weights, n)
    keys0 = list(state_dicts[0].keys())
    ks0 = set(keys0)
    for i, sd in enumerate(state_dicts[1:], start=1):
        ks = set(sd.keys())
        if ks != ks0:
            raise KeyError(
                f"state dict {i} keys differ from state dict 0: missing={sorted(ks0 - ks)[:5]} extra={sorted(ks - ks0)[:5]}"
            )
    out: dict[str, torch.Tensor] = {}
    for k in keys0:
        ts = [sd[k] for sd in state_dicts]
        t0 = ts[0]
        for i, t in enumerate(ts[1:], start=1):
            if t.shape != t0.shape:
                raise ValueError(f"shape mismatch for {k!r}: {tuple(t0.shape)} vs {tuple(t.shape)} (state dict {i})")
            if t.is_floating_point() != t0.is_floating_point():
                raise TypeError(f"dtype kind mismatch for {k!r}: {t0.dtype} vs {t.dtype} (state dict {i})")
        if not t0.is_floating_point():
            out[k] = t0.detach().clone()
            continue
        dev = torch.device(device) if device is not None else t0.device
        acc = torch.zeros(t0.shape, dtype=torch.float64, device=dev)
        for t, w in zip(ts, ws):
            if w != 0.0:
                acc.add_(t.detach().to(device=dev, dtype=torch.float64), alpha=w)
        out[k] = acc.to(device=t0.device, dtype=t0.dtype)
    return out


def soup_checkpoints(
    paths: Sequence[str | Path],
    weights: Sequence[float] | None = None,
    *,
    which: str = "ema",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Soup checkpoints on disk. Returns ``(state_dict, meta)`` with validated preset, config, and outer metadata."""
    if not paths:
        raise ValueError("need at least one checkpoint")
    sds: list[dict[str, torch.Tensor]] = []
    meta: dict[str, Any] = {}
    ref_ck: Mapping[str, Any] | None = None
    donor_steps: list[int | None] = []
    from second_opt.vos.self_kd import validate_cleanroom_source

    for i, p in enumerate(paths):
        validate_cleanroom_source(p, None, context="soup_donor")
        ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
        validate_cleanroom_source(p, ck, context="soup_donor")
        step_val = ck.get("step")
        donor_steps.append(int(step_val) if isinstance(step_val, (int, float)) and not isinstance(step_val, bool) else None)
        if i == 0:
            ref_ck = ck
            meta = {
                k: ck[k]
                for k in ("model_preset", "model_config", *SOUP_STRICT_OUTER_META_KEYS)
                if k in ck and ck[k] is not None
            }
        else:
            assert ref_ck is not None
            if "model_preset" in meta and ck.get("model_preset") != meta["model_preset"]:
                raise ValueError(f"preset mismatch: {meta['model_preset']!r} vs {ck.get('model_preset')!r} ({p})")
            validate_soup_donor_configs(
                meta.get("model_config") if isinstance(meta.get("model_config"), Mapping) else None,
                ck.get("model_config") if isinstance(ck.get("model_config"), Mapping) else None,
                donor_label=str(p),
            )
            validate_soup_outer_metadata(ref_ck, ck, donor_label=str(p))
        sds.append(load_checkpoint_state_dict(ck, which))
    valid_steps = [s for s in donor_steps if s is not None]
    if valid_steps:
        meta["step"] = max(valid_steps)
    meta["soup_donor_steps"] = donor_steps
    return weighted_soup(sds, weights), meta


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="FP64 weighted model soup")
    ap.add_argument("--ckpt", action="append", required=True, help="checkpoint path (repeatable)")
    ap.add_argument("--weight", action="append", type=float, default=None, help="weight per --ckpt (default uniform)")
    ap.add_argument("--which", choices=sorted(STATE_DICT_KEYS), default="ema")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    sd, meta = soup_checkpoints(args.ckpt, args.weight, which=args.which)
    ws = normalize_weights(args.weight, len(args.ckpt))
    donor_steps = meta.pop("soup_donor_steps", None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        **meta,
        "model_state_dict": sd,
        "soup_meta": {
            "sources": [str(p) for p in args.ckpt],
            "weights": ws,
            "which": args.which,
            "donor_steps": donor_steps,
            "model_is_ema_alias": bool(args.which == "ema"),
        },
    }
    # [CF-9b] Honest EMA/raw provenance: only emit `ema_state_dict` when actually souping EMA weights!
    if args.which == "ema":
        payload["ema_state_dict"] = sd
    torch.save(payload, args.out)
    print(f"wrote {args.out} ({len(sd)} tensors, which={args.which}, weights={ws})")


if __name__ == "__main__":
    main()
