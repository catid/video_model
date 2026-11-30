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
    """Validate and normalize weights to sum to 1. ``None`` means uniform."""
    if n <= 0:
        raise ValueError("need at least one state dict")
    if weights is None:
        return [1.0 / n] * n
    w = [float(x) for x in weights]
    if len(w) != n:
        raise ValueError(f"got {len(w)} weights for {n} state dicts")
    if any((not math.isfinite(x)) or x < 0.0 for x in w):
        raise ValueError(f"weights must be finite and non-negative, got {w}")
    total = sum(w)
    if total <= 0.0:
        raise ValueError("weights must not all be zero")
    return [x / total for x in w]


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
    """Soup checkpoints on disk. Returns ``(state_dict, meta)``; ``meta`` holds the first checkpoint's preset/config."""
    if not paths:
        raise ValueError("need at least one checkpoint")
    sds: list[dict[str, torch.Tensor]] = []
    meta: dict[str, Any] = {}
    for i, p in enumerate(paths):
        ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
        if i == 0:
            meta = {k: ck[k] for k in ("model_preset", "model_config") if k in ck}
        elif "model_preset" in meta and ck.get("model_preset") != meta["model_preset"]:
            raise ValueError(f"preset mismatch: {meta['model_preset']!r} vs {ck.get('model_preset')!r} ({p})")
        sds.append(load_checkpoint_state_dict(ck, which))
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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            **meta,
            "model_state_dict": sd,
            "ema_state_dict": sd,
            "soup_meta": {"sources": [str(p) for p in args.ckpt], "weights": ws, "which": args.which},
        },
        args.out,
    )
    print(f"wrote {args.out} ({len(sd)} tensors, weights={ws})")


if __name__ == "__main__":
    main()
