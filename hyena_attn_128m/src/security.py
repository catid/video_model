"""Supply-chain & deserialization hardening helpers for VOS distillation.

Centralizes:
  1. Safe checkpoint loading (`safe_torch_load`) using PyTorch's `weights_only=True`
     pickle sandbox (preventing arbitrary code execution on untrusted `.ckpt`/`.pt`).
  2. Pinned HuggingFace teacher commit-SHA resolution (`resolve_pinned_hf_revision`)
     backed by `/home/catid/distill_vos_env/supply_chain/hf_models_lock.json` and
     audited built-in commit hashes.
  3. Offline enforcement helper (`is_hf_offline_enforced`) checking both
     `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE`.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Union

DEFAULT_HF_LOCK_PATH = Path("/home/catid/distill_vos_env/supply_chain/hf_models_lock.json")

# Audited 40-character immutable HuggingFace commit SHAs (verified SHA-256 across all 6 hosts).
BUILTIN_PINNED_HF_REVISIONS: Dict[str, str] = {
    "facebook/sam2.1-hiera-large": "665f8e2ad61cf5f53d65644ff27c8ee525124610",
    "facebook/dinov2-with-registers-large": "e4c89a4e05589de9b3e188688a303d0f3c04d0f3",
}

_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def is_hf_offline_enforced() -> bool:
    """Return True when offline mode is requested via HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE."""
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.get(key, "").strip().lower() in _TRUTHY:
            return True
    return False


def load_pinned_hf_revisions(lock_path: Path = DEFAULT_HF_LOCK_PATH) -> Dict[str, str]:
    """Return mapping of HF repo_id -> immutable 40-char commit SHA."""
    revs = dict(BUILTIN_PINNED_HF_REVISIONS)
    if lock_path.is_file():
        try:
            payload = json.loads(lock_path.read_text(encoding="utf-8"))
            for repo_id, info in (payload.get("models") or {}).items():
                pin = str(info.get("pinned_revision") or "").strip().lower()
                if _SHA40_RE.match(pin):
                    revs[str(repo_id)] = pin
        except Exception:
            pass
    return revs


def resolve_pinned_hf_revision(
    model_id: str,
    revision: Optional[str] = None,
    *,
    require_pin_for_remote: bool = True,
    lock_path: Path = DEFAULT_HF_LOCK_PATH,
) -> Optional[str]:
    """Resolve and validate an immutable 40-char commit SHA for a HuggingFace repo ID.

    - Local filesystem directories return `None` (no Hub revision needed).
    - Explicit `revision` values must be a strict 40-char lowercase hex commit SHA
      (mutable branch/tag names like ``main`` are rejected).
    - Known teacher repos auto-resolve to their locked 40-char SHA when `revision` is None.
    """
    model_str = str(model_id).strip()
    if Path(model_str).exists():
        return None

    if revision is not None:
        rev_str = str(revision).strip().lower()
        if not rev_str:
            revision = None
        else:
            if not _SHA40_RE.match(rev_str):
                raise ValueError(
                    f"HuggingFace revision for {model_str!r} must be an immutable 40-char lowercase hex "
                    f"commit SHA, got {revision!r} (mutable refs like 'main' are forbidden)."
                )
            return rev_str

    pinned = load_pinned_hf_revisions(lock_path=lock_path).get(model_str)
    if pinned is not None:
        return pinned
    if require_pin_for_remote:
        raise ValueError(
            f"Unpinned HuggingFace repo_id {model_str!r}: pass an explicit 40-char commit SHA via "
            f"`revision=` or register it in {lock_path}."
        )
    return None


def safe_torch_load(
    path: Union[str, Path],
    *,
    map_location: Any = "cpu",
    mmap: Optional[bool] = None,
) -> Any:
    """Load a PyTorch checkpoint strictly with ``weights_only=True`` (no arbitrary pickle execution)."""
    import torch

    kwargs: Dict[str, Any] = {
        "map_location": map_location,
        "weights_only": True,
    }
    if mmap is not None:
        kwargs["mmap"] = mmap
    try:
        return torch.load(path, **kwargs)
    except OSError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Refused or failed safe weights-only load of {path}: {exc}. "
            "Checkpoints must contain only tensors and standard Python primitives "
            "(arbitrary pickle objects are disallowed by supply-chain policy)."
        ) from exc
