"""Zero-dependency exact COCO compressed run-length encoding (RLE) utilities.

Produces byte-for-byte identical encodings/decodings to ``pycocotools.mask`` and
``autolabel_video.masks.{encode_rle,decode_rle}``, supporting both standard COCO
dicts (``{"size": [H, W], "counts": str|bytes|list[int]}``) and raw compressed
count strings with explicit ``(height, width)`` as stored in ``autolabel_video``
``unified/*.jsonl`` records.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def _counts_from_mask(mask: np.ndarray) -> list[int]:
    """Compute column-major (Fortran-order) run lengths starting with a run of zeros."""
    arr = np.asarray(mask, dtype=np.bool_)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {arr.shape}")
    flat = arr.ravel(order="F")
    if flat.size == 0:
        return [0]
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], changes, [flat.size]))).tolist()
    return counts if not flat[0] else [0, *counts]


def encode_coco_rle(mask: np.ndarray) -> dict[str, Any]:
    """Encode a 2D boolean mask into COCO compressed RLE ``{"size": [H, W], "counts": str}``."""
    arr = np.asarray(mask, dtype=np.bool_)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {arr.shape}")
    counts = _counts_from_mask(arr)
    chars: list[str] = []
    for pos, value in enumerate(counts):
        if pos > 2:
            value -= counts[pos - 2]
        more = True
        while more:
            char = value & 0x1F
            value >>= 5
            more = (value != -1) if (char & 0x10) else (value != 0)
            if more:
                char |= 0x20
            chars.append(chr(char + 48))
    return {"size": [int(arr.shape[0]), int(arr.shape[1])], "counts": "".join(chars)}


def _decode_compressed_counts(text: str) -> list[int]:
    """Decode COCO LEB128-delta ASCII RLE string into uncompressed run lengths."""
    counts: list[int] = []
    pos = 0
    n = len(text)
    while pos < n:
        value = 0
        shift = 0
        more = True
        while more:
            if pos >= n:
                raise ValueError("Truncated COCO RLE string")
            char = ord(text[pos]) - 48
            if char < 0:
                raise ValueError(f"Invalid COCO RLE character code at offset {pos}: {ord(text[pos])}")
            value |= (char & 0x1F) << shift
            more = bool(char & 0x20)
            pos += 1
            shift += 5
            if not more and (char & 0x10):
                value |= -1 << shift
        if len(counts) > 2:
            value += counts[-2]
        if value < 0:
            raise ValueError(f"Negative decoded RLE run length ({value}) at run {len(counts)}")
        counts.append(value)
    return counts


def decode_coco_rle(
    rle: Mapping[str, Any] | str | bytes,
    *,
    height: int | None = None,
    width: int | None = None,
) -> np.ndarray:
    """Decode a COCO RLE dict or compressed counts string into a 2D ``bool`` array ``[H, W]``."""
    counts_raw: Any
    if isinstance(rle, Mapping):
        size = rle.get("size")
        if size is None or len(size) != 2:
            raise ValueError(f"COCO RLE dict missing valid 'size': {rle!r}")
        h, w = int(size[0]), int(size[1])
        counts_raw = rle["counts"]
    else:
        if height is None or width is None:
            raise ValueError("height and width must be provided when decoding raw RLE counts string")
        h, w = int(height), int(width)
        counts_raw = rle

    if h < 0 or w < 0:
        raise ValueError(f"Invalid RLE dimensions: ({h}, {w})")
    total = h * w
    if total == 0:
        return np.zeros((h, w), dtype=np.bool_)

    if isinstance(counts_raw, bytes):
        counts = _decode_compressed_counts(counts_raw.decode("ascii"))
    elif isinstance(counts_raw, str):
        counts = _decode_compressed_counts(counts_raw)
    elif isinstance(counts_raw, Sequence):
        counts = [int(x) for x in counts_raw]
    else:
        raise TypeError(f"Unsupported COCO RLE counts type: {type(counts_raw).__name__}")

    flat = np.zeros(total, dtype=np.bool_)
    start = 0
    for idx, run in enumerate(counts):
        if run < 0:
            raise ValueError(f"Negative run length {run} in RLE")
        end = start + run
        if end > total:
            raise ValueError(f"COCO RLE overflow: run end {end} > total pixels {total} ({h}x{w})")
        if idx & 1:
            flat[start:end] = True
        start = end

    return flat.reshape((h, w), order="F")
