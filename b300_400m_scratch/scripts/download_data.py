#!/usr/bin/env python3
"""Download and verify pre-tokenized FineWeb-Edu GPT-2 binary shards.

Source: https://huggingface.co/datasets/kjj0/finewebedu10B-gpt2
Binary format (modded-nanogpt / llm.c):
  - 1024-byte header: 256 little-endian int32 values
      header[0] = 20240520 (magic)
      header[1] = 1        (version)
      header[2] = ntok     (100,000,000 tokens per shard)
  - Payload: ntok little-endian uint16 GPT-2 BPE token IDs (vocab 0..50256)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import struct
import time
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

REPO_ID = "kjj0/finewebedu10B-gpt2"
REPO_REVISION = "440d9d739f970c5d80492e12e81d63d60622ca30"
HEADER_BYTES = 1024
EXPECTED_MAGIC = 20240520
EXPECTED_VERSION = 1
EXPECTED_NTOK = 100_000_000
GPT2_VOCAB_SIZE = 50257


def verify_shard(path: Path, expected_ntok: int | None = EXPECTED_NTOK) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing shard: {path}")
    size_bytes = path.stat().st_size
    if size_bytes < HEADER_BYTES:
        raise ValueError(f"{path.name}: file too small ({size_bytes} bytes)")

    with path.open("rb") as f:
        header = struct.unpack("<256i", f.read(HEADER_BYTES))

    magic, version, ntok = header[0], header[1], header[2]
    if magic != EXPECTED_MAGIC:
        raise ValueError(f"{path.name}: bad magic {magic} (expected {EXPECTED_MAGIC})")
    if version != EXPECTED_VERSION:
        raise ValueError(f"{path.name}: bad version {version} (expected {EXPECTED_VERSION})")
    if ntok <= 0:
        raise ValueError(f"{path.name}: invalid non-positive ntok={ntok}")
    if expected_ntok is not None and ntok != expected_ntok:
        raise ValueError(f"{path.name}: unexpected ntok={ntok} (expected {expected_ntok})")

    expected_bytes = HEADER_BYTES + ntok * 2
    if size_bytes != expected_bytes:
        raise ValueError(
            f"{path.name}: byte size mismatch {size_bytes} != expected {expected_bytes}"
        )

    # Quick token range check on head, middle, and tail slices via memmap
    mm = np.memmap(path, dtype=np.uint16, mode="r", offset=HEADER_BYTES, shape=(ntok,))
    try:
        for sl in (
            slice(0, min(4096, ntok)),
            slice(ntok // 2, min(ntok // 2 + 4096, ntok)),
            slice(max(0, ntok - 4096), ntok),
        ):
            mx = int(mm[sl].max())
            if mx >= GPT2_VOCAB_SIZE:
                raise ValueError(f"{path.name}: token id {mx} >= {GPT2_VOCAB_SIZE}")
    finally:
        if getattr(mm, "_mmap", None) is not None:
            mm._mmap.close()
        del mm

    return {
        "file": path.name,
        "magic": magic,
        "version": version,
        "ntok": ntok,
        "size_bytes": size_bytes,
    }


def download_one(
    filename: str,
    output_dir: Path,
    repo_id: str,
    force: bool,
) -> dict:
    dest = output_dir / filename
    force_download = bool(force)
    if dest.exists() and not force:
        try:
            info = verify_shard(dest)
            info["status"] = "cached_ok"
            return info
        except Exception:
            dest.unlink(missing_ok=True)
            force_download = True

    t0 = time.perf_counter()
    if repo_id != REPO_ID:
        raise ValueError(
            f"Refusing unpinned download from non-default repo_id={repo_id!r} "
            f"(only {REPO_ID!r} @ {REPO_REVISION} is pinned)"
        )
    hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        revision=REPO_REVISION,
        local_dir=str(output_dir),
        force_download=force_download,
    )
    elapsed = time.perf_counter() - t0
    info = verify_shard(dest)
    # Verify against HF Hub LFS SHA256 metadata if present in local_dir cache
    meta_p = output_dir / ".cache" / "huggingface" / "download" / f"{filename}.metadata"
    if meta_p.is_file():
        meta_lines = [ln.strip() for ln in meta_p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        if len(meta_lines) >= 2 and len(meta_lines[1]) == 64:
            expected_sha = meta_lines[1].lower()
            h = hashlib.sha256()
            with dest.open("rb") as fh:
                while chunk := fh.read(4 * 1024 * 1024):
                    h.update(chunk)
            actual_sha = h.hexdigest()
            if actual_sha != expected_sha:
                dest.unlink(missing_ok=True)
                raise ValueError(f"{filename}: SHA256 mismatch {actual_sha} != {expected_sha}")
            info["sha256"] = actual_sha
    info["status"] = f"downloaded ({elapsed:.1f}s, {info['size_bytes'] / elapsed / 1e6:.1f} MB/s)"
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Download FineWeb-Edu GPT-2 binary shards")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/catid/second/data/finewebedu10B"),
        help="Destination directory for .bin shards",
    )
    parser.add_argument("--repo-id", type=str, default=REPO_ID)
    parser.add_argument("--num-train-shards", type=int, default=14)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    filenames = ["finewebedu_val_000000.bin"] + [
        f"finewebedu_train_{i:06d}.bin" for i in range(1, args.num_train_shards + 1)
    ]

    t_start = time.perf_counter()
    if args.verify_only:
        results = [verify_shard(args.output_dir / fn) for fn in filenames]
        for r in results:
            print(
                f"OK  {r['file']:30s} magic={r['magic']} ver={r['version']} "
                f"ntok={r['ntok']:,} bytes={r['size_bytes']:,}"
            )
        return

    # Disable hf_transfer surprises if unset, keep standard fast HTTP
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(download_one, fn, args.output_dir, args.repo_id, args.force): fn
            for fn in filenames
        }
        for fut in concurrent.futures.as_completed(futs):
            info = fut.result()
            results.append(info)
            print(
                f"OK  {info['file']:30s} magic={info['magic']} ver={info['version']} "
                f"ntok={info['ntok']:,} bytes={info['size_bytes']:,} [{info['status']}]",
                flush=True,
            )

    results.sort(key=lambda x: x["file"])
    total_bytes = sum(r["size_bytes"] for r in results)
    total_toks = sum(r["ntok"] for r in results)
    print(
        f"\nVerified {len(results)} shards ({total_toks:,} tokens, "
        f"{total_bytes / 1e9:.3f} GB) in {time.perf_counter() - t_start:.1f}s."
    )


if __name__ == "__main__":
    main()
