#!/usr/bin/env python3
"""Download and verify lightweight downstream evaluation datasets (~10 MB total).

Datasets cached under `/home/catid/second/data/evals/`:
  1. WikiText-103 Test: `Salesforce/wikitext` (`wikitext-103-raw-v1/test-00000-of-00001.parquet`)
  2. LAMBADA-OpenAI:    `EleutherAI/lambada_openai` (`data/lambada_test_en.jsonl`)
  3. HellaSwag Val:     `Rowan/hellaswag` (`data/validation-00000-of-00001.parquet`)
  4. GPT-2 Tokenizer:   `gpt2` (`tokenizer.json`, copied from local HF cache when present)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

DEFAULT_EVAL_DIR = Path("/home/catid/second/data/evals")

GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
GPT2_TOKENIZER_SHA256 = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"

WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
LAMBADA_REVISION = "900124bf3b8235c6daf21033af9948b3f07346c4"
HELLASWAG_REVISION = "218ec52e09a7e7462a5400043bb9a69a41d06b76"

EVAL_ASSETS = [
    {
        "name": "wikitext103_test",
        "repo_id": "Salesforce/wikitext",
        "revision": WIKITEXT_REVISION,
        "repo_type": "dataset",
        "filename": "wikitext-103-raw-v1/test-00000-of-00001.parquet",
        "dest_name": "wikitext103_test.parquet",
        "sha256": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    },
    {
        "name": "lambada_openai",
        "repo_id": "EleutherAI/lambada_openai",
        "revision": LAMBADA_REVISION,
        "repo_type": "dataset",
        "filename": "data/lambada_test_en.jsonl",
        "dest_name": "lambada_test_en.jsonl",
        "sha256": "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226",
    },
    {
        "name": "hellaswag_val",
        "repo_id": "Rowan/hellaswag",
        "revision": HELLASWAG_REVISION,
        "repo_type": "dataset",
        "filename": "data/validation-00000-of-00001.parquet",
        "dest_name": "hellaswag_val.parquet",
        "sha256": "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
    },
]

_ASSET_SHA256 = {a["name"]: a["sha256"] for a in EVAL_ASSETS}


def _verify_sha256(path: Path, expected_sha256: str) -> str:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"SHA256 mismatch for {path.name}: got {actual}, expected {expected_sha256}")
    return actual


def _download_pinned_eval_asset(asset: dict[str, str], force_dl: bool) -> str:
    name = asset["name"]
    if name == "wikitext103_test":
        return hf_hub_download(
            repo_id=asset["repo_id"],
            filename=asset["filename"],
            repo_type=asset["repo_type"],
            revision=WIKITEXT_REVISION,
            force_download=force_dl,
        )
    if name == "lambada_openai":
        return hf_hub_download(
            repo_id=asset["repo_id"],
            filename=asset["filename"],
            repo_type=asset["repo_type"],
            revision=LAMBADA_REVISION,
            force_download=force_dl,
        )
    if name == "hellaswag_val":
        return hf_hub_download(
            repo_id=asset["repo_id"],
            filename=asset["filename"],
            repo_type=asset["repo_type"],
            revision=HELLASWAG_REVISION,
            force_download=force_dl,
        )
    raise ValueError(f"Unknown eval asset {name!r}")


def _verify_asset(name: str, path: Path) -> dict:
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty eval asset: {path}")
    expected_sha = _ASSET_SHA256.get(name)
    if expected_sha is None:
        raise ValueError(f"Unknown eval asset {name!r}")
    actual_sha = _verify_sha256(path, expected_sha)
    if name == "wikitext103_test":
        tbl = pq.read_table(path)
        if "text" not in tbl.column_names or tbl.num_rows <= 1000:
            raise ValueError(f"Invalid WikiText-103 parquet: {path}")
        return {
            "file": path.name,
            "rows": tbl.num_rows,
            "columns": tbl.column_names,
            "size_bytes": path.stat().st_size,
            "sha256": actual_sha,
        }
    if name == "lambada_openai":
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) < 5000:
            raise ValueError(f"Truncated LAMBADA jsonl ({len(lines)} lines): {path}")
        first = json.loads(lines[0])
        if "text" not in first:
            raise ValueError(f"Invalid LAMBADA schema in {path}")
        return {
            "file": path.name,
            "rows": len(lines),
            "keys": sorted(first.keys()),
            "size_bytes": path.stat().st_size,
            "sha256": actual_sha,
        }
    if name == "hellaswag_val":
        tbl = pq.read_table(path)
        for col in ("ctx", "endings", "label"):
            if col not in tbl.column_names:
                raise ValueError(f"Missing column {col} in {path}")
        if tbl.num_rows < 10000:
            raise ValueError(f"Truncated HellaSwag parquet ({tbl.num_rows} rows): {path}")
        return {
            "file": path.name,
            "rows": tbl.num_rows,
            "columns": tbl.column_names,
            "size_bytes": path.stat().st_size,
            "sha256": actual_sha,
        }
    raise ValueError(f"Unknown eval asset {name!r}")


def _ensure_gpt2_tokenizer(output_dir: Path, force: bool = False) -> Path:
    dest = output_dir / "gpt2_tokenizer.json"
    force_dl = bool(force)
    if dest.exists() and not force:
        try:
            _verify_sha256(dest, GPT2_TOKENIZER_SHA256)
            Tokenizer.from_file(str(dest))
            return dest
        except Exception:
            dest.unlink(missing_ok=True)
            force_dl = True

    if not force_dl:
        cache_candidates = sorted(
            Path.home().glob(f".cache/huggingface/hub/models--gpt2/snapshots/{GPT2_REVISION}/tokenizer.json")
        )
        for cand in reversed(cache_candidates):
            try:
                _verify_sha256(cand, GPT2_TOKENIZER_SHA256)
                Tokenizer.from_file(str(cand))
                shutil.copyfile(cand, dest)
                return dest
            except Exception:
                continue

    src = hf_hub_download(
        repo_id="gpt2",
        filename="tokenizer.json",
        repo_type="model",
        revision=GPT2_REVISION,
        force_download=force_dl,
    )
    shutil.copyfile(src, dest)
    _verify_sha256(dest, GPT2_TOKENIZER_SHA256)
    Tokenizer.from_file(str(dest))
    return dest


def verify_eval_dir(eval_dir: Path) -> dict[str, dict]:
    summary: dict[str, dict] = {}
    tok_path = eval_dir / "gpt2_tokenizer.json"
    tok_sha = _verify_sha256(tok_path, GPT2_TOKENIZER_SHA256)
    tok = Tokenizer.from_file(str(tok_path))
    summary["gpt2_tokenizer"] = {
        "file": tok_path.name,
        "vocab_size": tok.get_vocab_size(),
        "size_bytes": tok_path.stat().st_size,
        "sha256": tok_sha,
    }
    for asset in EVAL_ASSETS:
        summary[asset["name"]] = _verify_asset(asset["name"], eval_dir / asset["dest_name"])
    return summary


def download_evals(output_dir: Path, force: bool = False) -> dict[str, dict]:
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    _ensure_gpt2_tokenizer(output_dir, force=force)

    for asset in EVAL_ASSETS:
        dest = output_dir / asset["dest_name"]
        force_dl = bool(force)
        if dest.exists() and not force:
            try:
                _verify_asset(asset["name"], dest)
                continue
            except Exception:
                dest.unlink(missing_ok=True)
                force_dl = True
        cached = _download_pinned_eval_asset(asset, force_dl=force_dl)
        shutil.copyfile(cached, dest)
        _verify_asset(asset["name"], dest)

    summary = verify_eval_dir(output_dir)
    elapsed = time.perf_counter() - t0
    total_mb = sum(v["size_bytes"] for v in summary.values()) / 1e6
    for name, info in summary.items():
        print(f"OK  {name:18s} {info}", flush=True)
    print(f"\nVerified {len(summary)} eval assets ({total_mb:.2f} MB) in {elapsed:.1f}s.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Download downstream evaluation datasets")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if args.verify_only:
        summary = verify_eval_dir(args.output_dir)
        for name, info in summary.items():
            print(f"OK  {name:18s} {info}")
    else:
        download_evals(args.output_dir, force=args.force)


if __name__ == "__main__":
    main()
