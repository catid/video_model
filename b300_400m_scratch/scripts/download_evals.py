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
import json
import os
import shutil
import time
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

DEFAULT_EVAL_DIR = Path("/home/catid/second/data/evals")

EVAL_ASSETS = [
    {
        "name": "wikitext103_test",
        "repo_id": "Salesforce/wikitext",
        "repo_type": "dataset",
        "filename": "wikitext-103-raw-v1/test-00000-of-00001.parquet",
        "dest_name": "wikitext103_test.parquet",
    },
    {
        "name": "lambada_openai",
        "repo_id": "EleutherAI/lambada_openai",
        "repo_type": "dataset",
        "filename": "data/lambada_test_en.jsonl",
        "dest_name": "lambada_test_en.jsonl",
    },
    {
        "name": "hellaswag_val",
        "repo_id": "Rowan/hellaswag",
        "repo_type": "dataset",
        "filename": "data/validation-00000-of-00001.parquet",
        "dest_name": "hellaswag_val.parquet",
    },
]


def _verify_asset(name: str, path: Path) -> dict:
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty eval asset: {path}")
    if name == "wikitext103_test":
        tbl = pq.read_table(path)
        if "text" not in tbl.column_names or tbl.num_rows <= 1000:
            raise ValueError(f"Invalid WikiText-103 parquet: {path}")
        return {
            "file": path.name,
            "rows": tbl.num_rows,
            "columns": tbl.column_names,
            "size_bytes": path.stat().st_size,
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
        }
    raise ValueError(f"Unknown eval asset {name!r}")


def _ensure_gpt2_tokenizer(output_dir: Path, force: bool = False) -> Path:
    dest = output_dir / "gpt2_tokenizer.json"
    force_dl = bool(force)
    if dest.exists() and not force:
        try:
            Tokenizer.from_file(str(dest))
            return dest
        except Exception:
            dest.unlink(missing_ok=True)
            force_dl = True

    if not force_dl:
        cache_candidates = sorted(
            Path.home().glob(".cache/huggingface/hub/models--gpt2/snapshots/*/tokenizer.json")
        )
        for cand in reversed(cache_candidates):
            try:
                Tokenizer.from_file(str(cand))
                shutil.copyfile(cand, dest)
                return dest
            except Exception:
                continue

    src = hf_hub_download(
        repo_id="gpt2",
        filename="tokenizer.json",
        repo_type="model",
        force_download=force_dl,
    )
    shutil.copyfile(src, dest)
    Tokenizer.from_file(str(dest))
    return dest


def verify_eval_dir(eval_dir: Path) -> dict[str, dict]:
    summary: dict[str, dict] = {}
    tok_path = eval_dir / "gpt2_tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))
    summary["gpt2_tokenizer"] = {
        "file": tok_path.name,
        "vocab_size": tok.get_vocab_size(),
        "size_bytes": tok_path.stat().st_size,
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
        cached = hf_hub_download(
            repo_id=asset["repo_id"],
            filename=asset["filename"],
            repo_type=asset["repo_type"],
            force_download=force_dl,
        )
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
