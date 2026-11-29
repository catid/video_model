"""Fast 8-GPU sharded downstream evaluation suite (<10s on 8x B300).

Evaluates a causal LM (LlamaLM or DDP-wrapped LlamaLM) on three compact standard benchmarks
cached under `/home/catid/second/data/evals/` (via `scripts/download_evals.py`):
  1. WikiText-103 Test (`wikitext103_loss`, `wikitext103_ppl`)
  2. LAMBADA-OpenAI    (`lambada_acc`, `lambada_ppl`)
  3. HellaSwag Val     (`hellaswag_acc`, `hellaswag_acc_norm`)

All three shard cleanly across `ctx.world_size` (and work identically on 1 GPU or CPU),
unwrap DDP to avoid deadlocks when ranks finish unequal final batch counts, and restore
the model's original `training` mode cleanly in a `finally:` block.
"""

from __future__ import annotations

import contextlib
import json
import math
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

DEFAULT_EVAL_DIR = Path("/home/catid/second/data/evals")
GPT2_EOT_ID = 50256


def load_gpt2_tokenizer(data_dir: str | Path = DEFAULT_EVAL_DIR) -> Tokenizer:
    d = Path(data_dir)
    local_tok = d / "gpt2_tokenizer.json"
    if local_tok.exists():
        return Tokenizer.from_file(str(local_tok))
    cache_candidates = sorted(
        Path.home().glob(".cache/huggingface/hub/models--gpt2/snapshots/*/tokenizer.json")
    )
    if cache_candidates:
        return Tokenizer.from_file(str(cache_candidates[-1]))
    raise FileNotFoundError(
        f"GPT-2 tokenizer.json not found in {d} or ~/.cache/huggingface. "
        "Run `python scripts/download_evals.py` first."
    )


def _unwrap_eval_model(model: nn.Module) -> nn.Module:
    # Unwrap DDP wrapper (keeping any compiled inner blocks intact) so uneven
    # rank batch counts under `torch.no_grad()` never trigger DDP hook mismatches.
    return model.module if hasattr(model, "module") else model


def _infer_context(model: nn.Module, ctx: Any | None) -> tuple[torch.device, int, int, bool]:
    if ctx is not None:
        return ctx.device, int(ctx.rank), int(ctx.world_size), bool(ctx.is_distributed)
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if is_dist:
        return device, dist.get_rank(), dist.get_world_size(), True
    return device, 0, 1, False


def _infer_max_seq_len(model: nn.Module, requested: int) -> int:
    raw = _unwrap_eval_model(model)
    cfg = getattr(raw, "config", None)
    if cfg is not None and hasattr(cfg, "max_seq_len"):
        return min(int(requested), int(cfg.max_seq_len))
    return int(requested)


def _all_reduce_sum(vec: torch.Tensor, is_distributed: bool) -> torch.Tensor:
    if is_distributed and dist.is_available() and dist.is_initialized():
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    return vec


@torch.no_grad()
def evaluate_wikitext103(
    eval_model: nn.Module,
    tokenizer: Tokenizer,
    parquet_path: Path,
    *,
    device: torch.device,
    rank: int,
    world_size: int,
    is_distributed: bool,
    max_seq_len: int = 1024,
    batch_size: int = 32,
    amp_dtype: torch.dtype | None = None,
    max_chunks: int | None = None,
) -> dict[str, float]:
    """Chunked non-overlapping WikiText-103 Test perplexity."""
    texts = pq.read_table(parquet_path, columns=["text"])["text"].to_pylist()
    # Join non-empty rows cleanly preserving paragraph breaks
    joined = "".join(t if t.endswith("\n") else (t + "\n") for t in texts if t)
    ids = tokenizer.encode(joined).ids
    n_tok = len(ids)
    if n_tok < 2:
        return {"wikitext103_loss": float("nan"), "wikitext103_ppl": float("nan")}

    # Build contiguous (x, y) chunks of up to max_seq_len tokens
    chunks: list[tuple[list[int], list[int]]] = []
    pos = 0
    while pos + 1 < n_tok:
        end = min(pos + max_seq_len, n_tok - 1)
        chunks.append((ids[pos:end], ids[pos + 1 : end + 1]))
        pos = end
        if max_chunks is not None and len(chunks) >= max_chunks:
            break

    my_chunks = chunks[rank::world_size]
    total_nll = 0.0
    total_tokens = 0.0

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=amp_dtype)
        if (amp_dtype is not None and device.type == "cuda")
        else contextlib.nullcontext()
    )

    for start in range(0, len(my_chunks), batch_size):
        batch = my_chunks[start : start + batch_size]
        max_len = max(len(x) for x, _ in batch)
        bsz = len(batch)
        x_t = torch.full((bsz, max_len), GPT2_EOT_ID, dtype=torch.long)
        y_t = torch.full((bsz, max_len), -100, dtype=torch.long)
        for i, (xs, ys) in enumerate(batch):
            L = len(xs)
            x_t[i, :L] = torch.tensor(xs, dtype=torch.long)
            y_t[i, :L] = torch.tensor(ys, dtype=torch.long)
        x_t = x_t.to(device, non_blocking=True)
        y_t = y_t.to(device, non_blocking=True)

        with amp_ctx:
            logits = eval_model(x_t)
        loss_sum = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)),
            y_t.view(-1),
            ignore_index=-100,
            reduction="sum",
        )
        valid = (y_t != -100).sum()
        total_nll += float(loss_sum.item())
        total_tokens += float(valid.item())

    stats = torch.tensor([total_nll, total_tokens], device=device, dtype=torch.float64)
    _all_reduce_sum(stats, is_distributed)
    mean_loss = float(stats[0].item() / max(1.0, stats[1].item()))
    return {
        "wikitext103_loss": mean_loss,
        "wikitext103_ppl": float(math.exp(min(mean_loss, 20.0))),
    }


@torch.no_grad()
def evaluate_lambada(
    eval_model: nn.Module,
    tokenizer: Tokenizer,
    jsonl_path: Path,
    *,
    device: torch.device,
    rank: int,
    world_size: int,
    is_distributed: bool,
    max_seq_len: int = 1024,
    batch_size: int = 32,
    amp_dtype: torch.dtype | None = None,
    max_examples: int | None = None,
) -> dict[str, float]:
    """OpenAI LAMBADA final-word greedy exact-match accuracy and perplexity."""
    raw_lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if max_examples is not None:
        raw_lines = raw_lines[:max_examples]

    # Pre-tokenize examples assigned to this rank
    examples: list[tuple[list[int], int, list[int]]] = []
    for line in raw_lines[rank::world_size]:
        text = json.loads(line)["text"].strip()
        if " " not in text:
            continue
        ctx_str, target_word = text.rsplit(" ", 1)
        ctx_ids = tokenizer.encode(ctx_str).ids
        tgt_ids = tokenizer.encode(" " + target_word).ids
        if not ctx_ids or not tgt_ids:
            continue
        full = ctx_ids + tgt_ids
        if len(full) > max_seq_len:
            full = full[-max_seq_len:]
        tgt_len = len(tgt_ids)
        if len(full) <= tgt_len:
            continue
        tgt_start = len(full) - tgt_len
        examples.append((full, tgt_start, tgt_ids))

    # Sort by length to minimize padding waste
    examples.sort(key=lambda item: len(item[0]))

    correct = 0.0
    total_nll = 0.0
    count = 0.0
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=amp_dtype)
        if (amp_dtype is not None and device.type == "cuda")
        else contextlib.nullcontext()
    )

    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        max_len = max(len(seq) for seq, _, _ in batch)
        bsz = len(batch)
        x_t = torch.full((bsz, max_len), GPT2_EOT_ID, dtype=torch.long)
        for i, (seq, _, _) in enumerate(batch):
            x_t[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        x_t = x_t.to(device, non_blocking=True)

        with amp_ctx:
            logits = eval_model(x_t)

        for i, (_, tgt_start, tgt_ids) in enumerate(batch):
            k = len(tgt_ids)
            # Position `p - 1` predicts token at position `p`
            pred_logits = logits[i, tgt_start - 1 : tgt_start - 1 + k, :].float()
            tgt_tensor = torch.tensor(tgt_ids, device=device, dtype=torch.long)
            log_probs = F.log_softmax(pred_logits, dim=-1)
            nll = -log_probs.gather(-1, tgt_tensor.unsqueeze(-1)).squeeze(-1).sum()
            preds = pred_logits.argmax(dim=-1)
            total_nll += float(nll.item())
            if bool(torch.equal(preds, tgt_tensor)):
                correct += 1.0
            count += 1.0

    stats = torch.tensor([correct, total_nll, count], device=device, dtype=torch.float64)
    _all_reduce_sum(stats, is_distributed)
    n = max(1.0, stats[2].item())
    acc = float(stats[0].item() / n)
    mean_nll = float(stats[1].item() / n)
    return {
        "lambada_acc": acc,
        "lambada_ppl": float(math.exp(min(mean_nll, 20.0))),
    }


@torch.no_grad()
def evaluate_hellaswag(
    eval_model: nn.Module,
    tokenizer: Tokenizer,
    parquet_path: Path,
    *,
    device: torch.device,
    rank: int,
    world_size: int,
    is_distributed: bool,
    max_seq_len: int = 1024,
    batch_size: int = 32,
    amp_dtype: torch.dtype | None = None,
    max_examples: int | None = None,
) -> dict[str, float]:
    """HellaSwag Val zero-shot completion accuracy (`acc` & length-normalized `acc_norm`)."""
    table = pq.read_table(parquet_path, columns=["ctx", "endings", "label"])
    rows = table.to_pylist()
    if max_examples is not None:
        rows = rows[:max_examples]

    my_rows = rows[rank::world_size]
    # Flatten all 4 choices per example into scored items, sorted by length for fast batching
    items: list[tuple[int, int, list[int], int, int]] = []  # (local_ex_idx, choice_idx, seq, end_start, end_len)
    labels: list[int] = []
    for ex_idx, row in enumerate(my_rows):
        labels.append(int(row["label"]))
        ctx_ids = tokenizer.encode(row["ctx"]).ids
        for c_idx, ending in enumerate(row["endings"]):
            end_ids = tokenizer.encode(" " + ending).ids
            if not end_ids:
                end_ids = [GPT2_EOT_ID]
            seq = ctx_ids + end_ids
            if len(seq) > max_seq_len:
                seq = seq[-max_seq_len:]
            end_len = min(len(end_ids), len(seq) - 1)
            end_start = len(seq) - end_len
            items.append((ex_idx, c_idx, seq, end_start, end_len))

    items.sort(key=lambda it: len(it[2]))

    n_local = len(my_rows)
    sum_losses = torch.zeros((n_local, 4), dtype=torch.float64)
    avg_losses = torch.zeros((n_local, 4), dtype=torch.float64)

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=amp_dtype)
        if (amp_dtype is not None and device.type == "cuda")
        else contextlib.nullcontext()
    )

    # Batch up to `batch_size * 2` short sequences (HellaSwag avg len ~85 tokens!)
    eff_bs = max(4, batch_size * 2)
    for start in range(0, len(items), eff_bs):
        batch = items[start : start + eff_bs]
        max_len = max(len(it[2]) for it in batch)
        bsz = len(batch)
        x_t = torch.full((bsz, max_len), GPT2_EOT_ID, dtype=torch.long)
        y_t = torch.full((bsz, max_len), -100, dtype=torch.long)
        for i, (_, _, seq, end_start, end_len) in enumerate(batch):
            L = len(seq)
            x_t[i, :L] = torch.tensor(seq, dtype=torch.long)
            # Token at index `p` is predicted from logits at index `p - 1`
            y_t[i, end_start - 1 : end_start - 1 + end_len] = torch.tensor(
                seq[end_start : end_start + end_len], dtype=torch.long
            )

        x_t = x_t.to(device, non_blocking=True)
        y_t = y_t.to(device, non_blocking=True)

        with amp_ctx:
            logits = eval_model(x_t)

        # Per-token cross entropy masked strictly to completion positions
        per_tok = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)),
            y_t.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(bsz, max_len)
        seq_sums = per_tok.sum(dim=1).cpu()

        for i, (ex_idx, c_idx, _, _, end_len) in enumerate(batch):
            s_loss = float(seq_sums[i].item())
            sum_losses[ex_idx, c_idx] = s_loss
            avg_losses[ex_idx, c_idx] = s_loss / max(1, end_len)

    correct = 0.0
    correct_norm = 0.0
    for ex_idx, lbl in enumerate(labels):
        if int(sum_losses[ex_idx].argmin().item()) == lbl:
            correct += 1.0
        if int(avg_losses[ex_idx].argmin().item()) == lbl:
            correct_norm += 1.0

    stats = torch.tensor([correct, correct_norm, float(n_local)], device=device, dtype=torch.float64)
    _all_reduce_sum(stats, is_distributed)
    n_tot = max(1.0, stats[2].item())
    return {
        "hellaswag_acc": float(stats[0].item() / n_tot),
        "hellaswag_acc_norm": float(stats[1].item() / n_tot),
    }


def run_downstream_evals(
    model: nn.Module,
    ctx: Any | None = None,
    data_dir: str | Path = DEFAULT_EVAL_DIR,
    max_seq_len: int = 1024,
    batch_size: int = 32,
    amp_dtype: torch.dtype | None = None,
    max_examples: int | None = None,
) -> dict[str, float]:
    """Run WikiText-103 Test, LAMBADA-OpenAI, and HellaSwag Val cleanly across `ctx` ranks."""
    t0 = time.perf_counter()
    d = Path(data_dir)
    device, rank, world_size, is_distributed = _infer_context(model, ctx)
    eff_seq_len = _infer_max_seq_len(model, max_seq_len)
    if amp_dtype is None and device.type == "cuda":
        amp_dtype = torch.bfloat16

    tokenizer = load_gpt2_tokenizer(d)
    eval_model = _unwrap_eval_model(model)

    was_training = model.training
    model.eval()
    eval_model.eval()
    try:
        results: dict[str, float] = {}

        wt_path = d / "wikitext103_test.parquet"
        if wt_path.exists():
            results.update(
                evaluate_wikitext103(
                    eval_model,
                    tokenizer,
                    wt_path,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    is_distributed=is_distributed,
                    max_seq_len=eff_seq_len,
                    batch_size=batch_size,
                    amp_dtype=amp_dtype,
                    max_chunks=max_examples,
                )
            )

        lam_path = d / "lambada_test_en.jsonl"
        if lam_path.exists():
            results.update(
                evaluate_lambada(
                    eval_model,
                    tokenizer,
                    lam_path,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    is_distributed=is_distributed,
                    max_seq_len=eff_seq_len,
                    batch_size=batch_size,
                    amp_dtype=amp_dtype,
                    max_examples=max_examples,
                )
            )

        hs_path = d / "hellaswag_val.parquet"
        if hs_path.exists():
            results.update(
                evaluate_hellaswag(
                    eval_model,
                    tokenizer,
                    hs_path,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    is_distributed=is_distributed,
                    max_seq_len=eff_seq_len,
                    batch_size=batch_size,
                    amp_dtype=amp_dtype,
                    max_examples=max_examples,
                )
            )

        results["eval_downstream_s"] = round(time.perf_counter() - t0, 3)
        return results
    finally:
        model.train(was_training)
        eval_model.train(was_training)
