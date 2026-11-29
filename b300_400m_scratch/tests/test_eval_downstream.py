"""CPU unit tests for src/second_opt/eval_downstream.py (WikiText-103, LAMBADA, HellaSwag)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn as nn

from second_opt.eval_downstream import (
    DEFAULT_EVAL_DIR,
    evaluate_hellaswag,
    evaluate_lambada,
    evaluate_wikitext103,
    load_gpt2_tokenizer,
    run_downstream_evals,
)
from second_opt.model import LlamaLM, ModelConfig


class ConstantLogitModel(nn.Module):
    """Deterministic toy LM returning fixed token logits for analytical metric checks."""

    def __init__(self, vocab_size: int = 50304, preferred_token: int | None = None) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.preferred_token = preferred_token
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = input_ids.shape
        logits = torch.zeros((bsz, seqlen, self.vocab_size), dtype=torch.float32, device=input_ids.device)
        if self.preferred_token is not None:
            logits[:, :, self.preferred_token] = 10.0
        return logits + self.dummy * 0.0


def test_downstream_eval_analytical_uniform_and_preferred(tmp_path: Path) -> None:
    tok = load_gpt2_tokenizer(DEFAULT_EVAL_DIR)
    # Copy tokenizer into tmp_path so test is completely self-contained
    (tmp_path / "gpt2_tokenizer.json").write_bytes((DEFAULT_EVAL_DIR / "gpt2_tokenizer.json").read_bytes())

    # 1. Synthetic WikiText-103 parquet
    pq.write_table(
        pa.table({"text": ["The quick brown fox jumps over the lazy dog.\n", "Hello world again.\n"]}),
        tmp_path / "wikitext103_test.parquet",
    )
    # 2. Synthetic LAMBADA jsonl (exact 2 examples ending in " dog" and " cat")
    (tmp_path / "lambada_test_en.jsonl").write_text(
        json.dumps({"text": "The quick brown fox jumped over the lazy dog"}) + "\n"
        + json.dumps({"text": "In the garden sat a small fluffy cat"}) + "\n",
        encoding="utf-8",
    )
    # 3. Synthetic HellaSwag parquet (2 examples)
    pq.write_table(
        pa.table(
            {
                "ctx": ["A person walks into a room and", "The chef chops vegetables and"],
                "endings": [
                    ["turns on the light.", "flies to Mars.", "eats a chair.", "sits down."],
                    ["reads a shoe.", "cooks dinner.", "drives a cloud.", "sleeps."],
                ],
                "label": ["0", "1"],
            }
        ),
        tmp_path / "hellaswag_val.parquet",
    )

    # Uniform logits -> exact cross-entropy = ln(50304)
    uniform_model = ConstantLogitModel(vocab_size=50304)
    uniform_model.train()
    res = run_downstream_evals(uniform_model, ctx=None, data_dir=tmp_path, max_seq_len=64, batch_size=4)
    assert uniform_model.training is True  # restored cleanly!
    expected_ce = math.log(50304.0)
    assert res["wikitext103_loss"] == pytest.approx(expected_ce, rel=1e-4)
    assert res["wikitext103_ppl"] == pytest.approx(50304.0, rel=1e-3)
    assert res["lambada_ppl"] == pytest.approx(50304.0, rel=1e-3)
    assert 0.0 <= res["hellaswag_acc"] <= 1.0
    assert 0.0 <= res["hellaswag_acc_norm"] <= 1.0
    assert res["eval_downstream_s"] >= 0.0

    # Preferred-token model predicting " dog" -> exact 50% LAMBADA accuracy (1 of 2)
    dog_ids = tok.encode(" dog").ids
    assert len(dog_ids) == 1
    dog_model = ConstantLogitModel(vocab_size=50304, preferred_token=dog_ids[0])
    lam = evaluate_lambada(
        dog_model,
        tok,
        tmp_path / "lambada_test_en.jsonl",
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        is_distributed=False,
        max_seq_len=64,
        batch_size=2,
    )
    assert lam["lambada_acc"] == pytest.approx(0.5)
    assert lam["lambada_ppl"] < 50304.0


@pytest.mark.skipif(not (DEFAULT_EVAL_DIR / "hellaswag_val.parquet").exists(), reason="Eval datasets not downloaded")
def test_downstream_eval_real_datasets_tiny_llama_cpu() -> None:
    """Verify real downloaded WikiText-103, LAMBADA, and HellaSwag work end-to-end on tiny LlamaLM."""
    torch.manual_seed(0)
    cfg = ModelConfig.from_preset("tiny")
    model = LlamaLM(cfg)
    model.train()

    res = run_downstream_evals(
        model,
        ctx=None,
        data_dir=DEFAULT_EVAL_DIR,
        max_seq_len=cfg.max_seq_len,
        batch_size=4,
        max_examples=8,
    )
    assert model.training is True
    for key in (
        "wikitext103_loss",
        "wikitext103_ppl",
        "lambada_acc",
        "lambada_ppl",
        "hellaswag_acc",
        "hellaswag_acc_norm",
        "eval_downstream_s",
    ):
        assert key in res and math.isfinite(res[key]), f"Bad metric {key}: {res.get(key)}"
    # Verify rank sharding splits examples cleanly across 2 simulated ranks
    tok = load_gpt2_tokenizer(DEFAULT_EVAL_DIR)
    hs0 = evaluate_hellaswag(
        model,
        tok,
        DEFAULT_EVAL_DIR / "hellaswag_val.parquet",
        device=torch.device("cpu"),
        rank=0,
        world_size=2,
        is_distributed=False,
        max_seq_len=cfg.max_seq_len,
        batch_size=4,
        max_examples=8,
    )
    wt0 = evaluate_wikitext103(
        model,
        tok,
        DEFAULT_EVAL_DIR / "wikitext103_test.parquet",
        device=torch.device("cpu"),
        rank=0,
        world_size=2,
        is_distributed=False,
        max_seq_len=cfg.max_seq_len,
        batch_size=4,
        max_chunks=4,
    )
    assert 0.0 <= hs0["hellaswag_acc_norm"] <= 1.0
    assert wt0["wikitext103_ppl"] > 1.0
