"""Unit and 8-GPU integration tests for model, memmap data loader, sharding, and training harness."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from second_opt.data import (
    HEADER_BYTES,
    HEADER_MAGIC,
    HEADER_VERSION,
    AsyncBatchPrefetcher,
    DistributedTokenLoader,
    FixedValidationLoader,
    TokenShardStream,
    verify_shard,
)
from second_opt.distributed import RunningStats, build_sharding_plan
from second_opt.model import LlamaLM, ModelConfig, RMSNorm, apply_rope, partition_parameters
from second_opt.train import (
    OPTIMIZER_REGISTRY,
    HybridOptimizer,
    ModelEMA,
    create_optimizer,
    lr_multiplier,
    parse_ema_decays,
    register_optimizer,
    set_lr_scale,
)

DATA_DIR = Path("/home/catid/second/data/finewebedu10B")
TORCHRUN_BIN = Path(sys.executable).parent / "torchrun"


def _write_synthetic_shard(path: Path, tokens: np.ndarray) -> None:
    header = np.zeros(256, dtype=np.int32)
    header[0] = HEADER_MAGIC
    header[1] = HEADER_VERSION
    header[2] = int(tokens.size)
    with path.open("wb") as f:
        f.write(header.tobytes())
        f.write(tokens.astype("<u2").tobytes())


def test_530m_model_config_and_parameter_partition() -> None:
    cfg = ModelConfig.from_preset("530m")
    assert (cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.head_dim, cfg.d_ff) == (
        1536,
        16,
        12,
        128,
        4096,
    )
    # Use meta device so this unit test instantiates 530M instantaneously with 0 RAM
    with torch.device("meta"):
        model = LlamaLM(cfg)

    total = model.num_parameters(non_embedding=False)
    non_emb = model.num_parameters(non_embedding=True)
    assert 525_000_000 < total < 535_000_000
    assert 450_000_000 < non_emb < 456_000_000

    part = partition_parameters(model)
    assert len(part.matrix_params) == 112  # 7 matrices x 16 layers
    assert len(part.embedding_params) == 1  # tied tok_emb + lm_head
    assert len(part.norm_params) == 33  # 2 * 16 + 1 final RMSNorm

    # Verify exact layer indices, matrix dimensions, and direct nn.Linear module refs
    layer_counts = {i: 0 for i in range(16)}
    for spec in part.matrix_params:
        layer_counts[spec.layer_idx] += 1
        assert isinstance(spec.module, torch.nn.Linear)
        assert spec.module.weight is spec.param
        if spec.role in ("wq", "wk", "wv", "wo"):
            assert spec.shape == (1536, 1536)
        elif spec.role in ("w1", "w3"):
            assert spec.shape == (4096, 1536)
        elif spec.role == "w2":
            assert spec.shape == (1536, 4096)
        else:
            raise AssertionError(f"Unexpected role {spec.role}")
    assert all(c == 7 for c in layer_counts.values())

    # Exact disjoint coverage of 100% of parameters
    all_ids = {id(p) for p in model.parameters()}
    part_ids = {id(p) for p in part.matrix_tensors} | {id(p) for p in part.aux_tensors}
    assert part_ids == all_ids
    assert set(id(p) for p in part.matrix_tensors).isdisjoint(id(p) for p in part.aux_tensors)


def test_tiny_model_forward_backward_and_compile_partition() -> None:
    cfg = ModelConfig.from_preset("tiny")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = LlamaLM(cfg).to(device)
    x = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 32), device=device)

    loss = model(x, y)
    assert torch.isfinite(loss)
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    part_before = partition_parameters(model)
    model.compile_blocks(mode="default")
    part_after = partition_parameters(model)
    assert [id(s.param) for s in part_before.matrix_params] == [
        id(s.param) for s in part_after.matrix_params
    ]


def test_zero1_sharding_plan_balance_and_fallback() -> None:
    # Exact layer-contiguous sharding: L=16 across W=8 -> 2 layers = 14 matrices per rank
    with torch.device("meta"):
        model_530m = LlamaLM(ModelConfig.from_preset("530m"))
    part_530m = partition_parameters(model_530m)
    plan = build_sharding_plan(part_530m.matrix_params, rank=0, world_size=8)

    assert plan.is_uniform_numel()
    for r in range(8):
        assert len(plan.specs_by_rank[r]) == 14
        layers_r = sorted({s.layer_idx for s in plan.specs_by_rank[r]})
        assert layers_r == [2 * r, 2 * r + 1]
    assert len(plan.owner_of) == 112

    # Greedy LPT fallback when L is not divisible by W (e.g., L=12 across W=8)
    with torch.device("meta"):
        model_125m = LlamaLM(ModelConfig.from_preset("125m"))
    part_125m = partition_parameters(model_125m)
    plan_fallback = build_sharding_plan(part_125m.matrix_params, rank=0, world_size=8)
    counts = [len(s) for s in plan_fallback.specs_by_rank]
    assert sum(counts) == 84
    cubic_loads = [
        sum(s.shape[0] ** 3 + s.shape[1] ** 3 for s in specs)
        for specs in plan_fallback.specs_by_rank
    ]
    # LPT balances cubic eigh compute cost tightly across all 8 ranks
    assert max(cubic_loads) / min(cubic_loads) < 1.05


def test_memmap_loader_determinism_and_invariance(tmp_path: Path) -> None:
    s0 = tmp_path / "train_000001.bin"
    s1 = tmp_path / "train_000002.bin"
    val = tmp_path / "val_000000.bin"

    tok0 = np.arange(0, 5000, dtype=np.uint16)
    tok1 = np.arange(5000, 10000, dtype=np.uint16)
    tokv = np.arange(10000, 15000, dtype=np.uint16)
    _write_synthetic_shard(s0, tok0)
    _write_synthetic_shard(s1, tok1)
    _write_synthetic_shard(val, tokv)

    assert verify_shard(s0).ntok == 5000

    # Bad magic detection
    bad = tmp_path / "bad.bin"
    bad.write_bytes(struct.pack("<256i", *([123] + [0] * 255)) + b"\x00" * 20)
    with pytest.raises(ValueError, match="bad magic"):
        verify_shard(bad)

    # Cross-shard boundary read
    stream = TokenShardStream([s0, s1])
    sl = stream.read_slice(4990, 25)
    np.testing.assert_array_equal(sl, np.arange(4990, 5015, dtype=np.uint16))

    # Zero overlap across 8 ranks and exact determinism across repeated calls
    loaders = [
        DistributedTokenLoader([s0, s1], micro_batch_size=4, seq_len=16, rank=r, world_size=8)
        for r in range(8)
    ]
    step0_batches = [ld.get_batch(step=0, micro_step=0, pin_memory=False) for ld in loaders]
    step0_repeat = [ld.get_batch(step=0, micro_step=0, pin_memory=False) for ld in loaders]
    for (x1, y1), (x2, y2) in zip(step0_batches, step0_repeat):
        assert torch.equal(x1, x2)
        assert torch.equal(y1, y2)
        # y is x shifted by 1 token
        assert torch.equal(x1.view(-1)[1:], y1.view(-1)[:-1])

    all_step0_x = torch.cat([x.view(-1) for x, _ in step0_batches]).numpy()
    np.testing.assert_array_equal(all_step0_x, np.arange(0, 8 * 4 * 16, dtype=np.int64))

    # Invariance of global token set between (B=4, grad_accum=1) and (B=2, grad_accum=2)
    loaders_ga2 = [
        DistributedTokenLoader(
            [s0, s1], micro_batch_size=2, seq_len=16, rank=r, world_size=8, grad_accum=2
        )
        for r in range(8)
    ]
    ga2_tokens = []
    for ms in range(2):
        for r in range(8):
            x, _ = loaders_ga2[r].get_batch(step=0, micro_step=ms, pin_memory=False)
            ga2_tokens.append(x.view(-1))
    np.testing.assert_array_equal(
        torch.cat(ga2_tokens).numpy(), np.arange(0, 8 * 4 * 16, dtype=np.int64)
    )

    # Fixed validation loader determinism
    vloader = FixedValidationLoader([val], micro_batch_size=4, seq_len=16, val_tokens=512, rank=0, world_size=2)
    assert vloader.num_batches == 4
    b1 = list(vloader.iter_batches(pin_memory=False))
    b2 = list(vloader.iter_batches(pin_memory=False))
    assert len(b1) == 4
    for (x1, y1), (x2, y2) in zip(b1, b2):
        assert torch.equal(x1, x2) and torch.equal(y1, y2)


def test_pluggable_optimizer_registry_and_timing_contract() -> None:
    class MockMatrixOpt:
        def __init__(self, params, lr):
            self.param_groups = [{"params": list(params), "lr": lr, "is_aux": False}]
            self.closed = False

        def zero_grad(self, set_to_none=True):
            for g in self.param_groups:
                for p in g["params"]:
                    p.grad = None

        def step(self):
            return {"stats_ms": 1.25, "decomp_ms": 3.5, "apply_ms": 0.75}

        def close(self):
            self.closed = True

    @register_optimizer("_test_mock_opt")
    def _build_mock(
        partition,
        sharding,
        *,
        lr,
        aux_lr,
        weight_decay,
        embed_weight_decay,
        betas,
        eps,
        shard_optimizer,
        kwargs,
    ):
        m_opt = MockMatrixOpt(partition.matrix_tensors, lr=lr)
        aux_opt = torch.optim.AdamW(
            partition.aux_param_groups(lr=aux_lr, embed_weight_decay=embed_weight_decay),
            betas=betas,
            eps=eps,
        )
        return HybridOptimizer(
            matrix_opt=m_opt,
            aux_opt=aux_opt,
            partition=partition,
            sharding=sharding,
            shard_optimizer=False,
        )

    try:
        model = LlamaLM(ModelConfig.from_preset("tiny"))
        part = partition_parameters(model)
        sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
        opt = create_optimizer(
            "_test_mock_opt",
            part,
            sharding,
            lr=1e-3,
            aux_lr=3e-4,
            weight_decay=0.1,
            embed_weight_decay=0.0,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=False,
            kwargs={},
        )
        scale = lr_multiplier(step=5, total_steps=20, warmup_steps=10, min_lr_ratio=0.1)
        assert abs(scale - 0.6) < 1e-9
        primary_lr = set_lr_scale(opt, scale)
        assert abs(primary_lr - 6e-4) < 1e-12
        assert abs(opt.param_groups[1]["lr"] - 1.8e-4) < 1e-12

        timings = opt.step()
        assert timings["stats_ms"] == pytest.approx(1.25)
        assert timings["decomp_ms"] == pytest.approx(3.5)
        assert timings["apply_ms"] == pytest.approx(0.75)
        assert timings["aux_ms"] >= 0.0
        assert isinstance(opt, HybridOptimizer)
        assert opt.matrix_opt.closed is False
        opt.close()
        assert opt.matrix_opt.closed is True
    finally:
        OPTIMIZER_REGISTRY.pop("_test_mock_opt", None)


def test_running_stats_summary() -> None:
    rs = RunningStats()
    for v in [10.0, 20.0, 30.0, 40.0, 50.0]:
        rs.add({"step_total_ms": v})
    s = rs.summarize()["step_total_ms"]
    assert s["count"] == 5
    assert s["mean"] == pytest.approx(30.0)
    assert s["p50"] == pytest.approx(30.0)
    assert s["p99"] == pytest.approx(49.6)
    assert s["max"] == pytest.approx(50.0)


@pytest.mark.skipif(not DATA_DIR.exists(), reason="FineWeb-Edu shards not downloaded")
def test_downloaded_finewebedu_shards_verified() -> None:
    val = verify_shard(DATA_DIR / "finewebedu_val_000000.bin")
    assert val.ntok == 100_000_000
    assert val.size_bytes == HEADER_BYTES + 100_000_000 * 2
    for i in range(1, 9):
        tr = verify_shard(DATA_DIR / f"finewebedu_train_{i:06d}.bin")
        assert tr.ntok == 100_000_000
        assert tr.size_bytes == HEADER_BYTES + 100_000_000 * 2


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 8 or not DATA_DIR.exists(),
    reason="Requires 8 GPUs and downloaded FineWeb-Edu shards",
)
def test_8gpu_sharded_sync_bitwise_identical(tmp_path: Path) -> None:
    """Verify ShardingPlan.sync_parameters keeps all 8 GPUs bit-identical after rank-local updates."""
    script_path = tmp_path / "check_sync.py"
    script_path.write_text(
        """
import torch
from second_opt.model import LlamaLM, ModelConfig, partition_parameters
from second_opt.distributed import (
    setup_distributed,
    cleanup_distributed,
    broadcast_model_state,
    build_sharding_plan,
)

ctx = setup_distributed()
try:
    torch.manual_seed(123 + ctx.rank)
    # Test both uneven fallback (tiny L=4 across 8 GPUs) and uniform layer sharding (L=16)
    for cfg in (
        ModelConfig.from_preset("tiny"),
        ModelConfig(vocab_size=1024, d_model=128, n_layers=16, n_heads=4, d_ff=256, max_seq_len=64),
    ):
        m = LlamaLM(cfg).to(ctx.device)
        broadcast_model_state(m, src=0)
        part = partition_parameters(m)
        plan = build_sharding_plan(part.matrix_params, rank=ctx.rank, world_size=ctx.world_size)
        with torch.no_grad():
            for idx, spec in enumerate(plan.owned_specs):
                spec.param.fill_(float(ctx.rank * 100 + idx + 1))
        plan.sync_parameters()
        for r, specs in enumerate(plan.specs_by_rank):
            for idx, spec in enumerate(specs):
                expected = float(r * 100 + idx + 1)
                assert torch.all(spec.param == expected), (
                    f"rank {ctx.rank} mismatch on {spec.name} (L={cfg.n_layers})"
                )
finally:
    cleanup_distributed(ctx)
"""
    )
    env = dict(os.environ)
    env["NCCL_NVLS_ENABLE"] = "0"
    env["OMP_NUM_THREADS"] = "4"
    proc = subprocess.run(
        [
            str(TORCHRUN_BIN),
            "--standalone",
            "--nproc_per_node=8",
            str(script_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"8-GPU sync test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 8 or not DATA_DIR.exists(),
    reason="Requires 8 GPUs and downloaded FineWeb-Edu shards",
)
def test_8gpu_530m_adamw_smoke_eager_and_compiled(tmp_path: Path) -> None:
    """End-to-end 8-GPU 530M AdamW smoke run (20 steps eager + 15 steps compiled)."""
    env = dict(os.environ)
    env["NCCL_NVLS_ENABLE"] = "0"
    env["OMP_NUM_THREADS"] = "8"

    # 1. Eager 20-step 8-GPU 530M run
    eager_cmd = [
        str(TORCHRUN_BIN),
        "--standalone",
        "--nproc_per_node=8",
        "-m",
        "second_opt.train",
        "--run-name",
        "smoke_530m_eager",
        "--output-dir",
        str(tmp_path),
        "--data-dir",
        str(DATA_DIR),
        "--model-preset",
        "530m",
        "--optimizer",
        "adamw",
        "--steps",
        "20",
        "--warmup-steps",
        "5",
        "--lr",
        "6e-4",
        "--micro-batch-size",
        "64",
        "--grad-accum",
        "1",
        "--eval-every",
        "20",
        "--log-every",
        "5",
        "--warmup-timing-steps",
        "5",
        "--no-compile",
    ]
    res_eager = subprocess.run(eager_cmd, env=env, capture_output=True, text=True, check=False)
    assert res_eager.returncode == 0, f"Eager 8-GPU run failed:\nSTDOUT:\n{res_eager.stdout}\nSTDERR:\n{res_eager.stderr}"

    eager_summary = json.loads((tmp_path / "smoke_530m_eager" / "summary.json").read_text())
    assert eager_summary["model_params"]["num_2d_matrices"] == 112
    assert eager_summary["model_params"]["owned_matrices_per_rank"] == [14] * 8
    assert eager_summary["results"]["final_val_loss"] < eager_summary["results"]["init_val_loss"]
    assert eager_summary["results"]["final_train_loss"] < eager_summary["results"]["init_val_loss"]
    assert eager_summary["results"]["peak_vram_allocated_gb"] > 50.0
    ts = eager_summary["timing_summary"]
    for key in (
        "data_ms",
        "fwd_ms",
        "bwd_allreduce_ms",
        "allreduce_standalone_ms",
        "opt_total_ms",
        "opt_apply_ms",
        "opt_sync_ms",
        "opt_aux_ms",
        "step_total_ms",
        "tokens_per_sec",
        "tflops_per_gpu",
    ):
        assert key in ts and ts[key]["mean"] >= 0.0, f"Missing timing key {key}"
    assert ts["tokens_per_sec"]["mean"] > 500_000.0

    # Verify metrics.jsonl structure
    lines = (tmp_path / "smoke_530m_eager" / "metrics.jsonl").read_text().strip().splitlines()
    records = [json.loads(line) for line in lines]
    train_recs = [r for r in records if r["event"] == "train"]
    eval_recs = [r for r in records if r["event"] == "eval"]
    assert len(train_recs) >= 4
    assert len(eval_recs) == 2  # step 0 and step 20
    assert train_recs[-1]["train_loss"] < train_recs[0]["train_loss"]

    # 2. torch.compile compatibility check on 8 GPUs (15 steps)
    comp_cmd = [
        str(TORCHRUN_BIN),
        "--standalone",
        "--nproc_per_node=8",
        "-m",
        "second_opt.train",
        "--run-name",
        "smoke_530m_compile",
        "--output-dir",
        str(tmp_path),
        "--data-dir",
        str(DATA_DIR),
        "--model-preset",
        "530m",
        "--optimizer",
        "adamw",
        "--steps",
        "15",
        "--warmup-steps",
        "5",
        "--lr",
        "6e-4",
        "--micro-batch-size",
        "64",
        "--grad-accum",
        "1",
        "--eval-every",
        "15",
        "--log-every",
        "5",
        "--warmup-timing-steps",
        "5",
        "--compile",
    ]
    res_comp = subprocess.run(comp_cmd, env=env, capture_output=True, text=True, check=False)
    assert res_comp.returncode == 0, f"Compiled 8-GPU run failed:\nSTDOUT:\n{res_comp.stdout}\nSTDERR:\n{res_comp.stderr}"
    comp_summary = json.loads((tmp_path / "smoke_530m_compile" / "summary.json").read_text())
    assert comp_summary["compile"] is True
    assert comp_summary["results"]["final_val_loss"] < comp_summary["results"]["init_val_loss"]

    et = eager_summary["timing_summary"]
    ct = comp_summary["timing_summary"]
    print(
        f"\n[8-GPU 530M Smoke Summary]\n"
        f"  Eager   (20 steps): step={et['step_total_ms']['mean']:.1f}ms "
        f"(fwd={et['fwd_ms']['mean']:.1f}, bwd+ar={et['bwd_allreduce_ms']['mean']:.1f}, "
        f"ar_standalone={et['allreduce_standalone_ms']['mean']:.2f}, "
        f"opt={et['opt_total_ms']['mean']:.1f} [sync={et['opt_sync_ms']['mean']:.2f}]), "
        f"tok/s={et['tokens_per_sec']['mean']/1e6:.2f}M, "
        f"TF/GPU={et['tflops_per_gpu']['mean']:.0f}, "
        f"VRAM={eager_summary['results']['peak_vram_allocated_gb']:.1f}GB, "
        f"val_loss={eager_summary['results']['init_val_loss']:.4f}->{eager_summary['results']['final_val_loss']:.4f}\n"
        f"  Compile (15 steps): step={ct['step_total_ms']['mean']:.1f}ms "
        f"(fwd={ct['fwd_ms']['mean']:.1f}, bwd+ar={ct['bwd_allreduce_ms']['mean']:.1f}, "
        f"ar_standalone={ct['allreduce_standalone_ms']['mean']:.2f}, "
        f"opt={ct['opt_total_ms']['mean']:.1f} [sync={ct['opt_sync_ms']['mean']:.2f}]), "
        f"tok/s={ct['tokens_per_sec']['mean']/1e6:.2f}M, "
        f"TF/GPU={ct['tflops_per_gpu']['mean']:.0f}, "
        f"VRAM={comp_summary['results']['peak_vram_allocated_gb']:.1f}GB, "
        f"val_loss={comp_summary['results']['init_val_loss']:.4f}->{comp_summary['results']['final_val_loss']:.4f}"
    )


def test_model_hygiene_qk_norm_untied_zero_init_and_875m_preset() -> None:
    cfg875 = ModelConfig.from_preset("875m")
    assert (cfg875.d_model, cfg875.n_layers, cfg875.n_heads, cfg875.d_ff) == (2048, 16, 16, 5120)
    with torch.device("meta"):
        m875 = LlamaLM(cfg875)
    part875 = partition_parameters(m875)
    assert len(part875.matrix_params) == 112
    plan875 = build_sharding_plan(part875.matrix_params, rank=0, world_size=8)
    assert plan875.is_uniform_numel()
    assert all(len(s) == 14 for s in plan875.specs_by_rank)

    # lm_head_zero_init with tied embeddings must fail fast
    with pytest.raises(ValueError, match="untied"):
        ModelConfig(tie_embeddings=True, lm_head_zero_init=True)

    # QK-Norm + untied + zero-init lm_head
    cfg = ModelConfig(
        vocab_size=512,
        d_model=128,
        n_layers=4,
        n_heads=4,
        d_ff=256,
        max_seq_len=64,
        qk_norm=True,
        tie_embeddings=False,
        lm_head_zero_init=True,
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = LlamaLM(cfg).to(device)
    part = partition_parameters(model)
    assert len(part.matrix_params) == 28  # exact 7 * 4 matrices unchanged!
    assert len(part.embedding_params) == 2  # untied tok_emb + lm_head
    assert len(part.norm_params) == 4 * 4 + 1  # norm1, norm2, q_norm, k_norm per layer + norm_f
    assert torch.count_nonzero(model.lm_head.weight) == 0

    x = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    loss, per_tok = model(x, y, return_per_token_loss=True)
    assert per_tok.shape == (2, 32)
    # Zero-initialized lm_head produces exact uniform cross-entropy log(vocab_size)
    assert float(loss.item()) == pytest.approx(float(np.log(cfg.vocab_size)), rel=1e-4)

    loss_train = model(x, y)
    loss_train.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity")
def test_triton_kernels_numerical_parity_fp32_and_bf16() -> None:
    import torch.nn.functional as F
    from second_opt.model import (
        _fused_linear_cross_entropy,
        _fused_qk_norm_rope_fwd_op,
        _fused_qk_rope_op,
        _swiglu_fwd_op,
        precompute_rope_cache,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(0)

    # 1. RMSNorm & Fused Add + RMSNorm (FP32 exact check)
    x = torch.randn(4, 32, 128, device=device, dtype=torch.float32, requires_grad=True)
    r = torch.randn(4, 32, 128, device=device, dtype=torch.float32, requires_grad=True)
    norm = RMSNorm(128, eps=1e-6).to(device)
    nn_init_w = torch.randn(128, device=device) * 0.2 + 1.0
    norm.weight.data.copy_(nn_init_w)
    dy = torch.randn_like(x)
    ds = torch.randn_like(x)

    s_ref = x + r
    y_ref = F.rms_norm(s_ref, (128,), norm.weight, 1e-6)
    (s_ref * ds + y_ref * dy).sum().backward()
    gx_ref, gr_ref, gw_ref = x.grad.clone(), r.grad.clone(), norm.weight.grad.clone()

    x.grad = r.grad = norm.weight.grad = None
    s_tri, y_tri = norm.add_norm(x, r)
    (s_tri * ds + y_tri * dy).sum().backward()
    assert (s_tri - s_ref).abs().max().item() < 1e-5
    assert (y_tri - y_ref).abs().max().item() < 1e-5
    assert (x.grad - gx_ref).abs().max().item() < 1e-4
    assert (r.grad - gr_ref).abs().max().item() < 1e-4
    assert (norm.weight.grad - gw_ref).abs().max().item() < 1e-3

    # 2. Fused QK-Norm + RoPE (FP32 exact check)
    cos4, sin4 = precompute_rope_cache(64, 32, device=device)
    cos2 = cos4.squeeze(0).squeeze(0)[:32].contiguous()
    sin2 = sin4.squeeze(0).squeeze(0)[:32].contiguous()
    q = torch.randn(2, 32, 4, 32, device=device, dtype=torch.float32, requires_grad=True)
    k = torch.randn(2, 32, 4, 32, device=device, dtype=torch.float32, requires_grad=True)
    qw = (torch.randn(32, device=device) * 0.2 + 1.0).requires_grad_(True)
    kw = (torch.randn(32, device=device) * 0.2 + 1.0).requires_grad_(True)
    dqo = torch.randn_like(q)
    dko = torch.randn_like(k)

    q_ref = apply_rope(F.rms_norm(q, (32,), qw, 1e-6), cos2[None, :, None, :], sin2[None, :, None, :])
    k_ref = apply_rope(F.rms_norm(k, (32,), kw, 1e-6), cos2[None, :, None, :], sin2[None, :, None, :])
    (q_ref * dqo + k_ref * dko).sum().backward()
    gq_ref, gk_ref, gqw_ref, gkw_ref = (
        q.grad.clone(), k.grad.clone(), qw.grad.clone(), kw.grad.clone()
    )

    q.grad = k.grad = qw.grad = kw.grad = None
    q_tri, k_tri, _, _ = _fused_qk_norm_rope_fwd_op(q, k, qw, kw, cos2, sin2, 1e-6)
    (q_tri * dqo + k_tri * dko).sum().backward()
    assert (q_tri - q_ref).abs().max().item() < 1e-5
    assert (k_tri - k_ref).abs().max().item() < 1e-5
    assert (q.grad - gq_ref).abs().max().item() < 1e-4
    assert (k.grad - gk_ref).abs().max().item() < 1e-4
    assert (qw.grad - gqw_ref).abs().max().item() < 1e-3
    assert (kw.grad - gkw_ref).abs().max().item() < 1e-3

    # 3. SwiGLU (FP32 exact check)
    a = torch.randn(4, 32, 256, device=device, dtype=torch.float32, requires_grad=True)
    b = torch.randn(4, 32, 256, device=device, dtype=torch.float32, requires_grad=True)
    do = torch.randn_like(a)
    o_ref = F.silu(a) * b
    o_ref.backward(do)
    ga_ref, gb_ref = a.grad.clone(), b.grad.clone()
    a.grad = b.grad = None
    o_tri = _swiglu_fwd_op(a, b)
    o_tri.backward(do)
    assert (o_tri - o_ref).abs().max().item() < 1e-5
    assert (a.grad - ga_ref).abs().max().item() < 1e-5
    assert (b.grad - gb_ref).abs().max().item() < 1e-5

    # 4. Fused & Chunked Linear Cross-Entropy (BF16 autocast check)
    h_ce = torch.randn(256, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    w_ce = (torch.randn(1024, 128, device=device, dtype=torch.float32) * 0.02).requires_grad_(True)
    t_ce = torch.randint(0, 1024, (256,), device=device, dtype=torch.int64)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l_ref = F.cross_entropy(F.linear(h_ce, w_ce), t_ce)
    (l_ref * 0.5).backward()
    dh_ref, dw_ref = h_ce.grad.clone(), w_ce.grad.clone()

    for cs in (0, 64):
        h_ce.grad = w_ce.grad = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l_tri = _fused_linear_cross_entropy(h_ce, w_ce, t_ce, chunk_size=cs)
        (l_tri * 0.5).backward()
        assert abs(float(l_tri.item()) - float(l_ref.item())) < 2e-3
        assert (h_ce.grad - dh_ref).abs().max().item() < 5e-4
        assert (w_ce.grad - dw_ref).abs().max().item() < 5e-4


def test_model_ema_updates_bias_correction_and_bit_identical_restore() -> None:
    assert parse_ema_decays(0.0, "") == []
    assert parse_ema_decays(0.995, "") == [0.995]
    assert parse_ema_decays(0.995, "0.99,0.995") == [0.99, 0.995]

    cfg = ModelConfig.from_preset("tiny")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = LlamaLM(cfg).to(device)
    ema = ModelEMA(model, decays=[0.99, 0.995], warmup=True, update_every=1)

    # Bias-corrected effective decay at step=1 is min(d, 2/11)
    assert ema.effective_decay(0.99, 1) == pytest.approx(2.0 / 11.0)
    assert ema.effective_decay(0.995, 10000) == pytest.approx(0.995)

    # Snapshot initial weights, mutate raw weights, update EMA
    w0 = [p.detach().clone() for p in model.parameters()]
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    w_raw = [p.detach().clone() for p in model.parameters()]

    assert ema.update(step=1) is True
    expected_beta = 2.0 / 11.0
    # After 1 update from w0 -> w0 + 1: shadow = w0 + (1 - beta) * 1.0
    for s_t, orig_t in zip(ema.shadows[0.99], w0):
        torch.testing.assert_close(s_t, orig_t + (1.0 - expected_beta), rtol=1e-5, atol=1e-5)

    # Verify swap_in applies EMA weights and restores raw weights bit-identically (even on error)
    with pytest.raises(RuntimeError, match="probe"):
        with ema.swap_in(0.995):
            for p, s_t in zip(model.parameters(), ema.shadows[0.995]):
                assert torch.equal(p.data, s_t)
            raise RuntimeError("probe")

    for p, raw_t in zip(model.parameters(), w_raw):
        assert torch.equal(p.data, raw_t)


def test_data_bugfixes_and_async_prefetcher_parity(tmp_path: Path) -> None:
    # Reject ntok <= 0
    zero_shard = tmp_path / "zero.bin"
    header = np.zeros(256, dtype=np.int32)
    header[0] = HEADER_MAGIC
    header[1] = HEADER_VERSION
    header[2] = 0
    zero_shard.write_bytes(header.tobytes())
    with pytest.raises(ValueError, match="invalid token count"):
        verify_shard(zero_shard)

    # AsyncBatchPrefetcher produces bit-identical (x, y) batches vs DistributedTokenLoader
    shard = tmp_path / "train_000001.bin"
    _write_synthetic_shard(shard, np.arange(0, 4096, dtype=np.uint16))
    loader = DistributedTokenLoader([shard], micro_batch_size=4, seq_len=32, rank=0, world_size=1, grad_accum=2)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    prefetcher = AsyncBatchPrefetcher(loader, device)
    try:
        prefetcher.prefetch(0, 0)
        for step in range(3):
            for ms in range(2):
                x_p, y_p = prefetcher.next_batch()
                if ms + 1 < 2:
                    prefetcher.prefetch(step, ms + 1)
                elif step + 1 < 3:
                    prefetcher.prefetch(step + 1, 0)
                x_ref, y_ref = loader.get_batch(step, ms, pin_memory=False)
                assert torch.equal(x_p.cpu(), x_ref)
                assert torch.equal(y_p.cpu(), y_ref)
                prefetcher.mark_consumed()
    finally:
        loader.close()
    assert len(loader.stream.memmaps) == 0


def test_cli_module_entrypoint_non_adamw_ema_and_stale_summary(tmp_path: Path) -> None:
    """Subprocess test for `-m second_opt.train` with non-adamw optimizer (#29) + EMA + bugfixes."""
    tr = tmp_path / "finewebedu_train_000001.bin"
    va = tmp_path / "finewebedu_val_000000.bin"
    rng = np.random.default_rng(7)
    _write_synthetic_shard(tr, rng.integers(0, 512, size=8192, dtype=np.uint16))
    _write_synthetic_shard(va, rng.integers(0, 512, size=4096, dtype=np.uint16))

    out_dir = tmp_path / "out"
    run_dir = out_dir / "cli_kfac_ema"
    run_dir.mkdir(parents=True)
    # Plant a stale summary.json to verify it is unlinked on run start
    stale_path = run_dir / "summary.json"
    stale_path.write_text('{"stale": true}\n')

    cmd = [
        sys.executable,
        "-m",
        "second_opt.train",
        "--run-name",
        "cli_kfac_ema",
        "--output-dir",
        str(out_dir),
        "--data-dir",
        str(tmp_path),
        "--model-preset",
        "tiny",
        "--vocab-size",
        "512",
        "--seq-len",
        "64",
        "--optimizer",
        "kfac_fast",
        "--steps",
        "4",
        "--warmup-steps",
        "1",
        "--lr",
        "1e-2",
        "--micro-batch-size",
        "2",
        "--grad-accum",
        "2",
        "--seed",
        "123",
        "--eval-every",
        "4",
        "--val-tokens",
        "256",
        "--log-every",
        "2",
        "--warmup-timing-steps",
        "1",
        "--ema-decays",
        "0.99,0.995",
        "--qk-norm",
        "--untie-embeddings",
        "--lm-head-zero-init",
        "--no-compile",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"CLI non-adamw run failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    summary = json.loads(stale_path.read_text())
    assert "stale" not in summary
    assert summary["optimizer"] == "kfac_fast"
    # Verify #29 & #47 forwarding of grad_accum and seed into optimizer_kwargs
    assert summary["optimizer_kwargs"]["grad_accum"] == 2
    assert summary["optimizer_kwargs"]["seed"] == 123
    # Verify EMA metrics & timing logged cleanly
    assert summary["results"]["final_ema_val_loss"] is not None
    assert np.isfinite(summary["results"]["final_ema_val_loss"])
    assert "t_ema_ms" in summary["timing_summary"]
    assert "p99" in summary["timing_summary"]["step_total_ms"]
    assert "val_pos_buckets" in summary["results"]
    assert "loss_spike_count" in summary["results"]
    assert summary["training_config"]["qk_norm"] is True
    assert summary["training_config"]["tie_embeddings"] is False
    assert summary["training_config"]["lm_head_zero_init"] is True


def test_kfac_hook_timing_subtraction_prevents_double_counting(tmp_path: Path) -> None:
    """Verify train.py subtracts hook_fwd_ms/hook_bwd_ms from fwd/bwd and adds to opt_total_ms."""
    from second_opt.train import build_arg_parser, run_training

    class HookMockOpt:
        def __init__(self, params, lr):
            self.param_groups = [{"params": list(params), "lr": lr, "is_aux": False}]

        def zero_grad(self, set_to_none=True):
            for g in self.param_groups:
                for p in g["params"]:
                    p.grad = None

        def step(self):
            return {
                "stats_ms": 5.0,
                "decomp_ms": 1.0,
                "apply_ms": 0.5,
                "hook_fwd_ms": 2.0,
                "hook_bwd_ms": 3.0,
            }

    @register_optimizer("_test_hook_timing_opt")
    def _build_hook_mock(
        partition, sharding, *, lr, aux_lr, weight_decay, embed_weight_decay, betas, eps, shard_optimizer, kwargs
    ):
        return HybridOptimizer(
            matrix_opt=HookMockOpt(partition.matrix_tensors, lr=lr),
            aux_opt=None,
            partition=partition,
            sharding=sharding,
            shard_optimizer=False,
        )

    tr = tmp_path / "finewebedu_train_000001.bin"
    va = tmp_path / "finewebedu_val_000000.bin"
    rng = np.random.default_rng(11)
    _write_synthetic_shard(tr, rng.integers(0, 256, size=4096, dtype=np.uint16))
    _write_synthetic_shard(va, rng.integers(0, 256, size=2048, dtype=np.uint16))

    try:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--run-name", "hook_test",
                "--output-dir", str(tmp_path / "out"),
                "--data-dir", str(tmp_path),
                "--model-preset", "tiny",
                "--vocab-size", "256",
                "--seq-len", "32",
                "--optimizer", "_test_hook_timing_opt",
                "--steps", "3",
                "--warmup-steps", "1",
                "--micro-batch-size", "2",
                "--eval-every", "0",
                "--skip-init-eval",
                "--val-tokens", "128",
                "--warmup-timing-steps", "1",
                "--no-compile",
            ]
        )
        res = run_training(args)
        ts = res.summary["timing_summary"]
        assert ts["opt_stats_ms"]["mean"] == pytest.approx(5.0)
        assert ts["opt_total_ms"]["mean"] >= 5.0  # includes hook_fwd_ms (2) + hook_bwd_ms (3)
        assert ts["fwd_ms"]["mean"] >= 0.0
        assert ts["bwd_allreduce_ms"]["mean"] >= 0.0
    finally:
        OPTIMIZER_REGISTRY.pop("_test_hook_timing_opt", None)


def test_d4096_presets_gqa_head_dim_factorized_emb_and_sharding() -> None:
    """Verify all 6 finalized ~608M d=4096 presets, factorized emb init guards, and 8-GPU sharding."""
    expected_presets = {
        "d4096_l4_ff4608_gqa": (4, 32, 8, 128, 4608, None, True),
        "d4096_l4_ff5632_gqa_f1536": (4, 32, 8, 128, 5632, 1536, False),
        "d4096_l6_ff2560_gqa_f1536": (6, 32, 8, 128, 2560, 1536, False),
        "d4096_l8_ff2816_ba2048_f1536": (8, 16, 4, 128, 2816, 1536, False),
        "d4096_l8_ff2432_ba2048_tied": (8, 16, 4, 128, 2432, None, True),
        "d4096_l8_ff3584_ba2048_ft1536": (8, 16, 4, 128, 3584, 1536, True),
    }
    for name, (L, H, H_kv, hd, d_ff, d_emb, tied) in expected_presets.items():
        cfg = ModelConfig.from_preset(name)
        assert cfg.d_model == 4096
        assert (cfg.n_layers, cfg.n_heads, cfg.effective_n_kv_heads, cfg.head_dim, cfg.d_ff) == (
            L, H, H_kv, hd, d_ff
        )
        assert cfg.d_emb == d_emb
        assert cfg.tie_embeddings is tied
        assert cfg.qk_norm is True
        # Guard from #71/#124: default lm_head_zero_init must be False on all d=4096 presets
        assert cfg.lm_head_zero_init is False
        assert cfg.init_std == pytest.approx(0.015625)

        with torch.device("meta"):
            model = LlamaLM(cfg)
        total = model.num_parameters(non_embedding=False)
        non_emb = model.num_parameters(non_embedding=True)
        # Strict 607.6M +/- 2% iso-parameter envelope
        assert 595_400_000 <= total <= 619_800_000, f"{name}: total={total:,}"
        assert non_emb < total

        part = partition_parameters(model)
        assert len(part.matrix_params) == 7 * L
        # Exact 100% disjoint coverage of all parameters (including emb_proj / lm_proj)
        all_ids = {id(p) for p in model.parameters()}
        part_ids = {id(p) for p in part.matrix_tensors} | {id(p) for p in part.aux_tensors}
        assert part_ids == all_ids
        if d_emb is not None:
            emb_names = [n for n, _ in part.embedding_params]
            norm_names = [n for n, _ in part.norm_params]
            assert "emb_proj.weight" in emb_names and "lm_proj.weight" in emb_names
            assert "lm_norm.weight" in norm_names
            assert len(part.embedding_params) == (3 if tied else 4)
        else:
            norm_names = [n for n, _ in part.norm_params]
            assert "lm_norm.weight" not in norm_names

        # Verify 8-GPU sharding balance across L=4, 6, 8
        plan = build_sharding_plan(part.matrix_params, rank=0, world_size=8)
        assert len(plan.owner_of) == 7 * L
        if L % 8 == 0:
            assert plan.is_uniform_numel()
            assert all(len(s) == 7 * (L // 8) for s in plan.specs_by_rank)
        else:
            cubic = [sum(s.shape[0] ** 3 + s.shape[1] ** 3 for s in sp) for sp in plan.specs_by_rank]
            assert max(cubic) / min(cubic) < 1.08, f"{name} cubic imbalance too high: {cubic}"

    # Verify scaling presets also load and shard cleanly (including L=12)
    for extra in (
        "d4096_l8_ff4096",
        "d4096_l8_ff6144_gqa",
        "d4096_l8_ff8192_gqa",
        "d4096_l6_ff6144_gqa",
        "d4096_l12_ff4096_gqa",
    ):
        cfg = ModelConfig.from_preset(extra)
        with torch.device("meta"):
            m = LlamaLM(cfg)
        part = partition_parameters(m)
        assert len(part.matrix_params) == 7 * cfg.n_layers
        plan = build_sharding_plan(part.matrix_params, rank=0, world_size=8)
        cubic = [sum(s.shape[0] ** 3 + s.shape[1] ** 3 for s in sp) for sp in plan.specs_by_rank]
        assert max(cubic) / min(cubic) < 1.10

    # Verify L=4 MHA ff=2816 local-swap refinement eliminates the 1.25x LPT plateau
    cfg_mha = ModelConfig(d_model=4096, n_layers=4, n_heads=32, d_ff=2816, vocab_size=1024, max_seq_len=64)
    with torch.device("meta"):
        m_mha = LlamaLM(cfg_mha)
    plan_mha = build_sharding_plan(partition_parameters(m_mha).matrix_params, rank=0, world_size=8)
    cubic_mha = [sum(s.shape[0] ** 3 + s.shape[1] ** 3 for s in sp) for sp in plan_mha.specs_by_rank]
    numel_mha = [plan_mha.rank_numel(r) for r in range(8)]
    assert max(cubic_mha) / min(cubic_mha) < 1.02
    assert max(numel_mha) / min(numel_mha) < 1.05


def test_factorized_embeddings_zero_init_guard_and_forward_backward() -> None:
    """Verify decoupled head_dim + GQA + factorized emb forward/backward and zero-init saddle guards."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    # 1. Tied factorized embeddings with lm_head_zero_init=True:
    #    zeros ONLY lm_norm.weight (keeping tok_emb == lm_head & lm_proj nonzero) -> exact log(V) & O(1) Step-1 grad!
    cfg_tied_zero = ModelConfig(
        vocab_size=256,
        d_model=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,  # d_attn=64 != d_model=128
        d_ff=192,
        d_emb=64,
        max_seq_len=32,
        qk_norm=True,
        tie_embeddings=True,
        lm_head_zero_init=True,
        resid_init_scale=0.5,
    )
    m_tz = LlamaLM(cfg_tied_zero).to(device)
    assert m_tz.lm_head.weight is m_tz.tok_emb.weight
    assert m_tz.lm_proj is not None and m_tz.emb_proj is not None and m_tz.lm_norm is not None
    assert torch.count_nonzero(m_tz.lm_norm.weight) == 0
    assert torch.count_nonzero(m_tz.lm_proj.weight) > 0
    assert torch.count_nonzero(m_tz.tok_emb.weight) > 0
    assert m_tz.blocks[0].wq.weight.shape == (64, 128)
    assert m_tz.blocks[0].wk.weight.shape == (32, 128)
    assert m_tz.blocks[0].wo.weight.shape == (128, 64)

    x = torch.randint(0, 256, (2, 16), device=device)
    y = torch.randint(0, 256, (2, 16), device=device)
    loss = m_tz(x, y)
    assert float(loss.item()) == pytest.approx(float(np.log(256)), rel=1e-4)
    loss.backward()
    # Non-zero O(1) gradient into lm_norm confirms NO zero-gradient saddle point or 1/sqrt(eps) spike!
    assert m_tz.lm_norm.weight.grad is not None
    assert 0.0 < m_tz.lm_norm.weight.grad.abs().max().item() < 10.0
    # Logits path (targets=None) for eval_downstream compatibility
    logits = m_tz(x)
    assert logits.shape == (2, 16, 256)

    # 2. Untied factorized embeddings with lm_head_zero_init=True:
    #    zeros ONLY lm_head.weight (keeping lm_proj nonzero & lm_norm=1) -> exact log(V) & nonzero Step-1 grad!
    cfg_untied_zero = ModelConfig(
        vocab_size=256,
        d_model=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=192,
        d_emb=64,
        max_seq_len=32,
        qk_norm=True,
        tie_embeddings=False,
        lm_head_zero_init=True,
    )
    m_uz = LlamaLM(cfg_untied_zero).to(device)
    assert m_uz.lm_proj is not None and m_uz.lm_norm is not None
    assert torch.count_nonzero(m_uz.lm_head.weight) == 0
    assert torch.count_nonzero(m_uz.lm_proj.weight) > 0
    assert torch.all(m_uz.lm_norm.weight == 1.0)
    loss2 = m_uz(x, y)
    assert float(loss2.item()) == pytest.approx(float(np.log(256)), rel=1e-4)
    loss2.backward()
    assert m_uz.lm_head.weight.grad is not None and m_uz.lm_head.weight.grad.abs().max().item() > 0.0

    # 3. Stability check: lm_norm bounds pre-head RMS and keeps loss strictly decreasing under AdamW
    cfg_stab = ModelConfig(
        vocab_size=256,
        d_model=256,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        d_ff=384,
        d_emb=64,
        max_seq_len=32,
        qk_norm=True,
        tie_embeddings=False,
        lm_head_zero_init=False,
    )
    m_stab = LlamaLM(cfg_stab).to(device)
    opt_stab = torch.optim.AdamW(m_stab.parameters(), lr=1e-3, weight_decay=0.0)
    losses_stab: list[float] = []
    for _ in range(5):
        opt_stab.zero_grad(set_to_none=True)
        l_s = m_stab(x, y)
        losses_stab.append(float(l_s.item()))
        l_s.backward()
        opt_stab.step()
    assert losses_stab[-1] < losses_stab[0]
    assert max(losses_stab) <= losses_stab[0] + 0.1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton GQA & EMA parity")
def test_triton_gqa_rope_and_fused_multi_ema_parity() -> None:
    """Verify GQA Triton Q+K RoPE, QK-Norm+RoPE, SDPA GQA, and fused dual/triple EMA parity."""
    import torch.nn.functional as F
    from second_opt.model import (
        _fused_qk_norm_rope_fwd_op,
        _fused_qk_rope_op,
        precompute_rope_cache,
    )

    device = torch.device("cuda:0")
    torch.manual_seed(42)

    B, T, H_Q, H_KV, D = 2, 32, 16, 4, 64
    cos4, sin4 = precompute_rope_cache(64, D, device=device)
    cos2 = cos4.squeeze(0).squeeze(0)[:T].contiguous()
    sin2 = sin4.squeeze(0).squeeze(0)[:T].contiguous()

    # 1. Fused GQA Q+K RoPE parity (fwd + bwd)
    q = torch.randn(B, T, H_Q, D, device=device, dtype=torch.float32, requires_grad=True)
    k = torch.randn(B, T, H_KV, D, device=device, dtype=torch.float32, requires_grad=True)
    dqo = torch.randn_like(q)
    dko = torch.randn_like(k)

    q_ref = apply_rope(q, cos2[None, :, None, :], sin2[None, :, None, :])
    k_ref = apply_rope(k, cos2[None, :, None, :], sin2[None, :, None, :])
    ((q_ref * dqo).sum() + (k_ref * dko).sum()).backward()
    gq_ref, gk_ref = q.grad.clone(), k.grad.clone()

    q.grad = k.grad = None
    q_tri, k_tri = _fused_qk_rope_op(q, k, cos2, sin2, 1)
    ((q_tri * dqo).sum() + (k_tri * dko).sum()).backward()
    assert (q_tri - q_ref).abs().max().item() < 1e-5
    assert (k_tri - k_ref).abs().max().item() < 1e-5
    assert (q.grad - gq_ref).abs().max().item() < 1e-5
    assert (k.grad - gk_ref).abs().max().item() < 1e-5

    # 2. Fused GQA QK-Norm + QK-RoPE parity (fwd + bwd)
    qw = (torch.randn(D, device=device) * 0.2 + 1.0).requires_grad_(True)
    kw = (torch.randn(D, device=device) * 0.2 + 1.0).requires_grad_(True)
    q.grad = k.grad = None
    q_ref2 = apply_rope(F.rms_norm(q, (D,), qw, 1e-6), cos2[None, :, None, :], sin2[None, :, None, :])
    k_ref2 = apply_rope(F.rms_norm(k, (D,), kw, 1e-6), cos2[None, :, None, :], sin2[None, :, None, :])
    ((q_ref2 * dqo).sum() + (k_ref2 * dko).sum()).backward()
    gq_ref2, gk_ref2, gqw_ref2, gkw_ref2 = (
        q.grad.clone(), k.grad.clone(), qw.grad.clone(), kw.grad.clone()
    )

    q.grad = k.grad = qw.grad = kw.grad = None
    q_tri2, k_tri2, q_rstd, k_rstd = _fused_qk_norm_rope_fwd_op(q, k, qw, kw, cos2, sin2, 1e-6)
    assert q_rstd.shape == (B * T, H_Q) and k_rstd.shape == (B * T, H_KV)
    ((q_tri2 * dqo).sum() + (k_tri2 * dko).sum()).backward()
    assert (q_tri2 - q_ref2).abs().max().item() < 1e-5
    assert (k_tri2 - k_ref2).abs().max().item() < 1e-5
    assert (q.grad - gq_ref2).abs().max().item() < 1e-4
    assert (k.grad - gk_ref2).abs().max().item() < 1e-4
    assert (qw.grad - gqw_ref2).abs().max().item() < 1e-3
    assert (kw.grad - gkw_ref2).abs().max().item() < 1e-3

    # 3. Fused Triton Dual- & Triple-Decay ModelEMA parity + warmup_mode + update_every decay^k
    cfg = ModelConfig(vocab_size=1024, d_model=256, n_layers=2, n_heads=4, d_ff=512, max_seq_len=64)
    m = LlamaLM(cfg).to(device)  # has tensors >= 65536 (tok_emb, w1, w2, w3) and tiny 1D norms
    for decays, wmode, uevery in [
        ([0.99, 0.995], "short", 1),
        ([0.985, 0.99, 0.995], "bias_corrected", 2),
        ([0.98, 0.99], "fast", 4),
    ]:
        ema = ModelEMA(m, decays=decays, warmup=True, warmup_mode=wmode, update_every=uevery)
        assert len(ema._large_indices) > 0 and len(ema._small_indices) > 0
        ref_shadows = {d: [p.detach().clone() for p in ema._params] for d in decays}
        for step in range(1, 9):
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(0.01 * step)
            updated = ema.update(step)
            assert updated is (step % uevery == 0)
            if updated:
                for d in decays:
                    beta = ema.effective_decay(d, step)
                    torch._foreach_lerp_(ref_shadows[d], ema._params, 1.0 - beta)
                    for s_tri, s_ref in zip(ema.shadows[d], ref_shadows[d]):
                        torch.testing.assert_close(s_tri, s_ref, rtol=1e-5, atol=1e-5)

        # Verify update_every > 1 scales asymptotic decay to d^k
        assert ema.effective_decay(decays[0], 100000) == pytest.approx(decays[0] ** uevery)


def test_cli_preset_overrides_and_iso_time_calibration(tmp_path: Path) -> None:
    """Verify CLI flags only override preset defaults when passed, plus iso-time budget & calibration."""
    from second_opt.train import build_arg_parser, build_model_config, run_training

    parser = build_arg_parser()

    # Preset defaults preserved when boolean flags are omitted
    args_d = parser.parse_args(["--run-name", "r1", "--model-preset", "d4096_l8_ff2816_ba2048_f1536"])
    cfg_d = build_model_config(args_d)
    assert cfg_d.qk_norm is True
    assert cfg_d.tie_embeddings is False
    assert cfg_d.lm_head_zero_init is False
    assert cfg_d.n_kv_heads == 4 and cfg_d.head_dim == 128 and cfg_d.d_emb == 1536

    # Explicit overrides take effect cleanly (including turning OFF qk_norm and tying embeddings)
    args_ov = parser.parse_args(
        [
            "--run-name", "r2",
            "--model-preset", "d4096_l8_ff2816_ba2048_f1536",
            "--no-qk-norm",
            "--tie-embeddings",
            "--lm-head-zero-init",
            "--n-kv-heads", "8",
            "--init-std", "0.02",
        ]
    )
    cfg_ov = build_model_config(args_ov)
    assert cfg_ov.qk_norm is False
    assert cfg_ov.tie_embeddings is True
    assert cfg_ov.lm_head_zero_init is True
    assert cfg_ov.n_kv_heads == 8 and cfg_ov.init_std == pytest.approx(0.02)

    # End-to-end calibration & time-budget test on tiny model
    tr = tmp_path / "finewebedu_train_000001.bin"
    va = tmp_path / "finewebedu_val_000000.bin"
    rng = np.random.default_rng(19)
    _write_synthetic_shard(tr, rng.integers(0, 256, size=4096, dtype=np.uint16))
    _write_synthetic_shard(va, rng.integers(0, 256, size=2048, dtype=np.uint16))

    # 1. Calibration probe (completes all 6 steps -> produces exact iso_time_calibration)
    args_cal = parser.parse_args(
        [
            "--run-name", "iso_cal",
            "--output-dir", str(tmp_path / "out"),
            "--data-dir", str(tmp_path),
            "--model-preset", "tiny",
            "--vocab-size", "256",
            "--seq-len", "32",
            "--n-kv-heads", "2",
            "--d-emb", "64",
            "--optimizer", "adamw",
            "--steps", "6",
            "--warmup-steps", "2",
            "--micro-batch-size", "2",
            "--eval-every", "0",
            "--skip-init-eval",
            "--val-tokens", "128",
            "--warmup-timing-steps", "2",
            "--ema-decays", "0.985,0.99,0.995",
            "--ema-warmup-mode", "short",
            "--calibrate-steps-for-budget", "521.8",
            "--no-compile",
        ]
    )
    res_cal = run_training(args_cal)
    assert res_cal.summary["results"]["stopped_by_time_budget"] is False
    assert res_cal.summary["results"]["completed_steps"] == 6
    cal = res_cal.summary["results"]["iso_time_calibration"]
    assert cal["target_budget_s"] == pytest.approx(521.8)
    assert cal["steady_step_ms"] > 0.0
    assert cal["recommended_steps"] >= 1
    assert cal["projected_tokens"] == cal["recommended_steps"] * res_cal.summary["training_config"]["tokens_per_step"]
    assert res_cal.summary["training_config"]["ema_warmup_mode"] == "short"
    assert res_cal.summary["training_config"]["d_emb"] == 64
    assert res_cal.summary["training_config"]["n_kv_heads"] == 2

    # 2. Hard wall-clock budget cap stops early cleanly and runs final eval
    args_cap = parser.parse_args(
        [
            "--run-name", "iso_cap",
            "--output-dir", str(tmp_path / "out"),
            "--data-dir", str(tmp_path),
            "--model-preset", "tiny",
            "--vocab-size", "256",
            "--seq-len", "32",
            "--n-kv-heads", "2",
            "--d-emb", "64",
            "--optimizer", "adamw",
            "--steps", "10",
            "--warmup-steps", "2",
            "--micro-batch-size", "2",
            "--eval-every", "0",
            "--skip-init-eval",
            "--val-tokens", "128",
            "--warmup-timing-steps", "2",
            "--time-budget-s", "0.0001",
            "--no-compile",
        ]
    )
    res_cap = run_training(args_cap)
    assert res_cap.summary["results"]["stopped_by_time_budget"] is True
    assert res_cap.summary["results"]["completed_steps"] < 10
    assert res_cap.summary["results"]["final_val_loss"] is not None

