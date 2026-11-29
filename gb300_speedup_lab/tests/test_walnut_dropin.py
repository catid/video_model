"""End-to-end `train_vos.py` lifecycle & 1-call `walnut` drop-in verification suite.

Run on GB300 GPU 1 via:
    source /home/catid/video_model/gb300_speedup_lab/infra/env.sh
    /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh \
        "$GB300_PYTHON" -m pytest -v /home/catid/video_model/gb300_speedup_lab/tests/test_walnut_dropin.py
"""

from __future__ import annotations

import gc
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.walnut_dropin import (
    DEFAULT_TRAIN_MANIFEST,
    DEFAULT_VAL_MANIFEST,
    WALNUT_PRESETS,
    apply_walnut_pre_opt_stack,
    apply_walnut_speedup_stack,
    build_walnut_training_stack,
    dynamo_compile_count,
    ema_or_swa_eval_context,
    evaluate_val_batches_eager,
    load_stratified_val_batches,
    resize_vos_batch_hw,
    resolve_preset_features,
    run_full_lifecycle_verification,
    set_cooldown_bf16,
)
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import apply_annealed_loss_scalars, run_train_step

CUDA_AVAILABLE = torch.cuda.is_available()
HAS_STAGED_DATA = Path(DEFAULT_TRAIN_MANIFEST).is_file() and Path(DEFAULT_VAL_MANIFEST).is_file()

requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA GB300 GPU 1")
requires_staged_data = pytest.mark.skipif(
    not (CUDA_AVAILABLE and HAS_STAGED_DATA),
    reason="Requires CUDA GB300 + staged /dev/shm/gb300_vos/manifests/*.json",
)


# =============================================================================
# 1. CPU Unit Tests (Presets, Safety Guards, Uniform EMA/SWA Context)
# =============================================================================


def test_presets_resolve_and_validate() -> None:
    for name in ("baseline", "s6_lossless", "s6_lossless_k1", "s6_lossless_swa", "s6_rmsnorm2d", "a2_nvfp4", "a5_tier2_swa"):
        assert name in WALNUT_PRESETS
        feats = resolve_preset_features(preset=name)
        assert isinstance(feats, list)
    assert resolve_preset_features("baseline") == []
    assert "opt_wave2" in resolve_preset_features("s6_lossless")
    assert "nvfp4_mlp" in resolve_preset_features("a2_nvfp4")
    assert "late_tail_swa" in resolve_preset_features("a5_tier2_swa")

    with pytest.raises(ValueError, match="Unknown walnut preset"):
        resolve_preset_features(preset="nonexistent_preset")


def test_guard_blocks_pre_opt_mutation_after_optimizer_created() -> None:
    tiny = nn.Sequential(nn.Linear(8, 8))
    opt = torch.optim.SGD(tiny.parameters(), lr=1e-2)
    with pytest.raises(ValueError, match="mutate nn.Parameters"):
        apply_walnut_speedup_stack(tiny, optimizer=opt, preset="a2_nvfp4")


def test_ema_or_swa_eval_context_handles_none_and_late_tail_swa() -> None:
    from gb300_speedup_lab.opt_ema.opt_wave2 import LateTailSWA

    with ema_or_swa_eval_context(None) as swapped:
        assert swapped is False

    m = nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        m.weight.fill_(1.0)
    swa = LateTailSWA(m, start_step=2, dtype=torch.float32, use_stochastic_rounding=False)
    assert swa.update(1) is False
    with ema_or_swa_eval_context(swa) as swapped:
        assert swapped is False

    assert swa.update(2) is True
    with torch.no_grad():
        m.weight.fill_(3.0)
    assert swa.update(3) is True  # SWA mean = 2.0, live = 3.0

    with ema_or_swa_eval_context(swa) as swapped:
        assert swapped is True
        assert torch.allclose(m.weight, torch.full_like(m.weight, 2.0))
    # Bit-exact live restore on exit
    assert torch.equal(m.weight, torch.full_like(m.weight, 3.0))


# =============================================================================
# 2. GB300 Real-Data Full `train_vos.py` Lifecycle Verification
# =============================================================================


@requires_staged_data
def test_s6_lossless_full_lifecycle_real_data() -> None:
    """Verify full S6 lossless lifecycle on real `/dev/shm/gb300_vos` clips:
    384^2 -> 512^2 ProgRes, annealed scalars, variable-aspect eval_eager_guard (0 cache growth,
    0 eval/post-val recompiles), Step-90% BF16 cooldown (0 recompiles), and ShardedEMA swap_in restore.
    """
    torch.cuda.empty_cache()
    gc.collect()

    rep = run_full_lifecycle_verification(
        preset="s6_lossless",
        batch_size=4,
        stage1_steps=4,
        stage2_pre_eval_steps=4,
        stage2_post_eval_steps=2,
        cooldown_steps=3,
        seed=42,
    )
    assert rep["all_finite"] is True
    assert rep["stage1_steady_recompiles"] == 0
    assert rep["stage2_steady_recompiles"] == 0
    assert rep["val_cache_delta"] == 0
    assert rep["val_eval_recompiles"] == 0
    assert rep["post_val_recompiles"] == 0
    assert rep["cooldown_info"]["fp8_toggled"] == 48
    assert rep["cooldown_recompiles"] == 0
    assert rep["ema_changed_weights"] is True
    assert rep["ema_max_restore_diff"] == 0.0
    assert rep["ema_val_cache_delta"] == 0
    assert 0.0 <= rep["val_jf"] <= 1.0


@requires_staged_data
def test_a2_nvfp4_cooldown_and_zero_recompiles_real_data() -> None:
    """Verify A2 (`S6 + RMSNorm2D + NVFP4 blocks[0..6]`) activates NVFP4 at 512^2 (M=32800 >= 20000),
    toggles BOTH MXFP8 (48 layers) & NVFP4 (7 blocks) to pure BF16 with ZERO Dynamo recompiles,
    and executes variable-aspect eval_eager_guard cleanly.
    """
    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches
    from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import NVFP4ReLU2MLP
    from second_opt.vos.fp8_linear import FP8Linear

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")

    batches_512 = _build_real_batches(
        DEFAULT_TRAIN_MANIFEST, n_batches=2, batch_size=4, img_size=512, device=dev, seed=7
    )
    val_512, val_ds_names, _ = load_stratified_val_batches(
        DEFAULT_VAL_MANIFEST, n_batches=2, batch_size=4, device=dev
    )
    var_val = [val_512[0], resize_vos_batch_hw(val_512[1], 384, 512)]

    handle = build_walnut_training_stack(
        preset="a2_nvfp4",
        img_size=512,
        t_len=8,
        device=dev,
        seed=42,
        ema_mode="late_tail_swa",
        swa_start_step=5,
    )

    nvfp4_mods = [m for m in handle.raw_model.modules() if isinstance(m, NVFP4ReLU2MLP)]
    assert len(nvfp4_mods) == 7
    assert all(m.nvfp4_active for m in nvfp4_mods)

    # Steps 1..4 in NVFP4 + MXFP8 (SWA still lazy -> 0 B shadows!)
    for s in range(1, 5):
        sc = apply_annealed_loss_scalars(handle.criterion, float(s) / 10.0)
        lv = run_train_step(
            handle, batches_512[s % len(batches_512)], step=s, lr_scale=1.0, corr_aux_weight=sc["corr_aux_weight"]
        )
        assert math.isfinite(lv)
    assert handle.ema.shadows is None  # Lazy LateTailSWA allocates 0 B before start_step!

    c_before_eval = dynamo_compile_count()
    v_res = evaluate_val_batches_eager(handle, var_val, val_ds_names, check_cache_zero_growth=True)
    assert v_res["cache_delta"] == 0
    assert v_res["eval_recompiles"] == 0
    assert dynamo_compile_count() == c_before_eval

    # Cooldown: toggle BOTH FP8 & NVFP4 -> BF16 cleanly with ZERO recompiles!
    c_before_cd = dynamo_compile_count()
    cd = handle.set_cooldown_bf16(enabled=False, flush_okls=True)
    assert cd["fp8_toggled"] == 48
    assert cd["nvfp4_toggled"] == 7
    assert all(not m.nvfp4_active for m in nvfp4_mods)
    assert all(not m.fp8_enabled for m in handle.raw_model.modules() if isinstance(m, FP8Linear))

    # Steps 5..7 in pure BF16 + LateTailSWA active!
    for s in range(5, 8):
        sc = apply_annealed_loss_scalars(handle.criterion, 0.90 + 0.03 * (s - 5))
        lv = run_train_step(
            handle, batches_512[s % len(batches_512)], step=s, lr_scale=0.3, corr_aux_weight=sc["corr_aux_weight"]
        )
        assert math.isfinite(lv)
    assert dynamo_compile_count() == c_before_cd
    assert handle.ema.is_active is True
    assert handle.ema.n_avg == 3

    # Verify bit-exact live weight restore after LateTailSWA swap_in -> eval -> swap_out
    live_snap = [p.detach().clone() for p in handle.raw_model.parameters()]
    swa_v = evaluate_val_batches_eager(
        handle, val_512[:1], val_ds_names, use_ema_or_swa=True, check_cache_zero_growth=True
    )
    assert swa_v["swapped_ema_or_swa"] is True
    assert swa_v["cache_delta"] == 0
    for p, orig in zip(handle.raw_model.parameters(), live_snap):
        assert torch.equal(p.detach(), orig)


@requires_staged_data
def test_one_call_dropin_on_existing_train_vos_objects() -> None:
    """Verify literal 1-line `apply_walnut_speedup_stack(...)` on vanilla `train_vos.py`-style objects."""
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import build_vos_model, partition_vos_model
    from second_opt.vos.train_vos import (
        GPUZClip,
        PowerModelEMA,
        create_vos_optimizer,
        parse_power_ema_sigmas,
    )

    from gb300_speedup_lab.benchmarks.bench_corrgdn2 import _build_real_batches
    from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import GEN6C_OPT_KWARGS

    torch.cuda.empty_cache()
    gc.collect()
    dev = torch.device("cuda")

    # Vanilla `train_vos.py` setup
    raw_model = build_vos_model(
        "corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="triton", fov_norm_rope=True
    ).to(dev)
    convert_vos_trunk_to_fp8(
        raw_model,
        FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn", fp8_eval=False),
    )
    partition = partition_vos_model(raw_model)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    raw_model.enable_channels_last_conv()
    optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.0009,
        weight_decay=0.015,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(GEN6C_OPT_KWARGS),
    )
    criterion = VOSLoss(loss_version="v2", aux_weight=0.35, lovasz_weight=0.45, corr_aux_weight=0.10)
    zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
    ema = PowerModelEMA(raw_model, parse_power_ema_sigmas("0.025,0.060,0.105"), update_every=1)

    orig_param_ids = [id(p) for p in raw_model.parameters()]

    # Single-call drop-in upgrade to S6 full lossless!
    handle = apply_walnut_speedup_stack(
        raw_model,
        criterion=criterion,
        optimizer=optimizer,
        zclip=zclip,
        ema=ema,
        partition=partition,
        sharding=sharding,
        preset="s6_lossless",
    )
    assert [id(p) for p in handle.raw_model.parameters()] == orig_param_ids
    assert isinstance(handle.zclip, FusedGPUZClip)
    assert isinstance(handle.ema, ShardedPowerModelEMA)
    assert handle.ema.update_every == 4

    batches = _build_real_batches(
        DEFAULT_TRAIN_MANIFEST, n_batches=1, batch_size=4, img_size=512, device=dev, seed=11
    )
    for step in range(1, 4):
        lv = run_train_step(handle, batches[0], step=step, lr_scale=1.0)
        assert math.isfinite(lv)


@requires_cuda
def test_mock_8gpu_pipelined_bf16_allgather_dropin() -> None:
    """Verify 8-GPU `SplitPhaseShardingPlan` + `PipelinedHybridOptimizer` + `ShardedPowerModelEMA`
    + `opt_wave2` via `apply_walnut_speedup_stack(..., enable_pipelined_allgather=True)` on mock 8-rank setup.
    """
    from second_opt.distributed import build_sharding_plan
    from second_opt.model import MatrixParamSpec, ParameterPartition
    from second_opt.vos.train_vos import GPUZClip, create_vos_optimizer

    from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import (
        MockCollectiveAllGather,
        PipelinedHybridOptimizer,
        SplitPhaseShardingPlan,
    )

    torch.cuda.empty_cache()
    dev = torch.device("cuda")
    world_size = 8

    class _MiniHybridVOS(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "attn_q": nn.Linear(128, 128, bias=False),
                            "attn_o": nn.Linear(128, 128, bias=False),
                            "mlp_w1": nn.Linear(128, 256, bias=False),
                            "mlp_w2": nn.Linear(256, 128, bias=False),
                        }
                    )
                    for _ in range(4)
                ]
            )
            self.stem_conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
            self.norm = nn.LayerNorm(128)

    torch.manual_seed(123)
    base_state = _MiniHybridVOS().state_dict()
    mock_comm = MockCollectiveAllGather(world_size=world_size)

    handles = []
    for r in range(world_size):
        m = _MiniHybridVOS().to(dev)
        m.load_state_dict({k: v.to(dev) for k, v in base_state.items()})
        mat_specs = []
        emb_params = []
        norm_params = []
        for name, p in m.named_parameters():
            if name.startswith("blocks.") and p.ndim == 2 and min(p.shape) >= 128:
                parts = name.split(".")
                layer_idx = int(parts[1])
                role = parts[-2]
                mat_specs.append(MatrixParamSpec(name=name, param=p, layer_idx=layer_idx, role=role))
            elif p.ndim <= 1 or "norm" in name or name.endswith(".bias"):
                norm_params.append((name, p))
            else:
                emb_params.append((name, p))
        part = ParameterPartition(
            matrix_params=mat_specs,
            embedding_params=emb_params,
            norm_params=norm_params,
        )
        sharding = build_sharding_plan(part.matrix_params, rank=r, world_size=world_size)
        opt = create_vos_optimizer(
            name="hyb_norokls_normuon_v3",
            partition=part,
            sharding=sharding,
            lr=0.02,
            aux_lr=1e-3,
            weight_decay=0.01,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=True,
            kwargs={"mlp_lr": 0.01, "mlp_wd": 0.01, "sketch_seed": 42},
        )
        zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)
        h = apply_walnut_speedup_stack(
            m,
            optimizer=opt,
            zclip=zclip,
            partition=part,
            sharding=sharding,
            preset=None,
            features=["dual_stream_cg_opt", "opt_wave2", "fused_zclip", "batched_sharded_ema", "ema_k4"],
            enable_pipelined_allgather=True,
            comm_dtype=torch.bfloat16,
            all_gather_op=mock_comm.make_rank_op(r),
            fp8_enabled=False,
            channels_last_2d=False,
        )
        assert isinstance(h.sharding, SplitPhaseShardingPlan)
        assert isinstance(h.optimizer, PipelinedHybridOptimizer)
        assert h.ema.is_sharded is True
        handles.append(h)

    # Inject identical deterministic gradients across all 8 ranks and run 2 SPMD lockstep steps
    gen = torch.Generator(device=dev).manual_seed(999)
    for step in range(1, 3):
        grads_step = [
            torch.randn(p.shape, device=dev, dtype=p.dtype, generator=gen) * 0.05
            for p in handles[0].raw_model.parameters()
        ]
        for h in handles:
            for p, g in zip(h.raw_model.parameters(), grads_step):
                p.grad = g.clone()
            h.zclip.clip(h.raw_model.parameters())

        # Phase 1: MLP step + BF16 MLP all_gather across all 8 ranks
        mlp_handles = []
        for h in handles:
            mlp_opt = h.optimizer.matrix_opt.mlp_opt
            mlp_opt.step()
            mlp_handles.append(
                h.sharding.sync_mlp_async(
                    comm_dtype=torch.bfloat16,
                    already_packed=bool(getattr(mlp_opt, "_last_step_packed_sendbuf", False)),
                )
            )

        # Phase 2: Attn step + BF16 Attn all_gather across all 8 ranks
        attn_handles = []
        for h in handles:
            attn_opt = h.optimizer.matrix_opt.attn_opt
            attn_opt.step()
            attn_handles.append(
                h.sharding.sync_attn_async(
                    comm_dtype=torch.bfloat16,
                    already_packed=bool(getattr(attn_opt, "_last_step_packed_sendbuf", False)),
                )
            )

        # Phase 3: aux_opt + MLP wait + ShardedEMA overlap + Attn wait
        for h, mh, ah in zip(handles, mlp_handles, attn_handles):
            if h.optimizer.aux_opt is not None:
                h.optimizer.aux_opt.step()
            mh.wait()
            h.ema.update(step)
            ah.wait()
        torch.cuda.synchronize(dev)

    # Exact 0-ULP BF16 bitwise parity across ALL 8 ranks (and 2.0x BF16 wire savings!)
    ref_params = list(handles[0].raw_model.parameters())
    for r in range(1, world_size):
        for p0, pr in zip(ref_params, handles[r].raw_model.parameters()):
            assert torch.equal(p0.detach().to(torch.bfloat16), pr.detach().to(torch.bfloat16))
    assert mock_comm.call_count >= 4  # 2 steps x (MLP + Attn split-phase all_gather!)


@requires_staged_data
def test_a5_tier2_swa_dropin_smoke_real_data() -> None:
    """Verify `a5_tier2_swa` (`preset_2h4g2a + rmsnorm2d + asymkv + pixelshuffle4x + nvfp4 + opt_wave2 + LateTailSWA`)
    runs finite 384^2 -> 512^2 + BF16 cooldown (0 recompiles) + LateTailSWA swap_in/out on real clips.
    """
    torch.cuda.empty_cache()
    gc.collect()

    rep = run_full_lifecycle_verification(
        preset="a5_tier2_swa",
        batch_size=4,
        stage1_steps=3,
        stage2_pre_eval_steps=3,
        stage2_post_eval_steps=2,
        cooldown_steps=3,
        swa_start_step=9,
        seed=42,
    )
    assert rep["all_finite"] is True
    assert rep["stage2_steady_recompiles"] == 0
    assert rep["val_cache_delta"] == 0
    assert rep["val_eval_recompiles"] == 0
    assert rep["post_val_recompiles"] == 0
    assert rep["cooldown_info"]["nvfp4_toggled"] == 7
    assert rep["cooldown_recompiles"] == 0
    assert rep["ema_changed_weights"] is True
    assert rep["ema_max_restore_diff"] == 0.0
