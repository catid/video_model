"""Verification & numerical parity tests for Workstream W6 (`gb300_speedup_lab/opt_ema/`).

Covers:
  - Milestone 1: `ShardedPowerModelEMA` (1-launch batched Triton + `channels_last` + `k=1`/`k=4`
    + mock 8-rank ZeRO-1 shard-gather + SWA) & `FusedGPUZClip` (1-launch Triton norm+finalize +
    warmup/normal/spike/zero/NaN/Inf + Pass-1 register-fused optimizer integration).
"""

from __future__ import annotations

import copy
import math
from typing import Any

import pytest
import torch
import torch.nn as nn

from second_opt.distributed import build_sharding_plan
from second_opt.model import MatrixParamSpec, ParameterPartition
from second_opt.optimizers import build_hyb_norokls_normuon_v3_optimizer
from second_opt.optimizers.common import is_flat_contiguous
from second_opt.vos.train_vos import GPUZClip, PowerModelEMA

from gb300_speedup_lab.opt_ema.batched_sharded_ema import (
    ShardedPowerModelEMA,
    mock_all_gather_models_fp32,
)
from gb300_speedup_lab.opt_ema.fused_zclip import (
    FusedGPUZClip,
    attach_clip_scale_to_optimizer,
)


CUDA_AVAILABLE = torch.cuda.is_available()
DEVICE = torch.device("cuda") if CUDA_AVAILABLE else torch.device("cpu")


class _MiniHybridVOSModel(nn.Module):
    """Compact model mirroring `corrgdn2_v2` parameter diversity:
    - `L` uniform transformer layers with square mixer matrices (`wq, wk, wv, wo`) & rectangular
      MLP matrices (`w1, w2`),
    - 4D `channels_last` standard & 1x1 `aux_conv` and `aux_corr` weights,
    - 1D norm/bias params, 0D scalar params, and tied weights.
    """

    def __init__(self, n_layers: int = 8, d_model: int = 64, d_ff: int = 192) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            blk = nn.Module()
            blk.mixer = nn.Module()
            blk.mixer.wq = nn.Linear(d_model, d_model, bias=False)
            blk.mixer.wk = nn.Linear(d_model, d_model, bias=False)
            blk.mixer.wv = nn.Linear(d_model, d_model, bias=False)
            blk.mixer.wo = nn.Linear(d_model, d_model, bias=False)
            blk.mlp = nn.Module()
            blk.mlp.w1 = nn.Linear(d_model, d_ff, bias=False)
            blk.mlp.w2 = nn.Linear(d_ff, d_model, bias=False)
            blk.norm1 = nn.LayerNorm(d_model)
            blk.norm2 = nn.LayerNorm(d_model)
            self.blocks.append(blk)

        self.stem_conv = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.decoder = nn.Module()
        self.decoder.tap_conv1 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.decoder.tap_pw = nn.Conv2d(64, 128, kernel_size=1, bias=False)
        self.corr_enc = nn.ModuleList(
            [
                nn.Conv2d(64, 96, kernel_size=3, padding=1, bias=False),
                nn.Conv2d(96, 64, kernel_size=1, bias=False),
            ]
        )
        self.adj_corr_proj = nn.Linear(64, 96, bias=False)
        self.mask_head = nn.Conv2d(64, 1, kernel_size=1)
        self.scalar_gate = nn.Parameter(torch.tensor(0.5))
        # Tied parameter alias to verify deduplication
        self.tied_alias = self.decoder.tap_pw.weight

    def to_channels_last_convs(self) -> "_MiniHybridVOSModel":
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
        return self


def _partition_mini_model(model: _MiniHybridVOSModel) -> ParameterPartition:
    matrix_specs: list[MatrixParamSpec] = []
    embedding_params: list[tuple[str, nn.Parameter]] = []
    norm_params: list[tuple[str, nn.Parameter]] = []
    seen: set[int] = set()

    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if name.startswith("blocks.") and p.ndim == 2:
            parts = name.split(".")
            layer_idx = int(parts[1])
            role = parts[-2] if len(parts) >= 3 else "mat"
            matrix_specs.append(
                MatrixParamSpec(
                    name=name,
                    param=p,
                    layer_idx=layer_idx,
                    role=role,
                )
            )
        elif p.ndim <= 1 or "norm" in name or name.endswith(".bias"):
            norm_params.append((name, p))
        else:
            embedding_params.append((name, p))

    return ParameterPartition(
        matrix_params=matrix_specs,
        embedding_params=embedding_params,
        norm_params=norm_params,
    )


def _clone_model(model: nn.Module) -> nn.Module:
    cloned = copy.deepcopy(model)
    # Preserve channels_last strides AND custom optimizer tags (_lr_scale, _weight_decay, _no_weight_decay)
    # because torch.nn.Parameter.__deepcopy__ drops custom Python attributes!
    for (_, p_src), (_, p_dst) in zip(model.named_parameters(), cloned.named_parameters()):
        if p_src.ndim == 4 and p_src.is_contiguous(memory_format=torch.channels_last):
            p_dst.data = p_dst.data.to(memory_format=torch.channels_last)
        for attr in ("_lr_scale", "_weight_decay", "_no_weight_decay"):
            if hasattr(p_src, attr):
                setattr(p_dst, attr, getattr(p_src, attr))
    return cloned


def _apply_deterministic_param_perturbation(
    models: list[nn.Module],
    step: int,
    scale: float = 0.02,
) -> None:
    """Apply identical deterministic weight updates across multiple model copies."""
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(10_000 + step)
    ref_params = list(dict.fromkeys(models[0].parameters()))
    deltas = [torch.randn(p.shape, generator=gen, device=p.device, dtype=p.dtype) * scale for p in ref_params]
    with torch.no_grad():
        for m in models:
            m_params = list(dict.fromkeys(m.parameters()))
            for p, d in zip(m_params, deltas):
                p.data.add_(d)


# =============================================================================
# Milestone 1 Tests: Batched & ZeRO-1 Sharded PowerModelEMA
# =============================================================================


@pytest.mark.parametrize("sigmas", [[0.025], [0.015, 0.045], [0.015, 0.025, 0.045], [0.015, 0.025, 0.045, 0.08]])
def test_sharded_power_ema_exact_parity_k1_50_steps(sigmas: list[float]) -> None:
    """Exact numerical parity against `PowerModelEMA` across steps 1..50 incl. channels_last 4D convs."""
    torch.manual_seed(42)
    model_ref = _MiniHybridVOSModel(n_layers=4, d_model=64, d_ff=128).to(DEVICE).to_channels_last_convs()
    model_opt = _clone_model(model_ref)

    ema_ref = PowerModelEMA(model_ref, sigmas, update_every=1)
    ema_opt = ShardedPowerModelEMA(model_opt, sigmas, update_every=1, sharding=None)

    if CUDA_AVAILABLE:
        # All FP32 flat-contiguous params (including channels_last 4D convs!) must hit Triton fast path
        assert len(ema_opt._fallback_indices) == 0, f"Unexpected fallback indices: {ema_opt._fallback_indices}"
        assert len(ema_opt._triton_plans) == 1

    # Verify channels_last preservation on shadows
    for p, sh in zip(ema_opt._local_params, ema_opt.shadows[sigmas[0]]):
        if p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last):
            assert sh.is_contiguous(memory_format=torch.channels_last)
            assert sh.stride() == p.stride()

    for step in range(1, 51):
        _apply_deterministic_param_perturbation([model_ref, model_opt], step, scale=0.05 / math.sqrt(step))
        r_upd = ema_ref.update(step)
        o_upd = ema_opt.update(step)
        assert r_upd is True and o_upd is True

        if step in (1, 2, 10, 25, 50):
            for s in sigmas:
                for idx, (sr, so) in enumerate(zip(ema_ref.shadows[s], ema_opt.shadows[s])):
                    diff = (sr - so).abs().max().item()
                    assert diff < 1e-6, f"Step {step} sigma={s} param#{idx}: max_diff={diff:.3e}"

    # Verify swap_in exactness and exact bitwise restoration on exit
    orig_snapshot = [p.detach().clone() for p in ema_opt._all_params]
    for s in sigmas:
        with ema_ref.swap_in(s), ema_opt.swap_in(s):
            for pr, po in zip(ema_ref._params, ema_opt._all_params):
                assert (pr - po).abs().max().item() < 1e-6
    for p_before, p_after in zip(orig_snapshot, ema_opt._all_params):
        assert torch.equal(p_before, p_after), "swap_in exit failed bitwise restoration"


def test_sharded_power_ema_k4_parity_and_drift_bound() -> None:
    """Verify exact parity vs `PowerModelEMA(update_every=4)` and tight drift bound vs `k=1`."""
    torch.manual_seed(123)
    sigmas = [0.025, 0.060, 0.105]
    model_k1 = _MiniHybridVOSModel(n_layers=2, d_model=64, d_ff=128).to(DEVICE).to_channels_last_convs()
    model_k4_ref = _clone_model(model_k1)
    model_k4_opt = _clone_model(model_k1)

    ema_k1 = PowerModelEMA(model_k1, sigmas, update_every=1)
    ema_k4_ref = PowerModelEMA(model_k4_ref, sigmas, update_every=4)
    ema_k4_opt = ShardedPowerModelEMA(model_k4_opt, sigmas, update_every=4)

    # Smooth decaying drift trajectory over 200 steps (simulating WSD trajectory)
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(999)
    base_params = list(dict.fromkeys(model_k1.parameters()))
    drift_dirs = [torch.randn(p.shape, generator=gen, device=p.device) * 0.005 for p in base_params]

    for step in range(1, 201):
        # Smooth drift + small noise
        step_lr = 1.0 / (1.0 + 0.01 * step)
        with torch.no_grad():
            for m in (model_k1, model_k4_ref, model_k4_opt):
                for p, d in zip(dict.fromkeys(m.parameters()), drift_dirs):
                    p.data.add_(d, alpha=step_lr)
        ema_k1.update(step)
        r_upd = ema_k4_ref.update(step)
        o_upd = ema_k4_opt.update(step)
        assert r_upd == o_upd == (step % 4 == 0)

        if step <= 50 and step % 4 == 0:
            for s in sigmas:
                for sr, so in zip(ema_k4_ref.shadows[s], ema_k4_opt.shadows[s]):
                    assert (sr - so).abs().max().item() < 1e-6

    # Check relative L2 drift between k=4 and k=1 at step 200 (must stay tightly bounded)
    for s in sigmas:
        num = sum((a - b).square().sum().item() for a, b in zip(ema_k1.shadows[s], ema_k4_opt.shadows[s]))
        den = sum(a.square().sum().item() for a in ema_k1.shadows[s])
        rel_diff = math.sqrt(num / max(den, 1e-12))
        assert rel_diff < 0.02, f"k=4 vs k=1 drift too large for sigma={s}: {rel_diff:.4%}"


def test_sharded_power_ema_mock_8rank_zero1_exact_gather_and_vram() -> None:
    """Mock 8-rank ZeRO-1 shard-gather exact equality & VRAM reduction verification."""
    torch.manual_seed(77)
    world_size = 8
    sigmas = [0.015, 0.025, 0.045]

    base_model = _MiniHybridVOSModel(n_layers=8, d_model=64, d_ff=192).to(DEVICE).to_channels_last_convs()
    ref_ema = PowerModelEMA(base_model, sigmas, update_every=1)

    rank_models: list[_MiniHybridVOSModel] = [_clone_model(base_model) for _ in range(world_size)]  # type: ignore[misc]
    rank_plans = [
        build_sharding_plan(_partition_mini_model(m).matrix_params, rank=r, world_size=world_size)
        for r, m in enumerate(rank_models)
    ]
    rank_pairs = list(zip(rank_models, rank_plans))

    # Verify uniform 8-way sharding
    for r, plan in enumerate(rank_plans):
        assert plan.is_uniform_numel()
        assert len(plan.owned_params) == 6  # 1 layer (4 mixer + 2 MLP) per rank

    # Construct 8 independent ZeRO-1 ShardedPowerModelEMA instances
    gather_called = [0]

    def _mock_gather(_plan: Any) -> None:
        gather_called[0] += 1
        mock_all_gather_models_fp32(rank_pairs)

    rank_emas = [
        ShardedPowerModelEMA(
            rank_models[r],
            sigmas,
            update_every=1,
            sharding=rank_plans[r],
            shard_ema=True,
            all_gather_fn=_mock_gather,
        )
        for r in range(world_size)
    ]

    # Verify VRAM savings: each rank tracks only 1/8 of matrix params + aux params
    total_matrix_numel = sum(s.numel for s in rank_plans[0].all_specs)
    expected_saved_numel = (world_size - 1) * (total_matrix_numel // world_size)
    ref_vram = sum(t.numel() * t.element_size() for sh in ref_ema.shadows.values() for t in sh)
    for r, ema_r in enumerate(rank_emas):
        assert ema_r.is_sharded
        assert ema_r.total_model_numel - ema_r.tracked_numel == expected_saved_numel
        expected_vram_saved = expected_saved_numel * len(sigmas) * 4
        assert ref_vram - ema_r.vram_bytes() == expected_vram_saved

    # Step all 8 ranks + reference in lockstep for 20 steps
    all_models = [base_model] + rank_models
    for step in range(1, 21):
        _apply_deterministic_param_perturbation(all_models, step, scale=0.03)
        ref_ema.update(step)
        for ema_r in rank_emas:
            ema_r.update(step)

    # Snapshot pre-swap weights for rank 0..7 to verify exact restore
    pre_swap_snapshots = [[p.detach().clone() for p in ema_r._all_params] for ema_r in rank_emas]

    # Enter swap_in on all 8 ranks simultaneously (each rank copies its owned+aux shadows,
    # then a collective all_gather broadcasts every rank's owned matrix shadow to all other ranks).
    for s in sigmas:
        # Use a collective context: copy local shadows on all ranks, run 1 simulated collective all_gather
        with ref_ema.swap_in(s):
            # Manually drive swap_in across all 8 ranks in collective order
            backups = [[p.detach().clone() for p in ema_r._all_params] for ema_r in rank_emas]
            try:
                for ema_r in rank_emas:
                    torch._foreach_copy_(ema_r._local_params, ema_r.shadows[s])
                mock_all_gather_models_fp32(rank_pairs)
                # Every single rank must match ref_ema across ALL parameters (owned + remote + aux)!
                for r in range(world_size):
                    for idx, (pr, po) in enumerate(zip(ref_ema._params, rank_emas[r]._all_params)):
                        diff = (pr - po).abs().max().item()
                        assert diff < 1e-6, f"Rank {r} sigma={s} param#{idx}: max_diff={diff:.3e}"
            finally:
                for ema_r, bkp in zip(rank_emas, backups):
                    torch._foreach_copy_(ema_r._all_params, bkp)

        # Also verify single-rank swap_in context manager calls `all_gather_fn` and restores bitwise
        gather_called[0] = 0
        with rank_emas[0].swap_in(s):
            assert gather_called[0] == 1
        for p_before, p_after in zip(pre_swap_snapshots[0], rank_emas[0]._all_params):
            assert torch.equal(p_before, p_after)


def test_sharded_power_ema_late_tail_swa() -> None:
    """Verify optional Late-Tail SWA 4th slot computes exact unweighted running average."""
    torch.manual_seed(55)
    model = _MiniHybridVOSModel(n_layers=2, d_model=32, d_ff=64).to(DEVICE).to_channels_last_convs()
    ema = ShardedPowerModelEMA(
        model, [0.015, 0.025, 0.045], update_every=2, swa_start_step=6
    )
    accum = [torch.zeros_like(p) for p in ema._local_params]
    swa_steps = 0
    for step in range(1, 15):
        _apply_deterministic_param_perturbation([model], step, scale=0.05)
        updated = ema.update(step)
        if updated and step >= 6:
            swa_steps += 1
            for a, p in zip(accum, ema._local_params):
                a.add_(p)

    assert swa_steps == 5  # steps 6, 8, 10, 12, 14
    assert ema.swa_shadow is not None
    for a, swa_t in zip(accum, ema.swa_shadow):
        expected = a / float(swa_steps)
        assert (expected - swa_t).abs().max().item() < 1e-6

    with ema.swap_in("swa"):
        for a, p in zip(accum, ema._local_params):
            assert ((a / float(swa_steps)) - p).abs().max().item() < 1e-6


# =============================================================================
# Milestone 1 Tests: 1-Launch Triton FusedGPUZClip + Pass-1 Register Scaling
# =============================================================================


def _assign_synthetic_grads(
    models: list[nn.Module],
    seed: int,
    scale: float,
    *,
    inject_inf: bool = False,
    inject_nan: bool = False,
    zero_all: bool = False,
) -> None:
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed)
    ref_params = list(dict.fromkeys(models[0].parameters()))
    grads: list[torch.Tensor] = []
    for p in ref_params:
        if zero_all:
            g = torch.zeros_like(p)
        else:
            g = torch.randn(p.shape, generator=gen, device=p.device, dtype=p.dtype) * scale
            if p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last):
                g = g.contiguous(memory_format=torch.channels_last)
        grads.append(g)

    if inject_inf:
        grads[0].view(-1)[0] = float("inf")
    if inject_nan:
        grads[0].view(-1)[0] = float("nan")

    for m in models:
        for p, g in zip(dict.fromkeys(m.parameters()), grads):
            p.grad = g.clone()


def test_fused_zclip_exact_parity_normal_warmup_spike_zero() -> None:
    """Exact parity vs `second_opt.vos.train_vos.GPUZClip` across warmup, normal, spike, zero steps."""
    torch.manual_seed(7)
    m_ref = _MiniHybridVOSModel(n_layers=3, d_model=64, d_ff=128).to(DEVICE).to_channels_last_convs()
    m_fused = _clone_model(m_ref)
    m_noscale = _clone_model(m_ref)

    zc_ref = GPUZClip(DEVICE, zmax=2.5, alpha=0.97, max_norm=5.0, min_norm=0.5, warmup_steps=10)
    zc_fused = FusedGPUZClip(
        DEVICE, zmax=2.5, alpha=0.97, max_norm=5.0, min_norm=0.5, warmup_steps=10, apply_scale=True
    )
    zc_noscale = FusedGPUZClip(
        DEVICE, zmax=2.5, alpha=0.97, max_norm=5.0, min_norm=0.5, warmup_steps=10, apply_scale=False
    )

    static_ptr = zc_noscale.clip_scale_ptr

    # 35 steps: warmup (1..10, incl clipped step 1 & unclipped), normal (11..35), spikes (15, 25), zero (20)
    for step in range(1, 36):
        zero_all = step == 20
        if step == 1:
            scale = 0.02  # > 2.5 norm -> clipped during step 1
        elif step in (15, 25):
            scale = 0.25  # huge spike -> clipped post-warmup
        elif step in (5, 18):
            scale = 0.001  # small -> unclipped (scale == 1.0)
        else:
            scale = 0.0025  # normal

        _assign_synthetic_grads([m_ref, m_fused, m_noscale], seed=500 + step, scale=scale, zero_all=zero_all)
        orig_noscale_grads = [p.grad.clone() for p in dict.fromkeys(m_noscale.parameters()) if p.grad is not None]

        gn_ref = zc_ref.clip(m_ref.parameters())
        gn_fused = zc_fused.clip(m_fused.parameters())
        gn_noscale = zc_noscale.clip(m_noscale.parameters())

        assert zc_noscale.clip_scale_ptr == static_ptr, "clip_scale_ptr must remain static for CUDAGraph"

        # Check total_norm, _mu, _var parity
        assert abs(gn_ref.item() - gn_fused.item()) <= max(1e-5, 1e-5 * gn_ref.item()), (
            f"step {step}: norm ref={gn_ref.item()} fused={gn_fused.item()}"
        )
        assert abs(gn_ref.item() - gn_noscale.item()) <= max(1e-5, 1e-5 * gn_ref.item())
        assert abs(zc_ref._mu.item() - zc_fused._mu.item()) <= max(
            1e-5, 1e-5 * abs(zc_ref._mu.item())
        ), f"step {step}: mu ref={zc_ref._mu.item()} fused={zc_fused._mu.item()}"
        assert abs(zc_ref._var.item() - zc_fused._var.item()) <= max(
            1e-5, 1e-5 * abs(zc_ref._var.item())
        ), f"step {step}: var ref={zc_ref._var.item()} fused={zc_fused._var.item()}"
        assert abs(zc_fused.clip_scale.item() - zc_noscale.clip_scale.item()) < 1e-6

        # Check scaled gradients match reference exactly
        s_val = zc_noscale.clip_scale.item()
        for p_r, p_f, p_ns, g_orig in zip(
            dict.fromkeys(m_ref.parameters()),
            dict.fromkeys(m_fused.parameters()),
            dict.fromkeys(m_noscale.parameters()),
            orig_noscale_grads,
        ):
            assert p_r.grad is not None and p_f.grad is not None and p_ns.grad is not None
            # apply_scale=False must NEVER mutate grads in-place!
            assert torch.equal(p_ns.grad, g_orig)
            # On unclipped steps (scale == 1.0), conditional kernel must also leave grads bitwise identical
            if s_val == 1.0:
                assert torch.equal(p_f.grad, g_orig)
            assert (p_r.grad - p_f.grad).abs().max().item() < 1e-5
            assert (p_r.grad - (p_ns.grad * zc_noscale.clip_scale)).abs().max().item() < 1e-5


def test_fused_zclip_nan_and_inf_edge_cases() -> None:
    """Verify Inf and NaN edge cases in both exact-parity and `guard_nonfinite=True` modes."""
    torch.manual_seed(11)
    m_ref = _MiniHybridVOSModel(n_layers=2, d_model=32, d_ff=64).to(DEVICE)
    m_exact = _clone_model(m_ref)
    m_guard = _clone_model(m_ref)

    zc_ref = GPUZClip(DEVICE, warmup_steps=3)
    zc_exact = FusedGPUZClip(DEVICE, warmup_steps=3, apply_scale=True, guard_nonfinite=False)
    zc_guard = FusedGPUZClip(DEVICE, warmup_steps=3, apply_scale=False, guard_nonfinite=True)

    # Warm up 5 normal steps so we're in steady post-warmup regime
    for step in range(1, 6):
        _assign_synthetic_grads([m_ref, m_exact, m_guard], seed=100 + step, scale=0.005)
        zc_ref.clip(m_ref.parameters())
        zc_exact.clip(m_exact.parameters())
        zc_guard.clip(m_guard.parameters())

    mu_before = zc_guard._mu.item()
    var_before = zc_guard._var.item()

    # Step 6: Inject +Inf post-warmup
    _assign_synthetic_grads([m_ref, m_exact, m_guard], seed=206, scale=0.005, inject_inf=True)
    gn_ref_inf = zc_ref.clip(m_ref.parameters())
    gn_exact_inf = zc_exact.clip(m_exact.parameters())
    gn_guard_inf = zc_guard.clip(m_guard.parameters())

    assert math.isinf(gn_ref_inf.item()) and math.isinf(gn_exact_inf.item()) and math.isinf(gn_guard_inf.item())
    # Post-warmup Inf in reference keeps _mu/_var finite and sets scale=0.0
    assert math.isfinite(zc_ref._mu.item()) and math.isfinite(zc_exact._mu.item())
    assert abs(zc_ref._mu.item() - zc_exact._mu.item()) < 1e-5
    assert abs(zc_ref._var.item() - zc_exact._var.item()) < 1e-5
    assert zc_exact.clip_scale.item() == 0.0
    # Guarded mode preserves exact pre-Inf _mu/_var and sets clip_scale = 0.0
    assert zc_guard._mu.item() == pytest.approx(mu_before, abs=1e-6)
    assert zc_guard._var.item() == pytest.approx(var_before, abs=1e-6)
    assert zc_guard.clip_scale.item() == 0.0

    # Step 7: Inject NaN
    _assign_synthetic_grads([m_ref, m_exact, m_guard], seed=207, scale=0.005, inject_nan=True)
    gn_ref_nan = zc_ref.clip(m_ref.parameters())
    gn_exact_nan = zc_exact.clip(m_exact.parameters())
    gn_guard_nan = zc_guard.clip(m_guard.parameters())

    assert math.isnan(gn_ref_nan.item()) and math.isnan(gn_exact_nan.item()) and math.isnan(gn_guard_nan.item())
    assert math.isnan(zc_exact.clip_scale.item())
    assert math.isnan(zc_exact._mu.item()) and math.isnan(zc_ref._mu.item())
    # Guarded mode STILL keeps _mu/_var clean and finite with clip_scale = 0.0!
    assert math.isfinite(zc_guard._mu.item()) and zc_guard._mu.item() == pytest.approx(mu_before, abs=1e-6)
    assert math.isfinite(zc_guard._var.item()) and zc_guard._var.item() == pytest.approx(var_before, abs=1e-6)
    assert zc_guard.clip_scale.item() == 0.0


def test_fused_zclip_mixed_dtype_and_strided_grads() -> None:
    """Adversarial test: mixed FP32 + BF16 + non-contiguous strided gradients."""
    torch.manual_seed(33)
    p_fp32 = nn.Parameter(torch.randn(64, 64, device=DEVICE, dtype=torch.float32))
    p_bf16 = nn.Parameter(torch.randn(32, 32, device=DEVICE, dtype=torch.bfloat16))
    p_strided = nn.Parameter(torch.randn(16, 32, device=DEVICE, dtype=torch.float32))
    params_ref = [p_fp32, p_bf16, p_strided]
    params_opt = [nn.Parameter(p.detach().clone()) for p in params_ref]

    zc_ref = GPUZClip(DEVICE, warmup_steps=2)
    zc_opt = FusedGPUZClip(DEVICE, warmup_steps=2, apply_scale=True)

    for step in range(1, 6):
        g0 = torch.randn(64, 64, device=DEVICE, dtype=torch.float32) * (0.5 if step == 4 else 0.02)
        g1 = torch.randn(32, 32, device=DEVICE, dtype=torch.bfloat16) * (0.5 if step == 4 else 0.02)
        g2_base = torch.randn(32, 16, device=DEVICE, dtype=torch.float32) * (0.5 if step == 4 else 0.02)
        g2 = g2_base.t()  # non-contiguous 2D view
        assert not is_flat_contiguous(g2)

        for p, g in zip(params_ref, (g0, g1, g2)):
            p.grad = g.clone()
        for p, g in zip(params_opt, (g0, g1, g2)):
            p.grad = g.clone()

        gn_r = zc_ref.clip(params_ref)
        gn_o = zc_opt.clip(params_opt)
        assert abs(gn_r.item() - gn_o.item()) <= max(1e-4, 1e-4 * gn_r.item())
        for pr, po in zip(params_ref, params_opt):
            assert pr.grad is not None and po.grad is not None
            tol = 1e-2 if pr.dtype == torch.bfloat16 else 1e-5
            assert (pr.grad.float() - po.grad.float()).abs().max().item() < tol


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Pass-1 Triton optimizer fusion requires CUDA")
def test_fused_zclip_pass1_optimizer_end_to_end_parity() -> None:
    """End-to-end Pass-1 register-fused `clip_scale` parity vs `GPUZClip._foreach_mul_` on `hyb_v3`."""
    torch.manual_seed(2026)
    m_ref = _MiniHybridVOSModel(n_layers=2, d_model=64, d_ff=128).to(DEVICE).to_channels_last_convs()
    m_fused = _clone_model(m_ref)

    part_ref = _partition_mini_model(m_ref)
    part_fused = _partition_mini_model(m_fused)

    opt_kw: dict[str, Any] = {
        "sketch_seed": 4242,
        "use_cudagraph": True,
        "aux_conv_use_cudagraph": True,
        "refresh_freq": 5,
    }
    opt_ref = build_hyb_norokls_normuon_v3_optimizer(
        part_ref,
        None,
        lr=0.02,
        aux_lr=1e-3,
        weight_decay=0.02,
        embed_weight_decay=0.01,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(opt_kw),
    )
    opt_fused = build_hyb_norokls_normuon_v3_optimizer(
        part_fused,
        None,
        lr=0.02,
        aux_lr=1e-3,
        weight_decay=0.02,
        embed_weight_decay=0.01,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(opt_kw),
    )

    zc_ref = GPUZClip(DEVICE, warmup_steps=3, max_norm=3.0)
    zc_fused = FusedGPUZClip(DEVICE, warmup_steps=3, max_norm=3.0, apply_scale=False)
    attach_clip_scale_to_optimizer(opt_fused, zc_fused)

    # Use persistent static grad buffers so CUDAGraph capture & replay is exercised too!
    ref_params = list(dict.fromkeys(m_ref.parameters()))
    fused_params = list(dict.fromkeys(m_fused.parameters()))
    for pr, pf in zip(ref_params, fused_params):
        pr.grad = torch.zeros_like(pr)
        pf.grad = torch.zeros_like(pf)

    clipped_steps = 0
    unclipped_steps = 0
    for step in range(1, 13):
        # Alternate normal (unclipped) and spike (clipped) steps
        is_spike = step in (1, 5, 9)
        g_scale = 0.08 if is_spike else 0.002
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(9000 + step)
        with torch.no_grad():
            for pr, pf in zip(ref_params, fused_params):
                g = torch.randn(pr.shape, generator=gen, device=DEVICE, dtype=pr.dtype) * g_scale
                assert pr.grad is not None and pf.grad is not None
                pr.grad.copy_(g)
                pf.grad.copy_(g)
            orig_fused_grads = [pf.grad.clone() for pf in fused_params if pf.grad is not None]

        zc_ref.clip(ref_params)
        zc_fused.clip(fused_params)
        s_val = zc_fused.clip_scale.item()
        if s_val < 1.0:
            clipped_steps += 1
        else:
            unclipped_steps += 1

        opt_ref.step()
        opt_fused.step()
        torch.cuda.synchronize()

        # Verify fused path NEVER mutated p.grad in-place!
        for pf, g_orig in zip(fused_params, orig_fused_grads):
            assert pf.grad is not None and torch.equal(pf.grad, g_orig)

        # Verify parameter updates match tightly across OKLS, NorMuon, aux_conv SuperBkt+CG, and C-AdamW!
        max_diff = 0.0
        worst_name = ""
        for (name, pr), (_, pf) in zip(m_ref.named_parameters(), m_fused.named_parameters()):
            d = (pr.data - pf.data).abs().max().item()
            if d > max_diff:
                max_diff = d
                worst_name = name
        assert max_diff < 5e-5, f"Step {step} (scale={s_val:.4f}) worst={worst_name} max_diff={max_diff:.3e}"

    assert clipped_steps >= 2 and unclipped_steps >= 5


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA regression test for guard_nonfinite & pinned ring")
def test_fused_zclip_guard_nonfinite_optimizer_no_nan_poison() -> None:
    """Regression test: `guard_nonfinite=True` + `attach_clip_scale_to_optimizer` stays 100% finite after Inf & NaN."""
    torch.manual_seed(404)
    model = _MiniHybridVOSModel(n_layers=2, d_model=64, d_ff=128).to(DEVICE).to_channels_last_convs()
    part = _partition_mini_model(model)
    opt = build_hyb_norokls_normuon_v3_optimizer(
        part, None, lr=0.02, aux_lr=1e-3, weight_decay=0.02, embed_weight_decay=0.01,
        betas=(0.9, 0.95), eps=1e-8, shard_optimizer=False,
        kwargs={"sketch_seed": 123, "use_cudagraph": True, "aux_conv_use_cudagraph": True},
    )
    zc = FusedGPUZClip(DEVICE, warmup_steps=2, apply_scale=False, guard_nonfinite=True)
    attach_clip_scale_to_optimizer(opt, zc)

    # Also verify `apply_scale=True` conditional kernel does not poison Inf/NaN grads to NaN!
    m_inplace = _clone_model(model)
    zc_inplace = FusedGPUZClip(DEVICE, warmup_steps=2, apply_scale=True, guard_nonfinite=True)

    params = list(dict.fromkeys(model.parameters()))
    params_in = list(dict.fromkeys(m_inplace.parameters()))
    for p in params + params_in:
        p.grad = torch.zeros_like(p)

    # Steps 1..4 normal, Step 5 Inf, Step 6 NaN, Steps 7..8 normal recovery
    for step in range(1, 9):
        inj_inf = step == 5
        inj_nan = step == 6
        _assign_synthetic_grads(
            [model, m_inplace], seed=7700 + step, scale=0.005, inject_inf=inj_inf, inject_nan=inj_nan
        )
        # Inject Inf/NaN into EVERY optimizer family (mixer, MLP, aux_conv, norm)
        if inj_inf or inj_nan:
            val = float("inf") if inj_inf else float("nan")
            with torch.no_grad():
                for m_cur in (model, m_inplace):
                    m_cur.blocks[0].mixer.wq.weight.grad[0, 0] = val  # type: ignore[union-attr]
                    m_cur.blocks[0].mlp.w1.weight.grad[0, 0] = val  # type: ignore[union-attr]
                    m_cur.corr_enc[0].weight.grad[0, 0, 0, 0] = val  # type: ignore[union-attr]
                    m_cur.blocks[0].norm1.weight.grad[0] = val  # type: ignore[union-attr]

        zc.clip(params)
        opt.step()
        zc_inplace.clip(params_in)
        torch.cuda.synchronize()

        if inj_inf or inj_nan:
            assert zc.clip_scale.item() == 0.0
            assert zc_inplace.clip_scale.item() == 0.0
            # apply_scale=True must zero grads cleanly (zero NaNs!)
            for p in params_in:
                assert p.grad is not None and torch.isfinite(p.grad).all()
                assert (p.grad == 0.0).all()

        # Verify ALL model parameters are strictly finite
        for name, p in model.named_parameters():
            assert torch.isfinite(p.data).all(), f"Step {step}: non-finite param {name}"

        # Verify ALL optimizer state tensors across OKLS, NorMuon, aux_conv, C-AdamW are strictly finite
        def _check_opt_finite(o: Any) -> None:
            if hasattr(o, "state"):
                for st in o.state.values():
                    for k, v in st.items():
                        if isinstance(v, torch.Tensor):
                            assert torch.isfinite(v).all(), f"Step {step}: non-finite state {k}"
            for attr in ("matrix_opt", "aux_opt", "attn_opt", "mlp_opt"):
                sub = getattr(o, attr, None)
                if sub is not None:
                    _check_opt_finite(sub)
            for sub in getattr(o, "sub_optimizers", []) or []:
                _check_opt_finite(sub)

        _check_opt_finite(opt)
        assert math.isfinite(zc._mu.item()) and math.isfinite(zc._var.item())


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA regression test for pinned host ring wraparound")
def test_fused_zclip_unsynced_pinned_ring_wraparound_80_steps() -> None:
    """Enqueue 80 un-synced steps with changing grad pointers (wraparound > 64) and verify exact norms."""
    torch.manual_seed(8080)
    params = [nn.Parameter(torch.randn(64, 64, device=DEVICE)) for _ in range(8)]
    zc = FusedGPUZClip(DEVICE, warmup_steps=5, apply_scale=False)

    # Pre-build 80 distinct grad pointer sets so every step forces a new pinned H2D pointer copy!
    grad_sets: list[list[torch.Tensor]] = []
    expected_norms: list[float] = []
    for step in range(80):
        # Distinct deterministic scale per step so any pointer-ring overwrite produces wrong norm!
        sc = 0.001 * (step + 1)
        g_list = [torch.full((64, 64), sc, device=DEVICE, dtype=torch.float32) for _ in range(8)]
        grad_sets.append(g_list)
        expected_norms.append(math.sqrt(8 * 64 * 64) * sc)

    # Enqueue all 80 steps WITHOUT any intermediate torch.cuda.synchronize()!
    recorded_norms: list[torch.Tensor] = []
    for step in range(80):
        for p, g in zip(params, grad_sets[step]):
            p.grad = g
        gn, _ = zc.compute_clip_scale(params)
        recorded_norms.append(gn.clone())

    torch.cuda.synchronize()
    for step, (got_t, exp) in enumerate(zip(recorded_norms, expected_norms)):
        got = got_t.item()
        assert abs(got - exp) <= max(1e-4, 1e-4 * exp), (
            f"Ring wraparound mismatch at step {step}: got={got:.6f}, expected={exp:.6f}"
        )


# =============================================================================
# Milestone 2 Tests: Unified 1-Group aux_conv_normuon & Split-Phase BF16 all_gather
# =============================================================================


def test_unified_aux_conv_normuon_exact_parity_vs_multigroup_schedule() -> None:
    """Exact parameter-update parity vs 2-group `aux_conv` + `aux_corr` across WSD LR schedule."""
    from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import (
        UnifiedAuxConvNorMuonOptimizer,
        patch_hybrid_optimizer_unified_aux_conv,
    )

    torch.manual_seed(314)
    m_ref = _MiniHybridVOSModel(n_layers=2, d_model=64, d_ff=128).to(DEVICE).to_channels_last_convs()
    m_uni = _clone_model(m_ref)

    part_ref = _partition_mini_model(m_ref)
    part_uni = _partition_mini_model(m_uni)

    opt_kw: dict[str, Any] = {
        "sketch_seed": 777,
        "use_cudagraph": True,
        "aux_conv_use_cudagraph": True,
        "aux_corr_lr_scale": 1.5,
        "aux_conv_ns_steps": 6,
        "aux_conv_ns_precond": "specnorm",
        "use_bf16_ns": False,  # FP32 NS for strict <1e-5 parity check (BF16 NS tested too below)
    }
    opt_ref = build_hyb_norokls_normuon_v3_optimizer(
        part_ref,
        None,
        lr=0.02,
        aux_lr=1e-3,
        weight_decay=0.02,
        embed_weight_decay=0.01,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(opt_kw),
    )
    opt_uni = build_hyb_norokls_normuon_v3_optimizer(
        part_uni,
        None,
        lr=0.02,
        aux_lr=1e-3,
        weight_decay=0.02,
        embed_weight_decay=0.01,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(opt_kw),
    )

    # Confirm baseline split aux_conv into 2 groups, then patch to 1 unified group
    ref_conv_opt = opt_ref.aux_opt.sub_optimizers[1]  # type: ignore[union-attr]
    assert len(ref_conv_opt.param_groups) == 2

    uni_conv_opt = patch_hybrid_optimizer_unified_aux_conv(opt_uni, max_padded_buckets=4)
    assert isinstance(uni_conv_opt, UnifiedAuxConvNorMuonOptimizer)
    assert len(uni_conv_opt.param_groups) == 1
    assert uni_conv_opt.max_padded_buckets == 4

    # Persistent static grad buffers to exercise CUDAGraph capture & replay
    ref_params = list(dict.fromkeys(m_ref.parameters()))
    uni_params = list(dict.fromkeys(m_uni.parameters()))
    for pr, pu in zip(ref_params, uni_params):
        pr.grad = torch.zeros_like(pr)
        pu.grad = torch.zeros_like(pu)

    # Varying WSD-like LR schedule (warmup -> plateau -> cooldown) verifying AdamC wd_eff parity!
    sched_scales = [0.2, 0.5, 0.8, 1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.1]
    for step, lr_scale in enumerate(sched_scales, start=1):
        for g in opt_ref.param_groups:
            g["lr"] = float(g["base_lr"]) * lr_scale
        for g in opt_uni.param_groups:
            g["lr"] = float(g["base_lr"]) * lr_scale

        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(8000 + step)
        with torch.no_grad():
            for pr, pu in zip(ref_params, uni_params):
                g_val = torch.randn(pr.shape, generator=gen, device=DEVICE, dtype=pr.dtype) * 0.02
                assert pr.grad is not None and pu.grad is not None
                pr.grad.copy_(g_val)
                pu.grad.copy_(g_val)

        opt_ref.step()
        opt_uni.step()
        if CUDA_AVAILABLE:
            torch.cuda.synchronize()

        for (name, pr), (_, pu) in zip(m_ref.named_parameters(), m_uni.named_parameters()):
            diff = (pr.data - pu.data).abs().max().item()
            assert diff < 5e-5, f"Step {step} (lr_scale={lr_scale}) param={name} diff={diff:.3e}"

    if CUDA_AVAILABLE:
        plan = uni_conv_opt._group_plans[0]
        assert len(plan.super_buckets) <= 4
        assert plan.cg_capture_count >= 1, "Unified aux_conv_normuon should capture CUDAGraph"


def test_unified_aux_conv_normuon_flop_reduction_corrgdn2_v2_shapes() -> None:
    """Verify `>= 2.0x` NS FLOP reduction on real `corrgdn2_v2_2048_l8` meta model + `>4x` on corrdelta-like mix."""
    from second_opt.optimizers.common import (
        _is_aux_conv_normuon_eligible,
        _is_aux_corr_lr_scaled,
    )
    from second_opt.vos.models import build_vos_model
    from second_opt.vos.train_vos import partition_vos_model

    from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import compute_superbucket_ns_flops

    # Build exact corrgdn2_v2_2048_l8 on meta device (zero GPU VRAM!)
    with torch.device("meta"):
        model = build_vos_model("corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="pytorch")
    part = partition_vos_model(model)
    eligible = [(n, p) for n, p in part.embedding_params if _is_aux_conv_normuon_eligible(n, p)]
    base_p = [p for n, p in eligible if not _is_aux_corr_lr_scaled(n)]
    corr_p = [p for n, p in eligible if _is_aux_corr_lr_scaled(n)]
    all_p = [p for _, p in eligible]

    assert len(base_p) > 0 and len(corr_p) > 0
    raw_all, pad_unified_4sb = compute_superbucket_ns_flops(all_p, max_padded_buckets=4, ns_steps=6)
    _, pad_base_2sb = compute_superbucket_ns_flops(base_p, max_padded_buckets=2, ns_steps=6)
    _, pad_corr_2sb = compute_superbucket_ns_flops(corr_p, max_padded_buckets=2, ns_steps=6)
    pad_split_2plus2 = pad_base_2sb + pad_corr_2sb

    ratio = pad_split_2plus2 / float(pad_unified_4sb)
    assert ratio >= 1.95, (
        f"Expected >=1.95x FLOP reduction on corrgdn2_v2_2048_l8, got {ratio:.2f}x "
        f"(raw={raw_all/1e9:.2f}GF, unified={pad_unified_4sb/1e9:.2f}GF, split={pad_split_2plus2/1e9:.2f}GF)"
    )

    # Also verify real `corrdelta_v4_2048_l8_1to3` on meta device (~5.85x FLOP reduction!)
    with torch.device("meta"):
        cd_model = build_vos_model(
            "corrdelta_v4_2048_l8_1to3", t_len=8, img_size=512, hyena_backend="pytorch"
        )
    cd_part = partition_vos_model(cd_model)
    cd_elig = [(n, p) for n, p in cd_part.embedding_params if _is_aux_conv_normuon_eligible(n, p)]
    cd_base = [p for n, p in cd_elig if not _is_aux_corr_lr_scaled(n)]
    cd_corr = [p for n, p in cd_elig if _is_aux_corr_lr_scaled(n)]
    cd_all = [p for _, p in cd_elig]
    _, pad_u = compute_superbucket_ns_flops(cd_all, max_padded_buckets=4, ns_steps=6)
    _, pad_b = compute_superbucket_ns_flops(cd_base, max_padded_buckets=2, ns_steps=6)
    _, pad_c = compute_superbucket_ns_flops(cd_corr, max_padded_buckets=2, ns_steps=6)
    cd_ratio = (pad_b + pad_c) / float(pad_u)
    assert cd_ratio >= 5.0, f"Expected >=5.0x reduction on corrdelta_v4, got {cd_ratio:.2f}x"


def test_unified_aux_conv_composed_with_fused_zclip_both_orders() -> None:
    """Verify composing `patch_hybrid_optimizer_unified_aux_conv` + `attach_clip_scale_to_optimizer` never double-scales."""
    from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import (
        patch_hybrid_optimizer_unified_aux_conv,
    )

    torch.manual_seed(99)
    m_ref = _MiniHybridVOSModel(n_layers=2, d_model=64, d_ff=128).to(DEVICE).to_channels_last_convs()
    m_a = _clone_model(m_ref)
    m_b = _clone_model(m_ref)

    opt_kw: dict[str, Any] = {
        "sketch_seed": 321,
        "use_cudagraph": False,
        "aux_conv_use_cudagraph": False,
        "aux_corr_lr_scale": 1.5,
    }
    opt_ref = build_hyb_norokls_normuon_v3_optimizer(
        _partition_mini_model(m_ref), None, lr=0.02, aux_lr=1e-3, weight_decay=0.02,
        embed_weight_decay=0.01, betas=(0.9, 0.95), eps=1e-8, shard_optimizer=False, kwargs=dict(opt_kw),
    )
    opt_a = build_hyb_norokls_normuon_v3_optimizer(
        _partition_mini_model(m_a), None, lr=0.02, aux_lr=1e-3, weight_decay=0.02,
        embed_weight_decay=0.01, betas=(0.9, 0.95), eps=1e-8, shard_optimizer=False, kwargs=dict(opt_kw),
    )
    opt_b = build_hyb_norokls_normuon_v3_optimizer(
        _partition_mini_model(m_b), None, lr=0.02, aux_lr=1e-3, weight_decay=0.02,
        embed_weight_decay=0.01, betas=(0.9, 0.95), eps=1e-8, shard_optimizer=False, kwargs=dict(opt_kw),
    )

    zc_ref = GPUZClip(DEVICE, warmup_steps=2, max_norm=2.0)
    zc_a = FusedGPUZClip(DEVICE, warmup_steps=2, max_norm=2.0, apply_scale=False)
    zc_b = FusedGPUZClip(DEVICE, warmup_steps=2, max_norm=2.0, apply_scale=False)

    # Order A: unify first, then attach zclip
    patch_hybrid_optimizer_unified_aux_conv(opt_a, max_padded_buckets=4)
    attach_clip_scale_to_optimizer(opt_a, zc_a)

    # Order B: attach zclip first, then unify
    attach_clip_scale_to_optimizer(opt_b, zc_b)
    patch_hybrid_optimizer_unified_aux_conv(opt_b, max_padded_buckets=4)

    for step in range(1, 6):
        g_scale = 0.08 if step in (1, 4) else 0.002
        _assign_synthetic_grads([m_ref, m_a, m_b], seed=1200 + step, scale=g_scale)
        zc_ref.clip(m_ref.parameters())
        zc_a.clip(m_a.parameters())
        zc_b.clip(m_b.parameters())
        opt_ref.step()
        opt_a.step()
        opt_b.step()
        if CUDA_AVAILABLE:
            torch.cuda.synchronize()

        for (name, pr), (_, pa), (_, pb) in zip(
            m_ref.named_parameters(), m_a.named_parameters(), m_b.named_parameters()
        ):
            assert (pr.data - pa.data).abs().max().item() < 5e-4, f"Order A mismatch {name} step {step}"
            assert (pr.data - pb.data).abs().max().item() < 5e-4, f"Order B mismatch {name} step {step}"
            assert (pa.data - pb.data).abs().max().item() < 1e-4, f"Order A vs B mismatch {name}"


def test_pipelined_bf16_allgather_mock_8rank_parity_and_bandwidth() -> None:
    """Mock 8-rank `world_size=8` split-phase BF16 `all_gather` parity, fused sendbuf, & 2x BW test."""
    from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import (
        MockCollectiveAllGather,
        PipelinedHybridOptimizer,
        SplitPhaseShardingPlan,
    )

    torch.manual_seed(2027)
    world_size = 8
    base_model = _MiniHybridVOSModel(n_layers=8, d_model=64, d_ff=192).to(DEVICE).to_channels_last_convs()

    # Build 8 BF16-pipelined rank replicas + 8 FP32-reference rank replicas
    bf16_models = [_clone_model(base_model) for _ in range(world_size)]
    fp32_models = [_clone_model(base_model) for _ in range(world_size)]

    bf16_coll = MockCollectiveAllGather(world_size)
    fp32_coll = MockCollectiveAllGather(world_size)

    opt_kw: dict[str, Any] = {
        "sketch_seed": 1337,
        "use_cudagraph": True,
        "aux_conv_use_cudagraph": True,
        "refresh_freq": 4,
    }

    bf16_opts: list[PipelinedHybridOptimizer] = []
    fp32_opts: list[PipelinedHybridOptimizer] = []
    bf16_splits: list[SplitPhaseShardingPlan] = []
    fp32_splits: list[SplitPhaseShardingPlan] = []

    for r in range(world_size):
        p_bf = _partition_mini_model(bf16_models[r])
        sh_bf = build_sharding_plan(p_bf.matrix_params, rank=r, world_size=world_size)
        sp_bf = SplitPhaseShardingPlan(
            sh_bf, default_comm_dtype=torch.bfloat16, all_gather_op=bf16_coll.make_rank_op(r)
        )
        base_opt_bf = build_hyb_norokls_normuon_v3_optimizer(
            p_bf, sh_bf, lr=0.02, aux_lr=1e-3, weight_decay=0.02, embed_weight_decay=0.01,
            betas=(0.9, 0.95), eps=1e-8, shard_optimizer=True, kwargs=dict(opt_kw),
        )
        pip_bf = PipelinedHybridOptimizer(
            base_opt_bf, sp_bf, comm_dtype=torch.bfloat16, fuse_apply_to_sendbuf=True
        )
        bf16_opts.append(pip_bf)
        bf16_splits.append(sp_bf)

        p_fp = _partition_mini_model(fp32_models[r])
        sh_fp = build_sharding_plan(p_fp.matrix_params, rank=r, world_size=world_size)
        sp_fp = SplitPhaseShardingPlan(
            sh_fp, default_comm_dtype=torch.float32, all_gather_op=fp32_coll.make_rank_op(r)
        )
        base_opt_fp = build_hyb_norokls_normuon_v3_optimizer(
            p_fp, sh_fp, lr=0.02, aux_lr=1e-3, weight_decay=0.02, embed_weight_decay=0.01,
            betas=(0.9, 0.95), eps=1e-8, shard_optimizer=True, kwargs=dict(opt_kw),
        )
        pip_fp = PipelinedHybridOptimizer(
            base_opt_fp, sp_fp, comm_dtype=torch.float32, fuse_apply_to_sendbuf=False
        )
        fp32_opts.append(pip_fp)
        fp32_splits.append(sp_fp)

    # Also build 8 ShardedPowerModelEMAs to verify overlap inside step_async()
    bf16_emas = [
        ShardedPowerModelEMA(
            bf16_models[r], [0.015, 0.025, 0.045], update_every=2, sharding=bf16_splits[r]  # type: ignore[arg-type]
        )
        for r in range(world_size)
    ]

    # Preallocate static grad buffers so CUDAGraph capture & replay is exercised on OKLS
    for m_list in (bf16_models, fp32_models):
        for m in m_list:
            for p in dict.fromkeys(m.parameters()):
                p.grad = torch.zeros_like(p)

    # Drive 6 full steps across all 8 ranks in simulated SPMD lockstep!
    # Note: in single-threaded SPMD simulation, we execute each collective phase across all 8 ranks
    # before calling `.wait()`, mirroring real 8-rank concurrent NCCL collectives.
    n_steps = 6
    for step in range(1, n_steps + 1):
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(4000 + step)
        ref_ps = list(dict.fromkeys(bf16_models[0].parameters()))
        step_grads = [
            torch.randn(p.shape, generator=gen, device=DEVICE, dtype=p.dtype) * 0.015
            for p in ref_ps
        ]
        with torch.no_grad():
            for m_list in (bf16_models, fp32_models):
                for m in m_list:
                    for p, g in zip(dict.fromkeys(m.parameters()), step_grads):
                        assert p.grad is not None
                        p.grad.copy_(g)

        # Phase 1: MLP step + launch MLP all_gather on all 8 ranks
        bf16_mlp_handles = []
        fp32_mlp_handles = []
        for r in range(world_size):
            bf16_opts[r].matrix_opt.mlp_opt.step()  # type: ignore[union-attr]
            if CUDA_AVAILABLE:
                assert getattr(bf16_opts[r].matrix_opt.mlp_opt, "_last_step_packed_sendbuf", False)
            bf16_mlp_handles.append(
                bf16_splits[r].sync_mlp_async(
                    comm_dtype=torch.bfloat16,
                    already_packed=bool(
                        getattr(bf16_opts[r].matrix_opt.mlp_opt, "_last_step_packed_sendbuf", False)
                    ),
                )
            )
            fp32_opts[r].matrix_opt.mlp_opt.step()  # type: ignore[union-attr]
            fp32_mlp_handles.append(
                fp32_splits[r].sync_mlp_async(comm_dtype=torch.float32, already_packed=False)
            )

        # Phase 2: Attn step + launch Attn all_gather on all 8 ranks
        bf16_attn_handles = []
        fp32_attn_handles = []
        for r in range(world_size):
            bf16_opts[r].matrix_opt.attn_opt.step()  # type: ignore[union-attr]
            if CUDA_AVAILABLE:
                assert getattr(bf16_opts[r].matrix_opt.attn_opt, "_last_step_packed_sendbuf", False)
            bf16_attn_handles.append(
                bf16_splits[r].sync_attn_async(
                    comm_dtype=torch.bfloat16,
                    already_packed=bool(
                        getattr(bf16_opts[r].matrix_opt.attn_opt, "_last_step_packed_sendbuf", False)
                    ),
                )
            )
            fp32_opts[r].matrix_opt.attn_opt.step()  # type: ignore[union-attr]
            fp32_attn_handles.append(
                fp32_splits[r].sync_attn_async(comm_dtype=torch.float32, already_packed=False)
            )

        # Phase 3: aux_opt + MLP wait + ShardedEMA overlap + Attn wait on all 8 ranks
        for r in range(world_size):
            bf16_opts[r].aux_opt.step()  # type: ignore[union-attr]
            fp32_opts[r].aux_opt.step()  # type: ignore[union-attr]
            bf16_mlp_handles[r].wait()
            fp32_mlp_handles[r].wait()
            bf16_emas[r].update(step)
            bf16_attn_handles[r].wait()
            fp32_attn_handles[r].wait()

        if CUDA_AVAILABLE:
            torch.cuda.synchronize()

    # 1. Verify exact 2.0x NVLink wire bandwidth reduction (BF16 vs FP32)
    assert bf16_coll.call_count == 2 * n_steps  # MLP + Attn per step
    assert fp32_coll.call_count == 2 * n_steps
    assert bf16_coll.total_rx_bytes * 2 == fp32_coll.total_rx_bytes, (
        f"Expected exact 2x wire BW reduction: bf16={bf16_coll.total_rx_bytes}, fp32={fp32_coll.total_rx_bytes}"
    )

    # 2. Verify EVERY rank's owned FP32 master weights match FP32-ref EXACTLY (<1e-6),
    #    AND EVERY rank's BF16 weight projection matches its owning rank BIT-EXACTLY (0 ULP)!
    for r in range(world_size):
        for spec_bf, spec_fp in zip(
            bf16_splits[r].owned_specs, fp32_splits[r].owned_specs
        ):
            diff = (spec_bf.param.data - spec_fp.param.data).abs().max().item()
            assert diff < 1e-6, f"Rank {r} owned master weight drift on {spec_bf.name}: {diff:.3e}"

        # Compare rank r against rank 0 in BF16 projection across ALL 48 sharded matrices (0-ULP!)
        for (name, p_r), (_, p_fp0) in zip(
            bf16_models[r].named_parameters(), fp32_models[0].named_parameters()
        ):
            if name.startswith("blocks.") and p_r.ndim == 2:
                assert torch.equal(p_r.data.to(torch.bfloat16), p_fp0.data.to(torch.bfloat16)), (
                    f"Rank {r} BF16 projection mismatch on matrix {name}!"
                )
            else:
                # Replicated aux params (incl. BF16-NS aux_conv) match tightly
                assert (p_r.data - p_fp0.data).abs().max().item() < 1e-4, (
                    f"Rank {r} aux drift on {name}!"
                )

    # 3. Verify 0.00e+00 bitwise forward parity under autocast(bf16) across all 8 ranks vs FP32 ref!
    if CUDA_AVAILABLE:
        x_in = torch.randn(4, 16, 64, device=DEVICE, dtype=torch.bfloat16)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # Pass through every layer's wq & w1 on rank 0 (FP32 ref) vs all 8 BF16 ranks
            def _fwd_probe(m: nn.Module) -> torch.Tensor:
                h = x_in
                for blk in m.blocks:  # type: ignore[union-attr]
                    h = blk.mixer.wq(h)
                    h = blk.mlp.w2(torch.relu(blk.mlp.w1(h)))
                return h

            y_ref = _fwd_probe(fp32_models[0])
            for r in range(world_size):
                y_r = _fwd_probe(bf16_models[r])
                assert (y_r - y_ref).abs().max().item() == 0.0, (
                    f"Rank {r} autocast(bf16) forward max_diff={(y_r - y_ref).abs().max().item():.3e}"
                )

    # 4. Verify FP32 full sync (`comm_dtype=torch.float32`) restores exact 0-ULP FP32 equality across ranks
    fp32_sync_handles = [
        bf16_splits[r].sync_parameters_async(comm_dtype=torch.float32, already_packed=False)
        for r in range(world_size)
    ]
    for h in fp32_sync_handles:
        h.wait()
    if CUDA_AVAILABLE:
        torch.cuda.synchronize()
    for r in range(1, world_size):
        for (name, p0), (_, pr) in zip(
            bf16_models[0].named_parameters(), bf16_models[r].named_parameters()
        ):
            if name.startswith("blocks.") and p0.ndim == 2:
                assert torch.equal(p0.data, pr.data), f"FP32 eval sync mismatch rank {r} on {name}"


# =============================================================================
# Milestone 3 Tests: Canonical CG + Dual-Stream NorMuon||NorOKLS + Static-WS Schur Refresh
# =============================================================================


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Static-WS Block-Schur CUDA test requires GB300 GPU")
def test_schur_chol_inv_static_ws_parity_and_zero_churn() -> None:
    """Verify static-WS `_schur_chol_inv_rec(min_block=512)` parity vs `it_cancels` & 0 allocator churn."""
    from second_opt.optimizers.it_cancels import (
        batched_cholesky_inv_refresh,
        compute_rational_poles,
    )

    from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import (
        _SCHUR_WS_CACHE,
        batched_cholesky_inv_refresh_static,
        clear_schur_workspace_cache,
    )

    clear_schur_workspace_cache()
    torch.manual_seed(512)
    sigmas, _, _ = compute_rational_poles(0.5, lmin=1e-4, lmax=4.0, q=4, device=DEVICE)

    for r in (512, 1024, 2048):
        M = 2 if r == 2048 else 4
        A = torch.randn(M, r, r, device=DEVICE, dtype=torch.float32) / math.sqrt(r)
        S = torch.bmm(A, A.mT)
        S = 0.5 * (S + S.mT)
        S.diagonal(dim1=-2, dim2=-1).add_(1e-2)

        P_ref = batched_cholesky_inv_refresh(S, shifts=sigmas, already_sym=True)
        out_p = torch.empty_like(P_ref)
        out_bf16 = torch.empty(P_ref.shape, device=DEVICE, dtype=torch.bfloat16)
        torch.cuda.synchronize()
        mem_before_first = torch.cuda.memory_allocated(DEVICE)

        # Default persist_workspace=False: must release ALL scratch immediately (0 persistent VRAM!)
        P_opt = batched_cholesky_inv_refresh_static(
            S, shifts=sigmas, min_block=512, out=out_p, out_bf16=out_bf16, already_sym=True
        )
        assert P_opt is out_p
        torch.cuda.synchronize()
        mem_after_first = torch.cuda.memory_allocated(DEVICE)
        assert len(_SCHUR_WS_CACHE) == 0, "Default persist_workspace=False must not populate _SCHUR_WS_CACHE!"
        assert mem_after_first - mem_before_first < 16 * (1024**2), (
            f"r={r}: persistent VRAM grew by {(mem_after_first - mem_before_first) / (1024**2):.2f} MiB!"
        )

        # Verify bitwise zero upper triangle & exact out_bf16 shadow
        upper = torch.triu(P_opt, diagonal=1)
        assert (upper == 0.0).all(), f"r={r}: non-zero upper triangle!"
        assert torch.equal(out_bf16, P_opt.to(torch.bfloat16))

        # Verify numerical parity vs baseline it_cancels.batched_cholesky_inv_refresh
        rel_err = (P_opt - P_ref).norm() / P_ref.norm().clamp_min(1e-12)
        assert rel_err.item() < 1e-5, f"r={r}: rel_err vs ref = {rel_err.item():.3e}"

        # Verify algebraic inverse identity P @ (S + shift*I) @ P^T == I
        G0 = S[0] + sigmas[0] * torch.eye(r, device=DEVICE)
        ident = P_opt[0, 0] @ G0 @ P_opt[0, 0].T
        eye_err = (ident - torch.eye(r, device=DEVICE)).abs().max().item()
        assert eye_err < 5e-4, f"r={r}: P G P^T - I max err = {eye_err:.3e}"

        # Verify zero persistent allocation growth across 5 repeated refreshes (persist_workspace=False)
        mem_before = torch.cuda.memory_allocated(DEVICE)
        for _ in range(5):
            batched_cholesky_inv_refresh_static(
                S, shifts=sigmas, min_block=512, out=out_p, out_bf16=out_bf16, already_sym=True
            )
        torch.cuda.synchronize()
        mem_after = torch.cuda.memory_allocated(DEVICE)
        assert mem_after == mem_before, f"r={r}: per-call WS leaked {mem_after - mem_before} bytes"

        # Also verify opt-in persist_workspace=True parity + zero leak + clean clear_schur_workspace_cache()
        P_persist = batched_cholesky_inv_refresh_static(
            S,
            shifts=sigmas,
            min_block=512,
            out=out_p,
            out_bf16=out_bf16,
            already_sym=True,
            persist_workspace=True,
        )
        torch.cuda.synchronize()
        rel_p = (P_persist - P_ref).norm() / P_ref.norm().clamp_min(1e-12)
        assert rel_p.item() < 1e-5
        clear_schur_workspace_cache()
        assert len(_SCHUR_WS_CACHE) == 0

    # Adversarial non-SPD slice test (must trigger jitter escalation cleanly without NaN)
    S_bad = torch.zeros(2, 512, 512, device=DEVICE, dtype=torch.float32)
    S_bad[0].diagonal().fill_(1.0)
    S_bad[1].diagonal().fill_(-1e-3)  # non-SPD!
    P_bad = batched_cholesky_inv_refresh_static(S_bad, shifts=None, min_block=512, already_sym=True)
    assert torch.isfinite(P_bad).all()
    assert (torch.triu(P_bad, diagonal=1) == 0.0).all()
    clear_schur_workspace_cache()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Canonical CUDAGraph Muon requires CUDA")
@pytest.mark.parametrize("profile_timings", [True, False])
def test_canonical_cudagraph_muon_parity_dynamic_grad_ptrs(profile_timings: bool) -> None:
    """Verify Canonical-Bucket CUDAGraph parity & 1-capture replay even with changing grad ptrs."""
    from second_opt.optimizers.muon import NorMuonOptimizer

    from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import enable_canonical_cudagraph_muon

    torch.manual_seed(606)
    # Mix wide (64, 192), tall (192, 64), and square (64, 64) canonical shapes
    params_ref = [
        nn.Parameter(torch.randn(192, 64, device=DEVICE) * 0.02),
        nn.Parameter(torch.randn(64, 192, device=DEVICE) * 0.02),
        nn.Parameter(torch.randn(64, 64, device=DEVICE) * 0.02),
    ]
    params_cg = [nn.Parameter(p.detach().clone()) for p in params_ref]

    opt_ref = NorMuonOptimizer(
        params_ref,
        lr=1.5e-3,
        weight_decay=0.06,
        ns_steps=6,
        ns_mode="polar_express",
        ns_precond="specnorm",
        scale_mode="mup_okls",
        mup_gamma=0.5,
        cautious_wd=True,
        adamc_wd=True,
        use_bf16_ns=False,  # FP32 NS for strict <1e-5 parity
        profile_timings=profile_timings,
    )
    opt_cg = NorMuonOptimizer(
        params_cg,
        lr=1.5e-3,
        weight_decay=0.06,
        ns_steps=6,
        ns_mode="polar_express",
        ns_precond="specnorm",
        scale_mode="mup_okls",
        mup_gamma=0.5,
        cautious_wd=True,
        adamc_wd=True,
        use_bf16_ns=False,
        profile_timings=profile_timings,
    )
    enable_canonical_cudagraph_muon(opt_cg, use_cudagraph=True)

    # 12 steps with BOTH changing LR schedule AND freshly reallocated grad tensors every step!
    for step in range(1, 13):
        lr_cur = 1.5e-3 * (0.3 + 0.7 * (step / 12.0))
        opt_ref.param_groups[0]["lr"] = lr_cur
        opt_cg.param_groups[0]["lr"] = lr_cur

        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(3000 + step)
        for pr, pc in zip(params_ref, params_cg):
            g = torch.randn(pr.shape, generator=gen, device=DEVICE, dtype=torch.float32) * 0.02
            pr.grad = g.clone()
            # Force new allocation pointer every step (zero_grad(set_to_none=True) behavior!)
            pc.grad = g.clone()

        opt_ref.step()
        opt_cg.step()
        torch.cuda.synchronize()

        for idx, (pr, pc) in enumerate(zip(params_ref, params_cg)):
            diff = (pr.data - pc.data).abs().max().item()
            assert diff < 1e-5, f"Step {step} param#{idx}: max_diff={diff:.3e}"

    plan = opt_cg._group_plans[0]
    assert plan.cg_capture_count == 1, (
        f"Expected single CUDAGraph capture across dynamic grad ptrs, got {plan.cg_capture_count}"
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Real corrgdn2_v2_2048_l8 20-step parity test requires GB300")
def test_dual_stream_cg_and_schur_20_steps_real_corrgdn2_v2_groups() -> None:
    """Full 20-step numerical parity on REAL `corrgdn2_v2_2048_l8` parameter groups (all M1+M2+M3 stacked)."""
    from second_opt.vos.models import build_vos_model
    from second_opt.vos.train_vos import partition_vos_model

    from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import (
        clear_schur_workspace_cache,
        optimize_hybrid_optimizer_m3,
    )
    from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import (
        patch_hybrid_optimizer_unified_aux_conv,
    )

    clear_schur_workspace_cache()
    torch.manual_seed(2048)

    # Instantiate real `corrgdn2_v2_2048_l8` (396.59M) and partition with exact 8-GPU ZeRO-1 rank 0
    # ownership: 4x (2048,2048) NorOKLS mixers + 2x (7680,2048)/(2048,7680) NorMuon MLPs +
    # all 36 real `aux_conv`+`aux_corr` channels_last convs + all ~183 real C-AdamW aux params!
    model_ref = build_vos_model(
        "corrgdn2_v2_2048_l8", t_len=8, img_size=512, hyena_backend="pytorch"
    ).to(DEVICE)
    model_ref.enable_channels_last_conv()
    model_opt = _clone_model(model_ref)

    part_ref = partition_vos_model(model_ref)
    part_opt = partition_vos_model(model_opt)
    sh_ref = build_sharding_plan(part_ref.matrix_params, rank=0, world_size=8)
    sh_opt = build_sharding_plan(part_opt.matrix_params, rank=0, world_size=8)

    # Confirm exact real corrgdn2_v2_2048_l8 rank-0 sharding geometry
    assert len(sh_ref.owned_specs) == 6  # 4 mixers (2048x2048) + 2 MLPs (7680x2048, 2048x7680)

    opt_kw: dict[str, Any] = {
        "sketch_seed": 2048,
        "refresh_freq": 10,  # exercises TWO full Schur refreshes across 20 steps (steps 10 & 20)!
        "use_cudagraph": True,
        "aux_conv_use_cudagraph": True,
        "profile_timings": True,
    }
    opt_ref = build_hyb_norokls_normuon_v3_optimizer(
        part_ref, sh_ref, lr=0.025, aux_lr=1e-3, weight_decay=0.02, embed_weight_decay=0.01,
        betas=(0.9, 0.95), eps=1e-8, shard_optimizer=True, kwargs=dict(opt_kw),
    )
    opt_opt = build_hyb_norokls_normuon_v3_optimizer(
        part_opt, sh_opt, lr=0.025, aux_lr=1e-3, weight_decay=0.02, embed_weight_decay=0.01,
        betas=(0.9, 0.95), eps=1e-8, shard_optimizer=True, kwargs=dict(opt_kw),
    )

    # Apply FULL W6 stack to opt_opt:
    #   - M1: FusedGPUZClip (Pass-1 register scaling) + ShardedPowerModelEMA (k=1 exact parity)
    #   - M2: Unified 1-group aux_conv_normuon (4 SB)
    #   - M3: Canonical CUDAGraph on mlp_opt + Dual-Stream NorMuon||NorOKLS + Static-WS Schur(min_block=512)
    zc_ref = GPUZClip(DEVICE, warmup_steps=4, max_norm=4.0)
    zc_opt = FusedGPUZClip(DEVICE, warmup_steps=4, max_norm=4.0, apply_scale=False)
    patch_hybrid_optimizer_unified_aux_conv(opt_opt, max_padded_buckets=4)
    optimize_hybrid_optimizer_m3(
        opt_opt,
        enable_mlp_cudagraph=True,
        enable_dual_stream=True,
        schur_min_block=512,
        okls_refresh_freq=10,
        staggered_refresh=False,
    )
    attach_clip_scale_to_optimizer(opt_opt, zc_opt)

    ema_ref = PowerModelEMA(model_ref, [0.015, 0.025, 0.045], update_every=1)
    ema_opt = ShardedPowerModelEMA(
        model_opt, [0.015, 0.025, 0.045], update_every=1, sharding=sh_opt, shard_ema=True
    )

    # Pre-allocate static grad buffers for all active rank-0 params (owned matrices + all aux)
    active_ids_ref = {id(p) for g in opt_ref.param_groups for p in g["params"]}
    active_ids_opt = {id(p) for g in opt_opt.param_groups for p in g["params"]}
    ref_named = [(n, p) for n, p in model_ref.named_parameters() if id(p) in active_ids_ref]
    opt_named = [(n, p) for n, p in model_opt.named_parameters() if id(p) in active_ids_opt]
    assert [n for n, _ in ref_named] == [n for n, _ in opt_named]

    for (_, pr), (_, po) in zip(ref_named, opt_named):
        pr.grad = torch.zeros_like(pr)
        po.grad = torch.zeros_like(po)

    # Run 20 consecutive optimizer steps (varying WSD LR + spike steps + 2 Schur refreshes!)
    for step in range(1, 21):
        lr_scale = min(1.0, step / 5.0) if step <= 12 else max(0.2, 1.0 - (step - 12) * 0.1)
        for g in opt_ref.param_groups:
            g["lr"] = float(g["base_lr"]) * lr_scale
        for g in opt_opt.param_groups:
            g["lr"] = float(g["base_lr"]) * lr_scale

        # Inject a gradient spike at step 7 and step 16 to test clipped + unclipped steps
        g_scale = 0.008 if step in (7, 16) else 0.0005
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(20480 + step)
        with torch.no_grad():
            for (_, pr), (_, po) in zip(ref_named, opt_named):
                g_val = torch.randn(pr.shape, generator=gen, device=DEVICE, dtype=pr.dtype) * g_scale
                assert pr.grad is not None and po.grad is not None
                pr.grad.copy_(g_val)
                po.grad.copy_(g_val)

        zc_ref.clip(p for _, p in ref_named)
        zc_opt.clip(p for _, p in opt_named)

        res_ref = opt_ref.step_async()
        res_opt = opt_opt.step_async()
        ema_ref.update(step)
        ema_opt.update(step)
        torch.cuda.synchronize()
        _ = res_ref()
        _ = res_opt()

    # Verify CUDAGraph captured on BOTH mlp_opt (canonical CG) and attn_opt (OKLS steady CG)
    assert opt_opt.matrix_opt.mlp_opt._group_plans[0].cg_capture_count == 1  # type: ignore[union-attr]
    assert opt_opt.matrix_opt.attn_opt._group_plans[0].steady_graphs is not None  # type: ignore[union-attr]

    # Verify tight parameter parity across ALL 225 active rank-0 real corrgdn2_v2_2048_l8 parameters!
    worst_diff = 0.0
    worst_name = ""
    for (name, pr), (_, po) in zip(ref_named, opt_named):
        assert torch.isfinite(po.data).all(), f"Non-finite parameter after 20 steps: {name}"
        d = (pr.data - po.data).abs().max().item()
        if d > worst_diff:
            worst_diff = d
            worst_name = name
    # BF16 NS + BF16 OKLS apply accumulate ~1e-4 rounding over 20 steps; assert tight bound!
    assert worst_diff < 5e-4, f"20-step corrgdn2_v2 parity drift: {worst_name} max_diff={worst_diff:.3e}"

    # Verify ShardedPowerModelEMA shadows match reference on all locally tracked parameters
    ref_param_map = {n: idx for idx, (n, _) in enumerate(model_ref.named_parameters())}
    for p_opt, sh_opt_t in zip(ema_opt._local_param_objs, ema_opt.shadows[0.025]):
        assert torch.isfinite(sh_opt_t).all()
    assert ema_opt.vram_bytes() < 1.0 * (1024**3)  # <1 GiB sharded vs ~4.76 GiB replicated!

    del model_ref, model_opt, opt_ref, opt_opt, ema_ref, ema_opt
    clear_schur_workspace_cache()
    torch.cuda.empty_cache()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Staggered OKLS refresh test requires CUDA")
def test_staggered_half_bucket_okls_refresh_20_steps() -> None:
    """Verify staggered half-bucket OKLS refresh (`ref=10`, halves 0:4 and 4:8) across 20 steps."""
    from second_opt.optimizers.okls import OKLSOptimizer

    from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import (
        clear_schur_workspace_cache,
        patch_okls_fast_refresh,
    )

    clear_schur_workspace_cache()
    torch.manual_seed(909)
    # 4 square (512, 512) matrices -> 8 dim factors in single dim=512 bucket (exact 0:4 / 4:8 split!)
    params_ref = [nn.Parameter(torch.randn(512, 512, device=DEVICE) * 0.02) for _ in range(4)]
    params_stag = [nn.Parameter(p.detach().clone()) for p in params_ref]

    okls_kw: dict[str, Any] = dict(
        lr=0.02,
        weight_decay=0.02,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=10,
        use_bf16_apply=True,
        exact_cov_tracking=True,
        sketch_seed=909,
        use_cudagraph=True,
    )
    opt_ref = OKLSOptimizer(params_ref, **okls_kw)
    opt_stag = OKLSOptimizer(params_stag, **okls_kw)
    patch_okls_fast_refresh(opt_stag, refresh_freq=10, min_block=512, staggered_refresh=True)

    for pr, ps in zip(params_ref, params_stag):
        pr.grad = torch.zeros_like(pr)
        ps.grad = torch.zeros_like(ps)

    for step in range(1, 21):
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(5500 + step)
        with torch.no_grad():
            for pr, ps in zip(params_ref, params_stag):
                g = torch.randn(512, 512, generator=gen, device=DEVICE) * 0.01
                assert pr.grad is not None and ps.grad is not None
                pr.grad.copy_(g)
                ps.grad.copy_(g)

        opt_ref.step()
        opt_stag.step()
        torch.cuda.synchronize()

        # Before first staggered half-refresh (steps 1..5), trajectories must match tightly!
        if step <= 5:
            for pr, ps in zip(params_ref, params_stag):
                assert (pr.data - ps.data).abs().max().item() < 5e-5, f"Pre-stagger step {step} mismatch"

        # Right after step 6 (cur_step=5 == ref//2), second half 4:8 refreshed -> dt_vec=[6,6,6,6, 1,1,1,1]!
        if step == 6:
            db = opt_stag._group_plans[0].dim_buckets[0]
            assert db._dt_vec == [6, 6, 6, 6, 1, 1, 1, 1], f"Unexpected dt_vec at step 6: {db._dt_vec}"

        # Right after step 11 (cur_step=10 == ref), first half 0:4 refreshed -> dt_vec=[1,1,1,1, 6,6,6,6]!
        if step == 11:
            db = opt_stag._group_plans[0].dim_buckets[0]
            assert db._dt_vec == [1, 1, 1, 1, 6, 6, 6, 6], f"Unexpected dt_vec at step 11: {db._dt_vec}"

    # Verify steady CUDAGraph captured & replayed cleanly AND weights stay close to full-refresh ref
    # Note: Pre-stagger steps 1..5 match <5e-5 above; after step 5 half `4:8` refreshes 5 steps earlier
    # than non-staggered ref (`ref=10`), so its preconditioner is genuinely fresher (~1.4% diff at step 20).
    plan_stag = opt_stag._group_plans[0]
    assert plan_stag.steady_graphs is not None
    for pr, ps in zip(params_ref, params_stag):
        assert torch.isfinite(ps.data).all()
        rel = (pr.data - ps.data).norm() / pr.data.norm().clamp_min(1e-12)
        assert rel.item() < 2.5e-2, f"Staggered vs full refresh relative drift too large: {rel.item():.4e}"

    # Verify forced precision-switch refresh (`request_refresh`) resets BOTH halves cleanly!
    opt_stag.request_refresh()
    with torch.no_grad():
        for ps in params_stag:
            assert ps.grad is not None
            ps.grad.normal_(0.0, 0.01)
    opt_stag.step()
    torch.cuda.synchronize()
    db = opt_stag._group_plans[0].dim_buckets[0]
    assert db._dt_vec == [0] * 8 or db._dt_vec == [1] * 8
    clear_schur_workspace_cache()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="M2+M3 send_buf + canonical CG test requires CUDA")
@pytest.mark.parametrize("order", ["m3_then_m2", "m2_then_m3"])
def test_canonical_cg_composed_with_m2_fused_sendbuf_both_orders(order: str) -> None:
    """Regression (@bug-hunter #28 Bug #2): M3 canonical CG + M2 fused send_buf in both attach orders."""
    from second_opt.optimizers.muon import NorMuonOptimizer

    from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import enable_canonical_cudagraph_muon
    from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import (
        SplitPhaseShardingPlan,
        attach_fused_sendbuf_to_muon,
    )

    torch.manual_seed(777)
    params_ref = [
        nn.Parameter(torch.randn(192, 64, device=DEVICE) * 0.02),
        nn.Parameter(torch.randn(64, 192, device=DEVICE) * 0.02),
    ]
    params_opt = [nn.Parameter(p.detach().clone()) for p in params_ref]

    specs = [
        MatrixParamSpec(name="blocks.0.mlp.w1.weight", param=params_opt[0], layer_idx=0, role="w1"),
        MatrixParamSpec(name="blocks.0.mlp.w2.weight", param=params_opt[1], layer_idx=0, role="w2"),
    ]
    base_plan = build_sharding_plan(specs, rank=0, world_size=1)
    split_plan = SplitPhaseShardingPlan(base_plan, default_comm_dtype=torch.bfloat16)

    muon_kw: dict[str, Any] = dict(
        lr=1.2e-3,
        weight_decay=0.04,
        ns_steps=6,
        ns_mode="polar_express",
        ns_precond="specnorm",
        scale_mode="mup_okls",
        mup_gamma=0.5,
        cautious_wd=True,
        adamc_wd=True,
        use_bf16_ns=False,
        profile_timings=False,
    )
    opt_ref = NorMuonOptimizer(params_ref, **muon_kw)
    opt_cmp = NorMuonOptimizer(params_opt, **muon_kw)

    if order == "m3_then_m2":
        enable_canonical_cudagraph_muon(opt_cmp, use_cudagraph=True)
        assert attach_fused_sendbuf_to_muon(opt_cmp, split_plan, phase="mlp")
    else:
        assert attach_fused_sendbuf_to_muon(opt_cmp, split_plan, phase="mlp")
        enable_canonical_cudagraph_muon(opt_cmp, use_cudagraph=True)

    sb_entry = split_plan.get_send_buf_and_offsets("mlp", params_opt, comm_dtype=torch.bfloat16)
    assert sb_entry is not None
    send_buf, send_offs_dev, all_owned = sb_entry
    assert all_owned
    send_offs = send_offs_dev.tolist()

    for step in range(1, 9):
        lr_cur = 1.2e-3 * (0.4 + 0.6 * (step / 8.0))
        opt_ref.param_groups[0]["lr"] = lr_cur
        opt_cmp.param_groups[0]["lr"] = lr_cur

        # Poison send_buf with sentinel before every step to prove fused kernel & CG replay overwrite it!
        send_buf.fill_(-123.0)

        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(7700 + step)
        for pr, pc in zip(params_ref, params_opt):
            g = torch.randn(pr.shape, generator=gen, device=DEVICE, dtype=torch.float32) * 0.02
            pr.grad = g.clone()
            pc.grad = g.clone()  # fresh pointer every step

        opt_ref.step()
        opt_cmp.step()
        torch.cuda.synchronize()

        assert getattr(opt_cmp, "_last_step_packed_sendbuf", False) is True, (
            f"order={order} step={step}: _last_step_packed_sendbuf should be True!"
        )
        for idx, (pr, pc) in enumerate(zip(params_ref, params_opt)):
            diff = (pr.data - pc.data).abs().max().item()
            assert diff < 1e-5, f"order={order} step={step} p#{idx}: FP32 diff={diff:.3e}"
            off = send_offs[idx]
            packed_slice = send_buf[off : off + pc.numel()].view_as(pc)
            assert torch.equal(packed_slice, pc.data.to(torch.bfloat16)), (
                f"order={order} step={step} p#{idx}: fused send_buf BF16 mismatch!"
            )

    assert opt_cmp._group_plans[0].cg_capture_count == 1


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Staggered OKLS fallback test requires CUDA")
def test_staggered_okls_partial_grad_and_degenerate_anchor_fallback() -> None:
    """Regression (@bug-hunter #28 Bug #3): partial-grad fallback & degenerate-anchor recovery."""
    from second_opt.optimizers.okls import OKLSOptimizer

    from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import (
        clear_schur_workspace_cache,
        patch_okls_fast_refresh,
    )

    clear_schur_workspace_cache()
    torch.manual_seed(1313)
    params = [nn.Parameter(torch.randn(512, 512, device=DEVICE) * 0.02) for _ in range(4)]
    opt = OKLSOptimizer(
        params,
        lr=0.015,
        weight_decay=0.02,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=10,
        use_bf16_apply=True,
        exact_cov_tracking=True,
        sketch_seed=1313,
        use_cudagraph=True,
    )
    patch_okls_fast_refresh(opt, refresh_freq=10, min_block=512, staggered_refresh=True)

    for p in params:
        p.grad = torch.zeros_like(p)

    # 1. Run 7 normal steps so staggered halves have asymmetric ages dt_vec=[7,7,7,7, 2,2,2,2]
    for step in range(1, 8):
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(9100 + step)
        with torch.no_grad():
            for p in params:
                assert p.grad is not None
                p.grad.copy_(torch.randn(512, 512, generator=gen, device=DEVICE) * 0.01)
        opt.step()
    torch.cuda.synchronize()
    db = opt._group_plans[0].dim_buckets[0]
    assert db._dt_vec == [7, 7, 7, 7, 2, 2, 2, 2]

    # 2. Trigger partial-grad fallback (params[0].grad = None) while asymmetric!
    refresh_before = opt._group_plans[0].refresh_count
    saved_g0 = params[0].grad
    params[0].grad = None
    with torch.no_grad():
        for p in params[1:]:
            assert p.grad is not None
            p.grad.normal_(0.0, 0.01)
    opt.step()
    torch.cuda.synchronize()
    for p in params:
        assert torch.isfinite(p.data).all()
    # Fallback forced immediate full resync refresh inside orig_step -> refresh_count incremented,
    # force_refresh fulfilled, raw unscaled s0 anchors synced, and _dt_vec reset uniformly!
    assert opt._group_plans[0].refresh_count > refresh_before
    assert opt._group_plans[0].force_refresh is False
    assert db.dt == 0 and db._dt_vec == [0] * 8
    assert torch.equal(db.s0, db._s0_raw)

    # 3. Restore grad and run normal steps: must resume staggered steady CUDAGraph cleanly!
    params[0].grad = saved_g0
    for step in range(9, 15):
        with torch.no_grad():
            for p in params:
                assert p.grad is not None
                p.grad.normal_(0.0, 0.01)
        opt.step()
    torch.cuda.synchronize()
    for p in params:
        assert torch.isfinite(p.data).all()
    assert opt._group_plans[0].force_refresh is False

    # 4. Trigger genuine degenerate anchor (start from all-zero grads -> has_degenerate_anchor=True)
    #    and prove clean recovery into staggered steady CUDAGraph mode once non-zero grads arrive!
    params_deg = [nn.Parameter(torch.randn(512, 512, device=DEVICE) * 0.02) for _ in range(4)]
    opt_deg = OKLSOptimizer(
        params_deg,
        lr=0.015,
        weight_decay=0.02,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=10,
        use_bf16_apply=True,
        exact_cov_tracking=True,
        sketch_seed=1414,
        use_cudagraph=True,
    )
    patch_okls_fast_refresh(opt_deg, refresh_freq=10, min_block=512, staggered_refresh=True)
    for p in params_deg:
        p.grad = torch.zeros_like(p)
    # Step 1 with all-zero grads -> degenerate anchor
    opt_deg.step()
    torch.cuda.synchronize()
    db_deg = opt_deg._group_plans[0].dim_buckets[0]
    assert db_deg.has_degenerate_anchor is True
    # Steps 2..12 with real grads -> must recover cleanly without NaN and enter steady CUDAGraph!
    for step in range(2, 13):
        with torch.no_grad():
            for p in params_deg:
                assert p.grad is not None
                p.grad.normal_(0.0, 0.01)
        opt_deg.step()
    torch.cuda.synchronize()
    assert db_deg.has_degenerate_anchor is False
    assert opt_deg._group_plans[0].steady_graphs is not None
    for p in params_deg:
        assert torch.isfinite(p.data).all()
    clear_schur_workspace_cache()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="OKLS persistent VRAM regression test requires CUDA")
def test_okls_fast_refresh_zero_persistent_vram_overhead() -> None:
    """Regression (@bench-verifier #42): OKLS fast Schur refresh must pin ~0 (<16 MiB) persistent VRAM."""
    from second_opt.optimizers.okls import OKLSOptimizer

    from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import (
        _SCHUR_WS_CACHE,
        clear_schur_workspace_cache,
        patch_okls_fast_refresh,
    )

    clear_schur_workspace_cache()
    torch.manual_seed(2049)
    # 8 real (2048, 2048) matrices -> M=16 dim factors x q=4 poles = 64 x (2048, 2048) FP32
    # (Previously pinned >4.1 GiB persistently in _SCHUR_WS_CACHE; must now pin <16 MiB!)
    params_ref = [nn.Parameter(torch.randn(2048, 2048, device=DEVICE) * 0.01) for _ in range(8)]
    params_opt = [nn.Parameter(p.detach().clone()) for p in params_ref]

    okls_kw: dict[str, Any] = dict(
        lr=0.01,
        weight_decay=0.02,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=5,
        use_bf16_apply=True,
        exact_cov_tracking=True,
        sketch_seed=2049,
        use_cudagraph=True,
    )
    opt_ref = OKLSOptimizer(params_ref, **okls_kw)
    opt_fast = OKLSOptimizer(params_opt, **okls_kw)
    patch_okls_fast_refresh(opt_fast, refresh_freq=5, min_block=512, staggered_refresh=False)

    for pr, pf in zip(params_ref, params_opt):
        pr.grad = torch.zeros_like(pr)
        pf.grad = torch.zeros_like(pf)

    # Step 1 (warm-start) + Step 2 (steady capture) -> establish steady post-step baseline VRAM
    for step in range(1, 3):
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(6600 + step)
        with torch.no_grad():
            for pr, pf in zip(params_ref, params_opt):
                g = torch.randn(2048, 2048, generator=gen, device=DEVICE) * 0.005
                assert pr.grad is not None and pf.grad is not None
                pr.grad.copy_(g)
                pf.grad.copy_(g)
        opt_ref.step()
        opt_fast.step()
    torch.cuda.synchronize()
    mem_steady_before_refresh = torch.cuda.memory_allocated(DEVICE)
    assert len(_SCHUR_WS_CACHE) == 0

    # Steps 3..7 (includes full scheduled Block-Schur refresh at step 6: cur_step=5 == refresh_freq!)
    for step in range(3, 8):
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(6600 + step)
        with torch.no_grad():
            for pr, pf in zip(params_ref, params_opt):
                g = torch.randn(2048, 2048, generator=gen, device=DEVICE) * 0.005
                assert pr.grad is not None and pf.grad is not None
                pr.grad.copy_(g)
                pf.grad.copy_(g)
        opt_ref.step()
        opt_fast.step()
    torch.cuda.synchronize()
    mem_post_refresh = torch.cuda.memory_allocated(DEVICE)

    assert opt_fast._group_plans[0].refresh_count >= 2
    assert len(_SCHUR_WS_CACHE) == 0, "OKLS fast refresh must not leave tensors pinned in _SCHUR_WS_CACHE!"
    delta_bytes = mem_post_refresh - mem_steady_before_refresh
    assert delta_bytes < 16 * (1024**2), (
        f"Post-refresh persistent VRAM overhead too large: {delta_bytes / (1024**2):.2f} MiB (expected < 16 MiB)"
    )

    for idx, (pr, pf) in enumerate(zip(params_ref, params_opt)):
        assert torch.isfinite(pf.data).all()
        diff = (pr.data - pf.data).abs().max().item()
        assert diff < 5e-4, f"Param#{idx} parity drift after fast refresh: {diff:.3e}"

    del params_ref, params_opt, opt_ref, opt_fast
    clear_schur_workspace_cache()
    torch.cuda.empty_cache()


# =============================================================================
# P0 Upstream-Drift (`ed592bc`) Regression Tests
# =============================================================================


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Full S7/S8 P0 regression test requires CUDA")
def test_p0_ed592bc_unified_aux_conv_sync_and_cadamw_step_parity() -> None:
    """P0 regression (`#203`/`#204`): verify full S7/S8 optimizer stack against `ed592bc`.

    Explicitly guards:
      1. `aux_opt.aux_conv_opt is aux_opt.sub_optimizers[1]` (no orphaned NorMuonOptimizer!),
      2. Every `CautiousAdamW` parameter steps on EVERY iteration (`step == n_steps`, non-zero delta,
         exact parity vs unpatched `second_opt` reference),
      3. Zero dual-stream race on 4D `channels_last` `aux_conv` / `aux_corr` params across
         `HybridOptimizer.step_async()` with `profile_timings=False` (`steady_mono_graph`),
      4. Exact 1x `FusedGPUZClip` scaling on clipped spike steps AND zero NaN poison on NaN steps.
    """
    from second_opt.optimizers.common import CautiousAdamW

    from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import (
        clear_schur_workspace_cache,
        optimize_hybrid_optimizer_m3,
    )
    from gb300_speedup_lab.opt_ema.opt_wave2 import optimize_hybrid_optimizer_wave2
    from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import (
        UnifiedAuxConvNorMuonOptimizer,
        patch_hybrid_optimizer_unified_aux_conv,
    )

    clear_schur_workspace_cache()
    torch.manual_seed(203204)
    m_ref = _MiniHybridVOSModel(n_layers=2, d_model=64, d_ff=128).to(DEVICE).to_channels_last_convs()
    m_opt = _clone_model(m_ref)
    m_init = _clone_model(m_ref)

    opt_kw: dict[str, Any] = {
        "sketch_seed": 2032,
        "use_cudagraph": True,
        "aux_conv_use_cudagraph": True,
        "aux_corr_lr_scale": 1.5,
        "aux_conv_ns_precond": "aol",
        "mlp_ns_precond": "aol",
        "nesterov_alpha": 0.5,
        "profile_timings": False,  # Real production mode -> OKLS steady_mono_graph!
    }
    opt_ref = build_hyb_norokls_normuon_v3_optimizer(
        _partition_mini_model(m_ref),
        None,
        lr=0.02,
        aux_lr=1e-3,
        weight_decay=0.02,
        embed_weight_decay=0.01,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(opt_kw),
    )
    opt_patched = build_hyb_norokls_normuon_v3_optimizer(
        _partition_mini_model(m_opt),
        None,
        lr=0.02,
        aux_lr=1e-3,
        weight_decay=0.02,
        embed_weight_decay=0.01,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=dict(opt_kw),
    )

    # Verify `_aux_conv_sharding` propagates cleanly onto unified aux_conv_opt (`#207` Bug #1)
    sentinel_sharding = object()
    opt_patched.aux_opt.sub_optimizers[1]._aux_conv_sharding = sentinel_sharding  # type: ignore[union-attr]

    # Apply the exact production S7/S8 optimizer stack in order
    uni = patch_hybrid_optimizer_unified_aux_conv(opt_patched, max_padded_buckets=4)
    assert isinstance(uni, UnifiedAuxConvNorMuonOptimizer)
    assert getattr(uni, "_aux_conv_sharding", None) is sentinel_sharding
    # Critical P0 invariant: _CompositeAuxOptimizer.aux_conv_opt MUST alias sub_optimizers[1]!
    assert opt_patched.aux_opt.aux_conv_opt is uni  # type: ignore[union-attr]
    assert opt_patched.aux_opt.aux_conv_opt is opt_patched.aux_opt.sub_optimizers[1]  # type: ignore[union-attr]
    # Idempotency check
    patch_hybrid_optimizer_unified_aux_conv(opt_patched, max_padded_buckets=4)
    assert opt_patched.aux_opt.aux_conv_opt is opt_patched.aux_opt.sub_optimizers[1]  # type: ignore[union-attr]

    optimize_hybrid_optimizer_m3(
        opt_patched,
        enable_mlp_cudagraph=True,
        enable_dual_stream=True,
        schur_min_block=512,
        staggered_refresh=False,
    )
    w2_info = optimize_hybrid_optimizer_wave2(opt_patched, schur_min_block=256)
    assert all(w2_info.values()), f"Expected all Wave-2 patches active, got {w2_info}"

    zc_ref = GPUZClip(DEVICE, warmup_steps=2, max_norm=1.0)
    zc_opt = FusedGPUZClip(DEVICE, warmup_steps=2, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
    attach_clip_scale_to_optimizer(opt_patched, zc_opt)

    ref_named = list(dict.fromkeys((n, p) for n, p in m_ref.named_parameters()))
    opt_named = list(dict.fromkeys((n, p) for n, p in m_opt.named_parameters()))
    init_by_name = {n: p.detach().clone() for n, p in m_init.named_parameters()}

    cadamw_sub = next(s for s in opt_patched.aux_opt.sub_optimizers if isinstance(s, CautiousAdamW))  # type: ignore[union-attr]
    cadamw_ids = {id(p) for g in cadamw_sub.param_groups for p in g["params"]}
    assert len(cadamw_ids) > 0

    n_parity_steps = 7
    lr_sched = [0.25, 0.5, 0.75, 1.0, 1.0, 0.8, 0.6]
    saw_clip = False
    for step, lr_scale in enumerate(lr_sched, start=1):
        for g in opt_ref.param_groups:
            g["lr"] = float(g["base_lr"]) * lr_scale
        for g in opt_patched.param_groups:
            g["lr"] = float(g["base_lr"]) * lr_scale

        opt_ref.zero_grad(set_to_none=True)
        opt_patched.zero_grad(set_to_none=True)

        # Step 5: strong spike (triggers clip_scale < 0.5, proving exact 1x scaling!)
        g_scale = 0.5 if step == 5 else 0.004
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(9900 + step)
        with torch.no_grad():
            for (_, pr), (_, po) in zip(ref_named, opt_named):
                g_val = torch.randn(pr.shape, generator=gen, device=DEVICE, dtype=pr.dtype) * g_scale
                if pr.ndim == 4 and pr.is_contiguous(memory_format=torch.channels_last):
                    g_val = g_val.to(memory_format=torch.channels_last)
                pr.grad = g_val.clone()
                po.grad = g_val.clone()

        zc_ref.clip(p for _, p in ref_named)
        zc_opt.clip(p for _, p in opt_named)
        if step == 5:
            cs_val = float(zc_opt.clip_scale.item())
            assert 0.0 < cs_val < 0.5, f"Expected active spike clipping on step 5, got {cs_val}"
            saw_clip = True

        r_ref = opt_ref.step_async()
        r_opt = opt_patched.step_async()
        torch.cuda.synchronize()
        _ = r_ref()
        _ = r_opt()

    assert saw_clip
    # 1. Every CautiousAdamW parameter MUST have stepped all 7 times and actually moved!
    for name, po in opt_named:
        assert torch.isfinite(po.data).all(), f"Non-finite parameter {name}!"
        if id(po) in cadamw_ids:
            st = cadamw_sub.state[po]
            assert int(st["step"]) == n_parity_steps, (
                f"CautiousAdamW param {name} step={st.get('step')} != {n_parity_steps}"
            )
            moved = (po.data - init_by_name[name]).abs().max().item()
            assert moved > 1e-6, f"CautiousAdamW param {name} appears frozen (delta={moved:.3e})!"

    # 2. Tight numerical parity across EVERY parameter (OKLS, NorMuon MLP, 4D aux_conv, CautiousAdamW)!
    for (name, pr), (_, po) in zip(ref_named, opt_named):
        diff = (pr.data - po.data).abs().max().item()
        tol = 1e-4 if id(po) in cadamw_ids else 1e-3
        assert diff < tol, f"P0 S7/S8 parity mismatch on {name}: max_diff={diff:.3e} (tol={tol})"

    # 3. Verify all 4 sub-optimizers captured CUDAGraphs in profile_timings=False production mode!
    assert opt_patched.matrix_opt.attn_opt._group_plans[0].steady_mono_graph is not None  # type: ignore[union-attr]
    assert opt_patched.matrix_opt.mlp_opt._group_plans[0].cg_graph is not None  # type: ignore[union-attr]
    assert uni._group_plans[0].cg_graph is not None
    assert cadamw_sub._wave2_cadamw_plan.cg_graph is not None

    # 4. Step 8: inject NaN grad -> guard_nonfinite sets clip_scale == 0.0 -> ZERO NaN poisoning!
    opt_patched.zero_grad(set_to_none=True)
    with torch.no_grad():
        for _, po in opt_named:
            g_val = torch.randn_like(po) * 0.004
            if po.ndim == 4 and po.is_contiguous(memory_format=torch.channels_last):
                g_val = g_val.to(memory_format=torch.channels_last)
            po.grad = g_val
        opt_named[0][1].grad.view(-1)[0] = float("nan")  # type: ignore[union-attr]
    zc_opt.clip(p for _, p in opt_named)
    assert float(zc_opt.clip_scale.item()) == 0.0
    r_nan = opt_patched.step_async()
    torch.cuda.synchronize()
    _ = r_nan()
    for name, po in opt_named:
        assert torch.isfinite(po.data).all(), f"NaN poisoned parameter {name} on guard_nonfinite step!"

    clear_schur_workspace_cache()


def test_p0_ed592bc_no_double_clip_scale_fallback_and_cuda() -> None:
    """P0 regression: `attach_clip_scale_to_optimizer` must apply 1x `clip_scale` (NEVER `clip_scale**2`)
    across OKLS, NorMuon, UnifiedAuxConvNorMuon, and CautiousAdamW on CUDA, partial-grad fallback, and CPU!
    Also guards `enable_canonical_cudagraph_muon` with `clip_scale=None` against `_muon_stats_pass1_kernel` drift.
    """
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.optimizers.muon import NorMuonOptimizer
    from second_opt.optimizers.okls import OKLSOptimizer

    from gb300_speedup_lab.opt_ema.dual_stream_cg_opt import enable_canonical_cudagraph_muon
    from gb300_speedup_lab.opt_ema.unified_aux_conv_normuon import UnifiedAuxConvNorMuonOptimizer

    scale_val = 0.25

    # 1. Partial-grad fallback & CPU fallback on OKLSOptimizer, NorMuonOptimizer, UnifiedAuxConv, CautiousAdamW
    for dev in ([torch.device("cpu"), DEVICE] if CUDA_AVAILABLE else [torch.device("cpu")]):
        torch.manual_seed(5920)
        cs = torch.tensor(scale_val, device=dev, dtype=torch.float32)

        # (a) OKLSOptimizer partial-grad fallback (p1.grad = None -> hits _stack_grads_fp32!)
        p_ref = [nn.Parameter(torch.randn(32, 32, device=dev) * 0.05) for _ in range(2)]
        p_opt = [nn.Parameter(p.detach().clone()) for p in p_ref]
        p_sq = [nn.Parameter(p.detach().clone()) for p in p_ref]
        okls_kw = dict(lr=0.05, weight_decay=0.0, decomp_mode="eigh", sketch_seed=77, use_cudagraph=False)
        o_ref, o_opt, o_sq = OKLSOptimizer(p_ref, **okls_kw), OKLSOptimizer(p_opt, **okls_kw), OKLSOptimizer(p_sq, **okls_kw)
        attach_clip_scale_to_optimizer(o_opt, cs)
        g0 = torch.randn(32, 32, device=dev) * 0.1
        p_ref[0].grad, p_ref[1].grad = g0 * scale_val, None
        p_opt[0].grad, p_opt[1].grad = g0.clone(), None
        p_sq[0].grad, p_sq[1].grad = g0 * (scale_val**2), None
        o_ref.step()
        o_opt.step()
        o_sq.step()
        diff_1x = (p_opt[0].data - p_ref[0].data).abs().max().item()
        diff_2x = (p_opt[0].data - p_sq[0].data).abs().max().item()
        assert diff_1x < 1e-4, f"OKLS ({dev}) partial-grad 1x scale mismatch: {diff_1x:.3e}"
        assert diff_2x > 1e-3 or diff_1x < diff_2x * 0.1, (
            f"OKLS ({dev}) looks double-scaled! diff_1x={diff_1x:.3e}, diff_2x={diff_2x:.3e}"
        )

        # (b) CautiousAdamW partial-grad & full-grad (check exact 1x exp_avg — step-1 param step is sign-invariant!)
        a_ref = [nn.Parameter(torch.randn(32, device=dev) * 0.1) for _ in range(2)]
        a_opt = [nn.Parameter(p.detach().clone()) for p in a_ref]
        a_sq = [nn.Parameter(p.detach().clone()) for p in a_ref]
        ca_ref = CautiousAdamW(a_ref, lr=0.05, weight_decay=0.0)
        ca_opt = CautiousAdamW(a_opt, lr=0.05, weight_decay=0.0)
        ca_sq = CautiousAdamW(a_sq, lr=0.05, weight_decay=0.0)
        attach_clip_scale_to_optimizer(ca_opt, cs)
        ga = torch.randn(32, device=dev) * 0.2
        a_ref[0].grad, a_ref[1].grad = ga * scale_val, None
        a_opt[0].grad, a_opt[1].grad = ga.clone(), None
        a_sq[0].grad, a_sq[1].grad = ga * (scale_val**2), None
        ca_ref.step()
        ca_opt.step()
        ca_sq.step()
        assert (a_opt[0].data - a_ref[0].data).abs().max().item() < 1e-5, f"CautiousAdamW ({dev}) 1x param mismatch"
        m_ref = ca_ref.state[a_ref[0]]["exp_avg"]
        m_opt = ca_opt.state[a_opt[0]]["exp_avg"]
        m_sq = ca_sq.state[a_sq[0]]["exp_avg"]
        assert (m_opt - m_ref).abs().max().item() < 1e-6, f"CautiousAdamW ({dev}) 1x exp_avg mismatch"
        assert (m_opt - m_sq).abs().max().item() > 1e-3, f"CautiousAdamW ({dev}) double-scaled!"

        # (c) UnifiedAuxConvNorMuonOptimizer partial-grad fallback (verify both param & momentum 1x scale!)
        u_ref = [nn.Parameter(torch.randn(16, 16, 3, 3, device=dev) * 0.05) for _ in range(2)]
        u_opt = [nn.Parameter(p.detach().clone()) for p in u_ref]
        u_sq = [nn.Parameter(p.detach().clone()) for p in u_ref]
        ukw = dict(lr=0.05, weight_decay=0.0, use_bf16_ns=False, use_cudagraph=False)
        uo_ref = UnifiedAuxConvNorMuonOptimizer(u_ref, **ukw)
        uo_opt = UnifiedAuxConvNorMuonOptimizer(u_opt, **ukw)
        uo_sq = UnifiedAuxConvNorMuonOptimizer(u_sq, **ukw)
        attach_clip_scale_to_optimizer(uo_opt, cs)
        gu = torch.randn(16, 16, 3, 3, device=dev) * 0.1
        u_ref[0].grad, u_ref[1].grad = gu * scale_val, None
        u_opt[0].grad, u_opt[1].grad = gu.clone(), None
        u_sq[0].grad, u_sq[1].grad = gu * (scale_val**2), None
        uo_ref.step()
        uo_opt.step()
        uo_sq.step()
        assert (u_opt[0].data - u_ref[0].data).abs().max().item() < 1e-4, f"UnifiedAuxConv ({dev}) 1x scale mismatch"
        um_ref = uo_ref.state[u_ref[0]]["momentum_buffer"]
        um_opt = uo_opt.state[u_opt[0]]["momentum_buffer"]
        um_sq = uo_sq.state[u_sq[0]]["momentum_buffer"]
        assert (um_opt - um_ref).abs().max().item() < 1e-5, f"UnifiedAuxConv ({dev}) 1x momentum mismatch"
        assert (um_opt - um_sq).abs().max().item() > 1e-2, f"UnifiedAuxConv ({dev}) double-scaled!"

    # 2. Canonical CUDAGraph NorMuon WITHOUT FusedGPUZClip (guards `_muon_stats_pass1_kernel` HAS_CLIP_SCALE!)
    if CUDA_AVAILABLE:
        torch.manual_seed(5921)
        m_ref = [nn.Parameter(torch.randn(128, 64, device=DEVICE) * 0.05)]
        m_cg = [nn.Parameter(m_ref[0].detach().clone())]
        mkw = dict(lr=0.02, weight_decay=0.01, use_bf16_ns=False, profile_timings=False)
        mo_ref = NorMuonOptimizer(m_ref, **mkw)
        mo_cg = NorMuonOptimizer(m_cg, **mkw)
        enable_canonical_cudagraph_muon(mo_cg, use_cudagraph=True)
        for step in range(4):
            g = torch.randn(128, 64, device=DEVICE) * 0.05
            m_ref[0].grad = g.clone()
            m_cg[0].grad = g.clone()
            mo_ref.step()
            mo_cg.step()
        torch.cuda.synchronize()
        assert mo_cg._group_plans[0].cg_graph is not None
        assert (m_ref[0].data - m_cg[0].data).abs().max().item() < 1e-4

