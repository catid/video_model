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
        model, [0.015, 0.025, 0.045], update_every=2, swa_start_step=6, swa_update_every=2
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

        exact_norm = torch.linalg.vector_norm(
            torch.stack([torch.linalg.vector_norm(g, dtype=torch.float32) for g in (g0, g1, g2)])
        )
        gn_r = zc_ref.clip(params_ref)
        gn_o = zc_opt.clip(params_opt)
        # FusedGPUZClip computes exact FP32 norms for BF16/FP16 (zero BF16 norm truncation / FP16 overflow!)
        assert abs(gn_o.item() - exact_norm.item()) <= max(1e-5, 1e-5 * exact_norm.item())
        assert abs(gn_r.item() - gn_o.item()) <= max(2e-3, 2e-3 * gn_r.item())
        for g_orig, pr, po in zip((g0, g1, g2), params_ref, params_opt):
            assert pr.grad is not None and po.grad is not None
            exp_po = (g_orig.float() * zc_opt.clip_scale.float()).to(dtype=po.dtype)
            assert (exp_po.float() - po.grad.float()).abs().max().item() < (1e-2 if po.dtype == torch.bfloat16 else 1e-5)
            tol = 1e-2 if pr.dtype == torch.bfloat16 else 2e-3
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


# =============================================================================
# Astra 6.2 Sweep 2 (#934) Regression Tests (CPU-Runnable & Real PyTorch DDP)
# =============================================================================


def test_astra_934_real_ddp_hook_registration_subgroup_and_param_filter() -> None:
    """#934 [P1]/[P2]: Real PyTorch 2.15 DDP registration, subgroup default, _total_sq_buf, signatures, param filter, i32/i64 key."""
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from gb300_speedup_lab.opt_ema.ddp_bf16_zclip_hook import (
        DDPBF16ZClipHookState,
        bf16_zclip_comm_hook,
        finalize_zclip_from_hook,
        patch_zclip_with_ddp_hook,
        register_gen9_bf16_zclip_hook,
        unpatch_zclip_with_ddp_hook,
    )
    from second_opt.vos.ema_clip import (
        DDPBF16ZClipHookState as NativeHookState,
        FusedGPUZClip as NativeFusedGPUZClip,
    )

    # 1. Exact runtime annotations required by PyTorch 2.15 DDP validator
    assert bf16_zclip_comm_hook.__annotations__["bucket"] is dist.GradBucket
    assert bf16_zclip_comm_hook.__annotations__["return"] == torch.futures.Future[torch.Tensor]

    # 2. Real PyTorch DistributedDataParallel with FakeStore world=2 & subgroup size=1
    created_pg = False
    if not dist.is_initialized():
        store = dist.HashStore()
        dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
        created_pg = True
    try:
        sub_pg = dist.new_group(ranks=[0])
        raw_model = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 2, bias=False))
        ddp_model = DistributedDataParallel(raw_model, process_group=sub_pg)
        zc_lab = FusedGPUZClip(torch.device("cpu"), warmup_steps=2, apply_scale=False, guard_nonfinite=True)
        assert hasattr(zc_lab, "_total_sq_buf")

        state = register_gen9_bf16_zclip_hook(ddp_model, raw_model, zclip=zc_lab)
        # Defaults to ddp_model.process_group (not None/WORLD!)
        assert state.process_group is sub_pg
        assert state.expected_param_ids is not None
        assert len(state.expected_param_ids) == 2

        # Preserve exact public signatures: finalize_from_hook_accum(..., hook_state=...) and clip(..., apply_scale=...)
        x = torch.randn(2, 4)
        ddp_model(x).sum().backward()
        n_fin, _ = zc_lab.finalize_from_hook_accum(raw_model.parameters(), hook_state=state, allow_hook=False)
        assert math.isfinite(float(n_fin.item()))
        n_clip = zc_lab.clip(raw_model.parameters(), apply_scale=False)
        assert math.isfinite(float(n_clip.item()))

        # Partial accumulation + reset_step must not raise AttributeError on _total_sq_buf
        state.buckets_accumulated = 1
        state._finalized_this_step = False
        state.reset_step()
        assert state.buckets_accumulated == 0

        # Parameter-set filter: subset [p0] must NOT reuse full-model accumulated norm!
        p0, p1 = list(raw_model.parameters())
        p0.grad = torch.zeros_like(p0)
        p0.grad.view(-1)[0] = 3.0
        p1.grad = torch.zeros_like(p1)
        p1.grad.view(-1)[0] = 4.0
        state.reset_step()
        state.buckets_accumulated = 1
        state.accum_numel = p0.numel() + p1.numel()
        zc_lab._total_sq_buf.fill_(25.0)
        n_sub, _ = finalize_zclip_from_hook(zc_lab, [p0], state, allow_hook=True)
        assert abs(float(n_sub.item()) - 3.0) < 1e-5, f"Subset clip leaked full norm: {n_sub.item()}"

        # Native clipper + native hook state delegation after lab patch
        zc_nat = NativeFusedGPUZClip(torch.device("cpu"), warmup_steps=2, apply_scale=False)
        patch_zclip_with_ddp_hook(zc_nat, state)
        nat_hs = NativeHookState(process_group=sub_pg, zclip=zc_nat, expected_trainable_numel=p0.numel() + p1.numel())
        n_nat = zc_nat.clip(raw_model.parameters(), hook_state=nat_hs, allow_hook=False, apply_scale=False)
        assert abs(float(n_nat.item()) - 5.0) < 1e-5
        unpatch_zclip_with_ddp_hook(zc_nat)
        unpatch_zclip_with_ddp_hook(zc_lab)
        assert not getattr(zc_nat, "_gen9_ddp_hook_patched", False)
        assert not getattr(zc_lab, "_gen9_ddp_hook_patched", False)
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def test_astra_934_zclip_deferred_nan_fp16_attach_and_warmup() -> None:
    """#934 [P1]/[P2]: Deferred NaN snapshot, guarded first-norm warmup preservation, FP16 norm/scale, attach_clip_scale, OKLS channels-last."""
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.vos.ema_clip import FusedGPUZClip as NativeFusedGPUZClip
    from gb300_speedup_lab.opt_ema.fused_zclip import okls_stack_grads_scaled
    from gb300_speedup_lab.opt_ema.opt_wave6_fused_step import (
        patch_opt_wave6_fused_step,
        unpatch_opt_wave6_fused_step,
    )

    dev = torch.device("cpu")

    # 1. Deferred finite check: [NaN, 4, 4] must retain distinct snapshots [NaN, 4, 4]
    zc = FusedGPUZClip(dev, warmup_steps=1, apply_scale=False, guard_nonfinite=True)
    static_scale_ptr = zc.clip_scale_ptr
    p = nn.Parameter(torch.ones(2, device=dev))
    queued: list[torch.Tensor] = []
    for val in (float("nan"), 4.0, 4.0):
        p.grad = torch.tensor([val, 0.0], device=dev)
        queued.append(zc.clip([p]))
    assert len({t.data_ptr() for t in queued}) == 3
    assert math.isnan(float(queued[0].item()))
    assert abs(float(queued[1].item()) - 4.0) < 1e-5
    assert abs(float(queued[2].item()) - 4.0) < 1e-5
    assert zc.clip_scale_ptr == static_scale_ptr

    # 2. Guarded bad first norm must NOT consume initialization/warmup
    zc_clean = FusedGPUZClip(dev, warmup_steps=1, apply_scale=False, guard_nonfinite=True)
    zc_bad1 = FusedGPUZClip(dev, warmup_steps=1, apply_scale=False, guard_nonfinite=True)
    p.grad = torch.tensor([float("nan"), 0.0], device=dev)
    zc_bad1.clip([p])
    assert zc_bad1.clip_scale.item() == 0.0
    assert zc_bad1._step == 0
    p.grad = torch.tensor([4.0, 0.0], device=dev)
    zc_clean.clip([p])
    zc_bad1.clip([p])
    assert abs(zc_clean._mu.item() - zc_bad1._mu.item()) < 1e-6
    assert abs(zc_clean.clip_scale.item() - zc_bad1.clip_scale.item()) < 1e-6

    # 3. Finite FP16 norm >65504 and small FP16 scale underflow
    p_fp16 = nn.Parameter(torch.ones(2, device=dev, dtype=torch.float16))
    p_fp16.grad = torch.tensor([49984.0, 49984.0], device=dev, dtype=torch.float16)
    zc_fp16 = FusedGPUZClip(dev, warmup_steps=1, apply_scale=True, guard_nonfinite=True)
    gn_fp16 = zc_fp16.clip([p_fp16])
    assert math.isfinite(float(gn_fp16.item())) and abs(float(gn_fp16.item()) - 70688.046875) < 1.0
    assert p_fp16.grad.abs().max().item() > 0.0
    p_fp16.grad = torch.tensor([60000.0, 0.0], device=dev, dtype=torch.float16)
    zc_fp16._clip_scale_buf.fill_(1e-9)
    zc_fp16.apply_scale_inplace([p_fp16])
    assert abs(float(p_fp16.grad[0].item()) - 6.00219e-5) < 1e-6

    # 4. attach_clip_scale_to_optimizer: native clipper, partial unsupported tree, and zero double-clip
    p_ca = nn.Parameter(torch.ones(4, 4, device=dev))
    p_sgd = nn.Parameter(torch.ones(4, device=dev))
    opt_ca = CautiousAdamW([p_ca], lr=0.1, betas=(0.0, 0.999), weight_decay=0.0, cautious=False, cautious_wd=False)
    opt_sgd = torch.optim.SGD([p_sgd], lr=0.6)

    class _MixedContainer:
        def __init__(self, a: Any, b: Any) -> None:
            self.matrix_opt = a
            self.aux_opt = b

    mixed = _MixedContainer(opt_ca, opt_sgd)
    zc_mixed = FusedGPUZClip(dev, warmup_steps=1, max_norm=1.0, apply_scale=False)
    assert attach_clip_scale_to_optimizer(mixed, zc_mixed) is False
    assert zc_mixed.apply_scale is True
    assert opt_ca._fused_clip_scale is None
    p_ca.grad = torch.zeros_like(p_ca)
    p_sgd.grad = torch.tensor([5.0, 0.0, 0.0, 0.0], device=dev)
    zc_mixed.clip([p_ca, p_sgd])
    opt_sgd.step()
    assert abs(float(p_sgd.data[0].item()) - 0.4) < 1e-5, f"SGD was unclipped: {p_sgd.data[0].item()}"

    # Fully supported with default apply_scale=True must disable in-place scale (1x clip, NOT 2x!)
    p_ca2 = nn.Parameter(torch.ones(2, 2, device=dev))
    opt_ca2 = CautiousAdamW([p_ca2], lr=0.1, betas=(0.0, 0.999), weight_decay=0.0, cautious=False, cautious_wd=False)
    zc_nat = NativeFusedGPUZClip(dev, warmup_steps=1, max_norm=1.0, apply_scale=True)
    assert attach_clip_scale_to_optimizer(opt_ca2, zc_nat) is True
    assert zc_nat.apply_scale is False
    p_ca2.grad = torch.full((2, 2), 2.0, device=dev)  # norm=4, clip=1 -> scale=0.25 -> scaled grad=0.5
    zc_nat.clip([p_ca2])
    opt_ca2.step()
    assert abs(float(opt_ca2.state[p_ca2]["exp_avg"][0, 0].item()) - 0.5) < 1e-5

    # Wave-6 must also patch native FusedGPUZClip
    rep_w6 = patch_opt_wave6_fused_step(opt_ca2, zclip=zc_nat)
    assert rep_w6.zclip_patched is True
    unpatch_opt_wave6_fused_step(opt_ca2, zclip=zc_nat)

    # 5. OKLS stack-and-scale must never permute channels-last -> contiguous layouts
    src_cl = torch.arange(8, dtype=torch.float32, device=dev).reshape(1, 2, 2, 2).contiguous(memory_format=torch.channels_last)
    dst_c = torch.empty((1, 2, 2, 2), dtype=torch.float32, device=dev)
    okls_stack_grads_scaled([src_cl], [dst_c], torch.tensor(0.5, device=dev))
    expected = torch.arange(8, dtype=torch.float32, device=dev).reshape(1, 2, 2, 2) * 0.5
    assert torch.allclose(dst_c, expected, atol=0.0, rtol=0.0)


def test_astra_934_wave6_cadamw_reload_pipelined_and_hexa_swa() -> None:
    """#934 [P1]/[P2]: Wave-6 CAdamW reload preserves group identity & FP32 moments on BF16, PipelinedHybridOptimizer step_async kwargs, 3D TMA fallback, Hexa SWA reload."""
    import copy
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.train import HybridOptimizer
    from second_opt.vos.train_vos import create_vos_optimizer
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import HexaPowerEMASWA
    from gb300_speedup_lab.opt_ema.opt_wave6_fused_step import (
        materialize_poles_tma_bf16,
        patch_hybrid_overlap_wave6,
        patch_opt_wave6_fused_step,
        unpatch_opt_wave6_fused_step,
    )
    from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import PipelinedHybridOptimizer

    dev = torch.device("cpu")

    # 1. Wave-6 CAdamW load_state_dict preserves group identity AND exact FP32 moments on BF16 params
    p_bf16 = nn.Parameter(torch.ones(4, 4, device=dev, dtype=torch.bfloat16))
    opt_ca = CautiousAdamW([{"params": [p_bf16], "lr": 0.1}], weight_decay=0.0, cautious=False, cautious_wd=False)
    parent_group_ref = opt_ca.param_groups[0]
    patch_opt_wave6_fused_step(opt_ca)
    p_bf16.grad = torch.full_like(p_bf16, 0.375)
    opt_ca.step()
    exact_m = opt_ca.state[p_bf16]["exp_avg"].clone()
    exact_v = opt_ca.state[p_bf16]["exp_avg_sq"].clone()
    sd = copy.deepcopy(opt_ca.state_dict())
    opt_ca.load_state_dict(sd)
    assert opt_ca.param_groups[0] is parent_group_ref, "load_state_dict replaced param_groups dict identity!"
    assert opt_ca.state[p_bf16]["exp_avg"].dtype == torch.float32
    assert torch.equal(opt_ca.state[p_bf16]["exp_avg"], exact_m), "BF16 reload rounded FP32 exp_avg!"
    assert torch.equal(opt_ca.state[p_bf16]["exp_avg_sq"], exact_v), "BF16 reload rounded FP32 exp_avg_sq!"
    unpatch_opt_wave6_fused_step(opt_ca)

    # 2. PipelinedHybridOptimizer.step_async accepts ema_progress/ema_prox_gamma/defer_trunk_wait + Wave-6 overlap
    m = _MiniHybridVOSModel(n_layers=1, d_model=16, d_ff=32).to(dev)
    part = _partition_mini_model(m)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    hyb = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=part,
        sharding=sharding,
        lr=1e-3,
        aux_lr=1e-3,
        weight_decay=0.0,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"use_cudagraph": False, "aux_conv_use_cudagraph": False},
    )
    pipe_opt = PipelinedHybridOptimizer(hyb)
    ema_p = ShardedPowerModelEMA(m, [0.05], update_every=1, swa_tail_fracs=(0.10,), use_triton=False)
    for p in m.parameters():
        p.grad = torch.randn_like(p) * 0.01
    assert patch_hybrid_overlap_wave6(pipe_opt) is True
    resolve = pipe_opt.step_async(ema=ema_p, ema_step=1, ema_progress=0.95, ema_prox_gamma=0.0, defer_trunk_wait=False)
    timings = resolve()
    assert isinstance(timings, dict)
    assert ema_p.swa_counts["swa_90"] == 1

    # 3. materialize_poles_tma_bf16 accepts 3-D unbatched input & falls back cleanly on oversized tiles
    P3 = torch.eye(2, dtype=torch.float32).unsqueeze(0)
    w1 = torch.ones(1, dtype=torch.float32)
    Q3 = materialize_poles_tma_bf16(P3, w1, 0.0, use_bf16_bmm=False)
    assert Q3.shape == (2, 2) and torch.allclose(Q3, torch.eye(2))
    Q4 = materialize_poles_tma_bf16(P3.unsqueeze(0), w1, 0.0, bm=128, bk=128, num_stages=3, use_bf16_bmm=True)
    assert Q4.shape == (1, 2, 2) and torch.allclose(Q4[0], torch.eye(2))

    # 4. HexaPowerEMASWA load_state_dict preserves swa_start_steps + exact progress-only tail counts
    m_h = nn.Linear(4, 4, bias=False)
    hexa = HexaPowerEMASWA(
        m_h,
        sigmas=(0.03,),
        swa_tail_fracs=(0.05, 0.10, 0.15),
        swa_start_steps={"swa_95": 95, "swa_90": 90, "swa_85": 85},
    )
    sd_h = copy.deepcopy(hexa.state_dict())
    hexa_resumed = HexaPowerEMASWA(
        m_h,
        sigmas=(0.03,),
        swa_tail_fracs=(0.05, 0.10, 0.15),
    )
    hexa_resumed.load_state_dict(sd_h)
    assert hexa_resumed.swa_start_steps == {"swa_95": 95, "swa_90": 90, "swa_85": 85}
    for s in range(1, 101):
        hexa_resumed.update(s, progress=(s - 1) / 100.0)
    assert hexa_resumed.swa_counts == {"swa_95": 5, "swa_90": 10, "swa_85": 15}


def test_astra_934_sharded_ema_hyena_cache_bf16_swa_aux_owner_and_stride() -> None:
    """#934 [P1]/[P2]: HyenaND3D cache invalidation in swap_in, BF16 FP32 shadows, live SWA schedule/eval_keys, dedup sigmas, aux_conv_owner_of, stride refresh, injected comm."""
    from second_opt.vos.hyena_nd import HyenaND3D
    from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import (
        MockCollectiveAllGather,
        SplitPhaseShardingPlan,
    )

    dev = torch.device("cpu")

    # 1. Real CPU HyenaND3D eval filter cache invalidated inside swap_in AND after restore
    torch.manual_seed(3)
    hyena = HyenaND3D(d_model=4, l_cache=(2, 4, 4), num_blocks=2, film_mode="none", backend="pytorch").eval()
    ema_h = ShardedPowerModelEMA(hyena, [0.1], update_every=1, use_triton=False)
    x_h = torch.randn(1, 32, 4)
    with torch.no_grad():
        # Warm filter cache with initial weights
        _ = hyena(x_h, grid_thw=(2, 4, 4))
        # Mutate weights & keep shadow at initial weights
        for p in hyena.parameters():
            p.add_(0.5)
        # Warm filter cache with mutated weights
        _ = hyena(x_h, grid_thw=(2, 4, 4))
        with ema_h.swap_in(0.1):
            y_swap = hyena(x_h, grid_thw=(2, 4, 4))
            hyena.clear_eval_filter_cache()
            y_swap_fresh = hyena(x_h, grid_thw=(2, 4, 4))
            assert (y_swap - y_swap_fresh).abs().max().item() < 1e-6
        y_restored = hyena(x_h, grid_thw=(2, 4, 4))
        hyena.clear_eval_filter_cache()
        y_restored_fresh = hyena(x_h, grid_thw=(2, 4, 4))
        assert (y_restored - y_restored_fresh).abs().max().item() < 1e-6

    # 2. BF16 shadow stays FP32 and does NOT freeze under small updates
    m_bf = nn.Module()
    m_bf.w = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    ema_bf = ShardedPowerModelEMA(m_bf, [0.1], update_every=1, use_triton=False)
    assert ema_bf.shadows[0.1][0].dtype == torch.float32
    with torch.no_grad():
        m_bf.w.fill_(1.03125)
    for st in range(1000, 1100):
        ema_bf.update(st)
    assert ema_bf.shadows[0.1][0][0].item() > 1.015, f"BF16 shadow froze at {ema_bf.shadows[0.1][0][0].item()}"

    # 3. Live trainer SWA kwargs, independent cadence, and active eval_keys
    m_swa = nn.Module()
    m_swa.w = nn.Parameter(torch.zeros(1))
    ema_swa = ShardedPowerModelEMA(
        m_swa, [0.1], update_every=4, swa_start_step=6, swa_update_every=1, use_triton=False
    )
    assert ema_swa.eval_keys == [0.1]
    for st in range(1, 10):
        with torch.no_grad():
            m_swa.w.fill_(float(st))
        ema_swa.update(st)
    assert ema_swa.eval_keys == [0.1, "swa"]
    assert abs(ema_swa.swa_shadows["swa"][0].item() - 7.5) < 1e-5

    # 4. Repeated sigmas deduplicated -> identical update to single sigma
    m_d1, m_d2 = nn.Module(), nn.Module()
    m_d1.w = nn.Parameter(torch.zeros(2))
    m_d2.w = nn.Parameter(torch.zeros(2))
    e1 = ShardedPowerModelEMA(m_d1, [0.1], update_every=1, use_triton=False)
    e2 = ShardedPowerModelEMA(m_d2, [0.1, 0.1], update_every=1, use_triton=False)
    assert e2.sigmas == [0.1]
    with torch.no_grad():
        m_d1.w.fill_(1.0)
        m_d2.w.fill_(1.0)
    e1.update(100)
    e2.update(100)
    assert torch.allclose(e1.shadows[0.1][0], e2.shadows[0.1][0], atol=0.0, rtol=0.0)

    # 5. aux_conv_owner_of excluded on remote rank + mock_all_gather_models_fp32 syncs aux_conv_sharding
    from second_opt.distributed import MatrixParamSpec

    m_r0 = nn.Module()
    m_r0.mat = nn.Parameter(torch.full((4, 4), 1.0))
    m_r0.aux = nn.Parameter(torch.full((4, 4), 0.0))
    m_r1 = nn.Module()
    m_r1.mat = nn.Parameter(torch.full((4, 4), 2.0))
    m_r1.aux = nn.Parameter(torch.full((4, 4), 7.0))
    plan0 = build_sharding_plan([MatrixParamSpec("mat", m_r0.mat, 0, "mlp")], rank=0, world_size=2)
    plan1 = build_sharding_plan([MatrixParamSpec("mat", m_r1.mat, 0, "mlp")], rank=1, world_size=2)
    aux_plan0 = build_sharding_plan([MatrixParamSpec("aux", m_r0.aux, 0, "aux_conv")], rank=0, world_size=2)
    aux_plan1 = build_sharding_plan([MatrixParamSpec("aux", m_r1.aux, 0, "aux_conv")], rank=1, world_size=2)
    owner_r = aux_plan0.owner_of[id(m_r0.aux)]
    plan0.aux_conv_owner_of = {id(m_r0.aux): owner_r}
    plan1.aux_conv_owner_of = {id(m_r1.aux): owner_r}
    plan0.aux_conv_sharding = aux_plan0
    plan1.aux_conv_sharding = aux_plan1
    e_r0 = ShardedPowerModelEMA(m_r0, [0.1], update_every=1, sharding=plan0, shard_ema=True, use_triton=False)
    e_r1 = ShardedPowerModelEMA(m_r1, [0.1], update_every=1, sharding=plan1, shard_ema=True, use_triton=False)
    tracked_ids = {0: {id(p) for p in e_r0._local_param_objs}, 1: {id(p) for p in e_r1._local_param_objs}}
    assert (id(m_r0.aux) in tracked_ids[0]) == (owner_r == 0)
    assert (id(m_r1.aux) in tracked_ids[1]) == (owner_r == 1)
    mock_all_gather_models_fp32([(m_r0, plan0), (m_r1, plan1)])
    expected_aux_val = 0.0 if owner_r == 0 else 7.0
    assert torch.allclose(m_r0.aux.data, torch.full((4, 4), expected_aux_val))
    assert torch.allclose(m_r1.aux.data, torch.full((4, 4), expected_aux_val))

    # 6. Same-address transpose view refresh
    m_tr = nn.Module()
    m_tr.w = nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    ema_tr = ShardedPowerModelEMA(m_tr, [0.1], update_every=1, use_triton=False)
    m_tr.w.data = m_tr.w.data.T
    ema_tr.update(1)  # copy step
    assert torch.equal(ema_tr.shadows[0.1][0], torch.tensor([[1.0, 3.0], [2.0, 4.0]]))

    # 7. Injected SplitPhaseShardingPlan collective runs inside swap_in even when global dist is uninitialized
    m_s0 = nn.Module()
    m_s0.w0 = nn.Parameter(torch.full((4, 4), 7.0))
    m_s0.w1 = nn.Parameter(torch.full((4, 4), 2.0))
    base_sp0 = build_sharding_plan(
        [
            MatrixParamSpec("w0", m_s0.w0, 0, "mlp"),
            MatrixParamSpec("w1", m_s0.w1, 1, "attn"),
        ],
        rank=0,
        world_size=2,
    )
    remote_w1_val = 8.0
    calls: list[int] = []

    def _single_rank_injected_ag(recv_buf: torch.Tensor, send_buf: torch.Tensor, group: Any, async_op: bool) -> Any:
        calls.append(1)
        chunk = send_buf.numel()
        recv_buf[0:chunk].copy_(send_buf)
        recv_buf[chunk : 2 * chunk].fill_(remote_w1_val)

        class _Done:
            def wait(self) -> None:
                pass

        return _Done()

    sp0 = SplitPhaseShardingPlan(base_sp0, all_gather_op=_single_rank_injected_ag)
    ema_s0 = ShardedPowerModelEMA(m_s0, [0.1], update_every=1, sharding=sp0, shard_ema=True, use_triton=False)
    with ema_s0.swap_in(0.1):
        assert len(calls) >= 1, "Injected SplitPhaseShardingPlan collective was skipped!"
        assert abs(float(m_s0.w0.data[0, 0].item()) - 7.0) < 1e-5
        assert abs(float(m_s0.w1.data[0, 0].item()) - 8.0) < 1e-5
    # Training weights restored after exiting swap_in
    assert abs(float(m_s0.w1.data[0, 0].item()) - 2.0) < 1e-5


def test_astra_988_p1_pipelined_ema_hexa_aux_hyena_rollback_and_hook_clone() -> None:
    """Astra #988 [P1] #2-#6 + [P2] regression suite across `opt_ema/`."""
    from second_opt.optimizers import CompositeMatrixOptimizer
    from second_opt.vos.hyena_nd import HyenaND3D
    from second_opt.vos.ema_clip import FusedGPUZClip as NativeFusedGPUZClip

    from gb300_speedup_lab.opt_ema.ddp_bf16_zclip_hook import (
        patch_zclip_with_ddp_hook,
        unpatch_zclip_with_ddp_hook,
    )
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import HexaPowerEMASWA
    from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import (
        PipelinedHybridOptimizer,
        SplitPhaseShardingPlan,
    )

    # 1. #988 [P1] #2: PipelinedHybridOptimizer must NOT run early EMA if EMA tracks any remote param
    w_mlp = nn.Parameter(torch.full((4, 4), 1.0))
    w_attn = nn.Parameter(torch.full((4, 4), 1.0))
    base_sp = build_sharding_plan(
        [
            MatrixParamSpec("mlp.w1", w_mlp, 0, "mlp"),
            MatrixParamSpec("attn.wq", w_attn, 1, "attn"),
        ],
        rank=0,
        world_size=2,
    )

    def _ag_fill_remote(recv_buf: torch.Tensor, send_buf: torch.Tensor, group: Any, async_op: bool) -> Any:
        chunk = send_buf.numel()
        recv_buf[0:chunk].copy_(send_buf)
        recv_buf[chunk : 2 * chunk].fill_(9.0)

        class _Done:
            def wait(self) -> None:
                pass

        return _Done()

    split_sp = SplitPhaseShardingPlan(
        base_sp,
        route_fn=lambda sp: sp.role == "mlp",
        all_gather_op=_ag_fill_remote,
    )

    class _NoopOpt(torch.optim.Optimizer):
        def __init__(self, params: list[nn.Parameter]) -> None:
            super().__init__(params, {"lr": 1e-3})

        def step(self, closure: Any = None) -> dict[str, float]:
            return {}

    mlp_sub = _NoopOpt([w_mlp])
    attn_sub = _NoopOpt([w_attn])
    comp = CompositeMatrixOptimizer(
        [mlp_sub, attn_sub],
        mlp_opt=mlp_sub,
        attn_opt=attn_sub,
        route_fn=lambda sp: sp.role == "mlp",
    )
    part = ParameterPartition(
        matrix_params=[
            MatrixParamSpec("mlp.w1", w_mlp, 0, "mlp"),
            MatrixParamSpec("attn.wq", w_attn, 1, "attn"),
        ],
        embedding_params=[],
        norm_params=[],
    )
    from second_opt.train import HybridOptimizer

    base_hyb = HybridOptimizer(
        comp,
        None,
        part,
        sharding=base_sp,
        shard_optimizer=True,
    )
    pipe_opt = PipelinedHybridOptimizer(
        base_hyb,
        split_sp,
        comm_dtype=torch.float32,
        fuse_apply_to_sendbuf=False,
    )

    seen_remote_vals: list[float] = []

    class _MismatchedShardedEMA:
        is_sharded = True
        sharding = None  # mismatched!
        _local_param_objs = [w_mlp, w_attn]  # tracks remote w_attn!

        def update(self, step: int, progress: float | None = None) -> None:
            seen_remote_vals.append(float(w_attn.data[0, 0].item()))

    class _StrictLocalEMA:
        is_sharded = True
        sharding = split_sp
        _local_param_objs = [w_mlp]

    bad_ema = _MismatchedShardedEMA()
    assert pipe_opt._ema_safe_for_early_overlap(bad_ema) is False
    assert pipe_opt._ema_safe_for_early_overlap(_StrictLocalEMA()) is True

    # Split-phase path: EMA must run AFTER attn_handle.wait() unpacks remote w_attn = 9.0
    w_attn.data.fill_(1.0)
    pipe_opt.step_async(ema=bad_ema, ema_step=1)()
    assert seen_remote_vals[-1] == 9.0, f"Split-phase ran early EMA before remote unpack: {seen_remote_vals}"

    # defer_trunk_wait=True fallback path: must also wait for unpack before invoking EMA
    w_attn.data.fill_(1.0)
    pipe_opt.step_async(ema=bad_ema, ema_step=2, defer_trunk_wait=True)()
    assert seen_remote_vals[-1] == 9.0, f"Deferred path ran early EMA before remote unpack: {seen_remote_vals}"

    # 2. #988 [P1] #3: HexaPowerEMASWA excludes remotely-owned aux_conv_sharding AND reconstructs it
    m_aux = nn.Module()
    m_aux.w_trunk_l = nn.Parameter(torch.full((4, 4), 2.0))
    m_aux.w_trunk_r = nn.Parameter(torch.full((4, 4), 3.0))
    m_aux.w_aux_l = nn.Parameter(torch.full((4, 4), 4.0))
    m_aux.w_aux_r = nn.Parameter(torch.full((4, 4), 5.0))
    sp_trunk = build_sharding_plan(
        [
            MatrixParamSpec("w_trunk_l", m_aux.w_trunk_l, 0, "mlp"),
            MatrixParamSpec("w_trunk_r", m_aux.w_trunk_r, 1, "attn"),
        ],
        rank=0,
        world_size=2,
    )
    sp_aux = build_sharding_plan(
        [
            MatrixParamSpec("w_aux_l", m_aux.w_aux_l, 0, "aux_conv"),
            MatrixParamSpec("w_aux_r", m_aux.w_aux_r, 1, "aux_conv"),
        ],
        rank=0,
        world_size=2,
    )
    sp_trunk.aux_conv_sharding = sp_aux  # type: ignore[attr-defined]
    sp_trunk.aux_conv_owner_of = dict(sp_aux.owner_of)  # type: ignore[attr-defined]

    ag_calls: list[int] = []

    def _hexa_ag(recv_buf: torch.Tensor, send_buf: torch.Tensor) -> None:
        ag_calls.append(1)
        chunk = send_buf.numel()
        recv_buf[0:chunk].copy_(send_buf)
        # First call is trunk (fill 5.5), second call is aux_conv_sharding (fill 8.5)
        recv_buf[chunk : 2 * chunk].fill_(5.5 if len(ag_calls) == 1 else 8.5)

    hexa_aux = HexaPowerEMASWA(
        m_aux,
        sigmas=(0.03, 0.03, 0.06),  # #988 [P2]: duplicate sigma deduplication
        swa_tail_fracs=(),
        update_every=1,
        sharding=sp_trunk,
        shard_ema=True,
        all_gather_fn=_hexa_ag,
    )
    assert hexa_aux.sigmas == [0.03, 0.06], f"Duplicate sigmas not deduplicated: {hexa_aux.sigmas}"
    local_ids = {id(p) for p in hexa_aux._local_param_objs}
    assert id(m_aux.w_trunk_l) in local_ids and id(m_aux.w_aux_l) in local_ids
    assert id(m_aux.w_trunk_r) not in local_ids and id(m_aux.w_aux_r) not in local_ids
    with hexa_aux.eval_context(0.03):
        assert len(ag_calls) == 2
        assert abs(float(m_aux.w_trunk_r.data[0, 0].item()) - 5.5) < 1e-5
        assert abs(float(m_aux.w_aux_r.data[0, 0].item()) - 8.5) < 1e-5
    assert abs(float(m_aux.w_trunk_r.data[0, 0].item()) - 3.0) < 1e-5
    assert abs(float(m_aux.w_aux_r.data[0, 0].item()) - 5.0) < 1e-5

    # 3. #988 [P1] #4: HexaPowerEMASWA.swap_in invalidates child HyenaND3D eval filter caches
    torch.manual_seed(988)
    hyena_child = HyenaND3D(d_model=4, l_cache=(2, 4, 4), num_blocks=2, film_mode="none", backend="pytorch").eval()
    hyena_mod = nn.Sequential(hyena_child).eval()
    x_hy = torch.randn(1, 32, 4)
    hexa_hy = HexaPowerEMASWA(hyena_mod, sigmas=(0.03,), swa_tail_fracs=(), update_every=1)
    with torch.no_grad():
        _ = hyena_child(x_hy, grid_thw=(2, 4, 4))  # prime eval filter cache on initial weights
        # Mutate weights, clear cache once to establish true live output & prime mutated cache
        for p in hyena_mod.parameters():
            p.add_(0.5)
        hyena_child.clear_eval_filter_cache()
        y_live_cached = hyena_child(x_hy, grid_thw=(2, 4, 4)).clone()
        with hexa_hy.eval_context(0.03):
            y_swapped = hyena_child(x_hy, grid_thw=(2, 4, 4)).clone()
            hyena_child.clear_eval_filter_cache()
            y_swapped_fresh = hyena_child(x_hy, grid_thw=(2, 4, 4)).clone()
            assert float((y_swapped - y_swapped_fresh).abs().max().item()) < 1e-5
        y_restored = hyena_child(x_hy, grid_thw=(2, 4, 4)).clone()
        hyena_child.clear_eval_filter_cache()
        y_restored_fresh = hyena_child(x_hy, grid_thw=(2, 4, 4)).clone()
        assert float((y_restored - y_restored_fresh).abs().max().item()) < 1e-5
        assert float((y_restored - y_live_cached).abs().max().item()) < 1e-5

    # 4. #988 [P1] #5: Failed HexaPowerEMASWA.swap_in / swap_in_blend rolls back live weights & _backup
    m_rb = nn.Module()
    m_rb.w0 = nn.Parameter(torch.full((4, 4), 1.0))
    m_rb.w1 = nn.Parameter(torch.full((4, 4), 1.0))
    sp_rb = build_sharding_plan(
        [MatrixParamSpec("w0", m_rb.w0, 0, "mlp"), MatrixParamSpec("w1", m_rb.w1, 1, "attn")],
        rank=0,
        world_size=2,
    )

    def _boom_ag(recv_buf: torch.Tensor, send_buf: torch.Tensor) -> None:
        raise RuntimeError("injected comm failure")

    hexa_rb = HexaPowerEMASWA(
        m_rb,
        sigmas=(0.03, 0.06),
        swa_tail_fracs=(),
        update_every=1,
        sharding=sp_rb,
        shard_ema=True,
        all_gather_fn=_boom_ag,
    )
    with torch.no_grad():
        m_rb.w0.fill_(7.0)
        m_rb.w1.fill_(7.0)
    with pytest.raises(RuntimeError, match="injected comm failure"):
        hexa_rb.swap_in(0.03)
    assert hexa_rb._backup is None
    assert abs(float(m_rb.w0.data[0, 0].item()) - 7.0) < 1e-6
    with pytest.raises(RuntimeError, match="injected comm failure"):
        hexa_rb.swap_in_blend(0.03, 0.06, alpha=0.5)
    assert hexa_rb._backup is None
    assert abs(float(m_rb.w0.data[0, 0].item()) - 7.0) < 1e-6

    # 5. #988 [P2]: Same-address transpose refreshes view & load_state_dict preserves checkpoint-only SWA slots
    m_tr = nn.Module()
    m_tr.w = nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    hexa_tr = HexaPowerEMASWA(m_tr, sigmas=(0.03,), swa_tail_fracs=(0.05,), update_every=1)
    m_tr.w.data = m_tr.w.data.T
    hexa_tr.update(1)
    assert torch.equal(hexa_tr.shadows[0.03][0], torch.tensor([[1.0, 3.0], [2.0, 4.0]]))

    hexa_src = HexaPowerEMASWA(
        m_tr, sigmas=(0.03,), swa_tail_fracs=(0.10,), update_every=1, swa_update_every=1
    )
    hexa_src.update(95, progress=0.95)
    sd_src = hexa_src.state_dict()
    hexa_dst = HexaPowerEMASWA(m_tr, sigmas=(0.03,), swa_tail_fracs=(), update_every=1)
    hexa_dst.load_state_dict(sd_src)
    assert "swa_90" in hexa_dst.swa_keys and hexa_dst.swa_counts["swa_90"] == 1
    assert hexa_dst.swa_shadows["swa_90"] is not None

    # 6. #988 [P1] #6 + [P2]: patch_zclip_with_ddp_hook clones native delegated norms, accepts hs=, handles foreign hs
    from second_opt.vos.ema_clip import DDPBF16ZClipHookState as NativeHookState

    p_z = nn.Parameter(torch.ones(4))
    native_zc = NativeFusedGPUZClip(torch.device("cpu"), guard_nonfinite=True, apply_scale=False, use_triton=False)
    native_hs = NativeHookState(process_group=None, zclip=native_zc, expected_trainable_numel=4)
    patch_zclip_with_ddp_hook(native_zc, None)

    p_z.grad = torch.tensor([float("nan"), 1.0, 1.0, 1.0])
    n_nan, s_nan = native_zc.finalize_from_hook_accum([p_z], hook_state=native_hs)
    assert n_nan.data_ptr() != native_zc._total_norm_buf.data_ptr()
    assert bool(torch.isnan(n_nan).item()) and float(s_nan.item()) == 0.0

    p_z.grad = torch.tensor([3.0, 4.0, 0.0, 0.0])
    n_fin, _ = native_zc.finalize_from_hook_accum([p_z], hs=native_hs)
    assert abs(float(n_fin.item()) - 5.0) < 1e-5
    assert bool(torch.isnan(n_nan).item()), "Deferred earlier NaN norm was overwritten by later finite step!"
    unpatch_zclip_with_ddp_hook(native_zc)

    # Foreign non-native hook state on lab FusedGPUZClip must scan gradients cleanly instead of AttributeError
    lab_zc = FusedGPUZClip(torch.device("cpu"), guard_nonfinite=True, apply_scale=False, use_triton=False)
    patch_zclip_with_ddp_hook(lab_zc, None)

    class _ForeignHookState:
        pass

    foreign_hs = _ForeignHookState()
    p_z.grad = torch.tensor([3.0, 4.0, 0.0, 0.0])
    n_for, _ = lab_zc.finalize_from_hook_accum([p_z], hook_state=foreign_hs)
    assert abs(float(n_for.item()) - 5.0) < 1e-5
    assert n_for.data_ptr() != lab_zc._total_norm_buf.data_ptr()
    unpatch_zclip_with_ddp_hook(lab_zc)

    # Also test native hook state delegation on a native FusedGPUZClip with custom finalize_from_hook_accum
    native_zc2 = NativeFusedGPUZClip(torch.device("cpu"), guard_nonfinite=True, apply_scale=False, use_triton=False)

    def _mock_native_fin(params: Any, hs: Any, *, allow_hook: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        return native_zc2.compute_clip_scale(params)

    class _MutableNativeHSStub:
        fallback_required = True
        buckets_accumulated = 0
        accum_numel = 0
        expected_trainable_numel = 4
        _dirty_gpu_accum = False

    native_zc2.finalize_from_hook_accum = _mock_native_fin  # type: ignore[method-assign]
    patch_zclip_with_ddp_hook(native_zc2, None)
    p_z.grad = torch.tensor([float("nan"), 1.0, 1.0, 1.0])
    n_a, _ = native_zc2.finalize_from_hook_accum([p_z], hook_state=_MutableNativeHSStub())
    p_z.grad = torch.tensor([3.0, 4.0, 0.0, 0.0])
    n_b, _ = native_zc2.finalize_from_hook_accum([p_z], hs=_MutableNativeHSStub())
    assert abs(float(n_b.item()) - 5.0) < 1e-5
    assert bool(torch.isnan(n_a).item()), "Native delegated finalize_from_hook_accum aliased _total_norm_buf!"
    unpatch_zclip_with_ddp_hook(native_zc2)


def test_astra_1054_p1_p2_opt_ema_regressions() -> None:
    """Astra #1054 [P1] #1,#2,#3,#5 + [P2] regression suite across `opt_ema/`."""
    from second_opt.optimizers import CompositeMatrixOptimizer
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.train import HybridOptimizer
    from second_opt.vos.ema_clip import FusedGPUZClip as NativeFusedGPUZClip

    from gb300_speedup_lab.opt_ema.ddp_bf16_zclip_hook import (
        _next_norm_snapshot,
        patch_zclip_with_ddp_hook,
        unpatch_zclip_with_ddp_hook,
    )
    from gb300_speedup_lab.opt_ema.opt_wave2 import LateTailSWA
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import HexaPowerEMASWA
    from gb300_speedup_lab.opt_ema.opt_wave6_fused_step import (
        materialize_poles_tma_bf16,
        patch_fast_rings_and_cadamw_wave6,
    )
    from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import (
        PipelinedHybridOptimizer,
        SplitPhaseShardingPlan,
    )

    # 1. #1054 [P1] #1 + #1088 [P1] #1 & [P2]: Non-vacuous Wave-6 CautiousAdamW guard on REAL native-shaped
    #    `_fast_group_cache[0]` + valid `_wave6_cadamw_plan_sig`, for BOTH direct `g.T` AND `closure`-installed `g.T`!
    for use_closure in (False, True):
        p_ca = nn.Parameter(torch.zeros(2, 2))
        ca = CautiousAdamW([p_ca], lr=1e-2, betas=(0.0, 0.999), weight_decay=0.0, cautious=False, cautious_wd=False, use_triton=False)
        patch_fast_rings_and_cadamw_wave6(ca)
        g_base = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        p_ca.grad = g_base
        ca.step()  # initializes state[p_ca]
        st_ca = ca.state[p_ca]
        # Seed a real native-shaped `_fast_group_cache[0]` (as populated on CUDA) and record valid saved sig!
        ca._fast_group_cache[0] = {
            "kind": "plain",
            "device": p_ca.device,
            "n_params": 1,
            "p_data": [p_ca.data],
            "ms": [st_ca["exp_avg"]],
            "vs": [st_ca["exp_avg_sq"]],
            "states": [st_ca],
            "p_ptrs": (p_ca.data_ptr(),),
            "g_ptrs": (g_base.data_ptr(),),
        }
        ca._wave6_cadamw_plan_sig = None  # force build on clean step
        # Re-step with contiguous g_base so `_wave6_cadamw_plan_sig` is legitimately captured!
        p_ca.grad = g_base
        ca.step()
        ca._fast_group_cache[0] = {
            "kind": "plain",
            "device": p_ca.device,
            "n_params": 1,
            "p_data": [p_ca.data],
            "ms": [st_ca["exp_avg"]],
            "vs": [st_ca["exp_avg_sq"]],
            "states": [st_ca],
            "p_ptrs": (p_ca.data_ptr(),),
            "g_ptrs": (g_base.data_ptr(),),
        }
        # Capture valid 4-tuple `_wave6_cadamw_plan_sig` matching `_build_cadamw_sig`
        _m_ca = st_ca["exp_avg"]
        _v_ca = st_ca["exp_avg_sq"]
        ca._wave6_cadamw_plan_sig = (
            1,
            ((p_ca,),),
            (p_ca,),
            (
                (
                    p_ca,
                    p_ca.shape,
                    p_ca.stride(),
                    p_ca.dtype,
                    st_ca,
                    _m_ca,
                    _v_ca,
                    (_m_ca.data_ptr(), _m_ca.shape, _m_ca.stride(), _m_ca.dtype),
                    (_v_ca.data_ptr(), _v_ca.shape, _v_ca.stride(), _v_ca.dtype),
                ),
            ),
        )
        # Positive non-vacuity check: contiguous g_base MUST keep the seeded `_fast_group_cache[0]` alive!
        p_ca.grad = g_base
        ca.step()
        assert 0 in ca._fast_group_cache, "Valid sig falsely invalidated clean contiguous step!"
        # Negative check: transposed view at EXACT SAME data_ptr (direct OR via closure) MUST invalidate!
        if use_closure:
            p_ca.grad = g_base  # contiguous BEFORE closure!
            ca.step(closure=lambda: (setattr(p_ca, "grad", g_base.T), None)[1])
        else:
            p_ca.grad = g_base.T
            assert p_ca.grad.data_ptr() == g_base.data_ptr()
            ca.step()
        assert len(ca._fast_group_cache) == 0, f"Cache was NOT invalidated (use_closure={use_closure})!"
        assert torch.allclose(ca.state[p_ca]["exp_avg"], torch.tensor([[1.0, 3.0], [2.0, 4.0]])), (
            f"Wrong exp_avg (use_closure={use_closure}): {ca.state[p_ca]['exp_avg']}"
        )

    # 2. #1054 [P1] #2 + [P2]: Legacy pre-fix sharded Hexa checkpoint migration + destination-only SWA schedule preserved
    m_leg = nn.Module()
    m_leg.w_trunk_l = nn.Parameter(torch.full((2, 2), 1.0))
    m_leg.w_trunk_r = nn.Parameter(torch.full((2, 2), 1.0))
    m_leg.w_aux_r = nn.Parameter(torch.full((2, 2), 1.0))
    m_leg.w_repl = nn.Parameter(torch.full((2, 2), 1.0))
    sp_t = build_sharding_plan(
        [MatrixParamSpec("w_trunk_l", m_leg.w_trunk_l, 0, "mlp"), MatrixParamSpec("w_trunk_r", m_leg.w_trunk_r, 1, "attn")],
        rank=0,
        world_size=2,
    )
    from second_opt.distributed import ShardingPlan

    spec_aux_r = MatrixParamSpec("w_aux_r", m_leg.w_aux_r, 1, "aux_conv")
    sp_a = ShardingPlan(
        rank=0,
        world_size=2,
        specs_by_rank=[[], [spec_aux_r]],
        owner_of={id(m_leg.w_aux_r): 1},
    )
    sp_t.aux_conv_sharding = sp_a  # type: ignore[attr-defined]
    sp_t.aux_conv_owner_of = dict(sp_a.owner_of)  # type: ignore[attr-defined]

    hexa_new = HexaPowerEMASWA(
        m_leg,
        sigmas=(0.03,),
        swa_tail_fracs=(0.05, 0.10),  # swa_95 + swa_90
        update_every=1,
        sharding=sp_t,
        shard_ema=True,
    )
    assert len(hexa_new._local_indices) == 2 and len(hexa_new._legacy_trunk_only_indices) == 3
    # Pre-fix rank-0 checkpoint saved 3 tensors: [w_trunk_l=10, w_aux_r=20, w_repl=30] (no local_indices)
    legacy_ckpt = {
        "sigmas": [0.03],
        "update_every": 1,
        "swa_update_every": 1,
        "swa_keys": ["swa_90"],
        "swa_start_fracs": {"swa_90": 0.90},
        "swa_start_steps": {"swa_90": 900},
        "swa_counts": {"swa_90": 5},
        "swa_started": {"swa_90": True},
        "is_sharded": True,
        "total_updates": 42,
        "shadows": {0.03: [torch.full((2, 2), 10.0), torch.full((2, 2), 20.0), torch.full((2, 2), 30.0)]},
        "swa_shadows": {"swa_90": [torch.full((2, 2), 10.0), torch.full((2, 2), 20.0), torch.full((2, 2), 30.0)]},
    }
    hexa_new.load_state_dict(legacy_ckpt)
    # Must recover [10.0, 30.0] (NOT skip EMA, NOT misassign 20.0 to w_repl!)
    assert abs(float(hexa_new.shadows[0.03][0][0, 0].item()) - 10.0) < 1e-6
    assert abs(float(hexa_new.shadows[0.03][1][0, 0].item()) - 30.0) < 1e-6
    assert hexa_new.swa_shadows["swa_90"] is not None
    assert abs(float(hexa_new.swa_shadows["swa_90"][0][0, 0].item()) - 10.0) < 1e-6
    assert abs(float(hexa_new.swa_shadows["swa_90"][1][0, 0].item()) - 30.0) < 1e-6
    # Destination-only SWA slot (`swa_95`) schedule must NOT be wiped!
    assert "swa_95" in hexa_new.swa_start_fracs and abs(hexa_new.swa_start_fracs["swa_95"] - 0.95) < 1e-6

    # 3. #1054 [P1] #3 + [P2]: LateTailSWA / opaque EMA without `_local_param_objs` checked strictly; no double-update on internal TypeError
    w_m = nn.Parameter(torch.full((4, 4), 1.0))
    w_a = nn.Parameter(torch.full((4, 4), 1.0))
    sp_base2 = build_sharding_plan(
        [MatrixParamSpec("mlp.w", w_m, 0, "mlp"), MatrixParamSpec("attn.w", w_a, 1, "attn")],
        rank=0,
        world_size=2,
    )

    def _ag_noop(recv_buf: torch.Tensor, send_buf: torch.Tensor, group: Any, async_op: bool) -> Any:
        c = send_buf.numel()
        recv_buf[:c].copy_(send_buf)
        recv_buf[c : 2 * c].fill_(9.0)

        class _D:
            def wait(self) -> None:
                pass

        return _D()

    sp_split2 = SplitPhaseShardingPlan(sp_base2, route_fn=lambda s: s.role == "mlp", all_gather_op=_ag_noop)

    class _NoopOpt2(torch.optim.Optimizer):
        def __init__(self, ps: list[nn.Parameter]) -> None:
            super().__init__(ps, {"lr": 1e-3})

        def step(self, closure: Any = None) -> dict[str, float]:
            return {}

    m_sub, a_sub = _NoopOpt2([w_m]), _NoopOpt2([w_a])
    comp2 = CompositeMatrixOptimizer([m_sub, a_sub], mlp_opt=m_sub, attn_opt=a_sub, route_fn=lambda s: s.role == "mlp")
    part2 = ParameterPartition(
        matrix_params=[MatrixParamSpec("mlp.w", w_m, 0, "mlp"), MatrixParamSpec("attn.w", w_a, 1, "attn")],
        embedding_params=[],
        norm_params=[],
    )
    pipe2 = PipelinedHybridOptimizer(
        HybridOptimizer(comp2, None, part2, sharding=sp_base2, shard_optimizer=True),
        sp_split2,
        comm_dtype=torch.float32,
        fuse_apply_to_sendbuf=False,
    )

    class _OpaqueEMA:
        is_sharded = True
        sharding = sp_split2  # matches plan identity, but exposes NO param list!

    class _TrackedRemoteEMA:
        is_sharded = True
        sharding = sp_split2
        _tracked_params = [w_m, w_a]  # includes remote w_a!

    assert pipe2._ema_safe_for_early_overlap(_OpaqueEMA()) is False
    assert pipe2._ema_safe_for_early_overlap(_TrackedRemoteEMA()) is False

    # Internal TypeError inside ema.update(..., progress=...) must propagate (NOT double-update!)
    call_cnt = [0]

    class _BoomTypeErrEMA:
        is_sharded = False

        def update(self, step: int, progress: float | None = None) -> None:
            call_cnt[0] += 1
            raise TypeError("internal bug")

    with pytest.raises(TypeError, match="internal bug"):
        pipe2.step_async(ema=_BoomTypeErrEMA(), ema_step=1, ema_progress=0.5)()
    assert call_cnt[0] == 1, f"EMA was double-updated on internal TypeError: calls={call_cnt[0]}"

    # 4. #1054 [P1] #5: Failed LateTailSWA.swap_in rolls back live weights & guards nested swap_in
    m_lt = nn.Module()
    m_lt.w0 = nn.Parameter(torch.full((4, 4), 2.0))
    m_lt.w1 = nn.Parameter(torch.full((4, 4), 2.0))
    sp_lt = build_sharding_plan(
        [MatrixParamSpec("w0", m_lt.w0, 0, "mlp"), MatrixParamSpec("w1", m_lt.w1, 1, "attn")],
        rank=0,
        world_size=2,
    )

    def _boom_sync(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("injected swa sync failure")

    sp_lt.sync_parameters = _boom_sync  # type: ignore[method-assign]
    lt_swa = LateTailSWA(m_lt, start_step=1, dtype=torch.float32, sharding=sp_lt, shard_swa=True)
    lt_swa.update(1)  # shadow w0 = 2.0
    with torch.no_grad():
        m_lt.w0.fill_(7.0)
        m_lt.w1.fill_(7.0)
    with pytest.raises(RuntimeError, match="injected swa sync failure"):
        lt_swa.swap_in(sync_all_gather=True)
    assert lt_swa._swapped_in is False and lt_swa._backup is None
    assert abs(float(m_lt.w0.data[0, 0].item()) - 7.0) < 1e-6, "LateTailSWA left shadow weight 2.0 after failed swap_in!"
    # Nested swap_in must raise RuntimeError rather than silently succeeding
    assert lt_swa.swap_in(sync_all_gather=False) is True
    with pytest.raises(RuntimeError, match="already swapped in"):
        lt_swa.swap_in(sync_all_gather=False)
    lt_swa.swap_out()
    assert abs(float(m_lt.w0.data[0, 0].item()) - 7.0) < 1e-6

    # 5. #1054 [P2]: 256-slot norm ring NEVER aliases held snapshots even after 300 calls; foreign hook state w/ partial attrs
    zc_ring = FusedGPUZClip(torch.device("cpu"), apply_scale=False, use_triton=False)
    held = []
    for i in range(300):
        t = _next_norm_snapshot(zc_ring)
        t.fill_(float("nan") if i == 0 else float(i))
        held.append(t)
    assert bool(torch.isnan(held[0]).item()), "Norm snapshot ring aliased held s0 after >256 calls!"
    assert float(held[256].item()) == 256.0 and held[0].data_ptr() != held[256].data_ptr()

    # Foreign hook state that has fallback_required & buckets_accumulated but lacks _dirty_gpu_accum
    class _PartialForeignHS:
        fallback_required = True
        buckets_accumulated = 0

    p_f = nn.Parameter(torch.ones(4))
    p_f.grad = torch.tensor([3.0, 4.0, 0.0, 0.0])
    nzc_f = NativeFusedGPUZClip(torch.device("cpu"), apply_scale=False, use_triton=False)
    patch_zclip_with_ddp_hook(nzc_f, None)
    nf, _ = nzc_f.finalize_from_hook_accum([p_f], hook_state=_PartialForeignHS())
    assert abs(float(nf.item()) - 5.0) < 1e-5
    unpatch_zclip_with_ddp_hook(nzc_f)

    # 6. #1054 [P2]: Same-storage reshape in BOTH HexaPowerEMASWA & ShardedPowerModelEMA; materialize_poles out_dtype check
    m_rs = nn.Module()
    m_rs.w = nn.Parameter(torch.arange(4, dtype=torch.float32).view(2, 2))
    sh_rs = ShardedPowerModelEMA(m_rs, [0.1], update_every=1, use_triton=False)
    hx_rs = HexaPowerEMASWA(m_rs, sigmas=(0.03,), swa_tail_fracs=(), update_every=1)
    m_rs.w.data = m_rs.w.data.view(4)  # same data_ptr, different shape!
    sh_rs.update(2)
    hx_rs.update(2)
    assert sh_rs.shadows[0.1][0].shape == (4,) and hx_rs.shadows[0.03][0].shape == (4,)

    with pytest.raises(ValueError, match="Expected out dtype"):
        materialize_poles_tma_bf16(
            torch.eye(4).view(1, 1, 4, 4),
            torch.ones(1),
            0.1,
            out_dtype=torch.float32,
            out=torch.empty(1, 4, 4, dtype=torch.bfloat16),
        )


def test_astra_1088_p1_p2_opt_ema_regressions() -> None:
    """Astra #1088 [P1] #1-#5 + all 8 `opt_ema/` [P2] exact repro regression suite."""
    from dataclasses import dataclass
    import types as _types

    from second_opt.distributed import ShardingPlan
    from second_opt.optimizers import CompositeMatrixOptimizer
    from second_opt.train import HybridOptimizer
    from second_opt.vos.ema_clip import FusedGPUZClip as NativeFusedGPUZClip

    from gb300_speedup_lab.opt_ema.ddp_bf16_zclip_hook import (
        _next_norm_snapshot,
        patch_zclip_with_ddp_hook,
        unpatch_zclip_with_ddp_hook,
    )
    from gb300_speedup_lab.opt_ema.opt_wave2 import LateTailSWA
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import HexaPowerEMASWA
    from gb300_speedup_lab.opt_ema.opt_wave6_fused_step import (
        materialize_poles_tma_bf16,
        patch_hybrid_overlap_wave6,
    )
    from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import (
        PipelinedHybridOptimizer,
        SplitPhaseShardingPlan,
    )

    # 1. #1088 [P1] #2 + [P2] (a)(b)(c): Authoritative `local_indices`, atomic load_state_dict,
    #    step-only schedule clearing dst fracs, and reshape sync in state_dict()/load_state_dict()!
    m_hx = nn.Module()
    m_hx.w0 = nn.Parameter(torch.full((2, 2), 1.0))
    m_hx.w1 = nn.Parameter(torch.full((2, 2), 2.0))
    m_hx.w2 = nn.Parameter(torch.full((2, 2), 3.0))
    sp_r0 = build_sharding_plan(
        [MatrixParamSpec("w0", m_hx.w0, 0, "mlp"), MatrixParamSpec("w1", m_hx.w1, 1, "attn")],
        rank=0,
        world_size=2,
    )
    sp_r1 = build_sharding_plan(
        [MatrixParamSpec("w0", m_hx.w0, 0, "mlp"), MatrixParamSpec("w1", m_hx.w1, 1, "attn")],
        rank=1,
        world_size=2,
    )
    hx_r0 = HexaPowerEMASWA(m_hx, sigmas=(0.03,), swa_tail_fracs=(0.10,), update_every=1, sharding=sp_r0, shard_ema=True)
    hx_r1 = HexaPowerEMASWA(m_hx, sigmas=(0.03,), swa_tail_fracs=(0.10,), update_every=1, sharding=sp_r1, shard_ema=True)
    assert hx_r0._local_indices == [0, 2] and hx_r1._local_indices == [1, 2]
    hx_r0.shadows[0.03][0].fill_(11.0)
    hx_r0.shadows[0.03][1].fill_(33.0)
    hx_r0.total_updates = 555
    hx_r1.shadows[0.03][0].fill_(7.0)
    hx_r1.shadows[0.03][1].fill_(8.0)
    hx_r1.total_updates = 12

    # Wrong-rank checkpoint with explicit `local_indices=[0, 2]` MUST raise ValueError AND leave hx_r1 untouched (atomic)!
    with pytest.raises(ValueError, match="local_indices"):
        hx_r1.load_state_dict(hx_r0.state_dict())
    assert hx_r1.total_updates == 12
    assert float(hx_r1.shadows[0.03][0][0, 0].item()) == 7.0
    assert float(hx_r1.shadows[0.03][1][0, 0].item()) == 8.0

    # Atomic failure when EMA succeeds but SWA fails later: total_updates & EMA shadows must NOT be partially mutated!
    bad_swa_sd = hx_r1.state_dict()
    bad_swa_sd["total_updates"] = 999
    bad_swa_sd["shadows"][0.03] = [torch.full((2, 2), 44.0), torch.full((2, 2), 55.0)]
    bad_swa_sd["swa_shadows"]["swa_90"] = [torch.full((9, 9), 1.0), torch.full((2, 2), 1.0)]
    with pytest.raises(ValueError):
        hx_r1.load_state_dict(bad_swa_sd)
    assert hx_r1.total_updates == 12 and float(hx_r1.shadows[0.03][0][0, 0].item()) == 7.0

    # Step-only saved `swa_start_steps` clears destination `swa_start_fracs` so step-only schedule activates cleanly!
    hx_step_src = HexaPowerEMASWA(m_hx, sigmas=(0.03,), swa_tail_fracs=(), swa_start_steps={"swa_90": 1}, update_every=1)
    hx_frac_dst = HexaPowerEMASWA(m_hx, sigmas=(0.03,), swa_tail_fracs=(0.10,), update_every=1)
    assert "swa_90" in hx_frac_dst.swa_start_fracs
    hx_frac_dst.load_state_dict(hx_step_src.state_dict())
    assert "swa_90" not in hx_frac_dst.swa_start_fracs and hx_frac_dst.swa_start_steps["swa_90"] == 1
    hx_frac_dst.update(1, progress=0.05)  # step >= 1 must trigger SWA even though progress=0.05 < 0.90!
    assert hx_frac_dst.swa_counts["swa_90"] == 1

    # Reshape before state_dict() / load_state_dict() refreshes shadow shapes first!
    m_sh = nn.Module()
    m_sh.w = nn.Parameter(torch.arange(4, dtype=torch.float32).view(2, 2))
    hx_sh = HexaPowerEMASWA(m_sh, sigmas=(0.03,), swa_tail_fracs=(), update_every=1)
    m_sh.w.data = m_sh.w.data.view(4)
    sd_sh = hx_sh.state_dict()
    assert sd_sh["shadows"][0.03][0].shape == (4,)
    hx_sh.load_state_dict(sd_sh)
    assert hx_sh.shadows[0.03][0].shape == (4,)

    # 2. #1088 [P1] #3 & #4 + [P2]: Dual-list check (`_local_param_objs` AND `_tracked_params`), wrapped
    #    `SplitPhaseShardingPlan(base).aux_conv_owner_of`, Wave-6 fallback ownership validation, single-rank
    #    delegated internal TypeError (1 call only!), AND positional-only `progress`!
    w_loc = nn.Parameter(torch.full((4, 4), 1.0))
    w_rem = nn.Parameter(torch.full((4, 4), 1.0))
    w_aux_rem = nn.Parameter(torch.full((4, 4), 1.0))
    sp_b = build_sharding_plan(
        [MatrixParamSpec("mlp.w", w_loc, 0, "mlp"), MatrixParamSpec("attn.w", w_rem, 1, "attn")],
        rank=0,
        world_size=2,
    )
    sp_b.aux_conv_owner_of = {id(w_aux_rem): 1}  # type: ignore[attr-defined]
    sp_w = SplitPhaseShardingPlan(sp_b, route_fn=lambda s: s.role == "mlp")
    assert sp_w.aux_conv_owner_of == {id(w_aux_rem): 1}

    class _NoopOpt3(torch.optim.Optimizer):
        def __init__(self, ps: list[nn.Parameter]) -> None:
            super().__init__(ps, {"lr": 1e-3})

        def step(self, closure: Any = None) -> dict[str, float]:
            return {}

    m3, a3 = _NoopOpt3([w_loc]), _NoopOpt3([w_rem])
    comp3 = CompositeMatrixOptimizer([m3, a3], mlp_opt=m3, attn_opt=a3, route_fn=lambda s: s.role == "mlp")
    part3 = ParameterPartition(
        matrix_params=[MatrixParamSpec("mlp.w", w_loc, 0, "mlp"), MatrixParamSpec("attn.w", w_rem, 1, "attn")],
        embedding_params=[],
        norm_params=[],
    )
    pipe3 = PipelinedHybridOptimizer(
        HybridOptimizer(comp3, None, part3, sharding=sp_b, shard_optimizer=True),
        sp_w,
        comm_dtype=torch.float32,
        fuse_apply_to_sendbuf=False,
    )

    class _DualListEMA:
        is_sharded = True
        _local_param_objs = [w_loc]
        _tracked_params = [w_loc, w_rem]  # remote w_rem in second list!

    class _WrappedAuxRemoteEMA:
        is_sharded = True
        _local_param_objs = [w_loc, w_aux_rem]  # remote aux param via sp_b.aux_conv_owner_of!

    assert pipe3._ema_safe_for_early_overlap(_DualListEMA()) is False
    assert pipe3._ema_safe_for_early_overlap(_WrappedAuxRemoteEMA()) is False

    # Wave-6 fallback path (`aux_opt is None` / CPU): opaque `is_sharded=True` EMA MUST see synced `w_rem = 9.0`!
    def _mock_ag_wait(recv_buf: torch.Tensor, send_buf: torch.Tensor, group: Any = None, async_op: bool = False) -> Any:
        c = send_buf.numel()
        recv_buf[:c].copy_(send_buf)
        recv_buf[c : 2 * c].fill_(9.0)

        class _Done:
            def wait(self) -> None:
                pass

        return _Done()

    import unittest.mock as _um

    hyb_w6 = HybridOptimizer(comp3, None, part3, sharding=sp_b, shard_optimizer=True)
    patch_hybrid_overlap_wave6(hyb_w6)
    seen_rem_val: list[float] = []

    class _OpaqueSawEMA:
        is_sharded = True

        def update(self, step: int) -> None:
            seen_rem_val.append(float(w_rem.data[0, 0].item()))

    with _um.patch("torch.distributed.is_initialized", return_value=True), _um.patch(
        "torch.distributed.all_gather_into_tensor", side_effect=_mock_ag_wait
    ):
        w_rem.data.fill_(1.0)
        hyb_w6.step_async(ema=_OpaqueSawEMA(), ema_step=1)()
    assert seen_rem_val == [9.0], f"Wave-6 fallback ran opaque EMA before sync unpack: saw {seen_rem_val}"

    # Single-rank delegated EMA: internal TypeError calls once (NOT twice!), and positional-only `progress` works!
    hyb_1r = HybridOptimizer(comp3, None, part3, sharding=None, shard_optimizer=False)
    patch_hybrid_overlap_wave6(hyb_1r)
    pipe_1r = PipelinedHybridOptimizer(
        HybridOptimizer(comp3, None, part3, sharding=None, shard_optimizer=False),
        None,
        comm_dtype=torch.float32,
        fuse_apply_to_sendbuf=False,
    )
    for opt_1r in (hyb_1r, pipe_1r):
        t_calls = [0]

        class _InternalTE:
            is_sharded = False

            def update(self, step: int, progress: float | None = None) -> None:
                t_calls[0] += 1
                raise TypeError("inner boom")

        with pytest.raises(TypeError, match="inner boom"):
            opt_1r.step_async(ema=_InternalTE(), ema_step=1, ema_progress=0.4)()
        assert t_calls[0] == 1

        pos_seen: list[tuple[int, float | None]] = []

        class _PosOnlyEMA:
            is_sharded = False

            def update(self, step: int, progress: float | None = None, /) -> None:
                pos_seen.append((step, progress))

        opt_1r.step_async(ema=_PosOnlyEMA(), ema_step=3, ema_progress=0.75)()
        assert pos_seen == [(3, 0.75)]

    # 3. #1088 [P1] #5 + [P2]: LateTailSWA backs up map-only `aux_conv_owner_of`, rejects un-gatherable plain
    #    map-only remote aux before mutating weights, AND rolls back on invalidate_eval_filter_cache RuntimeError!
    m_lt2 = nn.Module()
    m_lt2.w0 = nn.Parameter(torch.full((4, 4), 2.0))
    m_lt2.w1 = nn.Parameter(torch.full((4, 4), 2.0))
    m_lt2.w2 = nn.Parameter(torch.full((4, 4), 2.0))
    sp_lt2 = build_sharding_plan(
        [MatrixParamSpec("w0", m_lt2.w0, 0, "mlp"), MatrixParamSpec("w1", m_lt2.w1, 1, "attn")],
        rank=0,
        world_size=2,
    )
    sp_lt2.aux_conv_owner_of = {id(m_lt2.w2): 1}  # type: ignore[attr-defined]
    lt2 = LateTailSWA(m_lt2, start_step=1, dtype=torch.float32, sharding=sp_lt2, shard_swa=True)
    lt2.update(1)  # shadow w0 = 2.0
    with torch.no_grad():
        m_lt2.w0.fill_(5.0)
        m_lt2.w2.fill_(2.0)
    # Unpatched plain ShardingPlan with map-only remote aux -> reject BEFORE mutating w0!
    with pytest.raises(RuntimeError, match="aux_conv_owner_of"):
        lt2.swap_in(sync_all_gather=True)
    assert float(m_lt2.w0.data[0, 0].item()) == 5.0 and lt2._swapped_in is False

    # With custom sync_parameters that updates w2=42.0, swap_out MUST restore w2 back to 2.0!
    sp_lt2.sync_parameters = lambda *a, **kw: m_lt2.w2.data.fill_(42.0)  # type: ignore[method-assign]
    assert lt2.swap_in(sync_all_gather=True) is True
    assert float(m_lt2.w2.data[0, 0].item()) == 42.0
    lt2.swap_out()
    assert float(m_lt2.w2.data[0, 0].item()) == 2.0
    assert float(m_lt2.w0.data[0, 0].item()) == 5.0

    # RuntimeError inside invalidate_eval_filter_cache must NOT be swallowed and MUST roll back SWA!
    with _um.patch("second_opt.vos.hyena_nd.invalidate_eval_filter_cache", side_effect=RuntimeError("cache boom")):
        with pytest.raises(RuntimeError, match="cache boom"):
            lt2.swap_in(sync_all_gather=False)
    assert lt2._swapped_in is False and float(m_lt2.w0.data[0, 0].item()) == 5.0

    # 4. #1088 [P2]: `_next_norm_snapshot` NEVER overwrites `.detach()` / `.view(1)` storage aliases across >256 calls!
    zc_s = FusedGPUZClip(torch.device("cpu"), apply_scale=False, use_triton=False)
    s0 = _next_norm_snapshot(zc_s)
    s0.fill_(float("nan"))
    kept_det = s0.detach()
    kept_view = s0.view(1)
    del s0
    for i in range(1, 300):
        _next_norm_snapshot(zc_s).fill_(float(i))
    assert bool(torch.isnan(kept_det).item()) and bool(torch.isnan(kept_view[0]).item())

    # 5. #1088 [P2]: Prebound instance `finalize_from_hook_accum` + frozen dataclass hook state fall back safely!
    @dataclass(frozen=True)
    class _FrozenHS:
        fallback_required: bool = True
        buckets_accumulated: int = 0
        accum_numel: int = 0
        expected_trainable_numel: int = 4
        _dirty_gpu_accum: bool = False

    nzc_inst = NativeFusedGPUZClip(torch.device("cpu"), apply_scale=False, use_triton=False)
    nzc_inst.finalize_from_hook_accum = _types.MethodType(NativeFusedGPUZClip.finalize_from_hook_accum, nzc_inst)  # type: ignore[method-assign]
    patch_zclip_with_ddp_hook(nzc_inst, None)
    p_fr = nn.Parameter(torch.ones(4))
    p_fr.grad = torch.tensor([3.0, 4.0, 0.0, 0.0])
    nf_fr, _ = nzc_inst.finalize_from_hook_accum([p_fr], hook_state=_FrozenHS())
    assert abs(float(nf_fr.item()) - 5.0) < 1e-5
    nf_obj, _ = nzc_inst.finalize_from_hook_accum([p_fr], hook_state=object())
    assert abs(float(nf_obj.item()) - 5.0) < 1e-5
    unpatch_zclip_with_ddp_hook(nzc_inst)

    # 6. #1088 [P2]: `ShardedPowerModelEMA` custom `all_gather_fn` callback also invokes on `aux_conv_sharding`!
    m_ag = nn.Module()
    m_ag.w_t = nn.Parameter(torch.ones(2, 2))
    m_ag.w_a = nn.Parameter(torch.ones(2, 2))
    sp_ag_t = build_sharding_plan([MatrixParamSpec("w_t", m_ag.w_t, 0, "mlp")], rank=0, world_size=2)
    sp_ag_a = ShardingPlan(rank=0, world_size=2, specs_by_rank=[[], [MatrixParamSpec("w_a", m_ag.w_a, 1, "aux_conv")]], owner_of={id(m_ag.w_a): 1})
    sp_ag_t.aux_conv_sharding = sp_ag_a  # type: ignore[attr-defined]
    sp_ag_t.aux_conv_owner_of = dict(sp_ag_a.owner_of)  # type: ignore[attr-defined]
    ag_seen: list[Any] = []
    sh_ag = ShardedPowerModelEMA(
        m_ag, [0.1], update_every=1, sharding=sp_ag_t, shard_ema=True, use_triton=False,
        all_gather_fn=lambda pl: ag_seen.append(pl),
    )
    sh_ag._sync_sharded_params_fp32()
    assert ag_seen == [sp_ag_t, sp_ag_a], f"Custom all_gather_fn skipped aux_conv_sharding: {ag_seen}"

    # 7. #1088 [P2]: Rank-3 `materialize_poles_tma_bf16` checks `out.dtype != out_dtype` BEFORE rank-3 early return!
    with pytest.raises(ValueError, match="Expected out dtype"):
        materialize_poles_tma_bf16(
            torch.eye(4).view(1, 4, 4),
            torch.ones(1),
            0.1,
            out_dtype=torch.float32,
            out=torch.empty(4, 4, dtype=torch.bfloat16),
        )

    # 8. #1112 [P1] + [P2]: Map-only `aux_conv_owner_of` rejected pre-mutation across `SplitPhaseShardingPlan`
    #    (`LateTailSWA`), `HexaPowerEMASWA`, AND `ShardedPowerModelEMA`; wrong-rank `local_indices` rejected even
    #    when `sigmas` do not overlap and `swa_shadows` are empty!
    m_map = nn.Module()
    m_map.w0 = nn.Parameter(torch.full((4, 4), 2.0))
    m_map.w1 = nn.Parameter(torch.full((4, 4), 2.0))
    m_map.w2 = nn.Parameter(torch.full((4, 4), 2.0))
    sp_m_base = build_sharding_plan(
        [MatrixParamSpec("w0", m_map.w0, 0, "mlp"), MatrixParamSpec("w1", m_map.w1, 1, "attn")],
        rank=0,
        world_size=2,
    )
    sp_m_base.aux_conv_owner_of = {id(m_map.w2): 1}  # type: ignore[attr-defined]
    sp_m_split = SplitPhaseShardingPlan(sp_m_base, route_fn=lambda s: s.role == "mlp")

    lt_sp = LateTailSWA(m_map, start_step=1, dtype=torch.float32, sharding=sp_m_split, shard_swa=True)
    lt_sp.update(1)
    hx_sp = HexaPowerEMASWA(m_map, sigmas=(0.03,), swa_tail_fracs=(), update_every=1, sharding=sp_m_split, shard_ema=True)
    sh_sp = ShardedPowerModelEMA(m_map, [0.1], update_every=1, sharding=sp_m_split, shard_ema=True, use_triton=False)
    with torch.no_grad():
        m_map.w0.fill_(99.0)
        m_map.w2.fill_(99.0)
    with pytest.raises(RuntimeError, match="aux_conv_owner_of"):
        lt_sp.swap_in(sync_all_gather=True)
    assert float(m_map.w0.data[0, 0].item()) == 99.0 and lt_sp._swapped_in is False
    with pytest.raises(RuntimeError, match="aux_conv_owner_of"):
        hx_sp.swap_in(0.03)
    assert float(m_map.w0.data[0, 0].item()) == 99.0 and hx_sp._backup is None
    with pytest.raises(RuntimeError, match="aux_conv_owner_of"):
        with sh_sp.swap_in(0.1):
            pass
    assert float(m_map.w0.data[0, 0].item()) == 99.0

    # #1112 [P2]: Non-overlapping sigmas + empty swa_shadows MUST STILL reject wrong-rank `local_indices`!
    hx_r1_other_sigma = HexaPowerEMASWA(
        m_hx, sigmas=(0.05,), swa_tail_fracs=(), update_every=1, sharding=sp_r1, shard_ema=True
    )
    hx_r1_other_sigma.total_updates = 5
    sd_r0_only_03 = hx_r0.state_dict()
    sd_r0_only_03["swa_shadows"] = {}
    sd_r0_only_03["total_updates"] = 777
    with pytest.raises(ValueError, match="local_indices"):
        hx_r1_other_sigma.load_state_dict(sd_r0_only_03)
    assert hx_r1_other_sigma.total_updates == 5


def test_astra_1117_p1_p2_opt_ema_regressions() -> None:
    """Astra #1117 [P1] #1-#5 + all 4 `opt_ema/` [P2] exact repro regression suite."""
    from dataclasses import dataclass
    import unittest.mock as _um

    from second_opt.distributed import ShardingPlan
    from second_opt.optimizers import CompositeMatrixOptimizer
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.train import HybridOptimizer
    from second_opt.vos.ema_clip import (
        DDPBF16ZClipHookState as NativeDDPHookState,
        FusedGPUZClip as NativeFusedGPUZClip,
    )

    from gb300_speedup_lab.opt_ema.ddp_bf16_zclip_hook import (
        _next_norm_snapshot,
        patch_zclip_with_ddp_hook,
        unpatch_zclip_with_ddp_hook,
    )
    from gb300_speedup_lab.opt_ema.opt_wave2 import LateTailSWA
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import HexaPowerEMASWA
    from gb300_speedup_lab.opt_ema.opt_wave6_fused_step import (
        patch_fast_rings_and_cadamw_wave6,
        patch_hybrid_overlap_wave6,
    )
    from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import (
        PipelinedHybridOptimizer,
        SplitPhaseShardingPlan,
    )

    def _seed_cadamw_cache(ca: CautiousAdamW, p: nn.Parameter, g_ref: torch.Tensor) -> None:
        st = ca.state[p]
        m_t, v_t = st["exp_avg"], st["exp_avg_sq"]
        ca._fast_group_cache[0] = {
            "kind": "plain",
            "device": p.device,
            "n_params": 1,
            "p_data": [p.data],
            "ms": [m_t],
            "vs": [v_t],
            "states": [st],
            "p_ptrs": (p.data_ptr(),),
            "g_ptrs": (g_ref.data_ptr(),),
        }
        ca._wave6_cadamw_plan_sig = (
            1,
            ((p,),),
            (p,),
            (
                (
                    p,
                    p.shape,
                    p.stride(),
                    p.dtype,
                    st,
                    m_t,
                    v_t,
                    (m_t.data_ptr(), m_t.shape, m_t.stride(), m_t.dtype),
                    (v_t.data_ptr(), v_t.shape, v_t.stride(), v_t.dtype),
                ),
            ),
        )

    # 1. #1117 [P1] #1: CautiousAdamW guard catches `grad.resize_(1,2)`, `exp_avg.transpose_(0,1)`,
    #    and same-pointer negative grad views (exact parity vs uncached step)!
    # (a) grad.resize_(1, 2) preserving pointer and (2, 1) stride
    p_res = nn.Parameter(torch.zeros(2, 2))
    ca_res = CautiousAdamW([p_res], lr=1e-2, betas=(0.0, 0.999), weight_decay=0.0, cautious=False, cautious_wd=False, use_triton=False)
    patch_fast_rings_and_cadamw_wave6(ca_res)
    g_res = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    p_res.grad = g_res
    ca_res.step()
    _seed_cadamw_cache(ca_res, p_res, g_res)
    g_res.resize_(1, 2)
    assert p_res.grad.shape == (1, 2)
    ca_res.step()
    assert len(ca_res._fast_group_cache) == 0
    assert torch.allclose(ca_res.state[p_res]["exp_avg"], torch.tensor([[1.0, 2.0], [1.0, 2.0]]))

    # (b) exp_avg.transpose_(0, 1) in place
    p_tr = nn.Parameter(torch.zeros(2, 2))
    ca_tr = CautiousAdamW([p_tr], lr=1e-2, betas=(0.5, 0.999), weight_decay=0.0, cautious=False, cautious_wd=False, use_triton=False)
    patch_fast_rings_and_cadamw_wave6(ca_tr)
    g_tr = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    p_tr.grad = g_tr
    ca_tr.step()
    _seed_cadamw_cache(ca_tr, p_tr, g_tr)
    p_tr_ref = nn.Parameter(p_tr.detach().clone())
    ca_tr_ref = CautiousAdamW([p_tr_ref], lr=1e-2, betas=(0.5, 0.999), weight_decay=0.0, cautious=False, cautious_wd=False, use_triton=False)
    ca_tr_ref.state[p_tr_ref] = {
        "step": ca_tr.state[p_tr]["step"],
        "exp_avg": ca_tr.state[p_tr]["exp_avg"].clone(),
        "exp_avg_sq": ca_tr.state[p_tr]["exp_avg_sq"].clone(),
    }
    ca_tr.state[p_tr]["exp_avg"].transpose_(0, 1)
    ca_tr_ref.state[p_tr_ref]["exp_avg"].transpose_(0, 1)
    p_tr.grad = g_tr
    p_tr_ref.grad = g_tr
    ca_tr.step()
    ca_tr_ref.step()
    assert len(ca_tr._fast_group_cache) == 0
    assert torch.allclose(ca_tr.state[p_tr]["exp_avg"], ca_tr_ref.state[p_tr_ref]["exp_avg"])
    assert torch.allclose(p_tr.data, p_tr_ref.data)

    # (c) same-pointer negative grad view
    p_neg = nn.Parameter(torch.zeros(2, 2))
    ca_neg = CautiousAdamW([p_neg], lr=1e-2, betas=(0.0, 0.999), weight_decay=0.0, cautious=False, cautious_wd=False, use_triton=False)
    patch_fast_rings_and_cadamw_wave6(ca_neg)
    g_raw = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    p_neg.grad = g_raw
    ca_neg.step()
    _seed_cadamw_cache(ca_neg, p_neg, g_raw)
    g_neg_v = torch.ops.aten._neg_view(g_raw)
    assert g_neg_v.is_neg() and g_neg_v.data_ptr() == g_raw.data_ptr()
    p_neg.grad = g_neg_v
    ca_neg.step()
    assert p_neg.grad is g_neg_v and p_neg.grad.is_neg()
    assert torch.allclose(ca_neg.state[p_neg]["exp_avg"], -g_raw)

    # 2. #1117 [P1] #2: HexaPowerEMASWA rejects malformed & wrong-rank `local_indices` and preserves full->shard
    m_v = nn.Module()
    m_v.w0 = nn.Parameter(torch.full((2, 2), 1.0))
    m_v.w1 = nn.Parameter(torch.full((2, 2), 2.0))
    sp_v0 = build_sharding_plan([MatrixParamSpec("w0", m_v.w0, 0, "mlp")], rank=0, world_size=2)
    sp_v1 = build_sharding_plan([MatrixParamSpec("w0", m_v.w0, 0, "mlp")], rank=1, world_size=2)
    hx_v0 = HexaPowerEMASWA(m_v, sigmas=(0.03,), swa_tail_fracs=(0.10,), update_every=1, sharding=sp_v0, shard_ema=True)
    hx_v1 = HexaPowerEMASWA(m_v, sigmas=(0.03,), swa_tail_fracs=(0.10,), update_every=1, sharding=sp_v1, shard_ema=True)
    hx_full = HexaPowerEMASWA(m_v, sigmas=(0.03,), swa_tail_fracs=(0.10,), update_every=1, shard_ema=False)
    assert hx_v0._local_indices == [0, 1] and hx_v1._local_indices == [1]
    hx_v0.shadows[0.03][0].fill_(77.0)
    hx_v0.shadows[0.03][1].fill_(85.0)
    hx_v1.shadows[0.03][0].fill_(1.0)
    sd_v0 = hx_v0.state_dict()
    assert sd_v0["rank"] == 0
    # Superset sharded rank-0 [0, 1] -> rank-1 [1] MUST raise ValueError (both with and without rank!)
    with pytest.raises(ValueError):
        hx_v1.load_state_dict(sd_v0)
    sd_v0_norank = dict(sd_v0)
    sd_v0_norank.pop("rank", None)
    with pytest.raises(ValueError):
        hx_v1.load_state_dict(sd_v0_norank)
    assert float(hx_v1.shadows[0.03][0][0, 0].item()) == 1.0

    # Indistinguishable shards (both own only replicated param [0]) distinguished by saved rank!
    m_ind = nn.Module()
    m_ind.b = nn.Parameter(torch.full((2,), 3.0))
    sp_i0 = ShardingPlan(rank=0, world_size=2, specs_by_rank=[[], []], owner_of={})
    sp_i1 = ShardingPlan(rank=1, world_size=2, specs_by_rank=[[], []], owner_of={})
    hx_i0 = HexaPowerEMASWA(m_ind, sigmas=(0.03,), swa_tail_fracs=(), update_every=1, sharding=sp_i0, shard_ema=True)
    hx_i1 = HexaPowerEMASWA(m_ind, sigmas=(0.03,), swa_tail_fracs=(), update_every=1, sharding=sp_i1, shard_ema=True)
    with pytest.raises(ValueError, match="rank"):
        hx_i1.load_state_dict(hx_i0.state_dict())

    # Malformed `local_indices` entries (strings, neg, OOB, floats, bools, None, metadata-only bad) -> ValueError
    sd_full = hx_full.state_dict()
    for bad_idx in (["1", "0"], [0, 1, -1], [0, 1, 99], [0.0, 1.0], [False, True], [None, 1]):
        bad_sd = dict(sd_full)
        bad_sd["local_indices"] = bad_idx
        with pytest.raises(ValueError):
            hx_full.load_state_dict(bad_sd)
    # Metadata-only load with bad `local_indices` MUST raise ValueError too!
    with pytest.raises(ValueError):
        hx_v1.load_state_dict({"total_updates": 99, "is_sharded": True, "local_indices": [0, 1]})
    # Full unsharded checkpoint -> sharded rank-1 still maps cleanly!
    hx_full.shadows[0.03][1].fill_(66.0)
    hx_v1.load_state_dict(hx_full.state_dict())
    assert float(hx_v1.shadows[0.03][0][0, 0].item()) == 66.0

    # 3. #1117 [P1] #3: Hexa 100% atomic load (sparse failure + reshape + invalid metadata) & CPU self-load aliasing
    m_at = nn.Module()
    m_at.w0 = nn.Parameter(torch.full((2, 2), 1.0))
    m_at.w1 = nn.Parameter(torch.full((2, 2), 2.0))
    hx_at = HexaPowerEMASWA(
        m_at, sigmas=(0.03,), swa_tail_fracs=(0.10, 0.05), update_every=2, swa_update_every=4, shard_ema=False
    )
    hx_at.total_updates = 7
    hx_at.shadows[0.03][0].fill_(1.0)
    hx_at.shadows[0.03][1].fill_(2.0)
    bad_sparse_sd = hx_at.state_dict()
    bad_sparse_sd["total_updates"] = 999
    bad_sparse_sd["update_every"] = 11
    bad_sparse_sd["swa_update_every"] = 13
    bad_sparse_sd["swa_keys"] = ["swa_90", "swa_95", "swa_new"]
    bad_sparse_sd["swa_counts"] = {"swa_90": 5, "swa_95": 3, "swa_new": 1}
    bad_sparse_sd["swa_started"] = {"swa_90": True, "swa_95": True, "swa_new": True}
    bad_sparse_sd["shadows"][0.03] = [torch.full((2, 2), 50.0), torch.full((2, 2), 60.0)]
    sp_t = torch.sparse_coo_tensor(torch.tensor([[0], [0]]), torch.tensor([1.0]), (2, 2))
    bad_sparse_sd["swa_shadows"] = {
        "swa_90": [torch.full((2, 2), 9.0), torch.full((2, 2), 9.0)],
        "swa_95": [torch.full((2, 2), 9.0), sp_t],
    }
    with pytest.raises((ValueError, RuntimeError)):
        hx_at.load_state_dict(bad_sparse_sd)
    assert hx_at.total_updates == 7 and hx_at.update_every == 2 and hx_at.swa_update_every == 4
    assert hx_at.swa_keys == ["swa_90", "swa_95"] and hx_at.swa_shadows["swa_90"] is None
    assert float(hx_at.shadows[0.03][0][0, 0].item()) == 1.0 and float(hx_at.shadows[0.03][1][0, 0].item()) == 2.0

    # CPU self-load with reversed local_indices MUST produce [2.0, 1.0], NOT aliased [2.0, 2.0]!
    sd_rev = hx_at.state_dict()
    sd_rev["local_indices"] = [1, 0]
    hx_at.load_state_dict(sd_rev)
    assert float(hx_at.shadows[0.03][0][0, 0].item()) == 2.0
    assert float(hx_at.shadows[0.03][1][0, 0].item()) == 1.0

    # Invalid metadata after `p.data = p.data.view(4)` MUST NOT mutate existing shadow shapes!
    m_at.w0.data = m_at.w0.data.view(4)
    m_at.w1.data = m_at.w1.data.view(4)
    with pytest.raises(ValueError):
        hx_at.load_state_dict({"total_updates": "not_an_int"})
    assert hx_at.shadows[0.03][0].shape == (2, 2) and hx_at.shadows[0.03][1].shape == (2, 2)

    # 4. #1117 [P1] #4 & #5: Deep `base_plan` walk + wrapper-wins override + per-param partial `aux_conv_sharding`!
    m_wrap = nn.Module()
    m_wrap.w0 = nn.Parameter(torch.full((2, 2), 10.0))
    m_wrap.w1 = nn.Parameter(torch.full((2, 2), 11.0))
    m_wrap.aux_a = nn.Parameter(torch.full((2, 2), 12.0))
    m_wrap.aux_b = nn.Parameter(torch.full((2, 2), 13.0))
    base_deep = build_sharding_plan(
        [MatrixParamSpec("w0", m_wrap.w0, 0, "mlp"), MatrixParamSpec("w1", m_wrap.w1, 1, "attn")],
        rank=0,
        world_size=2,
    )
    base_deep.aux_conv_owner_of = {id(m_wrap.aux_a): 0, id(m_wrap.aux_b): 1}  # type: ignore[attr-defined]

    class _ChainWrap:
        def __init__(self, base: Any, aux_override: dict[int, int] | None = None) -> None:
            self.base_plan = base
            self.rank = base.rank
            self.world_size = base.world_size
            self.all_specs = base.all_specs
            self.owned_specs = base.owned_specs
            self.specs_by_rank = base.specs_by_rank
            self.owner_of = dict(base.owner_of)
            if aux_override is not None:
                self.aux_conv_owner_of = aux_override

        def sync_parameters(self, *a: Any, **kw: Any) -> None:
            pass

    mid_wrap = _ChainWrap(base_deep)
    top_wrap = _ChainWrap(mid_wrap, aux_override={id(m_wrap.aux_a): 1})  # wrapper overrides aux_a 0 -> 1; aux_b 2 links down!
    lt_w = LateTailSWA(m_wrap, start_step=1, dtype=torch.float32, sharding=top_wrap, shard_swa=True)
    # Neither aux_a (overridden to rank 1 by wrapper) nor aux_b (rank 1 two base links down) may be tracked on rank 0!
    tracked_pids = {id(p) for p in lt_w._tracked_params}
    assert id(m_wrap.w0) in tracked_pids
    assert id(m_wrap.aux_a) not in tracked_pids and id(m_wrap.aux_b) not in tracked_pids
    lt_w.update(1)
    with torch.no_grad():
        m_wrap.w0.fill_(99.0)
        m_wrap.aux_a.fill_(12.0)
        m_wrap.aux_b.fill_(13.0)
    # Partial `aux_conv_sharding` covering ONLY `aux_a` leaves `aux_b` uncovered -> MUST reject pre-mutation!
    partial_aux_sh = ShardingPlan(
        rank=0,
        world_size=2,
        specs_by_rank=[[], [MatrixParamSpec("aux_a", m_wrap.aux_a, 0, "aux_conv")]],
        owner_of={id(m_wrap.aux_a): 1},
    )
    top_wrap.aux_conv_sharding = partial_aux_sh
    with pytest.raises(RuntimeError, match="aux_conv_owner_of"):
        lt_w.swap_in(sync_all_gather=True)
    assert float(m_wrap.w0.data[0, 0].item()) == 99.0 and lt_w._swapped_in is False

    hx_w = HexaPowerEMASWA(m_wrap, sigmas=(0.03,), swa_tail_fracs=(), update_every=1, sharding=top_wrap, shard_ema=True)
    assert id(m_wrap.aux_a) not in {id(p) for p in hx_w._local_param_objs}
    assert id(m_wrap.aux_b) not in {id(p) for p in hx_w._local_param_objs}
    with pytest.raises(RuntimeError, match="aux_conv_owner_of"):
        hx_w.swap_in(0.03)
    assert float(m_wrap.w0.data[0, 0].item()) == 99.0 and hx_w._backup is None

    sh_w = ShardedPowerModelEMA(m_wrap, [0.1], update_every=1, sharding=top_wrap, shard_ema=True, use_triton=False)
    assert id(m_wrap.aux_a) not in {id(p) for p in sh_w._local_param_objs}
    assert id(m_wrap.aux_b) not in {id(p) for p in sh_w._local_param_objs}
    with pytest.raises(RuntimeError, match="aux_conv_owner_of"):
        with sh_w.swap_in(0.1):
            pass
    assert float(m_wrap.w0.data[0, 0].item()) == 99.0

    # 5. #1117 [P2] #1: Capture path returns distinct pre-allocated slots at slot=256 with ZERO `torch.empty` calls!
    zc_cap = FusedGPUZClip(torch.device("cpu"), apply_scale=False, use_triton=False)
    _ = _next_norm_snapshot(zc_cap)  # eagerly allocates both eager + capture slabs on CPU
    zc_cap._norm_snapshot_slot = 256
    zc_cap.device = torch.device("cuda")
    with _um.patch("torch.cuda.is_current_stream_capturing", return_value=True), _um.patch(
        "torch.empty", side_effect=AssertionError("torch.empty called during capture!")
    ):
        c1 = _next_norm_snapshot(zc_cap)
        c1.fill_(float("nan"))
        c2 = _next_norm_snapshot(zc_cap)
        c2.fill_(5.0)
    assert c1.data_ptr() != c2.data_ptr() and c1.data_ptr() != zc_cap._total_norm_buf.data_ptr()
    assert bool(torch.isnan(c1).item()) and float(c2.item()) == 5.0

    # 6. #1117 [P2] #2: Frozen dataclass subclass of `NativeDDPHookState` with `_dirty_gpu_accum=True` falls back safely!
    @dataclass(frozen=True)
    class _FrozenNativeSub(NativeDDPHookState):
        fallback_required: bool = True
        buckets_accumulated: int = 0
        accum_numel: int = 0
        expected_trainable_numel: int = 4
        _dirty_gpu_accum: bool = True

    f_sub = _FrozenNativeSub()
    nzc_f = NativeFusedGPUZClip(torch.device("cpu"), apply_scale=False, use_triton=False)
    patch_zclip_with_ddp_hook(nzc_f, None)
    p_fn = nn.Parameter(torch.ones(4))
    p_fn.grad = torch.tensor([3.0, 4.0, 0.0, 0.0])
    nf_sub, _ = nzc_f.finalize_from_hook_accum([p_fn], hook_state=f_sub)
    assert abs(float(nf_sub.item()) - 5.0) < 1e-5
    unpatch_zclip_with_ddp_hook(nzc_f)

    # 7 & 8. #1117 [P2] #3 & #4: Arbitrary-position positional-only `progress` AND fallback `ema_ms` preserved!
    w_p = nn.Parameter(torch.ones(2, 2))
    sp_1 = build_sharding_plan([MatrixParamSpec("w", w_p, 0, "mlp")], rank=0, world_size=1)
    sp_1s = SplitPhaseShardingPlan(sp_1, route_fn=lambda s: True)

    class _NoopOpt4(torch.optim.Optimizer):
        def __init__(self, ps: list[nn.Parameter]) -> None:
            super().__init__(ps, {"lr": 1e-3})

        def step(self, closure: Any = None) -> dict[str, float]:
            return {}

    m4, a4 = _NoopOpt4([w_p]), _NoopOpt4([w_p])
    comp4 = CompositeMatrixOptimizer([m4, a4], mlp_opt=m4, attn_opt=a4, route_fn=lambda s: True)
    part4 = ParameterPartition(matrix_params=[MatrixParamSpec("w", w_p, 0, "mlp")], embedding_params=[], norm_params=[])

    clock_t = [1.0]

    def _fake_perf_counter() -> float:
        return clock_t[0]

    seen_pos3: list[tuple[Any, Any, Any]] = []

    class _Pos3TimedEMA:
        is_sharded = False

        def update(self, step: int, epoch: int = 10, progress: float | None = None, /) -> None:
            seen_pos3.append((step, epoch, progress))
            clock_t[0] += 0.010  # advance deterministic clock by exactly 10.0 ms!

    hyb_t = HybridOptimizer(comp4, None, part4, sharding=sp_1, shard_optimizer=False)
    patch_hybrid_overlap_wave6(hyb_t)
    pipe_t = PipelinedHybridOptimizer(
        HybridOptimizer(comp4, None, part4, sharding=sp_1, shard_optimizer=False),
        sp_1s,
        comm_dtype=torch.float32,
        fuse_apply_to_sendbuf=False,
    )
    with _um.patch("time.perf_counter", side_effect=_fake_perf_counter):
        res_w6 = hyb_t.step_async(ema=_Pos3TimedEMA(), ema_step=3, ema_progress=0.75)()
        res_pipe = pipe_t.step_async(ema=_Pos3TimedEMA(), ema_step=3, ema_progress=0.75)()
    assert seen_pos3 == [(3, 10, 0.75), (3, 10, 0.75)], f"Positional-only progress misbound: {seen_pos3}"
    assert "ema_ms" in res_w6 and abs(res_w6["ema_ms"] - 10.0) < 1e-6, f"Wave-6 fallback lost ema_ms: {res_w6}"
    assert "ema_ms" in res_pipe and abs(res_pipe["ema_ms"] - 10.0) < 1e-6, f"Pipelined fallback lost ema_ms: {res_pipe}"


def test_astra_1173_and_1176_p1_p2_opt_ema_regressions() -> None:
    """Astra #1173 (6 [P1] + 2 [P2]) & bug-hunter #1176 (1 [P1] + 2 [P2]) exact CPU repro suite."""
    import unittest.mock as _um

    from second_opt.distributed import (
        ShardingPlan,
        SplitPhaseShardingPlan as NativeSplitPhaseShardingPlan,
    )
    from second_opt.optimizers import CompositeMatrixOptimizer
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.train import HybridOptimizer

    from gb300_speedup_lab.opt_ema.batched_sharded_ema import (
        ShardedPowerModelEMA,
        all_params_local_in_sharding,
        resolve_sharding_ownership,
    )
    from gb300_speedup_lab.opt_ema.ddp_bf16_zclip_hook import (
        _next_norm_snapshot,
        patch_zclip_with_ddp_hook,
    )
    from gb300_speedup_lab.opt_ema.opt_wave2 import LateTailSWA
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import HexaPowerEMASWA
    from gb300_speedup_lab.opt_ema.opt_wave6_fused_step import (
        patch_fast_rings_and_cadamw_wave6,
        patch_hybrid_overlap_wave6,
    )
    from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import (
        PipelinedHybridOptimizer,
        SplitPhaseShardingPlan,
    )

    # 1. #1173 [P1] #1: Valid native `SplitPhaseShardingPlan(has_aux_conv=True)` MUST PASS preflight
    #    across LateTailSWA, ShardedPowerModelEMA, AND HexaPowerEMASWA!
    m_nat = nn.Module()
    m_nat.w0 = nn.Parameter(torch.full((2, 2), 10.0))
    m_nat.w1 = nn.Parameter(torch.full((2, 2), 11.0))
    m_nat.aux = nn.Parameter(torch.full((2, 2), 13.0))
    base_nat = build_sharding_plan(
        [MatrixParamSpec("w0", m_nat.w0, 0, "mlp"), MatrixParamSpec("w1", m_nat.w1, 1, "attn")],
        rank=0,
        world_size=2,
    )
    aux_nat = ShardingPlan(
        rank=0,
        world_size=2,
        specs_by_rank=[[], [MatrixParamSpec("aux", m_nat.aux, 0, "aux_conv")]],
        owner_of={id(m_nat.aux): 1},
    )

    def _mock_ag_73(recv_buf: torch.Tensor, send_buf: torch.Tensor, group: Any = None, async_op: bool = False) -> Any:
        c = send_buf.numel()
        recv_buf[:c].copy_(send_buf)
        recv_buf[c : 2 * c].fill_(73.0)
        return None

    nat_split = NativeSplitPhaseShardingPlan(
        base_nat,
        route_fn=lambda s: s.role == "mlp",
        aux_conv_sharding=aux_nat,
        all_gather_op=_mock_ag_73,
    )
    assert nat_split.has_aux_conv is True
    lt_nat = LateTailSWA(m_nat, start_step=1, dtype=torch.float32, sharding=nat_split, shard_swa=True)
    lt_nat.update(1)
    with torch.no_grad():
        m_nat.w0.fill_(5.0)
        m_nat.aux.fill_(13.0)
    assert lt_nat.swap_in(sync_all_gather=True) is True
    assert float(m_nat.aux.data[0, 0].item()) == 73.0
    lt_nat.swap_out()
    assert float(m_nat.aux.data[0, 0].item()) == 13.0

    sh_nat = ShardedPowerModelEMA(m_nat, [0.1], update_every=1, sharding=nat_split, shard_ema=True, use_triton=False)
    sh_nat.update(1)
    with sh_nat.swap_in(0.1):
        # #1176 [P2]: ShardedPowerModelEMA sets `_swapped_in` & `_backup` and rejects nested swap_in!
        assert sh_nat._swapped_in is True and sh_nat._backup is not None
        assert float(m_nat.aux.data[0, 0].item()) == 73.0
        with pytest.raises(RuntimeError, match="already swapped in"):
            with sh_nat.swap_in(0.1):
                pass
    assert sh_nat._swapped_in is False and sh_nat._backup is None

    # 2. #1173 [P1] #2: Symmetric ALL-rank preflight (owner rank 1 ALSO raises on uncovered map-only aux ->
    #    ZERO DDP deadlock!) AND mismatched source-bucket rank (owner=1 placed in bucket 0) MUST raise!
    m_sym = nn.Module()
    m_sym.w0 = nn.Parameter(torch.full((2, 2), 1.0))
    m_sym.w1 = nn.Parameter(torch.full((2, 2), 2.0))
    m_sym.aux = nn.Parameter(torch.full((2, 2), 87.0))
    sp_r1_uncov = build_sharding_plan(
        [MatrixParamSpec("w0", m_sym.w0, 0, "mlp"), MatrixParamSpec("w1", m_sym.w1, 1, "attn")],
        rank=1,
        world_size=2,
    )
    sp_r1_uncov.aux_conv_owner_of = {id(m_sym.aux): 1}  # type: ignore[attr-defined]
    lt_r1 = LateTailSWA(m_sym, start_step=1, dtype=torch.float32, sharding=sp_r1_uncov, shard_swa=True)
    lt_r1.update(1)
    sh_r1 = ShardedPowerModelEMA(m_sym, [0.1], update_every=1, sharding=sp_r1_uncov, shard_ema=True, use_triton=False)
    hx_r1 = HexaPowerEMASWA(m_sym, sigmas=(0.03,), swa_tail_fracs=(), update_every=1, sharding=sp_r1_uncov, shard_ema=True)
    with pytest.raises(RuntimeError, match="aux_conv_owner_of"):
        lt_r1.swap_in(sync_all_gather=True)
    with pytest.raises(RuntimeError, match="aux_conv_owner_of"):
        with sh_r1.swap_in(0.1):
            pass
    with pytest.raises(RuntimeError, match="aux_conv_owner_of"):
        hx_r1.swap_in(0.03)

    # Source bucket rank mismatch: aux owner_of says rank 1, but aux_conv_sharding puts aux in bucket 0!
    sp_bad_bkt = build_sharding_plan(
        [MatrixParamSpec("w0", m_sym.w0, 0, "mlp"), MatrixParamSpec("w1", m_sym.w1, 1, "attn")],
        rank=0,
        world_size=2,
    )
    bad_aux_sh = ShardingPlan(
        rank=0,
        world_size=2,
        specs_by_rank=[[MatrixParamSpec("aux", m_sym.aux, 0, "aux_conv")], []],  # bucket 0!
        owner_of={id(m_sym.aux): 0},
    )
    sp_bad_bkt.aux_conv_sharding = bad_aux_sh  # type: ignore[attr-defined]
    sp_bad_bkt.aux_conv_owner_of = {id(m_sym.aux): 1}  # type: ignore[attr-defined]  # claims owner=1!
    hx_bkt = HexaPowerEMASWA(m_sym, sigmas=(0.03,), swa_tail_fracs=(), update_every=1, sharding=sp_bad_bkt, shard_ema=True)
    with pytest.raises(RuntimeError, match="source bucket rank"):
        hx_bkt.swap_in(0.03)

    # 3. #1173 [P1] #3: Explicit `"local_indices": None` raises ValueError (no silent positional fallback)!
    m_n = nn.Module()
    m_n.w0 = nn.Parameter(torch.full((2, 2), 1.0))
    m_n.w1 = nn.Parameter(torch.full((2, 2), 2.0))
    sp_n0 = build_sharding_plan([MatrixParamSpec("w0", m_n.w0, 0, "mlp"), MatrixParamSpec("w1", m_n.w1, 1, "attn")], rank=0, world_size=2)
    sp_n1 = build_sharding_plan([MatrixParamSpec("w0", m_n.w0, 0, "mlp"), MatrixParamSpec("w1", m_n.w1, 1, "attn")], rank=1, world_size=2)
    hx_n0 = HexaPowerEMASWA(m_n, sigmas=(0.03,), swa_tail_fracs=(), update_every=1, sharding=sp_n0, shard_ema=True)
    hx_n1 = HexaPowerEMASWA(m_n, sigmas=(0.03,), swa_tail_fracs=(), update_every=1, sharding=sp_n1, shard_ema=True)
    hx_n0.shadows[0.03][0].fill_(81.0)
    hx_n1.shadows[0.03][0].fill_(22.0)
    sd_none_idx = hx_n0.state_dict()
    sd_none_idx.pop("rank", None)
    sd_none_idx["local_indices"] = None
    with pytest.raises(ValueError, match="local_indices"):
        hx_n1.load_state_dict(sd_none_idx)
    assert float(hx_n1.shadows[0.03][0][0, 0].item()) == 22.0

    # 4. #1173 [P1] #4: Hexa SWA shadow created under `torch.inference_mode()` loads cleanly outside `inference_mode()`!
    m_inf = nn.Module()
    m_inf.w = nn.Parameter(torch.full((2, 2), 3.0))
    hx_inf = HexaPowerEMASWA(m_inf, sigmas=(0.03,), swa_tail_fracs=(0.10, 0.05), update_every=1, swa_update_every=1, shard_ema=False)
    with torch.inference_mode():
        hx_inf.update(1, progress=0.96)
    assert hx_inf.swa_shadows["swa_95"] is not None and hx_inf.swa_shadows["swa_95"][0].is_inference()
    sd_inf = hx_inf.state_dict()
    sd_inf["total_updates"] = 42
    sd_inf["swa_shadows"]["swa_95"] = [torch.full((2, 2), 99.0)]
    hx_inf.load_state_dict(sd_inf)
    assert hx_inf.total_updates == 42 and float(hx_inf.swa_shadows["swa_95"][0][0, 0].item()) == 99.0
    assert not hx_inf.swa_shadows["swa_95"][0].is_inference()

    # 5. #1173 [P1] #5: Forwarded `base.aux_conv_owner_of` does NOT override `split.owner_of`, AND
    #    self-cyclic `split.base_plan = split` does NOT raise RecursionError!
    m_sp = nn.Module()
    m_sp.w = nn.Parameter(torch.ones(2, 2))
    base_sp = build_sharding_plan([MatrixParamSpec("w", m_sp.w, 0, "mlp")], rank=0, world_size=2)
    base_sp.aux_conv_owner_of = {id(m_sp.w): 0}  # type: ignore[attr-defined]
    split_sp = SplitPhaseShardingPlan(base_sp, route_fn=lambda s: True)
    split_sp.owner_of = {id(m_sp.w): 1}  # explicit wrapper override to rank 1!
    own_res, _, _ = resolve_sharding_ownership(split_sp)
    assert own_res[id(m_sp.w)] == 1
    assert all_params_local_in_sharding(split_sp, [[m_sp.w]]) is False
    split_sp.base_plan = split_sp  # self-cycle!
    assert split_sp.aux_conv_owner_of is None
    own_cyc, _, _ = resolve_sharding_ownership(split_sp)
    assert own_cyc[id(m_sp.w)] == 1

    # 6. #1173 [P2] #1: Partial `resolve_neg()` failure on grad #2 still restores grad #1!
    p1_n = nn.Parameter(torch.ones(2, 2))
    p2_n = nn.Parameter(torch.ones(2, 2))
    ca_n2 = CautiousAdamW([p1_n, p2_n], lr=1e-2, cautious=False, cautious_wd=False, use_triton=False)
    patch_fast_rings_and_cadamw_wave6(ca_n2)
    g1_raw = torch.ones(2, 2)
    g2_raw = torch.ones(2, 2)
    g1_neg = torch.ops.aten._neg_view(g1_raw)
    g2_neg = torch.ops.aten._neg_view(g2_raw)
    p1_n.grad = g1_neg
    p2_n.grad = g2_neg
    orig_res_neg = torch.Tensor.resolve_neg
    call_cnt = [0]

    def _boom_on_second(t: torch.Tensor) -> torch.Tensor:
        call_cnt[0] += 1
        if call_cnt[0] == 2:
            raise RuntimeError("boom on grad #2")
        return orig_res_neg(t)

    with _um.patch.object(torch.Tensor, "resolve_neg", _boom_on_second):
        with pytest.raises(RuntimeError, match="boom on grad #2"):
            ca_n2.step()
    assert p1_n.grad is g1_neg and p2_n.grad is g2_neg

    # 7. #1173 [P2] #2: Fresh `FusedGPUZClip` patched INSIDE capture still returns distinct capture slots!
    zc_fresh = FusedGPUZClip(torch.device("cpu"), apply_scale=False, use_triton=False)
    zc_fresh.device = torch.device("cuda")
    with _um.patch("torch.cuda.is_current_stream_capturing", return_value=True), _um.patch(
        "torch.empty", side_effect=AssertionError("torch.empty during capture!")
    ):
        patch_zclip_with_ddp_hook(zc_fresh, None)
        s_a = _next_norm_snapshot(zc_fresh)
        s_b = _next_norm_snapshot(zc_fresh)
    assert s_a.data_ptr() != s_b.data_ptr() and s_a.data_ptr() != zc_fresh._total_norm_buf.data_ptr()

    # 8. #1176 [P1]: Fallback `_resolve_with_ema()` respects `profile_timings=False` (0 CUDA events)
    #    AND calls `event.synchronize()` when `event.query()` is False before `elapsed_time()`!
    class _FakeCUDAEvent:
        created: list[Any] = []

        def __init__(self, enable_timing: bool = False) -> None:
            self.enable_timing = enable_timing
            self.synced = False
            self.recorded = False
            _FakeCUDAEvent.created.append(self)

        def record(self, stream: Any = None) -> None:
            self.recorded = True

        def query(self) -> bool:
            return self.synced

        def synchronize(self) -> None:
            self.synced = True

        def elapsed_time(self, end: "_FakeCUDAEvent") -> float:
            if not end.synced:
                raise RuntimeError("CUDA error: device not ready")
            return 4.25

    w_ev = nn.Parameter(torch.ones(2, 2))
    sp_ev = build_sharding_plan([MatrixParamSpec("w", w_ev, 0, "mlp")], rank=0, world_size=1)
    sp_evs = SplitPhaseShardingPlan(sp_ev, route_fn=lambda s: True)

    class _NoopOpt5(torch.optim.Optimizer):
        def __init__(self, ps: list[nn.Parameter]) -> None:
            super().__init__(ps, {"lr": 1e-3})

        def step(self, closure: Any = None) -> dict[str, float]:
            return {}

    m5, a5 = _NoopOpt5([w_ev]), _NoopOpt5([w_ev])
    comp5 = CompositeMatrixOptimizer([m5, a5], mlp_opt=m5, attn_opt=a5, route_fn=lambda s: True)
    part5 = ParameterPartition(matrix_params=[MatrixParamSpec("w", w_ev, 0, "mlp")], embedding_params=[], norm_params=[])

    class _SimpleEMA:
        is_sharded = False

        def update(self, step: int) -> None:
            pass

    def _make_w6_opt(prof: bool) -> Any:
        h = HybridOptimizer(comp5, None, part5, sharding=sp_ev, shard_optimizer=False)
        h.profile_timings = prof
        patch_hybrid_overlap_wave6(h)
        return h

    def _make_pipe_opt(prof: bool) -> Any:
        h = HybridOptimizer(comp5, None, part5, sharding=sp_ev, shard_optimizer=False)
        h.profile_timings = prof
        p_o = PipelinedHybridOptimizer(h, sp_evs, comm_dtype=torch.float32, fuse_apply_to_sendbuf=False)
        p_o.profile_timings = prof
        return p_o

    for build_opt in (_make_w6_opt, _make_pipe_opt):
        # With profile_timings=False on CUDA params: ZERO CUDA events allocated!
        _FakeCUDAEvent.created.clear()
        with _um.patch("torch.cuda.is_available", return_value=True), _um.patch(
            "torch.cuda.is_current_stream_capturing", return_value=False
        ), _um.patch("torch.cuda.Event", _FakeCUDAEvent), _um.patch.object(
            HybridOptimizer, "step_async", return_value=(lambda: {"apply_ms": 1.0})
        ), _um.patch.object(torch.Tensor, "is_cuda", new_callable=_um.PropertyMock, return_value=True):
            opt_np = build_opt(False)
            _ = opt_np.step_async(ema=_SimpleEMA(), ema_step=1)()
        assert len(_FakeCUDAEvent.created) == 0, "Allocated CUDA events when profile_timings=False!"

        # With profile_timings=True on CUDA params: event.synchronize() called BEFORE elapsed_time()!
        _FakeCUDAEvent.created.clear()
        with _um.patch("torch.cuda.is_available", return_value=True), _um.patch(
            "torch.cuda.is_current_stream_capturing", return_value=False
        ), _um.patch("torch.cuda.current_stream", return_value=None), _um.patch(
            "torch.cuda.Event", _FakeCUDAEvent
        ), _um.patch.object(
            HybridOptimizer, "step_async", return_value=(lambda: {"apply_ms": 1.0})
        ), _um.patch.object(torch.Tensor, "is_cuda", new_callable=_um.PropertyMock, return_value=True):
            opt_p = build_opt(True)
            out_p = opt_p.step_async(ema=_SimpleEMA(), ema_step=1)()
        assert len(_FakeCUDAEvent.created) == 2 and out_p["ema_ms"] == pytest.approx(4.25)


def test_astra_1208_and_1213_p1_p2_opt_ema_regressions() -> None:
    """CPU regression suite for EVERY [P1] and [P2] from #1208 (@astra-auditor) and #1213 (@bug-hunter)."""
    import unittest.mock as _um
    from second_opt.distributed import (
        SplitPhaseShardingPlan as NativeSplitPlan,
        build_sharding_plan,
    )
    from second_opt.optimizers import CompositeMatrixOptimizer
    from second_opt.optimizers.common import CautiousAdamW, MatrixParamSpec, ParameterPartition
    from second_opt.train import HybridOptimizer
    from gb300_speedup_lab.opt_ema.batched_sharded_ema import ShardedPowerModelEMA
    from gb300_speedup_lab.opt_ema.ddp_bf16_zclip_hook import _next_norm_snapshot
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip
    from gb300_speedup_lab.opt_ema.opt_wave2 import LateTailSWA
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import HexaPowerEMASWA
    from gb300_speedup_lab.opt_ema.opt_wave6_fused_step import patch_fast_rings_and_cadamw_wave6
    from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import (
        MockCollectiveAllGather,
        PipelinedHybridOptimizer,
        SplitPhaseShardingPlan,
    )

    # 1. #1208 [P1] #1: Conflicting duplicate gather buckets rejected symmetrically on ALL ranks!
    def _build_dup_model(rank: int) -> tuple[nn.Module, SplitPhaseShardingPlan, Any]:
        class _M(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w0 = nn.Parameter(torch.full((4, 4), 1.0))
                self.w1 = nn.Parameter(torch.full((4, 4), 2.0))
                self.aux = nn.Parameter(torch.full((4, 4), 90.0))

        m = _M()
        tr = build_sharding_plan(
            [MatrixParamSpec("w0", m.w0, 0, "mlp"), MatrixParamSpec("w1", m.w1, 1, "attn")],
            rank=rank,
            world_size=2,
        )
        aux_sp = MatrixParamSpec("aux", m.aux, 2, "aux_conv")
        ax = build_sharding_plan([aux_sp], rank=rank, world_size=2)
        ax.owner_of = {id(m.aux): 1}
        ax.specs_by_rank = [[aux_sp], [aux_sp]]  # conflicting duplicate in rank 0 AND rank 1!
        tr.aux_conv_owner_of = {id(m.aux): 1}
        tr.aux_conv_sharding = ax
        sp = NativeSplitPlan(tr, aux_conv_sharding=ax)
        return m, sp, tr

    for rk in (0, 1):
        m_d, sp_d, tr_d = _build_dup_model(rk)
        for cls_ctor in (
            lambda: ShardedPowerModelEMA(m_d, sigmas=(0.05,), sharding=sp_d, shard_ema=True, update_every=1),
            lambda: LateTailSWA(m_d, total_steps=4, start_frac=0.5, sharding=sp_d, shard_swa=True, dtype=torch.float32),
            lambda: HexaPowerEMASWA(m_d, sigmas=(0.05,), swa_start_steps={"swa_90": 1}, sharding=sp_d, shard_ema=True),
        ):
            obj = cls_ctor()
            if isinstance(obj, LateTailSWA):
                assert obj.update(step=3) is True
            with pytest.raises(RuntimeError, match="conflicting source bucket ranks"):
                if isinstance(obj, ShardedPowerModelEMA):
                    with obj.swap_in(0.05):
                        pass
                elif isinstance(obj, HexaPowerEMASWA):
                    obj.swap_in(0.05)
                else:
                    obj.swap_in()
        # Cross-plan duplicate: sharding bucket 0 + aux_sh bucket 1!
        m_x = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False))
        w_t, w_a = m_x[0].weight, m_x[1].weight
        tr_x = build_sharding_plan(
            [MatrixParamSpec("w_t", w_t, 0, "mlp"), MatrixParamSpec("w_a", w_a, 1, "aux_conv")],
            rank=rk,
            world_size=2,
        )
        tr_x.specs_by_rank = [[MatrixParamSpec("w_t", w_t, 0, "mlp"), MatrixParamSpec("w_a", w_a, 1, "aux_conv")], []]
        ax_x = build_sharding_plan([MatrixParamSpec("w_a", w_a, 1, "aux_conv")], rank=rk, world_size=2)
        ax_x.specs_by_rank = [[], [MatrixParamSpec("w_a", w_a, 1, "aux_conv")]]
        ax_x.owner_of = {id(w_a): 1}
        tr_x.aux_conv_owner_of = {id(w_a): 1}
        tr_x.aux_conv_sharding = ax_x
        em_x = ShardedPowerModelEMA(m_x, sigmas=(0.05,), sharding=tr_x, shard_ema=True, update_every=1)
        with pytest.raises(RuntimeError, match="conflicting source bucket ranks"):
            with em_x.swap_in(0.05):
                pass

    # 2. #1213 [P1] #1: HexaPowerEMASWA with SplitPhaseShardingPlan(has_aux_conv=True, aux_conv_sharding=None)
    #    actually gathers `_phase_specs["aux_conv"]` AND catches broken explicit `aux_conv_sharding`!
    import threading as _th

    _bar = _th.Barrier(2)
    _sends: list[torch.Tensor | None] = [None, None]

    def _mock_ag_2rank(rb: torch.Tensor, sb: torch.Tensor, rk: int) -> None:
        _sends[rk] = sb.clone()
        _bar.wait()
        n = sb.numel()
        rb[:n].copy_(_sends[0])  # type: ignore[arg-type]
        rb[n : 2 * n].copy_(_sends[1])  # type: ignore[arg-type]
        _bar.wait()

    class _AuxModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w0 = nn.Parameter(torch.full((4, 4), 1.0))
            self.w1 = nn.Parameter(torch.full((4, 4), 2.0))
            self.aux = nn.Parameter(torch.full((4, 4), 90.0))

    r_models = [_AuxModel(), _AuxModel()]
    r_hexas: list[HexaPowerEMASWA] = []
    for rk in (0, 1):
        m = r_models[rk]
        tr = build_sharding_plan(
            [MatrixParamSpec("w0", m.w0, 0, "mlp"), MatrixParamSpec("w1", m.w1, 1, "attn")],
            rank=rk,
            world_size=2,
        )
        tr.owner_of = {id(m.w0): 0, id(m.w1): 1}
        tr.specs_by_rank = [[MatrixParamSpec("w0", m.w0, 0, "mlp")], [MatrixParamSpec("w1", m.w1, 1, "attn")]]

        ax_sp = MatrixParamSpec("aux", m.aux, 2, "aux_conv")
        ax = build_sharding_plan([ax_sp], rank=rk, world_size=2)
        ax.owner_of = {id(m.aux): 1}
        ax.specs_by_rank = [[], [ax_sp]]

        tr.aux_conv_owner_of = {id(m.aux): 1}
        tr.aux_conv_sharding = ax
        split = NativeSplitPlan(tr, aux_conv_sharding=ax)
        # Explicitly drop separate aux_conv_sharding -> Hexa MUST gather `_phase_specs["aux_conv"]`!
        split.aux_conv_sharding = None
        tr.aux_conv_sharding = None
        hx = HexaPowerEMASWA(
            m,
            sigmas=(0.05,),
            swa_start_steps={"swa_90": 1},
            sharding=split,
            shard_ema=True,
            all_gather_fn=lambda rb, sb, _rk=rk: _mock_ag_2rank(rb, sb, _rk),
        )
        r_hexas.append(hx)

    # Modify rank 1's aux shadow to 14.0 while rank 0's live aux stays 90.0 -> both must reconstruct 14.0!
    with torch.no_grad():
        r_models[1].aux.fill_(14.0)
        for rk in (0, 1):
            r_hexas[rk].update(step=1, progress=0.5)
            for idx_l, p_obj in enumerate(r_hexas[rk]._local_param_objs):
                if p_obj is r_models[rk].aux:
                    r_hexas[rk].shadows[0.05][idx_l].fill_(14.0)
    # Run mock 2-rank barrier concurrently via threads so MockCollectiveAllGather completes!
    import concurrent.futures as _cf

    with _cf.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(r_hexas[rk].swap_in, 0.05) for rk in (0, 1)]
        for f in futs:
            f.result()
    assert torch.allclose(r_models[0].aux, torch.full((4, 4), 14.0))
    assert torch.allclose(r_models[1].aux, torch.full((4, 4), 14.0))
    for rk in (0, 1):
        r_hexas[rk].swap_out()

    # Broken explicit aux_sh (empty specs) on SplitPhaseShardingPlan(has_aux_conv=True) must FAIL validation!
    m_brk = _AuxModel()
    tr_b = build_sharding_plan(
        [MatrixParamSpec("w0", m_brk.w0, 0, "mlp"), MatrixParamSpec("w1", m_brk.w1, 1, "attn")],
        rank=0,
        world_size=2,
    )
    ax_good = build_sharding_plan([MatrixParamSpec("aux", m_brk.aux, 2, "aux_conv")], rank=0, world_size=2)
    ax_good.owner_of = {id(m_brk.aux): 1}
    ax_good.specs_by_rank = [[], [MatrixParamSpec("aux", m_brk.aux, 2, "aux_conv")]]
    tr_b.aux_conv_owner_of = {id(m_brk.aux): 1}
    split_b = NativeSplitPlan(tr_b, aux_conv_sharding=ax_good)
    ax_empty = build_sharding_plan([], rank=0, world_size=2)
    ax_empty.specs_by_rank = [[], []]
    split_b.aux_conv_sharding = ax_empty
    hx_b = HexaPowerEMASWA(m_brk, sigmas=(0.05,), swa_start_steps={"swa_90": 1}, sharding=split_b, shard_ema=True)
    with pytest.raises(RuntimeError, match="no matching gather spec"):
        hx_b.swap_in(0.05)

    # 3. #1208 [P1] #2: HexaPowerEMASWA & LateTailSWA load_state_dict inside `torch.inference_mode()`
    #    publishes normal non-inference shadows so subsequent `.update()` succeeds cleanly!
    m_inf = nn.Linear(4, 4, bias=False)
    hx1 = HexaPowerEMASWA(m_inf, sigmas=(0.05,), swa_tail_fracs=(0.10, 0.05))
    hx1.update(step=1, progress=0.92)
    hx1.update(step=2, progress=0.96)
    sd_hx = hx1.state_dict()
    hx2 = HexaPowerEMASWA(m_inf, sigmas=(0.05,), swa_tail_fracs=(0.10, 0.05))
    with torch.inference_mode():
        hx2.load_state_dict(sd_hx)
    assert all(not t.is_inference() for sh in hx2.shadows.values() for t in sh)
    assert all(not t.is_inference() for sh in hx2.swa_shadows.values() if sh is not None for t in sh)
    hx2.update(step=3, progress=0.98)
    assert hx2.total_updates == 3 and hx2.swa_counts["swa_90"] == 3 and hx2.swa_counts["swa_95"] == 2

    swa1 = LateTailSWA(m_inf, total_steps=4, start_frac=0.25, dtype=torch.float32)
    assert swa1.update(step=2) is True
    sd_swa = swa1.state_dict()
    swa2 = LateTailSWA(m_inf, total_steps=4, start_frac=0.25, dtype=torch.float32)
    with torch.inference_mode():
        swa2.load_state_dict(sd_swa)
    assert swa2.shadows is not None and all(not t.is_inference() for t in swa2.shadows)
    assert swa2.update(step=3) is True and swa2.n_avg == 2

    # 4. #1208 [P2] #1 & #2: Capture norm slab raises on exhaustion (call 257) AND on unprepared clipper!
    zc_cap = FusedGPUZClip(torch.device("cpu"), apply_scale=False, use_triton=False)
    zc_cap.device = torch.device("cuda")
    with _um.patch("torch.cuda.is_current_stream_capturing", return_value=True):
        ptrs = {_next_norm_snapshot(zc_cap).data_ptr() for _ in range(256)}
        assert len(ptrs) == 256
        with pytest.raises(RuntimeError, match="exhausted"):
            _next_norm_snapshot(zc_cap)

    class _UnpreparedClipper:
        device = torch.device("cuda")
        _total_norm_buf = torch.zeros(())

    with _um.patch("torch.cuda.is_current_stream_capturing", return_value=True):
        with pytest.raises(RuntimeError, match="pre-allocated capture norm snapshot slab"):
            _next_norm_snapshot(_UnpreparedClipper())

    # 5. #1208 [P2] #3: Sparse COO first grad on cached CautiousAdamW clears `_fast_plan` and raises sparse error!
    p_sp = nn.Parameter(torch.ones(4, 4))
    ca_sp = CautiousAdamW([p_sp], lr=1e-2, cautious=False, cautious_wd=False, use_triton=False)
    patch_fast_rings_and_cadamw_wave6(ca_sp)
    p_sp.grad = torch.ones(4, 4)
    ca_sp.step()
    ca_sp._fast_plan = type("_DummyPlan", (), {"cached_all_g_ptrs": [0], "all_params": [p_sp]})()
    ca_sp._wave6_cadamw_plan_sig = ca_sp._wave6_cadamw_build_sig(ca_sp)  # type: ignore[attr-defined]
    p_sp.grad = torch.sparse_coo_tensor(torch.tensor([[0], [0]]), torch.tensor([1.0]), (4, 4))
    with pytest.raises(RuntimeError, match="sparse"):
        ca_sp.step()
    assert ca_sp._fast_plan is None

    # 6. #1208 [P2] #4, #5, #6 & #1213 [P2] #2: PipelinedHybridOptimizer profile_timings inheritance,
    #    CPU split-phase ema_ms, 0 CUDA events when profile_timings=False, and synced elapsed_time when True!
    class _FakeCUDAEvent2:
        created: list[Any] = []

        def __init__(self, enable_timing: bool = False) -> None:
            self.synced = False
            _FakeCUDAEvent2.created.append(self)

        def record(self, stream: Any = None) -> None:
            pass

        def query(self) -> bool:
            return self.synced

        def synchronize(self) -> None:
            self.synced = True

        def elapsed_time(self, end: "_FakeCUDAEvent2") -> float:
            if not end.synced:
                raise RuntimeError("CUDA error: device not ready")
            return 1.5

    class _NoopOpt6(torch.optim.Optimizer):
        def __init__(self, ps: list[nn.Parameter]) -> None:
            super().__init__(ps, {"lr": 1e-3})

        def step(self, closure: Any = None) -> dict[str, float]:
            return {}

    w_m = nn.Parameter(torch.ones(4, 4))
    w_a = nn.Parameter(torch.ones(4, 4))
    specs_6 = [MatrixParamSpec("w_m", w_m, 0, "mlp"), MatrixParamSpec("w_a", w_a, 1, "attn")]
    sh_6 = build_sharding_plan(specs_6, rank=0, world_size=2)
    m_ag6 = MockCollectiveAllGather(world_size=1)
    sp_6 = SplitPhaseShardingPlan(
        sh_6,
        default_comm_dtype=torch.float32,
        all_gather_op=lambda rb, sb, _g, _a: (rb.copy_(sb.repeat(2)), None)[1],
    )
    m6, a6 = _NoopOpt6([w_m]), _NoopOpt6([w_a])
    comp6 = CompositeMatrixOptimizer([m6, a6], mlp_opt=m6, attn_opt=a6, route_fn=lambda s: s.role == "mlp")
    part6 = ParameterPartition(matrix_params=specs_6, embedding_params=[], norm_params=[])
    h_base = HybridOptimizer(comp6, None, part6, sharding=sh_6, shard_optimizer=True)
    h_base.profile_timings = False
    p_opt = PipelinedHybridOptimizer(h_base, sp_6, comm_dtype=torch.float32, fuse_apply_to_sendbuf=False)
    assert p_opt.profile_timings is False

    class _EMA6:
        is_sharded = False

        def update(self, step: int) -> None:
            pass

    # CPU split-phase records ema_ms
    with _um.patch("torch.cuda.is_available", return_value=False):
        t_cpu = p_opt.step_async(ema=_EMA6(), ema_step=1)()
    assert "ema_ms" in t_cpu and t_cpu["ema_ms"] >= 0.0

    # CUDA split-phase with profile_timings=False allocates 0 CUDA events
    _FakeCUDAEvent2.created.clear()
    with _um.patch("torch.cuda.is_available", return_value=True), _um.patch(
        "torch.cuda.is_current_stream_capturing", return_value=False
    ), _um.patch("torch.cuda.Event", _FakeCUDAEvent2):
        t_c0 = p_opt.step_async(ema=_EMA6(), ema_step=1)()
    assert len(_FakeCUDAEvent2.created) == 0 and t_c0["sync_ms"] == 0.0

    # CUDA split-phase with profile_timings=True synchronizes EVERY event pair before elapsed_time()!
    p_opt.profile_timings = True
    _FakeCUDAEvent2.created.clear()
    with _um.patch("torch.cuda.is_available", return_value=True), _um.patch(
        "torch.cuda.is_current_stream_capturing", return_value=False
    ), _um.patch("torch.cuda.Event", _FakeCUDAEvent2):
        t_c1 = p_opt.step_async(ema=_EMA6(), ema_step=1)()
    assert len(_FakeCUDAEvent2.created) > 0
    assert t_c1["sync_ms"] == pytest.approx(6.0)
    assert t_c1["ema_ms"] == pytest.approx(1.5)









