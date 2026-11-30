"""Unit tests for `[CARBON P0-1]` wrapper `param_groups` identity/refresh and `[ASTRA P1-5]` OKLS fork-resume parity."""

from __future__ import annotations

import io
import math
from typing import Any

import pytest
import torch
import torch.nn as nn

from second_opt.model import ParameterPartition
from second_opt.optimizers import CompositeMatrixOptimizer
from second_opt.optimizers.common import CautiousAdamW, _CompositeAuxOptimizer
from second_opt.optimizers.okls import OKLSOptimizer
from second_opt.train import (
    HybridOptimizer,
    create_optimizer,
    discover_external_optimizers,
    set_lr_scale,
)

discover_external_optimizers()


def _device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _to_cpu_via_weights_only_torch_load(sd: dict[str, Any]) -> dict[str, Any]:
    """Serialize `sd` via `torch.save` and reload with `weights_only=True` on CPU (matches fork resume)."""
    buf = io.BytesIO()
    torch.save(sd, buf)
    buf.seek(0)
    return torch.load(buf, map_location="cpu", weights_only=True)


def _iter_leaf_optimizers(opt: Any) -> list[tuple[str, torch.optim.Optimizer]]:
    out: list[tuple[str, torch.optim.Optimizer]] = []
    seen: set[int] = set()

    def _walk(node: Any, path: str) -> None:
        if node is None or id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, torch.optim.Optimizer):
            out.append((path or "root", node))
            return
        for attr in ("matrix_opt", "aux_opt", "attn_opt", "mlp_opt", "aux_adam_opt", "pre_aux_conv_opt", "post_aux_conv_opt"):
            child = getattr(node, attr, None)
            if child is not None and child is not node:
                _walk(child, f"{path}.{attr}" if path else attr)
        subs = getattr(node, "sub_optimizers", None)
        if isinstance(subs, (list, tuple)):
            for idx, child in enumerate(subs):
                _walk(child, f"{path}.sub{idx}" if path else f"sub{idx}")

    _walk(opt, "")
    return out


class _MiniHybV3Model(nn.Module):
    """Minimal model exercising all 5 leaf optimizers of `hyb_norokls_normuon_v3`."""

    def __init__(self, d: int = 64) -> None:
        super().__init__()
        self.stem_conv = nn.Conv2d(16, 64, kernel_size=3, padding=1, bias=False)
        self.corr_proj = nn.Conv2d(16, 64, kernel_size=3, padding=1, bias=False)
        self.attn_qkv = nn.Linear(d, d, bias=False)
        self.attn_out = nn.Linear(d, d, bias=False)
        self.mlp_fc1 = nn.Linear(d, d * 2, bias=False)
        self.mlp_fc2 = nn.Linear(d * 2, d, bias=False)
        self.decoder_conv = nn.Conv2d(16, 64, kernel_size=3, padding=1, bias=False)
        self.norm = nn.LayerNorm(d)
        self.emb = nn.Embedding(16, d)


def _partition_mini_hyb_model(model: _MiniHybV3Model) -> ParameterPartition:
    from second_opt.model import MatrixParamSpec

    matrix_params = [
        MatrixParamSpec(name="blocks.0.attn.qkv.weight", param=model.attn_qkv.weight, layer_idx=0, role="attn"),
        MatrixParamSpec(name="blocks.0.attn.out.weight", param=model.attn_out.weight, layer_idx=0, role="attn"),
        MatrixParamSpec(name="blocks.0.mlp.fc1.weight", param=model.mlp_fc1.weight, layer_idx=0, role="mlp"),
        MatrixParamSpec(name="blocks.0.mlp.fc2.weight", param=model.mlp_fc2.weight, layer_idx=0, role="mlp"),
    ]
    embedding_params = [
        ("stem.conv.weight", model.stem_conv.weight),
        ("corr_enc.proj.weight", model.corr_proj.weight),
        ("decoder.conv.weight", model.decoder_conv.weight),
        ("tok_emb.weight", model.emb.weight),
    ]
    norm_params = [
        ("norm.weight", model.norm.weight),
        ("norm.bias", model.norm.bias),
    ]
    return ParameterPartition(
        matrix_params=matrix_params,
        embedding_params=embedding_params,
        norm_params=norm_params,
    )


def _assign_deterministic_grads(model: nn.Module, seed: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for p in model.parameters():
        g = torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.05
        p.grad = g.to(device=p.device, dtype=p.dtype)


# =============================================================================
# 1. [CARBON P0-1] Wrapper `param_groups` identity & live propagation
# =============================================================================


@pytest.mark.parametrize("aux_opt_mode", ["cautious_adamw", "adamw"])
def test_carbon_p0_1_hyb_v3_param_groups_never_orphaned(aux_opt_mode: str) -> None:
    """Verify `HybridOptimizer`, `CompositeMatrixOptimizer`, and `_CompositeAuxOptimizer` never orphan `param_groups`."""
    dev = _device()
    torch.manual_seed(123)
    m1 = _MiniHybV3Model(d=64).to(dev)
    part1 = _partition_mini_hyb_model(m1)
    opt1 = create_optimizer(
        "hyb_norokls_normuon_v3",
        partition=part1,
        sharding=None,
        lr=0.028,
        aux_lr=1.0e-3,
        weight_decay=0.02,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={
            "aux_opt_mode": aux_opt_mode,
            "split_aux_conv_pre_post": True,
            "use_cudagraph": False,
            "aux_conv_use_cudagraph": False,
            "aux_use_cudagraph": False,
            "profile_timings": False,
        },
    )
    assert isinstance(opt1, HybridOptimizer)
    assert isinstance(opt1.matrix_opt, CompositeMatrixOptimizer)
    assert isinstance(opt1.aux_opt, _CompositeAuxOptimizer)

    leaves1 = _iter_leaf_optimizers(opt1)
    assert len(leaves1) == 5, f"Expected 5 leaves (attn, mlp, adam, pre_conv, post_conv), got {[p for p, _ in leaves1]}"

    # Step 3 times so every leaf populates state buffers
    for s in range(3):
        _assign_deterministic_grads(m1, seed=100 + s)
        opt1.step()

    # Subtest A: Wrapper `load_state_dict` preserves dict identity AND `set_lr_scale(opt1, 0.1)` updates every leaf!
    ids_before = [id(g) for g in opt1.param_groups]
    leaf_ids_before = {path: [id(g) for g in leaf.param_groups] for path, leaf in leaves1}

    sd_full = _to_cpu_via_weights_only_torch_load(opt1.state_dict())
    opt1.load_state_dict(sd_full)

    ids_after = [id(g) for g in opt1.param_groups]
    assert ids_after == ids_before, "Wrapper param_groups dict identity was not preserved across load_state_dict!"
    for path, leaf in leaves1:
        assert [id(g) for g in leaf.param_groups] == leaf_ids_before[path], (
            f"Leaf {path!r} param_groups dict identity was not preserved!"
        )

    set_lr_scale(opt1, 0.1)
    for path, leaf in leaves1:
        for gi, g in enumerate(leaf.param_groups):
            expected_lr = float(g["base_lr"]) * 0.1
            assert math.isclose(float(g["lr"]), expected_lr, rel_tol=1e-9, abs_tol=1e-12), (
                f"Leaf {path}[{gi}] lr={g['lr']} != expected {expected_lr} after wrapper load_state_dict + set_lr_scale!"
            )

    # Subtest B: Direct leaf `load_state_dict` (simulating `train_vos.py:_load_optimizer_fork_state` on unpatched leaves!)
    m2 = _MiniHybV3Model(d=64).to(dev)
    with torch.no_grad():
        for p2, p1 in zip(m2.parameters(), m1.parameters()):
            p2.copy_(p1)
    part2 = _partition_mini_hyb_model(m2)
    opt2 = create_optimizer(
        "hyb_norokls_normuon_v3",
        partition=part2,
        sharding=None,
        lr=0.028,
        aux_lr=1.0e-3,
        weight_decay=0.02,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={
            "aux_opt_mode": aux_opt_mode,
            "split_aux_conv_pre_post": True,
            "use_cudagraph": False,
            "aux_conv_use_cudagraph": False,
            "aux_use_cudagraph": False,
            "profile_timings": False,
        },
    )
    leaves2 = _iter_leaf_optimizers(opt2)
    leaf_sds = {path: _to_cpu_via_weights_only_torch_load(leaf.state_dict()) for path, leaf in leaves1}
    for path, leaf2 in leaves2:
        hp_before = [{k: v for k, v in g.items() if k != "params"} for g in leaf2.param_groups]
        leaf2.load_state_dict(leaf_sds[path])
        for g, hp in zip(leaf2.param_groups, hp_before):
            g.update(hp)

    # `set_lr_scale(opt2, 0.1)` MUST update EVERY leaf optimizer's `lr` even without calling wrapper.load_state_dict!
    set_lr_scale(opt2, 0.1)
    wrapper_group_ids = {id(g) for g in opt2.param_groups}
    for path, leaf2 in leaves2:
        for gi, g in enumerate(leaf2.param_groups):
            assert id(g) in wrapper_group_ids, f"Leaf {path}[{gi}] dict is orphaned from opt2.param_groups!"
            expected_lr = float(g["base_lr"]) * 0.1
            assert math.isclose(float(g["lr"]), expected_lr, rel_tol=1e-9, abs_tol=1e-12), (
                f"Leaf {path}[{gi}] lr={g['lr']} != expected {expected_lr} after direct leaf load_state_dict!"
            )

    # Also verify CautiousAdamW standalone load_state_dict preserves dict identity
    if aux_opt_mode == "cautious_adamw":
        adam_leaf = opt2.aux_opt.aux_adam_opt
        assert isinstance(adam_leaf, CautiousAdamW)
        adam_ids_before = [id(g) for g in adam_leaf.param_groups]
        adam_leaf.load_state_dict(_to_cpu_via_weights_only_torch_load(adam_leaf.state_dict()))
        assert [id(g) for g in adam_leaf.param_groups] == adam_ids_before


# =============================================================================
# 2. [ASTRA P1-5] OKLS exact 1-step & multi-step fork-resume parity
# =============================================================================


def test_astra_p1_5_okls_cpu_8x8_exact_parity() -> None:
    """Exact reproduction of Astra P1-5 CPU 8x8 test: step 9 vs 9, 0.0 param diff, zero spurious refresh."""
    gen = torch.Generator(device="cpu").manual_seed(2026)
    w_init = torch.randn((8, 8), generator=gen, dtype=torch.float32) * 0.1
    grads = [torch.randn((8, 8), generator=gen, dtype=torch.float32) * 0.05 for _ in range(14)]

    w_ref = nn.Parameter(w_init.clone())
    opt_ref = OKLSOptimizer(
        [w_ref],
        lr=0.028,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=4,
        refresh_freq=25,
        exact_cov_tracking=True,
        sketch_mode="ortho",
        normuon_norm=True,
        cautious_wd=True,
        sketch_seed=777,
        use_cudagraph=False,
    )

    for s in range(8):
        set_lr_scale(opt_ref, 1.0 - 0.02 * s)
        w_ref.grad = grads[s].clone()
        opt_ref.step()

    plan_ref = opt_ref._group_plans[0]
    assert plan_ref.step == 8
    ref_refresh_count_at_fork = plan_ref.refresh_count
    ref_rng_at_fork = plan_ref.rng_counter
    ref_dt_at_fork = plan_ref.dim_buckets[0].dt

    # Fork save & reload via `torch.save` + `torch.load(..., weights_only=True)`
    sd_fork = _to_cpu_via_weights_only_torch_load(opt_ref.state_dict())
    w_fork = nn.Parameter(w_ref.detach().clone())
    opt_fork = OKLSOptimizer(
        [w_fork],
        lr=0.028,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=4,
        refresh_freq=25,
        exact_cov_tracking=True,
        sketch_mode="ortho",
        normuon_norm=True,
        cautious_wd=True,
        sketch_seed=777,
        use_cudagraph=False,
    )
    opt_fork.load_state_dict(sd_fork)

    plan_fork = opt_fork._group_plans[0]
    assert plan_fork.step == 8, f"Expected restored step=8, got {plan_fork.step}"
    assert plan_fork.rng_counter == ref_rng_at_fork
    assert plan_fork.refresh_count == ref_refresh_count_at_fork, "Spurious immediate refresh triggered on load_state_dict!"
    assert plan_fork.matrix_buckets[0].nor_steps == [8]
    assert plan_fork.dim_buckets[0].dt == ref_dt_at_fork
    assert not plan_fork.force_refresh

    # Continue both for 6 steps (steps 9..14) and verify exact parity on EVERY step!
    for s in range(8, 14):
        scale = 1.0 - 0.02 * s
        set_lr_scale(opt_ref, scale)
        set_lr_scale(opt_fork, scale)
        w_ref.grad = grads[s].clone()
        w_fork.grad = grads[s].clone()
        opt_ref.step()
        opt_fork.step()

        assert opt_fork._group_plans[0].step == opt_ref._group_plans[0].step == s + 1
        assert opt_fork._group_plans[0].refresh_count == opt_ref._group_plans[0].refresh_count
        max_diff = float((w_fork.detach() - w_ref.detach()).abs().max().item())
        assert max_diff == 0.0, f"Step {s + 1} CPU parity mismatch: max_diff={max_diff:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "mode_name,okls_kw",
    [
        (
            "it_cancels_regular_cg",
            dict(
                decomp_mode="it_cancels",
                q_poles=4,
                sketch_rank=8,
                refresh_freq=10,
                exact_cov_tracking=True,
                sketch_mode="ortho",
                use_bf16_apply=True,
                normuon_norm=True,
                cautious_wd=True,
                staggered_refresh=False,
                bg_staggered_refresh=False,
                use_cudagraph=True,
            ),
        ),
        (
            "it_cancels_staggered_cg",
            dict(
                decomp_mode="it_cancels",
                q_poles=4,
                sketch_rank=8,
                refresh_freq=12,
                exact_cov_tracking=True,
                sketch_mode="ortho",
                use_bf16_apply=True,
                normuon_norm=True,
                cautious_wd=True,
                staggered_refresh=True,
                stag_max_chunks=4,
                bg_staggered_refresh=False,
                use_cudagraph=True,
            ),
        ),
        (
            "it_cancels_bg_staggered_cg",
            dict(
                decomp_mode="it_cancels",
                q_poles=4,
                sketch_rank=8,
                refresh_freq=12,
                exact_cov_tracking=True,
                sketch_mode="ortho",
                use_bf16_apply=True,
                normuon_norm=True,
                cautious_wd=True,
                staggered_refresh=True,
                stag_max_chunks=4,
                bg_staggered_refresh=True,
                use_cudagraph=True,
            ),
        ),
        (
            "it_cancels_blocked_onesided",
            dict(
                decomp_mode="it_cancels",
                q_poles=4,
                sketch_rank=8,
                refresh_freq=10,
                exact_cov_tracking=True,
                sketch_mode="ortho",
                use_bf16_apply=True,
                normuon_norm=True,
                cautious_wd=True,
                max_precond_dim=64,
                one_sided_dim_threshold=64,
                use_cudagraph=True,
            ),
        ),
        (
            "eigh_periodic",
            dict(
                decomp_mode="eigh",
                update_freq=4,
                normuon_norm=True,
                cautious_wd=True,
                use_cudagraph=False,
            ),
        ),
        (
            "cans_steady_cg",
            dict(
                decomp_mode="cans",
                update_freq=1,
                normuon_norm=True,
                cautious_wd=True,
                use_cudagraph=True,
            ),
        ),
    ],
)
def test_astra_p1_5_okls_cuda_exact_parity_all_modes(mode_name: str, okls_kw: dict[str, Any]) -> None:
    """Verify exact 1-step and multi-step fork-resume parity on CUDA across all OKLS modes (incl. CG & BG stagger)."""
    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(31415)
    shapes = [(64, 64), (64, 64), (128, 64)] if mode_name == "it_cancels_blocked_onesided" else [(64, 64), (64, 64), (64, 32)]
    w_inits = [torch.randn(sh, generator=gen, dtype=torch.float32) * 0.08 for sh in shapes]
    n_pre = 8
    n_post = 6
    grads = [
        [torch.randn(sh, generator=gen, dtype=torch.float32) * 0.05 for sh in shapes]
        for _ in range(n_pre + n_post)
    ]

    p_ref = [nn.Parameter(w.to(dev)) for w in w_inits]
    opt_ref = OKLSOptimizer(p_ref, lr=0.025, sketch_seed=4242, profile_timings=False, **okls_kw)
    is_bg = bool(okls_kw.get("bg_staggered_refresh", False))

    for s in range(n_pre):
        if is_bg and s > 0:
            opt_ref.launch_pending_bg_refresh()
        set_lr_scale(opt_ref, 1.0 - 0.03 * s)
        for p, g in zip(p_ref, grads[s]):
            p.grad = g.to(dev)
        opt_ref.step()

    # Exercise mid-run `set_refresh_freq` right at fork boundary for bg_staggered_refresh!
    if is_bg:
        opt_ref.set_refresh_freq(16)

    torch.cuda.synchronize()
    plan_ref = opt_ref._group_plans[0]
    assert plan_ref.step == n_pre
    ref_counts_at_fork = (
        plan_ref.refresh_count,
        plan_ref.staggered_refresh_count,
        plan_ref.rng_counter,
        [db.dt for db in plan_ref.dim_buckets],
        [list(db.dt_vec) for db in plan_ref.dim_buckets],
        [db.stag_cursor for db in plan_ref.dim_buckets],
        [list(mb.nor_steps) for mb in plan_ref.matrix_buckets],
        opt_ref.refresh_freq,
        opt_ref._pending_refresh_freq,
    )

    sd_fork = _to_cpu_via_weights_only_torch_load(opt_ref.state_dict())

    p_fork = [nn.Parameter(p.detach().clone()) for p in p_ref]
    opt_fork = OKLSOptimizer(p_fork, lr=0.025, sketch_seed=4242, profile_timings=False, **okls_kw)
    opt_fork.load_state_dict(sd_fork)

    plan_fork = opt_fork._group_plans[0]
    assert plan_fork.step == n_pre
    fork_counts_after_load = (
        plan_fork.refresh_count,
        plan_fork.staggered_refresh_count,
        plan_fork.rng_counter,
        [db.dt for db in plan_fork.dim_buckets],
        [list(db.dt_vec) for db in plan_fork.dim_buckets],
        [db.stag_cursor for db in plan_fork.dim_buckets],
        [list(mb.nor_steps) for mb in plan_fork.matrix_buckets],
        opt_fork.refresh_freq,
        opt_fork._pending_refresh_freq,
    )
    assert fork_counts_after_load == ref_counts_at_fork, (
        f"[{mode_name}] Restored OKLS metadata mismatch:\n  fork={fork_counts_after_load}\n  ref ={ref_counts_at_fork}"
    )

    # Continue for n_post steps (crossing scheduled refresh / staggered refresh / pending_refresh_freq transitions)
    for s in range(n_pre, n_pre + n_post):
        if is_bg:
            opt_ref.launch_pending_bg_refresh()
            opt_fork.launch_pending_bg_refresh()
        scale = 1.0 - 0.03 * s
        set_lr_scale(opt_ref, scale)
        set_lr_scale(opt_fork, scale)
        for pr, pf, g in zip(p_ref, p_fork, grads[s]):
            g_dev = g.to(dev)
            pr.grad = g_dev
            pf.grad = g_dev.clone()
        opt_ref.step()
        opt_fork.step()

        assert opt_fork._group_plans[0].step == opt_ref._group_plans[0].step == s + 1
        assert opt_fork._group_plans[0].rng_counter == opt_ref._group_plans[0].rng_counter
        assert opt_fork._group_plans[0].refresh_count == opt_ref._group_plans[0].refresh_count
        assert (
            opt_fork._group_plans[0].staggered_refresh_count
            == opt_ref._group_plans[0].staggered_refresh_count
        )
        assert opt_fork.refresh_freq == opt_ref.refresh_freq
        assert opt_fork._pending_refresh_freq == opt_ref._pending_refresh_freq

        torch.cuda.synchronize()
        for pi, (pr, pf) in enumerate(zip(p_ref, p_fork)):
            torch.testing.assert_close(
                pf.detach(),
                pr.detach(),
                rtol=1e-5,
                atol=1e-6,
                msg=f"[{mode_name}] step={s + 1} param[{pi}] diverged after fork resume!",
            )

    opt_ref.close()
    opt_fork.close()


def test_okls_legacy_checkpoint_without_okls_meta_and_double_roundtrip() -> None:
    """Legacy checkpoints lacking `okls_meta` load cleanly, and double round-trip before step preserves metadata."""
    dev = _device()
    gen = torch.Generator(device="cpu").manual_seed(999)
    w0 = torch.randn((16, 16), generator=gen, dtype=torch.float32) * 0.1
    grads = [torch.randn((16, 16), generator=gen, dtype=torch.float32) * 0.05 for _ in range(6)]

    # 1. Double round-trip without stepping in between preserves step & metadata
    p1 = nn.Parameter(w0.to(dev))
    opt1 = OKLSOptimizer([p1], lr=0.02, decomp_mode="it_cancels", exact_cov_tracking=True, normuon_norm=True)
    for s in range(4):
        p1.grad = grads[s].to(dev)
        opt1.step()

    sd1 = _to_cpu_via_weights_only_torch_load(opt1.state_dict())
    p2 = nn.Parameter(p1.detach().clone())
    opt2 = OKLSOptimizer([p2], lr=0.02, decomp_mode="it_cancels", exact_cov_tracking=True, normuon_norm=True)
    opt2.load_state_dict(sd1)
    sd2 = _to_cpu_via_weights_only_torch_load(opt2.state_dict())

    p3 = nn.Parameter(p1.detach().clone())
    opt3 = OKLSOptimizer([p3], lr=0.02, decomp_mode="it_cancels", exact_cov_tracking=True, normuon_norm=True)
    opt3.load_state_dict(sd2)
    assert opt3._group_plans[0].step == 4
    assert opt3._group_plans[0].rng_counter == opt1._group_plans[0].rng_counter

    p1.grad = grads[4].to(dev)
    p3.grad = grads[4].to(dev)
    opt1.step()
    opt3.step()
    torch.testing.assert_close(p3.detach(), p1.detach(), rtol=1e-5, atol=1e-6)

    # 2. Legacy checkpoint (no `okls_meta` key) falls back cleanly and remains finite
    sd_legacy = _to_cpu_via_weights_only_torch_load(opt1.state_dict())
    sd_legacy.pop("okls_meta", None)
    p_leg = nn.Parameter(p1.detach().clone())
    opt_leg = OKLSOptimizer([p_leg], lr=0.02, decomp_mode="it_cancels", exact_cov_tracking=True, normuon_norm=True)
    opt_leg.load_state_dict(sd_legacy)
    assert opt_leg._group_plans[0].step == 1
    p_leg.grad = grads[5].to(dev)
    opt_leg.step()
    assert torch.isfinite(p_leg).all()

    # 3. Loading a fresh (step=0) state_dict resets a previously stepped optimizer cleanly
    p_fresh = nn.Parameter(w0.to(dev))
    opt_fresh = OKLSOptimizer([p_fresh], lr=0.02, decomp_mode="it_cancels", exact_cov_tracking=True, normuon_norm=True)
    sd_fresh = _to_cpu_via_weights_only_torch_load(opt_fresh.state_dict())
    opt_leg.load_state_dict(sd_fresh)
    assert opt_leg._group_plans == {}
    p_leg.grad = grads[0].to(dev)
    opt_leg.step()
    assert opt_leg._group_plans[0].step == 1
    assert torch.isfinite(p_leg).all()
