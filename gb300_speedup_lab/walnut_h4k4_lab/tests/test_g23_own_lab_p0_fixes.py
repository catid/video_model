"""CPU regression & causal vector-clock verification suite for Round-3 Own-Lab P0 fixes (#2867).

Covers:
  1. Fix L1 (`gb300_speedup_lab/opt_ema/opt_wave6_fused_step.py` + `batched_sharded_ema.py`):
     - Exhaustive 16-cell `(is_split x req_dual x has_post_aux_conv x do_sync)` matrix + heterogeneous
       empty-shard ranks (`has_composite=False` on peer rank), proving rank-uniform collective order
       (`0` DDP deadlocks) and causal vector-clock happens-before (`CautiousAdamW.step` on
       `_aux_side_stream` strictly precedes `_launch_gmoe_expert_sync_async` BF16 pack on `opt_stream`).
     - End-to-end 2-rank simulated GMoE expert + post-aux-conv ZeRO-1 step across Step 1 (`do_sync=True`),
       Step 2 (`do_sync=False` `no_sync`), and Step 3 (`do_sync=True` flush) with `torch.enable_grad()`,
       proving bitwise `remote_expert == owner_expert.bfloat16().float()` after every synced step.
     - Plain-plan `aux_conv_sharding` EMA overlap guard (`can_overlap_ema=False` when remote `aux_conv`
       shadows are replicated on plain `ShardingPlan`, `can_overlap_ema=True` on `SplitPhaseShardingPlan`),
       plus `batched_sharded_ema` fallback when `owner_of == {}` with `gmoe_expert_sharding`.
     - Custom/mock `aux_opt` fallback (`can_split_post_gmoe=False`) and `except BaseException:` cleanup
       proving `gmoe_exp_handle.wait()` runs even if an earlier handle `.wait()` raises.
  2. Fix L2 (`gb300_speedup_lab/walnut_h4k4_lab/g12_kernel_opt_sm103.py`):
     - `_prev_honors_per_group` rejects class-patched `StabV2`, instance-patched `StabV2`, unit-RMS
       `StabV2` omitting `scale_g`, closure-helper `StabV2`, and stock `ae84b63` router, while
       accepting authentic Walnut `StabV1`, `g5._g5_router_logits`, and `b2._g8b2_router_logits`.
"""

from __future__ import annotations

from contextlib import contextmanager
import threading
import types
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.distributed import (
    MatrixParamSpec,
    ShardingPlan,
    SplitPhaseShardingPlan,
    build_sharding_plan,
    register_gmoe_expert_sharding,
)
from second_opt.optimizers import CompositeMatrixOptimizer
from second_opt.optimizers.common import CautiousAdamW, _CompositeAuxOptimizer
from second_opt.train import HybridOptimizer

from gb300_speedup_lab.opt_ema.batched_sharded_ema import (
    ShardedPowerModelEMA,
    all_params_local_in_sharding,
    mock_all_gather_models_fp32,
    resolve_sharding_ownership,
)
from gb300_speedup_lab.opt_ema.opt_wave2 import LateTailSWA
from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import HexaPowerEMASWA
from gb300_speedup_lab.opt_ema.pipelined_bf16_allgather import (
    SplitPhaseShardingPlan as LabPipelinedSplitPlan,
)
from gb300_speedup_lab.opt_ema.opt_wave6_fused_step import (
    patch_hybrid_overlap_wave6,
    unpatch_hybrid_overlap_wave6,
)
from gb300_speedup_lab.walnut_h4k4_lab import g12_kernel_opt_sm103 as g12
from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5
from gb300_speedup_lab.walnut_h4k4_lab import g8_trunk_bw_fusions as b2


# =============================================================================
# Causal Vector-Clock CUDA Stream/Event Simulator (100% Pure CPU, 0 GPU)
# =============================================================================


class _VCEnv:
    """Deterministic causal vector-clock simulator for `torch.cuda.Stream` / `Event` on CPU."""

    def __init__(self) -> None:
        self._next_sid = 0
        self.main_stream = self.new_stream(name="main")
        self.cur_stream: _VCStream = self.main_stream

    def new_stream(self, device: Any = None, priority: int = 0, name: str | None = None) -> "_VCStream":
        sid = self._next_sid
        self._next_sid += 1
        sname = name or f"s{sid}_p{priority}"
        return _VCStream(self, sname, device=device or torch.device("cpu"))


class _VCStream:
    def __init__(self, env: _VCEnv, name: str, device: Any) -> None:
        self.env = env
        self.name = name
        self.device = torch.device("cpu") if device is None else device
        self.vc: dict[str, int] = {name: 0}

    def tick(self) -> dict[str, int]:
        self.vc[self.name] = self.vc.get(self.name, 0) + 1
        return dict(self.vc)

    def wait_event(self, ev: "_VCEvent") -> None:
        assert ev.recorded_vc is not None, f"Stream {self.name} waited on unrecorded event!"
        for k, v in ev.recorded_vc.items():
            if v > self.vc.get(k, 0):
                self.vc[k] = v
        self.tick()


class _VCEvent:
    def __init__(self, enable_timing: bool = False) -> None:
        self.enable_timing = enable_timing
        self.recorded_vc: dict[str, int] | None = None

    def record(self, stream: _VCStream | None = None) -> None:
        st = stream if stream is not None else _get_active_env().cur_stream
        self.recorded_vc = st.tick()

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        return None

    def elapsed_time(self, other: "_VCEvent") -> float:
        return 0.125


_TLS = threading.local()


def _get_active_env() -> _VCEnv:
    env = getattr(_TLS, "env", None)
    if env is None:
        env = _VCEnv()
        _TLS.env = env
    return env


def _vc_happens_before(before: dict[str, int], after: dict[str, int]) -> bool:
    """Return True iff every causal component of `before` is <= `after`."""
    return all(after.get(k, 0) >= v for k, v in before.items())


class _FakeCudaParamProxy:
    """Lightweight param_groups proxy satisfying `p.is_cuda == True` on pure-CPU runs."""

    def __init__(self) -> None:
        self.is_cuda = True
        self.device = torch.device("cpu")


@contextmanager
def _simulated_cuda_streams(monkeypatch: pytest.MonkeyPatch) -> _VCEnv:
    env = _VCEnv()
    _TLS.env = env

    @contextmanager
    def _stream_ctx(st: _VCStream | None):
        if st is None:
            yield
            return
        cur_env = _get_active_env()
        prev = cur_env.cur_stream
        cur_env.cur_stream = st
        try:
            yield
        finally:
            cur_env.cur_stream = prev

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _get_active_env().cur_stream)
    monkeypatch.setattr(
        torch.cuda,
        "Stream",
        lambda device=None, priority=0: _get_active_env().new_stream(device=device, priority=priority),
    )
    monkeypatch.setattr(torch.cuda, "Event", _VCEvent)
    monkeypatch.setattr(torch.cuda, "stream", _stream_ctx)
    yield env


# =============================================================================
# 1. Fix L1 Tests: Wave-6 16-Cell Matrix, Causal Ordering, EMA Guard, Cleanup
# =============================================================================


def _run_simulated_rank_step(
    *,
    monkeypatch: pytest.MonkeyPatch,
    is_split: bool,
    req_dual: bool,
    has_post_aux_conv: bool,
    do_sync: bool,
    rank: int,
    empty_local_attn_on_rank1: bool = False,
) -> dict[str, Any]:
    """Execute one `_wave6_step_async` step on a simulated rank and record causal VCs + collectives."""
    torch.manual_seed(100)
    p_mlp0 = nn.Parameter(torch.randn(4, 4, dtype=torch.float32))
    p_mlp1 = nn.Parameter(torch.randn(4, 4, dtype=torch.float32))
    p_attn0 = nn.Parameter(torch.randn(4, 4, dtype=torch.float32))
    p_attn1 = nn.Parameter(torch.randn(4, 4, dtype=torch.float32))
    p_pre = nn.Parameter(torch.randn(4, dtype=torch.float32))
    p_post0 = nn.Parameter(torch.randn(2, 2, 1, 1, dtype=torch.float32))
    p_post1 = nn.Parameter(torch.randn(2, 2, 1, 1, dtype=torch.float32))
    p_exp0 = nn.Parameter(torch.randn(2, 4, dtype=torch.float32))
    p_exp1 = nn.Parameter(torch.randn(2, 4, dtype=torch.float32))

    all_ps = [p_mlp0, p_mlp1, p_attn0, p_attn1, p_pre, p_post0, p_post1, p_exp0, p_exp1]
    for idx, p in enumerate(all_ps):
        p.grad = torch.full_like(p, 0.05 * (idx + 1))

    world_size = 2 if do_sync else 1
    eff_rank = rank if do_sync else 0

    if empty_local_attn_on_rank1:
        # Both attn params owned by rank 0 -> rank 1 has an empty local attn shard (`attn_opt=None`)!
        mat_specs = [
            MatrixParamSpec(name="b.0.mlp.w", param=p_mlp0, layer_idx=0, role="mlp"),
            MatrixParamSpec(name="b.1.mlp.w", param=p_mlp1, layer_idx=1, role="mlp"),
            MatrixParamSpec(name="b.0.attn.w", param=p_attn0, layer_idx=0, role="attn"),
            MatrixParamSpec(name="b.1.attn.w", param=p_attn1, layer_idx=1, role="attn"),
        ]
        sbr = (
            [[mat_specs[0], mat_specs[2], mat_specs[3]], [mat_specs[1]]]
            if world_size == 2
            else [mat_specs]
        )
        owner_of = {id(sp.param): r_i for r_i, sps in enumerate(sbr) for sp in sps}
        base_plan = ShardingPlan(rank=eff_rank, world_size=world_size, specs_by_rank=sbr, owner_of=owner_of)
    else:
        mat_specs = [
            MatrixParamSpec(name="b.0.mlp.w", param=p_mlp0, layer_idx=0, role="mlp"),
            MatrixParamSpec(name="b.0.attn.w", param=p_attn0, layer_idx=0, role="attn"),
            MatrixParamSpec(name="b.1.mlp.w", param=p_mlp1, layer_idx=1, role="mlp"),
            MatrixParamSpec(name="b.1.attn.w", param=p_attn1, layer_idx=1, role="attn"),
        ]
        sbr = (
            [[mat_specs[0], mat_specs[1]], [mat_specs[2], mat_specs[3]]]
            if world_size == 2
            else [mat_specs]
        )
        owner_of = {id(sp.param): r_i for r_i, sps in enumerate(sbr) for sp in sps}
        base_plan = ShardingPlan(rank=eff_rank, world_size=world_size, specs_by_rank=sbr, owner_of=owner_of)

    conv_specs = [
        MatrixParamSpec(name="dec.c0.w", param=p_post0, layer_idx=0, role="aux_conv"),
        MatrixParamSpec(name="dec.c1.w", param=p_post1, layer_idx=1, role="aux_conv"),
    ]
    conv_sbr = [[conv_specs[0]], [conv_specs[1]]] if world_size == 2 else [conv_specs]
    conv_plan = ShardingPlan(
        rank=eff_rank,
        world_size=world_size,
        specs_by_rank=conv_sbr,
        owner_of={id(sp.param): r_i for r_i, sps in enumerate(conv_sbr) for sp in sps},
    )

    exp_specs = [
        MatrixParamSpec(name="b.2.gmoe.e0", param=p_exp0, layer_idx=2, role="gmoe_expert"),
        MatrixParamSpec(name="b.3.gmoe.e1", param=p_exp1, layer_idx=3, role="gmoe_expert"),
    ]
    exp_sbr = [[exp_specs[0]], [exp_specs[1]]] if world_size == 2 else [exp_specs]
    exp_plan = ShardingPlan(
        rank=eff_rank,
        world_size=world_size,
        specs_by_rank=exp_sbr,
        owner_of={id(sp.param): r_i for r_i, sps in enumerate(exp_sbr) for sp in sps},
    )
    base_plan.gmoe_expert_sharding = exp_plan
    base_plan.owner_of.update(exp_plan.owner_of)

    collectives: list[str] = []
    waited_collectives: list[str] = []
    vcs: dict[str, dict[str, int]] = {}

    with _simulated_cuda_streams(monkeypatch) as env:

        def _make_handle(tag: str, pack_fn=None):
            vcs[f"launch:{tag}"] = env.cur_stream.tick()
            collectives.append(tag)
            if pack_fn is not None:
                pack_fn()

            def _wait() -> None:
                vcs[f"wait:{tag}"] = env.cur_stream.tick()
                waited_collectives.append(tag)

            return SimpleNamespace(wait=_wait)

        if is_split:
            sharding: ShardingPlan = SplitPhaseShardingPlan(
                base_plan,
                route_fn=lambda s: ".mlp." in s.name,
                aux_conv_sharding=conv_plan,
                gmoe_expert_sharding=exp_plan,
            )
            monkeypatch.setattr(
                sharding,
                "sync_phase_async",
                lambda phase, *a, **kw: _make_handle(
                    phase,
                    pack_fn=(
                        (lambda: vcs.__setitem__(
                            "gmoe_pack_val",
                            {"val": float(exp_sbr[eff_rank][0].param.detach()[0, 0].item())},  # type: ignore[dict-item]
                        ))
                        if phase == "gmoe_experts"
                        else None
                    ),
                ),
            )
        else:
            sharding = base_plan
            monkeypatch.setattr(sharding, "sync_parameters_async", lambda *a, **kw: _make_handle("full"))
            monkeypatch.setattr(conv_plan, "sync_parameters_async", lambda *a, **kw: _make_handle("aux_conv"))
            monkeypatch.setattr(
                exp_plan,
                "sync_parameters_async",
                lambda *a, **kw: _make_handle(
                    "gmoe_experts",
                    pack_fn=lambda: vcs.__setitem__(
                        "gmoe_pack_val",
                        {"val": float(exp_sbr[eff_rank][0].param.detach()[0, 0].item())},  # type: ignore[dict-item]
                    ),
                ),
            )

        local_mlps = [sp.param for sp in sbr[eff_rank] if ".mlp." in sp.name]
        local_attns = [sp.param for sp in sbr[eff_rank] if ".attn." in sp.name]

        class _TrackedSGD(torch.optim.SGD):
            def __init__(self, params: list[nn.Parameter], tag: str) -> None:
                super().__init__(params, lr=0.1)
                self._tag = tag

            @torch.no_grad()
            def step(self, closure=None):  # type: ignore[override]
                res = super().step(closure)
                vcs[f"step:{self._tag}"] = env.cur_stream.tick()
                return res

        mlp_sub = _TrackedSGD(local_mlps, "mlp") if local_mlps else None
        attn_sub = _TrackedSGD(local_attns, "attn") if local_attns else None
        if mlp_sub is not None and attn_sub is not None:
            matrix_opt: Any = CompositeMatrixOptimizer([mlp_sub, attn_sub], mlp_opt=mlp_sub, attn_opt=attn_sub)
        else:
            matrix_opt = mlp_sub if mlp_sub is not None else attn_sub
            assert matrix_opt is not None

        owned_exp = [sp.param for sp in exp_sbr[eff_rank]]
        cadamw = CautiousAdamW(owned_exp, lr=0.05, weight_decay=0.0, use_cudagraph=False)
        orig_cadamw_step = cadamw.step

        def _tracked_cadamw_step(closure=None):
            out = orig_cadamw_step(closure)
            vcs["step:cadamw"] = env.cur_stream.tick()
            return out

        cadamw.step = _tracked_cadamw_step  # type: ignore[method-assign]

        owned_convs = [sp.param for sp in conv_sbr[eff_rank]]
        if has_post_aux_conv:
            pre_conv_opt = _TrackedSGD([p_pre], "pre_conv")
            post_conv_opt: torch.optim.Optimizer | None = _TrackedSGD(owned_convs, "post_conv")
            sub_list: list[torch.optim.Optimizer] = [cadamw, pre_conv_opt, post_conv_opt]
        else:
            pre_conv_opt = _TrackedSGD([p_pre, *owned_convs], "pre_conv")
            post_conv_opt = None
            sub_list = [cadamw, pre_conv_opt]

        aux_opt = _CompositeAuxOptimizer(
            sub_list,
            aux_adam_opt=cadamw,
            pre_aux_conv_opt=pre_conv_opt,
            post_aux_conv_opt=post_conv_opt,
            aux_conv_sharding=conv_plan,
            gmoe_expert_sharding=exp_plan,
        )
        # Allow `_CompositeAuxOptimizer.step_pre_trunk` & `_launch_gmoe_expert_sync_async` to see CUDA proxy
        fake_proxy = _FakeCudaParamProxy()
        monkeypatch.setattr(
            _CompositeAuxOptimizer,
            "param_groups",
            property(lambda self_a: [{"params": [fake_proxy], "lr": 0.05}]),
        )
        exp_plan.all_specs.append(SimpleNamespace(param=fake_proxy))  # type: ignore[arg-type]

        hyb = HybridOptimizer(
            matrix_opt=matrix_opt,
            aux_opt=aux_opt,
            partition=SimpleNamespace(matrix_params=mat_specs),  # type: ignore[arg-type]
            sharding=sharding,
            shard_optimizer=do_sync,
        )
        hyb.enable_dual_stream(req_dual)
        monkeypatch.setattr(
            HybridOptimizer,
            "param_groups",
            property(lambda self_o: [{"params": [fake_proxy], "lr": 0.1}]),
        )
        assert patch_hybrid_overlap_wave6(hyb) is True

        exp_before = float(owned_exp[0].detach()[0, 0].item())
        with torch.enable_grad():
            resolve_fn = hyb.step_async(ema=None, ema_step=None, defer_trunk_wait=False)
        stats = resolve_fn()
        assert isinstance(stats, dict)
        exp_after = float(owned_exp[0].detach()[0, 0].item())
        assert exp_after != exp_before, "Owned GMoE expert must update during CautiousAdamW step!"
        assert unpatch_hybrid_overlap_wave6(hyb) is True

    return {
        "collectives": collectives,
        "waited_collectives": waited_collectives,
        "vcs": vcs,
        "exp_after": exp_after,
    }


@pytest.mark.parametrize("is_split", [False, True])
@pytest.mark.parametrize("req_dual", [False, True])
@pytest.mark.parametrize("has_post_aux_conv", [False, True])
@pytest.mark.parametrize("do_sync", [False, True])
def test_fix_l1_wave6_full_16cell_matrix_and_heterogeneous_ranks(
    monkeypatch: pytest.MonkeyPatch,
    is_split: bool,
    req_dual: bool,
    has_post_aux_conv: bool,
    do_sync: bool,
) -> None:
    """Verify 0 deadlocks, 0 stream races, and exact owner-before-pack causal order across all 16 cells."""
    r0 = _run_simulated_rank_step(
        monkeypatch=monkeypatch,
        is_split=is_split,
        req_dual=req_dual,
        has_post_aux_conv=has_post_aux_conv,
        do_sync=do_sync,
        rank=0,
        empty_local_attn_on_rank1=True,
    )
    if not do_sync:
        assert r0["collectives"] == []
        assert r0["waited_collectives"] == []
        return

    # Peer Rank 1 has an EMPTY local attention shard (`has_composite=False` on Rank 1 vs `True` on Rank 0)!
    r1 = _run_simulated_rank_step(
        monkeypatch=monkeypatch,
        is_split=is_split,
        req_dual=req_dual,
        has_post_aux_conv=has_post_aux_conv,
        do_sync=do_sync,
        rank=1,
        empty_local_attn_on_rank1=True,
    )

    expected = (
        ["mlp", "attn", "aux_conv", "gmoe_experts"]
        if is_split
        else ["full", "aux_conv", "gmoe_experts"]
    )
    assert r0["collectives"] == expected
    assert r1["collectives"] == expected, (
        f"Rank-asymmetric collective deadlock: rank0={r0['collectives']} vs rank1={r1['collectives']}"
    )
    assert set(r0["waited_collectives"]) == set(expected)
    assert set(r1["waited_collectives"]) == set(expected)

    for r in (r0, r1):
        vcs = r["vcs"]
        # Vector-clock proof: CautiousAdamW on `_aux_side_stream` strictly happens-before `gmoe_experts` pack!
        assert _vc_happens_before(vcs["step:cadamw"], vcs["launch:gmoe_experts"]), (
            f"Stream race! step:cadamw VC={vcs['step:cadamw']} not <= launch:gmoe_experts VC={vcs['launch:gmoe_experts']}"
        )
        # Value proof: packed expert value equals step-t UPDATED expert, never pre-step value!
        assert vcs["gmoe_pack_val"]["val"] == pytest.approx(r["exp_after"], abs=1e-7)


def test_fix_l1_two_rank_bf16_gmoe_expert_bitwise_sync_and_plain_plan_ema_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove bitwise `remote == owner.bfloat16().float()` across sync/no_sync/flush AND plain-plan EMA guard."""

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp0 = nn.Parameter(torch.full((4, 4), 1.0, dtype=torch.float32))
            self.attn0 = nn.Parameter(torch.full((4, 4), 2.0, dtype=torch.float32))
            self.mlp1 = nn.Parameter(torch.full((4, 4), 3.0, dtype=torch.float32))
            self.attn1 = nn.Parameter(torch.full((4, 4), 4.0, dtype=torch.float32))
            self.conv0 = nn.Parameter(torch.full((2, 2, 1, 1), 0.5, dtype=torch.float32))
            self.conv1 = nn.Parameter(torch.full((2, 2, 1, 1), -0.5, dtype=torch.float32))
            self.pre_b = nn.Parameter(torch.full((4,), 0.25, dtype=torch.float32))
            self.exp0 = nn.Parameter(torch.full((2, 4), 0.75, dtype=torch.float32))
            self.exp1 = nn.Parameter(torch.full((2, 4), -0.75, dtype=torch.float32))

    torch.manual_seed(7)
    m0 = _ToyModel()
    m1 = _ToyModel()
    with torch.no_grad():
        for p0, p1 in zip(m0.parameters(), m1.parameters()):
            p1.copy_(p0)

    # Shared in-memory 2-rank lockstep all_gather exchange keyed by call index per step
    ag_exchange: dict[int, list[torch.Tensor | None]] = {}
    ag_barriers: dict[int, threading.Barrier] = {}
    ag_lock = threading.Lock()

    def _make_rank_stack(model: _ToyModel, rk: int, use_split_plan: bool):
        mat_specs = [
            MatrixParamSpec("b.0.mlp.w", model.mlp0, 0, "mlp"),
            MatrixParamSpec("b.0.attn.w", model.attn0, 0, "attn"),
            MatrixParamSpec("b.1.mlp.w", model.mlp1, 1, "mlp"),
            MatrixParamSpec("b.1.attn.w", model.attn1, 1, "attn"),
        ]
        base = build_sharding_plan(mat_specs, rank=rk, world_size=2)
        conv_specs = [
            MatrixParamSpec("dec.c0.w", model.conv0, 0, "aux_conv"),
            MatrixParamSpec("dec.c1.w", model.conv1, 1, "aux_conv"),
        ]
        conv_sh = build_sharding_plan(conv_specs, rank=rk, world_size=2)
        exp_specs = [
            MatrixParamSpec("b.2.gmoe.e0", model.exp0, 2, "gmoe_expert"),
            MatrixParamSpec("b.3.gmoe.e1", model.exp1, 3, "gmoe_expert"),
        ]
        exp_sh = build_sharding_plan(exp_specs, rank=rk, world_size=2)
        register_gmoe_expert_sharding(base, exp_sh)

        seq = {"idx": 0}

        def _ag_op(out_t: torch.Tensor, in_t: torch.Tensor, group: Any, async_op: bool):
            call_id = seq["idx"]
            seq["idx"] += 1
            with ag_lock:
                slots = ag_exchange.setdefault(call_id, [None, None])
                bar = ag_barriers.setdefault(call_id, threading.Barrier(2, timeout=5.0))
                slots[rk] = in_t.detach().clone()

            def _wait() -> None:
                bar.wait()
                assert slots[0] is not None and slots[1] is not None
                assert slots[0].shape == slots[1].shape and slots[0].dtype == slots[1].dtype, (
                    f"Collective #{call_id} mismatch: rank0={slots[0].shape}/{slots[0].dtype} vs rank1={slots[1].shape}/{slots[1].dtype}"
                )
                out_t.copy_(torch.cat([slots[0], slots[1]], dim=0))

            return SimpleNamespace(wait=_wait)

        base._all_gather_op = _ag_op
        conv_sh._all_gather_op = _ag_op
        exp_sh._all_gather_op = _ag_op

        sh: ShardingPlan = (
            SplitPhaseShardingPlan(
                base,
                route_fn=lambda s: ".mlp." in s.name,
                aux_conv_sharding=conv_sh,
                gmoe_expert_sharding=exp_sh,
                all_gather_op=_ag_op,
            )
            if use_split_plan
            else base
        )

        owned_mlp = [model.mlp0] if rk == 0 else [model.mlp1]
        owned_attn = [model.attn0] if rk == 0 else [model.attn1]
        mlp_opt = torch.optim.SGD(owned_mlp, lr=0.2)
        attn_opt = torch.optim.SGD(owned_attn, lr=0.2)
        comp = CompositeMatrixOptimizer([mlp_opt, attn_opt], mlp_opt=mlp_opt, attn_opt=attn_opt)

        owned_exp = [model.exp0] if rk == 0 else [model.exp1]
        cadamw = CautiousAdamW(owned_exp, lr=0.1, weight_decay=0.01, use_cudagraph=False)
        pre_opt = torch.optim.SGD([model.pre_b], lr=0.1)
        owned_conv = [model.conv0] if rk == 0 else [model.conv1]
        post_opt = torch.optim.SGD(owned_conv, lr=0.25)
        aux_opt = _CompositeAuxOptimizer(
            [cadamw, pre_opt, post_opt],
            aux_adam_opt=cadamw,
            pre_aux_conv_opt=pre_opt,
            post_aux_conv_opt=post_opt,
            aux_conv_sharding=conv_sh,
            gmoe_expert_sharding=exp_sh,
        )
        hyb = HybridOptimizer(
            comp,
            aux_opt,
            partition=SimpleNamespace(matrix_params=mat_specs),  # type: ignore[arg-type]
            sharding=sh,
            shard_optimizer=True,
        )
        hyb.enable_dual_stream(True)
        ema = ShardedPowerModelEMA(model, sigmas=[0.05], update_every=1, sharding=sh, use_triton=False)
        return hyb, ema, seq

    # Test A: Plain `ShardingPlan` (reproduces G21-B builder where `aux_conv_sharding` lives only on `aux_opt`!)
    hyb0, ema0, seq0 = _make_rank_stack(m0, 0, use_split_plan=False)
    hyb1, ema1, seq1 = _make_rank_stack(m1, 1, use_split_plan=False)
    fake_proxy = _FakeCudaParamProxy()

    ema_order: list[str] = []
    orig_ema0_update = ema0.update

    def _wrapped_ema0_update(*a, **kw):
        ema_order.append(f"ema0_conv1={float(m0.conv1.detach().view(-1)[0].item()):.6f}")
        return orig_ema0_update(*a, **kw)

    ema0.update = _wrapped_ema0_update  # type: ignore[method-assign]

    with _simulated_cuda_streams(monkeypatch):
        monkeypatch.setattr(
            _CompositeAuxOptimizer,
            "param_groups",
            property(lambda self_a: [{"params": [fake_proxy], "lr": 0.1}]),
        )
        monkeypatch.setattr(
            HybridOptimizer,
            "param_groups",
            property(lambda self_o: [{"params": [fake_proxy], "lr": 0.2}]),
        )
        assert patch_hybrid_overlap_wave6(hyb0) is True
        assert patch_hybrid_overlap_wave6(hyb1) is True

        # Run Step 1 (`do_sync=True`), Step 2 (`do_sync=False` `no_sync`), and Step 3 (`do_sync=True` flush)
        # concurrently across 2 threads with lockstep `threading.Barrier(2)` collectives!
        for step_idx, sync_flag in ((1, True), (2, False), (3, True)):
            ag_exchange.clear()
            ag_barriers.clear()
            seq0["idx"] = 0
            seq1["idx"] = 0
            hyb0.shard_optimizer = sync_flag
            hyb1.shard_optimizer = sync_flag
            ema_order.clear()

            for idx, (p0, p1) in enumerate(zip(m0.parameters(), m1.parameters())):
                g_val = 0.03 * step_idx * (idx + 1)
                p0.grad = torch.full_like(p0, g_val)
                p1.grad = torch.full_like(p1, g_val)

            errs: list[BaseException] = []

            def _worker(hyb_r: HybridOptimizer, ema_r: ShardedPowerModelEMA) -> None:
                _TLS.env = _VCEnv()
                try:
                    hyb_r.step_async(ema=ema_r, ema_step=step_idx)()
                except BaseException as exc:  # pragma: no cover
                    errs.append(exc)

            t0 = threading.Thread(target=_worker, args=(hyb0, ema0))
            t1 = threading.Thread(target=_worker, args=(hyb1, ema1))
            t0.start()
            t1.start()
            t0.join(timeout=10.0)
            t1.join(timeout=10.0)
            assert not t0.is_alive() and not t1.is_alive(), "Deadlock across 2 ranks!"
            if errs:
                raise errs[0]

            if sync_flag:
                # Acceptance gate (Astra R2 :33): bitwise equality of EVERY remote expert with `owner.bfloat16().float()`!
                assert torch.equal(m1.exp0.data, m0.exp0.data.bfloat16().float())
                assert torch.equal(m0.exp1.data, m1.exp1.data.bfloat16().float())
                # Remote post-aux convs synchronized cleanly AND plain-plan `ema0.update` observed the
                # UNPACKED `m1.conv1` value (proving `can_overlap_ema == False` waited for `post_aux_handle`!)
                assert torch.equal(m1.conv0.data, m0.conv0.data) or torch.equal(
                    m1.conv0.data, m0.conv0.data.bfloat16().float()
                )
                assert torch.equal(m0.conv1.data, m1.conv1.data) or torch.equal(
                    m0.conv1.data, m1.conv1.data.bfloat16().float()
                )
                expected_conv1 = float(m0.conv1.detach().view(-1)[0].item())
                assert ema_order == [f"ema0_conv1={expected_conv1:.6f}"], (
                    f"Plain-plan EMA ran BEFORE post_aux_conv unpack: {ema_order} vs {expected_conv1:.6f}"
                )
            else:
                # During `no_sync` (Step 2), local owners diverge while remote copies stay at Step 1
                assert not torch.equal(m1.exp0.data, m0.exp0.data.bfloat16().float())

        # Test B: `SplitPhaseShardingPlan` (`use_split_plan=True`) -> `ema_split` ONLY tracks local
        # Rank-0 params, so `can_overlap_ema == True` and `ema_split.update` overlaps BEFORE `gmoe_experts` wait!
        hyb_sp, ema_sp, _ = _make_rank_stack(m0, 0, use_split_plan=True)
        assert patch_hybrid_overlap_wave6(hyb_sp) is True
        sp_trace: list[str] = []
        orig_sp_ema = ema_sp.update
        ema_sp.update = lambda *a, **kw: (sp_trace.append("ema_update"), orig_sp_ema(*a, **kw))[1]  # type: ignore[method-assign]

        def _traced_sync_phase(phase: str, *a, **kw):
            sp_trace.append(f"launch:{phase}")
            return SimpleNamespace(wait=lambda: sp_trace.append(f"wait:{phase}"))

        monkeypatch.setattr(hyb_sp.sharding, "sync_phase_async", _traced_sync_phase)
        for p0 in m0.parameters():
            p0.grad = torch.full_like(p0, 0.01)
        hyb_sp.step_async(ema=ema_sp, ema_step=5)()
        assert sp_trace.index("launch:gmoe_experts") < sp_trace.index("ema_update") < sp_trace.index("wait:gmoe_experts"), (
            f"Split-plan EMA failed to overlap gmoe_experts AG: {sp_trace}"
        )


def test_fix_l1_mock_aux_fallback_exception_cleanup_and_ema_empty_owner_of(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mock `aux_opt` fallback, `except BaseException:` `gmoe_exp_handle.wait()`, and EMA `owner_of={}`."""
    # 1. `batched_sharded_ema` fallback when a custom plan has `owner_of == {}` + `gmoe_expert_sharding`
    p_loc = nn.Parameter(torch.ones(2, 2))
    p_rem = nn.Parameter(torch.ones(2, 2))
    exp_sh = ShardingPlan(
        rank=0,
        world_size=2,
        specs_by_rank=[
            [MatrixParamSpec("e0", p_loc, 0, "gmoe_expert")],
            [MatrixParamSpec("e1", p_rem, 1, "gmoe_expert")],
        ],
        owner_of={id(p_loc): 0, id(p_rem): 1},
    )
    custom_plan = SimpleNamespace(
        rank=0,
        world_size=2,
        specs_by_rank=[[], []],
        owner_of={},
        gmoe_expert_sharding=exp_sh,
    )
    resolved_owners, _, _ = resolve_sharding_ownership(custom_plan)
    assert resolved_owners[id(p_loc)] == 0 and resolved_owners[id(p_rem)] == 1
    assert all_params_local_in_sharding(custom_plan, [[p_loc]]) is True
    assert all_params_local_in_sharding(custom_plan, [[p_loc, p_rem]]) is False

    # 2. Mock `aux_opt` WITHOUT `_launch_*` + `gmoe_expert_sharding (ws=2)` defers `step_post_trunk_async` after `step_pre_trunk`
    p_m = nn.Parameter(torch.ones(4, 4))
    p_m.grad = torch.ones_like(p_m)
    base_sh = build_sharding_plan([MatrixParamSpec("m0", p_m, 0, "mlp")], rank=0, world_size=2)
    events: list[str] = []
    fake_proxy = _FakeCudaParamProxy()

    with _simulated_cuda_streams(monkeypatch):
        monkeypatch.setattr(
            base_sh,
            "sync_parameters_async",
            lambda *a, **kw: (events.append("launch:full"), SimpleNamespace(wait=lambda: events.append("wait:full")))[1],
        )
        mock_aux = SimpleNamespace(
            has_post_trunk=True,
            param_groups=[{"params": [fake_proxy], "lr": 0.1}],
            gmoe_expert_sharding=SimpleNamespace(world_size=2, rank=0, owner_of={}),
            step_pre_trunk=lambda **kw: events.append("step_pre_trunk"),
            step_post_trunk_async=lambda **kw: (
                events.append("step_post_trunk_async"),
                SimpleNamespace(wait=lambda: events.append("wait:mock_post")),
            )[1],
        )
        hyb_mock = HybridOptimizer(
            torch.optim.SGD([p_m], lr=0.1),
            mock_aux,  # type: ignore[arg-type]
            partition=SimpleNamespace(matrix_params=[]),  # type: ignore[arg-type]
            sharding=base_sh,
            shard_optimizer=True,
        )
        monkeypatch.setattr(
            HybridOptimizer,
            "param_groups",
            property(lambda self_o: [{"params": [fake_proxy], "lr": 0.1}]),
        )
        patch_hybrid_overlap_wave6(hyb_mock)
        hyb_mock.step_async()()
        assert events.index("step_pre_trunk") < events.index("step_post_trunk_async")
        assert "wait:mock_post" in events

        # 3. `except BaseException:` cleanup MUST await `gmoe_exp_handle` even if `post_aux_handle.wait()` raises!
        waited: list[str] = []

        def _bad_post_wait() -> None:
            waited.append("post_aux_wait_raised")
            raise RuntimeError("simulated post_aux wait failure")

        split_aux = SimpleNamespace(
            has_post_trunk=True,
            param_groups=[{"params": [fake_proxy], "lr": 0.1}],
            post_aux_conv_opt=SimpleNamespace(step=lambda: waited.append("post_conv_step")),
            _launch_aux_conv_sync_async=lambda **kw: SimpleNamespace(wait=_bad_post_wait),
            _launch_gmoe_expert_sync_async=lambda **kw: SimpleNamespace(
                wait=lambda: waited.append("gmoe_exp_waited_in_except")
            ),
            step_pre_trunk=lambda **kw: waited.append("step_pre_trunk"),
            aux_conv_sharding=None,
            gmoe_expert_sharding=None,
        )
        hyb_exc = HybridOptimizer(
            torch.optim.SGD([p_m], lr=0.1),
            split_aux,  # type: ignore[arg-type]
            partition=SimpleNamespace(matrix_params=[]),  # type: ignore[arg-type]
            sharding=base_sh,
            shard_optimizer=True,
        )
        patch_hybrid_overlap_wave6(hyb_exc)
        bad_ema = SimpleNamespace(
            is_sharded=True,
            _strict_local_ownership=True,
            _local_param_objs=[p_m],
            update=lambda *a, **kw: (_ for _ in ()).throw(ValueError("boom inside overlapped EMA")),
        )
        with pytest.raises(ValueError, match="boom inside overlapped EMA"):
            hyb_exc.step_async(ema=bad_ema, ema_step=1)()
        assert "gmoe_exp_waited_in_except" in waited, f"gmoe_exp_handle was leaked on exception: {waited}"
        assert hyb_exc._trunk_pending is False


# =============================================================================
# 2. Fix L2 Tests: `g5` + `g8` + `g12` Router Guard (`Patch-GMoE-StabV2`)
# =============================================================================


def test_fix_l2_g12_router_preserves_stabv2_and_accepts_authentic_stabv1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `g5.router_logits_mirrorable` + `g12._prev_honors_per_group` preserve all `StabV2` variants."""
    from second_opt.vos.gmoe.layers import VideoGroupedMoE, _atleast_fp32

    # Isolated verbatim stock `ae84b63` class method (immune to earlier `T13._install_walnut_gmoe_semantics` mutation!)
    def _stock_ae84b63_router(self: Any, z_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = z_pre.shape[0]
        dev_type = z_pre.device.type
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            nw = self.inner_norm.weight
            if nw is not None:
                z = F.rms_norm(z_pre, (self.d_model,), nw.to(z_pre.dtype) * self.scale_g, self.inner_norm.eps)
            else:
                z = F.rms_norm(z_pre, (self.d_model,), None, self.inner_norm.eps) * self.scale_g
            z_rtr = _atleast_fp32(z)
            rin = z_rtr.view(t, self.groups, self.d_g)
            logits = torch.einsum("tgd,gnd->tgn", rin, self.router_w.to(z_rtr.dtype))
        return z, logits

    monkeypatch.setattr(VideoGroupedMoE, "_router_logits", _stock_ae84b63_router)
    assert g12._prev_honors_per_group(_stock_ae84b63_router) is False

    # (a) `Patch-GMoE-StabV2` (`per_group_norm` + `rsqrt(1 + mean(logits^2)/144)`)
    def _stabv2_rsqrt_router(self: Any, z_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = z_pre.shape[0]
        if self.per_group_norm:
            zg = z_pre.float().view(t, self.groups, self.d_g)
            z = (
                F.rms_norm(zg, (self.d_g,), None, self.inner_norm.eps)
                * self.inner_norm.weight.view(1, self.groups, self.d_g)
            ).reshape(t, self.d_model)
        else:
            z = F.rms_norm(z_pre.float(), (self.d_model,), self.inner_norm.weight, self.inner_norm.eps)
        logits = torch.einsum("tgd,gnd->tgn", z.view(t, self.groups, self.d_g), self.router_w.float())
        logits = logits * torch.rsqrt(1.0 + logits.square().mean(dim=-1, keepdim=True) / 144.0)
        return z.to(z_pre.dtype), logits

    assert g12._prev_honors_per_group(_stabv2_rsqrt_router) is False

    # (c) Unit-RMS `StabV2` omitting `scale_g` even when using ONLY names inside `g5._ROUTER_KNOWN_NAMES`!
    def _stabv2_unit_rms_no_scale_g(self: Any, z_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = z_pre.shape[0]
        if self.per_group_norm:
            zg = z_pre.view(t, self.groups, self.d_g)
            z_unit = F.rms_norm(zg, (self.d_g,), None, self.inner_norm.eps)
            nw_g = self.inner_norm.weight.to(z_pre.dtype).view(1, self.groups, self.d_g)
            z = (z_unit * nw_g).reshape(t, self.d_model)
        else:
            z = F.rms_norm(z_pre, (self.d_model,), self.inner_norm.weight.to(z_pre.dtype), self.inner_norm.eps)
        rin = z.to(torch.float32).view(t, self.groups, self.d_g)
        logits = torch.einsum("tgd,gnd->tgn", rin, self.router_w.to(torch.float32))
        if self.router_logit_softcap > 0.0:
            logits = self.router_logit_softcap * torch.tanh(logits / self.router_logit_softcap)
        return z, logits

    assert set(_stabv2_unit_rms_no_scale_g.__code__.co_names) <= g5._ROUTER_KNOWN_NAMES
    assert g12._prev_honors_per_group(_stabv2_unit_rms_no_scale_g) is False

    # (d) Closure-captured helper (`co_freevars` carries custom softcap helper even if `scale_g` appears)
    def _make_closure_stabv2():
        custom_group_softcap = lambda x: x * torch.rsqrt(1.0 + x.pow(2).mean(dim=-1, keepdim=True) / 144.0)

        def _closure_router(self: Any, z_pre: torch.Tensor):
            t = z_pre.shape[0]
            if self.per_group_norm:
                zg = z_pre.view(t, self.groups, self.d_g)
                z = (F.rms_norm(zg, (self.d_g,), None, self.inner_norm.eps) * self.scale_g).reshape(t, self.d_model)
            else:
                z = z_pre
            logits = torch.einsum("tgd,gnd->tgn", z.to(torch.float32).view(t, self.groups, self.d_g), self.router_w)
            return z, custom_group_softcap(logits)

        return _closure_router

    closure_stabv2 = _make_closure_stabv2()
    assert g12._prev_honors_per_group(closure_stabv2) is False

    # (f) Authentic Walnut `StabV1` + `g5._g5_router_logits` + `b2._g8b2_router_logits` -> True
    def _authentic_stabv1_router(self: Any, z_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = z_pre.shape[0]
        dev_type = z_pre.device.type
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            nw = self.inner_norm.weight
            if self.per_group_norm:
                zg = z_pre.view(t, self.groups, self.d_g)
                z_unit = F.rms_norm(zg, (self.d_g,), None, self.inner_norm.eps)
                nw_g = (nw.to(z_pre.dtype) * self.scale_g).view(1, self.groups, self.d_g)
                z = (z_unit * nw_g).reshape(t, self.d_model)
            else:
                z = F.rms_norm(z_pre, (self.d_model,), nw.to(z_pre.dtype) * self.scale_g, self.inner_norm.eps)
            rin = z.to(torch.float32).view(t, self.groups, self.d_g)
            logits = torch.einsum("tgd,gnd->tgn", rin, self.router_w.to(torch.float32))
            if self.router_logit_scale != 1.0:
                logits = logits * self.router_logit_scale
            if self.router_logit_softcap > 0.0:
                logits = self.router_logit_softcap * torch.tanh(logits / self.router_logit_softcap)
        return z, logits

    assert g12._prev_honors_per_group(_authentic_stabv1_router) is True
    assert g12._prev_honors_per_group(g5._g5_router_logits) is True
    assert g12._prev_honors_per_group(b2._g8b2_router_logits) is True

    torch.manual_seed(17)
    moe = VideoGroupedMoE(
        d_model=64,
        groups=4,
        experts_per_group=8,
        top_k=2,
        expert_ffn=32,
        shared_ffn=64,
        aux_coef=0.0,
    )
    moe.per_group_norm = True
    moe.router_logit_scale = 1.0
    moe.router_logit_softcap = 3.5
    with torch.no_grad():
        moe.router_w.mul_(4.0)
    z_in = (torch.randn(12, 64) * 3.0).to(torch.bfloat16)

    # Stock `ae84b63` and authentic `StabV1` MUST still be mirrorable by `G5`
    assert g5.router_logits_mirrorable(moe) is True
    monkeypatch.setattr(VideoGroupedMoE, "_router_logits", _authentic_stabv1_router)
    assert g5.router_logits_mirrorable(moe) is True

    # (#2881 [P1] #3): ALL THREE `StabV2` variants MUST pass untouched through the FULL `G5 -> G8-B2 -> G12`
    # stack in BOTH instance-patched AND class-patched modes!
    for v2_fn in (_stabv2_rsqrt_router, _stabv2_unit_rms_no_scale_g, closure_stabv2):
        # 1. Instance-patched
        monkeypatch.setattr(VideoGroupedMoE, "_router_logits", _stock_ae84b63_router)
        moe._router_logits = types.MethodType(v2_fn, moe)  # type: ignore[method-assign]
        ref_z, ref_logits = moe._router_logits(z_in)
        g5.patch_walnut_h4k4_g5_elem_fusions(moe)
        b2.patch_walnut_h4k4_g8_trunk_bw(moe)
        g12.patch_walnut_h4k4_g12_router_norm(moe)
        try:
            assert g12._router_eligible(moe, z_in) is False
            assert g12._prev_honors_per_group(moe.__dict__.get(g12._ROUTER_TAG)) is False
            out_z, out_logits = moe._router_logits(z_in)
            assert torch.equal(out_z, ref_z) and torch.equal(out_logits, ref_logits)
        finally:
            g12.unpatch_walnut_h4k4_g12_router_norm(moe)
            b2.unpatch_walnut_h4k4_g8_trunk_bw(moe)
            g5.unpatch_walnut_h4k4_g5_elem_fusions(moe)
            moe.__dict__.pop("_router_logits", None)

        # 2. Class-patched (`VideoGroupedMoE._router_logits = v2_fn`) + full `G5 -> G8-B2 -> G12`
        monkeypatch.setattr(VideoGroupedMoE, "_router_logits", v2_fn)
        assert g5.router_logits_mirrorable(moe) is False
        ref_z2, ref_logits2 = moe._router_logits(z_in)
        rep_g5 = g5.patch_walnut_h4k4_g5_elem_fusions(moe)
        b2.patch_walnut_h4k4_g8_trunk_bw(moe)
        g12.patch_walnut_h4k4_g12_router_norm(moe)
        try:
            assert rep_g5["router_cast"] == 0
            assert g12._prev_honors_per_group(moe.__dict__.get(g12._ROUTER_TAG)) is False
            out_z2, out_logits2 = moe._router_logits(z_in)
            assert torch.equal(out_z2, ref_z2) and torch.equal(out_logits2, ref_logits2)
        finally:
            g12.unpatch_walnut_h4k4_g12_router_norm(moe)
            b2.unpatch_walnut_h4k4_g8_trunk_bw(moe)
            g5.unpatch_walnut_h4k4_g5_elem_fusions(moe)


# =============================================================================
# 3. Astra #2881 [P1] #1/#2 & [P2] Regression Tests
# =============================================================================


def test_astra_2881_p1_1_pipelined_split_plan_and_custom_ag_gmoe_swap_in_and_validation() -> None:
    """Verify `ShardedPowerModelEMA` / `LateTailSWA` / `HexaPowerEMASWA` reconstruct remote GMoE experts cleanly."""

    class _M(nn.Module):
        def __init__(self, t0_v: float, t1_v: float, e0_v: float, e1_v: float) -> None:
            super().__init__()
            self.t0 = nn.Parameter(torch.full((2, 2), t0_v, dtype=torch.float32))
            self.t1 = nn.Parameter(torch.full((2, 2), t1_v, dtype=torch.float32))
            self.e0 = nn.Parameter(torch.full((2, 2), e0_v, dtype=torch.float32))
            self.e1 = nn.Parameter(torch.full((2, 2), e1_v, dtype=torch.float32))

    # 1a. `pipelined_bf16_allgather.SplitPhaseShardingPlan` 2-rank FP32 `swap_in` reconstructs `e1` with 0 double-gather
    m0 = _M(10.0, 20.0, 30.0, 40.0)
    m1 = _M(10.0, 99.0, 30.0, 77.0)  # Rank 1 owns t1=99.0, e1=77.0

    def _build_plans(m: _M, rk: int, ag_op):
        t_plan = build_sharding_plan(
            [MatrixParamSpec("b.0.mlp.w", m.t0, 0, "mlp"), MatrixParamSpec("b.1.attn.w", m.t1, 1, "attn")],
            rank=rk,
            world_size=2,
        )
        e_plan = build_sharding_plan(
            [MatrixParamSpec("g.e0", m.e0, 0, "gmoe_expert"), MatrixParamSpec("g.e1", m.e1, 1, "gmoe_expert")],
            rank=rk,
            world_size=2,
        )
        t_plan._all_gather_op = ag_op
        e_plan._all_gather_op = ag_op
        register_gmoe_expert_sharding(t_plan, e_plan)
        return t_plan, e_plan, LabPipelinedSplitPlan(t_plan, route_fn=lambda s: s.role == "mlp", all_gather_op=ag_op)

    ag_calls: list[int] = []
    # Pre-populate Rank 1's shadow values (t1=99.0, e1=77.0) for synchronous single-thread 2-rank test
    def _ag_r0(out_t: torch.Tensor, in_t: torch.Tensor, grp: Any, async_op: bool):
        call_idx = len(ag_calls)
        ag_calls.append(int(in_t.numel()))
        peer_val = 99.0 if call_idx == 0 else 77.0
        peer_t = torch.full_like(in_t, peer_val)

        def _w() -> None:
            out_t.copy_(torch.cat([in_t.detach().clone(), peer_t], dim=0))

        return SimpleNamespace(wait=_w)

    t0_plan, e0_plan, sp0 = _build_plans(m0, 0, _ag_r0)
    ema0 = ShardedPowerModelEMA(m0, sigmas=[0.05], update_every=1, sharding=sp0, use_triton=False)
    assert [p for p in ema0._local_param_objs] == [m0.t0, m0.e0]
    with torch.no_grad():
        m0.t0.fill_(500.0)
        m0.t1.fill_(500.0)
        m0.e0.fill_(500.0)
        m0.e1.fill_(500.0)
    with ema0.swap_in(0.05):
        assert float(m0.t0.data[0, 0].item()) == 10.0
        assert float(m0.t1.data[0, 0].item()) == 99.0
        assert float(m0.e0.data[0, 0].item()) == 30.0
        assert float(m0.e1.data[0, 0].item()) == 77.0, f"Remote GMoE expert e1 left stale at {m0.e1.data[0, 0].item()}!"
    # Exact 2 gathers (1 trunk + 1 expert; 0 double-gather!) and exact backup restoration
    assert len(ag_calls) == 2
    assert all(float(p.data[0, 0].item()) == 500.0 for p in (m0.t0, m0.t1, m0.e0, m0.e1))

    # Verify `LateTailSWA` on the same `LabPipelinedSplitPlan` also reconstructs `e1` and restores cleanly
    ag_calls.clear()
    with torch.no_grad():
        m0.t0.fill_(10.0)
        m0.e0.fill_(30.0)
    swa0 = LateTailSWA(m0, start_step=1, dtype=torch.float32, sharding=sp0, shard_swa=True)
    swa0.update(1)
    with torch.no_grad():
        for p in (m0.t0, m0.t1, m0.e0, m0.e1):
            p.fill_(500.0)
    assert swa0.swap_in(sync_all_gather=True) is True
    assert float(m0.t1.data[0, 0].item()) == 99.0 and float(m0.e1.data[0, 0].item()) == 77.0
    assert len(ag_calls) == 2
    swa0.swap_out()
    assert all(float(p.data[0, 0].item()) == 500.0 for p in (m0.t0, m0.t1, m0.e0, m0.e1))

    # 1b. Custom `all_gather_fn` on plain `ShardingPlan` invokes callback on `[t0_plan, e0_plan]`,
    # and `mock_all_gather_models_fp32` syncs `gmoe_expert_sharding` across ranks!
    seen_plans: list[Any] = []
    ema_cb = ShardedPowerModelEMA(
        m0, sigmas=[0.05], update_every=1, sharding=t0_plan, use_triton=False, all_gather_fn=seen_plans.append
    )
    ema_cb._sync_sharded_params_fp32()
    assert seen_plans == [t0_plan, e0_plan]

    t1_plan, _e1_plan, _sp1 = _build_plans(m1, 1, None)
    with torch.no_grad():
        m0.e0.fill_(31.0)
        m0.e1.fill_(-1.0)
        m1.e0.fill_(-2.0)
        m1.e1.fill_(78.0)
    mock_all_gather_models_fp32([(m0, t0_plan), (m1, t1_plan)])
    assert float(m0.e1.data[0, 0].item()) == 78.0 and float(m1.e0.data[0, 0].item()) == 31.0

    # 1c. Map-only `gmoe_expert_owner_of` without matching gather spec MUST raise `RuntimeError` pre-mutation
    m_bad = _M(1.0, 2.0, 3.0, 4.0)
    bad_base = build_sharding_plan(
        [MatrixParamSpec("b.0.mlp.w", m_bad.t0, 0, "mlp"), MatrixParamSpec("b.1.attn.w", m_bad.t1, 1, "attn")],
        rank=0,
        world_size=2,
    )
    bad_base.gmoe_expert_owner_of = {id(m_bad.e0): 0, id(m_bad.e1): 1}  # type: ignore[attr-defined]
    ema_bad = ShardedPowerModelEMA(m_bad, sigmas=[0.05], update_every=1, sharding=bad_base, use_triton=False)
    hx_bad = HexaPowerEMASWA(m_bad, sigmas=(0.05,), swa_tail_fracs=(), update_every=1, sharding=bad_base, shard_ema=True)
    with torch.no_grad():
        m_bad.t0.fill_(123.0)
    with pytest.raises(RuntimeError, match="gmoe_expert_owner_of"):
        with ema_bad.swap_in(0.05):
            pass
    assert float(m_bad.t0.data[0, 0].item()) == 123.0
    with pytest.raises(RuntimeError, match="gmoe_expert_owner_of"):
        hx_bad.swap_in(0.05)
    assert float(m_bad.t0.data[0, 0].item()) == 123.0


def test_astra_2881_p1_2_empty_or_partial_owner_of_and_precedence_alignment() -> None:
    """Verify `all_params_local_in_sharding` matches `resolve_sharding_ownership` on empty/partial/conflicting maps."""
    e0 = nn.Parameter(torch.ones(2, 2))
    e1 = nn.Parameter(torch.ones(2, 2))
    c1 = nn.Parameter(torch.ones(2, 2))

    # Repro A: `exp_sh` / `aux_sh` / `parent` with empty `{}` or partial `owner_of` still falls back to `specs_by_rank`
    exp_empty = ShardingPlan(
        rank=0,
        world_size=2,
        specs_by_rank=[[MatrixParamSpec("e0", e0, 0, "gmoe_expert")], [MatrixParamSpec("e1", e1, 1, "gmoe_expert")]],
        owner_of={},
    )
    aux_partial = ShardingPlan(
        rank=0,
        world_size=2,
        specs_by_rank=[[MatrixParamSpec("e0", e0, 0, "aux_conv")], [MatrixParamSpec("c1", c1, 1, "aux_conv")]],
        owner_of={id(e0): 0},  # partial: omits `c1`!
    )
    parent = SimpleNamespace(
        rank=0,
        world_size=2,
        specs_by_rank=[[], []],
        owner_of={},
        gmoe_expert_sharding=exp_empty,
        aux_conv_sharding=aux_partial,
    )
    own_map, _, _ = resolve_sharding_ownership(parent)
    assert own_map[id(e1)] == 1 and own_map[id(c1)] == 1
    assert all_params_local_in_sharding(parent, [[e0]]) is True
    assert all_params_local_in_sharding(parent, [[e1]]) is False
    assert all_params_local_in_sharding(parent, [[c1]]) is False

    # Repro B: Conflicting `parent.owner_of` vs `exp_sh.owner_of` vs outer wrapper `owner_of` must agree 100%!
    for parent_rk, exp_rk in ((1, 0), (0, 1)):
        exp_c = ShardingPlan(
            rank=0,
            world_size=2,
            specs_by_rank=[[MatrixParamSpec("e0", e0, 0, "gmoe_expert")], [MatrixParamSpec("e1", e1, 1, "gmoe_expert")]],
            owner_of={id(e0): 0, id(e1): exp_rk},
        )
        p_conf = SimpleNamespace(
            rank=0,
            world_size=2,
            specs_by_rank=[[], []],
            owner_of={id(e1): parent_rk},
            gmoe_expert_sharding=exp_c,
        )
        resolved, _, _ = resolve_sharding_ownership(p_conf)
        expected_local = resolved.get(id(e1), 0) == 0
        assert all_params_local_in_sharding(p_conf, [[e1]]) is expected_local

        # Outer wrapper explicitly overriding `owner_of` wins over inner `exp_c` in BOTH functions!
        for wrap_rk in (0, 1):
            wrap = SimpleNamespace(base_plan=p_conf, rank=0, world_size=2, owner_of={id(e1): wrap_rk})
            res_w, _, _ = resolve_sharding_ownership(wrap)
            assert res_w[id(e1)] == wrap_rk
            assert all_params_local_in_sharding(wrap, [[e1]]) is (wrap_rk == 0)


def test_astra_2881_p2_sharding_gmoe_fallback_keyboard_interrupt_and_sync_ms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify plain-plan `sharding.gmoe_expert_sharding` detection, `BaseException` wait cleanup, and `sync_ms`."""
    p_m = nn.Parameter(torch.ones(4, 4))
    p_m.grad = torch.ones_like(p_m)
    p_e0 = nn.Parameter(torch.ones(2, 2))
    p_e1 = nn.Parameter(torch.ones(2, 2))
    base_sh = build_sharding_plan([MatrixParamSpec("m0", p_m, 0, "mlp")], rank=0, world_size=2)
    exp_sh = build_sharding_plan(
        [MatrixParamSpec("e0", p_e0, 0, "gmoe_expert"), MatrixParamSpec("e1", p_e1, 1, "gmoe_expert")],
        rank=0,
        world_size=2,
    )
    register_gmoe_expert_sharding(base_sh, exp_sh)
    fake_proxy = _FakeCudaParamProxy()

    with _simulated_cuda_streams(monkeypatch):
        monkeypatch.setattr(
            HybridOptimizer,
            "param_groups",
            property(lambda self_o: [{"params": [fake_proxy], "lr": 0.1}]),
        )
        # 1. Opaque `aux_opt` (`aux_opt.gmoe_expert_sharding=None`) on plain `base_sh` (`base_sh.gmoe_expert_sharding` set)
        order: list[str] = []
        monkeypatch.setattr(
            base_sh,
            "sync_parameters_async",
            lambda *a, **kw: (order.append("launch:full"), SimpleNamespace(wait=lambda: order.append("wait:full")))[1],
        )
        opaque_aux = SimpleNamespace(
            has_post_trunk=True,
            param_groups=[{"params": [fake_proxy], "lr": 0.1}],
            step_pre_trunk=lambda **kw: order.append("step_pre_trunk"),
            step_post_trunk_async=lambda **kw: (
                order.append("step_post_trunk_async"),
                SimpleNamespace(wait=lambda: order.append("wait:opaque_post")),
            )[1],
        )
        hyb_op = HybridOptimizer(
            torch.optim.SGD([p_m], lr=0.1),
            opaque_aux,  # type: ignore[arg-type]
            partition=SimpleNamespace(matrix_params=[]),  # type: ignore[arg-type]
            sharding=base_sh,
            shard_optimizer=True,
        )
        hyb_op.set_profile_timings(True)
        patch_hybrid_overlap_wave6(hyb_op)
        stats = hyb_op.step_async()()
        assert order.index("step_pre_trunk") < order.index("step_post_trunk_async")
        # `pack_evs` (0.125) + `gmoe_pack_evs` (0.125) + `wait_evs` (0.125) = 0.375 ms
        assert stats["sync_ms"] == pytest.approx(0.375, abs=1e-6)

        # 2. `KeyboardInterrupt` (`BaseException`) raised inside `post_aux_handle.wait()` during `except:` recovery
        #    MUST NOT skip `full_handle.wait()` or `gmoe_exp_handle.wait()`!
        cleaned: list[str] = []
        monkeypatch.setattr(
            base_sh,
            "sync_parameters_async",
            lambda *a, **kw: SimpleNamespace(wait=lambda: cleaned.append("full_waited")),
        )
        kb_aux = SimpleNamespace(
            has_post_trunk=True,
            param_groups=[{"params": [fake_proxy], "lr": 0.1}],
            post_aux_conv_opt=SimpleNamespace(step=lambda: None),
            _launch_aux_conv_sync_async=lambda **kw: SimpleNamespace(
                wait=lambda: (_ for _ in ()).throw(KeyboardInterrupt("ctrl-c during post_aux wait"))
            ),
            _launch_gmoe_expert_sync_async=lambda **kw: SimpleNamespace(
                wait=lambda: cleaned.append("gmoe_waited_after_kb_interrupt")
            ),
            step_pre_trunk=lambda **kw: None,
            aux_conv_sharding=None,
            gmoe_expert_sharding=None,
        )
        hyb_kb = HybridOptimizer(
            torch.optim.SGD([p_m], lr=0.1),
            kb_aux,  # type: ignore[arg-type]
            partition=SimpleNamespace(matrix_params=[]),  # type: ignore[arg-type]
            sharding=base_sh,
            shard_optimizer=True,
        )
        patch_hybrid_overlap_wave6(hyb_kb)
        bad_ema = SimpleNamespace(
            is_sharded=True,
            _strict_local_ownership=True,
            _local_param_objs=[p_m],
            update=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("trigger except recovery")),
        )
        with pytest.raises(RuntimeError, match="trigger except recovery"):
            hyb_kb.step_async(ema=bad_ema, ema_step=1)()
        assert cleaned == ["full_waited", "gmoe_waited_after_kb_interrupt"]
        assert hyb_kb._trunk_pending is False
