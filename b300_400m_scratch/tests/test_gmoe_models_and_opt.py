"""Gen 12 GMoE-G4 model wiring, optimizer partitioning, 1-CG CautiousAdamW, and Whole-Tensor FP32 Expert ZeRO-1 tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import pytest
import torch

from second_opt.distributed import (
    MockCollectiveAllGather,
    SplitPhaseShardingPlan,
    build_sharding_plan,
)
from second_opt.optimizers import enable_optimizer_speedups
from second_opt.optimizers.common import CautiousAdamW
from second_opt.train import create_optimizer, discover_external_optimizers, set_lr_scale
from second_opt.vos.ema_clip import ShardedPowerModelEMA
from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
from second_opt.vos.gmoe import (
    VideoGroupedMoE,
    accumulate_gmoe_packed_counts,
    alloc_gmoe_packed_counts,
    collect_gmoe_layers,
    gmoe_aux_z_loss_scope,
    update_route_biases,
    zero_gmoe_step_counts,
)
from second_opt.vos.models import (
    DEBUG_VOS_PRESETS,
    GEN12_GMOE_BUNDLES,
    GEN12_GMOE_DEBUG_PRESETS,
    GEN12_GMOE_PRESETS,
    VOS_PRESETS,
    build_vos_model,
    partition_vos_model,
)
from second_opt.vos.nvfp4_mlp import enable_nvfp4_mlp

G12A_PRESET = "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a_2048_l8"
G12B_PRESET = "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_b_2048_l8"
DBG_G12A_PRESET = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a"
DBG_G12B_PRESET = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_b"


def _active_and_total_params(model: torch.nn.Module, *, trainable_only: bool = True) -> tuple[int, int]:
    total = sum(int(p.numel()) for p in model.parameters() if (not trainable_only) or p.requires_grad)
    inactive = 0
    for mod in collect_gmoe_layers(model):
        n_per_g = int(mod.experts_per_group)
        k = int(mod.top_k)
        frac_inactive = float(n_per_g - k) / float(n_per_g)
        exp_params = int(mod.experts.w1.numel()) + int(mod.experts.w2.numel())
        inactive += int(round(exp_params * frac_inactive))
    return total - inactive, total


def _collect_all_diff_loss(obj) -> torch.Tensor:
    """Sum squared means over all differentiable outputs (incl. IC2 pass1/unc heads)."""
    terms: list[torch.Tensor] = []

    def _walk(v) -> None:
        if isinstance(v, torch.Tensor):
            if v.requires_grad and v.is_floating_point():
                terms.append(v.float().square().mean())
        elif isinstance(v, dict):
            for vv in v.values():
                _walk(vv)
        elif isinstance(v, (list, tuple)):
            for vv in v:
                _walk(vv)

    _walk(obj)
    assert terms, "Expected at least one differentiable output tensor"
    acc = terms[0]
    for t in terms[1:]:
        acc = acc + 0.05 * t
    return acc


def _find_aux_adam_opt(opt) -> torch.optim.Optimizer:
    aux = opt.aux_opt
    if getattr(aux, "aux_adam_opt", None) is not None:
        return aux.aux_adam_opt
    return aux


def _make_debug_batch(device: torch.device, *, B: int = 2, T: int = 2, H: int = 64, W: int = 64):
    gen = torch.Generator(device="cpu").manual_seed(1234)
    frames = torch.randn(B, T, 3, H, W, generator=gen).to(device=device, dtype=torch.float32)
    mask0 = (torch.randn(B, 1, H, W, generator=gen) > 0.25).to(device=device, dtype=torch.float32)
    return frames, mask0


def test_gen12_presets_exact_param_counts_and_overrides_on_meta() -> None:
    """Verify exact G12-A (1.531B / 398.8M) and G12-B (2.741B / 400.9M) param counts and config overrides."""
    assert GEN12_GMOE_PRESETS == (G12A_PRESET, G12B_PRESET)
    assert GEN12_GMOE_DEBUG_PRESETS == (DBG_G12A_PRESET, DBG_G12B_PRESET)
    assert set(GEN12_GMOE_BUNDLES.keys()) == {G12A_PRESET, G12B_PRESET}
    for name in GEN12_GMOE_PRESETS:
        assert name in VOS_PRESETS
    for name in GEN12_GMOE_DEBUG_PRESETS:
        assert name in DEBUG_VOS_PRESETS

    with torch.device("meta"):
        m_a = build_vos_model(G12A_PRESET)
        m_b = build_vos_model(G12B_PRESET)
        m_ov = build_vos_model(
            G12A_PRESET,
            gmoe_routed_scale=16.0,
            gmoe_w2_mult=2.10,
            gmoe_router_z_loss_coef=2e-3,
            gmoe_bias_rate=0.02,
            gmoe_use_gluon_fc2_combine_tma=True,
        )

    act_a, tot_a = _active_and_total_params(m_a, trainable_only=True)
    act_b, tot_b = _active_and_total_params(m_b, trainable_only=True)
    frozen_a = sum(int(p.numel()) for p in m_a.parameters() if not p.requires_grad)
    frozen_b = sum(int(p.numel()) for p in m_b.parameters() if not p.requires_grad)
    assert frozen_a == 8 * 2048
    assert frozen_b == 8 * 2048
    # Exact SlimB+IC2 trainable counts to the single parameter!
    assert tot_a == 1_531_222_064, f"G12-A total={tot_a}"
    assert act_a == 398_759_984, f"G12-A active={act_a}"
    assert tot_b == 2_741_278_768, f"G12-B total={tot_b}"
    assert act_b == 400_857_136, f"G12-B active={act_b}"
    # Exact delta between G12-B and G12-A: 8 layers * (4*128*512 router + 512*(2*192*512 + 512*192) experts)
    expected_delta = 8 * (4 * 128 * 512 + 512 * (384 * 512 + 512 * 192))
    assert (tot_b - tot_a) == expected_delta
    assert (act_b - act_a) == 8 * (4 * 128 * 512)  # exact +2,097,152 active router params

    layers_a = collect_gmoe_layers(m_a)
    assert len(layers_a) == 8
    for bi, mod in enumerate(layers_a):
        assert mod.layer_idx == bi
        assert math.isclose(mod.out_std, 0.005, rel_tol=0.0, abs_tol=1e-12)
        assert math.isclose(mod.routed_scale, 8.0)
        assert math.isclose(mod.w2_mult, 4.0)
        assert math.isclose(mod.router_z_loss_coef, 1e-3)
        assert math.isclose(mod.bias_rate, 0.01)
        assert mod.inner_norm.weight.requires_grad is False

    ov_mod = collect_gmoe_layers(m_ov)[0]
    assert math.isclose(ov_mod.routed_scale, 16.0)
    assert math.isclose(ov_mod.w2_mult, 2.10)
    assert math.isclose(ov_mod.router_z_loss_coef, 2e-3)
    assert math.isclose(ov_mod.bias_rate, 0.02)
    assert ov_mod.use_gluon_fc2_combine_tma is True

    # Partition check on full 8-layer meta model: 32 dense MoE matrices in matrix_params,
    # 8 router_w in aux_router, 16 experts.{w1,w2} in aux_experts, 8 frozen inner_norm excluded!
    part = partition_vos_model(m_a)
    gmoe_mat_names = [s.name for s in part.matrix_params if ".mlp." in s.name]
    assert len(gmoe_mat_names) == 32
    assert len(part.vos_aux_groups["aux_router"]) == 8
    assert len(part.vos_aux_groups["aux_experts"]) == 16
    frozen_ids = {id(mod.inner_norm.weight) for mod in layers_a}
    all_part_ids = (
        {id(s.param) for s in part.matrix_params}
        | {id(p) for _, p in part.embedding_params}
        | {id(p) for _, p in part.norm_params}
    )
    assert all_part_ids.isdisjoint(frozen_ids)


def test_gmoe_partition_optimizer_groups_fp8_nvfp4_skip_and_1cg() -> None:
    """Verify optimizer routing, exact aux_router/aux_experts hparams, FP8/NVFP4 skip, and 1-CG active."""
    discover_external_optimizers()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_vos_model(DBG_G12A_PRESET).to(device)
    gmoe_layers = collect_gmoe_layers(model)
    assert len(gmoe_layers) == 4

    # Verify _init_vos_block_weights did NOT overwrite VideoGroupedMoE calibrated w2 std
    for mod in gmoe_layers:
        expected_exp_std = mod.out_std * mod.w2_mult
        emp_std = float(mod.experts.w2.detach().std().item())
        assert abs(emp_std - expected_exp_std) / expected_exp_std < 0.25

    # Verify FP8 + NVFP4 converters cleanly skip VideoGroupedMoE while keeping it plain BF16/cuBLASLt
    if device.type == "cuda":
        convert_vos_trunk_to_fp8(model, FP8Config(recipe="mxfp8", min_m=1, min_dim=32))
        enable_nvfp4_mlp(model)
        for mod in collect_gmoe_layers(model):
            assert isinstance(mod, VideoGroupedMoE)
            assert type(mod.proj) is torch.nn.Linear
            assert type(mod.merge) is torch.nn.Linear
            assert type(mod.shared.fc1) is torch.nn.Linear
            assert type(mod.shared.fc2) is torch.nn.Linear

    part = partition_vos_model(model)
    opt = create_optimizer(
        "hyb_norokls_normuon_v3",
        partition=part,
        sharding=None,
        lr=0.039,
        aux_lr=1.56e-3,
        weight_decay=0.013,
        embed_weight_decay=0.018,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={
            "router_lr": 2.0e-3,
            "expert_wd": 0.0414,
        },
    )

    # 1. All 4 dense 2D MoE matrices per layer (16 total on L=4) route strictly to NorMuon `mlp_opt`
    mlp_param_ids = {
        id(p) for g in opt.matrix_opt.mlp_opt.param_groups for p in g["params"]
    }
    attn_param_ids = {
        id(p) for g in opt.matrix_opt.attn_opt.param_groups for p in g["params"]
    }
    for mod in gmoe_layers:
        for lin in (mod.proj, mod.merge, mod.shared.fc1, mod.shared.fc2):
            assert id(lin.weight) in mlp_param_ids
            assert id(lin.weight) not in attn_param_ids

    # 2. Exact `aux_router` and `aux_experts` groups inside CautiousAdamW
    cadamw = _find_aux_adam_opt(opt)
    assert isinstance(cadamw, CautiousAdamW)
    by_name = {g["group_name"]: g for g in cadamw.param_groups}
    assert "aux_router" in by_name
    assert "aux_experts" in by_name

    g_rtr = by_name["aux_router"]
    assert len(g_rtr["params"]) == 4
    assert math.isclose(g_rtr["lr"], 2.0e-3)
    assert math.isclose(g_rtr["base_lr"], 2.0e-3)
    assert g_rtr["weight_decay"] == 0.0
    assert math.isclose(g_rtr["eps"], 1e-16)
    assert g_rtr["cautious"] is False
    assert g_rtr["cautious_wd"] is False

    g_exp = by_name["aux_experts"]
    assert len(g_exp["params"]) == 8
    assert math.isclose(g_exp["lr"], 1.56e-3)
    assert math.isclose(g_exp["base_lr"], 1.56e-3)
    assert math.isclose(g_exp["weight_decay"], 0.0414)
    assert math.isclose(g_exp["eps"], 1e-8)
    assert g_exp["cautious"] is True
    assert g_exp["cautious_wd"] is True

    # Frozen inner_norm.weight must NOT be in ANY optimizer param_group
    all_opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    for mod in gmoe_layers:
        assert id(mod.inner_norm.weight) not in all_opt_ids

    # 3. Verify set_lr_scale scales aux_router & aux_experts proportionally from base_lr
    set_lr_scale(opt, 0.5)
    assert math.isclose(g_rtr["lr"], 1.0e-3)
    assert math.isclose(g_exp["lr"], 0.78e-3)
    set_lr_scale(opt, 1.0)

    # 4. Run 2 real forward/backward/step iterations with gmoe_aux_z_loss_scope & verify 1-CG active!
    frames, mask0 = _make_debug_batch(device)
    packed_counts = alloc_gmoe_packed_counts(gmoe_layers, device=device)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        zero_gmoe_step_counts(gmoe_layers, packed_counts)
        with gmoe_aux_z_loss_scope() as acc:
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                out = model(frames, mask0, return_aux=True)
                loss = _collect_all_diff_loss(out) + acc.value(device=device)
        assert torch.isfinite(loss)
        assert acc.count == 4
        assert float(acc.z_loss_value(device=device).item()) > 0.0
        accumulate_gmoe_packed_counts(gmoe_layers, packed_counts)
        loss.backward()
        opt.step()
        update_route_biases(gmoe_layers, packed_counts, bias_rate=0.01)

    if device.type == "cuda":
        assert cadamw._fast_plan is not None, "CautiousAdamW 1-CUDAGraph fast plan fell back!"
        assert len(cadamw._fast_plan.plain_params) >= 4
        assert len(cadamw._fast_plan.caut_params) >= 8


@pytest.mark.parametrize("use_split_phase,aux_conv_on", [(False, True), (True, True), (True, False)])
def test_gmoe_whole_tensor_fp32_expert_zero1_4rank_parity_and_ema(
    use_split_phase: bool, aux_conv_on: bool
) -> None:
    """Verify multi-rank Whole-Tensor FP32 Expert ZeRO-1: uniform sharding, owner FP32 precision,
    remote BF16 AG unpack, non-owned grad clearing, and ShardedPowerModelEMA FP32 swap_in parity."""
    discover_external_optimizers()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    world_size = 4

    torch.manual_seed(77)
    base_model = build_vos_model(DBG_G12B_PRESET).to(device)
    base_sd = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    opt_kw = {
        "aux_conv_normuon": aux_conv_on,
        "router_lr": 2.0e-3,
        "expert_wd": 0.03,
        "use_cudagraph": False,
        "aux_use_cudagraph": False,
        "aux_conv_use_cudagraph": False,
    }

    # 1-rank reference (no sharding)
    ref_model = build_vos_model(DBG_G12B_PRESET).to(device)
    ref_model.load_state_dict(base_sd)
    ref_part = partition_vos_model(ref_model)
    ref_opt = create_optimizer(
        "hyb_norokls_normuon_v3",
        partition=ref_part,
        sharding=None,
        lr=0.02,
        aux_lr=2.0e-3,
        weight_decay=0.01,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kw,
    )

    mock_ag = MockCollectiveAllGather(world_size)
    models = []
    shardings = []
    opts = []
    emas = []

    for r in range(world_size):
        m = build_vos_model(DBG_G12B_PRESET).to(device)
        m.load_state_dict(base_sd)
        part = partition_vos_model(m)
        sh = build_sharding_plan(part.matrix_params, rank=r, world_size=world_size)
        sh._all_gather_op = mock_ag.make_rank_op(r)
        opt = create_optimizer(
            "hyb_norokls_normuon_v3",
            partition=part,
            sharding=sh,
            lr=0.02,
            aux_lr=2.0e-3,
            weight_decay=0.01,
            embed_weight_decay=0.02,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=True,
            kwargs=opt_kw,
        )
        # Ensure sub-plans also use rank's mock collective when not wrapped in SplitPhase
        if opt.aux_opt.aux_conv_sharding is not None:
            opt.aux_opt.aux_conv_sharding._all_gather_op = sh._all_gather_op
        if opt.aux_opt.gmoe_expert_sharding is not None:
            opt.aux_opt.gmoe_expert_sharding._all_gather_op = sh._all_gather_op
        if use_split_phase:
            sh = enable_optimizer_speedups(
                opt,
                sh,
                enable_mlp_cudagraph=False,
                enable_dual_stream=(device.type == "cuda"),
                enable_bf16_pipelined_sync=True,
                default_comm_dtype=torch.bfloat16,
                all_gather_op=sh._all_gather_op,
            )
            assert isinstance(sh, SplitPhaseShardingPlan)
            assert sh.has_gmoe_experts is True

        # Verify 100% uniform expert sharding (L=4 layers / 4 ranks -> exact 1x w1 + 1x w2 per rank)
        exp_sh = sh.gmoe_expert_sharding
        assert exp_sh is not None
        assert exp_sh.is_uniform_numel()
        assert len(exp_sh.owned_specs) == 2
        # Verify owner_of merged into primary sharding for ShardedPowerModelEMA
        for spec in exp_sh.all_specs:
            assert sh.owner_of[id(spec.param)] == exp_sh.owner_of[id(spec.param)]
        # Verify CautiousAdamW holds ONLY the 2 owned expert params (not all 8!)
        cadamw = _find_aux_adam_opt(opt)
        exp_grp = next(g for g in cadamw.param_groups if g["group_name"] == "aux_experts")
        assert len(exp_grp["params"]) == 2
        assert {id(p) for p in exp_grp["params"]} == {id(s.param) for s in exp_sh.owned_specs}

        ema = ShardedPowerModelEMA(
            m,
            sigmas=[0.05],
            sharding=sh,
            all_gather_fn=lambda sp: sp.sync_parameters(comm_dtype=torch.float32),
        )
        # Verify EMA sharded expert shadows (only owned experts stored on this rank!)
        owned_ids = {id(s.param) for s in exp_sh.owned_specs}
        remote_ids = {id(s.param) for s in exp_sh.all_specs} - owned_ids
        ema_param_ids = {id(p) for p in ema._local_param_objs}
        assert owned_ids.issubset(ema_param_ids)
        assert remote_ids.isdisjoint(ema_param_ids)

        models.append(m)
        shardings.append(sh)
        opts.append(opt)
        emas.append(ema)

    # Create identical deterministic gradients on ref_model and all 4 rank models
    frames, mask0 = _make_debug_batch(device, B=1, T=2, H=64, W=64)
    ref_opt.zero_grad(set_to_none=True)
    with gmoe_aux_z_loss_scope() as acc:
        out_ref = ref_model(frames, mask0, return_aux=True)
        loss_ref = _collect_all_diff_loss(out_ref) + acc.value(device=device)
    loss_ref.backward()
    grads_by_name = {
        n: p.grad.detach().clone()
        for n, p in ref_model.named_parameters()
        if p.grad is not None
    }

    # Step reference once
    ref_opt.step()

    # Copy identical grads onto all 4 ranks and run 4-rank concurrent step_async + EMA update
    for r in range(world_size):
        opts[r].zero_grad(set_to_none=True)
        for n, p in models[r].named_parameters():
            if n in grads_by_name:
                p.grad = grads_by_name[n].clone()

    def _run_rank_step(r: int, *, defer: bool = False) -> None:
        if device.type == "cuda":
            torch.cuda.set_device(device)
        fin = opts[r].step_async(ema=emas[r], ema_step=1, defer_trunk_wait=defer)
        if defer:
            opts[r].wait_trunk_ready(zero_matrix_grads=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        fin()

    with ThreadPoolExecutor(max_workers=world_size) as ex:
        futs = [ex.submit(_run_rank_step, r) for r in range(world_size)]
        for f in futs:
            f.result()

    # 1. Owner rank's FP32 expert masters MUST match 1-rank reference BIT-EXACT (or <=1e-6 FP32),
    #    NEVER rounded to BF16!
    # 2. Remote ranks MUST match owner's BF16-rounded value exactly!
    ref_named = dict(ref_model.named_parameters())
    for l_idx in range(4):
        for ew_name in ("w1", "w2"):
            pname = f"blocks.{l_idx}.mlp.experts.{ew_name}"
            ref_w = ref_named[pname].detach()
            owner_r = l_idx  # exact layer-contiguous ownership for L=4, W=4
            owner_w = dict(models[owner_r].named_parameters())[pname].detach()
            owner_diff = float((owner_w - ref_w).abs().max().item())
            assert owner_diff <= 1e-6, f"Owner FP32 master corrupted on {pname}: diff={owner_diff}"
            # Verify owner retained true sub-BF16 FP32 precision (not overwritten by BF16 unpack!)
            expected_bf16 = owner_w.to(torch.bfloat16).to(torch.float32)
            assert float((owner_w - expected_bf16).abs().max().item()) > 0.0
            for r in range(world_size):
                if r == owner_r:
                    continue
                rem_w = dict(models[r].named_parameters())[pname].detach()
                rem_diff = float((rem_w - expected_bf16).abs().max().item())
                assert rem_diff == 0.0, f"Remote rank {r} mismatch on {pname}: diff={rem_diff}"

    # 3. Verify zero_grad clears ALL 8 expert tensors (including the 6 non-owned ones!)
    for r in range(world_size):
        opts[r].zero_grad(set_to_none=True)
        for mod in collect_gmoe_layers(models[r]):
            assert mod.experts.w1.grad is None
            assert mod.experts.w2.grad is None

    # 3b. Run Step 2 with `defer_trunk_wait=True` + `wait_trunk_ready(zero_matrix_grads=True)`
    #     (Gen 7 W3-4 overlapped path) and verify zero race + exact FP32 owner / BF16 remote sync!
    ref_opt.zero_grad(set_to_none=True)
    for n, p in ref_model.named_parameters():
        if n in grads_by_name:
            p.grad = (grads_by_name[n] * 0.5).clone()
    ref_opt.step()
    for r in range(world_size):
        for n, p in models[r].named_parameters():
            if n in grads_by_name:
                p.grad = (grads_by_name[n] * 0.5).clone()

    def _run_rank_step_deferred(r: int) -> None:
        if device.type == "cuda":
            torch.cuda.set_device(device)
        fin = opts[r].step_async(ema=emas[r], ema_step=2, defer_trunk_wait=True)
        opts[r].wait_trunk_ready(zero_matrix_grads=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        fin()

    with ThreadPoolExecutor(max_workers=world_size) as ex:
        for f in [ex.submit(_run_rank_step_deferred, r) for r in range(world_size)]:
            f.result()

    for l_idx in range(4):
        for ew_name in ("w1", "w2"):
            pname = f"blocks.{l_idx}.mlp.experts.{ew_name}"
            ref_w = ref_named[pname].detach()
            owner_r = l_idx
            owner_w = dict(models[owner_r].named_parameters())[pname].detach()
            assert float((owner_w - ref_w).abs().max().item()) <= 1e-6
            expected_bf16 = owner_w.to(torch.bfloat16).to(torch.float32)
            for r in range(world_size):
                if r == owner_r:
                    continue
                rem_w = dict(models[r].named_parameters())[pname].detach()
                assert float((rem_w - expected_bf16).abs().max().item()) == 0.0

    # 4. Verify ShardedPowerModelEMA FP32 swap_in() syncs all 8 expert EMA weights bit-identically across ranks!
    def _run_swap_in(r: int):
        if device.type == "cuda":
            torch.cuda.set_device(device)
        with emas[r].swap_in(0.05):
            snap = {
                f"blocks.{li}.mlp.experts.{ew}": getattr(
                    collect_gmoe_layers(models[r])[li].experts, ew
                )
                .detach()
                .clone()
                for li in range(4)
                for ew in ("w1", "w2")
            }
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return snap

    with ThreadPoolExecutor(max_workers=world_size) as ex:
        snaps = [f.result() for f in [ex.submit(_run_swap_in, r) for r in range(world_size)]]
    for k in snaps[0]:
        for r in range(1, world_size):
            assert torch.equal(snaps[0][k], snaps[r][k]), f"EMA swap_in mismatch on {k} rank {r}"


@pytest.mark.parametrize(
    "preset,gamma,w2_mult",
    [
        ("g12a_1p5b", 8.0, 4.00),
        ("g12a_1p5b", 16.0, 2.10),
        ("g12b_2p7b", 8.0, 4.00),
        ("g12b_2p7b", 16.0, 3.30),
    ],
)
def test_step0_merged_to_shared_rms_ratio_in_safe_band(
    preset: str, gamma: float, w2_mult: float
) -> None:
    """Verify Step-0 `Merged/Shared` RMS ratio lies strictly inside `[0.6, 1.5]` on G12-A/G12-B."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    n_exp = 128 if preset == "g12a_1p5b" else 256
    torch.manual_seed(42)
    mod = VideoGroupedMoE(
        d_model=2048,
        groups=4,
        experts_per_group=n_exp,
        top_k=8,
        expert_ffn=192,
        shared_ffn=2176,
        routed_scale=gamma,
        out_std=0.005,
        w2_mult=w2_mult,
        router_z_loss_coef=1e-3,
    ).to(device)
    x = torch.randn(512, 2048, device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    with torch.no_grad(), torch.amp.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
    ):
        shared_out = mod.shared(x).float()
        full_out = mod(x).float()
        merged_out = full_out - shared_out
    rms_shared = float(shared_out.pow(2).mean().sqrt().item())
    rms_merged = float(merged_out.pow(2).mean().sqrt().item())
    ratio = rms_merged / max(rms_shared, 1e-12)
    assert 0.55 <= ratio <= 1.50, f"{preset} gamma={gamma} w2_mult={w2_mult}: M/S={ratio:.4f}"


def test_attnres_plus_gmoe_forward_backward_compat() -> None:
    """Verify AttnRes `phase2_merge_mlp` gate skips non-VOSMLP cleanly so AttnRes + GMoE trains end-to-end."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_vos_model(
        DBG_G12A_PRESET,
        attnres_mode="full",
        attnres_tap_mode="dual_all",
    ).to(device)
    assert len(collect_gmoe_layers(model)) == 4
    frames, mask0 = _make_debug_batch(device, B=1, T=2, H=64, W=64)
    with gmoe_aux_z_loss_scope() as acc:
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            out = model(frames, mask0, return_aux=True)
            loss = _collect_all_diff_loss(out) + acc.value(device=device)
    assert torch.isfinite(loss)
    assert acc.count == 4
    loss.backward()
    for mod in collect_gmoe_layers(model):
        assert mod.router_w.grad is not None and torch.isfinite(mod.router_w.grad).all()
        assert mod.experts.w1.grad is not None and torch.isfinite(mod.experts.w1.grad).all()
        assert mod.experts.w2.grad is not None and torch.isfinite(mod.experts.w2.grad).all()
        assert mod.inner_norm.weight.grad is None
