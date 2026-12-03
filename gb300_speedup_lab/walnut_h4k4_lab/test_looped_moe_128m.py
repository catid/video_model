#!/usr/bin/env python3
"""Pre-Experiment CPU Bug Gate Suite for Walnut Requests #3 & #4 (`128M` H4-K4 Looped MoE vs Query/Mask Refiner).

Runs STRICTLY on CPU (`CUDA_VISIBLE_DEVICES=""`, ZERO GPU usage!) and enforces `AGENTS.md` Rule 1:
  1. Real `128M` meta-device parameter & FLOP accounting across ALL 7 arms (`FlopCounterMode` + analytic),
     `<3M` param & `<5%` FLOP budget gate for `QueryMaskRefinerLoop`, `partition_vos_model`,
     `build_walnut_h4k4_optimizer` (ZERO dup IDs, ZERO leaks into NorMuon/NorOKLS, tag survival across `.to()`),
     and `apply_h4k4_sm103_stack` (`FP8Linear` / `NVFP4` cleanly skips MoE experts & `qm_refiner`, syncs Loop-2 rings).
  2. Exact `0.00e+00` identity on Step-0 & `K=1 -> K=2` progressive switchover (flat-register AND 5D causal),
     plus unpatch parity vs native `CorrHyena4DV3`.
  3. Tied `experts.{w1, w2}` `id()` / `data_ptr()` sharing in BOTH `h4k4_loop_l67_k2_*` and `h4k4_tied_2to4_8l`
     (plus untied routers/biases/norms/shared/proj/merge/mixers, `.to()` survival, exception-safe restore).
  4. Independent Loop-1 vs Loop-2 `router_w[k]`, `route_bias[k]`, `last_counts`, `gmoe_aux_z_loss_scope`
     (`count=4` at K=1 vs `count=6` at K=2), `bias_clip=0.40`, `freeze=True` lock, and eval/`no_grad` isolation.
  5. Fresh `(K, V)` recomputation inside `FlashAttention3D` on Loop 2 (no stale KV reuse) + untied `q_norm_w/k_norm_w`.
  6. `x^(1).detach()` (`h4k4_loop_l67_k2_detach`) vs `h4k4_loop_l67_k2_bptt` gradient boundary proof.
  7. 3-step end-to-end training gradient flow on mini 8-layer `CorrHyena4DV3` across ALL 7 arms with real
     `hyb_norokls_normuon_v3` optimizer (`100%` finite non-zero grads, `0` DDP unused, loss drops, `route_bias`
     updates & freezes, `LoopedGMoEBufferShadow` bit-exact swap/restore, `grad_checkpoint=True`, double-zero guard).
  8. Untied per-loop `amax_ring[k]` swapping, strict Loop-1/Loop-2 isolation, lazy-ring capture, exception-safe
     restoration, non-persistent `state_dict` hygiene, and `set_nvfp4_enabled(model, True)` / `reset_s15_amax_rings` reset.
  9. `QueryMaskRefinerLoop` exact `0.00e+00` Step-0 identity vs `h4k4_untied_8l`, fixed-size `O(1)` online video state
     causal parity (`chunked == 1-frame-at-a-time == full-clip`), `K=1 vs K=2 vs K=3` eval diagnostic, and adversarial
     portrait/landscape & empty/1px/full-frame/multi-obj prompt & loss edge cases.
"""

from __future__ import annotations

import os
import sys

# Hard guard: strictly CPU only!
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

from second_opt.vos.attention_3d import create_s15_amax_ring, reset_s15_amax_rings
from second_opt.vos.fp8_linear import FP8Linear
from second_opt.vos.gmoe.layers import VideoGroupedMoE, gmoe_aux_z_loss_scope
from second_opt.vos.metrics import VOSLoss
from second_opt.vos.models import build_vos_model, partition_vos_model
from second_opt.vos.nvfp4_mlp import (
    _is_ring_site_seeded,
    create_nvfp4_amax_ring,
    mark_nvfp4_amax_ring_seeded,
    set_nvfp4_enabled,
)
from second_opt.vos.nvfp4_qkv import create_nvfp4_qkv_amax_ring

from gb300_speedup_lab.walnut_h4k4_lab.looped_moe_128m import (
    ALL_H4K4_ARMS,
    H4K4Config,
    LoopedGMoEBufferShadow,
    LoopedMoEConfig,
    QUERY_MASK_ARMS,
    QueryMaskRefinerConfig,
    QueryMaskRefinerLoop,
    SLIMB_IC2_128M_BASE_PRESET,
    _loop2_block_swap_ctx,
    accumulate_h4k4_packed_counts,
    alloc_h4k4_packed_counts,
    apply_h4k4_sm103_stack,
    build_h4k4_128m,
    build_walnut_h4k4_optimizer,
    collect_and_clear_h4k4_aux_loss,
    collect_h4k4_routing_slots,
    compute_h4k4_param_stats,
    compute_h4k4_router_telemetry,
    compute_qm_coarse_mask_loss,
    estimate_h4k4_forward_flops,
    patch_corrgdn2_with_looped_moe,
    patch_corrgdn2_with_query_mask_refiner,
    reset_h4k4_amax_rings,
    set_h4k4_nvfp4_enabled,
    sync_h4k4_loop2_amax_rings,
    unpatch_corrgdn2_with_looped_moe,
    unpatch_corrgdn2_with_query_mask_refiner,
    update_h4k4_route_biases,
    zero_h4k4_step_counts,
)


def _mini_8l_cfg(*, causal_temporal: bool = False, num_registers: int = 2) -> tuple[H4K4Config, dict]:
    """Compact 8-layer `2H:2G:4A` `H4-K4` (`[4, 5, 6, 7]`) CPU-fast model mirroring full 128M topology 1:1."""
    cfg = H4K4Config(
        d_model=64,
        d_ff=128,
        kernel_groups=8,
        img_size=64,
        t_len=2,
        causal_temporal=causal_temporal,
        gmoe_layer_indices=(4, 5, 6, 7),
        gmoe_groups=4,
        gmoe_experts_per_group=4,
        gmoe_top_k=2,
        gmoe_expert_ffn=16,
        gmoe_shared_ffn=32,
        gmoe_routed_scale=4.0,
        gmoe_w2_mult=1.35,
        gmoe_score="sigmoid",
        gmoe_norm_topk=True,
        gmoe_bias_mode="prop",
        gmoe_bias_rate=0.05,
        gmoe_bias_clip=0.40,
        gmoe_aux_coef=0.0,
        gmoe_router_z_loss_coef=1e-3,
        gmoe_z_loss_centered=True,
        gmoe_norm_affine=False,
        gmoe_use_fused_router=False,
        use_fp8_sdpa=False,
    )
    extra = {
        "n_layers": 8,
        "layer_pattern": ("H", "G", "A", "A", "H", "G", "A", "A"),
        "head_dim": 32,
        "stem_c2": 16,
        "stem_c4": 32,
        "dec_dim": 32,
        "corr_feat_dim": 16,
        "corr_out_dim": 16,
        "corr_mid_dim": 16,
        "corr_mid_out_dim": 16,
        "mf_bank_dim": 16,
        "iter_corr_dim": 16,
        "drm_dim": 16,
        "drm_num_ram": 4,
        "drm_num_drm": 4,
        "drm_heads": 2,
        "obj_dist_q8_dim": 16,
        "discmf_dim": 16,
        "kernel_hidden_dim": 16,
        "film_hidden_dim": 16,
        "num_registers": num_registers,
        "delta_num_anchors": 2 if num_registers > 0 else 0,
        "fast_2tap_d2": 16,
        "hyena_backend": "pytorch",
        "use_gluon_gdn2": False,
        "use_discmf_triton": False,
    }
    return cfg, extra


def _make_mini_batch(B: int = 2, T: int = 2, H: int = 64, W: int = 64, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    frames = torch.randn(B, T, 3, H, W, generator=g)
    prompt = torch.zeros(B, 1, H, W)
    prompt[:, :, H // 4 : (3 * H) // 4, W // 4 : (3 * W) // 4] = 1.0
    target = prompt.unsqueeze(1).expand(B, T, 1, H, W).clone()
    return frames, prompt, target


def test_1_meta_128m_params_partition_and_sm103_stack() -> None:
    print("\n=== Test 1: Real 128M Meta Param & FLOP Accounting, Optimizer Partition, & sm_103 Stack ===")
    cfg_128m = H4K4Config()
    stats_by_arm: dict[str, dict] = {}
    flops_by_arm: dict[str, dict] = {}
    for arm in ALL_H4K4_ARMS:
        m = build_h4k4_128m(arm, h4k4_cfg=cfg_128m, device="meta")
        st = compute_h4k4_param_stats(m)
        fl = estimate_h4k4_forward_flops(m, t_len=8, img_size=512)
        stats_by_arm[arm] = st
        flops_by_arm[arm] = fl
        part = partition_vos_model(m)

        # Verify zero leaks into matrix_params on real 128M meta model
        leaks = [
            s.name
            for s in part.matrix_params
            if ("loop_ctrl." in s.name or "qm_refiner." in s.name or "router_w" in s.name or ".experts." in s.name)
        ]
        assert not leaks, f"[{arm}] Leaked into matrix_params: {leaks}"

        # Verify unique parameter IDs in partition
        all_part_ids = (
            [id(s.param) for s in part.matrix_params]
            + [id(p) for _, p in part.embedding_params]
            + [id(p) for _, p in part.norm_params]
        )
        assert len(all_part_ids) == len(set(all_part_ids)), f"[{arm}] Duplicate parameter IDs in partition_vos_model!"

        # Check active / total targets
        assert 125.0 <= st["unique_active_m"] <= 135.0, f"[{arm}] active={st['unique_active_m']}M outside [125, 135]M"
        if arm == "h4k4_tied_2to4_8l":
            assert st["unique_expert_banks"] == 2
            assert 205.0 <= st["total_m"] <= 230.0, f"[{arm}] tied total={st['total_m']}M unexpected"
        else:
            assert st["unique_expert_banks"] == 4
            assert 260.0 <= st["total_m"] <= 340.0, f"[{arm}] total={st['total_m']}M outside [260, 340]M"
            assert 2.30 <= st["total_to_unique_active_ratio"] <= 2.60

        # Walnut Request #4 FLOP & Param Budget Gate for QueryMaskRefinerLoop!
        if arm in QUERY_MASK_ARMS:
            assert st["qm_refiner_params"] < 3_000_000, f"[{arm}] qm_params={st['qm_refiner_params']} >= 3M!"
            assert st["qm_pct_of_base_total"] < 1.0, f"[{arm}] qm_pct_of_base_total={st['qm_pct_of_base_total']}% >= 1%!"
            assert st["qm_pct_of_base_active"] < 2.5, f"[{arm}] qm_pct_of_base_active={st['qm_pct_of_base_active']}% >= 2.5%!"
            assert fl["qm_pct_of_trunk"] < 5.0, f"[{arm}] qm_pct_of_trunk={fl['qm_pct_of_trunk']}% >= 5%!"

            # Cross-check QueryMaskRefinerLoop FLOPs directly via PyTorch FlopCounterMode on 128M meta!
            with torch.device("meta"):
                x_meta = torch.empty((1, 8, 32, 32, 1024), dtype=torch.bfloat16)
                pm_meta = torch.empty((1, 1, 512, 512), dtype=torch.float32)
            with FlopCounterMode(display=False) as fcm:
                _ = m.qm_refiner(x_meta, pm_meta)
            traced_gflops = fcm.get_total_flops() / 1e9
            traced_pct_trunk = 100.0 * traced_gflops / fl["base_trunk_gflops"]
            assert traced_pct_trunk < 5.0, f"[{arm}] FlopCounterMode traced={traced_gflops:.2f}G ({traced_pct_trunk:.2f}%) >= 5%!"
            assert abs(traced_gflops - fl["qm_refiner_gflops"]) / max(traced_gflops, 1e-6) < 0.05, (
                f"[{arm}] analytic ({fl['qm_refiner_gflops']:.3f}G) vs FlopCounterMode ({traced_gflops:.3f}G) mismatch!"
            )

        print(
            f"  [ok] {arm:24s}: total={st['total_m']:6.2f}M | active={st['unique_active_m']:6.2f}M "
            f"({st['total_to_unique_active_ratio']:.2f}x) | k2_compute={st['effective_compute_active_k2_m']:6.2f}M | "
            f"banks={st['unique_expert_banks']} | loop_untied={st['loop_untied_params']:6d} | "
            f"qm={st['qm_refiner_m']:.3f}M ({fl['qm_refiner_gflops']:.2f}G / {fl['qm_pct_of_trunk']:.2f}% trunk) | "
            f"trunk={fl['total_trunk_gflops']:.1f}G | matrix={len(part.matrix_params)}"
        )

    # Check exact optimizer creation (`hyb_norokls_normuon_v3`) + sm_103 FP8/NVFP4 stack composition on CPU 8L model
    mini_cfg, mini_extra = _mini_8l_cfg()
    for arm in ALL_H4K4_ARMS:
        m_cpu = build_h4k4_128m(arm, h4k4_cfg=mini_cfg, device="cpu", extra_model_kwargs=mini_extra)
        # Verify tags survive .to(bf16) -> .to(fp32)
        m_cpu.to(dtype=torch.bfloat16)
        m_cpu.to(dtype=torch.float32)
        opt = build_walnut_h4k4_optimizer(m_cpu, use_cuda_fast_paths=False)
        router_groups = [g for g in opt.param_groups if g.get("group_name") == "aux_router"]
        expert_groups = [g for g in opt.param_groups if g.get("group_name") == "aux_experts"]
        assert len(router_groups) == 1, f"[{arm}] expected 1 aux_router group, got {len(router_groups)}"
        assert len(expert_groups) == 1, f"[{arm}] expected 1 aux_experts group, got {len(expert_groups)}"
        exp_routers = 6 if "loop" in arm else 4
        exp_expert_tensors = 4 if arm == "h4k4_tied_2to4_8l" else 8
        assert len(router_groups[0]["params"]) == exp_routers, (
            f"[{arm}] expected {exp_routers} router tensors, got {len(router_groups[0]['params'])}"
        )
        assert len(expert_groups[0]["params"]) == exp_expert_tensors, (
            f"[{arm}] expected {exp_expert_tensors} expert tensors, got {len(expert_groups[0]['params'])}"
        )
        assert router_groups[0]["weight_decay"] == 0.0 and router_groups[0]["eps"] == 1e-16

    # Verify apply_h4k4_sm103_stack on real 128M meta models (both looped AND query-mask arms!)
    for check_arm in ("h4k4_loop_l67_k2_bptt", "h4k4_query_mask_k3"):
        m_meta = build_h4k4_128m(check_arm, h4k4_cfg=cfg_128m, device="meta")
        stack_info = apply_h4k4_sm103_stack(
            m_meta,
            precision="nvfp4",
            use_sm103_pack=False,
            use_compile_conv_heads=False,
        )
        assert stack_info["fp8_linear_count"] == 40, (
            f"[{check_arm}] Expected 40 FP8Linear (8*4 mixers + 4*2 dense MLPs), got {stack_info['fp8_linear_count']}"
        )
        assert stack_info["nvfp4_mlp_blocks"] == [0, 1, 2, 3], (
            f"[{check_arm}] Expected NVFP4 MLP on [0,1,2,3] only, got {stack_info['nvfp4_mlp_blocks']}"
        )
        assert stack_info["nvfp4_qkv_blocks"] == [1, 2, 3, 4, 5, 6], (
            f"[{check_arm}] Expected NVFP4 QKV on [1..6], got {stack_info['nvfp4_qkv_blocks']}"
        )
        for bi in (4, 5, 6, 7):
            mlp = m_meta.blocks[bi].mlp
            assert isinstance(mlp, VideoGroupedMoE)
            assert not isinstance(mlp.proj, FP8Linear) and not isinstance(mlp.merge, FP8Linear)
            assert isinstance(mlp.experts.w1, nn.Parameter) and mlp.experts.w1.ndim == 3
        if check_arm == "h4k4_loop_l67_k2_bptt":
            assert "L6" in stack_info.get("loop2_amax_rings", {})
            assert "blk._nvfp4_qkv_amax_ring" in stack_info["loop2_amax_rings"]["L6"]
        print(f"  [ok] apply_h4k4_sm103_stack on 128M meta [{check_arm}]: {stack_info}")


def test_2_exact_zero_identity_on_k1_to_k2_switchover() -> None:
    print("\n=== Test 2: Exact 0.00e+00 Identity on Step-0 & K=1 -> K=2 Switchover ===")
    frames, prompt, _ = _make_mini_batch(B=2, T=2, H=64, W=64, seed=11)

    for causal, n_reg, label in ((False, 2, "flat_registers"), (True, 0, "5d_causal_noregs")):
        torch.manual_seed(123)
        cfg, extra = _mini_8l_cfg(causal_temporal=causal, num_registers=n_reg)
        model = build_h4k4_128m("h4k4_loop_l67_k2_prog", h4k4_cfg=cfg, device="cpu", extra_model_kwargs=extra)
        model.eval()
        assert model.loop_ctrl.active is False

        with torch.no_grad():
            out_k1 = model(frames, prompt, return_aux=True)
            # Switch progressive loop ON (K=1 -> K=2) with zero-init out_gate!
            model.loop_ctrl.active = True
            out_k2 = model(frames, prompt, return_aux=True)

        for k in ("mask_logits", "occ_logits"):
            diff = float((out_k2[k] - out_k1[k]).abs().max().item())
            assert diff == 0.0, f"[{label}] K=1 -> K=2 switchover {k} diff={diff:.3e} != 0.0!"

        # Now perturb out_gate != 0 -> K=2 output MUST differ from K=1!
        with torch.no_grad():
            model.loop_ctrl.out_gate.fill_(0.5)
            out_k2_live = model(frames, prompt, return_aux=True)
        diff_live = float((out_k2_live["mask_logits"] - out_k1["mask_logits"]).abs().max().item())
        assert diff_live > 1e-4, f"[{label}] Loop 2 had negligible effect even at out_gate=0.5: diff={diff_live}"

        # Also verify unpatched native CorrHyena4DV3 matches K=1!
        unpatch_corrgdn2_with_looped_moe(model)
        with torch.no_grad():
            out_native = model(frames, prompt, return_aux=True)
        diff_native = float((out_native["mask_logits"] - out_k1["mask_logits"]).abs().max().item())
        assert diff_native < 1e-5, f"[{label}] K=1 vs native CorrHyena4DV3 diff={diff_native:.3e}"
        print(f"  [ok] [{label}] K=1->K=2 switchover diff=0.00e+00 | live(og=0.5) diff={diff_live:.4f} | vs native={diff_native:.2e}")


def test_3_tied_experts_and_swap_isolation() -> None:
    print("\n=== Test 3: Tied experts.{w1,w2} Sharing (`tied_2to4` & `loop_k2`) + Exception-Safe Swap ===")
    cfg, extra = _mini_8l_cfg()

    # 3A: h4k4_tied_2to4_8l
    m_tied = build_h4k4_128m("h4k4_tied_2to4_8l", h4k4_cfg=cfg, device="cpu", extra_model_kwargs=extra)
    for src, dst in ((4, 6), (5, 7)):
        s_mlp = m_tied.blocks[src].mlp
        d_mlp = m_tied.blocks[dst].mlp
        assert s_mlp.experts.w1 is d_mlp.experts.w1 and s_mlp.experts.w1.data_ptr() == d_mlp.experts.w1.data_ptr()
        assert s_mlp.experts.w2 is d_mlp.experts.w2 and s_mlp.experts.w2.data_ptr() == d_mlp.experts.w2.data_ptr()
        # Routers, biases, norms, shared, proj, merge, mixers MUST stay strictly untied!
        assert s_mlp.router_w is not d_mlp.router_w and s_mlp.router_w.data_ptr() != d_mlp.router_w.data_ptr()
        assert s_mlp.route_bias is not d_mlp.route_bias and s_mlp.route_bias.data_ptr() != d_mlp.route_bias.data_ptr()
        assert s_mlp.proj.weight is not d_mlp.proj.weight
        assert s_mlp.merge.weight is not d_mlp.merge.weight
        assert s_mlp.shared.fc1.weight is not d_mlp.shared.fc1.weight
        assert m_tied.blocks[src].norm1.weight is not m_tied.blocks[dst].norm1.weight
        assert m_tied.blocks[src].norm2.weight is not m_tied.blocks[dst].norm2.weight
    assert m_tied.blocks[4].mlp.experts.w1 is not m_tied.blocks[5].mlp.experts.w1
    # Verify tying survives .to(dtype=bf16) -> .to(dtype=fp32)
    m_tied.to(dtype=torch.bfloat16).to(dtype=torch.float32)
    assert m_tied.blocks[4].mlp.experts.w1 is m_tied.blocks[6].mlp.experts.w1
    assert m_tied.blocks[5].mlp.experts.w2 is m_tied.blocks[7].mlp.experts.w2
    print("  [ok] h4k4_tied_2to4_8l: L4<->L6 and L5<->L7 experts.{w1,w2} share id & data_ptr (survives .to()); all routers/biases/norms/shared/proj/merge untied")

    # 3B: h4k4_loop_l67_k2_bptt swap & exception safety
    m_loop = build_h4k4_128m("h4k4_loop_l67_k2_bptt", h4k4_cfg=cfg, device="cpu", extra_model_kwargs=extra)
    for bi in (6, 7):
        blk = m_loop.blocks[bi]
        s2 = m_loop.loop_ctrl.slot_for(bi)
        orig_n1, orig_n2 = blk.norm1, blk.norm2
        orig_qw, orig_kw = blk.mixer.q_norm_w, blk.mixer.k_norm_w
        orig_rw, orig_rb = blk.mlp.router_w, blk.mlp.route_bias
        orig_w1_ptr, orig_w2_ptr = blk.mlp.experts.w1.data_ptr(), blk.mlp.experts.w2.data_ptr()
        orig_wq_ptr = blk.mixer.wq.weight.data_ptr()

        try:
            with _loop2_block_swap_ctx(blk, s2):
                # Experts & mixers are IDENTICAL shared tensors
                assert blk.mlp.experts.w1.data_ptr() == orig_w1_ptr
                assert blk.mlp.experts.w2.data_ptr() == orig_w2_ptr
                assert blk.mixer.wq.weight.data_ptr() == orig_wq_ptr
                # Untied Loop-2 bindings are active
                assert blk.norm1 is s2.norm1 and blk.norm1 is not orig_n1
                assert blk.norm2 is s2.norm2 and blk.norm2 is not orig_n2
                assert blk.mixer.q_norm_w is s2.q_norm_w and blk.mixer.q_norm_w is not orig_qw
                assert blk.mixer.k_norm_w is s2.k_norm_w and blk.mixer.k_norm_w is not orig_kw
                assert blk.mlp.router_w is s2.router_w and blk.mlp.router_w is not orig_rw
                assert blk.mlp.route_bias is s2.route_bias and blk.mlp.route_bias is not orig_rb
                raise RuntimeError("simulated exception inside Loop 2")
        except RuntimeError:
            pass

        # Verify 100% clean restoration after exception
        assert blk.norm1 is orig_n1 and blk.norm2 is orig_n2
        assert blk.mixer.q_norm_w is orig_qw and blk.mixer.k_norm_w is orig_kw
        assert blk.mlp.router_w is orig_rw and blk.mlp.route_bias is orig_rb
    print("  [ok] h4k4_loop_l67_k2_*: shared experts/mixers verified + untied Loop-2 swap & exception-safe restore PASS")


def test_4_independent_routers_biases_counts_and_zloss() -> None:
    print("\n=== Test 4: Independent Loop-1 vs Loop-2 Routers, Biases, Counts, Z-Loss, Freeze & Eval Isolation ===")
    torch.manual_seed(42)
    cfg, extra = _mini_8l_cfg()
    model = build_h4k4_128m("h4k4_loop_l67_k2_prog", h4k4_cfg=cfg, device="cpu", extra_model_kwargs=extra)
    frames, prompt, _ = _make_mini_batch(B=2, T=2, H=64, W=64, seed=42)
    slots = collect_h4k4_routing_slots(model)
    assert len(slots) == 6, f"Expected 6 routing slots (4 Loop-1 + 2 Loop-2), got {len(slots)}"
    assert [s.slot_name for s in slots] == ["L4_loop0", "L5_loop0", "L6_loop0", "L7_loop0", "L6_loop1", "L7_loop1"]
    packed = alloc_h4k4_packed_counts(slots, device="cpu")

    model.train()
    # K=1 pass (`active=False`): only 4 Loop-1 slots should run!
    zero_h4k4_step_counts(slots, packed)
    with gmoe_aux_z_loss_scope() as acc_k1:
        _ = model(frames, prompt, return_aux=False)
    accumulate_h4k4_packed_counts(slots, packed)
    assert acc_k1.count == 4, f"Expected 4 z-loss accumulations at K=1, got {acc_k1.count}"
    assert packed[:4].sum().item() > 0 and packed[4:].sum().item() == 0, "Loop-2 slots must have 0 counts at K=1!"

    # K=2 pass (`active=True`): all 6 slots run with independent counts!
    model.loop_ctrl.active = True
    for s in slots:
        s.capture_router_telemetry = True
    zero_h4k4_step_counts(slots, packed)
    with gmoe_aux_z_loss_scope() as acc_k2:
        _ = model(frames, prompt, return_aux=False)
    accumulate_h4k4_packed_counts(slots, packed)
    assert acc_k2.count == 6, f"Expected 6 z-loss accumulations at K=2, got {acc_k2.count}"
    assert acc_k2.total is not None and acc_k2.total.requires_grad and torch.isfinite(acc_k2.total)
    for i, s in enumerate(slots):
        assert packed[i].sum().item() > 0, f"Slot {s.slot_name} recorded 0 tokens in K=2!"
    # Loop 1 vs Loop 2 counts on L6 and L7 should differ (distinct untied routers + distinct inputs!)
    assert not torch.equal(packed[2], packed[4]), "L6 Loop-1 and Loop-2 counts are unexpectedly identical!"
    assert not torch.equal(packed[3], packed[5]), "L7 Loop-1 and Loop-2 counts are unexpectedly identical!"

    # Independent bias updates + bias_clip=0.40 check
    for _ in range(30):
        update_h4k4_route_biases(slots, packed, bias_rate=0.5, freeze=False)
    for s in slots:
        bmax = float(s.route_bias.abs().max().item())
        assert bmax <= 0.40 + 1e-6, f"Slot {s.slot_name} exceeded bias_clip=0.40: {bmax}"
    assert not torch.equal(slots[2].route_bias, slots[4].route_bias), "L6 Loop-1 and Loop-2 biases must evolve independently!"
    assert not torch.equal(slots[3].route_bias, slots[5].route_bias), "L7 Loop-1 and Loop-2 biases must evolve independently!"

    # Freeze check: freeze=True must leave ALL 6 route_bias buffers bit-exact!
    snap_biases = [s.route_bias.detach().clone() for s in slots]
    update_h4k4_route_biases(slots, packed, bias_rate=1.0, freeze=True)
    for s, sb in zip(slots, snap_biases):
        assert torch.equal(s.route_bias, sb), f"Slot {s.slot_name} mutated under freeze=True!"

    # Eval & no_grad isolation check
    tel = compute_h4k4_router_telemetry(slots, packed)
    assert "gmoe_loop0_load_entropy" in tel and "gmoe_loop1_load_entropy" in tel
    zero_h4k4_step_counts(slots, packed)
    with torch.no_grad(), gmoe_aux_z_loss_scope() as acc_ng:
        _ = model(frames, prompt, return_aux=False)
    accumulate_h4k4_packed_counts(slots, packed)
    assert acc_ng.count == 0 and packed.sum().item() == 0, "no_grad polluted counts or aux scope!"

    model.eval()
    with gmoe_aux_z_loss_scope() as acc_ev:
        _ = model(frames, prompt, return_aux=False)
    accumulate_h4k4_packed_counts(slots, packed)
    assert acc_ev.count == 0 and packed.sum().item() == 0, "eval() polluted counts or aux scope!"
    print(f"  [ok] 6 independent routing slots, z_loss(K1=4/K2=6), bias_clip<=0.40, freeze exact, eval/no_grad isolated | tel={tel}")


def test_5_fresh_kv_recomputation_on_loop2() -> None:
    print("\n=== Test 5: Fresh (K, V) Recomputation & Untied QK-Norm on Loop 2 ===")
    torch.manual_seed(55)
    cfg, extra = _mini_8l_cfg()
    model = build_h4k4_128m("h4k4_loop_l67_k2_bptt", h4k4_cfg=cfg, device="cpu", extra_model_kwargs=extra)
    with torch.no_grad():
        model.loop_ctrl.out_gate.fill_(0.5)
    model.eval()
    frames, prompt, _ = _make_mini_batch(B=1, T=2, H=64, W=64, seed=55)

    captured: dict[str, list[torch.Tensor]] = {"L6_k": [], "L6_v": [], "L7_k": [], "L7_v": []}
    hooks = []
    for bi in (6, 7):
        mixer = model.blocks[bi].mixer
        hooks.append(mixer.wk.register_forward_hook(lambda _m, _inp, out, k=f"L{bi}_k": captured[k].append(out.detach().clone())))
        hooks.append(mixer.wv.register_forward_hook(lambda _m, _inp, out, k=f"L{bi}_v": captured[k].append(out.detach().clone())))

    try:
        with torch.no_grad():
            out_base = model(frames, prompt, return_aux=False)
    finally:
        for h in hooks:
            h.remove()

    for key, vals in captured.items():
        assert len(vals) == 2, f"{key}: expected 2 fresh projections (Loop 1 + Loop 2), got {len(vals)}"
        diff_kv = float((vals[1] - vals[0]).abs().max().item())
        assert diff_kv > 1e-4, f"{key}: Loop 2 reused stale KV (max diff={diff_kv})!"
        print(f"  [ok] {key}: 2 calls, fresh Loop-2 vs Loop-1 max_diff={diff_kv:.4f}")

    # Verify perturbing Loop-2 q_norm_w / k_norm_w changes K=2 output while leaving K=1 output 0.00e+00 identical!
    with torch.no_grad():
        model.loop_ctrl.active = False
        out_k1_a = model(frames, prompt, return_aux=False)
        model.loop_ctrl.slot_for(6).q_norm_w.mul_(2.5)
        model.loop_ctrl.slot_for(7).k_norm_w.mul_(0.4)
        out_k1_b = model(frames, prompt, return_aux=False)
        model.loop_ctrl.active = True
        out_k2_b = model(frames, prompt, return_aux=False)

    assert float((out_k1_a["mask_logits"] - out_k1_b["mask_logits"]).abs().max().item()) == 0.0
    diff_qk = float((out_k2_b["mask_logits"] - out_base["mask_logits"]).abs().max().item())
    assert diff_qk > 1e-4, f"Untied Loop-2 q_norm_w/k_norm_w did not affect Loop-2 attention (diff={diff_qk})!"
    print(f"  [ok] Untied Loop-2 q_norm_w/k_norm_w isolated from K=1 (0.00e+00) and live in K=2 (diff={diff_qk:.4f})")


def test_6_detach_vs_bptt_gradient_boundary() -> None:
    print("\n=== Test 6: x^(1).detach() Stops Grad into Loop 1 While Keeping 100% Live Grads in Loop 2 ===")
    cfg, extra = _mini_8l_cfg()
    frames, prompt, _ = _make_mini_batch(B=2, T=2, H=64, W=64, seed=66)

    for arm in ("h4k4_loop_l67_k2_detach", "h4k4_loop_l67_k2_bptt"):
        torch.manual_seed(66)
        model = build_h4k4_128m(arm, h4k4_cfg=cfg, device="cpu", extra_model_kwargs=extra)
        with torch.no_grad():
            model.loop_ctrl.out_gate.fill_(0.5)
        model.train()

        # Capture Loop-2 output directly via hook on L7 (2nd call is Loop 2!)
        l7_outputs: list[torch.Tensor] = []

        orig_fwd = model.blocks[7].forward_flat_registers_pending

        def _wrapped_l7(*a, **kw):
            res = orig_fwd(*a, **kw)
            l7_outputs.append(res)
            return res

        model.blocks[7].forward_flat_registers_pending = _wrapped_l7  # type: ignore[method-assign]
        try:
            _ = model(frames, prompt, return_aux=False)
        finally:
            model.blocks[7].forward_flat_registers_pending = orig_fwd  # type: ignore[method-assign]

        assert len(l7_outputs) == 2
        x_l1_out, x_l2_out = l7_outputs[0], l7_outputs[1]

        # Differentiate strictly `x_l2_out.sum()` w.r.t. Loop-1 untied params vs Loop-2 untied params + shared experts!
        loop1_only_params = [
            model.blocks[6].norm1.weight,
            model.blocks[6].norm2.weight,
            model.blocks[6].mixer.q_norm_w,
            model.blocks[6].mlp.router_w,
            model.blocks[7].mlp.router_w,
            model.blocks[0].norm1.weight,
            model.blocks[4].mlp.router_w,
        ]
        loop2_and_shared_params = [
            model.loop_ctrl.anchor_gate,
            model.loop_ctrl.slot_for(6).norm1.weight,
            model.loop_ctrl.slot_for(6).norm2.weight,
            model.loop_ctrl.slot_for(6).q_norm_w,
            model.loop_ctrl.slot_for(6).k_norm_w,
            model.loop_ctrl.slot_for(6).router_w,
            model.loop_ctrl.slot_for(7).router_w,
            model.blocks[6].mlp.experts.w1,
            model.blocks[6].mlp.experts.w2,
            model.blocks[7].mlp.experts.w1,
            model.blocks[7].mlp.experts.w2,
        ]
        grads_l1 = torch.autograd.grad(x_l2_out.sum(), loop1_only_params, retain_graph=True, allow_unused=True)
        grads_l2 = torch.autograd.grad(x_l2_out.sum(), loop2_and_shared_params, retain_graph=False, allow_unused=True)

        # Loop-2 & shared params MUST be 100% live and non-zero in BOTH arms!
        for idx_p, g in enumerate(grads_l2):
            assert g is not None and torch.isfinite(g).all() and float(g.abs().max().item()) > 0.0, (
                f"[{arm}] Loop-2/shared param #{idx_p} has zero/None grad from x_l2_out!"
            )

        if arm == "h4k4_loop_l67_k2_detach":
            # In detach mode, ZERO grad may leak from x_l2_out into Loop-1 or blocks[0..5]!
            for idx_p, g in enumerate(grads_l1):
                assert g is None, f"[detach] Gradient leaked from x_l2_out into Loop-1/prefix param #{idx_p}: max={g.abs().max().item()}"
            print(f"  [ok] [{arm}] 0/7 Loop-1/prefix grads from x_l2_out (exact stop-grad) | 11/11 Loop-2 & shared grads live!")
        else:
            # In BPTT mode, 100% of Loop-1 & prefix params MUST receive non-zero grads from x_l2_out!
            for idx_p, g in enumerate(grads_l1):
                assert g is not None and torch.isfinite(g).all() and float(g.abs().max().item()) > 0.0, (
                    f"[bptt] Expected non-zero BPTT grad into Loop-1/prefix param #{idx_p}!"
                )
            print(f"  [ok] [{arm}] 7/7 Loop-1/prefix grads live from x_l2_out (full BPTT) | 11/11 Loop-2 & shared grads live!")


def test_7_end_to_end_2step_grad_flow_all_5_arms() -> None:
    print("\n=== Test 7: End-to-End 3-Step Training Gradient Flow Across ALL 7 Arms (hyb_norokls_normuon_v3) ===")
    cfg, extra = _mini_8l_cfg()
    cfg.t_len = 3
    frames, prompt, target = _make_mini_batch(B=2, T=3, H=64, W=64, seed=77)
    criterion = VOSLoss(
        loss_version="v2",
        aux_weight=0.35,
        corr_aux_weight=0.10,
        lovasz_weight=0.0,
        pass1_aux_weight=0.25,
        unc_weight=0.15,
    )

    # Guardrail check: double-zero saddle point MUST raise ValueError!
    m_bad = build_h4k4_128m("h4k4_untied_8l", h4k4_cfg=cfg, device="cpu", extra_model_kwargs=extra)
    try:
        patch_corrgdn2_with_looped_moe(
            m_bad,
            LoopedMoEConfig(anchor_gate_init=0.0, out_gate_init=0.0),
        )
        raise AssertionError("Double-zero saddle point was not rejected!")
    except ValueError:
        print("  [ok] Double-zero saddle point (anchor_gate=0, out_gate=0) cleanly rejected with ValueError")

    for arm in ALL_H4K4_ARMS:
        torch.manual_seed(77)
        model = build_h4k4_128m(arm, h4k4_cfg=cfg, device="cpu", extra_model_kwargs=extra)
        opt = build_walnut_h4k4_optimizer(
            model,
            lr=0.01,
            aux_lr=0.005,
            mlp_lr=0.005,
            router_lr=0.005,
            expert_lr=0.005,
            use_cuda_fast_paths=False,
        )
        slots = collect_h4k4_routing_slots(model)
        packed = alloc_h4k4_packed_counts(slots, device="cpu")
        model.train()

        # Simple EMA mock to test LoopedGMoEBufferShadow lockstep shadowing & bit-exact restore
        class _MiniEMA:
            sigmas = (0.030,)
            swa_keys = ("swa_95",)
            update_every = 1
            swa_counts = {"swa_95": 0}

            def effective_decay(self, s: float, step: int) -> float:
                return 0.5

        mini_ema = _MiniEMA()
        buf_shadow = LoopedGMoEBufferShadow(mini_ema, slots)

        losses: list[float] = []
        n_steps = 4 if arm == "h4k4_loop_l67_k2_prog" else 3
        for st_idx in range(1, n_steps + 1):
            # In `prog` arm, activate K=2 cleanly on Step 2!
            if arm == "h4k4_loop_l67_k2_prog" and st_idx == 2:
                model.loop_ctrl.active = True

            opt.zero_grad(set_to_none=True)
            zero_h4k4_step_counts(slots, packed)
            with gmoe_aux_z_loss_scope() as gmoe_acc:
                out = model(frames, prompt, return_aux=True)
            accumulate_h4k4_packed_counts(slots, packed)
            loss_vos, _ = criterion(
                out["mask_logits"],
                target,
                occ_logits=out.get("occ_logits"),
                aux_mask_logits=out.get("aux_mask_logits"),
                corr_aux_dict=out.get("corr_aux"),
                pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
                unc_logits=out.get("unc_logits"),
            )
            assert gmoe_acc.total is not None and gmoe_acc.total.requires_grad
            loss = loss_vos + gmoe_acc.total / float(max(1, gmoe_acc.count))
            if "qm_coarse_logits" in out:
                qm_loss = compute_qm_coarse_mask_loss(out["qm_coarse_logits"], target)
                assert torch.isfinite(qm_loss) and qm_loss.requires_grad
                loss = loss + 0.15 * qm_loss
            assert torch.isfinite(loss), f"[{arm}] step {st_idx}: non-finite loss!"
            losses.append(float(loss.item()))
            loss.backward()

            # Check grad health on every step after K=2 / Step-0 zero-init gates warm up
            # (Step 1: out_gate=0 -> 0 DDP unused & out_gate gets non-zero grad; Step 2+: 100% params non-zero!)
            k2_warmup_done = (arm != "h4k4_loop_l67_k2_prog" and st_idx >= 2) or (
                arm == "h4k4_loop_l67_k2_prog" and st_idx >= 3
            )
            none_grads: list[str] = []
            zero_grads: list[str] = []
            nonfinite_grads: list[str] = []
            for pname, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                if p.grad is None:
                    # During prog Step 1 (K=1), Loop-2 params intentionally skip backward on single-GPU
                    if arm == "h4k4_loop_l67_k2_prog" and st_idx == 1 and pname.startswith("loop_ctrl."):
                        continue
                    none_grads.append(pname)
                else:
                    if not bool(torch.isfinite(p.grad).all().item()):
                        nonfinite_grads.append(pname)
                    elif k2_warmup_done and float(p.grad.abs().max().item()) == 0.0:
                        # `fg_pool_attn.bias` / `bg_pool_attn.bias` feed directly into spatial softmax (analytical shift-invariant 0)
                        if pname in ("anchor_tok.fg_pool_attn.bias", "anchor_tok.bg_pool_attn.bias"):
                            continue
                        zero_grads.append(pname)
            assert not none_grads, f"[{arm}] step {st_idx}: DDP-unused (None grad) params: {none_grads[:8]}"
            assert not nonfinite_grads, f"[{arm}] step {st_idx}: non-finite grads: {nonfinite_grads[:8]}"
            if k2_warmup_done:
                assert not zero_grads, f"[{arm}] step {st_idx}: dead (exact-zero grad) params: {zero_grads[:8]}"

            opt.step()
            # Test freeze=False on steps 1..n-1, freeze=True on final step!
            is_freeze_step = st_idx == n_steps
            pre_freeze_biases = [s.route_bias.detach().clone() for s in slots] if is_freeze_step else None
            update_h4k4_route_biases(slots, packed, bias_rate=0.05, freeze=is_freeze_step)
            if is_freeze_step:
                assert pre_freeze_biases is not None
                for s, pb in zip(slots, pre_freeze_biases):
                    assert torch.equal(s.route_bias, pb), f"[{arm}] route_bias moved under freeze=True!"
            elif st_idx == n_steps - 1:
                # Verify biases actually moved on active slots!
                for s in slots:
                    assert float(s.route_bias.abs().max().item()) > 0.0, f"[{arm}] slot {s.slot_name} route_bias stayed 0!"

            mini_ema.swa_counts["swa_95"] = st_idx
            buf_shadow.sync_step(st_idx)

        # Verify loss dropped & LoopedGMoEBufferShadow bit-exact restore
        assert losses[-1] < losses[0], f"[{arm}] loss did not drop: {losses}"
        live_snap = [s.route_bias.detach().clone() for s in slots]
        sh = buf_shadow.resolve("ema_0.030")
        assert sh is not None and len(sh) == len(slots)
        # Swap & restore check
        with torch.no_grad():
            for dst, src in zip(buf_shadow.buffers, sh):
                dst.copy_(src)
            for dst, src in zip(buf_shadow.buffers, live_snap):
                dst.copy_(src)
        for s, orig in zip(slots, live_snap):
            assert torch.equal(s.route_bias, orig)

        print(
            f"  [ok] {arm:24s}: 100% live finite non-zero grads (0 DDP unused) | "
            f"loss {losses[0]:.4f} -> {losses[-1]:.4f} | biases updated & frozen cleanly"
        )

    # Also test grad_checkpoint=True with BOTH h4k4_loop_l67_k2_bptt AND h4k4_query_mask_k3!
    extra_ckpt = dict(extra)
    extra_ckpt["grad_checkpoint"] = True

    torch.manual_seed(99)
    m_ckpt = build_h4k4_128m("h4k4_loop_l67_k2_bptt", h4k4_cfg=cfg, device="cpu", extra_model_kwargs=extra_ckpt)
    with torch.no_grad():
        m_ckpt.loop_ctrl.out_gate.fill_(0.25)
    m_ckpt.train()
    out_c = m_ckpt(frames, prompt, return_aux=False)
    out_c["mask_logits"].pow(2).mean().backward()
    for p in m_ckpt.loop_ctrl.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) > 0.0
    print("  [ok] grad_checkpoint=True on h4k4_loop_l67_k2_bptt: 100% Loop-2 params received finite non-zero grads!")

    torch.manual_seed(100)
    m_qm_ckpt = build_h4k4_128m("h4k4_query_mask_k3", h4k4_cfg=cfg, device="cpu", extra_model_kwargs=extra_ckpt)
    with torch.no_grad():
        m_qm_ckpt.qm_refiner.out_gate.fill_(0.25)
        m_qm_ckpt.qm_refiner.delta_gates.fill_(0.25)
    m_qm_ckpt.train()
    out_qc = m_qm_ckpt(frames, prompt, return_aux=True)
    loss_qc = out_qc["mask_logits"].pow(2).mean() + 0.15 * compute_qm_coarse_mask_loss(out_qc["qm_coarse_logits"], target)
    loss_qc.backward()
    for pname, p in m_qm_ckpt.qm_refiner.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) > 0.0, (
            f"grad_checkpoint=True qm_refiner.{pname} got dead/None grad!"
        )
    print("  [ok] grad_checkpoint=True on h4k4_query_mask_k3: 100% QueryMaskRefiner params received finite non-zero grads!")


def test_8_untied_per_loop_amax_ring_swapping_and_reset() -> None:
    print("\n=== Test 8: Untied Per-Loop amax_ring[k] Swapping, Exception Safety, & set_nvfp4_enabled Reset ===")
    cfg, extra = _mini_8l_cfg()
    model = build_h4k4_128m("h4k4_loop_l67_k2_bptt", h4k4_cfg=cfg, device="cpu", extra_model_kwargs=extra)

    # Attach every upstream delayed-amax ring species across blocks[6..7] (blk, mixer, mlp, __dict__ salience)!
    l1_rings_map: dict[tuple[int, str, str], torch.Tensor] = {}
    for bi in (6, 7):
        blk = model.blocks[bi]
        blk._nvfp4_qkv_enabled = True
        blk._nvfp4_qkv_active = True
        r_qkv = create_nvfp4_qkv_amax_ring("cpu")
        r_qkv.fill_(100 + bi)
        mark_nvfp4_amax_ring_seeded(r_qkv, 0xFF)
        blk.register_buffer("_nvfp4_qkv_amax_ring", r_qkv, persistent=False)

        r_w7 = torch.full((16, 6), 200 + bi, dtype=torch.int32)
        blk.register_buffer("_wave7_qkv_amax_ring", r_w7, persistent=False)

        r_sal = create_nvfp4_qkv_amax_ring("cpu")
        r_sal.fill_(300 + bi)
        blk._nvfp4_salience_wq_amax_ring = r_sal  # stored in __dict__, NOT _buffers!

        r_s15 = create_s15_amax_ring("cpu")
        r_s15.fill_(400 + bi)
        blk.mixer.register_buffer("_s15_fp8_sdpa_amax_ring", r_s15, persistent=False)

        r_mlp = create_nvfp4_amax_ring("cpu")
        r_mlp.fill_(500 + bi)
        mark_nvfp4_amax_ring_seeded(r_mlp, 0x3F)
        blk.mlp._nvfp4_enabled = True
        blk.mlp._nvfp4_active = True
        blk.mlp.register_buffer("_nvfp4_amax_ring", r_mlp, persistent=False)

        l1_rings_map[(bi, "blk", "_nvfp4_qkv_amax_ring")] = r_qkv
        l1_rings_map[(bi, "blk", "_wave7_qkv_amax_ring")] = r_w7
        l1_rings_map[(bi, "blk", "_nvfp4_salience_wq_amax_ring")] = r_sal
        l1_rings_map[(bi, "mixer", "_s15_fp8_sdpa_amax_ring")] = r_s15
        l1_rings_map[(bi, "mlp", "_nvfp4_amax_ring")] = r_mlp

    synced = sync_h4k4_loop2_amax_rings(model)
    for bi in (6, 7):
        assert len(synced[f"L{bi}"]) == 5, f"Expected 5 synced Loop-2 rings on L{bi}, got {synced[f'L{bi}']}"

    # Verify non-persistent hygiene: ZERO *_amax_ring keys in model.state_dict()!
    bad_sd_keys = [k for k in model.state_dict().keys() if "_amax_ring" in k]
    assert not bad_sd_keys, f"Delayed amax_ring leaked into persistent state_dict: {bad_sd_keys}"

    # Verify strict Loop-1 vs Loop-2 isolation + mutation persistence + lazy ring capture + exception safety!
    for bi in (6, 7):
        blk = model.blocks[bi]
        slot_l2 = model.loop_ctrl.slot_for(bi)
        l2_rings = slot_l2.list_loop2_amax_rings()

        # Verify Loop-2 rings start strictly distinct (different id, different data_ptr, zero-initialized!)
        for (scope, attr), l2_r in l2_rings.items():
            l1_r = l1_rings_map[(bi, scope, attr)]
            assert l2_r is not l1_r and l2_r.data_ptr() != l1_r.data_ptr()
            assert int(l2_r.abs().max().item()) == 0, f"Fresh Loop-2 ring {scope}.{attr} was not zero-init!"

        try:
            with _loop2_block_swap_ctx(blk, slot_l2):
                # Inside Loop 2: EVERY ring on blk/mixer/mlp MUST be the distinct Loop-2 tensor!
                assert blk._nvfp4_qkv_amax_ring is l2_rings[("blk", "_nvfp4_qkv_amax_ring")]
                assert blk._wave7_qkv_amax_ring is l2_rings[("blk", "_wave7_qkv_amax_ring")]
                assert blk._nvfp4_salience_wq_amax_ring is l2_rings[("blk", "_nvfp4_salience_wq_amax_ring")]
                assert blk.mixer._s15_fp8_sdpa_amax_ring is l2_rings[("mixer", "_s15_fp8_sdpa_amax_ring")]
                assert blk.mlp._nvfp4_amax_ring is l2_rings[("mlp", "_nvfp4_amax_ring")]

                # Mutate Loop-2 rings in-place with distinct Loop-2 sentinels & mark seeded!
                blk._nvfp4_qkv_amax_ring.fill_(1100 + bi)
                mark_nvfp4_amax_ring_seeded(blk._nvfp4_qkv_amax_ring, 0xFF)
                blk._wave7_qkv_amax_ring.fill_(1200 + bi)
                blk._nvfp4_salience_wq_amax_ring.fill_(1300 + bi)
                blk.mixer._s15_fp8_sdpa_amax_ring.fill_(1400 + bi)
                blk.mlp._nvfp4_amax_ring.fill_(1500 + bi)
                mark_nvfp4_amax_ring_seeded(blk.mlp._nvfp4_amax_ring, 0x3F)

                # Simulate a ring lazily created ONLY inside Loop 2!
                blk.mixer.register_buffer("_lazy_loop2_amax_ring", torch.full((4, 6), 777 + bi, dtype=torch.int32), persistent=False)
                raise RuntimeError("simulated exception inside Loop-2 amax_ring swap")
        except RuntimeError:
            pass

        # After exception: Loop-1 rings MUST be bit-exact restored with exact original id/data_ptr/values!
        assert blk._nvfp4_qkv_amax_ring is l1_rings_map[(bi, "blk", "_nvfp4_qkv_amax_ring")]
        assert int(blk._nvfp4_qkv_amax_ring[0, 0].item()) == 100 + bi
        assert blk._wave7_qkv_amax_ring is l1_rings_map[(bi, "blk", "_wave7_qkv_amax_ring")]
        assert int(blk._wave7_qkv_amax_ring[0, 0].item()) == 200 + bi
        assert blk._nvfp4_salience_wq_amax_ring is l1_rings_map[(bi, "blk", "_nvfp4_salience_wq_amax_ring")]
        assert int(blk._nvfp4_salience_wq_amax_ring[0, 0].item()) == 300 + bi
        assert blk.mixer._s15_fp8_sdpa_amax_ring is l1_rings_map[(bi, "mixer", "_s15_fp8_sdpa_amax_ring")]
        assert int(blk.mixer._s15_fp8_sdpa_amax_ring[0, 0].item()) == 400 + bi
        assert blk.mlp._nvfp4_amax_ring is l1_rings_map[(bi, "mlp", "_nvfp4_amax_ring")]
        assert int(blk.mlp._nvfp4_amax_ring[0, 0].item()) == 500 + bi
        # Lazy ring created during Loop 2 must NOT leak onto Loop 1, and MUST be captured in Loop-2 holder!
        assert not hasattr(blk.mixer, "_lazy_loop2_amax_ring"), "Lazy Loop-2 ring leaked onto Loop-1 mixer!"
        assert "_lazy_loop2_amax_ring" in slot_l2.amax_ring_holders["mixer"]._buffers

        # Re-enter Loop 2 without exception and confirm Loop-2 sentinel values survived intact!
        with _loop2_block_swap_ctx(blk, slot_l2):
            assert int(blk._nvfp4_qkv_amax_ring[0, 0].item()) == 1100 + bi
            assert int(blk._wave7_qkv_amax_ring[0, 0].item()) == 1200 + bi
            assert int(blk._nvfp4_salience_wq_amax_ring[0, 0].item()) == 1300 + bi
            assert int(blk.mixer._s15_fp8_sdpa_amax_ring[0, 0].item()) == 1400 + bi
            assert int(blk.mlp._nvfp4_amax_ring[0, 0].item()) == 1500 + bi

    # Verify upstream `set_nvfp4_enabled(model, True)` AUTOMATICALLY resets BOTH Loop-1 AND Loop-2 NVFP4 rings + seeded masks!
    set_nvfp4_enabled(model, False)
    set_nvfp4_enabled(model, True)
    for bi in (6, 7):
        blk = model.blocks[bi]
        slot_l2 = model.loop_ctrl.slot_for(bi)
        l2_qkv = slot_l2.amax_ring_holders["blk"]._buffers["_nvfp4_qkv_amax_ring"]
        l2_mlp = slot_l2.amax_ring_holders["mlp"]._buffers["_nvfp4_amax_ring"]
        assert int(blk._nvfp4_qkv_amax_ring.abs().max().item()) == 0
        assert int(blk.mlp._nvfp4_amax_ring.abs().max().item()) == 0
        assert int(l2_qkv.abs().max().item()) == 0, f"L{bi} Loop-2 _nvfp4_qkv_amax_ring not reset by set_nvfp4_enabled(True)!"
        assert int(l2_mlp.abs().max().item()) == 0, f"L{bi} Loop-2 _nvfp4_amax_ring not reset by set_nvfp4_enabled(True)!"
        assert not _is_ring_site_seeded(l2_qkv, 0), f"L{bi} Loop-2 _nvfp4_qkv_amax_ring seeded mask not cleared!"
        assert not _is_ring_site_seeded(l2_mlp, 0), f"L{bi} Loop-2 _nvfp4_amax_ring seeded mask not cleared!"

    # Verify upstream `reset_s15_amax_rings(model)` AUTOMATICALLY resets BOTH Loop-1 AND Loop-2 S15 rings!
    n_s15 = reset_s15_amax_rings(model)
    assert n_s15 >= 4, f"Expected >= 4 S15 rings reset (2 Loop-1 + 2 Loop-2), got {n_s15}"
    for bi in (6, 7):
        l2_s15 = model.loop_ctrl.slot_for(bi).amax_ring_holders["mixer"]._buffers["_s15_fp8_sdpa_amax_ring"]
        assert int(model.blocks[bi].mixer._s15_fp8_sdpa_amax_ring.abs().max().item()) == 0
        assert int(l2_s15.abs().max().item()) == 0, f"L{bi} Loop-2 S15 ring not reset by reset_s15_amax_rings!"

    # Verify `reset_h4k4_amax_rings(model)` + `set_h4k4_nvfp4_enabled(model, True)` clear ALL remaining rings (Wave7, salience, lazy)!
    res_all = reset_h4k4_amax_rings(model)
    assert res_all["loop1_rings_reset"] == 10 and res_all["loop2_rings_reset"] == 12, f"Unexpected reset counts: {res_all}"
    for bi in (6, 7):
        slot_l2 = model.loop_ctrl.slot_for(bi)
        assert int(model.blocks[bi]._wave7_qkv_amax_ring.abs().max().item()) == 0
        assert int(model.blocks[bi]._nvfp4_salience_wq_amax_ring.abs().max().item()) == 0
        for r in slot_l2.list_loop2_amax_rings().values():
            assert int(r.abs().max().item()) == 0
    _ = set_h4k4_nvfp4_enabled(model, True)
    print(f"  [ok] Untied Loop-1/Loop-2 amax_ring isolation, lazy capture, exception restore, set_nvfp4_enabled & S15 reset PASS ({res_all})")


def test_9_query_mask_refiner_identity_state_carry_k_diag_and_edges() -> None:
    print("\n=== Test 9: QueryMaskRefinerLoop Identity, O(1) Online State Carry, K=1/2/3 Diag, & Adversarial Edges ===")
    frames, prompt, target = _make_mini_batch(B=2, T=4, H=64, W=64, seed=91)

    # 9A: Exact 0.00e+00 Step-0 identity vs h4k4_untied_8l (flat-register AND 5D causal!)
    for causal, n_reg, label in ((False, 2, "flat_registers"), (True, 0, "5d_causal_noregs")):
        cfg, extra = _mini_8l_cfg(causal_temporal=causal, num_registers=n_reg)
        cfg.t_len = 4
        torch.manual_seed(910)
        m_base = build_h4k4_128m("h4k4_untied_8l", h4k4_cfg=cfg, device="cpu", extra_model_kwargs=extra)
        torch.manual_seed(910)
        m_qm = build_h4k4_128m("h4k4_query_mask_k3", h4k4_cfg=cfg, device="cpu", extra_model_kwargs=extra)
        m_base.eval()
        m_qm.eval()

        with torch.no_grad():
            out_base = m_base(frames, prompt, return_aux=True)
            out_qm = m_qm(frames, prompt, return_aux=True)

        assert "qm_coarse_logits" in out_qm and out_qm["qm_coarse_logits"].shape == (2, 4, 1, 4, 4)
        assert "qm_online_state" in out_qm and out_qm["qm_online_state"].shape == (2, 16, 64)
        for k in ("mask_logits", "occ_logits"):
            diff0 = float((out_qm[k] - out_base[k]).abs().max().item())
            assert diff0 == 0.0, f"[{label}] Step-0 {k} diff={diff0:.3e} != 0.0 vs h4k4_untied_8l!"

        # Perturb out_gate != 0 & delta_gates != 0 -> output MUST differ cleanly from baseline AND across K=1/2/3!
        with torch.no_grad():
            m_qm.qm_refiner.out_gate.fill_(0.5)
            m_qm.qm_refiner.delta_gates.fill_(0.5)
            out_k1 = m_qm(frames, prompt, return_aux=True, qm_loop_k=1)
            out_k2 = m_qm(frames, prompt, return_aux=True, qm_loop_k=2)
            out_k3 = m_qm(frames, prompt, return_aux=True, qm_loop_k=3)
            with m_qm.qm_refiner.loop_k_context(2):
                out_k2_ctx = m_qm(frames, prompt, return_aux=True)

        assert float((out_k3["mask_logits"] - out_base["mask_logits"]).abs().max().item()) > 1e-4
        assert float((out_k2["mask_logits"] - out_k1["mask_logits"]).abs().max().item()) > 1e-5
        assert float((out_k3["mask_logits"] - out_k2["mask_logits"]).abs().max().item()) > 1e-5
        assert float((out_k3["qm_coarse_logits"] - out_k1["qm_coarse_logits"]).abs().max().item()) > 1e-4
        assert float((out_k2_ctx["mask_logits"] - out_k2["mask_logits"]).abs().max().item()) == 0.0
        assert m_qm.qm_refiner.active_loop_k == 3

        # Exception safety of loop_k_context
        try:
            with m_qm.qm_refiner.loop_k_context(1):
                assert m_qm.qm_refiner.active_loop_k == 1
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert m_qm.qm_refiner.active_loop_k == 3

        # Unpatch parity vs native h4k4_untied_8l
        assert unpatch_corrgdn2_with_query_mask_refiner(m_qm) is True
        with torch.no_grad():
            out_unp = m_qm(frames, prompt, return_aux=True)
        assert float((out_unp["mask_logits"] - out_base["mask_logits"]).abs().max().item()) == 0.0
        assert "qm_coarse_logits" not in out_unp
        print(f"  [ok] [{label}] Step-0 diff=0.00e+00 | K=1/2/3 distinct & ctx-exact | unpatch parity=0.00e+00")

    # 9B: Fixed-size O(1) online video state carry (`chunked == 1-frame-at-a-time == full-clip` causal parity!)
    torch.manual_seed(92)
    qm_mod = QueryMaskRefinerLoop(
        d_model=64,
        cfg=QueryMaskRefinerConfig(num_queries=16, d_q=64, num_heads=4, loop_k=3),
    )
    with torch.no_grad():
        qm_mod.out_gate.fill_(0.4)
        qm_mod.delta_gates.fill_(0.35)
    qm_mod.eval()
    x_top = torch.randn(2, 4, 4, 4, 64)
    assert qm_mod.reset_state() is None

    with torch.no_grad():
        x_full, c_full, st_full = qm_mod(x_top, prompt, online_state=None)
        # 2-chunk carry: [0:2] -> state -> [2:4]
        x_c1, c_c1, st_c1 = qm_mod(x_top[:, :2], prompt, online_state=None)
        x_c2, c_c2, st_c2 = qm_mod(x_top[:, 2:], prompt, online_state=st_c1)
        x_chunked = torch.cat([x_c1, x_c2], dim=1)
        c_chunked = torch.cat([c_c1, c_c2], dim=1)

        # Single-frame streaming carry: t=0, 1, 2, 3 one frame at a time!
        st_cur = qm_mod.reset_state()
        xs_1, cs_1 = [], []
        for t_i in range(4):
            xt, ct, st_cur = qm_mod(x_top[:, t_i : t_i + 1], prompt, online_state=st_cur)
            assert st_cur.shape == (2, 16, 64), f"State shape drifted at t={t_i}: {st_cur.shape}"
            xs_1.append(xt)
            cs_1.append(ct)
        x_stream = torch.cat(xs_1, dim=1)
        c_stream = torch.cat(cs_1, dim=1)

    diff_chunk_x = float((x_chunked - x_full).abs().max().item())
    diff_chunk_c = float((c_chunked - c_full).abs().max().item())
    diff_chunk_st = float((st_c2 - st_full).abs().max().item())
    diff_stream_x = float((x_stream - x_full).abs().max().item())
    diff_stream_st = float((st_cur - st_full).abs().max().item())
    assert max(diff_chunk_x, diff_chunk_c, diff_chunk_st, diff_stream_x, diff_stream_st) < 1e-5, (
        f"Online state carry parity failed: chunk=({diff_chunk_x:.2e}, {diff_chunk_c:.2e}, {diff_chunk_st:.2e}), "
        f"stream=({diff_stream_x:.2e}, {diff_stream_st:.2e})"
    )
    print(
        f"  [ok] O(1) online state carry parity: chunked max_diff={max(diff_chunk_x, diff_chunk_c, diff_chunk_st):.2e} | "
        f"1-frame stream max_diff={max(diff_stream_x, diff_stream_st):.2e} | fixed state={tuple(st_cur.shape)}"
    )

    # 9C: Adversarial geometry (portrait/landscape) & prompt edge cases (empty, 1px, full-frame, multi-obj, 3D)
    edge_cases = [
        ("portrait_6x4_normal", (2, 3, 6, 4, 64), torch.zeros(2, 1, 96, 64)),
        ("landscape_4x6_empty", (2, 2, 4, 6, 64), torch.zeros(2, 1, 64, 96)),
        ("full_frame_prompt", (2, 2, 4, 4, 64), torch.ones(2, 1, 64, 64)),
        ("1px_prompt", (2, 2, 4, 4, 64), torch.zeros(2, 1, 64, 64)),
        ("multiobj_3ch_prompt", (2, 2, 4, 4, 64), torch.zeros(2, 3, 64, 64)),
        ("3d_prompt", (2, 2, 4, 4, 64), torch.zeros(2, 64, 64)),
    ]
    edge_cases[0][2][:, :, 20:60, 10:40] = 1.0
    edge_cases[3][2][:, :, 31, 31] = 1.0
    edge_cases[4][2][:, 0, 10:30, 10:30] = 1.0
    edge_cases[4][2][:, 2, 35:55, 35:55] = 1.0
    edge_cases[5][2][:, 16:48, 16:48] = 1.0

    for name, x_shape, pm_e in edge_cases:
        B_e, T_e, Hp_e, Wp_e, D_e = x_shape
        x_e = torch.randn(x_shape)
        x_r, c_r, st_r = qm_mod(x_e, pm_e)
        assert x_r.shape == x_shape and c_r.shape == (B_e, T_e, 1, Hp_e, Wp_e) and st_r.shape == (B_e, 16, 64)
        assert torch.isfinite(x_r).all() and torch.isfinite(c_r).all() and torch.isfinite(st_r).all(), f"NaN/Inf on {name}!"
        # Also verify compute_qm_coarse_mask_loss with ignore_pixel_mask, valid_frame_mask, and sample_weights!
        tgt_e = torch.zeros(B_e, T_e, 1, Hp_e * 16, Wp_e * 16)
        if "empty" not in name:
            tgt_e[:, :, :, :16, :16] = 1.0
        ign_e = torch.zeros_like(tgt_e, dtype=torch.bool)
        ign_e[:, :, :, -8:, -8:] = True
        vfm_e = torch.ones(B_e, T_e, dtype=torch.bool)
        sw_e = torch.tensor([1.0, 0.5][:B_e])
        l_e = compute_qm_coarse_mask_loss(c_r, tgt_e, ignore_pixel_mask=ign_e, valid_frame_mask=vfm_e, sample_weights=sw_e)
        assert torch.isfinite(l_e), f"Non-finite coarse loss on {name}: {l_e}"
    print(f"  [ok] All {len(edge_cases)} adversarial geometry/prompt/loss edge cases passed with 100% finite outputs!")


def main() -> None:
    assert not torch.cuda.is_available(), "BUG: GPU must be hidden (CUDA_VISIBLE_DEVICES='') for CPU test suite!"
    print("=== Running Walnut Requests #3 & #4 CPU-Only Pre-Experiment Bug Gate (9 Suites) ===")
    test_1_meta_128m_params_partition_and_sm103_stack()
    test_2_exact_zero_identity_on_k1_to_k2_switchover()
    test_3_tied_experts_and_swap_isolation()
    test_4_independent_routers_biases_counts_and_zloss()
    test_5_fresh_kv_recomputation_on_loop2()
    test_6_detach_vs_bptt_gradient_boundary()
    test_7_end_to_end_2step_grad_flow_all_5_arms()
    test_8_untied_per_loop_amax_ring_swapping_and_reset()
    test_9_query_mask_refiner_identity_state_carry_k_diag_and_edges()
    print("\nALL 9 WALNUT REQUESTS #3 & #4 CPU PRE-EXPERIMENT BUG GATE SUITES PASSED!")


if __name__ == "__main__":
    main()
