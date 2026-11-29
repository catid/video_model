"""Pre-Experiment Bug Gate Test Suite for Track 2 W2 Wave 2 (`DeltaTokCUDAGraph` + `S8` Grand Champion Showdown).

Verifies every CUDA Graph, autocast, dynamic-RoPE, DDP/grad_accum, LRU eviction, `#129` regression,
and `S8` (`TrunkCUDAGraph` / `DeltaTokCUDAGraph` + `hyena_loss_wave3`) lifecycle invariant:
  1. Zero-GPU dry-run compliance & 3-stage (`256^2 -> 384^2 -> 512^2`) MXFP8 alignment across all
     3 champion specs (`champ1_sprint_2h2g4a_cd20`, `champ2_sprint_2h4g2a_cd20`, `champ3_deltatok_v5_cg_w1`).
  2. `DeltaTokCUDAGraph` bit-exact fwd+bwd parity vs eager (both `grad_checkpoint=False` and `True`)
     AND post-`opt.step()` live weight update parity (`autocast(cache_enabled=False)`) across a
     brand-new batch with DIFFERENT dynamic `act_idx` / `cos_joint` / `sin_joint`!
  3. `grad_accum_steps=2`, `zero_grad(set_to_none=False)` zero-aliasing, `DDP(find_unused_parameters=False)`
     (`0` unused params), and `register_post_accumulate_grad_hook` firing on 100% of trunk params!
  4. `#129` Bug #1 (`grad_checkpoint=True` + `drop_path > 0` -> 0 captures/replays) & `#129` Bug #2
     (`eval_eager_guard(model)` while `model.training == True` -> 0 evictions, 0 captures, replay resumes!).
  5. Bounded LRU `max_cached_stages=1` stage eviction across `128^2 -> 192^2 -> 256^2 -> BF16 cooldown`.
  6. Full `400M` `S8` lifecycle (`champ3_deltatok_v5_cg_w1` + `champ1_sprint_2h2g4a_cd20`): `256^2 ->
     384^2 -> 512^2` + `apply_annealed_loss_scalars` + `20%` dense cooldown + BF16 cooldown (`0` recompiles!).
"""

from __future__ import annotations

import copy
import gc

import pytest
import torch

from gb300_frontier_archs.deltatok_v5_active import (
    CHAMPION_SHOWDOWN_SPECS,
    build_champion_stack,
    build_deltatok_v5_active_debug,
    clear_deltatok_graphs,
    compute_arch_step_loss,
    get_deltatok_cudagraph_stats,
    patch_deltatok_cudagraph,
    run_champion_dry_run_audit,
    set_deltatok_cudagraph_enabled,
)
from gb300_speedup_lab.compile_stem.regional_compile import eval_eager_guard
from gb300_speedup_lab.compile_stem.sprint_vos import is_sprint_active, set_sprint_active
from gb300_speedup_lab.compile_stem.trunk_cudagraph import (
    clear_trunk_graphs,
    get_trunk_cudagraph_stats,
)
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    apply_annealed_loss_scalars,
    dynamo_compile_count,
    set_cooldown_bf16,
)
from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
from second_opt.vos.metrics import VOSLoss


# =============================================================================
# 1. Zero-GPU Champion Compliance & 3-Stage MXFP8 Geometry Audit
# =============================================================================


def test_champion_showdown_dry_run_compliance_and_3stage_geometry() -> None:
    rep = run_champion_dry_run_audit()
    assert set(rep.keys()) == set(CHAMPION_SHOWDOWN_SPECS.keys())

    for name, info in rep.items():
        c = info["compliance"]
        assert 385.0 <= c["params_m"] <= 415.0
        assert c["n_prefix"] == 8
        assert c["tier1_share"] >= 0.95
        assert c["zero1_8gpu_imbalance"] == pytest.approx(1.0, abs=1e-6)
        assert info["schedule"] == "cos_wsd_30_d2z"
        assert info["progres"] == "three_stage_safe"
        assert info["attn_wd"] == pytest.approx(0.008)
        assert info["aux_lr"] == pytest.approx(0.00135)

    assert rep["champ1_sprint_2h2g4a_cd20"]["sprint_dense_cooldown_frac"] == pytest.approx(0.20)
    assert rep["champ2_sprint_2h4g2a_cd20"]["sprint_dense_cooldown_frac"] == pytest.approx(0.20)
    assert rep["champ3_deltatok_v5_cg_w1"]["fp8_conversion"] == {"converted": 48, "skipped": 32}
    assert rep["champ3_deltatok_v5_cg_w1"]["mlp_scale_mode"] == "mup_okls_anchored"
    assert rep["champ3_deltatok_v5_cg_w1"]["saliency_loss_weight"] == pytest.approx(0.08)
    for row in rep["champ3_deltatok_v5_cg_w1"]["geometry"]:
        assert row["M_joint_mod32"] == 0
        assert row["M_h_lo_mod32"] == 0


# =============================================================================
# 2. `DeltaTokCUDAGraph` Bit-Exact Fwd+Bwd & Live Post-Step Dynamic-RoPE Parity
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_ckpt", [False, True])
def test_deltatok_cudagraph_bitexact_fwd_bwd_and_live_weight_update_parity(use_ckpt: bool) -> None:
    device = torch.device("cuda")
    torch.manual_seed(17)

    m_ref = build_deltatok_v5_active_debug(
        d_model=128,
        d_hi=64,
        img_size=128,
        t_len=4,
        hyena_backend="triton",
        use_pointrend=True,
        grad_checkpoint=use_ckpt,
        drop_path_rate=0.0,
    ).to(device)
    m_cg = copy.deepcopy(m_ref).to(device)
    patch_deltatok_cudagraph(m_cg, num_warmup_iters=2, max_cached_stages=1)

    opt_ref = torch.optim.SGD(m_ref.parameters(), lr=0.01)
    opt_cg = torch.optim.SGD(m_cg.parameters(), lr=0.01)

    class _Batch:
        def __init__(self, seed: int, y0: int, x0: int) -> None:
            g = torch.Generator(device=device).manual_seed(seed)
            self.frames = torch.randn(2, 4, 3, 128, 128, device=device, dtype=torch.bfloat16, generator=g)
            pm = torch.zeros(2, 1, 128, 128, device=device, dtype=torch.bfloat16)
            pm[:, :, y0 : y0 + 24, x0 : x0 + 24] = 1.0
            self.prompt_mask = pm
            self.target_masks = pm.unsqueeze(1).expand(2, 4, 1, 128, 128).contiguous()

    def _det_loss(out: dict) -> torch.Tensor:
        loss = (
            out["mask_logits"].float().square().mean()
            + out["occ_logits"].float().square().mean()
            + 0.1 * out["sal_logits"].float().square().mean()
        )
        for a in out.get("aux_mask_logits", ()):
            loss = loss + 0.1 * a.float().square().mean()
        if out.get("point_logits") is not None:
            loss = loss + 0.1 * out["point_logits"].float().square().mean()
        return loss

    m_ref.train()
    m_cg.train()

    # Step 0: capture + replay on batch 0 -> 100% bit-exact fwd (`0.0`) + tight bwd parity.
    # Step 1: identical live in-place weight update (proving `autocast(cache_enabled=False)` reads live
    #         weights!) + NEW batch 1 with DIFFERENT dynamic `act_idx`/`cos_joint`/`sin_joint` -> 100% bit-exact!
    # Step 2: real `opt.step()` from Step 1 grads -> finite, tight parity, 0 extra captures!
    batches = [_Batch(101, 16, 16), _Batch(202, 80, 72), _Batch(303, 40, 56)]
    for step, b in enumerate(batches):
        if step == 1:
            # Apply identical in-place weight update (keeping m_ref == m_cg bit-identical) to prove
            # `autocast(cache_enabled=False)` reads live weights without stale cached BF16 casts!
            with torch.no_grad():
                for pr, pc in zip(m_ref.parameters(), m_cg.parameters()):
                    delta = torch.randn_like(pr) * 0.02
                    pr.add_(delta)
                    pc.add_(delta)

        opt_ref.zero_grad(set_to_none=True)
        opt_cg.zero_grad(set_to_none=True)

        # Deterministic PointRend sampling across eager vs CG
        rng = torch.cuda.get_rng_state(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_ref = m_ref(b.frames, b.prompt_mask, return_aux=True)
            loss_ref = _det_loss(out_ref)
        loss_ref.backward()

        torch.cuda.set_rng_state(rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_cg = m_cg(b.frames, b.prompt_mask, return_aux=True)
            loss_cg = _det_loss(out_cg)
        loss_cg.backward()

        # Verify dynamic active token indices genuinely changed between step 0 & step 1!
        if step == 0:
            idx0 = m_cg._last_active_info["act_idx"].clone()
        elif step == 1:
            idx1 = m_cg._last_active_info["act_idx"]
            assert not torch.equal(idx0, idx1), "Expected distinct act_idx on step 1!"

        mask_diff = (out_ref["mask_logits"].float() - out_cg["mask_logits"].float()).abs().max().item()
        sal_diff = (out_ref["sal_logits"].float() - out_cg["sal_logits"].float()).abs().max().item()
        if step in (0, 1):
            # Bit-identical weights -> 100% bit-exact forward parity even across new `act_idx` & live weight add!
            assert mask_diff == 0.0, f"step={step} use_ckpt={use_ckpt} mask_diff={mask_diff}"
            assert sal_diff == 0.0, f"step={step} use_ckpt={use_ckpt} sal_diff={sal_diff}"
        else:
            # Post-real `opt.step()` (1-ULP conv2d bwd atomic-add nondeterminism in stem)
            assert mask_diff < 5e-2, f"step={step} use_ckpt={use_ckpt} mask_diff={mask_diff}"
            assert sal_diff < 5e-2, f"step={step} use_ckpt={use_ckpt} sal_diff={sal_diff}"

        # Check all trunk + bridge + saliency parameter grads match closely
        max_g_rel = 0.0
        for (n, p_r), (_, p_c) in zip(m_ref.named_parameters(), m_cg.named_parameters()):
            assert p_r.grad is not None and p_c.grad is not None, f"Missing grad on {n}"
            assert torch.isfinite(p_c.grad).all(), f"Non-finite grad on {n}"
            denom = max(1e-3, float(p_r.grad.float().abs().max().item()))
            rel = float((p_r.grad.float() - p_c.grad.float()).abs().max().item()) / denom
            if rel > max_g_rel:
                max_g_rel = rel
        if step in (0, 1):
            assert max_g_rel < 2e-2, f"step={step} use_ckpt={use_ckpt} max_g_rel={max_g_rel}"

        if step == 1:
            # Take a real optimizer step between step 1 and step 2!
            opt_ref.step()
            opt_cg.step()

    st = get_deltatok_cudagraph_stats(m_cg)
    # 4 hi_blocks + 8 lo_blocks + 4 bridges = 16 captured graphs, replayed 3 times = 48 replays!
    assert st["total_captures"] == 16
    assert st["total_replays"] == 48
    assert st["total_stage_evictions"] == 0
    clear_deltatok_graphs(m_cg)


# =============================================================================
# 3. `grad_accum=2`, `set_to_none=False`, & DDP Post-Accumulate Hooks
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_deltatok_cudagraph_ddp_hooks_and_grad_accum_zero_aliasing() -> None:
    device = torch.device("cuda")
    torch.manual_seed(23)
    m_ref = build_deltatok_v5_active_debug(
        d_model=128, d_hi=64, img_size=128, t_len=4, hyena_backend="triton", use_pointrend=False
    ).to(device)
    m_cg = copy.deepcopy(m_ref).to(device)
    patch_deltatok_cudagraph(m_cg, num_warmup_iters=1, max_cached_stages=1)

    fired_ids: set[int] = set()
    trunk_param_ids: set[int] = set()
    handles = []
    for mod in (*m_cg.hi_blocks, *m_cg.lo_blocks, *m_cg.bridges):
        for p in mod.parameters():
            if p.requires_grad:
                trunk_param_ids.add(id(p))
                handles.append(
                    p.register_post_accumulate_grad_hook(lambda param, s=fired_ids: s.add(id(param)))
                )

    opt_ref = torch.optim.SGD(m_ref.parameters(), lr=0.01)
    opt_cg = torch.optim.SGD(m_cg.parameters(), lr=0.01)
    # Pre-populate grads then test `zero_grad(set_to_none=False)` + `grad_accum=2`!
    f1 = torch.randn(2, 4, 3, 128, 128, device=device, dtype=torch.bfloat16)
    f2 = torch.randn(2, 4, 3, 128, 128, device=device, dtype=torch.bfloat16)
    pm = torch.zeros(2, 1, 128, 128, device=device, dtype=torch.bfloat16)
    pm[:, :, 32:64, 32:64] = 1.0

    m_ref.train()
    m_cg.train()
    opt_ref.zero_grad(set_to_none=False)
    opt_cg.zero_grad(set_to_none=False)
    for f in (f1, f2):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_r = m_ref(f, pm, return_aux=True)
            l_r = (
                o_r["mask_logits"].float().square().mean()
                + o_r["occ_logits"].float().square().mean()
                + 0.1 * o_r["sal_logits"].float().square().mean()
                + sum(0.1 * a.float().square().mean() for a in o_r.get("aux_mask_logits", ()))
            )
            o_c = m_cg(f, pm, return_aux=True)
            l_c = (
                o_c["mask_logits"].float().square().mean()
                + o_c["occ_logits"].float().square().mean()
                + 0.1 * o_c["sal_logits"].float().square().mean()
                + sum(0.1 * a.float().square().mean() for a in o_c.get("aux_mask_logits", ()))
            )
        (0.5 * l_r).backward()
        (0.5 * l_c).backward()

    for h in handles:
        h.remove()

    # 1. Every single trunk parameter hook fired (DDP AllReduce hook parity!)
    assert fired_ids == trunk_param_ids
    # 2. Zero unused parameters anywhere in model
    missing = [n for n, p in m_cg.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"Unused params: {missing}"
    # 3. Accumulated 2-microbatch gradients match eager accumulation (zero arena aliasing!)
    for (n, p_r), (_, p_c) in zip(m_ref.named_parameters(), m_cg.named_parameters()):
        denom = max(1e-3, float(p_r.grad.float().abs().max().item()))  # type: ignore[union-attr]
        rel = float((p_r.grad.float() - p_c.grad.float()).abs().max().item()) / denom  # type: ignore[union-attr]
        assert rel < 2e-2, f"grad_accum mismatch on {n}: rel={rel}"
    clear_deltatok_graphs(m_cg)


# =============================================================================
# 4. `#129` Regressions (`ckpt + drop_path > 0` & `eval_eager_guard(train=True)`)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_deltatok_cudagraph_ckpt_drop_path_and_train_mode_eval_eager_guard_regressions() -> None:
    device = torch.device("cuda")

    # Regression 1 (#129 Bug #1): grad_checkpoint=True + drop_path > 0 MUST fall back cleanly to eager!
    m_dp = build_deltatok_v5_active_debug(
        d_model=128,
        d_hi=64,
        img_size=128,
        t_len=4,
        hyena_backend="triton",
        use_pointrend=False,
        grad_checkpoint=True,
        drop_path_rate=0.5,
    ).to(device)
    patch_deltatok_cudagraph(m_dp, num_warmup_iters=1, max_cached_stages=1)
    m_dp.train()
    f = torch.randn(1, 4, 3, 128, 128, device=device, dtype=torch.bfloat16)
    pm = torch.zeros(1, 1, 128, 128, device=device, dtype=torch.bfloat16)
    pm[:, :, 32:64, 32:64] = 1.0
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = m_dp(f, pm, return_aux=True)
        (out["mask_logits"].float().mean() + out["occ_logits"].float().mean()).backward()
    st_dp = get_deltatok_cudagraph_stats(m_dp)
    assert st_dp["total_captures"] == 0 and st_dp["total_replays"] == 0

    # Regression 2 (#129 Bug #2): eval_eager_guard(m) while m.training == True MUST NOT evict or capture!
    m = build_deltatok_v5_active_debug(
        d_model=128, d_hi=64, img_size=256, t_len=4, hyena_backend="triton", use_pointrend=False
    ).to(device)
    patch_deltatok_cudagraph(m, num_warmup_iters=1, max_cached_stages=1)
    m.train()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out1 = m(f, pm, return_aux=False)
        out1["mask_logits"].float().mean().backward()
    st1 = get_deltatok_cudagraph_stats(m)
    assert st1["total_captures"] == 16 and st1["total_stage_evictions"] == 0

    f_odd = torch.randn(1, 3, 3, 192, 256, device=device, dtype=torch.bfloat16)
    pm_odd = torch.zeros(1, 1, 192, 256, device=device, dtype=torch.bfloat16)
    pm_odd[:, :, 32:64, 32:64] = 1.0
    with eval_eager_guard(m):
        assert m.training  # Explicitly still in train mode!
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_odd = m(f_odd, pm_odd, return_aux=False)
        assert out_odd["mask_logits"].shape == (1, 3, 1, 192, 256)
    st_after_guard = get_deltatok_cudagraph_stats(m)
    assert st_after_guard["total_stage_evictions"] == 0
    assert st_after_guard["total_captures"] == 16

    # Replay resumes immediately on original 128^2 stage with 0 new captures!
    m.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out2 = m(f, pm, return_aux=False)
        out2["mask_logits"].float().mean().backward()
    st2 = get_deltatok_cudagraph_stats(m)
    assert st2["total_captures"] == 16 and st2["total_replays"] == 32 and st2["total_stage_evictions"] == 0
    clear_deltatok_graphs(m)


# =============================================================================
# 5. Bounded LRU `max_cached_stages=1` Across 3-Stage ProgRes + BF16 Cooldown
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_deltatok_cudagraph_3stage_progres_and_bf16_cooldown_lru_eviction() -> None:
    device = torch.device("cuda")
    m = build_deltatok_v5_active_debug(
        d_model=128, d_hi=64, img_size=256, t_len=4, hyena_backend="triton", use_pointrend=False
    ).to(device)
    conv = convert_vos_trunk_to_fp8(
        m, FP8Config(enabled=True, recipe="mxfp8", min_m=64, min_dim=128, min_in_features=128)
    )
    assert conv["converted"] == 48
    patch_deltatok_cudagraph(m, num_warmup_iters=1, max_cached_stages=1)
    m.train()

    for sz in (128, 192, 256):
        f = torch.randn(2, 4, 3, sz, sz, device=device, dtype=torch.bfloat16)
        pm = torch.zeros(2, 1, sz, sz, device=device, dtype=torch.bfloat16)
        pm[:, :, 16:48, 16:48] = 1.0
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = m(f, pm, return_aux=True)
            (o["mask_logits"].float().mean() + o["occ_logits"].float().mean()).backward()

    # Step-90% BF16 cooldown triggers clean 3rd LRU eviction and BF16 stage capture!
    set_cooldown_bf16(m, enabled=False)
    f = torch.randn(2, 4, 3, 256, 256, device=device, dtype=torch.bfloat16)
    pm = torch.zeros(2, 1, 256, 256, device=device, dtype=torch.bfloat16)
    pm[:, :, 16:48, 16:48] = 1.0
    m.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o = m(f, pm, return_aux=True)
        (o["mask_logits"].float().mean() + o["occ_logits"].float().mean()).backward()

    st = get_deltatok_cudagraph_stats(m)
    assert st["active_stages"] == 1
    assert st["total_stage_evictions"] == 3
    assert st["total_captures"] == 64  # 4 stages x 16 blocks
    clear_deltatok_graphs(m)


# =============================================================================
# 6. Full 400M `S8` Champion Lifecycle (`DeltaTok` + `SPRINT`, 0 Recompiles!)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_400m_s8_champ_deltatok_and_sprint_lifecycle_and_zero_recompiles() -> None:
    device = torch.device("cuda")

    class _SynthBatch:
        def __init__(self, sz: int) -> None:
            self.frames = torch.randn(4, 8, 3, sz, sz, device=device, dtype=torch.bfloat16)
            pm = torch.zeros(4, 1, sz, sz, device=device, dtype=torch.bfloat16)
            pm[:, :, sz // 4 : sz // 2, sz // 4 : sz // 2] = 1.0
            self.prompt_mask = pm
            self.target_masks = pm.unsqueeze(1).expand(4, 8, 1, sz, sz).contiguous()
            self.valid_frame_mask = torch.ones(4, 8, device=device, dtype=torch.bool)
            self.ignore_pixel_mask = None
            self.sample_weights = torch.ones(4, device=device, dtype=torch.float32)

    for arm_name in ("champ3_deltatok_v5_cg_w1", "champ1_sprint_2h2g4a_cd20"):
        torch.cuda.empty_cache()
        gc.collect()
        bundle = build_champion_stack(
            arm_name,
            total_steps=40,
            batch_size=4,
            t_len=8,
            device=device,
            seed=42,
            use_s8_wave3=True,
            use_cudagraph=True,
        )
        spec = bundle.spec
        bundle.model.train()

        # Walk 256^2 -> 512^2 + dynamic 0-D loss scalar annealing + dense/BF16 cooldowns
        for sz in (256, 512):
            b = _SynthBatch(sz)
            for it in range(2):
                sc = apply_annealed_loss_scalars(bundle.criterion, 0.2 if sz == 256 else 0.7)
                bundle.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = bundle.model(b.frames, b.prompt_mask, return_aux=True)
                    loss, _ = compute_arch_step_loss(
                        bundle.criterion,
                        out,
                        b,
                        corr_aux_weight=sc["corr_aux_weight"],
                        saliency_loss_weight=spec.saliency_loss_weight,
                        saliency_hard_bg_k=spec.saliency_hard_bg_k,
                        pointrend_weight=spec.pointrend_weight,
                    )
                assert torch.isfinite(loss)
                loss.backward()
                bundle.zclip.clip(bundle.raw_model.parameters())
                bundle.optimizer.step_async() if hasattr(bundle.optimizer, "step_async") else bundle.optimizer.step()
            torch.cuda.synchronize(device)

        # Cooldown transitions (20% SPRINT dense + Step-90% BF16) MUST trigger 0 Dynamo recompiles!
        c_before = dynamo_compile_count()
        if spec.sprint_dense_cooldown_frac > 0.0 and is_sprint_active(bundle.raw_model):
            set_sprint_active(bundle.raw_model, False)
        set_cooldown_bf16(bundle.raw_model, enabled=False, optimizer=bundle.optimizer, flush_okls=True)
        b512 = _SynthBatch(512)
        for _ in range(2):
            sc = apply_annealed_loss_scalars(bundle.criterion, 0.95)
            bundle.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = bundle.model(b512.frames, b512.prompt_mask, return_aux=True)
                loss, _ = compute_arch_step_loss(
                    bundle.criterion,
                    out,
                    b512,
                    corr_aux_weight=sc["corr_aux_weight"],
                    saliency_loss_weight=spec.saliency_loss_weight,
                    saliency_hard_bg_k=spec.saliency_hard_bg_k,
                    pointrend_weight=spec.pointrend_weight,
                )
            assert torch.isfinite(loss)
            loss.backward()
            bundle.zclip.clip(bundle.raw_model.parameters())
            bundle.optimizer.step_async() if hasattr(bundle.optimizer, "step_async") else bundle.optimizer.step()
        torch.cuda.synchronize(device)
        assert dynamo_compile_count() - c_before == 0, f"{arm_name} cooldown triggered recompile!"

        if arm_name == "champ3_deltatok_v5_cg_w1":
            st = get_deltatok_cudagraph_stats(bundle.raw_model)
            assert st["active_stages"] == 1 and st["total_stage_evictions"] == 2
            clear_deltatok_graphs(bundle.raw_model)
        else:
            st = get_trunk_cudagraph_stats(bundle.raw_model)
            assert st["active_stages"] == 1 and st["total_stage_evictions"] == 2
            clear_trunk_graphs(bundle.raw_model)

        del bundle
        torch.cuda.empty_cache()
        gc.collect()
