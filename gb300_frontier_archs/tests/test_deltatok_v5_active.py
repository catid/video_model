"""Pre-Experiment Bug Gate Test Suite for Track 2 W2 (`DeltaTok-v5-Active` & `SPRINT-VOS` Integration).

Verifies every architectural, numerical, optimizer, MXFP8, DDP, odd-aspect val, & cooldown invariant:
  1. Exact ~400M parameter budget (`[385M..415M]`), `n_prefix == 8`, `>= 95%` Tier-1 matrix share,
     and exact `1.000000x` 8-GPU ZeRO-1 sharding balance for BOTH `deltatok_v5_active_2048_l8`
     and `corrgdn2_sprint_{2h2g4a,2h4g2a}_2048_l8`.
  2. Exact `--fp8-min-features 1024` conversion (`48` `d=2048` MXFP8 / `32` `d=512` BF16) and exact
     `M % 32 == 0` MXFP8 alignment across `256^2`, `384^2`, `512^2` (`T=8` & `T=16`).
  3. Optimizer partitioning & `scale_mode="mup_okls_anchored"` (`mup_d_ref=2048`): 100% coverage,
     0 duplicates, `saliency_selector.*` & `scatter_gate` strictly in `aux_no_wd` (`wd=0`),
     `act_proj` & `scatter_proj` strictly in `aux_conv_normuon`.
  4. Sub-pixel `fov_norm` 2D RoPE geometry: coarse cells match `build_3d_rope_cos_sin` to `<1e-6`,
     fine child pairs symmetrically bracket their coarse parent, odd-aspect grids safe.
  5. `R7-3B` Hard-BG-Aware `L_sal` central finite-diff gradient check + adversarial edge cases
     (1-pixel target, empty clip, full clip, invalid frames, `T=1`).
  6. `100%` 1-pixel tiny-object active-token preservation at `t=0` across corners/edges/center +
     strict index uniqueness (`len(set(idx)) == K_act`).
  7. Step-0 zero-init identity on `scatter_gate` (`max_diff == 0.0` forward, non-zero grad on
     `scatter_gate`, finite non-None grad on `scatter_proj`).
  8. `DDP(find_unused_parameters=False)` audit on GPU (step 0 & step 1): `100%` of parameters have
     non-None finite gradients.
  9. Odd-aspect variable-resolution validation (`384x512`, `512x384`, `320x448`, `400x400`) under
     `eval_eager_guard` (`0` cache growth, `0` Dynamo recompiles).
 10. Full `400M` `DeltaTok-v5-Active` `S7` MXFP8 -> BF16 cooldown (`0` recompiles) AND full `400M`
     `SPRINT-VOS` sparse -> 15% dense cooldown -> BF16 cooldown (`0` recompiles).
 11. Real staged Dual-Val smoke test (`max_batches=1` on `/dev/shm/gb300_vos/manifests/`).
"""

from __future__ import annotations

import gc
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from gb300_frontier_archs.deltatok_v5_active import (
    ARCH_COMPARISON_SPECS,
    ActiveTokenSelector,
    build_arch_stack,
    build_deltatok_v5_active_2048_l8,
    build_deltatok_v5_active_debug,
    compute_arch_step_loss,
    compute_k_act,
    compute_saliency_loss,
    run_dry_run_arch_audit,
    scatter_active_to_hi,
    verify_deltatok_mxfp8_geometry,
)
from gb300_frontier_archs.deltatok_v5_active.saliency_active import (
    build_aligned_multiscale_rope_cos_sin,
)
from gb300_frontier_archs.transfer_ablations.dual_val import (
    DEFAULT_CUSTOM_VAL_MANIFEST,
    DEFAULT_PRIMARY_VAL_MANIFEST,
    evaluate_full_dual_val,
)
from gb300_speedup_lab.compile_stem.regional_compile import eval_eager_guard
from gb300_speedup_lab.compile_stem.sprint_vos import is_sprint_active, set_sprint_active
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    dynamo_compile_count,
    set_cooldown_bf16,
    snapshot_dynamic_caches,
)
from second_opt.optimizers.muon import muon_scale_factor
from second_opt.vos.attention_3d import build_3d_rope_cos_sin
from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
from second_opt.vos.metrics import VOSLoss
from second_opt.vos.models import partition_vos_model
from second_opt.vos.train_vos import create_vos_optimizer


# =============================================================================
# 1. Zero-GPU Architectural Compliance, 8-GPU ZeRO-1 Sharding, & FP8 Count
# =============================================================================


def test_deltatok_and_sprint_compliance_400m_zero1_and_fp8_1024() -> None:
    report = run_dry_run_arch_audit()

    dt = report["deltatok_v5_active_2048_l8"]
    c = dt["compliance"]
    assert 385.0 <= c["params_m"] <= 415.0
    assert c["n_prefix"] == 8
    assert c["n_tier1_matrices"] == 80
    assert c["tier1_share"] >= 0.95
    assert c["zero1_8gpu_imbalance"] == pytest.approx(1.0, abs=1e-6)
    assert len(set(c["zero1_8gpu_rank_numels"])) == 1
    assert dt["fp8_conversion"] == {"converted": 48, "skipped": 32}
    assert dt["mlp_scale_mode"] == "mup_okls_anchored"
    assert dt["mup_d_ref"] == 2048
    assert dt["saliency_loss_weight"] == pytest.approx(0.08)

    for sp_name in ("corrgdn2_sprint_2h2g4a_2048_l8", "corrgdn2_sprint_2h4g2a_2048_l8"):
        sp = report[sp_name]
        sc = sp["compliance"]
        assert 385.0 <= sc["params_m"] <= 415.0
        assert sc["n_prefix"] == 8
        assert sc["n_tier1_matrices"] == 48
        assert sc["tier1_share"] >= 0.95
        assert sc["zero1_8gpu_imbalance"] == pytest.approx(1.0, abs=1e-6)
        assert sp["fp8_conversion"] == {"converted": 48, "skipped": 0}
        assert sp["sprint_dense_cooldown_frac"] == pytest.approx(0.15)


def test_mxfp8_alignment_256_384_512_t8_t16() -> None:
    rows = verify_deltatok_mxfp8_geometry(img_sizes=(256, 384, 512), t_lens=(8, 16), batch_size=4)
    assert len(rows) == 6
    by_key = {(r["img_size"], r["t_len"]): r for r in rows}
    assert by_key[(512, 8)]["K_act"] == 128
    assert by_key[(512, 8)]["M_joint"] == 12320
    assert by_key[(384, 8)]["K_act"] == 72
    assert by_key[(384, 8)]["M_joint"] == 6944
    assert by_key[(256, 8)]["K_act"] == 32
    assert by_key[(256, 8)]["M_joint"] == 3104
    for r in rows:
        assert r["M_joint_mod32"] == 0
        assert r["M_h_lo_mod32"] == 0


# =============================================================================
# 2. Optimizer Partitioning & `mup_okls_anchored` Dual-Width Spectral Scaling
# =============================================================================


def test_optimizer_partition_and_mup_okls_anchored_routing() -> None:
    # Verify mup_okls_anchored spectral scaling law directly: 1.0x @ d=2048 vs 2.0x @ d=512!
    s_2048 = muon_scale_factor(7040, 2048, "mup_okls_anchored", mup_gamma=0.5, mup_d_ref=2048)
    s_2048_plain = muon_scale_factor(7040, 2048, "mup_okls", mup_gamma=0.5, mup_d_ref=2048)
    s_512 = muon_scale_factor(1024, 512, "mup_okls_anchored", mup_gamma=0.5, mup_d_ref=2048)
    s_512_plain = muon_scale_factor(1024, 512, "mup_okls", mup_gamma=0.5, mup_d_ref=2048)
    assert s_2048 == pytest.approx(s_2048_plain, rel=1e-6)
    assert s_512 == pytest.approx(2.0 * s_512_plain, rel=1e-6)

    m = build_deltatok_v5_active_debug(d_model=128, d_hi=64, img_size=128, t_len=4)
    part = partition_vos_model(m)

    # Check exact parameter partition isolation
    all_param_ids = {id(p) for p in m.parameters()}
    part_ids = (
        {id(s.param) for s in part.matrix_params}
        | {id(p) for _, p in part.embedding_params}
        | {id(p) for _, p in part.norm_params}
    )
    assert part_ids == all_param_ids

    no_wd_names = {n for n, _ in part.vos_aux_groups["aux_no_wd"]}
    decay_names = {n for n, _ in part.vos_aux_groups["aux_decay"]}
    mat_names = {s.name for s in part.matrix_params}

    # Every saliency_selector parameter + scatter_gate + mid_act_gate MUST be strictly in aux_no_wd!
    for name, _p in m.named_parameters():
        if name.startswith("saliency_selector.") or name in ("scatter_gate", "mid_act_gate", "act_type_emb"):
            assert name in no_wd_names, f"{name} leaked out of aux_no_wd!"
            assert name not in decay_names
            assert name not in mat_names
    assert "act_proj.weight" in decay_names
    assert "scatter_proj.weight" in decay_names

    # Build actual hyb_norokls_normuon_v3 optimizer and inspect sub-optimizer routing
    opt = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=part,
        sharding=None,
        lr=0.03,
        aux_lr=9e-4,
        weight_decay=0.015,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={
            "mlp_scale_mode": "mup_okls_anchored",
            "mup_d_ref": 2048,
            "mlp_ns_precond": "aol",
            "aux_conv_ns_precond": "aol",
        },
    )
    mlp_opt = opt.matrix_opt.mlp_opt  # type: ignore[union-attr]
    assert mlp_opt.scale_mode == "mup_okls_anchored"
    assert mlp_opt.mup_d_ref == 2048

    # Verify act_proj & scatter_proj landed in aux_conv_normuon and saliency* landed in C-AdamW wd=0!
    aux_subs = list(getattr(opt.aux_opt, "sub_optimizers", [opt.aux_opt]))
    muon_pids: set[int] = set()
    adam_nowd_pids: set[int] = set()
    for sub in aux_subs:
        cname = type(sub).__name__
        if "Muon" in cname:
            for g in sub.param_groups:
                for p in g["params"]:
                    muon_pids.add(id(p))
        elif "Adam" in cname:
            for g in sub.param_groups:
                if float(g.get("weight_decay", 0.0)) == 0.0:
                    for p in g["params"]:
                        adam_nowd_pids.add(id(p))

    assert id(m.act_proj.weight) in muon_pids
    assert id(m.scatter_proj.weight) in muon_pids
    for p in m.saliency_selector.parameters():
        assert id(p) not in muon_pids
        assert id(p) in adam_nowd_pids
    assert id(m.scatter_gate) in adam_nowd_pids


# =============================================================================
# 3. Sub-Pixel Aligned Multi-Scale 2D RoPE Geometry
# =============================================================================


def test_aligned_multiscale_2d_rope_subpixel_geometry() -> None:
    for hl, wl, hp, wp in [(16, 16, 32, 32), (12, 12, 24, 24), (8, 8, 16, 16), (12, 16, 24, 32)]:
        cos_lo, sin_lo, cos_hi, sin_hi = build_aligned_multiscale_rope_cos_sin(
            hl=hl, wl=wl, hp=hp, wp=wp, head_dim=128, ref_hw=(16, 16), rope_mode="2d_spatial"
        )
        # 1. Exact bit-level match with build_3d_rope_cos_sin on coarse grid
        ref_cos, ref_sin = build_3d_rope_cos_sin(
            (1, hl, wl), 128, rope_mode="2d_spatial", ref_hw=(16, 16)
        )
        assert (cos_lo - ref_cos).abs().max().item() < 1e-6
        assert (sin_lo - ref_sin).abs().max().item() < 1e-6

        # 2. Each 2x2 fine block brackets its coarse parent symmetrically!
        ang_lo = torch.atan2(sin_lo, cos_lo).view(hl, wl, 64)
        ang_hi = torch.atan2(sin_hi, cos_hi).view(hp, wp, 64)
        # Check lowest-frequency channel (no 2pi wrap) along H (ch=31) and W (ch=63)
        mid_h = 0.5 * (ang_hi[0::2, 0, 31] + ang_hi[1::2, 0, 31])
        assert (mid_h - ang_lo[:, 0, 31]).abs().max().item() < 1e-5
        mid_w = 0.5 * (ang_hi[0, 0::2, 63] + ang_hi[0, 1::2, 63])
        assert (mid_w - ang_lo[0, :, 63]).abs().max().item() < 1e-5

    # 3. Odd patch dimensions (e.g. 400x400 -> Hp=25, Hl=12) stay finite & valid
    c_lo, s_lo, c_hi, s_hi = build_aligned_multiscale_rope_cos_sin(
        hl=12, wl=12, hp=25, wp=25, head_dim=128, ref_hw=(16, 16)
    )
    assert c_lo.shape == (144, 64) and c_hi.shape == (625, 64)
    assert torch.isfinite(c_hi).all() and torch.isfinite(s_hi).all()


# =============================================================================
# 4. `R7-3B` Hard-BG-Aware `L_sal` Finite-Diff Gradcheck & Adversarial Masks
# =============================================================================


def test_saliency_loss_gradcheck_and_adversarial_edge_cases() -> None:
    torch.manual_seed(0)
    B, T, Hp, Wp = 2, 4, 8, 8
    H, W = Hp * 16, Wp * 16

    sal_logits = torch.randn(B, T, Hp, Wp, dtype=torch.float32, requires_grad=True)
    gt = torch.zeros(B, T, 1, H, W, dtype=torch.float32)
    gt[0, :, :, 16:48, 16:48] = 1.0
    # 1-pixel tiny target on batch 1!
    gt[1, 1:, :, 3, 5] = 1.0
    p_warp_max = torch.rand(B, T, Hp, Wp, dtype=torch.float32)

    loss = compute_saliency_loss(sal_logits, gt, p_warp_max=p_warp_max, hard_bg_k=4)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    assert sal_logits.grad is not None and torch.isfinite(sal_logits.grad).all()
    # t=0 is prompt -> zero grad; t>=1 -> non-zero grad!
    assert sal_logits.grad[:, 0].abs().max().item() == 0.0
    assert sal_logits.grad[:, 1:].abs().max().item() > 1e-4

    # Central finite-difference verification on random entries of t >= 1
    eps = 1e-3
    analytic = sal_logits.grad.detach().clone()
    with torch.no_grad():
        for b, t, y, x in [(0, 1, 1, 1), (0, 2, 5, 6), (1, 1, 0, 0), (1, 3, 4, 4)]:
            p_plus = sal_logits.detach().clone()
            p_plus[b, t, y, x] += eps
            p_minus = sal_logits.detach().clone()
            p_minus[b, t, y, x] -= eps
            l_p = compute_saliency_loss(p_plus, gt, p_warp_max=p_warp_max, hard_bg_k=4).item()
            l_m = compute_saliency_loss(p_minus, gt, p_warp_max=p_warp_max, hard_bg_k=4).item()
            num_g = (l_p - l_m) / (2.0 * eps)
            assert abs(num_g - float(analytic[b, t, y, x])) < 2e-4

    # Adversarial edge cases: empty clip, full clip, 1px clip, all-invalid frames, T=1
    for mode in ("empty", "full", "1px_corner", "all_invalid", "t1"):
        t_cur = 1 if mode == "t1" else 4
        sl = torch.randn(2, t_cur, 8, 8, requires_grad=True)
        gm = torch.zeros(2, t_cur, 1, 128, 128)
        vf = torch.ones(2, t_cur, dtype=torch.bool)
        if mode == "full":
            gm.fill_(1.0)
        elif mode == "1px_corner":
            gm[:, :, :, 0, 0] = 1.0
        elif mode == "all_invalid":
            vf.fill_(False)
        pw = torch.rand(2, t_cur, 8, 8)
        lv = compute_saliency_loss(sl, gm, p_warp_max=pw, valid_frame_mask=vf, hard_bg_k=4)
        assert torch.isfinite(lv), f"Non-finite L_sal on mode={mode}"
        lv.backward()
        assert sl.grad is not None and torch.isfinite(sl.grad).all()
        if mode in ("all_invalid", "t1"):
            assert lv.item() == 0.0
        elif mode == "empty":
            # Empty frames MUST still supervise hard-BG distractors with non-zero loss & grad!
            assert lv.item() > 0.0 and sl.grad[:, 1:].abs().max().item() > 0.0


# =============================================================================
# 5. 1-Pixel Tiny-Object Active-Token Preservation & Zero-Init Scatter Identity
# =============================================================================


def test_tiny_1px_prompt_active_token_preservation_and_uniqueness() -> None:
    torch.manual_seed(7)
    selector = ActiveTokenSelector(d_hi=64, sal_hidden=32, hard_bg_k=32)

    for sz in (256, 384, 512):
        Hp = Wp = sz // 16
        B, T = 2, 3
        K_act = compute_k_act(Hp, Wp)
        x_hi = torch.randn(B, T, Hp, Wp, 64)
        x_prev = torch.cat([torch.zeros_like(x_hi[:, :1]), x_hi[:, :-1]], dim=1)
        cv_in = {
            "p_warp": torch.rand(B, T, Hp, Wp, 2),
            "fg_bg_margin": torch.randn(B, T, Hp, Wp, 1),
            "s_fg_max": torch.rand(B, T, Hp, Wp, 1),
            "p_dust": torch.rand(B, T, Hp, Wp, 1),
            "p_cycle": torch.rand(B, T, Hp, Wp, 1),
        }
        adj_aux = torch.randn(B, T, Hp, Wp, 4)

        # Place single 1-pixel targets at extreme corners & arbitrary interior spots
        test_pixels = [(0, 0), (0, sz - 1), (sz - 1, 0), (sz - 1, sz - 1), (sz // 2, sz // 3)]
        for py, px in test_pixels:
            pm = torch.zeros(B, 1, sz, sz)
            pm[0, 0, py, px] = 1.0
            pm[1, 0, sz - 1 - py, sz - 1 - px] = 1.0
            out = selector(x_hi, x_prev, cv_in, adj_aux, pm)
            act_idx = out["act_idx"]
            assert act_idx.shape == (B, T, K_act)

            # 100% strict uniqueness per (b, t)
            for b in range(B):
                for t in range(T):
                    row = act_idx[b, t].tolist()
                    assert len(set(row)) == K_act, f"Duplicate active indices at sz={sz}!"
                    assert row == sorted(row)

            # 100% 1-pixel prompt preservation at t=0!
            p0_idx_b0 = (py // 16) * Wp + (px // 16)
            p0_idx_b1 = ((sz - 1 - py) // 16) * Wp + ((sz - 1 - px) // 16)
            assert p0_idx_b0 in act_idx[0, 0].tolist(), f"1px target ({py},{px}) dropped at sz={sz}!"
            assert p0_idx_b1 in act_idx[1, 0].tolist(), f"1px target mirrored dropped at sz={sz}!"


def test_scatter_zero_init_step0_identity_and_grad_flow() -> None:
    torch.manual_seed(11)
    B, T, Hp, Wp, Ch, Clo = 2, 3, 8, 8, 64, 128
    K_act = compute_k_act(Hp, Wp)
    x_hi = torch.randn(B, T, Hp, Wp, Ch, requires_grad=True)
    x_act = torch.randn(B, T, K_act, Clo, requires_grad=True)
    act_idx = torch.arange(K_act).view(1, 1, K_act).expand(B, T, K_act).contiguous()

    from second_opt.model import RMSNorm

    s_norm = RMSNorm(Clo)
    s_proj = torch.nn.Linear(Clo, Ch, bias=False)
    s_gate = torch.nn.Parameter(torch.zeros(1, 1, 1, Ch))

    y = scatter_active_to_hi(x_hi, x_act, act_idx, s_norm, s_proj, s_gate)
    # Exact step-0 identity!
    assert (y - x_hi).abs().max().item() == 0.0

    # Backward: non-zero finite grad on s_gate, finite non-None grad on s_proj.weight & x_act
    (y * torch.randn_like(y)).sum().backward()
    assert s_gate.grad is not None and torch.isfinite(s_gate.grad).all()
    assert s_gate.grad.abs().max().item() > 1e-4
    assert s_proj.weight.grad is not None and torch.isfinite(s_proj.weight.grad).all()
    assert x_act.grad is not None and torch.isfinite(x_act.grad).all()


# =============================================================================
# 6. GPU Tests: DDP Unused-Param Audit, Odd-Aspect Val, 400M S7 Cooldown, & Dual-Val
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ddp_find_unused_parameters_false_all_grads_finite_step0_and_step1() -> None:
    device = torch.device("cuda")
    torch.manual_seed(123)
    m = build_deltatok_v5_active_debug(
        d_model=128, d_hi=64, img_size=128, t_len=4, hyena_backend="triton", use_pointrend=True
    ).to(device)
    crit = VOSLoss(loss_version="v2", corr_aux_weight=0.10, pointrend_weight=0.25)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)

    class _MiniBatch:
        def __init__(self) -> None:
            self.frames = torch.randn(2, 4, 3, 128, 128, device=device, dtype=torch.bfloat16)
            pm = torch.zeros(2, 1, 128, 128, device=device, dtype=torch.bfloat16)
            pm[:, :, 32:64, 32:64] = 1.0
            self.prompt_mask = pm
            self.target_masks = pm.unsqueeze(1).expand(2, 4, 1, 128, 128).contiguous()
            self.valid_frame_mask = torch.ones(2, 4, device=device, dtype=torch.bool)
            self.ignore_pixel_mask = None
            self.sample_weights = torch.ones(2, device=device, dtype=torch.float32)

    m.train()
    batch = _MiniBatch()
    for step in (0, 1):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(batch.frames, batch.prompt_mask, return_aux=True)
            loss, extra_m = compute_arch_step_loss(
                crit, out, batch, corr_aux_weight=0.10, saliency_loss_weight=0.08, saliency_hard_bg_k=8
            )
        assert torch.isfinite(loss), f"Non-finite loss at step {step}"
        assert "sal_loss" in extra_m and extra_m["sal_loss"] > 0.0
        loss.backward()

        missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        nonfinite = [
            n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        assert not missing, f"Unused parameters at step {step} (breaks DDP): {missing}"
        assert not nonfinite, f"Non-finite grads at step {step}: {nonfinite}"
        # Key active-token modules MUST have strictly non-zero gradients!
        assert m.saliency_selector.feat_proj.weight.grad.abs().max().item() > 0.0  # type: ignore[union-attr]
        assert m.act_proj.weight.grad.abs().max().item() > 0.0  # type: ignore[union-attr]
        assert m.scatter_gate.grad.abs().max().item() > 0.0  # type: ignore[union-attr]
        if step == 1:
            assert m.scatter_proj.weight.grad.abs().max().item() > 0.0  # type: ignore[union-attr]
        opt.step()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_odd_aspect_variable_res_val_and_eval_eager_guard_zero_cache_growth() -> None:
    device = torch.device("cuda")
    m = build_deltatok_v5_active_debug(
        d_model=128, d_hi=64, img_size=512, t_len=4, hyena_backend="triton", use_pointrend=True
    ).to(device)
    m.eval()

    cache_before, _ = snapshot_dynamic_caches(m)
    compiles_before = dynamo_compile_count()
    with torch.inference_mode(), eval_eager_guard(m):
        for H, W in [(384, 512), (512, 384), (320, 448), (400, 400)]:
            frames = torch.randn(1, 3, 3, H, W, device=device, dtype=torch.bfloat16)
            pm = torch.zeros(1, 1, H, W, device=device, dtype=torch.bfloat16)
            pm[:, :, H // 4 : H // 2, W // 4 : W // 2] = 1.0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m(frames, pm, return_aux=False)
            assert out["mask_logits"].shape == (1, 3, 1, H, W)
            assert torch.isfinite(out["mask_logits"]).all()
            assert torch.isfinite(out["occ_logits"]).all()

    cache_after, _ = snapshot_dynamic_caches(m)
    compiles_after = dynamo_compile_count()
    assert cache_after == cache_before, f"Dynamic cache grew: {cache_before} -> {cache_after}"
    assert compiles_after == compiles_before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_400m_deltatok_s7_mxfp8_bf16_cooldown_and_sprint_dense_cooldown_zero_recompiles() -> None:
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

    # 1. Full 400M DeltaTok-v5-Active + S7 + MXFP8 (48/32) -> BF16 cooldown (0 recompiles!)
    torch.cuda.empty_cache()
    gc.collect()
    bundle = build_arch_stack(
        "deltatok_v5_active_2048_l8",
        total_steps=40,
        batch_size=4,
        t_len=8,
        device=device,
        seed=42,
        use_s7_lossless=True,
    )
    assert bundle.fp8_conversion == {"converted": 48, "skipped": 32}
    assert bundle.opt_hyperparams["mlp_scale_mode"] == "mup_okls_anchored"
    assert bundle.opt_hyperparams["mlp_mup_d_ref"] == 2048

    b512 = _SynthBatch(512)
    bundle.model.train()
    for it in range(3):
        bundle.optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = bundle.model(b512.frames, b512.prompt_mask, return_aux=True)
            loss, extra_m = compute_arch_step_loss(
                bundle.criterion, out, b512, saliency_loss_weight=0.08, saliency_hard_bg_k=32
            )
        assert torch.isfinite(loss) and extra_m["sal_loss"] > 0.0
        loss.backward()
        if it == 0:
            missing = [n for n, p in bundle.raw_model.named_parameters() if p.requires_grad and p.grad is None]
            assert not missing, f"400M DeltaTok unused params: {missing}"
        bundle.zclip.clip(bundle.raw_model.parameters())
        bundle.optimizer.step_async() if hasattr(bundle.optimizer, "step_async") else bundle.optimizer.step()
    torch.cuda.synchronize(device)

    c_before = dynamo_compile_count()
    cd_info = set_cooldown_bf16(bundle.raw_model, enabled=False, optimizer=bundle.optimizer, flush_okls=True)
    assert cd_info["fp8_toggled"] == 48
    for _ in range(2):
        bundle.optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = bundle.model(b512.frames, b512.prompt_mask, return_aux=True)
            loss, _ = compute_arch_step_loss(
                bundle.criterion, out, b512, saliency_loss_weight=0.08, saliency_hard_bg_k=32
            )
        assert torch.isfinite(loss)
        loss.backward()
        bundle.zclip.clip(bundle.raw_model.parameters())
        bundle.optimizer.step_async() if hasattr(bundle.optimizer, "step_async") else bundle.optimizer.step()
    torch.cuda.synchronize(device)
    assert dynamo_compile_count() - c_before == 0, "DeltaTok BF16 cooldown triggered recompile!"

    del bundle
    torch.cuda.empty_cache()
    gc.collect()

    # 2. Full 400M SPRINT-VOS H-G-A-A-G-A-A-H: sparse -> 15% dense cooldown -> BF16 cooldown (0 recompiles!)
    sp_bundle = build_arch_stack(
        "corrgdn2_sprint_2h2g4a_2048_l8",
        total_steps=40,
        batch_size=4,
        t_len=8,
        device=device,
        seed=42,
        use_s7_lossless=True,
    )
    assert is_sprint_active(sp_bundle.raw_model)
    sp_bundle.model.train()
    for _ in range(2):
        sp_bundle.optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = sp_bundle.model(b512.frames, b512.prompt_mask, return_aux=True)
            loss, _ = compute_arch_step_loss(sp_bundle.criterion, out, b512)
        assert torch.isfinite(loss)
        loss.backward()
        sp_bundle.zclip.clip(sp_bundle.raw_model.parameters())
        sp_bundle.optimizer.step_async() if hasattr(sp_bundle.optimizer, "step_async") else sp_bundle.optimizer.step()
    torch.cuda.synchronize(device)

    c_sp = dynamo_compile_count()
    set_sprint_active(sp_bundle.raw_model, False)
    assert not is_sprint_active(sp_bundle.raw_model)
    set_cooldown_bf16(sp_bundle.raw_model, enabled=False, optimizer=sp_bundle.optimizer, flush_okls=True)
    for _ in range(2):
        sp_bundle.optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = sp_bundle.model(b512.frames, b512.prompt_mask, return_aux=True)
            loss, _ = compute_arch_step_loss(sp_bundle.criterion, out, b512)
        assert torch.isfinite(loss)
        loss.backward()
        sp_bundle.zclip.clip(sp_bundle.raw_model.parameters())
        sp_bundle.optimizer.step_async() if hasattr(sp_bundle.optimizer, "step_async") else sp_bundle.optimizer.step()
    torch.cuda.synchronize(device)
    assert dynamo_compile_count() - c_sp == 0, "SPRINT dense+BF16 cooldown triggered recompile!"

    del sp_bundle
    torch.cuda.empty_cache()
    gc.collect()


@pytest.mark.skipif(
    (not torch.cuda.is_available())
    or (not Path(DEFAULT_PRIMARY_VAL_MANIFEST).exists())
    or (not Path(DEFAULT_CUSTOM_VAL_MANIFEST).exists()),
    reason="CUDA + staged Dual-Val manifests required",
)
def test_dual_val_smoke_on_real_staged_manifests() -> None:
    device = torch.device("cuda")
    m = build_deltatok_v5_active_debug(
        d_model=128, d_hi=64, img_size=512, t_len=8, hyena_backend="triton", use_pointrend=True
    ).to(device)
    crit = VOSLoss(loss_version="v2")
    res = evaluate_full_dual_val(
        m,
        criterion=crit,
        val_batch_size=4,
        max_batches=1,
        device=device,
    )
    assert res["max_restore_diff"] == 0.0
    pri = res["weight_sets"]["live"]["primary"]
    cust = res["weight_sets"]["live"]["custom"]
    assert pri["cache_delta"] == 0 and pri["eval_recompiles"] == 0
    assert cust["cache_delta"] == 0 and cust["eval_recompiles"] == 0
    assert 0.0 <= pri["raw_JF"] <= 1.0
    assert 0.0 <= pri["hmm_bayes_best_JF"] <= 1.0
    assert 0.0 <= cust["raw_JF"] <= 1.0
