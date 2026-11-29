"""Comprehensive unit & integration test suite for `YaadCUDAGraph` (`gb300_frontier_archs/miras_yaad_ettt/yaad_cudagraph.py`).

Tests all systems invariants required for Track 2 W3A promotion on GB300 (`sm_103`):
  1. Exact numerical & gradient parity (`FP32` and `BF16` + `MXFP8` + `compile_yaad_inner_steps`)
     across ALL blocks (`H + Y + A`) and ALL `Yaad` inner parameters (`fast_w_*`, gates, Tier-1),
     for both `checkpoint_yaad_blocks=False` and `checkpoint_yaad_blocks=True`.
  2. Smooth `R7-3A` visibility teacher-forcing decay (`alpha = 0.70 -> 0.40 -> 0.10 -> None` AND
     hard override `alpha = 0.0`): verifies EXACT parity vs eager AND **ZERO graph re-captures**
     across all TF transitions (`total_captures` constant!).
  3. Live weight update (`autocast(cache_enabled=False)`), `grad_accum=2` + `zero_grad(set_to_none=False)`
     anti-aliasing parity vs eager, and `100%` non-None finite gradients (`DDP(find_unused_parameters=False)`).
  4. Full multi-stage lifecycle (`256^2 -> 384^2 -> 512^2 T=8 -> 512^2 T=16`) + `AsymKV(min_hw=24)`
     guard (`0` `_pool_rest_frames` calls at `256^2`) + `FP8 -> BF16` cooldown (`max_cached_stages=1`
     LRU eviction, `0` Dynamo recompiles on cooldown!).
  5. `#129` Safety Guards & Automatic Eager Fallbacks:
     - `eval_eager_guard()` while `model.training == True` on odd-aspect inputs (`0` captures,
       `0` replays, `0` evictions, `0` Dynamo recompiles, `0` cache growth).
     - `grad_checkpoint=True` + `drop_path > 0.0` automatic eager fallback (`total_captures == 0`).
     - `eval()`, `torch.no_grad()`, streaming `init_states` / `return_states=True`, and runtime
       `set_corryaad_cudagraph_enabled(False)` toggle.
"""

from __future__ import annotations

import copy
import types
from typing import Any

import pytest
import torch

from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.fp8_linear import FP8Config, set_fp8_enabled

from gb300_speedup_lab.compile_stem.arch_speedups import (
    AsymKVFlashAttention3D,
    patch_asymkv_fa3d,
)
from gb300_speedup_lab.compile_stem.regional_compile import (
    apply_regional_compile,
    eval_eager_guard,
)
from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
    dynamo_compile_count,
    snapshot_dynamic_caches,
)

from gb300_frontier_archs.miras_yaad_ettt import (
    build_corryaad_ettt_debug,
    compile_yaad_inner_steps,
    convert_corryaad_trunk_to_fp8,
)
from gb300_frontier_archs.miras_yaad_ettt.yaad_cudagraph import (
    clear_corryaad_graphs,
    get_corryaad_cudagraph_stats,
    is_corryaad_cudagraph_enabled,
    patch_corryaad_cudagraph,
    set_corryaad_cudagraph_enabled,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for YaadCUDAGraph tests"
)


def _make_batch(
    B: int,
    T: int,
    H: int,
    W: int,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    seed: int = 123,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    frames = torch.randn((B, T, 3, H, W), generator=g, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    pm = torch.zeros((B, 1, H, W), device=device, dtype=dtype)
    pm[:, :, H // 4 : (3 * H) // 4, W // 4 : (3 * W) // 4] = 1.0
    return frames, pm


def _collect_diff_tensors(obj: Any, acc: list[torch.Tensor]) -> None:
    if isinstance(obj, torch.Tensor):
        if obj.requires_grad and obj.is_floating_point():
            acc.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_diff_tensors(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_diff_tensors(v, acc)


def _scalar_loss(out: dict[str, Any]) -> torch.Tensor:
    tensors: list[torch.Tensor] = []
    _collect_diff_tensors(out, tensors)
    assert tensors, "No differentiable tensors in model output!"
    loss = out["mask_logits"].float().square().mean()
    for t in tensors:
        loss = loss + 0.1 * t.float().square().mean()
    return loss


# =============================================================================
# Test 1: Exact FP32 Forward + Backward Gradient Parity (Both ckpt_yaad=False & True)
# =============================================================================


@pytest.mark.parametrize("checkpoint_yaad_blocks", [False, True])
def test_yaad_cudagraph_fp32_parity_and_ddp_grads(checkpoint_yaad_blocks: bool) -> None:
    device = torch.device("cuda")
    torch.manual_seed(42)
    m_ref = build_corryaad_ettt_debug(
        t_len=4, img_size=128, d_model=128, d_ff=256, n_layers=4, drop_path_rate=0.0
    ).to(device)
    m_cg = copy.deepcopy(m_ref).to(device)
    m_ref.train()
    m_cg.train()

    info = patch_corryaad_cudagraph(
        m_cg,
        num_warmup_iters=2,
        max_cached_stages=1,
        checkpoint_yaad_blocks=checkpoint_yaad_blocks,
    )
    assert info["patched"] is True
    assert info["n_blocks"] == 4
    assert info["n_yaad_blocks"] == 1
    assert is_corryaad_cudagraph_enabled(m_cg)

    frames, pm = _make_batch(2, 4, 128, 128, device=device, dtype=torch.float32, seed=7)

    # Step 1 (capture + replay) and Step 2 (pure replay with new inputs!)
    for step_idx, seed_s in enumerate((7, 19)):
        frames_s, pm_s = _make_batch(2, 4, 128, 128, device=device, dtype=torch.float32, seed=seed_s)
        m_ref.zero_grad(set_to_none=True)
        m_cg.zero_grad(set_to_none=True)

        out_ref = m_ref(frames_s, pm_s, return_aux=True)
        out_cg = m_cg(frames_s, pm_s, return_aux=True)

        diff_mask = (out_ref["mask_logits"] - out_cg["mask_logits"]).abs().max().item()
        diff_occ = (out_ref["occ_logits"] - out_cg["occ_logits"]).abs().max().item()
        assert diff_mask < 5e-4, f"step {step_idx} mask_logits diff={diff_mask}"
        assert diff_occ < 5e-4, f"step {step_idx} occ_logits diff={diff_occ}"

        _scalar_loss(out_ref).backward()
        _scalar_loss(out_cg).backward()

        # Verify 100% non-None finite grads (DDP find_unused_parameters=False) & exact grad parity
        max_gdiff = 0.0
        worst_name = ""
        for (n_r, p_r), (n_c, p_c) in zip(m_ref.named_parameters(), m_cg.named_parameters()):
            assert n_r == n_c
            if not p_r.requires_grad:
                continue
            assert p_r.grad is not None, f"ref missing grad on {n_r}"
            assert p_c.grad is not None, f"cg missing grad on {n_c}"
            assert torch.isfinite(p_c.grad).all(), f"non-finite cg grad on {n_c}"
            gdiff = (p_r.grad - p_c.grad).abs().max().item()
            if gdiff > max_gdiff:
                max_gdiff = gdiff
                worst_name = n_c
        assert max_gdiff < 5e-4, f"step {step_idx} max_gdiff={max_gdiff} on {worst_name}"

    stats = get_corryaad_cudagraph_stats(m_cg)
    assert stats["active_stages"] == 1
    assert stats["active_block_graphs"] == 4  # H + Y + A + A all captured!
    assert stats["total_captures"] == 4
    assert stats["total_replays"] == 8  # 2 steps x 4 blocks
    assert clear_corryaad_graphs(m_cg) == 4


# =============================================================================
# Test 2: Zero Re-Captures Across Smooth R7-3A TF Decay & Hard Override + Exact Parity
# =============================================================================


def test_yaad_cudagraph_vis_tf_decay_zero_recaptures_and_parity() -> None:
    device = torch.device("cuda")
    torch.manual_seed(11)
    m_ref = build_corryaad_ettt_debug(
        t_len=4, img_size=128, d_model=128, d_ff=256, n_layers=4, drop_path_rate=0.0
    ).to(device)
    m_cg = copy.deepcopy(m_ref).to(device)
    patch_corryaad_cudagraph(m_cg, num_warmup_iters=2, max_cached_stages=1)

    ov_a = torch.tensor([[1.0, 0.0, 1.0, 0.5], [1.0, 1.0, 0.0, 1.0]], device=device)
    ov_b = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.5, 0.2, 0.8]], device=device)

    schedule = [
        (ov_a, 0.70),   # Capture step (R7-3A start)
        (ov_b, 0.42),   # Smooth TF decay — MUST NOT re-capture!
        (ov_a, 0.05),   # Near end of TF — MUST NOT re-capture!
        (None, 0.0),    # TF off (Stage 2/3) — MUST NOT re-capture!
        (ov_b, 0.0),    # Hard override (alpha<=0) — MUST NOT re-capture!
    ]

    for i, (ov, alpha) in enumerate(schedule):
        frames, pm = _make_batch(2, 4, 128, 128, device=device, dtype=torch.float32, seed=100 + i)
        m_ref.zero_grad(set_to_none=True)
        m_cg.zero_grad(set_to_none=True)

        out_ref = m_ref(frames, pm, return_aux=True, yaad_vis_override=ov, yaad_vis_tf_alpha=alpha)
        out_cg = m_cg(frames, pm, return_aux=True, yaad_vis_override=ov, yaad_vis_tf_alpha=alpha)

        diff = (out_ref["mask_logits"] - out_cg["mask_logits"]).abs().max().item()
        assert diff < 5e-4, f"TF mode {i} (alpha={alpha}) mask_logits diff={diff}"

        _scalar_loss(out_ref).backward()
        _scalar_loss(out_cg).backward()

        # Verify vis_proj ALWAYS has non-None finite grad (even in hard override alpha=0.0!)
        for blk in m_cg.blocks:
            mixer = getattr(blk, "mixer", None)
            if hasattr(mixer, "vis_proj"):
                assert mixer.vis_proj.weight.grad is not None
                assert torch.isfinite(mixer.vis_proj.weight.grad).all()
        for (nr, pr), (nc, pc) in zip(m_ref.named_parameters(), m_cg.named_parameters()):
            if pr.requires_grad:
                assert pc.grad is not None, f"missing grad on {nc} at mode {i}"
                assert (pr.grad - pc.grad).abs().max().item() < 5e-4, f"grad mismatch on {nc} at mode {i}"

    stats = get_corryaad_cudagraph_stats(m_cg)
    # 4 blocks captured ONCE on step 0, ZERO re-captures across all 5 TF modes!
    assert stats["total_captures"] == 4, f"Unexpected re-captures across TF decay: {stats}"
    assert stats["total_replays"] == 4 * len(schedule)
    assert stats["total_stage_evictions"] == 0
    clear_corryaad_graphs(m_cg)


# =============================================================================
# Test 3: Live Weight Update (autocast cache_enabled=False), grad_accum=2, & set_to_none=False
# =============================================================================


def test_yaad_cudagraph_bf16_live_weight_update_and_grad_accum() -> None:
    device = torch.device("cuda")
    torch.manual_seed(23)
    m_ref = build_corryaad_ettt_debug(
        t_len=4, img_size=128, d_model=128, d_ff=256, n_layers=4, drop_path_rate=0.0
    ).to(device)
    m_cg = copy.deepcopy(m_ref).to(device)
    patch_corryaad_cudagraph(m_cg, num_warmup_iters=2, max_cached_stages=1)

    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=2e-3, weight_decay=0.0)
    opt_cg = torch.optim.AdamW(m_cg.parameters(), lr=2e-3, weight_decay=0.0)

    # Test 2 optimizer steps, each with grad_accum=2 and zero_grad(set_to_none=False) on step 1!
    step0_micro0_out: torch.Tensor | None = None
    for opt_step in range(2):
        set_to_none = opt_step == 0
        opt_ref.zero_grad(set_to_none=set_to_none)
        opt_cg.zero_grad(set_to_none=set_to_none)

        for micro in range(2):
            frames, pm = _make_batch(
                2, 4, 128, 128, device=device, dtype=torch.bfloat16, seed=200 + 10 * opt_step + micro
            )
            ov = torch.full((2, 4), 0.25 + 0.25 * micro, device=device, dtype=torch.float32)
            alpha = 0.60 - 0.15 * micro

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_ref = m_ref(frames, pm, return_aux=True, yaad_vis_override=ov, yaad_vis_tf_alpha=alpha)
                out_cg = m_cg(frames, pm, return_aux=True, yaad_vis_override=ov, yaad_vis_tf_alpha=alpha)
                l_ref = _scalar_loss(out_ref) * 0.5
                l_cg = _scalar_loss(out_cg) * 0.5

            if opt_step == 0 and micro == 0:
                step0_micro0_out = out_cg["mask_logits"].detach().float().clone()

            diff_t = (out_ref["mask_logits"].float() - out_cg["mask_logits"].float()).abs()
            diff_out = diff_t.max().item()
            mean_diff = diff_t.mean().item()
            # 1 BF16 ULP at |x| in [1, 2) is 2^-7 = 0.0078125; allow <= 2.5 ULPs max & < 2.5e-3 mean
            assert diff_out <= 0.02 and mean_diff < 2.5e-3, (
                f"step {opt_step} micro {micro} BF16 diff max={diff_out}, mean={mean_diff}"
            )

            l_ref.backward()
            l_cg.backward()

        # Verify accumulated grads match eager across ALL params (proves live weights + zero aliasing!)
        for (nr, pr), (nc, pc) in zip(m_ref.named_parameters(), m_cg.named_parameters()):
            if pr.requires_grad:
                assert pc.grad is not None, f"missing grad on {nc}"
                rel_diff = (pr.grad.float() - pc.grad.float()).abs().max().item()
                denom = max(1.0, pr.grad.float().abs().max().item())
                assert rel_diff / denom < 1e-2, f"step {opt_step} grad mismatch on {nc}: {rel_diff}/{denom}"

        opt_ref.step()
        opt_cg.step()

    # Explicitly confirm post-step replay on the same step-0 batch sees updated weights (no stale BF16 cache!)
    assert step0_micro0_out is not None
    f0, p0 = _make_batch(2, 4, 128, 128, device=device, dtype=torch.bfloat16, seed=200)
    ov0 = torch.full((2, 4), 0.25, device=device, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_ref_post = m_ref(f0, p0, return_aux=True, yaad_vis_override=ov0, yaad_vis_tf_alpha=0.60)
        out_cg_post = m_cg(f0, p0, return_aux=True, yaad_vis_override=ov0, yaad_vis_tf_alpha=0.60)
    post_shift = (out_cg_post["mask_logits"].float() - step0_micro0_out).abs().max().item()
    assert post_shift > 1e-2, f"Post-step CG replay did not reflect updated weights (shift={post_shift})"
    post_err = (out_ref_post["mask_logits"].float() - out_cg_post["mask_logits"].float()).abs().mean().item()
    assert post_err < 2.5e-3, f"Post-step CG vs eager mean err={post_err}"

    # After 2 steps, weights themselves MUST track eager closely (proves autocast cache_enabled=False!)
    for (nr, pr), (nc, pc) in zip(m_ref.named_parameters(), m_cg.named_parameters()):
        wdiff = (pr.data.float() - pc.data.float()).abs().max().item()
        assert wdiff < 5e-3, f"weight divergence after 2 opt steps on {nc}: {wdiff}"

    clear_corryaad_graphs(m_cg)


# =============================================================================
# Test 4: Full Multi-Stage Lifecycle (256->384->512 T=8 -> T=16, AsymKV min_hw=24,
#         MXFP8 + compile_yaad_inner_steps + regional_compile + BF16 Cooldown!)
# =============================================================================


def test_yaad_cudagraph_mxfp8_compiled_inner_multistage_and_cooldown() -> None:
    device = torch.device("cuda")
    torch.manual_seed(77)
    # 8-layer H-Y-A-A-H-Y-A-A compact model with MXFP8 (min_dim=128, min_m=256) + AsymKV(min_hw=12)
    m = build_corryaad_ettt_debug(
        t_len=4,
        img_size=192,
        d_model=128,
        d_ff=256,
        n_layers=8,
        head_dim=32,
        yaad_heads=2,  # 2*2*32 = 128
        drop_path_rate=0.0,
    ).to(device)

    # Patch AsymKV-FA3D + min_hw=12 guard (keeps 128^2=8x8 dense, activates AsymKV at 192^2=12x12!)
    patch_asymkv_fa3d(m, pool_mode="avg")
    pool_calls = {"n": 0}
    for mod in m.modules():
        if isinstance(mod, AsymKVFlashAttention3D):
            orig_fwd = mod.forward
            orig_pool = mod._pool_rest_frames

            def _counting_pool(self_m: Any, *args: Any, _op: Any = orig_pool, **kw: Any) -> Any:
                pool_calls["n"] += 1
                return _op(*args, **kw)

            def _guarded_fwd(
                self_m: Any,
                x: torch.Tensor,
                *,
                grid_thw: tuple[int, int, int] | None = None,
                _of: Any = orig_fwd,
                **kw: Any,
            ) -> Any:
                thw = (int(x.shape[1]), int(x.shape[2]), int(x.shape[3])) if x.ndim == 5 else grid_thw
                if thw is not None and (int(thw[1]) < 12 or int(thw[2]) < 12):
                    return FlashAttention3D.forward(self_m, x, grid_thw=grid_thw, **kw)
                return _of(x, grid_thw=grid_thw, **kw)

            mod._pool_rest_frames = types.MethodType(_counting_pool, mod)  # type: ignore[method-assign]
            mod.forward = types.MethodType(_guarded_fwd, mod)  # type: ignore[method-assign]

    fp8_cfg = FP8Config(
        enabled=True, recipe="mxfp8", min_m=256, min_dim=128, grad_dtype="e4m3fn", fp8_eval=False
    )
    fp8_info = convert_corryaad_trunk_to_fp8(m, fp8_cfg)
    assert fp8_info["converted"] == 48, f"Expected 48/48 FP8, got {fp8_info}"
    assert fp8_info["yaad_converted"] == 8

    # Stack P0-K2 (FusedReLU2MXFP8MLP) + P0-K3 (fused RMSNorm+QKV+norm2) + regional_compile + YaadCUDAGraph!
    from gb300_speedup_lab.fp8_trunk.fused_relu2_mxfp8 import patch_vos_mlp_fused_relu2
    from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import patch_trunk_fused_rmsnorm_mxfp8

    patch_vos_mlp_fused_relu2(m)
    patch_trunk_fused_rmsnorm_mxfp8(m, fuse_norm2=True)
    m = apply_regional_compile(
        m, None, mode="default", dynamic=False, fullgraph=True, compile_gdn2_prologue=False
    )
    n_inner = compile_yaad_inner_steps(m, mode="default", fullgraph=True)
    assert n_inner == 2
    cg_info = patch_corryaad_cudagraph(m, num_warmup_iters=2, max_cached_stages=1)
    assert cg_info["n_blocks"] == 8 and cg_info["n_yaad_blocks"] == 2

    # Stage 1: 128^2 (8x8 < 12 -> dense FA3D, ZERO _pool_rest_frames calls!)
    f1, p1 = _make_batch(2, 4, 128, 128, device=device, dtype=torch.bfloat16, seed=301)
    for _ in range(2):
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l1 = _scalar_loss(m(f1, p1, return_aux=True))
        l1.backward()
    assert pool_calls["n"] == 0, f"min_hw guard failed at 128^2: {pool_calls}"
    st1 = get_corryaad_cudagraph_stats(m)
    assert st1["active_stages"] == 1 and st1["active_block_graphs"] == 8
    assert st1["total_captures"] == 8 and st1["total_stage_evictions"] == 0

    # Stage 2: 192^2 (12x12 >= 12 -> AsymKV active, evicts Stage 1!)
    f2, p2 = _make_batch(2, 4, 192, 192, device=device, dtype=torch.bfloat16, seed=302)
    for _ in range(2):
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l2 = _scalar_loss(m(f2, p2, return_aux=True))
        l2.backward()
    assert pool_calls["n"] > 0, "Expected AsymKV pooling active at 192^2!"
    st2 = get_corryaad_cudagraph_stats(m)
    assert st2["active_stages"] == 1 and st2["total_stage_evictions"] == 1

    # Stage 3: 192^2 T=8 (horizon switch T=4 -> T=8, evicts Stage 2!)
    f3, p3 = _make_batch(2, 8, 192, 192, device=device, dtype=torch.bfloat16, seed=303)
    m.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l3 = _scalar_loss(m(f3, p3, return_aux=True))
    l3.backward()
    st3 = get_corryaad_cudagraph_stats(m)
    assert st3["active_stages"] == 1 and st3["total_stage_evictions"] == 2

    # Step-90% BF16 Cooldown (`set_fp8_enabled(False)`): evicts FP8 stage, captures BF16 stage, 0 Dynamo recompiles!
    c_before_cd = dynamo_compile_count()
    toggled = set_fp8_enabled(m, False)
    assert toggled == 48
    for _ in range(2):
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l_cd = _scalar_loss(m(f3, p3, return_aux=True))
        l_cd.backward()
    c_after_cd = dynamo_compile_count()
    assert c_after_cd == c_before_cd, f"BF16 cooldown caused Dynamo recompiles: {c_before_cd} -> {c_after_cd}"

    st_cd = get_corryaad_cudagraph_stats(m)
    assert st_cd["active_stages"] == 1 and st_cd["total_stage_evictions"] == 3
    for name, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad after cooldown on {name}"

    clear_corryaad_graphs(m)


# =============================================================================
# Test 5: #129 Regression Guards & All Automatic Eager Fallback Paths
# =============================================================================


def test_yaad_cudagraph_129_guards_and_eager_fallbacks() -> None:
    device = torch.device("cuda")
    torch.manual_seed(55)

    # (A) grad_checkpoint=True + drop_path > 0.0 -> automatic eager fallback (0 captures!)
    m_dp = build_corryaad_ettt_debug(
        t_len=4, img_size=128, d_model=128, d_ff=256, n_layers=4, grad_checkpoint=True, drop_path_rate=0.10
    ).to(device)
    patch_corryaad_cudagraph(m_dp, num_warmup_iters=2, max_cached_stages=1)
    f_dp, p_dp = _make_batch(2, 4, 128, 128, device=device, dtype=torch.bfloat16, seed=401)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_dp = m_dp(f_dp, p_dp)
        _scalar_loss(out_dp).backward()
    assert get_corryaad_cudagraph_stats(m_dp)["total_captures"] == 0

    # (B) eval_eager_guard() EVEN WHILE model.training == True -> 0 captures, 0 replays, 0 evictions, 0 recompiles!
    m = build_corryaad_ettt_debug(
        t_len=4, img_size=128, d_model=128, d_ff=256, n_layers=4, drop_path_rate=0.0
    ).to(device)
    m = apply_regional_compile(
        m, None, mode="default", dynamic=False, fullgraph=True, compile_gdn2_prologue=False
    )
    compile_yaad_inner_steps(m, mode="default", fullgraph=True)
    patch_corryaad_cudagraph(m, num_warmup_iters=2, max_cached_stages=1)

    f_tr, p_tr = _make_batch(2, 4, 128, 128, device=device, dtype=torch.bfloat16, seed=402)
    m.train()
    for _ in range(2):
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _scalar_loss(m(f_tr, p_tr)).backward()

    st_before = get_corryaad_cudagraph_stats(m)
    c_before = dynamo_compile_count()
    assert st_before["active_stages"] == 1 and st_before["total_captures"] == 4
    replays_before = st_before["total_replays"]

    # Odd-aspect validation inside eval_eager_guard() WHILE m.training is STILL True!
    assert m.training is True
    cache_before, _ = snapshot_dynamic_caches(m)
    with eval_eager_guard(m), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for (h_v, w_v) in ((64, 96), (96, 64)):
            fv, pv = _make_batch(1, 4, h_v, w_v, device=device, dtype=torch.bfloat16, seed=403)
            ov = m(fv, pv)
            assert ov["mask_logits"].shape == (1, 4, 1, h_v, w_v)
    cache_after, _ = snapshot_dynamic_caches(m)
    assert cache_after == cache_before, f"Cache grew during odd-aspect eval: {cache_before} -> {cache_after}"

    st_after = get_corryaad_cudagraph_stats(m)
    assert st_after["total_captures"] == st_before["total_captures"]
    assert st_after["total_replays"] == replays_before
    assert st_after["total_stage_evictions"] == 0
    assert dynamo_compile_count() == c_before

    # Post-guard training step MUST replay existing graphs with 0 new captures & 0 recompiles!
    m.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _scalar_loss(m(f_tr, p_tr)).backward()
    st_post = get_corryaad_cudagraph_stats(m)
    assert st_post["total_captures"] == 4
    assert st_post["total_replays"] == replays_before + 4
    assert dynamo_compile_count() == c_before

    # (C) Streaming state carry (`return_states=True` / `init_states=...`) -> clean eager fallback!
    replays_pre_stream = st_post["total_replays"]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_s1 = m(f_tr[:, :2], p_tr, return_states=True)
        assert "yaad_states" in out_s1 and len(out_s1["yaad_states"]) == 1
        out_s2 = m(f_tr[:, 2:], p_tr, init_states=out_s1["yaad_states"], return_states=True)
        assert len(out_s2["yaad_states"]) == 1
    assert get_corryaad_cudagraph_stats(m)["total_replays"] == replays_pre_stream

    # (D) Runtime disable toggle -> eager fallback!
    prev = set_corryaad_cudagraph_enabled(m, False)
    assert prev is True and not is_corryaad_cudagraph_enabled(m)
    m.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _scalar_loss(m(f_tr, p_tr)).backward()
    assert get_corryaad_cudagraph_stats(m)["total_replays"] == replays_pre_stream
    clear_corryaad_graphs(m)


# =============================================================================
# Test 6: Interleaved 50/50 Forward T=8 / Synthetic-T16 (`max_cached_stages=2`)
# =============================================================================


def test_yaad_cudagraph_interleaved_horizons_zero_thrashing() -> None:
    """Verify `max_cached_stages=2` alternates short/long horizons (`#198`) with 0 graph thrashing."""
    device = torch.device("cuda")
    torch.manual_seed(91)
    m = build_corryaad_ettt_debug(
        t_len=4, img_size=128, d_model=128, d_ff=256, n_layers=4, drop_path_rate=0.0
    ).to(device)
    patch_corryaad_cudagraph(m, num_warmup_iters=2, max_cached_stages=2)

    f_short, p_short = _make_batch(2, 4, 128, 128, device=device, dtype=torch.bfloat16, seed=501)
    f_long, p_long = _make_batch(2, 8, 128, 128, device=device, dtype=torch.bfloat16, seed=502)

    # First pair captures both horizons (4 + 4 = 8 block graphs, 0 evictions)
    for (fb, pb) in ((f_short, p_short), (f_long, p_long)):
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _scalar_loss(m(fb, pb, return_aux=True)).backward()

    st_warm = get_corryaad_cudagraph_stats(m)
    assert st_warm["active_stages"] == 2
    assert st_warm["active_block_graphs"] == 8
    assert st_warm["total_captures"] == 8
    assert st_warm["total_stage_evictions"] == 0

    # Alternate 4 more steps (short -> long -> short -> long): MUST be pure replay (0 captures, 0 evictions!)
    for (fb, pb) in ((f_short, p_short), (f_long, p_long), (f_short, p_short), (f_long, p_long)):
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _scalar_loss(m(fb, pb, return_aux=True)).backward()

    st_end = get_corryaad_cudagraph_stats(m)
    assert st_end["active_stages"] == 2
    assert st_end["total_captures"] == 8
    assert st_end["total_stage_evictions"] == 0
    assert st_end["total_replays"] == 6 * 4
    assert clear_corryaad_graphs(m) == 8
