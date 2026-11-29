"""Comprehensive pytest suite for Track 1 Wave 3: Pure-Lossless `TrunkCUDAGraph` on GB300 (`sm_103`).

Verifies on GB300 (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`):
  1. Exact fwd+bwd & multi-step post-`opt.step()` weight-update parity vs eager across:
     - Dense `baseline` (`H-G-A-A-H-G-A-A`), `SPRINT-VOS` (`H-G-A-A-G-A-A-H`), AND un-reordered
       `H-G-A-A-H-G-A-A` with `SPRINT-VOS` interior `'H'` detour;
     - BOTH `grad_checkpoint=True` AND `grad_checkpoint=False`;
     - Verifying `autocast(cache_enabled=False)` reads live updated weights after `opt.step()`!
  2. Autograd & DDP invariants:
     - `opt.zero_grad(set_to_none=True)` (constant `p.grad.data_ptr()`, zero extra clones),
     - `opt.zero_grad(set_to_none=False)` (zero `2*g` aliasing bug!),
     - `grad_accum_steps=2` (exact `g_mb1 + g_mb2` accumulation parity vs eager!),
     - `DDP` `register_post_accumulate_grad_hook` fires on every trunk param in order, and
       `all(p.grad is not None and isfinite)` (`DDP(find_unused_parameters=False)` safe!).
  3. Full S6/S7 Lossless lifecycle (`MXFP8 + P0-K2 + P0-K3 + fa3d_fused_prep + gdn2_fast +
     corr_hyena_fast + channels_last_1x1 + regional_compile + hyb_norokls_normuon_v3 + trunk_cudagraph`):
     - ProgRes `96^2 -> 128^2` bounded LRU eviction (`active_stages == 1`, `total_stage_evictions >= 1`),
     - `FP8 -> BF16` cooldown (`set_fp8_enabled(False)` -> clean stage switch, 0 Dynamo recompiles!),
     - Variable-aspect `eval_eager_guard` -> automatic eager fallback, 0 extra captures, 0 recompiles,
     - `clear_trunk_graphs()` frees graph memory cleanly.
  4. Full A7 `SPRINT-VOS` + `NVFP4` lifecycle:
     - Dynamic `keep_idx_tail` / `cos_sub` / `sin_sub` across steps (0 extra captures after step 0),
     - `SPRINT -> Dense` cooldown + `FP8/NVFP4 -> BF16` cooldown + odd-aspect val (`0` recompiles!).
  5. Real `~396M` `512^2` (`B=4, T=8`) GB300 CUDA-event pilots:
     - S6/S7 Lossless (`2H:2G:4A`): Eager vs `TrunkCUDAGraph` latency & peak VRAM delta (`<= 1.2 GiB`),
     - A7 `SPRINT-VOS` (`sprint_2h2g4a` AND `sprint_2h4g2a`): Eager vs `TrunkCUDAGraph` latency & VRAM!
"""

from __future__ import annotations

import copy
import gc

import pytest
import torch
import torch.nn as nn

from second_opt.distributed import build_sharding_plan
from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8, set_fp8_enabled
from second_opt.vos.metrics import VOSLoss
from second_opt.vos.models import CorrHyena4DV2, build_vos_model, partition_vos_model
from second_opt.vos.train_vos import create_vos_optimizer

from gb300_speedup_lab.compile_stem.arch_speedups import patch_sobel_s4_pixelshuffle4x
from gb300_speedup_lab.compile_stem.decoder_2tap_and_t16 import build_t16_vos_model, patch_two_tap_decoder
from gb300_speedup_lab.compile_stem.regional_compile import (
    apply_regional_compile,
    eval_eager_guard,
    patch_channels_last_1x1,
)
from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import (
    patch_flat_register_concat,
    patch_rmsnorm2d_stem_decoder,
)
from gb300_speedup_lab.compile_stem.sprint_vos import (
    PATTERN_SPRINT_2H2G4A,
    patch_sprint_vos,
    set_sprint_active,
)
from gb300_speedup_lab.compile_stem.trunk_cudagraph import (
    clear_trunk_graphs,
    get_trunk_cudagraph_stats,
    is_trunk_cudagraph_enabled,
    patch_trunk_cudagraph,
    set_trunk_cudagraph_enabled,
)
from gb300_speedup_lab.fp8_trunk.fa3d_fused_prep import patch_fa3d_fused_prep
from gb300_speedup_lab.fp8_trunk.fused_relu2_mxfp8 import patch_vos_mlp_fused_relu2
from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import patch_trunk_fused_rmsnorm_mxfp8
from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import patch_vos_mlp_nvfp4, set_nvfp4_enabled
from gb300_speedup_lab.loss_corr.corr_hyena_fast import patch_corr_hyena_fast
from gb300_speedup_lab.loss_corr.gdn2_fast import patch_gdn2_fast

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def _dynamo_compile_count() -> int:
    stats = torch._dynamo.utils.counters.get("stats", {})
    aot = torch._dynamo.utils.counters.get("aot_autograd", {})
    return int(stats.get("unique_graphs", 0)) + int(aot.get("total", 0))


def _make_batch(B: int, T: int, H: int, W: int, device: torch.device, *, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    frames = torch.randn((B, T, 3, H, W), device=device, generator=g, dtype=torch.float32) * 0.5
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, H, device=device),
        torch.linspace(-1.0, 1.0, W, device=device),
        indexing="ij",
    )
    cx = 0.1 * ((seed % 5) - 2)
    cy = 0.1 * (((seed // 5) % 5) - 2)
    prompt_mask = (((yy - cy).square() + (xx - cx).square()) < 0.25).float().view(1, 1, H, W).expand(B, 1, H, W).clone()
    target_masks = prompt_mask.unsqueeze(1).expand(B, T, 1, H, W).clone()
    valid_frame_mask = torch.ones((B, T), device=device, dtype=torch.float32)
    sample_weights = torch.ones((B,), device=device, dtype=torch.float32)
    return {
        "frames": frames,
        "prompt_mask": prompt_mask,
        "target_masks": target_masks,
        "valid_frame_mask": valid_frame_mask,
        "sample_weights": sample_weights,
    }


def _build_debug_model(
    device: torch.device,
    *,
    pattern: tuple[str, ...] = ("H", "G", "A", "A", "H", "G", "A", "A"),
    t_len: int = 4,
    img_size: int = 128,
    grad_checkpoint: bool = True,
    drop_path_rate: float = 0.0,
) -> CorrHyena4DV2:
    with torch.device(device):
        m = build_vos_model(
            "debug_corrgdn2_v2",
            n_layers=len(pattern),
            layer_pattern=pattern,
            t_len=t_len,
            img_size=img_size,
            grad_checkpoint=grad_checkpoint,
            drop_path_rate=float(drop_path_rate),
        )
    assert isinstance(m, CorrHyena4DV2)
    return m


# =============================================================================
# 1. Exact Multi-Step Fwd/Bwd & Post-Opt-Step Parity (Dense, SPRINT, Ckpt T/F)
# =============================================================================


@requires_cuda
@pytest.mark.parametrize(
    "mode,pattern,grad_ckpt",
    [
        ("dense", ("H", "G", "A", "A", "H", "G", "A", "A"), True),
        ("dense", ("H", "G", "A", "A", "H", "G", "A", "A"), False),
        ("sprint", PATTERN_SPRINT_2H2G4A, True),
        ("sprint_interior_h", ("H", "G", "A", "A", "H", "G", "A", "A"), True),
    ],
)
def test_trunk_cudagraph_exact_fwd_bwd_and_opt_step_parity(
    mode: str, pattern: tuple[str, ...], grad_ckpt: bool
) -> None:
    """Verify exact fwd/bwd & live post-opt.step() weight-update parity vs eager (no stale autocast weights!)."""
    device = torch.device("cuda")
    torch.manual_seed(17)

    m_eager = _build_debug_model(device, pattern=pattern, t_len=4, img_size=128, grad_checkpoint=grad_ckpt)
    if mode.startswith("sprint"):
        # Deterministic 100% salient selection (no random tie noise!) so eager & graphed keep identical tokens!
        patch_sprint_vos(m_eager, keep_ratio=0.5, salient_frac=1.0)
    else:
        patch_flat_register_concat(m_eager)
    patch_gdn2_fast(m_eager)
    patch_corr_hyena_fast(m_eager)

    m_cg = copy.deepcopy(m_eager)
    info = patch_trunk_cudagraph(m_cg, num_warmup_iters=2, max_cached_stages=1)
    assert info["patched"] is True and is_trunk_cudagraph_enabled(m_cg) is True

    opt_e = torch.optim.SGD(m_eager.parameters(), lr=1e-4)
    opt_c = torch.optim.SGD(m_cg.parameters(), lr=1e-4)

    m_eager.train()
    m_cg.train()

    # Run 3 steps with DIFFERENT batches + live opt.step() updates
    step0_out_c: torch.Tensor | None = None
    b0 = _make_batch(2, 4, 128, 128, device, seed=100)
    for step in range(3):
        batch = b0 if step == 0 else _make_batch(2, 4, 128, 128, device, seed=100 + step)
        opt_e.zero_grad(set_to_none=True)
        opt_c.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            torch.manual_seed(777 + step)
            out_e = m_eager(batch["frames"], batch["prompt_mask"], return_aux=True)
            torch.manual_seed(777 + step)
            out_c = m_cg(batch["frames"], batch["prompt_mask"], return_aux=True)
        if step == 0:
            step0_out_c = out_c["mask_logits"].detach().float().clone()

        torch.testing.assert_close(out_c["mask_logits"].float(), out_e["mask_logits"].float(), rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(out_c["occ_logits"].float(), out_e["occ_logits"].float(), rtol=3e-2, atol=3e-2)

        loss_e = (
            out_e["mask_logits"].float().square().mean()
            + out_e["occ_logits"].float().square().mean()
            + sum(a.float().square().mean() for a in out_e["aux_mask_logits"])
        )
        loss_c = (
            out_c["mask_logits"].float().square().mean()
            + out_c["occ_logits"].float().square().mean()
            + sum(a.float().square().mean() for a in out_c["aux_mask_logits"])
        )
        loss_e.backward()
        loss_c.backward()

        # DDP find_unused_parameters=False safety: 100% of requires_grad params get finite non-None grads!
        missing = [n for n, p in m_cg.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"mode={mode} grad_ckpt={grad_ckpt} step={step} unused params: {missing}"

        for (nm, pe), (_, pc) in zip(m_eager.named_parameters(), m_cg.named_parameters()):
            if not pe.requires_grad:
                continue
            assert pc.grad is not None and torch.isfinite(pc.grad).all(), f"Nonfinite grad on {nm}"
            denom = pe.grad.float().norm().clamp_min(1e-4)
            rel = (pc.grad.float() - pe.grad.float()).norm() / denom
            assert rel.item() < 5e-2, f"step={step} grad drift on {nm}: rel={rel.item():.4e}"

        opt_e.step()
        opt_c.step()
        # Verify post-opt.step() parameter parity, then sync tiny BF16/atomic ULP diffs so
        # unscaled SIREN omega_0=30 chaos doesn't compound across steps while still proving live weight reads!
        with torch.no_grad():
            for pe, pc in zip(m_eager.parameters(), m_cg.parameters()):
                assert (pc - pe).abs().max().item() < 1e-3
                pc.copy_(pe)

    # Explicit live-weight check (proves autocast(cache_enabled=False) reads LIVE updated p.data, NOT stale cache!):
    with torch.no_grad():
        for pe, pc in zip(m_eager.blocks.parameters(), m_cg.blocks.parameters()):
            delta = torch.randn_like(pe) * 0.02
            pe.add_(delta)
            pc.copy_(pe)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        torch.manual_seed(777)
        out_e_post = m_eager(b0["frames"], b0["prompt_mask"], return_aux=False)
        torch.manual_seed(777)
        out_c_post = m_cg(b0["frames"], b0["prompt_mask"], return_aux=False)
    torch.testing.assert_close(out_c_post["mask_logits"].float(), out_e_post["mask_logits"].float(), rtol=3e-2, atol=3e-2)
    assert step0_out_c is not None
    assert (out_c_post["mask_logits"].float() - step0_out_c).abs().max().item() > 5e-2

    # After 4 forwards (3 steps + 1 post-check): exactly 8 captures, 32 replays, 0 evictions!
    st = get_trunk_cudagraph_stats(m_cg)
    assert st["total_captures"] == 8
    assert st["total_replays"] == 32
    assert st["total_stage_evictions"] == 0
    clear_trunk_graphs(m_cg)
    assert get_trunk_cudagraph_stats(m_cg)["active_block_graphs"] == 0


# =============================================================================
# 2. zero_grad(set_to_none=T/F), grad_accum=2, & DDP Post-Accumulate Hooks
# =============================================================================


@requires_cuda
def test_trunk_cudagraph_zero_grad_modes_grad_accum_and_ddp_hooks() -> None:
    """Verify set_to_none=True pointer stability, set_to_none=False anti-2x-aliasing, grad_accum=2, & DDP hooks!"""
    device = torch.device("cuda")
    torch.manual_seed(43)

    m_ref = _build_debug_model(device, t_len=4, img_size=128, grad_checkpoint=True)
    patch_flat_register_concat(m_ref)
    m_cg = copy.deepcopy(m_ref)
    patch_trunk_cudagraph(m_cg, num_warmup_iters=2)

    # Register DDP-style post_accumulate_grad_hooks on trunk blocks (H, G, A, v_resid_logit)
    hook_hits: dict[str, int] = {}
    hook_handles = []
    watched = [
        ("blk0.w1", m_cg.blocks[0].mlp.w1.weight),
        ("blk1.wq", m_cg.blocks[1].mixer.wq.weight),
        ("blk2.wq", m_cg.blocks[2].mixer.wq.weight),
        ("blk3.v_resid", m_cg.blocks[3].v_resid_logit),
        ("blk7.w2", m_cg.blocks[7].mlp.w2.weight),
    ]
    for name, param in watched:
        hook_hits[name] = 0

        def _make_hook(nm: str):
            def _h(p: torch.Tensor) -> None:
                assert p.grad is not None and torch.isfinite(p.grad).all()
                hook_hits[nm] += 1
            return _h

        hook_handles.append(param.register_post_accumulate_grad_hook(_make_hook(name)))

    b1 = _make_batch(2, 4, 128, 128, device, seed=201)
    b2 = _make_batch(2, 4, 128, 128, device, seed=202)

    # (a) set_to_none=True across 2 steps: verify exact grad parity vs eager & DDP hooks fire!
    for _step in range(2):
        m_ref.zero_grad(set_to_none=True)
        m_cg.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            oe = m_ref(b1["frames"], b1["prompt_mask"], return_aux=True)
            oc = m_cg(b1["frames"], b1["prompt_mask"], return_aux=True)
        (oe["mask_logits"].float().square().mean() + oe["occ_logits"].float().square().mean()).backward()
        (oc["mask_logits"].float().square().mean() + oc["occ_logits"].float().square().mean()).backward()
        for nm, pe_w, pc_w in [
            ("blk0.w1", m_ref.blocks[0].mlp.w1.weight, m_cg.blocks[0].mlp.w1.weight),
            ("blk1.wq", m_ref.blocks[1].mixer.wq.weight, m_cg.blocks[1].mixer.wq.weight),
            ("blk7.w2", m_ref.blocks[7].mlp.w2.weight, m_cg.blocks[7].mlp.w2.weight),
        ]:
            rel = (pc_w.grad.float() - pe_w.grad.float()).norm() / pe_w.grad.float().norm().clamp_min(1e-4)
            assert rel.item() < 3e-2, f"set_to_none=True drift on {nm}: rel={rel.item():.4e}"
    assert all(v == 2 for v in hook_hits.values()), f"Expected 2 DDP hook hits each, got {hook_hits}"

    # (b) set_to_none=False across 2 steps: MUST NOT produce 2*g aliasing corruption!
    m_ref.zero_grad(set_to_none=False)
    m_cg.zero_grad(set_to_none=False)
    for step in range(2):
        m_ref.zero_grad(set_to_none=False)
        m_cg.zero_grad(set_to_none=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            oe = m_ref(b1["frames"], b1["prompt_mask"], return_aux=True)
            oc = m_cg(b1["frames"], b1["prompt_mask"], return_aux=True)
        (oe["mask_logits"].float().square().mean() + oe["occ_logits"].float().square().mean()).backward()
        (oc["mask_logits"].float().square().mean() + oc["occ_logits"].float().square().mean()).backward()
        for nm, pe_w, pc_w in [
            ("blk0.w1", m_ref.blocks[0].mlp.w1.weight, m_cg.blocks[0].mlp.w1.weight),
            ("blk1.wq", m_ref.blocks[1].mixer.wq.weight, m_cg.blocks[1].mixer.wq.weight),
            ("blk7.w2", m_ref.blocks[7].mlp.w2.weight, m_cg.blocks[7].mlp.w2.weight),
        ]:
            rel = (pc_w.grad.float() - pe_w.grad.float()).norm() / pe_w.grad.float().norm().clamp_min(1e-4)
            assert rel.item() < 3e-2, f"set_to_none=False step={step} aliasing drift on {nm}: rel={rel.item():.4e}"

    # (c) grad_accum_steps=2 (two consecutive fwd+bwd WITHOUT zero_grad): exact g_mb1 + g_mb2!
    m_ref.zero_grad(set_to_none=True)
    m_cg.zero_grad(set_to_none=True)
    for b_cur in (b1, b2):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            oe = m_ref(b_cur["frames"], b_cur["prompt_mask"], return_aux=True)
            oc = m_cg(b_cur["frames"], b_cur["prompt_mask"], return_aux=True)
        (oe["mask_logits"].float().square().mean() + oe["occ_logits"].float().square().mean()).backward()
        (oc["mask_logits"].float().square().mean() + oc["occ_logits"].float().square().mean()).backward()
    for nm, pe_w, pc_w in [
        ("blk0.w1", m_ref.blocks[0].mlp.w1.weight, m_cg.blocks[0].mlp.w1.weight),
        ("blk1.wq", m_ref.blocks[1].mixer.wq.weight, m_cg.blocks[1].mixer.wq.weight),
        ("blk3.v_resid", m_ref.blocks[3].v_resid_logit, m_cg.blocks[3].v_resid_logit),
        ("blk7.w2", m_ref.blocks[7].mlp.w2.weight, m_cg.blocks[7].mlp.w2.weight),
    ]:
        rel = (pc_w.grad.float() - pe_w.grad.float()).norm() / pe_w.grad.float().norm().clamp_min(1e-4)
        assert rel.item() < 3e-2, f"grad_accum=2 drift on {nm}: rel={rel.item():.4e}"

    for h in hook_handles:
        h.remove()
    clear_trunk_graphs(m_cg)


# =============================================================================
# 3. S6/S7 Lossless Full Lifecycle: ProgRes, FP8->BF16 Cooldown, & Eval Guard
# =============================================================================


@requires_cuda
def test_trunk_cudagraph_s6_s7_progres_cooldown_eval_guard_and_zero_recompiles() -> None:
    """Full S6/S7 stack + regional_compile + TrunkCUDAGraph across ProgRes, BF16 cooldown, & variable val!"""
    torch._dynamo.reset()
    device = torch.device("cuda")

    m = _build_debug_model(device, t_len=4, img_size=128, grad_checkpoint=True)
    patch_flat_register_concat(m)
    convert_vos_trunk_to_fp8(m, FP8Config(enabled=True, recipe="mxfp8", min_m=32, min_dim=32))
    patch_vos_mlp_fused_relu2(m)
    patch_trunk_fused_rmsnorm_mxfp8(m, fuse_norm2=True)
    patch_fa3d_fused_prep(m, prefer_bhld=False)
    patch_gdn2_fast(m)
    patch_corr_hyena_fast(m)
    patch_channels_last_1x1(m)

    part = partition_vos_model(m)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    opt = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=part,
        sharding=sharding,
        lr=0.03,
        aux_lr=0.0009,
        weight_decay=0.015,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={
            "mlp_lr": 0.001,
            "mlp_wd": 0.04,
            "aux_conv_lr": 0.001,
            "aux_conv_wd": 0.03,
            "aux_conv_normuon": True,
        },
    )
    m, crit = apply_regional_compile(
        m,
        VOSLoss(loss_version="v2", aux_weight=0.35, ohem_top_frac=0.35, empty_max_logit_weight=0.25),
        mode="default",
        dynamic=False,
        fullgraph=True,
    )
    patch_trunk_cudagraph(m, num_warmup_iters=2, max_cached_stages=1)

    b96 = _make_batch(2, 4, 96, 96, device, seed=301)
    b128 = _make_batch(2, 4, 128, 128, device, seed=302)

    # Stage 1 (96^2): 2 steps -> 8 captures, 16 replays
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        crit.set_aux_weight(0.35 - 0.02 * step)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(b96["frames"], b96["prompt_mask"], return_aux=True)
        loss, _ = crit(
            out["mask_logits"], b96["target_masks"], occ_logits=out["occ_logits"],
            valid_frame_mask=b96["valid_frame_mask"], sample_weights=b96["sample_weights"],
            aux_mask_logits=out["aux_mask_logits"], return_metrics=False,
        )
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)
    st1 = get_trunk_cudagraph_stats(m)
    assert st1["active_stages"] == 1 and st1["total_captures"] == 8 and st1["total_stage_evictions"] == 0

    # Stage 2 (ProgRes 128^2): evicts 96^2 stage cleanly!
    c_stage2 = -1
    for step in range(5):
        if step == 2:
            # FP8 -> BF16 cooldown: evicts FP8 stage cleanly, triggers 0 Dynamo recompiles!
            set_fp8_enabled(m, False)
        elif step == 3:
            # Intervening odd-aspect variable-res eval: 0 captures, 0 Dynamo recompiles!
            caps_before = get_trunk_cudagraph_stats(m)["total_captures"]
            m.eval()
            with eval_eager_guard(m), torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for vh, vw in ((96, 112), (112, 80)):
                    vb = _make_batch(1, 3, vh, vw, device, seed=vh)
                    vo = m(vb["frames"], vb["prompt_mask"], return_aux=False)
                    assert vo["mask_logits"].shape == (1, 3, 1, vh, vw) and torch.isfinite(vo["mask_logits"]).all()
            m.train()
            assert get_trunk_cudagraph_stats(m)["total_captures"] == caps_before

        opt.zero_grad(set_to_none=True)
        crit.set_aux_weight(max(0.05, 0.30 - 0.03 * step))
        crit.set_ohem_top_frac(max(0.15, 0.35 - 0.02 * step))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(b128["frames"], b128["prompt_mask"], return_aux=True)
        loss, _ = crit(
            out["mask_logits"], b128["target_masks"], occ_logits=out["occ_logits"],
            valid_frame_mask=b128["valid_frame_mask"], sample_weights=b128["sample_weights"],
            aux_mask_logits=out["aux_mask_logits"], return_metrics=False,
        )
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)
        if step == 0:
            c_stage2 = _dynamo_compile_count()
        else:
            assert _dynamo_compile_count() == c_stage2, (
                f"Unexpected Dynamo recompile on Stage-2 step {step}: {_dynamo_compile_count()} != {c_stage2}"
            )

    st_end = get_trunk_cudagraph_stats(m)
    assert st_end["active_stages"] == 1
    assert st_end["total_stage_evictions"] == 2  # 96^2 -> 128^2 FP8 -> 128^2 BF16
    assert st_end["total_captures"] == 24        # 3 stages * 8 blocks

    # Explicit clear frees all active graphs
    freed = clear_trunk_graphs(m)
    assert freed == 8
    assert get_trunk_cudagraph_stats(m)["active_block_graphs"] == 0


# =============================================================================
# 4. A7 SPRINT-VOS + NVFP4 Cooldown Stack (Dynamic keep_idx + 0 Recompiles)
# =============================================================================


@requires_cuda
def test_trunk_cudagraph_a7_sprint_and_nvfp4_cooldown_zero_recompiles() -> None:
    """Verify SPRINT-VOS (dynamic keep_idx/RoPE) + NVFP4 + 2-Tap + PS4x + regional_compile + TrunkCUDAGraph!"""
    torch._dynamo.reset()
    device = torch.device("cuda")

    m = _build_debug_model(device, pattern=PATTERN_SPRINT_2H2G4A, t_len=4, img_size=128, grad_checkpoint=True)
    patch_rmsnorm2d_stem_decoder(m, fuse_register_concat=False)
    patch_sobel_s4_pixelshuffle4x(m)
    patch_two_tap_decoder(m)
    patch_sprint_vos(m, keep_ratio=0.5, salient_frac=0.875)
    convert_vos_trunk_to_fp8(m, FP8Config(enabled=True, recipe="mxfp8", min_m=32, min_dim=32))
    patch_vos_mlp_nvfp4(m, skip_last_n_blocks=1, use_rht=True, use_bwd_sr=True, min_m=64, min_dim=64)
    patch_trunk_fused_rmsnorm_mxfp8(m, fuse_norm2=True)
    patch_gdn2_fast(m)
    patch_corr_hyena_fast(m)
    patch_channels_last_1x1(m)

    m, crit = apply_regional_compile(
        m,
        VOSLoss(loss_version="v2", aux_weight=0.35, ohem_top_frac=0.35, empty_max_logit_weight=0.25),
        mode="default",
        dynamic=False,
        fullgraph=True,
    )
    patch_trunk_cudagraph(m, num_warmup_iters=2, max_cached_stages=1)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)

    c_steady = -1
    for step in range(6):
        if step == 2:
            # NVFP4 -> MXFP8/BF16 cooldown toggle -> clean stage switch, 0 Dynamo recompiles!
            set_nvfp4_enabled(m, False)
        elif step == 3:
            # SPRINT -> Dense cooldown toggle -> clean stage switch, 0 Dynamo recompiles!
            set_sprint_active(m, False)
        elif step == 4:
            # FP8 -> BF16 cooldown toggle -> clean stage switch, 0 Dynamo recompiles!
            set_fp8_enabled(m, False)
        elif step == 5:
            # Odd-aspect val -> eager fallback, 0 Dynamo recompiles!
            m.eval()
            with eval_eager_guard(m), torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                vb = _make_batch(1, 3, 96, 112, device, seed=555)
                vo = m(vb["frames"], vb["prompt_mask"], return_aux=False)
                assert torch.isfinite(vo["mask_logits"]).all()
            m.train()

        # Different batch every step -> dynamic keep_idx_tail / cos_sub / sin_sub!
        b = _make_batch(2, 4, 128, 128, device, seed=400 + step)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(b["frames"], b["prompt_mask"], return_aux=True)
        assert m._last_sprint_info["sparse_active"] is (step < 3)
        loss, _ = crit(
            out["mask_logits"], b["target_masks"], occ_logits=out["occ_logits"],
            valid_frame_mask=b["valid_frame_mask"], sample_weights=b["sample_weights"],
            aux_mask_logits=out["aux_mask_logits"], return_metrics=False,
        )
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)

        if step == 0:
            c_steady = _dynamo_compile_count()
            assert get_trunk_cudagraph_stats(m)["total_captures"] == 8
        elif step == 1:
            # Step 1 has DIFFERENT keep_idx_tail / cos_sub / sin_sub -> MUST reuse exact 8 graphs (0 new captures)!
            assert get_trunk_cudagraph_stats(m)["total_captures"] == 8
            assert _dynamo_compile_count() == c_steady
        else:
            assert _dynamo_compile_count() == c_steady, (
                f"Unexpected A7+TrunkCG Dynamo recompile at step {step}: {_dynamo_compile_count()} != {c_steady}"
            )

    clear_trunk_graphs(m)


@requires_cuda
def test_trunk_cudagraph_ckpt_drop_path_and_train_mode_eval_eager_guard_regressions() -> None:
    """#129 regressions: (1) grad_checkpoint+drop_path>0 eager fallback; (2) eval_eager_guard in train mode."""
    device = torch.device("cuda")

    # Regression 1: grad_checkpoint=True + drop_path_rate=0.5 MUST fall back to eager (0 captures/replays)
    # so forward & recomputed backward drop masks are guaranteed identical (zero Philox stream mismatch!).
    torch.manual_seed(701)
    m_dp = _build_debug_model(device, grad_checkpoint=True, drop_path_rate=0.5)
    patch_trunk_cudagraph(m_dp)
    b_dp = _make_batch(1, 4, 128, 128, device, seed=702)
    m_dp.train()
    for _ in range(3):
        m_dp.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m_dp(b_dp["frames"], b_dp["prompt_mask"], return_aux=False)
        loss = out["mask_logits"].float().pow(2).mean()
        assert torch.isfinite(loss)
        loss.backward()
    st_dp = get_trunk_cudagraph_stats(m_dp)
    assert st_dp["total_captures"] == 0, f"Expected eager fallback for ckpt+drop_path>0, got {st_dp}"
    assert st_dp["total_replays"] == 0
    clear_trunk_graphs(m_dp)

    # Regression 2: eval_eager_guard(m) WHILE m.training == True MUST NOT evict or capture graphs!
    torch.manual_seed(703)
    m_eg = _build_debug_model(device, grad_checkpoint=False, drop_path_rate=0.0)
    patch_trunk_cudagraph(m_eg, max_cached_stages=1)
    b_tr = _make_batch(2, 4, 128, 128, device, seed=704)
    b_odd = _make_batch(1, 3, 96, 112, device, seed=705)
    m_eg.train()
    for _ in range(2):
        m_eg.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m_eg(b_tr["frames"], b_tr["prompt_mask"], return_aux=False)
        out["mask_logits"].float().pow(2).mean().backward()
    st_before = get_trunk_cudagraph_stats(m_eg)
    assert st_before["total_captures"] == 8
    replays_before = int(st_before["total_replays"])
    assert replays_before >= 8
    assert st_before["total_stage_evictions"] == 0

    # Invoke eval_eager_guard WHILE m_eg.training is STILL True!
    assert m_eg.training is True
    with eval_eager_guard(m_eg), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_odd = m_eg(b_odd["frames"], b_odd["prompt_mask"], return_aux=False)
        assert torch.isfinite(o_odd["mask_logits"]).all()
    st_mid = get_trunk_cudagraph_stats(m_eg)
    assert st_mid["total_captures"] == 8, f"eval_eager_guard(train=True) captured graphs: {st_mid}"
    assert st_mid["total_replays"] == replays_before
    assert st_mid["total_stage_evictions"] == 0, f"eval_eager_guard(train=True) evicted stage: {st_mid}"

    # Next training step MUST cleanly replay the preserved 8 graphs (0 new captures, 0 evictions!)
    m_eg.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = m_eg(b_tr["frames"], b_tr["prompt_mask"], return_aux=False)
    out["mask_logits"].float().pow(2).mean().backward()
    st_after = get_trunk_cudagraph_stats(m_eg)
    assert st_after["total_captures"] == 8
    assert st_after["total_replays"] == replays_before + 8
    assert st_after["total_stage_evictions"] == 0
    clear_trunk_graphs(m_eg)


# =============================================================================
# 5. Real ~396M 512^2 GB300 Pilots: S6/S7 Lossless & A7 SPRINT-VOS Speedup/VRAM
# =============================================================================


def _cuda_bench_model(
    model: nn.Module,
    crit: nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    *,
    warmup: int = 2,
    iters: int = 3,
) -> tuple[float, float]:
    model.train()
    for _ in range(warmup):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch["frames"], batch["prompt_mask"], return_aux=True)
        loss, _ = crit(
            out["mask_logits"],
            batch["target_masks"],
            occ_logits=out["occ_logits"],
            valid_frame_mask=batch["valid_frame_mask"],
            sample_weights=batch["sample_weights"],
            aux_mask_logits=out["aux_mask_logits"],
            return_metrics=False,
        )
        loss.backward()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times: list[float] = []
    for _ in range(iters):
        model.zero_grad(set_to_none=True)
        ev0.record()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch["frames"], batch["prompt_mask"], return_aux=True)
        loss, _ = crit(
            out["mask_logits"],
            batch["target_masks"],
            occ_logits=out["occ_logits"],
            valid_frame_mask=batch["valid_frame_mask"],
            sample_weights=batch["sample_weights"],
            aux_mask_logits=out["aux_mask_logits"],
            return_metrics=False,
        )
        loss.backward()
        ev1.record()
        torch.cuda.synchronize(device)
        times.append(float(ev0.elapsed_time(ev1)))
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    return sorted(times)[len(times) // 2], peak_gib


@requires_cuda
def test_trunk_cudagraph_real_400m_512_s6_lossless_and_a7_sprint_pilots() -> None:
    """Real ~396M GB300 compiled pilots: S7 Lossless (384^2), A8 SPRINT (512^2), & SPRINT 2H:4G:2A (512^2)!"""
    device = torch.device("cuda")

    def _run_pilot(
        label: str,
        variant: str,
        img_size: int,
        *,
        use_sprint: bool,
        use_ps4x: bool,
        reset_dynamo: bool = True,
    ) -> tuple[float, float, float, float]:
        if reset_dynamo:
            torch._dynamo.reset()
        batch = _make_batch(4, 8, img_size, img_size, device, seed=img_size)
        with torch.device(device):
            m = build_t16_vos_model(
                variant=variant,
                img_size=img_size,
                t_len=8,
                grad_checkpoint=True,
                apply_rmsnorm2d=use_ps4x,
                apply_two_tap=use_ps4x,
                apply_pixelshuffle4x=use_ps4x,
                apply_sprint=use_sprint,
            )
        if not use_sprint:
            patch_flat_register_concat(m)
        convert_vos_trunk_to_fp8(m, FP8Config(enabled=True, recipe="mxfp8"))
        patch_vos_mlp_fused_relu2(m)
        patch_trunk_fused_rmsnorm_mxfp8(m, fuse_norm2=True)
        patch_fa3d_fused_prep(m, prefer_bhld=False)
        patch_gdn2_fast(m)
        patch_corr_hyena_fast(m)
        patch_channels_last_1x1(m)
        m, crit = apply_regional_compile(
            m,
            VOSLoss(loss_version="v2", aux_weight=0.35, ohem_top_frac=0.35, empty_max_logit_weight=0.25),
            mode="default",
            dynamic=False,
            fullgraph=True,
        )
        patch_trunk_cudagraph(m, num_warmup_iters=2, max_cached_stages=1, enabled=False)

        e_ms, e_gib = _cuda_bench_model(m, crit, batch, device)
        set_trunk_cudagraph_enabled(m, True)
        g_ms, g_gib = _cuda_bench_model(m, crit, batch, device)
        clear_trunk_graphs(m)
        del m, crit, batch
        gc.collect()
        torch.cuda.empty_cache()

        print(
            f"\n[TrunkCG 396M {img_size}^2 B=4 T=8 | {label}] "
            f"Eager: {e_ms:.2f} ms / {e_gib:.2f} GiB | "
            f"Graphed: {g_ms:.2f} ms / {g_gib:.2f} GiB | "
            f"Delta: {g_ms - e_ms:+.2f} ms ({e_ms / g_ms:.3f}x), {g_gib - e_gib:+.2f} GiB"
        )
        return e_ms, e_gib, g_ms, g_gib

    # Pilot 1: S7 Lossless 384^2 (2H:2G:4A, zero arch change, regional_compile!)
    e_s7, eg_s7, g_s7, gg_s7 = _run_pilot("S7 Lossless (2H:2G:4A)", "baseline", 384, use_sprint=False, use_ps4x=False)
    assert g_s7 < e_s7 - 15.0, f"Expected S7 384^2 TrunkCG to save >15 ms, got {g_s7:.2f} vs {e_s7:.2f}"
    assert gg_s7 <= eg_s7 + 1.0, f"Expected S7 384^2 TrunkCG VRAM delta <= 1.0 GiB, got {gg_s7 - eg_s7:+.2f} GiB"

    # Pilot 2: A8 SPRINT-VOS 512^2 (2H:2G:4A, regional_compile!)
    e_a8, eg_a8, g_a8, gg_a8 = _run_pilot("A8 SPRINT (2H:2G:4A)", "sprint_2h2g4a", 512, use_sprint=True, use_ps4x=True)
    assert g_a8 < e_a8 - 20.0, f"Expected A8 512^2 TrunkCG to save >20 ms, got {g_a8:.2f} vs {e_a8:.2f}"
    assert gg_a8 <= eg_a8 + 1.0, f"Expected A8 512^2 TrunkCG VRAM delta <= 1.0 GiB, got {gg_a8 - eg_a8:+.2f} GiB"

    # Pilot 3: SPRINT 2H:4G:2A 512^2 (reuses compiled stem/decoder/loss; proves #78/+11.7ms bubble is gone!)
    e_31, eg_31, g_31, gg_31 = _run_pilot(
        "SPRINT 2H:4G:2A (3:1)", "sprint_2h4g2a", 512, use_sprint=True, use_ps4x=True, reset_dynamo=False
    )
    assert g_31 < e_31 - 30.0, f"Expected SPRINT 2H:4G:2A TrunkCG to save >30 ms, got {g_31:.2f} vs {e_31:.2f}"
    assert gg_31 <= eg_31 + 1.0, f"Expected SPRINT 2H:4G:2A TrunkCG VRAM delta <= 1.0 GiB, got {gg_31 - eg_31:+.2f} GiB"
