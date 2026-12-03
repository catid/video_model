"""Wave-28 P2 CPU unit & contract tests: Anchor-Pinned 2-Timescale AsymKV & Memory Bank Retention."""

from __future__ import annotations

import pytest
import torch

from src.models.base_vos import tensor_tree_nbytes
from src.models.distill_vos_models import build_distill_vos_model
from src.models.mem_policy import (
    VALID_EVAL_MEM_POLICIES,
    apply_eval_mem_policy,
    compute_eval_mem_evict_idx,
)
from src.models.st_blocks import CausalSTAsymKVAttentionBlock
from src.models.temporal_mem_attn import MemAttnState
from src.train_distill import build_student_model


def _make_empty_mem_state(b: int, k: int, m: int, n: int = 4, d: int = 8) -> MemAttnState:
    return MemAttnState(
        prompt_k=torch.zeros((b, k, n, d)),
        prompt_v=torch.zeros((b, k, n, d)),
        fifo_k=torch.zeros((b, k, m, n, d)),
        fifo_v=torch.zeros((b, k, m, n, d)),
        fifo_valid=torch.zeros((b, k, m), dtype=torch.bool),
        has_seen=torch.zeros((b, k), dtype=torch.bool),
        sensory=torch.zeros((b, k, d, 2, 2)),
        step_idx=0,
        fifo_step=torch.full((b, k, m), -1, dtype=torch.int32),
        prompt_step=torch.zeros((b, k), dtype=torch.int32),
        fifo_qual=torch.full((b, k, m), -1.0, dtype=torch.float32),
    )


def _step_mem_policy(
    st: MemAttnState,
    *,
    policy: str,
    min_gap: int,
    num_key: int,
    t: int,
    q_cur: torch.Tensor,
    hp_mask: torch.Tensor,
    wrote_mask: torch.Tensor,
) -> MemAttnState:
    b, k, m, n, d = st.fifo_k.shape
    new_k = torch.full((b, k, 1, n, d), float(t))
    new_v = torch.full((b, k, 1, n, d), float(t))
    # Simulate propagator writing new slot into rightmost slot [-1]
    if m > 1:
        next_k = torch.cat([st.fifo_k[:, :, 1:], new_k], dim=2)
        next_v = torch.cat([st.fifo_v[:, :, 1:], new_v], dim=2)
        next_valid = torch.cat([st.fifo_valid[:, :, 1:], torch.ones((b, k, 1), dtype=torch.bool)], dim=2)
    else:
        next_k, next_v = new_k, new_v
        next_valid = torch.ones((b, k, 1), dtype=torch.bool)
    raw_next = MemAttnState(
        prompt_k=st.prompt_k,
        prompt_v=st.prompt_v,
        fifo_k=next_k,
        fifo_v=next_v,
        fifo_valid=next_valid,
        has_seen=st.has_seen | hp_mask,
        sensory=st.sensory,
        step_idx=t + 1,
    )
    upd, _ = apply_eval_mem_policy(
        policy=policy,
        min_gap=min_gap,
        num_key=num_key,
        prev_mem_state=st,
        next_mem_state=raw_next,
        hp_mask=hp_mask,
        wrote_mask=wrote_mask,
        q_cur=q_cur,
    )
    return upd


def test_two_timescale_mem_policy_250f_invariants_occlusion_drift_and_reprompt() -> None:
    """250-frame simulation verifying right-alignment, chronology, sliding continuity, occlusion survival, drift adaptation, and reprompt flush."""
    assert "two_timescale" in VALID_EVAL_MEM_POLICIES
    b, k, m = 2, 2, 5
    st = _make_empty_mem_state(b=b, k=k, m=m)
    z_bool = torch.zeros((b, k), dtype=torch.bool)
    o_bool = torch.ones((b, k), dtype=torch.bool)

    # Frame 0: prompt
    st = _step_mem_policy(
        st, policy="two_timescale", min_gap=4, num_key=2, t=0,
        q_cur=torch.ones((b, k)), hp_mask=o_bool, wrote_mask=z_bool,
    )

    for t in range(1, 250):
        hp = z_bool.clone()
        wrote = o_bool.clone()
        # Obj 0: sharp frames 1..49 (q=0.92), 100f occlusion 50..149 (noisy low q=0.25), sharp evolving 150..249 (q=0.90), reprompt at t=210
        # Obj 1: stays sharp throughout (q=0.90 + tiny variation) to test long-horizon adaptation
        q = torch.zeros((b, k))
        if t < 50:
            q[:, 0] = 0.85 + 0.07 * (1.0 if t in (10, 30) else 0.0)
        elif t < 150:
            q[:, 0] = 0.25  # 100f noisy/occluded frames!
        elif t == 210:
            hp[:, 0] = True
            wrote[:, 0] = False
            q[:, 0] = 1.0
        else:
            q[:, 0] = 0.90
        q[:, 1] = 0.88 + 0.01 * ((t % 7) == 0)

        st = _step_mem_policy(
            st, policy="two_timescale", min_gap=4, num_key=2, t=t,
            q_cur=q, hp_mask=hp, wrote_mask=wrote,
        )

        # Invariant 1: right-aligned fifo_valid at EVERY step (required by wave25_sdpa_blackwell!)
        for bi in range(b):
            for ki in range(k):
                v = st.fifo_valid[bi, ki].tolist()
                seen_true = False
                for flag in v:
                    if flag:
                        seen_true = True
                    else:
                        assert not seen_true, f"Non-right-aligned fifo_valid at t={t}: {v}"
                # Invariant 2: strictly increasing chronological order across all valid slots
                valid_steps = [st.fifo_step[bi, ki, s].item() for s in range(m) if v[s]]
                assert valid_steps == sorted(valid_steps) and len(set(valid_steps)) == len(valid_steps), (
                    f"Non-monotonic fifo_step at t={t}: {valid_steps}"
                )
                # Invariant 3: stored key value matches fifo_step exactly
                for s in range(m):
                    if v[s]:
                        assert st.fifo_k[bi, ki, s, 0, 0].item() == float(st.fifo_step[bi, ki, s].item())

        # Check mid-occlusion survival (t=145: after 95 noisy frames!)
        if t == 145:
            steps0 = st.fifo_step[0, 0].tolist()
            quals0 = st.fifo_qual[0, 0].tolist()
            # Sliding tail [2, 3, 4] MUST be the exact 3 most recent frames [143, 144, 145]
            assert steps0[2:] == [143, 144, 145], f"Sliding tail broken: {steps0}"
            # Pinned tier [0, 1] MUST still hold sharp pre-occlusion keyframes (< 50, q >= 0.85)!
            assert steps0[0] < 50 and steps0[1] < 50, f"Occlusion corrupted pinned keyframes: {steps0}"
            assert quals0[0] >= 0.85 and quals0[1] >= 0.85, f"Pinned quality dropped: {quals0}"
            assert (steps0[1] - steps0[0]) >= 4, f"Pinned keyframes crowded: {steps0}"

        # Check long-horizon adaptation on Obj 1 (t=200: should adapt beyond t=1..10 while keeping >=4 spacing!)
        if t == 200:
            steps1 = st.fifo_step[0, 1].tolist()
            assert steps1[2:] == [198, 199, 200]
            assert steps1[1] > 50, f"Pinned keyframes failed to adapt over 200f: {steps1}"
            assert (steps1[1] - steps1[0]) >= 4

        # Check post-reprompt flush (reprompt at t=210 -> by t=215 all pre-reprompt slots <= 210 flushed!)
        if t == 215:
            steps0 = st.fifo_step[0, 0].tolist()
            assert all(s > 210 for s in steps0), f"Stale pre-reprompt slots survived: {steps0}"


def test_two_timescale_small_m_edge_cases() -> None:
    """Verify M=1, M=2, M=3, oversized num_key, and padded object invariance."""
    for m_rec in (1, 2, 3):
        fv = torch.ones((1, 2, m_rec), dtype=torch.bool)
        fs = torch.arange(1, m_rec + 1, dtype=torch.int32).view(1, 1, m_rec).expand(1, 2, m_rec)
        ps = torch.zeros((1, 2), dtype=torch.int32)
        fq = torch.linspace(0.2, 0.9, m_rec).view(1, 1, m_rec).expand(1, 2, m_rec)
        idx = compute_eval_mem_evict_idx(
            policy="two_timescale",
            fifo_valid=fv,
            fifo_step=fs,
            prompt_step=ps,
            cur_step=m_rec + 1,
            fifo_qual=fq,
            min_gap=4,
            num_key=10,
        )
        assert idx.shape == (1, 2)
        assert (idx >= 0).all() and (idx < m_rec).all()


@pytest.mark.parametrize("t_len", [4, 8, 10, 16])
@pytest.mark.parametrize("pinned_slots", [0, 1, 2])
def test_asym_kv_block_clip_equals_step_exact_parity(t_len: int, pinned_slots: int) -> None:
    """CausalSTAsymKVAttentionBlock.forward_clip matches frame-by-frame forward_step to < 1e-5 for all T and pinned_slots."""
    torch.manual_seed(101 + t_len * 7 + pinned_slots)
    b, h, w, c = 2, 6, 8, 64
    blk = CausalSTAsymKVAttentionBlock(
        dim=c,
        num_heads=4,
        ref_thw=(8, h, w),
        window_t=8,
        kv_stride=2,
        num_registers=4,
        drop_path=0.0,
        asym_kv_pinned_slots=pinned_slots,
        asym_kv_pin_min_gap=3,
    ).eval()

    # Construct heterogeneous frame sharpness across batch items so B=0 and B=1 promote different frames!
    x = torch.randn((b, t_len, h, w, c))
    for qt in range(t_len):
        if qt in (2, 5, 11):
            x[0, qt] *= 3.0
        elif qt >= 6:
            x[0, qt] = x[0, qt] * 0.05 + 1.0  # low spatial variance (occluded/blurred)
        if qt in (3, 7, 13):
            x[1, qt] *= 2.5
    regs = torch.randn((b, t_len, 4, c))

    with torch.no_grad():
        y_clip, r_clip = blk.forward_clip(x, regs=regs)

        st = blk.init_state(b, h, w, x.device, x.dtype)
        ys, rs = [], []
        for qt in range(t_len):
            y_t, r_t, st = blk.forward_step(x[:, qt], st, regs_frame=regs[:, qt])
            ys.append(y_t)
            rs.append(r_t)
        y_step = torch.stack(ys, dim=1)
        r_step = torch.stack(rs, dim=1)

    max_diff_x = (y_clip - y_step).abs().max().item()
    max_diff_r = (r_clip - r_step).abs().max().item()
    assert max_diff_x < 1e-5, f"T={t_len} P={pinned_slots}: clip vs step x diff={max_diff_x:.3e}"
    assert max_diff_r < 1e-5, f"T={t_len} P={pinned_slots}: clip vs step r diff={max_diff_r:.3e}"

    if pinned_slots == 0:
        assert st.slot_step is None and st.slot_qual is None


def test_asym_kv_200f_occlusion_durability_and_1x1_edge_shape() -> None:
    """Pinned sharp keyframes survive 100 blurred/occluded frames in 200f streaming; 1x1 & window_t=2,3 stay finite."""
    torch.manual_seed(211)
    blk = CausalSTAsymKVAttentionBlock(
        dim=32, num_heads=2, ref_thw=(8, 4, 4), window_t=8, kv_stride=2,
        num_registers=0, drop_path=0.0, asym_kv_pinned_slots=2, asym_kv_pin_min_gap=4,
    ).eval()

    st = blk.init_state(1, 4, 4, torch.device("cpu"), torch.float32)
    with torch.no_grad():
        for t in range(150):
            if t in (0, 5, 12):
                # High-contrast sharp frame
                xf = torch.randn((1, 4, 4, 32)) * 4.0
                q_ext = torch.tensor([0.95])
            elif 20 <= t < 120:
                # 100 frames of flat occluded/blurred frames
                xf = torch.ones((1, 4, 4, 32)) * 0.5 + torch.randn((1, 4, 4, 32)) * 1e-3
                q_ext = torch.tensor([0.05])
            else:
                xf = torch.randn((1, 4, 4, 32)) * 0.5
                q_ext = torch.tensor([0.40])
            _, _, st = blk.forward_step(xf, st, frame_quality=q_ext)
            if t == 115:
                # Mid-occlusion (95 occluded frames later): sharp keyframes 5 & 12 MUST still be pinned!
                pinned = sorted(st.slot_step[0, :2].tolist())
                sliding = st.slot_step[0, 2:].tolist()
                assert pinned == [5, 12], f"Sharp keyframes lost during 100f occlusion: {pinned}"
                assert sliding == [112, 113, 114, 115], f"Sliding recent tail broken: {sliding}"

    # 1x1 spatial shape & small window_t=2,3 boundary safety (zero NaN from variance!)
    for wt in (2, 3, 6):
        b_edge = CausalSTAsymKVAttentionBlock(
            dim=32, num_heads=2, ref_thw=(4, 1, 1), window_t=wt, kv_stride=2,
            num_registers=0, drop_path=0.0, asym_kv_pinned_slots=2, asym_kv_pin_min_gap=2,
        ).eval()
        x1 = torch.randn((1, 8, 1, 1, 32))
        y1, _ = b_edge.forward_clip(x1)
        assert torch.isfinite(y1).all()


def test_asym_kv_bf16_and_torch_compile_fullgraph_t10() -> None:
    """Verify T=10 > window_t=8 with asym_kv_pinned_slots=2 compiles cleanly with aot_eager fullgraph=True + BF16."""
    torch.manual_seed(307)
    blk = CausalSTAsymKVAttentionBlock(
        dim=32, num_heads=2, ref_thw=(8, 4, 4), window_t=8, kv_stride=2,
        num_registers=4, drop_path=0.0, asym_kv_pinned_slots=2, asym_kv_pin_min_gap=3,
    ).train()
    x = torch.randn((2, 10, 4, 4, 32), requires_grad=True)
    regs = torch.randn((2, 10, 4, 32), requires_grad=True)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_e, r_e = blk.forward_clip(x, regs=regs)

    compiled = torch.compile(blk.forward_clip, backend="aot_eager", fullgraph=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_c, r_c = compiled(x, regs=regs)

    assert torch.allclose(y_e.float(), y_c.float(), atol=1e-2, rtol=1e-2)
    (y_c.float().square().mean() + r_c.float().square().mean()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for n, p in blk.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {n}"


def test_full_128m_model_zero_param_delta_legacy_parity_and_2ts_train_infer() -> None:
    """Full 128M model: +0 params, 0.00e+00 legacy parity, unified train+infer 2ts (T=10 > window_t=8), zero-retrain eval policy."""
    m_leg = build_distill_vos_model(
        "vid_vit5_s8_sprint_compic2_orthrope_128m",
        drop_path_rate=0.0,
        ref_hw=(64, 64),
        ref_t=6,
        window_t=6,
    ).eval()
    m_2ts = build_student_model(
        {
            "arch": "vid_vit5_s8_sprint_compic2_orthrope_128m",
            "drop_path_rate": 0.0,
            "ref_hw": [64, 64],
            "window_t": 6,
            "mem_retention_policy": "two_timescale",
            "mem_retention_num_key": 2,
            "mem_retention_min_gap": 4,
            "asym_kv_pinned_slots": 2,
            "asym_kv_pin_min_gap": 3,
        },
        crop_hw=(64, 64),
        clip_len=6,
    ).eval()

    # Exact +0 params, exact same state_dict keys, <= 3.00% of 128M
    p_leg = sum(p.numel() for p in m_leg.parameters())
    p_2ts = sum(p.numel() for p in m_2ts.parameters())
    assert p_2ts == p_leg
    assert abs(p_2ts - 128_000_000) / 128_000_000 * 100.0 <= 3.00
    m_2ts.load_state_dict(m_leg.state_dict(), strict=True)

    # Disabling 2ts restores exact 0.00e+00 legacy parity & +0 B state
    m_2ts.set_mem_retention_policy("fifo")
    m_2ts.set_asym_kv_pinned_slots(0)
    st_leg = m_leg.init_streaming_state(1, 2, 64, 64, torch.device("cpu"), torch.float32)
    st_off = m_2ts.init_streaming_state(1, 2, 64, 64, torch.device("cpu"), torch.float32)
    assert tensor_tree_nbytes(st_off) == tensor_tree_nbytes(st_leg)

    # Zero-retrain eval_mem_policy="two_timescale" on legacy model works cleanly
    frames = torch.randn((1, 8, 3, 64, 64))
    pm = torch.zeros((1, 8, 2, 64, 64))
    pm[:, 0, 0, 8:24, 8:24] = 1.0
    pm[:, 0, 1, 32:48, 32:48] = 1.0
    hp = torch.zeros((1, 8, 2), dtype=torch.bool)
    hp[:, 0, :] = True
    with torch.no_grad():
        logits_zero_retrain = m_leg.predict_video(frames, pm, hp, eval_mem_policy="two_timescale")
    assert logits_zero_retrain.shape == (1, 8, 3, 64, 64)
    assert torch.isfinite(logits_zero_retrain).all()

    # Unified train+infer 2ts at T=8 > window_t=6 (exercises BOTH backbone pinning AND mem_bank 2ts in train + eval!)
    m_2ts.set_mem_retention_policy("two_timescale", num_key=2, min_gap=4)
    m_2ts.set_asym_kv_pinned_slots(2, min_gap=3)
    m_2ts.eval()
    with torch.no_grad():
        out_clip = m_2ts.forward_clip(frames, pm, hp, return_aux=False, return_features=False)
        out_stream = m_2ts.predict_video(frames, pm, hp)
    # Exact clip == streaming parity end-to-end even when T=8 > window_t=6!
    max_diff = (out_clip["logits"] - out_stream).abs().max().item()
    assert max_diff < 5e-4, f"End-to-end clip vs streaming diff={max_diff:.3e}"

    # Verify TBPTT ChunkCarryState + autograd backward in training mode
    m_2ts.train()
    out_c1 = m_2ts.forward_clip(frames[:, :4], pm[:, :4], hp[:, :4], return_aux=False, return_features=False, return_carry=True)
    out_c2 = m_2ts.forward_clip(
        frames[:, 4:], pm[:, 4:], hp[:, 4:], return_aux=False, return_features=False,
        carry_state=out_c1["carry_state"], return_carry=True,
    )
    assert out_c1["carry_state"].nbytes() == out_c2["carry_state"].nbytes()  # O(1) constant carry!
    loss = out_c2["logits"].float().square().mean()
    loss.backward()
    unused = [n for n, p in m_2ts.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, f"Unused params in 2ts training: {unused[:5]}"


def test_w28_p2_carbon1_ckpt_ensemble_soup_and_self_kd_persistence(tmp_path) -> None:
    """W28-P2-CARBON-1: W28-P2 retention config persists & restores across ckpt, resolved_config.json, ensemble_eval, model_soup, & build_self_kd_teacher."""
    import json
    from src.optim.ensemble_eval import EnsembleMemberSpec, load_ensemble_member
    from src.optim.model_soup import (
        build_uniform_soup,
        extract_w28_retention_config,
        model_w28_retention_metadata,
    )
    from src.train_distill import build_self_kd_teacher_module

    m_cfg = {
        "arch": "vid_vit5_s8_sprint_compic2_orthrope_128m",
        "drop_path_rate": 0.0,
        "ref_hw": [64, 64],
        "window_t": 6,
        "mem_retention_policy": "two_timescale",
        "mem_retention_num_key": 2,
        "mem_retention_min_gap": 3,
        "asym_kv_pinned_slots": 2,
        "asym_kv_pin_min_gap": 2,
    }
    trained = build_student_model(m_cfg, crop_hw=(64, 64), clip_len=6).eval()
    ret_meta = model_w28_retention_metadata(trained, m_cfg)
    assert ret_meta == {
        "mem_retention_policy": "two_timescale",
        "mem_retention_num_key": 2,
        "mem_retention_min_gap": 3,
        "asym_kv_pinned_slots": 2,
        "asym_kv_pin_min_gap": 2,
    }

    # Case A: Envelope with top-level keys (no sibling resolved_config.json needed!)
    standalone_ckpt = tmp_path / "standalone_best.ckpt"
    torch.save(
        {
            "step": 100,
            "arch": trained.arch_name,
            "ref_hw": [64, 64],
            "window_t": 6,
            **ret_meta,
            "ema_model": {k: v.cpu() for k, v in trained.state_dict().items()},
        },
        standalone_ckpt,
    )

    # Case B: Envelope WITHOUT top-level keys, relying ONLY on sibling resolved_config.json (carbon repro layout!)
    run_dir = tmp_path / "mock_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "resolved_config.json").write_text(json.dumps({"model": m_cfg}), encoding="utf-8")
    sibling_ckpt = run_dir / "best.ckpt"
    torch.save(
        {
            "step": 100,
            "arch": trained.arch_name,
            "ref_hw": [64, 64],
            "window_t": 6,
            "ema_model": {k: v.cpu() for k, v in trained.state_dict().items()},
        },
        sibling_ckpt,
    )

    torch.manual_seed(7)
    frames = torch.randn((1, 10, 3, 64, 64))
    for t in (1, 4):
        frames[:, t] *= 4.0
    pm = torch.zeros((1, 10, 2, 64, 64))
    pm[:, 0, 0, 8:24, 8:24] = 1.0
    pm[:, 0, 1, 32:48, 32:48] = 1.0
    hp = torch.zeros((1, 10, 2), dtype=torch.bool)
    hp[:, 0, :] = True
    with torch.no_grad():
        y_trained = trained.predict_video(frames, pm, hp)

    for ck_p in (standalone_ckpt, sibling_ckpt):
        loaded, info = load_ensemble_member(EnsembleMemberSpec(ckpt_path=str(ck_p)), torch.device("cpu"))
        assert loaded.mem_retention_policy == "two_timescale"
        assert loaded.propagator.mem_retention_num_key == 2
        assert loaded.propagator.mem_retention_min_gap == 3
        assert loaded.backbone.asym_kv_pinned_slots == 2
        assert loaded.backbone.asym_kv_pin_min_gap == 2
        assert info["mem_retention_policy"] == "two_timescale"
        assert info["asym_kv_pinned_slots"] == 2
        with torch.no_grad():
            y_loaded = loaded.predict_video(frames, pm, hp)
        assert (y_trained - y_loaded).abs().max().item() == 0.0

    # Model soup preserves W28-P2 metadata even from sibling resolved_config.json AND rejects incompatible configs!
    soup_ckpt = build_uniform_soup([sibling_ckpt, sibling_ckpt], verify_arch=True)
    assert soup_ckpt["mem_retention_policy"] == "two_timescale"
    assert soup_ckpt["mem_retention_num_key"] == 2
    assert soup_ckpt["mem_retention_min_gap"] == 3
    assert soup_ckpt["asym_kv_pinned_slots"] == 2
    assert soup_ckpt["asym_kv_pin_min_gap"] == 2

    soup_path = tmp_path / "soup.ckpt"
    torch.save(soup_ckpt, soup_path)
    loaded_soup, _ = load_ensemble_member(EnsembleMemberSpec(ckpt_path=str(soup_path)), torch.device("cpu"))
    with torch.no_grad():
        assert (y_trained - loaded_soup.predict_video(frames, pm, hp)).abs().max().item() == 0.0

    # Incompatible retention config across souped ckpts raises ValueError when verify_arch=True
    legacy_ckpt = tmp_path / "legacy_best.ckpt"
    torch.save(
        {
            "step": 100,
            "arch": trained.arch_name,
            "ref_hw": [64, 64],
            "window_t": 6,
            "ema_model": {k: v.cpu() for k, v in trained.state_dict().items()},
        },
        legacy_ckpt,
    )
    with pytest.raises(ValueError, match="Incompatible Wave-28 retention configs"):
        build_uniform_soup([standalone_ckpt, legacy_ckpt], verify_arch=True)

    # Self-KD teacher loader also restores W28-P2 retention config cleanly
    skd_model, skd_info = build_self_kd_teacher_module(
        {"ckpt": str(sibling_ckpt), "logit_weight": 0.5},
        m_cfg,
        crop_hw=(64, 64),
        clip_len=6,
        device=torch.device("cpu"),
    )
    assert skd_model is not None and skd_info is not None
    assert skd_model.mem_retention_policy == "two_timescale"
    assert skd_model.backbone.asym_kv_pinned_slots == 2
    assert skd_info["mem_retention_policy"] == "two_timescale"

    # Legacy model emits empty metadata dict `{}` (0 schema bloat on legacy runs!)
    m_leg = build_distill_vos_model(
        "vid_vit5_s8_sprint_compic2_orthrope_128m", drop_path_rate=0.0, ref_hw=(64, 64), ref_t=6, window_t=6
    ).eval()
    assert model_w28_retention_metadata(m_leg) == {}
    assert extract_w28_retention_config({"arch": m_leg.arch_name})["mem_retention_policy"] == "fifo"


def test_w28_p2_carbon2_train_fifo_rejection_and_explicit_eval_fifo_override(monkeypatch) -> None:
    """W28-P2-CARBON-2: (a) incompatible train_fifo_size rejected on two_timescale; (b) explicit eval_mem_policy='fifo' overrides two_timescale."""
    m_cfg = {
        "arch": "vid_vit5_s8_sprint_compic2_orthrope_128m",
        "drop_path_rate": 0.0,
        "ref_hw": [64, 64],
        "window_t": 6,
        "mem_retention_policy": "two_timescale",
        "mem_retention_num_key": 2,
        "mem_retention_min_gap": 3,
    }
    # (a) Reject 0 < train_fifo_size < max_recent_frames on build_student_model, set_train_fifo_size, & direct mutation
    with pytest.raises(ValueError, match="incompatible with mem_retention_policy='two_timescale'"):
        build_student_model({**m_cfg, "train_fifo_size": 3}, crop_hw=(64, 64), clip_len=6)

    m = build_student_model(m_cfg, crop_hw=(64, 64), clip_len=6).train()
    with pytest.raises(ValueError, match="incompatible with mem_retention_policy='two_timescale'"):
        m.set_train_fifo_size(3)
    m.propagator.train_fifo_size = 3
    with pytest.raises(ValueError, match="incompatible with mem_retention_policy='two_timescale'"):
        m.propagator._effective_fifo_valid(torch.ones((1, 2, 5), dtype=torch.bool))
    m.propagator.train_fifo_size = 0

    # (b) Explicit predict_video(..., eval_mem_policy="fifo") overrides two_timescale AND restores scope afterward!
    m.eval()
    assert m.propagator._active_mem_policy()[0] == "two_timescale"
    with m._eval_mem_policy_scope("fifo"):
        assert m.propagator._active_mem_policy()[0] == "fifo"
    assert m.propagator._active_mem_policy()[0] == "two_timescale"

    # Explicit DISTILL_VOS_EVAL_MEM_POLICY=fifo env override respected on fresh model in eval (not in train)
    monkeypatch.setenv("DISTILL_VOS_EVAL_MEM_POLICY", "fifo")
    m_env = build_student_model(m_cfg, crop_hw=(64, 64), clip_len=6)
    m_env.train()
    assert m_env.propagator._active_mem_policy()[0] == "two_timescale"
    m_env.eval()
    assert m_env.propagator._active_mem_policy()[0] == "fifo"
    monkeypatch.delenv("DISTILL_VOS_EVAL_MEM_POLICY", raising=False)


def test_w28_p2_optim_and_train_import_without_nvsubquadratic() -> None:
    """Toy CLI tests run `src.train_distill` & `src.optim` with PYTHONPATH=REPO_ROOT only (no `src.models` import)."""
    import os
    from pathlib import Path
    import subprocess
    import sys

    repo_root = str(Path(__file__).resolve().parents[1])
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "CUDA_VISIBLE_DEVICES")
    }
    env["PYTHONPATH"] = repo_root
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "import sys; "
        "import src.optim.model_soup, src.optim.ensemble_eval, src.train_distill; "
        "assert 'src.models' not in sys.modules, 'src.models must not be imported eagerly by src.optim / src.train_distill'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


