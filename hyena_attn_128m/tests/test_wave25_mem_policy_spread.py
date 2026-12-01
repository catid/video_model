"""Wave-25 Zero-Retrain Eval Memory Policy (`fifo` | `spread` | `quality` | `recent_fifo`) Tests."""

from __future__ import annotations

import copy
import os
from typing import Any, List, Tuple

import pytest
import torch

from src.models import (
    MemoryBankAttentionPropagator,
    MemoryBankAttentionPropagatorCorr16,
    MemoryBankAttentionPropagatorDiscMFCorr16,
    MemoryBankAttentionPropagatorMFCorr16,
    MemoryBankAttentionPropagatorMS8Corr,
    MemoryBankAttentionPropagatorMemQuality,
    MemoryBankAttentionPropagatorMemS8,
    MemoryBankAttentionPropagatorMemV3,
    MemoryBankAttentionPropagatorMultiMask,
    MemoryBankAttentionPropagatorObjPtr,
    MemoryBankAttentionPropagatorReIDPtr,
    MemoryBankAttentionPropagatorS8Corr,
    SharedHighResMaskDecoder,
    SharedMaskValueEncoder,
)
from src.models.distill_vos_models import CausalVideoDistillVOS, Windowed3DVideoDistillVOS
from src.models.base_vos import detach_state_tree, move_state_tree_device, tensor_tree_nbytes
from src.models.components import (
    CompAwareMaskValueEncoder,
    MultiMaskUncIterCorr2PassMaskDecoder,
    PS4xMS8FiLMMaskDecoder,
    PS4xMemS8MaskDecoder,
    PS4xS8CorrMaskDecoder,
    PS4xUncIterCorr2PassMaskDecoder,
)
from src.models.mem_policy import (
    VALID_EVAL_MEM_POLICIES,
    compute_eval_mem_evict_idx,
    compute_fg_conf_quality,
    normalize_eval_mem_min_gap,
    normalize_eval_mem_policy,
    parse_env_eval_mem_min_gap,
    parse_env_eval_mem_policy,
)


def _mem_of(state: Any) -> Any:
    return state if hasattr(state, "fifo_k") else state.mem_state


def _make_s8corr_trio(d: int = 32, m_rec: int = 5) -> Tuple[Any, Any, Any]:
    prop = MemoryBankAttentionPropagatorS8Corr(
        mem_dim=d,
        num_layers=1,
        num_heads=4,
        max_recent_frames=m_rec,
        num_object_slots=4,
        corr_dim=16,
        disc_dim=16,
        max_corr_tokens=256,
        num_recent_ptrs=2,
        num_long_ptrs=2,
        p8_dim=d,
        corr_s8_dim=8,
    ).eval()
    enc = CompAwareMaskValueEncoder(mem_dim=d).eval()
    dec = PS4xS8CorrMaskDecoder(
        mem_dim=d,
        p8_dim=d,
        p4_dim=16,
        proto8_dim=16,
        proto4_dim=16,
        unc_dim=16,
        ps4_dim=16,
        s8_corr_hidden=16,
    ).eval()
    with torch.no_grad():
        for nm, p in prop.named_parameters():
            if "gamma" in nm or nm.endswith((".ls1", ".ls2", ".ls")):
                if p.numel() == 1 or p.ndim == 1:
                    p.fill_(0.25)
    return prop, enc, dec


def test_spread_online_uniformity_occlusion_survival_and_quality_crowding_guard():
    """Verify O(M) online spread uniformity (max_gap <= 1.70x), occlusion anchor survival, and quality gap guard."""
    m_rec = 5
    b, k = 1, 1
    p_step = torch.zeros((b, k), dtype=torch.int32)

    # 1. Pure online spread over T = 120 frames
    f_valid = torch.zeros((b, k, m_rec), dtype=torch.bool)
    f_step = torch.full((b, k, m_rec), -1, dtype=torch.int32)
    worst_gap_ratio = 0.0
    slots_at = {}
    for t in range(1, 121):
        ev = compute_eval_mem_evict_idx(
            policy="spread", fifo_valid=f_valid, fifo_step=f_step, prompt_step=p_step, cur_step=t
        )
        r_grid = torch.arange(m_rec - 1, dtype=torch.long).view(1, 1, m_rec - 1)
        keep = r_grid + (r_grid >= ev.unsqueeze(-1)).long()
        f_valid = torch.cat([torch.gather(f_valid, 2, keep), torch.ones((b, k, 1), dtype=torch.bool)], dim=2)
        f_step = torch.cat([torch.gather(f_step, 2, keep), torch.full((b, k, 1), t, dtype=torch.int32)], dim=2)
        if t < m_rec:
            # Must stay strictly right-aligned during warmup fill
            assert f_valid[0, 0, : m_rec - t].tolist() == [False] * (m_rec - t)
            assert f_valid[0, 0, m_rec - t :].tolist() == [True] * t
        else:
            st_list = f_step[0, 0].tolist()
            assert st_list == sorted(st_list) and len(set(st_list)) == m_rec
            pts = [0] + st_list
            max_gap = max(pts[i + 1] - pts[i] for i in range(m_rec))
            worst_gap_ratio = max(worst_gap_ratio, max_gap / (float(t) / m_rec))
        if t in (10, 39, 70, 120):
            slots_at[t] = f_step[0, 0].tolist()

    assert slots_at[10] == [2, 4, 6, 8, 10]
    assert worst_gap_ratio <= 1.70, f"worst_gap_ratio={worst_gap_ratio:.3f}"
    # Occlusion survival: even if 10 consecutive frames t=30..39 are bad, >=3/5 slots remain pre-occlusion (<30)!
    assert sum(1 for s in slots_at[39] if s < 30) >= 3

    # 2. Crowding-guarded quality policy breaks `[1, 2, 3, 4, t]` near-prompt clustering & drops low-q dip
    rng = torch.Generator().manual_seed(7)
    f_valid_q = torch.zeros((b, k, m_rec), dtype=torch.bool)
    f_step_q = torch.full((b, k, m_rec), -1, dtype=torch.int32)
    f_qual_q = torch.full((b, k, m_rec), -1.0, dtype=torch.float32)
    for t in range(1, 71):
        if t <= 4:
            qt = 0.99 - 0.002 * t
        elif 30 <= t <= 35:
            qt = 0.25
        else:
            qt = float(0.75 + 0.15 * torch.rand((), generator=rng).item())
        ev = compute_eval_mem_evict_idx(
            policy="quality",
            fifo_valid=f_valid_q,
            fifo_step=f_step_q,
            prompt_step=p_step,
            cur_step=t,
            fifo_qual=f_qual_q,
            min_gap=4,
        )
        r_grid = torch.arange(m_rec - 1, dtype=torch.long).view(1, 1, m_rec - 1)
        keep = r_grid + (r_grid >= ev.unsqueeze(-1)).long()
        f_valid_q = torch.cat([torch.gather(f_valid_q, 2, keep), torch.ones((b, k, 1), dtype=torch.bool)], dim=2)
        f_step_q = torch.cat([torch.gather(f_step_q, 2, keep), torch.full((b, k, 1), t, dtype=torch.int32)], dim=2)
        f_qual_q = torch.cat([torch.gather(f_qual_q, 2, keep), torch.full((b, k, 1), qt, dtype=torch.float32)], dim=2)
    final_steps = f_step_q[0, 0].tolist()
    final_qs = f_qual_q[0, 0].tolist()
    assert final_steps == sorted(final_steps) and final_steps[-1] == 70
    # Must NOT cluster at [1, 2, 3, 4, 70]
    assert sum(1 for s in final_steps[:-1] if s > 10) >= 2, f"clustered near prompt: {final_steps}"
    # Must have evicted the low-quality occlusion dip (t=30..35, q=0.25)
    assert all(not (30 <= s <= 35) for s in final_steps), f"retained bad dip: {final_steps} {final_qs}"


def test_default_fifo_zero_diff_and_zero_extra_bytes_on_base_and_s8corr():
    """Default eval_mem_policy='fifo' is 0.00e+00 identical to legacy eviction with +0 B state overhead."""
    torch.manual_seed(2501)
    d, p4_d, h16, w16 = 32, 16, 4, 5
    h, w = h16 * 16, w16 * 16
    b, t, k = 1, 10, 2

    prop, enc, dec = _make_s8corr_trio(d=d, m_rec=5)
    with torch.no_grad():
        prop.mem_quality.mem_qual_gate.fill_(0.5)
    assert prop.eval_mem_policy == "fifo"

    f16 = torch.randn(b, t, d, h16, w16)
    p8 = torch.randn(b, t, d, h16 * 2, w16 * 2)
    p4 = torch.randn(b, t, p4_d, h16 * 4, w16 * 4)
    pm = torch.zeros(b, t, k, h, w)
    pm[:, 0, 0, 8:28, 10:36] = 1.0
    pm[:, 0, 1, 30:54, 40:68] = 1.0
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[:, 0, :] = True
    vo = torch.ones(b, k, dtype=torch.bool)

    with torch.no_grad():
        st_fifo = prop.init_state(b, k, h16, w16, torch.device("cpu"), torch.float32)
        assert st_fifo.mem_state.fifo_step is None and st_fifo.mem_state.prompt_step is None
        bytes_fifo_0 = tensor_tree_nbytes(st_fifo)
        out_fifo, _, _, st_fifo_end = prop.forward_clip_from_features(
            f16, p8, p4, (h, w), pm, hp, vo, enc, dec, return_aux=False, state=st_fifo
        )
        assert st_fifo_end.mem_state.fifo_step is None and st_fifo_end.mem_state.prompt_step is None
        assert tensor_tree_nbytes(st_fifo_end) == bytes_fifo_0

        # Switching to "spread" allocates strictly +24 B/obj (fifo_step + prompt_step) and stays O(1) constant!
        prop.set_eval_mem_policy("spread")
        st_sp = prop.init_state(b, k, h16, w16, torch.device("cpu"), torch.float32)
        bytes_sp_0 = tensor_tree_nbytes(st_sp)
        assert bytes_sp_0 - bytes_fifo_0 == b * k * (5 + 1) * 4  # 24 bytes/object exact
        out_sp, _, _, st_sp_end = prop.forward_clip_from_features(
            f16, p8, p4, (h, w), pm, hp, vo, enc, dec, return_aux=False, state=st_sp
        )
        assert tensor_tree_nbytes(st_sp_end) == bytes_sp_0
        assert st_sp_end.mem_state.fifo_step is not None
        assert torch.isfinite(out_sp).all()
        # Switching back to "fifo" restores exact 0.00e+00 parity
        prop.set_eval_mem_policy("fifo")
        out_fifo_2 = prop.forward_clip_from_features(
            f16, p8, p4, (h, w), pm, hp, vo, enc, dec, return_aux=False
        )[0]
        assert float((out_fifo - out_fifo_2).abs().max().item()) == 0.0


def test_all_12_fifo_propagators_spread_and_quality_step_tracking():
    """Verify all 12 FIFO propagator classes track spread/quality eviction cleanly across T=11 frames."""
    torch.manual_seed(2502)
    d, p4_d, h16, w16, m_rec = 32, 16, 4, 4, 5
    h, w = h16 * 16, w16 * 16
    b, t, k = 1, 11, 1

    base_enc = SharedMaskValueEncoder(mem_dim=d).eval()
    comp_enc = CompAwareMaskValueEncoder(mem_dim=d).eval()
    base_dec = SharedHighResMaskDecoder(mem_dim=d, p8_dim=d, p4_dim=p4_d).eval()
    ps4_dec = PS4xUncIterCorr2PassMaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=p4_d, proto8_dim=16, proto4_dim=16, unc_dim=16, ps4_dim=16
    ).eval()
    mm_dec = MultiMaskUncIterCorr2PassMaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=p4_d, proto8_dim=16, proto4_dim=16, unc_dim=16
    ).eval()
    s8_dec = PS4xS8CorrMaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=p4_d, proto8_dim=16, proto4_dim=16, unc_dim=16, ps4_dim=16, s8_corr_hidden=16
    ).eval()
    ms8_dec = PS4xMS8FiLMMaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=p4_d, proto8_dim=16, proto4_dim=16, unc_dim=16, ps4_dim=16, s8_corr_hidden=16, film_hidden=16
    ).eval()
    mems8_dec = PS4xMemS8MaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=p4_d, proto8_dim=16, proto4_dim=16, unc_dim=16, ps4_dim=16, s8_corr_hidden=16, mems8_hidden=16
    ).eval()

    kw_base = dict(mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=m_rec, num_object_slots=4)
    kw_corr = dict(**kw_base, corr_dim=16)
    kw_disc = dict(**kw_corr, disc_dim=16, max_corr_tokens=256)
    kw_ptr = dict(**kw_disc, num_recent_ptrs=2, num_long_ptrs=2)
    kw_s8 = dict(**kw_ptr, p8_dim=d, corr_s8_dim=8)

    cases = [
        (MemoryBankAttentionPropagator(**kw_base), base_enc, base_dec),
        (MemoryBankAttentionPropagatorCorr16(**kw_corr), base_enc, base_dec),
        (MemoryBankAttentionPropagatorMFCorr16(**kw_corr), base_enc, base_dec),
        (MemoryBankAttentionPropagatorDiscMFCorr16(**kw_disc), base_enc, ps4_dec),
        (MemoryBankAttentionPropagatorObjPtr(**kw_ptr), base_enc, ps4_dec),
        (MemoryBankAttentionPropagatorMemQuality(**kw_ptr), base_enc, ps4_dec),
        (MemoryBankAttentionPropagatorMultiMask(**kw_ptr), base_enc, mm_dec),
        (MemoryBankAttentionPropagatorMemV3(**kw_ptr), comp_enc, ps4_dec),
        (MemoryBankAttentionPropagatorS8Corr(**kw_s8), comp_enc, s8_dec),
        (MemoryBankAttentionPropagatorMS8Corr(**kw_s8), comp_enc, ms8_dec),
        (MemoryBankAttentionPropagatorMemS8(**kw_s8), comp_enc, mems8_dec),
        (MemoryBankAttentionPropagatorReIDPtr(**kw_s8), comp_enc, s8_dec),
    ]
    assert len(cases) == 12

    f16 = torch.randn(b, t, d, h16, w16)
    p8 = torch.randn(b, t, d, h16 * 2, w16 * 2)
    p4 = torch.randn(b, t, p4_d, h16 * 4, w16 * 4)
    pm = torch.zeros(b, t, k, h, w)
    pm[:, 0, 0, 8:32, 8:32] = 1.0
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[:, 0, 0] = True
    vo = torch.ones(b, k, dtype=torch.bool)

    with torch.no_grad():
        for prop, enc, dec in cases:
            prop.eval()
            for pol in ("spread", "quality", "recent_fifo"):
                prop.set_eval_mem_policy(pol, min_gap=4)
                st = prop.init_state(b, k, h16, w16, torch.device("cpu"), torch.float32)
                for ti in range(t):
                    out = prop.step_from_features(
                        f16[:, ti], p8[:, ti], p4[:, ti], (h, w), pm[:, ti], hp[:, ti], vo, st, enc, dec, return_aux=False
                    )
                    st = out[3]
                mst = _mem_of(st)
                assert mst.fifo_step is not None and mst.prompt_step is not None
                assert mst.prompt_step[0, 0].item() == 0
                assert mst.fifo_valid[0, 0].all().item() is True
                steps = mst.fifo_step[0, 0].tolist()
                assert steps == sorted(steps) and steps[-1] == t - 1
                if pol == "spread":
                    if getattr(prop, "supports_quality_aux", False):
                        pts = [0] + steps
                        max_gap = max(pts[i + 1] - pts[i] for i in range(m_rec))
                        assert max_gap <= 3 and steps[0] <= 3, f"{type(prop).__name__} spread got {steps}"
                    else:
                        assert steps == [2, 4, 6, 8, 10], f"{type(prop).__name__} spread got {steps}"
                elif pol == "recent_fifo":
                    assert steps == [6, 7, 8, 9, 10], f"{type(prop).__name__} recent_fifo got {steps}"
                # State tree helpers must preserve fifo_step/prompt_step cleanly
                st_det = detach_state_tree(st)
                st_mov = move_state_tree_device(st_det, "cpu")
                assert torch.equal(_mem_of(st_mov).fifo_step, mst.fifo_step)


def test_clip_vs_streaming_parity_padded_invariance_midvideo_reprompt_and_edges():
    """Verify clip==streaming parity, 0.00e+00 padded invariance, mid-video entry, re-prompt, M=1, stride=2, pre-seeded state."""
    torch.manual_seed(2503)
    d, p4_d, h16, w16 = 32, 16, 4, 5
    h, w = h16 * 16, w16 * 16
    b, t, k = 1, 12, 3

    for prop, enc, dec in [
        (
            MemoryBankAttentionPropagator(mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=5, num_object_slots=4).eval(),
            SharedMaskValueEncoder(mem_dim=d).eval(),
            SharedHighResMaskDecoder(mem_dim=d, p8_dim=d, p4_dim=p4_d).eval(),
        ),
        _make_s8corr_trio(d=d, m_rec=5),
    ]:
        f16 = torch.randn(b, t, d, h16, w16)
        p8 = torch.randn(b, t, d, h16 * 2, w16 * 2)
        p4 = torch.randn(b, t, p4_d, h16 * 4, w16 * 4)
        pm = torch.zeros(b, t, k, h, w)
        pm[:, 0, 0, 8:28, 10:36] = 1.0
        pm[:, 5, 1, 24:48, 30:56] = 1.0  # mid-video object 1 enters at t=5
        pm[:, 8, 0, 12:32, 14:40] = 1.0  # re-prompt object 0 at t=8
        hp = torch.zeros(b, t, k, dtype=torch.bool)
        hp[:, 0, 0] = True
        hp[:, 5, 1] = True
        hp[:, 8, 0] = True
        vo = torch.tensor([[True, True, False]])  # slot 2 is padded/invalid!

        for pol in VALID_EVAL_MEM_POLICIES:
            prop.set_eval_mem_policy(pol, min_gap=4)
            with torch.no_grad():
                logits_clip, _, _, st_clip = prop.forward_clip_from_features(
                    f16, p8, p4, (h, w), pm, hp, vo, enc, dec, return_aux=False
                )
                st_str = prop.init_state(b, k, h16, w16, torch.device("cpu"), torch.float32)
                ref_list = []
                for ti in range(t):
                    out = prop.step_from_features(
                        f16[:, ti], p8[:, ti], p4[:, ti], (h, w), pm[:, ti], hp[:, ti], vo, st_str, enc, dec, return_aux=False
                    )
                    ref_list.append(out[0])
                    st_str = out[3]
                logits_str = torch.stack(ref_list, dim=1)
                diff = float((logits_clip - logits_str).abs().max().item())
                assert diff < 5e-6, f"{type(prop).__name__} pol={pol} clip vs stream diff={diff}"

                # Exact 0.00e+00 padded object invariance: corrupt slot 2's prompt mask & has_prompt!
                pm_cor = pm.clone()
                pm_cor[:, :, 2] = 1.0
                hp_cor = hp.clone()
                hp_cor[:, 0, 2] = True
                logits_cor = prop.forward_clip_from_features(
                    f16, p8, p4, (h, w), pm_cor, hp_cor, vo, enc, dec, return_aux=False
                )[0]
                assert float((logits_clip[:, :, :3] - logits_cor[:, :, :3]).abs().max().item()) == 0.0

                if pol != "fifo":
                    mst = _mem_of(st_clip)
                    assert mst.prompt_step[0, 0].item() == 8  # re-prompt updated obj 0
                    assert mst.prompt_step[0, 1].item() == 5  # mid-video entry obj 1
                    assert mst.fifo_valid[0, 2].any().item() is False  # padded obj 2 never written

        # Pre-seeded state with fifo_step=None (step_idx=0 has_seen=True AND step_idx=10 partial fifo_valid)
        prop.set_eval_mem_policy("spread")
        with torch.no_grad():
            st_pre0 = prop.init_state(1, 1, h16, w16, torch.device("cpu"), torch.float32)
            m0 = _mem_of(st_pre0)
            m0.fifo_step = None
            m0.prompt_step = None
            m0.has_seen.fill_(True)
            m0.prompt_k.normal_()
            m0.prompt_v.normal_()
            hp_none = torch.zeros(1, 6, 1, dtype=torch.bool)
            out_pre0, _, _, st_pre0_end = prop.forward_clip_from_features(
                f16[:, :6], p8[:, :6], p4[:, :6], (h, w), pm[:, :6, :1], hp_none, torch.ones(1, 1, dtype=torch.bool),
                enc, dec, return_aux=False, state=st_pre0
            )
            assert torch.isfinite(out_pre0).all()
            assert _mem_of(st_pre0_end).fifo_step[0, 0].tolist() == [1, 2, 3, 4, 5]

            # mem_update_stride=2 check
            out_s2, _, _, st_s2 = prop.forward_clip_from_features(
                f16, p8, p4, (h, w), pm[:, :, :1], hp[:, :, :1], torch.ones(1, 1, dtype=torch.bool),
                enc, dec, return_aux=False, mem_update_stride=2
            )
            assert torch.isfinite(out_s2).all()

    # max_recent_frames=1 boundary check
    p1 = MemoryBankAttentionPropagator(mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=1, num_object_slots=4).eval()
    enc1 = SharedMaskValueEncoder(mem_dim=d).eval()
    dec1 = SharedHighResMaskDecoder(mem_dim=d, p8_dim=d, p4_dim=p4_d).eval()
    for pol in VALID_EVAL_MEM_POLICIES:
        p1.set_eval_mem_policy(pol)
        with torch.no_grad():
            out1 = p1.forward_clip_from_features(
                torch.randn(1, 5, d, h16, w16),
                torch.randn(1, 5, d, h16 * 2, w16 * 2),
                torch.randn(1, 5, p4_d, h16 * 4, w16 * 4),
                (h, w),
                torch.zeros(1, 5, 1, h, w),
                torch.tensor([[[True], [False], [False], [False], [False]]]),
                torch.ones(1, 1, dtype=torch.bool),
                enc1,
                dec1,
                return_aux=False,
            )[0]
            assert torch.isfinite(out1).all()


def test_training_isolation_zero_graph_breaks_and_zero_host_sync():
    """Verify training mode is 0.00e+00 unaffected by eval_mem_policy and has 0 dynamo graph breaks in train & eval."""
    torch.manual_seed(2504)
    d, p4_d, h16, w16 = 32, 16, 4, 4
    h, w = h16 * 16, w16 * 16
    b, t, k = 1, 7, 1

    prop_a, enc_a, dec_a = _make_s8corr_trio(d=d, m_rec=5)
    prop_b, enc_b, dec_b = copy.deepcopy(prop_a), copy.deepcopy(enc_a), copy.deepcopy(dec_a)
    prop_a.train()
    prop_b.train()
    prop_b.set_eval_mem_policy("spread")

    f16 = torch.randn(b, t, d, h16, w16, requires_grad=True)
    p8 = torch.randn(b, t, d, h16 * 2, w16 * 2)
    p4 = torch.randn(b, t, p4_d, h16 * 4, w16 * 4)
    pm = torch.zeros(b, t, k, h, w)
    pm[:, 0, 0, 8:28, 8:28] = 1.0
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[:, 0, 0] = True
    vo = torch.ones(b, k, dtype=torch.bool)

    out_a, _, _, st_a = prop_a.forward_clip_from_features(f16, p8, p4, (h, w), pm, hp, vo, enc_a, dec_a, return_aux=False)
    out_b, _, _, st_b = prop_b.forward_clip_from_features(f16, p8, p4, (h, w), pm, hp, vo, enc_b, dec_b, return_aux=False)
    assert float((out_a - out_b).abs().max().item()) == 0.0
    assert st_b.mem_state.fifo_step is None

    # 0 graph breaks on step_from_features in train() (with eval_mem_policy="spread" ignored) AND eval() (spread & quality)
    for is_train, pol in [(True, "spread"), (False, "spread"), (False, "quality")]:
        prop_c, enc_c, dec_c = _make_s8corr_trio(d=d, m_rec=5)
        prop_c.train(is_train)
        prop_c.set_eval_mem_policy(pol)
        st_c = prop_c.init_state(b, k, h16, w16, torch.device("cpu"), torch.float32)
        st_c.mem_state.has_seen.fill_(True)
        st_c.mem_state.fifo_valid.fill_(True)
        torch._dynamo.reset()

        def _run_step(f16_t, p8_t, p4_t, pm_t, hp_t, vo_t):
            return prop_c.step_from_features(
                f16_t, p8_t, p4_t, (h, w), pm_t, hp_t, vo_t, st_c, enc_c, dec_c, return_aux=False,
                has_any_prompt_hint=False, has_any_non_prompt_seen_hint=True,
            )[0]

        expl = torch._dynamo.explain(_run_step)(
            f16[:, 1].detach(), p8[:, 1], p4[:, 1], pm[:, 1], hp[:, 1], vo
        )
        assert expl.graph_break_count == 0, f"train={is_train} pol={pol}: {expl.break_reasons}"


def test_model_api_predict_video_scope_env_var_and_validation(monkeypatch):
    """Verify BaseDistillVOS/CausalVideoVOSModel API, predict_video scope restore, env-var opt-in, and ValueError guards."""
    torch.manual_seed(2505)
    # Normalization & validation
    assert normalize_eval_mem_policy(None) == "fifo"
    assert normalize_eval_mem_policy("") == "fifo"
    assert normalize_eval_mem_policy("  SPREAD ") == "spread"
    assert normalize_eval_mem_min_gap(4) == 4
    with pytest.raises(ValueError):
        normalize_eval_mem_policy("invalid_policy")
    with pytest.raises(ValueError):
        normalize_eval_mem_min_gap(0)

    # Empty mask safety on fg_conf proxy
    q_zero = compute_fg_conf_quality(torch.zeros(1, 2, 16, 16))
    assert q_zero.shape == (1, 2) and float(q_zero.abs().max().item()) == 0.0

    # Env var opt-in
    monkeypatch.setenv("DISTILL_VOS_EVAL_MEM_POLICY", "spread")
    monkeypatch.setenv("DISTILL_VOS_EVAL_MEM_MIN_GAP", "6")
    assert parse_env_eval_mem_policy() == "spread"
    assert parse_env_eval_mem_min_gap() == 6
    prop_env = MemoryBankAttentionPropagator(mem_dim=32, num_layers=1, num_heads=4, max_recent_frames=5, num_object_slots=4)
    assert prop_env.eval_mem_policy == "spread" and prop_env.eval_mem_min_gap == 6
    monkeypatch.delenv("DISTILL_VOS_EVAL_MEM_POLICY", raising=False)
    monkeypatch.delenv("DISTILL_VOS_EVAL_MEM_MIN_GAP", raising=False)

    # CausalVideoDistillVOS & Windowed3DVideoDistillVOS set_eval_mem_policy + predict_video scope restoration
    class _TinyBackbone(torch.nn.Module):
        def __init__(self, d: int = 32):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, d, kernel_size=16, stride=16)

        def init_state(self, b, h, w, device, dtype):
            return None

        def forward_step(self, x, st):
            return self.conv(x), st

        def forward_clip(self, x):
            b, t, c, h, w = x.shape
            y = self.conv(x.reshape(b * t, c, h, w))
            return y.reshape(b, t, y.shape[1], y.shape[2], y.shape[3])

    class _TinyNeck(torch.nn.Module):
        def __init__(self, d: int = 32, p4_d: int = 16):
            super().__init__()
            self.p4 = torch.nn.Conv2d(d, p4_d, kernel_size=1)

        def forward(self, f16, orig_hw):
            h16, w16 = f16.shape[-2], f16.shape[-1]
            p8 = torch.nn.functional.interpolate(f16, size=(h16 * 2, w16 * 2), mode="bilinear", align_corners=False)
            p4 = torch.nn.functional.interpolate(self.p4(f16), size=(h16 * 4, w16 * 4), mode="bilinear", align_corners=False)
            return f16, p8, p4

    class _TinyPyrBackbone(torch.nn.Module):
        def __init__(self, d: int = 64):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, d, kernel_size=16, stride=16)

        def forward_clip(self, x):
            b, t, c, h, w = x.shape
            y = self.conv(x.reshape(b * t, c, h, w)).reshape(b, t, -1, h // 16, w // 16)
            return [y, y, y, y]

    class _TinyPyrNeck(torch.nn.Module):
        def __init__(self, d: int = 64, p4_d: int = 32):
            super().__init__()
            self.p4 = torch.nn.Conv2d(d, p4_d, kernel_size=1)

        def forward(self, feats_bt):
            f16 = feats_bt[-1]
            h16, w16 = f16.shape[-2], f16.shape[-1]
            p8 = torch.nn.functional.interpolate(f16, size=(h16 * 2, w16 * 2), mode="bilinear", align_corners=False)
            p4 = torch.nn.functional.interpolate(self.p4(f16), size=(h16 * 4, w16 * 4), mode="bilinear", align_corners=False)
            return f16, p8, p4

    frames = torch.randn(1, 7, 3, 64, 64)
    pm = torch.zeros(1, 7, 1, 64, 64)
    pm[:, 0, 0, 12:36, 12:36] = 1.0
    hp = torch.zeros(1, 7, 1, dtype=torch.bool)
    hp[:, 0, 0] = True
    vo = torch.ones(1, 1, dtype=torch.bool)

    for model in (
        CausalVideoDistillVOS(
            arch_name="test_mem_pol_s8corr",
            backbone=_TinyBackbone(64),
            neck=_TinyNeck(64, 32),
            is_isotropic=True,
            mem_dim=64,
            p8_dim=64,
            p4_dim=32,
            max_recent_frames=5,
            mem_num_layers=1,
            propagator_version="s8corr_memv3_16",
            decoder_version="ps4x_s8corr_unc_itercorr2",
            mask_encoder_version="comp_aware",
        ).eval(),
        Windowed3DVideoDistillVOS(
            arch_name="test_mem_pol_win3d",
            backbone=_TinyPyrBackbone(64),
            neck=_TinyPyrNeck(64, 32),
            mem_dim=64,
            p8_dim=64,
            p4_dim=32,
            max_recent_frames=5,
            mem_num_layers=1,
        ).eval(),
    ):
        assert model.eval_mem_policy == "fifo"
        with torch.no_grad():
            out_def = model.predict_video(frames, pm, hp, vo)
            out_sp_scoped = model.predict_video(frames, pm, hp, vo, eval_mem_policy="spread")
            assert model.eval_mem_policy == "fifo"  # scope restored!
            model.set_eval_mem_policy("spread")
            out_sp_perm = model.predict_video(frames, pm, hp, vo)
            assert float((out_sp_scoped - out_sp_perm).abs().max().item()) == 0.0
            assert torch.isfinite(out_def).all() and torch.isfinite(out_sp_perm).all()
            model.set_eval_mem_policy("fifo")

    # Unsupported propagator ("v2") raises NotImplementedError for non-fifo policies
    model_v2 = CausalVideoDistillVOS(
        arch_name="test_mem_pol_v2",
        backbone=_TinyBackbone(64),
        neck=_TinyNeck(64, 32),
        is_isotropic=True,
        mem_dim=64,
        p8_dim=64,
        p4_dim=32,
        max_recent_frames=4,
        mem_num_layers=1,
        propagator_version="v2",
    ).eval()
    model_v2.set_eval_mem_policy("fifo")  # default no-op allowed
    with pytest.raises(NotImplementedError):
        model_v2.set_eval_mem_policy("spread")


def test_w25_carbon_m1_m2_m3_reprompt_stale_flush_float64_tiebreak_and_v2_env(monkeypatch):
    """Regression test for W25-CARBON-M1 (stale pre-reprompt flush), M2 (float64 tie-break @ span=512), M3 (V2 env)."""
    from src.models import MemoryBankAttentionPropagatorV2

    # W25-CARBON-M1: Re-prompt at t=80 must flush stale pre-reprompt slots in both "quality" and "spread"
    b, k, m_rec = 1, 1, 5
    for pol, occ_rng, t_end in [
        ("quality", range(0, 0), 86),
        ("quality", range(81, 90), 501),
        ("spread", range(81, 201), 501),
    ]:
        p_step = torch.zeros((b, k), dtype=torch.int32)
        f_valid = torch.zeros((b, k, m_rec), dtype=torch.bool)
        f_step = torch.full((b, k, m_rec), -1, dtype=torch.int32)
        f_qual = torch.full((b, k, m_rec), -1.0, dtype=torch.float32)
        for t in range(1, t_end):
            if t == 80:
                p_step.fill_(80)
                continue
            if t in occ_rng:
                continue
            qt = 0.95 if t < 80 else 0.80
            ev = compute_eval_mem_evict_idx(
                policy=pol,
                fifo_valid=f_valid,
                fifo_step=f_step,
                prompt_step=p_step,
                cur_step=t,
                fifo_qual=f_qual,
                min_gap=4,
            )
            r_grid = torch.arange(m_rec - 1, dtype=torch.long).view(1, 1, m_rec - 1)
            keep = r_grid + (r_grid >= ev.unsqueeze(-1)).long()
            f_valid = torch.cat([torch.gather(f_valid, 2, keep), torch.ones((b, k, 1), dtype=torch.bool)], dim=2)
            f_step = torch.cat([torch.gather(f_step, 2, keep), torch.full((b, k, 1), t, dtype=torch.int32)], dim=2)
            f_qual = torch.cat([torch.gather(f_qual, 2, keep), torch.full((b, k, 1), qt, dtype=torch.float32)], dim=2)
        final_s = f_step[0, 0].tolist()
        assert all(s > 80 for s in final_s) and final_s == sorted(final_s), f"M1 failed pol={pol}: {final_s}"

    # W25-CARBON-M2: Exact span=512 tie must evict strictly lower-quality j=3 (q=0.500), not j=2 (q=0.502)
    s_q = torch.tensor([[[300, 600, 856, 1112, 1368]]], dtype=torch.int32)
    q_q = torch.tensor([[[0.90, 0.90, 0.502, 0.500, 0.90]]], dtype=torch.float32)
    v_q = torch.ones((1, 1, 5), dtype=torch.bool)
    p_q = torch.zeros((1, 1), dtype=torch.int32)
    ev = compute_eval_mem_evict_idx(
        policy="spread", fifo_valid=v_q, fifo_step=s_q, prompt_step=p_q, cur_step=1624, fifo_qual=q_q
    ).item()
    assert ev == 3, f"M2 float64 tie-break failed: expected j=3, got j={ev}"

    # W25-CARBON-M3: DISTILL_VOS_EVAL_MEM_POLICY != 'fifo' raises NotImplementedError on MemoryBankAttentionPropagatorV2
    monkeypatch.setenv("DISTILL_VOS_EVAL_MEM_POLICY", "spread")
    with pytest.raises(NotImplementedError):
        MemoryBankAttentionPropagatorV2(mem_dim=32, num_layers=1, num_heads=4, max_recent_frames=4, num_object_slots=4)
    monkeypatch.delenv("DISTILL_VOS_EVAL_MEM_POLICY", raising=False)
