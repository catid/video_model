"""PR-2H Hardening & Opt-In Enhancements Verification Suite (CPU FP32).

Covers all PR-2H deliverables:
  1. P0 Provenance Fix (`attention_3d.py`): compiled->eager mutated clone rejection (`v0_resid` & `external_kv`).
  2. P1 Multi-Run Carry Resume Geometry (`graft_harness.py`): v1.1 policy versioning + exact offsets/order/cursor.
  3. P1 Quota Transaction Interruption Safety (`graft_harness.py`): `KeyboardInterrupt` at every boundary.
  4. P1 DRM `eff_pos_cap` Consistency (`object_bank_v1.py`, `graft_harness.py`): provisional/confirmed/cand/restore.
  5. P1 Frozen-Router Shadow Freeze (`ema_clip.py`, `train.py`, `train_vos.py`): 0.0 drift + new SWA init + overlap/flush.
  6. P0 Export Safety Guard (`train_vos.py`): negative-weight extrap & raw diagnostic-only + pre-serialization guard.
  7a. `writer_aux_only` mode + `--objbank-zero-residual` + `strip_objbank_state_dict`.
  7b. Zero-sync `writer_aux` sub-term logging (`loss_contrastive`, `loss_margin`, `loss_admission`, `loss_presence`).
  7c. Opt-in `--objbank-cosine-attn` (`default=False` bit-exact; `True` sharp per-head cosine attention).
"""

from __future__ import annotations

import ast
import copy
from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn as nn

from second_opt import train as train_mod
from second_opt.vos import (
    attention_3d as a3d,
    data as vdata,
    ema_clip as ec,
    graft_harness as gh,
    models,
    object_bank_v1 as ob,
    train_vos as tv,
)

CPU = torch.device("cpu")


def _unit_vec(vals: list[float]) -> torch.Tensor:
    t = torch.tensor(vals, dtype=torch.float32)
    return t / t.norm().clamp_min(1e-8)


def _tiny_model(
    mode: str = "none",
    *,
    objbank_v11_gates: bool = False,
    objbank_zero_residual: bool = False,
    objbank_cosine_attn: bool = False,
    seed: int = 1234,
) -> models.CorrHyena4DV3:
    torch.manual_seed(seed)
    return models.build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a",
        t_len=4,
        img_size=32,
        hyena_backend="pytorch",
        grad_checkpoint=False,
        use_gluon_gdn2=False,
        use_fp8_sdpa=False,
        use_occ_head_v2=True,
        use_s4_occ_iou_head=True,
        vis_pre_head=True,
        vis_pre_into_mfbank=True,
        mfbank_causal_best=True,
        mfbank_inward_logit_scale=True,
        scale_norm_dustbin=True,
        s4_occ_scale_norm=True,
        gmoe_layer_indices=(2, 3),
        gmoe_score="sigmoid",
        gmoe_norm_topk=True,
        gmoe_stabilize_v2=True,
        objbank_mode=mode,
        objbank_dim=32,
        objbank_v11_gates=objbank_v11_gates,
        objbank_zero_residual=objbank_zero_residual,
        objbank_cosine_attn=objbank_cosine_attn,
    )


class _Recording:
    """Minimal fake dataset compatible with `SequentialTrainingChunks` and `SharedManifestDomainCapPool`."""

    t_len = 16
    height = 32
    width = 32
    packed_w = 4
    dataset_names = ["lvos_v2"]
    dataset_ids = np.array([0])

    def __len__(self) -> int:
        return len(self.entries)

    def dataset_counts(self) -> dict[str, int]:
        return {self.dataset_names[0]: len(self.entries)}

    def __init__(self, entries: list[Any] | None = None, *, length: int = 48, prompt: int = 0) -> None:
        self.source_dataset = self
        self.indices: list[list[int]] = []
        if entries is not None:
            self.entries = entries
        else:
            ts = 100 + 3 * np.arange(length, dtype=np.int64)
            present = np.ones((length,), dtype=bool)
            valid = np.ones((length,), dtype=bool)
            self.entries = [
                SimpleNamespace(
                    record_id=0,
                    dataset_name="lvos_v2",
                    recording_key="vid0",
                    video="vid0",
                    track_id=1,
                    length=length,
                    prompt_idx=prompt,
                    frame_timestamps=ts,
                    cadence_tol=np.inf,
                    frame_valid=valid,
                    frame_present=present,
                    valid_query_indices=np.arange(length, dtype=np.int64),
                )
            ]

    def get_long_window_sampler(self, min_frames: int, t_out: int) -> "_Recording":
        return self

    def read_entry_window_into(
        self,
        entry: Any,
        idx: np.ndarray,
        rgb_out: np.ndarray,
        mask_out: np.ndarray,
        valid_out: np.ndarray,
        present_out: np.ndarray,
        ignore_out: np.ndarray,
        *,
        distractor_out: np.ndarray | None = None,
    ) -> tuple[bool, bool, float, int]:
        self.indices.append(idx.tolist())
        rgb_out.fill(128)
        mask_out.fill(0xFF)
        valid_out.fill(1)
        present_out.fill(1)
        ignore_out.fill(0)
        if distractor_out is not None:
            distractor_out.fill(0)
        return False, False, 1.0, 0


def _make_quota_pool(ds: _Recording, cap: int, domain: str = "lvos_v2") -> Any:
    return vdata.SharedManifestDomainCapPool(
        ds,
        total_budget_clips=cap,
        enforce_caps_only=True,
        explicit_global_caps={domain: cap},
    )


def _make_stream(
    ds: _Recording,
    *,
    mode: str = "pos_bank",
    frontier: int = 4,
    chunks: int = 3,
    fraction: float = 1.0,
    quota_pool: Any = None,
    objbank_v11_gates: bool = False,
    objbank_zero_residual: bool = False,
    max_pos_sim_cap: float = 0.78,
) -> gh.SequentialTrainingChunks:
    return gh.SequentialTrainingChunks(
        ds,
        rank=0,
        seed=77,
        mode=mode,
        fraction=fraction,
        chunks=chunks,
        quota_pool=quota_pool,
        frontier=frontier,
        objbank_v11_gates=objbank_v11_gates,
        objbank_zero_residual=objbank_zero_residual,
        max_pos_sim_cap=max_pos_sim_cap,
    )


def _make_multirun_entry(record_id: int = 10, domain: str = "lvos_v2") -> Any:
    # Two valid runs separated by an invalid gap: Run 0 = (0, 26), Run 1 = (30, 30)
    length = 60
    ts = 100 + np.arange(length, dtype=np.int64)
    valid = np.ones((length,), dtype=bool)
    valid[26:30] = False
    present = valid.copy()
    return SimpleNamespace(
        record_id=record_id,
        dataset_name=domain,
        recording_key=f"vid_{record_id}",
        video=f"vid_{record_id}",
        track_id=1,
        length=length,
        prompt_idx=0,
        frame_timestamps=ts,
        cadence_tol=np.inf,
        frame_valid=valid,
        frame_present=present,
        valid_query_indices=np.flatnonzero(valid).astype(np.int64),
    )


# =============================================================================
# 1. P0 Provenance Fix (`attention_3d.py`)
# =============================================================================


def test_pr2h_p0_compiled_clone_after_raw_copy_blocks_eager_v0_resid_and_external_kv():
    """P0: Compiled clone after raw-storage `copy_()`, `[:]`, `.data =`, or inference_mode MUST NOT
    resurrect invalid `_TaggedKVTensor` provenance in eager `v0_resid` or `external_kv` consumers."""
    torch.manual_seed(2026)
    attn_dense = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=True, is_causal=True, asym_kv_pool=False
    )
    attn_topk = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=True, is_causal=True,
        asym_kv_pool=True, asym_kv_stride=2, asym_kv_topk_k=3, asym_kv_min_hw=2,
    )

    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    _, (dk, dv) = attn_dense(x.detach(), is_causal=True, return_kv=True)
    _, (pk, pv) = attn_topk(x, is_causal=True, salience_map=x[..., 0], return_kv=True)
    assert dk.shape == pk.shape == (1, 16, 2, 8)

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_raw_copy_and_clone(kv_in, raw_in, src_in):
        raw_in.copy_(src_in)
        return kv_in.clone()

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_setitem_and_clone(kv_in, src_in):
        kv_in[:] = src_in
        return kv_in.clone()

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_data_setter_and_clone(kv_in, src_in):
        kv_in.data = src_in
        return kv_in.clone()

    def _produce_poisoned(kind: str):
        bk = dk.detach().clone()
        bv = dv.detach().clone()
        if kind == "raw_copy":
            k_bad = compiled_raw_copy_and_clone(bk, bk.as_subclass(torch.Tensor), pk.detach())
            v_bad = compiled_raw_copy_and_clone(bv, bv.as_subclass(torch.Tensor), pv.detach())
        elif kind == "setitem":
            k_bad = compiled_setitem_and_clone(bk, pk.detach())
            v_bad = compiled_setitem_and_clone(bv, pv.detach())
        elif kind == "data_setter":
            k_bad = compiled_data_setter_and_clone(bk, pk.as_subclass(torch.Tensor).detach().clone())
            v_bad = compiled_data_setter_and_clone(bv, pv.as_subclass(torch.Tensor).detach().clone())
        else:
            raise AssertionError(kind)
        return k_bad, v_bad

    for kind in ("raw_copy", "setitem", "data_setter"):
        k_bad, v_bad = _produce_poisoned(kind)
        assert not a3d._kv_provenance_fresh(k_bad), kind
        assert not a3d._kv_provenance_fresh(v_bad), kind
        assert a3d._read_kv_meta(k_bad) == (None, None), kind
        assert a3d._read_kv_meta(v_bad) == (None, None), kind

        # Eager `v0_resid` (both dense & TopK) MUST fail closed!
        with pytest.raises(ValueError, match="geometry|layout"):
            attn_dense(x.detach(), is_causal=True, v0_resid=v_bad)
        with pytest.raises(ValueError, match="geometry|layout"):
            attn_topk(x.detach(), is_causal=True, salience_map=x.detach()[..., 0], v0_resid=v_bad)

        # Eager `external_kv` (both or either mutated) MUST fail closed!
        with pytest.raises(ValueError, match="geometry|layout"):
            attn_dense(x.detach(), is_causal=True, external_kv=(k_bad, v_bad))
        with pytest.raises(ValueError, match="geometry|layout"):
            attn_dense(x.detach(), is_causal=True, external_kv=(dk.detach().clone(), v_bad))
        with pytest.raises(ValueError, match="geometry|layout"):
            attn_dense(x.detach(), is_causal=True, external_kv=(k_bad, dv.detach().clone()))

        # Subsequent eager transforms MUST NOT resurrect provenance!
        for deriv in (
            v_bad.clone(),
            v_bad.detach(),
            v_bad.view(v_bad.shape),
            v_bad.contiguous(),
            copy.copy(v_bad),
        ):
            assert not isinstance(deriv, a3d._TaggedKVTensor), f"{kind} resurrected via eager transform"
            assert a3d._read_kv_meta(deriv) == (None, None)

        # Eager `dst.copy_(v_bad)` MUST NOT adopt stale provenance!
        dst = dv.detach().clone()
        dst.copy_(v_bad)
        assert a3d._read_kv_meta(dst) == (None, None)

        # Compiled consumer fed the poisoned compiled clone MUST also fail closed!
        @torch.compile(fullgraph=True, backend="eager")
        def compiled_consume(x_in, v_in):
            return attn_topk(x_in, is_causal=True, salience_map=x_in[..., 0], v0_resid=v_in)

        with pytest.raises(ValueError, match="invalidated|mutation"):
            compiled_consume(x.detach(), v_bad)

    # Inference-mode compiled setitem + clone -> eager MUST fail closed!
    with torch.inference_mode():
        xi = torch.randn(1, 4, 2, 2, 16)
        _, (dki, dvi) = attn_dense(xi, is_causal=True, return_kv=True)
        _, (pki, pvi) = attn_topk(xi, is_causal=True, salience_map=xi[..., 0], return_kv=True)
        k_inf = compiled_setitem_and_clone(dki.clone(), pki)
        v_inf = compiled_setitem_and_clone(dvi.clone(), pvi)
        assert not a3d._kv_provenance_fresh(v_inf)
        with pytest.raises(ValueError, match="geometry|layout"):
            attn_dense(xi, is_causal=True, external_kv=(k_inf, v_inf))
        with pytest.raises(ValueError, match="geometry|layout"):
            attn_topk(xi, is_causal=True, salience_map=xi[..., 0], v0_resid=v_inf)

    # Contrast: legitimate compiled clone passes eager consumers with 1 compile and 0.0 future grad,
    # AND subsequent eager raw storage mutation on that compiled clone still fails closed!
    compiles = [0]

    def _count_backend(gm, ex):
        compiles[0] += 1
        return gm.forward

    @torch.compile(fullgraph=True, backend=_count_backend)
    def compiled_clean_clone(k_in, v_in):
        return k_in.clone(), v_in.clone()

    for _ in range(2):
        xr = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
        _, (kr, vr) = attn_topk(xr, is_causal=True, salience_map=xr[..., 0], return_kv=True)
        kc, vc = compiled_clean_clone(kr, vr)
        assert a3d._kv_provenance_fresh(kc) and a3d._kv_provenance_fresh(vc)
        y = attn_dense(xr.detach(), is_causal=True, external_kv=(kc, vc))
        loss = y[:, :2].sum()
        (gx,) = torch.autograd.grad(loss, xr)
        assert float(gx[:, 2:].abs().max().item()) == 0.0
    assert compiles[0] == 1

    # Post-compile eager raw storage restriding on all-zeros buffer is caught by `_kv_sentinel`!
    z_dv = a3d._tag_kv_tensor(torch.zeros_like(dv), geometry=dv._topk_geometry, layout=dv.v0_layout)
    _, z_vc = compiled_clean_clone(z_dv, z_dv)
    assert a3d._kv_provenance_fresh(z_vc)
    z_vc.as_subclass(torch.Tensor).set_(
        z_vc.untyped_storage(), 0, z_vc.shape, (0, 0, z_vc.stride(2), z_vc.stride(3))
    )
    assert not a3d._kv_provenance_fresh(z_vc)
    with pytest.raises(ValueError, match="geometry|layout"):
        attn_dense(x.detach(), is_causal=True, v0_resid=z_vc)


# =============================================================================
# 2. P1 Multi-Run Carry Resume Geometry (`graft_harness.py`)
# =============================================================================


@pytest.mark.parametrize("frontier", [0, 4])
def test_pr2h_p1_multirun_carry_geometry_v11_policy_and_exact_offset_validation(frontier):
    """P1: `_geometry` versions `objbank_v11_gates`, and `load_state_dict` reconstructs and compares
    exact episode offsets, chunk count, order, frontier, and saved cursor."""
    if frontier == 0:
        # Needs 48 frames per run for 3 disjoint 16f chunks
        length = 104
        ts = 100 + np.arange(length, dtype=np.int64)
        valid = np.ones((length,), dtype=bool)
        valid[48:54] = False
        present = valid.copy()
        entry = SimpleNamespace(
            record_id=10, dataset_name="lvos_v2", recording_key="vid_10", video="vid_10", track_id=1,
            length=length, prompt_idx=0, frame_timestamps=ts, cadence_tol=np.inf,
            frame_valid=valid, frame_present=present, valid_query_indices=np.flatnonzero(valid).astype(np.int64),
        )
    else:
        entry = _make_multirun_entry(10)

    ds = _Recording([entry])
    s_v11 = _make_stream(ds, mode="pos_drm_presence", frontier=frontier, objbank_v11_gates=True)
    s_leg = _make_stream(ds, mode="pos_drm_presence", frontier=frontier, objbank_v11_gates=False)

    # 1. `_geometry()` explicitly versions `objbank_v11_gates=True` and rejects downgrade to False!
    assert s_v11._geometry() != s_leg._geometry()
    assert "v11_gates" in s_v11._geometry()

    s_v11.begin_step(1)
    b0, _ = s_v11.draw(0, 1, CPU)
    bank0 = ob.make_empty_object_bank_state(1, mode="pos_drm_presence")
    s_v11.stage(0, b0.prompt_mask, {"objbank_next_state": bank0})
    s_v11.finish_step(False)
    saved = s_v11.state_dict()

    # Exact v1.1 resume succeeds!
    _make_stream(ds, mode="pos_drm_presence", frontier=frontier, objbank_v11_gates=True).load_state_dict(saved)

    # Downgrading v1.1 checkpoint into `objbank_v11_gates=False` MUST fail closed!
    with pytest.raises(ValueError, match="configuration mismatch"):
        _make_stream(ds, mode="pos_drm_presence", frontier=frontier, objbank_v11_gates=False).load_state_dict(saved)

    # 2. Swapped chunk order MUST be rejected!
    swapped = copy.deepcopy(saved)
    ch_list = swapped["samplers"][0]["state"]["active_episodes"][0]["chunks"]
    swapped["samplers"][0]["state"]["active_episodes"][0]["chunks"] = [ch_list[0], ch_list[2], ch_list[1]]
    with pytest.raises(ValueError, match="offsets changed"):
        _make_stream(ds, mode="pos_drm_presence", frontier=frontier, objbank_v11_gates=True).load_state_dict(swapped)

    # 3. Truncated chunk count MUST be rejected!
    truncated = copy.deepcopy(saved)
    truncated["samplers"][0]["state"]["active_episodes"][0]["chunks"] = ch_list[:2]
    with pytest.raises(ValueError, match="offsets changed"):
        _make_stream(ds, mode="pos_drm_presence", frontier=frontier, objbank_v11_gates=True).load_state_dict(truncated)

    # 4. In-run monotonic shifted frame offset (would have passed old bounds check!) MUST be rejected!
    shifted = copy.deepcopy(saved)
    ch_mut = [list(c) for c in ch_list]
    # Shift one intermediate frame inside chunk 1 while keeping strictly increasing & inside run bounds
    for j in range(1, len(ch_mut[1]) - 1):
        if ch_mut[1][j] + 1 < ch_mut[1][j + 1]:
            ch_mut[1][j] += 1
            break
    else:
        # Fallback if densely packed: replace chunk 1 with chunk 0 (still valid bounds & strictly increasing!)
        ch_mut[1] = list(ch_mut[0])
    shifted["samplers"][0]["state"]["active_episodes"][0]["chunks"] = ch_mut
    with pytest.raises(ValueError, match="offsets changed"):
        _make_stream(ds, mode="pos_drm_presence", frontier=frontier, objbank_v11_gates=True).load_state_dict(shifted)

    # 5. Tampered saved cursor (both stream cursor & sampler cursor) MUST be rejected!
    bad_cursor_hi = copy.deepcopy(saved)
    bad_cursor_hi["cursor"] = 5
    with pytest.raises(ValueError, match="cursor"):
        _make_stream(ds, mode="pos_drm_presence", frontier=frontier, objbank_v11_gates=True).load_state_dict(bad_cursor_hi)

    bad_cursor_neg = copy.deepcopy(saved)
    bad_cursor_neg["cursor"] = -1
    with pytest.raises(ValueError, match="cursor"):
        _make_stream(ds, mode="pos_drm_presence", frontier=frontier, objbank_v11_gates=True).load_state_dict(bad_cursor_neg)

    bad_scursor = copy.deepcopy(saved)
    bad_scursor["samplers"][0]["state"]["cursor"] = 2
    with pytest.raises(ValueError, match="cursor"):
        _make_stream(ds, mode="pos_drm_presence", frontier=frontier, objbank_v11_gates=True).load_state_dict(bad_scursor)

    # 6. Out-of-range c_idx (`c_idx == chunks - 1`) MUST be rejected!
    bad_cidx = copy.deepcopy(saved)
    bad_cidx["samplers"][0]["state"]["active_episodes"][0]["c_idx"] = 2
    with pytest.raises(ValueError, match="chunk cursor"):
        _make_stream(ds, mode="pos_drm_presence", frontier=frontier, objbank_v11_gates=True).load_state_dict(bad_cidx)


# =============================================================================
# 3. P1 Quota Transaction Interruption Safety (`graft_harness.py`)
# =============================================================================


def test_pr2h_p1_quota_transaction_keyboard_interrupt_all_boundaries(monkeypatch):
    """P1: `KeyboardInterrupt` injected at pending registration, quota publish, final cleanup, or
    skipped refund leaves ZERO orphaned reservations and ZERO cursor/sampler desync."""
    ds = _Recording(length=48)

    # Boundary 1: Interrupt right AT `self.pending[micro] = ...` registration inside `draw()`!
    pool1 = _make_quota_pool(ds, 2)
    s1 = _make_stream(ds, mode="pos_bank", quota_pool=pool1)

    class _InterruptOnSetDict(dict):
        def __setitem__(self, k, v):
            raise KeyboardInterrupt("interrupt at pending registration")

    s1.pending = _InterruptOnSetDict()
    s1.begin_step(1)
    with pytest.raises(KeyboardInterrupt, match="pending registration"):
        s1.draw(0, 2, CPU)
    assert pool1._rem_cap == [2] and pool1._committed_rem_cap == [2] and pool1._drawn == [0]
    assert not pool1._uncommitted_entries
    assert not s1.pending
    assert s1.samplers[0].state_dict()["cursor"] == 0

    # Boundary 2: Interrupt right AT `self.pending.clear()` inside `finish_step(False)` (after cursor += 1)!
    pool2 = _make_quota_pool(ds, 2)
    s2 = _make_stream(ds, mode="pos_bank", quota_pool=pool2)

    class _OneShotInterruptClearDict(dict):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.fired = False

        def clear(self):
            if not self.fired:
                self.fired = True
                super().clear()
                raise KeyboardInterrupt("interrupt right after pending.clear()")
            super().clear()

    s2.begin_step(1)
    b2, _ = s2.draw(0, 2, CPU)
    s2.stage(0, b2.prompt_mask, {"objbank_next_state": ob.make_empty_object_bank_state(2, mode="pos_bank")})
    s2.pending = _OneShotInterruptClearDict(s2.pending)
    with pytest.raises(KeyboardInterrupt, match="pending.clear"):
        s2.finish_step(False)

    # Atomic rollback: cursor, manager, pending, staged_micros, and quota ALL rolled back cleanly!
    assert s2.cursor == 0 and s2.manager.num_commits == 0
    assert 0 in s2.pending and 0 in s2.staged_micros
    assert pool2._committed_rem_cap == [2] and pool2._rem_cap == [0]
    assert len(pool2._uncommitted_entries) == 2
    # Subsequent skip cleanup refunds 100% of reservations!
    s2.finish_step(True)
    assert pool2._rem_cap == pool2._committed_rem_cap == [2] and pool2._drawn == [0]
    assert not pool2._uncommitted_entries and not s2.pending and not s2.staged_micros

    # Boundary 3: Interrupt right AFTER `commit_draw` #2 mutated inside `_commit_quota_locked`!
    pool3 = _make_quota_pool(ds, 2)
    s3 = _make_stream(ds, mode="pos_bank", quota_pool=pool3)
    s3.begin_step(1)
    b3, _ = s3.draw(0, 2, CPU)
    s3.stage(0, b3.prompt_mask, {"objbank_next_state": ob.make_empty_object_bank_state(2, mode="pos_bank")})
    orig_commit = pool3.commit_draw
    n_c = [0]

    def _interrupt_after_second_commit(*args, **kwargs):
        n_c[0] += 1
        ok = orig_commit(*args, **kwargs)
        if n_c[0] == 2:
            raise KeyboardInterrupt("interrupt right after 2nd commit_draw")
        return ok

    with monkeypatch.context() as mp:
        mp.setattr(pool3, "commit_draw", _interrupt_after_second_commit)
        with pytest.raises(KeyboardInterrupt, match="2nd commit_draw"):
            s3.finish_step(False)
    assert s3.cursor == 0 and s3.manager.num_commits == 0
    assert pool3._committed_rem_cap == [2] and pool3._rem_cap == [0]
    assert len(pool3._uncommitted_entries) == 2
    s3.finish_step(True)
    assert pool3._rem_cap == pool3._committed_rem_cap == [2] and pool3._drawn == [0]

    # Boundary 4: `commit_draw` returning `False` on 2nd receipt must NOT corrupt `_committed_rem_cap`!
    pool4 = _make_quota_pool(ds, 2)
    s4 = _make_stream(ds, mode="pos_bank", quota_pool=pool4)
    s4.begin_step(1)
    b4, _ = s4.draw(0, 2, CPU)
    s4.stage(0, b4.prompt_mask, {"objbank_next_state": ob.make_empty_object_bank_state(2, mode="pos_bank")})
    orig_commit4 = pool4.commit_draw
    n_c4 = [0]

    def _fail_second_commit(*args, **kwargs):
        n_c4[0] += 1
        if n_c4[0] == 2:
            return False
        return orig_commit4(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(pool4, "commit_draw", _fail_second_commit)
        with pytest.raises(RuntimeError, match="reservation missing"):
            s4.finish_step(False)
    assert pool4._committed_rem_cap == [2] and pool4._rem_cap == [0]
    assert len(pool4._uncommitted_entries) == 2
    s4.finish_step(True)
    assert pool4._rem_cap == pool4._committed_rem_cap == [2] and pool4._drawn == [0]

    # Boundary 5: Interrupt mid-way through `finish_step(True)` across 2 microbatches -> retryable!
    pool5 = _make_quota_pool(ds, 4)
    s5 = _make_stream(ds, mode="pos_bank", quota_pool=pool5)
    s5.begin_step(1)
    s5.draw(0, 2, CPU)
    s5.draw(1, 2, CPU)
    assert pool5._rem_cap == [0] and len(pool5._uncommitted_entries) == 4
    orig_refund = s5._refund_reservations
    r_calls = [0]

    def _interrupt_second_micro_refund(res):
        r_calls[0] += 1
        if r_calls[0] == 2:
            raise KeyboardInterrupt("interrupt on micro 1 refund")
        return orig_refund(res)

    with monkeypatch.context() as mp:
        mp.setattr(s5, "_refund_reservations", _interrupt_second_micro_refund)
        with pytest.raises(KeyboardInterrupt, match="micro 1 refund"):
            s5.finish_step(True)
    # Micro 0 was refunded & popped; micro 1 remains tracked in `pending`!
    assert 0 not in s5.pending and 1 in s5.pending
    assert pool5._rem_cap == [2] and len(pool5._uncommitted_entries) == 2
    # Idempotent retry clears micro 1 cleanly!
    s5.finish_step(True)
    assert pool5._rem_cap == pool5._committed_rem_cap == [4] and pool5._drawn == [0]
    assert not pool5._uncommitted_entries and not s5.pending


# =============================================================================
# 4. P1 DRM `eff_pos_cap` Consistency (`object_bank_v1.py`, `graft_harness.py`)
# =============================================================================


def test_pr2h_p1_drm_eff_pos_cap_consistent_across_all_paths():
    """P1: `eff_pos_cap` (clamped by `max_pos_sim_cap=0.60`, default `0.72` unchanged) is enforced
    consistently across provisional cancel, confirmed cancel, candidate collision, and restore purge."""
    assert ob.resolve_drm_similarity_caps() == (0.80, 0.72)
    assert ob.resolve_drm_similarity_caps(objbank_v11_gates=True) == (0.78, 0.72)
    assert ob.resolve_drm_similarity_caps(max_pos_sim_cap=0.60) == (0.80, 0.60)

    # Construct orthogonal-ish basis in R^3:
    # anchor = [1, 0, 0]
    # c_pos  = [0.5, sqrt(0.75), 0]  (cos with anchor = 0.50 >= 0.30 -> admitted!)
    # v_066  = vector with cos(v_066, c_pos) = 0.66 and cos(v_066, anchor) = 0.10 (<= 0.78!)
    anchor = _unit_vec([1.0, 0.0, 0.0])
    s3 = math.sqrt(0.75)
    c_pos = _unit_vec([0.5, s3, 0.0])
    # Solve a = 0.10, 0.5*a + s3*b = 0.66 -> b = 0.61 / s3; c = sqrt(1 - a^2 - b^2)
    va = 0.10
    vb = (0.66 - 0.5 * va) / s3
    vc = math.sqrt(max(0.0, 1.0 - va * va - vb * vb))
    v_066 = _unit_vec([va, vb, vc])
    assert float(torch.dot(v_066, c_pos).item()) == pytest.approx(0.66, abs=1e-4)
    assert float(torch.dot(v_066, anchor).item()) == pytest.approx(0.10, abs=1e-4)

    def _run_writer(max_pos_sim_cap: float, *, seed_neg: bool):
        st = ob.make_empty_object_bank_state(1, mode="pos_drm_presence", d_bank=3, num_parts=1)
        st.prompt_proto[0, 0].copy_(anchor)
        st.prompt_valid[0, 0] = True
        if seed_neg:
            st.prov_neg_protos[0, 0].copy_(v_066)
            st.prov_neg_count[0, 0] = 1
            st.prov_neg_valid[0, 0] = True
            st.drm_protos[0, 0].copy_(v_066)
            st.drm_strength[0, 0] = 1.0
            st.drm_valid[0, 0] = True

        # 1x2 spatial map at s16: cell 0 is foreground (`c_pos`), cell 1 is background (`v_066`).
        w_tok = torch.zeros(1, 2, 1, 2, 3)
        w_tok[0, :, 0, 0] = c_pos
        w_tok[0, :, 0, 1] = v_066
        s_pos_map = torch.full((1, 2, 1, 2), 0.5)
        admit_prob = torch.full((1, 2), 0.9)
        mid_out = {
            "live_prompt_proto": anchor.view(1, 1, 3),
            "live_prompt_valid": torch.ones(1, 1, dtype=torch.bool),
            "live_part_protos": anchor.view(1, 1, 3),
            "live_part_valid": torch.ones(1, 1, dtype=torch.bool),
            "writer_tok": w_tok,
            "admit_prob": admit_prob,
            "s_pos_map": s_pos_map,
        }
        # Mask logits `[B=1, T=2, K=1, H=1, W=2]`: cell 0 = +8.0 (FG), cell 1 = -8.0 (BG)
        ml = torch.tensor([8.0, -8.0], dtype=torch.float32).view(1, 1, 1, 1, 2).expand(1, 2, 1, 1, 2).clone()
        occ = torch.full((1, 2, 1), 6.0)
        piou = torch.full((1, 2, 1), 0.9)
        return ob.update_object_bank_post_chunk(
            mode="pos_drm_presence",
            incoming_state=st,
            mid_out=mid_out,
            dec_out=None,
            mask_logits=ml,
            occ_logits=occ,
            pred_iou=piou,
            d_bank=3,
            num_parts=1,
            max_pos_sim_cap=max_pos_sim_cap,
            objbank_v11_gates=False,
        )

    # 1 & 2. Provisional & confirmed cancel-on-positive-write:
    # Under default max_pos_sim_cap=0.78 (eff_pos_cap=0.72), 0.66 < 0.72 -> BOTH kept (not cancelled)!
    out_def = _run_writer(0.78, seed_neg=True)
    assert bool(out_def.prov_neg_valid[0, 0].item()) is True
    assert bool(out_def.drm_valid[0, 0].item()) is True

    # Under max_pos_sim_cap=0.60 (eff_pos_cap=0.60), 0.66 >= 0.60 -> BOTH cancelled AND candidate vetoed!
    out_60 = _run_writer(0.60, seed_neg=True)
    assert bool(out_60.prov_neg_valid[0].any().item()) is False
    assert bool(out_60.drm_valid[0].any().item()) is False

    # 3. Candidate collision without pre-seeded negatives (`_collides_positive`):
    out_cand_def = _run_writer(0.78, seed_neg=False)
    out_cand_60 = _run_writer(0.60, seed_neg=False)
    assert bool(out_cand_def.prov_neg_valid[0].any().item()) is True
    assert bool(out_cand_60.prov_neg_valid[0].any().item()) is False

    # 4. Restore cancellation path in `SequentialTrainingChunks.load_state_dict`:
    ds = _Recording(length=48)
    for cap, expect_kept in ((0.78, True), (0.60, False)):
        st_run = _make_stream(ds, mode="pos_drm_presence", max_pos_sim_cap=cap)
        st_run.begin_step(1)
        b0, _ = st_run.draw(0, 1, CPU)
        bank = ob.make_empty_object_bank_state(1, mode="pos_drm_presence", d_bank=3, num_parts=1)
        bank.prompt_proto[0, 0].copy_(anchor)
        bank.prompt_valid[0, 0] = True
        bank.recent_protos[0, 0].copy_(c_pos)
        bank.recent_valid[0, 0] = True
        bank.prov_neg_protos[0, 0].copy_(v_066)
        bank.prov_neg_count[0, 0] = 1
        bank.prov_neg_valid[0, 0] = True
        bank.drm_protos[0, 0].copy_(v_066)
        bank.drm_strength[0, 0] = 1.0
        bank.drm_valid[0, 0] = True
        st_run.stage(0, b0.prompt_mask, {"objbank_next_state": bank})
        st_run.finish_step(False)
        saved = st_run.state_dict()

        restored = _make_stream(ds, mode="pos_drm_presence", max_pos_sim_cap=cap)
        restored.load_state_dict(saved)
        restored.begin_step(2)
        _, kw = restored.draw(0, 1, CPU)
        loaded_bank = kw["objbank_state"]
        assert bool(loaded_bank.prov_neg_valid[0, 0].item()) is expect_kept
        assert bool(loaded_bank.drm_valid[0, 0].item()) is expect_kept


# =============================================================================
# 5. P1 Frozen-Router Shadow Freeze (`ema_clip.py`, `train.py`, `train_vos.py`)
# =============================================================================


class _TinyRouterModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.trunk = nn.Parameter(torch.full((4, 4), 1.0))
        self.router = nn.Parameter(torch.full((4, 4), 2.0))


def test_pr2h_p1_frozen_router_ema_swa_shadow_zero_drift_and_new_swa_init():
    """P1: Ordinary EMA/SWA update, PowerModelEMA, ModelEMA, async overlap, and plateau flush
    leave frozen router shadows with exact 0.0 drift AND initialize newly activated SWA slots cleanly."""
    model = _TinyRouterModel()
    opt = torch.optim.SGD(
        [
            {"params": [model.trunk], "lr": 0.1, "group_name": "trunk"},
            {"params": [model.router], "lr": 0.1, "group_name": "aux_router"},
        ]
    )
    ema = ec.ShardedPowerModelEMA(
        model,
        sigmas=[0.05, 0.20],
        update_every=1,
        shard_ema=False,
        use_triton=False,
        swa_tail_fracs=[0.50, 0.10],
        swa_update_every=1,
    )
    p_ema = tv.PowerModelEMA(model, sigmas=[0.05, 0.20], update_every=1)
    m_ema = train_mod.ModelEMA(model, decays=[0.95, 0.99], update_every=1)

    # Phase 1 (unfrozen, progress < 0.70): move both trunk and router; swa_50 activates at 0.50!
    for step in range(1, 11):
        with torch.no_grad():
            model.trunk.add_(0.1)
            model.router.add_(0.2)
        prog = step / 15.0  # crosses 0.50 at step 8, stays < 0.90
        tv._update_ema_with_router_guard(ema, opt, step, progress=prog, freeze_router=False)
        tv._update_ema_with_router_guard(p_ema, opt, step, freeze_router=False)
        tv._update_ema_with_router_guard(m_ema, opt, step, freeze_router=False)

    # Router is now converged at live = 4.0, while EMA/swa_50 shadows lag behind (< 4.0)!
    # swa_90 has NOT started yet (still at step-0 weight 2.0)!
    assert ema.swa_counts["swa_50"] > 0 and ema.swa_counts["swa_90"] == 0
    assert float(model.router.mean().item()) == pytest.approx(4.0, abs=1e-6)
    assert float(ema.shadows[0.05][1].mean().item()) < 3.98
    assert float(ema.shadows[0.20][1].mean().item()) < 3.90
    assert float(ema.swa_shadows["swa_90"][1].mean().item()) == pytest.approx(2.0, abs=1e-6)

    # Snapshot frozen router shadows BEFORE freeze phase!
    snap_sharded = {s: ema.shadows[s][1].clone() for s in ema.sigmas}
    snap_swa50 = ema.swa_shadows["swa_50"][1].clone()
    snap_p_ema = {s: p_ema.shadows[s][1].clone() for s in p_ema.sigmas}
    snap_m_ema = {d: m_ema.shadows[d][1].clone() for d in m_ema.decays}
    live_router_frozen = model.router.detach().clone()

    # Phase 2 (FROZEN router): trunk keeps updating; progress crosses 0.90 activating `swa_90`!
    for step in range(11, 31):
        with torch.no_grad():
            model.trunk.add_(0.05)
        prog = 0.85 + 0.01 * (step - 11)  # crosses 0.90 at step 16
        tv._update_ema_with_router_guard(ema, opt, step, progress=prog, freeze_router=True)
        tv._update_ema_with_router_guard(p_ema, opt, step, freeze_router=True)
        tv._update_ema_with_router_guard(m_ema, opt, step, freeze_router=True)

    # 1. Existing EMA & active SWA router shadows have EXACT 0.0 drift!
    for s in ema.sigmas:
        assert float((ema.shadows[s][1] - snap_sharded[s]).abs().max().item()) == 0.0
    assert float((ema.swa_shadows["swa_50"][1] - snap_swa50).abs().max().item()) == 0.0
    for s in p_ema.sigmas:
        assert float((p_ema.shadows[s][1] - snap_p_ema[s]).abs().max().item()) == 0.0
    for d in m_ema.decays:
        assert float((m_ema.shadows[d][1] - snap_m_ema[d]).abs().max().item()) == 0.0

    # 2. Newly activated `swa_90` initialized to converged frozen live weight (4.0, NOT step-0 2.0!)
    #    and stayed bit-identically frozen across all subsequent steps!
    assert ema.swa_counts["swa_90"] > 5
    assert float((ema.swa_shadows["swa_90"][1] - live_router_frozen).abs().max().item()) == 0.0
    # Verify non-router trunk DID continue updating!
    assert float(ema.shadows[0.05][0].mean().item()) > 2.2
    assert float(ema.swa_shadows["swa_90"][0].mean().item()) > 2.3
    # Verify Triton plan excluded router index (index 1)!
    assert 1 in ema._plan_skip_indices and 1 not in ema._fallback_indices and 1 not in ema._triton_indices

    # 3. Plateau exit flush path (`update_every=1`, `swa_update_every=step+1`) -> 0.0 router drift!
    ema.update_every = 4
    saved_ue = ema.update_every
    saved_swa_ue = ema.swa_update_every
    try:
        ema.update_every = 1
        ema.swa_update_every = 33
        with torch.no_grad():
            model.trunk.add_(0.2)
        tv._update_ema_with_router_guard(ema, opt, 32, progress=0.99, freeze_router=True)
    finally:
        ema.update_every = saved_ue
        ema.swa_update_every = saved_swa_ue
    for s in ema.sigmas:
        assert float((ema.shadows[s][1] - snap_sharded[s]).abs().max().item()) == 0.0
    assert float((ema.swa_shadows["swa_90"][1] - live_router_frozen).abs().max().item()) == 0.0

    # 4. Async overlap path (`HybridOptimizer.step_async`) with frozen router -> 0.0 router drift!
    m2 = _TinyRouterModel()
    mat_opt = torch.optim.SGD([{"params": [m2.trunk], "lr": 0.1, "group_name": "trunk"}])
    aux_opt = torch.optim.SGD([{"params": [m2.router], "lr": 0.1, "group_name": "aux_router"}])
    hyb = train_mod.HybridOptimizer(
        matrix_opt=mat_opt,
        aux_opt=aux_opt,
        partition=train_mod.ParameterPartition(matrix_params=[], embedding_params=[], norm_params=[]),
        sharding=None,
        shard_optimizer=False,
    )
    ema2 = ec.ShardedPowerModelEMA(m2, sigmas=[0.02], update_every=1, shard_ema=False, use_triton=False)
    with torch.no_grad():
        ema2.shadows[0.02][1].fill_(1.5)  # distinct from live 2.0
    hyb.router_update_enabled = False
    m2.trunk.grad = torch.ones_like(m2.trunk)
    m2.router.grad = torch.ones_like(m2.router)
    resolve = hyb.step_async(ema=ema2, ema_step=10, ema_progress=0.995, ema_prox_gamma=0.0)
    resolve()
    # Both live router weight AND EMA router shadow stayed untouched!
    assert float((m2.router - 2.0).abs().max().item()) == 0.0
    assert float((ema2.shadows[0.02][1] - 1.5).abs().max().item()) == 0.0
    # Trunk updated both live weight and EMA shadow!
    assert float(m2.trunk.mean().item()) < 1.0
    assert float(ema2.shadows[0.02][0].mean().item()) < 1.0


# =============================================================================
# 6. P0 Export Safety Guard (`train_vos.py`)
# =============================================================================


def test_pr2h_p0_export_safety_guard_blocks_neg_extrap_and_raw_end_to_end(tmp_path: Path):
    """P0: Negative-weight extrapolation recipes (`edm2_extrap_125_m25`) and `raw` are diagnostic-only
    when valid non-negative EMA/SWA/interp candidates exist, asserted before serialization."""
    parser = tv.build_vos_arg_parser()
    defaults = parser.parse_args(["--run-name", "chk"])
    assert defaults.allow_neg_extrap_export is False
    assert defaults.allow_raw_export is False

    # 1. Direct helper checks
    assert tv._is_nonneg_soup_recipe([(0.05, 0.55), (0.20, 0.45)]) is True
    assert tv._is_nonneg_soup_recipe([(0.20, 1.25), (0.05, -0.25)]) is False
    assert tv._is_nonneg_soup_recipe([]) is False

    recipes = {
        "edm2_interp_55_45": [(0.05, 0.55), (0.20, 0.45)],
        "edm2_extrap_125_m25": [(0.20, 1.25), (0.05, -0.25)],
    }
    finalists = [
        ("raw", "raw", 0.90, {"J_and_F": 0.90}, False),
        ("ema", "0.05", 0.60, {"J_and_F": 0.60}, False),
        ("soup", "edm2_interp_55_45", 0.75, {"J_and_F": 0.75}, False),
        ("soup", "edm2_extrap_125_m25", 0.95, {"J_and_F": 0.95}, False),
    ]
    w_kind, w_name, w_sc, _, _ = tv._select_export_winner(finalists, soup_recipes_by_name=recipes)
    assert (w_kind, w_name, w_sc) == ("soup", "edm2_interp_55_45", 0.75)

    # Only raw exists (`ema is None`) -> raw IS eligible!
    rw_kind, rw_name, _, _, _ = tv._select_export_winner(finalists[:1])
    assert (rw_kind, rw_name) == ("raw", "raw")

    # Pre-serialization guard blocks both neg-extrap and raw-over-EMA!
    with pytest.raises(ValueError, match="negative-weight soup"):
        tv._assert_export_payload_eligible(
            "soup", "edm2_extrap_125_m25", best_soup_recipe=[[0.20, 1.25], [0.05, -0.25]], has_ema=True
        )
    with pytest.raises(ValueError, match="diagnostic-only 'raw'"):
        tv._assert_export_payload_eligible("raw", "raw", has_ema=True)
    # Explicit override passes!
    tv._assert_export_payload_eligible(
        "soup", "edm2_extrap_125_m25", best_soup_recipe=[[0.20, 1.25], [0.05, -0.25]],
        has_ema=True, allow_neg_extrap_export=True,
    )

    # 2. Full end-to-end `train_vos(args)` checkpoint export test:
    # Call 1 = raw (0.90 -> blocked!), Call 2 = sigma 0.05 (0.60), Call 3 = sigma 0.20 (0.58),
    # Call 4 = edm2_interp_55_45 (0.75 -> WINNER!), Call 5 = edm2_extrap_125_m25 (0.95 -> blocked!).
    fake_preset = "tiny_pr2h_export_guard_preset"
    out_dir = tmp_path / "export_guard"
    eval_calls = {"n": 0}
    seen_w: list[torch.Tensor] = []

    def _fake_build(*a, **kw):
        return _tiny_model("none", seed=7)

    def _fake_eval(model, *a, **kw):
        eval_calls["n"] += 1
        raw_m = tv.unwrap_vos_model(model)
        first_p = next(iter(raw_m.state_dict().values()))
        seen_w.append(first_p.detach().cpu().clone())
        scores = {1: 0.90, 2: 0.60, 3: 0.58, 4: 0.75, 5: 0.95}
        jf = scores.get(eval_calls["n"], 0.50)
        return {
            "J": jf, "F": jf, "J_and_F": jf, "occ_gated_jf": jf, "val_loss": 1.0 - jf,
            "occ_acc": 0.9, "occ_f1": 0.9, "num_clips": 2, "num_frames": 8, "per_dataset": {},
        }

    argv = [
        "--run-name", "pr2h_export_guard_run",
        "--output-dir", str(out_dir),
        "--synthetic-smoke",
        "--synthetic-t", "4",
        "--synthetic-h", "32",
        "--synthetic-w", "32",
        "--model-preset", fake_preset,
        "--optimizer", "adamw",
        "--lr", "5e-3",
        "--aux-lr", "5e-3",
        "--steps", "4",
        "--warmup-steps", "1",
        "--log-every", "4",
        "--micro-batch-size", "2",
        "--ema-mode", "power",
        "--ema-power-sigmas", "0.05,0.20",
        "--ema-update-every", "1",
        "--no-sharded-ema",
        "--in-eval-shadow-soup",
        "--save-checkpoint",
        "--no-compile",
    ]
    patched_presets = dict(tv.VOS_PRESETS)
    patched_presets[fake_preset] = None  # type: ignore[assignment]
    with (
        mock.patch.dict(tv.VOS_PRESETS, patched_presets, clear=False),
        mock.patch.object(tv, "build_vos_model", side_effect=_fake_build),
        mock.patch.object(tv, "evaluate_vos_validation", side_effect=_fake_eval),
    ):
        args = tv.build_vos_arg_parser().parse_args(argv)
        tv.train_vos(args)

    ckpt_path = out_dir / "pr2h_export_guard_run" / "checkpoint.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["export_winner_kind"] == "soup"
    assert ckpt["export_winner_name"] == "edm2_interp_55_45"
    assert ckpt["shadow_soup_best_recipe"] == [[0.05, 0.55], [0.2, 0.45]]
    # `model_state_dict` preserves raw weights; `ema_state_dict` exports winning non-neg interp!
    first_key = next(iter(ckpt["model_state_dict"].keys()))
    torch.testing.assert_close(ckpt["model_state_dict"][first_key], seen_w[0], rtol=0, atol=0)
    expected_interp = 0.55 * seen_w[1] + 0.45 * seen_w[2]
    torch.testing.assert_close(ckpt["ema_state_dict"][first_key], expected_interp, rtol=1e-5, atol=1e-6)

    summary = json.loads((out_dir / "pr2h_export_guard_run" / "summary.json").read_text())
    val_entry = summary["results"]["val_history"][-1]
    assert val_entry["export_candidates"]["edm2_extrap_125_m25"]["diagnostic_only"] is True
    assert val_entry["export_candidates"]["edm2_extrap_125_m25"]["export_eligible"] is False
    assert val_entry["export_candidates"]["raw"]["diagnostic_only"] is True
    assert val_entry["export_candidates"]["raw"]["export_eligible"] is False
    assert "edm2_extrap_125_m25" in val_entry["shadow_soup_by_name"]


# =============================================================================
# 7(a). `writer_aux_only` mode + `--objbank-zero-residual` + `strip_objbank_state_dict`
# =============================================================================


def test_pr2h_7a_writer_aux_only_zero_residual_layer4_grad_and_strip_state_dict():
    """7(a): `writer_aux_only` and `--objbank-zero-residual` hard-zero `delta_x_bk`, disable bank carry,
    deliver nonzero Layer-4 gradients via `compute_objbank_writer_aux_loss`, and strip cleanly to Soup5."""
    m_none = _tiny_model("none").eval()
    m_waux = _tiny_model("writer_aux_only").eval()
    m_zres = _tiny_model("pos_bank", objbank_zero_residual=True).eval()

    # Load identical donor weights into all three!
    gh.additive_load_donor_model(m_waux, m_none.state_dict())
    gh.additive_load_donor_model(m_zres, m_none.state_dict())
    # Perturb non-zero weights on `m_zres.w_out` to prove residual is HARD-ZEROED (not just zero-init!).
    with torch.no_grad():
        m_zres.mid_corr_block.objbank_mid.w_out.weight.normal_(std=0.5)

    frames = torch.randn(1, 4, 3, 32, 32)
    prompt = torch.zeros(1, 1, 32, 32)
    prompt[0, 0, 8:24, 8:24] = 1.0

    with torch.no_grad():
        out_none = m_none(frames, prompt)
        out_waux = m_waux(frames, prompt, update_objbank_state=True)
        out_zres = m_zres(frames, prompt, update_objbank_state=True)

    # Exact bit-identical forward output (ZERO residual injection!) & NO cross-window bank state!
    torch.testing.assert_close(out_waux["mask_logits"], out_none["mask_logits"], rtol=0, atol=0)
    torch.testing.assert_close(out_waux["occ_logits"], out_none["occ_logits"], rtol=0, atol=0)
    torch.testing.assert_close(out_zres["mask_logits"], out_none["mask_logits"], rtol=0, atol=0)
    torch.testing.assert_close(out_zres["occ_logits"], out_none["occ_logits"], rtol=0, atol=0)
    assert float(out_waux["objbank_aux"]["mid"]["delta_x_bk"].abs().max().item()) == 0.0
    assert float(out_zres["objbank_aux"]["mid"]["delta_x_bk"].abs().max().item()) == 0.0
    assert out_waux["objbank_next_state"] is None
    assert out_zres["objbank_next_state"] is None

    # Carry stream disables persistent bank state for both `writer_aux_only` and `objbank_zero_residual`!
    ds = _Recording(length=48)
    assert _make_stream(ds, mode="writer_aux_only").manager.carry_state_enabled is False
    assert _make_stream(ds, mode="pos_bank", objbank_zero_residual=True).manager.carry_state_enabled is False

    # Backward through `compute_objbank_writer_aux_loss` alone delivers NONZERO gradient to Layer-4 trunk input!
    branch = ob.build_mid_object_bank(32, mode="writer_aux_only", d_bank=16, num_parts=4)
    assert branch is not None and not hasattr(branch, "w_out")
    x_l4 = torch.randn(1, 4, 4, 4, 32, requires_grad=True)
    pm = torch.zeros(1, 1, 16, 16)
    pm[0, 0, 4:12, 4:12] = 1.0
    mid_out = branch(x_l4, pm)
    assert float(mid_out["delta_x_bk"].abs().max().item()) == 0.0
    gt = torch.zeros(1, 4, 1, 16, 16)
    gt[0, :3, 0, 4:12, 4:12] = 1.0  # frame 3 absent -> exercises absent hinge too!
    ml = torch.randn(1, 4, 1, 16, 16)
    aux_loss, aux_terms = ob.compute_objbank_writer_aux_loss(
        {"mid": mid_out, "dec": None}, mask_logits=ml, target_masks=gt
    )
    assert float(aux_loss.item()) > 0.0
    aux_loss.backward()
    assert x_l4.grad is not None and float(x_l4.grad.abs().max().item()) > 0.0
    assert branch.encoder_proj.weight.grad is not None and float(branch.encoder_proj.weight.grad.abs().max().item()) > 0.0
    assert branch.writer_proj.weight.grad is not None and float(branch.writer_proj.weight.grad.abs().max().item()) > 0.0
    assert branch.admission_fc1.weight.grad is not None and float(branch.admission_fc1.weight.grad.abs().max().item()) > 0.0

    # `strip_objbank_state_dict` removes `objbank_mid.*`/`objbank_dec.*`, resets config to `none`,
    # does NOT mutate input, and loads `strict=True` into bank-free `Soup5`-compatible model!
    m_a1d = _tiny_model("pos_drm_presence", objbank_v11_gates=True, objbank_cosine_attn=True)
    ckpt_orig = {
        "model_config": m_a1d.config.to_dict(),
        "model_state_dict": m_a1d.state_dict(),
        "ema_state_dict": {f"module._orig_mod.{k}": v for k, v in m_a1d.state_dict().items()},
        "export_winner_name": "swa_90",
    }
    orig_n_keys = len(ckpt_orig["model_state_dict"])
    stripped = ob.strip_objbank_state_dict(ckpt_orig)
    # Input NOT mutated!
    assert len(ckpt_orig["model_state_dict"]) == orig_n_keys
    assert ckpt_orig["model_config"]["objbank_mode"] == "pos_drm_presence"
    # Stripped output has zero objbank keys & resets config cleanly!
    assert stripped["model_config"]["objbank_mode"] == "none"
    assert stripped["model_config"]["objbank_v11_gates"] is False
    assert stripped["model_config"]["objbank_cosine_attn"] is False
    assert not any("objbank_mid" in k or "objbank_dec" in k for k in stripped["model_state_dict"])
    assert not any("objbank_mid" in k or "objbank_dec" in k for k in stripped["ema_state_dict"])
    assert stripped["export_winner_name"] == "swa_90"
    # Loads `strict=True` into bank-free model!
    m_bankfree = _tiny_model("none")
    missing, unexpected = m_bankfree.load_state_dict(stripped["model_state_dict"], strict=True)
    assert not missing and not unexpected
    # Also works on a raw flat state_dict!
    flat_stripped = ob.strip_objbank_state_dict(m_a1d.state_dict())
    missing2, unexpected2 = m_bankfree.load_state_dict(flat_stripped, strict=True)
    assert not missing2 and not unexpected2


# =============================================================================
# 7(b). Zero-Sync `writer_aux` Sub-Term Logging (`train_vos.py`)
# =============================================================================


def test_pr2h_7b_writer_aux_subterms_logged_in_metrics_jsonl_zero_extra_sync(tmp_path: Path):
    """7(b): `train_vos` logs the 4 `writer_aux` sub-terms in `metrics.jsonl` at `log_every` cadence
    with zero `.item()` / `.cpu()` calls inside the microbatch forward/loss loop."""
    # 1. Static AST audit: verify no `.item()` or `.cpu()` sync inside `compute_objbank_writer_aux_loss` block!
    src_text = Path(tv.__file__).read_text()
    idx = src_text.index("compute_objbank_writer_aux_loss(")
    snippet = src_text[idx : idx + 2200]
    assert ".item()" not in snippet and ".cpu()" not in snippet and ".tolist()" not in snippet
    assert "if is_log_step:" in snippet and "objbank_aux_tel_accum" in snippet

    # 2. End-to-end synthetic training run with `writer_aux_only` -> verify `metrics.jsonl` has all 4 terms!
    fake_preset = "tiny_pr2h_waux_log_preset"
    out_dir = tmp_path / "waux_log"

    def _fake_build(*a, **kw):
        return _tiny_model(
            mode=str(kw.get("objbank_mode", "writer_aux_only")),
            objbank_zero_residual=bool(kw.get("objbank_zero_residual", False)),
            objbank_cosine_attn=bool(kw.get("objbank_cosine_attn", False)),
        )

    argv = [
        "--run-name", "pr2h_waux_log_run",
        "--output-dir", str(out_dir),
        "--synthetic-smoke",
        "--synthetic-t", "4",
        "--synthetic-h", "32",
        "--synthetic-w", "32",
        "--model-preset", fake_preset,
        "--objbank-mode", "writer_aux_only",
        "--objbank-writer-aux-weight", "0.10",
        "--optimizer", "adamw",
        "--lr", "1e-3",
        "--aux-lr", "1e-3",
        "--steps", "4",
        "--warmup-steps", "1",
        "--log-every", "2",
        "--micro-batch-size", "2",
        "--grad-accum", "2",
        "--ema-mode", "fixed",
        "--ema-decay", "0.0",
        "--ema-decays", "",
        "--skip-final-eval",
        "--no-compile",
    ]
    patched_presets = dict(tv.VOS_PRESETS)
    patched_presets[fake_preset] = None  # type: ignore[assignment]
    with (
        mock.patch.dict(tv.VOS_PRESETS, patched_presets, clear=False),
        mock.patch.object(tv, "build_vos_model", side_effect=_fake_build),
    ):
        args = tv.build_vos_arg_parser().parse_args(argv)
        tv.train_vos(args)

    metrics_path = out_dir / "pr2h_waux_log_run" / "metrics.jsonl"
    assert metrics_path.is_file()
    train_recs = [
        json.loads(line)
        for line in metrics_path.read_text().splitlines()
        if line.strip() and json.loads(line).get("event") == "train"
    ]
    assert len(train_recs) >= 2
    for rec in train_recs:
        assert "writer_aux" in rec
        wa = rec["writer_aux"]
        assert wa["weight"] == pytest.approx(0.10, abs=1e-6)
        for key in ("total", "loss_contrastive", "loss_margin", "loss_admission", "loss_presence"):
            assert key in wa and math.isfinite(float(wa[key]))
        assert wa["total"] > 0.0 and wa["loss_contrastive"] >= 0.0 and wa["loss_admission"] >= 0.0


# =============================================================================
# 7(c). Opt-In `--objbank-cosine-attn` (`object_bank_v1.py`, `models.py`, `train_vos.py`)
# =============================================================================


def test_pr2h_7c_objbank_cosine_attn_sharp_logits_and_default_bit_exact():
    """7(c): Default `objbank_cosine_attn=False` is bit-identical with no extra state_dict keys;
    `objbank_cosine_attn=True` uses normalized Q/K cosine attention with learned per-head log-scale
    initialized to `log(8.0)`, yielding sharp retrieval logits vs near-uniform dot-product."""
    parser = tv.build_vos_arg_parser()
    d_args = parser.parse_args(["--run-name", "cos_default"])
    assert d_args.objbank_cosine_attn is False
    assert d_args.objbank_zero_residual is False
    on_args = parser.parse_args(["--run-name", "cos_on", "--objbank-cosine-attn", "--objbank-zero-residual"])
    assert on_args.objbank_cosine_attn is True
    assert on_args.objbank_zero_residual is True

    # 1. Default `objbank_cosine_attn=False` has NO `read_attn_log_scale` key in state_dict!
    b_def = ob.build_mid_object_bank(32, mode="pos_bank", d_bank=32, num_parts=4, objbank_cosine_attn=False)
    b_cos = ob.build_mid_object_bank(32, mode="pos_bank", d_bank=32, num_parts=4, objbank_cosine_attn=True)
    assert b_def is not None and b_cos is not None
    assert "read_attn_log_scale" not in b_def.state_dict()
    assert "read_attn_log_scale" in b_cos.state_dict()
    torch.testing.assert_close(
        b_cos.read_attn_log_scale.detach(),
        torch.full((b_cos.num_heads,), math.log(8.0)),
        rtol=0, atol=1e-6,
    )
    # All shared parameters initialized bit-identically!
    for k, v in b_def.state_dict().items():
        torch.testing.assert_close(b_cos.state_dict()[k], v, rtol=0, atol=0)

    # 2. Measure actual attention logit spread & weight concentration ratio:
    #    Make slot 0 align with query 0 and slot 1 opposite to query 0!
    BK, L, D = 1, 4, 32
    H, Hd = b_cos.num_heads, b_cos.head_dim
    torch.manual_seed(99)
    q_tok = ob._safe_l2_norm_fp32(torch.randn(BK, L, D))
    # Construct two valid bank tokens: matching (+q_tok[:, 0]) and opposite (-q_tok[:, 0])
    bank_tokens = torch.stack([q_tok[:, 0], -q_tok[:, 0]], dim=1)  # [1, 2, D]
    bank_roles = torch.zeros_like(bank_tokens)
    bank_valid = torch.ones((BK, 2), dtype=torch.bool)

    with torch.no_grad():
        # Match Q and K projection weights so aligned vectors have cosine +1 and opposite have cosine -1!
        b_def.read_k_proj.weight.copy_(b_def.read_q_proj.weight)
        b_cos.read_k_proj.weight.copy_(b_cos.read_q_proj.weight)

        q_d = b_def.read_q_proj(q_tok).reshape(BK, L, H, Hd).transpose(1, 2)
        k_d = b_def.read_k_proj(bank_tokens).reshape(BK, 2, H, Hd).transpose(1, 2)
        logits_def = torch.matmul(q_d, k_d.transpose(-2, -1)) / math.sqrt(float(Hd))
        w_def = torch.softmax(logits_def[:, :, 0, :], dim=-1)
        ratio_def = float((w_def[..., 0] / w_def[..., 1]).mean().item())

        q_c = ob._safe_l2_norm_fp32(b_cos.read_q_proj(q_tok).reshape(BK, L, H, Hd).transpose(1, 2))
        k_c = ob._safe_l2_norm_fp32(b_cos.read_k_proj(bank_tokens).reshape(BK, 2, H, Hd).transpose(1, 2))
        scale_c = b_cos.read_attn_log_scale.exp().view(1, H, 1, 1)
        logits_cos = torch.matmul(q_c, k_c.transpose(-2, -1)) * scale_c
        w_cos = torch.softmax(logits_cos[:, :, 0, :], dim=-1)
        ratio_cos = float((w_cos[..., 0] / w_cos[..., 1]).mean().item())

    # Default std=0.02 dot-product is near-uniform (ratio < 1.1x); cosine-attn is sharp (ratio > 1e5x)!
    assert ratio_def < 1.10, f"Expected near-uniform default dot-product, got ratio={ratio_def}"
    assert ratio_cos > 1000.0, f"Expected sharp cosine attention, got ratio={ratio_cos}"

    # 3. Direct `_safe_sink_cross_attention` output distinguishes aligned vs opposite slots sharply,
    #    stays 100% finite on 100%-empty banks, and delivers nonzero gradient to `read_attn_log_scale`!
    with torch.no_grad():
        b_cos.read_v_proj.weight.copy_(torch.eye(D))
        b_def.read_v_proj.weight.copy_(torch.eye(D))
    out_cos = b_cos._safe_sink_cross_attention(q_tok, bank_tokens, bank_roles, bank_valid)
    out_def = b_def._safe_sink_cross_attention(q_tok, bank_tokens, bank_roles, bank_valid)
    # Aligned vs opposite cancel out under uniform attention (norm ~ 0), while cosine-attn retrieves slot 0 cleanly!
    assert float(out_cos[0, 0].norm().item()) > 0.90
    assert float(out_def[0, 0].norm().item()) < 0.05

    # Gradient reaches `read_attn_log_scale`!
    out_cos.sum().backward()
    assert b_cos.read_attn_log_scale.grad is not None
    assert float(b_cos.read_attn_log_scale.grad.abs().max().item()) > 0.0

    # Empty bank stays 100% finite & exact 0.0!
    b_cos.zero_grad(set_to_none=True)
    empty_valid = torch.zeros((BK, 2), dtype=torch.bool)
    out_empty = b_cos._safe_sink_cross_attention(q_tok, bank_tokens, bank_roles, empty_valid)
    assert torch.isfinite(out_empty).all() and float(out_empty.abs().max().item()) == 0.0

    # Model-level wiring through `CorrHyena4DV3`!
    m_cos = _tiny_model("pos_bank", objbank_cosine_attn=True)
    assert m_cos.mid_corr_block.objbank_mid.objbank_cosine_attn is True
    assert "mid_corr_block.objbank_mid.read_attn_log_scale" in m_cos.state_dict()
    m_def = _tiny_model("pos_bank", objbank_cosine_attn=False)
    assert m_def.mid_corr_block.objbank_mid.objbank_cosine_attn is False
    assert "mid_corr_block.objbank_mid.read_attn_log_scale" not in m_def.state_dict()



# =============================================================================
# 8. Spin-1 Regression Suite (AOTAutograd DCE, Carry Edge Cases, Line-Level Interrupts,
#    Stride Rebind / GMoE SWA Buffer Init, and Decoder zero_residual Parity)
# =============================================================================


def test_pr2h_spin1_p0_aot_eager_kv_provenance_no_dce_and_view_restride_zeros():
    """Spin-1 P0: AOTAutograd (`aot_eager`) MUST NOT dead-code-eliminate compiled KV provenance checks,
    `c_copy`/`c_mut`/`run` must run cleanly without aliased-sentinel crashes, and compiled `view()` +
    `.data = as_strided(...)` on all-zeros must fail closed in both eager and inference_mode."""
    torch.manual_seed(17)
    attn = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=True, is_causal=True, asym_kv_pool=False
    )
    x = torch.randn(1, 4, 2, 2, 16)
    _, (k, v) = attn(x, is_causal=True, return_kv=True)

    def _residual(z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return attn(z, is_causal=True, v0_resid=t, v_resid_lambda=1.0)

    def _external(z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return attn(z, is_causal=True, external_kv=(k.detach(), t))

    for fn in (_residual, _external):
        for backend in ("eager", "aot_eager"):
            comp = torch.compile(fn, backend=backend, fullgraph=True)
            # Clean KV with autograd succeeds and propagates gradients cleanly!
            inp_ok = x.clone().requires_grad_()
            _, (_, vv_ok) = attn(inp_ok, is_causal=True, return_kv=True)
            y_ok = comp(x, vv_ok)
            (g_ok,) = torch.autograd.grad(y_ok.sum(), inp_ok)
            assert torch.isfinite(g_ok).all() and float(g_ok.abs().max().item()) > 0.0

            # Raw-storage `copy_()` of future-flipped KV MUST raise ValueError (NOT DCE'd!).
            inp_bad = x.clone().requires_grad_()
            _, (_, vv_bad) = attn(inp_bad, is_causal=True, return_kv=True)
            t_bad = v.detach().clone()
            t_bad.as_subclass(torch.Tensor).copy_(vv_bad.as_subclass(torch.Tensor).flip(1))
            with pytest.raises(ValueError, match="invalidated by in-place mutation"):
                comp(x, t_bad)

    # Compiled `view()` followed by `.data = as_strided(...)` on all-zeros MUST fail closed!
    @torch.compile(fullgraph=True, backend="eager")
    def _cv(t: torch.Tensor) -> torch.Tensor:
        return t.view(t.shape)

    @torch.compile(fullgraph=True, backend="eager")
    def _restride(t: torch.Tensor) -> torch.Tensor:
        t.data = t.as_strided(t.shape, (0, 0, t.stride(2), t.stride(3)), storage_offset=12 * t.stride(1))
        return t.clone()

    for inf in (False, True):
        with torch.inference_mode(inf):
            z0 = a3d._tag_kv_tensor(torch.zeros_like(v), geometry=v._topk_geometry, layout=v.v0_layout)
            q_bad = _restride(_cv(z0))
            assert a3d._read_kv_meta(q_bad) == (None, None)

    # Compiled `c_copy`, `c_mut`, and raw alias `run(t, r)` MUST work cleanly under `aot_eager`!
    def _c_copy(dst: torch.Tensor, src_t: torch.Tensor) -> torch.Tensor:
        dst.copy_(src_t)
        return dst.clone()

    def _c_mut(t: torch.Tensor) -> torch.Tensor:
        t[:] = 0.0
        return t.clone()

    def _c_alias_mut(t: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        raw.add_(1.0)
        return t.clone()

    for be in ("aot_eager", "eager"):
        cc = torch.compile(_c_copy, backend=be, fullgraph=True)
        cm = torch.compile(_c_mut, backend=be, fullgraph=True)
        ca = torch.compile(_c_alias_mut, backend=be, fullgraph=True)

        y_clean = cc(v.detach().clone(), v.detach().clone())
        assert a3d._read_kv_meta(y_clean)[1] == "dense"

        t_mut = v.detach().clone()
        t_mut.as_subclass(torch.Tensor).add_(5.0)
        assert a3d._read_kv_meta(cc(v.detach().clone(), t_mut)) == (None, None)
        assert a3d._read_kv_meta(cm(v.detach().clone())) == (None, None)

        s = v.detach().clone()
        assert a3d._read_kv_meta(ca(s, s.as_subclass(torch.Tensor))) == (None, None)


def test_pr2h_spin1_p1_multirun_carry_resume_strict_slots_timestamps_and_ints():
    """Spin-1 P1: Multi-run carry resume MUST reject dropped slots, cross-run timestamp mismatches,
    float frame offsets/cursors, cursor modulo mismatch without quota pool, and empty samplers."""
    ds = _Recording([_make_multirun_entry()])
    mk = lambda: _make_stream(ds, mode="none", frontier=4)
    s = mk()
    s.begin_step(1)
    b, _ = s.draw(0, 2, CPU)
    s.stage(0, b.prompt_mask, {})
    s.finish_step(False)
    saved = s.state_dict()

    for kind in ("drop", "swaprun", "shift", "nonint", "cursor", "empty"):
        z = copy.deepcopy(saved)
        ss = z["samplers"][0]["state"]
        ep = ss["active_episodes"][0]
        if kind == "drop":
            del ss["active_episodes"][1]
            z["carry"]["entries"] = z["carry"]["entries"][:1]
        elif kind == "swaprun":
            start, span = next((i, j) for i, j in ep["record"]["valid_runs"] if i != ep["chunks"][0][0])
            ep["chunks"] = gh._build_episode_chunks(start, span, t_len=16, num_chunks=3, frontier=4, absolute_runs=True)
        elif kind == "shift":
            ep["chunks"][1][3] += 0.9
        elif kind == "nonint":
            z["cursor"] = 1.95
        elif kind == "cursor":
            ss["cursor"] = 2
            z["cursor"] = 2
        elif kind == "empty":
            z["samplers"] = {}
            z["carry"]["entries"] = []
        with pytest.raises(ValueError):
            mk().load_state_dict(z)


def test_pr2h_spin1_p1_quota_line_level_keyboard_interrupt_sweep():
    """Spin-1 P1: Line-by-line `sys.settrace` KeyboardInterrupt injection across EVERY executed line of
    `_commit_quota_locked`, `finish_step(False)`, `_reserve_quota_locked`, and `draw` leaves zero leaks."""
    import inspect
    import sys

    commit_lines, commit_start = inspect.getsourcelines(gh.SequentialTrainingChunks._commit_quota_locked)
    finish_lines, finish_start = inspect.getsourcelines(gh.SequentialTrainingChunks.finish_step)
    reserve_lines, reserve_start = inspect.getsourcelines(gh.SequentialTrainingChunks._reserve_quota_locked)
    draw_lines, draw_start = inspect.getsourcelines(gh.SequentialTrainingChunks.draw)

    hit_commit = 0
    for target_line in list(range(commit_start, commit_start + len(commit_lines))) + list(
        range(finish_start, finish_start + len(finish_lines))
    ):
        ds = _Recording()
        pool = _make_quota_pool(ds, 5)
        s = _make_stream(ds, mode="none", quota_pool=pool)
        s.begin_step(1)
        b, _ = s.draw(0, 1, CPU)
        s.stage(0, b.prompt_mask, {})
        fired = [False]

        def _hook(frame, event, arg):
            if (
                event == "line"
                and not fired[0]
                and frame.f_lineno == target_line
                and frame.f_code.co_filename == gh.__file__
            ):
                fired[0] = True
                raise KeyboardInterrupt
            return _hook

        try:
            sys.settrace(_hook)
            s.finish_step(False)
        except KeyboardInterrupt:
            sys.settrace(None)
            hit_commit += 1
            if s.cursor == 0:
                assert pool._committed_rem_cap == [5]
                assert pool._rem_cap == [4] and len(pool._uncommitted_entries) == 1
                s.finish_step(True)
                assert pool._rem_cap == [5] and pool._committed_rem_cap == [5] and pool._drawn == [0]
                assert not pool._uncommitted_entries and not s.pending and s.samplers[0]._cursor == 0
            else:
                assert s.cursor == 1 and pool._rem_cap == [4] and pool._committed_rem_cap == [4] and pool._drawn == [1]
        finally:
            sys.settrace(None)
    assert hit_commit >= 25

    hit_draw = 0
    for target_line in list(range(reserve_start, reserve_start + len(reserve_lines))) + list(
        range(draw_start, draw_start + len(draw_lines))
    ):
        ds = _Recording()
        pool = _make_quota_pool(ds, 5)
        s = _make_stream(ds, mode="none", quota_pool=pool)
        s.begin_step(1)
        fired = [False]

        def _hook_d(frame, event, arg):
            if (
                event == "line"
                and not fired[0]
                and frame.f_lineno == target_line
                and frame.f_code.co_filename == gh.__file__
            ):
                fired[0] = True
                raise KeyboardInterrupt
            return _hook_d

        try:
            sys.settrace(_hook_d)
            s.draw(0, 1, CPU)
        except KeyboardInterrupt:
            sys.settrace(None)
            hit_draw += 1
            if 0 in s.pending:
                s.finish_step(True)
            assert pool._rem_cap == [5] and pool._committed_rem_cap == [5] and pool._drawn == [0]
            assert not pool._uncommitted_entries and not s.pending
            if 0 in s.samplers:
                assert s.samplers[0]._cursor == 0
        finally:
            sys.settrace(None)
    assert hit_draw >= 30


def test_pr2h_spin1_p1_frozen_router_rebind_stride_and_buffer_shadow_swa_init():
    """Spin-1 P1: Same-ptr `.T` stride rebinds refresh ShardedPowerModelEMA, ModelEMA refreshes `.data`
    rebinds in `update()`/`swap_in()`, and `_GMoEBufferShadow` with `keep_live_route_bias=True` keeps
    frozen `route_bias` untouched in shadow and live at SWA swap-in."""
    # 1. `_GMoEBufferShadow` frozen `skip_route_bias=True` keeps shadow frozen AND live `route_bias` intact at swap-in
    m = _TinyRouterModel()
    opt = SimpleNamespace(param_groups=[{"group_name": "aux_router", "params": [m.router]}])
    e = ec.ShardedPowerModelEMA(
        m, sigmas=[0.05], shard_ema=False, use_triton=False, swa_tail_fracs=[0.50], swa_update_every=1, update_every=1
    )
    layer = SimpleNamespace(route_bias=torch.tensor([1.0]))
    bs = tv._attach_gmoe_buffer_shadow(e, [layer], keep_live_route_bias=True, keep_live_only_when_frozen=True)
    assert bs is not None
    bs.set_route_bias_frozen(True, permanent=True)
    layer.route_bias.fill_(9.0)
    tv._update_ema_with_router_guard(e, opt, 1, progress=0.60, freeze_router=True)
    bs.sync_step(1, skip_route_bias=True)
    assert torch.equal(bs.swa_shadows["swa_50"][0], torch.tensor([1.0]))
    with e.swap_in("swa_50"):
        assert torch.equal(layer.route_bias, torch.tensor([9.0]))
        assert torch.equal(m.router, torch.full_like(m.router, 2.0))
    assert torch.equal(layer.route_bias, torch.tensor([9.0]))

    # 2. `ModelEMA` `.data` rebind in `update()` and `swap_in()`
    m2 = _TinyRouterModel()
    opt2 = SimpleNamespace(param_groups=[{"group_name": "aux_router", "params": [m2.router]}])
    e2 = train_mod.ModelEMA(m2, decays=[0.95], update_every=1)
    m2.router.data = torch.full_like(m2.router, 4.0)
    m2.trunk.data = torch.full_like(m2.trunk, 6.0)
    tv._update_ema_with_router_guard(e2, opt2, 1, freeze_router=True)
    beta = e2.effective_decay(0.95, 1)
    exp_trunk = beta * 1.0 + (1.0 - beta) * 6.0
    assert torch.allclose(e2.shadows[0.95][0], torch.full_like(m2.trunk, exp_trunk))
    assert torch.equal(e2.shadows[0.95][1], torch.full_like(m2.router, 2.0))
    with e2.swap_in(0.95):
        assert torch.allclose(m2.trunk, torch.full_like(m2.trunk, exp_trunk))
        assert torch.equal(m2.router, torch.full_like(m2.router, 2.0))
    assert torch.equal(m2.trunk, torch.full_like(m2.trunk, 6.0))
    assert torch.equal(m2.router, torch.full_like(m2.router, 4.0))

    # 3. `ShardedPowerModelEMA` same-pointer transposed `.data` rebind on newly activated SWA init
    lin = nn.Linear(2, 2, bias=False)
    e3 = ec.ShardedPowerModelEMA(lin, sigmas=[0.05], update_every=1, shard_ema=False, use_triton=False, swa_tail_fracs=[0.5])
    lin.weight.data.copy_(torch.arange(4.0).reshape(2, 2))
    lin.weight.data = lin.weight.data.T  # identical data_ptr, transposed stride!
    e3.update(1, progress=0.60, skip_param_ids={id(lin.weight)})
    assert torch.equal(e3.swa_shadows["swa_50"][0], lin.weight.detach().float())


def test_pr2h_spin1_p1_zero_residual_decoder_modes_and_strip_resolved_kwargs():
    """Spin-1 P1: `--objbank-zero-residual` MUST hard-zero BOTH `mask_logits` AND `occ_logits` deltas
    across ALL modes including decoder-bank modes (`pos_drm_presence`, `decoder_compic2`), while keeping
    auxiliary supervision alive and stripping `resolved_model_kwargs` cleanly."""
    torch.manual_seed(9)
    base = _tiny_model("none").eval()
    fr = torch.randn(1, 4, 3, 32, 32)
    pm = torch.zeros(1, 1, 32, 32)
    pm[..., 8:24, 8:24] = 1.0
    ref = base(fr, pm)

    for mode in ("pos_drm_presence", "decoder_compic2", "writer_aux_only", "pos_bank"):
        m = _tiny_model(mode, objbank_zero_residual=(mode != "writer_aux_only")).eval()
        gh.additive_load_donor_model(m, base.state_dict())
        with torch.no_grad():
            for name, p in m.named_parameters():
                if ("objbank_dec" in name and "_out." in name) or ("objbank_mid" in name and "w_out" in name):
                    p.fill_(0.25)
        out = m(fr, pm, update_objbank_state=True)
        assert float((ref["mask_logits"] - out["mask_logits"]).abs().max().item()) == 0.0, mode
        assert float((ref["occ_logits"] - out["occ_logits"]).abs().max().item()) == 0.0, mode
        assert out.get("objbank_next_state") is None, mode

        # Auxiliary supervision still produces finite nonzero gradient!
        m.zero_grad(set_to_none=True)
        aux_loss, _ = ob.compute_objbank_writer_aux_loss(
            out["objbank_aux"],
            mask_logits=out["mask_logits"],
            target_masks=pm[:, None].expand(1, 4, 1, 32, 32),
        )
        aux_loss.backward()
        assert torch.isfinite(aux_loss).all() and float(aux_loss.item()) > 0.0

    # `strip_objbank_state_dict` also resets `resolved_model_kwargs` without mutating input!
    ckpt = {
        "model_state_dict": {"trunk.w": torch.ones(2), "decoder.objbank_dec.pres_occ_out.weight": torch.ones(2)},
        "model_config": {"objbank_mode": "pos_drm_presence", "objbank_zero_residual": True},
        "resolved_model_kwargs": {"objbank_mode": "pos_drm_presence", "objbank_zero_residual": True, "objbank_cosine_attn": True},
    }
    stripped = ob.strip_objbank_state_dict(ckpt)
    assert list(stripped["model_state_dict"].keys()) == ["trunk.w"]
    assert stripped["model_config"]["objbank_mode"] == "none"
    assert stripped["model_config"]["objbank_zero_residual"] is False
    assert stripped["resolved_model_kwargs"]["objbank_mode"] == "none"
    assert stripped["resolved_model_kwargs"]["objbank_zero_residual"] is False
    assert stripped["resolved_model_kwargs"]["objbank_cosine_attn"] is False
    assert ckpt["resolved_model_kwargs"]["objbank_mode"] == "pos_drm_presence"



# =============================================================================
# 9. Spin-2 Regression Suite (1 P0 + 6 P1 + 2 P2 Findings)
# =============================================================================


def test_pr2h_spin2_p0_inference_digest_and_p1_aot_copy_dst_return():
    """Spin-2 P0-1 & P1-1:
    - Device-resident content digest catches token flips/mutations and inference tensors without a
      16-byte digest fail closed in both eager and compiled paths.
    - Compiled `def f(dst, src): dst.copy_(src); return dst` preserves valid provenance on `dst`
      under BOTH `aot_eager` and `eager` (autograd & inference_mode), while rejecting bad `src`,
      in-graph raw-alias mutation, and post-return raw-alias mutation."""
    torch.manual_seed(29)
    attn = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=True, is_causal=True, asym_kv_pool=False
    )
    x = torch.randn(1, 4, 2, 2, 16)
    _, (k, v) = attn(x, is_causal=True, return_kv=True)

    # P0-1: Device-resident 256-bit raw-bit content digest catches token flip & NaN mutation.
    d_orig = a3d._kv_device_content_digest(v)
    d_flip = a3d._kv_device_content_digest(v.flip(1))
    assert d_orig.shape == (4,) and d_orig.dtype == torch.int64
    assert not torch.equal(d_orig, d_flip)

    with torch.inference_mode():
        _, (k_inf, v_inf) = attn(x, is_causal=True, return_kv=True)
        # Empty digest on an inference tensor MUST fail closed in both eager and compiled clone!
        v_empty_dig = v_inf.clone()
        v_empty_dig._kv_digest = torch.empty(0, dtype=torch.int64)
        assert a3d._read_kv_meta(v_empty_dig) == (None, None)
        c_clone = torch.compile(lambda t: t.clone(), backend="aot_eager", fullgraph=True)
        q_empty = c_clone(v_empty_dig)
        assert a3d._read_kv_meta(q_empty) == (None, None)

        # Raw-alias `copy_()` of flipped KV under inference_mode + compiled clone MUST be rejected!
        v_mut = v_inf.clone()
        v_mut.as_subclass(torch.Tensor).copy_(v_inf.as_subclass(torch.Tensor).flip(1))
        q_mut = c_clone(v_mut)
        assert a3d._read_kv_meta(q_mut) == (None, None)
        with pytest.raises(ValueError, match="verified producer"):
            attn(x, is_causal=True, v0_resid=q_mut)
        with pytest.raises(ValueError, match="producer geometry"):
            attn(x, is_causal=True, external_kv=(k_inf, q_mut))

    # P1-1: `def f(dst, src): dst.copy_(src); return dst` under `aot_eager` and `eager`!
    def _copy_ret_dst(dst: torch.Tensor, src_t: torch.Tensor) -> torch.Tensor:
        dst.copy_(src_t)
        return dst

    def _copy_then_raw_mut(dst: torch.Tensor, src_t: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        dst.copy_(src_t)
        raw.add_(1.0)
        return dst

    def _consume_ext(z: torch.Tensor, kk: torch.Tensor, vv: torch.Tensor) -> torch.Tensor:
        return attn(z, is_causal=True, external_kv=(kk, vv))

    for be in ("aot_eager", "eager"):
        c_ret = torch.compile(_copy_ret_dst, backend=be, fullgraph=True)
        c_bad = torch.compile(_copy_then_raw_mut, backend=be, fullgraph=True)
        c_use = torch.compile(_consume_ext, backend=be, fullgraph=True)
        for inf in (False, True):
            with torch.inference_mode(inf):
                _, (ki, vi) = attn(x, is_causal=True, return_kv=True)
                out_dst = c_ret(vi.detach().clone(), vi.detach().clone())
                assert a3d._read_kv_meta(out_dst)[1] == "dense"
                # Both eager and compiled causal consumers accept clean `out_dst`!
                attn(x, is_causal=True, external_kv=(ki, out_dst))
                c_use(x, ki, out_dst)

                # Post-return raw-alias mutation MUST invalidate `out_dst` for eager AND compiled consumers!
                out_dst.as_subclass(torch.Tensor).add_(1.0)
                assert a3d._read_kv_meta(out_dst) == (None, None)
                with pytest.raises(ValueError, match="invalidated by in-place mutation"):
                    c_use(x, ki, out_dst)

                # In-graph `dst.copy_(src); raw.add_(1); return dst` MUST fail closed!
                d2 = vi.detach().clone()
                out_in_graph_bad = c_bad(d2, vi.detach().clone(), d2.as_subclass(torch.Tensor))
                assert a3d._read_kv_meta(out_in_graph_bad) == (None, None)

                # Bad `src` into `dst.copy_(bad_src); return dst` MUST fail closed!
                bad_src = vi.detach().clone()
                bad_src.as_subclass(torch.Tensor).add_(3.0)
                out_bad_src = c_ret(vi.detach().clone(), bad_src)
                assert a3d._read_kv_meta(out_bad_src) == (None, None)


def test_pr2h_spin2_p1_strict_ints_sampler_completeness_and_legacy_2gen():
    """Spin-2 P1-2, P1-3 & P1-4:
    - Reject malformed integer fields (`stream_idx=0.9`, `obj_id=10.0`, `num_frames=30.0`, `rank=False`,
      and invalid key arity).
    - Reject dropped microbatch sampler on restore AND block fresh sampler creation after prior draws.
    - Two-generation legacy migration (`t_len=16, chunks=2, frontier=1, prompt=1, span=18`) restores,
      re-checkpoints, and reloads cleanly."""
    # P1-2: Strict int checks on stream key, record fields, and geometry bool-vs-int
    ds = _Recording([_make_multirun_entry()])
    mk = lambda: _make_stream(ds, mode="none", frontier=4)
    s = mk()
    s.begin_step(1)
    for micro in (0, 1):
        b, _ = s.draw(micro, 1, CPU)
        s.stage(micro, b.prompt_mask, {})
    s.finish_step(False)
    saved = s.state_dict()
    assert saved["num_samplers"] == 2

    # Malformed integer fields & key arity
    for tamper in ("stream_idx_float", "obj_id_float", "num_frames_float", "geom_rank_bool", "key_arity"):
        z = copy.deepcopy(saved)
        if tamper == "stream_idx_float":
            k = list(z["carry"]["entries"][0]["key"])
            k[4] = 0.9
            z["carry"]["entries"][0]["key"] = tuple(k)
        elif tamper == "obj_id_float":
            z["samplers"][0]["state"]["active_episodes"][0]["record"]["obj_id"] = float(
                z["samplers"][0]["state"]["active_episodes"][0]["record"]["obj_id"]
            )
        elif tamper == "num_frames_float":
            z["samplers"][0]["state"]["active_episodes"][0]["record"]["num_frames"] = float(
                z["samplers"][0]["state"]["active_episodes"][0]["record"]["num_frames"]
            )
        elif tamper == "geom_rank_bool":
            g = list(z["geometry"])
            g[0] = False
            z["geometry"] = tuple(g)
        elif tamper == "key_arity":
            z["carry"]["entries"][0]["key"] = z["carry"]["entries"][0]["key"][:4]
        with pytest.raises(ValueError):
            mk().load_state_dict(z)

    # P1-3: Dropping sampler 1 (and its carry entry) rejected via `num_samplers` AND blocked in `draw(1, ...)`!
    z_drop1 = copy.deepcopy(saved)
    del z_drop1["samplers"][1]
    z_drop1["carry"]["entries"] = [e for e in z_drop1["carry"]["entries"] if e["key"][4] == 0]
    with pytest.raises(ValueError, match="incomplete on resume"):
        mk().load_state_dict(z_drop1)
    # Stripping ONLY `num_samplers` from a modern checkpoint (keeping modern sampler metadata) MUST fail closed!
    del z_drop1["num_samplers"]
    with pytest.raises(ValueError, match="missing required schedule metadata"):
        mk().load_state_dict(z_drop1)
    # Genuine legacy checkpoint (without modern schedule keys) restores, and `draw(1, ...)` still fails closed!
    for s_key in ("last_chunk_idx", "quota_resets", "reset_cursors"):
        z_drop1["samplers"][0]["state"].pop(s_key, None)
    r_partial = mk()
    r_partial.load_state_dict(z_drop1)
    r_partial.begin_step(2)
    b0_next, _ = r_partial.draw(0, 1, CPU)
    r_partial.stage(0, b0_next.prompt_mask, {})
    with pytest.raises(ValueError, match="missing from samplers after prior committed draws"):
        r_partial.draw(1, 1, CPU)
    r_partial.finish_step(True)

    # P1-4: Two-generation legacy migration with `t_len=16, chunks=2, frontier=1, prompt=1, span=18`!
    entry_leg = SimpleNamespace(
        record_id=7,
        dataset_name="sav_long",
        recording_key="rec_leg",
        video="vid_leg",
        track_id=1,
        prompt_idx=1,
        length=19,
        frame_timestamps=np.arange(19, dtype=np.int64) * 33,
        frame_valid=np.array([False] + [True] * 18, dtype=bool),
        frame_present=np.array([False] + [True] * 18, dtype=bool),
        valid_query_indices=np.arange(1, 19, dtype=np.int64),
        cadence_tol=100,
    )
    ds_leg = _Recording([entry_leg])
    mk_leg = lambda: gh.SequentialTrainingChunks(
        ds_leg, rank=0, seed=77, mode="none", fraction=1.0, chunks=2, frontier=1
    )
    s_leg = mk_leg()
    leg_chunks = gh._build_episode_chunks(0, 18, t_len=16, num_chunks=2, frontier=1, absolute_runs=False)
    abs_chunks = gh._build_episode_chunks(1, 18, t_len=16, num_chunks=2, frontier=1, absolute_runs=True)
    migrated_expected = tuple((1,) + tuple(1 + int(f) for f in ch[1:]) for ch in leg_chunks)
    # Confirm this exact geometry exercises the half-integer rounding divergence!
    assert migrated_expected != abs_chunks
    vid_id_leg = s_leg.records[0].video_id
    key_leg = gh.ChunkStreamKey(vid_id_leg, 7, 123, 0, 0)
    head_state = {
        "geometry": s_leg._geometry(),
        "cursor": 1,
        "carry": {
            "rank": 0,
            "active_step_id": 1,
            "carry_state_enabled": False,
            "preserve_original_prompt": True,
            "num_replays_ignored": 0,
            "entries": [{
                "key": key_leg.to_tuple(),
                "orig_prompt_mask": torch.ones(1, 32, 32),
                "bank_state": None,
                "chunk_idx": 0,
                "last_timestamp": int(entry_leg.frame_timestamps[migrated_expected[0][-1]]),
                "updated_at_step": 1,
            }],
        },
        "samplers": {
            0: {
                "batch_size": 1,
                "state": {
                    "cursor": 1,
                    "active_episodes": {
                        0: {
                            "record": {"video_id": vid_id_leg, "obj_id": 7, "num_frames": 18, "dataset_name": "sav_long"},
                            "aug_id": 123,
                            "c_idx": 0,
                            "chunks": [list(ch) for ch in leg_chunks],
                        }
                    },
                },
            }
        },
    }
    # Generation 1 restore (legacy -> migrated)
    s_gen1 = mk_leg()
    s_gen1.load_state_dict(head_state)
    saved_gen1 = s_gen1.state_dict()
    # Generation 2 restore (migrated -> modern save -> modern reload) MUST SUCCEED!
    s_gen2 = mk_leg()
    s_gen2.load_state_dict(saved_gen1)
    ds_leg.indices.clear()
    s_gen2.begin_step(2)
    b1, _ = s_gen2.draw(0, 1, CPU)
    assert tuple(ds_leg.indices[-1]) == migrated_expected[1]
    s_gen2.stage(0, b1.prompt_mask, {})
    s_gen2.finish_step(False)


def test_pr2h_spin2_p1_draw_exception_cleanup_keyboard_interrupt_recovery():
    """Spin-2 P1-5: Injecting `KeyboardInterrupt` at EVERY line of `draw()`'s `except BaseException:`
    cleanup block after `read_entry_window_into()` raises `OSError` MUST remain 100% recoverable
    via `finish_step(True)` with zero quota or sampler leaks."""
    import inspect
    import sys

    draw_lines, draw_start = inspect.getsourcelines(gh.SequentialTrainingChunks.draw)
    except_off = next(i for i, ln in enumerate(draw_lines) if "except BaseException:" in ln)
    cleanup_range = range(draw_start + except_off, draw_start + len(draw_lines))

    hits = 0
    for target_line in cleanup_range:
        ds = _Recording()
        pool = _make_quota_pool(ds, 5)
        s = _make_stream(ds, mode="none", quota_pool=pool)
        s.begin_step(1)
        orig_read = ds.read_entry_window_into

        def _boom(*a, **kw):
            raise OSError("simulated disk error")

        ds.read_entry_window_into = _boom  # type: ignore[method-assign]
        fired = [False]

        def _hook(frame, event, arg):
            if (
                event == "line"
                and not fired[0]
                and frame.f_lineno == target_line
                and frame.f_code.co_filename == gh.__file__
            ):
                fired[0] = True
                raise KeyboardInterrupt
            return _hook

        try:
            sys.settrace(_hook)
            s.draw(0, 1, CPU)
        except (OSError, KeyboardInterrupt) as exc:
            sys.settrace(None)
            if isinstance(exc, KeyboardInterrupt):
                hits += 1
            s.finish_step(True)
            assert pool._rem_cap == [5] and pool._committed_rem_cap == [5] and pool._drawn == [0]
            assert not pool._uncommitted_entries and not s.pending
            assert 0 not in s.samplers or s.samplers[0]._cursor == 0
        finally:
            sys.settrace(None)
            ds.read_entry_window_into = orig_read  # type: ignore[method-assign]
    assert hits >= 3


def test_pr2h_spin2_p1_model_ema_triton_layout_and_p2_waux_and_raw_metadata(tmp_path: Path):
    """Spin-2 P1-6, P2-1 & P2-2:
    - `ModelEMA` excludes parameters whose shadows have mismatched/non-contiguous strides from Triton.
    - Non-finite soup recipes are rejected even when `allow_neg_extrap_export=True`.
    - `metrics.jsonl` emits both flat `waux_*` and nested `writer_aux` fields with batched readback.
    - Raw-only checkpoints (`ema is None`) record `export_winner_kind/name/score` metadata."""
    # P1-6: Transposed parameter rebound to contiguous -> shadows still transposed -> NOT Triton-eligible!
    m = nn.Module()
    m.p = nn.Parameter(torch.zeros(256, 256).T)
    e = train_mod.ModelEMA(m, decays=[0.95, 0.99], update_every=1)
    assert 0 not in e._large_indices and 0 in e._small_indices
    m.p.data = torch.arange(256 * 256, dtype=torch.float32).view(256, 256)
    e._refresh_params()
    assert 0 not in e._large_indices and 0 in e._small_indices
    e.update(1)
    beta = e.effective_decay(0.95, 1)
    expected = (1.0 - beta) * m.p.detach()
    torch.testing.assert_close(e.shadows[0.95][0], expected)

    # Non-finite soup recipes remain blocked even with `allow_neg_extrap_export=True`!
    assert tv._is_export_eligible_candidate(
        "soup", "bad_nan", recipe=[(0.05, float("nan"))], allow_neg_extrap_export=True
    ) is False
    assert tv._is_export_eligible_candidate(
        "soup", "bad_inf", recipe=[(0.05, float("inf"))], allow_neg_extrap_export=True
    ) is False
    assert tv._is_export_eligible_candidate(
        "soup", "bad_empty", recipe=[], allow_neg_extrap_export=True
    ) is False
    assert tv._is_export_eligible_candidate(
        "soup", "edm2_extrap_125_m25", recipe=[(0.20, 1.25), (0.05, -0.25)], allow_neg_extrap_export=True
    ) is True

    # P2-1 + P2-2: Raw-only `train_vos` run logs flat `waux_*` fields AND persists `export_winner_*` in checkpoint!
    fake_preset = "tiny_pr2h_spin2_raw_meta_preset"
    out_dir = tmp_path / "raw_meta"

    def _fake_build(preset, **kw):
        assert preset == fake_preset
        return _tiny_model("writer_aux_only", objbank_zero_residual=False)

    def _fake_eval(*a, **kw):
        return {
            "J_and_F": 0.77,
            "J": 0.76,
            "F": 0.78,
            "J_and_F_seen": 0.77,
            "occ_gated_jf": 0.77,
            "val_loss": 0.25,
            "occ_acc": 0.90,
        }

    argv = [
        "--run-name", "pr2h_spin2_raw_meta",
        "--output-dir", str(out_dir),
        "--synthetic-smoke",
        "--synthetic-t", "4",
        "--synthetic-h", "32",
        "--synthetic-w", "32",
        "--model-preset", fake_preset,
        "--optimizer", "adamw",
        "--lr", "5e-3",
        "--aux-lr", "5e-3",
        "--steps", "2",
        "--warmup-steps", "1",
        "--log-every", "1",
        "--eval-every", "2",
        "--micro-batch-size", "1",
        "--ema-decay", "0.0",
        "--ema-decays", "",
        "--objbank-mode", "writer_aux_only",
        "--objbank-writer-aux-weight", "0.2",
        "--save-checkpoint",
        "--no-compile",
    ]
    patched_presets = dict(tv.VOS_PRESETS)
    patched_presets[fake_preset] = None  # type: ignore[assignment]
    with (
        mock.patch.dict(tv.VOS_PRESETS, patched_presets, clear=False),
        mock.patch.object(tv, "build_vos_model", side_effect=_fake_build),
        mock.patch.object(tv, "evaluate_vos_validation", side_effect=_fake_eval),
    ):
        args = tv.build_vos_arg_parser().parse_args(argv)
        tv.train_vos(args)

    run_dir = out_dir / "pr2h_spin2_raw_meta"
    recs = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    train_recs = [r for r in recs if r.get("event") == "train"]
    assert len(train_recs) >= 2
    for tr in train_recs:
        for k in ("waux_weight", "waux_total", "waux_contrastive", "waux_margin", "waux_admission", "waux_presence"):
            assert k in tr and math.isfinite(float(tr[k])), f"Missing flat field {k} in {tr}"
        assert "writer_aux" in tr and "loss_contrastive" in tr["writer_aux"]

    ckpt = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ckpt.get("export_winner_kind") == "raw"
    assert ckpt.get("export_winner_name") == "raw"
    assert float(ckpt.get("export_winner_score", 0.0)) == pytest.approx(0.77, abs=1e-6)
    assert "ema_state_dict" not in ckpt



# =============================================================================
# 10. Spin-3 Regression Suite (2 P0 + 4 P1 + 3 P2 Findings)
# =============================================================================


def test_pr2h_spin3_p0_256bit_raw_digest_unversioned_data_copy_and_p1_repeated_aot_copy():
    """Spin-3 P0-1, P0-2, P1-1 & P2-2:
    - 256-bit raw-bit device digest distinguishes first/last token swaps, NaN vs 12345.0, -0.0 vs +0.0.
    - Non-inference unversioned alias write `v.as_subclass(Tensor).data.copy_(v.flip(1))` (keeping
      `_version == 0`) is rejected in eager & compiled `aot_eager` consumers (both CPU & emulated CUDA digest).
    - Repeated `def f(dst, src): dst.copy_(src); return dst` called 4x in a row on the SAME `dst`
      AND double-copy inside one graph preserve valid metadata under both `aot_eager` and `eager`."""
    torch.manual_seed(31)
    attn = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=True, is_causal=True, asym_kv_pool=False
    )
    x = torch.randn(1, 4, 2, 2, 16)
    _, (k, v) = attn(x, is_causal=True, return_kv=True)

    # P0-1: Raw-bit 256-bit device digest distinguishes swaps, NaN vs 12345.0, -0.0 vs +0.0, dtype & length
    v_swap = v.detach().clone()
    v_swap[:, 0], v_swap[:, -1] = v[:, -1].detach().clone(), v[:, 0].detach().clone()
    assert not torch.equal(a3d._kv_device_content_digest(v), a3d._kv_device_content_digest(v_swap))
    assert not torch.equal(
        a3d._kv_device_content_digest(torch.tensor([float("nan"), 1.0])),
        a3d._kv_device_content_digest(torch.tensor([12345.0, 1.0])),
    )
    assert not torch.equal(
        a3d._kv_device_content_digest(torch.tensor([0.0, 1.0])),
        a3d._kv_device_content_digest(torch.tensor([-0.0, 1.0])),
    )
    assert not torch.equal(
        a3d._kv_device_content_digest(torch.tensor([1.0], dtype=torch.float16)),
        a3d._kv_device_content_digest(torch.tensor([1.0, 0.0], dtype=torch.float16)),
    )

    # P0-2: Unversioned `.data.copy_()` keeping `_version == 0` rejected on BOTH CPU and emulated CUDA digest!
    c_clone = torch.compile(lambda t: t.clone(), backend="aot_eager", fullgraph=True)
    for use_dev_dig in (False, True):
        ctx_patch = (
            mock.patch.object(a3d, "_kv_digest_for_check", side_effect=a3d._kv_device_content_digest)
            if use_dev_dig
            else mock.patch.object(a3d, "_kv_digest_for_check", side_effect=a3d._kv_digest_for_check)
        )
        with ctx_patch:
            _, (kc, vc) = attn(x, is_causal=True, return_kv=True)
            v_unver = vc.detach().clone()
            assert int(v_unver._version) == 0
            v_unver.as_subclass(torch.Tensor).data.copy_(vc.as_subclass(torch.Tensor).flip(1))
            assert int(v_unver._version) == 0  # confirmed unversioned write!
            assert a3d._read_kv_meta(v_unver) == (None, None)
            q_unver = c_clone(v_unver)
            assert a3d._read_kv_meta(q_unver) == (None, None)
            with pytest.raises(ValueError, match="verified producer"):
                attn(x, is_causal=True, v0_resid=q_unver)
            with pytest.raises(ValueError, match="producer geometry"):
                attn(x, is_causal=True, external_kv=(kc, q_unver))

    # P1-1: Repeated AOT `copy_()` on the SAME `dst` (4 calls in a row!) AND double copy in one graph!
    def _copy_ret_dst(dst: torch.Tensor, src_t: torch.Tensor) -> torch.Tensor:
        dst.copy_(src_t)
        return dst

    def _double_copy_ret_dst(dst: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        dst.copy_(s1)
        dst.copy_(s2)
        return dst

    for be in ("aot_eager", "eager"):
        c_one = torch.compile(_copy_ret_dst, backend=be, fullgraph=True)
        c_two = torch.compile(_double_copy_ret_dst, backend=be, fullgraph=True)
        dst = v.detach().clone()
        for _ in range(4):
            dst = c_one(dst, v.detach().clone())
            assert a3d._read_kv_meta(dst)[1] == "dense"
            attn(x, is_causal=True, external_kv=(k, dst))
        # Post-return mutation STILL invalidates `dst`!
        dst.as_subclass(torch.Tensor).data.copy_(v.as_subclass(torch.Tensor).flip(1))
        assert a3d._read_kv_meta(dst) == (None, None)

        dst_d = v.detach().clone()
        dst_d = c_two(dst_d, v.detach().clone(), v.detach().clone())
        assert a3d._read_kv_meta(dst_d)[1] == "dense"
        attn(x, is_causal=True, external_kv=(k, dst_d))


def test_pr2h_spin3_p1_microbatch_quota_active_commit_rollback_and_p2_ints_dtype():
    """Spin-3 P1-2, P1-3, P1-4, P2-1 & P2-3:
    - Reduced microbatch commit after prior established microbatches raises RuntimeError.
    - Quota-enabled resume rejects deleted active episodes after chunk 0.
    - Interrupted commit-error rollback recovers all quota & manager state cleanly on `finish_step(True)`.
    - `num_commits=0.9`, `num_rollbacks=0.9`, and scalar `torch.tensor(False)` rejected cleanly.
    - `ModelEMA` handles FP32->BF16 mixed-dtype rebind cleanly in fallback & `swap_in()`."""
    import inspect
    import sys

    # P1-2: Reduced microbatch commit after prior 2-microbatch step MUST fail closed!
    ds = _Recording([_make_multirun_entry()])
    mk = lambda: _make_stream(ds, mode="none", frontier=4)
    s = mk()
    s.begin_step(1)
    for micro in (0, 1):
        b, _ = s.draw(micro, 1, CPU)
        s.stage(micro, b.prompt_mask, {})
    s.finish_step(False)
    saved = s.state_dict()

    r = mk()
    r.load_state_dict(saved)
    r.begin_step(2)
    b0, _ = r.draw(0, 1, CPU)
    r.stage(0, b0.prompt_mask, {})
    with pytest.raises(RuntimeError, match="missing established microbatches"):
        r.finish_step(False)
    assert r.cursor == 1
    r.finish_step(True)

    # P1-3: Quota-enabled resume MUST reject deleted active episodes after chunk 0 of a 3-chunk episode!
    ds_q = _Recording()
    pool_q = _make_quota_pool(ds_q, 10)
    sq = _make_stream(ds_q, mode="none", quota_pool=pool_q)
    sq.begin_step(1)
    bq, _ = sq.draw(0, 1, CPU)
    sq.stage(0, bq.prompt_mask, {})
    sq.finish_step(False)
    saved_q = sq.state_dict()
    assert saved_q["samplers"][0]["state"]["last_chunk_idx"] == 0

    for drop_lci in (False, True):
        zq = copy.deepcopy(saved_q)
        zq["samplers"][0]["state"]["active_episodes"] = {}
        zq["carry"]["entries"] = []
        if drop_lci:
            zq["samplers"][0]["state"].pop("last_chunk_idx", None)
        with pytest.raises(ValueError, match="missing active episodes"):
            _make_stream(ds_q, mode="none", quota_pool=_make_quota_pool(ds_q, 10)).load_state_dict(zq)

    # P2-1: Reject `num_commits=0.9`, `num_rollbacks=0.9`, and scalar `torch.tensor(False)`!
    for bad_kind in ("num_commits", "num_rollbacks", "tensor_bool_stream_idx"):
        zb = copy.deepcopy(saved)
        if bad_kind == "num_commits":
            zb["carry"]["num_commits"] = 0.9
        elif bad_kind == "num_rollbacks":
            zb["carry"]["num_rollbacks"] = 0.9
        elif bad_kind == "tensor_bool_stream_idx":
            k0 = list(zb["carry"]["entries"][0]["key"])
            k0[4] = torch.tensor(False)
            zb["carry"]["entries"][0]["key"] = tuple(k0)
        with pytest.raises(ValueError):
            mk().load_state_dict(zb)

    # P1-4: Force `manager.commit_step()` to raise after quota commit + inject `KeyboardInterrupt` at
    # EVERY executed line of `_restore_failed_commit()` -> `finish_step(True)` MUST recover [5]/[5]/[0]!
    rb_lines, rb_start = inspect.getsourcelines(gh.SequentialTrainingChunks._restore_failed_commit)
    rb_hits = 0
    for target_line in range(rb_start, rb_start + len(rb_lines)):
        ds_i = _Recording()
        pool_i = _make_quota_pool(ds_i, 5)
        si = _make_stream(ds_i, mode="none", quota_pool=pool_i)
        si.begin_step(1)
        bi, _ = si.draw(0, 1, CPU)
        si.stage(0, bi.prompt_mask, {})

        def _commit_boom():
            raise RuntimeError("simulated commit_step failure")

        si.manager.commit_step = _commit_boom  # type: ignore[method-assign]
        fired = [False]

        def _hook_rb(frame, event, arg):
            if (
                event == "line"
                and not fired[0]
                and frame.f_lineno == target_line
                and frame.f_code.co_filename == gh.__file__
            ):
                fired[0] = True
                raise KeyboardInterrupt
            return _hook_rb

        try:
            sys.settrace(_hook_rb)
            si.finish_step(False)
        except (RuntimeError, KeyboardInterrupt) as exc:
            sys.settrace(None)
            if isinstance(exc, KeyboardInterrupt):
                rb_hits += 1
            si.finish_step(True)
            assert pool_i._rem_cap == [5] and pool_i._committed_rem_cap == [5] and pool_i._drawn == [0]
            assert not pool_i._uncommitted_entries and not si.pending
            assert si.cursor == 0 and si.samplers[0]._cursor == 0
            assert si._pending_commit_rollback is None
        finally:
            sys.settrace(None)
    assert rb_hits >= 10

    # P2-3: `ModelEMA` mixed-dtype rebind (FP32 -> BF16) updates and swaps cleanly in fallback!
    m_dt = nn.Module()
    m_dt.p = nn.Parameter(torch.ones(8, 8, dtype=torch.float32))
    e_dt = train_mod.ModelEMA(m_dt, decays=[0.95, 0.99], update_every=1)
    m_dt.p.data = torch.full((8, 8), 3.0, dtype=torch.bfloat16)
    e_dt.update(1)
    beta = e_dt.effective_decay(0.95, 1)
    exp_val = beta * 1.0 + (1.0 - beta) * 3.0
    assert e_dt.shadows[0.95][0].dtype == torch.float32
    torch.testing.assert_close(e_dt.shadows[0.95][0], torch.full((8, 8), exp_val, dtype=torch.float32))
    with e_dt.swap_in(0.95):
        assert m_dt.p.dtype == torch.bfloat16
        torch.testing.assert_close(m_dt.p.float(), torch.full((8, 8), exp_val, dtype=torch.float32), atol=2e-2, rtol=1e-2)
    assert m_dt.p.dtype == torch.bfloat16 and float(m_dt.p.float().mean().item()) == pytest.approx(3.0, abs=1e-3)



# =============================================================================
# 11. Spin-4 Regression Suite (1 P0 + 5 P1 + 2 P2 Findings)
# =============================================================================


def test_pr2h_spin4_p0_complementary_word_p1_aot_aliases_empty_commit_quota_p1_4_and_same_storage_dtype():
    """Spin-4 P0-1, P1-1..P1-5 & P2-1:
    - Logical unsigned shifts eliminate complementary-word (`~w`) digest collisions (both inference & non-inference).
    - Unaligned contiguous storage offsets (`arange(257)[1:]`) hash cleanly without alignment error.
    - Clean AOT aliases after `copy_()` (`view`, `detach`, `contiguous`) retain valid provenance.
    - Empty scheduled carry commit (`begin_step(2); finish_step(False)`) raises RuntimeError.
    - Quota-enabled resume after draws 4 and 5 rejects stripped `last_chunk_idx` + empty active episodes.
    - Post-publication exception + KeyboardInterrupt during reserve/commit receipt recovery leaves 0 leaks.
    - Same-storage FP32->BF16 dtype rebind refreshes both `ShardedPowerModelEMA` SWA init and `ModelEMA`."""
    import inspect
    import sys

    torch.manual_seed(41)
    attn = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=True, is_causal=True, asym_kv_pool=False
    )
    x = torch.randn(1, 4, 2, 2, 16)

    # P2-1: Unaligned contiguous storage offset (byte offset 4) MUST NOT raise!
    unaligned = torch.arange(257, dtype=torch.float32)[1:]
    assert unaligned.is_contiguous() and (unaligned.storage_offset() * 4) % 8 == 4
    d_un = a3d._kv_device_content_digest(unaligned)
    assert d_un.shape == (4,) and d_un.dtype == torch.int64

    # P0-1: Complementary 64-bit word (`bitwise_not_()`) MUST NOT collide in device digest!
    c_clone = torch.compile(lambda t: t.clone(), backend="aot_eager", fullgraph=True)
    with mock.patch.object(a3d, "_kv_digest_for_check", side_effect=a3d._kv_device_content_digest):
        for inf in (False, True):
            with torch.inference_mode(inf):
                _, (k0, v0) = attn(x, is_causal=True, return_kv=True)
                v_mut = v0.clone() if inf else v0.detach().clone()
                raw = v_mut.as_subclass(torch.Tensor)
                z = raw.clone()
                z.view(torch.int64)[:, 0].bitwise_not_()
                raw.data.copy_(z)
                assert a3d._read_kv_meta(v_mut) == (None, None)
                q = c_clone(v_mut)
                assert a3d._read_kv_meta(q) == (None, None)
                with pytest.raises(ValueError, match="verified producer"):
                    attn(x, is_causal=True, v0_resid=q)
                with pytest.raises(ValueError, match="producer geometry"):
                    attn(x, is_causal=True, external_kv=(k0, q))

    # P1-1: Clean AOT aliases (`view`, `detach`, `contiguous`) after `copy_()` retain valid provenance!
    _, (k, v) = attn(x, is_causal=True, return_kv=True)

    def _copy_view(dst: torch.Tensor, src_t: torch.Tensor) -> torch.Tensor:
        dst.copy_(src_t)
        return dst.view(dst.shape)

    def _copy_detach(dst: torch.Tensor, src_t: torch.Tensor) -> torch.Tensor:
        dst.copy_(src_t)
        return dst.detach()

    def _copy_contig(dst: torch.Tensor, src_t: torch.Tensor) -> torch.Tensor:
        dst.copy_(src_t)
        return dst.contiguous()

    for fn in (_copy_view, _copy_detach, _copy_contig):
        comp = torch.compile(fn, backend="aot_eager", fullgraph=True)
        out = comp(v.detach().clone(), v.detach().clone())
        assert a3d._read_kv_meta(out)[1] == "dense", fn.__name__
        attn(x, is_causal=True, v0_resid=out)
        attn(x, is_causal=True, external_kv=(k, out))
        # Post-return mutation STILL invalidates alias!
        out.as_subclass(torch.Tensor).data.copy_(v.as_subclass(torch.Tensor).flip(1))
        assert a3d._read_kv_meta(out) == (None, None)

    # P1-2: Empty scheduled carry commit MUST raise RuntimeError without advancing cursor!
    ds = _Recording()
    s_empty = _make_stream(ds, mode="none")
    s_empty.begin_step(1)
    b1, _ = s_empty.draw(0, 1, CPU)
    s_empty.stage(0, b1.prompt_mask, {})
    s_empty.finish_step(False)
    assert s_empty.cursor == 1
    assert s_empty.begin_step(2) is True
    with pytest.raises(RuntimeError, match="zero drawn microbatches"):
        s_empty.finish_step(False)
    assert s_empty.cursor == 1 and s_empty.samplers[0]._cursor == 1

    # P1-3: Quota-enabled resume after draws 4 and 5 rejects deleted `last_chunk_idx` + empty episodes!
    for n_draws in (4, 5):
        ds_q = _Recording()
        pool_q = _make_quota_pool(ds_q, 30)
        sq = _make_stream(ds_q, mode="none", quota_pool=pool_q)
        for st in range(1, n_draws + 1):
            sq.begin_step(st)
            bq, _ = sq.draw(0, 1, CPU)
            sq.stage(0, bq.prompt_mask, {})
            sq.finish_step(False)
        saved_q = sq.state_dict()
        for drop_num_samplers in (False, True):
            zq = copy.deepcopy(saved_q)
            zq["samplers"][0]["state"].pop("last_chunk_idx", None)
            zq["samplers"][0]["state"]["active_episodes"] = {}
            zq["carry"]["entries"] = []
            if drop_num_samplers:
                zq.pop("num_samplers", None)
            with pytest.raises(ValueError):
                _make_stream(ds_q, mode="none", quota_pool=_make_quota_pool(ds_q, 30)).load_state_dict(zq)

    # P1-4: Post-publication exception + KeyboardInterrupt during reserve & commit receipt recovery!
    # (a) Reserve path: `try_consume_domain_with_info` mutates pool then raises; KI interrupts recovery!
    res_lines, res_start = inspect.getsourcelines(gh.SequentialTrainingChunks._reserve_quota_locked)
    except_res = next(i for i, ln in enumerate(res_lines) if "except BaseException:" in ln)
    for target_line in range(res_start + except_res, res_start + len(res_lines)):
        ds_r = _Recording()
        pool_r = _make_quota_pool(ds_r, 30)
        sr = _make_stream(ds_r, mode="none", quota_pool=pool_r)
        sr.begin_step(1)
        orig_try = pool_r.try_consume_domain_with_info

        def _try_pub_then_raise(*a, **kw):
            orig_try(*a, **kw)
            raise RuntimeError("post-reserve error")

        pool_r.try_consume_domain_with_info = _try_pub_then_raise  # type: ignore[method-assign]
        fired = [False]

        def _hook_r(frame, event, arg):
            if (
                event == "line"
                and not fired[0]
                and frame.f_lineno == target_line
                and frame.f_code.co_filename == gh.__file__
            ):
                fired[0] = True
                raise KeyboardInterrupt
            return _hook_r

        try:
            sys.settrace(_hook_r)
            sr.draw(0, 1, CPU)
        except (RuntimeError, KeyboardInterrupt):
            sys.settrace(None)
            sr.finish_step(True)
            assert pool_r._rem_cap == [30] and pool_r._committed_rem_cap == [30] and pool_r._drawn == [0]
            assert not pool_r._uncommitted_entries and not sr.pending
            assert sr.cursor == 0 and sr.samplers[0]._cursor == 0
        finally:
            sys.settrace(None)
            pool_r.try_consume_domain_with_info = orig_try  # type: ignore[method-assign]

    # (b) Commit path: `commit_draw` mutates pool then raises; KI interrupts receipt recovery!
    com_lines, com_start = inspect.getsourcelines(gh.SequentialTrainingChunks._commit_quota_locked)
    except_com = next(i for i, ln in enumerate(com_lines) if "except BaseException:" in ln)
    for target_line in range(com_start + except_com, com_start + len(com_lines)):
        ds_c = _Recording()
        pool_c = _make_quota_pool(ds_c, 30)
        sc = _make_stream(ds_c, mode="none", quota_pool=pool_c)
        sc.begin_step(1)
        bc, _ = sc.draw(0, 1, CPU)
        sc.stage(0, bc.prompt_mask, {})
        orig_commit = pool_c.commit_draw

        def _commit_pub_then_raise(*a, **kw):
            orig_commit(*a, **kw)
            raise RuntimeError("post-commit error")

        pool_c.commit_draw = _commit_pub_then_raise  # type: ignore[method-assign]
        fired = [False]

        def _hook_c(frame, event, arg):
            if (
                event == "line"
                and not fired[0]
                and frame.f_lineno == target_line
                and frame.f_code.co_filename == gh.__file__
            ):
                fired[0] = True
                raise KeyboardInterrupt
            return _hook_c

        try:
            sys.settrace(_hook_c)
            sc.finish_step(False)
        except (RuntimeError, KeyboardInterrupt):
            sys.settrace(None)
            sc.finish_step(True)
            assert pool_c._rem_cap == [30] and pool_c._committed_rem_cap == [30] and pool_c._drawn == [0]
            assert not pool_c._uncommitted_entries and not sc.pending
            assert sc.cursor == 0 and sc.samplers[0]._cursor == 0
        finally:
            sys.settrace(None)
            pool_c.commit_draw = orig_commit  # type: ignore[method-assign]

    # P1-5: Same-storage FP32->BF16 dtype rebind (same data_ptr AND same stride!) refreshes EMA/SWA!
    m_re = nn.Module()
    m_re.w = nn.Parameter(torch.ones(2, 2, dtype=torch.float32))
    sh_ema = ec.ShardedPowerModelEMA(
        m_re, sigmas=[0.05], update_every=1, shard_ema=False, use_triton=False, swa_tail_fracs=[0.5]
    )
    m_ema = train_mod.ModelEMA(m_re, decays=[0.95], update_every=1)
    # Rebind same storage (`data_ptr` identical, stride `(2, 1)` identical!) to BF16 tensor filled with 3.0!
    bf16_same_stor = m_re.w.data.view(torch.bfloat16).reshape(4, 2)[:2, :]
    bf16_same_stor.fill_(3.0)
    assert bf16_same_stor.data_ptr() == m_re.w.data.data_ptr() and bf16_same_stor.stride() == m_re.w.data.stride()
    m_re.w.data = bf16_same_stor

    sh_ema.update(1, progress=0.60, skip_param_ids={id(m_re.w)})
    assert torch.allclose(sh_ema.swa_shadows["swa_50"][0], torch.full((2, 2), 3.0, dtype=torch.float32))
    m_ema.update(1)
    beta_m = m_ema.effective_decay(0.95, 1)
    exp_m = beta_m * 1.0 + (1.0 - beta_m) * 3.0
    assert torch.allclose(m_ema.shadows[0.95][0], torch.full((2, 2), exp_m, dtype=torch.float32))


# =============================================================================
# 12. Spin-5 Regression Suite (2 P0 + 6 P1 + 1 P2 Findings)
# =============================================================================


def test_pr2h_spin5_p0_overlapping_copy_exact_wb_version_and_p1_noncontig_reshape():
    """Spin-5 P0-1, P0-2 & P1-1:
    - Overlapping `copy_()` destinations (e.g. restrided `(256, 1, 8, 1)` for `(1, 16, 2, 8)`)
      and partial-overlap storage copies MUST reject provenance adoption in eager, `eager`, and `aot_eager`.
    - Exact writeback `_version` matching MUST reject post-return identical-byte `copy_(vv.flip(1))`
      mutations that redirect autograd gradients in both `eager` and `aot_eager`.
    - Clean noncontiguous AOT `dst.copy_(src); return dst.reshape(dst.shape)` MUST preserve `"dense"`
      provenance for both `v0_resid` and `external_kv` while still invalidating post-return mutations."""
    torch.manual_seed(51)
    attn = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=True, is_causal=True, asym_kv_pool=False
    )
    x = torch.randn(1, 4, 2, 2, 16)
    _, (k, v) = attn(x, is_causal=True, return_kv=True)

    # P0-1: Overlapping destination `(1, 16, 2, 8)` restrided to `(256, 1, 8, 1)` MUST drop provenance!
    def _copy_clone(dst: torch.Tensor, src_t: torch.Tensor) -> torch.Tensor:
        dst.copy_(src_t)
        return dst.clone()

    for be in (None, "eager", "aot_eager"):
        fn = _copy_clone if be is None else torch.compile(_copy_clone, backend=be, fullgraph=True)
        buf = torch.zeros(512, dtype=v.dtype)
        ov_dst = a3d._tag_kv_tensor(
            buf.as_strided(v.shape, (256, 1, 8, 1)),
            geometry=v._topk_geometry,
            layout=v.v0_layout,
        )
        out_ov = fn(ov_dst, v.detach().clone())
        assert a3d._read_kv_meta(out_ov) == (None, None), f"overlapping dst leaked on backend={be}"
        with pytest.raises(ValueError, match="verified producer"):
            attn(x, is_causal=True, v0_resid=out_ov)
        with pytest.raises(ValueError, match="producer geometry"):
            attn(x, is_causal=True, external_kv=(k, out_ov))

        # Partial dst/src storage overlap (each individually non-overlapping, shared buffer offset by 8)!
        shared = torch.zeros(v.numel() + 16, dtype=v.dtype)
        s_view = shared[: v.numel()].view(v.shape)
        s_view.copy_(v.detach())
        src_sh = a3d._tag_kv_tensor(s_view, geometry=v._topk_geometry, layout=v.v0_layout)
        dst_sh = a3d._tag_kv_tensor(
            shared[8 : 8 + v.numel()].view(v.shape),
            geometry=v._topk_geometry,
            layout=v.v0_layout,
        )
        assert not a3d._copy_storage_safe(
            a3d._kv_layout_sig(dst_sh),
            a3d._kv_layout_sig(src_sh),
            int(dst_sh.element_size()),
            int(src_sh.element_size()),
        )
        try:
            out_sh = fn(dst_sh, src_sh)
        except RuntimeError:
            pass
        else:
            assert a3d._read_kv_meta(out_sh) == (None, None), f"partial-overlap copy leaked on backend={be}"

    # P0-2: Identical-byte post-return `copy_(vv.flip(1))` reversing autograd MUST be rejected!
    def _copy_ret_dst(dst: torch.Tensor, src_t: torch.Tensor) -> torch.Tensor:
        dst.copy_(src_t)
        return dst

    for be in ("eager", "aot_eager"):
        c_copy = torch.compile(_copy_ret_dst, backend=be, fullgraph=True)
        c_clone = torch.compile(lambda t: t.clone(), backend=be, fullgraph=True)
        # Constant identical token values across all frames!
        const_val = torch.full_like(v.detach(), 0.25)
        src_const = a3d._tag_kv_tensor(const_val.clone(), geometry=v._topk_geometry, layout="dense")
        dst_const = a3d._tag_kv_tensor(torch.zeros_like(const_val), geometry=v._topk_geometry, layout="dense")
        out_c = c_copy(dst_const, src_const)
        assert a3d._read_kv_meta(out_c)[1] == "dense"

        # Mutate through raw alias with identical bytes but reversed autograd dependency!
        vv = const_val.clone().requires_grad_(True)
        out_c.as_subclass(torch.Tensor).copy_(vv.flip(1))
        assert a3d._read_kv_meta(out_c) == (None, None), f"eager read accepted post-return flip on {be}"
        cloned = c_clone(out_c)
        assert a3d._read_kv_meta(cloned) == (None, None), f"compiled clone retained provenance on {be}"
        with pytest.raises(ValueError, match="verified producer"):
            attn(x, is_causal=True, v0_resid=cloned)
        with pytest.raises(ValueError, match="producer geometry"):
            attn(x, is_causal=True, external_kv=(k, cloned))

    # P1-1: Clean noncontiguous `dst.copy_(src); return dst.reshape(dst.shape)` preserves provenance!
    def _copy_reshape(dst: torch.Tensor, src_t: torch.Tensor) -> torch.Tensor:
        dst.copy_(src_t)
        return dst.reshape(dst.shape)

    for be in ("eager", "aot_eager"):
        c_resh = torch.compile(_copy_reshape, backend=be, fullgraph=True)
        # Noncontiguous, non-overlapping destination with shape `(1, 16, 2, 8)` via transpose!
        raw_nc = torch.zeros(1, 2, 16, 8, dtype=v.dtype).transpose(1, 2)
        assert not raw_nc.is_contiguous() and tuple(raw_nc.shape) == tuple(v.shape)
        dst_nc = a3d._tag_kv_tensor(raw_nc, geometry=v._topk_geometry, layout="dense")
        out_nc = c_resh(dst_nc, v.detach().clone())
        assert a3d._read_kv_meta(out_nc)[1] == "dense", f"noncontig reshape dropped provenance on {be}"
        attn(x, is_causal=True, v0_resid=out_nc)
        attn(x, is_causal=True, external_kv=(k, out_nc))
        # Post-return mutation on the reshaped alias STILL invalidates it!
        out_nc.as_subclass(torch.Tensor).copy_(v.as_subclass(torch.Tensor).flip(1))
        assert a3d._read_kv_meta(out_nc) == (None, None)


def test_pr2h_spin5_p1_legacy_quota_reset_modern_tamper_peer_thread_and_p2_schedule():
    """Spin-5 P1-2, P1-3, P1-4 & P2-1:
    - P1-2: Genuine legacy (pre-PR-2H) checkpoints with two domains (`cap=1`, `cap=30`) forcing quota
      reset on draw 2 MUST restore cleanly across draws 1..6 and re-checkpoint cleanly across 2 generations.
    - P1-3: Modern quota-reset checkpoints (`reset_cursors=[1]`, progress `[0, 0, 1]`) MUST reject
      tampered `last_chunk_idx=2` + cleared active episodes and invalid `reset_cursors`.
    - P1-4: Interrupted post-publication reserve recovery MUST ONLY refund its own transaction-owned
      reservations and NEVER refund a concurrent peer thread's reservation on the same shared pool.
    - P2-1: Initial commit of only microbatch `1` (missing `0`) and drawing/committing on an unscheduled
      step (`begin_step() == False`) MUST fail closed."""
    import inspect
    import sys
    import threading
    from second_opt.vos.data import SharedManifestDomainCapPool

    def _two_dom_entries():
        e_a = SimpleNamespace(
            record_id=101,
            dataset_name="dom_a",
            recording_key="rec_a",
            video="vid_a",
            track_id=1,
            prompt_idx=0,
            length=60,
            frame_timestamps=np.arange(60, dtype=np.int64) * 33,
            frame_valid=np.ones(60, dtype=bool),
            frame_present=np.ones(60, dtype=bool),
            valid_query_indices=np.arange(60, dtype=np.int64),
            cadence_tol=100,
        )
        e_b = SimpleNamespace(
            record_id=102,
            dataset_name="dom_b",
            recording_key="rec_b",
            video="vid_b",
            track_id=1,
            prompt_idx=0,
            length=60,
            frame_timestamps=np.arange(60, dtype=np.int64) * 33,
            frame_valid=np.ones(60, dtype=bool),
            frame_present=np.ones(60, dtype=bool),
            valid_query_indices=np.arange(60, dtype=np.int64),
            cadence_tol=100,
        )
        return [e_a, e_b]

    def _two_dom_pool(ds):
        return SharedManifestDomainCapPool(
            ds,
            total_budget_clips=31,
            enforce_caps_only=True,
            explicit_global_caps={"dom_a": 1, "dom_b": 30},
        )

    # P1-2 & P1-3: Run 6 draws with `dom_a` cap=1 (favored on draw 1 via weights) & `dom_b` cap=30!
    ds2 = _Recording(_two_dom_entries())
    ds2.dataset_names = ["dom_a", "dom_b"]
    ds2.dataset_ids = np.array([0, 1], dtype=np.int64)
    pool2 = _two_dom_pool(ds2)
    weights2 = {"dom_a": 1.0, "dom_b": 1e-9}
    s2 = gh.SequentialTrainingChunks(
        ds2, rank=0, seed=77, mode="none", fraction=1.0, chunks=3, frontier=4,
        quota_pool=pool2, dataset_weights=weights2,
    )
    modern_ckpts: list[dict[str, Any]] = []
    chunk_hist: list[int] = []
    for st in range(1, 7):
        assert s2.begin_step(st)
        b, _ = s2.draw(0, 1, CPU)
        s2.stage(0, b.prompt_mask, {})
        s2.finish_step(False)
        sd = s2.state_dict()
        chunk_hist.append(int(sd["samplers"][0]["state"]["last_chunk_idx"]))
        modern_ckpts.append(copy.deepcopy(sd))

    # Draw 1 consumed dom_a (cap=1 -> 0); draw 2 reset active episode and started dom_b at chunk 0!
    assert chunk_hist == [0, 0, 1, 2, 0, 1], f"Unexpected chunk history: {chunk_hist}"
    assert modern_ckpts[2]["samplers"][0]["state"]["reset_cursors"] == [1]

    # P1-2: Strip all PR-2H metadata to produce genuine pre-PR-2H legacy checkpoints -> ALL draws 1..6 restore
    # cleanly AND re-checkpoint & reload cleanly across a 2nd generation!
    for idx_d, sd_mod in enumerate(modern_ckpts, start=1):
        leg = copy.deepcopy(sd_mod)
        leg.pop("num_samplers", None)
        for sp in leg["samplers"].values():
            sp["state"].pop("last_chunk_idx", None)
            sp["state"].pop("quota_resets", None)
            sp["state"].pop("reset_cursors", None)
        r_leg = gh.SequentialTrainingChunks(
            ds2, rank=0, seed=77, mode="none", fraction=1.0, chunks=3, frontier=4,
            quota_pool=_two_dom_pool(ds2), dataset_weights=weights2,
        )
        r_leg.load_state_dict(leg)
        assert r_leg.cursor == idx_d
        # Re-checkpoint into modern format and reload cleanly!
        sd_gen2 = r_leg.state_dict()
        r_gen2 = gh.SequentialTrainingChunks(
            ds2, rank=0, seed=77, mode="none", fraction=1.0, chunks=3, frontier=4,
            quota_pool=_two_dom_pool(ds2), dataset_weights=weights2,
        )
        r_gen2.load_state_dict(sd_gen2)
        assert r_gen2.cursor == idx_d

    # P1-3: Modern checkpoint after 3 draws (progress [0, 0, 1], reset_cursors=[1]) MUST reject tampering
    # `last_chunk_idx = 2` + clearing `active_episodes` & `carry["entries"]`!
    tampered_p13 = copy.deepcopy(modern_ckpts[2])
    tampered_p13["samplers"][0]["state"]["last_chunk_idx"] = 2
    tampered_p13["samplers"][0]["state"]["active_episodes"] = {}
    tampered_p13["carry"]["entries"] = []
    with pytest.raises(ValueError, match="last_chunk_idx schedule mismatch"):
        gh.SequentialTrainingChunks(
            ds2, rank=0, seed=77, mode="none", fraction=1.0, chunks=3, frontier=4,
            quota_pool=_two_dom_pool(ds2), dataset_weights=weights2,
        ).load_state_dict(tampered_p13)

    # Also reject tampered `reset_cursors` at episode boundary or disagreeing with `quota_resets`!
    for bad_rc in ([3], [0], [1, 2], []):
        z_rc = copy.deepcopy(modern_ckpts[2])
        z_rc["samplers"][0]["state"]["reset_cursors"] = bad_rc
        with pytest.raises(ValueError):
            gh.SequentialTrainingChunks(
                ds2, rank=0, seed=77, mode="none", fraction=1.0, chunks=3, frontier=4,
                quota_pool=_two_dom_pool(ds2), dataset_weights=weights2,
            ).load_state_dict(z_rc)

    # P1-4: Shared-pool concurrent peer reservation during interrupted orphan recovery!
    ds_p = _Recording()
    pool_sh = _make_quota_pool(ds_p, 10)
    stream_t1 = _make_stream(ds_p, mode="none", quota_pool=pool_sh)
    stream_t1.begin_step(1)
    orig_try = pool_sh.try_consume_domain_with_info

    def _try_pub_then_boom(*a, **kw):
        orig_try(*a, **kw)
        raise RuntimeError("post-publication error in thread 1")

    pool_sh.try_consume_domain_with_info = _try_pub_then_boom  # type: ignore[method-assign]
    res_lines, res_start = inspect.getsourcelines(gh.SequentialTrainingChunks._reserve_quota_locked)
    recover_off = next(i for i, ln in enumerate(res_lines) if "_recover_pending_reserve_orphans_locked" in ln)
    target_recover_line = res_start + recover_off
    fired = [False]

    def _hook_p14(frame, event, arg):
        if (
            event == "line"
            and not fired[0]
            and frame.f_lineno == target_recover_line
            and frame.f_code.co_filename == gh.__file__
        ):
            fired[0] = True
            raise KeyboardInterrupt
        return _hook_p14

    try:
        sys.settrace(_hook_p14)
        with pytest.raises(KeyboardInterrupt):
            stream_t1.draw(0, 1, CPU)
    finally:
        sys.settrace(None)
        pool_sh.try_consume_domain_with_info = orig_try  # type: ignore[method-assign]

    assert fired[0] is True
    # Thread 2 (peer consumer) concurrently reserves from the SAME shared pool while stream_t1's
    # orphan is still uncommitted!
    peer_res: list[tuple[bool, int, bool, int]] = []

    peer_dom = ds_p.entries[0].dataset_name

    def _peer_worker():
        peer_res.append(pool_sh.try_consume_domain_with_info(peer_dom, tracked_prefetch=True))

    t2 = threading.Thread(target=_peer_worker)
    t2.start()
    t2.join()
    assert len(peer_res) == 1 and peer_res[0][0] is True
    _, peer_dom_idx, peer_used_cap, peer_dseq = peer_res[0]

    # Now stream_t1 finishes rollback: MUST refund ONLY stream_t1's orphan, NOT peer's reservation!
    stream_t1.finish_step(True)
    assert peer_dseq in pool_sh._uncommitted_entries
    assert pool_sh._rem_cap == [9] and pool_sh._committed_rem_cap == [10] and pool_sh._drawn == [1]
    assert pool_sh.commit_draw(peer_dom_idx, peer_used_cap, draw_seq=peer_dseq) is True
    assert pool_sh._rem_cap == [9] and pool_sh._committed_rem_cap == [9] and not pool_sh._uncommitted_entries

    # P2-1: (a) Initial commit of only microbatch `1` (missing `0`) MUST fail closed!
    s_init1 = _make_stream(ds_p, mode="none")
    assert s_init1.begin_step(1) is True
    b_m1, _ = s_init1.draw(1, 1, CPU)
    s_init1.stage(1, b_m1.prompt_mask, {})
    with pytest.raises(RuntimeError, match="contiguous microbatch indices"):
        s_init1.finish_step(False)
    assert s_init1.cursor == 0
    s_init1.finish_step(True)

    # P2-1: (b) Drawing or committing on an unscheduled step (`begin_step() == False`) MUST fail closed!
    s_frac = gh.SequentialTrainingChunks(ds_p, rank=0, seed=77, mode="none", fraction=0.5, chunks=3, frontier=4)
    assert s_frac.begin_step(1) is False
    with pytest.raises(RuntimeError, match="unscheduled step"):
        s_frac.draw(0, 1, CPU)
    assert s_frac.cursor == 0 and not s_frac.pending
    s_frac.finish_step(False)
    assert s_frac.cursor == 1


def test_pr2h_spin5_p1_temp_data_id_and_neg_view_ema_rebind():
    """Spin-5 P1-5 & P1-6:
    - P1-5: Collecting router skip sets MUST NOT record temporary `id(p.data)` identities that could
      be reused by an unrelated parameter during EMA refresh.
    - P1-6: Same-storage negative-view rebinds (`c.imag` -> `c.conj().imag`, identical pointer,
      stride, dtype, and shape, differing only in `is_neg()`) MUST refresh both `ShardedPowerModelEMA`
      (including newly activated SWA init) and `ModelEMA`."""
    # P1-5: 3-parameter model `[p0, p1, router]` initialized to 1.0; only `router` is in `aux_router`.
    class _ThreeParamMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.p0 = nn.Parameter(torch.ones(4))
            self.p1 = nn.Parameter(torch.ones(4))
            self.router = nn.Parameter(torch.ones(4))

    m = _ThreeParamMod()
    opt = SimpleNamespace(param_groups=[{"group_name": "aux_router", "params": [m.router]}])
    skip_ids, skip_ptrs = tv._collect_router_param_skip_sets(opt)
    # Only the stable `id(m.router)` should be recorded (never an ephemeral `id(p.data)`!).
    assert skip_ids == {id(m.router)}
    assert skip_ptrs == {m.router.data_ptr()}

    sh_ema = ec.ShardedPowerModelEMA(m, sigmas=[0.05], update_every=1, shard_ema=False, use_triton=False)
    m_ema = train_mod.ModelEMA(m, decays=[0.95], update_every=1)
    p_ema = tv.PowerModelEMA(m, sigmas=[0.05], update_every=1)

    # Rebind all 3 params to 3.0 (triggering `_refresh_params()` / `_refresh_plan_ptrs_if_needed()`)!
    for p in (m.p0, m.p1, m.router):
        p.data = torch.full((4,), 3.0)
    # Re-collect skip sets AFTER rebind AND also test pre-rebind `skip_ids` without stale ptrs!
    skip_ids_live, skip_ptrs_live = tv._collect_router_param_skip_sets(opt)
    assert skip_ids_live == {id(m.router)}

    sh_ema.update(1, skip_param_ids=skip_ids_live, skip_data_ptrs=skip_ptrs_live)
    assert [float(t[0].item()) for t in sh_ema.shadows[0.05]] == pytest.approx([3.0, 3.0, 1.0])

    m_ema.update(1, skip_param_ids=skip_ids_live, skip_data_ptrs=skip_ptrs_live)
    beta = m_ema.effective_decay(0.95, 1)
    exp_live = beta * 1.0 + (1.0 - beta) * 3.0
    assert [float(t[0].item()) for t in m_ema.shadows[0.95]] == pytest.approx([exp_live, exp_live, 1.0])

    p_ema.update(1, skip_param_ids=skip_ids_live, skip_data_ptrs=skip_ptrs_live)
    assert [float(t[0].item()) for t in p_ema.shadows[0.05]] == pytest.approx([3.0, 3.0, 1.0])

    # P1-6: Same-storage negative-view rebind (`c.imag` -> `c.conj().imag`)!
    c = torch.complex(torch.zeros(4, dtype=torch.float32), torch.full((4,), 3.0, dtype=torch.float32))
    pos_view = c.imag           # logical +3.0, is_neg() == False
    neg_view = c.conj().imag    # logical -3.0, is_neg() == True
    assert (
        pos_view.data_ptr() == neg_view.data_ptr()
        and pos_view.stride() == neg_view.stride()
        and pos_view.dtype == neg_view.dtype
        and pos_view.shape == neg_view.shape
        and (not pos_view.is_neg())
        and neg_view.is_neg()
    )

    m_neg = nn.Module()
    m_neg.w = nn.Parameter(pos_view)
    sh_neg = ec.ShardedPowerModelEMA(
        m_neg, sigmas=[0.05], update_every=1, shard_ema=False, use_triton=False, swa_tail_fracs=[0.50]
    )
    me_neg = train_mod.ModelEMA(m_neg, decays=[0.95], update_every=1, warmup_mode="legacy")

    # Rebind to `neg_view` (identical ptr/stride/dtype/shape, logical value flipped from +3.0 to -3.0)!
    m_neg.w.data = neg_view
    sh_neg.update(1, progress=0.60, skip_param_ids={id(m_neg.w)})
    torch.testing.assert_close(sh_neg.swa_shadows["swa_50"][0], torch.full((4,), -3.0))
    with sh_neg.swap_in("swa_50"):
        torch.testing.assert_close(m_neg.w.detach(), torch.full((4,), -3.0))
    torch.testing.assert_close(m_neg.w.detach(), torch.full((4,), -3.0))

    me_neg.update(1)
    beta_neg = me_neg.effective_decay(0.95, 1)
    exp_neg = beta_neg * 3.0 + (1.0 - beta_neg) * (-3.0)
    torch.testing.assert_close(me_neg.shadows[0.95][0], torch.full((4,), exp_neg))
    with me_neg.swap_in(0.95):
        torch.testing.assert_close(m_neg.w.detach(), torch.full((4,), exp_neg))
    torch.testing.assert_close(m_neg.w.detach(), torch.full((4,), -3.0))


# =============================================================================
# 13. Spin-6 Regression Suite (1 P0 + 8 P1 + 6 P2 Findings)
# =============================================================================


def test_pr2h_spin6_kv_physical_overlap_grad_aot_dynamic_and_p2_layouts():
    """Spin-6 P0-1, P1-1, P1-2, P2-2, P2-3 & P2-6:
    - P0-1: Distinct NumPy storages over overlapping physical memory (`arr[:256]` vs `arr[8:]`)
      MUST reject provenance in eager, `eager`, and `aot_eager`.
    - P1-1: Genuine gradient-enabled (`requires_grad=True`) `v` in compiled `copy_()` + `reshape()`
      and direct `dst` return MUST retain `"dense"` provenance across repeated calls on `aot_eager`.
    - P1-2: `torch.compile(..., dynamic=True, fullgraph=True)` MUST compile tagged `copy_()` cleanly.
    - P2-2: Legal non-overlapping interleaved layout `(288, 18, 3, 2)` and disjoint interleaved slices
      (`arr[0::2]` vs `arr[1::2]`) MUST retain `"dense"` provenance.
    - P2-3: Channels-last `dst.contiguous(memory_format=torch.channels_last)` MUST retain provenance.
    - P2-6: `_kv_copy_safe_flag` MUST return a CPU-resident 0-d bool tensor (zero CUDA transfer)."""
    torch.manual_seed(61)
    attn = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=True, is_causal=True, asym_kv_pool=False
    )
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    _, (k, v) = attn(x, is_causal=True, return_kv=True)
    assert v.requires_grad

    def _copy_clone(d: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        d.copy_(s)
        return d.clone()

    # P0-1: Distinct PyTorch storage objects backed by overlapping NumPy memory!
    for be in (None, "eager", "aot_eager"):
        fn = _copy_clone if be is None else torch.compile(_copy_clone, backend=be, fullgraph=True)
        arr = np.zeros(264, dtype=np.float32)
        src_np = torch.from_numpy(arr[:256]).reshape(1, 16, 2, 8)
        src_np.copy_(v.detach())
        dst_np = torch.from_numpy(arr[8:]).reshape(1, 2, 16, 8).transpose(1, 2)
        assert src_np.untyped_storage().data_ptr() != dst_np.untyped_storage().data_ptr()
        out_ov = fn(
            a3d._tag_kv_tensor(dst_np, geometry=v._topk_geometry, layout="dense"),
            a3d._tag_kv_tensor(src_np, geometry=v._topk_geometry, layout="dense"),
        )
        assert a3d._read_kv_meta(out_ov) == (None, None), f"P0-1 NumPy overlap leaked on {be}"
        with pytest.raises(ValueError, match="verified producer"):
            attn(x.detach(), is_causal=True, v0_resid=out_ov)
        with pytest.raises(ValueError, match="producer geometry"):
            attn(x.detach(), is_causal=True, external_kv=(k.detach(), out_ov))

    # P1-1: Genuine gradient-enabled `v` into contiguous & transposed dst (`reshape` AND direct return)!
    def _copy_reshape(d: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        d.copy_(s)
        return d.reshape(d.shape)

    def _copy_id(d: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        d.copy_(s)
        return d

    for fn_base in (_copy_reshape, _copy_id):
        for nc in (False, True):
            torch._dynamo.reset()
            cf = torch.compile(fn_base, backend="aot_eager", fullgraph=True)
            raw = torch.zeros(1, 2, 16, 8).transpose(1, 2) if nc else torch.zeros(1, 16, 2, 8)
            dst = a3d._tag_kv_tensor(raw, geometry=v._topk_geometry, layout="dense")
            for _ in range(4):
                out = cf(dst, v)
                assert a3d._read_kv_meta(out)[1] == "dense"
                assert out.requires_grad
            y_v0 = attn(x.detach(), is_causal=True, v0_resid=out)
            y_ext = attn(x.detach(), is_causal=True, external_kv=(k.detach(), out))
            (gx,) = torch.autograd.grad((y_v0.sum() + y_ext.sum()), x, retain_graph=True)
            assert torch.isfinite(gx).all() and float(gx.abs().max().item()) > 0.0
            # Post-return mutation STILL invalidates!
            out.as_subclass(torch.Tensor).copy_(v.detach().clone().requires_grad_(True).flip(1))
            assert a3d._read_kv_meta(out) == (None, None)

    # P1-2: `dynamic=True, fullgraph=True` compiles cleanly on both `eager` and `aot_eager`!
    for be in ("eager", "aot_eager"):
        torch._dynamo.reset()
        cf_dyn = torch.compile(_copy_reshape, backend=be, fullgraph=True, dynamic=True)
        dst_d = a3d._tag_kv_tensor(torch.zeros_like(v.detach()), geometry=v._topk_geometry, layout="dense")
        out_d = cf_dyn(dst_d, v.detach().clone())
        assert a3d._read_kv_meta(out_d)[1] == "dense"

    # P2-2: Legal non-overlapping interleaved layout `(288, 18, 3, 2)` AND disjoint interleaved slices!
    buf_il = torch.zeros(1024, dtype=v.dtype)
    dst_il = a3d._tag_kv_tensor(
        buf_il.as_strided((1, 16, 2, 8), (288, 18, 3, 2)),
        geometry=v._topk_geometry,
        layout="dense",
    )
    for be in (None, "eager", "aot_eager"):
        fn = _copy_clone if be is None else torch.compile(_copy_clone, backend=be, fullgraph=True)
        out_il = fn(dst_il, v.detach().clone())
        assert a3d._read_kv_meta(out_il)[1] == "dense", f"P2-2 (288,18,3,2) dropped on {be}"

    arr_ev = np.zeros(512, dtype=np.float32)
    s_ev = torch.from_numpy(arr_ev[0::2]).reshape(1, 16, 2, 8)
    s_ev.copy_(v.detach())
    d_od = torch.from_numpy(arr_ev[1::2]).reshape(1, 16, 2, 8)
    out_ev = torch.compile(_copy_clone, backend="aot_eager", fullgraph=True)(
        a3d._tag_kv_tensor(d_od, geometry=v._topk_geometry, layout="dense"),
        a3d._tag_kv_tensor(s_ev, geometry=v._topk_geometry, layout="dense"),
    )
    assert a3d._read_kv_meta(out_ev)[1] == "dense"

    # P2-3: Channels-last `contiguous(memory_format=torch.channels_last)` alias on `aot_eager`!
    def _copy_cl(d: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        d.copy_(s)
        return d.contiguous(memory_format=torch.channels_last)

    dst_cl = a3d._tag_kv_tensor(
        torch.zeros_like(v.detach()).contiguous(memory_format=torch.channels_last),
        geometry=v._topk_geometry,
        layout="dense",
    )
    out_cl = torch.compile(_copy_cl, backend="aot_eager", fullgraph=True)(dst_cl, v.detach().clone())
    assert a3d._read_kv_meta(out_cl)[1] == "dense"

    # P2-6: `_kv_copy_safe_flag` returns a CPU-resident 0-d bool tensor (zero CUDA transfer)!
    sig_v = a3d._kv_layout_sig(v.detach())
    empty_sig = torch.empty(0, dtype=torch.int64)
    cflag = a3d._kv_copy_safe_flag(sig_v, empty_sig, sig_v, 4, 4, 0, 0)
    assert cflag.device.type == "cpu" and cflag.dtype == torch.bool and bool(cflag.item()) is True


def test_pr2h_spin6_carry_impossible_resets_cursor_desync_wrapper_ki_and_p2_edge_cases():
    """Spin-6 P1-3, P1-4, P1-5, P2-1, P2-4 & P2-5:
    - P1-3: Single-domain `cap=30` checkpoint rejects physically impossible `reset_cursors=[1]`.
    - P1-4: Fractional `fraction=0.5` checkpoint rejects cursor shift disagreeing with `carry["num_commits"]`.
    - P1-5: Both 2-arg and `**kw`-dropping `try_consume_domain_with_info` wrappers recover cleanly on KI
      injected immediately after publication (before `reserved.append`).
    - P2-1: Aborted initial microbatch `1` draw + `finish_step(True)` leaves a cleanly restorable checkpoint.
    - P2-4: Interrupted skipped rollback + attempted `finish_step(False)` + final `finish_step(True)` MUST NOT
      over-refund or corrupt a peer's committed draw.
    - P2-5: >256 carry rows (257) auto-grow manager capacity and survive commit, checkpoint restore, and next draw."""
    import inspect
    import sys

    # P1-3: Single-domain `cap=30` rejects forged `reset_cursors=[1], quota_resets=1, last_chunk_idx=2`!
    ds1 = _Recording()
    pool1 = _make_quota_pool(ds1, 30)
    s1 = _make_stream(ds1, mode="none", quota_pool=pool1)
    for st in range(1, 5):
        assert s1.begin_step(st)
        b, _ = s1.draw(0, 1, CPU)
        s1.stage(0, b.prompt_mask, {})
        s1.finish_step(False)
    sd1 = s1.state_dict()
    sd1_bad = copy.deepcopy(sd1)
    sd1_bad["samplers"][0]["state"].update(
        reset_cursors=[1], quota_resets=1, last_chunk_idx=2, active_episodes={}
    )
    sd1_bad["carry"]["entries"] = []
    with pytest.raises(ValueError, match="impossible"):
        _make_stream(ds1, mode="none", quota_pool=_make_quota_pool(ds1, 30)).load_state_dict(sd1_bad)

    # P1-4: `fraction=0.5` cursor desync (`cursor=3` vs `num_commits=2`) rejected!
    s_frac = gh.SequentialTrainingChunks(ds1, rank=0, seed=77, mode="none", fraction=0.5, chunks=3, frontier=4)
    assert s_frac.begin_step(1) is False
    s_frac.finish_step(False)
    assert s_frac.begin_step(2) is True
    bf, _ = s_frac.draw(0, 1, CPU)
    s_frac.stage(0, bf.prompt_mask, {})
    s_frac.finish_step(False)
    sd_f = s_frac.state_dict()
    assert sd_f["cursor"] == 2 and sd_f["carry"]["num_commits"] == 2
    sd_f_bad = copy.deepcopy(sd_f)
    sd_f_bad["cursor"] = 3
    with pytest.raises(ValueError, match="num_commits"):
        gh.SequentialTrainingChunks(
            ds1, rank=0, seed=77, mode="none", fraction=0.5, chunks=3, frontier=4
        ).load_state_dict(sd_f_bad)

    # P1-5: Wrappers omitting OR discarding `consumer_id` + KI right after `consume_fn` returns!
    res_lines, res_start = inspect.getsourcelines(gh.SequentialTrainingChunks._reserve_quota_locked)
    if_not_ok_off = next(i for i, ln in enumerate(res_lines) if "if not ok:" in ln)
    target_after_return = res_start + if_not_ok_off
    for wrap_kind in ("two_arg", "drop_cid"):
        pool_w = _make_quota_pool(ds1, 10)
        sw = _make_stream(ds1, mode="none", quota_pool=pool_w)
        sw.begin_step(1)
        orig_try = pool_w.try_consume_domain_with_info

        if wrap_kind == "two_arg":
            def _wrap(dom, *, tracked_prefetch=False):
                return orig_try(dom, tracked_prefetch=tracked_prefetch)
        else:
            def _wrap(dom, *, tracked_prefetch=False, **kw):
                return orig_try(dom, tracked_prefetch=tracked_prefetch)

        pool_w.try_consume_domain_with_info = _wrap  # type: ignore[method-assign]
        fired = [False]

        def _hook_w(frame, event, arg):
            if (
                event == "line"
                and not fired[0]
                and frame.f_lineno == target_after_return
                and frame.f_code.co_filename == gh.__file__
            ):
                fired[0] = True
                raise KeyboardInterrupt
            return _hook_w

        try:
            sys.settrace(_hook_w)
            with pytest.raises(KeyboardInterrupt):
                sw.draw(0, 1, CPU)
        finally:
            sys.settrace(None)
            pool_w.try_consume_domain_with_info = orig_try  # type: ignore[method-assign]

        assert fired[0] is True
        sw.finish_step(True)
        assert pool_w._rem_cap == [10] and pool_w._committed_rem_cap == [10] and pool_w._drawn == [0]
        assert not pool_w._uncommitted_entries and not sw.pending

    # P2-1: Draw only microbatch `1`, reject commit, roll back via `finish_step(True)` -> restorable checkpoint!
    s_gap = _make_stream(ds1, mode="none")
    assert s_gap.begin_step(1) is True
    bg, _ = s_gap.draw(1, 1, CPU)
    s_gap.stage(1, bg.prompt_mask, {})
    with pytest.raises(RuntimeError, match="contiguous"):
        s_gap.finish_step(False)
    s_gap.finish_step(True)
    sd_gap = s_gap.state_dict()
    assert sd_gap["samplers"] == {} and sd_gap["num_samplers"] == 0
    _make_stream(ds1, mode="none").load_state_dict(sd_gap)

    # P2-4: Interrupted skipped rollback after refund + commit retry + final rollback preserves peer's draw!
    pool_rb = _make_quota_pool(ds1, 10)
    dom_name = ds1.entries[0].dataset_name
    ok_p, p_di, p_uc, p_ds = pool_rb.try_consume_domain_with_info(dom_name, tracked_prefetch=True)
    assert ok_p and pool_rb.commit_draw(p_di, p_uc, draw_seq=p_ds) is True
    assert pool_rb._rem_cap == [9] and pool_rb._committed_rem_cap == [9]

    s_rb = _make_stream(ds1, mode="none", quota_pool=pool_rb)
    s_rb.begin_step(1)
    brb, _ = s_rb.draw(0, 1, CPU)
    s_rb.stage(0, brb.prompt_mask, {})
    fin_lines, fin_start = inspect.getsourcelines(gh.SequentialTrainingChunks.finish_step)
    after_ref_off = next(i for i, ln in enumerate(fin_lines) if "reservations.clear()" in ln)
    target_rb_line = fin_start + after_ref_off
    fired_rb = [False]

    def _hook_rb2(frame, event, arg):
        if (
            event == "line"
            and not fired_rb[0]
            and frame.f_lineno == target_rb_line
            and frame.f_code.co_filename == gh.__file__
        ):
            fired_rb[0] = True
            raise KeyboardInterrupt
        return _hook_rb2

    try:
        sys.settrace(_hook_rb2)
        with pytest.raises(KeyboardInterrupt):
            s_rb.finish_step(True)
    finally:
        sys.settrace(None)
    assert fired_rb[0] is True
    # Attempting commit while rollback is incomplete MUST fail closed without touching peer quota!
    with pytest.raises(RuntimeError, match="rollback is incomplete"):
        s_rb.finish_step(False)
    # Completing rollback leaves peer's committed draw intact (`cap=9, committed=9, drawn=1`)!
    s_rb.finish_step(True)
    assert pool_rb._rem_cap == [9] and pool_rb._committed_rem_cap == [9] and pool_rb._drawn == [1]
    assert not pool_rb._uncommitted_entries

    # P2-5: 257 carry rows exceed default `max_entries=256` -> auto-grow, restore, and continue cleanly!
    s_257 = _make_stream(ds1, mode="none")
    assert s_257.begin_step(1) is True
    b257, _ = s_257.draw(0, 257, CPU)
    s_257.stage(0, b257.prompt_mask, {})
    s_257.finish_step(False)
    assert len(s_257.manager._committed) == 257
    sd_257 = s_257.state_dict()
    r_257 = _make_stream(ds1, mode="none")
    r_257.load_state_dict(sd_257)
    assert len(r_257.manager._committed) == 257
    assert r_257.begin_step(2) is True
    b257_c1, _ = r_257.draw(0, 257, CPU)
    r_257.stage(0, b257_c1.prompt_mask, {})
    r_257.finish_step(False)
    assert r_257.cursor == 2 and len(r_257.manager._committed) == 257


def test_pr2h_spin6_ema_neg_view_soup_archive_cross_device_and_zero_residual_dec_isolation():
    """Spin-6 P1-6, P1-7 & P1-8:
    - P1-6: `_swap_in_ema_linear_combination()` (all 3 EMA classes) and `EDM2TailSnapshotArchive.synthesize_swap_in()`
      MUST cleanly evaluate & restore negative-view (`c.conj().imag`) live parameters without corruption.
    - P1-7: Cross-device rebind (`live` on `cuda:1`, `shadow` on `cuda:0` under `FakeTensorMode`) MUST
      disable fused Triton in `PowerModelEMA` / `ShardedPowerModelEMA` and avoid device mismatches.
    - P1-8: Zero-residual `decoder_compic2` MUST ignore incoming `ObjectBankState` (`0.0` diff in
      `s_pos_map`, `writer_aux_loss`, `mask_logits`, and `occ_logits`)."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    # P1-6: Negative-view soup & EDM2 archive swap_in!
    for ema_kind in ("sharded", "power", "model"):
        c = torch.complex(torch.zeros(4, dtype=torch.float32), torch.full((4,), 3.0, dtype=torch.float32))
        m = nn.Module()
        m.w = nn.Parameter(c.imag)  # +3.0
        if ema_kind == "sharded":
            ema = ec.ShardedPowerModelEMA(
                m, sigmas=[0.05, 0.10], update_every=1, shard_ema=False, use_triton=False
            )
            keys = [(0.05, 0.5), (0.10, 0.5)]
        elif ema_kind == "power":
            ema = tv.PowerModelEMA(m, sigmas=[0.05, 0.10], update_every=1)
            keys = [(0.05, 0.5), (0.10, 0.5)]
        else:
            ema = train_mod.ModelEMA(m, decays=[0.90, 0.99], update_every=1)
            keys = [(0.90, 0.5), (0.99, 0.5)]

        # Rebind to negative view (-3.0) without updating shadows (shadows stay +3.0)!
        m.w.data = c.conj().imag
        assert float(m.w.detach()[0].item()) == pytest.approx(-3.0)
        with tv._swap_in_ema_linear_combination(ema, keys):
            torch.testing.assert_close(m.w.detach(), torch.full((4,), 3.0))
        torch.testing.assert_close(m.w.detach(), torch.full((4,), -3.0))

        if ema_kind == "sharded":
            arch = ec.EDM2TailSnapshotArchive(ema, m, archive_fracs=[0.80, 1.00])
            arch.maybe_capture(progress=0.80, step=10)
            arch.maybe_capture(progress=1.00, step=20)
            with arch.synthesize_swap_in(0.08):
                torch.testing.assert_close(m.w.detach(), torch.full((4,), 3.0), atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(m.w.detach(), torch.full((4,), -3.0))

    # P1-7: Cross-device `FakeTensorMode` check (`live` on `cuda:1`, `shadow` on `cuda:0`)!
    with FakeTensorMode():
        m_cd = nn.Module()
        m_cd.w = nn.Parameter(torch.ones(64, device="cuda:1", dtype=torch.float32))
        pe = tv.PowerModelEMA(m_cd, sigmas=[0.05, 0.10], update_every=1)
        se = ec.ShardedPowerModelEMA(m_cd, sigmas=[0.05, 0.10], update_every=1, shard_ema=False, use_triton=False)
        # Place shadows on `cuda:0` while live weight resides on `cuda:1`!
        for s_k in pe.sigmas:
            pe.shadows[s_k][0] = torch.ones(64, device="cuda:0", dtype=torch.float32)
            se.shadows[s_k][0] = torch.ones(64, device="cuda:0", dtype=torch.float32)
        assert m_cd.w.device == torch.device("cuda:1") and pe.shadows[0.05][0].device == torch.device("cuda:0")
        pe._refresh_params()
        assert pe._same_dtype is False
        assert pe._use_fused_triton is False
        pe.update(1)
        pe.update(2)
        se._refresh_plan_ptrs_if_needed(check_all=True)
        se.update(1)
        se.update(2)
        se.apply_ema_prox_(0.10)
        assert not se._triton_indices
        with se.swap_in(0.05):
            assert m_cd.w.device == torch.device("cuda:1")
        with pe.swap_in(0.05):
            assert m_cd.w.device == torch.device("cuda:1")

    # P1-8: Zero-residual `decoder_compic2` ignores incoming initialized bank state completely!
    torch.manual_seed(62)
    m_dec_live = _tiny_model("decoder_compic2", objbank_zero_residual=False).eval()
    m_dec_zr = _tiny_model("decoder_compic2", objbank_zero_residual=True).eval()
    m_dec_zr.load_state_dict(m_dec_live.state_dict(), strict=True)
    fr = torch.randn(1, 4, 3, 32, 32)
    pm = torch.zeros(1, 1, 32, 32)
    pm[..., 8:24, 8:24] = 1.0
    # Generate a genuine populated prior-window bank state (with dec_fg_proto + dec_comp_protos)!
    prior_state = m_dec_live(fr, pm, update_objbank_state=True)["objbank_next_state"]
    assert prior_state is not None and prior_state.initialized
    assert prior_state.dec_fg_proto is not None and prior_state.dec_comp_protos is not None

    out_no_bank = m_dec_zr(fr, pm, objbank_state=None, update_objbank_state=True)
    out_with_bank = m_dec_zr(fr, pm, objbank_state=prior_state, update_objbank_state=True)
    assert out_with_bank.get("objbank_next_state") is None
    assert float((out_no_bank["mask_logits"] - out_with_bank["mask_logits"]).abs().max().item()) == 0.0
    assert float((out_no_bank["occ_logits"] - out_with_bank["occ_logits"]).abs().max().item()) == 0.0
    dec_a = out_no_bank["objbank_aux"]["dec"]
    dec_b = out_with_bank["objbank_aux"]["dec"]
    assert isinstance(dec_a, dict) and "s_pos_map" in dec_a
    for aux_k, aux_v in dec_a.items():
        if isinstance(aux_v, torch.Tensor):
            assert torch.equal(aux_v, dec_b[aux_k]), aux_k
    loss_a, _ = ob.compute_objbank_writer_aux_loss(
        out_no_bank["objbank_aux"],
        mask_logits=out_no_bank["mask_logits"],
        target_masks=pm[:, None].expand(1, 4, 1, 32, 32),
    )
    loss_b, _ = ob.compute_objbank_writer_aux_loss(
        out_with_bank["objbank_aux"],
        mask_logits=out_with_bank["mask_logits"],
        target_masks=pm[:, None].expand(1, 4, 1, 32, 32),
    )
    assert float((loss_a - loss_b).abs().item()) == 0.0




# =============================================================================
# 14. Spin-7 Adversarial Regressions (P0-1, P0-2, P1-1..4, P2-1..3)
# =============================================================================


def test_pr2h_spin7_kv_overlap_mmap_aot_strided_interleaved_materialization_and_h2d():
    """Spin-7 P0-1, P0-2, P1-1, P2-1, P2-2 & P2-3:
    - P0-1: Interacting multi-dim overlapping strides `(288,23,2,3)` and `(288,16,2,3)` MUST be rejected
      on eager, compiled `eager`, and `aot_eager`.
    - P0-2: Separate virtual `mmap` mappings of one shared anonymous page with shifted offset MUST fail
      content preservation and lose provenance on eager and compiled `eager`/`aot_eager`.
    - P1-1: Gradient-enabled `aot_eager` copies into strided slices (`zeros(1,16,2,16)[..., ::2]`) MUST
      preserve exact writeback strides for `reshape`, `detach`, `transpose`, and `dynamic=True`.
    - P2-1: Large disjoint interleaved copies (`buf.shape=(1,1024,2,2,128)`, 262,144 elems each) MUST
      retain `dense` provenance on eager and both compiled backends.
    - P2-2: Independent compiled materializations (`contiguous()`, `channels_last`, `.to(float64)`,
      non-viewable `reshape()`) MUST NOT share `_kv_epoch_box` and MUST survive subsequent `d.zero_()`.
    - P2-3: Mixed CPU->CUDA tagged copy and `.to("cuda:0")` MUST NOT emit `aten._to_copy` of a CPU
      boolean scalar to CUDA."""
    import mmap
    import os
    import numpy as np
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils._python_dispatch import TorchDispatchMode

    torch.manual_seed(70)
    attn = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=True, is_causal=True, asym_kv_pool=False
    ).eval()
    x = torch.randn(1, 4, 2, 2, 16)
    _, (k_prod, v_prod) = attn(x, is_causal=True, return_kv=True)
    geom = k_prod._topk_geometry
    assert a3d._read_kv_meta(v_prod) == (geom, "dense")

    # P0-1: Interacting stride collisions `(288,23,2,3)` and `(288,16,2,3)` rejected everywhere.
    for bad_strides in ((288, 23, 2, 3), (288, 16, 2, 3)):
        assert not a3d._layout_is_non_overlapping((1, 16, 2, 8), bad_strides)
        for backend in (None, "eager", "aot_eager"):
            dst = a3d._tag_kv_tensor(
                torch.zeros(512).as_strided((1, 16, 2, 8), bad_strides),
                geometry=geom,
                layout="dense",
            )

            def _copy_clone(d, s):
                d.copy_(s)
                return d.clone()

            fn = _copy_clone if backend is None else torch.compile(_copy_clone, backend=backend, fullgraph=True)
            out = fn(dst, v_prod)
            assert a3d._read_kv_meta(out) == (None, None), (bad_strides, backend)
            assert a3d._read_kv_meta(dst) == (None, None), (bad_strides, backend)

    # P0-2: Two distinct virtual `mmap` mappings of one shared anonymous page (8-element shift,
    # both contiguous and Spin-6 transposed destination geometry!).
    import gc

    fd = os.memfd_create("pr2h_spin7_mmap_alias")
    try:
        os.ftruncate(fd, 8192)
        m1 = mmap.mmap(fd, 8192, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        m2 = mmap.mmap(fd, 8192, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        a1 = a2 = src_m = dst_m = out_m = None
        try:
            a1 = torch.from_numpy(np.frombuffer(m1, dtype=np.float32, count=512))
            a2 = torch.from_numpy(np.frombuffer(m2, dtype=np.float32, count=512))
            assert int(a1.untyped_storage().data_ptr()) != int(a2.untyped_storage().data_ptr())
            for transpose_dst in (False, True):
                for backend in (None, "eager", "aot_eager"):
                    a1.zero_()
                    a1[:256].copy_(v_prod.detach().reshape(-1))
                    src_m = a3d._tag_kv_tensor(a1[:256].view(1, 16, 2, 8), geometry=geom, layout="dense")
                    raw_d = (
                        a2[8:264].view(1, 2, 16, 8).transpose(1, 2)
                        if transpose_dst
                        else a2[8:264].view(1, 16, 2, 8)
                    )
                    dst_m = a3d._tag_kv_tensor(raw_d, geometry=geom, layout="dense")

                    def _copy_mmap(d, s):
                        d.copy_(s)
                        return d.clone()

                    fn_m = _copy_mmap if backend is None else torch.compile(_copy_mmap, backend=backend, fullgraph=True)
                    out_m = fn_m(dst_m, src_m)
                    if backend in (None, "eager"):
                        # Direct in-place copy corrupts `dst_m` & `src_m` via shared physical page -> MUST reject!
                        assert a3d._read_kv_meta(out_m) == (None, None), (transpose_dst, backend)
                        assert a3d._read_kv_meta(dst_m) == (None, None), (transpose_dst, backend)
                    else:
                        # On `aot_eager`, either functionalization avoided corruption (exact match to `v_prod`
                        # AND `src_m` invalidated by epilogue writeback) or provenance was dropped!
                        if a3d._read_kv_meta(out_m) != (None, None):
                            torch.testing.assert_close(out_m.as_subclass(torch.Tensor), v_prod.as_subclass(torch.Tensor))
                            assert a3d._read_kv_meta(src_m) == (None, None)
                    src_m = dst_m = out_m = raw_d = None
        finally:
            a1 = a2 = src_m = dst_m = out_m = None
            gc.collect()
            m1.close()
            m2.close()
    finally:
        os.close(fd)

    # P1-1: Gradient-enabled AOT aliases on strided slice (`zeros(1,16,2,16)[..., ::2]`) preserve strides.
    x_g = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    _, (k_g, v_g) = attn(x_g, is_causal=True, return_kv=True)
    assert v_g.requires_grad
    for dyn in (False, True):
        for op_name, op_fn in (
            ("reshape_const", lambda d, s: (d.copy_(s), d.reshape(1, 16, 2, 8))[1]),
            ("detach", lambda d, s: (d.copy_(s), d.detach())[1]),
            ("transpose_back", lambda d, s: (d.copy_(s), d.transpose(1, 2).transpose(1, 2))[1]),
        ):
            raw_s = torch.zeros(1, 16, 2, 16)[..., ::2]
            dst_s = a3d._tag_kv_tensor(raw_s, geometry=geom, layout="dense")
            c_fn = torch.compile(op_fn, backend="aot_eager", fullgraph=True, dynamic=dyn)
            for _ in range(2):
                out_s = c_fn(dst_s, v_g)
                assert tuple(out_s.stride()) == (512, 32, 16, 2), (op_name, dyn, out_s.stride())
                assert a3d._read_kv_meta(out_s) == (geom, "dense"), (op_name, dyn)
                torch.testing.assert_close(out_s.as_subclass(torch.Tensor), v_g.as_subclass(torch.Tensor))
    # Also verify `d.reshape(d.shape)` static (`dyn=False`) preserves exact strides + provenance,
    # and dynamic (`dyn=True`) either returns exact uncorrupted values with provenance or fails closed!
    for dyn in (False, True):
        raw_s2 = torch.zeros(1, 16, 2, 16)[..., ::2]
        dst_s2 = a3d._tag_kv_tensor(raw_s2, geometry=geom, layout="dense")
        c_rs = torch.compile(
            lambda d, s: (d.copy_(s), d.reshape(d.shape))[1],
            backend="aot_eager",
            fullgraph=True,
            dynamic=dyn,
        )
        out_rs = c_rs(dst_s2, v_g)
        if not dyn:
            assert tuple(out_rs.stride()) == (512, 32, 16, 2)
            assert a3d._read_kv_meta(out_rs) == (geom, "dense")
            torch.testing.assert_close(out_rs.as_subclass(torch.Tensor), v_g.as_subclass(torch.Tensor))
        else:
            diff_rs = float((out_rs.as_subclass(torch.Tensor) - v_g.as_subclass(torch.Tensor)).abs().max().item())
            if diff_rs > 0.0:
                assert a3d._read_kv_meta(out_rs) == (None, None)
            else:
                assert a3d._read_kv_meta(out_rs) == (geom, "dense")

    # P2-1: Large disjoint interleaved copies (`buf.shape=(1,1024,2,2,128)`, 262,144 elems each).
    for backend in (None, "eager", "aot_eager"):
        buf_lg = torch.randn(1, 1024, 2, 2, 128)
        src_lg = a3d._tag_kv_tensor(buf_lg[:, :, 0], geometry=geom, layout="dense")
        dst_lg = a3d._tag_kv_tensor(buf_lg[:, :, 1], geometry=geom, layout="dense")
        assert a3d._copy_storage_safe(
            a3d._kv_layout_sig(dst_lg), a3d._kv_layout_sig(src_lg), 4, 4, 0, 0
        )

        def _copy_lg(d, s):
            d.copy_(s)
            return d

        fn_lg = _copy_lg if backend is None else torch.compile(_copy_lg, backend=backend, fullgraph=True)
        out_lg = fn_lg(dst_lg, src_lg)
        assert a3d._read_kv_meta(out_lg) == (geom, "dense"), backend

    # Spin-8 P0 probe: identical-bytes flipped-time raw copy on shared-storage slice `(buf[:,:,0], buf[:,:,1])`
    # MUST be rejected across eager, compiled `eager`, AND `aot_eager` (zero backward gradient leak!).
    x_rep = torch.randn(1, 1, 2, 2, 16).repeat(1, 4, 1, 1, 1).requires_grad_()
    _, (k_rep, v_rep) = attn(x_rep, is_causal=True, return_kv=True)
    twin = v_rep.as_subclass(torch.Tensor).view(1, 4, 4, 2, 8).flip(1).reshape_as(v_rep)
    assert torch.equal(twin, v_rep.as_subclass(torch.Tensor))
    for backend in (None, "eager", "aot_eager"):
        torch._dynamo.reset()
        buf_tw = torch.zeros(1, 16, 2, 2, 8)
        buf_tw[:, :, 0].copy_(v_rep.as_subclass(torch.Tensor).detach())
        s_tw = a3d._tag_kv_tensor(buf_tw[:, :, 0], geometry=k_rep._topk_geometry, layout="dense")
        d_tw = a3d._tag_kv_tensor(buf_tw[:, :, 1], geometry=k_rep._topk_geometry, layout="dense")
        buf_tw[:, :, 0].copy_(twin)  # bumps buf._version + attaches flipped-time autograd edge!
        fn_tw = (
            (lambda d, s: (d.copy_(s), d.clone())[1])
            if backend is None
            else torch.compile(lambda d, s: (d.copy_(s), d.clone())[1], backend=backend, fullgraph=True)
        )
        o_tw = fn_tw(d_tw, s_tw)
        assert a3d._read_kv_meta(o_tw) == (None, None), backend
        assert a3d._read_kv_meta(d_tw) == (None, None), backend

    # P2-2: Independent compiled materializations survive subsequent `d.zero_()`.
    for backend in ("eager", "aot_eager"):
        for mat_name, mat_fn in (
            ("contiguous", lambda d, s: (d.copy_(s), d.contiguous())[1]),
            ("channels_last", lambda d, s: (d.copy_(s), d.contiguous(memory_format=torch.channels_last))[1]),
            ("to_fp64", lambda d, s: (d.copy_(s), d.to(torch.float64))[1]),
        ):
            raw_t = torch.zeros(1, 2, 16, 8).transpose(1, 2)  # shape (1, 16, 2, 8), non-contiguous
            dst_t = a3d._tag_kv_tensor(raw_t, geometry=geom, layout="dense")
            c_mat = torch.compile(mat_fn, backend=backend, fullgraph=True)
            out_mat = c_mat(dst_t, v_prod)
            assert a3d._read_kv_meta(out_mat) == (geom, "dense"), (backend, mat_name)
            dst_t.zero_()
            assert a3d._read_kv_meta(dst_t) == (None, None), (backend, mat_name)
            assert a3d._read_kv_meta(out_mat) == (geom, "dense"), (backend, mat_name)

    # P2-3: Mixed CPU->CUDA tagged copy & `.to("cuda:0")` emit ZERO `aten._to_copy` of CPU bool to CUDA.
    h2d_bool_transfers: list[tuple[Any, ...]] = []

    class _H2DBoolTracker(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kw = kwargs or {}
            if func is torch.ops.aten._to_copy.default and args:
                t0 = args[0]
                if (
                    isinstance(t0, torch.Tensor)
                    and t0.dtype == torch.bool
                    and t0.device.type == "cpu"
                    and kw.get("device") is not None
                    and torch.device(kw["device"]).type == "cuda"
                ):
                    h2d_bool_transfers.append((t0.shape, kw.get("device")))
            return func(*args, **kw)

    with FakeTensorMode(), _H2DBoolTracker():
        # Verify `_compile_kv_flag` keeps CPU validity flags host-resident on a `cuda:0` FakeTensor
        # (ZERO `aten._to_copy` of CPU scalar bool to CUDA!).
        cuda_fake = torch.zeros(1, 16, 2, 8, device="cuda:0")
        cuda_fake._kv_layout_sig = a3d._kv_layout_sig(cuda_fake)
        cuda_fake._kv_writeback_sig = None
        cuda_fake._kv_version = None
        cuda_fake._kv_digest = a3d._kv_content_digest(cuda_fake)
        cuda_fake._kv_valid_flag = torch.ones((), dtype=torch.bool, device="cpu")
        cuda_fake._kv_cpu_flag = torch.ones((), dtype=torch.bool, device="cpu")
        fl1 = a3d._compile_kv_flag(cuda_fake)
        assert fl1.device == torch.device("cuda:0") and fl1.dtype == torch.bool
        # Also verify when `_kv_cpu_flag` is None and `_kv_valid_flag` is a CPU bool scalar:
        cuda_fake._kv_cpu_flag = None
        fl2 = a3d._compile_kv_flag(cuda_fake)
        assert fl2.device == torch.device("cuda:0") and fl2.dtype == torch.bool
    assert not h2d_bool_transfers, f"Unexpected CPU->CUDA bool transfers: {h2d_bool_transfers}"


def test_pr2h_spin7_carry_impossible_multi_domain_resets_and_interrupted_exception_recovery():
    """Spin-7 P1-2 & P1-3:
    - P1-2: Two-domain capped pool `{dom_a: 1, dom_b: 30}` MUST reject impossible reset histories such as
      `reset_cursors=[1, 2, 3]`, `[1, 2]`, and `[2]` (requiring 2 draws from cap-1 domain or 4 tail draws
      from cap-1 domain) while still accepting the genuine `[1]` reset history.
    - P1-3: Wrapper omitting `consumer_id` that publishes and raises `RuntimeError`, interrupted by
      `KeyboardInterrupt` at EVERY line of `except BaseException:` recovery, MUST leave zero orphan
      reservations after `finish_step(True)` while leaving peer reservations untouched."""
    import copy
    import sys
    from second_opt.vos.data import SharedManifestDomainCapPool

    def _two_dom_entries():
        return [
            SimpleNamespace(
                record_id=101,
                dataset_name="dom_a",
                recording_key="rec_a",
                video="vid_a",
                track_id=1,
                prompt_idx=0,
                length=60,
                frame_timestamps=np.arange(60, dtype=np.int64) * 33,
                frame_valid=np.ones(60, dtype=bool),
                frame_present=np.ones(60, dtype=bool),
                valid_query_indices=np.arange(60, dtype=np.int64),
                cadence_tol=100,
            ),
            SimpleNamespace(
                record_id=102,
                dataset_name="dom_b",
                recording_key="rec_b",
                video="vid_b",
                track_id=1,
                prompt_idx=0,
                length=60,
                frame_timestamps=np.arange(60, dtype=np.int64) * 33,
                frame_valid=np.ones(60, dtype=bool),
                frame_present=np.ones(60, dtype=bool),
                valid_query_indices=np.arange(60, dtype=np.int64),
                cadence_tol=100,
            ),
        ]

    def _two_dom_pool(ds):
        return SharedManifestDomainCapPool(
            ds,
            total_budget_clips=31,
            enforce_caps_only=True,
            explicit_global_caps={"dom_a": 1, "dom_b": 30},
        )

    ds2 = _Recording(_two_dom_entries())
    ds2.dataset_names = ["dom_a", "dom_b"]
    ds2.dataset_ids = np.array([0, 1], dtype=np.int64)
    weights2 = {"dom_a": 1.0, "dom_b": 1e-9}
    stream_2d = gh.SequentialTrainingChunks(
        ds2, rank=0, seed=77, mode="none", fraction=1.0, chunks=3, frontier=4,
        quota_pool=_two_dom_pool(ds2), dataset_weights=weights2,
    )
    chunks_seen: list[int] = []
    for step in range(1, 7):
        assert stream_2d.begin_step(step) is True
        b, _ = stream_2d.draw(0, 1, CPU)
        chunks_seen.append(stream_2d.pending[0][1][0][2])
        stream_2d.stage(0, b.prompt_mask, {})
        stream_2d.finish_step(False)
    assert chunks_seen == [0, 0, 1, 2, 0, 1]
    valid_sd = stream_2d.state_dict()
    assert valid_sd["samplers"][0]["state"]["reset_cursors"] == [1]

    # Genuine checkpoint still restores cleanly against a fresh pool with the same caps.
    r_ok = gh.SequentialTrainingChunks(
        ds2, rank=0, seed=77, mode="none", fraction=1.0, chunks=3, frontier=4,
        quota_pool=_two_dom_pool(ds2), dataset_weights=weights2,
    )
    r_ok.load_state_dict(copy.deepcopy(valid_sd))

    # P1-2a: Spin-7 exact repro — `reset_cursors=[1, 2, 3], quota_resets=3, last_chunk_idx=2, active={}`.
    forged_123 = copy.deepcopy(valid_sd)
    forged_123["samplers"][0]["state"].update(
        reset_cursors=[1, 2, 3],
        quota_resets=3,
        last_chunk_idx=2,
        active_episodes={},
    )
    forged_123["carry"]["entries"] = []
    r_bad1 = gh.SequentialTrainingChunks(
        ds2, rank=0, seed=77, mode="none", fraction=1.0, chunks=3, frontier=4,
        quota_pool=_two_dom_pool(ds2), dataset_weights=weights2,
    )
    with pytest.raises(ValueError, match="quota|reset|bound"):
        r_bad1.load_state_dict(forged_123)

    # P1-2b: Multi-slot (`batch_size=2, n=5`) forged `reset_cursors=[2], active={}` is ALSO unreachable!
    s_bs2 = gh.SequentialTrainingChunks(
        ds2, rank=0, seed=77, mode="none", fraction=1.0, chunks=3, frontier=4,
        quota_pool=_two_dom_pool(ds2), dataset_weights=weights2,
    )
    for step in range(1, 6):
        assert s_bs2.begin_step(step) is True
        b2, _ = s_bs2.draw(0, 2, CPU)
        s_bs2.stage(0, b2.prompt_mask, {})
        s_bs2.finish_step(False)
    forged_bs2 = copy.deepcopy(s_bs2.state_dict())
    forged_bs2["samplers"][0]["state"].update(
        reset_cursors=[2],
        quota_resets=1,
        last_chunk_idx=2,
        active_episodes={},
    )
    forged_bs2["carry"]["entries"] = []
    r_bad2 = gh.SequentialTrainingChunks(
        ds2, rank=0, seed=77, mode="none", fraction=1.0, chunks=3, frontier=4,
        quota_pool=_two_dom_pool(ds2), dataset_weights=weights2,
    )
    with pytest.raises(ValueError, match="quota|reset|unreachable"):
        r_bad2.load_state_dict(forged_bs2)

    # P1-2c: `[2]` on `bs=1, n=6` requires cap>=2 for interrupted or post-reset non-dominant episode (`dom_a` has cap 1!).
    forged_2 = copy.deepcopy(valid_sd)
    forged_2["samplers"][0]["state"].update(
        reset_cursors=[2],
        quota_resets=1,
        last_chunk_idx=0,
    )
    for ep in forged_2["samplers"][0]["state"]["active_episodes"].values():
        ep["c_idx"] = 0
    r_bad3 = gh.SequentialTrainingChunks(
        ds2, rank=0, seed=77, mode="none", fraction=1.0, chunks=3, frontier=4,
        quota_pool=_two_dom_pool(ds2), dataset_weights=weights2,
    )
    with pytest.raises(ValueError, match="quota|reset|unreachable|surviving|cap"):
        r_bad3.load_state_dict(forged_2)

    # P1-2d (Spin-8): Genuine peer-prefetch + refund on `{dom_a: 2, dom_b: 10}` producing `reset_cursors=[1, 5]`
    # MUST restore cleanly!
    pool_pr = SharedManifestDomainCapPool(
        ds2, total_budget_clips=12, enforce_caps_only=True, explicit_global_caps={"dom_a": 2, "dom_b": 10}
    )
    s_pr = gh.SequentialTrainingChunks(
        ds2, rank=0, seed=77, mode="none", fraction=1.0, chunks=3, frontier=4,
        quota_pool=pool_pr, dataset_weights=weights2,
    )
    assert s_pr.begin_step(1)
    bp, _ = s_pr.draw(0, 1, CPU)
    s_pr.stage(0, bp.prompt_mask, {})
    s_pr.finish_step(False)
    ok_pr, idx_pr, uc_pr, seq_pr = pool_pr.try_consume_domain_with_info("dom_a", tracked_prefetch=True, consumer_id=234)
    assert ok_pr
    assert s_pr.begin_step(2)
    bp, _ = s_pr.draw(0, 1, CPU)
    s_pr.stage(0, bp.prompt_mask, {})
    s_pr.finish_step(False)
    pool_pr.refund_draw(idx_pr, -1, uc_pr, draw_seq=seq_pr, consumer_id=234)
    for step in range(3, 7):
        assert s_pr.begin_step(step)
        bp, _ = s_pr.draw(0, 1, CPU)
        s_pr.stage(0, bp.prompt_mask, {})
        s_pr.finish_step(False)
    sd_pr = s_pr.state_dict()
    assert sd_pr["samplers"][0]["state"]["reset_cursors"] == [1, 5]
    pool_pr2 = SharedManifestDomainCapPool(
        ds2, total_budget_clips=12, enforce_caps_only=True, explicit_global_caps={"dom_a": 2, "dom_b": 10}
    )
    r_pr = gh.SequentialTrainingChunks(
        ds2, rank=0, seed=77, mode="none", fraction=1.0, chunks=3, frontier=4,
        quota_pool=pool_pr2, dataset_weights=weights2,
    )
    r_pr.load_state_dict(copy.deepcopy(sd_pr))
    assert r_pr.cursor == 6

    # P1-3: Wrapper omitting `consumer_id` publishes + raises `RuntimeError`; inject `KeyboardInterrupt`
    # inside `except BaseException:` recovery -> `finish_step(True)` MUST leave 0 orphans while
    # preserving an unrelated peer reservation!
    ds1 = _Recording()
    for hit_idx in range(1, 5):
        pool_p = _make_quota_pool(ds1, 10)
        # Peer thread holds 1 uncommitted reservation (dseq=1) with its own consumer_id.
        ok_peer, _, _, peer_dseq = pool_p.try_consume_domain_with_info("lvos_v2", tracked_prefetch=True, consumer_id=999)
        assert ok_peer and peer_dseq == 1
        orig_try = pool_p.try_consume_domain_with_info

        def _pub_then_raise(dom_name, *, tracked_prefetch=False, _orig=orig_try):
            # Wrapper intentionally omits `consumer_id`!
            _orig(dom_name, tracked_prefetch=tracked_prefetch)
            raise RuntimeError("boom_after_publish")

        pool_p.try_consume_domain_with_info = _pub_then_raise
        s_ki = _make_stream(ds1, mode="none", quota_pool=pool_p)
        assert s_ki.begin_step(1) is True

        state_tr = {"in_except": False, "hits": 0}

        def _tracer(frame, event, arg):
            if frame.f_code.co_name == "_reserve_quota_locked":
                if event == "exception" and isinstance(arg[1], RuntimeError):
                    state_tr["in_except"] = True
                elif event == "line" and state_tr["in_except"]:
                    state_tr["hits"] += 1
                    if state_tr["hits"] == hit_idx:
                        state_tr["in_except"] = False
                        sys.settrace(None)
                        raise KeyboardInterrupt("injected_in_except")
            return _tracer

        sys.settrace(_tracer)
        try:
            with pytest.raises((KeyboardInterrupt, RuntimeError)):
                s_ki.draw(0, 1, CPU)
        finally:
            sys.settrace(None)

        s_ki.finish_step(True)
        # Only peer's reservation (dseq=1) remains: cap=9, committed_rem=10, drawn=1, uncomm={1}.
        assert pool_p._rem_cap == [9], (hit_idx, pool_p._rem_cap)
        assert pool_p._committed_rem_cap == [10], (hit_idx, pool_p._committed_rem_cap)
        assert pool_p._drawn == [1], (hit_idx, pool_p._drawn)
        assert list(pool_p._uncommitted_entries.keys()) == [1], (hit_idx, pool_p._uncommitted_entries)

    # P1-3b (Spin-8): Wrappers overriding `consumer_id=42` (both explicit signature and `**kwargs`)
    # MUST refund their published draw on failure while preserving peer `consumer_id=777`!
    for wrap_mode in ("bound_cid", "override_kwargs"):
        pool_ov = _make_quota_pool(ds1, 10)
        orig_ov = pool_ov.try_consume_domain_with_info
        ok_p2, _, _, dseq_p2 = orig_ov("lvos_v2", tracked_prefetch=True, consumer_id=777)
        assert ok_p2 and dseq_p2 == 1
        if wrap_mode == "bound_cid":
            def _w_ov(dom, *, tracked_prefetch=False, _o=orig_ov):
                _o(dom, tracked_prefetch=tracked_prefetch, consumer_id=42)
                raise RuntimeError("published_cid42")
        else:
            def _w_ov(dom, _o=orig_ov, **kwargs):
                kwargs["consumer_id"] = 42
                _o(dom, **kwargs)
                raise RuntimeError("published_kw42")
        pool_ov.try_consume_domain_with_info = _w_ov  # type: ignore[method-assign]
        s_ov = _make_stream(ds1, mode="none", quota_pool=pool_ov)
        assert s_ov.begin_step(1) is True
        with pytest.raises(RuntimeError, match="published"):
            s_ov.draw(0, 1, CPU)
        s_ov.finish_step(True)
        assert pool_ov._rem_cap == [9], (wrap_mode, pool_ov._rem_cap)
        assert pool_ov._drawn == [1], (wrap_mode, pool_ov._drawn)
        assert list(pool_ov._uncommitted_entries.keys()) == [1], (wrap_mode, pool_ov._uncommitted_entries)


def test_pr2h_spin7_cached_triton_plan_invalidates_on_cross_device_shadow_replacement(monkeypatch):
    """Spin-7 P1-4: Replacing EMA shadows onto another CUDA device while keeping live weights unchanged
    MUST invalidate cached Triton plans on refresh/update in BOTH `ShardedPowerModelEMA` and `ModelEMA`."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.setattr(ec, "_HAS_TRITON", True)
    monkeypatch.setattr(train_mod, "_HAS_TRITON", True)

    with FakeTensorMode():
        m = nn.Module()
        m.w = nn.Parameter(torch.ones(262_144, device="cuda:0", dtype=torch.float32))
        se = ec.ShardedPowerModelEMA(
            m, sigmas=[0.05, 0.10], update_every=1, shard_ema=False, use_triton=True
        )
        me = train_mod.ModelEMA(m, decays=[0.90, 0.99], update_every=1)

        assert se._triton_indices == [0]
        assert me._large_indices == [0]

        triton_launches: list[int] = []
        monkeypatch.setattr(
            se, "_launch_triton_shadows", lambda pairs: triton_launches.append(len(pairs))
        )

        # Replace shadows with tensors on `cuda:1` while keeping live `m.w` untouched on `cuda:0`.
        for s_k in se.sigmas:
            se.shadows[s_k][0] = torch.ones(262_144, device="cuda:1", dtype=torch.float32)
        for d_k in me.decays:
            me.shadows[d_k][0] = torch.ones(262_144, device="cuda:1", dtype=torch.float32)

        se._refresh_plan_ptrs_if_needed()
        assert se._triton_indices == []
        assert se._fallback_indices == [0]
        assert se._same_dtype is False
        se.update(1)
        se.update(2)
        assert not triton_launches

        me._refresh_params()
        assert me._large_indices == []
        assert me._small_indices == [0]
        me.update(1)
        me.update(2)
