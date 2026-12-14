"""PR-2I Group B unit tests (`src/second_opt/`).

Covers:
  - I-01: Hardened cleanroom validator (expanded denylist, zero false positives, depth 16,
          soup_checkpoints enforcement, manifest SHA-256 verification).
  - I-03: `_unit_margin` & `RevisedTBank1MidBranch` NaN-safe pre-masking (zero NaN grads).
  - I-07: `writer_aux_only` vs `A1b` (`pos_bank`) Step-0 bit-identical RNG parity.
  - I-08: Strict 2D finite `supervise_frame_mask` validation & fractional Q4 weight parity.
  - I-09: Pooled causal mask shape guard raises `ValueError` instead of silent skip.
  - Spin-9 P1-5 & I-10: Triton fused-EMA exact shape check + zero FakeTensor `data_ptr()` warnings.
  - I-13: Overflow/underflow-safe `normalize_weights` in `model_soup.py`.
  - I-14: `causal_flag`-gated non-causal KV-digest fast-path (0 digest calls under
          `torch.inference_mode()` with `is_causal=False`, full tamper rejection under `is_causal=True`).
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from second_opt import train as train_mod
from second_opt.vos import (
    attention_3d as a3d,
    data as vdata,
    ema_clip as ec,
    model_soup as ms,
    object_bank_v1 as ob,
    self_kd as skd,
    train_vos as tv,
)


# =============================================================================
# I-01: Hardened Cleanroom Validator & Manifest SHA-256
# =============================================================================


def test_pr2i_i01_cleanroom_denylist_false_positives_depth16_and_soup(tmp_path: Path) -> None:
    # 1. Every newly expanded forbidden token MUST be rejected (both in paths & metadata).
    forbidden_samples = [
        "/weights/xmem_base.pt",
        "/weights/xmem2_teacher.pt",
        "/weights/cutie_large.pt",
        "/weights/dino_vitb14.pt",
        "/weights/dinov2_giant.pt",
        "/weights/sam_vit_h.pt",
        "/weights/sam1_teacher.pt",
        "/weights/vlm_pseudo.pt",
        "/weights/open_clip_vit_l.pt",
        "/weights/clip_teacher.pt",
        "/data/pillar_b_example.json",
        "/data/eval_only_holdout.json",
        "/data/sav_val_manifest.json",
        "/data/sav_test_manifest.json",
        "/data/sav_auto_pseudo.json",
    ]
    for bad in forbidden_samples:
        with pytest.raises(ValueError, match="Cleanroom Tier-1 Zero-SAM violation"):
            skd.validate_cleanroom_source(bad, None, context="unit_test")
        with pytest.raises(ValueError, match="Cleanroom Tier-1 Zero-SAM violation"):
            skd.validate_cleanroom_teacher_source("/clean/innocent.pt", {"meta": {"src": bad}})

    # 2. Valid cleanroom substrings & Walnut identifiers MUST NEVER false-positive!
    valid_samples = [
        "/runs/sample_example_timestamp_sav_train_v361_v371_autolabel/checkpoint.pt",
        "/runs/zero_sam_soup7_eval_sam2long_sav_manual_sav_long/checkpoint.pt",
        "/runs/zero-sam_pillar_c_3d_dinosaur_grad_clip_ema_clip_zclip/checkpoint.pt",
        "/runs/clip_id_clip_len_clip_t_clip_h_clip_w_clip_norm_gmoe_bias_clip/checkpoint.pt",
    ]
    valid_meta = {
        "dataset_version": "v17_native1024_v371_hd3d",
        "model_config": {
            "use_convex_upsample": True,
            "use_cutie_drm": False,
            "gmoe_bias_clip": 2.0,
        },
        "args": {
            "grad_clip": 1.0,
            "eval_sam2long": True,
            "train_manifest": "/data/train_manifest_v17_t16_native1024_v371_hd3d.json",
            "datasets": ["sav_train", "sav_long", "mosev2", "lvos_v2", "pillar_c_3d", "ustar_3d"],
            "notes": "sample example timestamp autolabel zero_sam",
        },
    }
    for good in valid_samples:
        skd.validate_cleanroom_source(good, valid_meta, context="unit_test")

    # 3. Multi-generation soup lineage recursion depth raised from 6 -> 16!
    deep_meta: dict = {"leaf": "/weights/xmem_hidden.pt"}
    for lvl in range(12):  # depth 12 (> old limit 6, <= new limit 16)
        deep_meta = {f"gen_{lvl}": deep_meta}
    with pytest.raises(ValueError, match="Cleanroom Tier-1 Zero-SAM violation"):
        skd.validate_cleanroom_teacher_source("/clean/soup12.pt", deep_meta)

    # 4. `soup_checkpoints` enforces cleanroom validation on donor paths & metadata.
    clean_p = tmp_path / "clean_donor.pt"
    bad_meta_p = tmp_path / "innocent_name.pt"
    sd = {"w": torch.ones(2, 2)}
    torch.save({"model_preset": "x", "model_config": {}, "ema_state_dict": sd}, clean_p)
    torch.save(
        {
            "model_preset": "x",
            "model_config": {},
            "soup_meta": {"sources": ["/weights/dino_vit.pt"]},
            "ema_state_dict": sd,
        },
        bad_meta_p,
    )
    with pytest.raises(ValueError, match="Cleanroom Tier-1 Zero-SAM violation"):
        ms.soup_checkpoints([clean_p, bad_meta_p], which="ema")


def test_pr2i_i01_manifest_sha256_sidecar_enforcement(tmp_path: Path) -> None:
    man = tmp_path / "train_manifest_v371.json"
    man.write_text(json.dumps({"version": "v371", "T": 8, "H": 32, "W": 32, "shards": []}))
    good_sha = hashlib.sha256(man.read_bytes()).hexdigest()

    # No sidecar -> computes & returns SHA cleanly.
    assert vdata.verify_manifest_sha256(man) == good_sha

    # Matching `.json.sha256` sidecar -> passes.
    alt_sidecar = Path(f"{man}.sha256")
    alt_sidecar.write_text(f"{good_sha}  {man.name}\n")
    assert vdata.verify_manifest_sha256(man) == good_sha

    # Tampered `.json.sha256` sidecar -> raises RuntimeError!
    alt_sidecar.write_text("0" * 64 + f"  {man.name}\n")
    with pytest.raises(RuntimeError, match="Manifest SHA-256 mismatch"):
        vdata.verify_manifest_sha256(man)
    alt_sidecar.unlink()

    # Primary `.sha256` sidecar tamper -> rejected by `_open_quarantined_aux_vos_dataset`!
    sidecar = man.with_suffix(".sha256")
    sidecar.write_text("f" * 64 + f"  {man.name}\n")
    with pytest.raises(RuntimeError, match="Manifest SHA-256 mismatch"):
        tv._open_quarantined_aux_vos_dataset(man, flag_name="--t16-manifest")


# =============================================================================
# I-03: `_unit_margin` & `RevisedTBank1MidBranch` NaN-Safe Pre-Masking
# =============================================================================


def test_pr2i_i03_unit_margin_and_mid_branch_nan_safe_gradients() -> None:
    # 1. Exact Astra CPU reproducer on `_unit_margin` (pos + neg + neg_weights).
    z = torch.tensor([[[0.3, 0.4]]], requires_grad=True)
    p = torch.tensor([[[1.0, 0.0], [float("nan"), 0.4]]], requires_grad=True)
    pv = torch.tensor([[True, False]])
    n = torch.tensor([[[0.0, 1.0], [float("nan"), float("nan")]]], requires_grad=True)
    nv = torch.tensor([[True, False]])
    nw = torch.tensor([[0.5, float("nan")]])

    s_pos, s_neg, margin = ob._unit_margin(z, p, pv, n, nv, nw, tau=1.0)
    assert torch.isfinite(s_pos).all() and torch.isfinite(s_neg).all() and torch.isfinite(margin).all()
    margin.sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert p.grad is not None and torch.isfinite(p.grad).all() and torch.equal(p.grad[:, 1], torch.zeros(1, 2))
    assert n.grad is not None and torch.isfinite(n.grad).all() and torch.equal(n.grad[:, 1], torch.zeros(1, 2))

    # 2. `compute_finite_spherical_margin` with NaN in invalid prototype slots.
    z2 = torch.tensor([[[0.3, 0.4]]], requires_grad=True)
    p2 = torch.tensor([[[1.0, 0.0], [float("nan"), 0.4]]], requires_grad=True)
    _, _, m2 = ob.compute_finite_spherical_margin(z2, p2, pv, tau=2.0)
    m2.sum().backward()
    assert torch.isfinite(z2.grad).all() and torch.isfinite(p2.grad).all()

    # 3. Full `RevisedTBank1MidBranch` (standard & cosine attention) with poisoned invalid slots.
    for cosine_attn in (False, True):
        torch.manual_seed(17)
        branch = ob.RevisedTBank1MidBranch(
            d_in=16, d_bank=16, num_parts=2, mode="pos_drm_presence", objbank_cosine_attn=cosine_attn
        )
        with torch.no_grad():
            branch.w_out.weight.normal_(std=0.05)
        st = ob.make_empty_object_bank_state(1, d_bank=16, num_parts=2, mode="pos_drm_presence", initialized=True)
        st.prompt_valid.fill_(True)
        st.prompt_proto[..., 0] = 1.0
        st.recent_valid[0, 0] = True
        st.recent_protos[0, 0, 0] = 1.0
        st.recent_protos[0, 1] = float("nan")  # invalid slot poisoned!
        st.prov_neg_protos[0, 0] = float("nan")  # invalid provisional negative poisoned!
        st.drm_protos[0, 0] = float("nan")  # invalid DRM negative poisoned!
        st.drm_strength[0, 0] = float("nan")

        x = torch.randn(1, 3, 2, 2, 16, requires_grad=True)
        pm = torch.ones(1, 1, 32, 32)
        out = branch(x, pm, bank_state=st)
        assert torch.isfinite(out["delta_x_bk"]).all()
        out["delta_x_bk"].pow(2).sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert branch.encoder_proj.weight.grad is not None and torch.isfinite(branch.encoder_proj.weight.grad).all()
        assert branch.role_neg.grad is not None and torch.isfinite(branch.role_neg.grad).all()


# =============================================================================
# I-07: `writer_aux_only` vs `A1b` (`pos_bank`) Step-0 RNG Parity
# =============================================================================


def test_pr2i_i07_writer_aux_only_step0_bit_identical_rng_parity() -> None:
    torch.manual_seed(999)
    rng_before = torch.get_rng_state()
    a1b = ob.RevisedTBank1MidBranch(d_in=32, d_bank=16, num_parts=4, mode="pos_bank", init_seed=2026)
    rng_after_a1b = torch.get_rng_state()
    wonly = ob.RevisedTBank1MidBranch(d_in=32, d_bank=16, num_parts=4, mode="writer_aux_only", init_seed=2026)
    rng_after_wonly = torch.get_rng_state()

    # Global CPU RNG state MUST be 100% untouched by both builders.
    assert torch.equal(rng_before, rng_after_a1b)
    assert torch.equal(rng_before, rng_after_wonly)

    # Every shared parameter tensor MUST be bit-identical at Step 0!
    shared_names = (
        "encoder_proj.weight",
        "part_seed_queries",
        "part_assign_temp",
        "writer_proj.weight",
        "admission_fc1.weight",
        "admission_fc1.bias",
        "admission_fc2.weight",
        "admission_fc2.bias",
    )
    a1b_sd = dict(a1b.named_parameters())
    wonly_sd = dict(wonly.named_parameters())
    for name in shared_names:
        assert torch.equal(a1b_sd[name], wonly_sd[name]), f"Step-0 init mismatch on {name}"


# =============================================================================
# I-08: Strict `supervise_frame_mask` Validation & Q4 Weight Semantics
# =============================================================================


def test_pr2i_i08_supervise_frame_mask_validation_and_fractional_weights() -> None:
    B, T, K, H, W, Hp, Wp, D = 1, 3, 1, 8, 8, 2, 2, 4
    torch.manual_seed(42)
    mask_logits = torch.randn(B, T, K, H, W)
    target_masks = torch.zeros(B, T, K, H, W)
    target_masks[:, :, :, :4, :4] = 1.0
    # Construct distinct per-frame admission logits so frame 2 has much larger error than frame 1.
    admit_logit = torch.tensor([[-2.0, 2.0, -5.0]], requires_grad=True)
    aux = {"mid": {"admit_logit": admit_logit}}

    # 1. NaN in supervise_frame_mask MUST raise ValueError (never silently cast bool(NaN)==True!).
    with pytest.raises(ValueError, match="finite"):
        ob.compute_objbank_writer_aux_loss(
            aux,
            mask_logits=mask_logits,
            target_masks=target_masks,
            supervise_frame_mask=torch.tensor([[0.0, 1.0, float("nan")]]),
            sync_ddp_denoms=False,
        )

    # 2. Negative weights MUST raise ValueError.
    with pytest.raises(ValueError, match="non-negative"):
        ob.compute_objbank_writer_aux_loss(
            aux,
            mask_logits=mask_logits,
            target_masks=target_masks,
            supervise_frame_mask=torch.tensor([[0.0, 1.0, -0.5]]),
            sync_ddp_denoms=False,
        )

    # 3. Non-2D rank-3 `[B, T, 1]` broadcast hazard MUST raise ValueError!
    with pytest.raises(ValueError, match="2D"):
        ob.compute_objbank_writer_aux_loss(
            aux,
            mask_logits=mask_logits,
            target_masks=target_masks,
            supervise_frame_mask=torch.ones(B, T, 1, dtype=torch.bool),
            sync_ddp_denoms=False,
        )

    # 4. Non-2D `valid_frame_mask` MUST raise ValueError!
    with pytest.raises(ValueError, match="2D"):
        ob.compute_objbank_writer_aux_loss(
            aux,
            mask_logits=mask_logits,
            target_masks=target_masks,
            valid_frame_mask=torch.ones(B, T, 1, dtype=torch.bool),
            sync_ddp_denoms=False,
        )

    # 5. Fractional float weights `[0.0, 1.0, 0.25]` match weighted numerator/denominator Q4 semantics!
    _, m_f1 = ob.compute_objbank_writer_aux_loss(
        aux,
        mask_logits=mask_logits,
        target_masks=target_masks,
        supervise_frame_mask=torch.tensor([[0.0, 1.0, 0.0]]),
        sync_ddp_denoms=False,
    )
    _, m_f2 = ob.compute_objbank_writer_aux_loss(
        aux,
        mask_logits=mask_logits,
        target_masks=target_masks,
        supervise_frame_mask=torch.tensor([[0.0, 0.0, 1.0]]),
        sync_ddp_denoms=False,
    )
    _, m_frac = ob.compute_objbank_writer_aux_loss(
        aux,
        mask_logits=mask_logits,
        target_masks=target_masks,
        supervise_frame_mask=torch.tensor([[0.0, 1.0, 0.25]]),
        sync_ddp_denoms=False,
    )
    expected_adm = (1.0 * float(m_f1["loss_admission"]) + 0.25 * float(m_f2["loss_admission"])) / 1.25
    assert float(m_frac["loss_admission"]) == pytest.approx(expected_adm, rel=1e-5, abs=1e-6)
    # Canonical boolean `[B, T]` mask also passes cleanly.
    tot_b, m_b = ob.compute_objbank_writer_aux_loss(
        aux,
        mask_logits=mask_logits,
        target_masks=target_masks,
        supervise_frame_mask=torch.tensor([[False, True, True]]),
        sync_ddp_denoms=False,
    )
    assert torch.isfinite(tot_b) and float(m_b["loss_admission"]) >= 0.0


# =============================================================================
# I-09: Pooled Causal Mask Shape Guard
# =============================================================================


def test_pr2i_i09_pooled_causal_mask_shape_mismatch_raises() -> None:
    torch.manual_seed(5)
    attn = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=False, is_causal=True, asym_kv_pool=True, asym_kv_stride=2
    ).eval()
    B, T, H, W = 1, 2, 2, 2
    L = T * H * W  # 8
    # Canonical pooled L_kv = H*W + (T-1)*(H//2)*(W//2) = 4 + 1 = 5
    q = torch.zeros(B, L, 16)
    k_ok = torch.zeros(B, 5, 16)
    v_ok = torch.zeros(B, 5, 16)
    v_ok[:, -1] = 1.0
    out_ok = attn._forward_from_qkv(
        q, k_ok, v_ok, B=B, L=L, thw=(T, H, W), is_5d=False, is_causal=True, attn_mask=torch.ones(L, 5, dtype=torch.bool)
    )
    # First frame tokens cannot attend to t=1 pooled key (value 1.0) -> exact 0 after causal restriction!
    assert torch.allclose(out_ok[:, :4], torch.zeros_like(out_ok[:, :4]))

    # Malformed pooled L_kv = 6 with permissive explicit mask MUST raise ValueError (never silently skip!).
    k_bad = torch.zeros(B, 6, 16)
    v_bad = torch.zeros(B, 6, 16)
    v_bad[:, -1] = 1.0
    with pytest.raises(ValueError, match="Pooled causal KV length 6 disagrees with expected 5"):
        attn._forward_from_qkv(
            q,
            k_bad,
            v_bad,
            B=B,
            L=L,
            thw=(T, H, W),
            is_5d=False,
            is_causal=True,
            attn_mask=torch.ones(L, 6, dtype=torch.bool),
        )


# =============================================================================
# Spin-9 P1-5 & I-10: Triton Fused-EMA Exact Shape Check + FakeTensor Safe Ptr
# =============================================================================


def test_pr2i_spin9_p1_5_and_i10_triton_ema_shape_guard_and_zero_faketensor_warnings(monkeypatch) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.setattr(ec, "_HAS_TRITON", True)
    monkeypatch.setattr(train_mod, "_HAS_TRITON", True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with FakeTensorMode():
            m = nn.Module()
            m.w = nn.Parameter(torch.ones(262_144, device="cuda:0", dtype=torch.float32))
            se = ec.ShardedPowerModelEMA(m, sigmas=[0.05, 0.10], update_every=1, shard_ema=False, use_triton=True)
            me = train_mod.ModelEMA(m, decays=[0.90, 0.99], update_every=1)
            assert se._triton_indices == [0]
            assert me._large_indices == [0]
            se._refresh_plan_ptrs_if_needed()
            me._refresh_params()

            # Spin-9 P1-5 repro: replace contiguous shadow of length 262,144 with undersized 131,072 (same stride (1,)).
            se.shadows[0.05][0] = torch.ones(131_072, device="cuda:0", dtype=torch.float32)
            with pytest.raises(ValueError, match="shape mismatch"):
                se._refresh_plan_ptrs_if_needed()
            assert se._triton_indices == []

            me.shadows[0.90][0] = torch.ones(131_072, device="cuda:0", dtype=torch.float32)
            with pytest.raises(ValueError, match="shape mismatch"):
                me._refresh_params()
            assert me._large_indices == []

    fake_ptr_warns = [w for w in caught if "data pointer of FakeTensor" in str(w.message)]
    assert fake_ptr_warns == [], f"Unexpected FakeTensor data_ptr warnings: {fake_ptr_warns}"


# =============================================================================
# I-13: Overflow-Safe Soup Weight Normalization
# =============================================================================


def test_pr2i_i13_overflow_safe_soup_normalize_weights() -> None:
    assert ms.normalize_weights([1e308, 1e308], 2) == pytest.approx([0.5, 0.5])
    assert ms.normalize_weights([0.5e308, 1.5e308], 2) == pytest.approx([0.25, 0.75])
    assert ms.normalize_weights([1e-320, 1e-320], 2) == pytest.approx([0.5, 0.5])
    with pytest.raises(ValueError, match="all be zero"):
        ms.normalize_weights([0.0, 0.0], 2)


# =============================================================================
# I-14: `causal_flag`-Gated Non-Causal KV-Digest Fast-Path
# =============================================================================


def test_pr2i_i14_noncausal_inference_zero_digests_and_causal_tamper_rejected(monkeypatch) -> None:
    torch.manual_seed(123)
    attn_prod = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=True, is_causal=False, asym_kv_pool=False
    ).eval()
    attn_cons = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=True, is_causal=False, asym_kv_pool=False
    ).eval()
    attn_topk_cons = a3d.FlashAttention3D(
        16,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        use_3d_rope=True,
        is_causal=False,
        asym_kv_pool=True,
        asym_kv_stride=2,
        asym_kv_min_hw=2,
        asym_kv_topk_k=2,
    ).eval()

    x = torch.randn(1, 3, 2, 2, 16)
    sal = x[..., 0]

    # Reference outputs in grad-enabled mode (no inference_mode)
    with torch.no_grad():
        ref_y1, (_, ref_v0) = attn_prod(x, is_causal=False, return_kv=True)
        ref_y2 = attn_cons(x, is_causal=False, v0_resid=ref_v0, v_resid_lambda=0.5)
        ref_y3 = attn_topk_cons(x, is_causal=False, salience_map=sal, v0_resid=ref_v0, v_resid_lambda=0.5)

    counts = {"inf": 0, "chk": 0, "content": 0}
    orig_inf = a3d._inference_tensor_digest
    orig_chk = a3d._kv_digest_for_check
    orig_content = a3d._kv_content_digest

    def _cnt_inf(t):
        counts["inf"] += 1
        return orig_inf(t)

    def _cnt_chk(t):
        counts["chk"] += 1
        return orig_chk(t)

    def _cnt_content(t):
        counts["content"] += 1
        return orig_content(t)

    monkeypatch.setattr(a3d, "_inference_tensor_digest", _cnt_inf)
    monkeypatch.setattr(a3d, "_kv_digest_for_check", _cnt_chk)
    monkeypatch.setattr(a3d, "_kv_content_digest", _cnt_content)

    # (a) Non-causal inference_mode: ZERO digest calls + bit-exact numerical match!
    with torch.inference_mode():
        y1, (k0, v0) = attn_prod(x, is_causal=False, return_kv=True)
        y2 = attn_cons(x, is_causal=False, v0_resid=v0, v_resid_lambda=0.5)
        y3 = attn_topk_cons(x, is_causal=False, salience_map=sal, v0_resid=v0, v_resid_lambda=0.5)
        # Even `.detach()` / `.contiguous()` on non-causal tagged v0 must trigger 0 digest calls.
        _ = attn_cons(x, is_causal=False, v0_resid=v0.detach().contiguous(), v_resid_lambda=0.5)

    assert counts == {"inf": 0, "chk": 0, "content": 0}, f"Non-causal inference ran digests: {counts}"
    torch.testing.assert_close(y1, ref_y1, rtol=0.0, atol=0.0)
    torch.testing.assert_close(y2, ref_y2, rtol=0.0, atol=0.0)
    torch.testing.assert_close(y3, ref_y3, rtol=0.0, atol=0.0)

    # Passing a non-causal (digestless) v0 into a CAUSAL consumer MUST fail closed!
    with torch.inference_mode():
        with pytest.raises(ValueError, match="verified producer"):
            attn_cons(x, is_causal=True, v0_resid=v0, v_resid_lambda=0.5)

    # (b) Causal inference_mode: digests ARE computed AND in-place tampering of `v0_resid` is STILL caught!
    counts["inf"] = counts["chk"] = counts["content"] = 0
    with torch.inference_mode():
        _, (kc, vc) = attn_prod(x, is_causal=True, return_kv=True)
        assert counts["inf"] > 0 and counts["content"] > 0
        # Untampered causal consumption succeeds.
        yc = attn_cons(x, is_causal=True, v0_resid=vc, v_resid_lambda=0.5)
        assert torch.isfinite(yc).all()
        # In-place tamper on raw underlying storage view MUST be caught and rejected!
        raw_view = vc.as_subclass(torch.Tensor)
        raw_view.add_(1.0)
        with pytest.raises(ValueError, match="verified producer"):
            attn_cons(x, is_causal=True, v0_resid=vc, v_resid_lambda=0.5)
        with pytest.raises(ValueError, match="producer geometry"):
            attn_cons(x, is_causal=True, external_kv=(kc, vc))

    # (c) End-to-end full VOS model (`causal_temporal=False`, like Soup7 H4-K4!) under `torch.inference_mode()`
    #     and `torch.no_grad()` MUST trigger 0 KV digest calls!
    from second_opt.vos import models as vos_models

    m_nc = vos_models.build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a",
        t_len=4,
        img_size=32,
        hyena_backend="pytorch",
        grad_checkpoint=False,
        use_gluon_gdn2=False,
        use_fp8_sdpa=False,
        causal_temporal=False,
    ).eval()
    fr = torch.randn(1, 4, 3, 32, 32)
    pm = torch.zeros(1, 1, 32, 32)
    pm[:, :, 8:24, 8:24] = 1.0
    counts["inf"] = counts["chk"] = counts["content"] = 0
    with torch.inference_mode():
        out_inf = m_nc(fr, pm, return_aux=False)
    assert counts == {"inf": 0, "chk": 0, "content": 0}, f"Full non-causal VOS model ran digests in inference_mode: {counts}"
    with torch.no_grad():
        out_ng = m_nc(fr, pm, return_aux=False)
    assert counts == {"inf": 0, "chk": 0, "content": 0}, f"Full non-causal VOS model ran digests in no_grad: {counts}"
    torch.testing.assert_close(out_inf["mask_logits"], out_ng["mask_logits"], rtol=0.0, atol=0.0)


# =============================================================================
# Spin-2 Regression Tests (Dual Pre-Landing Audit: Astra-6.3 + Carbon)
# =============================================================================


def test_pr2i_spin2_i14_training_zero_digests_p0_explicit_layout_upgrade_compile_and_gaps(monkeypatch) -> None:
    from second_opt.vos import models as vos_models

    counts = {"inf": 0, "chk": 0, "content": 0}
    orig_inf = a3d._inference_tensor_digest
    orig_chk = a3d._kv_digest_for_check
    orig_content = a3d._kv_content_digest

    def _cnt_inf(t):
        counts["inf"] += 1
        return orig_inf(t)

    def _cnt_chk(t):
        counts["chk"] += 1
        return orig_chk(t)

    def _cnt_content(t):
        counts["content"] += 1
        return orig_content(t)

    monkeypatch.setattr(a3d, "_inference_tensor_digest", _cnt_inf)
    monkeypatch.setattr(a3d, "_kv_digest_for_check", _cnt_chk)
    monkeypatch.setattr(a3d, "_kv_content_digest", _cnt_content)

    # (i) Full non-causal CorrHyena4DV3 forward + backward under torch.is_grad_enabled()==True -> 0 digest calls!
    torch.manual_seed(201)
    m_nc = vos_models.build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a",
        t_len=4,
        img_size=32,
        hyena_backend="pytorch",
        grad_checkpoint=False,
        use_gluon_gdn2=False,
        use_fp8_sdpa=False,
        causal_temporal=False,
    ).train()
    fr = torch.randn(1, 4, 3, 32, 32, requires_grad=True)
    pm = torch.zeros(1, 1, 32, 32)
    pm[:, :, 8:24, 8:24] = 1.0
    assert torch.is_grad_enabled()
    out_tr = m_nc(fr, pm, return_aux=False)
    out_tr["mask_logits"].square().mean().backward()
    assert counts == {"inf": 0, "chk": 0, "content": 0}, f"Non-causal training ran digests: {counts}"

    # (ii) Astra P0 repro: T=3, H=W=2, stride=2, topk=3 (packed len 12 == dense len 12).
    #      Non-causal packed V -> causal dense V0 with explicit v0_layout="dense" MUST raise ValueError
    #      in BOTH grad_enabled and inference_mode (and in build_v0_asym_topk), while ordinary untagged
    #      tensors with explicit v0_layout="dense" continue to work!
    torch.manual_seed(202)
    attn_topk_nc = a3d.FlashAttention3D(
        16,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        use_3d_rope=False,
        is_causal=False,
        asym_kv_pool=True,
        asym_kv_stride=2,
        asym_kv_min_hw=1,
        asym_kv_topk_k=3,
    ).eval()
    attn_dense_c = a3d.FlashAttention3D(
        16,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        use_3d_rope=False,
        is_causal=True,
        asym_kv_pool=False,
    ).eval()
    x = torch.randn(1, 3, 2, 2, 16)
    sal = x[..., 0]
    for use_inf in (False, True):
        with torch.inference_mode(use_inf):
            _, (k_nc_p, v_nc_p) = attn_topk_nc(x, is_causal=False, salience_map=sal, return_kv=True)
            assert v_nc_p.shape == (1, 12, 2, 8) and getattr(v_nc_p, "_kv_has_digest", True) is False
            with pytest.raises(ValueError, match="verified producer"):
                attn_dense_c(x, is_causal=True, v0_resid=v_nc_p, v0_layout="dense", v_resid_lambda=0.5)
            # Also rejected inside build_v0_asym_topk(..., is_causal=True, v0_layout="dense")
            topk_idx = torch.tensor([[[0, 1, 2], [0, 1, 2]]])
            with pytest.raises(ValueError, match="verified producer"):
                attn_topk_nc.build_v0_asym_topk(
                    v_nc_p, topk_idx, 1, (3, 2, 2), 0, stride=2, v0_layout="dense", is_causal=True
                )
            # Ordinary untagged tensor with explicit v0_layout="dense" remains supported!
            plain_v = torch.randn(1, 12, 2, 8)
            y_plain = attn_dense_c(x, is_causal=True, v0_resid=plain_v, v0_layout="dense", v_resid_lambda=0.5)
            assert torch.isfinite(y_plain).all()

    # (iii) Astra P1 indirect-upgrade repro: digestless V0 (even after storage mutation!) cannot be upgraded
    #       via grad-enabled non-causal forward (even on a causal_temporal=True VOSHybridBlock mixer) or TopK builder!
    _, (_, v_nc_raw) = attn_topk_nc(x, is_causal=False, salience_map=sal, return_kv=True)
    v_nc_raw.as_subclass(torch.Tensor).data.add_(5.0)
    causal_blk_mixer = vos_models.VOSHybridBlock(
        16,
        32,
        "A",
        (3, 2, 2),
        head_dim=8,
        use_3d_rope=False,
        rope_mode="none",
        causal_temporal=True,
        asym_kv_pool=True,
        asym_kv_min_hw=1,
        asym_kv_topk_k=3,
        hyena_backend="pytorch",
        use_value_resid=True,
    ).mixer.eval()
    _, (_, v_after_fwd) = causal_blk_mixer(
        x, is_causal=False, salience_map=sal, v0_resid=v_nc_raw, v_resid_lambda=0.5, return_kv=True
    )
    assert getattr(v_after_fwd, "_kv_has_digest", True) is False
    with pytest.raises(ValueError, match="verified producer"):
        attn_dense_c(x, is_causal=True, v0_resid=v_after_fwd, v0_layout="dense", v_resid_lambda=0.5)
    topk_idx = torch.tensor([[[0, 1, 2], [0, 1, 2]]])
    v_after_builder = attn_topk_nc.build_v0_asym_topk(
        v_nc_raw, topk_idx, 1, (3, 2, 2), 0, stride=2, is_causal=False
    )
    assert getattr(v_after_builder, "_kv_has_digest", True) is False
    with pytest.raises(ValueError, match="verified producer"):
        attn_dense_c(x, is_causal=True, v0_resid=v_after_builder, v0_layout="dense", v_resid_lambda=0.5)

    # (iv) Astra P1 compiled safe transform: compiled detach().clone() on digestless non-causal V0
    #      triggers 0 digests, preserves exact packed layout metadata (0.0 diff vs eager), and is
    #      still rejected by causal consumers (both eager and compiled)!
    with torch.no_grad():
        _, (_, v_nc_clean) = attn_topk_nc(x, is_causal=False, salience_map=sal, return_kv=True)
        ref_topk_out = attn_topk_nc(x, is_causal=False, salience_map=sal, v0_resid=v_nc_clean, v_resid_lambda=0.5)
    for be in ("eager", "aot_eager"):
        counts["inf"] = counts["chk"] = counts["content"] = 0
        c_dc = torch.compile(lambda t: t.detach().clone(), backend=be, fullgraph=True)
        v_dc = c_dc(v_nc_clean)
        assert counts == {"inf": 0, "chk": 0, "content": 0}, f"Compiled digestless clone ran digests on {be}: {counts}"
        assert getattr(v_dc, "_kv_has_digest", True) is False
        assert a3d._read_kv_meta(v_dc, require_digest=False) == (v_nc_clean._topk_geometry, "packed_topk")
        with torch.no_grad():
            got_topk_out = attn_topk_nc(x, is_causal=False, salience_map=sal, v0_resid=v_dc, v_resid_lambda=0.5)
        torch.testing.assert_close(got_topk_out, ref_topk_out, rtol=0.0, atol=0.0)
        with pytest.raises(ValueError, match="verified producer"):
            attn_dense_c(x, is_causal=True, v0_resid=v_dc, v0_layout="dense", v_resid_lambda=0.5)
        c_causal_cons = torch.compile(
            lambda inp, vr: attn_dense_c(inp, is_causal=True, v0_resid=vr, v0_layout="dense", v_resid_lambda=0.5),
            backend=be,
            fullgraph=False,
        )
        with pytest.raises(ValueError, match="verified producer"):
            c_causal_cons(x, v_dc)

    # (v) Astra inherited gap #1: reshaped packed tagged K/V passed directly into causal `_forward_from_qkv`
    #     is rejected in BOTH eager and compiled execution!
    with torch.no_grad():
        _, (k_pk, v_pk) = attn_topk_nc(x, is_causal=True, salience_map=sal, return_kv=True)
    q_flat = torch.randn(1, 12, 16)
    k_pk_flat = k_pk.reshape(1, 12, 16)
    v_pk_flat = v_pk.reshape(1, 12, 16)
    with pytest.raises(ValueError, match="tagged external K/V"):
        attn_dense_c._forward_from_qkv(q_flat, k_pk_flat, v_pk_flat, B=1, L=12, thw=(3, 2, 2), is_5d=False, is_causal=True)
    c_fqkv = torch.compile(
        lambda qf, kf, vf: attn_dense_c._forward_from_qkv(
            qf, kf, vf, B=1, L=12, thw=(3, 2, 2), is_5d=False, is_causal=True
        ),
        backend="eager",
        fullgraph=False,
    )
    with pytest.raises(ValueError, match="tagged external K/V"):
        c_fqkv(q_flat, k_pk_flat, v_pk_flat)

    # (vi) Astra inherited gap #2 (I-09): unequal-length causal attention with permissive mask and missing thw raises!
    q_u = torch.zeros(1, 8, 16)
    k_u = torch.zeros(1, 5, 16)
    v_u = torch.ones(1, 5, 16)
    with pytest.raises(ValueError, match="unequal L_q=8 and L_kv=5"):
        attn_dense_c._forward_from_qkv(
            q_u, k_u, v_u, B=1, L=8, thw=None, is_5d=False, is_causal=True, attn_mask=torch.ones(8, 5, dtype=torch.bool)
        )
    with pytest.raises(ValueError, match="unequal L_q=8 and L_kv=5"):
        attn_dense_c._forward_from_qkv(
            q_u,
            k_u,
            v_u,
            B=1,
            L=8,
            thw=(1, 2, 4),
            is_5d=False,
            is_causal=True,
            attn_mask=torch.ones(8, 5, dtype=torch.bool),
        )


def test_pr2i_spin2_i01_clip_regex_114_specs_lineage_keys_depth_and_manifest_provenance(
    tmp_path: Path, monkeypatch
) -> None:
    # (a) CLIP regex precision: zero false positives on legitimate video-clip / grad-clip terms & ALL 114 repo specs!
    for ok_tok in (
        "video_clip",
        "long_clip",
        "data_clip",
        "clip_0001",
        "--zclip-scalar-clip",
        "v371",
        "grad_clip",
    ):
        skd.validate_cleanroom_source(f"/clean/{ok_tok}/ckpt.pt", {"flag": ok_tok}, context="clip_ok")
    for bad_clip in (
        "open_clip_vit_l.pt",
        "openai_clip.pt",
        "eva_clip_g.pt",
        "clip_teacher.pt",
        "clip_vit_b16",
        "clip_rn50",
        "clip_backbone",
        "siglip_so400m.pt",
    ):
        with pytest.raises(ValueError, match="Cleanroom Tier-1 Zero-SAM violation"):
            skd.validate_cleanroom_source(f"/weights/{bad_clip}", None, context="clip_bad")

    repo_root = Path(__file__).resolve().parents[1]
    specs_dir = repo_root / "results_vos" / "specs"
    spec_files = sorted(specs_dir.glob("*.json"))
    assert len(spec_files) >= 100, f"Expected full spec corpus in {specs_dir}, got {len(spec_files)}"
    for sp in spec_files:
        skd.validate_cleanroom_source(sp, json.loads(sp.read_text(encoding="utf-8")), context=f"spec:{sp.name}")

    # (b) Checkpoint lineage mapping keys, narrowed state-dict skip, cycle safety, and fail-closed depth > 16!
    with pytest.raises(ValueError, match="Cleanroom Tier-1 Zero-SAM violation"):
        skd.validate_cleanroom_teacher_source("/clean/soup.pt", {"sources": {"XMem.pt": 1.0}})
    with pytest.raises(ValueError, match="Cleanroom Tier-1 Zero-SAM violation"):
        skd.validate_cleanroom_teacher_source("/clean/soup.pt", {"dataset_weights": {"sav_auto": 1}})
    with pytest.raises(ValueError, match="Cleanroom Tier-1 Zero-SAM violation"):
        skd.validate_cleanroom_teacher_source("/clean/soup.pt", {"ema": {"teacher": "sam2.pt"}})
    # Valid tensor-only state_dict and model_config keys MUST still pass!
    skd.validate_cleanroom_teacher_source(
        "/clean/soup.pt",
        {
            "model_state_dict": {"blocks.0.cutie_drm.weight": torch.zeros(2, 2)},
            "model_config": {"use_cutie_drm": False, "gmoe_bias_clip": 20.0},
        },
    )
    # Cycle-safe traversal does not infinite-loop on clean cyclic dict!
    cyc: dict = {"name": "clean_soup"}
    cyc["self"] = cyc
    skd.validate_cleanroom_teacher_source("/clean/soup.pt", cyc)
    # Excessive lineage depth (> 16) MUST fail closed!
    too_deep: dict = {"leaf": "clean"}
    for lvl in range(18):
        too_deep = {f"gen_{lvl}": too_deep}
    with pytest.raises(ValueError, match="lineage depth"):
        skd.validate_cleanroom_teacher_source("/clean/soup18.pt", too_deep)

    # (c) Training manifest provenance: split, cache_root, resolved shard paths & included recording keys
    #     validated BEFORE opening ANY VOSShardHandle, while preserving legitimate quarantine exclusions!
    shard_opens: list[Path] = []
    orig_shard_handle = vdata.VOSShardHandle

    def _spy_shard_handle(s_dir, *a, **kw):
        shard_opens.append(Path(s_dir))
        return orig_shard_handle(s_dir, *a, **kw)

    monkeypatch.setattr(vdata, "VOSShardHandle", _spy_shard_handle)

    def _write_manifest(name: str, obj: dict) -> Path:
        p = tmp_path / name
        p.write_text(json.dumps(obj), encoding="utf-8")
        return p

    base_clip = {"clip_id": "c0", "dataset": "sav_train", "video": "v0", "recording_key": "sav_train:v0"}
    bad_cases = [
        ("bad_split.json", {"version": "v371", "split": "sav_val", "T": 4, "H": 16, "W": 16, "shards": []}),
        ("bad_val_split.json", {"version": "v371", "split": "val", "T": 4, "H": 16, "W": 16, "shards": []}),
        (
            "bad_cache_root.json",
            {
                "version": "v371",
                "split": "train",
                "cache_root": str(tmp_path / "sam2_cache"),
                "T": 4,
                "H": 16,
                "W": 16,
                "shards": [],
            },
        ),
        (
            "bad_shard_path.json",
            {
                "version": "v371",
                "split": "train",
                "T": 4,
                "H": 16,
                "W": 16,
                "shards": [{"path": "xmem_shards/shard_0", "num_clips": 1, "clips": [base_clip]}],
            },
        ),
        (
            "bad_rk.json",
            {
                "version": "v371",
                "split": "train",
                "T": 4,
                "H": 16,
                "W": 16,
                "shards": [
                    {
                        "path": "clean_shard_0",
                        "num_clips": 1,
                        "clips": [{**base_clip, "recording_key": "sav_auto:v99"}],
                    }
                ],
            },
        ),
    ]
    for fname, mobj in bad_cases:
        mp = _write_manifest(fname, mobj)
        shard_opens.clear()
        with pytest.raises(ValueError, match="Cleanroom Tier-1 Zero-SAM violation"):
            vdata.VOSMemmapDataset(mp, verify_sha256=False, eager_open_mmaps=False, enforce_cleanroom=True)
        assert shard_opens == [], f"VOSShardHandle opened before cleanroom rejection for {fname}"

    # Legitimate quarantine exclusion: forbidden recording key listed in exclude_recording_keys is skipped cleanly!
    q_dir = tmp_path / "clean_shard_q"
    q_dir.mkdir()
    q_man = _write_manifest(
        "quarantined_ok.json",
        {
            "version": "v371",
            "split": "train",
            "T": 4,
            "H": 16,
            "W": 16,
            "exclude_recording_keys": ["sav_val:heldout_v1"],
            "shards": [
                {
                    "path": "clean_shard_q",
                    "num_clips": 2,
                    "clips": [
                        base_clip,
                        {"clip_id": "c1", "dataset": "sav_val", "video": "heldout_v1", "recording_key": "sav_val:heldout_v1"},
                    ],
                }
            ],
        },
    )
    ds_ok = vdata.VOSMemmapDataset(q_man, verify_sha256=False, eager_open_mmaps=False, enforce_cleanroom=True)
    assert len(ds_ok) == 1 and ds_ok.num_clips_excluded == 1

    # Temp-manifest fallback branch in `_open_quarantined_aux_vos_dataset` verifies SHA-256 & cleanroom!
    class _LegacyMockDataset:
        def __init__(self, manifest_path, *, verify_sha256=False, cache_root=None):
            d = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            self.manifest_path = Path(manifest_path)
            self.manifest_sha256 = "mock"
            self.manifest_version = str(d.get("version", "unknown"))
            self.dataset_names = ["sav_train"]
            self.recording_keys = ["sav_train:v0"]

    monkeypatch.setattr(tv, "VOSMemmapDataset", _LegacyMockDataset)
    # Tampered sidecar rejected in fallback branch!
    fb_man = _write_manifest(
        "fb_clean.json",
        {
            "version": "v371",
            "split": "train",
            "T": 4,
            "H": 16,
            "W": 16,
            "shards": [{"path": "clean_shard_q", "num_clips": 1, "clips": [base_clip]}],
        },
    )
    fb_sha = fb_man.with_suffix(".sha256")
    fb_sha.write_text("0" * 64 + f"  {fb_man.name}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Manifest SHA-256 mismatch"):
        tv._open_quarantined_aux_vos_dataset(
            fb_man, exclude_recording_keys={"sav_val:heldout_v1"}, verify_sha256=True, flag_name="--aux"
        )
    # Matching sidecar passes fallback branch cleanly!
    good_fb_sha = hashlib.sha256(fb_man.read_bytes()).hexdigest()
    fb_sha.write_text(f"{good_fb_sha}  {fb_man.name}\n", encoding="utf-8")
    ds_fb = tv._open_quarantined_aux_vos_dataset(
        fb_man, exclude_recording_keys={"sav_val:heldout_v1"}, verify_sha256=True, flag_name="--aux"
    )
    assert ds_fb.manifest_sha256 == good_fb_sha
    # Forbidden shard path rejected BEFORE opening temp manifest in fallback branch!
    fb_bad = _write_manifest(
        "fb_bad.json",
        {
            "version": "v371",
            "split": "train",
            "T": 4,
            "H": 16,
            "W": 16,
            "shards": [{"path": "cutie_shard/s0", "num_clips": 1, "clips": [base_clip]}],
        },
    )
    with pytest.raises(ValueError, match="Cleanroom Tier-1 Zero-SAM violation"):
        tv._open_quarantined_aux_vos_dataset(
            fb_bad, exclude_recording_keys={"other:k"}, verify_sha256=False, flag_name="--aux"
        )


def test_pr2i_spin2_ema_poisoned_cache_retry_and_frozen_router_faketensor() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    # (a) Failed shape validation MUST NOT poison cached shadow signature on retry!
    m = nn.Module()
    m.w0 = nn.Parameter(torch.zeros(8))
    m.w1 = nn.Parameter(torch.zeros(8))
    se = ec.ShardedPowerModelEMA(m, sigmas=[0.05], update_every=1, shard_ema=False, use_triton=False)
    me = train_mod.ModelEMA(m, decays=[0.90], update_every=1)

    with torch.no_grad():
        m.w0.fill_(2.0)
        m.w1.fill_(3.0)

    # Poison w1 shadow with broadcastable [1] tensor -> BOTH first call AND retry MUST raise ValueError!
    se_good_sh1 = se.shadows[0.05][1]
    se.shadows[0.05][1] = torch.zeros(1)
    with pytest.raises(ValueError, match="shape mismatch"):
        se.update(1)
    with pytest.raises(ValueError, match="shape mismatch"):
        se.update(2)
    # Restoring valid shadow recovers cleanly and updates BOTH parameters!
    se.shadows[0.05][1] = se_good_sh1
    w3 = 1.0 - se.effective_decay(0.05, 3)
    assert se.update(3) is True
    assert torch.allclose(se.shadows[0.05][0], torch.full((8,), 2.0 * w3))
    assert torch.allclose(se.shadows[0.05][1], torch.full((8,), 3.0 * w3))

    me_good_sh1 = me.shadows[0.90][1]
    me.shadows[0.90][1] = torch.zeros(1)
    with pytest.raises(ValueError, match="shape mismatch"):
        me.update(1)
    with pytest.raises(ValueError, match="shape mismatch"):
        me.update(2)
    me.shadows[0.90][1] = me_good_sh1
    assert me.update(3) is True

    # (b) Frozen-router EMA under FakeTensorMode: ZERO data_ptr() warnings AND 0-ptr never skips non-router params!
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with FakeTensorMode():
            fm = nn.Module()
            fm.router = nn.Parameter(torch.ones(4))
            fm.trunk = nn.Parameter(torch.ones(4))
            f_opt = SimpleNamespace(
                param_groups=[
                    {"group_name": "aux_router", "params": [fm.router]},
                    {"group_name": "trunk", "params": [fm.trunk]},
                ]
            )
            skip_ids, skip_ptrs = tv._collect_router_param_skip_sets(f_opt)
            assert skip_ids == {id(fm.router)}
            assert skip_ptrs == set()  # 0-pointer MUST NOT be added!
            fse = ec.ShardedPowerModelEMA(fm, sigmas=[0.05], update_every=1, shard_ema=False, use_triton=False)
            # Even if caller explicitly passes {0} in skip_data_ptrs, trunk (index 1) MUST NOT be skipped!
            resolved = fse._resolve_skip_indices(skip_param_ids=skip_ids, skip_data_ptrs={0})
            assert resolved == frozenset({0})
            fse.update(1, skip_param_ids=skip_ids, skip_data_ptrs={0})
            fme = train_mod.ModelEMA(fm, decays=[0.90], update_every=1)
            fme.update(1, skip_param_ids=skip_ids, skip_data_ptrs={0})
            tv._apply_ema_prox_with_router_guard(fse, f_opt, 0.1, freeze_router=True)
            tv._apply_ema_prox_with_router_guard(fme, f_opt, 0.1, freeze_router=True)

    fake_ptr_warns = [w for w in caught if "data pointer of FakeTensor" in str(w.message)]
    assert fake_ptr_warns == [], f"Unexpected FakeTensor data_ptr warnings: {fake_ptr_warns}"


def test_pr2i_spin2_i08_valid_frame_mask_validation_and_fractional_intersection() -> None:
    B, T, K, H, W = 1, 3, 1, 8, 8
    mask_logits = torch.zeros(B, T, K, H, W)
    target_masks = torch.ones(B, T, K, H, W)
    aux = {"mid": {"admit_logit": torch.zeros(B, T, requires_grad=True)}}

    # Non-bool valid_frame_mask with NaN / Inf / negative MUST raise ValueError!
    for bad_vfm, msg in (
        (torch.tensor([[1.0, float("nan"), 1.0]]), "finite"),
        (torch.tensor([[1.0, float("inf"), 1.0]]), "finite"),
        (torch.tensor([[1.0, -1.0, 1.0]]), "non-negative"),
    ):
        with pytest.raises(ValueError, match=msg):
            ob.compute_objbank_writer_aux_loss(
                aux,
                mask_logits=mask_logits,
                target_masks=target_masks,
                valid_frame_mask=bad_vfm,
                sync_ddp_denoms=False,
            )

    # Boolean intersection helper in train_vos handles fractional float supervise_frame_mask without TypeError!
    vfm = torch.tensor([[True, True, False]])
    sup_frac = torch.tensor([[0.0, 0.25, 1.0]], dtype=torch.float32)
    inter = tv._intersect_supervise_frame_mask(vfm, sup_frac)
    assert inter is not None and inter.dtype == torch.bool
    assert torch.equal(inter, torch.tensor([[False, True, False]]))


# =============================================================================
# Spin-3 Regression Tests (Final Astra-6.3 Audit Closures)
# =============================================================================


def test_pr2i_spin3_i14_copy_preserves_digestless_layout_fused_qkv_and_compiled_all_true_mask(
    monkeypatch,
) -> None:
    from second_opt.vos import models as vos_models

    counts = {"inf": 0, "chk": 0, "content": 0}
    orig_inf = a3d._inference_tensor_digest
    orig_chk = a3d._kv_digest_for_check
    orig_content = a3d._kv_content_digest

    def _cnt_inf(t):
        counts["inf"] += 1
        return orig_inf(t)

    def _cnt_chk(t):
        counts["chk"] += 1
        return orig_chk(t)

    def _cnt_content(t):
        counts["content"] += 1
        return orig_content(t)

    monkeypatch.setattr(a3d, "_inference_tensor_digest", _cnt_inf)
    monkeypatch.setattr(a3d, "_kv_digest_for_check", _cnt_chk)
    monkeypatch.setattr(a3d, "_kv_content_digest", _cnt_content)

    torch.manual_seed(301)
    attn_topk_nc = a3d.FlashAttention3D(
        16,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        use_3d_rope=False,
        is_causal=False,
        asym_kv_pool=True,
        asym_kv_stride=2,
        asym_kv_min_hw=1,
        asym_kv_topk_k=3,
    ).eval()
    attn_dense_nc = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=False, is_causal=False, asym_kv_pool=False
    ).eval()
    attn_dense_c = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=False, is_causal=True, asym_kv_pool=False
    ).eval()
    x = torch.randn(1, 3, 2, 2, 16)
    sal = x[..., 0]
    topk_idx = torch.tensor([[[0, 1, 2], [0, 1, 2]]])

    # (P0-1 + P1-1): `dst.copy_(packed_v).detach().clone()` preserves digestless packed metadata across
    # eager, `eager` compile, and `aot_eager` compile (0 digests, 0.0 non-causal TopK diff, causal rejected!).
    with torch.no_grad():
        _, (_, packed_v) = attn_topk_nc(x, is_causal=False, salience_map=sal, return_kv=True)
        ref_topk = attn_topk_nc(x, is_causal=False, salience_map=sal, v0_resid=packed_v, v_resid_lambda=0.5)

    def _copy_dc(dst_t: torch.Tensor, src_t: torch.Tensor) -> torch.Tensor:
        dst_t.copy_(src_t)
        return dst_t.detach().clone()

    for be in (None, "eager", "aot_eager"):
        fn = _copy_dc if be is None else torch.compile(_copy_dc, backend=be, fullgraph=True)
        counts["inf"] = counts["chk"] = counts["content"] = 0
        with torch.no_grad():
            dst = packed_v.clone()
            out_v = fn(dst, packed_v)
            assert counts == {"inf": 0, "chk": 0, "content": 0}, f"Digestless copy ran digests on {be}: {counts}"
            assert isinstance(out_v, a3d._TaggedKVTensor)
            assert getattr(out_v, "_kv_has_digest", True) is False
            assert a3d._read_kv_meta(out_v, require_digest=False) == (packed_v._topk_geometry, "packed_topk")
            # Non-causal TopK parity: exact 0.0 diff!
            got_topk = attn_topk_nc(x, is_causal=False, salience_map=sal, v0_resid=out_v, v_resid_lambda=0.5)
            torch.testing.assert_close(got_topk, ref_topk, rtol=0.0, atol=0.0)
            # Causal dense & TopK builder with explicit v0_layout="dense" MUST reject!
            with pytest.raises(ValueError, match="verified producer"):
                attn_dense_c(x, is_causal=True, v0_resid=out_v, v0_layout="dense", v_resid_lambda=0.5)
            with pytest.raises(ValueError, match="verified producer"):
                attn_topk_nc.build_v0_asym_topk(
                    out_v, topk_idx, 1, (3, 2, 2), 0, stride=2, v0_layout="dense", is_causal=True
                )

    # (P0-2): `_forward_from_qkv` rejects reshaped tagged K/V EVEN when `is_causal=False`!
    causal_blk_mixer = vos_models.VOSHybridBlock(
        16,
        32,
        "A",
        (3, 2, 2),
        head_dim=8,
        use_3d_rope=False,
        rope_mode="none",
        causal_temporal=True,
        asym_kv_pool=True,
        asym_kv_min_hw=1,
        asym_kv_topk_k=3,
        hyena_backend="pytorch",
        use_value_resid=True,
    ).mixer.eval()
    with torch.no_grad():
        _, (k_pk, v_pk) = attn_topk_nc(x, is_causal=False, salience_map=sal, return_kv=True)
    q_flat = torch.randn(1, 12, 16)
    with pytest.raises(ValueError, match="tagged external K/V"):
        causal_blk_mixer._forward_from_qkv(
            q_flat, k_pk.reshape(1, 12, 16), v_pk.reshape(1, 12, 16),
            B=1, L=12, thw=(3, 2, 2), is_5d=False, is_causal=False, return_kv=True,
        )

    # (P1-2): Compiled `is_causal=False` with all-true `attn_mask` accepts digestless dense V0 AND gridless
    # unequal-length attention (matching PR-2H), while a causal `attn_mask` is STILL rejected at runtime!
    with torch.no_grad():
        _, (_, v0_dense_nc) = attn_dense_nc(x, is_causal=False, return_kv=True)
        all_true_12 = torch.ones(12, 12, dtype=torch.bool)
        causal_12 = torch.tril(torch.ones(12, 12, dtype=torch.bool))
        ref_dense_m = attn_dense_nc(x, is_causal=False, attn_mask=all_true_12, v0_resid=v0_dense_nc, v_resid_lambda=0.5)

        q_u = torch.randn(1, 8, 16)
        k_u = torch.randn(1, 5, 16)
        v_u = torch.randn(1, 5, 16)
        all_true_8x5 = torch.ones(8, 5, dtype=torch.bool)
        causal_8x5 = torch.ones(8, 5, dtype=torch.bool)
        causal_8x5[0, -1] = False  # query 0 cannot see final key, while final query can -> block-causal!
        ref_uneq_m = attn_dense_nc._forward_from_qkv(
            q_u, k_u, v_u, B=1, L=8, thw=None, is_5d=False, is_causal=False, attn_mask=all_true_8x5
        )

        for be in ("eager", "aot_eager"):
            c_dense = torch.compile(
                lambda inp, msk, vr: attn_dense_nc(inp, is_causal=False, attn_mask=msk, v0_resid=vr, v_resid_lambda=0.5),
                backend=be,
                fullgraph=True,
            )
            got_dense_m = c_dense(x, all_true_12, v0_dense_nc)
            torch.testing.assert_close(got_dense_m, ref_dense_m, rtol=0.0, atol=0.0)
            with pytest.raises(ValueError):
                c_dense(x, causal_12, v0_dense_nc)

            c_uneq = torch.compile(
                lambda qf, kf, vf, msk: attn_dense_nc._forward_from_qkv(
                    qf, kf, vf, B=1, L=8, thw=None, is_5d=False, is_causal=False, attn_mask=msk
                ),
                backend=be,
                fullgraph=True,
            )
            got_uneq_m = c_uneq(q_u, k_u, v_u, all_true_8x5)
            torch.testing.assert_close(got_uneq_m, ref_uneq_m, rtol=0.0, atol=0.0)
            with pytest.raises(ValueError):
                c_uneq(q_u, k_u, v_u, causal_8x5)


def test_pr2i_spin3_i01_recursive_source_keys_config_paths_compact_clip_and_manifest_fields(
    tmp_path: Path, monkeypatch
) -> None:
    # (P1-3): Nested source containers, path-bearing keys inside `config`, and compact CLIP names MUST fail!
    for bad_meta in (
        {"sources": {"train": {"sav_auto": 1.0}}},
        {"config": {"weights/XMem.pt": 1.0}},
        {"meta": {"teacher": "CLIP-ViTL14.pt"}},
        {"meta": {"teacher": "clip_vitb16"}},
        {"meta": {"teacher": "clip-vit-h-14"}},
    ):
        with pytest.raises(ValueError, match="Cleanroom Tier-1 Zero-SAM violation"):
            skd.validate_cleanroom_source("/clean/ckpt.pt", bad_meta, context="spin3_p1_3")

    # End-to-end `soup_checkpoints` catches nested sources & config path keys!
    clean_p = tmp_path / "clean_s3.pt"
    bad_p = tmp_path / "nested_bad_s3.pt"
    sd = {"w": torch.ones(2, 2)}
    torch.save({"model_preset": "x", "model_config": {"use_cutie_drm": False}, "ema_state_dict": sd}, clean_p)
    torch.save(
        {
            "model_preset": "x",
            "model_config": {},
            "sources": {"train": {"sav_auto": 1.0}},
            "ema_state_dict": sd,
        },
        bad_p,
    )
    with pytest.raises(ValueError, match="Cleanroom Tier-1 Zero-SAM violation"):
        ms.soup_checkpoints([clean_p, bad_p], which="ema")

    # (P1-4): Top-level `source` / `annotation_source` and included `clip_id` validated BEFORE opening any shard!
    shard_opens: list[Path] = []
    orig_sh = vdata.VOSShardHandle
    monkeypatch.setattr(vdata, "VOSShardHandle", lambda d, *a, **kw: (shard_opens.append(Path(d)), orig_sh(d, *a, **kw))[1])

    clean_clip = {"clip_id": "sav_train:v0:tr0:f0", "dataset": "sav_train", "video": "v0", "recording_key": "sav_train:v0"}
    bad_manifests = [
        (
            "top_source.json",
            {"version": "v371", "split": "train", "source": "XMem.pt", "T": 4, "H": 16, "W": 16, "shards": []},
        ),
        (
            "top_ann_source.json",
            {"version": "v371", "split": "train", "annotation_source": "XMem.pt", "T": 4, "H": 16, "W": 16, "shards": []},
        ),
        (
            "bad_clip_id.json",
            {
                "version": "v371",
                "split": "train",
                "T": 4,
                "H": 16,
                "W": 16,
                "shards": [
                    {
                        "path": "clean_shard",
                        "num_clips": 1,
                        "clips": [{**clean_clip, "clip_id": "sav_val:val:v1:tr1:f0"}],
                    }
                ],
            },
        ),
    ]
    for fname, obj in bad_manifests:
        mp = tmp_path / fname
        mp.write_text(json.dumps(obj), encoding="utf-8")
        shard_opens.clear()
        with pytest.raises(ValueError, match="Cleanroom Tier-1 Zero-SAM violation"):
            skd.validate_cleanroom_training_manifest(mp, context="spin3_p1_4")
        with pytest.raises(ValueError, match="Cleanroom Tier-1 Zero-SAM violation"):
            vdata.VOSMemmapDataset(mp, verify_sha256=False, eager_open_mmaps=False, enforce_cleanroom=True)
        with pytest.raises(ValueError, match="Cleanroom Tier-1 Zero-SAM violation"):
            tv._open_quarantined_aux_vos_dataset(mp, verify_sha256=False, flag_name="--aux")
        assert shard_opens == [], f"Shard handle opened before cleanroom rejection for {fname}"


def test_pr2i_spin3_ema_swa_counter_atomicity_and_skipped_shadow_validation() -> None:
    # (P1-5): Failed shape checks MUST NOT advance SWA counters, and skipped mismatched shadows MUST fail!
    m = nn.Module()
    m.w0 = nn.Parameter(torch.zeros(4))
    m.w1 = nn.Parameter(torch.zeros(4))
    se = ec.ShardedPowerModelEMA(
        m,
        sigmas=[0.05],
        update_every=1,
        shard_ema=False,
        use_triton=False,
        swa_start_step=1,
        swa_update_every=1,
    )
    with torch.no_grad():
        m.w0.fill_(6.0)
        m.w1.fill_(9.0)

    good_sh1 = se.shadows[0.05][1]
    se.shadows[0.05][1] = torch.zeros(1)  # broadcastable mismatch!
    with pytest.raises(ValueError, match="shape mismatch"):
        se.update(1)
    with pytest.raises(ValueError, match="shape mismatch"):
        se.update(2)
    assert se.swa_counts["swa"] == 0, f"SWA count mutated on failed updates: {se.swa_counts['swa']}"
    assert se._swa_started["swa"] is False

    # Repair shadow -> first successful update initializes SWA cleanly to [6, 9] (count == 1)!
    se.shadows[0.05][1] = good_sh1
    assert se.update(3) is True
    assert se.swa_counts["swa"] == 1
    assert torch.allclose(se.swa_shadows["swa"][0], torch.full((4,), 6.0))
    assert torch.allclose(se.swa_shadows["swa"][1], torch.full((4,), 9.0))

    # A broadcastable mismatched shadow on a SKIPPED parameter MUST STILL be rejected (never survives to prox)!
    se.shadows[0.05][0] = torch.full((1,), -99.0)
    with pytest.raises(ValueError, match="shape mismatch"):
        se.update(4, skip_param_ids={id(m.w0)})
    with pytest.raises(ValueError, match="shape mismatch"):
        se.apply_ema_prox_(0.5)
    assert torch.allclose(m.w0.data, torch.full((4,), 6.0))


# =============================================================================
# Spin-4 Regression Tests (Final 4 Closures from Astra-6.3 Spin-3 Audit)
# =============================================================================


def test_pr2i_spin4_p0_stale_dense_alias_after_copy_never_acquires_digest() -> None:
    torch.manual_seed(401)
    attn_topk_nc = a3d.FlashAttention3D(
        16,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        use_3d_rope=False,
        is_causal=False,
        asym_kv_pool=True,
        asym_kv_stride=2,
        asym_kv_min_hw=1,
        asym_kv_topk_k=3,
    ).eval()
    attn_dense_nc = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=False, is_causal=False, asym_kv_pool=False
    ).eval()
    attn_dense_c = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=False, is_causal=True, asym_kv_pool=False
    ).eval()
    x = torch.randn(1, 3, 2, 2, 16)
    sal = x[..., 0]
    all_true = torch.ones(12, 12, dtype=torch.bool)

    with torch.no_grad():
        _, (_, packed_v) = attn_topk_nc(x, is_causal=False, salience_map=sal, return_kv=True)
        for be in ("eager", "aot_eager"):
            _, (_, v_dense) = attn_dense_c(x, is_causal=True, return_kv=True)
            v_alias = v_dense.detach()
            v_dense.copy_(packed_v)  # bumps epoch box -> v_alias is now a STALE dense alias holding packed_v!

            c_nc_ret = torch.compile(
                lambda inp, msk, vr: attn_dense_nc(
                    inp, is_causal=False, attn_mask=msk, v0_resid=vr, v_resid_lambda=0.5, return_kv=True
                ),
                backend=be,
                fullgraph=True,
            )
            _, (k_ret, v_ret) = c_nc_ret(x, all_true, v_alias)
            assert getattr(k_ret, "_kv_has_digest", True) is False, f"k_ret acquired digest on {be}"
            assert getattr(v_ret, "_kv_has_digest", True) is False, f"v_ret acquired digest on {be}"
            with pytest.raises(ValueError, match="producer geometry"):
                attn_dense_c(x, is_causal=True, external_kv=(k_ret, v_ret))
            with pytest.raises(ValueError, match="verified producer"):
                attn_dense_c(x, is_causal=True, v0_resid=v_ret, v0_layout="dense", v_resid_lambda=0.5)


def test_pr2i_spin4_p1_aot_eager_retains_runtime_mask_guard_on_kv_only_return() -> None:
    torch.manual_seed(402)
    attn_nc = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=False, is_causal=False, asym_kv_pool=False
    ).eval()
    with torch.no_grad():
        # 1. Gridless unequal-length `_forward_from_qkv` returning ONLY kv under `aot_eager`!
        q_u = torch.randn(1, 8, 16)
        k_u = torch.randn(1, 5, 16)
        v_u = torch.randn(1, 5, 16)
        all_true_8x5 = torch.ones(8, 5, dtype=torch.bool)
        causal_8x5 = torch.ones(8, 5, dtype=torch.bool)
        causal_8x5[0, -1] = False

        c_uneq_kv = torch.compile(
            lambda qf, kf, vf, msk: attn_nc._forward_from_qkv(
                qf, kf, vf, B=1, L=8, thw=None, is_5d=False, is_causal=False, attn_mask=msk, return_kv=True
            )[1],
            backend="aot_eager",
            fullgraph=True,
        )
        k_ok, v_ok = c_uneq_kv(q_u, k_u, v_u, all_true_8x5)
        assert k_ok.shape == (1, 5, 2, 8) and v_ok.shape == (1, 5, 2, 8)
        with pytest.raises(ValueError):
            c_uneq_kv(q_u, k_u, v_u, causal_8x5)

        # 2. Digestless `external_kv` returning ONLY kv under `aot_eager`!
        x = torch.randn(1, 3, 2, 2, 16)
        _, (k_nc, v_nc) = attn_nc(x, is_causal=False, return_kv=True)
        all_true_12 = torch.ones(12, 12, dtype=torch.bool)
        causal_12 = torch.tril(torch.ones(12, 12, dtype=torch.bool))

        c_ext_kv = torch.compile(
            lambda inp, msk, ki, vi: attn_nc(
                inp, is_causal=False, attn_mask=msk, external_kv=(ki, vi), return_kv=True
            )[1],
            backend="aot_eager",
            fullgraph=True,
        )
        ko, vo = c_ext_kv(x, all_true_12, k_nc, v_nc)
        assert ko.shape == k_nc.shape and vo.shape == v_nc.shape
        assert getattr(ko, "_kv_has_digest", True) is False and getattr(vo, "_kv_has_digest", True) is False
        with pytest.raises(ValueError):
            c_ext_kv(x, causal_12, k_nc, v_nc)

        # 3. Digestless `v0_resid` returning ONLY `kv[0]` under `aot_eager`!
        c_v0_k_only = torch.compile(
            lambda inp, msk, vr: attn_nc(
                inp, is_causal=False, attn_mask=msk, v0_resid=vr, v_resid_lambda=0.5, return_kv=True
            )[1][0],
            backend="aot_eager",
            fullgraph=True,
        )
        k_only_ok = c_v0_k_only(x, all_true_12, v_nc)
        assert k_only_ok.shape == k_nc.shape
        with pytest.raises(ValueError):
            c_v0_k_only(x, causal_12, v_nc)


def test_pr2i_spin4_p1_ema_expanded_overlapping_shadow_rejected_and_swa_atomic() -> None:
    m = nn.Module()
    m.w0 = nn.Parameter(torch.zeros(4))
    m.w1 = nn.Parameter(torch.zeros(4))
    se = ec.ShardedPowerModelEMA(
        m,
        sigmas=[0.05],
        update_every=1,
        shard_ema=False,
        use_triton=False,
        swa_start_step=1,
        swa_update_every=1,
    )
    me = train_mod.ModelEMA(m, decays=[0.90], update_every=1)
    with torch.no_grad():
        m.w0.fill_(6.0)
        m.w1.fill_(9.0)

    # Same-shaped zero-stride expanded shadow `torch.zeros(1).expand(4)` MUST fail validation
    # BEFORE committing SWA counters!
    good_swa1 = se.swa_shadows["swa"][1]
    se.swa_shadows["swa"][1] = torch.zeros(1).expand(4)
    with pytest.raises(ValueError, match="non-writable or overlapping"):
        se.update(1)
    with pytest.raises(ValueError, match="non-writable or overlapping"):
        se.update(2)
    assert se.swa_counts["swa"] == 0 and se._swa_started["swa"] is False

    # Repair shadow -> first successful update produces exact [6, 9] (count == 1, NOT [2, 3])!
    se.swa_shadows["swa"][1] = good_swa1
    assert se.update(3) is True
    assert se.swa_counts["swa"] == 1
    assert torch.allclose(se.swa_shadows["swa"][0], torch.full((4,), 6.0))
    assert torch.allclose(se.swa_shadows["swa"][1], torch.full((4,), 9.0))

    # `ModelEMA` also rejects expanded/overlapping shadows!
    me.shadows[0.90][1] = torch.zeros(1).expand(4)
    with pytest.raises(ValueError, match="non-writable or overlapping"):
        me.update(1)


# =============================================================================
# Spin-5 Micro-Closure Regression Tests (Final 2 `attention_3d.py` Closures)
# =============================================================================


def test_pr2i_spin5_p0_external_kv_slice_copy_never_acquires_digest() -> None:
    torch.manual_seed(501)
    attn_topk_nc = a3d.FlashAttention3D(
        16,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        use_3d_rope=False,
        is_causal=False,
        asym_kv_pool=True,
        asym_kv_stride=2,
        asym_kv_min_hw=1,
        asym_kv_topk_k=3,
    ).eval()
    attn_dense_nc = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=False, is_causal=False, asym_kv_pool=False
    ).eval()
    attn_dense_c = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=False, is_causal=True, asym_kv_pool=False
    ).eval()
    x = torch.randn(1, 3, 2, 2, 16)
    sal = x[..., 0]
    all_true = torch.ones(12, 12, dtype=torch.bool)
    causal_12 = torch.tril(torch.ones(12, 12, dtype=torch.bool))

    with torch.no_grad():
        _, (_, packed_v) = attn_topk_nc(x, is_causal=False, salience_map=sal, return_kv=True)
        for be in ("eager", "aot_eager"):
            _, (k_c, v_c) = attn_dense_c(x, is_causal=True, return_kv=True)
            v_c[:].copy_(packed_v)  # slice copy mutates bytes while leaving `_kv_has_digest=True` on `v_c`!
            assert getattr(v_c, "_kv_has_digest", False) is True

            c_ext_ret = torch.compile(
                lambda inp, msk, ki, vi: attn_dense_nc(
                    inp, is_causal=False, attn_mask=msk, external_kv=(ki, vi), return_kv=True
                ),
                backend=be,
                fullgraph=True,
            )
            _, (k_ret, v_ret) = c_ext_ret(x, all_true, k_c, v_c)
            assert getattr(k_ret, "_kv_has_digest", True) is False, f"k_ret acquired digest on {be}"
            assert getattr(v_ret, "_kv_has_digest", True) is False, f"v_ret acquired digest on {be}"
            with pytest.raises(ValueError, match="producer geometry"):
                attn_dense_c(x, is_causal=True, external_kv=(k_ret, v_ret))
            with pytest.raises(ValueError, match="verified producer"):
                attn_dense_c(x, is_causal=True, v0_resid=v_ret, v0_layout="dense", v_resid_lambda=0.5)
            # Causal mask on the mutated `v_c` MUST raise even when caller keeps ONLY `k_ret`!
            c_ext_k_only = torch.compile(
                lambda inp, msk, ki, vi: attn_dense_nc(
                    inp, is_causal=False, attn_mask=msk, external_kv=(ki, vi), return_kv=True
                )[1][0],
                backend=be,
                fullgraph=True,
            )
            with pytest.raises(ValueError):
                c_ext_k_only(x, causal_12, k_c, v_c)


def test_pr2i_spin5_p1_aot_eager_mismatched_v0_geom_kv_only_return_rejected() -> None:
    torch.manual_seed(502)
    attn_dense_c = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=False, is_causal=True, asym_kv_pool=False
    ).eval()
    attn_dense_nc = a3d.FlashAttention3D(
        16, n_heads=2, n_kv_heads=2, head_dim=8, use_3d_rope=False, is_causal=False, asym_kv_pool=False
    ).eval()
    x_q = torch.randn(1, 3, 2, 2, 16)       # grid=(3,2,2), L=12
    x_other = torch.randn(1, 2, 2, 3, 16)   # grid=(2,2,3), L=12 (mismatched grid!)
    all_true = torch.ones(12, 12, dtype=torch.bool)
    causal_12 = torch.tril(torch.ones(12, 12, dtype=torch.bool))

    with torch.no_grad():
        _, (_, v_other_grid) = attn_dense_c(x_other, is_causal=True, return_kv=True)
        # Retaining ONLY `k_ret` under `aot_eager` MUST still reject causal mask with mismatched V0 grid!
        c_dense_k_only = torch.compile(
            lambda inp, msk, vr: attn_dense_nc(
                inp, is_causal=False, attn_mask=msk, v0_resid=vr, v_resid_lambda=0.5, return_kv=True
            )[1][0],
            backend="aot_eager",
            fullgraph=True,
        )
        k_ok = c_dense_k_only(x_q, all_true, v_other_grid)
        assert k_ok.shape == (1, 12, 2, 8)
        with pytest.raises(ValueError):
            c_dense_k_only(x_q, causal_12, v_other_grid)

        # Direct `_forward_from_qkv(..., packed_topk=True)` with mismatched packed_topk V0 geometry
        # returning ONLY `k_ret` under `aot_eager` MUST also reject causal masks!
        # Grid (3, 2, 2) with k=2 -> L_kv = 4 + 2*(1+2) = 10; Grid (2, 2, 3) with k=2 -> L_kv = 6 + 1*(2+2) = 10!
        attn_topk_nc = a3d.FlashAttention3D(
            16,
            n_heads=2,
            n_kv_heads=2,
            head_dim=8,
            use_3d_rope=False,
            is_causal=False,
            asym_kv_pool=True,
            asym_kv_stride=2,
            asym_kv_min_hw=1,
            asym_kv_topk_k=2,
        ).eval()
        attn_topk_c2 = a3d.FlashAttention3D(
            16,
            n_heads=2,
            n_kv_heads=2,
            head_dim=8,
            use_3d_rope=False,
            is_causal=True,
            asym_kv_pool=True,
            asym_kv_stride=2,
            asym_kv_min_hw=1,
            asym_kv_topk_k=2,
        ).eval()
        _, (_, v_packed_other) = attn_topk_c2(x_other, is_causal=True, salience_map=x_other[..., 0], return_kv=True)
        q_f = torch.randn(1, 12, 16)
        k_f = torch.randn(1, 10, 16)
        v_f = torch.randn(1, 10, 16)
        all_true_12x10 = torch.ones(12, 10, dtype=torch.bool)
        causal_12x10 = attn_topk_nc.asym_topk_causal_mask((3, 2, 2), 0, q_f.device)

        c_topk_k_only = torch.compile(
            lambda qf, kf, vf, msk, vr: attn_topk_nc._forward_from_qkv(
                qf,
                kf,
                vf,
                B=1,
                L=12,
                thw=(3, 2, 2),
                is_5d=False,
                is_causal=False,
                attn_mask=msk,
                v0_resid=vr,
                packed_topk=True,
                v_resid_lambda=0.5,
                return_kv=True,
            )[1][0],
            backend="aot_eager",
            fullgraph=True,
        )
        k_tok_ok = c_topk_k_only(q_f, k_f, v_f, all_true_12x10, v_packed_other)
        assert k_tok_ok.shape == (1, 10, 2, 8)
        with pytest.raises(ValueError):
            c_topk_k_only(q_f, k_f, v_f, causal_12x10, v_packed_other)
