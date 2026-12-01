"""Wave-25 CPU Verification Tests for `wave25_rope_corr_fix.patch` (`128M-P1-01` & `128M-P1-05`)."""
from __future__ import annotations

import gc
from unittest.mock import patch
import pytest
import torch
import torch.nn.functional as F

from src.models import (
    MemoryBankAttentionPropagatorDiscMFCorr16,
    MemoryBankAttentionPropagatorMFCorr16,
    MemoryBankAttentionPropagatorMemQuality,
    MemoryBankAttentionPropagatorMemV3,
    MemoryBankAttentionPropagatorMultiMask,
    MemoryBankAttentionPropagatorObjPtr,
    MemoryBankAttentionPropagatorS8Corr,
    build_distill_vos_model,
)
from src.models.st_blocks import (
    CausalSTAsymKVAttentionBlock,
    CausalSTAttentionBlock,
    CausalSTGatedDeltaNetBlock,
    _SPATIAL_ROPE_ANGLES_CACHE,
    _get_shared_spatial_rope_angles,
    _rotate_half_2axis,
    _rotate_half_3axis,
    _split_3d_rope_dims,
    build_3d_rope_cos_sin,
)


def test_128m_p1_01_orthogonal_rope_norm_and_relative_invariance():
    """Verify legacy `rope_orthogonal=False` preservation AND exact orthogonality + relative invariance when `True`."""
    device = torch.device("cpu")
    head_dim = 64
    d_t, d_y, d_x = _split_3d_rope_dims(head_dim)
    t_pos = torch.tensor([0.0, 1.0, 5.0, 13.0])

    # 1. Legacy (default False) preserves historical behavior (non-orthogonal ||R(t=1) e_0|| ~= 0.5403)
    c_leg, s_leg = build_3d_rope_cos_sin(t_pos, 4, 6, head_dim, device, torch.float32, rope_orthogonal=False)
    e0 = torch.zeros(1, 1, 1, head_dim)
    e0[..., 0] = 1.0
    idx_t1 = 1 * 24  # t=1, y=0, x=0
    rot_e0_leg = e0 * c_leg[idx_t1] + _rotate_half_3axis(e0, d_t, d_y, d_x) * s_leg[idx_t1]
    assert abs(float(rot_e0_leg.norm().item()) - 0.5403023) < 1e-4

    # 2. Orthogonal (`rope_orthogonal=True`): exact L2 norm preservation + exact relative invariance for 3D RoPE!
    c_ort, s_ort = build_3d_rope_cos_sin(t_pos, 4, 6, head_dim, device, torch.float32, rope_orthogonal=True)
    rot_e0_ort = e0 * c_ort[idx_t1] + _rotate_half_3axis(e0, d_t, d_y, d_x) * s_ort[idx_t1]
    assert abs(float(rot_e0_ort.norm().item()) - 1.0) < 1e-6

    torch.manual_seed(2501)
    q = torch.randn(2, c_ort.shape[0], 4, head_dim)
    k = torch.randn(2, c_ort.shape[0], 4, head_dim)
    q_r = q * c_ort[None, :, None, :] + _rotate_half_3axis(q, d_t, d_y, d_x) * s_ort[None, :, None, :]
    k_r = k * c_ort[None, :, None, :] + _rotate_half_3axis(k, d_t, d_y, d_x) * s_ort[None, :, None, :]
    assert (q_r.norm(dim=-1) - q.norm(dim=-1)).abs().max().item() < 1e-5
    assert (k_r.norm(dim=-1) - k.norm(dim=-1)).abs().max().item() < 1e-5

    # Exact relative position invariance: (R(t1,y1,x1) u)^T (R(t2,y2,x2) v) == u^T (R(t2-t1,y2-y1,x2-x1) v)
    u = torch.randn(8, head_dim)
    v = torch.randn(8, head_dim)
    # Pick p1 = (t=1, y=1, x=2) -> flat index 1*24 + 1*6 + 2 = 32; p2 = (t=5, y=3, x=5) -> flat index 2*24 + 3*6 + 5 = 71
    i1, i2 = 1 * 24 + 1 * 6 + 2, 2 * 24 + 3 * 6 + 5
    ru = u * c_ort[i1] + _rotate_half_3axis(u, d_t, d_y, d_x) * s_ort[i1]
    rv = v * c_ort[i2] + _rotate_half_3axis(v, d_t, d_y, d_x) * s_ort[i2]
    dot_abs = (ru * rv).sum(dim=-1)
    # Relative shift (dt=4, dy=2, dx=3)
    c_rel, s_rel = build_3d_rope_cos_sin(torch.tensor([4.0]), 4, 6, head_dim, device, torch.float32, rope_orthogonal=True)
    i_rel = 2 * 6 + 3
    rv_rel = v * c_rel[i_rel] + _rotate_half_3axis(v, d_t, d_y, d_x) * s_rel[i_rel]
    dot_rel = (u * rv_rel).sum(dim=-1)
    assert (dot_abs - dot_rel).abs().max().item() < 2e-5

    # 3. 2D RoPE (G_st) orthogonality + separate cache isolation!
    _SPATIAL_ROPE_ANGLES_CACHE.clear()
    ang_leg = _get_shared_spatial_rope_angles(5, 7, 32, 32, device, rope_orthogonal=False)
    ang_ort = _get_shared_spatial_rope_angles(5, 7, 32, 32, device, rope_orthogonal=True)
    assert len(_SPATIAL_ROPE_ANGLES_CACHE) == 2
    assert (ang_leg - ang_ort).abs().max().item() > 0.1
    v2 = torch.randn(3, 35, 4, 64)
    v2_r = v2 * ang_ort.cos()[None, :, None, :] + _rotate_half_2axis(v2, 32, 32) * ang_ort.sin()[None, :, None, :]
    assert (v2_r.norm(dim=-1) - v2.norm(dim=-1)).abs().max().item() < 1e-5

    # 4. Block-level clip == streaming parity with rope_orthogonal=True on A_st, G_st, A_asym
    for blk in (
        CausalSTAttentionBlock(dim=128, num_heads=2, ref_thw=(4, 4, 6), window_t=4, num_registers=4, rope_orthogonal=True).eval(),
        CausalSTGatedDeltaNetBlock(dim=128, num_heads=2, ref_hw=(4, 6), rope_orthogonal=True).eval(),
        CausalSTAsymKVAttentionBlock(dim=128, num_heads=2, ref_thw=(4, 4, 6), window_t=4, kv_stride=2, num_registers=4, rope_orthogonal=True).eval(),
    ):
        assert blk.rope_orthogonal is True
        x = torch.randn(1, 4, 4, 6, 128)
        r = torch.randn(1, 4, 4, 128)
        with torch.no_grad():
            xc, rc = blk.forward_clip(x, regs=r)
            st = blk.init_state(1, 4, 6, device, torch.float32)
            xs = []
            for ti in range(4):
                xt, rt, st = blk.forward_step(x[:, ti], st, regs_frame=r[:, ti])
                xs.append(xt)
            assert (torch.stack(xs, dim=1) - xc).abs().max().item() < 2e-5


def test_128m_p1_01_s8corr_orthrope_model_parity_causality_stream_and_tbptt():
    """Verify `vid_vit5_s8_sprint_s8corr_orthrope_128m`: 0 extra params, exact causality, clip==stream, TBPTT 0 unused."""
    b, t, k, h, w = 2, 4, 2, 66, 102
    torch.manual_seed(2502)
    m_leg = build_distill_vos_model("vid_vit5_s8_sprint_s8corr_128m", ref_hw=(64, 96), ref_t=4, window_t=4).eval()
    m_ort = build_distill_vos_model("vid_vit5_s8_sprint_s8corr_orthrope_128m", ref_hw=(64, 96), ref_t=4, window_t=4).eval()

    assert m_ort.arch_name == "vid_vit5_s8_sprint_s8corr_orthrope_128m"
    assert sum(p.numel() for p in m_ort.parameters()) == sum(p.numel() for p in m_leg.parameters()) == 128_960_252
    assert m_leg.backbone.rope_orthogonal is False
    assert m_ort.backbone.rope_orthogonal is True
    for blk in m_ort.backbone.blocks:
        if hasattr(blk, "rope_orthogonal"):
            assert blk.rope_orthogonal is True
    for blk in m_leg.backbone.blocks:
        if hasattr(blk, "rope_orthogonal"):
            assert blk.rope_orthogonal is False

    # Same weights (with trained-scale ls1=0.5) -> clearly different output because RoPE is strictly orthogonal!
    m_ort.load_state_dict(m_leg.state_dict(), strict=True)
    with torch.no_grad():
        for mdl in (m_leg, m_ort):
            for blk in mdl.backbone.blocks:
                if hasattr(blk, "ls1"):
                    blk.ls1.fill_(0.5)
    frames = torch.randn(b, t, 3, h, w)
    pm = torch.zeros(b, t, k, h, w)
    pm[:, 0, 0, 8:30, 12:44] = 1.0
    pm[:, 1, 1, 28:58, 48:90] = 1.0
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[:, 0, 0] = hp[:, 1, 1] = True
    vo = torch.ones(b, k, dtype=torch.bool)

    with torch.no_grad():
        o_leg = m_leg(frames, pm, hp, valid_objects=vo)["logits"]
        o_ort = m_ort(frames, pm, hp, valid_objects=vo)["logits"]
        assert (o_leg - o_ort).abs().max().item() > 1e-2

        # Exact 0.0 causality
        frames_fut = frames.clone()
        frames_fut[:, 2:] = torch.randn_like(frames_fut[:, 2:])
        o_fut = m_ort(frames_fut, pm, hp, valid_objects=vo)["logits"]
        assert (o_ort[:, :2] - o_fut[:, :2]).abs().max().item() == 0.0

        # Clip == streaming parity on odd shape
        st = m_ort.init_streaming_state(b, k, h, w, torch.device("cpu"), torch.float32)
        s_outs = []
        for ti in range(t):
            lt, _, st = m_ort.streaming_step(frames[:, ti], pm[:, ti], hp[:, ti], st, valid_objects=vo)
            s_outs.append(lt)
        assert (torch.stack(s_outs, dim=1) - o_ort).abs().max().item() < 5e-4

    # Pre-entry TBPTT 0 unused grads
    m_ort.train()
    m_ort.zero_grad(set_to_none=True)
    o_pre = m_ort(frames[:, :2], torch.zeros_like(pm[:, :2]), torch.zeros_like(hp[:, :2]), valid_objects=vo, return_aux=True, return_carry=True)
    o_pre["logits"].square().mean().backward()
    unused = [n for n, p in m_ort.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == [], f"orthrope pre-entry TBPTT unused params: {unused[:8]}"
    del m_leg, m_ort
    gc.collect()


def test_128m_p1_05_highres_corr_cap_area_s16_native_preservation():
    """Verify `128M-P1-05`: at 768x1024 (h16=48,w16=64 > max_corr_tokens=2048 -> hc=24,wc=32), an 8x8 object keeps native area_s16=0.25 >= 0.20."""
    # Construct a tiny dummy decoder returning exact logits for an 8x8 foreground patch inside 768x1024!
    class _FixedLogitDecoder(torch.nn.Module):
        accepts_flow_prior = False
        supports_s8_corr = False
        supports_multimask = False

        def __init__(self, target_mask: torch.Tensor, multimask: bool = False) -> None:
            super().__init__()
            self.target_mask = target_mask
            self.supports_multimask = multimask

        def forward(self, readout, f16, p8, p4, out_hw, return_aux=False, **kwargs):
            b, k = readout.shape[:2]
            # Logit +10 on 8x8 fg, -10 elsewhere -> softmax prob ~ 1.0 on fg, 0.0 elsewhere
            obj_logits = torch.where(self.target_mask > 0.5, 10.0, -10.0).expand(b, k, out_hw[0], out_hw[1])
            if self.supports_multimask:
                h4, w4 = p4.shape[-2], p4.shape[-1]
                mm = torch.full((b, k, 3, h4, w4), -10.0, device=readout.device)
                mm[:, :, :, :2, :2] = 10.0
                return obj_logits, None, mm
            return obj_logits, None

    class _ZeroMaskEnc(torch.nn.Module):
        def forward(self, f16_bk, m_bk, other_bk, comp_fg_mask=None):
            return torch.zeros_like(f16_bk)

    h, w = 768, 1024
    h16, w16 = 48, 64  # 3072 > 2048 -> corr cap halves grid to hc=24, wc=32 (4x fewer corr tokens!)
    d = 32
    target_mask = torch.zeros(1, 1, h, w)
    target_mask[:, :, 16:24, 16:24] = 1.0  # Exact 8x8 pixel object -> native area_s16 = 64 / 256 = 0.25 >= 0.20!

    f16 = torch.zeros(1, d, h16, w16)
    p8 = torch.zeros(1, d, h16 * 2, w16 * 2)
    p4 = torch.zeros(1, d, h16 * 4, w16 * 4)
    vo = torch.ones(1, 1, dtype=torch.bool)
    hp_t0 = torch.ones(1, 1, dtype=torch.bool)
    hp_t1 = torch.zeros(1, 1, dtype=torch.bool)
    enc = _ZeroMaskEnc()

    prop_specs = [
        (MemoryBankAttentionPropagatorMFCorr16(mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=2, corr_dim=16, max_corr_tokens=2048), False),
        (MemoryBankAttentionPropagatorDiscMFCorr16(mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=2, corr_dim=16, disc_dim=16, max_corr_tokens=2048), False),
        (MemoryBankAttentionPropagatorObjPtr(mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=2, corr_dim=16, disc_dim=16, max_corr_tokens=2048, num_recent_ptrs=2, num_long_ptrs=2), False),
        (MemoryBankAttentionPropagatorMemQuality(mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=2, corr_dim=16, disc_dim=16, max_corr_tokens=2048, num_recent_ptrs=2, num_long_ptrs=2), False),
        (MemoryBankAttentionPropagatorMultiMask(mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=2, corr_dim=16, disc_dim=16, max_corr_tokens=2048, num_recent_ptrs=2, num_long_ptrs=2), True),
        (MemoryBankAttentionPropagatorMemV3(mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=2, corr_dim=16, disc_dim=16, max_corr_tokens=2048, num_recent_ptrs=2, num_long_ptrs=2), False),
        (MemoryBankAttentionPropagatorS8Corr(mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=2, corr_dim=16, disc_dim=16, max_corr_tokens=2048, num_recent_ptrs=2, num_long_ptrs=2, p8_dim=d, corr_s8_dim=8), False),
    ]
    for prop, is_mm in prop_specs:
        prop.eval()
        dec = _FixedLogitDecoder(target_mask, multimask=is_mm)
        st = prop.init_state(1, 1, h16, w16, torch.device("cpu"), torch.float32)
        with torch.no_grad():
            # Frame 0: prompt
            _, _, _, st = prop.step_from_features(
                f16=f16, p8=p8, p4=p4, out_hw=(h, w), prompt_mask=target_mask, has_prompt=hp_t0,
                valid_objects=vo, state=st, mask_encoder=enc, mask_decoder=dec, return_aux=False,
            )
            # Frame 1: online non-prompt with exact 8x8 object -> MUST be confident visible (prev_vis_age == 0, NOT 1!)
            _, _, _, st1 = prop.step_from_features(
                f16=f16, p8=p8, p4=p4, out_hw=(h, w), prompt_mask=None, has_prompt=hp_t1,
                valid_objects=vo, state=st, mask_encoder=enc, mask_decoder=dec, return_aux=False,
            )
        assert int(st1.corr_state.prev_vis_age[0, 0].item()) == 0, (
            f"{type(prop).__name__} rejected valid 8x8 object at 768x1024 (128M-P1-05): prev_vis_age={st1.corr_state.prev_vis_age}"
        )


def test_w25_carbon_1_asymkv_orthrope_all_head_dims_and_invalid_raises():
    """W25-CARBON-1: CausalSTAsymKVAttentionBlock uses _split_3d_rope_dims for exact orthogonality across all 8 head_dims."""
    device = torch.device("cpu")
    for hd in (16, 24, 32, 40, 48, 56, 64, 72):
        blk = CausalSTAsymKVAttentionBlock(
            dim=hd * 2, num_heads=2, ref_thw=(4, 4, 6), window_t=4, kv_stride=2, num_registers=4, rope_orthogonal=True
        ).eval()
        assert (blk.d_t, blk.d_y, blk.d_x) == _split_3d_rope_dims(hd)
        c, s = build_3d_rope_cos_sin(torch.tensor([0.0, 1.0, 5.0]), 4, 6, hd, device, torch.float32, rope_orthogonal=True)
        torch.manual_seed(2560 + hd)
        x = torch.randn(2, c.shape[0], 2, hd)
        x_rot = blk._apply_rope(x, c[None, :, None, :], s[None, :, None, :])
        assert (x_rot.norm(dim=-1) - x.norm(dim=-1)).abs().max().item() < 1e-5

        u = torch.randn(1, 1, 2, hd)
        v = torch.randn(1, 1, 2, hd)
        i1, i2 = 1 * 24 + 1 * 6 + 2, 2 * 24 + 3 * 6 + 5
        ru = blk._apply_rope(u, c[i1 : i1 + 1][None, :, None, :], s[i1 : i1 + 1][None, :, None, :])
        rv = blk._apply_rope(v, c[i2 : i2 + 1][None, :, None, :], s[i2 : i2 + 1][None, :, None, :])
        c_rel, s_rel = build_3d_rope_cos_sin(torch.tensor([4.0]), 4, 6, hd, device, torch.float32, rope_orthogonal=True)
        i_rel = 2 * 6 + 3
        rv_rel = blk._apply_rope(v, c_rel[i_rel : i_rel + 1][None, :, None, :], s_rel[i_rel : i_rel + 1][None, :, None, :])
        assert ((ru * rv).sum(dim=-1) - (u * rv_rel).sum(dim=-1)).abs().max().item() < 2e-5

    # Invalid head_dim % 8 != 0 (e.g. 20) must raise ValueError immediately in __init__
    with pytest.raises(ValueError, match="multiple of 8"):
        CausalSTAsymKVAttentionBlock(dim=40, num_heads=2, ref_thw=(4, 4, 6), window_t=4, kv_stride=2, rope_orthogonal=True)


def test_w25_carbon_2_generalized_orthrope_alias_and_arch_name_canonicalization():
    """W25-CARBON-2: Any *_128m built with rope_orthogonal=True canonicalizes arch_name and reloads bit-identically."""
    torch.manual_seed(2561)
    m_orig = build_distill_vos_model(
        "vid_vit5_s8_sprint_reidptr_128m", ref_hw=(64, 96), ref_t=2, window_t=2, drop_path_rate=0.0, rope_orthogonal=True
    ).eval()
    assert m_orig.backbone.rope_orthogonal is True
    assert m_orig.arch_name == "vid_vit5_s8_sprint_reidptr_orthrope_128m"
    with torch.no_grad():
        for blk in m_orig.backbone.blocks:
            if hasattr(blk, "ls1"):
                blk.ls1.fill_(0.5)

    # Reload strictly via canonicalized arch_name (as load_ensemble_member / model_soup do)
    m_reload = build_distill_vos_model(
        m_orig.arch_name, ref_hw=(64, 96), ref_t=2, window_t=2, drop_path_rate=0.0
    ).eval()
    assert m_reload.backbone.rope_orthogonal is True
    assert m_reload.arch_name == "vid_vit5_s8_sprint_reidptr_orthrope_128m"
    m_reload.load_state_dict(m_orig.state_dict(), strict=True)

    frames = torch.randn(1, 2, 3, 64, 96)
    pm = torch.zeros(1, 2, 1, 64, 96)
    pm[:, 0, 0, 8:28, 12:40] = 1.0
    hp = torch.tensor([[[True], [False]]])
    vo = torch.ones(1, 1, dtype=torch.bool)
    with torch.no_grad():
        l1 = m_orig(frames, pm, hp, valid_objects=vo)["logits"]
        l2 = m_reload(frames, pm, hp, valid_objects=vo)["logits"]
    assert float((l1 - l2).abs().max().item()) == 0.0
    del m_orig, m_reload
    gc.collect()


def test_w25_carbon_3_objptr_single_area_interp_and_mfcorr_zero_interp():
    """W25-CARBON-3: ObjPtr executes high-res mode='area' once per step; MFCorr16/DiscMFCorr16 execute zero."""
    class _DummyDec(torch.nn.Module):
        accepts_flow_prior = False
        supports_s8_corr = False
        supports_multimask = False

        def forward(self, readout, f16, p8, p4, out_hw, return_aux=False, **kwargs):
            b, k = readout.shape[:2]
            return torch.zeros((b, k, out_hw[0], out_hw[1]), device=readout.device), None

    class _DummyEnc(torch.nn.Module):
        def forward(self, f16_bk, m_bk, other_bk, comp_fg_mask=None):
            return torch.zeros_like(f16_bk)

    h, w, h16, w16, d = 768, 1024, 48, 64, 32
    f16 = torch.zeros(1, d, h16, w16)
    p8 = torch.zeros(1, d, h16 * 2, w16 * 2)
    p4 = torch.zeros(1, d, h16 * 4, w16 * 4)
    vo = torch.ones(1, 2, dtype=torch.bool)
    pm = torch.zeros(1, 2, h, w)
    pm[:, :, 16:32, 16:32] = 1.0

    for prop, expected_calls in (
        (MemoryBankAttentionPropagatorMFCorr16(mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=2, corr_dim=16, max_corr_tokens=2048), 0),
        (MemoryBankAttentionPropagatorDiscMFCorr16(mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=2, corr_dim=16, disc_dim=16, max_corr_tokens=2048), 0),
        (MemoryBankAttentionPropagatorObjPtr(mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=2, corr_dim=16, disc_dim=16, max_corr_tokens=2048, num_recent_ptrs=2, num_long_ptrs=2), 1),
    ):
        prop.eval()
        st = prop.init_state(1, 2, h16, w16, torch.device("cpu"), torch.float32)
        with torch.no_grad():
            _, _, _, st = prop.step_from_features(
                f16=f16, p8=p8, p4=p4, out_hw=(h, w), prompt_mask=pm,
                has_prompt=torch.ones(1, 2, dtype=torch.bool), valid_objects=vo,
                state=st, mask_encoder=_DummyEnc(), mask_decoder=_DummyDec(),
            )
            calls = []
            orig_interp = F.interpolate

            def _spy(inp, *args, **kwargs):
                size = kwargs.get("size", args[0] if args else None)
                if kwargs.get("mode") == "area" and size == (h16, w16) and tuple(inp.shape[-2:]) == (h, w):
                    calls.append(inp.shape)
                return orig_interp(inp, *args, **kwargs)

            with patch.object(F, "interpolate", side_effect=_spy):
                prop.step_from_features(
                    f16=f16, p8=p8, p4=p4, out_hw=(h, w), prompt_mask=None,
                    has_prompt=torch.zeros(1, 2, dtype=torch.bool), valid_objects=vo,
                    state=st, mask_encoder=_DummyEnc(), mask_decoder=_DummyDec(),
                )
        assert len(calls) == expected_calls, (
            f"{type(prop).__name__}: expected {expected_calls} high-res mode='area' calls, got {len(calls)}"
        )
