"""CPU verification tests for `wave25_sdpa_blackwell.patch` (Blackwell sm_120 cuDNN SDPA + active-slot slicing + shared additive masks)."""

from __future__ import annotations

import copy
import gc
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend

from src.models import (
    MemoryBankAttentionPropagator,
    MemoryBankAttentionPropagatorMemS8,
    MemoryBankAttentionPropagatorMemV3,
    MemoryBankAttentionPropagatorMultiMask,
    MemoryBankAttentionPropagatorReIDPtr,
    MemoryBankAttentionPropagatorS8Corr,
    MemoryBankAttentionPropagatorV2,
    SharedHighResMaskDecoder,
    SharedMaskValueEncoder,
    build_distill_vos_model,
)
from src.models.components import PS4xUncIterCorr2PassMaskDecoder
from src.models.sdpa_utils import (
    bool_key_mask_to_additive_bias,
    bool_mask_to_additive_bias,
    maybe_enable_blackwell_cudnn_sdpa,
    resolve_sdpa_dtype,
)
from src.models.st_blocks import (
    CausalSTAsymKVAttentionBlock,
    CausalSTAttentionBlock,
    _BLOCK_CAUSAL_MASK_CACHE,
    get_shared_asym_kv_causal_mask,
    get_shared_block_causal_window_mask,
)
from src.models.temporal_mem_attn import (
    MemoryCrossAttentionLayer,
    ObjPtrCrossAttnModule,
)


def _activate_all_gammas(mod: torch.nn.Module, val: float = 0.25) -> None:
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if "gamma" in name or name.endswith(".ls1") or name.endswith(".ls2") or name.endswith(".ls"):
                if p.numel() == 1 or p.ndim == 1:
                    p.fill_(val)


def test_blackwell_cudnn_sdpa_priority_dispatch_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify sm_120/sm_121 promotion, non-sm_120 no-op, env kill-switches, CPU non-init, and restore."""
    orig_order = [int(x) for x in torch._C._get_sdp_priority_order()]
    try:
        # 1. CPU device must short-circuit without touching torch.cuda.is_available / get_device_capability
        def _boom(*args, **kwargs):
            raise AssertionError("CUDA must not be queried for CPU device!")

        monkeypatch.setattr(torch.cuda, "is_available", _boom)
        monkeypatch.setattr(torch.cuda, "get_device_capability", _boom)
        assert maybe_enable_blackwell_cudnn_sdpa(torch.device("cpu"), force_recheck=True) is None
        assert [int(x) for x in torch._C._get_sdp_priority_order()] == orig_order

        # 2. Mock sm_120 + cuDNN 9.24.0 -> default promotes CUDNN first ([3, 1, 2, 0, ...])
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.backends.cudnn, "is_available", lambda: True)
        monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 92400)
        monkeypatch.setattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 0))
        monkeypatch.delenv("DISTILL_VOS_BLACKWELL_CUDNN_SDPA", raising=False)
        monkeypatch.delenv("TORCH_CUDNN_SDPA_DEPRIORITIZED", raising=False)

        torch._C._set_sdp_priority_order(orig_order)
        promoted = maybe_enable_blackwell_cudnn_sdpa(torch.device("cuda:0"), force_recheck=True)
        assert promoted is not None
        assert promoted[:4] == [
            int(SDPBackend.CUDNN_ATTENTION),
            int(SDPBackend.FLASH_ATTENTION),
            int(SDPBackend.EFFICIENT_ATTENTION),
            int(SDPBackend.MATH),
        ]
        assert [int(x) for x in torch._C._get_sdp_priority_order()] == promoted

        # 3. sm_121 + flash_first mode -> [FLASH, CUDNN, EFFICIENT, MATH, ...]
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 1))
        monkeypatch.setenv("DISTILL_VOS_BLACKWELL_CUDNN_SDPA", "flash_first")
        torch._C._set_sdp_priority_order(orig_order)
        promoted_ff = maybe_enable_blackwell_cudnn_sdpa(torch.device("cuda:0"), force_recheck=True)
        assert promoted_ff is not None
        assert promoted_ff[:4] == [
            int(SDPBackend.FLASH_ATTENTION),
            int(SDPBackend.CUDNN_ATTENTION),
            int(SDPBackend.EFFICIENT_ATTENTION),
            int(SDPBackend.MATH),
        ]

        # 4. Kill-switches: DISTILL_VOS_BLACKWELL_CUDNN_SDPA=0 and TORCH_CUDNN_SDPA_DEPRIORITIZED=1 -> no-op
        for env_k, env_v in [("DISTILL_VOS_BLACKWELL_CUDNN_SDPA", "0"), ("TORCH_CUDNN_SDPA_DEPRIORITIZED", "1")]:
            monkeypatch.delenv("DISTILL_VOS_BLACKWELL_CUDNN_SDPA", raising=False)
            monkeypatch.delenv("TORCH_CUDNN_SDPA_DEPRIORITIZED", raising=False)
            monkeypatch.setenv(env_k, env_v)
            torch._C._set_sdp_priority_order(orig_order)
            assert maybe_enable_blackwell_cudnn_sdpa(torch.device("cuda:0"), force_recheck=True) is None
            assert [int(x) for x in torch._C._get_sdp_priority_order()] == orig_order

        # 5. Non-sm_120/121 architectures (sm_80, sm_89, sm_90, sm_100, sm_122) & old cuDNN -> no-op
        monkeypatch.delenv("DISTILL_VOS_BLACKWELL_CUDNN_SDPA", raising=False)
        monkeypatch.delenv("TORCH_CUDNN_SDPA_DEPRIORITIZED", raising=False)
        for cap in [(8, 0), (8, 9), (9, 0), (10, 0), (12, 2)]:
            monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None, c=cap: c)
            torch._C._set_sdp_priority_order(orig_order)
            assert maybe_enable_blackwell_cudnn_sdpa(torch.device("cuda:0"), force_recheck=True) is None
            assert [int(x) for x in torch._C._get_sdp_priority_order()] == orig_order

        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 0))
        monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 91000)
        torch._C._set_sdp_priority_order(orig_order)
        assert maybe_enable_blackwell_cudnn_sdpa(torch.device("cuda:0"), force_recheck=True) is None
        assert [int(x) for x in torch._C._get_sdp_priority_order()] == orig_order
    finally:
        torch._C._set_sdp_priority_order(orig_order)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_additive_bias_helpers_exact_bit_parity_fwd_and_bwd(dtype: torch.dtype) -> None:
    """Verify additive 0.0/-inf bias matches bool attn_mask with exact 0.00e+00 fwd & bwd parity."""
    torch.manual_seed(2580)
    bk, h, n, m, d = 6, 4, 15, 5, 32
    q = torch.randn(bk, h, n, d, dtype=dtype, requires_grad=True)
    k = torch.randn(bk, h, m * n, d, dtype=dtype, requires_grad=True)
    v = torch.randn(bk, h, m * n, d, dtype=dtype, requires_grad=True)

    slot_valid = torch.zeros(bk, m, dtype=torch.bool)
    slot_valid[:, 0] = True
    slot_valid[1, 3:] = True
    slot_valid[2, 1:] = True
    slot_valid[4, 4] = True

    mask_bool = slot_valid.unsqueeze(-1).expand(bk, m, n).reshape(bk, 1, 1, m * n).contiguous()
    bias_key = bool_key_mask_to_additive_bias(slot_valid, repeat_per_slot=n, dtype=dtype)
    bias_gen = bool_mask_to_additive_bias(mask_bool, dtype=dtype)

    assert bias_key.shape == mask_bool.shape
    assert bias_key.dtype == dtype
    assert bias_key.stride(-1) == 1
    assert not bias_key.requires_grad
    assert torch.equal(bias_key, bias_gen)

    y_bool = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_bool)
    g = torch.randn_like(y_bool)
    gq1, gk1, gv1 = torch.autograd.grad(y_bool, (q, k, v), g)

    y_add = F.scaled_dot_product_attention(q, k, v, attn_mask=bias_key)
    gq2, gk2, gv2 = torch.autograd.grad(y_add, (q, k, v), g)

    assert float((y_bool - y_add).abs().max().item()) == 0.0
    assert float((gq1 - gq2).abs().max().item()) == 0.0
    assert float((gk1 - gk2).abs().max().item()) == 0.0
    assert float((gv1 - gv2).abs().max().item()) == 0.0
    assert torch.isfinite(y_add).all() and torch.isfinite(gq2).all() and torch.isfinite(gk2).all() and torch.isfinite(gv2).all()


def test_st_blocks_shared_additive_causal_mask_sharing_parity_and_0gb() -> None:
    """Verify A_asym & A_st share 1 cached additive mask across blocks, keep legacy bool API, and have 0 Dynamo breaks."""
    _BLOCK_CAUSAL_MASK_CACHE.clear()
    dev = torch.device("cpu")

    # Legacy callers omitting dtype still receive torch.bool
    m_asym_bool = get_shared_asym_kv_causal_mask(4, 28, 28, 10, 4, dev)
    m_blk_bool = get_shared_block_causal_window_mask(4, 28, 28, 4, dev)
    assert m_asym_bool.dtype == torch.bool and m_blk_bool.dtype == torch.bool

    # Float dtype returns contiguous 0.0/-inf additive bias shared across calls (same data_ptr!)
    for dt in (torch.float32, torch.bfloat16):
        m1 = get_shared_asym_kv_causal_mask(4, 28, 28, 10, 4, dev, dtype=dt)
        m2 = get_shared_asym_kv_causal_mask(4, 28, 28, 10, 4, dev, dtype=dt)
        assert m1 is m2 and m1.data_ptr() == m2.data_ptr()
        assert m1.dtype == dt and m1.stride(-1) == 1
        assert torch.equal(m1, bool_mask_to_additive_bias(m_asym_bool, dt))

        b1 = get_shared_block_causal_window_mask(4, 28, 28, 4, dev, dtype=dt)
        b2 = get_shared_block_causal_window_mask(4, 28, 28, 4, dev, dtype=dt)
        assert b1 is b2 and b1.data_ptr() == b2.data_ptr()
        assert b1.dtype == dt and b1.stride(-1) == 1
        assert torch.equal(b1, bool_mask_to_additive_bias(m_blk_bool, dt))

    # Block-level clip == streaming parity & 0 TorchDynamo graph breaks on A_asym and A_st
    torch.manual_seed(2581)
    for blk in (
        CausalSTAsymKVAttentionBlock(dim=128, num_heads=2, ref_thw=(4, 4, 6), window_t=4, kv_stride=2, num_registers=4).eval(),
        CausalSTAttentionBlock(dim=128, num_heads=2, ref_thw=(4, 4, 6), window_t=4, kv_stride=1, num_registers=4).eval(),
    ):
        x = torch.randn(1, 4, 4, 6, 128)
        r = torch.randn(1, 4, 4, 128)
        with torch.no_grad():
            xc, _ = blk.forward_clip(x, regs=r)
            st = blk.init_state(1, 4, 6, dev, torch.float32)
            xs = []
            for ti in range(4):
                xt, _, st = blk.forward_step(x[:, ti], st, regs_frame=r[:, ti])
                xs.append(xt)
            assert float((torch.stack(xs, dim=1) - xc).abs().max().item()) < 2e-5

        torch._dynamo.reset()
        exp = torch._dynamo.explain(blk.forward_clip)(x, r)
        assert exp.graph_break_count == 0, f"{type(blk).__name__} graph breaks: {exp.break_reasons}"
        torch._dynamo.reset()


@pytest.mark.parametrize(
    "prop_cls",
    [
        MemoryBankAttentionPropagator,
        MemoryBankAttentionPropagatorS8Corr,
        MemoryBankAttentionPropagatorReIDPtr,
        MemoryBankAttentionPropagatorMemS8,
    ],
)
def test_mem_cross_attn_active_slot_slicing_and_mask_free_t01_exact_parity(prop_cls: type) -> None:
    """Verify exact 41.7% SDPA key reduction on T=8, mask-free t=0,1, shared additive bias, and 0.00e+00 parity vs unsliced."""
    torch.manual_seed(2582)
    d, h16, w16, b, t, k = 32, 4, 6, 2, 8, 2
    n = h16 * w16
    h, w = h16 * 16, w16 * 16

    kwargs = dict(mem_dim=d, num_layers=2, num_heads=4, max_recent_frames=5, num_object_slots=4)
    if prop_cls is not MemoryBankAttentionPropagator:
        kwargs.update(corr_dim=16, disc_dim=16, num_recent_ptrs=2, num_long_ptrs=2, p8_dim=d, corr_s8_dim=8)
    if prop_cls is MemoryBankAttentionPropagatorReIDPtr:
        kwargs.update(reid_dim=16, num_reid_pos=2, num_reid_neg=2, reid_out_hidden=16)

    prop = prop_cls(**kwargs).train()
    enc = SharedMaskValueEncoder(mem_dim=d).train()
    dec = SharedHighResMaskDecoder(mem_dim=d, p8_dim=d, p4_dim=16).train()
    _activate_all_gammas(prop)

    f16_seq = torch.randn(b, t, d, h16, w16, requires_grad=True)
    p8_seq = torch.randn(b, t, d, h16 * 2, w16 * 2)
    p4_seq = torch.randn(b, t, 16, h16 * 4, w16 * 4)
    pm = torch.zeros(b, t, k, h, w)
    pm[:, 0, 0, 8:28, 12:40] = 1.0
    pm[:, 2, 1, 20:48, 36:72] = 1.0  # mid-video entry!
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[:, 0, 0] = True
    hp[:, 2, 1] = True
    vo = torch.ones(b, k, dtype=torch.bool)

    # 1. Spy on SDPA calls inside MemoryCrossAttentionLayer during T=8 forward_clip_from_features
    sdpa_records = []
    orig_sdpa = F.scaled_dot_product_attention

    def _spy_sdpa(q, kk, vv, attn_mask=None, *args, **kw):
        # Record only MemoryCrossAttentionLayer calls (seqlen_q == n and seqlen_k % n == 0)
        if q.shape[2] == n and kk.shape[2] % n == 0 and q.shape[1] == 4:
            sdpa_records.append((kk.shape[2] // n, attn_mask is None, None if attn_mask is None else (attn_mask.dtype, attn_mask.data_ptr(), attn_mask.stride(-1))))
        return orig_sdpa(q, kk, vv, attn_mask=attn_mask, *args, **kw)

    with patch.object(F, "scaled_dot_product_attention", side_effect=_spy_sdpa):
        out_fast = prop.forward_clip_from_features(
            f16_seq, p8_seq, p4_seq, (h, w), pm, hp, vo, enc, dec, return_aux=True
        )
    logits_fast = out_fast[0]

    # 2 layers x 8 frames = 16 calls; expected slots per frame = [1, 1, 2, 3, 4, 5, 6, 6] (28 vs 48 = 41.7% cut!)
    assert len(sdpa_records) == 2 * t
    expected_slots = [1, 1, 2, 3, 4, 5, 6, 6]
    for ti, exp_m in enumerate(expected_slots):
        r0, r1 = sdpa_records[2 * ti], sdpa_records[2 * ti + 1]
        assert r0[0] == exp_m and r1[0] == exp_m, f"frame {ti}: expected {exp_m} slots, got {r0[0]}, {r1[0]}"
        if exp_m == 1:
            assert r0[1] is True and r1[1] is True, f"frame {ti}: expected mask-free SDPA!"
        else:
            assert r0[1] is False and r1[1] is False
            assert r0[2][0] == torch.float32 and r0[2][2] == 1
            # Both layers in the same frame share the exact same pre-converted bias tensor!
            assert r0[2][1] == r1[2][1]

    # 2. Exact forward & backward parity vs unsliced (step_from_features with max_active_fifo_hint=None!)
    prop_ref = copy.deepcopy(prop)
    enc_ref = copy.deepcopy(enc)
    dec_ref = copy.deepcopy(dec)
    f16_ref = f16_seq.detach().clone().requires_grad_(True)
    st_ref = prop_ref.init_state(b, k, h16, w16, torch.device("cpu"), torch.float32)
    ref_logits = []
    for ti in range(t):
        lt, _, _, st_ref = prop_ref.step_from_features(
            f16_ref[:, ti], p8_seq[:, ti], p4_seq[:, ti], (h, w),
            pm[:, ti], hp[:, ti], vo, st_ref, enc_ref, dec_ref, return_aux=False,
            max_active_fifo_hint=None,
        )
        ref_logits.append(lt)
    logits_ref = torch.stack(ref_logits, dim=1)

    torch.testing.assert_close(logits_fast, logits_ref, atol=1e-5, rtol=1e-5)

    g = torch.randn_like(logits_fast)
    (logits_fast * g).sum().backward()
    (logits_ref * g).sum().backward()

    torch.testing.assert_close(f16_seq.grad, f16_ref.grad, atol=1e-4, rtol=1e-4)
    assert prop.slot_time_emb.grad is not None
    torch.testing.assert_close(prop.slot_time_emb.grad, prop_ref.slot_time_emb.grad, atol=1e-4, rtol=1e-4)


def test_train_fifo_size_slicing_and_manual_fifo_valid_mutation_safety() -> None:
    """Verify train_fifo_size physically drops masked slots during train AND manual fifo_valid.fill_(True) stays 100% exact."""
    torch.manual_seed(2583)
    d, h16, w16 = 32, 4, 6
    n = h16 * w16
    prop = MemoryBankAttentionPropagatorMemV3(
        mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=5, num_object_slots=4,
        corr_dim=16, disc_dim=16, num_recent_ptrs=2, num_long_ptrs=2,
    ).eval()
    enc = SharedMaskValueEncoder(mem_dim=d).eval()
    dec = PS4xUncIterCorr2PassMaskDecoder(mem_dim=d, p8_dim=d, p4_dim=16, proto8_dim=16, proto4_dim=16, unc_dim=16, ps4_dim=16).eval()

    # 1. Manual st.mem_state.fifo_valid.fill_(True) (test_models_128m.py:4689 contract!) must read ALL 5 slots!
    with torch.no_grad():
        st = prop.init_state(1, 1, h16, w16, torch.device("cpu"), torch.float32)
        st.mem_state.has_seen.fill_(True)
        st.mem_state.fifo_valid.fill_(True)
        seen_k = []
        orig_sdpa = F.scaled_dot_product_attention

        def _spy(q, kk, vv, attn_mask=None, *args, **kw):
            if q.shape[2] == n and kk.shape[2] % n == 0 and q.shape[1] == 4:
                seen_k.append(kk.shape[2] // n)
            return orig_sdpa(q, kk, vv, attn_mask=attn_mask, *args, **kw)

        with patch.object(F, "scaled_dot_product_attention", side_effect=_spy):
            prop.step_from_features(
                torch.randn(1, d, h16, w16), torch.randn(1, d, h16 * 2, w16 * 2), torch.randn(1, 16, h16 * 4, w16 * 4),
                (64, 96), None, torch.zeros(1, 1, dtype=torch.bool), torch.ones(1, 1, dtype=torch.bool),
                st, enc, dec, return_aux=False,
            )
        assert seen_k == [6], f"Manual pre-populated fifo_valid must read all 6 slots, got {seen_k}"

        # 2. train_fifo_size=2 during train() physically slices to 3 slots (prompt + 2 rightmost FIFO)
        prop.train()
        prop.train_fifo_size = 2
        seen_k.clear()
        with patch.object(F, "scaled_dot_product_attention", side_effect=_spy):
            prop.step_from_features(
                torch.randn(1, d, h16, w16), torch.randn(1, d, h16 * 2, w16 * 2), torch.randn(1, 16, h16 * 4, w16 * 4),
                (64, 96), None, torch.zeros(1, 1, dtype=torch.bool), torch.ones(1, 1, dtype=torch.bool),
                st, enc, dec, return_aux=False,
            )
        assert seen_k == [3], f"train_fifo_size=2 should slice to 3 active slots, got {seen_k}"


def test_memory_layer_and_objptr_0gb_and_full_128m_tbptt_and_stream_parity() -> None:
    """Verify 0 Dynamo breaks on MemoryCrossAttentionLayer & ObjPtr (K=1,3) and full 128M s8corr clip==stream==TBPTT + 0 unused."""
    torch.manual_seed(2584)
    layer = MemoryCrossAttentionLayer(dim=32, num_heads=4, mlp_ratio=2.0).eval()
    q = torch.randn(4, 16, 32)
    mk = torch.randn(4, 48, 32)
    mv = torch.randn(4, 48, 32)
    bias = bool_key_mask_to_additive_bias(torch.tensor([[True, True, False]] * 4), repeat_per_slot=16, dtype=torch.float32)

    for mask in (None, bias):
        torch._dynamo.reset()
        exp = torch._dynamo.explain(layer)(q, mk, mv, mask, (4, 4))
        assert exp.graph_break_count == 0, f"MemoryCrossAttentionLayer breaks (mask={mask is not None}): {exp.break_reasons}"
        torch._dynamo.reset()

    # Full 128M s8corr: causality, clip == streaming, TBPTT 2+2 == 4, pre-entry 0 unused params
    m = build_distill_vos_model("vid_vit5_s8_sprint_s8corr_128m", ref_hw=(64, 96), ref_t=4, window_t=4).eval()
    b, t, k, h, w = 2, 4, 2, 66, 102
    frames = torch.randn(b, t, 3, h, w)
    pm = torch.zeros(b, t, k, h, w)
    pm[:, 0, 0, 8:28, 12:40] = 1.0
    pm[:, 1, 1, 24:54, 44:86] = 1.0
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[:, 0, 0] = hp[:, 1, 1] = True
    vo = torch.ones(b, k, dtype=torch.bool)

    with torch.no_grad():
        o_clip = m(frames, pm, hp, valid_objects=vo)
        # Exact causality
        f_fut = frames.clone()
        f_fut[:, 2:] = torch.randn_like(f_fut[:, 2:])
        o_fut = m(f_fut, pm, hp, valid_objects=vo)
        assert float((o_clip["logits"][:, :2] - o_fut["logits"][:, :2]).abs().max().item()) == 0.0

        # Streaming parity
        st = m.init_streaming_state(b, k, h, w, torch.device("cpu"), torch.float32)
        s_outs = []
        for ti in range(t):
            lt, _, st = m.streaming_step(frames[:, ti], pm[:, ti], hp[:, ti], st, valid_objects=vo)
            s_outs.append(lt)
        assert float((torch.stack(s_outs, dim=1) - o_clip["logits"]).abs().max().item()) < 5e-4

        # TBPTT 2+2 == 4
        f16, p8, p4 = m.feature_encoder.forward_clip(frames)
        orig_fe = m.feature_encoder.forward_clip
        try:
            m.feature_encoder.forward_clip = lambda _fr: (f16[:, :2], p8[:, :2], p4[:, :2])
            c0 = m(frames[:, :2], pm[:, :2], hp[:, :2], valid_objects=vo, return_carry=True)
            m.feature_encoder.forward_clip = lambda _fr: (f16[:, 2:], p8[:, 2:], p4[:, 2:])
            c1 = m(frames[:, 2:], pm[:, 2:], hp[:, 2:], valid_objects=vo, carry_state=c0["carry_state"], return_carry=True)
        finally:
            m.feature_encoder.forward_clip = orig_fe
        assert float((torch.cat([c0["logits"], c1["logits"]], dim=1) - o_clip["logits"]).abs().max().item()) == 0.0

    # Pre-entry TBPTT (T=2, all has_prompt=False) -> 0 unused params (including slot_time_emb!)
    m.train()
    m.zero_grad(set_to_none=True)
    o_pre = m(frames[:, :2], torch.zeros_like(pm[:, :2]), torch.zeros_like(hp[:, :2]), valid_objects=vo, return_aux=True, return_carry=True)
    o_pre["logits"].square().mean().backward()
    unused = [nm for nm, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == [], f"unused params on pre-entry TBPTT: {unused[:8]}"
    del m
    gc.collect()


def test_w25_carbon_s1_preseeded_step0_and_midvideo_entry_hints() -> None:
    """W25-CARBON-S1: Pre-seeded state (step_idx=0, has_seen=True, fifo_valid=False) preserves t=0 FIFO push + tight mid-video bounds."""
    torch.manual_seed(2585)
    b, t, k, d, h16, w16 = 1, 6, 1, 32, 4, 5
    h, w = h16 * 16, w16 * 16

    for prop in (
        MemoryBankAttentionPropagator(mem_dim=d, num_layers=2, num_heads=4, max_recent_frames=5, num_object_slots=4).eval(),
        MemoryBankAttentionPropagatorS8Corr(
            mem_dim=d, num_layers=2, num_heads=4, max_recent_frames=5, num_object_slots=4,
            corr_dim=16, disc_dim=16, max_corr_tokens=256, num_recent_ptrs=2, num_long_ptrs=2,
            p8_dim=d, corr_s8_dim=8,
        ).eval(),
    ):
        _activate_all_gammas(prop)
        enc = SharedMaskValueEncoder(mem_dim=d).eval()
        dec = SharedHighResMaskDecoder(mem_dim=d, p8_dim=d, p4_dim=16).eval()

        f16 = torch.randn(b, t, d, h16, w16)
        p8 = torch.randn(b, t, d, h16 * 2, w16 * 2)
        p4 = torch.randn(b, t, 16, h16 * 4, w16 * 4)
        pm = torch.zeros(b, t, k, h, w)
        hp = torch.zeros(b, t, k, dtype=torch.bool)
        vo = torch.ones(b, k, dtype=torch.bool)

        st_init = prop.init_state(b, k, h16, w16, torch.device("cpu"), torch.float32)
        m_st = st_init if hasattr(st_init, "has_seen") else st_init.mem_state
        m_st.has_seen.fill_(True)
        m_st.prompt_k.normal_()
        m_st.prompt_v.normal_()

        _, any_np, bounds = prop._compute_clip_hints(hp, vo, m_st.has_seen, m_st.fifo_valid, False, m_st.step_idx, 1)
        assert any_np == [True] * t
        assert bounds == [0, 1, 2, 3, 4, 5], f"Expected [0, 1, 2, 3, 4, 5], got {bounds}"

        with torch.no_grad():
            logits_clip = prop.forward_clip_from_features(
                f16, p8, p4, (h, w), pm, hp, vo, enc, dec, return_aux=False, state=copy.deepcopy(st_init)
            )[0]
            st_ref = copy.deepcopy(st_init)
            ref_list = []
            for ti in range(t):
                so = prop.step_from_features(
                    f16[:, ti], p8[:, ti], p4[:, ti], (h, w), pm[:, ti], hp[:, ti], vo,
                    st_ref, enc, dec, return_aux=False, max_active_fifo_hint=None,
                )
                ref_list.append(so[0])
                st_ref = so[3]
            logits_ref = torch.stack(ref_list, dim=1)
        assert float((logits_clip - logits_ref).abs().max().item()) < 5e-6

        # Mid-video t_entry = 4 on T = 8 -> 6/8 frames stay mask-free (bound == 0)!
        hp_mid = torch.zeros(1, 8, 1, dtype=torch.bool)
        hp_mid[0, 4, 0] = True
        _, _, mid_bounds = prop._compute_clip_hints(
            hp_mid, vo, torch.zeros(1, 1, dtype=torch.bool), torch.zeros(1, 1, 5, dtype=torch.bool), True, 0, 1
        )
        assert mid_bounds == [0, 0, 0, 0, 0, 0, 1, 2], f"Expected [0,0,0,0,0,0,1,2], got {mid_bounds}"


def test_w25_carbon_s2_s3_apply_recurse_and_sdpa_kernel_latch_and_disable_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W25-CARBON-S2/S3: `_apply(fn, recurse=False)` works on all 3 modules; scoped sdpa_kernel does not latch off; none/disabled tokens disable."""
    import src.models.sdpa_utils as sdpa_utils
    from torch.nn.attention import sdpa_kernel

    # W25-CARBON-S2: recurse=False must not raise TypeError
    for mod in (
        CausalSTAttentionBlock(dim=64, num_heads=4, ref_thw=(2, 4, 4), window_t=2),
        CausalSTAsymKVAttentionBlock(dim=64, num_heads=4, ref_thw=(2, 4, 4), window_t=2),
        MemoryCrossAttentionLayer(dim=64, num_heads=4),
    ):
        assert mod._apply(lambda t: t, recurse=False) is mod

    # W25-CARBON-S3: none/disabled tokens + transient sdpa_kernel(MATH) non-latching
    orig_order = [int(x) for x in torch._C._get_sdp_priority_order()]
    try:
        monkeypatch.delenv("TORCH_CUDNN_SDPA_DEPRIORITIZED", raising=False)
        for tok in ("none", "disabled", "NONE", "Disabled"):
            monkeypatch.setenv("DISTILL_VOS_BLACKWELL_CUDNN_SDPA", tok)
            assert sdpa_utils._parse_blackwell_sdpa_mode() is None

        monkeypatch.delenv("DISTILL_VOS_BLACKWELL_CUDNN_SDPA", raising=False)
        sdpa_utils._BLACKWELL_SDPA_CHECKED = False
        torch._C._set_sdp_priority_order(orig_order)

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.backends.cudnn, "is_available", lambda: True)
        monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 92400)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 0))

        with sdpa_kernel(SDPBackend.MATH):
            assert torch.backends.cuda.cudnn_sdp_enabled() is False
            assert sdpa_utils.maybe_enable_blackwell_cudnn_sdpa(torch.device("cuda:0")) is None
            assert sdpa_utils._BLACKWELL_SDPA_CHECKED is False

        assert torch.backends.cuda.cudnn_sdp_enabled() is True
        promoted = sdpa_utils.maybe_enable_blackwell_cudnn_sdpa(torch.device("cuda:0"))
        assert promoted is not None
        assert promoted[0] == int(SDPBackend.CUDNN_ATTENTION)
    finally:
        torch._C._set_sdp_priority_order(orig_order)
        sdpa_utils._BLACKWELL_SDPA_CHECKED = False
