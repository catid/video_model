"""Wave-25 CPU Verification Tests for `wave25_attnres.patch` (Arch #44 `vid_vit5_s8_sprint_attnres_128m`)."""
from __future__ import annotations

import gc
import inspect
import os
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from src.models import (
    SpatialAttnResRouter,
    VideoViT5AttnResBackbone,
    build_distill_vos_model,
    tensor_tree_nbytes,
)
from src.models.st_blocks import (
    CausalSTAsymKVAttentionBlock,
    CausalSTAttentionBlock,
    CausalSTGatedDeltaNetBlock,
    CausalSTHyena2D1DBlock,
)
from src.optim.muon import build_muon_param_groups


def test_wave25_attnres_router_math_fp64_gradcheck_zero_vec_and_autocast_fp32(monkeypatch):
    """Verify SpatialAttnResRouter: zero-init 1/n, exact arXiv:2603.15031 math, FP64 gradcheck, zero-vec finite, 0 autocast leaks, 0 GB."""
    torch.manual_seed(2510)
    d = 16
    router = SpatialAttnResRouter(num_queries=4, dim=d, num_blocks=2, eps=1e-6)

    # 1. Tag persistence across _apply() (.bfloat16() / .float())
    router.bfloat16()
    assert getattr(router.queries, "_no_weight_decay", False) is True
    assert getattr(router.queries, "_no_muon", False) is True
    router.float()
    assert getattr(router.queries, "_no_weight_decay", False) is True
    assert getattr(router.queries, "_no_muon", False) is True

    # 2. Zero-init exact 1/n average + non-zero gradient on every query row
    srcs = [torch.randn(1, 2, 3, 4, d) for _ in range(3)]
    part = torch.randn(1, 2, 3, 4, d)
    irs = [router.rms_inv(s) for s in srcs]
    out0 = router.aggregate(srcs, irs, query_idx=2, out_dtype=torch.float32, partial=part)
    expected_avg = sum(srcs + [part]) / 4.0
    assert (out0 - expected_avg).abs().max().item() < 1e-6
    out0.square().mean().backward()
    assert router.queries.grad is not None and router.queries.grad[2].abs().max().item() > 0.0
    router.zero_grad(set_to_none=True)

    # 3. Non-zero query exact reference formula match
    with torch.no_grad():
        router.queries.normal_(0.0, 0.35)
    out1 = router.aggregate(srcs, irs, query_idx=1, out_dtype=torch.float32, partial=part)
    v_all = torch.stack(srcs + [part], dim=0)
    r_all = torch.rsqrt(v_all.square().mean(dim=-1, keepdim=True) + 1e-6)
    logits_ref = (v_all * r_all * router.queries[1]).sum(dim=-1)
    alpha_ref = torch.softmax(logits_ref, dim=0)
    h_ref = (alpha_ref.unsqueeze(-1) * v_all).sum(dim=0)
    assert (out1 - h_ref).abs().max().item() < 1e-6

    # 4. Exact FP64 autograd gradcheck
    r64 = SpatialAttnResRouter(num_queries=2, dim=6, num_blocks=2, eps=1e-6).double()
    with torch.no_grad():
        r64.queries.normal_(0.0, 0.4)
    s0 = torch.randn(1, 2, 2, 6, dtype=torch.float64, requires_grad=True)
    s1 = torch.randn(1, 2, 2, 6, dtype=torch.float64, requires_grad=True)
    p0 = torch.randn(1, 2, 2, 6, dtype=torch.float64, requires_grad=True)

    def _fn(a, b, c, w):
        r64_tmp = SpatialAttnResRouter(num_queries=1, dim=6, num_blocks=1, eps=1e-6).double()
        del r64_tmp._parameters["queries"]
        r64_tmp.queries = w
        return r64_tmp.aggregate([a, b], [r64_tmp.rms_inv(a), r64_tmp.rms_inv(b)], 0, torch.float64, partial=c)

    assert torch.autograd.gradcheck(_fn, (s0, s1, p0, r64.queries[:1].clone().detach().requires_grad_(True)), eps=1e-6, atol=1e-4)

    # 5. Exact zero-vector stability (no 0/0 NaN in fwd or bwd)
    z0 = torch.zeros(1, 2, 2, d, requires_grad=True)
    z1 = torch.randn(1, 2, 2, d, requires_grad=True)
    oz = router.aggregate([z0, z1], [router.rms_inv(z0), router.rms_inv(z1)], 0, torch.float32)
    assert torch.isfinite(oz).all()
    oz.square().mean().backward()
    assert torch.isfinite(z0.grad).all() and torch.isfinite(z1.grad).all() and torch.isfinite(router.queries.grad).all()

    # 6. Zero FP32->BF16 matmul/bmm leaks under bf16 autocast + 0 TorchDynamo graph breaks
    leaks = []
    orig_mm, orig_bmm = torch.matmul, torch.bmm

    def _spy(op, fn):
        def _f(a, c, *args, **kwargs):
            out = fn(a, c, *args, **kwargs)
            if a.dtype == torch.float32 and c.dtype == torch.float32 and out.dtype == torch.bfloat16:
                tb = traceback.extract_stack(limit=5)
                caller = next((s for s in reversed(tb[:-1]) if "/src/models/" in s.filename), tb[-2])
                if "attnres.py" in caller.filename:
                    leaks.append((op, caller.lineno, caller.name))
            return out
        return _f

    with monkeypatch.context() as mp_ctx, torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        mp_ctx.setattr(torch, "matmul", _spy("matmul", orig_mm))
        mp_ctx.setattr(torch, "bmm", _spy("bmm", orig_bmm))
        ob = router.aggregate([s.bfloat16() for s in srcs], irs, query_idx=1, out_dtype=torch.bfloat16, partial=part)
    assert leaks == [], f"FP32->BF16 leaks in SpatialAttnResRouter: {leaks}"
    assert ob.dtype == torch.bfloat16 and torch.isfinite(ob).all()

    torch._dynamo.reset()
    exp = torch._dynamo.explain(lambda a, b, c: router.aggregate([a, b], [router.rms_inv(a), router.rms_inv(b)], 1, a.dtype, partial=c))(srcs[0], srcs[1], part)
    assert exp.graph_break_count == 0 and exp.graph_count == 1
    torch._dynamo.reset()


def test_wave25_return_delta_no_bf16_catastrophic_cancellation_and_stream_parity():
    """Verify `return_delta=True` eliminates BF16 `1.0 + 1e-4 - 1.0` cancellation and matches `clip == step` across H/G/A_asym/A_st."""
    torch.manual_seed(2511)
    device = torch.device("cpu")
    blocks = (
        CausalSTHyena2D1DBlock(dim=64, l_cache_hw=(4, 6), omega_hw=4.0, window_t=4, mlp_ratio=2.0, layer_scale_init=1e-4).eval(),
        CausalSTGatedDeltaNetBlock(dim=64, num_heads=2, ref_hw=(4, 6), mlp_ratio=2.0, layer_scale_init=1e-4).eval(),
        CausalSTAsymKVAttentionBlock(dim=64, num_heads=2, ref_thw=(4, 4, 6), window_t=4, kv_stride=2, num_registers=4, mlp_ratio=2.0, layer_scale_init=1e-4).eval(),
        CausalSTAttentionBlock(dim=64, num_heads=2, ref_thw=(4, 4, 6), window_t=4, kv_stride=1, num_registers=4, mlp_ratio=2.0, layer_scale_init=1e-4).eval(),
    )
    x = torch.randn(1, 4, 4, 6, 64)
    r = torch.randn(1, 4, 4, 64)
    for blk in blocks:
        with torch.no_grad():
            # FP32: out_full - x == out_delta
            x_full, r_full = blk.forward_clip(x, regs=r, return_delta=False)
            dx_clip, r_del = blk.forward_clip(x, regs=r, return_delta=True)
            assert ((x + dx_clip) - x_full).abs().max().item() < 1e-6
            assert (r_del - r_full).abs().max().item() == 0.0

            # Streaming parity on return_delta=True
            if isinstance(blk, CausalSTHyena2D1DBlock):
                st = blk.init_state(1, 4, 6, device, torch.float32, num_registers=4)
            else:
                st = blk.init_state(1, 4, 6, device, torch.float32)
            dxs = []
            for ti in range(4):
                dxt, _, st = blk.forward_step(x[:, ti], st, regs_frame=r[:, ti], return_delta=True)
                dxs.append(dxt)
            assert (torch.stack(dxs, dim=1) - dx_clip).abs().max().item() < 2e-5

            # BF16 autocast: direct return_delta preserves ~1e-6..1e-4 delta accurately (where naive BF16 (x+dx)-x == 0.0!)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                dx_bf, _ = blk.forward_clip(x.bfloat16(), regs=r.bfloat16(), return_delta=True)
            assert torch.isfinite(dx_bf).all()
            assert dx_bf.float().abs().max().item() > 1e-7
            rel_err = (dx_bf.float() - dx_clip).abs().max().item() / max(dx_clip.abs().max().item(), 1e-12)
            assert rel_err < 0.05, f"{type(blk).__name__} BF16 return_delta rel_err={rel_err:.4f}"
            naive_bf = ((x.bfloat16() + dx_bf.bfloat16()) - x.bfloat16()).float()
            naive_rel_err = (naive_bf - dx_clip).abs().max().item() / max(dx_clip.abs().max().item(), 1e-12)
            assert naive_rel_err > 0.90, f"Expected naive BF16 (x+dx)-x cancellation (>90% err), got {naive_rel_err:.4f}"


def _ddp_attnres_worker(rank: int, world_size: int, port: int, err_q) -> None:
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        dist.init_process_group("gloo", rank=rank, world_size=world_size)
        torch.manual_seed(2520)
        m = build_distill_vos_model("vid_vit5_s8_sprint_attnres_128m", ref_hw=(64, 96), ref_t=2, window_t=2, drop_path_rate=0.0).train()
        ddp = DDP(m, static_graph=True)
        opt = torch.optim.AdamW(ddp.parameters(), lr=1e-3)
        torch.manual_seed(2520 + rank)
        frames = torch.randn(1, 2, 3, 64, 96)
        pm = torch.zeros(1, 2, 2, 64, 96)
        pm[:, 0, 0, 8:28, 12:40] = 1.0
        hp = torch.zeros(1, 2, 2, dtype=torch.bool)
        hp[:, 0, 0] = True
        vo = torch.tensor([[True, rank == 1]], dtype=torch.bool)  # Asymmetric K=1 vs K=2!
        opt.zero_grad(set_to_none=True)
        out = ddp(frames, pm, hp, valid_objects=vo, return_aux=True, return_carry=True)
        (out["logits"].square().mean() + out["aux_logits_8"].square().mean() + out["coarse_logits"].square().mean() + out["pred_iou"].square().mean() + out["pred_occ"].square().mean()).backward()
        unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert unused == [], f"rank {rank} unused: {unused[:5]}"
        opt.step()
        qn = m.backbone.attn_res.queries.detach().float().clone()
        qn_max, qn_min = qn.clone(), qn.clone()
        dist.all_reduce(qn_max, op=dist.ReduceOp.MAX)
        dist.all_reduce(qn_min, op=dist.ReduceOp.MIN)
        assert (qn_max - qn_min).abs().max().item() < 1e-6
        assert qn.abs().max().item() > 0.0
    except Exception as exc:
        err_q.put(f"rank={rank}: {exc!r}")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_wave25_attnres_128m_budget_state_causality_stream_tbptt_ddp_and_muon():
    """Full CPU Gate for Arch #44 `vid_vit5_s8_sprint_attnres_128m`: params, +0B state, causality, stream, TBPTT, Muon, regional compile, 2-rank DDP."""
    from src.train_distill import DistillTrainWrapper, _apply_regional_compile

    b, t, k, h, w = 2, 4, 2, 66, 102  # Odd/non-divisible shape!
    torch.manual_seed(2512)
    m_s8 = build_distill_vos_model("vid_vit5_s8_sprint_s8corr_128m", ref_hw=(64, 96), ref_t=4, window_t=4).eval()
    m_ar = build_distill_vos_model("vid_vit5_s8_sprint_attnres_128m", ref_hw=(64, 96), ref_t=4, window_t=4).eval()

    # 1. Exact param count (+12,288 = 16 * 768) & +0B streaming carry state vs s8corr!
    assert isinstance(m_ar.backbone, VideoViT5AttnResBackbone)
    assert isinstance(m_ar.backbone.attn_res, SpatialAttnResRouter)
    assert sum(p.numel() for p in m_ar.parameters()) == sum(p.numel() for p in m_s8.parameters()) + 12_288 == 128_972_540
    st_s8 = m_s8.init_streaming_state(1, 2, 384, 640, torch.device("cpu"), torch.bfloat16)
    st_ar = m_ar.init_streaming_state(1, 2, 384, 640, torch.device("cpu"), torch.bfloat16)
    assert tensor_tree_nbytes(st_ar) == tensor_tree_nbytes(st_s8)
    del m_s8

    # 2. Muon/WD hygiene (c1x1=F/T): attn_res.queries strictly AdamW wd=0.0!
    for c1x1 in (False, True):
        groups = build_muon_param_groups(m_ar, include_conv1x1=c1x1, weight_decay=0.05)
        muon_ids = {id(p) for g in groups if g.get("use_muon") for p in g["params"]}
        wd0_ids = {id(p) for g in groups if g.get("weight_decay", 0.0) == 0.0 for p in g["params"]}
        qp = m_ar.backbone.attn_res.queries
        assert id(qp) not in muon_ids and id(qp) in wd0_ids

    # 3. Causality, clip == stream parity, and Wave-23 TBPTT 2+2 == 4 with activated non-zero queries!
    frames = torch.randn(b, t, 3, h, w)
    pm = torch.zeros(b, t, k, h, w)
    pm[:, 0, 0, 8:30, 12:44] = 1.0
    pm[:, 1, 1, 28:58, 48:90] = 1.0
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[:, 0, 0] = hp[:, 1, 1] = True
    vo = torch.ones(b, k, dtype=torch.bool)

    with torch.no_grad():
        m_ar.backbone.attn_res.queries.normal_(0.0, 0.25)
        frames_fut = frames.clone()
        frames_fut[:, 2:] = torch.randn_like(frames_fut[:, 2:])
        o_a = m_ar(frames, pm, hp, valid_objects=vo)
        o_b = m_ar(frames_fut, pm, hp, valid_objects=vo)
        assert (o_a["logits"][:, :2] - o_b["logits"][:, :2]).abs().max().item() == 0.0

        st = m_ar.init_streaming_state(b, k, h, w, torch.device("cpu"), torch.float32)
        s_outs = []
        for ti in range(t):
            lt, _, st = m_ar.streaming_step(frames[:, ti], pm[:, ti], hp[:, ti], st, valid_objects=vo)
            s_outs.append(lt)
        assert (torch.stack(s_outs, dim=1) - o_a["logits"]).abs().max().item() < 5e-4

        f16, p8, p4 = m_ar.feature_encoder.forward_clip(frames)
        orig_fe = m_ar.feature_encoder.forward_clip
        try:
            m_ar.feature_encoder.forward_clip = lambda _fr: (f16[:, :2], p8[:, :2], p4[:, :2])
            c0 = m_ar(frames[:, :2], pm[:, :2], hp[:, :2], valid_objects=vo, return_carry=True)
            m_ar.feature_encoder.forward_clip = lambda _fr: (f16[:, 2:], p8[:, 2:], p4[:, 2:])
            c1 = m_ar(frames[:, 2:], pm[:, 2:], hp[:, 2:], valid_objects=vo, carry_state=c0["carry_state"], return_carry=True)
        finally:
            m_ar.feature_encoder.forward_clip = orig_fe
        assert (torch.cat([c0["logits"], c1["logits"]], dim=1) - o_a["logits"]).abs().max().item() == 0.0
        assert c1["carry_state"].nbytes() == c0["carry_state"].nbytes()

    # 4. Step-0 zero-init grad audit: ALL 16/16 query rows get finite NON-ZERO grads, 0 unused on normal + pre-entry TBPTT + grad_checkpointing!
    with torch.no_grad():
        m_ar.backbone.attn_res.queries.zero_()
    m_ar.train()
    m_ar.zero_grad(set_to_none=True)
    o_tr = m_ar(frames, pm, hp, valid_objects=vo, return_aux=True, return_carry=True)
    (
        o_tr["logits"].square().mean()
        + o_tr["aux_logits_8"].square().mean()
        + o_tr["coarse_logits"].square().mean()
        + o_tr["pred_iou"].square().mean()
        + o_tr["pred_occ"].square().mean()
    ).backward()
    unused = [n for n, p in m_ar.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == [], f"attnres unused params: {unused[:8]}"
    q_grad = m_ar.backbone.attn_res.queries.grad
    assert q_grad is not None and torch.isfinite(q_grad).all()
    assert (q_grad.abs().amax(dim=-1) > 0.0).all().item() is True, f"Dead query rows at step 0: {q_grad.abs().amax(dim=-1)}"

    # Pre-entry TBPTT + grad_checkpointing=True -> 0 unused params
    m_ar.backbone.grad_checkpointing = True
    m_ar.zero_grad(set_to_none=True)
    o_pre = m_ar(frames[:, :2], torch.zeros_like(pm[:, :2]), torch.zeros_like(hp[:, :2]), valid_objects=vo, return_aux=True, return_carry=True)
    o_pre["logits"].square().mean().backward()
    unused_pre = [n for n, p in m_ar.named_parameters() if p.requires_grad and p.grad is None]
    assert unused_pre == [], f"attnres pre-entry gc=True unused params: {unused_pre[:8]}"
    m_ar.backbone.grad_checkpointing = False

    # 5. Regional compile region count preserved (29 student modules without projectors)
    torch._dynamo.reset()
    n_comp = _apply_regional_compile(DistillTrainWrapper(m_ar), mode="default")
    assert n_comp == 29
    torch._dynamo.reset()
    del m_ar
    gc.collect()

    # 6. 2-rank CPU gloo DDP with asymmetric K=1 vs K=2 & static_graph=True
    ctx = mp.get_context("spawn")
    err_q = ctx.Queue()
    mp.spawn(_ddp_attnres_worker, args=(2, 29591, err_q), nprocs=2, join=True)
    assert err_q.empty(), f"2-rank DDP error: {err_q.get()}"


def test_w25_carbon_2_attnres_orthrope_forwarding_standalone_and_stacked():
    """W25-CARBON-2: AttnRes builds cleanly standalone AND forwards rope_orthogonal=True when stacked with P1."""
    if "rope_orthogonal" in inspect.signature(build_distill_vos_model).parameters:
        m_kw = build_distill_vos_model(
            "vid_vit5_s8_sprint_attnres_128m", ref_hw=(64, 96), ref_t=2, window_t=2, drop_path_rate=0.0, rope_orthogonal=True
        ).eval()
        assert m_kw.backbone.rope_orthogonal is True
        assert m_kw.arch_name == "vid_vit5_s8_sprint_attnres_orthrope_128m"
        for blk in m_kw.backbone.blocks:
            if hasattr(blk, "rope_orthogonal"):
                assert blk.rope_orthogonal is True

        m_alias = build_distill_vos_model(
            "vid_vit5_s8_sprint_attnres_orthrope_128m", ref_hw=(64, 96), ref_t=2, window_t=2, drop_path_rate=0.0
        ).eval()
        assert m_alias.backbone.rope_orthogonal is True
        assert m_alias.arch_name == "vid_vit5_s8_sprint_attnres_orthrope_128m"
        del m_kw, m_alias
    else:
        m_std = build_distill_vos_model(
            "vid_vit5_s8_sprint_attnres_128m", ref_hw=(64, 96), ref_t=2, window_t=2, drop_path_rate=0.0
        ).eval()
        assert isinstance(m_std.backbone, VideoViT5AttnResBackbone)
        del m_std
    gc.collect()
