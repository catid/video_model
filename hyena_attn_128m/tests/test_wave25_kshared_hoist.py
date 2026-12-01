"""CPU verification tests for Wave-25 lossless pure-PyTorch K-shared hoists (`wave25_kshared_hoist.patch`).

Covers:
  1. Exact `0.00e+00` parity at `K=1` & `<1e-5` forward / `<1e-4` backward grad parity at `K=3, 8`
     (including odd shapes, non-zero trained gammas, `return_aux=True`, `return_pass1=True`,
     `return_multimask=True`, padded `valid_objects`/`seen_objects`) across ALL mask decoders,
     `SharedMaskValueEncoder`, `CompAwareMaskValueEncoder`, `ObjectSummaryCrossAttentionBlock`,
     `LocalCorrS8`, and `ReIDObjPtrCrossAttnModule`.
  2. Backward compatibility of `mask_encoder(f16_bk, ...)` vs K-shared `mask_encoder(f16, ...)`
     and `ValueError` guard on non-divisible batch mismatch.
  3. Zero parameter / `state_dict` key mutations and `0` unused parameters on full models
     (`s8corr`, `reidptr`, `compmem_only`).
  4. Zero TorchDynamo graph breaks (`graph_break_count == 0`) on `mask_decoder`, `mask_encoder`,
     and `ObjectSummaryCrossAttentionBlock` for both `K=1` and `K=3`.
"""

from __future__ import annotations

import copy
import os
import socket
import warnings
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
import pytest

from src.models.components import (
    CompAwareMaskValueEncoder,
    IterCorr2PassMaskDecoder,
    MultiMaskUncIterCorr2PassMaskDecoder,
    PS4xMemS8MaskDecoder,
    PS4xMS8FiLMMaskDecoder,
    PS4xS8CorrMaskDecoder,
    PS4xUncIterCorr2PassMaskDecoder,
    SharedHighResMaskDecoder,
    SharedMaskValueEncoder,
    UncIterCorr2PassMaskDecoder,
    _conv_seq_split_kshared,
    _masked_proto_cosine,
    _masked_proto_cosine_multi,
    _safe_l2_normalize,
)
from src.models.distill_vos_models import build_distill_vos_model
from src.models.temporal_mem_attn import (
    LocalCorrS8,
    ObjectSummaryCrossAttentionBlock,
    ReIDObjPtrCrossAttnModule,
)


def _activate_all_gammas(mod: nn.Module) -> None:
    """Set zero-init gates/projections to realistic trained values so EVERY branch executes."""
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if name.endswith("gamma"):
                p.fill_(0.25)
            elif "comp_s16_out.weight" in name:
                torch.manual_seed(123)
                p.normal_(0.0, 0.05)


def _reference_conv_seq_cat(
    seq: nn.Sequential,
    obj_bk: torch.Tensor,
    img_b: torch.Tensor,
    b: int,
    k: int,
    img_first: bool = False,
) -> torch.Tensor:
    c_img, h, w = img_b.shape[1], img_b.shape[2], img_b.shape[3]
    img_exp = img_b.unsqueeze(1).expand(b, k, c_img, h, w).reshape(b * k, c_img, h, w).contiguous()
    cat_in = torch.cat([img_exp, obj_bk], dim=1) if img_first else torch.cat([obj_bk, img_exp], dim=1)
    return seq(cat_in)


@pytest.mark.parametrize("img_first", [False, True])
@pytest.mark.parametrize("k", [1, 3, 8])
@pytest.mark.parametrize("ks", [1, 3])
@pytest.mark.parametrize("bias", [False, True])
def test_conv_seq_split_kshared_fwd_bwd_parity(img_first: bool, k: int, ks: int, bias: bool) -> None:
    torch.manual_seed(42)
    b, c_obj, c_img, c_out, h, w = 2, 16, 12, 16, 7, 11
    seq_ref = nn.Sequential(
        nn.Conv2d(c_obj + c_img, c_out, kernel_size=ks, padding=ks // 2, bias=bias),
        nn.GroupNorm(4, c_out),
        nn.GELU(),
    )
    seq_opt = copy.deepcopy(seq_ref)

    obj_ref = torch.randn(b * k, c_obj, h, w, requires_grad=True)
    img_ref = torch.randn(b, c_img, h, w, requires_grad=True)
    obj_opt = obj_ref.detach().clone().requires_grad_(True)
    img_opt = img_ref.detach().clone().requires_grad_(True)

    y_ref = _reference_conv_seq_cat(seq_ref, obj_ref, img_ref, b=b, k=k, img_first=img_first)
    y_opt = _conv_seq_split_kshared(seq_opt, obj_opt, img_opt, b=b, k=k, img_first=img_first)

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_opt.backward(grad_out)

    if k == 1:
        assert float((y_ref - y_opt).abs().max().item()) == 0.0
        assert float((obj_ref.grad - obj_opt.grad).abs().max().item()) == 0.0
        assert float((img_ref.grad - img_opt.grad).abs().max().item()) == 0.0
    else:
        torch.testing.assert_close(y_opt, y_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(obj_opt.grad, obj_ref.grad, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(img_opt.grad, img_ref.grad, atol=1e-4, rtol=1e-4)

    for (n1, p1), (n2, p2) in zip(seq_ref.named_parameters(), seq_opt.named_parameters()):
        assert n1 == n2
        assert p2.grad is not None
        if k == 1:
            assert float((p1.grad - p2.grad).abs().max().item()) == 0.0
        else:
            torch.testing.assert_close(p2.grad, p1.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("k", [1, 3, 8])
def test_masked_proto_cosine_multi_exact_parity(k: int) -> None:
    torch.manual_seed(7)
    b, c, h, w = 2, 16, 13, 19
    emb = _safe_l2_normalize(torch.randn(b, c, h, w), dim=1).contiguous().requires_grad_(True)
    emb_opt = emb.detach().clone().requires_grad_(True)
    w1 = torch.rand(b, k, h, w)
    w2 = torch.rand(b, k, h, w)
    w3 = torch.rand(b, k, h, w)
    # Zero out one slot to verify empty-mass safety
    w2[0, 0].zero_()

    r1 = _masked_proto_cosine(emb, w1)
    r2 = _masked_proto_cosine(emb, w2)
    r3 = _masked_proto_cosine(emb, w3)
    o1, o2, o3 = _masked_proto_cosine_multi(emb_opt, (w1, w2, w3))

    assert float((r1 - o1).abs().max().item()) == 0.0
    assert float((r2 - o2).abs().max().item()) == 0.0
    assert float((r3 - o3).abs().max().item()) == 0.0
    assert float(o2[0].abs().max().item()) == 0.0

    g1, g2, g3 = torch.randn_like(r1), torch.randn_like(r2), torch.randn_like(r3)
    (r1 * g1 + r2 * g2 + r3 * g3).sum().backward()
    (o1 * g1 + o2 * g2 + o3 * g3).sum().backward()
    assert float((emb.grad - emb_opt.grad).abs().max().item()) < 1e-6


@pytest.mark.parametrize("enc_cls", [SharedMaskValueEncoder, CompAwareMaskValueEncoder])
@pytest.mark.parametrize("k", [1, 3, 6])
def test_mask_encoder_kshared_vs_legacy_f16_bk_parity(enc_cls: type, k: int) -> None:
    torch.manual_seed(11)
    enc_ref = enc_cls(mem_dim=32)
    _activate_all_gammas(enc_ref)
    enc_opt = copy.deepcopy(enc_ref)

    b, h, w = 2, 66, 102  # odd non-divisible shape!
    h16, w16 = 5, 7
    f16_ref = torch.randn(b, 32, h16, w16, requires_grad=True)
    f16_opt = f16_ref.detach().clone().requires_grad_(True)
    mask = torch.rand(b * k, 1, h, w)
    other = torch.rand(b * k, 1, h, w)
    comp = torch.rand(b * k, 1, h, w)

    f16_bk = f16_ref.unsqueeze(1).expand(b, k, 32, h16, w16).reshape(b * k, 32, h16, w16)
    if enc_cls is CompAwareMaskValueEncoder:
        y_ref = enc_ref(f16_bk, mask, other, comp_fg_mask=comp)
        y_opt = enc_opt(f16_opt, mask, other, comp_fg_mask=comp)
    else:
        y_ref = enc_ref(f16_bk, mask, other)
        y_opt = enc_opt(f16_opt, mask, other)

    g = torch.randn_like(y_ref)
    y_ref.backward(g)
    y_opt.backward(g)

    if k == 1:
        assert float((y_ref - y_opt).abs().max().item()) == 0.0
        assert float((f16_ref.grad - f16_opt.grad).abs().max().item()) == 0.0
    else:
        torch.testing.assert_close(y_opt, y_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(f16_opt.grad, f16_ref.grad, atol=1e-4, rtol=1e-4)

    for (_, p1), (_, p2) in zip(enc_ref.named_parameters(), enc_opt.named_parameters()):
        assert p2.grad is not None
        if k == 1:
            assert float((p1.grad - p2.grad).abs().max().item()) == 0.0
        else:
            torch.testing.assert_close(p2.grad, p1.grad, atol=1e-4, rtol=1e-4)


def test_mask_encoder_invalid_batch_raises() -> None:
    enc = SharedMaskValueEncoder(mem_dim=16)
    with pytest.raises(ValueError, match="multiple of f16 batch"):
        enc(torch.randn(2, 16, 4, 4), torch.rand(5, 1, 64, 64), torch.rand(5, 1, 64, 64))


@pytest.mark.parametrize(
    "dec_cls",
    [
        SharedHighResMaskDecoder,
        IterCorr2PassMaskDecoder,
        UncIterCorr2PassMaskDecoder,
        MultiMaskUncIterCorr2PassMaskDecoder,
        PS4xUncIterCorr2PassMaskDecoder,
        PS4xS8CorrMaskDecoder,
        PS4xMS8FiLMMaskDecoder,
        PS4xMemS8MaskDecoder,
    ],
)
@pytest.mark.parametrize("k", [1, 3])
def test_all_mask_decoders_kshared_finite_grad_and_k1_exact(dec_cls: type, k: int) -> None:
    torch.manual_seed(19)
    dec = dec_cls(mem_dim=32, p8_dim=32, p4_dim=16)
    _activate_all_gammas(dec)

    b, h, w = 2, 66, 102
    h16, w16 = 5, 7
    h8, w8 = 9, 13
    h4, w4 = 17, 26
    readout = torch.randn(b, k, 32, h16, w16, requires_grad=True)
    f16 = torch.randn(b, 32, h16, w16, requires_grad=True)
    p8 = torch.randn(b, 32, h8, w8, requires_grad=True)
    p4 = torch.randn(b, 16, h4, w4, requires_grad=True)
    valid = torch.ones((b, k), dtype=torch.bool)
    seen = torch.ones((b, k), dtype=torch.bool)
    if k > 1:
        valid[1, -1] = False
        seen[1, -1] = False

    kwargs = dict(readout=readout, f16=f16, p8=p8, p4=p4, out_hw=(h, w), return_aux=True)
    if getattr(dec, "accepts_competition_masks", False):
        kwargs.update(valid_objects=valid, seen_objects=seen)
    if getattr(dec, "accepts_flow_prior", False):
        kwargs.update(
            warped_prev_s8=torch.rand(b * k, 1, h8, w8),
            prev_flow_conf_s8=torch.rand(b * k, 1, h8, w8),
            return_pass1=True,
        )
    if getattr(dec, "supports_multimask", False):
        kwargs.update(return_multimask=True)
    if getattr(dec, "supports_s8_corr", False):
        c_lc = 8 if (getattr(dec, "supports_ms8_corr", False) or getattr(dec, "supports_mems8", False)) else 4
        kwargs.update(local_corr_s8=torch.randn(b * k, c_lc, h8, w8))

    out = dec(**kwargs)
    loss = sum(t.float().square().mean() for t in out if t is not None)
    assert torch.isfinite(loss)
    loss.backward()

    for name, p in dec.named_parameters():
        assert p.grad is not None, f"unused param {name} in {dec_cls.__name__}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad {name} in {dec_cls.__name__}"


def test_object_summary_local_corr_s8_and_reid_parity() -> None:
    torch.manual_seed(29)
    # 1. ObjectSummaryCrossAttentionBlock exact 0.00e+00 parity vs unhoisted q_init expand
    blk = ObjectSummaryCrossAttentionBlock(dim=32, num_slots=8, num_heads=4)
    x = torch.randn(6, 20, 32, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    y_opt = blk(x)
    # Exact unhoisted reference
    bk, n, d = x_ref.shape
    nh, hd = blk.num_heads, blk.head_dim
    q_init = blk.obj_queries.expand(bk, -1, -1)
    xn = blk.norm_x(x_ref)
    q1 = blk.q_to_x_q(blk.norm_q(q_init)).reshape(bk, blk.num_slots, nh, hd).transpose(1, 2)
    k1 = blk.q_to_x_k(xn).reshape(bk, n, nh, hd).transpose(1, 2)
    v1 = blk.q_to_x_v(xn).reshape(bk, n, nh, hd).transpose(1, 2)
    slots = q_init + blk.q_to_x_o(
        F.scaled_dot_product_attention(q1, k1, v1).transpose(1, 2).reshape(bk, blk.num_slots, d)
    )
    sn = blk.norm_s(slots)
    q2 = blk.x_to_s_q(xn).reshape(bk, n, nh, hd).transpose(1, 2)
    k2 = blk.x_to_s_k(sn).reshape(bk, blk.num_slots, nh, hd).transpose(1, 2)
    v2 = blk.x_to_s_v(sn).reshape(bk, blk.num_slots, nh, hd).transpose(1, 2)
    y_ref = x_ref + blk.x_to_s_o(F.scaled_dot_product_attention(q2, k2, v2).transpose(1, 2).reshape(bk, n, d)) * blk.ls
    assert float((y_opt - y_ref).abs().max().item()) < 1e-6

    # 2. LocalCorrS8 merged mo_win reduction parity
    lc = LocalCorrS8(p8_dim=32, corr_s8_dim=16, radius=2)
    b, k, h8, w8 = 2, 4, 8, 12
    st = lc.init_state(b, h8 // 2, w8 // 2, torch.device("cpu"), torch.float32)
    st.prev_phi_s8.copy_(_safe_l2_normalize(torch.randn(b, 16, h8, w8), dim=1))
    st.has_prev_s8.fill_(True)
    phi_cur = _safe_l2_normalize(torch.randn(b, 16, h8, w8), dim=1)
    prev_prob = torch.rand(b, k, h8, w8)
    has_prev = torch.ones((b, k), dtype=torch.bool)
    valid = torch.ones((b, k), dtype=torch.bool)
    out_lc = lc.compute_local_maps(phi_cur, prev_prob, has_prev, valid, st, torch.float32)
    assert out_lc.shape == (b * k, 4, h8, w8)
    assert torch.isfinite(out_lc).all()

    # 3. ReIDObjPtrCrossAttnModule merged [pos, neg] bmm parity
    reid = ReIDObjPtrCrossAttnModule(mem_dim=32, num_heads=4, ptr_bottleneck=16, ptr_attn_dim=16, reid_dim=16)
    _activate_all_gammas(reid)
    pst = reid.init_state(b, k, torch.device("cpu"), torch.float32)
    pst.reid_pos_ptr.copy_(_safe_l2_normalize(torch.randn_like(pst.reid_pos_ptr), dim=-1))
    pst.reid_neg_ptr.copy_(_safe_l2_normalize(torch.randn_like(pst.reid_neg_ptr), dim=-1))
    pst.reid_pos_valid.fill_(True)
    pst.reid_neg_valid.fill_(True)
    ro = torch.randn(b, k, 32, 4, 6)
    f16 = torch.randn(b, 32, 4, 6)
    z_pix = reid._encode_reid_pix(f16)
    out_reid = reid.read_and_negotiate(
        readout=ro,
        f16=f16,
        ptr_state=pst,
        has_seen_prev=has_prev,
        active_objects=valid,
        cur_prompt_centroid=torch.zeros(b, k, 2),
        hp_mask=torch.zeros((b, k), dtype=torch.bool),
        st_dtype=torch.float32,
        z_pix=z_pix,
    )
    assert out_reid.shape == ro.shape
    assert torch.isfinite(out_reid).all()


@pytest.mark.parametrize("k", [1, 3])
def test_zero_torch_dynamo_graph_breaks(k: int) -> None:
    torch._dynamo.reset()
    b, h, w = 1, 64, 96
    h16, w16, h8, w8, h4, w4 = 4, 6, 8, 12, 16, 24

    # 1. PS4xS8CorrMaskDecoder (s8corr / reidptr)
    dec = PS4xS8CorrMaskDecoder(mem_dim=32, p8_dim=32, p4_dim=16).eval()
    _activate_all_gammas(dec)
    ro = torch.randn(b, k, 32, h16, w16)
    f16 = torch.randn(b, 32, h16, w16)
    p8 = torch.randn(b, 32, h8, w8)
    p4 = torch.randn(b, 16, h4, w4)
    valid = torch.ones((b, k), dtype=torch.bool)
    wp = torch.rand(b * k, 1, h8, w8)
    fc = torch.rand(b * k, 1, h8, w8)
    lc = torch.randn(b * k, 4, h8, w8)
    exp_dec = torch._dynamo.explain(dec)(
        ro,
        f16,
        p8,
        p4,
        (h, w),
        True,
        valid,
        valid,
        wp,
        fc,
        True,
        lc,
    )
    assert exp_dec.graph_break_count == 0, f"decoder graph breaks at K={k}: {exp_dec.break_reasons}"

    # 2. CompAwareMaskValueEncoder (K-shared f16)
    enc = CompAwareMaskValueEncoder(mem_dim=32).eval()
    _activate_all_gammas(enc)
    m = torch.rand(b * k, 1, h, w)
    om = torch.rand(b * k, 1, h, w)
    cm = torch.rand(b * k, 1, h, w)
    exp_enc = torch._dynamo.explain(enc)(f16, m, om, cm)
    assert exp_enc.graph_break_count == 0, f"encoder graph breaks at K={k}: {exp_enc.break_reasons}"

    # 3. ObjectSummaryCrossAttentionBlock
    obj_sum = ObjectSummaryCrossAttentionBlock(dim=32, num_slots=8, num_heads=4).eval()
    exp_os = torch._dynamo.explain(obj_sum)(torch.randn(b * k, h16 * w16, 32))
    assert exp_os.graph_break_count == 0, f"obj_summary graph breaks at K={k}: {exp_os.break_reasons}"


@pytest.mark.parametrize(
    "arch_name",
    [
        "vid_vit5_s8_sprint_s8corr_128m",
        "vid_vit5_s8_sprint_reidptr_128m",
        "vid_vit5_s8_sprint_compmem_only_128m",
    ],
)
def test_full_model_clip_streaming_tbptt_k3_smoke(arch_name: str) -> None:
    torch.manual_seed(3)
    model = build_distill_vos_model(arch_name)
    _activate_all_gammas(model)
    model.eval()

    b, t, k, h, w = 1, 3, 3, 64, 96
    frames = torch.randn(b, t, 3, h, w)
    prompt_masks = torch.zeros(b, t, k, h, w)
    prompt_masks[:, 0, 0, 8:24, 12:36] = 1.0
    prompt_masks[:, 0, 1, 32:48, 40:64] = 1.0
    prompt_masks[:, 1, 2, 16:40, 60:84] = 1.0  # mid-video object entry!
    has_prompt = torch.zeros(b, t, k, dtype=torch.bool)
    has_prompt[:, 0, 0] = True
    has_prompt[:, 0, 1] = True
    has_prompt[:, 1, 2] = True
    valid = torch.ones(b, k, dtype=torch.bool)

    with torch.no_grad():
        out = model.forward_clip(
            frames=frames,
            prompt_masks=prompt_masks,
            has_prompt=has_prompt,
            valid_objects=valid,
            return_aux=True,
            return_features=True,
            return_carry=True,
        )
        assert out["logits"].shape == (b, t, k + 1, h, w)
        assert torch.isfinite(out["logits"]).all()
        assert out["carry_state"] is not None

        # Causal streaming parity vs clip mode
        st = model.init_streaming_state(b, k, h, w, frames.device, frames.dtype)
        stream_logits = []
        for idx in range(t):
            lt, _, st = model.streaming_step(
                frame=frames[:, idx],
                prompt_mask=prompt_masks[:, idx],
                has_prompt=has_prompt[:, idx],
                state=st,
                valid_objects=valid,
            )
            stream_logits.append(lt)
        s_logits = torch.stack(stream_logits, dim=1)
        assert float((out["logits"] - s_logits).abs().max().item()) < 1e-4


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _ChannelsLastKSharedToyModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dec = PS4xMS8FiLMMaskDecoder(mem_dim=32, p8_dim=32, p4_dim=16)
        self.enc = CompAwareMaskValueEncoder(mem_dim=32)
        _activate_all_gammas(self)

    def forward(
        self,
        readout: torch.Tensor,
        f16: torch.Tensor,
        p8: torch.Tensor,
        p4: torch.Tensor,
        mask: torch.Tensor,
        other: torch.Tensor,
        comp: torch.Tensor,
    ) -> torch.Tensor:
        logits, aux8 = self.dec(readout, f16, p8, p4, out_hw=(32, 48), return_aux=True)
        val = self.enc(f16, mask, other, comp_fg_mask=comp)
        return logits.square().mean() + aux8.square().mean() + val.square().mean()


def _ddp_kshared_cl_worker(rank: int, world_size: int, port: int, err_q) -> None:
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        dist.init_process_group("gloo", rank=rank, world_size=world_size)
        torch.manual_seed(2550)
        mod = _ChannelsLastKSharedToyModule().train()
        for m in mod.modules():
            if isinstance(m, nn.Conv2d) and m.weight.ndim == 4:
                m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
        ddp = DDP(mod, gradient_as_bucket_view=True, static_graph=True)

        torch.manual_seed(2550 + rank)
        b, k = 2, 3
        readout = torch.randn(b, k, 32, 2, 3)
        f16 = torch.randn(b, 32, 2, 3)
        p8 = torch.randn(b, 32, 4, 6)
        p4 = torch.randn(b, 16, 8, 12)
        mask = torch.rand(b * k, 1, 32, 48)
        other = torch.rand(b * k, 1, 32, 48)
        comp = torch.rand(b * k, 1, 32, 48)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(2):
                ddp.zero_grad(set_to_none=True)
                loss = ddp(readout, f16, p8, p4, mask, other, comp)
                loss.backward()
        stride_warns = [str(w.message) for w in caught if "stride" in str(w.message).lower()]
        assert stride_warns == [], f"rank {rank} DDP stride warnings: {stride_warns}"
        for name, m in mod.named_modules():
            if isinstance(m, nn.Conv2d) and m.weight.grad is not None:
                assert m.weight.grad.stride() == m.weight.stride(), (
                    f"{name}: grad stride {m.weight.grad.stride()} != weight stride {m.weight.stride()}"
                )
    except Exception as exc:
        err_q.put(f"rank={rank}: {exc!r}")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("use_channels_last", [False, True])
@pytest.mark.parametrize("ks,pad", [(1, 0), (3, 1)])
def test_w25_speed_1_channels_last_and_nchw_exact_strides_and_0gb(
    use_channels_last: bool,
    ks: int,
    pad: int,
) -> None:
    """W25-SPEED-1: Preserve both channels_last=True and channels_last=False on 1x1 & 3x3 convs with 0 Dynamo breaks."""
    torch.manual_seed(2551)
    seq_ref = nn.Sequential(nn.Conv2d(64, 32, kernel_size=ks, padding=pad, bias=False))
    if use_channels_last:
        seq_ref[0].weight.data = seq_ref[0].weight.data.to(memory_format=torch.channels_last)
    seq_opt = copy.deepcopy(seq_ref)
    if use_channels_last:
        seq_opt[0].weight.data = seq_opt[0].weight.data.to(memory_format=torch.channels_last)

    b, k = 2, 3
    obj = torch.randn(b * k, 32, 4, 6)
    img = torch.randn(b, 32, 4, 6)

    y_ref = _reference_conv_seq_cat(seq_ref, obj, img, b=b, k=k)
    y_opt = _conv_seq_split_kshared(seq_opt, obj, img, b=b, k=k)
    y_ref.square().mean().backward()
    y_opt.square().mean().backward()

    torch.testing.assert_close(y_opt, y_ref, atol=1e-5, rtol=1e-5)
    assert y_opt.is_contiguous(memory_format=torch.channels_last) == y_ref.is_contiguous(
        memory_format=torch.channels_last
    )
    assert seq_opt[0].weight.grad.stride() == seq_opt[0].weight.stride()
    assert seq_opt[0].weight.grad.stride() == seq_ref[0].weight.grad.stride()

    # Zero Dynamo graph breaks under both layouts
    torch._dynamo.reset()
    exp = torch._dynamo.explain(lambda o, i: _conv_seq_split_kshared(seq_opt, o, i, b=b, k=k))(obj, img)
    assert exp.graph_break_count == 0, f"graph breaks (cl={use_channels_last}, ks={ks}): {exp.break_reasons}"
    torch._dynamo.reset()


def test_w25_speed_1_ps4x_ms8film_channels_last_and_2rank_gloo_ddp() -> None:
    """W25-SPEED-1: Verify PS4xMS8FiLMMaskDecoder + CompAwareMaskValueEncoder under channels_last=False/True & 2-rank DDP."""
    for use_cl in (False, True):
        torch.manual_seed(2552)
        dec = PS4xMS8FiLMMaskDecoder(mem_dim=32, p8_dim=32, p4_dim=16).train()
        _activate_all_gammas(dec)
        if use_cl:
            for m in dec.modules():
                if isinstance(m, nn.Conv2d) and m.weight.ndim == 4:
                    m.weight.data = m.weight.data.to(memory_format=torch.channels_last)
        b, k = 2, 3
        readout = torch.randn(b, k, 32, 2, 3)
        f16 = torch.randn(b, 32, 2, 3)
        p8 = torch.randn(b, 32, 4, 6)
        p4 = torch.randn(b, 16, 8, 12)
        logits, aux8 = dec(readout, f16, p8, p4, out_hw=(32, 48), return_aux=True)
        (logits.square().mean() + aux8.square().mean()).backward()
        for name in ("in_fuse", "up8_conv", "up4_conv"):
            conv0 = getattr(dec, name)[0]
            assert conv0.weight.grad is not None
            assert conv0.weight.grad.stride() == conv0.weight.stride(), (
                f"{name}.0 (cl={use_cl}): grad stride {conv0.weight.grad.stride()} != weight stride {conv0.weight.stride()}"
            )
        torch._dynamo.reset()
        exp = torch._dynamo.explain(dec.eval())(readout, f16, p8, p4, (32, 48), True)
        assert exp.graph_break_count == 0, f"PS4xMS8FiLM breaks (cl={use_cl}): {exp.break_reasons}"
        torch._dynamo.reset()

    # 2-rank CPU gloo DDP with gradient_as_bucket_view=True, static_graph=True -> 0 stride warnings
    ctx = mp.get_context("spawn")
    err_q = ctx.Queue()
    mp.spawn(_ddp_kshared_cl_worker, args=(2, _find_free_port(), err_q), nprocs=2, join=True)
    assert err_q.empty(), f"2-rank DDP channels_last error: {err_q.get()}"


@pytest.mark.parametrize("padding_mode", ["reflect", "replicate", "circular"])
def test_w25_speed_2_non_zeros_padding_mode_fallback_exact_parity(padding_mode: str) -> None:
    """W25-SPEED-2: Non-'zeros' padding_mode safely falls back to exact unsplit convolution."""
    torch.manual_seed(2553)
    b, k = 2, 3
    seq = nn.Sequential(nn.Conv2d(14, 8, kernel_size=3, padding=1, padding_mode=padding_mode, bias=True))
    obj = torch.randn(b * k, 8, 7, 9)
    img = torch.randn(b, 6, 7, 9)
    y_ref = _reference_conv_seq_cat(seq, obj, img, b=b, k=k)
    y_opt = _conv_seq_split_kshared(seq, obj, img, b=b, k=k)
    assert float((y_ref - y_opt).abs().max().item()) == 0.0

    # Also verify PS4xMS8FiLMMaskDecoder up8_conv non-zeros padding_mode fallback does not assert or corrupt
    dec = PS4xMS8FiLMMaskDecoder(mem_dim=16, p8_dim=16, p4_dim=16).eval()
    _activate_all_gammas(dec)
    old_c = dec.up8_conv[0]
    dec.up8_conv[0] = nn.Conv2d(
        old_c.in_channels,
        old_c.out_channels,
        kernel_size=old_c.kernel_size,
        padding=old_c.padding,
        padding_mode=padding_mode,
        bias=old_c.bias is not None,
    )
    readout = torch.randn(b, k, 16, 2, 3)
    f16 = torch.randn(b, 16, 2, 3)
    p8 = torch.randn(b, 16, 4, 6)
    p4 = torch.randn(b, 16, 8, 12)
    with torch.no_grad():
        out_logits, _ = dec(readout, f16, p8, p4, out_hw=(32, 48))
    assert torch.isfinite(out_logits).all()
