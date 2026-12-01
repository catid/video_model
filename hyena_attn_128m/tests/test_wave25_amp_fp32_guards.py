"""Wave-25 FP32 Autocast Guard Regression Tests (`W25-AMP-1..6`)."""

from __future__ import annotations

import traceback
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from src.models.components import HybridStemFPNNeck, _masked_proto_cosine
from src.models.distill_vos_models import CausalVideoDistillVOS
from src.models.st_blocks import CausalSTHyena2D1DBlock
from src.models.temporal_mem_attn import (
    AnchorCorrS16,
    MFBankCorr16,
    MemQualityHeadV2,
    ObjPtrCrossAttnModule,
)
from src.models.video_backbones import VideoViT5ConvStemBackbone


def _float_dtypes(obj: Any) -> List[torch.dtype]:
    out: List[torch.dtype] = []
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point():
            out.append(obj.dtype)
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            out.extend(_float_dtypes(x))
    elif isinstance(obj, dict):
        for x in obj.values():
            out.extend(_float_dtypes(x))
    return out


class _FP32DowncastSpy:
    """Detect any torch.bmm/matmul/mm/einsum/F.sdpa call whose all-FP32 inputs silently downcast to BF16."""

    def __init__(self) -> None:
        self.hits: List[Tuple[str, int, str, str]] = []
        self._orig: List[Tuple[Any, str, Any]] = []

    def _wrap(self, mod: Any, attr: str, op_name: str) -> None:
        orig = getattr(mod, attr)
        self._orig.append((mod, attr, orig))

        def wrapped(*args, **kwargs):
            in_dts = _float_dtypes(args) + _float_dtypes(kwargs)
            out = orig(*args, **kwargs)
            if in_dts and all(dt == torch.float32 for dt in in_dts):
                if any(dt == torch.bfloat16 for dt in _float_dtypes(out)):
                    fr = traceback.extract_stack()[-2]
                    self.hits.append((fr.filename, fr.lineno, fr.name, op_name))
            return out

        setattr(mod, attr, wrapped)

    def __enter__(self) -> "_FP32DowncastSpy":
        self._wrap(torch, "bmm", "torch.bmm")
        self._wrap(torch, "matmul", "torch.matmul")
        self._wrap(torch, "mm", "torch.mm")
        self._wrap(torch, "einsum", "torch.einsum")
        self._wrap(F, "scaled_dot_product_attention", "F.sdpa")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for mod, attr, orig in self._orig:
            setattr(mod, attr, orig)
        self._orig.clear()


def test_w25_amp_1_to_6_unit_fp32_parity_under_bf16_autocast():
    """Verify W25-AMP-1..6 retain exact FP32 outputs (0.00e+00 vs autocast OFF) under bf16 autocast."""
    torch.manual_seed(2511)

    # W25-AMP-1: _masked_proto_cosine (+ _masked_proto_cosine_multi if S1 stacked)
    b, c, h4, w4, k = 1, 32, 32, 48, 3
    e4 = F.normalize(torch.randn(b, c, h4, w4, dtype=torch.float32), dim=1)
    probs = torch.full((b, k, h4, w4), 1e-4, dtype=torch.float32)
    probs[0, 0, 4:10, 8:14] = 0.85
    probs[0, 1, 14:18, 22:26] = 0.70
    probs[0, 2, 2:24, 6:30] = 0.90

    spy = _FP32DowncastSpy()
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16), spy:
        sim_amp = _masked_proto_cosine(e4, probs)
    with torch.no_grad(), torch.amp.autocast("cpu", enabled=False):
        sim_ref = _masked_proto_cosine(e4, probs)
    assert sim_amp.dtype == torch.float32
    assert float((sim_amp - sim_ref).abs().max().item()) == 0.0
    assert spy.hits == []

    import src.models.components as comp_mod
    multi_fn = getattr(comp_mod, "_masked_proto_cosine_multi", None)
    if multi_fn is not None:
        spy_m = _FP32DowncastSpy()
        with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16), spy_m:
            o1, o2 = multi_fn(e4, (probs, 1.0 - probs))
        assert o1.dtype == torch.float32 and o2.dtype == torch.float32
        assert float((o1 - sim_ref).abs().max().item()) == 0.0
        assert spy_m.hits == []

    # W25-AMP-2 & W25-AMP-3: AnchorCorrS16 + MFBankCorr16 correspondence maps
    hc, wc, d_m, c_corr = 6, 8, 32, 16
    nc = hc * wc
    mf = MFBankCorr16(mem_dim=d_m, corr_dim=c_corr, max_full_tokens=256).eval()
    st_mf = mf.init_state(1, 2, hc, wc, torch.device("cpu"), torch.float32)
    st_mf.anchor_phi.normal_()
    st_mf.anchor_mask.uniform_(0.0, 1.0)
    st_mf.prev_phi.normal_()
    st_mf.prev_mask.uniform_(0.0, 1.0)
    st_mf.prev_vis_phi.normal_()
    st_mf.prev_vis_mask.uniform_(0.0, 1.0)
    st_mf.has_prev.fill_(True)
    st_mf.has_prev_vis.fill_(True)
    phi_cur = F.normalize(torch.randn(1, nc, c_corr), dim=-1)
    has_seen = torch.ones(1, 2, dtype=torch.bool)

    spy_corr = _FP32DowncastSpy()
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16), spy_corr:
        c_amp = AnchorCorrS16.compute_correspondence_maps(mf, phi_cur, st_mf, has_seen, hc, wc, hc, wc, torch.float32)
        _ = mf.compute_mf_extra_maps(phi_cur, st_mf, hc, wc, hc, wc, torch.float32)
    with torch.no_grad(), torch.amp.autocast("cpu", enabled=False):
        c_ref = AnchorCorrS16.compute_correspondence_maps(mf, phi_cur, st_mf, has_seen, hc, wc, hc, wc, torch.float32)
    assert float((c_amp - c_ref).abs().max().item()) == 0.0
    assert spy_corr.hits == [], f"Unexpected corr downcasts: {spy_corr.hits}"

    # W25-AMP-4: ObjPtrCrossAttnModule._mask_centroid & extract_pointer_and_centroid
    obj_ptr = ObjPtrCrossAttnModule(mem_dim=d_m, num_heads=4, num_recent_ptrs=2, num_long_ptrs=2).eval()
    feat_2d = torch.randn(1, 2, d_m, hc, wc, dtype=torch.float32)
    mask_s16 = torch.zeros(1, 2, hc, wc, dtype=torch.float32)
    mask_s16[0, 0, 1:3, 1:3] = 1.0
    mask_s16[0, 1, 3:5, 4:7] = 0.9

    spy_ptr = _FP32DowncastSpy()
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16), spy_ptr:
        c_amp = ObjPtrCrossAttnModule._mask_centroid(mask_s16, torch.float32)
        _, c2_amp = obj_ptr.extract_pointer_and_centroid(feat_2d, mask_s16, torch.float32)
    with torch.no_grad(), torch.amp.autocast("cpu", enabled=False):
        c_ref = ObjPtrCrossAttnModule._mask_centroid(mask_s16, torch.float32)
    assert c_amp.dtype == torch.float32 and c2_amp.dtype == torch.float32
    assert float((c_amp - c_ref).abs().max().item()) == 0.0
    assert float((c2_amp - c_ref).abs().max().item()) == 0.0
    assert spy_ptr.hits == [], f"Unexpected ptr downcasts: {spy_ptr.hits}"

    # W25-AMP-5: MemQualityHeadV2._extract_hidden
    mq = MemQualityHeadV2(mem_dim=d_m, hidden_dim=32, bottleneck_dim=16).eval()
    readout = torch.randn(1, 2, d_m, hc, wc)
    corr_2d = torch.randn(2, 17, hc, wc)
    disc_2d = torch.randn(2, 6, hc, wc)
    p_ptr = torch.randn(1, 2, 1, d_m)
    max_p = mask_s16.amax(dim=(-2, -1))
    area = mask_s16.sum(dim=(-2, -1))
    spy_mq = _FP32DowncastSpy()
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16), spy_mq:
        _ = mq._extract_hidden(readout, mask_s16, max_p, area, corr_2d, disc_2d, p_ptr, has_seen, has_seen, torch.float32)
    assert spy_mq.hits == [], f"Unexpected MemQualityHead downcasts: {spy_mq.hits}"

    # W25-AMP-6: CausalSTHyena2D1DBlock._compute_film_cond (both AMP FP32 weights AND pure bf16 weights)
    blk = CausalSTHyena2D1DBlock(
        dim=32,
        l_cache_hw=(4, 4),
        omega_hw=4.0,
        window_t=2,
        fft_backend="torch_fft",
        use_film=True,
        film_hidden_dim=16,
        num_registers_for_film=4,
    ).eval()
    x_2d = torch.randn(2, 4, 4, 32)
    regs_2d = torch.randn(2, 4, 32)
    spy_film = _FP32DowncastSpy()
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16), spy_film:
        cond_amp = blk._compute_film_cond(x_2d, regs_2d)
    assert cond_amp is not None and torch.isfinite(cond_amp).all()
    assert spy_film.hits == [], f"Unexpected FiLM RegisterPooling downcasts: {spy_film.hits}"
    # Pure bf16 weight cast safety (no dtype mismatch RuntimeError!)
    blk_bf16 = blk.to(dtype=torch.bfloat16)
    with torch.no_grad():
        cond_bf16 = blk_bf16._compute_film_cond(x_2d.to(torch.bfloat16), regs_2d.to(torch.bfloat16))
    assert cond_bf16 is not None and cond_bf16.dtype == torch.bfloat16 and torch.isfinite(cond_bf16).all()


def test_w25_amp_zero_runtime_model_downcasts_end_to_end():
    """Full end-to-end runtime spy across flagship VOS models under bf16 autocast -> ZERO downcasts."""
    torch.manual_seed(2512)
    b, t, k, h, w = 1, 3, 2, 64, 64
    frames = torch.randn(b, t, 3, h, w)
    pm = torch.zeros(b, t, k, h, w)
    pm[0, 0, 0, 12:36, 12:36] = 1.0
    pm[0, 0, 1, 30:52, 30:52] = 1.0
    hp = torch.zeros(b, t, k, dtype=torch.bool)
    hp[:, 0, :] = True
    vo = torch.ones(b, k, dtype=torch.bool)

    bb_kw: Dict[str, Any] = dict(
        stem_dims=(16, 32),
        dim=64,
        depth=4,
        num_heads=4,
        num_registers=4,
        block_pattern=("H_st", "G_st", "A_asym", "A_asym"),
        mlp_ratio=2.0,
        stem_mlp_ratio=2.0,
        window_t=4,
        fft_backend="torch_fft",
        drop_path_rate=0.0,
        grad_checkpointing=False,
        ref_hw=(64, 64),
        ref_t=3,
        stem_type="hyena",
        stage_depths=(1, 1),
        gdn_gate_rank=4,
        asym_kv_stride=2,
    )

    specs = [
        ("s8corr", "s8corr_memv3_16", "ps4x_s8corr_unc_itercorr2"),
        ("reidptr", "reidptr_s8corr_memv3_16", "ps4x_s8corr_unc_itercorr2"),
        ("mems8", "mems8_memv3_16", "ps4x_mems8_unc_itercorr2"),
        ("ms8film", "ms8corr_memv3_16", "ps4x_ms8film_unc_itercorr2"),
    ]
    for name, pv, dv in specs:
        bb = VideoViT5ConvStemBackbone(**bb_kw)
        neck = HybridStemFPNNeck(in_channels=(16, 32, 64), mem_dim=32, p8_dim=32, p4_dim=16)
        m = CausalVideoDistillVOS(
            arch_name=f"mini_{name}",
            backbone=bb,
            neck=neck,
            is_isotropic=False,
            mem_dim=32,
            p8_dim=32,
            p4_dim=16,
            max_recent_frames=3,
            mem_num_layers=1,
            propagator_version=pv,
            decoder_version=dv,
            mask_encoder_version="comp_aware",
        ).eval()
        spy = _FP32DowncastSpy()
        with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16), spy:
            _ = m(frames, pm, hp, valid_objects=vo, return_aux=True, return_features=True)
            st = m.init_streaming_state(b, k, h, w, frames.device, torch.bfloat16)
            for ti in range(t):
                _, _, st = m.streaming_step(frames[:, ti], pm[:, ti], hp[:, ti], st, valid_objects=vo)
        assert spy.hits == [], f"{name} leaked {len(spy.hits)} FP32->BF16 downcasts: {spy.hits[:5]}"


def test_w25_amp_zero_dynamo_graph_breaks():
    """All W25-AMP-1..6 autocast(enabled=False) guards must have 0 torch._dynamo graph breaks."""
    torch.manual_seed(2513)
    e4 = F.normalize(torch.randn(1, 16, 8, 8), dim=1)
    w4 = torch.rand(1, 2, 8, 8)
    torch._dynamo.reset()
    expl1 = torch._dynamo.explain(_masked_proto_cosine)(e4, w4)
    assert expl1.graph_break_count == 0, f"_masked_proto_cosine breaks: {expl1.break_reasons}"

    hc, wc, d_m, c_corr = 4, 4, 32, 16
    nc = hc * wc
    mf = MFBankCorr16(mem_dim=d_m, corr_dim=c_corr, max_full_tokens=256).eval()
    st_mf = mf.init_state(1, 2, hc, wc, torch.device("cpu"), torch.float32)
    phi_cur = F.normalize(torch.randn(1, nc, c_corr), dim=-1)
    has_seen = torch.ones(1, 2, dtype=torch.bool)
    torch._dynamo.reset()
    expl2 = torch._dynamo.explain(
        lambda p, hs: (
            AnchorCorrS16.compute_correspondence_maps(mf, p, st_mf, hs, hc, wc, hc, wc, torch.float32),
            mf.compute_mf_extra_maps(p, st_mf, hc, wc, hc, wc, torch.float32),
        )
    )(phi_cur, has_seen)
    assert expl2.graph_break_count == 0, f"corr breaks: {expl2.break_reasons}"

    obj_ptr = ObjPtrCrossAttnModule(mem_dim=d_m, num_heads=4, num_recent_ptrs=2, num_long_ptrs=2).eval()
    feat_2d = torch.randn(1, 2, d_m, hc, wc)
    mask_s16 = torch.rand(1, 2, hc, wc)
    torch._dynamo.reset()
    expl3 = torch._dynamo.explain(
        lambda f, m: obj_ptr.extract_pointer_and_centroid(f, m, torch.float32)
    )(feat_2d, mask_s16)
    assert expl3.graph_break_count == 0, f"obj_ptr breaks: {expl3.break_reasons}"

    mq = MemQualityHeadV2(mem_dim=d_m, hidden_dim=32, bottleneck_dim=16).eval()
    readout = torch.randn(1, 2, d_m, hc, wc)
    corr_2d = torch.randn(2, 17, hc, wc)
    disc_2d = torch.randn(2, 6, hc, wc)
    p_ptr = torch.randn(1, 2, 1, d_m)
    torch._dynamo.reset()
    expl4 = torch._dynamo.explain(
        lambda r, m: mq._extract_hidden(
            r, m, m.amax(dim=(-2, -1)), m.sum(dim=(-2, -1)), corr_2d, disc_2d, p_ptr, has_seen, has_seen, torch.float32
        )
    )(readout, mask_s16)
    assert expl4.graph_break_count == 0, f"mem_quality breaks: {expl4.break_reasons}"

    blk = CausalSTHyena2D1DBlock(
        dim=32,
        l_cache_hw=(4, 4),
        omega_hw=4.0,
        window_t=2,
        fft_backend="torch_fft",
        use_film=True,
        film_hidden_dim=16,
        num_registers_for_film=4,
    ).eval()
    torch._dynamo.reset()
    expl5 = torch._dynamo.explain(blk._compute_film_cond)(torch.randn(2, 4, 4, 32), torch.randn(2, 4, 32))
    assert expl5.graph_break_count == 0, f"film breaks: {expl5.break_reasons}"
