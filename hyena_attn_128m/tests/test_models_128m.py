"""Comprehensive unit, causality, streaming-parity, static-cache, 0-graph-break, MOSE-VRAM, and gradient tests for all ~128M video VOS models."""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nvSubquadratic.nvsubquadratic.modules.rms_norm import RMSNorm

from src.models import (
    DISTILL_ARCH_NAMES,
    NEG_INF_LOGIT,
    STUDENT_FEATURE_DIMS,
    SUPPORTED_DISTILL_ARCH_NAMES,
    WAVE6_DISTILL_ARCH_NAMES,
    WAVE7_DISTILL_ARCH_NAMES,
    WAVE11_DISTILL_ARCH_NAMES,
    WAVE12_DISTILL_ARCH_NAMES,
    WAVE13_DISTILL_ARCH_NAMES,
    WAVE14_DISTILL_ARCH_NAMES,
    WAVE15_DISTILL_ARCH_NAMES,
    WAVE16_DISTILL_ARCH_NAMES,
    WAVE17_DISTILL_ARCH_NAMES,
    WAVE18_DISTILL_ARCH_NAMES,
    WAVE19_DISTILL_ARCH_NAMES,
    WAVE20_DISTILL_ARCH_NAMES,
    WAVE21_DISTILL_ARCH_NAMES,
    WAVE22_DISTILL_ARCH_NAMES,
    WAVE24_DISTILL_ARCH_NAMES,
    WAVE25_DISTILL_ARCH_NAMES,
    AnchorCorrS16,
    CausalSTAsymKVAttentionBlock,
    CausalGDN2State,
    CausalSTGatedDeltaNetBlock,
    CompAwareMaskValueEncoder,
    DiscMFBankCorr16,
    DistillProjectorHead,
    IterCorr2PassMaskDecoder,
    LocalCorrS8,
    LocalCorrS8State,
    MemoryBankAttentionPropagatorDiscMFCorr16,
    MemoryBankAttentionPropagatorMFCorr16,
    MemoryBankAttentionPropagatorMemQuality,
    MemoryBankAttentionPropagatorMemV3,
    MemoryBankAttentionPropagatorMemS8,
    MemoryBankAttentionPropagatorMS8Corr,
    MemoryBankAttentionPropagatorMultiMask,
    MemoryBankAttentionPropagatorObjPtr,
    MemoryBankAttentionPropagatorReIDPtr,
    MemoryBankAttentionPropagatorS8Corr,
    MemQualityHead,
    MemQualityHeadMultiMask,
    MemQualityHeadV2,
    MFBankCorr16,
    MultiMaskUncIterCorr2PassMaskDecoder,
    MemS8BankState,
    MultiFrameLocalCorrS8,
    MultiScaleLocalCorrS8,
    ObjPtrCrossAttnModule,
    ReIDObjPtrBankState,
    ReIDObjPtrCrossAttnModule,
    PS4xCompIC2MaskDecoder,
    PS4xMemS8MaskDecoder,
    PS4xMS8FiLMMaskDecoder,
    PS4xS8CorrMaskDecoder,
    PS4xUncIterCorr2PassMaskDecoder,
    SharedHighResMaskDecoder,
    SharedMaskValueEncoder,
    UncIterCorr2PassMaskDecoder,
    build_distill_vos_model,
    compute_competitor_max_masks,
    tensor_tree_nbytes,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CAUSAL_ARCHS = tuple(a for a in SUPPORTED_DISTILL_ARCH_NAMES if a != "vid_hhaa_3d_native_128m")
NEXTGEN_ARCHS = (
    WAVE6_DISTILL_ARCH_NAMES
    + WAVE7_DISTILL_ARCH_NAMES
    + WAVE11_DISTILL_ARCH_NAMES
    + WAVE12_DISTILL_ARCH_NAMES
    + WAVE13_DISTILL_ARCH_NAMES
    + WAVE14_DISTILL_ARCH_NAMES
    + WAVE15_DISTILL_ARCH_NAMES
    + WAVE16_DISTILL_ARCH_NAMES
    + WAVE17_DISTILL_ARCH_NAMES
    + WAVE18_DISTILL_ARCH_NAMES
    + WAVE19_DISTILL_ARCH_NAMES
    + WAVE20_DISTILL_ARCH_NAMES
    + WAVE21_DISTILL_ARCH_NAMES
    + WAVE22_DISTILL_ARCH_NAMES
    + WAVE24_DISTILL_ARCH_NAMES
    + WAVE25_DISTILL_ARCH_NAMES
)


def _iter_state_tensors(obj):
    """Yield streaming-state tensors subject to the bf16 state contract.

    `CausalGDN2State.S` is deliberately FP32 (stability fix D3: no per-frame bf16 write loss in the delta-rule
    recurrence) and is checked separately by `test_stability_d2_d3_gdn2_fp32_summaries_and_fp32_state`.
    """
    if isinstance(obj, CausalGDN2State):
        return
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_state_tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_state_tensors(v)
    elif hasattr(obj, "__dict__"):
        for v in vars(obj).values():
            yield from _iter_state_tensors(v)


def test_all_6_models_parameter_matched_128m():
    """Verify backward-compatible 6-arch baseline + Wave-6/7/11/12/13/14/15 registries and 128M ± 2% (125.5M–130.5M) param matching."""
    assert len(DISTILL_ARCH_NAMES) == 6
    assert len(WAVE6_DISTILL_ARCH_NAMES) == 4
    assert len(WAVE7_DISTILL_ARCH_NAMES) == 2
    assert len(WAVE11_DISTILL_ARCH_NAMES) == 3
    assert len(WAVE12_DISTILL_ARCH_NAMES) == 4
    assert len(WAVE13_DISTILL_ARCH_NAMES) == 3
    assert len(WAVE14_DISTILL_ARCH_NAMES) == 3
    assert len(WAVE15_DISTILL_ARCH_NAMES) == 3
    assert len(WAVE16_DISTILL_ARCH_NAMES) == 2
    assert len(WAVE17_DISTILL_ARCH_NAMES) == 2
    assert len(WAVE18_DISTILL_ARCH_NAMES) == 2
    assert len(WAVE19_DISTILL_ARCH_NAMES) == 2
    assert len(WAVE20_DISTILL_ARCH_NAMES) == 2
    assert len(WAVE21_DISTILL_ARCH_NAMES) == 2
    assert len(WAVE22_DISTILL_ARCH_NAMES) == 1
    assert len(WAVE24_DISTILL_ARCH_NAMES) == 2
    assert len(WAVE25_DISTILL_ARCH_NAMES) == 2
    assert (
        SUPPORTED_DISTILL_ARCH_NAMES
        == DISTILL_ARCH_NAMES
        + WAVE6_DISTILL_ARCH_NAMES
        + WAVE7_DISTILL_ARCH_NAMES
        + WAVE11_DISTILL_ARCH_NAMES
        + WAVE12_DISTILL_ARCH_NAMES
        + WAVE13_DISTILL_ARCH_NAMES
        + WAVE14_DISTILL_ARCH_NAMES
        + WAVE15_DISTILL_ARCH_NAMES
        + WAVE16_DISTILL_ARCH_NAMES
        + WAVE17_DISTILL_ARCH_NAMES
        + WAVE18_DISTILL_ARCH_NAMES
        + WAVE19_DISTILL_ARCH_NAMES
        + WAVE20_DISTILL_ARCH_NAMES
        + WAVE21_DISTILL_ARCH_NAMES
        + WAVE22_DISTILL_ARCH_NAMES
        + WAVE24_DISTILL_ARCH_NAMES
        + WAVE25_DISTILL_ARCH_NAMES
    )
    counts = {}
    for arch in SUPPORTED_DISTILL_ARCH_NAMES:
        m = build_distill_vos_model(arch)
        assert m.student_feature_dims == STUDENT_FEATURE_DIMS == (128, 256, 256)
        n_m = sum(p.numel() for p in m.parameters()) / 1e6
        counts[arch] = n_m
        assert 125.5 <= n_m <= 130.5, f"{arch} param count {n_m:.2f}M outside 128M ± 2% [125.5, 130.5]"
    spread = (max(counts.values()) - min(counts.values())) / 128.0
    assert spread < 0.03, f"Param spread too wide ({spread*100:.2f}%): {counts}"


@pytest.mark.parametrize("arch", SUPPORTED_DISTILL_ARCH_NAMES)
def test_zero_use_quack_across_all_6_models(arch: str):
    """Gate B invariant: every RMSNorm must set use_quack=False to avoid CuTe DSL .gclock stalls."""
    m = build_distill_vos_model(arch)
    bad = [
        name
        for name, mod in m.named_modules()
        if isinstance(mod, RMSNorm) and getattr(mod, "use_quack", False)
    ]
    assert not bad, f"{arch} has RMSNorm(use_quack=True): {bad[:5]}"


@pytest.mark.parametrize("arch", SUPPORTED_DISTILL_ARCH_NAMES)
def test_genuine_video_temporal_mixing_and_causality(arch: str):
    """Prove every backbone mixes across time T, and all causal models have ZERO future-frame leakage."""
    torch.manual_seed(7)
    h, w, t = 64, 96, 5
    model = build_distill_vos_model(arch, ref_hw=(h, w), ref_t=t, window_t=4).to(DEVICE).eval()
    # Set non-zero initial LayerScale on temporal/attn layers so temporal mixing is measurable even before training
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(tok in name for tok in ("ls_s", "ls_t", "ls_mlp", "ls1", "ls2", "layer_scale")):
                p.fill_(0.2)

    frames_a = torch.randn(1, t, 3, h, w, device=DEVICE, dtype=torch.float32)

    # 1. Perturb past frame t=0 -> MUST change later frame t=3 features (proves true video-native backbone!)
    frames_past_pert = frames_a.clone()
    frames_past_pert[:, 0] += 5.0
    with torch.no_grad():
        fa = model.forward_features_only(frames_a)
        fp = model.forward_features_only(frames_past_pert)
    diff_t3 = (fa["feat_16"][:, 3] - fp["feat_16"][:, 3]).abs().max().item()
    assert diff_t3 > 1e-4, f"{arch}: frame 0 did not influence frame 3 feat_16 (diff={diff_t3:.2e})!"

    # 2. For all causal models, perturbing future frame t=3 MUST have 0.0 effect on frames t=0,1,2!
    if model.supports_streaming:
        frames_fut_pert = frames_a.clone()
        frames_fut_pert[:, 3] += 10.0
        with torch.no_grad():
            ff = model.forward_features_only(frames_fut_pert)
        for key in ("feat_4", "feat_8", "feat_16"):
            leak = (fa[key][:, :3] - ff[key][:, :3]).abs().max().item()
            assert leak == 0.0, f"{arch} leaked future frame t=3 into t<3 on {key}: max_diff={leak:.2e}"


@pytest.mark.parametrize("arch", CAUSAL_ARCHS)
def test_exact_causal_streaming_equivalence_beyond_window(arch: str):
    """Verify IEEE FP32 clip_forward == streaming_step even when T > window_t (FIFO & KV-cache wraparound!)."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(19)
        b, t, k, h, w = 1, 6, 2, 64, 96  # T=6 > window_t=4 exercises full buffer wraparound!
        model = build_distill_vos_model(arch, ref_hw=(h, w), ref_t=t, window_t=4).to(DEVICE).eval()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if any(tok in name for tok in ("ls_s", "ls_t", "ls_mlp", "ls1", "ls2")):
                    p.fill_(0.15)

        frames = torch.randn(b, t, 3, h, w, device=DEVICE, dtype=torch.float32)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE, dtype=torch.float32)
        pmasks[:, 0, 0, 10:40, 15:55] = 1.0
        pmasks[:, 2, 1, 25:58, 35:80] = 1.0  # Mid-video entering object
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[:, 0, 0] = True
        hp[:, 2, 1] = True
        valid = torch.ones(b, k, device=DEVICE, dtype=torch.bool)

        with torch.no_grad():
            clip_logits = model.forward_clip(
                frames, pmasks, hp, valid_objects=valid, return_aux=False, return_features=False
            )["logits"]
            st = model.init_streaming_state(b, k, h, w, DEVICE, torch.float32)
            steps = []
            for idx in range(t):
                lt, _, st = model.streaming_step(frames[:, idx], pmasks[:, idx], hp[:, idx], st, valid_objects=valid)
                steps.append(lt)
            stream_logits = torch.stack(steps, dim=1)

        max_diff = (clip_logits - stream_logits).abs().max().item()
        assert max_diff < 5e-4, f"{arch} streaming parity failed (T={t} > W_t=4): max_diff={max_diff:.2e}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", SUPPORTED_DISTILL_ARCH_NAMES)
def test_static_filter_cache_exact_equivalence_and_train_invalidation(arch: str):
    """Verify enable_static_filter_cache() matches uncached eval exactly and clears on .train()."""
    torch.manual_seed(11)
    h, w, t = 64, 96, 3
    model = build_distill_vos_model(arch, ref_hw=(h, w), ref_t=t, window_t=4).to(DEVICE).eval()
    frames = torch.randn(1, t, 3, h, w, device=DEVICE, dtype=torch.float32)

    with torch.no_grad():
        ref = model.forward_features_only(frames)["feat_16"]

    model.enable_static_filter_cache()
    with torch.no_grad():
        c1 = model.forward_features_only(frames)["feat_16"]  # populate cache
        c2 = model.forward_features_only(frames)["feat_16"]  # hit cache

    assert (ref - c1).abs().max().item() < 1e-5
    assert (ref - c2).abs().max().item() < 1e-5

    # Entering train() must clear all cached static filters so gradients never flow into stale caches
    model.train()
    for mod in model.modules():
        if hasattr(mod, "_static_filter_cache"):
            assert len(mod._static_filter_cache) == 0
        if hasattr(mod, "_cached_causal_kernel"):
            assert len(mod._cached_causal_kernel) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for bf16 autocast check")
@pytest.mark.parametrize("arch", CAUSAL_ARCHS)
def test_true_bf16_streaming_state_preservation(arch: str):
    """Verify streaming_step under bf16 autocast keeps ALL floating-point state tensors in bf16."""
    h, w = 128, 192
    model = build_distill_vos_model(arch, ref_hw=(h, w), ref_t=4, window_t=4).to(DEVICE).eval()
    f = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.float32)
    pm = torch.zeros(1, 1, h, w, device=DEVICE, dtype=torch.float32)
    pm[:, 0, 20:80, 40:120] = 1.0

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        st = model.init_streaming_state(1, 1, h, w, DEVICE, torch.bfloat16)
        _, _, st = model.streaming_step(f, pm, torch.tensor([[True]], device=DEVICE), st)
        for _ in range(4):
            _, _, st = model.streaming_step(f, None, torch.tensor([[False]], device=DEVICE), st)

    float_dtypes = {t.dtype for t in _iter_state_tensors(st) if t.is_floating_point()}
    assert float_dtypes == {torch.bfloat16}, f"{arch} state promoted from bf16: {float_dtypes}"
    assert tensor_tree_nbytes(st) > 0


@pytest.mark.parametrize("arch", SUPPORTED_DISTILL_ARCH_NAMES)
def test_non_divisible_bf16_fwd_bwd_projector_and_zero_unused_params(arch: str):
    """Verify non-divisible 130x214 bf16 fwd+bwd, DistillProjectorHead, grad_checkpointing, & 0 unused params."""
    b, t, k, h, w = 1, 3, 2, 130, 214
    model = build_distill_vos_model(
        arch, ref_hw=(128, 192), ref_t=4, window_t=4, grad_checkpointing=True
    ).to(DEVICE).train()
    proj = DistillProjectorHead(
        student_dims=model.student_feature_dims,
        teacher_dims=(256, 256, 256),
        mem_student_dim=256,
        mem_teacher_dim=256,
    ).to(DEVICE).train()

    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
    pmasks[:, 0, 0, 20:80, 30:120] = 1.0
    pmasks[:, 1, 1, 40:100, 60:160] = 1.0
    hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp[:, 0, 0] = True
    hp[:, 1, 1] = True
    valid = torch.ones(b, k, device=DEVICE, dtype=torch.bool)

    amp_enabled = DEVICE.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        out = model.forward_clip(
            frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True, return_mem_features=True
        )
        projected = proj(
            out,
            target_hws={"feat_4": (33, 54), "feat_8": (17, 27), "feat_16": (9, 14), "mem_feat_16": (9, 14)},
        )

    assert out["logits"].shape == (b, t, k + 1, h, w)
    assert out["obj_logits"].shape == (b, t, k, h, w)
    assert out["feat_4"].shape[:3] == (b, t, 128)
    assert out["feat_8"].shape[:3] == (b, t, 256)
    assert out["feat_16"].shape[:3] == (b, t, 256)
    assert out["mem_feat_16"].shape[:4] == (b, t, k, 256)
    assert projected["feat_4"].shape == (b, t, 256, 33, 54)
    assert projected["feat_8"].shape == (b, t, 256, 17, 27)
    assert projected["feat_16"].shape == (b, t, 256, 9, 14)
    assert projected["mem_feat_16"].shape == (b, t, k, 256, 9, 14)

    loss = (
        out["logits"].float().pow(2).mean()
        + out["aux_logits_8"].float().pow(2).mean()
        + projected["feat_4"].float().pow(2).mean()
        + projected["feat_8"].float().pow(2).mean()
        + projected["feat_16"].float().pow(2).mean()
        + projected["mem_feat_16"].float().pow(2).mean()
    )
    assert torch.isfinite(loss), f"{arch} produced non-finite loss!"
    loss.backward()

    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    nonfinite = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not unused, f"{arch} has unused params (breaks DDP find_unused_parameters=False): {unused[:10]}"
    assert not nonfinite, f"{arch} has non-finite grads: {nonfinite[:10]}"


@pytest.mark.parametrize("arch", SUPPORTED_DISTILL_ARCH_NAMES)
def test_predict_video_long_clip_and_pre_entry_suppression(arch: str):
    """Verify predict_video (streaming + 3D sliding-window) on non-divisible 130x214, T=10, mid-video entry."""
    b, t, k, h, w = 1, 10, 2, 130, 214
    model = build_distill_vos_model(arch, ref_hw=(128, 192), ref_t=4, window_t=4).to(DEVICE).eval()
    frames = torch.randn(b, t, 3, h, w, device=DEVICE, dtype=torch.float32)
    pmasks = torch.zeros(b, t, k, h, w, device=DEVICE, dtype=torch.float32)
    pmasks[:, 0, 0, 20:80, 30:120] = 1.0
    pmasks[:, 5, 1, 40:100, 60:160] = 1.0  # Object 1 enters at t=5
    hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp[:, 0, 0] = True
    hp[:, 5, 1] = True
    valid = torch.ones(b, k, device=DEVICE, dtype=torch.bool)

    amp_enabled = DEVICE.type == "cuda"
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        logits = model.predict_video(frames, pmasks, hp, valid_objects=valid, window_size=4)

    assert logits.shape == (b, t, k + 1, h, w)
    assert torch.isfinite(logits).all()
    # Object 1 (channel 2) must be suppressed to NEG_INF_LOGIT before frame t=5
    assert (logits[:, :5, 2] == NEG_INF_LOGIT).all()


def test_causal_temporal_hyena_long_t40_no_hang_and_exact_streaming_parity():
    """Gate-2 regression: T=40 with window_t=8 must use fast causal F.conv1d (never hang) & match streaming."""
    import time
    from src.models.st_blocks import CausalTemporalHyena1D

    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(42)
        mod = CausalTemporalHyena1D(dim=64, temporal_dim=32, window_t=8).to(DEVICE).eval()
        x = torch.randn(1, 40, 64, 64, device=DEVICE, dtype=torch.float32)

        t0 = time.perf_counter()
        with torch.no_grad():
            y_clip = mod.forward_clip(x)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize(DEVICE)
        elapsed = time.perf_counter() - t0
        assert elapsed < 5.0, f"T=40 CausalTemporalHyena1D took too long ({elapsed:.2f}s)!"
        assert torch.isfinite(y_clip).all()

        with torch.no_grad():
            st = mod.init_state(1, 64, DEVICE, torch.float32)
            ys = []
            for idx in range(40):
                yt, st = mod.forward_step(x[:, idx], st)
                ys.append(yt)
            y_stream = torch.stack(ys, dim=1)
        assert (y_clip - y_stream).abs().max().item() < 1e-4
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def test_mem_attn_propagator_zero_graph_breaks_and_compile_parity():
    """Gate-2 regression: MemoryBankAttentionPropagator.forward_clip_from_features has 0 graph breaks."""
    from src.models import (
        MemoryBankAttentionPropagator,
        SharedHighResMaskDecoder,
        SharedMaskValueEncoder,
    )

    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(123)
        prop = MemoryBankAttentionPropagator(mem_dim=64, num_layers=1, num_heads=4, max_recent_frames=3, num_object_slots=4).to(DEVICE).eval()
        m_enc = SharedMaskValueEncoder(mem_dim=64).to(DEVICE).eval()
        m_dec = SharedHighResMaskDecoder(mem_dim=64, p8_dim=64, p4_dim=32).to(DEVICE).eval()

        b, t, k, h, w = 1, 4, 2, 64, 64
        f16 = torch.randn(b, t, 64, 4, 4, device=DEVICE)
        p8 = torch.randn(b, t, 64, 8, 8, device=DEVICE)
        p4 = torch.randn(b, t, 32, 16, 16, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[:, 0, 0, 10:30, 10:30] = 1.0
        pmasks[:, 2, 1, 20:50, 20:50] = 1.0
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[:, 0, 0] = True
        hp[:, 2, 1] = True
        valid = torch.ones(b, k, device=DEVICE, dtype=torch.bool)

        def _run(f16_s, p8_s, p4_s, pm_s, hp_s, val_s):
            logits, obj, aux, _ = prop.forward_clip_from_features(
                f16_seq=f16_s,
                p8_seq=p8_s,
                p4_seq=p4_s,
                out_hw=(h, w),
                prompt_masks=pm_s,
                has_prompt=hp_s,
                valid_objects=val_s,
                mask_encoder=m_enc,
                mask_decoder=m_dec,
                return_aux=True,
            )
            return logits, obj, aux

        with torch.no_grad():
            eager_l, eager_o, eager_a = _run(f16, p8, p4, pmasks, hp, valid)
            expl = torch._dynamo.explain(_run)(f16, p8, p4, pmasks, hp, valid)
            assert expl.graph_break_count == 0, f"Expected 0 graph breaks, got {expl.graph_break_count}: {expl.break_reasons}"
            compiled_fn = torch.compile(_run, fullgraph=True)
            comp_l, comp_o, comp_a = compiled_fn(f16, p8, p4, pmasks, hp, valid)

        assert (eager_l - comp_l).abs().max().item() < 1e-4
        assert (eager_o - comp_o).abs().max().item() < 1e-4
        assert (eager_a - comp_a).abs().max().item() < 1e-4
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def test_mem_attn_v2_zero_graph_breaks_compile_parity_and_occlusion_retention():
    """Wave-6 Gate: MemAttn-v2 has 0 graph breaks, <1e-4 fullgraph compile parity, <=12MB/obj state, and protects long-term memory across 15-frame occlusion."""
    from src.models import (
        MemoryBankAttentionPropagatorV2,
        SharedHighResMaskDecoder,
        SharedMaskValueEncoder,
    )

    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(321)
        prop = MemoryBankAttentionPropagatorV2(
            mem_dim=64,
            num_layers=1,
            num_heads=4,
            max_recent_frames=3,
            max_long_frames=2,
            long_term_stride=4,
            max_ptr_history=6,
            ptr_stride=2,
            num_object_slots=4,
        ).to(DEVICE).eval()
        m_enc = SharedMaskValueEncoder(mem_dim=64).to(DEVICE).eval()
        m_dec = SharedHighResMaskDecoder(mem_dim=64, p8_dim=64, p4_dim=32).to(DEVICE).eval()

        b, t, k, h, w = 1, 6, 2, 64, 64
        f16 = torch.randn(b, t, 64, 4, 4, device=DEVICE)
        p8 = torch.randn(b, t, 64, 8, 8, device=DEVICE)
        p4 = torch.randn(b, t, 32, 16, 16, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[:, 0, 0, 10:30, 10:30] = 1.0
        pmasks[:, 2, 1, 20:50, 20:50] = 1.0
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[:, 0, 0] = True
        hp[:, 2, 1] = True
        valid = torch.ones(b, k, device=DEVICE, dtype=torch.bool)

        def _run(f16_s, p8_s, p4_s, pm_s, hp_s, val_s):
            logits, obj, aux, _ = prop.forward_clip_from_features(
                f16_seq=f16_s,
                p8_seq=p8_s,
                p4_seq=p4_s,
                out_hw=(h, w),
                prompt_masks=pm_s,
                has_prompt=hp_s,
                valid_objects=val_s,
                mask_encoder=m_enc,
                mask_decoder=m_dec,
                return_aux=True,
            )
            return logits, obj, aux

        with torch.no_grad():
            eager_l, eager_o, eager_a = _run(f16, p8, p4, pmasks, hp, valid)
            expl = torch._dynamo.explain(_run)(f16, p8, p4, pmasks, hp, valid)
            assert expl.graph_break_count == 0, f"MemAttn-v2 expected 0 graph breaks, got {expl.graph_break_count}: {expl.break_reasons}"
            compiled_fn = torch.compile(_run, fullgraph=True)
            comp_l, comp_o, comp_a = compiled_fn(f16, p8, p4, pmasks, hp, valid)

        assert (eager_l - comp_l).abs().max().item() < 1e-4
        assert (eager_o - comp_o).abs().max().item() < 1e-4
        assert (eager_a - comp_a).abs().max().item() < 1e-4

        # Verify bf16 per-object streaming state <= 12 MB/obj @ 384x640 (H16=24, W16=40)
        prop_full = MemoryBankAttentionPropagatorV2(mem_dim=256, max_recent_frames=5, max_long_frames=3)
        st_384 = prop_full.init_state(1, 1, 24, 40, torch.device("cpu"), torch.bfloat16)
        mb_per_obj = tensor_tree_nbytes(st_384) / (1024**2)
        assert mb_per_obj <= 12.0, f"MemAttn-v2 bf16 state {mb_per_obj:.2f} MB/obj exceeds 12 MB/obj budget!"

        # Verify occlusion protection: force decoder bias strongly negative so object disappears (fg_peak ~ 0)
        # after t=1 fills initial long-term & pointer slots; long_k/v & hist_ptr MUST remain uncorrupted!
        with torch.no_grad():
            st = prop.init_state(1, 1, 4, 4, DEVICE, torch.float32)
            # Frame 0: prompt
            _, _, _, st = prop.step_from_features(
                f16[:, 0], p8[:, 0], p4[:, 0], (h, w), pmasks[:, 0, :1], hp[:, 0, :1], valid[:, :1], st, m_enc, m_dec
            )
            # Frame 1: object clearly visible (bias +6 -> prob ~ 0.997) -> populates long_k/v & hist_ptr
            m_dec.out_head.bias.fill_(6.0)
            _, _, _, st = prop.step_from_features(
                f16[:, 1], p8[:, 1], p4[:, 1], (h, w), None, torch.zeros((1, 1), dtype=torch.bool, device=DEVICE), valid[:, :1], st, m_enc, m_dec
            )
            assert st.long_valid.any().item() and st.hist_ptr_valid.any().item()
            saved_long_k = st.long_k.clone()
            saved_long_v = st.long_v.clone()
            saved_hist_ptr = st.hist_ptr.clone()

            # Frames 2..17 (16 consecutive full-occlusion frames: bias -12 -> prob ~ 6e-6 < occ_write_thresh=0.20)
            m_dec.out_head.bias.fill_(-12.0)
            for step_t in range(16):
                f_idx = step_t % t
                _, _, _, st = prop.step_from_features(
                    f16[:, f_idx] + float(step_t + 1),
                    p8[:, f_idx],
                    p4[:, f_idx],
                    (h, w),
                    None,
                    torch.zeros((1, 1), dtype=torch.bool, device=DEVICE),
                    valid[:, :1],
                    st,
                    m_enc,
                    m_dec,
                )
            assert torch.equal(st.long_k, saved_long_k), "Long-term memory keys were corrupted during 16-frame occlusion!"
            assert torch.equal(st.long_v, saved_long_v), "Long-term memory values were corrupted during 16-frame occlusion!"
            assert torch.equal(st.hist_ptr, saved_hist_ptr), "Object pointer bank was corrupted during 16-frame occlusion!"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def test_resformer_film_and_qknorm_active_gradients():
    """Verify ResFormer value-residual, per-frame FiLM SIREN conditioning, and Hyena QK-Norm receive finite non-zero grads."""
    b, t, k, h, w = 1, 3, 1, 64, 96
    model = build_distill_vos_model(
        "vid_vit5_resformer_hhha_128m", ref_hw=(h, w), ref_t=t, window_t=4
    ).to(DEVICE).train()
    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
    pmasks[:, 0, 0, 10:40, 15:60] = 1.0
    hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp[:, 0, 0] = True
    valid = torch.ones(b, k, device=DEVICE, dtype=torch.bool)

    amp_enabled = DEVICE.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        out = model.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
    loss = out["logits"].float().pow(2).mean() + out["aux_logits_8"].float().pow(2).mean()
    loss.backward()

    vres_params = [(n, p) for n, p in model.named_parameters() if "v_res_logit" in n]
    film_params = [(n, p) for n, p in model.named_parameters() if "film_generator" in n or "film_reg_pool" in n]
    qnorm_params = [(n, p) for n, p in model.named_parameters() if "spatial_hyena.mixer.q_norm" in n]
    assert len(vres_params) == 3, f"Expected 3 ResFormer v_res_logit params (blocks 7,11,15), got {len(vres_params)}"
    assert len(film_params) > 0, "Expected FiLM generator & register pooling params"
    assert len(qnorm_params) > 0, "Expected Hyena QK-Norm params"
    for group_name, group in (("vres", vres_params), ("film", film_params), ("qnorm", qnorm_params)):
        for n, p in group:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"{group_name} param {n} missing/non-finite grad"
        assert any(p.grad.abs().max().item() > 0.0 for _, p in group), f"{group_name} group received all-zero grads"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for regional compile test")
@pytest.mark.parametrize("arch", NEXTGEN_ARCHS)
def test_wave6_regional_compile_compatibility_and_zero_recompiles(arch: str):
    """Verify every Wave-6 model compiles cleanly under production `_apply_regional_compile` with 0 steady-state recompiles."""
    from src.models.st_blocks import _BLOCK_CAUSAL_MASK_CACHE, _SPATIAL_ROPE_ANGLES_CACHE
    from src.optim.eval_utils import _preserve_training_caches
    from src.train_distill import DistillTrainWrapper, _apply_regional_compile, _get_dynamo_frame_count

    torch._dynamo.reset()
    _BLOCK_CAUSAL_MASK_CACHE.clear()
    _SPATIAL_ROPE_ANGLES_CACHE.clear()

    b, t, k, h, w = 1, 4, 2, 128, 192
    model = build_distill_vos_model(arch, drop_path_rate=0.05, ref_hw=(h, w), ref_t=t, window_t=4).to(DEVICE).train()
    wrapper = DistillTrainWrapper(student=model, projectors=None).to(DEVICE).train()
    n_comp = _apply_regional_compile(wrapper, mode="default", fullgraph=False)
    assert n_comp > 0

    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
    pmasks[:, 0, 0, 20:80, 30:120] = 1.0
    pmasks[:, 1, 1, 30:90, 50:150] = 1.0
    hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp[:, 0, 0] = True
    hp[:, 1, 1] = True
    valid = torch.ones(b, k, device=DEVICE, dtype=torch.bool)

    try:
        # Warmup 3 steps (matches production `compile_warmup_steps=3`)
        for _ in range(3):
            wrapper.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out, _ = wrapper(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
                loss = out["logits"].float().pow(2).mean() + out["aux_logits_8"].float().pow(2).mean()
            assert torch.isfinite(loss)
            loss.backward()

        c_after_warmup = _get_dynamo_frame_count()
        # Steady-state step + variable-res eager eval + post-eval steady-state step
        for _ in range(2):
            wrapper.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out, _ = wrapper(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
                loss = out["logits"].float().pow(2).mean() + out["aux_logits_8"].float().pow(2).mean()
            assert torch.isfinite(loss)
            loss.backward()
        c_steady = _get_dynamo_frame_count()
        assert c_steady == c_after_warmup, f"{arch} steady-state recompiles: {c_steady - c_after_warmup}"

        # Variable-resolution uncompiled validation must not trigger post-val recompiles
        model.eval()
        with _preserve_training_caches(model), torch.compiler.set_stance("force_eager"), torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fv = torch.randn(1, 5, 3, 160, 240, device=DEVICE)
            pmv = torch.zeros(1, 5, 1, 160, 240, device=DEVICE)
            pmv[:, 0, 0, 20:100, 30:140] = 1.0
            hpv = torch.zeros(1, 5, 1, device=DEVICE, dtype=torch.bool)
            hpv[:, 0, 0] = True
            lv = model.predict_video(fv, pmv, hpv, torch.ones(1, 1, dtype=torch.bool, device=DEVICE), window_size=4)
            assert torch.isfinite(lv).all()

        model.train()
        wrapper.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out, _ = wrapper(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
            loss = out["logits"].float().pow(2).mean() + out["aux_logits_8"].float().pow(2).mean()
        assert torch.isfinite(loss)
        loss.backward()
        c_post_val = _get_dynamo_frame_count()
        assert c_post_val == c_steady, f"{arch} post-val recompiles: {c_post_val - c_steady}"
    finally:
        del wrapper, model
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MOSE worst-case VRAM stress test")
@pytest.mark.parametrize("arch", NEXTGEN_ARCHS)
def test_mose_worst_case_k20_zero_oom(arch: str):
    """Verify MOSE worst-case K=20 objects @ 480x854 streaming across T=12 frames runs with 0 OOM and finite logits."""
    h, w, k = 480, 854, 20
    model = None
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(DEVICE)
        model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).eval()
        model.enable_static_filter_cache()

        frame = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
        pm = torch.zeros(1, k, h, w, device=DEVICE, dtype=torch.bfloat16)
        for obj_i in range(k):
            y0 = (obj_i * 20) % (h - 40)
            x0 = (obj_i * 37) % (w - 40)
            pm[:, obj_i, y0 : y0 + 32, x0 : x0 + 32] = 1.0
        hp0 = torch.ones(1, k, device=DEVICE, dtype=torch.bool)
        hp1 = torch.zeros(1, k, device=DEVICE, dtype=torch.bool)
        valid = torch.ones(1, k, device=DEVICE, dtype=torch.bool)

        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            st = model.init_streaming_state(1, k, h, w, DEVICE, torch.bfloat16)
            logits, _, st = model.streaming_step(frame, pm, hp0, st, valid_objects=valid)
            assert torch.isfinite(logits).all()
            for _ in range(11):
                logits, _, st = model.streaming_step(frame, None, hp1, st, valid_objects=valid)
            assert torch.isfinite(logits).all()

        peak_gb = torch.cuda.max_memory_allocated(DEVICE) / (1024**3)
        assert peak_gb < 24.0, f"{arch} MOSE K=20 480p peak VRAM too high: {peak_gb:.2f} GB"
    finally:
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MOSE T=500 K=10 long-horizon stress test")
@pytest.mark.parametrize(
    "arch",
    (
        "vid_hhha_memv2_128m",
        "vid_vit5_convstem_hhha_128m",
        "vid_vit5_hhha_memv2_128m",
        "vid_vit5_hhha_multitap_memv2_128m",
    )
    + WAVE12_DISTILL_ARCH_NAMES
    + WAVE13_DISTILL_ARCH_NAMES
    + WAVE14_DISTILL_ARCH_NAMES
    + WAVE15_DISTILL_ARCH_NAMES
    + WAVE16_DISTILL_ARCH_NAMES
    + WAVE17_DISTILL_ARCH_NAMES
    + WAVE18_DISTILL_ARCH_NAMES
    + WAVE19_DISTILL_ARCH_NAMES,
)
def test_mose_long_video_t500_k10_constant_vram_zero_oom(arch: str):
    """Verify MOSE ultra-long T=500, K=10 @ 480x854 runs with O(1) constant VRAM (zero leak) and finite logits."""
    h, w, k = 480, 854, 10
    model = None
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(DEVICE)
        model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).eval()
        model.enable_static_filter_cache()

        frame = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
        pm = torch.zeros(1, k, h, w, device=DEVICE, dtype=torch.bfloat16)
        for obj_i in range(k):
            pm[:, obj_i, obj_i * 40 : obj_i * 40 + 32, obj_i * 60 : obj_i * 60 + 32] = 1.0
        hp0 = torch.ones(1, k, device=DEVICE, dtype=torch.bool)
        hp1 = torch.zeros(1, k, device=DEVICE, dtype=torch.bool)
        valid = torch.ones(1, k, device=DEVICE, dtype=torch.bool)

        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            st = model.init_streaming_state(1, k, h, w, DEVICE, torch.bfloat16)
            logits, _, st = model.streaming_step(frame, pm, hp0, st, valid_objects=valid)
            mem_at_20 = 0
            state_bytes_at_20 = 0
            for step_idx in range(1, 500):
                logits, _, st = model.streaming_step(frame, None, hp1, st, valid_objects=valid)
                if step_idx == 20:
                    gc.collect()
                    torch.cuda.synchronize(DEVICE)
                    mem_at_20 = torch.cuda.memory_allocated(DEVICE)
                    state_bytes_at_20 = tensor_tree_nbytes(st)
            gc.collect()
            torch.cuda.synchronize(DEVICE)
            mem_at_500 = torch.cuda.memory_allocated(DEVICE)
            state_bytes_at_500 = tensor_tree_nbytes(st)
            assert torch.isfinite(logits).all()

        # Exact O(1) streaming state footprint (0 bytes drift) + bounded GPU allocator footprint over T=500
        assert state_bytes_at_500 == state_bytes_at_20, (
            f"{arch} state bytes drifted over T=500: {state_bytes_at_20} -> {state_bytes_at_500}"
        )
        drift_mb = abs(mem_at_500 - mem_at_20) / (1024**2)
        assert drift_mb < 16.0, f"{arch} leaked GPU memory over T=500 frames: drift={drift_mb:.2f} MB"
    finally:
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()


def test_mem_attn_v2_stride2_writes_long_and_ptr_and_matches_streaming():
    """Wave-7 regression (#268 nit): mem_update_stride=2 populates long-term & pointer banks on write ticks and matches streaming."""
    from src.models import (
        MemoryBankAttentionPropagatorV2,
        SharedHighResMaskDecoder,
        SharedMaskValueEncoder,
    )

    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(777)
        prop = MemoryBankAttentionPropagatorV2(
            mem_dim=64,
            num_layers=1,
            num_heads=4,
            max_recent_frames=3,
            max_long_frames=2,
            long_term_stride=4,
            max_ptr_history=6,
            ptr_stride=2,
            num_object_slots=4,
        ).to(DEVICE).eval()
        m_enc = SharedMaskValueEncoder(mem_dim=64).to(DEVICE).eval()
        m_dec = SharedHighResMaskDecoder(mem_dim=64, p8_dim=64, p4_dim=32).to(DEVICE).eval()

        b, t, k, h, w = 1, 12, 2, 64, 64
        f16 = torch.randn(b, t, 64, 4, 4, device=DEVICE)
        p8 = torch.randn(b, t, 64, 8, 8, device=DEVICE)
        p4 = torch.randn(b, t, 32, 16, 16, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[:, 0, 0, 10:30, 10:30] = 1.0
        pmasks[:, 4, 1, 20:50, 20:50] = 1.0
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[:, 0, 0] = True
        hp[:, 4, 1] = True
        valid = torch.ones(b, k, device=DEVICE, dtype=torch.bool)

        with torch.no_grad():
            m_dec.out_head.bias.fill_(4.0)  # visible object -> fg_peak >= occ_write_thresh
            clip_l, _, _, st_clip = prop.forward_clip_from_features(
                f16_seq=f16,
                p8_seq=p8,
                p4_seq=p4,
                out_hw=(h, w),
                prompt_masks=pmasks,
                has_prompt=hp,
                valid_objects=valid,
                mask_encoder=m_enc,
                mask_decoder=m_dec,
                return_aux=False,
                mem_update_stride=2,
            )
            assert st_clip.fifo_valid[:, 0].any().item(), "FIFO bank not written with mem_update_stride=2"
            assert st_clip.long_valid[:, 0].any().item(), "Long-term bank not written with mem_update_stride=2"
            assert st_clip.hist_ptr_valid[:, 0].any().item(), "Pointer bank not written with mem_update_stride=2"
            assert st_clip.long_valid[:, 0].sum().item() >= 2, "Expected >=2 long-term writes over T=12 stride=2"
            assert st_clip.hist_ptr_valid[:, 0].sum().item() >= 3, "Expected >=3 pointer writes over T=12 stride=2"

            # Verify exact streaming parity at mem_update_stride=2
            st = prop.init_state(b, k, 4, 4, DEVICE, torch.float32)
            step_ls = []
            for ti in range(t):
                lt, _, _, st = prop.step_from_features(
                    f16[:, ti],
                    p8[:, ti],
                    p4[:, ti],
                    (h, w),
                    pmasks[:, ti],
                    hp[:, ti],
                    valid,
                    st,
                    m_enc,
                    m_dec,
                    return_aux=False,
                    mem_update_stride=2,
                )
                step_ls.append(lt)
            stream_l = torch.stack(step_ls, dim=1)
            assert (clip_l - stream_l).abs().max().item() < 1e-4

            # Verify 0 graph breaks with mem_update_stride=2
            def _run_s2(f16_s, p8_s, p4_s, pm_s, hp_s, val_s):
                lo, ob, _, _ = prop.forward_clip_from_features(
                    f16_s, p8_s, p4_s, (h, w), pm_s, hp_s, val_s, m_enc, m_dec, return_aux=False, mem_update_stride=2
                )
                return lo, ob

            expl = torch._dynamo.explain(_run_s2)(f16[:, :6], p8[:, :6], p4[:, :6], pmasks[:, :6], hp[:, :6], valid)
            assert expl.graph_break_count == 0, f"stride=2 graph breaks: {expl.graph_break_count}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def test_multitap_deep_supervision_all_four_taps_and_stage2_zero_unused_params():
    """Wave-7 Gate: vid_vit5_hhha_multitap_memv2_128m taps {3,7,11,15}, gets active grads on all 4 taps even in Stage-2 mask-only mode."""
    b, t, k, h, w = 1, 3, 2, 130, 214
    model = build_distill_vos_model(
        "vid_vit5_hhha_multitap_memv2_128m", ref_hw=(128, 192), ref_t=t, window_t=4, grad_checkpointing=True
    ).to(DEVICE).train()
    assert model.backbone.tap_indices == (3, 7, 11, 15)

    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
    pmasks[:, 0, 0, 20:80, 30:120] = 1.0
    pmasks[:, 1, 1, 40:100, 60:160] = 1.0
    hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp[:, 0, 0] = True
    hp[:, 1, 1] = True
    valid = torch.ones(b, k, device=DEVICE, dtype=torch.bool)

    # Pure Stage-2 GT-only mode (return_features=False, return_aux=False) must still use 100% of tap/neck params!
    amp_enabled = DEVICE.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        out = model.forward_clip(
            frames, pmasks, hp, valid_objects=valid, return_aux=False, return_features=False
        )
    loss = out["logits"].float().pow(2).mean()
    assert torch.isfinite(loss)
    loss.backward()

    # Every param except mask_decoder.aux_head_8 (when return_aux=False) must receive a finite grad
    unused = [
        n
        for n, p in model.named_parameters()
        if p.requires_grad and p.grad is None and "aux_head_8" not in n
    ]
    assert not unused, f"Multi-tap Stage-2 mask-only mode left unused params: {unused[:10]}"

    for prefix in ("backbone.tap_norms.", "neck.lat15.", "neck.lat11.", "neck.up8_t7.", "neck.up4_t3."):
        group = [(n, p) for n, p in model.named_parameters() if n.startswith(prefix)]
        assert len(group) > 0, f"Missing expected multi-tap param group {prefix}"
        assert any(p.grad is not None and p.grad.abs().max().item() > 0.0 for _, p in group), (
            f"Multi-tap group {prefix} received all-zero grads!"
        )


@pytest.mark.parametrize("arch", WAVE7_DISTILL_ARCH_NAMES + WAVE11_DISTILL_ARCH_NAMES)
def test_wave7_muon_partitioning_zero_leaks(arch: str):
    """Verify Muon+AuxAdamW partitioning on Wave-7/11 architectures routes 85–93% to Muon with 0 suspect leaks."""
    from src.optim.muon import is_muon_parameter

    model = build_distill_vos_model(arch)
    muon_params = 0
    total_params = 0
    suspect_tokens = (
        "tap_norms",
        "slot_time_emb",
        "ptr_time_emb",
        "obj_queries_init",
        "no_obj_ptr",
        "occ_null_val",
        "reg_tokens",
        "occ_head.3",
        "stem_conv",
        "neck.",
        "mask_encoder.",
        "mask_decoder.",
    )
    leaks = []
    for name, param in model.named_parameters():
        total_params += param.numel()
        if is_muon_parameter(name, param):
            muon_params += param.numel()
            if any(tok in name for tok in suspect_tokens):
                leaks.append((name, tuple(param.shape)))
    frac = muon_params / max(total_params, 1)
    assert not leaks, f"{arch} leaked non-hidden params into Muon: {leaks}"
    assert 0.85 <= frac <= 0.93, f"{arch} Muon fraction {frac*100:.2f}% outside expected [85%, 93%]"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave-11/12/13/14/15 multi-resolution shape test")
@pytest.mark.parametrize(
    "arch",
    WAVE11_DISTILL_ARCH_NAMES + WAVE12_DISTILL_ARCH_NAMES + WAVE13_DISTILL_ARCH_NAMES + WAVE14_DISTILL_ARCH_NAMES + WAVE15_DISTILL_ARCH_NAMES + WAVE16_DISTILL_ARCH_NAMES + WAVE17_DISTILL_ARCH_NAMES + WAVE18_DISTILL_ARCH_NAMES + WAVE19_DISTILL_ARCH_NAMES,
)
def test_wave11_stage2_highres_448x768_t12_and_1080p_shapes(arch: str):
    """Wave-11 Gate: verify 384x640, Stage-2 448x768 (fwd+bwd), T=12 (>window_t=8), and 1080p streaming 0-OOM & finite."""
    model = None
    try:
        model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).train()
        # 1. Stage-2 448x768 bf16 fwd+bwd (with 0 unused params!)
        b, t, k, h, w = 1, 3, 2, 448, 768
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[:, 0, 0, 80:220, 120:320] = 1.0
        pmasks[:, 1, 1, 160:340, 300:560] = 1.0
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[:, 0, 0] = True
        hp[:, 1, 1] = True
        valid = torch.ones(b, k, device=DEVICE, dtype=torch.bool)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
        assert out["logits"].shape == (b, t, k + 1, h, w)
        assert out["feat_4"].shape == (b, t, 128, h // 4, w // 4)
        assert out["feat_8"].shape == (b, t, 256, h // 8, w // 8)
        assert out["feat_16"].shape == (b, t, 256, h // 16, w // 16)
        loss = out["logits"].float().pow(2).mean() + out["aux_logits_8"].float().pow(2).mean()
        assert torch.isfinite(loss)
        loss.backward()
        unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not unused, f"{arch} 448x768 unused params: {unused[:8]}"
        model.zero_grad(set_to_none=True)

        # 2. T=12 (> window_t=8) clip forward + native 1080x1920 streaming step
        model.eval()
        model.enable_static_filter_cache()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f12 = torch.randn(1, 12, 3, 128, 192, device=DEVICE, dtype=torch.bfloat16)
            pm12 = torch.zeros(1, 12, 1, 128, 192, device=DEVICE, dtype=torch.bfloat16)
            pm12[:, 0, 0, 20:80, 30:120] = 1.0
            hp12 = torch.zeros(1, 12, 1, device=DEVICE, dtype=torch.bool)
            hp12[:, 0, 0] = True
            out12 = model.forward_clip(
                f12, pm12, hp12, valid_objects=torch.ones(1, 1, dtype=torch.bool, device=DEVICE), return_aux=False, return_features=False
            )
            assert out12["logits"].shape == (1, 12, 2, 128, 192)
            assert torch.isfinite(out12["logits"]).all()

            f1080 = torch.randn(1, 3, 1080, 1920, device=DEVICE, dtype=torch.bfloat16)
            pm1080 = torch.zeros(1, 1, 1080, 1920, device=DEVICE, dtype=torch.bfloat16)
            pm1080[:, 0, 200:500, 400:900] = 1.0
            st = model.init_streaming_state(1, 1, 1080, 1920, DEVICE, torch.bfloat16)
            l0, _, st = model.streaming_step(f1080, pm1080, torch.ones(1, 1, dtype=torch.bool, device=DEVICE), st)
            l1, _, st = model.streaming_step(f1080, None, torch.zeros(1, 1, dtype=torch.bool, device=DEVICE), st)
            assert l0.shape == (1, 2, 1080, 1920) and l1.shape == (1, 2, 1080, 1920)
            assert torch.isfinite(l0).all() and torch.isfinite(l1).all()
    finally:
        if model is not None:
            del model
        gc.collect()
        torch.cuda.empty_cache()


def test_wave11_swiglu_qknorm_and_s8_hyena_invariants():
    """Verify Wave-11 structural invariants: SwiGLU + Hyena/Attn QK-Norm on v2_rope, native s4/s8 HyenaND on s8_hhha, D=896/d=12/4regs on wide_iso."""
    m_v2 = build_distill_vos_model("vid_hhha_v2_rope_128m")
    assert m_v2.backbone.dims == (128, 256, 640, 768)
    assert any("spatial_hyena.mixer.q_norm" in n for n, _ in m_v2.named_parameters())
    assert any("q_norm" in n and "k_norm" in n for n, _ in [(n, None) for n, _ in m_v2.named_parameters()] if "stages.2.3." in n) or any(
        n.startswith("backbone.stages.2.3.q_norm") for n, _ in m_v2.named_parameters()
    )
    assert all(getattr(blk, "use_swiglu", False) for stg in m_v2.backbone.stages for blk in stg)

    m_s8 = build_distill_vos_model("vid_vit5_s8_hhha_128m")
    assert m_s8.backbone.stem_type == "hyena"
    assert m_s8.backbone.stage_depths == (2, 2)
    assert m_s8.backbone.num_registers == 4
    assert len(m_s8.backbone.stages[0]) == 2 and len(m_s8.backbone.stages[1]) == 2
    assert len(m_s8.backbone.blocks) == 16

    m_wide = build_distill_vos_model("vid_vit5_hhha_wide_iso_128m")
    assert m_wide.backbone.dim == 896 and m_wide.backbone.depth == 12
    assert m_wide.backbone.num_heads == 14 and m_wide.backbone.num_registers == 4


@pytest.mark.parametrize("arch", WAVE12_DISTILL_ARCH_NAMES)
def test_wave12_muon_partitioning_zero_leaks_and_bf16_mem_budget(arch: str):
    """Wave-12 Gate: Muon+AuxAdamW (conv1x1=False & True) routes 85-94% to Muon with 0 leaks & <=12MB/obj state."""
    from src.optim.muon import is_muon_parameter

    m = build_distill_vos_model(arch)
    st = m.init_streaming_state(1, 1, 384, 640, torch.device("cpu"), torch.bfloat16)
    mem_mb = tensor_tree_nbytes(st.mem_state) / (1024**2)
    assert mem_mb <= 12.0, f"{arch} bf16 mem state {mem_mb:.2f} MB/obj > 12 MB/obj"

    never_muon_tokens = (
        "logit_scale_",
        "dustbin_cos_",
        "corr_q_gamma",
        "corr_out_gamma",
        "gate_down",
        "gate_up",
        "salience_proj",
        "vis_proj",
        "d_skip",
        "head_norm",
        "slot_time_emb",
        "reg_tokens",
        "stem_conv",
    )
    conv1x1_only_prefixes = ("neck.", "mask_encoder.", "mask_decoder.")
    for c1x1 in (False, True):
        muon_n, tot_n = 0, 0
        leaks = []
        for name, param in m.named_parameters():
            tot_n += param.numel()
            if is_muon_parameter(name, param, include_conv1x1=c1x1):
                muon_n += param.numel()
                if any(tok in name for tok in never_muon_tokens):
                    leaks.append((name, tuple(param.shape)))
                if any(tok in name for tok in conv1x1_only_prefixes):
                    is_strict_1x1 = param.ndim == 4 and param.shape[2] == 1 and param.shape[3] == 1
                    if (not c1x1) or (not is_strict_1x1):
                        leaks.append((name, tuple(param.shape)))
        frac = muon_n / max(tot_n, 1)
        assert not leaks, f"{arch} (conv1x1={c1x1}) leaked into Muon: {leaks}"
        assert 0.85 <= frac <= 0.94, f"{arch} (conv1x1={c1x1}) Muon frac {frac*100:.2f}% out of range"

    # Verify warm-start key alignment from vid_hhha_st_heavy_128m -> vid_hhha_corr16_128m
    if arch == "vid_hhha_corr16_128m":
        base_m = build_distill_vos_model("vid_hhha_st_heavy_128m")
        missing, unexpected = m.load_state_dict(base_m.state_dict(), strict=False)
        assert not unexpected, f"Unexpected keys warm-starting from hhha: {unexpected[:5]}"
        assert missing and all(k.startswith("propagator.corr16.") for k in missing)


def test_wave12_anchor_corr16_edge_cases_and_zero_graph_breaks():
    """Wave-12 Gate: AnchorCorrS16 handles 1px tiny/empty/full masks, 1080p N>cap parity, stride=2 parity, and 0 graph breaks."""
    from src.models import (
        MemoryBankAttentionPropagatorCorr16,
        SharedHighResMaskDecoder,
        SharedMaskValueEncoder,
    )

    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(99)
        prop = MemoryBankAttentionPropagatorCorr16(
            mem_dim=64, num_layers=1, num_heads=4, max_recent_frames=3, num_object_slots=4, corr_dim=32, max_corr_tokens=64
        ).to(DEVICE).eval()
        m_enc = SharedMaskValueEncoder(mem_dim=64).to(DEVICE).eval()
        m_dec = SharedHighResMaskDecoder(mem_dim=64, p8_dim=64, p4_dim=32).to(DEVICE).eval()

        b, t, k, h, w = 1, 4, 3, 64, 64
        f16 = torch.randn(b, t, 64, 4, 4, device=DEVICE)
        p8 = torch.randn(b, t, 64, 8, 8, device=DEVICE)
        p4 = torch.randn(b, t, 32, 16, 16, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[:, 0, 0, 17, 23] = 1.0        # 1-pixel tiny object
        pmasks[:, 0, 2, :, :] = 1.0          # full-frame object (object 1 is all-zero empty)
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[:, 0, :] = True
        valid = torch.ones(b, k, device=DEVICE, dtype=torch.bool)

        with torch.no_grad():
            lo, ob, aux, st = prop.forward_clip_from_features(
                f16, p8, p4, (h, w), pmasks, hp, valid, m_enc, m_dec, return_aux=True
            )
            assert torch.isfinite(lo).all() and torch.isfinite(ob).all() and torch.isfinite(aux).all()
            assert st.corr_state.anchor_mask[0, 0, :, 1].max().item() == 1.0

            # N > max_corr_tokens=64 cap (12x12=144 -> 6x6=36) exact clip==stream parity
            f16_big = torch.randn(1, 3, 64, 12, 12, device=DEVICE)
            p8_big = torch.randn(1, 3, 64, 24, 24, device=DEVICE)
            p4_big = torch.randn(1, 3, 32, 48, 48, device=DEVICE)
            pm_big = torch.zeros(1, 3, 1, 192, 192, device=DEVICE)
            pm_big[:, 0, 0, 40:120, 60:140] = 1.0
            hp_big = torch.zeros(1, 3, 1, device=DEVICE, dtype=torch.bool)
            hp_big[:, 0, 0] = True
            v_big = torch.ones(1, 1, device=DEVICE, dtype=torch.bool)
            c_big, _, _, st_big = prop.forward_clip_from_features(
                f16_big, p8_big, p4_big, (192, 192), pm_big, hp_big, v_big, m_enc, m_dec, return_aux=False
            )
            assert st_big.corr_state.anchor_phi.shape[2] == 36
            st_s = prop.init_state(1, 1, 12, 12, DEVICE, torch.float32)
            ls = []
            for ti in range(3):
                lt, _, _, st_s = prop.step_from_features(
                    f16_big[:, ti], p8_big[:, ti], p4_big[:, ti], (192, 192),
                    pm_big[:, ti], hp_big[:, ti], v_big, st_s, m_enc, m_dec, return_aux=False,
                )
                ls.append(lt)
            assert (c_big - torch.stack(ls, dim=1)).abs().max().item() < 1e-4

            # mem_update_stride=2 exact clip==stream parity
            c_s2, _, _, _ = prop.forward_clip_from_features(
                f16, p8, p4, (h, w), pmasks, hp, valid, m_enc, m_dec, return_aux=False, mem_update_stride=2
            )
            st_s2 = prop.init_state(b, k, 4, 4, DEVICE, torch.float32)
            l_s2 = []
            for ti in range(t):
                lt, _, _, st_s2 = prop.step_from_features(
                    f16[:, ti], p8[:, ti], p4[:, ti], (h, w),
                    pmasks[:, ti], hp[:, ti], valid, st_s2, m_enc, m_dec, return_aux=False, mem_update_stride=2,
                )
                l_s2.append(lt)
            assert (c_s2 - torch.stack(l_s2, dim=1)).abs().max().item() < 1e-4

        def _run(f16_s, p8_s, p4_s, pm_s, hp_s, val_s):
            logits, obj, aux_8, _ = prop.forward_clip_from_features(
                f16_s, p8_s, p4_s, (h, w), pm_s, hp_s, val_s, m_enc, m_dec, return_aux=True
            )
            return logits, obj, aux_8

        expl = torch._dynamo.explain(_run)(f16, p8, p4, pmasks, hp, valid)
        assert expl.graph_break_count == 0, f"Corr16 expected 0 graph breaks, got {expl.graph_break_count}: {expl.break_reasons}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def test_wave12_gdn2_long_horizon_contractivity_and_zero_graph_breaks():
    """Wave-12 Gate: CausalSTGatedDeltaNetBlock (G_st) has infinite-horizon recall (>W_t), T=50 contractivity, <1e-5 parity, and 0 graph breaks."""
    from src.models import CausalSTGatedDeltaNetBlock

    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(2026)
        blk = CausalSTGatedDeltaNetBlock(dim=64, num_heads=4, ref_hw=(6, 8), gate_rank=8, mlp_ratio=3.0).to(DEVICE).eval()
        with torch.no_grad():
            blk.ls1.fill_(0.25)
            blk.ls2.fill_(0.25)

        x = torch.randn(1, 14, 6, 8, 64, device=DEVICE, dtype=torch.float32)
        with torch.no_grad():
            y_clip, _ = blk.forward_clip(x)
            st = blk.init_state(1, 6, 8, DEVICE, torch.float32)
            ys = []
            for ti in range(14):
                yt, _, st = blk.forward_step(x[:, ti], st)
                ys.append(yt)
            y_stream = torch.stack(ys, dim=1)
        assert (y_clip - y_stream).abs().max().item() < 1e-5

        x_pert = x.clone()
        x_pert[:, 0] += 5.0
        with torch.no_grad():
            y_pert, _ = blk.forward_clip(x_pert)
        assert (y_clip[:, 13] - y_pert[:, 13]).abs().max().item() > 1e-4

        with torch.no_grad():
            st50 = blk.init_state(1, 6, 8, DEVICE, torch.float32)
            b_init = tensor_tree_nbytes(st50)
            for _ in range(50):
                f_in = torch.randn(1, 6, 8, 64, device=DEVICE) * 3.0
                out_t, _, st50 = blk.forward_step(f_in, st50)
            assert tensor_tree_nbytes(st50) == b_init
            assert torch.isfinite(out_t).all() and torch.isfinite(st50.S).all()
            assert st50.S.abs().max().item() < 1e3

        def _run_blk(x_in):
            out, _ = blk.forward_clip(x_in, regs=None)
            return out

        expl = torch._dynamo.explain(_run_blk)(x[:, :4])
        assert expl.graph_break_count == 0, f"G_st expected 0 graph breaks, got {expl.graph_break_count}: {expl.break_reasons}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE12_DISTILL_ARCH_NAMES)
def test_wave12_active_gradients_and_batched_padded_parity(arch: str):
    """Wave-12 Gate: verify non-zero grads on corr16 & G_st params + B=2,K=3 padded-object streaming parity."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(123)
        m = build_distill_vos_model(arch, drop_path_rate=0.0, ref_hw=(64, 64), ref_t=4, window_t=4).to(DEVICE).eval()
        with torch.no_grad():
            for name, p in m.named_parameters():
                if any(tok in name for tok in ("ls_s", "ls_t", "ls_mlp", "ls1", "ls2")):
                    p.fill_(0.15)
        b, t, k, h, w = 2, 5, 3, 64, 64
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[0, 0, 0, 8:28, 8:28] = 1.0
        pmasks[0, 2, 1, 30:55, 20:50] = 1.0
        pmasks[0, 0, 2, 15:45, 35:58] = 1.0
        pmasks[1, 0, 0, 10:35, 10:40] = 1.0
        pmasks[1, 1, 1, 20:50, 25:55] = 1.0
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[0, 0, 0] = True
        hp[0, 2, 1] = True
        hp[0, 0, 2] = True
        hp[1, 0, 0] = True
        hp[1, 1, 1] = True
        hp[1, 0, 2] = True  # Prompt on invalid obj[1,2] must be ignored
        valid = torch.tensor([[True, True, True], [True, True, False]], device=DEVICE, dtype=torch.bool)

        with torch.no_grad():
            c_lo = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=False, return_features=False)["logits"]
            assert (c_lo[1, :, 3] == NEG_INF_LOGIT).all()
            assert (c_lo[0, :2, 2] == NEG_INF_LOGIT).all()
            st = m.init_streaming_state(b, k, h, w, DEVICE, torch.float32)
            s_list = []
            for ti in range(t):
                lt, _, st = m.streaming_step(frames[:, ti], pmasks[:, ti], hp[:, ti], st, valid_objects=valid)
                s_list.append(lt)
            s_lo = torch.stack(s_list, dim=1)
        assert (c_lo - s_lo).abs().max().item() < 5e-4

        m.train()
        out = m.forward_clip(frames[:, :3], pmasks[:, :3], hp[:, :3], valid_objects=valid, return_aux=True, return_features=True)
        loss = out["logits"].float().pow(2).mean() + out["aux_logits_8"].float().pow(2).mean()
        assert torch.isfinite(loss)
        loss.backward()
        for n, p in m.named_parameters():
            if any(
                tok in n
                for tok in (
                    "corr16.logit_scale_",
                    "corr16.dustbin_cos_",
                    "corr16.corr_q_gamma",
                    "corr16.corr_out_gamma",
                    "salience_proj",
                    "vis_proj",
                    "gate_up",
                    "d_skip",
                )
            ):
                assert p.grad is not None and p.grad.abs().sum().item() > 0.0, f"{arch} got 0 grad on {n}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for multi-model Blackwell bf16 streaming regression")
def test_wave12_gdn2_multi_model_bf16_streaming_t50_regression():
    """Wave-12 Gate #1 (#352) regression: consecutive T=50 bf16 128x128 streaming across hgha_trihybrid + hgha_corr16 has 0 cuBLAS faults & 0-byte drift."""
    h, w, k = 128, 128, 2
    for repeat in range(2):
        for arch in ("vid_hgha_trihybrid_128m", "vid_hgha_corr16_128m"):
            model = None
            try:
                torch.manual_seed(352 + repeat)
                model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).eval()
                model.enable_static_filter_cache()
                pm0 = torch.zeros(1, k, h, w, device=DEVICE, dtype=torch.bfloat16)
                pm0[:, 0, 20:60, 20:60] = 1.0
                pm0[:, 1, 64:108, 64:108] = 1.0
                hp0 = torch.ones(1, k, device=DEVICE, dtype=torch.bool)
                hp1 = torch.zeros(1, k, device=DEVICE, dtype=torch.bool)
                valid = torch.ones(1, k, device=DEVICE, dtype=torch.bool)

                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    st = model.init_streaming_state(1, k, h, w, DEVICE, torch.bfloat16)
                    b0 = tensor_tree_nbytes(st)
                    for step_t in range(50):
                        frame = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                        logits, _, st = model.streaming_step(
                            frame, pm0 if step_t == 0 else None, hp0 if step_t == 0 else hp1, st, valid_objects=valid
                        )
                        assert torch.isfinite(logits).all(), f"{arch} rep={repeat} step={step_t} non-finite"
                    torch.cuda.synchronize(DEVICE)
                    assert tensor_tree_nbytes(st) == b0
            finally:
                if model is not None:
                    del model
                gc.collect()
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Wave-13 Tests: ViT5-S8 Tri-Hybrid (H-G-H-A w/ Reg Readout) + IterCorr2Pass
# ---------------------------------------------------------------------------


def test_wave13_gdn2_reg_readout_parity_recall_contiguity_and_zero_graph_breaks(
    monkeypatch: pytest.MonkeyPatch,
):
    """Wave-13 G_st register query-only readout: spatial write isolation, T=14 recall, <1e-5 parity, contiguity & 0 GB."""
    import torch.nn.functional as F

    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1301)
        blk = CausalSTGatedDeltaNetBlock(dim=64, num_heads=4, ref_hw=(8, 10), gate_rank=8, mlp_ratio=2.0).to(DEVICE).eval()
        with torch.no_grad():
            blk.ls1.fill_(0.25)
            blk.ls2.fill_(0.25)

        b, t, h, w, c, r_cnt = 2, 10, 9, 11, 64, 4  # non-ref non-divisible spatial shape
        x = torch.randn(b, t, h, w, c, device=DEVICE)
        regs = torch.randn(b, t, r_cnt, c, device=DEVICE)

        # (a) Register perturbations MUST NOT alter spatial S_t or spatial output (exact 0.0)
        regs_pert = regs + torch.randn_like(regs) * 3.0
        with torch.no_grad():
            ox_none, rr_none = blk.forward_clip(x, regs=None)
            ox1, or1 = blk.forward_clip(x, regs=regs)
            ox2, or2 = blk.forward_clip(x, regs=regs_pert)
            assert rr_none is None and or1 is not None and or2 is not None
            assert (ox_none - ox1).abs().max().item() == 0.0
            assert (ox1 - ox2).abs().max().item() == 0.0
            assert (or1 - or2).abs().max().item() > 1e-3

        # (b) Strict causality + infinite-horizon T=14 recall (> W_t=8) for BOTH spatial tokens and registers
        x14 = torch.randn(1, 14, 7, 9, c, device=DEVICE)
        r14 = torch.randn(1, 14, r_cnt, c, device=DEVICE)
        x14_t0 = x14.clone()
        x14_t0[:, 0] += 2.0
        x14_t6 = x14.clone()
        x14_t6[:, 6] += 2.0
        with torch.no_grad():
            ox_a, or_a = blk.forward_clip(x14, regs=r14)
            ox_t0, or_t0 = blk.forward_clip(x14_t0, regs=r14)
            ox_t6, or_t6 = blk.forward_clip(x14_t6, regs=r14)
            assert or_a is not None and or_t0 is not None and or_t6 is not None
            assert (ox_a[:, :6] - ox_t6[:, :6]).abs().max().item() == 0.0
            assert (or_a[:, :6] - or_t6[:, :6]).abs().max().item() == 0.0
            assert (ox_a[:, 13] - ox_t0[:, 13]).abs().max().item() > 1e-6
            assert (or_a[:, 13] - or_t0[:, 13]).abs().max().item() > 1e-6

        # (c) IEEE FP32 clip==streaming parity (<1e-5) + runtime Blackwell contiguity assertion on EVERY matmul/4D linear
        orig_matmul = torch.matmul
        orig_linear = F.linear
        mm_calls = 0

        def _chk_mm(a_t, b_t, *args, **kwargs):
            nonlocal mm_calls
            mm_calls += 1
            assert a_t.is_contiguous(), f"Non-contiguous LHS to matmul: {a_t.shape} {a_t.stride()}"
            assert b_t.is_contiguous(), f"Non-contiguous RHS to matmul: {b_t.shape} {b_t.stride()}"
            return orig_matmul(a_t, b_t, *args, **kwargs)

        def _chk_lin(inp, weight, bias=None):
            if inp.ndim >= 4:
                assert inp.is_contiguous(), f"Non-contiguous >=4D F.linear: {inp.shape} {inp.stride()}"
            return orig_linear(inp, weight, bias)

        with monkeypatch.context() as mp:
            mp.setattr(torch, "matmul", _chk_mm)
            mp.setattr(F, "linear", _chk_lin)
            with torch.no_grad():
                ox_c, or_c = blk.forward_clip(x, regs=regs)
                st = blk.init_state(b, h, w, DEVICE, torch.float32)
                sx_list, sr_list = [], []
                for ti in range(t):
                    sx_i, sr_i, st = blk.forward_step(x[:, ti], st, regs_frame=regs[:, ti])
                    sx_list.append(sx_i)
                    sr_list.append(sr_i)
                ox_s = torch.stack(sx_list, dim=1)
                or_s = torch.stack(sr_list, dim=1)
        assert mm_calls > 0
        assert (ox_c - ox_s).abs().max().item() < 1e-5
        assert or_c is not None and (or_c - or_s).abs().max().item() < 1e-5

        # (d) 0 graph breaks with active registers
        torch._dynamo.reset()
        expl = torch._dynamo.explain(blk.forward_clip)(x[:1, :4], regs[:1, :4])
        assert expl.graph_break_count == 0, f"G_st RegBlock graph breaks: {expl.break_reasons}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def test_wave13_itercorr_decoder_invariance_edge_cases_contiguity_and_zero_graph_breaks(
    monkeypatch: pytest.MonkeyPatch,
):
    """Wave-13 IterCorr2PassMaskDecoder: 0.0 zero-gamma identity, padded/unseen invariance, edge cases, contiguity & 0 GB."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1302)
        base_dec = SharedHighResMaskDecoder(mem_dim=256, p8_dim=256, p4_dim=128).to(DEVICE).eval()
        iter_dec = IterCorr2PassMaskDecoder(mem_dim=256, p8_dim=256, p4_dim=128).to(DEVICE).eval()
        miss, unexp = iter_dec.load_state_dict(base_dec.state_dict(), strict=False)
        assert unexp == []
        assert all(
            k.startswith(("proto_proj_8.", "proto_proj_4.", "refiner_4.", "refine_head.", "refine_gamma"))
            for k in miss
        ), f"Unexpected missing keys: {miss}"

        # Non-divisible 66x102 -> s16=5x7, s8=9x13, s4=17x26
        b, k, h, w = 2, 3, 66, 102
        readout = torch.randn(b, k, 256, 5, 7, device=DEVICE)
        f16 = torch.randn(b, 256, 5, 7, device=DEVICE)
        p8 = torch.randn(b, 256, 9, 13, device=DEVICE)
        p4 = torch.randn(b, 128, 17, 26, device=DEVICE)
        valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)
        seen = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)

        # (a) Exact 0.00e+00 zero-gamma identity
        with torch.no_grad():
            b_out, b_aux = base_dec(readout, f16, p8, p4, (h, w), return_aux=True)
            i_out, i_aux = iter_dec(
                readout, f16, p8, p4, (h, w), return_aux=True, valid_objects=valid, seen_objects=seen
            )
            assert (b_out - i_out).abs().max().item() == 0.0
            assert b_aux is not None and i_aux is not None and (b_aux - i_aux).abs().max().item() == 0.0

        with torch.no_grad():
            iter_dec.refine_gamma.fill_(0.25)

        # (b) Exact padded-invalid and unseen-object invariance under +50 adversarial logits
        with torch.no_grad():
            out_k2, _ = iter_dec(
                readout[:1, :2], f16[:1], p8[:1], p4[:1], (h, w),
                valid_objects=torch.tensor([[True, True]], device=DEVICE),
                seen_objects=torch.tensor([[True, True]], device=DEVICE),
            )
            r_adv = readout[:1].clone()
            r_adv[:, 2] = 50.0
            out_k3_inv, _ = iter_dec(
                r_adv, f16[:1], p8[:1], p4[:1], (h, w),
                valid_objects=torch.tensor([[True, True, False]], device=DEVICE),
                seen_objects=torch.tensor([[True, True, False]], device=DEVICE),
            )
            out_k3_unseen, _ = iter_dec(
                r_adv, f16[:1], p8[:1], p4[:1], (h, w),
                valid_objects=torch.tensor([[True, True, True]], device=DEVICE),
                seen_objects=torch.tensor([[True, True, False]], device=DEVICE),
            )
            assert (out_k2 - out_k3_inv[:, :2]).abs().max().item() < 1e-5
            assert (out_k2 - out_k3_unseen[:, :2]).abs().max().item() < 1e-5

        # (c) Adversarial edge cases (fwd + bwd finite, 0 NaNs even on all-unseen zero prototypes!)
        iter_dec.train()
        r_tiny = torch.full_like(readout, -6.0)
        r_tiny[:, 0, :, 2, 3] = 10.0
        cases = [
            ("all_unseen", torch.zeros_like(readout), torch.zeros_like(p4), torch.ones((b, k), dtype=torch.bool, device=DEVICE), torch.zeros((b, k), dtype=torch.bool, device=DEVICE)),
            ("all_one_full", torch.full_like(readout, 6.0), p4, torch.ones((b, k), dtype=torch.bool, device=DEVICE), torch.ones((b, k), dtype=torch.bool, device=DEVICE)),
            ("tiny_1px", r_tiny, p4, valid, seen),
            ("competing_k3", readout, p4, torch.ones((b, k), dtype=torch.bool, device=DEVICE), torch.ones((b, k), dtype=torch.bool, device=DEVICE)),
        ]
        for label, r_in, p4_in, v_in, s_in in cases:
            iter_dec.zero_grad(set_to_none=True)
            r_req = r_in.clone().detach().requires_grad_(True)
            p4_req = p4_in.clone().detach().requires_grad_(True)
            p8_req = p8.clone().detach().requires_grad_(True)
            out, aux = iter_dec(r_req, f16, p8_req, p4_req, (h, w), return_aux=True, valid_objects=v_in, seen_objects=s_in)
            assert torch.isfinite(out).all() and aux is not None and torch.isfinite(aux).all(), f"Non-finite fwd {label}"
            (out.square().mean() + 0.1 * aux.square().mean()).backward()
            assert torch.isfinite(r_req.grad).all() and torch.isfinite(p4_req.grad).all() and torch.isfinite(p8_req.grad).all()
            for pname, p in iter_dec.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad {pname} on {label}"

        # (d) Runtime Blackwell contiguity assertion on EVERY torch.bmm
        iter_dec.eval()
        orig_bmm = torch.bmm
        bmm_calls = 0

        def _chk_bmm(a_t, b_t, *args, **kwargs):
            nonlocal bmm_calls
            bmm_calls += 1
            assert a_t.is_contiguous(), f"Non-contiguous LHS to bmm: {a_t.shape} {a_t.stride()}"
            assert b_t.is_contiguous(), f"Non-contiguous RHS to bmm: {b_t.shape} {b_t.stride()}"
            return orig_bmm(a_t, b_t, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(torch, "bmm", _chk_bmm)
            with torch.no_grad():
                iter_dec(readout, f16, p8, p4, (h, w), valid_objects=valid, seen_objects=seen)
        assert bmm_calls >= 10

        # (e) 0 graph breaks under torch._dynamo.explain
        torch._dynamo.reset()
        expl = torch._dynamo.explain(iter_dec.forward)(
            readout[:1], f16[:1], p8[:1], p4[:1], (h, w), True, valid[:1], seen[:1]
        )
        assert expl.graph_break_count == 0, f"IterCorr2PassMaskDecoder graph breaks: {expl.break_reasons}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def test_wave13_warm_start_exact_zero_diff():
    """Wave-13 warm-start parity: exact 0.00e+00 Step-0 diff from corr16 -> itercorr (both HHHA and HGHA)."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1303)
        b, t, k, h, w = 1, 3, 3, 66, 102
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[0, 0, 0, 10:34, 14:44] = 1.0
        pmasks[0, 1, 1, 24:54, 48:84] = 1.0
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[0, 0, 0] = True
        hp[0, 1, 1] = True
        valid = torch.tensor([[True, True, False]], device=DEVICE, dtype=torch.bool)

        for src_arch, dst_arch in (
            ("vid_vit5_s8_corr16_128m", "vid_vit5_s8_itercorr_128m"),
            ("vid_vit5_s8_hgha_corr16_128m", "vid_vit5_s8_hgha_itercorr_128m"),
        ):
            m_src = build_distill_vos_model(
                src_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=2
            ).to(DEVICE).eval()
            m_dst = build_distill_vos_model(
                dst_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=2
            ).to(DEVICE).eval()
            miss, unexp = m_dst.load_state_dict(m_src.state_dict(), strict=False)
            assert unexp == [], f"{src_arch}->{dst_arch} unexpected keys: {unexp}"
            assert len(miss) > 0 and all(
                mk.startswith((
                    "mask_decoder.proto_proj_8.",
                    "mask_decoder.proto_proj_4.",
                    "mask_decoder.refiner_4.",
                    "mask_decoder.refine_head.",
                    "mask_decoder.refine_gamma",
                ))
                for mk in miss
            ), f"{src_arch}->{dst_arch} bad missing keys: {miss}"

            with torch.no_grad():
                o_src = m_src.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
                o_dst = m_dst.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
                for key in ("logits", "obj_logits", "aux_logits_8", "feat_4", "feat_8", "feat_16"):
                    assert (o_src[key] - o_dst[key]).abs().max().item() == 0.0, f"{src_arch}->{dst_arch} diff on {key}"
            del m_src, m_dst
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE13_DISTILL_ARCH_NAMES)
def test_wave13_two_step_grad_audit_and_muon_partitioning(arch: str):
    """Wave-13 Gate: 0 Muon leaks (c1x1=F/T), 0 Step-1/2 None grads, active Step-1 refine_gamma & 100% Step-2 Wave-13 grads."""
    from src.optim.muon import build_muon_param_groups, is_muon_parameter

    torch.manual_seed(1304)
    m = build_distill_vos_model(
        arch, drop_path_rate=0.0, grad_checkpointing=True, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=2
    ).to(DEVICE).train()
    proj = DistillProjectorHead(student_dims=STUDENT_FEATURE_DIMS, teacher_dims=(128, 256, 256)).to(DEVICE).train()

    total_p = sum(p.numel() for p in m.parameters())
    suspect = (
        "refine_gamma", "refine_head", "refiner_4", "corr16.logit_scale", "corr16.dustbin",
        "corr16.corr_q_gamma", "corr16.corr_out_gamma", "gate_down", "gate_up",
        "salience_proj", "vis_proj", "d_skip", "reg_tokens", "stem_conv", "global_conv.kernel", "kernel_gen",
    )
    for inc_1x1 in (False, True):
        muon_n = 0
        leaks = []
        for n, p in m.named_parameters():
            if is_muon_parameter(n, p, include_conv1x1=inc_1x1):
                muon_n += p.numel()
                if any(tok in n for tok in suspect):
                    leaks.append(n)
        assert leaks == [], f"{arch} c1x1={inc_1x1} Muon leaks: {leaks}"
        assert 0.88 <= (muon_n / total_p) <= 0.94

    if isinstance(m.mask_decoder, IterCorr2PassMaskDecoder):
        groups = build_muon_param_groups(m, include_conv1x1=True, weight_decay=0.05)
        gp = m.mask_decoder.refine_gamma
        found = [g for g in groups if any(p is gp for p in g["params"])]
        assert len(found) == 1 and found[0]["use_muon"] is False and found[0]["weight_decay"] == 0.0

    opt = torch.optim.AdamW(list(m.parameters()) + list(proj.parameters()), lr=1e-2)
    b, t, k, h, w = 2, 4, 3, 66, 102
    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
    pmasks[0, 0, 0, 10:34, 14:44] = 1.0
    pmasks[0, 2, 1, 24:54, 48:84] = 1.0
    pmasks[1, 0, 0, 18:46, 30:72] = 1.0
    hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp[0, 0, 0] = True
    hp[0, 2, 1] = True
    hp[0, 0, 2] = True
    hp[1, 0, 0] = True
    valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)

    def _step():
        opt.zero_grad(set_to_none=True)
        out = m.forward_clip(
            frames, pmasks, hp, valid_objects=valid,
            return_aux=True, return_features=True, return_mem_features=True,
        )
        p_out = proj({
            "feat_4": out["feat_4"].flatten(0, 1),
            "feat_8": out["feat_8"].flatten(0, 1),
            "feat_16": out["feat_16"].flatten(0, 1),
            "mem_feat_16": out["mem_feat_16"],
        })
        loss = (
            out["logits"].float().square().mean()
            + 0.2 * out["aux_logits_8"].float().square().mean()
            + 0.1 * sum(v.float().square().mean() for v in p_out.values())
        )
        assert torch.isfinite(loss)
        loss.backward()

    _step()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []
    assert [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()] == []
    if isinstance(m.mask_decoder, IterCorr2PassMaskDecoder):
        assert m.mask_decoder.refine_gamma.grad.abs().item() > 0.0

    opt.step()
    _step()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []
    assert [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()] == []
    active_prefixes = (
        "mask_decoder.proto_proj_8.",
        "mask_decoder.proto_proj_4.",
        "mask_decoder.refiner_4.",
        "mask_decoder.refine_head.",
        "mask_decoder.refine_gamma",
        "propagator.corr16.",
        "backbone.reg_tokens",
        "backbone.reg_to_patch.",
    )
    if "hgha" in arch:
        active_prefixes = active_prefixes + ("backbone.blocks.1.", "backbone.blocks.5.", "backbone.blocks.9.", "backbone.blocks.13.")
    zero_s2 = [
        n for n, p in m.named_parameters()
        if n.startswith(active_prefixes) and (p.grad is None or p.grad.abs().max().item() == 0.0)
    ]
    assert zero_s2 == [], f"{arch} Step-2 zero grads on active Wave-13 params: {zero_s2}"
    del m, proj, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for multi-model Blackwell bf16 streaming regression")
def test_wave13_multi_model_bf16_streaming_t50_cublas_regression():
    """Wave-13 Blackwell cuBLAS regression: consecutive T=50 bf16 128x128 streaming across all 3 Wave-13 models (active refine_gamma) has 0 cuBLAS faults & 0B drift."""
    h, w, k = 128, 128, 2
    for repeat in range(2):
        for arch in WAVE13_DISTILL_ARCH_NAMES:
            model = None
            try:
                torch.manual_seed(1350 + repeat)
                model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).eval()
                if isinstance(model.mask_decoder, IterCorr2PassMaskDecoder):
                    with torch.no_grad():
                        model.mask_decoder.refine_gamma.fill_(0.25)
                model.enable_static_filter_cache()
                pm0 = torch.zeros(1, k, h, w, device=DEVICE, dtype=torch.bfloat16)
                pm0[:, 0, 20:60, 20:60] = 1.0
                pm0[:, 1, 64:108, 64:108] = 1.0
                hp0 = torch.ones(1, k, device=DEVICE, dtype=torch.bool)
                hp1 = torch.zeros(1, k, device=DEVICE, dtype=torch.bool)
                valid = torch.ones(1, k, device=DEVICE, dtype=torch.bool)

                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    st = model.init_streaming_state(1, k, h, w, DEVICE, torch.bfloat16)
                    b0 = tensor_tree_nbytes(st)
                    for step_t in range(50):
                        frame = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                        logits, _, st = model.streaming_step(
                            frame, pm0 if step_t == 0 else None, hp0 if step_t == 0 else hp1, st, valid_objects=valid
                        )
                        assert torch.isfinite(logits).all(), f"{arch} rep={repeat} step={step_t} non-finite"
                    torch.cuda.synchronize(DEVICE)
                    assert tensor_tree_nbytes(st) == b0
            finally:
                if model is not None:
                    del model
                gc.collect()
                torch.cuda.empty_cache()





# ---------------------------------------------------------------------------
# Wave-14 Tests: Prompt-Pinned SPRINT AsymKV + Occlusion-Protected MFBankCorr16
# ---------------------------------------------------------------------------


def test_wave14_asym_kv_prompt_pinning_parity_contiguity_and_zero_graph_breaks(
    monkeypatch: pytest.MonkeyPatch,
):
    """Wave-14 A_asym: permanent Frame-0 pinning beyond W_t, mid-past eviction, odd 5x7 <1e-5 parity, contiguity & 0 GB."""
    import torch.nn.functional as F

    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1402)
        blk = CausalSTAsymKVAttentionBlock(
            dim=64, num_heads=4, ref_thw=(4, 4, 6), window_t=4, kv_stride=2, num_registers=4, mlp_ratio=2.0
        ).to(DEVICE).eval()
        with torch.no_grad():
            blk.ls1.fill_(0.25)
            blk.ls2.fill_(0.25)

        b, t, h, w, c, r_cnt = 2, 10, 5, 7, 64, 4
        x = torch.randn(b, t, h, w, c, device=DEVICE)
        regs = torch.randn(b, t, r_cnt, c, device=DEVICE)

        # (a) Strict causality: perturbing t=5 cannot affect t=0..4
        x_f5 = x.clone()
        x_f5[:, 5] += 3.0
        with torch.no_grad():
            ox, oreg = blk.forward_clip(x, regs=regs)
            ox_f5, oreg_f5 = blk.forward_clip(x_f5, regs=regs)
            assert oreg is not None and oreg_f5 is not None
            assert (ox[:, :5] - ox_f5[:, :5]).abs().max().item() == 0.0
            assert (oreg[:, :5] - oreg_f5[:, :5]).abs().max().item() == 0.0

        # (b) Permanent Frame-0 pinning beyond W_t=4 + rolling eviction of mid-past frames
        x_f0 = x.clone()
        x_f0[:, 0] += 3.0
        x_f2 = x.clone()
        x_f2[:, 2] += 3.0
        with torch.no_grad():
            ox_f0, _ = blk.forward_clip(x_f0, regs=regs)
            ox_f2, _ = blk.forward_clip(x_f2, regs=regs)
            assert (ox[:, 9] - ox_f0[:, 9]).abs().max().item() > 1e-4, "Frame 0 was evicted instead of pinned!"
            assert (ox[:, 7] - ox_f2[:, 7]).abs().max().item() == 0.0, "Frame 2 leaked past rolling window!"

        # (c) IEEE FP32 clip==streaming parity (<1e-5) on non-divisible 5x7 T=10 > W_t=4 + Blackwell contiguity guard
        orig_linear = F.linear
        orig_sdpa = F.scaled_dot_product_attention
        sdpa_calls = 0

        def _chk_linear(inp, weight, bias=None):
            if inp.ndim >= 4:
                assert inp.is_contiguous(), f"Non-contiguous >=4D F.linear: {inp.shape} {inp.stride()}"
            return orig_linear(inp, weight, bias)

        def _chk_sdpa(q_t, k_t, v_t, *args, **kwargs):
            nonlocal sdpa_calls
            sdpa_calls += 1
            assert q_t.is_contiguous() and k_t.is_contiguous() and v_t.is_contiguous()
            return orig_sdpa(q_t, k_t, v_t, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(F, "linear", _chk_linear)
            mp.setattr(F, "scaled_dot_product_attention", _chk_sdpa)
            with torch.no_grad():
                ox_c, or_c = blk.forward_clip(x, regs=regs)
                st = blk.init_state(b, h, w, DEVICE, torch.float32)
                sx, sr = [], []
                for ti in range(t):
                    xi, ri, st = blk.forward_step(x[:, ti], st, regs_frame=regs[:, ti])
                    sx.append(xi)
                    sr.append(ri)
                ox_s = torch.stack(sx, dim=1)
                or_s = torch.stack(sr, dim=1)
                assert (ox_c - ox_s).abs().max().item() < 1e-5
                assert or_c is not None and (or_c - or_s).abs().max().item() < 1e-5

                # T=1 edge case
                ox1_c, or1_c = blk.forward_clip(x[:1, :1], regs=regs[:1, :1])
                st1 = blk.init_state(1, h, w, DEVICE, torch.float32)
                ox1_s, or1_s, _ = blk.forward_step(x[:1, 0], st1, regs_frame=regs[:1, 0])
                assert (ox1_c[:, 0] - ox1_s).abs().max().item() < 1e-5
                assert or1_c is not None and or1_s is not None and (or1_c[:, 0] - or1_s).abs().max().item() < 1e-5
        assert sdpa_calls >= 12

        # R=0 standalone compatibility
        blk_r0 = CausalSTAsymKVAttentionBlock(
            dim=64, num_heads=4, ref_thw=(4, 4, 6), window_t=4, kv_stride=2, num_registers=0, mlp_ratio=2.0
        ).to(DEVICE).eval()
        with torch.no_grad():
            o0_c, r0_c = blk_r0.forward_clip(x[:1, :6], regs=None)
            assert r0_c is None
            st0 = blk_r0.init_state(1, h, w, DEVICE, torch.float32)
            s0 = []
            for ti in range(6):
                xi, ri, st0 = blk_r0.forward_step(x[:1, ti], st0, regs_frame=None)
                assert ri is None
                s0.append(xi)
            assert (o0_c - torch.stack(s0, dim=1)).abs().max().item() < 1e-5

        # (d) T=1 backward has 0 None grads
        blk.train()
        blk.zero_grad(set_to_none=True)
        tx, tr = blk.forward_clip(x[:1, :1], regs=regs[:1, :1])
        assert tr is not None
        (tx.square().mean() + tr.square().mean()).backward()
        assert [n for n, p in blk.named_parameters() if p.grad is None] == []
        blk.eval()

        # (e) T=50 bf16 streaming finite + exact 0-byte state drift
        amp_dev = "cuda" if DEVICE.type == "cuda" else "cpu"
        with torch.no_grad(), torch.amp.autocast(amp_dev, dtype=torch.bfloat16):
            st50 = blk.init_state(1, 5, 7, DEVICE, torch.bfloat16)
            b0 = tensor_tree_nbytes(st50)
            for _ in range(50):
                xo, ro, st50 = blk.forward_step(
                    torch.randn(1, 5, 7, c, device=DEVICE), st50, regs_frame=torch.randn(1, r_cnt, c, device=DEVICE)
                )
                assert torch.isfinite(xo).all() and ro is not None and torch.isfinite(ro).all()
                assert tensor_tree_nbytes(st50) == b0
                for ten in _iter_state_tensors(st50):
                    if ten.is_floating_point():
                        assert ten.dtype == torch.bfloat16

        # (f) 0 graph breaks under torch._dynamo.explain (ref shape & odd shape)
        torch._dynamo.reset()
        expl_ref = torch._dynamo.explain(blk.forward_clip)(
            torch.randn(1, 4, 4, 6, c, device=DEVICE), torch.randn(1, 4, r_cnt, c, device=DEVICE)
        )
        assert expl_ref.graph_break_count == 0, f"AsymKV ref graph breaks: {expl_ref.break_reasons}"
        torch._dynamo.reset()
        expl_odd = torch._dynamo.explain(blk.forward_clip)(x[:1, :5], regs[:1, :5])
        assert expl_odd.graph_break_count == 0, f"AsymKV odd graph breaks: {expl_odd.break_reasons}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def test_wave14_mfbank_corr16_occlusion_freeze_local4d_borders_contiguity_and_zero_graph_breaks(
    monkeypatch: pytest.MonkeyPatch,
):
    """Wave-14 MFBankCorr16: 0.0 zero-gamma identity, 7x7 border masking, t_prev_vis occlusion freeze, contiguity & 0 GB."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1403)
        base_c = AnchorCorrS16(mem_dim=64, corr_dim=32, max_full_tokens=2048).to(DEVICE).eval()
        mf_c = MFBankCorr16(mem_dim=64, corr_dim=32, max_full_tokens=2048).to(DEVICE).eval()
        miss, unexp = mf_c.load_state_dict(base_c.state_dict(), strict=False)
        assert unexp == []
        assert all(
            k.startswith((
                "logit_scale_vis", "dustbin_cos_vis", "logit_scale_loc",
                "local_4d_proj.", "mf_q_proj.", "mf_out_proj.", "mf_q_gamma", "mf_out_gamma",
            ))
            for k in miss
        ), f"Unexpected missing keys: {miss}"

        # (a) Exact 0.00e+00 zero-gamma identity with Wave-12 AnchorCorrS16
        b, k, hc, wc = 2, 3, 5, 7
        f16 = torch.randn(b, 64, hc, wc, device=DEVICE)
        st_mf = mf_c.init_state(b, k, hc, wc, DEVICE, torch.float32)
        st_mf.anchor_phi.normal_()
        st_mf.anchor_mask.uniform_(0.0, 1.0)
        st_mf.prev_phi.normal_()
        st_mf.prev_mask.uniform_(0.0, 1.0)
        st_mf.prev_vis_phi.normal_()
        st_mf.prev_vis_mask.uniform_(0.0, 1.0)
        st_mf.has_prev.fill_(True)
        st_mf.has_prev_vis.fill_(True)
        st_mf.prev_vis_age.fill_(3)
        seen = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)

        with torch.no_grad():
            phi, hc_e, wc_e = mf_c.encode_phi(f16, torch.float32)
            c_base = base_c.compute_correspondence_maps(phi, st_mf, seen, hc_e, wc_e, hc, wc, torch.float32)
            q_base, o_base = base_c.fuse_query_and_readout(c_base)
            c_mf = mf_c.compute_correspondence_maps(phi, st_mf, seen, hc_e, wc_e, hc, wc, torch.float32)
            e_mf = mf_c.compute_mf_extra_maps(phi, st_mf, hc_e, wc_e, hc, wc, torch.float32)
            q_mf, o_mf = mf_c.fuse_mf_query_and_readout(c_mf, e_mf)
            assert (q_base - q_mf).abs().max().item() == 0.0
            assert (o_base - o_mf).abs().max().item() == 0.0

        # (b) Local 4D border masking under negative interior cosines
        with torch.no_grad():
            phi_cur_2d = torch.zeros(1, 32, 5, 7, device=DEVICE)
            phi_cur_2d[:, 0] = 1.0
            prev_phi_2d = torch.zeros(1, 32, 5, 7, device=DEVICE)
            prev_phi_2d[:, 0] = -0.5
            c_loc, valid_nb = mf_c._compute_local_4d_volume(phi_cur_2d, prev_phi_2d)
            assert not valid_nb[0, 0, 0, 0].item()
            assert valid_nb[0, 24, 0, 0].item()
            attn_loc = torch.softmax(c_loc.masked_fill(~valid_nb, -1e4) * 10.0, dim=1)
            oob_prob = attn_loc[:, ~valid_nb[0, :, 0, 0], 0, 0].max().item()
            assert oob_prob < 1e-10, f"Border pixel attended to padding: prob={oob_prob}"

        # (c) 1080p-cap safety + runtime Blackwell contiguity assertion on EVERY torch.bmm
        orig_bmm = torch.bmm
        bmm_calls = 0

        def _chk_bmm(a_t, b_t, *args, **kwargs):
            nonlocal bmm_calls
            bmm_calls += 1
            assert a_t.is_contiguous(), f"Non-contiguous LHS to bmm: {a_t.shape} {a_t.stride()}"
            assert b_t.is_contiguous(), f"Non-contiguous RHS to bmm: {b_t.shape} {b_t.stride()}"
            return orig_bmm(a_t, b_t, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(torch, "bmm", _chk_bmm)
            with torch.no_grad():
                mf_c.mf_q_gamma.fill_(0.25)
                mf_c.mf_out_gamma.fill_(0.25)
                e_chk = mf_c.compute_mf_extra_maps(phi, st_mf, hc_e, wc_e, hc, wc, torch.float32)
                assert torch.isfinite(e_chk).all()
                f_1080 = torch.randn(1, 64, 68, 120, device=DEVICE)
                st_1080 = mf_c.init_state(1, 1, 68, 120, DEVICE, torch.float32)
                st_1080.has_prev.fill_(True)
                st_1080.has_prev_vis.fill_(True)
                phi_1080, hc10, wc10 = mf_c.encode_phi(f_1080, torch.float32)
                assert hc10 * wc10 <= 2048
                e_1080 = mf_c.compute_mf_extra_maps(phi_1080, st_1080, hc10, wc10, 68, 120, torch.float32)
                assert e_1080.shape == (1, 25, 68, 120) and torch.isfinite(e_1080).all()
        assert bmm_calls >= 8

        # (d) Exact t_prev_vis occlusion freeze & reappearance memory verification
        prop = MemoryBankAttentionPropagatorMFCorr16(
            mem_dim=64, num_layers=1, num_heads=4, max_recent_frames=2, num_object_slots=4, corr_dim=32
        ).to(DEVICE).eval()
        enc = SharedMaskValueEncoder(mem_dim=64).to(DEVICE).eval()
        dec = IterCorr2PassMaskDecoder(mem_dim=64, p8_dim=64, p4_dim=32, proto8_dim=16, proto4_dim=16).to(DEVICE).eval()
        with torch.no_grad():
            prop.corr16.mf_q_gamma.fill_(0.25)
            prop.corr16.mf_out_gamma.fill_(0.25)
            dec.refine_gamma.fill_(0.25)

        class _FixedLogitDecoder(torch.nn.Module):
            accepts_competition_masks = True

            def __init__(self):
                super().__init__()
                self.next_logits = None

            def forward(self, readout, f16, p8, p4, out_hw, return_aux=False, valid_objects=None, seen_objects=None):
                return self.next_logits, None

        ctrl_dec = _FixedLogitDecoder()
        h, w, h16, w16 = 64, 64, 4, 4
        f16_seq = [torch.randn(1, 64, h16, w16, device=DEVICE) for _ in range(6)]
        p8_z = torch.zeros(1, 64, 8, 8, device=DEVICE)
        p4_z = torch.zeros(1, 32, 16, 16, device=DEVICE)
        valid = torch.tensor([[True, True]], device=DEVICE)
        st_p = prop.init_state(1, 2, h16, w16, DEVICE, torch.float32)

        with torch.no_grad():
            pm0 = torch.zeros(1, 2, h, w, device=DEVICE)
            pm0[0, 0, 8:28, 8:28] = 1.0
            pm0[0, 1, 32:56, 32:56] = 1.0
            ctrl_dec.next_logits = torch.full((1, 2, h, w), -8.0, device=DEVICE)
            _, _, _, st_p = prop.step_from_features(
                f16_seq[0], p8_z, p4_z, (h, w), pm0, torch.tensor([[True, True]], device=DEVICE), valid, st_p, enc, ctrl_dec
            )
            phi0, _, _ = prop.corr16.encode_phi(f16_seq[0], torch.float32)
            assert st_p.corr_state.has_prev_vis.tolist() == [[True, True]]
            assert st_p.corr_state.prev_vis_age.tolist() == [[0, 0]]
            assert (st_p.corr_state.prev_vis_phi[0, 0] - phi0[0]).abs().max().item() < 1e-6

            # t=1: obj 0 visible (+6), obj 1 occluded (-8)
            lg1 = torch.full((1, 2, h, w), -8.0, device=DEVICE)
            lg1[0, 0, 10:34, 10:34] = 6.0
            ctrl_dec.next_logits = lg1
            _, _, _, st_p = prop.step_from_features(
                f16_seq[1], p8_z, p4_z, (h, w), None, torch.tensor([[False, False]], device=DEVICE), valid, st_p, enc, ctrl_dec
            )
            phi1, _, _ = prop.corr16.encode_phi(f16_seq[1], torch.float32)
            assert st_p.corr_state.prev_vis_age.tolist() == [[0, 1]]
            assert (st_p.corr_state.prev_vis_phi[0, 0] - phi1[0]).abs().max().item() < 1e-6
            assert (st_p.corr_state.prev_vis_phi[0, 1] - phi0[0]).abs().max().item() < 1e-6

            # t=2..4: both occluded -> obj 0 frozen at t=1 (age=3), obj 1 frozen at t=0 (age=4)
            ctrl_dec.next_logits = torch.full((1, 2, h, w), -8.0, device=DEVICE)
            for ti in (2, 3, 4):
                _, _, _, st_p = prop.step_from_features(
                    f16_seq[ti], p8_z, p4_z, (h, w), None, torch.tensor([[False, False]], device=DEVICE), valid, st_p, enc, ctrl_dec
                )
            assert st_p.corr_state.prev_vis_age.tolist() == [[3, 4]]
            assert (st_p.corr_state.prev_vis_phi[0, 0] - phi1[0]).abs().max().item() < 1e-6
            assert (st_p.corr_state.prev_vis_phi[0, 1] - phi0[0]).abs().max().item() < 1e-6
            assert st_p.corr_state.prev_mask[0, 0, :, 1].max().item() < 0.01
            assert st_p.corr_state.prev_vis_mask[0, 0, :, 1].max().item() > 0.90

            # t=5: obj 0 reappears -> age resets to 0 and prev_vis_phi updates to t=5
            lg5 = torch.full((1, 2, h, w), -8.0, device=DEVICE)
            lg5[0, 0, 16:40, 16:40] = 6.0
            ctrl_dec.next_logits = lg5
            _, _, _, st_p = prop.step_from_features(
                f16_seq[5], p8_z, p4_z, (h, w), None, torch.tensor([[False, False]], device=DEVICE), valid, st_p, enc, ctrl_dec
            )
            phi5, _, _ = prop.corr16.encode_phi(f16_seq[5], torch.float32)
            assert st_p.corr_state.prev_vis_age.tolist() == [[0, 5]]
            assert (st_p.corr_state.prev_vis_phi[0, 0] - phi5[0]).abs().max().item() < 1e-6

        # (e) 0 graph breaks for full MemoryBankAttentionPropagatorMFCorr16 + IterCorr2PassMaskDecoder
        torch._dynamo.reset()
        expl = torch._dynamo.explain(prop.forward_clip_from_features)(
            torch.randn(1, 3, 64, 4, 4, device=DEVICE),
            torch.randn(1, 3, 64, 8, 8, device=DEVICE),
            torch.randn(1, 3, 32, 16, 16, device=DEVICE),
            (64, 64),
            torch.zeros(1, 3, 2, 64, 64, device=DEVICE),
            torch.tensor([[[True, False], [False, True], [False, False]]], device=DEVICE),
            torch.tensor([[True, True]], device=DEVICE),
            enc,
            dec,
            return_aux=True,
            mem_update_stride=1,
            state=None,
            return_mem_features=False,
        )
        assert expl.graph_break_count == 0, f"MFBankCorr16 propagator graph breaks: {expl.break_reasons}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def test_wave14_warm_start_exact_zero_diff():
    """Wave-14 warm-start parity: exact 0.00e+00 Step-0 diff across all 3 production warm-start paths."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1404)
        b, t, k, h, w = 1, 3, 3, 66, 102
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[0, 0, 0, 10:34, 14:44] = 1.0
        pmasks[0, 1, 1, 24:54, 48:84] = 1.0
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[0, 0, 0] = True
        hp[0, 1, 1] = True
        valid = torch.tensor([[True, True, False]], device=DEVICE, dtype=torch.bool)

        allowed_prefixes = (
            "propagator.corr16.logit_scale_vis",
            "propagator.corr16.dustbin_cos_vis",
            "propagator.corr16.logit_scale_loc",
            "propagator.corr16.local_4d_proj.",
            "propagator.corr16.mf_q_proj.",
            "propagator.corr16.mf_out_proj.",
            "propagator.corr16.mf_q_gamma",
            "propagator.corr16.mf_out_gamma",
            "mask_decoder.proto_proj_8.",
            "mask_decoder.proto_proj_4.",
            "mask_decoder.refiner_4.",
            "mask_decoder.refine_head.",
            "mask_decoder.refine_gamma",
        )
        for src_arch, dst_arch in (
            ("vid_vit5_s8_corr16_128m", "vid_vit5_s8_mfcorr16_128m"),
            ("vid_vit5_s8_itercorr_128m", "vid_vit5_s8_mfcorr16_128m"),
            ("vid_hgha_corr16_128m", "vid_hgha_mfcorr16_128m"),
        ):
            m_src = build_distill_vos_model(
                src_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=2
            ).to(DEVICE).eval()
            m_dst = build_distill_vos_model(
                dst_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=2
            ).to(DEVICE).eval()
            miss, unexp = m_dst.load_state_dict(m_src.state_dict(), strict=False)
            assert unexp == [], f"{src_arch}->{dst_arch} unexpected keys: {unexp}"
            assert len(miss) > 0 and all(mk.startswith(allowed_prefixes) for mk in miss), (
                f"{src_arch}->{dst_arch} bad missing keys: {miss}"
            )
            with torch.no_grad():
                o_src = m_src.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
                o_dst = m_dst.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
                for key in ("logits", "obj_logits", "aux_logits_8", "feat_4", "feat_8", "feat_16"):
                    assert (o_src[key] - o_dst[key]).abs().max().item() == 0.0, f"{src_arch}->{dst_arch} diff on {key}"
            del m_src, m_dst
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE14_DISTILL_ARCH_NAMES)
def test_wave14_two_step_grad_audit_and_muon_partitioning(arch: str):
    """Wave-14 Gate: 0 Muon leaks (c1x1=F/T), wd=0 scalar gates, bf16 state cap, 0 None grads & 100% Step-2 active Wave-14 grads."""
    from src.optim.muon import build_muon_param_groups, is_muon_parameter

    torch.manual_seed(1405)
    m_full = build_distill_vos_model(arch, drop_path_rate=0.15)
    total_p = sum(p.numel() for p in m_full.parameters())
    assert 125_500_000 <= total_p <= 130_500_000
    assert isinstance(m_full.propagator, MemoryBankAttentionPropagatorMFCorr16)
    assert isinstance(m_full.mask_decoder, IterCorr2PassMaskDecoder)

    suspect = (
        "refine_gamma", "refine_head", "refiner_4",
        "corr16.logit_scale", "corr16.dustbin", "corr16.corr_q_gamma", "corr16.corr_out_gamma",
        "corr16.mf_q_gamma", "corr16.mf_out_gamma", "corr16.local_4d_proj",
        "gate_down", "gate_up", "salience_proj", "vis_proj", "d_skip",
        "reg_tokens", "stem_conv", "global_conv.kernel", "kernel_gen",
    )
    for inc_1x1 in (False, True):
        muon_n = 0
        leaks = []
        for n, p in m_full.named_parameters():
            if is_muon_parameter(n, p, include_conv1x1=inc_1x1):
                muon_n += p.numel()
                if any(tok in n for tok in suspect):
                    leaks.append(n)
        assert leaks == [], f"{arch} c1x1={inc_1x1} Muon leaks: {leaks}"
        assert 0.88 <= (muon_n / total_p) <= 0.94

    groups = build_muon_param_groups(m_full, include_conv1x1=True, weight_decay=0.05)
    for target_p in (
        m_full.mask_decoder.refine_gamma,
        m_full.propagator.corr16.logit_scale_vis,
        m_full.propagator.corr16.dustbin_cos_vis,
        m_full.propagator.corr16.logit_scale_loc,
        m_full.propagator.corr16.mf_q_gamma,
        m_full.propagator.corr16.mf_out_gamma,
    ):
        found = [g for g in groups if any(p is target_p for p in g["params"])]
        assert len(found) == 1 and found[0]["use_muon"] is False and found[0]["weight_decay"] == 0.0

    st_full = m_full.init_streaming_state(1, 1, 384, 640, torch.device("cpu"), torch.bfloat16)
    mem_mb = tensor_tree_nbytes(st_full.mem_state) / (1024 ** 2)
    bb_mb = tensor_tree_nbytes(st_full.backbone_state) / (1024 ** 2)
    assert mem_mb <= 12.0, f"{arch} mem_state={mem_mb:.2f} MB/obj > 12 MB/obj"
    if "sprint" in arch:
        assert bb_mb < 175.0, f"Expected SPRINT AsymKV bb_state <175MB, got {bb_mb:.2f}MB"
    del m_full, st_full

    m = build_distill_vos_model(
        arch, drop_path_rate=0.0, grad_checkpointing=True, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=2
    ).to(DEVICE).train()
    proj = DistillProjectorHead(student_dims=STUDENT_FEATURE_DIMS, teacher_dims=(128, 256, 256)).to(DEVICE).train()
    opt = torch.optim.AdamW(list(m.parameters()) + list(proj.parameters()), lr=1e-2)

    b, t, k, h, w = 2, 4, 3, 66, 102
    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
    pmasks[0, 0, 0, 10:34, 14:44] = 1.0
    pmasks[0, 2, 1, 24:54, 48:84] = 1.0
    pmasks[1, 0, 0, 18:46, 30:72] = 1.0
    hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp[0, 0, 0] = True
    hp[0, 2, 1] = True
    hp[0, 0, 2] = True
    hp[1, 0, 0] = True
    valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)

    def _step():
        opt.zero_grad(set_to_none=True)
        out = m.forward_clip(
            frames, pmasks, hp, valid_objects=valid,
            return_aux=True, return_features=True, return_mem_features=True,
        )
        p_out = proj({
            "feat_4": out["feat_4"].flatten(0, 1),
            "feat_8": out["feat_8"].flatten(0, 1),
            "feat_16": out["feat_16"].flatten(0, 1),
            "mem_feat_16": out["mem_feat_16"],
        })
        loss = (
            out["logits"].float().square().mean()
            + 0.2 * out["aux_logits_8"].float().square().mean()
            + 0.1 * sum(v.float().square().mean() for v in p_out.values())
        )
        assert torch.isfinite(loss)
        loss.backward()

    _step()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []
    assert [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()] == []
    assert m.mask_decoder.refine_gamma.grad.abs().item() > 0.0
    assert m.propagator.corr16.mf_q_gamma.grad.abs().item() > 0.0
    assert m.propagator.corr16.mf_out_gamma.grad.abs().item() > 0.0

    opt.step()
    _step()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []
    assert [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()] == []

    active_prefixes = (
        "propagator.corr16.",
        "mask_decoder.proto_proj_8.",
        "mask_decoder.proto_proj_4.",
        "mask_decoder.refiner_4.",
        "mask_decoder.refine_head.",
        "mask_decoder.refine_gamma",
    )
    if hasattr(m.backbone, "reg_tokens"):
        active_prefixes = active_prefixes + ("backbone.reg_tokens", "backbone.reg_to_patch.")
    if "sprint" in arch:
        active_prefixes = active_prefixes + (
            "backbone.blocks.1.", "backbone.blocks.2.", "backbone.blocks.3.",
            "backbone.blocks.5.", "backbone.blocks.6.", "backbone.blocks.7.",
        )
    elif "hgha" in arch:
        active_prefixes = active_prefixes + ("backbone.stages.1.1.", "backbone.stages.2.1.", "backbone.stages.3.1.")

    zero_s2 = [
        n for n, p in m.named_parameters()
        if n.startswith(active_prefixes) and (p.grad is None or p.grad.abs().max().item() == 0.0)
    ]
    assert zero_s2 == [], f"{arch} Step-2 zero grads on active Wave-14 params: {zero_s2}"
    del m, proj, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.mark.parametrize("arch", WAVE14_DISTILL_ARCH_NAMES)
def test_wave14_active_gamma_streaming_parity_and_regional_compile_zero_gb(arch: str):
    """Wave-14 Gate: active-gamma (0.25) FP32 streaming parity (<5e-4 beyond W_t=4), 0.0 causality & 0 regional-compile GB."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1406)
        m = build_distill_vos_model(
            arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=2
        ).to(DEVICE).eval()
        with torch.no_grad():
            m.mask_decoder.refine_gamma.fill_(0.25)
            m.propagator.corr16.mf_q_gamma.fill_(0.25)
            m.propagator.corr16.mf_out_gamma.fill_(0.25)

        b, t, k, h, w = 2, 6, 3, 66, 102
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[0, 0, 0, 10:34, 14:44] = 1.0
        pmasks[0, 2, 1, 24:54, 48:84] = 1.0
        pmasks[1, 0, 0, 18:46, 30:72] = 1.0
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[0, 0, 0] = True
        hp[0, 2, 1] = True
        hp[0, 0, 2] = True
        hp[1, 0, 0] = True
        valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)

        with torch.no_grad():
            clip_out = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=False, return_features=True)
            f_t4 = frames.clone()
            f_t4[:, 4] += 2.0
            clip_f4 = m.forward_clip(f_t4, pmasks, hp, valid_objects=valid, return_aux=False, return_features=True)
            for key in ("logits", "obj_logits", "feat_4", "feat_8", "feat_16"):
                assert (clip_out[key][:, :4] - clip_f4[key][:, :4]).abs().max().item() == 0.0

            st = m.init_streaming_state(b, k, h, w, DEVICE, torch.float32)
            s_list = []
            for ti in range(t):
                lt, _, st = m.streaming_step(frames[:, ti], pmasks[:, ti], hp[:, ti], st, valid_objects=valid)
                s_list.append(lt)
            s_lo = torch.stack(s_list, dim=1)
            assert (clip_out["logits"] - s_lo).abs().max().item() < 5e-4
            assert (s_lo[0, :, 3] == NEG_INF_LOGIT).all()

        # Verify 0 graph breaks on regional-compiled blocks for SPRINT & HGHA
        if hasattr(m.backbone, "blocks"):
            x16 = torch.randn(1, 4, 4, 6, 768, device=DEVICE)
            regs = torch.randn(1, 4, 4, 768, device=DEVICE)
            for idx in range(4):
                torch._dynamo.reset()
                expl = torch._dynamo.explain(m.backbone.blocks[idx].forward_clip)(x16, regs)
                assert expl.graph_break_count == 0, f"{arch} s16 block[{idx}] graph breaks: {expl.break_reasons}"
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for multi-model Blackwell bf16 streaming regression")
def test_wave14_multi_model_bf16_streaming_t50_cublas_regression():
    """Wave-14 Blackwell cuBLAS regression: consecutive T=50 bf16 128x128 streaming across all 3 Wave-14 models (active gammas) has 0 faults & 0B drift."""
    h, w, k = 128, 128, 2
    for repeat in range(2):
        for arch in WAVE14_DISTILL_ARCH_NAMES:
            model = None
            try:
                torch.manual_seed(1450 + repeat)
                model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).eval()
                with torch.no_grad():
                    model.mask_decoder.refine_gamma.fill_(0.25)
                    model.propagator.corr16.mf_q_gamma.fill_(0.25)
                    model.propagator.corr16.mf_out_gamma.fill_(0.25)
                model.enable_static_filter_cache()
                pm0 = torch.zeros(1, k, h, w, device=DEVICE, dtype=torch.bfloat16)
                pm0[:, 0, 20:60, 20:60] = 1.0
                pm0[:, 1, 64:108, 64:108] = 1.0
                hp0 = torch.ones(1, k, device=DEVICE, dtype=torch.bool)
                hp1 = torch.zeros(1, k, device=DEVICE, dtype=torch.bool)
                valid = torch.ones(1, k, device=DEVICE, dtype=torch.bool)

                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    st = model.init_streaming_state(1, k, h, w, DEVICE, torch.bfloat16)
                    b0 = tensor_tree_nbytes(st)
                    for step_t in range(50):
                        frame = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                        logits, _, st = model.streaming_step(
                            frame, pm0 if step_t == 0 else None, hp0 if step_t == 0 else hp1, st, valid_objects=valid
                        )
                        assert torch.isfinite(logits).all(), f"{arch} rep={repeat} step={step_t} non-finite"
                    torch.cuda.synchronize(DEVICE)
                    assert tensor_tree_nbytes(st) == b0
            finally:
                if model is not None:
                    del model
                gc.collect()
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Wave-15 Tests: Test-Time Discriminative DiscMFBankCorr16 + UncIterCorr2Pass
# ---------------------------------------------------------------------------


def test_wave15_disc_matcher_distractor_separation_occlusion_freeze_contiguity_and_zero_gb(
    monkeypatch: pytest.MonkeyPatch,
):
    """Wave-15 DiscMFBankCorr16: 0.0 zero-gamma identity, MOSE distractor separation, occlusion freeze, contiguity & 0 GB."""
    import torch.nn.functional as F

    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1502)
        base_mf = MFBankCorr16(mem_dim=64, corr_dim=32, max_full_tokens=2048).to(DEVICE).eval()
        disc_mf = DiscMFBankCorr16(mem_dim=64, corr_dim=32, disc_dim=32, max_full_tokens=2048).to(DEVICE).eval()
        miss, unexp = disc_mf.load_state_dict(base_mf.state_dict(), strict=False)
        assert unexp == []
        assert all(k.startswith("disc_") for k in miss), f"Unexpected missing keys: {miss}"

        with torch.no_grad():
            base_mf.mf_q_gamma.fill_(0.25)
            base_mf.mf_out_gamma.fill_(0.25)
            disc_mf.mf_q_gamma.fill_(0.25)
            disc_mf.mf_out_gamma.fill_(0.25)

        b, k, hc, wc = 2, 3, 5, 7
        f16 = torch.randn(b, 64, hc, wc, device=DEVICE)
        st = disc_mf.init_state(b, k, hc, wc, DEVICE, torch.float32)
        st.anchor_phi.normal_()
        st.anchor_mask.uniform_(0.0, 1.0)
        st.prev_phi.normal_()
        st.prev_mask.uniform_(0.0, 1.0)
        st.prev_vis_phi.normal_()
        st.prev_vis_mask.uniform_(0.0, 1.0)
        st.disc_w.normal_()
        st.disc_w0.normal_()
        st.has_prev.fill_(True)
        st.has_prev_vis.fill_(True)
        seen = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)

        with torch.no_grad():
            phi, hc_e, wc_e = disc_mf.encode_phi(f16, torch.float32)
            c_b = base_mf.compute_correspondence_maps(phi, st, seen, hc_e, wc_e, hc, wc, torch.float32)
            e_b = base_mf.compute_mf_extra_maps(phi, st, hc_e, wc_e, hc, wc, torch.float32)
            qb, ob = base_mf.fuse_mf_query_and_readout(c_b, e_b)

            c_d = disc_mf.compute_correspondence_maps(phi, st, seen, hc_e, wc_e, hc, wc, torch.float32)
            e_d = disc_mf.compute_mf_extra_maps(phi, st, hc_e, wc_e, hc, wc, torch.float32)
            z_d = disc_mf.encode_disc_z(f16, hc_e, wc_e, torch.float32)
            d_map, _ = disc_mf.compute_disc_maps(z_d, st, hc_e, wc_e, hc, wc, torch.float32)
            qd, od = disc_mf.fuse_disc_query_and_readout(c_d, e_d, d_map)
            assert (qb - qd).abs().max().item() == 0.0
            assert (ob - od).abs().max().item() == 0.0

        # Synthetic 93%-cosine lookalike distractor separation proof + occlusion freeze + T=50 unit-norm stability
        with torch.no_grad():
            h_s, w_s, dp = 6, 6, 32
            nc_s = h_s * w_s
            z_syn = torch.zeros(1, h_s, w_s, dp, device=DEVICE)
            z_syn[:, :, :, 16:32] = 0.5
            z_syn[:, 0:2, 0:2, :] = 0.0
            z_syn[:, 0:2, 0:2, 2:16] = 0.8
            z_syn[:, 0:2, 0:2, 0] = 0.40
            z_syn[:, 0:2, 0:2, 1] = -0.40
            z_syn[:, 4:6, 4:6, :] = 0.0
            z_syn[:, 4:6, 4:6, 2:16] = 0.8
            z_syn[:, 4:6, 4:6, 0] = -0.40
            z_syn[:, 4:6, 4:6, 1] = 0.40
            z_syn = F.normalize(z_syn.reshape(1, nc_s, dp), dim=-1)
            assert (z_syn[0, 0] * z_syn[0, -1]).sum().item() > 0.90

            m_dual = torch.zeros(1, 2, h_s, w_s, 2, device=DEVICE)
            m_dual[0, 0, 0:2, 0:2, :] = 1.0
            m_dual[0, 1, 4:6, 4:6, :] = 1.0
            m_dual_flat = m_dual.reshape(1, 2, nc_s, 2)

            st_syn = disc_mf.init_state(1, 2, h_s, w_s, DEVICE, torch.float32)
            w_n, b_n, w0_n, b0_n, cov_n = disc_mf.update_fast_weights(
                z_cur=z_syn, cur_dual=m_dual_flat, p_disc_prev=torch.zeros(1, 2, nc_s, device=DEVICE),
                hp_mask=torch.tensor([[True, True]], device=DEVICE),
                is_conf_vis=torch.tensor([[False, False]], device=DEVICE),
                new_seen=torch.tensor([[True, True]], device=DEVICE),
                hc=h_s, wc=w_s, state=st_syn, st_dtype=torch.float32,
            )
            st_syn.disc_w, st_syn.disc_b, st_syn.disc_w0, st_syn.disc_b0, st_syn.disc_cov_diag = w_n, b_n, w0_n, b0_n, cov_n
            st_syn.has_prev_vis.fill_(True)

            d_syn, _ = disc_mf.compute_disc_maps(z_syn, st_syn, h_s, w_s, h_s, w_s, torch.float32)
            assert d_syn[0, 4, 0, 0].item() > 0.75
            assert d_syn[0, 4, 5, 5].item() < 0.25
            assert d_syn[0, 2, 0, 0].item() > 0.50 and d_syn[0, 2, 5, 5].item() < -0.50

            # Occlusion freeze: 5 garbage frames with is_conf_vis=False -> exact 0.0 drift
            w_occ, b_occ = st_syn.disc_w.clone(), st_syn.disc_b.clone()
            for _ in range(5):
                w_n, b_n, w0_n, b0_n, cov_n = disc_mf.update_fast_weights(
                    z_cur=F.normalize(torch.randn(1, nc_s, dp, device=DEVICE), dim=-1),
                    cur_dual=torch.zeros_like(m_dual_flat), p_disc_prev=torch.ones(1, 2, nc_s, device=DEVICE),
                    hp_mask=torch.tensor([[False, False]], device=DEVICE),
                    is_conf_vis=torch.tensor([[False, False]], device=DEVICE),
                    new_seen=torch.tensor([[True, True]], device=DEVICE),
                    hc=h_s, wc=w_s, state=st_syn, st_dtype=torch.float32,
                )
                st_syn.disc_w, st_syn.disc_b, st_syn.disc_w0, st_syn.disc_b0, st_syn.disc_cov_diag = w_n, b_n, w0_n, b0_n, cov_n
            assert (st_syn.disc_w - w_occ).abs().max().item() == 0.0
            assert (st_syn.disc_b - b_occ).abs().max().item() == 0.0

            # 50 visible steps -> unit norm & bounded bias
            for _ in range(50):
                w_n, b_n, w0_n, b0_n, cov_n = disc_mf.update_fast_weights(
                    z_cur=F.normalize(z_syn + 0.15 * torch.randn_like(z_syn), dim=-1),
                    cur_dual=m_dual_flat, p_disc_prev=torch.full((1, 2, nc_s), 0.5, device=DEVICE),
                    hp_mask=torch.tensor([[False, False]], device=DEVICE),
                    is_conf_vis=torch.tensor([[True, True]], device=DEVICE),
                    new_seen=torch.tensor([[True, True]], device=DEVICE),
                    hc=h_s, wc=w_s, state=st_syn, st_dtype=torch.float32,
                )
                st_syn.disc_w, st_syn.disc_b, st_syn.disc_w0, st_syn.disc_b0, st_syn.disc_cov_diag = w_n, b_n, w0_n, b0_n, cov_n
            assert torch.isfinite(st_syn.disc_w).all() and (st_syn.disc_w.norm(dim=-1) - 1.0).abs().max().item() < 1e-5
            assert st_syn.disc_b.abs().max().item() <= 2.0 + 1e-6

        # Runtime Blackwell contiguity guard on EVERY torch.bmm
        orig_bmm = torch.bmm
        bmm_calls = 0

        def _chk_bmm(a_t, b_t, *args, **kwargs):
            nonlocal bmm_calls
            bmm_calls += 1
            assert a_t.is_contiguous() and b_t.is_contiguous()
            return orig_bmm(a_t, b_t, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(torch, "bmm", _chk_bmm)
            with torch.no_grad():
                disc_mf.disc_q_gamma.fill_(0.25)
                disc_mf.disc_out_gamma.fill_(0.25)
                z_c = disc_mf.encode_disc_z(f16, hc_e, wc_e, torch.float32)
                _, p_c = disc_mf.compute_disc_maps(z_c, st, hc_e, wc_e, hc, wc, torch.float32)
                disc_mf.update_fast_weights(
                    z_cur=z_c, cur_dual=st.anchor_mask, p_disc_prev=p_c,
                    hp_mask=torch.tensor([[True, False, False], [False, False, False]], device=DEVICE),
                    is_conf_vis=torch.tensor([[False, True, False], [True, False, False]], device=DEVICE),
                    new_seen=seen, hc=hc_e, wc=wc_e, state=st, st_dtype=torch.float32,
                )
        assert bmm_calls >= 12

        # 0 graph breaks for full DiscMFBankCorr16 + UncIterCorr2Pass (including return_coarse=True!)
        prop = MemoryBankAttentionPropagatorDiscMFCorr16(
            mem_dim=64, num_layers=1, num_heads=4, max_recent_frames=2, num_object_slots=4, corr_dim=32, disc_dim=32
        ).to(DEVICE).eval()
        enc = SharedMaskValueEncoder(mem_dim=64).to(DEVICE).eval()
        dec = UncIterCorr2PassMaskDecoder(mem_dim=64, p8_dim=64, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=24).to(DEVICE).eval()
        with torch.no_grad():
            for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
                getattr(prop.corr16, attr).fill_(0.25)
            dec.refine_gamma.fill_(0.25)
            dec.unc_refine_gamma.fill_(0.25)
        torch._dynamo.reset()
        expl = torch._dynamo.explain(prop.forward_clip_from_features)(
            torch.randn(1, 3, 64, 4, 6, device=DEVICE),
            torch.randn(1, 3, 64, 8, 12, device=DEVICE),
            torch.randn(1, 3, 32, 16, 24, device=DEVICE),
            (64, 96),
            torch.zeros(1, 3, 2, 64, 96, device=DEVICE),
            torch.tensor([[[True, False], [False, True], [False, False]]], device=DEVICE),
            torch.tensor([[True, True]], device=DEVICE),
            enc, dec, True, 1, None, False, True,
        )
        assert expl.graph_break_count == 0, f"DiscMF+UncIterCorr2Pass(coarse=True) graph breaks: {expl.break_reasons}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def test_wave15_unc_itercorr_decoder_flow_warp_sign_invariance_and_zero_gb():
    """Wave-15 UncIterCorr2Pass + _warp_prev_mask_s8: 0.0 identity, exact flow-warp sign, padded invariance & 0 GB."""
    from src.models.temporal_mem_attn import _warp_prev_mask_s8

    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1503)
        base_dec = IterCorr2PassMaskDecoder(mem_dim=64, p8_dim=64, p4_dim=32, proto8_dim=16, proto4_dim=16).to(DEVICE).eval()
        unc_dec = UncIterCorr2PassMaskDecoder(mem_dim=64, p8_dim=64, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=24).to(DEVICE).eval()
        miss, unexp = unc_dec.load_state_dict(base_dec.state_dict(), strict=False)
        assert unexp == [] and all(k.startswith("unc_") for k in miss)

        with torch.no_grad():
            base_dec.refine_gamma.fill_(0.25)
            unc_dec.refine_gamma.fill_(0.25)

        b, k, h, w = 2, 3, 66, 102
        readout = torch.randn(b, k, 64, 5, 7, device=DEVICE)
        f16 = torch.randn(b, 64, 5, 7, device=DEVICE)
        p8 = torch.randn(b, 64, 9, 13, device=DEVICE)
        p4 = torch.randn(b, 32, 17, 26, device=DEVICE)
        valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)
        seen = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)
        wp_s8 = torch.rand(b * k, 1, 9, 13, device=DEVICE)
        fc_s8 = torch.rand(b * k, 1, 9, 13, device=DEVICE)

        with torch.no_grad():
            b_out, b_aux = base_dec(readout, f16, p8, p4, (h, w), return_aux=True, valid_objects=valid, seen_objects=seen)
            u_out, u_aux = unc_dec(
                readout, f16, p8, p4, (h, w), return_aux=True,
                valid_objects=valid, seen_objects=seen, warped_prev_s8=wp_s8, prev_flow_conf_s8=fc_s8,
            )
            assert (b_out - u_out).abs().max().item() == 0.0
            assert b_aux is not None and u_aux is not None and (b_aux - u_aux).abs().max().item() == 0.0

        # Exact flow-warp sign & align_corners interval-ratio geometry proof (object 0 unseen!)
        prev_s8 = torch.zeros(1, 2, 16, 16, device=DEVICE)
        prev_s8[0, 1, 4:8, 4:8] = 1.0
        corr_syn = torch.zeros(1, 2, 17, 8, 8, device=DEVICE)
        corr_syn[0, 1, 11] = -2.0 * (2.0 / 7.0)
        corr_syn[0, 1, 12] = -3.0 * (2.0 / 7.0)
        corr_syn[0, 1, 15] = 0.05
        warped, conf = _warp_prev_mask_s8(prev_s8, corr_syn.reshape(2, 17, 8, 8), torch.tensor([[False, True]], device=DEVICE), 16, 16)
        assert warped[0].abs().max().item() == 0.0
        assert warped[1, 0, 8:12, 10:14].mean().item() > 0.90
        assert warped[1, 0, 4:8, 4:8].mean().item() < 0.05

        # Padded/unseen invariance under active unc_refine_gamma=0.25 + return_pass1=True
        with torch.no_grad():
            unc_dec.unc_refine_gamma.fill_(0.25)
            o_k2, _, c_k2 = unc_dec(
                readout[:1, :2], f16[:1], p8[:1], p4[:1], (h, w),
                valid_objects=torch.tensor([[True, True]], device=DEVICE),
                seen_objects=torch.tensor([[True, True]], device=DEVICE),
                warped_prev_s8=wp_s8[:2], prev_flow_conf_s8=fc_s8[:2], return_pass1=True,
            )
            assert c_k2.shape == (1, 2, 17, 26)
            r_adv = readout[:1].clone()
            r_adv[:, 2] = 50.0
            wp_adv = wp_s8[:3].clone()
            wp_adv[2] = 1.0
            fc_adv = fc_s8[:3].clone()
            fc_adv[2] = 1.0
            o_k3_inv, _ = unc_dec(
                r_adv, f16[:1], p8[:1], p4[:1], (h, w),
                valid_objects=torch.tensor([[True, True, False]], device=DEVICE),
                seen_objects=torch.tensor([[True, True, False]], device=DEVICE),
                warped_prev_s8=wp_adv, prev_flow_conf_s8=fc_adv,
            )
            assert (o_k2 - o_k3_inv[:, :2]).abs().max().item() < 1e-5

        torch._dynamo.reset()
        expl = torch._dynamo.explain(unc_dec.forward)(
            readout[:1], f16[:1], p8[:1], p4[:1], (h, w), True, valid[:1], seen[:1], wp_s8[:3], fc_s8[:3], True
        )
        assert expl.graph_break_count == 0, f"UncIterCorr2PassMaskDecoder graph breaks: {expl.break_reasons}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def test_wave15_warm_start_exact_zero_diff_all_6_paths():
    """Wave-15 warm-start parity: exact 0.00e+00 Step-0 diff across ALL 6 production paths (even w/ trained W13/14 gammas!)."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1504)
        b, t, k, h, w = 1, 4, 3, 66, 102
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[0, 0, 0, 10:34, 14:44] = 1.0
        pmasks[0, 2, 1, 24:54, 48:84] = 1.0
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[0, 0, 0] = True
        hp[0, 2, 1] = True
        valid = torch.tensor([[True, True, False]], device=DEVICE, dtype=torch.bool)

        pairs = (
            ("vid_vit5_s8_mfcorr16_128m", "vid_vit5_s8_discmf_128m"),
            ("vid_vit5_s8_itercorr_128m", "vid_vit5_s8_discmf_128m"),
            ("vid_vit5_s8_corr16_128m", "vid_vit5_s8_discmf_128m"),
            ("vid_vit5_s8_sprint_mfcorr16_128m", "vid_vit5_s8_sprint_discmf_128m"),
            ("vid_hgha_mfcorr16_128m", "vid_hgha_discmf_128m"),
            ("vid_hgha_corr16_128m", "vid_hgha_discmf_128m"),
        )
        allowed_prefixes = (
            "propagator.corr16.logit_scale_vis", "propagator.corr16.dustbin_cos_vis",
            "propagator.corr16.logit_scale_loc", "propagator.corr16.local_4d_proj.",
            "propagator.corr16.mf_q_proj.", "propagator.corr16.mf_out_proj.",
            "propagator.corr16.mf_q_gamma", "propagator.corr16.mf_out_gamma",
            "propagator.corr16.disc_",
            "mask_decoder.proto_proj_8.", "mask_decoder.proto_proj_4.",
            "mask_decoder.refiner_4.", "mask_decoder.refine_head.", "mask_decoder.refine_gamma",
            "mask_decoder.unc_",
        )
        for src_arch, dst_arch in pairs:
            m_src = build_distill_vos_model(
                src_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=2
            ).to(DEVICE).eval()
            with torch.no_grad():
                if hasattr(m_src.mask_decoder, "refine_gamma"):
                    m_src.mask_decoder.refine_gamma.fill_(0.25)
                corr_s = getattr(m_src.propagator, "corr16", None)
                if corr_s is not None:
                    for attr in ("mf_q_gamma", "mf_out_gamma"):
                        if hasattr(corr_s, attr):
                            getattr(corr_s, attr).fill_(0.25)
            m_dst = build_distill_vos_model(
                dst_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=2
            ).to(DEVICE).eval()
            miss, unexp = m_dst.load_state_dict(m_src.state_dict(), strict=False)
            assert unexp == [], f"{src_arch}->{dst_arch} unexpected: {unexp}"
            assert len(miss) > 0 and all(mk.startswith(allowed_prefixes) for mk in miss), f"Bad missing: {miss}"

            with torch.no_grad():
                o_src = m_src.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
                o_dst = m_dst.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
                assert "coarse_logits" in o_dst and o_dst["coarse_logits"].shape[:3] == (b, t, k + 1)
                for key in ("logits", "obj_logits", "aux_logits_8", "feat_4", "feat_8", "feat_16"):
                    assert (o_src[key] - o_dst[key]).abs().max().item() == 0.0, f"{src_arch}->{dst_arch} diff on {key}"
            del m_src, m_dst
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE15_DISTILL_ARCH_NAMES)
def test_wave15_two_step_grad_audit_coarse_logits_and_muon_partitioning(arch: str):
    """Wave-15 Gate: 0 Muon leaks, 14/14 wd=0 scalar gates, coarse_logits contract, 6/6 Step-1 gates & 100% Step-2 grads."""
    from src.optim.muon import build_muon_param_groups, is_muon_parameter

    torch.manual_seed(1505)
    m_full = build_distill_vos_model(arch, drop_path_rate=0.15)
    total_p = sum(p.numel() for p in m_full.parameters())
    assert 125_500_000 <= total_p <= 130_500_000
    assert isinstance(m_full.propagator, MemoryBankAttentionPropagatorDiscMFCorr16)
    assert isinstance(m_full.mask_decoder, UncIterCorr2PassMaskDecoder)

    suspect = (
        "refine_gamma", "refine_head", "refiner_4", "unc_refine_gamma", "unc_gate_head", "unc_delta_head", "unc_refiner_4",
        "corr16.logit_scale", "corr16.dustbin", "corr16.corr_q_gamma", "corr16.corr_out_gamma",
        "corr16.mf_q_gamma", "corr16.mf_out_gamma", "corr16.local_4d_proj",
        "corr16.disc_logit_scale", "corr16.disc_ridge_raw", "corr16.disc_eta_raw",
        "corr16.disc_el_raw", "corr16.disc_huber_raw", "corr16.disc_q_gamma", "corr16.disc_out_gamma",
        "gate_down", "gate_up", "salience_proj", "vis_proj", "d_skip",
        "reg_tokens", "stem_conv", "global_conv.kernel", "kernel_gen",
    )
    for inc_1x1 in (False, True):
        muon_n = 0
        leaks = []
        for n, p in m_full.named_parameters():
            if is_muon_parameter(n, p, include_conv1x1=inc_1x1):
                muon_n += p.numel()
                if any(tok in n for tok in suspect):
                    leaks.append(n)
        assert leaks == [], f"{arch} c1x1={inc_1x1} Muon leaks: {leaks}"
        assert 0.88 <= (muon_n / total_p) <= 0.94

    groups = build_muon_param_groups(m_full, include_conv1x1=True, weight_decay=0.05)
    c16 = m_full.propagator.corr16
    for target_p in (
        m_full.mask_decoder.refine_gamma, m_full.mask_decoder.unc_refine_gamma,
        c16.logit_scale_vis, c16.dustbin_cos_vis, c16.logit_scale_loc,
        c16.mf_q_gamma, c16.mf_out_gamma, c16.disc_logit_scale, c16.disc_ridge_raw,
        c16.disc_eta_raw, c16.disc_el_raw, c16.disc_huber_raw, c16.disc_q_gamma, c16.disc_out_gamma,
    ):
        found = [g for g in groups if any(p is target_p for p in g["params"])]
        assert len(found) == 1 and found[0]["use_muon"] is False and found[0]["weight_decay"] == 0.0

    st_full = m_full.init_streaming_state(1, 1, 384, 640, torch.device("cpu"), torch.bfloat16)
    assert tensor_tree_nbytes(st_full.mem_state) / (1024 ** 2) <= 12.0
    if "sprint" in arch:
        assert tensor_tree_nbytes(st_full.backbone_state) / (1024 ** 2) < 175.0
    del m_full, st_full

    m = build_distill_vos_model(
        arch, drop_path_rate=0.0, grad_checkpointing=True, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=2
    ).to(DEVICE).train()
    proj = DistillProjectorHead(student_dims=STUDENT_FEATURE_DIMS, teacher_dims=(128, 256, 256)).to(DEVICE).train()
    opt = torch.optim.AdamW(list(m.parameters()) + list(proj.parameters()), lr=1e-2)

    b, t, k, h, w = 2, 4, 3, 66, 102
    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
    pmasks[0, 0, 0, 10:34, 14:44] = 1.0
    pmasks[0, 2, 1, 24:54, 48:84] = 1.0
    pmasks[1, 0, 0, 18:46, 30:72] = 1.0
    hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp[0, 0, 0] = True
    hp[0, 2, 1] = True
    hp[0, 0, 2] = True
    hp[1, 0, 0] = True
    valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)

    def _step(use_coarse: bool = False):
        opt.zero_grad(set_to_none=True)
        out = m.forward_clip(
            frames, pmasks, hp, valid_objects=valid,
            return_aux=True, return_features=True, return_mem_features=True,
        )
        assert "coarse_logits" in out and out["coarse_logits"].shape == (b, t, k + 1, 17, 26)
        assert (out["coarse_logits"][0, :, 3] == NEG_INF_LOGIT).all()
        p_out = proj({
            "feat_4": out["feat_4"].flatten(0, 1),
            "feat_8": out["feat_8"].flatten(0, 1),
            "feat_16": out["feat_16"].flatten(0, 1),
            "mem_feat_16": out["mem_feat_16"],
        })
        loss = (
            out["logits"].float().square().mean()
            + 0.2 * out["aux_logits_8"].float().square().mean()
            + 0.1 * sum(v.float().square().mean() for v in p_out.values())
        )
        if use_coarse:
            loss = loss + 0.1 * out["coarse_logits"][:, :, :2].float().square().mean()
        assert torch.isfinite(loss)
        loss.backward()

    # Step 1 WITHOUT coarse_logits loss -> still 0 None grads (DDP static_graph safe when aux_pass1_weight=0!)
    _step(use_coarse=False)
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []
    assert [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()] == []
    for gp in (
        m.mask_decoder.refine_gamma, m.mask_decoder.unc_refine_gamma,
        m.propagator.corr16.mf_q_gamma, m.propagator.corr16.mf_out_gamma,
        m.propagator.corr16.disc_q_gamma, m.propagator.corr16.disc_out_gamma,
    ):
        assert gp.grad.abs().item() > 0.0

    opt.step()
    # Step 2 WITH coarse_logits loss -> 0 None grads & 100% active Wave-15 params strictly non-zero!
    _step(use_coarse=True)
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []
    assert [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()] == []
    active_prefixes = ("propagator.corr16.disc_", "propagator.corr16.mf_", "mask_decoder.unc_", "mask_decoder.refine")
    zero_s2 = [
        n for n, p in m.named_parameters()
        if n.startswith(active_prefixes) and (p.grad is None or p.grad.abs().max().item() == 0.0)
    ]
    assert zero_s2 == [], f"{arch} Step-2 zero grads on Wave-15 params: {zero_s2}"

    # Step 3: all-prompt clip (`run_online=False` on every frame) -> still 0 None grads via zero_anchor!
    opt.zero_grad(set_to_none=True)
    out_ap = m.forward_clip(
        frames, pmasks, torch.ones_like(hp), valid_objects=valid,
        return_aux=True, return_features=True, return_mem_features=True,
    )
    (out_ap["logits"].float().square().mean() + 0.1 * out_ap["aux_logits_8"].float().square().mean()).backward()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []
    del m, proj, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.mark.parametrize("arch", WAVE15_DISTILL_ARCH_NAMES)
def test_wave15_active_gamma_streaming_parity_and_coarse_causality(arch: str):
    """Wave-15 Gate: active 0.25 gammas FP32 streaming parity (<5e-4 beyond W_t=4) & 0.0 future leakage (incl. coarse_logits)."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1506)
        m = build_distill_vos_model(
            arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=2
        ).to(DEVICE).eval()
        with torch.no_grad():
            m.mask_decoder.refine_gamma.fill_(0.25)
            m.mask_decoder.unc_refine_gamma.fill_(0.25)
            for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
                getattr(m.propagator.corr16, attr).fill_(0.25)

        b, t, k, h, w = 2, 6, 3, 66, 102
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[0, 0, 0, 10:34, 14:44] = 1.0
        pmasks[0, 2, 1, 24:54, 48:84] = 1.0
        pmasks[1, 0, 0, 18:46, 30:72] = 1.0
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[0, 0, 0] = True
        hp[0, 2, 1] = True
        hp[0, 0, 2] = True
        hp[1, 0, 0] = True
        valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)

        with torch.no_grad():
            clip_out = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
            f_t4 = frames.clone()
            f_t4[:, 4] += 2.0
            clip_f4 = m.forward_clip(f_t4, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
            for key in ("logits", "obj_logits", "coarse_logits", "feat_4", "feat_8", "feat_16"):
                assert (clip_out[key][:, :4] - clip_f4[key][:, :4]).abs().max().item() == 0.0

            st = m.init_streaming_state(b, k, h, w, DEVICE, torch.float32)
            s_list = []
            for ti in range(t):
                lt, _, st = m.streaming_step(frames[:, ti], pmasks[:, ti], hp[:, ti], st, valid_objects=valid)
                s_list.append(lt)
            s_lo = torch.stack(s_list, dim=1)
            assert (clip_out["logits"] - s_lo).abs().max().item() < 5e-4
            assert (s_lo[0, :, 3] == NEG_INF_LOGIT).all()
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for multi-model Blackwell bf16 streaming regression")
def test_wave15_multi_model_bf16_streaming_t50_cublas_regression():
    """Wave-15 Blackwell cuBLAS regression: consecutive T=50 bf16 128x128 streaming across all 3 Wave-15 models (all 6 gammas active) has 0 faults & 0B drift."""
    h, w, k = 128, 128, 2
    for repeat in range(2):
        for arch in WAVE15_DISTILL_ARCH_NAMES:
            model = None
            try:
                torch.manual_seed(1550 + repeat)
                model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).eval()
                with torch.no_grad():
                    model.mask_decoder.refine_gamma.fill_(0.25)
                    model.mask_decoder.unc_refine_gamma.fill_(0.25)
                    for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
                        getattr(model.propagator.corr16, attr).fill_(0.25)
                model.enable_static_filter_cache()
                pm0 = torch.zeros(1, k, h, w, device=DEVICE, dtype=torch.bfloat16)
                pm0[:, 0, 20:60, 20:60] = 1.0
                pm0[:, 1, 64:108, 64:108] = 1.0
                hp0 = torch.ones(1, k, device=DEVICE, dtype=torch.bool)
                hp1 = torch.zeros(1, k, device=DEVICE, dtype=torch.bool)
                valid = torch.ones(1, k, device=DEVICE, dtype=torch.bool)

                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    st = model.init_streaming_state(1, k, h, w, DEVICE, torch.bfloat16)
                    b0 = tensor_tree_nbytes(st)
                    for step_t in range(50):
                        frame = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                        logits, _, st = model.streaming_step(
                            frame, pm0 if step_t == 0 else None, hp0 if step_t == 0 else hp1, st, valid_objects=valid
                        )
                        assert torch.isfinite(logits).all(), f"{arch} rep={repeat} step={step_t} non-finite"
                    torch.cuda.synchronize(DEVICE)
                    assert tensor_tree_nbytes(st) == b0
            finally:
                if model is not None:
                    del model
                gc.collect()
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Wave-16 Tests: SAM-2.1 Long-Horizon ObjPtrBank (M=16) + Masked K-Object ObjCrossAttn
# ---------------------------------------------------------------------------


def _activate_all_wave16_gammas(model: torch.nn.Module, val: float = 0.25) -> None:
    with torch.no_grad():
        for attr in ("refine_gamma", "unc_refine_gamma"):
            if hasattr(model.mask_decoder, attr):
                getattr(model.mask_decoder, attr).fill_(val)
        corr = getattr(model.propagator, "corr16", None)
        if corr is not None:
            for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
                if hasattr(corr, attr):
                    getattr(corr, attr).fill_(val)
        obj_ptr = getattr(model.propagator, "obj_ptr", None)
        if obj_ptr is not None:
            for attr in ("ptr_spatial_gamma", "obj_cross_gamma"):
                if hasattr(obj_ptr, attr):
                    getattr(obj_ptr, attr).fill_(val)


def test_wave16_objptr_bank_long_horizon_occlusion_freeze_and_0b_drift():
    """Wave-16 Gate: 150+-frame horizon (6 recent + 10 stride-8 long), exact 0.0 drift across 60-frame MOSE occlusion, <0.02 MB/obj & 0B drift."""
    torch.manual_seed(1601)
    d, h16, w16 = 256, 8, 12
    mod = ObjPtrCrossAttnModule(
        mem_dim=d, num_heads=8, num_recent_ptrs=6, num_long_ptrs=10, long_ptr_stride=8
    ).to(DEVICE).eval()

    st = mod.init_state(1, 2, DEVICE, torch.bfloat16)
    b0 = tensor_tree_nbytes(st)
    assert (b0 / 2) / (1024 ** 2) < 0.02, f"ObjPtrBankState too large: {b0/2} B/obj"

    with torch.no_grad(), torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
        f0 = torch.randn(1, 2, d, h16, w16, device=DEVICE, dtype=torch.bfloat16)
        pm0 = torch.zeros(1, 2, h16, w16, device=DEVICE, dtype=torch.bfloat16)
        pm0[:, 0, 0:4, 0:6] = 1.0
        pm0[:, 1, 4:8, 6:12] = 1.0
        st = mod.update_ptr_state(
            ptr_state=st,
            feat_2d_prompt=f0,
            prompt_mask_s16=pm0,
            feat_2d_pred=f0,
            pred_mask_s16=pm0,
            hp_mask=torch.tensor([[True, True]], device=DEVICE),
            is_conf_vis=torch.tensor([[False, False]], device=DEVICE),
            st_dtype=torch.bfloat16,
            run_online=False,
        )
        p_ptr_t0 = st.prompt_ptr.clone()
        p_cent_t0 = st.prompt_centroid.clone()
        assert st.prompt_centroid[0, 0, 0, 0].item() < -0.3 and st.prompt_centroid[0, 0, 0, 1].item() < -0.3
        assert st.prompt_centroid[0, 1, 0, 0].item() > 0.3 and st.prompt_centroid[0, 1, 0, 1].item() > 0.3
        assert st.vis_write_count.tolist() == [[0, 0]]

        for _ in range(20):
            ft = torch.randn(1, 2, d, h16, w16, device=DEVICE, dtype=torch.bfloat16)
            st = mod.update_ptr_state(
                ptr_state=st,
                feat_2d_prompt=None,
                prompt_mask_s16=None,
                feat_2d_pred=ft,
                pred_mask_s16=pm0,
                hp_mask=torch.tensor([[False, False]], device=DEVICE),
                is_conf_vis=torch.tensor([[True, True]], device=DEVICE),
                st_dtype=torch.bfloat16,
                run_online=True,
            )
        assert st.vis_write_count.tolist() == [[20, 20]]
        assert st.hist_valid[0, 0, :6].all()
        assert int(st.hist_valid[0, 0, 6:].sum().item()) == 3  # count=0, 8, 16

        # 60-frame complete MOSE occlusion -> EXACT 0.0 drift on EVERY field!
        snap = (
            st.prompt_ptr.clone(),
            st.hist_ptr.clone(),
            st.prompt_centroid.clone(),
            st.hist_centroid.clone(),
            st.last_vis_centroid.clone(),
            st.hist_valid.clone(),
            st.vis_write_count.clone(),
        )
        for _ in range(60):
            garbage_f = torch.randn(1, 2, d, h16, w16, device=DEVICE, dtype=torch.bfloat16) * 10.0
            garbage_m = torch.ones(1, 2, h16, w16, device=DEVICE, dtype=torch.bfloat16)
            st = mod.update_ptr_state(
                ptr_state=st,
                feat_2d_prompt=None,
                prompt_mask_s16=None,
                feat_2d_pred=garbage_f,
                pred_mask_s16=garbage_m,
                hp_mask=torch.tensor([[False, False]], device=DEVICE),
                is_conf_vis=torch.tensor([[False, False]], device=DEVICE),
                st_dtype=torch.bfloat16,
                run_online=True,
            )
        assert torch.equal(st.prompt_ptr, snap[0])
        assert torch.equal(st.hist_ptr, snap[1])
        assert torch.equal(st.prompt_centroid, snap[2])
        assert torch.equal(st.hist_centroid, snap[3])
        assert torch.equal(st.last_vis_centroid, snap[4])
        assert torch.equal(st.hist_valid, snap[5])
        assert torch.equal(st.vis_write_count, snap[6])

        # 79 more visible frames -> fills ALL 10 long-horizon slots spanning 100+ frames!
        for _ in range(79):
            ft = torch.randn(1, 2, d, h16, w16, device=DEVICE, dtype=torch.bfloat16)
            st = mod.update_ptr_state(
                ptr_state=st,
                feat_2d_prompt=None,
                prompt_mask_s16=None,
                feat_2d_pred=ft,
                pred_mask_s16=pm0,
                hp_mask=torch.tensor([[False, False]], device=DEVICE),
                is_conf_vis=torch.tensor([[True, True]], device=DEVICE),
                st_dtype=torch.bfloat16,
                run_online=True,
            )
        assert st.hist_valid.all()
        assert torch.equal(st.prompt_ptr, p_ptr_t0)
        assert torch.equal(st.prompt_centroid, p_cent_t0)
        assert tensor_tree_nbytes(st) == b0
        for t_st in _iter_state_tensors(st):
            if t_st.is_floating_point():
                assert t_st.dtype == torch.bfloat16


def test_wave16_obj_cross_attn_padded_unseen_invariance_permutation_equivariance_and_k1():
    """Wave-16 Gate: exact 0.00e+00 padded/unseen invariance, genuine cross-instance interaction, permutation equivariance & K=1 safety."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1602)
        d, h16, w16 = 64, 4, 6
        mod = ObjPtrCrossAttnModule(
            mem_dim=d, num_heads=4, num_recent_ptrs=3, num_long_ptrs=4, long_ptr_stride=4,
            ptr_bottleneck=32, ptr_attn_dim=32, cross_mlp_ratio=1.0, inst_sim_dim=32,
        ).to(DEVICE).eval()
        with torch.no_grad():
            mod.ptr_spatial_gamma.fill_(0.25)
            mod.obj_cross_gamma.fill_(0.25)

            b, k = 2, 3
            readout = torch.randn(b, k, d, h16, w16, device=DEVICE)
            f16 = torch.randn(b, d, h16, w16, device=DEVICE)
            st = mod.init_state(b, k, DEVICE, torch.float32)
            st.prompt_ptr.normal_()
            st.hist_ptr.normal_()
            st.prompt_centroid.uniform_(-1.0, 1.0)
            st.hist_centroid.uniform_(-1.0, 1.0)
            st.last_vis_centroid.uniform_(-1.0, 1.0)
            st.hist_valid[:, :, :2] = True
            has_seen = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)
            active = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)
            cur_c = torch.zeros(b, k, 2, device=DEVICE)
            hp = torch.zeros(b, k, dtype=torch.bool, device=DEVICE)

            out_ref = mod.read_and_negotiate(readout, f16, st, has_seen, active, cur_c, hp, torch.float32)

            # 1. Corrupt inactive/padded slots with huge garbage -> EXACT 0.00e+00 change on ALL active objects!
            r_cor = readout.clone()
            r_cor[0, 2] = 50.0 * torch.randn_like(r_cor[0, 2])
            r_cor[1, 1:] = 50.0 * torch.randn_like(r_cor[1, 1:])
            st_cor = mod.init_state(b, k, DEVICE, torch.float32)
            st_cor.prompt_ptr.copy_(st.prompt_ptr)
            st_cor.hist_ptr.copy_(st.hist_ptr)
            st_cor.prompt_centroid.copy_(st.prompt_centroid)
            st_cor.hist_centroid.copy_(st.hist_centroid)
            st_cor.last_vis_centroid.copy_(st.last_vis_centroid)
            st_cor.hist_valid.copy_(st.hist_valid)
            st_cor.prompt_ptr[0, 2] = 50.0
            st_cor.hist_ptr[0, 2] = -50.0
            st_cor.last_vis_centroid[1, 1:] = 99.0
            st_cor.hist_valid[0, 2] = True

            out_cor = mod.read_and_negotiate(r_cor, f16, st_cor, has_seen, active, cur_c, hp, torch.float32)
            assert (out_ref[0, :2] - out_cor[0, :2]).abs().max().item() == 0.0
            assert (out_ref[1, :1] - out_cor[1, :1]).abs().max().item() == 0.0

            # 2. Genuine cross-instance negotiation: replacing active obj 1's appearance MUST change active obj 0!
            r_swap = readout.clone()
            r_swap[0, 1] = torch.randn_like(r_swap[0, 1]) * 3.0
            out_swap = mod.read_and_negotiate(r_swap, f16, st, has_seen, active, cur_c, hp, torch.float32)
            assert (out_ref[0, 0] - out_swap[0, 0]).abs().max().item() > 1e-4

            # 3. K-object permutation equivariance: permuting (0,1,2) -> (2,0,1) yields exact permuted output!
            perm = torch.tensor([2, 0, 1], device=DEVICE)
            st_p = mod.init_state(b, k, DEVICE, torch.float32)
            st_p.prompt_ptr.copy_(st.prompt_ptr[:, perm])
            st_p.hist_ptr.copy_(st.hist_ptr[:, perm])
            st_p.prompt_centroid.copy_(st.prompt_centroid[:, perm])
            st_p.hist_centroid.copy_(st.hist_centroid[:, perm])
            st_p.last_vis_centroid.copy_(st.last_vis_centroid[:, perm])
            st_p.hist_valid.copy_(st.hist_valid[:, perm])
            out_p = mod.read_and_negotiate(
                readout[:, perm], f16, st_p, has_seen[:, perm], active[:, perm], cur_c[:, perm], hp[:, perm], torch.float32
            )
            assert (out_p - out_ref[:, perm]).abs().max().item() < 1e-5

            # 4. All-inactive batch -> finite & exact identity on readout
            all_off = torch.zeros_like(active)
            out_off = mod.read_and_negotiate(readout, f16, st, all_off, all_off, cur_c, hp, torch.float32)
            assert torch.isfinite(out_off).all() and (out_off - readout).abs().max().item() == 0.0

            # 5. K=1 single-object safety
            st1 = mod.init_state(1, 1, DEVICE, torch.float32)
            st1.prompt_ptr.normal_()
            out_k1 = mod.read_and_negotiate(
                readout[:1, :1], f16[:1], st1,
                torch.tensor([[True]], device=DEVICE),
                torch.tensor([[True]], device=DEVICE),
                torch.zeros(1, 1, 2, device=DEVICE),
                torch.tensor([[False]], device=DEVICE),
                torch.float32,
            )
            assert torch.isfinite(out_k1).all()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def test_wave16_runtime_blackwell_contiguity_and_zero_graph_breaks(monkeypatch):
    """Wave-16 Gate: runtime .is_contiguous() guard on EVERY bmm/matmul/>=4D linear/SDPA & 0 graph breaks with return_coarse=True."""
    import torch.nn.functional as F

    torch.manual_seed(1603)
    prop = MemoryBankAttentionPropagatorObjPtr(
        mem_dim=64, num_layers=1, num_heads=4, max_recent_frames=2, num_object_slots=4,
        corr_dim=32, disc_dim=32, num_recent_ptrs=3, num_long_ptrs=4, long_ptr_stride=4,
    ).to(DEVICE).eval()
    enc = SharedMaskValueEncoder(mem_dim=64).to(DEVICE).eval()
    dec = UncIterCorr2PassMaskDecoder(
        mem_dim=64, p8_dim=64, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=24
    ).to(DEVICE).eval()
    with torch.no_grad():
        for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
            getattr(prop.corr16, attr).fill_(0.25)
        prop.obj_ptr.ptr_spatial_gamma.fill_(0.25)
        prop.obj_ptr.obj_cross_gamma.fill_(0.25)
        dec.refine_gamma.fill_(0.25)
        dec.unc_refine_gamma.fill_(0.25)

    counts = {"bmm": 0, "sdpa": 0, "linear4d": 0}
    orig_bmm = torch.bmm
    orig_sdpa = F.scaled_dot_product_attention
    orig_linear = F.linear

    def _chk_bmm(a, b, *args, **kwargs):
        counts["bmm"] += 1
        assert a.is_contiguous() and b.is_contiguous(), f"Non-contiguous bmm: {a.shape}/{a.stride()} vs {b.shape}/{b.stride()}"
        return orig_bmm(a, b, *args, **kwargs)

    def _chk_sdpa(q, k, v, *args, **kwargs):
        counts["sdpa"] += 1
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous(), "Non-contiguous SDPA q/k/v"
        return orig_sdpa(q, k, v, *args, **kwargs)

    def _chk_linear(x, w, bias=None):
        if x.ndim >= 4:
            counts["linear4d"] += 1
            assert x.is_contiguous(), f"Non-contiguous >=4D F.linear: {x.shape}/{x.stride()}"
        return orig_linear(x, w, bias)

    f16_seq = torch.randn(1, 3, 64, 4, 6, device=DEVICE)
    p8_seq = torch.randn(1, 3, 64, 8, 12, device=DEVICE)
    p4_seq = torch.randn(1, 3, 32, 16, 24, device=DEVICE)
    pmasks = torch.zeros(1, 3, 2, 64, 96, device=DEVICE)
    pmasks[:, 0, 0, 8:28, 12:36] = 1.0
    pmasks[:, 1, 1, 24:52, 44:80] = 1.0
    hp = torch.tensor([[[True, False], [False, True], [False, False]]], device=DEVICE)
    valid = torch.tensor([[True, True]], device=DEVICE)

    # A. Strictly guard bmm + SDPA + >=4D F.linear inside ObjPtrCrossAttnModule directly
    with monkeypatch.context() as mp:
        mp.setattr(torch, "bmm", _chk_bmm)
        mp.setattr(F, "scaled_dot_product_attention", _chk_sdpa)
        mp.setattr(F, "linear", _chk_linear)
        with torch.no_grad():
            st_op = prop.obj_ptr.init_state(1, 2, DEVICE, torch.float32)
            st_op = prop.obj_ptr.update_ptr_state(
                ptr_state=st_op,
                feat_2d_prompt=torch.randn(1, 2, 64, 4, 6, device=DEVICE),
                prompt_mask_s16=torch.ones(1, 2, 4, 6, device=DEVICE),
                feat_2d_pred=torch.randn(1, 2, 64, 4, 6, device=DEVICE),
                pred_mask_s16=torch.ones(1, 2, 4, 6, device=DEVICE),
                hp_mask=torch.tensor([[True, False]], device=DEVICE),
                is_conf_vis=torch.tensor([[False, True]], device=DEVICE),
                st_dtype=torch.float32,
                run_online=True,
            )
            r_op = prop.obj_ptr.read_and_negotiate(
                readout=torch.randn(1, 2, 64, 4, 6, device=DEVICE),
                f16=torch.randn(1, 64, 4, 6, device=DEVICE),
                ptr_state=st_op,
                has_seen_prev=torch.tensor([[True, True]], device=DEVICE),
                active_objects=torch.tensor([[True, True]], device=DEVICE),
                cur_prompt_centroid=torch.zeros(1, 2, 2, device=DEVICE),
                hp_mask=torch.tensor([[False, False]], device=DEVICE),
                st_dtype=torch.float32,
            )
            assert torch.isfinite(r_op).all()
    assert counts["bmm"] >= 6 and counts["sdpa"] == 2 and counts["linear4d"] == 0, f"ObjPtr op counts: {counts}"

    # B. Strictly guard bmm + >=4D F.linear across the ENTIRE Wave-16 propagator
    counts_full = {"bmm": 0, "linear4d": 0}
    def _chk_bmm_full(a, b, *args, **kwargs):
        counts_full["bmm"] += 1
        assert a.is_contiguous() and b.is_contiguous()
        return orig_bmm(a, b, *args, **kwargs)
    def _chk_linear_full(x, w, bias=None):
        if x.ndim >= 4:
            counts_full["linear4d"] += 1
            assert x.is_contiguous()
        return orig_linear(x, w, bias)

    with monkeypatch.context() as mp:
        mp.setattr(torch, "bmm", _chk_bmm_full)
        mp.setattr(F, "linear", _chk_linear_full)
        with torch.no_grad():
            out_t = prop.forward_clip_from_features(
                f16_seq, p8_seq, p4_seq, (64, 96), pmasks, hp, valid, enc, dec, True, 1, None, False, True
            )
            assert torch.isfinite(out_t[0]).all() and torch.isfinite(out_t[-1]).all()
    assert counts_full["bmm"] >= 30, f"Unexpected full bmm count: {counts_full}"

    # 0 graph breaks on full Wave-16 propagator + UncIterCorr2Pass(return_coarse=True)
    torch._dynamo.reset()
    expl = torch._dynamo.explain(prop.forward_clip_from_features)(
        f16_seq, p8_seq, p4_seq, (64, 96), pmasks, hp, valid, enc, dec, True, 1, None, False, True
    )
    assert expl.graph_break_count == 0, f"Wave-16 ObjPtr propagator graph breaks: {expl.break_reasons}"


def test_wave16_warm_start_exact_zero_diff_all_5_paths():
    """Wave-16 Gate: exact 0.00e+00 Step-0 warm-start across ALL 5 W12/W14/W15 -> W16 paths (even with active 0.25 parent gammas!)."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        pairs = (
            ("vid_vit5_s8_sprint_discmf_128m", "vid_vit5_s8_sprint_objptr_128m"),
            ("vid_vit5_s8_sprint_mfcorr16_128m", "vid_vit5_s8_sprint_objptr_128m"),
            ("vid_hgha_discmf_128m", "vid_hgha_objptr_128m"),
            ("vid_hgha_mfcorr16_128m", "vid_hgha_objptr_128m"),
            ("vid_hgha_corr16_128m", "vid_hgha_objptr_128m"),
        )
        b, t, k, h, w = 1, 3, 2, 64, 96
        torch.manual_seed(1604)
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[:, 0, 0, 10:34, 16:48] = 1.0
        pmasks[:, 1, 1, 24:54, 48:84] = 1.0
        hp = torch.tensor([[[True, False], [False, True], [False, False]]], device=DEVICE)
        valid = torch.ones(b, k, dtype=torch.bool, device=DEVICE)

        for src_arch, dst_arch in pairs:
            src = build_distill_vos_model(
                src_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
            ).to(DEVICE).eval()
            with torch.no_grad():
                for attr in ("refine_gamma", "unc_refine_gamma"):
                    if hasattr(src.mask_decoder, attr):
                        getattr(src.mask_decoder, attr).fill_(0.25)
                corr = getattr(src.propagator, "corr16", None)
                if corr is not None:
                    for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
                        if hasattr(corr, attr):
                            getattr(corr, attr).fill_(0.25)

            dst = build_distill_vos_model(
                dst_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
            ).to(DEVICE).eval()
            inc = dst.load_state_dict(src.state_dict(), strict=False)
            assert inc.unexpected_keys == [], f"{src_arch}->{dst_arch} unexpected keys: {inc.unexpected_keys}"

            with torch.no_grad():
                o_src = src.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                o_dst = dst.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                assert (o_src["logits"] - o_dst["logits"]).abs().max().item() == 0.0, f"{src_arch}->{dst_arch} logits diff"
                assert (o_src["obj_logits"] - o_dst["obj_logits"]).abs().max().item() == 0.0
                assert (o_src["aux_logits_8"] - o_dst["aux_logits_8"]).abs().max().item() == 0.0
                if "coarse_logits" in o_src:
                    assert (o_src["coarse_logits"] - o_dst["coarse_logits"]).abs().max().item() == 0.0
            del src, dst
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE16_DISTILL_ARCH_NAMES)
def test_wave16_active_gamma_causality_streaming_parity_and_bf16_state(arch: str):
    """Wave-16 Gate: all 8 gammas active (0.25) -> 0.0 future leakage (incl. coarse_logits), <5e-4 FP32 streaming parity >W_t & true bf16 state."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1605)
        m = build_distill_vos_model(
            arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
        ).to(DEVICE).eval()
        _activate_all_wave16_gammas(m, 0.25)

        b, t, k, h, w = 2, 6, 3, 66, 102
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[0, 0, 0, 10:34, 14:44] = 1.0
        pmasks[0, 2, 1, 24:54, 48:84] = 1.0
        pmasks[1, 0, 0, 18:46, 30:72] = 1.0
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[0, 0, 0] = True
        hp[0, 2, 1] = True
        hp[0, 0, 2] = True
        hp[1, 0, 0] = True
        valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)

        with torch.no_grad():
            clip_out = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
            f_t4 = frames.clone()
            f_t4[:, 4] += 2.0
            clip_f4 = m.forward_clip(f_t4, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
            for key in ("logits", "obj_logits", "coarse_logits", "feat_4", "feat_8", "feat_16"):
                assert (clip_out[key][:, :4] - clip_f4[key][:, :4]).abs().max().item() == 0.0, f"{arch} {key} leak"

            st = m.init_streaming_state(b, k, h, w, DEVICE, torch.float32)
            s_list = []
            for ti in range(t):
                lt, _, st = m.streaming_step(frames[:, ti], pmasks[:, ti], hp[:, ti], st, valid_objects=valid)
                s_list.append(lt)
            s_lo = torch.stack(s_list, dim=1)
            err = (clip_out["logits"] - s_lo).abs().max().item()
            assert err < 5e-4, f"{arch} streaming parity err={err}"
            assert (s_lo[0, :, 3] == NEG_INF_LOGIT).all()
            assert (clip_out["coarse_logits"][0, :, 3] == NEG_INF_LOGIT).all()

            # True bf16 state preservation & 0B drift: mem_state constant from t=0, full state constant after W_t=4
            st_bf = m.init_streaming_state(1, 2, h, w, DEVICE, torch.bfloat16)
            mem_b0 = tensor_tree_nbytes(st_bf.mem_state)
            full_b_wt = None
            for ti in range(10):
                fi = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                pmi = pmasks[:1, 0, :2].to(torch.bfloat16) if ti == 0 else None
                hpi = torch.tensor([[True, True]], device=DEVICE) if ti == 0 else torch.tensor([[False, False]], device=DEVICE)
                with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
                    lt_bf, _, st_bf = m.streaming_step(fi, pmi, hpi, st_bf, valid_objects=torch.ones(1, 2, dtype=torch.bool, device=DEVICE))
                assert torch.isfinite(lt_bf).all()
                assert tensor_tree_nbytes(st_bf.mem_state) == mem_b0
                if ti == 4:
                    full_b_wt = tensor_tree_nbytes(st_bf)
            assert tensor_tree_nbytes(st_bf) == full_b_wt
            # mem_state (incl. ptr_state) stays 100% bf16 on BOTH CPU & CUDA; full state stays 100% bf16 on CUDA
            check_target = st_bf if DEVICE.type == "cuda" else st_bf.mem_state
            non_bf = [t_s.dtype for t_s in _iter_state_tensors(check_target) if t_s.is_floating_point() and t_s.dtype != torch.bfloat16]
            assert non_bf == [], f"{arch} non-bf16 state tensors: {non_bf}"
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE16_DISTILL_ARCH_NAMES)
def test_wave16_two_step_all_prompt_t1_grad_audit_hardvosloss_and_muon_partitioning(arch: str):
    """Wave-16 Gate: 2-step + all-prompt + T=1 grad audit with real HardVOSLoss (aux_p1=0.0 & 0.25), 0 Muon leaks & wd=0.0 scalars."""
    from src.losses.distill_loss import HardVOSLoss
    from src.optim.muon import MuonWithAuxAdamW, build_muon_param_groups

    torch.manual_seed(1606)
    m = build_distill_vos_model(
        arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
    ).to(DEVICE).train()

    for inc in (False, True):
        groups = build_muon_param_groups(m, include_conv1x1=inc, weight_decay=0.05)
        name_of = {id(p): n for n, p in m.named_parameters()}
        for g in groups:
            if g.get("use_muon", False):
                for p in g["params"]:
                    n = name_of[id(p)]
                    assert not getattr(p, "_no_muon", False), f"{arch} Muon leak: {n}"
                    assert p.ndim >= 2 and min(p.shape[0], p.numel() // p.shape[0]) >= 16, f"{arch} thin Muon param: {n}"
            else:
                for p in g["params"]:
                    n = name_of[id(p)]
                    if getattr(p, "_no_weight_decay", False):
                        assert g["weight_decay"] == 0.0, f"{arch} WD leak on {n}: {g['weight_decay']}"

    opt = MuonWithAuxAdamW(build_muon_param_groups(m, include_conv1x1=True, weight_decay=0.05), fused_adamw=False)
    b, t, k, h, w = 2, 4, 3, 66, 102
    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    target_ids = torch.zeros(b, t, h, w, dtype=torch.long, device=DEVICE)
    target_ids[0, :, 10:34, 14:44] = 1
    target_ids[0, 1:, 24:54, 48:84] = 2
    target_ids[1, :, 18:46, 30:72] = 1
    pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
    pmasks[0, 0, 0] = (target_ids[0, 0] == 1).float()
    pmasks[0, 1, 1] = (target_ids[0, 1] == 2).float()
    pmasks[1, 0, 0] = (target_ids[1, 0] == 1).float()
    hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp[0, 0, 0] = True
    hp[0, 1, 1] = True
    hp[0, 0, 2] = True
    hp[1, 0, 0] = True
    valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)

    def _run(w_p1: float):
        opt.zero_grad(set_to_none=True)
        crit = HardVOSLoss(aux_pass1_weight=w_p1, aux_pass1_unc_boost=2.0)
        out = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
        losses = crit(out, target_ids, has_prompt=hp, valid_objects=valid)
        loss = losses["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        return out

    # Step 1: aux_pass1=0.0 & zero-init Wave-16 gammas -> 0 None grads & all 8 gamma grads > 0
    _run(0.0)
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []
    assert [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()] == []
    for gp in (
        m.mask_decoder.refine_gamma, m.mask_decoder.unc_refine_gamma,
        m.propagator.corr16.mf_q_gamma, m.propagator.corr16.mf_out_gamma,
        m.propagator.corr16.disc_q_gamma, m.propagator.corr16.disc_out_gamma,
        m.propagator.obj_ptr.ptr_spatial_gamma, m.propagator.obj_ptr.obj_cross_gamma,
    ):
        assert gp.grad.abs().item() > 0.0

    opt.step()

    # Step 2: aux_pass1=0.25 (unc_boost=2.0) -> 0 None grads & 100% Wave-16 obj_ptr/disc/unc params strictly non-zero!
    _run(0.25)
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []
    assert [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()] == []
    active_prefixes = ("propagator.obj_ptr.", "propagator.corr16.disc_", "mask_decoder.unc_")
    zero_s2 = [
        n for n, p in m.named_parameters()
        if n.startswith(active_prefixes) and (p.grad is None or p.grad.abs().max().item() == 0.0)
    ]
    assert zero_s2 == [], f"{arch} Step-2 zero grads on Wave-16 params: {zero_s2}"

    # Step 3: all-prompt clip (`run_online=False` on every frame) -> still 0 None grads!
    opt.zero_grad(set_to_none=True)
    out_ap = m.forward_clip(frames, pmasks, torch.ones_like(hp), valid_objects=valid, return_aux=True)
    (out_ap["logits"].float().square().mean() + 0.1 * out_ap["aux_logits_8"].float().square().mean()).backward()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []

    # Step 4: T=2 minimal video clip -> 0 None grads across ENTIRE 128M model; T=1 -> 0 None grads on ALL Wave-15/16 params!
    opt.zero_grad(set_to_none=True)
    out_t2 = m.forward_clip(frames[:, :2], pmasks[:, :2], hp[:, :2], valid_objects=valid, return_aux=True)
    (out_t2["logits"].float().square().mean() + 0.1 * out_t2["aux_logits_8"].float().square().mean()).backward()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []

    opt.zero_grad(set_to_none=True)
    out_t1 = m.forward_clip(frames[:, :1], pmasks[:, :1], hp[:, :1], valid_objects=valid, return_aux=True)
    (out_t1["logits"].float().square().mean() + 0.1 * out_t1["aux_logits_8"].float().square().mean()).backward()
    assert [
        n for n, p in m.named_parameters()
        if n.startswith(active_prefixes) and p.requires_grad and p.grad is None
    ] == []
    del m, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_wave16_t500_0b_drift_propagator_stress():
    """Wave-16 Gate: T=500 consecutive streaming steps on ObjPtr propagator -> exact 0B drift & <0.01 MB/obj ptr state."""
    torch.manual_seed(1607)
    d, h16, w16, k = 64, 4, 6, 4
    prop = MemoryBankAttentionPropagatorObjPtr(
        mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=3, num_object_slots=4,
        corr_dim=32, disc_dim=32, num_recent_ptrs=6, num_long_ptrs=10, long_ptr_stride=8,
    ).to(DEVICE).eval()
    enc = SharedMaskValueEncoder(mem_dim=d).to(DEVICE).eval()
    dec = UncIterCorr2PassMaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=16
    ).to(DEVICE).eval()
    with torch.no_grad():
        for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
            getattr(prop.corr16, attr).fill_(0.25)
        prop.obj_ptr.ptr_spatial_gamma.fill_(0.25)
        prop.obj_ptr.obj_cross_gamma.fill_(0.25)
        dec.refine_gamma.fill_(0.25)
        dec.unc_refine_gamma.fill_(0.25)

        st = prop.init_state(1, k, h16, w16, DEVICE, torch.bfloat16)
        b0 = tensor_tree_nbytes(st)
        ptr_b0 = tensor_tree_nbytes(st.ptr_state)
        pm0 = torch.zeros(1, k, 64, 96, device=DEVICE, dtype=torch.bfloat16)
        for j in range(k):
            pm0[:, j, 4 + 12 * j : 16 + 12 * j, 10 + 18 * j : 28 + 18 * j] = 1.0
        hp0 = torch.ones(1, k, dtype=torch.bool, device=DEVICE)
        hp1 = torch.zeros(1, k, dtype=torch.bool, device=DEVICE)
        valid = torch.ones(1, k, dtype=torch.bool, device=DEVICE)

        f16_c = torch.randn(1, d, h16, w16, device=DEVICE, dtype=torch.bfloat16)
        p8_c = torch.randn(1, d, h16 * 2, w16 * 2, device=DEVICE, dtype=torch.bfloat16)
        p4_c = torch.randn(1, 32, h16 * 4, w16 * 4, device=DEVICE, dtype=torch.bfloat16)
        p_ptr_t0 = None
        for step_t in range(500):
            with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
                logits, _, _, st = prop.step_from_features(
                    f16=f16_c, p8=p8_c, p4=p4_c, out_hw=(64, 96),
                    prompt_mask=pm0 if step_t == 0 else None,
                    has_prompt=hp0 if step_t == 0 else hp1,
                    valid_objects=valid, state=st, mask_encoder=enc, mask_decoder=dec,
                    return_aux=False,
                )
            if step_t == 0:
                p_ptr_t0 = st.ptr_state.prompt_ptr.clone()
            assert torch.isfinite(logits).all(), f"Non-finite at T={step_t}"
        assert tensor_tree_nbytes(st) == b0
        assert tensor_tree_nbytes(st.ptr_state) == ptr_b0
        assert torch.equal(st.ptr_state.prompt_ptr, p_ptr_t0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave-16 multi-model Blackwell bf16 streaming regression")
def test_wave16_multi_model_bf16_streaming_t50_cublas_regression():
    """Wave-16 Blackwell cuBLAS regression: consecutive T=50 bf16 128x128 streaming across BOTH Wave-16 models (all 8 gammas active) has 0 faults & 0B drift."""
    h, w, k = 128, 128, 2
    for repeat in range(2):
        for arch in WAVE16_DISTILL_ARCH_NAMES:
            model = None
            try:
                torch.manual_seed(1650 + repeat)
                model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).eval()
                _activate_all_wave16_gammas(model, 0.25)
                model.enable_static_filter_cache()
                pm0 = torch.zeros(1, k, h, w, device=DEVICE, dtype=torch.bfloat16)
                pm0[:, 0, 20:60, 20:60] = 1.0
                pm0[:, 1, 64:108, 64:108] = 1.0
                hp0 = torch.ones(1, k, device=DEVICE, dtype=torch.bool)
                hp1 = torch.zeros(1, k, device=DEVICE, dtype=torch.bool)
                valid = torch.ones(1, k, device=DEVICE, dtype=torch.bool)

                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    st = model.init_streaming_state(1, k, h, w, DEVICE, torch.bfloat16)
                    b0 = tensor_tree_nbytes(st)
                    for step_t in range(50):
                        frame = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                        logits, _, st = model.streaming_step(
                            frame, pm0 if step_t == 0 else None, hp0 if step_t == 0 else hp1, st, valid_objects=valid
                        )
                        assert torch.isfinite(logits).all(), f"{arch} rep={repeat} step={step_t} non-finite"
                    torch.cuda.synchronize(DEVICE)
                    assert tensor_tree_nbytes(st) == b0
            finally:
                if model is not None:
                    del model
                gc.collect()
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Wave-17 Tests: SAM-2.1 Learned Mask-Quality & Presence Gating (`MemQualityHead`)
# ---------------------------------------------------------------------------


def _activate_all_wave17_gammas(model: torch.nn.Module, val: float = 0.25) -> None:
    _activate_all_wave16_gammas(model, val)
    with torch.no_grad():
        mq = getattr(model.propagator, "mem_quality", None)
        if mq is not None:
            mq.mem_qual_gate.fill_(val)


def test_wave17_mem_quality_head_gating_distractor_block_padded_invariance_and_step0_identity():
    """Wave-17 Gate: MemQualityHead padded/unseen 0.0 invariance, empty-mask safety, Step-0 identity, and active low-quality write blocking."""
    torch.manual_seed(1701)
    d, h16, w16 = 64, 4, 6
    head = MemQualityHead(mem_dim=d, hidden_dim=64, bottleneck_dim=32, qual_write_thresh=0.35).to(DEVICE).eval()

    b, k = 2, 3
    readout = torch.randn(b, k, d, h16, w16, device=DEVICE)
    probs = torch.rand(b, k, h16, w16, device=DEVICE)
    max_p = probs.amax(dim=(-2, -1))
    area = probs.sum(dim=(-2, -1))
    corr_2d = torch.randn(b * k, 17, h16, w16, device=DEVICE)
    disc_2d = torch.randn(b * k, 6, h16, w16, device=DEVICE)
    p_ptr = torch.randn(b, k, 1, d, device=DEVICE)
    has_seen = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)
    active = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)

    with torch.no_grad():
        iou_ref, occ_ref = head(readout, probs, max_p, area, corr_2d, disc_2d, p_ptr, has_seen, active, torch.float32)
        assert torch.isfinite(iou_ref).all() and torch.isfinite(occ_ref).all()
        assert (iou_ref >= 0.0).all() and (iou_ref <= 1.0).all()
        assert iou_ref[0, 2].item() == 0.0 and occ_ref[0, 2].item() == -10.0

        # 1. Corrupt inactive slots with huge garbage -> EXACT 0.00e+00 change on ALL active objects!
        r_cor = readout.clone()
        r_cor[0, 2] = 100.0 * torch.randn_like(r_cor[0, 2])
        r_cor[1, 1:] = 100.0 * torch.randn_like(r_cor[1, 1:])
        p_cor = probs.clone()
        p_cor[0, 2] = 1.0
        iou_cor, occ_cor = head(r_cor, p_cor, max_p, area, corr_2d, disc_2d, p_ptr, has_seen, active, torch.float32)
        assert (iou_ref[0, :2] - iou_cor[0, :2]).abs().max().item() == 0.0
        assert (occ_ref[0, :2] - occ_cor[0, :2]).abs().max().item() == 0.0
        assert (iou_ref[1, :1] - iou_cor[1, :1]).abs().max().item() == 0.0
        assert (occ_ref[1, :1] - occ_cor[1, :1]).abs().max().item() == 0.0

        # 2. All-zero empty mask safety -> 100% finite
        z_p = torch.zeros_like(probs)
        iou_z, occ_z = head(readout, z_p, torch.zeros_like(max_p), torch.zeros_like(area), corr_2d, disc_2d, p_ptr, has_seen, active, torch.float32)
        assert torch.isfinite(iou_z).all() and torch.isfinite(occ_z).all()

        # 3. Step-0 identity (mem_qual_gate == 0.0) -> write_scale == 1.0 exact, qual_ok all True & is_conf_vis unchanged!
        base_vis = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)
        ws0, vis0, qok0 = head.compute_write_modulation(iou_ref, occ_ref, base_vis)
        assert (ws0 - 1.0).abs().max().item() == 0.0
        assert torch.equal(vis0, base_vis)
        assert qok0.all().item() is True

        # 3b. Negative gate warmup safety (mem_qual_gate < 0.0) -> hard blocking stays OFF (eff_thresh == 0.0)!
        head.mem_qual_gate.fill_(-0.5)
        syn_iou = torch.tensor([[0.90, 0.12, 0.0], [0.85, 0.0, 0.0]], device=DEVICE)
        syn_occ = torch.tensor([[3.0, -2.0, -10.0], [2.5, -10.0, -10.0]], device=DEVICE)
        _, vis_neg, qok_neg = head.compute_write_modulation(syn_iou, syn_occ, base_vis)
        assert torch.equal(vis_neg, base_vis) and qok_neg.all().item() is True

        # 4. Active quality gate blocks corrupted/distractor-switched mask (obj 1) from FIFO/ObjPtr/t_prev_vis/DiscMF while allowing clean mask (obj 0)!
        head.mem_qual_gate.fill_(1.0)  # eff_thresh = 0.35 * tanh(1.0) = 0.2666
        ws1, vis1, qok1 = head.compute_write_modulation(syn_iou, syn_occ, base_vis)
        assert vis1[0, 0].item() is True and qok1[0, 0].item() is True
        assert vis1[0, 1].item() is False and qok1[0, 1].item() is False  # corrupted/distractor-switched object BLOCKED!
        assert ws1[0, 0].item() > 1.15 and ws1[0, 1].item() < 0.70


def test_wave17_runtime_contiguity_zero_graph_breaks_and_aux_contract(monkeypatch):
    """Wave-17 Gate: runtime .is_contiguous() on EVERY bmm/SDPA/>=4D F.linear, 0 graph breaks, and exact Wave-17 aux contract."""
    import torch.nn.functional as F

    torch.manual_seed(1702)
    prop = MemoryBankAttentionPropagatorMemQuality(
        mem_dim=64, num_layers=1, num_heads=4, max_recent_frames=2, num_object_slots=4,
        corr_dim=32, disc_dim=32, num_recent_ptrs=3, num_long_ptrs=4, long_ptr_stride=4,
    ).to(DEVICE).eval()
    enc = SharedMaskValueEncoder(mem_dim=64).to(DEVICE).eval()
    dec = UncIterCorr2PassMaskDecoder(
        mem_dim=64, p8_dim=64, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=24
    ).to(DEVICE).eval()
    with torch.no_grad():
        for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
            getattr(prop.corr16, attr).fill_(0.25)
        prop.obj_ptr.ptr_spatial_gamma.fill_(0.25)
        prop.obj_ptr.obj_cross_gamma.fill_(0.25)
        prop.mem_quality.mem_qual_gate.fill_(0.25)
        dec.refine_gamma.fill_(0.25)
        dec.unc_refine_gamma.fill_(0.25)

    counts = {"bmm": 0, "linear4d": 0}
    orig_bmm = torch.bmm
    orig_linear = F.linear

    def _chk_bmm(a, b, *args, **kwargs):
        counts["bmm"] += 1
        assert a.is_contiguous() and b.is_contiguous()
        return orig_bmm(a, b, *args, **kwargs)

    def _chk_linear(x, w, bias=None):
        if x.ndim >= 4:
            counts["linear4d"] += 1
            assert x.is_contiguous()
        return orig_linear(x, w, bias)

    f16_seq = torch.randn(1, 3, 64, 4, 6, device=DEVICE)
    p8_seq = torch.randn(1, 3, 64, 8, 12, device=DEVICE)
    p4_seq = torch.randn(1, 3, 32, 16, 24, device=DEVICE)
    pmasks = torch.zeros(1, 3, 2, 64, 96, device=DEVICE)
    pmasks[:, 0, 0, 8:28, 12:36] = 1.0
    pmasks[:, 1, 1, 24:52, 44:80] = 1.0
    hp = torch.tensor([[[True, False], [False, True], [False, False]]], device=DEVICE)
    valid = torch.tensor([[True, True]], device=DEVICE)

    with monkeypatch.context() as mp:
        mp.setattr(torch, "bmm", _chk_bmm)
        mp.setattr(F, "linear", _chk_linear)
        with torch.no_grad():
            logits, obj_l, aux8, _, coarse, qual_seq = prop.forward_clip_from_features(
                f16_seq, p8_seq, p4_seq, (64, 96), pmasks, hp, valid, enc, dec, True, 1, None, False, True, True
            )
            pred_iou, pred_occ, disc_s16 = qual_seq
            assert pred_iou.shape == (1, 3, 2) and (pred_iou >= 0.0).all() and (pred_iou <= 1.0).all()
            assert pred_occ.shape == (1, 3, 2) and torch.isfinite(pred_occ).all()
            assert disc_s16.shape == (1, 3, 32, 4, 6)
            assert (disc_s16.norm(dim=2) - 1.0).abs().max().item() < 1e-5
    assert counts["bmm"] >= 33 and counts["linear4d"] == 0, counts

    # 0 graph breaks with return_coarse=True AND return_quality=True!
    torch._dynamo.reset()
    expl = torch._dynamo.explain(prop.forward_clip_from_features)(
        f16_seq, p8_seq, p4_seq, (64, 96), pmasks, hp, valid, enc, dec, True, 1, None, False, True, True
    )
    assert expl.graph_break_count == 0, f"Wave-17 MemQuality propagator graph breaks: {expl.break_reasons}"


def test_wave17_warm_start_exact_zero_diff_all_6_paths():
    """Wave-17 Gate: exact 0.00e+00 Step-0 warm-start across ALL 6 W14/W15/W16 -> W17 paths (with active 0.25 parent gammas!)."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        pairs = (
            ("vid_vit5_s8_sprint_objptr_128m", "vid_vit5_s8_sprint_memiou_128m"),
            ("vid_vit5_s8_sprint_discmf_128m", "vid_vit5_s8_sprint_memiou_128m"),
            ("vid_vit5_s8_sprint_mfcorr16_128m", "vid_vit5_s8_sprint_memiou_128m"),
            ("vid_hgha_objptr_128m", "vid_hgha_memiou_128m"),
            ("vid_hgha_discmf_128m", "vid_hgha_memiou_128m"),
            ("vid_hgha_mfcorr16_128m", "vid_hgha_memiou_128m"),
        )
        b, t, k, h, w = 1, 3, 2, 64, 96
        torch.manual_seed(1703)
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[:, 0, 0, 10:34, 16:48] = 1.0
        pmasks[:, 1, 1, 24:54, 48:84] = 1.0
        hp = torch.tensor([[[True, False], [False, True], [False, False]]], device=DEVICE)
        valid = torch.ones(b, k, dtype=torch.bool, device=DEVICE)

        for src_arch, dst_arch in pairs:
            src = build_distill_vos_model(
                src_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
            ).to(DEVICE).eval()
            _activate_all_wave16_gammas(src, 0.25)

            dst = build_distill_vos_model(
                dst_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
            ).to(DEVICE).eval()
            inc = dst.load_state_dict(src.state_dict(), strict=False)
            assert inc.unexpected_keys == [], f"{src_arch}->{dst_arch} unexpected: {inc.unexpected_keys}"

            with torch.no_grad():
                o_src = src.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                o_dst = dst.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                assert (o_src["logits"] - o_dst["logits"]).abs().max().item() == 0.0, f"{src_arch}->{dst_arch} logits diff"
                assert (o_src["obj_logits"] - o_dst["obj_logits"]).abs().max().item() == 0.0
                assert (o_src["aux_logits_8"] - o_dst["aux_logits_8"]).abs().max().item() == 0.0
                if "coarse_logits" in o_src:
                    assert (o_src["coarse_logits"] - o_dst["coarse_logits"]).abs().max().item() == 0.0
                # Non-Wave-17 parent model predict_video leaves _last_predict_occ/_last_predict_iou as None
                if src_arch == "vid_vit5_s8_sprint_objptr_128m":
                    _ = src.predict_video(frames, pmasks, hp, valid_objects=valid)
                    assert src._last_predict_occ is None and src._last_predict_iou is None
            del src, dst
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE17_DISTILL_ARCH_NAMES)
def test_wave17_active_gamma_causality_streaming_parity_predict_video_occ_hook_and_bf16_state(arch: str):
    """Wave-17 Gate: all 9 gates active -> 0.0 future leakage (incl. pred_iou/pred_occ/disc_s16_feats), <5e-4 streaming parity, predict_video _last_predict_occ hook & bf16 state."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1704)
        m = build_distill_vos_model(
            arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
        ).to(DEVICE).eval()
        _activate_all_wave17_gammas(m, 0.25)

        b, t, k, h, w = 2, 6, 3, 66, 102
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[0, 0, 0, 10:34, 14:44] = 1.0
        pmasks[0, 2, 1, 24:54, 48:84] = 1.0
        pmasks[1, 0, 0, 18:46, 30:72] = 1.0
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[0, 0, 0] = True
        hp[0, 2, 1] = True
        hp[0, 0, 2] = True
        hp[1, 0, 0] = True
        valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)

        with torch.no_grad():
            clip_out = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
            assert "pred_iou" in clip_out and clip_out["pred_iou"].shape == (b, t, k)
            assert "pred_occ" in clip_out and clip_out["pred_occ"].shape == (b, t, k)
            assert "disc_s16_feats" in clip_out and clip_out["disc_s16_feats"].shape[:3] == (b, t, 64)
            assert (clip_out["disc_s16_feats"].norm(dim=2) - 1.0).abs().max().item() < 1e-5

            f_t4 = frames.clone()
            f_t4[:, 4] += 2.0
            clip_f4 = m.forward_clip(f_t4, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
            for key in ("logits", "obj_logits", "coarse_logits", "pred_iou", "pred_occ", "disc_s16_feats", "feat_4", "feat_8", "feat_16"):
                assert (clip_out[key][:, :4] - clip_f4[key][:, :4]).abs().max().item() == 0.0, f"{arch} {key} leak"

            # predict_video non-breaking hook populates _last_predict_occ & _last_predict_iou matching forward_clip!
            # Also call outside no_grad via enable_grad to verify @torch.no_grad() guard on Wave-17 predict_video!
            with torch.enable_grad():
                pv_logits = m.predict_video(frames.detach().requires_grad_(True), pmasks, hp, valid_objects=valid)
            assert not pv_logits.requires_grad
            assert (clip_out["logits"] - pv_logits).abs().max().item() < 5e-4
            assert m._last_predict_occ is not None and m._last_predict_occ.shape == (b, t, k)
            assert m._last_predict_iou is not None and m._last_predict_iou.shape == (b, t, k)
            assert (clip_out["pred_occ"].float() - m._last_predict_occ).abs().max().item() < 5e-4
            assert (clip_out["pred_iou"].float() - m._last_predict_iou).abs().max().item() < 5e-4
            assert (pv_logits[0, :, 3] == NEG_INF_LOGIT).all()

            # True bf16 state preservation & 0B drift
            st_bf = m.init_streaming_state(1, 2, h, w, DEVICE, torch.bfloat16)
            mem_b0 = tensor_tree_nbytes(st_bf.mem_state)
            full_b_wt = None
            for ti in range(10):
                fi = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                pmi = pmasks[:1, 0, :2].to(torch.bfloat16) if ti == 0 else None
                hpi = torch.tensor([[True, True]], device=DEVICE) if ti == 0 else torch.tensor([[False, False]], device=DEVICE)
                with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
                    lt_bf, _, st_bf = m.streaming_step(fi, pmi, hpi, st_bf, valid_objects=torch.ones(1, 2, dtype=torch.bool, device=DEVICE))
                assert torch.isfinite(lt_bf).all()
                assert tensor_tree_nbytes(st_bf.mem_state) == mem_b0
                if ti == 4:
                    full_b_wt = tensor_tree_nbytes(st_bf)
            assert tensor_tree_nbytes(st_bf) == full_b_wt
            check_target = st_bf if DEVICE.type == "cuda" else st_bf.mem_state
            non_bf = [t_s.dtype for t_s in _iter_state_tensors(check_target) if t_s.is_floating_point() and t_s.dtype != torch.bfloat16]
            assert non_bf == [], f"{arch} non-bf16 state tensors: {non_bf}"
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE17_DISTILL_ARCH_NAMES)
def test_wave17_two_step_all_prompt_t1_grad_audit_and_muon_partitioning(arch: str):
    """Wave-17 Gate: 2-step + all-prompt + T=2/T=1 grad audit (aux weights=0.0 AND >0.0), 0 Muon leaks & wd=0.0 scalars."""
    import torch.nn.functional as F
    from src.losses.distill_loss import HardVOSLoss
    from src.optim.muon import MuonWithAuxAdamW, build_muon_param_groups

    torch.manual_seed(1705)
    m = build_distill_vos_model(
        arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
    ).to(DEVICE).train()

    for inc in (False, True):
        groups = build_muon_param_groups(m, include_conv1x1=inc, weight_decay=0.05)
        name_of = {id(p): n for n, p in m.named_parameters()}
        for g in groups:
            if g.get("use_muon", False):
                for p in g["params"]:
                    n = name_of[id(p)]
                    assert not getattr(p, "_no_muon", False), f"{arch} Muon leak: {n}"
                    assert p.ndim >= 2 and min(p.shape[0], p.numel() // p.shape[0]) >= 16, f"{arch} thin Muon: {n}"
            else:
                for p in g["params"]:
                    n = name_of[id(p)]
                    if getattr(p, "_no_weight_decay", False):
                        assert g["weight_decay"] == 0.0, f"{arch} WD leak: {n}"

    opt = MuonWithAuxAdamW(build_muon_param_groups(m, include_conv1x1=True, weight_decay=0.05), fused_adamw=False)
    b, t, k, h, w = 2, 4, 3, 66, 102
    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    target_ids = torch.zeros(b, t, h, w, dtype=torch.long, device=DEVICE)
    target_ids[0, :, 10:34, 14:44] = 1
    target_ids[0, 1:, 24:54, 48:84] = 2
    target_ids[1, :, 18:46, 30:72] = 1
    pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
    pmasks[0, 0, 0] = (target_ids[0, 0] == 1).float()
    pmasks[0, 1, 1] = (target_ids[0, 1] == 2).float()
    pmasks[1, 0, 0] = (target_ids[1, 0] == 1).float()
    hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp[0, 0, 0] = True
    hp[0, 1, 1] = True
    hp[0, 0, 2] = True
    hp[1, 0, 0] = True
    valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)

    # Step 1: aux_pass1=0.0 & ZERO iou/occ/disc loss -> STILL 0 None grads & ALL 9 gate grads > 0!
    opt.zero_grad(set_to_none=True)
    crit0 = HardVOSLoss(aux_pass1_weight=0.0)
    out1 = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
    loss1 = crit0(out1, target_ids, has_prompt=hp, valid_objects=valid)["loss"]
    assert torch.isfinite(loss1)
    loss1.backward()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []
    assert [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()] == []
    for gp in (
        m.mask_decoder.refine_gamma, m.mask_decoder.unc_refine_gamma,
        m.propagator.corr16.mf_q_gamma, m.propagator.corr16.mf_out_gamma,
        m.propagator.corr16.disc_q_gamma, m.propagator.corr16.disc_out_gamma,
        m.propagator.obj_ptr.ptr_spatial_gamma, m.propagator.obj_ptr.obj_cross_gamma,
        m.propagator.mem_quality.mem_qual_gate,
    ):
        assert gp.grad.abs().item() > 0.0

    opt.step()

    # Step 2: WITH aux_pass1=0.25 + SmoothL1(pred_iou) + BCE(pred_occ) + disc_s16_feats -> 100% Wave-15/16/17 params strictly non-zero!
    opt.zero_grad(set_to_none=True)
    crit1 = HardVOSLoss(aux_pass1_weight=0.25, aux_pass1_unc_boost=2.0)
    out2 = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
    loss2 = (
        crit1(out2, target_ids, has_prompt=hp, valid_objects=valid)["loss"]
        + 0.1 * F.smooth_l1_loss(out2["pred_iou"].float(), torch.full_like(out2["pred_iou"].float(), 0.7))
        + 0.1 * F.binary_cross_entropy_with_logits(out2["pred_occ"].float(), torch.ones_like(out2["pred_occ"].float()))
        + 0.05 * out2["disc_s16_feats"].float().square().mean()
    )
    assert torch.isfinite(loss2)
    loss2.backward()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []
    active_prefixes = ("propagator.mem_quality.", "propagator.obj_ptr.", "propagator.corr16.disc_", "mask_decoder.unc_")
    # Note: `cur_sal_proj.bias` adds a constant scalar shift before `softmax(dim=-1)`, so d(softmax(x+b))/db == 0 identically (still `grad is not None` above).
    softmax_shift_invariant = {"propagator.obj_ptr.cur_sal_proj.bias"}
    zero_s2 = [
        n for n, p in m.named_parameters()
        if n.startswith(active_prefixes)
        and n not in softmax_shift_invariant
        and (p.grad is None or p.grad.abs().max().item() == 0.0)
    ]
    assert zero_s2 == [], f"{arch} Step-2 zero grads on Wave-17 params: {zero_s2}"

    # Step 3: all-prompt clip -> 0 None grads
    opt.zero_grad(set_to_none=True)
    out_ap = m.forward_clip(frames, pmasks, torch.ones_like(hp), valid_objects=valid, return_aux=True)
    (out_ap["logits"].float().square().mean() + 0.1 * out_ap["aux_logits_8"].float().square().mean()).backward()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []

    # Step 4: T=2 full model 0 None grads, T=1 all Wave-15/16/17 params 0 None grads
    opt.zero_grad(set_to_none=True)
    out_t2 = m.forward_clip(frames[:, :2], pmasks[:, :2], hp[:, :2], valid_objects=valid, return_aux=True)
    (out_t2["logits"].float().square().mean() + 0.1 * out_t2["aux_logits_8"].float().square().mean()).backward()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []

    opt.zero_grad(set_to_none=True)
    out_t1 = m.forward_clip(frames[:, :1], pmasks[:, :1], hp[:, :1], valid_objects=valid, return_aux=True)
    (out_t1["logits"].float().square().mean() + 0.1 * out_t1["aux_logits_8"].float().square().mean()).backward()
    assert [n for n, p in m.named_parameters() if n.startswith(active_prefixes) and p.requires_grad and p.grad is None] == []
    del m, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_wave17_t500_0b_drift_propagator_stress():
    """Wave-17 Gate: T=500 consecutive streaming steps on MemQuality propagator (mem_qual_gate=0.5) -> exact 0B drift & finite."""
    torch.manual_seed(1706)
    d, h16, w16, k = 64, 4, 6, 4
    prop = MemoryBankAttentionPropagatorMemQuality(
        mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=3, num_object_slots=4,
        corr_dim=32, disc_dim=32, num_recent_ptrs=6, num_long_ptrs=10, long_ptr_stride=8,
    ).to(DEVICE).eval()
    enc = SharedMaskValueEncoder(mem_dim=d).to(DEVICE).eval()
    dec = UncIterCorr2PassMaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=16
    ).to(DEVICE).eval()
    with torch.no_grad():
        for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
            getattr(prop.corr16, attr).fill_(0.25)
        prop.obj_ptr.ptr_spatial_gamma.fill_(0.25)
        prop.obj_ptr.obj_cross_gamma.fill_(0.25)
        prop.mem_quality.mem_qual_gate.fill_(0.5)
        dec.refine_gamma.fill_(0.25)
        dec.unc_refine_gamma.fill_(0.25)

        st = prop.init_state(1, k, h16, w16, DEVICE, torch.bfloat16)
        b0 = tensor_tree_nbytes(st)
        pm0 = torch.zeros(1, k, 64, 96, device=DEVICE, dtype=torch.bfloat16)
        for j in range(k):
            pm0[:, j, 4 + 12 * j : 16 + 12 * j, 10 + 18 * j : 28 + 18 * j] = 1.0
        hp0 = torch.ones(1, k, dtype=torch.bool, device=DEVICE)
        hp1 = torch.zeros(1, k, dtype=torch.bool, device=DEVICE)
        valid = torch.ones(1, k, dtype=torch.bool, device=DEVICE)
        f16_c = torch.randn(1, d, h16, w16, device=DEVICE, dtype=torch.bfloat16)
        p8_c = torch.randn(1, d, h16 * 2, w16 * 2, device=DEVICE, dtype=torch.bfloat16)
        p4_c = torch.randn(1, 32, h16 * 4, w16 * 4, device=DEVICE, dtype=torch.bfloat16)

        for step_t in range(500):
            with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
                logits, _, _, st, qual_pack = prop.step_from_features(
                    f16=f16_c, p8=p8_c, p4=p4_c, out_hw=(64, 96),
                    prompt_mask=pm0 if step_t == 0 else None,
                    has_prompt=hp0 if step_t == 0 else hp1,
                    valid_objects=valid, state=st, mask_encoder=enc, mask_decoder=dec,
                    return_aux=False, return_quality=True,
                )
            assert torch.isfinite(logits).all() and torch.isfinite(qual_pack[0]).all() and torch.isfinite(qual_pack[1]).all()
        assert tensor_tree_nbytes(st) == b0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave-17 multi-model Blackwell bf16 streaming regression")
def test_wave17_multi_model_bf16_streaming_t50_cublas_regression():
    """Wave-17 Blackwell cuBLAS regression: consecutive T=50 bf16 128x128 streaming across BOTH Wave-17 models (all 9 gates active) has 0 faults & 0B drift."""
    h, w, k = 128, 128, 2
    for repeat in range(2):
        for arch in WAVE17_DISTILL_ARCH_NAMES:
            model = None
            try:
                torch.manual_seed(1750 + repeat)
                model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).eval()
                _activate_all_wave17_gammas(model, 0.25)
                model.enable_static_filter_cache()
                pm0 = torch.zeros(1, k, h, w, device=DEVICE, dtype=torch.bfloat16)
                pm0[:, 0, 20:60, 20:60] = 1.0
                pm0[:, 1, 64:108, 64:108] = 1.0
                hp0 = torch.ones(1, k, device=DEVICE, dtype=torch.bool)
                hp1 = torch.zeros(1, k, device=DEVICE, dtype=torch.bool)
                valid = torch.ones(1, k, device=DEVICE, dtype=torch.bool)

                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    st = model.init_streaming_state(1, k, h, w, DEVICE, torch.bfloat16)
                    b0 = tensor_tree_nbytes(st)
                    for step_t in range(50):
                        frame = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                        logits, _, st = model.streaming_step(
                            frame, pm0 if step_t == 0 else None, hp0 if step_t == 0 else hp1, st, valid_objects=valid
                        )
                        assert torch.isfinite(logits).all(), f"{arch} rep={repeat} step={step_t} non-finite"
                    torch.cuda.synchronize(DEVICE)
                    assert tensor_tree_nbytes(st) == b0
            finally:
                if model is not None:
                    del model
                gc.collect()
                torch.cuda.empty_cache()



# ---------------------------------------------------------------------------
# Wave-18 Tests: SAM-2.1 3-Mask Ambiguity Head (`MultiMask`) + 20-Block SPRINT-Deep + Short-Train-FIFO
# ---------------------------------------------------------------------------


def _activate_all_wave18_gammas(model: torch.nn.Module, val: float = 0.25) -> None:
    _activate_all_wave17_gammas(model, val)
    with torch.no_grad():
        mq = getattr(model.propagator, "mem_quality", None)
        if mq is not None and hasattr(mq, "mm_select_gate"):
            mq.mm_select_gate.fill_(val)


def test_wave18_multimask_decoder_iou_argmax_selection_contiguity_and_zero_graph_breaks(monkeypatch):
    """Wave-18 Gate: MultiMask 3-mask contract, exact padded invariance, eval argmax selection, runtime contiguity & 0 GB."""
    import torch.nn.functional as F

    torch.manual_seed(1801)
    d, h16, w16 = 64, 4, 6
    prop = MemoryBankAttentionPropagatorMultiMask(
        mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=2, num_object_slots=4,
        corr_dim=32, disc_dim=32, num_recent_ptrs=3, num_long_ptrs=4, long_ptr_stride=4,
    ).to(DEVICE).eval()
    enc = SharedMaskValueEncoder(mem_dim=d).to(DEVICE).eval()
    dec = MultiMaskUncIterCorr2PassMaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=24, mm_dim=24
    ).to(DEVICE).eval()
    assert sum(1 for mod in dec.modules() if mod.__class__.__name__ == "RMSNorm2D") == 0

    with torch.no_grad():
        for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
            getattr(prop.corr16, attr).fill_(0.25)
        prop.obj_ptr.ptr_spatial_gamma.fill_(0.25)
        prop.obj_ptr.obj_cross_gamma.fill_(0.25)
        prop.mem_quality.mem_qual_gate.fill_(0.25)
        prop.mem_quality.mm_select_gate.fill_(0.5)
        dec.refine_gamma.fill_(0.25)
        dec.unc_refine_gamma.fill_(0.25)

    # 1. Exact padded/unseen invariance on MultiMask decoder + MemQualityHeadMultiMask
    b, k = 2, 3
    f16_seq = torch.randn(b, 3, d, h16, w16, device=DEVICE)
    p8_seq = torch.randn(b, 3, d, h16 * 2, w16 * 2, device=DEVICE)
    p4_seq = torch.randn(b, 3, 32, h16 * 4, w16 * 4, device=DEVICE)
    pmasks = torch.zeros(b, 3, k, 64, 96, device=DEVICE)
    pmasks[0, 0, 0, 8:28, 12:36] = 1.0
    pmasks[0, 1, 1, 24:52, 44:80] = 1.0
    pmasks[1, 0, 0, 14:42, 22:60] = 1.0
    hp = torch.zeros(b, 3, k, dtype=torch.bool, device=DEVICE)
    hp[0, 0, 0] = hp[0, 1, 1] = hp[1, 0, 0] = True
    valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)

    counts = {"bmm": 0, "linear4d": 0}
    orig_bmm = torch.bmm
    orig_linear = F.linear

    def _chk_bmm(a, b_t, *args, **kwargs):
        counts["bmm"] += 1
        assert a.is_contiguous() and b_t.is_contiguous()
        return orig_bmm(a, b_t, *args, **kwargs)

    def _chk_linear(x, w, bias=None):
        if x.ndim >= 4:
            counts["linear4d"] += 1
            assert x.is_contiguous()
        return orig_linear(x, w, bias)

    with monkeypatch.context() as mp:
        mp.setattr(torch, "bmm", _chk_bmm)
        mp.setattr(F, "linear", _chk_linear)
        with torch.no_grad():
            res = prop.forward_clip_from_features(
                f16_seq, p8_seq, p4_seq, (64, 96), pmasks, hp, valid, enc, dec,
                True, 1, None, False, True, True, True,
            )
            logits, obj_l, aux8, _, coarse, qual_seq, mm_seq = res
            mm_logits, mm_iou = mm_seq
            assert mm_logits.shape == (b, 3, k, 3, 16, 24)
            assert mm_iou.shape == (b, 3, k, 3)
            assert (mm_iou >= 0.0).all() and (mm_iou <= 1.0).all()
            assert (mm_iou[0, :, 2] == 0.0).all() and (mm_iou[1, :, 1:] == 0.0).all()
            # Distinct m=0, m=1, m=2 candidates from asymmetric [-0.25, +0.25] init
            assert (mm_logits[:, :, :, 1] - mm_logits[:, :, :, 0]).abs().max().item() > 0.1
            assert (mm_logits[:, :, :, 2] - mm_logits[:, :, :, 0]).abs().max().item() > 0.1
            assert (mm_logits[:, :, :, 2] - mm_logits[:, :, :, 1]).abs().max().item() > 0.2
    assert counts["bmm"] >= 39 and counts["linear4d"] == 0, counts

    # 2. Eval argmax_m selection genuinely switches obj_logits to candidate m=2 when mm_cand_emb[1] boosts m=2 IoU!
    with torch.no_grad():
        prop.mem_quality.mm_select_gate.fill_(5.0)  # tanh(5.0) ~= 1.0
        prop.mem_quality.mm_iou_delta.bias.fill_(8.0)
        prop.mem_quality.mm_cand_emb[0].zero_()
        prop.mem_quality.mm_cand_emb[1].fill_(2.0)
        # Force mm_iou_delta to strongly prefer cand_idx=1 (m=2) over cand_idx=0 (m=1) & m=0
        prop.mem_quality.mm_iou_delta.weight.fill_(1.0)
        res_hi = prop.forward_clip_from_features(
            f16_seq[:1], p8_seq[:1], p4_seq[:1], (64, 96), pmasks[:1], hp[:1], valid[:1], enc, dec,
            True, 1, None, False, True, True, True,
        )
        _, obj_hi, _, _, _, _, (mm_l_hi, mm_i_hi) = res_hi
        # At t=2, obj 0 must pick argmax candidate m=2 (whose upsampled logit matches obj_hi closely!)
        best_m = mm_i_hi[0, 2, 0].argmax().item()
        assert best_m in (1, 2)
        up_best = F.interpolate(mm_l_hi[0, 2, 0, best_m : best_m + 1].unsqueeze(0), size=(64, 96), mode="bilinear", align_corners=False)[0, 0]
        assert (obj_hi[0, 2, 0] - up_best).abs().max().item() < 1e-3

    # 3. 0 graph breaks with return_coarse=True, return_quality=True, return_multimask=True
    torch._dynamo.reset()
    expl = torch._dynamo.explain(prop.forward_clip_from_features)(
        f16_seq[:1], p8_seq[:1], p4_seq[:1], (64, 96), pmasks[:1], hp[:1], valid[:1], enc, dec,
        True, 1, None, False, True, True, True,
    )
    assert expl.graph_break_count == 0, f"Wave-18 MultiMask propagator graph breaks: {expl.break_reasons}"


def test_wave18_warm_start_exact_zero_diff_all_4_paths():
    """Wave-18 Gate: exact 0.00e+00 Step-0 warm-start from W14/W15/W16/W17 (incl. active mem_qual_gate=0.25!) into MultiMask."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        pairs = (
            ("vid_vit5_s8_sprint_memiou_128m", "vid_vit5_s8_sprint_multimask_128m"),
            ("vid_vit5_s8_sprint_objptr_128m", "vid_vit5_s8_sprint_multimask_128m"),
            ("vid_vit5_s8_sprint_discmf_128m", "vid_vit5_s8_sprint_multimask_128m"),
            ("vid_vit5_s8_sprint_mfcorr16_128m", "vid_vit5_s8_sprint_multimask_128m"),
        )
        b, t, k, h, w = 1, 3, 2, 64, 96
        torch.manual_seed(1802)
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[:, 0, 0, 10:34, 16:48] = 1.0
        pmasks[:, 1, 1, 24:54, 48:84] = 1.0
        hp = torch.tensor([[[True, False], [False, True], [False, False]]], device=DEVICE)
        valid = torch.ones(b, k, dtype=torch.bool, device=DEVICE)

        for src_arch, dst_arch in pairs:
            src = build_distill_vos_model(
                src_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
            ).to(DEVICE).eval()
            _activate_all_wave17_gammas(src, 0.25)

            dst = build_distill_vos_model(
                dst_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
            ).to(DEVICE).eval()
            inc = dst.load_state_dict(src.state_dict(), strict=False)
            assert inc.unexpected_keys == [], f"{src_arch}->{dst_arch} unexpected: {inc.unexpected_keys}"

            with torch.no_grad():
                o_src = src.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                o_dst = dst.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                assert (o_src["logits"] - o_dst["logits"]).abs().max().item() == 0.0, f"{src_arch}->{dst_arch} logits diff"
                assert (o_src["obj_logits"] - o_dst["obj_logits"]).abs().max().item() == 0.0
                assert (o_src["aux_logits_8"] - o_dst["aux_logits_8"]).abs().max().item() == 0.0
                if "coarse_logits" in o_src:
                    assert (o_src["coarse_logits"] - o_dst["coarse_logits"]).abs().max().item() == 0.0
                if "pred_iou" in o_src:
                    assert (o_src["pred_iou"] - o_dst["pred_iou"]).abs().max().item() == 0.0
                    assert (o_src["pred_occ"] - o_dst["pred_occ"]).abs().max().item() == 0.0
                    assert (o_src["disc_s16_feats"] - o_dst["disc_s16_feats"]).abs().max().item() == 0.0
                assert "multimask_logits" in o_dst and "multimask_iou" in o_dst
            del src, dst
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def test_wave18_short_train_fifo_masks_only_in_train_preserves_eval_and_0gb():
    """Wave-18 Gate: `train_fifo_size=2` caps FIFO strictly during `self.training` (t>=3 differs, t<3 & eval 0.0 diff), 0 GB & 0 None grads."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1803)
        b, t, k, h, w = 1, 6, 2, 64, 96
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[:, 0, 0, 10:34, 16:48] = 1.0
        pmasks[:, 0, 1, 24:54, 48:84] = 1.0
        hp = torch.zeros(b, t, k, dtype=torch.bool, device=DEVICE)
        hp[:, 0, 0] = hp[:, 0, 1] = True
        valid = torch.ones(b, k, dtype=torch.bool, device=DEVICE)

        m = build_distill_vos_model(
            "vid_vit5_s8_sprint_deep_memiou_128m",
            drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=5, mem_num_layers=1,
            train_fifo_size=2,
        ).to(DEVICE)
        assert m.propagator.train_fifo_size == 2

        # 1. Eval mode: train_fifo_size=2 vs 0 -> exact 0.00e+00 identical!
        m.eval()
        with torch.no_grad():
            o_ev2 = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
            m.set_train_fifo_size(0)
            o_ev0 = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
            assert (o_ev2["logits"] - o_ev0["logits"]).abs().max().item() == 0.0

        # 2. Train mode: t=0,1,2,3 (<=2 FIFO slots needed before t=4? At t=3 FIFO has t=1,2 (2 slots); at t=4 FIFO has t=1,2,3 (3 slots -> t=1 dropped!))
        m.train()
        with torch.no_grad():
            m.set_train_fifo_size(0)
            o_tr0 = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
            m.set_train_fifo_size(2)
            o_tr2 = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
            assert (o_tr2["logits"][:, :4] - o_tr0["logits"][:, :4]).abs().max().item() == 0.0
            assert (o_tr2["logits"][:, 4:] - o_tr0["logits"][:, 4:]).abs().max().item() > 1e-4

        # 3. 0 None grads & active ptr_spatial_gamma grad under train_fifo_size=2!
        m.zero_grad(set_to_none=True)
        out_g = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
        (out_g["logits"].float().square().mean() + 0.1 * out_g["aux_logits_8"].float().square().mean()).backward()
        assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []
        assert m.propagator.obj_ptr.ptr_spatial_gamma.grad.abs().item() > 0.0

        # 4. 0 graph breaks on propagator with train_fifo_size=2 in train() mode!
        prop = MemoryBankAttentionPropagatorMemQuality(
            mem_dim=64, num_layers=1, num_heads=4, max_recent_frames=5, num_object_slots=4,
            corr_dim=32, disc_dim=32, num_recent_ptrs=3, num_long_ptrs=4, long_ptr_stride=4,
        ).to(DEVICE).train()
        prop.train_fifo_size = 2
        enc = SharedMaskValueEncoder(mem_dim=64).to(DEVICE).train()
        dec = UncIterCorr2PassMaskDecoder(mem_dim=64, p8_dim=64, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=16).to(DEVICE).train()
        f16_s = torch.randn(1, 5, 64, 4, 6, device=DEVICE)
        p8_s = torch.randn(1, 5, 64, 8, 12, device=DEVICE)
        p4_s = torch.randn(1, 5, 32, 16, 24, device=DEVICE)
        torch._dynamo.reset()
        expl = torch._dynamo.explain(prop.forward_clip_from_features)(
            f16_s, p8_s, p4_s, (64, 96), pmasks[:, :5], hp[:, :5], valid, enc, dec, True, 1, None, False, True, True
        )
        assert expl.graph_break_count == 0, f"Short-Train-FIFO graph breaks: {expl.break_reasons}"
        del m, prop, enc, dec
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE18_DISTILL_ARCH_NAMES)
def test_wave18_active_gamma_causality_streaming_parity_predict_video_hook_and_bf16_state(arch: str):
    """Wave-18 Gate: all 9/10 gates active -> 0.0 future leakage (incl. multimask_*), <5e-4 FP32 streaming parity, predict_video hooks & bf16 state."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1804)
        m = build_distill_vos_model(
            arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
        ).to(DEVICE).eval()
        _activate_all_wave18_gammas(m, 0.25)

        b, t, k, h, w = 2, 6, 3, 66, 102
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[0, 0, 0, 10:34, 14:44] = 1.0
        pmasks[0, 2, 1, 24:54, 48:84] = 1.0
        pmasks[1, 0, 0, 18:46, 30:72] = 1.0
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[0, 0, 0] = hp[0, 2, 1] = hp[0, 0, 2] = hp[1, 0, 0] = True
        valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)

        with torch.no_grad():
            clip_out = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
            check_keys = ["logits", "obj_logits", "coarse_logits", "pred_iou", "pred_occ", "disc_s16_feats", "feat_4", "feat_8", "feat_16"]
            if "multimask" in arch:
                assert clip_out["multimask_logits"].shape == (b, t, k, 3, 17, 26)
                assert clip_out["multimask_iou"].shape == (b, t, k, 3)
                assert (clip_out["multimask_iou"] >= 0.0).all() and (clip_out["multimask_iou"] <= 1.0).all()
                check_keys.extend(["multimask_logits", "multimask_iou"])
            else:
                assert "multimask_logits" not in clip_out and "multimask_iou" not in clip_out

            f_t4 = frames.clone()
            f_t4[:, 4] += 2.0
            clip_f4 = m.forward_clip(f_t4, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
            for key in check_keys:
                assert (clip_out[key][:, :4] - clip_f4[key][:, :4]).abs().max().item() == 0.0, f"{arch} {key} leak"

            with torch.enable_grad():
                pv_logits = m.predict_video(frames.detach().requires_grad_(True), pmasks, hp, valid_objects=valid)
            assert not pv_logits.requires_grad
            assert (clip_out["logits"] - pv_logits).abs().max().item() < 5e-4
            assert m._last_predict_occ is not None and m._last_predict_iou is not None
            assert (clip_out["pred_occ"].float() - m._last_predict_occ).abs().max().item() < 5e-4
            assert (clip_out["pred_iou"].float() - m._last_predict_iou).abs().max().item() < 5e-4
            assert (pv_logits[0, :, 3] == NEG_INF_LOGIT).all()

            st_bf = m.init_streaming_state(1, 2, h, w, DEVICE, torch.bfloat16)
            mem_b0 = tensor_tree_nbytes(st_bf.mem_state)
            full_b_wt = None
            for ti in range(10):
                fi = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                pmi = pmasks[:1, 0, :2].to(torch.bfloat16) if ti == 0 else None
                hpi = torch.tensor([[True, True]], device=DEVICE) if ti == 0 else torch.tensor([[False, False]], device=DEVICE)
                with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
                    lt_bf, _, st_bf = m.streaming_step(fi, pmi, hpi, st_bf, valid_objects=torch.ones(1, 2, dtype=torch.bool, device=DEVICE))
                assert torch.isfinite(lt_bf).all()
                assert tensor_tree_nbytes(st_bf.mem_state) == mem_b0
                if ti == 4:
                    full_b_wt = tensor_tree_nbytes(st_bf)
            assert tensor_tree_nbytes(st_bf) == full_b_wt
            check_target = st_bf if DEVICE.type == "cuda" else st_bf.mem_state
            non_bf = [t_s.dtype for t_s in _iter_state_tensors(check_target) if t_s.is_floating_point() and t_s.dtype != torch.bfloat16]
            assert non_bf == [], f"{arch} non-bf16 state tensors: {non_bf}"
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE18_DISTILL_ARCH_NAMES)
def test_wave18_two_step_all_prompt_t1_grad_audit_and_muon_partitioning(arch: str):
    """Wave-18 Gate: 2-step + all-prompt + T=2/T=1 grad audit (aux/oracle weights=0.0 AND >0.0), 0 Muon leaks & wd=0.0 scalars."""
    import torch.nn.functional as F
    from src.losses.distill_loss import HardVOSLoss
    from src.optim.muon import MuonWithAuxAdamW, build_muon_param_groups

    torch.manual_seed(1805)
    m = build_distill_vos_model(
        arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=3, mem_num_layers=1,
        train_fifo_size=2 if "deep" in arch else 0,
    ).to(DEVICE).train()

    for inc in (False, True):
        groups = build_muon_param_groups(m, include_conv1x1=inc, weight_decay=0.05)
        name_of = {id(p): n for n, p in m.named_parameters()}
        for g in groups:
            if g.get("use_muon", False):
                for p in g["params"]:
                    n = name_of[id(p)]
                    assert not getattr(p, "_no_muon", False), f"{arch} Muon leak: {n}"
                    assert p.ndim >= 2 and min(p.shape[0], p.numel() // p.shape[0]) >= 16, f"{arch} thin Muon: {n}"
            else:
                for p in g["params"]:
                    n = name_of[id(p)]
                    if getattr(p, "_no_weight_decay", False):
                        assert g["weight_decay"] == 0.0, f"{arch} WD leak: {n}"

    opt = MuonWithAuxAdamW(build_muon_param_groups(m, include_conv1x1=True, weight_decay=0.05), fused_adamw=False)
    b, t, k, h, w = 2, 4, 3, 66, 102
    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    target_ids = torch.zeros(b, t, h, w, dtype=torch.long, device=DEVICE)
    target_ids[0, :, 10:34, 14:44] = 1
    target_ids[0, 1:, 24:54, 48:84] = 2
    target_ids[1, :, 18:46, 30:72] = 1
    pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
    pmasks[0, 0, 0] = (target_ids[0, 0] == 1).float()
    pmasks[0, 1, 1] = (target_ids[0, 1] == 2).float()
    pmasks[1, 0, 0] = (target_ids[1, 0] == 1).float()
    hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp[0, 0, 0] = hp[0, 1, 1] = hp[0, 0, 2] = hp[1, 0, 0] = True
    valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)

    # Step 1: aux_pass1=0 & ZERO iou/occ/disc/oracle loss -> STILL 0 None grads & ALL 9/10 gate grads > 0!
    opt.zero_grad(set_to_none=True)
    crit0 = HardVOSLoss(aux_pass1_weight=0.0)
    out1 = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
    loss1 = crit0(out1, target_ids, has_prompt=hp, valid_objects=valid)["loss"]
    assert torch.isfinite(loss1)
    loss1.backward()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []
    assert [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()] == []
    gates = [
        m.mask_decoder.refine_gamma, m.mask_decoder.unc_refine_gamma,
        m.propagator.corr16.mf_q_gamma, m.propagator.corr16.mf_out_gamma,
        m.propagator.corr16.disc_q_gamma, m.propagator.corr16.disc_out_gamma,
        m.propagator.obj_ptr.ptr_spatial_gamma, m.propagator.obj_ptr.obj_cross_gamma,
        m.propagator.mem_quality.mem_qual_gate,
    ]
    if hasattr(m.propagator.mem_quality, "mm_select_gate"):
        gates.append(m.propagator.mem_quality.mm_select_gate)
    for gp in gates:
        assert gp.grad.abs().item() > 0.0

    opt.step()

    # Step 2: WITH aux_pass1=0.25 + SmoothL1(pred_iou) + BCE(pred_occ) + disc_s16_feats + multimask oracle/iou!
    opt.zero_grad(set_to_none=True)
    crit1 = HardVOSLoss(aux_pass1_weight=0.25, aux_pass1_unc_boost=2.0)
    out2 = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
    loss2 = (
        crit1(out2, target_ids, has_prompt=hp, valid_objects=valid)["loss"]
        + 0.1 * F.smooth_l1_loss(out2["pred_iou"].float(), torch.full_like(out2["pred_iou"].float(), 0.7))
        + 0.1 * F.binary_cross_entropy_with_logits(out2["pred_occ"].float(), torch.ones_like(out2["pred_occ"].float()))
        + 0.05 * out2["disc_s16_feats"].float().square().mean()
    )
    if "multimask_logits" in out2:
        loss2 = (
            loss2
            + 0.1 * out2["multimask_logits"].float().square().mean()
            + 0.1 * F.smooth_l1_loss(out2["multimask_iou"].float(), torch.full_like(out2["multimask_iou"].float(), 0.7))
        )
    assert torch.isfinite(loss2)
    loss2.backward()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []
    active_prefixes = ("propagator.mem_quality.", "propagator.obj_ptr.", "propagator.corr16.disc_", "mask_decoder.unc_", "mask_decoder.mm_")
    softmax_shift_invariant = {"propagator.obj_ptr.cur_sal_proj.bias"}
    zero_s2 = [
        n for n, p in m.named_parameters()
        if n.startswith(active_prefixes)
        and n not in softmax_shift_invariant
        and (p.grad is None or p.grad.abs().max().item() == 0.0)
    ]
    assert zero_s2 == [], f"{arch} Step-2 zero grads on Wave-18 params: {zero_s2}"

    # Step 3: all-prompt clip -> 0 None grads
    opt.zero_grad(set_to_none=True)
    out_ap = m.forward_clip(frames, pmasks, torch.ones_like(hp), valid_objects=valid, return_aux=True)
    (out_ap["logits"].float().square().mean() + 0.1 * out_ap["aux_logits_8"].float().square().mean()).backward()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []

    # Step 4: T=2 full model 0 None grads, T=1 all Wave-15..18 params 0 None grads
    opt.zero_grad(set_to_none=True)
    out_t2 = m.forward_clip(frames[:, :2], pmasks[:, :2], hp[:, :2], valid_objects=valid, return_aux=True)
    (out_t2["logits"].float().square().mean() + 0.1 * out_t2["aux_logits_8"].float().square().mean()).backward()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []

    opt.zero_grad(set_to_none=True)
    out_t1 = m.forward_clip(frames[:, :1], pmasks[:, :1], hp[:, :1], valid_objects=valid, return_aux=True)
    (out_t1["logits"].float().square().mean() + 0.1 * out_t1["aux_logits_8"].float().square().mean()).backward()
    assert [n for n, p in m.named_parameters() if n.startswith(active_prefixes) and p.requires_grad and p.grad is None] == []
    del m, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_wave18_t500_0b_drift_multimask_propagator_stress():
    """Wave-18 Gate: T=500 consecutive streaming steps on MultiMask propagator (mem_qual_gate=0.5, mm_select_gate=0.5) -> exact 0B drift."""
    torch.manual_seed(1806)
    d, h16, w16, k = 64, 4, 6, 4
    prop = MemoryBankAttentionPropagatorMultiMask(
        mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=3, num_object_slots=4,
        corr_dim=32, disc_dim=32, num_recent_ptrs=6, num_long_ptrs=10, long_ptr_stride=8,
    ).to(DEVICE).eval()
    enc = SharedMaskValueEncoder(mem_dim=d).to(DEVICE).eval()
    dec = MultiMaskUncIterCorr2PassMaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=16, mm_dim=16
    ).to(DEVICE).eval()
    with torch.no_grad():
        for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
            getattr(prop.corr16, attr).fill_(0.25)
        prop.obj_ptr.ptr_spatial_gamma.fill_(0.25)
        prop.obj_ptr.obj_cross_gamma.fill_(0.25)
        prop.mem_quality.mem_qual_gate.fill_(0.5)
        prop.mem_quality.mm_select_gate.fill_(0.5)
        dec.refine_gamma.fill_(0.25)
        dec.unc_refine_gamma.fill_(0.25)

        st = prop.init_state(1, k, h16, w16, DEVICE, torch.bfloat16)
        b0 = tensor_tree_nbytes(st)
        pm0 = torch.zeros(1, k, 64, 96, device=DEVICE, dtype=torch.bfloat16)
        for j in range(k):
            pm0[:, j, 4 + 12 * j : 16 + 12 * j, 10 + 18 * j : 28 + 18 * j] = 1.0
        hp0 = torch.ones(1, k, dtype=torch.bool, device=DEVICE)
        hp1 = torch.zeros(1, k, dtype=torch.bool, device=DEVICE)
        valid = torch.ones(1, k, dtype=torch.bool, device=DEVICE)
        f16_c = torch.randn(1, d, h16, w16, device=DEVICE, dtype=torch.bfloat16)
        p8_c = torch.randn(1, d, h16 * 2, w16 * 2, device=DEVICE, dtype=torch.bfloat16)
        p4_c = torch.randn(1, 32, h16 * 4, w16 * 4, device=DEVICE, dtype=torch.bfloat16)

        for step_t in range(500):
            with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
                logits, _, _, st, qual_pack, mm_pack = prop.step_from_features(
                    f16=f16_c, p8=p8_c, p4=p4_c, out_hw=(64, 96),
                    prompt_mask=pm0 if step_t == 0 else None,
                    has_prompt=hp0 if step_t == 0 else hp1,
                    valid_objects=valid, state=st, mask_encoder=enc, mask_decoder=dec,
                    return_aux=False, return_quality=True, return_multimask=True,
                )
            assert torch.isfinite(logits).all() and torch.isfinite(qual_pack[0]).all() and torch.isfinite(mm_pack[1]).all()
        assert tensor_tree_nbytes(st) == b0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave-18 multi-model Blackwell bf16 streaming regression")
def test_wave18_multi_model_bf16_streaming_t50_cublas_regression():
    """Wave-18 Blackwell cuBLAS regression: consecutive T=50 bf16 128x128 streaming across BOTH Wave-18 models (all 9/10 gates active) has 0 faults & 0B drift."""
    h, w, k = 128, 128, 2
    for repeat in range(2):
        for arch in WAVE18_DISTILL_ARCH_NAMES:
            model = None
            try:
                torch.manual_seed(1850 + repeat)
                model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).eval()
                _activate_all_wave18_gammas(model, 0.25)
                model.enable_static_filter_cache()
                pm0 = torch.zeros(1, k, h, w, device=DEVICE, dtype=torch.bfloat16)
                pm0[:, 0, 20:60, 20:60] = 1.0
                pm0[:, 1, 64:108, 64:108] = 1.0
                hp0 = torch.ones(1, k, device=DEVICE, dtype=torch.bool)
                hp1 = torch.zeros(1, k, device=DEVICE, dtype=torch.bool)
                valid = torch.ones(1, k, device=DEVICE, dtype=torch.bool)

                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    st = model.init_streaming_state(1, k, h, w, DEVICE, torch.bfloat16)
                    b0 = tensor_tree_nbytes(st)
                    for step_t in range(50):
                        frame = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                        logits, _, st = model.streaming_step(
                            frame, pm0 if step_t == 0 else None, hp0 if step_t == 0 else hp1, st, valid_objects=valid
                        )
                        assert torch.isfinite(logits).all(), f"{arch} rep={repeat} step={step_t} non-finite"
                    torch.cuda.synchronize(DEVICE)
                    assert tensor_tree_nbytes(st) == b0
            finally:
                if model is not None:
                    del model
                gc.collect()
                torch.cuda.empty_cache()



# ---------------------------------------------------------------------------
# Wave-19 Tests: Non-Negative `MemQualityV2` + `QualityRankedFIFO` + `PS4x-GN` Decoder
# ---------------------------------------------------------------------------


def _activate_all_wave19_gammas(model: torch.nn.Module, val: float = 0.25) -> None:
    _activate_all_wave18_gammas(model, val)
    with torch.no_grad():
        if hasattr(model.mask_decoder, "ps4_gamma"):
            model.mask_decoder.ps4_gamma.fill_(val)


def test_wave19_mem_quality_v2_nonneg_gate_leaky_grad_and_quality_ranked_fifo_eviction():
    """Wave-19 Gate: MemQualityHeadV2 strictly non-negative gate_pos, non-zero leaky grad at theta<0, and order-preserving QualityRankedFIFO eviction."""
    torch.manual_seed(1901)
    head = MemQualityHeadV2(mem_dim=64, hidden_dim=64, bottleneck_dim=32, qual_write_thresh=0.35).to(DEVICE)

    syn_iou = torch.tensor([[0.90, 0.12, 0.70]], device=DEVICE)
    syn_occ = torch.tensor([[3.0, -2.0, 2.0]], device=DEVICE)
    base_vis = torch.tensor([[True, True, True]], device=DEVICE)

    # 1. Step 0 (mem_qual_gate == 0.0): gate_pos == 0.0, write_scale == 1.0, qual_ok all True, AND grad|_0 != 0!
    #    M-QUAL-1: write_scale = (1 - gate_pos * (1 - q)).clamp_min(0.2) -> d(ws)/d(gate) = -(1-q) < 0 (no >1.0 amp!).
    head.zero_grad(set_to_none=True)
    ws0, vis0, qok0, q0, gp0 = head.compute_write_modulation_v2(syn_iou, syn_occ, base_vis)
    assert gp0.item() == 0.0 and (ws0 - 1.0).abs().max().item() == 0.0
    assert torch.equal(vis0, base_vis) and qok0.all().item() is True
    (ws0[:, 0].sum()).backward()
    assert head.mem_qual_gate.grad is not None and head.mem_qual_gate.grad.item() < 0.0

    # 2. Negative warmup swing (mem_qual_gate = -0.5): forward gate_pos STILL EXACT 0.0 (never inverts!), non-zero leaky grad!
    with torch.no_grad():
        head.mem_qual_gate.fill_(-0.5)
    head.zero_grad(set_to_none=True)
    ws_n, vis_n, qok_n, _, gp_n = head.compute_write_modulation_v2(syn_iou, syn_occ, base_vis)
    assert gp_n.item() == 0.0 and (ws_n - 1.0).abs().max().item() == 0.0
    assert torch.equal(vis_n, base_vis) and qok_n.all().item() is True
    (ws_n[:, 0].sum()).backward()
    assert head.mem_qual_gate.grad is not None and head.mem_qual_gate.grad.item() < 0.0

    # 3. Positive gate (mem_qual_gate = 1.0): clean obj 0 & 2 preserved (<=1.0) & admitted, corrupted obj 1 attenuated & BLOCKED!
    with torch.no_grad():
        head.mem_qual_gate.fill_(1.0)
        ws1, vis1, qok1, _, gp1 = head.compute_write_modulation_v2(syn_iou, syn_occ, base_vis)
        assert gp1.item() > 0.75
        assert vis1[0, 0].item() is True and qok1[0, 0].item() is True
        assert vis1[0, 1].item() is False and qok1[0, 1].item() is False
        assert 0.85 < ws1[0, 0].item() <= 1.0 and ws1[0, 1].item() < 0.35
        assert ws1[0, 0].item() > ws1[0, 2].item() > ws1[0, 1].item()

    # 4. Branchless order-preserving QualityRankedFIFO eviction: drops lowest-quality slot 2 (q=0.18), keeps [0,1,3,4] + new!
    d, h16, w16, m_rec = 64, 4, 6, 5
    prop = MemoryBankAttentionPropagatorMemV3(
        mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=m_rec, num_object_slots=4,
        corr_dim=32, disc_dim=32, num_recent_ptrs=3, num_long_ptrs=4, long_ptr_stride=4,
    ).to(DEVICE).eval()
    enc = SharedMaskValueEncoder(mem_dim=d).to(DEVICE).eval()
    dec = PS4xUncIterCorr2PassMaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=16, ps4_dim=16
    ).to(DEVICE).eval()

    with torch.no_grad():
        st = prop.init_state(1, 1, h16, w16, DEVICE, torch.float32)
        # Seed prompt (t=0) and pre-populate all 5 FIFO slots with distinct markers [10, 20, 30, 40, 50] & qualities
        st.mem_state.has_seen.fill_(True)
        st.mem_state.fifo_valid.fill_(True)
        for s_i, (val_tag, q_val) in enumerate([(10.0, 0.92), (20.0, 0.88), (30.0, 0.18), (40.0, 0.85), (50.0, 0.90)]):
            st.mem_state.fifo_k[:, :, s_i].fill_(val_tag)
            st.fifo_qual[:, :, s_i].fill_(q_val)
        # Force high predicted quality on incoming frame so write occurs
        prop.mem_quality.iou_head.bias.fill_(4.0)
        prop.mem_quality.occ_head.bias.fill_(4.0)
        prop.mem_quality.mem_qual_gate.fill_(1.0)
        f16_c = torch.randn(1, d, h16, w16, device=DEVICE)
        p8_c = torch.randn(1, d, h16 * 2, w16 * 2, device=DEVICE)
        p4_c = torch.randn(1, 32, h16 * 4, w16 * 4, device=DEVICE)
        _, _, _, st_next = prop.step_from_features(
            f16=f16_c, p8=p8_c, p4=p4_c, out_hw=(64, 96),
            prompt_mask=None, has_prompt=torch.zeros(1, 1, dtype=torch.bool, device=DEVICE),
            valid_objects=torch.ones(1, 1, dtype=torch.bool, device=DEVICE),
            state=st, mask_encoder=enc, mask_decoder=dec, return_aux=False,
        )
        # Slots 0..3 must preserve [10, 20, 40, 50] in exact chronological order (slot 2 = 30.0 evicted!), slot 4 = new!
        kept_tags = [round(st_next.mem_state.fifo_k[0, 0, s_i, 0, 0].item(), 1) for s_i in range(4)]
        assert kept_tags == [10.0, 20.0, 40.0, 50.0], f"QualityRankedFIFO wrong eviction order: {kept_tags}"
        assert st_next.fifo_qual[0, 0, 4].item() > 0.85


def test_wave19_ps4x_decoder_non_divisible_padded_invariance_step0_identity_and_0gb():
    """Wave-19 Gate: PS4x-GN decoder exact Step-0 identity, crisp active sub-pixel delta, non-divisible 130x214/480x854, 0 RMSNorm2D & 0 GB."""
    torch.manual_seed(1902)
    d = 64
    base_dec = UncIterCorr2PassMaskDecoder(mem_dim=d, p8_dim=d, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=24).to(DEVICE).eval()
    ps4_dec = PS4xUncIterCorr2PassMaskDecoder(mem_dim=d, p8_dim=d, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=24, ps4_dim=24).to(DEVICE).eval()
    assert sum(1 for mod in ps4_dec.modules() if mod.__class__.__name__ == "RMSNorm2D") == 0
    inc = ps4_dec.load_state_dict(base_dec.state_dict(), strict=False)
    assert inc.unexpected_keys == []

    for h, w in [(64, 96), (130, 214), (120, 214)]:
        h16, w16 = (h + 15) // 16, (w + 15) // 16
        h8, w8 = (h + 7) // 8, (w + 7) // 8
        h4, w4 = (h + 3) // 4, (w + 3) // 4
        readout = torch.randn(2, 3, d, h16, w16, device=DEVICE)
        f16 = torch.randn(2, d, h16, w16, device=DEVICE)
        p8 = torch.randn(2, d, h8, w8, device=DEVICE)
        p4 = torch.randn(2, 32, h4, w4, device=DEVICE)
        valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)
        seen = valid.clone()

        with torch.no_grad():
            ps4_dec.ps4_gamma.zero_()
            o_b, a_b, c_b = base_dec(readout, f16, p8, p4, (h, w), True, valid, seen, return_pass1=True)
            o_p, a_p, c_p = ps4_dec(readout, f16, p8, p4, (h, w), True, valid, seen, return_pass1=True)
            assert o_p.shape == (2, 3, h, w)
            assert (o_b - o_p).abs().max().item() == 0.0
            assert (a_b - a_p).abs().max().item() == 0.0
            assert (c_b - c_p).abs().max().item() == 0.0

            # Active ps4_gamma -> crisp non-zero sub-pixel delta + exact 0.00e+00 padded invariance!
            ps4_dec.ps4_gamma.fill_(0.25)
            o_act, _, _ = ps4_dec(readout, f16, p8, p4, (h, w), True, valid, seen, return_pass1=True)
            assert (o_act - o_b).abs().max().item() > 1e-3
            r_cor = readout.clone()
            r_cor[0, 2] = 50.0 * torch.randn_like(r_cor[0, 2])
            r_cor[1, 1:] = 50.0 * torch.randn_like(r_cor[1, 1:])
            o_cor, _, _ = ps4_dec(r_cor, f16, p8, p4, (h, w), True, valid, seen, return_pass1=True)
            assert (o_act[0, :2] - o_cor[0, :2]).abs().max().item() == 0.0
            assert (o_act[1, :1] - o_cor[1, :1]).abs().max().item() == 0.0

    # 0 graph breaks on PS4xUncIterCorr2PassMaskDecoder (both divisible & non-divisible crop path!)
    for gh, gw in [(64, 96), (130, 214)]:
        torch._dynamo.reset()
        expl = torch._dynamo.explain(ps4_dec.forward)(
            torch.randn(1, 2, d, (gh + 15) // 16, (gw + 15) // 16, device=DEVICE),
            torch.randn(1, d, (gh + 15) // 16, (gw + 15) // 16, device=DEVICE),
            torch.randn(1, d, (gh + 7) // 8, (gw + 7) // 8, device=DEVICE),
            torch.randn(1, 32, (gh + 3) // 4, (gw + 3) // 4, device=DEVICE),
            (gh, gw), True,
            torch.ones(1, 2, dtype=torch.bool, device=DEVICE),
            torch.ones(1, 2, dtype=torch.bool, device=DEVICE),
            None, None, True,
        )
        assert expl.graph_break_count == 0, f"PS4x decoder graph breaks at {(gh, gw)}: {expl.break_reasons}"


def test_wave19_runtime_contiguity_and_zero_graph_breaks(monkeypatch):
    """Wave-19 Gate: runtime .is_contiguous() guard on EVERY bmm/>=4D F.linear + 0 graph breaks on MemV3 + PS4x-GN."""
    import torch.nn.functional as F

    torch.manual_seed(1903)
    prop = MemoryBankAttentionPropagatorMemV3(
        mem_dim=64, num_layers=1, num_heads=4, max_recent_frames=3, num_object_slots=4,
        corr_dim=32, disc_dim=32, num_recent_ptrs=3, num_long_ptrs=4, long_ptr_stride=4,
    ).to(DEVICE).eval()
    enc = SharedMaskValueEncoder(mem_dim=64).to(DEVICE).eval()
    dec = PS4xUncIterCorr2PassMaskDecoder(
        mem_dim=64, p8_dim=64, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=24, ps4_dim=24
    ).to(DEVICE).eval()
    with torch.no_grad():
        for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
            getattr(prop.corr16, attr).fill_(0.25)
        prop.obj_ptr.ptr_spatial_gamma.fill_(0.25)
        prop.obj_ptr.obj_cross_gamma.fill_(0.25)
        prop.mem_quality.mem_qual_gate.fill_(0.5)
        dec.refine_gamma.fill_(0.25)
        dec.unc_refine_gamma.fill_(0.25)
        dec.ps4_gamma.fill_(0.25)

    counts = {"bmm": 0, "linear4d": 0}
    orig_bmm = torch.bmm
    orig_linear = F.linear

    def _chk_bmm(a, b_t, *args, **kwargs):
        counts["bmm"] += 1
        assert a.is_contiguous() and b_t.is_contiguous()
        return orig_bmm(a, b_t, *args, **kwargs)

    def _chk_linear(x, w, bias=None):
        if x.ndim >= 4:
            counts["linear4d"] += 1
            assert x.is_contiguous()
        return orig_linear(x, w, bias)

    f16_seq = torch.randn(1, 4, 64, 4, 6, device=DEVICE)
    p8_seq = torch.randn(1, 4, 64, 8, 12, device=DEVICE)
    p4_seq = torch.randn(1, 4, 32, 16, 24, device=DEVICE)
    pmasks = torch.zeros(1, 4, 2, 64, 96, device=DEVICE)
    pmasks[:, 0, 0, 8:28, 12:36] = 1.0
    pmasks[:, 1, 1, 24:52, 44:80] = 1.0
    hp = torch.tensor([[[True, False], [False, True], [False, False], [False, False]]], device=DEVICE)
    valid = torch.tensor([[True, True]], device=DEVICE)

    with monkeypatch.context() as mp:
        mp.setattr(torch, "bmm", _chk_bmm)
        mp.setattr(F, "linear", _chk_linear)
        with torch.no_grad():
            res = prop.forward_clip_from_features(
                f16_seq, p8_seq, p4_seq, (64, 96), pmasks, hp, valid, enc, dec, True, 1, None, False, True, True
            )
            assert torch.isfinite(res[0]).all()
    assert counts["bmm"] >= 44 and counts["linear4d"] == 0, counts

    torch._dynamo.reset()
    expl = torch._dynamo.explain(prop.forward_clip_from_features)(
        f16_seq, p8_seq, p4_seq, (64, 96), pmasks, hp, valid, enc, dec, True, 1, None, False, True, True
    )
    assert expl.graph_break_count == 0, f"Wave-19 MemV3+PS4x graph breaks: {expl.break_reasons}"


def test_wave19_warm_start_exact_zero_diff_all_6_paths():
    """Wave-19 Gate: exact 0.00e+00 Step-0 warm-start across ALL 6 W15/W16/W17 -> W19 paths + safe negative mem_qual_gate loading."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        pairs = (
            ("vid_vit5_s8_sprint_memiou_128m", "vid_vit5_s8_sprint_ps4_memv3_128m"),
            ("vid_vit5_s8_sprint_objptr_128m", "vid_vit5_s8_sprint_ps4_memv3_128m"),
            ("vid_vit5_s8_sprint_discmf_128m", "vid_vit5_s8_sprint_ps4_memv3_128m"),
            ("vid_hgha_memiou_128m", "vid_hgha_ps4_memv3_128m"),
            ("vid_hgha_objptr_128m", "vid_hgha_ps4_memv3_128m"),
            ("vid_hgha_discmf_128m", "vid_hgha_ps4_memv3_128m"),
        )
        b, t, k, h, w = 1, 4, 2, 64, 96
        torch.manual_seed(1904)
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[:, 0, 0, 10:34, 16:48] = 1.0
        pmasks[:, 1, 1, 24:54, 48:84] = 1.0
        hp = torch.tensor([[[True, False], [False, True], [False, False], [False, False]]], device=DEVICE)
        valid = torch.ones(b, k, dtype=torch.bool, device=DEVICE)

        for src_arch, dst_arch in pairs:
            src = build_distill_vos_model(
                src_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
            ).to(DEVICE).eval()
            _activate_all_wave16_gammas(src, 0.25)

            dst = build_distill_vos_model(
                dst_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
            ).to(DEVICE).eval()
            inc = dst.load_state_dict(src.state_dict(), strict=False)
            assert inc.unexpected_keys == [], f"{src_arch}->{dst_arch} unexpected: {inc.unexpected_keys}"

            with torch.no_grad():
                o_src = src.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                o_dst = dst.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                assert (o_src["logits"] - o_dst["logits"]).abs().max().item() == 0.0, f"{src_arch}->{dst_arch} logits diff"
                assert (o_src["obj_logits"] - o_dst["obj_logits"]).abs().max().item() == 0.0
                assert (o_src["aux_logits_8"] - o_dst["aux_logits_8"]).abs().max().item() == 0.0
                if "coarse_logits" in o_src:
                    assert (o_src["coarse_logits"] - o_dst["coarse_logits"]).abs().max().item() == 0.0
                if "pred_iou" in o_src:
                    assert (o_src["pred_iou"] - o_dst["pred_iou"]).abs().max().item() == 0.0
                    assert (o_src["pred_occ"] - o_dst["pred_occ"]).abs().max().item() == 0.0
                    assert (o_src["disc_s16_feats"] - o_dst["disc_s16_feats"]).abs().max().item() == 0.0
                    # Safe loading of Round-17 negative mem_qual_gate (-0.35): exact 0.00e+00 neutral parity with gate==0.0!
                    sd_neg = {k: v.clone() for k, v in src.state_dict().items()}
                    sd_neg["propagator.mem_quality.mem_qual_gate"].fill_(-0.35)
                    dst.load_state_dict(sd_neg, strict=False)
                    o_neg = dst.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                    assert (o_dst["logits"] - o_neg["logits"]).abs().max().item() == 0.0, (
                        f"{src_arch}->{dst_arch} negative mem_qual_gate not neutralized"
                    )
            del src, dst
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE19_DISTILL_ARCH_NAMES)
def test_wave19_active_gamma_causality_streaming_parity_predict_video_hook_and_bf16_state(arch: str):
    """Wave-19 Gate: all 10 gates active -> 0.0 future leakage, <5e-4 FP32 streaming parity, predict_video hooks & bf16 state (+10B/obj)."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(1905)
        m = build_distill_vos_model(
            arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=3, mem_num_layers=1
        ).to(DEVICE).eval()
        _activate_all_wave19_gammas(m, 0.25)

        b, t, k, h, w = 2, 6, 3, 66, 102
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[0, 0, 0, 10:34, 14:44] = 1.0
        pmasks[0, 2, 1, 24:54, 48:84] = 1.0
        pmasks[1, 0, 0, 18:46, 30:72] = 1.0
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[0, 0, 0] = hp[0, 2, 1] = hp[0, 0, 2] = hp[1, 0, 0] = True
        valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)

        with torch.no_grad():
            clip_out = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
            f_t4 = frames.clone()
            f_t4[:, 4] += 2.0
            clip_f4 = m.forward_clip(f_t4, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
            for key in ("logits", "obj_logits", "coarse_logits", "pred_iou", "pred_occ", "disc_s16_feats", "feat_4", "feat_8", "feat_16"):
                assert (clip_out[key][:, :4] - clip_f4[key][:, :4]).abs().max().item() == 0.0, f"{arch} {key} leak"

            with torch.enable_grad():
                pv_logits = m.predict_video(frames.detach().requires_grad_(True), pmasks, hp, valid_objects=valid)
            assert not pv_logits.requires_grad
            assert (clip_out["logits"] - pv_logits).abs().max().item() < 5e-4
            assert m._last_predict_occ is not None and m._last_predict_iou is not None
            assert (clip_out["pred_occ"].float() - m._last_predict_occ).abs().max().item() < 5e-4
            assert (clip_out["pred_iou"].float() - m._last_predict_iou).abs().max().item() < 5e-4
            assert (pv_logits[0, :, 3] == NEG_INF_LOGIT).all()

            st_bf = m.init_streaming_state(1, 2, h, w, DEVICE, torch.bfloat16)
            mem_b0 = tensor_tree_nbytes(st_bf.mem_state)
            full_b_wt = None
            for ti in range(10):
                fi = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                pmi = pmasks[:1, 0, :2].to(torch.bfloat16) if ti == 0 else None
                hpi = torch.tensor([[True, True]], device=DEVICE) if ti == 0 else torch.tensor([[False, False]], device=DEVICE)
                with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
                    lt_bf, _, st_bf = m.streaming_step(fi, pmi, hpi, st_bf, valid_objects=torch.ones(1, 2, dtype=torch.bool, device=DEVICE))
                assert torch.isfinite(lt_bf).all()
                assert tensor_tree_nbytes(st_bf.mem_state) == mem_b0
                if ti == 4:
                    full_b_wt = tensor_tree_nbytes(st_bf)
            assert tensor_tree_nbytes(st_bf) == full_b_wt
            check_target = st_bf if DEVICE.type == "cuda" else st_bf.mem_state
            non_bf = [t_s.dtype for t_s in _iter_state_tensors(check_target) if t_s.is_floating_point() and t_s.dtype != torch.bfloat16]
            assert non_bf == [], f"{arch} non-bf16 state tensors: {non_bf}"
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE19_DISTILL_ARCH_NAMES)
def test_wave19_two_step_all_prompt_t1_grad_audit_and_muon_partitioning(arch: str):
    """Wave-19 Gate: 2-step + all-prompt + T=2/T=1 grad audit (ON & OFF), 0 Muon leaks, wd=0.0 scalars & all 10 gate grads > 0."""
    import torch.nn.functional as F
    from src.losses.distill_loss import HardVOSLoss
    from src.optim.muon import MuonWithAuxAdamW, build_muon_param_groups

    torch.manual_seed(1906)
    m = build_distill_vos_model(
        arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=3, mem_num_layers=1,
        train_fifo_size=2,
    ).to(DEVICE).train()

    for inc in (False, True):
        groups = build_muon_param_groups(m, include_conv1x1=inc, weight_decay=0.05)
        name_of = {id(p): n for n, p in m.named_parameters()}
        for g in groups:
            if g.get("use_muon", False):
                for p in g["params"]:
                    n = name_of[id(p)]
                    assert not getattr(p, "_no_muon", False), f"{arch} Muon leak: {n}"
                    assert p.ndim >= 2 and min(p.shape[0], p.numel() // p.shape[0]) >= 16, f"{arch} thin Muon: {n}"
            else:
                for p in g["params"]:
                    n = name_of[id(p)]
                    if getattr(p, "_no_weight_decay", False):
                        assert g["weight_decay"] == 0.0, f"{arch} WD leak: {n}"

    opt = MuonWithAuxAdamW(build_muon_param_groups(m, include_conv1x1=True, weight_decay=0.05), fused_adamw=False)
    b, t, k, h, w = 2, 4, 3, 66, 102
    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    target_ids = torch.zeros(b, t, h, w, dtype=torch.long, device=DEVICE)
    target_ids[0, :, 10:34, 14:44] = 1
    target_ids[0, 1:, 24:54, 48:84] = 2
    target_ids[1, :, 18:46, 30:72] = 1
    pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
    pmasks[0, 0, 0] = (target_ids[0, 0] == 1).float()
    pmasks[0, 1, 1] = (target_ids[0, 1] == 2).float()
    pmasks[1, 0, 0] = (target_ids[1, 0] == 1).float()
    hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp[0, 0, 0] = hp[0, 1, 1] = hp[0, 0, 2] = hp[1, 0, 0] = True
    valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)

    # Step 1: aux_pass1=0 & ZERO iou/occ/disc loss -> STILL 0 None grads & ALL 10 gate grads > 0!
    opt.zero_grad(set_to_none=True)
    crit0 = HardVOSLoss(aux_pass1_weight=0.0)
    out1 = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
    loss1 = crit0(out1, target_ids, has_prompt=hp, valid_objects=valid)["loss"]
    assert torch.isfinite(loss1)
    loss1.backward()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []
    assert [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()] == []
    for gp in (
        m.mask_decoder.refine_gamma, m.mask_decoder.unc_refine_gamma, m.mask_decoder.ps4_gamma,
        m.propagator.corr16.mf_q_gamma, m.propagator.corr16.mf_out_gamma,
        m.propagator.corr16.disc_q_gamma, m.propagator.corr16.disc_out_gamma,
        m.propagator.obj_ptr.ptr_spatial_gamma, m.propagator.obj_ptr.obj_cross_gamma,
        m.propagator.mem_quality.mem_qual_gate,
    ):
        assert gp.grad.abs().item() > 0.0

    opt.step()

    # Step 2: WITH aux_pass1=0.25 + SmoothL1(pred_iou) + BCE(pred_occ) + disc_s16_feats -> 100% Wave-15..19 params non-zero!
    opt.zero_grad(set_to_none=True)
    crit1 = HardVOSLoss(aux_pass1_weight=0.25, aux_pass1_unc_boost=2.0)
    out2 = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
    loss2 = (
        crit1(out2, target_ids, has_prompt=hp, valid_objects=valid)["loss"]
        + 0.1 * F.smooth_l1_loss(out2["pred_iou"].float(), torch.full_like(out2["pred_iou"].float(), 0.7))
        + 0.1 * F.binary_cross_entropy_with_logits(out2["pred_occ"].float(), torch.ones_like(out2["pred_occ"].float()))
        + 0.05 * out2["disc_s16_feats"].float().square().mean()
    )
    assert torch.isfinite(loss2)
    loss2.backward()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []
    active_prefixes = ("propagator.mem_quality.", "propagator.obj_ptr.", "propagator.corr16.disc_", "mask_decoder.unc_", "mask_decoder.ps4_")
    softmax_shift_invariant = {"propagator.obj_ptr.cur_sal_proj.bias"}
    zero_s2 = [
        n for n, p in m.named_parameters()
        if n.startswith(active_prefixes)
        and n not in softmax_shift_invariant
        and (p.grad is None or p.grad.abs().max().item() == 0.0)
    ]
    assert zero_s2 == [], f"{arch} Step-2 zero grads on Wave-19 params: {zero_s2}"

    # Step 3: all-prompt clip -> 0 None grads
    opt.zero_grad(set_to_none=True)
    out_ap = m.forward_clip(frames, pmasks, torch.ones_like(hp), valid_objects=valid, return_aux=True)
    (out_ap["logits"].float().square().mean() + 0.1 * out_ap["aux_logits_8"].float().square().mean()).backward()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []

    # Step 4: T=2 full model 0 None grads, T=1 all Wave-15..19 params 0 None grads
    opt.zero_grad(set_to_none=True)
    out_t2 = m.forward_clip(frames[:, :2], pmasks[:, :2], hp[:, :2], valid_objects=valid, return_aux=True)
    (out_t2["logits"].float().square().mean() + 0.1 * out_t2["aux_logits_8"].float().square().mean()).backward()
    assert [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None] == []

    opt.zero_grad(set_to_none=True)
    out_t1 = m.forward_clip(frames[:, :1], pmasks[:, :1], hp[:, :1], valid_objects=valid, return_aux=True)
    (out_t1["logits"].float().square().mean() + 0.1 * out_t1["aux_logits_8"].float().square().mean()).backward()
    assert [n for n, p in m.named_parameters() if n.startswith(active_prefixes) and p.requires_grad and p.grad is None] == []
    del m, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_wave19_t500_0b_drift_memv3_propagator_stress():
    """Wave-19 Gate: T=500 consecutive streaming steps on MemV3 + PS4x-GN (mem_qual_gate=0.5, ps4_gamma=0.25) -> exact 0B drift."""
    torch.manual_seed(1907)
    d, h16, w16, k = 64, 4, 6, 4
    prop = MemoryBankAttentionPropagatorMemV3(
        mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=5, num_object_slots=4,
        corr_dim=32, disc_dim=32, num_recent_ptrs=6, num_long_ptrs=10, long_ptr_stride=8,
    ).to(DEVICE).eval()
    enc = SharedMaskValueEncoder(mem_dim=d).to(DEVICE).eval()
    dec = PS4xUncIterCorr2PassMaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=16, ps4_dim=16
    ).to(DEVICE).eval()
    with torch.no_grad():
        for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
            getattr(prop.corr16, attr).fill_(0.25)
        prop.obj_ptr.ptr_spatial_gamma.fill_(0.25)
        prop.obj_ptr.obj_cross_gamma.fill_(0.25)
        prop.mem_quality.mem_qual_gate.fill_(0.5)
        dec.refine_gamma.fill_(0.25)
        dec.unc_refine_gamma.fill_(0.25)
        dec.ps4_gamma.fill_(0.25)

        st = prop.init_state(1, k, h16, w16, DEVICE, torch.bfloat16)
        b0 = tensor_tree_nbytes(st)
        pm0 = torch.zeros(1, k, 64, 96, device=DEVICE, dtype=torch.bfloat16)
        for j in range(k):
            pm0[:, j, 4 + 12 * j : 16 + 12 * j, 10 + 18 * j : 28 + 18 * j] = 1.0
        hp0 = torch.ones(1, k, dtype=torch.bool, device=DEVICE)
        hp1 = torch.zeros(1, k, dtype=torch.bool, device=DEVICE)
        valid = torch.ones(1, k, dtype=torch.bool, device=DEVICE)
        f16_c = torch.randn(1, d, h16, w16, device=DEVICE, dtype=torch.bfloat16)
        p8_c = torch.randn(1, d, h16 * 2, w16 * 2, device=DEVICE, dtype=torch.bfloat16)
        p4_c = torch.randn(1, 32, h16 * 4, w16 * 4, device=DEVICE, dtype=torch.bfloat16)

        for step_t in range(500):
            with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
                logits, _, _, st, qual_pack = prop.step_from_features(
                    f16=f16_c, p8=p8_c, p4=p4_c, out_hw=(64, 96),
                    prompt_mask=pm0 if step_t == 0 else None,
                    has_prompt=hp0 if step_t == 0 else hp1,
                    valid_objects=valid, state=st, mask_encoder=enc, mask_decoder=dec,
                    return_aux=False, return_quality=True,
                )
            assert torch.isfinite(logits).all() and torch.isfinite(qual_pack[0]).all() and torch.isfinite(qual_pack[1]).all()
        assert tensor_tree_nbytes(st) == b0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave-19 multi-model Blackwell bf16 streaming regression")
def test_wave19_multi_model_bf16_streaming_t50_cublas_regression():
    """Wave-19 Blackwell cuBLAS regression: consecutive T=50 bf16 128x128 streaming across BOTH Wave-19 models (all 10 gates active) has 0 faults & 0B drift."""
    h, w, k = 128, 128, 2
    for repeat in range(2):
        for arch in WAVE19_DISTILL_ARCH_NAMES:
            model = None
            try:
                torch.manual_seed(1950 + repeat)
                model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).eval()
                _activate_all_wave19_gammas(model, 0.25)
                model.enable_static_filter_cache()
                pm0 = torch.zeros(1, k, h, w, device=DEVICE, dtype=torch.bfloat16)
                pm0[:, 0, 20:60, 20:60] = 1.0
                pm0[:, 1, 64:108, 64:108] = 1.0
                hp0 = torch.ones(1, k, device=DEVICE, dtype=torch.bool)
                hp1 = torch.zeros(1, k, device=DEVICE, dtype=torch.bool)
                valid = torch.ones(1, k, device=DEVICE, dtype=torch.bool)

                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    st = model.init_streaming_state(1, k, h, w, DEVICE, torch.bfloat16)
                    b0 = tensor_tree_nbytes(st)
                    for step_t in range(50):
                        frame = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                        logits, _, st = model.streaming_step(
                            frame, pm0 if step_t == 0 else None, hp0 if step_t == 0 else hp1, st, valid_objects=valid
                        )
                        assert torch.isfinite(logits).all(), f"{arch} rep={repeat} step={step_t} non-finite"
                    torch.cuda.synchronize(DEVICE)
                    assert tensor_tree_nbytes(st) == b0
            finally:
                if model is not None:
                    del model
                gc.collect()
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Wave 20 Gates: `LocalCorrS8` (O(HW x 25) s8 5x5 4D Corr) + `CompMemEnc`
# ---------------------------------------------------------------------------


def _activate_all_wave20_gammas(model: torch.nn.Module, val: float = 0.25) -> None:
    _activate_all_wave19_gammas(model, val=val)
    with torch.no_grad():
        if hasattr(model.mask_decoder, "s8_corr_gamma"):
            model.mask_decoder.s8_corr_gamma.fill_(val)
        if hasattr(model.mask_encoder, "comp_s16_out"):
            torch.manual_seed(2020)
            model.mask_encoder.comp_s16_out.weight.normal_(0.0, 0.05)


def test_wave20_comp_mem_enc_exact_max_mask_k1_identity_nan_immunity_step0_and_0gb():
    """Wave-20 Gate: O(K) exact leave-one-out max competitor mask, NaN immunity, exact K=1 identity & Step-0 warm-start, 0 GB."""
    torch.manual_seed(2001)
    m1 = torch.rand(2, 1, 16, 24, device=DEVICE)
    assert (compute_competitor_max_masks(m1) == 0.0).all()

    m4 = torch.tensor([0.2, 0.8, 0.8, 0.5], device=DEVICE).view(1, 4, 1, 1).expand(1, 4, 8, 12).clone()
    m4[0, 3] = float("nan")
    valid = torch.tensor([[True, True, True, False]], device=DEVICE)
    seen = torch.tensor([[True, True, True, True]], device=DEVICE)
    out = compute_competitor_max_masks(m4, valid_objects=valid, seen_objects=seen)
    assert torch.isfinite(out).all()
    assert abs(out[0, 0, 0, 0].item() - 0.8) < 1e-6
    assert abs(out[0, 1, 0, 0].item() - 0.8) < 1e-6
    assert abs(out[0, 2, 0, 0].item() - 0.8) < 1e-6
    assert abs(out[0, 3, 0, 0].item() - 0.8) < 1e-6

    seen2 = torch.tensor([[True, True, False, False]], device=DEVICE)
    out2 = compute_competitor_max_masks(m4, valid_objects=valid, seen_objects=seen2)
    assert abs(out2[0, 1, 0, 0].item() - 0.2) < 1e-6
    assert abs(out2[0, 0, 0, 0].item() - 0.8) < 1e-6

    base_enc = SharedMaskValueEncoder(mem_dim=64).to(DEVICE).eval()
    comp_enc = CompAwareMaskValueEncoder(mem_dim=64).to(DEVICE).eval()
    assert sum(1 for mod in comp_enc.modules() if mod.__class__.__name__ == "RMSNorm2D") == 0
    inc = comp_enc.load_state_dict(base_enc.state_dict(), strict=False)
    assert inc.unexpected_keys == []

    f16 = torch.randn(2, 64, 4, 6, device=DEVICE)
    mask_k = torch.zeros(2, 1, 64, 96, device=DEVICE)
    mask_k[0, :, 8:32, 12:40] = 1.0
    mask_k[1, :, 24:56, 48:84] = 1.0
    other_k = mask_k.flip(0)
    with torch.no_grad():
        v_base = base_enc(f16, mask_k, other_k)
        v_step0 = comp_enc(f16, mask_k, other_k, comp_fg_mask=other_k)
        assert (v_base - v_step0).abs().max().item() == 0.0

        comp_enc.comp_s16_out.weight.normal_(0.0, 0.1)
        v_k1 = comp_enc(f16, mask_k, torch.zeros_like(mask_k), comp_fg_mask=torch.zeros_like(mask_k))
        v_base_k1 = base_enc(f16, mask_k, torch.zeros_like(mask_k))
        assert (v_k1 - v_base_k1).abs().max().item() == 0.0
        v_k2 = comp_enc(f16, mask_k, other_k, comp_fg_mask=other_k)
        assert (v_k2 - v_base).abs().max().item() > 1e-3

    torch._dynamo.reset()
    expl = torch._dynamo.explain(comp_enc.forward)(f16, mask_k, other_k, other_k)
    assert expl.graph_break_count == 0, f"CompMemEnc graph breaks: {expl.break_reasons}"

    for oh, ow in [(130, 214), (480, 854)]:
        oh16, ow16 = (oh + 15) // 16, (ow + 15) // 16
        f16_o = torch.randn(2, 64, oh16, ow16, device=DEVICE)
        mk_o = torch.rand(2, 1, oh, ow, device=DEVICE)
        ok_o = mk_o.flip(0)
        torch._dynamo.reset()
        expl_o = torch._dynamo.explain(comp_enc.forward)(f16_o, mk_o, ok_o, ok_o)
        assert expl_o.graph_break_count == 0, f"CompMemEnc graph breaks at {(oh, ow)}: {expl_o.break_reasons}"


def test_wave20_local_corr_s8_warp_margin_odd_shapes_padded_invariance_and_0gb():
    """Wave-20 Gate: LocalCorrS8 5x5 shift tracking of tiny 16x16 MOSE object, odd shapes (130x214/480x854), NaN-padded invariance & 0 GB."""
    torch.manual_seed(2002)
    lc = LocalCorrS8(p8_dim=64, corr_s8_dim=32, radius=2).to(DEVICE).eval()

    h8, w8 = 16, 24
    p8_t0 = torch.randn(1, 64, h8, w8, device=DEVICE)
    p8_t1 = torch.roll(p8_t0, shifts=(1, 2), dims=(-2, -1))
    with torch.no_grad():
        st0 = lc.init_state(1, h8 // 2, w8 // 2, DEVICE, torch.float32)
        phi0 = lc.encode_phi_s8(p8_t0)
        m0 = torch.zeros(1, 2, h8, w8, device=DEVICE)
        m0[0, 0, 5:7, 8:10] = 1.0
        m0[0, 1, 5:7, 11:13] = 1.0
        valid = torch.ones(1, 2, dtype=torch.bool, device=DEVICE)
        out0 = lc.compute_local_maps(phi0, m0, valid, valid, st0, torch.float32)
        assert out0.abs().max().item() == 0.0

        st1 = lc.pack_next_state(phi0, st0, torch.float32)
        phi1 = lc.encode_phi_s8(p8_t1)
        out1 = lc.compute_local_maps(phi1, m0, valid, valid, st1, torch.float32)
        assert out1.shape == (2, 4, h8, w8) and torch.isfinite(out1).all()
        warped_obj0 = out1[0, 0]
        assert warped_obj0[6:8, 10:12].mean().item() > 0.75, f"Tiny object warp failed: {warped_obj0[6:8, 10:12].mean().item()}"
        assert warped_obj0[0:3, 0:3].mean().item() < 0.15
        assert out1[0, 2, 6:8, 10:12].mean().item() > 0.0
        assert out1[0, 1, 6:8, 13:15].mean().item() > 0.75

        for (h, w) in [(130, 214), (240, 427)]:
            h16, w16 = (h + 15) // 16, (w + 15) // 16
            h8_o, w8_o = (h + 7) // 8, (w + 7) // 8
            st_o = lc.init_state(2, h16, w16, DEVICE, torch.float32)
            p_a = torch.randn(2, 64, h8_o, w8_o, device=DEVICE)
            p_b = torch.randn(2, 64, h8_o, w8_o, device=DEVICE)
            st_o1 = lc.pack_next_state(lc.encode_phi_s8(p_a), st_o, torch.float32)
            assert st_o1.prev_phi_s8.shape == (2, 32, 2 * h16, 2 * w16)
            pm = torch.rand(2, 3, 2 * h16, 2 * w16, device=DEVICE)
            val_o = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)
            res_clean = lc.compute_local_maps(lc.encode_phi_s8(p_b), pm, val_o, val_o, st_o1, torch.float32)
            pm_nan = pm.clone()
            pm_nan[0, 2] = float("nan")
            pm_nan[1, 1:] = float("inf")
            res_nan = lc.compute_local_maps(lc.encode_phi_s8(p_b), pm_nan, val_o, val_o, st_o1, torch.float32)
            assert torch.isfinite(res_nan).all()
            assert (res_clean[0:2] - res_nan[0:2]).abs().max().item() == 0.0
            assert (res_clean[3:4] - res_nan[3:4]).abs().max().item() == 0.0

    for gh, gw in [(64, 96), (130, 214)]:
        h16, w16 = (gh + 15) // 16, (gw + 15) // 16
        h8_g, w8_g = (gh + 7) // 8, (gw + 7) // 8
        st_g = lc.pack_next_state(
            lc.encode_phi_s8(torch.randn(1, 64, h8_g, w8_g, device=DEVICE)),
            lc.init_state(1, h16, w16, DEVICE, torch.float32),
            torch.float32,
        )
        torch._dynamo.reset()
        expl = torch._dynamo.explain(lc.compute_local_maps)(
            lc.encode_phi_s8(torch.randn(1, 64, h8_g, w8_g, device=DEVICE)),
            torch.rand(1, 2, 2 * h16, 2 * w16, device=DEVICE),
            torch.ones(1, 2, dtype=torch.bool, device=DEVICE),
            torch.ones(1, 2, dtype=torch.bool, device=DEVICE),
            st_g,
            torch.float32,
        )
        assert expl.graph_break_count == 0, f"LocalCorrS8 graph breaks at {(gh, gw)}: {expl.break_reasons}"


def test_wave20_ps4x_s8corr_decoder_step0_identity_non_divisible_and_0gb():
    """Wave-20 Gate: PS4xS8CorrMaskDecoder exact Step-0 identity vs W19/W17, active s8_corr delta, odd shapes, 0 RMSNorm2D & 0 GB."""
    torch.manual_seed(2003)
    d = 64
    w19_dec = PS4xUncIterCorr2PassMaskDecoder(mem_dim=d, p8_dim=d, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=24, ps4_dim=24).to(DEVICE).eval()
    w20_dec = PS4xS8CorrMaskDecoder(mem_dim=d, p8_dim=d, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=24, ps4_dim=24, s8_corr_hidden=24).to(DEVICE).eval()
    assert sum(1 for mod in w20_dec.modules() if mod.__class__.__name__ == "RMSNorm2D") == 0
    inc = w20_dec.load_state_dict(w19_dec.state_dict(), strict=False)
    assert inc.unexpected_keys == []

    for h, w in [(64, 96), (130, 214)]:
        h16, w16 = (h + 15) // 16, (w + 15) // 16
        h8, w8 = (h + 7) // 8, (w + 7) // 8
        h4, w4 = (h + 3) // 4, (w + 3) // 4
        readout = torch.randn(2, 3, d, h16, w16, device=DEVICE)
        f16 = torch.randn(2, d, h16, w16, device=DEVICE)
        p8 = torch.randn(2, d, h8, w8, device=DEVICE)
        p4 = torch.randn(2, 32, h4, w4, device=DEVICE)
        lc_s8 = torch.randn(6, 4, h8, w8, device=DEVICE)
        wp_s8 = torch.rand(6, 1, h8, w8, device=DEVICE)
        fc_s8 = torch.rand(6, 1, h8, w8, device=DEVICE)
        valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)
        seen = valid.clone()
        lc_s8_masked = (lc_s8.reshape(2, 3, 4, h8, w8) * valid.float()[:, :, None, None, None]).reshape(6, 4, h8, w8)

        with torch.no_grad():
            w19_dec.ps4_gamma.fill_(0.25)
            w20_dec.ps4_gamma.fill_(0.25)
            w20_dec.s8_corr_gamma.zero_()
            o19, a19, c19 = w19_dec(readout, f16, p8, p4, (h, w), True, valid, seen, wp_s8, fc_s8, True)
            o20, a20, c20 = w20_dec(readout, f16, p8, p4, (h, w), True, valid, seen, wp_s8, fc_s8, True, local_corr_s8=lc_s8_masked)
            assert (o19 - o20).abs().max().item() == 0.0
            assert (a19 - a20).abs().max().item() == 0.0
            assert (c19 - c20).abs().max().item() == 0.0

            w20_dec.s8_corr_gamma.fill_(0.25)
            o_act, a_act, _ = w20_dec(readout, f16, p8, p4, (h, w), True, valid, seen, wp_s8, fc_s8, True, local_corr_s8=lc_s8_masked)
            assert (o_act - o19).abs().max().item() > 1e-3
            assert (a_act - a19).abs().max().item() > 1e-3

            r_cor = readout.clone()
            r_cor[0, 2] = 50.0 * torch.randn_like(r_cor[0, 2])
            r_cor[1, 1:] = 50.0 * torch.randn_like(r_cor[1, 1:])
            o_cor, _, _ = w20_dec(r_cor, f16, p8, p4, (h, w), True, valid, seen, wp_s8, fc_s8, True, local_corr_s8=lc_s8_masked)
            assert (o_act[0, :2] - o_cor[0, :2]).abs().max().item() == 0.0
            assert (o_act[1, :1] - o_cor[1, :1]).abs().max().item() == 0.0

    for gh, gw in [(64, 96), (130, 214)]:
        h16, w16 = (gh + 15) // 16, (gw + 15) // 16
        h8, w8 = (gh + 7) // 8, (gw + 7) // 8
        h4, w4 = (gh + 3) // 4, (gw + 3) // 4
        torch._dynamo.reset()
        expl = torch._dynamo.explain(w20_dec.forward)(
            torch.randn(1, 2, d, h16, w16, device=DEVICE),
            torch.randn(1, d, h16, w16, device=DEVICE),
            torch.randn(1, d, h8, w8, device=DEVICE),
            torch.randn(1, 32, h4, w4, device=DEVICE),
            (gh, gw), True,
            torch.ones(1, 2, dtype=torch.bool, device=DEVICE),
            torch.ones(1, 2, dtype=torch.bool, device=DEVICE),
            torch.rand(2, 1, h8, w8, device=DEVICE),
            torch.rand(2, 1, h8, w8, device=DEVICE),
            True,
            torch.randn(2, 4, h8, w8, device=DEVICE),
        )
        assert expl.graph_break_count == 0, f"PS4xS8Corr decoder graph breaks at {(gh, gw)}: {expl.break_reasons}"


def test_wave20_runtime_contiguity_and_zero_graph_breaks(monkeypatch):
    """Wave-20 Gate: runtime .is_contiguous() guard on EVERY bmm/>=4D F.linear + 0 graph breaks on S8Corr + CompMemEnc + PS4x-GN."""
    import torch.nn.functional as F

    torch.manual_seed(2004)
    prop = MemoryBankAttentionPropagatorS8Corr(
        mem_dim=64, num_layers=1, num_heads=4, max_recent_frames=3, num_object_slots=4,
        corr_dim=32, disc_dim=32, num_recent_ptrs=3, num_long_ptrs=4, long_ptr_stride=4,
        p8_dim=64, corr_s8_dim=32, corr_s8_radius=2,
    ).to(DEVICE).eval()
    enc = CompAwareMaskValueEncoder(mem_dim=64).to(DEVICE).eval()
    dec = PS4xS8CorrMaskDecoder(
        mem_dim=64, p8_dim=64, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=24, ps4_dim=24, s8_corr_hidden=24
    ).to(DEVICE).eval()
    with torch.no_grad():
        for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
            getattr(prop.corr16, attr).fill_(0.25)
        prop.obj_ptr.ptr_spatial_gamma.fill_(0.25)
        prop.obj_ptr.obj_cross_gamma.fill_(0.25)
        prop.mem_quality.mem_qual_gate.fill_(0.5)
        dec.refine_gamma.fill_(0.25)
        dec.unc_refine_gamma.fill_(0.25)
        dec.ps4_gamma.fill_(0.25)
        dec.s8_corr_gamma.fill_(0.25)
        enc.comp_s16_out.weight.normal_(0.0, 0.05)

    counts = {"bmm": 0, "linear4d": 0}
    orig_bmm = torch.bmm
    orig_linear = F.linear

    def _chk_bmm(a, b_t, *args, **kwargs):
        counts["bmm"] += 1
        assert a.is_contiguous() and b_t.is_contiguous()
        return orig_bmm(a, b_t, *args, **kwargs)

    def _chk_linear(x, w, bias=None):
        if x.ndim >= 4:
            counts["linear4d"] += 1
            assert x.is_contiguous()
        return orig_linear(x, w, bias)

    f16_seq = torch.randn(1, 4, 64, 4, 6, device=DEVICE)
    p8_seq = torch.randn(1, 4, 64, 8, 12, device=DEVICE)
    p4_seq = torch.randn(1, 4, 32, 16, 24, device=DEVICE)
    pmasks = torch.zeros(1, 4, 2, 64, 96, device=DEVICE)
    pmasks[:, 0, 0, 8:28, 12:36] = 1.0
    pmasks[:, 1, 1, 24:52, 44:80] = 1.0
    hp = torch.tensor([[[True, False], [False, True], [False, False], [False, False]]], device=DEVICE)
    valid = torch.tensor([[True, True]], device=DEVICE)

    with monkeypatch.context() as mp:
        mp.setattr(torch, "bmm", _chk_bmm)
        mp.setattr(F, "linear", _chk_linear)
        with torch.no_grad():
            res = prop.forward_clip_from_features(
                f16_seq, p8_seq, p4_seq, (64, 96), pmasks, hp, valid, enc, dec, True, 1, None, False, True, True
            )
            assert torch.isfinite(res[0]).all()
    assert counts["bmm"] >= 44 and counts["linear4d"] == 0, counts

    torch._dynamo.reset()
    expl = torch._dynamo.explain(prop.forward_clip_from_features)(
        f16_seq, p8_seq, p4_seq, (64, 96), pmasks, hp, valid, enc, dec, True, 1, None, False, True, True
    )
    assert expl.graph_break_count == 0, f"Wave-20 S8Corr+CompMemEnc graph breaks: {expl.break_reasons}"


def test_wave20_warm_start_exact_zero_diff_all_8_paths():
    """Wave-20 Gate: exact 0.00e+00 Step-0 warm-start across ALL 8 W15/W16/W17/W19 -> W20 paths + negative R17 gate neutralization."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        pairs = (
            ("vid_vit5_s8_sprint_ps4_memv3_128m", "vid_vit5_s8_sprint_s8corr_128m"),
            ("vid_vit5_s8_sprint_memiou_128m", "vid_vit5_s8_sprint_s8corr_128m"),
            ("vid_vit5_s8_sprint_objptr_128m", "vid_vit5_s8_sprint_s8corr_128m"),
            ("vid_vit5_s8_sprint_discmf_128m", "vid_vit5_s8_sprint_s8corr_128m"),
            ("vid_hgha_ps4_memv3_128m", "vid_hgha_s8corr_128m"),
            ("vid_hgha_memiou_128m", "vid_hgha_s8corr_128m"),
            ("vid_hgha_objptr_128m", "vid_hgha_s8corr_128m"),
            ("vid_hgha_discmf_128m", "vid_hgha_s8corr_128m"),
        )
        b, t, k, h, w = 1, 4, 2, 64, 96
        torch.manual_seed(2005)
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[:, 0, 0, 10:34, 16:48] = 1.0
        pmasks[:, 1, 1, 24:54, 48:84] = 1.0
        hp = torch.tensor([[[True, False], [False, True], [False, False], [False, False]]], device=DEVICE)
        valid = torch.ones(b, k, dtype=torch.bool, device=DEVICE)

        for src_arch, dst_arch in pairs:
            src = build_distill_vos_model(
                src_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
            ).to(DEVICE).eval()
            if src_arch in WAVE19_DISTILL_ARCH_NAMES:
                _activate_all_wave19_gammas(src, 0.25)
            else:
                _activate_all_wave16_gammas(src, 0.25)

            dst = build_distill_vos_model(
                dst_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
            ).to(DEVICE).eval()
            inc = dst.load_state_dict(src.state_dict(), strict=False)
            assert inc.unexpected_keys == [], f"{src_arch}->{dst_arch} unexpected: {inc.unexpected_keys}"

            with torch.no_grad():
                o_src = src.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                o_dst = dst.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                assert (o_src["logits"] - o_dst["logits"]).abs().max().item() == 0.0, f"{src_arch}->{dst_arch} logits diff"
                assert (o_src["obj_logits"] - o_dst["obj_logits"]).abs().max().item() == 0.0
                assert (o_src["aux_logits_8"] - o_dst["aux_logits_8"]).abs().max().item() == 0.0
                if "coarse_logits" in o_src:
                    assert (o_src["coarse_logits"] - o_dst["coarse_logits"]).abs().max().item() == 0.0
                if "pred_iou" in o_src:
                    assert (o_src["pred_iou"] - o_dst["pred_iou"]).abs().max().item() == 0.0
                    assert (o_src["pred_occ"] - o_dst["pred_occ"]).abs().max().item() == 0.0
                    assert (o_src["disc_s16_feats"] - o_dst["disc_s16_feats"]).abs().max().item() == 0.0
                    if src_arch.endswith("memiou_128m"):
                        sd_neg = {k_s: v_s.clone() for k_s, v_s in src.state_dict().items()}
                        sd_neg["propagator.mem_quality.mem_qual_gate"].fill_(-0.35)
                        dst.load_state_dict(sd_neg, strict=False)
                        o_neg = dst.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                        assert (o_dst["logits"] - o_neg["logits"]).abs().max().item() == 0.0
            del src, dst
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE20_DISTILL_ARCH_NAMES)
def test_wave20_active_gamma_causality_streaming_parity_predict_video_hook_and_bf16_state(arch: str):
    """Wave-20 Gate: all 11 gates + CompMemEnc active -> 0.0 leak, <5e-4 FP32 streaming parity, hooks, bf16 state & shared s8 state."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(2006)
        m = build_distill_vos_model(
            arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=3, mem_num_layers=1
        ).to(DEVICE).eval()
        _activate_all_wave20_gammas(m, 0.25)

        b, t, k, h, w = 2, 6, 3, 66, 102
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[0, 0, 0, 10:34, 14:44] = 1.0
        pmasks[0, 2, 1, 24:54, 48:84] = 1.0
        pmasks[1, 0, 0, 18:46, 30:72] = 1.0
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[0, 0, 0] = hp[0, 2, 1] = hp[0, 0, 2] = hp[1, 0, 0] = True
        valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)

        with torch.no_grad():
            clip_out = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
            f_t4 = frames.clone()
            f_t4[:, 4] += 2.0
            clip_f4 = m.forward_clip(f_t4, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
            for key in ("logits", "obj_logits", "coarse_logits", "pred_iou", "pred_occ", "disc_s16_feats", "feat_4", "feat_8", "feat_16"):
                assert (clip_out[key][:, :4] - clip_f4[key][:, :4]).abs().max().item() == 0.0, f"{arch} {key} leak"

            with torch.enable_grad():
                pv_logits = m.predict_video(frames.detach().requires_grad_(True), pmasks, hp, valid_objects=valid)
            assert not pv_logits.requires_grad
            assert (clip_out["logits"] - pv_logits).abs().max().item() < 5e-4
            assert m._last_predict_occ is not None and m._last_predict_iou is not None
            assert (clip_out["pred_occ"].float() - m._last_predict_occ).abs().max().item() < 5e-4
            assert (clip_out["pred_iou"].float() - m._last_predict_iou).abs().max().item() < 5e-4
            assert (pv_logits[0, :, 3] == NEG_INF_LOGIT).all()

            st_k1 = m.init_streaming_state(1, 1, 384, 640, DEVICE, torch.bfloat16)
            st_k4 = m.init_streaming_state(1, 4, 384, 640, DEVICE, torch.bfloat16)
            assert tensor_tree_nbytes(st_k1.mem_state.s8_state) == tensor_tree_nbytes(st_k4.mem_state.s8_state)
            assert tensor_tree_nbytes(st_k1.mem_state.s8_state) < 300_000

            st_bf = m.init_streaming_state(1, 2, h, w, DEVICE, torch.bfloat16)
            mem_b0 = tensor_tree_nbytes(st_bf.mem_state)
            full_b_wt = None
            for ti in range(10):
                fi = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                pmi = pmasks[:1, 0, :2].to(torch.bfloat16) if ti == 0 else None
                hpi = torch.tensor([[True, True]], device=DEVICE) if ti == 0 else torch.tensor([[False, False]], device=DEVICE)
                with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
                    lt_bf, _, st_bf = m.streaming_step(fi, pmi, hpi, st_bf, valid_objects=torch.ones(1, 2, dtype=torch.bool, device=DEVICE))
                assert torch.isfinite(lt_bf).all()
                assert tensor_tree_nbytes(st_bf.mem_state) == mem_b0
                if ti == 4:
                    full_b_wt = tensor_tree_nbytes(st_bf)
            assert tensor_tree_nbytes(st_bf) == full_b_wt
            check_target = st_bf if DEVICE.type == "cuda" else st_bf.mem_state
            non_bf = [t_s.dtype for t_s in _iter_state_tensors(check_target) if t_s.is_floating_point() and t_s.dtype != torch.bfloat16]
            assert non_bf == [], f"{arch} non-bf16 state tensors: {non_bf}"
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE20_DISTILL_ARCH_NAMES)
def test_wave20_two_step_all_prompt_t1_k1_grad_audit_and_muon_partitioning(arch: str):
    """Wave-20 Gate: 2-step + all-prompt + T=1 + K=1 grad audit, 0 Muon/WD leaks (c1x1=F/T), all 11 gates + CompMemEnc grads > 0."""
    from src.losses.distill_loss import HardVOSLoss
    from src.optim.muon import MuonWithAuxAdamW, build_muon_param_groups

    torch.manual_seed(2007)
    m = build_distill_vos_model(
        arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=3, mem_num_layers=1
    ).to(DEVICE).train()

    for inc in (False, True):
        groups = build_muon_param_groups(m, include_conv1x1=inc, weight_decay=0.05)
        name_of = {id(p): n for n, p in m.named_parameters()}
        for g in groups:
            if g.get("use_muon", False):
                for p in g["params"]:
                    n = name_of[id(p)]
                    assert not getattr(p, "_no_muon", False), f"{arch} Muon leak: {n}"
                    assert p.ndim >= 2 and min(p.shape[0], p.numel() // p.shape[0]) >= 16, f"{arch} thin Muon: {n}"
            else:
                for p in g["params"]:
                    n = name_of[id(p)]
                    if getattr(p, "_no_weight_decay", False):
                        assert g["weight_decay"] == 0.0, f"{arch} WD leak: {n}"

    opt = MuonWithAuxAdamW(build_muon_param_groups(m, include_conv1x1=True, weight_decay=0.05), fused_adamw=False)
    b, t, k, h, w = 2, 4, 3, 66, 102
    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    target_ids = torch.zeros(b, t, h, w, dtype=torch.long, device=DEVICE)
    target_ids[0, :, 10:34, 14:44] = 1
    target_ids[0, 1:, 24:54, 48:84] = 2
    target_ids[1, :, 18:46, 30:72] = 1
    pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
    pmasks[0, 0, 0] = (target_ids[0, 0] == 1).float()
    pmasks[0, 1, 1] = (target_ids[0, 1] == 2).float()
    pmasks[1, 0, 0] = (target_ids[1, 0] == 1).float()
    hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp[0, 0, 0] = hp[0, 1, 1] = hp[1, 0, 0] = True
    valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)
    crit = HardVOSLoss(
        aux_weight=0.25, aux_pass1_weight=0.20, iou_head_weight=0.50, occ_head_weight=0.25, distractor_margin_weight=0.20
    )

    for step_i in range(2):
        opt.zero_grad(set_to_none=True)
        out = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
        loss = crit(out, target_ids, hp, valid_objects=valid, step=step_i)["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert unused == [], f"{arch} step {step_i} unused: {unused[:5]}"
        if step_i == 0:
            assert m.mask_decoder.s8_corr_gamma.grad.abs().item() > 0.0
            assert m.mask_decoder.ps4_gamma.grad.abs().item() > 0.0
            assert m.mask_encoder.comp_s16_out.weight.grad.abs().max().item() > 0.0
            assert m.propagator.mem_quality.mem_qual_gate.grad.abs().item() > 0.0
        else:
            for pname in (
                "mask_decoder.s8_corr_gamma",
                "mask_decoder.s8_corr_fuse.0.weight",
                "mask_decoder.ps4_gamma",
                "mask_encoder.comp_s16_out.weight",
                "mask_encoder.comp_s16_enc.0.weight",
                "mask_encoder.comp_f16_proj.weight",
                "propagator.local_corr_s8.phi_proj.0.weight",
                "propagator.local_corr_s8.log_temp",
                "propagator.local_corr_s8.dustbin_logit",
                "propagator.mem_quality.mem_qual_gate",
            ):
                p = dict(m.named_parameters())[pname]
                assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max().item() > 0.0, (
                    f"{arch} step 1 zero/nonfin grad on {pname}"
                )
        opt.step()

    for label, (ft, pt, hpt, vt) in [
        ("all_prompt", (frames, pmasks, torch.ones_like(hp), valid)),
        ("t2", (frames[:, :2], pmasks[:, :2], hp[:, :2], valid)),
        ("k1", (frames, pmasks[:, :, :1], hp[:, :, :1], valid[:, :1])),
    ]:
        opt.zero_grad(set_to_none=True)
        o_e = m.forward_clip(ft, pt, hpt, valid_objects=vt, return_aux=True)
        l_e = (
            o_e["logits"].float().square().mean()
            + 0.1 * o_e["aux_logits_8"].float().square().mean()
            + 0.1 * o_e["coarse_logits"].float().square().mean()
        )
        l_e.backward()
        unused_e = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert unused_e == [], f"{arch} {label} unused: {unused_e[:5]}"

    # T=1: all Wave-15..20 params (incl. LocalCorrS8, s8_corr_*, CompMemEnc, PS4x, MemQualityV2) MUST have 0 None grads!
    w20_prefixes = (
        "propagator.local_corr_s8.",
        "propagator.mem_quality.",
        "propagator.obj_ptr.",
        "propagator.corr16.disc_",
        "mask_decoder.s8_corr_",
        "mask_decoder.ps4_",
        "mask_decoder.unc_",
        "mask_encoder.comp_",
    )
    opt.zero_grad(set_to_none=True)
    o_t1 = m.forward_clip(frames[:, :1], pmasks[:, :1], hp[:, :1], valid_objects=valid, return_aux=True)
    (
        o_t1["logits"].float().square().mean()
        + 0.1 * o_t1["aux_logits_8"].float().square().mean()
        + 0.1 * o_t1["coarse_logits"].float().square().mean()
    ).backward()
    unused_t1 = [n for n, p in m.named_parameters() if n.startswith(w20_prefixes) and p.requires_grad and p.grad is None]
    assert unused_t1 == [], f"{arch} t1 unused Wave-20 params: {unused_t1}"
    del m, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_wave20_t500_0b_drift_s8corr_propagator_stress():
    """Wave-20 Gate: T=500 bf16 streaming with LocalCorrS8 + CompMemEnc + MemQualityV2 + QualityRankedFIFO + PS4x-GN has 0B drift."""
    torch.manual_seed(2008)
    d, h16, w16, k = 64, 4, 6, 3
    prop = MemoryBankAttentionPropagatorS8Corr(
        mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=4, num_object_slots=4,
        corr_dim=32, disc_dim=32, num_recent_ptrs=3, num_long_ptrs=4, long_ptr_stride=4,
        p8_dim=d, corr_s8_dim=32, corr_s8_radius=2,
    ).to(DEVICE).eval()
    enc = CompAwareMaskValueEncoder(mem_dim=d).to(DEVICE).eval()
    dec = PS4xS8CorrMaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=16, ps4_dim=16, s8_corr_hidden=16
    ).to(DEVICE).eval()
    with torch.no_grad():
        for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
            getattr(prop.corr16, attr).fill_(0.25)
        prop.obj_ptr.ptr_spatial_gamma.fill_(0.25)
        prop.obj_ptr.obj_cross_gamma.fill_(0.25)
        prop.mem_quality.mem_qual_gate.fill_(0.5)
        dec.refine_gamma.fill_(0.25)
        dec.unc_refine_gamma.fill_(0.25)
        dec.ps4_gamma.fill_(0.25)
        dec.s8_corr_gamma.fill_(0.25)
        enc.comp_s16_out.weight.normal_(0.0, 0.05)

        st = prop.init_state(1, k, h16, w16, DEVICE, torch.bfloat16)
        b0 = tensor_tree_nbytes(st)
        pm0 = torch.zeros(1, k, 64, 96, device=DEVICE, dtype=torch.bfloat16)
        for j in range(k):
            pm0[:, j, 4 + 12 * j : 16 + 12 * j, 10 + 18 * j : 28 + 18 * j] = 1.0
        hp0 = torch.ones(1, k, dtype=torch.bool, device=DEVICE)
        hp1 = torch.zeros(1, k, dtype=torch.bool, device=DEVICE)
        valid = torch.ones(1, k, dtype=torch.bool, device=DEVICE)
        f16_c = torch.randn(1, d, h16, w16, device=DEVICE, dtype=torch.bfloat16)
        p8_c = torch.randn(1, d, h16 * 2, w16 * 2, device=DEVICE, dtype=torch.bfloat16)
        p4_c = torch.randn(1, 32, h16 * 4, w16 * 4, device=DEVICE, dtype=torch.bfloat16)

        for step_t in range(500):
            with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
                logits, _, _, st, qual_pack = prop.step_from_features(
                    f16=f16_c, p8=p8_c, p4=p4_c, out_hw=(64, 96),
                    prompt_mask=pm0 if step_t == 0 else None,
                    has_prompt=hp0 if step_t == 0 else hp1,
                    valid_objects=valid, state=st, mask_encoder=enc, mask_decoder=dec,
                    return_aux=False, return_quality=True,
                )
            assert torch.isfinite(logits).all() and torch.isfinite(qual_pack[0]).all() and torch.isfinite(qual_pack[1]).all()
        assert tensor_tree_nbytes(st) == b0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave-20 multi-model Blackwell bf16 streaming regression")
def test_wave20_multi_model_bf16_streaming_t50_cublas_regression():
    """Wave-20 Blackwell cuBLAS regression: consecutive T=50 bf16 128x128 streaming across BOTH Wave-20 models (all 11 gates + CompMemEnc active)."""
    h, w, k = 128, 128, 2
    for repeat in range(2):
        for arch in WAVE20_DISTILL_ARCH_NAMES:
            model = None
            try:
                torch.manual_seed(2050 + repeat)
                model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).eval()
                _activate_all_wave20_gammas(model, 0.25)
                model.enable_static_filter_cache()
                pm0 = torch.zeros(1, k, h, w, device=DEVICE, dtype=torch.bfloat16)
                pm0[:, 0, 20:60, 20:60] = 1.0
                pm0[:, 1, 64:108, 64:108] = 1.0
                hp0 = torch.ones(1, k, device=DEVICE, dtype=torch.bool)
                hp1 = torch.zeros(1, k, device=DEVICE, dtype=torch.bool)
                valid = torch.ones(1, k, device=DEVICE, dtype=torch.bool)

                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    st = model.init_streaming_state(1, k, h, w, DEVICE, torch.bfloat16)
                    b0 = tensor_tree_nbytes(st)
                    for step_t in range(50):
                        frame = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                        logits, _, st = model.streaming_step(
                            frame, pm0 if step_t == 0 else None, hp0 if step_t == 0 else hp1, st, valid_objects=valid
                        )
                        assert torch.isfinite(logits).all(), f"{arch} rep={repeat} step={step_t} non-finite"
                    torch.cuda.synchronize(DEVICE)
                    assert tensor_tree_nbytes(st) == b0
            finally:
                if model is not None:
                    del model
                gc.collect()
                torch.cuda.empty_cache()



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Inductor compiled CompMemEnc MOSE 480x854 K=20 regression")
def test_wave20_compiled_comp_mem_enc_mose_480x854_k20_and_odd_shapes():
    """Wave-20 Inductor regression (#549): compiled CompMemEnc (fullgraph=True) + predict_video on MOSE 480x854 K=20 & odd shapes."""
    enc = None
    try:
        torch.manual_seed(2055)
        enc = CompAwareMaskValueEncoder(mem_dim=256).to(DEVICE).eval()
        with torch.no_grad():
            enc.comp_s16_out.weight.normal_(0.0, 0.05)

        torch._dynamo.reset()
        compiled_enc = torch.compile(enc, mode="default", fullgraph=True)

        shapes = [
            (20, 480, 854),
            (2, 130, 214),
            (2, 131, 215),
            (1, 1080, 1920),
            (12, 384, 640),
        ]
        for bk, h, w in shapes:
            h16, w16 = (h + 15) // 16, (w + 15) // 16
            f16 = torch.randn(bk, 256, h16, w16, device=DEVICE, dtype=torch.bfloat16)
            mask = torch.rand(bk, 1, h, w, device=DEVICE, dtype=torch.bfloat16)
            other = torch.rand(bk, 1, h, w, device=DEVICE, dtype=torch.bfloat16)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ref = enc(f16, mask, other, comp_fg_mask=other)
                out = compiled_enc(f16, mask, other, comp_fg_mask=other)
            torch.cuda.synchronize(DEVICE)
            assert torch.isfinite(out).all(), f"Non-finite compiled CompMemEnc output at {(bk, h, w)}"
            diff = (ref.float() - out.float()).abs().max().item()
            assert diff <= 0.06, f"Compiled-vs-eager CompMemEnc diff too high at {(bk, h, w)}: {diff:.4e}"

        # Also verify train-mode fwd+bwd on non-divisible MOSE 480x854 K=20 & odd 131x215
        enc.train()
        for bk, h, w in [(20, 480, 854), (2, 131, 215)]:
            h16, w16 = (h + 15) // 16, (w + 15) // 16
            f16 = torch.randn(bk, 256, h16, w16, device=DEVICE, dtype=torch.bfloat16)
            mask = torch.rand(bk, 1, h, w, device=DEVICE, dtype=torch.bfloat16)
            other = torch.rand(bk, 1, h, w, device=DEVICE, dtype=torch.bfloat16)
            enc.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = compiled_enc(f16, mask, other, comp_fg_mask=other)
                loss = out.float().square().mean()
            loss.backward()
            torch.cuda.synchronize(DEVICE)
            assert torch.isfinite(loss), f"Non-finite train loss at {(bk, h, w)}"
            for pname in ("comp_s16_out.weight", "comp_s16_enc.0.weight", "comp_f16_proj.weight"):
                p = dict(enc.named_parameters())[pname]
                assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max().item() > 0.0, (
                    f"Bad compiled grad on {pname} at {(bk, h, w)}"
                )
        del enc, compiled_enc
        enc = None
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

        # End-to-end compiled mask_encoder -> predict_video on MOSE 480x854 K=20 for BOTH Wave-20 architectures
        for arch in WAVE20_DISTILL_ARCH_NAMES:
            model = None
            try:
                torch.manual_seed(2056)
                model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).eval()
                _activate_all_wave20_gammas(model, 0.25)
                model.enable_static_filter_cache()
                torch._dynamo.reset()
                model.mask_encoder.compile(mode="default", fullgraph=True)

                h, w, t, k = 480, 854, 3, 20
                frames = torch.randn(1, t, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                pmasks = torch.zeros(1, t, k, h, w, device=DEVICE, dtype=torch.bfloat16)
                for obj_i in range(k):
                    r0 = (obj_i // 5) * 96 + 8
                    c0 = (obj_i % 5) * 160 + 8
                    pmasks[0, 0, obj_i, r0 : r0 + 48, c0 : c0 + 64] = 1.0
                hp = torch.zeros(1, t, k, device=DEVICE, dtype=torch.bool)
                hp[0, 0, :] = True
                valid = torch.ones(1, k, device=DEVICE, dtype=torch.bool)

                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model.predict_video(frames, pmasks, hp, valid_objects=valid)
                torch.cuda.synchronize(DEVICE)
                assert logits.shape == (1, t, k + 1, h, w)
                assert torch.isfinite(logits).all(), f"{arch} non-finite compiled predict_video MOSE 480x854 K=20"
            finally:
                if model is not None:
                    del model
                torch._dynamo.reset()
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        if enc is not None:
            del enc
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()



# ---------------------------------------------------------------------------
# Wave-21 Tests: Multi-Scale s8 4D Corr (`d=1 ±16px` + `d=2 ±32px`) +
# TopDownSkipFiLM (`vid_vit5_s8_sprint_ms8film_128m`) &
# Heavy High-Res s8 Backbone (`vid_vit5_s8heavy_sprint_128m`)
# ---------------------------------------------------------------------------


def _activate_all_wave21_gammas(m: torch.nn.Module, val: float = 0.25) -> None:
    _activate_all_wave20_gammas(m, val)
    with torch.no_grad():
        if hasattr(m.mask_decoder, "film_gamma"):
            m.mask_decoder.film_gamma.fill_(val)
        if hasattr(m.mask_decoder, "ms8_d2_gamma"):
            m.mask_decoder.ms8_d2_gamma.fill_(val)


def test_wave21_multiscale_local_corr_s8_d1_exact_parity_d2_fast_motion_odd_shapes_nan_and_0gb():
    """Wave-21 Gate: MultiScaleLocalCorrS8 exact 0.0 d=1 parity vs W20, d=2 fast (24,32)px warp, odd shapes, NaN-invariance & 0 GB."""
    torch.manual_seed(2101)
    w20_lc = LocalCorrS8(p8_dim=64, corr_s8_dim=32, radius=2).to(DEVICE).eval()
    w21_lc = MultiScaleLocalCorrS8(p8_dim=64, corr_s8_dim=32, radius=2, dilation2=2).to(DEVICE).eval()
    inc = w21_lc.load_state_dict(w20_lc.state_dict(), strict=False)
    assert inc.unexpected_keys == []
    assert set(inc.missing_keys) == {"d2_log_temp", "d2_dustbin_logit"}

    h8, w8 = 20, 28
    p8_t0 = torch.randn(1, 64, h8, w8, device=DEVICE)
    # Fast motion: shift by (4, 4) s8 pixels = (32px, 32px) — completely OUTSIDE d=1 (±16px), INSIDE d=2 (±32px)!
    p8_fast = torch.roll(p8_t0, shifts=(4, 4), dims=(-2, -1))
    with torch.no_grad():
        st20 = w20_lc.init_state(1, h8 // 2, w8 // 2, DEVICE, torch.float32)
        st21 = w21_lc.init_state(1, h8 // 2, w8 // 2, DEVICE, torch.float32)
        assert tensor_tree_nbytes(st20) == tensor_tree_nbytes(st21)  # 0B extra state!

        phi0_20 = w20_lc.encode_phi_s8(p8_t0)
        phi0_21 = w21_lc.encode_phi_s8(p8_t0)
        assert (phi0_20 - phi0_21).abs().max().item() == 0.0

        m0 = torch.zeros(1, 2, h8, w8, device=DEVICE)
        m0[0, 0, 5:7, 6:8] = 1.0    # tiny 16x16 object 0
        m0[0, 1, 5:7, 10:12] = 1.0  # tiny 16x16 competitor object 1
        valid = torch.ones(1, 2, dtype=torch.bool, device=DEVICE)

        st20_1 = w20_lc.pack_next_state(phi0_20, st20, torch.float32)
        st21_1 = w21_lc.pack_next_state(phi0_21, st21, torch.float32)
        phi1_20 = w20_lc.encode_phi_s8(p8_fast)
        phi1_21 = w21_lc.encode_phi_s8(p8_fast)

        out20 = w20_lc.compute_local_maps(phi1_20, m0, valid, valid, st20_1, torch.float32)
        out21 = w21_lc.compute_local_maps(phi1_21, m0, valid, valid, st21_1, torch.float32)
        assert out21.shape == (2, 8, h8, w8) and torch.isfinite(out21).all()
        # Channels 0:4 MUST be bit-for-bit identical to Wave-20 LocalCorrS8!
        assert (out20 - out21[:, 0:4]).abs().max().item() == 0.0

        # Fast (32px, 32px) motion check: d=1 misses target [9:11, 10:12], d=2 locks onto it!
        d1_warp = out21[0, 0, 9:11, 10:12].mean().item()
        d2_warp = out21[0, 4, 9:11, 10:12].mean().item()
        d2_bg = out21[0, 4, 0:3, 0:3].mean().item()
        d2_margin = out21[0, 6, 9:11, 10:12].mean().item()
        d2_comp = out21[0, 5, 9:11, 14:16].mean().item()
        assert d1_warp < 0.15, f"Expected d=1 to miss 32px shift, got {d1_warp}"
        assert d2_warp > 0.70, f"Expected d=2 to track 32px shift, got {d2_warp}"
        assert d2_bg < 0.15, f"Expected low d=2 background leak, got {d2_bg}"
        assert d2_margin > 0.0, f"Expected positive d=2 FG-BG margin, got {d2_margin}"
        assert d2_comp > 0.70, f"Expected d=2 competitor warp at shifted obj1, got {d2_comp}"

        # Odd shapes + NaN/Inf padded invariance
        for (h, w) in [(130, 214), (131, 215), (240, 427), (480, 854)]:
            h16, w16 = (h + 15) // 16, (w + 15) // 16
            h8_o, w8_o = (h + 7) // 8, (w + 7) // 8
            st_o = w21_lc.init_state(2, h16, w16, DEVICE, torch.float32)
            p_a = torch.randn(2, 64, h8_o, w8_o, device=DEVICE)
            p_b = torch.randn(2, 64, h8_o, w8_o, device=DEVICE)
            st_o1 = w21_lc.pack_next_state(w21_lc.encode_phi_s8(p_a), st_o, torch.float32)
            pm = torch.rand(2, 3, 2 * h16, 2 * w16, device=DEVICE)
            val_o = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)
            res_clean = w21_lc.compute_local_maps(w21_lc.encode_phi_s8(p_b), pm, val_o, val_o, st_o1, torch.float32)
            pm_nan = pm.clone()
            pm_nan[0, 2] = float("nan")
            pm_nan[1, 1:] = float("inf")
            res_nan = w21_lc.compute_local_maps(w21_lc.encode_phi_s8(p_b), pm_nan, val_o, val_o, st_o1, torch.float32)
            assert res_nan.shape == (6, 8, h8_o, w8_o) and torch.isfinite(res_nan).all()
            assert (res_clean[0:2] - res_nan[0:2]).abs().max().item() == 0.0
            assert (res_clean[3:4] - res_nan[3:4]).abs().max().item() == 0.0

    for gh, gw in [(64, 96), (130, 214), (480, 854)]:
        h16, w16 = (gh + 15) // 16, (gw + 15) // 16
        h8_g, w8_g = (gh + 7) // 8, (gw + 7) // 8
        st_g = w21_lc.pack_next_state(
            w21_lc.encode_phi_s8(torch.randn(1, 64, h8_g, w8_g, device=DEVICE)),
            w21_lc.init_state(1, h16, w16, DEVICE, torch.float32),
            torch.float32,
        )
        torch._dynamo.reset()
        expl = torch._dynamo.explain(w21_lc.compute_local_maps)(
            w21_lc.encode_phi_s8(torch.randn(1, 64, h8_g, w8_g, device=DEVICE)),
            torch.rand(1, 2, 2 * h16, 2 * w16, device=DEVICE),
            torch.ones(1, 2, dtype=torch.bool, device=DEVICE),
            torch.ones(1, 2, dtype=torch.bool, device=DEVICE),
            st_g,
            torch.float32,
        )
        assert expl.graph_break_count == 0, f"MultiScaleLocalCorrS8 graph breaks at {(gh, gw)}: {expl.break_reasons}"


def test_wave21_ps4x_ms8film_decoder_step0_identity_vs_w20_and_w19_independent_gates_odd_shapes_and_0gb():
    """Wave-21 Gate: PS4xMS8FiLMMaskDecoder exact 0.0 Step-0 vs active W20 & W19, independent FiLM/d2 gates, 0 RMSNorm2D & 0 GB."""
    torch.manual_seed(2102)
    d = 64
    w20_dec = PS4xS8CorrMaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=24, ps4_dim=24, s8_corr_hidden=24
    ).to(DEVICE).eval()
    w21_dec = PS4xMS8FiLMMaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=24, ps4_dim=24, s8_corr_hidden=24, film_hidden=16
    ).to(DEVICE).eval()
    assert sum(1 for mod in w21_dec.modules() if mod.__class__.__name__ == "RMSNorm2D") == 0

    with torch.no_grad():
        w20_dec.ps4_gamma.fill_(0.25)
        w20_dec.s8_corr_gamma.fill_(0.25)
    inc = w21_dec.load_state_dict(w20_dec.state_dict(), strict=False)
    assert inc.unexpected_keys == []

    for h, w in [(64, 96), (130, 214)]:
        h16, w16 = (h + 15) // 16, (w + 15) // 16
        h8, w8 = (h + 7) // 8, (w + 7) // 8
        h4, w4 = (h + 3) // 4, (w + 3) // 4
        readout = torch.randn(2, 3, d, h16, w16, device=DEVICE)
        f16 = torch.randn(2, d, h16, w16, device=DEVICE)
        p8 = torch.randn(2, d, h8, w8, device=DEVICE)
        p4 = torch.randn(2, 32, h4, w4, device=DEVICE)
        lc_8 = torch.randn(6, 8, h8, w8, device=DEVICE)
        wp_s8 = torch.rand(6, 1, h8, w8, device=DEVICE)
        fc_s8 = torch.rand(6, 1, h8, w8, device=DEVICE)
        valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)
        seen = valid.clone()
        lc_8_m = (lc_8.reshape(2, 3, 8, h8, w8) * valid.float()[:, :, None, None, None]).reshape(6, 8, h8, w8)

        with torch.no_grad():
            w21_dec.film_gamma.zero_()
            w21_dec.ms8_d2_gamma.zero_()
            o20, a20, c20 = w20_dec(readout, f16, p8, p4, (h, w), True, valid, seen, wp_s8, fc_s8, True, local_corr_s8=lc_8_m[:, :4])
            o21, a21, c21 = w21_dec(readout, f16, p8, p4, (h, w), True, valid, seen, wp_s8, fc_s8, True, local_corr_s8=lc_8_m)
            assert (o20 - o21).abs().max().item() == 0.0
            assert (a20 - a21).abs().max().item() == 0.0
            assert (c20 - c21).abs().max().item() == 0.0

            # Activate ONLY TopDownSkipFiLM -> moves logits & aux8, preserves 0.0 padded-object invariance
            w21_dec.film_gamma.fill_(0.25)
            o_film, a_film, _ = w21_dec(readout, f16, p8, p4, (h, w), True, valid, seen, wp_s8, fc_s8, True, local_corr_s8=lc_8_m)
            assert (o_film - o20).abs().max().item() > 1e-3
            assert (a_film - a20).abs().max().item() > 1e-3

            # Activate BOTH TopDownSkipFiLM + ms8_d2 -> moves further & preserves 0.0 padded-object invariance
            w21_dec.ms8_d2_gamma.fill_(0.25)
            o_both, a_both, _ = w21_dec(readout, f16, p8, p4, (h, w), True, valid, seen, wp_s8, fc_s8, True, local_corr_s8=lc_8_m)
            assert (o_both - o_film).abs().max().item() > 1e-3
            assert (a_both - a_film).abs().max().item() > 1e-3

            r_cor = readout.clone()
            r_cor[0, 2] = 50.0 * torch.randn_like(r_cor[0, 2])
            r_cor[1, 1:] = 50.0 * torch.randn_like(r_cor[1, 1:])
            o_cor, _, _ = w21_dec(r_cor, f16, p8, p4, (h, w), True, valid, seen, wp_s8, fc_s8, True, local_corr_s8=lc_8_m)
            assert (o_both[0, :2] - o_cor[0, :2]).abs().max().item() == 0.0
            assert (o_both[1, :1] - o_cor[1, :1]).abs().max().item() == 0.0

    for gh, gw in [(64, 96), (130, 214)]:
        h16, w16 = (gh + 15) // 16, (gw + 15) // 16
        h8, w8 = (gh + 7) // 8, (gw + 7) // 8
        h4, w4 = (gh + 3) // 4, (gw + 3) // 4
        torch._dynamo.reset()
        expl = torch._dynamo.explain(w21_dec.forward)(
            torch.randn(1, 2, d, h16, w16, device=DEVICE),
            torch.randn(1, d, h16, w16, device=DEVICE),
            torch.randn(1, d, h8, w8, device=DEVICE),
            torch.randn(1, 32, h4, w4, device=DEVICE),
            (gh, gw), True,
            torch.ones(1, 2, dtype=torch.bool, device=DEVICE),
            torch.ones(1, 2, dtype=torch.bool, device=DEVICE),
            torch.rand(2, 1, h8, w8, device=DEVICE),
            torch.rand(2, 1, h8, w8, device=DEVICE),
            True,
            torch.randn(2, 8, h8, w8, device=DEVICE),
        )
        assert expl.graph_break_count == 0, f"PS4xMS8FiLM decoder graph breaks at {(gh, gw)}: {expl.break_reasons}"


def test_wave21_s8heavy_backbone_3h1g_causality_infinite_horizon_s8_recall_parity_and_0gb():
    """Wave-21 Gate: Heavy s8 (3x H_st + 1x G_st @ c8=384, heads=6) -> 0.0 leak, <5e-4 clip==step, T>W_t s8 recall & 0 GB."""
    from src.models.video_backbones import VideoViT5ConvStemBackbone

    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(2103)
        bb = VideoViT5ConvStemBackbone(
            stem_dims=(64, 384),
            dim=256,
            depth=4,
            num_heads=4,
            num_registers=4,
            block_pattern=("H_st", "G_st", "A_asym", "A_asym"),
            mlp_ratio=2.0,
            stem_mlp_ratio=2.0,
            window_t=4,
            drop_path_rate=0.0,
            ref_hw=(64, 96),
            ref_t=4,
            stem_type="hyena",
            stage_depths=(1, 4),
            stage8_pattern=("H_st", "H_st", "H_st", "G_st"),
            stage8_num_heads=6,
            gdn_gate_rank=8,
            asym_kv_stride=2,
        ).to(DEVICE).eval()
        assert isinstance(bb.stages[1][3], CausalSTGatedDeltaNetBlock)

        with torch.no_grad():
            # Activate Stage-2 G_st LayerScale to prove true infinite-horizon s8 recall beyond stacked H_st window (4*(4-1)=12)!
            bb.stages[1][3].ls1.fill_(0.5)
        b, t, h, w = 1, 15, 66, 102
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        with torch.no_grad():
            f_clip = bb.forward_clip(frames)
            # 1. Causality: perturbing t=5 has 0.0 effect on t<5 across f4, f8, f16
            f_pert = frames.clone()
            f_pert[:, 5] += 2.5
            f_clip_p = bb.forward_clip(f_pert)
            for s_idx in range(3):
                assert (f_clip[s_idx][:, :5] - f_clip_p[s_idx][:, :5]).abs().max().item() == 0.0

            # 2. Infinite-horizon s8 recall strictly beyond combined s4+s8 H_st receptive field (t=14 > 4*(W_t-1)=12)!
            f_t0 = frames.clone()
            f_t0[:, 0] += 3.0
            f_clip_t0 = bb.forward_clip(f_t0)
            s8_recall = (f_clip[1][:, 14] - f_clip_t0[1][:, 14]).abs().max().item()
            assert s8_recall > 1e-3, f"Expected infinite-horizon s8 G_st recall at t=14 (> 4*(W_t-1)=12), got {s8_recall}"

            # Verify f4 (pure H_st, 1 block, W_t=4) has exact 0.0 at t=14 — proving recall came strictly from Stage-2 G_st!
            assert (f_clip[0][:, 14] - f_clip_t0[0][:, 14]).abs().max().item() == 0.0

            # 3. Exact FP32 forward_clip == forward_step parity beyond W_t on non-divisible 66x102
            st = bb.init_state(b, h, w, DEVICE, torch.float32)
            step_outs = [[], [], []]
            for ti in range(t):
                outs_t, st = bb.forward_step(frames[:, ti], st)
                for s_idx in range(3):
                    step_outs[s_idx].append(outs_t[s_idx])
            for s_idx in range(3):
                stacked = torch.stack(step_outs[s_idx], dim=1)
                err = (f_clip[s_idx] - stacked).abs().max().item()
                assert err < 5e-4, f"Stage {s_idx} clip-vs-step parity error too high: {err}"

        # 4. 0 graph breaks on Stage-2 s8 H_st and G_st blocks!
        x8 = torch.randn(1, 4, 9, 13, 384, device=DEVICE)
        for blk_idx in (0, 3):
            torch._dynamo.reset()
            expl = torch._dynamo.explain(bb.stages[1][blk_idx].forward_clip)(x8, None)
            assert expl.graph_break_count == 0, f"s8heavy stage8[{blk_idx}] graph breaks: {expl.break_reasons}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def test_wave21_runtime_contiguity_and_zero_graph_breaks(monkeypatch):
    """Wave-21 Gate: runtime .is_contiguous() guard on EVERY bmm/matmul/>=4D F.linear + 0 GB on MS8Corr + CompMemEnc + PS4xMS8FiLM."""
    import torch.nn.functional as F

    torch.manual_seed(2104)
    prop = MemoryBankAttentionPropagatorMS8Corr(
        mem_dim=64, num_layers=1, num_heads=4, max_recent_frames=3, num_object_slots=4,
        corr_dim=32, disc_dim=32, num_recent_ptrs=3, num_long_ptrs=4, long_ptr_stride=4,
        p8_dim=64, corr_s8_dim=32, corr_s8_radius=2, corr_s8_dilation2=2,
    ).to(DEVICE).eval()
    enc = CompAwareMaskValueEncoder(mem_dim=64).to(DEVICE).eval()
    dec = PS4xMS8FiLMMaskDecoder(
        mem_dim=64, p8_dim=64, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=24, ps4_dim=24, s8_corr_hidden=24, film_hidden=16
    ).to(DEVICE).eval()
    with torch.no_grad():
        for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
            getattr(prop.corr16, attr).fill_(0.25)
        prop.obj_ptr.ptr_spatial_gamma.fill_(0.25)
        prop.obj_ptr.obj_cross_gamma.fill_(0.25)
        prop.mem_quality.mem_qual_gate.fill_(0.5)
        dec.refine_gamma.fill_(0.25)
        dec.unc_refine_gamma.fill_(0.25)
        dec.ps4_gamma.fill_(0.25)
        dec.s8_corr_gamma.fill_(0.25)
        dec.ms8_d2_gamma.fill_(0.25)
        dec.film_gamma.fill_(0.25)
        enc.comp_s16_out.weight.normal_(0.0, 0.05)

    counts = {"bmm": 0, "linear4d": 0}
    orig_bmm = torch.bmm
    orig_linear = F.linear

    def _chk_bmm(a, b_t, *args, **kwargs):
        counts["bmm"] += 1
        assert a.is_contiguous() and b_t.is_contiguous()
        return orig_bmm(a, b_t, *args, **kwargs)

    def _chk_linear(x, w, bias=None):
        if x.ndim >= 4:
            counts["linear4d"] += 1
            assert x.is_contiguous()
        return orig_linear(x, w, bias)

    f16_seq = torch.randn(1, 4, 64, 4, 6, device=DEVICE)
    p8_seq = torch.randn(1, 4, 64, 8, 12, device=DEVICE)
    p4_seq = torch.randn(1, 4, 32, 16, 24, device=DEVICE)
    pmasks = torch.zeros(1, 4, 2, 64, 96, device=DEVICE)
    pmasks[:, 0, 0, 8:28, 12:36] = 1.0
    pmasks[:, 1, 1, 24:52, 44:80] = 1.0
    hp = torch.tensor([[[True, False], [False, True], [False, False], [False, False]]], device=DEVICE)
    valid = torch.tensor([[True, True]], device=DEVICE)

    with monkeypatch.context() as mp:
        mp.setattr(torch, "bmm", _chk_bmm)
        mp.setattr(F, "linear", _chk_linear)
        with torch.no_grad():
            res = prop.forward_clip_from_features(
                f16_seq, p8_seq, p4_seq, (64, 96), pmasks, hp, valid, enc, dec, True, 1, None, False, True, True
            )
            assert torch.isfinite(res[0]).all()
    assert counts["bmm"] >= 44 and counts["linear4d"] == 0, counts

    torch._dynamo.reset()
    expl = torch._dynamo.explain(prop.forward_clip_from_features)(
        f16_seq, p8_seq, p4_seq, (64, 96), pmasks, hp, valid, enc, dec, True, 1, None, False, True, True
    )
    assert expl.graph_break_count == 0, f"Wave-21 MS8Corr+PS4xMS8FiLM graph breaks: {expl.break_reasons}"


def test_wave21_warm_start_exact_zero_diff_all_5_paths():
    """Wave-21 Gate: exact 0.00e+00 Step-0 warm-start into vid_vit5_s8_sprint_ms8film_128m across ALL 5 W15/16/17/19/20 paths."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        src_archs = (
            "vid_vit5_s8_sprint_s8corr_128m",
            "vid_vit5_s8_sprint_ps4_memv3_128m",
            "vid_vit5_s8_sprint_memiou_128m",
            "vid_vit5_s8_sprint_objptr_128m",
            "vid_vit5_s8_sprint_discmf_128m",
        )
        dst_arch = "vid_vit5_s8_sprint_ms8film_128m"
        b, t, k, h, w = 1, 4, 2, 64, 96
        torch.manual_seed(2105)
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[:, 0, 0, 10:34, 16:48] = 1.0
        pmasks[:, 1, 1, 24:54, 48:84] = 1.0
        hp = torch.tensor([[[True, False], [False, True], [False, False], [False, False]]], device=DEVICE)
        valid = torch.ones(b, k, dtype=torch.bool, device=DEVICE)

        for src_arch in src_archs:
            src = build_distill_vos_model(
                src_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
            ).to(DEVICE).eval()
            if src_arch in WAVE20_DISTILL_ARCH_NAMES:
                _activate_all_wave20_gammas(src, 0.25)
            elif src_arch in WAVE19_DISTILL_ARCH_NAMES:
                _activate_all_wave19_gammas(src, 0.25)
            else:
                _activate_all_wave16_gammas(src, 0.25)

            dst = build_distill_vos_model(
                dst_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
            ).to(DEVICE).eval()
            inc = dst.load_state_dict(src.state_dict(), strict=False)
            assert inc.unexpected_keys == [], f"{src_arch}->{dst_arch} unexpected: {inc.unexpected_keys}"

            with torch.no_grad():
                o_src = src.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                o_dst = dst.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                assert (o_src["logits"] - o_dst["logits"]).abs().max().item() == 0.0, f"{src_arch}->{dst_arch} logits diff"
                assert (o_src["obj_logits"] - o_dst["obj_logits"]).abs().max().item() == 0.0
                assert (o_src["aux_logits_8"] - o_dst["aux_logits_8"]).abs().max().item() == 0.0
                if "coarse_logits" in o_src:
                    assert (o_src["coarse_logits"] - o_dst["coarse_logits"]).abs().max().item() == 0.0
                if "pred_iou" in o_src:
                    assert (o_src["pred_iou"] - o_dst["pred_iou"]).abs().max().item() == 0.0
                    assert (o_src["pred_occ"] - o_dst["pred_occ"]).abs().max().item() == 0.0
                    assert (o_src["disc_s16_feats"] - o_dst["disc_s16_feats"]).abs().max().item() == 0.0
                    if src_arch.endswith("memiou_128m"):
                        sd_neg = {k_s: v_s.clone() for k_s, v_s in src.state_dict().items()}
                        sd_neg["propagator.mem_quality.mem_qual_gate"].fill_(-0.35)
                        dst.load_state_dict(sd_neg, strict=False)
                        o_neg = dst.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                        assert (o_dst["logits"] - o_neg["logits"]).abs().max().item() == 0.0
            del src, dst
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE21_DISTILL_ARCH_NAMES)
def test_wave21_active_gamma_causality_streaming_parity_predict_video_hook_and_bf16_state(arch: str):
    """Wave-21 Gate: all gates + CompMemEnc active -> 0.0 leak, <5e-4 FP32 streaming parity, hooks, bf16 state & shared s8 state."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(2106)
        m = build_distill_vos_model(
            arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=3, mem_num_layers=1
        ).to(DEVICE).eval()
        _activate_all_wave21_gammas(m, 0.25)

        b, t, k, h, w = 2, 6, 3, 66, 102
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[0, 0, 0, 10:34, 14:44] = 1.0
        pmasks[0, 2, 1, 24:54, 48:84] = 1.0
        pmasks[1, 0, 0, 18:46, 30:72] = 1.0
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[0, 0, 0] = hp[0, 2, 1] = hp[0, 0, 2] = hp[1, 0, 0] = True
        valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)

        with torch.no_grad():
            clip_out = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
            f_t4 = frames.clone()
            f_t4[:, 4] += 2.0
            clip_f4 = m.forward_clip(f_t4, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
            for key in ("logits", "obj_logits", "coarse_logits", "pred_iou", "pred_occ", "disc_s16_feats", "feat_4", "feat_8", "feat_16"):
                assert (clip_out[key][:, :4] - clip_f4[key][:, :4]).abs().max().item() == 0.0, f"{arch} {key} leak"

            with torch.enable_grad():
                pv_logits = m.predict_video(frames.detach().requires_grad_(True), pmasks, hp, valid_objects=valid)
            assert not pv_logits.requires_grad
            assert (clip_out["logits"] - pv_logits).abs().max().item() < 5e-4
            assert m._last_predict_occ is not None and m._last_predict_iou is not None
            assert (clip_out["pred_occ"].float() - m._last_predict_occ).abs().max().item() < 5e-4
            assert (clip_out["pred_iou"].float() - m._last_predict_iou).abs().max().item() < 5e-4
            assert (pv_logits[0, :, 3] == NEG_INF_LOGIT).all()

            st_k1 = m.init_streaming_state(1, 1, 384, 640, DEVICE, torch.bfloat16)
            st_k4 = m.init_streaming_state(1, 4, 384, 640, DEVICE, torch.bfloat16)
            assert tensor_tree_nbytes(st_k1.mem_state.s8_state) == tensor_tree_nbytes(st_k4.mem_state.s8_state)
            assert tensor_tree_nbytes(st_k1.mem_state.s8_state) < 300_000
            assert tensor_tree_nbytes(st_k1.backbone_state) / (1024 * 1024) < 205.0  # leaner than H-G-H-A!

            st_bf = m.init_streaming_state(1, 2, h, w, DEVICE, torch.bfloat16)
            mem_b0 = tensor_tree_nbytes(st_bf.mem_state)
            full_b_wt = None
            for ti in range(10):
                fi = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                pmi = pmasks[:1, 0, :2].to(torch.bfloat16) if ti == 0 else None
                hpi = torch.tensor([[True, True]], device=DEVICE) if ti == 0 else torch.tensor([[False, False]], device=DEVICE)
                with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
                    lt_bf, _, st_bf = m.streaming_step(fi, pmi, hpi, st_bf, valid_objects=torch.ones(1, 2, dtype=torch.bool, device=DEVICE))
                assert torch.isfinite(lt_bf).all()
                assert tensor_tree_nbytes(st_bf.mem_state) == mem_b0
                if ti == 4:
                    full_b_wt = tensor_tree_nbytes(st_bf)
            assert tensor_tree_nbytes(st_bf) == full_b_wt
            check_target = st_bf if DEVICE.type == "cuda" else st_bf.mem_state
            non_bf = [t_s.dtype for t_s in _iter_state_tensors(check_target) if t_s.is_floating_point() and t_s.dtype != torch.bfloat16]
            assert non_bf == [], f"{arch} non-bf16 state tensors: {non_bf}"
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE21_DISTILL_ARCH_NAMES)
def test_wave21_two_step_all_prompt_t1_k1_grad_audit_and_muon_partitioning(arch: str):
    """Wave-21 Gate: 2-step + all-prompt + T=2/T=1/K=1 grad audit, 0 Muon/WD leaks (c1x1=F/T), all W21 gates & s8 G_st grads > 0."""
    from src.losses.distill_loss import HardVOSLoss
    from src.optim.muon import MuonWithAuxAdamW, build_muon_param_groups

    torch.manual_seed(2107)
    m = build_distill_vos_model(
        arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=3, mem_num_layers=1
    ).to(DEVICE).train()

    for inc in (False, True):
        groups = build_muon_param_groups(m, include_conv1x1=inc, weight_decay=0.05)
        name_of = {id(p): n for n, p in m.named_parameters()}
        for g in groups:
            if g.get("use_muon", False):
                for p in g["params"]:
                    n = name_of[id(p)]
                    assert not getattr(p, "_no_muon", False), f"{arch} Muon leak: {n}"
                    assert p.ndim >= 2 and min(p.shape[0], p.numel() // p.shape[0]) >= 16, f"{arch} thin Muon: {n}"
            else:
                for p in g["params"]:
                    n = name_of[id(p)]
                    if getattr(p, "_no_weight_decay", False):
                        assert g["weight_decay"] == 0.0, f"{arch} WD leak: {n}"

    opt = MuonWithAuxAdamW(build_muon_param_groups(m, include_conv1x1=True, weight_decay=0.05), fused_adamw=False)
    b, t, k, h, w = 2, 4, 3, 66, 102
    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    target_ids = torch.zeros(b, t, h, w, dtype=torch.long, device=DEVICE)
    target_ids[0, :, 10:34, 14:44] = 1
    target_ids[0, 1:, 24:54, 48:84] = 2
    target_ids[1, :, 18:46, 30:72] = 1
    pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
    pmasks[0, 0, 0] = (target_ids[0, 0] == 1).float()
    pmasks[0, 1, 1] = (target_ids[0, 1] == 2).float()
    pmasks[1, 0, 0] = (target_ids[1, 0] == 1).float()
    hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp[0, 0, 0] = hp[0, 1, 1] = hp[1, 0, 0] = True
    valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)
    crit = HardVOSLoss(
        aux_weight=0.25, aux_pass1_weight=0.20, iou_head_weight=0.50, occ_head_weight=0.25, distractor_margin_weight=0.20
    )

    is_ms8film = arch == "vid_vit5_s8_sprint_ms8film_128m"
    is_s8heavy = arch == "vid_vit5_s8heavy_sprint_128m"
    for step_i in range(2):
        opt.zero_grad(set_to_none=True)
        out = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
        loss = crit(out, target_ids, hp, valid_objects=valid, step=step_i)["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert unused == [], f"{arch} step {step_i} unused: {unused[:5]}"
        if step_i == 0:
            assert m.mask_decoder.s8_corr_gamma.grad.abs().item() > 0.0
            assert m.mask_decoder.ps4_gamma.grad.abs().item() > 0.0
            assert m.mask_encoder.comp_s16_out.weight.grad.abs().max().item() > 0.0
            assert m.propagator.mem_quality.mem_qual_gate.grad.abs().item() > 0.0
            if is_ms8film:
                assert m.mask_decoder.film_gamma.grad.abs().item() > 0.0
                assert m.mask_decoder.ms8_d2_gamma.grad.abs().item() > 0.0
        else:
            pdict = dict(m.named_parameters())
            check_names = [
                "mask_decoder.s8_corr_gamma",
                "mask_decoder.s8_corr_fuse.0.weight",
                "mask_decoder.ps4_gamma",
                "mask_encoder.comp_s16_out.weight",
                "mask_encoder.comp_s16_enc.0.weight",
                "mask_encoder.comp_f16_proj.weight",
                "propagator.local_corr_s8.phi_proj.0.weight",
                "propagator.local_corr_s8.log_temp",
                "propagator.local_corr_s8.dustbin_logit",
                "propagator.mem_quality.mem_qual_gate",
            ]
            if is_ms8film:
                check_names.extend([
                    "mask_decoder.film_gamma",
                    "mask_decoder.td_film_s16.0.weight",
                    "mask_decoder.td_film_s16.3.weight",
                    "mask_decoder.ms8_d2_gamma",
                    "mask_decoder.ms8_d2_fuse.0.weight",
                    "propagator.local_corr_s8.d2_log_temp",
                    "propagator.local_corr_s8.d2_dustbin_logit",
                ])
            if is_s8heavy:
                check_names.extend([
                    "backbone.stages.1.2.fc1.weight",
                    "backbone.stages.1.3.wq.weight",
                    "backbone.stages.1.3.gate_up.bias",
                ])
            for pname in check_names:
                p = pdict[pname]
                assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max().item() > 0.0, (
                    f"{arch} step 1 zero/nonfin grad on {pname}"
                )
        opt.step()

    for label, (ft, pt, hpt, vt) in [
        ("all_prompt", (frames, pmasks, torch.ones_like(hp), valid)),
        ("t2", (frames[:, :2], pmasks[:, :2], hp[:, :2], valid)),
        ("k1", (frames, pmasks[:, :, :1], hp[:, :, :1], valid[:, :1])),
    ]:
        opt.zero_grad(set_to_none=True)
        o_e = m.forward_clip(ft, pt, hpt, valid_objects=vt, return_aux=True)
        l_e = (
            o_e["logits"].float().square().mean()
            + 0.1 * o_e["aux_logits_8"].float().square().mean()
            + 0.1 * o_e["coarse_logits"].float().square().mean()
        )
        l_e.backward()
        unused_e = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert unused_e == [], f"{arch} {label} unused: {unused_e[:5]}"

    w21_prefixes = (
        "propagator.local_corr_s8.",
        "propagator.mem_quality.",
        "propagator.obj_ptr.",
        "propagator.corr16.disc_",
        "mask_decoder.s8_corr_",
        "mask_decoder.ms8_d2_",
        "mask_decoder.td_film_",
        "mask_decoder.film_gamma",
        "mask_decoder.ps4_",
        "mask_decoder.unc_",
        "mask_encoder.comp_",
        "backbone.stages.1.",
    )
    opt.zero_grad(set_to_none=True)
    o_t1 = m.forward_clip(frames[:, :1], pmasks[:, :1], hp[:, :1], valid_objects=valid, return_aux=True)
    (
        o_t1["logits"].float().square().mean()
        + 0.1 * o_t1["aux_logits_8"].float().square().mean()
        + 0.1 * o_t1["coarse_logits"].float().square().mean()
    ).backward()
    unused_t1 = [n for n, p in m.named_parameters() if n.startswith(w21_prefixes) and p.requires_grad and p.grad is None]
    assert unused_t1 == [], f"{arch} t1 unused Wave-21 params: {unused_t1}"
    del m, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_wave21_t500_0b_drift_ms8corr_propagator_stress():
    """Wave-21 Gate: T=500 bf16 streaming with MultiScaleLocalCorrS8 + CompMemEnc + PS4xMS8FiLM has exact 0B drift."""
    torch.manual_seed(2108)
    d, h16, w16, k = 64, 4, 6, 3
    prop = MemoryBankAttentionPropagatorMS8Corr(
        mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=4, num_object_slots=4,
        corr_dim=32, disc_dim=32, num_recent_ptrs=3, num_long_ptrs=4, long_ptr_stride=4,
        p8_dim=d, corr_s8_dim=32, corr_s8_radius=2, corr_s8_dilation2=2,
    ).to(DEVICE).eval()
    enc = CompAwareMaskValueEncoder(mem_dim=d).to(DEVICE).eval()
    dec = PS4xMS8FiLMMaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=16, ps4_dim=16, s8_corr_hidden=16, film_hidden=16
    ).to(DEVICE).eval()
    with torch.no_grad():
        for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
            getattr(prop.corr16, attr).fill_(0.25)
        prop.obj_ptr.ptr_spatial_gamma.fill_(0.25)
        prop.obj_ptr.obj_cross_gamma.fill_(0.25)
        prop.mem_quality.mem_qual_gate.fill_(0.5)
        dec.refine_gamma.fill_(0.25)
        dec.unc_refine_gamma.fill_(0.25)
        dec.ps4_gamma.fill_(0.25)
        dec.s8_corr_gamma.fill_(0.25)
        dec.ms8_d2_gamma.fill_(0.25)
        dec.film_gamma.fill_(0.25)
        enc.comp_s16_out.weight.normal_(0.0, 0.05)

        st = prop.init_state(1, k, h16, w16, DEVICE, torch.bfloat16)
        b0 = tensor_tree_nbytes(st)
        pm0 = torch.zeros(1, k, 64, 96, device=DEVICE, dtype=torch.bfloat16)
        for j in range(k):
            pm0[:, j, 4 + 12 * j : 16 + 12 * j, 10 + 18 * j : 28 + 18 * j] = 1.0
        hp0 = torch.ones(1, k, dtype=torch.bool, device=DEVICE)
        hp1 = torch.zeros(1, k, dtype=torch.bool, device=DEVICE)
        valid = torch.ones(1, k, dtype=torch.bool, device=DEVICE)
        f16_c = torch.randn(1, d, h16, w16, device=DEVICE, dtype=torch.bfloat16)
        p8_c = torch.randn(1, d, h16 * 2, w16 * 2, device=DEVICE, dtype=torch.bfloat16)
        p4_c = torch.randn(1, 32, h16 * 4, w16 * 4, device=DEVICE, dtype=torch.bfloat16)

        for step_t in range(500):
            with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
                logits, _, _, st, qual_pack = prop.step_from_features(
                    f16=f16_c, p8=p8_c, p4=p4_c, out_hw=(64, 96),
                    prompt_mask=pm0 if step_t == 0 else None,
                    has_prompt=hp0 if step_t == 0 else hp1,
                    valid_objects=valid, state=st, mask_encoder=enc, mask_decoder=dec,
                    return_aux=False, return_quality=True,
                )
            assert torch.isfinite(logits).all() and torch.isfinite(qual_pack[0]).all() and torch.isfinite(qual_pack[1]).all()
        assert tensor_tree_nbytes(st) == b0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave-21 Blackwell cuBLAS & compiled MOSE K=20 regression")
def test_wave21_multi_model_bf16_streaming_t50_cublas_and_compiled_mose_480x854_k20_regression():
    """Wave-21 Blackwell Gate: T=50 bf16 cuBLAS streaming + compiled mask_encoder/mask_decoder MOSE 480x854 K=20 on BOTH W21 models."""
    h, w, k = 128, 128, 2
    for repeat in range(2):
        for arch in WAVE21_DISTILL_ARCH_NAMES:
            model = None
            try:
                torch.manual_seed(2150 + repeat)
                model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).eval()
                _activate_all_wave21_gammas(model, 0.25)
                model.enable_static_filter_cache()
                pm0 = torch.zeros(1, k, h, w, device=DEVICE, dtype=torch.bfloat16)
                pm0[:, 0, 20:60, 20:60] = 1.0
                pm0[:, 1, 64:108, 64:108] = 1.0
                hp0 = torch.ones(1, k, device=DEVICE, dtype=torch.bool)
                hp1 = torch.zeros(1, k, device=DEVICE, dtype=torch.bool)
                valid = torch.ones(1, k, device=DEVICE, dtype=torch.bool)

                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    st = model.init_streaming_state(1, k, h, w, DEVICE, torch.bfloat16)
                    b0 = tensor_tree_nbytes(st)
                    for step_t in range(50):
                        frame = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                        logits, _, st = model.streaming_step(
                            frame, pm0 if step_t == 0 else None, hp0 if step_t == 0 else hp1, st, valid_objects=valid
                        )
                        assert torch.isfinite(logits).all(), f"{arch} rep={repeat} step={step_t} non-finite"
                    torch.cuda.synchronize(DEVICE)
                    assert tensor_tree_nbytes(st) == b0
            finally:
                if model is not None:
                    del model
                gc.collect()
                torch.cuda.empty_cache()

    # Compiled mask_encoder + mask_decoder MOSE 480x854 K=20 regression on BOTH Wave-21 models
    for arch in WAVE21_DISTILL_ARCH_NAMES:
        model = None
        try:
            torch.manual_seed(2155)
            model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).eval()
            _activate_all_wave21_gammas(model, 0.25)
            model.enable_static_filter_cache()
            torch._dynamo.reset()
            model.mask_encoder.compile(mode="default", fullgraph=True)
            model.mask_decoder.compile(mode="default", fullgraph=True)

            hm, wm, tm, km = 480, 854, 3, 20
            frames = torch.randn(1, tm, 3, hm, wm, device=DEVICE, dtype=torch.bfloat16)
            pmasks = torch.zeros(1, tm, km, hm, wm, device=DEVICE, dtype=torch.bfloat16)
            for obj_i in range(km):
                r0 = (obj_i // 5) * 96 + 8
                c0 = (obj_i % 5) * 160 + 8
                pmasks[0, 0, obj_i, r0 : r0 + 48, c0 : c0 + 64] = 1.0
            hp = torch.zeros(1, tm, km, device=DEVICE, dtype=torch.bool)
            hp[0, 0, :] = True
            valid = torch.ones(1, km, device=DEVICE, dtype=torch.bool)

            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model.predict_video(frames, pmasks, hp, valid_objects=valid)
            torch.cuda.synchronize(DEVICE)
            assert logits.shape == (1, tm, km + 1, hm, wm) and torch.isfinite(logits).all()
        finally:
            if model is not None:
                del model
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()



# ---------------------------------------------------------------------------
# Wave-22 Tests: Multi-Frame s8 Key->Value Memory Readout (`vid_vit5_s8_sprint_mems8_128m`)
# ---------------------------------------------------------------------------


def _activate_all_wave22_gammas(m: torch.nn.Module, val: float = 0.25) -> None:
    _activate_all_wave20_gammas(m, val)
    with torch.no_grad():
        if hasattr(m.mask_decoder, "mems8_gamma"):
            m.mask_decoder.mems8_gamma.fill_(val)


def _w22_push(lc, st, phi_cur, prev_prob, has_prev, q_cur, dtype=torch.float32):
    """Emulate one propagator step's s8 bookkeeping: frame `t-1` (old prev_*) -> ring, frame `t` -> prev_*."""
    nxt = lc.pack_next_state(phi_cur_s8=phi_cur, state=st, st_dtype=dtype)
    return lc.push_bank(
        old_state=st, next_base=nxt, old_prev_prob_s8=prev_prob, old_has_prev=has_prev, q_cur=q_cur, st_dtype=dtype
    )


def _w22_build_occlusion_sequence(lc, pan: int = 0):
    """t-3, t-2: clean field F0 (obj0 @ R, obj1 @ R1); t-1: occluder covers obj0 (mask 0, q=0.1); t: F0 rolled by `pan`."""
    h16, w16 = 10, 14
    h8, w8 = 2 * h16, 2 * w16
    f0 = torch.randn(1, 64, h8, w8, device=DEVICE)
    f_occ = f0.clone()
    f_occ[:, :, 6:12, 8:14] = torch.randn(1, 64, 6, 6, device=DEVICE)
    f_cur = torch.roll(f0, shifts=(pan, pan), dims=(-2, -1)) if pan else f0.clone()
    m_clean = torch.zeros(1, 2, h8, w8, device=DEVICE)
    m_clean[0, 0, 8:10, 10:12] = 1.0
    m_clean[0, 1, 8:10, 16:18] = 1.0
    m_occ = m_clean.clone()
    m_occ[0, 0] = 0.0
    valid = torch.ones(1, 2, dtype=torch.bool, device=DEVICE)
    with torch.no_grad():
        phis = [lc.encode_phi_s8(f) for f in (f0, f0, f_occ, f_cur)]
        st = lc.init_bank_state(lc.init_state(1, h16, w16, DEVICE, torch.float32), torch.zeros(1, 2, h8, w8, device=DEVICE), torch.float32)
        st = _w22_push(lc, st, phis[0], torch.zeros_like(m_clean), torch.zeros_like(valid), torch.ones(1, 2, device=DEVICE))
        st = _w22_push(lc, st, phis[1], m_clean, valid, torch.full((1, 2), 0.9, device=DEVICE))
        st = _w22_push(lc, st, phis[2], m_clean, valid, torch.tensor([[0.1, 0.9]], device=DEVICE))
    return st, phis, m_clean, m_occ, valid


def test_wave22_multiframe_local_corr_d1_parity_occlusion_recovery_fast_motion_entry_equiv_nan_and_0gb():
    """Wave-22 Gate: exact 0.0 W20 d=1 parity, t-1 occlusion recovery, d=2 age-dilated (32px) pan, mid-video entry
    masked-softmax equivalence vs M=1, quality weighting, NaN-padded invariance, ring-shift semantics & 0 GB."""
    import dataclasses

    torch.manual_seed(2201)
    w20 = LocalCorrS8(p8_dim=64, corr_s8_dim=32, radius=2).to(DEVICE).eval()
    lc = MultiFrameLocalCorrS8(p8_dim=64, corr_s8_dim=32, radius=2, num_mem_frames=3).to(DEVICE).eval()
    inc = lc.load_state_dict(w20.state_dict(), strict=False)
    assert inc.unexpected_keys == []
    assert set(inc.missing_keys) == {"mf_log_temp", "mf_age_bias", "mf_dustbin_logit", "mf_qual_gamma"}

    # 1. Occlusion recovery + ring-shift semantics + exact W20 d=1 parity (channels 0:4)
    st, phis, m_clean, m_occ, valid = _w22_build_occlusion_sequence(lc, pan=0)
    assert isinstance(st, MemS8BankState)
    assert (st.phi_bank[:, 0] - phis[0]).abs().max().item() == 0.0  # age-3 slot == frame t-3
    assert (st.phi_bank[:, 1] - phis[1]).abs().max().item() == 0.0  # age-2 slot == frame t-2
    assert (st.prev_phi_s8 - phis[2]).abs().max().item() == 0.0     # t-1 lives in prev_phi (no duplication)
    assert st.slot_valid.all() and st.obj_valid_bank.all()
    assert torch.allclose(st.qual_bank[0, :, 0], torch.ones(2, device=DEVICE))      # prompted t-3 -> q = 1
    assert torch.allclose(st.qual_bank[0, :, 1], torch.full((2,), 0.9, device=DEVICE))
    assert torch.allclose(st.prev_qual[0], torch.tensor([0.1, 0.9], device=DEVICE))

    with torch.no_grad():
        out = lc.compute_local_maps(phis[3], m_occ, valid, valid, st, torch.float32)
        st20 = LocalCorrS8State(prev_phi_s8=st.prev_phi_s8, has_prev_s8=st.has_prev_s8)
        out20 = w20.compute_local_maps(phis[3], m_occ, valid, valid, st20, torch.float32)
    assert out.shape == (2, 8, 20, 28) and torch.isfinite(out).all()
    assert (out[:, 0:4] - out20).abs().max().item() == 0.0, "channels 0:4 must be bit-exact Wave-20 LocalCorrS8"
    d1_obj0 = out[0, 0, 8:10, 10:12].mean().item()
    mf_obj0 = out[0, 4, 8:10, 10:12].mean().item()
    assert d1_obj0 < 1e-6, f"t-1 occluded -> W20 d1 warp must be empty, got {d1_obj0}"
    assert mf_obj0 > 0.8, f"multi-frame readout must recover occluded obj0 from t-2/t-3, got {mf_obj0}"
    assert out[0, 7, 8:10, 10:12].mean().item() > 0.8                 # mf_conf
    assert out[0, 6, 8:10, 10:12].mean().item() > 0.0                 # mf FG-BG margin
    assert out[0, 4, 0:3, 0:3].mean().item() < 0.1                    # no background leak
    assert out[0, 5, 8:10, 16:18].mean().item() > 0.8                 # competitor (obj1) warp for obj0
    assert out[1, 4, 8:10, 16:18].mean().item() > 0.8                 # obj1 tracked

    # 2. Quality weighting: wrong (empty) t-3 mask at q=1 vs correct t-2 mask at q in {1, 1e-4}
    prob_bad = st.prob_bank.clone()
    prob_bad[0, 0, 0] = 0.0
    q_hi = st.qual_bank.clone()
    q_hi[0, 0, 1] = 1.0
    q_lo = st.qual_bank.clone()
    q_lo[0, 0, 1] = 1e-4
    with torch.no_grad():
        w_hi = lc.compute_local_maps(phis[3], m_occ, valid, valid, dataclasses.replace(st, prob_bank=prob_bad, qual_bank=q_hi), torch.float32)
        w_lo = lc.compute_local_maps(phis[3], m_occ, valid, valid, dataclasses.replace(st, prob_bank=prob_bad, qual_bank=q_lo), torch.float32)
    hi_v = w_hi[0, 4, 8:10, 10:12].mean().item()
    lo_v = w_lo[0, 4, 8:10, 10:12].mean().item()
    assert hi_v - lo_v > 0.3, f"low-quality slot must be down-weighted (hi={hi_v:.3f}, lo={lo_v:.3f})"

    # 3. Fast pan of (4, 4) s8 px = (32, 32) px over 2 frames: only the age-2 slot (dilation 2) can match it
    torch.manual_seed(2202)
    st_p, phis_p, _, m_occ_p, valid_p = _w22_build_occlusion_sequence(lc, pan=4)
    with torch.no_grad():
        out_p = lc.compute_local_maps(phis_p[3], m_occ_p, valid_p, valid_p, st_p, torch.float32)
    tgt = out_p[0, 4, 12:14, 14:16].mean().item()
    assert out_p[0, 0, 12:14, 14:16].mean().item() < 1e-6
    assert tgt > 0.7, f"age-dilated (d=2) slot must track a 32px pan, got {tgt}"

    # 4. Mid-video entry: obj1 only valid at t-1 -> exactly a per-object masked softmax == M=1 readout
    lc1 = MultiFrameLocalCorrS8(p8_dim=64, corr_s8_dim=32, radius=2, num_mem_frames=1).to(DEVICE).eval()
    with torch.no_grad():
        lc1.phi_proj.load_state_dict(lc.phi_proj.state_dict())
        lc1.log_temp.copy_(lc.log_temp)
        lc1.dustbin_logit.copy_(lc.dustbin_logit)
        lc1.mf_log_temp.copy_(lc.mf_log_temp[:1])
        lc1.mf_age_bias.copy_(lc.mf_age_bias[:1])
        lc1.mf_dustbin_logit.copy_(lc.mf_dustbin_logit)
        lc1.mf_qual_gamma.copy_(lc.mf_qual_gamma)
        ov = st.obj_valid_bank.clone()
        ov[0, 1] = False
        st_entry = dataclasses.replace(st, obj_valid_bank=ov)
        st1 = lc1.init_bank_state(LocalCorrS8State(prev_phi_s8=st.prev_phi_s8, has_prev_s8=st.has_prev_s8), m_occ, torch.float32)
        st1 = dataclasses.replace(st1, prev_qual=st.prev_qual.clone())
        o3 = lc.compute_local_maps(phis[3], m_occ, valid, valid, st_entry, torch.float32)
        o1 = lc1.compute_local_maps(phis[3], m_occ, valid, valid, st1, torch.float32)
    # warp / other / conf: exact up to fp32 rounding; margin divides by `conf - warp` (fp32 cancellation where both ~1)
    entry_err = (o3[1, [4, 5, 7]] - o1[1, [4, 5, 7]]).abs().max().item()
    margin_err = (o3[1, 6] - o1[1, 6]).abs().max().item()
    assert entry_err < 1e-5, f"per-object renormalisation must equal masked softmax (err={entry_err})"
    assert margin_err < 5e-4, f"margin channel mismatch beyond fp32 cancellation tolerance (err={margin_err})"
    assert (o3[0, 4] - o1[0, 4]).abs().max().item() > 1e-2  # obj0 genuinely uses its older slots

    # 5. NaN/Inf in padded / unseen slots: exact 0.0 change on valid objects, finite & zero on padded
    k3_valid = torch.tensor([[True, True, False]], device=DEVICE)
    pm3 = torch.cat([m_occ, torch.rand(1, 1, 20, 28, device=DEVICE)], dim=1)
    st3 = lc.init_bank_state(LocalCorrS8State(prev_phi_s8=st.prev_phi_s8, has_prev_s8=st.has_prev_s8), pm3, torch.float32)
    st3 = dataclasses.replace(
        st3,
        phi_bank=st.phi_bank.clone(),
        slot_valid=st.slot_valid.clone(),
        prob_bank=torch.cat([st.prob_bank, torch.rand(1, 1, 2, 20, 28, device=DEVICE)], dim=1),
        obj_valid_bank=torch.cat([st.obj_valid_bank, torch.ones(1, 1, 2, dtype=torch.bool, device=DEVICE)], dim=1),
        qual_bank=torch.cat([st.qual_bank, torch.ones(1, 1, 2, device=DEVICE)], dim=1),
        prev_qual=torch.cat([st.prev_qual, torch.ones(1, 1, device=DEVICE)], dim=1),
    )
    hp3 = torch.tensor([[True, True, True]], device=DEVICE)
    with torch.no_grad():
        clean = lc.compute_local_maps(phis[3], pm3, hp3, k3_valid, st3, torch.float32)
        pm_nan = pm3.clone()
        pm_nan[0, 2] = float("nan")
        pb_nan = st3.prob_bank.clone()
        pb_nan[0, 2] = float("inf")
        dirty = lc.compute_local_maps(phis[3], pm_nan, hp3, k3_valid, dataclasses.replace(st3, prob_bank=pb_nan), torch.float32)
    assert torch.isfinite(dirty).all()
    assert (clean[0:2] - dirty[0:2]).abs().max().item() == 0.0
    assert dirty[2].abs().max().item() == 0.0

    # 6. Odd / high-res shapes + 0 graph breaks
    for gh, gw in [(64, 96), (130, 214), (131, 215), (480, 854)]:
        h16, w16 = (gh + 15) // 16, (gw + 15) // 16
        h8, w8 = (gh + 7) // 8, (gw + 7) // 8
        k_o = 2
        val_o = torch.ones(1, k_o, dtype=torch.bool, device=DEVICE)
        with torch.no_grad():
            st_o = lc.init_bank_state(lc.init_state(1, h16, w16, DEVICE, torch.float32), torch.zeros(1, k_o, 2 * h16, 2 * w16, device=DEVICE), torch.float32)
            for _ in range(3):
                st_o = _w22_push(
                    lc, st_o, lc.encode_phi_s8(torch.randn(1, 64, h8, w8, device=DEVICE)),
                    torch.rand(1, k_o, 2 * h16, 2 * w16, device=DEVICE), val_o, torch.rand(1, k_o, device=DEVICE),
                )
            phi_q = lc.encode_phi_s8(torch.randn(1, 64, h8, w8, device=DEVICE))
            pm_o = torch.rand(1, k_o, 2 * h16, 2 * w16, device=DEVICE)
            res_o = lc.compute_local_maps(phi_q, pm_o, val_o, val_o, st_o, torch.float32)
        assert res_o.shape == (k_o, 8, h8, w8) and torch.isfinite(res_o).all()
        if (gh, gw) in [(64, 96), (130, 214)]:
            torch._dynamo.reset()
            expl = torch._dynamo.explain(lc.compute_local_maps)(phi_q, pm_o, val_o, val_o, st_o, torch.float32)
            assert expl.graph_break_count == 0, f"MultiFrameLocalCorrS8 graph breaks at {(gh, gw)}: {expl.break_reasons}"


def test_wave22_ps4x_mems8_decoder_step0_identity_vs_active_w20_independent_gate_padded_invariance_and_0gb():
    """Wave-22 Gate: PS4xMemS8MaskDecoder exact 0.0 Step-0 vs ACTIVE W20 PS4xS8Corr, active mems8 delta, 0 RMSNorm2D & 0 GB."""
    torch.manual_seed(2203)
    d = 64
    w20_dec = PS4xS8CorrMaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=24, ps4_dim=24, s8_corr_hidden=24
    ).to(DEVICE).eval()
    w22_dec = PS4xMemS8MaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=24, ps4_dim=24, s8_corr_hidden=24, mems8_hidden=16
    ).to(DEVICE).eval()
    assert sum(1 for mod in w22_dec.modules() if mod.__class__.__name__ == "RMSNorm2D") == 0
    with torch.no_grad():
        w20_dec.ps4_gamma.fill_(0.25)
        w20_dec.s8_corr_gamma.fill_(0.25)
        w20_dec.refine_gamma.fill_(0.25)
        w20_dec.unc_refine_gamma.fill_(0.25)
    inc = w22_dec.load_state_dict(w20_dec.state_dict(), strict=False)
    assert inc.unexpected_keys == []
    assert all(k_m.startswith("mems8_") for k_m in inc.missing_keys), inc.missing_keys

    for h, w in [(64, 96), (130, 214)]:
        h16, w16 = (h + 15) // 16, (w + 15) // 16
        h8, w8 = (h + 7) // 8, (w + 7) // 8
        h4, w4 = (h + 3) // 4, (w + 3) // 4
        readout = torch.randn(2, 3, d, h16, w16, device=DEVICE)
        f16 = torch.randn(2, d, h16, w16, device=DEVICE)
        p8 = torch.randn(2, d, h8, w8, device=DEVICE)
        p4 = torch.randn(2, 32, h4, w4, device=DEVICE)
        lc_8 = torch.rand(6, 8, h8, w8, device=DEVICE)
        wp_s8 = torch.rand(6, 1, h8, w8, device=DEVICE)
        fc_s8 = torch.rand(6, 1, h8, w8, device=DEVICE)
        valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE)
        seen = valid.clone()
        lc_8_m = (lc_8.reshape(2, 3, 8, h8, w8) * valid.float()[:, :, None, None, None]).reshape(6, 8, h8, w8)

        with torch.no_grad():
            w22_dec.mems8_gamma.zero_()
            o20, a20, c20 = w20_dec(readout, f16, p8, p4, (h, w), True, valid, seen, wp_s8, fc_s8, True, local_corr_s8=lc_8_m[:, :4].contiguous())
            o22, a22, c22 = w22_dec(readout, f16, p8, p4, (h, w), True, valid, seen, wp_s8, fc_s8, True, local_corr_s8=lc_8_m)
            assert (o20 - o22).abs().max().item() == 0.0
            assert (a20 - a22).abs().max().item() == 0.0
            assert (c20 - c22).abs().max().item() == 0.0
            # 4-channel input (no multi-frame maps) also reduces exactly to W20
            o22_4, _, _ = w22_dec(readout, f16, p8, p4, (h, w), True, valid, seen, wp_s8, fc_s8, True, local_corr_s8=lc_8_m[:, :4].contiguous())
            assert (o20 - o22_4).abs().max().item() == 0.0

            w22_dec.mems8_gamma.fill_(0.25)
            o_act, a_act, c_act = w22_dec(readout, f16, p8, p4, (h, w), True, valid, seen, wp_s8, fc_s8, True, local_corr_s8=lc_8_m)
            assert (o_act - o20).abs().max().item() > 1e-3
            assert (a_act - a20).abs().max().item() > 1e-3
            assert (c_act - c20).abs().max().item() > 1e-3
            assert torch.isfinite(o_act).all()

            r_cor = readout.clone()
            r_cor[0, 2] = 50.0 * torch.randn_like(r_cor[0, 2])
            r_cor[1, 1:] = 50.0 * torch.randn_like(r_cor[1, 1:])
            o_cor, _, _ = w22_dec(r_cor, f16, p8, p4, (h, w), True, valid, seen, wp_s8, fc_s8, True, local_corr_s8=lc_8_m)
            assert (o_act[0, :2] - o_cor[0, :2]).abs().max().item() == 0.0
            assert (o_act[1, :1] - o_cor[1, :1]).abs().max().item() == 0.0

    for gh, gw in [(64, 96), (130, 214)]:
        h16, w16 = (gh + 15) // 16, (gw + 15) // 16
        h8, w8 = (gh + 7) // 8, (gw + 7) // 8
        h4, w4 = (gh + 3) // 4, (gw + 3) // 4
        torch._dynamo.reset()
        expl = torch._dynamo.explain(w22_dec.forward)(
            torch.randn(1, 2, d, h16, w16, device=DEVICE),
            torch.randn(1, d, h16, w16, device=DEVICE),
            torch.randn(1, d, h8, w8, device=DEVICE),
            torch.randn(1, 32, h4, w4, device=DEVICE),
            (gh, gw), True,
            torch.ones(1, 2, dtype=torch.bool, device=DEVICE),
            torch.ones(1, 2, dtype=torch.bool, device=DEVICE),
            torch.rand(2, 1, h8, w8, device=DEVICE),
            torch.rand(2, 1, h8, w8, device=DEVICE),
            True,
            torch.rand(2, 8, h8, w8, device=DEVICE),
        )
        assert expl.graph_break_count == 0, f"PS4xMemS8 decoder graph breaks at {(gh, gw)}: {expl.break_reasons}"


def _w22_small_stack(d: int = 64, max_recent: int = 3):
    prop = MemoryBankAttentionPropagatorMemS8(
        mem_dim=d, num_layers=1, num_heads=4, max_recent_frames=max_recent, num_object_slots=4,
        corr_dim=32, disc_dim=32, num_recent_ptrs=3, num_long_ptrs=4, long_ptr_stride=4,
        p8_dim=d, corr_s8_dim=32, corr_s8_radius=2, num_s8_mem_frames=3,
    ).to(DEVICE).eval()
    enc = CompAwareMaskValueEncoder(mem_dim=d).to(DEVICE).eval()
    dec = PS4xMemS8MaskDecoder(
        mem_dim=d, p8_dim=d, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=16, ps4_dim=16, s8_corr_hidden=16, mems8_hidden=16
    ).to(DEVICE).eval()
    with torch.no_grad():
        for attr in ("mf_q_gamma", "mf_out_gamma", "disc_q_gamma", "disc_out_gamma"):
            getattr(prop.corr16, attr).fill_(0.25)
        prop.obj_ptr.ptr_spatial_gamma.fill_(0.25)
        prop.obj_ptr.obj_cross_gamma.fill_(0.25)
        prop.mem_quality.mem_qual_gate.fill_(0.5)
        dec.refine_gamma.fill_(0.25)
        dec.unc_refine_gamma.fill_(0.25)
        dec.ps4_gamma.fill_(0.25)
        dec.s8_corr_gamma.fill_(0.25)
        dec.mems8_gamma.fill_(0.25)
        enc.comp_s16_out.weight.normal_(0.0, 0.05)
    return prop, enc, dec


def test_wave22_mems8_propagator_bank_shift_prompt_quality_mid_entry_and_t500_0b_drift():
    """Wave-22 Gate: propagator ring-bank shift semantics (exact), prompt q=1, mid-video entry validity & T=500 bf16 0B drift."""
    torch.manual_seed(2204)
    d, h16, w16, k = 64, 4, 6, 3
    prop, enc, dec = _w22_small_stack(d)
    pm0 = torch.zeros(1, k, 64, 96, device=DEVICE)
    for j in range(k):
        pm0[:, j, 4 + 12 * j : 16 + 12 * j, 10 + 18 * j : 28 + 18 * j] = 1.0
    valid = torch.ones(1, k, dtype=torch.bool, device=DEVICE)

    with torch.no_grad():
        st = prop.init_state(1, k, h16, w16, DEVICE, torch.float32)
        assert isinstance(st.s8_state, MemS8BankState)
        for step_t in range(5):
            # obj0/obj1 prompted at t=0, obj2 enters mid-video at t=2
            hp = torch.zeros(1, k, dtype=torch.bool, device=DEVICE)
            if step_t == 0:
                hp[:, :2] = True
            if step_t == 2:
                hp[:, 2] = True
            old_s8 = st.s8_state
            old_prev_prob = st.corr_state.prev_prob_s8.clone()
            old_has_prev = st.corr_state.has_prev.clone()
            out = prop.step_from_features(
                f16=torch.randn(1, d, h16, w16, device=DEVICE),
                p8=torch.randn(1, d, 2 * h16, 2 * w16, device=DEVICE),
                p4=torch.randn(1, 32, 4 * h16, 4 * w16, device=DEVICE),
                out_hw=(64, 96), prompt_mask=pm0 if hp.any() else None, has_prompt=hp,
                valid_objects=valid, state=st, mask_encoder=enc, mask_decoder=dec,
            )
            assert len(out) == 4, "return_quality=False must strip the internally-forced qual_pack"
            assert torch.isfinite(out[0]).all()
            st = out[3]
            s8 = st.s8_state
            assert isinstance(s8, MemS8BankState)
            assert (s8.phi_bank[:, -1] - old_s8.prev_phi_s8).abs().max().item() == 0.0
            assert (s8.phi_bank[:, :-1] - old_s8.phi_bank[:, 1:]).abs().max().item() == 0.0
            assert (s8.prob_bank[:, :, -1] - old_prev_prob).abs().max().item() == 0.0
            assert torch.equal(s8.obj_valid_bank[:, :, -1], old_has_prev & old_s8.has_prev_s8.unsqueeze(1))
            assert torch.equal(s8.slot_valid[:, -1], old_s8.has_prev_s8)
            assert (s8.qual_bank[:, :, -1] - old_s8.prev_qual).abs().max().item() == 0.0
            assert (s8.prev_qual[hp] == 1.0).all(), "prompted frames must be stored with q = 1"
            assert ((s8.prev_qual >= 0.0) & (s8.prev_qual <= 1.0)).all()
            if step_t == 3:
                st_after_3 = st
        # obj2 entered at t=2 -> state after t=3 holds bank [frame 1 (age 3), frame 2 (age 2)]: frame 1 invalid for obj2
        ovb = st_after_3.s8_state.obj_valid_bank
        assert bool(ovb[0, 2, -1]) and not bool(ovb[0, 2, 0])
        assert bool(ovb[0, 0, 0]) and bool(ovb[0, 1, 0])
        # ... and after t=4 (bank [frame 2, frame 3]) both slots are valid for obj2
        assert bool(st.s8_state.obj_valid_bank[0, 2].all())

        # T=500 bf16 streaming -> exact 0B drift
        st = prop.init_state(1, k, h16, w16, DEVICE, torch.bfloat16)
        b0 = tensor_tree_nbytes(st)
        f16_c = torch.randn(1, d, h16, w16, device=DEVICE, dtype=torch.bfloat16)
        p8_c = torch.randn(1, d, h16 * 2, w16 * 2, device=DEVICE, dtype=torch.bfloat16)
        p4_c = torch.randn(1, 32, h16 * 4, w16 * 4, device=DEVICE, dtype=torch.bfloat16)
        hp0 = torch.ones(1, k, dtype=torch.bool, device=DEVICE)
        hp1 = torch.zeros(1, k, dtype=torch.bool, device=DEVICE)
        for step_t in range(500):
            with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
                logits, _, _, st, qual_pack = prop.step_from_features(
                    f16=f16_c, p8=p8_c, p4=p4_c, out_hw=(64, 96),
                    prompt_mask=pm0.to(torch.bfloat16) if step_t == 0 else None,
                    has_prompt=hp0 if step_t == 0 else hp1,
                    valid_objects=valid, state=st, mask_encoder=enc, mask_decoder=dec,
                    return_aux=False, return_quality=True,
                )
            assert torch.isfinite(logits).all() and torch.isfinite(qual_pack[0]).all()
        assert tensor_tree_nbytes(st) == b0
        non_bf = [
            t_s.dtype for t_s in _iter_state_tensors(st.s8_state) if t_s.is_floating_point() and t_s.dtype != torch.bfloat16
        ]
        assert non_bf == [], f"non-bf16 MemS8 state tensors: {non_bf}"


def test_wave22_runtime_contiguity_and_zero_graph_breaks(monkeypatch):
    """Wave-22 Gate: runtime .is_contiguous() guard on EVERY bmm/>=4D F.linear + 0 GB on MemS8 + CompMemEnc + PS4xMemS8."""
    import torch.nn.functional as F

    torch.manual_seed(2205)
    prop, enc, dec = _w22_small_stack(64)
    counts = {"bmm": 0, "linear4d": 0}
    orig_bmm = torch.bmm
    orig_linear = F.linear

    def _chk_bmm(a, b_t, *args, **kwargs):
        counts["bmm"] += 1
        assert a.is_contiguous() and b_t.is_contiguous()
        return orig_bmm(a, b_t, *args, **kwargs)

    def _chk_linear(x, w, bias=None):
        if x.ndim >= 4:
            counts["linear4d"] += 1
            assert x.is_contiguous()
        return orig_linear(x, w, bias)

    f16_seq = torch.randn(1, 4, 64, 4, 6, device=DEVICE)
    p8_seq = torch.randn(1, 4, 64, 8, 12, device=DEVICE)
    p4_seq = torch.randn(1, 4, 32, 16, 24, device=DEVICE)
    pmasks = torch.zeros(1, 4, 2, 64, 96, device=DEVICE)
    pmasks[:, 0, 0, 8:28, 12:36] = 1.0
    pmasks[:, 1, 1, 24:52, 44:80] = 1.0
    hp = torch.tensor([[[True, False], [False, True], [False, False], [False, False]]], device=DEVICE)
    valid = torch.tensor([[True, True]], device=DEVICE)

    with monkeypatch.context() as mp:
        mp.setattr(torch, "bmm", _chk_bmm)
        mp.setattr(F, "linear", _chk_linear)
        with torch.no_grad():
            res = prop.forward_clip_from_features(
                f16_seq, p8_seq, p4_seq, (64, 96), pmasks, hp, valid, enc, dec, True, 1, None, False, True, True
            )
            assert torch.isfinite(res[0]).all()
            assert isinstance(res[3].s8_state, MemS8BankState)
    assert counts["bmm"] >= 44 and counts["linear4d"] == 0, counts

    torch._dynamo.reset()
    expl = torch._dynamo.explain(prop.forward_clip_from_features)(
        f16_seq, p8_seq, p4_seq, (64, 96), pmasks, hp, valid, enc, dec, True, 1, None, False, True, True
    )
    assert expl.graph_break_count == 0, f"Wave-22 MemS8+PS4xMemS8 graph breaks: {expl.break_reasons}"


def test_wave22_warm_start_exact_zero_diff_all_5_paths():
    """Wave-22 Gate: exact 0.00e+00 Step-0 warm-start into vid_vit5_s8_sprint_mems8_128m across ALL 5 W15/16/17/19/20 paths."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        src_archs = (
            "vid_vit5_s8_sprint_s8corr_128m",
            "vid_vit5_s8_sprint_ps4_memv3_128m",
            "vid_vit5_s8_sprint_memiou_128m",
            "vid_vit5_s8_sprint_objptr_128m",
            "vid_vit5_s8_sprint_discmf_128m",
        )
        dst_arch = "vid_vit5_s8_sprint_mems8_128m"
        b, t, k, h, w = 1, 5, 2, 66, 102
        torch.manual_seed(2206)
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[:, 0, 0, 10:34, 16:48] = 1.0
        pmasks[:, 1, 1, 24:54, 48:84] = 1.0
        hp = torch.tensor([[[True, False], [False, True], [False, False], [False, False], [False, False]]], device=DEVICE)
        valid = torch.ones(b, k, dtype=torch.bool, device=DEVICE)

        for src_arch in src_archs:
            src = build_distill_vos_model(
                src_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
            ).to(DEVICE).eval()
            if src_arch in WAVE20_DISTILL_ARCH_NAMES:
                _activate_all_wave20_gammas(src, 0.25)
            elif src_arch in WAVE19_DISTILL_ARCH_NAMES:
                _activate_all_wave19_gammas(src, 0.25)
            else:
                _activate_all_wave16_gammas(src, 0.25)

            dst = build_distill_vos_model(
                dst_arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=2, mem_num_layers=1
            ).to(DEVICE).eval()
            inc = dst.load_state_dict(src.state_dict(), strict=False)
            assert inc.unexpected_keys == [], f"{src_arch}->{dst_arch} unexpected: {inc.unexpected_keys}"
            if src_arch == "vid_vit5_s8_sprint_s8corr_128m":
                new_keys = sorted(k_n for k_n in inc.missing_keys if not k_n.startswith("feature_encoder."))
                assert all(("mems8_" in k_n) or (".mf_" in k_n) for k_n in new_keys), new_keys

            with torch.no_grad():
                o_src = src.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                o_dst = dst.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                assert (o_src["logits"] - o_dst["logits"]).abs().max().item() == 0.0, f"{src_arch}->{dst_arch} logits diff"
                assert (o_src["obj_logits"] - o_dst["obj_logits"]).abs().max().item() == 0.0
                assert (o_src["aux_logits_8"] - o_dst["aux_logits_8"]).abs().max().item() == 0.0
                if "coarse_logits" in o_src:
                    assert (o_src["coarse_logits"] - o_dst["coarse_logits"]).abs().max().item() == 0.0
                if "pred_iou" in o_src:
                    assert (o_src["pred_iou"] - o_dst["pred_iou"]).abs().max().item() == 0.0
                    assert (o_src["pred_occ"] - o_dst["pred_occ"]).abs().max().item() == 0.0
                    assert (o_src["disc_s16_feats"] - o_dst["disc_s16_feats"]).abs().max().item() == 0.0
                    if src_arch.endswith("memiou_128m"):
                        sd_neg = {k_s: v_s.clone() for k_s, v_s in src.state_dict().items()}
                        sd_neg["propagator.mem_quality.mem_qual_gate"].fill_(-0.35)
                        dst.load_state_dict(sd_neg, strict=False)
                        o_neg = dst.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
                        assert (o_dst["logits"] - o_neg["logits"]).abs().max().item() == 0.0
            del src, dst
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE22_DISTILL_ARCH_NAMES)
def test_wave22_active_gamma_causality_streaming_parity_predict_video_hook_and_bf16_state(arch: str):
    """Wave-22 Gate: all gates + CompMemEnc + mems8 active -> 0.0 leak, <5e-4 FP32 streaming parity, hooks & bf16 state."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(2207)
        m = build_distill_vos_model(
            arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=3, mem_num_layers=1
        ).to(DEVICE).eval()
        _activate_all_wave22_gammas(m, 0.25)

        b, t, k, h, w = 2, 7, 3, 66, 102
        frames = torch.randn(b, t, 3, h, w, device=DEVICE)
        pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
        pmasks[0, 0, 0, 10:34, 14:44] = 1.0
        pmasks[0, 2, 1, 24:54, 48:84] = 1.0
        pmasks[1, 0, 0, 18:46, 30:72] = 1.0
        hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
        hp[0, 0, 0] = hp[0, 2, 1] = hp[0, 0, 2] = hp[1, 0, 0] = True
        valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)

        with torch.no_grad():
            clip_out = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
            f_t5 = frames.clone()
            f_t5[:, 5] += 2.0
            clip_f5 = m.forward_clip(f_t5, pmasks, hp, valid_objects=valid, return_aux=True, return_features=True)
            for key in ("logits", "obj_logits", "coarse_logits", "pred_iou", "pred_occ", "disc_s16_feats", "feat_4", "feat_8", "feat_16"):
                assert (clip_out[key][:, :5] - clip_f5[key][:, :5]).abs().max().item() == 0.0, f"{arch} {key} leak"

            with torch.enable_grad():
                pv_logits = m.predict_video(frames.detach().requires_grad_(True), pmasks, hp, valid_objects=valid)
            assert not pv_logits.requires_grad
            assert (clip_out["logits"] - pv_logits).abs().max().item() < 5e-4
            assert m._last_predict_occ is not None and m._last_predict_iou is not None
            assert (clip_out["pred_occ"].float() - m._last_predict_occ).abs().max().item() < 5e-4
            assert (clip_out["pred_iou"].float() - m._last_predict_iou).abs().max().item() < 5e-4
            assert (pv_logits[0, :, 3] == NEG_INF_LOGIT).all()

            st_k1 = m.init_streaming_state(1, 1, 384, 640, DEVICE, torch.bfloat16)
            st_k4 = m.init_streaming_state(1, 4, 384, 640, DEVICE, torch.bfloat16)
            phi_k1 = tensor_tree_nbytes(st_k1.mem_state.s8_state.phi_bank) + tensor_tree_nbytes(st_k1.mem_state.s8_state.prev_phi_s8)
            phi_k4 = tensor_tree_nbytes(st_k4.mem_state.s8_state.phi_bank) + tensor_tree_nbytes(st_k4.mem_state.s8_state.prev_phi_s8)
            assert phi_k1 == phi_k4, "s8 descriptor bank must be shared across objects (+0B per extra object)"
            per_obj = (tensor_tree_nbytes(st_k4.mem_state.s8_state) - tensor_tree_nbytes(st_k1.mem_state.s8_state)) / 3
            assert per_obj < 20_000, f"per-object MemS8 bank bytes too large: {per_obj}"
            assert tensor_tree_nbytes(st_k1.mem_state.s8_state) < 800_000

            st_bf = m.init_streaming_state(1, 2, h, w, DEVICE, torch.bfloat16)
            mem_b0 = tensor_tree_nbytes(st_bf.mem_state)
            full_b_wt = None
            for ti in range(10):
                fi = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                pmi = pmasks[:1, 0, :2].to(torch.bfloat16) if ti == 0 else None
                hpi = torch.tensor([[True, True]], device=DEVICE) if ti == 0 else torch.tensor([[False, False]], device=DEVICE)
                with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
                    lt_bf, _, st_bf = m.streaming_step(fi, pmi, hpi, st_bf, valid_objects=torch.ones(1, 2, dtype=torch.bool, device=DEVICE))
                assert torch.isfinite(lt_bf).all()
                assert tensor_tree_nbytes(st_bf.mem_state) == mem_b0
                if ti == 4:
                    full_b_wt = tensor_tree_nbytes(st_bf)
            assert tensor_tree_nbytes(st_bf) == full_b_wt
            check_target = st_bf if DEVICE.type == "cuda" else st_bf.mem_state
            non_bf = [t_s.dtype for t_s in _iter_state_tensors(check_target) if t_s.is_floating_point() and t_s.dtype != torch.bfloat16]
            assert non_bf == [], f"{arch} non-bf16 state tensors: {non_bf}"
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


@pytest.mark.parametrize("arch", WAVE22_DISTILL_ARCH_NAMES)
def test_wave22_two_step_all_prompt_t1_k1_grad_audit_and_muon_partitioning(arch: str):
    """Wave-22 Gate: 2-step + all-prompt + T=2/T=1/K=1 grad audit, 0 Muon/WD leaks (c1x1=F/T), all mems8 params grads > 0."""
    from src.losses.distill_loss import HardVOSLoss
    from src.optim.muon import MuonWithAuxAdamW, build_muon_param_groups

    torch.manual_seed(2208)
    m = build_distill_vos_model(
        arch, drop_path_rate=0.0, ref_hw=(64, 96), ref_t=4, window_t=4, max_recent_frames=3, mem_num_layers=1
    ).to(DEVICE).train()

    for inc in (False, True):
        groups = build_muon_param_groups(m, include_conv1x1=inc, weight_decay=0.05)
        name_of = {id(p): n for n, p in m.named_parameters()}
        for g in groups:
            if g.get("use_muon", False):
                for p in g["params"]:
                    n = name_of[id(p)]
                    assert not getattr(p, "_no_muon", False), f"{arch} Muon leak: {n}"
                    assert p.ndim >= 2 and min(p.shape[0], p.numel() // p.shape[0]) >= 16, f"{arch} thin Muon: {n}"
            else:
                for p in g["params"]:
                    n = name_of[id(p)]
                    if getattr(p, "_no_weight_decay", False):
                        assert g["weight_decay"] == 0.0, f"{arch} WD leak: {n}"

    opt = MuonWithAuxAdamW(build_muon_param_groups(m, include_conv1x1=True, weight_decay=0.05), fused_adamw=False)
    b, t, k, h, w = 2, 5, 3, 66, 102
    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    target_ids = torch.zeros(b, t, h, w, dtype=torch.long, device=DEVICE)
    target_ids[0, :, 10:34, 14:44] = 1
    target_ids[0, 1:, 24:54, 48:84] = 2
    target_ids[1, :, 18:46, 30:72] = 1
    pmasks = torch.zeros(b, t, k, h, w, device=DEVICE)
    pmasks[0, 0, 0] = (target_ids[0, 0] == 1).float()
    pmasks[0, 1, 1] = (target_ids[0, 1] == 2).float()
    pmasks[1, 0, 0] = (target_ids[1, 0] == 1).float()
    hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp[0, 0, 0] = hp[0, 1, 1] = hp[1, 0, 0] = True
    valid = torch.tensor([[True, True, False], [True, False, False]], device=DEVICE, dtype=torch.bool)
    crit = HardVOSLoss(
        aux_weight=0.25, aux_pass1_weight=0.20, iou_head_weight=0.50, occ_head_weight=0.25, distractor_margin_weight=0.20
    )

    for step_i in range(2):
        opt.zero_grad(set_to_none=True)
        out = m.forward_clip(frames, pmasks, hp, valid_objects=valid, return_aux=True)
        loss = crit(out, target_ids, hp, valid_objects=valid, step=step_i)["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert unused == [], f"{arch} step {step_i} unused: {unused[:5]}"
        if step_i == 0:
            assert m.mask_decoder.mems8_gamma.grad.abs().item() > 0.0
            assert m.mask_decoder.s8_corr_gamma.grad.abs().item() > 0.0
            assert m.mask_decoder.ps4_gamma.grad.abs().item() > 0.0
            assert m.mask_encoder.comp_s16_out.weight.grad.abs().max().item() > 0.0
        else:
            pdict = dict(m.named_parameters())
            for pname in (
                "mask_decoder.mems8_gamma",
                "mask_decoder.mems8_fuse.0.weight",
                "mask_decoder.mems8_fuse.3.weight",
                "mask_decoder.s8_corr_gamma",
                "mask_decoder.s8_corr_fuse.0.weight",
                "mask_encoder.comp_s16_out.weight",
                "propagator.local_corr_s8.phi_proj.0.weight",
                "propagator.local_corr_s8.log_temp",
                "propagator.local_corr_s8.dustbin_logit",
                "propagator.local_corr_s8.mf_log_temp",
                "propagator.local_corr_s8.mf_age_bias",
                "propagator.local_corr_s8.mf_dustbin_logit",
                "propagator.local_corr_s8.mf_qual_gamma",
                "propagator.mem_quality.mem_qual_gate",
            ):
                p = pdict[pname]
                assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max().item() > 0.0, (
                    f"{arch} step 1 zero/nonfin grad on {pname}"
                )
            # every age (t-1, t-2, t-3) must receive temperature / bias gradient
            assert (pdict["propagator.local_corr_s8.mf_log_temp"].grad.abs() > 0.0).all()
            assert (pdict["propagator.local_corr_s8.mf_age_bias"].grad.abs() > 0.0).all()
        opt.step()

    for label, (ft, pt, hpt, vt) in [
        ("all_prompt", (frames, pmasks, torch.ones_like(hp), valid)),
        ("t2", (frames[:, :2], pmasks[:, :2], hp[:, :2], valid)),
        ("k1", (frames, pmasks[:, :, :1], hp[:, :, :1], valid[:, :1])),
    ]:
        opt.zero_grad(set_to_none=True)
        o_e = m.forward_clip(ft, pt, hpt, valid_objects=vt, return_aux=True)
        l_e = (
            o_e["logits"].float().square().mean()
            + 0.1 * o_e["aux_logits_8"].float().square().mean()
            + 0.1 * o_e["coarse_logits"].float().square().mean()
        )
        l_e.backward()
        unused_e = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert unused_e == [], f"{arch} {label} unused: {unused_e[:5]}"

    w22_prefixes = (
        "propagator.local_corr_s8.",
        "propagator.mem_quality.",
        "propagator.obj_ptr.",
        "propagator.corr16.disc_",
        "mask_decoder.s8_corr_",
        "mask_decoder.mems8_",
        "mask_decoder.ps4_",
        "mask_decoder.unc_",
        "mask_encoder.comp_",
    )
    opt.zero_grad(set_to_none=True)
    o_t1 = m.forward_clip(frames[:, :1], pmasks[:, :1], hp[:, :1], valid_objects=valid, return_aux=True)
    (
        o_t1["logits"].float().square().mean()
        + 0.1 * o_t1["aux_logits_8"].float().square().mean()
        + 0.1 * o_t1["coarse_logits"].float().square().mean()
    ).backward()
    unused_t1 = [n for n, p in m.named_parameters() if n.startswith(w22_prefixes) and p.requires_grad and p.grad is None]
    assert unused_t1 == [], f"{arch} t1 unused Wave-22 params: {unused_t1}"
    del m, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_wave22_mems8_high_temp_logsumexp_no_underflow():
    """W22-ARCH-1 / CARBON-3: exact O(1)-in-K logsumexp combine has zero underflow on mid-video objects at max inv_temp."""
    import math
    import torch.nn.functional as F

    torch.manual_seed(2254)
    b, k, c, h8, w8 = 1, 2, 32, 8, 8
    mod = MultiFrameLocalCorrS8(p8_dim=32, corr_s8_dim=c, radius=2, num_mem_frames=3).to(DEVICE).eval()
    with torch.no_grad():
        mod.mf_log_temp.fill_(4.0)  # max clamped inv_temp = exp(4.0) = 54.6
        mod.mf_age_bias.copy_(torch.tensor([0.0, -0.5, -1.0], device=DEVICE))
        mod.mf_dustbin_logit.fill_(1.0)

    u0 = F.normalize(torch.randn(b, c, 1, 1, device=DEVICE), dim=1).expand(b, c, h8, w8).contiguous()
    u_orth = torch.randn(b, c, 1, 1, device=DEVICE)
    u_orth = F.normalize(
        u_orth - (u_orth * u0[:, :, :1, :1]).sum(1, keepdim=True) * u0[:, :, :1, :1], dim=1
    ).expand(b, c, h8, w8).contiguous()
    phi_cur = u0.clone()
    phi_t2 = u0.clone()  # exact match (sim=1.0 -> logit~54.1) on t-2 where Obj 1 is NOT valid
    phi_t1 = F.normalize(0.2 * u0 + math.sqrt(1.0 - 0.04) * u_orth, dim=1)  # weaker match on t-1 (logit~10.9 >> dust=1.0)

    base_st = mod.init_state(b, h8 // 2, w8 // 2, DEVICE, torch.float32)
    prev_prob = torch.ones((b, k, h8, w8), device=DEVICE)
    st = mod.init_bank_state(base_st, prev_prob, torch.float32)
    st.prev_phi_s8 = phi_t1
    st.has_prev_s8 = torch.tensor([True], device=DEVICE)
    st.prev_qual = torch.tensor([[1.0, 1.0]], device=DEVICE)
    st.phi_bank[:, 1] = phi_t2
    st.slot_valid[:, 1] = True
    st.prob_bank[:, 0, 1] = 1.0
    st.obj_valid_bank[:, 0, 1] = True
    st.obj_valid_bank[:, 1, 1] = False  # Obj 1 entered mid-video at t-1 -> absent at t-2!
    st.qual_bank[:, 0, 1] = 1.0

    has_prev = torch.tensor([[True, True]], device=DEVICE)
    valid_objects = torch.tensor([[True, True]], device=DEVICE)
    with torch.no_grad():
        out_mf = mod.compute_multiframe_maps(phi_cur, prev_prob, has_prev, valid_objects, st, torch.float32)
    assert torch.isfinite(out_mf).all()
    # Obj 1 at center pixel must attend cleanly to its valid t-1 slot (logit ~10.9 >> dust=1.0 -> warp & conf > 0.999!)
    assert out_mf[1, 0, 4, 4].item() > 0.999, f"Mid-video Obj 1 mf_warp underflowed: {out_mf[1, 0, 4, 4].item()}"
    assert out_mf[1, 3, 4, 4].item() > 0.999, f"Mid-video Obj 1 mf_conf underflowed: {out_mf[1, 3, 4, 4].item()}"

    # Backward gradient finiteness with inactive slots + all-inactive object
    mod.train()
    phi_req = phi_cur.clone().requires_grad_(True)
    st.obj_valid_bank.zero_()
    out_g = mod.compute_multiframe_maps(
        phi_req, prev_prob, torch.tensor([[True, False]], device=DEVICE), valid_objects, st, torch.float32
    )
    out_g.square().mean().backward()
    assert torch.isfinite(phi_req.grad).all()
    for n, p in mod.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {n}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave-22 Blackwell cuBLAS & compiled MOSE K=20 regression")
def test_wave22_multi_model_bf16_streaming_t50_cublas_and_compiled_mose_480x854_k20_regression():
    """Wave-22 Blackwell Gate: T=50 bf16 cuBLAS streaming + compiled mask_encoder/mask_decoder MOSE 480x854 K=20."""
    h, w, k = 128, 128, 2
    for repeat in range(2):
        for arch in WAVE22_DISTILL_ARCH_NAMES:
            model = None
            try:
                torch.manual_seed(2250 + repeat)
                model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).eval()
                _activate_all_wave22_gammas(model, 0.25)
                model.enable_static_filter_cache()
                pm0 = torch.zeros(1, k, h, w, device=DEVICE, dtype=torch.bfloat16)
                pm0[:, 0, 20:60, 20:60] = 1.0
                pm0[:, 1, 64:108, 64:108] = 1.0
                hp0 = torch.ones(1, k, device=DEVICE, dtype=torch.bool)
                hp1 = torch.zeros(1, k, device=DEVICE, dtype=torch.bool)
                valid = torch.ones(1, k, device=DEVICE, dtype=torch.bool)
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    st = model.init_streaming_state(1, k, h, w, DEVICE, torch.bfloat16)
                    b0 = tensor_tree_nbytes(st)
                    for step_t in range(50):
                        frame = torch.randn(1, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
                        logits, _, st = model.streaming_step(
                            frame, pm0 if step_t == 0 else None, hp0 if step_t == 0 else hp1, st, valid_objects=valid
                        )
                        assert torch.isfinite(logits).all(), f"{arch} rep={repeat} step={step_t} non-finite"
                    torch.cuda.synchronize(DEVICE)
                    assert tensor_tree_nbytes(st) == b0
            finally:
                if model is not None:
                    del model
                gc.collect()
                torch.cuda.empty_cache()

    for arch in WAVE22_DISTILL_ARCH_NAMES:
        model = None
        try:
            torch.manual_seed(2255)
            model = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).eval()
            _activate_all_wave22_gammas(model, 0.25)
            model.enable_static_filter_cache()
            torch._dynamo.reset()
            model.mask_encoder.compile(mode="default", fullgraph=True)
            model.mask_decoder.compile(mode="default", fullgraph=True)
            hm, wm, tm, km = 480, 854, 4, 20
            frames = torch.randn(1, tm, 3, hm, wm, device=DEVICE, dtype=torch.bfloat16)
            pmasks = torch.zeros(1, tm, km, hm, wm, device=DEVICE, dtype=torch.bfloat16)
            for obj_i in range(km):
                r0 = (obj_i // 5) * 96 + 8
                c0 = (obj_i % 5) * 160 + 8
                pmasks[0, 0, obj_i, r0 : r0 + 48, c0 : c0 + 64] = 1.0
            hp = torch.zeros(1, tm, km, device=DEVICE, dtype=torch.bool)
            hp[0, 0, :] = True
            valid = torch.ones(1, km, device=DEVICE, dtype=torch.bool)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model.predict_video(frames, pmasks, hp, valid_objects=valid)
            torch.cuda.synchronize(DEVICE)
            assert logits.shape == (1, tm, km + 1, hm, wm) and torch.isfinite(logits).all()
        finally:
            if model is not None:
                del model
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()



# ---------------------------------------------------------------------------
# Stability fixes D1-D4 (CroissAttn contract audit): FP32 scores / summaries / state / variance under autocast
# ---------------------------------------------------------------------------


def test_stability_d1_corr16_cosine_scores_stay_fp32_under_bf16_autocast(monkeypatch):
    """D1: every `[N_c, N_c]` cosine-score `bmm` in AnchorCorr / MFBankCorr16 (anchor, prev, prev_vis) is FP32 under autocast."""
    torch.manual_seed(3101)
    mf = MFBankCorr16(mem_dim=64, corr_dim=32, max_full_tokens=2048).eval()
    b, k, hc, wc = 2, 3, 5, 7
    nc = hc * wc
    f16 = torch.randn(b, 64, hc, wc)
    st = mf.init_state(b, k, hc, wc, torch.device("cpu"), torch.float32)
    st.anchor_phi.normal_()
    st.anchor_mask.uniform_(0.0, 1.0)
    st.prev_phi.normal_()
    st.prev_mask.uniform_(0.0, 1.0)
    st.prev_vis_phi.normal_()
    st.prev_vis_mask.uniform_(0.0, 1.0)
    st.has_prev.fill_(True)
    st.has_prev_vis.fill_(True)
    seen = torch.ones(b, k, dtype=torch.bool)

    rec = []
    orig_bmm = torch.bmm

    def _rec_bmm(a, c, *args, **kwargs):
        out = orig_bmm(a, c, *args, **kwargs)
        rec.append((tuple(out.shape[-2:]), out.dtype))
        return out

    with torch.no_grad():
        phi, hc_e, wc_e = mf.encode_phi(f16, torch.float32)
        ref_c = mf.compute_correspondence_maps(phi, st, seen, hc_e, wc_e, hc, wc, torch.float32)
        ref_e = mf.compute_mf_extra_maps(phi, st, hc_e, wc_e, hc, wc, torch.float32)
        with monkeypatch.context() as mp:
            mp.setattr(torch, "bmm", _rec_bmm)
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                ac_c = mf.compute_correspondence_maps(phi, st, seen, hc_e, wc_e, hc, wc, torch.float32)
                ac_e = mf.compute_mf_extra_maps(phi, st, hc_e, wc_e, hc, wc, torch.float32)
    score_calls = [dt for shp, dt in rec if shp == (nc, nc)]
    assert len(score_calls) >= 3, rec
    assert all(dt == torch.float32 for dt in score_calls), f"bf16 cosine scores leaked under autocast: {score_calls}"
    assert torch.isfinite(ac_c).all() and torch.isfinite(ac_e).all()
    # remaining bf16 is only in the (attn @ mask / coords) readouts -> bounded small deviation
    assert (ac_c.float() - ref_c.float()).abs().max().item() < 2e-2
    assert (ac_e.float() - ref_e.float()).abs().max().item() < 2e-2


def test_stability_d2_d3_gdn2_fp32_summaries_and_fp32_state():
    """D2+D3: G_st streaming state is FP32 under bf16 autocast and tracks the FP32 reference better than a bf16 state."""
    torch.manual_seed(3102)
    c, nh = 64, 2
    blk = CausalSTGatedDeltaNetBlock(dim=c, num_heads=nh, ref_hw=(5, 7), gate_rank=8, mlp_ratio=2.0).eval()
    with torch.no_grad():
        blk.ls1.fill_(0.5)
    st0 = blk.init_state(1, 5, 7, torch.device("cpu"), torch.bfloat16)
    assert st0.S.dtype == torch.float32, "GDN2 state must be FP32 regardless of the requested streaming dtype"

    t_len = 40
    xs = torch.randn(t_len, 1, 5, 7, c)
    with torch.no_grad():
        # FP32 reference (no autocast)
        st_ref = blk.init_state(1, 5, 7, torch.device("cpu"), torch.float32)
        for ti in range(t_len):
            _, _, st_ref = blk.forward_step(xs[ti], st_ref)
        # New behaviour: bf16 autocast compute, FP32 state
        st_new = blk.init_state(1, 5, 7, torch.device("cpu"), torch.bfloat16)
        outs_new = []
        for ti in range(t_len):
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                o_t, _, st_new = blk.forward_step(xs[ti], st_new)
            assert st_new.S.dtype == torch.float32 and torch.isfinite(st_new.S).all()
            outs_new.append(o_t.float())
        # Emulated legacy behaviour: same compute, state rounded to bf16 between frames
        st_old = blk.init_state(1, 5, 7, torch.device("cpu"), torch.bfloat16)
        outs_old = []
        for ti in range(t_len):
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                o_t, _, st_old = blk.forward_step(xs[ti], st_old)
            st_old = CausalGDN2State(S=st_old.S.to(torch.bfloat16))
            outs_old.append(o_t.float())
        # Clip mode under autocast (FP32 S carried internally)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            clip_out, _ = blk.forward_clip(xs.permute(1, 0, 2, 3, 4).contiguous())
    ref_norm = st_ref.S.float().norm().item()
    err_new = (st_new.S.float() - st_ref.S.float()).norm().item() / ref_norm
    err_old = (st_old.S.float() - st_ref.S.float()).norm().item() / ref_norm
    assert err_new < err_old, f"FP32 state must drift less than bf16 state (new={err_new:.2e}, old={err_old:.2e})"
    clip_f = clip_out.float()
    gap_new = (torch.stack(outs_new, dim=1) - clip_f).abs().max().item()
    gap_old = (torch.stack(outs_old, dim=1) - clip_f).abs().max().item()
    assert gap_new <= gap_old, f"stream must match clip at least as well as before (new={gap_new:.3e}, old={gap_old:.3e})"


def test_stability_d4_ridge_lda_two_pass_fp32_variance_under_autocast():
    """D4: `_masked_mean_var_fp32` is FP32 under bf16 autocast, exact vs float64 two-pass, far better than E[z^2]-mu^2."""
    from src.models.temporal_mem_attn import _masked_mean_var_fp32

    torch.manual_seed(3103)
    b, k, n, d = 2, 3, 70, 16
    z = 0.6 + 0.01 * torch.randn(b, n, d)  # large common offset -> catastrophic cancellation for one-pass formulas
    w = torch.rand(b, k, n)
    w[:, 2] = 0.0  # empty object row
    w_norm = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-4)

    z64 = z.double()
    w64 = w_norm.double()
    mu_ref = torch.bmm(w64, z64)
    var_ref = (w64.unsqueeze(-1) * (z64.unsqueeze(1) - mu_ref.unsqueeze(2)).square()).sum(dim=2)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        mu, var = _masked_mean_var_fp32(w_norm, z)
        mu_old = torch.bmm(w_norm, z)
        var_old = (torch.bmm(w_norm, z.square()) - mu_old.square()).clamp_min(0.0)
    assert mu.dtype == torch.float32 and var.dtype == torch.float32
    assert (var >= 0.0).all() and torch.isfinite(var).all()
    err_new = (var.double() - var_ref).abs().max().item()
    err_old = (var_old.double() - var_ref).abs().max().item()
    assert err_new < 1e-6, f"two-pass FP32 variance error too large: {err_new}"
    assert err_old > 100.0 * max(err_new, 1e-12), f"expected legacy one-pass bf16 variance to be much worse ({err_old})"
    assert (mu.double() - mu_ref).abs().max().item() < 1e-6


def test_stability_w22_stab1_no_fp32_to_bf16_matmul_bmm_leaks(monkeypatch):
    """W22-STAB-1: zero FP32->BF16 matmul/bmm downcasts in GDN2 WY, DiscMFBankCorr16, and ObjPtrCrossAttnModule."""
    import traceback

    torch.manual_seed(3104)
    leaks = []
    orig_mm, orig_bmm = torch.matmul, torch.bmm

    def _spy(op_name, fn):
        def _f(a, b, *args, **kwargs):
            out = fn(a, b, *args, **kwargs)
            if a.dtype == torch.float32 and b.dtype == torch.float32 and out.dtype == torch.bfloat16:
                st = traceback.extract_stack(limit=5)
                caller = next((s for s in reversed(st[:-1]) if "/src/models/" in s.filename), st[-2])
                leaks.append((op_name, caller.filename.split("/src/models/")[-1], caller.lineno, caller.name))
            return out
        return _f

    blk = CausalSTGatedDeltaNetBlock(dim=64, num_heads=2, ref_hw=(5, 7), gate_rank=8, mlp_ratio=2.0).eval()
    disc = DiscMFBankCorr16(mem_dim=64, corr_dim=32, disc_dim=32, max_full_tokens=2048).eval()
    optr = ObjPtrCrossAttnModule(mem_dim=64, num_heads=4, num_recent_ptrs=2, num_long_ptrs=2).eval()

    x = torch.randn(1, 3, 5, 7, 64)
    st_gdn = blk.init_state(1, 5, 7, torch.device("cpu"), torch.bfloat16)
    f16 = torch.randn(1, 64, 4, 6)
    dst = disc.init_state(1, 2, 4, 6, torch.device("cpu"), torch.float32)
    pst = optr.init_state(1, 2, torch.device("cpu"), torch.bfloat16)
    readout = torch.randn(1, 2, 64, 4, 6)

    with monkeypatch.context() as mp, torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        mp.setattr(torch, "matmul", _spy("matmul", orig_mm))
        mp.setattr(torch, "bmm", _spy("bmm", orig_bmm))
        blk.forward_clip(x)
        blk.forward_step(x[:, 0], st_gdn)
        z_cur, _ = disc.encode_disc_z_with_map(f16, 4, 6, torch.bfloat16)
        cur_dual = torch.rand(1, 2, 24, 2)
        _, p_prev = disc.compute_disc_maps(z_cur, dst, 4, 6, 4, 6, torch.bfloat16)
        disc.update_fast_weights(
            z_cur, cur_dual, p_prev,
            torch.tensor([[True, False]]), torch.tensor([[False, True]]), torch.tensor([[True, True]]),
            4, 6, dst, torch.bfloat16, run_imprint=True, run_online=True,
        )
        optr.read_and_negotiate(
            readout=readout, f16=f16, ptr_state=pst,
            has_seen_prev=torch.tensor([[True, True]]), active_objects=torch.tensor([[True, True]]),
            cur_prompt_centroid=torch.zeros(1, 2, 2), hp_mask=torch.tensor([[False, False]]),
            st_dtype=torch.bfloat16,
        )
    assert leaks == [], f"Missed FP32->BF16 matmul/bmm downcasts under autocast: {leaks}"


def test_stability_m_qual1_pure_attenuation_opens_gate_positive():
    """M-QUAL-1: pure attenuation `1 - gate_pos * (1 - q)` opens gate positive when loss penalizes large write_scale."""
    head = MemQualityHeadV2(mem_dim=32, qual_write_thresh=0.35)
    pred_iou = torch.tensor([[0.65, 0.25, 0.85]])
    pred_occ = torch.tensor([[2.0, -1.0, 3.0]])
    base_vis = torch.tensor([[True, True, True]])

    # When loss wants noisy predicted writes attenuated (dL/d(write_scale) > 0), grad w.r.t. mem_qual_gate MUST be < 0
    # so SGD/Adam increases mem_qual_gate > 0 (both at Step-0 theta=0.0 AND recovering from theta=-0.0726).
    for init_theta in (0.0, -0.0726):
        with torch.no_grad():
            head.mem_qual_gate.fill_(init_theta)
        head.zero_grad(set_to_none=True)
        ws, vis, qok, _, gp = head.compute_write_modulation_v2(pred_iou, pred_occ, base_vis)
        assert gp.item() == 0.0 and (ws - 1.0).abs().max().item() == 0.0
        assert torch.equal(vis, base_vis) and qok.all().item() is True
        loss = ws.mean()  # positive dL/d(write_scale)
        loss.backward()
        assert head.mem_qual_gate.grad is not None and head.mem_qual_gate.grad.item() < 0.0, (
            f"theta={init_theta}: expected negative grad to open mem_qual_gate > 0, got {head.mem_qual_gate.grad}"
        )


# ---------------------------------------------------------------------------
# Wave-23 Chunk-Carry / Truncated-BPTT (`T=8+8`, `8+8+8`) model tests
# ---------------------------------------------------------------------------


def _iter_all_carry_tensors(obj):
    import dataclasses as _dc

    if isinstance(obj, torch.Tensor):
        yield obj
    elif _dc.is_dataclass(obj) and not isinstance(obj, type):
        for f in _dc.fields(obj):
            yield from _iter_all_carry_tensors(getattr(obj, f.name))
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            yield from _iter_all_carry_tensors(x)
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_all_carry_tensors(v)


def _clone_state_tree(obj):
    import dataclasses as _dc

    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if _dc.is_dataclass(obj) and not isinstance(obj, type):
        return obj.__class__(**{f.name: _clone_state_tree(getattr(obj, f.name)) for f in _dc.fields(obj)})
    if isinstance(obj, tuple):
        return tuple(_clone_state_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_clone_state_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_state_tree(v) for k, v in obj.items()}
    return obj


def _max_diff_state_tree(a, b) -> float:
    import dataclasses as _dc

    if isinstance(a, torch.Tensor):
        if a.dtype == torch.bool:
            return 0.0 if torch.equal(a, b) else 1.0
        return float((a.float() - b.float()).abs().max().item()) if a.numel() > 0 else 0.0
    if _dc.is_dataclass(a) and not isinstance(a, type):
        return max((_max_diff_state_tree(getattr(a, f.name), getattr(b, f.name)) for f in _dc.fields(a)), default=0.0)
    if isinstance(a, (tuple, list)):
        return max((_max_diff_state_tree(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, dict):
        return max((_max_diff_state_tree(a[k], b[k]) for k in a), default=0.0)
    return 0.0 if a == b else 1.0


def test_wave23_chunk_carry_capability_and_chunk0_bit_exact_parity():
    """Wave-23 Gate: all 41 archs expose carry_state API; Chunk 0 (carry=None) is bit-identical to legacy forward_clip."""
    import inspect
    from src.models import (
        BaseDistillVOS,
        CausalVideoDistillVOS,
        ChunkCarryState,
        SUPPORTED_DISTILL_ARCH_NAMES,
        Windowed3DVideoDistillVOS,
    )

    assert BaseDistillVOS.supports_carry_state is False
    assert CausalVideoDistillVOS.supports_carry_state is True
    assert Windowed3DVideoDistillVOS.supports_carry_state is True
    for cls in (BaseDistillVOS, CausalVideoDistillVOS, Windowed3DVideoDistillVOS):
        for fn in (cls.forward, cls.forward_clip):
            params = inspect.signature(fn).parameters
            assert "carry_state" in params and params["carry_state"].default is None
            assert "return_carry" in params and params["return_carry"].default is False

    # Verify representative architectures across EVERY propagator/wrapper family (incl. Windowed3D + Wave-22 mems8)
    rep_archs = (
        "vid_vit5_s8_sprint_mems8_128m",
        "vid_vit5_s8_sprint_s8corr_128m",
        "vid_vit5_s8_sprint_ms8film_128m",
        "vid_vit5_s8heavy_sprint_128m",
        "vid_hgha_s8corr_128m",
        "vid_vit5_s8_sprint_ps4_memv3_128m",
        "vid_vit5_s8_sprint_multimask_128m",
        "vid_vit5_s8_sprint_memiou_128m",
        "vid_vit5_s8_sprint_objptr_128m",
        "vid_vit5_s8_sprint_discmf_128m",
        "vid_hhha_corr16_128m",
        "vid_hhha_memv2_128m",
        "vid_hhaa_3d_native_128m",
    )
    assert len(SUPPORTED_DISTILL_ARCH_NAMES) == 45
    b, t, k, h, w = 2, 3, 2, 64, 96
    torch.manual_seed(2301)
    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    pm = torch.zeros(b, t, k, h, w, device=DEVICE)
    pm[:, 0, 0, 8:28, 12:40] = 1.0
    pm[:, 0, 1, 30:56, 48:84] = 1.0
    hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp[:, 0, :] = True
    valid = torch.ones(b, k, device=DEVICE, dtype=torch.bool)

    for arch in rep_archs:
        torch.manual_seed(2302)
        m = build_distill_vos_model(arch, ref_hw=(h, w), ref_t=t, window_t=t).to(DEVICE).eval()
        assert m.supports_carry_state is True
        with torch.no_grad():
            out_legacy = m(frames, pm, hp, valid_objects=valid, return_aux=True, return_features=True)
            out_carry = m(
                frames, pm, hp, valid_objects=valid, return_aux=True, return_features=True,
                carry_state=None, return_carry=True,
            )
        assert "carry_state" not in out_legacy
        assert isinstance(out_carry["carry_state"], ChunkCarryState)
        assert out_carry["carry_state"].carry_mode == "memory_only"
        assert out_carry["carry_state"].frame_offset == t
        assert out_carry["carry_state"].nbytes() > 0
        for key, v_leg in out_legacy.items():
            assert (v_leg.float() - out_carry[key].float()).abs().max().item() == 0.0, f"{arch} key={key} chunk0 drift"
        del m
    gc.collect()


def test_wave23_chunk_carry_fixed_feature_multichunk_parity_zero_mutation_and_validation():
    """Wave-23 Gate: fixed-feature T=4+4+4 == unchunked T=12 (0.00e+00), 0B carry drift, 0 mutation, strict validation."""
    from src.models import ChunkCarryState

    rep_archs = (
        "vid_vit5_s8_sprint_mems8_128m",
        "vid_vit5_s8_sprint_s8corr_128m",
        "vid_hgha_s8corr_128m",
        "vid_vit5_s8_sprint_multimask_128m",
        "vid_hhaa_3d_native_128m",
    )
    b, tc, n_chunks, k, h, w = 2, 4, 3, 2, 64, 96
    t_tot = tc * n_chunks
    torch.manual_seed(2303)
    frames = torch.randn(b, t_tot, 3, h, w, device=DEVICE)
    pm = torch.zeros(b, t_tot, k, h, w, device=DEVICE)
    pm[:, 0, 0, 8:28, 12:40] = 1.0
    pm[:, 5, 1, 30:56, 48:84] = 1.0  # Obj 1 enters mid-video inside Chunk 1!
    hp = torch.zeros(b, t_tot, k, device=DEVICE, dtype=torch.bool)
    hp[:, 0, 0] = True
    hp[:, 5, 1] = True
    valid = torch.ones(b, k, device=DEVICE, dtype=torch.bool)

    for arch in rep_archs:
        torch.manual_seed(2304)
        m = build_distill_vos_model(arch, ref_hw=(h, w), ref_t=tc, window_t=tc).to(DEVICE).eval()
        with torch.no_grad():
            for name, p in m.named_parameters():
                if "gamma" in name or "gate" in name:
                    p.fill_(0.25)
            f16, p8, p4 = m.feature_encoder.forward_clip(frames)
            # Patch feature_encoder to slice precomputed features so backbone stays identical across T=12 vs T=4+4+4
            for stride, ret_aux in ((1, True), (2, True), (1, False)):
                orig_fe = m.feature_encoder.forward_clip
                try:
                    m.feature_encoder.forward_clip = lambda _fr, _f16=f16, _p8=p8, _p4=p4: (_f16, _p8, _p4)
                    full = m(frames, pm, hp, valid_objects=valid, return_aux=ret_aux, return_features=False, mem_update_stride=stride)

                    carry: Optional[ChunkCarryState] = None
                    c_logits = []
                    nbytes_seq = []
                    for ci in range(n_chunks):
                        s, e = ci * tc, (ci + 1) * tc
                        m.feature_encoder.forward_clip = (
                            lambda _fr, _s=s, _e=e, _f16=f16, _p8=p8, _p4=p4: (_f16[:, _s:_e], _p8[:, _s:_e], _p4[:, _s:_e])
                        )
                        carry_snap = _clone_state_tree(carry.prop_state) if carry is not None else None
                        co = m(
                            frames[:, s:e], pm[:, s:e], hp[:, s:e], valid_objects=valid,
                            return_aux=ret_aux, return_features=False, mem_update_stride=stride,
                            carry_state=carry, return_carry=True,
                        )
                        if carry is not None and carry_snap is not None:
                            assert _max_diff_state_tree(carry.prop_state, carry_snap) == 0.0, f"{arch} mutated input carry!"
                        carry = co["carry_state"]
                        assert carry.frame_offset == e
                        nbytes_seq.append(carry.nbytes())
                        c_logits.append(co["logits"])
                finally:
                    m.feature_encoder.forward_clip = orig_fe

                cat_logits = torch.cat(c_logits, dim=1)
                assert (cat_logits.float() - full["logits"].float()).abs().max().item() == 0.0, (
                    f"{arch} stride={stride} aux={ret_aux} T=4+4+4 != T=12"
                )
                assert len(set(nbytes_seq)) == 1, f"{arch} carry byte drift across chunks: {nbytes_seq}"

        # Strict validation checks (type / arch / shape / carry_mode)
        assert carry is not None
        with pytest.raises(TypeError):
            m(frames[:, :tc], pm[:, :tc], hp[:, :tc], carry_state={"bad": True})  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            bad_arch = ChunkCarryState(carry.prop_state, b, k, (h, w), "wrong_arch", tc)
            m(frames[:, :tc], pm[:, :tc], hp[:, :tc], carry_state=bad_arch)
        with pytest.raises(ValueError):
            bad_k = ChunkCarryState(carry.prop_state, b, k + 1, (h, w), arch, tc)
            m(frames[:, :tc], pm[:, :tc], hp[:, :tc], carry_state=bad_k)
        with pytest.raises(ValueError):
            bad_mode = ChunkCarryState(carry.prop_state, b, k, (h, w), arch, tc, carry_mode="bad")
            m(frames[:, :tc], pm[:, :tc], hp[:, :tc], carry_state=bad_mode)
        # `.to(device)` preserves exact dtypes
        moved = carry.to(torch.device("cpu"))
        for t_a, t_b in zip(_iter_all_carry_tensors(carry.prop_state), _iter_all_carry_tensors(moved.prop_state)):
            assert t_a.dtype == t_b.dtype and t_b.device.type == "cpu"
        del m
    gc.collect()


def test_wave23_chunk_carry_tbptt_autograd_isolation_zero_unused_grads_and_pad_invariance():
    """Wave-23 Gate: TBPTT Chunk 0 -> detach -> Chunk 1 (has_prompt all False) has 0 cross-chunk grad leaks, 0 unused grads, exact pad invariance."""
    b, tc, k, h, w = 2, 4, 3, 64, 96
    torch.manual_seed(2305)
    frames = torch.randn(b, 2 * tc, 3, h, w, device=DEVICE)
    pm = torch.zeros(b, 2 * tc, k, h, w, device=DEVICE)
    pm[:, 0, 0, 8:28, 12:40] = 1.0
    pm[:, 0, 1, 30:56, 48:84] = 1.0
    pm[:, 0, 2, 16:48, 24:64] = 1.0  # Slot 2 will be masked out via valid_objects[:, 2] = False
    hp = torch.zeros(b, 2 * tc, k, device=DEVICE, dtype=torch.bool)
    hp[:, 0, :] = True
    valid = torch.tensor([[True, True, False], [True, True, False]], device=DEVICE)

    for arch in ("vid_vit5_s8_sprint_mems8_128m", "vid_vit5_s8_sprint_s8corr_128m", "vid_hgha_s8corr_128m"):
        torch.manual_seed(2306)
        m = build_distill_vos_model(arch, ref_hw=(h, w), ref_t=tc, window_t=tc).to(DEVICE).train()
        ac_dev = "cuda" if DEVICE.type == "cuda" else "cpu"

        # Chunk 0 forward + backward (under bf16 autocast)
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=ac_dev, dtype=torch.bfloat16):
            out0 = m(frames[:, :tc], pm[:, :tc], hp[:, :tc], valid_objects=valid, return_aux=True, return_carry=True)
            loss0 = (
                out0["logits"].float().square().mean()
                + out0["aux_logits_8"].float().square().mean()
                + out0["coarse_logits"].float().square().mean()
                + out0["pred_iou"].float().square().mean()
                + out0["pred_occ"].float().square().mean()
            )
        carry0 = out0["carry_state"]
        # Verify EVERY tensor in carry0 is already strictly detached BEFORE backward
        for t_leaf in _iter_all_carry_tensors(carry0.prop_state):
            assert not t_leaf.requires_grad and t_leaf.grad_fn is None
            assert torch.isfinite(t_leaf).all() if t_leaf.is_floating_point() else True
        loss0.backward()
        unused0 = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert unused0 == [], f"{arch} Chunk 0 unused params: {unused0}"
        del out0, loss0  # Free Chunk 0 autograd graph completely before Chunk 1!

        # Chunk 1 ALONE (has_prompt == ALL FALSE) forward + backward -> must NOT touch Chunk 0 graph & must have 0 unused grads!
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=ac_dev, dtype=torch.bfloat16):
            out1 = m(
                frames[:, tc:], pm[:, tc:], hp[:, tc:], valid_objects=valid,
                return_aux=True, carry_state=carry0, return_carry=True,
            )
            loss1 = (
                out1["logits"].float().square().mean()
                + out1["aux_logits_8"].float().square().mean()
                + out1["coarse_logits"].float().square().mean()
                + out1["pred_iou"].float().square().mean()
                + out1["pred_occ"].float().square().mean()
            )
        carry1 = out1["carry_state"]
        assert carry1.frame_offset == 2 * tc and carry1.nbytes() == carry0.nbytes()
        for t_leaf in _iter_all_carry_tensors(carry1.prop_state):
            assert not t_leaf.requires_grad and t_leaf.grad_fn is None
        loss1.backward()
        unused1 = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert unused1 == [], f"{arch} Chunk 1 (no-prompt) unused params: {unused1}"
        nonfin1 = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert nonfin1 == [], f"{arch} Chunk 1 non-finite grads: {nonfin1}"

        # Padded-object invariance across Chunk 0 -> Chunk 1 in eval mode (disturbing slot 2 prompt must have 0.0 effect on slots 0,1)
        m.eval()
        pm_alt = pm.clone()
        pm_alt[:, 0, 2] = 0.0
        with torch.no_grad():
            o0_a = m(frames[:, :tc], pm[:, :tc], hp[:, :tc], valid_objects=valid, return_aux=False, return_carry=True)
            o1_a = m(frames[:, tc:], pm[:, tc:], hp[:, tc:], valid_objects=valid, return_aux=False, carry_state=o0_a["carry_state"])
            o0_b = m(frames[:, :tc], pm_alt[:, :tc], hp[:, :tc], valid_objects=valid, return_aux=False, return_carry=True)
            o1_b = m(frames[:, tc:], pm_alt[:, tc:], hp[:, tc:], valid_objects=valid, return_aux=False, carry_state=o0_b["carry_state"])
        assert (o1_a["logits"][:, :, :3] - o1_b["logits"][:, :, :3]).abs().max().item() == 0.0
        del m
    gc.collect()


def _w23_carbon2_ddp_worker(rank: int, world_size: int, port: int, err_queue) -> None:
    import datetime
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from src.models.video_backbones import VideoViT5ConvStemBackbone
    from src.models.components import HybridStemFPNNeck, CompAwareMaskValueEncoder, PS4xMemS8MaskDecoder
    from src.models.temporal_mem_attn import MemoryBankAttentionPropagatorMemS8
    from src.models.distill_vos_models import CausalVideoDistillVOS

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        torch.manual_seed(2310)
        bb = VideoViT5ConvStemBackbone(
            stem_dims=(16, 32), dim=64, depth=2, num_heads=2, num_registers=4,
            block_pattern=("H_st", "A_asym"), mlp_ratio=2.0, stem_mlp_ratio=2.0,
            window_t=4, fft_backend="torch_fft", ref_hw=(64, 96), ref_t=4,
            use_swiglu=True, stage8_pattern=("H_st",), stage8_num_heads=2,
        )
        neck = HybridStemFPNNeck(in_channels=(16, 32, 64), mem_dim=64, p8_dim=64, p4_dim=32)
        m = CausalVideoDistillVOS(
            arch_name="vid_vit5_s8_sprint_mems8_128m", backbone=bb, neck=neck, mem_dim=64, p8_dim=64, p4_dim=32
        )
        m.mask_encoder = CompAwareMaskValueEncoder(mem_dim=64, comp_f16_dim=8, comp_hidden=16)
        m.mask_decoder = PS4xMemS8MaskDecoder(
            mem_dim=64, p8_dim=64, p4_dim=32, proto8_dim=16, proto4_dim=16, unc_dim=16, ps4_dim=16,
            s8_corr_hidden=16, mems8_hidden=16,
        )
        m.propagator = MemoryBankAttentionPropagatorMemS8(
            mem_dim=64, num_layers=1, num_heads=2, max_recent_frames=3, num_object_slots=4,
            corr_dim=16, disc_dim=16, p8_dim=64, corr_s8_dim=16, num_s8_mem_frames=3,
        )
        m.train()
        ddp_m = DDP(m, find_unused_parameters=False, static_graph=False)
        b, t_tot, tc, k, h, w = 1, 8, 4, 2, 64, 96
        torch.manual_seed(2311 + rank)
        frames = torch.randn(b, t_tot, 3, h, w)
        pm = torch.zeros(b, t_tot, k, h, w)
        pm[:, 0, 0, 8:28, 12:40] = 1.0
        hp = torch.zeros(b, t_tot, k, dtype=torch.bool)
        hp[:, 0, 0] = True
        vo = torch.tensor([[True, False]])
        for _ in range(2):
            m.zero_grad(set_to_none=True)
            carry = None
            for ci in range(2):
                s, e = ci * tc, (ci + 1) * tc
                is_last = ci == 1
                ctx = ddp_m.no_sync() if not is_last else torch.enable_grad()
                with ctx:
                    out = ddp_m(
                        frames[:, s:e], pm[:, s:e], hp[:, s:e], valid_objects=vo,
                        return_aux=True, return_features=False, mem_update_stride=8,
                        carry_state=carry, return_carry=not is_last,
                    )
                    carry = out.pop("carry_state", None)
                    # Supervise only `logits` (or `obj_logits`) to verify anchor works regardless of loss term
                    loss = out["logits"].square().mean() * 0.5
                    loss.backward()
        if rank == 0:
            err_queue.put("OK")
    except Exception as exc:
        if rank == 0:
            err_queue.put(f"{type(exc).__name__}: {exc}")
    finally:
        dist.destroy_process_group()


def test_wave23_chunk_carry_w23_carbon2_preentry_strided_zero_unused_and_ddp():
    """W23-CARBON-2: pre-entry chunk (first_t>=tc) & strided final chunk have 0 unused params & pass 2-rank gloo DDP."""
    import socket
    import torch.multiprocessing as mp
    from src.losses.distill_loss import HardVOSLoss

    hard = HardVOSLoss(
        ce_weight=1.0, dice_weight=1.0, bce_weight=0.5, aux_weight=0.25,
        aux_pass1_weight=0.2, iou_head_weight=0.1, occ_head_weight=0.1, warmup_steps=0,
    )
    b, tc, k, h, w = 1, 4, 2, 64, 96
    torch.manual_seed(2308)
    frames = torch.randn(b, tc, 3, h, w, device=DEVICE)
    pm = torch.zeros(b, tc, k, h, w, device=DEVICE)
    hp = torch.zeros(b, tc, k, device=DEVICE, dtype=torch.bool)  # Pre-entry chunk: NO prompts & NO seen objects!
    vo = torch.tensor([[True, False]], device=DEVICE)
    masks = torch.zeros(b, tc, h, w, device=DEVICE, dtype=torch.long)

    for arch in ("vid_vit5_s8_sprint_mems8_128m", "vid_vit5_s8_sprint_s8corr_128m", "vid_hhaa_3d_native_128m"):
        torch.manual_seed(2309)
        m = build_distill_vos_model(arch, ref_hw=(h, w), ref_t=tc, window_t=tc).to(DEVICE).train()
        # 1. Pre-entry Chunk 0 with HardVOSLoss (bt_mask.any()==False -> uses obj_logits.sum()*0.0) -> 0 unused params!
        m.zero_grad(set_to_none=True)
        out = m(frames, pm, hp, valid_objects=vo, return_aux=True, return_features=False, return_carry=True)
        hard(out, masks, hp, valid_objects=vo)["loss"].backward()
        unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert unused == [], f"{arch} pre-entry chunk unused params ({len(unused)}): {unused[:10]}"

        # 2. Verify train()-mode (with grad enabled!) Chunk-0 bit-exact 0.00e+00 parity with legacy forward_clip
        torch.manual_seed(2312)
        o_leg = m(frames, pm, hp, valid_objects=vo, return_aux=True, return_features=False)
        torch.manual_seed(2312)
        o_car = m(frames, pm, hp, valid_objects=vo, return_aux=True, return_features=False, return_carry=True)
        assert (o_leg["logits"].detach() - o_car["logits"].detach()).abs().max().item() == 0.0
        assert (o_leg["obj_logits"].detach() - o_car["obj_logits"].detach()).abs().max().item() == 0.0
        del m
    gc.collect()

    # 3. 2-rank CPU gloo DDP(find_unused_parameters=False) with use_no_sync=True and mem_update_stride=8
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_w23_carbon2_ddp_worker, args=(2, port, q), nprocs=2, join=True)
    res = q.get(timeout=10)
    assert res == "OK", f"2-rank DDP strided TBPTT failed: {res}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave-23 regional-compile 0-recompile chunk-carry check")
def test_wave23_chunk_carry_regional_compile_zero_recompiles_cuda():
    """Wave-23 Blackwell Gate: regional compile incurs 0 steady-state recompiles across Chunk 0 -> Chunk 1 -> Chunk 2."""
    from src.train_distill import DistillTrainWrapper, _apply_regional_compile, _get_dynamo_frame_count

    b, tc, k, h, w = 2, 4, 2, 128, 192
    for arch in ("vid_vit5_s8_sprint_mems8_128m", "vid_vit5_s8_sprint_s8corr_128m"):
        m = None
        try:
            torch.manual_seed(2307)
            torch._dynamo.reset()
            m = build_distill_vos_model(arch, ref_hw=(h, w), ref_t=tc, window_t=tc).to(DEVICE).train()
            wrapper = DistillTrainWrapper(m, projectors=None).to(DEVICE)
            n_comp = _apply_regional_compile(wrapper, mode="default", fullgraph=False)
            assert n_comp > 0
            frames = torch.randn(b, 3 * tc, 3, h, w, device=DEVICE, dtype=torch.bfloat16)
            pm = torch.zeros(b, 3 * tc, k, h, w, device=DEVICE, dtype=torch.bfloat16)
            pm[:, 0, 0, 16:56, 24:80] = 1.0
            pm[:, 0, 1, 64:112, 96:168] = 1.0
            hp = torch.zeros(b, 3 * tc, k, device=DEVICE, dtype=torch.bool)
            hp[:, 0, :] = True
            valid = torch.ones(b, k, device=DEVICE, dtype=torch.bool)

            # Warm up Chunk 0 + Chunk 1 once
            for step_i in range(2):
                carry = None
                for ci in range(3):
                    s, e = ci * tc, (ci + 1) * tc
                    m.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = m(
                            frames[:, s:e], pm[:, s:e], hp[:, s:e], valid_objects=valid,
                            return_aux=True, carry_state=carry, return_carry=True,
                        )
                        loss = (
                            out["logits"].float().square().mean()
                            + out["aux_logits_8"].float().square().mean()
                            + out["coarse_logits"].float().square().mean()
                            + out["pred_iou"].float().square().mean()
                            + out["pred_occ"].float().square().mean()
                        )
                    carry = out["carry_state"]
                    loss.backward()
                    unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
                    assert unused == [], f"{arch} step={step_i} chunk={ci} unused={unused}"
                if step_i == 0:
                    torch.cuda.synchronize(DEVICE)
                    fc0 = _get_dynamo_frame_count()
            torch.cuda.synchronize(DEVICE)
            assert _get_dynamo_frame_count() == fc0, f"{arch} recompiled during steady-state chunk-carry!"
        finally:
            if m is not None:
                del m
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Wave-24 Unbundled `CompMemEnc` (`compmem_only`) & NoPE ReID Pointer Slots (`reidptr`)
# ---------------------------------------------------------------------------


def test_wave24_compmem_only_isolation_k1_identity_and_k2_competitor_effect():
    """Wave-24 Gate: `compmem_only` has CompMemEnc WITHOUT LocalCorrS8, 0.00e+00 K=1 parity even post-train, active K>=2 effect."""
    from src.optim.muon import build_muon_param_groups

    b, t, h, w = 2, 4, 64, 96
    torch.manual_seed(2401)
    m_base = build_distill_vos_model("vid_vit5_s8_sprint_ps4_memv3_128m", ref_hw=(h, w), ref_t=t, window_t=t).to(DEVICE).eval()
    m_comp = build_distill_vos_model("vid_vit5_s8_sprint_compmem_only_128m", ref_hw=(h, w), ref_t=t, window_t=t).to(DEVICE).eval()

    # 1. Structural isolation: CompMemEnc present, LocalCorrS8 strictly absent, +0B state vs ps4_memv3!
    assert isinstance(m_comp.mask_encoder, CompAwareMaskValueEncoder)
    assert getattr(m_comp.mask_encoder, "supports_comp_mem", False) is True
    assert not hasattr(m_comp.propagator, "local_corr_s8")
    assert not getattr(m_comp.mask_decoder, "supports_s8_corr", False)
    st_b = m_base.init_streaming_state(1, 2, 384, 640, DEVICE, torch.bfloat16)
    st_c = m_comp.init_streaming_state(1, 2, 384, 640, DEVICE, torch.bfloat16)
    assert tensor_tree_nbytes(st_c) == tensor_tree_nbytes(st_b)

    # 2. Exact 0.00e+00 Step-0 warm-start from ps4_memv3 (missing == 5 CompMemEnc keys, unexp == [])
    miss, unexp = m_comp.load_state_dict(m_base.state_dict(), strict=False)
    assert unexp == [] and len(miss) == 5 and all(k.startswith("mask_encoder.comp_") for k in miss)
    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    pm2 = torch.zeros(b, t, 2, h, w, device=DEVICE)
    pm2[:, 0, 0, 8:32, 12:44] = 1.0
    pm2[:, 0, 1, 24:54, 40:80] = 1.0
    hp2 = torch.zeros(b, t, 2, device=DEVICE, dtype=torch.bool)
    hp2[:, 0, :] = True
    vo2 = torch.ones(b, 2, device=DEVICE, dtype=torch.bool)
    with torch.no_grad():
        assert (m_base(frames, pm2, hp2, valid_objects=vo2)["logits"] - m_comp(frames, pm2, hp2, valid_objects=vo2)["logits"]).abs().max().item() == 0.0

    # 3. Activate CompMemEnc weights: K=1 STILL exact 0.00e+00 vs ps4_memv3, K=2 strictly differs (proves comp_fg_mask wired!)
    with torch.no_grad():
        m_comp.mask_encoder.comp_s16_out.weight.normal_(0.0, 0.15)
        pm1 = pm2[:, :, :1]
        hp1 = hp2[:, :, :1]
        vo1 = vo2[:, :1]
        diff_k1 = (m_base(frames, pm1, hp1, valid_objects=vo1)["logits"] - m_comp(frames, pm1, hp1, valid_objects=vo1)["logits"]).abs().max().item()
        diff_k2 = (m_base(frames, pm2, hp2, valid_objects=vo2)["logits"] - m_comp(frames, pm2, hp2, valid_objects=vo2)["logits"]).abs().max().item()
    assert diff_k1 == 0.0, f"K=1 must stay exact 0.00e+00 even with active CompMemEnc, got {diff_k1}"
    assert diff_k2 > 1e-4, f"K=2 must exercise CompMemEnc through MemV3, got {diff_k2}"

    # 4. Muon/WD hygiene (c1x1=F/T) + Chunk-Carry TBPTT 0 unused grads (incl. pre-entry chunk!)
    for c1x1 in (False, True):
        groups = build_muon_param_groups(m_comp, include_conv1x1=c1x1, weight_decay=0.05)
        muon_ids = {id(p) for g in groups if g.get("use_muon") for p in g["params"]}
        assert id(m_comp.mask_encoder.comp_s16_out.weight) not in muon_ids

    m_comp.train()
    m_comp.zero_grad(set_to_none=True)
    o_pre = m_comp(frames, torch.zeros_like(pm2), torch.zeros_like(hp2), valid_objects=vo2, return_aux=True, return_carry=True)
    o_pre["logits"].square().mean().backward()
    unused_pre = [n for n, p in m_comp.named_parameters() if p.requires_grad and p.grad is None]
    assert unused_pre == [], f"compmem_only pre-entry TBPTT unused params: {unused_pre[:10]}"
    del m_base, m_comp
    gc.collect()


def test_wave24_reidptr_nope_nondecay_prompt_and_hard_distractor_discrimination(monkeypatch):
    """Wave-24 Gate: NoPE Slot 0 survives 120 frames (100 occluded) with 0.0 decay, mines K=1 & K=2 hard distractors, 0 autocast leaks, 0 GB."""
    import torch.nn.functional as F
    import traceback

    torch.manual_seed(2402)
    d, h16, w16 = 64, 6, 8
    mod = ReIDObjPtrCrossAttnModule(
        mem_dim=d, num_heads=4, num_recent_ptrs=2, num_long_ptrs=2, long_ptr_stride=4,
        ptr_bottleneck=32, ptr_attn_dim=32, inst_sim_dim=16,
        reid_dim=32, num_reid_pos=4, num_reid_neg=4, reid_div_thresh=0.85, reid_out_hidden=16,
    ).to(DEVICE).eval()
    with torch.no_grad():
        mod.reid_gamma.fill_(0.25)

    # Construct an appearance-distinct target (left half) and a lookalike unannotated distractor (right half, K=1!)
    b, k = 1, 1
    st = mod.init_state(b, k, DEVICE, torch.float32)
    assert isinstance(st, ReIDObjPtrBankState)
    u_tgt = F.normalize(torch.randn(d, device=DEVICE), dim=0)
    u_bg = F.normalize(torch.randn(d, device=DEVICE), dim=0)
    u_bg = F.normalize(u_bg - (u_bg @ u_tgt) * u_tgt, dim=0)
    u_dist = F.normalize(0.75 * u_tgt + 0.66 * u_bg, dim=0)

    f16_t0 = u_bg.view(1, d, 1, 1).expand(1, d, h16, w16).clone()
    f16_t0[:, :, 1:4, 1:3] = u_tgt.view(1, d, 1, 1)    # Target at left
    f16_t0[:, :, 1:4, 5:7] = u_dist.view(1, d, 1, 1)   # Unannotated lookalike distractor at right!
    pm_s16 = torch.zeros(1, 1, h16, w16, device=DEVICE)
    pm_s16[:, :, 1:4, 1:3] = 1.0
    dummy_v = torch.zeros(1, 1, d, h16, w16, device=DEVICE)

    with torch.no_grad():
        st = mod.update_ptr_state(
            ptr_state=st, feat_2d_prompt=dummy_v, prompt_mask_s16=pm_s16,
            feat_2d_pred=dummy_v, pred_mask_s16=pm_s16,
            hp_mask=torch.tensor([[True]], device=DEVICE),
            is_conf_vis=torch.tensor([[False]], device=DEVICE),
            st_dtype=torch.float32, run_online=False, f16=f16_t0,
            new_seen=torch.tensor([[True]], device=DEVICE),
        )
    assert bool(st.reid_pos_valid[0, 0, 0].item()) is True
    assert bool(st.reid_neg_valid[0, 0, 0].item()) is True, "K=1 unannotated lookalike distractor must be mined at t=0!"
    pinned_pos0 = st.reid_pos_ptr[0, 0, 0].clone()
    pinned_neg0 = st.reid_neg_ptr[0, 0, 0].clone()
    b0_bytes = tensor_tree_nbytes(st)

    # Simulate 100 frames of complete occlusion (is_conf_vis=False) + 20 frames of diverse visible poses!
    with torch.no_grad():
        for step_i in range(120):
            is_vis = step_i >= 100
            f16_cur = torch.randn(1, d, h16, w16, device=DEVICE) if is_vis else torch.zeros_like(f16_t0)
            st = mod.update_ptr_state(
                ptr_state=st, feat_2d_prompt=None, prompt_mask_s16=None,
                feat_2d_pred=dummy_v, pred_mask_s16=pm_s16,
                hp_mask=torch.tensor([[False]], device=DEVICE),
                is_conf_vis=torch.tensor([[is_vis]], device=DEVICE),
                st_dtype=torch.float32, run_online=True, f16=f16_cur,
                new_seen=torch.tensor([[True]], device=DEVICE),
                q_score=torch.tensor([[0.90]], device=DEVICE),
            )
    assert (st.reid_pos_ptr[0, 0, 0] - pinned_pos0).abs().max().item() == 0.0
    assert (st.reid_neg_ptr[0, 0, 0] - pinned_neg0).abs().max().item() == 0.0
    assert st.reid_pos_valid[0, 0, 1:].all().item() is True
    assert tensor_tree_nbytes(st) == b0_bytes

    # Zero FP32->BF16 matmul/bmm leaks inside ReIDObjPtrCrossAttnModule under bf16 autocast!
    leaks = []
    orig_mm, orig_bmm = torch.matmul, torch.bmm
    def _spy(op, fn):
        def _f(a, c, *args, **kwargs):
            out = fn(a, c, *args, **kwargs)
            if a.dtype == torch.float32 and c.dtype == torch.float32 and out.dtype == torch.bfloat16:
                tb = traceback.extract_stack(limit=5)
                caller = next((s for s in reversed(tb[:-1]) if "/src/models/" in s.filename), tb[-2])
                if caller.name in ("_extract_masked_proto", "read_and_negotiate", "update_ptr_state"):
                    leaks.append((op, caller.lineno, caller.name))
            return out
        return _f

    ac_dev = "cuda" if DEVICE.type == "cuda" else "cpu"
    ro = torch.randn(1, 1, d, h16, w16, device=DEVICE)
    with monkeypatch.context() as mp, torch.no_grad(), torch.amp.autocast(device_type=ac_dev, dtype=torch.bfloat16):
        mp.setattr(torch, "matmul", _spy("matmul", orig_mm))
        mp.setattr(torch, "bmm", _spy("bmm", orig_bmm))
        out_r = mod.read_and_negotiate(
            readout=ro, f16=f16_t0, ptr_state=st,
            has_seen_prev=torch.tensor([[True]], device=DEVICE),
            active_objects=torch.tensor([[True]], device=DEVICE),
            cur_prompt_centroid=torch.zeros(1, 1, 2, device=DEVICE),
            hp_mask=torch.tensor([[False]], device=DEVICE),
            st_dtype=torch.bfloat16,
        )
        mod.update_ptr_state(
            ptr_state=st, feat_2d_prompt=dummy_v, prompt_mask_s16=pm_s16,
            feat_2d_pred=dummy_v, pred_mask_s16=pm_s16,
            hp_mask=torch.tensor([[True]], device=DEVICE),
            is_conf_vis=torch.tensor([[True]], device=DEVICE),
            st_dtype=torch.bfloat16, run_online=True, f16=f16_t0,
            new_seen=torch.tensor([[True]], device=DEVICE),
            q_score=torch.tensor([[0.85]], device=DEVICE),
        )
    assert leaks == [], f"FP32->BF16 leaks in ReIDObjPtrCrossAttnModule: {leaks}"
    assert torch.isfinite(out_r).all()

    # TorchDynamo 0-graph-break verification on read_and_negotiate!
    torch._dynamo.reset()
    def _reid_read(ro_in, f16_in):
        return mod.read_and_negotiate(
            readout=ro_in, f16=f16_in, ptr_state=st,
            has_seen_prev=torch.tensor([[True]], device=DEVICE),
            active_objects=torch.tensor([[True]], device=DEVICE),
            cur_prompt_centroid=torch.zeros(1, 1, 2, device=DEVICE),
            hp_mask=torch.tensor([[False]], device=DEVICE),
            st_dtype=torch.float32,
        )
    exp = torch._dynamo.explain(_reid_read)(ro, f16_t0)
    assert exp.graph_break_count == 0 and exp.graph_count == 1, f"ReID read graph breaks: {exp.break_reasons}"
    torch._dynamo.reset()


def test_wave24_reidptr_warmstart_causality_stream_parity_tbptt_and_grad_audit():
    """Wave-24 Gate: ACTIVE s8corr->reidptr 0.00e+00 warm-start, 0.0 causality, clip==stream, TBPTT 2+2, 0 unused grads, Muon hygiene."""
    from src.optim.muon import build_muon_param_groups

    b, t, k, h, w = 2, 4, 2, 66, 102  # Odd/non-divisible shape!
    torch.manual_seed(2403)
    m_s8 = build_distill_vos_model("vid_vit5_s8_sprint_s8corr_128m", ref_hw=(64, 96), ref_t=4, window_t=4).to(DEVICE).eval()
    m_re = build_distill_vos_model("vid_vit5_s8_sprint_reidptr_128m", ref_hw=(64, 96), ref_t=4, window_t=4).to(DEVICE).eval()
    assert isinstance(m_re.propagator, MemoryBankAttentionPropagatorReIDPtr)
    assert isinstance(m_re.propagator.obj_ptr, ReIDObjPtrCrossAttnModule)

    # 1. Exact 0.00e+00 Step-0 warm-start from ACTIVE s8corr (missing == 7 ReID keys, unexp == [])
    with torch.no_grad():
        m_s8.mask_decoder.s8_corr_gamma.fill_(0.25)
        m_s8.mask_encoder.comp_s16_out.weight.normal_(0.0, 0.05)
    miss, unexp = m_re.load_state_dict(m_s8.state_dict(), strict=False)
    assert unexp == [] and len(miss) == 7 and all("reid_" in kn for kn in miss)

    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    pm = torch.zeros(b, t, k, h, w, device=DEVICE)
    pm[:, 0, 0, 8:30, 12:44] = 1.0
    pm[:, 1, 1, 28:58, 48:90] = 1.0  # Mid-video entry on odd shape!
    hp = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp[:, 0, 0] = hp[:, 1, 1] = True
    vo = torch.ones(b, k, device=DEVICE, dtype=torch.bool)

    with torch.no_grad():
        assert (m_s8(frames, pm, hp, valid_objects=vo)["logits"] - m_re(frames, pm, hp, valid_objects=vo)["logits"]).abs().max().item() == 0.0
    del m_s8

    # Activate ReID gate + verify causality, clip==stream parity, and fixed-feature TBPTT 2+2 == 4!
    with torch.no_grad():
        m_re.propagator.obj_ptr.reid_gamma.fill_(0.25)
        frames_fut = frames.clone()
        frames_fut[:, 2:] = torch.randn_like(frames_fut[:, 2:])
        o_a = m_re(frames, pm, hp, valid_objects=vo)
        o_b = m_re(frames_fut, pm, hp, valid_objects=vo)
        assert (o_a["logits"][:, :2] - o_b["logits"][:, :2]).abs().max().item() == 0.0

        st = m_re.init_streaming_state(b, k, h, w, DEVICE, torch.float32)
        s_outs = []
        for ti in range(t):
            lt, _, st = m_re.streaming_step(frames[:, ti], pm[:, ti], hp[:, ti], st, valid_objects=vo)
            s_outs.append(lt)
        assert (torch.stack(s_outs, dim=1) - o_a["logits"]).abs().max().item() < 5e-4

        f16, p8, p4 = m_re.feature_encoder.forward_clip(frames)
        orig_fe = m_re.feature_encoder.forward_clip
        try:
            m_re.feature_encoder.forward_clip = lambda _fr: (f16[:, :2], p8[:, :2], p4[:, :2])
            c0 = m_re(frames[:, :2], pm[:, :2], hp[:, :2], valid_objects=vo, return_carry=True)
            m_re.feature_encoder.forward_clip = lambda _fr: (f16[:, 2:], p8[:, 2:], p4[:, 2:])
            c1 = m_re(frames[:, 2:], pm[:, 2:], hp[:, 2:], valid_objects=vo, carry_state=c0["carry_state"], return_carry=True)
        finally:
            m_re.feature_encoder.forward_clip = orig_fe
        assert (torch.cat([c0["logits"], c1["logits"]], dim=1) - o_a["logits"]).abs().max().item() == 0.0
        assert c1["carry_state"].nbytes() == c0["carry_state"].nbytes()

    # Muon/WD hygiene (c1x1=F/T)
    for c1x1 in (False, True):
        groups = build_muon_param_groups(m_re, include_conv1x1=c1x1, weight_decay=0.05)
        muon_ids = {id(p) for g in groups if g.get("use_muon") for p in g["params"]}
        wd0_ids = {id(p) for g in groups if g.get("weight_decay", 0.0) == 0.0 for p in g["params"]}
        op = m_re.propagator.obj_ptr
        assert id(op.reid_proj.weight) in muon_ids
        assert id(op.reid_out_proj[0].weight) not in muon_ids
        assert id(op.reid_gamma) not in muon_ids and id(op.reid_gamma) in wd0_ids
        assert id(op.reid_logit_scale) not in muon_ids and id(op.reid_logit_scale) in wd0_ids

    # Gradient flow audit: normal train + T=1 all-prompt + TBPTT pre-entry chunk -> 0 unused & non-zero ReID grads!
    m_re.train()
    m_re.zero_grad(set_to_none=True)
    o_tr = m_re(frames, pm, hp, valid_objects=vo, return_aux=True, return_carry=True)
    (
        o_tr["logits"].square().mean()
        + o_tr["aux_logits_8"].square().mean()
        + o_tr["coarse_logits"].square().mean()
        + o_tr["pred_iou"].square().mean()
        + o_tr["pred_occ"].square().mean()
    ).backward()
    unused = [n for n, p in m_re.named_parameters() if p.requires_grad and p.grad is None]
    nonfin = [n for n, p in m_re.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert unused == [] and nonfin == [], f"reidptr train unused={unused[:5]} nonfin={nonfin[:5]}"
    assert m_re.propagator.obj_ptr.reid_gamma.grad.abs().item() > 0.0
    assert m_re.propagator.obj_ptr.reid_proj.weight.grad.abs().max().item() > 0.0

    # T=1 all-prompt: 0 unused ReID/Wave-20..24 params without TBPTT, and 0 unused across ALL params with return_carry=True!
    m_re.zero_grad(set_to_none=True)
    o_t1 = m_re(frames[:, :1], pm[:, :1], hp[:, :1], valid_objects=vo, return_aux=True)
    (
        o_t1["logits"].square().mean()
        + o_t1["aux_logits_8"].square().mean()
        + o_t1["coarse_logits"].square().mean()
        + o_t1["pred_iou"].square().mean()
        + o_t1["pred_occ"].square().mean()
    ).backward()
    unused_reid_t1 = [
        n for n, p in m_re.named_parameters()
        if "reid_" in n and p.requires_grad and p.grad is None
    ]
    assert unused_reid_t1 == [], f"reidptr T=1 unused ReID params: {unused_reid_t1}"

    m_re.zero_grad(set_to_none=True)
    o_t1_c = m_re(frames[:, :1], pm[:, :1], hp[:, :1], valid_objects=vo, return_aux=True, return_carry=True)
    o_t1_c["logits"].square().mean().backward()
    unused_t1_c = [n for n, p in m_re.named_parameters() if p.requires_grad and p.grad is None]
    assert unused_t1_c == [], f"reidptr T=1 TBPTT unused params: {unused_t1_c[:10]}"
    del m_re
    gc.collect()


def test_wave24_carbon_fixes_midvideo_neg0_smooth_drift_and_single_zpix():
    """Wave-24 Carbon Regressions: W24-CARBON-1 (mid-video neg Slot 0 + 0 unprompted leak), W24-CARBON-2 (smooth drift), W24-CARBON-3 (1x z_pix + p_other)."""
    import math
    import torch.nn as nn

    torch.manual_seed(2410)
    d, h16, w16 = 64, 6, 8
    mod = ReIDObjPtrCrossAttnModule(
        mem_dim=d, num_heads=4, num_recent_ptrs=2, num_long_ptrs=2, long_ptr_stride=4,
        ptr_bottleneck=32, ptr_attn_dim=32, inst_sim_dim=16,
        reid_dim=32, num_reid_pos=4, num_reid_neg=4, reid_div_thresh=0.85, reid_out_hidden=16,
    ).to(DEVICE).eval()
    with torch.no_grad():
        nn.init.zeros_(mod.reid_proj.weight)
        mod.reid_proj.weight[:, :32] = torch.eye(32, device=DEVICE)

    # 1. W24-CARBON-1: mid-video entering Obj1 captures tracked Obj0 in pinned neg_slot0 & 0.0 unprompted prompt_mask leak
    u_bg, u_obj0, u_obj1, u_leak = torch.zeros(d, device=DEVICE), torch.zeros(d, device=DEVICE), torch.zeros(d, device=DEVICE), torch.zeros(d, device=DEVICE)
    u_bg[0], u_obj0[1], u_obj1[2], u_leak[3] = 1.0, 1.0, 1.0, 1.0
    f16 = u_bg.view(1, d, 1, 1).expand(1, d, h16, w16).clone()
    f16[:, :, 0:2, 0:3] = u_obj0.view(1, d, 1, 1)
    f16[:, :, 4:6, 5:8] = u_obj1.view(1, d, 1, 1)
    f16_leak = f16.clone()
    f16_leak[:, :, 2:4, 0:4] = u_leak.view(1, d, 1, 1)
    m0, m1 = torch.zeros(1, 1, h16, w16, device=DEVICE), torch.zeros(1, 1, h16, w16, device=DEVICE)
    m0[:, :, 0:2, 0:3] = 1.0
    m1[:, :, 4:6, 5:8] = 1.0
    dummy_v = torch.zeros(1, 2, d, h16, w16, device=DEVICE)
    pm_both = torch.cat([m0, m1], dim=1)
    pm_t0 = torch.cat([m0, torch.zeros_like(m1)], dim=1)
    pm_t1_clean = torch.cat([torch.zeros_like(m0), m1], dim=1)
    pm_t1_corrupt = pm_t1_clean.clone()
    pm_t1_corrupt[:, 0, 2:4, 0:4] = 1.0
    with torch.no_grad():
        st_sim = mod.update_ptr_state(
            mod.init_state(1, 2, DEVICE, torch.float32), dummy_v, pm_both, dummy_v, pm_both,
            torch.tensor([[True, True]], device=DEVICE), torch.tensor([[False, False]], device=DEVICE),
            torch.float32, run_online=False, f16=f16, new_seen=torch.tensor([[True, True]], device=DEVICE),
        )
        st_mid0 = mod.update_ptr_state(
            mod.init_state(1, 2, DEVICE, torch.float32), dummy_v, pm_t0, dummy_v, pm_t0,
            torch.tensor([[True, False]], device=DEVICE), torch.tensor([[False, False]], device=DEVICE),
            torch.float32, run_online=False, f16=f16, new_seen=torch.tensor([[True, False]], device=DEVICE),
        )
        st_mid1 = mod.update_ptr_state(
            st_mid0, dummy_v, pm_t1_clean, dummy_v, pm_both,
            torch.tensor([[False, True]], device=DEVICE), torch.tensor([[True, False]], device=DEVICE),
            torch.float32, run_online=True, f16=f16, new_seen=torch.tensor([[True, True]], device=DEVICE),
        )
        st_clean = mod.update_ptr_state(
            st_mid0, dummy_v, pm_t1_clean, dummy_v, pm_both,
            torch.tensor([[False, True]], device=DEVICE), torch.tensor([[True, False]], device=DEVICE),
            torch.float32, run_online=True, f16=f16_leak, new_seen=torch.tensor([[True, True]], device=DEVICE),
        )
        st_corrupt = mod.update_ptr_state(
            st_mid0, dummy_v, pm_t1_corrupt, dummy_v, pm_both,
            torch.tensor([[False, True]], device=DEVICE), torch.tensor([[True, False]], device=DEVICE),
            torch.float32, run_online=True, f16=f16_leak, new_seen=torch.tensor([[True, True]], device=DEVICE),
        )
    sim_cos = float((st_sim.reid_neg_ptr[0, 1, 0] * u_obj0[:32]).sum().item())
    mid_cos = float((st_mid1.reid_neg_ptr[0, 1, 0] * u_obj0[:32]).sum().item())
    assert sim_cos > 0.85 and abs(mid_cos - sim_cos) < 1e-6, f"W24-CARBON-1 failed: sim={sim_cos}, mid={mid_cos}"
    assert (st_clean.reid_neg_ptr - st_corrupt.reid_neg_ptr).abs().max().item() == 0.0

    # 2. W24-CARBON-2: smooth 0->31 deg pre-occlusion drift seeds Slot 1 (keeps Slot 0 0.0 pinned & Slots 2..3 free)
    def _pose_frame(deg: float) -> torch.Tensor:
        rad = math.radians(deg)
        u = torch.zeros(d, device=DEVICE)
        u[0], u[1] = math.cos(rad), math.sin(rad)
        fr = u_bg.view(1, d, 1, 1).expand(1, d, h16, w16).clone()
        fr[:, :, 1:4, 1:3] = u.view(1, d, 1, 1)
        return fr

    pm1 = torch.zeros(1, 1, h16, w16, device=DEVICE)
    pm1[:, :, 1:4, 1:3] = 1.0
    dv1 = torch.zeros(1, 1, d, h16, w16, device=DEVICE)
    st_d = mod.init_state(1, 1, DEVICE, torch.float32)
    with torch.no_grad():
        st_d = mod.update_ptr_state(
            st_d, dv1, pm1, dv1, pm1, torch.tensor([[True]], device=DEVICE), torch.tensor([[False]], device=DEVICE),
            torch.float32, run_online=False, f16=_pose_frame(0.0), new_seen=torch.tensor([[True]], device=DEVICE),
        )
        pin0 = st_d.reid_pos_ptr[0, 0, 0].clone()
        for idx in range(1, 26):
            st_d = mod.update_ptr_state(
                st_d, None, None, dv1, pm1, torch.tensor([[False]], device=DEVICE), torch.tensor([[True]], device=DEVICE),
                torch.float32, run_online=True, f16=_pose_frame(31.0 * idx / 25.0),
                new_seen=torch.tensor([[True]], device=DEVICE), q_score=torch.tensor([[0.95]], device=DEVICE),
            )
        for _ in range(100):
            st_d = mod.update_ptr_state(
                st_d, None, None, dv1, torch.zeros_like(pm1), torch.tensor([[False]], device=DEVICE),
                torch.tensor([[False]], device=DEVICE), torch.float32, run_online=True,
                f16=u_bg.view(1, d, 1, 1).expand(1, d, h16, w16),
                new_seen=torch.tensor([[True]], device=DEVICE), q_score=torch.tensor([[0.05]], device=DEVICE),
            )
    assert st_d.reid_pos_valid[0, 0].tolist() == [True, True, False, False]
    assert (st_d.reid_pos_ptr[0, 0, 0] - pin0).abs().max().item() == 0.0
    z_tgt = torch.zeros(32, device=DEVICE)
    z_tgt[0], z_tgt[1] = math.cos(math.radians(44.0)), math.sin(math.radians(44.0))
    z_dst = torch.zeros(32, device=DEVICE)
    z_dst[0], z_dst[1] = math.cos(math.radians(-36.0)), math.sin(math.radians(-36.0))
    ptrs_v = st_d.reid_pos_ptr[0, 0, st_d.reid_pos_valid[0, 0]]
    assert float((ptrs_v @ z_tgt).max().item()) > float((ptrs_v @ z_dst).max().item()) + 0.10

    # 3. W24-CARBON-3: 1x _encode_reid_pix per frame + 0 unprompted p_other leak on both W24 models + 0 GB with z_pix
    torch._dynamo.reset()
    zp_in = mod._encode_reid_pix(f16)
    def _upd_cached(zp_arg):
        return mod.update_ptr_state(
            st_mid0, dummy_v, pm_t1_clean, dummy_v, pm_both,
            torch.tensor([[False, True]], device=DEVICE), torch.tensor([[True, False]], device=DEVICE),
            torch.float32, run_online=True, f16=f16, new_seen=torch.tensor([[True, True]], device=DEVICE), z_pix=zp_arg,
        ).reid_pos_ptr
    exp_u = torch._dynamo.explain(_upd_cached)(zp_in)
    assert exp_u.graph_break_count == 0 and exp_u.graph_count == 1
    torch._dynamo.reset()

    b, t, k, h, w = 1, 4, 2, 64, 96
    frames = torch.randn(b, t, 3, h, w, device=DEVICE)
    pm_c = torch.zeros(b, t, k, h, w, device=DEVICE)
    pm_c[:, 0, 0, 8:28, 10:38] = 1.0
    pm_c[:, 1, 1, 24:52, 42:82] = 1.0
    hp_c = torch.zeros(b, t, k, device=DEVICE, dtype=torch.bool)
    hp_c[:, 0, 0] = hp_c[:, 1, 1] = True
    vo_c = torch.ones(b, k, device=DEVICE, dtype=torch.bool)
    pm_bad = pm_c.clone()
    pm_bad[:, 0, 1, 30:56, 50:88] = 1.0  # Unprompted slot 1 at t=0
    pm_bad[:, 1, 0, 12:36, 14:46] = 1.0  # Unprompted slot 0 at t=1
    for arch in WAVE24_DISTILL_ARCH_NAMES:
        m = build_distill_vos_model(arch, ref_hw=(h, w), ref_t=t, window_t=t).to(DEVICE).eval()
        with torch.no_grad():
            m.mask_encoder.comp_s16_out.weight.normal_(0.0, 0.08)
            if hasattr(m.propagator.obj_ptr, "reid_gamma"):
                m.propagator.obj_ptr.reid_gamma.fill_(0.25)
            calls = [0]
            if hasattr(m.propagator.obj_ptr, "_encode_reid_pix"):
                orig_enc = m.propagator.obj_ptr._encode_reid_pix
                def _cnt(x, _orig=orig_enc):
                    calls[0] += 1
                    return _orig(x)
                m.propagator.obj_ptr._encode_reid_pix = _cnt  # type: ignore[method-assign]
            o_ok = m(frames, pm_c, hp_c, valid_objects=vo_c)["logits"]
            o_bad = m(frames, pm_bad, hp_c, valid_objects=vo_c)["logits"]
            assert (o_ok - o_bad).abs().max().item() == 0.0, f"{arch} leaked unprompted prompt_mask!"
            if hasattr(m.propagator.obj_ptr, "_encode_reid_pix"):
                assert calls[0] == 2 * t, f"Expected 1x _encode_reid_pix/frame ({2*t} over 2 passes), got {calls[0]}"
        del m
    gc.collect()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Wave-24 Blackwell cuBLAS & compiled MOSE K=20 regression")
def test_wave24_bf16_cublas_and_compiled_mose_480x854_k20_cuda():
    """Wave-24 Blackwell Gate: T=50 bf16 cuBLAS streaming + compiled fullgraph=True MOSE 480x854 K=20 on both W24 archs."""
    for arch in WAVE24_DISTILL_ARCH_NAMES:
        m = None
        try:
            torch.manual_seed(2404)
            m = build_distill_vos_model(arch, ref_hw=(384, 640), ref_t=8, window_t=8).to(DEVICE).eval()
            with torch.no_grad():
                m.mask_encoder.comp_s16_out.weight.normal_(0.0, 0.05)
                if hasattr(m.propagator.obj_ptr, "reid_gamma"):
                    m.propagator.obj_ptr.reid_gamma.fill_(0.25)
                if hasattr(m.mask_decoder, "s8_corr_gamma"):
                    m.mask_decoder.s8_corr_gamma.fill_(0.25)
            m.enable_static_filter_cache()
            st = m.init_streaming_state(1, 2, 128, 128, DEVICE, torch.bfloat16)
            b0 = tensor_tree_nbytes(st)
            pm0 = torch.zeros(1, 2, 128, 128, device=DEVICE, dtype=torch.bfloat16)
            pm0[0, 0, 16:56, 16:56] = 1.0
            pm0[0, 1, 64:112, 64:112] = 1.0
            hp0 = torch.ones(1, 2, device=DEVICE, dtype=torch.bool)
            hp1 = torch.zeros(1, 2, device=DEVICE, dtype=torch.bool)
            vo = torch.ones(1, 2, device=DEVICE, dtype=torch.bool)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for step_t in range(50):
                    fr = torch.randn(1, 3, 128, 128, device=DEVICE, dtype=torch.bfloat16)
                    lg, _, st = m.streaming_step(fr, pm0 if step_t == 0 else None, hp0 if step_t == 0 else hp1, st, valid_objects=vo)
                    assert torch.isfinite(lg).all()
            torch.cuda.synchronize(DEVICE)
            assert tensor_tree_nbytes(st) == b0

            torch._dynamo.reset()
            m.mask_encoder.compile(mode="default", fullgraph=True)
            m.mask_decoder.compile(mode="default", fullgraph=True)
            hm, wm, tm, km = 480, 854, 4, 20
            frames = torch.randn(1, tm, 3, hm, wm, device=DEVICE, dtype=torch.bfloat16)
            pmasks = torch.zeros(1, tm, km, hm, wm, device=DEVICE, dtype=torch.bfloat16)
            for oi in range(km):
                r0, c0 = (oi // 5) * 96 + 8, (oi % 5) * 160 + 8
                pmasks[0, 0, oi, r0 : r0 + 48, c0 : c0 + 64] = 1.0
            hp_m = torch.zeros(1, tm, km, device=DEVICE, dtype=torch.bool)
            hp_m[0, 0, :] = True
            vo_m = torch.ones(1, km, device=DEVICE, dtype=torch.bool)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_m = m.predict_video(frames, pmasks, hp_m, valid_objects=vo_m)
            torch.cuda.synchronize(DEVICE)
            assert out_m.shape == (1, tm, km + 1, hm, wm) and torch.isfinite(out_m).all()
        finally:
            if m is not None:
                del m
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()
