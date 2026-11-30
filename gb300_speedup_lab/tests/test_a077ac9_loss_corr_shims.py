"""CPU regression suite for the `#805` Item #2 `a077ac9` compatibility shims in `loss_corr/` + `gen7b_kernels/`.

Covers (both pre-`a077ac9` callers that never pass the new kwargs, and post-`a077ac9` callers that do):
  - `gen9_decoder_2tap_ic2_fast.py`: decoder `mid_dist_margin`, IC2 `ring_proto_fn`, DeVOS / Sobel `fast_v2`.
  - `stem_decoder_lossless_wave5.py`: decoder `mid_dist_margin`, Sobel `fast_v2`.
  - `ic2_devos_fast_wave6.py`: IC2 `ring_proto_fn`, DeVOS `fast_v2` / `f4_up=None`.
  - `hr64_ridgelda_asymtopk_gen9.py`: `FlashAttention3D.forward(salience_map=)` +
    `forward_flat_registers_pending(occ_logit=, salience_map=)`.

Run:
    source /home/catid/video_model/gb300_speedup_lab/infra/env.sh
    CUDA_VISIBLE_DEVICES="" "$GB300_PYTHON" -m pytest -q \
        /home/catid/video_model/gb300_speedup_lab/tests/test_a077ac9_loss_corr_shims.py
"""

from __future__ import annotations

import inspect
import types
from typing import Any

import pytest
import torch
import torch.nn as nn

import gb300_speedup_lab.gen7b_kernels.ic2_devos_fast_wave6 as w6
import gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast as g9
import gb300_speedup_lab.loss_corr.hr64_ridgelda_asymtopk_gen9 as hr
import gb300_speedup_lab.loss_corr.stem_decoder_lossless_wave5 as w5

_SENTINEL = object()


def _kw_default(fn: Any, name: str) -> Any:
    p = inspect.signature(fn).parameters.get(name)
    return _SENTINEL if p is None else p.default


# -----------------------------------------------------------------------------
# 1. Signatures: every shimmed entry point accepts the new kwargs with default None.
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fn,name",
    [
        (g9._g9_simple_fpn_decoder_forward, "mid_dist_margin"),
        (g9._g9_iter_corr_2pass_forward, "ring_proto_fn"),
        (w5._wave5_bf16_simple_fpn_decoder_forward, "mid_dist_margin"),
        (w6._wave6_iter_corr_2pass_forward, "ring_proto_fn"),
    ],
)
def test_shim_signatures_accept_new_kwargs(fn: Any, name: str) -> None:
    assert _kw_default(fn, name) is None


# -----------------------------------------------------------------------------
# 2. Feature-detection helper (shared semantics in g9 + wave5).
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("helper", [g9._a077_decoder_uses_new_features, w5._a077_decoder_uses_new_features])
def test_decoder_new_feature_detection(helper: Any) -> None:
    pre = types.SimpleNamespace()  # pre-`a077ac9` decoder: none of the new attrs exist
    assert helper(pre) is False
    post_off = types.SimpleNamespace(
        use_fast_2tap_v2=False, use_occ_head_v2=False, hr64_ridgelda=None, s8_win_fusion=None, ring_proto_s4=None
    )
    assert helper(post_off) is False
    for attr, val in (
        ("use_fast_2tap_v2", True),
        ("use_occ_head_v2", True),
        ("hr64_ridgelda", nn.Identity()),
        ("s8_win_fusion", nn.Identity()),
        ("ring_proto_s4", nn.Identity()),
    ):
        ns = types.SimpleNamespace(**vars(post_off))
        setattr(ns, attr, val)
        assert helper(ns) is True, attr


# -----------------------------------------------------------------------------
# 3. Gen 9 decoder / IC2 / DeVOS / Sobel shims (mock originals record kwargs).
# -----------------------------------------------------------------------------


class _Rec:
    def __init__(self, ret: Any = "orig") -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.ret = ret

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, kwargs))
        return self.ret


def _fpn_args() -> tuple[Any, ...]:
    taps = [torch.zeros(1, 2, 2, 2, 8)]
    return taps, torch.zeros(2, 4, 8, 8), torch.zeros(2, 4, 4, 4), (16, 16)


def test_g9_decoder_mid_dist_margin_forwarded_only_to_accepting_orig() -> None:
    mdm = torch.ones(1, 2, 2, 2)

    # (a) post-`a077ac9` original (accepts `mid_dist_margin`) -> forwarded when non-None, omitted when None.
    def post_orig(taps, f_s2, f_s4, out_hw, *, mid_dist_margin=None, **kw):  # noqa: ANN001, ANN003
        rec_post.calls.append(((taps, f_s2, f_s4, out_hw), dict(kw, mid_dist_margin=mid_dist_margin)))
        return "post"

    rec_post = _Rec()
    dec = types.SimpleNamespace(_orig_g9_fpn_forward=post_orig)
    assert g9._g9_simple_fpn_decoder_forward(dec, *_fpn_args(), mid_dist_margin=mdm) == "post"
    assert rec_post.calls[-1][1]["mid_dist_margin"] is mdm
    assert g9._g9_simple_fpn_decoder_forward(dec, *_fpn_args()) == "post"
    assert rec_post.calls[-1][1]["mid_dist_margin"] is None

    # (b) pre-`a077ac9` original (no `mid_dist_margin`, no **kwargs) -> never receives it (no TypeError).
    def pre_orig(
        taps, f_s2, f_s4, out_hw, *, prompt_mask=None, return_aux=False, frames_rgb=None, u_flow_s16=None,  # noqa: ANN001
        occ_stats=None, slot_bias_s4=None, slot_fn_s4=None, aux0_override=None, return_feats=False,  # noqa: ANN001
    ):
        return "pre"

    dec_pre = types.SimpleNamespace(_orig_g9_fpn_forward=pre_orig)
    assert g9._g9_simple_fpn_decoder_forward(dec_pre, *_fpn_args(), mid_dist_margin=mdm) == "pre"
    assert dec_pre._orig_g9_fpn_accepts_mdm is False


def test_g9_ic2_ring_proto_fn_and_fast_v2_fallback() -> None:
    ring = lambda f, p: (f, f)  # noqa: E731
    f4 = torch.zeros(2, 4, 4, 4)
    occ = torch.zeros(1, 2, 1)

    rec = _Rec()
    ic2 = types.SimpleNamespace(_orig_g9_ic2_forward=rec, fast_v2=False, adj_s8_mlp=nn.Sequential())
    assert g9._g9_iter_corr_2pass_forward(ic2, f4, None, occ, B=1, T=2, ring_proto_fn=ring) == "orig"
    assert rec.calls[-1][1] == {"B": 1, "T": 2, "ring_proto_fn": ring}
    # None -> NOT passed (pre-`a077ac9` originals never see the kwarg); CPU tensor -> standard fallback.
    assert g9._g9_iter_corr_2pass_forward(ic2, f4, None, occ, B=1, T=2) == "orig"
    assert rec.calls[-1][1] == {"B": 1, "T": 2}

    # `fast_v2=True` (post-`a077ac9` 8-ch `unc_head` / `adj_s8_mlp=None`) -> upstream forward, no attr access.
    rec2 = _Rec()
    ic2_v2 = types.SimpleNamespace(_orig_g9_ic2_forward=rec2, fast_v2=True, adj_s8_mlp=None)
    assert g9._g9_iter_corr_2pass_forward(ic2_v2, f4, None, occ, B=1, T=2) == "orig"
    assert rec2.calls[-1][1] == {"B": 1, "T": 2}


def test_g9_devos_fast_v2_and_none_f4_up_fallback() -> None:
    f8, f4u, fs4 = torch.zeros(2, 8, 2, 2), torch.zeros(2, 8, 4, 4), torch.zeros(2, 4, 4, 4)
    rec = _Rec()
    m = types.SimpleNamespace(_orig_g9_devos_forward=rec, fast_v2=True, guide_proj=None)
    assert g9._g9_devos_skip_forward(m, f8, None, fs4) == "orig"
    assert rec.calls[-1][0][1] is None
    m2 = types.SimpleNamespace(_orig_g9_devos_forward=rec, fast_v2=False, guide_proj=nn.Identity())
    assert g9._g9_devos_skip_forward(m2, f8, None, fs4) == "orig"
    assert g9._g9_devos_skip_forward(m, f8, f4u, fs4) == "orig"


def test_g9_sobel_up2x_fast_v2_fallback() -> None:
    rec = _Rec()
    m = types.SimpleNamespace(
        _orig_g9_sobel_up2x_forward=rec, fast_v2=True, scale=2, weight_head=None, edge_head=None,
        mask_head_s2=nn.Identity(), weight_net=nn.Identity(),
    )
    f2 = torch.zeros(2, 4, 4, 4)
    assert g9._g9_sobel_up2x_forward(m, f2, (8, 8), None, logits_s2_bias=None, return_sobel_mag=True) == "orig"
    assert rec.calls[-1][1] == {"frames_rgb": None, "logits_s2_bias": None, "return_sobel_mag": True}


# -----------------------------------------------------------------------------
# 4. Wave-5 / Wave-6 shims (no saved original -> upstream *class* forward).
# -----------------------------------------------------------------------------


def test_wave5_decoder_defers_to_class_forward_with_mid_dist_margin() -> None:
    class PostDec:
        use_occ_head_v2 = True

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            return ("class", kwargs)

    mdm = torch.ones(1, 2, 2, 2)
    tag, kw = w5._wave5_bf16_simple_fpn_decoder_forward(PostDec(), *_fpn_args(), mid_dist_margin=mdm)
    assert tag == "class" and kw["mid_dist_margin"] is mdm
    # `bb0530a`: upstream class forward accepts the full Gen 10 kwarg set -> forwarded verbatim (all None here).
    tag, kw = w5._wave5_bf16_simple_fpn_decoder_forward(PostDec(), *_fpn_args())
    assert tag == "class" and kw["mid_dist_margin"] is None
    for k in w5.GEN10_DECODER_NEW_KWARGS:
        assert k in kw and kw[k] is None


def test_wave5_sobel_fast_v2_defers_to_class_forward() -> None:
    class PostSobel:
        fast_v2 = True
        weight_head = None
        edge_head = None

        def forward(self, f2: Any, out_hw: Any, frames_rgb: Any = None, **kwargs: Any) -> Any:
            return ("class", out_hw, frames_rgb, kwargs)

    out = w5._wave5_sobel_convex_upsample_forward(PostSobel(), torch.zeros(1, 4, 4, 4), (8, 8), None, return_sobel_mag=True)
    assert out == (
        "class",
        (8, 8),
        None,
        {"logits_s2_bias": None, "return_sobel_mag": True, "repeat_k": 1, "batch_size": None, "num_frames": None},
    )


def test_wave6_ic2_and_devos_defer_to_class_forward() -> None:
    ring = lambda f, p: (f, f)  # noqa: E731

    class PostIC2:
        fast_v2 = False
        adj_s8_mlp = nn.Sequential()

        def forward(self, f4_1: Any, prompt_mask: Any, occ_logits: Any, **kwargs: Any) -> Any:
            return ("class", kwargs)

    f4 = torch.zeros(2, 4, 4, 4)
    occ = torch.zeros(1, 2, 1)
    assert w6._wave6_iter_corr_2pass_forward(PostIC2(), f4, None, occ, B=1, T=2, ring_proto_fn=ring) == (
        "class",
        {"B": 1, "T": 2, "ring_proto_fn": ring},
    )
    v2 = PostIC2()
    v2.fast_v2 = True  # type: ignore[attr-defined]
    assert w6._wave6_iter_corr_2pass_forward(v2, f4, None, occ, B=1, T=2) == ("class", {"B": 1, "T": 2})

    class PostDeVOS:
        fast_v2 = True
        guide_proj = None

        def forward(self, f8: Any, f4_up: Any, f_s4: Any) -> Any:
            return ("class", f4_up)

    assert w6._wave6_devos_deformable_skip_forward(PostDeVOS(), f4, None, f4) == ("class", None)


# -----------------------------------------------------------------------------
# 5. HR64 AsymKV-TopK `salience_map` / `occ_logit` shims on a real tiny CPU `CorrHyena4DV3`.
# -----------------------------------------------------------------------------


def _tiny_model() -> nn.Module:
    from second_opt.vos.models import CorrHyena4DV3, VOSModelConfig

    torch.manual_seed(0)
    cfg = VOSModelConfig(
        img_size=128, patch_size=16, t_len=4, d_model=128, d_ff=256, n_layers=8,
        layer_pattern=("H", "G", "A", "A", "H", "G", "A", "A"), head_dim=64, stem_c2=16, stem_c4=32,
        dec_dim=64, corr_feat_dim=32, corr_out_dim=32, corr_mid_dim=32, corr_mid_out_dim=32,
        corr_mid_requery=True, use_mf_bank=True, mf_bank_dim=32, use_motion_gate=True, asym_kv_pool=True,
        asym_kv_min_hw=4, two_tap_decoder=True, use_s8_anchor_corr=True, use_s2_convex_up=False,
        use_sobel_boundary=False, num_registers=4, kernel_groups=8, kernel_hidden_dim=16, kernel_num_layers=2,
        num_blocks=2, stem_norm="gn",
    )
    return CorrHyena4DV3(cfg)


def test_hr64_mixer_and_ffrp_forward_new_kwargs_only_when_set() -> None:
    model = _tiny_model()
    blk = model.blocks[6]
    rec_mix, rec_ffrp = _Rec("mix"), _Rec("ffrp")
    # Install recorders as the "original" callables the patcher captures (instance attrs shadow class methods).
    blk.mixer.forward = rec_mix  # type: ignore[method-assign]
    blk.forward_flat_registers_pending = rec_ffrp  # type: ignore[method-assign]
    rep = hr.patch_model_hr64_ridgelda_asymtopk_gen9(
        model,
        hr.HR64AsymTopKConfig(enable_hr64_ridgelda=False, enable_asymkv_topk=True, topk_layers=(6,), asym_kv_min_hw=4),
    )
    assert rep["asymkv_topk_layers"] == [6]
    assert blk.mixer.forward is not rec_mix and blk.forward_flat_registers_pending is not rec_ffrp
    bus = model._gen9_hr64_state_bus

    x = torch.zeros(2, 4 + 2 * 4 * 4, 128)
    sal = torch.rand(2, 1, 4, 4)
    occ = torch.zeros(2, 2, 1)

    # (a) No active top-k -> fallback; new kwargs omitted when None (pre-`a077ac9` signature safe).
    bus["topk_idx"], bus["topk_thw"] = None, None
    assert blk.mixer(x, grid_thw=(2, 4, 4), n_prefix_tokens=4) == "mix"
    assert "salience_map" not in rec_mix.calls[-1][1]
    assert blk.mixer(x, grid_thw=(2, 4, 4), n_prefix_tokens=4, salience_map=sal) == "mix"
    assert rec_mix.calls[-1][1]["salience_map"] is sal

    assert blk.forward_flat_registers_pending(x, None, grid_thw=(2, 4, 4), n_prefix_tokens=4) == "ffrp"
    kw = rec_ffrp.calls[-1][1]
    assert "occ_logit" not in kw and "salience_map" not in kw
    assert blk.forward_flat_registers_pending(
        x, None, grid_thw=(2, 4, 4), n_prefix_tokens=4, occ_logit=occ, salience_map=sal
    ) == "ffrp"
    kw = rec_ffrp.calls[-1][1]
    assert kw["occ_logit"] is occ and kw["salience_map"] is sal

    # (b) Active HR64 top-k BUT upstream native `salience_map` present -> upstream owns the call.
    bus["topk_idx"], bus["topk_thw"] = torch.zeros(2, 1, 4, dtype=torch.long), (2, 4, 4)
    calls_before = bus["topk_calls"]
    assert blk.mixer(x, grid_thw=(2, 4, 4), n_prefix_tokens=4, salience_map=sal) == "mix"
    assert blk.forward_flat_registers_pending(
        x, None, grid_thw=(2, 4, 4), n_prefix_tokens=4, salience_map=sal
    ) == "ffrp"
    assert bus["topk_calls"] == calls_before
    bus["topk_idx"], bus["topk_thw"] = None, None
    assert hr.unpatch_model_hr64_ridgelda_asymtopk_gen9(model) is True


# -----------------------------------------------------------------------------
# 6. `#919`: Q2 `MidTrunkDualCorrBlockV3` / MF-bank forwards honor the `a077ac9` output contract.
# -----------------------------------------------------------------------------


def test_q2_mid_corr_v3_a077ac9_contract_chimera_cpu() -> None:
    import copy

    from second_opt.vos.models import build_vos_model

    from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import patch_mfbank_corr_q2_wave7

    torch.manual_seed(0)
    m_ref = build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_chimera",
        t_len=4, img_size=64, hyena_backend="pytorch", grad_checkpoint=False,
    )
    with torch.no_grad():
        for p in m_ref.parameters():
            if p.abs().max().item() == 0.0:
                p.normal_(0.0, 0.02)
    m_q2 = copy.deepcopy(m_ref)
    rep = patch_mfbank_corr_q2_wave7(m_q2, patch_mf_bank=True, compile_corr_in=False, compile_mid_corr=False)
    assert rep.patched_mf_bank == 1
    # `bb0530a` Gen 10 multi-object V3 forward is left native (fail-safe); older bases get the Wave-7D forward.
    assert rep.patched_mid_corr_v3 + rep.skipped_mid_corr_v3_gen10 == 1

    prompt = (torch.rand(2, 1, 64, 64) > 0.7).float()
    x_mid = torch.randn(2, 4, 4, 4, 64)
    ref = m_ref.mid_corr_block(x_mid, prompt)
    out = m_q2.mid_corr_block(x_mid, prompt)
    assert set(out) == set(ref)
    for k in ("delta_x", "occ_logit_mid", "salience_map", "dist_margin", "conf"):
        assert ref[k] is not None and out[k] is not None, k
        assert torch.allclose(out[k].float(), ref[k].float(), atol=1e-5, rtol=0.0), k


def test_q2_mid_corr_v3_gen10_left_native_and_k2_parity_cpu() -> None:
    """`bb0530a`: the Gen 10 multi-object V3 forward must stay native (exact K=1 and K=2 parity, new kwargs OK)."""
    import copy
    import inspect

    from second_opt.vos.models import MidTrunkDualCorrBlockV3, build_vos_model

    from gb300_speedup_lab.gen7b_kernels.mfbank_corr_q2_wave7 import patch_mfbank_corr_q2_wave7

    if "valid_objects" not in inspect.signature(MidTrunkDualCorrBlockV3.forward).parameters:
        pytest.skip("pre-Gen-10 upstream base")
    torch.manual_seed(0)
    m_ref = build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_chimera",
        t_len=4, img_size=64, hyena_backend="pytorch", grad_checkpoint=False,
    )
    with torch.no_grad():
        for p in m_ref.parameters():
            if p.abs().max().item() == 0.0:
                p.normal_(0.0, 0.02)
    m_q2 = copy.deepcopy(m_ref)
    rep = patch_mfbank_corr_q2_wave7(m_q2, patch_mf_bank=True, compile_corr_in=False, compile_mid_corr=False)
    assert rep.skipped_mid_corr_v3_gen10 == 1 and rep.patched_mid_corr_v3 == 0
    assert "forward" not in m_q2.mid_corr_block.__dict__
    # Idempotent re-patch keeps it native.
    rep2 = patch_mfbank_corr_q2_wave7(m_q2, patch_mf_bank=True, compile_corr_in=False, compile_mid_corr=False)
    assert rep2.skipped_mid_corr_v3_gen10 == 1 and "forward" not in m_q2.mid_corr_block.__dict__
    x_mid = torch.randn(2, 4, 4, 4, 64)
    for K in (1, 2):
        prompt = (torch.rand(2, K, 64, 64) > 0.7).float()
        valid = torch.ones(2, K, dtype=torch.bool)
        ref = m_ref.mid_corr_block(x_mid, prompt, valid_objects=valid)
        out = m_q2.mid_corr_block(x_mid, prompt, valid_objects=valid)
        assert set(out) == set(ref)
        for k, v in ref.items():
            if isinstance(v, torch.Tensor):
                assert torch.allclose(out[k].float(), v.float(), atol=1e-5, rtol=0.0), (K, k)


# -----------------------------------------------------------------------------
# 7. `#933`: DDP-style wrappers (`.module` without `._orig_mod`) + S19 add2 broadcast/dtype guard.
# -----------------------------------------------------------------------------


class _DDPLike(nn.Module):
    """Mimics `DistributedDataParallel`: exposes `.module` and has NO `._orig_mod` attribute."""

    def __init__(self, mod: nn.Module) -> None:
        super().__init__()
        self.module = mod


def test_patchers_unwrap_ddp_like_wrappers_cpu() -> None:
    from second_opt.vos.models import build_vos_model

    from gb300_speedup_lab.loss_corr import s17_stem_gdn2_640_fast as s17
    from gb300_speedup_lab.loss_corr import s19_2tap_vosloss_fast as s19

    with torch.device("meta"):
        model = build_vos_model(
            "corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8",
            use_ptr_dist_bank=True, ptr_dist_k_fg=4, ptr_dist_k_neg=4,
        )
    wrapped = _DDPLike(model)
    assert not hasattr(wrapped, "_orig_mod")
    rep19 = s19.patch_s19_2tap_vosloss_fast(wrapped)
    assert rep19.patched_groupnorms > 0 and rep19.patched_patch_embed == 1
    assert s19.unpatch_s19_2tap_vosloss_fast(wrapped) > 0
    rep17 = s17.patch_s17_stem_gdn2_640_fast(wrapped)
    assert int(rep17.patched_groupnorms) > 0
    s17.unpatch_s17_stem_gdn2_640_fast(wrapped)
    rep_g9 = g9.patch_gen9_decoder_2tap_ic2_fast(wrapped)
    assert rep_g9.patched_fpn_decoder == 1
    assert g9.unpatch_gen9_decoder_2tap_ic2_fast(wrapped) > 0
    rep_w5 = w5.patch_stem_decoder_lossless_wave5(wrapped)
    assert rep_w5.patched_decoders_interp + rep_w5.patched_sobel_edges_bf16 + rep_w5.patched_stems_p4 >= 1
    rep_w6 = w6.patch_ic2_devos_fast_wave6(wrapped, apply_fused_gn_gelu=False)
    assert rep_w6.patched_iter_corr_2pass + rep_w6.patched_devos_skip >= 1


def test_s19_add2_gn_gelu_broadcast_and_dtype_mismatch_take_reference_path() -> None:
    import torch.nn.functional as F

    from gb300_speedup_lab.loss_corr.s19_2tap_vosloss_fast import s19_fused_add2_groupnorm_gelu

    torch.manual_seed(0)
    a = torch.randn(1, 32, 2, 2, dtype=torch.float32)
    w = torch.randn(32)
    bias = torch.randn(32)
    for b in (torch.randn(1, 32, 1, 1), torch.randn(1, 32, 2, 2, dtype=torch.float64)):
        y = s19_fused_add2_groupnorm_gelu(a, b, w, bias, num_groups=8, eps=1e-5)
        h = a + b
        ref = F.gelu(F.group_norm(h, 8, w.to(h.dtype), bias.to(h.dtype), 1e-5))
        assert y.dtype == ref.dtype and y.shape == ref.shape
        assert torch.allclose(y, ref, atol=0.0, rtol=0.0)


# -----------------------------------------------------------------------------
# 8. `#933-11`: HR64 re-apply / native-matcher guard / plain-callable S8 restore / fallback recursion.
# -----------------------------------------------------------------------------


def test_hr64_identical_reapply_keeps_trained_matcher_and_unpatch_restores_plain_callable() -> None:
    model = _tiny_model()
    dec = model.decoder
    cfg = hr.HR64AsymTopKConfig(enable_hr64_ridgelda=True, enable_asymkv_topk=False, d_lda=16, fuse_hidden=32)

    # A plain (non-Module) callable at `s8_anchor_corr`, as S8-window-fusion installs.
    plain = lambda f8, f_s4, pm, uf, B, T: f8  # noqa: E731
    dec._modules.pop("s8_anchor_corr", None)
    object.__setattr__(dec, "s8_anchor_corr", plain)

    rep1 = hr.patch_model_hr64_ridgelda_asymtopk_gen9(model, cfg)
    assert rep1["hr64_installed"] is True
    matcher = dec.s8_anchor_corr.hr64
    with torch.no_grad():
        next(matcher.parameters()).fill_(3.0)
    ids = [id(p) for p in model.parameters()]
    rep2 = hr.patch_model_hr64_ridgelda_asymtopk_gen9(model, cfg)  # identical config -> no-op
    assert rep2 == rep1
    assert dec.s8_anchor_corr.hr64 is matcher and float(next(matcher.parameters()).mean()) == 3.0
    assert [id(p) for p in model.parameters()] == ids

    assert hr.unpatch_model_hr64_ridgelda_asymtopk_gen9(model) is True
    assert dec.s8_anchor_corr is plain and "s8_anchor_corr" not in dec._modules
    assert getattr(model, "_gen9_hr64_asymtopk_patched", False) is False


def test_hr64_refuses_second_matcher_on_native_hr64_decoder() -> None:
    from second_opt.vos.models import build_vos_model

    m = build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_hr64_asymtopk",
        t_len=4, img_size=64, hyena_backend="pytorch", grad_checkpoint=False,
    )
    assert getattr(m.decoder, "hr64_ridgelda", None) is not None
    with pytest.raises(ValueError, match="native `hr64_ridgelda`"):
        hr.patch_model_hr64_ridgelda_asymtopk_gen9(m, hr.HR64AsymTopKConfig(enable_hr64_ridgelda=True, enable_asymkv_topk=False))


def test_hr64_asymkv_fallback_calls_pre_patch_forward_not_itself() -> None:
    model = _tiny_model()
    blk = model.blocks[6]
    rec = _Rec("orig")
    blk.mixer.forward = rec  # type: ignore[method-assign]
    hr.patch_model_hr64_ridgelda_asymtopk_gen9(
        model,
        hr.HR64AsymTopKConfig(enable_hr64_ridgelda=False, enable_asymkv_topk=True, topk_layers=(6,), asym_kv_min_hw=4),
    )
    bus = model._gen9_hr64_state_bus
    bus["topk_idx"], bus["topk_thw"] = torch.zeros(2, 1, 4, dtype=torch.long), (2, 4, 4)
    x = torch.zeros(2, 4 + 2 * 4 * 4, 128)
    bad_mask = torch.ones(36, 7, dtype=torch.bool)  # KV length mismatch -> helper must fall back
    assert blk.mixer(x, grid_thw=(2, 4, 4), n_prefix_tokens=4, attn_mask=bad_mask) == "orig"
    assert rec.calls and rec.calls[-1][1]["attn_mask"] is bad_mask
    bus["topk_idx"], bus["topk_thw"] = None, None
    assert hr.unpatch_model_hr64_ridgelda_asymtopk_gen9(model) is True
    assert "_hr64_orig_mixer_forward" not in blk.mixer.__dict__


def test_s19_add2_reference_paths_promote_and_accept_gelu_aliases() -> None:
    """#988 [P2]: broadcast/mixed-dtype add2 fallbacks accept `"exact"`/`None` GELU aliases and keep FP64."""
    import torch.nn.functional as F

    from gb300_speedup_lab.loss_corr.s19_2tap_vosloss_fast import (
        s19_add2_groupnorm_gelu_pytorch,
        s19_fused_add2_groupnorm_gelu,
    )

    torch.manual_seed(0)
    a = torch.randn(1, 32, 2, 2)
    b64 = torch.randn(1, 32, 2, 2, dtype=torch.float64)
    b64[0, 0, 0, 0] += 2.0 ** -30
    w, bias = torch.randn(32), torch.randn(32)
    gn = F.group_norm(a + b64, 8, w.double(), bias.double(), 1e-5)
    ref = F.gelu(gn)
    for approx, expect in (("exact", ref), ("none", ref), (None, gn)):  # S19 convention: None == GN only
        y = s19_fused_add2_groupnorm_gelu(a, b64, w, bias, num_groups=8, eps=1e-5, gelu_approximate=approx)
        assert y.dtype == torch.float64 and torch.allclose(y, expect, atol=0.0, rtol=0.0), approx
    y_ref = s19_add2_groupnorm_gelu_pytorch(a, b64, w, bias, num_groups=8, eps=1e-5)
    assert y_ref.dtype == torch.float64 and torch.allclose(y_ref, ref, atol=0.0, rtol=0.0)


def test_hr64_asymkv_compressed_kv_rejects_is_causal() -> None:
    """#1035: compressed AsymKV-TopK must fail fast on `is_causal=True` instead of silently dropping causality."""
    model = _tiny_model()
    attn = model.blocks[6].mixer
    x = torch.randn(2, 4 + 2 * 4 * 4, 128)
    tk = torch.zeros(2, 1, 4, dtype=torch.long)
    with pytest.raises(NotImplementedError, match="cannot honor is_causal=True"):
        hr.forward_fa3d_asymkv_topk(
            attn, x, thw=(2, 4, 4), n_prefix_tokens=4, topk_idx=tk, is_causal=True, stride_override=2
        )


def test_hr64_rejected_native_reconfig_keeps_existing_install() -> None:
    """#1054: a rejected native-matcher re-config must not tear down a working AsymKV-TopK install."""
    from second_opt.vos.models import build_vos_model

    m = build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_hr64_asymtopk",
        t_len=4, img_size=64, hyena_backend="pytorch", grad_checkpoint=False,
    )
    rep = hr.patch_model_hr64_ridgelda_asymtopk_gen9(
        m, hr.HR64AsymTopKConfig(enable_hr64_ridgelda=False, enable_asymkv_topk=True)
    )
    assert getattr(m, "_gen9_hr64_asymtopk_patched", False) is True
    with pytest.raises(ValueError, match="native `hr64_ridgelda`"):
        hr.patch_model_hr64_ridgelda_asymtopk_gen9(m, hr.HR64AsymTopKConfig(enable_hr64_ridgelda=True))
    assert getattr(m, "_gen9_hr64_asymtopk_patched", False) is True
    assert m._gen9_hr64_asymtopk_saved["report"] == rep
    assert hr.unpatch_model_hr64_ridgelda_asymtopk_gen9(m) is True
