"""CPU compatibility tests for Track-2 `#803`/`#805` `a077ac9` forward-signature shims."""

from __future__ import annotations

import inspect
import threading
import types
from typing import Any

import torch

from gb300_frontier_archs.gen9_frontier.arch_pillars import _gen9_decoder_forward_with_q8
from gb300_frontier_archs.gen9_frontier.g9a_6_gdnfreeze_motion import (
    _g9a6_s16_q8_decoder_forward,
    _gdn2_layer5_forward_from_qkv_with_freeze,
)
from gb300_frontier_archs.gen9_frontier.s8_window_fusion_v2_fast import _g9a7_unified_decoder_forward
from gb300_frontier_archs.synthetic_t16.b1_longstride_aug import (
    B1LongStrideConfig,
    gpu_vos_augment_b1,
    patch_prefetcher_b1_aug,
    unpatch_prefetcher_b1_aug,
)
from gb300_frontier_archs.synthetic_t16.g9a5_hr64_asymtopk_180s_runner import (
    G9A5Spec,
    _g9a5_s16_hr64_decoder_forward,
    attach_g9a5_runtime_hooks,
    unpatch_g9a5_runtime_hooks,
)


def test_track2_decoder_wrappers_accept_mid_dist_margin() -> None:
    """All Track-2 SimpleFPNSkipDecoder forward wrappers accept a077ac9 `mid_dist_margin=None`."""
    for fn in (
        _gen9_decoder_forward_with_q8,
        _g9a6_s16_q8_decoder_forward,
        _g9a7_unified_decoder_forward,
        _g9a5_s16_hr64_decoder_forward,
    ):
        params = inspect.signature(fn).parameters
        assert "mid_dist_margin" in params, f"{fn.__name__} missing mid_dist_margin"
        assert params["mid_dist_margin"].default is None


def test_gdn2_layer5_freeze_wrapper_accepts_occ_logit_kwargs() -> None:
    """`_gdn2_layer5_forward_from_qkv_with_freeze` accepts `occ_logit=None, occ_logit_mid=None`."""
    params = inspect.signature(_gdn2_layer5_forward_from_qkv_with_freeze).parameters
    assert "occ_logit" in params and params["occ_logit"].default is None
    assert "occ_logit_mid" in params and params["occ_logit_mid"].default is None

    # When freeze_gate is None, cleanly delegates to _orig_g9a6_forward_from_qkv without TypeError
    called: dict[str, Any] = {}

    class _DummyGDN2:
        def __init__(self) -> None:
            self._g9a6_freeze_state_box = {"occ_logit_mid": torch.zeros(1, 2, 1)}
            self._g9a6_freeze_gate_ref = None

        def _orig_g9a6_forward_from_qkv(self, x_flat, q_flat, k_flat, v_flat, **kw):
            called.update(kw)
            return x_flat

    dummy = _DummyGDN2()
    x = torch.zeros(1, 4, 8)
    out = _gdn2_layer5_forward_from_qkv_with_freeze(
        dummy,
        x,
        x,
        x,
        x,
        B=1,
        L=4,
        thw=(1, 2, 2),
        is_5d=False,
        occ_logit=torch.ones(1, 1, 1),
        occ_logit_mid=torch.ones(1, 1, 1),
    )
    assert out is x
    assert dummy._g9a6_freeze_state_box == {}
    assert called["B"] == 1 and called["thw"] == (1, 2, 2)


def test_b1_patched_compiled_aug_accepts_use_b1_skip_and_caches_per_flag(monkeypatch) -> None:
    """`patch_prefetcher_b1_aug` accepts a077ac9 `use_b1_skip` kwarg and includes it in cache key."""
    from gb300_frontier_archs.synthetic_t16 import b1_longstride_aug as _b1

    build_calls: list[int] = []

    def _fake_build(**kwargs: Any):
        build_calls.append(len(build_calls) + 1)
        idx = len(build_calls)
        return lambda *a, **k: idx

    monkeypatch.setattr(_b1, "build_compiled_b1_aug", _fake_build)

    class _FakePrefetcher:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.dtype = torch.bfloat16
            self.training = True
            self.augment = True
            self._compile_gpu_aug = False
            self._aug_lock = threading.Lock()
            self.aug_kwargs: dict[str, Any] = {}
            self._ever_enabled_augs: set[str] = set()
            self._compiled_aug_fn = None
            self._compiled_aug_sig = None
            self._probs_host_pin = None
            self._probs_host_np = None
            self._probs_gpu = None
            self.loader = types.SimpleNamespace(dataset=types.SimpleNamespace(dataset_names=["davis"]))

        def set_aug_probs(self, *args: Any, **kwargs: Any) -> None:
            pass

        def get_aug_probs(self) -> dict[str, float]:
            return {}

        def _get_or_build_compiled_aug(self, *args: Any, **kwargs: Any) -> Any:
            return None

        def _build_gpu_batch_async(self, *, block: bool = True) -> Any:
            return None

        def next_batch(self) -> Any:
            return None

    pref = _FakePrefetcher()
    patch_prefetcher_b1_aug(pref, B1LongStrideConfig())
    try:
        fn_false = pref._get_or_build_compiled_aug({}, frozenset(), 8, False, True, use_b1_skip=False)
        fn_false_cached = pref._get_or_build_compiled_aug({}, frozenset(), 8, False, True, use_b1_skip=False)
        fn_true = pref._get_or_build_compiled_aug({}, frozenset(), 8, False, True, use_b1_skip=True)
        # Positional 5-arg legacy call still works (defaults use_b1_skip=False)
        fn_legacy = pref._get_or_build_compiled_aug({}, frozenset(), 8, False, True)
        assert fn_false is fn_false_cached
        assert fn_true is not fn_false
        assert fn_legacy is not fn_true
        assert len(build_calls) == 3
    finally:
        assert unpatch_prefetcher_b1_aug(pref) is True

    # Verify gpu_vos_augment_b1 accepts a077ac9 `temporal_stride_mode` unpacked via **aug_kw!
    aug_params = inspect.signature(gpu_vos_augment_b1).parameters
    assert "temporal_stride_mode" in aug_params
    assert aug_params["temporal_stride_mode"].default == "legacy"
    rgb = torch.randint(0, 255, (1, 2, 16, 16, 3), dtype=torch.uint8)
    msk = torch.ones((1, 2, 16, 16), dtype=torch.float32)
    val = torch.ones((1, 2), dtype=torch.bool)
    out_frames, *_ = gpu_vos_augment_b1(
        rgb, msk, val, training=False, temporal_stride_mode="legacy"
    )
    assert out_frames.shape == (1, 2, 3, 16, 16)


def test_g9a5_runtime_hooks_accept_occ_logit_and_salience_map() -> None:
    """`attach_g9a5_runtime_hooks` patches mixer.forward & ffrp to accept a077ac9 kwargs cleanly."""
    from second_opt.vos import attention_3d as a3d

    seen_mixer_kw: dict[str, Any] = {}
    seen_ffrp_kw: dict[str, Any] = {}

    class _MockFA3D(a3d.FlashAttention3D):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.asym_kv_pool = True
            self.asym_kv_min_hw = 24

        def forward(
            self,
            x: torch.Tensor,
            *,
            grid_thw=None,
            is_causal=None,
            attn_mask=None,
            n_prefix_tokens: int = 0,
            external_kv=None,
            return_kv: bool = False,
            v0_resid=None,
            v_resid_lambda=None,
            salience_map=None,
        ):
            seen_mixer_kw["salience_map"] = salience_map
            return x

    class _MockBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.kind = "A"
            self.mixer = _MockFA3D()

        def forward_flat_registers_pending(
            self,
            x_cat: torch.Tensor,
            pending_res=None,
            *,
            grid_thw,
            n_prefix_tokens: int,
            prompt_mask=None,
            v0_resid=None,
            return_kv: bool = False,
            defer_output_residual: bool = False,
            return_x_in_sum: bool = False,
            occ_logit=None,
            salience_map=None,
        ):
            seen_ffrp_kw["occ_logit"] = occ_logit
            seen_ffrp_kw["salience_map"] = salience_map
            return x_cat

    class _MockModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mid_corr_block = torch.nn.Identity()
            self.decoder = torch.nn.Identity()
            self.blocks = torch.nn.ModuleList([_MockBlock() for _ in range(8)])

    model = _MockModel()
    spec = G9A5Spec()
    rep = attach_g9a5_runtime_hooks(model, spec)
    assert rep["asymkv_topk_layers"] == [6, 7]
    try:
        blk = model.blocks[6]
        x = torch.zeros(1, 8, 16)
        sal = torch.ones(1, 1, 2, 2)
        occ = torch.ones(1, 1, 1)
        # Fallback path (no topk in state_bus) forwards salience_map & occ_logit cleanly!
        blk.mixer.forward(x, grid_thw=(1, 2, 2), salience_map=sal)
        blk.forward_flat_registers_pending(
            x, grid_thw=(1, 2, 2), n_prefix_tokens=0, occ_logit=occ, salience_map=sal
        )
        assert seen_mixer_kw["salience_map"] is sal
        assert seen_ffrp_kw["occ_logit"] is occ
        assert seen_ffrp_kw["salience_map"] is sal
    finally:
        unpatch_g9a5_runtime_hooks(model)

    # Also verify pre-a077ac9 orig_fn (without salience_map/occ_logit) does NOT raise TypeError!
    class _LegacyFA3D(a3d.FlashAttention3D):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.asym_kv_pool = True
            self.asym_kv_min_hw = 24

        def forward(
            self,
            x: torch.Tensor,
            *,
            grid_thw=None,
            is_causal=None,
            attn_mask=None,
            n_prefix_tokens: int = 0,
            external_kv=None,
            return_kv: bool = False,
            v0_resid=None,
            v_resid_lambda=None,
        ):
            return x

    class _LegacyBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.kind = "A"
            self.mixer = _LegacyFA3D()

        def forward_flat_registers_pending(
            self,
            x_cat: torch.Tensor,
            pending_res=None,
            *,
            grid_thw,
            n_prefix_tokens: int,
            prompt_mask=None,
            v0_resid=None,
            return_kv: bool = False,
            defer_output_residual: bool = False,
            return_x_in_sum: bool = False,
        ):
            return x_cat

    class _LegacyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mid_corr_block = torch.nn.Identity()
            self.decoder = torch.nn.Identity()
            self.blocks = torch.nn.ModuleList([_LegacyBlock() for _ in range(8)])

    legacy_model = _LegacyModel()
    rep_leg = attach_g9a5_runtime_hooks(legacy_model, spec)
    assert rep_leg["asymkv_topk_layers"] == [6, 7]
    try:
        blk = legacy_model.blocks[6]
        x = torch.zeros(1, 8, 16)
        assert blk.mixer.forward(x, grid_thw=(1, 2, 2), salience_map=None) is x
        assert (
            blk.forward_flat_registers_pending(
                x, grid_thw=(1, 2, 2), n_prefix_tokens=0, occ_logit=None, salience_map=None
            )
            is x
        )
    finally:
        unpatch_g9a5_runtime_hooks(legacy_model)


def test_a077ac9_plain_none_slots_do_not_block_add_module_and_q8_call_is_noop() -> None:
    """a077ac9 mid/decoder blocks pre-declare `obj_dist_q8` / `s8_win_fusion` / `ring_proto_s4` as plain `None`
    attrs; `add_module` on those raised KeyError. The patchers must clear the plain slot, and upstream's native
    `self.obj_dist_q8(x_norm, prompt_mask, p_mid, conf)` call must be an exact no-op on our Q8 modules."""
    from gb300_frontier_archs.gen9_frontier.arch_pillars import (
        CausalObjDistQ8,
        _a077ac9_clear_plain_q8_slot,
    )
    from gb300_frontier_archs.gen9_frontier.causal_objdist_q8_triton import (
        CausalObjDistQ8Triton,
        _a077ac9_clear_plain_q8_slot as _clear_triton,
    )

    for clear in (_a077ac9_clear_plain_q8_slot, _clear_triton):
        mid = torch.nn.Module()
        mid.obj_dist_q8 = None  # plain attr (not in _modules), exactly like a077ac9
        assert "obj_dist_q8" in mid.__dict__ and "obj_dist_q8" not in mid._modules
        clear(mid)
        mid.add_module("obj_dist_q8", torch.nn.Linear(2, 2))  # must not raise KeyError
        assert "obj_dist_q8" in mid._modules
        clear(mid)  # idempotent: a registered module is never deleted
        assert "obj_dist_q8" in mid._modules

    x_norm = torch.randn(1, 2, 3, 4, 8, dtype=torch.bfloat16)
    p_mid = torch.rand(1, 2, 3, 4)
    for cls in (CausalObjDistQ8, CausalObjDistQ8Triton):
        q8 = cls.__new__(cls)
        torch.nn.Module.__init__(q8)
        delta, margin = q8(x_norm, torch.ones(1, 2, 3, 4), p_mid, torch.ones(1, 2))
        assert delta.dtype == x_norm.dtype and float(delta) == 0.0
        assert margin.shape == p_mid.shape and margin.dtype == torch.float32 and not margin.any()

    for name, site in (("s8_win_fusion", "dec"), ("ring_proto_s4", "dec")):
        dec = torch.nn.Module()
        setattr(dec, name, None)
        if name in dec.__dict__ and name not in dec._modules:
            del dec.__dict__[name]
        dec.add_module(name, torch.nn.Identity())
        assert name in dec._modules


def test_chimera_decoders_fail_fast_in_gen9_patchers() -> None:
    """a077ac9 Chimera decoders (OccHead-v2 / fast-2tap-v2 / HR64 RidgeLDA) are not supported by the Gen9 forward
    replacements; every patcher must raise a clear RuntimeError at patch time (not crash on the first forward)."""
    import pytest

    from gb300_frontier_archs.gen9_frontier.arch_pillars import assert_pre_chimera_decoder, patch_causal_obj_dist_q8
    from gb300_frontier_archs.gen9_frontier.g9a_6_gdnfreeze_motion import (
        patch_g9a6_complete_pillar,
        patch_g9a6_gdnfreeze_motion,
    )
    from gb300_frontier_archs.gen9_frontier.s8_window_fusion_v2_fast import (
        patch_ring_proto_ps4x_fast,
        patch_s8_window_fusion_v2_fast,
    )
    from gb300_frontier_archs.gen9_frontier.causal_objdist_q8_triton import patch_causal_obj_dist_q8_triton

    class _Dec(torch.nn.Module):
        def __init__(self, **flags) -> None:
            super().__init__()
            self.use_occ_head_v2 = flags.get("occ", False)
            self.use_fast_2tap_v2 = flags.get("fast", False)
            self.hr64_ridgelda = object() if flags.get("hr64", False) else None

    class _Model(torch.nn.Module):
        def __init__(self, **flags) -> None:
            super().__init__()
            self.decoder = _Dec(**flags)
            self.mid_corr_block = torch.nn.Identity()

    assert_pre_chimera_decoder(_Model(), "legacy")  # pre-Chimera: no-op
    for flag in ("occ", "fast", "hr64"):
        m = _Model(**{flag: True})
        with pytest.raises(RuntimeError, match="Chimera"):
            assert_pre_chimera_decoder(m, "x")
        for fn in (patch_causal_obj_dist_q8, patch_causal_obj_dist_q8_triton, patch_g9a6_gdnfreeze_motion,
                   patch_g9a6_complete_pillar, patch_s8_window_fusion_v2_fast, patch_ring_proto_ps4x_fast):
            with pytest.raises(RuntimeError, match="Chimera"):
                fn(m)
