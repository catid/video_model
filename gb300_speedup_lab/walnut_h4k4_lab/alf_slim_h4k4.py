"""Task G5 Part A: Slim `ALF-Win4-Sink` for Walnut `H4-K4` (`4H:4A`) via Pass-1 prefix sharing (tail-only ALF).

Full ALF (`alf_and_query_mask_dropin.patch_walnut_h4k4_alf`, Gen 21) feeds every one of the `2L = 16` sublayers, so
each training step runs the whole 8-block trunk twice (Pass 1 under `no_grad` + Pass 2 with the per-sublayer ALF
mix path) and stores 16 `f_{t-1}` slots: +86 ms / +15 GiB at 400M `8x8x512`.

Slim ALF restricts feedback to the tail blocks `[L_start, L)` (`2 * (L - L_start)` sublayers):
  1. Pre-trunk + blocks `0 .. L_start-1` run ONCE (with grad, production `forward_5d_pending` fast path incl. the
     mid-requery / Cutie-DRM state, value-residual `v0`, and the prefix decoder taps) -> `h_{L_start}`.
  2. Pass 1 re-runs ONLY the tail `L_start .. L-1` from `h_{L_start}` under `no_grad`, collecting the tail slots
     `f^{(1)}` and `z_top^{(1)}`.
  3. Pass 2 runs the tail again from the SAME `h_{L_start}` with ALF mixing (`alf_win4` S_ELIG=1 window mean +
     CMM sink + RMS scale-match, fused `alf_triton_sm103.py`), input injection `c_E * RMSNorm(z_{t-1}) W_E` applied at
     the tail input (frames `t >= 1`), then the decoder sees `prefix taps + Pass-2 tail taps`.
  For sublayers inside the tail this is exactly full ALF's math (same window `[j, min(j + 4, 2L))`, same sources),
  so `L_start = 0` reproduces full ALF (modulo input-injection site) and `L_start = L` is the plain backbone.

The `AttentionLatentFeedback` container is sized to the tail (`n_layers = L - L_start`, every parameter used ->
`DDP(static_graph=True)` safe), lives at `model.alf` (so the G3 `4x aux_lr` `frontier_proj` optimizer split, the
Start25 zero-touch toggle, `WalnutH4K4G3StreamingModel` per-TTA-view `f_{t-1}` carry and the G3 forward-chain
canonicalizer all apply unchanged).  Zero edits to `b300_400m_scratch/`; no new Triton kernels.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
import types
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from second_opt.vos import models as _so_models

from gb300_speedup_lab.alf_128m import alf_module as _am
from gb300_speedup_lab.alf_128m.alf_module import ALFConfig, AttentionLatentFeedback
from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as g3
from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as _g1


# =============================================================================
# 0. Config
# =============================================================================


@dataclass
class ALFSlimConfig:
    """Tail-only ALF-Win4-Sink (Gen-21 recipe) feeding sublayers of blocks `[l_start, L)`."""

    l_start: int = 5
    mode: str = "alf_win4"
    proj_rank: int = 64
    init_share: float = 0.08
    train_passes: int = 2
    eval_passes: int = 2
    pass1_detach: bool = True
    pass1_loss_weight: float = 0.0
    win_size: int = 4
    use_triton: bool = True
    alf_lr_scale: float = 4.0
    active: bool = True
    use_cmm_sink: bool = True
    sink_init_logit: float = -3.0
    sink_init_scale: float = 2.0
    embed_inject: bool = True  # Path-1 input injection at the tail input (zero-init W_E)
    # Plain-segment implementation for the shared prefix and the Pass-1 tail:
    #   "flat"   = per-sublayer walk on the flat `[regs | tokens]` highway (no register cat/split between consecutive
    #              register blocks; measured -6.3 ms/step vs "fast5d" on 400M HHAA 8x8x512, only +3.4 ms vs the G1 trunk)
    #   "fast5d" = upstream ALF Pass-1 walker (`forward_5d_pending` deferred residual, cat/split per register block)
    prefix_impl: str = "flat"
    pass1_impl: str = "flat"

    def to_alf_config(self) -> ALFConfig:
        # `embed_inject=False` is applied by `patch_walnut_h4k4_alf_slim` (drops the zero-init `W_E` parameter).
        return ALFConfig(
            mode="alf_win4",
            proj_rank=self.proj_rank,
            init_share=self.init_share,
            train_passes=self.train_passes,
            eval_passes=self.eval_passes,
            pass1_detach=self.pass1_detach,
            pass1_loss_weight=self.pass1_loss_weight,
            pass2_loss_weight=1.0,
            win_size=self.win_size,
            use_triton=self.use_triton,
            alf_lr_scale=self.alf_lr_scale,
            active=self.active,
            use_cmm_sink=self.use_cmm_sink,
            sink_init_logit=self.sink_init_logit,
            sink_init_scale=self.sink_init_scale,
        )


# Optional G8 B-2 hook for the plain (`alf is None`) flat walk: `fn(block, x, delta) -> (x + delta, norm2(x + delta))`
# or None to decline. Installed / removed (refcounted, per-block gated) by `g8_trunk_bw_fusions`; None = legacy path.
_PLAIN_ADD_NORM2: Any = None


# =============================================================================
# 1. Segmented trunk runner (prefix fast path / tail fast path / tail ALF path)
# =============================================================================


class _TrunkState:
    """All cross-block state of a `CorrHyena4DV3` trunk walk (mirrors `alf_module._run_corrgdn2_trunk_pass`)."""

    __slots__ = (
        "x_5d", "pending", "regs", "v0", "vis", "occ", "sal", "u_flow_s16", "occ_stats_mid", "mid_mask_logits",
        "drm_slots", "mid_dist_margin", "mid_q8_state", "mid_readout_k", "mid_pred_iou", "mid_pred_occ",
        "mid_write_scale", "mid_qual_ok", "corr_aux_list", "taps",
    )

    def __init__(self) -> None:
        for s in self.__slots__:
            setattr(self, s, None)
        self.corr_aux_list = []
        self.taps = []

    def fork(self) -> "_TrunkState":
        st = _TrunkState()
        for s in self.__slots__:
            v = getattr(self, s)
            setattr(st, s, list(v) if isinstance(v, list) else v)
        return st


def _run_mid(model: Any, st: _TrunkState, pre: dict[str, Any], prompt_mask: torch.Tensor, R: int, return_aux: bool) -> None:
    """MidPointRequery / Cutie-DRM after block `mid_requery_idx` (verbatim semantics of the ALF trunk pass)."""
    eff_valid = pre["eff_valid"]
    id_embs = pre["id_embs"]
    id_emb_mid = id_embs["mid"] if id_embs is not None else None
    log_g_d: torch.Tensor | None = None
    if model.mid_corr_block is not None:
        mid_out = model.mid_corr_block(
            st.x_5d, prompt_mask, occ_stats_in=pre["cv_in"]["occ_stats"], return_corr_aux=return_aux,
            valid_objects=eff_valid, id_emb_mid=id_emb_mid,
        )
        st.x_5d = st.x_5d + mid_out["delta_x"]
        st.u_flow_s16 = mid_out["u_flow"]
        st.occ_stats_mid = mid_out["occ_stats"]
        st.mid_mask_logits = mid_out["mid_mask_logits"]
        log_g_d = mid_out["log_g"]
        st.vis = mid_out["conf"]
        st.occ = mid_out.get("occ_logit_mid")
        st.sal = mid_out.get("salience_map")
        st.mid_dist_margin = mid_out.get("dist_margin")
        st.mid_q8_state = mid_out.get("q8_state")
        st.mid_readout_k = mid_out.get("mid_readout_k")
        st.mid_pred_iou = mid_out.get("pred_iou")
        st.mid_pred_occ = mid_out.get("pred_occ")
        st.mid_write_scale = mid_out.get("write_scale")
        st.mid_qual_ok = mid_out.get("qual_ok")
        delta_pref = mid_out.get("delta_prefix")
        if delta_pref is not None and st.regs is not None and R > 0:
            n_a_r = min(int(delta_pref.shape[1]), R)
            st.regs = torch.cat([st.regs[:, :n_a_r] + delta_pref[:, :n_a_r].to(dtype=st.regs.dtype), st.regs[:, n_a_r:]], dim=1)
        if return_aux and mid_out["corr_aux"] is not None:
            st.corr_aux_list.append(mid_out["corr_aux"])
    if model.cutie_drm is not None:
        dx_drm, st.drm_slots = model.cutie_drm(st.x_5d, prompt_mask, log_g=log_g_d)
        st.x_5d = st.x_5d + dx_drm


def _fast_segment(
    model: Any,
    st: _TrunkState,
    b_lo: int,
    b_hi: int,
    pre: dict[str, Any],
    prompt_mask: torch.Tensor,
    *,
    R: int,
    return_aux: bool,
    slots: list[torch.Tensor] | None,
    flush_end: bool,
) -> None:
    """Plain blocks `[b_lo, b_hi)` on the production `forward_5d_pending` (deferred residual) fast path."""
    B, T, Hp, Wp, C = st.x_5d.shape
    N_sp = Hp * Wp
    L_tok = T * N_sp
    tap_set = set(model.tap_indices)
    n_blocks = len(model.blocks)
    for b_idx in range(b_lo, b_hi):
        orig_blk = getattr(model.blocks[b_idx], "_orig_mod", model.blocks[b_idx])
        kind = getattr(orig_blk, "kind", "H")
        need_v0 = bool(model.use_value_resid and (b_idx == model.first_a_idx))
        pass_vis = st.vis is not None and getattr(orig_blk, "_gdn2_accepts_vis", False)
        pass_occ = st.occ is not None and getattr(orig_blk, "_gdn2_accepts_occ_freeze", False)
        pass_sal = st.sal is not None and getattr(orig_blk, "_fa_accepts_salience", False)
        use_regs = st.regs is not None and kind != "H" and not getattr(orig_blk, "causal_temporal", False)
        if hasattr(orig_blk, "forward_5d_pending"):
            regs_arg = st.regs if use_regs else None
            res = orig_blk.forward_5d_pending(
                st.x_5d, st.pending,
                prompt_mask=(prompt_mask if kind in ("H", "Y") else None),
                registers=regs_arg, v0_resid=st.v0,
                vis_gate=(st.vis if pass_vis else None), occ_logit=(st.occ if pass_occ else None),
                salience_map=(st.sal if pass_sal else None), return_kv=need_v0,
                defer_output_residual=True, return_x_in_sum=True,
            )
            if regs_arg is not None:
                if need_v0:
                    pair, st.regs, kv_m, x_in = res
                    if kv_m is not None:
                        st.v0 = kv_m[1]
                else:
                    pair, st.regs, x_in = res
            else:
                if need_v0:
                    pair, kv_m, x_in = res
                    if kv_m is not None:
                        st.v0 = kv_m[1]
                else:
                    pair, x_in = res
            base, delta = pair
            if slots is not None:
                slots.append((base - x_in).reshape(B, T, N_sp, C))
                slots.append(delta.reshape(B, T, N_sp, C))
            st.x_5d, st.pending = base, delta
        else:
            if st.pending is not None:
                st.x_5d = st.x_5d + st.pending
                st.pending = None
            x_sp = st.x_5d.reshape(B, T, N_sp, C)
            res_m = orig_blk.forward_mixer_delta_5d(
                st.x_5d, prompt_mask=prompt_mask, v0_resid=st.v0,
                vis_gate=(st.vis if pass_vis else None), occ_logit=(st.occ if pass_occ else None),
                salience_map=(st.sal if pass_sal else None), return_kv=need_v0,
            )
            if need_v0:
                mix_5d, kv_m = res_m
                if kv_m is not None:
                    st.v0 = kv_m[1]
            else:
                mix_5d = res_m
            f_mix = mix_5d.reshape(B, T, N_sp, C)
            x_sp = x_sp + f_mix
            f_mlp = orig_blk.forward_mlp_delta_normed(orig_blk.norm2(x_sp).reshape(B, L_tok, C)).reshape(B, T, N_sp, C)
            if slots is not None:
                slots.append(f_mix)
                slots.append(f_mlp)
            st.x_5d = (x_sp + f_mlp).reshape(B, T, Hp, Wp, C)
        need_mid = b_idx == model.mid_requery_idx and (model.mid_corr_block is not None or model.cutie_drm is not None)
        if need_mid or (b_idx in tap_set) or (b_idx == n_blocks - 1) or (flush_end and b_idx == b_hi - 1):
            if st.pending is not None:
                st.x_5d = st.x_5d + st.pending
                st.pending = None
        if need_mid:
            _run_mid(model, st, pre, prompt_mask, R, return_aux)
        if b_idx in tap_set:
            st.taps.append(model.norm_f(st.x_5d) if b_idx == n_blocks - 1 else st.x_5d)


def _alf_segment(
    model: Any,
    st: _TrunkState,
    b_lo: int,
    b_hi: int,
    pre: dict[str, Any],
    prompt_mask: torch.Tensor,
    *,
    alf: AttentionLatentFeedback | None,
    prev: tuple[Any, Any, Any],
    R: int,
    return_aux: bool,
    slots: list[torch.Tensor] | None,
    query_slot_only: bool,
    need_state: bool = False,
) -> torch.Tensor:
    """Per-sublayer blocks `[b_lo, b_hi)` on the flat `[regs | tokens]` highway (ALF tail path).

    With `alf` set: ALF-injected tail (sublayer index `j = 2 * (b - b_lo) (+1)`).  With `alf=None`: the identical
    walk with identity mixing (`h = x`, `norm2(x)`), i.e. a plain trunk segment that never cats/splits registers
    between consecutive register blocks.  Leaves `st.x_5d` / `st.regs` at the segment output and returns the
    pre-norm_f `z_top`.
    """
    pv, ps, dx_embed = prev

    def _mix(j: int, x: torch.Tensor, nw: torch.Tensor | None, eps: float, blk: Any, **kw: Any) -> torch.Tensor:
        if alf is None:
            return x if nw is None else blk.norm2(x)
        return alf.mix_sublayer(j, x, pv, ps, norm_weight=nw, norm_eps=eps, **kw)

    def _mixq(j: int, x: torch.Tensor, nw: torch.Tensor | None, eps: float, blk: Any) -> torch.Tensor:
        assert alf is not None
        return alf.mix_query_slot_only(j, x, pv, ps, norm_weight=nw, norm_eps=eps)
    B, T, Hp, Wp, C = st.x_5d.shape
    N_sp = Hp * Wp
    L_tok = T * N_sp
    tap_set = set(model.tap_indices)
    n_blocks = len(model.blocks)
    assert st.pending is None, "prefix must be flushed before the ALF tail"
    x_sp: torch.Tensor | None = st.x_5d.reshape(B, T, N_sp, C)
    if dx_embed is not None and T > 1:
        x_sp = _am._CausalInputInjectFn.apply(x_sp, dx_embed, bool(query_slot_only))
    regs = st.regs
    x_flat: torch.Tensor | None = None
    last_tap_sp: torch.Tensor | None = None
    for b_idx in range(b_lo, b_hi):
        orig_blk = getattr(model.blocks[b_idx], "_orig_mod", model.blocks[b_idx])
        kind = getattr(orig_blk, "kind", "H")
        need_v0 = bool(model.use_value_resid and (b_idx == model.first_a_idx))
        pass_vis = st.vis is not None and getattr(orig_blk, "_gdn2_accepts_vis", False)
        pass_occ = st.occ is not None and getattr(orig_blk, "_gdn2_accepts_occ_freeze", False)
        pass_sal = st.sal is not None and getattr(orig_blk, "_fa_accepts_salience", False)
        j_mix = 2 * (b_idx - b_lo)
        j_mlp = j_mix + 1
        raw_eps = getattr(orig_blk.norm2, "eps", 1e-6)
        n2_eps = 1e-6 if raw_eps is None else float(raw_eps)
        has_regs = (x_flat is not None) or (regs is not None and R > 0)
        use_regs = has_regs and kind != "H" and not getattr(orig_blk, "causal_temporal", False)
        mixer_kw = dict(
            v0_resid=st.v0, vis_gate=(st.vis if pass_vis else None), occ_logit=(st.occ if pass_occ else None),
            salience_map=(st.sal if pass_sal else None), return_kv=need_v0,
        )
        if use_regs and not query_slot_only:
            if x_flat is None:
                assert regs is not None and x_sp is not None
                x_flat = _am._CatPrefixFn.apply(regs, x_sp.reshape(B, L_tok, C))
                regs = None
                x_sp = None
            h_flat = _mix(j_mix, x_flat, None, n2_eps, orig_blk, prefix_r=R, spatial_tn=(T, N_sp))
            res_m = orig_blk.forward_mixer_delta_flat_registers(
                h_flat, grid_thw=(T, Hp, Wp), n_prefix_tokens=R,
                prompt_mask=(prompt_mask if kind == "Y" else None), **mixer_kw,
            )
            if need_v0:
                mix_cat, kv_m = res_m
                if kv_m is not None:
                    st.v0 = kv_m[1]
            else:
                mix_cat = res_m
            fused = _PLAIN_ADD_NORM2(orig_blk, x_flat, mix_cat) if (alf is None and _PLAIN_ADD_NORM2 is not None) else None
            if fused is not None:  # G8 B-2 hook: `(x + d, norm2(x + d))` in one fused Add+RMSNorm
                x_flat, h_norm = fused
                if slots is not None:
                    slots.append(mix_cat[:, R:].reshape(B, T, N_sp, C))
            else:
                x_flat = x_flat + mix_cat
                if slots is not None:
                    slots.append(mix_cat[:, R:].reshape(B, T, N_sp, C))
                h_norm = _mix(j_mlp, x_flat, orig_blk.norm2.weight, n2_eps, orig_blk, prefix_r=R, spatial_tn=(T, N_sp))
            mlp_cat = orig_blk.forward_mlp_delta_normed(h_norm)
            x_flat = x_flat + mlp_cat
            if slots is not None:
                slots.append(mlp_cat[:, R:].reshape(B, T, N_sp, C))
        else:
            if x_flat is not None:
                regs, xs = _am._SplitPrefixFn.apply(x_flat, R)
                x_sp = xs.reshape(B, T, N_sp, C)
                x_flat = None
            assert x_sp is not None
            if query_slot_only:
                h_mix = _mixq(j_mix, x_sp, None, n2_eps, orig_blk)
            else:
                h_mix = _mix(j_mix, x_sp, None, n2_eps, orig_blk)
            if use_regs:
                assert regs is not None
                h_cat = _am._CatPrefixFn.apply(regs, h_mix.reshape(B, L_tok, C))
                res_m = orig_blk.forward_mixer_delta_flat_registers(
                    h_cat, grid_thw=(T, Hp, Wp), n_prefix_tokens=R,
                    prompt_mask=(prompt_mask if kind == "Y" else None), **mixer_kw,
                )
                if need_v0:
                    mix_cat, kv_m = res_m
                    if kv_m is not None:
                        st.v0 = kv_m[1]
                else:
                    mix_cat = res_m
                mix_r, mix_sp = _am._SplitPrefixFn.apply(mix_cat, R)
                regs = regs + mix_r
                f_mix = mix_sp.reshape(B, T, N_sp, C)
            else:
                res_m = orig_blk.forward_mixer_delta_5d(h_mix.reshape(B, T, Hp, Wp, C), prompt_mask=prompt_mask, **mixer_kw)
                if need_v0:
                    mix_5d, kv_m = res_m
                    if kv_m is not None:
                        st.v0 = kv_m[1]
                else:
                    mix_5d = res_m
                f_mix = mix_5d.reshape(B, T, N_sp, C)
            fused = _PLAIN_ADD_NORM2(orig_blk, x_sp, f_mix) if (alf is None and _PLAIN_ADD_NORM2 is not None) else None
            if fused is not None:  # G8 B-2 hook (plain walk only: alf is None => never query_slot_only)
                x_sp, h_n = fused
                if slots is not None:
                    slots.append(f_mix)
            else:
                x_sp = x_sp + f_mix
                if slots is not None:
                    slots.append(f_mix)
                if query_slot_only:
                    h_n = _mixq(j_mlp, x_sp, orig_blk.norm2.weight, n2_eps, orig_blk)
                else:
                    h_n = _mix(j_mlp, x_sp, orig_blk.norm2.weight, n2_eps, orig_blk)
            if use_regs:
                assert regs is not None
                h_in = _am._CatPrefixFn.apply(orig_blk.norm2(regs), h_n.reshape(B, L_tok, C))
                mlp_cat = orig_blk.forward_mlp_delta_normed(h_in)
                mlp_r, mlp_sp = _am._SplitPrefixFn.apply(mlp_cat, R)
                regs = regs + mlp_r
                f_mlp = mlp_sp.reshape(B, T, N_sp, C)
            else:
                f_mlp = orig_blk.forward_mlp_delta_normed(h_n.reshape(B, L_tok, C)).reshape(B, T, N_sp, C)
            x_sp = x_sp + f_mlp
            if slots is not None:
                slots.append(f_mlp)
        if b_idx == model.mid_requery_idx and (model.mid_corr_block is not None or model.cutie_drm is not None):
            if x_flat is not None:
                regs, xs = _am._SplitPrefixFn.apply(x_flat, R)
                x_sp = xs.reshape(B, T, N_sp, C)
                x_flat = None
            assert x_sp is not None
            st.x_5d, st.regs = x_sp.reshape(B, T, Hp, Wp, C), regs
            _run_mid(model, st, pre, prompt_mask, R, return_aux)
            x_sp, regs = st.x_5d.reshape(B, T, N_sp, C), st.regs
        if b_idx in tap_set:
            if x_flat is not None:
                tap_sp = _am._DropPrefixFn.apply(x_flat, R).reshape(B, T, N_sp, C)
                if b_idx == n_blocks - 1:
                    last_tap_sp = tap_sp
            else:
                assert x_sp is not None
                tap_sp = x_sp
            tap_5d = tap_sp.reshape(B, T, Hp, Wp, C)
            st.taps.append(model.norm_f(tap_5d) if b_idx == n_blocks - 1 else tap_5d)
    if not need_state:  # ALF tail: only z_top is consumed downstream (no extra [regs | tokens] split)
        if last_tap_sp is not None:
            return last_tap_sp
        if x_flat is not None:
            return _am._DropPrefixFn.apply(x_flat, R).reshape(B, T, N_sp, C)
        assert x_sp is not None
        return x_sp
    if x_flat is not None:
        regs, xs = _am._SplitPrefixFn.apply(x_flat, R)
        x_sp = xs.reshape(B, T, N_sp, C)
        x_flat = None
    assert x_sp is not None
    st.x_5d = x_sp.reshape(B, T, Hp, Wp, C)
    st.regs = regs
    st.pending = None
    return x_sp


def _plain_segment(
    impl: str, model: Any, st: _TrunkState, b_lo: int, b_hi: int, pre: dict[str, Any], prompt_mask: torch.Tensor,
    *, R: int, return_aux: bool, slots: list[torch.Tensor] | None,
) -> None:
    """Plain (no-feedback) segment on the chosen implementation; always leaves a flushed `st.x_5d`."""
    if impl == "fast5d":
        _fast_segment(model, st, b_lo, b_hi, pre, prompt_mask, R=R, return_aux=return_aux, slots=slots, flush_end=True)
    elif impl == "flat":
        if b_hi > b_lo:
            _alf_segment(model, st, b_lo, b_hi, pre, prompt_mask, alf=None, prev=(None, None, None), R=R,
                         return_aux=return_aux, slots=slots, query_slot_only=False, need_state=True)
    else:
        raise ValueError(f"unknown segment impl {impl!r}")


def _run_decoder(model: Any, st: _TrunkState, pre: dict[str, Any], prompt_mask: torch.Tensor, frames_rgb: torch.Tensor,
                 return_aux: bool) -> dict[str, Any]:
    """Decoder tail (verbatim from `alf_module._run_corrgdn2_trunk_pass`)."""
    H, W = int(frames_rgb.shape[-2]), int(frames_rgb.shape[-1])
    B, T = int(frames_rgb.shape[0]), int(frames_rgb.shape[1])
    K_obj = int(prompt_mask.shape[1]) if prompt_mask.ndim == 4 else 1
    cv_in = pre["cv_in"]
    eff_valid = pre["eff_valid"]
    id_embs = pre["id_embs"]
    id_emb_dec = id_embs["dec"] if id_embs is not None else None
    u_flow = st.u_flow_s16 if st.u_flow_s16 is not None else cv_in["u_flow"]
    occ_in = cv_in["occ_stats"]
    occ_stats = torch.cat([occ_in, st.occ_stats_mid], dim=-1) if st.occ_stats_mid is not None else occ_in
    need_feats = (model.roi_refiner is not None) or (model.pointrend_head is not None)
    slot_fn_s4 = (
        (lambda f4_in, sl=st.drm_slots: model.cutie_drm.compute_s4_competition(f4_in, sl))
        if (model.cutie_drm is not None and st.drm_slots is not None)
        else None
    )
    mid_orig = getattr(model.mid_corr_block, "_orig_mod", model.mid_corr_block) if model.mid_corr_block is not None else None
    q8_mod = getattr(mid_orig, "obj_dist_q8", None) if mid_orig is not None else None
    q8_fn = (
        q8_mod.compute_s4_readout
        if (q8_mod is not None and st.mid_q8_state is not None and hasattr(q8_mod, "compute_s4_readout"))
        else None
    )
    aux0 = st.mid_mask_logits
    if aux0 is not None and K_obj > 1 and aux0.shape[0] == B * K_obj:
        aux0 = aux0.view(B, K_obj, T, aux0.shape[-2], aux0.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()
    out = model.decoder(
        st.taps, pre["f_s2"], pre["f_s4"], (H, W), prompt_mask=prompt_mask, return_aux=return_aux,
        frames_rgb=frames_rgb, u_flow_s16=u_flow, occ_stats=occ_stats, mid_dist_margin=st.mid_dist_margin,
        slot_fn_s4=slot_fn_s4, q8_state=st.mid_q8_state, q8_readout_fn=q8_fn, aux0_override=aux0,
        return_feats=need_feats, valid_objects=eff_valid, id_emb_dec=id_emb_dec, mid_readout_k=st.mid_readout_k,
        s8_write_scale=st.mid_write_scale, s8_qual_ok=st.mid_qual_ok,
    )
    if st.mid_pred_iou is not None:
        out["pred_iou"] = st.mid_pred_iou.permute(0, 2, 1).contiguous()
    if st.mid_pred_occ is not None:
        out["pred_occ"] = st.mid_pred_occ.permute(0, 2, 1).contiguous()
    if eff_valid is not None:
        out["valid_objects"] = eff_valid
    if return_aux and st.corr_aux_list:
        out["corr_aux"] = st.corr_aux_list
    return out


def _prepare_tail_feedback(
    alf: AttentionLatentFeedback, slots: list[torch.Tensor], z_top: torch.Tensor
) -> tuple[Any, None, torch.Tensor | None]:
    """`AttentionLatentFeedback.prepare_feedback_inputs` for `alf_win4` with ONE copy of the source bank.

    Upstream copies every `slot[:, :-1]` to a contiguous `[M, D]` and then `torch.stack`s them (2 full copies of
    the bank); here the strided views are stacked straight into `[S, B, T-1, N, D]` (bit-identical values).
    """
    assert alf.frontier_query is None and alf.cfg.mode == "alf_win4"
    B, T, N, D = z_top.shape
    Tp = T - 1
    if Tp <= 0:
        return None, None, None
    dtype = z_top.dtype
    M = B * Tp * N
    detach = bool(alf.cfg.pass1_detach)
    dx: torch.Tensor | None = None
    if alf.embed_inject_proj is not None:
        zp = z_top[:, :-1]
        if detach:
            zp = zp.detach()
        z32 = zp.float()
        zn = (z32 * torch.rsqrt((z32 * z32).mean(dim=-1, keepdim=True) + _am.ALF_EPS)).to(dtype)
        u = torch.matmul(zn.reshape(M, D), alf.embed_inject_proj.to(dtype)).view(B, Tp, N, D)
        dx = (u.float() * alf.embed_inject_scale).to(dtype)
    srcs = [(s[:, :-1].detach() if detach else s[:, :-1]) for s in slots]
    pv = torch.stack(srcs, dim=0).reshape(len(srcs), M, D)
    del srcs
    if alf.frontier_proj_down is not None and alf.frontier_proj_up is not None:
        z_low = torch.bmm(pv, alf.frontier_proj_down.to(dtype))
        pv = torch.baddbmm(pv, z_low, alf.frontier_proj_up.to(dtype))
    pv_mean = _am.fused_alf_win_mean_sm103(pv, win_size=int(alf.cfg.win_size), use_triton=bool(alf.cfg.use_triton))
    return (_am._SplitSlotsFn.apply(pv_mean) if pv_mean.requires_grad else pv_mean), None, dx


# =============================================================================
# 2. Patched forward
# =============================================================================


def _alf_slim_forward(
    self: Any,
    frames_rgb: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    return_aux: bool = False,
    valid_objects: torch.Tensor | None = None,
    id_perm: torch.Tensor | None = None,
    eval_passes_override: int | None = None,
    alf_external_prev: tuple[list[torch.Tensor], torch.Tensor] | None = None,
    alf_query_prev: tuple[list[torch.Tensor], torch.Tensor] | None = None,
    alf_return_slots: bool = False,
) -> dict[str, Any]:
    """`CorrHyena4DV3.forward` with tail-only ALF (same kwargs contract as `alf_module._alf_corrgdn2_forward`)."""
    alf: AttentionLatentFeedback | None = getattr(self, "alf", None)
    if alf is None or not alf.active:
        out_plain = self._alf_orig_forward(
            frames_rgb, prompt_mask, return_aux=return_aux, valid_objects=valid_objects, id_perm=id_perm
        )
        if alf is not None and self.training and torch.is_grad_enabled() and isinstance(out_plain, dict):
            ml = out_plain.get("mask_logits")
            if isinstance(ml, torch.Tensor):  # Start25: keep every ALF param in the static DDP graph
                out_plain["mask_logits"] = ml + alf.zero_touch_for_ddp(dtype=ml.dtype, device=ml.device)
        return out_plain

    cfg: ALFSlimConfig = self._alf_slim_cfg
    Ls = int(cfg.l_start)
    L = len(self.blocks)
    T = int(frames_rgb.shape[1])
    pre = self._forward_pre_trunk(
        frames_rgb, prompt_mask, return_aux=return_aux, valid_objects=valid_objects, id_perm=id_perm
    )
    if self._pre_trunk_wait_fn is not None:
        self._pre_trunk_wait_fn()
    st = _TrunkState()
    st.x_5d = pre["x"] + pre["corr_delta"]
    st.regs = pre["regs"]
    R = int(st.regs.shape[1]) if st.regs is not None else 0
    if return_aux and "corr_aux" in pre["cv_in"]:
        st.corr_aux_list.append(pre["cv_in"]["corr_aux"])

    # 1. Shared prefix (ONCE, with grad)
    with torch.profiler.record_function("g5_alf_slim.prefix"):
        _plain_segment(cfg.prefix_impl, self, st, 0, Ls, pre, prompt_mask, R=R, return_aux=return_aux, slots=None)

    def _finish(out: dict[str, Any], slots: list[torch.Tensor] | None, z: torch.Tensor | None) -> dict[str, Any]:
        if alf_return_slots and slots is not None:
            out["alf_slots"] = slots
            out["alf_z_top"] = z
        return out

    # T <= 1: nothing to feed back (upstream routes this through the plain fast pass)
    if T <= 1:
        sl1: list[torch.Tensor] | None = [] if alf_return_slots else None
        _plain_segment(cfg.pass1_impl, self, st, Ls, L, pre, prompt_mask, R=R, return_aux=return_aux, slots=sl1)
        z1_ = st.x_5d.reshape(st.x_5d.shape[0], T, -1, st.x_5d.shape[-1]) if alf_return_slots else None
        return _finish(_run_decoder(self, st, pre, prompt_mask, frames_rgb, return_aux), sl1, z1_)

    # 1-pass streaming carries (eval only)
    if alf_query_prev is not None and not self.training:
        q_slots, q_z = alf_query_prev
        prev_q = alf.prepare_single_frame_state(q_slots, q_z)
        sl: list[torch.Tensor] | None = [] if alf_return_slots else None
        z = _alf_segment(self, st, Ls, L, pre, prompt_mask, alf=alf, prev=prev_q, R=R, return_aux=return_aux,
                         slots=sl, query_slot_only=True)
        return _finish(_run_decoder(self, st, pre, prompt_mask, frames_rgb, return_aux), sl, z)
    if alf_external_prev is not None and not self.training:
        p_slots, p_z = alf_external_prev
        prev_e = alf.prepare_feedback_inputs(p_slots, p_z, already_shifted=True)
        sl = [] if alf_return_slots else None
        z = _alf_segment(self, st, Ls, L, pre, prompt_mask, alf=alf, prev=prev_e, R=R, return_aux=return_aux,
                         slots=sl, query_slot_only=False)
        return _finish(_run_decoder(self, st, pre, prompt_mask, frames_rgb, return_aux), sl, z)

    n_passes = int(cfg.train_passes) if self.training else int(
        eval_passes_override if eval_passes_override is not None else cfg.eval_passes
    )
    n_passes = max(1, n_passes)
    if n_passes == 1:
        sl = [] if alf_return_slots else None
        _plain_segment(cfg.pass1_impl, self, st, Ls, L, pre, prompt_mask, R=R, return_aux=return_aux, slots=sl)
        z = st.x_5d.reshape(st.x_5d.shape[0], T, -1, st.x_5d.shape[-1]) if alf_return_slots else None
        return _finish(_run_decoder(self, st, pre, prompt_mask, frames_rgb, return_aux), sl, z)

    # 2. Pass 1: tail only from the shared h_{L_start}
    need_p1_dec = self.training and float(cfg.pass1_loss_weight) > 0.0
    p1_no_grad = bool(self.training and cfg.pass1_detach and not need_p1_dec) or (not torch.is_grad_enabled())
    st1 = st.fork()
    slots1: list[torch.Tensor] = []
    with (torch.no_grad() if p1_no_grad else torch.enable_grad()), torch.profiler.record_function("g5_alf_slim.pass1_tail"):
        _plain_segment(cfg.pass1_impl, self, st1, Ls, L, pre, prompt_mask, R=R, return_aux=False, slots=slots1)
        z1 = st1.x_5d.reshape(st1.x_5d.shape[0], T, -1, st1.x_5d.shape[-1])
    out_p1 = _run_decoder(self, st1, pre, prompt_mask, frames_rgb, return_aux) if need_p1_dec else None
    if out_p1 is None:
        del st1
    slots_k: list[torch.Tensor] | None = slots1
    z_k: torch.Tensor | None = z1
    del slots1, z1
    out_final: dict[str, Any] | None = None
    st_k: _TrunkState | None = None
    # 3. Passes 2..K: ALF tail from the SAME shared prefix state
    for pass_idx in range(1, n_passes):
        last = pass_idx == n_passes - 1
        with torch.profiler.record_function("g5_alf_slim.prepare_feedback"):
            assert slots_k is not None and z_k is not None
            prev = _prepare_tail_feedback(alf, slots_k, z_k)
        slots_k = z_k = None  # bug-hunter #2143 P3-2: the bank now lives in pv only (frees 2*(L-L_start) slots)
        st_k = st.fork()
        sl_k: list[torch.Tensor] | None = [] if (not last or alf_return_slots) else None
        with torch.profiler.record_function("g5_alf_slim.alf_tail"):
            z_new = _alf_segment(self, st_k, Ls, L, pre, prompt_mask, alf=alf, prev=prev, R=R,
                                 return_aux=(return_aux and last), slots=sl_k, query_slot_only=False)
        if last:
            out_final = _run_decoder(self, st_k, pre, prompt_mask, frames_rgb, return_aux)
            out_final = _finish(out_final, sl_k, z_new)
        else:
            assert sl_k is not None
            slots_k, z_k = sl_k, z_new
    assert out_final is not None
    if self.training and out_p1 is not None:
        out_final["alf_pass1_out"] = out_p1
    return out_final


_alf_slim_forward._g3_alf_like = True  # type: ignore[attr-defined]  # recognised by the G3 chain canonicalizer


# =============================================================================
# 3. Public patch / unpatch
# =============================================================================


def make_walnut_h4k4_alf_slim_config(**overrides: Any) -> ALFSlimConfig:
    return dataclasses.replace(ALFSlimConfig(), **overrides)


def patch_walnut_h4k4_alf_slim(
    model: nn.Module, cfg: ALFSlimConfig | None = None, *, strict_pattern: bool = True, replace: bool = False
) -> dict[str, Any]:
    """Mount tail-only ALF-Win4-Sink (reversible; composes with G1 / QM-K2 / 5b / G4 in any order).

    Re-patching creates FRESH ALF parameters, orphaning any optimizer built over the old ones: it raises unless
    `replace=True` (then rebuild the optimizer).
    """
    raw = g3._unwrap(model)
    g3._require_corrgdn2(raw)
    pat = g3._check_h_a_pattern(raw, strict_pattern)
    _g1._g1_warm_upstream_lazy_inits()
    c = cfg if cfg is not None else ALFSlimConfig()
    L = len(raw.blocks)
    if not (0 <= int(c.l_start) < L):
        raise ValueError(f"l_start must be in [0, {L}), got {c.l_start}")
    if c.mode != "alf_win4":
        raise ValueError(f"slim ALF supports mode='alf_win4' only, got {c.mode!r}")
    for nm in ("prefix_impl", "pass1_impl"):
        if getattr(c, nm) not in ("flat", "fast5d"):
            raise ValueError(f"{nm} must be 'flat' or 'fast5d', got {getattr(c, nm)!r}")
    if getattr(raw, "_g3_alf_installed", False):
        if not replace:
            raise RuntimeError("ALF is already installed; pass replace=True (fresh params -> rebuild the optimizer)")
        g3.unpatch_walnut_h4k4_alf(raw)
    alf_cfg = c.to_alf_config()
    alf = AttentionLatentFeedback(int(raw.config.d_model), L - int(c.l_start), alf_cfg)
    if not c.embed_inject and alf.embed_inject_proj is not None:
        del alf._parameters["embed_inject_proj"]
        alf.register_parameter("embed_inject_proj", None)
    ref = next(raw.parameters())
    alf = alf.to(device=ref.device)
    alf.train(raw.training)
    raw.alf = alf  # type: ignore[attr-defined]
    raw._alf_slim_cfg = c  # type: ignore[attr-defined]
    raw._alf_orig_forward = raw.forward  # type: ignore[attr-defined]
    raw.forward = types.MethodType(_alf_slim_forward, raw)  # type: ignore[method-assign]
    raw._g3_alf_installed = True  # type: ignore[attr-defined]
    g3.canonicalize_walnut_h4k4_forward_chain(raw)
    return {
        "pattern": pat,
        "l_start": int(c.l_start),
        "tail_blocks": L - int(c.l_start),
        "fed_sublayers": 2 * (L - int(c.l_start)),
        "sink_init_logit": float(c.sink_init_logit),
        "embed_inject": bool(c.embed_inject),
        "alf_params": int(alf.param_count()),
        "forward_chain": g3._chain_labels(raw),
    }


def unpatch_walnut_h4k4_alf_slim(model: nn.Module) -> dict[str, Any]:
    raw = g3._unwrap(model)
    rep = g3.unpatch_walnut_h4k4_alf(raw)
    raw.__dict__.pop("_alf_slim_cfg", None)
    return rep


# =============================================================================
# 4. Compiled GB300 400M 4H:4A benchmark
# =============================================================================

BENCH_CONFIGS: dict[str, dict[str, Any]] = {
    "B0": {"alf": None, "qm": False},
    "ALF_FULL": {"alf": "full", "qm": False},
    "SLIM3": {"alf": 3, "qm": False},
    "SLIM5": {"alf": 5, "qm": False},
    "SLIM6": {"alf": 6, "qm": False},
    "SLIM7": {"alf": 7, "qm": False},
    "SLIM6_NOINJ": {"alf": 6, "qm": False, "inj": False},
    "SLIM5_NOINJ": {"alf": 5, "qm": False, "inj": False},
    "SLIM6_FAST5D": {"alf": 6, "qm": False, "pre": "fast5d", "p1": "fast5d"},  # upstream-walker reference
    # diagnostics: ALF active but a single plain pass (walker cost vs the G1 trunk, no feedback compute)
    "WALK5_1PASS_FAST5D": {"alf": 5, "qm": False, "passes": 1, "pre": "fast5d", "p1": "fast5d"},
    "WALK5_1PASS_FLAT": {"alf": 5, "qm": False, "passes": 1},
    "QM": {"alf": None, "qm": True},
    "SLIM5_QM": {"alf": 5, "qm": True},
    "SLIM6_QM": {"alf": 6, "qm": True},
    "SLIM7_QM": {"alf": 7, "qm": True},
}


def _bench_main(a: argparse.Namespace) -> None:
    import gc

    from second_opt.vos.gmoe import collect_gmoe_layers, gmoe_aux_z_loss_scope

    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
    from gb300_speedup_lab.walnut_h4k4_lab.gmoe_bf16_align128_bwd_dw import patch_gmoe_bf16_bwd_dw
    from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
        H4K4DenseTrunkStackConfig,
        WalnutH4K4Config,
        apply_walnut_h4k4_dense_trunk_stack,
        build_walnut_h4k4_model,
        count_h4k4_params,
    )

    cfgs = BENCH_CONFIGS[a.config]
    dev = torch.device("cuda")
    g3._set_train_vos_tf32()
    torch.manual_seed(0)
    model = build_walnut_h4k4_model(
        WalnutH4K4Config(img_size=512, t_len=8), device=dev, extra_kwargs={"layer_pattern": tuple(a.pattern)}
    )
    rep: dict[str, Any] = {}
    if cfgs["alf"] == "full":
        rep["alf"] = g3.patch_walnut_h4k4_alf(model)
    elif cfgs["alf"] is not None:
        rep["alf"] = patch_walnut_h4k4_alf_slim(
            model,
            ALFSlimConfig(
                l_start=int(cfgs["alf"]), embed_inject=bool(cfgs.get("inj", True)),
                train_passes=int(cfgs.get("passes", 2)),
                prefix_impl=str(cfgs.get("pre", "flat")), pass1_impl=str(cfgs.get("p1", "flat")),
            ),
        )
    if cfgs["qm"]:
        rep["qm"] = g3.patch_walnut_h4k4_query_mask_k2(model, iter1_aux=True)
    pinfo = count_h4k4_params(model)
    opt = g3.build_walnut_h4k4_g3_optimizer(model, lr=0.025, aux_lr=0.0011, weight_decay=0.004, mlp_lr=0.00105, mlp_wd=0.043, seed=42)
    rep["opt_groups"] = g3.verify_g3_optimizer_groups(opt, model, aux_lr=0.0011)
    crit: nn.Module = g3.build_walnut_h4k4_gen20d_criterion(dev)
    if cfgs["qm"]:
        crit = g3.VOSLossQ4Gen20DWithQMAux(crit, coarse_weight=0.15, iter1_weight=0.075)
    zclip = FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
    attach_clip_scale_to_optimizer(opt, zclip)
    apply_walnut_h4k4_dense_trunk_stack(
        model, H4K4DenseTrunkStackConfig(enable_regional_compile=False), criterion=None, optimizer=opt, zclip=zclip
    )
    rep["g1"] = {k: str(v)[:160] for k, v in g3.apply_g1_fusions_preserving_g3_order(model).items()}
    rep["g4_exact"] = str(patch_gmoe_bf16_bwd_dw(model, dau_mode="exact"))[:200]
    rep["canonicalized"] = g3.canonicalize_walnut_h4k4_forward_chain(model)
    apply_regional_compile(
        model, None, mode="default", dynamic=False, fullgraph=True, compile_gdn2_prologue=True, patch_1x1_channels_last=False
    )
    rep["g3_regions"] = g3.compile_walnut_h4k4_g3_regions(model, fullgraph=True, cudagraphs=True)
    rep["validate"] = g3.validate_walnut_h4k4_g3_stack(model)
    gmoe_layers = collect_gmoe_layers(model)
    print(f'[{time.strftime("%H:%M:%S")}] {a.pattern} {a.config} ready: {json.dumps(rep["validate"])}', flush=True)

    results: dict[str, dict[str, Any]] = {}
    for spec in a.shapes.split(","):
        B, T, S = (int(v) for v in spec.split("x"))
        tag = f"mbs{B}_T{T}_{S}"
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        g = torch.Generator(device=dev).manual_seed(123)
        frames = torch.randn(B, T, 3, S, S, device=dev, dtype=torch.bfloat16, generator=g)
        prompt = (torch.rand(B, 1, S, S, device=dev, generator=g) > 0.7).float()
        targets = (torch.rand(B, T, 1, S, S, device=dev, generator=g) > 0.7).float()

        def _one_step() -> tuple[float, float, float, float, float]:
            evs = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            opt.zero_grad(set_to_none=True)
            evs[0].record()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
                out = model(frames, prompt, return_aux=True)
                loss_vos, _ = crit(
                    out["mask_logits"], targets, occ_logits=out.get("occ_logits"),
                    aux_mask_logits=out.get("aux_mask_logits"), corr_aux_dict=out.get("corr_aux"),
                    pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"), unc_logits=out.get("unc_logits"),
                    return_metrics=False, **g3.qm_aux_loss_kwargs(out),
                )
                loss = loss_vos + aux_acc.value(device=dev) / float(max(1, aux_acc.count))
            evs[1].record()
            loss.backward()
            evs[2].record()
            zclip.clip(model.parameters())
            opt.step()
            for gl in gmoe_layers:
                gl.update_route_biases()
            evs[3].record()
            torch.cuda.synchronize(dev)
            lv = float(loss.detach())
            assert lv == lv and abs(lv) < 1e6, f"non-finite loss {lv}"
            return (evs[0].elapsed_time(evs[1]), evs[1].elapsed_time(evs[2]), evs[2].elapsed_time(evs[3]),
                    evs[0].elapsed_time(evs[3]), lv)

        t0 = time.time()
        for _ in range(a.warmup):
            _one_step()
        warm_s = time.time() - t0
        rows = [_one_step() for _ in range(a.steps)]

        def med(i: int) -> float:
            return round(sorted(r[i] for r in rows)[len(rows) // 2], 3)

        tots = sorted(r[3] for r in rows)
        results[tag] = {
            "fwd_ms": med(0), "bwd_ms": med(1), "opt_ms": med(2), "total_ms": med(3),
            "total_min_ms": round(tots[0], 3), "total_max_ms": round(tots[-1], 3),
            "peak_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 3),
            "loss_last": round(rows[-1][4], 5), "warmup_s": round(warm_s, 1),
        }
        print(f"[{a.pattern} {a.config:8s}] {tag:14s} total={results[tag]['total_ms']:8.2f} ms (fwd={results[tag]['fwd_ms']:7.2f} "
              f"bwd={results[tag]['bwd_ms']:7.2f} opt={results[tag]['opt_ms']:6.2f}) peak={results[tag]['peak_gib']:.2f} GiB", flush=True)
        del frames, prompt, targets
        gc.collect()
    rec = {
        "pattern": a.pattern, "config": a.config, "params": pinfo, "warmup": a.warmup, "steps": a.steps,
        "shapes": results, "report": json.loads(json.dumps(rep, default=str)),
        "gpu": torch.cuda.get_device_name(dev), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _aggregate_main(a: argparse.Namespace) -> None:
    runs = [json.loads(line) for line in open(a.inp) if line.strip()]
    latest: dict[tuple[str, str], dict[str, Any]] = {(r["pattern"], r["config"]): r for r in runs}
    deltas: dict[str, Any] = {}
    for (pat, cfg), r in sorted(latest.items()):
        base_cfg = "QM" if cfg.endswith("_QM") else "B0"
        for ref_cfg in sorted({"B0", base_cfg}):
            b0 = latest.get((pat, ref_cfg))
            if b0 is None or cfg == ref_cfg:
                continue
            for tag, s in r["shapes"].items():
                sb = b0["shapes"].get(tag)
                if sb is None:
                    continue
                deltas.setdefault(pat, {}).setdefault(f"{cfg}_vs_{ref_cfg}", {})[tag] = {
                    "d_total_ms": round(s["total_ms"] - sb["total_ms"], 2),
                    "d_total_pct": round(100.0 * (s["total_ms"] / sb["total_ms"] - 1.0), 2),
                    "d_fwd_ms": round(s["fwd_ms"] - sb["fwd_ms"], 2),
                    "d_bwd_ms": round(s["bwd_ms"] - sb["bwd_ms"], 2),
                    "d_peak_gib": round(s["peak_gib"] - sb["peak_gib"], 2),
                }
    doc = {
        "task": "G5 Part A: slim (tail-only, Pass-1 prefix-shared) ALF-Win4-Sink on 400M H4-K4 4H:4A",
        "b0": "06c0111 + 129f9da ALL + 4d453a2 exact + 39a1c59 (VOSLossQ4Gen20D); canonical [5B]->QM->ALF->G1 chain",
        "compiled": "apply_regional_compile(fullgraph=True); QM region = reduce-overhead CUDA graphs",
        "tf32": "train_vos.py-matched",
        "metric": "median of 12 steps after warmup; fwd = forward+loss, bwd = backward, opt = zclip+opt.step+route bias",
        "runs": [latest[k] for k in sorted(latest)],
        "deltas": deltas,
    }
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(deltas, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--pattern", required=True, choices=["HHAAHHAA", "HAHAHAHA"])
    b.add_argument("--config", required=True, choices=list(BENCH_CONFIGS))
    b.add_argument("--shapes", default="8x8x384,8x8x512,4x16x512")
    b.add_argument("--warmup", type=int, default=5)
    b.add_argument("--steps", type=int, default=12)
    b.add_argument("--out", required=True)
    g = sub.add_parser("aggregate")
    g.add_argument("--inp", required=True)
    g.add_argument("--out", required=True)
    a = ap.parse_args()
    _bench_main(a) if a.cmd == "bench" else _aggregate_main(a)


__all__ = [
    "ALFSlimConfig",
    "BENCH_CONFIGS",
    "make_walnut_h4k4_alf_slim_config",
    "patch_walnut_h4k4_alf_slim",
    "unpatch_walnut_h4k4_alf_slim",
]


if __name__ == "__main__":
    main()
