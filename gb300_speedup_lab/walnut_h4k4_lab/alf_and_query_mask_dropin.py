"""Task G3 (Parts A & B): reversible Phase-4/5 drop-ins for Walnut `H4-K4` on locked `4H:4A`.

Part A -- `ALF-Win4-Sink` (Gen 21, Phase 4):
  * `patch_walnut_h4k4_alf` / `unpatch_walnut_h4k4_alf`: mounts `AttentionLatentFeedback`
    (`alf_win4` + `use_cmm_sink=True`, `sink_init_logit=-3.0`, fused `alf_triton_sm103.py` kernels)
    onto `CorrHyena4DV3` (`HHAAHHAA` / `HAHAHAHA`) on top of `06c0111` + `129f9da`
    (`patch_walnut_h4k4_g1_fusions`, composes in either patch order) + `39a1c59` (`VOSLossQ4Gen20D`).
  * `build_walnut_h4k4_g3_optimizer` / `split_g3_aux_lr_param_groups`: `hyb_norokls_normuon_v3`
    with ALF `frontier_proj_{down,up}` split into a dedicated decayed cautious AdamW group at
    `4x aux_lr` (`aux_g3_alf_frontier_proj`) -- zero duplicate / dropped parameters.
  * `WalnutH4K4G3StreamingModel`: 1-pass `f_{t-1} -> query slot W-1` ALF carry for
    `eval_vos_streaming.SlidingWindowStreamingAdapter` (`W=8` / `W=16`, strict `N=1` ticks).

Part B -- `Query/Mask K=2` (Gen 22, Phase 5):
  * `patch_walnut_h4k4_query_mask_k2` / `unpatch_walnut_h4k4_query_mask_k2`: wraps
    `QueryMaskRefinerLoop` (`Q=16 = 8 FG + 8 BG/distractor`, `K=2`, `looped_moe_128m.py`) between
    `norm_f` and the decoder via a kwargs-transparent outer forward (`alf_*` kwargs pass straight
    through), always kept OUTERMOST (`ensure_walnut_h4k4_g3_qm_outermost`) so neither G1 nor ALF can
    bypass it.  Zero-init `out_gate` => bit-exact step-0 identity.
  * `out_gate` routed into a dedicated decayed cautious AdamW group at `2-4x aux_lr` (default `3x`,
    `aux_g3_qm_out_gate`).
  * `VOSLossQ4Gen20DWithQMAux`: optional coarse + iter-1 BCE/Dice aux supervision around
    `VOSLossQ4Gen20D` (`39a1c59`) -- same `(loss, metrics)` contract.

Both parts keep `regional_compile(fullgraph=True)` (+ an optional fullgraph-compiled QM region) and
`DDP(static_graph=True)` working.  Zero edits to `b300_400m_scratch/`; zero proprietary deps.

CLI (one `(pattern, config)` per process, appends one JSON line):
  python -m gb300_speedup_lab.walnut_h4k4_lab.alf_and_query_mask_dropin bench \
      --pattern HHAAHHAA --config ALFQM --out runs.jsonl
  python -m gb300_speedup_lab.walnut_h4k4_lab.alf_and_query_mask_dropin aggregate \
      --inp runs.jsonl --out g3_alf_qm_k2_gb300_bench.json
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import time
import types
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos import models as _so_models

from gb300_speedup_lab.alf_128m import alf_module as _alf_mod
from gb300_speedup_lab.alf_128m.alf_module import (
    ALFConfig,
    AttentionLatentFeedback,
    patch_corrgdn2_with_alf,
    unpatch_corrgdn2_with_alf,
)
from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as _g1
from gb300_speedup_lab.walnut_h4k4_lab.looped_moe_128m import (
    QueryMaskRefinerConfig,
    QueryMaskRefinerLoop,
    _disable_autocast_ctx,
    compute_qm_coarse_mask_loss,
)

G3_ALF_FRONTIER_GROUP = "aux_g3_alf_frontier_proj"
G3_QM_OUT_GATE_GROUP = "aux_g3_qm_out_gate"
_QM_TAG = "_g3_bm_qm_forward"
_DICT_MISSING = object()


# =============================================================================
# 0. Small helpers
# =============================================================================


def _unwrap(model: nn.Module) -> nn.Module:
    cur: Any = model
    for _ in range(8):
        if isinstance(cur, nn.parallel.DistributedDataParallel) or (
            hasattr(cur, "module") and isinstance(getattr(cur, "module"), nn.Module)
        ):
            cur = cur.module
            continue
        if hasattr(cur, "_orig_mod") and isinstance(getattr(cur, "_orig_mod"), nn.Module):
            cur = cur._orig_mod
            continue
        break
    return cur


def _layer_pattern(raw: nn.Module) -> str:
    kinds = []
    for blk in getattr(raw, "blocks", []):
        orig = getattr(blk, "_orig_mod", blk)
        kinds.append(str(getattr(orig, "kind", "?")))
    return "".join(kinds)


def _check_h_a_pattern(raw: nn.Module, strict: bool) -> str:
    pat = _layer_pattern(raw)
    if strict:
        if not pat or set(pat) - {"H", "A"} or pat.count("H") != pat.count("A"):
            raise ValueError(f"G3 drop-ins expect a locked nH:nA (e.g. 4H:4A) layer pattern, got {pat!r}")
    return pat


def _require_corrgdn2(raw: nn.Module) -> None:
    if not isinstance(raw, _so_models.CorrHyena4DV3):
        raise TypeError(f"G3 drop-ins require CorrHyena4DV3, got {type(raw).__name__}")


def _is_qm_bm(obj: Any) -> bool:
    return isinstance(obj, _g1._G1BoundMethod) and obj.fn is _g3_qm_forward


def _is_alf_method(obj: Any) -> bool:
    """Upstream ALF forward, or any ALF-contract forward tagged `_g3_alf_like` (e.g. G5 slim tail-only ALF)."""
    return isinstance(obj, types.MethodType) and (
        obj.__func__ is _alf_mod._alf_corrgdn2_forward or bool(getattr(obj.__func__, "_g3_alf_like", False))
    )


def _is_classbound_forward(raw: nn.Module, v: Any) -> bool:
    return isinstance(v, types.MethodType) and v.__self__ is raw and v.__func__ is type(raw).forward


def _pop_classbound_forward(raw: nn.Module) -> None:
    """Remove a leftover instance-level `forward` that merely re-binds the class method (exact clean state)."""
    cur = raw.__dict__.get("forward", None)
    if isinstance(cur, types.MethodType) and cur.__self__ is raw and cur.__func__ is type(raw).forward:
        raw.__dict__.pop("forward", None)


# =============================================================================
# 1. Part A -- ALF-Win4-Sink drop-in
# =============================================================================


def make_walnut_h4k4_alf_win4_sink_config(**overrides: Any) -> ALFConfig:
    """Gen-21 `ALF-Win4-Sink` config (Gen-20A Walnut recipe with `sink_init_logit=-3.0`)."""
    base: dict[str, Any] = dict(
        mode="alf_win4",
        proj_rank=64,
        init_share=0.08,
        train_passes=2,
        eval_passes=2,
        pass1_detach=True,
        pass1_loss_weight=0.0,
        pass2_loss_weight=1.0,
        win_size=4,
        use_triton=True,
        alf_lr_scale=4.0,
        active=True,
        use_cmm_sink=True,
        sink_init_logit=-3.0,
        sink_init_scale=2.0,
    )
    base.update(overrides)
    return ALFConfig(**base)


def patch_walnut_h4k4_alf(
    model: nn.Module,
    cfg: ALFConfig | None = None,
    *,
    sink_logit_init: float | None = None,
    strict_pattern: bool = True,
) -> dict[str, Any]:
    """Mount `ALF-Win4-Sink` on `CorrHyena4DV3` (idempotent, reversible, G1/QM order-agnostic)."""
    raw = _unwrap(model)
    _require_corrgdn2(raw)
    pat = _check_h_a_pattern(raw, strict_pattern)
    _g1._g1_warm_upstream_lazy_inits()
    alf_cfg = cfg if cfg is not None else make_walnut_h4k4_alf_win4_sink_config()
    if sink_logit_init is not None:
        alf_cfg = dataclasses.replace(alf_cfg, sink_init_logit=float(sink_logit_init))
    if not alf_cfg.use_sublayer_feedback() or alf_cfg.mode == "none":
        raise ValueError(f"G3 ALF expects a sublayer-feedback mode (alf_win4), got {alf_cfg.mode!r}")

    qm_on = bool(getattr(raw, "_g3_qm_installed", False))
    if qm_on:
        ensure_walnut_h4k4_g3_qm_outermost(raw)
    if hasattr(raw, "_alf_orig_forward"):
        _unpatch_alf_raw(raw)  # idempotent re-patch (fresh ALF params, same as upstream semantics)
    alf = patch_corrgdn2_with_alf(raw, alf_cfg)
    alf.train(raw.training)
    raw._g3_alf_installed = True  # type: ignore[attr-defined]
    ensure_walnut_h4k4_g3_qm_outermost(raw)  # QM back on top; ALF below any 5b root scope
    return {
        "pattern": pat,
        "mode": alf_cfg.mode,
        "use_cmm_sink": bool(alf_cfg.use_cmm_sink),
        "sink_init_logit": float(alf_cfg.sink_init_logit),
        "proj_rank": int(alf_cfg.proj_rank),
        "alf_params": int(alf.param_count()),
        "g1_trunk_under_alf": isinstance(getattr(raw, "_alf_orig_forward", None), _g1._G1BoundMethod),
        "qm_outermost": qm_on,
        "forward_chain": _chain_labels(raw),
    }


def _unpatch_alf_raw(raw: nn.Module) -> bool:
    """Splice ALF out at any chain depth (upstream `unpatch_corrgdn2_with_alf` assumes ALF is outermost)."""
    if not hasattr(raw, "_alf_orig_forward"):
        return False
    found = _extract(raw, _is_alf_method) is not None
    if not found:  # not reachable through the chain: fall back to upstream semantics
        unpatch_corrgdn2_with_alf(raw)
    else:
        raw.__dict__.pop("_alf_orig_forward", None)
        if "alf" in raw._modules:
            del raw._modules["alf"]
    _pop_classbound_forward(raw)
    return True


def unpatch_walnut_h4k4_alf(model: nn.Module) -> dict[str, Any]:
    """Remove `patch_walnut_h4k4_alf` exactly (keeps G1 and QM layers intact)."""
    raw = _unwrap(model)
    ok = _unpatch_alf_raw(raw)
    raw.__dict__.pop("_g3_alf_installed", None)
    return {"unpatched_alf": bool(ok)}


def set_walnut_h4k4_alf_active(model: nn.Module, active: bool) -> bool:
    """Start25-style runtime toggle (`active=False` => exact 1-pass trunk + DDP zero-touch)."""
    alf = getattr(_unwrap(model), "alf", None)
    if alf is None:
        return False
    alf.active = bool(active)
    return True


# =============================================================================
# 2. Part B -- Query/Mask K=2 drop-in
# =============================================================================


class G3QueryMaskRefinerLoop(QueryMaskRefinerLoop):
    """`QueryMaskRefinerLoop` with an optional iter-1 coarse-logit tap (identical parameters & state_dict).

    `forward(..., return_iter1=True)` additionally returns the coarse logits after refinement iteration 1
    (`[B, T, 1, Hp, Wp]`) for deep supervision; `return_iter1=False` is bit-identical to the base class.
    """

    def _step_single_frame_g3(
        self,
        q_prev: torch.Tensor,
        k_sp_t: torch.Tensor,
        v_sp_t: torch.Tensor,
        *,
        loop_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_cur = q_prev
        coarse_logits = self._compute_mask_logits(q_cur, k_sp_t)
        coarse_iter1 = coarse_logits
        for k in range(loop_k):
            slot_k = min(k, self.num_step_slots - 1)
            step_emb = self.step_embeds[slot_k].to(dtype=q_cur.dtype)
            q_work = q_cur + step_emb
            q_work = q_work + self._cross_attn(self.norm_ca_q[slot_k](q_work), k_sp_t, v_sp_t, coarse_logits)
            q_work = q_work + self._self_attn(self.norm_sa[slot_k](q_work))
            h_ffn = self.norm_ffn[slot_k](q_work)
            q_work = q_work + self.ffn_w2(F.silu(self.ffn_w1(h_ffn)) * self.ffn_w3(h_ffn))
            dg = self.delta_gates[slot_k].to(dtype=q_cur.dtype).view(1, 1, self.d_q)
            q_cur = q_cur + dg * (q_work - q_cur)
            ms = self.mask_step_scales[slot_k].float()
            coarse_logits = coarse_logits + ms * self._compute_mask_logits(q_cur, k_sp_t)
            if k == 0:
                coarse_iter1 = coarse_logits
        gate_in = torch.cat([self.state_norm_prev(q_prev), self.state_norm_new(q_cur)], dim=-1)
        g_t = torch.sigmoid(self.state_gate_proj(gate_in).float()).to(dtype=q_cur.dtype)
        q_t = q_prev + g_t * (q_cur - q_prev)
        coarse_logits = coarse_logits + self.mask_out_scale.float() * self._compute_mask_logits(q_t, k_sp_t)
        return q_t, coarse_logits, coarse_iter1

    def forward(  # type: ignore[override]
        self,
        x_top: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        online_state: torch.Tensor | None = None,
        loop_k: int | None = None,
        return_iter1: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        if not return_iter1:
            return super().forward(x_top, prompt_mask, online_state=online_state, loop_k=loop_k)
        B, T, Hp, Wp, D = x_top.shape
        N = Hp * Wp
        eff_k = self.active_loop_k if loop_k is None else int(loop_k)
        if eff_k < 0:
            raise ValueError(f"QueryMaskRefinerLoop loop_k must be >= 0, got {eff_k}")
        x_flat = x_top.reshape(B, T, N, D)
        k_sp = self.sp_k_norm(self.sp_k_proj(x_flat))
        v_sp = self.sp_v_proj(x_flat)
        if online_state is None:
            q_prev = self._seed_queries_from_prompt(k_sp[:, 0], v_sp[:, 0], prompt_mask, Hp, Wp).to(dtype=k_sp.dtype)
        else:
            if online_state.shape != (B, self.num_queries, self.d_q):
                raise ValueError(
                    f"QueryMaskRefinerLoop online_state expected shape {(B, self.num_queries, self.d_q)}, "
                    f"got {tuple(online_state.shape)}"
                )
            q_prev = online_state.to(device=k_sp.device, dtype=k_sp.dtype)
            if self.training and torch.is_grad_enabled():
                q_prev = q_prev + ((self.base_queries.sum() + self.bg_sim_bias) * 0.0).to(dtype=q_prev.dtype)
        q_seq: list[torch.Tensor] = []
        coarse_seq: list[torch.Tensor] = []
        it1_seq: list[torch.Tensor] = []
        for t in range(T):
            q_prev, coarse_t, it1_t = self._step_single_frame_g3(q_prev, k_sp[:, t], v_sp[:, t], loop_k=eff_k)
            q_seq.append(q_prev)
            coarse_seq.append(coarse_t)
            it1_seq.append(it1_t)
        q_all = torch.stack(q_seq, dim=1)
        coarse_all = torch.stack(coarse_seq, dim=1)
        qm_coarse_logits = coarse_all.view(B, T, 1, Hp, Wp)
        qm_iter1_logits = torch.stack(it1_seq, dim=1).view(B, T, 1, Hp, Wp)
        BT = B * T
        H, Dh = self.num_heads, self.head_dim
        q_bt = self.p2q_norm(q_all.reshape(BT, self.num_queries, self.d_q))
        rk = self.p2q_k_proj(q_bt).view(BT, self.num_queries, H, Dh).transpose(1, 2)
        rv = self.p2q_v_proj(q_bt).view(BT, self.num_queries, H, Dh).transpose(1, 2)
        rq = k_sp.reshape(BT, N, H, Dh).transpose(1, 2)
        readout = F.scaled_dot_product_attention(rq, rk, rv).transpose(1, 2).reshape(BT, N, self.d_q)
        coarse_prob = torch.sigmoid(coarse_all.reshape(BT, N, 1)).to(dtype=readout.dtype)
        readout = readout + self.mask_to_readout(coarse_prob)
        delta_x = self.sp_out_proj(self.p2q_out_norm(readout)).view(B, T, Hp, Wp, D)
        og = self.out_gate.to(dtype=x_top.dtype).view(1, 1, 1, 1, D)
        x_top_refined = x_top + og * delta_x.to(dtype=x_top.dtype)
        return x_top_refined, qm_coarse_logits, q_prev, qm_iter1_logits


def make_walnut_h4k4_qm_k2_config(**overrides: Any) -> QueryMaskRefinerConfig:
    base: dict[str, Any] = dict(
        arm="h4k4_query_mask_k2",
        num_queries=16,
        n_fg=8,
        d_q=256,
        num_heads=4,
        ffn_mult=2,
        loop_k=2,
        out_gate_init=0.0,
        delta_gate_init=0.0,
        coarse_loss_weight=0.15,
    )
    base.update(overrides)
    return QueryMaskRefinerConfig(**base)


def _g3_qm_forward(
    self: Any,
    frames_rgb: torch.Tensor,
    prompt_mask: torch.Tensor,
    *args: Any,
    online_state: torch.Tensor | None = None,
    qm_loop_k: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Outer `CorrHyena4DV3.forward` running `qm_refiner` on `taps[-1]` right before the decoder.

    Transparent to every inner layer (ALF `alf_*` / `eval_passes_override` kwargs, G1 trunk, upstream).
    """
    bm = self.__dict__.get(_QM_TAG, None)
    inner = bm.orig_callable if isinstance(bm, _g1._G1BoundMethod) else types.MethodType(type(self).forward, self)
    refiner: G3QueryMaskRefinerLoop | None = getattr(self, "qm_refiner", None)
    if refiner is None:
        return inner(frames_rgb, prompt_mask, *args, **kwargs)
    want_it1 = bool(getattr(self, "_g3_qm_return_iter1", False)) and refiner.training
    if getattr(refiner, "_g3_compile_mode", "") == "reduce-overhead" and refiner.training and torch.is_grad_enabled():
        live = [n for n, p in refiner.named_parameters() if p.grad is not None]
        if live:  # bug-hunter #2121: CUDA-graph-tree outputs (incl. stolen .grad) are overwritten by the next replay
            raise RuntimeError(
                "QM refiner is a CUDA-graph (reduce-overhead) region but refiner .grad tensors are alive "
                f"({live[:3]}...): call zero_grad(set_to_none=True) before every forward, or compile the region "
                "with compile_walnut_h4k4_g3_regions(cudagraphs=False) for grad accumulation / aux-only zeroing"
            )
    real_decoder = self._modules["decoder"]
    captured: dict[str, torch.Tensor] = {}

    def _decoder_bridge(*dec_args: Any, **dec_kwargs: Any) -> Any:
        if dec_args:
            taps_in, rest = dec_args[0], dec_args[1:]
        else:
            taps_in, rest = dec_kwargs["taps"], ()
        res = refiner(taps_in[-1], prompt_mask, online_state=online_state, loop_k=qm_loop_k, return_iter1=want_it1)
        new_taps = [*taps_in[:-1], res[0]]
        if dec_args:
            dec_out = real_decoder(new_taps, *rest, **dec_kwargs)
        else:
            nk = dict(dec_kwargs)
            nk["taps"] = new_taps
            dec_out = real_decoder(**nk)
        captured["qm_coarse_logits"] = res[1]
        captured["qm_online_state"] = res[2]
        if want_it1:
            captured["qm_coarse_logits_iter1"] = res[3]
        if isinstance(dec_out, dict):
            dec_out.update(captured)
        return dec_out

    prev = self.__dict__.get("decoder", _DICT_MISSING)
    self.__dict__["decoder"] = _decoder_bridge
    try:
        out = inner(frames_rgb, prompt_mask, *args, **kwargs)
    finally:
        if prev is _DICT_MISSING:
            self.__dict__.pop("decoder", None)
        else:
            self.__dict__["decoder"] = prev
    if isinstance(out, dict):
        for k, v in captured.items():
            out.setdefault(k, v)
    return out


def _is_5b_root_scope(obj: Any) -> bool:
    """`compile_stem` 5b root `_patched_root_forward_reset_slab` wrapper: a transparent execution scope."""
    fn = getattr(obj, "_fn", None)
    return type(obj).__name__ == "_BoundPatchedMethod" and getattr(fn, "__name__", "") == "_patched_root_forward_reset_slab"


Slot = tuple[Callable[[Any], None], Any]


def _forward_slot_walk(raw: nn.Module) -> list[Slot]:
    """Walk the root `forward` wrapper chain as `(setter, node)` slots.

    Understands `_G1BoundMethod.orig_callable` (G1 / G3-QM), ALF (`_alf_orig_forward`) and the transparent 5b
    root scope (`_gb300_5b_orig_methods['forward']` + `_prev_orig`), so layers can be spliced at any depth.
    """
    slots: list[Slot] = []
    node = raw.__dict__.get("forward", None)
    setter: Callable[[Any], None] = lambda v: setattr(raw, "forward", v)  # noqa: E731
    seen: set[int] = set()
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        slots.append((setter, node))
        if hasattr(node, "orig_callable"):
            setter = (lambda n: (lambda v: setattr(n, "orig_callable", v)))(node)
            node = node.orig_callable
        elif _is_alf_method(node):
            setter = lambda v: setattr(raw, "_alf_orig_forward", v)  # noqa: E731
            node = raw.__dict__.get("_alf_orig_forward", None)
        elif _is_5b_root_scope(node):
            saved = raw.__dict__.get("_gb300_5b_orig_methods", None)
            if not (isinstance(saved, dict) and "forward" in saved):
                break

            def _set5b(v: Any, d: dict = saved, bm: Any = node) -> None:
                # `None` == "no instance override" (5b falls back to the class forward and restores by popping).
                old = d.get("forward", None)
                nv = None if _is_classbound_forward(raw, v) else v
                d["forward"] = nv
                if getattr(bm, "_prev_orig", None) is old:
                    bm._prev_orig = nv

            setter = _set5b
            prev = saved["forward"]
            node = prev if callable(prev) else types.MethodType(type(raw).forward, raw)
        else:
            break
    return slots


def _chain_labels(raw: nn.Module) -> list[str]:
    out = []
    for _s, n in _forward_slot_walk(raw):
        if _is_qm_bm(n):
            out.append("QM")
        elif _is_alf_method(n):
            out.append("ALF")
        elif _is_5b_root_scope(n):
            out.append("5B_SCOPE")
        elif isinstance(n, _g1._G1BoundMethod) and n.fn is _g1._g1_corrgdn2_forward:
            out.append("G1")
        elif isinstance(n, types.MethodType) and n.__func__ is type(raw).forward:
            out.append("BASE")
        else:
            out.append(type(n).__name__)
    return out


def _next_of(raw: nn.Module, node: Any) -> Any:
    if hasattr(node, "orig_callable"):
        return node.orig_callable
    if _is_alf_method(node):
        return raw.__dict__.get("_alf_orig_forward", None)
    raise TypeError(type(node).__name__)


def _extract(raw: nn.Module, pred: Callable[[Any], bool]) -> Any | None:
    """Splice the first node matching `pred` out of the chain (its successor takes its slot)."""
    for setter, node in _forward_slot_walk(raw):
        if pred(node):
            setter(_next_of(raw, node))
            return node
    return None


def _insert_below_scopes(raw: nn.Module, node: Any) -> None:
    """Insert `node` (QM bm or ALF method) right below any leading transparent 5b root scopes."""
    slots = _forward_slot_walk(raw)
    i = 0
    while i < len(slots) and _is_5b_root_scope(slots[i][1]):
        i += 1
    if i >= len(slots):
        raise RuntimeError("malformed forward chain: 5b root scope without a saved 'forward' entry")
    setter, cur = slots[i]
    if hasattr(node, "orig_callable"):
        node.orig_callable = cur
    elif _is_alf_method(node):
        raw._alf_orig_forward = cur  # type: ignore[attr-defined]
    else:
        raise TypeError(type(node).__name__)
    setter(node)


def _is_g1_trunk(obj: Any) -> bool:
    return isinstance(obj, _g1._G1BoundMethod) and obj.fn is _g1._g1_corrgdn2_forward


def canonicalize_walnut_h4k4_forward_chain(model: nn.Module) -> bool:
    """Re-layer the root forward chain to `[5b scope(s)] -> QM -> ALF -> G1 -> BASE`. Returns True if it changed.

    Every present semantic layer (G3 QM, ALF, G1 trunk) is spliced out and re-inserted directly below the leading
    transparent 5b root scope(s), so any patch order (G1 / upstream `patch_corrgdn2_with_alf` / 5b applied after
    or before the G3 layers, including `stack(5b) -> G1 -> ALF -> QM`) converges to one state, and the 5b
    `_module_execution_scope` (slab reset + root cfg) brackets the whole forward instead of being bypassed by a
    G1 / ALF trunk installed above it.  Equivalent to having applied G1 -> ALF -> QM before 5b.

    Unpatching: once G1's trunk sits below a 5b scope, upstream `unpatch_walnut_h4k4_g1_fusions` alone cannot
    splice it out (it only follows `orig_callable`).  Use `unpatch_walnut_h4k4_g3_stack`, or unpatch 5b first
    (LIFO), to restore the exact pre-patch forward.
    """
    raw = _unwrap(model)
    before = _chain_labels(raw)
    if getattr(raw, "_g3_qm_installed", False) and "QM" not in before:
        raise RuntimeError("QM refiner is installed but its forward wrapper is missing from the forward chain")
    if getattr(raw, "_g3_alf_installed", False) and "ALF" not in before:
        raise RuntimeError("ALF is installed but missing from the forward chain")
    want = [lb for lb in ("QM", "ALF", "G1") if lb in before]
    lead = 0
    while lead < len(before) and before[lead] == "5B_SCOPE":
        lead += 1
    rest = [lb for lb in before[lead:] if lb in ("QM", "ALF", "G1")]
    if before[lead : lead + len(want)] == want and rest == want and before.count("5B_SCOPE") == lead:
        return False
    nodes: dict[str, Any] = {}
    for lb, pred in (("QM", _is_qm_bm), ("ALF", _is_alf_method), ("G1", _is_g1_trunk)):
        if lb in want:
            nodes[lb] = _extract(raw, pred)
    for lb in ("G1", "ALF", "QM"):
        if lb in nodes:
            _insert_below_scopes(raw, nodes[lb])
    _pop_classbound_forward(raw)
    return _chain_labels(raw) != before


def ensure_walnut_h4k4_g3_qm_outermost(model: nn.Module) -> bool:
    """Back-compat alias of `canonicalize_walnut_h4k4_forward_chain` (QM ends up the outermost semantic layer)."""
    return canonicalize_walnut_h4k4_forward_chain(model)


def validate_walnut_h4k4_g3_stack(model: nn.Module) -> dict[str, Any]:
    """Assert canonical layering `[5b scope] -> QM -> ALF -> G1 trunk -> BASE` and lossless QM precision."""
    raw = _unwrap(model)
    chain = _chain_labels(raw)
    rep: dict[str, Any] = {"pattern": _layer_pattern(raw), "forward_chain": chain}
    lead = 0
    while lead < len(chain) and chain[lead] == "5B_SCOPE":
        lead += 1
    present = [lb for lb in ("QM", "ALF", "G1") if lb in chain]
    if chain[lead : lead + len(present)] != present or chain.count("5B_SCOPE") != lead:
        raise AssertionError(f"forward chain must be [5B_SCOPE*] -> QM -> ALF -> G1 -> BASE, got {chain}")
    if getattr(raw, "_g3_qm_installed", False):
        if "QM" not in chain:
            raise AssertionError(f"QM installed but missing from forward chain {chain}")
        from second_opt.vos.fp8_linear import FP8Linear

        bad = [n for n, m in raw.qm_refiner.named_modules() if isinstance(m, FP8Linear)]
        if bad:
            raise AssertionError(f"QM refiner linears converted to FP8Linear: {bad}")
    if getattr(raw, "_g3_alf_installed", False) and "ALF" not in chain:
        raise AssertionError(f"ALF installed but missing from forward chain {chain}")
    return rep


def patch_walnut_h4k4_query_mask_k2(
    model: nn.Module,
    cfg: QueryMaskRefinerConfig | None = None,
    *,
    iter1_aux: bool = True,
    compile_refiner: bool = False,
    fullgraph: bool = True,
    strict_pattern: bool = True,
) -> dict[str, Any]:
    """Mount `QueryMaskRefinerLoop(Q=16, K=2)` as the outermost, kwargs-transparent forward layer."""
    raw = _unwrap(model)
    _require_corrgdn2(raw)
    pat = _check_h_a_pattern(raw, strict_pattern)
    _g1._g1_warm_upstream_lazy_inits()
    qm_cfg = cfg if cfg is not None else make_walnut_h4k4_qm_k2_config()
    if hasattr(raw, "_qm_orig_forward"):
        raise RuntimeError("Upstream patch_corrgdn2_with_query_mask_refiner is installed; unpatch it first")
    if getattr(raw, "_g3_qm_installed", False):
        unpatch_walnut_h4k4_query_mask_k2(raw)
    ref_p = next(raw.parameters())
    refiner = G3QueryMaskRefinerLoop(int(raw.config.d_model), qm_cfg, device=ref_p.device)
    refiner.train(raw.training)  # a freshly attached submodule must follow the host's train/eval mode
    raw.qm_refiner = refiner  # type: ignore[attr-defined]
    bm = _g1._G1BoundMethod(_g3_qm_forward, raw, None)
    raw.__dict__[_QM_TAG] = bm
    if raw.__dict__.get("forward", None) is None:  # plain model: wrap the class-bound forward
        bm.orig_callable = getattr(raw, "forward")
        raw.forward = bm  # type: ignore[method-assign]
    else:
        _insert_below_scopes(raw, bm)
    raw._g3_qm_installed = True  # type: ignore[attr-defined]
    raw._g3_qm_return_iter1 = bool(iter1_aux)  # type: ignore[attr-defined]
    ensure_walnut_h4k4_g3_qm_outermost(raw)
    if compile_refiner:
        compile_walnut_h4k4_g3_regions(raw, fullgraph=fullgraph)
    return {
        "pattern": pat,
        "num_queries": int(refiner.num_queries),
        "n_fg": int(refiner.n_fg),
        "n_bg": int(refiner.n_bg),
        "d_q": int(refiner.d_q),
        "loop_k": int(refiner.active_loop_k),
        "qm_params": int(refiner.param_count()),
        "iter1_aux": bool(iter1_aux),
        "compiled_refiner": bool(compile_refiner),
    }


def unpatch_walnut_h4k4_query_mask_k2(model: nn.Module) -> dict[str, Any]:
    """Remove the QM layer exactly (refiner params + forward wrapper), preserving ALF / G1 layers."""
    raw = _unwrap(model)
    if not getattr(raw, "_g3_qm_installed", False):
        return {"unpatched_qm": False}
    ok = _extract(raw, _is_qm_bm) is not None
    raw.__dict__.pop(_QM_TAG, None)
    _pop_classbound_forward(raw)
    if "qm_refiner" in raw._modules:
        del raw._modules["qm_refiner"]
    for a in ("_g3_qm_installed", "_g3_qm_return_iter1"):
        raw.__dict__.pop(a, None)
    return {"unpatched_qm": bool(ok)}


def compile_walnut_h4k4_g3_regions(
    model: nn.Module,
    *,
    cudagraphs: bool = False,
    mode: str | None = None,
    dynamic: bool = False,
    fullgraph: bool = True,
) -> list[str]:
    """Compile the pure-PyTorch QM refiner region (`mod.compile`, same policy as `apply_regional_compile`).

    The refiner is a strictly sequential `T x K` recurrence over tiny `[B, 16, 256]` query tensors: ~1.7k (T=8) /
    ~3.1k (T=16) kernels per fwd+bwd, so with `mode="default"` it is CPU-launch bound (GB300, D=2048, K=2:
    47 / 116 ms wall vs 9 / 14 ms of GPU kernels).  `cudagraphs=True` (`mode="reduce-overhead"`, CUDA-graph
    trees, fullgraph) replays it at 8.7 / 13.6 ms.  It is opt-in because CUDA-graph trees require every refiner
    `.grad` to be `None` before each forward/backward (`zero_grad(set_to_none=True)` every step).  NOT compatible
    with `train_vos.py --grad-accum > 1` (no_sync micro-batches) or the `trunk_opt_pending` aux-only zero path;
    `_g3_qm_forward` raises loudly if a refiner `.grad` is alive.  `qm_coarse_logits*` / `qm_online_state` are
    CUDA-graph outputs overwritten by the next replay: `.clone()` anything kept across forward calls.
    """
    raw = _unwrap(model)
    out: list[str] = []
    ref = getattr(raw, "qm_refiner", None)
    eff_mode = mode if mode is not None else ("reduce-overhead" if cudagraphs else "default")
    if isinstance(ref, nn.Module) and getattr(ref, "_compiled_call_impl", None) is None:
        ref.compile(mode=eff_mode, dynamic=bool(dynamic), fullgraph=bool(fullgraph))
        ref._g3_compile_mode = eff_mode  # type: ignore[attr-defined]
        out.append("qm_refiner")
    return out


def apply_g1_fusions_preserving_g3_order(model: nn.Module, **g1_kwargs: Any) -> dict[str, Any]:
    """Apply `patch_walnut_h4k4_g1_fusions` and restore `QM -> ALF -> G1` layering."""
    rep = _g1.patch_walnut_h4k4_g1_fusions(model, **g1_kwargs)
    rep["g3_qm_relayered"] = ensure_walnut_h4k4_g3_qm_outermost(model)
    return rep


# =============================================================================
# 3. Optimizer: dedicated 4x frontier_proj / 3x out_gate decayed cautious AdamW groups
# =============================================================================


def _iter_opt_children(opt: Any) -> list[Any]:
    out: list[Any] = []
    stack = [opt]
    seen: set[int] = set()
    while stack:
        o = stack.pop()
        if o is None or id(o) in seen:
            continue
        seen.add(id(o))
        out.append(o)
        for a in ("matrix_opt", "aux_opt", "aux_adam_opt", "pre_aux_conv_opt", "post_aux_conv_opt", "aux_conv_opt"):
            stack.append(getattr(o, a, None))
        for s in getattr(o, "sub_optimizers", None) or []:
            stack.append(s)
    return out


def _refresh(opt: Any) -> None:
    for o in _iter_opt_children(opt):
        fn = getattr(o, "_refresh_param_groups", None)
        if callable(fn):
            fn()


def g3_aux_lr_targets(
    model: nn.Module, *, frontier_proj_lr_mult: float = 4.0, out_gate_lr_mult: float = 3.0
) -> dict[str, tuple[str, float, list[tuple[str, nn.Parameter]]]]:
    """Return `{group_name: (kind, lr_mult, [(name, param)])}` for present G3 aux-lr targets."""
    raw = _unwrap(model)
    out: dict[str, tuple[str, float, list[tuple[str, nn.Parameter]]]] = {}
    alf = getattr(raw, "alf", None)
    if isinstance(alf, AttentionLatentFeedback):
        ps = [
            (f"alf.{n}", p)
            for n in ("frontier_proj_down", "frontier_proj_up")
            if isinstance((p := getattr(alf, n, None)), nn.Parameter) and p.requires_grad
        ]
        if ps:
            out[G3_ALF_FRONTIER_GROUP] = ("alf_frontier_proj", float(frontier_proj_lr_mult), ps)
    qm = getattr(raw, "qm_refiner", None)
    if isinstance(qm, QueryMaskRefinerLoop) and qm.out_gate.requires_grad:
        out[G3_QM_OUT_GATE_GROUP] = ("qm_out_gate", float(out_gate_lr_mult), [("qm_refiner.out_gate", qm.out_gate)])
    return out


def split_g3_aux_lr_param_groups(
    optimizer: Any,
    model: nn.Module,
    *,
    aux_lr: float,
    frontier_proj_lr_mult: float = 4.0,
    frontier_proj_weight_decay: float = 0.027,
    out_gate_lr_mult: float = 3.0,
    out_gate_weight_decay: float = 0.027,
    pre_seen_ids: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Move ALF `frontier_proj_{down,up}` / QM `out_gate` into dedicated decayed cautious AdamW groups.

    Works on any `hyb_norokls_normuon_v3` `HybridOptimizer` (or plain `torch.optim.Optimizer`) BEFORE the
    first `step()`: each target param is removed from the C-AdamW group it was partitioned into and re-added
    as `{lr: mult * aux_lr, weight_decay: wd > 0, cautious: True, cautious_wd: True}` on the SAME child
    optimizer (so `set_lr_scale` / ZClip / OptW6 see a normal aux group). Idempotent.
    """
    if not (2.0 <= float(out_gate_lr_mult) <= 4.0):
        raise ValueError(f"out_gate_lr_mult must be in [2, 4], got {out_gate_lr_mult}")
    if float(frontier_proj_lr_mult) <= 0.0 or float(aux_lr) <= 0.0:
        raise ValueError("aux_lr and frontier_proj_lr_mult must be > 0")
    if float(frontier_proj_weight_decay) <= 0.0 or float(out_gate_weight_decay) <= 0.0:
        raise ValueError("G3 aux groups must be decayed (weight_decay > 0)")
    targets = g3_aux_lr_targets(model, frontier_proj_lr_mult=frontier_proj_lr_mult, out_gate_lr_mult=out_gate_lr_mult)
    wds = {G3_ALF_FRONTIER_GROUP: float(frontier_proj_weight_decay), G3_QM_OUT_GATE_GROUP: float(out_gate_weight_decay)}
    torch_opts = [o for o in _iter_opt_children(optimizer) if isinstance(o, torch.optim.Optimizer)]
    report: dict[str, Any] = {"groups": {}}
    for gname, (_kind, mult, named) in targets.items():
        tgt_ids = {id(p) for _, p in named}
        owner: torch.optim.Optimizer | None = None
        src_groups: list[dict[str, Any]] = []
        existing: dict[str, Any] | None = None
        for o in torch_opts:
            for g in o.param_groups:
                hit = [p for p in g["params"] if id(p) in tgt_ids]
                if not hit:
                    continue
                if owner is not None and o is not owner:
                    raise AssertionError(f"{gname}: target params spread over multiple child optimizers")
                owner = o
                if g.get("group_name") == gname:
                    existing = g
                else:
                    src_groups.append(g)
        if owner is None:
            raise AssertionError(f"{gname}: target params {[n for n, _ in named]} not found in optimizer")
        if src_groups:
            for o_p in [p for _, p in named]:
                st = owner.state.get(o_p, None)
                if st:
                    raise RuntimeError(f"{gname}: split must run before the first optimizer step")
            if getattr(owner, "_g3_frozen_layout", False):
                raise RuntimeError(f"{gname}: owner optimizer layout frozen")
            tmpl = dict(src_groups[0])
            for g in src_groups:
                g["params"] = [p for p in g["params"] if id(p) not in tgt_ids]
            owner.param_groups[:] = [g for g in owner.param_groups if len(g["params"]) > 0]
            if existing is not None:
                existing["params"].extend(p for _, p in named if all(p is not q for q in existing["params"]))
            else:
                new_g = {k: v for k, v in tmpl.items() if k != "params"}
                lr = float(aux_lr) * float(mult)
                new_g.update(
                    params=[p for _, p in named],
                    lr=lr,
                    base_lr=lr,
                    initial_lr=lr,
                    weight_decay=wds[gname],
                    group_name=gname,
                    is_aux=True,
                    cautious=True,
                    cautious_wd=True,
                )
                if "initial_lr" not in tmpl:
                    new_g.pop("initial_lr", None)
                owner.add_param_group(new_g)
        report["groups"][gname] = {
            "params": [n for n, _ in named],
            "lr": float(aux_lr) * float(mult),
            "lr_mult": float(mult),
            "weight_decay": wds[gname],
            "owner": type(owner).__name__,
        }
    _refresh(optimizer)
    verify_g3_optimizer_groups(
        optimizer, model, aux_lr=aux_lr, frontier_proj_lr_mult=frontier_proj_lr_mult,
        out_gate_lr_mult=out_gate_lr_mult, pre_seen_ids=pre_seen_ids,
    )
    return report


def g3_foreign_shard_param_ids(optimizer: Any, sharding: Any | None = None) -> set[int]:
    """ids of params owned by OTHER ranks in every ZeRO-1 `ShardingPlan` reachable from `optimizer` (+ `sharding`).

    Walks the trunk matrix plan (`HybridOptimizer.sharding`), its `gmoe_expert_sharding`, and the aux-conv NorMuon
    plans (`_aux_conv_sharding` / `aux_conv_sharding`) of every child optimizer.  Feed the result to
    `verify_g3_optimizer_groups(..., pre_seen_ids=...)` / `split_g3_aux_lr_param_groups(..., pre_seen_ids=...)`.
    """
    plans: list[Any] = []
    seen_plans: set[int] = set()

    def _add(p: Any) -> None:
        if p is None or id(p) in seen_plans or not hasattr(p, "owner_of") or not hasattr(p, "rank"):
            return
        seen_plans.add(id(p))
        plans.append(p)
        _add(getattr(p, "gmoe_expert_sharding", None))

    _add(sharding)
    for o in _iter_opt_children(optimizer):
        for a in ("sharding", "_aux_conv_sharding", "aux_conv_sharding", "gmoe_expert_sharding"):
            _add(getattr(o, a, None))
    out: set[int] = set()
    for p in plans:
        r = int(p.rank)
        out.update(int(pid) for pid, owner in p.owner_of.items() if int(owner) != r)
    return out


def verify_g3_optimizer_groups(
    optimizer: Any,
    model: nn.Module,
    *,
    aux_lr: float,
    frontier_proj_lr_mult: float = 4.0,
    out_gate_lr_mult: float = 3.0,
    pre_seen_ids: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Hard invariants: 0 duplicate / 0 dropped params; dedicated decayed cautious G3 groups at `mult * aux_lr`.

    `pre_seen_ids` (8-GPU sharded `HybridOptimizer`): ids of trainable params this rank's optimizer legitimately
    does NOT hold because another rank owns them (ZeRO-1 matrix shards, GMoE expert shards, aux-conv NorMuon
    shards; see `g3_foreign_shard_param_ids`).  Coverage then becomes `local ⊎ pre_seen == trainable` (disjoint,
    nothing foreign to the model), while the G3 dedicated groups (`frontier_proj_{down,up}`, `out_gate`, which
    live in the replicated `aux_adam_opt`) must still be held locally on every rank.
    """
    raw = _unwrap(model)
    groups = list(optimizer.param_groups)
    seen: dict[int, str] = {}
    for g in groups:
        gname = str(g.get("group_name", ""))
        for p in g["params"]:
            if id(p) in seen:
                raise AssertionError(f"duplicate param in groups {seen[id(p)]!r} and {gname!r}")
            seen[id(p)] = gname
    trainable = {id(p) for p in raw.parameters() if p.requires_grad}
    pre = {int(i) for i in pre_seen_ids} if pre_seen_ids is not None else set()
    both = set(seen) & pre
    if both:
        raise AssertionError(f"{len(both)} params are both held locally and listed in pre_seen_ids (double ownership)")
    if pre - trainable:
        raise AssertionError(f"{len(pre - trainable)} pre_seen_ids are not trainable params of this model")
    if set(seen) | pre != trainable:
        raise AssertionError(
            f"optimizer coverage mismatch: dropped={len(trainable - set(seen) - pre)} extra={len(set(seen) - trainable)}"
            + (f" (pre_seen={len(pre)})" if pre else "")
        )
    qm = getattr(raw, "qm_refiner", None)
    by_id = {id(p): g for g in groups for p in g["params"]}
    if isinstance(qm, nn.Module):
        bad = [n for n, p in qm.named_parameters() if p.requires_grad and id(p) in by_id and (
            not bool(by_id[id(p)].get("is_aux", False)) or str(by_id[id(p)].get("group_name", "")).startswith("matrix_"))]
        if bad:
            raise AssertionError(f"QM refiner params must stay out of the trunk matrix optimizer: {bad[:4]}")
    targets = g3_aux_lr_targets(raw, frontier_proj_lr_mult=frontier_proj_lr_mult, out_gate_lr_mult=out_gate_lr_mult)
    out: dict[str, Any] = {"n_groups": len(groups), "n_params": len(seen)}
    if isinstance(qm, nn.Module):
        owner: dict[str, int] = {}
        for _n, p in qm.named_parameters():
            if id(p) not in by_id:
                continue
            gname = str(by_id[id(p)].get("group_name", "?"))
            owner[gname] = owner.get(gname, 0) + 1
        out["qm_refiner_param_groups"] = owner  # trunk_opt_pending compat: all aux-child groups
        if pre:
            out["qm_refiner_params_owned_elsewhere"] = sum(1 for _n, p in qm.named_parameters() if id(p) in pre)
    for gname, (_kind, mult, named) in targets.items():
        foreign = [n for n, p in named if id(p) in pre]
        if foreign:
            raise AssertionError(f"{gname!r} params {foreign} must be held locally (replicated aux), not in pre_seen_ids")
        gs = [g for g in groups if g.get("group_name") == gname]
        if len(gs) != 1:
            raise AssertionError(f"expected exactly 1 {gname!r} group, got {len(gs)}")
        g = gs[0]
        ids = {id(p) for p in g["params"]}
        if ids != {id(p) for _, p in named}:
            raise AssertionError(f"{gname!r} must contain exactly {[n for n, _ in named]}")
        if not math.isclose(float(g["lr"]), float(aux_lr) * mult, rel_tol=1e-9):
            raise AssertionError(f"{gname!r} lr={g['lr']} != {mult} x aux_lr={aux_lr}")
        if float(g.get("weight_decay", 0.0)) <= 0.0:
            raise AssertionError(f"{gname!r} must be decayed")
        if not (bool(g.get("cautious", False)) and bool(g.get("cautious_wd", False))):
            raise AssertionError(f"{gname!r} must be cautious AdamW + cautious WD")
        if not bool(g.get("is_aux", False)) or str(g.get("group_name", "")).startswith("matrix_"):
            raise AssertionError(f"{gname!r} must be an aux (AdamW) group")
        out[gname] = {"lr": float(g["lr"]), "weight_decay": float(g["weight_decay"]), "n": len(ids)}
    return out


def build_walnut_h4k4_g3_optimizer(
    model: nn.Module,
    *,
    lr: float = 0.025,
    aux_lr: float = 0.0011,
    weight_decay: float = 0.004,
    mlp_lr: float = 0.00105,
    mlp_wd: float = 0.043,
    embed_weight_decay: float = 0.027,
    seed: int = 42,
    opt_name: str = "hyb_norokls_normuon_v3",
    frontier_proj_lr_mult: float = 4.0,
    frontier_proj_weight_decay: float | None = None,
    out_gate_lr_mult: float = 3.0,
    out_gate_weight_decay: float | None = None,
    **builder_kwargs: Any,
) -> Any:
    """`hyb_norokls_normuon_v3` (Walnut B0 hparams) + G3 dedicated aux-lr groups (no-op without ALF/QM)."""
    from gb300_speedup_lab.alf_128m.bench_alf_power_sm103 import build_walnut_128m_optimizer

    raw = _unwrap(model)
    opt = build_walnut_128m_optimizer(
        raw,
        lr=lr,
        aux_lr=aux_lr,
        weight_decay=weight_decay,
        mlp_lr=mlp_lr,
        mlp_wd=mlp_wd,
        embed_weight_decay=embed_weight_decay,
        seed=seed,
        opt_name=opt_name,
        **builder_kwargs,
    )
    fwd = float(embed_weight_decay if frontier_proj_weight_decay is None else frontier_proj_weight_decay)
    owd = float(embed_weight_decay if out_gate_weight_decay is None else out_gate_weight_decay)
    rep = split_g3_aux_lr_param_groups(
        opt,
        raw,
        aux_lr=aux_lr,
        frontier_proj_lr_mult=frontier_proj_lr_mult,
        frontier_proj_weight_decay=fwd,
        out_gate_lr_mult=out_gate_lr_mult,
        out_gate_weight_decay=owd,
    )
    opt._g3_aux_lr_report = rep  # type: ignore[attr-defined]
    return opt


# =============================================================================
# 4. Loss: optional QM coarse + iter-1 aux supervision around VOSLossQ4Gen20D
# =============================================================================


class VOSLossQ4Gen20DWithQMAux(nn.Module):
    """`(loss, metrics) = criterion(...)` + `w_c * L_qm(coarse) + w_1 * L_qm(iter-1)` (BCE+Dice @ s16).

    Masks (`ignore_pixel_mask`, `valid_frame_mask`, `sample_weights`) are shared with the main criterion.
    Absent QM tensors (plain model / eval) => exact passthrough of the wrapped criterion.
    """

    def __init__(self, criterion: nn.Module, *, coarse_weight: float = 0.15, iter1_weight: float = 0.075) -> None:
        super().__init__()
        self.criterion = criterion
        self.coarse_weight = float(coarse_weight)
        self.iter1_weight = float(iter1_weight)

    def forward(
        self,
        mask_logits: torch.Tensor,
        target_masks: torch.Tensor,
        *,
        qm_coarse_logits: torch.Tensor | None = None,
        qm_coarse_logits_iter1: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        loss, metrics = self.criterion(mask_logits, target_masks, **kwargs)
        common = dict(
            ignore_pixel_mask=kwargs.get("ignore_pixel_mask"),
            valid_frame_mask=kwargs.get("valid_frame_mask"),
            sample_weights=kwargs.get("sample_weights"),
        )
        extra: dict[str, torch.Tensor] = {}
        if qm_coarse_logits is not None and self.coarse_weight > 0.0:
            extra["loss_qm_coarse"] = compute_qm_coarse_mask_loss(qm_coarse_logits, target_masks, **common)
            loss = loss + self.coarse_weight * extra["loss_qm_coarse"]
        if qm_coarse_logits_iter1 is not None and self.iter1_weight > 0.0:
            extra["loss_qm_iter1"] = compute_qm_coarse_mask_loss(qm_coarse_logits_iter1, target_masks, **common)
            loss = loss + self.iter1_weight * extra["loss_qm_iter1"]
        if kwargs.get("return_metrics", True) and isinstance(metrics, dict):
            metrics = dict(metrics)
            for k, v in extra.items():
                metrics[k] = float(v.detach())
        return loss, metrics


def qm_aux_loss_kwargs(out: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Pick QM aux tensors from a model output dict (empty for non-QM models)."""
    return {k: out[k] for k in ("qm_coarse_logits", "qm_coarse_logits_iter1") if isinstance(out.get(k), torch.Tensor)}


def patch_vos_loss_gen20d_qm_aux(criterion: nn.Module, **kw: Any) -> VOSLossQ4Gen20DWithQMAux:
    return VOSLossQ4Gen20DWithQMAux(criterion, **kw)


def unpatch_vos_loss_gen20d_qm_aux(criterion: nn.Module) -> nn.Module:
    return criterion.criterion if isinstance(criterion, VOSLossQ4Gen20DWithQMAux) else criterion


# =============================================================================
# 5. eval_vos_streaming: 1-pass ALF f_{t-1} -> query slot W-1 carry
# =============================================================================


class WalnutH4K4G3StreamingModel(nn.Module):
    """Drop-in model for `SlidingWindowStreamingAdapter` (`W=8` / `W=16`, strict `N=1` ticks).

    * ALF active: tick 0 of a stream runs ONE plain pass (`eval_passes_override=1`) and caches the last
      frame's `(slots, z_top)`; every later tick runs ONE pass with `alf_query_prev = f_{t-1}` injected
      only into query slot `W-1` (no 2-pass eval cost).  One cache entry per TTA view (`none` / `hflip` /
      `ms640`), matched on batch/shape + exact prompt + exact pinned slot-0 frame; a new object / video /
      view starts fresh.  `reset()` clears all entries.
    * QM: per-window causal query state (seeded from the pinned prompt each tick); `qm_online_state`
      is passed through.  Non-ALF models are forwarded unchanged.
    """

    def __init__(
        self, model: nn.Module, *, alf_query_carry: bool = True, n_new_per_tick: int = 1, max_views: int = 8
    ) -> None:
        super().__init__()
        self.model = model
        self.alf_query_carry = bool(alf_query_carry)
        self.n_new_per_tick = int(n_new_per_tick)
        self.max_views = int(max_views)
        # One carry entry per TTA view / stream: matched on (B, H, W, device) + exact prompt + exact window slot-0
        # frame (the pinned prompt frame), so `hflip` / `ms640` views never cross-leak or thrash the cache.
        self._entries: list[dict[str, Any]] = []
        self.stats = {"carry_ticks": 0, "fresh_ticks": 0, "passthrough_ticks": 0, "evictions": 0}

    def reset(self) -> None:
        self._entries.clear()

    def _match(self, key: tuple[Any, ...], prompt: torch.Tensor, frame0: torch.Tensor) -> dict[str, Any] | None:
        for e in self._entries:
            if (
                e["key"] == key
                and e["prompt"].shape == prompt.shape
                and torch.equal(e["prompt"], prompt)
                and torch.equal(e["frame0"], frame0)
            ):
                return e
        return None

    def forward(self, frames_rgb: torch.Tensor, prompt_mask: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        raw = _unwrap(self.model)
        alf = getattr(raw, "alf", None)
        T = int(frames_rgb.shape[1])
        use = (
            self.alf_query_carry
            and self.n_new_per_tick == 1
            and isinstance(alf, AttentionLatentFeedback)
            and alf.active
            and not raw.training
            and T > 1
            and "alf_query_prev" not in kwargs
            and "alf_external_prev" not in kwargs
        )
        if not use:
            self.stats["passthrough_ticks"] += 1
            return self.model(frames_rgb, prompt_mask, **kwargs)
        key = (tuple(frames_rgb.shape[:1]) + tuple(frames_rgb.shape[2:]), frames_rgb.device, frames_rgb.dtype)
        frame0 = frames_rgb[:, 0]
        ent = self._match(key, prompt_mask, frame0)
        kw = dict(kwargs)
        kw["alf_return_slots"] = True
        if ent is not None:
            kw["alf_query_prev"] = ent["prev"]
            self.stats["carry_ticks"] += 1
        else:
            kw["eval_passes_override"] = 1
            self.stats["fresh_ticks"] += 1
        out = self.model(frames_rgb, prompt_mask, **kw)
        slots = out.pop("alf_slots")
        z_top = out.pop("alf_z_top")
        prev = ([s[:, -1:].detach().clone() for s in slots], z_top[:, -1:].detach().clone())
        if ent is None:
            ent = {"key": key, "prompt": prompt_mask.detach().clone(), "frame0": frame0.detach().clone()}
            self._entries.append(ent)
            while len(self._entries) > self.max_views:
                self._entries.pop(0)
                self.stats["evictions"] += 1
                if self.stats["evictions"] == 1:
                    warnings.warn(
                        f"WalnutH4K4G3StreamingModel evicted a carry entry (max_views={self.max_views}); raise "
                        "max_views to >= objects x TTA views to keep every stream's f_{t-1} carry",
                        stacklevel=2,
                    )
        else:  # LRU refresh
            self._entries.remove(ent)
            self._entries.append(ent)
        ent["prev"] = prev
        return out


# =============================================================================
# 6. 1-call stack helper
# =============================================================================


def apply_walnut_h4k4_g3_stack(
    model: nn.Module,
    *,
    alf: bool = True,
    qm: bool = True,
    g1: bool = True,
    alf_cfg: ALFConfig | None = None,
    qm_cfg: QueryMaskRefinerConfig | None = None,
    g1_kwargs: dict[str, Any] | None = None,
    iter1_aux: bool = True,
) -> dict[str, Any]:
    """Canonical order `G1 -> ALF -> QM` (any later re-patch is re-layered by the G3 patchers)."""
    rep: dict[str, Any] = {}
    if g1:
        rep["g1"] = apply_g1_fusions_preserving_g3_order(model, **(g1_kwargs or {}))
    if alf:
        rep["alf"] = patch_walnut_h4k4_alf(model, alf_cfg)
    if qm:
        rep["qm"] = patch_walnut_h4k4_query_mask_k2(model, qm_cfg, iter1_aux=iter1_aux)
    rep["validate"] = validate_walnut_h4k4_g3_stack(model)
    return rep


def unpatch_walnut_h4k4_g3_stack(model: nn.Module) -> dict[str, Any]:
    """Remove QM, ALF and G1 (G1's trunk is spliced via the chain walker so it also leaves from under a 5b scope)."""
    raw = _unwrap(model)
    rep: dict[str, Any] = {"qm": unpatch_walnut_h4k4_query_mask_k2(raw), "alf": unpatch_walnut_h4k4_alf(raw)}
    g1_spliced = _extract(raw, _is_g1_trunk) is not None
    _pop_classbound_forward(raw)
    rep["g1"] = _g1.unpatch_walnut_h4k4_g1_fusions(raw)
    rep["g1_trunk_spliced"] = g1_spliced
    return rep


# =============================================================================
# 7. Compiled GB300 400M 4H:4A benchmark (one (pattern, config) per process)
# =============================================================================

BENCH_CONFIGS: dict[str, dict[str, bool]] = {
    "B0": {"alf": False, "qm": False},
    "ALF": {"alf": True, "qm": False},
    "QM": {"alf": False, "qm": True},
    "ALFQM": {"alf": True, "qm": True},
}


def build_walnut_h4k4_gen20d_criterion(device: torch.device) -> nn.Module:
    """Walnut locked R6* criterion (`VOSLoss(v2)` + `VOSLossGen9V2` dist-v2/proto) wrapped by `VOSLossQ4Gen20D`."""
    from gb300_speedup_lab.alf_128m.bench_alf_power_sm103 import build_walnut_vos_criterion
    from gb300_speedup_lab.walnut_h4k4_lab.vos_loss_q4_gen20d import VOSLossQ4Gen20D

    return VOSLossQ4Gen20D(build_walnut_vos_criterion(device), device=device)


def _set_train_vos_tf32() -> None:
    """Match `train_vos.py:8023-8026` numerics (TF32 matmul/cuDNN, fp32 matmul precision `high`)."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def _bench_main(a: argparse.Namespace) -> None:
    import gc

    from second_opt.vos.gmoe import collect_gmoe_layers, gmoe_aux_z_loss_scope

    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
    from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
        H4K4DenseTrunkStackConfig,
        WalnutH4K4Config,
        apply_walnut_h4k4_dense_trunk_stack,
        build_walnut_h4k4_model,
        count_h4k4_params,
    )

    cfgs = BENCH_CONFIGS[a.config]
    dev = torch.device("cuda")
    _set_train_vos_tf32()
    torch.manual_seed(0)
    model = build_walnut_h4k4_model(
        WalnutH4K4Config(img_size=512, t_len=8), device=dev, extra_kwargs={"layer_pattern": tuple(a.pattern)}
    )
    rep: dict[str, Any] = {}
    if cfgs["alf"]:
        rep["alf"] = patch_walnut_h4k4_alf(model)
    if cfgs["qm"]:
        rep["qm"] = patch_walnut_h4k4_query_mask_k2(model, iter1_aux=True)
    pinfo = count_h4k4_params(model)
    opt = build_walnut_h4k4_g3_optimizer(model, lr=0.025, aux_lr=0.0011, weight_decay=0.004, mlp_lr=0.00105, mlp_wd=0.043, seed=42)
    rep["opt_groups"] = verify_g3_optimizer_groups(opt, model, aux_lr=0.0011)
    crit: nn.Module = build_walnut_h4k4_gen20d_criterion(dev)
    if cfgs["qm"]:
        crit = VOSLossQ4Gen20DWithQMAux(crit, coarse_weight=0.15, iter1_weight=0.075)
    zclip = FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
    attach_clip_scale_to_optimizer(opt, zclip)
    apply_walnut_h4k4_dense_trunk_stack(
        model, H4K4DenseTrunkStackConfig(enable_regional_compile=False), criterion=None, optimizer=opt, zclip=zclip
    )
    rep["g1"] = {k: str(v)[:160] for k, v in apply_g1_fusions_preserving_g3_order(model).items()}
    rep["canonicalized"] = canonicalize_walnut_h4k4_forward_chain(model)  # same chain policy for B0 and G3 configs
    if not a.no_compile:
        apply_regional_compile(
            model, None, mode="default", dynamic=False, fullgraph=True,
            compile_gdn2_prologue=True, patch_1x1_channels_last=False,
        )
        rep["g3_regions"] = compile_walnut_h4k4_g3_regions(model, fullgraph=True, cudagraphs=not a.qm_no_cudagraphs)
    rep["validate"] = validate_walnut_h4k4_g3_stack(model)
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
                    out["mask_logits"], targets,
                    occ_logits=out.get("occ_logits"),
                    aux_mask_logits=out.get("aux_mask_logits"),
                    corr_aux_dict=out.get("corr_aux"),
                    pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
                    unc_logits=out.get("unc_logits"),
                    return_metrics=False,
                    **qm_aux_loss_kwargs(out),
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
            return (
                evs[0].elapsed_time(evs[1]), evs[1].elapsed_time(evs[2]), evs[2].elapsed_time(evs[3]),
                evs[0].elapsed_time(evs[3]), lv,
            )

        t0 = time.time()
        for wi in range(a.warmup):
            _one_step()
            print(f'[{time.strftime("%H:%M:%S")}] {tag} warmup {wi} done', flush=True)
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
        print(
            f"[{a.pattern} {a.config:5s}] {tag:16s} total={results[tag]['total_ms']:8.2f} ms "
            f"(fwd={results[tag]['fwd_ms']:7.2f} bwd={results[tag]['bwd_ms']:7.2f} opt={results[tag]['opt_ms']:6.2f}) "
            f"min/max={tots[0]:.2f}/{tots[-1]:.2f} peak={results[tag]['peak_gib']:.2f} GiB",
            flush=True,
        )
        del frames, prompt, targets
        gc.collect()

    alf = getattr(_unwrap(model), "alf", None)
    rec = {
        "pattern": a.pattern, "config": a.config, "params": pinfo, "compiled": not a.no_compile,
        "qm_cudagraphs": bool(cfgs["qm"] and not a.no_compile and not a.qm_no_cudagraphs),
        "warmup": a.warmup, "steps": a.steps, "shapes": results,
        "report": json.loads(json.dumps(rep, default=str)),
        "alf_diag": alf.collect_diagnostics() if isinstance(alf, AttentionLatentFeedback) else None,
        "gpu": torch.cuda.get_device_name(dev), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _aggregate_main(a: argparse.Namespace) -> None:
    runs = [json.loads(line) for line in open(a.inp) if line.strip()]
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for r in runs:
        cfg = r["config"]
        if BENCH_CONFIGS.get(cfg, {}).get("qm") and not r.get("qm_cudagraphs", False):
            cfg = f"{cfg}_nocg"  # QM region compiled with mode="default" (launch-bound reference)
            r = dict(r, config=cfg)
        latest[(r["pattern"], cfg)] = r
    deltas: dict[str, Any] = {}
    for (pat, cfg), r in sorted(latest.items()):
        b0 = latest.get((pat, "B0"))
        if b0 is None or cfg == "B0":
            continue
        for tag, s in r["shapes"].items():
            sb = b0["shapes"].get(tag)
            if sb is None:
                continue
            deltas.setdefault(pat, {}).setdefault(cfg, {})[tag] = {
                "d_total_ms": round(s["total_ms"] - sb["total_ms"], 2),
                "d_total_pct": round(100.0 * (s["total_ms"] / sb["total_ms"] - 1.0), 2),
                "d_fwd_ms": round(s["fwd_ms"] - sb["fwd_ms"], 2),
                "d_bwd_ms": round(s["bwd_ms"] - sb["bwd_ms"], 2),
                "d_opt_ms": round(s["opt_ms"] - sb["opt_ms"], 2),
                "d_peak_gib": round(s["peak_gib"] - sb["peak_gib"], 2),
            }
    doc = {
        "task": "G3 Parts A+B: ALF-Win4-Sink + QM-K2 on 400M H4-K4 4H:4A (B0 = 06c0111 + 129f9da ALL + 39a1c59)",
        "gpu": runs[-1]["gpu"] if runs else None,
        "compiled": "apply_regional_compile(fullgraph=True) + fullgraph qm_refiner region (reduce-overhead CUDA graphs; *_nocg = mode=default)",
        "chain": "canonical [5B_SCOPE] -> QM -> ALF -> G1 -> BASE for every config (B0 included)",
        "tf32": "train_vos.py-matched (allow_tf32 matmul+cudnn, float32_matmul_precision=high)",
        "stack": "apply_walnut_h4k4_dense_trunk_stack(regional compile last) + G1 ALL + VOSLossQ4Gen20D criterion",
        "metric": "median of 12 steps after warmup; fwd = forward+loss, bwd = backward, opt = zclip+opt.step+route bias",
        "runs": [latest[k] for k in sorted(latest)],
        "deltas_vs_B0": deltas,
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
    b.add_argument("--warmup", type=int, default=4)
    b.add_argument("--steps", type=int, default=12)
    b.add_argument("--no-compile", action="store_true")
    b.add_argument("--qm-no-cudagraphs", action="store_true", help="bench uses CUDA-graph QM region unless set")
    b.add_argument("--out", required=True)
    g = sub.add_parser("aggregate")
    g.add_argument("--inp", required=True)
    g.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "bench":
        _bench_main(a)
    else:
        _aggregate_main(a)


__all__ = [
    "BENCH_CONFIGS",
    "G3QueryMaskRefinerLoop",
    "G3_ALF_FRONTIER_GROUP",
    "G3_QM_OUT_GATE_GROUP",
    "VOSLossQ4Gen20DWithQMAux",
    "WalnutH4K4G3StreamingModel",
    "apply_g1_fusions_preserving_g3_order",
    "apply_walnut_h4k4_g3_stack",
    "build_walnut_h4k4_g3_optimizer",
    "build_walnut_h4k4_gen20d_criterion",
    "canonicalize_walnut_h4k4_forward_chain",
    "compile_walnut_h4k4_g3_regions",
    "ensure_walnut_h4k4_g3_qm_outermost",
    "g3_aux_lr_targets",
    "g3_foreign_shard_param_ids",
    "make_walnut_h4k4_alf_win4_sink_config",
    "make_walnut_h4k4_qm_k2_config",
    "patch_vos_loss_gen20d_qm_aux",
    "patch_walnut_h4k4_alf",
    "patch_walnut_h4k4_query_mask_k2",
    "qm_aux_loss_kwargs",
    "set_walnut_h4k4_alf_active",
    "split_g3_aux_lr_param_groups",
    "unpatch_vos_loss_gen20d_qm_aux",
    "unpatch_walnut_h4k4_alf",
    "unpatch_walnut_h4k4_g3_stack",
    "unpatch_walnut_h4k4_query_mask_k2",
    "validate_walnut_h4k4_g3_stack",
    "verify_g3_optimizer_groups",
]


if __name__ == "__main__":
    main()
