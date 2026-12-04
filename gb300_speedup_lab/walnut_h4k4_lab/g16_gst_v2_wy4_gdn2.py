#!/usr/bin/env python3
"""Task G16-A1 (Walnut port): `G_st-v2` exact M=4 WY recurrence on `second_opt.vos.gdn2.FrameChunkGatedDeltaNet2`.

This is the "G" mixer of the 128M student (`phase7_128m_online_distill.build_phase7_student_128m`; the G layers there
are causal, H=8, D=128, 2D spatial RoPE, `use_m3=False`, `use_occ_freeze=False`). The recurrence, the slot / gate
semantics and the kernels live in `g16_gst_v2_wy4_sm103.py` (looked up as module attributes at call time, so the
Triton kernels slot in behind the same functions); this file only ports them onto GDN2.

`GDN2WY4Mixer(FrameChunkGatedDeltaNet2)`
    Keeps the parent's `wq, wk, wv, wo, gate_down, vis_proj, o_norm_w, d_skip, occ_freeze_{scale,bias}`, the
    `_head_rms_norm` epilogue and the 2D RoPE. It replaces the v1 `gate_up` (3*H*D outputs) with
    `wy4_gate_up = Linear(gate_rank, H*(D+2M))` (bias via `init_wy4_gate_bias_`). It replaces the v1
    `salience_proj` (H outputs) with `wy4_salience_proj = Linear(d_in, H*M)` (output index h*M + m). Overriding
    `_forward_from_qkv` covers both `forward()` and the block's fused-QKV calls.

    Per frame t (spatial tokens n = 1..N, prefix tokens r = 1..R only at the clip head):
        x_pool_t = mean_n x_t,n
        vis_t    = clamp(frame_vis_t, 0, 1)   or   sigmoid(vis_proj(x_pool_t));   vis_0 = 1 if pin_t0_vis
        alpha, beta, w = wy4_gates(wy4_gate_up(silu(gate_down(x_pool_t))), vis_t)
        occ-freeze (use_occ_freeze and occ_logit given), t > 0 only, g = sigmoid(s*occ + b), g_0 = 1:
            alpha' = 1 - g (1 - alpha),  beta' = g beta,  w' = g w
        q, k     = RoPE2D(normalize(silu(wq x))), RoPE2D(normalize(silu(wk x)));   v = wv x
        k_slots, v_slots = wy4_form_slots(k, v, wy4_salience_proj(x))
        S0       = init_state + (1/R) sum_r normalize(silu(wk p_r))^T (wv p_r)     (prefix seed, as in GDN2)
        o, S_T   = gst_v2_wy4_recurrence(q, k_slots, v_slots, alpha, beta, w, S0)
        y        = wo(rms_norm_h(o + d_skip_h v) * o_norm_w)
    The prefix-token outputs read S_T, as in GDN2.

`gst_v2_wy4_gdn2_step(mixer, x_t, state, *, step_idx, occ_logit=None, frame_vis=None, prefix_tokens=None)`
    Has the exact contract of `stateful_streaming_128m._gdn2_step`. `x_t` is [B,1,Hp,Wp,C_in] and the return is
    [B,1,Hp,Wp,out_dim]. It assigns `state.S` (FP32 [B,H,D,D]). There are no host syncs, no `.item()` calls and no
    data-dependent Python branches, so it is CUDA-graph safe. Under no-grad / inference it uses
    `gst_v2_wy4_step_1frame`; with grad it uses the differentiable T=1 recurrence. Clip forward equals the step
    rollout.

`convert_gdn2_to_wy4_(model)` / `unconvert_gdn2_from_wy4_(model)`
    In-place class swap. The kept Parameter objects stay identical. The v1 `gate_up` / `salience_proj` are stashed
    unregistered, so they are not in `parameters()` or `state_dict` and are restored bit-exact.

`install_gdn2_wy4_stream_dispatch()` / `uninstall_gdn2_wy4_stream_dispatch()`
    Refcounted and buried-safe swap of the module attribute `stateful_streaming_128m._gdn2_step`. WY4 mixers go to
    the WY4 step; everything else is delegated to the recorded original.

Unsupported (clear `ValueError`): `use_m3=True` (which includes the rank-2 MIMO) and `bidirectional=True`.
"""
from __future__ import annotations

import contextlib
import math
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from second_opt.vos.attention_3d import apply_3d_rope_pytorch  # noqa: E402
from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2  # noqa: E402

from gb300_speedup_lab.walnut_h4k4_lab import g16_gst_v2_wy4_sm103 as _wy4  # noqa: E402

M_SLOTS = _wy4.M_SLOTS

SUPPORTED_FLAGS: dict[str, Any] = {
    "bidirectional": [False],
    "use_m3": [False],                     # (M3 includes the rank-2 MIMO) -> ValueError
    "use_2d_rope": [True, False],
    "fov_norm_rope": [True, False],
    "pin_t0_vis": [True, False],
    "use_occ_freeze": [True, False],
    "use_out_proj": [True, False],
    "d_in != d_model": True,
    "n_prefix_tokens": "R >= 0 (prefix seeds S0 at t=0, prefix outputs read S_T as in GDN2)",
    "frame_vis / occ_logit / occ_logit_mid / init_state / return_state / wo_fn": True,
    "backend / use_gluon_gdn2 / cache_fwd_intermediates": "ignored (WY4 recurrence from g16_gst_v2_wy4_sm103)",
}

_V1_ONLY = ("gate_up", "salience_proj")


def _check_supported(mod: FrameChunkGatedDeltaNet2, name: str = "") -> None:
    where = f" ({name})" if name else ""
    if bool(getattr(mod, "use_m3", False)):
        raise ValueError(f"GDN2WY4Mixer{where}: use_m3=True (GDN2-M3 temporal RoPE / trapezoid / MIMO) is unsupported")
    if bool(getattr(mod, "bidirectional", False)):
        raise ValueError(f"GDN2WY4Mixer{where}: bidirectional=True is unsupported (WY4 is a causal recurrence)")
    for attr in ("forward", "_forward_from_qkv"):
        if attr in mod.__dict__:
            raise ValueError(
                f"GDN2WY4Mixer{where}: instance-level `{attr}` override present (a fused stack patched this mixer); "
                "convert BEFORE applying such stacks or unpatch them first"
            )


def _reorder_modules(mod: nn.Module, order: list[str]) -> None:
    cur = mod._modules
    keys = [k for k in order if k in cur] + [k for k in cur if k not in order]
    mod._modules = OrderedDict((k, cur[k]) for k in keys)


# =============================================================================
# 1. Mixer
# =============================================================================


class GDN2WY4Mixer(FrameChunkGatedDeltaNet2):
    """`FrameChunkGatedDeltaNet2` with the v1 tr(G_t)=1 frame summary replaced by the exact M=4 WY recurrence."""

    _gst_v2_wy4 = True
    n_slots = M_SLOTS

    def __init__(self, d_model: int, *, wy4_seed: int = 0, **kwargs: Any) -> None:
        super().__init__(d_model, **kwargs)
        _check_supported(self)
        self._wy4_build_(seed=int(wy4_seed), inherit_v1_alpha=False, keep_stash=False)

    # ---- construction / conversion -----------------------------------------------------------------------------
    def _wy4_build_(self, *, seed: int, inherit_v1_alpha: bool, keep_stash: bool) -> dict[str, Any]:
        """Builds `wy4_gate_up` / `wy4_salience_proj` from the v1 `gate_up` / `salience_proj` and removes the latter
        (stashing them unregistered when `keep_stash`). Works on a v1 instance before its class swap."""
        gate_up: nn.Linear = self._modules["gate_up"]  # type: ignore[assignment]
        sal: nn.Linear = self._modules["salience_proj"]  # type: ignore[assignment]
        H, D, M, r, C = self.n_heads, self.head_dim, M_SLOTS, self.gate_rank, self.d_in
        dev, dt = gate_up.weight.device, gate_up.weight.dtype
        order = list(self._modules.keys())

        g_new = nn.Linear(r, H * (D + 2 * M), bias=True, device=dev, dtype=dt)
        s_new = nn.Linear(C, H * M, bias=sal.bias is not None, device=sal.weight.device, dtype=sal.weight.dtype)
        with torch.no_grad():
            if dev.type != "meta":
                g_new.weight.zero_()
                _wy4.init_wy4_gate_bias_(g_new.bias, H, D, M)
                if inherit_v1_alpha:
                    gw = gate_up.weight.view(H, 3, D, r)
                    gb = gate_up.bias.view(H, 3, D)
                    g_new.weight.view(H, D + 2 * M, r)[:, :D].copy_(gw[:, 0])
                    g_new.bias.view(H, D + 2 * M)[:, :D].copy_(gb[:, 0])
            if sal.weight.device.type != "meta":
                gen = torch.Generator(device="cpu").manual_seed(int(seed))
                noise = torch.randn((H, M, C), generator=gen, dtype=torch.float32) * (2.0 / math.sqrt(C))
                noise[:, 0].zero_()                                   # slot 0 == v1 salience exactly
                w1 = sal.weight.detach().float().cpu().view(H, 1, C)
                s_new.weight.copy_((w1 + noise).reshape(H * M, C).to(device=s_new.weight.device,
                                                                       dtype=s_new.weight.dtype))
                if sal.bias is not None:
                    s_new.bias.copy_(sal.bias.detach().view(H, 1).expand(H, M).reshape(H * M))
        for p in (g_new.weight, g_new.bias, s_new.weight):
            p._no_weight_decay = True  # type: ignore[attr-defined]
        if s_new.bias is not None:
            s_new.bias._no_weight_decay = True  # type: ignore[attr-defined]

        del self._modules["gate_up"]
        del self._modules["salience_proj"]
        self._modules["wy4_gate_up"] = g_new
        self._modules["wy4_salience_proj"] = s_new
        _reorder_modules(self, [{"gate_up": "wy4_gate_up", "salience_proj": "wy4_salience_proj"}.get(k, k)
                                for k in order])
        if keep_stash:
            self.__dict__["_wy4_v1_stash"] = {"gate_up": gate_up, "salience_proj": sal, "order": order}
        return {"added": int(sum(p.numel() for p in (*g_new.parameters(), *s_new.parameters()))),
                "removed": int(sum(p.numel() for p in (*gate_up.parameters(), *sal.parameters())))}

    # ---- shared per-frame semantics (clip == step by construction) ----------------------------------------------
    def _wy4_gates_for_frames(
        self,
        x_pool: torch.Tensor,                   # [B, T, C_in]
        frame_vis: torch.Tensor | None,         # [B, T] (probabilities) or None
        occ_logit: torch.Tensor | None,         # [B, T] or None
        first_is_t0: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x_pool.shape
        H, D, M = self.n_heads, self.head_dim, M_SLOTS
        grad = torch.is_grad_enabled()
        if frame_vis is not None:
            vis_raw = frame_vis.float().reshape(B, T).clamp(0.0, 1.0)
        else:
            vis_raw = torch.sigmoid(self.vis_proj(x_pool).reshape(B, T).float())
        if self.pin_t0_vis and first_is_t0:
            one = torch.ones((B, 1), device=x_pool.device, dtype=torch.float32)
            if grad and frame_vis is None:
                one = one + 0.0 * vis_raw[:, :1]                     # keep vis_proj in the graph (static_graph)
            vis_f = torch.cat([one, vis_raw[:, 1:]], dim=1) if T > 1 else one
        else:
            vis_f = vis_raw
        raw = self.wy4_gate_up(F.silu(self.gate_down(x_pool))).view(B, T, H, D + 2 * M)
        alpha, beta, w = _wy4.wy4_gates(raw, vis_f.view(B, T, 1, 1), D, M)
        if self.use_occ_freeze:
            assert self.occ_freeze_scale is not None and self.occ_freeze_bias is not None
            if occ_logit is None:
                if grad:
                    alpha = alpha + 0.0 * (self.occ_freeze_scale.float() + self.occ_freeze_bias.float())
            else:
                g = torch.sigmoid(self.occ_freeze_scale.float() * occ_logit.float().reshape(B, T)
                                  + self.occ_freeze_bias.float())
                if first_is_t0:
                    one = torch.ones((B, 1), device=x_pool.device, dtype=torch.float32)
                    if grad:
                        one = one + 0.0 * g[:, :1]
                    g = torch.cat([one, g[:, 1:]], dim=1) if T > 1 else one
                g3 = g.view(B, T, 1, 1)
                alpha = 1.0 - g3 * (1.0 - alpha)
                beta = g3 * beta
                w = g3 * w
        return alpha, beta, w

    def _wy4_tokens(
        self, q_raw: torch.Tensor, k_raw: torch.Tensor, v: torch.Tensor, B: int, T: int, H_sp: int, W_sp: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """[B, T*N, H, D] raw projections -> `q_f, k_f, v_f` [B, T, H, N, D] (q/k unit-L2 + per-frame 2D RoPE)."""
        H, D, N = self.n_heads, self.head_dim, H_sp * W_sp
        q = F.normalize(F.silu(q_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v.dtype)
        k = F.normalize(F.silu(k_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v.dtype)
        if self.use_2d_rope:
            cos, sin = self._get_rope((1, H_sp, W_sp), q.device, t_offset=0)   # spatial-only: same for every t
            q = apply_3d_rope_pytorch(q.reshape(B * T, N, H, D), cos, sin)
            k = apply_3d_rope_pytorch(k.reshape(B * T, N, H, D), cos, sin)

        def bthnd(x: torch.Tensor) -> torch.Tensor:
            return x.reshape(B, T, N, H, D).permute(0, 1, 3, 2, 4).contiguous()

        return bthnd(q), bthnd(k), bthnd(v)

    def _wy4_slots(self, x_sp: torch.Tensor, k_f: torch.Tensor, v_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, N, _ = k_f.shape
        sal = self.wy4_salience_proj(x_sp).reshape(B, T, N, H, M_SLOTS)
        return _wy4.wy4_form_slots(k_f, v_f, sal)

    def _wy4_prefix_seed(self, k_pre_raw: torch.Tensor, v_pre: torch.Tensor) -> torch.Tensor:
        """[B, R, H, D] raw prefix K / V -> FP32 S0 seed [B, H, D, D] (GDN2 formula, no RoPE on the prefix)."""
        R = int(k_pre_raw.shape[1])
        k_pre = F.normalize(F.silu(k_pre_raw.float()), p=2.0, dim=-1, eps=1e-6)
        kp = k_pre.permute(0, 2, 1, 3)
        vp = v_pre.float().permute(0, 2, 1, 3)
        return torch.matmul(kp.transpose(-1, -2), vp) / float(R)

    def _wy4_epilogue(self, o_mem: torch.Tensor, v_f: torch.Tensor) -> torch.Tensor:
        """o_mem / v_f [..., H, N, D] -> rms_norm_h(o + d_skip v) in o's dtype (same layout)."""
        H = self.n_heads
        skip = self.d_skip.float().view(*([1] * (o_mem.ndim - 3)), H, 1, 1)
        return self._head_rms_norm(o_mem.float() + skip * v_f.float()).to(dtype=o_mem.dtype)

    # ---- clip forward (used by forward() and by the block's fused-QKV dispatch) ---------------------------------
    def _forward_from_qkv(
        self,
        x_flat: torch.Tensor,
        q_flat: torch.Tensor,
        k_flat: torch.Tensor,
        v_flat: torch.Tensor,
        *,
        B: int,
        L: int,
        thw: tuple[int, int, int],
        is_5d: bool,
        n_prefix_tokens: int = 0,
        frame_vis: torch.Tensor | None = None,
        occ_logit: torch.Tensor | None = None,
        occ_logit_mid: torch.Tensor | None = None,
        init_state: torch.Tensor | None = None,
        return_state: bool = False,
        wo_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        T, H_sp, W_sp = int(thw[0]), int(thw[1]), int(thw[2])
        N = H_sp * W_sp
        R = int(n_prefix_tokens)
        H, D = self.n_heads, self.head_dim
        C_in = x_flat.shape[-1]
        if L != R + T * N:
            raise ValueError(f"GDN2WY4Mixer: L={L} != n_prefix_tokens={R} + T*H*W={T * N}")
        eff_occ = occ_logit if occ_logit is not None else occ_logit_mid

        q_all = q_flat.view(B, L, H, D)
        k_all = k_flat.view(B, L, H, D)
        v_all = v_flat.view(B, L, H, D)
        x_sp = x_flat[:, R:] if R > 0 else x_flat

        x_pool = x_sp.reshape(B, T, N, C_in).mean(dim=2)
        alpha, beta, w = self._wy4_gates_for_frames(x_pool, frame_vis, eff_occ, first_is_t0=True)
        q_f, k_f, v_f = self._wy4_tokens(q_all[:, R:], k_all[:, R:], v_all[:, R:], B, T, H_sp, W_sp)
        k_slots, v_slots = self._wy4_slots(x_sp, k_f, v_f)

        S0 = init_state.float() if init_state is not None else None
        if R > 0:
            s_pre = self._wy4_prefix_seed(k_all[:, :R], v_all[:, :R])
            S0 = s_pre if S0 is None else (S0 + s_pre)

        o_mem, S_T = _wy4.gst_v2_wy4_recurrence(q_f, k_slots, v_slots, alpha, beta, w, S0)
        o_sp = self._wy4_epilogue(o_mem, v_f).permute(0, 1, 3, 2, 4).reshape(B, T * N, self.d_attn)

        if R > 0:
            q_pre = F.normalize(F.silu(q_all[:, :R].float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_all.dtype)
            qp = q_pre.permute(0, 2, 1, 3)                                  # [B, H, R, D]
            vp = v_all[:, :R].permute(0, 2, 1, 3)
            o_pre = self._wy4_epilogue(_wy4.readout(qp, S_T), vp).to(dtype=o_sp.dtype)
            o_flat = torch.cat([o_pre.permute(0, 2, 1, 3).reshape(B, R, self.d_attn), o_sp], dim=1)
        else:
            o_flat = o_sp

        out = (wo_fn(o_flat) if wo_fn is not None else self.wo(o_flat)) if self.wo is not None else o_flat
        if is_5d:
            out_dim = self.d_model if self.wo is not None else self.d_attn
            out = out.view(B, T, H_sp, W_sp, out_dim)
        if return_state:
            return out, S_T
        return out

    # ---- param groups (v1's reference gate_up / salience_proj) --------------------------------------------------
    def gdn2_param_group_tags(self, prefix: str = "") -> dict[str, Any]:
        p = f"{prefix}." if prefix else ""
        matrix_params: list[tuple[str, nn.Parameter, nn.Linear]] = []
        for role in ("wq", "wk", "wv", "wo"):
            lin = getattr(self, role)
            if lin is not None:
                matrix_params.append((f"{p}{role}.weight", lin.weight, lin))
        aux_no_wd: list[tuple[str, nn.Parameter]] = [
            (f"{p}o_norm_w", self.o_norm_w),
            (f"{p}d_skip", self.d_skip),
            (f"{p}gate_down.weight", self.gate_down.weight),
            (f"{p}wy4_gate_up.weight", self.wy4_gate_up.weight),
            (f"{p}wy4_gate_up.bias", self.wy4_gate_up.bias),
            (f"{p}wy4_salience_proj.weight", self.wy4_salience_proj.weight),
            (f"{p}vis_proj.bias", self.vis_proj.bias),
        ]
        if self.wy4_salience_proj.bias is not None:
            aux_no_wd.append((f"{p}wy4_salience_proj.bias", self.wy4_salience_proj.bias))
        if self.use_occ_freeze:
            if self.occ_freeze_scale is not None:
                aux_no_wd.append((f"{p}occ_freeze_scale", self.occ_freeze_scale))
            if self.occ_freeze_bias is not None:
                aux_no_wd.append((f"{p}occ_freeze_bias", self.occ_freeze_bias))
        return {"matrix_params": matrix_params, "aux_no_wd": aux_no_wd,
                "aux_decay": [(f"{p}vis_proj.weight", self.vis_proj.weight)]}

    attention_param_group_tags = gdn2_param_group_tags

    def extra_repr(self) -> str:
        return super().extra_repr() + f", gst_v2_wy4_slots={M_SLOTS}"


def is_wy4_mixer(mixer: Any) -> bool:
    return isinstance(getattr(mixer, "_orig_mod", mixer), GDN2WY4Mixer)


# =============================================================================
# 2. Streaming step (exact `stateful_streaming_128m._gdn2_step` contract)
# =============================================================================


def gst_v2_wy4_gdn2_step(
    mixer: GDN2WY4Mixer,
    x_t: torch.Tensor,              # [B, 1, Hp, Wp, C_in] (already norm1'd)
    state: Any,                     # stateful_streaming_128m._GDN2BlockState (S: FP32 [B, H, D, D] or None)
    *,
    step_idx: int,
    occ_logit: torch.Tensor | None = None,
    frame_vis: torch.Tensor | None = None,
    prefix_tokens: torch.Tensor | None = None,  # optional [B, R, C_in], seeds S only at t == 0
) -> torch.Tensor:
    """One O(1) WY4 frame step; assigns `state.S` and returns [B, 1, Hp, Wp, out_dim]."""
    m = getattr(mixer, "_orig_mod", mixer)
    if not isinstance(m, GDN2WY4Mixer):
        raise TypeError(f"gst_v2_wy4_gdn2_step expects a GDN2WY4Mixer, got {type(m).__name__}")
    if m.bidirectional:
        raise ValueError("gst_v2_wy4_gdn2_step requires a causal mixer (bidirectional=False)")
    B, one_t, H_sp, W_sp, C_in = x_t.shape
    if one_t != 1:
        raise ValueError(f"gst_v2_wy4_gdn2_step expects x_t [B, 1, Hp, Wp, C], got {tuple(x_t.shape)}")
    N = H_sp * W_sp
    H, D = m.n_heads, m.head_dim

    x_flat = x_t.reshape(B, N, C_in)
    q_raw = m.wq(x_flat).view(B, N, H, D)
    k_raw = m.wk(x_flat).view(B, N, H, D)
    v_sp = m.wv(x_flat).view(B, N, H, D)

    if step_idx == 0 and prefix_tokens is not None and prefix_tokens.shape[1] > 0:
        R = int(prefix_tokens.shape[1])
        s_pre = m._wy4_prefix_seed(m.wk(prefix_tokens).view(B, R, H, D), m.wv(prefix_tokens).view(B, R, H, D))
        state.S = s_pre if state.S is None else (state.S + s_pre)

    x_pool = x_flat.view(B, 1, N, C_in).mean(dim=2)
    alpha, beta, w = m._wy4_gates_for_frames(
        x_pool,
        frame_vis.reshape(B, 1) if frame_vis is not None else None,
        occ_logit.reshape(B, 1) if (occ_logit is not None and m.use_occ_freeze) else None,
        first_is_t0=(step_idx == 0),
    )
    q_f, k_f, v_f = m._wy4_tokens(q_raw, k_raw, v_sp, B, 1, H_sp, W_sp)
    k_slots, v_slots = m._wy4_slots(x_flat, k_f, v_f)

    S_prev = state.S.float() if state.S is not None else torch.zeros((B, H, D, D), device=x_t.device,
                                                                     dtype=torch.float32)
    needs_grad = torch.is_grad_enabled() and any(
        t.requires_grad for t in (q_f, k_slots, v_slots, alpha, beta, w, S_prev))
    if needs_grad:
        o_mem, S_new = _wy4.gst_v2_wy4_recurrence(q_f, k_slots, v_slots, alpha, beta, w, S_prev)
        o_mem = o_mem[:, 0]
    else:
        S_new = S_prev.clone(memory_format=torch.contiguous_format)   # never mutate a tensor the caller holds
        o_mem = _wy4.gst_v2_wy4_step_1frame(q_f[:, 0], k_slots[:, 0].contiguous(), v_slots[:, 0].contiguous(),
                                            alpha[:, 0].contiguous(), beta[:, 0].contiguous(),
                                            w[:, 0].contiguous(), S_new)
    state.S = S_new                                                   # FP32 [B, H, D, D]

    o_sp = m._wy4_epilogue(o_mem, v_f[:, 0])                          # [B, H, N, D]
    o_flat = o_sp.permute(0, 2, 1, 3).reshape(B, N, m.d_attn)
    out = m.wo(o_flat) if m.wo is not None else o_flat
    out_dim = m.d_model if m.wo is not None else m.d_attn
    return out.view(B, 1, H_sp, W_sp, out_dim)


# =============================================================================
# 3. Convert / unconvert
# =============================================================================


def _iter_gdn2(model: nn.Module) -> list[tuple[str, nn.Module]]:
    return [(n, mod) for n, mod in model.named_modules() if isinstance(mod, FrameChunkGatedDeltaNet2)]


def convert_gdn2_to_wy4_(model: nn.Module, *, seed: int = 0, inherit_v1_alpha: bool = False) -> dict[str, Any]:
    """In-place swap of every `FrameChunkGatedDeltaNet2` (exact class) to `GDN2WY4Mixer`.

    Validation runs for all mixers before any mutation, so a failure leaves the model untouched. Slot salience: slot 0
    copies v1 `salience_proj`, slots 1..3 get v1 + N(0, (2/sqrt(C_in))^2), seeded with `seed + mixer index`.
    `inherit_v1_alpha=True` also copies v1's retention-gate rows (weight and bias) into the WY4 alpha rows."""
    found = _iter_gdn2(model)
    todo: list[tuple[str, nn.Module]] = []
    already: list[str] = []
    for name, mod in found:
        if type(mod) is GDN2WY4Mixer:
            already.append(name)
            continue
        if type(mod) is not FrameChunkGatedDeltaNet2:
            raise ValueError(f"convert_gdn2_to_wy4_: {name} is a {type(mod).__name__} subclass; only the exact "
                             "FrameChunkGatedDeltaNet2 class can be swapped")
        _check_supported(mod, name)
        todo.append((name, mod))
    added = removed = 0
    names: list[str] = []
    for i, (name, mod) in enumerate(todo):
        kept_before = {k: id(p) for k, p in mod.named_parameters()
                       if not k.startswith(_V1_ONLY)}
        rep = GDN2WY4Mixer._wy4_build_(mod, seed=int(seed) + i, inherit_v1_alpha=inherit_v1_alpha,  # type: ignore
                                       keep_stash=True)
        mod.__class__ = GDN2WY4Mixer
        kept_after = {k: id(p) for k, p in mod.named_parameters() if k in kept_before}
        if kept_after != kept_before:
            raise RuntimeError(f"convert_gdn2_to_wy4_: kept parameter objects changed on {name}")
        added += rep["added"]
        removed += rep["removed"]
        names.append(name)
    return {"converted": len(names), "names": names, "already_wy4": already, "params_added": added,
            "params_removed": removed, "n_slots": M_SLOTS, "seed": int(seed),
            "inherit_v1_alpha": bool(inherit_v1_alpha)}


def unconvert_gdn2_from_wy4_(model: nn.Module) -> dict[str, Any]:
    """Reverse `convert_gdn2_to_wy4_`: restores the stashed v1 `gate_up` / `salience_proj` (bit-exact) and the class."""
    names: list[str] = []
    todo = [(n, mod) for n, mod in _iter_gdn2(model) if type(mod) is GDN2WY4Mixer]
    for name, mod in todo:
        if "_wy4_v1_stash" not in mod.__dict__:
            raise ValueError(f"unconvert_gdn2_from_wy4_: {name} was constructed as GDN2WY4Mixer (no v1 stash)")
    for name, mod in todo:
        stash = mod.__dict__.pop("_wy4_v1_stash")
        ref = mod._modules["wy4_gate_up"].weight  # type: ignore[union-attr]
        del mod._modules["wy4_gate_up"]
        del mod._modules["wy4_salience_proj"]
        mod.__class__ = FrameChunkGatedDeltaNet2
        for k in _V1_ONLY:
            sub: nn.Module = stash[k]
            w0 = sub.weight
            if w0.device != ref.device or w0.dtype != ref.dtype:
                sub.to(device=ref.device, dtype=ref.dtype)
            mod._modules[k] = sub
        _reorder_modules(mod, stash["order"])
        names.append(name)
    return {"unconverted": len(names), "names": names}


def verify_wy4_intact(model: nn.Module) -> dict[str, Any]:
    """Raise if a later stack shadowed the WY4 clip path with an instance-level `forward` / `_forward_from_qkv` on a
    converted mixer (e.g. a fused post-QKV patch applied AFTER conversion). `patch_gdn2_gluon_wy(override_foreign=
    False)` (used by `apply_full_sm103_stack`) already skips our subclass, since its class `_forward_from_qkv` is foreign."""
    names = [n for n, mod in _iter_gdn2(model) if type(mod) is GDN2WY4Mixer]
    bad = [n for n, mod in _iter_gdn2(model) if type(mod) is GDN2WY4Mixer
           and any(a in mod.__dict__ for a in ("forward", "_forward_from_qkv"))]
    if bad:
        raise RuntimeError(f"verify_wy4_intact: WY4 clip path shadowed by an instance override on {bad}")
    return {"wy4_mixers": len(names), "names": names, "shadowed": 0}


# =============================================================================
# 4. Streaming dispatcher on `stateful_streaming_128m._gdn2_step` (refcounted, buried-safe)
# =============================================================================

_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"refs": 0, "orig": None, "active": False}
GDN2_WY4_STATS: dict[str, int] = {"wy4": 0, "passthrough": 0}


def _ss() -> Any:
    from gb300_speedup_lab.walnut_h4k4_lab import stateful_streaming_128m as ss
    return ss


def _original_step() -> Callable[..., torch.Tensor]:
    o = _STATE["orig"]
    if o is None:
        o = _ss()._gdn2_step
        if o is _dispatch_gdn2_step:  # pragma: no cover - state cleared while installed
            raise RuntimeError("g16 gdn2 wy4: original _gdn2_step not recorded")
    return o


def _dispatch_gdn2_step(mixer: Any, x_t: torch.Tensor, state: Any, **kw: Any) -> torch.Tensor:
    if _STATE["active"] and is_wy4_mixer(mixer):
        GDN2_WY4_STATS["wy4"] += 1
        return gst_v2_wy4_gdn2_step(mixer, x_t, state, **kw)
    GDN2_WY4_STATS["passthrough"] += 1
    return _original_step()(mixer, x_t, state, **kw)


_dispatch_gdn2_step.__g16_gdn2_wy4_dispatch__ = True  # type: ignore[attr-defined]


def install_gdn2_wy4_stream_dispatch() -> dict[str, Any]:
    ss = _ss()
    with _LOCK:
        if _STATE["refs"] == 0:
            cur = ss._gdn2_step
            if cur is not _dispatch_gdn2_step and (_STATE["orig"] is None or cur is _STATE["orig"]):
                _STATE["orig"] = cur
                ss._gdn2_step = _dispatch_gdn2_step
            # else: buried under a later wrapper that delegates to us -> re-activate in place
            _STATE["active"] = True
        _STATE["refs"] += 1
        return {"refs": _STATE["refs"], "installed": ss._gdn2_step is _dispatch_gdn2_step}


def uninstall_gdn2_wy4_stream_dispatch() -> dict[str, Any]:
    ss = _ss()
    with _LOCK:
        if _STATE["refs"] == 0:
            return {"refs": 0}
        _STATE["refs"] -= 1
        if _STATE["refs"] > 0:
            return {"refs": _STATE["refs"]}
        _STATE["active"] = False
        if ss._gdn2_step is _dispatch_gdn2_step:
            ss._gdn2_step = _STATE["orig"]
            _STATE["orig"] = None
            return {"refs": 0, "restored": 1, "buried": 0}
        return {"refs": 0, "restored": 0, "buried": 1}   # keep `orig`: we stay a valid pass-through


@contextlib.contextmanager
def wy4_stream_dispatch() -> Iterator[dict[str, Any]]:
    rep = install_gdn2_wy4_stream_dispatch()
    try:
        yield rep
    finally:
        uninstall_gdn2_wy4_stream_dispatch()


def dispatch_state() -> dict[str, Any]:
    return {"refs": _STATE["refs"], "active": _STATE["active"], "orig_recorded": _STATE["orig"] is not None,
            "installed": _ss()._gdn2_step is _dispatch_gdn2_step}


__all__ = [
    "GDN2WY4Mixer",
    "GDN2_WY4_STATS",
    "M_SLOTS",
    "SUPPORTED_FLAGS",
    "convert_gdn2_to_wy4_",
    "dispatch_state",
    "gst_v2_wy4_gdn2_step",
    "install_gdn2_wy4_stream_dispatch",
    "is_wy4_mixer",
    "uninstall_gdn2_wy4_stream_dispatch",
    "unconvert_gdn2_from_wy4_",
    "verify_wy4_intact",
    "wy4_stream_dispatch",
]
