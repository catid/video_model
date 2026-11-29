"""Track 2 W2 Wave 2: Pure-Lossless Shared-Pool CUDA Graphs for `DeltaTokV5ActiveModel` (`DeltaTokCUDAGraph`).

Eliminates Grace ARM64 CPU kernel-launch dispatch bubbles across ALL 16 dual-scale trunk modules of
`DeltaTokV5ActiveModel`:
  - `4` `hi_blocks[0..3]` (`d_hi=512`, `32x32` `HyenaND3D`),
  - `8` `lo_blocks[0..7]` (`2x H` on `16x16` `x_lo`, `2x G` + `4x A` on joint `[prefix(8); x_lo + x_act]`),
  - `4` `bridges[0..3]` (`BidirectionalCrossScaleBridge`, `(x_hi, x_lo) -> (x_hi, x_lo)`).

Reuses the verified `#115`/`#138` `TrunkCUDAGraph` systems invariants directly (zero duplicated pool/arena code!):
  1. **Zero Multi-GB VRAM Regression:** Single shared `_SharedIOArena` (`in_hi`, `out_hi`, `dy_hi`,
     `in_x`, `out_or_dx`, `dy_x`, `v0_in_or_out`, `dv0_in_or_out`) + ONE 64-byte-aligned single-block
     `param_grad_arena` (`~0.20 GiB` instead of `16x`!) cloned cleanly out in `backward()` (zero aliasing
     on `grad_accum > 1` or `zero_grad(set_to_none=False)`, and full `DDP` post-accumulate hook firing!).
  2. **Autocast `cache_enabled=False` Capture Safety:** Weight casts execute inside the CUDA graph from
     live `p.data` pointers so `opt.step()` updates take effect immediately on the very next replay.
  3. **Dynamic Active-Token RoPE Inside Static Graphs:** Even though active `32x32` indices `act_idx`
     change every step and per batch item, `(cos_joint, sin_joint)` have static shape
     `[B, T * (N_lo + K_act), head_dim // 2]` and are passed via `nondiff_ins` (copied on replay &
     restored on backward) -> 100% bit-exact dynamic active-token RoPE with 0 recaptures!
  4. **All `#129` Safety Guards & Bounded LRU Stage Cache:**
     - `max_cached_stages=1` cleanly evicts prior stage graphs across `256^2 -> 384^2 -> 512^2` ProgRes
       and Step-90% `MXFP8 -> BF16` cooldown (`0` Dynamo recompiles!).
     - Automatic eager fallback when `grad_checkpoint=True` AND any `hi_block`/`lo_block` has `drop_path > 0`
       (zero Philox RNG forward/recompute mismatch!).
     - O(1) `_is_force_eager_stance()` guard guarantees `eval_eager_guard()` ALWAYS runs eager with
       `0` stage evictions and `0` captures even when `model.training == True`!
     - Automatic eager fallback in `eval()`, `torch.no_grad()`, CPU, or when disabled at runtime.
"""

from __future__ import annotations

import types
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.compile_stem.trunk_cudagraph import (
    TrunkCUDAGraphManager,
    _block_precision_sig,
    _is_force_eager_stance,
    _unwrap_model,
)

from gb300_frontier_archs.deltatok_v5_active.model import (
    DeltaTokV5ActiveModel,
    _build_joint_block_causal_mask,
    _get_p0k3_shared_qkv_fn,
    _joint_fa3d_post_qkv,
    _joint_gdn2_post_qkv,
)
from gb300_frontier_archs.deltatok_v5_active.saliency_active import (
    assemble_joint_frame_rope,
    build_aligned_multiscale_rope_cos_sin,
    gather_active_tokens,
    scatter_active_to_hi,
)
from second_opt.vos.models import _drop_path


# =============================================================================
# 1. Single-Module Callables for `hi_blocks`, `lo_blocks`, & `bridges`
# =============================================================================


def _make_deltatok_5d_h_block_fn(
    blk: nn.Module,
    *,
    has_pm: bool,
) -> Callable[[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]], tuple[torch.Tensor, ...]]:
    """Executable single-block fn for 5D `'H'` blocks (`hi_blocks[0..3]` & `lo_blocks[0, 4]`)."""
    def _fn(
        diff_ins: tuple[torch.Tensor, ...], nondiff_ins: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        x_in = diff_ins[0]
        pm_in = nondiff_ins[0] if has_pm else None
        out = blk(x_in, prompt_mask=pm_in)
        return (out,)

    return _fn


def _make_deltatok_joint_ga_block_fn(
    blk: nn.Module,
    *,
    T: int,
    N_frame: int,
    R: int,
    has_rope: bool,
    need_v0: bool,
    has_v0: bool,
    causal_mask: torch.Tensor | None,
) -> Callable[[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]], tuple[torch.Tensor, ...]]:
    """Executable single-block fn for joint `[prefix(R); T*(N_lo + K_act)]` `'G'`/`'A'` `lo_blocks`."""
    orig_blk = getattr(blk, "_orig_mod", blk)
    dp = float(getattr(orig_blk, "drop_path", 0.0))
    p0k3_qkv_fn = _get_p0k3_shared_qkv_fn()

    def _fn(
        diff_ins: tuple[torch.Tensor, ...], nondiff_ins: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        xc = diff_ins[0]
        v0_in = diff_ins[1] if has_v0 else None
        cos_joint = nondiff_ins[0] if has_rope else None
        sin_joint = nondiff_ins[1] if has_rope else None
        B, L_joint, _C = xc.shape

        can_p0k3 = (
            p0k3_qkv_fn is not None
            and hasattr(orig_blk, "_can_use_fused_qkv")
            and callable(orig_blk._can_use_fused_qkv)
            and orig_blk._can_use_fused_qkv(xc, B * L_joint)
        )
        if can_p0k3:
            h_cat, q_f, k_f, v_f = p0k3_qkv_fn(
                xc,
                orig_blk.norm1.weight,     # type: ignore[union-attr]
                orig_blk.mixer.wq.weight,  # type: ignore[union-attr]
                orig_blk.mixer.wk.weight,  # type: ignore[union-attr]
                orig_blk.mixer.wv.weight,  # type: ignore[union-attr]
                eps=orig_blk.norm1.eps,    # type: ignore[union-attr]
                return_y=(orig_blk.kind == "G"),
            )
        else:
            h_cat = orig_blk.norm1(xc)  # type: ignore[operator]
            q_f = orig_blk.mixer.wq(h_cat)  # type: ignore[union-attr]
            k_f = orig_blk.mixer.wk(h_cat)  # type: ignore[union-attr]
            v_f = orig_blk.mixer.wv(h_cat)  # type: ignore[union-attr]

        kv_out: tuple[torch.Tensor, torch.Tensor] | None = None
        if orig_blk.kind == "G":
            assert h_cat is not None
            mix_raw = _joint_gdn2_post_qkv(
                orig_blk.mixer,  # type: ignore[arg-type]
                h_cat,
                q_f,
                k_f,
                v_f,
                B=B,
                T=T,
                N_frame=N_frame,
                R=R,
                cos_joint=cos_joint,
                sin_joint=sin_joint,
            )
        else:
            use_vr = bool(getattr(orig_blk, "use_value_resid", False))
            mix_raw, kv_out = _joint_fa3d_post_qkv(
                orig_blk.mixer,  # type: ignore[arg-type]
                q_f,
                k_f,
                v_f,
                B=B,
                L_joint=L_joint,
                R=R,
                cos_joint=cos_joint,
                sin_joint=sin_joint,
                attn_mask=causal_mask,
                v0_resid=v0_in if use_vr else None,
                v_resid_lambda=getattr(orig_blk, "v_resid_logit", None) if use_vr else None,
                return_kv=need_v0,
            )

        mix_cat = _drop_path(mix_raw, dp, orig_blk.training)
        run_norm2_mlp = getattr(orig_blk, "_run_norm2_mlp", None)
        if callable(run_norm2_mlp):
            out_cat = run_norm2_mlp(xc, mix_cat)
        else:
            x_sum, h2 = orig_blk.norm2.add_norm(xc, mix_cat)  # type: ignore[operator]
            out_cat = x_sum + _drop_path(orig_blk.mlp(h2), dp, orig_blk.training)  # type: ignore[operator]
        if need_v0 and kv_out is not None:
            return (out_cat, kv_out[1])
        return (out_cat,)

    return _fn


def _make_deltatok_bridge_fn(
    bridge: nn.Module,
) -> Callable[[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]], tuple[torch.Tensor, ...]]:
    """Executable single-module fn for `BidirectionalCrossScaleBridge`: `(x_hi, x_lo) -> (x_hi, x_lo)`."""
    def _fn(
        diff_ins: tuple[torch.Tensor, ...], _nondiff_ins: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        x_hi_out, x_lo_out = bridge(diff_ins[0], diff_ins[1])
        return (x_hi_out, x_lo_out)

    return _fn


def _bridge_precision_sig(bridge: nn.Module) -> tuple[bool, bool]:
    raw = getattr(bridge, "_orig_mod", bridge)
    return (
        bool(getattr(getattr(raw, "w_bu", None), "fp8_enabled", True)),
        bool(getattr(getattr(raw, "w_td", None), "fp8_enabled", True)),
    )


def _max_module_param_grad_bytes(modules: list[nn.Module]) -> int:
    max_b = 0
    for mod in modules:
        tot = 0
        for p in mod.parameters():
            if p.requires_grad:
                nb = p.numel() * p.element_size()
                tot += ((nb + 63) // 64) * 64
        if tot > max_b:
            max_b = tot
    return max_b


# =============================================================================
# 2. `DeltaTokV5ActiveModel.forward` with Shared-Pool Dual-Scale CUDA Graphs
# =============================================================================


def _deltatok_cg_forward(
    self: DeltaTokV5ActiveModel,
    frames_rgb: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    return_aux: bool = False,
) -> dict[str, Any]:
    """`DeltaTokV5ActiveModel.forward` executing `hi_blocks`, `lo_blocks`, & `bridges` via CUDA Graphs."""
    mgr: TrunkCUDAGraphManager = self._deltatok_cg_mgr  # type: ignore[attr-defined]
    use_ckpt = bool(self.config.grad_checkpoint and self.training)
    use_ckpt_guard = use_ckpt and any(
        float(getattr(getattr(b, "_orig_mod", b), "drop_path", 0.0)) > 0.0
        for b in (*self.hi_blocks, *self.lo_blocks)
    )
    use_cg = bool(
        mgr.enabled
        and self.training
        and torch.is_grad_enabled()
        and frames_rgb.is_cuda
        and not use_ckpt_guard
        and not _is_force_eager_stance()
    )
    if not use_cg:
        orig_fwd = self._orig_forward_before_deltatok_cg  # type: ignore[attr-defined]
        return orig_fwd(frames_rgb, prompt_mask, return_aux=return_aux)

    B, T = int(frames_rgb.shape[0]), int(frames_rgb.shape[1])
    H, W = int(frames_rgb.shape[-2]), int(frames_rgb.shape[-1])

    # 1. High-res stem + patch embed + dual correspondence (compiled via regional_compile)
    f_s2, f_s4 = self.stem(frames_rgb, prompt_mask)
    x_hi = self.patch_embed_hi(frames_rgb, prompt_mask)
    Hp, Wp, Ch = int(x_hi.shape[2]), int(x_hi.shape[3]), int(x_hi.shape[4])

    phi_map = self.corr_enc(f_s4)
    if phi_map.shape[-2:] != (Hp, Wp):
        phi_map = F.interpolate(phi_map, size=(Hp, Wp), mode="bilinear", align_corners=False)
    phi_in = phi_map.view(B, T, -1, Hp, Wp).permute(0, 1, 3, 4, 2).contiguous()
    phi_in_n = F.normalize(phi_in.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=phi_in.dtype)

    cv_in = self.anchor_cv_in(
        phi_in_n, prompt_mask, compute_f_warp=True, pre_normalized=True, return_corr_aux=return_aux
    )
    e_adj_in, adj_aux_in = self.adj_corr_in(phi_in_n, pre_normalized=True)
    corr_cat = torch.cat([cv_in["dense"], e_adj_in, adj_aux_in], dim=-1)
    x_hi = x_hi + torch.tanh(self.gamma_in.float()).to(dtype=x_hi.dtype) * self.corr_to_hi(
        self.corr_in_norm(corr_cat)
    )

    corr_aux_list: list[dict[str, Any]] = []
    if return_aux and "corr_aux" in cv_in:
        corr_aux_list.append(cv_in["corr_aux"])
    u_flow_s16: torch.Tensor = cv_in["u_flow"]
    occ_stats_in: torch.Tensor = cv_in["occ_stats"]
    occ_stats_mid: torch.Tensor | None = None
    mid_mask_logits: torch.Tensor | None = None

    # 2. Temporal delta + coarse s32 grid build
    x_prev = torch.cat([torch.zeros_like(x_hi[:, :1]), x_hi[:, :-1]], dim=1)
    dx = torch.sigmoid(self.delta_gate_logit.float()).to(dtype=x_hi.dtype) * (x_hi - x_prev)
    pair = torch.cat([dx, x_hi], dim=-1).permute(0, 1, 4, 2, 3).reshape(B * T, 2 * Ch, Hp, Wp)
    lo_map = self.delta_merge_pw(self.delta_merge_dw(pair))
    Hl, Wl = int(lo_map.shape[-2]), int(lo_map.shape[-1])
    N_lo = Hl * Wl
    x_lo = self.delta_merge_norm(lo_map.view(B, T, -1, Hl, Wl).permute(0, 1, 3, 4, 2).contiguous())
    C_lo = int(x_lo.shape[-1])

    z_pos = self.z_grid_pos.to(dtype=x_lo.dtype)
    if z_pos.shape[2] != Hl or z_pos.shape[3] != Wl:
        z_pos = (
            F.interpolate(z_pos[0].permute(0, 3, 1, 2), size=(Hl, Wl), mode="bilinear", align_corners=False)
            .permute(0, 2, 3, 1)
            .unsqueeze(0)
        )
    x_lo = x_lo + z_pos
    lo_t0 = x_lo[:, :1] + self.anchor_frame_emb.to(dtype=x_lo.dtype)
    x_lo = (
        torch.cat([lo_t0, x_lo[:, 1:] + self.prop_frame_emb.to(dtype=x_lo.dtype)], dim=1)
        if T > 1
        else lo_t0
    )

    # 3. Hard-BG-Aware Active 32x32 Token Selection + Lift to d_lo=2048
    sel = self.saliency_selector(x_hi, x_prev, cv_in, adj_aux_in, prompt_mask)
    sal_logits: torch.Tensor = sel["sal_logits"]
    act_idx: torch.Tensor = sel["act_idx"]
    act_gate: torch.Tensor = sel["act_gate"]
    sal_p_warp_max: torch.Tensor = sel["p_warp_max"]
    K_act = int(act_idx.shape[2])
    N_frame = N_lo + K_act

    x_hi_act = gather_active_tokens(x_hi, act_idx)
    x_act_raw = self.act_proj(self.act_norm(x_hi_act))
    x_act = x_act_raw * act_gate.to(dtype=x_act_raw.dtype) + self.act_type_emb.to(dtype=x_act_raw.dtype)
    act_t0 = x_act[:, :1] + self.anchor_frame_emb.view(1, 1, 1, C_lo).to(dtype=x_act.dtype)
    x_act = (
        torch.cat(
            [act_t0, x_act[:, 1:] + self.prop_frame_emb.view(1, 1, 1, C_lo).to(dtype=x_act.dtype)],
            dim=1,
        )
        if T > 1
        else act_t0
    )

    # 4. Prefix tokens (n_prefix = 8)
    prefix_parts: list[torch.Tensor] = []
    if self.anchor_tok is not None:
        f_s4_t0 = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])[:, 0]
        prefix_parts.append(self.anchor_tok.encode(f_s4_t0, prompt_mask).to(dtype=x_lo.dtype))
    if self.registers is not None:
        prefix_parts.append(self.registers.expand(B, -1, -1).to(dtype=x_lo.dtype))
    prefix: torch.Tensor | None = torch.cat(prefix_parts, dim=1) if prefix_parts else None
    R = int(prefix.shape[1]) if prefix is not None else 0

    # 5. Dynamic active-token sub-pixel 2D RoPE (static shape [B, T*N_frame, D//2] -> passed via nondiff_ins!)
    need_joint_rope = any(
        getattr(getattr(getattr(b, "_orig_mod", b), "mixer", None), "use_3d_rope", False)
        or getattr(getattr(getattr(b, "_orig_mod", b), "mixer", None), "use_2d_rope", False)
        for b in self.lo_blocks
    )
    if need_joint_rope:
        rope_theta = float(getattr(self.config, "rope_theta", 10000.0))
        for b in self.lo_blocks:
            mx = getattr(getattr(b, "_orig_mod", b), "mixer", None)
            if hasattr(mx, "rope_theta"):
                rope_theta = float(mx.rope_theta)
                break
        ref_hw = self._rope_ref_lo_hw if bool(self.config.fov_norm_rope) else None
        cos_lo, sin_lo, cos_hi, sin_hi = build_aligned_multiscale_rope_cos_sin(
            hl=Hl,
            wl=Wl,
            hp=Hp,
            wp=Wp,
            head_dim=int(self.config.head_dim),
            ref_hw=ref_hw,
            rope_theta=rope_theta,
            rope_mode=str(self.config.rope_mode),
            device=x_lo.device,
        )
        cos_joint, sin_joint = assemble_joint_frame_rope(cos_lo, sin_lo, cos_hi, sin_hi, act_idx)
    else:
        cos_joint = sin_joint = None

    L_joint = R + T * N_frame
    self._last_active_info = {
        "Hp": Hp,
        "Wp": Wp,
        "Hl": Hl,
        "Wl": Wl,
        "N_lo": N_lo,
        "K_act": K_act,
        "N_frame": N_frame,
        "R": R,
        "L_joint": L_joint,
        "M_joint": B * L_joint,
        "act_idx": act_idx.detach(),
    }

    # 6. Acquire/evict bounded LRU stage CUDA Graph bundle for current `(shape, precision, autocast, ckpt)`
    autocast_enabled = bool(torch.is_autocast_enabled("cuda"))
    autocast_dtype = torch.get_autocast_dtype("cuda") if autocast_enabled else x_lo.dtype
    hi_sigs = tuple(_block_precision_sig(b) for b in self.hi_blocks)
    lo_sigs = tuple(_block_precision_sig(b) for b in self.lo_blocks)
    br_sigs = tuple(_bridge_precision_sig(b) for b in self.bridges)
    stage_key = (
        B,
        T,
        Hp,
        Wp,
        Hl,
        Wl,
        K_act,
        Ch,
        C_lo,
        R,
        autocast_enabled,
        autocast_dtype,
        use_ckpt,
        hi_sigs,
        lo_sigs,
        br_sigs,
    )
    max_x_numel = max(x_hi.numel(), x_lo.numel(), B * L_joint * C_lo)
    max_pg_bytes = int(self._deltatok_cg_max_pg_bytes)  # type: ignore[attr-defined]
    bundle = mgr.get_or_create_stage(
        stage_key,
        x_lo.device,
        max_x_numel=max_x_numel,
        max_param_grad_bytes=max_pg_bytes,
    )

    graph_hi = bool(self._deltatok_cg_graph_hi)  # type: ignore[attr-defined]
    graph_lo = bool(self._deltatok_cg_graph_lo)  # type: ignore[attr-defined]
    graph_br = bool(self._deltatok_cg_graph_br)  # type: ignore[attr-defined]
    need_pm = str(getattr(self.config, "film_mode", "none")) != "none"
    any_causal_a = any(
        getattr(getattr(b, "_orig_mod", b), "kind", "H") == "A"
        and bool(getattr(getattr(b, "_orig_mod", b), "causal_temporal", False))
        for b in self.lo_blocks
    )
    causal_mask: torch.Tensor | None = None
    if any_causal_a and T > 1:
        # Store inside stage bundle's persistent arena so pointer stays valid across all graph replays!
        cm_tmp = _build_joint_block_causal_mask(T, N_frame, R, x_lo.device)
        causal_mask = bundle.arena.get_nondiff("causal_mask", tuple(cm_tmp.shape), cm_tmp.dtype)
        with torch.no_grad():
            causal_mask.copy_(cm_tmp)

    # 7. Dual-scale 4-stage trunk (`hi_blocks[s]` + `lo_blocks[2s..2s+1]` + `bridges[s]`) via CUDA Graphs!
    hi_taps: list[torch.Tensor] = []
    lo_taps: list[torch.Tensor] = []
    v0: torch.Tensor | None = None

    for s in range(self.n_stages):
        h_blk = self.hi_blocks[s]
        if graph_hi and mgr.should_graph_block("H", is_sprint_sparse=False):
            h_fn = _make_deltatok_5d_h_block_fn(h_blk, has_pm=need_pm)
            (x_hi,) = mgr.run_or_capture(
                bundle,
                ("hi", s),
                blk_idx=s,
                mode_tag="hi_h",
                blk=h_blk,
                blk_fn=h_fn,
                diff_ins=(x_hi,),
                diff_in_roles=("in_hi",),
                nondiff_ins=(prompt_mask,) if need_pm else (),
                nondiff_tags=("pm",) if need_pm else (),
                out_roles=("out_hi",),
                dy_roles=("dy_hi",),
                dx_roles=("out_hi",),
                use_ckpt=use_ckpt,
                autocast_enabled=autocast_enabled,
                autocast_dtype=autocast_dtype,
            )
        else:
            x_hi = h_blk(x_hi, prompt_mask=prompt_mask)

        lo_start = s * self.lo_per_stage
        x_joint: torch.Tensor | None = None
        for bi in range(lo_start, lo_start + self.lo_per_stage):
            l_blk = self.lo_blocks[bi]
            orig_l = getattr(l_blk, "_orig_mod", l_blk)
            blk_kind = getattr(orig_l, "kind", "H")
            need_v0 = self.use_value_resid and (bi == self.first_lo_a_idx)

            if blk_kind == "H":
                if x_joint is not None:
                    prefix, x_lo, x_act = self._unpack_joint(
                        x_joint, R=R, B=B, T=T, Hl=Hl, Wl=Wl, K_act=K_act, C=C_lo
                    )
                    x_joint = None
                if graph_lo and mgr.should_graph_block("H", is_sprint_sparse=False):
                    l_fn = _make_deltatok_5d_h_block_fn(l_blk, has_pm=need_pm)
                    (x_lo,) = mgr.run_or_capture(
                        bundle,
                        ("lo_h", bi),
                        blk_idx=100 + bi,
                        mode_tag="lo_h",
                        blk=l_blk,
                        blk_fn=l_fn,
                        diff_ins=(x_lo,),
                        diff_in_roles=("in_x",),
                        nondiff_ins=(prompt_mask,) if need_pm else (),
                        nondiff_tags=("pm",) if need_pm else (),
                        out_roles=("out_or_dx",),
                        dy_roles=("dy_x",),
                        dx_roles=("out_or_dx",),
                        use_ckpt=use_ckpt,
                        autocast_enabled=autocast_enabled,
                        autocast_dtype=autocast_dtype,
                    )
                else:
                    x_lo = l_blk(x_lo, prompt_mask=prompt_mask)
            else:
                if x_joint is None:
                    x_joint = self._pack_joint(prefix, x_lo, x_act)
                has_v0 = bool(
                    blk_kind == "A"
                    and getattr(orig_l, "use_value_resid", False)
                    and (v0 is not None)
                    and (not need_v0)
                )
                has_rope = bool(cos_joint is not None and sin_joint is not None)
                c_m = causal_mask if (blk_kind == "A" and bool(getattr(orig_l, "causal_temporal", False))) else None
                ga_fn = _make_deltatok_joint_ga_block_fn(
                    l_blk,
                    T=T,
                    N_frame=N_frame,
                    R=R,
                    has_rope=has_rope,
                    need_v0=need_v0,
                    has_v0=has_v0,
                    causal_mask=c_m,
                )
                if graph_lo and mgr.should_graph_block(blk_kind, is_sprint_sparse=False):
                    diff_ins = (x_joint, v0) if (has_v0 and v0 is not None) else (x_joint,)
                    diff_in_roles = ("in_x", "v0_in_or_out") if has_v0 else ("in_x",)
                    nondiff_ins = (cos_joint, sin_joint) if (has_rope and cos_joint is not None and sin_joint is not None) else ()
                    nondiff_tags = ("cos_joint", "sin_joint") if has_rope else ()
                    out_roles = ("out_or_dx", "v0_in_or_out") if need_v0 else ("out_or_dx",)
                    dy_roles = ("dy_x", "dv0_in_or_out") if need_v0 else ("dy_x",)
                    dx_roles = ("out_or_dx", "dv0_in_or_out") if has_v0 else ("out_or_dx",)
                    outs = mgr.run_or_capture(
                        bundle,
                        ("lo_ga", bi, need_v0, has_v0),
                        blk_idx=100 + bi,
                        mode_tag=f"lo_{blk_kind.lower()}",
                        blk=l_blk,
                        blk_fn=ga_fn,
                        diff_ins=diff_ins,
                        diff_in_roles=diff_in_roles,
                        nondiff_ins=nondiff_ins,
                        nondiff_tags=nondiff_tags,
                        out_roles=out_roles,
                        dy_roles=dy_roles,
                        dx_roles=dx_roles,
                        use_ckpt=use_ckpt,
                        autocast_enabled=autocast_enabled,
                        autocast_dtype=autocast_dtype,
                    )
                    x_joint = outs[0]
                    if need_v0 and len(outs) > 1:
                        v0 = outs[1]
                else:
                    diff_ins = (x_joint, v0) if (has_v0 and v0 is not None) else (x_joint,)
                    nondiff_ins = (cos_joint, sin_joint) if (has_rope and cos_joint is not None and sin_joint is not None) else ()
                    outs = ga_fn(diff_ins, nondiff_ins)
                    x_joint = outs[0]
                    if need_v0 and len(outs) > 1:
                        v0 = outs[1]

        if x_joint is not None:
            prefix, x_lo, x_act = self._unpack_joint(
                x_joint, R=R, B=B, T=T, Hl=Hl, Wl=Wl, K_act=K_act, C=C_lo
            )
            x_joint = None

        br = self.bridges[s]
        if graph_br:
            br_fn = _make_deltatok_bridge_fn(br)
            x_hi, x_lo = mgr.run_or_capture(
                bundle,
                ("bridge", s),
                blk_idx=200 + s,
                mode_tag="bridge",
                blk=br,
                blk_fn=br_fn,
                diff_ins=(x_hi, x_lo),
                diff_in_roles=("in_hi", "in_x"),
                nondiff_ins=(),
                nondiff_tags=(),
                out_roles=("out_hi", "out_or_dx"),
                dy_roles=("dy_hi", "dy_x"),
                dx_roles=("out_hi", "out_or_dx"),
                use_ckpt=use_ckpt,
                autocast_enabled=autocast_enabled,
                autocast_dtype=autocast_dtype,
            )
        else:
            x_hi, x_lo = br(x_hi, x_lo)

        if self.mid_corr_block is not None and s == self.mid_stage_idx:
            mid_out = self.mid_corr_block(
                x_hi, prompt_mask, occ_stats_in=occ_stats_in, return_corr_aux=return_aux
            )
            delta_mid_hi = mid_out["delta_x"]
            x_hi = x_hi + delta_mid_hi
            if self.mid_act_gate is not None:
                delta_mid_act = gather_active_tokens(delta_mid_hi, act_idx)
                x_act = x_act + torch.tanh(self.mid_act_gate.float()).to(
                    dtype=x_act.dtype
                ) * self.act_proj(self.act_norm(delta_mid_act))
            u_flow_s16 = mid_out["u_flow"]
            occ_stats_mid = mid_out["occ_stats"]
            mid_mask_logits = mid_out["mid_mask_logits"]
            if return_aux and mid_out["corr_aux"] is not None:
                corr_aux_list.append(mid_out["corr_aux"])

        is_last = s == self.n_stages - 1
        if is_last:
            x_hi = scatter_active_to_hi(
                x_hi,
                x_act,
                act_idx,
                self.scatter_norm,
                self.scatter_proj,
                self.scatter_gate,
            )

        hi_taps.append(self.norm_f_hi(x_hi) if is_last else x_hi)
        lo_taps.append(self.norm_f_lo(x_lo) if is_last else x_lo)

    # 8. High-res `DeltaGridV2Decoder` + optional ROI / PointRend refinement (compiled via regional_compile)
    occ_stats = (
        torch.cat([occ_stats_in, occ_stats_mid], dim=-1)
        if occ_stats_mid is not None
        else occ_stats_in
    )
    need_feats = (self.roi_refiner is not None) or (self.pointrend_head is not None)
    out = self.decoder(
        hi_taps,
        lo_taps,
        f_s2,
        f_s4,
        (H, W),
        prompt_mask=prompt_mask,
        return_aux=return_aux,
        frames_rgb=frames_rgb,
        u_flow_s16=u_flow_s16,
        occ_stats=occ_stats,
        aux0_override=mid_mask_logits,
        return_feats=need_feats,
    )
    if need_feats:
        dec_f2 = out.pop("_f2")
        dec_f4 = out.pop("_f4")
        sobel_mag = out.pop("_sobel_mag", None)
        if self.roi_refiner is not None:
            out["mask_logits"] = self.roi_refiner(
                out["mask_logits"], dec_f2, dec_f4, out["occ_logits"], prompt_mask
            )
        if self.pointrend_head is not None:
            pr_out = self.pointrend_head(
                out["mask_logits"],
                dec_f2,
                dec_f4,
                frames_rgb,
                sobel_mag=sobel_mag,
                occ_logits=out["occ_logits"],
            )
            out["mask_logits"] = pr_out["mask_logits"]
            if "point_logits" in pr_out:
                out["point_logits"] = pr_out["point_logits"]
                out["point_coords"] = pr_out["point_coords"]
                if "point_valid" in pr_out:
                    out["point_valid"] = pr_out["point_valid"]

    if return_aux:
        if corr_aux_list:
            out["corr_aux"] = corr_aux_list
        out["sal_logits"] = sal_logits
        out["sal_p_warp_max"] = sal_p_warp_max
    return out


# =============================================================================
# 3. Public Patcher & Runtime Control API
# =============================================================================


def patch_deltatok_cudagraph(
    model: nn.Module,
    *,
    num_warmup_iters: int = 2,
    max_cached_stages: int = 1,
    graph_hi_blocks: bool = True,
    graph_lo_blocks: bool = True,
    graph_bridges: bool = True,
    enabled: bool = True,
) -> dict[str, Any]:
    """Patch `DeltaTokV5ActiveModel` with pure-lossless shared-pool CUDA Graphs (`hi_blocks`, `lo_blocks`, `bridges`).

    Call AFTER FP8 / P0-K2 / P0-K3 / `hyena_wave3` kernel patches — works cleanly before or after
    `apply_regional_compile` and `DDP`!
    """
    raw = _unwrap_model(model)
    if not isinstance(raw, DeltaTokV5ActiveModel):
        raise TypeError(f"patch_deltatok_cudagraph expects DeltaTokV5ActiveModel, got {type(raw).__name__}")

    all_mods: list[nn.Module] = [*raw.hi_blocks, *raw.lo_blocks, *raw.bridges]
    max_pg_bytes = _max_module_param_grad_bytes(all_mods)

    if getattr(raw, "_deltatok_cg_patched", False):
        mgr: TrunkCUDAGraphManager = raw._deltatok_cg_mgr  # type: ignore[attr-defined]
        mgr.num_warmup_iters = max(1, int(num_warmup_iters))
        mgr.max_cached_stages = max(1, int(max_cached_stages))
        mgr.enabled = bool(enabled)
        raw._deltatok_cg_graph_hi = bool(graph_hi_blocks)  # type: ignore[attr-defined]
        raw._deltatok_cg_graph_lo = bool(graph_lo_blocks)  # type: ignore[attr-defined]
        raw._deltatok_cg_graph_br = bool(graph_bridges)  # type: ignore[attr-defined]
        raw._deltatok_cg_max_pg_bytes = max_pg_bytes  # type: ignore[attr-defined]
        return {
            "patched": True,
            "already_patched": True,
            "n_hi_blocks": len(raw.hi_blocks),
            "n_lo_blocks": len(raw.lo_blocks),
            "n_bridges": len(raw.bridges),
            "enabled": mgr.enabled,
            "max_cached_stages": mgr.max_cached_stages,
        }

    mgr = TrunkCUDAGraphManager(
        num_warmup_iters=num_warmup_iters,
        max_cached_stages=max_cached_stages,
        graph_h_blocks=True,
        graph_g_blocks=True,
        graph_a_blocks=True,
        graph_sprint_blocks=True,
        enabled=enabled,
    )
    raw._orig_forward_before_deltatok_cg = raw.forward  # type: ignore[attr-defined]
    raw._deltatok_cg_mgr = mgr  # type: ignore[attr-defined]
    raw._deltatok_cg_graph_hi = bool(graph_hi_blocks)  # type: ignore[attr-defined]
    raw._deltatok_cg_graph_lo = bool(graph_lo_blocks)  # type: ignore[attr-defined]
    raw._deltatok_cg_graph_br = bool(graph_bridges)  # type: ignore[attr-defined]
    raw._deltatok_cg_max_pg_bytes = max_pg_bytes  # type: ignore[attr-defined]
    raw._deltatok_cg_patched = True  # type: ignore[attr-defined]
    raw.forward = types.MethodType(_deltatok_cg_forward, raw)  # type: ignore[method-assign]

    return {
        "patched": True,
        "already_patched": False,
        "n_hi_blocks": len(raw.hi_blocks),
        "n_lo_blocks": len(raw.lo_blocks),
        "n_bridges": len(raw.bridges),
        "enabled": mgr.enabled,
        "max_cached_stages": mgr.max_cached_stages,
        "max_param_grad_mib": round(max_pg_bytes / (1024**2), 2),
    }


def set_deltatok_cudagraph_enabled(model: nn.Module, enabled: bool) -> bool:
    raw = _unwrap_model(model)
    mgr = getattr(raw, "_deltatok_cg_mgr", None)
    if not isinstance(mgr, TrunkCUDAGraphManager):
        return False
    prev = bool(mgr.enabled)
    mgr.enabled = bool(enabled)
    return prev


def is_deltatok_cudagraph_enabled(model: nn.Module) -> bool:
    raw = _unwrap_model(model)
    mgr = getattr(raw, "_deltatok_cg_mgr", None)
    return bool(isinstance(mgr, TrunkCUDAGraphManager) and mgr.enabled)


def clear_deltatok_graphs(model: nn.Module) -> int:
    raw = _unwrap_model(model)
    mgr = getattr(raw, "_deltatok_cg_mgr", None)
    if not isinstance(mgr, TrunkCUDAGraphManager):
        return 0
    return mgr.clear()


def get_deltatok_cudagraph_stats(model: nn.Module) -> dict[str, Any]:
    raw = _unwrap_model(model)
    mgr = getattr(raw, "_deltatok_cg_mgr", None)
    if not isinstance(mgr, TrunkCUDAGraphManager):
        return {"enabled": False, "active_stages": 0, "active_block_graphs": 0}
    return mgr.stats()


__all__ = [
    "clear_deltatok_graphs",
    "get_deltatok_cudagraph_stats",
    "is_deltatok_cudagraph_enabled",
    "patch_deltatok_cudagraph",
    "set_deltatok_cudagraph_enabled",
]
