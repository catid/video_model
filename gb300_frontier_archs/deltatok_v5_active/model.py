"""`DeltaTok-v5-Active` (`deltatok_v5_active_2048_l8`) — Active High-Res Sparse+Coarse Dual-Scale VOS Trunk.

Extends `CorrDeltaGridV4` (`second_opt.vos.models`) with zero modifications to `b300_400m_scratch/`:
  - Dual-scale trunk: `8L` `d_lo=2048` (`d_ff=7040`, `H-G-A-A x 2`) + `4L` `d_hi=512` (`d_ff_hi=1024`)
    + `4` `BidirectionalCrossScaleBridge`s + `n_prefix=8` (`4` PromptAnchors + `4` Registers).
  - Exact `~397.3M` total params (`[385M..415M]`), `80` Tier-1 matrices (`96.07% >= 95%`),
    exact **`1.000000x` 8-GPU ZeRO-1 sharding parity**, and exact **`48` MXFP8 / `32` BF16**
    with `--fp8-min-features 1024`.
  - Fixed-budget `K_act = (Hp * Wp) // 8` (`128` @ `512^2`, `72` @ `384^2`, `32` @ `256^2`)
    Hard-BG-Aware `32x32` active token selection (`100%` 1-pixel `t=0` prompt protection +
    `K_bg = min(32, K_act // 4)` hard-BG distractors) concatenated frame-interleaved with the
    coarse `s32` grid `[prefix(8); frame_t = (x_lo_t [N_lo], x_act_t [K_act])]`:
      * Guarantees exact `M % 32 == 0` MXFP8 alignment at `256^2`, `384^2`, and `512^2` (`T=8` & `T=16`)!
      * `H`-layers (`lo_blocks[0, 4]`) run exact regular-grid 2D+1D `HyenaND3D` on `x_lo_grid`
        with full `P0-K2`/`P0-K3`/`corr_hyena_fast` stacking.
      * `G`-layers (`lo_blocks[1, 5]`) run single-pass joint `FrameChunkGatedDeltaNet2` over
        `[prefix(8); x_lo_grid + x_act]` (`N_frame = N_lo + K_act` constant across all `T` frames!)
        with full `P0-K2`/`P0-K3` + fused Triton batched-RoPE QKV prep + `triton_gdn2_state_scan`!
      * `A`-layers (`lo_blocks[2, 3, 6, 7]`) run joint 3D `FlashAttention3D` over `[prefix(8);
        x_lo_grid + x_act]` with exact sub-pixel `fov_norm` 2D RoPE alignment, token-aligned
        `v0_resid`, built-in flat concat across consecutive `A,A` pairs, and full `P0-K2`/`P0-K3`!
      * Zero-init residual scatter-write bridge (`scatter_gate = 0.0` at step 0) writes refined
        `d_lo=2048` active tokens back into `32x32` `x_hi` before `norm_f_hi` and `DeltaGridV2Decoder`.
  - `100%` from-scratch (zero SAM 2.1, zero DINOv3), `DDP(find_unused_parameters=False)` safe,
    and odd-aspect variable-resolution eval safe (`0` cache growth, `0` recompiles).
"""

from __future__ import annotations

import math
import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from second_opt.model import RMSNorm
from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.gdn2 import (
    FrameChunkGatedDeltaNet2,
    _gdn2_out_norm_skip_v1_fwd_op,
    gdn2_state_scan_pytorch,
    triton_gdn2_state_scan,
)
from second_opt.vos.models import (
    VOS_PRESETS,
    CorrDeltaGridV4,
    VOSModelConfig,
    _drop_path,
)

from gb300_frontier_archs.deltatok_v5_active.saliency_active import (
    ActiveTokenSelector,
    assemble_joint_frame_rope,
    build_aligned_multiscale_rope_cos_sin,
    compute_k_act,
    gather_active_tokens,
    scatter_active_to_hi,
)

try:
    from gb300_speedup_lab.compile_stem.sprint_vos import (
        _HAS_TRITON as _SPRINT_HAS_TRITON,
        _sprint_gdn2_batched_qkv_prep_fwd_op,
        apply_batched_norm_and_rope,
        apply_batched_norm_and_rope_pytorch,
    )
except Exception:  # pragma: no cover
    _SPRINT_HAS_TRITON = False
    _sprint_gdn2_batched_qkv_prep_fwd_op = None  # type: ignore[assignment]
    apply_batched_norm_and_rope = None  # type: ignore[assignment]
    apply_batched_norm_and_rope_pytorch = None  # type: ignore[assignment]


_P0K3_QKV_FN_CACHE: Any = None
_P0K3_QKV_TRIED: bool = False


def _get_p0k3_shared_qkv_fn() -> Any:
    """Lazily fetch `fused_rmsnorm_shared_qkv_mxfp8` from Track 1 `fp8_trunk` if available."""
    global _P0K3_QKV_FN_CACHE, _P0K3_QKV_TRIED
    if not _P0K3_QKV_TRIED:
        _P0K3_QKV_TRIED = True
        try:
            from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import (
                fused_rmsnorm_shared_qkv_mxfp8,
            )

            _P0K3_QKV_FN_CACHE = fused_rmsnorm_shared_qkv_mxfp8
        except Exception:
            _P0K3_QKV_FN_CACHE = None
    return _P0K3_QKV_FN_CACHE


def _apply_batched_rope_fallback(
    x: torch.Tensor,
    norm_w: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float = 1e-6,
    n_prefix_tokens: int = 0,
) -> torch.Tensor:
    """Pure-PyTorch batched QK-Norm + RoPE fallback if sprint_vos isn't importable."""
    if apply_batched_norm_and_rope_pytorch is not None:
        return apply_batched_norm_and_rope_pytorch(
            x, norm_w, cos, sin, eps=eps, n_prefix_tokens=n_prefix_tokens
        )
    yf = x.float()
    if norm_w is not None:
        rstd = torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + float(eps))
        yf = yf * rstd * norm_w.float()
    if cos is not None and sin is not None:
        R = int(n_prefix_tokens)
        c = cos.float().unsqueeze(2)
        s = sin.float().unsqueeze(2)
        if R > 0:
            y_pre = yf[:, :R]
            x1, x2 = yf[:, R:].chunk(2, dim=-1)
            y_rot = torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
            yf = torch.cat((y_pre, y_rot), dim=1)
        else:
            x1, x2 = yf.chunk(2, dim=-1)
            yf = torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return yf.to(dtype=x.dtype)


# =============================================================================
# 1. Joint `[prefix(R); x_lo_grid + x_act]` `G` & `A` Block Runners
# =============================================================================


def _joint_gdn2_post_qkv(
    mixer: FrameChunkGatedDeltaNet2,
    h_cat: torch.Tensor,
    q_f: torch.Tensor,
    k_f: torch.Tensor,
    v_f: torch.Tensor,
    *,
    B: int,
    T: int,
    N_frame: int,
    R: int,
    cos_joint: torch.Tensor | None,
    sin_joint: torch.Tensor | None,
) -> torch.Tensor:
    """Single-pass joint `FrameChunkGatedDeltaNet2` over `[prefix(R); T * (N_lo + K_act)]`.

    Because every frame `t in [0..T-1]` carries the exact same token count `N_frame = N_lo + K_act`,
    GDN2 runs a SINGLE unified frame-chunk scan over BOTH coarse `16x16` and active `32x32` tokens
    with exact `tr(G_t) = 1.0` WY stability and fused Triton batched-RoPE QKV prep!
    """
    L_joint = R + T * N_frame
    H = mixer.n_heads
    D = mixer.head_dim

    q_all = q_f.view(B, L_joint, H, D)
    k_all = k_f.view(B, L_joint, H, D)
    v_all = v_f.view(B, L_joint, H, D)

    if R > 0:
        q_pre_raw = q_all[:, :R]
        k_pre_raw = k_all[:, :R]
        v_pre = v_all[:, :R]
        q_sp_raw = q_all[:, R:]
        k_sp_raw = k_all[:, R:]
        v_sp = v_all[:, R:]
        x_sp = h_cat[:, R:].view(B, T, N_frame, mixer.d_in)
    else:
        q_pre_raw = k_pre_raw = v_pre = None
        q_sp_raw, k_sp_raw, v_sp = q_all, k_all, v_all
        x_sp = h_cat.view(B, T, N_frame, mixer.d_in)

    # Frame-level decoupled channel gates (a, b, w) + occlusion-freezing visibility v_t
    x_pool = x_sp.mean(dim=2)  # [B, T, C_in]
    raw_g = mixer.gate_up(F.silu(mixer.gate_down(x_pool))).view(B, T, H, 3, D).float()
    a_t = torch.sigmoid(raw_g[:, :, :, 0, :])
    sb_base = torch.sqrt(2.0 * torch.sigmoid(raw_g[:, :, :, 1, :]))
    w_base = torch.sigmoid(raw_g[:, :, :, 2, :])

    vis = torch.sigmoid(mixer.vis_proj(x_pool).float()).view(B, T, 1, 1)
    if mixer.pin_t0_vis and T > 0:
        if T > 1:
            vis = torch.cat(
                [torch.ones((B, 1, 1, 1), device=vis.device, dtype=torch.float32), vis[:, 1:]],
                dim=1,
            )
        else:
            vis = torch.ones((B, 1, 1, 1), device=vis.device, dtype=torch.float32)

    sb_t = vis * sb_base
    w_t = vis * w_base

    # Tiny-object-aware normalized write salience across ALL N_frame = N_lo + K_act tokens!
    sal_all = mixer.salience_proj(h_cat)  # [B, R + T*N_frame, H]
    sal_logits = (sal_all[:, R:] if R > 0 else sal_all).view(B, T, N_frame, H).float()
    pi = torch.softmax(sal_logits, dim=2)
    sqrt_pi = torch.sqrt(pi.clamp_min(1e-12))

    use_rope = bool(mixer.use_2d_rope and cos_joint is not None and sin_joint is not None)
    use_triton = (
        (mixer.backend != "pytorch")
        and _SPRINT_HAS_TRITON
        and (_sprint_gdn2_batched_qkv_prep_fwd_op is not None)
        and q_sp_raw.is_cuda
        and q_sp_raw.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (D % 2 == 0)
    )

    if use_triton:
        c_arg = cos_joint if use_rope else torch.empty((1,), device=q_sp_raw.device, dtype=torch.float32)
        s_arg = sin_joint if use_rope else torch.empty((1,), device=q_sp_raw.device, dtype=torch.float32)
        assert c_arg is not None and s_arg is not None
        q_prep, k_w, v_w, _rq, _rk = _sprint_gdn2_batched_qkv_prep_fwd_op(
            q_sp_raw, k_sp_raw, v_sp, sqrt_pi, c_arg, s_arg, T, N_frame, use_rope
        )
    else:
        q_sp = F.normalize(F.silu(q_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
        k_sp = F.normalize(F.silu(k_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
        if use_rope:
            assert cos_joint is not None and sin_joint is not None
            q_sp = _apply_batched_rope_fallback(q_sp, None, cos_joint, sin_joint, n_prefix_tokens=0)
            k_sp = _apply_batched_rope_fallback(k_sp, None, cos_joint, sin_joint, n_prefix_tokens=0)
        q_prep = q_sp.view(B, T, N_frame, H, D).permute(0, 1, 3, 2, 4).contiguous()
        k_prep = k_sp.view(B, T, N_frame, H, D).permute(0, 1, 3, 2, 4).contiguous()
        v_prep = v_sp.view(B, T, N_frame, H, D).permute(0, 1, 3, 2, 4).contiguous()
        spi_bth = sqrt_pi.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_prep.dtype)
        k_w = k_prep * spi_bth
        v_w = v_prep * spi_bth

    k_w_t = k_w.transpose(-1, -2)  # [B, T, H, D, N_frame]
    G = torch.matmul(k_w_t, k_w)   # [B, T, H, D, D]
    U = torch.matmul(k_w_t, v_w)   # [B, T, H, D, D]

    eff_init: torch.Tensor | None = None
    if R > 0:
        assert q_pre_raw is not None and k_pre_raw is not None and v_pre is not None
        q_pre = F.normalize(F.silu(q_pre_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_pre.dtype)
        k_pre = F.normalize(F.silu(k_pre_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_pre.dtype)
        kp = k_pre.permute(0, 2, 1, 3)  # [B, H, R, D]
        vp = v_pre.permute(0, 2, 1, 3)
        eff_init = torch.matmul(kp.float().transpose(-1, -2), vp.float()) / float(R)
    else:
        q_pre = None

    nf = mixer.n_fwd_heads if (mixer.bidirectional and T > 1) else H
    if use_triton:
        S_all, S_final = triton_gdn2_state_scan(G, U, a_t, sb_t, w_t, init_state=eff_init, n_fwd_heads=nf)
    else:
        if nf < H:
            G_in = torch.cat([G[:, :, :nf], G[:, :, nf:].flip(1)], dim=2)
            U_in = torch.cat([U[:, :, :nf], U[:, :, nf:].flip(1)], dim=2)
            a_in = torch.cat([a_t[:, :, :nf], a_t[:, :, nf:].flip(1)], dim=2)
            sb_in = torch.cat([sb_t[:, :, :nf], sb_t[:, :, nf:].flip(1)], dim=2)
            w_in = torch.cat([w_t[:, :, :nf], w_t[:, :, nf:].flip(1)], dim=2)
            S_scan, S_final = gdn2_state_scan_pytorch(G_in, U_in, a_in, sb_in, w_in, init_state=eff_init)
            S_all = torch.cat([S_scan[:, :, :nf], S_scan[:, :, nf:].flip(1)], dim=2)
        else:
            S_all, S_final = gdn2_state_scan_pytorch(G, U, a_t, sb_t, w_t, init_state=eff_init)

    o_mem = torch.matmul(q_prep, S_all)  # [B, T, H, N_frame, D]
    if R > 0:
        assert q_pre is not None and v_pre is not None
        qp = q_pre.permute(0, 2, 1, 3)
        vp = v_pre.permute(0, 2, 1, 3)
        o_pre_mem = torch.matmul(qp, S_final.to(dtype=qp.dtype))
        o_pre_4d = (
            mixer._head_rms_norm(
                o_pre_mem.float() + mixer.d_skip.float().view(1, H, 1, 1) * vp.float()
            )
            .to(dtype=qp.dtype)
            .permute(0, 2, 1, 3)
            .contiguous()
        )
    else:
        o_pre_4d = o_mem.new_empty(0)

    if use_triton:
        o_flat_4d, _ = _gdn2_out_norm_skip_v1_fwd_op(
            o_mem, v_sp, o_pre_4d, mixer.o_norm_w, mixer.d_skip, mixer.rms_norm_eps, R
        )
        o_flat = o_flat_4d.reshape(B, L_joint, mixer.d_attn)
    else:
        v_prep_f = v_sp.view(B, T, N_frame, H, D).permute(0, 1, 3, 2, 4)
        skip_s = mixer.d_skip.float().view(1, 1, H, 1, 1)
        o_sp = mixer._head_rms_norm(o_mem.float() + skip_s * v_prep_f.float()).to(dtype=o_mem.dtype)
        o_sp = o_sp.permute(0, 1, 3, 2, 4).reshape(B, T * N_frame, mixer.d_attn)
        o_flat = torch.cat([o_pre_4d.reshape(B, R, mixer.d_attn), o_sp], dim=1) if R > 0 else o_sp

    return mixer.wo(o_flat) if mixer.wo is not None else o_flat


def _joint_fa3d_post_qkv(
    mixer: FlashAttention3D,
    q_f: torch.Tensor,
    k_f: torch.Tensor,
    v_f: torch.Tensor,
    *,
    B: int,
    L_joint: int,
    R: int,
    cos_joint: torch.Tensor | None,
    sin_joint: torch.Tensor | None,
    attn_mask: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    return_kv: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Joint 3D `FlashAttention3D` over `[prefix(R); T * (N_lo + K_act)]` with exact sub-pixel 2D RoPE."""
    q = q_f.view(B, L_joint, mixer.n_heads, mixer.head_dim)
    k = k_f.view(B, L_joint, mixer.n_kv_heads, mixer.head_dim)
    v = v_f.view(B, L_joint, mixer.n_kv_heads, mixer.head_dim)

    use_triton = (mixer.backend != "pytorch") and _SPRINT_HAS_TRITON and q.is_cuda
    use_rope = bool(mixer.use_3d_rope and cos_joint is not None and sin_joint is not None)
    c_arg = cos_joint if use_rope else None
    s_arg = sin_joint if use_rope else None
    q_w = mixer.q_norm_w if mixer.use_qk_norm else None
    k_w = mixer.k_norm_w if mixer.use_qk_norm else None

    if q_w is not None or use_rope:
        if apply_batched_norm_and_rope is not None:
            q = apply_batched_norm_and_rope(
                q, q_w, c_arg, s_arg, eps=mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
            )
            k = apply_batched_norm_and_rope(
                k, k_w, c_arg, s_arg, eps=mixer.rms_norm_eps, use_triton=use_triton, n_prefix_tokens=R
            )
        else:
            q = _apply_batched_rope_fallback(q, q_w, c_arg, s_arg, eps=mixer.rms_norm_eps, n_prefix_tokens=R)
            k = _apply_batched_rope_fallback(k, k_w, c_arg, s_arg, eps=mixer.rms_norm_eps, n_prefix_tokens=R)

    if v0_resid is not None:
        if v_resid_lambda is None:
            v = (0.5 * v.float() + 0.5 * v0_resid.float()).to(v.dtype)
        else:
            if isinstance(v_resid_lambda, torch.Tensor):
                lam = torch.sigmoid(v_resid_lambda.float())
                if lam.ndim == 0:
                    lam = lam.view(1, 1, 1, 1)
                elif lam.ndim == 1:
                    lam = (
                        lam.view(1, 1, mixer.n_kv_heads, 1)
                        if lam.shape[0] == mixer.n_kv_heads
                        else lam.view(1, 1, 1, 1)
                    )
            else:
                lam = torch.sigmoid(
                    torch.tensor(float(v_resid_lambda), device=v.device, dtype=torch.float32)
                ).view(1, 1, 1, 1)
            v = ((1.0 - lam) * v.float() + lam * v0_resid.float()).to(v.dtype)

    attn_out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=attn_mask,
        is_causal=bool(mixer.is_causal and attn_mask is None),
        enable_gqa=mixer.enable_gqa,
    )
    attn_out = attn_out.transpose(1, 2).reshape(B, L_joint, mixer.d_attn)
    out = mixer.wo(attn_out) if mixer.wo is not None else attn_out
    if return_kv:
        return out, (k, v)
    return out, None


def _build_joint_block_causal_mask(
    T: int, N_frame: int, R: int, device: torch.device
) -> torch.Tensor:
    """Boolean mask `[1, 1, R + T*N_frame, R + T*N_frame]` for causal temporal `A` blocks."""
    L = R + T * N_frame
    t_ids = torch.arange(T, device=device).repeat_interleave(N_frame)
    if R > 0:
        pre = torch.full((R,), -1, device=device, dtype=t_ids.dtype)
        all_t = torch.cat([pre, t_ids], dim=0)
        # Prefix attends everywhere; frame t attends to prefix + frames 0..t
        q_is_pre = all_t[:, None] < 0
        k_is_pre = all_t[None, :] < 0
        mask = q_is_pre | k_is_pre | (all_t[:, None] >= all_t[None, :])
    else:
        mask = t_ids[:, None] >= t_ids[None, :]
    return mask.view(1, 1, L, L)


def _run_joint_ga_block(
    blk: nn.Module,
    x_joint: torch.Tensor,
    *,
    T: int,
    N_frame: int,
    R: int,
    cos_joint: torch.Tensor | None,
    sin_joint: torch.Tensor | None,
    v0: torch.Tensor | None,
    need_v0: bool,
    use_ckpt: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Execute `'G'` or `'A'` `lo_block` on `[B, R + T * (N_lo + K_act), D]` with full `P0-K2`/`P0-K3` stacking!"""
    orig_blk = getattr(blk, "_orig_mod", blk)
    B, L_joint, _C = x_joint.shape
    dp = float(getattr(orig_blk, "drop_path", 0.0))
    p0k3_qkv_fn = _get_p0k3_shared_qkv_fn()

    def _fn(xc: torch.Tensor, v0_in: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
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
            c_mask = (
                _build_joint_block_causal_mask(T, N_frame, R, q_f.device)
                if (bool(getattr(orig_blk, "causal_temporal", False)) and T > 1)
                else None
            )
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
                attn_mask=c_mask,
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
        v_ret = kv_out[1] if (need_v0 and kv_out is not None) else v0_in
        return out_cat, v_ret

    if not use_ckpt:
        return _fn(x_joint, v0)
    if need_v0:
        out_cat, v_cap = grad_ckpt(lambda xc_i: _fn(xc_i, None), x_joint, use_reentrant=False)
        return out_cat, v_cap
    if v0 is not None and getattr(orig_blk, "use_value_resid", False):
        out_cat = grad_ckpt(lambda xc_i, v0_i: _fn(xc_i, v0_i)[0], x_joint, v0, use_reentrant=False)
        return out_cat, v0
    out_cat = grad_ckpt(lambda xc_i: _fn(xc_i, None)[0], x_joint, use_reentrant=False)
    return out_cat, v0


# =============================================================================
# 2. `DeltaTokV5ActiveModel` (Subclasses `CorrDeltaGridV4`, Zero Core Edits!)
# =============================================================================


class DeltaTokV5ActiveModel(CorrDeltaGridV4):
    """Gen 7 `DeltaTok-v5-Active` (`deltatok_v5_active_2048_l8`, `~397.3M`, `80` Tier-1 mats, `1.0000x` ZeRO-1).

    Extends `CorrDeltaGridV4` with:
      - Fixed-budget `K_act = (Hp * Wp) // 8` Hard-BG-Aware active `32x32` token selector (`saliency_selector`).
      - Joint `[prefix(8); frame_t = (x_lo_t [N_lo], x_act_t [K_act])]` processing across all `G` and `A`
        `lo_blocks` with exact sub-pixel `fov_norm` 2D RoPE alignment & full `P0-K2`/`P0-K3` MXFP8 stacking.
      - Zero-init residual scatter-write bridge (`scatter_gate = 0.0`) merging refined `d_lo=2048` active
        tokens back into `32x32` `x_hi` before `norm_f_hi` and `DeltaGridV2Decoder`.
      - Emits `out["sal_logits"]` & `out["sal_p_warp_max"]` when `return_aux=True` for `R7-3B` `L_sal`.
    """

    def __init__(
        self,
        config: VOSModelConfig,
        *,
        sal_hidden: int = 64,
        hard_bg_k: int = 32,
        active_ratio_denom: int = 8,
    ) -> None:
        super().__init__(config)
        d_hi = int(config.delta_v2_d_hi)
        d_lo = int(config.d_model)
        eps = float(config.rms_norm_eps)

        self.active_ratio_denom = int(active_ratio_denom)
        self.hard_bg_k = int(hard_bg_k)

        # 1. Hard-BG-Aware active token selector (`saliency*` -> strictly `aux_no_wd`!)
        self.saliency_selector = ActiveTokenSelector(
            d_hi=d_hi,
            sal_hidden=int(sal_hidden),
            hard_bg_k=int(hard_bg_k),
            active_ratio_denom=int(active_ratio_denom),
            eps=eps,
        )

        # 2. Active token lift (`d_hi -> d_lo`, routes cleanly to `aux_conv_normuon` -> preserves 80 Tier-1 mats!)
        self.act_norm = RMSNorm(d_hi, eps=eps)
        self.act_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.act_proj = nn.Linear(d_hi, d_lo, bias=False)
        nn.init.normal_(self.act_proj.weight, std=min(0.02, 1.0 / math.sqrt(float(d_hi))))

        self.act_type_emb = nn.Parameter(torch.randn(1, 1, 1, d_lo) * 0.02)
        self.act_type_emb._no_weight_decay = True  # type: ignore[attr-defined]

        # Mid-stage correspondence delta injection into active tokens (only created when mid_corr_block exists!)
        if self.mid_corr_block is not None:
            self.mid_act_gate: nn.Parameter | None = nn.Parameter(torch.full((1, 1, 1, d_lo), 0.1))
            self.mid_act_gate._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("mid_act_gate", None)

        # 3. Zero-init residual scatter-write bridge (`d_lo -> d_hi`, step-0 exact identity!)
        self.scatter_norm = RMSNorm(d_lo, eps=eps)
        self.scatter_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.scatter_proj = nn.Linear(d_lo, d_hi, bias=False)
        nn.init.normal_(self.scatter_proj.weight, std=min(0.02, 1.0 / math.sqrt(float(d_lo))))
        self.scatter_gate = nn.Parameter(torch.zeros(1, 1, 1, d_hi))
        self.scatter_gate._no_weight_decay = True  # type: ignore[attr-defined]

        # Skip regional_compile's dense-only GDN2 prologue on lo_blocks since our joint GDN2 path
        # already runs single-pass fused Triton `_sprint_gdn2_batched_qkv_prep_fwd_op`!
        for blk in self.lo_blocks:
            mx = getattr(getattr(blk, "_orig_mod", blk), "mixer", None)
            if isinstance(mx, FrameChunkGatedDeltaNet2):
                mx._gdn2_prologue_compiled = True  # type: ignore[attr-defined]

        # Replace `@torch._dynamo.disable` coord/mask caches on `SAMURAIMotionGate` (inside
        # `mid_corr_block`) with pure-tensor Dynamo-traceable methods so `regional_compile`
        # (`fullgraph=True`) traces `mid_corr_block` cleanly with 0 graph breaks & 0 cache growth!
        if self.mid_corr_block is not None:
            mg = getattr(self.mid_corr_block, "motion_gate", None)
            if mg is not None:
                def _traceable_get_yx(_self: Any, Hp: int, Wp: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
                    ys = torch.linspace(-1.0, 1.0, Hp, device=device, dtype=torch.float32)
                    xs = torch.linspace(-1.0, 1.0, Wp, device=device, dtype=torch.float32)
                    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
                    return yy.contiguous(), xx.contiguous()

                def _traceable_get_scan_masks(_self: Any, T: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
                    idx = torch.arange(T, device=device)
                    t_i = idx.view(T, 1, 1)
                    j_i = idx.view(1, T, 1)
                    k_i = idx.view(1, 1, T)
                    in_prod = ((k_i > j_i) & (k_i <= t_i)).unsqueeze(0).contiguous()
                    tril = (idx.view(1, T) <= idx.view(T, 1)).float().unsqueeze(0).contiguous()
                    return in_prod, tril

                mg._get_yx = types.MethodType(_traceable_get_yx, mg)  # type: ignore[method-assign]
                mg._get_scan_masks = types.MethodType(_traceable_get_scan_masks, mg)  # type: ignore[method-assign]

        # Non-persistent reference coarse grid for fov_norm RoPE alignment
        hp_ref = max(2, config.img_size // config.patch_size)
        wp_ref = max(2, config.img_size // config.patch_size)
        self._rope_ref_lo_hw: tuple[int, int] = (max(2, hp_ref // 2), max(2, wp_ref // 2))
        self._last_active_info: dict[str, Any] = {}

    def _pack_joint(
        self,
        prefix: torch.Tensor | None,
        x_lo: torch.Tensor,
        x_act: torch.Tensor,
    ) -> torch.Tensor:
        """Pack `[prefix(R); frame_t=(x_lo_t [N_lo], x_act_t [K_act])]` -> `[B, R + T*N_frame, D]`."""
        B, T, Hl, Wl, C = x_lo.shape
        N_lo = Hl * Wl
        K_act = int(x_act.shape[2])
        x_frame = torch.cat([x_lo.reshape(B, T, N_lo, C), x_act], dim=2).reshape(B, T * (N_lo + K_act), C)
        if prefix is not None:
            return torch.cat([prefix, x_frame], dim=1).contiguous()
        return x_frame.contiguous()

    def _unpack_joint(
        self,
        x_joint: torch.Tensor,
        *,
        R: int,
        B: int,
        T: int,
        Hl: int,
        Wl: int,
        K_act: int,
        C: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Unpack `[B, R + T*(N_lo + K_act), D]` -> `(prefix, x_lo [B,T,Hl,Wl,C], x_act [B,T,K_act,C])`."""
        N_lo = Hl * Wl
        prefix = x_joint[:, :R].contiguous() if R > 0 else None
        x_frame = x_joint[:, R:].view(B, T, N_lo + K_act, C)
        x_lo = x_frame[:, :, :N_lo].reshape(B, T, Hl, Wl, C).contiguous()
        x_act = x_frame[:, :, N_lo:].contiguous()
        return prefix, x_lo, x_act

    def forward(
        self,
        frames_rgb: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        B, T = int(frames_rgb.shape[0]), int(frames_rgb.shape[1])
        H, W = int(frames_rgb.shape[-2]), int(frames_rgb.shape[-1])

        # 1. High-res boundary stem + s16 patch embed + dual correspondence (AnchorCV2 + Adj4D)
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

        # 2. Temporal delta + coarse s32 grid build (`CorrDeltaGridV4` exact path)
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

        # 3. Hard-BG-Aware Active 32x32 Token Selection + Lift to `d_lo=2048`
        sel = self.saliency_selector(x_hi, x_prev, cv_in, adj_aux_in, prompt_mask)
        sal_logits: torch.Tensor = sel["sal_logits"]      # [B, T, Hp, Wp] FP32
        act_idx: torch.Tensor = sel["act_idx"]            # [B, T, K_act] int64
        act_gate: torch.Tensor = sel["act_gate"]          # [B, T, K_act, 1]
        sal_p_warp_max: torch.Tensor = sel["p_warp_max"]  # [B, T, Hp, Wp] FP32 detached
        K_act = int(act_idx.shape[2])
        N_frame = N_lo + K_act

        x_hi_act = gather_active_tokens(x_hi, act_idx)  # [B, T, K_act, Ch]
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

        # 4. Prefix tokens (`n_prefix = 8` = 4 prompt anchors + 4 registers)
        prefix_parts: list[torch.Tensor] = []
        if self.anchor_tok is not None:
            f_s4_t0 = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])[:, 0]
            prefix_parts.append(self.anchor_tok.encode(f_s4_t0, prompt_mask).to(dtype=x_lo.dtype))
        if self.registers is not None:
            prefix_parts.append(self.registers.expand(B, -1, -1).to(dtype=x_lo.dtype))
        prefix: torch.Tensor | None = torch.cat(prefix_parts, dim=1) if prefix_parts else None
        R = int(prefix.shape[1]) if prefix is not None else 0

        # 5. Exact sub-pixel-aligned 2D spatial RoPE tables for joint `[x_lo_t; x_act_t]` (0 cache growth!)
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

        # Telemetry snapshot (zero autograd refs!)
        self._last_active_info = {
            "Hp": Hp,
            "Wp": Wp,
            "Hl": Hl,
            "Wl": Wl,
            "N_lo": N_lo,
            "K_act": K_act,
            "N_frame": N_frame,
            "R": R,
            "L_joint": R + T * N_frame,
            "M_joint": B * (R + T * N_frame),
            "act_idx": act_idx.detach(),
        }

        # 6. Dual-scale 4-stage trunk (`hi_blocks[s]` + `lo_blocks[2s..2s+1]` + `bridges[s]`)
        hi_taps: list[torch.Tensor] = []
        lo_taps: list[torch.Tensor] = []
        v0: torch.Tensor | None = None
        use_ckpt = bool(self.config.grad_checkpoint and self.training)

        for s in range(self.n_stages):
            h_blk = self.hi_blocks[s]
            if use_ckpt:
                x_hi = grad_ckpt(
                    lambda t_in, pm_in, b=h_blk: b(t_in, prompt_mask=pm_in),
                    x_hi,
                    prompt_mask,
                    use_reentrant=False,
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
                    # Regular-grid 2D+1D HyenaND3D on `x_lo` (exact P0-K2/P0-K3/corr_hyena_fast!)
                    if use_ckpt:
                        x_lo = grad_ckpt(
                            lambda t_in, pm_in, b=l_blk: b(t_in, prompt_mask=pm_in),
                            x_lo,
                            prompt_mask,
                            use_reentrant=False,
                        )
                    else:
                        x_lo = l_blk(x_lo, prompt_mask=prompt_mask)
                else:
                    # Keep `[prefix; frame_t=(x_lo_t, x_act_t)]` flat across consecutive G/A pairs!
                    if x_joint is None:
                        x_joint = self._pack_joint(prefix, x_lo, x_act)
                    x_joint, v0 = _run_joint_ga_block(
                        l_blk,
                        x_joint,
                        T=T,
                        N_frame=N_frame,
                        R=R,
                        cos_joint=cos_joint,
                        sin_joint=sin_joint,
                        v0=v0,
                        need_v0=need_v0,
                        use_ckpt=use_ckpt,
                    )

            if x_joint is not None:
                prefix, x_lo, x_act = self._unpack_joint(
                    x_joint, R=R, B=B, T=T, Hl=Hl, Wl=Wl, K_act=K_act, C=C_lo
                )
                x_joint = None

            x_hi, x_lo = self.bridges[s](x_hi, x_lo)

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
                # Zero-init residual scatter-write of refined `d_lo=2048` active tokens back into `32x32` `x_hi`!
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

        # 7. High-res `DeltaGridV2Decoder` + optional ROI / PointRend refinement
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
# 3. Official Presets, Builders, & MXFP8 Alignment Verifier
# =============================================================================


DELTATOK_V5_ACTIVE_PATTERN: tuple[str, ...] = ("H", "G", "A", "A", "H", "G", "A", "A")

DELTATOK_V5_ACTIVE_PRESET: dict[str, Any] = {
    **dict(VOS_PRESETS["corrdelta_v4_2048_l8_1to3"]),
    "preset_name": "deltatok_v5_active_2048_l8",
    "d_model": 2048,
    "n_layers": 8,
    "d_ff": 7040,  # Exact ~397.3M parameter match, 7040 % 128 == 0, 80 Tier-1 mats (1.0000x 8-GPU ZeRO-1!)
    "layer_pattern": DELTATOK_V5_ACTIVE_PATTERN,
    "fov_norm_rope": True,
    "rope_mode": "2d_spatial",
    "use_3d_rope": True,
    "temporal_rope": False,
    "num_registers": 4,
    "delta_num_anchors": 4,
}


def build_deltatok_v5_active_2048_l8(
    *,
    t_len: int = 8,
    img_size: int = 512,
    hyena_backend: str = "triton",
    grad_checkpoint: bool = False,
    sal_hidden: int = 64,
    hard_bg_k: int = 32,
    active_ratio_denom: int = 8,
    **overrides: Any,
) -> DeltaTokV5ActiveModel:
    """Build official ~397.3M `deltatok_v5_active_2048_l8` (`80` Tier-1 mats, `1.0000x` ZeRO-1, `n_prefix=8`)."""
    spec = dict(DELTATOK_V5_ACTIVE_PRESET)
    spec["t_len"] = int(t_len)
    spec["img_size"] = int(img_size)
    spec["hyena_backend"] = hyena_backend
    spec["grad_checkpoint"] = bool(grad_checkpoint)
    spec.update(overrides)
    cfg = VOSModelConfig(**spec)
    return DeltaTokV5ActiveModel(
        cfg,
        sal_hidden=int(sal_hidden),
        hard_bg_k=int(hard_bg_k),
        active_ratio_denom=int(active_ratio_denom),
    )


def build_deltatok_v5_active_debug(
    *,
    t_len: int = 4,
    img_size: int = 128,
    d_model: int = 128,
    d_ff: int = 256,
    d_hi: int = 64,
    d_ff_hi: int = 128,
    n_layers: int = 8,
    n_hi: int = 4,
    head_dim: int = 32,
    hyena_backend: str = "pytorch",
    use_pointrend: bool = True,
    **overrides: Any,
) -> DeltaTokV5ActiveModel:
    """Fast tiny `DeltaTokV5ActiveModel` for rapid CPU/GPU unit tests & grad checks."""
    spec = dict(DELTATOK_V5_ACTIVE_PRESET)
    spec.update(
        preset_name="debug_deltatok_v5_active",
        d_model=int(d_model),
        n_layers=int(n_layers),
        d_ff=int(d_ff),
        head_dim=int(head_dim),
        layer_pattern=DELTATOK_V5_ACTIVE_PATTERN[: int(n_layers)],
        delta_v2_d_hi=int(d_hi),
        delta_v2_d_ff_hi=int(d_ff_hi),
        delta_v2_n_hi=int(n_hi),
        delta_v2_hi_kernel_groups=16,
        kernel_groups=32,
        kernel_hidden_dim=16,
        num_blocks=4,
        dec_dim=64,
        stem_c2=16,
        stem_c4=32,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        mf_bank_dim=32,
        use_pointrend=bool(use_pointrend),
        pointrend_hidden=32,
        pointrend_train_pts=64,
        pointrend_eval_pts=64,
        t_len=int(t_len),
        img_size=int(img_size),
        hyena_backend=hyena_backend,
        is_debug=True,
        min_matrix_dim=min(int(d_hi), int(d_model)),
    )
    spec.update(overrides)
    cfg = VOSModelConfig(**spec)
    return DeltaTokV5ActiveModel(cfg, sal_hidden=32, hard_bg_k=8, active_ratio_denom=8)


def verify_deltatok_mxfp8_geometry(
    *,
    img_sizes: tuple[int, ...] = (256, 384, 512),
    t_lens: tuple[int, ...] = (8, 16),
    batch_size: int = 4,
    n_prefix: int = 8,
    patch_size: int = 16,
    active_ratio_denom: int = 8,
) -> list[dict[str, Any]]:
    """Verify exact `M % 32 == 0` MXFP8 alignment for `DeltaTok-v5-Active` across resolutions & clip lengths."""
    rows: list[dict[str, Any]] = []
    for sz in img_sizes:
        hp = int(sz) // int(patch_size)
        wp = hp
        hl = hp // 2
        wl = wp // 2
        n_lo = hl * wl
        k_act = compute_k_act(hp, wp, ratio_denom=active_ratio_denom)
        n_frame = n_lo + k_act
        for t in t_lens:
            l_joint = int(n_prefix) + int(t) * n_frame
            m_joint = int(batch_size) * l_joint
            m_h_lo = int(batch_size) * int(t) * n_lo
            row = {
                "img_size": int(sz),
                "t_len": int(t),
                "batch_size": int(batch_size),
                "Hp": hp,
                "Hl": hl,
                "N_lo": n_lo,
                "K_act": k_act,
                "N_frame": n_frame,
                "L_joint": l_joint,
                "M_joint": m_joint,
                "M_joint_mod32": m_joint % 32,
                "M_h_lo": m_h_lo,
                "M_h_lo_mod32": m_h_lo % 32,
            }
            if m_joint % 32 != 0:
                raise AssertionError(f"MXFP8 alignment violated for {row}")
            if m_h_lo % 32 != 0:
                raise AssertionError(f"H-block MXFP8 alignment violated for {row}")
            rows.append(row)
    return rows


__all__ = [
    "DELTATOK_V5_ACTIVE_PATTERN",
    "DELTATOK_V5_ACTIVE_PRESET",
    "DeltaTokV5ActiveModel",
    "build_deltatok_v5_active_2048_l8",
    "build_deltatok_v5_active_debug",
    "verify_deltatok_mxfp8_geometry",
]
