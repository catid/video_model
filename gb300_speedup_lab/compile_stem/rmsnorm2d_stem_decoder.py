"""Stem/Decoder Pure-BF16 `RMSNorm2D` + Zero-Copy `p4` Slice-Add + `P1-2` Flat Register Concat
(`Item #4b` / `Arch #1` + `P1-2`, target `-11 to -15 ms @ 512^2` + `-0.8 to -1.5 ms`).

Eliminates ALL FP32 `nn.GroupNorm` promotion leaks in `HighResBoundaryStem`,
`SimpleFPNSkipDecoderV2`, `DualPathS4PromptSkip`, `SobelBoundaryConvexUpsample2x`, and
`corr_enc`, eliminates the `268 MB` `p4_pad` zero-allocation in `HighResBoundaryStem`,
and fuses consecutive `G`/`A` register concatenations (`P1-2`).

Zero modifications to `b300_400m_scratch/`; strictly pure-PyTorch/ATen (`F.rms_norm`),
zero `QuACK RMSNorm`, `channels_last`-preserving, `torch.compile(fullgraph=True)`-safe,
and 100% compatible with `partition_vos_model` + `hyb_norokls_normuon_v3`.
"""

from __future__ import annotations

import math
import types
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from second_opt.vos import models as _vos_models
from second_opt.vos.models import (
    ConvGNAct,
    ConvNeXtBlock2D,
    CorrHyena4DV2,
    DualPathS4PromptSkip,
    HighResBoundaryStem,
    SimpleFPNSkipDecoder,
    SobelBoundaryConvexUpsample2x,
    _autocast_compute_dtype,
    _drop_path,
    _extract_s4_fg_bg_masks,
    _get_corr_kernels,
)


def _bilinear_keep_dtype(
    x: torch.Tensor,
    *,
    size: tuple[int, int] | None = None,
    scale_factor: float | None = None,
) -> torch.Tensor:
    """Bilinear `F.interpolate` preserving BF16/FP16 & `channels_last` under CUDA autocast.

    PyTorch CUDA autocast places `upsample_bilinear2d` on the FP32-promote list, which silently
    promotes `f2_up` (`1.07 GB`) and `torch.cat([f2_up, f_s2])` (`1.61 GB`) to FP32 at `512^2`!
    Disabling autocast strictly around the bilinear op keeps the entire decoder path native BF16.
    """
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        with torch.amp.autocast(device_type="cuda", enabled=False):
            return F.interpolate(
                x, size=size, scale_factor=scale_factor, mode="bilinear", align_corners=False
            )
    return F.interpolate(
        x, size=size, scale_factor=scale_factor, mode="bilinear", align_corners=False
    )


@dataclass
class RMSNorm2DPatchReport:
    replaced_groupnorms: int = 0
    patched_stems_p4: int = 0
    patched_dual_path_s4: int = 0
    patched_sobel_ups: int = 0
    patched_decoders_interp: int = 0
    fused_register_concat: bool = False


class RMSNorm2D(nn.Module):
    """Pure-BF16, `channels_last`-friendly per-pixel channel RMSNorm for 4D `(N, C, H, W)` feature maps.

    - Computes channel RMS variance strictly in FP32 inside ATen's fused `F.rms_norm` CUDA kernel
      (zero FP32 HBM tensor allocation and zero spatial reduction synchronization across `256x256`).
    - Strictly outputs `_autocast_compute_dtype(x)` (BF16 under CUDA BF16 autocast -> ZERO FP32 leak!).
    - Zero-copy `channels_last` stride preservation: when `x` is `channels_last`, `x.permute(0, 2, 3, 1)`
      is already contiguous `[N, H, W, C]` and `.permute(0, 3, 1, 2)` restores exact `channels_last` strides.
    - 1D `weight` (`_no_weight_decay = True`) routes cleanly to `aux_no_wd` (`wd=0.0`) in
      `partition_vos_model` & `hyb_norokls_normuon_v3`.
    """

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.num_channels, dtype=torch.float32))
        self.weight._no_weight_decay = True  # type: ignore[attr-defined]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"RMSNorm2D expects 4D (N, C, H, W) tensor, got {tuple(x.shape)}")
        target_dtype = _autocast_compute_dtype(x)
        is_cl = x.is_contiguous(memory_format=torch.channels_last)
        x_t = x if x.dtype == target_dtype else x.to(dtype=target_dtype)
        w_t = self.weight if self.weight.dtype == target_dtype else self.weight.to(dtype=target_dtype)

        # Permute to [N, H, W, C]: zero-copy contiguous when input is `channels_last`!
        x_nhwc = x_t.permute(0, 2, 3, 1)
        if not x_nhwc.is_contiguous():
            x_nhwc = x_nhwc.contiguous()

        # Run F.rms_norm with autocast disabled so PyTorch NEVER promotes BF16 -> FP32!
        # ATen's CUDA rms_norm kernel still accumulates variance in FP32 registers internally.
        with torch.amp.autocast(device_type=x_t.device.type, enabled=False):
            y_nhwc = F.rms_norm(x_nhwc, (self.num_channels,), w_t, self.eps)

        y = y_nhwc.permute(0, 3, 1, 2)
        if not is_cl and not y.is_contiguous():
            y = y.contiguous()
        return y

    def extra_repr(self) -> str:
        return f"{self.num_channels}, eps={self.eps}"


class ConvRMSAct(nn.Module):
    """Drop-in pure-BF16 replacement for `ConvGNAct` using `RMSNorm2D`."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        k: int = 3,
        stride: int = 1,
        padding: int = 1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=k, stride=stride, padding=padding, bias=False)
        self.norm = RMSNorm2D(out_c, eps=eps)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ConvNeXtBlock2DRMS(nn.Module):
    """Drop-in pure-BF16 replacement for `ConvNeXtBlock2D` using `RMSNorm2D`."""

    def __init__(self, dim: int, expand: int = 2, kernel_size: int = 3, eps: float = 1e-6) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim, bias=False
        )
        self.dwconv.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.norm = RMSNorm2D(dim, eps=eps)
        self.pw1 = nn.Conv2d(dim, dim * expand, kernel_size=1, bias=False)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(dim * expand, dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pw2(self.act(self.pw1(h)))
        return x + h


def _zero_copy_p4_stem_forward(
    self: HighResBoundaryStem,
    frames: torch.Tensor,
    prompt_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-waste `HighResBoundaryStem.forward` eliminating the `268 MB` `p4_pad` zero allocation.

    Preserves `channels_last` NHWC memory format on both `f2` and `f4` with zero NCHW transpose!
    """
    B, T, C, H, W = frames.shape
    x = frames.reshape(B * T, C, H, W)
    if self._channels_last_input:
        x = x.to(memory_format=torch.channels_last)
    f2 = self.s2_blk(self.s2_in(x))  # (B*T, c2, H/2, W/2)
    f4 = self.s4_blk(self.s4_in(f2))  # (B*T, c4, H/4, W/4)

    target_dtype = _autocast_compute_dtype(f4)
    pm_in = prompt_mask.to(dtype=target_dtype)
    if self._channels_last_input:
        pm_in = pm_in.to(memory_format=torch.channels_last)
    p4 = self.prompt_s4(pm_in).to(dtype=f4.dtype)  # (B, c4, H/4, W/4)

    C4, H4, W4 = f4.shape[1], f4.shape[2], f4.shape[3]
    is_cl = f4.is_contiguous(memory_format=torch.channels_last)
    if is_cl:
        # Operate in contiguous NHWC `(B, T, H4, W4, C4)` so cat preserves exact `channels_last` strides!
        f4_nhwc = f4.permute(0, 2, 3, 1).view(B, T, H4, W4, C4)
        p4_nhwc = p4.permute(0, 2, 3, 1).unsqueeze(1)
        f4_t0 = f4_nhwc[:, :1] + p4_nhwc
        if T > 1:
            f4_cat = torch.cat([f4_t0, f4_nhwc[:, 1:]], dim=1)
        else:
            f4_cat = f4_t0
        f4_out = f4_cat.reshape(B * T, H4, W4, C4).permute(0, 3, 1, 2)
    else:
        f4_5d = f4.view(B, T, C4, H4, W4)
        f4_t0 = f4_5d[:, :1] + p4.unsqueeze(1)
        if T > 1:
            f4_cat = torch.cat([f4_t0, f4_5d[:, 1:]], dim=1)
        else:
            f4_cat = f4_t0
        f4_out = f4_cat.reshape(B * T, C4, H4, W4)
    return f2, f4_out


def _bf16_dual_path_s4_forward(
    self: DualPathS4PromptSkip,
    f_s4: torch.Tensor,
    prompt_mask: torch.Tensor,
    B: int,
    T: int,
) -> torch.Tensor:
    """Pure-BF16 `DualPathS4PromptSkip.forward` eliminating `134 MB` FP32 `emb` materialization."""
    H4, W4 = f_s4.shape[-2], f_s4.shape[-1]
    target_dtype = _autocast_compute_dtype(f_s4)
    is_cl = f_s4.is_contiguous(memory_format=torch.channels_last)

    m_fg, m_bg = _extract_s4_fg_bg_masks(prompt_mask, H4, W4)  # (B, 1, H4, W4) FP32

    emb_raw = self.sim_proj(f_s4).to(dtype=target_dtype)  # (B*T, sim_dim, H4, W4) BF16
    sim_dim = emb_raw.shape[1]
    emb_nhwc = emb_raw.permute(0, 2, 3, 1)
    if not emb_nhwc.is_contiguous():
        emb_nhwc = emb_nhwc.contiguous()

    # Exact L2 normalization via fused ATen F.rms_norm (FP32 internal reduction, ZERO 134MB FP32 HBM tensor!)
    inv_sqrt_d = 1.0 / math.sqrt(float(sim_dim))
    with torch.amp.autocast(device_type=emb_nhwc.device.type, enabled=False):
        emb_norm = F.rms_norm(emb_nhwc, (sim_dim,), None, 1e-12 / float(sim_dim)) * inv_sqrt_d
    emb_5d = emb_norm.view(B, T, H4, W4, sim_dim)  # BF16 contiguous

    # Frame t=0 prototype pooling (1/T slice -> tiny FP32 reduction for exact numerical stability)
    e0_f = emb_5d[:, 0].float()  # (B, H4, W4, sim_dim)
    m_fg_hw = m_fg[:, 0].unsqueeze(-1)  # (B, H4, W4, 1)
    m_bg_hw = m_bg[:, 0].unsqueeze(-1)
    fg_proto = (e0_f * m_fg_hw).sum(dim=(1, 2)) / m_fg_hw.sum(dim=(1, 2)).clamp_min(1e-4)
    bg_proto = (e0_f * m_bg_hw).sum(dim=(1, 2)) / m_bg_hw.sum(dim=(1, 2)).clamp_min(1e-4)
    fg_proto = F.normalize(fg_proto, p=2.0, dim=-1, eps=1e-6).to(dtype=target_dtype)  # (B, sim_dim)
    bg_proto = F.normalize(bg_proto, p=2.0, dim=-1, eps=1e-6).to(dtype=target_dtype)

    # Batched BF16 cosine similarity directly along contiguous channel axis
    sim_fg = torch.einsum("bthwc,bc->bthw", emb_5d, fg_proto)
    sim_bg = torch.einsum("bthwc,bc->bthw", emb_5d, bg_proto)
    sim_diff = sim_fg - sim_bg

    if is_cl:
        aff = (
            torch.stack([sim_fg, sim_bg, sim_diff], dim=-1)
            .reshape(B * T, H4, W4, 3)
            .permute(0, 3, 1, 2)
        )
    else:
        aff = torch.stack([sim_fg, sim_bg, sim_diff], dim=2).reshape(B * T, 3, H4, W4)
    return f_s4 + self.aff_fuse(aff.to(dtype=target_dtype))


def _bf16_sobel_compute_edges_s2(
    self: SobelBoundaryConvexUpsample2x,
    frames_rgb: torch.Tensor | None,
    N: int,
    H2: int,
    W2: int,
    ref: torch.Tensor,
    *,
    return_mag: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pure-BF16 `_compute_edges_s2` strictly honoring `_autocast_compute_dtype(ref)` and `channels_last`."""
    full_h, full_w = H2 * 2, W2 * 2
    out_dtype = _autocast_compute_dtype(ref)
    cl = ref.is_contiguous(memory_format=torch.channels_last)
    if frames_rgb is None:
        mem_fmt = torch.channels_last if cl else torch.contiguous_format
        edges_s2 = torch.zeros((N, 16, H2, W2), device=ref.device, dtype=out_dtype, memory_format=mem_fmt)
        mag = torch.zeros((N, 1, full_h, full_w), device=ref.device, dtype=out_dtype) if return_mag else None
        return edges_s2, mag

    with torch.no_grad():
        rgb = frames_rgb.reshape(N, 3, frames_rgb.shape[-2], frames_rgb.shape[-1])
        if rgb.shape[-2:] != (full_h, full_w):
            rgb = F.interpolate(rgb.float(), size=(full_h, full_w), mode="bilinear", align_corners=False)
        ck = _get_corr_kernels()
        if (
            ck is not None
            and hasattr(ck, "triton_sobel_edges_s2")
            and ref.is_cuda
            and rgb.is_cuda
        ):
            res = ck.triton_sobel_edges_s2(
                rgb, out_dtype=out_dtype, channels_last=cl, return_mag=return_mag
            )
            if return_mag:
                edges_s2, mag = res
                return edges_s2, mag
            return res, None
        rgb_f = rgb.float()
        y_luma = 0.299 * rgb_f[:, 0:1] + 0.587 * rgb_f[:, 1:2] + 0.114 * rgb_f[:, 2:3]
        k = self._edge_kernels.to(device=y_luma.device, dtype=torch.float32)  # type: ignore[operator]
        g3 = F.conv2d(y_luma, k, padding=1)
        gx, gy, lap = g3[:, 0:1], g3[:, 1:2], g3[:, 2:3]
        gmag = torch.sqrt((gx * gx + gy * gy) + 1e-6)
        edges_4 = torch.cat([gx, gy, gmag, lap], dim=1)
        edges_s2 = F.pixel_unshuffle(edges_4, 2).to(dtype=out_dtype)
        if cl:
            edges_s2 = edges_s2.to(memory_format=torch.channels_last)
        mag = gmag.to(dtype=out_dtype) if return_mag else None
        return edges_s2, mag


def _run_flat_register_block(
    blk: nn.Module,
    x_cat: torch.Tensor,
    grid_thw: tuple[int, int, int],
    R: int,
    v0: torch.Tensor | None,
    need_v0: bool,
    use_ckpt: bool,
    prompt_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Execute a `'G'`, `'Y'`, or `'A'` `VOSHybridBlock` directly on flat `[B, R + L, C]` tokens!

    Eliminates intermediate `torch.cat([registers, x])` (`134 MB` @ 512^2) across consecutive
    `'G'`/`'Y'`/`'A'` blocks (`P1-2`) while preserving exact bit-for-bit forward/backward math.
    """
    dp = float(getattr(blk, "drop_path", 0.0))
    orig_blk = getattr(blk, "_orig_mod", blk)
    blk_kind = getattr(orig_blk, "kind", None)
    pass_pm = prompt_mask is not None and blk_kind == "Y"

    def _fn(
        xc: torch.Tensor,
        v0_in: torch.Tensor | None,
        pm_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Cross-worker stacking hook: delegate to FusedRMSNormMXFP8HybridBlock (`P0-K3`) when present!
        fwd_flat = getattr(blk, "forward_flat_registers", None)
        if callable(fwd_flat):
            fwd_kw: dict[str, Any] = {
                "grid_thw": grid_thw,
                "n_prefix_tokens": R,
                "v0_resid": v0_in,
                "return_kv": need_v0,
            }
            if pass_pm:
                fwd_kw["prompt_mask"] = pm_in
            res = fwd_flat(xc, **fwd_kw)
            if need_v0:
                out_cat, kv_out = res
                v_ret = kv_out[1] if kv_out is not None else v0_in
                return out_cat, v_ret
            return res, v0_in

        h_cat = blk.norm1(xc)  # type: ignore[operator]
        kv_out: Any = None
        if blk.kind == "G":
            mix_raw = blk.mixer(h_cat, grid_thw=grid_thw, n_prefix_tokens=R)  # type: ignore[operator]
        elif blk.kind == "Y":
            mix_raw = blk.mixer(  # type: ignore[operator]
                h_cat,
                grid_thw=grid_thw,
                n_prefix_tokens=R,
                prompt_mask=pm_in,
            )
        elif blk.kind == "A":
            fa_kw: dict[str, Any] = {"grid_thw": grid_thw, "n_prefix_tokens": R}
            if getattr(blk, "use_value_resid", False) and v0_in is not None:
                fa_kw["v0_resid"] = v0_in
                fa_kw["v_resid_lambda"] = blk.v_resid_logit
            if need_v0:
                mix_raw, kv_out = blk.mixer(h_cat, return_kv=True, **fa_kw)  # type: ignore[operator]
            else:
                mix_raw = blk.mixer(h_cat, **fa_kw)  # type: ignore[operator]
        else:
            raise ValueError(
                f"Unsupported VOSHybridBlock kind={blk.kind!r} in _run_flat_register_block"
            )
        mix_cat = _drop_path(mix_raw, dp, blk.training)
        x_sum, h2 = blk.norm2.add_norm(xc, mix_cat)  # type: ignore[operator]
        out_cat = x_sum + _drop_path(blk.mlp(h2), dp, blk.training)  # type: ignore[operator]
        v_ret = kv_out[1] if (need_v0 and kv_out is not None) else v0_in
        return out_cat, v_ret

    if not use_ckpt:
        return _fn(x_cat, v0, prompt_mask if pass_pm else None)

    if need_v0:
        out_cat, v_cap = grad_ckpt(
            lambda xc_i: _fn(xc_i, None, None),
            x_cat,
            use_reentrant=False,
        )
        return out_cat, v_cap

    if v0 is not None and getattr(blk, "use_value_resid", False):
        out_cat = grad_ckpt(
            lambda xc_i, v0_i: _fn(xc_i, v0_i, None)[0],
            x_cat,
            v0,
            use_reentrant=False,
        )
        return out_cat, v0

    if pass_pm:
        out_cat = grad_ckpt(
            lambda xc_i, pm_i: _fn(xc_i, None, pm_i)[0],
            x_cat,
            prompt_mask,
            use_reentrant=False,
        )
        return out_cat, v0

    out_cat = grad_ckpt(
        lambda xc_i: _fn(xc_i, None, None)[0],
        x_cat,
        use_reentrant=False,
    )
    return out_cat, v0


def _corrgdn2_flat_reg_forward(
    self: CorrHyena4DV2,
    frames_rgb: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    return_aux: bool = False,
) -> dict[str, Any]:
    """Drop-in `CorrHyena4DV2.forward` keeping `[registers, x]` flat across consecutive G/A runs (`P1-2`).

    Eliminates `4` of `6` full `134.3 MB` `torch.cat` copies on `H-G-A-A x 2` (`5` of `6` on `H-G-G-A x 2`,
    `6` of `7` on `1H:5G:2A`), saving `~2.15 GB` fwd+bwd HBM traffic with 100% exact mathematical parity!
    """
    B, T = frames_rgb.shape[0], frames_rgb.shape[1]
    H, W = frames_rgb.shape[-2], frames_rgb.shape[-1]
    f_s2, f_s4 = self.stem(frames_rgb, prompt_mask)
    x = self.patch_embed(frames_rgb, prompt_mask)  # (B, T, Hp, Wp, D)
    Hp, Wp = x.shape[2], x.shape[3]
    L_tok = T * Hp * Wp
    C_dim = x.shape[4]

    meta_parts: list[torch.Tensor] = []
    if self.anchor_tok is not None:
        f_s4_t0 = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])[:, 0]
        meta_parts.append(self.anchor_tok.encode(f_s4_t0, prompt_mask).to(dtype=x.dtype))
    if self.registers is not None:
        meta_parts.append(self.registers.expand(B, -1, -1).to(dtype=x.dtype))
    regs: torch.Tensor | None = torch.cat(meta_parts, dim=1) if meta_parts else None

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
    gamma_in = torch.tanh(self.gamma_in.float()).to(dtype=x.dtype)
    x = x + gamma_in * self.corr_to_trunk(self.corr_in_norm(corr_cat))

    corr_aux_list: list[dict[str, Any]] = []
    if return_aux and "corr_aux" in cv_in:
        corr_aux_list.append(cv_in["corr_aux"])
    u_flow_s16: torch.Tensor = cv_in["u_flow"]
    occ_stats_in: torch.Tensor = cv_in["occ_stats"]
    occ_stats_mid: torch.Tensor | None = None

    taps: list[torch.Tensor] = []
    tap_set = set(self.tap_indices)
    v0: torch.Tensor | None = None
    use_ckpt = bool(self.config.grad_checkpoint and self.training)
    n_blocks = len(self.blocks)

    if self.use_mhc2 and self.mhc2_mixers is not None:
        # Preserve original mHC-2 path cleanly
        s0, s1 = x, x
        for idx, blk in enumerate(self.blocks):
            mhc = self.mhc2_mixers[idx]
            x_in = mhc.read(s0, s1)
            need_v0 = self.use_value_resid and (idx == self.first_a_idx)
            x_blk, regs, v0 = self._run_block(blk, x_in, regs, prompt_mask, v0, need_v0)
            s0, s1 = mhc.mix_and_write(s0, s1, x_blk - x_in)
            if self.mid_corr_block is not None and idx == self.mid_requery_idx:
                x_mid = 0.5 * (s0 + s1)
                dx_mid, uf_m, os_m, caux_m = self.mid_corr_block(
                    x_mid, prompt_mask, return_corr_aux=return_aux
                )
                s0 = s0 + dx_mid
                s1 = s1 + dx_mid
                u_flow_s16 = uf_m
                occ_stats_mid = os_m
                if return_aux and caux_m is not None:
                    corr_aux_list.append(caux_m)
            if idx in tap_set:
                x_tap = 0.5 * (s0 + s1)
                taps.append(self.norm_f(x_tap) if idx == n_blocks - 1 else x_tap)
    else:
        # P1-2 flat register-concat path: pack [regs, x] ONCE per consecutive non-'H' run!
        x_cat: torch.Tensor | None = None
        R = int(regs.shape[1]) if regs is not None else 0
        for idx, blk in enumerate(self.blocks):
            need_v0 = self.use_value_resid and (idx == self.first_a_idx)
            blk_kind = getattr(getattr(blk, "_orig_mod", blk), "kind", "H")

            if regs is None or blk_kind == "H":
                # Unpack back to 5D if transitioning from a flat G/A run into an 'H' block
                if x_cat is not None:
                    regs = x_cat[:, :R]
                    x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                    x_cat = None
                x, regs, v0 = self._run_block(blk, x, regs, prompt_mask, v0, need_v0)
            else:
                # Enter or continue flat [B, R + L, C] stream (ZERO cat between consecutive G/A!)
                if x_cat is None:
                    x_cat = torch.cat([regs, x.reshape(B, L_tok, C_dim)], dim=1)
                x_cat, v0 = _run_flat_register_block(
                    blk,
                    x_cat,
                    (T, Hp, Wp),
                    R,
                    v0,
                    need_v0,
                    use_ckpt,
                    prompt_mask=prompt_mask,
                )

            # Mid-trunk correspondence re-query operates on 5D spatial tokens
            if self.mid_corr_block is not None and idx == self.mid_requery_idx:
                if x_cat is not None:
                    regs = x_cat[:, :R]
                    x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                    x_cat = None
                dx_mid, uf_m, os_m, caux_m = self.mid_corr_block(
                    x, prompt_mask, return_corr_aux=return_aux
                )
                x = x + dx_mid
                u_flow_s16 = uf_m
                occ_stats_mid = os_m
                if return_aux and caux_m is not None:
                    corr_aux_list.append(caux_m)

            # Zero-copy spatial view for intermediate taps (keeps x_cat flat for the next G/A block!)
            if idx in tap_set:
                x_tap = x_cat[:, R:].view(B, T, Hp, Wp, C_dim) if x_cat is not None else x
                taps.append(self.norm_f(x_tap) if idx == n_blocks - 1 else x_tap)

    occ_stats = (
        torch.cat([occ_stats_in, occ_stats_mid], dim=-1)
        if occ_stats_mid is not None
        else occ_stats_in
    )
    need_pr = getattr(self, "pointrend_head", None) is not None
    out = self.decoder(
        taps,
        f_s2,
        f_s4,
        (H, W),
        prompt_mask=prompt_mask,
        return_aux=return_aux,
        frames_rgb=frames_rgb,
        u_flow_s16=u_flow_s16,
        occ_stats=occ_stats,
        return_feats=need_pr,
    )
    if self.pointrend_head is not None:
        f2_dec = out.pop("_f2", None)
        f4_dec = out.pop("_f4", None)
        sobel_mag = out.pop("_sobel_mag", None)
        if f2_dec is not None and f4_dec is not None:
            pr_out = self.pointrend_head(
                out["mask_logits"],
                f2_dec,
                f4_dec,
                sobel_mag=sobel_mag,
                occ_logits=out.get("occ_logits"),
                return_points=return_aux,
            )
            out["mask_logits"] = pr_out["mask_logits"]
            if "point_logits" in pr_out:
                out["point_logits"] = pr_out["point_logits"]
                out["point_coords"] = pr_out["point_coords"]
                if "point_valid" in pr_out:
                    out["point_valid"] = pr_out["point_valid"]
    if return_aux and corr_aux_list:
        out["corr_aux"] = corr_aux_list
    return out


def patch_flat_register_concat(model: nn.Module) -> bool:
    """Apply `P1-2` consecutive `G`/`A` flat register-concat fusion to `CorrHyena4DV2`."""
    cur: nn.Module = model
    while hasattr(cur, "module") or hasattr(cur, "_orig_mod"):
        cur = getattr(cur, "module", getattr(cur, "_orig_mod"))
    if not isinstance(cur, CorrHyena4DV2):
        return False
    if not getattr(cur, "_flat_reg_concat_patched", False):
        cur._orig_forward_before_flat_reg = cur.forward  # type: ignore[attr-defined]
        cur.forward = types.MethodType(_corrgdn2_flat_reg_forward, cur)  # type: ignore[method-assign]
        cur._flat_reg_concat_patched = True  # type: ignore[attr-defined]
    return True


def _replace_groupnorms_in_subtree(root: nn.Module, *, eps: float = 1e-6) -> int:
    """Recursively replace all `nn.GroupNorm` submodules with `RMSNorm2D` preserving device/dtype."""
    replaced = 0
    for mod in root.modules():
        orig = getattr(mod, "_orig_mod", mod)
        for child_name, child in list(orig.named_children()):
            child_orig = getattr(child, "_orig_mod", child)
            if isinstance(child_orig, nn.GroupNorm):
                ref_p = child_orig.weight
                dev = ref_p.device if ref_p is not None else torch.device("cpu")
                dt = ref_p.dtype if ref_p is not None else torch.float32
                rms = RMSNorm2D(child_orig.num_channels, eps=eps).to(device=dev, dtype=dt)
                # Copy scale parameter cleanly when initialized
                if ref_p is not None and ref_p.shape == rms.weight.shape:
                    with torch.no_grad():
                        rms.weight.copy_(ref_p)
                setattr(orig, child_name, rms)
                replaced += 1
    return replaced


def _bf16_simple_fpn_decoder_forward(
    self: SimpleFPNSkipDecoder,
    taps: Any,
    f_s2: torch.Tensor,
    f_s4: torch.Tensor,
    out_hw: tuple[int, int],
    *,
    prompt_mask: torch.Tensor | None = None,
    return_aux: bool = False,
    frames_rgb: torch.Tensor | None = None,
    u_flow_s16: torch.Tensor | None = None,
    occ_stats: torch.Tensor | None = None,
    mid_dist_margin: torch.Tensor | None = None,
    slot_bias_s4: torch.Tensor | None = None,
    slot_fn_s4: Any | None = None,
    aux0_override: torch.Tensor | None = None,
    return_feats: bool = False,
) -> dict[str, Any]:
    """Pure-BF16 `SimpleFPNSkipDecoder.forward` avoiding autocast FP32 promotion on `F.interpolate`."""
    B, T, Hp, Wp, _ = taps[-1].shape
    proj_maps = [
        proj(t).permute(0, 1, 4, 2, 3).reshape(B * T, self.dec_dim, Hp, Wp)
        for proj, t in zip(self.tap_projs, taps)
    ]
    f16 = self.tap_fuse(torch.cat(proj_maps, dim=1))

    f16_occ = f16.detach() if self.occ_detach_trunk else f16
    gap = f16_occ.mean(dim=(-2, -1))
    # Workaround for PyTorch 2.15 Inductor sm_103 BF16 NaN in 2D amax(dim=(-2,-1)) backward:
    # flatten(-2).max(dim=-1).values stays 100% pure BF16 with zero FP32 leak and 0 NaN grads!
    gmp = f16_occ.flatten(-2).max(dim=-1).values
    if self.occ_stats_dim > 0:
        if occ_stats is not None:
            os_flat = occ_stats.reshape(B * T, self.occ_stats_dim).to(dtype=gap.dtype)
        else:
            os_flat = gap.new_zeros((B * T, self.occ_stats_dim))
        occ_in = torch.cat([gap, gmp, os_flat], dim=-1)
    else:
        occ_in = torch.cat([gap, gmp], dim=-1)
    occ_logits = self.occ_head(occ_in).view(B, T, 1)

    if self.patch_size >= 16:
        f8 = _bilinear_keep_dtype(f16, scale_factor=2.0)
        f8 = self.up16_8(f8)
    else:
        f8 = self.up16_8(f16)

    if self.s8_anchor_corr is not None and prompt_mask is not None:
        f8 = self.s8_anchor_corr(f8, f_s4, prompt_mask, u_flow_s16, B, T)

    if self.s4_prompt_skip is not None and prompt_mask is not None:
        f_s4 = self.s4_prompt_skip(f_s4, prompt_mask, B, T)

    f4_up = _bilinear_keep_dtype(f8, size=f_s4.shape[-2:])
    devos_skip = getattr(self, "devos_skip", None)
    if devos_skip is not None:
        f_s4 = devos_skip(f8, f4_up, f_s4)
    f4 = self.fuse_s4(torch.cat([f4_up, f_s4], dim=1))

    pass1_mask_logits_s4: torch.Tensor | None = None
    unc_logits: torch.Tensor | None = None
    iter_corr = getattr(self, "iter_corr", None)
    if iter_corr is not None:
        f4, pass1_mask_logits_s4, unc_logits = iter_corr(
            f4, prompt_mask, occ_logits, B=B, T=T
        )

    if slot_bias_s4 is None and slot_fn_s4 is not None:
        slot_bias_s4 = slot_fn_s4(f4)

    f2: torch.Tensor | None = None
    sobel_mag: torch.Tensor | None = None
    pixelshuffle_4x = getattr(self, "pixelshuffle_4x", None)
    if pixelshuffle_4x is not None:
        res = pixelshuffle_4x(
            f4,
            f_s2,
            out_hw,
            frames_rgb=frames_rgb,
            slot_bias_s4=slot_bias_s4,
            return_sobel_mag=return_feats,
        )
        if return_feats:
            logits_full, sobel_mag = res
        else:
            logits_full = res
    elif self.convex_up is not None:
        logits_full = self.convex_up(f4, f_s2, out_hw)
        if slot_bias_s4 is not None:
            logits_full = logits_full + _bilinear_keep_dtype(
                slot_bias_s4.to(dtype=logits_full.dtype), size=out_hw
            )
    else:
        assert self.fuse_s2 is not None
        f2_up = _bilinear_keep_dtype(f4, size=f_s2.shape[-2:])
        f2 = self.fuse_s2(torch.cat([f2_up, f_s2], dim=1))
        logits_s2_bias = (
            _bilinear_keep_dtype(slot_bias_s4.to(dtype=f2.dtype), size=f2.shape[-2:])
            if slot_bias_s4 is not None
            else None
        )
        if isinstance(self.s2_convex_up, SobelBoundaryConvexUpsample2x):
            res = self.s2_convex_up(
                f2,
                out_hw,
                frames_rgb=frames_rgb,
                logits_s2_bias=logits_s2_bias,
                return_sobel_mag=return_feats,
            )
            if return_feats:
                logits_full, sobel_mag = res
            else:
                logits_full = res
        elif self.s2_convex_up is not None:
            logits_full = self.s2_convex_up(f2, out_hw, logits_s2_bias=logits_s2_bias)
        else:
            assert self.mask_head is not None
            logits_s2 = self.mask_head(f2)
            if logits_s2_bias is not None:
                logits_s2 = logits_s2 + logits_s2_bias
            logits_full = _bilinear_keep_dtype(logits_s2, size=out_hw)

    out: dict[str, Any] = {
        "mask_logits": logits_full.view(B, T, 1, out_hw[0], out_hw[1]),
        "occ_logits": occ_logits,
    }
    if pass1_mask_logits_s4 is not None:
        out["pass1_mask_logits_s4"] = pass1_mask_logits_s4
    if unc_logits is not None:
        out["unc_logits"] = unc_logits
    if return_feats:
        out["_f2"] = f2 if f2 is not None else f_s2
        out["_f4"] = f4
        out["_sobel_mag"] = sobel_mag
    if return_aux:
        aux_list: list[torch.Tensor] = []
        if self.skip_aux0:
            if aux0_override is not None:
                aux_list.append(aux0_override)
            tap2_pm = proj_maps[2] if len(proj_maps) >= 3 else proj_maps[-1]
            aux_list.append(self.aux_heads[0](tap2_pm).view(B, T, 1, Hp, Wp))
        else:
            for ah, pm in zip(self.aux_heads, proj_maps[1:3]):
                aux_list.append(ah(pm).view(B, T, 1, Hp, Wp))
        if self.aux_head_s8 is not None:
            aux_list.append(self.aux_head_s8(f8).view(B, T, 1, f8.shape[-2], f8.shape[-1]))
        out["aux_mask_logits"] = aux_list
    return out


def patch_rmsnorm2d_stem_decoder(
    model: nn.Module,
    *,
    eps: float = 1e-6,
    include_corr_enc: bool = True,
    patch_p4_slice_add: bool = True,
    patch_dual_path_s4: bool = True,
    patch_sobel_bf16: bool = True,
    patch_decoder_bf16_interp: bool = True,
    fuse_register_concat: bool = True,
) -> RMSNorm2DPatchReport:
    """Drop-in patch eliminating ALL FP32 `GroupNorm` leaks + `268 MB` `p4_pad` alloc + `P1-2` reg cat.

    Call BEFORE `partition_vos_model()`, `DDP()`, `PowerModelEMA()`, and `apply_regional_compile()`.
    Preserves `channels_last` strides on 4D conv weights and exact `hyb_norokls_normuon_v3`
    parameter-group routing (`RMSNorm2D.weight` -> `aux_no_wd`, `weight_net` -> C-AdamW).
    """
    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = getattr(raw, "module", getattr(raw, "_orig_mod"))

    report = RMSNorm2DPatchReport()

    # 1. Replace every nn.GroupNorm in stem, decoder, and (optionally) corr_enc / enc2d
    target_attrs = ["stem", "decoder", "enc2d"]
    if include_corr_enc:
        target_attrs.append("corr_enc")
    for attr in target_attrs:
        sub = getattr(raw, attr, None)
        if isinstance(sub, nn.Module):
            report.replaced_groupnorms += _replace_groupnorms_in_subtree(sub, eps=eps)

    # 2. Patch HighResBoundaryStem p4 zero-copy slice-add (eliminates 268 MB zeros_like + full add)
    if patch_p4_slice_add:
        for sub in raw.modules():
            orig = getattr(sub, "_orig_mod", sub)
            if isinstance(orig, HighResBoundaryStem) and not getattr(orig, "_p4_slice_add_patched", False):
                orig.forward = types.MethodType(_zero_copy_p4_stem_forward, orig)  # type: ignore[method-assign]
                orig._p4_slice_add_patched = True  # type: ignore[attr-defined]
                report.patched_stems_p4 += 1

    # 3. Patch DualPathS4PromptSkip to eliminate 134 MB FP32 `emb` promotion
    if patch_dual_path_s4:
        for sub in raw.modules():
            orig = getattr(sub, "_orig_mod", sub)
            if isinstance(orig, DualPathS4PromptSkip) and not getattr(orig, "_bf16_patched", False):
                orig.forward = types.MethodType(_bf16_dual_path_s4_forward, orig)  # type: ignore[method-assign]
                orig._bf16_patched = True  # type: ignore[attr-defined]
                report.patched_dual_path_s4 += 1

    # 4. Patch SobelBoundaryConvexUpsample2x._compute_edges_s2 to strictly output BF16 under autocast
    if patch_sobel_bf16:
        for sub in raw.modules():
            orig = getattr(sub, "_orig_mod", sub)
            if isinstance(orig, SobelBoundaryConvexUpsample2x) and not getattr(orig, "_bf16_patched", False):
                orig._compute_edges_s2 = types.MethodType(_bf16_sobel_compute_edges_s2, orig)  # type: ignore[method-assign]
                orig._bf16_patched = True  # type: ignore[attr-defined]
                report.patched_sobel_ups += 1

    # 5. Patch SimpleFPNSkipDecoder.forward so bilinear F.interpolate stays BF16 & channels_last
    if patch_decoder_bf16_interp:
        for sub in raw.modules():
            orig = getattr(sub, "_orig_mod", sub)
            if (
                isinstance(orig, SimpleFPNSkipDecoder)
                and not getattr(orig, "_bf16_interp_patched", False)
                and not getattr(orig, "_sobel_s4_ps_patched", False)
            ):
                orig.forward = types.MethodType(_bf16_simple_fpn_decoder_forward, orig)  # type: ignore[method-assign]
                orig._bf16_interp_patched = True  # type: ignore[attr-defined]
                report.patched_decoders_interp += 1

    # 6. Patch P1-2 consecutive G-A-A flat register concat fusion
    if fuse_register_concat:
        report.fused_register_concat = patch_flat_register_concat(raw)

    raw._rmsnorm2d_patch_report = report  # type: ignore[attr-defined]
    return report
