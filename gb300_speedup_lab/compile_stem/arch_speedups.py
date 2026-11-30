"""W4 Architecture Speedup Pack (`Milestone 3`):
  1. `AsymKVFlashAttention3D` / `patch_asymkv_fa3d`: Prompt-full (`32x32` `t=0`) +
     `2x2`-pooled (`16x16` `t>0`) KV compression (`L_kv=2,824`, `M_kv=11,296 % 32 == 0` @ `B=4, 512^2`),
     exact `2D-Spatial-RoPE` FOV alignment, `ResFormer v0_resid` & `MXFP8` & `NorOKLS(2048)` parity.
  2. `LeanS4BoundaryStem` + `SobelS4PixelShuffle4x` / `patch_sobel_s4_pixelshuffle4x`:
     Zero `256^2` `3x3` convs in stem & decoder; fuses `pixel_unshuffle(2)` `s2` + `pixel_unshuffle(4)`
     BF16 Triton Sobel edges at `128x128` (`s=4`) with zero-init `pixel_shuffle(4)` + coarse bilinear residual.
  3. `2H:4G:2A` (`3:1` Linear:FA) & `1H:5G:2A` builders/patchers (`~396.80M`, `48` Tier-1 mats,
     exact `1.0000x` 8-GPU ZeRO-1 sharding parity) + `check_zero1_sharding_parity`.

Strict read-only imports from `second_opt` (`b300_400m_scratch/src`).
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import (
    ConvNeXtBlock2DRMS,
    ConvRMSAct,
    RMSNorm2D,
    _bilinear_keep_dtype,
    patch_rmsnorm2d_stem_decoder,
)
from second_opt.distributed import build_sharding_plan
from second_opt.vos import models as _vos_models
from second_opt.vos.attention_3d import (
    FlashAttention3D,
    _HAS_TRITON as _ATTN_HAS_TRITON,
    _apply_norm_and_3d_rope,
    build_3d_rope_cos_sin,
)
from second_opt.vos.models import (
    SimpleFPNSkipDecoder,
    VOS_PRESETS,
    _autocast_compute_dtype,
    _get_corr_kernels,
    build_vos_model,
    partition_vos_model,
)

PATTERN_2H4G2A: tuple[str, ...] = ("H", "G", "G", "A", "H", "G", "G", "A")
PATTERN_1H5G2A: tuple[str, ...] = ("H", "G", "G", "A", "G", "G", "G", "A")


# =============================================================================
# 1. AsymKV-FA3D (Prompt-Full 32x32 t=0 + 2x2-Pooled 16x16 t>0 KV Compression)
# =============================================================================


class AsymKVFlashAttention3D(FlashAttention3D):
    """Asymmetric-KV `FlashAttention3D` subclass preserving exact `wq/wk/wv/wo` & `NorOKLS` parity.

    - Queries `Q` stay at 100% full spatial resolution `(T, H, W)` (`L_q = R + T*H*W`).
    - Keys & Values pre-pool `x` BEFORE `wk`/`wv`:
        * Prefix tokens (`R`, e.g. 8) and ALL `t=0` prompt-frame tokens (`H*W = 1,024`) stay FULL res.
        * Propagated frames `t=1..T-1` are spatially `2x2`-pooled (`avg_pool2d` or learnable `dw_pool`)
          to `(H_kv, W_kv) = (H//2, W//2)` (`16x16 = 256` tokens/frame).
      At `512^2 T=8 R=8`: `L_kv = 8 + 1024 + 7*256 = 2,824`, `B=4 -> M_kv = 11,296` (`% 32 == 0`!).
      At `384^2 T=8 R=8`: `L_kv = 8 + 576 + 7*144 = 1,592`, `B=4 -> M_kv = 6,368` (`% 32 == 0`!).
      At `512^2 T=16 R=8`: `L_kv = 8 + 1024 + 15*256 = 4,872`, `B=4 -> M_kv = 19,488` (`% 32 == 0`!).
    - Applies exact FOV-aligned `2D-Spatial-RoPE` to `K` (`t=0` at `(H,W)`, `t>0` at `(H_kv,W_kv)`).
    - 100% compatible with `ResFormer v0_resid` (`[B, L_kv, H_kv, D]`), `FP8Linear` (`MXFP8`),
      `partition_vos_model`, `eval_eager_guard` (`_asym_rope_tables` snapshot/restore), and odd
      variable-aspect validation resolutions (`ceil_mode=True` / replicate pad).
    """

    def __init__(
        self,
        d_model: int,
        *,
        pool_mode: str = "avg",
        **kwargs: Any,
    ) -> None:
        super().__init__(d_model, **kwargs)
        self._init_asym_kv(pool_mode=pool_mode)

    def _init_asym_kv(self, *, pool_mode: str = "avg") -> None:
        pm = str(pool_mode).strip().lower()
        if pm not in ("avg", "dwconv"):
            raise ValueError(f"Unsupported pool_mode={pool_mode!r}; expected 'avg' or 'dwconv'")
        self.pool_mode: str = pm
        # Guard against full-L fused shared QKV (`P0-K3`) bypassing AsymKV 2x2 KV pooling!
        self._skip_fused_shared_qkv: bool = True
        self._asym_rope_tables: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        if pm == "dwconv":
            dev = self.wq.weight.device
            dt = self.wq.weight.dtype
            # Named `dw_pool` -> already excluded from `aux_conv_normuon` (`optimizers/common.py:982`)!
            dw = nn.Conv2d(self.d_in, self.d_in, kernel_size=2, stride=2, groups=self.d_in, bias=False)
            with torch.no_grad():
                dw.weight.fill_(0.25)  # Exact average pool at step 0
            dw.weight._no_weight_decay = True  # type: ignore[attr-defined]
            dw = dw.to(device=dev, dtype=dt)
            dw.weight.data = dw.weight.data.to(memory_format=torch.channels_last)
            self.dw_pool: nn.Conv2d | None = dw
        else:
            self.register_module("dw_pool", None)

    @classmethod
    def from_flash_attention_3d(
        cls,
        attn: FlashAttention3D,
        *,
        pool_mode: str = "avg",
    ) -> "AsymKVFlashAttention3D":
        """Wrap an existing `FlashAttention3D` in-place preserving exact parameter objects & buffers."""
        if isinstance(attn, cls):
            return attn
        mod = cls.__new__(cls)
        nn.Module.__init__(mod)
        # Copy all non-module attributes, parameters, buffers, and child modules verbatim
        for k, v in attn.__dict__.items():
            if k in ("_parameters", "_buffers", "_modules", "_non_persistent_buffers_set"):
                continue
            setattr(mod, k, v)
        mod._parameters = dict(attn._parameters)
        mod._buffers = dict(attn._buffers)
        mod._modules = dict(attn._modules)
        mod._non_persistent_buffers_set = set(attn._non_persistent_buffers_set)
        mod._init_asym_kv(pool_mode=pool_mode)
        return mod

    def _get_asym_kv_rope(
        self,
        thw: tuple[int, int, int],
        kv_hw: tuple[int, int],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build cached `(cos_k, sin_k)` matching `[t=0 @ (H, W), t=1..T-1 @ (H_kv, W_kv)]`."""
        T, H, W = thw
        H_kv, W_kv = kv_hw
        eff_ref_hw = self._rope_ref_hw if getattr(self, "_fov_norm_rope", False) else None
        key = (T, H, W, H_kv, W_kv, eff_ref_hw, device.type, device.index)
        cached = self._asym_rope_tables.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False), torch.no_grad():
            cos_q, sin_q = self._get_rope((T, H, W), device, t_offset=0)
            n_t0 = H * W
            cos_t0 = cos_q[:n_t0]
            sin_t0 = sin_q[:n_t0]
            # Always map pooled (H_kv, W_kv) onto the exact same spatial FOV as (H, W)
            rest_ref_hw = eff_ref_hw if eff_ref_hw is not None else (H, W)
            cos_rest, sin_rest = build_3d_rope_cos_sin(
                (T - 1, H_kv, W_kv),
                self.head_dim,
                rope_dims=self.rope_dims,
                rope_mode=self.rope_mode,
                rope_theta=self.rope_theta,
                temporal_theta=self.temporal_theta,
                temporal_rope=self.temporal_rope,
                t_offset=1,
                ref_hw=rest_ref_hw,
                device=device,
            )
            cos_k = torch.cat([cos_t0, cos_rest], dim=0).contiguous()
            sin_k = torch.cat([sin_t0, sin_rest], dim=0).contiguous()
        self._asym_rope_tables[key] = (cos_k, sin_k)
        return cos_k, sin_k

    def _pool_rest_frames(self, x_rest: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """Spacially `2x2`-pool propagated frames `x_rest: [B, T-1, H, W, C]` -> `([B, (T-1)*H_kv*W_kv, C], H_kv, W_kv)`."""
        B, Tm1, H, W, C = x_rest.shape
        x4 = x_rest.reshape(B * Tm1, H, W, C).permute(0, 3, 1, 2)  # (N, C, H, W) channels_last
        if self.dw_pool is not None:
            pad_h = H % 2
            pad_w = W % 2
            if pad_h or pad_w:
                x4 = F.pad(x4, (0, pad_w, 0, pad_h), mode="replicate")
            y4 = self.dw_pool(x4)
        else:
            if (H % 2 == 0) and (W % 2 == 0):
                y4 = F.avg_pool2d(x4, kernel_size=2, stride=2)
            else:
                y4 = F.avg_pool2d(x4, kernel_size=2, stride=2, ceil_mode=True)
        H_kv, W_kv = int(y4.shape[-2]), int(y4.shape[-1])
        y_flat = y4.permute(0, 2, 3, 1).reshape(B, Tm1 * H_kv * W_kv, C)
        return y_flat, H_kv, W_kv

    def forward(
        self,
        x: torch.Tensor,
        *,
        grid_thw: tuple[int, int, int] | None = None,
        is_causal: bool | None = None,
        attn_mask: torch.Tensor | None = None,
        n_prefix_tokens: int = 0,
        external_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
        v0_resid: torch.Tensor | None = None,
        v_resid_lambda: torch.Tensor | float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        is_5d = x.ndim == 5
        if is_5d:
            B, T, H, W, C_in = x.shape
            L = T * H * W
            x_flat = x.reshape(B, L, C_in)
            thw: tuple[int, int, int] | None = (T, H, W)
        elif x.ndim == 3:
            B, L, C_in = x.shape
            thw = grid_thw
            x_flat = x
        else:
            raise ValueError(f"Expected 5D [B, T, H, W, C] or 3D [B, L, C], got {tuple(x.shape)}")

        causal_flag = self.is_causal if is_causal is None else bool(is_causal)

        # Fall back to exact base full-res FA3D when T<=1, degenerate spatial grid, external_kv, or causal
        if (
            external_kv is not None
            or thw is None
            or thw[0] <= 1
            or thw[1] < 2
            or thw[2] < 2
            or causal_flag
            or attn_mask is not None
        ):
            return super().forward(
                x,
                grid_thw=grid_thw,
                is_causal=is_causal,
                attn_mask=attn_mask,
                n_prefix_tokens=n_prefix_tokens,
                external_kv=external_kv,
                return_kv=return_kv,
                v0_resid=v0_resid,
                v_resid_lambda=v_resid_lambda,
            )

        if C_in != self.d_in:
            raise ValueError(f"Expected input channels C_in={self.d_in}, got {C_in}")
        T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
        R = int(n_prefix_tokens)
        if L != R + T * H * W:
            raise ValueError(f"L={L} does not match n_prefix_tokens={R} + grid_thw={thw}")
        if self.wk is None or self.wv is None:
            raise ValueError("external_kv=(k, v) is required when has_kv_proj=False")

        use_triton = (self.backend != "pytorch") and _ATTN_HAS_TRITON and x_flat.is_cuda

        # 1. Full-resolution queries Q: [B, L_q, H_q, D]
        q = self.wq(x_flat).view(B, L, self.n_heads, self.head_dim)

        # 2. Build Asymmetric-KV input: [prefix(R), t=0 full(H*W), t=1..T-1 2x2-pooled((T-1)*H_kv*W_kv)]
        x_sp = (x_flat[:, R:] if R > 0 else x_flat).view(B, T, H, W, C_in)
        x_t0 = x_sp[:, 0].reshape(B, H * W, C_in)
        x_rest_pooled, H_kv, W_kv = self._pool_rest_frames(x_sp[:, 1:])
        if R > 0:
            x_kv = torch.cat([x_flat[:, :R], x_t0, x_rest_pooled], dim=1).contiguous()
        else:
            x_kv = torch.cat([x_t0, x_rest_pooled], dim=1).contiguous()
        L_kv = int(x_kv.shape[1])

        # 3. Pre-pooled MXFP8-aligned wk / wv projections (2.90x fewer FLOPs!)
        k = self.wk(x_kv).view(B, L_kv, self.n_kv_heads, self.head_dim)
        v = self.wv(x_kv).view(B, L_kv, self.n_kv_heads, self.head_dim)

        # 4. QK-Norm + FOV-aligned 2D-Spatial-RoPE
        if self.use_3d_rope:
            cos_q, sin_q = self._get_rope((T, H, W), x_flat.device, t_offset=0)
            cos_k, sin_k = self._get_asym_kv_rope((T, H, W), (H_kv, W_kv), x_flat.device)
            q = _apply_norm_and_3d_rope(q, self.q_norm_w, cos_q, sin_q, self.rms_norm_eps, use_triton, R)
            k = _apply_norm_and_3d_rope(k, self.k_norm_w, cos_k, sin_k, self.rms_norm_eps, use_triton, R)
        elif self.use_qk_norm:
            q = _apply_norm_and_3d_rope(q, self.q_norm_w, None, None, self.rms_norm_eps, use_triton)
            k = _apply_norm_and_3d_rope(k, self.k_norm_w, None, None, self.rms_norm_eps, use_triton)

        # 5. Exact ResFormer v0_resid compatibility (both v and v0_resid have shape [B, L_kv, H_kv, D])
        if v0_resid is not None:
            if v_resid_lambda is None:
                v = (0.5 * v.float() + 0.5 * v0_resid.float()).to(v.dtype)
            else:
                if isinstance(v_resid_lambda, torch.Tensor):
                    lam = torch.sigmoid(v_resid_lambda.float())
                    if lam.ndim == 0:
                        lam = lam.view(1, 1, 1, 1)
                    elif lam.ndim == 1:
                        if lam.shape[0] == self.n_kv_heads:
                            lam = lam.view(1, 1, self.n_kv_heads, 1)
                        elif lam.shape[0] == 1:
                            lam = lam.view(1, 1, 1, 1)
                        else:
                            raise ValueError(
                                f"v_resid_lambda 1D length {lam.shape[0]} must be 1 or n_kv_heads={self.n_kv_heads}"
                            )
                else:
                    lam = torch.sigmoid(
                        torch.tensor(float(v_resid_lambda), device=v.device, dtype=torch.float32)
                    ).view(1, 1, 1, 1)
                v = ((1.0 - lam) * v.float() + lam * v0_resid.float()).to(v.dtype)

        # 6. Native cuDNN Blackwell FlashAttention with L_q != L_kv (2.90x fewer SDPA FLOPs!)
        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=None,
            is_causal=False,
            enable_gqa=self.enable_gqa,
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, L, self.d_attn)
        out = self.wo(attn_out) if self.wo is not None else attn_out
        if is_5d:
            out_dim = self.d_model if self.wo is not None else self.d_attn
            out = out.view(B, T, H, W, out_dim)
        if return_kv:
            return out, (k, v)
        return out


def patch_asymkv_fa3d(
    model: nn.Module,
    *,
    pool_mode: str = "avg",
) -> int:
    """Replace every `FlashAttention3D` block mixer in `model` with `AsymKVFlashAttention3D`.

    Call BEFORE `convert_vos_trunk_to_fp8()` and `partition_vos_model()`.
    Preserves exact `wq/wk/wv/wo` parameter objects, `ResFormer v0_resid`, and `1.0000x` ZeRO-1 sharding.
    """
    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = getattr(raw, "module", getattr(raw, "_orig_mod"))

    replaced = 0
    for mod in raw.modules():
        orig = getattr(mod, "_orig_mod", mod)
        for child_name, child in list(orig.named_children()):
            if type(child) is FlashAttention3D:
                asym = AsymKVFlashAttention3D.from_flash_attention_3d(child, pool_mode=pool_mode)
                setattr(orig, child_name, asym)
                replaced += 1
    return replaced


# =============================================================================
# 2. SobelS4PixelShuffle4x (Zero 256^2 Convs in Stem & Decoder)
# =============================================================================


class LeanS4BoundaryStem(nn.Module):
    """Lean high-res stem eliminating `s2_blk` (`256^2` ConvNeXt) and halving `c2: 64 -> 32`.

    Pure BF16 (`RMSNorm2D`), `channels_last`-preserving, zero-copy `p4` slice-add.
    """

    def __init__(self, c2: int = 32, c4: int = 128, eps: float = 1e-6) -> None:
        super().__init__()
        self.c2 = int(c2)
        self.c4 = int(c4)
        self.s2_in = ConvRMSAct(3, self.c2, k=3, stride=2, padding=1, eps=eps)
        self.s4_in = ConvRMSAct(self.c2, self.c4, k=3, stride=2, padding=1, eps=eps)
        self.s4_blk = ConvNeXtBlock2DRMS(self.c4, expand=2, eps=eps)
        self.prompt_s4 = nn.Sequential(
            nn.Conv2d(1, self.c4 // 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(self.c4 // 2, self.c4, kernel_size=3, stride=2, padding=1, bias=False),
        )
        self._channels_last_input = False

    def forward(
        self, frames: torch.Tensor, prompt_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C, H, W = frames.shape
        x = frames.reshape(B * T, C, H, W)
        if self._channels_last_input:
            x = x.to(memory_format=torch.channels_last)
        f2 = self.s2_in(x)  # (B*T, c2=32, H/2, W/2) — NO 256^2 ConvNeXt block!
        f4 = self.s4_blk(self.s4_in(f2))  # (B*T, c4, H/4, W/4)

        target_dtype = _autocast_compute_dtype(f4)
        pm_in = prompt_mask.to(dtype=target_dtype)
        if self._channels_last_input:
            pm_in = pm_in.to(memory_format=torch.channels_last)
        p4 = self.prompt_s4(pm_in).to(dtype=f4.dtype)

        C4, H4, W4 = f4.shape[1], f4.shape[2], f4.shape[3]
        if f4.is_contiguous(memory_format=torch.channels_last):
            f4_nhwc = f4.permute(0, 2, 3, 1).view(B, T, H4, W4, C4)
            p4_nhwc = p4.permute(0, 2, 3, 1).unsqueeze(1)
            f4_t0 = f4_nhwc[:, :1] + p4_nhwc
            f4_cat = torch.cat([f4_t0, f4_nhwc[:, 1:]], dim=1) if T > 1 else f4_t0
            f4_out = f4_cat.reshape(B * T, H4, W4, C4).permute(0, 3, 1, 2)
        else:
            f4_5d = f4.view(B, T, C4, H4, W4)
            f4_t0 = f4_5d[:, :1] + p4.unsqueeze(1)
            f4_cat = torch.cat([f4_t0, f4_5d[:, 1:]], dim=1) if T > 1 else f4_t0
            f4_out = f4_cat.reshape(B * T, C4, H4, W4)
        return f2, f4_out


class SobelS4PixelShuffle4x(nn.Module):
    """Zero-`256^2` boundary upsampler operating strictly at `s=4` (`128x128` @ `512^2`).

    Packs `f_s2` (`c2 @ H/2`) via `pixel_unshuffle(2)` -> `4*c2 @ H/4` and full-res luma Sobel
    `[Gx, Gy, |grad Y|, Delta Y]` (`4 @ H`) via `pixel_unshuffle(4)` -> `64 @ H/4` (reusing
    zero-HBM BF16 `triton_sobel_edges_s2` + `pixel_unshuffle(2)` on CUDA!), fuses with `f4`
    via ONE `1x1` + ONE `3x3` `RMSNorm2D` block at `H/4 x W/4`, and upsamples `4x` via
    zero-init `Conv1x1(d4 -> 16)` + `F.pixel_shuffle(4)` added to a smooth coarse bilinear residual
    from `mask_head_s4(f4)` (zero checkerboard, zero `F.unfold` bwd penalty, zero `256^2` convs!).
    """

    def __init__(self, d4: int = 128, c2: int = 32, scale: int = 4, eps: float = 1e-6) -> None:
        super().__init__()
        self.d4 = int(d4)
        self.c2 = int(c2)
        self.scale = int(scale)

        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 4.0
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32) / 4.0
        klap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32) / 4.0
        self.register_buffer("_edge_kernels", torch.stack([kx, ky, klap], dim=0).unsqueeze(1), persistent=False)

        self.mask_head_s4 = nn.Conv2d(self.d4, 1, kernel_size=1, bias=True)
        in_ch = self.d4 + 4 * self.c2 + 64
        # Named `weight_net` so `aux_conv_normuon` keeps the boundary output head on C-AdamW cleanly!
        self.weight_net = nn.Sequential(
            ConvRMSAct(in_ch, self.d4, k=1, stride=1, padding=0, eps=eps),
            ConvRMSAct(self.d4, self.d4, k=3, stride=1, padding=1, eps=eps),
        )
        self.ps_head = nn.Conv2d(self.d4, self.scale * self.scale, kernel_size=1, bias=True)
        nn.init.zeros_(self.ps_head.weight)
        nn.init.zeros_(self.ps_head.bias)
        self.gamma_ps = nn.Parameter(torch.full((1,), 0.1))
        self.gamma_ps._no_weight_decay = True  # type: ignore[attr-defined]

    def _compute_edges_s4(
        self,
        frames_rgb: torch.Tensor | None,
        N: int,
        H4: int,
        W4: int,
        ref: torch.Tensor,
        *,
        return_mag: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        full_h, full_w = H4 * 4, W4 * 4
        out_dtype = _autocast_compute_dtype(ref)
        cl = ref.is_contiguous(memory_format=torch.channels_last)
        mem_fmt = torch.channels_last if cl else torch.contiguous_format

        if frames_rgb is None:
            edges_s4 = torch.zeros((N, 64, H4, W4), device=ref.device, dtype=out_dtype, memory_format=mem_fmt)
            mag = torch.zeros((N, 1, full_h, full_w), device=ref.device, dtype=out_dtype) if return_mag else None
            return edges_s4, mag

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
                else:
                    edges_s2, mag = res, None
                edges_s4 = F.pixel_unshuffle(edges_s2, 2)
                if cl:
                    edges_s4 = edges_s4.to(memory_format=torch.channels_last)
                return edges_s4, mag

            rgb_f = rgb.float()
            y_luma = 0.299 * rgb_f[:, 0:1] + 0.587 * rgb_f[:, 1:2] + 0.114 * rgb_f[:, 2:3]
            k = self._edge_kernels.to(device=y_luma.device, dtype=torch.float32)  # type: ignore[operator]
            g3 = F.conv2d(y_luma, k, padding=1)
            gx, gy, lap = g3[:, 0:1], g3[:, 1:2], g3[:, 2:3]
            gmag = torch.sqrt((gx * gx + gy * gy) + 1e-6)
            edges_4 = torch.cat([gx, gy, gmag, lap], dim=1)
            edges_s4 = F.pixel_unshuffle(edges_4, 4).to(dtype=out_dtype)
            if cl:
                edges_s4 = edges_s4.to(memory_format=torch.channels_last)
            mag = gmag.to(dtype=out_dtype) if return_mag else None
            return edges_s4, mag

    def forward(
        self,
        f4: torch.Tensor,
        f_s2: torch.Tensor,
        out_hw: tuple[int, int],
        *,
        frames_rgb: torch.Tensor | None = None,
        slot_bias_s4: torch.Tensor | None = None,
        return_sobel_mag: bool = False,
    ) -> Any:
        N, _, H4, W4 = f4.shape
        target_dtype = _autocast_compute_dtype(f4)
        f4_t = f4 if f4.dtype == target_dtype else f4.to(dtype=target_dtype)
        if f_s2.shape[-2] == 2 * H4 and f_s2.shape[-1] == 2 * W4:
            s2_un = F.pixel_unshuffle(f_s2, 2)
        else:
            s2_un = F.pixel_unshuffle(
                _bilinear_keep_dtype(f_s2, size=(2 * H4, 2 * W4)), 2
            )
        edges_s4, sobel_mag = self._compute_edges_s4(
            frames_rgb, N, H4, W4, f4_t, return_mag=return_sobel_mag
        )
        s2_un = s2_un.to(dtype=target_dtype)
        edges_s4 = edges_s4.to(dtype=target_dtype)
        fused = self.weight_net(torch.cat([f4_t, s2_un, edges_s4], dim=1))

        logits_s4 = self.mask_head_s4(f4_t)
        if slot_bias_s4 is not None:
            logits_s4 = logits_s4 + slot_bias_s4.to(dtype=logits_s4.dtype)
        coarse_full = _bilinear_keep_dtype(logits_s4, size=out_hw)

        delta_full = F.pixel_shuffle(self.ps_head(fused), self.scale)
        if delta_full.shape[-2:] != out_hw:
            delta_full = _bilinear_keep_dtype(delta_full, size=out_hw)

        gamma = torch.tanh(self.gamma_ps.float()).to(dtype=coarse_full.dtype)
        up = coarse_full + gamma * delta_full
        if return_sobel_mag:
            assert sobel_mag is not None
            if sobel_mag.shape[-2:] != out_hw:
                sobel_mag = _bilinear_keep_dtype(sobel_mag, size=out_hw)
            return up, sobel_mag
        return up


def _decoder_sobel_s4_ps_forward(
    self: SimpleFPNSkipDecoder,
    taps: Sequence[torch.Tensor],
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
    """`SimpleFPNSkipDecoder[V2].forward` using `SobelS4PixelShuffle4x` (zero `256^2` convs!)."""
    B, T, Hp, Wp, _ = taps[-1].shape
    proj_maps = [
        proj(t).permute(0, 1, 4, 2, 3).reshape(B * T, self.dec_dim, Hp, Wp)
        for proj, t in zip(self.tap_projs, taps)
    ]
    f16 = self.tap_fuse(torch.cat(proj_maps, dim=1))

    f16_occ = f16.detach() if self.occ_detach_trunk else f16
    gap = f16_occ.mean(dim=(-2, -1))
    # Workaround for PyTorch 2.15 Inductor sm_103 BF16 NaN in 2D amax(dim=(-2,-1)) backward:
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

    sobel_mag: torch.Tensor | None = None
    ps_mod: SobelS4PixelShuffle4x = self.sobel_s4_ps  # type: ignore[attr-defined]
    res = ps_mod(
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

    out: dict[str, Any] = {
        "mask_logits": logits_full.view(B, T, 1, out_hw[0], out_hw[1]),
        "occ_logits": occ_logits,
    }
    if pass1_mask_logits_s4 is not None:
        out["pass1_mask_logits_s4"] = pass1_mask_logits_s4
    if unc_logits is not None:
        out["unc_logits"] = unc_logits
    if return_feats:
        out["_f2"] = f_s2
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


def patch_sobel_s4_pixelshuffle4x(
    model: nn.Module,
    *,
    lean_c2: int | None = None,
    eps: float = 1e-6,
) -> dict[str, int]:
    """Replace stem + `256^2` decoder path with `LeanS4BoundaryStem` + `SobelS4PixelShuffle4x`.

    Eliminates ALL `256^2` `3x3` convolutions (`stem.s2_blk`, `decoder.fuse_s2`,
    `decoder.s2_convex_up.weight_net`) while preserving full-res Sobel boundary sharpness at `s=4`.
    Call BEFORE `partition_vos_model()`, `patch_channels_last_1x1()`, and `apply_regional_compile()`.
    """
    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        raw = getattr(raw, "module", getattr(raw, "_orig_mod"))

    ref_p = next(raw.parameters())
    dev, dt = ref_p.device, ref_p.dtype
    cfg = raw.config

    c2_eff = int(lean_c2) if lean_c2 is not None else max(16, int(cfg.stem_c2) // 2)
    c4_eff = int(cfg.stem_c4)
    d4_eff = max(64, int(cfg.dec_dim) // 2)

    # 1. Replace HighResBoundaryStem with LeanS4BoundaryStem
    old_cl_in = bool(getattr(getattr(raw, "stem", None), "_channels_last_input", False))
    new_stem = LeanS4BoundaryStem(c2=c2_eff, c4=c4_eff, eps=eps).to(device=dev, dtype=dt)
    new_stem._channels_last_input = old_cl_in
    raw.stem = new_stem

    # 2. Patch SimpleFPNSkipDecoder[V2] to drop fuse_s2 & s2_convex_up and install SobelS4PixelShuffle4x
    dec = raw.decoder
    if not isinstance(dec, SimpleFPNSkipDecoder):
        raise TypeError(f"Expected SimpleFPNSkipDecoder, got {type(dec).__name__}")
    dec.fuse_s2 = None
    dec.s2_convex_up = None
    dec.mask_head = None
    dec.convex_up = None
    dec.sobel_s4_ps = SobelS4PixelShuffle4x(d4=d4_eff, c2=c2_eff, scale=4, eps=eps).to(device=dev, dtype=dt)
    dec.forward = types.MethodType(_decoder_sobel_s4_ps_forward, dec)  # type: ignore[method-assign]
    dec._sobel_s4_ps_patched = True  # type: ignore[attr-defined]

    return {"lean_c2": c2_eff, "c4": c4_eff, "d4": d4_eff}


# =============================================================================
# 3. 2H:4G:2A (3:1) & 1H:5G:2A Builders, Preset Registration & ZeRO-1 Parity
# =============================================================================


def register_arch_speedup_presets() -> tuple[str, ...]:
    """Register `corrgdn2_2h4g2a_2048_l8` and `corrgdn2_1h5g2a_2048_l8` in-memory in `VOS_PRESETS`.

    Zero file edits to `b300_400m_scratch/`; allows `build_vos_model("corrgdn2_2h4g2a_2048_l8")`
    directly (matching `bench_corrgdn2.py` line 190!).
    """
    base = dict(VOS_PRESETS["corrgdn2_v2_2048_l8"])
    if "corrgdn2_2h4g2a_2048_l8" not in VOS_PRESETS:
        spec_2h4g2a = dict(base)
        spec_2h4g2a["layer_pattern"] = PATTERN_2H4G2A
        VOS_PRESETS["corrgdn2_2h4g2a_2048_l8"] = spec_2h4g2a
    if "corrgdn2_1h5g2a_2048_l8" not in VOS_PRESETS:
        spec_1h5g2a = dict(base)
        spec_1h5g2a["layer_pattern"] = PATTERN_1H5G2A
        VOS_PRESETS["corrgdn2_1h5g2a_2048_l8"] = spec_1h5g2a
    return ("corrgdn2_2h4g2a_2048_l8", "corrgdn2_1h5g2a_2048_l8")


def build_corrgdn2_2h4g2a(
    preset: str = "corrgdn2_v2_2048_l8",
    **overrides: Any,
) -> nn.Module:
    """Build `2H:4G:2A` (`H-G-G-A x 2`, `3:1` Linear:FA) ~396.80M model with exact `1.0000x` ZeRO-1 sharding."""
    if preset.lower().startswith("debug_"):
        pattern = ("H", "G", "G", "A")
    else:
        pattern = PATTERN_2H4G2A
    overrides.setdefault("layer_pattern", pattern)
    return build_vos_model(preset, **overrides)


def build_corrgdn2_1h5g2a(
    preset: str = "corrgdn2_v2_2048_l8",
    **overrides: Any,
) -> nn.Module:
    """Build `1H:5G:2A` (`H-G-G-A-G-G-G-A`) ~396.81M model with exact `1.0000x` ZeRO-1 sharding."""
    if preset.lower().startswith("debug_"):
        pattern = ("H", "G", "G", "A")
    else:
        pattern = PATTERN_1H5G2A
    overrides.setdefault("layer_pattern", pattern)
    return build_vos_model(preset, **overrides)


def build_tier1_fast_corrgdn2(
    preset: str = "corrgdn2_v2_2048_l8",
    *,
    asymkv_pool_mode: str = "avg",
    fuse_register_concat: bool = True,
    **overrides: Any,
) -> nn.Module:
    """Build Tier-1 Fast Backbone (`2H:4G:2A` + `AsymKV-FA3D` + `RMSNorm2D` Stem/Dec + `p4` slice-add)."""
    model = build_corrgdn2_2h4g2a(preset=preset, **overrides)
    patch_asymkv_fa3d(model, pool_mode=asymkv_pool_mode)
    patch_rmsnorm2d_stem_decoder(model, fuse_register_concat=fuse_register_concat)
    return model


def build_tier2_fast_corrgdn2(
    preset: str = "corrgdn2_v2_2048_l8",
    *,
    use_1h5g2a: bool = True,
    asymkv_pool_mode: str = "avg",
    lean_c2: int | None = None,
    fuse_register_concat: bool = True,
    **overrides: Any,
) -> nn.Module:
    """Build Tier-1 + Tier-2 Fast Backbone (`1H:5G:2A` + `AsymKV-FA3D` + `RMSNorm2D` + `SobelS4PixelShuffle4x`)."""
    model = (
        build_corrgdn2_1h5g2a(preset=preset, **overrides)
        if use_1h5g2a
        else build_corrgdn2_2h4g2a(preset=preset, **overrides)
    )
    patch_asymkv_fa3d(model, pool_mode=asymkv_pool_mode)
    patch_rmsnorm2d_stem_decoder(model, fuse_register_concat=fuse_register_concat)
    patch_sobel_s4_pixelshuffle4x(model, lean_c2=lean_c2)
    return model


def check_zero1_sharding_parity(model: nn.Module, *, world_size: int = 8) -> dict[str, Any]:
    """Audit total params, Tier-1 fraction, and exact 8-GPU ZeRO-1 sharding imbalance ratio."""
    part = partition_vos_model(model)
    plan = build_sharding_plan(part.matrix_params, rank=0, world_size=int(world_size))
    rank_numels = [plan.rank_numel(r) for r in range(int(world_size))]
    min_n = min(rank_numels) if rank_numels else 0
    max_n = max(rank_numels) if rank_numels else 0
    imbalance = float(max_n) / float(min_n) if min_n > 0 else float("inf")
    total_params = sum(p.numel() for p in model.parameters())
    tier1_params = sum(spec.numel for spec in part.matrix_params)
    return {
        "total_params": total_params,
        "total_params_m": round(total_params / 1e6, 2),
        "tier1_params": tier1_params,
        "tier1_frac": round(tier1_params / max(1, total_params), 6),
        "n_matrix_params": len(part.matrix_params),
        "world_size": int(world_size),
        "rank_numels": rank_numels,
        "is_uniform": plan.is_uniform_numel(),
        "imbalance_ratio": imbalance,
    }
