"""Wave-25 Spatial-Only Attention Residuals (`AttnRes`, arXiv:2603.15031) for 128M Video-Native SPRINT.

Implements `Block AttnRes (N=4, S=4)` across the 16-block `SPRINT` (`4 x [H_st, G_st, A_asym, A_asym]`)
isotropic 1/16 trunk with strictly Option-P1 spatial-only depth routing:
  - Single packed FP32 zero-initialized pseudo-query matrix `queries [Q=16, D=768]` (`12,288` params = `+0.0095%`,
    `_no_weight_decay=True`, `_no_muon=True`, re-tagged across `_apply()`).
  - Parameter-free FP32 `RMSNorm` on keys (`eps=1e-6`, cached once on macro-block commit) and strictly FP32
    `autocast(enabled=False)` logits/softmax/weighted aggregation (`0` FP32->BF16 leaks, `0` graph breaks).
  - Register tokens (`R=4`) keep standard residual accumulation across `H_st`/`G_st`/`A_asym` (zero pad dilution).
  - `+0 B` extra streaming carry state (`ConvStemBackboneState` unchanged), `0` temporal leakage, `0` BF16
    catastrophic cancellation via `return_delta=True`, and exact `clip == streaming_step` parity.
  - Note: from-scratch 1-var architecture (`queries=0` gives `1/n` depth averaging, not additive Step-0 identity).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from src.models.video_backbones import ConvStemBackboneState, VideoViT5ConvStemBackbone, _pad_to_multiple


class SpatialAttnResRouter(nn.Module):
    """Packed depth-wise Spatial-Only Attention Residuals router (`arXiv:2603.15031`)."""

    def __init__(
        self,
        num_queries: int,
        dim: int,
        num_blocks: int = 4,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_queries = int(num_queries)
        self.dim = int(dim)
        self.num_blocks = int(num_blocks)
        self.eps = float(eps)
        self.queries = nn.Parameter(torch.zeros(self.num_queries, self.dim, dtype=torch.float32))
        self._retag_params()

    def _retag_params(self) -> None:
        # Weight decay would pull queries back to 0 (collapsing depth specialization toward uniform 1/n).
        self.queries._no_weight_decay = True  # type: ignore[attr-defined]
        self.queries._no_muon = True          # type: ignore[attr-defined]

    def _apply(self, fn: Any, recurse: bool = True) -> "SpatialAttnResRouter":
        res = super()._apply(fn, recurse=recurse)
        self._retag_params()
        return res

    def rms_inv(self, v: torch.Tensor) -> torch.Tensor:
        """Parameter-free FP32/FP64 inverse RMS `[..., 1]` (finite even for exact zero vectors)."""
        acc_dtype = torch.float64 if v.dtype == torch.float64 else torch.float32
        v_f = v if v.dtype == acc_dtype else v.to(dtype=acc_dtype)
        return torch.rsqrt(v_f.square().mean(dim=-1, keepdim=True) + self.eps)

    def aggregate(
        self,
        sources: Sequence[torch.Tensor],
        inv_rms_list: Sequence[torch.Tensor],
        query_idx: int,
        out_dtype: torch.dtype,
        partial: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Depth-only softmax attention over completed `sources` (+ optional intra-block `partial`)."""
        if len(sources) != len(inv_rms_list) or len(sources) == 0:
            raise ValueError(f"Mismatched sources ({len(sources)}) vs inv_rms_list ({len(inv_rms_list)})")
        src_list = list(sources)
        r_list = list(inv_rms_list)
        if partial is not None:
            src_list.append(partial)
            r_list.append(self.rms_inv(partial))

        acc_dtype = torch.float64 if (src_list[0].dtype == torch.float64 and self.queries.dtype == torch.float64) else torch.float32
        n_src = len(src_list)
        lead_shape = src_list[0].shape
        d = lead_shape[-1]

        v_stack = torch.stack(
            [s if s.dtype == acc_dtype else s.to(dtype=acc_dtype) for s in src_list], dim=0
        )  # [n_src, ..., D]
        r_stack = torch.stack(
            [r if r.dtype == acc_dtype else r.to(dtype=acc_dtype) for r in r_list], dim=0
        )  # [n_src, ..., 1]
        w_q = self.queries[query_idx].to(dtype=acc_dtype).contiguous()  # [D]

        with torch.amp.autocast(device_type=v_stack.device.type, enabled=False):
            v_flat = v_stack.reshape(n_src, -1, d).contiguous()            # [n_src, M, D]
            r_flat = r_stack.reshape(n_src, -1).contiguous()               # [n_src, M]
            logits = torch.matmul(v_flat, w_q.unsqueeze(-1)).squeeze(-1) * r_flat  # [n_src, M]
            alpha = torch.softmax(logits, dim=0)                           # [n_src, M]
            h_flat = (alpha.unsqueeze(-1) * v_flat).sum(dim=0)             # [M, D]

        return h_flat.reshape(lead_shape).to(dtype=out_dtype)

    @torch.no_grad()
    def diagnostics(self) -> Dict[str, float]:
        """Lightweight telemetry for logging learned depth query norms."""
        q_norms = self.queries.detach().float().norm(dim=-1)
        return {
            "attnres_q_norm_mean": float(q_norms.mean().item()),
            "attnres_q_norm_max": float(q_norms.max().item()),
            "attnres_q_norm_final": float(q_norms[-1].item()),
        }


class VideoViT5AttnResBackbone(VideoViT5ConvStemBackbone):
    """Multi-scale native `s4/s8` HyenaND stem + 16-block `SPRINT` trunk with Spatial-Only Block `AttnRes (N=4, S=4)`."""

    supports_attnres: bool = True

    def __init__(
        self,
        *args: Any,
        attnres_num_blocks: int = 4,
        attnres_eps: float = 1e-6,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if self.use_resformer:
            raise ValueError("VideoViT5AttnResBackbone does not support use_resformer=True")
        n_blk = int(attnres_num_blocks)
        if n_blk < 1 or (self.depth % n_blk != 0):
            raise ValueError(
                f"attnres_num_blocks={n_blk} must positively divide trunk depth={self.depth}"
            )
        self.attnres_num_blocks = n_blk
        self.attnres_block_size = self.depth // n_blk  # S=4 layers (1 full [H, G, A, A] cycle) for depth=16, N=4
        self.attn_res = SpatialAttnResRouter(
            num_queries=self.depth,
            dim=self.dim,
            num_blocks=n_blk,
            eps=attnres_eps,
        )

    @staticmethod
    def _run_iso_blk_clip_delta(
        blk: nn.Module, x: torch.Tensor, regs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out_dx, out_r = blk.forward_clip(x, regs=regs, return_delta=True)
        assert out_r is not None
        return out_dx, out_r

    def forward_clip(self, frames: torch.Tensor) -> List[torch.Tensor]:
        """Encode `[B, T, 3, H, W]` -> `[f4, f8, f16_iso]` with Spatial-Only Block `AttnRes`."""
        b, t, c, h, w = frames.shape
        x_bt = _pad_to_multiple(frames.reshape(b * t, c, h, w), 4)
        x_bt = self.stem_norm(self.stem_conv(x_bt).permute(0, 2, 3, 1).contiguous())
        x = x_bt.reshape(b, t, x_bt.shape[1], x_bt.shape[2], self.stem_dims[0])

        outs: List[torch.Tensor] = []
        for s_idx, stage_blocks in enumerate(self.stages):
            for blk in stage_blocks:
                if self.grad_checkpointing and self.training:
                    x = checkpoint(self._run_stage_blk_clip, blk, x, use_reentrant=False)
                else:
                    x = self._run_stage_blk_clip(blk, x)
            feat = self.stage_norms[s_idx](x)
            outs.append(feat.permute(0, 1, 4, 2, 3).contiguous())
            x = self.downsamples[s_idx](x)

        x_dtype = x.dtype
        regs = self.reg_tokens.to(dtype=x_dtype).expand(b, t, -1, -1).contiguous()

        sources: List[torch.Tensor] = [x]
        inv_rms_list: List[torch.Tensor] = [self.attn_res.rms_inv(x)]
        partial: Optional[torch.Tensor] = None

        for idx, blk in enumerate(self.blocks):
            if idx == 0:
                h_in = x
            else:
                h_in = self.attn_res.aggregate(
                    sources, inv_rms_list, query_idx=idx - 1, out_dtype=x_dtype, partial=partial
                )
            if self.grad_checkpointing and self.training:
                dx, regs = checkpoint(self._run_iso_blk_clip_delta, blk, h_in, regs, use_reentrant=False)
            else:
                dx, regs = self._run_iso_blk_clip_delta(blk, h_in, regs)

            dx_f = dx.float()
            partial = dx_f if partial is None else (partial + dx_f)
            if (idx + 1) % self.attnres_block_size == 0:
                b_commit = partial.to(dtype=x_dtype)
                sources.append(b_commit)
                inv_rms_list.append(self.attn_res.rms_inv(b_commit))
                partial = None

        x_final = self.attn_res.aggregate(
            sources, inv_rms_list, query_idx=self.depth - 1, out_dtype=x_dtype, partial=None
        )
        reg_ctx = self.reg_to_patch(regs.mean(dim=2))[:, :, None, None, :]
        x_out = self.final_norm(x_final + reg_ctx)
        outs.append(x_out.permute(0, 1, 4, 2, 3).contiguous())
        return outs

    def forward_step(
        self,
        frame: torch.Tensor,
        state: ConvStemBackboneState,
    ) -> Tuple[List[torch.Tensor], ConvStemBackboneState]:
        """Causal single-frame step `[B, 3, H, W]` with `+0 B` extra carry state vs standard SPRINT."""
        b = frame.shape[0]
        x = _pad_to_multiple(frame, 4)
        x = self.stem_norm(self.stem_conv(x).permute(0, 2, 3, 1).contiguous())

        outs: List[torch.Tensor] = []
        next_stage_states: List[List[Any]] = []
        for s_idx, stage_blocks in enumerate(self.stages):
            next_s: List[Any] = []
            for b_idx, blk in enumerate(stage_blocks):
                x, _, next_st = blk.forward_step(x, state.stage_states[s_idx][b_idx], regs_frame=None)
                next_s.append(next_st)
            next_stage_states.append(next_s)
            feat = self.stage_norms[s_idx](x)
            outs.append(feat.permute(0, 3, 1, 2).contiguous())
            x = self.downsamples[s_idx](x)

        x_dtype = x.dtype
        regs = self.reg_tokens[0].to(dtype=x_dtype).expand(b, -1, -1).contiguous()
        next_block_states: List[Any] = []

        sources: List[torch.Tensor] = [x]
        inv_rms_list: List[torch.Tensor] = [self.attn_res.rms_inv(x)]
        partial: Optional[torch.Tensor] = None

        for idx, blk in enumerate(self.blocks):
            if idx == 0:
                h_in = x
            else:
                h_in = self.attn_res.aggregate(
                    sources, inv_rms_list, query_idx=idx - 1, out_dtype=x_dtype, partial=partial
                )
            dx, regs, next_st = blk.forward_step(h_in, state.block_states[idx], regs_frame=regs, return_delta=True)
            assert regs is not None
            next_block_states.append(next_st)

            dx_f = dx.float()
            partial = dx_f if partial is None else (partial + dx_f)
            if (idx + 1) % self.attnres_block_size == 0:
                b_commit = partial.to(dtype=x_dtype)
                sources.append(b_commit)
                inv_rms_list.append(self.attn_res.rms_inv(b_commit))
                partial = None

        x_final = self.attn_res.aggregate(
            sources, inv_rms_list, query_idx=self.depth - 1, out_dtype=x_dtype, partial=None
        )
        reg_ctx = self.reg_to_patch(regs.mean(dim=1))[:, None, None, :]
        x_out = self.final_norm(x_final + reg_ctx)
        outs.append(x_out.permute(0, 3, 1, 2).contiguous())
        return outs, ConvStemBackboneState(stage_states=next_stage_states, block_states=next_block_states)
