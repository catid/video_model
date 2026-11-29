"""`CorrYaad-ETTT` (`corryaad_ettt_2048_l8`) — Gen7-B MIRAS-Yaad + ETTT Fast-Weight VOS Architecture.

Built cleanly on top of read-only `second_opt.vos` & Track 1 `gb300_speedup_lab` S7 stack
with ZERO edits to `b300_400m_scratch/` or `gb300_speedup_lab/`:
  - Macro trunk (`2048 x 8`, `d_ff = 7552`, `mlp_type = "relu2"`, `layer_pattern =
    ("H", "Y", "A", "A", "H", "Y", "A", "A")`, `n_prefix = 8` = 4 PromptAnchors + 4 Registers,
    `fov_norm_rope = True`, `use_s8_anchor_corr = False`).
  - Exact `~396.9M` param match (`[385M..415M]`), `48` Tier-1 2D matrices (`381.68M`,
    `96.16% >= 95%`), exact **`1.000000x` 8-GPU ZeRO-1 sharding parity (`[6]*8`)**,
    and **`48/48` MXFP8** via `convert_corryaad_trunk_to_fp8()` while keeping all
    `fast_w*` & inner gates strictly BF16/FP32 in `aux_no_wd` (`wd=0.0, cautious=False`).
  - `VOSYaadBlock(EoMTStageBBlock)`:
      * Inheriting `EoMTStageBBlock` lets stock unmodified `partition_vos_model(model)`
        automatically ingest `blk.mixer` (`wq/wk/wv/wo` -> `NorOKLS`, all `fast_w*`/gates
        -> `aux_no_wd`) AND `blk.mlp` (`w1/w2` -> `NorMuon`), while S7's
        `patch_trunk_fused_rmsnorm_mxfp8` safely patches the 6 `H`/`A` `VOSHybridBlock`s
        without overwriting `VOSYaadBlock.__class__`!
      * Inside `VOSYaadBlock`, automatically applies Track 1 `P0-K3` fused
        `RMSNorm + Shared MXFP8 QKV` when `wq/wk/wv` are active MXFP8 `FP8Linear`, AND
        its `VOSMLP` is natively patched by Track 1 `P0-K2` (`FusedReLU2MXFP8MLP`)!
  - Built-in consecutive `Y-A-A` flat register-concat fusion, `R7-3A` visibility teacher
    forcing (`yaad_vis_override` + `compute_yaad_vis_tf_alpha`), streaming `O(1)` state
    carry (`init_states` / `return_states`), `T=8` & `T=16` native support, odd-aspect
    `eval_eager_guard` / `dual_val.py` compatibility (`0` cache growth, `0` recompiles),
    and `DDP(find_unused_parameters=False)` safety (`100%` finite non-None grads).
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from second_opt.model import RMSNorm
from second_opt.vos.fp8_linear import FP8Config, FP8Linear, convert_vos_trunk_to_fp8
from second_opt.vos.models import (
    VOS_PRESETS,
    AdjacentFrameCostVolume,
    AllPairsAnchorCostVolumeV2,
    BaseVOSModel,
    ConvGNAct,
    ConvNeXtBlock2D,
    EoMTStageBBlock,
    HighResBoundaryStem,
    MHC2ResidualMix,
    MidTrunkDualCorrBlock,
    PointRendHead,
    PromptAnchorTokenizer,
    PromptPatchEmbed,
    SimpleFPNSkipDecoderV2,
    VOSHybridBlock,
    VOSMLP,
    VOSModelConfig,
    _drop_path,
    _init_vos_block_weights,
)

from gb300_frontier_archs.miras_yaad_ettt.yaad_ettt_memory import (
    YaadETTTMemoryBlock,
    YaadMemoryState,
    audit_yaad_param_routing,
    compile_yaad_inner_steps,
)

try:
    from gb300_speedup_lab.compile_stem.rmsnorm2d_stem_decoder import (
        _run_flat_register_block as _s7_run_flat_register_block,
    )
except Exception:  # pragma: no cover
    _s7_run_flat_register_block = None  # type: ignore[assignment]


_P0K3_QKV_FN: Any = None
_P0K3_QKV_CHECKED: bool = False


def _get_fused_rmsnorm_shared_qkv_mxfp8() -> Any:
    """Lazily fetch Track 1 `P0-K3` `fused_rmsnorm_shared_qkv_mxfp8` if available."""
    global _P0K3_QKV_FN, _P0K3_QKV_CHECKED
    if not _P0K3_QKV_CHECKED:
        _P0K3_QKV_CHECKED = True
        try:
            from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import (
                fused_rmsnorm_shared_qkv_mxfp8,
            )

            _P0K3_QKV_FN = fused_rmsnorm_shared_qkv_mxfp8
        except Exception:
            _P0K3_QKV_FN = None
    return _P0K3_QKV_FN


# =============================================================================
# 1. R7-3A Visibility Teacher-Forcing Schedule Helper (`docs/gen7_recipe_spec.md §2.2`)
# =============================================================================


def compute_yaad_vis_tf_alpha(
    progress: float,
    *,
    tf_frac: float = 0.25,
    alpha_max: float = 0.70,
) -> float:
    """Exact `R7-3A` linear visibility teacher-forcing decay (`0.70 -> 0.0` over first `25%`).

    Returns strictly `0.0` for `progress >= tf_frac` (including all of Stage 2/3, WSD
    cooldown, and validation).
    """
    if float(tf_frac) <= 0.0 or float(progress) >= float(tf_frac):
        return 0.0
    p = max(0.0, float(progress))
    return float(alpha_max) * max(0.0, 1.0 - p / float(tf_frac))


# =============================================================================
# 2. VOSYaadBlock (`EoMTStageBBlock` subclass -> Native `partition_vos_model` + S7 Safe!)
# =============================================================================


class VOSYaadBlock(EoMTStageBBlock):
    """Pre-RMSNorm residual block wrapping `YaadETTTMemoryBlock` ('Y') + `VOSMLP`.

    Subclasses `EoMTStageBBlock` (bypassing `EoMTStageBBlock.__init__`) so:
      1. Stock `partition_vos_model()` recognizes `isinstance(blk, EoMTStageBBlock)` and
         automatically ingests `blk.mixer.gdn2_param_group_tags()` + `blk.mlp.{w1,w2}`.
      2. Track 1 S7 `patch_trunk_fused_rmsnorm_mxfp8()` (`isinstance(mod, VOSHybridBlock)`)
         cleanly skips `VOSYaadBlock` without mutating `__class__`, while `VOSYaadBlock`
         internally uses `fused_rmsnorm_shared_qkv_mxfp8` (P0-K3) + `FusedReLU2MXFP8MLP`
         (P0-K2) whenever MXFP8 is active!
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        l_cache: tuple[int, int, int],
        *,
        mlp_type: str = "relu2",
        yaad_heads: int = 4,
        yaad_head_dim: int | None = None,
        ns_steps: int = 3,
        huber_mode: Literal["pseudo", "hard"] = "pseudo",
        use_2d_rope: bool = True,
        fov_norm_rope: bool = True,
        drop_path: float = 0.0,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        nn.Module.__init__(self)
        self.kind = "Y"
        self.d_model = int(d_model)
        self.drop_path = float(drop_path)
        self.use_value_resid = False
        self._fp8_fused_qkv = True

        self.norm1 = RMSNorm(self.d_model, eps=rms_norm_eps)
        self.norm1.weight._no_weight_decay = True  # type: ignore[attr-defined]

        self.mixer: YaadETTTMemoryBlock = YaadETTTMemoryBlock(
            d_model=self.d_model,
            yaad_heads=int(yaad_heads),
            yaad_head_dim=yaad_head_dim,
            ns_steps=int(ns_steps),
            huber_mode=huber_mode,
            use_2d_rope=bool(use_2d_rope),
            default_grid_thw=l_cache,
            fov_norm_rope=bool(fov_norm_rope),
            rope_ref_hw=(int(l_cache[1]), int(l_cache[2])) if fov_norm_rope else None,
            rms_norm_eps=rms_norm_eps,
        )

        self.norm2 = RMSNorm(self.d_model, eps=rms_norm_eps)
        self.norm2.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.mlp = VOSMLP(self.d_model, int(d_ff), mlp_type=mlp_type)

    def _can_use_fused_qkv_mxfp8(self, x: torch.Tensor, M: int) -> bool:
        if not self._fp8_fused_qkv or not x.is_cuda or x.dtype != torch.bfloat16:
            return False
        if _get_fused_rmsnorm_shared_qkv_mxfp8() is None:
            return False
        wq, wk, wv = self.mixer.wq, self.mixer.wk, self.mixer.wv
        if not (isinstance(wq, FP8Linear) and isinstance(wk, FP8Linear) and isinstance(wv, FP8Linear)):
            return False
        if not (wq.fp8_enabled and wk.fp8_enabled and wv.fp8_enabled):
            return False
        cfg = wq.fp8_cfg
        if cfg.recipe != "mxfp8" or cfg.grad_dtype != "e4m3fn":
            return False
        if not self.training and not cfg.fp8_eval:
            return False
        if M < cfg.min_m or (self.d_model % 32 != 0):
            return False
        return True

    def forward_flat(
        self,
        x_cat: torch.Tensor,
        *,
        grid_thw: tuple[int, int, int],
        n_prefix_tokens: int,
        prompt_mask: torch.Tensor | None = None,
        yaad_vis_override: torch.Tensor | None = None,
        yaad_vis_tf_alpha: float = 0.0,
        init_state: YaadMemoryState | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, YaadMemoryState]:
        """Run `Y` block directly on flat `[B, R + T*H*W, C]` register-concat stream."""
        B, L, C = x_cat.shape
        M = B * L
        dp = self.drop_path

        if self._can_use_fused_qkv_mxfp8(x_cat, M):
            fused_qkv = _get_fused_rmsnorm_shared_qkv_mxfp8()
            h_cat, q_f, k_f, v_f = fused_qkv(
                x_cat,
                self.norm1.weight,
                self.mixer.wq.weight,
                self.mixer.wk.weight,
                self.mixer.wv.weight,
                eps=self.norm1.eps,
                return_y=True,
            )
            mix_res = self.mixer._forward_from_qkv(
                h_cat,
                q_f,
                k_f,
                v_f,
                B=B,
                L=L,
                thw=grid_thw,
                is_5d=False,
                n_prefix_tokens=int(n_prefix_tokens),
                prompt_mask=prompt_mask,
                yaad_vis_override=yaad_vis_override,
                yaad_vis_tf_alpha=yaad_vis_tf_alpha,
                init_state=init_state,
                return_state=return_state,
            )
        else:
            h_cat = self.norm1(x_cat)
            mix_res = self.mixer(
                h_cat,
                grid_thw=grid_thw,
                n_prefix_tokens=int(n_prefix_tokens),
                prompt_mask=prompt_mask,
                yaad_vis_override=yaad_vis_override,
                yaad_vis_tf_alpha=yaad_vis_tf_alpha,
                init_state=init_state,
                return_state=return_state,
            )

        state_out: YaadMemoryState | None = None
        if return_state:
            mix_cat_raw, state_out = mix_res
        else:
            mix_cat_raw = mix_res

        mix_cat = _drop_path(mix_cat_raw, dp, self.training)
        x_sum, h2 = self.norm2.add_norm(x_cat, mix_cat)
        out_cat = x_sum + _drop_path(self.mlp(h2), dp, self.training)
        if return_state:
            assert state_out is not None
            return out_cat, state_out
        return out_cat

    def forward(
        self,
        x: torch.Tensor,
        *,
        prompt_mask: torch.Tensor | None = None,
        registers: torch.Tensor | None = None,
        yaad_vis_override: torch.Tensor | None = None,
        yaad_vis_tf_alpha: float = 0.0,
        init_state: YaadMemoryState | None = None,
        return_state: bool = False,
        # Unused compatibility kwargs
        conditioning: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        vis_gate: torch.Tensor | None = None,
        return_kv: bool = False,
    ) -> Any:
        del conditioning, v0_resid, return_kv
        eff_vis = yaad_vis_override if yaad_vis_override is not None else vis_gate
        B, T, Hp, Wp, C = x.shape
        if registers is None:
            x_flat = x.reshape(B, T * Hp * Wp, C)
            res = self.forward_flat(
                x_flat,
                grid_thw=(T, Hp, Wp),
                n_prefix_tokens=0,
                prompt_mask=prompt_mask,
                yaad_vis_override=eff_vis,
                yaad_vis_tf_alpha=yaad_vis_tf_alpha,
                init_state=init_state,
                return_state=return_state,
            )
            if return_state:
                out_flat, state = res
                return out_flat.view(B, T, Hp, Wp, C), state
            return res.view(B, T, Hp, Wp, C)

        R = int(registers.shape[1])
        x_cat = torch.cat([registers, x.reshape(B, T * Hp * Wp, C)], dim=1)
        res = self.forward_flat(
            x_cat,
            grid_thw=(T, Hp, Wp),
            n_prefix_tokens=R,
            prompt_mask=prompt_mask,
            yaad_vis_override=eff_vis,
            yaad_vis_tf_alpha=yaad_vis_tf_alpha,
            init_state=init_state,
            return_state=return_state,
        )
        if return_state:
            out_cat, state = res
            return out_cat[:, R:].view(B, T, Hp, Wp, C), out_cat[:, :R], state
        return res[:, R:].view(B, T, Hp, Wp, C), res[:, :R]


# =============================================================================
# 3. CorrYaadETTT Full 400M Model (`H-Y-A-A x 2`, `n_prefix=8`, `48` Tier-1 Mats)
# =============================================================================


class CorrYaadETTT(BaseVOSModel):
    """Gen7-B `CorrYaad-ETTT`: Dual-Time Correspondence + `H-Y-A-A x 2` MIRAS-Yaad + ETTT Trunk."""

    def __init__(
        self,
        config: VOSModelConfig,
        *,
        yaad_heads: int = 4,
        yaad_head_dim: int | None = None,
        ns_steps: int = 3,
        huber_mode: Literal["pseudo", "hard"] = "pseudo",
    ) -> None:
        super().__init__()
        self.config = config
        self.yaad_heads = int(yaad_heads)
        self.yaad_head_dim = yaad_head_dim
        self.ns_steps = int(ns_steps)
        self.huber_mode: Literal["pseudo", "hard"] = huber_mode

        hp = config.img_size // config.patch_size
        wp = config.img_size // config.patch_size
        l_cache = (max(2, config.t_len), max(2, hp), max(2, wp))

        self.stem = HighResBoundaryStem(c2=config.stem_c2, c4=config.stem_c4)
        self.patch_embed = PromptPatchEmbed(config.d_model, patch_size=config.patch_size)

        if config.delta_num_anchors > 0:
            self.anchor_tok: PromptAnchorTokenizer | None = PromptAnchorTokenizer(
                c4=config.stem_c4,
                trunk_dim=config.d_model,
                dec_dim=None,
                num_anchors=config.delta_num_anchors,
                eps=config.rms_norm_eps,
            )
        else:
            self.anchor_tok = None

        if config.num_registers > 0:
            self.registers: nn.Parameter | None = nn.Parameter(
                torch.randn(1, int(config.num_registers), config.d_model) * 0.02
            )
            self.registers._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_parameter("registers", None)

        c_feat = int(config.corr_feat_dim)
        c_out = int(config.corr_out_dim)
        self.corr_enc = nn.Sequential(
            ConvGNAct(config.stem_c4, c_feat, k=3, stride=2, padding=1),
            ConvNeXtBlock2D(c_feat, expand=2),
            ConvGNAct(c_feat, c_feat, k=3, stride=2, padding=1),
        )
        self.anchor_cv_in = AllPairsAnchorCostVolumeV2(
            feat_dim=c_feat,
            use_dustbin=bool(config.corr_dustbin),
            use_dual_softmax_cycle=bool(config.corr_dual_softmax_cycle),
        )
        self.adj_corr_in = AdjacentFrameCostVolume(
            feat_dim=c_feat,
            radius=config.corr_radius,
            out_dim=c_out,
            bidir=bool(config.corr_bidir_adj),
        )
        in_corr_dim = (11 + c_feat) + (c_out + 4)
        self.corr_in_norm = RMSNorm(in_corr_dim, eps=config.rms_norm_eps)
        self.corr_in_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.corr_to_trunk = nn.Linear(in_corr_dim, config.d_model, bias=False)
        nn.init.normal_(self.corr_to_trunk.weight, std=min(0.02, 1.0 / math.sqrt(float(in_corr_dim))))
        self.gamma_in = nn.Parameter(torch.full((1, 1, 1, 1, config.d_model), 0.1))
        self.gamma_in._no_weight_decay = True  # type: ignore[attr-defined]

        # Mid-trunk dual-time correspondence re-query
        self.corr_mid_requery = bool(config.corr_mid_requery)
        self.mid_requery_idx = max(0, config.n_layers // 2 - 1)
        if self.corr_mid_requery:
            self.mid_corr_block: MidTrunkDualCorrBlock | None = MidTrunkDualCorrBlock(
                d_in=config.d_model,
                c_mid=int(config.corr_mid_dim),
                radius=config.corr_radius,
                out_dim=int(config.corr_mid_out_dim),
                use_adj=bool(config.corr_mid_adj),
                bidir_adj=bool(config.corr_bidir_adj),
                use_dustbin=bool(config.corr_dustbin),
                use_dual_softmax_cycle=bool(config.corr_dual_softmax_cycle),
                eps=config.rms_norm_eps,
            )
        else:
            self.mid_corr_block = None

        trunk_film: Literal["none", "patch_mean", "prompt_fg"] = (
            "none" if config.film_mode == "auto" else config.film_mode
        )
        self.first_a_idx = next((i for i, k in enumerate(config.layer_pattern) if k == "A"), -1)
        self.use_value_resid = bool(config.use_value_resid) and (self.first_a_idx >= 0)
        L_denom = max(1, config.n_layers - 1)

        blocks: list[nn.Module] = []
        self.yaad_block_indices: list[int] = []
        for bi, kind in enumerate(config.layer_pattern):
            dp = config.drop_path_rate * (float(bi) / float(L_denom))
            if kind == "Y":
                self.yaad_block_indices.append(bi)
                blocks.append(
                    VOSYaadBlock(
                        d_model=config.d_model,
                        d_ff=config.d_ff,
                        l_cache=l_cache,
                        mlp_type=config.mlp_type,
                        yaad_heads=self.yaad_heads,
                        yaad_head_dim=self.yaad_head_dim,
                        ns_steps=self.ns_steps,
                        huber_mode=self.huber_mode,
                        use_2d_rope=bool(config.use_3d_rope),
                        fov_norm_rope=bool(config.fov_norm_rope),
                        drop_path=dp,
                        rms_norm_eps=config.rms_norm_eps,
                    )
                )
            else:
                blocks.append(
                    VOSHybridBlock(
                        d_model=config.d_model,
                        d_ff=config.d_ff,
                        kind=kind,  # type: ignore[arg-type]
                        l_cache=l_cache,
                        mlp_type=config.mlp_type,
                        head_dim=config.head_dim,
                        qk_norm=config.qk_norm,
                        use_3d_rope=config.use_3d_rope,
                        temporal_rope=config.temporal_rope,
                        rope_mode=config.rope_mode,
                        fov_norm_rope=config.fov_norm_rope,
                        kernel_hidden_dim=config.kernel_hidden_dim,
                        kernel_num_layers=config.kernel_num_layers,
                        num_blocks=config.num_blocks,
                        film_mode=trunk_film,
                        film_hidden_dim=config.film_hidden_dim,
                        film_weight_decay=config.film_weight_decay,
                        causal_temporal=config.causal_temporal,
                        spatial_temporal_mode=config.spatial_temporal_mode,
                        kernel_groups=config.kernel_groups,
                        short_conv_mode=config.short_conv_mode,
                        out_linear_lr_scale=config.out_linear_lr_scale,
                        use_value_resid=self.use_value_resid and (kind == "A") and (bi > self.first_a_idx),
                        drop_path=dp,
                        rms_norm_eps=config.rms_norm_eps,
                        hyena_backend=config.hyena_backend,
                    )
                )
        self.blocks = nn.ModuleList(blocks)

        self.use_mhc2 = bool(config.use_mhc2)
        self.mhc2_mixers: nn.ModuleList | None = (
            nn.ModuleList([MHC2ResidualMix() for _ in range(config.n_layers)]) if self.use_mhc2 else None
        )

        self.norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.norm_f.weight._no_weight_decay = True  # type: ignore[attr-defined]

        L = config.n_layers
        self.tap_indices = sorted(
            {
                max(0, L // 4 - 1),
                max(0, L // 2 - 1),
                max(0, (3 * L) // 4 - 1),
                L - 1,
            }
        )
        occ_stats_dim = 16 if self.corr_mid_requery else 8
        self.decoder = SimpleFPNSkipDecoderV2(
            d_model=config.d_model,
            n_taps=len(self.tap_indices),
            dec_dim=config.dec_dim,
            c2=config.stem_c2,
            c4=config.stem_c4,
            patch_size=config.patch_size,
            use_dual_path_s4=config.use_dual_path_s4,
            use_convex_upsample=config.use_convex_upsample,
            use_s2_convex_up=config.use_s2_convex_up,
            use_s8_anchor_corr=config.use_s8_anchor_corr,
            use_sobel_boundary=config.use_sobel_boundary,
            occ_stats_dim=occ_stats_dim,
            use_s8_aux=config.use_s8_aux,
            occ_detach_trunk=bool(config.occ_detach_trunk),
        )
        self.pointrend_head: PointRendHead | None = (
            PointRendHead(
                d2=max(32, config.dec_dim // 4),
                d4=max(64, config.dec_dim // 2),
                hidden=int(config.pointrend_hidden),
                n_pts_train=int(config.pointrend_train_pts),
                n_pts_eval=int(config.pointrend_eval_pts),
                train_band_thresh=float(config.pointrend_train_band),
                eval_unc_thresh=float(config.pointrend_eval_unc_thresh),
                eval_occ_thresh=float(config.pointrend_eval_occ_thresh),
            )
            if bool(config.use_pointrend)
            else None
        )

        # Width/depth-scaled init on wq/wk/wv/wo/w1/w2 across ALL 8 blocks (preserves Yaad fast_w* & Hyena!)
        for blk in self.blocks:
            _init_vos_block_weights(blk, config.d_model, config.n_layers)

    def compile_blocks(self, mode: str = "default") -> None:
        for i in range(len(self.blocks)):
            self.blocks[i] = torch.compile(self.blocks[i], mode=mode)

    def iter_matrix_blocks(self) -> list[tuple[int, str, nn.Module]]:
        return [(i, f"blocks.{i}", getattr(b, "_orig_mod", b)) for i, b in enumerate(self.blocks)]

    def _run_h_block(
        self,
        blk: nn.Module,
        x: torch.Tensor,
        regs: torch.Tensor | None,
        prompt_mask: torch.Tensor,
        use_ckpt: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if regs is None:
            if use_ckpt:
                x_out = grad_ckpt(
                    lambda t_i, pm_i, b=blk: b(t_i, prompt_mask=pm_i),
                    x,
                    prompt_mask,
                    use_reentrant=False,
                )
            else:
                x_out = blk(x, prompt_mask=prompt_mask)
            return x_out, None
        if use_ckpt:
            x_out, r_out = grad_ckpt(
                lambda t_i, r_i, pm_i, b=blk: b(t_i, prompt_mask=pm_i, registers=r_i),
                x,
                regs,
                prompt_mask,
                use_reentrant=False,
            )
        else:
            x_out, r_out = blk(x, prompt_mask=prompt_mask, registers=regs)
        return x_out, r_out

    def _run_flat_a_block(
        self,
        blk: nn.Module,
        x_cat: torch.Tensor,
        thw: tuple[int, int, int],
        R: int,
        v0: torch.Tensor | None,
        need_v0: bool,
        use_ckpt: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if _s7_run_flat_register_block is not None:
            return _s7_run_flat_register_block(blk, x_cat, thw, R, v0, need_v0, use_ckpt)

        def _exec(t_in: torch.Tensor, v0_in: torch.Tensor | None):
            orig = getattr(blk, "_orig_mod", blk)
            h_cat = orig.norm1(t_in)
            fa_kw: dict[str, Any] = {"grid_thw": thw, "n_prefix_tokens": R}
            if orig.use_value_resid and v0_in is not None:
                fa_kw["v0_resid"] = v0_in
                fa_kw["v_resid_lambda"] = orig.v_resid_logit
            if need_v0:
                mix_raw, kv = orig.mixer(h_cat, return_kv=True, **fa_kw)
                v_out = kv[1] if kv is not None else v0_in
            else:
                mix_raw = orig.mixer(h_cat, **fa_kw)
                v_out = v0_in
            mix_cat = _drop_path(mix_raw, orig.drop_path, orig.training)
            x_sum, h2 = orig.norm2.add_norm(t_in, mix_cat)
            out_cat = x_sum + _drop_path(orig.mlp(h2), orig.drop_path, orig.training)
            return out_cat, v_out

        if use_ckpt:
            if v0 is not None and getattr(getattr(blk, "_orig_mod", blk), "use_value_resid", False):
                return grad_ckpt(lambda t_i, v_i: _exec(t_i, v_i), x_cat, v0, use_reentrant=False)
            return grad_ckpt(lambda t_i: _exec(t_i, None), x_cat, use_reentrant=False)
        return _exec(x_cat, v0)

    def _run_flat_y_block(
        self,
        blk: nn.Module,
        x_cat: torch.Tensor,
        thw: tuple[int, int, int],
        R: int,
        prompt_mask: torch.Tensor,
        yaad_vis_override: torch.Tensor | None,
        yaad_vis_tf_alpha: float,
        init_state: YaadMemoryState | None,
        return_state: bool,
        use_ckpt: bool,
    ) -> tuple[torch.Tensor, YaadMemoryState | None]:
        orig = getattr(blk, "_orig_mod", blk)
        if use_ckpt and not return_state and init_state is None:
            if yaad_vis_override is not None:
                out_cat = grad_ckpt(
                    lambda t_i, pm_i, vis_i, b=orig: b.forward_flat(
                        t_i,
                        grid_thw=thw,
                        n_prefix_tokens=R,
                        prompt_mask=pm_i,
                        yaad_vis_override=vis_i,
                        yaad_vis_tf_alpha=yaad_vis_tf_alpha,
                    ),
                    x_cat,
                    prompt_mask,
                    yaad_vis_override,
                    use_reentrant=False,
                )
            else:
                out_cat = grad_ckpt(
                    lambda t_i, pm_i, b=orig: b.forward_flat(
                        t_i,
                        grid_thw=thw,
                        n_prefix_tokens=R,
                        prompt_mask=pm_i,
                    ),
                    x_cat,
                    prompt_mask,
                    use_reentrant=False,
                )
            return out_cat, None

        res = orig.forward_flat(
            x_cat,
            grid_thw=thw,
            n_prefix_tokens=R,
            prompt_mask=prompt_mask,
            yaad_vis_override=yaad_vis_override,
            yaad_vis_tf_alpha=yaad_vis_tf_alpha,
            init_state=init_state,
            return_state=return_state,
        )
        if return_state:
            return res[0], res[1]
        return res, None

    def forward(
        self,
        frames_rgb: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        return_aux: bool = False,
        yaad_vis_override: torch.Tensor | None = None,
        yaad_vis_tf_alpha: float = 0.0,
        init_states: Sequence[YaadMemoryState | None] | None = None,
        return_states: bool = False,
    ) -> dict[str, Any]:
        B, T = frames_rgb.shape[0], frames_rgb.shape[1]
        H, W = frames_rgb.shape[-2], frames_rgb.shape[-1]
        f_s2, f_s4 = self.stem(frames_rgb, prompt_mask)
        x = self.patch_embed(frames_rgb, prompt_mask)  # (B, T, Hp, Wp, D)
        Hp, Wp, C_dim = x.shape[2], x.shape[3], x.shape[4]
        L_tok = T * Hp * Wp

        # Build n_prefix = 4 PromptAnchors + 4 Registers = 8 (exact MXFP8 M%32==0 at 384^2 & 512^2!)
        meta_parts: list[torch.Tensor] = []
        if self.anchor_tok is not None:
            f_s4_t0 = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])[:, 0]
            meta_parts.append(self.anchor_tok.encode(f_s4_t0, prompt_mask).to(dtype=x.dtype))
        if self.registers is not None:
            meta_parts.append(self.registers.expand(B, -1, -1).to(dtype=x.dtype))
        regs: torch.Tensor | None = torch.cat(meta_parts, dim=1) if meta_parts else None

        # Input-level dual-time correspondence v2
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
        x = x + torch.tanh(self.gamma_in.to(dtype=x.dtype)) * self.corr_to_trunk(self.corr_in_norm(corr_cat))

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
        R = int(regs.shape[1]) if regs is not None else 0

        yaad_states_out: list[YaadMemoryState] = []
        y_cursor = 0

        # Built-in consecutive Y-A-A flat register-concat path (packs [regs, x] ONCE per run!)
        x_cat: torch.Tensor | None = None
        for idx, blk in enumerate(self.blocks):
            orig_blk = getattr(blk, "_orig_mod", blk)
            blk_kind = getattr(orig_blk, "kind", "H")
            need_v0 = self.use_value_resid and (idx == self.first_a_idx)

            if blk_kind == "H":
                if x_cat is not None:
                    regs = x_cat[:, :R] if R > 0 else None
                    x = x_cat[:, R:].view(B, T, Hp, Wp, C_dim)
                    x_cat = None
                x, regs = self._run_h_block(blk, x, regs, prompt_mask, use_ckpt)
            elif blk_kind == "Y":
                if x_cat is None:
                    x_cat = (
                        torch.cat([regs, x.reshape(B, L_tok, C_dim)], dim=1)
                        if regs is not None
                        else x.reshape(B, L_tok, C_dim)
                    )
                st_in = (
                    init_states[y_cursor]
                    if (init_states is not None and y_cursor < len(init_states))
                    else None
                )
                x_cat, st_out = self._run_flat_y_block(
                    blk,
                    x_cat,
                    (T, Hp, Wp),
                    R,
                    prompt_mask,
                    yaad_vis_override,
                    yaad_vis_tf_alpha,
                    st_in,
                    return_states,
                    use_ckpt,
                )
                if return_states and st_out is not None:
                    yaad_states_out.append(st_out)
                y_cursor += 1
            else:
                if x_cat is None:
                    x_cat = (
                        torch.cat([regs, x.reshape(B, L_tok, C_dim)], dim=1)
                        if regs is not None
                        else x.reshape(B, L_tok, C_dim)
                    )
                x_cat, v0 = self._run_flat_a_block(
                    blk, x_cat, (T, Hp, Wp), R, v0, need_v0, use_ckpt
                )

            if self.mid_corr_block is not None and idx == self.mid_requery_idx:
                if x_cat is not None:
                    regs = x_cat[:, :R] if R > 0 else None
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
        if need_pr and self.pointrend_head is not None:
            dec_f2 = out.pop("_f2")
            dec_f4 = out.pop("_f4")
            sobel_mag = out.pop("_sobel_mag", None)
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
        if return_aux and corr_aux_list:
            out["corr_aux"] = corr_aux_list
        if return_states:
            out["yaad_states"] = yaad_states_out
        return out

    def estimate_fwd_flops(self, t_len: int, height: int, width: int) -> float:
        p = self.config.patch_size
        hw = float((height // p) * (width // p))
        n_tok = float(t_len) * hw
        n_pre = float(self.config.num_registers + self.config.delta_num_anchors)
        d = float(self.config.d_model)
        dff = float(self.config.d_ff)
        mlp_mul = 3.0 if self.config.mlp_type == "swiglu" else 2.0
        n_h = sum(1 for k in self.config.layer_pattern if k == "H")
        n_y = sum(1 for k in self.config.layer_pattern if k == "Y")
        n_a = sum(1 for k in self.config.layer_pattern if k == "A")
        mat_per_blk = 4.0 * d * d + mlp_mul * d * dff
        fwd_lin = 2.0 * n_h * mat_per_blk * n_tok + 2.0 * (n_a + n_y) * mat_per_blk * (n_tok + n_pre)
        fwd_fa = 4.0 * n_a * ((n_tok + n_pre) ** 2) * d
        # Yaad-ETTT: SwiGLU query + SwiGLU key fwd/bwd + NS-3 (2*yaad_heads banks of d_h^2)
        h_tot = float(2 * self.yaad_heads)
        d_h = float(self.yaad_head_dim or (self.config.d_model // (2 * self.yaad_heads)))
        fwd_y = n_y * float(t_len) * h_tot * (
            10.0 * 2.0 * hw * d_h * d_h + 9.0 * float(self.ns_steps) * 2.0 * (d_h ** 3)
        )
        m_pad = 4.0 * hw
        fwd_h = n_h * (
            t_len * 10.0 * m_pad * math.log2(max(m_pad, 2.0)) * d
            + 2.0 * hw * (t_len * (2 * t_len - 1)) * d
        )
        return fwd_lin + fwd_fa + fwd_y + fwd_h


# =============================================================================
# 4. Official Presets, Builders, FP8 Conversion (48/48!), & S7 Training Stack
# =============================================================================


CORRYAAD_ETTT_PATTERN: tuple[str, ...] = ("H", "Y", "A", "A", "H", "Y", "A", "A")

CORRYAAD_ETTT_PRESET: dict[str, Any] = {
    **dict(VOS_PRESETS["corrgdn2_v2_2048_l8"]),
    "preset_name": "corryaad_ettt_2048_l8",
    "d_model": 2048,
    "n_layers": 8,
    "d_ff": 7552,  # Exact ~396.9M param match, 7552 % 128 == 0, 48 Tier-1 mats (1.0000x 8-GPU ZeRO-1!)
    "mlp_type": "relu2",
    "layer_pattern": CORRYAAD_ETTT_PATTERN,
    "fov_norm_rope": True,
    "rope_mode": "2d_spatial",
    "use_3d_rope": True,
    "temporal_rope": False,
    "num_registers": 4,
    "delta_num_anchors": 4,
    "use_s8_anchor_corr": False,
}


def build_corryaad_ettt_2048_l8(
    *,
    t_len: int = 8,
    img_size: int = 512,
    hyena_backend: str = "triton",
    grad_checkpoint: bool = False,
    yaad_heads: int = 4,
    ns_steps: int = 3,
    huber_mode: Literal["pseudo", "hard"] = "pseudo",
    **overrides: Any,
) -> CorrYaadETTT:
    """Build official ~397M `corryaad_ettt_2048_l8` (`48` Tier-1 mats, `1.0000x` ZeRO-1, `n_prefix=8`)."""
    spec = dict(CORRYAAD_ETTT_PRESET)
    spec["t_len"] = int(t_len)
    spec["img_size"] = int(img_size)
    spec["hyena_backend"] = hyena_backend
    spec["grad_checkpoint"] = bool(grad_checkpoint)
    spec.update(overrides)
    cfg = VOSModelConfig(**spec)
    return CorrYaadETTT(
        cfg,
        yaad_heads=int(yaad_heads),
        ns_steps=int(ns_steps),
        huber_mode=huber_mode,
    )


def build_corryaad_ettt_debug(
    *,
    t_len: int = 4,
    img_size: int = 128,
    d_model: int = 128,
    d_ff: int = 256,
    n_layers: int = 4,
    head_dim: int = 32,
    yaad_heads: int = 4,
    ns_steps: int = 3,
    hyena_backend: str = "pytorch",
    use_pointrend: bool = False,
    huber_mode: Literal["pseudo", "hard"] = "pseudo",
    **overrides: Any,
) -> CorrYaadETTT:
    """Fast compact `CorrYaadETTT` (`H-Y-A-A`) for rapid CPU/GPU unit tests & gradchecks."""
    spec = dict(CORRYAAD_ETTT_PRESET)
    spec.update(
        preset_name="debug_corryaad_ettt",
        d_model=int(d_model),
        n_layers=int(n_layers),
        d_ff=int(d_ff),
        head_dim=int(head_dim),
        layer_pattern=CORRYAAD_ETTT_PATTERN[: int(n_layers)],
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
        use_pointrend=bool(use_pointrend),
        pointrend_hidden=32,
        pointrend_train_pts=64,
        pointrend_eval_pts=64,
        t_len=int(t_len),
        img_size=int(img_size),
        hyena_backend=hyena_backend,
        is_debug=True,
        min_matrix_dim=min(64, int(d_model)),
    )
    spec.update(overrides)
    cfg = VOSModelConfig(**spec)
    return CorrYaadETTT(
        cfg,
        yaad_heads=int(yaad_heads),
        ns_steps=int(ns_steps),
        huber_mode=huber_mode,
    )


def convert_corryaad_trunk_to_fp8(
    model: nn.Module,
    cfg: FP8Config,
    *,
    min_in_features: int | None = None,
) -> dict[str, int]:
    """Convert ALL 48/48 trunk 2D projections (`H`, `Y`, `A`, `VOSMLP`) to `FP8Linear` (`MXFP8`).

    Calls stock `convert_vos_trunk_to_fp8()` for `H`/`A`/`VOSMLP` (`40` layers) AND converts
    `YaadETTTMemoryBlock.{wq, wk, wv, wo}` (`+8` -> `48/48`!), while keeping ALL `fast_w*`
    and inner gates strictly BF16/FP32!
    """
    resolved_cfg = (
        replace(cfg, min_in_features=int(min_in_features))
        if min_in_features is not None and int(min_in_features) != int(cfg.min_in_features)
        else cfg
    )
    eff_min_dim = resolved_cfg.effective_min_dim
    info = convert_vos_trunk_to_fp8(model, resolved_cfg)
    converted = int(info.get("converted", 0))
    skipped = int(info.get("skipped", 0))

    vos = model.module if hasattr(model, "module") else model
    if hasattr(vos, "_orig_mod"):
        vos = vos._orig_mod

    yaad_converted = 0
    for _idx, _prefix, blk in vos.iter_matrix_blocks():
        mixer = getattr(blk, "mixer", None)
        if isinstance(mixer, YaadETTTMemoryBlock):
            for role in ("wq", "wk", "wv", "wo"):
                lin = getattr(mixer, role, None)
                if isinstance(lin, FP8Linear):
                    yaad_converted += 1
                    continue
                if (
                    isinstance(lin, nn.Linear)
                    and lin.bias is None
                    and min(lin.in_features, lin.out_features) >= eff_min_dim
                ):
                    setattr(mixer, role, FP8Linear.from_linear(lin, resolved_cfg))
                    converted += 1
                    yaad_converted += 1
                else:
                    skipped += 1

    return {
        "converted": converted,
        "skipped": skipped,
        "yaad_converted": yaad_converted,
    }


def build_corryaad_training_stack(
    *,
    total_steps: int = 1000,
    batch_size: int = 4,
    t_len: int = 8,
    device: torch.device | str = "cuda",
    seed: int = 42,
    use_s7_lossless: bool = True,
    use_rmsnorm2d_stem_decoder: bool = False,
    use_asymkv_fa3d: bool = False,
    fp8_enabled: bool = True,
    channels_last_2d: bool = True,
    attn_lr: float = 0.030,
    attn_wd: float = 0.015,
    aux_lr: float = 0.0009,
    embed_wd: float = 0.020,
    mlp_lr: float = 0.00105,
    mlp_wd: float = 0.043,
    aux_conv_lr: float = 0.001,
    aux_conv_wd: float = 0.030,
    aux_corr_lr_scale: float = 1.5,
    nesterov_alpha: float = 0.5,
    schedule_name: str = "sqrt_wsd_22",
    progres_name: str = "two_stage_40_60",
    averager_mode: str = "paired",
    hyena_backend: str = "triton",
    grad_checkpoint: bool = False,
    compile_regions: bool = True,
) -> dict[str, Any]:
    """Build complete S7-accelerated, compliance-audited `corryaad_ettt_2048_l8` training stack.

    Plugs cleanly into `gb300_frontier_archs/transfer_ablations/{recipes,dual_val}` and
    `gb300_speedup_lab/integration/stacked_speedups`.
    """
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import partition_vos_model
    from second_opt.vos.train_vos import GPUZClip, create_vos_optimizer

    from gb300_frontier_archs.transfer_ablations.recipes import (
        S7_LOSSLESS_CORE_NO_EMA,
        audit_model_compliance,
        inspect_optimizer_hyperparams,
    )
    from gb300_frontier_archs.transfer_ablations.schedules import (
        PROGRES_PRESETS,
        SCHEDULE_PRESETS,
        DualAveragerTracker,
        validate_progres_geometry,
    )
    from gb300_speedup_lab.integration.stacked_speedups import SpeedupContext, apply_stage

    sched = SCHEDULE_PRESETS[schedule_name]
    curriculum = PROGRES_PRESETS[progres_name]
    curriculum.validate_with_schedule(sched)
    geom = validate_progres_geometry(curriculum, batch_size=batch_size, t_len=t_len, n_prefix=8)

    dev = torch.device(device)
    torch.manual_seed(int(seed))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    features: list[str] = []
    if use_rmsnorm2d_stem_decoder:
        features.append("rmsnorm2d_stem_decoder")
    if use_asymkv_fa3d:
        features.append("asymkv_fa3d")
    if use_s7_lossless:
        for f in S7_LOSSLESS_CORE_NO_EMA:
            # Skip GDN2-specific & CorrHyena4DV2-only flat-reg monkeypatch (built into CorrYaadETTT!)
            if f in ("gdn2_fast", "gaa_flat_concat"):
                continue
            if f == "regional_compile" and not compile_regions:
                continue
            if f not in features:
                features.append(f)

    # 1. Build model directly on target device
    raw_model = build_corryaad_ettt_2048_l8(
        t_len=int(t_len),
        img_size=512,
        hyena_backend=hyena_backend,
        grad_checkpoint=grad_checkpoint,
    ).to(dev)

    ctx = SpeedupContext(enabled=features, model=raw_model)

    # 2. Pre-FP8 arch patches (optional RMSNorm2D / AsymKV-FA3D)
    apply_stage("pre_fp8", ctx)
    raw_model = ctx.model

    # 3. 48/48 MXFP8 trunk conversion (H + Y + A + VOSMLP; fast_w* & gates stay BF16/FP32!)
    fp8_info = {"converted": 0, "skipped": 0, "yaad_converted": 0}
    if fp8_enabled:
        fp8_cfg = FP8Config(
            enabled=True,
            recipe="mxfp8",
            min_m=4096,
            min_dim=int(getattr(raw_model.config, "min_matrix_dim", 512)),
            grad_dtype="e4m3fn",
            fp8_eval=False,
        )
        fp8_info = convert_corryaad_trunk_to_fp8(raw_model, fp8_cfg)

    # 4. S7 FP8 & post-FP8 kernels (P0-K2 ReLU2 MXFP8, P0-K3 RMSNorm QKV on H/A, FA3D prep, Hyena)
    apply_stage("fp8", ctx)
    apply_stage("post_fp8_pre_partition", ctx)
    raw_model = ctx.model

    # 5. Partition + Compliance Audit + ShardingPlan
    partition = partition_vos_model(raw_model)
    compliance = audit_model_compliance(raw_model, partition)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    ctx.partition = partition
    ctx.sharding = sharding

    if channels_last_2d and hasattr(raw_model, "enable_channels_last_conv"):
        raw_model.enable_channels_last_conv()
    apply_stage("post_partition_pre_opt", ctx)

    # 6. Build `hyb_norokls_normuon_v3` + strict Yaad routing audit (0 WD/cautious/Muon leaks!)
    opt_kwargs: dict[str, Any] = {
        "mlp_lr": float(mlp_lr),
        "mlp_wd": float(mlp_wd),
        "mlp_ns_precond": "aol",
        "aux_conv_lr": float(aux_conv_lr),
        "aux_conv_wd": float(aux_conv_wd),
        "aux_conv_ns_precond": "aol",
        "aux_corr_lr_scale": float(aux_corr_lr_scale),
        "nesterov_alpha": float(nesterov_alpha),
        "sketch_seed": int(seed),
    }
    ctx.optimizer = create_vos_optimizer(
        name="hyb_norokls_normuon_v3",
        partition=partition,
        sharding=sharding,
        lr=float(attn_lr),
        aux_lr=float(aux_lr),
        weight_decay=float(attn_wd),
        embed_weight_decay=float(embed_wd),
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )
    yaad_routing = audit_yaad_param_routing(ctx.optimizer, raw_model)

    # 7. Locked R6* VOSLoss v2 + ZClip
    criterion = VOSLoss(
        loss_version="v2",
        bce_weight=1.0,
        focal_weight=2.0,
        dice_weight=1.0,
        occ_weight=0.5,
        prompt_recon_weight=0.05,
        aux_weight=0.35,
        lovasz_weight=0.45,
        boundary_tversky_weight=0.10,
        corr_aux_weight=0.10,
        occ_focal_gamma=1.5,
        occ_pos_weight=0.50,
        joint_empty_weight=0.15,
        empty_max_logit_weight=0.30,
    )
    criterion.set_ohem_top_frac(0.35)
    ctx.criterion = criterion
    ctx.zclip = GPUZClip(dev, zmax=2.5, alpha=0.97, max_norm=5.0)

    # 8. Post-opt S7 speedups
    apply_stage("post_opt_pre_compile", ctx)

    # 9. Dual EMA + Late-Tail SWA tracker
    averagers = DualAveragerTracker(
        raw_model,
        mode=averager_mode,
        total_steps=int(total_steps),
        ema_sigmas=(0.025, 0.060, 0.105),
        ema_update_every=4,
        swa_presets=("swa_85", "swa_90"),
        sharding=sharding,
        swa_dtype=torch.bfloat16,
    )

    # 10. Regional compile + single-frame Yaad inner step compile (strictly LAST — keeps FP8Linear eager!)
    apply_stage("compile", ctx)
    if compile_regions:
        ctx.meta["yaad_inner_compiled"] = compile_yaad_inner_steps(raw_model, mode="default", fullgraph=True)

    return {
        "model": ctx.model,
        "raw_model": raw_model,
        "criterion": ctx.criterion,
        "optimizer": ctx.optimizer,
        "zclip": ctx.zclip,
        "averagers": averagers,
        "partition": partition,
        "sharding": sharding,
        "schedule": sched,
        "curriculum": curriculum,
        "compliance": compliance,
        "yaad_routing": yaad_routing,
        "fp8_info": fp8_info,
        "geometry": geom,
        "opt_hyperparams": inspect_optimizer_hyperparams(ctx.optimizer),
        "features": features,
        "meta": ctx.meta,
    }


__all__ = [
    "CORRYAAD_ETTT_PATTERN",
    "CORRYAAD_ETTT_PRESET",
    "CorrYaadETTT",
    "VOSYaadBlock",
    "build_corryaad_ettt_2048_l8",
    "build_corryaad_ettt_debug",
    "build_corryaad_training_stack",
    "compute_yaad_vis_tf_alpha",
    "convert_corryaad_trunk_to_fp8",
]
