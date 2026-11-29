"""Per-Block Trunk CUDA Graphs (`YaadCUDAGraph`) for `CorrYaad-ETTT` (`corryaad_ettt_2048_l8`) on GB300 (`sm_103`).

Captures ALL 8 trunk blocks of `CorrYaadETTT` (`2H + 2Y + 4A`) — including the per-frame
SwiGLU Huber residual + analytical backward + inner `Muon NS-3` + `ETTT` Fisher-anchored
elastic loop inside `YaadETTTMemoryBlock` — using Track 1's verified shared-pool
`TrunkCUDAGraphManager` (`gb300_speedup_lab/compile_stem/trunk_cudagraph.py`).

Key invariants & guards:
  1. **Zero Grace ARM64 Launch Overhead on Per-Frame `NS-3` Recurrence:**
     Collapses `2 x T x ~45` per-frame `YaadETTTMemoryBlock` kernel launches into 2 single
     `cuGraphLaunch` replays per forward/backward pass, compatible with BOTH eager ATen inner
     steps AND `compile_yaad_inner_steps(mode="default", fullgraph=True)` fused Triton kernels!
  2. **Zero Re-Captures During `R7-3A` Visibility Teacher-Forcing Decay:**
     Unifies all 3 visibility modes (`yaad_vis_override=None`, hard override `alpha <= 0`, and
     smooth `R7-3A` blend `alpha in (0, 1]`) via ONE static GPU tensor equation:
         `vis = (1.0 - alpha_eff_buf) * vis_pred + alpha_eff_buf * vis_ov_buf`
     where `alpha_eff_buf: [1]` (`0.0` if `None`, `1.0` if hard override, `clamp(alpha, 0, 1)`
     if blend) and `vis_ov_buf: [B, T]` are copied into static non-diff buffers on every replay.
     Result: **ZERO graph re-captures** across all smooth `0.70 -> 0.00` decay steps AND across
     the `25%` TF-off boundary, while keeping `vis_proj` attached in the autograd graph for
     `DDP(find_unused_parameters=False)` and remaining `100%` `grad_accum > 1`-safe!
  3. **Zero Multi-GB VRAM Bloat & Bounded Stage Eviction:**
     Reuses `TrunkCUDAGraphManager`'s single-block shared `param_grad_arena` (`~0.20 GiB`),
     shared `_SharedIOArena` activation scratch, `autocast(cache_enabled=False)`, and
     `max_cached_stages=1` LRU eviction across `256^2 -> 384^2 -> 512^2`, `T=8 -> T=16`,
     and Step-90% `FP8 -> BF16` cooldown (`0` Dynamo recompiles!). Optional
     `checkpoint_yaad_blocks=True` shares ONE recompute pool across all `'Y'` blocks (`drop_path==0`
     guarded!) for even tighter VRAM at `T=16`.
  4. **100% Automatic Eager Fallback & `#129` Safety Guards:**
     Automatically runs eager in `eval()`, `torch.no_grad()`, `eval_eager_guard()` (O(1)
     `_is_force_eager_stance()` check even while `model.training == True`!), `grad_checkpoint=True`
     with `drop_path > 0.0`, CPU tensors, `use_mhc2`, streaming state carry
     (`init_states is not None` or `return_states=True`), differentiable `prompt_mask` or
     `yaad_vis_override`, or when disabled via `set_corryaad_cudagraph_enabled(model, False)`.
  5. **Zero Edits to Frozen Files:**
     Standalone drop-in — zero modifications to `b300_400m_scratch/`, `gb300_speedup_lab/`, or
     frozen `gb300_frontier_archs/miras_yaad_ettt/{model,yaad_ettt_memory,__init__,run_yaad_ablation}.py`.
"""

from __future__ import annotations

import gc
import types
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.attention_3d import apply_3d_rope_pytorch
from second_opt.vos.fp8_linear import FP8Linear
from second_opt.vos.models import VOSMLP

from gb300_speedup_lab.compile_stem.trunk_cudagraph import (
    TrunkCUDAGraphManager,
    _block_precision_sig,
    _drop_path,
    _is_force_eager_stance,
    _make_dense_5d_block_fn,
    _make_dense_flat_block_fn,
    _unwrap_model,
)

from gb300_frontier_archs.miras_yaad_ettt.model import (
    CorrYaadETTT,
    VOSYaadBlock,
    _get_fused_rmsnorm_shared_qkv_mxfp8,
)
from gb300_frontier_archs.miras_yaad_ettt.yaad_ettt_memory import (
    YaadETTTMemoryBlock,
    YaadMemoryState,
    _acc_dtype,
    _rms_norm_unit,
    _yaad_t0_step,
    swiglu_fast_forward,
)


_FUSED_NORM2_MLP_FN: Any = None
_FUSED_NORM2_MLP_CLS: Any = None
_FUSED_NORM2_MLP_CHECKED: bool = False
_FUSED_NORM2_NVFP4_FN: Any = None
_NVFP4_MLP_CLS: Any = None
_FUSED_NORM2_NVFP4_CHECKED: bool = False


def _get_fused_add_rmsnorm_relu2_mxfp8_mlp() -> tuple[Any, Any]:
    """Lazily fetch Track 1 `P0-K3` fused `Add+RMSNorm+ReLU2-MXFP8-MLP` autograd fn & class."""
    global _FUSED_NORM2_MLP_FN, _FUSED_NORM2_MLP_CLS, _FUSED_NORM2_MLP_CHECKED
    if not _FUSED_NORM2_MLP_CHECKED:
        _FUSED_NORM2_MLP_CHECKED = True
        try:
            from gb300_speedup_lab.fp8_trunk.fused_relu2_mxfp8 import FusedReLU2MXFP8MLP
            from gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8 import (
                _FusedAddRMSNormReLU2MLPMXFP8Fn,
            )

            _FUSED_NORM2_MLP_FN = _FusedAddRMSNormReLU2MLPMXFP8Fn
            _FUSED_NORM2_MLP_CLS = FusedReLU2MXFP8MLP
        except Exception:
            _FUSED_NORM2_MLP_FN = None
            _FUSED_NORM2_MLP_CLS = None
    return _FUSED_NORM2_MLP_FN, _FUSED_NORM2_MLP_CLS


def _get_fused_add_rmsnorm_nvfp4_mlp() -> tuple[Any, Any]:
    """Lazily fetch Track 1 zero-pass fused `Add+RMSNorm+ReLU2-NVFP4-MLP` fn & class."""
    global _FUSED_NORM2_NVFP4_FN, _NVFP4_MLP_CLS, _FUSED_NORM2_NVFP4_CHECKED
    if not _FUSED_NORM2_NVFP4_CHECKED:
        _FUSED_NORM2_NVFP4_CHECKED = True
        try:
            from gb300_speedup_lab.fp8_trunk.nvfp4_fused_rmsnorm import (
                fused_add_rmsnorm_nvfp4_relu2_mlp,
            )
            from gb300_speedup_lab.fp8_trunk.nvfp4_mlp import NVFP4ReLU2MLP

            _FUSED_NORM2_NVFP4_FN = fused_add_rmsnorm_nvfp4_relu2_mlp
            _NVFP4_MLP_CLS = NVFP4ReLU2MLP
        except Exception:
            _FUSED_NORM2_NVFP4_FN = None
            _NVFP4_MLP_CLS = None
    return _FUSED_NORM2_NVFP4_FN, _NVFP4_MLP_CLS


def _yaad_qkv_prep_rope(
    q_sp_raw: torch.Tensor,
    k_sp_raw: torch.Tensor,
    v_sp: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    T: int,
    N: int,
    rms_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch unit-RMSNorm + 2D-RoPE + frame-first permute (`fullgraph=True` Triton-fusible)."""
    B, _TN, H_tot, D = q_sp_raw.shape
    BH = B * H_tot
    adt = _acc_dtype(v_sp)
    q_sp = _rms_norm_unit(q_sp_raw, eps=rms_norm_eps)
    k_sp = _rms_norm_unit(k_sp_raw, eps=rms_norm_eps)
    cos_a = cos.to(dtype=adt)
    sin_a = sin.to(dtype=adt)
    q_sp = apply_3d_rope_pytorch(q_sp, cos_a, sin_a)
    k_sp = apply_3d_rope_pytorch(k_sp, cos_a, sin_a)
    q_frames = q_sp.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()
    k_frames = k_sp.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()
    v_frames = v_sp.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()
    return q_frames, k_frames, v_frames


def _yaad_qkv_prep_norope(
    q_sp_raw: torch.Tensor,
    k_sp_raw: torch.Tensor,
    v_sp: torch.Tensor,
    T: int,
    N: int,
    rms_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch unit-RMSNorm + frame-first permute without RoPE (`fullgraph=True` fusible)."""
    B, _TN, H_tot, D = q_sp_raw.shape
    BH = B * H_tot
    q_sp = _rms_norm_unit(q_sp_raw, eps=rms_norm_eps)
    k_sp = _rms_norm_unit(k_sp_raw, eps=rms_norm_eps)
    q_frames = q_sp.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()
    k_frames = k_sp.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()
    v_frames = v_sp.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()
    return q_frames, k_frames, v_frames


def _yaad_post_readout_fuse(
    o_mem_all: torch.Tensor,
    v_all: torch.Tensor,
    dam_logits: torch.Tensor,
    d_skip: torch.Tensor,
    o_norm_w: torch.Tensor,
    rms_norm_eps: float,
) -> torch.Tensor:
    """Pure-PyTorch DAM gate + value skip + per-head RMSNorm (`fullgraph=True` single-pass Triton!)."""
    work_dtype = v_all.dtype
    adt = _acc_dtype(v_all)
    dam_w = (2.0 * torch.sigmoid(dam_logits.to(dtype=adt))).unsqueeze(-1)
    skip_s = d_skip.to(dtype=adt).view(1, 1, -1, 1)
    x_mix = dam_w * o_mem_all.to(dtype=adt) + skip_s * v_all.to(dtype=adt)
    rstd = torch.rsqrt(x_mix.square().mean(dim=-1, keepdim=True) + float(rms_norm_eps))
    return (x_mix * rstd * o_norm_w.to(dtype=adt)).to(dtype=work_dtype)


_COMPILED_YAAD_AUX_OPS: tuple[Any, Any, Any] | None = None


def _get_compiled_yaad_aux_ops() -> tuple[Any, Any, Any]:
    """Lazily compile pure-PyTorch pre/post Yaad HBM-bound ops once (0 FP8Linear -> 0 CD recompiles!)."""
    global _COMPILED_YAAD_AUX_OPS
    if _COMPILED_YAAD_AUX_OPS is None:
        _COMPILED_YAAD_AUX_OPS = (
            torch.compile(_yaad_qkv_prep_rope, mode="default", fullgraph=True, dynamic=False),
            torch.compile(_yaad_qkv_prep_norope, mode="default", fullgraph=True, dynamic=False),
            torch.compile(_yaad_post_readout_fuse, mode="default", fullgraph=True, dynamic=False),
        )
    return _COMPILED_YAAD_AUX_OPS


# =============================================================================
# 1. Manager Subclass & Extended Block Precision Signature
# =============================================================================


class YaadCUDAGraphManager(TrunkCUDAGraphManager):
    """Extends `TrunkCUDAGraphManager` with explicit `'Y'` (`VOSYaadBlock`) graph control."""

    def __init__(
        self,
        *,
        num_warmup_iters: int = 2,
        max_cached_stages: int = 1,
        graph_h_blocks: bool = True,
        graph_y_blocks: bool = True,
        graph_a_blocks: bool = True,
        checkpoint_yaad_blocks: bool = False,
        enabled: bool = True,
    ) -> None:
        super().__init__(
            num_warmup_iters=num_warmup_iters,
            max_cached_stages=max_cached_stages,
            graph_h_blocks=graph_h_blocks,
            graph_g_blocks=False,
            graph_a_blocks=graph_a_blocks,
            graph_sprint_blocks=False,
            enabled=enabled,
        )
        self.graph_y_blocks = bool(graph_y_blocks)
        self.checkpoint_yaad_blocks = bool(checkpoint_yaad_blocks)

    def should_graph_block(self, blk_kind: str, *, is_sprint_sparse: bool = False) -> bool:
        if not self.enabled:
            return False
        if blk_kind == "H":
            return self.graph_h_blocks
        if blk_kind == "Y":
            return self.graph_y_blocks
        return self.graph_a_blocks

    def stats(self) -> dict[str, Any]:
        base = super().stats()
        base["graph_h_blocks"] = self.graph_h_blocks
        base["graph_y_blocks"] = self.graph_y_blocks
        base["graph_a_blocks"] = self.graph_a_blocks
        base["checkpoint_yaad_blocks"] = self.checkpoint_yaad_blocks
        return base

    def _capture_entry(self, *args: Any, **kwargs: Any) -> Any:
        # Flush unreachable tensors/graphs cleanly OUTSIDE capture, then disable cyclic GC
        # across `torch.cuda.graph(...)` so CPython GC can never destroy a graph mid-capture!
        gc.collect()
        was_enabled = gc.isenabled()
        if was_enabled:
            gc.disable()
        try:
            return super()._capture_entry(*args, **kwargs)
        finally:
            if was_enabled:
                gc.enable()


def _yaad_block_precision_sig(blk: nn.Module) -> tuple[Any, ...]:
    """Read live FP8 / NVFP4 / Yaad inner-step flags on `blk` (~1 us, zero module scans)."""
    base = _block_precision_sig(blk)
    raw = getattr(blk, "_orig_mod", blk)
    mixer = getattr(raw, "mixer", None)
    if isinstance(mixer, YaadETTTMemoryBlock):
        return (
            *base,
            bool(getattr(raw, "_fp8_fused_qkv", True)),
            bool(getattr(mixer, "use_2d_rope", True)),
            id(getattr(mixer, "_t0_step_fn", None)),
            id(getattr(mixer, "_online_step_fn", None)),
            int(getattr(mixer, "ns_steps", 3)),
            str(getattr(mixer, "huber_mode", "pseudo")),
            bool(getattr(mixer, "detach_fisher", True)),
        )
    # Also detect Hyena/mixer-only FP8 toggles if in_proj/out_proj exist
    in_proj = getattr(mixer, "in_proj", None)
    out_proj = getattr(mixer, "out_proj", None)
    hyena_fp8 = bool(getattr(in_proj, "fp8_enabled", True)) and bool(
        getattr(out_proj, "fp8_enabled", True)
    )
    return (*base, hyena_fp8)


# =============================================================================
# 2. CUDA-Graph-Safe `VOSYaadBlock` Single-Block Callable (Tensor-Driven TF Alpha!)
# =============================================================================


def _yaad_mixer_forward_from_qkv_cg(
    mixer: YaadETTTMemoryBlock,
    x_flat: torch.Tensor,
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    *,
    B: int,
    L: int,
    thw: tuple[int, int, int],
    n_prefix_tokens: int,
    prompt_mask: torch.Tensor,
    vis_ov_buf: torch.Tensor,
    alpha_eff_buf: torch.Tensor,
) -> torch.Tensor:
    """Bit-faithful CUDA-Graph post-QKV `YaadETTTMemoryBlock` recurrence using static tensor TF alpha.

    Matches `YaadETTTMemoryBlock._forward_from_qkv` mathematically across all 3 visibility modes:
      - `yaad_vis_override is None`           -> `alpha_eff_buf = 0.0`, `vis_ov_buf = 0` -> `vis = vis_pred`
      - `yaad_vis_override != None, alpha<=0` -> `alpha_eff_buf = 1.0`, `vis_ov_buf = ov` -> `vis = ov + 0*vis_pred`
      - `yaad_vis_override != None, alpha>0`  -> `alpha_eff_buf = clamp(alpha,0,1)` -> `vis = (1-a)*vis_pred + a*ov`
    Eliminates ALL graph re-captures as `R7-3A` teacher forcing decays smoothly every step!
    """
    T, Hp, Wp = thw
    N = Hp * Wp
    R = int(n_prefix_tokens)
    H_tot = mixer.total_heads
    H_bank = mixer.yaad_heads
    D = mixer.head_dim
    BH = B * H_tot
    work_dtype = v_flat.dtype
    adt = _acc_dtype(v_flat)

    q_all = q_flat.view(B, L, H_tot, D)
    k_all = k_flat.view(B, L, H_tot, D)
    v_all = v_flat.view(B, L, H_tot, D)

    if R > 0:
        q_pre_raw = q_all[:, :R]
        k_pre_raw = k_all[:, :R]
        v_pre = v_all[:, :R]
        q_sp_raw = q_all[:, R:]
        k_sp_raw = k_all[:, R:]
        v_sp = v_all[:, R:]
        x_sp = x_flat[:, R:].view(B, T, N, mixer.d_model)
    else:
        q_pre_raw = k_pre_raw = v_pre = None
        q_sp_raw, k_sp_raw, v_sp = q_all, k_all, v_all
        x_sp = x_flat.view(B, T, N, mixer.d_model)

    # 1. Unit-RMS normalize Q/K + shift-invariant 2D-Spatial-RoPE + frame-first permute
    use_compiled_aux = mixer._t0_step_fn is not _yaad_t0_step
    if use_compiled_aux:
        c_prep_rope, c_prep_norope, c_post_fuse = _get_compiled_yaad_aux_ops()
        if mixer.use_2d_rope:
            cos, sin = mixer._get_rope(thw, x_flat.device, t_offset=0)
            q_frames, k_frames, v_frames = c_prep_rope(
                q_sp_raw, k_sp_raw, v_sp, cos, sin, T, N, float(mixer.rms_norm_eps)
            )
        else:
            q_frames, k_frames, v_frames = c_prep_norope(
                q_sp_raw, k_sp_raw, v_sp, T, N, float(mixer.rms_norm_eps)
            )
    else:
        c_post_fuse = None
        q_sp = _rms_norm_unit(q_sp_raw, eps=mixer.rms_norm_eps)
        k_sp = _rms_norm_unit(k_sp_raw, eps=mixer.rms_norm_eps)
        if mixer.use_2d_rope:
            cos, sin = mixer._get_rope(thw, x_flat.device, t_offset=0)
            q_sp = apply_3d_rope_pytorch(q_sp, cos.to(dtype=adt), sin.to(dtype=adt))
            k_sp = apply_3d_rope_pytorch(k_sp, cos.to(dtype=adt), sin.to(dtype=adt))
        q_frames = q_sp.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()
        k_frames = k_sp.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()
        v_frames = v_sp.view(B, T, N, H_tot, D).permute(1, 0, 3, 2, 4).reshape(T, BH, N, D).contiguous()

    if R > 0:
        assert q_pre_raw is not None and k_pre_raw is not None and v_pre is not None
        q_pre = (
            _rms_norm_unit(q_pre_raw, eps=mixer.rms_norm_eps)
            .permute(0, 2, 1, 3)
            .reshape(BH, R, D)
            .contiguous()
        )
        k_pre = (
            _rms_norm_unit(k_pre_raw, eps=mixer.rms_norm_eps)
            .permute(0, 2, 1, 3)
            .reshape(BH, R, D)
            .contiguous()
        )
        v_pre_bh = v_pre.permute(0, 2, 1, 3).reshape(BH, R, D).contiguous()
    else:
        q_pre = k_pre = v_pre_bh = None

    # 2. Precompute frame-level & token-level gates ONCE outside the T-loop
    x_pool = x_sp.mean(dim=2)  # [B, T, d_model]
    eta_all = mixer.eta_max * torch.sigmoid(mixer.eta_proj(x_pool).to(dtype=adt))  # [B, T, H_tot]

    vis_pred = torch.sigmoid(mixer.vis_proj(x_pool).to(dtype=adt)).squeeze(-1)  # [B, T]
    alpha_t = alpha_eff_buf.to(dtype=adt).view(1, 1)
    ov_t = vis_ov_buf.to(dtype=adt).reshape(B, T)
    vis = (1.0 - alpha_t) * vis_pred + alpha_t * ov_t
    if mixer.pin_t0_vis and T > 0:
        if T > 1:
            vis = torch.cat(
                [torch.ones((B, 1), device=vis.device, dtype=adt), vis[:, 1:]], dim=1
            )
        else:
            vis = torch.ones((B, 1), device=vis.device, dtype=adt) + 0.0 * vis_pred

    drm_gate = torch.sigmoid(mixer.drm_gate_proj(x_pool).to(dtype=adt))  # [B, T, H_bank]
    ram_mod = vis.unsqueeze(-1).expand(B, T, H_bank)
    drm_mod = vis.unsqueeze(-1) * drm_gate
    step_scale_all = eta_all * torch.cat([ram_mod, drm_mod], dim=-1)  # [B, T, H_tot]

    sal_all = mixer.salience_proj(x_flat)  # [B, L, H_tot]
    sal_sp = (sal_all[:, R:] if R > 0 else sal_all).view(B, T, N, H_tot).to(dtype=adt)
    pi_online = torch.softmax(sal_sp, dim=2).permute(1, 0, 3, 2).reshape(T, BH, N, 1)

    delta_h = (
        (0.05 + F.softplus(mixer.delta_huber.to(dtype=adt)))
        .view(1, H_tot, 1, 1)
        .expand(B, H_tot, 1, 1)
        .reshape(BH, 1, 1)
    )
    lam_el = (
        (mixer.lambda_el_max * torch.sigmoid(mixer.lambda_el.to(dtype=adt)))
        .view(1, H_tot, 1, 1)
        .expand(B, H_tot, 1, 1)
        .reshape(BH, 1, 1)
    )

    # 3. Stacked [3*BH, D, D] fast-weight meta-init & Frobenius targets
    w_up0_h, w_gate0_h, w_down0_h = mixer._stack_fast_inits(acc_dtype=adt)
    w0_3h = torch.stack((w_up0_h, w_gate0_h, w_down0_h), dim=0)
    norm0_3bh = (
        torch.sqrt(w0_3h.square().sum(dim=(-2, -1), keepdim=True) + 1e-12)
        .unsqueeze(1)
        .expand(3, B, H_tot, 1, 1)
        .reshape(3 * BH, 1, 1)
    )
    lam_el_3bh = lam_el.repeat(3, 1, 1)
    w_all = w0_3h.unsqueeze(1).expand(3, B, H_tot, D, D).reshape(3 * BH, D, D)

    m0_sp = mixer._downsample_prompt_mask(prompt_mask, B, Hp, Wp, x_flat.device, acc_dtype=adt)
    gamma0_s = F.softplus(mixer.gamma_0_scale.to(dtype=adt)).view(1, H_tot, 1)
    gamma0_sp = 1.0 + gamma0_s * m0_sp.unsqueeze(1)
    if R > 0:
        gamma0_pre = (1.0 + 0.5 * gamma0_s).expand(B, H_tot, R)
        gamma0_cat = torch.cat([gamma0_pre, gamma0_sp], dim=-1)
    else:
        gamma0_cat = gamma0_sp + 0.0 * gamma0_s
    pi_0 = (gamma0_cat / gamma0_cat.sum(dim=-1, keepdim=True).clamp_min(1e-6)).reshape(BH, -1, 1)

    # 4. Sequential O(1)-state test-time memory loop over t = 0 .. T-1 (100% captured inside graph!)
    out_frames: list[torch.Tensor] = []
    t0_fn = mixer._t0_step_fn
    online_fn = mixer._online_step_fn
    w_anc_all: torch.Tensor | None = None
    f0_all: torch.Tensor | None = None

    for t in range(T):
        if t == 0:
            if R > 0:
                assert k_pre is not None and v_pre_bh is not None
                k_0 = torch.cat([k_pre, k_frames[0]], dim=1)
                v_0 = torch.cat([v_pre_bh, v_frames[0]], dim=1)
            else:
                k_0 = k_frames[0]
                v_0 = v_frames[0]

            eta_0_3bh = eta_all[:, 0, :].reshape(BH, 1, 1).repeat(3, 1, 1)
            o_t, w_all, f0_all = t0_fn(
                w_all,
                norm0_3bh,
                q_frames[0],
                k_0,
                v_0,
                pi_0,
                eta_0_3bh,
                delta_h,
                mixer.ns_steps,
                mixer.huber_mode,
                mixer.detach_fisher,
            )
            w_anc_all = w_all.view_as(w_all)
            out_frames.append(o_t)
        else:
            if (t == T - 1) and (R == 0):
                w_up_w, w_gate_w, w_down_w = w_all.to(dtype=work_dtype).chunk(3, dim=0)
                out_frames.append(swiglu_fast_forward(q_frames[t], w_up_w, w_gate_w, w_down_w))
                continue

            step_t_3bh = step_scale_all[:, t, :].reshape(BH, 1, 1).repeat(3, 1, 1)
            assert w_anc_all is not None and f0_all is not None
            o_t, w_all = online_fn(
                w_all,
                w_anc_all,
                f0_all,
                norm0_3bh,
                lam_el_3bh,
                q_frames[t],
                k_frames[t],
                v_frames[t],
                pi_online[t],
                step_t_3bh,
                delta_h,
                mixer.ns_steps,
                mixer.huber_mode,
            )
            out_frames.append(o_t)

    # 5. Stack spatial readouts + prefix readout + DAM gate fusion + skip + Head RMSNorm + wo
    o_sp_t = (
        torch.stack(out_frames, dim=0)
        .view(T, B, H_tot, N, D)
        .permute(1, 0, 3, 2, 4)
        .reshape(B, T * N, H_tot, D)
    )
    if R > 0:
        assert q_pre is not None and v_pre is not None
        wu_f, wg_f, wd_f = w_all.to(dtype=work_dtype).chunk(3, dim=0)
        o_pre_bh = swiglu_fast_forward(q_pre, wu_f, wg_f, wd_f)
        o_pre_4d = o_pre_bh.view(B, H_tot, R, D).permute(0, 2, 1, 3)
        o_mem_all = torch.cat([o_pre_4d, o_sp_t], dim=1)
    else:
        o_mem_all = o_sp_t

    dam_logits = mixer.dam_gate_proj(x_flat)
    if c_post_fuse is not None:
        o_fused = c_post_fuse(
            o_mem_all, v_all, dam_logits, mixer.d_skip, mixer.o_norm_w, float(mixer.rms_norm_eps)
        )
    else:
        dam_w = (2.0 * torch.sigmoid(dam_logits.to(dtype=adt))).unsqueeze(-1)
        skip_s = mixer.d_skip.to(dtype=adt).view(1, 1, H_tot, 1)
        o_fused = mixer._head_rms_norm(
            dam_w * o_mem_all.to(dtype=adt) + skip_s * v_all.to(dtype=adt)
        ).to(dtype=work_dtype)

    if T == 1:
        zero_anchor = (
            0.0 * lam_el.sum()
            + 0.0 * drm_gate.sum()
            + 0.0 * sal_sp.sum()
            + 0.0 * vis_pred.sum()
        ).to(dtype=work_dtype)
        o_fused = o_fused + zero_anchor

    o_flat = o_fused.reshape(B, L, mixer.d_model)
    return mixer.wo(o_flat)


def _has_hooks(m: nn.Module) -> bool:
    return bool(
        getattr(m, "_forward_hooks", None)
        or getattr(m, "_forward_pre_hooks", None)
        or getattr(m, "_backward_hooks", None)
        or getattr(m, "_backward_pre_hooks", None)
    )


def _run_yaad_norm2_mlp(
    blk: VOSYaadBlock,
    x_res: torch.Tensor,
    mix_cat: torch.Tensor,
    dp: float,
) -> torch.Tensor:
    """Fused `Add+RMSNorm+ReLU2` (`NVFP4` zero-pass or `MXFP8` P0-K3) on `VOSYaadBlock` with exact fallback."""
    fused_nvfp4_fn, nvfp4_mlp_cls = _get_fused_add_rmsnorm_nvfp4_mlp()
    fused_fn, fused_mlp_cls = _get_fused_add_rmsnorm_relu2_mxfp8_mlp()
    D = x_res.shape[-1]
    M = x_res.numel() // D
    base_ok = (
        bool(getattr(blk, "_fp8_fused_qkv", True))
        and bool(getattr(blk, "_fuse_norm2", True))
        and bool(getattr(blk, "fp8_active", True))
        and x_res.is_cuda
        and x_res.dtype in (torch.bfloat16, torch.float32)
        and isinstance(blk.mlp, VOSMLP)
        and blk.mlp.w3 is None
        and not _has_hooks(blk.norm2)
        and not _has_hooks(blk.mlp)
    )
    # 1. Zero-pass Fused Add+RMSNorm+NVFP4 ReLU^2 MLP on VOSYaadBlock (`blocks[1, 5]`, M >= min_m)
    if (
        base_ok
        and fused_nvfp4_fn is not None
        and nvfp4_mlp_cls is not None
        and D <= 4096
        and (D % 64 == 0)
        and isinstance(blk.mlp, nvfp4_mlp_cls)
        and blk.mlp._can_use_nvfp4(x_res, M)
    ):
        x_sum, mlp_out = fused_nvfp4_fn(
            x_res,
            mix_cat,
            blk.norm2.weight,
            blk.mlp.w1.weight,
            blk.mlp.w2.weight,
            eps=float(blk.norm2.eps),
            use_rht=bool(getattr(blk.mlp, "nvfp4_use_rht", True)),
            use_bwd_sr=bool(getattr(blk.mlp, "nvfp4_use_bwd_sr", True)),
        )
        return x_sum + _drop_path(mlp_out, dp, blk.training)

    # 2. Fused Add+RMSNorm+MXFP8 ReLU^2 MLP (native MXFP8 OR NVFP4 M < min_m fallback @ 256^2!)
    is_nvfp4_mxfp8_fallback = (
        nvfp4_mlp_cls is not None
        and isinstance(blk.mlp, nvfp4_mlp_cls)
        and bool(getattr(blk.mlp, "nvfp4_active", True))
    )
    can_fuse_mxfp8 = (
        base_ok
        and fused_fn is not None
        and x_res.dtype == torch.bfloat16
        and D <= 8192
        and (D % 32 == 0)
        and bool(getattr(blk.mlp, "fp8_active", True))
        and (
            is_nvfp4_mxfp8_fallback
            or (
                fused_mlp_cls is not None
                and isinstance(blk.mlp, fused_mlp_cls)
                and not bool(getattr(blk.mlp, "_skip_fused_norm2_mxfp8", False))
            )
        )
        and isinstance(blk.mlp.w1, FP8Linear)
        and isinstance(blk.mlp.w2, FP8Linear)
        and blk.mlp.w1.bias is None
        and blk.mlp.w2.bias is None
        and not _has_hooks(blk.mlp.w1)
        and not _has_hooks(blk.mlp.w2)
        and blk.mlp.w1.fp8_cfg.recipe == "mxfp8"
        and blk.mlp.w2.fp8_cfg.recipe == "mxfp8"
        and blk.mlp.w1._can_use_fp8(x_res, M)
        and blk.mlp.w2._can_use_fp8(x_res, M)
    )
    if can_fuse_mxfp8:
        orig_shape = x_res.shape
        r_in = mix_cat.to(dtype=x_res.dtype) if mix_cat.dtype != x_res.dtype else mix_cat
        x_2d = x_res.reshape(M, D).contiguous()
        r_2d = r_in.reshape(M, D).contiguous()
        nw2 = blk.norm2.weight if blk.norm2.weight.is_contiguous() else blk.norm2.weight.contiguous()
        w1c = blk.mlp.w1.weight if blk.mlp.w1.weight.is_contiguous() else blk.mlp.w1.weight.contiguous()
        w2c = blk.mlp.w2.weight if blk.mlp.w2.weight.is_contiguous() else blk.mlp.w2.weight.contiguous()
        grad_en = torch.is_grad_enabled()
        x_sum_2d, mlp_out_2d = fused_fn.apply(
            x_2d,
            r_2d,
            nw2,
            w1c,
            w2c,
            float(blk.norm2.eps),
            bool(grad_en and x_2d.requires_grad),
            bool(grad_en and r_2d.requires_grad),
            bool(grad_en and nw2.requires_grad),
            bool(grad_en and w1c.requires_grad),
            bool(grad_en and w2c.requires_grad),
        )
        return x_sum_2d.view(orig_shape) + _drop_path(mlp_out_2d.view(orig_shape), dp, blk.training)

    x_sum, h2 = blk.norm2.add_norm(x_res, mix_cat)
    return x_sum + _drop_path(blk.mlp(h2), dp, blk.training)


def _make_yaad_flat_block_fn(
    blk: VOSYaadBlock,
    *,
    grid_thw: tuple[int, int, int],
    R: int,
) -> Callable[[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]], tuple[torch.Tensor, ...]]:
    """Executable single-block fn for flat `[B, R + T*H*W, C]` `VOSYaadBlock` ('Y') capture."""
    dp = float(getattr(blk, "drop_path", 0.0))

    def _fn(
        diff_ins: tuple[torch.Tensor, ...], nondiff_ins: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        xc = diff_ins[0]
        pm_in, vis_ov_buf, alpha_eff_buf = nondiff_ins
        B, L, _C = xc.shape
        M = B * L

        if blk._can_use_fused_qkv_mxfp8(xc, M):
            fused_qkv = _get_fused_rmsnorm_shared_qkv_mxfp8()
            h_cat, q_f, k_f, v_f = fused_qkv(
                xc,
                blk.norm1.weight,
                blk.mixer.wq.weight,
                blk.mixer.wk.weight,
                blk.mixer.wv.weight,
                eps=blk.norm1.eps,
                return_y=True,
            )
        else:
            h_cat = blk.norm1(xc)
            q_f = blk.mixer.wq(h_cat)
            k_f = blk.mixer.wk(h_cat)
            v_f = blk.mixer.wv(h_cat)

        mix_cat_raw = _yaad_mixer_forward_from_qkv_cg(
            blk.mixer,
            h_cat,
            q_f,
            k_f,
            v_f,
            B=B,
            L=L,
            thw=grid_thw,
            n_prefix_tokens=R,
            prompt_mask=pm_in,
            vis_ov_buf=vis_ov_buf,
            alpha_eff_buf=alpha_eff_buf,
        )
        mix_cat = _drop_path(mix_cat_raw, dp, blk.training)
        out_cat = _run_yaad_norm2_mlp(blk, xc, mix_cat, dp)
        return (out_cat,)

    return _fn


# =============================================================================
# 3. Unified `CorrYaadETTT.forward` with Per-Block Trunk CUDA Graphs (`2H + 2Y + 4A`)
# =============================================================================


def _corryaad_trunk_cg_forward(
    self: CorrYaadETTT,
    frames_rgb: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    return_aux: bool = False,
    yaad_vis_override: torch.Tensor | None = None,
    yaad_vis_tf_alpha: float = 0.0,
    init_states: Sequence[YaadMemoryState | None] | None = None,
    return_states: bool = False,
) -> dict[str, Any]:
    """`CorrYaadETTT.forward` with shared-pool per-block CUDA Graphs across ALL 8 blocks (`2H+2Y+4A`)."""
    mgr: YaadCUDAGraphManager = self._yaad_cg_mgr  # type: ignore[attr-defined]
    use_ckpt_guard = bool(self.config.grad_checkpoint and self.training) and any(
        float(getattr(getattr(b, "_orig_mod", b), "drop_path", 0.0)) > 0.0
        for b in self.blocks
    )
    nondiff_inputs_grad = bool(prompt_mask.requires_grad) or (
        yaad_vis_override is not None and bool(yaad_vis_override.requires_grad)
    )
    use_cg = bool(
        mgr.enabled
        and self.training
        and torch.is_grad_enabled()
        and frames_rgb.is_cuda
        and not self.use_mhc2
        and not use_ckpt_guard
        and not _is_force_eager_stance()
        and init_states is None
        and not return_states
        and not nondiff_inputs_grad
    )
    if not use_cg:
        orig_fwd = self._orig_forward_before_yaad_cg  # type: ignore[attr-defined]
        return orig_fwd(
            frames_rgb,
            prompt_mask,
            return_aux=return_aux,
            yaad_vis_override=yaad_vis_override,
            yaad_vis_tf_alpha=yaad_vis_tf_alpha,
            init_states=init_states,
            return_states=return_states,
        )

    B, T = frames_rgb.shape[0], frames_rgb.shape[1]
    H, W = frames_rgb.shape[-2], frames_rgb.shape[-1]
    f_s2, f_s4 = self.stem(frames_rgb, prompt_mask)
    x = self.patch_embed(frames_rgb, prompt_mask)  # (B, T, Hp, Wp, D)
    Hp, Wp, C_dim = x.shape[2], x.shape[3], x.shape[4]
    L_tok = T * Hp * Wp

    # Build n_prefix = 4 PromptAnchors + 4 Registers = 8
    meta_parts: list[torch.Tensor] = []
    if self.anchor_tok is not None:
        f_s4_t0 = f_s4.view(B, T, f_s4.shape[1], f_s4.shape[2], f_s4.shape[3])[:, 0]
        meta_parts.append(self.anchor_tok.encode(f_s4_t0, prompt_mask).to(dtype=x.dtype))
    if self.registers is not None:
        meta_parts.append(self.registers.expand(B, -1, -1).to(dtype=x.dtype))
    regs: torch.Tensor | None = torch.cat(meta_parts, dim=1) if meta_parts else None
    R = int(regs.shape[1]) if regs is not None else 0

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
    x = x + torch.tanh(self.gamma_in.to(dtype=x.dtype)) * self.corr_to_trunk(
        self.corr_in_norm(corr_cat)
    )

    corr_aux_list: list[dict[str, Any]] = []
    if return_aux and "corr_aux" in cv_in:
        corr_aux_list.append(cv_in["corr_aux"])
    u_flow_s16: torch.Tensor = cv_in["u_flow"]
    occ_stats_in: torch.Tensor = cv_in["occ_stats"]
    occ_stats_mid: torch.Tensor | None = None

    # Build fresh grad_accum-safe GPU tensors for unified visibility blending (0 re-captures!)
    if yaad_vis_override is None:
        vis_ov_t = x.new_zeros((B, T), dtype=torch.float32)
        alpha_eff_t = x.new_zeros((1,), dtype=torch.float32)
    else:
        vis_ov_t = (
            yaad_vis_override.detach()
            .to(device=x.device, dtype=torch.float32)
            .reshape(B, T)
            .clamp(0.0, 1.0)
        )
        raw_alpha = float(yaad_vis_tf_alpha)
        eff_alpha = 1.0 if raw_alpha <= 0.0 else min(max(raw_alpha, 0.0), 1.0)
        alpha_eff_t = x.new_full((1,), eff_alpha, dtype=torch.float32)

    taps: list[torch.Tensor] = []
    tap_set = set(self.tap_indices)
    v0: torch.Tensor | None = None
    use_ckpt = bool(self.config.grad_checkpoint and self.training)
    n_blocks = len(self.blocks)

    autocast_enabled = bool(torch.is_autocast_enabled("cuda"))
    autocast_dtype = torch.get_autocast_dtype("cuda") if autocast_enabled else x.dtype
    prec_sigs = tuple(_yaad_block_precision_sig(b) for b in self.blocks)
    pm_shape = tuple(prompt_mask.shape)
    pm_dtype = prompt_mask.dtype
    stage_key = (
        "corryaad_cg",
        B,
        T,
        Hp,
        Wp,
        C_dim,
        R,
        pm_shape,
        pm_dtype,
        autocast_enabled,
        autocast_dtype,
        use_ckpt,
        bool(mgr.checkpoint_yaad_blocks),
        prec_sigs,
    )
    max_pg_bytes = max(
        (
            sum(
                ((p.numel() * max(4, p.element_size()) + 63) // 64) * 64
                for p in b.parameters()
                if p.requires_grad
            )
            for b in self.blocks
        ),
        default=64,
    )
    bundle = mgr.get_or_create_stage(
        stage_key,
        x.device,
        max_x_numel=B * (R + L_tok) * C_dim,
        max_param_grad_bytes=max_pg_bytes,
    )

    def _exec_h_block(
        idx: int,
        blk: nn.Module,
        x_in: torch.Tensor,
        regs_in: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not mgr.should_graph_block("H"):
            return self._run_h_block(blk, x_in, regs_in, prompt_mask, use_ckpt)
        orig_blk = getattr(blk, "_orig_mod", blk)
        diff_ins = (x_in,)
        nondiff_ins = (prompt_mask,)
        entry_key = (
            idx,
            "dense_5d_h",
            tuple(x_in.shape),
            x_in.dtype,
            pm_shape,
            pm_dtype,
        )
        blk_fn = _make_dense_5d_block_fn(
            orig_blk,
            need_v0=False,
            has_v0=False,
            has_pm=True,
            touch_v_resid_zero=False,
        )
        outs = mgr.run_or_capture(
            bundle,
            entry_key,
            blk_idx=idx,
            mode_tag="dense_5d_h",
            blk=orig_blk,
            blk_fn=blk_fn,
            diff_ins=diff_ins,
            diff_in_roles=("in_x",),
            nondiff_ins=nondiff_ins,
            nondiff_tags=("pm",),
            out_roles=("out_or_dx",),
            dy_roles=("dy_x",),
            dx_roles=("out_or_dx",),
            use_ckpt=use_ckpt,
            autocast_enabled=autocast_enabled,
            autocast_dtype=autocast_dtype,
        )
        return outs[0], regs_in

    def _exec_y_block(
        idx: int,
        blk: nn.Module,
        x_cat_in: torch.Tensor,
    ) -> torch.Tensor:
        if not mgr.should_graph_block("Y"):
            out_c, _ = self._run_flat_y_block(
                blk,
                x_cat_in,
                (T, Hp, Wp),
                R,
                prompt_mask,
                yaad_vis_override,
                yaad_vis_tf_alpha,
                None,
                False,
                use_ckpt,
            )
            return out_c

        orig_blk = getattr(blk, "_orig_mod", blk)
        assert isinstance(orig_blk, VOSYaadBlock)
        dp_y = float(getattr(orig_blk, "drop_path", 0.0))
        # Guard #129: never enable checkpoint-recompute inside CUDA graph when drop_path > 0.0!
        y_use_ckpt = bool(use_ckpt or (mgr.checkpoint_yaad_blocks and dp_y <= 0.0))

        diff_ins = (x_cat_in,)
        nondiff_ins = (prompt_mask, vis_ov_t, alpha_eff_t)
        entry_key = (
            idx,
            "yaad_flat",
            tuple(x_cat_in.shape),
            x_cat_in.dtype,
            pm_shape,
            pm_dtype,
            y_use_ckpt,
        )
        blk_fn = _make_yaad_flat_block_fn(orig_blk, grid_thw=(T, Hp, Wp), R=R)
        outs = mgr.run_or_capture(
            bundle,
            entry_key,
            blk_idx=idx,
            mode_tag="yaad_flat",
            blk=orig_blk,
            blk_fn=blk_fn,
            diff_ins=diff_ins,
            diff_in_roles=("in_x",),
            nondiff_ins=nondiff_ins,
            nondiff_tags=("pm", "yaad_vis_ov", "yaad_alpha"),
            out_roles=("out_or_dx",),
            dy_roles=("dy_x",),
            dx_roles=("out_or_dx",),
            use_ckpt=y_use_ckpt,
            autocast_enabled=autocast_enabled,
            autocast_dtype=autocast_dtype,
        )
        return outs[0]

    def _exec_a_block(
        idx: int,
        blk: nn.Module,
        x_cat_in: torch.Tensor,
        v0_in: torch.Tensor | None,
        need_v0: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not mgr.should_graph_block("A"):
            return self._run_flat_a_block(blk, x_cat_in, (T, Hp, Wp), R, v0_in, need_v0, use_ckpt)

        orig_blk = getattr(blk, "_orig_mod", blk)
        has_v0 = bool(v0_in is not None and getattr(orig_blk, "use_value_resid", False))
        diff_ins = (x_cat_in, v0_in) if has_v0 else (x_cat_in,)
        diff_roles = ("in_x", "v0_in_or_out") if has_v0 else ("in_x",)
        dx_roles = ("out_or_dx", "dv0_in_or_out") if has_v0 else ("out_or_dx",)
        out_roles = ("out_or_dx", "v0_in_or_out") if need_v0 else ("out_or_dx",)
        dy_roles = ("dy_x", "dv0_in_or_out") if need_v0 else ("dy_x",)
        entry_key = (
            idx,
            "dense_flat_a",
            tuple(t.shape for t in diff_ins),
            tuple(t.dtype for t in diff_ins),
            need_v0,
            has_v0,
        )
        blk_fn = _make_dense_flat_block_fn(
            orig_blk,
            grid_thw=(T, Hp, Wp),
            R=R,
            need_v0=need_v0,
            has_v0=has_v0,
            touch_v_resid_zero=False,
        )
        outs = mgr.run_or_capture(
            bundle,
            entry_key,
            blk_idx=idx,
            mode_tag="dense_flat_a",
            blk=orig_blk,
            blk_fn=blk_fn,
            diff_ins=diff_ins,
            diff_in_roles=diff_roles,
            nondiff_ins=(),
            nondiff_tags=(),
            out_roles=out_roles,
            dy_roles=dy_roles,
            dx_roles=dx_roles,
            use_ckpt=use_ckpt,
            autocast_enabled=autocast_enabled,
            autocast_dtype=autocast_dtype,
        )
        return outs[0], (outs[1] if (need_v0 and len(outs) > 1) else v0_in)

    # -------------------------------------------------------------------------
    # Execute Trunk: Consecutive Y-A-A Flat Register-Concat Path (All 8 Blocks Graphed!)
    # -------------------------------------------------------------------------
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
            x, regs = _exec_h_block(idx, blk, x, regs)
        elif blk_kind == "Y":
            if x_cat is None:
                x_cat = (
                    torch.cat([regs, x.reshape(B, L_tok, C_dim)], dim=1)
                    if regs is not None
                    else x.reshape(B, L_tok, C_dim)
                )
            x_cat = _exec_y_block(idx, blk, x_cat)
        else:
            if x_cat is None:
                x_cat = (
                    torch.cat([regs, x.reshape(B, L_tok, C_dim)], dim=1)
                    if regs is not None
                    else x.reshape(B, L_tok, C_dim)
                )
            x_cat, v0 = _exec_a_block(idx, blk, x_cat, v0, need_v0)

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
    return out


# =============================================================================
# 4. Public Patcher & Runtime Control Helpers
# =============================================================================


def patch_corryaad_cudagraph(
    model: nn.Module,
    *,
    num_warmup_iters: int = 2,
    max_cached_stages: int = 1,
    graph_h_blocks: bool = True,
    graph_y_blocks: bool = True,
    graph_a_blocks: bool = True,
    checkpoint_yaad_blocks: bool = False,
    enabled: bool = True,
) -> dict[str, Any]:
    """Enable per-block CUDA Graphs across ALL `CorrYaadETTT` trunk blocks (`2H + 2Y + 4A`).

    Call AFTER trunk FP8 / kernel / architecture patchers (`AsymKV-FA3D`, `FP8`, `P0-K2/K3`,
    `fa3d_fused_prep`, `corr_hyena_fast`, `hyena_wave3`, `compile_yaad_inner_steps`); works
    cleanly either BEFORE or AFTER `apply_regional_compile` and `DDP`!
    """
    raw = _unwrap_model(model)
    if not isinstance(raw, CorrYaadETTT):
        raise TypeError(
            f"patch_corryaad_cudagraph expects CorrYaadETTT, got {type(raw).__name__}"
        )

    if getattr(raw, "_yaad_cg_patched", False):
        mgr: YaadCUDAGraphManager = raw._yaad_cg_mgr  # type: ignore[attr-defined]
        mgr.num_warmup_iters = max(1, int(num_warmup_iters))
        mgr.max_cached_stages = max(1, int(max_cached_stages))
        mgr.graph_h_blocks = bool(graph_h_blocks)
        mgr.graph_y_blocks = bool(graph_y_blocks)
        mgr.graph_a_blocks = bool(graph_a_blocks)
        mgr.checkpoint_yaad_blocks = bool(checkpoint_yaad_blocks)
        mgr.enabled = bool(enabled)
        return {
            "patched": True,
            "already_patched": True,
            "n_blocks": len(raw.blocks),
            "n_yaad_blocks": len(raw.yaad_block_indices),
            "enabled": mgr.enabled,
            "max_cached_stages": mgr.max_cached_stages,
            "checkpoint_yaad_blocks": mgr.checkpoint_yaad_blocks,
        }

    mgr = YaadCUDAGraphManager(
        num_warmup_iters=num_warmup_iters,
        max_cached_stages=max_cached_stages,
        graph_h_blocks=graph_h_blocks,
        graph_y_blocks=graph_y_blocks,
        graph_a_blocks=graph_a_blocks,
        checkpoint_yaad_blocks=checkpoint_yaad_blocks,
        enabled=enabled,
    )
    raw._orig_forward_before_yaad_cg = raw.forward  # type: ignore[attr-defined]
    raw._yaad_cg_mgr = mgr  # type: ignore[attr-defined]
    raw._yaad_cg_patched = True  # type: ignore[attr-defined]
    raw.forward = types.MethodType(_corryaad_trunk_cg_forward, raw)  # type: ignore[method-assign]

    return {
        "patched": True,
        "already_patched": False,
        "n_blocks": len(raw.blocks),
        "n_yaad_blocks": len(raw.yaad_block_indices),
        "enabled": mgr.enabled,
        "max_cached_stages": mgr.max_cached_stages,
        "checkpoint_yaad_blocks": mgr.checkpoint_yaad_blocks,
    }


def set_corryaad_cudagraph_enabled(model: nn.Module, enabled: bool) -> bool:
    """Toggle `CorrYaadETTT` trunk CUDA Graph execution at runtime (returns previous state)."""
    raw = _unwrap_model(model)
    mgr = getattr(raw, "_yaad_cg_mgr", None)
    if not isinstance(mgr, YaadCUDAGraphManager):
        return False
    prev = bool(mgr.enabled)
    mgr.enabled = bool(enabled)
    return prev


def is_corryaad_cudagraph_enabled(model: nn.Module) -> bool:
    raw = _unwrap_model(model)
    mgr = getattr(raw, "_yaad_cg_mgr", None)
    return bool(isinstance(mgr, YaadCUDAGraphManager) and mgr.enabled)


def clear_corryaad_graphs(model: nn.Module) -> int:
    """Explicitly release all captured `CorrYaadETTT` trunk CUDA Graphs and return freed count."""
    raw = _unwrap_model(model)
    mgr = getattr(raw, "_yaad_cg_mgr", None)
    if not isinstance(mgr, YaadCUDAGraphManager):
        return 0
    return mgr.clear()


def get_corryaad_cudagraph_stats(model: nn.Module) -> dict[str, Any]:
    raw = _unwrap_model(model)
    mgr = getattr(raw, "_yaad_cg_mgr", None)
    if not isinstance(mgr, YaadCUDAGraphManager):
        return {"enabled": False, "active_stages": 0, "active_block_graphs": 0}
    return mgr.stats()


__all__ = [
    "YaadCUDAGraphManager",
    "clear_corryaad_graphs",
    "get_corryaad_cudagraph_stats",
    "is_corryaad_cudagraph_enabled",
    "patch_corryaad_cudagraph",
    "set_corryaad_cudagraph_enabled",
]
