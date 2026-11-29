"""Surgical Regional `torch.compile` Wrapper (`Item #3` / `P0-1`) for GB300 (`sm_103`).

Compiles ONLY pure-PyTorch high-resolution stem/decoder/correlation-glue/loss regions
with `mode="default", dynamic=False, fullgraph=True`:
  - `stem`, `patch_embed`, `anchor_tok` (`encode` / `project_to_decoder`), `enc2d`,
    `compressor`, `corr_enc`, `mid_corr_block`, `decoder`, optional `gdn2` gate+salience
    prologue, and `VOSLoss` (`CompilableVOSLoss` with 0-D GPU buffer scalars!).
  - Explicitly keeps `VOSHybridBlock` (`HyenaND3D`, `GDN2` Triton kernels, `FlashAttention3D`,
    `FP8Linear`, `RMSNorm`, `_relu2`) EAGER so step-2500 `FP8 -> BF16` cooldown triggers
    EXACTLY ZERO Dynamo recompiles!

Also provides:
  - `eval_eager_guard(model)`: `torch.compiler.set_stance("force_eager")` + full snapshot &
    restore of all module-level and instance-level dynamic resolution dict caches so
    variable-aspect validation triggers ZERO recompiles and ZERO post-val re-tracing.
  - `patch_channels_last_1x1(model)`: fixes `BaseVOSModel.enable_channels_last_conv`
    (`models.py:3337`) by also converting `1x1` Conv2d weights to `channels_last`,
    eliminating `reducer.cpp:337` DDP grad-stride mismatch copies.
"""

from __future__ import annotations

import contextlib
import os
import types
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos import metrics as _vos_metrics
from second_opt.vos import models as _vos_models
from second_opt.vos.metrics import (
    VOSLoss,
    _compute_joint_empty_loss,
    _morphological_boundary_band,
    _sampled_lovasz_hinge_visible,
    compute_corr_aux_loss,
    compute_distractor_loss,
    compute_pointrend_loss,
    compute_uncertainty_loss,
)

# Standard pure-PyTorch model submodule targets (never includes `blocks` / `VOSHybridBlock`!)
REGIONAL_COMPILE_MODULE_ATTRS: tuple[str, ...] = (
    "stem",
    "patch_embed",
    "enc2d",
    "compressor",
    "corr_enc",
    "mid_corr_block",
    "decoder",
)

# Channels-last Conv2d owner subtrees (extends `BaseVOSModel.enable_channels_last_conv` to include `anchor_tok`)
CHANNELS_LAST_CONV_ATTRS: tuple[str, ...] = (
    "stem",
    "enc2d",
    "decoder",
    "corr_enc",
    "hi_in",
    "lo_s16",
    "lo_s32",
    "anchor_tok",
)

# Instance-level dynamic cache dict attribute names across `second_opt.vos` and `gb300_speedup_lab`
_INSTANCE_CACHE_ATTRS: tuple[str, ...] = (
    "_rope_tables",
    "_asym_rope_tables",
    "_grid_cache",
    "_ptr_grid_cache",
    "_causal_mask_cache",
    "_rope_cache",
    "_coord_cache",
    "_scan_mask_cache",
    "_scalar_cache",
    "_eval_filter_cache",
)

# All mutable float scalar attributes on `VOSLoss` backed by 0-D GPU buffers
_VOS_LOSS_SCALAR_FIELDS: tuple[str, ...] = (
    "bce_weight",
    "focal_weight",
    "focal_gamma",
    "focal_alpha",
    "dice_weight",
    "boundary_weight",
    "occ_weight",
    "prompt_recon_weight",
    "aux_weight",
    "dice_eps",
    "ohem_weight",
    "ohem_top_frac",
    "ohem_pos_weight",
    "ohem_label_smoothing",
    "lovasz_weight",
    "tversky_weight",
    "tversky_alpha",
    "tversky_beta",
    "boundary_tversky_weight",
    "corr_aux_weight",
    "empty_max_logit_weight",
    "empty_max_logit_margin",
    "scale_area_beta",
    "scale_area_ref",
    "scale_area_min",
    "scale_area_max",
    "occ_pos_weight",
    "occ_focal_gamma",
    "joint_empty_weight",
    "pointrend_weight",
    "unc_weight",
    "pass1_aux_weight",
    "distractor_loss_weight",
    "distractor_margin",
    "distractor_gamma",
)


@dataclass
class RegionalCompileReport:
    """Summary of regions compiled and Dynamo configuration applied."""

    mode: str
    dynamic: bool
    fullgraph: bool
    compiled_regions: list[str] = field(default_factory=list)
    compiled_gdn2_prologues: int = 0
    compiled_criterion: bool = False
    patched_coords_modules: int = 0
    channels_last_1x1_convs: int = 0


def _unwrap_module(mod: nn.Module) -> nn.Module:
    cur: nn.Module = mod
    while hasattr(cur, "module") or hasattr(cur, "_orig_mod"):
        if hasattr(cur, "module"):
            cur = getattr(cur, "module")
        elif hasattr(cur, "_orig_mod"):
            cur = getattr(cur, "_orig_mod")
    return cur


def _infer_model_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def configure_dynamo_for_regional_compile(
    *,
    cache_size_limit: int = 64,
    accumulated_cache_size_limit: int = 512,
    optimize_ddp: bool = False,
) -> None:
    """Configure PyTorch Dynamo & Inductor flags for zero-thrash regional compilation.

    Respects `TORCHINDUCTOR_CACHE_DIR` / `TRITON_CACHE_DIR` set by `env.sh`
    (never overrides cache dirs to `/home/catid/second/.cache/inductor`).
    """
    torch._dynamo.config.cache_size_limit = int(cache_size_limit)
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = int(accumulated_cache_size_limit)
    torch._dynamo.config.optimize_ddp = bool(optimize_ddp)
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    try:
        import torch._inductor.config as _icfg

        _icfg.fx_graph_cache = True
        # PyTorch 2.15 defaults `triton.autotune_pointwise=True`, which compiles 2-3x redundant
        # pointwise configs (+10-15s cold compile) with zero steady-state gain on GB300.
        if hasattr(_icfg, "triton") and hasattr(_icfg.triton, "autotune_pointwise"):
            _icfg.triton.autotune_pointwise = False
    except Exception:
        pass
    # Pre-warm lazy `_CORR_KERNELS_MOD` global before Dynamo traces any region
    _vos_models._get_corr_kernels()
    # Lock PyTorch 2.15 internal `cuda_matmul_precision` from "unset" -> explicit before tracing,
    # eliminating a spurious 1-time Step-1 recompile when `it_cancels.no_tf32()` toggles `allow_tf32`.
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)


def patch_channels_last_1x1(model: nn.Module) -> int:
    """Convert ALL 4D `nn.Conv2d` weights (including `1x1` convs!) in stem/decoder/corr subtrees
    to `torch.channels_last`, fixing `BaseVOSModel.enable_channels_last_conv` (`models.py:3337`).

    Eliminates all 22 `reducer.cpp:337` DDP grad-stride mismatch copies while preserving
    exact `nn.Parameter` object identities and 2D trunk weight layouts.
    """
    raw = _unwrap_module(model)
    converted = 0
    seen_ids: set[int] = set()
    for attr in CHANNELS_LAST_CONV_ATTRS:
        mod = getattr(raw, attr, None)
        if not isinstance(mod, nn.Module):
            continue
        for sub in mod.modules():
            orig = getattr(sub, "_orig_mod", sub)
            if isinstance(orig, nn.Conv2d) and orig.weight.ndim == 4:
                wid = id(orig.weight)
                if wid in seen_ids:
                    continue
                seen_ids.add(wid)
                # Preserve Parameter object identity (critical for optimizer/DDP/EMA!)
                orig.weight.data = orig.weight.data.to(memory_format=torch.channels_last)
                converted += 1

    # Also mark HighResBoundaryStem (and any compatible stem) for NHWC input entry
    for sub in raw.modules():
        orig = getattr(sub, "_orig_mod", sub)
        if hasattr(orig, "_channels_last_input"):
            orig._channels_last_input = True
    return converted


def _collect_module_level_caches() -> list[dict[Any, Any]]:
    """Return references to all global dynamic-resolution dict caches in `second_opt.vos`."""
    caches: list[dict[Any, Any]] = []
    seen: set[int] = set()

    def _add(obj: Any) -> None:
        if isinstance(obj, dict) and id(obj) not in seen:
            seen.add(id(obj))
            caches.append(obj)

    try:
        from second_opt.vos import hyena_nd as _hnd

        for name in ("_DFT_CACHE", "_SPATIAL_2D_DFT_CACHE", "_CONV1D_T_DIAG_CACHE"):
            _add(getattr(_hnd, name, None))
    except Exception:
        pass

    try:
        from second_opt.vos import corr_kernels as _ck

        _add(getattr(_ck, "_COORD_CACHE", None))
    except Exception:
        pass

    for name in ("_DISK_KERNEL_CACHE", "_DISK_KERNEL_TORCH_CACHE"):
        _add(getattr(_vos_metrics, name, None))

    try:
        from second_opt.vos import data as _vdata

        _add(getattr(_vdata, "_SPATIAL_COORD_CACHE", None))
    except Exception:
        pass

    return caches


def _collect_instance_caches(roots: Sequence[nn.Module]) -> list[dict[Any, Any]]:
    caches: list[dict[Any, Any]] = []
    seen_dicts: set[int] = set()
    seen_mods: set[int] = set()

    for root in roots:
        if root is None:
            continue
        for mod in root.modules():
            for candidate in (mod, getattr(mod, "_orig_mod", None)):
                if candidate is None or id(candidate) in seen_mods:
                    continue
                seen_mods.add(id(candidate))
                for attr in _INSTANCE_CACHE_ATTRS:
                    val = getattr(candidate, attr, None)
                    if isinstance(val, dict) and id(val) not in seen_dicts:
                        seen_dicts.add(id(val))
                        caches.append(val)
    return caches


@contextlib.contextmanager
def eval_eager_guard(
    model: nn.Module | None = None,
    *,
    extra_modules: Sequence[nn.Module] = (),
) -> Iterator[None]:
    """Run variable-aspect validation strictly in eager mode with dynamic-cache snapshot/restore.

    Guarantees:
      1. Enters `torch.compiler.set_stance("force_eager")` so variable-aspect `(H, W)` eval
         NEVER triggers Dynamo tracing, guards, or recompilation.
      2. Snapshots all module-level (`_DFT_CACHE`, `_SPATIAL_2D_DFT_CACHE`, `_CONV1D_T_DIAG_CACHE`,
         `_COORD_CACHE`, `_DISK_KERNEL_*`, `_SPATIAL_COORD_CACHE`) and instance-level
         (`_rope_tables`, `_asym_rope_tables`, `_grid_cache`, `_causal_mask_cache`,
         `_rope_cache`, `_coord_cache`, `_scan_mask_cache`, `_scalar_cache`) dicts on entry,
         and restores their exact keys/values in-place on exit (even on exception), so
         variable-aspect Dual-Val never bloats caches or causes post-val re-tracing.
    """
    roots: list[nn.Module] = []
    if model is not None:
        roots.append(model)
        unwrapped = _unwrap_module(model)
        if unwrapped is not model:
            roots.append(unwrapped)
    for m in extra_modules:
        if m is not None:
            roots.append(m)

    tracked_dicts = _collect_module_level_caches() + _collect_instance_caches(roots)
    snapshots = [dict(d) for d in tracked_dicts]

    stance_ctx = (
        torch.compiler.set_stance("force_eager")
        if hasattr(torch, "compiler") and hasattr(torch.compiler, "set_stance")
        else contextlib.nullcontext()
    )

    try:
        with stance_ctx:
            yield
    finally:
        for d, snap in zip(tracked_dicts, snapshots):
            d.clear()
            d.update(snap)


def _dynamo_clean_get_coords(
    self: Any, Hp: int, Wp: int, device: torch.device
) -> torch.Tensor:
    """Graph-break-free replacement for `AllPairsAnchorCostVolumeV2._get_coords` (`models.py:7609`).

    Eliminates `@torch._dynamo.disable` and avoids mutating `_coord_cache` inside compiled
    graphs (which caused a graph break in `mid_corr_block` and cache bloat on variable val).
    """
    ys = torch.linspace(-1.0, 1.0, Hp, device=device, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, Wp, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([yy, xx], dim=-1).reshape(1, 1, Hp * Wp, 2).contiguous()


def _patch_anchor_cv_coords_for_compile(root: nn.Module) -> int:
    """Replace `@torch._dynamo.disable` `_get_coords` on all `AllPairsAnchorCostVolumeV2` modules."""
    patched = 0
    seen: set[int] = set()
    for sub in root.modules():
        orig = getattr(sub, "_orig_mod", sub)
        if id(orig) in seen:
            continue
        seen.add(id(orig))
        if isinstance(orig, _vos_models.AllPairsAnchorCostVolumeV2):
            orig._get_coords = types.MethodType(_dynamo_clean_get_coords, orig)  # type: ignore[method-assign]
            patched += 1
    return patched


def _gdn2_prologue_impl(
    x_flat: torch.Tensor,
    gate_down_w: torch.Tensor,
    gate_up_w: torch.Tensor,
    gate_up_b: torch.Tensor | None,
    vis_w: torch.Tensor,
    vis_b: torch.Tensor | None,
    sal_w: torch.Tensor,
    sal_b: torch.Tensor | None,
    T: int,
    N: int,
    R: int,
    n_heads: int,
    head_dim: int,
    pin_t0_vis: bool,
    frame_vis: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch GDN2 frame-gate + visibility + salience prologue (compiles to 0 graph breaks)."""
    B = x_flat.shape[0]
    C_in = x_flat.shape[2]
    x_sp = (x_flat[:, R:] if R > 0 else x_flat).view(B, T, N, C_in)

    x_pool = x_sp.mean(dim=2)  # [B, T, C_in]
    g_hid = F.silu(F.linear(x_pool, gate_down_w))
    raw_g = F.linear(g_hid, gate_up_w, gate_up_b).view(B, T, n_heads, 3, head_dim).float()
    a_t = torch.sigmoid(raw_g[:, :, :, 0, :])
    sb_base = torch.sqrt(2.0 * torch.sigmoid(raw_g[:, :, :, 1, :]))
    w_base = torch.sigmoid(raw_g[:, :, :, 2, :])

    if frame_vis is not None:
        vis = frame_vis.float().reshape(B, T, 1, 1).clamp(0.0, 1.0)
    else:
        vis = torch.sigmoid(F.linear(x_pool, vis_w, vis_b).float()).view(B, T, 1, 1)
    if pin_t0_vis and T > 0:
        if T > 1:
            vis = torch.cat(
                [torch.ones((B, 1, 1, 1), device=vis.device, dtype=torch.float32), vis[:, 1:]],
                dim=1,
            )
        else:
            vis = torch.ones((B, 1, 1, 1), device=vis.device, dtype=torch.float32)

    sb_t = vis * sb_base
    w_t = vis * w_base

    sal_all = F.linear(x_flat, sal_w, sal_b)
    sal_logits = (sal_all[:, R:] if R > 0 else sal_all).view(B, T, N, n_heads).float()
    pi = torch.softmax(sal_logits, dim=2)
    sqrt_pi = torch.sqrt(pi.clamp_min(1e-12))
    return a_t, sb_t, w_t, sqrt_pi


def _patch_gdn2_compiled_prologue(
    model: nn.Module,
    *,
    mode: str = "default",
    dynamic: bool = False,
    fullgraph: bool = True,
) -> int:
    """Compile ONLY `FrameChunkGatedDeltaNet2`'s pure-PyTorch gate+salience prologue (`gdn2.py:1416-1439`).

    Keeps `wq/wk/wv/wo` (`FP8Linear`) and all Triton GDN2 ops 100% eager so step-2500
    `FP8 -> BF16` cooldown triggers ZERO Dynamo recompiles.
    """
    try:
        from second_opt.vos import gdn2 as _gdn2_mod
    except Exception:
        return 0

    gdn2_cls = getattr(_gdn2_mod, "FrameChunkGatedDeltaNet2", None)
    if gdn2_cls is None:
        return 0

    compiled_prologue = torch.compile(
        _gdn2_prologue_impl, mode=mode, dynamic=dynamic, fullgraph=fullgraph
    )

    def _patched_gdn2_from_qkv(
        self: Any,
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
        init_state: torch.Tensor | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Post-QKV path using the compiled GDN2 prologue (stacking hook for `P0-K3` `_gdn2_post_qkv`)."""
        T, H_sp, W_sp = int(thw[0]), int(thw[1]), int(thw[2])
        N = H_sp * W_sp
        R = int(n_prefix_tokens)

        q_all = q_flat.view(B, L, self.n_heads, self.head_dim)
        k_all = k_flat.view(B, L, self.n_heads, self.head_dim)
        v_all = v_flat.view(B, L, self.n_heads, self.head_dim)

        if R > 0:
            q_pre_raw = q_all[:, :R]
            k_pre_raw = k_all[:, :R]
            v_pre = v_all[:, :R]
            q_sp_raw = q_all[:, R:]
            k_sp_raw = k_all[:, R:]
            v_sp = v_all[:, R:]
        else:
            q_pre_raw = k_pre_raw = v_pre = None
            q_sp_raw, k_sp_raw, v_sp = q_all, k_all, v_all

        a_t, sb_t, w_t, sqrt_pi = self._compiled_gates_and_salience(
            x_flat,
            self.gate_down.weight,
            self.gate_up.weight,
            self.gate_up.bias,
            self.vis_proj.weight,
            self.vis_proj.bias,
            self.salience_proj.weight,
            self.salience_proj.bias,
            T,
            N,
            R,
            self.n_heads,
            self.head_dim,
            bool(self.pin_t0_vis),
            frame_vis,
        )

        use_triton = (
            (self.backend != "pytorch")
            and _gdn2_mod._HAS_TRITON
            and q_sp_raw.is_cuda
            and q_sp_raw.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and (self.head_dim % 2 == 0)
        )
        if self.use_2d_rope:
            cos, sin = self._get_rope(thw, x_flat.device, t_offset=0)
        else:
            cos = sin = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

        if use_triton:
            q_f, k_w, v_w, _rq, _rk = _gdn2_mod._gdn2_qkv_prep_v1_fwd_op(
                q_sp_raw, k_sp_raw, v_sp, sqrt_pi, cos, sin, T, N, self.use_2d_rope
            )
        else:
            q_sp = F.normalize(F.silu(q_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
            k_sp = F.normalize(F.silu(k_sp_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_sp.dtype)
            if self.use_2d_rope:
                q_sp = _gdn2_mod.apply_3d_rope_pytorch(q_sp, cos, sin)
                k_sp = _gdn2_mod.apply_3d_rope_pytorch(k_sp, cos, sin)
            q_f = q_sp.view(B, T, N, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4).contiguous()
            k_f = k_sp.view(B, T, N, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4).contiguous()
            v_f = v_sp.view(B, T, N, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4).contiguous()
            spi_bth = sqrt_pi.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k_f.dtype)
            k_w = k_f * spi_bth
            v_w = v_f * spi_bth

        k_w_t = k_w.transpose(-1, -2)
        G = torch.matmul(k_w_t, k_w)
        U = torch.matmul(k_w_t, v_w)

        eff_init = init_state.float() if init_state is not None else None
        if R > 0:
            assert q_pre_raw is not None and k_pre_raw is not None and v_pre is not None
            q_pre = F.normalize(F.silu(q_pre_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_pre.dtype)
            k_pre = F.normalize(F.silu(k_pre_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_pre.dtype)
            kp = k_pre.permute(0, 2, 1, 3)
            vp = v_pre.permute(0, 2, 1, 3)
            s_pre = torch.matmul(kp.float().transpose(-1, -2), vp.float()) / float(R)
            eff_init = s_pre if eff_init is None else (eff_init + s_pre)
        else:
            q_pre = None

        nf = self.n_fwd_heads if (self.bidirectional and T > 1) else self.n_heads
        if use_triton:
            S_all, S_final = _gdn2_mod.triton_gdn2_state_scan(
                G, U, a_t, sb_t, w_t, init_state=eff_init, n_fwd_heads=nf
            )
        else:
            if nf < self.n_heads:
                G_in = torch.cat([G[:, :, :nf], G[:, :, nf:].flip(1)], dim=2)
                U_in = torch.cat([U[:, :, :nf], U[:, :, nf:].flip(1)], dim=2)
                a_in = torch.cat([a_t[:, :, :nf], a_t[:, :, nf:].flip(1)], dim=2)
                sb_in = torch.cat([sb_t[:, :, :nf], sb_t[:, :, nf:].flip(1)], dim=2)
                w_in = torch.cat([w_t[:, :, :nf], w_t[:, :, nf:].flip(1)], dim=2)
                S_scan, S_final = _gdn2_mod.gdn2_state_scan_pytorch(
                    G_in, U_in, a_in, sb_in, w_in, init_state=eff_init
                )
                S_all = torch.cat([S_scan[:, :, :nf], S_scan[:, :, nf:].flip(1)], dim=2)
            else:
                S_all, S_final = _gdn2_mod.gdn2_state_scan_pytorch(
                    G, U, a_t, sb_t, w_t, init_state=eff_init
                )

        o_mem = torch.matmul(q_f, S_all)
        if R > 0:
            assert q_pre is not None and v_pre is not None
            qp = q_pre.permute(0, 2, 1, 3)
            vp = v_pre.permute(0, 2, 1, 3)
            o_pre_mem = torch.matmul(qp, S_final.to(dtype=qp.dtype))
            o_pre_4d = (
                self._head_rms_norm(
                    o_pre_mem.float() + self.d_skip.float().view(1, self.n_heads, 1, 1) * vp.float()
                )
                .to(dtype=qp.dtype)
                .permute(0, 2, 1, 3)
                .contiguous()
            )
        else:
            o_pre_4d = o_mem.new_empty(0)

        if use_triton:
            o_flat_4d, _ = _gdn2_mod._gdn2_out_norm_skip_v1_fwd_op(
                o_mem, v_sp, o_pre_4d, self.o_norm_w, self.d_skip, self.rms_norm_eps, R
            )
            o_flat = o_flat_4d.reshape(B, R + T * N, self.d_attn)
        else:
            v_f = v_sp.view(B, T, N, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
            skip_s = self.d_skip.float().view(1, 1, self.n_heads, 1, 1)
            o_sp = self._head_rms_norm(o_mem.float() + skip_s * v_f.float()).to(dtype=o_mem.dtype)
            o_sp = o_sp.permute(0, 1, 3, 2, 4).reshape(B, T * N, self.d_attn)
            o_flat = torch.cat([o_pre_4d.reshape(B, R, self.d_attn), o_sp], dim=1) if R > 0 else o_sp

        out = self.wo(o_flat) if self.wo is not None else o_flat
        if is_5d:
            out_dim = self.d_model if self.wo is not None else self.d_attn
            out = out.view(B, T, H_sp, W_sp, out_dim)
        if return_state:
            return out, S_final
        return out

    def _patched_gdn2_forward(
        self: Any,
        x: torch.Tensor,
        *,
        grid_thw: tuple[int, int, int] | None = None,
        n_prefix_tokens: int = 0,
        frame_vis: torch.Tensor | None = None,
        init_state: torch.Tensor | None = None,
        return_state: bool = False,
        prompt_mask: torch.Tensor | None = None,
        conditioning: torch.Tensor | None = None,
        v0_resid: torch.Tensor | None = None,
        v_resid_lambda: torch.Tensor | float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        del prompt_mask, conditioning, v0_resid, v_resid_lambda
        is_5d = x.ndim == 5
        R = int(n_prefix_tokens)
        if is_5d:
            B, T, H_sp, W_sp, C_in = x.shape
            N = H_sp * W_sp
            L = T * N
            x_flat = x.reshape(B, L, C_in)
            thw = (T, H_sp, W_sp)
            R = 0
        elif x.ndim == 3:
            B, L, C_in = x.shape
            if grid_thw is None:
                raise ValueError("grid_thw=(T, H, W) is required for 3D input [B, L, C]")
            T, H_sp, W_sp = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
            N = H_sp * W_sp
            if L != R + T * N:
                raise ValueError(f"L={L} does not match n_prefix_tokens={R} + grid_thw={grid_thw}")
            x_flat = x
            thw = (T, H_sp, W_sp)
        else:
            raise ValueError(f"Expected 5D [B, T, H, W, C] or 3D [B, L, C], got {tuple(x.shape)}")
        if C_in != self.d_in:
            raise ValueError(f"Expected input channels C_in={self.d_in}, got {C_in}")

        # 1. Eager MXFP8/BF16 QKV projections (zero recompile on FP8 -> BF16 cooldown!)
        q_flat = self.wq(x_flat)
        k_flat = self.wk(x_flat)
        v_flat = self.wv(x_flat)
        return self._forward_from_qkv(
            x_flat,
            q_flat,
            k_flat,
            v_flat,
            B=B,
            L=L,
            thw=thw,
            is_5d=is_5d,
            n_prefix_tokens=R,
            frame_vis=frame_vis,
            init_state=init_state,
            return_state=return_state,
        )

    patched = 0
    seen: set[int] = set()
    for sub in model.modules():
        orig = getattr(sub, "_orig_mod", sub)
        if id(orig) in seen:
            continue
        seen.add(id(orig))
        if (
            type(orig) is gdn2_cls
            and not getattr(orig, "_gdn2_prologue_compiled", False)
            and not getattr(orig, "_gdn2_fast_patched", False)
            and not hasattr(orig, "_forward_from_qkv")
        ):
            orig._compiled_gates_and_salience = compiled_prologue
            orig._gdn2_prologue_raw = _gdn2_prologue_impl
            orig._forward_from_qkv = types.MethodType(_patched_gdn2_from_qkv, orig)
            orig.forward = types.MethodType(_patched_gdn2_forward, orig)  # type: ignore[method-assign]
            orig._gdn2_prologue_compiled = True
            patched += 1
    return patched


class CompilableVOSLoss(nn.Module):
    """Zero-recompile, zero-graph-break `torch.compile`-ready drop-in wrapper for `VOSLoss`.

    Key engineering guarantees:
      1. Every annealed / mutable float scalar (`ohem_top_frac`, `aux_weight`, `corr_aux_weight`,
         `empty_max_logit_weight`, `lovasz_weight`, `boundary_tversky_weight`, `occ_pos_weight`,
         `occ_focal_gamma`, `joint_empty_weight`, `pointrend_weight`, etc.) is stored in a 0-D
         FP32 GPU `register_buffer` updated in-place via `.fill_()` — both `set_*()` methods
         AND direct attribute assignment (`criterion.aux_weight = x`) update the buffer in-place
         with ZERO Dynamo recompiles!
      2. Dynamic `ohem_top_frac` annealing (`0.35 -> 0.15`) uses a static `k_max` sorted top-k
         plus a 0-D GPU tensor mask `(arange(k_max) < k_t)` so tensor shapes NEVER change
         across steps (`0` recompiles, exact numerical equivalence!).
      3. The compiled core (`_compiled_core`) returns pure GPU tensors with ZERO `.item()` calls
         (`fullgraph=True`, 0 graph breaks!). When `return_metrics=True`, the Python float metrics
         dict is assembled eagerly AFTER the compiled graph finishes (zero extra recompile!).
    """

    def __init__(
        self,
        base: VOSLoss,
        *,
        device: torch.device | str | None = None,
        ohem_max_frac: float | None = None,
        compile_core: bool = True,
        mode: str = "default",
        dynamic: bool = False,
        fullgraph: bool = True,
    ) -> None:
        super().__init__()
        dev = torch.device(device) if device is not None else torch.device("cpu")

        # Initialize scalar shadow dict BEFORE setting scalar attributes (used by __setattr__)
        object.__setattr__(self, "_py_scalars", {})
        object.__setattr__(self, "_buffers_ready", False)

        # Static structural config copied verbatim from base VOSLoss
        self.loss_version: str = str(base.loss_version)
        self.boundary_radius: int = int(base.boundary_radius)
        self.ohem_min_pixels: int = int(base.ohem_min_pixels)
        self.lovasz_num_points: int = int(base.lovasz_num_points)
        self.lovasz_error_ordered: bool = bool(base.lovasz_error_ordered)
        self.empty_topk_pixels: int = int(base.empty_topk_pixels)
        self.aux_native_res: bool = bool(base.aux_native_res)
        self.distractor_guard_radius: int = int(getattr(base, "distractor_guard_radius", 2))

        # Static OHEM ceiling so `ohem_top_frac` annealing (e.g. 0.35 -> 0.15) keeps static shapes
        init_ohem = float(base.ohem_top_frac)
        if ohem_max_frac is None:
            self._ohem_max_frac: float = float(min(1.0, max(init_ohem, 0.35)))
        else:
            self._ohem_max_frac = float(min(1.0, max(init_ohem, float(ohem_max_frac))))

        # Register 0-D FP32 buffers for every scalar weight/ratio
        _scalar_defaults = {
            "unc_weight": 0.0,
            "pass1_aux_weight": 0.0,
            "distractor_loss_weight": 0.0,
            "distractor_margin": 0.5,
            "distractor_gamma": 1.0,
        }
        for name in _VOS_LOSS_SCALAR_FIELDS:
            val = float(getattr(base, name, _scalar_defaults.get(name, 0.0)))
            self._py_scalars[name] = val
            self.register_buffer(
                f"_buf_{name}",
                torch.tensor(val, dtype=torch.float32, device=dev),
                persistent=False,
            )

        # Per-call scratch buffers for optional `forward(..., *_weight=...)`
        self.register_buffer(
            "_buf_call_corr_aux_weight",
            torch.tensor(float(base.corr_aux_weight), dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_call_pointrend_weight",
            torch.tensor(float(base.pointrend_weight), dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_call_unc_weight",
            torch.tensor(float(getattr(base, "unc_weight", 0.0)), dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_call_pass1_aux_weight",
            torch.tensor(float(getattr(base, "pass1_aux_weight", 0.0)), dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_buf_call_distractor_loss_weight",
            torch.tensor(float(getattr(base, "distractor_loss_weight", 0.0)), dtype=torch.float32, device=dev),
            persistent=False,
        )

        # Static branch-enable flags (avoid Python-float guards on annealed values!)
        self._enable_focal: bool = float(base.focal_weight) > 0.0
        self._enable_boundary: bool = float(base.boundary_weight) > 0.0
        self._enable_ohem: bool = float(base.ohem_weight) > 0.0
        self._enable_ohem_ls: bool = float(base.ohem_label_smoothing) > 0.0
        self._enable_ohem_pw: bool = float(base.ohem_pos_weight) != 1.0
        self._enable_lovasz: bool = float(base.lovasz_weight) > 0.0
        self._enable_tversky: bool = float(base.tversky_weight) > 0.0
        self._enable_bd_tversky: bool = float(base.boundary_tversky_weight) > 0.0
        self._enable_empty: bool = float(base.empty_max_logit_weight) > 0.0
        self._enable_scale_area: bool = float(base.scale_area_beta) > 0.0
        self._enable_prompt_recon: bool = float(base.prompt_recon_weight) > 0.0
        self._enable_occ: bool = float(base.occ_weight) > 0.0
        self._enable_occ_pw: bool = float(base.occ_pos_weight) != 1.0
        self._enable_occ_focal: bool = float(base.occ_focal_gamma) > 0.0
        self._enable_joint_empty: bool = float(base.joint_empty_weight) > 0.0
        self._enable_aux: bool = float(base.aux_weight) > 0.0
        self._enable_corr_aux: bool = float(base.corr_aux_weight) > 0.0
        self._enable_pointrend: bool = float(base.pointrend_weight) > 0.0
        self._enable_unc: bool = float(getattr(base, "unc_weight", 0.0)) > 0.0
        self._enable_pass1_aux: bool = float(getattr(base, "pass1_aux_weight", 0.0)) > 0.0
        self._enable_distractor: bool = float(getattr(base, "distractor_loss_weight", 0.0)) > 0.0
        self._zero_distractor_cache: dict[tuple[int, int, int, int, str, int | None], torch.Tensor] = {}

        object.__setattr__(self, "_buffers_ready", True)

        self._compile_mode = mode
        self._compile_dynamic = bool(dynamic)
        self._compile_fullgraph = bool(fullgraph)
        if compile_core:
            self._compiled_core = torch.compile(
                self._core_forward,
                mode=mode,
                dynamic=bool(dynamic),
                fullgraph=bool(fullgraph),
            )
        else:
            self._compiled_core = self._core_forward

    def __getattr__(self, name: str) -> Any:
        py_scalars = self.__dict__.get("_py_scalars")
        if py_scalars is not None and name in py_scalars:
            return py_scalars[name]
        return super().__getattr__(name)

    def _update_scalar(self, name: str, value: float) -> None:
        v = float(value)
        self._py_scalars[name] = v
        buf: torch.Tensor = getattr(self, f"_buf_{name}")
        buf.fill_(v)
        # Only flip static enable flag if a previously-zero term is explicitly turned ON
        if v > 0.0:
            if name == "focal_weight":
                self._enable_focal = True
            elif name == "boundary_weight":
                self._enable_boundary = True
            elif name == "ohem_weight":
                self._enable_ohem = True
            elif name == "ohem_label_smoothing":
                self._enable_ohem_ls = True
            elif name == "lovasz_weight":
                self._enable_lovasz = True
            elif name == "tversky_weight":
                self._enable_tversky = True
            elif name == "boundary_tversky_weight":
                self._enable_bd_tversky = True
            elif name == "empty_max_logit_weight":
                self._enable_empty = True
            elif name == "scale_area_beta":
                self._enable_scale_area = True
            elif name == "prompt_recon_weight":
                self._enable_prompt_recon = True
            elif name == "occ_weight":
                self._enable_occ = True
            elif name == "occ_focal_gamma":
                self._enable_occ_focal = True
            elif name == "joint_empty_weight":
                self._enable_joint_empty = True
            elif name == "aux_weight":
                self._enable_aux = True
            elif name == "corr_aux_weight":
                self._enable_corr_aux = True
            elif name == "pointrend_weight":
                self._enable_pointrend = True
            elif name == "unc_weight":
                self._enable_unc = True
            elif name == "pass1_aux_weight":
                self._enable_pass1_aux = True
            elif name == "distractor_loss_weight":
                self._enable_distractor = True
        if name == "ohem_pos_weight" and v != 1.0:
            self._enable_ohem_pw = True
        elif name == "occ_pos_weight" and v != 1.0:
            self._enable_occ_pw = True
        elif name == "ohem_top_frac" and v > self._ohem_max_frac:
            self._ohem_max_frac = float(min(1.0, v))

    def __setattr__(self, name: str, value: Any) -> None:
        if self.__dict__.get("_buffers_ready", False) and name in _VOS_LOSS_SCALAR_FIELDS:
            self._update_scalar(name, float(value))
            return
        super().__setattr__(name, value)

    # Exact `VOSLoss` dynamic setter parity (zero recompiles!)
    def set_ohem_top_frac(self, frac: float) -> None:
        self._update_scalar("ohem_top_frac", max(1e-4, min(1.0, float(frac))))

    def set_empty_max_logit_weight(self, weight: float) -> None:
        self._update_scalar("empty_max_logit_weight", max(0.0, float(weight)))

    def set_occ_pos_weight(self, weight: float) -> None:
        self._update_scalar("occ_pos_weight", max(1e-4, float(weight)))

    def set_occ_focal_gamma(self, gamma: float) -> None:
        self._update_scalar("occ_focal_gamma", max(0.0, float(gamma)))

    def set_joint_empty_weight(self, weight: float) -> None:
        self._update_scalar("joint_empty_weight", max(0.0, float(weight)))

    def set_pointrend_weight(self, weight: float) -> None:
        self._update_scalar("pointrend_weight", max(0.0, float(weight)))

    def set_lovasz_weight(self, weight: float) -> None:
        self._update_scalar("lovasz_weight", max(0.0, float(weight)))

    def set_aux_weight(self, weight: float) -> None:
        self._update_scalar("aux_weight", max(0.0, float(weight)))

    def set_boundary_tversky_weight(self, weight: float) -> None:
        self._update_scalar("boundary_tversky_weight", max(0.0, float(weight)))

    def set_corr_aux_weight(self, weight: float) -> None:
        self._update_scalar("corr_aux_weight", max(0.0, float(weight)))

    def set_unc_weight(self, weight: float) -> None:
        self._update_scalar("unc_weight", max(0.0, float(weight)))

    def set_pass1_aux_weight(self, weight: float) -> None:
        self._update_scalar("pass1_aux_weight", max(0.0, float(weight)))

    def set_distractor_loss_weight(self, weight: float) -> None:
        self._update_scalar("distractor_loss_weight", max(0.0, float(weight)))

    def _get_zero_distractor_mask(
        self, bsz: int, t_len: int, h: int, w: int, device: torch.device
    ) -> torch.Tensor:
        key = (bsz, t_len, h, w, device.type, device.index)
        buf = self._zero_distractor_cache.get(key)
        if buf is None:
            buf = torch.zeros((bsz, t_len, 1, h, w), dtype=torch.bool, device=device)
            self._zero_distractor_cache[key] = buf
        return buf

    def _mask_loss_v1_core(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        pixel_valid: torch.Tensor | None,
        frame_valid: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, t_sub, _, h, w = logits.shape
        if t_sub == 0:
            zero = logits.sum() * 0.0
            return zero, zero, zero

        bce_raw = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)

        if self._enable_focal:
            p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
            alpha_t = self._buf_focal_alpha * targets + (1.0 - self._buf_focal_alpha) * (1.0 - targets)
            focal_raw = alpha_t * ((1.0 - p_t).clamp(min=0.0).pow(self._buf_focal_gamma)) * bce_raw
            pix_loss = self._buf_bce_weight * bce_raw + self._buf_focal_weight * focal_raw
        else:
            pix_loss = self._buf_bce_weight * bce_raw

        if self._enable_boundary:
            with torch.no_grad():
                band = _morphological_boundary_band(
                    targets.reshape(bsz * t_sub, 1, h, w), radius=self.boundary_radius
                ).reshape(bsz, t_sub, 1, h, w)
                b_mult = 1.0 + self._buf_boundary_weight * band
                pix_w: torch.Tensor | None = b_mult if pixel_valid is None else (pixel_valid * b_mult)
        else:
            pix_w = pixel_valid

        if pix_w is None:
            has_valid_pix = frame_valid
            frame_bce_focal = pix_loss.mean(dim=(2, 3, 4))
        else:
            frame_pix_denom = pix_w.sum(dim=(2, 3, 4))
            has_valid_pix = (frame_pix_denom > 0.0).float() * frame_valid
            frame_bce_focal = (pix_loss * pix_w).sum(dim=(2, 3, 4)) / frame_pix_denom.clamp(min=1.0)

        if pixel_valid is None:
            inter = (probs * targets).sum(dim=(2, 3, 4))
            denom = probs.sum(dim=(2, 3, 4)) + targets.sum(dim=(2, 3, 4))
        else:
            p_masked = probs * pixel_valid
            t_masked = targets * pixel_valid
            inter = (p_masked * t_masked).sum(dim=(2, 3, 4))
            denom = p_masked.sum(dim=(2, 3, 4)) + t_masked.sum(dim=(2, 3, 4))
        frame_dice = 1.0 - (2.0 * inter + self._buf_dice_eps) / (denom + self._buf_dice_eps)

        fw = has_valid_pix * sample_weights.view(bsz, 1)
        fw_sum = fw.sum().clamp(min=1.0)
        any_valid = (fw.sum() > 0.0).float()

        loss_bf = (frame_bce_focal * fw).sum() / fw_sum * any_valid
        loss_dice = (frame_dice * fw).sum() / fw_sum * any_valid
        total = loss_bf + self._buf_dice_weight * loss_dice
        return loss_bf, loss_dice, total

    def _mask_loss_v2_core(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        pixel_valid: torch.Tensor | None,
        frame_valid: torch.Tensor,
        sample_weights: torch.Tensor,
        *,
        gt_vis_override: torch.Tensor | None = None,
        scale_w_override: torch.Tensor | None = None,
        is_soft_targets: bool = False,
        lightweight: bool = False,
        return_bd_tversky: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        bsz, t_sub, _, h, w = logits.shape
        zero = logits.sum() * 0.0
        if t_sub == 0:
            if return_bd_tversky:
                return zero, zero, zero, zero, zero, zero
            return zero, zero, zero, zero, zero

        n_frames = bsz * t_sub
        hw = h * w
        device = logits.device

        with torch.no_grad():
            if pixel_valid is None:
                valid_count = torch.full((bsz, t_sub), float(hw), dtype=torch.float32, device=device)
                has_valid_pix = frame_valid
                fg_area = (
                    targets.sum(dim=(2, 3, 4))
                    if (gt_vis_override is None or scale_w_override is None)
                    else None
                )
            else:
                valid_count = pixel_valid.sum(dim=(2, 3, 4))
                has_valid_pix = (valid_count > 0.0).float() * frame_valid
                fg_area = (
                    (targets * pixel_valid).sum(dim=(2, 3, 4))
                    if (gt_vis_override is None or scale_w_override is None)
                    else None
                )

            if gt_vis_override is not None:
                gt_vis = gt_vis_override
            else:
                assert fg_area is not None
                gt_vis = (fg_area > 0.5).float()

            if scale_w_override is not None:
                scale_w = scale_w_override
            elif self._enable_scale_area:
                assert fg_area is not None
                area_frac = torch.maximum(fg_area / valid_count.clamp(min=1.0), self._buf_scale_area_min)
                scale_w = torch.clamp(
                    (self._buf_scale_area_ref / area_frac).pow(self._buf_scale_area_beta),
                    min=1.0,
                )
                scale_w = torch.minimum(scale_w, self._buf_scale_area_max)
            else:
                scale_w = torch.ones((bsz, t_sub), dtype=torch.float32, device=device)

        fw = has_valid_pix * sample_weights.view(bsz, 1)
        fw_sum = fw.sum().clamp(min=1.0)
        any_valid = (fw.sum() > 0.0).float()

        vis_fw = fw * gt_vis * scale_w
        vis_fw_sum = vis_fw.sum().clamp(min=1.0)
        any_vis = (vis_fw.sum() > 0.0).float()

        emp_fw = fw * (1.0 - gt_vis)
        any_emp = (emp_fw.sum() > 0.0).float()

        need_ohem_band = (
            (not lightweight)
            and self._enable_ohem
            and self._enable_boundary
            and min(h, w) >= max(32, 2 * self.boundary_radius + 1)
        )
        need_bd_tversky = (
            (not lightweight)
            and self._enable_bd_tversky
            and min(h, w) >= (2 * self.boundary_radius + 1)
        )
        band: torch.Tensor | None = None
        if need_ohem_band or need_bd_tversky:
            with torch.no_grad():
                t_bin_bd = (targets > 0.0).float() if is_soft_targets else targets
                band = _morphological_boundary_band(
                    t_bin_bd.reshape(n_frames, 1, h, w), radius=self.boundary_radius
                ).reshape(bsz, t_sub, 1, h, w)

        # 1. Cutie OHEM BCE with static `k_max` + 0-D buffer mask (0 recompiles across ohem_top_frac anneal!)
        if self._enable_ohem:
            if self._enable_ohem_ls and not is_soft_targets:
                eps_ls = self._buf_ohem_label_smoothing
                t_smooth = targets * (1.0 - eps_ls) + 0.5 * eps_ls
                t_bce = torch.where(gt_vis.view(bsz, t_sub, 1, 1, 1) > 0.5, t_smooth, targets)
            else:
                t_bce = targets

            if self._enable_ohem_pw:
                bce_raw = F.binary_cross_entropy_with_logits(
                    logits, t_bce, reduction="none", pos_weight=self._buf_ohem_pos_weight
                )
            else:
                bce_raw = F.binary_cross_entropy_with_logits(logits, t_bce, reduction="none")

            if need_ohem_band and band is not None:
                with torch.no_grad():
                    b_mult = 1.0 + self._buf_boundary_weight * band
                    pix_w: torch.Tensor | None = b_mult if pixel_valid is None else (pixel_valid * b_mult)
            else:
                pix_w = pixel_valid

            k_max = min(hw, max(self.ohem_min_pixels, int(round(hw * self._ohem_max_frac))))
            if lightweight or k_max >= hw:
                if pix_w is None:
                    frame_ohem = bce_raw.mean(dim=(2, 3, 4))
                else:
                    frame_ohem = (bce_raw * pix_w).sum(dim=(2, 3, 4)) / pix_w.sum(dim=(2, 3, 4)).clamp(min=1.0)
            else:
                bce_flat = bce_raw.reshape(n_frames, hw)
                k_t = torch.round(self._buf_ohem_top_frac * float(hw)).clamp(
                    min=float(self.ohem_min_pixels), max=float(k_max)
                )
                pos_idx = torch.arange(k_max, device=device, dtype=torch.float32).unsqueeze(0)
                ohem_mask = (pos_idx < k_t).to(dtype=torch.float32)  # (1, k_max)

                if pix_w is None:
                    with torch.no_grad():
                        idx_ohem = torch.topk(
                            bce_flat, k=k_max, dim=-1, largest=True, sorted=True
                        ).indices
                    sel_bce = bce_flat.gather(1, idx_ohem)
                    frame_ohem = ((sel_bce * ohem_mask).sum(dim=1) / k_t.clamp(min=1.0)).reshape(bsz, t_sub)
                else:
                    pw_flat = pix_w.reshape(n_frames, hw)
                    with torch.no_grad():
                        score_ohem = bce_flat * pw_flat
                        if pixel_valid is not None:
                            score_ohem = score_ohem.masked_fill(
                                pixel_valid.reshape(n_frames, hw) <= 0.5, -1.0
                            )
                        idx_ohem = torch.topk(
                            score_ohem, k=k_max, dim=-1, largest=True, sorted=True
                        ).indices
                    sel_bce = bce_flat.gather(1, idx_ohem)
                    sel_w = pw_flat.gather(1, idx_ohem) * ohem_mask
                    frame_ohem = (
                        (sel_bce * sel_w).sum(dim=1) / sel_w.sum(dim=1).clamp(min=1.0)
                    ).reshape(bsz, t_sub)
            loss_ohem = (frame_ohem * fw).sum() / fw_sum * any_valid
        else:
            loss_ohem = zero

        # 2. Sampled Symmetric Lovasz-Hinge (strictly on gt_vis == 1)
        if (not lightweight) and self._enable_lovasz:
            t_lov = (targets > 0.0).float() if is_soft_targets else targets
            pv_flat_lov = None if pixel_valid is None else pixel_valid.reshape(n_frames, hw)
            frame_lovasz = _sampled_lovasz_hinge_visible(
                logits.reshape(n_frames, hw),
                t_lov.reshape(n_frames, hw),
                pv_flat_lov,
                n_pts=self.lovasz_num_points,
                error_ordered=self.lovasz_error_ordered,
            ).reshape(bsz, t_sub)
            loss_lovasz = (frame_lovasz * vis_fw).sum() / vis_fw_sum * any_vis
        else:
            loss_lovasz = zero

        # 3. Empty-Safe Tversky + Boundary-Band Tversky
        probs: torch.Tensor | None = None
        if self._enable_tversky or need_bd_tversky:
            probs = torch.sigmoid(logits)

        if self._enable_tversky:
            assert probs is not None
            if pixel_valid is None:
                tp = (probs * targets).sum(dim=(2, 3, 4))
                fp = (probs * (1.0 - targets)).sum(dim=(2, 3, 4))
                fn = ((1.0 - probs) * targets).sum(dim=(2, 3, 4))
            else:
                p_m = probs * pixel_valid
                t_m = targets * pixel_valid
                tp = (p_m * t_m).sum(dim=(2, 3, 4))
                fp = (p_m * (1.0 - targets)).sum(dim=(2, 3, 4))
                fn = ((1.0 - probs) * t_m).sum(dim=(2, 3, 4))
            frame_tversky = 1.0 - (tp + self._buf_dice_eps) / (
                tp + self._buf_tversky_alpha * fp + self._buf_tversky_beta * fn + self._buf_dice_eps
            )
            loss_tversky = (frame_tversky * vis_fw).sum() / vis_fw_sum * any_vis
        else:
            loss_tversky = zero

        if need_bd_tversky and band is not None:
            assert probs is not None
            bw = band if pixel_valid is None else (band * pixel_valid)
            p_b = probs * bw
            t_b = targets * bw
            tp_b = (p_b * targets).sum(dim=(2, 3, 4))
            fp_b = (p_b * (1.0 - targets)).sum(dim=(2, 3, 4))
            fn_b = ((1.0 - probs) * t_b).sum(dim=(2, 3, 4))
            frame_bd_tv = 1.0 - (tp_b + self._buf_dice_eps) / (
                tp_b + self._buf_tversky_alpha * fp_b + self._buf_tversky_beta * fn_b + self._buf_dice_eps
            )
            loss_bd_tversky = (frame_bd_tv * vis_fw).sum() / vis_fw_sum * any_vis
        else:
            loss_bd_tversky = zero

        # 4. Empty-Frame Suppression
        if self._enable_empty:
            k_emp = min(self.empty_topk_pixels, hw)
            if pixel_valid is None:
                if k_emp >= hw:
                    frame_empty = F.softplus(logits + self._buf_empty_max_logit_margin).mean(dim=(2, 3, 4))
                else:
                    top_z = torch.topk(
                        logits.reshape(n_frames, hw), k=k_emp, dim=-1, largest=True, sorted=False
                    ).values
                    frame_empty = (
                        F.softplus(top_z + self._buf_empty_max_logit_margin).mean(dim=-1).reshape(bsz, t_sub)
                    )
            else:
                masked_logits = logits.masked_fill(pixel_valid <= 0.5, -1e4)
                if k_emp >= hw:
                    frame_empty = F.softplus(masked_logits + self._buf_empty_max_logit_margin).mean(dim=(2, 3, 4))
                else:
                    top_z = torch.topk(
                        masked_logits.reshape(n_frames, hw), k=k_emp, dim=-1, largest=True, sorted=False
                    ).values
                    frame_empty = (
                        F.softplus(top_z + self._buf_empty_max_logit_margin).mean(dim=-1).reshape(bsz, t_sub)
                    )
            loss_empty = (frame_empty * emp_fw).sum() / fw_sum * any_emp
        else:
            loss_empty = zero

        total = (
            self._buf_ohem_weight * loss_ohem
            + self._buf_lovasz_weight * loss_lovasz
            + self._buf_tversky_weight * loss_tversky
            + self._buf_boundary_tversky_weight * loss_bd_tversky
            + self._buf_empty_max_logit_weight * loss_empty
        )
        if return_bd_tversky:
            return loss_ohem, loss_lovasz, loss_tversky, loss_empty, total, loss_bd_tversky
        return loss_ohem, loss_lovasz, loss_tversky, loss_empty, total

    def _core_forward(
        self,
        mask_logits: torch.Tensor,
        target_masks: torch.Tensor,
        occ_logits: torch.Tensor | None,
        valid_frame_mask: torch.Tensor | None,
        ignore_pixel_mask: torch.Tensor | None,
        sample_weights: torch.Tensor | None,
        aux_mask_logits: Sequence[torch.Tensor] | None,
        corr_aux_dict: dict[str, Any] | Sequence[Any] | None,
        eff_corr_w_buf: torch.Tensor,
        point_logits: torch.Tensor | None,
        point_coords: torch.Tensor | None,
        point_valid: torch.Tensor | None,
        eff_pr_w_buf: torch.Tensor,
        unc_logits: torch.Tensor | None = None,
        pass1_mask_logits_s4: torch.Tensor | None = None,
        eff_unc_w_buf: torch.Tensor | None = None,
        eff_p1_w_buf: torch.Tensor | None = None,
        distractor_mask: torch.Tensor | None = None,
        eff_dist_w_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Pure-tensor FP32 VOSLoss core (ZERO `.item()`, ZERO Python-float guards -> 0 graph breaks!)."""
        with torch.amp.autocast(device_type=mask_logits.device.type, enabled=False):
            logits = mask_logits.float()
            targets = target_masks.float()
            if logits.ndim == 4:
                logits = logits.unsqueeze(2)
            if targets.ndim == 4:
                targets = targets.unsqueeze(2)
            if logits.shape != targets.shape:
                if logits.shape[:3] == targets.shape[:3]:
                    bsz_r, t_r, c_r = logits.shape[:3]
                    logits = F.interpolate(
                        logits.reshape(bsz_r * t_r, c_r, logits.shape[-2], logits.shape[-1]),
                        size=(targets.shape[-2], targets.shape[-1]),
                        mode="bilinear",
                        align_corners=False,
                    ).reshape_as(targets)
                else:
                    raise ValueError(
                        f"mask_logits shape {logits.shape} incompatible with target_masks {targets.shape}"
                    )

            bsz, t_len, _, h, w = logits.shape
            device = logits.device

            if valid_frame_mask is None:
                vf = torch.ones((bsz, t_len), dtype=torch.float32, device=device)
            else:
                vf = valid_frame_mask.to(device=device, dtype=torch.float32)

            ign_full: torch.Tensor | None
            pv: torch.Tensor | None
            if ignore_pixel_mask is None:
                ign_full = None
                pv = None
            else:
                ign = ignore_pixel_mask.to(device=device, dtype=torch.float32)
                if ign.ndim == 4:
                    ign = ign.unsqueeze(2)
                if ign.shape[-2:] != (h, w):
                    ign = F.interpolate(
                        ign.reshape(bsz * t_len, 1, ign.shape[-2], ign.shape[-1]),
                        size=(h, w),
                        mode="nearest",
                    ).reshape(bsz, t_len, 1, h, w)
                ign_full = ign.clamp(0.0, 1.0)
                pv = (1.0 - ign_full) * vf.view(bsz, t_len, 1, 1, 1)

            if sample_weights is None:
                sw = torch.ones((bsz,), dtype=torch.float32, device=device)
            else:
                sw = sample_weights.to(device=device, dtype=torch.float32)

            zero = logits.sum() * 0.0
            logits_prop = logits[:, 1:].contiguous() if t_len > 1 else logits[:, 1:]
            targets_prop = targets[:, 1:].contiguous() if t_len > 1 else targets[:, 1:]
            pv_prop = None if pv is None else pv[:, 1:].contiguous()
            pv_t0 = None if pv is None else pv[:, :1].contiguous()

            if t_len > 1:
                with torch.no_grad():
                    if pv_prop is None:
                        fg_prop = targets_prop.sum(dim=(2, 3, 4))
                        valid_area_prop = torch.full(
                            (bsz, t_len - 1), float(h * w), dtype=torch.float32, device=device
                        )
                    else:
                        fg_prop = (targets_prop * pv_prop).sum(dim=(2, 3, 4))
                        valid_area_prop = pv_prop.sum(dim=(2, 3, 4)).clamp(min=1.0)
                    gt_vis_prop = (fg_prop > 0.5).float()
                    if self.loss_version == "v2" and self._enable_scale_area:
                        area_frac_prop = torch.maximum(
                            fg_prop / valid_area_prop, self._buf_scale_area_min
                        )
                        scale_w_prop = torch.clamp(
                            (self._buf_scale_area_ref / area_frac_prop).pow(self._buf_scale_area_beta),
                            min=1.0,
                        )
                        scale_w_prop = torch.minimum(scale_w_prop, self._buf_scale_area_max)
                    else:
                        scale_w_prop = torch.ones((bsz, t_len - 1), dtype=torch.float32, device=device)
            else:
                gt_vis_prop = None
                scale_w_prop = None

            if self.loss_version == "v1":
                if t_len > 1:
                    prop_bf, prop_dice, prop_total = self._mask_loss_v1_core(
                        logits_prop, targets_prop, pv_prop, vf[:, 1:], sw
                    )
                else:
                    prop_bf = prop_dice = prop_total = zero
                prop_lovasz = zero
                prop_empty = zero
                prop_bd_tversky = zero
            else:
                if t_len > 1:
                    (
                        prop_bf,
                        prop_lovasz,
                        prop_dice,
                        prop_empty,
                        prop_total,
                        prop_bd_tversky,
                    ) = self._mask_loss_v2_core(
                        logits_prop,
                        targets_prop,
                        pv_prop,
                        vf[:, 1:],
                        sw,
                        gt_vis_override=gt_vis_prop,
                        scale_w_override=scale_w_prop,
                        is_soft_targets=False,
                        return_bd_tversky=True,
                    )
                else:
                    prop_bf = prop_lovasz = prop_dice = prop_empty = prop_total = prop_bd_tversky = zero

            total_loss = prop_total

            if self._enable_prompt_recon:
                logits_t0 = logits[:, :1].contiguous()
                targets_t0 = targets[:, :1].contiguous()
                if self.loss_version == "v1":
                    _, _, recon_loss = self._mask_loss_v1_core(
                        logits_t0, targets_t0, pv_t0, vf[:, :1], sw
                    )
                else:
                    _, _, _, _, recon_loss = self._mask_loss_v2_core(
                        logits_t0, targets_t0, pv_t0, vf[:, :1], sw, lightweight=True
                    )
                total_loss = total_loss + self._buf_prompt_recon_weight * recon_loss
            else:
                recon_loss = zero

            occ_sub: torch.Tensor | None = None
            if occ_logits is not None and t_len > 1:
                occ_l = occ_logits.float()
                if occ_l.ndim == 3:
                    occ_l = occ_l[:, :, 0]
                occ_sub = occ_l[:, 1:]

            if occ_sub is not None and self._enable_occ and t_len > 1:
                assert gt_vis_prop is not None
                if self._enable_occ_pw:
                    occ_bce = F.binary_cross_entropy_with_logits(
                        occ_sub, gt_vis_prop, reduction="none", pos_weight=self._buf_occ_pos_weight
                    )
                else:
                    occ_bce = F.binary_cross_entropy_with_logits(occ_sub, gt_vis_prop, reduction="none")
                if self._enable_occ_focal:
                    occ_p = torch.sigmoid(occ_sub)
                    occ_pt = occ_p * gt_vis_prop + (1.0 - occ_p) * (1.0 - gt_vis_prop)
                    occ_bce = ((1.0 - occ_pt).clamp(min=0.0).pow(self._buf_occ_focal_gamma)) * occ_bce
                fw_occ = vf[:, 1:] * sw.view(bsz, 1)
                fw_occ_sum = fw_occ.sum().clamp(min=1.0)
                any_valid_occ = (fw_occ.sum() > 0.0).float()
                occ_loss = (occ_bce * fw_occ).sum() / fw_occ_sum * any_valid_occ
                total_loss = total_loss + self._buf_occ_weight * occ_loss
            else:
                occ_loss = zero

            if occ_sub is not None and self._enable_joint_empty and t_len > 1:
                assert gt_vis_prop is not None
                if pv_prop is None:
                    has_vp_je = vf[:, 1:]
                else:
                    has_vp_je = (pv_prop.sum(dim=(2, 3, 4)) > 0.0).float() * vf[:, 1:]
                fw_je = has_vp_je * sw.view(bsz, 1)
                fw_je_sum = fw_je.sum().clamp(min=1.0)
                emp_fw_je = fw_je * (1.0 - gt_vis_prop)
                any_emp_je = (emp_fw_je.sum() > 0.0).float()
                # Inline joint-empty with 0-D GPU `_buf_empty_max_logit_margin` (zero Python float capture!)
                hw_je = h * w
                n_fr_je = bsz * (t_len - 1)
                log_p = (
                    F.logsigmoid(occ_sub).view(bsz, t_len - 1, 1, 1, 1) + F.logsigmoid(logits_prop)
                ).clamp(max=-1e-6)
                z_joint = log_p - torch.log((-torch.expm1(log_p)).clamp(min=1e-7))
                if pv_prop is not None:
                    z_joint = z_joint.masked_fill(pv_prop <= 0.5, -1e4)
                k_emp_je = min(max(1, self.empty_topk_pixels), hw_je)
                if k_emp_je >= hw_je:
                    frame_jemp = F.softplus(z_joint + self._buf_empty_max_logit_margin).mean(dim=(2, 3, 4))
                else:
                    top_zj = torch.topk(
                        z_joint.reshape(n_fr_je, hw_je), k=k_emp_je, dim=-1, largest=True, sorted=False
                    ).values
                    frame_jemp = (
                        F.softplus(top_zj + self._buf_empty_max_logit_margin)
                        .mean(dim=-1)
                        .reshape(bsz, t_len - 1)
                    )
                joint_empty_loss = (frame_jemp * emp_fw_je).sum() / fw_je_sum * any_emp_je
                total_loss = total_loss + self._buf_joint_empty_weight * joint_empty_loss
            else:
                joint_empty_loss = zero

            aux_loss_total = zero
            if aux_mask_logits and self._enable_aux and t_len > 1:
                n_aux = len(aux_mask_logits)
                ign_prop = None if ign_full is None else ign_full[:, 1:].contiguous()
                for aux in aux_mask_logits:
                    aux_f = aux.float()
                    if aux_f.ndim == 4:
                        aux_f = aux_f.unsqueeze(2)
                    aux_prop = aux_f[:, 1:].contiguous()
                    ha, wa = aux_prop.shape[-2], aux_prop.shape[-1]
                    if self.loss_version == "v1":
                        if (ha, wa) != (h, w):
                            b_a, t_a, c_a = aux_prop.shape[:3]
                            aux_prop = F.interpolate(
                                aux_prop.reshape(b_a * t_a, c_a, ha, wa),
                                size=(h, w),
                                mode="bilinear",
                                align_corners=False,
                            ).reshape(b_a, t_a, c_a, h, w)
                        _, _, a_loss = self._mask_loss_v1_core(
                            aux_prop, targets_prop, pv_prop, vf[:, 1:], sw
                        )
                    else:
                        if self.aux_native_res and (ha, wa) != (h, w):
                            t_aux, ign_aux = VOSLoss._downsample_for_aux(
                                targets_prop, ign_prop, ha, wa
                            )
                            pv_aux = (
                                None
                                if ign_aux is None
                                else (1.0 - ign_aux) * vf[:, 1:].view(bsz, t_len - 1, 1, 1, 1)
                            )
                            _, _, _, _, a_loss = self._mask_loss_v2_core(
                                aux_prop,
                                t_aux,
                                pv_aux,
                                vf[:, 1:],
                                sw,
                                gt_vis_override=gt_vis_prop,
                                scale_w_override=scale_w_prop,
                                is_soft_targets=True,
                                lightweight=True,
                            )
                        else:
                            if (ha, wa) != (h, w):
                                b_a, t_a, c_a = aux_prop.shape[:3]
                                aux_prop = F.interpolate(
                                    aux_prop.reshape(b_a * t_a, c_a, ha, wa),
                                    size=(h, w),
                                    mode="bilinear",
                                    align_corners=False,
                                ).reshape(b_a, t_a, c_a, h, w)
                            _, _, _, _, a_loss = self._mask_loss_v2_core(
                                aux_prop,
                                targets_prop,
                                pv_prop,
                                vf[:, 1:],
                                sw,
                                gt_vis_override=gt_vis_prop,
                                scale_w_override=scale_w_prop,
                                is_soft_targets=False,
                            )
                    aux_loss_total = aux_loss_total + (a_loss / float(n_aux))
                total_loss = total_loss + self._buf_aux_weight * aux_loss_total

            if corr_aux_dict and self._enable_corr_aux and t_len > 1:
                corr_aux_loss = compute_corr_aux_loss(
                    corr_aux_dict,
                    targets,
                    gt_vis_prop,
                    valid_frame_mask=vf[:, 1:],
                    sample_weights=sw,
                    dice_eps=self._buf_dice_eps,  # type: ignore[arg-type]
                )
                total_loss = total_loss + eff_corr_w_buf * corr_aux_loss
            else:
                corr_aux_loss = zero

            if point_logits is not None and point_coords is not None and self._enable_pointrend and t_len > 1:
                pointrend_loss = compute_pointrend_loss(
                    point_logits,
                    point_coords,
                    targets,
                    gt_vis=gt_vis_prop,
                    valid_frame_mask=vf[:, 1:],
                    ignore_pixel_mask=ign_full,
                    point_valid=point_valid,
                    sample_weights=sw,
                )
                total_loss = total_loss + eff_pr_w_buf * pointrend_loss
            else:
                pointrend_loss = zero

            if pass1_mask_logits_s4 is not None and self._enable_pass1_aux and t_len > 1:
                p1_f = pass1_mask_logits_s4.float()
                if p1_f.ndim == 4:
                    p1_f = p1_f.unsqueeze(2)
                p1_prop = p1_f[:, 1:].contiguous()
                h4_p, w4_p = int(p1_prop.shape[-2]), int(p1_prop.shape[-1])
                ign_prop_p1 = None if ign_full is None else ign_full[:, 1:].contiguous()
                if self.loss_version == "v1":
                    if (h4_p, w4_p) != (h, w):
                        b_p, t_p, c_p = p1_prop.shape[:3]
                        p1_up = F.interpolate(
                            p1_prop.reshape(b_p * t_p, c_p, h4_p, w4_p),
                            size=(h, w),
                            mode="bilinear",
                            align_corners=False,
                        ).reshape(b_p, t_p, c_p, h, w)
                    else:
                        p1_up = p1_prop
                    _, _, pass1_s4_loss = self._mask_loss_v1_core(
                        p1_up, targets_prop, pv_prop, vf[:, 1:], sw
                    )
                else:
                    t_p1, ign_p1 = VOSLoss._downsample_for_aux(targets_prop, ign_prop_p1, h4_p, w4_p)
                    pv_p1 = (
                        None
                        if ign_p1 is None
                        else (1.0 - ign_p1) * vf[:, 1:].view(bsz, t_len - 1, 1, 1, 1)
                    )
                    _, _, _, _, pass1_s4_loss = self._mask_loss_v2_core(
                        p1_prop,
                        t_p1,
                        pv_p1,
                        vf[:, 1:],
                        sw,
                        gt_vis_override=gt_vis_prop,
                        scale_w_override=scale_w_prop,
                        is_soft_targets=True,
                        lightweight=True,
                    )
                w_p1 = eff_p1_w_buf if eff_p1_w_buf is not None else self._buf_pass1_aux_weight
                total_loss = total_loss + w_p1 * pass1_s4_loss
            else:
                pass1_s4_loss = zero

            if unc_logits is not None and pass1_mask_logits_s4 is not None and self._enable_unc and t_len > 1:
                unc_loss = compute_uncertainty_loss(
                    unc_logits,
                    pass1_mask_logits_s4,
                    targets,
                    gt_vis=gt_vis_prop,
                    valid_frame_mask=vf[:, 1:],
                    ignore_pixel_mask=ign_full,
                    sample_weights=sw,
                )
                w_unc = eff_unc_w_buf if eff_unc_w_buf is not None else self._buf_unc_weight
                total_loss = total_loss + w_unc * unc_loss
            else:
                unc_loss = zero

            if distractor_mask is not None and self._enable_distractor and t_len > 1:
                distractor_loss = compute_distractor_loss(
                    logits,
                    targets,
                    distractor_mask,
                    valid_frame_mask=vf,
                    ignore_pixel_mask=ign_full,
                    sample_weights=sw,
                    margin=self._buf_distractor_margin,
                    gamma=self._buf_distractor_gamma,
                    guard_radius=self.distractor_guard_radius,
                    slice_prop=True,
                )
                w_dist = eff_dist_w_buf if eff_dist_w_buf is not None else self._buf_distractor_loss_weight
                total_loss = total_loss + w_dist * distractor_loss
            else:
                distractor_loss = zero

            return (
                total_loss,
                prop_bf,
                prop_dice,
                occ_loss,
                joint_empty_loss,
                recon_loss,
                aux_loss_total,
                corr_aux_loss,
                pointrend_loss,
                prop_lovasz,
                prop_bd_tversky,
                prop_empty,
                pass1_s4_loss,
                unc_loss,
                distractor_loss,
            )

    def forward(
        self,
        mask_logits: torch.Tensor,
        target_masks: torch.Tensor,
        *,
        occ_logits: torch.Tensor | None = None,
        valid_frame_mask: torch.Tensor | None = None,
        ignore_pixel_mask: torch.Tensor | None = None,
        sample_weights: torch.Tensor | None = None,
        aux_mask_logits: Sequence[torch.Tensor] | None = None,
        corr_aux_dict: dict[str, Any] | Sequence[Any] | None = None,
        corr_aux_weight: float | None = None,
        point_logits: torch.Tensor | None = None,
        point_coords: torch.Tensor | None = None,
        point_valid: torch.Tensor | None = None,
        pointrend_weight: float | None = None,
        unc_logits: torch.Tensor | None = None,
        pass1_mask_logits_s4: torch.Tensor | None = None,
        unc_weight: float | None = None,
        pass1_aux_weight: float | None = None,
        distractor_mask: torch.Tensor | None = None,
        distractor_loss_weight: float | None = None,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Ensure 0-D scalar buffers reside on input device (VOSLoss originally has no params/buffers!)
        if self._buf_aux_weight.device != mask_logits.device:
            self.to(mask_logits.device)

        if corr_aux_weight is None:
            eff_corr_buf = self._buf_corr_aux_weight
        else:
            cw = max(0.0, float(corr_aux_weight))
            if cw > 0.0:
                self._enable_corr_aux = True
            self._buf_call_corr_aux_weight.fill_(cw)
            eff_corr_buf = self._buf_call_corr_aux_weight

        if pointrend_weight is None:
            eff_pr_buf = self._buf_pointrend_weight
        else:
            pw = max(0.0, float(pointrend_weight))
            if pw > 0.0:
                self._enable_pointrend = True
            self._buf_call_pointrend_weight.fill_(pw)
            eff_pr_buf = self._buf_call_pointrend_weight

        if unc_weight is None:
            eff_unc_buf = self._buf_unc_weight
        else:
            uw = max(0.0, float(unc_weight))
            if uw > 0.0:
                self._enable_unc = True
            self._buf_call_unc_weight.fill_(uw)
            eff_unc_buf = self._buf_call_unc_weight

        if pass1_aux_weight is None:
            eff_p1_buf = self._buf_pass1_aux_weight
        else:
            p1w = max(0.0, float(pass1_aux_weight))
            if p1w > 0.0:
                self._enable_pass1_aux = True
            self._buf_call_pass1_aux_weight.fill_(p1w)
            eff_p1_buf = self._buf_call_pass1_aux_weight

        if distractor_loss_weight is None:
            eff_dist_buf = self._buf_distractor_loss_weight
        else:
            dw = max(0.0, float(distractor_loss_weight))
            if dw > 0.0:
                self._enable_distractor = True
            self._buf_call_distractor_loss_weight.fill_(dw)
            eff_dist_buf = self._buf_call_distractor_loss_weight

        eff_dist_mask: torch.Tensor | None
        if self._enable_distractor:
            t_shape = target_masks.shape
            t_bsz, t_t = int(t_shape[0]), int(t_shape[1])
            t_h, t_w = int(t_shape[-2]), int(t_shape[-1])
            if distractor_mask is None:
                eff_dist_mask = self._get_zero_distractor_mask(t_bsz, t_t, t_h, t_w, mask_logits.device)
            elif distractor_mask.dtype == torch.bool:
                eff_dist_mask = (
                    distractor_mask.unsqueeze(2) if distractor_mask.ndim == 4 else distractor_mask
                )
            else:
                eff_dist_mask = distractor_mask > 0.5
                if eff_dist_mask.ndim == 4:
                    eff_dist_mask = eff_dist_mask.unsqueeze(2)
        else:
            eff_dist_mask = None

        (
            total_loss,
            prop_bf,
            prop_dice,
            occ_loss,
            joint_empty_loss,
            recon_loss,
            aux_loss_total,
            corr_aux_loss,
            pointrend_loss,
            prop_lovasz,
            prop_bd_tversky,
            prop_empty,
            pass1_s4_loss,
            unc_loss,
            distractor_loss,
        ) = self._compiled_core(
            mask_logits,
            target_masks,
            occ_logits,
            valid_frame_mask,
            ignore_pixel_mask,
            sample_weights,
            aux_mask_logits,
            corr_aux_dict,
            eff_corr_buf,
            point_logits,
            point_coords,
            point_valid,
            eff_pr_buf,
            unc_logits,
            pass1_mask_logits_s4,
            eff_unc_buf,
            eff_p1_buf,
            eff_dist_mask,
            eff_dist_buf,
        )

        if not return_metrics:
            return total_loss, {}

        metrics: dict[str, float] = {
            "loss_total": float(total_loss.detach().item()),
            "loss_bce_focal": float(prop_bf.detach().item()),
            "loss_dice": float(prop_dice.detach().item()),
            "loss_occ": float(occ_loss.detach().item()),
            "loss_joint_empty": float(joint_empty_loss.detach().item()),
            "loss_recon": float(recon_loss.detach().item()),
            "loss_aux": float(aux_loss_total.detach().item()),
            "loss_corr_aux": float(corr_aux_loss.detach().item()),
            "loss_pointrend": float(pointrend_loss.detach().item()),
            "loss_pass1_s4": float(pass1_s4_loss.detach().item()),
            "loss_unc": float(unc_loss.detach().item()),
            "loss_distractor": float(distractor_loss.detach().item()),
        }
        if self.loss_version == "v2":
            metrics["loss_ohem_bce"] = metrics["loss_bce_focal"]
            metrics["loss_lovasz"] = float(prop_lovasz.detach().item())
            metrics["loss_tversky"] = metrics["loss_dice"]
            metrics["loss_bd_tversky"] = float(prop_bd_tversky.detach().item())
            metrics["loss_empty"] = float(prop_empty.detach().item())
        return total_loss, metrics


def make_compilable_vos_loss(
    criterion: VOSLoss | CompilableVOSLoss | nn.Module,
    *,
    device: torch.device | str | None = None,
    mode: str = "default",
    dynamic: bool = False,
    fullgraph: bool = True,
    ohem_max_frac: float | None = None,
    compile_core: bool = True,
) -> Any:
    """Wrap `VOSLoss` into a 0-D buffer-backed, zero-recompile `CompilableVOSLoss`.

    If `criterion` is already a `CompilableVOSLoss` or a custom fused Triton loss (not
    plain `VOSLoss`), preserves it intact so stacking with `fused_vos_loss_v2` is safe.
    """
    if isinstance(criterion, CompilableVOSLoss):
        if device is not None:
            criterion.to(device)
        return criterion
    if type(criterion) is not VOSLoss:
        return criterion
    return CompilableVOSLoss(
        criterion,
        device=device,
        ohem_max_frac=ohem_max_frac,
        compile_core=compile_core,
        mode=mode,
        dynamic=dynamic,
        fullgraph=fullgraph,
    )


def apply_regional_compile(
    model: nn.Module,
    criterion: VOSLoss | CompilableVOSLoss | None = None,
    *,
    mode: str = "default",
    dynamic: bool = False,
    fullgraph: bool = True,
    compile_gdn2_prologue: bool = True,
    patch_1x1_channels_last: bool = False,
    ohem_max_frac: float | None = None,
) -> Any:
    """Surgically compile ONLY pure-PyTorch regions of a VOS model (+ optional `VOSLoss`).

    Wraps:
      - `stem`, `patch_embed`, `anchor_tok` (`encode` & `project_to_decoder`), `enc2d`,
        `compressor`, `corr_enc`, `mid_corr_block`, `decoder` (using `mod.compile(...)`
        in-place so `state_dict()`, `partition_vos_model()`, `PowerModelEMA`, and `DDP`
        parameter names/identities are 100% preserved!)
      - Optional `gdn2` gate+salience prologue (`compile_gdn2_prologue=True`), leaving
        `wq/wk/wv/wo` (`FP8Linear`) and Triton GDN2 kernels 100% eager.
      - Optional `criterion` wrapped in `CompilableVOSLoss` (0-D GPU buffers for all
        annealed scalar weights/ratios -> ZERO recompiles across steps!).

    Explicitly NEVER compiles `VOSHybridBlock` (`blocks`), `HyenaND3D`, `FlashAttention3D`,
    `FP8Linear`, or `VOSMLP` — guaranteeing ZERO recompiles on step-2500 `FP8 -> BF16` cooldown!

    Returns:
      - `model` when `criterion is None`
      - `(model, compiled_criterion)` when `criterion is not None`
    Also attaches `model._regional_compile_report` (`RegionalCompileReport`).
    """
    configure_dynamo_for_regional_compile()
    raw = _unwrap_module(model)
    report = RegionalCompileReport(mode=str(mode), dynamic=bool(dynamic), fullgraph=bool(fullgraph))

    if patch_1x1_channels_last:
        report.channels_last_1x1_convs = patch_channels_last_1x1(raw)

    # Remove `@torch._dynamo.disable` graph break on `AllPairsAnchorCostVolumeV2._get_coords`
    report.patched_coords_modules = _patch_anchor_cv_coords_for_compile(raw)

    # 1. Compile standard pure-PyTorch `nn.Module` regions in-place via `mod.compile(...)`
    for attr in REGIONAL_COMPILE_MODULE_ATTRS:
        mod = getattr(raw, attr, None)
        if not isinstance(mod, nn.Module):
            continue
        mod.compile(mode=mode, dynamic=bool(dynamic), fullgraph=bool(fullgraph))
        report.compiled_regions.append(attr)

    # 2. `PromptAnchorTokenizer` is invoked via `.encode(...)` (not `__call__`!), so wrap `.encode` directly!
    anchor_tok = getattr(raw, "anchor_tok", None)
    if isinstance(anchor_tok, nn.Module):
        if hasattr(anchor_tok, "encode") and callable(anchor_tok.encode):
            if not getattr(anchor_tok, "_encode_compiled", False):
                anchor_tok._orig_encode = anchor_tok.encode
                anchor_tok.encode = torch.compile(  # type: ignore[method-assign]
                    anchor_tok.encode, mode=mode, dynamic=bool(dynamic), fullgraph=bool(fullgraph)
                )
                anchor_tok._encode_compiled = True
            report.compiled_regions.append("anchor_tok.encode")
        if (
            getattr(anchor_tok, "to_dec", None) is not None
            and hasattr(anchor_tok, "project_to_decoder")
            and callable(anchor_tok.project_to_decoder)
            and not getattr(anchor_tok, "_proj_dec_compiled", False)
        ):
            anchor_tok._orig_project_to_decoder = anchor_tok.project_to_decoder
            anchor_tok.project_to_decoder = torch.compile(  # type: ignore[method-assign]
                anchor_tok.project_to_decoder,
                mode=mode,
                dynamic=bool(dynamic),
                fullgraph=bool(fullgraph),
            )
            anchor_tok._proj_dec_compiled = True
            report.compiled_regions.append("anchor_tok.project_to_decoder")

    # 3. Optional GDN2 pure-PyTorch gate+salience prologue compilation
    if compile_gdn2_prologue:
        report.compiled_gdn2_prologues = _patch_gdn2_compiled_prologue(
            raw, mode=mode, dynamic=bool(dynamic), fullgraph=bool(fullgraph)
        )
        if report.compiled_gdn2_prologues > 0:
            report.compiled_regions.append(f"gdn2_prologue(x{report.compiled_gdn2_prologues})")

    raw._regional_compile_report = report  # type: ignore[attr-defined]
    if model is not raw:
        model._regional_compile_report = report  # type: ignore[attr-defined]

    if criterion is None:
        return model

    dev = _infer_model_device(raw)
    compiled_crit = make_compilable_vos_loss(
        criterion,
        device=dev,
        mode=mode,
        dynamic=bool(dynamic),
        fullgraph=bool(fullgraph),
        ohem_max_frac=ohem_max_frac,
        compile_core=True,
    )
    report.compiled_criterion = True
    report.compiled_regions.append("criterion")
    return model, compiled_crit
