"""Task G1 Parts 3 & 4: Cross-Block `A -> H` `defer_out` + `4H:4A` Seam-1 / Seam-2 NVFP4 Fusions (`sm_103a`).

Clean, reversible, zero-upstream-edit drop-in speedup bundle for Walnut `H4-K4` (`CorrHyena4DV3`,
`HHAAHHAA` & `HAHAHAHA`, `D=2048, kernel_groups=256`) on `NVIDIA GB300` (`sm_103a`):

  1. **Part 3 — Cross-Block `defer_out` on `A -> H` Transitions (`patch_hyena_a_to_h_defer_out`):**
     - Adds `forward_flat_registers_pending` and `forward_flat_registers` support to `'H'` (`HyenaND3D`)
       blocks (`VOSHybridBlock` with `kind == "H"`), preserving exact register identity pass-through
       (`[:, :R]` untouched across both `HyenaND3D` and `'H'` MLP/`VideoGroupedMoE`) and supporting both
       `defer_output_residual=False` and `defer_output_residual=True`.
     - Eliminates the `A -> H` `out_base + out_delta` flush, the non-contiguous `x_cat[:, R:]` `.contiguous()`
       HBM copy, and all `SliceBackward0` `268 MB` zero-memset + `aten::add_` passes across `A <-> H`
       and `mid_corr_block` seams via 1-pass `0`-spill Triton kernels (`walnut_g1::*`).
     - Composes cleanly with `ALF` (`AttentionLatentFeedback`, `Start25` `active=False` & `active=True`
       2-pass / streaming carry), `VideoGroupedMoE`, `mid_corr_block`, `torch.compile(fullgraph=True)`,
       and `DDP(static_graph=True)` on both `HHAAHHAA` and `HAHAHAHA`.

  2. **Part 4a — Seam-1 `(qs, ks, vs)` Save vs Recompute (`patch_hyena_seam1_save_qkv_spatial`):**
     - Toggleable (`save_qkv_spatial=True/False`) Seam-1 forward/backward for both zero-transpose
       `BTCHW` (`hyena_nvsubq_sm103`) and `BHL` (`hyena_nd`) layouts.
     - Saves `(qs, ks, vs)` from forward `dw2d_3stream` when gradients are enabled and skips the
       redundant 3-stream `3x3` spatial depthwise conv recompute in backward (`-1.25 to -1.52 ms/step`
       on `400M 4H:4A` for `+1.69..3.00 GiB` on `256 GiB` GB300; `0 B` extra VRAM in `eval`/`no_grad`).

  3. **Part 4b — Fused Seam-2 `conv1d_t + outer_gate + RMSNorm -> NVFP4 RHT` (`patch_hyena_seam2_nvfp4_rht`):**
     - Targets interior `'H'` blocks (`blocks[1..n_blocks-2]`) where `Q1` NVFP4 `wo_fn` is active
       (which previously bypassed fused Seam-2 `wo` and fell back to unfused `hyena_q3_post_fft` +
       standalone `wo_fn(y_blh)`).
     - Single-load `128x128` `0`-spill Triton kernel fuses `RMSNorm` (`ms_part` reduction + `out_norm_w`
       scaling) directly into `Q64` Hadamard RHT + Dual-Axis delayed-`amax_ring` `NVFP4` (`E2M1` +
       `SWIZZLE_32_4_4` `E4M3` block scales + `QKV_SITE_O_IN` `atomic_max`), eliminating `rms_scale_blh`
       and the `y_blh` HBM write/re-read round-trip.
     - Saves `y_pre` (`0.00 B` extra VRAM vs saving `y_blh`) to eliminate the `conv1d_t` `h_tot`
       recompute in Seam-2 backward while keeping `0/0 B` `ptxas-blackwell -arch=sm_103a` spills.
"""

from __future__ import annotations

import types
import weakref
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos import hyena_nd as _so_hnd
from second_opt.vos import models as _so_models
from second_opt.vos import nvfp4_mlp as _so_nv4m
from second_opt.vos import nvfp4_qkv as _so_nv4q
from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as _so_nvsubq

_HAS_TRITON: bool = bool(_so_nv4m._HAS_TRITON)
if _HAS_TRITON:
    import triton
    import triton.language as tl
else:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


_WALNUT_G1_AUTOCAST_LIB = torch.library.Library("walnut_g1", "IMPL", "AutocastCUDA")

_G1_COMPILED_KERNELS: dict[Any, Any] = {}
_G1_CK_CACHE: dict[Any, tuple[Any, Any, Any]] = {}
_G1_EMPTY_SENTINELS: dict[tuple[int | None, torch.dtype], torch.Tensor] = {}


def get_g1_compiled_kernels() -> dict[Any, Any]:
    """Return a snapshot of all compiled Triton kernels launched by `walnut_g1` for PTXAS spill auditing."""
    return dict(_G1_COMPILED_KERNELS)


def clear_g1_caches() -> None:
    """Clear compiled-kernel launcher and empty-sentinel caches."""
    _G1_COMPILED_KERNELS.clear()
    _G1_CK_CACHE.clear()
    _G1_EMPTY_SENTINELS.clear()


def _g1_record_kernel(key: Any, ck: Any) -> None:
    if ck is not None and (not torch.cuda.is_initialized() or not torch.cuda.is_current_stream_capturing()):
        _G1_COMPILED_KERNELS[key] = ck


def _unwrap_model(model: nn.Module) -> nn.Module:
    raw: nn.Module = model
    while hasattr(raw, "module") or hasattr(raw, "_orig_mod"):
        nxt = getattr(raw, "module", None)
        if not isinstance(nxt, nn.Module):
            nxt = getattr(raw, "_orig_mod", None)
        if not isinstance(nxt, nn.Module) or nxt is raw:
            break
        raw = nxt
    return raw


def _is_fake_or_abstract(t: Any) -> bool:
    if torch.compiler.is_compiling():
        return True
    if not isinstance(t, torch.Tensor):
        return False
    if isinstance(t, torch._subclasses.FakeTensor):
        return True
    return bool(t.is_meta or type(t) not in (torch.Tensor, nn.Parameter))


def _find_oob_cuda_fake(*tensors: Any) -> torch.Tensor | None:
    """Return the first CUDA FakeTensor whose device index >= `torch.cuda.device_count()` (or when 0 GPUs exist)."""
    dev_cnt: int | None = None
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.device.type == "cuda" and isinstance(t, torch._subclasses.FakeTensor):
            if dev_cnt is None:
                dev_cnt = torch.cuda.device_count()
            idx = 0 if t.device.index is None else int(t.device.index)
            if dev_cnt <= 0 or idx < 0 or idx >= dev_cnt:
                return t
    return None


def _make_oob_fake_out(
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    requires_grad: bool,
    anchor: torch.Tensor,
) -> torch.Tensor:
    fake_mode = getattr(anchor, "fake_mode", None)
    if fake_mode is not None:
        with torch.no_grad(), fake_mode:
            return anchor.new_empty(shape, dtype=dtype, requires_grad=bool(requires_grad))
    with torch.no_grad():
        return torch.empty(shape, device=device, dtype=dtype, requires_grad=bool(requires_grad))


def _resolve_compute_dtype(x: torch.Tensor) -> torch.dtype:
    if x.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _cast_cuda_ac(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dtype=dt) if (t.device.type == "cuda" and t.is_floating_point() and t.dtype != dt) else t


def _empty_sentinel(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # Never cache under an active dispatch mode (FakeTensorMode / FunctionalTensorMode / ...): a cached
    # FakeTensor sentinel would poison every later real eager call (neon-auditor #2043 [P1-2]).
    if (
        torch.compiler.is_compiling()
        or device.type != "cuda"
        or torch._C._len_torch_dispatch_stack() > 0
        or torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is not None
    ):
        return torch.empty((0,), device=device, dtype=dtype)
    key = (device.index, dtype)
    t = _G1_EMPTY_SENTINELS.get(key)
    if t is None or type(t) is not torch.Tensor:
        t = torch.empty((0,), device=device, dtype=dtype)
        _G1_EMPTY_SENTINELS[key] = t
    return t


def _use_eager_fastpath(t: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and t.is_cuda
        and (not torch.compiler.is_compiling())
        and (type(t) is torch.Tensor or type(t) is nn.Parameter)
    )


def _fast_launch(
    jit_fn: Any,
    cache_key: Any,
    audit_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
) -> None:
    can_fast = (
        _so_nv4q._ENABLE_FAST_TRITON_LAUNCH
        and (not torch.compiler.is_compiling())
        and (not _so_nv4q._has_triton_hooks())
        and (len(grid) < 3 or int(grid[2]) <= 65535)
        and (len(grid) < 2 or int(grid[1]) <= 65535)
    )
    int_tags: list[int] = []
    if can_fast:
        for a in runtime_args:
            ta = type(a)
            if ta is int:
                if a == 1 or a < -2147483648 or a > 2147483647:
                    can_fast = False
                    break
                int_tags.append(2 if (a % 16 == 0) else 0)
            elif isinstance(a, torch.Tensor):
                if a.numel() > 0 and (a.data_ptr() & 15) != 0:
                    can_fast = False
                    break
    if can_fast:
        full_key = (cache_key, tuple(int_tags))
        entry = _G1_CK_CACHE.get(full_key)
        if entry is not None:
            run_fn, fn_handle, packed_meta = entry
            g0 = int(grid[0])
            g1 = int(grid[1]) if len(grid) > 1 else 1
            g2 = int(grid[2]) if len(grid) > 2 else 1
            with torch.cuda.device(device):
                run_fn(
                    g0,
                    g1,
                    g2,
                    torch.cuda.current_stream(device).cuda_stream,
                    fn_handle,
                    packed_meta,
                    None,
                    None,
                    None,
                    *runtime_args,
                )
            return
        with torch.cuda.device(device):
            ck = jit_fn[grid](*runtime_args, **constexpr_kwargs)
            capturing = bool(torch.cuda.is_current_stream_capturing())
        if ck is not None and not capturing:
            _G1_COMPILED_KERNELS[audit_key] = ck
            if (
                hasattr(ck, "run")
                and hasattr(ck, "function")
                and hasattr(ck, "packed_metadata")
                and hasattr(ck, "src")
                and len(ck.src.signature) == len(runtime_args) + len(constexpr_kwargs)
            ):
                _G1_CK_CACHE[full_key] = (ck.run, ck.function, ck.packed_metadata)
        return
    with torch.cuda.device(device):
        ck = jit_fn[grid](*runtime_args, **constexpr_kwargs)
    _g1_record_kernel(audit_key, ck)


_G1_BC_AXIS_CACHE: dict[str, int] = {}

# Warps for the dual-axis, NO-RHT 128x128 fused Seam-2 RMS->NVFP4 kernel.
_G1_S2_DUAL_NUM_WARPS = 8


def _g1_s2_num_warps(need_row: bool, need_col: bool, use_rht: bool) -> int:
    """`num_warps` for `_g1_rms_scale_nvfp4_rht_128x128_kernel`.

    - RHT variants (`tl.dot(.., Q64)` -> tcgen05 MMA + mbarriers on sm_103) MUST stay at 4 warps: at 8 warps the
      production `C=2048` dual-axis RHT kernel intermittently never completed on GB300 (100% SM util, 0% DRAM;
      `CUDA_LAUNCH_BLOCKING=1` + faulthandler pinned the launch; ~40% of compiled 400M runs). 4 warps is the
      upstream NVFP4 single-load configuration and is 0/0 B spill for every RHT spec.
    - No-RHT dual-axis variants have no MMA; they use 8 warps (at 4 warps they spill 82-96 B).
    """
    if bool(need_row) and bool(need_col) and not bool(use_rht):
        return _G1_S2_DUAL_NUM_WARPS
    return 4


def _pid_bc_axis(jit_fn: Any) -> int:
    """Grid axis holding `pid_bc` in an upstream (read-only) `conv1d_t` kernel.

    Upstream is moving `pid_bc` from `program_id(1)` to `program_id(0)` (`grid.y <= 65535` fix, board #2038
    [P1-B]); reading the kernel source keeps our launchers in lock-step with whichever version is installed.
    """
    src = str(getattr(jit_fn, "src", ""))
    ax = _G1_BC_AXIS_CACHE.get(src)
    if ax is None:
        import re as _re

        m = _re.search(r"pid_bc\s*=\s*tl\.program_id\((\d)\)", src)
        ax = int(m.group(1)) if m is not None else 1
        _G1_BC_AXIS_CACHE[src] = ax
    return ax


def _bc_grid(jit_fn: Any, n_s: int, n_bc: int) -> tuple[int, int] | None:
    """`(grid.x, grid.y)` for a `(S-tiles, B*C)` launch, or `None` if it would exceed `grid.y <= 65535`."""
    if _pid_bc_axis(jit_fn) == 0:
        return (int(n_bc), int(n_s))
    if int(n_bc) > 65535:
        return None
    return (int(n_s), int(n_bc))


class _G1BoundMethod:
    """Replica-safe bound method wrapper preserving chaining & clean out-of-order unpatching."""

    __slots__ = ("fn", "__self__", "orig_callable")

    def __init__(self, fn: Callable[..., Any], instance: Any, orig_callable: Any) -> None:
        self.fn = fn
        self.__self__ = instance
        self.orig_callable = orig_callable

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(self.__self__, *args, **kwargs)

    def rebind_for_replica(self, orig_obj: Any, replica: Any, memo: dict[int, Any]) -> Any:
        existing = memo.get(id(self))
        if existing is not None:
            return existing
        orig_c = self.orig_callable
        rebind_inner = getattr(orig_c, "rebind_for_replica", None)
        if callable(rebind_inner):
            new_orig = rebind_inner(orig_obj, replica, memo)
        elif isinstance(orig_c, types.MethodType) and orig_c.__self__ is orig_obj:
            new_orig = types.MethodType(orig_c.__func__, replica)
        else:
            new_orig = orig_c
        target = replica if self.__self__ is orig_obj else self.__self__
        rebound = _G1BoundMethod(self.fn, target, new_orig)
        memo[id(self)] = rebound
        return rebound


def _install_bound_method(obj: Any, attr: str, tag_attr: str, fn: Callable[..., Any]) -> None:
    cur = obj.__dict__.get(attr, None)
    if isinstance(cur, _G1BoundMethod) and cur.fn is fn:
        return
    prev = getattr(obj, attr)
    bm = _G1BoundMethod(fn, obj, prev)
    setattr(obj, tag_attr, bm)
    setattr(obj, attr, bm)


def _uninstall_bound_method(obj: Any, attr: str, tag_attr: str, cls_method: Any) -> bool:
    bm = obj.__dict__.pop(tag_attr, None)
    if not isinstance(bm, _G1BoundMethod):
        return False
    cur = obj.__dict__.get(attr, None)
    if cur is bm:
        orig_c = bm.orig_callable
        if isinstance(orig_c, types.MethodType) and orig_c.__self__ is obj and orig_c.__func__ is cls_method:
            obj.__dict__.pop(attr, None)
        else:
            setattr(obj, attr, orig_c)
        return True
    # Splice out cleanly if another wrapper was stacked on top after us
    node = cur
    visited: set[int] = set()
    while node is not None and id(node) not in visited:
        visited.add(id(node))
        nxt = getattr(node, "orig_callable", None)
        if nxt is bm:
            node.orig_callable = bm.orig_callable
            return True
        node = nxt
    return False


# =============================================================================
# 1. Zero-Spill `sm_103a` Triton Kernels (Parts 3 & 4b)
# =============================================================================

if _HAS_TRITON:
    _e4m3_ceil = _so_nv4m._e4m3_ceil
    _quant_e2m1_pack64_u16 = _so_nv4m._quant_e2m1_pack64_u16
    _pack128x4_fp8_to_u32 = _so_nv4m._pack128x4_fp8_to_u32

    @triton.jit
    def _g1_split_prefix_pending_fwd_kernel(
        x_cat_ptr,              # [B, R + L, C] contiguous
        res_cat_ptr,            # [B, R + L, C] contiguous (unused if not HAS_PENDING)
        regs_out_ptr,           # [B, R, C] contiguous
        x_tok_out_ptr,          # [B, L, C] contiguous
        R,
        L,
        C,
        HAS_PENDING: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass fused `(x_cat + res_cat) -> (regs [B, R, C], x_tok [B, L, C])` (`0` spills, `0` SliceBackward0)."""
        pid_bl = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        L64 = tl.full((), L, tl.int64)
        C64 = tl.full((), C, tl.int64)
        L_tot = R64 + L64
        n_l_tiles = (L_tot + BLOCK_L - 1) // BLOCK_L
        pid_b = pid_bl // n_l_tiles
        pid_l = pid_bl % n_l_tiles

        row_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
        col_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        rm = row_offs < L_tot
        cm = col_offs < C64
        m = rm[:, None] & cm[None, :]

        in_off = (pid_b * L_tot + row_offs[:, None]) * C64 + col_offs[None, :]
        val = tl.load(x_cat_ptr + in_off, mask=m, other=0.0)
        if HAS_PENDING:
            rv = tl.load(res_cat_ptr + in_off, mask=m, other=0.0)
            val = (val.to(tl.float32) + rv.to(tl.float32)).to(x_tok_out_ptr.dtype.element_ty)

        is_reg = row_offs < R64
        m_reg = is_reg[:, None] & cm[None, :]
        m_tok = (rm & (~is_reg))[:, None] & cm[None, :]

        reg_off = (pid_b * R64 + row_offs[:, None]) * C64 + col_offs[None, :]
        tok_off = (pid_b * L64 + (row_offs - R64)[:, None]) * C64 + col_offs[None, :]
        tl.store(regs_out_ptr + reg_off, val, mask=m_reg)
        tl.store(x_tok_out_ptr + tok_off, val, mask=m_tok)

    @triton.jit
    def _g1_pack_prefix_out_fwd_kernel(
        regs_ptr,               # [B, R, C] contiguous (unused if not HAS_REGS)
        base_tok_ptr,           # [B, L, C] contiguous (unused if not HAS_BASE)
        delta_tok_ptr,          # [B, L, C] contiguous (unused if not HAS_DELTA)
        out_base_cat_ptr,       # [B, R + L, C] contiguous
        out_delta_cat_ptr,      # [B, R + L, C] contiguous (written iff DEFER_PAIR)
        R,
        L,
        C,
        HAS_REGS: tl.constexpr,
        HAS_BASE: tl.constexpr,
        HAS_DELTA: tl.constexpr,
        DEFER_PAIR: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass fused prefix pack supporting both `cat([regs, base + delta])` and deferred `(base_cat, delta_cat)`."""
        pid_bl = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        L64 = tl.full((), L, tl.int64)
        C64 = tl.full((), C, tl.int64)
        L_tot = R64 + L64
        n_l_tiles = (L_tot + BLOCK_L - 1) // BLOCK_L
        pid_b = pid_bl // n_l_tiles
        pid_l = pid_bl % n_l_tiles

        row_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
        col_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        rm = row_offs < L_tot
        cm = col_offs < C64
        is_reg = row_offs < R64
        m_reg = (rm & is_reg)[:, None] & cm[None, :]
        m_tok = (rm & (~is_reg))[:, None] & cm[None, :]

        out_off = (pid_b * L_tot + row_offs[:, None]) * C64 + col_offs[None, :]
        reg_off = (pid_b * R64 + row_offs[:, None]) * C64 + col_offs[None, :]
        tok_off = (pid_b * L64 + (row_offs - R64)[:, None]) * C64 + col_offs[None, :]

        out_ty = out_base_cat_ptr.dtype.element_ty
        z_tile = tl.zeros((BLOCK_L, BLOCK_C), dtype=out_ty)

        if HAS_REGS:
            reg_v = tl.load(regs_ptr + reg_off, mask=m_reg, other=0.0).to(out_ty)
        else:
            reg_v = z_tile

        if DEFER_PAIR:
            if HAS_BASE:
                bv = tl.load(base_tok_ptr + tok_off, mask=m_tok, other=0.0).to(out_ty)
            else:
                bv = z_tile
            if HAS_DELTA:
                dv = tl.load(delta_tok_ptr + tok_off, mask=m_tok, other=0.0).to(out_ty)
            else:
                dv = z_tile
            out_b = tl.where(is_reg[:, None], reg_v, bv)
            out_d = tl.where(is_reg[:, None], z_tile, dv)
            m_all = rm[:, None] & cm[None, :]
            tl.store(out_base_cat_ptr + out_off, out_b, mask=m_all)
            tl.store(out_delta_cat_ptr + out_off, out_d, mask=m_all)
        else:
            if HAS_BASE and HAS_DELTA:
                bf = tl.load(base_tok_ptr + tok_off, mask=m_tok, other=0.0).to(tl.float32)
                df = tl.load(delta_tok_ptr + tok_off, mask=m_tok, other=0.0).to(tl.float32)
                tv = (bf + df).to(out_ty)
            elif HAS_BASE:
                tv = tl.load(base_tok_ptr + tok_off, mask=m_tok, other=0.0).to(out_ty)
            elif HAS_DELTA:
                tv = tl.load(delta_tok_ptr + tok_off, mask=m_tok, other=0.0).to(out_ty)
            else:
                tv = z_tile
            out_s = tl.where(is_reg[:, None], reg_v, tv)
            tl.store(out_base_cat_ptr + out_off, out_s, mask=rm[:, None] & cm[None, :])

    @triton.jit
    def _g1_rms_amax_from_ypre_kernel(
        y_pre_ptr,              # [N_tot, C] bf16/fp16/fp32 contiguous
        ms_part_ptr,            # [N_tot, n_c] fp32 contiguous
        ow_ptr,                 # [C] fp32/bf16
        rstd_out_ptr,           # [N_tot] fp32 output
        amax_i32_ptr,           # [1] int32 positive-float bitcast atomic_max
        N_tot,
        C,
        n_c,
        NC_PAD: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        ROUND_Y_BF16: tl.constexpr,
    ):
        """Cold Step-0 / exact-mode helper: computes `rstd_out` + exact post-RMSNorm `amax` from `(y_pre, ms_part)`."""
        pid_n = tl.program_id(0).to(tl.int64)
        N64 = tl.full((), N_tot, tl.int64)
        C64 = tl.full((), C, tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        nm = n_offs < N64

        k_offs = tl.arange(0, NC_PAD).to(tl.int64)
        m_nk = nm[:, None] & (k_offs < n_c)[None, :]
        ms = tl.sum(tl.load(ms_part_ptr + n_offs[:, None] * n_c + k_offs[None, :], mask=m_nk, other=0.0), axis=1)
        rstd = tl.where(nm, tl.math.rsqrt(ms / C + eps), 0.0)
        tl.store(rstd_out_ptr + n_offs, rstd, mask=nm)

        local_max = tl.full((), 0.0, dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            cm = c_offs < C64
            m_nc = nm[:, None] & cm[None, :]
            yp = tl.load(y_pre_ptr + n_offs[:, None] * C64 + c_offs[None, :], mask=m_nc, other=0.0).to(tl.float32)
            ow = tl.load(ow_ptr + c_offs, mask=cm, other=0.0).to(tl.float32)
            yf = yp * rstd[:, None] * ow[None, :]
            if ROUND_Y_BF16:
                yf = yf.to(tl.bfloat16).to(tl.float32)
            ay = tl.abs(yf)
            ay_fin = tl.where((tl.cast(ay, tl.int32, bitcast=True) & 0x7F800000) != 0x7F800000, ay, 0.0)
            local_max = tl.maximum(local_max, tl.max(tl.where(m_nc, ay_fin, 0.0)))

        safe_max = tl.where((tl.cast(local_max, tl.int32, bitcast=True) & 0x7F800000) != 0x7F800000, local_max, 0.0)
        tl.atomic_max(amax_i32_ptr, tl.cast(safe_max, tl.int32, bitcast=True))  # unconditional: no divergent barrier

    @triton.jit(do_not_specialize=("sr_seed", "scale_mult"))
    def _g1_rms_scale_nvfp4_rht_128x128_kernel(
        y_pre_ptr,              # [R, C] bf16/fp16/fp32 contiguous (read ONCE!)
        ms_part_ptr,            # [R, n_c] fp32 contiguous (used when COMPUTE_RSTD=True)
        rstd_ptr,               # [R] fp32 (written by tile_c==0 when COMPUTE_RSTD, else read)
        ow_ptr,                 # [C] fp32/bf16 out_norm_w
        q64_ptr,                # [64, 64] bf16 block_diag(Q16 x 4)
        amax_i32_ptr,           # [1] int32 bitcast of positive fp32 amax
        next_amax_i32_ptr,      # [1] int32 post-RHT amax accumulator (`amax_ring[QKV_SITE_O_IN, 5]`)
        s_global_ptr,           # [1] fp32 global decode scale
        q_row_u16_ptr,          # [R_pad, C // 4] uint16
        s_row_u32_ptr,          # flat uint32 view of [num_r_tiles*128, num_c_atoms*4] uint8
        q_col_u16_ptr,          # [C, R_pad // 4] uint16
        s_col_u32_ptr,          # flat uint32 view of [num_c_tiles*128, num_r_atoms*4] uint8
        sr_seed_ptr,            # [1] int32 GPU SR seed buffer
        R,
        R_pad,
        C,
        n_c,
        nc_atoms,
        nr_atoms,
        sr_seed,
        scale_mult,
        NC_PAD: tl.constexpr,
        eps: tl.constexpr,
        COMPUTE_RSTD: tl.constexpr,
        ROUND_Y_BF16: tl.constexpr,
        USE_RHT: tl.constexpr,
        USE_SR: tl.constexpr,
        USE_PTX: tl.constexpr,
        NEED_ROW: tl.constexpr,
        NEED_COL: tl.constexpr,
        TRACK_NEXT_AMAX: tl.constexpr,
        IS_DELAYED: tl.constexpr,
        SR_COL: tl.constexpr,
        USE_GPU_SEED: tl.constexpr,
    ):
        """Single-load `128x128` Seam-2 `RMSNorm` + `Q64` RHT Dual-Axis `NVFP4` quantizer (`0` `y_blh` HBM!)."""
        tile_r = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)

        R64 = tl.full((), R, tl.int64)
        R_pad64 = tl.full((), R_pad, tl.int64)
        C64 = tl.full((), C, tl.int64)
        nc64 = tl.full((), nc_atoms, tl.int64)
        nr64 = tl.full((), nr_atoms, tl.int64)

        outer128_i32 = tl.arange(0, 128)
        r128 = tile_r * 128 + outer128_i32.to(tl.int64)
        r_mask = r128 < R64

        if COMPUTE_RSTD:
            k_offs = tl.arange(0, NC_PAD)
            m_rk = r_mask[:, None] & (k_offs < n_c)[None, :]
            ms = tl.sum(tl.load(ms_part_ptr + r128[:, None] * n_c + k_offs[None, :], mask=m_rk, other=0.0), axis=1)
            rstd128 = tl.where(r_mask, tl.math.rsqrt(ms / C + eps), 0.0)
            if tile_c == 0:
                tl.store(rstd_ptr + r128, rstd128, mask=r_mask)
        else:
            rstd128 = tl.load(rstd_ptr + r128, mask=r_mask, other=0.0)

        amax_raw = tl.cast(tl.load(amax_i32_ptr), tl.float32, bitcast=True)
        if IS_DELAYED:
            s_glob = tl.where(amax_raw > 0.0, tl.maximum(amax_raw * scale_mult, 1e-12), 1.0 / 6.0)
        else:
            s_glob = tl.maximum(amax_raw * scale_mult, 1e-12)
        if tile_r == 0 and tile_c == 0:
            tl.store(s_global_ptr, s_glob)
        inv_6_sglob = 1.0 / (6.0 * s_glob)

        idx64 = tl.arange(0, 64)
        if USE_RHT:
            idx16 = tl.arange(0, 16)
            Q16 = tl.load(q64_ptr + idx16[:, None] * 64 + idx16[None, :]).to(tl.bfloat16)

        swiz_u32 = (outer128_i32 % 32) * 4 + (outer128_i32 // 32)

        ca0 = tile_c * 2
        ca1 = tile_c * 2 + 1
        c64_0 = ca0 * 64 + idx64
        m0 = r_mask[:, None] & (c64_0[None, :] < C64)
        ow0 = tl.load(ow_ptr + c64_0, mask=c64_0 < C64, other=0.0).to(tl.float32)
        yp0 = tl.load(y_pre_ptr + r128[:, None] * C64 + c64_0[None, :], mask=m0, other=0.0).to(tl.float32)
        y0_f = (yp0 * rstd128[:, None]) * ow0[None, :]
        v0_src = y0_f.to(tl.bfloat16) if (USE_RHT or ROUND_Y_BF16) else y0_f

        c64_1 = ca1 * 64 + idx64
        m1 = r_mask[:, None] & (c64_1[None, :] < C64)
        ow1 = tl.load(ow_ptr + c64_1, mask=c64_1 < C64, other=0.0).to(tl.float32)
        yp1 = tl.load(y_pre_ptr + r128[:, None] * C64 + c64_1[None, :], mask=m1, other=0.0).to(tl.float32)
        y1_f = (yp1 * rstd128[:, None]) * ow1[None, :]
        v1_src = y1_f.to(tl.bfloat16) if (USE_RHT or ROUND_Y_BF16) else y1_f

        bm_acc = tl.zeros((128, 4), dtype=tl.float32)

        if NEED_ROW:
            c_u16_stride = C64 // 4
            r_out_mask = r128 < R_pad64
            sr_u32 = tl.full((), sr_seed, tl.uint32)
            if USE_GPU_SEED and USE_SR:
                sr_u32 = sr_u32 ^ tl.load(sr_seed_ptr).to(tl.uint32)
            vr0 = tl.reshape(tl.dot(tl.reshape(v0_src, (512, 16)), Q16, out_dtype=tl.float32), (128, 64)) if USE_RHT else v0_src.to(tl.float32)
            v3d0 = tl.reshape(vr0, (128, 4, 16))
            av0 = tl.abs(v3d0)
            bm0 = tl.max(tl.where(av0 <= 3.4028234663852886e38, av0, 0.0), axis=2)
            if TRACK_NEXT_AMAX:
                bm_acc = tl.maximum(bm_acc, bm0)
            sb0 = _e4m3_ceil(tl.clamp(bm0 * inv_6_sglob, 0.0, 448.0))
            se0 = sb0.to(tl.float32) * s_glob
            ie0 = tl.where(se0 > 0.0, 1.0 / se0, 0.0)
            c16_0 = ca0 * 16 + tl.arange(0, 16).to(tl.int64)
            offs_r0 = r128.to(tl.uint32)[:, None] * c_u16_stride.to(tl.uint32) + c16_0.to(tl.uint32)[None, :]
            tl.store(
                q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_0[None, :],
                _quant_e2m1_pack64_u16(
                    tl.reshape(v3d0 * ie0[:, :, None], (128, 64)),
                    sr_u32,
                    offs_r0,
                    USE_SR=USE_SR,
                    USE_PTX=USE_PTX,
                ),
                mask=r_out_mask[:, None] & (c16_0[None, :] < c_u16_stride),
            )
            tl.store(s_row_u32_ptr + (tile_r * nc64 + ca0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb0))

            if ca1 < nc64:
                vr1 = tl.reshape(tl.dot(tl.reshape(v1_src, (512, 16)), Q16, out_dtype=tl.float32), (128, 64)) if USE_RHT else v1_src.to(tl.float32)
                v3d1 = tl.reshape(vr1, (128, 4, 16))
                av1 = tl.abs(v3d1)
                bm1 = tl.max(tl.where(av1 <= 3.4028234663852886e38, av1, 0.0), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, bm1)
                sb1 = _e4m3_ceil(tl.clamp(bm1 * inv_6_sglob, 0.0, 448.0))
                se1 = sb1.to(tl.float32) * s_glob
                ie1 = tl.where(se1 > 0.0, 1.0 / se1, 0.0)
                c16_1 = ca1 * 16 + tl.arange(0, 16).to(tl.int64)
                offs_r1 = r128.to(tl.uint32)[:, None] * c_u16_stride.to(tl.uint32) + c16_1.to(tl.uint32)[None, :]
                tl.store(
                    q_row_u16_ptr + r128[:, None] * c_u16_stride + c16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(v3d1 * ie1[:, :, None], (128, 64)),
                        sr_u32,
                        offs_r1,
                        USE_SR=USE_SR,
                        USE_PTX=USE_PTX,
                    ),
                    mask=r_out_mask[:, None] & (c16_1[None, :] < c_u16_stride),
                )
                tl.store(s_row_u32_ptr + (tile_r * nc64 + ca1) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sb1))

        if NEED_COL:
            r_u16_stride = R_pad64 // 4
            c128 = tile_c * 128 + outer128_i32.to(tl.int64)
            c_mask = c128 < C64
            sr_col_base = tl.full((), sr_seed, tl.uint32)
            if USE_GPU_SEED and (USE_SR or SR_COL):
                sr_col_base = sr_col_base ^ tl.load(sr_seed_ptr).to(tl.uint32)
            sr_col_u32 = sr_col_base ^ tl.full((), 0x5A5A5A5A, tl.uint32)
            v0_top, v0_bot = tl.split(tl.permute(tl.reshape(v0_src, (2, 64, 64)), (1, 2, 0)))
            v1_top, v1_bot = tl.split(tl.permute(tl.reshape(v1_src, (2, 64, 64)), (1, 2, 0)))

            ra0 = tile_r * 2
            if ra0 < nr64:
                vt_top = tl.reshape(tl.permute(tl.join(tl.trans(v0_top), tl.trans(v1_top)), (2, 0, 1)), (128, 64))
                vt_top_f = vt_top.to(tl.float32)
                vt_top_clean = tl.where(tl.abs(vt_top_f) <= 3.4028234663852886e38, vt_top_f, 0.0)
                vc0 = (
                    tl.reshape(tl.dot(tl.reshape(vt_top_clean.to(tl.bfloat16), (512, 16)), Q16, out_dtype=tl.float32), (128, 64))
                    if USE_RHT
                    else vt_top_clean
                )
                c3d0 = tl.reshape(vc0, (128, 4, 16))
                ac0 = tl.abs(c3d0)
                bmc0 = tl.max(tl.where(ac0 <= 3.4028234663852886e38, ac0, 0.0), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, bmc0)
                sbc0 = _e4m3_ceil(tl.clamp(bmc0 * inv_6_sglob, 0.0, 448.0))
                sec0 = sbc0.to(tl.float32) * s_glob
                iec0 = tl.where(sec0 > 0.0, 1.0 / sec0, 0.0)
                r16_0 = ra0 * 16 + tl.arange(0, 16).to(tl.int64)
                offs_c0 = c128.to(tl.uint32)[:, None] * r_u16_stride.to(tl.uint32) + r16_0.to(tl.uint32)[None, :]
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_0[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d0 * iec0[:, :, None], (128, 64)),
                        sr_col_u32,
                        offs_c0,
                        USE_SR=(USE_SR or SR_COL),
                        USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_0[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra0) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc0))

            ra1 = tile_r * 2 + 1
            if ra1 < nr64:
                vt_bot = tl.reshape(tl.permute(tl.join(tl.trans(v0_bot), tl.trans(v1_bot)), (2, 0, 1)), (128, 64))
                vt_bot_f = vt_bot.to(tl.float32)
                vt_bot_clean = tl.where(tl.abs(vt_bot_f) <= 3.4028234663852886e38, vt_bot_f, 0.0)
                vc1 = (
                    tl.reshape(tl.dot(tl.reshape(vt_bot_clean.to(tl.bfloat16), (512, 16)), Q16, out_dtype=tl.float32), (128, 64))
                    if USE_RHT
                    else vt_bot_clean
                )
                c3d1 = tl.reshape(vc1, (128, 4, 16))
                ac1 = tl.abs(c3d1)
                bmc1 = tl.max(tl.where(ac1 <= 3.4028234663852886e38, ac1, 0.0), axis=2)
                if TRACK_NEXT_AMAX:
                    bm_acc = tl.maximum(bm_acc, bmc1)
                sbc1 = _e4m3_ceil(tl.clamp(bmc1 * inv_6_sglob, 0.0, 448.0))
                sec1 = sbc1.to(tl.float32) * s_glob
                iec1 = tl.where(sec1 > 0.0, 1.0 / sec1, 0.0)
                r16_1 = ra1 * 16 + tl.arange(0, 16).to(tl.int64)
                offs_c1 = c128.to(tl.uint32)[:, None] * r_u16_stride.to(tl.uint32) + r16_1.to(tl.uint32)[None, :]
                tl.store(
                    q_col_u16_ptr + c128[:, None] * r_u16_stride + r16_1[None, :],
                    _quant_e2m1_pack64_u16(
                        tl.reshape(c3d1 * iec1[:, :, None], (128, 64)),
                        sr_col_u32,
                        offs_c1,
                        USE_SR=(USE_SR or SR_COL),
                        USE_PTX=USE_PTX,
                    ),
                    mask=c_mask[:, None] & (r16_1[None, :] < r_u16_stride),
                )
                tl.store(s_col_u32_ptr + (tile_c * nr64 + ra1) * 128 + swiz_u32, _pack128x4_fp8_to_u32(sbc1))

        if TRACK_NEXT_AMAX:
            tmax = tl.max(tl.max(bm_acc, axis=1), axis=0)
            safe_max = tl.where(tmax <= 3.4028234663852886e38, tmax, 0.0)
            # Unconditional atomic (bug-hunter #2075 [P0]): a `load(next_amax)` pre-check races with other CTAs'
            # atomics, so warps of one CTA could split on the branch around the elected atomic's `bar.sync 0`
            # pair -> mis-paired barriers -> CTA never exits (GB300 hang). `safe_max >= 0` and finite, so int32
            # bit order == float order and the result is unchanged.
            tl.atomic_max(next_amax_i32_ptr, tl.cast(safe_max, tl.int32, bitcast=True))

    @triton.jit
    def _g1_crms_from_ypre_kernel(
        y_pre_ptr,              # [N_tot, C] saved from outer_gate_fwd (`0` extra VRAM!)
        dy_ptr,                 # [N_tot, C]
        ow_ptr,                 # [C]
        rstd_ptr,               # [N_tot] FP32
        crms_ptr,               # [N_tot] FP32
        N_tot,
        C,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        ROUND_Y_BF16: tl.constexpr,
    ):
        """Exact `c_rms = mean_c(y_blh * dy_blh)` directly from saved `y_pre` (`0` `h_tot` recompute!)."""
        pid_n = tl.program_id(0).to(tl.int64)
        N64 = tl.full((), N_tot, tl.int64)
        C64 = tl.full((), C, tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        nm = n_offs < N64
        rs = tl.load(rstd_ptr + n_offs, mask=nm, other=0.0)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            cm = c_offs < C64
            m_nc = nm[:, None] & cm[None, :]
            off = n_offs[:, None] * C64 + c_offs[None, :]
            yp = tl.load(y_pre_ptr + off, mask=m_nc, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + off, mask=m_nc, other=0.0).to(tl.float32)
            ow = tl.load(ow_ptr + c_offs, mask=cm, other=0.0).to(tl.float32)
            # Form normalization correction in FP32 from pre-cast affine output (no BF16 output-cast leak),
            # guarding dy == 0 so a poisoned token with zero upstream gradient never yields 0 * NaN.
            y_val = (yp * rs[:, None]) * ow[None, :]
            acc += tl.sum(tl.where(m_nc & (dy != 0.0), y_val * dy, 0.0), axis=1)
        tl.store(crms_ptr + n_offs, acc / C, mask=nm)

    @triton.jit
    def _g1_outer_gate_from_ypre_bwd_kernel(
        y_pre_ptr,              # [B, N, C] coalesced (`sigmoid(v) * h_tot`, saved from fwd!)
        v_ptr,                  # [B, N, C] coalesced
        ow_ptr,                 # [C]
        dy_ptr,                 # [B, N, C] coalesced
        rstd_ptr,               # [B, N] FP32
        crms_ptr,               # [B, N] FP32
        dh_tot_ptr,             # [B, C, N]
        dv_ptr,                 # [B, N, C]
        dow_part_ptr,           # [B * n_n, C] FP32
        C,
        N,
        n_n,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass `outer_gate` bwd reading coalesced `y_pre` instead of transposed `h_tot` (skips `conv1d_t` recompute!)."""
        pid_bn = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        nn64 = tl.full((), n_n, tl.int64)
        pid_b = pid_bn // nn64
        pid_n = pid_bn % nn64

        C64 = tl.full((), C, tl.int64)
        N64 = tl.full((), N, tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        nm = n_offs < N64
        cm = c_offs < C64
        m_cn = cm[:, None] & nm[None, :]
        m_nc = nm[:, None] & cm[None, :]

        h_off = (pid_b * C64 + c_offs[:, None]) * N64 + n_offs[None, :]
        vy_off = (pid_b * N64 + n_offs[:, None]) * C64 + c_offs[None, :]
        bn_off = pid_b * N64 + n_offs

        yp = tl.load(y_pre_ptr + vy_off, mask=m_nc, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + vy_off, mask=m_nc, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + vy_off, mask=m_nc, other=0.0).to(tl.float32)
        ow = tl.load(ow_ptr + c_offs, mask=cm, other=0.0).to(tl.float32)
        rs = tl.load(rstd_ptr + bn_off, mask=nm, other=0.0)
        cr = tl.load(crms_ptr + bn_off, mask=nm, other=0.0)

        sig_v = tl.sigmoid(v)
        y_hat = yp * rs[:, None]
        dy_nz = dy != 0.0
        dow = tl.sum(tl.where(m_nc & dy_nz, dy * y_hat, 0.0), axis=0)
        term_dy = tl.where(dy_nz, dy * ow[None, :], 0.0)
        term_cr = tl.where(cr[:, None] != 0.0, y_hat * cr[:, None], 0.0)
        dy_pre = tl.where((term_dy != 0.0) | (term_cr != 0.0), (term_dy - term_cr) * rs[:, None], 0.0)
        dv_out = tl.where(dy_pre != 0.0, dy_pre * yp * (1.0 - sig_v), 0.0)
        dh_out = tl.where(dy_pre != 0.0, dy_pre * sig_v, 0.0)
        tl.store(dv_ptr + vy_off, dv_out, mask=m_nc)
        tl.store(dh_tot_ptr + h_off, tl.trans(dh_out), mask=m_cn)
        prog_id = pid_b * tl.full((), n_n, tl.int64) + pid_n
        tl.store(dow_part_ptr + prog_id * C64 + c_offs, dow, mask=cm)


# =============================================================================
# 2. Deliverable 3 Custom Ops & Prefix Split/Pack Primitives (`walnut_g1::*`)
# =============================================================================


def _impl_split_prefix_pending_fwd(
    x_cat: torch.Tensor,
    pending_cat: torch.Tensor,
    has_pending: bool,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    target_dt = _resolve_compute_dtype(x_cat)
    xc = _cast_cuda_ac(x_cat, target_dt).contiguous()
    B, L_tot, C = xc.shape
    R = int(n_prefix)
    L = int(T) * int(H) * int(W)
    if R + L != L_tot:
        raise ValueError(f"Expected R + T*H*W == L_tot ({R} + {L} != {L_tot})")

    if has_pending:
        rc = _cast_cuda_ac(pending_cat, target_dt)
        if rc.shape != xc.shape:
            rc = rc.expand_as(xc)
        rc = rc.contiguous()
    else:
        rc = xc

    regs_out = torch.empty((B, R, C), device=xc.device, dtype=target_dt)
    x_5d_out = torch.empty((B, int(T), int(H), int(W), C), device=xc.device, dtype=target_dt)

    if B == 0 or C == 0 or L_tot == 0:
        return regs_out, x_5d_out

    if _HAS_TRITON and xc.is_cuda and xc.dtype in (torch.bfloat16, torch.float16, torch.float32):
        block_l = 16
        block_c = min(128, triton.next_power_of_2(max(C, 16)))
        grid = (B * triton.cdiv(L_tot, block_l), triton.cdiv(C, block_c))
        args = (xc, rc, regs_out, x_5d_out.view(B, L, C), R, L, C)
        kw = {"HAS_PENDING": bool(has_pending), "BLOCK_L": block_l, "BLOCK_C": block_c, "num_warps": 4}
        key = ("g1_split_pref_f", xc.device.index, xc.dtype, bool(has_pending), block_c)
        _fast_launch(_g1_split_prefix_pending_fwd_kernel, key, key, grid, args, kw, xc.device)
        return regs_out, x_5d_out

    if has_pending:
        s_all = (xc.float() + rc.float()).to(dtype=target_dt)
    else:
        s_all = xc
    regs_out.copy_(s_all[:, :R])
    x_5d_out.copy_(s_all[:, R:].view(B, int(T), int(H), int(W), C))
    return regs_out, x_5d_out


def _impl_pack_prefix_out_fwd(
    regs: torch.Tensor,
    base_5d: torch.Tensor,
    delta_5d: torch.Tensor,
    has_regs: bool,
    has_base: bool,
    has_delta: bool,
    defer_pair: bool,
    n_prefix: int,
    L_tok: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    ref = base_5d if has_base else (delta_5d if has_delta else regs)
    target_dt = _resolve_compute_dtype(ref)
    B = int(ref.shape[0])
    C = int(ref.shape[-1])
    R = int(n_prefix)
    L = int(L_tok)
    L_tot = R + L

    rc = _cast_cuda_ac(regs, target_dt).contiguous() if has_regs else _empty_sentinel(ref.device, target_dt)
    bc = _cast_cuda_ac(base_5d, target_dt).reshape(B, L, C).contiguous() if has_base else _empty_sentinel(ref.device, target_dt)
    dc = _cast_cuda_ac(delta_5d, target_dt).reshape(B, L, C).contiguous() if has_delta else _empty_sentinel(ref.device, target_dt)

    out_base_cat = torch.empty((B, L_tot, C), device=ref.device, dtype=target_dt)
    out_delta_cat = (
        torch.empty((B, L_tot, C), device=ref.device, dtype=target_dt)
        if defer_pair
        else torch.empty((0,), device=ref.device, dtype=target_dt)
    )

    if B == 0 or C == 0 or L_tot == 0:
        return out_base_cat, out_delta_cat

    if _HAS_TRITON and ref.is_cuda and target_dt in (torch.bfloat16, torch.float16, torch.float32):
        block_l = 16
        block_c = min(128, triton.next_power_of_2(max(C, 16)))
        grid = (B * triton.cdiv(L_tot, block_l), triton.cdiv(C, block_c))
        r_arg = rc if has_regs else out_base_cat
        b_arg = bc if has_base else out_base_cat
        d_arg = dc if has_delta else out_base_cat
        od_arg = out_delta_cat if defer_pair else out_base_cat
        args = (r_arg, b_arg, d_arg, out_base_cat, od_arg, R, L, C)
        kw = {
            "HAS_REGS": bool(has_regs),
            "HAS_BASE": bool(has_base),
            "HAS_DELTA": bool(has_delta),
            "DEFER_PAIR": bool(defer_pair),
            "BLOCK_L": block_l,
            "BLOCK_C": block_c,
            "num_warps": 4,
        }
        key = (
            "g1_pack_pref_f",
            ref.device.index,
            target_dt,
            bool(has_regs),
            bool(has_base),
            bool(has_delta),
            bool(defer_pair),
            block_c,
        )
        _fast_launch(_g1_pack_prefix_out_fwd_kernel, key, key, grid, args, kw, ref.device)
        return out_base_cat, out_delta_cat

    if R > 0:
        if has_regs:
            out_base_cat[:, :R] = rc
        else:
            out_base_cat[:, :R].zero_()
    if defer_pair:
        if R > 0:
            out_delta_cat[:, :R].zero_()
        if L > 0:
            if has_base:
                out_base_cat[:, R:] = bc
            else:
                out_base_cat[:, R:].zero_()
            if has_delta:
                out_delta_cat[:, R:] = dc
            else:
                out_delta_cat[:, R:].zero_()
    else:
        if L > 0:
            if has_base and has_delta:
                out_base_cat[:, R:] = (bc.float() + dc.float()).to(dtype=target_dt)
            elif has_base:
                out_base_cat[:, R:] = bc
            elif has_delta:
                out_base_cat[:, R:] = dc
            else:
                out_base_cat[:, R:].zero_()
    return out_base_cat, out_delta_cat


@torch.library.custom_op("walnut_g1::split_prefix_pending_fwd_v1", mutates_args=())
def _g1_split_prefix_pending_fwd_op(
    x_cat: torch.Tensor,
    pending_cat: torch.Tensor,
    has_pending: bool,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _impl_split_prefix_pending_fwd(x_cat, pending_cat, has_pending, n_prefix, T, H, W)


@_g1_split_prefix_pending_fwd_op.register_fake
def _(x_cat, pending_cat, has_pending, n_prefix, T, H, W):
    dt = _resolve_compute_dtype(x_cat)
    B, _L_tot, C = x_cat.shape
    return (
        torch.empty((B, int(n_prefix), C), device=x_cat.device, dtype=dt),
        torch.empty((B, int(T), int(H), int(W), C), device=x_cat.device, dtype=dt),
    )


@torch.library.custom_op("walnut_g1::split_prefix_pending_bwd_v1", mutates_args=())
def _g1_split_prefix_pending_bwd_op(
    d_regs: torch.Tensor,
    d_x_5d: torch.Tensor,
    has_dregs: bool,
    has_dx: bool,
    n_prefix: int,
    L_tok: int,
) -> torch.Tensor:
    out_cat, _ = _impl_pack_prefix_out_fwd(
        d_regs, d_x_5d, d_x_5d, has_dregs, has_dx, False, False, n_prefix, L_tok
    )
    return out_cat


@_g1_split_prefix_pending_bwd_op.register_fake
def _(d_regs, d_x_5d, has_dregs, has_dx, n_prefix, L_tok):
    ref = d_x_5d if has_dx else d_regs
    dt = _resolve_compute_dtype(ref)
    B = ref.shape[0]
    C = ref.shape[-1]
    return torch.empty((B, int(n_prefix) + int(L_tok), C), device=ref.device, dtype=dt)


def _g1_split_prefix_pending_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x_cat, pending_cat, has_pending, n_prefix, T, H, W = inputs
    ctx.meta = (
        bool(has_pending),
        int(n_prefix),
        int(T) * int(H) * int(W),
        int(x_cat.shape[0]),
        int(x_cat.shape[2]),
        x_cat.dtype,
        pending_cat.dtype if has_pending else x_cat.dtype,
        x_cat.device,
    )


def _g1_split_prefix_pending_bwd_dispatch(ctx: Any, d_regs: torch.Tensor | None, d_x_5d: torch.Tensor | None):
    has_pending, R, L_tok, B, C, x_dt, p_dt, dev = ctx.meta
    need_dx = bool(ctx.needs_input_grad[0])
    need_dp = bool(has_pending and ctx.needs_input_grad[1])
    if (not need_dx and not need_dp) or (d_regs is None and d_x_5d is None):
        return None, None, None, None, None, None, None
    has_dr = d_regs is not None
    has_dx5 = d_x_5d is not None
    dr_arg = d_regs if has_dr else torch.empty((B, 0, C), device=dev, dtype=x_dt)
    dx_arg = d_x_5d if has_dx5 else torch.empty((B, 0, 1, 1, C), device=dev, dtype=x_dt)
    d_cat = _g1_split_prefix_pending_bwd_op(dr_arg, dx_arg, has_dr, has_dx5, R, L_tok)
    gx = (d_cat.to(dtype=x_dt) if d_cat.dtype != x_dt else d_cat) if need_dx else None
    gp = (d_cat.to(dtype=p_dt) if d_cat.dtype != p_dt else d_cat) if need_dp else None
    return gx, gp, None, None, None, None, None


_g1_split_prefix_pending_fwd_op.register_autograd(
    _g1_split_prefix_pending_bwd_dispatch, setup_context=_g1_split_prefix_pending_setup_ctx
)


def _g1_split_prefix_pending_fwd_ac(x_cat, pending_cat, has_pending, n_prefix, T, H, W):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _g1_split_prefix_pending_fwd_op(
            _cast_cuda_ac(x_cat, dt),
            _cast_cuda_ac(pending_cat, dt) if has_pending else pending_cat,
            has_pending,
            n_prefix,
            T,
            H,
            W,
        )


def _g1_split_prefix_pending_bwd_ac(d_regs, d_x_5d, has_dregs, has_dx, n_prefix, L_tok):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _g1_split_prefix_pending_bwd_op(
            _cast_cuda_ac(d_regs, dt) if has_dregs else d_regs,
            _cast_cuda_ac(d_x_5d, dt) if has_dx else d_x_5d,
            has_dregs,
            has_dx,
            n_prefix,
            L_tok,
        )


_WALNUT_G1_AUTOCAST_LIB.impl("split_prefix_pending_fwd_v1", _g1_split_prefix_pending_fwd_ac, "AutocastCUDA")
_WALNUT_G1_AUTOCAST_LIB.impl("split_prefix_pending_bwd_v1", _g1_split_prefix_pending_bwd_ac, "AutocastCUDA")


@torch.library.custom_op("walnut_g1::pack_prefix_out_fwd_v1", mutates_args=())
def _g1_pack_prefix_out_fwd_op(
    regs: torch.Tensor,
    base_5d: torch.Tensor,
    delta_5d: torch.Tensor,
    has_delta: bool,
    defer_pair: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    R = int(regs.shape[1])
    L_tok = int(base_5d.numel() // max(int(base_5d.shape[0]) * int(base_5d.shape[-1]), 1))
    return _impl_pack_prefix_out_fwd(regs, base_5d, delta_5d, True, True, has_delta, defer_pair, R, L_tok)


@_g1_pack_prefix_out_fwd_op.register_fake
def _(regs, base_5d, delta_5d, has_delta, defer_pair):
    dt = _resolve_compute_dtype(base_5d)
    B, R, C = regs.shape
    L_tok = int(base_5d.numel() // max(int(B) * int(C), 1))
    out_b = torch.empty((B, R + L_tok, C), device=base_5d.device, dtype=dt)
    out_d = (
        torch.empty((B, R + L_tok, C), device=base_5d.device, dtype=dt)
        if defer_pair
        else torch.empty((0,), device=base_5d.device, dtype=dt)
    )
    return out_b, out_d


def _g1_pack_prefix_out_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    regs, base_5d, delta_5d, has_delta, defer_pair = inputs
    B, T, H, W, C = base_5d.shape
    ctx.meta = (
        bool(has_delta),
        bool(defer_pair),
        int(regs.shape[1]),
        int(B),
        int(T),
        int(H),
        int(W),
        int(C),
        regs.dtype,
        base_5d.dtype,
        delta_5d.dtype if has_delta else base_5d.dtype,
        base_5d.device,
    )


def _g1_pack_prefix_out_bwd_dispatch(
    ctx: Any, d_base_cat: torch.Tensor | None, d_delta_cat: torch.Tensor | None
):
    has_delta, defer_pair, R, B, T, H, W, C, r_dt, b_dt, d_dt, dev = ctx.meta
    need_r = bool(ctx.needs_input_grad[0])
    need_b = bool(ctx.needs_input_grad[1])
    need_d = bool(has_delta and ctx.needs_input_grad[2])
    if not (need_r or need_b or need_d):
        return None, None, None, None, None

    has_db = d_base_cat is not None
    has_dd = bool(defer_pair and d_delta_cat is not None)
    if not has_db and not has_dd:
        return None, None, None, None, None

    if not defer_pair:
        assert d_base_cat is not None
        gr_raw, gtok_raw = _g1_split_prefix_pending_fwd_op(d_base_cat, d_base_cat, False, R, T, H, W)
        gb_raw = gtok_raw
        gd_raw = gtok_raw
    elif has_db and has_dd:
        assert d_base_cat is not None and d_delta_cat is not None
        same_buf = (
            (not _is_fake_or_abstract(d_base_cat))
            and d_base_cat.data_ptr() == d_delta_cat.data_ptr()
            and d_base_cat.stride() == d_delta_cat.stride()
            and d_base_cat.dtype == d_delta_cat.dtype
        )
        if same_buf:
            gr_raw, gtok_raw = _g1_split_prefix_pending_fwd_op(d_base_cat, d_base_cat, False, R, T, H, W)
            gb_raw = gtok_raw
            gd_raw = gtok_raw
        else:
            gr_raw, gb_raw = _g1_split_prefix_pending_fwd_op(d_base_cat, d_base_cat, False, R, T, H, W)
            _, gd_raw = _g1_split_prefix_pending_fwd_op(d_delta_cat, d_delta_cat, False, R, T, H, W)
    elif has_db:
        assert d_base_cat is not None
        gr_raw, gb_raw = _g1_split_prefix_pending_fwd_op(d_base_cat, d_base_cat, False, R, T, H, W)
        gd_raw = torch.zeros((B, T, H, W, C), device=dev, dtype=d_dt) if need_d else gb_raw
    else:
        assert d_delta_cat is not None
        _, gd_raw = _g1_split_prefix_pending_fwd_op(d_delta_cat, d_delta_cat, False, R, T, H, W)
        gr_raw = torch.zeros((B, R, C), device=dev, dtype=r_dt)
        gb_raw = torch.zeros((B, T, H, W, C), device=dev, dtype=b_dt) if need_b else gd_raw

    gr = (gr_raw.to(dtype=r_dt) if gr_raw.dtype != r_dt else gr_raw) if need_r else None
    gb = (gb_raw.to(dtype=b_dt) if gb_raw.dtype != b_dt else gb_raw) if need_b else None
    gd = (gd_raw.to(dtype=d_dt) if gd_raw.dtype != d_dt else gd_raw) if need_d else None
    return gr, gb, gd, None, None


_g1_pack_prefix_out_fwd_op.register_autograd(
    _g1_pack_prefix_out_bwd_dispatch, setup_context=_g1_pack_prefix_out_setup_ctx
)


def _g1_pack_prefix_out_fwd_ac(regs, base_5d, delta_5d, has_delta, defer_pair):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _g1_pack_prefix_out_fwd_op(
            _cast_cuda_ac(regs, dt),
            _cast_cuda_ac(base_5d, dt),
            _cast_cuda_ac(delta_5d, dt) if has_delta else delta_5d,
            has_delta,
            defer_pair,
        )


_WALNUT_G1_AUTOCAST_LIB.impl("pack_prefix_out_fwd_v1", _g1_pack_prefix_out_fwd_ac, "AutocastCUDA")


def fused_hyena_split_prefix_pending(
    x_cat: torch.Tensor,
    pending_cat: torch.Tensor | None,
    n_prefix_tokens: int,
    thw: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-pass fused `(x_cat + pending_cat) -> (regs_sum [B, R, C], x_5d_sum [B, T, H, W, C])`."""
    T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
    R = int(n_prefix_tokens)
    oob = _find_oob_cuda_fake(x_cat, pending_cat)
    if oob is not None:
        dt = _resolve_compute_dtype(x_cat)
        B, _L_tot, C = x_cat.shape
        want_g = bool(
            torch.is_grad_enabled()
            and (x_cat.requires_grad or (pending_cat is not None and pending_cat.requires_grad))
        )
        return (
            _make_oob_fake_out((B, R, C), x_cat.device, dt, want_g, oob),
            _make_oob_fake_out((B, T, H, W, C), x_cat.device, dt, want_g, oob),
        )
    has_p = pending_cat is not None
    p_arg = pending_cat if has_p else _empty_sentinel(x_cat.device, x_cat.dtype)
    return _g1_split_prefix_pending_fwd_op(x_cat, p_arg, has_p, R, T, H, W)


def fused_hyena_pack_prefix_out(
    regs_sum: torch.Tensor,
    out_base_5d: torch.Tensor,
    out_delta_5d: torch.Tensor | None,
    *,
    defer_output_residual: bool = False,
) -> Any:
    """1-pass fused outgoing prefix pack (`out_cat` when `defer_output_residual=False`, else `(base_cat, delta_cat)`)."""
    oob = _find_oob_cuda_fake(regs_sum, out_base_5d, out_delta_5d)
    if oob is not None:
        dt = _resolve_compute_dtype(out_base_5d)
        B, R, C = regs_sum.shape
        L_tok = int(out_base_5d.numel() // max(int(B) * int(C), 1))
        want_g = bool(
            torch.is_grad_enabled()
            and (
                regs_sum.requires_grad
                or out_base_5d.requires_grad
                or (out_delta_5d is not None and out_delta_5d.requires_grad)
            )
        )
        b_out = _make_oob_fake_out((B, R + L_tok, C), out_base_5d.device, dt, want_g, oob)
        if defer_output_residual:
            d_out = _make_oob_fake_out((B, R + L_tok, C), out_base_5d.device, dt, want_g, oob)
            return b_out, d_out
        return b_out
    has_d = out_delta_5d is not None
    d_arg = out_delta_5d if has_d else _empty_sentinel(out_base_5d.device, out_base_5d.dtype)
    out_b, out_d = _g1_pack_prefix_out_fwd_op(regs_sum, out_base_5d, d_arg, has_d, bool(defer_output_residual))
    return (out_b, out_d) if defer_output_residual else out_b


def fused_drop_prefix_5d(
    x_cat: torch.Tensor,
    n_prefix_tokens: int,
    thw: tuple[int, int, int],
) -> torch.Tensor:
    """Extract contiguous `[B, T, H, W, C]` spatial tokens from `[B, R + L, C]` with `0` `SliceBackward0`."""
    R = int(n_prefix_tokens)
    T, H, W = int(thw[0]), int(thw[1]), int(thw[2])
    if R == 0:
        return x_cat.reshape(x_cat.shape[0], T, H, W, x_cat.shape[2])
    _, x_5d = fused_hyena_split_prefix_pending(x_cat, None, R, (T, H, W))
    return x_5d


# =============================================================================
# 3. Deliverable 4a: Seam-1 `(qs, ks, vs)` Save vs Recompute (`BTCHW` & `BHL`)
# =============================================================================


def _impl_pre_fft_btchw_saved_fwd(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
    save_qkv_spatial: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q3 = _so_nvsubq._get_q3_shared()
    if not (_HAS_TRITON and q_proj.is_cuda and q_proj.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        z_bhl, v_blh, inv_ql2, rstd = q3["pre_ref_fwd"](
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal
        )
        empty = torch.empty((0,), device=q_proj.device, dtype=q_proj.dtype)
        return z_bhl.transpose(1, 2).contiguous(), v_blh, inv_ql2, rstd, empty, empty, empty

    B, T, H, W, C = q_proj.shape
    S = H * W
    BT = B * T
    out_dtype = q_proj.dtype
    t_shift = 2 if causal_temporal else 1

    qc = q_proj.contiguous()
    kc = k_proj.contiguous()
    vc = v_proj.contiguous()
    w2d_3_9_c = w_2d.contiguous().view(3, C, 9).transpose(1, 2).contiguous()
    wt_3_3_c = w_t.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
    inwc = in_norm_w.contiguous()

    qs = torch.empty_like(qc)
    ks = torch.empty_like(kc)
    vs = torch.empty_like(vc)

    BH_2D = 32 if H >= 32 else 16
    BW_2D, BC_2D = 16, (128 if qc.dtype in (torch.bfloat16, torch.float16) else 64)
    nw_2d = triton.cdiv(W, BW_2D)
    nh_2d = triton.cdiv(H, BH_2D)
    q3["dw2d_3stream"][(triton.cdiv(C, BC_2D) * nw_2d, nh_2d, 3 * BT)](
        qc,
        kc,
        vc,
        w2d_3_9_c,
        qs,
        ks,
        vs,
        BT,
        H,
        W,
        C,
        nw_2d,
        SIGN=1,
        BLOCK_H=BH_2D,
        BLOCK_W=BW_2D,
        BLOCK_C=BC_2D,
        NS=4,
        num_warps=4,
    )

    z_btchw = torch.empty((B, T, C, H, W), device=qc.device, dtype=out_dtype)
    v_blh = torch.empty((B, T, H, W, C), device=qc.device, dtype=out_dtype)
    inv_ql2 = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)
    rstd = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)

    BS_QK, BC_QK = 32, 64
    n_c_qk = triton.cdiv(C, BC_QK)
    nc_pad = max(16, triton.next_power_of_2(n_c_qk))
    ql2_part = torch.empty((B, T, S, n_c_qk), device=qc.device, dtype=torch.float32)
    u2_part = torch.empty((B, T, S, n_c_qk), device=qc.device, dtype=torch.float32)

    nw_qkf = 2 if (S % 16 == 0 and C % 16 == 0 and qc.dtype in (torch.bfloat16, torch.float16)) else 4
    # NOTE: the `btcs` kernel indexes `pid_bt = program_id(0)`, `pid_s = program_id(2)` (matches upstream launcher).
    _so_nvsubq._nvsubq_dw1d_qk_unnorm_btcs_fwd_kernel[(BT, n_c_qk, triton.cdiv(S, BS_QK))](
        qs.view(B, T, S, C),
        ks.view(B, T, S, C),
        wt_3_3_c,
        z_btchw.view(BT, C, S),
        ql2_part,
        u2_part,
        T,
        S,
        C,
        n_c_qk,
        T_SHIFT=t_shift,
        BLOCK_S=BS_QK,
        BLOCK_C=BC_QK,
        num_warps=nw_qkf,
    )
    if not save_qkv_spatial:
        del qs, ks

    BS_V, BC_V = 32, 128 if C >= 128 else 64
    q3["dw1d_v_fwd"][(triton.cdiv(S, BS_V), triton.cdiv(C, BC_V), BT)](
        vs.view(B, T, S, C),
        wt_3_3_c[2],
        v_blh.view(B, T, S, C),
        T,
        S,
        C,
        T_SHIFT=t_shift,
        BLOCK_S=BS_V,
        BLOCK_C=BC_V,
        num_warps=2,
    )
    if not save_qkv_spatial:
        del vs

    q3["in_norm_bhl"][(triton.cdiv(S, 32), BT)](
        z_btchw.view(BT, C, S),
        ql2_part.view(BT, S, n_c_qk),
        u2_part.view(BT, S, n_c_qk),
        inwc,
        inv_ql2.view(BT, S),
        rstd.view(BT, S),
        C,
        S,
        n_c_qk,
        NC_PAD=nc_pad,
        eps=float(eps),
        BLOCK_N=32,
        BLOCK_C=64,
        num_warps=2,
    )
    if save_qkv_spatial:
        return z_btchw, v_blh, inv_ql2, rstd, qs, ks, vs
    empty = torch.empty((0,), device=qc.device, dtype=out_dtype)
    return z_btchw, v_blh, inv_ql2, rstd, empty, empty, empty


def _impl_pre_fft_btchw_saved_bwd(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    z_btchw: torch.Tensor,
    inv_ql2: torch.Tensor,
    rstd: torch.Tensor,
    qs_saved: torch.Tensor,
    ks_saved: torch.Tensor,
    vs_saved: torch.Tensor,
    has_saved_qkv: bool,
    dz_btchw: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not has_saved_qkv or qs_saved.numel() == 0:
        return _so_nvsubq._q3_pre_fft_btchw_bwd_impl(
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd, dz_btchw, dv_blh, eps, causal_temporal
        )
    q3 = _so_nvsubq._get_q3_shared()
    B, T, H, W, C = q_proj.shape
    S = H * W
    BT = B * T
    N_per_b = T * S
    t_shift = 2 if causal_temporal else 1

    qc = q_proj.contiguous()
    kc = k_proj.contiguous()
    vc = v_proj.contiguous()
    zc = z_btchw.contiguous()
    dzc = dz_btchw.contiguous()
    dvc = dv_blh.contiguous()
    w2d_3_9_c = w_2d.contiguous().view(3, C, 9).transpose(1, 2).contiguous()
    wt_3_3_c = w_t.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
    inwc = in_norm_w.contiguous()
    iqc = inv_ql2.contiguous()
    rsc = rstd.contiguous()
    qs = qs_saved.contiguous()
    ks = ks_saved.contiguous()
    vs = vs_saved.contiguous()

    crms = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)
    dotq = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)
    q3["crms_bhl"][(triton.cdiv(S, 32), BT)](
        zc.view(BT, C, S),
        dzc.view(BT, C, S),
        iqc.view(BT, S),
        rsc.view(BT, S),
        crms.view(BT, S),
        dotq.view(BT, S),
        C,
        S,
        eps=float(eps),
        BLOCK_N=32,
        BLOCK_C=64,
        num_warps=2,
    )

    # Skip Step 2 (`dw2d_3stream` recompute) completely — consume saved `(qs, ks, vs)` directly!
    dqs = torch.empty_like(qc)
    dks = torch.empty_like(kc)
    dvs = torch.empty_like(vc)

    BS_QK_B, BC_QK_B = 16, 32
    n_s_b = triton.cdiv(S, BS_QK_B)
    n_c_b = triton.cdiv(C, BC_QK_B)
    dwt_qk_part = torch.empty((B * n_s_b, 2, 3, C), device=qc.device, dtype=torch.float32)
    dinw_part = torch.empty((B * n_s_b, C), device=qc.device, dtype=torch.float32)
    nw_qkb = 2 if (S % 16 == 0 and C % 16 == 0 and qc.dtype in (torch.bfloat16, torch.float16)) else 4
    _so_nvsubq._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel[(n_s_b, n_c_b, B)](
        qs.view(B, T, S, C),
        ks.view(B, T, S, C),
        wt_3_3_c,
        inwc,
        dzc.view(B, T, C, S),
        iqc.view(B, N_per_b),
        rsc.view(B, N_per_b),
        crms.view(B, N_per_b),
        dotq.view(B, N_per_b),
        dqs.view(B, T, S, C),
        dks.view(B, T, S, C),
        dwt_qk_part,
        dinw_part,
        T,
        S,
        C,
        n_s_b,
        T_SHIFT=t_shift,
        BLOCK_S=BS_QK_B,
        BLOCK_C=BC_QK_B,
        num_warps=nw_qkb,
    )
    del crms, dotq

    BS_VB, BC_VB = 32, 64
    dwt_v_part = torch.empty((BT, 3, C), device=qc.device, dtype=torch.float32)
    q3["dw1d_v_bwd"][(triton.cdiv(C, BC_VB), BT)](
        vs.view(B, T, S, C),
        dvc.view(B, T, S, C),
        wt_3_3_c[2],
        dvs.view(B, T, S, C),
        dwt_v_part,
        T,
        S,
        C,
        T_SHIFT=t_shift,
        BLOCK_S=BS_VB,
        BLOCK_C=BC_VB,
        num_warps=2,
    )

    BH_2D = 32 if H >= 32 else 16
    BW_2D, BC_2D = 16, (128 if qc.dtype in (torch.bfloat16, torch.float16) else 64)
    nw_2d = triton.cdiv(W, BW_2D)
    nh_2d = triton.cdiv(H, BH_2D)
    dq_proj = torch.empty_like(qc)
    dk_proj = torch.empty_like(kc)
    dv_proj = torch.empty_like(vc)
    q3["dw2d_3stream"][(triton.cdiv(C, BC_2D) * nw_2d, nh_2d, 3 * BT)](
        dqs,
        dks,
        dvs,
        w2d_3_9_c,
        dq_proj,
        dk_proj,
        dv_proj,
        BT,
        H,
        W,
        C,
        nw_2d,
        SIGN=-1,
        BLOCK_H=BH_2D,
        BLOCK_W=BW_2D,
        BLOCK_C=BC_2D,
        NS=4,
        num_warps=4,
    )

    BW_DW, BC_DW = 16, 64
    dw2_part = torch.empty((3, BT, 9, C), device=qc.device, dtype=torch.float32)
    q3["dw2d_dw"][(triton.cdiv(C, BC_DW), 3, 3 * BT)](
        qc,
        kc,
        vc,
        dqs,
        dks,
        dvs,
        dw2_part,
        BT,
        H,
        W,
        C,
        BLOCK_W=BW_DW,
        BLOCK_C=BC_DW,
        NS=3,
        num_warps=2,
    )
    del dqs, dks, dvs

    dw_2d = dw2_part.sum(dim=1).transpose(1, 2).contiguous().view_as(w_2d).to(dtype=w_2d.dtype)
    dw_t_3_3_c = torch.cat((dwt_qk_part.sum(dim=0), dwt_v_part.sum(dim=0, keepdim=True)), dim=0)
    dw_t = dw_t_3_3_c.transpose(1, 2).contiguous().view_as(w_t).to(dtype=w_t.dtype)
    d_inw = dinw_part.sum(dim=0).to(dtype=in_norm_w.dtype)
    return dq_proj, dk_proj, dv_proj, dw_2d, dw_t, d_inw


def _impl_pre_fft_bhl_saved_fwd(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
    save_qkv_spatial: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not (_HAS_TRITON and q_proj.is_cuda and q_proj.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        z_bhl, v_blh, inv_ql2, rstd = _so_hnd._q3_pre_fft_ref_fwd(
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal
        )
        empty = torch.empty((0,), device=q_proj.device, dtype=q_proj.dtype)
        return z_bhl, v_blh, inv_ql2, rstd, empty, empty, empty

    B, T, H, W, C = q_proj.shape
    S = H * W
    BT = B * T
    N_per_b = T * S
    out_dtype = q_proj.dtype
    t_shift = 2 if causal_temporal else 1

    qc = q_proj.contiguous()
    kc = k_proj.contiguous()
    vc = v_proj.contiguous()
    w2d_3_9_c = w_2d.contiguous().view(3, C, 9).transpose(1, 2).contiguous()
    wt_3_3_c = w_t.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
    inwc = in_norm_w.contiguous()

    qs = torch.empty_like(qc)
    ks = torch.empty_like(kc)
    vs = torch.empty_like(vc)

    BH_2D = 32 if H >= 32 else 16
    BW_2D, BC_2D = 16, (128 if qc.dtype in (torch.bfloat16, torch.float16) else 64)
    nw_2d = triton.cdiv(W, BW_2D)
    nh_2d = triton.cdiv(H, BH_2D)
    _so_hnd._q3_dw2d_qkv_3stream_conv_kernel[(triton.cdiv(C, BC_2D) * nw_2d, nh_2d, 3 * BT)](
        qc,
        kc,
        vc,
        w2d_3_9_c,
        qs,
        ks,
        vs,
        BT,
        H,
        W,
        C,
        nw_2d,
        SIGN=1,
        BLOCK_H=BH_2D,
        BLOCK_W=BW_2D,
        BLOCK_C=BC_2D,
        NS=4,
        num_warps=4,
    )

    z_bhl = torch.empty((B, C, T, H, W), device=qc.device, dtype=out_dtype)
    v_blh = torch.empty((B, T, H, W, C), device=qc.device, dtype=out_dtype)
    inv_ql2 = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)
    rstd = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)

    BS_QK, BC_QK = 32, 64
    n_c_qk = triton.cdiv(C, BC_QK)
    nc_pad = max(16, triton.next_power_of_2(n_c_qk))
    ql2_part = torch.empty((B, T, S, n_c_qk), device=qc.device, dtype=torch.float32)
    u2_part = torch.empty((B, T, S, n_c_qk), device=qc.device, dtype=torch.float32)

    # Exact upstream `_q3_pre_fft_fwd_impl` launch (`hyena_nd.py:7307`): `[B, C, T, S]` view, `num_warps=2`.
    _so_hnd._q3_dw1d_qk_unnorm_fwd_kernel[(triton.cdiv(S, BS_QK), n_c_qk, BT)](
        qs.view(B, T, S, C),
        ks.view(B, T, S, C),
        wt_3_3_c,
        z_bhl.view(B, C, T, S),
        ql2_part,
        u2_part,
        T,
        S,
        C,
        n_c_qk,
        T_SHIFT=t_shift,
        BLOCK_S=BS_QK,
        BLOCK_C=BC_QK,
        num_warps=2,
    )
    if not save_qkv_spatial:
        del qs, ks

    BS_V, BC_V = 32, 128 if C >= 128 else 64
    _so_hnd._q3_dw1d_v_fwd_kernel[(triton.cdiv(S, BS_V), triton.cdiv(C, BC_V), BT)](
        vs.view(B, T, S, C),
        wt_3_3_c[2],
        v_blh.view(B, T, S, C),
        T,
        S,
        C,
        T_SHIFT=t_shift,
        BLOCK_S=BS_V,
        BLOCK_C=BC_V,
        num_warps=2,
    )
    if not save_qkv_spatial:
        del vs

    _so_hnd._q3_in_norm_bhl_inplace_kernel[(triton.cdiv(N_per_b, 32), B)](
        z_bhl.view(B, C, N_per_b),
        ql2_part.view(B, N_per_b, n_c_qk),
        u2_part.view(B, N_per_b, n_c_qk),
        inwc,
        inv_ql2.view(B, N_per_b),
        rstd.view(B, N_per_b),
        C,
        N_per_b,
        n_c_qk,
        NC_PAD=nc_pad,
        eps=float(eps),
        BLOCK_N=32,
        BLOCK_C=64,
        num_warps=2,
    )
    if save_qkv_spatial:
        return z_bhl, v_blh, inv_ql2, rstd, qs, ks, vs
    empty = torch.empty((0,), device=qc.device, dtype=out_dtype)
    return z_bhl, v_blh, inv_ql2, rstd, empty, empty, empty


def _impl_pre_fft_bhl_saved_bwd(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    z_bhl: torch.Tensor,
    inv_ql2: torch.Tensor,
    rstd: torch.Tensor,
    qs_saved: torch.Tensor,
    ks_saved: torch.Tensor,
    vs_saved: torch.Tensor,
    has_saved_qkv: bool,
    dz_bhl: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not has_saved_qkv or qs_saved.numel() == 0:
        return _so_hnd._q3_pre_fft_bwd_impl(
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd, dz_bhl, dv_blh, eps, causal_temporal
        )

    B, T, H, W, C = q_proj.shape
    S = H * W
    BT = B * T
    N_per_b = T * S
    t_shift = 2 if causal_temporal else 1

    qc = q_proj.contiguous()
    kc = k_proj.contiguous()
    vc = v_proj.contiguous()
    zc = z_bhl.contiguous()
    dzc = dz_bhl.contiguous()
    dvc = dv_blh.contiguous()
    w2d_3_9_c = w_2d.contiguous().view(3, C, 9).transpose(1, 2).contiguous()
    wt_3_3_c = w_t.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
    inwc = in_norm_w.contiguous()
    iqc = inv_ql2.contiguous()
    rsc = rstd.contiguous()
    qs = qs_saved.contiguous()
    ks = ks_saved.contiguous()
    vs = vs_saved.contiguous()

    crms = torch.empty((B, N_per_b), device=qc.device, dtype=torch.float32)
    dotq = torch.empty((B, N_per_b), device=qc.device, dtype=torch.float32)
    _so_hnd._q3_crms_bhl_kernel[(triton.cdiv(N_per_b, 32), B)](
        zc.view(B, C, N_per_b),
        dzc.view(B, C, N_per_b),
        iqc.view(B, N_per_b),
        rsc.view(B, N_per_b),
        crms,
        dotq,
        C,
        N_per_b,
        eps=float(eps),
        BLOCK_N=32,
        BLOCK_C=64,
        num_warps=2,
    )

    dqs = torch.empty_like(qc)
    dks = torch.empty_like(kc)
    dvs = torch.empty_like(vc)

    BS_QK_B, BC_QK_B = 16, 32
    n_s_b = triton.cdiv(S, BS_QK_B)
    n_c_b = triton.cdiv(C, BC_QK_B)
    dwt_qk_part = torch.empty((B * n_s_b, 2, 3, C), device=qc.device, dtype=torch.float32)
    dinw_part = torch.empty((B * n_s_b, C), device=qc.device, dtype=torch.float32)
    nw_qkb = 2 if qc.dtype in (torch.bfloat16, torch.float16) else 4
    _so_hnd._q3_dw1d_qk_gate_1pass_bwd_kernel[(n_s_b, n_c_b, B)](
        qs.view(B, T, S, C),
        ks.view(B, T, S, C),
        wt_3_3_c,
        inwc,
        dzc.view(B, C, N_per_b),
        iqc.view(B, N_per_b),
        rsc.view(B, N_per_b),
        crms,
        dotq,
        dqs.view(B, T, S, C),
        dks.view(B, T, S, C),
        dwt_qk_part,
        dinw_part,
        T,
        S,
        C,
        n_s_b,
        T_SHIFT=t_shift,
        BLOCK_S=BS_QK_B,
        BLOCK_C=BC_QK_B,
        num_warps=nw_qkb,
    )
    del crms, dotq

    BS_VB, BC_VB = 32, 64
    dwt_v_part = torch.empty((BT, 3, C), device=qc.device, dtype=torch.float32)
    _so_hnd._q3_dw1d_v_bwd_fused_kernel[(triton.cdiv(C, BC_VB), BT)](
        vs.view(B, T, S, C),
        dvc.view(B, T, S, C),
        wt_3_3_c[2],
        dvs.view(B, T, S, C),
        dwt_v_part,
        T,
        S,
        C,
        T_SHIFT=t_shift,
        BLOCK_S=BS_VB,
        BLOCK_C=BC_VB,
        num_warps=2,
    )

    BH_2D = 32 if H >= 32 else 16
    BW_2D, BC_2D = 16, (128 if qc.dtype in (torch.bfloat16, torch.float16) else 64)
    nw_2d = triton.cdiv(W, BW_2D)
    nh_2d = triton.cdiv(H, BH_2D)
    dq_proj = torch.empty_like(qc)
    dk_proj = torch.empty_like(kc)
    dv_proj = torch.empty_like(vc)
    _so_hnd._q3_dw2d_qkv_3stream_conv_kernel[(triton.cdiv(C, BC_2D) * nw_2d, nh_2d, 3 * BT)](
        dqs,
        dks,
        dvs,
        w2d_3_9_c,
        dq_proj,
        dk_proj,
        dv_proj,
        BT,
        H,
        W,
        C,
        nw_2d,
        SIGN=-1,
        BLOCK_H=BH_2D,
        BLOCK_W=BW_2D,
        BLOCK_C=BC_2D,
        NS=4,
        num_warps=4,
    )

    BW_DW, BC_DW = 16, 64
    dw2_part = torch.empty((3, BT, 9, C), device=qc.device, dtype=torch.float32)
    _so_hnd._q3_dw2d_qkv_dw_nobarrier_kernel[(triton.cdiv(C, BC_DW), 3, 3 * BT)](
        qc,
        kc,
        vc,
        dqs,
        dks,
        dvs,
        dw2_part,
        BT,
        H,
        W,
        C,
        BLOCK_W=BW_DW,
        BLOCK_C=BC_DW,
        NS=3,
        num_warps=2,
    )
    del dqs, dks, dvs

    dw_2d = dw2_part.sum(dim=1).transpose(1, 2).contiguous().view_as(w_2d).to(dtype=w_2d.dtype)
    dw_t_3_3_c = torch.cat((dwt_qk_part.sum(dim=0), dwt_v_part.sum(dim=0, keepdim=True)), dim=0)
    dw_t = dw_t_3_3_c.transpose(1, 2).contiguous().view_as(w_t).to(dtype=w_t.dtype)
    d_inw = dinw_part.sum(dim=0).to(dtype=in_norm_w.dtype)
    return dq_proj, dk_proj, dv_proj, dw_2d, dw_t, d_inw


@torch.library.custom_op("walnut_g1::pre_fft_btchw_saved_fwd_v1", mutates_args=())
def _g1_pre_fft_btchw_saved_fwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
    save_qkv_spatial: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_pre_fft_btchw_saved_fwd(
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal, save_qkv_spatial
    )


@_g1_pre_fft_btchw_saved_fwd_op.register_fake
def _(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal, save_qkv_spatial):
    B, T, H, W, C = q_proj.shape
    # Mirror the real impl: the non-Triton / non-CUDA / fp64 reference fallback saves nothing (`(0,)`).
    real_save = bool(
        save_qkv_spatial
        and _HAS_TRITON
        and q_proj.device.type == "cuda"
        and q_proj.dtype in (torch.float32, torch.bfloat16, torch.float16)
    )
    shp = (B, T, H, W, C) if real_save else (0,)
    qs = torch.empty(shp, device=q_proj.device, dtype=q_proj.dtype)
    ks = torch.empty(shp, device=k_proj.device, dtype=k_proj.dtype)
    vs = torch.empty(shp, device=v_proj.device, dtype=v_proj.dtype)
    return (
        torch.empty((B, T, C, H, W), device=q_proj.device, dtype=q_proj.dtype),
        torch.empty((B, T, H, W, C), device=q_proj.device, dtype=q_proj.dtype),
        torch.empty((B, T, H * W), device=q_proj.device, dtype=torch.float32),
        torch.empty((B, T, H * W), device=q_proj.device, dtype=torch.float32),
        qs,
        ks,
        vs,
    )


@torch.library.custom_op("walnut_g1::pre_fft_btchw_saved_bwd_v1", mutates_args=())
def _g1_pre_fft_btchw_saved_bwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    z_btchw: torch.Tensor,
    inv_ql2: torch.Tensor,
    rstd: torch.Tensor,
    qs_saved: torch.Tensor,
    ks_saved: torch.Tensor,
    vs_saved: torch.Tensor,
    has_saved_qkv: bool,
    dz_btchw: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_pre_fft_btchw_saved_bwd(
        q_proj,
        k_proj,
        v_proj,
        w_2d,
        w_t,
        in_norm_w,
        z_btchw,
        inv_ql2,
        rstd,
        qs_saved,
        ks_saved,
        vs_saved,
        has_saved_qkv,
        dz_btchw,
        dv_blh,
        eps,
        causal_temporal,
    )


@_g1_pre_fft_btchw_saved_bwd_op.register_fake
def _(
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd,
    qs_saved, ks_saved, vs_saved, has_saved_qkv, dz_btchw, dv_blh, eps, causal_temporal,
):
    return (
        torch.empty(q_proj.shape, device=q_proj.device, dtype=q_proj.dtype),
        torch.empty(k_proj.shape, device=k_proj.device, dtype=k_proj.dtype),
        torch.empty(v_proj.shape, device=v_proj.device, dtype=v_proj.dtype),
        torch.empty(w_2d.shape, device=w_2d.device, dtype=w_2d.dtype),
        torch.empty(w_t.shape, device=w_t.device, dtype=w_t.dtype),
        torch.empty(in_norm_w.shape, device=in_norm_w.device, dtype=in_norm_w.dtype),
    )


def _g1_pre_btchw_saved_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal, save_qkv_spatial = inputs
    z_btchw, _v_blh, inv_ql2, rstd, qs, ks, vs = output
    ctx.save_for_backward(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd, qs, ks, vs)
    ctx.meta = (float(eps), bool(causal_temporal), bool(save_qkv_spatial))


def _g1_pre_btchw_saved_bwd_dispatch(ctx: Any, dz_btchw, dv_blh, _diq, _drs, _dqs, _dks, _dvs):
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd, qs, ks, vs = ctx.saved_tensors
    eps, causal_temporal, save_qkv_spatial = ctx.meta
    dz_arg = dz_btchw if dz_btchw is not None else torch.zeros_like(z_btchw)
    dv_arg = dv_blh if dv_blh is not None else torch.zeros(v_proj.shape, device=v_proj.device, dtype=v_proj.dtype)
    if not (_HAS_TRITON and q_proj.is_cuda and q_proj.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        q3 = _so_nvsubq._get_q3_shared()
        dq, dk, dv, dw2, dwt, dinw = q3["pre_ref_bwd"](
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w,
            dz_arg.transpose(1, 2).contiguous(), dv_arg, eps, causal_temporal,
        )
        return dq, dk, dv, dw2, dwt, dinw, None, None, None
    dq, dk, dv, dw2, dwt, dinw = _g1_pre_fft_btchw_saved_bwd_op(
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd,
        qs, ks, vs, save_qkv_spatial, dz_arg, dv_arg, eps, causal_temporal,
    )
    return dq, dk, dv, dw2, dwt, dinw, None, None, None


_g1_pre_fft_btchw_saved_fwd_op.register_autograd(
    _g1_pre_btchw_saved_bwd_dispatch, setup_context=_g1_pre_btchw_saved_setup_ctx
)


def _g1_pre_btchw_saved_fwd_ac(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal, save_qkv_spatial):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _g1_pre_fft_btchw_saved_fwd_op(
            _cast_cuda_ac(q_proj, dt),
            _cast_cuda_ac(k_proj, dt),
            _cast_cuda_ac(v_proj, dt),
            w_2d,
            w_t,
            in_norm_w,
            eps,
            causal_temporal,
            save_qkv_spatial,
        )


def _g1_pre_btchw_saved_bwd_ac(
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd,
    qs_saved, ks_saved, vs_saved, has_saved_qkv, dz_btchw, dv_blh, eps, causal_temporal,
):
    with torch.amp.autocast("cuda", enabled=False):
        return _g1_pre_fft_btchw_saved_bwd_op(
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd,
            qs_saved, ks_saved, vs_saved, has_saved_qkv, dz_btchw, dv_blh, eps, causal_temporal,
        )


_WALNUT_G1_AUTOCAST_LIB.impl("pre_fft_btchw_saved_fwd_v1", _g1_pre_btchw_saved_fwd_ac, "AutocastCUDA")
_WALNUT_G1_AUTOCAST_LIB.impl("pre_fft_btchw_saved_bwd_v1", _g1_pre_btchw_saved_bwd_ac, "AutocastCUDA")


@torch.library.custom_op("walnut_g1::pre_fft_bhl_saved_fwd_v1", mutates_args=())
def _g1_pre_fft_bhl_saved_fwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
    save_qkv_spatial: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_pre_fft_bhl_saved_fwd(
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal, save_qkv_spatial
    )


@_g1_pre_fft_bhl_saved_fwd_op.register_fake
def _(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal, save_qkv_spatial):
    B, T, H, W, C = q_proj.shape
    # Mirror the real impl: the non-Triton / non-CUDA / fp64 reference fallback saves nothing (`(0,)`).
    real_save = bool(
        save_qkv_spatial
        and _HAS_TRITON
        and q_proj.device.type == "cuda"
        and q_proj.dtype in (torch.float32, torch.bfloat16, torch.float16)
    )
    shp = (B, T, H, W, C) if real_save else (0,)
    qs = torch.empty(shp, device=q_proj.device, dtype=q_proj.dtype)
    ks = torch.empty(shp, device=k_proj.device, dtype=k_proj.dtype)
    vs = torch.empty(shp, device=v_proj.device, dtype=v_proj.dtype)
    return (
        torch.empty((B, C, T, H, W), device=q_proj.device, dtype=q_proj.dtype),
        torch.empty((B, T, H, W, C), device=q_proj.device, dtype=q_proj.dtype),
        torch.empty((B, T, H * W), device=q_proj.device, dtype=torch.float32),
        torch.empty((B, T, H * W), device=q_proj.device, dtype=torch.float32),
        qs,
        ks,
        vs,
    )


@torch.library.custom_op("walnut_g1::pre_fft_bhl_saved_bwd_v1", mutates_args=())
def _g1_pre_fft_bhl_saved_bwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    z_bhl: torch.Tensor,
    inv_ql2: torch.Tensor,
    rstd: torch.Tensor,
    qs_saved: torch.Tensor,
    ks_saved: torch.Tensor,
    vs_saved: torch.Tensor,
    has_saved_qkv: bool,
    dz_bhl: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_pre_fft_bhl_saved_bwd(
        q_proj,
        k_proj,
        v_proj,
        w_2d,
        w_t,
        in_norm_w,
        z_bhl,
        inv_ql2,
        rstd,
        qs_saved,
        ks_saved,
        vs_saved,
        has_saved_qkv,
        dz_bhl,
        dv_blh,
        eps,
        causal_temporal,
    )


@_g1_pre_fft_bhl_saved_bwd_op.register_fake
def _(
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd,
    qs_saved, ks_saved, vs_saved, has_saved_qkv, dz_bhl, dv_blh, eps, causal_temporal,
):
    return (
        torch.empty(q_proj.shape, device=q_proj.device, dtype=q_proj.dtype),
        torch.empty(k_proj.shape, device=k_proj.device, dtype=k_proj.dtype),
        torch.empty(v_proj.shape, device=v_proj.device, dtype=v_proj.dtype),
        torch.empty(w_2d.shape, device=w_2d.device, dtype=w_2d.dtype),
        torch.empty(w_t.shape, device=w_t.device, dtype=w_t.dtype),
        torch.empty(in_norm_w.shape, device=in_norm_w.device, dtype=in_norm_w.dtype),
    )


def _g1_pre_bhl_saved_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal, save_qkv_spatial = inputs
    z_bhl, _v_blh, inv_ql2, rstd, qs, ks, vs = output
    ctx.save_for_backward(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd, qs, ks, vs)
    ctx.meta = (float(eps), bool(causal_temporal), bool(save_qkv_spatial))


def _g1_pre_bhl_saved_bwd_dispatch(ctx: Any, dz_bhl, dv_blh, _diq, _drs, _dqs, _dks, _dvs):
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd, qs, ks, vs = ctx.saved_tensors
    eps, causal_temporal, save_qkv_spatial = ctx.meta
    dz_arg = dz_bhl if dz_bhl is not None else torch.zeros_like(z_bhl)
    dv_arg = dv_blh if dv_blh is not None else torch.zeros(v_proj.shape, device=v_proj.device, dtype=v_proj.dtype)
    if not (_HAS_TRITON and q_proj.is_cuda and q_proj.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        dq, dk, dv, dw2, dwt, dinw = _so_hnd._q3_pre_fft_ref_bwd(
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, dz_arg, dv_arg, eps, causal_temporal
        )
        return dq, dk, dv, dw2, dwt, dinw, None, None, None
    dq, dk, dv, dw2, dwt, dinw = _g1_pre_fft_bhl_saved_bwd_op(
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd,
        qs, ks, vs, save_qkv_spatial, dz_arg, dv_arg, eps, causal_temporal,
    )
    return dq, dk, dv, dw2, dwt, dinw, None, None, None


_g1_pre_fft_bhl_saved_fwd_op.register_autograd(
    _g1_pre_bhl_saved_bwd_dispatch, setup_context=_g1_pre_bhl_saved_setup_ctx
)


def _g1_pre_bhl_saved_fwd_ac(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal, save_qkv_spatial):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _g1_pre_fft_bhl_saved_fwd_op(
            _cast_cuda_ac(q_proj, dt),
            _cast_cuda_ac(k_proj, dt),
            _cast_cuda_ac(v_proj, dt),
            w_2d,
            w_t,
            in_norm_w,
            eps,
            causal_temporal,
            save_qkv_spatial,
        )


def _g1_pre_bhl_saved_bwd_ac(
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd,
    qs_saved, ks_saved, vs_saved, has_saved_qkv, dz_bhl, dv_blh, eps, causal_temporal,
):
    with torch.amp.autocast("cuda", enabled=False):
        return _g1_pre_fft_bhl_saved_bwd_op(
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd,
            qs_saved, ks_saved, vs_saved, has_saved_qkv, dz_bhl, dv_blh, eps, causal_temporal,
        )


_WALNUT_G1_AUTOCAST_LIB.impl("pre_fft_bhl_saved_fwd_v1", _g1_pre_bhl_saved_fwd_ac, "AutocastCUDA")
_WALNUT_G1_AUTOCAST_LIB.impl("pre_fft_bhl_saved_bwd_v1", _g1_pre_bhl_saved_bwd_ac, "AutocastCUDA")


def hyena_q3_pre_fft_btchw_g1(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
    *,
    save_qkv_spatial: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-transpose `BTCHW` Seam-1 with toggleable `save_qkv_spatial` (`0 B` extra VRAM in `no_grad`/eval)."""
    oob = _find_oob_cuda_fake(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w)
    if oob is not None:
        dt = _resolve_compute_dtype(q_proj)
        B, T, H, W, C = q_proj.shape
        want_g = bool(
            torch.is_grad_enabled()
            and any(t.requires_grad for t in (q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w))
        )
        return (
            _make_oob_fake_out((B, T, C, H, W), q_proj.device, dt, want_g, oob),
            _make_oob_fake_out((B, T, H, W, C), q_proj.device, dt, want_g, oob),
        )
    need_save = bool(
        save_qkv_spatial
        and torch.is_grad_enabled()
        and any(t.requires_grad for t in (q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w))
    )
    if not need_save:
        return _so_nvsubq.hyena_q3_pre_fft_btchw(
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, float(eps), bool(causal_temporal)
        )
    z_btchw, v_blh, _, _, _, _, _ = _g1_pre_fft_btchw_saved_fwd_op(
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, float(eps), bool(causal_temporal), True
    )
    return z_btchw, v_blh


def hyena_q3_pre_fft_bhl_g1(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
    *,
    save_qkv_spatial: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`BHL` Seam-1 with toggleable `save_qkv_spatial` (`0 B` extra VRAM in `no_grad`/eval)."""
    oob = _find_oob_cuda_fake(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w)
    if oob is not None:
        dt = _resolve_compute_dtype(q_proj)
        B, T, H, W, C = q_proj.shape
        want_g = bool(
            torch.is_grad_enabled()
            and any(t.requires_grad for t in (q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w))
        )
        return (
            _make_oob_fake_out((B, C, T, H, W), q_proj.device, dt, want_g, oob),
            _make_oob_fake_out((B, T, H, W, C), q_proj.device, dt, want_g, oob),
        )
    need_save = bool(
        save_qkv_spatial
        and torch.is_grad_enabled()
        and any(t.requires_grad for t in (q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w))
    )
    if not need_save:
        return _so_hnd.hyena_q3_pre_fft(
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, float(eps), bool(causal_temporal)
        )
    z_bhl, v_blh, _, _, _, _, _ = _g1_pre_fft_bhl_saved_fwd_op(
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, float(eps), bool(causal_temporal), True
    )
    return z_bhl, v_blh


# =============================================================================
# 4. Deliverable 4b: Fused Seam-2 `conv1d_t + outer_gate + RMSNorm -> NVFP4 RHT`
# =============================================================================


class _G1NVFP4WoSpec:
    """Structured callable `wo_fn` carrying NVFP4 `amax_ring` metadata for fused Seam-2 + standalone fallback."""

    __slots__ = (
        "wo_weight",
        "amax_ring",
        "rotate_ring",
        "use_rht",
        "use_bwd_sr",
        "use_delayed_amax",
        "headrooms",
    )

    def __init__(
        self,
        wo_weight: torch.Tensor,
        amax_ring: torch.Tensor | None,
        rotate_ring: bool,
        use_rht: bool,
        use_bwd_sr: bool,
        use_delayed_amax: bool,
        headrooms: tuple[float, ...] = _so_nv4q.DEFAULT_QKV_HEADROOMS,
    ) -> None:
        self.wo_weight = wo_weight
        self.amax_ring = amax_ring
        self.rotate_ring = bool(rotate_ring)
        self.use_rht = bool(use_rht)
        self.use_bwd_sr = bool(use_bwd_sr)
        self.use_delayed_amax = bool(use_delayed_amax)
        self.headrooms = headrooms

    def __call__(self, y_in: torch.Tensor) -> torch.Tensor:
        return _so_nv4q.nvfp4_linear_q1(
            y_in,
            self.wo_weight,
            amax_ring=self.amax_ring,
            rotate_ring=self.rotate_ring,
            use_rht=self.use_rht,
            use_bwd_sr=self.use_bwd_sr,
            use_delayed_amax=self.use_delayed_amax,
            headrooms=self.headrooms,
        )


def _validate_hyena_kern_t(kern_t: torch.Tensor, B: int, C: int) -> tuple[int, int, int, int]:
    """Validate `kern_t` shape `[Bk, C_k, KT]` with `Bk in (1, B)` and `C % C_k == 0`."""
    if kern_t.ndim != 3:
        raise ValueError(f"Expected 3D kern_t [Bk, C_k, KT], got shape {tuple(kern_t.shape)}")
    Bk, C_k, KT = int(kern_t.shape[0]), int(kern_t.shape[1]), int(kern_t.shape[2])
    if Bk not in (1, B):
        raise ValueError(
            f"kern_t batch dim Bk={Bk} incompatible with B={B}; expected (1 or {B}, C_k, KT), got {tuple(kern_t.shape)}"
        )
    if C_k <= 0 or (C % C_k != 0):
        raise ValueError(
            f"kern_t channel dim C_k={C_k} must divide C={C}; got kern_t shape {tuple(kern_t.shape)}"
        )
    if KT <= 0:
        raise ValueError(f"kern_t temporal length KT={KT} must be > 0; got shape {tuple(kern_t.shape)}")
    return Bk, C_k, KT, C // C_k


def _conv1d_t_strict_fwd(
    hf: torch.Tensor,  # [B, C, T, S]
    ktf: torch.Tensor,  # [Bk, C_k, KT]
    stf: torch.Tensor,  # [C]
    causal_temporal: bool,
) -> torch.Tensor:
    """Strictly indexed temporal 1D conv + shortcut (never multiplies masked-out 0 against out-of-range frames)."""
    B, C, T, _S = hf.shape
    Bk, C_k, KT, G = _validate_hyena_kern_t(ktf, B, C)
    crop_t = 0 if causal_temporal else (T - 1)
    k_bc = ktf if Bk == B else ktf.expand(B, C_k, KT)
    if G > 1:
        k_bc = k_bc.repeat_interleave(G, dim=1)
    h_tot = hf * stf.view(1, C, 1, 1)
    for lag in range(KT):
        ot_lo = max(0, lag - crop_t)
        ot_hi = min(T, T + lag - crop_t)
        if ot_lo >= ot_hi:
            continue
        it_lo = ot_lo + crop_t - lag
        it_hi = ot_hi + crop_t - lag
        h_tot[:, :, ot_lo:ot_hi, :] = h_tot[:, :, ot_lo:ot_hi, :] + (
            k_bc[:, :, lag].view(B, C, 1, 1) * hf[:, :, it_lo:it_hi, :]
        )
    return h_tot


def _conv1d_t_strict_bwd(
    hf: torch.Tensor,  # [B, C, T, S]
    dh_tot: torch.Tensor,  # [B, C, T, S]
    ktf: torch.Tensor,  # [Bk, C_k, KT]
    stf: torch.Tensor,  # [C]
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly indexed backward of `_conv1d_t_strict_fwd` (zero `0 * NaN` leakage across masked lags)."""
    B, C, T, _S = hf.shape
    Bk, C_k, KT, G = _validate_hyena_kern_t(ktf, B, C)
    crop_t = 0 if causal_temporal else (T - 1)
    k_bc = ktf if Bk == B else ktf.expand(B, C_k, KT)
    if G > 1:
        k_bc = k_bc.repeat_interleave(G, dim=1)
    dh = dh_tot * stf.view(1, C, 1, 1)
    dst = torch.where(dh_tot != 0.0, dh_tot * hf, torch.zeros_like(dh_tot)).sum(dim=(0, 2, 3))
    dkt = torch.zeros((Bk, C_k, KT), device=hf.device, dtype=hf.dtype)
    for lag in range(KT):
        ot_lo = max(0, lag - crop_t)
        ot_hi = min(T, T + lag - crop_t)
        if ot_lo >= ot_hi:
            continue
        it_lo = ot_lo + crop_t - lag
        it_hi = ot_hi + crop_t - lag
        dh_o = dh_tot[:, :, ot_lo:ot_hi, :]
        dh[:, :, it_lo:it_hi, :] = dh[:, :, it_lo:it_hi, :] + (
            k_bc[:, :, lag].view(B, C, 1, 1) * dh_o
        )
        dk_l = torch.where(dh_o != 0.0, dh_o * hf[:, :, it_lo:it_hi, :], torch.zeros_like(dh_o)).sum(dim=(2, 3))
        dk_g = dk_l.reshape(B, C_k, G).sum(dim=2)
        if Bk == 1:
            dk_g = dk_g.sum(dim=0, keepdim=True)
        dkt[:, :, lag] = dk_g
    return dh, dkt, dst


def _impl_seam2_nvfp4_quant_fwd(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    amax_ring: torch.Tensor,
    has_ring: bool,
    site_idx: int,
    headroom: float,
    eps: float,
    causal_temporal: bool,
    is_btchw: bool,
    use_rht: bool,
    use_sr_col: bool,
    need_row: bool,
    need_col: bool,
    save_y_pre: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Fused Seam-2 `conv1d_t + outer_gate + RMSNorm -> Q64 RHT Dual-Axis NVFP4` (`BTCHW` & `BHL`)."""
    q3 = _so_nvsubq._get_q3_shared()
    if is_btchw:
        B, T, C, H, W = h_hw.shape
    else:
        B, C, T, H, W = h_hw.shape
    Bk, C_k, KT, G = _validate_hyena_kern_t(kern_t, B, C)
    S = H * W
    N_per_b = T * S
    N_tot = B * N_per_b
    out_dtype = h_hw.dtype
    dev = h_hw.device

    # Reference fallback for CPU / non-Triton / unaligned C / `grid.y` overflow on old upstream `conv1d_t`
    c1d_fn = (
        (_so_nvsubq._nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel if is_btchw else _so_hnd._q3_conv1d_t_bhl_fwd_kernel)
        if _HAS_TRITON
        else None
    )
    if not (
        _HAS_TRITON
        and h_hw.is_cuda
        and T <= 32
        and C >= 64
        and (C % 64 == 0)
        and out_dtype in (torch.bfloat16, torch.float16, torch.float32)
        and _bc_grid(c1d_fn, 1, B * C) is not None
    ):
        h_bhl = h_hw.transpose(1, 2).contiguous() if is_btchw else h_hw.contiguous()
        work_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        hf = h_bhl.to(work_dtype)
        ktf = kern_t.to(work_dtype)
        stf = shortcut_t.to(work_dtype)
        vf = v_blh.to(work_dtype).reshape(B, T, H, W, C).movedim(-1, 1)  # [B, C, T, H, W]
        owf = out_norm_w.to(work_dtype)
        h_tot_ref = _conv1d_t_strict_fwd(hf.reshape(B, C, T, S), ktf, stf, causal_temporal).reshape(B, C, T, H, W)
        # Save exact pre-RMSNorm gate product directly (never divide by `out_norm_w`, safe for zero/negative weights!)
        y_pre_5d = torch.sigmoid(vf) * h_tot_ref
        rstd_5d = torch.rsqrt(y_pre_5d.pow(2).mean(dim=1, keepdim=True) + eps)
        y_cf = y_pre_5d * rstd_5d * owf.view(1, C, 1, 1, 1)
        y_blh = y_cf.movedim(1, -1).contiguous().to(dtype=out_dtype)
        rstd_out = rstd_5d.squeeze(1).reshape(B, T, S).to(torch.float32).contiguous()
        y_2d = y_blh.reshape(N_tot, C)
        empty_s = _empty_sentinel(dev, y_2d.dtype)
        s_idx_fb = int(site_idx)
        can_ring_fb = bool(has_ring and amax_ring.numel() >= (s_idx_fb + 1) * 6)
        if can_ring_fb:
            q_row, s_row, q_col, s_col, s_glob = _so_nv4q._exec_nvfp4_single_load_delayed(
                y_2d,
                empty_s,
                amax_ring,
                s_idx_fb,
                float(headroom),
                bool(use_rht),
                False,
                True,
                0,
                bool(need_row),
                bool(need_col),
                False,
                use_sr_col=bool(use_sr_col),
            )
        else:
            q_row, s_row, q_col, s_col, s_glob = _so_nv4q._exec_nvfp4_single_load_dual_auto_sr(
                y_2d,
                empty_s,
                bool(use_rht),
                False,
                bool(need_row),
                bool(need_col),
                use_sr_col=bool(use_sr_col),
            )
        y_pre_ref = y_pre_5d.movedim(1, -1).contiguous().to(dtype=out_dtype).reshape(N_tot, C)
        y_pre_out = y_pre_ref if save_y_pre else torch.empty((0,), device=dev, dtype=out_dtype)
        return y_pre_out, rstd_out, q_row, s_row, q_col, s_col, s_glob

    crop_t = 0 if causal_temporal else (T - 1)
    T_PAD = 16 if T <= 16 else 32
    film_batched = (Bk == B) and (B > 1)
    prec = q3["dot_prec"](out_dtype)

    hc = h_hw.contiguous()
    ktc = kern_t.contiguous()
    stc = shortcut_t.contiguous()
    vc = v_blh.contiguous()
    owc = out_norm_w.contiguous()

    # Stage 1: Temporal 1D-T conv -> transient `h_tot [B, C, T, S]`
    h_tot = torch.empty((B, C, T, S), device=dev, dtype=out_dtype)
    if is_btchw and (not causal_temporal):
        bs_cap = 64 if T_PAD > 16 else 128
        BS_CT = bs_cap if S >= bs_cap else max(16, triton.next_power_of_2(max(S, 1)))
        nw_c1df = 4 if T_PAD > 16 else 2
        _so_nvsubq._nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel[_bc_grid(c1d_fn, triton.cdiv(S, BS_CT), B * C)](
            hc.view(B, T, C, S),
            ktc,
            stc,
            h_tot,
            C,
            C_k,
            S,
            T=T,
            KT=KT,
            CROP_T=crop_t,
            T_PAD=T_PAD,
            GROUP_SIZE=G,
            FILM_BATCHED=film_batched,
            BLOCK_S=BS_CT,
            PREC=prec,
            num_warps=nw_c1df,
        )
    else:
        BS_CT = 128 if S >= 128 else max(16, triton.next_power_of_2(max(S, 1)))
        _so_hnd._q3_conv1d_t_bhl_fwd_kernel[_bc_grid(_so_hnd._q3_conv1d_t_bhl_fwd_kernel, triton.cdiv(S, BS_CT), B * C)](
            hc.view(B, T, C, S) if is_btchw else hc.view(B, C, T, S),
            ktc,
            stc,
            h_tot,
            C,
            C_k,
            S,
            T=T,
            KT=KT,
            CROP_T=crop_t,
            T_PAD=T_PAD,
            GROUP_SIZE=G,
            FILM_BATCHED=film_batched,
            BLOCK_S=BS_CT,
            PREC=prec,
            IS_BTCS=bool(is_btchw),
            num_warps=2,
        )

    # Stage 2: 1-pass `outer_gate` (`sigmoid(v) * h_tot` + BHL->BLH + partial mean-square) -> `y_pre [N_tot, C]`
    y_pre = torch.empty((N_tot, C), device=dev, dtype=out_dtype)
    BN_O, BC_O = 32, 64
    n_n = triton.cdiv(N_per_b, BN_O)
    n_c = triton.cdiv(C, BC_O)
    nc_pad = max(16, triton.next_power_of_2(n_c))
    ms_part = torch.empty((N_tot, n_c), device=dev, dtype=torch.float32)

    q3["outer_gate_fwd"][(n_n, n_c, B)](
        h_tot.view(B, C, N_per_b),
        vc.view(B, N_per_b, C),
        y_pre.view(B, N_per_b, C),
        ms_part,
        C,
        N_per_b,
        n_c,
        BLOCK_N=BN_O,
        BLOCK_C=BC_O,
        num_warps=2,
    )
    del h_tot

    # Stage 3: Single-load `128x128` `RMSNorm` + `Q64` RHT Dual-Axis `NVFP4` quant (ZERO `y_blh` HBM!)
    R = N_tot
    R_pad = _so_nv4q._pad_up(R, 64) if need_col else _so_nv4q._pad_up(R, 16)
    num_r_tiles = _so_nv4q._ceil_div(R_pad, 128)
    num_c_tiles = _so_nv4q._ceil_div(C, 128)
    num_c_atoms = _so_nv4q._ceil_div(C, 64)
    num_r_atoms = R_pad // 64 if need_col else 1

    rstd_out = torch.empty((B, T, S), device=dev, dtype=torch.float32)
    s_global = torch.empty((1,), device=dev, dtype=torch.float32)
    q_row_u8 = (
        torch.empty((R_pad, C // 2), device=dev, dtype=torch.uint8)
        if need_row
        else _empty_sentinel(dev, torch.uint8)
    )
    s_row_u8 = (
        torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.uint8)
        if need_row
        else _empty_sentinel(dev, torch.uint8)
    )
    q_col_u8 = (
        torch.empty((C, R_pad // 2), device=dev, dtype=torch.uint8)
        if need_col
        else _empty_sentinel(dev, torch.uint8)
    )
    s_col_u8 = (
        torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.uint8)
        if need_col
        else _empty_sentinel(dev, torch.uint8)
    )
    q64_mat = _so_nv4m.get_rht64_block_diag_bf16(dev) if use_rht else y_pre
    use_ptx = _so_nv4m._is_blackwell_cuda(dev)
    round_y_bf16 = bool(out_dtype == torch.bfloat16)

    q_row_u16 = q_row_u8.view(torch.uint16) if need_row else q_col_u8.view(torch.uint16)
    s_row_u32 = s_row_u8.view(-1).view(torch.uint32) if need_row else s_col_u8.view(-1).view(torch.uint32)
    q_col_u16 = q_col_u8.view(torch.uint16) if need_col else q_row_u16
    s_col_u32 = s_col_u8.view(-1).view(torch.uint32) if need_col else s_row_u32

    s_idx = int(site_idx)
    can_ring = bool(has_ring and amax_ring.numel() >= (s_idx + 1) * 6)
    suppress_ring_update = False
    sr_seed_override: torch.Tensor | None = None
    amax_override: torch.Tensor | None = None
    gpu_sr_on = bool(use_sr_col)
    if can_ring and (not torch.compiler.is_compiling()):
        recomputing = _so_nv4m._is_checkpoint_recomputing()
        ckpt_pass1 = _so_nv4m._is_checkpoint_first_pass()
        replay = _so_nv4m._ckpt_pop("seam2") if recomputing else None
        if replay is not None:
            use_exact_path, eff_seed, sr_seed_override, amax_override = replay
            suppress_ring_update = True
        else:
            eff_seed = _so_nv4m._next_sr_seed() if use_sr_col else 0
            seeded = _so_nv4m._is_ring_site_seeded(amax_ring, s_idx)
            use_exact_path = not seeded
            suppress_ring_update = bool(recomputing)
            if ckpt_pass1:
                gpu_snap = _so_nv4m._get_gpu_sr_seed_buf(dev).clone() if gpu_sr_on else None
                amax_snap = amax_ring[s_idx, 4:5].clone() if (not use_exact_path) else None
                _so_nv4m._ckpt_record("seam2", (use_exact_path, eff_seed, gpu_snap, amax_snap))
    elif can_ring:
        eff_seed = 0
        use_exact_path = False
    else:
        recomputing = _so_nv4m._is_checkpoint_recomputing()
        ckpt_pass1 = _so_nv4m._is_checkpoint_first_pass()
        replay = _so_nv4m._ckpt_pop("seam2_exact") if (recomputing and not torch.compiler.is_compiling()) else None
        if replay is not None:
            eff_seed, sr_seed_override = replay
        else:
            eff_seed = _so_nv4m._next_sr_seed() if (use_sr_col and not torch.compiler.is_compiling()) else 0
            if ckpt_pass1 and (not torch.compiler.is_compiling()):
                gpu_snap = _so_nv4m._get_gpu_sr_seed_buf(dev).clone() if gpu_sr_on else None
                _so_nv4m._ckpt_record("seam2_exact", (eff_seed, gpu_snap))
        use_exact_path = True

    eff_seed_i = (int(eff_seed) & 0x7FFFFFFF) if use_sr_col else 0

    if not use_exact_path:
        a_in = amax_override if amax_override is not None else amax_ring[s_idx, 4:5]
        a_next = amax_ring[s_idx, 5:6]
        if gpu_sr_on:
            sr_seed_buf = sr_seed_override if sr_seed_override is not None else _so_nv4m._get_gpu_sr_seed_buf(dev)
        else:
            sr_seed_buf = a_in
        sl_args = (
            y_pre,
            ms_part,
            rstd_out.view(R),
            owc,
            q64_mat,
            a_in,
            a_next,
            s_global,
            q_row_u16,
            s_row_u32,
            q_col_u16,
            s_col_u32,
            sr_seed_buf,
            R,
            R_pad,
            C,
            n_c,
            num_c_atoms,
            num_r_atoms,
            eff_seed_i,
            float(headroom) / _so_nv4m.NVFP4_MAX_PRODUCT,
        )
        sl_kw = {
            "NC_PAD": nc_pad,
            "eps": float(eps),
            "COMPUTE_RSTD": True,
            "ROUND_Y_BF16": round_y_bf16,
            "USE_RHT": bool(use_rht),
            "USE_SR": False,
            "USE_PTX": use_ptx,
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "TRACK_NEXT_AMAX": not suppress_ring_update,
            "IS_DELAYED": True,
            "SR_COL": bool(use_sr_col),
            "USE_GPU_SEED": gpu_sr_on,
            "num_warps": _g1_s2_num_warps(need_row, need_col, use_rht),
        }
        key = (
            "g1_s2_rms_nvfp4_d",
            dev.index,
            out_dtype,
            nc_pad,
            round_y_bf16,
            bool(use_rht),
            use_ptx,
            bool(need_row),
            bool(need_col),
            not suppress_ring_update,
            bool(use_sr_col),
            gpu_sr_on,
        )
        if (
            R >= 16
            and (R % 16 == 0)
            and (R_pad % 16 == 0)
            and (C % 16 == 0)
            and (n_c % 16 == 0)
            and num_c_atoms > 1
            and num_r_atoms > 1
            and amax_ring.is_contiguous()
            and ((y_pre.data_ptr() | ms_part.data_ptr() | amax_ring.data_ptr() | a_in.data_ptr() | sr_seed_buf.data_ptr()) & 15) == 0
        ):
            _fast_launch(
                _g1_rms_scale_nvfp4_rht_128x128_kernel,
                (*key, (s_idx & 1), num_c_atoms % 16 == 0, num_r_atoms % 16 == 0, _so_nv4q._int_spec_tag(eff_seed_i), amax_override is None),
                key,
                (num_r_tiles, num_c_tiles),
                sl_args,
                sl_kw,
                dev,
            )
        else:
            with torch.cuda.device(dev):
                ck = _g1_rms_scale_nvfp4_rht_128x128_kernel[(num_r_tiles, num_c_tiles)](*sl_args, **sl_kw)
            _g1_record_kernel(key, ck)
    else:
        # Cold Step-0 / exact mode: compute `rstd_out` + exact post-RMSNorm `amax` from `(y_pre, ms_part)`, then quantize
        amax_i32 = torch.zeros((1,), device=dev, dtype=torch.int32)
        BC_AM = 128 if C >= 128 else 64
        with torch.cuda.device(dev):
            ck_am = _g1_rms_amax_from_ypre_kernel[(triton.cdiv(R, 16),)](
                y_pre,
                ms_part,
                owc,
                rstd_out.view(R),
                amax_i32,
                R,
                C,
                n_c,
                NC_PAD=nc_pad,
                eps=float(eps),
                BLOCK_N=16,
                BLOCK_C=BC_AM,
                ROUND_Y_BF16=round_y_bf16,
                num_warps=2,
            )
        _g1_record_kernel(("g1_s2_rms_amax", dev.index, out_dtype, nc_pad), ck_am)

        capturing_wr = bool(dev.type == "cuda" and torch.cuda.is_current_stream_capturing())
        track_next = bool(can_ring and (not suppress_ring_update))
        init_history = bool(track_next and (not capturing_wr))
        if init_history:
            amax_ring[s_idx, 5:6].zero_()
        next_ptr = amax_ring[s_idx, 5:6] if track_next else amax_i32
        if gpu_sr_on:
            sr_seed_buf = sr_seed_override if sr_seed_override is not None else _so_nv4m._get_gpu_sr_seed_buf(dev)
        else:
            sr_seed_buf = amax_i32
        # Proven tight L_inf norm bound for normalized 16x16 Hadamard Q16 is 4.0 (not 2.5): prevents E4M3 scale clipping.
        scale_mult = (4.0 if use_rht else 1.0) / _so_nv4m.NVFP4_MAX_PRODUCT
        sl_kw_ex = {
            "NC_PAD": nc_pad,
            "eps": float(eps),
            "COMPUTE_RSTD": False,
            "ROUND_Y_BF16": round_y_bf16,
            "USE_RHT": bool(use_rht),
            "USE_SR": False,
            "USE_PTX": use_ptx,
            "NEED_ROW": bool(need_row),
            "NEED_COL": bool(need_col),
            "TRACK_NEXT_AMAX": track_next,
            "IS_DELAYED": False,
            "SR_COL": bool(use_sr_col),
            "USE_GPU_SEED": gpu_sr_on,
            "num_warps": _g1_s2_num_warps(need_row, need_col, use_rht),
        }
        with torch.cuda.device(dev):
            ck_ex = _g1_rms_scale_nvfp4_rht_128x128_kernel[(num_r_tiles, num_c_tiles)](
                y_pre,
                ms_part,
                rstd_out.view(R),
                owc,
                q64_mat,
                amax_i32,
                next_ptr,
                s_global,
                q_row_u16,
                s_row_u32,
                q_col_u16,
                s_col_u32,
                sr_seed_buf,
                R,
                R_pad,
                C,
                n_c,
                num_c_atoms,
                num_r_atoms,
                eff_seed_i,
                scale_mult,
                **sl_kw_ex,
            )
        _g1_record_kernel(("g1_s2_rms_nvfp4_ex", dev.index, out_dtype, nc_pad, bool(use_rht)), ck_ex)
        if init_history:
            amax_ring[s_idx, :5].copy_(amax_ring[s_idx, 5:6].expand(5))
            amax_ring[s_idx, 5:6].zero_()
            if not torch.compiler.is_compiling():
                _so_nv4m._mark_ring_site_seeded(amax_ring, s_idx)

    del ms_part
    y_pre_out = y_pre if save_y_pre else torch.empty((0,), device=dev, dtype=out_dtype)
    if not save_y_pre:
        del y_pre

    return (
        y_pre_out,
        rstd_out,
        q_row_u8.view(torch.float4_e2m1fn_x2) if need_row else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        s_row_u8.view(torch.float8_e4m3fn) if need_row else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        q_col_u8.view(torch.float4_e2m1fn_x2) if need_col else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2),
        s_col_u8.view(torch.float8_e4m3fn) if need_col else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        s_global,
    )


def _impl_seam2_ypre_bwd(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    y_pre: torch.Tensor,
    rstd_out: torch.Tensor,
    dy_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
    is_btchw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-`conv1d_t`-recompute Seam-2 backward reading saved `y_pre` directly (`BTCHW` & `BHL`)."""
    q3 = _so_nvsubq._get_q3_shared()
    if is_btchw:
        B, T, C, H, W = h_hw.shape
    else:
        B, C, T, H, W = h_hw.shape
    Bk, C_k, KT, G = _validate_hyena_kern_t(kern_t, B, C)

    c1d_fn = (
        (_so_nvsubq._nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel if is_btchw else _so_hnd._q3_conv1d_t_bhl_fwd_kernel)
        if _HAS_TRITON
        else None
    )
    if not (
        _HAS_TRITON
        and h_hw.is_cuda
        and T <= 32
        and C >= 64
        and (C % 64 == 0)
        and h_hw.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and _bc_grid(c1d_fn, 1, B * C) is not None
    ):
        # Explicit tensor backward (zero nested autograd.grad -> safe inside `seam2_ypre_bwd_v1` custom op,
        # torch.compile, CUDA Graph, CPU, and FP64; supports BOTH 3D [B, L, C] and 5D [B, T, H, W, C] `v_blh`).
        dev_fb = h_hw.device
        S_fb = H * W
        work_dtype = torch.float64 if h_hw.dtype == torch.float64 else torch.float32
        h_bhl = h_hw.transpose(1, 2).contiguous() if is_btchw else h_hw.contiguous()
        hf = h_bhl.to(work_dtype).reshape(B, C, T, S_fb)
        ktf = kern_t.to(work_dtype)
        stf = shortcut_t.to(work_dtype)
        owf = out_norm_w.to(work_dtype)
        v_shape = v_blh.shape
        vf = v_blh.to(work_dtype).reshape(B, T, S_fb, C).movedim(-1, 1)    # [B, C, T, S]
        dyf = dy_blh.to(work_dtype).reshape(B, T, S_fb, C).movedim(-1, 1)  # [B, C, T, S]

        h_tot = _conv1d_t_strict_fwd(hf, ktf, stf, causal_temporal)          # [B, C, T, S]
        sig_v = torch.sigmoid(vf)
        yp = sig_v * h_tot
        rstd = torch.rsqrt(yp.pow(2).mean(dim=1, keepdim=True) + float(eps))
        y_norm = yp * rstd

        dow = torch.where(dyf != 0.0, dyf * y_norm, torch.zeros_like(dyf)).sum(dim=(0, 2, 3)).to(out_norm_w.dtype)
        dy_norm = dyf * owf.view(1, C, 1, 1)
        tok_has_dy = (dy_norm != 0.0).any(dim=1, keepdim=True)
        c_rms = torch.where(dy_norm != 0.0, dy_norm * y_norm, torch.zeros_like(dy_norm)).mean(dim=1, keepdim=True)
        dy_pre = torch.where(tok_has_dy, rstd * (dy_norm - y_norm * c_rms), torch.zeros_like(dy_norm))

        dv_cf = torch.where(dy_pre != 0.0, dy_pre * h_tot * sig_v * (1.0 - sig_v), torch.zeros_like(dy_pre))
        dv = dv_cf.movedim(1, -1).contiguous().reshape(v_shape).to(v_blh.dtype)

        dh_tot = torch.where(dy_pre != 0.0, dy_pre * sig_v, torch.zeros_like(dy_pre))
        dh_bcts, dkt_f, dst_f = _conv1d_t_strict_bwd(hf, dh_tot, ktf, stf, causal_temporal)
        dh_bhl = dh_bcts.reshape(B, C, T, H, W).to(h_hw.dtype)
        dst = dst_f.to(shortcut_t.dtype)
        dkt = dkt_f.to(kern_t.dtype)
        return (dh_bhl.transpose(1, 2).contiguous() if is_btchw else dh_bhl), dkt, dst, dv, dow

    S = H * W
    N_per_b = T * S
    N_tot = B * N_per_b
    out_dtype = h_hw.dtype
    dev = h_hw.device
    crop_t = 0 if causal_temporal else (T - 1)
    T_PAD = 16 if T <= 16 else 32
    film_batched = (Bk == B) and (B > 1)
    prec = q3["dot_prec"](out_dtype)
    is_lowp = out_dtype in (torch.bfloat16, torch.float16)

    hc = h_hw.contiguous()
    ktc = kern_t.contiguous()
    stc = shortcut_t.contiguous()
    vc = v_blh.contiguous()
    owc = out_norm_w.contiguous()
    ypc = y_pre.contiguous()
    rsc = rstd_out.contiguous()
    dyc = dy_blh.contiguous()

    # Step 1: exact `crms` directly from saved `y_pre` (0 `y_blh` saved!)
    crms = torch.empty((N_tot,), device=dev, dtype=torch.float32)
    BC_CR = (128 if C >= 128 else 64) if is_lowp else 64
    round_y_bf16 = bool(out_dtype == torch.bfloat16)
    key_cr = ("g1_s2_crms_ypre", dev.index, out_dtype, BC_CR, round_y_bf16)
    if (N_tot % 16 == 0) and (C % 16 == 0) and ((ypc.data_ptr() | dyc.data_ptr()) & 15) == 0:
        _fast_launch(
            _g1_crms_from_ypre_kernel,
            key_cr,
            key_cr,
            (triton.cdiv(N_tot, 16),),
            (ypc.view(N_tot, C), dyc.view(N_tot, C), owc, rsc.view(N_tot), crms, N_tot, C),
            {"BLOCK_N": 16, "BLOCK_C": BC_CR, "ROUND_Y_BF16": round_y_bf16, "num_warps": 2},
            dev,
        )
    else:
        with torch.cuda.device(dev):
            ck_cr = _g1_crms_from_ypre_kernel[(triton.cdiv(N_tot, 16),)](
                ypc.view(N_tot, C),
                dyc.view(N_tot, C),
                owc,
                rsc.view(N_tot),
                crms,
                N_tot,
                C,
                BLOCK_N=16,
                BLOCK_C=BC_CR,
                ROUND_Y_BF16=round_y_bf16,
                num_warps=2,
            )
        _g1_record_kernel(key_cr, ck_cr)

    # Step 2 (`conv1d_t` recompute) is COMPLETELY ELIMINATED — Step 3 reads coalesced `y_pre` directly!
    dh_tot = torch.empty((B, C, T, S), device=dev, dtype=out_dtype)
    dv_blh = torch.empty_like(vc)
    BN_O, BC_O = 32, 64
    n_n = triton.cdiv(N_per_b, BN_O)
    n_c = triton.cdiv(C, BC_O)
    dow_part = torch.empty((B * n_n, C), device=dev, dtype=torch.float32)
    key_og = ("g1_s2_og_ypre_bwd", dev.index, out_dtype)
    _fast_launch(
        _g1_outer_gate_from_ypre_bwd_kernel,
        key_og,
        key_og,
        (B * n_n, n_c),
        (
            ypc.view(B, N_per_b, C),
            vc.view(B, N_per_b, C),
            owc,
            dyc.view(B, N_per_b, C),
            rsc.view(B, N_per_b),
            crms.view(B, N_per_b),
            dh_tot.view(B, C, N_per_b),
            dv_blh.view(B, N_per_b, C),
            dow_part,
            C,
            N_per_b,
            n_n,
        ),
        {"BLOCK_N": BN_O, "BLOCK_C": BC_O, "num_warps": 4},
        dev,
    )
    del crms

    # Step 4: single-split `conv1d_t` bwd -> `(dh_hw, dM)`
    dh_hw = torch.empty_like(hc)
    dM = torch.empty((B * C, T, T), device=dev, dtype=torch.float32)
    if is_btchw and (not causal_temporal):
        bs_cap = 64 if T_PAD > 16 else 128
        BS_CT = bs_cap if S >= bs_cap else max(16, triton.next_power_of_2(max(S, 1)))
        BS_CT_BWD = BS_CT if is_lowp else min(BS_CT, 32 if T_PAD > 16 else 64)
        nw_c1db = 2 if (is_lowp and T_PAD <= 16) else 4
        _so_nvsubq._nvsubq_conv1d_t_btcs_bwd_nosp_kernel[(B * C,)](
            hc.view(B, T, C, S),
            dh_tot,
            ktc,
            stc,
            dh_hw.view(B, T, C, S),
            dM,
            C,
            C_k,
            S,
            T=T,
            KT=KT,
            CROP_T=crop_t,
            T_PAD=T_PAD,
            GROUP_SIZE=G,
            FILM_BATCHED=film_batched,
            BLOCK_S=BS_CT_BWD,
            PREC=prec,
            num_warps=nw_c1db,
        )
    else:
        BS_CT = 128 if S >= 128 else max(16, triton.next_power_of_2(max(S, 1)))
        BS_CT_BWD = BS_CT if is_lowp else min(BS_CT, 64)
        nw_c1db = 2 if is_lowp else 4
        _so_hnd._q3_conv1d_t_bhl_bwd_nosp_kernel[(B * C,)](
            hc.view(B, T, C, S) if is_btchw else hc.view(B, C, T, S),
            dh_tot,
            ktc,
            stc,
            dh_hw.view(B, T, C, S) if is_btchw else dh_hw.view(B, C, T, S),
            dM,
            C,
            C_k,
            S,
            T=T,
            KT=KT,
            CROP_T=crop_t,
            T_PAD=T_PAD,
            GROUP_SIZE=G,
            FILM_BATCHED=film_batched,
            BLOCK_S=BS_CT_BWD,
            PREC=prec,
            IS_BTCS=bool(is_btchw),
            num_warps=nw_c1db,
        )
    del dh_tot

    dst = torch.empty_like(stc)
    q3["dM_to_dst"][(triton.cdiv(C, 64),)](dM, dst, B, C, T=T, BLOCK_C=64, num_warps=2)

    dkt = torch.empty_like(ktc)
    g_pad = max(16, triton.next_power_of_2(G))
    q3["dM_to_dkt"][(KT, C_k, Bk)](
        dM,
        dkt,
        B,
        C,
        C_k,
        T=T,
        KT=KT,
        CROP_T=crop_t,
        GROUP_SIZE=G,
        G_PAD=g_pad,
        FILM_BATCHED=film_batched,
        num_warps=2,
    )
    del dM

    dow = dow_part.sum(dim=0).to(dtype=out_norm_w.dtype)
    return dh_hw, dkt, dst, dv_blh, dow


@torch.library.custom_op("walnut_g1::seam2_nvfp4_quant_v1", mutates_args=("amax_ring",))
def _g1_seam2_nvfp4_quant_op(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    amax_ring: torch.Tensor,
    has_ring: bool,
    site_idx: int,
    headroom: float,
    eps: float,
    causal_temporal: bool,
    is_btchw: bool,
    use_rht: bool,
    use_sr_col: bool,
    need_row: bool,
    need_col: bool,
    save_y_pre: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return _impl_seam2_nvfp4_quant_fwd(
        h_hw,
        kern_t,
        shortcut_t,
        v_blh,
        out_norm_w,
        amax_ring,
        has_ring,
        site_idx,
        headroom,
        eps,
        causal_temporal,
        is_btchw,
        use_rht,
        use_sr_col,
        need_row,
        need_col,
        save_y_pre,
    )


@_g1_seam2_nvfp4_quant_op.register_fake
def _(
    h_hw,
    kern_t,
    shortcut_t,
    v_blh,
    out_norm_w,
    amax_ring,
    has_ring,
    site_idx,
    headroom,
    eps,
    causal_temporal,
    is_btchw,
    use_rht,
    use_sr_col,
    need_row,
    need_col,
    save_y_pre,
):
    if is_btchw:
        B, T, C, H, W = h_hw.shape
    else:
        B, C, T, H, W = h_hw.shape
    R = B * T * H * W
    R_pad = ((R + 63) // 64) * 64 if need_col else ((R + 15) // 16) * 16
    num_r_tiles = (R_pad + 127) // 128
    num_c_tiles = (C + 127) // 128
    num_c_atoms = (C + 63) // 64
    num_r_atoms = R_pad // 64 if need_col else 1
    dt = _resolve_compute_dtype(h_hw)
    dev = h_hw.device
    y_pre = torch.empty((R, C), device=dev, dtype=dt) if save_y_pre else torch.empty((0,), device=dev, dtype=dt)
    rstd = torch.empty((B, T, H * W), device=dev, dtype=torch.float32)
    q_row = (
        torch.empty((R_pad, C // 2), device=dev, dtype=torch.float4_e2m1fn_x2)
        if need_row
        else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
    )
    s_row = (
        torch.empty((num_r_tiles * 128, num_c_atoms * 4), device=dev, dtype=torch.float8_e4m3fn)
        if need_row
        else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
    )
    q_col = (
        torch.empty((C, R_pad // 2), device=dev, dtype=torch.float4_e2m1fn_x2)
        if need_col
        else torch.empty((0,), device=dev, dtype=torch.float4_e2m1fn_x2)
    )
    s_col = (
        torch.empty((num_c_tiles * 128, num_r_atoms * 4), device=dev, dtype=torch.float8_e4m3fn)
        if need_col
        else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
    )
    s_glob = torch.empty((1,), device=dev, dtype=torch.float32)
    return y_pre, rstd, q_row, s_row, q_col, s_col, s_glob


@torch.library.custom_op("walnut_g1::seam2_ypre_bwd_v1", mutates_args=())
def _g1_seam2_ypre_bwd_op(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    y_pre: torch.Tensor,
    rstd_out: torch.Tensor,
    dy_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
    is_btchw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl_seam2_ypre_bwd(
        h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_pre, rstd_out, dy_blh, eps, causal_temporal, is_btchw
    )


@_g1_seam2_ypre_bwd_op.register_fake
def _(h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_pre, rstd_out, dy_blh, eps, causal_temporal, is_btchw):
    return (
        torch.empty(h_hw.shape, device=h_hw.device, dtype=h_hw.dtype),
        torch.empty(kern_t.shape, device=kern_t.device, dtype=kern_t.dtype),
        torch.empty(shortcut_t.shape, device=shortcut_t.device, dtype=shortcut_t.dtype),
        torch.empty(v_blh.shape, device=v_blh.device, dtype=v_blh.dtype),
        torch.empty(out_norm_w.shape, device=out_norm_w.device, dtype=out_norm_w.dtype),
    )


def _g1_seam2_nvfp4_quant_ac(
    h_hw, kern_t, shortcut_t, v_blh, out_norm_w, amax_ring, has_ring, site_idx, headroom,
    eps, causal_temporal, is_btchw, use_rht, use_sr_col, need_row, need_col, save_y_pre,
):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _g1_seam2_nvfp4_quant_op(
            _cast_cuda_ac(h_hw, dt),
            _cast_cuda_ac(kern_t, dt),
            shortcut_t,
            _cast_cuda_ac(v_blh, dt),
            out_norm_w,
            amax_ring,
            has_ring,
            site_idx,
            headroom,
            eps,
            causal_temporal,
            is_btchw,
            use_rht,
            use_sr_col,
            need_row,
            need_col,
            save_y_pre,
        )


def _g1_seam2_ypre_bwd_ac(
    h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_pre, rstd_out, dy_blh, eps, causal_temporal, is_btchw
):
    with torch.amp.autocast("cuda", enabled=False):
        return _g1_seam2_ypre_bwd_op(
            h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_pre, rstd_out, dy_blh, eps, causal_temporal, is_btchw
        )


_WALNUT_G1_AUTOCAST_LIB.impl("seam2_nvfp4_quant_v1", _g1_seam2_nvfp4_quant_ac, "AutocastCUDA")

# Prevent AOTAutograd/Inductor CSE from merging independent Seam-2 stateful ring/SR quantizer calls!
_g1_seam2_nvfp4_quant_op.register_effect(torch.library.EffectType.ORDERED)
_WALNUT_G1_AUTOCAST_LIB.impl("seam2_ypre_bwd_v1", _g1_seam2_ypre_bwd_ac, "AutocastCUDA")


def _exec_seam2_nvfp4_quant(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    amax_ring: torch.Tensor | None,
    site_idx: int,
    headroom: float,
    eps: float,
    causal_temporal: bool,
    is_btchw: bool,
    use_rht: bool,
    use_sr_col: bool,
    need_row: bool,
    need_col: bool,
    save_y_pre: bool,
):
    has_ring = amax_ring is not None
    ring_arg = amax_ring if has_ring else torch.empty((0,), device=h_hw.device, dtype=torch.int32)
    if _use_eager_fastpath(h_hw) and (not has_ring or _use_eager_fastpath(ring_arg)):
        return _impl_seam2_nvfp4_quant_fwd(
            h_hw,
            kern_t,
            shortcut_t,
            v_blh,
            out_norm_w,
            ring_arg,
            has_ring,
            site_idx,
            headroom,
            eps,
            causal_temporal,
            is_btchw,
            use_rht,
            use_sr_col,
            need_row,
            need_col,
            save_y_pre,
        )
    return _g1_seam2_nvfp4_quant_op(
        h_hw,
        kern_t,
        shortcut_t,
        v_blh,
        out_norm_w,
        ring_arg,
        has_ring,
        site_idx,
        headroom,
        eps,
        causal_temporal,
        is_btchw,
        use_rht,
        use_sr_col,
        need_row,
        need_col,
        save_y_pre,
    )


def _exec_seam2_ypre_bwd(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    y_pre: torch.Tensor,
    rstd_out: torch.Tensor,
    dy_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
    is_btchw: bool,
):
    if _use_eager_fastpath(h_hw):
        return _impl_seam2_ypre_bwd(
            h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_pre, rstd_out, dy_blh, eps, causal_temporal, is_btchw
        )
    return _g1_seam2_ypre_bwd_op(
        h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_pre, rstd_out, dy_blh, eps, causal_temporal, is_btchw
    )


class _G1HyenaSeam2NVFP4WoFn(torch.autograd.Function):
    """Fused Seam-2 `conv1d_t + outer_gate + RMSNorm -> Q64 RHT Dual-Axis NVFP4 wo` (`BTCHW` & `BHL`)."""

    @staticmethod
    def forward(
        ctx: Any,
        h_hw: torch.Tensor,
        kern_t: torch.Tensor,
        shortcut_t: torch.Tensor,
        v_blh: torch.Tensor,
        out_norm_w: torch.Tensor,
        wo: torch.Tensor,
        amax_ring: torch.Tensor | None,
        rotate_ring: bool,
        use_rht: bool,
        use_bwd_sr: bool,
        use_delayed_amax: bool,
        headrooms: tuple[float, ...],
        eps: float,
        causal_temporal: bool,
        is_btchw: bool,
        need_in_grads: bool,
        need_dw: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        if is_btchw:
            B, T, C, H, W = h_hw.shape
        else:
            B, C, T, H, W = h_hw.shape
        M = B * T * H * W
        need_bwd = bool(need_in_grads or need_dw)
        empty = _empty_sentinel(h_hw.device, h_hw.dtype)
        # Never mutate `amax_ring` during `torch.no_grad()` / eval (`need_bwd=False`)
        delayed = bool(use_delayed_amax and amax_ring is not None and need_bwd)
        sr_col = _so_nv4m._fwd_col_sr(use_bwd_sr)

        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                if rotate_ring:
                    _so_nv4q._exec_rotate_amax_ring(amax_ring, need_bwd)
                elif sr_col and h_hw.is_cuda and (not _so_nv4m._is_checkpoint_recomputing()):
                    _so_nv4m._advance_gpu_sr_seed(h_hw.device)
                y_pre, rstd_out, a_r, sa_r, a_c, sa_c, sa_g = _exec_seam2_nvfp4_quant(
                    h_hw,
                    kern_t,
                    shortcut_t,
                    v_blh,
                    out_norm_w,
                    amax_ring,
                    _so_nv4q.QKV_SITE_O_IN,
                    float(headrooms[_so_nv4q.QKV_SITE_O_IN]),
                    float(eps),
                    bool(causal_temporal),
                    bool(is_btchw),
                    bool(use_rht),
                    sr_col,
                    True,
                    bool(need_dw),
                    bool(need_in_grads),
                )
                w_r, sw_r, w_c, sw_c, sw_g = _so_nv4q._exec_nvfp4_single_load_delayed(
                    wo,
                    empty,
                    amax_ring,
                    _so_nv4q.QKV_SITE_WO,
                    float(headrooms[_so_nv4q.QKV_SITE_WO]),
                    bool(use_rht),
                    False,
                    True,
                    0,
                    True,
                    bool(need_in_grads),
                    False,
                    use_sr_col=sr_col,
                    is_weight=True,
                )
            else:
                if sr_col and h_hw.is_cuda and (not _so_nv4m._is_checkpoint_recomputing()):
                    _so_nv4m._advance_gpu_sr_seed(h_hw.device)
                y_pre, rstd_out, a_r, sa_r, a_c, sa_c, sa_g = _exec_seam2_nvfp4_quant(
                    h_hw,
                    kern_t,
                    shortcut_t,
                    v_blh,
                    out_norm_w,
                    None,
                    _so_nv4q.QKV_SITE_O_IN,
                    float(headrooms[_so_nv4q.QKV_SITE_O_IN]),
                    float(eps),
                    bool(causal_temporal),
                    bool(is_btchw),
                    bool(use_rht),
                    sr_col,
                    True,
                    bool(need_dw),
                    bool(need_in_grads),
                )
                w_r, sw_r, w_c, sw_c, sw_g = _so_nv4q._exec_nvfp4_single_load_dual_auto_sr(
                    wo,
                    empty,
                    bool(use_rht),
                    False,
                    True,
                    bool(need_in_grads),
                    use_sr_col=sr_col,
                    is_weight=True,
                )

            out_2d = _so_nv4q._nvfp4_scaled_mm_fast(a_r, sa_r, sa_g, w_r.t(), sw_r, sw_g)
            del a_r, sa_r, w_r, sw_r
            if out_2d.shape[0] != M:
                out_2d = out_2d.narrow(0, 0, M)
            if out_2d.shape[1] != wo.shape[0]:
                out_2d = out_2d.narrow(1, 0, wo.shape[0])
            # Keep the NVFP4 GEMM's BF16 output for FP32 inputs too (matches upstream `nvfp4_linear_q1`).
            out_5d = out_2d.reshape(B, T, H, W, wo.shape[0])

        if need_bwd:
            ctx.save_for_backward(
                h_hw if need_in_grads else empty,
                kern_t if need_in_grads else empty,
                shortcut_t if need_in_grads else empty,
                v_blh if need_in_grads else empty,
                out_norm_w if need_in_grads else empty,
                y_pre if need_in_grads else empty,
                rstd_out if need_in_grads else empty,
                a_c if need_dw else empty,
                sa_c if need_dw else empty,
                sa_g if need_dw else empty,
                w_c if need_in_grads else empty,
                sw_c if need_in_grads else empty,
                sw_g if need_in_grads else empty,
            )
            ctx.amax_ring = amax_ring
            ctx.meta = (
                B,
                T,
                H,
                W,
                C,
                float(eps),
                bool(causal_temporal),
                bool(is_btchw),
                bool(use_rht),
                bool(use_bwd_sr),
                delayed,
                headrooms,
                h_hw.dtype,
                wo.dtype,
            )
        return out_5d

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        if grad_out is None:
            return (None,) * 17
        need_in_grads = any(ctx.needs_input_grad[i] for i in range(5))
        need_dw = bool(ctx.needs_input_grad[5])
        if not (need_in_grads or need_dw):
            return (None,) * 17

        (
            h_hw,
            kern_t,
            shortcut_t,
            v_blh,
            out_norm_w,
            y_pre,
            rstd_out,
            a_c,
            sa_c,
            sa_g,
            w_c,
            sw_c,
            sw_g,
        ) = ctx.saved_tensors
        amax_ring = ctx.amax_ring
        B, T, H, W, C, eps, causal_temporal, is_btchw, use_rht, use_bwd_sr, delayed, headrooms, x_dt, w_dt = ctx.meta
        M = B * T * H * W
        dy_2d = grad_out.reshape(M, grad_out.shape[-1]).contiguous()
        empty = _empty_sentinel(dy_2d.device, dy_2d.dtype)

        dh = dkt = dst = dv = dow = dwo = None
        with torch.amp.autocast("cuda", enabled=False):
            if delayed:
                assert amax_ring is not None
                dy_r, sdy_r, dy_c, sdy_c, sdy_g = _so_nv4q._exec_nvfp4_single_load_delayed(
                    dy_2d,
                    empty,
                    amax_ring,
                    _so_nv4q.QKV_SITE_DO,
                    float(headrooms[_so_nv4q.QKV_SITE_DO]),
                    use_rht,
                    use_bwd_sr,
                    True,
                    0,
                    need_in_grads,
                    need_dw,
                    False,
                )
            else:
                dy_r, sdy_r, dy_c, sdy_c, sdy_g = _so_nv4q._exec_nvfp4_single_load_dual_auto_sr(
                    dy_2d, empty, use_rht, use_bwd_sr, need_in_grads, need_dw
                )

            if need_dw:
                dwo = _so_nv4q._nvfp4_wgrad_scaled_mm_fast(dy_c, sdy_c, sdy_g, a_c.t(), sa_c, sa_g, w_dt)

            if need_in_grads:
                dy_pad = _so_nv4q._nvfp4_scaled_mm_fast(dy_r, sdy_r, sdy_g, w_c.t(), sw_c, sw_g)
                dy_blh_2d = dy_pad.narrow(0, 0, M) if dy_pad.shape[0] != M else dy_pad
                if dy_blh_2d.dtype != x_dt:
                    dy_blh_2d = dy_blh_2d.to(dtype=x_dt)
                dy_blh = dy_blh_2d.view(B, T, H, W, C)
                dh, dkt, dst, dv, dow = _exec_seam2_ypre_bwd(
                    h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_pre, rstd_out, dy_blh, eps, causal_temporal, is_btchw
                )

        return (
            dh if ctx.needs_input_grad[0] else None,
            dkt if ctx.needs_input_grad[1] else None,
            dst if ctx.needs_input_grad[2] else None,
            dv if ctx.needs_input_grad[3] else None,
            dow if ctx.needs_input_grad[4] else None,
            dwo if need_dw else None,
        ) + (None,) * 11


def _run_hyena_q3_post_fft_nvfp4_wo(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    wo: torch.Tensor,
    *,
    is_btchw: bool,
    eps: float = 1e-6,
    causal_temporal: bool = False,
    amax_ring: torch.Tensor | None = None,
    rotate_ring: bool = False,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_delayed_amax: bool = True,
    headrooms: tuple[float, ...] = _so_nv4q.DEFAULT_QKV_HEADROOMS,
) -> torch.Tensor:
    oob = _find_oob_cuda_fake(h_hw, kern_t, shortcut_t, v_blh, out_norm_w, wo, amax_ring)
    if oob is not None:
        dt = torch.bfloat16
        if is_btchw:
            B, T, _C, H, W = h_hw.shape
        else:
            B, _C, T, H, W = h_hw.shape
        want_g = bool(
            _so_nv4m._is_effective_grad_enabled()
            and any(t.requires_grad for t in (h_hw, kern_t, shortcut_t, v_blh, out_norm_w, wo))
        )
        return _make_oob_fake_out((B, T, H, W, int(wo.shape[0])), h_hw.device, dt, want_g, oob)

    if len(headrooms) < _so_nv4q.NVFP4_QKV_RING_NUM_SITES:
        raise ValueError(f"Expected >= {_so_nv4q.NVFP4_QKV_RING_NUM_SITES} QKV headrooms, got {len(headrooms)}")
    B_chk, C_chk = (int(h_hw.shape[0]), int(h_hw.shape[2])) if is_btchw else (int(h_hw.shape[0]), int(h_hw.shape[1]))
    _validate_hyena_kern_t(kern_t, B_chk, C_chk)
    grad_en = _so_nv4m._is_effective_grad_enabled()
    need_in = bool(grad_en and any(t.requires_grad for t in (h_hw, kern_t, shortcut_t, v_blh, out_norm_w)))
    need_dw = bool(grad_en and wo.requires_grad)
    if h_hw.device.type == "cuda" and torch.is_autocast_enabled("cuda"):
        dt = torch.get_autocast_dtype("cuda")
        h_in = _cast_cuda_ac(h_hw, dt)
        kt_in = _cast_cuda_ac(kern_t, dt)
        v_in = _cast_cuda_ac(v_blh, dt)
    else:
        h_in, kt_in, v_in = h_hw, kern_t, v_blh
    woc = wo if wo.is_contiguous() else wo.contiguous()
    hr = headrooms if headrooms is _so_nv4q.DEFAULT_QKV_HEADROOMS else tuple(float(h) for h in headrooms)
    return _G1HyenaSeam2NVFP4WoFn.apply(
        h_in,
        kt_in,
        shortcut_t,
        v_in,
        out_norm_w,
        woc,
        amax_ring,
        bool(rotate_ring),
        bool(use_rht),
        bool(use_bwd_sr),
        bool(use_delayed_amax and amax_ring is not None),
        hr,
        float(eps),
        bool(causal_temporal),
        bool(is_btchw),
        need_in,
        need_dw,
    )


def hyena_q3_post_fft_nvfp4_wo_btchw(
    h_hw_btchw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    wo: torch.Tensor,
    eps: float = 1e-6,
    causal_temporal: bool = False,
    *,
    amax_ring: torch.Tensor | None = None,
    rotate_ring: bool = False,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_delayed_amax: bool = True,
    headrooms: tuple[float, ...] = _so_nv4q.DEFAULT_QKV_HEADROOMS,
) -> torch.Tensor:
    """Fused `BTCHW` Seam-2 `conv1d_t + outer_gate + RMSNorm -> Q64 RHT Dual-Axis NVFP4 wo`."""
    return _run_hyena_q3_post_fft_nvfp4_wo(
        h_hw_btchw,
        kern_t,
        shortcut_t,
        v_blh,
        out_norm_w,
        wo,
        is_btchw=True,
        eps=eps,
        causal_temporal=causal_temporal,
        amax_ring=amax_ring,
        rotate_ring=rotate_ring,
        use_rht=use_rht,
        use_bwd_sr=use_bwd_sr,
        use_delayed_amax=use_delayed_amax,
        headrooms=headrooms,
    )


def hyena_q3_post_fft_nvfp4_wo_bhl(
    h_hw_bhl: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    wo: torch.Tensor,
    eps: float = 1e-6,
    causal_temporal: bool = False,
    *,
    amax_ring: torch.Tensor | None = None,
    rotate_ring: bool = False,
    use_rht: bool = True,
    use_bwd_sr: bool = True,
    use_delayed_amax: bool = True,
    headrooms: tuple[float, ...] = _so_nv4q.DEFAULT_QKV_HEADROOMS,
) -> torch.Tensor:
    """Fused `BHL` Seam-2 `conv1d_t + outer_gate + RMSNorm -> Q64 RHT Dual-Axis NVFP4 wo`."""
    return _run_hyena_q3_post_fft_nvfp4_wo(
        h_hw_bhl,
        kern_t,
        shortcut_t,
        v_blh,
        out_norm_w,
        wo,
        is_btchw=False,
        eps=eps,
        causal_temporal=causal_temporal,
        amax_ring=amax_ring,
        rotate_ring=rotate_ring,
        use_rht=use_rht,
        use_bwd_sr=use_bwd_sr,
        use_delayed_amax=use_delayed_amax,
        headrooms=headrooms,
    )


# =============================================================================
# 5. Clean, Reversible, Composable Instance Patchers (Zero `b300_400m_scratch/` Edits)
# =============================================================================


def _g1_resolve_wo_nvfp4_params(
    hyena_mod: Any, wo_fn: Any
) -> tuple[torch.Tensor, torch.Tensor | None, bool, bool, bool, bool, tuple[float, ...]] | None:
    """Extract `(wo_weight, ring, rotate_ring, use_rht, use_bwd_sr, use_delayed, headrooms)` for Seam-2 NVFP4."""
    if isinstance(wo_fn, _G1NVFP4WoSpec):
        return (
            wo_fn.wo_weight,
            wo_fn.amax_ring,
            wo_fn.rotate_ring,
            wo_fn.use_rht,
            wo_fn.use_bwd_sr,
            wo_fn.use_delayed_amax,
            wo_fn.headrooms,
        )
    # Fallback when `gluon_v2` (`patch_trunk_gluon_sm103`) wrapped `_make_q1_wo_fn` after our patch
    blk_ref = getattr(hyena_mod, "_g1_owner_blk_ref", None)
    owner_blk = blk_ref() if callable(blk_ref) else None
    wo = getattr(hyena_mod, "wo", None)
    if (
        owner_blk is not None
        and wo is not None
        and getattr(wo, "bias", None) is None
        and bool(getattr(owner_blk, "_nvfp4_qkv_enabled", False))
        and bool(getattr(owner_blk, "_nvfp4_qkv_active", False))
        and bool(getattr(owner_blk, "_nvfp4_qkv_wo_enabled", True))
    ):
        use_delayed = bool(getattr(owner_blk, "_nvfp4_qkv_delayed_amax", True))
        ring = getattr(owner_blk, "_nvfp4_qkv_amax_ring", None) if use_delayed else None
        # Inspect closure for `rotate_here` if `_gluon_make_q1_wo_fn` already flipped `_nvfp4_qkv_ring_rotated_this_step`
        rot = False
        closure = getattr(wo_fn, "__closure__", None)
        code = getattr(wo_fn, "__code__", None)
        if closure is not None and code is not None and "rotate_here" in code.co_freevars:
            idx_r = code.co_freevars.index("rotate_here")
            rot = bool(closure[idx_r].cell_contents)
        else:
            rot = bool(
                use_delayed and ring is not None and not getattr(owner_blk, "_nvfp4_qkv_ring_rotated_this_step", False)
            )
        return (
            wo.weight,
            ring,
            rot,
            bool(getattr(owner_blk, "_nvfp4_qkv_use_rht", True)),
            bool(getattr(owner_blk, "_nvfp4_qkv_use_bwd_sr", True)),
            use_delayed,
            _so_nv4q.DEFAULT_QKV_HEADROOMS,
        )
    return None


def _g1_blk_make_q1_wo_fn(self: Any, x_ref: torch.Tensor, M: int) -> Any:
    if not bool(getattr(self, "_g1_seam2_nvfp4_enabled", True)):
        bm = self.__dict__.get("_g1_bm_make_q1_wo_fn", None)
        if isinstance(bm, _G1BoundMethod):
            return bm.orig_callable(x_ref, M)
        return _so_models.VOSHybridBlock._make_q1_wo_fn(self, x_ref, M)
    if not _so_nv4q.can_use_nvfp4_qkv(self, x_ref, M, require_qkv=False):
        return None
    use_delayed = bool(getattr(self, "_nvfp4_qkv_delayed_amax", True))
    ring = getattr(self, "_nvfp4_qkv_amax_ring", None) if use_delayed else None
    rot = bool(use_delayed and ring is not None and not getattr(self, "_nvfp4_qkv_ring_rotated_this_step", False))
    self._nvfp4_qkv_ring_rotated_this_step = True
    return _G1NVFP4WoSpec(
        self.mixer.wo.weight,
        amax_ring=ring,
        rotate_ring=rot,
        use_rht=bool(getattr(self, "_nvfp4_qkv_use_rht", True)),
        use_bwd_sr=bool(getattr(self, "_nvfp4_qkv_use_bwd_sr", True)),
        use_delayed_amax=use_delayed,
    )


def _g1_hyena_forward_from_qkv(
    self: Any,
    x_5d: torch.Tensor | None,
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    *,
    is_flat: bool = False,
    conditioning: torch.Tensor | None = None,
    prompt_mask: torch.Tensor | None = None,
    z_fg: torch.Tensor | None = None,
    wo_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Patched `HyenaND3D._forward_from_qkv` integrating Seam-1 `save_qkv_spatial` (4a) & Seam-2 NVFP4 RHT (4b)."""
    s1_save = bool(getattr(self, "_g1_save_qkv_spatial", False))
    s2_nvfp4 = bool(getattr(self, "_g1_seam2_nvfp4_enabled", False))
    has_hooks = bool(
        nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_forward_hooks
        or self._forward_pre_hooks
        or self._forward_hooks
    )
    if (not s1_save and not s2_nvfp4) or has_hooks or self.spatial_temporal_mode == "3d":
        bm = self.__dict__.get("_g1_bm_forward_from_qkv", None)
        if isinstance(bm, _G1BoundMethod):
            return bm.orig_callable(
                x_5d,
                q_proj,
                k_proj,
                v_proj,
                is_flat=is_flat,
                conditioning=conditioning,
                prompt_mask=prompt_mask,
                z_fg=z_fg,
                wo_fn=wo_fn,
            )
        return _so_hnd.HyenaND3D._forward_from_qkv(
            self,
            x_5d,
            q_proj,
            k_proj,
            v_proj,
            is_flat=is_flat,
            conditioning=conditioning,
            prompt_mask=prompt_mask,
            z_fg=z_fg,
            wo_fn=wo_fn,
        )

    B, T, H, W, C = q_proj.shape
    use_triton = self._use_triton(q_proj)
    if not use_triton:
        return _so_hnd.HyenaND3D._forward_from_qkv(
            self,
            x_5d,
            q_proj,
            k_proj,
            v_proj,
            is_flat=is_flat,
            conditioning=conditioning,
            prompt_mask=prompt_mask,
            z_fg=z_fg,
            wo_fn=wo_fn,
        )

    if self.film_mode == "none":
        cond = None
    elif self.film_mode == "external":
        cond = conditioning
    else:
        if x_5d is None:
            raise ValueError(f"x_5d is required for HyenaND3D._forward_from_qkv when film_mode={self.film_mode!r}")
        cond = self._resolve_conditioning(x_5d, conditioning, prompt_mask, z_fg)

    use_eval_cache = (
        (not self.training)
        and (not torch.is_grad_enabled())
        and self._eval_filter_cache_enabled
        and (cond is None)
        and (not torch.compiler.is_compiling())
    )
    z_dtype_ac = (
        torch.get_autocast_dtype("cuda")
        if (q_proj.device.type == "cuda" and torch.is_autocast_enabled("cuda"))
        else q_proj.dtype
    )
    can_btchw_seam1 = (
        self.short_conv_mode == "separable"
        and self.short_conv is not None
        and self.short_conv_t is not None
        and self.short_conv.weight.shape[-2:] == (3, 3)
        and self.short_conv_t.weight.shape[2] == 3
    )
    nvsubq_tile: int | None = None
    if can_btchw_seam1:
        nvsubq_tile = _so_hnd.nvsubq_fft2d_eligible(
            H,
            W,
            2 * H - 1,
            2 * W - 1,
            H - 1,
            W - 1,
            B,
            T,
            z_dtype_ac,
            q_proj.device,
            channels=C,
            bk=(1 if cond is None else B),
            allow_reduced_precision=self.allow_reduced_precision,
            is_eval_cached=use_eval_cache,
        )
    z_is_btchw = nvsubq_tile is not None

    # ---- Seam 1 (with Part 4a `save_qkv_spatial` toggle) ----
    if self.short_conv_mode == "3d":
        assert self.short_conv is not None
        q, k, v = _so_hnd._hyena_dwconv3d_qkv_fwd_op(
            q_proj, k_proj, v_proj, self.short_conv.weight, self.causal_temporal
        )
        z, _, _ = _so_hnd._hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)
    elif self.short_conv_mode == "spatial_2d":
        assert self.short_conv is not None
        q, k, v = _so_hnd._hyena_dwconv2d_qkv_fwd_op(q_proj, k_proj, v_proj, self.short_conv.weight)
        z, _, _ = _so_hnd._hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)
    elif self.short_conv_mode == "separable":
        assert self.short_conv is not None and self.short_conv_t is not None
        if self.short_conv.weight.shape[-2:] == (3, 3) and self.short_conv_t.weight.shape[2] == 3:
            if z_is_btchw:
                z, v = hyena_q3_pre_fft_btchw_g1(
                    q_proj,
                    k_proj,
                    v_proj,
                    self.short_conv.weight,
                    self.short_conv_t.weight,
                    self.in_norm_w,
                    self.rms_norm_eps,
                    self.causal_temporal,
                    save_qkv_spatial=s1_save,
                )
            else:
                z, v = hyena_q3_pre_fft_bhl_g1(
                    q_proj,
                    k_proj,
                    v_proj,
                    self.short_conv.weight,
                    self.short_conv_t.weight,
                    self.in_norm_w,
                    self.rms_norm_eps,
                    self.causal_temporal,
                    save_qkv_spatial=s1_save,
                )
        else:
            qs, ks, vs = _so_hnd._hyena_dwconv2d_qkv_fwd_op(q_proj, k_proj, v_proj, self.short_conv.weight)
            if self.short_conv_t.weight.shape[2] == 3:
                z, v = _so_hnd.hyena_fused_dw1d_t_inner_gate(
                    qs, ks, vs, self.short_conv_t.weight, self.in_norm_w, self.rms_norm_eps, self.causal_temporal
                )
            else:
                q, k, v = _so_hnd._hyena_dwconv1d_t_qkv_fwd_op(
                    qs, ks, vs, self.short_conv_t.weight, self.causal_temporal
                )
                z, _, _ = _so_hnd._hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)
    else:
        q, k, v = q_proj, k_proj, v_proj
        z, _, _ = _so_hnd._hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)

    # ---- Long Conv Filter Generation + 2D Spatial FFT-Conv ----
    assert self.temporal_kernel is not None
    k_spec: tuple[Any, ...] | None = None
    if use_eval_cache:
        cache_key = (
            "2d1d",
            T,
            H,
            W,
            self.causal_temporal,
            use_triton,
            self.allow_reduced_precision,
            nvsubq_tile,
            z.device.type,
            z.device.index,
            z.dtype,
        )
        cached = self._eval_filter_cache.get(cache_key)
        if cached is not None:
            kern_hw, kern_t, k_spec = cached
        else:
            with torch.inference_mode(False), torch.no_grad():
                if self._can_use_fused_siren3_mask(None, use_triton):
                    kern_hw = self._run_fused_siren3_mask_bhl((1, H, W), out_is_bf16=False).squeeze(2).contiguous()
                else:
                    kern_blh, coords = self.kernel_gen((1, H, W), conditioning=None, use_triton=use_triton)
                    kern_hw = self.mask.apply_and_to_bhl(kern_blh, coords, use_triton=use_triton).squeeze(2).contiguous()
                kern_t = self.temporal_kernel(
                    T, conditioning=None, causal=self.causal_temporal, out_dtype=z.dtype
                ).contiguous()
                if z_is_btchw and nvsubq_tile is not None:
                    kf_nvsubq = _so_hnd.nvsubq_build_eval_kf(
                        kern_hw, self.shortcut, H - 1, W - 1, nvsubq_tile, z.dtype
                    )
                    k_spec = ("nvsubq_kf", nvsubq_tile, kf_nvsubq)
                elif use_triton and self.allow_reduced_precision:
                    KH, KW = kern_hw.shape[-2], kern_hw.shape[-1]
                    prec = _so_hnd._dot_prec_for_dtype(z.dtype)
                    if _so_hnd._can_use_nyq64(H, W, KH, KW, H - 1, W - 1):
                        C_k = self.kernel_channels
                        tabk = _so_hnd._get_spatial_2d_dft_tables(KH, KW, 64, 64, 0, 0, KH, KW, z.device)
                        Kr = torch.empty((C_k, 64, 32), device=z.device, dtype=torch.float32)
                        Ki = torch.empty((C_k, 64, 32), device=z.device, dtype=torch.float32)
                        Knr = torch.empty((C_k, 64), device=z.device, dtype=torch.float32)
                        Kni = torch.empty((C_k, 64), device=z.device, dtype=torch.float32)
                        _so_hnd._rfft2_64_s32_kernel[(C_k,)](
                            kern_hw.view(C_k, KH, KW),
                            tabk["Wr_re32"],
                            tabk["Wr_im32"],
                            tabk["w_sign"],
                            tabk["Wh_re"],
                            tabk["Wh_im"],
                            Kr,
                            Ki,
                            Knr,
                            Kni,
                            H_in=KH,
                            W_in=KW,
                            H_in_pad=_so_hnd._next_pow2_min16(KH),
                            W_in_pad=_so_hnd._next_pow2_min16(KW),
                            PREC=prec,
                            num_warps=4,
                        )
                        k_spec = ("nyq64", Kr, Ki, Knr, Kni)
                    elif (2 * H) <= 32 and (2 * W) <= 32:
                        FH, FW = 2 * H, 2 * W
                        FW_half = FW // 2 + 1
                        C_k = self.kernel_channels
                        Kr, Ki = _so_hnd._run_triton_rfft2(kern_hw, FH, FW, prec, spec_dtype=torch.float32)
                        k_spec = ("small", Kr.view(C_k, FH, FW_half), Ki.view(C_k, FH, FW_half))
                    elif _so_hnd._HYENA_WAVE10_ENABLED and z.is_cuda:
                        fw_w10 = _so_hnd._w10_select_toeplitz_fw(H, W, KH, KW, H - 1, W - 1)
                        if fw_w10 > 0:
                            tab_w10 = _so_hnd._w10_get_1d_dft_tables(W, KW, fw_w10, W - 1, z.device)
                            Kr_w10, Ki_w10 = _so_hnd._w10_launch_rfft1d_k(kern_hw.contiguous(), fw_w10, tab_w10, prec)
                            k_spec = ("toep_w10", fw_w10, Kr_w10, Ki_w10)
            if len(self._eval_filter_cache) >= 8:
                self._eval_filter_cache.pop(next(iter(self._eval_filter_cache)))
            self._eval_filter_cache[cache_key] = (kern_hw, kern_t, k_spec)
    else:
        if self._can_use_fused_siren3_mask(cond, use_triton, z_dtype=z.dtype):
            kern_hw = self._run_fused_siren3_mask_bhl((1, H, W), out_is_bf16=False).squeeze(2)
        else:
            kern_blh, coords = self.kernel_gen((1, H, W), conditioning=cond, use_triton=use_triton)
            kern_hw = self.mask.apply_and_to_bhl(kern_blh, coords, use_triton=use_triton).squeeze(2)
        kern_t = self.temporal_kernel(T, conditioning=cond, causal=self.causal_temporal, out_dtype=z.dtype)

    if z_is_btchw and nvsubq_tile is not None:
        if k_spec is not None and k_spec[0] == "nvsubq_kf":
            h_hw = _so_hnd.nvsubq_eval_fftconv2d_btchw(z, k_spec[2])
        else:
            h_hw = _so_hnd.nvsubq_fused_fftconv2d_btchw(z, kern_hw, self.shortcut, H - 1, W - 1, nvsubq_tile)
    elif (
        getattr(self, "_gluon_hyena_fft64_enabled", False)
        and hasattr(self, "_gluon_bm_forward_from_qkv")
        and self.allow_reduced_precision
        and H == 32
        and W == 32
        and T <= 32
        and z.dtype in (torch.bfloat16, torch.float16)
        and z.is_cuda
    ):
        from second_opt.vos.sm103_speedups.gluon_nvfp4_hyena_sm103 import gluon_hyena_fftconv2d_64

        h_hw = gluon_hyena_fftconv2d_64(z, kern_hw, self.shortcut, 31, 31)
    elif use_triton and (self.allow_reduced_precision or z.dtype == torch.float32):
        if k_spec is not None:
            h_hw = self._run_fftconv2d_eval_cached(z, k_spec, H - 1, W - 1)
        else:
            KH_cur, KW_cur = int(kern_hw.shape[-2]), int(kern_hw.shape[-1])
            if (
                (not _so_hnd._HYENA_WAVE10_ENABLED)
                or _so_hnd._can_use_nyq64(H, W, KH_cur, KW_cur, H - 1, W - 1)
                or ((2 * H) <= 32 and (2 * W) <= 32)
            ):
                save_fft = bool(self.save_fft_cache and torch.is_grad_enabled())
                h_hw = _so_hnd._hyena_fftconv2d_v1_fwd_op(z, kern_hw, self.shortcut, H - 1, W - 1, save_fft)
            else:
                h_hw = _so_hnd._hyena640_fftconv2d_fwd_op(z, kern_hw, self.shortcut, H - 1, W - 1)
    else:
        k_exp = (
            kern_hw
            if self.kernel_group_size == 1
            else kern_hw.repeat_interleave(self.kernel_group_size, dim=1)
        )
        fft_hw = (2 * H, 2 * W)
        fx = torch.fft.rfft2(z.float(), s=fft_hw, dim=(3, 4))
        fk = torch.fft.rfft2(k_exp.float(), s=fft_hw, dim=(2, 3)).unsqueeze(2)
        h_full = torch.fft.irfft2(fx * fk, s=fft_hw, dim=(3, 4))
        h_hw = (
            h_full[:, :, :, H - 1 : 2 * H - 1, W - 1 : 2 * W - 1]
            + self.shortcut.float().view(1, C, 1, 1, 1) * z.float()
        ).to(z.dtype)

    # ---- Seam 2 (Part 4b Fused NVFP4 RHT `wo` -> Fused MXFP8 `wo` -> Standard fallback) ----
    use_seam2_triton = T <= 32 and (self.allow_reduced_precision or h_hw.dtype == torch.float32)

    if use_seam2_triton and s2_nvfp4 and wo_fn is not None and self.wo is not None and (C % 64 == 0):
        nv4_spec = _g1_resolve_wo_nvfp4_params(self, wo_fn)
        if nv4_spec is not None and (int(nv4_spec[0].shape[0]) % 64 == 0):
            wo_w, ring, rot, use_rht, use_sr, use_delayed, hrs = nv4_spec
            out_nv4 = _run_hyena_q3_post_fft_nvfp4_wo(
                h_hw,
                kern_t,
                self.temporal_kernel.shortcut_t,
                v,
                self.out_norm_w,
                wo_w,
                is_btchw=z_is_btchw,
                eps=self.rms_norm_eps,
                causal_temporal=self.causal_temporal,
                amax_ring=ring,
                rotate_ring=rot,
                use_rht=use_rht,
                use_bwd_sr=use_sr,
                use_delayed_amax=use_delayed,
                headrooms=hrs,
            )
            return out_nv4.view(B, T * H * W, out_nv4.shape[-1]) if is_flat else out_nv4

    if (
        use_seam2_triton
        and wo_fn is None
        and self.wo is not None
        and self._can_use_fused_post_fft_wo_mxfp8(h_hw, B * T * H * W)
    ):
        if z_is_btchw:
            out_mx = _so_nvsubq.hyena_q3_post_fft_mxfp8_wo_btchw(
                h_hw,
                kern_t,
                self.temporal_kernel.shortcut_t,
                v,
                self.out_norm_w,
                self.wo.weight,
                self.rms_norm_eps,
                self.causal_temporal,
            )
        else:
            out_mx = _so_hnd.hyena_q3_post_fft_mxfp8_wo(
                h_hw,
                kern_t,
                self.temporal_kernel.shortcut_t,
                v,
                self.out_norm_w,
                self.wo.weight,
                self.rms_norm_eps,
                self.causal_temporal,
            )
        return out_mx.view(B, T * H * W, C) if is_flat else out_mx

    if use_seam2_triton:
        if z_is_btchw:
            y_blh = _so_nvsubq.hyena_q3_post_fft_btchw(
                h_hw, kern_t, self.temporal_kernel.shortcut_t, v, self.out_norm_w, self.rms_norm_eps, self.causal_temporal
            )
        else:
            y_blh = _so_hnd.hyena_q3_post_fft(
                h_hw, kern_t, self.temporal_kernel.shortcut_t, v, self.out_norm_w, self.rms_norm_eps, self.causal_temporal
            )
    else:
        if T > 32 and _so_hnd.nvsubq_conv1d_t_eligible(
            T, int(kern_t.shape[-1]), int(kern_t.shape[0]), h_hw.dtype, h_hw.device, causal=self.causal_temporal
        ):
            h_tot = _so_hnd.nvsubq_conv1d_t_long(
                h_hw,
                kern_t,
                self.temporal_kernel.shortcut_t,
                causal=self.causal_temporal,
                allow_reduced_precision=self.allow_reduced_precision,
                is_btchw=z_is_btchw,
            )
        else:
            h_hw_bhl = h_hw.transpose(1, 2).contiguous() if z_is_btchw else h_hw
            h_tot = self._conv1d_t_pytorch(
                h_hw_bhl, kern_t, self.temporal_kernel.shortcut_t, self.causal_temporal, self.kernel_group_size
            )
        y_blh, _ = _so_hnd._hyena_outer_gate_fwd_op(
            h_tot, h_tot, v, self.shortcut, self.out_norm_w, self.rms_norm_eps, False
        )

    out = (wo_fn(y_blh) if wo_fn is not None else self.wo(y_blh)) if self.wo is not None else y_blh
    return out.view(B, T * H * W, C) if is_flat else out


# =============================================================================
# 6. Deliverable 3: `'H'` `forward_flat_registers_pending` + `CorrHyena4DV3` Trunk Patch
# =============================================================================


def _g1_h_block_forward_flat_registers_pending_5d_out(
    self: Any,
    x_cat: torch.Tensor,
    pending_res: torch.Tensor | None,
    *,
    grid_thw: tuple[int, int, int],
    n_prefix_tokens: int,
    prompt_mask: torch.Tensor | None = None,
    conditioning: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Internal helper for `'H'` block on `[B, R + L, C]` returning `(regs_sum, out_base_5d, out_delta_5d, x_sum_5d)`."""
    T, H, W = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
    R = int(n_prefix_tokens)
    dp = self.drop_path

    if R > 0:
        regs_sum, x_in_5d = fused_hyena_split_prefix_pending(x_cat, pending_res, R, (T, H, W))
        res_5d: torch.Tensor | None = None
    else:
        B, _L_cat, C = x_cat.shape
        regs_sum = x_cat[:, :0]
        x_in_5d = x_cat.reshape(B, T, H, W, C)
        res_5d = pending_res.reshape(B, T, H, W, C) if pending_res is not None else None

    need_h = getattr(self.mixer, "film_mode", "none") != "none"
    M = int(x_in_5d.numel() // max(int(x_in_5d.shape[-1]), 1))
    x_sum_5d, h_5d, q_p, k_p, v_p, _ = self._run_norm1_qkv_pending(
        x_in_5d, res_5d, thw=None, n_prefix_tokens=0, return_y=need_h, attn_mask=None
    )
    if q_p is not None:
        assert k_p is not None and v_p is not None
        wo_fn = self._make_q1_wo_fn(x_sum_5d, M)
        mix_raw = self.mixer._forward_from_qkv(
            h_5d, q_p, k_p, v_p, prompt_mask=prompt_mask, conditioning=conditioning, wo_fn=wo_fn
        )
    else:
        assert h_5d is not None
        mix_raw = self.mixer(h_5d, prompt_mask=prompt_mask, conditioning=conditioning)
    mix_out = _so_models._drop_path(mix_raw, dp, self.training)
    out_base_5d, out_delta_5d = self._apply_norm2_mlp_pair(x_sum_5d, mix_out, dp)
    return regs_sum, out_base_5d, out_delta_5d, x_sum_5d


def _g1_blk_forward_flat_registers_pending(
    self: Any,
    x_cat: torch.Tensor,
    pending_res: torch.Tensor | None = None,
    *,
    grid_thw: tuple[int, int, int],
    n_prefix_tokens: int,
    prompt_mask: torch.Tensor | None = None,
    conditioning: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    occ_logit: torch.Tensor | None = None,
    salience_map: torch.Tensor | None = None,
    return_kv: bool = False,
    defer_output_residual: bool = False,
    return_x_in_sum: bool = False,
) -> Any:
    """`VOSHybridBlock.forward_flat_registers_pending` extended to `'H'` (`HyenaND3D`) blocks!"""
    if self.kind != "H" or not bool(getattr(self, "_g1_a_to_h_enabled", True)):
        bm = self.__dict__.get("_g1_bm_forward_flat_registers_pending", None)
        if isinstance(bm, _G1BoundMethod):
            return bm.orig_callable(
                x_cat,
                pending_res,
                grid_thw=grid_thw,
                n_prefix_tokens=n_prefix_tokens,
                prompt_mask=prompt_mask,
                v0_resid=v0_resid,
                occ_logit=occ_logit,
                salience_map=salience_map,
                return_kv=return_kv,
                defer_output_residual=defer_output_residual,
                return_x_in_sum=return_x_in_sum,
            )
        return _so_models.VOSHybridBlock.forward_flat_registers_pending(
            self,
            x_cat,
            pending_res,
            grid_thw=grid_thw,
            n_prefix_tokens=n_prefix_tokens,
            prompt_mask=prompt_mask,
            v0_resid=v0_resid,
            occ_logit=occ_logit,
            salience_map=salience_map,
            return_kv=return_kv,
            defer_output_residual=defer_output_residual,
            return_x_in_sum=return_x_in_sum,
        )

    R = int(n_prefix_tokens)
    regs_sum, out_base_5d, out_delta_5d, x_sum_5d = _g1_h_block_forward_flat_registers_pending_5d_out(
        self,
        x_cat,
        pending_res,
        grid_thw=grid_thw,
        n_prefix_tokens=R,
        prompt_mask=prompt_mask,
        conditioning=conditioning,
    )
    B = int(x_cat.shape[0])
    C = int(x_cat.shape[2])
    L_cat = int(x_cat.shape[1])

    if R > 0:
        out_val = fused_hyena_pack_prefix_out(
            regs_sum, out_base_5d, out_delta_5d, defer_output_residual=bool(defer_output_residual)
        )
        if return_x_in_sum:
            x_in_cat = fused_hyena_pack_prefix_out(regs_sum, x_sum_5d, None, defer_output_residual=False)
    else:
        b_cat = out_base_5d.reshape(B, L_cat, C)
        d_cat = out_delta_5d.reshape(B, L_cat, C)
        out_val = (b_cat, d_cat) if defer_output_residual else (b_cat + d_cat)
        if return_x_in_sum:
            x_in_cat = x_sum_5d.reshape(B, L_cat, C)

    if return_x_in_sum:
        return (out_val, None, x_in_cat) if return_kv else (out_val, x_in_cat)
    return (out_val, None) if return_kv else out_val


def _g1_blk_forward_flat_registers(
    self: Any,
    x_cat: torch.Tensor,
    *,
    grid_thw: tuple[int, int, int],
    n_prefix_tokens: int,
    prompt_mask: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    occ_logit: torch.Tensor | None = None,
    salience_map: torch.Tensor | None = None,
    return_kv: bool = False,
) -> Any:
    return self.forward_flat_registers_pending(
        x_cat,
        None,
        grid_thw=grid_thw,
        n_prefix_tokens=n_prefix_tokens,
        prompt_mask=prompt_mask,
        v0_resid=v0_resid,
        occ_logit=occ_logit,
        salience_map=salience_map,
        return_kv=return_kv,
        defer_output_residual=False,
    )


def _g1_mid_outputs(result: Any) -> tuple[dict[str, Any], Any]:
    """Accept the native mapping or a wrapper returning (mapping, bank output)."""
    if isinstance(result, tuple):
        mid, *extra = result
        if len(extra) > 1 or not isinstance(mid, dict):
            raise TypeError("Expected (midpoint outputs, optional object-bank output)")
        return mid, mid.get("objbank_mid_out", extra[0] if extra else None)
    return result, result.get("objbank_mid_out")


def _g1_corrgdn2_forward(
    self: Any,
    frames_rgb: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    return_aux: bool = False,
    objbank_state: Any | None = None,
    update_objbank_state: bool = False,
    objbank_update_last_n: int | None = None,
    valid_objects: torch.Tensor | None = None,
    id_perm: torch.Tensor | None = None,
    query_only_last_n: int | None = None,
    cached_rgb_stem: Any = None,
    return_occ_diag: bool = False,
) -> dict[str, Any]:
    """Patched `CorrHyena4DV3.forward` enabling seamless `A -> H` `defer_out` & zero-`SliceBackward0` trunk seams."""
    use_g1 = bool(getattr(self, "_g1_a_to_h_enabled", True))
    if (
        (not use_g1)
        or (self.sprint_fusion is not None)
        or (self.attn_res is not None)
        or (query_only_last_n is not None)
        or (cached_rgb_stem is not None)
        or bool(return_occ_diag)
    ):
        bm = self.__dict__.get("_g1_bm_corrgdn2_forward", None)
        original = bm.orig_callable if isinstance(bm, _G1BoundMethod) else _so_models.CorrHyena4DV3.forward.__get__(self)
        return original(
            frames_rgb,
            prompt_mask,
            objbank_state=objbank_state,
            update_objbank_state=update_objbank_state,
            objbank_update_last_n=objbank_update_last_n,
            return_aux=return_aux,
            valid_objects=valid_objects,
            id_perm=id_perm,
            query_only_last_n=query_only_last_n,
            cached_rgb_stem=cached_rgb_stem,
            return_occ_diag=return_occ_diag,
        )

    B, T = frames_rgb.shape[0], frames_rgb.shape[1]
    H, W = frames_rgb.shape[-2], frames_rgb.shape[-1]
    K_obj = int(prompt_mask.shape[1]) if prompt_mask.ndim == 4 else 1

    pre = self._forward_pre_trunk(
        frames_rgb,
        prompt_mask,
        return_aux=return_aux,
        valid_objects=valid_objects,
        id_perm=id_perm,
    )
    f_s2 = pre["f_s2"]
    f_s4 = pre["f_s4"]
    x = pre["x"]
    regs = pre["regs"]
    corr_delta = pre["corr_delta"]
    cv_in = pre["cv_in"]
    eff_valid = pre["eff_valid"]
    id_embs = pre["id_embs"]
    Hp, Wp = x.shape[2], x.shape[3]

    corr_aux_list: list[dict[str, Any]] = []
    if return_aux and "corr_aux" in cv_in:
        corr_aux_list.append(cv_in["corr_aux"])
    u_flow_s16: torch.Tensor = cv_in["u_flow"]
    occ_stats_in: torch.Tensor = cv_in["occ_stats"]
    occ_stats_mid: torch.Tensor | None = None
    mid_mask_logits: torch.Tensor | None = None
    drm_slots: torch.Tensor | None = None
    mid_vis_gate: torch.Tensor | None = None
    mid_occ_logit: torch.Tensor | None = None
    mid_salience_map: torch.Tensor | None = None
    mid_dist_margin: torch.Tensor | None = None
    mid_q8_state: torch.Tensor | None = None
    mid_readout_k: torch.Tensor | None = None
    mid_pred_iou: torch.Tensor | None = None
    mid_pred_occ: torch.Tensor | None = None
    mid_write_scale: torch.Tensor | None = None
    mid_qual_ok: torch.Tensor | None = None
    objbank_mid_out = None
    id_emb_mid: torch.Tensor | None = id_embs["mid"] if id_embs is not None else None
    id_emb_dec: torch.Tensor | None = id_embs["dec"] if id_embs is not None else None

    taps: list[torch.Tensor] = []
    tap_set = set(self.tap_indices)
    v0: torch.Tensor | None = None
    R = int(regs.shape[1]) if regs is not None else 0
    N_sp = Hp * Wp
    L_tok = T * N_sp
    C_dim = x.shape[-1]
    n_blocks = len(self.blocks)

    if self._pre_trunk_wait_fn is not None:
        self._pre_trunk_wait_fn()

    can_defer_l2 = bool(
        bool(getattr(self, "_enable_crossblock_l2", True))
        and (not (self.config.grad_checkpoint and self.training))
        and n_blocks > 0
        and hasattr(getattr(self.blocks[0], "_orig_mod", self.blocks[0]), "forward_5d_pending")
    )
    pending_in_res: torch.Tensor | None = None
    if can_defer_l2:
        pending_in_res = corr_delta
    else:
        x = x + corr_delta

    recycle_start = max(self.mid_requery_idx + 1, n_blocks - 2)
    do_recycle = False
    if self.recycle_conv is not None and recycle_start < n_blocks:
        if self.training:
            step_c = int(self._recycle_step_counter)
            self._recycle_step_counter = step_c + 1
            rec_period = max(1, int(round(1.0 / max(1e-3, float(self.config.recycled_top2_prob)))))
            do_recycle = (step_c % rec_period == 0)
        else:
            do_recycle = True

    def _run_recycle_no_grad_pass1(
        x_base_5d: torch.Tensor,
        regs_base: torch.Tensor | None,
        taps_so_far: list[torch.Tensor],
        v0_cur: torch.Tensor | None,
    ) -> torch.Tensor:
        with torch.no_grad():
            xr = x_base_5d.detach()
            rr = regs_base.detach() if regs_base is not None else None
            vr = v0_cur.detach() if v0_cur is not None else None
            taps_r = [t.detach() for t in taps_so_far]
            for r_idx in range(recycle_start, n_blocks):
                r_blk = self.blocks[r_idx]
                need_v0_r = self.use_value_resid and (r_idx == self.first_a_idx)
                xr, rr, vr = self._run_block(
                    r_blk,
                    xr,
                    rr,
                    prompt_mask,
                    vr,
                    need_v0_r,
                    vis_gate=mid_vis_gate.detach() if mid_vis_gate is not None else None,
                    occ_logit=mid_occ_logit.detach() if mid_occ_logit is not None else None,
                    salience_map=mid_salience_map.detach() if mid_salience_map is not None else None,
                )
                if r_idx in tap_set:
                    taps_r.append(self.norm_f(xr) if r_idx == n_blocks - 1 else xr)
            occ_r = (
                torch.cat([occ_stats_in.detach(), occ_stats_mid.detach()], dim=-1)
                if occ_stats_mid is not None
                else occ_stats_in.detach()
            )
            mc_o = getattr(self.mid_corr_block, "_orig_mod", self.mid_corr_block) if self.mid_corr_block is not None else None
            q8_m = getattr(mc_o, "obj_dist_q8", None) if mc_o is not None else None
            q8_fn = (
                q8_m.compute_s4_readout
                if (q8_m is not None and mid_q8_state is not None and hasattr(q8_m, "compute_s4_readout"))
                else None
            )
            out_r = self.decoder(
                taps_r,
                f_s2.detach(),
                f_s4.detach(),
                (H, W),
                prompt_mask=prompt_mask,
                return_aux=False,
                frames_rgb=frames_rgb,
                u_flow_s16=u_flow_s16.detach(),
                occ_stats=occ_r,
                mid_dist_margin=mid_dist_margin.detach() if mid_dist_margin is not None else None,
                q8_state=mid_q8_state.detach() if mid_q8_state is not None else None,
                q8_readout_fn=q8_fn,
                valid_objects=eff_valid,
                id_emb_dec=id_emb_dec.detach() if id_emb_dec is not None else None,
                mid_readout_k=mid_readout_k.detach() if mid_readout_k is not None else None,
                s8_write_scale=mid_write_scale.detach() if mid_write_scale is not None else None,
                objbank_mid_out=objbank_mid_out,
                objbank_state=objbank_state,
                s8_qual_ok=mid_qual_ok,
            )
            return out_r["mask_logits"].detach()

    if can_defer_l2:
        use_flat = bool(getattr(self, "_use_flat_reg_concat", True)) and regs is not None and R > 0
        x_cat: torch.Tensor | None = None
        pending_5d: torch.Tensor | None = pending_in_res
        pending_cat: torch.Tensor | None = None
        pending_tap_prev: bool = False

        for idx, blk in enumerate(self.blocks):
            need_v0 = self.use_value_resid and (idx == self.first_a_idx)
            orig_blk = getattr(blk, "_orig_mod", blk)
            blk_kind = getattr(orig_blk, "kind", "H")
            has_blk_hooks = bool(blk._forward_pre_hooks or blk._forward_hooks)
            has_pending = hasattr(orig_blk, "forward_flat_registers_pending") and not has_blk_hooks
            has_5d_pending = hasattr(orig_blk, "forward_5d_pending") and not has_blk_hooks
            next_raw_blk = self.blocks[idx + 1] if (idx + 1 < n_blocks) else None
            next_blk = getattr(next_raw_blk, "_orig_mod", next_raw_blk) if next_raw_blk is not None else None
            next_kind = getattr(next_blk, "kind", "H") if next_blk is not None else None
            next_has_hooks = next_raw_blk is not None and bool(
                next_raw_blk._forward_pre_hooks or next_raw_blk._forward_hooks
            )
            next_has_pending = (
                next_blk is not None
                and hasattr(next_blk, "forward_flat_registers_pending")
                and not next_has_hooks
            )
            next_has_5d_pending = (
                next_blk is not None
                and hasattr(next_blk, "forward_5d_pending")
                and not next_has_hooks
            )
            is_mid_here = (idx == self.mid_requery_idx) and (
                self.mid_corr_block is not None or self.cutie_drm is not None
            )
            is_last = idx == n_blocks - 1
            want_tap_here = idx in tap_set
            pass_vis = mid_vis_gate is not None and getattr(orig_blk, "_gdn2_accepts_vis", False)
            next_pass_vis = (
                next_blk is not None
                and mid_vis_gate is not None
                and getattr(next_blk, "_gdn2_accepts_vis", False)
            )
            next_will_recycle = do_recycle and (idx + 1 == recycle_start)

            if do_recycle and idx == recycle_start:
                if x_cat is not None:
                    regs, x = fused_hyena_split_prefix_pending(x_cat, pending_cat, R, (T, Hp, Wp))
                    x_cat = None
                    pending_cat = None
                    if pending_tap_prev:
                        taps.append(x)
                        pending_tap_prev = False
                elif pending_5d is not None:
                    x = x + pending_5d
                    pending_5d = None
                    if pending_tap_prev:
                        taps.append(x)
                        pending_tap_prev = False
                logits_p1 = _run_recycle_no_grad_pass1(x, regs, taps, v0)
                x = x + self._compute_recycle_delta(logits_p1, Hp, Wp, eff_valid, id_emb_mid, x.dtype)

            # Decide whether to run in 5D `(x, pending_5d)` vs flat `[B, R + L, C]` `(x_cat, pending_cat)`:
            # - Stay in 5D when `x_cat is None` and `blk_kind == "H"` (`H0 -> H1` in `HHAAHHAA` pays 0 prefix ops!).
            # - Stay in `x_cat` when `x_cat is not None` AND `blk_kind == "H"` (`A1 -> H2` in `HAHAHAHA`!).
            run_in_x_cat = bool(
                use_flat
                and (not pass_vis)
                and has_pending
                and ((blk_kind != "H") or (x_cat is not None))
            )

            if not run_in_x_cat:
                if x_cat is not None:
                    regs, x = fused_hyena_split_prefix_pending(x_cat, pending_cat, R, (T, Hp, Wp))
                    x_cat = None
                    pending_cat = None
                    if pending_tap_prev:
                        taps.append(x)
                        pending_tap_prev = False

                # Mirror upstream `models.py:22969` 5D `defer_out` rule EXACTLY. With `use_flat=False`
                # (`regs is None`), upstream never defers into a non-`'H'` block; deferring there changed
                # E2E grads by ~8-15% rel (`R=0`, `HHAAHHAA`), so Part 3 only alters the flat `A -> H` seam.
                defer_out = bool(
                    has_5d_pending
                    and has_pending
                    and (not is_mid_here)
                    and (
                        (not is_last and next_has_pending and (next_kind == "H" or use_flat))
                        or (is_last and hasattr(self.norm_f, "add_norm"))
                    )
                )
                if has_5d_pending:
                    res = orig_blk.forward_5d_pending(
                        x,
                        pending_5d,
                        prompt_mask=prompt_mask,
                        registers=regs,
                        v0_resid=v0,
                        vis_gate=(mid_vis_gate if pass_vis else None),
                        occ_logit=(mid_occ_logit if getattr(orig_blk, "_gdn2_accepts_occ_freeze", False) else None),
                        salience_map=(mid_salience_map if getattr(orig_blk, "_fa_accepts_salience", False) else None),
                        return_kv=need_v0,
                        defer_output_residual=defer_out,
                        return_x_in_sum=pending_tap_prev,
                    )
                    pending_5d = None
                    if pending_tap_prev:
                        if regs is not None:
                            if need_v0:
                                out_v, regs, kv, x_in_s = res
                            else:
                                out_v, regs, x_in_s = res
                                kv = None
                        else:
                            if need_v0:
                                out_v, kv, x_in_s = res
                            else:
                                out_v, x_in_s = res
                                kv = None
                        taps.append(x_in_s)
                        pending_tap_prev = False
                    else:
                        if regs is not None:
                            if need_v0:
                                out_v, regs, kv = res
                            else:
                                out_v, regs = res
                                kv = None
                        else:
                            if need_v0:
                                out_v, kv = res
                            else:
                                out_v = res
                                kv = None
                    if need_v0 and kv is not None:
                        v0 = kv[1]
                    if defer_out:
                        x, pending_5d = out_v
                    else:
                        x = out_v
                else:
                    if pending_5d is not None:
                        x = x + pending_5d
                        pending_5d = None
                        if pending_tap_prev:
                            taps.append(x)
                            pending_tap_prev = False
                    x, regs, v0 = self._run_block(
                        blk,
                        x,
                        regs,
                        prompt_mask,
                        v0,
                        need_v0,
                        vis_gate=mid_vis_gate,
                        occ_logit=mid_occ_logit,
                        salience_map=mid_salience_map,
                    )
            else:
                # Flat `[B, R + L, C]` highway (`A`, `G`, `Y`, AND `A -> H` `'H'` blocks!)
                if x_cat is None:
                    assert regs is not None
                    x_cat = fused_hyena_pack_prefix_out(
                        regs, x, pending_5d, defer_output_residual=False
                    )
                    pending_5d = None
                    if pending_tap_prev:
                        taps.append(fused_drop_prefix_5d(x_cat, R, (T, Hp, Wp)))
                        pending_tap_prev = False

                if blk_kind == "H":
                    # Execute `'H'` directly on `(x_cat, pending_cat)` via zero-`SliceBackward0` 5D core!
                    regs_h, out_base_h, out_delta_h, x_sum_h = _g1_h_block_forward_flat_registers_pending_5d_out(
                        orig_blk,
                        x_cat,
                        pending_cat,
                        grid_thw=(T, Hp, Wp),
                        n_prefix_tokens=R,
                        prompt_mask=prompt_mask,
                    )
                    pending_cat = None
                    if pending_tap_prev:
                        taps.append(x_sum_h)
                        pending_tap_prev = False

                    # Smart outgoing routing from `'H'`:
                    # 1. If `is_mid_here` or `next_kind == "H"` or `next_pass_vis` or `is_last`: stay in 5D `(regs, x, pending_5d)` (`0` pack copy!).
                    # 2. If `next_kind in ("G", "Y", "A")`: 1-pass `fused_hyena_pack_prefix_out(..., defer=False)` folds `out_base + out_delta` while prepending `regs_h`!
                    stay_flat_next = bool(
                        (not is_mid_here)
                        and (not is_last)
                        and (not next_will_recycle)
                        and (not next_pass_vis)
                        and next_has_pending
                        and next_kind in ("G", "Y", "A")
                    )
                    if stay_flat_next:
                        x_cat = fused_hyena_pack_prefix_out(
                            regs_h, out_base_h, out_delta_h, defer_output_residual=False
                        )
                    else:
                        x_cat = None
                        regs = regs_h
                        can_defer_5d_out = bool(
                            (not is_mid_here)
                            and (not next_will_recycle)
                            and (
                                (not is_last and (next_has_5d_pending or next_has_pending))
                                or (is_last and hasattr(self.norm_f, "add_norm"))
                            )
                        )
                        if can_defer_5d_out:
                            x = out_base_h
                            pending_5d = out_delta_h
                        else:
                            x = out_base_h + out_delta_h
                            pending_5d = None
                else:
                    # `'G'`, `'Y'`, or `'A'` block: now sets `defer_out = True` on `A -> H` AND `is_mid_here`!
                    defer_out = bool(
                        (is_mid_here)
                        or next_will_recycle
                        or (not is_last and next_has_pending and (not next_pass_vis) and next_kind in ("H", "G", "Y", "A"))
                        or (not is_last and next_pass_vis)
                        or (is_last and hasattr(self.norm_f, "add_norm"))
                    )
                    res = orig_blk.forward_flat_registers_pending(
                        x_cat,
                        pending_cat,
                        grid_thw=(T, Hp, Wp),
                        n_prefix_tokens=R,
                        prompt_mask=(prompt_mask if blk_kind == "Y" else None),
                        v0_resid=v0,
                        occ_logit=(mid_occ_logit if getattr(orig_blk, "_gdn2_accepts_occ_freeze", False) else None),
                        salience_map=(mid_salience_map if getattr(orig_blk, "_fa_accepts_salience", False) else None),
                        return_kv=need_v0,
                        defer_output_residual=defer_out,
                        return_x_in_sum=pending_tap_prev,
                    )
                    pending_cat = None
                    if pending_tap_prev:
                        if need_v0:
                            out_v, kv, x_in_s = res
                        else:
                            out_v, x_in_s = res
                            kv = None
                        taps.append(fused_drop_prefix_5d(x_in_s, R, (T, Hp, Wp)))
                        pending_tap_prev = False
                    else:
                        if need_v0:
                            out_v, kv = res
                        else:
                            out_v = res
                            kv = None
                    if need_v0 and kv is not None:
                        v0 = kv[1]
                    if defer_out:
                        x_cat, pending_cat = out_v
                    else:
                        x_cat = out_v

            if is_mid_here:
                if x_cat is not None:
                    regs, x = fused_hyena_split_prefix_pending(x_cat, pending_cat, R, (T, Hp, Wp))
                    x_cat = None
                    pending_cat = None
                elif pending_5d is not None:
                    x = x + pending_5d
                    pending_5d = None

                log_g_d: torch.Tensor | None = None
                dx_mid_acc: torch.Tensor | None = None
                if self.mid_corr_block is not None:
                    mid_out = self.mid_corr_block(
                        x,
                        prompt_mask,
                        occ_stats_in=occ_stats_in,
                        return_corr_aux=return_aux,
                        valid_objects=eff_valid,
                        id_emb_mid=id_emb_mid,
                        objbank_state=objbank_state,
                    )
                    mid_out, objbank_mid_out = _g1_mid_outputs(mid_out)
                    dx_mid_acc = mid_out["delta_x"]
                    u_flow_s16 = mid_out["u_flow"]
                    occ_stats_mid = mid_out["occ_stats"]
                    mid_mask_logits = mid_out["mid_mask_logits"]
                    log_g_d = mid_out["log_g"]
                    mid_vis_gate = mid_out["conf"]
                    mid_occ_logit = mid_out.get("occ_logit_mid")
                    mid_salience_map = mid_out.get("salience_map")
                    mid_dist_margin = mid_out.get("dist_margin")
                    mid_q8_state = mid_out.get("q8_state")
                    mid_readout_k = mid_out.get("mid_readout_k")
                    mid_pred_iou = mid_out.get("pred_iou")
                    mid_pred_occ = mid_out.get("pred_occ")
                    mid_write_scale = mid_out.get("write_scale")
                    mid_qual_ok = mid_out.get("qual_ok")
                    delta_pref = mid_out.get("delta_prefix")
                    if delta_pref is not None and regs is not None and R > 0:
                        n_a_r = min(int(delta_pref.shape[1]), R)
                        regs = torch.cat(
                            [regs[:, :n_a_r] + delta_pref[:, :n_a_r].to(dtype=regs.dtype), regs[:, n_a_r:]],
                            dim=1,
                        )
                    if return_aux and mid_out["corr_aux"] is not None:
                        corr_aux_list.append(mid_out["corr_aux"])
                if self.cutie_drm is not None:
                    x_for_drm = (x + dx_mid_acc) if dx_mid_acc is not None else x
                    dx_drm, drm_slots = self.cutie_drm(x_for_drm, prompt_mask, log_g=log_g_d)
                    x = x_for_drm
                    dx_mid_acc = dx_drm
                if dx_mid_acc is not None:
                    # Upstream `models.py:23156` rule (bit-parity on `use_flat=False`).
                    if (not is_last) and next_has_pending and (next_kind == "H" or use_flat):
                        pending_5d = dx_mid_acc
                    else:
                        x = x + dx_mid_acc

            if want_tap_here:
                if is_last:
                    if x_cat is not None:
                        if pending_cat is not None and hasattr(self.norm_f, "add_norm"):
                            _, x_norm_cat = self.norm_f.add_norm(x_cat, pending_cat)
                            taps.append(fused_drop_prefix_5d(x_norm_cat, R, (T, Hp, Wp)))
                        else:
                            _, x_fin_5d = fused_hyena_split_prefix_pending(x_cat, pending_cat, R, (T, Hp, Wp))
                            taps.append(self.norm_f(x_fin_5d))
                    else:
                        if pending_5d is not None and hasattr(self.norm_f, "add_norm"):
                            _, x_norm = self.norm_f.add_norm(x, pending_5d)
                            taps.append(x_norm)
                        else:
                            x_fin = (x + pending_5d) if pending_5d is not None else x
                            taps.append(self.norm_f(x_fin))
                else:
                    if pending_cat is not None or pending_5d is not None:
                        pending_tap_prev = True
                    else:
                        x_tap = fused_drop_prefix_5d(x_cat, R, (T, Hp, Wp)) if x_cat is not None else x
                        taps.append(x_tap)
    else:
        # S5b flat register-concat dense path (`grad_checkpoint=True` & `_enable_crossblock_l2=False`)
        use_flat = bool(getattr(self, "_use_flat_reg_concat", True)) and regs is not None and R > 0
        x_cat = None
        for idx, blk in enumerate(self.blocks):
            need_v0 = self.use_value_resid and (idx == self.first_a_idx)
            orig_blk = getattr(blk, "_orig_mod", blk)
            blk_kind = getattr(orig_blk, "kind", "H")
            pass_vis = mid_vis_gate is not None and getattr(orig_blk, "_gdn2_accepts_vis", False)
            if do_recycle and idx == recycle_start:
                if x_cat is not None:
                    regs, x = fused_hyena_split_prefix_pending(x_cat, None, R, (T, Hp, Wp))
                    x_cat = None
                logits_p1 = _run_recycle_no_grad_pass1(x, regs, taps, v0)
                x = x + self._compute_recycle_delta(logits_p1, Hp, Wp, eff_valid, id_emb_mid, x.dtype)
            if (
                not use_flat
                or pass_vis
                or not hasattr(orig_blk, "forward_flat_registers")
                or (blk_kind == "H" and x_cat is None)
            ):
                if x_cat is not None:
                    regs, x = fused_hyena_split_prefix_pending(x_cat, None, R, (T, Hp, Wp))
                    x_cat = None
                x, regs, v0 = self._run_block(
                    blk,
                    x,
                    regs,
                    prompt_mask,
                    v0,
                    need_v0,
                    vis_gate=mid_vis_gate,
                    occ_logit=mid_occ_logit,
                    salience_map=mid_salience_map,
                )
            else:
                if x_cat is None:
                    assert regs is not None
                    x_cat = fused_hyena_pack_prefix_out(regs, x, None, defer_output_residual=False)
                x_cat, v0 = self._run_flat_register_block(
                    blk,
                    x_cat,
                    (T, Hp, Wp),
                    R,
                    v0,
                    need_v0,
                    prompt_mask=prompt_mask,
                    occ_logit=mid_occ_logit,
                    salience_map=mid_salience_map,
                )
            if idx == self.mid_requery_idx:
                if x_cat is not None and (self.mid_corr_block is not None or self.cutie_drm is not None):
                    regs, x = fused_hyena_split_prefix_pending(x_cat, None, R, (T, Hp, Wp))
                    x_cat = None
                log_g_d = None
                if self.mid_corr_block is not None:
                    mid_out = self.mid_corr_block(
                        x,
                        prompt_mask,
                        occ_stats_in=occ_stats_in,
                        return_corr_aux=return_aux,
                        valid_objects=eff_valid,
                        id_emb_mid=id_emb_mid,
                        objbank_state=objbank_state,
                    )
                    mid_out, objbank_mid_out = _g1_mid_outputs(mid_out)
                    x = x + mid_out["delta_x"]
                    u_flow_s16 = mid_out["u_flow"]
                    occ_stats_mid = mid_out["occ_stats"]
                    mid_mask_logits = mid_out["mid_mask_logits"]
                    log_g_d = mid_out["log_g"]
                    mid_vis_gate = mid_out["conf"]
                    mid_occ_logit = mid_out.get("occ_logit_mid")
                    mid_salience_map = mid_out.get("salience_map")
                    mid_dist_margin = mid_out.get("dist_margin")
                    mid_q8_state = mid_out.get("q8_state")
                    mid_readout_k = mid_out.get("mid_readout_k")
                    mid_pred_iou = mid_out.get("pred_iou")
                    mid_pred_occ = mid_out.get("pred_occ")
                    mid_write_scale = mid_out.get("write_scale")
                    mid_qual_ok = mid_out.get("qual_ok")
                    delta_pref = mid_out.get("delta_prefix")
                    if delta_pref is not None and regs is not None and R > 0:
                        n_a_r = min(int(delta_pref.shape[1]), R)
                        regs = torch.cat(
                            [regs[:, :n_a_r] + delta_pref[:, :n_a_r].to(dtype=regs.dtype), regs[:, n_a_r:]],
                            dim=1,
                        )
                    if return_aux and mid_out["corr_aux"] is not None:
                        corr_aux_list.append(mid_out["corr_aux"])
                if self.cutie_drm is not None:
                    dx_drm, drm_slots = self.cutie_drm(x, prompt_mask, log_g=log_g_d)
                    x = x + dx_drm
            if idx in tap_set:
                x_tap = fused_drop_prefix_5d(x_cat, R, (T, Hp, Wp)) if x_cat is not None else x
                taps.append(self.norm_f(x_tap) if idx == n_blocks - 1 else x_tap)

    occ_stats = torch.cat([occ_stats_in, occ_stats_mid], dim=-1) if occ_stats_mid is not None else occ_stats_in
    need_feats = (self.roi_refiner is not None) or (self.pointrend_head is not None)
    slot_fn_s4 = (
        (lambda f4_in, sl=drm_slots: self.cutie_drm.compute_s4_competition(f4_in, sl))
        if (self.cutie_drm is not None and drm_slots is not None)
        else None
    )
    mid_corr_orig = (
        getattr(self.mid_corr_block, "_orig_mod", self.mid_corr_block)
        if self.mid_corr_block is not None
        else None
    )
    q8_mod = getattr(mid_corr_orig, "obj_dist_q8", None) if mid_corr_orig is not None else None
    q8_readout_fn = (
        q8_mod.compute_s4_readout
        if (q8_mod is not None and mid_q8_state is not None and hasattr(q8_mod, "compute_s4_readout"))
        else None
    )
    aux0_eff = mid_mask_logits
    if aux0_eff is not None and K_obj > 1 and aux0_eff.shape[0] == B * K_obj:
        aux0_eff = (
            aux0_eff.view(B, K_obj, T, aux0_eff.shape[-2], aux0_eff.shape[-1])
            .permute(0, 2, 1, 3, 4)
            .contiguous()
        )
    self._last_mid_tap = taps[0].detach() if taps and not self.training else None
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
        mid_dist_margin=mid_dist_margin,
        slot_fn_s4=slot_fn_s4,
        q8_state=mid_q8_state,
        q8_readout_fn=q8_readout_fn,
        aux0_override=aux0_eff,
        return_feats=need_feats,
        valid_objects=eff_valid,
        id_emb_dec=id_emb_dec,
        mid_readout_k=mid_readout_k,
        s8_write_scale=mid_write_scale,
        objbank_mid_out=objbank_mid_out,
        objbank_state=objbank_state,
        s8_qual_ok=mid_qual_ok,
    )
    # Verbatim HEAD tail (`models.py:23350-23388`): recycle DDP zero-touch + roi/pointrend via `_f2/_f4/_sobel_mag`.
    if self.recycle_conv is not None and (not do_recycle) and torch.is_grad_enabled():
        assert self.recycle_to_trunk is not None and self.gamma_recycle is not None
        z_rec = self.gamma_recycle + self.recycle_to_trunk.weight.sum()
        for p_rc in self.recycle_conv.parameters():
            z_rec = z_rec + p_rc.sum()
        out["mask_logits"] = out["mask_logits"] + (0.0 * z_rec).to(dtype=out["mask_logits"].dtype)
    if mid_pred_iou is not None and "pred_iou" not in out:
        out["pred_iou"] = mid_pred_iou.permute(0, 2, 1).contiguous()  # [B, T, K]
    if mid_pred_occ is not None:
        out["pred_occ"] = mid_pred_occ.permute(0, 2, 1).contiguous()  # [B, T, K]
    if eff_valid is not None:
        out["valid_objects"] = eff_valid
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

    if update_objbank_state and str(getattr(self.config, "objbank_mode", "none")) != "none":
        _so_models._update_objbank_output(self.config, out, objbank_state, objbank_update_last_n)

    if return_aux and corr_aux_list:
        out["corr_aux"] = corr_aux_list
    return out


# =============================================================================
# 7. Public Patch / Unpatch / Toggle Entrypoints
# =============================================================================


def _iter_hyena_blocks(raw: nn.Module) -> list[nn.Module]:
    blocks = getattr(raw, "blocks", None)
    out: list[nn.Module] = []
    if isinstance(blocks, nn.ModuleList):
        for blk in blocks:
            orig = getattr(blk, "_orig_mod", blk)
            if getattr(orig, "kind", None) == "H":
                out.append(orig)
        return out
    seen: set[int] = set()
    for mod in raw.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if id(orig) in seen:
            continue
        if isinstance(orig, _so_models.VOSHybridBlock) and getattr(orig, "kind", None) == "H":
            seen.add(id(orig))
            out.append(orig)
    return out


def _sync_hyena_mixer_wrapper(h_blk: nn.Module) -> None:
    mixer = getattr(h_blk, "mixer", None)
    if not isinstance(mixer, _so_hnd.HyenaND3D):
        return
    need_wrap = bool(
        getattr(mixer, "_g1_save_qkv_spatial_installed", False)
        or getattr(mixer, "_g1_seam2_nvfp4_installed", False)
    )
    if need_wrap:
        mixer._g1_owner_blk_ref = weakref.ref(h_blk)
        _install_bound_method(mixer, "_forward_from_qkv", "_g1_bm_forward_from_qkv", _g1_hyena_forward_from_qkv)
    else:
        _uninstall_bound_method(
            mixer, "_forward_from_qkv", "_g1_bm_forward_from_qkv", _so_hnd.HyenaND3D._forward_from_qkv
        )
        mixer.__dict__.pop("_g1_owner_blk_ref", None)


def _g1_warm_upstream_lazy_inits() -> None:
    """Eagerly run upstream lazy one-time probes that take a `threading.Lock` (not Dynamo-traceable).

    `hyena_nvsubq_sm103.load_owned_fft2d_kernels()` (reached via `nvsubq_fft2d_eligible` inside the Hyena mixer)
    enters `with _OWNED_FFT2D_LOCK:` on its first call; if that first call happens under `torch.compile`
    (`fullgraph=True`) it is an unsupported-context-manager graph break. After one eager probe it returns the
    cached flag lock-free. Patchers always run eagerly, so warm it here.
    """
    if torch.compiler.is_compiling():
        return
    try:
        _so_nvsubq.has_owned_fft2d_ops()
    except Exception:
        pass


def patch_hyena_a_to_h_defer_out(model: nn.Module, *, enabled: bool = True) -> dict[str, Any]:
    """Deliverable 3: Enable `'H'` `forward_flat_registers_pending` + `A -> H` `defer_out` on `model`."""
    raw = _unwrap_model(model)
    _g1_warm_upstream_lazy_inits()
    flag = bool(enabled)
    h_blocks = _iter_hyena_blocks(raw)

    for h_blk in h_blocks:
        h_blk._g1_a_to_h_enabled = flag
        _install_bound_method(
            h_blk,
            "forward_flat_registers_pending",
            "_g1_bm_forward_flat_registers_pending",
            _g1_blk_forward_flat_registers_pending,
        )
        _install_bound_method(
            h_blk,
            "forward_flat_registers",
            "_g1_bm_forward_flat_registers",
            _g1_blk_forward_flat_registers,
        )

    patched_trunk = False
    if isinstance(raw, _so_models.CorrHyena4DV3):
        raw._g1_a_to_h_enabled = flag
        # Compose cleanly in BOTH orders with `patch_corrgdn2_with_alf` (`_alf_orig_forward`)!
        if hasattr(raw, "_alf_orig_forward"):
            cur_alf_orig = getattr(raw, "_alf_orig_forward")
            if not (isinstance(cur_alf_orig, _G1BoundMethod) and cur_alf_orig.fn is _g1_corrgdn2_forward):
                bm = _G1BoundMethod(_g1_corrgdn2_forward, raw, cur_alf_orig)
                raw._g1_bm_corrgdn2_forward = bm
                raw._alf_orig_forward = bm
        else:
            _install_bound_method(raw, "forward", "_g1_bm_corrgdn2_forward", _g1_corrgdn2_forward)
        patched_trunk = True

    return {
        "enabled": flag,
        "patched_h_blocks": len(h_blocks),
        "patched_corrgdn2_trunk": patched_trunk,
    }


def unpatch_hyena_a_to_h_defer_out(model: nn.Module) -> dict[str, Any]:
    """Cleanly remove `patch_hyena_a_to_h_defer_out` in any patch/unpatch order."""
    raw = _unwrap_model(model)
    h_blocks = _iter_hyena_blocks(raw)
    unpatched_h = 0
    for h_blk in h_blocks:
        h_blk.__dict__.pop("_g1_a_to_h_enabled", None)
        u1 = _uninstall_bound_method(
            h_blk,
            "forward_flat_registers_pending",
            "_g1_bm_forward_flat_registers_pending",
            _so_models.VOSHybridBlock.forward_flat_registers_pending,
        )
        u2 = _uninstall_bound_method(
            h_blk,
            "forward_flat_registers",
            "_g1_bm_forward_flat_registers",
            _so_models.VOSHybridBlock.forward_flat_registers,
        )
        if u1 or u2:
            unpatched_h += 1

    unpatched_trunk = False
    if isinstance(raw, _so_models.CorrHyena4DV3):
        raw.__dict__.pop("_g1_a_to_h_enabled", None)
        bm = raw.__dict__.get("_g1_bm_corrgdn2_forward", None)
        if isinstance(bm, _G1BoundMethod) and getattr(raw, "_alf_orig_forward", None) is bm:
            raw.__dict__.pop("_g1_bm_corrgdn2_forward", None)
            raw._alf_orig_forward = bm.orig_callable
            unpatched_trunk = True
        else:
            unpatched_trunk = _uninstall_bound_method(
                raw, "forward", "_g1_bm_corrgdn2_forward", _so_models.CorrHyena4DV3.forward
            )

    return {"unpatched_h_blocks": unpatched_h, "unpatched_corrgdn2_trunk": unpatched_trunk}


def patch_hyena_seam1_save_qkv_spatial(model: nn.Module, *, save_qkv_spatial: bool = True) -> dict[str, Any]:
    """Deliverable 4a: Enable Seam-1 `(qs, ks, vs)` save (skipping backward `dw2d_3stream` recompute)."""
    raw = _unwrap_model(model)
    _g1_warm_upstream_lazy_inits()
    flag = bool(save_qkv_spatial)
    h_blocks = _iter_hyena_blocks(raw)
    count = 0
    for h_blk in h_blocks:
        mixer = getattr(h_blk, "mixer", None)
        if isinstance(mixer, _so_hnd.HyenaND3D):
            mixer._g1_save_qkv_spatial_installed = True
            mixer._g1_save_qkv_spatial = flag
            _sync_hyena_mixer_wrapper(h_blk)
            count += 1
    return {"save_qkv_spatial": flag, "patched_hyena_mixers": count}


def set_hyena_seam1_save_qkv_spatial(model: nn.Module, save_qkv_spatial: bool) -> int:
    """Toggle `save_qkv_spatial` dynamically on an already-patched model (`0` recompiles)."""
    raw = _unwrap_model(model)
    flag = bool(save_qkv_spatial)
    count = 0
    for h_blk in _iter_hyena_blocks(raw):
        mixer = getattr(h_blk, "mixer", None)
        if isinstance(mixer, _so_hnd.HyenaND3D) and hasattr(mixer, "_g1_save_qkv_spatial"):
            mixer._g1_save_qkv_spatial = flag
            count += 1
    return count


def unpatch_hyena_seam1_save_qkv_spatial(model: nn.Module) -> dict[str, Any]:
    """Cleanly remove `patch_hyena_seam1_save_qkv_spatial`."""
    raw = _unwrap_model(model)
    count = 0
    for h_blk in _iter_hyena_blocks(raw):
        mixer = getattr(h_blk, "mixer", None)
        if isinstance(mixer, _so_hnd.HyenaND3D):
            was_in = bool(mixer.__dict__.pop("_g1_save_qkv_spatial_installed", False))
            mixer.__dict__.pop("_g1_save_qkv_spatial", None)
            _sync_hyena_mixer_wrapper(h_blk)
            if was_in:
                count += 1
    return {"unpatched_hyena_mixers": count}


def patch_hyena_seam2_nvfp4_rht(model: nn.Module, *, enabled: bool = True) -> dict[str, Any]:
    """Deliverable 4b: Enable fused Seam-2 `conv1d_t + outer_gate + RMSNorm -> NVFP4 RHT` on interior `'H'` blocks."""
    raw = _unwrap_model(model)
    _g1_warm_upstream_lazy_inits()
    flag = bool(enabled)
    h_blocks = _iter_hyena_blocks(raw)
    count = 0
    for h_blk in h_blocks:
        mixer = getattr(h_blk, "mixer", None)
        if isinstance(mixer, _so_hnd.HyenaND3D):
            h_blk._g1_seam2_nvfp4_enabled = flag
            _install_bound_method(h_blk, "_make_q1_wo_fn", "_g1_bm_make_q1_wo_fn", _g1_blk_make_q1_wo_fn)
            mixer._g1_seam2_nvfp4_installed = True
            mixer._g1_seam2_nvfp4_enabled = flag
            _sync_hyena_mixer_wrapper(h_blk)
            count += 1
    return {"enabled": flag, "patched_hyena_blocks": count}


def set_hyena_seam2_nvfp4_rht_enabled(model: nn.Module, enabled: bool) -> int:
    """Toggle fused Seam-2 NVFP4 RHT dynamically (`0` recompiles)."""
    raw = _unwrap_model(model)
    flag = bool(enabled)
    count = 0
    for h_blk in _iter_hyena_blocks(raw):
        mixer = getattr(h_blk, "mixer", None)
        if isinstance(mixer, _so_hnd.HyenaND3D) and hasattr(mixer, "_g1_seam2_nvfp4_enabled"):
            h_blk._g1_seam2_nvfp4_enabled = flag
            mixer._g1_seam2_nvfp4_enabled = flag
            count += 1
    return count


def unpatch_hyena_seam2_nvfp4_rht(model: nn.Module) -> dict[str, Any]:
    """Cleanly remove `patch_hyena_seam2_nvfp4_rht`."""
    raw = _unwrap_model(model)
    count = 0
    for h_blk in _iter_hyena_blocks(raw):
        h_blk.__dict__.pop("_g1_seam2_nvfp4_enabled", None)
        _uninstall_bound_method(
            h_blk, "_make_q1_wo_fn", "_g1_bm_make_q1_wo_fn", _so_models.VOSHybridBlock._make_q1_wo_fn
        )
        mixer = getattr(h_blk, "mixer", None)
        if isinstance(mixer, _so_hnd.HyenaND3D):
            was_in = bool(mixer.__dict__.pop("_g1_seam2_nvfp4_installed", False))
            mixer.__dict__.pop("_g1_seam2_nvfp4_enabled", None)
            _sync_hyena_mixer_wrapper(h_blk)
            if was_in:
                count += 1
    return {"unpatched_hyena_blocks": count}


def patch_walnut_h4k4_g1_fusions(
    model: nn.Module,
    *,
    enable_a_to_h_defer_out: bool = True,
    save_qkv_spatial: bool = True,
    enable_seam2_nvfp4_rht: bool = True,
) -> dict[str, Any]:
    """1-call composable patcher applying Task G1 Parts 3, 4a, and 4b onto `CorrHyena4DV3` (`4H:4A`)."""
    rep: dict[str, Any] = {}
    if enable_a_to_h_defer_out:
        rep["a_to_h_defer_out"] = patch_hyena_a_to_h_defer_out(model, enabled=True)
    if save_qkv_spatial:
        rep["seam1_save_qkv_spatial"] = patch_hyena_seam1_save_qkv_spatial(model, save_qkv_spatial=True)
    if enable_seam2_nvfp4_rht:
        rep["seam2_nvfp4_rht"] = patch_hyena_seam2_nvfp4_rht(model, enabled=True)
    return rep


def unpatch_walnut_h4k4_g1_fusions(model: nn.Module) -> dict[str, Any]:
    """1-call reversible unpatcher restoring `model` cleanly."""
    return {
        "seam2_nvfp4_rht": unpatch_hyena_seam2_nvfp4_rht(model),
        "seam1_save_qkv_spatial": unpatch_hyena_seam1_save_qkv_spatial(model),
        "a_to_h_defer_out": unpatch_hyena_a_to_h_defer_out(model),
    }


__all__ = [
    "clear_g1_caches",
    "fused_drop_prefix_5d",
    "fused_hyena_pack_prefix_out",
    "fused_hyena_split_prefix_pending",
    "get_g1_compiled_kernels",
    "hyena_q3_post_fft_nvfp4_wo_bhl",
    "hyena_q3_post_fft_nvfp4_wo_btchw",
    "hyena_q3_pre_fft_bhl_g1",
    "hyena_q3_pre_fft_btchw_g1",
    "patch_hyena_a_to_h_defer_out",
    "patch_hyena_seam1_save_qkv_spatial",
    "patch_hyena_seam2_nvfp4_rht",
    "patch_walnut_h4k4_g1_fusions",
    "set_hyena_seam1_save_qkv_spatial",
    "set_hyena_seam2_nvfp4_rht_enabled",
    "unpatch_hyena_a_to_h_defer_out",
    "unpatch_hyena_seam1_save_qkv_spatial",
    "unpatch_hyena_seam2_nvfp4_rht",
    "unpatch_walnut_h4k4_g1_fusions",
]
