#!/usr/bin/env python3
"""Track G26-A: 1024^2 `% 128`-KV-Padded cuDNN 9.26 FP8-SDPA BWD + Zero-Atomic S15 Prep/Guard + AsymKV Fusions (sm_103a).

Targets identified from the Phase-1 `G26-2` production `1024:16, mbs=2, ga=2` (`full_g25`) X-ray (#3012 / #3015 / #3016 §1 / #3017):

1. **Deliverable 1 — Unpadded FWD + `% 128`-Zero-Padded KV `cuDNN 9.26` FP8-SDPA Backward (`-45 to -50 ms/step` @ `1024:16`):**
   * At `1024^2 x T=16`, the `+8` register tokens set `L_q = 65,544` and `L_kv = 19,464` (`19464 % 128 == 8`; at `T=8`,
     `L_kv = 11,272`, `11272 % 128 == 8`).  While `cuDNN 9.26` `sm100_flash_fprop_f8` runs at `~2.9 PF/s` (`57.0 ms/step`)
     with zero alignment penalty, `sm100_flash_bprop_f8` (`TILE_N=128`) drops onto a bounds-predicated inner loop costing
     `+45..50 ms/step` at `T=16` (`254-258 ms -> 207.6 ms`) and `+12.8 ms/step` at `T=8` (`69.1 -> 56.4 ms`).
   * Step-0 pilot (`PILOT_ABLATIONS["step0_cudnn_padmask_vs_zeropad_8x_ms"]`) proved native `cuDNN` `PaddingMaskNode`
     re-enables inner-loop mask predicates (`233.48 ms`), whereas **Unpadded Contiguous FWD (`65544 x 19464`, `57.02 ms`)
     + `% 128`-Zero-Padded KV 20-Node BWD (`65544 x 19584`, `207.64 ms`)** achieves **`torch.equal == True` (`0.0` diff)**
     on `(O, LSE, dQ, dK, dV)` because current-step `dS` scale comes from the delayed `ds_ring` and `K_pad = V_pad = 0`
     annihilates padded key contributions (`cvt.rn.satfinite.e4m3x2.f32` stays NaN-free & bitwise exact even at `LSE = -100`).
   * Implements `@bug-hunter` `#3017`'s exact zero-cost, zero-host-sync `pad_amax` + `min(LSE) < 1.0` guard:
     `_g26_do_quant_kvpad_partials_kernel` computes exact quantized `D_i = sum_d(dO_fp8_{i,d} * O_{i,d}) * s_do` and
     `pad_amax = max_{i < L_q} |sm_scale * exp(-clamp(LSE_i, -80, 80)) * D_i|` + `bad_lse = any(!(LSE_i >= 1.0))` in the
     same pass that quantizes `dO -> do_fp8` and pads `(k_fp8, v_fp8) -> % 128`; `_g26_ds_observe_guarded_kernel` updates
     `ds_ring` iff `(bad_lse == 0) & (amax_dS_reported > pad_amax * (1 + 1e-5))`, preventing `ds_ring` inflation even on
     adversarial all-negative-logit rows (`s_max < 0` with `LSE > 1`).

2. **Deliverable 2 — Zero-Atomic Coalesced `S15` `dO_quant` + `<128`-Reg `4 CTA/SM` Split `Q / KV prep_bwd` (`~-3.5 ms/step`):**
   * Replaces `S15`'s 30-reg `24%`-HBM3e 1D `dO` quantizer (`1.73 ms`) and monolithic `249`-reg `1 CTA/SM`
     `_s15_fa3d_qkv_prep_bwd_kernel` (`5.91 ms`) with `div64`-free, zero-atomic, `maxnreg=128` (`4 CTAs/SM`) split
     `_g26_fa3d_q_prep_bwd_kernel` (in-place on contiguous `dq_sdpa.transpose(1, 2)`, saving `537 MB` transient VRAM)
     and `_g26_fa3d_kv_prep_bwd_kernel` (fusing `return_kv` `dk_ext`/`dv_ext` accumulation and strided `KV-pad128` gather).

3. **Deliverable 3 — `'A'`-Block & Native `FlashAttention3D(asym_kv_pool=True)` AsymKV Fusions (`-3.2 to -7.0 ms/step`):**
   * `G23-A` (`mxfp8` active): resolves the `compile_stem` Priority-5b `_BoundPatchedMethod` `norm1` & `_W13BoundMethod`
     `wo` false-positive custom-forward bailouts on `'A'` blocks (`blocks[2, 3, 6, 7]`, preserving user-hook opt-out) to
     activate `Wave-13` `128x128` Gluon TMA `_W13AsymKVMXFP8Fn` + `_W13BHLDOutProjMXFP8Fn` (`-3.21 ms/step`, `0.0` fwd diff),
     plus standalone `FlashAttention3D(asym_kv_pool=True)` `1x` shared `x_kv` TMA MXFP8 quant + 1-pass `unpool_add3` BWD.
   * `Pure-BF16` (`bf16_fp8sdpa` & BF16 cooldown): fuses `(Add+)RMSNorm1 + int32 AsymKV Pool` FWD (`0.0` bitwise exact)
     and `beta=1 addmm` `dkv_h` + 1-pass `RMSNorm1 + AsymKV Unpool + dQ + d_xsum` BWD (`5` HBM passes -> `1`, `-6+ ms/step`).

Public API:
    handle = install_g26a(model)          # refcounted, reversible, buried-safe, per-model isolated
    uninstall_g26a(model)                 # or handle.uninstall() / `with install_g26a(model): ...`
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import math
import threading
import types
import weakref
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

from second_opt.model import RMSNorm as _VOSRMSNorm
from second_opt.vos.attention_3d import FlashAttention3D
from second_opt.vos.fp8_linear import FP8Linear
from second_opt.vos.models import VOSHybridBlock

from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe as _cudnn_probe
from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as _s15
from gb300_speedup_lab.fp8_trunk import gen9_q1_v2_mxfp8_fast as _g9
from gb300_speedup_lab.fp8_trunk import gluon_mxfp8_s15c_sm103 as _w13
from gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8 import FusedAsymKVFlashAttention3D

TOUCHED: tuple[str, ...] = (
    "g26_1024_fp8sdpa_bwd_pad128_sm103.py",
    "tests/test_g26_1024_fp8sdpa_bwd_pad128_sm103.py",
)

PILOT_ABLATIONS: dict[str, Any] = {
    "step0_cudnn_padmask_vs_zeropad_8x_ms": {
        "unpadded_65544x19464_bwd_ms": 254.00,
        "cudnn_padmask_2d_65664x19584_bwd_ms": 233.48,
        "cudnn_padmask_1d_kv_65544x19584_bwd_ms": 385.71,
        "zero_pad128_65664x19584_20node_bwd_ms": 208.09,
        "zero_kvpad128_65544x19584_20node_bwd_ms": 207.64,
        "decision": (
            "cuDNN PaddingMaskNode re-enables inner-loop mask predicates (+25.8 ms/step slower); "
            "unpadded contiguous FWD (57.02 ms) + KV-%128 zero-padded 20-node BWD (207.64 ms) is bitwise exact "
            "(torch.equal == True on O, LSE, dQ, dK, dV even down to LSE=-100) and saves +4.53 ms vs batch-strided FWD."
        ),
    },
    "w13_tma_asymkv_unblock_4blocks_ga2_ms": {
        "s14_fallback_ms": 374.20,
        "w13_tma_unpacked_kv_ms": 370.99,
        "w13_tma_packed_kv_ms": 371.64,
        "decision": "Unpacked KV Wave-13 TMA (`use_packed_asym=False`) + BHLD wo wins by -3.21 ms (`0.0` fwd diff).",
    },
    "rule2_pilot_4attn_blocks_1024_16_mbs2_ga2": {
        "bf16_fp8sdpa_base_ms": 383.92,
        "bf16_fp8sdpa_g26a_ms": 335.28,
        "bf16_fp8sdpa_delta_ms": -48.64,
        "mxfp8_nvfp4mlp_fp8sdpa_base_ms": 372.54,
        "mxfp8_nvfp4mlp_fp8sdpa_g26a_ms": 324.88,
        "mxfp8_nvfp4mlp_fp8sdpa_delta_ms": -47.66,
        "ptx_spills_O3_and_RA2_bytes": 0,
        "ptx_atomics_div64_divbarriers": 0,
    },
}

_MAX_TRITON_ELEMS: int = (1 << 31) - 256
_PAD_AMAX_REL_EPS: float = 1e-5
_MIN_SAFE_OBS_LSE: float = 1.0
_SUPPORTED_ASYM_C: frozenset[int] = frozenset({128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096})
_SM_CACHE: dict[int, int] = {}
_EMPTY_SENTINELS: dict[tuple[str, int | None, torch.dtype], torch.Tensor] = {}
_G26_W13_HW_CACHE: dict[int, bool] = {}
_ORIG_W13_IS_AVAIL = _w13.is_wave13_mxfp8_sm103_available


def _is_w13_mxfp8_hw_available(device: torch.device) -> bool:
    """FakeTensor- and Dynamo-`fullgraph=True`-safe Blackwell Wave-13 MXFP8 hardware check (`#3069` [P1-1b], [P1-2c])."""
    if _w13.is_wave13_mxfp8_sm103_available is not _ORIG_W13_IS_AVAIL:
        return bool(_w13.is_wave13_mxfp8_sm103_available(device))
    if device.type != "cuda" or (not _HAS_TRITON) or (not getattr(_w13, "_HAS_GLUON", False)):
        return False
    if not torch.cuda.is_available():
        return False
    idx = 0 if device.index is None else int(device.index)
    cached = _G26_W13_HW_CACHE.get(idx)
    if cached is not None:
        return cached
    if idx < 0 or idx >= int(torch.cuda.device_count()):
        return False
    maj, _min = torch.cuda.get_device_capability(idx)
    ok = bool(maj >= 10)
    _G26_W13_HW_CACHE[idx] = ok
    return ok


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in TOUCHED if (_HERE / f).exists()}


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align_up_128(n: int) -> int:
    return ((int(n) + 127) // 128) * 128


def _next_pow2(n: int) -> int:
    v = max(1, int(n))
    return 1 << (v - 1).bit_length()


def _num_sms(dev: torch.device) -> int:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 152
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    s = _SM_CACHE.get(idx)
    if s is None:
        s = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        if not torch.compiler.is_compiling() and not _s15._s15_is_capturing(dev):
            _SM_CACHE[idx] = s
    return s


def _resolve_compute_dtype(x: torch.Tensor) -> torch.dtype:
    if x.dtype == torch.float64:
        return torch.float64
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    if x.device.type == "cpu" and torch.is_autocast_enabled("cpu"):
        return torch.get_autocast_dtype("cpu")
    return x.dtype


def _cast_ac_fp(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    if t.is_floating_point() and t.dtype != torch.float64 and t.dtype != dt:
        if t.dtype in (torch.float16, torch.bfloat16, torch.float32):
            return t.to(dtype=dt)
    return t


@contextlib.contextmanager
def _disable_all_autocast():
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
        yield


def _mat_triton(t: torch.Tensor) -> torch.Tensor:
    """Materialize `ZeroTensor` (`data_ptr() == 0`), `is_neg()`, or `is_conj()` strictly inside opaque custom ops."""
    if t.numel() > 0 and (
        torch._is_zerotensor(t)
        or t.is_neg()
        or t.is_conj()
        or ((not torch.compiler.is_compiling()) and (not _s15._s15_is_fake_or_meta(t)) and t.data_ptr() == 0)
    ):
        return t.resolve_conj().resolve_neg().clone(memory_format=torch.contiguous_format)
    return t


def _contig_mat(t: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    t = _mat_triton(t)
    if dtype is not None and t.dtype != dtype:
        return t.to(dtype=dtype).contiguous()
    return t if t.is_contiguous() else t.contiguous()


def _empty_sentinel(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if (
        torch.compiler.is_compiling()
        or device.type != "cuda"
        or torch._C._len_torch_dispatch_stack() > 0
        or torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is not None
        or _s15._s15_is_capturing(device)
    ):
        return torch.empty((0,), device=device, dtype=dtype)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (device.type, int(idx), dtype)
    t = _EMPTY_SENTINELS.get(key)
    if t is None or type(t) is not torch.Tensor:
        with torch.inference_mode(False):
            t = torch.empty((0,), device=torch.device("cuda", int(idx)), dtype=dtype)
        _EMPTY_SENTINELS[key] = t
    return t


def _has_any_hooks(mod: nn.Module | None) -> bool:
    if mod is None:
        return False
    return bool(
        getattr(mod, "_forward_pre_hooks", None)
        or getattr(mod, "_forward_hooks", None)
        or getattr(mod, "_backward_pre_hooks", None)
        or getattr(mod, "_backward_hooks", None)
        or getattr(nn.modules.module, "_global_forward_pre_hooks", None)
        or getattr(nn.modules.module, "_global_forward_hooks", None)
        or getattr(nn.modules.module, "_global_backward_pre_hooks", None)
        or getattr(nn.modules.module, "_global_backward_hooks", None)
    )


def _is_5b_rmsnorm_only(norm_mod: nn.Module) -> bool:
    """True iff `norm_mod` is `_VOSRMSNorm` with no user hooks/overrides and either unpatched or patched solely by lab `5b`."""
    if (
        not isinstance(norm_mod, _VOSRMSNorm)
        or type(norm_mod).forward is not _VOSRMSNorm.forward
        or getattr(type(norm_mod), "add_norm", None) is not getattr(_VOSRMSNorm, "add_norm", None)
    ):
        return False
    if _has_any_hooks(norm_mod):
        return False
    if "forward" not in norm_mod.__dict__ and "add_norm" not in norm_mod.__dict__:
        return True
    orig_map = norm_mod.__dict__.get("_gb300_5b_orig_methods")
    if not isinstance(orig_map, dict):
        return False
    for k in ("forward", "add_norm"):
        if k in norm_mod.__dict__:
            fn_obj = norm_mod.__dict__[k]
            if type(fn_obj).__name__ != "_BoundPatchedMethod":
                return False
            if k in orig_map and orig_map[k] is not None:
                # 5b saved a pre-existing instance override -> treat as custom
                prev = orig_map[k]
                if getattr(prev, "__func__", prev) is not getattr(_VOSRMSNorm, k):
                    return False
    return True


_ORIG_FP8_LINEAR_FWD = FP8Linear.forward
_ORIG_NN_LINEAR_FWD = nn.Linear.forward


def _is_standard_linear(lin: Any) -> bool:
    """True iff `lin` is `nn.Linear` / `FP8Linear` with `bias is None`, no hooks, and no user-custom `forward`."""
    if not isinstance(lin, nn.Linear) or lin.bias is not None or _has_any_hooks(lin):
        return False
    cls_fwd = _ORIG_FP8_LINEAR_FWD if isinstance(lin, FP8Linear) else _ORIG_NN_LINEAR_FWD
    return not _w13._w13_has_custom_forward(lin, cls_fwd)


# =============================================================================
# 1. Zero-Atomic, Zero-Spill, `div64`-Free `sm_103a` Triton Kernels (`maxnreg=128`)
# =============================================================================

if _HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "BH_rt",
            "ctas_per_bh_do",
            "bh_step_do",
            "ctas_per_bh_kv",
            "bh_step_kv",
            "n_ctas_do",
            "hr_do",
            "sm_abs",
        ]
    )
    def _g26_do_quant_kvpad_partials_kernel(
        do_ptr,          # [B, L_q, H, 128] (BLHD) or [B, H, L_q, 128] (BHLD) bf16/fp16 contiguous
        o_ptr,           # matching layout bf16/fp16 contiguous
        stats_ptr,       # [B * H, L_q] f32 contiguous
        ring_ptr,        # [>=4, 6] int32 scale ring snapshot (reads slot 4 of site 3)
        do_fp8_ptr,      # matching layout fp8e4m3 output
        k_src_ptr,       # [B, L_kv, H, 128] or [B, H, L_kv, 128] uint8 view of fp8e4m3
        v_src_ptr,       # matching layout uint8 view of fp8e4m3
        k_pad_ptr,       # [B, L_kv_pad, H, 128] or [B, H, L_kv_pad, 128] uint8 view of fp8e4m3
        v_pad_ptr,       # matching layout uint8 view of fp8e4m3
        part_ptr,        # [n_ctas_do, 3] int32: [do_amax_bits, pad_amax_bits, bad_lse_flag] (0 atomics!)
        BH_rt,
        L_q,
        H_rt,
        L_kv,
        L_kv_pad,
        ctas_per_bh_do,
        bh_step_do,
        ctas_per_bh_kv,
        bh_step_kv,
        n_ctas_do,
        hr_do,
        sm_abs,
        BLOCK_L: tl.constexpr,
        IS_BLHD: tl.constexpr,
        COMPUTE_GUARD: tl.constexpr,
        DO_KV_PAD: tl.constexpr,
    ):
        """1-Launch Zero-Atomic, Zero-Inner-Div Vectorized `[BLOCK_L, 128]` `dO -> FP8` + `#3017` Guard + `KV % 128` Pad."""
        pid = tl.program_id(0)
        d_offs = tl.arange(0, 128).to(tl.int64)
        l_local = tl.arange(0, BLOCK_L)

        if pid < n_ctas_do:
            raw_i = tl.load(ring_ptr + 3 * 6 + 4)
            amax_do = tl.maximum(
                tl.where(
                    (raw_i > 0) & (raw_i < 0x7F800000),
                    tl.minimum(tl.cast(raw_i, tl.float32, bitcast=True) * hr_do, 3.0e38),
                    0.5,
                ),
                1e-12,
            )
            s_do = amax_do * (1.0 / 448.0)
            inv_s_do = 448.0 / amax_do

            pid_u = tl.cast(pid, tl.uint32)
            cpbh_u = tl.cast(ctas_per_bh_do, tl.uint32)
            h_u32 = tl.cast(H_rt, tl.uint32)
            bh_start = tl.cast(pid_u // cpbh_u, tl.int32)
            l_cta = tl.cast(pid_u % cpbh_u, tl.int32)
            step_l = ctas_per_bh_do * BLOCK_L
            lq_i64 = tl.cast(L_q, tl.int64)
            h_i64 = tl.cast(H_rt, tl.int64)
            row_l_stride = (h_i64 * 128) if IS_BLHD else tl.full((), 128, dtype=tl.int64)

            local_do_max = tl.full((), 0.0, dtype=tl.float32)
            local_pad_max = tl.full((), 0.0, dtype=tl.float32)
            local_bad_lse = tl.full((), 0, dtype=tl.int32)

            for bh in tl.range(bh_start, BH_rt, bh_step_do, num_stages=1):
                bh_i64 = tl.cast(bh, tl.int64)
                if IS_BLHD:
                    bh_u = tl.cast(bh, tl.uint32)
                    b_i64 = tl.cast(bh_u // h_u32, tl.int64)
                    h_c64 = tl.cast(bh_u % h_u32, tl.int64)
                    row_bh_base = (b_i64 * lq_i64 * h_i64 + h_c64) * 128
                else:
                    row_bh_base = bh_i64 * lq_i64 * 128
                st_bh_base = stats_ptr + bh_i64 * lq_i64

                for l0 in tl.range(l_cta * BLOCK_L, L_q, step_l, num_stages=1):
                    l_offs = l0 + l_local
                    lm = l_offs < L_q
                    elem_offs = row_bh_base + l_offs[:, None].to(tl.int64) * row_l_stride + d_offs[None, :]

                    do_v = tl.load(
                        do_ptr + elem_offs, mask=lm[:, None], other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                    ado = tl.abs(do_v)
                    ado = tl.where(lm[:, None] & (ado <= 3.4e38), ado, 0.0)
                    local_do_max = tl.maximum(local_do_max, tl.max(ado))

                    do_q = tl.clamp(do_v * inv_s_do, -448.0, 448.0).to(tl.float8e4nv)
                    tl.store(do_fp8_ptr + elem_offs, do_q, mask=lm[:, None], eviction_policy="evict_first")

                    if COMPUTE_GUARD:
                        o_v = tl.load(
                            o_ptr + elem_offs, mask=lm[:, None], other=0.0, eviction_policy="evict_first"
                        ).to(tl.float32)
                        d_sum = tl.sum(do_q.to(tl.float32) * o_v, axis=1) * s_do
                        lse = tl.load(st_bh_base + l_offs.to(tl.int64), mask=lm, other=80.0).to(tl.float32)
                        bad_m = lm & (~(lse >= 1.0))
                        # cuDNN `sm100_flash_bprop_f8` folds `448 = E4M3_MAX` into `exp2(-LSE * log2e + log2(448))`,
                        # overflowing FP32 below `-(88.722839 - ln(448)) = -82.618`; `-75.0` gives a +7.6-neper margin.
                        ovf_m = lm & (lse < -75.0) & (lse > -3.4e38)
                        row_fl = tl.where(ovf_m, 3, tl.where(bad_m, 1, 0))
                        local_bad_lse = local_bad_lse | tl.max(row_fl, axis=0)

                        lse_clean = tl.clamp(tl.where(lse == lse, lse, 80.0), -80.0, 80.0)
                        pad_ds = tl.where(lm, sm_abs * tl.exp(-lse_clean) * tl.abs(d_sum), 0.0)
                        pad_ds = tl.where(pad_ds <= 3.4e38, pad_ds, 0.0)
                        local_pad_max = tl.maximum(local_pad_max, tl.max(pad_ds, axis=0))

            p_off = pid * 3
            tl.store(part_ptr + p_off + 0, tl.cast(local_do_max, tl.int32, bitcast=True))
            tl.store(part_ptr + p_off + 1, tl.cast(local_pad_max, tl.int32, bitcast=True))
            tl.store(part_ptr + p_off + 2, local_bad_lse)
        elif DO_KV_PAD:
            kv_pid = tl.cast(pid - n_ctas_do, tl.uint32)
            cpbh_kv_u = tl.cast(ctas_per_bh_kv, tl.uint32)
            h_u32 = tl.cast(H_rt, tl.uint32)
            bh_start_kv = tl.cast(kv_pid // cpbh_kv_u, tl.int32)
            l_cta_kv = tl.cast(kv_pid % cpbh_kv_u, tl.int32)
            step_l_kv = ctas_per_bh_kv * BLOCK_L
            lkv_i64 = tl.cast(L_kv, tl.int64)
            lkvp_i64 = tl.cast(L_kv_pad, tl.int64)
            h_i64 = tl.cast(H_rt, tl.int64)
            kv_l_stride = (h_i64 * 128) if IS_BLHD else tl.full((), 128, dtype=tl.int64)

            for bh in tl.range(bh_start_kv, BH_rt, bh_step_kv, num_stages=1):
                bh_i64 = tl.cast(bh, tl.int64)
                if IS_BLHD:
                    bh_u = tl.cast(bh, tl.uint32)
                    b_i64 = tl.cast(bh_u // h_u32, tl.int64)
                    h_c64 = tl.cast(bh_u % h_u32, tl.int64)
                    src_bh_base = (b_i64 * lkv_i64 * h_i64 + h_c64) * 128
                    dst_bh_base = (b_i64 * lkvp_i64 * h_i64 + h_c64) * 128
                else:
                    src_bh_base = bh_i64 * lkv_i64 * 128
                    dst_bh_base = bh_i64 * lkvp_i64 * 128

                for l0 in tl.range(l_cta_kv * BLOCK_L, L_kv_pad, step_l_kv, num_stages=1):
                    l_offs = l0 + l_local
                    lm = l_offs < L_kv_pad
                    valid_l = lm & (l_offs < L_kv)
                    l_safe = tl.where(valid_l, l_offs, 0).to(tl.int64)
                    src_offs = src_bh_base + l_safe[:, None] * kv_l_stride + d_offs[None, :]
                    dst_offs = dst_bh_base + l_offs[:, None].to(tl.int64) * kv_l_stride + d_offs[None, :]
                    kv_k = tl.load(k_src_ptr + src_offs, mask=valid_l[:, None], other=0)
                    kv_v = tl.load(v_src_ptr + src_offs, mask=valid_l[:, None], other=0)
                    tl.store(k_pad_ptr + dst_offs, kv_k, mask=lm[:, None])
                    tl.store(v_pad_ptr + dst_offs, kv_v, mask=lm[:, None])

    @triton.jit(
        do_not_specialize=[
            "BH_rt",
            "ctas_per_bh_do",
            "bh_step_do",
            "ctas_per_bh_kv",
            "bh_step_kv",
            "n_ctas_do",
            "sm_abs",
        ]
    )
    def _g26_exact_guard_and_kvpad_partials_kernel(
        do_fp8_u8_ptr,   # [B, L_q, H, 128] or [B, H, L_q, 128] uint8 view of fp8e4m3
        o_ptr,           # matching layout bf16/fp16
        stats_ptr,       # [B * H, L_q] f32
        bwd_scales_ptr,  # [3] f32 (`bwd_scales[0] == s_do`)
        k_src_ptr,       # uint8 view of fp8e4m3
        v_src_ptr,       # uint8 view of fp8e4m3
        k_pad_ptr,       # uint8 view of fp8e4m3
        v_pad_ptr,       # uint8 view of fp8e4m3
        part_ptr,        # [n_ctas_do, 2] int32: [pad_amax_bits, bad_lse_flag]
        BH_rt,
        L_q,
        H_rt,
        L_kv,
        L_kv_pad,
        ctas_per_bh_do,
        bh_step_do,
        ctas_per_bh_kv,
        bh_step_kv,
        n_ctas_do,
        sm_abs,
        BLOCK_L: tl.constexpr,
        IS_BLHD: tl.constexpr,
        DO_KV_PAD: tl.constexpr,
    ):
        """Cold Step-0 / exact-quant companion: computes `#3017` `(pad_amax, bad_lse)` + `KV % 128` pad (`0` atomics)."""
        pid = tl.program_id(0)
        d_offs = tl.arange(0, 128).to(tl.int64)
        l_local = tl.arange(0, BLOCK_L)

        if pid < n_ctas_do:
            s_do = tl.load(bwd_scales_ptr + 0).to(tl.float32)
            pid_u = tl.cast(pid, tl.uint32)
            cpbh_u = tl.cast(ctas_per_bh_do, tl.uint32)
            h_u32 = tl.cast(H_rt, tl.uint32)
            bh_start = tl.cast(pid_u // cpbh_u, tl.int32)
            l_cta = tl.cast(pid_u % cpbh_u, tl.int32)
            step_l = ctas_per_bh_do * BLOCK_L
            lq_i64 = tl.cast(L_q, tl.int64)
            h_i64 = tl.cast(H_rt, tl.int64)
            row_l_stride = (h_i64 * 128) if IS_BLHD else tl.full((), 128, dtype=tl.int64)

            local_pad_max = tl.full((), 0.0, dtype=tl.float32)
            local_bad_lse = tl.full((), 0, dtype=tl.int32)

            for bh in tl.range(bh_start, BH_rt, bh_step_do, num_stages=1):
                bh_i64 = tl.cast(bh, tl.int64)
                if IS_BLHD:
                    bh_u = tl.cast(bh, tl.uint32)
                    b_i64 = tl.cast(bh_u // h_u32, tl.int64)
                    h_c64 = tl.cast(bh_u % h_u32, tl.int64)
                    row_bh_base = (b_i64 * lq_i64 * h_i64 + h_c64) * 128
                else:
                    row_bh_base = bh_i64 * lq_i64 * 128
                st_bh_base = stats_ptr + bh_i64 * lq_i64

                for l0 in tl.range(l_cta * BLOCK_L, L_q, step_l, num_stages=1):
                    l_offs = l0 + l_local
                    lm = l_offs < L_q
                    elem_offs = row_bh_base + l_offs[:, None].to(tl.int64) * row_l_stride + d_offs[None, :]

                    do_u8 = tl.load(
                        do_fp8_u8_ptr + elem_offs, mask=lm[:, None], other=0, eviction_policy="evict_first"
                    ).to(tl.uint8)
                    do_q = tl.cast(do_u8, tl.float8e4nv, bitcast=True).to(tl.float32)
                    o_v = tl.load(
                        o_ptr + elem_offs, mask=lm[:, None], other=0.0, eviction_policy="evict_first"
                    ).to(tl.float32)
                    d_sum = tl.sum(do_q * o_v, axis=1) * s_do
                    lse = tl.load(st_bh_base + l_offs.to(tl.int64), mask=lm, other=80.0).to(tl.float32)
                    bad_m = lm & (~(lse >= 1.0))
                    ovf_m = lm & (lse < -75.0) & (lse > -3.4e38)
                    row_fl = tl.where(ovf_m, 3, tl.where(bad_m, 1, 0))
                    local_bad_lse = local_bad_lse | tl.max(row_fl, axis=0)

                    lse_clean = tl.clamp(tl.where(lse == lse, lse, 80.0), -80.0, 80.0)
                    pad_ds = tl.where(lm, sm_abs * tl.exp(-lse_clean) * tl.abs(d_sum), 0.0)
                    pad_ds = tl.where(pad_ds <= 3.4e38, pad_ds, 0.0)
                    local_pad_max = tl.maximum(local_pad_max, tl.max(pad_ds, axis=0))

            p_off = pid * 2
            tl.store(part_ptr + p_off + 0, tl.cast(local_pad_max, tl.int32, bitcast=True))
            tl.store(part_ptr + p_off + 1, local_bad_lse)
        elif DO_KV_PAD:
            kv_pid = tl.cast(pid - n_ctas_do, tl.uint32)
            cpbh_kv_u = tl.cast(ctas_per_bh_kv, tl.uint32)
            h_u32 = tl.cast(H_rt, tl.uint32)
            bh_start_kv = tl.cast(kv_pid // cpbh_kv_u, tl.int32)
            l_cta_kv = tl.cast(kv_pid % cpbh_kv_u, tl.int32)
            step_l_kv = ctas_per_bh_kv * BLOCK_L
            lkv_i64 = tl.cast(L_kv, tl.int64)
            lkvp_i64 = tl.cast(L_kv_pad, tl.int64)
            h_i64 = tl.cast(H_rt, tl.int64)
            kv_l_stride = (h_i64 * 128) if IS_BLHD else tl.full((), 128, dtype=tl.int64)

            for bh in tl.range(bh_start_kv, BH_rt, bh_step_kv, num_stages=1):
                bh_i64 = tl.cast(bh, tl.int64)
                if IS_BLHD:
                    bh_u = tl.cast(bh, tl.uint32)
                    b_i64 = tl.cast(bh_u // h_u32, tl.int64)
                    h_c64 = tl.cast(bh_u % h_u32, tl.int64)
                    src_bh_base = (b_i64 * lkv_i64 * h_i64 + h_c64) * 128
                    dst_bh_base = (b_i64 * lkvp_i64 * h_i64 + h_c64) * 128
                else:
                    src_bh_base = bh_i64 * lkv_i64 * 128
                    dst_bh_base = bh_i64 * lkvp_i64 * 128

                for l0 in tl.range(l_cta_kv * BLOCK_L, L_kv_pad, step_l_kv, num_stages=1):
                    l_offs = l0 + l_local
                    lm = l_offs < L_kv_pad
                    valid_l = lm & (l_offs < L_kv)
                    l_safe = tl.where(valid_l, l_offs, 0).to(tl.int64)
                    src_offs = src_bh_base + l_safe[:, None] * kv_l_stride + d_offs[None, :]
                    dst_offs = dst_bh_base + l_offs[:, None].to(tl.int64) * kv_l_stride + d_offs[None, :]
                    kv_k = tl.load(k_src_ptr + src_offs, mask=valid_l[:, None], other=0)
                    kv_v = tl.load(v_src_ptr + src_offs, mask=valid_l[:, None], other=0)
                    tl.store(k_pad_ptr + dst_offs, kv_k, mask=lm[:, None])
                    tl.store(v_pad_ptr + dst_offs, kv_v, mask=lm[:, None])

    @triton.jit(
        do_not_specialize=[
            "n_ctas_do",
            "hr_do",
            "sm_ds_coef",
            "hr_ds",
            "ds_lo_coef",
            "ds_hi_coef",
        ]
    )
    def _g26_finalize_do_scales_and_guard_kernel(
        part_ptr,        # [n_ctas_do, 3] or [n_ctas_do, 2] int32
        ring_ptr,        # [>=4, 6] int32 scale ring snapshot
        ds_ring_ptr,     # [6] int32 or inline [5, 6] ring
        next_ring_ptr,   # [>=4, 6] int32 live ring
        qkv_scales_ptr,  # [4] f32 (`qkv_scales[3] == amax_v`)
        bwd_scales_ptr,  # [3] f32: [s_do, scale_dp, descale_dp]
        guard_out_ptr,   # [2] f32: [pad_amax, bad_lse_flag]
        n_ctas_do,
        hr_do,
        sm_ds_coef,
        hr_ds,
        ds_lo_coef,
        ds_hi_coef,
        BLOCK_P: tl.constexpr,
        WRITE_SCALES: tl.constexpr,
        UPDATE_NEXT: tl.constexpr,
        HAS_DS: tl.constexpr,
        INLINE_DS: tl.constexpr,
    ):
        """1-CTA Zero-Atomic Finalizer: reduces `part_ptr`, writes `bwd_scales` & `guard_out`, updates `SITE_DO` slot 5.

        Note: Zero-atomic `load/max/store` on `next_ring_ptr` / `ds_ring_ptr` assumes single-stream backward execution
        per `amax_ring` instance (matching PyTorch autograd's sequential backward stream per module).
        """
        offs = tl.arange(0, BLOCK_P)
        m = offs < n_ctas_do

        if WRITE_SCALES:
            do_bits = tl.load(part_ptr + offs * 3 + 0, mask=m, other=0)
            pad_bits = tl.load(part_ptr + offs * 3 + 1, mask=m, other=0)
            bad_i = tl.load(part_ptr + offs * 3 + 2, mask=m, other=0)

            max_do_bits = tl.max(do_bits, axis=0)
            max_pad_bits = tl.max(pad_bits, axis=0)
            any_bad = tl.max(bad_i, axis=0)

            raw_i = tl.load(ring_ptr + 3 * 6 + 4)
            amax_do = tl.maximum(
                tl.where(
                    (raw_i > 0) & (raw_i < 0x7F800000),
                    tl.minimum(tl.cast(raw_i, tl.float32, bitcast=True) * hr_do, 3.0e38),
                    0.5,
                ),
                1e-12,
            )
            s_do = amax_do * (1.0 / 448.0)
            amax_v = tl.load(qkv_scales_ptr + 3)
            c_ds = sm_ds_coef
            if HAS_DS:
                ds_off = (4 * 6 + 4) if INLINE_DS else 4
                raw_ds = tl.load(ds_ring_ptr + ds_off)
                c_obs = tl.minimum(tl.cast(raw_ds, tl.float32, bitcast=True) * hr_ds, 3.0e38)
                c_ds = tl.where(
                    (raw_ds > 0) & (raw_ds < 0x7F800000),
                    tl.minimum(tl.maximum(c_obs, ds_lo_coef), ds_hi_coef),
                    sm_ds_coef,
                )
            est_ds = tl.clamp(amax_do * amax_v * c_ds, 1e-20, 1e20)
            tl.store(bwd_scales_ptr + 0, s_do)
            tl.store(bwd_scales_ptr + 1, 448.0 / est_ds)
            tl.store(bwd_scales_ptr + 2, est_ds * (1.0 / 448.0))

            if UPDATE_NEXT:
                prev_nxt = tl.load(next_ring_ptr + 3 * 6 + 5)
                tl.store(next_ring_ptr + 3 * 6 + 5, tl.maximum(prev_nxt, max_do_bits))
        else:
            pad_bits = tl.load(part_ptr + offs * 2 + 0, mask=m, other=0)
            bad_i = tl.load(part_ptr + offs * 2 + 1, mask=m, other=0)
            max_pad_bits = tl.max(pad_bits, axis=0)
            any_bad = tl.max(bad_i, axis=0)

        tl.store(guard_out_ptr + 0, tl.cast(max_pad_bits, tl.float32, bitcast=True))
        tl.store(guard_out_ptr + 1, tl.where(any_bad >= 1, 1.0, 0.0))
        tl.store(guard_out_ptr + 2, tl.where(any_bad >= 2, 1.0, 0.0))

    @triton.jit(
        do_not_specialize=[
            "BH_rt",
            "H_rt",
            "L_q",
            "L_kv",
            "n_ctas",
            "q_sb",
            "q_sh",
            "q_sl",
            "k_sb",
            "k_sh",
            "k_sl",
            "v_sb",
            "v_sh",
            "v_sl",
            "o_sb",
            "o_sh",
            "o_sl",
            "do_sb",
            "do_sh",
            "do_sl",
            "dq_sb",
            "dq_sh",
            "dq_sl",
            "sm_scale",
        ]
    )
    def _g26_fixup_sub88_dq_rows_kernel(
        guard_ptr,       # [3] f32 (`guard_ptr[2] == 1.0` iff any row had `-3.4e38 < LSE < -75.0`)
        q_u8_ptr,        # [B, H, L_q, 128] uint8 view of fp8e4m3 (stride(-1) == 1)
        k_u8_ptr,        # [B, H, L_kv, 128] uint8 view of fp8e4m3
        v_u8_ptr,        # [B, H, L_kv, 128] uint8 view of fp8e4m3
        o_ptr,           # [B, H, L_q, 128] bf16/fp16
        do_u8_ptr,       # [B, H, L_q, 128] uint8 view of fp8e4m3
        stats_ptr,       # [B * H, L_q] contiguous f32 LSE
        qkv_scales_ptr,  # [4] f32: [descale_q, descale_k, descale_v, amax_v]
        bwd_scales_ptr,  # [3] f32: [descale_do, scale_ds, descale_ds]
        dq_ptr,          # [B, H, L_q, 128] bf16/fp16 in-place fixup output
        BH_rt,
        H_rt,
        L_q,
        L_kv,
        n_ctas,
        q_sb, q_sh, q_sl,
        k_sb, k_sh, k_sl,
        v_sb, v_sh, v_sl,
        o_sb, o_sh, o_sl,
        do_sb, do_sh, do_sl,
        dq_sb, dq_sh, dq_sl,
        sm_scale,
        BLOCK_SCAN: tl.constexpr,
    ):
        """1-Warp (`0` `bar.sync`, `0` SMEM) Zero-Host-Sync Exact Unpadded FP8-SDPA `dQ_i` Fixup (`#3063` [P1-2]).

        Exits on line 1 (`< 1.5 us`) on 100% of normal steps (`guard_ptr[2] == 0.0`); when active, recomputes only
        overflow rows (`-3.4e38 < LSE_i < -75.0`, covering cuDNN's `448 * exp(-LSE)` `-82.618` cutoff) over unpadded
        `0..L_kv`, preserving exact non-zero `dQ_i`.
        """
        if tl.load(guard_ptr + 2).to(tl.float32) == 0.0:
            return

        pid = tl.program_id(0)
        d_offs = tl.arange(0, 128).to(tl.int64)
        scan_offs = tl.arange(0, BLOCK_SCAN)

        s_q = tl.load(qkv_scales_ptr + 0).to(tl.float32)
        s_k = tl.load(qkv_scales_ptr + 1).to(tl.float32)
        s_v = tl.load(qkv_scales_ptr + 2).to(tl.float32)
        s_do = tl.load(bwd_scales_ptr + 0).to(tl.float32)
        sc_ds = tl.load(bwd_scales_ptr + 1).to(tl.float32)
        dsc_ds = tl.load(bwd_scales_ptr + 2).to(tl.float32)

        h_u32 = tl.cast(H_rt, tl.uint32)
        lq_i64 = tl.cast(L_q, tl.int64)
        q_sb64, q_sh64, q_sl64 = tl.cast(q_sb, tl.int64), tl.cast(q_sh, tl.int64), tl.cast(q_sl, tl.int64)
        k_sb64, k_sh64, k_sl64 = tl.cast(k_sb, tl.int64), tl.cast(k_sh, tl.int64), tl.cast(k_sl, tl.int64)
        v_sb64, v_sh64, v_sl64 = tl.cast(v_sb, tl.int64), tl.cast(v_sh, tl.int64), tl.cast(v_sl, tl.int64)
        o_sb64, o_sh64, o_sl64 = tl.cast(o_sb, tl.int64), tl.cast(o_sh, tl.int64), tl.cast(o_sl, tl.int64)
        do_sb64, do_sh64, do_sl64 = tl.cast(do_sb, tl.int64), tl.cast(do_sh, tl.int64), tl.cast(do_sl, tl.int64)
        dq_sb64, dq_sh64, dq_sl64 = tl.cast(dq_sb, tl.int64), tl.cast(dq_sh, tl.int64), tl.cast(dq_sl, tl.int64)

        for bh in tl.range(pid, BH_rt, n_ctas, num_stages=1):
            bh_u = tl.cast(bh, tl.uint32)
            b64 = tl.cast(bh_u // h_u32, tl.int64)
            h64 = tl.cast(bh_u % h_u32, tl.int64)
            st_base = stats_ptr + tl.cast(bh, tl.int64) * lq_i64
            q_bh = b64 * q_sb64 + h64 * q_sh64
            k_bh = b64 * k_sb64 + h64 * k_sh64
            v_bh = b64 * v_sb64 + h64 * v_sh64
            o_bh = b64 * o_sb64 + h64 * o_sh64
            do_bh = b64 * do_sb64 + h64 * do_sh64
            dq_bh = b64 * dq_sb64 + h64 * dq_sh64

            for l0 in tl.range(0, L_q, BLOCK_SCAN, num_stages=1):
                lo = l0 + scan_offs
                lm = lo < L_q
                lse_b = tl.load(st_base + lo.to(tl.int64), mask=lm, other=0.0).to(tl.float32)
                ovf_b = lm & (lse_b < -75.0) & (lse_b > -3.4e38)
                if tl.max(tl.where(ovf_b, 1, 0), axis=0) > 0:
                    l_end = tl.minimum(l0 + BLOCK_SCAN, L_q)
                    for i in tl.range(l0, l_end, num_stages=1):
                        i64 = tl.cast(i, tl.int64)
                        lse_i = tl.load(st_base + i64).to(tl.float32)
                        if (lse_i < -75.0) & (lse_i > -3.4e38):
                            # Only recompute rows where cuDNN `% 128`-padded BWD suffered `(+Inf) * (0 - D_i) = NaN`
                            # (`D_i != 0` rows are already 100% finite and bitwise `torch.equal` to unpadded cuDNN BWD,
                            # and genuine upstream `NaN`s in `q_f`, `o_i`, or `do_f` are preserved untouched).
                            # Descale AFTER `tl.sum` dot-product accumulation (`#3069` [P2-2]) so cancelling channels
                            # never overflow FP32 at extreme `descale = 2^60`, matching cuDNN's MMA-then-descale graph.
                            dq_cur = tl.load(dq_ptr + dq_bh + i64 * dq_sl64 + d_offs).to(tl.float32)
                            if tl.max(tl.where(dq_cur != dq_cur, 1, 0), axis=0) > 0:
                                q_u8 = tl.load(q_u8_ptr + q_bh + i64 * q_sl64 + d_offs).to(tl.uint8)
                                q_f = tl.cast(q_u8, tl.float8e4nv, bitcast=True).to(tl.float32)
                                o_i = tl.load(o_ptr + o_bh + i64 * o_sl64 + d_offs).to(tl.float32)
                                do_u8 = tl.load(do_u8_ptr + do_bh + i64 * do_sl64 + d_offs).to(tl.uint8)
                                do_f = tl.cast(do_u8, tl.float8e4nv, bitcast=True).to(tl.float32)
                                inp_bad = (q_f != q_f) | (o_i != o_i) | (do_f != do_f)
                                if tl.max(tl.where(inp_bad, 1, 0), axis=0) == 0:
                                    raw_do_o = tl.sum(do_f * o_i, axis=0)
                                    d_dot = tl.where(raw_do_o == 0.0, 0.0, raw_do_o * s_do)
                                    qk_prod = s_q * s_k
                                    dov_prod = s_do * s_v
                                    dq_acc = tl.zeros((128,), dtype=tl.float32)
                                    for j in tl.range(0, L_kv, num_stages=1):
                                        j64 = tl.cast(j, tl.int64)
                                        k_u8 = tl.load(k_u8_ptr + k_bh + j64 * k_sl64 + d_offs).to(tl.uint8)
                                        k_f = tl.cast(k_u8, tl.float8e4nv, bitcast=True).to(tl.float32)
                                        v_u8 = tl.load(v_u8_ptr + v_bh + j64 * v_sl64 + d_offs).to(tl.uint8)
                                        v_f = tl.cast(v_u8, tl.float8e4nv, bitcast=True).to(tl.float32)
                                        raw_qk = tl.sum(q_f * k_f, axis=0)
                                        s_ij = tl.where(raw_qk == 0.0, 0.0, (raw_qk * sm_scale) * qk_prod)
                                        p_ij = tl.exp(tl.minimum(s_ij - lse_i, 0.0))
                                        raw_dov = tl.sum(do_f * v_f, axis=0)
                                        dp_ij = tl.where(raw_dov == 0.0, 0.0, raw_dov * dov_prod)
                                        ds_f = p_ij * sm_scale * (dp_ij - d_dot) * sc_ds
                                        ds_c = tl.where(ds_f == ds_f, tl.clamp(ds_f, -448.0, 448.0), ds_f)
                                        ds_q = (ds_c + tl.zeros((128,), dtype=tl.float32)).to(tl.float8e4nv).to(tl.float32)
                                        dq_acc += ds_q * k_f
                                    dq_row = tl.where(dq_acc == 0.0, 0.0, (dq_acc * dsc_ds) * s_k)
                                    tl.store(dq_ptr + dq_bh + i64 * dq_sl64 + d_offs, dq_row)

    @triton.jit
    def _g26_ds_observe_guarded_kernel(
        amax_dp_ptr,     # [4] f32 (`amax_dp_ptr[0] == amax_dS`)
        bwd_scales_ptr,  # [3] f32 (`bwd_scales[0] == s_do`)
        qkv_scales_ptr,  # [4] f32 (`qkv_scales[3] == amax_v`)
        guard_ptr,       # [2] f32 (`[pad_amax, bad_lse_flag]`)
        ds_ring_ptr,     # [6] int32 side-table or [5, 6] inline ring
        pad_rel_mult,    # float: `1.0 + 1e-5`
        USE_PAD_GUARD: tl.constexpr,
        INLINE_DS: tl.constexpr,
    ):
        """1-CTA Zero-Atomic, Zero-Host-Sync `#3017` Guarded `dS` Ring Observer."""
        a_ds = tl.load(amax_dp_ptr + 0).to(tl.float32)
        denom = tl.load(bwd_scales_ptr + 0).to(tl.float32) * 448.0 * tl.load(qkv_scales_ptr + 3).to(tl.float32)
        denom_ok = (denom == denom) & (denom > 1e-30) & (denom < 3.0e38)
        a_ok = (a_ds == a_ds) & (a_ds > 0.0) & (a_ds < 3.0e38)
        if USE_PAD_GUARD:
            pad_amax = tl.load(guard_ptr + 0).to(tl.float32)
            bad_lse = tl.load(guard_ptr + 1).to(tl.float32)
            guard_ok = (bad_lse == 0.0) & (a_ds > pad_amax * pad_rel_mult)
        else:
            guard_ok = True
        c = a_ds / tl.where(denom_ok, denom, 1.0)
        ok = denom_ok & a_ok & guard_ok & (c == c) & (c > 0.0) & (c < 3.0e38)
        c_bits = tl.cast(tl.where(ok, c, 0.0), tl.int32, bitcast=True)
        slot_off = (4 * 6 + 5) if INLINE_DS else 5
        prev_bits = tl.load(ds_ring_ptr + slot_off)
        new_bits = tl.where(ok, tl.maximum(prev_bits, c_bits), prev_bits)
        tl.store(ds_ring_ptr + slot_off, new_bits)

    @triton.jit
    def _g26_fa3d_q_prep_bwd_kernel(
        q_in_ptr,        # [B, L_q, H, D] contiguous
        qw_ptr,          # [D]
        rstd_q_ptr,      # [B * L_q, H] f32
        cos_q_ptr,       # [L_q - R, HALF_D] f32
        sin_q_ptr,       # [L_q - R, HALF_D] f32
        dq_out_ptr,      # [B, L_q, H, D] strided (last stride == 1)
        dq_in_ptr,       # [B, L_q, H, D] contiguous (safe in-place `dq_in_ptr == dq_out_ptr`!)
        dqw_part_ptr,    # [n_bhc * n_ctas_q, D] f32 (zero-atomic deterministic!)
        dqo_sb, dqo_sl, dqo_sh,
        L_q,
        n_prefix,
        n_tiles_q,
        n_ctas_q,
        H: tl.constexpr,
        H_CHUNK: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        """`<128`-Reg (`4 CTAs/SM`), Zero-Atomic, `div64`-Free Persistent Q-Norm + RoPE Backward."""
        cta_id = tl.program_id(0)
        bhc = tl.program_id(1)
        H_GROUPS: tl.constexpr = H // H_CHUNK
        bhc_u = bhc.to(tl.uint32)
        b = (bhc_u // H_GROUPS).to(tl.int32)
        h_base = ((bhc_u % H_GROUPS) * H_CHUNK).to(tl.int32)

        D: tl.constexpr = 2 * HALF_D
        inv_D: tl.constexpr = 1.0 / float(D)
        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D
        l_local = tl.arange(0, BLOCK_L)

        if USE_Q_NORM:
            qw1 = tl.load(qw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
            qw2 = tl.load(qw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
        else:
            qw1 = tl.zeros((1, BLOCK_HD), dtype=tl.float32)
            qw2 = tl.zeros((1, BLOCK_HD), dtype=tl.float32)
        dqw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
        dqw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

        for t_idx in tl.range(cta_id, n_tiles_q, n_ctas_q, num_stages=1):
            l_offs = t_idx * BLOCK_L + l_local
            l_mask = l_offs < L_q
            mask_2d = l_mask[:, None] & d_mask[None, :]

            if USE_ROPE:
                rot_l = tl.maximum(l_offs - n_prefix, 0)
                rot_m = (l_offs >= n_prefix) & l_mask
                cs_offs = rot_l[:, None] * HALF_D + d_offs[None, :]
                cos_q = tl.load(cos_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                sin_q = tl.load(sin_q_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            else:
                cos_q = tl.zeros((BLOCK_L, BLOCK_HD), dtype=tl.float32)
                sin_q = tl.zeros((BLOCK_L, BLOCK_HD), dtype=tl.float32)

            row_b = b * L_q + l_offs
            for hc in tl.range(0, H_CHUNK, num_stages=1):
                h = h_base + hc
                dqo_base = (
                    b.to(tl.int64) * dqo_sb
                    + l_offs[:, None].to(tl.int64) * dqo_sl
                    + h.to(tl.int64) * dqo_sh
                    + d_offs[None, :].to(tl.int64)
                )
                dy1 = tl.load(dq_out_ptr + dqo_base, mask=mask_2d, other=0.0).to(tl.float32)
                dy2 = tl.load(dq_out_ptr + dqo_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)

                if USE_ROPE:
                    dn1 = dy1 * cos_q + dy2 * sin_q
                    dn2 = -dy1 * sin_q + dy2 * cos_q
                else:
                    dn1 = dy1
                    dn2 = dy2

                in_row_h = row_b * H + h
                in_base = (in_row_h[:, None] * D + d_offs[None, :]).to(tl.int64)
                if USE_Q_NORM:
                    x1 = tl.load(q_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                    x2 = tl.load(q_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                    rstd = tl.load(rstd_q_ptr + in_row_h.to(tl.int64), mask=l_mask, other=0.0).to(tl.float32)[:, None]
                    xh1 = x1 * rstd
                    xh2 = x2 * rstd
                    dqw1_acc += tl.sum(dn1 * xh1, axis=0)
                    dqw2_acc += tl.sum(dn2 * xh2, axis=0)
                    u1 = dn1 * qw1
                    u2 = dn2 * qw2
                    c_rms = tl.sum(u1 * xh1 + u2 * xh2, axis=1)[:, None] * inv_D
                    dx1 = rstd * (u1 - xh1 * c_rms)
                    dx2 = rstd * (u2 - xh2 * c_rms)
                else:
                    dx1 = dn1
                    dx2 = dn2

                tl.store(dq_in_ptr + in_base, dx1, mask=mask_2d)
                tl.store(dq_in_ptr + in_base + HALF_D, dx2, mask=mask_2d)

        if USE_Q_NORM:
            p_row = (bhc * n_ctas_q + cta_id) * D
            tl.store(dqw_part_ptr + p_row + d_offs, dqw1_acc, mask=d_mask)
            tl.store(dqw_part_ptr + p_row + HALF_D + d_offs, dqw2_acc, mask=d_mask)

    @triton.jit
    def _g26_fa3d_kv_prep_bwd_kernel(
        k_in_ptr,        # [B, L_kv, H, D] contiguous
        v_in_ptr,        # [B, L_kv, H, D] contiguous
        v0_ptr,          # [B, L_kv, H, D] contiguous
        kw_ptr,          # [D]
        v_logit_ptr,     # [H] f32
        rstd_k_ptr,      # [B * L_kv, H] f32
        cos_k_ptr,       # [L_kv - R, HALF_D] or [B, L_kv - R, HALF_D] f32
        sin_k_ptr,       # [L_kv - R, HALF_D] or [B, L_kv - R, HALF_D] f32
        dk_out_ptr,      # [B, L_kv, H, D] strided (e.g. zero-copy view of `dk_sdpa_pad[:, :, :L_kv]`)
        dv_out_ptr,      # [B, L_kv, H, D] strided (e.g. zero-copy view of `dv_sdpa_pad[:, :, :L_kv]`)
        dk_ext_ptr,      # [B, L_kv, H, D] contiguous (optional `return_kv` grad)
        dv_ext_ptr,      # [B, L_kv, H, D] contiguous (optional `return_kv` grad)
        dk_in_ptr,       # [B, L_kv, H, D] contiguous output
        dv_in_ptr,       # [B, L_kv, H, D] contiguous output
        dv0_ptr,         # [B, L_kv, H, D] contiguous output (when HAS_V0)
        dkw_part_ptr,    # [n_bhc * n_ctas_kv, D] f32
        dvlam_part_ptr,  # [B * n_ctas_kv, H] f32
        dko_sb, dko_sl, dko_sh,
        dvo_sb, dvo_sl, dvo_sh,
        L_kv,
        n_prefix,
        n_tiles_kv,
        n_ctas_kv,
        H: tl.constexpr,
        H_CHUNK: tl.constexpr,
        HALF_D: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        USE_ROPE: tl.constexpr,
        BATCHED_K_ROPE: tl.constexpr,
        HAS_V0: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
        HAS_DK_EXT: tl.constexpr,
        HAS_DV_EXT: tl.constexpr,
        COPY_V_PLAIN: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        """`<128`-Reg (`4 CTAs/SM`), Zero-Atomic, `div64`-Free Persistent K-Norm + RoPE + `v0_resid` + `dk/dv_ext` Bwd."""
        kv_cta = tl.program_id(0)
        bhc = tl.program_id(1)
        H_GROUPS: tl.constexpr = H // H_CHUNK
        bhc_u = bhc.to(tl.uint32)
        b = (bhc_u // H_GROUPS).to(tl.int32)
        h_base = ((bhc_u % H_GROUPS) * H_CHUNK).to(tl.int32)

        D: tl.constexpr = 2 * HALF_D
        inv_D: tl.constexpr = 1.0 / float(D)
        d_offs = tl.arange(0, BLOCK_HD)
        d_mask = d_offs < HALF_D
        l_local = tl.arange(0, BLOCK_L)

        if USE_K_NORM:
            kw1 = tl.load(kw_ptr + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
            kw2 = tl.load(kw_ptr + HALF_D + d_offs, mask=d_mask, other=1.0).to(tl.float32)[None, :]
        else:
            kw1 = tl.zeros((1, BLOCK_HD), dtype=tl.float32)
            kw2 = tl.zeros((1, BLOCK_HD), dtype=tl.float32)
        dkw1_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)
        dkw2_acc = tl.zeros((BLOCK_HD,), dtype=tl.float32)

        if HAS_V0 and HAS_V_LAM:
            for hc_z in tl.static_range(H_CHUNK):
                tl.store(dvlam_part_ptr + (b * n_ctas_kv + kv_cta) * H + h_base + hc_z, 0.0)

        for t_idx in tl.range(kv_cta, n_tiles_kv, n_ctas_kv, num_stages=1):
            l_offs = t_idx * BLOCK_L + l_local
            l_mask = l_offs < L_kv
            mask_2d = l_mask[:, None] & d_mask[None, :]

            if USE_ROPE:
                rot_l = tl.maximum(l_offs - n_prefix, 0)
                rot_m = (l_offs >= n_prefix) & l_mask
                k_b_off = (b * (L_kv - n_prefix) * HALF_D) if BATCHED_K_ROPE else 0
                cs_offs = (k_b_off + rot_l[:, None] * HALF_D + d_offs[None, :]).to(tl.int64)
                cos_k = tl.load(cos_k_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=1.0).to(tl.float32)
                sin_k = tl.load(sin_k_ptr + cs_offs, mask=rot_m[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            else:
                cos_k = tl.zeros((BLOCK_L, BLOCK_HD), dtype=tl.float32)
                sin_k = tl.zeros((BLOCK_L, BLOCK_HD), dtype=tl.float32)

            row_b = b * L_kv + l_offs
            for hc in tl.range(0, H_CHUNK, num_stages=1):
                h = h_base + hc
                in_row_h = row_b * H + h
                in_base = (in_row_h[:, None] * D + d_offs[None, :]).to(tl.int64)

                dko_base = (
                    b.to(tl.int64) * dko_sb
                    + l_offs[:, None].to(tl.int64) * dko_sl
                    + h.to(tl.int64) * dko_sh
                    + d_offs[None, :].to(tl.int64)
                )
                dky1 = tl.load(dk_out_ptr + dko_base, mask=mask_2d, other=0.0).to(tl.float32)
                dky2 = tl.load(dk_out_ptr + dko_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                if HAS_DK_EXT:
                    dky1 += tl.load(dk_ext_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                    dky2 += tl.load(dk_ext_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)

                if USE_ROPE:
                    dkn1 = dky1 * cos_k + dky2 * sin_k
                    dkn2 = -dky1 * sin_k + dky2 * cos_k
                else:
                    dkn1 = dky1
                    dkn2 = dky2

                if USE_K_NORM:
                    kx1 = tl.load(k_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                    kx2 = tl.load(k_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                    rstd = tl.load(rstd_k_ptr + in_row_h.to(tl.int64), mask=l_mask, other=0.0).to(tl.float32)[:, None]
                    kxh1 = kx1 * rstd
                    kxh2 = kx2 * rstd
                    dkw1_acc += tl.sum(dkn1 * kxh1, axis=0)
                    dkw2_acc += tl.sum(dkn2 * kxh2, axis=0)
                    ku1 = dkn1 * kw1
                    ku2 = dkn2 * kw2
                    kc_rms = tl.sum(ku1 * kxh1 + ku2 * kxh2, axis=1)[:, None] * inv_D
                    dkx1 = rstd * (ku1 - kxh1 * kc_rms)
                    dkx2 = rstd * (ku2 - kxh2 * kc_rms)
                else:
                    dkx1 = dkn1
                    dkx2 = dkn2

                tl.store(dk_in_ptr + in_base, dkx1, mask=mask_2d)
                tl.store(dk_in_ptr + in_base + HALF_D, dkx2, mask=mask_2d)

                if HAS_V0 or COPY_V_PLAIN:
                    dvo_base = (
                        b.to(tl.int64) * dvo_sb
                        + l_offs[:, None].to(tl.int64) * dvo_sl
                        + h.to(tl.int64) * dvo_sh
                        + d_offs[None, :].to(tl.int64)
                    )
                    dvy1 = tl.load(dv_out_ptr + dvo_base, mask=mask_2d, other=0.0).to(tl.float32)
                    dvy2 = tl.load(dv_out_ptr + dvo_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                    if HAS_DV_EXT:
                        dvy1 += tl.load(dv_ext_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                        dvy2 += tl.load(dv_ext_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                    if HAS_V0:
                        if HAS_V_LAM:
                            lam = tl.sigmoid(tl.load(v_logit_ptr + h).to(tl.float32))
                            vx1 = tl.load(v_in_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                            vx2 = tl.load(v_in_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                            v01 = tl.load(v0_ptr + in_base, mask=mask_2d, other=0.0).to(tl.float32)
                            v02 = tl.load(v0_ptr + in_base + HALF_D, mask=mask_2d, other=0.0).to(tl.float32)
                            dl_sum = tl.sum(dvy1 * (v01 - vx1) + dvy2 * (v02 - vx2)) * lam * (1.0 - lam)
                            vlam_idx = (b * n_ctas_kv + kv_cta) * H + h
                            prev_dl = tl.load(dvlam_part_ptr + vlam_idx)
                            tl.store(dvlam_part_ptr + vlam_idx, prev_dl + dl_sum)
                        else:
                            lam = 0.5
                        tl.store(dv_in_ptr + in_base, (1.0 - lam) * dvy1, mask=mask_2d)
                        tl.store(dv_in_ptr + in_base + HALF_D, (1.0 - lam) * dvy2, mask=mask_2d)
                        tl.store(dv0_ptr + in_base, lam * dvy1, mask=mask_2d)
                        tl.store(dv0_ptr + in_base + HALF_D, lam * dvy2, mask=mask_2d)
                    else:
                        tl.store(dv_in_ptr + in_base, dvy1, mask=mask_2d)
                        tl.store(dv_in_ptr + in_base + HALF_D, dvy2, mask=mask_2d)

        if USE_K_NORM:
            p_row = (bhc * n_ctas_kv + kv_cta) * D
            tl.store(dkw_part_ptr + p_row + d_offs, dkw1_acc, mask=d_mask)
            tl.store(dkw_part_ptr + p_row + HALF_D + d_offs, dkw2_acc, mask=d_mask)

    @triton.jit(do_not_specialize=["n_rows_q", "n_rows_k", "n_rows_v", "H"])
    def _g26_reduce_bwd_parts_kernel(
        dqw_part_ptr,
        dkw_part_ptr,
        dvlam_part_ptr,
        dqw_out_ptr,
        dkw_out_ptr,
        dvlam_out_ptr,
        n_rows_q,
        n_rows_k,
        n_rows_v,
        H,
        D: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_R: tl.constexpr,
        USE_Q_NORM: tl.constexpr,
        USE_K_NORM: tl.constexpr,
        HAS_V_LAM: tl.constexpr,
    ):
        """3-CTA Zero-Atomic Deterministic Reduction for `(dqw, dkw, dv_lam)` (`0` `div.s64`, `0` spills for arbitrary `H`)."""
        pid = tl.program_id(0)
        r_tile = tl.arange(0, BLOCK_R)
        if pid == 0 and USE_Q_NORM:
            d_offs = tl.arange(0, D)
            acc_q = tl.zeros((D,), dtype=tl.float32)
            for r in tl.range(0, n_rows_q, BLOCK_R, num_stages=1):
                rows = r + r_tile
                rm = rows < n_rows_q
                vals = tl.load(dqw_part_ptr + rows[:, None].to(tl.int64) * D + d_offs[None, :].to(tl.int64), mask=rm[:, None], other=0.0)
                acc_q += tl.sum(vals, axis=0)
            tl.store(dqw_out_ptr + d_offs, acc_q)
        elif pid == 1 and USE_K_NORM:
            d_offs = tl.arange(0, D)
            acc_k = tl.zeros((D,), dtype=tl.float32)
            for r in tl.range(0, n_rows_k, BLOCK_R, num_stages=1):
                rows = r + r_tile
                rm = rows < n_rows_k
                vals = tl.load(dkw_part_ptr + rows[:, None].to(tl.int64) * D + d_offs[None, :].to(tl.int64), mask=rm[:, None], other=0.0)
                acc_k += tl.sum(vals, axis=0)
            tl.store(dkw_out_ptr + d_offs, acc_k)
        elif pid == 2 and HAS_V_LAM:
            h_tile = tl.arange(0, BLOCK_H)
            h_i64 = tl.cast(H, tl.int64)
            for h0 in tl.range(0, H, BLOCK_H, num_stages=1):
                h_offs = h0 + h_tile
                h_mask = h_offs < H
                acc_v = tl.zeros((BLOCK_H,), dtype=tl.float32)
                for r in tl.range(0, n_rows_v, BLOCK_R, num_stages=1):
                    rows = r + r_tile
                    rm = rows < n_rows_v
                    vals = tl.load(
                        dvlam_part_ptr + rows[:, None].to(tl.int64) * h_i64 + h_offs[None, :].to(tl.int64),
                        mask=rm[:, None] & h_mask[None, :],
                        other=0.0,
                    )
                    acc_v += tl.sum(vals, axis=0)
                tl.store(dvlam_out_ptr + h_offs, acc_v, mask=h_mask)

    @triton.jit
    def _g26_add_rmsnorm_fwd_kernel(
        x_ptr,           # [M, C] contiguous
        res_ptr,         # [M, C] contiguous (unused if not HAS_RES)
        w_ptr,           # [C]
        s_out_ptr,       # [M, C] contiguous (written if HAS_RES)
        y_out_ptr,       # [M, C] contiguous
        rstd_ptr,        # [M] f32
        M,
        C: tl.constexpr,
        RPP: tl.constexpr,
        NS: tl.constexpr,
        BLOCK_C: tl.constexpr,
        eps: tl.constexpr,
        HAS_RES: tl.constexpr,
    ):
        """Exact Per-Row `(Add+)RMSNorm` Forward (`s = round(x + res)` first -> `torch.equal == True` vs `g8`/`5b`)."""
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_C)
        cm = cols < C
        cols64 = cols.to(tl.int64)
        w = tl.load(w_ptr + cols, mask=cm, other=0.0).to(tl.float32)
        inv_C: tl.constexpr = 1.0 / float(C)

        start = pid * RPP
        end = tl.minimum(start + RPP, tl.cast(M, tl.int64))
        for row in tl.range(start, end, num_stages=NS):
            off = row * C + cols64
            x = tl.load(x_ptr + off, mask=cm, other=0.0).to(tl.float32)
            if HAS_RES:
                r = tl.load(res_ptr + off, mask=cm, other=0.0).to(tl.float32)
                s_round = (x + r).to(s_out_ptr.dtype.element_ty)
                tl.store(s_out_ptr + off, s_round, mask=cm)
                xf = s_round.to(tl.float32)
                rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) * inv_C + eps)
            else:
                xf = x
                rstd = tl.math.rsqrt(tl.sum(xf * xf, axis=0) / float(C) + eps)
            tl.store(rstd_ptr + row, rstd)
            y = (xf * rstd * w).to(y_out_ptr.dtype.element_ty)
            tl.store(y_out_ptr + off, y, mask=cm)

    @triton.jit
    def _g26_asymkv_pool_fwd_kernel(
        x_ptr,           # [B, L_q, C] contiguous (`M_q = B * L_q`)
        y_ptr,           # [B, L_kv, C] contiguous (`M_kv = B * L_kv`)
        L_q,
        L_kv,
        cut,             # `R + H * W`
        n_pool,          # `(T - 1) * H_k * W_k`
        n_tiles_copy,
        n_tiles_l_tot,
        H_sp,
        W_sp,
        H_k,
        W_k,
        C,
        STRIDE: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Vectorized `[BLOCK_L, BLOCK_C]` `uint32`-Indexed (`div64`-Free, Zero-Spill) `AsymKV` `s x s` Spatial Pooler."""
        pid_bl = tl.program_id(0).to(tl.uint32)
        pid_c = tl.program_id(1)
        ntot_u = tl.cast(n_tiles_l_tot, tl.uint32)
        b_i64 = tl.cast(pid_bl // ntot_u, tl.int64)
        tile_l = tl.cast(pid_bl % ntot_u, tl.int32)

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        cm = c_offs < C
        c64 = c_offs.to(tl.int64)
        c_stride = tl.cast(C, tl.int64)
        lq64 = tl.cast(L_q, tl.int64)
        lkv64 = tl.cast(L_kv, tl.int64)
        cut64 = tl.cast(cut, tl.int64)

        if tile_l < n_tiles_copy:
            l_offs = tile_l * BLOCK_L + tl.arange(0, BLOCK_L)
            lm = l_offs < cut
            m2 = lm[:, None] & cm[None, :]
            l64 = l_offs.to(tl.int64)
            xv = tl.load(x_ptr + (b_i64 * lq64 + l64[:, None]) * c_stride + c64[None, :], mask=m2, other=0.0)
            tl.store(y_ptr + (b_i64 * lkv64 + l64[:, None]) * c_stride + c64[None, :], xv, mask=m2)
        else:
            p_idx = (tile_l - n_tiles_copy) * BLOCK_L + tl.arange(0, BLOCK_L)
            pm = p_idx < n_pool
            p_u = tl.where(pm, p_idx, 0).to(tl.uint32)
            hkwk_u = tl.cast(H_k * W_k, tl.uint32)
            wk_u = tl.cast(W_k, tl.uint32)
            t_rel = (p_u // hkwk_u).to(tl.int64)
            rem_u = p_u % hkwk_u
            yk_i = (rem_u // wk_u).to(tl.int32)
            xk_i = (rem_u % wk_u).to(tl.int32)
            y0 = yk_i * STRIDE
            x0 = xk_i * STRIDE

            hw64 = tl.cast(H_sp, tl.int64) * tl.cast(W_sp, tl.int64)
            w64 = tl.cast(W_sp, tl.int64)
            f_base = b_i64 * lq64 + cut64 + t_rel * hw64

            acc = tl.zeros((BLOCK_L, BLOCK_C), dtype=tl.float32)
            cnt = tl.zeros((BLOCK_L,), dtype=tl.float32)
            if STRIDE == 2:
                for dy in tl.static_range(2):
                    yy = y0 + dy
                    ym = pm & (yy < H_sp)
                    r_y = f_base + yy.to(tl.int64) * w64
                    for dx in tl.static_range(2):
                        xx = x0 + dx
                        valid = ym & (xx < W_sp)
                        r_src = tl.where(valid, r_y + xx.to(tl.int64), b_i64 * lq64)
                        v_ld = tl.load(
                            x_ptr + r_src[:, None] * c_stride + c64[None, :],
                            mask=valid[:, None] & cm[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        acc += v_ld
                        cnt += tl.where(valid, 1.0, 0.0)
            else:
                for dy in tl.range(0, STRIDE, num_stages=1):
                    yy = y0 + dy
                    ym = pm & (yy < H_sp)
                    r_y = f_base + yy.to(tl.int64) * w64
                    for dx in tl.range(0, STRIDE, num_stages=1):
                        xx = x0 + dx
                        valid = ym & (xx < W_sp)
                        r_src = tl.where(valid, r_y + xx.to(tl.int64), b_i64 * lq64)
                        v_ld = tl.load(
                            x_ptr + r_src[:, None] * c_stride + c64[None, :],
                            mask=valid[:, None] & cm[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        acc += v_ld
                        cnt += tl.where(valid, 1.0, 0.0)
            avg = (acc / tl.maximum(cnt, 1.0)[:, None]).to(y_ptr.dtype.element_ty)
            p64 = p_idx.to(tl.int64)
            tl.store(
                y_ptr + (b_i64 * lkv64 + cut64 + p64[:, None]) * c_stride + c64[None, :],
                avg,
                mask=pm[:, None] & cm[None, :],
            )

    @triton.jit
    def _g26_rmsnorm_asymkv_unpool_dsum_bwd_kernel(
        x_eff_ptr,       # [M_q, C] contiguous (`x_sum` if `has_res` else `x`)
        w_ptr,           # [C]
        rstd_ptr,        # [M_q] f32
        dq_h_ptr,        # [M_q, C] contiguous (optional: HAS_DQ)
        dkv_h_ptr,       # [M_kv, C] contiguous (`dk_h + dv_h`, optional: HAS_DKV)
        dsum_ptr,        # [M_q, C] contiguous (optional: HAS_DSUM)
        dx_out_ptr,      # [M_q, C] contiguous
        dw_part_ptr,     # [n_progs, C] f32 (deterministic zero-atomic!)
        M_q,
        L_q,
        L_kv,
        cut,
        H_sp,
        W_sp,
        H_k,
        W_k,
        C: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
        STRIDE: tl.constexpr,
        HAS_DQ: tl.constexpr,
        HAS_DKV: tl.constexpr,
        HAS_DSUM: tl.constexpr,
    ):
        """Persistent Multi-Row (`BLOCK_R x BLOCK_C`) Zero-Atomic `div64`-Free `AsymKV Unpool + dQ + RMSNorm1 Bwd + d_xsum`."""
        pid = tl.program_id(0).to(tl.int64)
        n_progs = tl.num_programs(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_C).to(tl.int64)
        cm = cols < C
        r_loc = tl.arange(0, BLOCK_R).to(tl.int64)
        M64 = tl.cast(M_q, tl.int64)
        inv_C: tl.constexpr = 1.0 / float(C)

        w = tl.load(w_ptr + cols, mask=cm, other=0.0).to(tl.float32)[None, :]
        dw_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

        lq_u = tl.cast(L_q, tl.uint32)
        cut_u = tl.cast(cut, tl.uint32)
        hw_u = tl.cast(H_sp * W_sp, tl.uint32)
        w_u = tl.cast(W_sp, tl.uint32)
        s_u = tl.full((), STRIDE, dtype=tl.uint32)

        r_base = pid * BLOCK_R
        step_r = n_progs * BLOCK_R
        while r_base < M64:
            rows = r_base + r_loc
            rm = rows < M64
            m2 = rm[:, None] & cm[None, :]
            q_offs = rows[:, None] * C + cols[None, :]

            if HAS_DQ:
                dh = tl.load(dq_h_ptr + q_offs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
            else:
                dh = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)

            if HAS_DKV:
                rows_u = tl.where(rm, rows, 0).to(tl.uint32)
                b_i = (rows_u // lq_u).to(tl.int32)
                l_u = rows_u % lq_u
                is_full = l_u < cut_u
                tail_u = tl.where(is_full, 0, l_u - cut_u).to(tl.uint32)
                t_i = (tail_u // hw_u).to(tl.int32)
                rem_u = tail_u % hw_u
                y_u = rem_u // w_u
                x_u = rem_u % w_u
                yk_i = (y_u // s_u).to(tl.int32)
                xk_i = (x_u // s_u).to(tl.int32)
                cnt_y = tl.minimum(STRIDE, H_sp - yk_i * STRIDE)
                cnt_x = tl.minimum(STRIDE, W_sp - xk_i * STRIDE)
                kv_row = tl.where(
                    is_full,
                    b_i * L_kv + l_u.to(tl.int32),
                    b_i * L_kv + cut + (t_i * H_k + yk_i) * W_k + xk_i,
                ).to(tl.int64)
                inv_cnt = tl.where(is_full, 1.0, 1.0 / tl.maximum((cnt_y * cnt_x).to(tl.float32), 1.0))[:, None]
                kv_offs = kv_row[:, None] * C + cols[None, :]
                dh = dh + inv_cnt * tl.load(dkv_h_ptr + kv_offs, mask=m2, other=0.0).to(tl.float32)

            x_val = tl.load(x_eff_ptr + q_offs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
            rstd = tl.load(rstd_ptr + rows, mask=rm, other=0.0).to(tl.float32)[:, None]
            x_hat = x_val * rstd
            dw_acc += tl.sum(dh * x_hat, axis=0)
            u = dh * w
            c_mean = tl.sum(u * x_hat, axis=1)[:, None] * inv_C
            dx = (rstd * (u - x_hat * c_mean)).to(dx_out_ptr.dtype.element_ty).to(tl.float32)
            if HAS_DSUM:
                dsum_v = tl.load(dsum_ptr + q_offs, mask=m2, other=0.0, eviction_policy="evict_first").to(tl.float32)
                dx = dx + dsum_v
            tl.store(dx_out_ptr + q_offs, dx.to(dx_out_ptr.dtype.element_ty), mask=m2, eviction_policy="evict_first")
            r_base += step_r

        tl.store(dw_part_ptr + pid * C + cols, dw_acc, mask=cm)

    @triton.jit
    def _g26_reduce_dw_parts_kernel(
        dw_part_ptr,     # [n_rows, C] f32
        dw_out_ptr,      # [C] f32
        n_rows,
        C,
        BLOCK_C: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Zero-Atomic 2D-Tiled Partial Reduction for `RMSNorm` `dw` (`[n_rows, C] -> [C]`)."""
        pid_c = tl.program_id(0)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        cm = c_offs < C
        r_tile = tl.arange(0, BLOCK_R)
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for r in tl.range(0, n_rows, BLOCK_R, num_stages=1):
            rows = r + r_tile
            rm = rows < n_rows
            vals = tl.load(
                dw_part_ptr + rows[:, None].to(tl.int64) * C + c_offs[None, :].to(tl.int64),
                mask=rm[:, None] & cm[None, :],
                other=0.0,
            )
            acc += tl.sum(vals, axis=0)
        tl.store(dw_out_ptr + c_offs, acc, mask=cm)

    @triton.jit
    def _g26_asymkv_unpool_add3_bwd_kernel(
        dq_ptr,          # [B, L_q, C] contiguous (optional: HAS_DQ)
        dk_ptr,          # [B, L_kv, C] contiguous (optional: HAS_DK)
        dv_ptr,          # [B, L_kv, C] contiguous (optional: HAS_DV)
        dx_out_ptr,      # [B, L_q, C] contiguous
        L_q,
        L_kv,
        cut,
        n_rest,          # `(T - 1) * H * W`
        n_tiles_copy,
        n_tiles_l_tot,
        H_sp,
        W_sp,
        H_k,
        W_k,
        C,
        STRIDE: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_DQ: tl.constexpr,
        HAS_DK: tl.constexpr,
        HAS_DV: tl.constexpr,
    ):
        """Vectorized `[BLOCK_L, BLOCK_C]` Zero-Atomic `div64`-Free `dx = dQ + P^T(dK + dV)` for Standalone `FA3D`."""
        pid_bl = tl.program_id(0).to(tl.uint32)
        pid_c = tl.program_id(1)
        ntot_u = tl.cast(n_tiles_l_tot, tl.uint32)
        b_i64 = tl.cast(pid_bl // ntot_u, tl.int64)
        tile_l = tl.cast(pid_bl % ntot_u, tl.int32)

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        cm = c_offs < C
        c64 = c_offs.to(tl.int64)
        c_stride = tl.cast(C, tl.int64)
        lq64 = tl.cast(L_q, tl.int64)
        lkv64 = tl.cast(L_kv, tl.int64)
        cut64 = tl.cast(cut, tl.int64)

        if tile_l < n_tiles_copy:
            l_offs = tile_l * BLOCK_L + tl.arange(0, BLOCK_L)
            lm = l_offs < cut
            m2 = lm[:, None] & cm[None, :]
            l64 = l_offs.to(tl.int64)
            q_offs = (b_i64 * lq64 + l64[:, None]) * c_stride + c64[None, :]
            acc = tl.zeros((BLOCK_L, BLOCK_C), dtype=tl.float32)
            if HAS_DQ:
                acc += tl.load(dq_ptr + q_offs, mask=m2, other=0.0).to(tl.float32)
            if HAS_DK or HAS_DV:
                kv_offs = (b_i64 * lkv64 + l64[:, None]) * c_stride + c64[None, :]
                if HAS_DK:
                    acc += tl.load(dk_ptr + kv_offs, mask=m2, other=0.0).to(tl.float32)
                if HAS_DV:
                    acc += tl.load(dv_ptr + kv_offs, mask=m2, other=0.0).to(tl.float32)
            tl.store(dx_out_ptr + q_offs, acc.to(dx_out_ptr.dtype.element_ty), mask=m2)
        else:
            r_idx = (tile_l - n_tiles_copy) * BLOCK_L + tl.arange(0, BLOCK_L)
            rm = r_idx < n_rest
            m2 = rm[:, None] & cm[None, :]
            r64 = r_idx.to(tl.int64)
            q_offs = (b_i64 * lq64 + cut64 + r64[:, None]) * c_stride + c64[None, :]
            acc = tl.zeros((BLOCK_L, BLOCK_C), dtype=tl.float32)
            if HAS_DQ:
                acc += tl.load(dq_ptr + q_offs, mask=m2, other=0.0).to(tl.float32)
            if HAS_DK or HAS_DV:
                r_u = tl.where(rm, r_idx, 0).to(tl.uint32)
                hw_u = tl.cast(H_sp * W_sp, tl.uint32)
                w_u = tl.cast(W_sp, tl.uint32)
                s_u = tl.full((), STRIDE, dtype=tl.uint32)
                t_i = (r_u // hw_u).to(tl.int32)
                rem_u = r_u % hw_u
                yk_i = ((rem_u // w_u) // s_u).to(tl.int32)
                xk_i = ((rem_u % w_u) // s_u).to(tl.int32)
                cnt_y = tl.minimum(STRIDE, H_sp - yk_i * STRIDE)
                cnt_x = tl.minimum(STRIDE, W_sp - xk_i * STRIDE)
                inv_area = (1.0 / tl.maximum((cnt_y * cnt_x).to(tl.float32), 1.0))[:, None]
                p64 = ((t_i * H_k + yk_i) * W_k + xk_i).to(tl.int64)
                kv_offs = (b_i64 * lkv64 + cut64 + p64[:, None]) * c_stride + c64[None, :]
                dkv = tl.zeros((BLOCK_L, BLOCK_C), dtype=tl.float32)
                if HAS_DK:
                    dkv += tl.load(dk_ptr + kv_offs, mask=m2, other=0.0).to(tl.float32)
                if HAS_DV:
                    dkv += tl.load(dv_ptr + kv_offs, mask=m2, other=0.0).to(tl.float32)
                acc += inv_area * dkv
            tl.store(dx_out_ptr + q_offs, acc.to(dx_out_ptr.dtype.element_ty), mask=m2)


# =============================================================================
# 2. Pure PyTorch Analytical Reference Helpers (CPU / FP64 `gradcheck` / Fallback)
# =============================================================================


def _asymkv_pool_py(x_3d: torch.Tensor, n_prefix: int, T: int, H: int, W: int, s: int) -> torch.Tensor:
    B, _L, C = x_3d.shape
    cut = int(n_prefix) + int(H) * int(W)
    if int(T) <= 1 or int(s) <= 1:
        return x_3d.clone(memory_format=torch.contiguous_format)
    H_k, W_k = _ceil_div(H, s), _ceil_div(W, s)
    pad_h, pad_w = H_k * s - H, W_k * s - W
    head = x_3d[:, :cut]
    tail = x_3d[:, cut:].reshape(B, T - 1, H, W, C)
    tf = tail.to(torch.float64 if x_3d.dtype == torch.float64 else torch.float32)
    if pad_h > 0 or pad_w > 0:
        msk = torch.ones((1, 1, H, W, 1), device=x_3d.device, dtype=tf.dtype)
        tp = F.pad(tf, (0, 0, 0, pad_w, 0, pad_h))
        mp = F.pad(msk, (0, 0, 0, pad_w, 0, pad_h))
        num = tp.reshape(B, T - 1, H_k, s, W_k, s, C).sum(dim=(3, 5))
        den = mp.reshape(1, 1, H_k, s, W_k, s, 1).sum(dim=(3, 5)).clamp_min(1.0)
        pooled = (num / den).to(dtype=x_3d.dtype).reshape(B, (T - 1) * H_k * W_k, C)
    else:
        pooled = tf.reshape(B, T - 1, H_k, s, W_k, s, C).mean(dim=(3, 5)).to(dtype=x_3d.dtype).reshape(B, (T - 1) * H_k * W_k, C)
    return torch.cat([head, pooled], dim=1).contiguous()


def _asymkv_unpool_py(dkv_3d: torch.Tensor, n_prefix: int, T: int, H: int, W: int, s: int, out_dtype: torch.dtype) -> torch.Tensor:
    B, _Lkv, C = dkv_3d.shape
    cut = int(n_prefix) + int(H) * int(W)
    acc_dt = torch.float64 if out_dtype == torch.float64 else torch.float32
    if int(T) <= 1 or int(s) <= 1:
        return dkv_3d.to(dtype=acc_dt)
    H_k, W_k = _ceil_div(H, s), _ceil_div(W, s)
    pad_h, pad_w = H_k * s - H, W_k * s - W
    head = dkv_3d[:, :cut].to(dtype=acc_dt)
    tail_kv = dkv_3d[:, cut:].to(dtype=acc_dt).reshape(B, T - 1, H_k, 1, W_k, 1, C)
    if pad_h > 0 or pad_w > 0:
        msk = torch.ones((1, 1, H, W, 1), device=dkv_3d.device, dtype=acc_dt)
        mp = F.pad(msk, (0, 0, 0, pad_w, 0, pad_h)).reshape(1, 1, H_k, s, W_k, s, 1)
        den = mp.sum(dim=(3, 5), keepdim=True).clamp_min(1.0)
        exp_t = (tail_kv / den).expand(B, T - 1, H_k, s, W_k, s, C).reshape(B, T - 1, H_k * s, W_k * s, C)
        unp = exp_t[:, :, :H, :W, :].reshape(B, (T - 1) * H * W, C)
    else:
        inv_a = 1.0 / float(s * s)
        unp = (tail_kv * inv_a).expand(B, T - 1, H_k, s, W_k, s, C).reshape(B, (T - 1) * H * W, C)
    return torch.cat([head, unp], dim=1)


# =============================================================================
# 3. Public `g26_sm103::*` Custom Ops + Stride-Exact Fake + AutocastCUDA & AutocastCPU
# =============================================================================

_LIB_G26 = torch.library.Library("g26_sm103", "IMPL")


def _g26_s15_bwd_analytical_py(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    do: torch.Tensor,
    dk_ext: torch.Tensor,
    dv_ext: torch.Tensor,
    amax_ring: torch.Tensor,
    sm_scale: float,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    has_v0: bool,
    has_v_lam: bool,
    has_dk_ext: bool,
    has_dv_ext: bool,
    use_delayed_do: bool,
    seed_do_ring: bool,
    update_next_do: bool,
    out_dtype: torch.dtype,
    v0_orig_shape: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Grid-limit-free analytical PyTorch backward fallback (CPU, non-Blackwell, or `n_bhc > 65535`)."""
    B, L_q, H, D = q_in.shape
    L_kv = int(k_in.shape[1])
    half_d = D // 2
    dev = q_in.device

    def _rot_pt_b(t: torch.Tensor, c: torch.Tensor, s: torch.Tensor, inv: bool = False) -> torch.Tensor:
        pre = t[:, :n_prefix] if n_prefix > 0 else None
        p = t[:, n_prefix:] if n_prefix > 0 else t
        if p.shape[1] == 0:
            return t
        p1, p2 = p[..., :half_d], p[..., half_d:]
        nb = c.shape[0] if c.ndim == 3 else 1
        c4 = c.float().reshape(nb, p.shape[1], 1, half_d)
        s4 = s.float().reshape(nb, p.shape[1], 1, half_d)
        if not inv:
            pr = torch.cat([p1 * c4 - p2 * s4, p1 * s4 + p2 * c4], dim=-1)
        else:
            pr = torch.cat([p1 * c4 + p2 * s4, -p1 * s4 + p2 * c4], dim=-1)
        return torch.cat([pre, pr], dim=1) if pre is not None else pr

    with _disable_all_autocast():
        qt = q_in.to(dtype=out_dtype).float()
        kt = k_in.to(dtype=out_dtype).float()
        vt = v_in.to(dtype=out_dtype).float()
        xh_q = qt * rstd_q.float().reshape(B, L_q, H, 1) if use_q_norm else qt
        qf = xh_q * q_norm_w.float().reshape(1, 1, 1, D) if use_q_norm else qt
        xh_k = kt * rstd_k.float().reshape(B, L_kv, H, 1) if use_k_norm else kt
        kf = xh_k * k_norm_w.float().reshape(1, 1, 1, D) if use_k_norm else kt
        if use_rope:
            qf = _rot_pt_b(qf, cos_q, sin_q, inv=False)
            kf = _rot_pt_b(kf, cos_k, sin_k, inv=False)
        if has_v0:
            v0t = (v0 if v0_orig_shape == (B, L_kv, H, D) else v0.expand(B, L_kv, H, D)).to(dtype=out_dtype).float()
            lam: torch.Tensor | float = torch.sigmoid(v_logit.float()).reshape(1, 1, H, 1) if has_v_lam else 0.5
            vf = (1.0 - lam) * vt + lam * v0t
        else:
            v0t = vt
            lam = 0.5
            vf = vt

        Q_b, K_b, V_b = (t_.to(dtype=out_dtype).float().transpose(1, 2) for t_ in (qf, kf, vf))
        S_b = torch.matmul(Q_b, K_b.transpose(-1, -2)) * float(sm_scale)
        P_b = torch.softmax(S_b, dim=-1)
        O_b = torch.matmul(P_b, V_b)
        dO_b = do.to(dtype=out_dtype).float()
        dV_b = torch.matmul(P_b.transpose(-1, -2), dO_b)
        dP_b = torch.matmul(dO_b, V_b.transpose(-1, -2))
        D_s = (dO_b * O_b).sum(dim=-1, keepdim=True)
        dS_b = P_b * (dP_b - D_s) * float(sm_scale)
        dQ_b = torch.matmul(dS_b, K_b)
        dK_b = torch.matmul(dS_b.transpose(-1, -2), Q_b)

        has_live_ring = amax_ring.numel() >= _s15.S15_RING_NUM_SITES * _s15.S15_RING_SLOTS
        if has_live_ring and (not _s15._s15_is_fake_or_meta(amax_ring)):
            fin_do = torch.isfinite(dO_b)
            mx_do = float(dO_b.detach().abs().masked_fill(~fin_do, 0.0).max().item()) if dO_b.numel() > 0 else 0.0
            with torch.inference_mode(False):
                if seed_do_ring and not use_delayed_do:
                    ib_seed = int(_s15._s15_cpu_float_to_ring_bits(mx_do if bool(fin_do.all()) else 0.0))
                    amax_ring[_s15.S15_SITE_DO, :5] = ib_seed
                    amax_ring[_s15.S15_SITE_DO, 5] = 0
                elif update_next_do:
                    ib_do = int(_s15._s15_cpu_float_to_ring_bits(mx_do))
                    if ib_do > int(amax_ring[_s15.S15_SITE_DO, 5].item()):
                        amax_ring[_s15.S15_SITE_DO, 5] = ib_do
                ds_live = amax_ring[_s15.S15_SITE_DS] if _s15._s15_ring_has_ds(amax_ring) else _s15._s15_resolve_ds_ring(amax_ring)
                if ds_live is not None and (not _s15._s15_is_fake_or_meta(ds_live)):
                    fin_v = torch.isfinite(V_b)
                    mx_v = float(V_b.detach().abs().masked_fill(~fin_v, 0.0).max().item()) if V_b.numel() > 0 else 0.0
                    fin_ds = torch.isfinite(dS_b)
                    mx_ds = float(dS_b.detach().abs().masked_fill(~fin_ds, 0.0).max().item()) if dS_b.numel() > 0 else 0.0
                    denom_pt = mx_do * mx_v
                    if bool(fin_do.all() and fin_v.all() and fin_ds.all()) and 1e-30 < denom_pt < 3.0e38 and 0.0 < mx_ds < 3.0e38:
                        ib_ds = int(_s15._s15_cpu_float_to_ring_bits(mx_ds / denom_pt))
                        if ib_ds > int(ds_live[5].item()):
                            ds_live[5] = ib_ds

        dq_y = dQ_b.transpose(1, 2)
        dk_y = dK_b.transpose(1, 2) + (dk_ext.to(dtype=out_dtype).float() if has_dk_ext else 0.0)
        dv_y = dV_b.transpose(1, 2) + (dv_ext.to(dtype=out_dtype).float() if has_dv_ext else 0.0)
        if use_rope:
            dq_n = _rot_pt_b(dq_y, cos_q, sin_q, inv=True)
            dk_n = _rot_pt_b(dk_y, cos_k, sin_k, inv=True)
        else:
            dq_n, dk_n = dq_y, dk_y

        if use_q_norm:
            dqw = (dq_n * xh_q).sum(dim=(0, 1, 2))
            u_q = dq_n * q_norm_w.float().reshape(1, 1, 1, D)
            c_q = (u_q * xh_q).mean(dim=-1, keepdim=True)
            dq_out = (rstd_q.float().reshape(B, L_q, H, 1) * (u_q - xh_q * c_q)).to(dtype=out_dtype)
        else:
            dqw = torch.empty((0,), device=dev, dtype=torch.float32)
            dq_out = dq_n.to(dtype=out_dtype)

        if use_k_norm:
            dkw = (dk_n * xh_k).sum(dim=(0, 1, 2))
            u_k = dk_n * k_norm_w.float().reshape(1, 1, 1, D)
            c_k = (u_k * xh_k).mean(dim=-1, keepdim=True)
            dk_out = (rstd_k.float().reshape(B, L_kv, H, 1) * (u_k - xh_k * c_k)).to(dtype=out_dtype)
        else:
            dkw = torch.empty((0,), device=dev, dtype=torch.float32)
            dk_out = dk_n.to(dtype=out_dtype)

        if has_v0:
            dv_out = ((1.0 - lam) * dv_y).to(dtype=out_dtype)
            dv0_out = _s15._reduce_grad_to_shape(lam * dv_y, v0_orig_shape, out_dtype)
            if has_v_lam:
                lam_1d = torch.sigmoid(v_logit.float()).reshape(H)
                dv_lam = (dv_y * (v0t - vt)).sum(dim=(0, 1, 3)) * lam_1d * (1.0 - lam_1d)
            else:
                dv_lam = torch.empty((0,), device=dev, dtype=torch.float32)
        else:
            dv_out = dv_y.to(dtype=out_dtype)
            dv0_out = torch.empty((0,), device=dev, dtype=out_dtype)
            dv_lam = torch.empty((0,), device=dev, dtype=torch.float32)

        def _canon(t: torch.Tensor) -> torch.Tensor:
            exp_s = torch.empty(t.shape, device="meta", dtype=t.dtype).stride()
            if t.is_contiguous() and t.stride() == exp_s:
                return t
            out_c = torch.empty(t.shape, device=t.device, dtype=t.dtype)
            out_c.copy_(t)
            return out_c

        return _canon(dq_out), _canon(dk_out), _canon(dv_out), _canon(dv0_out), _canon(dqw), _canon(dkw), _canon(dv_lam)


def _validate_plan_meta(plan_meta: torch.Tensor) -> None:
    if plan_meta.ndim != 1 or plan_meta.shape[0] != 7 or plan_meta.dtype != torch.int64:
        raise ValueError(f"Expected 1D int64 plan_meta of shape (7,), got shape={tuple(plan_meta.shape)} dtype={plan_meta.dtype}")


def _g26_run_bwd_kvpad128_impl(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    dk_ext: torch.Tensor,
    dv_ext: torch.Tensor,
    stats: torch.Tensor,
    qkv_scales: torch.Tensor,
    amax_ring: torch.Tensor,
    sm_scale: float,
    ds_scale_coef: float,
    hr_do: float,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    has_v0: bool,
    has_v_lam: bool,
    has_dk_ext: bool,
    has_dv_ext: bool,
    use_delayed_do: bool,
    seed_do_ring: bool,
    update_next_do: bool,
    enable_kv_pad128: bool,
    scale_ring_override: torch.Tensor | None = None,
    ds_snap_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q_in = _mat_triton(q_in)
    k_in = _mat_triton(k_in)
    v_in = _mat_triton(v_in)
    if has_v0:
        v0 = _mat_triton(v0)
    if use_q_norm:
        q_norm_w = _mat_triton(q_norm_w)
        rstd_q = _mat_triton(rstd_q)
    if use_k_norm:
        k_norm_w = _mat_triton(k_norm_w)
        rstd_k = _mat_triton(rstd_k)
    if has_v0 and has_v_lam:
        v_logit = _mat_triton(v_logit)
    if use_rope:
        cos_q = _mat_triton(cos_q)
        sin_q = _mat_triton(sin_q)
        cos_k = _mat_triton(cos_k)
        sin_k = _mat_triton(sin_k)
    q_fp8 = _mat_triton(q_fp8)
    k_fp8 = _mat_triton(k_fp8)
    v_fp8 = _mat_triton(v_fp8)
    o = _mat_triton(o)
    do = _mat_triton(do)
    if has_dk_ext:
        dk_ext = _mat_triton(dk_ext)
    if has_dv_ext:
        dv_ext = _mat_triton(dv_ext)
    stats = _mat_triton(stats)
    qkv_scales = _mat_triton(qkv_scales)
    amax_ring = _mat_triton(amax_ring)
    if scale_ring_override is not None:
        scale_ring_override = _mat_triton(scale_ring_override)
    if ds_snap_override is not None:
        ds_snap_override = _mat_triton(ds_snap_override)

    eff_val_ring = (
        scale_ring_override
        if (scale_ring_override is not None and scale_ring_override.numel() >= _s15.S15_RING_NUM_SITES * _s15.S15_RING_SLOTS)
        else amax_ring
    )
    _s15._validate_s15_bwd_inputs(
        q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
        rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
        q_fp8, k_fp8, v_fp8, o, do, dk_ext, dv_ext, stats, qkv_scales, eff_val_ring,
        n_prefix, use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam, has_dk_ext, has_dv_ext,
    )

    out_dtype = o.dtype if o.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    B, L_q, H, D = q_in.shape
    L_kv = int(k_in.shape[1])
    half_d = D // 2
    dev = q_in.device
    v0_orig_shape = tuple(v0.shape) if has_v0 else ()

    if B == 0 or L_q == 0 or L_kv == 0 or H == 0:
        dq_0 = torch.zeros((B, L_q, H, D), device=dev, dtype=out_dtype)
        dk_0 = torch.zeros((B, L_kv, H, D), device=dev, dtype=out_dtype)
        dv_0 = torch.zeros((B, L_kv, H, D), device=dev, dtype=out_dtype)
        dv0_0 = torch.zeros(v0_orig_shape, device=dev, dtype=out_dtype) if has_v0 else torch.empty((0,), device=dev, dtype=out_dtype)
        dqw_0 = torch.zeros((D,), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dkw_0 = torch.zeros((D,), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dvl_0 = torch.zeros((H,), device=dev, dtype=torch.float32) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32)
        return dq_0, dk_0, dv_0, dv0_0, dqw_0, dkw_0, dvl_0

    L_kv_pad = _align_up_128(L_kv) if enable_kv_pad128 else L_kv
    max_elems = B * max(L_q, L_kv_pad) * H * D
    h_chunk_chk = 4 if (H % 4 == 0) else (2 if (H % 2 == 0) else 1)
    n_bhc_chk = B * (H // h_chunk_chk)
    if not (
        _HAS_TRITON
        and q_in.is_cuda
        and _s15.is_cudnn_fp8_sdpa_available(dev)
        and max_elems <= _MAX_TRITON_ELEMS
        and n_bhc_chk <= 65535
    ):
        return _g26_s15_bwd_analytical_py(
            q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
            rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
            do, dk_ext, dv_ext, amax_ring,
            sm_scale, n_prefix, use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
            has_dk_ext, has_dv_ext, use_delayed_do, seed_do_ring, update_next_do,
            out_dtype, v0_orig_shape,
        )

    # Explicit canonical BLHD vs BHLD contiguity check & independent densification (`#3044` [P1-9])
    q_is_bhld_dense = q_fp8.is_contiguous()
    q_is_blhd_dense = (not q_is_bhld_dense) and q_fp8.transpose(1, 2).is_contiguous()
    if not (q_is_bhld_dense or q_is_blhd_dense):
        q_fp8 = q_fp8.contiguous()
        q_is_bhld_dense = True
        q_is_blhd_dense = False
    q_is_blhd = q_is_blhd_dense

    k_is_bhld_dense = k_fp8.is_contiguous()
    k_is_blhd_dense = (not k_is_bhld_dense) and k_fp8.transpose(1, 2).is_contiguous()
    if not (k_is_bhld_dense or k_is_blhd_dense):
        k_fp8 = k_fp8.contiguous()
        k_is_bhld_dense = True
        k_is_blhd_dense = False
    k_is_blhd = k_is_blhd_dense

    k_base = k_fp8.transpose(1, 2) if k_is_blhd else k_fp8
    if not k_base.is_contiguous():
        k_base = k_base.contiguous()
        k_fp8 = k_base.transpose(1, 2) if k_is_blhd else k_base

    v_base = v_fp8.transpose(1, 2) if k_is_blhd else v_fp8
    if not v_base.is_contiguous():
        v_base = v_base.contiguous()
        v_fp8 = v_base.transpose(1, 2) if k_is_blhd else v_base

    o_c = o.to(dtype=out_dtype) if o.dtype != out_dtype else o
    o_base = o_c.transpose(1, 2) if q_is_blhd else o_c
    if not o_base.is_contiguous():
        o_base = o_base.contiguous()
        o_c = o_base.transpose(1, 2) if q_is_blhd else o_base

    do_c = do.to(dtype=out_dtype) if do.dtype != out_dtype else do
    do_base = do_c.transpose(1, 2) if q_is_blhd else do_c
    if not do_base.is_contiguous():
        do_base = do_base.contiguous()
        do_c = do_base.transpose(1, 2) if q_is_blhd else do_base

    qkv_sc = _contig_mat(qkv_scales)
    stats_c = _contig_mat(stats)
    sm_abs = abs(float(sm_scale))
    sm_ds_coef = sm_abs * float(ds_scale_coef)
    sc_ring = eff_val_ring
    has_live_bwd_ring = amax_ring.numel() >= _s15.S15_RING_NUM_SITES * _s15.S15_RING_SLOTS
    eff_upd_next_do = bool(update_next_do and has_live_bwd_ring)
    next_ring = amax_ring if has_live_bwd_ring else sc_ring

    inline_ds_live = _s15._s15_ring_has_ds(amax_ring) if has_live_bwd_ring else False
    ds_live = amax_ring if inline_ds_live else (_s15._s15_resolve_ds_ring(amax_ring) if has_live_bwd_ring else None)

    inline_ds_sc = _s15._s15_ring_has_ds(sc_ring)
    if ds_snap_override is not None and ds_snap_override.numel() >= _s15.S15_RING_SLOTS:
        ds_sc: torch.Tensor | None = ds_snap_override if (ds_live is not None or inline_ds_sc) else None
        inline_ds_sc = False
    elif inline_ds_sc:
        ds_sc = sc_ring
    else:
        ds_sc = _s15._s15_resolve_ds_ring(sc_ring) if sc_ring.numel() >= _s15.S15_RING_NUM_SITES * _s15.S15_RING_SLOTS else None

    has_ds = ds_sc is not None
    ds_ptr_arg = ds_sc if ds_sc is not None else sc_ring
    ds_hi_coef = 0.5 * float(D) * sm_abs
    ds_lo_coef = sm_ds_coef / 64.0

    do_kv_pad = bool(enable_kv_pad128 and (L_kv_pad > L_kv) and (k_is_blhd == q_is_blhd))
    BH = B * H
    block_l_do = 16
    # 55 regs / 16 B SMEM -> 8 CTAs/SM (32 warps/SM = 56,320 <= 65,536 regs/SM) co-reside across all 152 SMs (960 DO + 256 KV = 1,216 CTAs)
    tot_ctas_target = max(64, min(1280, _num_sms(dev) * 8))
    target_kv_ctas = max(1, min(256, (tot_ctas_target * 4) // 19)) if do_kv_pad else 0
    target_do_ctas = max(1, min(1024, tot_ctas_target - target_kv_ctas))

    n_ltiles_q = max(1, _ceil_div(L_q, block_l_do))
    if BH <= target_do_ctas:
        ctas_per_bh_do = min(n_ltiles_q, max(1, target_do_ctas // BH))
        n_ctas_do = BH * ctas_per_bh_do
    else:
        ctas_per_bh_do = 1
        n_ctas_do = target_do_ctas
    bh_step_do = max(1, n_ctas_do // ctas_per_bh_do)

    if do_kv_pad:
        n_ltiles_kv = max(1, _ceil_div(L_kv_pad, block_l_do))
        if BH <= target_kv_ctas:
            ctas_per_bh_kv = min(n_ltiles_kv, max(1, target_kv_ctas // BH))
            n_ctas_kv_pad = BH * ctas_per_bh_kv
        else:
            ctas_per_bh_kv = 1
            n_ctas_kv_pad = target_kv_ctas
        bh_step_kv = max(1, n_ctas_kv_pad // ctas_per_bh_kv)
    else:
        ctas_per_bh_kv = 1
        n_ctas_kv_pad = 0
        bh_step_kv = 1
    block_p = 1024  # Runtime `n_ctas_do <= 1024` (`do_not_specialize`) -> 1 static specialization, 0 per-shape JIT!
    nw_fin = 4

    if do_kv_pad:
        if k_is_blhd:
            k_pad_base = torch.empty((B, L_kv_pad, H, D), device=dev, dtype=torch.float8_e4m3fn)
            v_pad_base = torch.empty((B, L_kv_pad, H, D), device=dev, dtype=torch.float8_e4m3fn)
            k_bwd_arg = k_pad_base.transpose(1, 2)
            v_bwd_arg = v_pad_base.transpose(1, 2)
        else:
            k_pad_base = torch.empty((B, H, L_kv_pad, D), device=dev, dtype=torch.float8_e4m3fn)
            v_pad_base = torch.empty((B, H, L_kv_pad, D), device=dev, dtype=torch.float8_e4m3fn)
            k_bwd_arg = k_pad_base
            v_bwd_arg = v_pad_base
    else:
        k_pad_base = k_base
        v_pad_base = v_base
        k_bwd_arg = k_fp8
        v_bwd_arg = v_fp8

    guard_buf = torch.empty((3,), device=dev, dtype=torch.float32)

    with torch.cuda.device(dev):
        if use_delayed_do:
            do_fp8 = _s15._alloc_fp8_sdpa_tensor(B, H, L_q, D, dev, out_bhld=(not q_is_blhd))
            do_fp8_base = do_fp8.transpose(1, 2) if q_is_blhd else do_fp8
            bwd_scales = torch.empty((3,), device=dev, dtype=torch.float32)
            part_buf = torch.empty((n_ctas_do, 3), device=dev, dtype=torch.int32)
            _g26_do_quant_kvpad_partials_kernel[(n_ctas_do + n_ctas_kv_pad,)](
                do_base, o_base, stats_c, sc_ring, do_fp8_base,
                k_base.view(torch.uint8), v_base.view(torch.uint8),
                k_pad_base.view(torch.uint8), v_pad_base.view(torch.uint8), part_buf,
                int(BH), int(L_q), int(H), int(L_kv), int(L_kv_pad),
                int(ctas_per_bh_do), int(bh_step_do), int(ctas_per_bh_kv), int(bh_step_kv),
                int(n_ctas_do), float(hr_do), float(sm_abs),
                BLOCK_L=block_l_do,
                IS_BLHD=bool(q_is_blhd), COMPUTE_GUARD=bool(do_kv_pad), DO_KV_PAD=bool(do_kv_pad),
                num_warps=4, num_stages=1, maxnreg=128,
            )
            _g26_finalize_do_scales_and_guard_kernel[(1,)](
                part_buf, sc_ring, ds_ptr_arg, next_ring, qkv_sc, bwd_scales, guard_buf,
                int(n_ctas_do), float(hr_do), float(sm_ds_coef), float(_s15.S15_DS_HEADROOM), float(ds_lo_coef), float(ds_hi_coef),
                BLOCK_P=block_p, WRITE_SCALES=True,
                UPDATE_NEXT=bool(eff_upd_next_do), HAS_DS=bool(has_ds), INLINE_DS=bool(inline_ds_sc),
                num_warps=nw_fin, num_stages=1, maxnreg=128,
            )
            del part_buf
        else:
            do_fp8, bwd_scales = _cudnn_probe._quantize_do_fp8_fused(do_c, qkv_sc.narrow(0, 3, 1), sm_ds_coef)
            if seed_do_ring and has_live_bwd_ring:
                _s15._s15_seed_ring_from_do_scales_kernel[(1,)](bwd_scales, amax_ring, num_warps=1)
            elif eff_upd_next_do:
                with torch.inference_mode(False):
                    ado = bwd_scales[0] * 448.0
                    ado_i = torch.where(
                        (ado > 1.5e-12) & (ado < 3.0e38), ado.view(torch.int32), amax_ring.new_zeros(())
                    ).to(torch.int32)
                    amax_ring[_s15.S15_SITE_DO, 5] = torch.maximum(amax_ring[_s15.S15_SITE_DO, 5], ado_i)
            if do_kv_pad:
                do_fp8_base = do_fp8.transpose(1, 2) if q_is_blhd else do_fp8
                part_buf2 = torch.empty((n_ctas_do, 2), device=dev, dtype=torch.int32)
                _g26_exact_guard_and_kvpad_partials_kernel[(n_ctas_do + n_ctas_kv_pad,)](
                    do_fp8_base.view(torch.uint8), o_base, stats_c, bwd_scales,
                    k_base.view(torch.uint8), v_base.view(torch.uint8),
                    k_pad_base.view(torch.uint8), v_pad_base.view(torch.uint8), part_buf2,
                    int(BH), int(L_q), int(H), int(L_kv), int(L_kv_pad),
                    int(ctas_per_bh_do), int(bh_step_do), int(ctas_per_bh_kv), int(bh_step_kv),
                    int(n_ctas_do), float(sm_abs),
                    BLOCK_L=block_l_do,
                    IS_BLHD=bool(q_is_blhd), DO_KV_PAD=True,
                    num_warps=4, num_stages=1, maxnreg=128,
                )
                _g26_finalize_do_scales_and_guard_kernel[(1,)](
                    part_buf2, sc_ring, ds_ptr_arg, next_ring, qkv_sc, bwd_scales, guard_buf,
                    int(n_ctas_do), float(hr_do), float(sm_ds_coef), float(_s15.S15_DS_HEADROOM), float(ds_lo_coef), float(ds_hi_coef),
                    BLOCK_P=block_p, WRITE_SCALES=False,
                    UPDATE_NEXT=False, HAS_DS=False, INLINE_DS=False,
                    num_warps=nw_fin, num_stages=1, maxnreg=128,
                )
                del part_buf2

        obs_ds_flag = ds_live is not None
        ds_amax = torch.empty((4,), device=dev, dtype=torch.float32) if obs_ds_flag else None
        dq_sdpa, dk_sdpa_pad, dv_sdpa_pad = _s15._s15_cudnn_fp8_exec_bwd(
            q_fp8, k_bwd_arg, v_bwd_arg, o_c, do_fp8, stats_c, qkv_sc, bwd_scales, float(sm_scale), out_dtype,
            amax_out=ds_amax,
        )
        if do_kv_pad:
            n_fix_ctas = max(1, min(int(BH), _num_sms(dev)))
            _g26_fixup_sub88_dq_rows_kernel[(n_fix_ctas,)](
                guard_buf,
                q_fp8.view(torch.uint8),
                k_fp8.view(torch.uint8),
                v_fp8.view(torch.uint8),
                o_c,
                do_fp8.view(torch.uint8),
                stats_c,
                qkv_sc,
                bwd_scales,
                dq_sdpa,
                int(BH), int(H), int(L_q), int(L_kv), int(n_fix_ctas),
                int(q_fp8.stride(0)), int(q_fp8.stride(1)), int(q_fp8.stride(2)),
                int(k_fp8.stride(0)), int(k_fp8.stride(1)), int(k_fp8.stride(2)),
                int(v_fp8.stride(0)), int(v_fp8.stride(1)), int(v_fp8.stride(2)),
                int(o_c.stride(0)), int(o_c.stride(1)), int(o_c.stride(2)),
                int(do_fp8.stride(0)), int(do_fp8.stride(1)), int(do_fp8.stride(2)),
                int(dq_sdpa.stride(0)), int(dq_sdpa.stride(1)), int(dq_sdpa.stride(2)),
                float(sm_scale),
                BLOCK_SCAN=256,
                num_warps=1, num_stages=1, maxnreg=128,
            )
        if obs_ds_flag and ds_live is not None and ds_amax is not None:
            _g26_ds_observe_guarded_kernel[(1,)](
                ds_amax, bwd_scales, qkv_sc, guard_buf, ds_live,
                float(1.0 + _PAD_AMAX_REL_EPS),
                USE_PAD_GUARD=bool(do_kv_pad),
                INLINE_DS=bool(inline_ds_live),
                num_warps=1, num_stages=1, maxnreg=128,
            )

    del do_fp8, bwd_scales, guard_buf, k_bwd_arg, v_bwd_arg, k_pad_base, v_pad_base

    dq_blhd = dq_sdpa.transpose(1, 2)
    dk_blhd = (dk_sdpa_pad[:, :, :L_kv, :] if do_kv_pad else dk_sdpa_pad).transpose(1, 2)
    dv_blhd = (dv_sdpa_pad[:, :, :L_kv, :] if do_kv_pad else dv_sdpa_pad).transpose(1, 2)

    qc = _contig_mat(q_in, out_dtype)
    kc = _contig_mat(k_in, out_dtype)
    vc = _contig_mat(v_in, out_dtype) if has_v0 else kc
    if has_v0:
        v0_exp = v0 if v0_orig_shape == (B, L_kv, H, D) else v0.expand(B, L_kv, H, D)
        v0c = _contig_mat(v0_exp, out_dtype)
    else:
        v0c = kc
    qwc = _contig_mat(q_norm_w, torch.float32 if q_norm_w.dtype == torch.float64 else None) if use_q_norm else qc
    kwc = _contig_mat(k_norm_w, torch.float32 if k_norm_w.dtype == torch.float64 else None) if use_k_norm else kc
    vlc = _contig_mat(v_logit, torch.float32) if (has_v0 and has_v_lam) else qc
    rq = _contig_mat(rstd_q, torch.float32) if use_q_norm else qc
    rk = _contig_mat(rstd_k, torch.float32) if use_k_norm else kc
    cq = _contig_mat(cos_q, torch.float32) if use_rope else qc
    sq = _contig_mat(sin_q, torch.float32) if use_rope else qc
    ck = _contig_mat(cos_k, torch.float32) if use_rope else kc
    sk = _contig_mat(sin_k, torch.float32) if use_rope else kc
    ck, sk, batched_k_rope = _s15._s15_norm_k_rope(ck, sk, use_rope, B, L_kv, int(n_prefix), half_d)

    dk_ext_c = _contig_mat(dk_ext, out_dtype) if has_dk_ext else kc
    dv_ext_c = _contig_mat(dv_ext, out_dtype) if has_dv_ext else kc

    dqo = dq_blhd if dq_blhd.stride(-1) == 1 else dq_blhd.contiguous()
    dko = dk_blhd if dk_blhd.stride(-1) == 1 else dk_blhd.contiguous()
    dvo = dv_blhd if dv_blhd.stride(-1) == 1 else dv_blhd.contiguous()

    # In-place overwrite on contiguous `dqo` (`out_bhld=False` -> `dq_sdpa.transpose(1,2)` is 100% contiguous, saving 537 MB!)
    dq_in_out = dqo if dqo.is_contiguous() else torch.empty_like(qc)
    dk_in_out = dko if (dko.is_contiguous() and not do_kv_pad) else torch.empty_like(kc)

    need_v_copy = bool(has_v0 or has_dv_ext or (not dvo.is_contiguous()))
    if has_v0:
        dv_in_out = dvo if (dvo.is_contiguous() and not do_kv_pad) else torch.empty_like(vc)
        dv0_full = torch.empty_like(v0c)
    elif need_v_copy:
        dv_in_out = torch.empty_like(kc)
        dv0_full = _empty_sentinel(dev, out_dtype)
    else:
        dv_in_out = dvo
        dv0_full = _empty_sentinel(dev, out_dtype)

    h_chunk = 4 if (H % 4 == 0) else (2 if (H % 2 == 0) else 1)
    h_groups = H // h_chunk
    n_bhc = B * h_groups
    # BLOCK_L=16, num_warps=8 keeps each `[16, 64]` fp32 tile at 4 regs/thread (`~68` regs <= maxnreg=128 -> 0/0/0 B spills across all flags!)
    block_l = 16
    block_hd = 64
    n_tiles_q = _ceil_div(L_q, block_l)
    n_tiles_kv = _ceil_div(L_kv, block_l)
    # 2 CTAs/SM x 8 warps = 16 warps/SM (`152 * 2 = 304` CTAs)
    target_ctas = _num_sms(dev) * 2
    n_ctas_q = min(n_tiles_q, max(1, _ceil_div(target_ctas, n_bhc)))
    n_ctas_kv = min(n_tiles_kv, max(1, _ceil_div(target_ctas, n_bhc)))

    n_rows_qp = n_bhc * n_ctas_q
    n_rows_kp = n_bhc * n_ctas_kv
    n_rows_vp = B * n_ctas_kv
    empty_f32 = _empty_sentinel(dev, torch.float32)
    dqw_part = torch.empty((n_rows_qp, D), device=dev, dtype=torch.float32) if use_q_norm else empty_f32
    dkw_part = torch.empty((n_rows_kp, D), device=dev, dtype=torch.float32) if use_k_norm else empty_f32
    dvlam_part = torch.empty((n_rows_vp, H), device=dev, dtype=torch.float32) if (has_v0 and has_v_lam) else empty_f32

    with torch.cuda.device(dev):
        _g26_fa3d_q_prep_bwd_kernel[(n_ctas_q, n_bhc)](
            qc, qwc, rq, cq, sq, dqo, dq_in_out, dqw_part,
            int(dqo.stride(0)), int(dqo.stride(1)), int(dqo.stride(2)),
            int(L_q), int(n_prefix), int(n_tiles_q), int(n_ctas_q),
            H=H, H_CHUNK=h_chunk, HALF_D=half_d,
            USE_Q_NORM=bool(use_q_norm), USE_ROPE=bool(use_rope),
            BLOCK_L=block_l, BLOCK_HD=block_hd,
            num_warps=8, num_stages=1, maxnreg=128,
        )
        _g26_fa3d_kv_prep_bwd_kernel[(n_ctas_kv, n_bhc)](
            kc, vc, v0c, kwc, vlc, rk, ck, sk,
            dko, dvo, dk_ext_c, dv_ext_c,
            dk_in_out, dv_in_out, dv0_full, dkw_part, dvlam_part,
            int(dko.stride(0)), int(dko.stride(1)), int(dko.stride(2)),
            int(dvo.stride(0)), int(dvo.stride(1)), int(dvo.stride(2)),
            int(L_kv), int(n_prefix), int(n_tiles_kv), int(n_ctas_kv),
            H=H, H_CHUNK=h_chunk, HALF_D=half_d,
            USE_K_NORM=bool(use_k_norm), USE_ROPE=bool(use_rope), BATCHED_K_ROPE=bool(batched_k_rope),
            HAS_V0=bool(has_v0), HAS_V_LAM=bool(has_v0 and has_v_lam),
            HAS_DK_EXT=bool(has_dk_ext), HAS_DV_EXT=bool(has_dv_ext),
            COPY_V_PLAIN=bool((not has_v0) and need_v_copy),
            BLOCK_L=block_l, BLOCK_HD=block_hd,
            num_warps=8, num_stages=1, maxnreg=128,
        )

        dqw = torch.empty((D,), device=dev, dtype=torch.float32) if use_q_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dkw = torch.empty((D,), device=dev, dtype=torch.float32) if use_k_norm else torch.empty((0,), device=dev, dtype=torch.float32)
        dv_lam = torch.empty((H,), device=dev, dtype=torch.float32) if (has_v0 and has_v_lam) else torch.empty((0,), device=dev, dtype=torch.float32)
        if use_q_norm or use_k_norm or (has_v0 and has_v_lam):
            _g26_reduce_bwd_parts_kernel[(3,)](
                dqw_part, dkw_part, dvlam_part, dqw, dkw, dv_lam,
                int(n_rows_qp), int(n_rows_kp), int(n_rows_vp), int(H),
                D=D, BLOCK_H=128, BLOCK_R=32,
                USE_Q_NORM=bool(use_q_norm), USE_K_NORM=bool(use_k_norm), HAS_V_LAM=bool(has_v0 and has_v_lam),
                num_warps=4, num_stages=1, maxnreg=128,
            )

    if H == 1:
        # Canonicalize singleton-`H` strides `(L*D, D, L*D, 1) -> (L*D, D, D, 1)` in O(1) metadata (`#3069` [P2-3])!
        dq_in_out = dq_in_out.view(B, L_q, D).unsqueeze(2)
        dk_in_out = dk_in_out.view(B, L_kv, D).unsqueeze(2)
        dv_in_out = dv_in_out.view(B, L_kv, D).unsqueeze(2)
    dv0_ret = _s15._reduce_grad_to_shape(dv0_full, v0_orig_shape, out_dtype) if has_v0 else torch.empty((0,), device=dev, dtype=out_dtype)
    return dq_in_out, dk_in_out, dv_in_out, dv0_ret, dqw, dkw, dv_lam


@torch.library.custom_op("g26_sm103::s15_exec_bwd_kvpad128", mutates_args=())
def _g26_s15_exec_bwd_kvpad128(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    v0: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    v_logit: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    cos_q: torch.Tensor,
    sin_q: torch.Tensor,
    cos_k: torch.Tensor,
    sin_k: torch.Tensor,
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    dk_ext: torch.Tensor,
    dv_ext: torch.Tensor,
    stats: torch.Tensor,
    qkv_scales: torch.Tensor,
    ring_snap: torch.Tensor,
    ds_snap: torch.Tensor,
    plan_meta: torch.Tensor,
    sm_scale: float,
    ds_scale_coef: float,
    hr_do: float,
    n_prefix: int,
    use_q_norm: bool,
    use_k_norm: bool,
    use_rope: bool,
    has_v0: bool,
    has_v_lam: bool,
    has_dk_ext: bool,
    has_dv_ext: bool,
    enable_kv_pad128: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _validate_plan_meta(plan_meta)
    rid, _, _, _, _, delayed_i, do_seeded_i = _s15._s15_unpack_plan_meta(plan_meta)
    delayed = bool(delayed_i)
    do_seeded_at_fwd = bool(do_seeded_i)
    live_ring = _s15._s15_lookup_live_ring(rid) if (delayed and rid > 0) else None
    if (
        live_ring is not None
        and not _s15._s15_is_fake_or_meta(live_ring)
        and not _s15._s15_is_fake_or_meta(ring_snap)
        and ring_snap.numel() > 0
        and live_ring.device == ring_snap.device
        and live_ring.untyped_storage().data_ptr() == ring_snap.untyped_storage().data_ptr()
    ):
        live_ring = None
    dev = q_in.device
    empty_bwd = bool(q_in.shape[0] == 0 or q_in.shape[1] == 0 or q_in.shape[2] == 0 or k_in.shape[1] == 0)
    do_mask = 1 << _s15.S15_SITE_DO
    has_snap = ring_snap.numel() >= _s15.S15_RING_NUM_SITES * _s15.S15_RING_SLOTS
    use_delayed_do = bool(delayed and do_seeded_at_fwd and has_snap)
    already_do_seeded = bool(live_ring is not None and _s15._is_s15_ring_seeded(live_ring, do_mask))
    seed_do_ring = bool(delayed and (not use_delayed_do) and live_ring is not None and (not already_do_seeded) and (not empty_bwd))
    update_next_do = bool((use_delayed_do or already_do_seeded) and delayed and live_ring is not None and (not empty_bwd))
    ring_arg = live_ring if (live_ring is not None and delayed) else torch.empty((0,), device=dev, dtype=torch.int32)
    ring_snap_bwd = ring_snap.contiguous() if (use_delayed_do and not ring_snap.is_contiguous()) else ring_snap
    ds_snap_bwd = ds_snap.contiguous() if (use_delayed_do and not ds_snap.is_contiguous()) else ds_snap
    outs = _g26_run_bwd_kvpad128_impl(
        q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
        rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
        q_fp8, k_fp8, v_fp8, o, do, dk_ext, dv_ext, stats, qkv_scales, ring_arg,
        sm_scale, ds_scale_coef, hr_do, n_prefix,
        use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
        has_dk_ext, has_dv_ext, use_delayed_do, seed_do_ring, update_next_do, enable_kv_pad128,
        scale_ring_override=ring_snap_bwd if use_delayed_do else None,
        ds_snap_override=ds_snap_bwd if use_delayed_do else None,
    )
    if seed_do_ring and live_ring is not None:
        _s15._mark_s15_ring_seeded_after_step0(live_ring, do_mask)
    return outs


@_g26_s15_exec_bwd_kvpad128.register_fake
def _(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, v0: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor, v_logit: torch.Tensor,
    rstd_q: torch.Tensor, rstd_k: torch.Tensor,
    cos_q: torch.Tensor, sin_q: torch.Tensor, cos_k: torch.Tensor, sin_k: torch.Tensor,
    q_fp8: torch.Tensor, k_fp8: torch.Tensor, v_fp8: torch.Tensor,
    o: torch.Tensor, do: torch.Tensor, dk_ext: torch.Tensor, dv_ext: torch.Tensor,
    stats: torch.Tensor, qkv_scales: torch.Tensor, ring_snap: torch.Tensor, ds_snap: torch.Tensor,
    plan_meta: torch.Tensor,
    sm_scale: float, ds_scale_coef: float, hr_do: float, n_prefix: int,
    use_q_norm: bool, use_k_norm: bool, use_rope: bool, has_v0: bool, has_v_lam: bool,
    has_dk_ext: bool, has_dv_ext: bool, enable_kv_pad128: bool,
):
    _ = (ring_snap, ds_snap, sm_scale, ds_scale_coef, hr_do, enable_kv_pad128)
    _validate_plan_meta(plan_meta)
    empty_ring = torch.empty((0,), device=q_in.device, dtype=torch.int32)
    return _s15._s15_bwd_fake_impl(
        q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
        rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
        q_fp8, k_fp8, v_fp8, o, do, dk_ext, dv_ext, stats, qkv_scales, empty_ring,
        n_prefix, use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam, has_dk_ext, has_dv_ext,
    )


def _g26_s15_exec_bwd_ac(*args: Any):
    with _disable_all_autocast():
        return _g26_s15_exec_bwd_kvpad128(*args)


_LIB_G26.impl("s15_exec_bwd_kvpad128", _g26_s15_exec_bwd_ac, "AutocastCUDA")
_LIB_G26.impl("s15_exec_bwd_kvpad128", _g26_s15_exec_bwd_ac, "AutocastCPU")
torch.fx.node._side_effectful_functions.update(
    {
        torch.ops.g26_sm103.s15_exec_bwd_kvpad128,
        torch.ops.g26_sm103.s15_exec_bwd_kvpad128.default,
    }
)


class _G26FA3DFusedFP8SDPAFnImpl(torch.autograd.Function):
    """Unpadded FWD (`_s15_exec_fwd_v2`) + `% 128`-KV-Padded BWD (`g26_sm103::s15_exec_bwd_kvpad128`)."""

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        v0: torch.Tensor | None,
        q_norm_w: torch.Tensor | None,
        k_norm_w: torch.Tensor | None,
        v_logit: torch.Tensor | None,
        cos_q: torch.Tensor | None,
        sin_q: torch.Tensor | None,
        cos_k: torch.Tensor | None,
        sin_k: torch.Tensor | None,
        ring_snap: torch.Tensor,
        ds_snap: torch.Tensor,
        plan_meta: torch.Tensor,
        eps: float,
        sm_scale: float,
        ds_scale_coef: float,
        n_prefix: int,
        out_bhld: bool,
        return_kv: bool,
        headrooms: tuple[float, float, float, float],
        need_bwd: bool,
        enable_kv_pad128: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        dev = q.device
        empty_f = _empty_sentinel(dev, q.dtype)
        empty_f32 = _empty_sentinel(dev, torch.float32)

        use_q_norm = q_norm_w is not None
        use_k_norm = k_norm_w is not None
        use_rope = (cos_q is not None) and (sin_q is not None)
        ck_eff = cos_k if cos_k is not None else cos_q
        sk_eff = sin_k if sin_k is not None else sin_q
        has_v0 = v0 is not None
        has_v_lam = has_v0 and (v_logit is not None)

        if not torch.compiler.is_compiling() and not _s15._s15_is_fake_or_meta(plan_meta):
            rec_pre = _s15._s15_get_plan_rec(plan_meta)
            _, seq_pre, use_del_pre, _, _, del_pre, do_seed_pre = _s15._s15_unpack_plan_meta(plan_meta)
            was_cached_sac = bool(rec_pre[2]) if rec_pre is not None else (seq_pre > 0 and seq_pre in _s15._S15_EXEC_FWD_SEEN)
            if was_cached_sac:
                c_stk, _ = _s15._s15_inspect_ckpt_stack_ex()
                if any(m == "p2" for m, _, _, _ in c_stk):
                    p2_i = max(i for i, (m, _, _, _) in enumerate(c_stk) if m == "p2")
                    if p2_i != len(c_stk) - 1:
                        for _, tr_obj, tr_pos, tr_in_refs in c_stk[p2_i + 1 :]:
                            _s15._s15_get_ckpt_queue(tr_obj).append(
                                (tr_pos, int(use_del_pre), ring_snap, ds_snap, int(del_pre), int(do_seed_pre), tr_in_refs)
                            )

        with _disable_all_autocast():
            o, stats, q_fp8, k_fp8, v_fp8, qkv_scales, rstd_q, rstd_k, k_ret, v_ret = _s15._s15_exec_fwd_v2(
                q, k, v,
                v0 if has_v0 else empty_f,
                q_norm_w if use_q_norm else empty_f32,
                k_norm_w if use_k_norm else empty_f32,
                v_logit if has_v_lam else empty_f32,
                cos_q if use_rope else empty_f32,
                sin_q if use_rope else empty_f32,
                ck_eff if use_rope else empty_f32,
                sk_eff if use_rope else empty_f32,
                ring_snap,
                plan_meta,
                float(eps),
                float(sm_scale),
                int(n_prefix),
                float(headrooms[_s15.S15_SITE_Q]),
                float(headrooms[_s15.S15_SITE_K]),
                float(headrooms[_s15.S15_SITE_V]),
                use_q_norm,
                use_k_norm,
                use_rope,
                has_v0,
                has_v_lam,
                bool(out_bhld),
                bool(return_kv),
                bool(need_bwd),
            )
            if torch.compiler.is_compiling():
                _ = _s15._s15_fence_ring_exec_v2(o)

        if need_bwd:
            if not torch.compiler.is_compiling():
                ctx._s15_plan_rec = _s15._s15_get_plan_rec(plan_meta)
            ctx.save_for_backward(
                q, k, v,
                v0 if has_v0 else empty_f,
                q_norm_w if use_q_norm else empty_f32,
                k_norm_w if use_k_norm else empty_f32,
                v_logit if has_v_lam else empty_f32,
                rstd_q, rstd_k,
                cos_q if use_rope else empty_f32,
                sin_q if use_rope else empty_f32,
                ck_eff if use_rope else empty_f32,
                sk_eff if use_rope else empty_f32,
                q_fp8, k_fp8, v_fp8, o, stats, qkv_scales, ring_snap, ds_snap, plan_meta,
            )
            ctx.meta = (
                float(sm_scale),
                float(ds_scale_coef),
                float(headrooms[_s15.S15_SITE_DO]),
                int(n_prefix),
                use_q_norm,
                use_k_norm,
                use_rope,
                has_v0,
                has_v_lam,
                bool(enable_kv_pad128),
                q.dtype,
                k.dtype,
                v.dtype,
                v0.dtype if has_v0 and v0 is not None else v.dtype,
                q_norm_w.dtype if use_q_norm and q_norm_w is not None else torch.float32,
                k_norm_w.dtype if use_k_norm and k_norm_w is not None else torch.float32,
                v_logit.dtype if has_v_lam and v_logit is not None else torch.float32,
            )
        return o, k_ret, v_ret

    @staticmethod
    def backward(
        ctx: Any,
        grad_o: torch.Tensor | None,
        grad_k_ret: torch.Tensor | None,
        grad_v_ret: torch.Tensor | None,
    ):
        if grad_o is None and grad_k_ret is None and grad_v_ret is None:
            return (None,) * 23
        if not any(ctx.needs_input_grad[i] for i in range(7)):
            return (None,) * 23

        (
            q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
            rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
            q_fp8, k_fp8, v_fp8, o, stats, qkv_scales, ring_snap, ds_snap, plan_meta,
        ) = ctx.saved_tensors
        (
            sm_scale, ds_scale_coef, hr_do, n_prefix,
            use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam, enable_kv_pad128,
            q_dt, k_dt, v_dt, v0_dt, qw_dt, kw_dt, vl_dt,
        ) = ctx.meta

        empty_f = _empty_sentinel(q_in.device, q_in.dtype)
        do_eff = grad_o if grad_o is not None else torch.zeros_like(o)
        has_dk_ext = (grad_k_ret is not None) and (grad_k_ret.numel() > 0)
        has_dv_ext = (grad_v_ret is not None) and (grad_v_ret.numel() > 0)
        if not torch.compiler.is_compiling():
            saved_rec = getattr(ctx, "_s15_plan_rec", None)
            if isinstance(saved_rec, list) and _s15._s15_get_plan_rec(plan_meta) is None and not _s15._s15_is_fake_or_meta(plan_meta):
                plan_meta = _s15._S15PlanMetaTensor._wrap(plan_meta, saved_rec)

        with _disable_all_autocast():
            dq_in, dk_in, dv_in, dv0, dqw, dkw, dv_lam = _g26_s15_exec_bwd_kvpad128(
                q_in, k_in, v_in, v0, q_norm_w, k_norm_w, v_logit,
                rstd_q, rstd_k, cos_q, sin_q, cos_k, sin_k,
                q_fp8, k_fp8, v_fp8, o, do_eff,
                grad_k_ret if has_dk_ext else empty_f,
                grad_v_ret if has_dv_ext else empty_f,
                stats, qkv_scales, ring_snap, ds_snap, plan_meta,
                sm_scale, ds_scale_coef, hr_do, n_prefix,
                use_q_norm, use_k_norm, use_rope, has_v0, has_v_lam,
                has_dk_ext, has_dv_ext, enable_kv_pad128,
            )
            if torch.compiler.is_compiling():
                _ = _s15._s15_fence_ring_exec_v2(dq_in)

        g_q = (dq_in.to(dtype=q_dt) if dq_in.dtype != q_dt else dq_in) if ctx.needs_input_grad[0] else None
        g_k = (dk_in.to(dtype=k_dt) if dk_in.dtype != k_dt else dk_in) if ctx.needs_input_grad[1] else None
        g_v = (dv_in.to(dtype=v_dt) if dv_in.dtype != v_dt else dv_in) if ctx.needs_input_grad[2] else None
        g_v0 = (dv0.to(dtype=v0_dt) if dv0.dtype != v0_dt else dv0) if (has_v0 and ctx.needs_input_grad[3]) else None
        g_qw = (dqw.to(dtype=qw_dt) if dqw.dtype != qw_dt else dqw) if (use_q_norm and ctx.needs_input_grad[4]) else None
        g_kw = (dkw.to(dtype=kw_dt) if dkw.dtype != kw_dt else dkw) if (use_k_norm and ctx.needs_input_grad[5]) else None
        g_vl = (dv_lam.to(dtype=vl_dt) if dv_lam.dtype != vl_dt else dv_lam) if (has_v_lam and ctx.needs_input_grad[6]) else None
        return (g_q, g_k, g_v, g_v0, g_qw, g_kw, g_vl) + (None,) * 16


def g26_fa3d_qkv_prep_fp8_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_norm_w: torch.Tensor | None = None,
    k_norm_w: torch.Tensor | None = None,
    cos_q: torch.Tensor | None = None,
    sin_q: torch.Tensor | None = None,
    cos_k: torch.Tensor | None = None,
    sin_k: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
    amax_ring: torch.Tensor | None = None,
    eps: float = 1e-6,
    sm_scale: float | None = None,
    ds_scale_coef: float = 0.25,
    n_prefix_tokens: int = 0,
    out_bhld: bool = False,
    return_kv: bool = False,
    use_delayed_amax: bool = True,
    headrooms: tuple[float, float, float, float] = _s15.DEFAULT_S15_HEADROOMS,
    enable_kv_pad128: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Public functional `G26-A` `S15` QKV-Prep + Unpadded cuDNN FP8 FWD + `% 128`-KV-Padded Guarded BWD."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D Q/K/V [B, L, H, D], got Q={tuple(q.shape)}, K={tuple(k.shape)}, V={tuple(v.shape)}")
    if q.is_cuda and (q.shape[0] * q.shape[2] > 65535):
        raise ValueError(
            f"g26_fa3d_qkv_prep_fp8_sdpa requires B * H <= 65535 (CUDA grid.y limit), "
            f"got B={q.shape[0]}, H={q.shape[2]} (B*H={q.shape[0] * q.shape[2]})"
        )
    if (not _s15._s15_is_tracing_or_compiling()) and any(
        isinstance(a, torch._subclasses.FakeTensor)
        for a in (q, k, v, v0_resid, q_norm_w, k_norm_w)
        if isinstance(a, torch.Tensor)
    ):
        return _s15.s15_fa3d_qkv_prep_fp8_sdpa(
            q, k, v,
            q_norm_w=q_norm_w, k_norm_w=k_norm_w,
            cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
            v0_resid=v0_resid, v_resid_lambda=v_resid_lambda,
            amax_ring=amax_ring, eps=eps, sm_scale=sm_scale, ds_scale_coef=ds_scale_coef,
            n_prefix_tokens=n_prefix_tokens, out_bhld=out_bhld, return_kv=return_kv,
            use_delayed_amax=use_delayed_amax, headrooms=headrooms,
        )

    for t_nm, t_chk in (("q", q), ("k", k), ("v", v)):
        if t_chk.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"Expected fp16/bf16/fp32 {t_nm}, got {t_chk.dtype}")
    if v0_resid is not None and v0_resid.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Expected fp16/bf16/fp32 v0_resid, got {v0_resid.dtype}")
    D = int(q.shape[-1])
    if D != 128:
        raise ValueError(f"g26_fa3d_qkv_prep_fp8_sdpa requires head_dim D == 128, got D={D}")

    scale = (1.0 / math.sqrt(float(D))) if sm_scale is None else float(sm_scale)
    target_dtype = _resolve_compute_dtype(q)
    if target_dtype not in (torch.bfloat16, torch.float16):
        target_dtype = torch.bfloat16
    ac = (q.is_cuda and torch.is_autocast_enabled("cuda")) or (q.device.type == "cpu" and torch.is_autocast_enabled("cpu"))
    q_in = q.to(dtype=target_dtype) if (ac and q.dtype != target_dtype) else q
    k_in = k.to(dtype=target_dtype) if (ac and k.dtype != target_dtype) else k
    v_in = v.to(dtype=target_dtype) if (ac and v.dtype != target_dtype) else v
    v0_in = (v0_resid.to(dtype=target_dtype) if (ac and v0_resid.dtype != target_dtype) else v0_resid) if v0_resid is not None else None

    v_logit: torch.Tensor | None = None
    if v0_in is not None and v_resid_lambda is not None:
        H_kv = k_in.shape[2]
        if isinstance(v_resid_lambda, torch.Tensor):
            if v_resid_lambda.device != q_in.device:
                raise ValueError(f"v_resid_lambda device {v_resid_lambda.device} != Q device {q_in.device}")
            lf = v_resid_lambda.float()
            if lf.ndim == 0:
                v_logit = lf.expand(H_kv)
            elif lf.ndim == 1 and lf.shape[0] in (1, H_kv):
                v_logit = lf if lf.shape[0] == H_kv else lf.expand(H_kv)
            else:
                raise ValueError(f"Invalid v_resid_lambda shape {tuple(lf.shape)} for H_kv={H_kv}")
        else:
            f_logit = float(v_resid_lambda)
            if f_logit != 0.0:
                v_logit = torch.full((H_kv,), f_logit, device=q_in.device, dtype=torch.float32)

    hr = tuple(float(h_raw) for h_raw in headrooms)
    if len(hr) != _s15.S15_RING_NUM_SITES or not all(0.0 < h_v < float("inf") for h_v in hr):
        raise ValueError(f"Expected {_s15.S15_RING_NUM_SITES} positive finite headrooms, got {hr}")
    if (cos_q is None) != (sin_q is None) or (cos_k is None) != (sin_k is None):
        raise ValueError("cos/sin pairs must both be provided or both be None")
    use_rope = (cos_q is not None) and (sin_q is not None)
    ck_check = cos_k if cos_k is not None else cos_q
    sk_check = sin_k if sin_k is not None else sin_q
    if amax_ring is not None and amax_ring.numel() == 0:
        raise ValueError("amax_ring must have >= 24 int32 elements when provided")

    _s15._validate_s15_fwd_inputs(
        q_in, k_in, v_in, v0_in, q_norm_w, k_norm_w, v_logit,
        cos_q, sin_q, ck_check, sk_check, amax_ring,
        int(n_prefix_tokens),
        q_norm_w is not None, k_norm_w is not None, use_rope,
        v0_in is not None, (v0_in is not None) and (v_logit is not None), bool(return_kv),
    )

    need_bwd = bool(
        torch.is_grad_enabled()
        and any(
            t_c is not None and t_c.requires_grad
            for t_c in (q, k, v, v0_resid, q_in, k_in, v_in, v0_in, q_norm_w, k_norm_w, v_logit)
        )
    )
    empty_shape = bool(q_in.shape[0] == 0 or q_in.shape[1] == 0 or q_in.shape[2] == 0 or k_in.shape[1] == 0)
    ring_arg = amax_ring if amax_ring is not None else _empty_sentinel(q_in.device, torch.int32)
    plan_meta, ring_snap, ds_snap = _s15._s15_begin_fwd_v2(ring_arg, bool(use_delayed_amax), need_bwd, empty_shape)

    cos_k_arg = None if (cos_k is cos_q) else cos_k
    sin_k_arg = None if (sin_k is sin_q) else sin_k
    if torch.compiler.is_compiling():
        if k_in is q_in:
            k_in = k_in.view_as(k_in)
        if v_in is q_in or v_in is k_in:
            v_in = v_in.view_as(v_in)
        if v0_in is not None and (v0_in is q_in or v0_in is k_in or v0_in is v_in):
            v0_in = v0_in.view_as(v0_in)
        if k_norm_w is not None and k_norm_w is q_norm_w:
            k_norm_w = k_norm_w.view_as(k_norm_w)

    o, k_ret, v_ret = _G26FA3DFusedFP8SDPAFnImpl.apply(
        q_in, k_in, v_in, v0_in, q_norm_w, k_norm_w, v_logit,
        cos_q, sin_q, cos_k_arg, sin_k_arg, ring_snap, ds_snap, plan_meta,
        float(eps), scale, float(ds_scale_coef), int(n_prefix_tokens),
        bool(out_bhld), bool(return_kv), hr, need_bwd, bool(enable_kv_pad128),
    )
    if return_kv:
        return o, (k_ret, v_ret)
    return o


# =============================================================================
# 4. Pure-BF16 `(Add+)RMSNorm1 + AsymKV Pool` & Standalone `FA3D` AsymKV Custom Ops
# =============================================================================


_REAL_FLOAT_DTYPES: frozenset[torch.dtype] = frozenset({torch.float16, torch.bfloat16, torch.float32, torch.float64})


def _validate_asymkv_geom(B: int, L_q: int, n_prefix: int, T: int, H: int, W: int, s: int) -> tuple[int, int, int, int]:
    if B < 0 or L_q < 0 or n_prefix < 0 or T < 1 or H < 1 or W < 1 or s < 1:
        raise ValueError(f"Invalid AsymKV geometry B={B}, L_q={L_q}, R={n_prefix}, THW={(T, H, W)}, s={s}")
    if L_q != int(n_prefix) + int(T) * int(H) * int(W):
        raise ValueError(f"L_q={L_q} != n_prefix={n_prefix} + T*H*W={T*H*W}")
    H_k, W_k = _ceil_div(H, s), _ceil_div(W, s)
    cut = int(n_prefix) + int(H) * int(W)
    L_kv = cut + max(0, int(T) - 1) * H_k * W_k if (T > 1 and s > 1) else L_q
    return L_kv, cut, H_k, W_k


_DT_FROM_CODE: dict[int, torch.dtype] = {
    1: torch.bfloat16,
    2: torch.float16,
    3: torch.float32,
    4: torch.float64,
}
_CODE_FROM_DT: dict[torch.dtype, int] = {v: k for k, v in _DT_FROM_CODE.items()}


def _resolve_norm1_lin_dtype(
    x_dt: torch.dtype,
    wq_dt: torch.dtype,
    wk_dt: torch.dtype | None = None,
    wv_dt: torch.dtype | None = None,
    lin_code: int = 0,
) -> torch.dtype:
    w_dts = (wq_dt, wk_dt or wq_dt, wv_dt or wq_dt)
    if x_dt == torch.float64 or any(d == torch.float64 for d in w_dts):
        return torch.float64
    if lin_code in _DT_FROM_CODE:
        return _DT_FROM_CODE[lin_code]
    if x_dt in (torch.bfloat16, torch.float16):
        return x_dt
    for d in w_dts:
        if d in (torch.bfloat16, torch.float16):
            return d
    return torch.float32


def _current_autocast_lin_code(dev: torch.device) -> int:
    if dev.type == "cuda" and torch.is_autocast_enabled("cuda"):
        return _CODE_FROM_DT.get(torch.get_autocast_dtype("cuda"), 0)
    if dev.type == "cpu" and torch.is_autocast_enabled("cpu"):
        return _CODE_FROM_DT.get(torch.get_autocast_dtype("cpu"), 0)
    return 0


def _validate_norm1_asymkv_fwd_tensors(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor,
    norm_w: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    M_q: Any,
    C: Any,
    has_res: bool,
) -> None:
    dev = x_2d.device
    if x_2d.ndim != 2 or x_2d.dtype not in _REAL_FLOAT_DTYPES:
        raise ValueError(f"Expected 2D real-float x_2d, got shape={tuple(x_2d.shape)} dtype={x_2d.dtype}")
    if has_res and (
        res_2d.device != dev
        or res_2d.ndim != 2
        or res_2d.shape[0] != M_q
        or res_2d.shape[1] != C
        or res_2d.dtype not in _REAL_FLOAT_DTYPES
    ):
        raise ValueError(f"res_2d mismatch: shape={tuple(res_2d.shape)} dtype={res_2d.dtype} device={res_2d.device}")
    if norm_w.device != dev or norm_w.ndim != 1 or norm_w.shape[0] != C or norm_w.dtype not in _REAL_FLOAT_DTYPES:
        raise ValueError(f"norm_w mismatch: shape={tuple(norm_w.shape)} dtype={norm_w.dtype} device={norm_w.device}")
    for nm, wt in (("wq", wq), ("wk", wk), ("wv", wv)):
        if wt.device != dev or wt.ndim != 2 or wt.shape[1] != C or wt.dtype not in _REAL_FLOAT_DTYPES:
            raise ValueError(f"{nm} mismatch: shape={tuple(wt.shape)} dtype={wt.dtype} device={wt.device} (C={C})")


def _validate_norm1_asymkv_bwd_tensors(
    x_eff: torch.Tensor,
    norm_w: torch.Tensor,
    rstd: torch.Tensor,
    h_q: torch.Tensor,
    h_kv: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    grad_xsum: torch.Tensor,
    grad_q: torch.Tensor,
    grad_k: torch.Tensor,
    grad_v: torch.Tensor,
    M_q: Any,
    M_kv: Any,
    C: Any,
    has_dsum: bool,
    has_gq: bool,
    has_gk: bool,
    has_gv: bool,
) -> None:
    dev = x_eff.device
    if x_eff.ndim != 2 or x_eff.dtype not in _REAL_FLOAT_DTYPES:
        raise ValueError(f"Expected 2D real-float x_eff, got shape={tuple(x_eff.shape)} dtype={x_eff.dtype}")
    if norm_w.device != dev or norm_w.ndim != 1 or norm_w.shape[0] != C or norm_w.dtype not in _REAL_FLOAT_DTYPES:
        raise ValueError(f"norm_w mismatch: shape={tuple(norm_w.shape)} dtype={norm_w.dtype} device={norm_w.device}")
    exp_rstd_dt = torch.float64 if x_eff.dtype == torch.float64 else torch.float32
    if rstd.device != dev or rstd.ndim != 1 or rstd.shape[0] != M_q or rstd.dtype != exp_rstd_dt:
        raise ValueError(f"rstd mismatch: shape={tuple(rstd.shape)} dtype={rstd.dtype} (expected {exp_rstd_dt}) device={rstd.device}")
    allowed_h_dts = (torch.float64,) if x_eff.dtype == torch.float64 else (torch.float64, torch.float32, torch.bfloat16, torch.float16)
    if h_q.device != dev or h_q.ndim != 2 or h_q.shape[0] != M_q or h_q.shape[1] != C or h_q.dtype not in allowed_h_dts:
        raise ValueError(f"h_q mismatch: shape={tuple(h_q.shape)} dtype={h_q.dtype} device={h_q.device}")
    if h_kv.device != dev or h_kv.ndim != 2 or h_kv.shape[0] != M_kv or h_kv.shape[1] != C or h_kv.dtype != h_q.dtype:
        raise ValueError(f"h_kv mismatch: shape={tuple(h_kv.shape)} dtype={h_kv.dtype} (expected {h_q.dtype}) device={h_kv.device}")
    for nm, wt in (("wq", wq), ("wk", wk), ("wv", wv)):
        if wt.device != dev or wt.ndim != 2 or wt.shape[1] != C or wt.dtype not in _REAL_FLOAT_DTYPES:
            raise ValueError(f"{nm} mismatch: shape={tuple(wt.shape)} dtype={wt.dtype} device={wt.device}")
    if has_dsum and (
        grad_xsum.device != dev
        or grad_xsum.ndim != 2
        or grad_xsum.shape[0] != M_q
        or grad_xsum.shape[1] != C
        or grad_xsum.dtype not in _REAL_FLOAT_DTYPES
    ):
        raise ValueError(f"grad_xsum mismatch: shape={tuple(grad_xsum.shape)} dtype={grad_xsum.dtype}")
    if has_gq and (
        grad_q.device != dev
        or grad_q.ndim != 2
        or grad_q.shape[0] != M_q
        or grad_q.shape[1] != wq.shape[0]
        or grad_q.dtype not in _REAL_FLOAT_DTYPES
    ):
        raise ValueError(f"grad_q mismatch: shape={tuple(grad_q.shape)} dtype={grad_q.dtype}")
    if has_gk and (
        grad_k.device != dev
        or grad_k.ndim != 2
        or grad_k.shape[0] != M_kv
        or grad_k.shape[1] != wk.shape[0]
        or grad_k.dtype not in _REAL_FLOAT_DTYPES
    ):
        raise ValueError(f"grad_k mismatch: shape={tuple(grad_k.shape)} dtype={grad_k.dtype}")
    if has_gv and (
        grad_v.device != dev
        or grad_v.ndim != 2
        or grad_v.shape[0] != M_kv
        or grad_v.shape[1] != wv.shape[0]
        or grad_v.dtype not in _REAL_FLOAT_DTYPES
    ):
        raise ValueError(f"grad_v mismatch: shape={tuple(grad_v.shape)} dtype={grad_v.dtype}")


@torch.library.custom_op("g26_sm103::bf16_norm1_asymkv_qkv_fwd", mutates_args=())
def _g26_bf16_norm1_asymkv_qkv_fwd(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor,
    norm_w: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    B: int,
    L_q: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
    eps: float,
    has_res: bool,
    lin_code: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    L_kv, cut, H_k, W_k = _validate_asymkv_geom(B, L_q, n_prefix, T, H, W, stride)
    if x_2d.ndim != 2:
        raise ValueError(f"Expected 2D x_2d, got shape={tuple(x_2d.shape)}")
    M_q, C = int(x_2d.shape[0]), int(x_2d.shape[1])
    if M_q != B * L_q:
        raise ValueError(f"Shape mismatch: x_2d={tuple(x_2d.shape)}, B*L_q={B*L_q}")
    _validate_norm1_asymkv_fwd_tensors(x_2d, res_2d, norm_w, wq, wk, wv, M_q, C, has_res)

    dt = torch.promote_types(x_2d.dtype, res_2d.dtype) if has_res else x_2d.dtype
    lin_dt = _resolve_norm1_lin_dtype(dt, wq.dtype, wk.dtype, wv.dtype, lin_code)
    rstd_dt = torch.float64 if dt == torch.float64 else torch.float32
    x_2d = _contig_mat(x_2d, dt)
    if has_res:
        res_2d = _contig_mat(res_2d, dt)
    norm_w = _contig_mat(norm_w)
    wq = _contig_mat(wq, lin_dt)
    wk = _contig_mat(wk, lin_dt)
    wv = _contig_mat(wv, lin_dt)
    M_kv = B * L_kv
    dev = x_2d.device

    if M_q == 0 or C == 0:
        xs_0 = torch.zeros((M_q, C), device=dev, dtype=dt) if has_res else torch.empty((0,), device=dev, dtype=dt)
        rstd_0 = (
            torch.full((M_q,), 1.0 / math.sqrt(max(float(eps), 1e-30)), device=dev, dtype=rstd_dt)
            if M_q > 0
            else torch.empty((0,), device=dev, dtype=rstd_dt)
        )
        hq_0 = torch.empty((M_q, C), device=dev, dtype=lin_dt)
        hkv_0 = torch.empty((M_kv, C), device=dev, dtype=lin_dt)
        q_0 = torch.zeros((M_q, int(wq.shape[0])), device=dev, dtype=lin_dt)
        k_0 = torch.zeros((M_kv, int(wk.shape[0])), device=dev, dtype=lin_dt)
        v_0 = torch.zeros((M_kv, int(wv.shape[0])), device=dev, dtype=lin_dt)
        return xs_0, rstd_0, hq_0, hkv_0, q_0, k_0, v_0

    use_triton = (
        _HAS_TRITON
        and x_2d.is_cuda
        and dt in (torch.bfloat16, torch.float16, torch.float32)
        and dt == lin_dt
        and C in _SUPPORTED_ASYM_C
        and stride in (2, 3, 4)
        and T > 1
        and (M_q * C <= _MAX_TRITON_ELEMS)
    )
    if use_triton:
        x_sum = torch.empty((M_q, C), device=dev, dtype=dt) if has_res else torch.empty((0,), device=dev, dtype=dt)
        h_q = torch.empty((M_q, C), device=dev, dtype=lin_dt)
        rstd = torch.empty((M_q,), device=dev, dtype=torch.float32)
        h_kv = torch.empty((M_kv, C), device=dev, dtype=lin_dt)
        block_c = _next_pow2(C)
        if M_q > 262144:
            rpp, ns = 4, 1
        elif has_res or M_q >= 65536:
            rpp, ns = 1, 1
        else:
            rpp, ns = 2, 3
        n_progs_norm = _ceil_div(M_q, rpp)
        nw_norm = 4 if block_c <= 2048 else 8

        pool_bl = 16 if stride <= 2 else 8
        pool_bc = min(128, block_c)
        n_c_tiles = _ceil_div(C, pool_bc)
        n_pool = max(0, T - 1) * H_k * W_k
        n_tiles_copy = _ceil_div(cut, pool_bl)
        n_tiles_pool = _ceil_div(n_pool, pool_bl)
        n_tiles_l_tot = max(1, n_tiles_copy + n_tiles_pool)
        if n_progs_norm < (1 << 31) and n_c_tiles <= 65535 and (B * n_tiles_l_tot < (1 << 31)):
            with torch.cuda.device(dev):
                _g26_add_rmsnorm_fwd_kernel[(n_progs_norm,)](
                    x_2d, res_2d if has_res else x_2d, norm_w,
                    x_sum if has_res else h_q, h_q, rstd,
                    int(M_q), C=C, RPP=rpp, NS=ns, BLOCK_C=block_c, eps=float(eps), HAS_RES=bool(has_res),
                    num_warps=nw_norm, maxnreg=128,
                )
                _g26_asymkv_pool_fwd_kernel[(B * n_tiles_l_tot, n_c_tiles)](
                    h_q, h_kv,
                    int(L_q), int(L_kv), int(cut), int(n_pool),
                    int(n_tiles_copy), int(n_tiles_l_tot),
                    int(H), int(W), int(H_k), int(W_k), int(C),
                    STRIDE=int(stride), BLOCK_L=pool_bl, BLOCK_C=pool_bc,
                    num_warps=4, num_stages=1, maxnreg=128,
                )
            q = F.linear(h_q, wq)
            k = F.linear(h_kv, wk)
            v = F.linear(h_kv, wv)
            return x_sum, rstd, h_q, h_kv, q, k, v

    with _disable_all_autocast():
        acc_dt = torch.float64 if dt == torch.float64 else torch.float32
        x_eff = (x_2d + res_2d).to(dtype=dt) if has_res else x_2d
        xf = x_eff.to(dtype=acc_dt)
        rstd_f = torch.rsqrt(xf.square().mean(dim=-1) + float(eps))
        h_q_norm = (xf * rstd_f.unsqueeze(-1) * norm_w.to(dtype=acc_dt)).to(dtype=dt)
        h_kv_norm = _asymkv_pool_py(h_q_norm.view(B, L_q, C), n_prefix, T, H, W, stride).reshape(M_kv, C)
        h_q = (h_q_norm.to(dtype=lin_dt) if h_q_norm.dtype != lin_dt else h_q_norm).contiguous()
        h_kv = (h_kv_norm.to(dtype=lin_dt) if h_kv_norm.dtype != lin_dt else h_kv_norm).contiguous()
        if (not _s15._s15_is_fake_or_meta(h_kv)) and h_kv.numel() > 0 and h_kv.data_ptr() == h_q.data_ptr():
            h_kv = h_kv.clone(memory_format=torch.contiguous_format)
        q = F.linear(h_q, wq)
        k = F.linear(h_kv, wk)
        v = F.linear(h_kv, wv)
        if has_res:
            xs_ret = x_eff.contiguous()
            if (
                (not _s15._s15_is_fake_or_meta(xs_ret))
                and xs_ret.numel() > 0
                and (xs_ret.data_ptr() == x_2d.data_ptr() or xs_ret.data_ptr() == res_2d.data_ptr())
            ):
                xs_ret = xs_ret.clone(memory_format=torch.contiguous_format)
        else:
            xs_ret = torch.empty((0,), device=dev, dtype=dt)
        return xs_ret, rstd_f.to(dtype=rstd_dt).contiguous(), h_q, h_kv, q, k, v


@_g26_bf16_norm1_asymkv_qkv_fwd.register_fake
def _(
    x_2d: torch.Tensor, res_2d: torch.Tensor, norm_w: torch.Tensor,
    wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor,
    B: int, L_q: int, n_prefix: int, T: int, H: int, W: int, stride: int, eps: float, has_res: bool,
    lin_code: int = 0,
):
    _ = eps
    L_kv, _, _, _ = _validate_asymkv_geom(B, L_q, n_prefix, T, H, W, stride)
    if x_2d.ndim != 2:
        raise ValueError(f"Expected 2D x_2d, got shape={tuple(x_2d.shape)}")
    M_q, C = x_2d.shape[0], x_2d.shape[1]
    if M_q != B * L_q:
        raise ValueError(f"Shape mismatch: x_2d={tuple(x_2d.shape)}, B*L_q={B*L_q}")
    _validate_norm1_asymkv_fwd_tensors(x_2d, res_2d, norm_w, wq, wk, wv, M_q, C, has_res)
    M_kv = B * L_kv
    dev = x_2d.device
    dt = torch.promote_types(x_2d.dtype, res_2d.dtype) if has_res else x_2d.dtype
    lin_dt = _resolve_norm1_lin_dtype(dt, wq.dtype, wk.dtype, wv.dtype, lin_code)
    rstd_dt = torch.float64 if dt == torch.float64 else torch.float32
    xs = torch.empty((M_q, C), device=dev, dtype=dt) if has_res else torch.empty((0,), device=dev, dtype=dt)
    rstd = torch.empty((M_q,), device=dev, dtype=rstd_dt)
    hq = torch.empty((M_q, C), device=dev, dtype=lin_dt)
    hkv = torch.empty((M_kv, C), device=dev, dtype=lin_dt)
    q = torch.empty((M_q, wq.shape[0]), device=dev, dtype=lin_dt)
    k = torch.empty((M_kv, wk.shape[0]), device=dev, dtype=lin_dt)
    v = torch.empty((M_kv, wv.shape[0]), device=dev, dtype=lin_dt)
    return xs, rstd, hq, hkv, q, k, v


def _g26_bf16_norm1_asymkv_qkv_fwd_ac_cuda(
    x_2d: torch.Tensor, res_2d: torch.Tensor, norm_w: torch.Tensor,
    wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor,
    B: int, L_q: int, n_prefix: int, T: int, H: int, W: int, stride: int, eps: float, has_res: bool,
    lin_code: int = 0,
):
    lc = lin_code if lin_code != 0 else _CODE_FROM_DT.get(torch.get_autocast_dtype("cuda"), 0)
    with torch.amp.autocast("cuda", enabled=False):
        return _g26_bf16_norm1_asymkv_qkv_fwd(
            x_2d, res_2d, norm_w, wq, wk, wv,
            B, L_q, n_prefix, T, H, W, stride, eps, has_res, lc,
        )


def _g26_bf16_norm1_asymkv_qkv_fwd_ac_cpu(
    x_2d: torch.Tensor, res_2d: torch.Tensor, norm_w: torch.Tensor,
    wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor,
    B: int, L_q: int, n_prefix: int, T: int, H: int, W: int, stride: int, eps: float, has_res: bool,
    lin_code: int = 0,
):
    lc = lin_code if lin_code != 0 else _CODE_FROM_DT.get(torch.get_autocast_dtype("cpu"), 0)
    with torch.amp.autocast("cpu", enabled=False):
        return _g26_bf16_norm1_asymkv_qkv_fwd(
            x_2d, res_2d, norm_w, wq, wk, wv,
            B, L_q, n_prefix, T, H, W, stride, eps, has_res, lc,
        )


_LIB_G26.impl("bf16_norm1_asymkv_qkv_fwd", _g26_bf16_norm1_asymkv_qkv_fwd_ac_cuda, "AutocastCUDA")
_LIB_G26.impl("bf16_norm1_asymkv_qkv_fwd", _g26_bf16_norm1_asymkv_qkv_fwd_ac_cpu, "AutocastCPU")


@torch.library.custom_op("g26_sm103::bf16_norm1_asymkv_qkv_bwd", mutates_args=())
def _g26_bf16_norm1_asymkv_qkv_bwd(
    x_eff: torch.Tensor,
    norm_w: torch.Tensor,
    rstd: torch.Tensor,
    h_q: torch.Tensor,
    h_kv: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    grad_xsum: torch.Tensor,
    grad_q: torch.Tensor,
    grad_k: torch.Tensor,
    grad_v: torch.Tensor,
    B: int,
    L_q: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
    eps: float,
    has_dsum: bool,
    has_gq: bool,
    has_gk: bool,
    has_gv: bool,
    need_dh: bool,
    need_dnw: bool,
    need_dwq: bool,
    need_dwk: bool,
    need_dwv: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    L_kv, cut, H_k, W_k = _validate_asymkv_geom(B, L_q, n_prefix, T, H, W, stride)
    if x_eff.ndim != 2:
        raise ValueError(f"Expected 2D x_eff, got shape={tuple(x_eff.shape)}")
    M_q, C = int(x_eff.shape[0]), int(x_eff.shape[1])
    if M_q != B * L_q:
        raise ValueError(f"Shape mismatch: x_eff={tuple(x_eff.shape)}, B*L_q={B*L_q}")
    M_kv = B * L_kv
    _validate_norm1_asymkv_bwd_tensors(
        x_eff, norm_w, rstd, h_q, h_kv, wq, wk, wv,
        grad_xsum, grad_q, grad_k, grad_v,
        M_q, M_kv, C, has_dsum, has_gq, has_gk, has_gv,
    )

    dev, dt = x_eff.device, x_eff.dtype
    lin_dt = h_q.dtype
    dnw_dt = torch.float64 if dt == torch.float64 else torch.float32

    x_eff = _contig_mat(x_eff)
    norm_w = _contig_mat(norm_w)
    rstd = _contig_mat(rstd)
    h_q = _contig_mat(h_q)
    h_kv = _contig_mat(h_kv)
    wq = _contig_mat(wq, lin_dt)
    wk = _contig_mat(wk, lin_dt)
    wv = _contig_mat(wv, lin_dt)

    def _e0_x() -> torch.Tensor:
        return torch.empty((0,), device=dev, dtype=dt)

    def _e0_lin() -> torch.Tensor:
        return torch.empty((0,), device=dev, dtype=lin_dt)

    def _e0_dnw() -> torch.Tensor:
        return torch.empty((0,), device=dev, dtype=dnw_dt)

    gq_c = _contig_mat(grad_q, lin_dt) if has_gq else _e0_lin()
    gk_c = _contig_mat(grad_k, lin_dt) if has_gk else _e0_lin()
    gv_c = _contig_mat(grad_v, lin_dt) if has_gv else _e0_lin()
    dsum_c = _contig_mat(grad_xsum, dt) if has_dsum else _e0_x()

    if M_q == 0 or C == 0:
        dx_0 = torch.zeros((M_q, C), device=dev, dtype=dt) if need_dh else _e0_x()
        dnw_0 = torch.zeros((C,), device=dev, dtype=dnw_dt) if need_dnw else _e0_dnw()
        dwq_0 = torch.zeros((int(wq.shape[0]), C), device=dev, dtype=lin_dt) if need_dwq else _e0_lin()
        dwk_0 = torch.zeros((int(wk.shape[0]), C), device=dev, dtype=lin_dt) if need_dwk else _e0_lin()
        dwv_0 = torch.zeros((int(wv.shape[0]), C), device=dev, dtype=lin_dt) if need_dwv else _e0_lin()
        return dx_0, dnw_0, dwq_0, dwk_0, dwv_0

    dwq = torch.mm(gq_c.t(), h_q) if (need_dwq and has_gq) else (torch.zeros((int(wq.shape[0]), C), device=dev, dtype=lin_dt) if need_dwq else _e0_lin())
    dwk = torch.mm(gk_c.t(), h_kv) if (need_dwk and has_gk) else (torch.zeros((int(wk.shape[0]), C), device=dev, dtype=lin_dt) if need_dwk else _e0_lin())
    dwv = torch.mm(gv_c.t(), h_kv) if (need_dwv and has_gv) else (torch.zeros((int(wv.shape[0]), C), device=dev, dtype=lin_dt) if need_dwv else _e0_lin())

    if not (need_dh or need_dnw):
        return _e0_x(), _e0_dnw(), dwq, dwk, dwv

    # Residual-only backward (`has_gq == False and has_gk == False and has_gv == False`; `#3063` [P1-6a]):
    # Skip RMSNorm backward completely so unused `norm_w` NaNs or `x_eff == 0, eps == 0` (`0 * Inf`) never corrupt `dx`!
    if not (has_gq or has_gk or has_gv):
        if need_dh:
            dx_only = dsum_c.clone(memory_format=torch.contiguous_format) if has_dsum else torch.zeros((M_q, C), device=dev, dtype=dt)
        else:
            dx_only = _e0_x()
        dnw_only = torch.zeros((C,), device=dev, dtype=dnw_dt) if need_dnw else _e0_dnw()
        return dx_only, dnw_only, dwq, dwk, dwv

    dq_h = torch.mm(gq_c, wq) if has_gq else _e0_lin()
    has_dkv = bool(has_gk or has_gv)
    if has_gk and has_gv:
        dkv_h = torch.mm(gk_c, wk)
        dkv_h.addmm_(gv_c, wv)  # beta=1, alpha=1 in-place Tensor Core epilogue!
    elif has_gk:
        dkv_h = torch.mm(gk_c, wk)
    elif has_gv:
        dkv_h = torch.mm(gv_c, wv)
    else:
        dkv_h = _e0_lin()

    use_triton = (
        _HAS_TRITON
        and x_eff.is_cuda
        and dt in (torch.bfloat16, torch.float16, torch.float32)
        and dt == lin_dt
        and C in _SUPPORTED_ASYM_C
        and stride in (2, 3, 4)
        and T > 1
        and (M_q * C <= _MAX_TRITON_ELEMS)
    )
    if use_triton:
        dx_tot = torch.empty((M_q, C), device=dev, dtype=dt)
        block_c = _next_pow2(C)
        block_r_bwd = 1 if block_c >= 4096 else 2
        n_progs = min(max(1, _ceil_div(M_q, block_r_bwd)), _num_sms(dev) * 2)
        dw_part = torch.empty((n_progs, C), device=dev, dtype=torch.float32)
        with torch.cuda.device(dev):
            _g26_rmsnorm_asymkv_unpool_dsum_bwd_kernel[(n_progs,)](
                x_eff, norm_w, rstd,
                dq_h if has_gq else x_eff,
                dkv_h if has_dkv else x_eff,
                dsum_c if has_dsum else x_eff,
                dx_tot, dw_part,
                int(M_q), int(L_q), int(L_kv), int(cut),
                int(H), int(W), int(H_k), int(W_k),
                C=C, BLOCK_R=block_r_bwd, BLOCK_C=block_c, STRIDE=int(stride),
                HAS_DQ=bool(has_gq), HAS_DKV=bool(has_dkv), HAS_DSUM=bool(has_dsum),
                num_warps=8 if block_c >= 1024 else 4, num_stages=1, maxnreg=128,
            )
            if need_dnw:
                dnw = torch.empty((C,), device=dev, dtype=torch.float32)
                red_bc = min(128, block_c)
                _g26_reduce_dw_parts_kernel[(_ceil_div(C, red_bc),)](
                    dw_part, dnw, int(n_progs), int(C),
                    BLOCK_C=red_bc, BLOCK_R=32,
                    num_warps=4, num_stages=1, maxnreg=128,
                )
            else:
                dnw = _e0_dnw()
        del dw_part
        return (dx_tot if need_dh else _e0_x()), dnw, dwq, dwk, dwv

    with _disable_all_autocast():
        acc_dt = torch.float64 if (dt == torch.float64 or lin_dt == torch.float64) else torch.float32
        xf = x_eff.to(dtype=acc_dt)
        rf = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + float(eps)) if acc_dt == torch.float64 else rstd.to(dtype=acc_dt).unsqueeze(-1)
        x_hat = xf * rf
        dh_f = torch.zeros((M_q, C), device=dev, dtype=acc_dt)
        if has_gq:
            dh_f = dh_f + dq_h.to(dtype=acc_dt)
        if has_dkv:
            dh_f = dh_f + _asymkv_unpool_py(dkv_h.view(B, L_kv, C), n_prefix, T, H, W, stride, dt).reshape(M_q, C)
        dnw_f = (dh_f * x_hat).sum(dim=0)
        u = dh_f * norm_w.to(dtype=acc_dt)
        dx_f = rf * (u - x_hat * (u * x_hat).mean(dim=-1, keepdim=True))
        dx_round = dx_f.to(dtype=dt)
        if has_dsum:
            dx_round = (dx_round.to(dtype=acc_dt) + dsum_c.to(dtype=acc_dt)).to(dtype=dt)
        dnw_ret = dnw_f.to(dtype=dnw_dt)
        return (dx_round.contiguous() if need_dh else _e0_x()), (dnw_ret.contiguous() if need_dnw else _e0_dnw()), dwq, dwk, dwv


@_g26_bf16_norm1_asymkv_qkv_bwd.register_fake
def _(
    x_eff: torch.Tensor, norm_w: torch.Tensor, rstd: torch.Tensor, h_q: torch.Tensor, h_kv: torch.Tensor,
    wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor,
    grad_xsum: torch.Tensor, grad_q: torch.Tensor, grad_k: torch.Tensor, grad_v: torch.Tensor,
    B: int, L_q: int, n_prefix: int, T: int, H: int, W: int, stride: int, eps: float,
    has_dsum: bool, has_gq: bool, has_gk: bool, has_gv: bool,
    need_dh: bool, need_dnw: bool, need_dwq: bool, need_dwk: bool, need_dwv: bool,
):
    _ = eps
    L_kv, _, _, _ = _validate_asymkv_geom(B, L_q, n_prefix, T, H, W, stride)
    if x_eff.ndim != 2:
        raise ValueError(f"Expected 2D x_eff, got shape={tuple(x_eff.shape)}")
    M_q, C = x_eff.shape[0], x_eff.shape[1]
    if M_q != B * L_q:
        raise ValueError(f"Shape mismatch: x_eff={tuple(x_eff.shape)}, B*L_q={B*L_q}")
    M_kv = B * L_kv
    _validate_norm1_asymkv_bwd_tensors(
        x_eff, norm_w, rstd, h_q, h_kv, wq, wk, wv,
        grad_xsum, grad_q, grad_k, grad_v,
        M_q, M_kv, C, has_dsum, has_gq, has_gk, has_gv,
    )
    dev, dt = x_eff.device, x_eff.dtype
    lin_dt = h_q.dtype
    dnw_dt = torch.float64 if dt == torch.float64 else torch.float32
    dx = torch.empty((M_q, C), device=dev, dtype=dt) if need_dh else torch.empty((0,), device=dev, dtype=dt)
    dnw = torch.empty((C,), device=dev, dtype=dnw_dt) if need_dnw else torch.empty((0,), device=dev, dtype=dnw_dt)
    dwq = torch.empty((wq.shape[0], wq.shape[1]), device=dev, dtype=lin_dt) if need_dwq else torch.empty((0,), device=dev, dtype=lin_dt)
    dwk = torch.empty((wk.shape[0], wk.shape[1]), device=dev, dtype=lin_dt) if need_dwk else torch.empty((0,), device=dev, dtype=lin_dt)
    dwv = torch.empty((wv.shape[0], wv.shape[1]), device=dev, dtype=lin_dt) if need_dwv else torch.empty((0,), device=dev, dtype=lin_dt)
    return dx, dnw, dwq, dwk, dwv


def _g26_bf16_norm1_asymkv_qkv_bwd_ac(*args: Any):
    with _disable_all_autocast():
        return _g26_bf16_norm1_asymkv_qkv_bwd(*args)


_LIB_G26.impl("bf16_norm1_asymkv_qkv_bwd", _g26_bf16_norm1_asymkv_qkv_bwd_ac, "AutocastCUDA")
_LIB_G26.impl("bf16_norm1_asymkv_qkv_bwd", _g26_bf16_norm1_asymkv_qkv_bwd_ac, "AutocastCPU")


def _bf16_norm1_asymkv_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    ctx.set_materialize_grads(False)
    x_2d, res_2d, norm_w, wq, wk, wv, B, L_q, n_prefix, T, H, W, stride, eps, has_res, _lin_code = inputs
    x_sum, rstd, h_q, h_kv, _q, _k, _v = output
    if has_res:
        ctx.mark_non_differentiable(rstd, h_q, h_kv)
    else:
        ctx.mark_non_differentiable(x_sum, rstd, h_q, h_kv)
    sum_dt = torch.promote_types(x_2d.dtype, res_2d.dtype) if has_res else x_2d.dtype
    x_eff = x_sum if has_res else (x_2d.to(dtype=sum_dt) if x_2d.dtype != sum_dt else x_2d)
    ctx.save_for_backward(x_eff, norm_w, rstd, h_q, h_kv, wq, wk, wv)
    ctx.meta = (
        int(B), int(L_q), int(n_prefix), int(T), int(H), int(W), int(stride), float(eps), bool(has_res),
        x_2d.dtype, res_2d.dtype if has_res else x_2d.dtype,
        norm_w.dtype, wq.dtype, wk.dtype, wv.dtype,
    )


def _bf16_norm1_asymkv_bwd_bridge(
    ctx: Any,
    grad_xsum: torch.Tensor | None,
    _grad_rstd: torch.Tensor | None,
    _grad_hq: torch.Tensor | None,
    _grad_hkv: torch.Tensor | None,
    grad_q: torch.Tensor | None,
    grad_k: torch.Tensor | None,
    grad_v: torch.Tensor | None,
):
    if grad_xsum is None and grad_q is None and grad_k is None and grad_v is None:
        return (None,) * 16
    x_eff, norm_w, rstd, h_q, h_kv, wq, wk, wv = ctx.saved_tensors
    B, L_q, n_prefix, T, H, W, stride, eps, has_res, x_dt, r_dt, nw_dt, wq_dt, wk_dt, wv_dt = ctx.meta

    any_qkv_grad = (grad_q is not None) or (grad_k is not None) or (grad_v is not None)
    need_dx = bool(ctx.needs_input_grad[0])
    need_dres = bool(has_res and ctx.needs_input_grad[1])
    # Emit `None` (never zeros!) for weights whose output did not participate in backward — `register_autograd`
    # preserves `None` tangents even under `torch.compile(backend="aot_eager"|"inductor")` (`#3063` [P1-3])!
    need_dnw = bool(ctx.needs_input_grad[2] and any_qkv_grad)
    need_dwq = bool(ctx.needs_input_grad[3] and (grad_q is not None))
    need_dwk = bool(ctx.needs_input_grad[4] and (grad_k is not None))
    need_dwv = bool(ctx.needs_input_grad[5] and (grad_v is not None))
    need_dh = bool((need_dx or need_dres) and (any_qkv_grad or (has_res and grad_xsum is not None)))

    empty_x = torch.empty((0,), device=x_eff.device, dtype=x_eff.dtype)
    empty_lin = torch.empty((0,), device=h_q.device, dtype=h_q.dtype)
    has_dsum = bool(has_res and grad_xsum is not None)
    has_gq = bool(grad_q is not None)
    has_gk = bool(grad_k is not None)
    has_gv = bool(grad_v is not None)

    with _disable_all_autocast():
        dx_tot, dnw, dwq, dwk, dwv = _g26_bf16_norm1_asymkv_qkv_bwd(
            x_eff, norm_w, rstd, h_q, h_kv, wq, wk, wv,
            grad_xsum if has_dsum else empty_x,
            grad_q if has_gq else empty_lin,
            grad_k if has_gk else empty_lin,
            grad_v if has_gv else empty_lin,
            B, L_q, n_prefix, T, H, W, stride, eps,
            has_dsum, has_gq, has_gk, has_gv,
            need_dh, need_dnw, need_dwq, need_dwk, need_dwv,
        )

    g_x = ((dx_tot.to(dtype=x_dt) if dx_tot.dtype != x_dt else dx_tot) if need_dh else torch.zeros_like(x_eff, dtype=x_dt)) if (need_dx and (any_qkv_grad or (has_res and grad_xsum is not None))) else None
    g_r = ((dx_tot.to(dtype=r_dt) if dx_tot.dtype != r_dt else dx_tot) if need_dh else torch.zeros_like(x_eff, dtype=r_dt)) if (need_dres and (any_qkv_grad or (has_res and grad_xsum is not None))) else None
    g_nw = (dnw.to(dtype=nw_dt) if dnw.dtype != nw_dt else dnw) if need_dnw else None
    g_wq = (dwq.to(dtype=wq_dt) if dwq.dtype != wq_dt else dwq) if need_dwq else None
    g_wk = (dwk.to(dtype=wk_dt) if dwk.dtype != wk_dt else dwk) if need_dwk else None
    g_wv = (dwv.to(dtype=wv_dt) if dwv.dtype != wv_dt else dwv) if need_dwv else None
    return (g_x, g_r, g_nw, g_wq, g_wk, g_wv) + (None,) * 10


_g26_bf16_norm1_asymkv_qkv_fwd.register_autograd(
    _bf16_norm1_asymkv_bwd_bridge, setup_context=_bf16_norm1_asymkv_setup_ctx
)


class _G26BF16Norm1AsymKVQKVFn:
    """Compatibility `.apply(...)` facade dispatching directly through `register_autograd`-backed `g26_bf16_norm1_asymkv_qkv`."""

    @staticmethod
    def apply(
        x_2d: torch.Tensor,
        res_2d: torch.Tensor | None,
        norm_w: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        B: int,
        L_q: int,
        n_prefix: int,
        T: int,
        H: int,
        W: int,
        stride: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return g26_bf16_norm1_asymkv_qkv(
            x_2d, res_2d, norm_w, wq, wk, wv, B, L_q, n_prefix, T, H, W, stride, eps
        )


@torch.library.custom_op("g26_sm103::asymkv_pool_fwd", mutates_args=())
def _g26_asymkv_pool_op_fwd(
    x_2d: torch.Tensor,
    B: int,
    L_q: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
) -> torch.Tensor:
    x_2d = _contig_mat(x_2d)
    L_kv, cut, H_k, W_k = _validate_asymkv_geom(B, L_q, n_prefix, T, H, W, stride)
    if x_2d.ndim != 2 or x_2d.dtype not in _REAL_FLOAT_DTYPES:
        raise ValueError(f"Expected 2D real-float x_2d, got shape={tuple(x_2d.shape)} dtype={x_2d.dtype}")
    M_q, C = int(x_2d.shape[0]), int(x_2d.shape[1])
    if M_q != B * L_q:
        raise ValueError(f"Expected M_q={B*L_q}, got {M_q}")
    M_kv = B * L_kv
    if M_q == 0 or C == 0:
        return torch.empty((M_kv, C), device=x_2d.device, dtype=x_2d.dtype)
    pool_bl = 16 if stride <= 2 else 8
    pool_bc = min(128, _next_pow2(C))
    n_c = _ceil_div(C, pool_bc)
    n_pool = max(0, T - 1) * H_k * W_k
    n_tiles_copy = _ceil_div(cut, pool_bl)
    n_tiles_pool = _ceil_div(n_pool, pool_bl)
    n_tiles_l_tot = max(1, n_tiles_copy + n_tiles_pool)
    if (
        _HAS_TRITON
        and x_2d.is_cuda
        and x_2d.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and stride in (2, 3, 4)
        and T > 1
        and (M_q * C <= _MAX_TRITON_ELEMS)
        and n_c <= 65535
        and (B * n_tiles_l_tot < (1 << 31))
    ):
        y = torch.empty((M_kv, C), device=x_2d.device, dtype=x_2d.dtype)
        with torch.cuda.device(x_2d.device):
            _g26_asymkv_pool_fwd_kernel[(B * n_tiles_l_tot, n_c)](
                x_2d, y, int(L_q), int(L_kv), int(cut), int(n_pool),
                int(n_tiles_copy), int(n_tiles_l_tot),
                int(H), int(W), int(H_k), int(W_k), int(C),
                STRIDE=int(stride), BLOCK_L=pool_bl, BLOCK_C=pool_bc,
                num_warps=4, num_stages=1, maxnreg=128,
            )
        return y
    with _disable_all_autocast():
        return _asymkv_pool_py(x_2d.view(B, L_q, C), n_prefix, T, H, W, stride).reshape(M_kv, C)


@_g26_asymkv_pool_op_fwd.register_fake
def _(x_2d: torch.Tensor, B: int, L_q: int, n_prefix: int, T: int, H: int, W: int, stride: int):
    L_kv, _, _, _ = _validate_asymkv_geom(B, L_q, n_prefix, T, H, W, stride)
    if x_2d.ndim != 2 or x_2d.dtype not in _REAL_FLOAT_DTYPES:
        raise ValueError(f"Expected 2D real-float x_2d, got shape={tuple(x_2d.shape)} dtype={x_2d.dtype}")
    if x_2d.shape[0] != B * L_q:
        raise ValueError(f"Expected M_q={B*L_q}, got {x_2d.shape[0]}")
    return torch.empty((B * L_kv, x_2d.shape[1]), device=x_2d.device, dtype=x_2d.dtype)


@torch.library.custom_op("g26_sm103::asymkv_unpool_add3_bwd", mutates_args=())
def _g26_asymkv_unpool_add3_op_bwd(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    B: int,
    L_q: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
    C: int,
    has_dq: bool,
    has_dk: bool,
    has_dv: bool,
) -> torch.Tensor:
    L_kv, cut, H_k, W_k = _validate_asymkv_geom(B, L_q, n_prefix, T, H, W, stride)
    if C < 0:
        raise ValueError(f"Expected C >= 0, got {C}")
    M_q, M_kv = B * L_q, B * L_kv
    ref = dq if has_dq else (dk if has_dk else dv)
    dev, dt = ref.device, ref.dtype
    if dt not in _REAL_FLOAT_DTYPES:
        raise ValueError(f"Expected real-float dtype, got {dt}")
    if has_dq and (dq.device != dev or tuple(dq.shape) != (M_q, C) or dq.dtype not in _REAL_FLOAT_DTYPES):
        raise ValueError(f"dq mismatch: shape={tuple(dq.shape)} dtype={dq.dtype} device={dq.device}")
    if has_dk and (dk.device != dev or tuple(dk.shape) != (M_kv, C) or dk.dtype not in _REAL_FLOAT_DTYPES):
        raise ValueError(f"dk mismatch: shape={tuple(dk.shape)} dtype={dk.dtype} device={dk.device}")
    if has_dv and (dv.device != dev or tuple(dv.shape) != (M_kv, C) or dv.dtype not in _REAL_FLOAT_DTYPES):
        raise ValueError(f"dv mismatch: shape={tuple(dv.shape)} dtype={dv.dtype} device={dv.device}")
    if M_q == 0 or C == 0 or not (has_dq or has_dk or has_dv):
        return torch.zeros((M_q, C), device=dev, dtype=dt)
    dq_c = _contig_mat(dq, dt) if has_dq else ref
    dk_c = _contig_mat(dk, dt) if has_dk else ref
    dv_c = _contig_mat(dv, dt) if has_dv else ref
    unp_bl = 16
    bc = min(128, _next_pow2(C))
    n_c = _ceil_div(C, bc)
    n_rest = max(0, T - 1) * H * W
    n_tiles_copy = _ceil_div(cut, unp_bl)
    n_tiles_rest = _ceil_div(n_rest, unp_bl)
    n_tiles_l_tot = max(1, n_tiles_copy + n_tiles_rest)
    if (
        _HAS_TRITON
        and ref.is_cuda
        and dt in (torch.bfloat16, torch.float16, torch.float32)
        and stride in (2, 3, 4)
        and T > 1
        and (M_q * C <= _MAX_TRITON_ELEMS)
        and n_c <= 65535
        and (B * n_tiles_l_tot < (1 << 31))
    ):
        dx = torch.empty((M_q, C), device=dev, dtype=dt)
        with torch.cuda.device(dev):
            _g26_asymkv_unpool_add3_bwd_kernel[(B * n_tiles_l_tot, n_c)](
                dq_c, dk_c, dv_c, dx,
                int(L_q), int(L_kv), int(cut), int(n_rest),
                int(n_tiles_copy), int(n_tiles_l_tot),
                int(H), int(W), int(H_k), int(W_k), int(C),
                STRIDE=int(stride), BLOCK_L=unp_bl, BLOCK_C=bc,
                HAS_DQ=bool(has_dq), HAS_DK=bool(has_dk), HAS_DV=bool(has_dv),
                num_warps=4, num_stages=1, maxnreg=128,
            )
        return dx
    with _disable_all_autocast():
        acc_dt = torch.float64 if dt == torch.float64 else torch.float32
        out_f = torch.zeros((M_q, C), device=dev, dtype=acc_dt)
        if has_dq:
            out_f = out_f + dq_c.to(dtype=acc_dt)
        if has_dk or has_dv:
            dkv_f = torch.zeros((B * L_kv, C), device=dev, dtype=acc_dt)
            if has_dk:
                dkv_f = dkv_f + dk_c.to(dtype=acc_dt)
            if has_dv:
                dkv_f = dkv_f + dv_c.to(dtype=acc_dt)
            out_f = out_f + _asymkv_unpool_py(dkv_f.view(B, L_kv, C), n_prefix, T, H, W, stride, dt).reshape(M_q, C)
        return out_f.to(dtype=dt).contiguous()


@_g26_asymkv_unpool_add3_op_bwd.register_fake
def _(
    dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor,
    B: int, L_q: int, n_prefix: int, T: int, H: int, W: int, stride: int, C: int,
    has_dq: bool, has_dk: bool, has_dv: bool,
):
    L_kv, _, _, _ = _validate_asymkv_geom(B, L_q, n_prefix, T, H, W, stride)
    if C < 0:
        raise ValueError(f"Expected C >= 0, got {C}")
    M_q, M_kv = B * L_q, B * L_kv
    ref = dq if has_dq else (dk if has_dk else dv)
    dev, dt = ref.device, ref.dtype
    if dt not in _REAL_FLOAT_DTYPES:
        raise ValueError(f"Expected real-float dtype, got {dt}")
    if has_dq and (dq.device != dev or dq.ndim != 2 or dq.shape[0] != M_q or dq.shape[1] != C or dq.dtype not in _REAL_FLOAT_DTYPES):
        raise ValueError(f"dq mismatch: shape={tuple(dq.shape)} dtype={dq.dtype} device={dq.device}")
    if has_dk and (dk.device != dev or dk.ndim != 2 or dk.shape[0] != M_kv or dk.shape[1] != C or dk.dtype not in _REAL_FLOAT_DTYPES):
        raise ValueError(f"dk mismatch: shape={tuple(dk.shape)} dtype={dk.dtype} device={dk.device}")
    if has_dv and (dv.device != dev or dv.ndim != 2 or dv.shape[0] != M_kv or dv.shape[1] != C or dv.dtype not in _REAL_FLOAT_DTYPES):
        raise ValueError(f"dv mismatch: shape={tuple(dv.shape)} dtype={dv.dtype} device={dv.device}")
    return torch.empty((M_q, C), device=dev, dtype=dt)


def _g26_asymkv_pool_ac(*args: Any):
    with _disable_all_autocast():
        return _g26_asymkv_pool_op_fwd(*args)


def _g26_asymkv_unpool_add3_ac(*args: Any):
    with _disable_all_autocast():
        return _g26_asymkv_unpool_add3_op_bwd(*args)


_LIB_G26.impl("asymkv_pool_fwd", _g26_asymkv_pool_ac, "AutocastCUDA")
_LIB_G26.impl("asymkv_pool_fwd", _g26_asymkv_pool_ac, "AutocastCPU")
_LIB_G26.impl("asymkv_unpool_add3_bwd", _g26_asymkv_unpool_add3_ac, "AutocastCUDA")
_LIB_G26.impl("asymkv_unpool_add3_bwd", _g26_asymkv_unpool_add3_ac, "AutocastCPU")


@torch.library.custom_op("g26_sm103::standalone_fa3d_asymkv_qkv_fwd", mutates_args=())
def _g26_standalone_fa3d_asymkv_qkv_fwd(
    x_2d: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    B: int,
    L_q: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
    use_mxfp8: bool,
    need_dx: bool,
    need_dwq: bool,
    need_dw_kv: bool,
    lin_code: int = 0,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
]:
    L_kv, _, _, _ = _validate_asymkv_geom(B, L_q, n_prefix, T, H, W, stride)
    if x_2d.ndim != 2 or x_2d.dtype not in _REAL_FLOAT_DTYPES:
        raise ValueError(f"Expected 2D real-float x_2d, got shape={tuple(x_2d.shape)} dtype={x_2d.dtype}")
    M_q, C = int(x_2d.shape[0]), int(x_2d.shape[1])
    if M_q != B * L_q:
        raise ValueError(f"Expected M_q={B*L_q}, got {M_q}")
    dev = x_2d.device
    for nm, wt in (("wq", wq), ("wk", wk), ("wv", wv)):
        if wt.device != dev or wt.ndim != 2 or wt.shape[1] != C or wt.dtype not in _REAL_FLOAT_DTYPES:
            raise ValueError(f"{nm} mismatch: shape={tuple(wt.shape)} dtype={wt.dtype} device={wt.device}")
    M_kv = B * L_kv
    is_mx = bool(use_mxfp8 and _is_w13_mxfp8_hw_available(dev))
    lin_dt = torch.bfloat16 if is_mx else _resolve_norm1_lin_dtype(x_2d.dtype, wq.dtype, wk.dtype, wv.dtype, lin_code)

    # Match `FlashAttention3D._pool_asym_kv_tokens` 100% identically on both CPU & CUDA (`#3063` [P1-1]):
    # - CPU (all strides) and CUDA `stride != 2` call `F.avg_pool2d`, which pools in `x_2d.dtype` BEFORE linear autocast;
    # - CUDA `stride == 2` calls `triton_asym_kv_pool2x2_blc_v1`, whose `AutocastCUDA` rule casts FP32 `x_2d` to autocast dtype before pooling.
    precast_pool = bool(
        int(stride) == 2
        and _HAS_TRITON
        and x_2d.is_cuda
        and lin_code != 0
        and x_2d.dtype == torch.float32
    )
    with _disable_all_autocast():
        x_pool_in = x_2d.to(dtype=_DT_FROM_CODE[lin_code]) if precast_pool else x_2d
        x_kv_raw = _g26_asymkv_pool_op_fwd(x_pool_in, int(B), int(L_q), int(n_prefix), int(T), int(H), int(W), int(stride))
        if is_mx:
            xc = _w13._w13_contig_16b(x_2d.to(torch.bfloat16) if x_2d.dtype != torch.bfloat16 else x_2d)
            xkvc = _w13._w13_contig_16b(x_kv_raw.to(torch.bfloat16) if x_kv_raw.dtype != torch.bfloat16 else x_kv_raw)

            def _ef() -> torch.Tensor:
                return torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)

            def _es() -> torch.Tensor:
                return torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)

            xr, sxr, xct, sxct = _w13._exec_w13_mxfp8_quant(xc, False, True, need_dwq)
            wqr, swqr, wqct, swqct = _w13._exec_w13_mxfp8_quant(wq, False, True, need_dx, is_weight=True)
            q = _g9._mxfp8_scaled_mm_v2(xr, sxr, wqr.t(), swqr)
            if q.shape[0] != M_q:
                q = q.narrow(0, 0, M_q)
            del xr, sxr, wqr, swqr

            kvr, skvr, kvct, skvct = _w13._exec_w13_mxfp8_quant(xkvc, False, True, need_dw_kv)
            can_pack = bool(wk.shape == wv.shape and wk.dtype == wv.dtype and (wk.shape[0] % 128 == 0) and (wk.shape[1] % 32 == 0))
            if can_pack:
                wkvr, swkvr, wkvct, swkvct = _w13._exec_w13_mxfp8_quant_packed2(wk, wv, 0, False, True, need_dx)
                n_kv = int(wk.shape[0])
                sr_half = int(swkvr.shape[0]) // 2
                k = _g9._mxfp8_scaled_mm_v2(kvr, skvr, wkvr[:n_kv].t(), swkvr[:sr_half])
                v = _g9._mxfp8_scaled_mm_v2(kvr, skvr, wkvr[n_kv:].t(), swkvr[sr_half:])
                del kvr, skvr, wkvr, swkvr
                wvct, swvct = _ef(), _es()
            else:
                wkr, swkr, wkvct, swkvct = _w13._exec_w13_mxfp8_quant(wk, False, True, need_dx, is_weight=True)
                wvr, swvr, wvct, swvct = _w13._exec_w13_mxfp8_quant(wv, False, True, need_dx, is_weight=True)
                k = _g9._mxfp8_scaled_mm_v2(kvr, skvr, wkr.t(), swkr)
                v = _g9._mxfp8_scaled_mm_v2(kvr, skvr, wvr.t(), swvr)
                del kvr, skvr, wkr, swkr, wvr, swvr
            if k.shape[0] != M_kv:
                k = k.narrow(0, 0, M_kv)
            if v.shape[0] != M_kv:
                v = v.narrow(0, 0, M_kv)

            return (
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                torch.empty((0,), device=dev, dtype=lin_dt),
                xct if need_dwq else _ef(),
                sxct if need_dwq else _es(),
                kvct if need_dw_kv else _ef(),
                skvct if need_dw_kv else _es(),
                wqct if need_dx else _ef(),
                swqct if need_dx else _es(),
                wkvct if need_dx else _ef(),
                swkvct if need_dx else _es(),
                wvct if need_dx else _ef(),
                swvct if need_dx else _es(),
            )

        x_in = (x_2d.to(dtype=lin_dt) if x_2d.dtype != lin_dt else x_2d).contiguous()
        x_kv = (x_kv_raw.to(dtype=lin_dt) if x_kv_raw.dtype != lin_dt else x_kv_raw).contiguous()
        wq_c = _contig_mat(wq, lin_dt)
        wk_c = _contig_mat(wk, lin_dt)
        wv_c = _contig_mat(wv, lin_dt)
        if M_q == 0 or C == 0:
            q = torch.zeros((M_q, int(wq_c.shape[0])), device=dev, dtype=lin_dt)
            k = torch.zeros((M_kv, int(wk_c.shape[0])), device=dev, dtype=lin_dt)
            v = torch.zeros((M_kv, int(wv_c.shape[0])), device=dev, dtype=lin_dt)
        else:
            q = F.linear(x_in, wq_c)
            k = F.linear(x_kv, wk_c)
            v = F.linear(x_kv, wv_c)
        x_kv_s = (
            x_kv.clone(memory_format=torch.contiguous_format)
            if (need_dw_kv and (not _s15._s15_is_fake_or_meta(x_kv)) and x_kv.numel() > 0 and x_kv.data_ptr() == x_2d.data_ptr())
            else (x_kv if need_dw_kv else torch.empty((0,), device=dev, dtype=lin_dt))
        )
        return (
            q,
            k,
            v,
            x_kv_s,
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )


@_g26_standalone_fa3d_asymkv_qkv_fwd.register_fake
def _(
    x_2d: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    B: int,
    L_q: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
    use_mxfp8: bool,
    need_dx: bool,
    need_dwq: bool,
    need_dw_kv: bool,
    lin_code: int = 0,
):
    L_kv, _, _, _ = _validate_asymkv_geom(B, L_q, n_prefix, T, H, W, stride)
    if x_2d.ndim != 2 or x_2d.dtype not in _REAL_FLOAT_DTYPES:
        raise ValueError(f"Expected 2D real-float x_2d, got shape={tuple(x_2d.shape)} dtype={x_2d.dtype}")
    M_q, C = x_2d.shape[0], x_2d.shape[1]
    if M_q != B * L_q:
        raise ValueError(f"Expected M_q={B*L_q}, got {M_q}")
    dev = x_2d.device
    for nm, wt in (("wq", wq), ("wk", wk), ("wv", wv)):
        if wt.device != dev or wt.ndim != 2 or wt.shape[1] != C or wt.dtype not in _REAL_FLOAT_DTYPES:
            raise ValueError(f"{nm} mismatch: shape={tuple(wt.shape)} dtype={wt.dtype} device={wt.device}")
    M_kv = B * L_kv
    is_mx = bool(use_mxfp8 and _is_w13_mxfp8_hw_available(dev))
    lin_dt = torch.bfloat16 if is_mx else _resolve_norm1_lin_dtype(x_2d.dtype, wq.dtype, wk.dtype, wv.dtype, lin_code)
    q = torch.empty((M_q, wq.shape[0]), device=dev, dtype=lin_dt)
    k = torch.empty((M_kv, wk.shape[0]), device=dev, dtype=lin_dt)
    v = torch.empty((M_kv, wv.shape[0]), device=dev, dtype=lin_dt)
    if is_mx:
        xc_fk = torch.empty((M_q, C), device=dev, dtype=torch.bfloat16)
        xkv_fk = torch.empty((M_kv, C), device=dev, dtype=torch.bfloat16)
        _, _, xct, sxct = _w13._exec_w13_mxfp8_quant(xc_fk, False, True, need_dwq)
        _, _, wqct, swqct = _w13._exec_w13_mxfp8_quant(wq, False, True, need_dx, is_weight=True)
        _, _, kvct, skvct = _w13._exec_w13_mxfp8_quant(xkv_fk, False, True, need_dw_kv)
        can_pack = bool(wk.shape == wv.shape and wk.dtype == wv.dtype and (wk.shape[0] % 128 == 0) and (wk.shape[1] % 32 == 0))
        if can_pack:
            _, _, wkvct, swkvct = _w13._exec_w13_mxfp8_quant_packed2(wk, wv, 0, False, True, need_dx)
            wvct = torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn)
            swvct = torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu)
        else:
            _, _, wkvct, swkvct = _w13._exec_w13_mxfp8_quant(wk, False, True, need_dx, is_weight=True)
            _, _, wvct, swvct = _w13._exec_w13_mxfp8_quant(wv, False, True, need_dx, is_weight=True)
        return (
            q,
            k,
            v,
            torch.empty((0,), device=dev, dtype=lin_dt),
            xct if need_dwq else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            sxct if need_dwq else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            kvct if need_dw_kv else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            skvct if need_dw_kv else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            wqct if need_dx else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            swqct if need_dx else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            wkvct if need_dx else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            swkvct if need_dx else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
            wvct if need_dx else torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
            swvct if need_dx else torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        )
    x_kv_s = torch.empty((M_kv, C), device=dev, dtype=lin_dt) if need_dw_kv else torch.empty((0,), device=dev, dtype=lin_dt)
    return (
        q,
        k,
        v,
        x_kv_s,
        torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
        torch.empty((0,), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((0,), device=dev, dtype=torch.float8_e8m0fnu),
    )


def _g26_standalone_fa3d_asymkv_qkv_ac_cuda(
    x_2d: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor,
    B: int, L_q: int, n_prefix: int, T: int, H: int, W: int, stride: int,
    use_mxfp8: bool, need_dx: bool, need_dwq: bool, need_dw_kv: bool, lin_code: int = 0,
):
    lc = lin_code if lin_code != 0 else _CODE_FROM_DT.get(torch.get_autocast_dtype("cuda"), 0)
    with torch.amp.autocast("cuda", enabled=False):
        return _g26_standalone_fa3d_asymkv_qkv_fwd(
            x_2d, wq, wk, wv, B, L_q, n_prefix, T, H, W, stride, use_mxfp8, need_dx, need_dwq, need_dw_kv, lc
        )


def _g26_standalone_fa3d_asymkv_qkv_ac_cpu(
    x_2d: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor,
    B: int, L_q: int, n_prefix: int, T: int, H: int, W: int, stride: int,
    use_mxfp8: bool, need_dx: bool, need_dwq: bool, need_dw_kv: bool, lin_code: int = 0,
):
    lc = lin_code if lin_code != 0 else _CODE_FROM_DT.get(torch.get_autocast_dtype("cpu"), 0)
    with torch.amp.autocast("cpu", enabled=False):
        return _g26_standalone_fa3d_asymkv_qkv_fwd(
            x_2d, wq, wk, wv, B, L_q, n_prefix, T, H, W, stride, use_mxfp8, need_dx, need_dwq, need_dw_kv, lc
        )


_LIB_G26.impl("standalone_fa3d_asymkv_qkv_fwd", _g26_standalone_fa3d_asymkv_qkv_ac_cuda, "AutocastCUDA")
_LIB_G26.impl("standalone_fa3d_asymkv_qkv_fwd", _g26_standalone_fa3d_asymkv_qkv_ac_cpu, "AutocastCPU")


def _standalone_asymkv_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, ...]) -> None:
    ctx.set_materialize_grads(False)
    x_2d, wq, wk, wv, B, L_q, n_prefix, T, H, W, stride, use_mxfp8, _ndx, _ndwq, _ndwkv, _lc = inputs
    q, _k, _v, x_kv_s, xct, sxct, kvct, skvct, wqct, swqct, wkvct, swkvct, wvct, swvct = output
    ctx.mark_non_differentiable(x_kv_s, xct, sxct, kvct, skvct, wqct, swqct, wkvct, swkvct, wvct, swvct)
    is_mx = bool(use_mxfp8 and _is_w13_mxfp8_hw_available(x_2d.device))
    can_pack = bool(is_mx and wk.shape == wv.shape and wk.dtype == wv.dtype and (wk.shape[0] % 128 == 0) and (wk.shape[1] % 32 == 0))
    precast_pool = bool(
        int(stride) == 2
        and _HAS_TRITON
        and x_2d.is_cuda
        and int(_lc) != 0
        and x_2d.dtype == torch.float32
    )
    ctx.save_for_backward(x_2d, x_kv_s, wq, wk, wv, xct, sxct, kvct, skvct, wqct, swqct, wkvct, swkvct, wvct, swvct)
    ctx.meta = (
        is_mx, can_pack, precast_pool, int(B), int(L_q), int(n_prefix), int(T), int(H), int(W), int(stride),
        int(x_2d.shape[1]), int(wk.shape[0]),
        x_2d.dtype, wq.dtype, wk.dtype, wv.dtype, q.dtype,
    )


def _standalone_asymkv_bwd_bridge(
    ctx: Any,
    grad_q: torch.Tensor | None,
    grad_k: torch.Tensor | None,
    grad_v: torch.Tensor | None,
    *_non_diff_grads: Any,
):
    if torch.is_grad_enabled():
        raise RuntimeError(
            "g26_sm103::standalone_fa3d_asymkv_qkv_fwd does not support double backward (create_graph=True)"
        )
    if grad_q is None and grad_k is None and grad_v is None:
        return (None,) * 16
    is_mx, can_pack, precast_pool, B, L_q, n_prefix, T, H, W, stride, C, n_kv, x_dt, wq_dt, wk_dt, wv_dt, lin_dt = ctx.meta
    L_kv = int(n_prefix) + int(H) * int(W) + max(0, int(T) - 1) * _ceil_div(H, stride) * _ceil_div(W, stride) if (T > 1 and stride > 1) else L_q
    M_q, M_kv = B * L_q, B * L_kv
    need_dx = bool(ctx.needs_input_grad[0])
    need_dwq = bool(ctx.needs_input_grad[1] and (grad_q is not None))
    need_dwk = bool(ctx.needs_input_grad[2] and (grad_k is not None))
    need_dwv = bool(ctx.needs_input_grad[3] and (grad_v is not None))

    x_2d, x_kv_s, wq, wk, wv, xct, sxct, kvct, skvct, wqct, swqct, wkvct, swkvct, wvct, swvct = ctx.saved_tensors
    dx = dwq = dwk = dwv = None
    with _disable_all_autocast():
        if is_mx:
            dq_x = dk_kv = dv_kv = None
            if grad_q is not None and (need_dx or need_dwq):
                dqr, sdqr, dqc, sdqc = _w13._exec_w13_mxfp8_quant(grad_q.contiguous(), False, need_dx, need_dwq)
                if need_dwq:
                    dwq = _g9._mxfp8_wgrad_mm_v2(dqc, sdqc, xct, sxct, wq_dt)
                if need_dx:
                    dq_x = _g9._mxfp8_scaled_mm_v2(dqr, sdqr, wqct.t(), swqct)
                    if dq_x.shape[0] != M_q:
                        dq_x = dq_x.narrow(0, 0, M_q)
            if need_dx and can_pack and (grad_k is not None or grad_v is not None):
                num_c_t = int(swkvct.shape[0]) // 128
                nr_t = int(swkvct.shape[1]) // 8
                sw_5d = swkvct.view(torch.uint8).view(num_c_t, 2, nr_t, 128, 4)
                wk_c_eff = wkvct[:, :n_kv].contiguous()
                swk_c_eff = sw_5d[:, 0].contiguous().view(num_c_t * 128, nr_t * 4).view(torch.float8_e8m0fnu)
                wv_c_eff = wkvct[:, n_kv:].contiguous()
                swv_c_eff = sw_5d[:, 1].contiguous().view(num_c_t * 128, nr_t * 4).view(torch.float8_e8m0fnu)
            else:
                wk_c_eff, swk_c_eff, wv_c_eff, swv_c_eff = wkvct, swkvct, wvct, swvct
            if grad_k is not None and (need_dx or need_dwk):
                dkr, sdkr, dkc, sdkc = _w13._exec_w13_mxfp8_quant(grad_k.contiguous(), False, need_dx, need_dwk)
                if need_dwk:
                    dwk = _g9._mxfp8_wgrad_mm_v2(dkc, sdkc, kvct, skvct, wk_dt)
                if need_dx:
                    dk_kv = _g9._mxfp8_scaled_mm_v2(dkr, sdkr, wk_c_eff.t(), swk_c_eff)
                    if dk_kv.shape[0] != M_kv:
                        dk_kv = dk_kv.narrow(0, 0, M_kv)
            if grad_v is not None and (need_dx or need_dwv):
                dvr, sdvr, dvc, sdvc = _w13._exec_w13_mxfp8_quant(grad_v.contiguous(), False, need_dx, need_dwv)
                if need_dwv:
                    dwv = _g9._mxfp8_wgrad_mm_v2(dvc, sdvc, kvct, skvct, wv_dt)
                if need_dx:
                    dv_kv = _g9._mxfp8_scaled_mm_v2(dvr, sdvr, wv_c_eff.t(), swv_c_eff)
                    if dv_kv.shape[0] != M_kv:
                        dv_kv = dv_kv.narrow(0, 0, M_kv)
            if need_dx:
                ref_g = dq_x if dq_x is not None else (dk_kv if dk_kv is not None else dv_kv)
                if ref_g is not None:
                    emp = torch.empty((0,), device=ref_g.device, dtype=ref_g.dtype)
                    dx_raw = _g26_asymkv_unpool_add3_op_bwd(
                        dq_x if dq_x is not None else emp,
                        dk_kv if dk_kv is not None else emp,
                        dv_kv if dv_kv is not None else emp,
                        B, L_q, n_prefix, T, H, W, stride, C,
                        dq_x is not None, dk_kv is not None, dv_kv is not None,
                    )
                    dx = dx_raw.to(dtype=x_dt) if dx_raw.dtype != x_dt else dx_raw
        else:
            if grad_q is not None and need_dwq:
                gqc = (grad_q.to(dtype=lin_dt) if grad_q.dtype != lin_dt else grad_q).contiguous()
                x_in_c = (x_2d.to(dtype=lin_dt) if x_2d.dtype != lin_dt else x_2d).contiguous()
                dwq_r = torch.mm(gqc.t(), x_in_c)
                dwq = dwq_r.to(dtype=wq_dt) if dwq_r.dtype != wq_dt else dwq_r
            if grad_k is not None and need_dwk:
                gkc = (grad_k.to(dtype=lin_dt) if grad_k.dtype != lin_dt else grad_k).contiguous()
                dwk_r = torch.mm(gkc.t(), x_kv_s.contiguous())
                dwk = dwk_r.to(dtype=wk_dt) if dwk_r.dtype != wk_dt else dwk_r
            if grad_v is not None and need_dwv:
                gvc = (grad_v.to(dtype=lin_dt) if grad_v.dtype != lin_dt else grad_v).contiguous()
                dwv_r = torch.mm(gvc.t(), x_kv_s.contiguous())
                dwv = dwv_r.to(dtype=wv_dt) if dwv_r.dtype != wv_dt else dwv_r
            if need_dx:
                dq_x = (
                    torch.mm(
                        (grad_q.to(dtype=lin_dt) if grad_q.dtype != lin_dt else grad_q).contiguous(),
                        (wq.to(dtype=lin_dt) if wq.dtype != lin_dt else wq).contiguous(),
                    )
                    if grad_q is not None
                    else None
                )
                if grad_k is not None and grad_v is not None:
                    dkv_kv = torch.mm(
                        (grad_k.to(dtype=lin_dt) if grad_k.dtype != lin_dt else grad_k).contiguous(),
                        (wk.to(dtype=lin_dt) if wk.dtype != lin_dt else wk).contiguous(),
                    )
                    dkv_kv.addmm_(
                        (grad_v.to(dtype=lin_dt) if grad_v.dtype != lin_dt else grad_v).contiguous(),
                        (wv.to(dtype=lin_dt) if wv.dtype != lin_dt else wv).contiguous(),
                    )
                elif grad_k is not None:
                    dkv_kv = torch.mm(
                        (grad_k.to(dtype=lin_dt) if grad_k.dtype != lin_dt else grad_k).contiguous(),
                        (wk.to(dtype=lin_dt) if wk.dtype != lin_dt else wk).contiguous(),
                    )
                elif grad_v is not None:
                    dkv_kv = torch.mm(
                        (grad_v.to(dtype=lin_dt) if grad_v.dtype != lin_dt else grad_v).contiguous(),
                        (wv.to(dtype=lin_dt) if wv.dtype != lin_dt else wv).contiguous(),
                    )
                else:
                    dkv_kv = None
                ref_g = dq_x if dq_x is not None else dkv_kv
                if ref_g is not None:
                    if precast_pool and (dq_x is not None) and (dkv_kv is not None):
                        # Unpool `dkv_kv` in `ref_g.dtype` then sum `dq_x.float() + unpool(dkv).float()` (`#3066` [P3])!
                        emp_p = torch.empty((0,), device=ref_g.device, dtype=ref_g.dtype)
                        dkv_unp = _g26_asymkv_unpool_add3_op_bwd(
                            emp_p,
                            dkv_kv if dkv_kv.dtype == ref_g.dtype else dkv_kv.to(dtype=ref_g.dtype),
                            emp_p,
                            B, L_q, n_prefix, T, H, W, stride, C,
                            False, True, False,
                        )
                        dx = dq_x.to(dtype=x_dt) + dkv_unp.to(dtype=x_dt)
                    else:
                        unp_dt = x_dt if ((not precast_pool) and x_dt in (torch.float32, torch.float64)) else ref_g.dtype
                        dq_u = (dq_x.to(dtype=unp_dt) if dq_x.dtype != unp_dt else dq_x) if dq_x is not None else None
                        dkv_u = (dkv_kv.to(dtype=unp_dt) if dkv_kv.dtype != unp_dt else dkv_kv) if dkv_kv is not None else None
                        emp = torch.empty((0,), device=ref_g.device, dtype=unp_dt)
                        dx_raw = _g26_asymkv_unpool_add3_op_bwd(
                            dq_u if dq_u is not None else emp,
                            dkv_u if dkv_u is not None else emp,
                            emp,
                            B, L_q, n_prefix, T, H, W, stride, C,
                            dq_u is not None, dkv_u is not None, False,
                        )
                        dx = dx_raw.to(dtype=x_dt) if dx_raw.dtype != x_dt else dx_raw

    return (dx, dwq, dwk, dwv) + (None,) * 12


_g26_standalone_fa3d_asymkv_qkv_fwd.register_autograd(
    _standalone_asymkv_bwd_bridge, setup_context=_standalone_asymkv_setup_ctx
)


class _G26StandaloneFA3DAsymKVQKVFn:
    """Compatibility `.apply(...)` facade dispatching directly through `register_autograd`-backed `g26_standalone_fa3d_asymkv_qkv`."""

    @staticmethod
    def apply(
        x_2d: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        B: int,
        L_q: int,
        n_prefix: int,
        T: int,
        H: int,
        W: int,
        stride: int,
        use_mxfp8: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return g26_standalone_fa3d_asymkv_qkv(
            x_2d, wq, wk, wv, B, L_q, n_prefix, T, H, W, stride, use_mxfp8
        )


def _dedup_compile_tensors(*tensors: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
    if not torch.compiler.is_compiling():
        return tensors
    seen: list[torch.Tensor] = []
    out: list[torch.Tensor | None] = []
    for t in tensors:
        if isinstance(t, torch.Tensor):
            if any(t is s for s in seen):
                t = t.view_as(t)
            else:
                seen.append(t)
        out.append(t)
    return tuple(out)


def g26_bf16_norm1_asymkv_qkv(
    x_2d: torch.Tensor,
    res_2d: torch.Tensor | None,
    norm_w: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    B: int,
    L_q: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    has_res = res_2d is not None
    r_arg = res_2d if (has_res and res_2d is not None) else torch.empty((0,), device=x_2d.device, dtype=x_2d.dtype)
    x_d, r_d, nw_d, wq_d, wk_d, wv_d = _dedup_compile_tensors(x_2d, r_arg, norm_w, wq, wk, wv)
    assert x_d is not None and r_d is not None and nw_d is not None and wq_d is not None and wk_d is not None and wv_d is not None
    lc = _current_autocast_lin_code(x_d.device)
    with _disable_all_autocast():
        x_sum, _rstd, _hq, _hkv, q, k, v = _g26_bf16_norm1_asymkv_qkv_fwd(
            x_d, r_d, nw_d, wq_d, wk_d, wv_d,
            int(B), int(L_q), int(n_prefix), int(T), int(H), int(W), int(stride), float(eps), bool(has_res), int(lc),
        )
    return x_sum, q, k, v


def g26_standalone_fa3d_asymkv_qkv(
    x_2d: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    B: int,
    L_q: int,
    n_prefix: int,
    T: int,
    H: int,
    W: int,
    stride: int,
    use_mxfp8: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_d, wq_d, wk_d, wv_d = _dedup_compile_tensors(x_2d, wq, wk, wv)
    assert x_d is not None and wq_d is not None and wk_d is not None and wv_d is not None
    grad_en = bool(torch.is_grad_enabled())
    need_dx = bool(grad_en and x_d.requires_grad)
    need_dwq = bool(grad_en and wq_d.requires_grad)
    need_dw_kv = bool(grad_en and (wk_d.requires_grad or wv_d.requires_grad))
    lc = _current_autocast_lin_code(x_d.device)
    with _disable_all_autocast():
        outs = _g26_standalone_fa3d_asymkv_qkv_fwd(
            x_d, wq_d, wk_d, wv_d,
            int(B), int(L_q), int(n_prefix), int(T), int(H), int(W), int(stride),
            bool(use_mxfp8), need_dx, need_dwq, need_dw_kv, int(lc),
        )
    return outs[0], outs[1], outs[2]


# =============================================================================
# 5. Per-Instance Module Wrappers & Reversible Refcounted Lifecycle (`install_g26a`)
# =============================================================================


_PREV_STASH_ATTR = "_g26a_prev_methods"


class _G26Bound:
    """Weakref-owning, copy/deepcopy-safe bound method replacement (`0` strong refs to owning `nn.Module`)."""

    __slots__ = ("_fn", "_owner_ref", "_slot_key", "_active_box", "__weakref__")

    def __init__(
        self,
        fn: Any,
        owner: nn.Module,
        slot_key: tuple[int, str],
        active_box: list[bool],
    ) -> None:
        self._fn = fn
        self._owner_ref = weakref.ref(owner)
        self._slot_key = slot_key
        self._active_box = active_box

    @property
    def __func__(self) -> Any:
        return self._fn

    @property
    def __self__(self) -> nn.Module:
        mod = self._owner_ref()
        if mod is None:
            raise RuntimeError("G26A bound method called after owning module was garbage-collected")
        return mod

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(self.__self__, *args, **kwargs)

    def __copy__(self) -> Any:
        owner = self._owner_ref()
        if owner is not None:
            had_d, raw_p = _get_prev_entry(owner, self._slot_key)
            if had_d and raw_p is not None:
                return raw_p
            return getattr(type(owner), self._slot_key[1]).__get__(owner, type(owner))
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        owner = self._owner_ref()
        new_owner = memo.get(id(owner)) if owner is not None else None
        if isinstance(new_owner, nn.Module) and owner is not None:
            had_d, raw_p = _get_prev_entry(owner, self._slot_key)
            if had_d and raw_p is not None:
                return copy.deepcopy(raw_p, memo)
            return getattr(type(new_owner), self._slot_key[1]).__get__(new_owner, type(new_owner))
        if isinstance(new_owner, nn.Module):
            return _G26Bound(self._fn, new_owner, self._slot_key, [False])
        return self


def _get_prev_entry(self_mod: nn.Module, slot_key: tuple[int, str]) -> tuple[bool, Any]:
    st_map = self_mod.__dict__.get(_PREV_STASH_ATTR)
    if isinstance(st_map, dict) and slot_key in st_map:
        return st_map[slot_key]
    return False, None


def _g26_run_out_proj_safe(self_fa: FlashAttention3D, attn_out: torch.Tensor, B: int, L: int, bhld_wo_fn: Any = None) -> torch.Tensor:
    wo = getattr(self_fa, "wo", None)
    if bhld_wo_fn is not None and wo is not None:
        return bhld_wo_fn(attn_out)
    # Recognize Wave-13's own `_W13BoundMethod` on `wo.forward` so `_w13_fa3d_run_out_proj` (`_W13BHLDOutProjMXFP8Fn`) runs!
    if (
        isinstance(wo, nn.Module)
        and (not _has_any_hooks(wo))
        and isinstance(wo.__dict__.get("forward"), _w13._W13BoundMethod)
        and hasattr(self_fa, "_run_out_proj")
    ):
        return self_fa._run_out_proj(attn_out, B, L)
    return _s15._s15_run_out_proj_safe(self_fa, attn_out, B, L, bhld_wo_fn=bhld_wo_fn)


def _call_prev_method(
    self_mod: nn.Module,
    mod_ref: weakref.ReferenceType[nn.Module],
    slot_key: tuple[int, str],
    *args: Any,
    **kwargs: Any,
) -> Any:
    method_name = slot_key[1]
    had_dict, raw_prev = _get_prev_entry(self_mod, slot_key)
    mod_orig = mod_ref()
    if had_dict and raw_prev is not None:
        if self_mod is mod_orig:
            return raw_prev(*args, **kwargs)
        if isinstance(raw_prev, types.MethodType) and raw_prev.__self__ is mod_orig:
            return raw_prev.__func__(self_mod, *args, **kwargs)
        if hasattr(raw_prev, "__func__") and getattr(raw_prev, "__self__", None) is mod_orig:
            return raw_prev.__func__(self_mod, *args, **kwargs)
    return getattr(type(self_mod), method_name)(self_mod, *args, **kwargs)


def _call_prev_method_no_s15(
    self_mod: nn.Module,
    mod_ref: weakref.ReferenceType[nn.Module],
    slot_key: tuple[int, str],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Fallback bypassing `_s15._S15Bound` when `B * n_heads > 65535` on CUDA (`#3069` [P1-5])."""
    method_name = slot_key[1]
    had_dict, raw_prev = _get_prev_entry(self_mod, slot_key)
    if had_dict and isinstance(raw_prev, _s15._S15Bound):
        orig_attr = (
            "_orig_s15_forward_from_asym_qkv"
            if method_name == "_forward_from_asym_qkv"
            else "_orig_s15_forward_from_qkv"
        )
        orig_s15 = self_mod.__dict__.get(orig_attr)
        mod_orig = mod_ref()
        if callable(orig_s15) and not isinstance(orig_s15, _s15._S15Bound):
            if self_mod is mod_orig:
                return orig_s15(*args, **kwargs)
            if isinstance(orig_s15, types.MethodType) and orig_s15.__self__ is mod_orig:
                return orig_s15.__func__(self_mod, *args, **kwargs)
            if hasattr(orig_s15, "__func__") and getattr(orig_s15, "__self__", None) is mod_orig:
                return orig_s15.__func__(self_mod, *args, **kwargs)
        return getattr(type(self_mod), method_name)(self_mod, *args, **kwargs)
    return _call_prev_method(self_mod, mod_ref, slot_key, *args, **kwargs)


def _strip_g26_from_state_dict(owner: nn.Module, raw_d: dict[str, Any], target_owner: nn.Module | None = None) -> dict[str, Any]:
    d = dict(raw_d)
    st_map = owner.__dict__.get(_PREV_STASH_ATTR)
    d.pop(_PREV_STASH_ATTR, None)
    if isinstance(st_map, dict):
        for (_gid, m_name), (had_d, raw_p) in reversed(list(st_map.items())):
            cur = d.get(m_name)
            if isinstance(cur, _G26Bound) and cur._owner_ref() is owner:
                if had_d:
                    if target_owner is not None and target_owner is not owner:
                        if isinstance(raw_p, types.MethodType) and raw_p.__self__ is owner:
                            d[m_name] = types.MethodType(raw_p.__func__, target_owner)
                        elif isinstance(raw_p, _w13._W13BoundMethod) and raw_p._obj is owner:
                            d[m_name] = raw_p.rebind_for_replica(owner, target_owner, {})
                        elif type(raw_p).__name__ == "_S15Bound" and getattr(raw_p, "_owner_ref", lambda: None)() is owner:
                            d[m_name] = _s15._S15Bound(raw_p._fn, target_owner, fallback=getattr(raw_p, "_fallback", None), active=bool(getattr(raw_p, "_active", True)))
                        else:
                            d[m_name] = raw_p
                    else:
                        d[m_name] = raw_p
                else:
                    d.pop(m_name, None)
    return d


def _make_g26_clean_getstate(
    mod_ref: weakref.ReferenceType[nn.Module],
    active_box: list[bool],
    slot_key: tuple[int, str],
):
    """Per-instance `__getstate__` stripping transient `G26-A` shims on `copy`/`deepcopy`/`pickle` (both `dict` & `__slots__` tuple; `#3063` [P2-3])."""
    _ = active_box

    def _g26_getstate(self: nn.Module) -> Any:
        base = _call_prev_method(self, mod_ref, slot_key)
        if isinstance(base, dict):
            return _strip_g26_from_state_dict(self, base)
        if isinstance(base, tuple) and len(base) >= 1 and isinstance(base[0], dict):
            return (_strip_g26_from_state_dict(self, base[0]), *base[1:])
        return base

    return _g26_getstate


def _make_g26_clean_replicate_for_dp(
    mod_ref: weakref.ReferenceType[nn.Module],
    active_box: list[bool],
    slot_key: tuple[int, str],
):
    """Per-instance `_replicate_for_data_parallel` stripping owner-bound `_G26Bound` shims from `DataParallel` replicas (`#3063` [P1-5])."""
    _ = active_box

    def _g26_replicate_for_dp(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
        rep = _call_prev_method(self, mod_ref, slot_key, *args, **kwargs)
        if isinstance(rep, nn.Module) and rep is not self:
            cleaned = _strip_g26_from_state_dict(self, rep.__dict__, target_owner=rep)
            rep.__dict__.clear()
            rep.__dict__.update(cleaned)
        return rep

    return _g26_replicate_for_dp


def _make_g26_fa3d_forward_from_qkv(
    mod_ref: weakref.ReferenceType[nn.Module],
    active_box: list[bool],
    slot_key: tuple[int, str],
    enable_kv_pad128: bool,
):
    """Per-instance `_forward_from_qkv` wrapper routing `S15`-eligible calls through `g26_fa3d_qkv_prep_fp8_sdpa`."""

    def _g26_forward_from_qkv(
        self: FlashAttention3D,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        *,
        B: int,
        L: int,
        thw: tuple[int, int, int] | None,
        is_5d: bool,
        is_causal: bool | None = None,
        attn_mask: torch.Tensor | None = None,
        n_prefix_tokens: int = 0,
        return_kv: bool = False,
        v0_resid: torch.Tensor | None = None,
        v_resid_lambda: torch.Tensor | float | None = None,
        kv_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        bhld_wo_fn: Any = None,
        salience_map: torch.Tensor | None = None,
        **extra_kwargs: Any,
    ) -> Any:
        def _fallback(*, bypass_s15: bool = False) -> Any:
            kw_p: dict[str, Any] = dict(extra_kwargs)
            if bhld_wo_fn is not None:
                kw_p["bhld_wo_fn"] = bhld_wo_fn
            if salience_map is not None:
                kw_p["salience_map"] = salience_map
            fb_fn = _call_prev_method_no_s15 if bypass_s15 else _call_prev_method
            if q_in.ndim == 4 and kv_cos_sin is None:
                return fb_fn(
                    self, mod_ref, slot_key,
                    q_in, k_in, v_in, B=B, L=L, thw=thw, is_5d=is_5d, is_causal=is_causal,
                    attn_mask=attn_mask, n_prefix_tokens=n_prefix_tokens, return_kv=return_kv,
                    v0_resid=v0_resid, v_resid_lambda=v_resid_lambda, **kw_p,
                )
            return fb_fn(
                self, mod_ref, slot_key,
                q_in, k_in, v_in, B=B, L=L, thw=thw, is_5d=is_5d, is_causal=is_causal,
                attn_mask=attn_mask, n_prefix_tokens=n_prefix_tokens, return_kv=return_kv,
                v0_resid=v0_resid, v_resid_lambda=v_resid_lambda, kv_cos_sin=kv_cos_sin, **kw_p,
            )

        if (not active_box[0]) or bool(extra_kwargs):
            return _fallback()

        is_4d = q_in.ndim == 4
        L_kv = int(k_in.shape[1])
        q4 = q_in if is_4d else q_in.view(B, L, self.n_heads, self.head_dim)
        k4 = k_in if is_4d else k_in.view(B, L_kv, self.n_kv_heads, self.head_dim)
        v4 = v_in if is_4d else v_in.view(B, L_kv, self.n_kv_heads, self.head_dim)
        causal_flag = (self.is_causal if is_causal is None else bool(is_causal)) and (attn_mask is None) and (L == L_kv)
        rope_ok = (not self.use_3d_rope) or (L == L_kv) or (kv_cos_sin is not None)

        if (
            rope_ok
            and (B * int(self.n_heads) <= 65535)
            and _s15._can_use_s15_on_fa3d(
                self, q4, k4, v4, v0_resid=v0_resid, attn_mask=attn_mask, is_causal=causal_flag
            )
        ):
            cos_q = sin_q = cos_k = sin_k = None
            if self.use_3d_rope:
                assert thw is not None
                cos_q, sin_q = self._get_rope(thw, q4.device, t_offset=0)
                cos_k, sin_k = kv_cos_sin if kv_cos_sin is not None else (cos_q, sin_q)
            use_delayed = bool(getattr(self, "_s15_use_delayed_amax", True))
            ring = _s15._s15_get_or_init_ring(self, q4.device) if use_delayed else None
            res = g26_fa3d_qkv_prep_fp8_sdpa(
                q4, k4, v4,
                q_norm_w=self.q_norm_w if self.use_qk_norm else None,
                k_norm_w=self.k_norm_w if self.use_qk_norm else None,
                cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
                v0_resid=v0_resid, v_resid_lambda=v_resid_lambda,
                amax_ring=ring,
                eps=float(self.rms_norm_eps),
                ds_scale_coef=float(getattr(self, "_s15_ds_scale_coef", 0.25)),
                n_prefix_tokens=int(n_prefix_tokens),
                out_bhld=bool(getattr(self, "_prefer_bhld_prep", False)),
                return_kv=bool(return_kv),
                use_delayed_amax=use_delayed,
                headrooms=tuple(getattr(self, "_s15_headrooms", _s15.DEFAULT_S15_HEADROOMS)),
                enable_kv_pad128=enable_kv_pad128,
            )
            attn_out, kv_ret = res if return_kv else (res, None)
            out = _g26_run_out_proj_safe(self, attn_out, B, L, bhld_wo_fn=bhld_wo_fn)
            if is_5d:
                assert thw is not None
                out_dim = self.d_model if self.wo is not None else self.d_attn
                out = out.view(B, thw[0], thw[1], thw[2], out_dim)
            if return_kv:
                assert kv_ret is not None
                return out, kv_ret
            return out

        return _fallback(bypass_s15=bool(q4.is_cuda and (B * int(self.n_heads) > 65535)))

    return _g26_forward_from_qkv


def _make_g26_asym_fa3d_forward_from_qkv(
    mod_ref: weakref.ReferenceType[nn.Module],
    active_box: list[bool],
    slot_key: tuple[int, str],
    enable_kv_pad128: bool,
):
    def _g26_asym_fwd_qkv(
        self: FusedAsymKVFlashAttention3D,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        B: int,
        L_q: int,
        thw: tuple[int, int, int],
        kv_hw: tuple[int, int],
        is_5d: bool,
        n_prefix_tokens: int = 0,
        return_kv: bool = False,
        v0_resid: torch.Tensor | None = None,
        v_resid_lambda: torch.Tensor | float | None = None,
        bhld_wo_fn: Any = None,
        salience_map: torch.Tensor | None = None,
        **extra_kwargs: Any,
    ) -> Any:
        need_topk = salience_map is not None and int(getattr(self, "asym_kv_topk_k", 0) or 0) > 0
        if (
            active_box[0]
            and (not extra_kwargs)
            and (not need_topk)
            and (B * int(self.n_heads) <= 65535)
            and _s15._can_use_s15_on_fa3d(
                self, q, k, v, v0_resid=v0_resid, attn_mask=None, is_causal=False
            )
        ):
            cos_q = sin_q = cos_k = sin_k = None
            if self.use_3d_rope:
                cos_q, sin_q = self._get_rope(thw, q.device, t_offset=0)
                cos_k, sin_k = self._get_asym_kv_rope(thw, kv_hw, q.device)
            use_delayed = bool(getattr(self, "_s15_use_delayed_amax", True))
            ring = _s15._s15_get_or_init_ring(self, q.device) if use_delayed else None
            res = g26_fa3d_qkv_prep_fp8_sdpa(
                q, k, v,
                q_norm_w=self.q_norm_w if self.use_qk_norm else None,
                k_norm_w=self.k_norm_w if self.use_qk_norm else None,
                cos_q=cos_q, sin_q=sin_q, cos_k=cos_k, sin_k=sin_k,
                v0_resid=v0_resid, v_resid_lambda=v_resid_lambda,
                amax_ring=ring,
                eps=float(self.rms_norm_eps),
                ds_scale_coef=float(getattr(self, "_s15_ds_scale_coef", 0.25)),
                n_prefix_tokens=int(n_prefix_tokens),
                out_bhld=bool(getattr(self, "_prefer_bhld_prep", False)),
                return_kv=bool(return_kv),
                use_delayed_amax=use_delayed,
                headrooms=tuple(getattr(self, "_s15_headrooms", _s15.DEFAULT_S15_HEADROOMS)),
                enable_kv_pad128=enable_kv_pad128,
            )
            attn_out, kv_ret = res if return_kv else (res, None)
            out = _g26_run_out_proj_safe(self, attn_out, B, L_q, bhld_wo_fn=bhld_wo_fn)
            if is_5d:
                out_dim = self.d_model if self.wo is not None else self.d_attn
                out = out.view(B, thw[0], thw[1], thw[2], out_dim)
            if return_kv:
                assert kv_ret is not None
                return out, kv_ret
            return out

        kw_fb: dict[str, Any] = dict(extra_kwargs)
        if bhld_wo_fn is not None:
            kw_fb["bhld_wo_fn"] = bhld_wo_fn
        if salience_map is not None:
            kw_fb["salience_map"] = salience_map
        fb_asym_fn = _call_prev_method_no_s15 if (q.is_cuda and (B * int(self.n_heads) > 65535)) else _call_prev_method
        return fb_asym_fn(
            self, mod_ref, slot_key,
            q, k, v, B=B, L_q=L_q, thw=thw, kv_hw=kv_hw, is_5d=is_5d,
            n_prefix_tokens=n_prefix_tokens, return_kv=return_kv,
            v0_resid=v0_resid, v_resid_lambda=v_resid_lambda, **kw_fb,
        )

    return _g26_asym_fwd_qkv


_FA3D_STD_KW_NAMES: frozenset[str] = frozenset(
    {
        "grid_thw",
        "is_causal",
        "attn_mask",
        "n_prefix_tokens",
        "return_kv",
        "external_kv",
        "v0_resid",
        "v_resid_lambda",
        "salience_map",
    }
)


def _make_g26_standalone_fa3d_forward(
    mod_ref: weakref.ReferenceType[nn.Module],
    active_box: list[bool],
    slot_key: tuple[int, str],
):
    """Standalone `FlashAttention3D(asym_kv_pool=True).forward` fusion (`1x` shared `x_kv` MXFP8 quant + 1-pass `unpool_add3` BWD)."""

    def _g26_fa3d_forward(self: FlashAttention3D, *args: Any, **kwargs: Any) -> Any:
        def _fallback() -> Any:
            return _call_prev_method(self, mod_ref, slot_key, *args, **kwargs)

        had_d, _ = _get_prev_entry(self, slot_key)
        if (
            (not active_box[0])
            or had_d
            or (type(self).forward is not FlashAttention3D.forward)
            or (type(self)._pool_asym_kv_tokens is not FlashAttention3D._pool_asym_kv_tokens)
            or ("_pool_asym_kv_tokens" in self.__dict__)
            or len(args) != 1
            or (not isinstance(args[0], torch.Tensor))
            or bool(set(kwargs) - _FA3D_STD_KW_NAMES)
        ):
            return _fallback()

        x = args[0]
        grid_thw = kwargs.get("grid_thw")
        is_causal = kwargs.get("is_causal")
        attn_mask = kwargs.get("attn_mask")
        n_prefix_tokens = kwargs.get("n_prefix_tokens", 0)
        return_kv = kwargs.get("return_kv", False)
        external_kv = kwargs.get("external_kv")
        v0_resid = kwargs.get("v0_resid")
        v_resid_lambda = kwargs.get("v_resid_lambda")
        salience_map = kwargs.get("salience_map")

        if (
            external_kv is not None
            or (not self.asym_kv_pool)
            or int(self.asym_kv_stride) not in (2, 3, 4)
            or (int(getattr(self, "asym_kv_topk_k", 0) or 0) > 0 and salience_map is not None)
            or self.wq is None
            or self.wk is None
            or self.wv is None
            or (not _is_standard_linear(self.wq))
            or (not _is_standard_linear(self.wk))
            or (not _is_standard_linear(self.wv))
        ):
            return _fallback()

        is_5d = x.ndim == 5
        if is_5d:
            B, T_i, H_i, W_i, C = x.shape
            thw: tuple[int, int, int] | None = (int(T_i), int(H_i), int(W_i))
            L_q = int(T_i) * int(H_i) * int(W_i)
            x_flat = x.reshape(B, L_q, C)
        elif x.ndim == 3:
            B, L_q, C = x.shape
            thw = (int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])) if grid_thw is not None else None
            x_flat = x
        else:
            return _fallback()

        s = int(self.asym_kv_stride)
        if (
            C != int(self.d_in)
            or thw is None
            or thw[0] <= 1
            or min(thw[1], thw[2]) < int(self.asym_kv_min_hw)
            or L_q != int(n_prefix_tokens) + thw[0] * thw[1] * thw[2]
        ):
            return _fallback()

        H_k, W_k = _ceil_div(thw[1], s), _ceil_div(thw[2], s)
        L_kv = int(n_prefix_tokens) + thw[1] * thw[2] + (thw[0] - 1) * H_k * W_k
        if attn_mask is not None and attn_mask.shape[-1] != L_kv:
            return _fallback()

        M_q, M_kv = B * L_q, B * L_kv
        use_mx = bool(
            isinstance(self.wq, FP8Linear)
            and isinstance(self.wk, FP8Linear)
            and isinstance(self.wv, FP8Linear)
            and self.wq.fp8_cfg.recipe == "mxfp8"
            and self.wk.fp8_cfg.recipe == "mxfp8"
            and self.wv.fp8_cfg.recipe == "mxfp8"
            and (C % 32 == 0)
            and (int(self.wq.out_features) % 32 == 0)
            and (int(self.wk.out_features) % 32 == 0)
            and (int(self.wv.out_features) % 32 == 0)
            and self.wq._can_use_fp8(x_flat, M_q)
            and self.wk._can_use_fp8(x_flat, M_kv)
            and self.wv._can_use_fp8(x_flat, M_kv)
            and _w13.is_wave13_mxfp8_sm103_available(x_flat.device if x_flat.is_cuda else None)
        )
        # Honor non-MXFP8 (e.g. rowwise) or mixed-`min_m` `FP8Linear` recipes by delegating natively (`#3044` [P1-7])!
        any_fp8_active = any(
            isinstance(lin, FP8Linear) and lin._can_use_fp8(x_flat, m_len)
            for lin, m_len in ((self.wq, M_q), (self.wk, M_kv), (self.wv, M_kv))
        )
        if any_fp8_active and not use_mx:
            return _fallback()

        q_2d, k_2d, v_2d = g26_standalone_fa3d_asymkv_qkv(
            x_flat.reshape(M_q, C),
            self.wq.weight, self.wk.weight, self.wv.weight,
            B, L_q, int(n_prefix_tokens), thw[0], thw[1], thw[2], s, use_mx,
        )
        kv_cs = self._get_asym_kv_rope(thw, x_flat.device, stride=s, t_offset=0) if self.use_3d_rope else None
        return self._forward_from_qkv(
            q_2d.view(B, L_q, int(self.wq.out_features)),
            k_2d.view(B, L_kv, int(self.wk.out_features)),
            v_2d.view(B, L_kv, int(self.wv.out_features)),
            B=B, L=L_q, thw=thw, is_5d=is_5d, is_causal=is_causal,
            attn_mask=attn_mask, n_prefix_tokens=n_prefix_tokens,
            return_kv=return_kv, v0_resid=v0_resid, v_resid_lambda=v_resid_lambda,
            kv_cos_sin=kv_cs,
        )

    return _g26_fa3d_forward


def _make_g26_blk_run_norm1_qkv_pending(
    blk_ref: weakref.ReferenceType[nn.Module],
    active_box: list[bool],
    slot_key: tuple[int, str],
):
    """Thread-safe per-instance `'A'`-block `_run_norm1_qkv_pending` (`0` `norm1.__dict__` mutations, `<= 1` prev/topk call)."""

    def _g26_run_norm1_qkv_pending(
        self: VOSHybridBlock,
        x_base: torch.Tensor,
        pending_res: torch.Tensor | None,
        *,
        thw: tuple[int, int, int] | None,
        n_prefix_tokens: int,
        return_y: bool,
        attn_mask: torch.Tensor | None = None,
        salience_map: torch.Tensor | None = None,
        **extra_kwargs: Any,
    ) -> Any:
        def _fallback() -> Any:
            kw_fb: dict[str, Any] = dict(extra_kwargs)
            if salience_map is not None:
                kw_fb["salience_map"] = salience_map
            return _call_prev_method(
                self, blk_ref, slot_key,
                x_base, pending_res, thw=thw, n_prefix_tokens=n_prefix_tokens,
                return_y=return_y, attn_mask=attn_mask, **kw_fb,
            )

        if (
            (not active_box[0])
            or bool(extra_kwargs)
            or getattr(self, "kind", "") != "A"
            or salience_map is not None
            or return_y
            or thw is None
            or attn_mask is not None
        ):
            return _fallback()

        mx = self.mixer
        wq_m = getattr(mx, "wq", None)
        wk_m = getattr(mx, "wk", None)
        wv_m = getattr(mx, "wv", None)
        s = int(getattr(mx, "asym_kv_stride", 2))
        C = int(x_base.shape[-1])
        eff_dt = _resolve_compute_dtype(x_base)
        norm1_is_5b_clean = _is_5b_rmsnorm_only(self.norm1)

        if not (
            x_base.is_cuda
            and norm1_is_5b_clean
            and isinstance(mx, FlashAttention3D)
            and (not _has_any_hooks(mx))
            and bool(getattr(mx, "asym_kv_pool", False))
            and (not bool(getattr(mx, "_skip_fused_shared_qkv", False)))
            and s in (2, 3, 4)
            and int(thw[0]) > 1
            and min(int(thw[1]), int(thw[2])) >= int(getattr(mx, "asym_kv_min_hw", 0))
            and _is_standard_linear(wq_m)
            and _is_standard_linear(wk_m)
            and _is_standard_linear(wv_m)
        ):
            return _fallback()

        T_i, H_i, W_i = int(thw[0]), int(thw[1]), int(thw[2])
        B = int(x_base.shape[0])
        L_q = int(x_base.shape[1]) if x_base.ndim == 3 else (T_i * H_i * W_i)
        if L_q != int(n_prefix_tokens) + T_i * H_i * W_i:
            return _fallback()

        L_kv = int(n_prefix_tokens) + H_i * W_i + (T_i - 1) * _ceil_div(H_i, s) * _ceil_div(W_i, s)
        M_q, M_kv = B * L_q, B * L_kv
        fp8_wanted = any(
            isinstance(lin, FP8Linear) and lin._can_use_fp8(x_base, m_eff)
            for lin, m_eff in ((wq_m, M_q), (wk_m, M_kv), (wv_m, M_kv))
        )
        nv4_wanted = bool(getattr(self, "_nvfp4_qkv_enabled", False))

        # Path 1: Pure-BF16 (`bf16_fp8sdpa`) or BF16 Cooldown (`fp8_enabled=False`) -> Fused Norm1 + AsymKV Pool/Unpool!
        if (
            (not fp8_wanted)
            and (not nv4_wanted)
            and C in _SUPPORTED_ASYM_C
            and eff_dt in (torch.bfloat16, torch.float16, torch.float32, torch.float64)
        ):
            x_3d = x_base if x_base.ndim == 3 else x_base.reshape(B, L_q, C)
            r_3d = (pending_res if pending_res.ndim == 3 else pending_res.reshape(B, L_q, C)) if pending_res is not None else None
            x_sum_2d, q_2d, k_2d, v_2d = g26_bf16_norm1_asymkv_qkv(
                x_3d.reshape(M_q, C),
                r_3d.reshape(M_q, C) if r_3d is not None else None,
                self.norm1.weight,
                wq_m.weight, wk_m.weight, wv_m.weight,
                B, L_q, int(n_prefix_tokens), T_i, H_i, W_i, s, float(self.norm1.eps),
            )
            x_sum_3d = x_sum_2d.view(B, L_q, C) if r_3d is not None else x_3d
            x_sum = x_sum_3d if x_base.ndim == 3 else x_sum_3d.view(x_base.shape)
            return (
                x_sum,
                None,
                q_2d.view(B, L_q, int(wq_m.out_features)),
                k_2d.view(B, L_kv, int(wk_m.out_features)),
                v_2d.view(B, L_kv, int(wv_m.out_features)),
                True,
            )

        # Path 2: G23-A (MXFP8 active) -> invoke Wave-13 TMA `_W13AsymKVMXFP8Fn` directly with ZERO mutation of
        # `self.norm1.__dict__` (100% thread-safe across concurrent threads sharing a module; `#3063` [P2-2], `#3069` [P1-2])!
        if (
            bool(getattr(self, "_w13_mxfp8_enabled", True))
            and _is_w13_mxfp8_hw_available(x_base.device)
            and (C <= 8192)
            and (C % 32 == 0)
            and isinstance(wq_m, FP8Linear)
            and isinstance(wk_m, FP8Linear)
            and isinstance(wv_m, FP8Linear)
            and wq_m.fp8_cfg.recipe == "mxfp8"
            and wk_m.fp8_cfg.recipe == "mxfp8"
            and wv_m.fp8_cfg.recipe == "mxfp8"
            and (int(wq_m.out_features) % 32 == 0)
            and (int(wk_m.out_features) % 32 == 0)
            and (int(wv_m.out_features) % 32 == 0)
            and wq_m._can_use_fp8(x_base, M_q)
            and wk_m._can_use_fp8(x_base, M_kv)
            and wv_m._can_use_fp8(x_base, M_kv)
        ):
            _w13._g_sm103._gluon_ensure_dp_replica_rings(self)
            oob_fk = _w13._g_sm103._gluon_has_oob_initialized_cuda_fake(x_base, pending_res)
            xb_src = x_base.detach() if oob_fk else x_base
            pr_src = (pending_res.detach() if oob_fk else pending_res) if pending_res is not None else None
            x_3d = xb_src if xb_src.ndim == 3 else xb_src.reshape(B, L_q, C)
            if not _w13._w13_block_can_use_nvfp4_qkv(self, x_3d, M_q, require_qkv=True):
                self._nvfp4_qkv_ring_rotated_this_step = False
                r_3d = (pr_src if pr_src.ndim == 3 else pr_src.reshape(B, L_q, C)) if pr_src is not None else None
                sum_dt = _w13._w13_resolve_cuda_sum_dtype(x_3d, r_3d, r_3d is not None)
                x_2d = (x_3d.to(dtype=sum_dt) if x_3d.dtype != sum_dt else x_3d).reshape(M_q, C).contiguous()
                res_2d = (
                    (r_3d.to(dtype=sum_dt) if r_3d.dtype != sum_dt else r_3d).reshape(M_q, C).contiguous()
                    if r_3d is not None
                    else None
                )
                if oob_fk:
                    x_2d = x_2d.requires_grad_(bool(x_base.requires_grad))
                    if res_2d is not None and pending_res is not None:
                        res_2d = res_2d.requires_grad_(bool(pending_res.requires_grad))
                grad_en = torch.is_grad_enabled()
                use_packed_asym = bool(getattr(self, "_gen9_use_packed_asym_kv_fwd", False))
                with torch.cuda.device(x_2d.device):
                    x_sum_2d, q_2d, k_2d, v_2d = _w13._W13AsymKVMXFP8Fn.apply(
                        x_2d, res_2d, self.norm1.weight,
                        wq_m.weight, wk_m.weight, wv_m.weight,
                        B, L_q, int(n_prefix_tokens), T_i, H_i, W_i, s,
                        float(self.norm1.eps), use_packed_asym,
                        grad_en and x_base.requires_grad,
                        grad_en and (pending_res is not None and pending_res.requires_grad),
                        grad_en and self.norm1.weight.requires_grad,
                        grad_en and wq_m.weight.requires_grad,
                        grad_en and wk_m.weight.requires_grad,
                        grad_en and wv_m.weight.requires_grad,
                    )
                x_sum_3d = x_sum_2d.view(B, L_q, C) if r_3d is not None else x_3d
                x_sum = x_sum_3d if x_base.ndim == 3 else x_sum_3d.view(x_base.shape)
                return (
                    x_sum,
                    None,
                    q_2d.view(B, L_q, int(wq_m.out_features)),
                    k_2d.view(B, L_kv, int(wk_m.out_features)),
                    v_2d.view(B, L_kv, int(wv_m.out_features)),
                    True,
                )

        return _fallback()

    return _g26_run_norm1_qkv_pending


def _unwrap_model(model: nn.Module) -> nn.Module:
    m = model
    for _ in range(8):
        nxt = None
        if isinstance(m, nn.Module):
            nxt = m._modules.get("module") if "module" in m._modules else m._modules.get("_orig_mod")
        if not isinstance(nxt, nn.Module):
            return m
        m = nxt
    return m


def _walk_unique_modules(root: nn.Module) -> list[nn.Module]:
    out: list[nn.Module] = []
    seen: set[int] = set()
    stack: list[nn.Module] = [root]
    while stack:
        m = stack.pop()
        orig = _unwrap_model(m)
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        out.append(orig)
        for ch in reversed(list(getattr(orig, "_modules", {}).values())):
            if isinstance(ch, nn.Module):
                stack.append(ch)
    return out


_AUX_SLOT_KINDS: frozenset[str] = frozenset({"clean_getstate", "clean_replicate_dp"})


@dataclasses.dataclass
class _MethodSlot:
    mod_ref: weakref.ReferenceType[nn.Module]
    slot_key: tuple[int, str]
    active_box: list[bool]
    our_fn: Any
    kind: str


@dataclasses.dataclass
class _ModelPatchState:
    gen_id: int
    refs: int
    opts: tuple[bool, bool, bool]
    slots: list[_MethodSlot]
    report: dict[str, Any]


_LOCK = threading.RLock()
_GEN_SEQ: int = 0
_MODEL_STATES: weakref.WeakKeyDictionary[nn.Module, _ModelPatchState] = weakref.WeakKeyDictionary()


class G26AHandle:
    """Reversible, refcounted, generation-guarded, deepcopy-safe handle returned by `install_g26a(model)`."""

    def __init__(self, model: nn.Module, report: dict[str, Any], gen_id: int) -> None:
        self._model_ref = weakref.ref(_unwrap_model(model))
        self.report = copy.deepcopy(report)
        self._gen_id = int(gen_id)
        self._release_token: list[bool] = [False]

    def __copy__(self) -> "G26AHandle":
        out = G26AHandle.__new__(G26AHandle)
        out._model_ref = self._model_ref
        out.report = copy.deepcopy(self.report)
        out._gen_id = self._gen_id
        out._release_token = self._release_token
        return out

    def __deepcopy__(self, memo: dict[int, Any]) -> "G26AHandle":
        out = self.__copy__()
        memo[id(self)] = out
        return out

    def uninstall(self) -> dict[str, Any]:
        with _LOCK:
            if self._release_token[0]:
                return {"already_released": True, "refs": self._current_refs()}
            self._release_token[0] = True
            m = self._model_ref()
            if m is None:
                return {"model_collected": True, "refs": 0}
            st = _MODEL_STATES.get(m)
            if st is None or st.gen_id != self._gen_id:
                return {"stale_handle": True, "refs": int(st.refs) if st is not None else 0}
            return _release_one_locked(m)

    def _current_refs(self) -> int:
        m = self._model_ref()
        if m is None:
            return 0
        st = _MODEL_STATES.get(m)
        return int(st.refs) if (st is not None and st.gen_id == self._gen_id) else 0

    def __enter__(self) -> "G26AHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.uninstall()


def _rollback_slots(slots: list[_MethodSlot]) -> tuple[int, int]:
    restored = 0
    buried = 0
    for sl in reversed(slots):
        sl.active_box[0] = False
        mod = sl.mod_ref()
        if mod is None:
            continue
        method_name = sl.slot_key[1]
        st_map = mod.__dict__.get(_PREV_STASH_ATTR)
        had_d, raw_p = st_map.get(sl.slot_key, (False, None)) if isinstance(st_map, dict) else (False, None)
        cur = mod.__dict__.get(method_name)
        if isinstance(cur, _G26Bound) and cur._fn is sl.our_fn and cur._owner_ref() is mod:
            if had_d:
                mod.__dict__[method_name] = raw_p
            else:
                mod.__dict__.pop(method_name, None)
            if isinstance(st_map, dict):
                st_map.pop(sl.slot_key, None)
                if not st_map:
                    mod.__dict__.pop(_PREV_STASH_ATTR, None)
            if sl.kind not in _AUX_SLOT_KINDS:
                restored += 1
        elif (had_d and cur is raw_p) or ((not had_d) and (method_name not in mod.__dict__)):
            # `setattr` failed before installing `_G26Bound` — clean `st_map` without counting buried (`#3063` [P2-3])!
            if isinstance(st_map, dict):
                st_map.pop(sl.slot_key, None)
                if not st_map:
                    mod.__dict__.pop(_PREV_STASH_ATTR, None)
        else:
            if sl.kind not in _AUX_SLOT_KINDS:
                buried += 1
    return restored, buried


def _release_one_locked(raw: nn.Module) -> dict[str, Any]:
    st = _MODEL_STATES.get(raw)
    if st is None:
        return {"uninstalled": 0, "refs": 0}
    st.refs -= 1
    if st.refs > 0:
        return {"uninstalled": 0, "refs": st.refs}

    try:
        restored, buried = _rollback_slots(st.slots)
    finally:
        _MODEL_STATES.pop(raw, None)
    return {"uninstalled": restored, "buried": buried, "refs": 0}


def _install_slot(
    slots: list[_MethodSlot],
    gen_id: int,
    mod: nn.Module,
    method_name: str,
    make_fn: Any,
    kind: str,
) -> None:
    st_map = mod.__dict__.get(_PREV_STASH_ATTR)
    if not isinstance(st_map, dict):
        st_map = {}
        mod.__dict__[_PREV_STASH_ATTR] = st_map
    if kind not in _AUX_SLOT_KINDS:
        if (gen_id, "__getstate__") not in st_map:
            _install_slot(slots, gen_id, mod, "__getstate__", _make_g26_clean_getstate, "clean_getstate")
            st_map = mod.__dict__[_PREV_STASH_ATTR]
        if (gen_id, "_replicate_for_data_parallel") not in st_map:
            _install_slot(
                slots, gen_id, mod, "_replicate_for_data_parallel", _make_g26_clean_replicate_for_dp, "clean_replicate_dp"
            )
            st_map = mod.__dict__[_PREV_STASH_ATTR]

    mod_ref = weakref.ref(mod)
    slot_key = (int(gen_id), method_name)
    had_d = method_name in mod.__dict__
    raw_p = mod.__dict__.get(method_name)
    st_map[slot_key] = (had_d, raw_p)
    active_box: list[bool] = [True]
    fn = make_fn(mod_ref, active_box, slot_key)
    bound = _G26Bound(fn, mod, slot_key, active_box)
    slot_rec = _MethodSlot(mod_ref, slot_key, active_box, fn, kind)
    slots.append(slot_rec)
    # Keep `slot_rec` in `slots` so `install_g26a`'s `_rollback_slots(slots)` unwinds BOTH pre-assign and post-assign
    # `setattr` exceptions cleanly (`#3069` [P2-1]).
    setattr(mod, method_name, bound)


def install_g26a(
    model: nn.Module,
    *,
    enable_kv_pad128: bool = True,
    enable_s15_bwd_opt: bool = True,
    enable_asymkv_fusion: bool = True,
) -> G26AHandle:
    """Install Track `G26-A` `% 128`-KV-padded cuDNN FP8-SDPA BWD + Zero-Atomic S15 Prep/Guard + AsymKV Fusions.

    Per-model-instance isolated (`0` global state mutations, `0` strong-ref cycles), refcounted, reversible,
    `copy.copy`/`copy.deepcopy`/`DataParallel`/`pickle`-isolated, and buried-wrapper safe.
    """
    global _GEN_SEQ
    if not isinstance(model, nn.Module):
        raise TypeError(f"Expected nn.Module, got {type(model)!r}")
    raw = _unwrap_model(model)
    opts = (bool(enable_kv_pad128), bool(enable_s15_bwd_opt), bool(enable_asymkv_fusion))

    with _LOCK:
        existing = _MODEL_STATES.get(raw)
        if existing is not None:
            if existing.opts != opts:
                raise ValueError(f"install_g26a options mismatch on already-patched model: {opts} != {existing.opts}")
            existing.refs += 1
            rep = {**existing.report, "refs": existing.refs}
            return G26AHandle(raw, rep, existing.gen_id)

        _GEN_SEQ += 1
        gen_id = _GEN_SEQ
        slots: list[_MethodSlot] = []
        counts = {
            "fa3d_s15_bwd_patched": 0,
            "fused_asym_fa3d_s15_bwd_patched": 0,
            "fa3d_standalone_asymkv_patched": 0,
            "attn_blocks_norm1_asymkv_patched": 0,
        }

        try:
            for orig in _walk_unique_modules(raw):
                if isinstance(orig, FlashAttention3D) and orig.head_dim == 128 and orig.n_heads == orig.n_kv_heads:
                    if enable_s15_bwd_opt or enable_kv_pad128:
                        _install_slot(
                            slots, gen_id, orig, "_forward_from_qkv",
                            lambda mr, ab, sk: _make_g26_fa3d_forward_from_qkv(mr, ab, sk, bool(enable_kv_pad128)),
                            "fa3d_s15_bwd",
                        )
                        counts["fa3d_s15_bwd_patched"] += 1
                        if isinstance(orig, FusedAsymKVFlashAttention3D):
                            _install_slot(
                                slots, gen_id, orig, "_forward_from_asym_qkv",
                                lambda mr, ab, sk: _make_g26_asym_fa3d_forward_from_qkv(mr, ab, sk, bool(enable_kv_pad128)),
                                "fused_asym_fa3d_s15_bwd",
                            )
                            counts["fused_asym_fa3d_s15_bwd_patched"] += 1
                    if (
                        enable_asymkv_fusion
                        and bool(getattr(orig, "asym_kv_pool", False))
                        and (not isinstance(orig, FusedAsymKVFlashAttention3D))
                        and (type(orig).forward is FlashAttention3D.forward)
                        and ("forward" not in orig.__dict__)
                    ):
                        _install_slot(slots, gen_id, orig, "forward", _make_g26_standalone_fa3d_forward, "fa3d_standalone_asymkv")
                        counts["fa3d_standalone_asymkv_patched"] += 1

                elif (
                    enable_asymkv_fusion
                    and isinstance(orig, VOSHybridBlock)
                    and getattr(orig, "kind", "") == "A"
                    and hasattr(orig, "_run_norm1_qkv_pending")
                ):
                    _install_slot(slots, gen_id, orig, "_run_norm1_qkv_pending", _make_g26_blk_run_norm1_qkv_pending, "blk_norm1_asymkv")
                    counts["attn_blocks_norm1_asymkv_patched"] += 1
        except BaseException:
            _rollback_slots(slots)
            raise

        report: dict[str, Any] = {
            **counts,
            "total_patched": sum(counts.values()),
            "opts": {
                "enable_kv_pad128": opts[0],
                "enable_s15_bwd_opt": opts[1],
                "enable_asymkv_fusion": opts[2],
            },
            "refs": 1,
        }
        _MODEL_STATES[raw] = _ModelPatchState(gen_id=gen_id, refs=1, opts=opts, slots=slots, report=report)
        return G26AHandle(raw, report, gen_id)


def uninstall_g26a(model: nn.Module) -> dict[str, Any]:
    """Release one reference of Track `G26-A` on `model` (unpatches all bound methods when `refs == 0`)."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"Expected nn.Module, got {type(model)!r}")
    with _LOCK:
        return _release_one_locked(_unwrap_model(model))


def g26a_status(model: nn.Module) -> dict[str, Any]:
    raw = _unwrap_model(model)
    with _LOCK:
        st = _MODEL_STATES.get(raw)
        if st is None:
            return {"installed": False, "refs": 0}
        return {"installed": True, "refs": st.refs, "report": copy.deepcopy(st.report)}


__all__ = [
    "G26AHandle",
    "PILOT_ABLATIONS",
    "TOUCHED",
    "files_sha256",
    "g26_fa3d_qkv_prep_fp8_sdpa",
    "g26a_status",
    "install_g26a",
    "uninstall_g26a",
]
