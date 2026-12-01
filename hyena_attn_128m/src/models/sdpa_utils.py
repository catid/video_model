"""Blackwell (`sm_120`) SDPA backend dispatch & zero-duplicate additive mask helpers.

Root cause addressed (verified in PyTorch 2.14.0+cu132 `libtorch_cuda.so` + cuDNN 9.24.0):
  1. PyTorch's `sdp::select_sdp_backend` initializes `sDPPriorityOrder` to
     `[FLASH(1), EFFICIENT(2), MATH(0), CUDNN(3), OVERRIDEABLE(4)]`, placing `CUDNN_ATTENTION`
     behind `MATH` (unreachable unless promoted). Auto-promotion to `[CUDNN, FLASH, EFFICIENT, MATH]`
     checks `cudnn_version > 91500 && (major == 9 || major == 10)`, omitting Blackwell Workstation
     `sm_120`/`sm_121` (`major == 12`) even though `check_cudnn_hardware_support` accepts `[sm80, sm121]`
     and cuDNN 9.24.0 ships native `CUDNN_SDPA_FORT_NATIVE_SDPA_12X` + `BPROP_SM120` engines.
     Consequently, every masked SDPA call fell through `FLASH` (rejects `attn_mask`) directly to
     Ampere `fmha_cutlass{F,B}_bf16_aligned_64x64_sm80` (`285.1 ms` / `27.3%` of training step!).
  2. Passing a `torch.bool` `attn_mask` to `F.scaled_dot_product_attention` invokes C++
     `convert_boolean_attn_mask` on *every* call, allocating and saving for backward separate `q.dtype`
     additive bias copies per layer (`4x` across `MemoryCrossAttentionLayer`, `8x` across `A_asym`
     `[1, 1, L_q, L_k]` = `330 MB` @ `384x640` / `645 MB` @ `448x768` per step!).
"""

from __future__ import annotations

import os
from typing import List, Optional

import torch
from torch.nn.attention import SDPBackend

_BLACKWELL_SDPA_CHECKED: bool = False
_CUDNN_MIN_VERSION_FOR_PRIORITY: int = 91500


def _parse_blackwell_sdpa_mode() -> Optional[str]:
    """Return `'cudnn_first'`, `'flash_first'`, or `None` (disabled)."""
    deprio = os.environ.get("TORCH_CUDNN_SDPA_DEPRIORITIZED", "0").strip().lower()
    if deprio in ("1", "true", "on", "yes"):
        return None
    raw = os.environ.get("DISTILL_VOS_BLACKWELL_CUDNN_SDPA", "1").strip().lower()
    if raw in ("0", "false", "off", "no", "none", "disabled"):
        return None
    if raw in ("flash_first", "flash"):
        return "flash_first"
    return "cudnn_first"


def maybe_enable_blackwell_cudnn_sdpa(
    device: Optional[torch.device] = None,
    *,
    force_recheck: bool = False,
) -> Optional[List[int]]:
    """Promote `CUDNN_ATTENTION` ahead of `EFFICIENT_ATTENTION` on Blackwell `sm_120`/`sm_121`.

    Strictly a no-op on CPU, non-`sm_120/121` GPUs, `cuDNN < 9.15.0`, when cuDNN SDP is disabled,
    or when disabled via `DISTILL_VOS_BLACKWELL_CUDNN_SDPA=0` / `TORCH_CUDNN_SDPA_DEPRIORITIZED=1`.
    Never initializes CUDA when called with a CPU device.
    """
    global _BLACKWELL_SDPA_CHECKED
    if device is not None and device.type != "cuda":
        return None
    if _BLACKWELL_SDPA_CHECKED and not force_recheck:
        return None

    mode = _parse_blackwell_sdpa_mode()
    if mode is None:
        _BLACKWELL_SDPA_CHECKED = True
        return None

    if not torch.cuda.is_available():
        return None
    if not torch.backends.cudnn.is_available():
        _BLACKWELL_SDPA_CHECKED = True
        return None
    if not torch.backends.cuda.cudnn_sdp_enabled():
        # Transient scoped `with sdpa_kernel(SDPBackend.MATH):` disables cuDNN temporarily;
        # do NOT latch `_BLACKWELL_SDPA_CHECKED = True` so promotion still activates after exit!
        return None

    cudnn_ver = int(torch.backends.cudnn.version() or 0)
    if cudnn_ver < _CUDNN_MIN_VERSION_FOR_PRIORITY:
        _BLACKWELL_SDPA_CHECKED = True
        return None

    major, minor = torch.cuda.get_device_capability(device)
    if not (major == 12 and minor <= 1):
        _BLACKWELL_SDPA_CHECKED = True
        return None

    if not (hasattr(torch._C, "_get_sdp_priority_order") and hasattr(torch._C, "_set_sdp_priority_order")):
        _BLACKWELL_SDPA_CHECKED = True
        return None

    cudnn_id = int(SDPBackend.CUDNN_ATTENTION)
    flash_id = int(SDPBackend.FLASH_ATTENTION)
    eff_id = int(SDPBackend.EFFICIENT_ATTENTION)
    math_id = int(SDPBackend.MATH)

    cur_order = [int(x) for x in torch._C._get_sdp_priority_order()]
    if (
        not force_recheck
        and cudnn_id in cur_order
        and eff_id in cur_order
        and cur_order.index(cudnn_id) < cur_order.index(eff_id)
    ):
        _BLACKWELL_SDPA_CHECKED = True
        return cur_order

    if mode == "flash_first":
        desired_head = [flash_id, cudnn_id, eff_id, math_id]
    else:
        desired_head = [cudnn_id, flash_id, eff_id, math_id]

    new_order = list(desired_head)
    for b_id in cur_order:
        if b_id not in new_order:
            new_order.append(b_id)
    torch._C._set_sdp_priority_order(new_order)
    _BLACKWELL_SDPA_CHECKED = True
    return new_order


def resolve_sdpa_dtype(x: torch.Tensor, weight: Optional[torch.Tensor] = None) -> torch.dtype:
    """Resolve the exact `q/k/v` dtype produced by `nn.Linear` inside SDPA under current autocast state."""
    dev_type = x.device.type
    if dev_type in ("cuda", "cpu") and torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    if weight is not None and weight.is_floating_point():
        return weight.dtype
    return x.dtype if x.is_floating_point() else torch.float32


def bool_mask_to_additive_bias(mask_bool: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Convert bool mask (`True=keep, False=mask`) to contiguous `0.0 / -inf` additive bias matching PyTorch."""
    return torch.zeros(mask_bool.shape, dtype=dtype, device=mask_bool.device).masked_fill(
        ~mask_bool, float("-inf")
    ).contiguous()


def bool_key_mask_to_additive_bias(
    slot_valid_bk_m: torch.Tensor,
    repeat_per_slot: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Convert `[BK, M]` bool slot-validity mask to `[BK, 1, 1, M * N]` contiguous `0.0 / -inf` additive bias."""
    bk, m = slot_valid_bk_m.shape
    slot_bias = torch.zeros((bk, m), dtype=dtype, device=slot_valid_bk_m.device).masked_fill(
        ~slot_valid_bk_m, float("-inf")
    )
    if repeat_per_slot == 1:
        return slot_bias.reshape(bk, 1, 1, m).contiguous()
    return (
        slot_bias.unsqueeze(-1)
        .expand(bk, m, repeat_per_slot)
        .reshape(bk, 1, 1, m * repeat_per_slot)
        .contiguous()
    )
