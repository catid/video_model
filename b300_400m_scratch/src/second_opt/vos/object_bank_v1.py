"""PR-2 Revised `T-Bank-1` (`A1a..A1d`) & Decoder `CompIC2` (`A2`) Object-Bank (`object_bank_v1.py`).

Implements the Astra-6.3 Track-3 reconciled ablation ladder with exact Step-0 identity:
  - `none` (`A0`): Exact unmodified donor continuation (paired with `MatchedSequentialChunkSampler`).
  - `prompt_parts` (`A1a`): Immutable prompt descriptor + 4 learned-query soft-assigned part
    descriptors (0 PCA/eigenvector sign flips!) attached via a parallel zero-initialized output
    residual branch (`w_out = 0`) right after `mid_proj_back` (`mid_out_norm`/`mid_proj_back`
    stay `[600]` — zero midpoint width change!).
  - `pos_bank` (`A1b`): `A1a` + recent positive FIFO + diversity-ranked long-term positive bank,
    reading a detached snapshot and writing chronologically after each chunk.
  - `pos_provisional_drm` (`A1c`): `A1b` + provisional, aging, cancel-on-reacquisition DRM
    negatives requiring multi-observation confirmation + hard max-similarity cap against
    immutable prompt/part anchors (preventing missed-reappearance self-poisoning!) + 100% finite
    empty-bank spherical margin & dummy-sink attention math.
  - `pos_drm_presence` (`A1d`): `A1c` + independently supervised `DecoupledPresenceHead` adding a
    zero-initialized linear residual (`pres_occ_out = 0`) to `occ_logits` (preserving bit-exact
    `mask_logits` AND `occ_logits` at Step 0 — NO `p_pres * sigmoid(l_mask)` destruction at init!).
  - `decoder_compic2` (`A2`): Lightweight decoder-only anchor verification + ring/competitor
    margin & re-entry wakeup residual (`w_mask_out = 0`, `w_occ_out = 0`) mounted 100% downstream
    of `L0..L7 GMoE`.

Includes `compute_objbank_writer_aux_loss` (current-chunk prompt/reappearance contrastive loss,
positive-vs-distractor margin loss, admission quality prediction loss, and independent presence
loss) so detached cross-chunk carry never starves the writer.
"""

from __future__ import annotations

import contextlib
import functools
from dataclasses import dataclass
import math
from typing import Any, Iterator, Mapping, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.graft_harness import (
    clone_detached_tree,
    is_checkpoint_or_aux_replay_active,
    tag_graft_module,
)

VALID_OBJBANK_MODES: tuple[str, ...] = (
    "none",
    "prompt_parts",
    "pos_bank",
    "pos_provisional_drm",
    "pos_drm_presence",
    "decoder_compic2",
)

AUX_ONLY_OBJBANK_MODES: tuple[str, ...] = ("writer_aux_only",)

ALL_OBJBANK_MODES: tuple[str, ...] = VALID_OBJBANK_MODES + AUX_ONLY_OBJBANK_MODES

MID_OBJBANK_MODES: tuple[str, ...] = (
    "writer_aux_only",
    "prompt_parts",
    "pos_bank",
    "pos_provisional_drm",
    "pos_drm_presence",
)

DECODER_OBJBANK_MODES: tuple[str, ...] = (
    "pos_drm_presence",
    "decoder_compic2",
)


def normalize_objbank_mode(mode: str | None) -> str:
    m = str(mode or "none").strip().lower()
    aliases = {
        "": "none",
        "off": "none",
        "a0": "none",
        "writer_only": "writer_aux_only",
        "a1a": "prompt_parts",
        "a1b": "pos_bank",
        "a1c": "pos_provisional_drm",
        "a1d": "pos_drm_presence",
        "a2": "decoder_compic2",
    }
    m = aliases.get(m, m)
    if m not in ALL_OBJBANK_MODES:
        raise ValueError(f"Unknown objbank_mode={mode!r}; expected one of {ALL_OBJBANK_MODES}")
    return m


def uses_mid_objbank(mode: str | None) -> bool:
    return normalize_objbank_mode(mode) in MID_OBJBANK_MODES


def uses_decoder_objbank(mode: str | None) -> bool:
    return normalize_objbank_mode(mode) in DECODER_OBJBANK_MODES


def is_writer_aux_only_mode(mode: str | None) -> bool:
    return normalize_objbank_mode(mode) == "writer_aux_only"


def uses_persistent_objbank_state(mode: str | None, *, zero_residual: bool = False) -> bool:
    norm = normalize_objbank_mode(mode)
    if norm in ("none", "writer_aux_only") or bool(zero_residual):
        return False
    return True


def _is_objbank_state_key(key: str) -> bool:
    return any(seg in ("objbank_mid", "objbank_dec") for seg in str(key).split("."))


def strip_objbank_state_dict(ckpt_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Return a bank-free Soup5-compatible copy of a checkpoint dict or raw state_dict.

    Removes all `objbank_mid.*` / `objbank_dec.*` parameter keys (including DDP `module.` and
    compiled `_orig_mod.` prefixes) and resets `objbank_mode="none"` (and opt-in bank flags)
    in `model_config` without mutating the input mapping.
    """
    container_sd_keys = ("model_state_dict", "ema_state_dict", "state_dict", "raw_state_dict")
    is_ckpt_container = any(k in ckpt_dict for k in (*container_sd_keys, "model_config", "objbank_mode"))
    if not is_ckpt_container:
        return {k: v for k, v in ckpt_dict.items() if not _is_objbank_state_key(k)}

    out: dict[str, Any] = dict(ckpt_dict)
    for sk in container_sd_keys:
        sd = out.get(sk)
        if isinstance(sd, Mapping):
            out[sk] = {k: v for k, v in sd.items() if not _is_objbank_state_key(k)}
    for cfg_key in ("model_config", "resolved_model_kwargs"):
        cfg = out.get(cfg_key)
        if isinstance(cfg, Mapping):
            cfg_copy = dict(cfg)
            if cfg_key == "model_config" or "objbank_mode" in cfg_copy:
                cfg_copy["objbank_mode"] = "none"
            if "objbank_v11_gates" in cfg_copy:
                cfg_copy["objbank_v11_gates"] = False
            if "objbank_zero_residual" in cfg_copy:
                cfg_copy["objbank_zero_residual"] = False
            if "objbank_cosine_attn" in cfg_copy:
                cfg_copy["objbank_cosine_attn"] = False
            out[cfg_key] = cfg_copy
    if "objbank_mode" in out:
        out["objbank_mode"] = "none"
    return out


@contextlib.contextmanager
def _isolated_init_rng(seed: int, *, is_meta: bool) -> Iterator[None]:
    """Isolate grafted module parameter init RNG so donor parameter init order never shifts."""
    if is_meta:
        yield
        return
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        yield


def _safe_l2_norm_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Strict FP32 unit-L2 normalization returning exact `0.0` on zero/non-finite vectors."""
    xf = x.float()
    # Mask before squaring and before sqrt so backward never encounters 0/0 or NaN * 0.
    xf = torch.where(torch.isfinite(xf).all(-1, keepdim=True), xf, 0.0)
    n_sq = (xf * xf).sum(-1, keepdim=True)
    valid = torch.isfinite(n_sq) & (n_sq > eps * eps)
    safe_n = torch.where(valid, n_sq, 1.0).sqrt()
    return torch.where(valid, xf / safe_n, 0.0)


def _valid_descriptor(raw: torch.Tensor) -> torch.Tensor:
    norm = raw.float().norm(dim=-1)
    return torch.isfinite(raw).all(-1) & torch.isfinite(norm) & (norm > 1e-6)


def _projection_input(x: torch.Tensor) -> torch.Tensor:
    # Avoid widening full trunk features before autocast projects them down.
    dev = x.device.type
    dtype = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else torch.float32
    return torch.nan_to_num(x.to(dtype), nan=0.0, posinf=0.0, neginf=0.0)


def _gn_groups(channels: int, max_groups: int = 8) -> int:
    c = int(channels)
    for g in (max_groups, 16, 8, 4, 2, 1):
        if g <= max_groups and c % g == 0:
            return g
    return 1


def _downsample_mask_area(mask_4d: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """Downsample `(N, 1, H, W)` float mask in `[0, 1]` to `target_hw` in FP32."""
    mf = torch.nan_to_num(mask_4d.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    if tuple(mf.shape[-2:]) == tuple(target_hw):
        return mf
    return F.interpolate(mf, size=target_hw, mode="area")


# =============================================================================
# Persistent Cross-Chunk Object-Bank State (`Σ_carry`)
# =============================================================================


@dataclass
class ObjectBankState:
    """Detached per-`(B*K)` object-bank carry state across sequential `T=16` chunks.

    Every field is a Tensor (or `None` for unused mode tiers) so `clone_detached_tree`
    deep-clones storage with zero autograd aliasing.
    """

    mode: str
    # Immutable chunk-0 prompt & 4 soft-assigned part anchors
    prompt_proto: torch.Tensor
    prompt_valid: torch.Tensor
    immutable_part_protos: torch.Tensor
    slow_part_protos: torch.Tensor
    part_valid: torch.Tensor
    # Positive temporal banks (`A1b..A1d`)
    recent_protos: torch.Tensor
    recent_qual: torch.Tensor
    recent_step: torch.Tensor
    recent_valid: torch.Tensor
    long_protos: torch.Tensor
    long_qual: torch.Tensor
    long_step: torch.Tensor
    long_valid: torch.Tensor
    # Legacy checkpoint fields only. Positive reads use recent and long slots.
    prov_pos_protos: torch.Tensor
    prov_pos_valid: torch.Tensor
    # Provisional, aging, cancel-on-reacquisition DRM negatives (`A1c..A1d`)
    prov_neg_protos: torch.Tensor
    prov_neg_count: torch.Tensor
    prov_neg_age: torch.Tensor
    prov_neg_centroid: torch.Tensor
    prov_neg_valid: torch.Tensor
    drm_protos: torch.Tensor
    drm_strength: torch.Tensor
    drm_age: torch.Tensor
    drm_valid: torch.Tensor
    # Episode counters
    occ_streak: torch.Tensor
    global_frame_step: torch.Tensor
    # Optional decoder `CompIC2` (`A2`) carried prototypes
    dec_fg_proto: torch.Tensor | None = None
    dec_fg_valid: torch.Tensor | None = None
    dec_comp_protos: torch.Tensor | None = None
    dec_comp_strength: torch.Tensor | None = None
    dec_comp_valid: torch.Tensor | None = None
    # Initialized rows with an invalid anchor can still acquire the pinned prompt.
    initialized: bool = True


def concat_object_bank_states(states: Sequence[ObjectBankState | None]) -> ObjectBankState | None:
    """Pack detached rows in adapter order. A missing track contributes one cold row."""
    template = next((s for s in states if s is not None and s.initialized), None)
    if template is None:
        return None
    for state in states:
        if state is not None and state.mode != template.mode:
            raise ValueError("Cannot batch different object-bank modes")

    packed: dict[str, Any] = {}
    for name, ref in vars(template).items():
        if not isinstance(ref, torch.Tensor):
            packed[name] = ref
            continue
        rows = []
        for state in states:
            if state is None or not state.initialized:
                count = 1 if state is None else state.prompt_proto.size(0)
                fill = -1 if name in ("recent_step", "long_step") else 0
                rows.append(ref.new_full((count, *ref.shape[1:]), fill))
            else:
                rows.append(getattr(state, name).detach())
        packed[name] = torch.cat(rows, dim=0)
    return ObjectBankState(**packed)


def slice_object_bank_state(state: ObjectBankState | None, idx: int) -> ObjectBankState | None:
    """Copy one BK row without retaining storage for any other object or view."""
    if state is None:
        return None
    if not 0 <= idx < state.prompt_proto.size(0):
        raise IndexError(idx)
    return ObjectBankState(**{
        k: v[idx : idx + 1].detach().clone() if isinstance(v, torch.Tensor) else v
        for k, v in vars(state).items()
    })


def make_empty_object_bank_state(
    bk: int,
    *,
    mode: str = "pos_drm_presence",
    d_bank: int = 128,
    num_parts: int = 4,
    recent_slots: int = 6,
    long_slots: int = 8,
    prov_neg_slots: int = 6,
    drm_slots: int = 8,
    dec_comp_dim: int = 48,
    dec_comp_slots: int = 4,
    device: torch.device | str = "cpu",
    initialized: bool = True,
) -> ObjectBankState:
    """Allocate a 100% empty (`all valid == False`) `ObjectBankState` on `device`."""
    dev = torch.device(device)
    m = normalize_objbank_mode(mode)
    BK = int(bk)
    D = int(d_bank)
    P = int(num_parts)
    Mr = int(recent_slots)
    Ml = int(long_slots)
    Mp = int(prov_neg_slots)
    Md = int(drm_slots)
    Dc = int(dec_comp_dim)
    Mc = int(dec_comp_slots)

    return ObjectBankState(
        mode=m,
        prompt_proto=torch.zeros((BK, 1, D), device=dev, dtype=torch.float32),
        prompt_valid=torch.zeros((BK, 1), device=dev, dtype=torch.bool),
        immutable_part_protos=torch.zeros((BK, P, D), device=dev, dtype=torch.float32),
        slow_part_protos=torch.zeros((BK, P, D), device=dev, dtype=torch.float32),
        part_valid=torch.zeros((BK, P), device=dev, dtype=torch.bool),
        recent_protos=torch.zeros((BK, Mr, D), device=dev, dtype=torch.float32),
        recent_qual=torch.zeros((BK, Mr), device=dev, dtype=torch.float32),
        recent_step=torch.full((BK, Mr), -1, device=dev, dtype=torch.int64),
        recent_valid=torch.zeros((BK, Mr), device=dev, dtype=torch.bool),
        long_protos=torch.zeros((BK, Ml, D), device=dev, dtype=torch.float32),
        long_qual=torch.zeros((BK, Ml), device=dev, dtype=torch.float32),
        long_step=torch.full((BK, Ml), -1, device=dev, dtype=torch.int64),
        long_valid=torch.zeros((BK, Ml), device=dev, dtype=torch.bool),
        prov_pos_protos=torch.zeros((BK, 2, D), device=dev, dtype=torch.float32),
        prov_pos_valid=torch.zeros((BK, 2), device=dev, dtype=torch.bool),
        prov_neg_protos=torch.zeros((BK, Mp, D), device=dev, dtype=torch.float32),
        prov_neg_count=torch.zeros((BK, Mp), device=dev, dtype=torch.int32),
        prov_neg_age=torch.zeros((BK, Mp), device=dev, dtype=torch.int32),
        prov_neg_centroid=torch.zeros((BK, Mp, 2), device=dev, dtype=torch.float32),
        prov_neg_valid=torch.zeros((BK, Mp), device=dev, dtype=torch.bool),
        drm_protos=torch.zeros((BK, Md, D), device=dev, dtype=torch.float32),
        drm_strength=torch.zeros((BK, Md), device=dev, dtype=torch.float32),
        drm_age=torch.zeros((BK, Md), device=dev, dtype=torch.int32),
        drm_valid=torch.zeros((BK, Md), device=dev, dtype=torch.bool),
        occ_streak=torch.zeros((BK,), device=dev, dtype=torch.int32),
        global_frame_step=torch.zeros((BK,), device=dev, dtype=torch.int64),
        dec_fg_proto=torch.zeros((BK, 1, Dc), device=dev, dtype=torch.float32),
        dec_fg_valid=torch.zeros((BK, 1), device=dev, dtype=torch.bool),
        dec_comp_protos=torch.zeros((BK, Mc, Dc), device=dev, dtype=torch.float32),
        dec_comp_strength=torch.zeros((BK, Mc), device=dev, dtype=torch.float32),
        dec_comp_valid=torch.zeros((BK, Mc), device=dev, dtype=torch.bool),
        initialized=bool(initialized),
    )


def compute_finite_spherical_margin(
    z_tok: torch.Tensor,
    pos_protos: torch.Tensor,
    pos_valid: torch.Tensor,
    neg_protos: torch.Tensor | None = None,
    neg_valid: torch.Tensor | None = None,
    neg_weights: torch.Tensor | None = None,
    *,
    tau: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute finite `(s_pos, s_neg, margin)` in FP32 even when positive or negative banks are 100% empty.

    Args:
      z_tok: `[BK, L, D]` unit-L2 token descriptors (FP32).
      pos_protos: `[BK, M_pos, D]` unit-L2 positive prototypes.
      pos_valid: `[BK, M_pos]` bool validity mask.
      neg_protos: optional `[BK, M_neg, D]` unit-L2 negative prototypes.
      neg_valid: optional `[BK, M_neg]` bool validity mask.
      neg_weights: optional `[BK, M_neg]` bounded negative strength weights in `[0, 1]`.

    Returns:
      `(s_pos, s_neg, margin)` each of shape `[BK, L]` in FP32, guaranteed 100% finite.
    """
    with torch.autocast(device_type=z_tok.device.type, enabled=False):
        pv_pre = pos_valid.to(device=z_tok.device, dtype=torch.bool)
        pos_clean = torch.where(pv_pre[..., None], pos_protos, torch.zeros_like(pos_protos))
        neg_clean = None
        if neg_protos is not None:
            if neg_valid is not None:
                nv_pre = neg_valid.to(device=z_tok.device, dtype=torch.bool)
                neg_clean = torch.where(nv_pre[..., None], neg_protos, torch.zeros_like(neg_protos))
            else:
                neg_clean = neg_protos
        return _unit_margin(
            _safe_l2_norm_fp32(z_tok), _safe_l2_norm_fp32(pos_clean), pos_valid,
            _safe_l2_norm_fp32(neg_clean) if neg_clean is not None else None,
            neg_valid, neg_weights, tau=tau,
        )


def _unit_margin(
    z_f: torch.Tensor, pos_protos: torch.Tensor, pos_valid: torch.Tensor,
    neg_protos: torch.Tensor | None = None, neg_valid: torch.Tensor | None = None,
    neg_weights: torch.Tensor | None = None, *, tau: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Internal path for already normalized FP32 descriptors with autocast disabled."""

    if pos_protos.shape[1] == 0:
        s_pos = z_f.sum(dim=-1) * 0.0
    else:
        pv = pos_valid.to(device=z_f.device, dtype=torch.bool)
        has_any_pos = pv.any(dim=-1, keepdim=True)  # [BK, 1]
        safe_pos = torch.where(pv[..., None], pos_protos, torch.zeros_like(pos_protos))
        raw_pos = torch.bmm(z_f, safe_pos.transpose(1, 2)).clamp(-1.0, 1.0)  # [BK, L, M_pos]
        masked_pos = torch.where(pv.unsqueeze(1), raw_pos, raw_pos.new_full((), -2.0))
        max_pos = masked_pos.amax(dim=-1)
        s_pos = torch.where(has_any_pos, max_pos, torch.zeros_like(max_pos))

    if neg_protos is None or neg_valid is None or neg_protos.shape[1] == 0:
        s_neg = z_f.sum(dim=-1) * 0.0
    else:
        nv = neg_valid.to(device=z_f.device, dtype=torch.bool)
        has_any_neg = nv.any(dim=-1, keepdim=True)  # [BK, 1]
        safe_neg = torch.where(nv[..., None], neg_protos, torch.zeros_like(neg_protos))
        raw_neg = torch.bmm(z_f, safe_neg.transpose(1, 2)).clamp(-1.0, 1.0)  # [BK, L, M_neg]
        if neg_weights is not None:
            nw = torch.nan_to_num(neg_weights.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            nw = torch.where(nv, nw, torch.zeros_like(nw))
            raw_neg = raw_neg * nw.unsqueeze(1)
        masked_neg = torch.where(nv.unsqueeze(1), raw_neg, raw_neg.new_full((), -2.0))
        max_neg = masked_neg.amax(dim=-1)
        s_neg = torch.where(has_any_neg, max_neg, torch.zeros_like(max_neg))

    margin = (float(tau) * (s_pos - s_neg)).clamp(-8.0, 8.0)
    return s_pos, s_neg, margin


# =============================================================================
# Midpoint Parallel Residual Object-Bank (`A1a`: `prompt_parts` .. `A1d`: `pos_drm_presence`)
# =============================================================================


class RevisedTBank1MidBranch(nn.Module):
    """Parallel `L3 -> L4` Object-Bank residual branch (`0` change to `600`-ch `mid_out_norm`/`mid_proj_back`).

    Zero-Conv contract (Wave-29 P2 + Astra-6.3 T3 §4.12):
      - All internal projections (`encoder_proj`, `part_seed_queries`, `read_q/k/v_proj`, `read_fuse`,
        `writer_proj`, `admission_mlp`) are initialized with finite non-zero weights under isolated RNG.
      - ONLY the final residual projection `self.w_out` (`d_bank -> d_in`) is zero-initialized (`0.0`),
        with NO multiplicative zero `gamma` scalar (preventing the double-zero saddle point!).
      - At Step 0: `delta_x_bk == 0.0` bit-for-bit (`max_abs_diff == 0.0`).
      - At Step 1 backward: `self.w_out.weight.grad > 0` immediately on supervised frames.
      - At Step 2 backward: upstream bank encoder & writer gradients open cleanly (`> 0`).
    """

    def __init__(
        self,
        d_in: int,
        *,
        mode: str = "pos_drm_presence",
        d_bank: int = 128,
        num_heads: int = 4,
        num_parts: int = 4,
        recent_slots: int = 6,
        long_slots: int = 8,
        prov_neg_slots: int = 6,
        drm_slots: int = 8,
        part_ema_rate: float = 0.03,
        margin_tau: float = 4.0,
        prov_neg_weight: float | None = None,
        objbank_v11_gates: bool = False,
        zero_residual: bool = False,
        objbank_cosine_attn: bool = False,
        init_seed: int = 20261211,
    ) -> None:
        super().__init__()
        norm_mode = normalize_objbank_mode(mode)
        if norm_mode not in MID_OBJBANK_MODES:
            raise ValueError(f"RevisedTBank1MidBranch requires mode in {MID_OBJBANK_MODES}, got {mode!r}")

        self.d_in: int = int(d_in)
        self.mode: str = norm_mode
        self.d_bank: int = int(d_bank)
        self.num_heads: int = max(1, min(int(num_heads), int(d_bank)))
        if self.d_bank % self.num_heads != 0:
            self.num_heads = 1
        self.head_dim: int = self.d_bank // self.num_heads
        self.num_parts: int = int(num_parts)
        self.recent_slots: int = int(recent_slots)
        self.long_slots: int = int(long_slots)
        self.prov_neg_slots: int = int(prov_neg_slots)
        self.drm_slots: int = int(drm_slots)
        self.part_ema_rate: float = float(part_ema_rate)
        self.margin_tau: float = float(margin_tau)
        self.objbank_v11_gates: bool = bool(objbank_v11_gates)
        self.writer_aux_only: bool = norm_mode == "writer_aux_only"
        self.zero_residual: bool = bool(zero_residual or self.writer_aux_only)
        self.objbank_cosine_attn: bool = bool(objbank_cosine_attn)
        self.prov_neg_weight: float = (
            (0.0 if self.objbank_v11_gates else 0.15)
            if prov_neg_weight is None
            else float(prov_neg_weight)
        )

        self.enable_pos_bank: bool = (not self.zero_residual) and norm_mode in (
            "pos_bank",
            "pos_provisional_drm",
            "pos_drm_presence",
        )
        self.enable_drm_bank: bool = (not self.zero_residual) and norm_mode in (
            "pos_provisional_drm",
            "pos_drm_presence",
        )

        # Allocate parameters first (preserving outer CPU RNG), then initialize under isolated RNG if not on `meta`
        _outer_cpu_rng = torch.random.get_rng_state()
        self.encoder_proj = nn.Linear(self.d_in, self.d_bank, bias=False)
        self.part_seed_queries = nn.Parameter(torch.empty(self.num_parts, self.d_bank))
        self.part_assign_temp = nn.Parameter(torch.empty(()))

        if not self.writer_aux_only:
            self.role_prompt: nn.Parameter | None = nn.Parameter(torch.empty(1, 1, self.d_bank))
            self.role_part: nn.Parameter | None = nn.Parameter(torch.empty(1, 1, self.d_bank))
            self.role_pos: nn.Parameter | None = nn.Parameter(torch.empty(1, 1, self.d_bank))
            self.role_neg: nn.Parameter | None = nn.Parameter(torch.empty(1, 1, self.d_bank))

            self.read_q_proj: nn.Linear | None = nn.Linear(self.d_bank, self.d_bank, bias=False)
            self.read_k_proj: nn.Linear | None = nn.Linear(self.d_bank, self.d_bank, bias=False)
            self.read_v_proj: nn.Linear | None = nn.Linear(self.d_bank, self.d_bank, bias=False)
        else:
            self.register_parameter("role_prompt", None)
            self.register_parameter("role_part", None)
            self.register_parameter("role_pos", None)
            self.register_parameter("role_neg", None)
            self.read_q_proj = None
            self.read_k_proj = None
            self.read_v_proj = None

        # Writer & deployable admission scorer (also coupled into readout fuse so DDP & task grads reach it!)
        self.writer_proj = nn.Linear(self.d_in, self.d_bank, bias=False)
        self.admission_fc1 = nn.Linear(self.d_bank + 4, 32, bias=True)
        self.admission_fc2 = nn.Linear(32, 1, bias=True)

        if not self.writer_aux_only:
            # Fuse `[attn_out (D_b), z_enc (D_b), writer_tok (D_b), cues (8)]` -> `D_b`
            fuse_in_dim = self.d_bank * 3 + 8
            self.read_norm: nn.LayerNorm | None = nn.LayerNorm(fuse_in_dim)
            self.read_fuse: nn.Linear | None = nn.Linear(fuse_in_dim, self.d_bank, bias=True)

            # ONLY `w_out` is zero-initialized -> exact 0.0 Step-0 residual + immediate Step-1 `w_out` grad!
            self.w_out: nn.Linear | None = nn.Linear(self.d_bank, self.d_in, bias=False)

            if self.objbank_cosine_attn:
                self.read_attn_log_scale: nn.Parameter | None = nn.Parameter(torch.empty(self.num_heads))
            else:
                self.register_parameter("read_attn_log_scale", None)
        else:
            self.read_norm = None
            self.read_fuse = None
            self.register_parameter("read_attn_log_scale", None)
        torch.random.set_rng_state(_outer_cpu_rng)

        is_meta = bool(self.encoder_proj.weight.is_meta)
        with _isolated_init_rng(init_seed, is_meta=is_meta):
            if not is_meta:
                nn.init.normal_(self.encoder_proj.weight, std=0.02)
                if self.num_parts <= self.d_bank:
                    nn.init.orthogonal_(self.part_seed_queries)
                else:
                    nn.init.normal_(self.part_seed_queries, std=0.02)
                self.part_assign_temp.data.fill_(math.log(6.0))
                if not self.writer_aux_only:
                    assert self.role_prompt is not None and self.role_part is not None
                    assert self.role_pos is not None and self.role_neg is not None
                    assert self.read_q_proj is not None and self.read_k_proj is not None and self.read_v_proj is not None
                    nn.init.normal_(self.role_prompt, std=0.02)
                    nn.init.normal_(self.role_part, std=0.02)
                    nn.init.normal_(self.role_pos, std=0.02)
                    nn.init.normal_(self.role_neg, std=0.02)
                    nn.init.normal_(self.read_q_proj.weight, std=0.02)
                    nn.init.normal_(self.read_k_proj.weight, std=0.02)
                    nn.init.normal_(self.read_v_proj.weight, std=0.02)
                else:
                    # I-07: Advance isolated init RNG identically to A1b so writer/admission tensors match bit-for-bit.
                    _init_dev, _init_dt = self.encoder_proj.weight.device, self.encoder_proj.weight.dtype
                    for _shape in (
                        (1, 1, self.d_bank), (1, 1, self.d_bank), (1, 1, self.d_bank), (1, 1, self.d_bank),
                        (self.d_bank, self.d_bank), (self.d_bank, self.d_bank), (self.d_bank, self.d_bank),
                    ):
                        nn.init.normal_(torch.empty(_shape, device=_init_dev, dtype=_init_dt), std=0.02)
                nn.init.normal_(self.writer_proj.weight, std=0.02)
                nn.init.normal_(self.admission_fc1.weight, std=0.02)
                nn.init.zeros_(self.admission_fc1.bias)
                nn.init.normal_(self.admission_fc2.weight, std=0.02)
                nn.init.zeros_(self.admission_fc2.bias)
                if not self.writer_aux_only:
                    assert self.read_norm is not None and self.read_fuse is not None and self.w_out is not None
                    nn.init.ones_(self.read_norm.weight)
                    nn.init.zeros_(self.read_norm.bias)
                    nn.init.normal_(self.read_fuse.weight, std=0.02)
                    nn.init.zeros_(self.read_fuse.bias)
                    nn.init.zeros_(self.w_out.weight)
                    if self.read_attn_log_scale is not None:
                        self.read_attn_log_scale.data.fill_(math.log(8.0))

        tag_graft_module(self)

    def extract_prompt_and_soft_parts(
        self,
        z_t0: torch.Tensor,
        prompt_mask_s16: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract immutable prompt descriptor & `P` soft-assigned part descriptors (0 PCA sign flips!).

        Args:
          z_t0: `[BK, N, D_b]` unit-L2 token descriptors at `t=0` (FP32).
          prompt_mask_s16: `[BK, N]` soft prompt foreground weights in `[0, 1]` (FP32).

        Returns:
          `(prompt_proto [BK,1,D_b], prompt_valid [BK,1], part_protos [BK,P,D_b], part_valid [BK,P])`
        """
        BK, _N, D = z_t0.shape
        m0 = torch.nan_to_num(prompt_mask_s16.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        mass = m0.sum(dim=-1, keepdim=True)  # [BK, 1]
        p_valid = mass > 1e-3
        p_proto = torch.bmm(m0.unsqueeze(1), z_t0) / mass.clamp_min(1e-4).unsqueeze(-1)
        p_valid = p_valid & _valid_descriptor(p_proto)
        p_proto = torch.where(p_valid.unsqueeze(-1), _safe_l2_norm_fp32(p_proto), torch.zeros_like(p_proto))

        # Appearance-seeded soft part assignment: invariant to circular symmetry, flips, and translations!
        seeds = _safe_l2_norm_fp32(self.part_seed_queries)  # [P, D_b]
        kappa = self.part_assign_temp.float().clamp(-2.0, 3.5).exp()
        aff = kappa * torch.matmul(z_t0, seeds.transpose(0, 1))  # [BK, N, P]
        soft_assign = torch.softmax(aff, dim=-1)  # [BK, N, P]
        part_weights = m0.unsqueeze(-1) * soft_assign  # [BK, N, P]
        part_mass = part_weights.sum(dim=1)  # [BK, P]
        part_valid = p_valid.expand(BK, self.num_parts) & (part_mass > 1e-4)

        raw_parts = torch.bmm(part_weights.transpose(1, 2), z_t0) / part_mass.clamp_min(1e-4).unsqueeze(-1)
        part_valid = part_valid & _valid_descriptor(raw_parts)
        norm_parts = _safe_l2_norm_fp32(raw_parts)
        part_protos = torch.where(
            part_valid.unsqueeze(-1),
            norm_parts,
            torch.zeros((BK, self.num_parts, D), device=z_t0.device, dtype=torch.float32),
        )
        return p_proto, p_valid, part_protos, part_valid

    def _safe_sink_cross_attention(
        self,
        q_tok: torch.Tensor,
        bank_tokens: torch.Tensor,
        bank_roles: torch.Tensor,
        bank_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Multi-head cross-attention with a valid zero-key/zero-value dummy sink so empty banks stay 100% finite."""
        BK, L, D = q_tok.shape
        H = self.num_heads
        Hd = self.head_dim

        assert self.read_q_proj is not None and self.read_k_proj is not None and self.read_v_proj is not None
        q = self.read_q_proj(q_tok).reshape(BK, L, H, Hd).transpose(1, 2)  # [BK, H, L, Hd]
        if bank_tokens.shape[1] == 0:
            return torch.zeros((BK, L, D), device=q_tok.device, dtype=torch.float32)

        bv = bank_valid.to(device=q_tok.device, dtype=torch.bool)
        kv_in = torch.where(bv.unsqueeze(-1), bank_tokens + bank_roles, torch.zeros_like(bank_tokens))
        k = self.read_k_proj(kv_in).reshape(BK, -1, H, Hd).transpose(1, 2)  # [BK, H, M, Hd]
        v = self.read_v_proj(kv_in).reshape(BK, -1, H, Hd).transpose(1, 2)  # [BK, H, M, Hd]

        with torch.autocast(device_type=q_tok.device.type, enabled=False):
            q, k, v = q.float(), k.float(), v.float()
            if self.objbank_cosine_attn:
                assert self.read_attn_log_scale is not None
                q = _safe_l2_norm_fp32(q)
                k = _safe_l2_norm_fp32(k)
            # Append 1 guaranteed-valid zero sink slot: prevents all-`-inf` softmax NaNs when 100% of slots are empty!
            sink_k = torch.zeros((BK, H, 1, Hd), device=q_tok.device, dtype=torch.float32)
            sink_v = torch.zeros((BK, H, 1, Hd), device=q_tok.device, dtype=torch.float32)
            k_cat = torch.cat([k, sink_k], dim=2)  # [BK, H, M+1, Hd]
            v_cat = torch.cat([v, sink_v], dim=2)  # [BK, H, M+1, Hd]

            sink_valid = torch.ones((BK, 1), device=q_tok.device, dtype=torch.bool)
            valid_cat = torch.cat([bv, sink_valid], dim=1)  # [BK, M+1]

            if self.objbank_cosine_attn:
                assert self.read_attn_log_scale is not None
                scale: Any = self.read_attn_log_scale.float().clamp(-2.0, 4.0).exp().view(1, H, 1, 1)
            else:
                scale = 1.0 / math.sqrt(float(Hd))
            scores = torch.matmul(q, k_cat.transpose(-2, -1)) * scale  # [BK, H, L, M+1]
            scores = torch.where(valid_cat[:, None, None, :], scores, scores.new_full((), -1e4))
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, v_cat)  # [BK, H, L, Hd]
            out_flat = out.transpose(1, 2).contiguous().reshape(BK, L, D)

            has_any_real = bv.any(dim=-1)[:, None, None]
            return torch.where(has_any_real, out_flat, torch.zeros_like(out_flat))

    def forward(
        self,
        x_norm_bk: torch.Tensor,
        pm_bk: torch.Tensor,
        *,
        p_mid: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
        log_g: torch.Tensor | None = None,
        bank_state: ObjectBankState | None = None,
        valid_objects: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run parallel midpoint Object-Bank read & emit zero-init `delta_x_bk` + live writer/aux tensors."""
        BK, T, Hp, Wp, D_in = x_norm_bk.shape
        N = Hp * Wp
        L = T * N
        out_dtype = x_norm_bk.dtype

        x_f = _projection_input(x_norm_bk)
        enc = self.encoder_proj(x_f)
        writer = self.writer_proj(x_f)
        with torch.autocast(device_type=x_f.device.type, enabled=False):
            z_enc = _safe_l2_norm_fp32(enc)
            z_flat = z_enc.reshape(BK, L, self.d_bank)
            w_tok = _safe_l2_norm_fp32(writer)

            m0_s16 = _downsample_mask_area(pm_bk, (Hp, Wp)).reshape(BK, N)
            live_p_proto, live_p_valid, live_part_protos, live_part_valid = self.extract_prompt_and_soft_parts(
                z_enc[:, 0].reshape(BK, N, self.d_bank), m0_s16
            )

            # Window positions are queries only. Keys/values come from ONE pre-window
            # snapshot, with live slot zero substituted only for rows lacking an anchor.
            # Neither the RGB history nor the new suffix is appended to those keys.
            # Only frontier predictions are emitted, then the writer advances the bank.
            # In `writer_aux_only` / `zero_residual` mode, cross-window bank state is disabled.
            if (not self.zero_residual) and bank_state is not None and bank_state.initialized:
                prompt_proto = bank_state.prompt_proto.detach().to(device=x_f.device, dtype=torch.float32)
                prompt_valid = bank_state.prompt_valid.detach().to(device=x_f.device, dtype=torch.bool)
                imm_parts = bank_state.immutable_part_protos.detach().to(device=x_f.device, dtype=torch.float32)
                slow_parts = bank_state.slow_part_protos.detach().to(device=x_f.device, dtype=torch.float32)
                part_valid = bank_state.part_valid.detach().to(device=x_f.device, dtype=torch.bool)
                use_saved = prompt_valid.unsqueeze(-1)
                prompt_proto = torch.where(use_saved, prompt_proto, live_p_proto)
                imm_parts = torch.where(use_saved, imm_parts, live_part_protos)
                slow_parts = torch.where(use_saved, slow_parts, live_part_protos)
                part_valid = torch.where(prompt_valid, part_valid, live_part_valid)
                prompt_valid = prompt_valid | live_p_valid
                occ_streak = bank_state.occ_streak.detach().to(device=x_f.device, dtype=torch.int32)
            else:
                prompt_proto = live_p_proto
                prompt_valid = live_p_valid
                imm_parts = live_part_protos
                slow_parts = live_part_protos
                part_valid = live_part_valid
                occ_streak = torch.zeros((BK,), device=x_f.device, dtype=torch.int32)

            pos_list = [prompt_proto, slow_parts]
            pos_val_list = [prompt_valid, part_valid]
            role_list: list[torch.Tensor] = []
            if not self.zero_residual:
                assert self.role_prompt is not None and self.role_part is not None
                role_list = [
                    self.role_prompt.float().expand(BK, 1, self.d_bank),
                    self.role_part.float().expand(BK, self.num_parts, self.d_bank),
                ]

            if self.enable_pos_bank and bank_state is not None and bank_state.initialized:
                assert self.role_pos is not None
                rec_p = bank_state.recent_protos.detach().to(device=x_f.device, dtype=torch.float32)
                rec_v = bank_state.recent_valid.detach().to(device=x_f.device, dtype=torch.bool)
                lng_p = bank_state.long_protos.detach().to(device=x_f.device, dtype=torch.float32)
                lng_v = bank_state.long_valid.detach().to(device=x_f.device, dtype=torch.bool)
                pos_list.extend([rec_p, lng_p])
                pos_val_list.extend([rec_v, lng_v])
                role_list.extend(
                    [
                        self.role_pos.float().expand(BK, rec_p.shape[1], self.d_bank),
                        self.role_pos.float().expand(BK, lng_p.shape[1], self.d_bank),
                    ]
                )

            pos_protos_all = torch.cat(pos_list, dim=1)  # [BK, M_pos, D_b]
            pos_valid_all = torch.cat(pos_val_list, dim=1)  # [BK, M_pos]

            neg_protos_all: torch.Tensor | None = None
            neg_valid_all: torch.Tensor | None = None
            neg_weights_all: torch.Tensor | None = None
            if self.enable_drm_bank and bank_state is not None and bank_state.initialized:
                prov_n = bank_state.prov_neg_protos.detach().to(device=x_f.device, dtype=torch.float32)
                prov_v = bank_state.prov_neg_valid.detach().to(device=x_f.device, dtype=torch.bool)
                drm_n = bank_state.drm_protos.detach().to(device=x_f.device, dtype=torch.float32)
                drm_v = bank_state.drm_valid.detach().to(device=x_f.device, dtype=torch.bool)
                drm_s = torch.nan_to_num(
                    bank_state.drm_strength.detach().to(device=x_f.device, dtype=torch.float32),
                    nan=0.0, posinf=1.0, neginf=0.0,
                ).clamp(0.0, 1.0)

                # When `prov_neg_weight <= 0.0`, mask provisional negatives completely out of both
                # spherical margin and cross-attention so unconfirmed slots cannot dilute attention.
                prov_v_eff = prov_v if self.prov_neg_weight > 0.0 else torch.zeros_like(prov_v)
                neg_protos_all = torch.cat([prov_n, drm_n], dim=1)
                neg_valid_all = torch.cat([prov_v_eff, drm_v], dim=1)
                prov_w = torch.full((BK, prov_n.shape[1]), max(0.0, self.prov_neg_weight), device=x_f.device, dtype=torch.float32)
                neg_weights_all = torch.cat([prov_w, drm_s], dim=1)

            s_pos_flat, s_neg_flat, margin_flat = _unit_margin(
                z_flat,
                pos_protos_all,
                pos_valid_all,
                neg_protos_all,
                neg_valid_all,
                neg_weights_all,
                tau=self.margin_tau,
            )
            s_pos_map = s_pos_flat.reshape(BK, T, Hp, Wp)
            s_neg_map = s_neg_flat.reshape(BK, T, Hp, Wp)
            margin_map = margin_flat.reshape(BK, T, Hp, Wp)

            bank_tokens: torch.Tensor | None = None
            bank_valid: torch.Tensor | None = None
            bank_roles: torch.Tensor | None = None
            if not self.zero_residual:
                safe_pos_tok = torch.where(pos_valid_all[..., None], pos_protos_all, torch.zeros_like(pos_protos_all))
                if neg_protos_all is not None and neg_valid_all is not None:
                    assert neg_weights_all is not None and self.role_neg is not None
                    safe_neg_tok = torch.where(neg_valid_all[..., None], neg_protos_all, torch.zeros_like(neg_protos_all))
                    safe_neg_w = torch.where(
                        neg_valid_all,
                        torch.nan_to_num(neg_weights_all, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0),
                        torch.zeros_like(neg_weights_all),
                    )
                    bank_tokens = torch.cat([safe_pos_tok, safe_neg_tok * safe_neg_w.unsqueeze(-1)], dim=1)
                    bank_valid = torch.cat([pos_valid_all, neg_valid_all], dim=1)
                    bank_roles = torch.cat(
                        [*role_list, self.role_neg.float() * safe_neg_w.unsqueeze(-1)],
                        dim=1,
                    )
                else:
                    bank_tokens = safe_pos_tok
                    bank_valid = pos_valid_all
                    bank_roles = torch.cat(role_list, dim=1)

        if not self.zero_residual:
            assert bank_tokens is not None and bank_roles is not None and bank_valid is not None
            attn_flat = self._safe_sink_cross_attention(z_flat, bank_tokens, bank_roles, bank_valid)
        else:
            attn_flat = None
        with torch.autocast(device_type=x_f.device.type, enabled=False):
            # Corrected re-entry trigger math (Astra-6.3 T3 §4.5.F: exact 0.0 when occ_streak == 0 or s_pos <= 0!)
            k_top = min(8, N)
            topk_margin = torch.topk(margin_map.reshape(BK, T, N), k=k_top, dim=-1).values.mean(dim=-1)  # [BK, T]
            topk_spos = torch.topk(s_pos_map.reshape(BK, T, N), k=k_top, dim=-1).values.mean(dim=-1)  # [BK, T]
            has_absence = (occ_streak > 0).float().unsqueeze(1)  # [BK, 1]
            age_gate = has_absence * torch.sigmoid(3.0 * (occ_streak.float().clamp(0.0, 8.0) / 3.0 - 1.0)).unsqueeze(1)
            pos_evidence_gate = (topk_spos > 0.15).float() * torch.sigmoid(topk_margin - 0.75)
            r_trig = (age_gate * pos_evidence_gate).clamp(0.0, 1.0)  # [BK, T]

            if log_g is not None:
                lg_clean = torch.nan_to_num(log_g.detach().float(), nan=0.0, posinf=0.0, neginf=-12.0).clamp(-12.0, 0.0)
                motion_relief_map = (-lg_clean) * r_trig[:, :, None, None]
            else:
                motion_relief_map = torch.zeros_like(margin_map)

            if p_mid is not None:
                p_m_f = torch.nan_to_num(p_mid.detach().float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            else:
                p_m_f = torch.zeros_like(margin_map)
            if conf is not None:
                conf_f = torch.nan_to_num(conf.detach().float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            else:
                conf_f = torch.ones((BK, T), device=x_f.device, dtype=torch.float32)

            # Frame-level deployable writer admission head (consumes ONLY deployable cues, NEVER `gt_vis`!)
            w_pool_mass = p_m_f.reshape(BK, T, N).sum(dim=-1, keepdim=True).clamp_min(1e-4)
            w_fg_frame = torch.bmm(
                p_m_f.reshape(BK * T, 1, N),
                w_tok.reshape(BK * T, N, self.d_bank),
            ).reshape(BK, T, self.d_bank) / w_pool_mass
            w_fg_frame = _safe_l2_norm_fp32(w_fg_frame)

            admit_cues = torch.stack(
                [
                    topk_spos,
                    topk_margin / max(1.0, self.margin_tau),
                    conf_f,
                    p_m_f.reshape(BK, T, N).mean(dim=-1),
                ],
                dim=-1,
            )  # [BK, T, 4]
            admit_in = torch.cat([w_fg_frame, admit_cues], dim=-1)
            admit_logit = self.admission_fc2(F.gelu(self.admission_fc1(admit_in))).squeeze(-1)  # [BK, T]
            admit_prob = torch.sigmoid(admit_logit)

            if self.zero_residual:
                h_bank = torch.zeros((BK, T, Hp, Wp, self.d_bank), device=x_norm_bk.device, dtype=torch.float32)
            else:
                assert attn_flat is not None and self.read_norm is not None and self.read_fuse is not None
                attn_map = attn_flat.reshape(BK, T, Hp, Wp, self.d_bank)
                cues_8 = torch.stack(
                    [
                        s_pos_map,
                        s_neg_map,
                        margin_map / max(1.0, self.margin_tau),
                        p_m_f,
                        4.0 * p_m_f * (1.0 - p_m_f),
                        r_trig[:, :, None, None].expand(BK, T, Hp, Wp),
                        motion_relief_map / 12.0,
                        admit_prob[:, :, None, None].expand(BK, T, Hp, Wp),
                    ],
                    dim=-1,
                )  # [BK, T, Hp, Wp, 8]

                fuse_in = torch.cat([attn_map, z_enc, w_tok, cues_8], dim=-1)
                h_bank = F.gelu(self.read_fuse(self.read_norm(fuse_in)))  # [BK, T, Hp, Wp, D_b]

                if valid_objects is not None and valid_objects.numel() == BK:
                    v_mask = valid_objects.reshape(BK, 1, 1, 1, 1).to(device=h_bank.device, dtype=torch.bool)
                    h_bank = torch.where(v_mask, h_bank, torch.zeros_like(h_bank))

        if self.zero_residual:
            delta_x_bk = torch.zeros_like(x_norm_bk)
        else:
            w_out_mod = getattr(self, "w_out", None)
            assert w_out_mod is not None
            delta_x_bk = w_out_mod(h_bank).to(dtype=out_dtype)
        return {
            "delta_x_bk": delta_x_bk,
            "hidden_bank": h_bank,
            "z_enc": z_enc,
            "writer_tok": w_tok,
            "writer_fg_frame": w_fg_frame,
            "admit_logit": admit_logit,
            "admit_prob": admit_prob,
            "s_pos_map": s_pos_map,
            "s_neg_map": s_neg_map,
            "reid_margin_map": margin_map,
            "r_trig": r_trig,
            "live_prompt_proto": live_p_proto,
            "live_prompt_valid": live_p_valid,
            "live_part_protos": live_part_protos,
            "live_part_valid": live_part_valid,
            "active_prompt_proto": prompt_proto,
            "active_prompt_valid": prompt_valid,
            "active_imm_parts": imm_parts,
            "active_slow_parts": slow_parts,
            "active_part_valid": part_valid,
        }


# =============================================================================
# Decoder Object-Bank Heads (`A1d` Decoupled Presence + `A2` Decoder `CompIC2`)
# =============================================================================


class DecoupledPresenceHead(nn.Module):
    """`A1d` (`pos_drm_presence`) independently supervised presence residual head.

    Resolves Astra-6.3 T3 §4.5.G:
      - NEVER multiplies `p_pres * sigmoid(mask_logits)` (preserving exact `mask_logits` at Step 0!).
      - Adds zero-initialized `pres_occ_out(h_pres)` (`weight=0, bias=0`) to `occ_logits` (preserving
        bit-exact `occ_logits` at Step 0 while opening `pres_occ_out` gradient on Step 1!).
      - Emits separate `aux_presence_logit = pres_aux_head(h_pres)` supervised independently on all
        valid non-void frames so `h_pres` receives calibrated global existence gradient from Step 1.
    """

    def __init__(
        self,
        d_model: int,
        *,
        hidden_dim: int = 128,
        init_seed: int = 20261212,
        zero_residual: bool = False,
    ) -> None:
        super().__init__()
        self.d_model: int = int(d_model)
        self.hidden_dim: int = int(hidden_dim)
        self.zero_residual: bool = bool(zero_residual)

        self.tap_proj = nn.Linear(self.d_model, self.hidden_dim, bias=False)
        # Global avg + global max + ReID-top-k pooled `L7` (`3 * hidden`) + 6 ReID summary stats
        in_dim = self.hidden_dim * 3 + 6
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, self.hidden_dim, bias=True)
        self.pres_occ_out = nn.Linear(self.hidden_dim, 1, bias=True)
        self.pres_aux_head = nn.Linear(self.hidden_dim, 1, bias=True)

        is_meta = bool(self.pres_occ_out.weight.is_meta)
        with _isolated_init_rng(init_seed, is_meta=is_meta):
            if not is_meta:
                nn.init.normal_(self.tap_proj.weight, std=0.02)
                nn.init.ones_(self.norm.weight)
                nn.init.zeros_(self.norm.bias)
                nn.init.normal_(self.fc1.weight, std=0.02)
                nn.init.zeros_(self.fc1.bias)
                # Zero-init ONLY `pres_occ_out` -> exact 0.0 delta on `occ_logits` at Step 0!
                nn.init.zeros_(self.pres_occ_out.weight)
                nn.init.zeros_(self.pres_occ_out.bias)
                nn.init.normal_(self.pres_aux_head.weight, std=0.02)
                nn.init.zeros_(self.pres_aux_head.bias)

        tag_graft_module(self)

    def forward(
        self,
        *,
        taps: Sequence[torch.Tensor],
        f8: torch.Tensor,
        f4: torch.Tensor,
        logits_full: torch.Tensor,
        occ_logits: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        B: int,
        K: int,
        T: int,
        out_hw: tuple[int, int],
        objbank_mid_out: Mapping[str, Any] | None = None,
        bank_state: ObjectBankState | None = None,
        valid_objects: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        del f8, f4, prompt_mask, out_hw, bank_state
        BK = B * K
        last_tap = taps[-1]  # [B, T, Hp, Wp, d_model]
        Hp, Wp = int(last_tap.shape[2]), int(last_tap.shape[3])
        N = Hp * Wp

        with torch.autocast(device_type=last_tap.device.type, enabled=False):
            tap_f = torch.nan_to_num(last_tap.float(), nan=0.0, posinf=0.0, neginf=0.0)
            proj = self.tap_proj(tap_f).reshape(B, 1, T, N, self.hidden_dim)
            if K > 1:
                proj_bk = proj.expand(B, K, T, N, self.hidden_dim).reshape(BK, T, N, self.hidden_dim)
            else:
                proj_bk = proj.reshape(BK, T, N, self.hidden_dim)

            g_avg = proj_bk.mean(dim=2)
            g_max = proj_bk.amax(dim=2)

            if objbank_mid_out is not None and "reid_margin_map" in objbank_mid_out:
                m_map = objbank_mid_out["reid_margin_map"].float().reshape(BK, T, N)
                s_pos = objbank_mid_out["s_pos_map"].float().reshape(BK, T, N)
                s_neg = objbank_mid_out["s_neg_map"].float().reshape(BK, T, N)
                r_trig = objbank_mid_out["r_trig"].float().reshape(BK, T, 1)
                admit_p = objbank_mid_out["admit_prob"].float().reshape(BK, T, 1)

                w_reid = torch.softmax(m_map, dim=-1)
                g_reid = torch.bmm(
                    w_reid.reshape(BK * T, 1, N), proj_bk.reshape(BK * T, N, self.hidden_dim)
                ).reshape(BK, T, self.hidden_dim)

                k_top = min(8, N)
                m_top = torch.topk(m_map, k=k_top, dim=-1).values.mean(dim=-1, keepdim=True)
                sp_top = torch.topk(s_pos, k=k_top, dim=-1).values.mean(dim=-1, keepdim=True)
                sn_top = torch.topk(s_neg, k=k_top, dim=-1).values.mean(dim=-1, keepdim=True)
                occ_det = torch.nan_to_num(occ_logits.detach().float().reshape(BK, T, 1), nan=0.0).clamp(-20.0, 20.0)
                stats_6 = torch.cat([m_top, sp_top, sn_top, r_trig, admit_p, occ_det], dim=-1)
            else:
                g_reid = g_avg
                occ_det = torch.nan_to_num(occ_logits.detach().float().reshape(BK, T, 1), nan=0.0).clamp(-20.0, 20.0)
                zeros_5 = torch.zeros((BK, T, 5), device=last_tap.device, dtype=torch.float32)
                stats_6 = torch.cat([zeros_5, occ_det], dim=-1)

            h_in = torch.cat([g_avg, g_max, g_reid, stats_6], dim=-1)
            h_pres = F.gelu(self.fc1(self.norm(h_in)))  # [BK, T, hidden_dim]
            if valid_objects is not None and valid_objects.numel() == BK:
                vm = valid_objects.reshape(BK, 1, 1).to(device=h_pres.device, dtype=torch.bool)
                h_pres = torch.where(vm, h_pres, torch.zeros_like(h_pres))

            if self.zero_residual:
                delta_occ = torch.zeros((BK, T, 1), device=last_tap.device, dtype=torch.float32)
            else:
                delta_occ = self.pres_occ_out(h_pres)  # [BK, T, 1] == 0.0 at Step 0!
            aux_pres_logit = self.pres_aux_head(h_pres)  # [BK, T, 1]

        new_occ_logits = (
            occ_logits
            if self.zero_residual
            else occ_logits + delta_occ.reshape_as(occ_logits).to(dtype=occ_logits.dtype)
        )
        return {
            "logits_full": logits_full,
            "occ_logits": new_occ_logits,
            "delta_occ_pres": delta_occ,
            "aux_presence_logit": aux_pres_logit,
            "presence_hidden": h_pres,
        }


class DecoderCompIC2Branch(nn.Module):
    """`A2` (`decoder_compic2`) lightweight decoder-only anchor verification + competitor margin residual.

    Resolves Astra-6.3 T3 §4.6:
      - Mounted 100% downstream of `L0..L7 GMoE` (`0` router perturbation!).
      - Does NOT transplant non-causal/flow-inverted `S8RecMemBlock`.
      - Adds zero-init `w_mask_out` (`weight=0, bias=0`) to `logits_full` and zero-init `w_occ_out`
        (`weight=0, bias=0`) to `occ_logits` -> exact `0.0` Step-0 diff vs donor!
    """

    def __init__(
        self,
        d4: int,
        dec_dim: int,
        *,
        comp_dim: int = 48,
        hidden_dim: int = 48,
        comp_slots: int = 4,
        init_seed: int = 20261213,
        zero_residual: bool = False,
    ) -> None:
        super().__init__()
        self.d4: int = int(d4)
        self.dec_dim: int = int(dec_dim)
        self.comp_dim: int = int(comp_dim)
        self.hidden_dim: int = int(hidden_dim)
        self.comp_slots: int = int(comp_slots)
        self.zero_residual: bool = bool(zero_residual)

        self.s4_proj = nn.Conv2d(self.d4, self.comp_dim, kernel_size=1, bias=False)
        self.s8_proj = nn.Conv2d(self.dec_dim, self.comp_dim, kernel_size=1, bias=False)
        self.writer_s4_proj = nn.Conv2d(self.d4, self.comp_dim, kernel_size=1, bias=False)
        self.admission_fc = nn.Linear(self.comp_dim + 3, 1, bias=True)

        # Input to refine block: `comp_dim` + 7 verification/competitor/uncertainty channels
        in_ch = self.comp_dim + 7
        g_h = _gn_groups(self.hidden_dim, max_groups=8)
        self.conv1 = nn.Conv2d(in_ch, self.hidden_dim, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g_h, self.hidden_dim)
        self.conv2 = nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g_h, self.hidden_dim)

        # Zero-init output heads -> exact `0.0` Step-0 residual on both `mask_logits` and `occ_logits`!
        self.w_mask_out = nn.Conv2d(self.hidden_dim, 1, kernel_size=1, bias=True)
        self.w_occ_out = nn.Linear(self.hidden_dim * 2, 1, bias=True)

        is_meta = bool(self.w_mask_out.weight.is_meta)
        with _isolated_init_rng(init_seed, is_meta=is_meta):
            if not is_meta:
                nn.init.normal_(self.s4_proj.weight, std=0.02)
                nn.init.normal_(self.s8_proj.weight, std=0.02)
                nn.init.normal_(self.writer_s4_proj.weight, std=0.02)
                nn.init.normal_(self.admission_fc.weight, std=0.02)
                nn.init.zeros_(self.admission_fc.bias)
                nn.init.normal_(self.conv1.weight, std=0.02)
                nn.init.ones_(self.gn1.weight)
                nn.init.zeros_(self.gn1.bias)
                nn.init.normal_(self.conv2.weight, std=0.02)
                nn.init.ones_(self.gn2.weight)
                nn.init.zeros_(self.gn2.bias)
                nn.init.zeros_(self.w_mask_out.weight)
                nn.init.zeros_(self.w_mask_out.bias)
                nn.init.zeros_(self.w_occ_out.weight)
                nn.init.zeros_(self.w_occ_out.bias)

        tag_graft_module(self)

    def forward(
        self,
        *,
        taps: Sequence[torch.Tensor],
        f8: torch.Tensor,
        f4: torch.Tensor,
        logits_full: torch.Tensor,
        occ_logits: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        B: int,
        K: int,
        T: int,
        out_hw: tuple[int, int],
        objbank_mid_out: Mapping[str, Any] | None = None,
        bank_state: ObjectBankState | None = None,
        valid_objects: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        del taps, objbank_mid_out
        # In `zero_residual` / `writer_aux_only` mode, ignore all incoming cross-window bank state
        # so auxiliary supervision depends strictly on the current window (`Spin-6 P1-8`).
        if self.zero_residual:
            bank_state = None
        BK = B * K
        H4, W4 = int(f4.shape[-2]), int(f4.shape[-1])
        N4 = H4 * W4

        f4_in = _projection_input(f4)
        s8 = self.s8_proj(_projection_input(f8))
        s4 = self.s4_proj(f4_in)
        writer = self.writer_s4_proj(f4_in)
        with torch.autocast(device_type=f4.device.type, enabled=False):
            f8_up = F.interpolate(s8.float(), size=(H4, W4), mode="bilinear", align_corners=False)
            emb_s4 = s4.float() + 0.5 * f8_up
            emb_norm = _safe_l2_norm_fp32(emb_s4.permute(0, 2, 3, 1)).reshape(BK, T, N4, self.comp_dim)

            w_emb_s4 = _safe_l2_norm_fp32(writer.permute(0, 2, 3, 1)).reshape(
                BK, T, N4, self.comp_dim
            )

            if prompt_mask is not None:
                m0_s4 = _downsample_mask_area(prompt_mask, (H4, W4)).reshape(BK, N4)
                # Dilated boundary ring around `t=0` prompt mask -> hard local lookalike/background anchor!
                m0_2d = m0_s4.reshape(BK, 1, H4, W4)
                dil = F.max_pool2d(m0_2d, kernel_size=5, stride=1, padding=2)
                ring_s4 = (dil - m0_2d).clamp(0.0, 1.0).reshape(BK, N4)
            else:
                m0_s4 = torch.zeros((BK, N4), device=f4.device, dtype=torch.float32)
                ring_s4 = torch.zeros((BK, N4), device=f4.device, dtype=torch.float32)

            fg_mass = m0_s4.sum(dim=-1, keepdim=True)
            fg_valid = fg_mass > 1e-3
            live_fg_proto = torch.bmm(m0_s4.unsqueeze(1), emb_norm[:, 0]) / fg_mass.clamp_min(1e-4).unsqueeze(-1)
            fg_valid = fg_valid & _valid_descriptor(live_fg_proto)
            live_fg_proto = torch.where(
                fg_valid.unsqueeze(-1), _safe_l2_norm_fp32(live_fg_proto), torch.zeros_like(live_fg_proto)
            )

            ring_mass = ring_s4.sum(dim=-1, keepdim=True)
            ring_valid = ring_mass > 1e-3
            live_ring_proto = torch.bmm(ring_s4.unsqueeze(1), emb_norm[:, 0]) / ring_mass.clamp_min(1e-4).unsqueeze(-1)
            ring_valid = ring_valid & _valid_descriptor(live_ring_proto)
            live_ring_proto = torch.where(
                ring_valid.unsqueeze(-1), _safe_l2_norm_fp32(live_ring_proto), torch.zeros_like(live_ring_proto)
            )

            if (
                bank_state is not None
                and bank_state.initialized
                and bank_state.dec_fg_proto is not None
                and bank_state.dec_fg_valid is not None
            ):
                anc_proto = bank_state.dec_fg_proto.detach().to(device=f4.device, dtype=torch.float32)
                anc_valid = bank_state.dec_fg_valid.detach().to(device=f4.device, dtype=torch.bool)
                anc_proto = torch.where(anc_valid.unsqueeze(-1), anc_proto, live_fg_proto)
                anc_valid = anc_valid | fg_valid
            else:
                anc_proto = live_fg_proto
                anc_valid = fg_valid

            comp_protos_list = [live_ring_proto]
            comp_valid_list = [ring_valid]
            comp_weights = [torch.ones_like(ring_mass)]
            if (
                bank_state is not None
                and bank_state.initialized
                and bank_state.dec_comp_protos is not None
                and bank_state.dec_comp_valid is not None
            ):
                comp_weights.append(
                    bank_state.dec_comp_strength.detach().to(f4.device)
                    if bank_state.dec_comp_strength is not None else torch.ones_like(bank_state.dec_comp_valid)
                )
                comp_protos_list.append(
                    bank_state.dec_comp_protos.detach().to(device=f4.device, dtype=torch.float32)
                )
                comp_valid_list.append(
                    bank_state.dec_comp_valid.detach().to(device=f4.device, dtype=torch.bool)
                )
            comp_protos = torch.cat(comp_protos_list, dim=1)
            comp_valid = torch.cat(comp_valid_list, dim=1)

            s_pos_flat, s_comp_flat, margin_flat = _unit_margin(
                emb_norm.reshape(BK, T * N4, self.comp_dim),
                anc_proto,
                anc_valid,
                comp_protos,
                comp_valid,
                torch.cat(comp_weights, dim=1),
                tau=4.0,
            )
            s_pos_4d = s_pos_flat.reshape(BK * T, 1, H4, W4)
            s_comp_4d = s_comp_flat.reshape(BK * T, 1, H4, W4)
            margin_4d = margin_flat.reshape(BK * T, 1, H4, W4) / 4.0

            logits_s4 = F.interpolate(
                torch.nan_to_num(logits_full.detach().float(), nan=0.0).clamp(-20.0, 20.0),
                size=(H4, W4),
                mode="area",
            )
            p_self = torch.sigmoid(logits_s4)  # [BK*T, 1, H4, W4]
            unc_s4 = 4.0 * p_self * (1.0 - p_self)

            # Leave-one-out competitor probability when K > 1, or background lookalike collision peak when K == 1
            if K > 1:
                p_bkt = p_self.reshape(B, K, T, H4, W4)
                if valid_objects is not None and valid_objects.numel() == BK:
                    act = valid_objects.reshape(B, K, 1, 1, 1).to(device=f4.device, dtype=torch.bool)
                    masked_p = torch.where(act, p_bkt, torch.full_like(p_bkt, -1.0))
                else:
                    masked_p = p_bkt
                top2_v, top2_i = torch.topk(masked_p, k=2, dim=1)
                k_arange = torch.arange(K, device=f4.device, dtype=top2_i.dtype).reshape(1, K, 1, 1, 1)
                p_other = torch.where(top2_i[:, 0:1] == k_arange, top2_v[:, 1:2], top2_v[:, 0:1]).clamp_min(0.0)
                p_other_4d = p_other.reshape(BK * T, 1, H4, W4)
            else:
                p_other_4d = ((1.0 - p_self) * torch.sigmoid(4.0 * (s_pos_4d - 0.35))).clamp(0.0, 1.0)

            reentry_wakeup = ((1.0 - p_self) * torch.relu(margin_4d)).clamp(0.0, 2.0)

            # Writer foreground summary & deployable admission logit (coupled into refine input!)
            p_mass = p_self.reshape(BK, T, N4).sum(dim=-1, keepdim=True).clamp_min(1e-4)
            w_fg_frame = torch.bmm(
                p_self.reshape(BK * T, 1, N4),
                w_emb_s4.reshape(BK * T, N4, self.comp_dim),
            ).reshape(BK, T, self.comp_dim) / p_mass
            w_fg_frame = _safe_l2_norm_fp32(w_fg_frame)
            occ_prob_det = torch.sigmoid(
                torch.nan_to_num(occ_logits.detach().float().reshape(BK, T, 1), nan=0.0).clamp(-20.0, 20.0)
            )
            admit_in = torch.cat(
                [
                    w_fg_frame,
                    s_pos_flat.reshape(BK, T, N4).amax(dim=-1, keepdim=True),
                    margin_flat.reshape(BK, T, N4).amax(dim=-1, keepdim=True) / 4.0,
                    occ_prob_det,
                ],
                dim=-1,
            )
            admit_logit = self.admission_fc(admit_in).squeeze(-1)  # [BK, T]
            admit_map = torch.sigmoid(admit_logit).reshape(BK * T, 1, 1, 1).expand(BK * T, 1, H4, W4)

            refine_in = torch.cat(
                [
                    emb_s4 + 0.25 * w_emb_s4.reshape(BK * T, H4, W4, self.comp_dim).permute(0, 3, 1, 2),
                    s_pos_4d,
                    s_comp_4d,
                    margin_4d,
                    p_other_4d,
                    unc_s4,
                    reentry_wakeup,
                    admit_map,
                ],
                dim=1,
            )  # [BK*T, comp_dim + 7, H4, W4]
            h1 = F.gelu(self.gn1(self.conv1(refine_in)))
            h_comp = F.gelu(self.gn2(self.conv2(h1)))  # [BK*T, hidden_dim, H4, W4]

            if valid_objects is not None and valid_objects.numel() == BK:
                vm4 = valid_objects.reshape(BK, 1, 1, 1, 1).expand(BK, T, 1, 1, 1).reshape(BK * T, 1, 1, 1)
                h_comp = torch.where(vm4.to(device=h_comp.device, dtype=torch.bool), h_comp, torch.zeros_like(h_comp))

            if self.zero_residual:
                delta_mask_full = None
                delta_occ = None
            else:
                delta_mask_s4 = self.w_mask_out(h_comp)  # [BK*T, 1, H4, W4] == 0.0 at Step 0!
                delta_mask_full = F.interpolate(delta_mask_s4, size=out_hw, mode="bilinear", align_corners=False)

                h_pool = torch.cat([h_comp.mean(dim=(-2, -1)), h_comp.amax(dim=(-2, -1))], dim=-1)
                delta_occ = self.w_occ_out(h_pool).reshape(BK, T, 1)  # == 0.0 at Step 0!

        if self.zero_residual:
            new_logits_full = logits_full
            new_occ_logits = occ_logits
        else:
            assert delta_mask_full is not None and delta_occ is not None
            new_logits_full = logits_full + delta_mask_full.to(dtype=logits_full.dtype)
            new_occ_logits = occ_logits + delta_occ.reshape_as(occ_logits).to(dtype=occ_logits.dtype)
        return {
            "logits_full": new_logits_full,
            "occ_logits": new_occ_logits,
            "comp_hidden": h_comp,
            "writer_tok": w_emb_s4.reshape(BK, T, H4, W4, self.comp_dim),
            "writer_fg_frame": w_fg_frame,
            "admit_logit": admit_logit,
            "admit_prob": torch.sigmoid(admit_logit),
            "s_pos_map": s_pos_4d.reshape(BK, T, H4, W4),
            "s_neg_map": s_comp_4d.reshape(BK, T, H4, W4),
            "reid_margin_map": (margin_4d * 4.0).reshape(BK, T, H4, W4),
            "live_prompt_proto": live_fg_proto,
            "live_prompt_valid": fg_valid,
            "live_part_protos": live_fg_proto,
            "live_part_valid": fg_valid,
        }


# =============================================================================
# Builders, Post-Chunk Chronological State Update & Writer Auxiliary Supervision
# =============================================================================


@torch.random.fork_rng(devices=[])
def build_mid_object_bank(
    d_in: int,
    *,
    mode: str = "none",
    d_bank: int = 128,
    num_parts: int = 4,
    recent_slots: int = 6,
    long_slots: int = 8,
    prov_neg_slots: int = 6,
    drm_slots: int = 8,
    part_ema_rate: float = 0.03,
    prov_neg_weight: float | None = None,
    objbank_v11_gates: bool = False,
    zero_residual: bool = False,
    objbank_cosine_attn: bool = False,
) -> RevisedTBank1MidBranch | None:
    norm_mode = normalize_objbank_mode(mode)
    if not uses_mid_objbank(norm_mode):
        return None
    return RevisedTBank1MidBranch(
        d_in=d_in,
        mode=norm_mode,
        d_bank=d_bank,
        num_parts=num_parts,
        recent_slots=recent_slots,
        long_slots=long_slots,
        prov_neg_slots=prov_neg_slots,
        drm_slots=drm_slots,
        part_ema_rate=part_ema_rate,
        prov_neg_weight=prov_neg_weight,
        objbank_v11_gates=objbank_v11_gates,
        zero_residual=zero_residual,
        objbank_cosine_attn=objbank_cosine_attn,
    )


@torch.random.fork_rng(devices=[])
def build_decoder_object_bank(
    *,
    d_model: int,
    dec_dim: int,
    d4: int,
    mode: str = "none",
    d_bank: int = 128,
    zero_residual: bool = False,
) -> nn.Module | None:
    norm_mode = normalize_objbank_mode(mode)
    if norm_mode == "pos_drm_presence":
        return DecoupledPresenceHead(d_model=d_model, hidden_dim=d_bank, zero_residual=bool(zero_residual))
    if norm_mode == "decoder_compic2":
        return DecoderCompIC2Branch(
            d4=d4, dec_dim=dec_dim, comp_dim=48, hidden_dim=48, zero_residual=bool(zero_residual)
        )
    return None


def resolve_drm_similarity_caps(
    *,
    objbank_v11_gates: bool = False,
    max_anchor_sim_cap: float = 0.80,
    max_pos_sim_cap: float = 0.78,
    cancel_reacq_sim: float = 0.72,
) -> tuple[float, float]:
    """Return `(eff_anchor_cap, eff_pos_cap)` used consistently across DRM write, cancel, and restore paths."""
    eff_anchor_cap = min(float(max_anchor_sim_cap), 0.78) if bool(objbank_v11_gates) else float(max_anchor_sim_cap)
    eff_pos_cap = min(eff_anchor_cap, float(max_pos_sim_cap), float(cancel_reacq_sim))
    return eff_anchor_cap, eff_pos_cap


@torch.no_grad()
def purge_anchor_colliding_negatives(
    state: ObjectBankState,
    max_anchor_sim_cap: float = 0.80,
    *,
    anchor_mask: torch.Tensor | None = None,
    include_live_positives: bool = False,
    live_pos_sim_cap: float = 0.72,
) -> None:
    """Clear negative slots colliding with immutable anchors (and optionally live recent/long positives)."""
    eff_live_pos_cap = min(float(max_anchor_sim_cap), float(live_pos_sim_cap))
    anchors = torch.cat((state.prompt_proto, state.immutable_part_protos), dim=1)
    if anchor_mask is None:
        anchor_mask = torch.cat((state.prompt_valid, state.part_valid), dim=1)
    live_pos: torch.Tensor | None = None
    live_mask: torch.Tensor | None = None
    if include_live_positives:
        live_pos = torch.cat((state.recent_protos, state.long_protos), dim=1)
        live_mask = torch.cat((state.recent_valid, state.long_valid), dim=1)
    for protos, valid, strength, age, centroid in (
        (state.drm_protos, state.drm_valid, state.drm_strength, state.drm_age, None),
        (state.prov_neg_protos, state.prov_neg_valid, state.prov_neg_count,
         state.prov_neg_age, state.prov_neg_centroid),
    ):
        sims = protos @ anchors.transpose(1, 2)
        purge = valid & ((sims > max_anchor_sim_cap) & anchor_mask[:, None, :]).any(dim=-1)
        if live_pos is not None and live_mask is not None and live_pos.shape[1] > 0:
            pos_sims = protos @ live_pos.transpose(1, 2)
            purge = purge | (valid & ((pos_sims >= eff_live_pos_cap) & live_mask[:, None, :]).any(dim=-1))
        valid &= ~purge
        protos.masked_fill_(purge.unsqueeze(-1), 0)
        strength.masked_fill_(purge, 0)
        age.masked_fill_(purge, 0)
        if centroid is not None:
            centroid.masked_fill_(purge.unsqueeze(-1), 0)


def _fp32_writer(fn):
    @functools.wraps(fn)
    def write(*, mask_logits, **kwargs):
        with torch.autocast(device_type=mask_logits.device.type, enabled=False):
            return fn(mask_logits=mask_logits, **kwargs)

    return write


@torch.no_grad()
@_fp32_writer
def update_object_bank_post_chunk(
    *,
    mode: str,
    incoming_state: ObjectBankState | None,
    mid_out: Mapping[str, Any] | None,
    dec_out: Mapping[str, Any] | None,
    mask_logits: torch.Tensor,
    occ_logits: torch.Tensor,
    pred_iou: torch.Tensor | None = None,
    d_bank: int = 128,
    num_parts: int = 4,
    recent_slots: int = 6,
    long_slots: int = 8,
    prov_neg_slots: int = 6,
    drm_slots: int = 8,
    part_ema_rate: float = 0.03,
    min_confirm_obs: int | None = None,
    prov_neg_ttl: int = 12,
    max_anchor_sim_cap: float = 0.80,
    max_pos_sim_cap: float = 0.78,
    cancel_reacq_sim: float = 0.72,
    drm_decay: float | None = None,
    min_long_gap: int = 4,
    objbank_update_last_n: int | None = None,
    objbank_v11_gates: bool = False,
) -> ObjectBankState | None:
    """Chronological post-chunk bank writer returning a freshly cloned+detached `ObjectBankState`.

    Never mutates `incoming_state` in-place, never runs during activation-checkpoint replay,
    and implements provisional multi-observation DRM confirmation + unconditional cancel-on-positive-write.
    Slot zero is always the GT prompt. Training defaults to all T-1 query frames.
    Streaming writes only [T-n, T) and counts new observations, never window positions.
    """
    norm_mode = normalize_objbank_mode(mode)
    if norm_mode == "writer_aux_only":
        return None
    if norm_mode == "none" or is_checkpoint_or_aux_replay_active():
        return clone_detached_tree(incoming_state) if incoming_state is not None else None

    v11 = bool(objbank_v11_gates)
    eff_min_confirm_obs = (3 if v11 else 2) if min_confirm_obs is None else int(min_confirm_obs)
    eff_drm_decay = (0.90 if v11 else 0.96) if drm_decay is None else float(drm_decay)
    # Enforce symmetric live positive-vs-negative separation across provisional, confirmed,
    # candidate collision, and restore paths (default 0.72 unchanged; tightened when max_pos_sim_cap < 0.72).
    eff_anchor_cap, eff_pos_cap = resolve_drm_similarity_caps(
        objbank_v11_gates=v11,
        max_anchor_sim_cap=max_anchor_sim_cap,
        max_pos_sim_cap=max_pos_sim_cap,
        cancel_reacq_sim=cancel_reacq_sim,
    )

    # Keep only the frontier at full resolution. The smaller auxiliary tensors
    # retain window indices, so t_i = start + offset throughout the writer.
    if mask_logits.ndim == 5:
        B, T, K, H, W = mask_logits.shape
        n = T - 1 if objbank_update_last_n is None else objbank_update_last_n
        if not isinstance(n, int) or not 0 <= n < T:
            raise ValueError(f"objbank_update_last_n={n} must exclude prompt slot zero (T={T})")
        start = T - n
        ml_bkt = mask_logits[:, start:].detach().float().permute(0, 2, 1, 3, 4).reshape(B * K, n, H, W)
    else:
        raise ValueError(f"Expected 5D mask_logits, got shape={tuple(mask_logits.shape)}")
    BK = B * K

    occ_det = occ_logits.detach().float()
    if occ_det.ndim == 3 and occ_det.shape[1] == T and occ_det.shape[2] == K:
        occ_bkt = occ_det.permute(0, 2, 1).contiguous().reshape(BK, T)
    else:
        occ_bkt = occ_det.reshape(BK, T)
    frame_eligible = torch.isfinite(occ_bkt)
    # Check raw frontier logits before sigmoid turns infinities into valid probabilities.
    frame_eligible[:, start:] &= torch.isfinite(ml_bkt).all(dim=(-2, -1))
    p_occ = torch.sigmoid(torch.where(frame_eligible, occ_bkt, 0.0).clamp(-20.0, 20.0))

    if pred_iou is not None:
        pi_det = pred_iou.detach().float()
        if pi_det.ndim == 3 and pi_det.shape[1] == T and pi_det.shape[2] == K:
            iou_bkt = pi_det.permute(0, 2, 1).contiguous().reshape(BK, T)
        else:
            iou_bkt = pi_det.reshape(BK, T)
    else:
        iou_bkt = p_occ

    frame_eligible &= torch.isfinite(iou_bkt)
    iou_bkt = iou_bkt.clamp(0.0, 1.0)
    features = dec_out if norm_mode == "decoder_compic2" else mid_out
    if features is not None and "admit_prob" in features:
        frame_eligible &= torch.isfinite(features["admit_prob"].detach().reshape(BK, T))

    if incoming_state is not None and (incoming_state.mode != norm_mode or incoming_state.prompt_proto.size(0) != BK):
        raise ValueError("Object-bank mode or batch geometry changed within episode")
    state = (
        clone_detached_tree(incoming_state)
        if (incoming_state is not None and incoming_state.initialized)
        else make_empty_object_bank_state(
            BK,
            mode=norm_mode,
            d_bank=d_bank,
            num_parts=num_parts,
            recent_slots=recent_slots,
            long_slots=long_slots,
            prov_neg_slots=prov_neg_slots,
            drm_slots=drm_slots,
            device=mask_logits.device,
            initialized=True,
        )
    )

    # Decoder-only `A2` (`decoder_compic2`) carry update
    if norm_mode == "decoder_compic2":
        if dec_out is None or "writer_tok" not in dec_out:
            return state
        w_tok_dec = dec_out["writer_tok"].detach().float()  # [BK, T, H4, W4, C_c]
        H4, W4, C_c = int(w_tok_dec.shape[2]), int(w_tok_dec.shape[3]), int(w_tok_dec.shape[4])
        if state.dec_fg_valid is not None and state.dec_fg_proto is not None:
            live = dec_out["live_prompt_proto"].detach().float()
            seed = ~state.dec_fg_valid & dec_out["live_prompt_valid"].detach().bool() & _valid_descriptor(live)
            state.dec_fg_proto = torch.where(seed.unsqueeze(-1), live, state.dec_fg_proto)
            state.dec_fg_valid |= seed
        state.global_frame_step += n
        if n == 0:
            return state

        p_s4 = F.interpolate(torch.sigmoid(ml_bkt).reshape(BK * n, 1, H, W), size=(H4, W4), mode="area").reshape(
            BK, n, H4 * W4
        )
        s_pos_dec = dec_out["s_pos_map"].detach().float().reshape(BK, T, H4 * W4)
        for offset, t_i in enumerate(range(start, T)):
            if state.dec_comp_strength is not None and state.dec_comp_valid is not None:
                state.dec_comp_strength.mul_(eff_drm_decay)
                state.dec_comp_valid &= state.dec_comp_strength >= 0.15
            bg_cand_w = (1.0 - p_s4[:, offset]) * (s_pos_dec[:, t_i] > 0.35).float()
            bg_mass = bg_cand_w.sum(dim=-1, keepdim=True)
            for b_i in range(BK):
                if (bool(frame_eligible[b_i, t_i]) and state.dec_fg_valid is not None and bool(state.dec_fg_valid[b_i, 0])
                        and float(bg_mass[b_i].item()) > 1e-2 and state.dec_comp_protos is not None
                        and state.dec_comp_protos.size(1) and state.dec_comp_valid is not None
                        and state.dec_comp_strength is not None):
                    cand = (bg_cand_w[b_i].unsqueeze(0) @ w_tok_dec[b_i, t_i].reshape(H4 * W4, C_c)) / float(
                        bg_mass[b_i].item()
                    )
                    if not bool(_valid_descriptor(cand)):
                        continue
                    cand = _safe_l2_norm_fp32(cand).squeeze(0)
                    if bool(state.dec_fg_valid[b_i, 0].item()) and state.dec_fg_proto is not None:
                        if float(torch.dot(cand, state.dec_fg_proto[b_i, 0]).item()) > eff_anchor_cap:
                            continue
                    # Insert into the lowest-strength competitor slot.
                    inval = (~state.dec_comp_valid[b_i]).nonzero(as_tuple=False)
                    slot = int(inval[0].item()) if inval.numel() > 0 else int(state.dec_comp_strength[b_i].argmin().item())
                    state.dec_comp_protos[b_i, slot].copy_(cand)
                    state.dec_comp_strength[b_i, slot] = 1.0
                    state.dec_comp_valid[b_i, slot] = True
        return state

    # Midpoint `RevisedTBank1MidBranch` (`A1a..A1d`) chronological update
    if mid_out is None:
        return state

    # Seed immutable chunk-0 prompt & parts ONCE if not yet initialized
    prompt = mid_out["live_prompt_proto"].detach().float()
    parts = mid_out["live_part_protos"].detach().float()
    seed = ~state.prompt_valid & mid_out["live_prompt_valid"].detach().bool() & _valid_descriptor(prompt)
    state.prompt_proto = torch.where(seed.unsqueeze(-1), prompt, state.prompt_proto)
    state.prompt_valid |= seed
    seed_parts = (~state.part_valid & state.prompt_valid & mid_out["live_part_valid"].detach().bool()
                  & _valid_descriptor(parts))
    state.immutable_part_protos = torch.where(seed_parts.unsqueeze(-1), parts, state.immutable_part_protos)
    state.slow_part_protos = torch.where(seed_parts.unsqueeze(-1), parts, state.slow_part_protos)
    state.part_valid |= seed_parts
    # A previously missing anchor or pre-existing contradictory live positive can invalidate
    # older negatives even on a prompt-only call.
    if incoming_state is not None and norm_mode in ("pos_provisional_drm", "pos_drm_presence"):
        purge_anchor_colliding_negatives(
            state,
            eff_anchor_cap,
            anchor_mask=torch.cat((seed, seed_parts), dim=1),
            include_live_positives=True,
            live_pos_sim_cap=eff_pos_cap,
        )
    if n == 0:
        return state

    if norm_mode == "prompt_parts":
        state.global_frame_step += n
        # `A1a`: optional conservative slow-EMA part update on high-confidence frames only
        if part_ema_rate > 0.0:
            w_tok = mid_out["z_enc"].detach().float()  # [BK, T, Hp, Wp, D_b]
            Hp, Wp, D_b = int(w_tok.shape[2]), int(w_tok.shape[3]), int(w_tok.shape[4])
            N = Hp * Wp
            p_s16 = F.interpolate(torch.sigmoid(ml_bkt).reshape(BK * n, 1, H, W), size=(Hp, Wp), mode="area").reshape(
                BK, n, N
            )
            for offset, t_i in enumerate(range(start, T)):
                for b_i in range(BK):
                    if not bool(frame_eligible[b_i, t_i]):
                        continue
                    q_rel = 0.5 * float(p_occ[b_i, t_i].item()) + 0.5 * float(iou_bkt[b_i, t_i].item())
                    if q_rel >= 0.70 and float(p_s16[b_i, offset].sum().item()) > 0.25 and bool(state.part_valid[b_i].any().item()):
                        z_f = w_tok[b_i, t_i].reshape(N, D_b)
                        aff = torch.softmax(6.0 * (z_f @ state.immutable_part_protos[b_i].transpose(0, 1)), dim=-1)
                        pw = p_s16[b_i, offset].unsqueeze(-1) * aff
                        pm = pw.sum(dim=0)
                        for p_idx in range(num_parts):
                            if bool(state.part_valid[b_i, p_idx].item()) and float(pm[p_idx].item()) > 0.05:
                                cand_p = _safe_l2_norm_fp32((pw[:, p_idx].unsqueeze(0) @ z_f)).squeeze(0)
                                imm_p = state.immutable_part_protos[b_i, p_idx]
                                if float(torch.dot(cand_p, imm_p).item()) >= 0.70:
                                    blended = _safe_l2_norm_fp32(
                                        (1.0 - part_ema_rate * q_rel) * state.slow_part_protos[b_i, p_idx]
                                        + (part_ema_rate * q_rel) * cand_p
                                    )
                                    state.slow_part_protos[b_i, p_idx].copy_(blended)
        return state

    # `A1b`, `A1c`, `A1d`: chronological post-chunk positive & reversible provisional DRM writes
    w_tok = mid_out["writer_tok"].detach().float()  # [BK, T, Hp, Wp, D_b]
    admit_p = mid_out["admit_prob"].detach().float()  # [BK, T]
    s_pos_map = mid_out["s_pos_map"].detach().float()  # [BK, T, Hp, Wp]
    Hp, Wp, D_b = int(w_tok.shape[2]), int(w_tok.shape[3]), int(w_tok.shape[4])
    N = Hp * Wp

    p_s16 = F.interpolate(torch.sigmoid(ml_bkt).reshape(BK * n, 1, H, W), size=(Hp, Wp), mode="area").reshape(BK, n, N)
    hard_fg_s16 = (
        F.interpolate(
            (ml_bkt > 0.0).float().reshape(BK * n, 1, H, W), size=(Hp, Wp), mode="area"
        ).reshape(BK, n, N)
        if v11
        else None
    )
    ys = torch.linspace(-1.0, 1.0, Hp, device=w_tok.device, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, Wp, device=w_tok.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    coords_flat = torch.stack([yy.reshape(N), xx.reshape(N)], dim=-1)  # [N, 2]

    enable_drm = norm_mode in ("pos_provisional_drm", "pos_drm_presence")

    for offset, t_i in enumerate(range(start, T)):
        for b_i in range(BK):
            state.global_frame_step[b_i] += 1
            cur_step = int(state.global_frame_step[b_i].item())

            # 1. Age existing provisional & confirmed DRM negative slots
            if enable_drm:
                if bool(state.prov_neg_valid[b_i].any().item()):
                    state.prov_neg_age[b_i] = torch.where(
                        state.prov_neg_valid[b_i],
                        state.prov_neg_age[b_i] + 1,
                        state.prov_neg_age[b_i],
                    )
                    expired = state.prov_neg_valid[b_i] & (state.prov_neg_age[b_i] > int(prov_neg_ttl))
                    if bool(expired.any().item()):
                        state.prov_neg_valid[b_i] = state.prov_neg_valid[b_i] & (~expired)
                        state.prov_neg_count[b_i] = torch.where(
                            expired, torch.zeros_like(state.prov_neg_count[b_i]), state.prov_neg_count[b_i]
                        )
                        state.prov_neg_age[b_i] = torch.where(
                            expired, torch.zeros_like(state.prov_neg_age[b_i]), state.prov_neg_age[b_i]
                        )
                        state.prov_neg_centroid[b_i] = torch.where(
                            expired.unsqueeze(-1),
                            torch.zeros_like(state.prov_neg_centroid[b_i]),
                            state.prov_neg_centroid[b_i],
                        )
                        state.prov_neg_protos[b_i] = torch.where(
                            expired.unsqueeze(-1),
                            torch.zeros_like(state.prov_neg_protos[b_i]),
                            state.prov_neg_protos[b_i],
                        )
                if bool(state.drm_valid[b_i].any().item()):
                    state.drm_strength[b_i].mul_(eff_drm_decay)
                    state.drm_age[b_i] = torch.where(
                        state.drm_valid[b_i], state.drm_age[b_i] + 1, state.drm_age[b_i]
                    )
                    evict_drm = state.drm_valid[b_i] & (state.drm_strength[b_i] < 0.15)
                    if bool(evict_drm.any().item()):
                        state.drm_valid[b_i] = state.drm_valid[b_i] & (~evict_drm)
                        state.drm_strength[b_i] = torch.where(
                            evict_drm, torch.zeros_like(state.drm_strength[b_i]), state.drm_strength[b_i]
                        )
                        state.drm_age[b_i] = torch.where(
                            evict_drm, torch.zeros_like(state.drm_age[b_i]), state.drm_age[b_i]
                        )
                        state.drm_protos[b_i] = torch.where(
                            evict_drm.unsqueeze(-1),
                            torch.zeros_like(state.drm_protos[b_i]),
                            state.drm_protos[b_i],
                        )

            # 2. Evaluate foreground candidate & positive admission / unconditional negative purge
            if not bool(frame_eligible[b_i, t_i]):
                continue
            fg_w = p_s16[b_i, offset]
            fg_mass = float(fg_w.sum().item())
            occ_p = float(p_occ[b_i, t_i].item())
            iou_p = float(iou_bkt[b_i, t_i].item())
            adm_p = float(admit_p[b_i, t_i].item())
            q_rel = 0.40 * occ_p + 0.35 * iou_p + 0.25 * adm_p

            if hard_fg_s16 is not None:
                hard_fg_cell = hard_fg_s16[b_i, offset]
                hard_fg_mass = float(hard_fg_cell.sum().item())
                has_fg_support = (hard_fg_mass >= 0.25) and (fg_mass >= 0.25)
                fg_w_pool = fg_w * (hard_fg_cell > 0.0).float() if has_fg_support else fg_w
            else:
                has_fg_support = fg_mass > 1e-3
                fg_w_pool = fg_w

            z_frame = w_tok[b_i, t_i].reshape(N, D_b)
            s_anc = -1.0
            c_pos = torch.zeros((D_b,), device=w_tok.device, dtype=torch.float32)
            if has_fg_support and float(fg_w_pool.sum().item()) > 1e-3:
                raw_pos = fg_w_pool @ z_frame
                if not bool(_valid_descriptor(raw_pos)):
                    continue
                c_pos = _safe_l2_norm_fp32(raw_pos)
                anc_sims: list[float] = []
                if bool(state.prompt_valid[b_i, 0].item()):
                    anc_sims.append(float(torch.dot(c_pos, state.prompt_proto[b_i, 0]).item()))
                if bool(state.part_valid[b_i].any().item()):
                    valid_imm = state.immutable_part_protos[b_i][state.part_valid[b_i]]
                    anc_sims.append(float((valid_imm @ c_pos).amax().item()))
                if anc_sims:
                    s_anc = max(anc_sims)

            if v11:
                admit_recent = (
                    has_fg_support
                    and occ_p >= 0.55
                    and iou_p >= 0.40
                    and adm_p >= 0.35
                    and q_rel >= 0.42
                    and s_anc >= 0.30
                )
                admit_long = (
                    occ_p >= 0.70
                    and iou_p >= 0.55
                    and adm_p >= 0.50
                    and q_rel >= 0.50
                    and s_anc >= 0.42
                )
            else:
                admit_recent = fg_mass > 1e-3 and occ_p >= 0.48 and q_rel >= 0.42 and s_anc >= 0.30
                admit_long = occ_p >= 0.58 and q_rel >= 0.50 and s_anc >= 0.42

            pos_accepted = False
            if admit_recent:
                pos_accepted = True
                state.occ_streak[b_i] = 0

                # Unconditional cancel-on-positive-write (PR-2G): purge ANY colliding provisional
                # or confirmed negative on every accepted positive write so contradictory live
                # positive+negative memory is impossible!
                if enable_drm:
                    if bool(state.prov_neg_valid[b_i].any().item()):
                        sims_pn = state.prov_neg_protos[b_i] @ c_pos
                        cancel_pn = state.prov_neg_valid[b_i] & (sims_pn >= eff_pos_cap)
                        if bool(cancel_pn.any().item()):
                            state.prov_neg_valid[b_i] = state.prov_neg_valid[b_i] & (~cancel_pn)
                            state.prov_neg_count[b_i] = torch.where(
                                cancel_pn, torch.zeros_like(state.prov_neg_count[b_i]), state.prov_neg_count[b_i]
                            )
                            state.prov_neg_age[b_i] = torch.where(
                                cancel_pn, torch.zeros_like(state.prov_neg_age[b_i]), state.prov_neg_age[b_i]
                            )
                            state.prov_neg_centroid[b_i] = torch.where(
                                cancel_pn.unsqueeze(-1),
                                torch.zeros_like(state.prov_neg_centroid[b_i]),
                                state.prov_neg_centroid[b_i],
                            )
                            state.prov_neg_protos[b_i] = torch.where(
                                cancel_pn.unsqueeze(-1),
                                torch.zeros_like(state.prov_neg_protos[b_i]),
                                state.prov_neg_protos[b_i],
                            )
                    if bool(state.drm_valid[b_i].any().item()):
                        sims_dn = state.drm_protos[b_i] @ c_pos
                        cancel_dn = state.drm_valid[b_i] & (sims_dn >= eff_pos_cap)
                        if bool(cancel_dn.any().item()):
                            state.drm_valid[b_i] = state.drm_valid[b_i] & (~cancel_dn)
                            state.drm_strength[b_i] = torch.where(
                                cancel_dn, torch.zeros_like(state.drm_strength[b_i]), state.drm_strength[b_i]
                            )
                            state.drm_age[b_i] = torch.where(
                                cancel_dn, torch.zeros_like(state.drm_age[b_i]), state.drm_age[b_i]
                            )
                            state.drm_protos[b_i] = torch.where(
                                cancel_dn.unsqueeze(-1),
                                torch.zeros_like(state.drm_protos[b_i]),
                                state.drm_protos[b_i],
                            )

                # Recent positive FIFO shift + append
                if state.recent_protos.shape[1] > 0:
                    if state.recent_protos.shape[1] > 1:
                        state.recent_protos[b_i, :-1] = state.recent_protos[b_i, 1:].clone()
                        state.recent_qual[b_i, :-1] = state.recent_qual[b_i, 1:].clone()
                        state.recent_step[b_i, :-1] = state.recent_step[b_i, 1:].clone()
                        state.recent_valid[b_i, :-1] = state.recent_valid[b_i, 1:].clone()
                    state.recent_protos[b_i, -1].copy_(c_pos)
                    state.recent_qual[b_i, -1] = float(q_rel)
                    state.recent_step[b_i, -1] = cur_step
                    state.recent_valid[b_i, -1] = True

                # Diversity-ranked long-term positive bank admission (with enforced `min_long_gap`)
                if state.long_protos.shape[1] > 0 and admit_long:
                    lv = state.long_valid[b_i]
                    gap_ok = True
                    novelty = 1.0
                    if bool(lv.any().item()):
                        latest_long_step = int(state.long_step[b_i][lv].amax().item())
                        gap_ok = (cur_step - latest_long_step) >= int(min_long_gap)
                        max_sim_long = float((state.long_protos[b_i][lv] @ c_pos).amax().item())
                        novelty = 1.0 - max_sim_long

                    if gap_ok and novelty >= 0.06:
                        inval_l = (~lv).nonzero(as_tuple=False)
                        if inval_l.numel() > 0:
                            l_slot = int(inval_l[0].item())
                            do_write = True
                        else:
                            # Score existing slots by `quality * diversity`; replace weakest if new candidate beats it
                            gram = (state.long_protos[b_i] @ state.long_protos[b_i].transpose(0, 1)).clamp(-1.0, 1.0)
                            gram.fill_diagonal_(-1.0)
                            div_scores = (1.0 - gram.amax(dim=-1)).clamp_min(0.05)
                            utility = state.long_qual[b_i] * div_scores
                            l_slot = int(utility.argmin().item())
                            do_write = float(q_rel * max(0.05, novelty)) > float(utility[l_slot].item())
                        if do_write:
                            state.long_protos[b_i, l_slot].copy_(c_pos)
                            state.long_qual[b_i, l_slot] = float(q_rel)
                            state.long_step[b_i, l_slot] = cur_step
                            state.long_valid[b_i, l_slot] = True
            else:
                state.occ_streak[b_i] += 1

            # 3. Provisional multi-observation DRM hard-negative mining
            if enable_drm and state.prov_neg_protos.shape[1] > 0:
                if v11 and not (occ_p >= 0.60 and has_fg_support):
                    continue
                sp_frame = s_pos_map[b_i, t_i].reshape(N)
                if v11:
                    # Hard 5x5 binary exclusion around foreground support (`hard_fg_s16 > 0` or `fg_w >= 0.5`)
                    # so moderate foreground logits (e.g. 4.0) NEVER leak positive weight inside the halo!
                    fg_bin = (
                        (hard_fg_s16[b_i, offset] > 0.0)
                        if hard_fg_s16 is not None
                        else (fg_w >= 0.5)
                    ).float()
                    fg_excl = F.max_pool2d(
                        fg_bin.reshape(1, 1, Hp, Wp), kernel_size=5, stride=1, padding=2
                    ).reshape(N) > 0.0
                    bg_w = torch.where(
                        fg_excl,
                        torch.zeros_like(fg_w),
                        (1.0 - fg_w).clamp_min(0.0) * (sp_frame > 0.30).float() * torch.relu(sp_frame),
                    )
                else:
                    bg_w = (1.0 - fg_w) * (sp_frame > 0.30).float() * torch.relu(sp_frame)
                bg_mass = float(bg_w.sum().item())
                if bg_mass > 1e-2:
                    raw_neg = bg_w @ z_frame
                    if not bool(_valid_descriptor(raw_neg)):
                        continue
                    d_cand = _safe_l2_norm_fp32(raw_neg)
                    c_cent = (bg_w.unsqueeze(0) @ coords_flat).squeeze(0) / bg_mass

                    # Normalizing a blend can raise its cosine above BOTH inputs.
                    # Reject collisions against ALL valid positive memory (anchors + recent + long)
                    # AND preserve the legacy recognizable-foreground veto when admission fails!
                    anchors = torch.cat((state.prompt_proto[b_i], state.immutable_part_protos[b_i]))
                    anchors = anchors[torch.cat((state.prompt_valid[b_i], state.part_valid[b_i]))]
                    pos_mem = torch.cat((state.recent_protos[b_i], state.long_protos[b_i]))
                    pos_mem = pos_mem[torch.cat((state.recent_valid[b_i], state.long_valid[b_i]))]
                    has_recog_fg = bool(has_fg_support and occ_p >= 0.55 and s_anc >= 0.45)

                    def _collides_positive(vec: torch.Tensor) -> bool:
                        if not anchors.size(0):
                            return True
                        if not bool((anchors @ vec).amax() <= eff_anchor_cap):
                            return True
                        if pos_mem.size(0) > 0 and not bool((pos_mem @ vec).amax() < eff_pos_cap):
                            return True
                        if (pos_accepted or has_recog_fg) and float(torch.dot(vec, c_pos)) >= eff_pos_cap:
                            return True
                        return False

                    if _collides_positive(d_cand):
                        continue

                    # If already in confirmed DRM, reinforce its strength
                    matched_confirmed = False
                    if bool(state.drm_valid[b_i].any().item()):
                        d_sims = torch.where(
                            state.drm_valid[b_i],
                            state.drm_protos[b_i] @ d_cand,
                            torch.full_like(state.drm_strength[b_i], -2.0),
                        )
                        best_d_idx = int(d_sims.argmax().item())
                        if float(d_sims[best_d_idx].item()) >= 0.84:
                            blended_d = _safe_l2_norm_fp32(0.8 * state.drm_protos[b_i, best_d_idx] + 0.2 * d_cand)
                            if _collides_positive(blended_d):
                                continue
                            state.drm_protos[b_i, best_d_idx].copy_(blended_d)
                            state.drm_strength[b_i, best_d_idx] = min(
                                1.0, float(state.drm_strength[b_i, best_d_idx].item()) + 0.25
                            )
                            state.drm_age[b_i, best_d_idx] = 0
                            matched_confirmed = True

                    if matched_confirmed:
                        continue

                    # Match against provisional queue (appearance cosine >= 0.76 AND spatial distance <= 0.60)
                    matched_prov_idx = -1
                    if bool(state.prov_neg_valid[b_i].any().item()):
                        p_sims = state.prov_neg_protos[b_i] @ d_cand
                        p_dist = (state.prov_neg_centroid[b_i] - c_cent.unsqueeze(0)).norm(dim=-1)
                        eligible = state.prov_neg_valid[b_i] & (p_sims >= 0.76) & (p_dist <= 0.60)
                        if bool(eligible.any().item()):
                            masked_ps = torch.where(eligible, p_sims, torch.full_like(p_sims, -2.0))
                            matched_prov_idx = int(masked_ps.argmax().item())

                    if matched_prov_idx >= 0:
                        new_cnt = int(state.prov_neg_count[b_i, matched_prov_idx].item()) + 1
                        blended_p = _safe_l2_norm_fp32(
                            0.65 * state.prov_neg_protos[b_i, matched_prov_idx] + 0.35 * d_cand
                        )
                        if _collides_positive(blended_p):
                            continue
                        state.prov_neg_protos[b_i, matched_prov_idx].copy_(blended_p)
                        state.prov_neg_centroid[b_i, matched_prov_idx].copy_(
                            0.5 * state.prov_neg_centroid[b_i, matched_prov_idx] + 0.5 * c_cent
                        )
                        state.prov_neg_age[b_i, matched_prov_idx] = 0
                        state.prov_neg_count[b_i, matched_prov_idx] = new_cnt

                        # Promote to confirmed DRM ONLY after `>= eff_min_confirm_obs` independent confirmations!
                        if new_cnt >= eff_min_confirm_obs and state.drm_protos.shape[1] > 0:
                            dv = state.drm_valid[b_i]
                            inval_d = (~dv).nonzero(as_tuple=False)
                            d_slot = (
                                int(inval_d[0].item())
                                if inval_d.numel() > 0
                                else int(state.drm_strength[b_i].argmin().item())
                            )
                            state.drm_protos[b_i, d_slot].copy_(blended_p)
                            state.drm_strength[b_i, d_slot] = 1.0
                            state.drm_age[b_i, d_slot] = 0
                            state.drm_valid[b_i, d_slot] = True
                            # Clear promoted provisional slot
                            state.prov_neg_valid[b_i, matched_prov_idx] = False
                            state.prov_neg_count[b_i, matched_prov_idx] = 0
                            state.prov_neg_age[b_i, matched_prov_idx] = 0
                            state.prov_neg_centroid[b_i, matched_prov_idx].zero_()
                            state.prov_neg_protos[b_i, matched_prov_idx].zero_()
                    else:
                        # Stage new candidate into provisional queue (`count = 1`, NEVER directly into confirmed DRM!)
                        pv = state.prov_neg_valid[b_i]
                        inval_p = (~pv).nonzero(as_tuple=False)
                        p_slot = (
                            int(inval_p[0].item())
                            if inval_p.numel() > 0
                            else int(state.prov_neg_age[b_i].argmax().item())
                        )
                        state.prov_neg_protos[b_i, p_slot].copy_(d_cand)
                        state.prov_neg_centroid[b_i, p_slot].copy_(c_cent)
                        state.prov_neg_count[b_i, p_slot] = 1
                        state.prov_neg_age[b_i, p_slot] = 0
                        state.prov_neg_valid[b_i, p_slot] = True

    return state


def compute_objbank_writer_aux_loss(
    objbank_aux: Mapping[str, Any] | None,
    *,
    mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    distractor_mask: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    supervise_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    unknown_void_frames: torch.Tensor | None = None,
    valid_objects: torch.Tensor | None = None,
    occ_void_absent_guard: bool = False,
    sample_weights: torch.Tensor | None = None,
    sync_ddp_denoms: bool = False,
    contrastive_weight: float = 0.40,
    margin_weight: float = 0.35,
    admission_weight: float = 0.25,
    presence_weight: float = 0.30,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Current-chunk writer & presence auxiliary supervision (Astra-6.3 T3 §4.13).

    Ensures detached cross-chunk carry never starves the writer by supervising on the current chunk:
      1. `loss_contrastive`: pulls live visible writer prototypes toward live prompt/part anchors.
      2. `loss_margin`: enforces positive-vs-distractor/hard-background spherical margin (`>= 0.35`).
      3. `loss_admission`: calibrates deployable `admit_logit` against detached frame-level mask IoU * `gt_vis`.
      4. `loss_presence`: proper-scoring BCE on `aux_presence_logit` (`A1d` `pos_drm_presence`).
    """
    dev = mask_logits.device
    zero = torch.zeros((), device=dev, dtype=torch.float32)
    if not objbank_aux:
        return zero, {
            "loss_contrastive": zero,
            "loss_margin": zero,
            "loss_admission": zero,
            "loss_presence": zero,
        }

    if mask_logits.ndim != 5:
        raise ValueError(f"Expected 5D mask_logits, got {tuple(mask_logits.shape)}")
    B, T, K, H, W = mask_logits.shape
    BK = B * K

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        # Keep full-resolution masks boolean in native B,T,K order. Reorder only
        # after spatial reduction, so multi-object batches need no FP32 transpose.
        def as_btk(x: torch.Tensor) -> torch.Tensor:
            if x.ndim == 4 and x.shape[:2] == (B, T):
                x = x.unsqueeze(2)
            if x.ndim == 5 and x.shape[:2] == (B, T):
                return x.expand(B, T, K, H, W)
            return x.reshape(B, K, T, H, W).transpose(1, 2)

        def as_bkt(x: torch.Tensor) -> torch.Tensor:
            return x.transpose(1, 2).reshape(BK, T, *x.shape[3:])

        gt_clean = as_btk(target_masks) > 0.5
        valid_pix = None
        if ignore_pixel_mask is not None:
            valid_pix = ~as_btk(ignore_pixel_mask).bool()
            gt_clean &= valid_pix
        weights = torch.ones((B,), device=dev, dtype=torch.float64)
        if sample_weights is not None:
            sw = sample_weights.detach().to(device=dev, dtype=torch.float64).reshape(B)
            weights = torch.where(torch.isfinite(sw) & (sw > 0), sw, 0.0)
        weights = weights.repeat_interleave(K)[:, None]
        frame_valid = torch.ones((B, T), device=dev, dtype=torch.bool)
        if valid_frame_mask is not None:
            vf = valid_frame_mask.to(device=dev)
            if vf.ndim != 2 or tuple(vf.shape) != (B, T):
                raise ValueError(
                    f"valid_frame_mask must be 2D [B={B}, T={T}], got {tuple(vf.shape)}"
                )
            if vf.dtype == torch.bool:
                frame_valid = frame_valid & vf
            else:
                vf_f = vf.to(dtype=torch.float64)
                if not bool(torch.isfinite(vf_f).all()):
                    raise ValueError("valid_frame_mask must contain only finite values (no NaN/Inf)")
                if bool((vf_f < 0.0).any()):
                    raise ValueError("valid_frame_mask must be non-negative")
                frame_valid = frame_valid & (vf_f > 0.0)
        sup_weights_bt: torch.Tensor | None = None
        if supervise_frame_mask is not None:
            sm = supervise_frame_mask.to(device=dev)
            if sm.ndim != 2 or tuple(sm.shape) != (B, T):
                raise ValueError(
                    f"supervise_frame_mask must be 2D [B={B}, T={T}], got {tuple(supervise_frame_mask.shape)}"
                )
            if sm.dtype == torch.bool:
                sup_weights_bt = sm.to(dtype=torch.float64)
            else:
                sm_f = sm.to(dtype=torch.float64)
                if not bool(torch.isfinite(sm_f).all()):
                    raise ValueError("supervise_frame_mask must contain only finite values (no NaN/Inf)")
                if bool((sm_f < 0.0).any()):
                    raise ValueError("supervise_frame_mask must be non-negative")
                sup_weights_bt = sm_f.clamp(0.0, 1.0)
            frame_valid = frame_valid & (sup_weights_bt > 0.0)
        if unknown_void_frames is not None:
            frame_valid = frame_valid & (~unknown_void_frames.to(device=dev, dtype=torch.bool))
        if sup_weights_bt is not None:
            weights = weights * sup_weights_bt.repeat_interleave(K, dim=0)
        fv_bkt = frame_valid.repeat_interleave(K, dim=0) & (weights > 0)
        if valid_objects is not None:
            fv_bkt &= valid_objects.reshape(BK, 1).to(device=dev, dtype=torch.bool)
        has_fg = as_bkt(gt_clean.any(dim=(-2, -1)))
        if valid_pix is not None:
            fv_bkt &= as_bkt(valid_pix.any(dim=(-2, -1)))
            if occ_void_absent_guard:
                fv_bkt &= has_fg | as_bkt(valid_pix.all(dim=(-2, -1)))
        gt_vis = fv_bkt & has_fg

        source_dict = objbank_aux.get("mid") or objbank_aux.get("dec") or {}
        # Pack all four terms into one collective, even on ranks with no labels.
        nums = [zero] * 4
        dens = [zero] * 4

        def accumulate(index: int, values: torch.Tensor, mask: torch.Tensor) -> None:
            w = weights * mask
            nums[index] = (values * w).sum()
            dens[index] = w.sum()

        w_tok = source_dict.get("writer_tok")
        p_proto = source_dict.get("live_prompt_proto")
        p_valid = source_dict.get("live_prompt_valid")
        part_protos = source_dict.get("live_part_protos")
        part_valid = source_dict.get("live_part_valid")
        admit_logit = source_dict.get("admit_logit")

        if isinstance(w_tok, torch.Tensor) and isinstance(p_proto, torch.Tensor) and isinstance(p_valid, torch.Tensor):
            Hp, Wp, D_w = int(w_tok.shape[2]), int(w_tok.shape[3]), int(w_tok.shape[4])
            Nw = Hp * Wp
            # Both producers already normalize writer tokens and live anchors.
            w_flat = w_tok.float().reshape(BK, T, Nw, D_w)

            def area(x: torch.Tensor) -> torch.Tensor:
                low = F.interpolate(x.reshape(-1, 1, H, W).float(), size=(Hp, Wp), mode="area")
                return as_bkt(low.reshape(B, T, K, Nw))

            gt_low = area(gt_clean)
            vp_low = area(valid_pix) if valid_pix is not None else torch.ones_like(gt_low)
            fg_w = gt_low
            fg_m = fg_w.sum(dim=-1, keepdim=True)
            vis_low = gt_vis & (fg_m.squeeze(-1) > 1e-3) & p_valid.reshape(BK, 1).to(device=dev, dtype=torch.bool)

            w_pos = torch.bmm(fg_w.reshape(BK * T, 1, Nw), w_flat.reshape(BK * T, Nw, D_w)).reshape(BK, T, D_w) / fg_m.clamp_min(
                1e-4
            )
            w_pos = _safe_l2_norm_fp32(w_pos)

            if isinstance(part_protos, torch.Tensor) and isinstance(part_valid, torch.Tensor):
                anc_all = torch.cat([p_proto.float(), part_protos.float()], dim=1)
                anc_val = torch.cat(
                    [
                        p_valid.to(device=dev, dtype=torch.bool),
                        part_valid.to(device=dev, dtype=torch.bool),
                    ],
                    dim=1,
                )
            else:
                anc_all = p_proto.float()
                anc_val = p_valid.to(device=dev, dtype=torch.bool)

            sim_pos_anc, _, _ = _unit_margin(w_pos, anc_all, anc_val, tau=1.0)
            # Exclude t=0 self-match when T > 1 so writer trains on temporal propagation/reappearance!
            t_mask = torch.ones((BK, T), device=dev, dtype=torch.bool)
            if T > 1:
                t_mask[:, 0] = False
            eff_vis = vis_low & t_mask
            accumulate(0, 1.0 - sim_pos_anc, eff_vis)

            bg_w = (vp_low - gt_low).clamp_min(0.0)
            if distractor_mask is not None:
                dm = as_btk(distractor_mask)
                bg_src = area(dm if valid_pix is None else dm * valid_pix)
                bg_w = torch.where(bg_src.sum(-1, keepdim=True) > 1e-3, bg_src, bg_w)

            bg_m = bg_w.sum(dim=-1, keepdim=True)
            has_bg = fv_bkt & (bg_m.squeeze(-1) > 1e-3) & p_valid.reshape(BK, 1).to(device=dev, dtype=torch.bool)
            w_neg = torch.bmm(bg_w.reshape(BK * T, 1, Nw), w_flat.reshape(BK * T, Nw, D_w)).reshape(BK, T, D_w) / bg_m.clamp_min(
                1e-4
            )
            w_neg = _safe_l2_norm_fp32(w_neg)
            sim_neg_anc, _, _ = _unit_margin(w_neg, anc_all, anc_val, tau=1.0)

            pair_mask = eff_vis & has_bg
            pair_hinge = F.relu(0.35 - (sim_pos_anc - sim_neg_anc))
            abs_neg_mask = (~gt_vis) & has_bg
            abs_hinge = F.relu(sim_neg_anc - 0.15)
            accumulate(1, torch.where(pair_mask, pair_hinge, abs_hinge),
                       pair_mask.float() + 0.5 * abs_neg_mask.float())

        if isinstance(admit_logit, torch.Tensor):
            # Soft IoU over labeled pixels only. Reuse one detached FP32 buffer.
            pred = torch.nan_to_num(mask_logits.detach(), nan=0.0).float().clamp_(-20.0, 20.0).sigmoid_()
            if valid_pix is not None:
                pred.mul_(valid_pix)
            pred_mass = pred.sum((-2, -1))
            inter = pred.mul_(gt_clean).sum((-2, -1))
            union = pred_mass - inter + gt_clean.sum((-2, -1), dtype=torch.float32)
            true_iou = as_bkt(inter / union.clamp_min(1e-4)).clamp(0.0, 1.0)
            adm_z = torch.where(fv_bkt, admit_logit.float().reshape(BK, T), 0.0)
            adm_err = F.smooth_l1_loss(adm_z.sigmoid(), true_iou, reduction="none", beta=0.1)
            accumulate(2, adm_err, fv_bkt)

        dec_dict = objbank_aux.get("dec") or {}
        aux_pres_logit = dec_dict.get("aux_presence_logit")
        if isinstance(aux_pres_logit, torch.Tensor):
            pres_z = torch.where(fv_bkt, aux_pres_logit.float().reshape(BK, T), 0.0)
            bce = F.binary_cross_entropy_with_logits(pres_z, gt_vis.float(), reduction="none")
            accumulate(3, bce, fv_bkt)

        num, den = torch.stack(nums).double(), torch.stack(dens).double()
        if sync_ddp_denoms and dist.is_available() and dist.is_initialized():
            packed = torch.stack((num.detach(), den))
            dist.all_reduce(packed)
            # Report the global mean on each rank. DDP averages gradients, so
            # each local numerator contributes world_size / global_weight.
            num = packed[0] + (num - num.detach()) * dist.get_world_size()
            den = packed[1]
        means = (num / torch.where(den > 0, den, 1.0)).float()
        loss_contrastive, loss_margin, loss_admission, loss_presence = means.unbind()
        total_aux = (
            float(contrastive_weight) * loss_contrastive
            + float(margin_weight) * loss_margin
            + float(admission_weight) * loss_admission
            + float(presence_weight) * loss_presence
        )

    return total_aux, {
        "loss_contrastive": loss_contrastive.detach(),
        "loss_margin": loss_margin.detach(),
        "loss_admission": loss_admission.detach(),
        "loss_presence": loss_presence.detach(),
    }


__all__ = [
    "ALL_OBJBANK_MODES",
    "AUX_ONLY_OBJBANK_MODES",
    "DECODER_OBJBANK_MODES",
    "DecoupledPresenceHead",
    "DecoderCompIC2Branch",
    "MID_OBJBANK_MODES",
    "ObjectBankState",
    "RevisedTBank1MidBranch",
    "VALID_OBJBANK_MODES",
    "build_decoder_object_bank",
    "build_mid_object_bank",
    "compute_finite_spherical_margin",
    "compute_objbank_writer_aux_loss",
    "concat_object_bank_states",
    "is_writer_aux_only_mode",
    "make_empty_object_bank_state",
    "resolve_drm_similarity_caps",
    "slice_object_bank_state",
    "strip_objbank_state_dict",
    "normalize_objbank_mode",
    "update_object_bank_post_chunk",
    "uses_decoder_objbank",
    "uses_mid_objbank",
    "uses_persistent_objbank_state",
]
