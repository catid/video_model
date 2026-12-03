"""Zero-retrain opt-in eval-only FIFO eviction policies (`"fifo" | "spread" | "quality" | "recent_fifo"`).

Addresses long-video temporal clustering in fixed-capacity (`M_recent`) causal KV memory banks:
  - `"fifo"` (default): exact `0.00e+00` legacy/native behavior (pure FIFO on base propagators,
    native `QualityRankedFIFO` on Wave-19+ `MemV3`/`S8Corr` propagators; `0` extra state bytes,
    `0` training overhead).
  - `"spread"`: online `O(M)` minimum-adjacent-span eviction (`+24 B/obj` constant `O(1)` state,
    zero frame-history storage). Keeps the `M` historical slots evenly spread across `[t_prompt, t]`
    in strictly ascending chronological order (worst-case max-gap ratio `<= 1.67x` ideal uniform
    spacing across arbitrary video length `T`), always preserving `t-1` motion continuity +
    permanent `t_prompt` anchor + evenly spaced historical views that survive long occlusions.
    Among exact integer span ties, evicts lower quality first, then older.
  - `"quality"`: crowding-guarded quality-ranked eviction (`min_gap >= 4`, preventing the
    `[1, 2, 3, 4, t]` near-prompt clustering failure mode of unspaced quality eviction). Evicts
    crowded slots (`span < 2 * min_gap`) first by lowest quality, then uncrowded slots globally by
    lowest quality; uses `MemQualityHead` `q_score` when available or causal foreground confidence
    (`mean(p | p >= 0.5)`, `0.0` if area `< 4 px`) on base propagators.
  - `"recent_fifo"`: pure sliding window (always evicts oldest slot `0`, even on `MemV3`/`S8Corr`
    models, for clean zero-retrain ablation of eviction policies).

All policies operate strictly during eval (`not module.training`), maintain right-aligned
`fifo_valid` ordering (preserving `wave25_sdpa_blackwell.patch` active-FIFO slicing invariants),
enforce exact `0.00e+00` padded/unseen object invariance, and perform zero `.item()` host syncs.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Any, Optional, Tuple

import torch

VALID_EVAL_MEM_POLICIES: Tuple[str, ...] = ("fifo", "spread", "quality", "recent_fifo", "two_timescale")
DEFAULT_EVAL_MEM_POLICY: str = "fifo"
DEFAULT_EVAL_MEM_MIN_GAP: int = 4
DEFAULT_MEM_RETENTION_NUM_KEY: int = 2


def normalize_mem_retention_num_key(num_key: int) -> int:
    """Validate `mem_retention_num_key >= 1`."""
    nk = int(num_key)
    if nk < 1:
        raise ValueError(f"mem_retention_num_key must be >= 1, got {num_key!r}")
    return nk


def normalize_eval_mem_policy(policy: Optional[str]) -> str:
    """Validate and canonicalize an `eval_mem_policy` string (`None`/empty -> `'fifo'`)."""
    if policy is None:
        return DEFAULT_EVAL_MEM_POLICY
    norm = str(policy).strip().lower()
    if not norm:
        return DEFAULT_EVAL_MEM_POLICY
    if norm not in VALID_EVAL_MEM_POLICIES:
        raise ValueError(
            f"Unsupported eval_mem_policy={policy!r}; expected one of {VALID_EVAL_MEM_POLICIES}"
        )
    return norm


def normalize_eval_mem_min_gap(min_gap: int) -> int:
    """Validate `eval_mem_min_gap >= 1`."""
    gap = int(min_gap)
    if gap < 1:
        raise ValueError(f"eval_mem_min_gap must be >= 1, got {min_gap!r}")
    return gap


def has_env_eval_mem_policy() -> bool:
    """Return True iff `DISTILL_VOS_EVAL_MEM_POLICY` is explicitly set to a non-empty value."""
    return bool(os.environ.get("DISTILL_VOS_EVAL_MEM_POLICY", "").strip())


def parse_env_eval_mem_policy() -> str:
    """Parse optional `DISTILL_VOS_EVAL_MEM_POLICY` env var (unset/empty -> `'fifo'`)."""
    raw = os.environ.get("DISTILL_VOS_EVAL_MEM_POLICY", "")
    return normalize_eval_mem_policy(raw)


def parse_env_eval_mem_min_gap() -> int:
    """Parse optional `DISTILL_VOS_EVAL_MEM_MIN_GAP` env var (unset/empty -> `4`)."""
    raw = os.environ.get("DISTILL_VOS_EVAL_MEM_MIN_GAP", "").strip()
    if not raw:
        return DEFAULT_EVAL_MEM_MIN_GAP
    return normalize_eval_mem_min_gap(int(raw))


def compute_fg_conf_quality(probs: torch.Tensor) -> torch.Tensor:
    """Zero-sync FP32 causal foreground confidence proxy `mean(p | p >= 0.5)` (`0.0` if area `< 4 px`)."""
    p_f = probs.detach().float()
    fg = p_f >= 0.5
    fg_f = fg.float()
    fg_cnt = fg_f.sum(dim=(-2, -1))
    fg_sum = (p_f * fg_f).sum(dim=(-2, -1))
    q = torch.where(fg_cnt >= 4.0, fg_sum / fg_cnt.clamp_min(1.0), torch.zeros_like(fg_cnt))
    return q.clamp(0.0, 1.0)


def compute_eval_mem_evict_idx(
    *,
    policy: str,
    fifo_valid: torch.Tensor,
    fifo_step: torch.Tensor,
    prompt_step: torch.Tensor,
    cur_step: int,
    fifo_qual: Optional[torch.Tensor] = None,
    min_gap: int = DEFAULT_EVAL_MEM_MIN_GAP,
    num_key: int = DEFAULT_MEM_RETENTION_NUM_KEY,
) -> torch.Tensor:
    """Return branchless per-`(B, K)` eviction slot index in `[0, M - 1]` (leftmost empty, then stale pre-reprompt)."""
    pol = normalize_eval_mem_policy(policy)
    b, k, m_rec = fifo_valid.shape
    dev = fifo_valid.device
    # Float64 scoring + separated tie scales (`span >= 1 >> 1e-2*q >> 1e-9*recency`; W25-CARBON-M2)
    # prevents both FP32 ULP loss on long videos and recency overriding small quality deltas!
    recency = (
        torch.arange(m_rec, device=dev, dtype=torch.float64) * (1e-9 / float(max(m_rec, 1)))
    ).view(1, 1, m_rec)

    if pol == "recent_fifo" or pol == "fifo":
        slot_scores = torch.where(fifo_valid, recency, -1e9 + recency)
        return slot_scores.argmin(dim=2)

    cur_t = torch.full((b, k, 1), int(cur_step), device=dev, dtype=torch.int32)
    prev_t = torch.cat([prompt_step.unsqueeze(2), fifo_step[:, :, :-1]], dim=2)
    next_t = torch.cat([fifo_step[:, :, 1:], cur_t], dim=2)
    span = (next_t - prev_t).clamp_min(0).to(dtype=torch.float64)

    if fifo_qual is not None:
        q_slot = fifo_qual.detach().to(dtype=torch.float64).clamp(0.0, 1.0)
    else:
        q_slot = torch.zeros((b, k, m_rec), device=dev, dtype=torch.float64)

    if pol == "spread":
        # Primary: smallest integer neighbor span (`next_t - prev_t`); tie-break (< 0.011 << 1.0): lower q, then older.
        valid_score = span + 1e-2 * q_slot + recency
    elif pol == "quality":
        # Crowded slots (`span < 2 * min_gap`) get score in [-2, -1], evicted before uncrowded [0, 1] slots.
        gap_thr = float(2 * max(int(min_gap), 1))
        crowded = (span < gap_thr).to(dtype=torch.float64)
        span_tie = 1e-5 * (span.clamp_max(10000.0) / 10000.0)
        valid_score = q_slot - 2.0 * crowded + span_tie + recency
    elif pol == "two_timescale":
        # Wave-28 P2 Anchor-Pinned 2-Timescale Retention:
        #   - Slots `[0 .. m_key-1]`: pinned top-MemQuality spaced keyframes (`>= min_gap` spacing, occlusion-proof).
        #   - Slots `[m_key .. M-1]`: sliding recent window (`M - m_key` slots); `[m_key+1 .. M-1]` are NEVER evicted.
        #   - Exiting sliding slot `m_key` is promoted into `[0 .. m_key-1]` (by evicting a pinned slot) iff it beats
        #     the crowded closest pinned slot (in-place sharp upgrade) or the weakest well-spaced pinned slot (with a
        #     bounded `0.05` long-horizon freshness allowance so sharp evolving views adapt while occluded frames never
        #     corrupt pinned keyframes). Preserves exact chronological & right-aligned order with zero `.item()` syncs!
        if m_rec <= 1:
            valid_score = recency
        else:
            m_key = min(max(int(num_key), 1), m_rec - 1)
            eff_gap = max(int(min_gap), 1)
            pin_steps = fifo_step[:, :, :m_key]               # [B, K, m_key] int32
            pin_quals = q_slot[:, :, :m_key]                  # [B, K, m_key] float64
            cand_step = fifo_step[:, :, m_key]                # [B, K] int32
            cand_qual = q_slot[:, :, m_key]                   # [B, K] float64

            gaps = (cand_step.unsqueeze(2) - pin_steps).clamp_min(0)  # [B, K, m_key] int32
            min_gap_found, closest_idx = gaps.min(dim=2)              # [B, K], [B, K]
            is_crowded = min_gap_found < eff_gap
            closest_qual = pin_quals.gather(2, closest_idx.unsqueeze(2)).squeeze(2)
            prom_crowded = cand_qual > closest_qual + 1e-12

            age_pin = gaps.to(dtype=torch.float64)
            eff_pin_qual = pin_quals - 0.05 * (1.0 - torch.exp(-age_pin / 32.0))
            worst_idx = (eff_pin_qual + recency[:, :, :m_key]).argmin(dim=2)
            worst_eff_qual = eff_pin_qual.gather(2, worst_idx.unsqueeze(2)).squeeze(2)
            prom_spaced = cand_qual > worst_eff_qual + 1e-12

            cand_idx_t = torch.full((b, k), m_key, device=dev, dtype=torch.long)
            target_pin = torch.where(is_crowded, closest_idx, worst_idx)
            do_promote = torch.where(is_crowded, prom_crowded, prom_spaced)
            chosen = torch.where(do_promote, target_pin, cand_idx_t)  # [B, K] in [0, m_key]

            valid_score = torch.ones((b, k, m_rec), device=dev, dtype=torch.float64) + recency
            valid_score = valid_score.scatter(
                2,
                chosen.unsqueeze(2),
                torch.zeros((b, k, 1), device=dev, dtype=torch.float64),
            )
    else:
        raise ValueError(f"Unsupported eval_mem_policy={policy!r}")

    # Flush pre-reprompt stale slots (`fifo_step <= prompt_step`) oldest-first before post-reprompt slots (W25-CARBON-M1),
    # strictly above empty-slot `-1e9 + recency` so right-alignment & active-FIFO slicing stay 100% intact.
    is_stale = fifo_valid & (fifo_step <= prompt_step.unsqueeze(2))
    slot_scores = torch.where(
        fifo_valid,
        torch.where(is_stale, -1e6 + recency, valid_score),
        -1e9 + recency,
    )
    return slot_scores.argmin(dim=2)


def apply_eval_mem_policy(
    *,
    policy: str,
    min_gap: int,
    prev_mem_state: Any,
    next_mem_state: Any,
    hp_mask: torch.Tensor,
    wrote_mask: Optional[torch.Tensor],
    probs: Optional[torch.Tensor] = None,
    q_cur: Optional[torch.Tensor] = None,
    prev_fifo_qual: Optional[torch.Tensor] = None,
    next_fifo_qual: Optional[torch.Tensor] = None,
    num_key: int = DEFAULT_MEM_RETENTION_NUM_KEY,
) -> Tuple[Any, Optional[torch.Tensor]]:
    """Re-apply opt-in eval-only eviction policy to `next_mem_state` with exact chronological & right-aligned order.

    Expects that whenever `wrote_mask[b, k]` is True, `next_mem_state.fifo_k[b, k, -1]` and
    `next_mem_state.fifo_v[b, k, -1]` hold the newly encoded `(k_cur, v_cur_tok)` for this step.
    Returns `(updated_mem_state, updated_ext_fifo_qual)`.
    """
    b, k, m_rec, n, d = prev_mem_state.fifo_k.shape
    dev = prev_mem_state.fifo_k.device
    cur_step = int(prev_mem_state.step_idx)
    cur_step_bk = torch.full((b, k), cur_step, device=dev, dtype=torch.int32)

    if prev_mem_state.prompt_step is None:
        prompt_step_cur = torch.zeros((b, k), device=dev, dtype=torch.int32)
    else:
        prompt_step_cur = prev_mem_state.prompt_step.to(device=dev, dtype=torch.int32)
    next_prompt_step = torch.where(hp_mask, cur_step_bk, prompt_step_cur)

    if prev_mem_state.fifo_step is None:
        base_steps = (
            cur_step - m_rec + torch.arange(m_rec, device=dev, dtype=torch.int32)
        ).clamp_min(0).view(1, 1, m_rec).expand(b, k, m_rec)
        fifo_step_cur = torch.where(prev_mem_state.fifo_valid, base_steps, torch.full_like(base_steps, -1))
    else:
        fifo_step_cur = prev_mem_state.fifo_step.to(device=dev, dtype=torch.int32)

    has_ext_qual = prev_fifo_qual is not None
    track_internal_qual = (not has_ext_qual) and (
        prev_mem_state.fifo_qual is not None or policy in ("quality", "two_timescale") or q_cur is not None
    )
    if has_ext_qual:
        qual_bank_cur: Optional[torch.Tensor] = prev_fifo_qual.detach().float()
    elif track_internal_qual:
        if prev_mem_state.fifo_qual is not None:
            qual_bank_cur = prev_mem_state.fifo_qual.detach().float()
        else:
            qual_bank_cur = torch.full((b, k, m_rec), -1.0, device=dev, dtype=torch.float32)
    else:
        qual_bank_cur = None

    if wrote_mask is None:
        updated_mem = dataclasses.replace(
            next_mem_state,
            fifo_step=fifo_step_cur,
            prompt_step=next_prompt_step,
            fifo_qual=qual_bank_cur if track_internal_qual else None,
        )
        return updated_mem, next_fifo_qual

    st_dtype = next_mem_state.fifo_k.dtype
    prev_k = prev_mem_state.fifo_k.to(dtype=st_dtype)
    prev_v = prev_mem_state.fifo_v.to(dtype=st_dtype)
    prev_valid = prev_mem_state.fifo_valid
    new_k_slot = next_mem_state.fifo_k[:, :, -1:]
    new_v_slot = next_mem_state.fifo_v[:, :, -1:]

    q_new_f: Optional[torch.Tensor] = None
    if qual_bank_cur is not None:
        if q_cur is not None:
            q_new_f = q_cur.detach().float().clamp(0.0, 1.0)
        elif probs is not None:
            q_new_f = compute_fg_conf_quality(probs)
        else:
            q_new_f = torch.zeros((b, k), device=dev, dtype=torch.float32)

    if m_rec > 1:
        evict_idx = compute_eval_mem_evict_idx(
            policy=policy,
            fifo_valid=prev_valid,
            fifo_step=fifo_step_cur,
            prompt_step=next_prompt_step,
            cur_step=cur_step,
            fifo_qual=qual_bank_cur,
            min_gap=min_gap,
            num_key=num_key,
        )
        r_grid = torch.arange(m_rec - 1, device=dev, dtype=torch.long).view(1, 1, m_rec - 1)
        keep_idx = r_grid + (r_grid >= evict_idx.unsqueeze(-1)).to(dtype=torch.long)
        keep_idx_tok = keep_idx[:, :, :, None, None].expand(b, k, m_rec - 1, n, d)

        pushed_k = torch.cat([torch.gather(prev_k, 2, keep_idx_tok), new_k_slot], dim=2)
        pushed_v = torch.cat([torch.gather(prev_v, 2, keep_idx_tok), new_v_slot], dim=2)
        pushed_valid = torch.cat(
            [torch.gather(prev_valid, 2, keep_idx), torch.ones((b, k, 1), dtype=torch.bool, device=dev)],
            dim=2,
        )
        pushed_step = torch.cat([torch.gather(fifo_step_cur, 2, keep_idx), cur_step_bk.unsqueeze(2)], dim=2)
        if qual_bank_cur is not None and q_new_f is not None:
            pushed_qual = torch.cat([torch.gather(qual_bank_cur, 2, keep_idx), q_new_f.unsqueeze(2)], dim=2)
        else:
            pushed_qual = None
    else:
        pushed_k = new_k_slot
        pushed_v = new_v_slot
        pushed_valid = torch.ones((b, k, 1), dtype=torch.bool, device=dev)
        pushed_step = cur_step_bk.unsqueeze(2)
        pushed_qual = q_new_f.unsqueeze(2) if (qual_bank_cur is not None and q_new_f is not None) else None

    upd_tok = wrote_mask[:, :, None, None, None]
    upd_v = wrote_mask[:, :, None]
    out_k = torch.where(upd_tok, pushed_k, prev_k)
    out_v = torch.where(upd_tok, pushed_v, prev_v)
    out_valid = torch.where(upd_v, pushed_valid, prev_valid)
    out_step = torch.where(upd_v, pushed_step, fifo_step_cur)

    out_ext_qual = next_fifo_qual
    out_mem_qual: Optional[torch.Tensor] = None
    if qual_bank_cur is not None and pushed_qual is not None:
        out_qual_f = torch.where(upd_v, pushed_qual, qual_bank_cur)
        if has_ext_qual:
            qual_dtype = next_fifo_qual.dtype if next_fifo_qual is not None else prev_fifo_qual.dtype
            out_ext_qual = out_qual_f.to(dtype=qual_dtype)
        else:
            out_mem_qual = out_qual_f

    updated_mem = dataclasses.replace(
        next_mem_state,
        fifo_k=out_k,
        fifo_v=out_v,
        fifo_valid=out_valid,
        fifo_step=out_step,
        prompt_step=next_prompt_step,
        fifo_qual=out_mem_qual,
    )
    return updated_mem, out_ext_qual


def apply_eval_mem_policy_to_state(
    *,
    policy: str,
    min_gap: int,
    prev_state: Any,
    next_state: Any,
    hp_mask: torch.Tensor,
    wrote_mask: Optional[torch.Tensor],
    probs: Optional[torch.Tensor] = None,
    q_cur: Optional[torch.Tensor] = None,
    num_key: int = DEFAULT_MEM_RETENTION_NUM_KEY,
) -> Any:
    """Apply `apply_eval_mem_policy` to either `MemAttnState` or any nested `*MemAttnState` dataclass."""
    is_direct_mem = not hasattr(prev_state, "mem_state")
    prev_mem = prev_state if is_direct_mem else prev_state.mem_state
    next_mem = next_state if is_direct_mem else next_state.mem_state
    has_ext_qual = (not is_direct_mem) and hasattr(prev_state, "fifo_qual")
    prev_ext_qual = prev_state.fifo_qual if has_ext_qual else None
    next_ext_qual = next_state.fifo_qual if has_ext_qual else None

    upd_mem, upd_ext_qual = apply_eval_mem_policy(
        policy=policy,
        min_gap=min_gap,
        prev_mem_state=prev_mem,
        next_mem_state=next_mem,
        hp_mask=hp_mask,
        wrote_mask=wrote_mask,
        probs=probs,
        q_cur=q_cur,
        prev_fifo_qual=prev_ext_qual,
        next_fifo_qual=next_ext_qual,
        num_key=num_key,
    )
    if is_direct_mem:
        return upd_mem
    if has_ext_qual:
        return dataclasses.replace(next_state, mem_state=upd_mem, fifo_qual=upd_ext_qual)
    return dataclasses.replace(next_state, mem_state=upd_mem)

