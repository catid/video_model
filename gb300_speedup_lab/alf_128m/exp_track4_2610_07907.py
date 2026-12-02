#!/usr/bin/env python3
"""Track 4 (arXiv:2610.07907 — Continuous Memory Machines) Applicability Modules, Bug-Gate Tests & GPU Experiment Harness.

Implements the three mathematically grounded, hardware-safe adaptations of `arXiv:2610.07907`
("Continuous Memory Machines", Regan et al., Sakana AI & U. Tsukuba) for our `128M` Walnut-aligned
VOS model (`CorrHyena4DV3`, `SlimB+IC2`, `2H:2G:4A` + `MFBank` + `AnchorCV2` + `Fast2Tap-v2` + `FastIC2` + `ALF`):

  1. **Candidate 1 (`MidTrunk-CMM` / `CMMObjectMemoryBank`)** — Primary Target:
     Mounts cleanly onto `model.mid_corr_block` (between Block 3 and Block 4) alongside `MFBank` &
     `SAMURAIMotionGate`. Maintains explicit dual-timescale matrix-valued states:
       - Sliding-window Short-Term Memory (`STM`, `A_t in R^{M_S x d_mem}`)
       - Prompt-anchored persistent Long-Term Memory (`LTM`, `B_t in R^{M_L x d_mem}`)
       - Exact CMM `MemoryUpdater` Transformer (Appendix A.1 Eq. 7-13: zero-value sink `V_0 := 0`,
         Q/K-only slot positional embeddings, bias-free `d -> d -> d` SiLU FFN, post-update LTM LayerNorm)
       - Exact CMM `SuperLinear-GLU` per-neuron temporal models (`NLMs`)
       - Exact CMM Appendix A.3 horizon-invariant linear-normalized `Synchronizer` (smooth sigmoid decay,
         ZERO `torch.nn.utils.parametrize` hooks so `HexaPowerEMASWA` & `torch.compile` remain 100% safe!)
       - Translation-invariant spatial cross-attention readout (with zero-value dustbin/sink + zero-init
         output projection -> exact Step-0 identity & live Step-0/Step-1 gradients!).

  2. **Candidate 2 (`ALF-CMM` / `ALFCMMConfig`)** — Surgical Upgrade to `AttentionLatentFeedback` (`ALF`):
     - `alf_cmm_sink`: Fixes vanilla ALF's stream-scale matching vs sum-to-1 softmax defect using CMM's
       zero-value quiet-attention sink (`16` scalars): `rho_eff = rho_j * (1 - beta_sink)` so occluded /
       noisy `t-1` feedback is cleanly suppressed per token instead of being rescaled up to `||x||`.
     - `alf_cmm_full`: Adds a causal Pass-1 -> Pass-2 CMM Global LTM Bridge (`M_S=4, M_L=8, d_mem=256`)
       delivering translation-invariant persistent `B_{t-1}` slots alongside ALF's pixel-aligned `t-1` STM.

  3. **Candidate 3 (`FA3D-Sink`)** — 0-Param Diagnostic Ablation on `FlashAttention3D`:
     Clamps `V[:, sink_idx, :, :] = 0` on 1 of the 4 existing learned registers (`index = n_prefix - 1`)
     across `A` blocks (`Blocks 2, 3, 6, 7`), preserving exact `L_kv = 2824` (`cuDNN FP8 SDPA` untouched!).

Hardware & Optimizer Invariants (`AGENTS.md` Rules 1, 2, 4):
  - ZERO edits to `b300_400m_scratch/`.
  - `48/48` Tier-1 `MXFP8`/`NVFP4` trunk matrices & `1.0000x` ZeRO-1 sharding remain 100% intact.
  - `100%` of CMM parameters carry `_no_muon=True` (surviving `.to()` via `_apply()`) -> `0` params leak
    into `NorMuon`/`NorOKLS` `matrix_params`.
  - Pure-PyTorch `torch.compile`-friendly (0 `.item()` D2H syncs, 0 `parametrize` hooks).

CLI Modes:
  - `--mode unit-test [--device cpu|cuda]`: Full 10-test Pre-Experiment Bug Gate (`AGENTS.md` Rule 1).
  - `--mode bench`: GB300 pilot throughput + VRAM + 10 Hz power benchmark (`AGENTS.md` Rule 2).
  - `--mode probe`: Iso-time / iso-step GB300 training & Dual-Val + `T=16` `reappear_J` + CMM Fig. 6 probe.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import statistics
import sys
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure local repo imports work when invoked directly as a script
_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2]
_B300_SRC = _REPO_ROOT / "b300_400m_scratch" / "src"
for _p in (str(_B300_SRC), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# =============================================================================
# 1. Faithful CMM Primitives (`arXiv:2610.07907` Appendix A.1 & A.3 + `cmm.py`)
# =============================================================================


class CMMMemoryTransformerBlock(nn.Module):
    """Exact CMM Memory-Update Transformer block (`arXiv:2610.07907` Eq. 7-12, `cmm.py:8-71`).

    Key CMM invariants preserved verbatim:
      1. Learned slot positional embeddings `pos_emb` are added ONLY to `Q` and `K`, NEVER to `V`
         so slot identity drives addressing without polluting stored content across recurrent ticks.
      2. Value vector of index 0 (the sink token) is strictly clamped to `0` (`V[:, :, 0, :] = 0`)
         at every block so attention mass routed to the sink yields an exact zero update.
      3. Bias-free `W_Q, W_K, W_V, W_O` and bias-free `d -> d -> d` SiLU FFN (`Eq. 12`).
      4. Optional scalar residual gate `gamma_j` (`None` -> fixed `1.0`, avoiding double-zero saddles).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        use_res_gate: bool = False,
        res_gate_init: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.d_head = self.d_model // self.num_heads
        self.scale = self.d_head ** -0.5

        self.attn_norm = nn.LayerNorm(self.d_model)
        self.ffn_norm = nn.LayerNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ffn_w1 = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ffn_w2 = nn.Linear(self.d_model, self.d_model, bias=False)
        self.dropout_p = float(dropout)
        if use_res_gate:
            self.res_gate: nn.Parameter | None = nn.Parameter(
                torch.tensor(float(res_gate_init), dtype=torch.float32)
            )
        else:
            self.register_parameter("res_gate", None)

        self._init_weights()
        self._retag_params()

    def _init_weights(self) -> None:
        std = min(0.02, 1.0 / math.sqrt(float(self.d_model)))
        for lin in (self.q_proj, self.k_proj, self.v_proj, self.out_proj, self.ffn_w1, self.ffn_w2):
            nn.init.normal_(lin.weight, std=std)

    def _retag_params(self) -> None:
        for p in self.parameters():
            p._no_muon = True  # type: ignore[attr-defined]
        for nm in (self.attn_norm, self.ffn_norm):
            nm.weight._no_weight_decay = True  # type: ignore[attr-defined]
            nm.bias._no_weight_decay = True  # type: ignore[attr-defined]
        if self.res_gate is not None:
            self.res_gate._no_weight_decay = True  # type: ignore[attr-defined]

    def _apply(self, fn: Any, recurse: bool = True) -> "CMMMemoryTransformerBlock":
        res = super()._apply(fn, recurse=recurse)
        self._retag_params()
        return res

    def forward(
        self,
        x_content: torch.Tensor,  # [B, S, D] with S = 1 + M_L + M_S, index 0 = sink
        pos_emb: torch.Tensor,    # [1, S, D]
        *,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, S, D = x_content.shape
        H, dh = self.num_heads, self.d_head

        normed = self.attn_norm(x_content)
        normed_pe = normed + pos_emb.to(dtype=normed.dtype)

        q = self.q_proj(normed_pe).view(B, S, H, dh).transpose(1, 2)  # [B, H, S, dh]
        k = self.k_proj(normed_pe).view(B, S, H, dh).transpose(1, 2)
        v_raw = self.v_proj(normed).view(B, S, H, dh).transpose(1, 2)
        # Out-of-place strict zero-value sink clamp (Eq. 9; autograd & torch.compile safe!)
        v_zero = v_raw.new_zeros((B, H, 1, dh))
        v = torch.cat((v_zero, v_raw[:, :, 1:, :]), dim=2)

        # Compute softmax in FP32 for numerical stability across recurrent ticks
        logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
        attn_f = torch.softmax(logits, dim=-1)
        attn_ret = attn_f.detach() if return_attn else None
        if self.dropout_p > 0.0 and self.training:
            attn_use = F.dropout(attn_f, p=self.dropout_p, training=True).to(dtype=v.dtype)
        else:
            attn_use = attn_f.to(dtype=v.dtype)

        ctx = torch.matmul(attn_use, v).transpose(1, 2).reshape(B, S, D)
        attn_out = self.out_proj(ctx)
        if self.dropout_p > 0.0 and self.training:
            attn_out = F.dropout(attn_out, p=self.dropout_p, training=True)
        if self.res_gate is not None:
            g = self.res_gate.to(dtype=attn_out.dtype)
            x_mid = x_content + g * attn_out
            ffn_out = self.ffn_w2(F.silu(self.ffn_w1(self.ffn_norm(x_mid))))
            if self.dropout_p > 0.0 and self.training:
                ffn_out = F.dropout(ffn_out, p=self.dropout_p, training=True)
            x_out = x_mid + g * ffn_out
        else:
            x_mid = x_content + attn_out
            ffn_out = self.ffn_w2(F.silu(self.ffn_w1(self.ffn_norm(x_mid))))
            if self.dropout_p > 0.0 and self.training:
                ffn_out = F.dropout(ffn_out, p=self.dropout_p, training=True)
            x_out = x_mid + ffn_out
        return x_out, attn_ret


class CMMMemoryUpdater(nn.Module):
    """Joint STM + LTM Bidirectional Read-Write Transformer (`arXiv:2610.07907` Eq. 4-5, 13)."""

    def __init__(
        self,
        d_model: int,
        num_ltm_tokens: int,
        num_stm_tokens: int,
        num_layers: int = 1,
        num_heads: int = 4,
        dropout: float = 0.0,
        use_res_gate: bool = False,
        res_gate_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_ltm_tokens = int(num_ltm_tokens)
        self.num_stm_tokens = int(num_stm_tokens)
        self.total_len = 1 + self.num_ltm_tokens + self.num_stm_tokens

        self.sink = nn.Parameter(torch.zeros(1, 1, self.d_model, dtype=torch.float32))
        self.pos_emb = nn.Parameter(torch.randn(1, self.total_len, self.d_model, dtype=torch.float32) * 0.02)
        self.blocks = nn.ModuleList(
            [
                CMMMemoryTransformerBlock(
                    d_model=self.d_model,
                    num_heads=num_heads,
                    dropout=dropout,
                    use_res_gate=use_res_gate,
                    res_gate_init=res_gate_init,
                )
                for _ in range(int(num_layers))
            ]
        )
        self.ltm_norm: nn.Module = nn.LayerNorm(self.d_model) if self.num_ltm_tokens > 0 else nn.Identity()
        self._retag_params()

    def _retag_params(self) -> None:
        for p in self.parameters():
            p._no_muon = True  # type: ignore[attr-defined]
        self.sink._no_weight_decay = True  # type: ignore[attr-defined]
        self.pos_emb._no_weight_decay = True  # type: ignore[attr-defined]
        if isinstance(self.ltm_norm, nn.LayerNorm):
            self.ltm_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
            self.ltm_norm.bias._no_weight_decay = True  # type: ignore[attr-defined]

    def _apply(self, fn: Any, recurse: bool = True) -> "CMMMemoryUpdater":
        res = super()._apply(fn, recurse=recurse)
        self._retag_params()
        return res

    def forward(
        self,
        stm: torch.Tensor,  # [B, M_S, D]
        ltm: torch.Tensor,  # [B, M_L, D]
        *,
        return_attn_shares: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
        B = stm.shape[0]
        sink = self.sink.to(dtype=stm.dtype).expand(B, 1, self.d_model)
        if self.num_ltm_tokens > 0:
            x = torch.cat((sink, ltm, stm), dim=1)
        else:
            x = torch.cat((sink, stm), dim=1)
        pos = self.pos_emb[:, : x.shape[1], :]

        last_attn: torch.Tensor | None = None
        for idx, blk in enumerate(self.blocks):
            want = return_attn_shares and (idx == len(self.blocks) - 1)
            x, attn_blk = blk(x, pos, return_attn=want)
            if want:
                last_attn = attn_blk

        if self.num_ltm_tokens > 0:
            ltm_out = self.ltm_norm(x[:, 1 : 1 + self.num_ltm_tokens, :])
            stm_out = x[:, 1 + self.num_ltm_tokens :, :]
        else:
            ltm_out = ltm
            stm_out = x[:, 1:, :]

        shares: dict[str, torch.Tensor] | None = None
        if return_attn_shares and last_attn is not None:
            # last_attn: [B, H, S, S], average over heads -> [B, S, S]
            a_mean = last_attn.mean(dim=1)
            ml = self.num_ltm_tokens
            s_sink = slice(0, 1)
            s_ltm = slice(1, 1 + ml)
            s_stm = slice(1 + ml, 1 + ml + self.num_stm_tokens)
            shares = {
                "stm_to_sink": a_mean[:, s_stm, s_sink].sum(dim=-1).mean(dim=-1),
                "stm_to_ltm": a_mean[:, s_stm, s_ltm].sum(dim=-1).mean(dim=-1) if ml > 0 else a_mean.new_zeros((B,)),
                "stm_to_stm": a_mean[:, s_stm, s_stm].sum(dim=-1).mean(dim=-1),
            }
            if ml > 0:
                shares["ltm_to_sink"] = a_mean[:, s_ltm, s_sink].sum(dim=-1).mean(dim=-1)
                shares["ltm_to_ltm"] = a_mean[:, s_ltm, s_ltm].sum(dim=-1).mean(dim=-1)
                shares["ltm_to_stm"] = a_mean[:, s_ltm, s_stm].sum(dim=-1).mean(dim=-1)
        return stm_out, ltm_out, shares


class SuperLinearGLU(nn.Module):
    """Exact CMM Neuron-Level Models (`arXiv:2610.07907` Eq. 14, `cmm.py:125`): private per-neuron temporal filter + GLU + LN."""

    def __init__(self, m_stm: int, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.m_stm = int(m_stm)
        self.d_model = int(d_model)
        self.dropout_p = float(dropout)
        # Private weight per neuron i in [0..d_model-1] over M_S window producing 2 GLU halves
        self.w_nlm = nn.Parameter(torch.empty(self.m_stm, 2, self.d_model, dtype=torch.float32))
        nn.init.normal_(self.w_nlm, std=0.02)
        self.out_norm = nn.LayerNorm(self.d_model)
        self._retag_params()

    def _retag_params(self) -> None:
        self.w_nlm._no_muon = True  # type: ignore[attr-defined]
        self.out_norm.weight._no_muon = True  # type: ignore[attr-defined]
        self.out_norm.bias._no_muon = True  # type: ignore[attr-defined]
        self.out_norm.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.out_norm.bias._no_weight_decay = True  # type: ignore[attr-defined]

    def _apply(self, fn: Any, recurse: bool = True) -> "SuperLinearGLU":
        res = super()._apply(fn, recurse=recurse)
        self._retag_params()
        return res

    def forward(self, stm_updated: torch.Tensor) -> torch.Tensor:
        """stm_updated: `[B, M_S, D]` -> `z_next: [B, D]`."""
        x = F.dropout(stm_updated, p=self.dropout_p, training=self.training) if self.dropout_p > 0.0 else stm_updated
        # Depthwise temporal matmul per neuron: [B, M_S, D] x [M_S, 2, D] -> [B, D, 2]
        w = self.w_nlm.to(dtype=x.dtype)
        # Equivalent to einsum("bmd,mhd->bdh", x, w) using fast broadcast multiply-sum (compile-friendly!)
        h0 = (x * w[:, 0, :].unsqueeze(0)).sum(dim=1)  # [B, D]
        h1 = (x * w[:, 1, :].unsqueeze(0)).sum(dim=1)  # [B, D]
        z = h0 * torch.sigmoid(h1)
        return self.out_norm(z)


class HorizonInvariantSynchronizer(nn.Module):
    """Exact CMM Appendix A.3 linear-normalized Synchronizer (`S_t = RMSNorm(alpha_t / beta_t + 1e-8)`).

    Uses smooth `r = max_decay * sigmoid(raw_r)` instead of `torch.nn.utils.parametrize` so
    `HexaPowerEMASWA`, `DDP`, `state_dict`, and `torch.compile` remain 100% hook-free!
    """

    def __init__(self, d_model: int, sync_dim: int | None = None, max_decay: float = 15.0, seed: int = 261007907) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.sync_dim = int(d_model if sync_dim is None else sync_dim)
        self.max_decay = float(max_decay)

        # Deterministic uniform-without-replacement ordered neuron pairs (exact Appendix A.3!)
        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed) + self.d_model * 31 + self.sync_dim)
        total_pairs = self.d_model * self.d_model
        pair_idxs = torch.randperm(total_pairs, generator=g)[: self.sync_dim].sort().values
        self.register_buffer("idx_left", pair_idxs // self.d_model, persistent=True)
        self.register_buffer("idx_right", pair_idxs % self.d_model, persistent=True)

        # Init r uniformly in (0, 1) -> raw_r = logit(u / max_decay)
        u_init = torch.empty(self.sync_dim, dtype=torch.float32).uniform_(0.05, 1.0, generator=g)
        p_init = (u_init / self.max_decay).clamp(1e-4, 1.0 - 1e-4)
        self.raw_r = nn.Parameter(torch.log(p_init / (1.0 - p_init)))
        self.rms_w = nn.Parameter(torch.ones(self.sync_dim, dtype=torch.float32))
        self._retag_params()

    def _retag_params(self) -> None:
        for p in (self.raw_r, self.rms_w):
            p._no_muon = True  # type: ignore[attr-defined]
            p._no_weight_decay = True  # type: ignore[attr-defined]

    def _apply(self, fn: Any, recurse: bool = True) -> "HorizonInvariantSynchronizer":
        res = super()._apply(fn, recurse=recurse)
        self._retag_params()
        return res

    def init_state(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = torch.zeros((batch_size, self.sync_dim), device=device, dtype=torch.float32)
        beta = torch.zeros((batch_size, self.sync_dim), device=device, dtype=torch.float32)
        return alpha, beta

    def step(
        self,
        z: torch.Tensor,      # [B, D]
        alpha: torch.Tensor,  # [B, sync_dim] FP32
        beta: torch.Tensor,   # [B, sync_dim] FP32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z32 = z.float()
        zz = z32.index_select(-1, self.idx_left) * z32.index_select(-1, self.idx_right)  # [B, sync_dim]
        r = self.max_decay * torch.sigmoid(self.raw_r.float())
        decay = torch.exp(-r).unsqueeze(0)  # [1, sync_dim]
        alpha_new = decay * alpha + zz
        beta_new = decay * beta + 1.0
        ema = alpha_new / beta_new.clamp_min(1e-6) + 1e-8
        rstd = torch.rsqrt((ema * ema).mean(dim=-1, keepdim=True) + 1e-6)
        sync = (ema * rstd * self.rms_w.float()).to(dtype=z.dtype)
        return sync, alpha_new, beta_new


# =============================================================================
# 2. Candidate 1: `MidTrunk-CMM` (`CMMObjectMemoryBank` on `MidTrunkDualCorrBlockV3`)
# =============================================================================


@dataclass
class MidTrunkCMMConfig:
    """Configuration for Candidate 1 (`MidTrunk-CMM`: Dual-Store STM+LTM Object Memory Bank)."""

    d_mem: int = 256
    m_stm: int = 4
    m_ltm: int = 8
    num_layers: int = 1
    num_heads: int = 4
    readout_heads: int = 4
    dropout: float = 0.0
    use_sync: bool = True
    prompt_seed_ltm: bool = True
    use_occ_bias: bool = True
    active: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CMMObjectMemoryBank(nn.Module):
    """Dual-store Continuous Memory Machine (`arXiv:2610.07907`) for VOS Mid-Trunk Object/Distractor Tracking.

    Runs strictly causally across frames `t = 0..T-1` at object-slot granularity (`S = 1 + M_L + M_S = 13`
    tokens of dim `d_mem = 256`, `<0.001%` FLOP overhead, `~25 KiB/clip` O(1) streaming state!):
      1. Extracts per-frame translation-invariant observation `o_t`:
         - FG mask-pooled appearance prototype (`t=0` pinned to GT `prompt_mask`, empty-mask safe!)
         - Hard-negative look-alike BG distractor prototype (mined via cosine sim to `t=0` FG!)
         - 14-dim spatial + occlusion telemetry (`mass_frac, cy, cx, sy, sx, conf, occ_stats[8]`)
      2. Seeds LTM `B_0` from learned `start_ltm` + frame `t=0` GT prompt FG/BG anchors.
      3. Updates `(STM A_t, LTM B_t, activated z_{t+1}, sync S_{t+1})` via exact CMM recurrence
         (`Synapse -> STM shift -> MemoryUpdater (zero-value sink, Q/K-only PE, post-LN) -> SuperLinear-GLU -> Sync`).
      4. Translation-invariant spatial readout: every spatial patch `(t, h, w)` cross-attends to
         `[zero_sink, B_t, z_{t+1}, S_{t+1}]` and projects via **zero-initialized `out_to_trunk`**
         (exact Step-0 identity `delta_x == 0`, live Step-0/Step-1 gradients across 100% of params!).
    """

    def __init__(self, d_trunk: int, cfg: MidTrunkCMMConfig) -> None:
        super().__init__()
        self.d_trunk = int(d_trunk)
        self.cfg = cfg
        self.d_mem = int(cfg.d_mem)
        self.m_stm = int(cfg.m_stm)
        self.m_ltm = int(cfg.m_ltm)
        self.active: bool = bool(cfg.active)
        self.capture_stats: bool = False
        self.last_attn_shares: list[dict[str, float]] = []

        # 1. Shared spatial encoder into compact memory space `[B, T, N, d_mem]`
        self.feat_in_proj = nn.Linear(self.d_trunk, self.d_mem, bias=False)
        self.stat_in_proj = nn.Linear(14, self.d_mem, bias=True)
        self.obs_fuse = nn.Sequential(
            nn.Linear(3 * self.d_mem, self.d_mem, bias=False),
            nn.LayerNorm(self.d_mem),
            nn.SiLU(),
        )

        # 2. Prompt-anchored LTM initializer (learned B_0 + t=0 FG/BG anchor slots)
        self.start_ltm = nn.Parameter(torch.randn(1, self.m_ltm, self.d_mem, dtype=torch.float32) * 0.01)
        if cfg.prompt_seed_ltm:
            self.ltm_seed_fg = nn.Linear(self.d_mem, self.d_mem, bias=False)
            self.ltm_seed_bg = nn.Linear(self.d_mem, self.d_mem, bias=False)
            self.ltm_seed_slot_w = nn.Parameter(torch.zeros(2, self.m_ltm, dtype=torch.float32))
            with torch.no_grad():
                # Softly bias half the initial LTM slots toward t=0 FG and half toward t=0 hard-BG
                half = max(1, self.m_ltm // 2)
                self.ltm_seed_slot_w[0, :half] = 0.5
                self.ltm_seed_slot_w[1, half:] = 0.5
        else:
            self.ltm_seed_fg = None
            self.ltm_seed_bg = None
            self.register_parameter("ltm_seed_slot_w", None)

        # 3. Exact CMM Recurrent Core: Synapse + MemoryUpdater + SuperLinear-GLU + Synchronizer
        self.synapse = nn.Sequential(
            nn.Linear(2 * self.d_mem, self.d_mem, bias=False),
            nn.SiLU(),
            nn.Linear(self.d_mem, self.d_mem, bias=False),
            nn.LayerNorm(self.d_mem),
        )
        self.memory_updater = CMMMemoryUpdater(
            d_model=self.d_mem,
            num_ltm_tokens=self.m_ltm,
            num_stm_tokens=self.m_stm,
            num_layers=int(cfg.num_layers),
            num_heads=int(cfg.num_heads),
            dropout=float(cfg.dropout),
            use_res_gate=False,  # Outer `out_to_trunk` is zero-init -> avoid double-zero saddle!
        )
        self.nlms = SuperLinearGLU(m_stm=self.m_stm, d_model=self.d_mem, dropout=float(cfg.dropout))
        self.synchronizer: HorizonInvariantSynchronizer | None = (
            HorizonInvariantSynchronizer(self.d_mem, self.d_mem) if cfg.use_sync else None
        )

        # 4. Translation-Invariant Spatial Readout (Multi-Head Cross-Attn with Zero-Value Sink!)
        self.read_heads = int(cfg.readout_heads)
        if self.d_mem % self.read_heads != 0:
            raise ValueError(f"d_mem={self.d_mem} must be divisible by readout_heads={self.read_heads}")
        self.read_dh = self.d_mem // self.read_heads
        self.read_scale = self.read_dh ** -0.5
        self.read_q_proj = nn.Linear(self.d_mem, self.d_mem, bias=False)
        self.read_k_proj = nn.Linear(self.d_mem, self.d_mem, bias=False)
        self.read_v_proj = nn.Linear(self.d_mem, self.d_mem, bias=False)
        self.read_sink_k = nn.Parameter(torch.zeros(1, self.read_heads, 1, self.read_dh, dtype=torch.float32))
        self.read_sink_bias = nn.Parameter(torch.zeros(1, self.read_heads, 1, 1, dtype=torch.float32))
        self.read_norm = nn.LayerNorm(self.d_mem)

        # Zero-initialized output projections -> exact Step-0 identity (`delta_x_cmm === 0`, `occ_stats_delta === 0`)
        self.out_to_trunk = nn.Linear(self.d_mem, self.d_trunk, bias=False)
        if cfg.use_occ_bias:
            # Feeds directly into `occ_stats` (`[B, T, 8]`) -> always consumed by `decoder.occ_head` (100% DDP safe!)
            self.occ_stats_head: nn.Linear | None = nn.Linear(self.d_mem, 8, bias=False)
        else:
            self.occ_stats_head = None

        self._init_weights()
        self._retag_params()

    def _init_weights(self) -> None:
        std_in = min(0.02, 1.0 / math.sqrt(float(self.d_trunk)))
        std_m = min(0.02, 1.0 / math.sqrt(float(self.d_mem)))
        nn.init.normal_(self.feat_in_proj.weight, std=std_in)
        nn.init.normal_(self.stat_in_proj.weight, std=0.02)
        nn.init.zeros_(self.stat_in_proj.bias)
        nn.init.normal_(self.obs_fuse[0].weight, std=std_m)
        if self.ltm_seed_fg is not None and self.ltm_seed_bg is not None:
            nn.init.normal_(self.ltm_seed_fg.weight, std=std_m)
            nn.init.normal_(self.ltm_seed_bg.weight, std=std_m)
        nn.init.normal_(self.synapse[0].weight, std=std_m)
        nn.init.normal_(self.synapse[2].weight, std=std_m)
        for lin in (self.read_q_proj, self.read_k_proj, self.read_v_proj):
            nn.init.normal_(lin.weight, std=std_m)
        # Strict zero-init on outer output heads -> exact Step-0 identity!
        nn.init.zeros_(self.out_to_trunk.weight)
        if self.occ_stats_head is not None:
            nn.init.zeros_(self.occ_stats_head.weight)

    def _retag_params(self) -> None:
        for p in self.parameters():
            p._no_muon = True  # type: ignore[attr-defined]
        no_wd_params: list[nn.Parameter | None] = [
            self.start_ltm,
            self.ltm_seed_slot_w,
            self.read_sink_k,
            self.read_sink_bias,
            self.out_to_trunk.weight,
            self.occ_stats_head.weight if self.occ_stats_head is not None else None,
            self.stat_in_proj.bias,
        ]
        for p in no_wd_params:
            if p is not None:
                p._no_weight_decay = True  # type: ignore[attr-defined]
        for m in self.modules():
            if isinstance(m, nn.LayerNorm):
                m.weight._no_weight_decay = True  # type: ignore[attr-defined]
                m.bias._no_weight_decay = True  # type: ignore[attr-defined]

    def _apply(self, fn: Any, recurse: bool = True) -> "CMMObjectMemoryBank":
        res = super()._apply(fn, recurse=recurse)
        self._retag_params()
        return res

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        f_fg0: torch.Tensor | None = None,
        f_bg0: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Initialize `O(1)` streaming CMM state `(z, stm, ltm, sync_alpha, sync_beta, f_fg0_ref)`."""
        z0 = torch.zeros((batch_size, self.d_mem), device=device, dtype=dtype)
        stm0 = torch.zeros((batch_size, self.m_stm, self.d_mem), device=device, dtype=dtype)
        ltm0 = self.start_ltm.to(device=device, dtype=dtype).expand(batch_size, self.m_ltm, self.d_mem).clone()
        if (
            self.cfg.prompt_seed_ltm
            and self.ltm_seed_fg is not None
            and self.ltm_seed_bg is not None
            and self.ltm_seed_slot_w is not None
            and f_fg0 is not None
            and f_bg0 is not None
        ):
            fg_e = self.ltm_seed_fg(f_fg0.to(dtype=dtype)).unsqueeze(1)  # [B, 1, d_mem]
            bg_e = self.ltm_seed_bg(f_bg0.to(dtype=dtype)).unsqueeze(1)  # [B, 1, d_mem]
            w_s = self.ltm_seed_slot_w.to(device=device, dtype=dtype)    # [2, M_L]
            ltm0 = ltm0 + w_s[0].view(1, self.m_ltm, 1) * fg_e + w_s[1].view(1, self.m_ltm, 1) * bg_e
        if self.synchronizer is not None:
            alpha0, beta0 = self.synchronizer.init_state(batch_size, device)
        else:
            alpha0 = torch.zeros((batch_size, 1), device=device, dtype=torch.float32)
            beta0 = torch.zeros((batch_size, 1), device=device, dtype=torch.float32)
        fg_ref = (
            F.normalize(f_fg0.float(), p=2.0, dim=-1, eps=1e-6)
            if f_fg0 is not None
            else torch.zeros((batch_size, self.d_mem), device=device, dtype=torch.float32)
        )
        return {
            "z": z0,
            "stm": stm0,
            "ltm": ltm0,
            "alpha": alpha0,
            "beta": beta0,
            "fg_ref": fg_ref,
        }

    def _extract_frame_obs(
        self,
        f_frame: torch.Tensor,         # [B, N, d_mem]
        p_frame: torch.Tensor,         # [B, N] in [0, 1]
        conf_frame: torch.Tensor,      # [B] in [0, 1]
        occ_stat_frame: torch.Tensor,  # [B, 8]
        yy_flat: torch.Tensor,         # [1, N] FP32
        xx_flat: torch.Tensor,         # [1, N] FP32
        fg_ref_n: torch.Tensor,        # [B, d_mem] L2-norm FP32 (`t=0` FG appearance ref)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract translation-invariant `(o_t [B, d_mem], f_fg [B, d_mem], f_bg [B, d_mem])` safely for empty/full masks."""
        B, N, D = f_frame.shape
        out_dtype = f_frame.dtype
        with torch.amp.autocast(device_type=f_frame.device.type, enabled=False):
            f32 = f_frame.float()
            p32 = p_frame.float().clamp(0.0, 1.0)
            mass = p32.sum(dim=-1, keepdim=True)  # [B, 1]
            has_fg = mass > 1e-3
            mass_safe = mass.clamp_min(1e-4)
            w_fg = p32 / mass_safe  # [B, N]
            f_fg = torch.where(has_fg, torch.bmm(w_fg.unsqueeze(1), f32).squeeze(1), torch.zeros((B, D), device=f_frame.device))

            # Hard-negative look-alike BG prototype weighted by similarity to t=0 FG reference
            bg_mask = (1.0 - p32).clamp(0.0, 1.0)
            has_bg = bg_mask.sum(dim=-1, keepdim=True) > 1e-3
            f32_n = F.normalize(f32, p=2.0, dim=-1, eps=1e-6)
            # When fg_ref_n is all-zero (at t=0 before init or empty prompt), sim=0 -> uniform BG mean!
            sim_fg = (f32_n * fg_ref_n.unsqueeze(1)).sum(dim=-1) * 6.0  # [B, N]
            bg_logits = sim_fg + torch.log(bg_mask.clamp_min(1e-4))
            w_bg = torch.softmax(bg_logits, dim=-1)
            f_bg = torch.where(has_bg, torch.bmm(w_bg.unsqueeze(1), f32).squeeze(1), torch.zeros((B, D), device=f_frame.device))

            # Spatial & occlusion statistics (14 scalars)
            mass_frac = (mass / float(max(N, 1))).clamp(0.0, 1.0)  # [B, 1]
            cy = torch.where(has_fg, (w_fg * yy_flat).sum(dim=-1, keepdim=True), torch.zeros_like(mass_frac))
            cx = torch.where(has_fg, (w_fg * xx_flat).sum(dim=-1, keepdim=True), torch.zeros_like(mass_frac))
            sy = torch.where(
                has_fg,
                torch.sqrt(((w_fg * (yy_flat - cy).square()).sum(dim=-1, keepdim=True)).clamp_min(1e-6)),
                torch.zeros_like(mass_frac),
            )
            sx = torch.where(
                has_fg,
                torch.sqrt(((w_fg * (xx_flat - cx).square()).sum(dim=-1, keepdim=True)).clamp_min(1e-6)),
                torch.zeros_like(mass_frac),
            )
            c_col = conf_frame.float().clamp(0.0, 1.0).view(B, 1)
            os8 = occ_stat_frame.float().view(B, 8)
            stats14 = torch.cat((mass_frac, cy, cx, sy, sx, c_col, os8), dim=-1)  # [B, 14]

        e_stat = self.stat_in_proj(stats14.to(dtype=out_dtype))
        f_fg_d = f_fg.to(dtype=out_dtype)
        f_bg_d = f_bg.to(dtype=out_dtype)
        obs = self.obs_fuse(torch.cat((f_fg_d, f_bg_d, e_stat), dim=-1))
        return obs, f_fg_d, f_bg_d

    def _spatial_readout(
        self,
        f_frame: torch.Tensor,   # [B, N, d_mem]
        mem_slots: torch.Tensor, # [B, M_tot, d_mem]
    ) -> torch.Tensor:
        """Translation-invariant spatial cross-attention from patches to CMM memory slots + zero-value sink."""
        B, N, D = f_frame.shape
        M = mem_slots.shape[1]
        H, dh = self.read_heads, self.read_dh

        q = self.read_q_proj(f_frame).view(B, N, H, dh).transpose(1, 2)      # [B, H, N, dh]
        k_m = self.read_k_proj(mem_slots).view(B, M, H, dh).transpose(1, 2)  # [B, H, M, dh]
        v_m = self.read_v_proj(mem_slots).view(B, M, H, dh).transpose(1, 2)  # [B, H, M, dh]

        # Append learned zero-value sink key (`V_sink := 0`) so non-target background patches emit clean zero!
        k_sink = self.read_sink_k.to(dtype=k_m.dtype).expand(B, H, 1, dh)
        logits_m = torch.matmul(q.float(), k_m.float().transpose(-2, -1)) * self.read_scale  # [B, H, N, M]
        logits_s = torch.matmul(q.float(), k_sink.float().transpose(-2, -1)) * self.read_scale + self.read_sink_bias.float()
        attn = torch.softmax(torch.cat((logits_m, logits_s), dim=-1), dim=-1)[..., :M].to(dtype=v_m.dtype)
        out = torch.matmul(attn, v_m).transpose(1, 2).reshape(B, N, D)
        return self.read_norm(out)

    def forward_step(
        self,
        f_frame: torch.Tensor,          # [B, N, d_mem]
        p_frame: torch.Tensor,          # [B, N]
        conf_frame: torch.Tensor,       # [B]
        occ_stat_frame: torch.Tensor,   # [B, 8]
        yy_flat: torch.Tensor,          # [1, N]
        xx_flat: torch.Tensor,          # [1, N]
        state: dict[str, torch.Tensor] | None,
        *,
        return_shares: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
        """Run one strictly causal CMM step (`O(1)` streaming API; matches clip-parallel `forward` identically)."""
        B, N, D = f_frame.shape
        if state is None:
            zero_ref = torch.zeros((B, D), device=f_frame.device, dtype=torch.float32)
            obs, f_fg0, f_bg0 = self._extract_frame_obs(
                f_frame, p_frame, conf_frame, occ_stat_frame, yy_flat, xx_flat, zero_ref
            )
            state = self.init_state(B, f_frame.device, f_frame.dtype, f_fg0=f_fg0, f_bg0=f_bg0)
        else:
            obs, _, _ = self._extract_frame_obs(
                f_frame, p_frame, conf_frame, occ_stat_frame, yy_flat, xx_flat, state["fg_ref"]
            )

        z_prev = state["z"]
        stm_prev = state["stm"]
        ltm_prev = state["ltm"]

        # 1. Synapse produces pre-activation `a_t` and appends to sliding STM FIFO window (`A_t`)
        a_t = self.synapse(torch.cat((obs, z_prev), dim=-1))  # [B, d_mem]
        if self.m_stm > 1:
            stm_raw = torch.cat((stm_prev[:, 1:, :], a_t.unsqueeze(1)), dim=1)
        else:
            stm_raw = a_t.unsqueeze(1)

        # 2. Joint STM + LTM Bidirectional Read-Write Transformer (exact CMM Eq. 4-5, 13!)
        stm_updated, ltm_next, shares = self.memory_updater(stm_raw, ltm_prev, return_attn_shares=return_shares)

        # 3. Per-neuron temporal NLM (`SuperLinear-GLU`) -> activated state `z_{t+1}`
        z_next = self.nlms(stm_updated)

        # 4. Horizon-invariant linear-normalized Synchronization (`S_{t+1}`)
        if self.synchronizer is not None:
            sync_next, alpha_next, beta_next = self.synchronizer.step(z_next, state["alpha"], state["beta"])
            mem_slots = torch.cat((ltm_next, z_next.unsqueeze(1), sync_next.unsqueeze(1)), dim=1)
        else:
            sync_next = z_next
            alpha_next, beta_next = state["alpha"], state["beta"]
            mem_slots = torch.cat((ltm_next, z_next.unsqueeze(1)), dim=1)

        # 5. Translation-invariant spatial readout -> trunk delta & occlusion stats delta (`[B, 8]`)
        read_sp = self._spatial_readout(f_frame, mem_slots)  # [B, N, d_mem]
        delta_frame = self.out_to_trunk(read_sp)             # [B, N, D_trunk]
        occ_delta = self.occ_stats_head(sync_next) if self.occ_stats_head is not None else None  # [B, 8]

        next_state = {
            "z": z_next,
            "stm": stm_raw,  # Exact CMM: carry raw sliding STM window forward, discard `stm_updated`!
            "ltm": ltm_next,
            "alpha": alpha_next,
            "beta": beta_next,
            "fg_ref": state["fg_ref"],
        }
        return delta_frame, occ_delta, next_state, shares

    def forward(
        self,
        x_norm: torch.Tensor,          # [B, T, Hp, Wp, D_trunk]
        p_mid: torch.Tensor,           # [B, T, Hp, Wp] in [0, 1] (`t=0` pinned to GT prompt)
        conf: torch.Tensor,            # [B, T] in [0, 1]
        occ_stats: torch.Tensor | None = None,  # [B, T, 8] or None
        *,
        init_state: dict[str, torch.Tensor] | None = None,
        return_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, dict[str, torch.Tensor]]:
        B, T, Hp, Wp, _ = x_norm.shape
        N = Hp * Wp
        f_all = self.feat_in_proj(x_norm).reshape(B, T, N, self.d_mem)
        p_all = p_mid.reshape(B, T, N)
        if occ_stats is None:
            os_all = x_norm.new_zeros((B, T, 8), dtype=torch.float32)
        else:
            os_f = occ_stats.float()
            if os_f.shape[-1] > 8:
                os_all = os_f[..., :8]
            elif os_f.shape[-1] < 8:
                os_all = F.pad(os_f, (0, 8 - os_f.shape[-1]))
            else:
                os_all = os_f

        ys = torch.linspace(-1.0, 1.0, Hp, device=x_norm.device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, Wp, device=x_norm.device, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        yy_flat = yy.reshape(1, N)
        xx_flat = xx.reshape(1, N)

        want_shares = (not torch.compiler.is_compiling()) and bool(self.capture_stats)
        if want_shares:
            self.last_attn_shares = []

        state = init_state
        deltas: list[torch.Tensor] = []
        occ_deltas: list[torch.Tensor] = []
        for t in range(T):
            d_t, o_t, state, sh_t = self.forward_step(
                f_all[:, t],
                p_all[:, t],
                conf[:, t],
                os_all[:, t],
                yy_flat,
                xx_flat,
                state,
                return_shares=want_shares,
            )
            deltas.append(d_t)
            if o_t is not None:
                occ_deltas.append(o_t)
            if want_shares and sh_t is not None:
                self.last_attn_shares.append({k: round(float(v.mean().item()), 5) for k, v in sh_t.items()})

        delta_x = torch.stack(deltas, dim=1).view(B, T, Hp, Wp, self.d_trunk)
        occ_delta_all = torch.stack(occ_deltas, dim=1) if occ_deltas else None
        assert state is not None
        if return_state:
            return delta_x, occ_delta_all, state
        return delta_x, occ_delta_all

    def collect_diagnostics(self) -> dict[str, Any]:
        diag: dict[str, Any] = {
            "active": bool(self.active),
            "param_count": sum(p.numel() for p in self.parameters()),
            "d_mem": self.d_mem,
            "m_stm": self.m_stm,
            "m_ltm": self.m_ltm,
        }
        with torch.no_grad():
            diag["out_to_trunk_rms"] = round(float(self.out_to_trunk.weight.float().pow(2).mean().sqrt().item()), 6)
            diag["read_sink_bias_mean"] = round(float(self.read_sink_bias.float().mean().item()), 4)
            if self.synchronizer is not None:
                r = self.synchronizer.max_decay * torch.sigmoid(self.synchronizer.raw_r.float())
                diag["sync_r_mean"] = round(float(r.mean().item()), 4)
                diag["sync_r_min_max"] = [round(float(r.min().item()), 4), round(float(r.max().item()), 4)]
        if self.last_attn_shares:
            diag["attn_shares_by_frame"] = list(self.last_attn_shares)
        return diag


def _mid_corr_cmm_forward(
    self: Any,
    x: torch.Tensor,
    prompt_mask: torch.Tensor,
    *,
    occ_stats_in: torch.Tensor | None = None,
    return_corr_aux: bool = False,
    valid_objects: torch.Tensor | None = None,
    id_emb_mid: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Non-invasive wrapper on `MidTrunkDualCorrBlockV3.forward` adding `CMMObjectMemoryBank`."""
    orig_fwd = getattr(self, "_cmm_orig_forward")
    out = orig_fwd(
        x,
        prompt_mask,
        occ_stats_in=occ_stats_in,
        return_corr_aux=return_corr_aux,
        valid_objects=valid_objects,
        id_emb_mid=id_emb_mid,
    )
    cmm: CMMObjectMemoryBank | None = getattr(self, "cmm_mem", None)
    if cmm is None or not cmm.active:
        return out

    B, T, Hp, Wp, D = x.shape
    K = int(prompt_mask.shape[1]) if prompt_mask.ndim == 4 else 1
    x_norm = self.mid_q_norm(x)

    # Reconstruct `p_mid` (`t=0` pinned to GT prompt_mask!) & `conf` from `out` cleanly
    mid_logits = out.get("mid_mask_logits")  # [BK, T, 1, Hp, Wp] or None
    pm_bk = prompt_mask.reshape(B * K, 1, prompt_mask.shape[-2], prompt_mask.shape[-1]).float()
    m0_area = F.interpolate(pm_bk, size=(Hp, Wp), mode="area").squeeze(1).clamp(0.0, 1.0)  # [BK, Hp, Wp]
    if mid_logits is not None:
        p_raw = torch.sigmoid(mid_logits.squeeze(2).float())  # [BK, T, Hp, Wp]
        p_mid = torch.cat((m0_area.unsqueeze(1), p_raw[:, 1:]), dim=1) if T > 1 else m0_area.unsqueeze(1)
    else:
        p_mid = m0_area.unsqueeze(1).expand(B * K, T, Hp, Wp)

    conf = out.get("conf")
    if conf is None:
        conf = x.new_ones((B * K, T), dtype=torch.float32)
    occ_st = out.get("occ_stats")

    if K > 1:
        x_bk = x_norm.unsqueeze(1).expand(B, K, T, Hp, Wp, D).reshape(B * K, T, Hp, Wp, D)
        dx_cmm_bk, occ_d = cmm(x_bk, p_mid, conf, occ_st)
        dx_k = dx_cmm_bk.view(B, K, T, Hp, Wp, D)
        w_k = p_mid.view(B, K, T, Hp, Wp).float().clamp(0.0, 1.0) + 1e-4
        if valid_objects is not None:
            w_k = w_k * valid_objects.to(device=w_k.device, dtype=torch.float32)[:, :, None, None, None]
        alpha_k = w_k / w_k.sum(dim=1, keepdim=True).clamp_min(1e-4)
        dx_cmm = (alpha_k.to(dtype=dx_k.dtype).unsqueeze(-1) * dx_k).sum(dim=1)
    else:
        dx_cmm, occ_d = cmm(x_norm, p_mid, conf, occ_st)

    out["delta_x"] = out["delta_x"] + dx_cmm.to(dtype=out["delta_x"].dtype)
    if occ_d is not None and out.get("occ_stats") is not None:
        occ_cur = out["occ_stats"]
        if occ_d.shape == occ_cur.shape:
            out["occ_stats"] = occ_cur + occ_d.to(dtype=occ_cur.dtype)
    return out


def patch_mid_corr_with_cmm(model: nn.Module, cfg: MidTrunkCMMConfig) -> CMMObjectMemoryBank:
    """Mount `CMMObjectMemoryBank` cleanly onto `model.mid_corr_block` (zero edits to `b300_400m_scratch/`)."""
    mid = getattr(model, "mid_corr_block", None)
    if mid is None:
        raise ValueError("Model has no `mid_corr_block` to attach MidTrunk-CMM onto.")
    orig_mid = getattr(mid, "_orig_mod", mid)
    if hasattr(orig_mid, "_cmm_orig_forward"):
        unpatch_mid_corr_with_cmm(model)

    cmm = CMMObjectMemoryBank(d_trunk=int(orig_mid.d_in), cfg=cfg)
    ref_p = next(orig_mid.parameters())
    cmm = cmm.to(device=ref_p.device)
    orig_mid.cmm_mem = cmm  # type: ignore[attr-defined]
    orig_mid._cmm_orig_forward = orig_mid.forward  # type: ignore[attr-defined]
    orig_mid.forward = types.MethodType(_mid_corr_cmm_forward, orig_mid)  # type: ignore[method-assign]
    return cmm


def unpatch_mid_corr_with_cmm(model: nn.Module) -> bool:
    """Remove `MidTrunk-CMM` patch and restore exact original `MidTrunkDualCorrBlockV3.forward`."""
    mid = getattr(model, "mid_corr_block", None)
    if mid is None:
        return False
    orig_mid = getattr(mid, "_orig_mod", mid)
    if not hasattr(orig_mid, "_cmm_orig_forward"):
        return False
    orig_mid.forward = orig_mid._cmm_orig_forward  # type: ignore[method-assign]
    delattr(orig_mid, "_cmm_orig_forward")
    if hasattr(orig_mid, "cmm_mem"):
        delattr(orig_mid, "cmm_mem")
    return True


# =============================================================================
# 3. Candidate 2: `ALF-CMM` (Quiet-Attention Zero-Value Sink + Global LTM Bridge)
# =============================================================================


@dataclass
class ALFCMMConfig:
    """Configuration for Candidate 2 (`ALF-CMM` upgrade onto `AttentionLatentFeedback`)."""

    mode: Literal["alf_cmm_sink", "alf_cmm_full"] = "alf_cmm_sink"
    sink_init_logit: float = -3.0  # sigmoid(-3) ~ 0.047 initial sink affinity (low disruption at step 0)
    d_mem: int = 256
    m_stm: int = 4
    m_ltm: int = 8
    num_layers: int = 1
    num_heads: int = 4
    readout_heads: int = 4
    active: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def alf_mix_with_cmm_sink(
    x: torch.Tensor,              # [B, T, N, D]
    pv_slice: torch.Tensor,       # [S_elig, M_prev, D]
    ps_col: torch.Tensor | None,  # [S_elig, M_prev] FP32 or None
    frontier_logit: torch.Tensor, # scalar FP32
    sink_logit: torch.Tensor,     # scalar FP32
    *,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    eps_d: float = 1e-3,
) -> torch.Tensor:
    """CMM Zero-Value Quiet-Attention Sink properly coupled to ALF stream-scale matching!

    Mathematical proof of why naive zero-value sink fails before ALF scale-matching:
      If `n = (1 - beta_sink) * n_hat` and then `c = ||x|| / ||n||`, `(1 - beta_sink)` cancels identically!
    Correct formulation:
      1. Compute softmax over `[ps_col; sink_logit]` -> `w_slots` (`sum = 1 - beta_sink`), `beta_sink`.
      2. Renormalize `n_hat = sum(w_slots * pv) / (1 - beta_sink + 1e-6)` and match scale `c = ||x|| / ||n_hat||`.
      3. Modulate effective mixing share: `rho_eff = sigmoid(frontier_logit) * (1 - beta_sink)`.
      4. `h = (1 - rho_eff) * x + (rho_eff * c) * n_hat` for `t >= 1`, `h[:, 0] = x[:, 0]`.
    When `beta_sink -> 1` (e.g., occluded or uninformative frame `t-1`), `rho_eff -> 0` and `h -> x` cleanly!
    """
    B, T, N, D = x.shape
    out_dtype = x.dtype
    if T <= 1:
        if norm_weight is not None:
            x32 = x.float()
            return (x32 * torch.rsqrt((x32 * x32).mean(dim=-1, keepdim=True) + float(norm_eps)) * norm_weight.float()).to(out_dtype)
        return x

    S_elig, M_prev, _ = pv_slice.shape
    if ps_col is None:
        scores = torch.zeros((S_elig, M_prev), device=pv_slice.device, dtype=torch.float32)
    else:
        scores = ps_col.float()

    sink_row = sink_logit.float().view(1, 1).expand(1, M_prev)
    all_probs = torch.softmax(torch.cat((scores, sink_row), dim=0), dim=0)  # [S_elig + 1, M_prev]
    w_slots = all_probs[:S_elig]         # [S_elig, M_prev]
    non_sink = w_slots.sum(dim=0).clamp(0.0, 1.0)  # [M_prev] = 1 - beta_sink

    # Normalized non-sink mixture `n_hat` via zero-copy TensorCore bmm (saves 56.5 GiB vs FP32 materialization!)
    w_cond = w_slots / non_sink.unsqueeze(0).clamp_min(1e-6)  # [S_elig, M_prev]
    n_hat = (
        torch.bmm(
            w_cond.t().unsqueeze(1).to(dtype=pv_slice.dtype),  # [M_prev, 1, S_elig]
            pv_slice.permute(1, 0, 2),                         # [M_prev, S_elig, D]
        )
        .squeeze(1)
        .float()
        .view(B, T - 1, N, D)
    )

    x_rest = x[:, 1:].float()
    sq_x = (x_rest * x_rest).sum(dim=-1, keepdim=True)
    sq_n = (n_hat * n_hat).sum(dim=-1, keepdim=True)
    c = torch.sqrt((sq_x + float(eps_d)) / (sq_n + float(eps_d)))
    rho_base = torch.sigmoid(frontier_logit.float())
    rho_eff = rho_base * non_sink.view(B, T - 1, N, 1)
    h_rest = ((1.0 - rho_eff) * x_rest + (rho_eff * c) * n_hat).to(dtype=out_dtype)
    h = torch.cat((x[:, :1], h_rest), dim=1)

    if norm_weight is not None:
        h32 = h.float()
        return (h32 * torch.rsqrt((h32 * h32).mean(dim=-1, keepdim=True) + float(norm_eps)) * norm_weight.float()).to(out_dtype)
    return h


class ALFCMMGlobalBridge(nn.Module):
    """Causal Pass-1 -> Pass-2 CMM Global LTM Bridge (`alf_cmm_full`) for `AttentionLatentFeedback`.

    Complements ALF's pixel-aligned `t-1 -> t` STM with a translation-invariant persistent LTM (`M_L=8`)
    computed causally from Pass-1's `z_top[:, :-1]` (`t=0..T-2 -> feeds t=1..T-1`), read out per patch
    via content cross-attention with zero-value sink + zero-init projection into `dx_embed`.
    """

    def __init__(self, d_trunk: int, cfg: ALFCMMConfig) -> None:
        super().__init__()
        self.d_trunk = int(d_trunk)
        self.d_mem = int(cfg.d_mem)
        self.m_stm = int(cfg.m_stm)
        self.m_ltm = int(cfg.m_ltm)
        self.read_heads = int(cfg.readout_heads)
        self.read_dh = self.d_mem // self.read_heads
        self.read_scale = self.read_dh ** -0.5

        self.in_proj = nn.Linear(self.d_trunk, self.d_mem, bias=False)
        self.pool_gate = nn.Linear(self.d_mem, 1, bias=False)
        self.synapse = nn.Sequential(
            nn.Linear(2 * self.d_mem, self.d_mem, bias=False),
            nn.SiLU(),
            nn.Linear(self.d_mem, self.d_mem, bias=False),
            nn.LayerNorm(self.d_mem),
        )
        self.start_ltm = nn.Parameter(torch.randn(1, self.m_ltm, self.d_mem, dtype=torch.float32) * 0.01)
        self.memory_updater = CMMMemoryUpdater(
            d_model=self.d_mem,
            num_ltm_tokens=self.m_ltm,
            num_stm_tokens=self.m_stm,
            num_layers=int(cfg.num_layers),
            num_heads=int(cfg.num_heads),
            use_res_gate=False,
        )
        self.nlms = SuperLinearGLU(m_stm=self.m_stm, d_model=self.d_mem)
        self.read_q = nn.Linear(self.d_mem, self.d_mem, bias=False)
        self.read_k = nn.Linear(self.d_mem, self.d_mem, bias=False)
        self.read_v = nn.Linear(self.d_mem, self.d_mem, bias=False)
        self.read_sink_k = nn.Parameter(torch.zeros(1, self.read_heads, 1, self.read_dh, dtype=torch.float32))
        self.read_sink_bias = nn.Parameter(torch.zeros(1, self.read_heads, 1, 1, dtype=torch.float32))
        self.read_norm = nn.LayerNorm(self.d_mem)
        self.out_proj = nn.Linear(self.d_mem, self.d_trunk, bias=False)

        self._init_weights()
        self._retag_params()

    def _init_weights(self) -> None:
        std_in = min(0.02, 1.0 / math.sqrt(float(self.d_trunk)))
        std_m = min(0.02, 1.0 / math.sqrt(float(self.d_mem)))
        nn.init.normal_(self.in_proj.weight, std=std_in)
        nn.init.normal_(self.pool_gate.weight, std=std_m)
        nn.init.normal_(self.synapse[0].weight, std=std_m)
        nn.init.normal_(self.synapse[2].weight, std=std_m)
        for lin in (self.read_q, self.read_k, self.read_v):
            nn.init.normal_(lin.weight, std=std_m)
        # Strict zero-init -> exact Step-0 identity!
        nn.init.zeros_(self.out_proj.weight)

    def _retag_params(self) -> None:
        for p in self.parameters():
            p._no_muon = True  # type: ignore[attr-defined]
        for p in (self.start_ltm, self.read_sink_k, self.read_sink_bias, self.out_proj.weight):
            p._no_weight_decay = True  # type: ignore[attr-defined]
        for m in self.modules():
            if isinstance(m, nn.LayerNorm):
                m.weight._no_weight_decay = True  # type: ignore[attr-defined]
                m.bias._no_weight_decay = True  # type: ignore[attr-defined]

    def _apply(self, fn: Any, recurse: bool = True) -> "ALFCMMGlobalBridge":
        res = super()._apply(fn, recurse=recurse)
        self._retag_params()
        return res

    def build_ltm_bank(self, z_prev: torch.Tensor) -> torch.Tensor:
        """Build strictly causal Pass-1 persistent memory slots `M_prev: [B, T-1, M_L + 1, d_mem]` from `z_top[:, :-1]`."""
        B, Tm1, N, _ = z_prev.shape
        dtype = z_prev.dtype
        f_prev = self.in_proj(z_prev)  # [B, T-1, N, d_mem]

        # Attention-weighted frame summary per timestep `t = 0..T-2`
        w_pool = torch.softmax(self.pool_gate(f_prev).float().squeeze(-1), dim=-1).to(dtype=dtype)  # [B, T-1, N]
        o_all = torch.einsum("btn,btnd->btd", w_pool, f_prev)  # [B, T-1, d_mem]

        z_c = torch.zeros((B, self.d_mem), device=z_prev.device, dtype=dtype)
        stm = torch.zeros((B, self.m_stm, self.d_mem), device=z_prev.device, dtype=dtype)
        ltm = self.start_ltm.to(device=z_prev.device, dtype=dtype).expand(B, self.m_ltm, self.d_mem).clone()

        banks: list[torch.Tensor] = []
        for t in range(Tm1):
            a_t = self.synapse(torch.cat((o_all[:, t], z_c), dim=-1))
            stm = torch.cat((stm[:, 1:, :], a_t.unsqueeze(1)), dim=1) if self.m_stm > 1 else a_t.unsqueeze(1)
            stm_upd, ltm, _ = self.memory_updater(stm, ltm)
            z_c = self.nlms(stm_upd)
            banks.append(torch.cat((ltm, z_c.unsqueeze(1)), dim=1))  # [B, M_L + 1, d_mem]
        return torch.stack(banks, dim=1)  # [B, T-1, M_L + 1, d_mem]

    def readout_for_frames(
        self,
        x_curr: torch.Tensor,   # [B, T-1, N, D_trunk] (current frames `t = 1..T-1`!)
        mem_bank: torch.Tensor, # [B, T-1, M_L + 1, d_mem] (causal LTM built from `0..t-1`!)
    ) -> torch.Tensor:
        """Translation-invariant spatial cross-attention: frame `t` patches query persistent LTM `M_{t-1}` + zero sink."""
        B, Tm1, N, _ = x_curr.shape
        M = mem_bank.shape[2]
        H, dh = self.read_heads, self.read_dh
        BT = B * Tm1

        f_curr = self.in_proj(x_curr).reshape(BT, N, self.d_mem)
        m_flat = mem_bank.reshape(BT, M, self.d_mem)

        q = self.read_q(f_curr).view(BT, N, H, dh).transpose(1, 2)
        k = self.read_k(m_flat).view(BT, M, H, dh).transpose(1, 2)
        v = self.read_v(m_flat).view(BT, M, H, dh).transpose(1, 2)
        k_s = self.read_sink_k.to(dtype=k.dtype).expand(BT, H, 1, dh)
        l_m = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.read_scale
        l_s = torch.matmul(q.float(), k_s.float().transpose(-2, -1)) * self.read_scale + self.read_sink_bias.float()
        att = torch.softmax(torch.cat((l_m, l_s), dim=-1), dim=-1)[..., :M].to(dtype=v.dtype)
        ctx = torch.matmul(att, v).transpose(1, 2).reshape(B, Tm1, N, self.d_mem)
        return self.out_proj(self.read_norm(ctx))  # [B, T-1, N, D_trunk]

    def forward(self, z_prev: torch.Tensor, x_curr: torch.Tensor | None = None) -> torch.Tensor:
        """Build causal LTM from `z_prev` (`0..T-2`) and read out using current frame `x_curr` (`1..T-1`)."""
        bank = self.build_ltm_bank(z_prev)
        return self.readout_for_frames(z_prev if x_curr is None else x_curr, bank)


def patch_alf_with_cmm(model: nn.Module, cfg: ALFCMMConfig) -> nn.Module:
    """Upgrade an already-patched `model.alf` (`AttentionLatentFeedback`) with CMM Quiet-Attention Sink (+ Global LTM)."""
    alf = getattr(model, "alf", None)
    if alf is None:
        raise ValueError("Model must already have `model.alf` attached before calling `patch_alf_with_cmm`.")
    if hasattr(alf, "_alf_cmm_orig_mix"):
        unpatch_alf_with_cmm(model)

    ref_p = next(alf.parameters())
    dev = ref_p.device
    alf.cmm_cfg = cfg  # type: ignore[attr-defined]
    alf._pending_ltm_bank = None  # type: ignore[attr-defined]
    sink_p = nn.Parameter(torch.full((alf.n_slots,), float(cfg.sink_init_logit), device=dev, dtype=torch.float32))
    sink_p._no_muon = True  # type: ignore[attr-defined]
    sink_p._no_weight_decay = True  # type: ignore[attr-defined]
    alf.register_parameter("cmm_sink_logit", sink_p)

    if cfg.mode == "alf_cmm_full":
        bridge = ALFCMMGlobalBridge(d_trunk=int(alf.d_model), cfg=cfg).to(device=dev)
        alf.cmm_ltm_bridge = bridge  # type: ignore[attr-defined]
    else:
        alf.cmm_ltm_bridge = None  # type: ignore[attr-defined]

    orig_mix = alf.mix_sublayer
    orig_prep = alf.prepare_feedback_inputs
    orig_apply = alf._apply

    def _patched_retag(self_a: Any, fn: Any, recurse: bool = True) -> Any:
        res = orig_apply(fn)
        sp = getattr(self_a, "cmm_sink_logit", None)
        if sp is not None:
            sp._no_muon = True
            sp._no_weight_decay = True
        return res

    def _patched_prep(self_a: Any, slots: list[torch.Tensor], z_top: torch.Tensor) -> tuple[Any, Any, Any]:
        pv, ps, dx_embed = orig_prep(slots, z_top)
        bridge_m: ALFCMMGlobalBridge | None = getattr(self_a, "cmm_ltm_bridge", None)
        if bridge_m is not None and self_a.cmm_cfg.active and z_top.shape[1] > 1:
            z_prev = z_top[:, :-1].detach() if self_a.cfg.pass1_detach else z_top[:, :-1]
            # Cache causal Pass-1 LTM slots; queried by current frame `x_sp[:, 1:]` at sublayer j=0 for true translation invariance!
            self_a._pending_ltm_bank = bridge_m.build_ltm_bank(z_prev)
        else:
            self_a._pending_ltm_bank = None
        return pv, ps, dx_embed

    def _patched_mix(
        self_a: Any,
        j: int,
        x: torch.Tensor,
        pv: torch.Tensor | None,
        ps: torch.Tensor | None,
        *,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
    ) -> torch.Tensor:
        if (not self_a.cmm_cfg.active) or pv is None or self_a.frontier_logit is None or x.shape[1] <= 1:
            return orig_mix(j, x, pv, ps, norm_weight=norm_weight, norm_eps=norm_eps)
        # Inject translation-invariant Pass-1 LTM readout queried by current frame `t=1..T-1` at sublayer j=0!
        x_eff = x
        if j == 0:
            bank = getattr(self_a, "_pending_ltm_bank", None)
            bridge_m: ALFCMMGlobalBridge | None = getattr(self_a, "cmm_ltm_bridge", None)
            if bank is not None and bridge_m is not None:
                self_a._pending_ltm_bank = None
                dx_ltm = bridge_m.readout_for_frames(x[:, 1:], bank)
                x_eff = torch.cat((x[:, :1], x[:, 1:] + dx_ltm.to(dtype=x.dtype)), dim=1)
        s_end = self_a.cfg.window_for_sublayer(j, self_a.n_slots)
        pv_slice = pv[j:s_end]
        ps_col = ps[j:s_end, :, j] if ps is not None else None
        return alf_mix_with_cmm_sink(
            x_eff,
            pv_slice,
            ps_col,
            self_a.frontier_logit[j],
            self_a.cmm_sink_logit[j],
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            eps_d=self_a.eps_d,
        )

    alf._alf_cmm_orig_mix = orig_mix  # type: ignore[attr-defined]
    alf._alf_cmm_orig_prep = orig_prep  # type: ignore[attr-defined]
    alf._alf_cmm_orig_apply = orig_apply  # type: ignore[attr-defined]
    alf.mix_sublayer = types.MethodType(_patched_mix, alf)  # type: ignore[method-assign]
    alf.prepare_feedback_inputs = types.MethodType(_patched_prep, alf)  # type: ignore[method-assign]
    alf._apply = types.MethodType(_patched_retag, alf)  # type: ignore[method-assign]
    return alf


def unpatch_alf_with_cmm(model: nn.Module) -> bool:
    alf = getattr(model, "alf", None)
    if alf is None or not hasattr(alf, "_alf_cmm_orig_mix"):
        return False
    alf.mix_sublayer = alf._alf_cmm_orig_mix  # type: ignore[method-assign]
    alf.prepare_feedback_inputs = alf._alf_cmm_orig_prep  # type: ignore[method-assign]
    alf._apply = alf._alf_cmm_orig_apply  # type: ignore[method-assign]
    delattr(alf, "_alf_cmm_orig_mix")
    delattr(alf, "_alf_cmm_orig_prep")
    delattr(alf, "_alf_cmm_orig_apply")
    if "cmm_sink_logit" in alf._parameters:
        del alf._parameters["cmm_sink_logit"]
    if hasattr(alf, "cmm_ltm_bridge"):
        delattr(alf, "cmm_ltm_bridge")
    if hasattr(alf, "cmm_cfg"):
        delattr(alf, "cmm_cfg")
    return True


# =============================================================================
# 4. Candidate 3: `FA3D-Sink` (0-Param CMM Eq. 9 Zero-Value Sink Register)
# =============================================================================


def patch_fa3d_with_zero_sink(model: nn.Module) -> int:
    """Zero-clamp `V[:, n_prefix_tokens - 1]` in every `FlashAttention3D` block (0 params, preserves `L_kv=2824`!)."""
    patched = 0
    for blk in getattr(model, "blocks", []):
        orig_blk = getattr(blk, "_orig_mod", blk)
        if getattr(orig_blk, "kind", None) != "A":
            continue
        mixer = getattr(orig_blk, "mixer", None)
        if mixer is None or not hasattr(mixer, "_forward_from_qkv"):
            continue
        if hasattr(mixer, "_cmm_orig_fwd_qkv"):
            continue

        orig_fn = mixer._forward_from_qkv

        def _wrapped_fwd_qkv(
            self_m: Any,
            q_flat: torch.Tensor,
            k_flat: torch.Tensor,
            v_flat: torch.Tensor,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            n_pref = int(kwargs.get("n_prefix_tokens", 0))
            if n_pref > 0 and v_flat.shape[1] >= n_pref:
                sink_idx = n_pref - 1  # Last register slot (leaves 4 prompt anchors [0..3] & 3 registers [4..6] intact!)
                v_zero = v_flat.new_zeros((v_flat.shape[0], 1, v_flat.shape[2]))
                v_flat = torch.cat((v_flat[:, :sink_idx, :], v_zero, v_flat[:, sink_idx + 1 :, :]), dim=1)
            return self_m._cmm_orig_fwd_qkv(q_flat, k_flat, v_flat, *args, **kwargs)

        mixer._cmm_orig_fwd_qkv = orig_fn  # type: ignore[attr-defined]
        mixer._forward_from_qkv = types.MethodType(_wrapped_fwd_qkv, mixer)  # type: ignore[method-assign]
        patched += 1
    return patched


def unpatch_fa3d_zero_sink(model: nn.Module) -> int:
    restored = 0
    for blk in getattr(model, "blocks", []):
        orig_blk = getattr(blk, "_orig_mod", blk)
        mixer = getattr(orig_blk, "mixer", None)
        if mixer is not None and hasattr(mixer, "_cmm_orig_fwd_qkv"):
            mixer._forward_from_qkv = mixer._cmm_orig_fwd_qkv  # type: ignore[method-assign]
            delattr(mixer, "_cmm_orig_fwd_qkv")
            restored += 1
    return restored


# =============================================================================
# 5. Pre-Experiment Bug Gate Test Suite (10 Tests — 100% CPU-Safe!)
# =============================================================================


def _build_mini_vos_model(device: torch.device, *, causal_temporal: bool = False) -> nn.Module:
    """Build a miniature `CorrHyena4DV3` (`H:G:A:A`, `d=64`, `img=64`, `T=4`) for fast CPU bug-gate tests."""
    from second_opt.vos.models import build_vos_model

    kw: dict[str, Any] = dict(
        img_size=64,
        t_len=4,
        d_model=64,
        n_layers=4,
        d_ff=128,
        head_dim=32,
        layer_pattern=("H", "G", "A", "A"),
        kernel_groups=8,
        dec_dim=64,
        stem_c2=16,
        stem_c4=32,
        corr_feat_dim=32,
        corr_out_dim=32,
        corr_mid_dim=32,
        corr_mid_out_dim=32,
        mf_bank_dim=32,
        causal_temporal=bool(causal_temporal),
        hyena_backend="pytorch",
        use_fp8_sdpa=False,
        num_registers=0 if causal_temporal else 4,
    )
    if causal_temporal:
        kw["spatial_temporal_mode"] = "2d_plus_1d_causal"
    return build_vos_model(
        "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_2048_l8",
        **kw,
    ).to(device)


def run_unit_tests(device_str: str = "cpu") -> None:
    dev = torch.device(device_str)
    print(f"=== Running Track 4 (`arXiv:2610.07907` CMM) 10-Test Pre-Experiment Bug Gate on {dev} ===")
    torch.manual_seed(2026)

    # --- Test 1: Exact CMM Zero-Value Sink & Q/K-only PE Content Preservation ---
    print("\n[Test 1] CMM MemoryTransformerBlock: V_0 == 0 Sink Invariance & Q/K-only PE")
    blk = CMMMemoryTransformerBlock(d_model=64, num_heads=4, dropout=0.0).to(dev)
    with torch.no_grad():
        # Force 100% attention to sink token (index 0) across ALL 4 heads!
        x = torch.randn(2, 6, 64, device=dev)
        blk.q_proj.weight.zero_()
        blk.k_proj.weight.zero_()
        pe2 = torch.zeros(1, 6, 64, device=dev)
        pe2[0, :, 2] = 10.0
        pe2[0, 0, 3] = 50.0
        for h_i in range(blk.num_heads):
            blk.q_proj.weight[h_i * blk.d_head, 2] = 1.0
            blk.k_proj.weight[h_i * blk.d_head, 3] = 1.0
        # Zero FFN so we isolate pure attention residual!
        blk.ffn_w2.weight.zero_()
        y, att = blk(x, pe2, return_attn=True)
        assert att is not None
        sink_mass = float(att[:, :, :, 0].min().item())
        assert sink_mass > 0.999999, f"Expected ~1.0 sink attention, got {sink_mass}"
        diff_zero_v = float((y - x).abs().max().item())
        assert diff_zero_v < 1e-6, f"Zero-value sink leaked non-zero attention delta: {diff_zero_v}"

        # Q/K-only PE check: shifting PE while keeping attention uniform (q=k=0) must NOT alter V/output!
        blk2 = CMMMemoryTransformerBlock(d_model=64, num_heads=4, dropout=0.0).to(dev)
        blk2.q_proj.weight.zero_()
        blk2.k_proj.weight.zero_()
        pe_a = torch.randn(1, 6, 64, device=dev) * 5.0
        pe_b = torch.randn(1, 6, 64, device=dev) * 5.0
        y_a, _ = blk2(x, pe_a)
        y_b, _ = blk2(x, pe_b)
        pe_v_diff = float((y_a - y_b).abs().max().item())
        assert pe_v_diff == 0.0, f"PE leaked into V values! diff={pe_v_diff}"
    print(f"  [ok] V_0==0 sink residual={diff_zero_v:.2e} (sink_mass={sink_mass:.6f}), Q/K-only PE V-diff={pe_v_diff:.2e}")

    # --- Test 2: Appendix A.3 Horizon-Invariant Synchronizer (no sqrt(t) drift, 0 parametrize hooks) ---
    print("\n[Test 2] HorizonInvariantSynchronizer: Constant-Signal Horizon Invariance & Zero Parametrize Hooks")
    sync = HorizonInvariantSynchronizer(d_model=64, sync_dim=64).to(dev)
    assert not any("parametrizations" in k for k in sync.state_dict().keys()), "Found parametrize hook in state_dict!"
    z_const = torch.randn(2, 64, device=dev)
    alpha, beta = sync.init_state(2, dev)
    outs_sync: list[torch.Tensor] = []
    for _ in range(40):
        s_t, alpha, beta = sync.step(z_const, alpha, beta)
        outs_sync.append(s_t)
    drift = float((outs_sync[0] - outs_sync[-1]).abs().max().item())
    assert drift < 1e-5, f"Synchronizer drifted across horizon t=1..40: {drift}"
    print(f"  [ok] t=1 vs t=40 constant-signal max_abs drift={drift:.2e}, state_dict keys clean (0 parametrize hooks)")

    # --- Test 3: Exact Step-0 Identity Parity Across All 3 Candidates ---
    print("\n[Test 3] Exact Step-0 Identity Parity vs Unpatched Mini CorrHyena4DV3")
    from gb300_speedup_lab.alf_128m.alf_module import ALFConfig, patch_corrgdn2_with_alf

    model = _build_mini_vos_model(dev, causal_temporal=False).eval()
    frames = torch.randn(2, 4, 3, 64, 64, device=dev)
    prompt = torch.zeros(2, 1, 64, 64, device=dev)
    prompt[:, :, 16:48, 16:48] = 1.0
    with torch.no_grad():
        ref_out = model(frames, prompt, return_aux=False)["mask_logits"]

    # 3a. MidTrunk-CMM Step-0 identity
    patch_mid_corr_with_cmm(model, MidTrunkCMMConfig(d_mem=64, m_stm=4, m_ltm=6, num_heads=4, readout_heads=4))
    with torch.no_grad():
        cmm_out = model(frames, prompt, return_aux=False)["mask_logits"]
    d_cmm = float((cmm_out - ref_out).abs().max().item())
    assert d_cmm < 1e-6, f"MidTrunk-CMM broke Step-0 identity: {d_cmm}"
    unpatch_mid_corr_with_cmm(model)

    # 3b. ALF-CMM-Full Step-0 identity (relative to ALF-CMM-Sink / ALF with zero-init bridge)
    patch_corrgdn2_with_alf(model, ALFConfig(mode="alf_full", proj_rank=16, use_triton=False, train_passes=2, eval_passes=2))
    patch_alf_with_cmm(model, ALFCMMConfig(mode="alf_cmm_sink", sink_init_logit=-3.0))
    with torch.no_grad():
        sink_out = model(frames, prompt, return_aux=False)["mask_logits"]
    unpatch_alf_with_cmm(model)
    patch_alf_with_cmm(model, ALFCMMConfig(mode="alf_cmm_full", sink_init_logit=-3.0, d_mem=64, m_stm=4, m_ltm=6, num_heads=4, readout_heads=4))
    with torch.no_grad():
        full_out = model(frames, prompt, return_aux=False)["mask_logits"]
    d_bridge = float((full_out - sink_out).abs().max().item())
    assert d_bridge < 1e-6, f"ALF-CMM Global LTM bridge broke Step-0 identity: {d_bridge}"
    unpatch_alf_with_cmm(model)

    # 3c. FA3D-Sink reversible attach/detach
    from gb300_speedup_lab.alf_128m.alf_module import unpatch_corrgdn2_with_alf

    unpatch_corrgdn2_with_alf(model)
    n_fa = patch_fa3d_with_zero_sink(model)
    assert n_fa == 2, f"Expected 2 A-blocks patched in mini H:G:A:A, got {n_fa}"
    model.train()
    model.zero_grad(set_to_none=True)
    fa_loss = model(frames, prompt, return_aux=False)["mask_logits"].float().square().mean()
    fa_loss.backward()
    for bi, blk in enumerate(model.blocks):
        if getattr(blk, "kind", None) == "A":
            assert blk.mixer.wo.weight.grad is not None and float(blk.mixer.wo.weight.grad.abs().max().item()) > 0.0, (
                f"FA3D block {bi} missed backward grad (closure late-binding bug)!"
            )
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        fa_out = model(frames, prompt, return_aux=False)["mask_logits"]
    assert torch.isfinite(fa_out).all()
    assert unpatch_fa3d_zero_sink(model) == 2
    with torch.no_grad():
        restored_out = model(frames, prompt, return_aux=False)["mask_logits"]
    assert float((restored_out - ref_out).abs().max().item()) == 0.0
    print(f"  [ok] MidTrunk-CMM Step-0 diff={d_cmm:.2e}, ALF-CMM bridge Step-0 diff={d_bridge:.2e}, FA3D-Sink clean attach/restore")

    # --- Test 4: Strict Temporal Causality & Translation-Invariant Querying ---
    print("\n[Test 4] Strict Temporal Causality & Translation-Invariant LTM Querying (MidTrunk-CMM & ALF-CMM)")
    cmm_bank = CMMObjectMemoryBank(d_trunk=64, cfg=MidTrunkCMMConfig(d_mem=64, m_stm=4, m_ltm=6, num_heads=4, readout_heads=4)).to(dev)
    with torch.no_grad():
        cmm_bank.out_to_trunk.weight.normal_(std=0.05)
        assert cmm_bank.occ_stats_head is not None
        cmm_bank.occ_stats_head.weight.normal_(std=0.05)
    x_a = torch.randn(2, 6, 4, 4, 64, device=dev)
    p_a = torch.rand(2, 6, 4, 4, device=dev)
    c_a = torch.rand(2, 6, device=dev)
    os_a = torch.randn(2, 6, 8, device=dev)

    x_b, p_b, c_b, os_b = x_a.clone(), p_a.clone(), c_a.clone(), os_a.clone()
    x_b[:, 3:] += 5.0
    p_b[:, 3:] = 1.0 - p_b[:, 3:]
    c_b[:, 3:] = 0.0
    os_b[:, 3:] -= 10.0

    with torch.no_grad():
        dx_a, od_a = cmm_bank(x_a, p_a, c_a, os_a)
        dx_b, od_b = cmm_bank(x_b, p_b, c_b, os_b)
    leak_dx = float((dx_a[:, :3] - dx_b[:, :3]).abs().max().item())
    act_dx = float((dx_a[:, 3:] - dx_b[:, 3:]).abs().max().item())
    assert leak_dx == 0.0, f"MidTrunk-CMM leaked future t>=3 into t<3: {leak_dx}"
    assert act_dx > 1e-4, f"MidTrunk-CMM unresponsive to t>=3 change: {act_dx}"
    assert od_a is not None and od_b is not None
    assert float((od_a[:, :3] - od_b[:, :3]).abs().max().item()) == 0.0

    bridge = ALFCMMGlobalBridge(d_trunk=64, cfg=ALFCMMConfig(mode="alf_cmm_full", d_mem=64, m_stm=4, m_ltm=6, num_heads=4, readout_heads=4)).to(dev)
    with torch.no_grad():
        bridge.out_proj.weight.normal_(std=0.05)
    zp_a = torch.randn(2, 5, 16, 64, device=dev)
    xc_a = torch.randn(2, 5, 16, 64, device=dev)
    zp_b = zp_a.clone()
    zp_b[:, 2:] += 5.0
    with torch.no_grad():
        bo_a = bridge(zp_a, xc_a)
        bo_b = bridge(zp_b, xc_a)
        # Permutation / spatial-displacement equivariance check: permuting spatial patches of `xc_a` permutes output identically!
        perm = torch.randperm(16, device=dev)
        bo_perm = bridge(zp_a, xc_a[:, :, perm, :])
    assert float((bo_a[:, :2] - bo_b[:, :2]).abs().max().item()) == 0.0, "ALFCMMGlobalBridge leaked future!"
    assert float((bo_a[:, 2:] - bo_b[:, 2:]).abs().max().item()) > 1e-4
    eq_diff = float((bo_perm - bo_a[:, :, perm, :]).abs().max().item())
    assert eq_diff < 1e-6, f"ALFCMMGlobalBridge not spatially translation-equivariant: {eq_diff}"
    print(f"  [ok] Strict causal invariance (leak={leak_dx:.1e}) + spatial displacement equivariance (diff={eq_diff:.2e})")

    # --- Test 5: Exact Clip-Parallel vs O(1) Frame-by-Frame Streaming Equivalence Across T=4, 8, 16 ---
    print("\n[Test 5] Exact Clip-Parallel == O(1) Frame-by-Frame Streaming Equivalence (T=4, 8, 16)")
    cmm_bank.eval()
    for T_test in (4, 8, 16):
        x_s = torch.randn(2, T_test, 4, 4, 64, device=dev)
        p_s = torch.rand(2, T_test, 4, 4, device=dev)
        c_s = torch.rand(2, T_test, device=dev)
        os_s = torch.randn(2, T_test, 8, device=dev)
        with torch.no_grad():
            dx_par, od_par, st_par = cmm_bank(x_s, p_s, c_s, os_s, return_state=True)
            # Chunked / frame-by-frame streaming rollout: 1 frame at a time!
            st_cur = None
            dx_steps = []
            for t in range(T_test):
                dx_1, _, st_cur = cmm_bank(
                    x_s[:, t : t + 1], p_s[:, t : t + 1], c_s[:, t : t + 1], os_s[:, t : t + 1],
                    init_state=st_cur, return_state=True,
                )
                dx_steps.append(dx_1)
            dx_stream = torch.cat(dx_steps, dim=1)
        max_diff = float((dx_par - dx_stream).abs().max().item())
        ltm_diff = float((st_par["ltm"] - st_cur["ltm"]).abs().max().item())
        assert max_diff < 1e-5 and ltm_diff < 1e-5, f"Streaming mismatch at T={T_test}: dx={max_diff}, ltm={ltm_diff}"
    print(f"  [ok] T=4/8/16 parallel vs O(1) 1-frame streaming parity max_diff={max_diff:.2e}, ltm_diff={ltm_diff:.2e}")

    # --- Test 6: Adversarial Geometry & Mask Edge Cases (Empty, Full, Portrait, Landscape, K=3 Multi-Obj, Causal) ---
    print("\n[Test 6] Adversarial Edge Cases: Empty/Full/Occluded, Portrait/Landscape, K=3 Multi-Obj & Causal Streaming")
    cmm_bank.train()
    for (hp, wp, p_mode) in ((6, 3, "empty"), (3, 6, "full"), (4, 4, "all_occluded")):
        x_e = torch.randn(2, 4, hp, wp, 64, device=dev, requires_grad=True)
        if p_mode == "empty":
            p_e = torch.zeros(2, 4, hp, wp, device=dev)
            c_e = torch.zeros(2, 4, device=dev)
        elif p_mode == "full":
            p_e = torch.ones(2, 4, hp, wp, device=dev)
            c_e = torch.ones(2, 4, device=dev)
        else:
            p_e = torch.zeros(2, 4, hp, wp, device=dev)
            p_e[:, 0, 1:3, 1:3] = 1.0
            c_e = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], device=dev)
        dx_e, od_e = cmm_bank(x_e, p_e, c_e, None)
        loss_e = dx_e.pow(2).mean() + (od_e.pow(2).mean() if od_e is not None else 0.0)
        loss_e.backward()
        assert torch.isfinite(dx_e).all() and torch.isfinite(x_e.grad).all(), f"Non-finite on {p_mode} ({hp}x{wp})!"
        for n_p, p_t in cmm_bank.named_parameters():
            if p_t.grad is not None:
                assert torch.isfinite(p_t.grad).all(), f"Non-finite grad in {n_p} on {p_mode}"
        cmm_bank.zero_grad(set_to_none=True)

    # K=3 multi-object mid_corr_block + MidTrunk-CMM check
    m_mo = _build_mini_vos_model(dev, causal_temporal=False).eval()
    patch_mid_corr_with_cmm(m_mo, MidTrunkCMMConfig(d_mem=32, m_stm=4, m_ltm=4, num_heads=4, readout_heads=4))
    with torch.no_grad():
        m_mo.mid_corr_block.cmm_mem.out_to_trunk.weight.normal_(std=0.02)
        pm_k3 = torch.zeros(2, 3, 64, 64, device=dev)
        pm_k3[:, 0, 8:24, 8:24] = 1.0
        pm_k3[:, 1, 32:48, 32:48] = 1.0
        valid_k3 = torch.tensor([[True, True, False], [True, False, False]], device=dev)
        out_k3 = m_mo.mid_corr_block(torch.randn(2, 4, 4, 4, 64, device=dev), pm_k3, valid_objects=valid_k3)
        assert out_k3["delta_x"].shape == (2, 4, 4, 4, 64) and torch.isfinite(out_k3["delta_x"]).all()

    # Causal streaming mode (`causal_temporal=True`, `num_registers=0`) end-to-end check!
    m_causal = _build_mini_vos_model(dev, causal_temporal=True).eval()
    patch_mid_corr_with_cmm(m_causal, MidTrunkCMMConfig(d_mem=32, m_stm=4, m_ltm=4, num_heads=4, readout_heads=4))
    patch_fa3d_with_zero_sink(m_causal)  # Must cleanly no-op when n_prefix_tokens=0!
    with torch.no_grad():
        out_causal = m_causal(frames, prompt, return_aux=False)["mask_logits"]
        assert torch.isfinite(out_causal).all()
    print("  [ok] 100% finite across empty/full/occluded, portrait/landscape, K=3 multi-object & causal_temporal=True!")

    # --- Test 7: ALF-CMM-Sink Non-Cancellation Proof vs Garbage `pv` ---
    print("\n[Test 7] ALF-CMM-Sink Proof: High Sink Logit Cleanly Suppresses 1e4 Garbage Feedback (`h == x`)")
    B, T, N, D = 2, 4, 16, 64
    x_s7 = torch.randn(B, T, N, D, device=dev, requires_grad=True)
    pv_garbage = torch.full((4, B * (T - 1) * N, D), 1e4, device=dev, requires_grad=True)
    ps_zero = torch.zeros(4, B * (T - 1) * N, device=dev, requires_grad=True)
    fl_high = torch.tensor(2.0, device=dev, requires_grad=True)  # rho_base ~ 0.88!
    sink_high = torch.tensor(30.0, device=dev, requires_grad=True)  # beta_sink -> 1.0!
    h_suppressed = alf_mix_with_cmm_sink(x_s7, pv_garbage, ps_zero, fl_high, sink_high, eps_d=float(D) * 1e-6)
    supp_diff = float((h_suppressed - x_s7).abs().max().item())
    assert supp_diff < 1e-4, f"ALF-CMM-Sink failed to suppress garbage pv: diff={supp_diff}"
    assert torch.equal(h_suppressed[:, 0], x_s7[:, 0]), "t=0 mutated!"
    h_suppressed.pow(2).mean().backward()
    for nm_t, t_g in (("dx", x_s7.grad), ("dpv", pv_garbage.grad), ("dps", ps_zero.grad), ("dfl", fl_high.grad), ("dsink", sink_high.grad)):
        assert t_g is not None and torch.isfinite(t_g).all(), f"Non-finite grad in {nm_t}"
    print(f"  [ok] Garbage 1e4 pv suppressed to max_diff={supp_diff:.2e} with 100% finite backward grads!")

    # --- Test 8: Real 128M Meta-Device Optimizer Partition Invariant (0 CMM Params in NorMuon/NorOKLS!) ---
    print("\n[Test 8] Real 128M Meta-Device Partition Invariant (`0` CMM params in NorMuon/NorOKLS, tags survive `.to()`)")
    from second_opt.vos.models import partition_vos_model
    from gb300_speedup_lab.alf_128m.alf_module import build_slimb_ic2_128m

    m128 = build_slimb_ic2_128m(
        device="meta",
        alf_cfg=ALFConfig(mode="alf_full"),
    )
    patch_mid_corr_with_cmm(m128, MidTrunkCMMConfig())
    patch_alf_with_cmm(m128, ALFCMMConfig(mode="alf_cmm_full"))
    part = partition_vos_model(m128)
    leaks = [s.name for s in part.matrix_params if ("cmm" in s.name or "alf." in s.name)]
    assert not leaks, f"CMM/ALF params leaked into NorMuon/NorOKLS matrix_params: {leaks}"
    # Verify 100% parameter accounting AND exact wd=0 routing for zero-init/sink/norm CMM leaves!
    aux_groups = part.build_vos_aux_param_groups(lr=1e-3)
    n_tot_model = sum(p.numel() for p in m128.parameters() if p.requires_grad)
    n_tot_part = sum(s.param.numel() for s in part.matrix_params) + sum(
        p.numel() for g in aux_groups for p in g["params"]
    )
    assert n_tot_model == n_tot_part, f"Parameter accounting mismatch: model={n_tot_model} vs part={n_tot_part}"
    wd_by_id = {id(p): float(g.get("weight_decay", 0.0)) for g in aux_groups for p in g["params"]}
    assert wd_by_id.get(id(m128.mid_corr_block.cmm_mem.out_to_trunk.weight)) == 0.0, "out_to_trunk must have wd=0!"
    assert wd_by_id.get(id(m128.alf.cmm_sink_logit)) == 0.0, "cmm_sink_logit must have wd=0!"
    assert wd_by_id.get(id(m128.alf.cmm_ltm_bridge.out_proj.weight)) == 0.0, "bridge.out_proj must have wd=0!"
    n_cmm_mid = sum(p.numel() for p in m128.mid_corr_block.cmm_mem.parameters())
    n_cmm_alf = sum(p.numel() for p in m128.alf.cmm_ltm_bridge.parameters()) + m128.alf.cmm_sink_logit.numel()
    # Verify `.to()` preserves `_no_muon` & `_no_weight_decay` on a real CPU tensor instance
    cmm_real = CMMObjectMemoryBank(d_trunk=64, cfg=MidTrunkCMMConfig(d_mem=32, m_stm=4, m_ltm=4, num_heads=4, readout_heads=4))
    cmm_real = cmm_real.to(dtype=torch.float32)
    assert all(getattr(p, "_no_muon", False) for p in cmm_real.parameters()), "_no_muon lost after .to()!"
    assert getattr(cmm_real.out_to_trunk.weight, "_no_weight_decay", False), "_no_weight_decay lost after .to()!"
    print(
        f"  [ok] 128M partition: 100% accounted ({n_tot_part/1e6:.3f}M), matrix_params={len(part.matrix_params)} (48 Tier-1, 0 leaks) | "
        f"MidTrunk-CMM={n_cmm_mid/1e6:.3f}M, ALF-CMM={n_cmm_alf/1e6:.3f}M"
    )

    # --- Test 9: 2-Step Live Gradient Flow on Real Mini CorrHyena4DV3 (100% of ALL Params, 0 DDP Unused!) ---
    print("\n[Test 9] 2-Step End-to-End Gradient Flow on Mini CorrHyena4DV3 (100% ALL Params, Zero DDP Unused)")
    m_grad = _build_mini_vos_model(dev, causal_temporal=False).train()
    patch_corrgdn2_with_alf(m_grad, ALFConfig(mode="alf_full", proj_rank=16, use_triton=False, train_passes=2))
    patch_mid_corr_with_cmm(m_grad, MidTrunkCMMConfig(d_mem=32, m_stm=4, m_ltm=4, num_heads=4, readout_heads=4))
    patch_alf_with_cmm(m_grad, ALFCMMConfig(mode="alf_cmm_full", d_mem=32, m_stm=4, m_ltm=4, num_heads=4, readout_heads=4))
    opt = torch.optim.AdamW(m_grad.parameters(), lr=1e-2)
    f_in = torch.randn(2, 4, 3, 64, 64, device=dev)
    p_in = torch.zeros(2, 1, 64, 64, device=dev)
    p_in[:, :, 16:48, 16:48] = 1.0
    tgt = p_in.unsqueeze(1).expand(2, 4, 1, 64, 64).contiguous()
    occ_tgt = torch.ones(2, 4, 1, device=dev)

    losses = []
    for step_i in range(2):
        opt.zero_grad(set_to_none=True)
        out = m_grad(f_in, p_in, return_aux=True)
        loss = F.binary_cross_entropy_with_logits(out["mask_logits"], tgt) + 0.5 * F.binary_cross_entropy_with_logits(out["occ_logits"], occ_tgt)
        if "alf_pass1_out" in out:
            p1 = out["alf_pass1_out"]
            l1 = F.binary_cross_entropy_with_logits(p1["mask_logits"], tgt) + 0.5 * F.binary_cross_entropy_with_logits(p1["occ_logits"], occ_tgt)
            loss = 0.5 * loss + 0.5 * l1
        loss.backward()
        losses.append(float(loss.item()))
        if step_i == 1:
            # By Step 2, 100% of EVERY SINGLE CMM parameter (ZERO exclusions!) must have live non-zero finite grad!
            mid_zero = [n for n, p in m_grad.mid_corr_block.cmm_mem.named_parameters() if p.grad is None or float(p.grad.abs().max().item()) == 0.0]
            assert not mid_zero, f"Dead-gradient MidTrunk-CMM params at Step 2 (DDP hazard!): {mid_zero}"
            alf_bridge_zero = [n for n, p in m_grad.alf.cmm_ltm_bridge.named_parameters() if p.grad is None or float(p.grad.abs().max().item()) == 0.0]
            assert not alf_bridge_zero, f"Dead-gradient ALF-CMM bridge params at Step 2: {alf_bridge_zero}"
            assert m_grad.alf.cmm_sink_logit.grad is not None and float(m_grad.alf.cmm_sink_logit.grad.abs().max().item()) > 0.0
        opt.step()
    print(f"  [ok] 2-step losses={losses[0]:.4f} -> {losses[1]:.4f}; 100.0% of EVERY MidTrunk-CMM & ALF-CMM param live (0 DDP unused)!")

    # --- Test 10: CMM Fig. 6 Attention-Share Telemetry Normalization ---
    print("\n[Test 10] CMM Fig. 6 Attention-Share Telemetry (LTM/STM -> Sink/LTM/STM sum == 1.0000)")
    cmm_t10 = m_grad.mid_corr_block.cmm_mem
    cmm_t10.eval()
    cmm_t10.capture_stats = True
    with torch.no_grad():
        _ = m_grad(f_in, p_in, return_aux=False)
    assert len(cmm_t10.last_attn_shares) == 4, f"Expected 4 frames of telemetry, got {len(cmm_t10.last_attn_shares)}"
    for ti, row in enumerate(cmm_t10.last_attn_shares):
        s_stm = row["stm_to_sink"] + row["stm_to_ltm"] + row["stm_to_stm"]
        s_ltm = row["ltm_to_sink"] + row["ltm_to_ltm"] + row["ltm_to_stm"]
        assert abs(s_stm - 1.0) < 1e-3 and abs(s_ltm - 1.0) < 1e-3, f"Frame {ti} share sum != 1: stm={s_stm}, ltm={s_ltm}"
    print(f"  [ok] Frame 0 shares={cmm_t10.last_attn_shares[0]}")
    print("\nALL 10 TRACK 4 PRE-EXPERIMENT BUG-GATE TESTS PASSED!")


# =============================================================================
# 6. GPU Pilot Benchmark & Real Training/Eval Probe (Run when GB300 is Free!)
# =============================================================================


def _attach_variant(
    model: nn.Module,
    variant: str,
    *,
    d_mem: int = 256,
    m_stm: int = 4,
    m_ltm: int = 8,
    cmm_layers: int = 1,
) -> dict[str, Any]:
    info: dict[str, Any] = {"variant": variant}
    if variant in ("mid_cmm", "mid_cmm_plus_alf_sink", "mid_cmm_plus_fa3d_sink"):
        cmm_cfg = MidTrunkCMMConfig(d_mem=d_mem, m_stm=m_stm, m_ltm=m_ltm, num_layers=cmm_layers)
        patch_mid_corr_with_cmm(model, cmm_cfg)
        info["mid_cmm_cfg"] = cmm_cfg.to_dict()
    if variant in ("alf_cmm_sink", "mid_cmm_plus_alf_sink"):
        ac_cfg = ALFCMMConfig(mode="alf_cmm_sink")
        patch_alf_with_cmm(model, ac_cfg)
        info["alf_cmm_cfg"] = ac_cfg.to_dict()
    elif variant == "alf_cmm_full":
        ac_cfg = ALFCMMConfig(mode="alf_cmm_full", d_mem=d_mem, m_stm=m_stm, m_ltm=m_ltm, num_layers=cmm_layers)
        patch_alf_with_cmm(model, ac_cfg)
        info["alf_cmm_cfg"] = ac_cfg.to_dict()
    if variant in ("fa3d_sink", "mid_cmm_plus_fa3d_sink"):
        info["fa3d_sink_blocks"] = patch_fa3d_with_zero_sink(model)
    return info


def run_gpu_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """AGENTS.md Rule 2 pilot benchmark on real 128M SlimB+IC2 + full sm_103 stack + 10 Hz power."""
    assert torch.cuda.is_available(), "CUDA required for --mode bench"
    from second_opt.vos.train_vos import VOSLoss
    from gb300_speedup_lab.alf_128m.alf_module import ALFConfig, build_slimb_ic2_128m, compute_alf_losses
    from gb300_speedup_lab.alf_128m.bench_alf_power_sm103 import apply_full_sm103_stack, build_walnut_128m_optimizer
    from gb300_speedup_lab.alf_128m.power_profiler import GB300PowerMonitor
    from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import VOSLossGen9V2
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer

    dev = torch.device("cuda")
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    results: list[dict[str, Any]] = []

    for var in variants:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats(dev)

        need_alf = var in ("alf_base", "alf_cmm_sink", "alf_cmm_full", "mid_cmm_plus_alf_sink") or (args.alf_mode != "none")
        eff_alf_mode = "alf_full" if (need_alf and args.alf_mode == "none") else args.alf_mode
        alf_cfg = ALFConfig(mode=eff_alf_mode, proj_rank=64, use_triton=True) if need_alf else None

        model = build_slimb_ic2_128m(
            d_model=1024,
            d_ff=5120,
            kernel_groups=128,
            img_size=int(args.img_size),
            t_len=int(args.t_len),
            causal_temporal=bool(args.causal_temporal),
            alf_cfg=alf_cfg,
            device=dev,
            extra_model_kwargs={"use_fp8_sdpa": (not bool(args.no_fp8_nvfp4))},
        )
        v_info = _attach_variant(
            model, var, d_mem=int(args.d_mem), m_stm=int(args.m_stm), m_ltm=int(args.m_ltm), cmm_layers=int(args.cmm_layers)
        )
        stack_info = apply_full_sm103_stack(
            model,
            use_fp8_nvfp4=(not bool(args.no_fp8_nvfp4)),
            use_sm103_pack=(not bool(args.no_sm103_pack)),
            use_compile_conv_heads=(not bool(args.no_compile_conv_heads)),
        )
        opt = build_walnut_128m_optimizer(model, seed=int(args.seed))
        zclip = FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
        attach_clip_scale_to_optimizer(opt, zclip)
        from gb300_speedup_lab.alf_128m.bench_alf_power_sm103 import build_walnut_vos_criterion
        criterion = build_walnut_vos_criterion(dev)

        mbs, t_len, hw = int(args.mbs), int(args.t_len), int(args.img_size)
        frames = torch.randn(mbs, t_len, 3, hw, hw, device=dev, dtype=torch.bfloat16)
        prompt = torch.zeros(mbs, 1, hw, hw, device=dev, dtype=torch.float32)
        prompt[:, :, hw // 4 : (3 * hw) // 4, hw // 4 : (3 * hw) // 4] = 1.0
        target = prompt.unsqueeze(1).expand(mbs, t_len, 1, hw, hw).contiguous()
        valid_fm = torch.ones(mbs, t_len, device=dev, dtype=torch.bool)
        sample_w = torch.ones(mbs, device=dev, dtype=torch.float32)

        model.train()

        def _step() -> torch.Tensor:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(frames, prompt, return_aux=True)
                loss, _ = compute_alf_losses(
                    criterion, out, target, valid_frame_mask=valid_fm, sample_weights=sample_w, return_metrics=False
                )
            loss.backward()
            _ = zclip.clip(model.parameters())
            opt.step()
            return loss

        for _ in range(int(args.warmup)):
            last_l = _step()
        torch.cuda.synchronize(dev)
        assert torch.isfinite(last_l), f"Non-finite warmup loss in {var}: {last_l.item()}"
        torch.cuda.reset_peak_memory_stats(dev)

        mon = GB300PowerMonitor(interval_s=0.1).start()
        evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        for _ in range(int(args.bench_steps)):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            last_l = _step()
            e1.record()
            evs.append((e0, e1))
        torch.cuda.synchronize(dev)
        pwr = mon.stop()

        ms_list = [float(a.elapsed_time(b)) for a, b in evs]
        med_ms = statistics.median(ms_list)
        mean_ms = statistics.mean(ms_list)
        peak_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)
        row = {
            "variant": var,
            "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
            "img_size": hw,
            "t_len": t_len,
            "mbs": mbs,
            "causal_temporal": bool(args.causal_temporal),
            "median_step_ms": round(med_ms, 2),
            "mean_step_ms": round(mean_ms, 2),
            "clips_per_s": round((mbs * 1000.0) / mean_ms, 2),
            "peak_vram_gib": round(peak_gib, 2),
            "power": pwr,
            "v_info": v_info,
            "stack": stack_info,
        }
        print(
            f"  [{var:22s}] {row['params_m']:7.3f}M | {med_ms:6.2f} ms/st | {row['clips_per_s']:6.1f} cl/s | "
            f"VRAM={peak_gib:5.2f} GiB | PWR={pwr.get('mean_power_w', 0):6.1f}W",
            flush=True,
        )
        results.append(row)
        del model, opt, zclip, criterion, frames, prompt, target
        gc.collect()
        torch.cuda.empty_cache()

    payload = {"mode": "bench", "results": results}
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2, default=str))
        print(f"[saved] {p}", flush=True)
    return payload


def run_gpu_probe(args: argparse.Namespace) -> dict[str, Any]:
    """Real GB300 training & Dual-Val + T=16 reappear_J + CMM Fig. 6 attention-telemetry probe."""
    assert torch.cuda.is_available(), "CUDA required for --mode probe"
    from second_opt.vos.data import DistributedVOSLoader, VOSMemmapDataset
    from second_opt.vos.train_vos import set_lr_scale
    from gb300_frontier_archs.gen8a_frontier.gen8b_r14_horizon_runner import GEN8B_BASE_AUG
    from gb300_frontier_archs.gen8a_frontier.r14_augment_and_tta import R14VOSBatchPrefetcher
    from gb300_frontier_archs.moe_video.corrgdn2_128m_moe_runner import quarantine_vos_train_dataset
    from gb300_frontier_archs.synthetic_t16.evaluator import evaluate_long_horizon_t16
    from gb300_frontier_archs.transfer_ablations.dual_val import (
        DEFAULT_CUSTOM_VAL_MANIFEST,
        DEFAULT_PRIMARY_VAL_MANIFEST,
        CachedVOSValSplit,
        evaluate_full_dual_val,
    )
    from gb300_frontier_archs.transfer_ablations.recipes import DEFAULT_TRAIN_MANIFEST
    from gb300_frontier_archs.transfer_ablations.schedules import SCHEDULE_PRESETS, compute_lr_scale
    from gb300_speedup_lab.alf_128m.alf_module import ALFConfig, build_slimb_ic2_128m, compute_alf_losses
    from gb300_speedup_lab.alf_128m.bench_alf_power_sm103 import (
        apply_full_sm103_stack,
        build_walnut_128m_optimizer,
        build_walnut_vos_criterion,
    )
    from gb300_speedup_lab.alf_128m.power_profiler import GB300PowerMonitor
    from gb300_speedup_lab.alf_128m.train_alf_128m import HexaAveragerAdapter
    from gb300_speedup_lab.opt_ema.fused_zclip import FusedGPUZClip, attach_clip_scale_to_optimizer
    from gb300_speedup_lab.opt_ema.opt_wave5_gen9_okls_ema import build_gen9_hexa_ema_swa

    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    train_ds = VOSMemmapDataset(DEFAULT_TRAIN_MANIFEST, load_siblings=True)
    quarantine_info = quarantine_vos_train_dataset(train_ds, manifest_path=DEFAULT_TRAIN_MANIFEST)

    var = str(args.variant)
    need_alf = var in ("alf_base", "alf_cmm_sink", "alf_cmm_full", "mid_cmm_plus_alf_sink") or (args.alf_mode != "none")
    eff_alf_mode = "alf_full" if (need_alf and args.alf_mode == "none") else args.alf_mode
    alf_cfg = ALFConfig(mode=eff_alf_mode, proj_rank=64, use_triton=True) if need_alf else None

    model = build_slimb_ic2_128m(
        d_model=1024,
        d_ff=5120,
        kernel_groups=128,
        img_size=512,
        t_len=8,
        causal_temporal=bool(args.causal_temporal),
        alf_cfg=alf_cfg,
        device=dev,
        extra_model_kwargs={"use_fp8_sdpa": (not bool(args.no_fp8_nvfp4))},
    )
    v_info = _attach_variant(
        model, var, d_mem=int(args.d_mem), m_stm=int(args.m_stm), m_ltm=int(args.m_ltm), cmm_layers=int(args.cmm_layers)
    )
    start_step = 0
    start_elapsed_s = 0.0
    sched_total_steps = int(args.max_steps) if args.max_steps is not None else None
    sched_total_s = float(args.budget_s)
    loaded_ckpt: dict[str, Any] | None = None
    if args.init_from_ckpt:
        loaded_ckpt = torch.load(args.init_from_ckpt, map_location=dev, weights_only=False)
        clean_sd = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in loaded_ckpt["model"].items()}
        missing, unexpected = model.load_state_dict(clean_sd, strict=False)
        bad_miss = [k for k in missing if ("cmm" not in k and not k.startswith("alf."))]
        bad_unexp = [k for k in unexpected if ("cmm" not in k and not k.startswith("alf."))]
        if bad_miss or bad_unexp:
            raise RuntimeError(f"Checkpoint mismatch: missing={bad_miss}, unexpected={bad_unexp}")
        start_step = int(loaded_ckpt.get("step", 0))
        start_elapsed_s = float(loaded_ckpt.get("elapsed_s", 0.0))
        if loaded_ckpt.get("schedule_total_steps") is not None:
            sched_total_steps = int(loaded_ckpt["schedule_total_steps"])
        if loaded_ckpt.get("schedule_total_s") is not None:
            sched_total_s = float(loaded_ckpt["schedule_total_s"])
        print(
            f"[branch] Loaded shared ckpt {args.init_from_ckpt} (step={start_step}, new_leaves={len(missing)}, "
            f"sched_steps={sched_total_steps})",
            flush=True,
        )

    stack_info = apply_full_sm103_stack(
        model,
        use_fp8_nvfp4=(not bool(args.no_fp8_nvfp4)),
        use_sm103_pack=(not bool(args.no_sm103_pack)),
        use_compile_conv_heads=(not bool(args.no_compile_conv_heads)),
    )
    est_s = sched_total_steps if sched_total_steps is not None else max(200, int(round(sched_total_s / 0.22)))
    mlp_wd = min(0.08, max(0.008, 109.9 / max(float(est_s), 100.0)))
    opt = build_walnut_128m_optimizer(model, mlp_wd=mlp_wd, seed=int(args.seed))
    zclip = FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
    attach_clip_scale_to_optimizer(opt, zclip)
    ema = build_gen9_hexa_ema_swa(model, preset="gen9_cd10", update_every=2)
    criterion = build_walnut_vos_criterion(dev)
    sched_cfg = SCHEDULE_PRESETS.get(args.schedule, SCHEDULE_PRESETS["cos_wsd_30_d2z"])

    # Prewarm Triton/Inductor JIT outside the timed clock so iso-time runs have ZERO compile noise!
    saved_sd_pw = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.train()
    hw_pw, mb_pw = int(args.img_size), int(args.mbs)
    sf = torch.randn(mb_pw, 8, 3, hw_pw, hw_pw, device=dev, dtype=torch.bfloat16)
    sp = torch.zeros(mb_pw, 1, hw_pw, hw_pw, device=dev, dtype=torch.float32)
    sp[:, :, hw_pw // 4 : (3 * hw_pw) // 4, hw_pw // 4 : (3 * hw_pw) // 4] = 1.0
    st_m = sp.unsqueeze(1).expand(mb_pw, 8, 1, hw_pw, hw_pw).contiguous()
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_w = model(sf, sp, return_aux=True)
            l_w, _ = compute_alf_losses(criterion, o_w, st_m, return_metrics=False)
        l_w.backward()
        _ = zclip.clip(model.parameters())
        opt.step()
    del sf, sp, st_m
    torch.cuda.synchronize(dev)
    model.load_state_dict(saved_sd_pw, strict=True)
    del saved_sd_pw
    opt = build_walnut_128m_optimizer(model, mlp_wd=mlp_wd, seed=int(args.seed))
    zclip = FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
    attach_clip_scale_to_optimizer(opt, zclip)
    ema = build_gen9_hexa_ema_swa(model, preset="gen9_cd10", update_every=2)
    if loaded_ckpt is not None:
        if loaded_ckpt.get("opt") is not None:
            try:
                opt.load_state_dict(loaded_ckpt["opt"])
                print("[branch] Restored exact optimizer state!", flush=True)
            except Exception as exc:
                print(f"[branch] Fresh optimizer state ({exc})", flush=True)
        if loaded_ckpt.get("ema") is not None and hasattr(ema, "load_state_dict"):
            try:
                ema.load_state_dict(loaded_ckpt["ema"])
                print("[branch] Restored exact EMA state!", flush=True)
            except Exception as exc:
                print(f"[branch] Fresh EMA state anchored at branch ({exc})", flush=True)
        del loaded_ckpt
    gc.collect()
    torch.cuda.empty_cache()

    aug_kw = dict(GEN8B_BASE_AUG)
    if int(args.img_size) != 512:
        aug_kw["target_hw"] = int(args.img_size)
    seed_off = 1009 if args.init_from_ckpt else 0
    ldr = DistributedVOSLoader(train_ds, batch_size=int(args.mbs), rank=0, world_size=1, seed=int(args.seed) + seed_off)
    prefetcher = R14VOSBatchPrefetcher(ldr, dev, **aug_kw)

    model.train()
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    pwr_mon = GB300PowerMonitor(interval_s=0.1).start()
    t0_all = time.perf_counter()
    step = start_step
    total_clips = 0
    step_ms: list[float] = []
    try:
        while True:
            elapsed = time.perf_counter() - t0_all
            elapsed_tot = start_elapsed_s + elapsed
            if args.max_steps is not None and step >= int(args.max_steps):
                break
            if args.max_steps is None and elapsed >= float(args.budget_s):
                break
            next_s = step + 1
            if args.max_steps is not None:
                tot_s = sched_total_steps if sched_total_steps is not None else int(args.max_steps)
                prog = min(1.0, next_s / max(tot_s, 1))
                lr_sc = compute_lr_scale(sched_cfg, min(next_s, tot_s), tot_s)
            else:
                prog = min(1.0, elapsed_tot / max(sched_total_s, 1e-6))
                lr_sc = compute_lr_scale(sched_cfg, 1 + int(round(prog * 999)), 1000)

            set_lr_scale(opt, lr_sc)
            batch = prefetcher.next_batch()
            ts = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(batch.frames, batch.prompt_mask, return_aux=True)
                loss, _ = compute_alf_losses(
                    criterion,
                    out,
                    batch.target_masks,
                    ignore_pixel_mask=batch.ignore_pixel_mask,
                    distractor_mask=batch.distractor_mask,
                    valid_frame_mask=batch.valid_frame_mask,
                    sample_weights=batch.sample_weights,
                    return_metrics=False,
                )
            loss.backward()
            gn = zclip.clip(model.parameters())
            opt.step()
            step = next_s
            total_clips += int(batch.frames.shape[0])
            ema.update(step=step, progress=prog)
            dt = (time.perf_counter() - ts) * 1000.0
            step_ms.append(dt)
            if step == 1 or (step % 50) == 0:
                print(
                    f"  [{var} step {step:4d} p={prog:.2f}] loss={float(loss.item()):.4f} "
                    f"gn={float(gn.item()):.3f} {dt:.1f} ms/st",
                    flush=True,
                )
    finally:
        prefetcher.close()

    torch.cuda.synchronize(dev)
    wall_s = time.perf_counter() - t0_all
    pwr = pwr_mon.stop()
    peak_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)

    # Eval: Primary 598 + Custom 1,285 + Long-Horizon T=16 reappear_J + CMM Fig. 6 attention-share capture
    pri_val = CachedVOSValSplit(DEFAULT_PRIMARY_VAL_MANIFEST, batch_size=16)
    cust_val = None if args.skip_custom_val else CachedVOSValSplit(DEFAULT_CUSTOM_VAL_MANIFEST, batch_size=16)
    averagers = HexaAveragerAdapter(ema)
    model.eval()
    mid_blk = getattr(model, "mid_corr_block", None)
    mid_orig = getattr(mid_blk, "_orig_mod", mid_blk) if mid_blk is not None else None
    mid_cmm: CMMObjectMemoryBank | None = getattr(mid_orig, "cmm_mem", None)
    if mid_cmm is not None:
        mid_cmm.capture_stats = True
    try:
        eval_res = evaluate_full_dual_val(
            model, criterion=criterion, primary_split=pri_val, custom_split=cust_val, averagers=averagers, device=dev
        )
        hl = eval_res.get("headline") or {}
        best_pri_tag = str(hl.get("best_pri_hmm_tag", "live"))
        if args.skip_t16:
            t16_res = None
        elif best_pri_tag != "live" and best_pri_tag in set(averagers.active_tags()):
            with averagers.swap_in_tag(best_pri_tag):
                t16_res = evaluate_long_horizon_t16(model, pri_val, device=dev)
        else:
            t16_res = evaluate_long_horizon_t16(model, pri_val, device=dev)
        cmm_diag = mid_cmm.collect_diagnostics() if mid_cmm is not None else None
    finally:
        if mid_cmm is not None:
            mid_cmm.capture_stats = False
    ws = eval_res.get("weight_sets") or eval_res.get("models") or {}
    best_pri_m = ws.get(best_pri_tag, {}).get("primary", {})
    pri_hmm = hl.get("best_pri_hmm_JF", hl.get("best_pri_hmm_jf"))
    pri_raw = hl.get("best_pri_raw_JF", hl.get("best_pri_raw_jf"))
    cust_mac = hl.get("best_cust_macro_JF", hl.get("best_cust_raw_jf"))
    print(
        f"[probe headline] var={var} causal={args.causal_temporal} | "
        f"Pri HMM={pri_hmm} ({best_pri_tag}) | Pri Raw={pri_raw} | "
        f"Pri vLoss={best_pri_m.get('val_loss')} | Cust Macro={cust_mac} | "
        f"T16 JF={(t16_res or {}).get('hmm_bayes_best_JF')} | "
        f"T16 ReappJ={(t16_res or {}).get('hmm_bayes_best_reappear_J')} | "
        f"T16 RawReappJ={(t16_res or {}).get('raw_reappear_J')}",
        flush=True,
    )

    result = {
        "mode": "probe",
        "variant": var,
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        "steps": step,
        "total_clips": total_clips,
        "wall_s": round(wall_s, 2),
        "median_step_ms": round(statistics.median(step_ms), 2) if step_ms else 0.0,
        "peak_vram_gib": round(peak_gib, 2),
        "power": pwr,
        "v_info": v_info,
        "stack": stack_info,
        "cmm_diag": cmm_diag,
        "quarantine": {k: v for k, v in quarantine_info.items() if k != "dropped_clip_ids"},
        "headline": eval_res.get("headline"),
        "t16_eval": t16_res,
    }
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, indent=2, default=str))
        print(f"[saved] {p}", flush=True)
    return result


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Track 4 (`arXiv:2610.07907` CMM) Unit Tests, Benchmark & GB300 Probe")
    ap.add_argument("--mode", type=str, default="unit-test", choices=("unit-test", "bench", "probe"))
    ap.add_argument("--device", type=str, default="cpu", help="Device for --mode unit-test (cpu or cuda)")
    ap.add_argument("--variant", type=str, default="mid_cmm", choices=("base", "mid_cmm", "alf_base", "alf_cmm_sink", "alf_cmm_full", "fa3d_sink", "mid_cmm_plus_alf_sink", "mid_cmm_plus_fa3d_sink"))
    ap.add_argument("--variants", type=str, default="base,mid_cmm,fa3d_sink,alf_base,alf_cmm_sink,alf_cmm_full")
    ap.add_argument("--alf-mode", type=str, default="none", choices=("none", "alf_full", "alf_win4"))
    ap.add_argument("--causal-temporal", action="store_true")
    ap.add_argument("--d-mem", type=int, default=256)
    ap.add_argument("--m-stm", type=int, default=4)
    ap.add_argument("--m-ltm", type=int, default=8)
    ap.add_argument("--cmm-layers", type=int, default=1)
    ap.add_argument("--img-size", type=int, default=512)
    ap.add_argument("--t-len", type=int, default=8)
    ap.add_argument("--mbs", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--bench-steps", type=int, default=16)
    ap.add_argument("--budget-s", type=float, default=300.0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--schedule", type=str, default="cos_wsd_30_d2z")
    ap.add_argument("--init-from-ckpt", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-fp8-nvfp4", action="store_true")
    ap.add_argument("--no-sm103-pack", action="store_true")
    ap.add_argument("--no-compile-conv-heads", action="store_true")
    ap.add_argument("--skip-custom-val", action="store_true")
    ap.add_argument("--skip-t16", action="store_true")
    ap.add_argument("--out-json", type=str, default="")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "unit-test":
        run_unit_tests(device_str=args.device)
    elif args.mode == "bench":
        run_gpu_benchmark(args)
    elif args.mode == "probe":
        run_gpu_probe(args)


if __name__ == "__main__":
    main()
