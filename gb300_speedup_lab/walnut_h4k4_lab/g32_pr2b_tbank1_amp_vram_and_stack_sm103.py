"""G32 TBank1 for PR-2B and PR-2C. Install after the trunk waves, before DDP/compile.

PR-2C uses its native descriptor normalization, attention precision and
weighted writer loss. Its carry path checks immutable anchors after blending
negative descriptors using device tensors. PR-2B keeps the G31 queue kernel.

The class defaults enable BF16 projections under BF16 AMP and non-reentrant
checkpointing of BF16 trunk tap projections and CompIC2 refinement in training.
The midpoint residual follows the trunk dtype. Fresh installs use G29 Hyena
and G30 attention quantization. Preinstalled G30 is left intact. Uninstall in
reverse order. No model parameters, optimizer references or state-dict keys
change. In mixed-precision AOT
training, set torch._functorch.config.backward_pass_autocast to "off" when
backward runs outside autocast, as in both benchmark workers.

Run --audit for offline sm_103a assembly, or --bench for paired Phase 1
sequential-carry runs in separate processes.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import subprocess
import sys
import threading
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

if not __package__:
    # Direct CLI workers must share the same operator registrations as -m.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gb300_speedup_lab.walnut_h4k4_lab import g31_pr2b_tbank1_sm103 as base
from gb300_speedup_lab.walnut_h4k4_lab.g31_pr2b_tbank1_sm103 import (
    _autocast,
    _can_launch_peak,
    _choose,
    _clean,
    _cuda,
    _fifo,
    _fifo_indices,
    _long_write,
    _matmul_inputs,
    _negative_step,
    _peak_torch,
    _pool,
    _put,
    _refine,
    _replay_active,
    _scores,
    _slots,
    _spatial_peak,
    _valid_max,
    triton,
)

try:
    import second_opt.vos.object_bank_v1 as _bank
except ModuleNotFoundError as exc:
    if exc.name not in ("second_opt", "second_opt.vos", "second_opt.vos.object_bank_v1"):
        raise
    _bank = None


def _upstream(owner, key):
    # G31 may have been installed before this module was imported.
    for target, name, original, _ in base._patches:
        if target is owner and name == key:
            return original
    return getattr(owner, key)


_PR2C = hasattr(_bank, "_valid_descriptor")
if _PR2C:
    _unit = _upstream(_bank, "_safe_l2_norm_fp32")
    _valid_descriptor = _bank._valid_descriptor
    _sink_attention = _upstream(_bank.RevisedTBank1MidBranch, "_safe_sink_cross_attention")
    # Keep PR-2C's weighted, void-aware loss and packed DDP reduction intact.
    compute_objbank_writer_aux_loss = _upstream(_bank, "compute_objbank_writer_aux_loss")
else:
    _unit = base._unit
    compute_objbank_writer_aux_loss = base.compute_objbank_writer_aux_loss

if triton is not None:
    import triton.language as tl

    # Reuse the G31 queue kernel with boolean broadcast/tail masks.
    _drm_kernel = base._drm_kernel
    _decoder_kernel = base._decoder_kernel
    _propagating_max = base._propagating_max

    @triton.jit
    def _peak_kernel(
        X,
        Valid,
        W,
        Y,
        G,
        DX,
        L,
        M,
        WEIGHTED: tl.constexpr,
        BACKWARD: tl.constexpr,
        WIDTH: tl.constexpr,
    ):
        # One warp-sized group of slots per row. A program owns all the
        # derivatives of a row, including ties between identical prototypes.
        row = tl.program_id(0) * 8 + tl.arange(0, 8)
        col = tl.arange(0, WIDTH)
        b = tl.program_id(1)
        bank = b * M + col
        offsets = (b * L + row[:, None]) * M + col[None, :]
        mask = (row[:, None] < L) & (col[None, :] < M)
        x = tl.load(X + offsets, mask, 0.0)
        valid = tl.load(Valid + bank, col < M, 0).to(tl.int1)
        score = _propagating_max(-1.0, tl.minimum(1.0, x, propagate_nan=tl.PropagateNan.ALL))
        if WEIGHTED:
            w = tl.load(W + bank, col < M, 0.0)
            score = score * w[None, :]
        score = tl.where(valid[None, :], score, -2.0)
        out = b * L + row
        if BACKWARD:
            y = tl.load(Y + out, row < L, 0.0)
            g = tl.load(G + out, row < L, 0.0)
            hit = score == y[:, None]
            count = tl.sum(hit.to(tl.int32), 1)
            # A NaN maximum has no ties. Keep the native division by zero.
            share = tl.div_rn(g, count.to(tl.float32))
            # amax multiplies by the tie mask before where clears invalid
            # slots. A valid miss must preserve inf * 0 = NaN.
            dx = tl.where(valid[None, :], share[:, None] * hit.to(tl.float32), 0.0)
            if WEIGHTED:
                dx = dx * w[None, :]
            tl.store(DX + offsets, tl.where((x >= -1.0) & (x <= 1.0), dx, 0.0), mask)
        else:
            best = tl.reduce(score, 1, _propagating_max)
            tl.store(Y + out, tl.where(best == -2.0, 0.0, best), row < L)

    @triton.jit
    def _dots_kernel(A, B, Out, T, P, D, AB, AT, AP, AD, BB, BT, BP, BD):
        # One warp per pair. Broadcast dimensions have stride zero, so the
        # prompt/part banks need neither expansion copies nor pointer arrays.
        row = tl.program_id(0)
        part = row % P
        frame = (row // P) % T
        obj = (row // P) // T
        # Slices can span more storage than their logical element count.
        obj = obj.to(tl.int64)
        frame = frame.to(tl.int64)
        part = part.to(tl.int64)
        a = A + obj * AB + frame * AT + part * AP
        b = B + obj * BB + frame * BT + part * BP
        if D == 8:
            # Fold two groups of four, then add adjacent pairs. Padding a
            # short dot to 128 lanes can change the decision at the 0.80 cap.
            col = tl.arange(0, 4).to(tl.int64)
            lo = tl.load(a + col * AD) * tl.load(b + col * BD)
            pair = tl.fma(tl.load(a + (col + 4) * AD), tl.load(b + (col + 4) * BD), lo)
            even, odd = tl.split(tl.reshape(pair, (2, 2)))
            tl.store(Out + row, tl.sum(even + odd, 0))
            return
        acc = tl.full((128,), 0.0, tl.float32)
        for start in range(0, tl.cast(D, tl.int64), 128):
            col = start + tl.arange(0, 128)
            x = tl.load(a + col * AD, col < D, 0.0)
            y = tl.load(b + col * BD, col < D, 0.0)
            acc += x * y
        tl.store(Out + row, tl.sum(acc, 0))


def _launch_peak(x, valid, weights, y, grad=None):
    b, length, slots = x.shape
    if valid.shape != (b, slots) or valid.device != x.device or valid.dtype != torch.bool:
        raise ValueError("Expected a matching Boolean bank mask")
    if weights is not None and (weights.shape != valid.shape or weights.device != x.device):
        raise ValueError("Expected one weight per slot")
    if grad is not None and (
        grad.shape != y.shape or y.shape != (b, length) or grad.device != x.device or y.device != x.device
    ):
        raise ValueError("Expected one value and gradient per query")
    dx = torch.empty_like(x, memory_format=torch.contiguous_format) if grad is not None else None
    with torch.cuda.device(x.device):
        _peak_kernel[(triton.cdiv(length, 8), b)](
            x.contiguous(),
            valid.contiguous(),
            weights.contiguous() if weights is not None else y,
            y,
            grad.contiguous() if grad is not None else y,
            dx if dx is not None else y,
            length,
            slots,
            weights is not None,
            grad is not None,
            max(16, triton.next_power_of_2(slots)),
            num_warps=1,
        )
    return dx


@torch.library.custom_op("g32_tbank1::peak", mutates_args=())
def _peak(x: Tensor, valid: Tensor, weights: Tensor | None) -> Tensor:
    if _can_launch_peak(x, weights):
        y = x.new_empty(x.shape[:-1])
        _launch_peak(x, valid, weights, y)
        return y
    return _peak_torch(x, valid, weights)


@_peak.register_fake
def _peak_fake(x, valid, weights):
    dtype = x.dtype if weights is None else torch.result_type(x, weights)
    return x.new_empty(x.shape[:-1], dtype=dtype)


def _split_grad(x, valid, weights, y, g):
    mask = _scores(x, valid, weights) == y[..., None]
    share = g / mask.sum(-1)
    return torch.where(valid[:, None], share[..., None] * mask, 0.0)


@torch.library.custom_op("g32_tbank1::peak_grad", mutates_args=())
def _peak_grad(x: Tensor, valid: Tensor, weights: Tensor | None, y: Tensor, g: Tensor) -> Tensor:
    if _can_launch_peak(x, weights) and y.dtype == g.dtype == torch.float32:
        return _launch_peak(x, valid, weights, y.contiguous(), g)
    dx = _split_grad(x, valid, weights, y, g)
    if weights is not None:
        dx = dx * weights[:, None]
    return torch.where((x >= -1) & (x <= 1), dx, 0.0).contiguous()


@_peak_grad.register_fake
def _peak_grad_fake(x, valid, weights, y, g):
    dtype = g.dtype if weights is None else torch.result_type(g, weights)
    return x.new_empty(x.shape, dtype=dtype)


def _save_peak(ctx, inputs, output):
    ctx.save_for_backward(*inputs, output)


def _peak_backward(ctx, g):
    x, valid, w, y = ctx.saved_tensors
    dw = None
    if ctx.needs_input_grad[2]:
        dw = (_split_grad(x, valid, w, y, g) * x.clamp(-1.0, 1.0)).sum(1)
    return _peak_grad(x, valid, w, y, g), None, dw


_peak.register_autograd(_peak_backward, setup_context=_save_peak)


def _launch_dots(a, b):
    out = a.new_empty(a.shape[:-1])
    while a.ndim < 4:
        a, b = a.unsqueeze(0), b.unsqueeze(0)
    _dots_kernel[(out.numel(),)](
        a,
        b,
        out,
        *a.shape[1:],
        *a.stride(),
        *b.stride(),
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out


@torch.library.custom_op("g32_tbank1::dots", mutates_args=())
def _dots(a: Tensor, b: Tensor) -> Tensor:
    # Only explicit dot products use this path. They stay FP32 in AMP.
    a, b = torch.broadcast_tensors(a, b)
    shape = a.shape[:-1]
    rows = math.prod(shape)
    if not rows:
        return a.new_empty(shape)
    if a.is_cuda:
        if _cuda(a) and a.ndim <= 4 and a.dtype == b.dtype == torch.float32 and a.device == b.device:
            with torch.cuda.device(a.device):
                return _launch_dots(a, b)
        return torch.linalg.vecdot(a, b)
    # The CPU BLAS dot and sum-of-products can straddle a decision threshold.
    x, y = a.reshape(rows, a.size(-1)), b.reshape(rows, b.size(-1))
    return torch.stack(tuple(map(torch.dot, x, y))).view(shape)


@_dots.register_fake
def _dots_fake(a, b):
    return a.new_empty(torch.broadcast_shapes(a.shape, b.shape)[:-1])


_amp = torch.library.Library("g32_tbank1", "FRAGMENT")
for _name in ("peak", "peak_grad", "dots"):
    _op = getattr(torch.ops.g32_tbank1, _name).default
    _amp.impl(_name, _autocast(_op, "cuda"), "AutocastCUDA")
    _amp.impl(_name, _autocast(_op, "cpu"), "AutocastCPU")


def compute_finite_spherical_margin(
    z_tok,
    pos_protos,
    pos_valid,
    neg_protos=None,
    neg_valid=None,
    neg_weights=None,
    *,
    tau=4.0,
):
    with torch.amp.autocast(z_tok.device.type, enabled=False):
        return _unit_margin(
            _unit(z_tok),
            _unit(pos_protos) if pos_protos is not None else None,
            pos_valid,
            _unit(neg_protos) if neg_protos is not None else None,
            neg_valid,
            neg_weights,
            tau=tau,
        )


def _unit_margin(z, pos_protos, pos_valid, neg_protos=None, neg_valid=None, neg_weights=None, *, tau=4.0):
    def match(protos, valid, w=None):
        if protos is None or valid is None or protos.shape[1] == 0:
            return z.sum(-1) * 0.0
        raw = torch.bmm(z, protos.transpose(1, 2))
        mask = valid.to(device=z.device, dtype=torch.bool)
        if w is not None:
            w = torch.nan_to_num(w.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        return _peak(raw, mask, w)

    pos = match(pos_protos, pos_valid)
    neg = match(neg_protos, neg_valid, neg_weights)
    return pos, neg, (float(tau) * (pos - neg)).clamp(-8.0, 8.0)


# PR-2C branches already supply unit descriptors. A second normalization
# changes both the scores and their gradients.
_branch_margin = _unit_margin if _PR2C else compute_finite_spherical_margin


def _bf16(branch, x):
    device = x.device.type
    return branch.amp_projections and (
        x.dtype == torch.bfloat16
        or (torch.is_autocast_enabled(device) and torch.get_autocast_dtype(device) == torch.bfloat16)
    )


def _features(x, amp):
    # Sanitize in the projection dtype. Both GEMMs share this one buffer.
    # In particular, never widen a full [BK,T,H,W,2048] BF16 trunk tap.
    if amp:
        return torch.nan_to_num(x.bfloat16(), nan=0.0, posinf=0.0, neginf=0.0)
    return _clean(x, False)


def _project(layer, x, amp):
    with torch.amp.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
        return layer(x)


def _tap_projections(branch, x, amp, *layers):
    def project(tap):
        clean = _features(tap, amp)
        return tuple(_project(layer, clean, amp) for layer in layers)

    # Save just the original tap. Rebuilding the sanitized input avoids
    # retaining a 512 MiB copy and the AOT finiteness mask per tap.
    if amp and x.dtype == torch.bfloat16 and branch.training and torch.is_grad_enabled():
        return checkpoint(project, x, use_reentrant=False, preserve_rng_state=False)
    return project(x)


def _residual(x, delta):
    return x + delta.reshape_as(x).to(x.dtype)


def _mid(
    self,
    x_norm_bk,
    pm_bk,
    *,
    p_mid=None,
    conf=None,
    log_g=None,
    bank_state=None,
    valid_objects=None,
):
    from second_opt.vos.object_bank_v1 import _downsample_mask_area

    BK, T, Hp, Wp, _ = x_norm_bk.shape
    N = Hp * Wp
    L = T * N
    amp = _bf16(self, x_norm_bk)
    device = x_norm_bk.device
    with torch.amp.autocast(device.type, enabled=False):
        encoded, written = _tap_projections(self, x_norm_bk, amp, self.encoder_proj, self.writer_proj)
        z_enc = _unit(encoded)
        z_flat = z_enc.reshape(BK, L, self.d_bank)
        w_tok = _unit(written)

        m0_s16 = _downsample_mask_area(pm_bk, (Hp, Wp)).reshape(BK, N)
        live_p_proto, live_p_valid, live_part_protos, live_part_valid = self.extract_prompt_and_soft_parts(
            z_enc[:, 0].reshape(BK, N, self.d_bank), m0_s16
        )

        if bank_state is not None and bank_state.initialized:
            prompt_proto = bank_state.prompt_proto.detach().to(device=device, dtype=torch.float32)
            prompt_valid = bank_state.prompt_valid.detach().to(device=device, dtype=torch.bool)
            imm_parts = bank_state.immutable_part_protos.detach().to(device=device, dtype=torch.float32)
            slow_parts = bank_state.slow_part_protos.detach().to(device=device, dtype=torch.float32)
            part_valid = bank_state.part_valid.detach().to(device=device, dtype=torch.bool)
            use_saved = prompt_valid.unsqueeze(-1)
            prompt_proto = torch.where(use_saved, prompt_proto, live_p_proto)
            imm_parts = torch.where(use_saved, imm_parts, live_part_protos)
            slow_parts = torch.where(use_saved, slow_parts, live_part_protos)
            part_valid = torch.where(prompt_valid, part_valid, live_part_valid)
            prompt_valid = prompt_valid | live_p_valid
            occ_streak = bank_state.occ_streak.detach().to(device=device, dtype=torch.int32)
        else:
            prompt_proto = live_p_proto
            prompt_valid = live_p_valid
            imm_parts = live_part_protos
            slow_parts = live_part_protos
            part_valid = live_part_valid
            occ_streak = torch.zeros((BK,), device=device, dtype=torch.int32)

        pos_list = [prompt_proto, slow_parts]
        pos_val_list = [prompt_valid, part_valid]
        role_list = [
            self.role_prompt.float().expand(BK, 1, self.d_bank),
            self.role_part.float().expand(BK, self.num_parts, self.d_bank),
        ]

        if self.enable_pos_bank and bank_state is not None and bank_state.initialized:
            rec_p = bank_state.recent_protos.detach().to(device=device, dtype=torch.float32)
            rec_v = bank_state.recent_valid.detach().to(device=device, dtype=torch.bool)
            lng_p = bank_state.long_protos.detach().to(device=device, dtype=torch.float32)
            lng_v = bank_state.long_valid.detach().to(device=device, dtype=torch.bool)
            pos_list.extend([rec_p, lng_p])
            pos_val_list.extend([rec_v, lng_v])
            role_list.extend(
                [
                    self.role_pos.float().expand(BK, rec_p.shape[1], self.d_bank),
                    self.role_pos.float().expand(BK, lng_p.shape[1], self.d_bank),
                ]
            )

        pos_protos_all = torch.cat(pos_list, dim=1)
        pos_valid_all = torch.cat(pos_val_list, dim=1)

        neg_protos_all: torch.Tensor | None = None
        neg_valid_all: torch.Tensor | None = None
        neg_weights_all: torch.Tensor | None = None
        if self.enable_drm_bank and bank_state is not None and bank_state.initialized:
            prov_n = bank_state.prov_neg_protos.detach().to(device=device, dtype=torch.float32)
            prov_v = bank_state.prov_neg_valid.detach().to(device=device, dtype=torch.bool)
            drm_n = bank_state.drm_protos.detach().to(device=device, dtype=torch.float32)
            drm_v = bank_state.drm_valid.detach().to(device=device, dtype=torch.bool)
            drm_s = bank_state.drm_strength.detach().to(device=device, dtype=torch.float32).clamp(0.0, 1.0)

            neg_protos_all = torch.cat([prov_n, drm_n], dim=1)
            neg_valid_all = torch.cat([prov_v, drm_v], dim=1)
            prov_w = torch.full(
                (BK, prov_n.shape[1]),
                self.prov_neg_weight,
                device=device,
                dtype=torch.float32,
            )
            neg_weights_all = torch.cat([prov_w, drm_s], dim=1)

        s_pos_flat, s_neg_flat, margin_flat = _branch_margin(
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

        if neg_protos_all is not None and neg_valid_all is not None:
            assert neg_weights_all is not None
            bank_tokens = torch.cat([pos_protos_all, neg_protos_all * neg_weights_all.unsqueeze(-1)], dim=1)
            bank_valid = torch.cat([pos_valid_all, neg_valid_all], dim=1)
            bank_roles = torch.cat(
                [*role_list, self.role_neg.float() * neg_weights_all.unsqueeze(-1)],
                dim=1,
            )
        else:
            bank_tokens = pos_protos_all
            bank_valid = pos_valid_all
            bank_roles = torch.cat(role_list, dim=1)

        if _PR2C and self.enable_pos_bank and bank_roles.size(1) == 1 + self.num_parts:
            # Keep cold-start roles in the static DDP graph as in G31.
            ddp = torch.nn.parallel.DistributedDataParallel._get_active_ddp_module()
            if ddp is not None and ddp.static_graph:
                empty = [self.role_pos.float().expand(BK, 0, self.d_bank)]
                if self.enable_drm_bank:
                    empty.append(self.role_neg.float().expand(BK, 0, self.d_bank))
                bank_roles = torch.cat([bank_roles, *empty], 1)
        # PR-2C projects Q/K/V under AMP and disables it for the attention math.
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=_PR2C and amp):
            attn_flat = self._safe_sink_cross_attention(z_flat, bank_tokens, bank_roles, bank_valid)
        attn_map = attn_flat.reshape(BK, T, Hp, Wp, self.d_bank)

        k_top = min(8, N)
        topk_margin = torch.topk(margin_map.reshape(BK, T, N), k=k_top, dim=-1).values.mean(dim=-1)
        topk_spos = torch.topk(s_pos_map.reshape(BK, T, N), k=k_top, dim=-1).values.mean(dim=-1)
        has_absence = (occ_streak > 0).float().unsqueeze(1)
        age_gate = has_absence * torch.sigmoid(3.0 * (occ_streak.float().clamp(0.0, 8.0) / 3.0 - 1.0)).unsqueeze(1)
        pos_evidence_gate = (topk_spos > 0.15).float() * torch.sigmoid(topk_margin - 0.75)
        r_trig = (age_gate * pos_evidence_gate).clamp(0.0, 1.0)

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
            conf_f = torch.ones((BK, T), device=device, dtype=torch.float32)

        w_pool_mass = p_m_f.reshape(BK, T, N).sum(dim=-1, keepdim=True).clamp_min(1e-4)
        w_fg_frame = (
            torch.bmm(
                p_m_f.reshape(BK * T, 1, N),
                w_tok.reshape(BK * T, N, self.d_bank),
            ).reshape(BK, T, self.d_bank)
            / w_pool_mass
        )
        w_fg_frame = _unit(w_fg_frame)

        admit_cues = torch.stack(
            [
                topk_spos,
                topk_margin / max(1.0, self.margin_tau),
                conf_f,
                p_m_f.reshape(BK, T, N).mean(dim=-1),
            ],
            dim=-1,
        )
        admit_in = torch.cat([w_fg_frame, admit_cues], dim=-1)
        admit_logit = self.admission_fc2(F.gelu(self.admission_fc1(admit_in))).squeeze(-1)
        admit_prob = torch.sigmoid(admit_logit)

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
        )

        fuse_in = torch.cat([attn_map, z_enc, w_tok, cues_8], dim=-1)
        h_bank = F.gelu(_project(self.read_fuse, self.read_norm(fuse_in), amp).float())

        if valid_objects is not None and valid_objects.numel() == BK:
            v_mask = valid_objects.reshape(BK, 1, 1, 1, 1).to(device=h_bank.device, dtype=torch.bool)
            h_bank = torch.where(v_mask, h_bank, torch.zeros_like(h_bank))

        # Match the upstream residual boundary. The parent adds this directly
        # to delta_x_bk, so widening it promotes the entire second half of the trunk.
        delta_x_bk = _project(self.w_out, h_bank, amp).to(x_norm_bk.dtype)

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


def _presence(
    self,
    *,
    taps,
    f8,
    f4,
    logits_full,
    occ_logits,
    prompt_mask,
    B,
    K,
    T,
    out_hw,
    objbank_mid_out=None,
    bank_state=None,
    valid_objects=None,
):
    x = taps[-1]
    bk, n, d = B * K, x.size(2) * x.size(3), self.hidden_dim
    amp = _bf16(self, x)
    with torch.amp.autocast(x.device.type, enabled=False):
        (projected,) = _tap_projections(self, x, amp, self.tap_proj)
        proj = projected.float().view(B, 1, T, n, d)
        proj = proj.expand(B, K, T, n, d).reshape(bk, T, n, d)
        avg, peak = proj.mean(2), _spatial_peak(proj)[0]
        occ = _clean(occ_logits.detach().reshape(bk, T, 1), True)
        mid = objbank_mid_out
        if mid is None or "reid_margin_map" not in mid:
            pooled = avg
            stats = F.pad(occ, (5, 0))
        else:
            maps = [mid[key].float().reshape(bk, T, n) for key in ("reid_margin_map", "s_pos_map", "s_neg_map")]
            weights = maps[0].softmax(-1).view(bk * T, 1, n)
            pooled = torch.bmm(weights, proj.reshape(bk * T, n, d)).view(bk, T, d)
            tops = [m.topk(min(n, 8), dim=-1).values.mean(-1, keepdim=True) for m in maps]
            stats = torch.cat(
                [
                    *tops,
                    mid["r_trig"].float().reshape_as(occ),
                    mid["admit_prob"].float().reshape_as(occ),
                    occ,
                ],
                -1,
            )
        hidden = F.gelu(self.fc1(self.norm(torch.cat((avg, peak, pooled, stats), -1))))
        if valid_objects is not None and valid_objects.numel() == bk:
            hidden = torch.where(valid_objects.to(x.device).bool().reshape(bk, 1, 1), hidden, 0.0)
        delta = self.pres_occ_out(hidden)
        aux = self.pres_aux_head(hidden)
    return {
        "logits_full": logits_full,
        "occ_logits": occ_logits + delta.reshape_as(occ_logits).to(occ_logits.dtype),
        "delta_occ_pres": delta,
        "aux_presence_logit": aux,
        "presence_hidden": hidden,
    }


def _refine_block(self, emb, writer, cues, amp):
    # Recompute packing too, so checkpoint saves no [BT, D+7, H4, W4]
    # concatenation. Keep the group statistics and nonlinearities in FP32.
    packed = _refine(emb, writer, cues)
    first = F.gelu(self.gn1(_project(self.conv1, packed, amp).float()))
    return F.gelu(self.gn2(_project(self.conv2, first, amp).float()))


def _decoder(
    self,
    *,
    taps,
    f8,
    f4,
    logits_full,
    occ_logits,
    prompt_mask,
    B,
    K,
    T,
    out_hw,
    objbank_mid_out=None,
    bank_state=None,
    valid_objects=None,
):
    bk, d = B * K, self.comp_dim
    h, w = f4.shape[-2:]
    n, batch = h * w, bk * T
    amp = _bf16(self, f4)
    with torch.amp.autocast(f4.device.type, enabled=False):
        fine = _features(f4, amp)
        coarse = _project(self.s8_proj, _features(f8, amp), amp).float()
        emb = _project(self.s4_proj, fine, amp).float()
        emb = emb + 0.5 * F.interpolate(coarse, (h, w), mode="bilinear", align_corners=False)
        query = _unit(emb.permute(0, 2, 3, 1)).reshape(bk, T, n, d)
        raw_writer = _project(self.writer_s4_proj, fine, amp)
        writer = _unit(raw_writer.permute(0, 2, 3, 1)).reshape(bk, T, n, d)
        if prompt_mask is None:
            fg = ring = emb.new_zeros(bk, n)
        else:
            prompt = torch.nan_to_num(prompt_mask.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            if prompt.shape[-2:] != (h, w):
                prompt = F.interpolate(prompt, (h, w), mode="area")
            fg = prompt.reshape(bk, n)
            ring = (F.max_pool2d(prompt, 5, 1, 2) - prompt).clamp(0.0, 1.0).reshape(bk, n)

        def prototype(weights):
            mass = weights.sum(-1, keepdim=True)
            v = mass > 0.001
            raw = torch.bmm(weights[:, None], query[:, 0]) / mass.clamp_min(1.0e-4)[..., None]
            if _PR2C:
                v = v & _valid_descriptor(raw)
            proto = _unit(raw)
            return torch.where(v[..., None], proto, 0.0), v

        live, present = prototype(fg)
        border, border_valid = prototype(ring)
        anchor, valid = live, present
        negatives, active, strength = [border], [border_valid], [emb.new_ones(bk, 1)]
        s = bank_state
        if s is not None and s.initialized:
            if s.dec_fg_proto is not None and s.dec_fg_valid is not None:
                saved = s.dec_fg_valid.detach().to(present)
                anchor = torch.where(saved[..., None], s.dec_fg_proto.detach().to(live), live)
                valid = saved | present
            if s.dec_comp_protos is not None and s.dec_comp_valid is not None:
                negatives.append(s.dec_comp_protos.detach().to(live))
                active.append(s.dec_comp_valid.detach().to(present))
                strength.append(
                    s.dec_comp_strength.detach().to(emb.device)
                    if s.dec_comp_strength is not None
                    else torch.ones_like(active[-1])
                )
        pos, neg, margin = _branch_margin(
            query.reshape(bk, T * n, d),
            anchor,
            valid,
            torch.cat(negatives, 1),
            torch.cat(active, 1),
            torch.cat(strength, 1),
        )
        spatial = (batch, 1, h, w)
        a, c, m = pos.view(spatial), neg.view(spatial), margin.view(spatial) / 4.0
        p = F.interpolate(_clean(logits_full.detach(), True), (h, w), mode="area").sigmoid()
        uncertainty = 4.0 * p * (1.0 - p)
        obj = None
        if valid_objects is not None and valid_objects.numel() == bk:
            obj = valid_objects.to(emb.device).bool().reshape(B, K, 1, 1, 1)
        if K == 1:
            other = ((1.0 - p) * (4.0 * (a - 0.35)).sigmoid()).clamp(0.0, 1.0)
        else:
            per_object = p.view(B, K, T, h, w)
            if obj is not None:
                per_object = torch.where(obj, per_object, -1.0)
            top, idx = per_object.topk(2, dim=1)
            own = idx[:, :1] == torch.arange(K, device=p.device).view(1, K, 1, 1, 1)
            other = torch.where(own, top[:, 1:], top[:, :1]).clamp_min(0.0).reshape(spatial)
        wake = ((1.0 - p) * m.relu()).clamp(0.0, 2.0)
        mass = p.view(bk, T, n).sum(-1, keepdim=True).clamp_min(1.0e-4)
        pooled = torch.bmm(p.view(batch, 1, n), writer.reshape(batch, n, d))
        descriptor = _unit(pooled.view(bk, T, d) / mass)
        occ = _clean(occ_logits.detach().reshape(bk, T, 1), True).sigmoid()
        admit = self.admission_fc(
            torch.cat(
                (
                    descriptor,
                    pos.view(bk, T, n).amax(-1, keepdim=True),
                    margin.view(bk, T, n).amax(-1, keepdim=True) / 4.0,
                    occ,
                ),
                -1,
            )
        ).squeeze(-1)
        broadcast = admit.sigmoid().view(batch, 1, 1, 1).expand(spatial)
        cues = torch.cat((a, c, m, other, uncertainty, wake, broadcast), 1)
        writer_map = writer.reshape(batch, h, w, d).permute(0, 3, 1, 2)
        if self.checkpoint_refine and self.training and torch.is_grad_enabled():
            hidden = checkpoint(
                _refine_block,
                self,
                emb,
                writer_map,
                cues,
                amp,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            hidden = _refine_block(self, emb, writer_map, cues, amp)
        if obj is not None:
            hidden = torch.where(obj.expand(B, K, T, 1, 1).reshape(batch, 1, 1, 1), hidden, 0.0)
        delta = F.interpolate(
            _project(self.w_mask_out, hidden, amp).float(),
            out_hw,
            mode="bilinear",
            align_corners=False,
        )
        summary = torch.cat((hidden.mean((-2, -1)), hidden.amax((-2, -1))), -1)
        offset = self.w_occ_out(summary).reshape_as(occ_logits)
    maps = (bk, T, h, w)
    return {
        "logits_full": _residual(logits_full, delta),
        "occ_logits": _residual(occ_logits, offset),
        "comp_hidden": hidden,
        "writer_tok": writer.reshape(*maps, d),
        "writer_fg_frame": descriptor,
        "admit_logit": admit,
        "admit_prob": admit.sigmoid(),
        "s_pos_map": a.view(maps),
        "s_neg_map": c.view(maps),
        "reid_margin_map": (m * 4.0).view(maps),
        "live_prompt_proto": live,
        "live_prompt_valid": present,
        "live_part_protos": live,
        "live_part_valid": present,
    }


def _anchors(s, candidates):
    prompt = _dots(candidates, s.prompt_proto).masked_fill(~s.prompt_valid, -torch.inf)
    if not s.part_valid.size(1):
        return prompt.double()
    part = _valid_max(s.immutable_part_protos, s.part_valid, candidates)
    return torch.maximum(prompt, part).double()


def _decoder_write(s, p, z, score, decay, cap, eligible):
    if s.dec_comp_valid is None or s.dec_comp_strength is None:
        return
    w = (1.0 - p) * (score > 0.35)
    # Each decoder frame reduces a contiguous [BK, N] matrix.
    frames = w.transpose(0, 1).contiguous()
    mass = torch.cat([frame.sum(-1, keepdim=True) for frame in frames], dim=1)
    pooled = _pool(w, z)
    raw = (pooled.float() / mass[..., None]).to(pooled.dtype)
    cand = _unit(raw)
    if s.dec_fg_valid is not None and s.dec_fg_proto is not None:
        sim = _dots(cand, s.dec_fg_proto)
        keep = s.dec_fg_valid & (mass.double() > 0.01) & ~(sim.double() > cap)
        if _PR2C:
            keep = keep & eligible & _valid_descriptor(raw)
    else:
        keep = torch.zeros_like(mass, dtype=torch.bool)
    bank = s.dec_comp_protos
    if (
        bank is not None
        and _cuda(bank)
        and _cuda(cand)
        and bank.size(1) <= 8
        and bank.size(2) <= 64
        and bank.shape[:2] == s.dec_comp_valid.shape == s.dec_comp_strength.shape
        and bank.size(2) == cand.size(2)
        and bank.size(0) == cand.size(0)
        and bank.device == cand.device == s.dec_comp_valid.device == s.dec_comp_strength.device
        and bank.is_contiguous()
        and s.dec_comp_strength.is_contiguous()
        and s.dec_comp_valid.is_contiguous()
    ):
        with torch.cuda.device(bank.device):
            _decoder_kernel[(bank.size(0),)](
                bank,
                s.dec_comp_strength,
                s.dec_comp_valid,
                cand.contiguous(),
                keep.contiguous(),
                p.size(1),
                bank.size(1),
                bank.size(2),
                float(decay),
                num_warps=1,
                enable_fp_fusion=False,
            )
        return
    for t in range(p.size(1)):
        strength = s.dec_comp_strength * decay
        valid = s.dec_comp_valid & (strength >= 0.15)
        if valid.size(1) and s.dec_comp_protos is not None:
            write = _slots(valid, _choose(valid, strength), keep[:, t])
            s.dec_comp_protos = _put(s.dec_comp_protos, write, cand[:, t])
            strength = strength.masked_fill(write, 1.0)
            valid = valid | write
        s.dec_comp_valid, s.dec_comp_strength = valid, strength


def _object_mass(weights):
    # A scalar reduction per object and frame can round differently from
    # sum(-1) over the whole batch. Keep the scalars on device.
    return torch.stack([row.sum() for row in weights.flatten(0, 1)]).view(weights.shape[:2])


def _parts_write(s, p, z, quality, rate, eligible):
    bk, frames, _ = p.shape
    parts = s.part_valid.size(1)
    if not parts:
        return
    rows, masses = [], []
    for t in range(frames):
        for b in range(bk):
            matrix = z[b, t]
            affinity = (6.0 * (matrix @ s.immutable_part_protos[b].T)).softmax(-1)
            weights = p[b, t, :, None] * affinity
            masses.append(weights.sum(0))
            for part in range(parts):
                rows.append(weights[:, part].unsqueeze(0) @ matrix)
    cand = _unit(torch.cat(rows).view(frames, bk, parts, -1)).transpose(0, 1)
    mass = torch.stack(masses).view(frames, bk, parts).transpose(0, 1)
    sim = _dots(cand, s.immutable_part_protos[:, None])
    frame = (quality >= 0.70) & (_object_mass(p) > 0.25)
    if _PR2C:
        frame = frame & eligible
    accept = frame[..., None] & s.part_valid[:, None] & (mass.double() > 0.05) & (sim.double() >= 0.70)
    for t in range(p.size(1)):
        alpha = rate * quality[:, t, None, None]
        new = _unit((1.0 - alpha).float() * s.slow_part_protos + alpha.float() * cand[:, t])
        s.slow_part_protos = torch.where(accept[:, t, :, None], new, s.slow_part_protos)


def _negative_step_pr2c(s, pos, cancel, threshold, decay, ttl, neg, center, mine, min_obs, anchors, valid, cap):
    # G31's fused queue kernel cannot check a normalized blend against
    # immutable anchors. Keep the selected slots and all decisions on device.
    def selected(bank, idx):
        return bank.gather(1, idx[:, None, None].expand(-1, 1, bank.size(-1)))[:, 0]

    def safe(blend):
        return _valid_max(anchors, valid, blend[:, None])[:, 0] <= cap

    def collisions(bank):
        return cancel[:, None] & (base._similarity(bank, pos) >= threshold)

    live = s.drm_valid
    if live.size(1):
        strength = torch.where(live.any(1, keepdim=True), s.drm_strength * decay, s.drm_strength)
        s.drm_age = s.drm_age + live.int()
        purge = live & ((strength < 0.15) | collisions(s.drm_protos))
        s.drm_valid = live = live & ~purge
        s.drm_strength = strength.masked_fill(purge, 0.0)
        s.drm_protos = s.drm_protos.masked_fill(purge[..., None], 0.0)

    pending = s.prov_neg_valid
    if not pending.size(1):
        return
    s.prov_neg_age = s.prov_neg_age + pending.int()
    base._clear_pending(s, pending & ((s.prov_neg_age > ttl) | collisions(s.prov_neg_protos)))
    pending = s.prov_neg_valid

    if live.size(1):
        scores = base._similarity(s.drm_protos, neg).masked_fill(~live, -2.0)
        best, idx = scores.max(1)
        matched = best.double() >= 0.84
        blend = _unit(0.8 * selected(s.drm_protos, idx) + 0.2 * neg)
        hit = _slots(live, idx, mine & matched & safe(blend))
        s.drm_protos = _put(s.drm_protos, hit, blend)
        s.drm_strength = torch.where(hit, (s.drm_strength + 0.25).clamp_max(1.0), s.drm_strength)
        s.drm_age = s.drm_age.masked_fill(hit, 0)
        # A rejected reinforcement must not fall through to the provisional queue.
        mine = mine & ~matched

    score = base._similarity(s.prov_neg_protos, neg)
    dist = (s.prov_neg_centroid - center[:, None]).norm(dim=-1)
    match = pending & (score >= 0.76) & (dist <= 0.60)
    found = match.any(1)
    idx = torch.where(found, score.masked_fill(~match, -2.0).argmax(1), _choose(pending, -s.prov_neg_age.float()))
    blend = _unit(0.65 * selected(s.prov_neg_protos, idx) + 0.35 * neg)
    touched = _slots(pending, idx, mine & (~found | safe(blend)))
    target = torch.where(found[:, None], blend, neg)
    loc = torch.where(found[:, None], 0.5 * selected(s.prov_neg_centroid, idx) + 0.5 * center, center)
    count = torch.where(found[:, None], s.prov_neg_count + 1, 1)
    s.prov_neg_protos = _put(s.prov_neg_protos, touched, target)
    s.prov_neg_centroid = _put(s.prov_neg_centroid, touched, loc)
    s.prov_neg_valid = pending | touched
    s.prov_neg_age = s.prov_neg_age.masked_fill(touched, 0)
    s.prov_neg_count = torch.where(touched, count, s.prov_neg_count)

    if live.size(1):
        promote = touched & found[:, None] & (count >= min_obs)
        dst = _slots(live, _choose(live, s.drm_strength), promote.any(1))
        s.drm_protos = _put(s.drm_protos, dst, blend)
        s.drm_strength = s.drm_strength.masked_fill(dst, 1.0)
        s.drm_age = s.drm_age.masked_fill(dst, 0)
        s.drm_valid = live | dst
        base._clear_pending(s, promote)


def _mid_write(s, p, z, score, occ, quality, h, w, ttl, decay, cap, threshold, gap, min_obs, eligible):
    drm = s.mode in ("pos_provisional_drm", "pos_drm_presence")
    enough = _object_mass(p).double() > 0.001
    # Both foreground and background projections reuse the same writer cast.
    fg, z = _matmul_inputs(p, z)
    raw_pos = _pool(fg, z)
    if _PR2C:
        # An invalid foreground descriptor skips the frame. A missing
        # foreground still counts as absence and allows negative mining.
        eligible = eligible & (~enough | _valid_descriptor(raw_pos))
        enough = enough & eligible
    pos = _unit(raw_pos).masked_fill(~enough[..., None], 0.0)
    anchor = _anchors(s, pos)
    admit = enough & (occ >= 0.48) & (quality >= 0.42) & (anchor >= 0.30)
    confident = enough & (occ >= 0.55) & (anchor >= 0.45)
    long_ok = admit & (occ >= 0.58) & (quality >= 0.50) & (anchor >= 0.42)
    diag = torch.eye(s.long_valid.size(1), device=p.device, dtype=torch.bool)
    if drm:
        weights = (1.0 - p) * (score > 0.30) * score.relu()
        mass = _object_mass(weights)
        raw_neg = _pool(weights, z)
        neg = _unit(raw_neg)
        y = torch.linspace(-1.0, 1.0, h, device=p.device, dtype=torch.float32)
        x = torch.linspace(-1.0, 1.0, w, device=p.device, dtype=torch.float32)
        coords = torch.stack(torch.meshgrid(y, x, indexing="ij"), -1).reshape(-1, 2)
        center = _pool(weights, coords)
        center = (center.float() / mass[..., None]).to(center.dtype)
        if _PR2C:
            anchors = torch.cat((s.prompt_proto, s.immutable_part_protos), 1)
            valid = torch.cat((s.prompt_valid, s.part_valid), 1)
            safe = eligible & _valid_descriptor(raw_neg) & valid.any(1, keepdim=True)
            safe = safe & (_valid_max(anchors, valid, neg) <= cap)
        else:
            safe = (s.prompt_valid | s.part_valid.any(1, keepdim=True)) & (_anchors(s, neg) <= cap)
        mine = (mass.double() > 0.01) & safe & ~(confident & (_dots(neg, pos).double() >= threshold))

    frames = torch.arange(1, p.size(1) + 1, device=p.device)
    steps = s.global_frame_step[:, None] + frames
    # Wall-clock steps age queues even when evidence is ineligible.
    ticks = eligible.cumsum(1, dtype=torch.int32) if _PR2C else frames.int()
    last = torch.where(admit, ticks, 0).amax(1)
    s.occ_streak = torch.where(last > 0, -last, s.occ_streak) + ticks[..., -1]
    if s.recent_valid.size(1):
        idx = _fifo_indices(admit, s.recent_valid.size(1))
        s.recent_protos = _fifo(s.recent_protos, pos, idx)
        s.recent_qual = _fifo(s.recent_qual, quality.float(), idx)
        s.recent_step = _fifo(s.recent_step, steps, idx)
        s.recent_valid = _fifo(s.recent_valid, admit, idx)
    if not _PR2C:
        reentry = enough & (occ >= 0.28) & (occ < 0.48) & (anchor >= 0.35)
        idx = _fifo_indices(reentry, s.prov_pos_valid.size(1))
        s.prov_pos_protos = _fifo(s.prov_pos_protos, pos, idx)
        s.prov_pos_valid = _fifo(s.prov_pos_valid, reentry, idx)

    # These banks are read again within the suffix and must advance serially.
    for t in range(p.size(1)):
        s.global_frame_step = steps[:, t]
        accept, c = admit[:, t], pos[:, t]
        if s.long_valid.size(1):
            _long_write(s, c, quality[:, t], long_ok[:, t], gap, diag)
        if drm and _PR2C:
            _negative_step_pr2c(
                s, c, accept & confident[:, t], threshold, decay, ttl,
                neg[:, t], center[:, t], mine[:, t], min_obs, anchors, valid, cap,
            )
        elif drm:
            _negative_step(
                s,
                c,
                accept & confident[:, t],
                threshold,
                decay,
                ttl,
                neg[:, t],
                center[:, t],
                mine[:, t],
                min_obs,
            )
    s.global_frame_step = steps[:, -1].contiguous()


def update_object_bank_post_chunk(**kwargs):
    # Autograd task state can change between invocations of the same graph.
    # Sample it eagerly and let Dynamo guard the writer on the resulting bool.
    return _update_object_bank_post_chunk(replay=_replay_active(), **kwargs)


def _writer_precision(fn):
    # PR-2B performs its writer matmuls under the caller's autocast policy.
    return _bank._fp32_writer(fn) if _PR2C else fn


@torch.no_grad()
@_writer_precision
def _update_object_bank_post_chunk(
    *,
    replay: bool,
    mode,
    incoming_state,
    mid_out,
    dec_out,
    mask_logits,
    occ_logits,
    pred_iou=None,
    d_bank=128,
    num_parts=4,
    recent_slots=6,
    long_slots=8,
    prov_neg_slots=6,
    drm_slots=8,
    part_ema_rate=0.03,
    min_confirm_obs=2,
    prov_neg_ttl=12,
    max_anchor_sim_cap=0.80,
    cancel_reacq_sim=0.72,
    drm_decay=0.96,
    min_long_gap=4,
    objbank_update_last_n=None,
):
    from second_opt.vos import graft_harness as harness
    from second_opt.vos import object_bank_v1 as bank

    mode = bank.normalize_objbank_mode(mode)
    if mode == "none" or replay:
        return harness.clone_detached_tree(incoming_state)
    if mask_logits.ndim != 5:
        raise ValueError(f"Expected 5D mask_logits, got {mask_logits.shape}")
    b, frames, k, height, width = mask_logits.shape
    bk = b * k
    n = frames - 1 if objbank_update_last_n is None else objbank_update_last_n
    if not isinstance(n, int) or not 0 <= n < frames:
        raise ValueError(f"objbank_update_last_n={n} must exclude prompt slot zero (T={frames})")
    s = incoming_state
    if s is not None and (s.mode != mode or s.prompt_proto.size(0) != bk):
        raise ValueError("Object-bank mode or batch geometry changed within episode")
    if s is None or not s.initialized:
        s = bank.make_empty_object_bank_state(
            bk,
            mode=mode,
            device=mask_logits.device,
            d_bank=d_bank,
            num_parts=num_parts,
            recent_slots=recent_slots,
            long_slots=long_slots,
            prov_neg_slots=prov_neg_slots,
            drm_slots=drm_slots,
        )
    else:
        s = harness.clone_detached_tree(s)
    decoder = mode == "decoder_compic2"
    out = dec_out if decoder else mid_out
    if out is None or (decoder and "writer_tok" not in out):
        return s

    def seed_prompt(proto, valid):
        prompt = out["live_prompt_proto"].detach().float()
        live = out["live_prompt_valid"].detach().bool()
        if _PR2C:
            live = live & _valid_descriptor(prompt)
        # PR-2B copies even an invalid live value into an unoccupied slot.
        seed = ~valid & live if _PR2C else ~valid
        return torch.where(seed[..., None], prompt, proto), valid | live

    if decoder:
        if s.dec_fg_valid is not None and s.dec_fg_proto is not None:
            s.dec_fg_proto, s.dec_fg_valid = seed_prompt(s.dec_fg_proto, s.dec_fg_valid)
    else:
        missing = ~s.prompt_valid
        s.prompt_proto, s.prompt_valid = seed_prompt(s.prompt_proto, s.prompt_valid)
        parts = out["live_part_protos"].detach().float()
        live = out["live_part_valid"].detach().bool()
        if _PR2C:
            # A missing part can recover independently of the prompt.
            seed = ~s.part_valid & s.prompt_valid & live & _valid_descriptor(parts)
            s.part_valid = s.part_valid | seed
        else:
            seed = missing
            s.part_valid = torch.where(missing, live, s.part_valid)
        s.immutable_part_protos = torch.where(seed[..., None], parts, s.immutable_part_protos)
        s.slow_part_protos = torch.where(seed[..., None], parts, s.slow_part_protos)
    parts_only = mode == "prompt_parts"
    if decoder or parts_only:
        s.global_frame_step = s.global_frame_step + n
    if n == 0 or (parts_only and part_ema_rate <= 0):
        return s
    z = out["z_enc" if parts_only else "writer_tok"].detach()[:, -n:].float()
    h, w, d = z.shape[2:]
    z = z.reshape(bk, n, h * w, d)
    mask = mask_logits.detach()[:, -n:].float().transpose(1, 2).reshape(bk, n, height, width)
    p = F.interpolate(mask.sigmoid().reshape(bk * n, 1, height, width), (h, w), mode="area").view(bk, n, -1)
    if not parts_only:
        score = out["s_pos_map"].detach()[:, -n:].float().reshape(bk, n, h * w)

    def frames_bkt(x):
        x = x.detach().float()
        if x.ndim == 3 and x.shape[1:] == (frames, k):
            x = x.transpose(1, 2)
        return x.contiguous().view(bk, frames)

    # Sigmoid rounding at admission thresholds depends on the full window.
    eligible = None
    if _PR2C:
        logits = frames_bkt(occ_logits)
        eligible = torch.isfinite(logits)
        occ = torch.where(eligible, logits, 0.0).clamp(-20.0, 20.0).sigmoid()
        iou = occ if pred_iou is None else frames_bkt(pred_iou)
        eligible = eligible & torch.isfinite(iou)
        if "admit_prob" in out:
            eligible = eligible & torch.isfinite(out["admit_prob"].detach().reshape(bk, frames))
        eligible = eligible[:, -n:]
    elif not decoder:
        occ = _clean(frames_bkt(occ_logits), True).sigmoid()
        iou = occ if pred_iou is None else frames_bkt(pred_iou)
    if decoder:
        _decoder_write(s, p, z, score, drm_decay, max_anchor_sim_cap, eligible)
        return s
    # Upstream host scalar arithmetic uses double precision at these thresholds.
    occ = occ[:, -n:].double()
    iou = iou.clamp(0.0, 1.0)[:, -n:].double()
    if parts_only:
        _parts_write(s, p, z, 0.5 * occ + 0.5 * iou, part_ema_rate, eligible)
    else:
        quality = 0.4 * occ + 0.35 * iou + 0.25 * out["admit_prob"].detach()[:, -n:].float().double()
        _mid_write(
            s,
            p,
            z,
            score,
            occ,
            quality,
            h,
            w,
            prov_neg_ttl,
            drm_decay,
            max_anchor_sim_cap,
            cancel_reacq_sim,
            min_long_gap,
            min_confirm_obs,
            eligible,
        )
    return s


_lock = threading.RLock()
_patches = []
_stack = None
_waves = ()
_trunk_active = None
_missing = object()


def _trunk_stack(stack, model):
    """Resolve the providers before G29 enumerates loaded modules."""
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g28c_flagship_v3_orthogonal_sm103 as g28,
    )
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g29_400m_sub900_hyena_conv_attn_sm103 as g29,
    )
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g30_400m_sub1000_sm103 as g30,
    )

    attention = importlib.import_module(g30._A3D)
    importlib.import_module(g30._HYENA)
    c1 = stack.enter_context(g28.install_g28c1(model))
    if not g29.g29_status()["refs"]:
        stack.enter_context(g29.install_g29_400m_sub900(model))
    if g30.g30_status()["installed"]:
        quant = g30._state
        wave = "G30-Sub1000"
    else:
        # G30's two saved BF16 spectra cost 1040 MiB per eligible Hyena
        # layer. Keep G29's recomputation and scope just G30's attention
        # launcher to this stack, with the same ownership-aware restore.
        quant = g30._Installation()
        stack.callback(quant.restore)
        quant.patch(attention, "_s15_fast_triton_launch", g30._quant)
        quant.active = True
        wave = "G30-Attention"
    waves = (("G28-C1",) if c1.active else ()) + ("G29-400M-Sub900", wave)
    expected_g29 = tuple(key for _, key, _, _ in g29._slots)

    def active():
        state = g28.g28c1_state()
        if not c1.active or not state["refs"] or not all(state["patched"].values()):
            return False
        status = g29.g29_status()
        if not status["refs"] or status["patched"] != expected_g29 or "_w10_fast_triton_launch" not in expected_g29:
            return False
        return quant.active and all(getattr(o, k, None) is new for o, k, _, new in quant.slots)

    return waves, active


def _init_flags(original, decoder):
    def init(self, *args, amp_projections=True, **kwargs):
        if decoder:
            checkpoint_refine = kwargs.pop("checkpoint_refine", True)
        original(self, *args, **kwargs)
        # Defaults live on the class and disappear on uninstall, including
        # for instances constructed while G32 is active.
        if not amp_projections:
            self.amp_projections = False
        if decoder and not checkpoint_refine:
            self.checkpoint_refine = False

    return init


def g32_status():
    with _lock:
        return {
            "installed": _stack is not None,
            "stack": _waves,
            "amp_projections": _stack is not None,
            "checkpoint_refine": _stack is not None,
            "active": (
                bool(_patches)
                and all(getattr(o, k, None) is new for o, k, _, new in _patches)
                and base.g31_pr2b_status()["active"]
                and (_trunk_active is None or _trunk_active())
            ),
            "patches": [f"{o.__name__}.{k}" for o, k, _, _ in _patches],
            "triton": triton is not None,
        }


def _restore(parent_patches):
    if base._patches:
        base._patches[:] = parent_patches
    while _patches:
        owner, key, old, new = _patches.pop()
        if not base._patches and any(o is owner and k == key for o, k, _, _ in parent_patches):
            # G31 was removed out of order. Do not resurrect its wrappers.
            continue
        if getattr(owner, key, _missing) is new:
            if old is _missing:
                delattr(owner, key)
            else:
                setattr(owner, key, old)


def install_g32_pr2b_tbank1_amp_vram_and_stack(model=None):
    """Install process-wide once. Borrow existing waves and own missing layers."""
    global _stack, _waves, _trunk_active
    if model is not None and not isinstance(model, torch.nn.Module):
        raise TypeError("model must be an nn.Module or None")
    with _lock, base._lock:
        if _stack is not None:
            status = g32_status()
            if not status["active"]:
                raise RuntimeError("G32 provider changed while installed")
            return status
        try:
            bank = importlib.import_module("second_opt.vos.object_bank_v1")
        except ModuleNotFoundError as exc:
            if exc.name not in (
                "second_opt",
                "second_opt.vos",
                "second_opt.vos.object_bank_v1",
            ):
                raise
            return dict(g32_status(), reason="PR-2B/PR-2C object_bank_v1 is unavailable")

        def patch(owner, key, new):
            _patches.append((owner, key, vars(owner).get(key, _missing), new))
            setattr(owner, key, new)
            # G31 checks hook identity. Record intentional overrides while
            # retaining its original uninstall targets and borrowed hooks.
            for i, (target, name, original, _) in enumerate(base._patches):
                if target is owner and name == key:
                    base._patches[i] = (owner, key, original, new)
                    break

        with ExitStack() as stack:
            trunk, trunk_active = _trunk_stack(stack, model) if triton is not None else ((), None)
            parent = base.g31_pr2b_status()
            if not parent["installed"]:
                base.install_g31_pr2b_tbank1_fastpath(model)
                stack.callback(base.uninstall_g31_pr2b_tbank1_fastpath)
            elif not parent["active"]:
                raise RuntimeError("G31 provider changed before G32 installation")
            stack.callback(_restore, base._patches.copy())
            if _PR2C:
                patch(bank, "_safe_l2_norm_fp32", _unit)
                patch(bank, "compute_objbank_writer_aux_loss", compute_objbank_writer_aux_loss)
                patch(bank.RevisedTBank1MidBranch, "_safe_sink_cross_attention", _sink_attention)
            patch(bank, "update_object_bank_post_chunk", update_object_bank_post_chunk)
            patch(bank, "compute_finite_spherical_margin", compute_finite_spherical_margin)
            for cls, forward in (
                (bank.RevisedTBank1MidBranch, _mid),
                (bank.DecoupledPresenceHead, _presence),
                (bank.DecoderCompIC2Branch, _decoder),
            ):
                patch(cls, "amp_projections", True)
                patch(cls, "__init__", _init_flags(cls.__init__, forward is _decoder))
                patch(cls, "forward", forward)
            patch(bank.DecoderCompIC2Branch, "checkpoint_refine", True)
            _stack = stack.pop_all()
            _trunk_active = trunk_active
            _waves = (*trunk, "G31-TBank1", "G32-TBank1-Stacked-AMP")
        return g32_status()


install_g32_pr2b_full_stack = install_g32_pr2b_tbank1_amp_vram_and_stack


def uninstall_g32_pr2b_tbank1_amp_vram_and_stack():
    """Restore only hooks still owned by this installation, in reverse order."""
    global _stack, _waves, _trunk_active
    with _lock, base._lock:
        if _stack is not None:
            stack, _stack, _waves = _stack, None, ()
            _trunk_active = None
            stack.close()
        return g32_status()


def audit_sm103a():
    """Offline audit of Triton specializations. No CUDA context required."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    rows = []

    def check(fn, signature, warps=4, **constants):
        for aligned in (False, True):
            assemble(fn, signature, warps, aligned, constants)

    def assemble(fn, signature, warps, aligned, constants):
        types = dict(
            zip(
                fn.arg_names,
                signature.split() + ["constexpr"] * len(constants),
                strict=True,
            )
        )
        attrs = {(i,): [["tt.divisibility", 16]] for i, t in enumerate(types.values()) if aligned and t.startswith("*")}
        src = ASTSource(fn, signature=types, constexprs=constants, attrs=attrs)
        no_fusion = (
            base._iou_kernel,
            base._refine_kernel,
            _dots_kernel,
            _drm_kernel,
            _decoder_kernel,
        )
        compiled = triton.compile(
            src,
            target=GPUTarget("cuda", 103, 32),
            options={"num_warps": warps, "enable_fp_fusion": fn not in no_fusion},
        )
        ptx = compiled.asm["ptx"]
        forbidden = r"\b(?:atom\.|red\.|(?:div|rem)\.(?:\w+\.)*[us]64\b)|@!?%p\d+\s+(?:bar|barrier)\."
        if ".target sm_103a" not in ptx or scan(ptx) or re.search(forbidden, ptx):
            raise RuntimeError(f"PTX gate failed for {fn.__name__} {constants}")
        flags = (
            ("-O3",),
            ("-O3", "-lineinfo", "--regAllocOptLevel=2"),
            ("-O3", "--register-usage-level=2"),
        )
        regs, stack, stores, loads = ptxas_stats(ptx, flag_sets=flags)
        if not regs or any((stack, stores, loads)):
            raise RuntimeError(f"{fn.__name__} failed assembly gate {regs, stack, stores, loads}")
        rows.append(
            dict(
                kernel=fn.__name__,
                signature=signature,
                aligned=aligned,
                **constants,
                registers=regs,
                stack=stack,
                spill_stores=stores,
                spill_loads=loads,
            )
        )

    for backward in (False, True):
        for weighted in (False, True):
            for width in (16, 32, 64):
                check(
                    _peak_kernel,
                    "*fp32 *i1 *fp32 *fp32 *fp32 *fp32 i32 i32",
                    1,
                    WEIGHTED=weighted,
                    BACKWARD=backward,
                    WIDTH=width,
                )
        check(base._attention_kernel, "*fp32 *i1 *fp32 i32 i32 fp32", BACKWARD=backward)
    for dtype in ("fp32", "bf16", "fp16"):
        for clip in (False, True):
            check(base._clean_kernel, f"*{dtype} *fp32 i32", CLIP=clip)
    check(_decoder_kernel, "*fp32 *fp32 *i1 *fp32 *i1 i32 i32 i32 fp32", 1)
    check(
        _drm_kernel,
        "*fp32 *i1 *fp32 *i32 *fp32 *i1 *i32 *i32 *fp32 "
        "*i1 *i1 *fp32 *fp32 *i1 *i1 *fp32 *fp32 *fp32 *fp32 i32 i32 i32 fp32 i32 i32",
        1,
    )
    check(_dots_kernel, "*fp32 *fp32 *fp32" + " i32" * 11, 1)
    check(base._iou_kernel, "*fp32 *fp32 *fp32 *fp32 *fp32 i32")
    check(base._refine_kernel, "*fp32 *fp32 *fp32 *fp32 i32 i32 i32 i32 i32 i32 i32")
    check(base._spatial_peak_kernel, "*fp32 *fp32 *i32 i32 i32")
    return rows


_ARMS = ("a1b_pos_bank", "a1d_pos_drm_presence", "a2_decoder_compic2")


def _bench_worker(args):
    from unittest.mock import patch

    spec = importlib.util.spec_from_file_location("phase_one_pr2b", args.harness)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    harness.ITERS, harness.WARMUP = args.iters, args.warmup
    harness.PROFILE_ARM = None  # compare timings without an extra Kineto step
    with ExitStack() as stack:
        if args.fast:
            fast_stack = harness.fast_stack

            def stacked(model, cfg):
                from second_opt.vos.sm103_speedups import g13_walnut_fast_stack_v1 as walnut

                apply = walnut.apply_walnut_fast_stack_v1

                def apply_stacked(*args, **kwargs):
                    handle = apply(*args, **kwargs)
                    status = install_g32_pr2b_tbank1_amp_vram_and_stack(model)
                    stack.callback(uninstall_g32_pr2b_tbank1_amp_vram_and_stack)
                    if not status["active"] or "G28-C1" not in status["stack"]:
                        raise RuntimeError(f"Incomplete G32 benchmark stack: {status}")
                    return handle

                # Phase 1 imports the installer inside fast_stack. Preserve
                # its manifest checks and regional compile configuration.
                with patch.object(walnut, "apply_walnut_fast_stack_v1", apply_stacked):
                    return fast_stack(model, cfg)

            stack.enter_context(patch.object(harness, "fast_stack", stacked))
        # Phase 1 exits autocast before backward. Use the same AOT policy
        # for both workers, without changing other users of the installer.
        from torch._functorch import config

        with config.patch(backward_pass_autocast="off"):
            result = harness.run_arm(args.worker, False)
        if args.fast:
            status = g32_status()
            if not status["active"]:
                raise RuntimeError(f"Inactive G32 benchmark stack: {status}")
            result["waves"] = status["stack"]
        print("G32_RESULT " + json.dumps(result), flush=True)


def _bench(args):
    if not args.harness.is_file():
        raise SystemExit("Pass --harness /path/to/Phase1/profile_pr2b.py")
    if not torch.cuda.is_available():
        raise SystemExit("The paired Phase 1 benchmark requires CUDA.")
    for arm in _ARMS:
        pair = {}
        for name in ("upstream", "g32"):
            cmd = [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--worker",
                arm,
                "--harness",
                str(args.harness.resolve()),
                "--iters",
                str(args.iters),
                "--warmup",
                str(args.warmup),
            ]
            if name == "g32":
                cmd.append("--fast")
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
                for line in proc.stdout:
                    if line.startswith("G32_RESULT "):
                        pair[name] = json.loads(line.split(" ", 1)[1])
                    else:
                        print(line, end="", file=sys.stderr, flush=True)
                if proc.wait() or name not in pair:
                    raise RuntimeError(f"{arm} {name} benchmark failed")
        for field in ("seed", "mode", "parameters", "graft_tensors", "chunk_carry_len"):
            if pair["upstream"].get(field) != pair["g32"].get(field):
                raise RuntimeError(f"{arm} benchmark mismatch in {field}")
        speedup = pair["upstream"]["ms_per_step"] / pair["g32"]["ms_per_step"]
        saved = pair["upstream"]["peak_alloc_GiB"] - pair["g32"]["peak_alloc_GiB"]
        print(
            json.dumps(dict(arm=arm, speedup=speedup, saved_GiB=saved, **pair)),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bench", action="store_true")
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--worker", choices=_ARMS, help=argparse.SUPPRESS)
    parser.add_argument("--fast", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--harness",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "cache/tmp_g31_tbank1/profile_pr2b.py",
    )
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    if args.iters <= 0 or args.warmup < 0:
        parser.error("need positive --iters and nonnegative --warmup")
    if args.worker:
        _bench_worker(args)
    elif args.audit:
        print(json.dumps(audit_sm103a(), indent=2))
    else:
        _bench(args)


if __name__ == "__main__":
    main()
