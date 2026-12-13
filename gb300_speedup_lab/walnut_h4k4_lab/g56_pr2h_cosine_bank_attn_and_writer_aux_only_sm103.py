"""G56-PR2H-CosineBankAttn-And-WriterAuxOnly-SM103 v2, for PR-2G v6.

Install one mode on the raw A1b model before partitioning, optimizer creation,
regional compile and DDP. Hold it through training and checkpointing. Acquire
G51 v2 with enable_bank=True after Walnut. The writer-only path uses the
unmodified PR-2G writer objective on the current clip. Carry requests return
the incoming state unchanged or an empty state for the first clip.

Run --cpu, then --bench --warmup 6 --iters 6 under the guarded GPU1 lock.
--verify rechecks the published evidence without accessing a GPU.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import re
import statistics
import subprocess
import sys
from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from types import MethodType
from unittest.mock import patch

_MODULE = Path(__file__).resolve()
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_REPO = _MODULE.parents[2]
_ROOT = Path("/home/catid/gb300_runs/alf_128m")
_SRC = _ROOT / "cache/walnut_pr2g_src/src"
_WORK = _ROOT / "cache/tmp_g56"
_OUTPUT = _ROOT / "walnut_h4k4_runs/g56_pr2h_cosine_bank_attn_and_writer_aux_only_gb300_bench.json"
_WAVE = "G56-PR2H-CosineBankAttn-And-WriterAuxOnly-SM103"
_VERSION = "v2"
_COMMIT = "b79454a4af5d32d8a9e78f698e3ef5d7fd179474"


def _environment():
    _WORK.mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", TRITON_DEFAULT_FP_FUSION="1")
    for key, sub in dict(TMPDIR="", TEMP="", TMP="", TRITON_HOME="", TRITON_CACHE_DIR="triton",
                         XDG_CACHE_HOME="cache", CUDA_CACHE_PATH="cuda", CCACHE_DIR="ccache",
                         TORCH_EXTENSIONS_DIR="extensions", TORCHINDUCTOR_CACHE_DIR="inductor").items():
        os.environ[key] = str(_WORK / sub)


if __name__ == "__main__":
    _environment()
    sys.path[:0] = [str(_SRC), str(_REPO)]

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor, nn
from triton.language.extra.cuda import libdevice

from gb300_speedup_lab.walnut_h4k4_lab import g51_pr2g_v11_bank_writer_and_master_stack_sm103 as g51

bank = g51.bank
g46 = g51.g46
# G32 retained this exact function before the G35/G36 loss overrides.
compute_objbank_writer_aux_loss = g51.g35.g32.compute_objbank_writer_aux_loss


@triton.jit
def _unit(x):
    norm = tl.sqrt_rn(tl.sum(x * x, 1))
    denom = tl.maximum(norm, 1.0e-6)
    return tl.div_rn(x, denom[:, None]), norm


@triton.jit
def _pullback(dy, y, norm):
    # PyTorch 2.15 treats the denominator as constant at and below eps.
    radial = tl.where(norm > 1.0e-6, tl.sum(dy * y, 1), 0.0)
    return tl.div_rn(dy - radial[:, None] * y, tl.maximum(norm, 1.0e-6)[:, None])


@triton.jit
def _tile(Q, K, V, Tau, Bias, Valid, H, L, M, D, DENSE: tl.constexpr,
          BQ: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
    bh = tl.program_id(1)
    i = tl.program_id(0) * BQ + tl.arange(0, BQ)
    j = tl.arange(0, BM)
    d = tl.arange(0, BD)
    live = tl.load(Valid + (bh // H) * M + j, j < M, False).to(tl.int1)
    qi = (bh * L + i[:, None]) * D + d[None, :]
    kj = (bh * M + j[:, None]) * D + d[None, :]
    q, nq = _unit(tl.load(Q + qi, (i[:, None] < L) & (d[None, :] < D), 0.).to(tl.float32))
    kv_mask = live[:, None] & (d[None, :] < D)
    k, nk = _unit(tl.load(K + kj, kv_mask, 0.).to(tl.float32))
    v = tl.load(V + kj, kv_mask, 0.).to(tl.float32)
    raw = tl.load(Tau + bh % H).to(tl.float32)
    tau = tl.minimum(32., tl.maximum(1., raw))
    cosine = tl.dot(q, tl.trans(k), input_precision="ieee")
    if DENSE:
        bias = tl.load(Bias + (bh * L + i[:, None]) * M + j[None, :],
                       (i[:, None] < L) & (j[None, :] < M), 0.)
    else:
        bias = tl.load(Bias + bh * M + j, j < M, 0.)[None, :]
    z = tl.where(live[None, :], cosine * tau + bias, -float("inf"))
    # Account for PR-2G's extra valid zero logit and zero V analytically.
    peak = tl.maximum(0., tl.max(z, 1))
    # Match eager CUDA expf. A one-ULP error in the sink weight at logit 1
    # is amplified by 1/eps in the normalization pullback.
    weights = libdevice.exp(z - peak[:, None])
    p = weights / (tl.sum(weights, 1) + libdevice.exp(-peak))[:, None]
    return q, nq, k, nk, v, raw, tau, cosine, p


@triton.jit
def _cosine_fwd(Q, K, V, Tau, Bias, Valid, Out, H, L, M, D, DENSE: tl.constexpr,
                BQ: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
    _, _, _, _, v, _, _, _, p = _tile(Q, K, V, Tau, Bias, Valid, H, L, M, D, DENSE, BQ, BM, BD)
    i = tl.program_id(0) * BQ + tl.arange(0, BQ)
    d = tl.arange(0, BD)
    off = (tl.program_id(1) * L + i[:, None]) * D + d[None, :]
    tl.store(Out + off, tl.dot(p, v, input_precision="ieee"), (i[:, None] < L) & (d[None, :] < D))


@triton.jit
def _cosine_bwd(Q, K, V, Tau, Bias, Valid, DO, DQ, DK, DV, DT, DB, H, L, M, D,
                DENSE: tl.constexpr, BQ: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
    q, nq, k, nk, v, raw, tau, cosine, p = _tile(
        Q, K, V, Tau, Bias, Valid, H, L, M, D, DENSE, BQ, BM, BD)
    bh = tl.program_id(1)
    tile = bh * tl.num_programs(0) + tl.program_id(0)
    i = tl.program_id(0) * BQ + tl.arange(0, BQ)
    j = tl.arange(0, BM)
    d = tl.arange(0, BD)
    oi = (bh * L + i[:, None]) * D + d[None, :]
    ok = (i[:, None] < L) & (d[None, :] < D)
    dy = tl.load(DO + oi, ok, 0.).to(tl.float32)
    dp = tl.dot(dy, tl.trans(v), input_precision="ieee")
    dz = p * (dp - tl.sum(p * dp, 1)[:, None])
    dc = dz * tau
    dq = tl.dot(dc, k, input_precision="ieee")
    tl.store(DQ + oi, _pullback(dq, q, nq), ok)
    # Each CTA owns disjoint FP32 partials. Reduction across query blocks
    # happens only after the kernel completes, with a single final BF16 cast.
    oj = (tile * M + j[:, None]) * D + d[None, :]
    inside = (j[:, None] < M) & (d[None, :] < D)
    dk = tl.dot(tl.trans(dc), q, input_precision="ieee")
    tl.store(DK + oj, _pullback(dk, k, nk), inside)
    tl.store(DV + oj, tl.dot(tl.trans(p), dy, input_precision="ieee"), inside)
    dt = tl.sum(tl.sum(dz * cosine, 1), 0)
    tl.store(DT + tile, tl.where((raw > 1.) & (raw < 32.), dt, 0.))
    if DENSE:
        tl.store(DB + (bh * L + i[:, None]) * M + j[None, :], dz,
                 (i[:, None] < L) & (j[None, :] < M))
    else:
        tl.store(DB + tile * M + j, tl.sum(dz, 0), j < M)


def _layout(q, k, v, tau, bias, valid):
    b, h, l, d = q.shape
    m = k.size(2)
    if (min(b, h, l, d) <= 0 or k.shape != (b, h, m, d) or k.shape != v.shape
            or tau.shape != (h,) or valid.shape != (b, m) or valid.dtype != torch.bool
            or bias.shape not in ((b, h, 1, m), (b, h, l, m)) or bias.dtype != torch.float32
            or q.dtype not in (torch.float32, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype
            or tau.dtype != torch.float32 or any(x.device != q.device for x in (k, v, tau, bias, valid))):
        raise ValueError("expected matching [B,H,L,D] Q, [B,H,M,D] K/V, FP32 [H] tau, bias and bool [B,M]")
    return b, h, l, m, d


def _weights(q, k, v, tau, bias, valid):
    with torch.autocast(q.device.type, enabled=False):
        live = valid[:, None, :, None]
        qn = F.normalize(q.float(), dim=-1, eps=1e-6)
        kn = F.normalize(torch.where(live, k.float(), 0.), dim=-1, eps=1e-6)
        logits = (qn @ kn.transpose(-1, -2)) * tau.clamp(1., 32.)[None, :, None, None] + bias
        masked = logits.masked_fill(~valid[:, None, None, :], -torch.inf)
        weights = F.pad(masked, (0, 1)).softmax(-1)[..., :-1]
        return qn, kn, torch.where(live, v.float(), 0.), weights


def _eager(q, k, v, tau, bias, valid):
    with torch.autocast(q.device.type, enabled=False):
        _, _, values, weights = _weights(q, k, v, tau, bias, valid)
        return weights @ values


def _cpu_backward(q, k, v, tau, bias, valid, dy):
    def project(x, y, dy):
        norm = x.float().norm(dim=-1, keepdim=True)
        dr = torch.where(norm > 1e-6, (dy * y).sum(-1, keepdim=True), 0.)
        return ((dy - dr * y) / norm.clamp_min(1e-6)).to(x.dtype).contiguous()

    with torch.autocast("cpu", enabled=False):
        qn, kn, values, p = _weights(q, k, v, tau, bias, valid)
        dp = dy @ values.transpose(-2, -1)
        dz = p * (dp - (p * dp).sum(-1, keepdim=True))
        dc = dz * tau.clamp(1., 32.)[None, :, None, None]
        dt = (dz * (qn @ kn.transpose(-2, -1))).sum((0, 2, 3))
        dq = project(q, qn, dc @ kn)
        dk = project(torch.where(valid[:, None, :, None], k, 0.), kn, dc.transpose(-2, -1) @ qn)
        dv = (p.transpose(-2, -1) @ dy).to(v.dtype)
        return dq, dk, dv, dt * ((tau > 1.) & (tau < 32.)), dz.sum_to_size(bias.shape)


def _config(q, k, v, tau, bias, valid):
    b, h, l, m, d = _layout(q, k, v, tau, bias, valid)
    if max(d, m) > 64 or min(d, m) == 0 or b*h > 65535 or b*h*l*max(d, m) >= 2**31:
        raise ValueError("outside fused bank layout")
    bm, bd = (max(16, triton.next_power_of_2(n)) for n in (m, d))
    bq = 16 if bm == bd == 64 and bias.size(2) != 1 else 32
    blocks = triton.cdiv(l, bq)
    if b*h*blocks*m*d >= 2**31:
        raise ValueError("bank reduction exceeds int32 address range")
    return (blocks, b*h), (h, l, m, d, bias.size(2) != 1, bq, bm, bd), 8 if max(bm, bd) > 32 else 4


def _fwd_meta(q, k, v, tau, bias, valid):
    _layout(q, k, v, tau, bias, valid)
    return q.new_empty(q.shape, dtype=torch.float32)


@torch.library.custom_op("g56_pr2h::cosine", mutates_args=())
def _cosine(q: Tensor, k: Tensor, v: Tensor, tau: Tensor, bias: Tensor, valid: Tensor) -> Tensor:
    args = q, k, v, tau, bias, valid
    if not q.is_cuda:
        _layout(*args)
        return _eager(*args).contiguous()
    grid, settings, warps = _config(*args)
    out = q.new_empty(q.shape, dtype=torch.float32)
    with torch.cuda.device(q.device):
        _cosine_fwd[grid](*(x.contiguous() for x in args), out, *settings, num_warps=warps)
    return out


_cosine.register_fake(_fwd_meta)


@torch.library.custom_op("g56_pr2h::cosine_backward", mutates_args=())
def _backward(q: Tensor, k: Tensor, v: Tensor, tau: Tensor, bias: Tensor, valid: Tensor,
              dy: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    args = q, k, v, tau, bias, valid
    _layout(*args)
    if dy.shape != q.shape or dy.device != q.device or dy.dtype != torch.float32:
        raise ValueError("expected FP32 output gradient matching Q")
    if not q.is_cuda:
        return _cpu_backward(*args, dy)
    grid, settings, warps = _config(*args)
    h, l, m, d, dense, *_ = settings
    b, n = q.size(0), grid[0]
    dq = q.new_empty(q.shape)
    dk = tau.new_empty(b, h, n, m, d)
    dv = torch.empty_like(dk)
    dt = tau.new_empty(b, h, n)
    db = tau.new_empty(b, h, l if dense else n, m)
    with torch.cuda.device(q.device):
        _cosine_bwd[grid](*(x.contiguous() for x in args), dy.contiguous(), dq, dk, dv, dt, db,
                          *settings, num_warps=warps)
    return dq, dk.sum(2).to(k.dtype), dv.sum(2).to(v.dtype), dt.sum((0, 2)), db if dense else db.sum(2, True)


@_backward.register_fake
def _bwd_meta(q, k, v, tau, bias, valid, dy):
    return tuple(x.new_empty(x.shape) for x in (q, k, v, tau, bias))


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _grad(ctx, dy):
    return (*_backward(*ctx.saved_tensors, dy), None)


_cosine.register_autograd(_grad, setup_context=_setup)


def _inputs(q, k, v, tau, bias, valid):
    b, h, l, _ = q.shape
    m = k.size(2)
    if valid is None:
        valid = torch.ones((b, m), device=q.device, dtype=torch.bool)
    if bias is None:
        bias = q.new_zeros((b, h, 1, m), dtype=torch.float32)
    else:
        if bias.ndim == 2 and bias.shape == (h, m):
            bias = bias[:, None, :]
        rows = l if bias.ndim >= 2 and bias.size(-2) != 1 else 1
        bias = bias.float().expand(b, h, rows, m)
    return q, k, v, tau.float(), bias, valid


def cosine_bank_attention(q, k, v, tau, bias=None, valid=None):
    """BHLD -> BHLD in FP32. Bias broadcasts over BHLM, with [H,M] shorthand.

    The final valid, zero-valued sink is implicit and excluded from M.
    """
    args = _inputs(q, k, v, tau, bias, valid)
    if not 0 < k.size(2) <= 64 or q.size(-1) > 64:
        _layout(*args)
        return _eager(*args)
    return _cosine(*args)


def eager_cosine_bank_attention(q, k, v, tau, bias=None, valid=None):
    args = _inputs(q, k, v, tau, bias, valid)
    _layout(*args)
    return _eager(*args)


def _masked_protos(protos, mask):
    # Mask before the margin BMM. Its backward otherwise multiplies 0 by NaN.
    return torch.where(mask.unsqueeze(-1), protos, 0.)


def _mask_snapshot(mid, args, kw):
    """Sanitize this branch's snapshot before either native or G51 margin math."""
    state = kw.get("bank_state")
    if state is None or not state.initialized:
        return
    fields = dict(slow_part_protos=_masked_protos(state.slow_part_protos, state.part_valid))
    if mid.enable_pos_bank:
        fields.update(recent_protos=_masked_protos(state.recent_protos, state.recent_valid),
                      long_protos=_masked_protos(state.long_protos, state.long_valid))
    if mid.enable_drm_bank:
        live = state.prov_neg_valid if mid.prov_neg_weight > 0 else torch.zeros_like(state.prov_neg_valid)
        fields.update(prov_neg_protos=_masked_protos(state.prov_neg_protos, live),
                      drm_protos=_masked_protos(state.drm_protos, state.drm_valid))
    kw["bank_state"] = replace(state, **fields)
    return args, kw


def _sink(self, q_tok, bank_tokens, bank_roles, bank_valid):
    """G51 supplies the pre-window snapshot and the v1.1 validity bits."""
    b, length, channels = q_tok.shape
    slots = bank_tokens.shape[1]
    valid = bank_valid.to(device=q_tok.device, dtype=torch.bool)
    kv = torch.where(valid.unsqueeze(-1), bank_tokens + bank_roles, 0.)

    def heads(x):
        return x.reshape(b, x.size(1), self.num_heads, self.head_dim).transpose(1, 2)

    q = heads(self.read_q_proj(q_tok))
    k, v = heads(self.read_k_proj(kv)), heads(self.read_v_proj(kv))
    # Slot order is prompt, parts, recent, long, provisional, DRM. A cold
    # window contains only the first two groups. The sink always has bias 0.
    bias = self.cosine_bias[:, :slots]
    y = cosine_bank_attention(q, k, v, self.tau, bias, valid)
    return y.transpose(1, 2).contiguous().reshape(b, length, channels)


def _writer(self, x_norm_bk, pm_bk, *, p_mid=None, conf=None, log_g=None,
            bank_state=None, valid_objects=None):
    """Only producers consumed by the native writer loss, including admission.

    Match the no-history admission cues using live frame-zero anchors. No
    role embeddings, persistent slots, QKV projections, fuse or output GEMM.
    """
    b, t, h, w, _ = x_norm_bk.shape
    n, d = h*w, self.d_bank
    features = bank._projection_input(x_norm_bk)
    encoded, written = self.encoder_proj(features), self.writer_proj(features)
    with torch.autocast(features.device.type, enabled=False):
        z = bank._safe_l2_norm_fp32(encoded).reshape(b, t*n, d)
        writer = bank._safe_l2_norm_fp32(written)
        area = bank._downsample_mask_area(pm_bk, (h, w)).reshape(b, n)
        anchor, ok, parts, part_ok = self.extract_prompt_and_soft_parts(z[:, :n], area)
        mask = torch.cat((ok, part_ok), 1)
        protos = _masked_protos(torch.cat((anchor, parts), 1), mask)
        pos, _, margin = bank._unit_margin(z, protos, mask, tau=self.margin_tau)

        def top(values):
            return values.reshape(b, t, n).topk(min(n, 8), dim=-1).values.mean(-1)

        if p_mid is None:
            p = z.new_zeros(b, t, n)
        else:
            p = torch.nan_to_num(p_mid.detach().float(), nan=0., posinf=1., neginf=0.).clamp(0., 1.)
            p = p.reshape(b, t, n)
        if conf is None:
            confidence = z.new_ones(b, t)
        else:
            confidence = torch.nan_to_num(conf.detach().float(), nan=0., posinf=1., neginf=0.).clamp(0., 1.)
        fg = torch.bmm(p.reshape(b*t, 1, n), writer.reshape(b*t, n, d)).reshape(b, t, d)
        pooled = bank._safe_l2_norm_fp32(fg / p.sum(-1, True).clamp_min(1e-4))
        cues = torch.stack((top(pos), top(margin) / max(1., self.margin_tau), confidence, p.mean(-1)), -1)
        hidden = F.gelu(self.admission_fc1(torch.cat((pooled, cues), -1)))
        admit = self.admission_fc2(hidden).squeeze(-1)
    return dict(delta_x_bk=x_norm_bk.new_zeros(()).expand_as(x_norm_bk), writer_tok=writer,
                live_prompt_proto=anchor, live_prompt_valid=ok, live_part_protos=parts,
                live_part_valid=part_ok, admit_logit=admit)


class _Lease(ExitStack):
    """Own only the supplied instance. G51's class-level ledger stays intact."""

    def __init__(self, model, mode):
        super().__init__()
        if bank is None or Path(bank.__file__).resolve() != _SRC / "second_opt/vos/object_bank_v1.py":
            raise RuntimeError("G56 requires PR-2G v6")
        mid = getattr(getattr(model, "mid_corr_block", None), "objbank_mid", model)
        if not isinstance(mid, bank.RevisedTBank1MidBranch):
            raise TypeError("expected raw PR-2G model with RevisedTBank1MidBranch, or that branch")
        if getattr(mid, "_g56_mode", None) is not None:
            raise RuntimeError("close the active G56 mode first")
        if mode == "writer_aux_only" and getattr(getattr(model, "decoder", None), "objbank_dec", None) is not None:
            raise ValueError("writer_aux_only requires a mid-only model such as A1b")
        self.mode, self.mid = mode, mid
        self._set(mid, "_g56_mode", mode)

    def _set(self, owner, name, value):
        if hasattr(owner, name) and name not in ("forward", "_safe_sink_cross_attention"):
            raise RuntimeError(f"refusing to replace {name}")
        previous = vars(owner).get(name)
        setattr(owner, name, value)

        @self.callback
        def restore():
            if getattr(owner, name, None) is value:
                if previous is None:
                    delattr(owner, name)
                else:
                    setattr(owner, name, previous)

    @property
    def active(self):
        return bool(self._exit_callbacks) and getattr(self.mid, "_g56_mode", None) == self.mode

    uninstall = ExitStack.close


def install_g56_cosine_bank(model):
    """Register FP32 per-head temperatures and zero-initialized additive slot bias."""
    lease = _Lease(model, "cosine_bank")
    mid = lease.mid
    try:
        slots = 1 + mid.num_parts
        if mid.enable_pos_bank:
            slots += mid.recent_slots + mid.long_slots
        if mid.enable_drm_bank:
            slots += mid.prov_neg_slots + mid.drm_slots
        for name, size, initial in (("tau", (mid.num_heads,), 8.), ("cosine_bias", (mid.num_heads, slots), 0.)):
            p = nn.Parameter(torch.full(size, initial, dtype=torch.float32, device=mid.writer_proj.weight.device))
            p._graft_param = p._no_muon = p._no_weight_decay = True
            lease._set(mid, name, p)
        lease._set(mid, "_safe_sink_cross_attention", MethodType(_sink, mid))
        lease.callback(mid.register_forward_pre_hook(_mask_snapshot, with_kwargs=True).remove)
        return lease
    except BaseException:
        lease.close()
        raise


def install_g56_writer_aux_only(model):
    """Disable all memory reads and updates, keeping the Layer-4 auxiliary gradient.

    Use compute_objbank_writer_aux_loss from this module for the exact native
    reduction even while the process-wide G51 stack supplies G36's fast loss.
    """
    lease = _Lease(model, "writer_aux_only")
    mid = lease.mid
    try:
        for name, p in mid.named_parameters():
            if p.requires_grad and name.startswith(("read_", "role_", "w_out.")):
                p.requires_grad_(False)
                lease.callback(p.requires_grad_, True)
        lease._set(mid, "forward", MethodType(_writer, mid))
        if model is not mid:
            # G1 replaces model.forward. Keep carry outside the compiled regions
            # and pair the hooks per call, including nested or failed forwards.
            pending = ContextVar("g56_writer_carry", default=())

            def bypass(module, args, kw):
                requested = kw.pop("return_objbank_state", False) or kw.get("update_objbank_state", False)
                pending.set((*pending.get(), (requested, kw.get("objbank_state"))))
                kw.update(objbank_state=None, update_objbank_state=False, objbank_update_last_n=None)
                return args, kw

            def passthrough(module, args, out):
                calls = pending.get()
                if not calls:
                    return
                requested, state = calls[-1]
                pending.set(calls[:-1])
                if out is None or not requested:
                    return
                if state is None:
                    logits = out["mask_logits"]
                    state = bank.make_empty_object_bank_state(
                        logits.size(0) * logits.size(2), device=logits.device, mode=mid.mode,
                        d_bank=mid.d_bank, num_parts=mid.num_parts, recent_slots=mid.recent_slots,
                        long_slots=mid.long_slots, prov_neg_slots=mid.prov_neg_slots, drm_slots=mid.drm_slots)
                out["objbank_next_state"] = state

            lease.callback(model.register_forward_pre_hook(bypass, with_kwargs=True).remove)
            lease.callback(model.register_forward_hook(passthrough, always_call=True).remove)
        return lease
    except BaseException:
        lease.close()
        raise


def _paths():
    files = g51._paths()
    files.update(g51=files["module"], g51_tests=files["tests"], module=_MODULE, tests=_TESTS,
                 mirrored_commit=_SRC.parent / ".mirrored_commit")
    return files


def files_sha256():
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in _paths().items()}


def _verify():
    base = g51._verify()
    if (g51._VERSION != "v2" or g51._COMMIT != _COMMIT
            or base["module"] != "e232d035205a2fc2f0b40b61645fb30e9c38e17f137f35535eff3bd601c80f02"
            or base["harness"] != "723c3b1932fd849d4b36fe48043794bc88cb8a729581c3ee39494e63c43b9004"
            or Path(inspect.getfile(compute_objbank_writer_aux_loss)).resolve() != _paths()["bank"]):
        raise RuntimeError("requires G51 v2 (76b2b06), PR-2G v6, and the pinned v302 replay")
    return files_sha256()


def _device_ptx():
    rows = []
    with patch.object(g51.g45, "_WORK", _WORK):
        for fn in (_cosine_fwd, _cosine_bwd):
            for binary in fn.device_caches[torch.cuda.current_device()][0].values():
                if binary.n_spills:
                    raise RuntimeError(f"runtime spills in {fn.__name__}")
                rows.append(g51.g45._audit_ptx(binary.asm["ptx"], fn.__name__))
    return rows


_AUDIT_CASES = (
    *((dtype, (3, 4, 67, m, 32), dense) for dtype in ("fp32", "bf16")
      for m, dense in ((5, False), (19, False), (19, True), (33, False))),
    ("fp32", (2, 4, 67, 33, 63), True),
    ("bf16", (2, 4, 64, 33, 64), True),
)


def _audit_config(dtype, shape, dense):
    b, h, l, m, d = shape
    with torch.device("meta"):
        q = torch.empty(b, h, l, d, dtype=torch.float32 if dtype == "fp32" else torch.bfloat16)
        k = q.new_empty(b, h, m, d)
        bias = torch.empty(b, h, l if dense else 1, m)
        _, settings, warps = _config(q, k, k, torch.empty(h), bias, torch.empty(b, m, dtype=torch.bool))
    return dict(zip(("DENSE", "BQ", "BM", "BD"), settings[4:], strict=True)), warps


def audit_sm103a():
    """Assemble the actual launch configurations offline, independently of GPU JIT."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    rows = []
    with patch.object(g51.g45, "_WORK", _WORK):
        for fn in (_cosine_fwd, _cosine_bwd):
            for dtype, shape, dense in _AUDIT_CASES:
                tile, warps = _audit_config(dtype, shape, dense)
                ptrs = ["*" + dtype]*3 + ["*fp32", "*fp32", "*i1", "*fp32"]
                if fn is _cosine_bwd:
                    ptrs += ["*" + dtype] + ["*fp32"]*4
                sig = dict(zip(fn.arg_names, ptrs + ["i32"]*4 + ["constexpr"]*4, strict=True))
                aligned = list(range(len(ptrs)))
                aligned.extend(len(ptrs) + i for i, n in enumerate(shape[1:]) if n % 16 == 0)
                attrs = {(i,): [["tt.divisibility", 16]] for i in aligned}
                src = ASTSource(fn, signature=sig, constexprs=tile, attrs=attrs)
                obj = triton.compile(src, target=GPUTarget("cuda", 103, 32),
                                     options=dict(num_warps=warps, enable_fp_fusion=True))
                row = g51.g45._audit_ptx(obj.asm["ptx"], fn.__name__)
                rows.append(dict(row, dtype=dtype, shape_BHLMD=list(shape), **tile))
    return rows


_VARIANTS = ("a0_control", "writer_aux_only", "a1b_pos_bank", "cosine_bank")
_INSTALL = dict(cosine_bank=install_g56_cosine_bank, writer_aux_only=install_g56_writer_aux_only)


def _worker(variant, warmup, iters):
    from second_opt.vos.sm103_speedups import g13_walnut_fast_stack_v1 as walnut
    from torch._dynamo.utils import counters, graph_break_reasons
    from torch._functorch import config

    gpu = g51.g42._gpu()
    hashes = _verify()
    arm = g51._ARMS[int(variant != "a0_control")]
    banked = arm == "a1b_pos_bank"
    writer = variant == "writer_aux_only"
    carry = banked and not writer
    with patch.object(g51, "_WORK", _WORK):
        h = g51._harness(warmup, iters)
    build, create, apply = h.build, h.optimizer, walnut.apply_walnut_fast_stack_v1
    update = g46.models._update_objbank_output
    probe = g51._WriterProbe()
    state = {}
    reset = torch.cuda.reset_peak_memory_stats

    def measure(fn, *args, **kw):
        probe.calls += 1
        if probe.calls <= warmup * h.GA:
            with probe:
                return fn(*args, **kw)
        return fn(*args, **kw)

    def observe(*args, **kw):
        if not carry or bank.update_object_bank_post_chunk is not g51.update_object_bank_post_chunk:
            raise RuntimeError("unexpected state update")
        return measure(update, *args, **kw)

    def auxiliary(aux, **kw):
        if aux["mid"]["writer_tok"].grad_fn is None or "hidden_bank" in aux["mid"]:
            raise RuntimeError("unexpected auxiliary branch")
        return measure(compute_objbank_writer_aux_loss, aux, **kw)

    def reset_peak():
        gc.collect()
        reset()

    with ExitStack() as stack:
        def prepare(cfg, device):
            model, partition = build(cfg, device)
            if bool(model.config.objbank_v11_gates) != banked:
                raise RuntimeError("invalid v302 gates")
            if variant in _INSTALL:
                state["mode"] = stack.enter_context(_INSTALL[variant](model))
                partition = g46.models.partition_vos_model(model)
                mid = state["mode"].mid
                if {id(x) for x in partition.graft_tensors} != {id(x) for x in mid.parameters() if x.requires_grad}:
                    raise RuntimeError("incomplete trainable bank partition")
            state.update(cfg=cfg, partition=partition)
            return model, partition

        def install(model, *args, **kw):
            handle = stack.enter_context(apply(model, *args, **kw))
            opt = state["optimizer"] = create(state["cfg"], state["partition"])
            stack.enter_context(g51.install_pr2g_master_stack(model, opt, banked, enable_g46=True))
            return handle

        h.build, h.optimizer = prepare, lambda *_: state["optimizer"]
        if writer:
            make_step = h.make_step

            def writer_step(*args, **kw):
                # The pinned step imports its loss once. Preserve its native carry loop.
                with patch.object(bank, "compute_objbank_writer_aux_loss", auxiliary):
                    return make_step(*args, **kw)

            h.make_step = writer_step
        counters.clear()
        graph_break_reasons.clear()
        with (patch.object(walnut, "apply_walnut_fast_stack_v1", install),
              patch.object(g46.models, "_update_objbank_output", observe),
              patch.object(torch.cuda, "reset_peak_memory_stats", reset_peak),
              config.patch(backward_pass_autocast="off")):
            row = h.run_arm(arm, False)
        if variant in _INSTALL:
            lease = state["mode"]
            mid = lease.mid
            if not lease.active or mid.writer_proj.weight.grad is None:
                raise RuntimeError("inactive writer")
            row["writer_grad_norm"] = mid.writer_proj.weight.grad.norm().item()
            if not writer:
                row["tau"] = mid.tau.detach().tolist()
                row["bias_grad_norm"] = mid.cosine_bias.grad.norm().item()
                row["tau_grad_norm"] = mid.tau.grad.norm().item()
        status = g46.g46_status()
        if (not g51.g51_status()["active"] or not status["active"] or hashes != _verify()
                or probe.calls != int(banked) * h.GA * (warmup + iters) or probe.scalars or probe.dynamic):
            raise RuntimeError(f"inactive provider or writer sync {vars(probe)}")
        row.update(arm=arm, variant=variant, spec=g51._SPECS[arm], gpu=gpu, objbank_v11_gates=banked,
                   g51=g51.g51_status(), g46_levers=status["levers"], g46_hits=status["kernel_hits"],
                   g42_hits=g51.g42.g42_status()["hits"], g45_hits=g51.g45.g45_status()["kernel_hits"],
                   state_updates=probe.calls if carry else 0, stateless_loss_calls=probe.calls if writer else 0,
                   bank_item_syncs=probe.scalars, bank_dynamic_reads=probe.dynamic, probed_bank_ops=probe.ops,
                   graph_breaks=max(len(graph_break_reasons), sum(counters["graph_break"].values())),
                   unique_graphs=counters["stats"]["unique_graphs"], source_digest=g51._digest(hashes),
                   device_ptx=_device_ptx())
        return row


def _microbench(warmup, iters):
    """Measure each VJP with a fresh forward graph. Include custom-op dispatch."""
    g51.g42._gpu()
    torch.manual_seed(5601)
    result = {}
    b, h, length, d = 2, 4, 16 * 64 * 64, 32
    for m in (5, 19):
        def sample(n):
            x = torch.randn(b, n, h, d, device="cuda", dtype=torch.bfloat16)
            return x.transpose(1, 2).requires_grad_()

        tau = torch.full((h,), 8., device="cuda", requires_grad=True)
        bias = torch.zeros(h, m, device="cuda", requires_grad=True)
        live = torch.rand(b, m, device="cuda") > .25
        live[:, 0] = True
        args = sample(length), sample(m), sample(m), tau, bias
        dy = torch.randn_like(args[0], dtype=torch.float32)
        dy /= dy.norm()
        functions = dict(eager=eager_cosine_bank_attention, fused=cosine_bank_attention)
        outputs = []
        for fn in functions.values():
            y = fn(*args, live)
            outputs.append((y.detach(), *torch.autograd.grad(y, args, dy)))
        errors = {name: (a.float() - b_.float()).abs().max().item()
                  for name, a, b_ in zip(("out", "dq", "dk", "dv", "dtau", "dbias"), *outputs, strict=True)}
        del outputs, y
        times = {name: [] for name in functions}
        for order in (list(functions), list(reversed(functions))):
            for name in order:
                fn = functions[name]
                events = []
                torch.cuda.synchronize()
                for i in range(warmup + iters):
                    start, split, stop = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                    start.record()
                    y = fn(*args, live)
                    split.record()
                    torch.autograd.grad(y, args, dy)
                    stop.record()
                    if i >= warmup:
                        events.append((start, split, stop))
                torch.cuda.synchronize()
                times[name].extend([[a.elapsed_time(c)*1000, c.elapsed_time(z)*1000] for a, c, z in events])
        medians = {name: dict(fwd_us=statistics.median(a for a, _ in rows),
                              bwd_us=statistics.median(b_ for _, b_ in rows),
                              fwd_bwd_us=statistics.median(sum(r) for r in rows))
                   for name, rows in times.items()}
        speedup = {key.removesuffix("_us"): v / medians["fused"][key] for key, v in medians["eager"].items()}
        result[str(m)] = dict(shape_BHLMD=[b, h, length, m, d], dtype="bfloat16", max_abs=errors,
                              samples_fwd_bwd_us=times, speedup=speedup, **medians)
        print("microbench", m, medians, speedup, errors, flush=True)
    return dict(cases=result, device_ptx=_device_ptx())


def _run(label, args, tree=_SRC, **env):
    paths = (tree, tree.parent, _REPO, _TESTS.parent)
    settings = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), OMP_NUM_THREADS="2")
    settings.pop("G56_GPU_REPORT", None)
    settings.update(env)
    log = _WORK / (label + ".log")
    with log.open("w") as stream:
        code = subprocess.call([sys.executable, "-B", *args], cwd=_WORK, env=settings, stdout=stream,
                               stderr=subprocess.STDOUT)
    out = log.read_text()
    if code:
        if (label.startswith("upstream_") and code == 1 and "1 failed, 317 passed, 1 deselected" in out
                and "FileNotFoundError: Fork directory does not exist" in out and "fork_step179817" in out
                and "::test_pr2g_matched_4k_v294_screen_specs_parity" in out):
            return None
        raise RuntimeError(f"{log} failed ({code})\n{out[:1200]}\n{out[-2400:]}")
    return out


def _pytest(label, tree=_SRC, *, mode=None, fixture=False, gpu=False):
    if mode:
        cmd = ["-c", f"import {_TESTS.stem} as t; raise SystemExit(t._regression({mode!r}, {fixture!r}))"]
    else:
        cmd = ["-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", str(_TESTS)]
    env = dict(G56_GPU_REPORT=str(_WORK / "gpu.json")) if gpu else dict(CUDA_VISIBLE_DEVICES="")
    out = _run(label, cmd, tree, **env)
    if out is None:
        return None
    match = re.search(r"^(\d+ passed(?:, \d+ (?:skipped|deselected))?)", out, re.M)
    if (not match or (tree == _SRC and "skipped" in match[1])
            or (mode and match[1] != "318 passed, 1 deselected")):
        raise RuntimeError(f"incomplete test run {label}")
    print(label, match[1], flush=True)
    return match[1]


def _regress(mode):
    result = _pytest("upstream_" + mode, mode=mode)
    if result is None:
        return dict(unmodified="1 failed, 317 passed, 1 deselected", missing_external_donor="fork_step179817",
                    affected_test="test_pr2g_matched_4k_v294_screen_specs_parity",
                    local_fork_fixture=_pytest("fixture_" + mode, mode=mode, fixture=True))
    return dict(unmodified=result)


def _sources():
    if _MODULE.stat().st_mtime_ns >= _TESTS.stat().st_mtime_ns:
        raise RuntimeError("tests must postdate the module")
    if subprocess.check_output(["git", "diff", "--name-only", "HEAD"], cwd=_REPO):
        raise RuntimeError("tracked files changed")
    for directory in (_REPO, _SRC, _WORK):
        if next(directory.rglob("*.pyc"), None):
            raise RuntimeError(f"bytecode under {directory}")
    return _verify()


def _save(path, data):
    stage = _WORK / (path.name + ".stage")
    stage.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def _cpu():
    from concurrent.futures import ThreadPoolExecutor

    files = _sources()
    with ThreadPoolExecutor(max_workers=5) as pool:
        regression = {mode: pool.submit(_regress, mode) for mode in _INSTALL}
        runs = {name: pool.submit(_pytest, "cpu_" + name, tree) for name, tree in g51._TREES.items()}
        audit = audit_sm103a()
        result = dict(files_sha256=files, audit_sm103a=audit,
                      cpu={key: job.result() for key, job in runs.items()},
                      regression={key: job.result() for key, job in regression.items()})
    if _sources() != files:
        raise RuntimeError("sources changed during CPU validation")
    _save(_WORK / "cpu.json", result)
    print(result["regression"], flush=True)


def _check_row(row, name, hashes):
    arm = g51._ARMS[int(name != "a0_control")]
    cfg = g51._spec(arm)
    banked = arm == g51._ARMS[1]
    carry = banked and name != "writer_aux_only"
    expected = dict(variant=name, arm=arm, spec=g51._SPECS[arm], seed=cfg["seed"], mode=cfg["objbank_mode"],
                    objbank_v11_gates=banked, chunk_carry_len=3, preset=cfg["model_preset"], optimizer=cfg["optimizer"],
                    writer_aux_weight=float(cfg["objbank_writer_aux_weight"]), graph_breaks=0, bank_item_syncs=0,
                    bank_dynamic_reads=0, state_updates=24 if carry else 0,
                    stateless_loss_calls=24 if name == "writer_aux_only" else 0,
                    g46_levers=["g26a", "g26b"], g46_hits=g46._expected_hits(6, 6),
                    g42_hits=24, g45_hits=dict.fromkeys(g51.g45._FAST, 48), source_digest=g51._digest(hashes))
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"{name} unexpected {key} = {row.get(key)}")
    master = row["g51"]
    times = row["step_ms"]
    if (not master["active"] or not master["enable_g46"] or master["enable_bank"] != banked
            or master["version"] != "v2" or "GB300" not in row["gpu"] or row["unique_graphs"] < 1
            or (row["probed_bank_ops"] > 0) != banked or not row["fast_stack"] or row["parameters"] <= 0
            or len(times) != 6 or len(row[g51._LOSSES]) != 12 or not all(map(math.isfinite, row[g51._LOSSES]))
            or not all(math.isfinite(t) and t > 0 for t in [*times, row["peak_alloc_GiB"]])
            or statistics.mean(times) != row["ms_per_step"] or statistics.median(times) != row["median_ms_per_step"]):
        raise ValueError(f"incomplete training trace for {name}")
    if name in _INSTALL and not row["writer_grad_norm"] > 0:
        raise ValueError("starved writer")
    if name == "cosine_bank":
        if (not row["tau_grad_norm"] > 0 or not row["bias_grad_norm"] > 0
                or len(row["tau"]) != 4 or row["tau"] == [8.]*4):
            raise ValueError("cosine parameters did not train")
        _check_ptx(row["device_ptx"])
    elif row["device_ptx"]:
        raise ValueError("unexpected cosine dispatch")


def _check_ptx(rows):
    if {row["kernel"] for row in rows} != {"_cosine_fwd", "_cosine_bwd"}:
        raise ValueError("missing G56 kernel")
    for row in rows:
        if (row["target"] != "sm_103a" or row["spill_bytes_by_mode"] != dict.fromkeys(("O3", "RA2", "RUL2"), 0)
                or any(row[k] for k in ("stack", "spill_stores", "spill_loads", "atomics", "div64", "pred_barriers"))
                or any(row["by_mode"][mode][key] for mode in g51.g45._MODES
                       for key in ("stack", "spill_stores", "spill_loads"))):
            raise ValueError("unsafe PTX")


def _summary(report):
    summary = {}
    for name in _VARIANTS:
        rows = [report[k][name] for k in ("forward", "reverse")]
        base = "a1b_pos_bank" if name == "cosine_bank" else "a0_control"
        ms = statistics.mean(r["median_ms_per_step"] for r in rows)
        peak = max(r["peak_alloc_GiB"] for r in rows)
        summary[name] = dict(ms_per_step=ms, peak_alloc_GiB=peak, baseline=base,
                             delta_ms=ms-summary[base]["ms_per_step"] if base != name else 0.,
                             delta_GiB=peak-summary[base]["peak_alloc_GiB"] if base != name else 0.)
    return summary


def _check_tests(report):
    files, gpu = report["files_sha256"], report["gpu_tests"]
    if (gpu["files_sha256"] != files or "GB300" not in gpu["gpu"]
            or report["pytest_gpu1_pr2g"] != report["cpu"]["pr2g"]
            or set(report["cpu"]) != set(g51._TREES)
            or not all(re.fullmatch(r"[1-9]\d* passed(?:, \d+ skipped)?", x) for x in report["cpu"].values())
            or set(report["regression"]) != set(_INSTALL)):
        raise ValueError("missing test evidence")
    for row in report["regression"].values():
        if row["unmodified"] != "318 passed, 1 deselected" and not (
                row["unmodified"] == "1 failed, 317 passed, 1 deselected"
                and row["missing_external_donor"] == "fork_step179817"
                and row["local_fork_fixture"] == "318 passed, 1 deselected"):
            raise ValueError("unexpected upstream failure")
    carry = gpu["writer_carry"]
    if (carry["chunks"] != 3 or carry["eval_frames"] != 9 or not carry["ops"]
            or carry["bank_state_reads"] or carry["bank_item_syncs"] or carry["bank_dynamic_reads"]):
        raise ValueError("writer carry or eval regression")
    if (gpu["sharp_logit_range"] != [-8., 8.] or not gpu["zero_weight_provisional"]
            or len(gpu["boundaries"]) != 8 or any(gpu["boundaries"].values())
            or gpu["encoder_nan_count"] != {"native": 0, "g51": 0}
            or gpu["fullgraph"] != dict.fromkeys(["attention", *_INSTALL], True)
            or set(gpu["opcheck"]) != {"forward", "backward"}
            or any(set(x.values()) != {"SUCCESS"} for x in gpu["opcheck"].values())
            or len(gpu["parity"]) != len(_AUDIT_CASES) or set(gpu["writer"]) != {"k1", "k2"}):
        raise ValueError("incomplete op or integration evidence")
    for mode in _INSTALL:
        ddp = gpu["ddp"][mode]
        if (not ddp["static_graph"] or ddp["backend"] != "nccl" or ddp["steps"] != 3
                or len(gpu["causal"][mode]) != 3 or any(r["future_grad_max_abs"] or r["prefix_delta_max_abs"]
                                                         for r in gpu["causal"][mode])):
            raise ValueError("DDP or causality regression")
    for row in gpu["writer"].values():
        if (row["loss_max_abs"] or row["grad_max_abs"] or row["bank_item_syncs"]
                or row["bank_state_reads"] or not row["ops"]):
            raise ValueError("writer-only regression")
    for key, errors in gpu["parity"].items():
        _check_errors(errors, 1e-5 if "float32" in key else 1e-3)
    _check_ptx(gpu["device_ptx"])
    _check_ptx(report["audit_sm103a"])
    expected = {(kernel, *case) for kernel in ("_cosine_fwd", "_cosine_bwd") for case in _AUDIT_CASES}
    rows = report["audit_sm103a"]
    if (len(rows) != len(expected) or
            {(r["kernel"], r["dtype"], tuple(r["shape_BHLMD"]), r["DENSE"]) for r in rows} != expected):
        raise ValueError("offline audit coverage")
    for row in rows:
        tile, _ = _audit_config(row["dtype"], row["shape_BHLMD"], row["DENSE"])
        if any(row[key] != value for key, value in tile.items()):
            raise ValueError("offline tile mismatch")


def _check_errors(errors, limit):
    if (set(errors) != {"out", "dq", "dk", "dv", "dtau", "dbias"}
            or not all(0 <= x <= limit for x in errors.values())):
        raise ValueError(f"parity gate {limit} failed {errors}")


def _validate(report):
    if (report["version"] != _VERSION or report["wave"] != _WAVE or report["stale_sections"] != []
            or report["commit"] != _COMMIT or report["files_sha256"] != _sources()
            or report["graph_breaks"] or report["bank_item_syncs"]
            or (report["warmup"], report["iters"], report["mbs"], report["ga"]) != (6, 6, 2, 2)):
        raise ValueError("stale or invalid report")
    _check_tests(report)
    micro = report["microbench"]
    _check_ptx(micro["device_ptx"])
    for key in ("5", "19"):
        case = micro["cases"][key]
        _check_errors(case["max_abs"], 1e-3)
        for fn in ("eager", "fused"):
            times = case["samples_fwd_bwd_us"][fn]
            if (len(times) != 12 or not all(a > 0 and b > 0 for a, b in times)
                    or case[fn]["fwd_bwd_us"] != statistics.median(sum(t) for t in times)):
                raise ValueError("missing microbenchmark samples")
        for metric in ("fwd", "bwd", "fwd_bwd"):
            units = metric + "_us"
            if case["speedup"][metric] != case["eager"][units] / case["fused"][units]:
                raise ValueError("invalid speedup")
    for section, order in (("forward", _VARIANTS), ("reverse", _VARIANTS[::-1])):
        if tuple(report[section]) != order:
            raise ValueError("unexpected replay order")
        for name in order:
            _check_row(report[section][name], name, report["files_sha256"])
    if report["summary"] != _summary(report):
        raise ValueError("incorrect summary")


def _bench(warmup, iters):
    gpu = g51.g42._gpu()
    files = _sources()
    result = json.loads((_WORK / "cpu.json").read_text())
    if result["files_sha256"] != files:
        raise RuntimeError("rerun --cpu for current sources")
    (_WORK / "gpu.json").unlink(missing_ok=True)
    result.update(wave=_WAVE, version=_VERSION, commit=_COMMIT, g51_commit="76b2b06", stale_sections=[],
                  src=str(_SRC), scratch=str(_WORK), gpu=gpu, cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
                  cuda_device_order=os.environ["CUDA_DEVICE_ORDER"], torch_version=torch.__version__,
                  triton_version=triton.__version__, ptxas=g51.g45._MODES, warmup=warmup, iters=iters, mbs=2, ga=2,
                  resolution=1024, frames=16, protocol="v302 fresh weights, synthetic resident clips, fixed LR",
                  aggregate="Mean of forward and reverse step medians, maximum of peak allocated GiB",
                  parity="Maximum absolute error for unit-norm random output cotangents. FP32 attention math.",
                  pytest_gpu1_pr2g=_pytest("gpu1", gpu=True),
                  gpu_tests=json.loads((_WORK / "gpu.json").read_text()))
    _check_tests(result)
    # Keep the coordinating process free of large live CUDA allocations.
    out = _run("micro", [str(_MODULE), "--micro", "--warmup", str(warmup), "--iters", str(iters)])
    result["microbench"] = json.loads(next(x[10:] for x in out.splitlines() if x.startswith("G56_MICRO ")))
    for key, case in result["microbench"]["cases"].items():
        print("micro", key, case["speedup"], case["max_abs"], flush=True)
        _check_errors(case["max_abs"], 1e-3)
    for section, order in (("forward", _VARIANTS), ("reverse", _VARIANTS[::-1])):
        result[section] = {}
        for name in order:
            label = f"{section}_{name}"
            print("Running", label, flush=True)
            out = _run(label, [str(_MODULE), "--worker", name, "--warmup", str(warmup), "--iters", str(iters)])
            row, = [json.loads(x.removeprefix("G56_RESULT ")) for x in out.splitlines() if x.startswith("G56_RESULT ")]
            _check_row(row, name, files)
            result[section][name] = row
            _save(_WORK / "progress.json", result)
            print(label, row["median_ms_per_step"], row["peak_alloc_GiB"], flush=True)
    rows = [row for section in ("forward", "reverse") for row in result[section].values()]
    result.update(summary=_summary(result), graph_breaks=sum(r["graph_breaks"] for r in rows),
                  bank_item_syncs=sum(r["bank_item_syncs"] for r in rows))
    _validate(result)
    _save(_OUTPUT, result)
    print(json.dumps(result["summary"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for flag in ("cpu", "bench", "audit", "micro", "verify"):
        action.add_argument("--" + flag, action="store_true")
    action.add_argument("--worker", choices=_VARIANTS, help=argparse.SUPPRESS)
    parser.add_argument("--warmup", type=int, choices=[6], default=6)
    parser.add_argument("--iters", type=int, choices=[6], default=6)
    args = parser.parse_args()
    if args.worker:
        print("G56_RESULT", json.dumps(_worker(args.worker, args.warmup, args.iters), allow_nan=False))
    elif args.cpu:
        _cpu()
    elif args.audit:
        print(json.dumps(audit_sm103a(), indent=2))
    elif args.micro:
        print("G56_MICRO", json.dumps(_microbench(args.warmup, args.iters), allow_nan=False))
    elif args.verify:
        _validate(json.loads(_OUTPUT.read_text()))
        if _OUTPUT.stat().st_mtime_ns <= _TESTS.stat().st_mtime_ns:
            raise RuntimeError("report predates tests")
        print("Verified", _OUTPUT)
    else:
        _bench(args.warmup, args.iters)


if __name__ == "__main__":
    main()
