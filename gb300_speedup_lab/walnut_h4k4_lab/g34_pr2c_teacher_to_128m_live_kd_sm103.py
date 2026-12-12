"""G34 PR-2D live distillation for sm_103a (compatible with PR-2C).

Use LiveKDBridge as a context manager around a frozen PR-2C teacher and a
Phase-7 student. A chunk contains the pinned prompt in slot zero followed
by new frames. Pass result.next_state only to the next chronological chunk
of the same batch of tracks. Start each episode with None. Keep one state
per accumulation lane. The teacher sees the whole clip. Only the loss sees
teacher outputs. Online inference uses the trained student alone.

The unit-temperature objective per valid query is mean pixel Bernoulli KL
from mask logits plus bank re-ID margin KL weighted by p(1-p), where p is
the detached teacher mask probability. Presence KL has weight 0.1 (mean of
final and independent heads for A1d). No extra inference parameters.
"""
from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import re
import statistics
import tempfile
import threading
import time
from contextvars import ContextVar
from pathlib import Path
from typing import NamedTuple, TYPE_CHECKING

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor, nn

if TYPE_CHECKING:
    from second_opt.vos.object_bank_v1 import ObjectBankState

BENCH_JSON = Path("/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g34_pr2c_live_kd_gb300_bench.json")
ARMS = {"a1b": "pos_bank", "a1d": "pos_drm_presence"}
CASES = ((512, 4, 1), (1024, 2, 2))
_BLOCK = 256


class Targets(NamedTuple):
    mask: Tensor       # B,T,K,H,W
    occ: Tensor        # B,T,K
    presence: Tensor   # B,T,K (same as occ for A1b)
    margin: Tensor     # B,T,K,h,w


class ChunkResult(NamedTuple):
    loss: Tensor
    mask_logits: Tensor
    occ_logits: Tensor
    next_state: ObjectBankState


def _validate(s, o, m, p, a, bank, valid):
    if s.ndim != 5 or s.shape != m.shape or bank.ndim != 5 or bank.shape[:3] != s.shape[:3]:
        raise ValueError("mask and bank must have matching B,T,K axes and masks must have identical grids")
    if any(x.shape != s.shape[:3] for x in (o, p, a, valid)):
        raise ValueError("presence and validity must be [B,T,K]")
    if min(*s.shape, *bank.shape[-2:]) < 1 or s.shape[1] < 2:
        raise ValueError("expected nonempty grids and prompt followed by at least one query")
    if s.shape[-2] % bank.shape[-2] or s.shape[-1] % bank.shape[-1]:
        raise ValueError("bank must tile the mask grid exactly")
    if s.numel() >= 2**31 or o.numel() > 65535:
        raise ValueError("exceeds int32 pixel or grid-y range")
    if valid.dtype != torch.bool or any(x.dtype not in (torch.float32, torch.bfloat16)
                                       for x in (s, o, m, p, a, bank)):
        raise TypeError("expected FP32 or BF16 logits and boolean validity")
    if any(x.device != s.device or x.layout != torch.strided for x in (s, o, m, p, a, bank, valid)):
        raise ValueError("all inputs must be strided tensors on one device")


def _local_terms(d, tail, skew):
    # Taylor-expand softplus(t+d) - softplus(t) - sigmoid(t)*d through
    # d**5 and differentiate the same polynomial. For |d| <= 1/8 the
    # leading quadratic survives even when the two log partitions round alike.
    v = tail * (1. - tail)
    c3 = skew / 6.
    c4 = (1. - 6. * v) / 24.
    c5 = skew * (1. - 12. * v) / 120.
    loss = v * d * d * (.5 + d * (c3 + d * (c4 + d * c5)))
    slope = v * d * (1. + d * (3. * c3 + d * (4. * c4 + d * 5. * c5)))
    return loss, slope


_local_terms_kernel = triton.jit(_local_terms)


def _tail_terms(x):
    # Keep exp(-|x|/2) factored until after multiplication by large logits.
    # root is sqrt(p*(1-p)), still normal when the tail is subnormal.
    half = torch.exp(-.5 * x.abs())
    root = half / (1. + half * half)
    return half, root, half * root


def _near_terms(s, t, tail):
    d = s - t
    near = d.abs() <= .125
    skew = torch.where(t >= 0, 2. * tail - 1., 1. - 2. * tail)
    return near, *_local_terms(torch.where(near, d, 0.), tail, skew)


def _kl(s, t):
    # Work in the less likely class so sigmoid(t) rounding to one cannot
    # erase its contribution. Choose the right derivative at s == 0.
    x = torch.where(s >= 0, s, -s)
    y = t.abs()
    half, root, tail = _tail_terms(t)
    same = (s >= 0) == (t >= 0)
    linear = torch.where(same, (half * (x - y)) * root, (1. - tail) * x - tail * y)
    near, local, _ = _near_terms(s, t, tail)
    return torch.where(near, local, linear + (torch.log1p(torch.exp(-x)) - torch.log1p(half * half)))


def _slope(s, t):
    px, py = _tail_terms(s)[2], _tail_terms(t)[2]
    delta = torch.where((s >= 0) == (t >= 0), py, 1. - py) - px
    near, _, local = _near_terms(s, t, py)
    return torch.where(near, local, torch.where(s >= 0, delta, -delta))


def _reference(s, o, m, p, a, bank, valid, *, slopes=True):
    # Mask before nonlinearities so excluded NaNs cannot poison the backward.
    pixel = valid[..., None, None]
    s, m, bank = (torch.where(pixel, x.float(), 0.) for x in (s, m, bank))
    o, p, a = (torch.where(valid, x.float(), 0.) for x in (o, p, a))
    up = F.interpolate(bank.flatten(0, 1), size=s.shape[-2:], mode="nearest").reshape_as(s)
    root = _tail_terms(m.detach())[1]
    # Both pixel and query sums can exceed FP32 even for a finite FP32 mean.
    mask = (_kl(s, m) + root * (root * _kl(s, up))).mean((-1, -2), dtype=torch.float64)
    presence = 0.05 * _kl(o, p) + 0.05 * _kl(o, a)
    loss = (mask + presence).sum()
    if not slopes:
        return loss
    ds = _slope(s, m) + root * (root * _slope(s, up))
    do = 0.05 * (_slope(o, p) + _slope(o, a))
    return loss, ds.contiguous(), do.contiguous()


@triton.jit
def _tail_and_log1p(x):
    # Compensated log1p for the Triton interpreter as well as CUDA.
    # Recover the rounding error in 1 + e, including when it rounds to 1.
    half = tl.exp(-.5 * tl.abs(x))
    e = half * half
    u = 1. + e
    correction = (e - (u - 1.)) / u
    root = half / u
    return half, root, half * root, tl.log(u) + correction


@triton.jit
def _kl_slope(x, y, px, sx, half, root, py, sy):
    same = (x >= 0.) == (y >= 0.)
    linear = tl.where(same, (half * (tl.abs(x) - tl.abs(y))) * root, (1. - py) * tl.abs(x) - py * tl.abs(y))
    delta = tl.where(same, py, 1. - py) - px
    d = x - y
    near = tl.abs(d) <= .125
    skew = tl.where(y >= 0., 2. * py - 1., 1. - 2. * py)
    local, slope = _local_terms_kernel(tl.where(near, d, 0.), py, skew)
    return tl.where(near, local, linear + (sx - sy)), tl.where(near, slope, tl.where(x >= 0., delta, -delta))


@triton.jit
def _pair(x, y, z, bank: tl.constexpr):
    # Share the student's tail probability and log partition across labels.
    _, _, px, sx = _tail_and_log1p(x)
    hy, ry, py, sy = _tail_and_log1p(y)
    hz, rz, pz, sz = _tail_and_log1p(z)
    kl_y, dy = _kl_slope(x, y, px, sx, hy, ry, py, sy)
    kl_z, dz = _kl_slope(x, z, px, sx, hz, rz, pz, sz)
    if bank:
        return kl_y + ry * (ry * kl_z), dy + ry * (ry * dz)
    else:
        return 0.05 * kl_y + 0.05 * kl_z, 0.05 * (dy + dz)


@triton.jit(do_not_specialize=["HW", "W", "BH", "BW", "SY", "SX"],
            do_not_specialize_on_alignment=list(range(16)))
def _transfer(S, O, M, P, A, Bank, Valid, Part, DS, DO, HW, W, BH, BW, SY, SX, BLOCK: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    i = tile * BLOCK + tl.arange(0, BLOCK)
    keep = tl.load(Valid + row) != 0
    mask = i < tl.where(keep, HW, 0)
    off = row * HW + i
    # Match PyTorch nearest's FP32 scale then floor, including boundaries
    # such as column 41 of 82 where 41 * float32(2/82) rounds below 1.
    by = tl.minimum(((i // W).to(tl.float32) * SY).to(tl.int32), BH - 1)
    bx = tl.minimum(((i % W).to(tl.float32) * SX).to(tl.int32), BW - 1)
    b = (row * BH + by) * BW + bx
    x = tl.load(S + off, mask, 0.).to(tl.float32)
    y = tl.load(M + off, mask, 0.).to(tl.float32)
    z = tl.load(Bank + b, mask, 0.).to(tl.float32)
    loss, dx = _pair(x, y, z, bank=True)
    tl.store(DS + off, dx, i < HW)
    # A scaled FP32 reduction can still round a finite mean to infinity.
    total = tl.sum(loss.to(tl.float64) * (1.0 / HW), 0)
    # One warp owns one tile. Tile zero also owns this track's presence.
    if tile == 0:
        occ = tl.where(keep, tl.load(O + row), 0.)
        base = tl.where(keep, tl.load(P + row), 0.)
        aux = tl.where(keep, tl.load(A + row), 0.)
        pres, dp = _pair(occ, base, aux, bank=False)
        tl.store(DO + row, dp)
        total += pres.to(tl.float64)
    tl.store(Part + row * tl.num_programs(0) + tile, total)


def _launch(s, o, m, p, a, bank, valid):
    h, w = s.shape[-2:]
    bh, bw = bank.shape[-2:]
    tiles = triton.cdiv(h * w, _BLOCK)
    parts = s.new_empty((o.numel(), tiles), dtype=torch.float64)
    ds, do = s.new_empty(s.shape, dtype=torch.float32), o.new_empty(o.shape, dtype=torch.float32)
    _transfer[(tiles, o.numel())](s, o, m, p, a, bank, valid, parts, ds, do,
                                 h * w, w, bh, bw, bh / h, bw / w, _BLOCK, num_warps=1)
    return parts.sum(), ds, do


@torch.library.custom_op("g34_pr2c::transfer", mutates_args=())
def transfer(s: Tensor, o: Tensor, m: Tensor, p: Tensor, a: Tensor, bank: Tensor,
             valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """FP64 sum of per-query losses and unscaled FP32 slopes. Only s and o receive gradients."""
    _validate(s, o, m, p, a, bank, valid)
    if s.is_cuda and torch.cuda.get_device_capability(s.device) == (10, 3):
        with torch.cuda.device(s.device):
            args = (s, o.float(), m, p.float(), a.float(), bank.float(), valid)
            return _launch(*(x.resolve_neg().contiguous() for x in args))
    return _reference(s, o, m, p, a, bank, valid)


@transfer.register_fake
def _fake(s, o, m, p, a, bank, valid):
    _validate(s, o, m, p, a, bank, valid)
    return (s.new_empty((), dtype=torch.float64), s.new_empty(s.shape, dtype=torch.float32),
            o.new_empty(o.shape, dtype=torch.float32))


def _setup(ctx, inputs, output):
    s, o = inputs[:2]
    ctx.dtypes = s.dtype, o.dtype
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*output[1:])


def _backward(ctx, grad, _ds, _do):
    ds, do = ctx.saved_tensors
    # Defer pixel normalization until after upstream scaling (AMP / GA).
    return ((ds * (grad / (ds.shape[-1] * ds.shape[-2]))).to(ctx.dtypes[0]),
            (do * grad).to(ctx.dtypes[1]), None, None, None, None, None)


transfer.register_autograd(_backward, setup_context=_setup)


def live_kd_loss(mask: Tensor, occ: Tensor, targets: Targets, valid: Tensor | None = None,
                 *, fused: bool = True) -> Tensor:
    """Mean over valid B,T,K query rows. The prompt never contributes."""
    query = (torch.arange(mask.shape[1], device=mask.device) != 0)[None, :, None]
    if valid is None:
        valid = query.expand(mask.shape[:3])
    else:
        if valid.dtype != torch.bool or valid.shape != mask.shape[:3]:
            raise ValueError("valid must be boolean [B,T,K]")
        valid = valid & query
    args = (mask, occ, *(x.detach() for x in targets), valid)
    if fused:
        numerator = transfer(*args)[0]
    else:
        _validate(*args)
        numerator = _reference(*args, slopes=False)
    return (numerator / valid.sum().clamp_min(1)).float()


def audit_sm103a():
    """Compile every mask precision pair offline. All other operands have fixed ABI."""
    with tempfile.TemporaryDirectory() as scratch, triton.knobs.cache.scope():
        triton.knobs.cache.dir = scratch
        return _audit(scratch)


def _audit(scratch):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import scan, ptxas_stats

    rows = []
    for student in ("*bf16", "*fp32"):
        for teacher in ("*bf16", "*fp32"):
            types = [student, "*fp32", teacher, "*fp32", "*fp32", "*fp32", "*i1",
                     "*fp64", "*fp32", "*fp32"] + ["i32"] * 4 + ["fp32", "fp32", "constexpr"]
            source = ASTSource(_transfer, signature=dict(zip(_transfer.arg_names, types, strict=True)),
                               constexprs={"BLOCK": _BLOCK})
            ptx = triton.compile(source, target=GPUTarget("cuda", 103, 32), options={"num_warps": 1}).asm["ptx"]
            counts = dict(atomics=len(re.findall(r"\b(?:atom|red)\.", ptx)),
                          div64=len(re.findall(r"\b(?:div|rem)\.[su]64\b", ptx)),
                          predicated_barriers=len(re.findall(r"@!?%p\d+\s+bar(?:rier)?\.", ptx)))
            if ".target sm_103a" not in ptx or any(counts.values()) or scan(ptx):
                raise RuntimeError(f"unsafe transfer PTX {counts}")
            for mode, flags in (("O3", ("-O3",)), ("RA2", ("-O3", "-lineinfo", "--regAllocOptLevel=2")),
                                ("RUL2", ("-O3", "--register-usage-level=2"))):
                regs, stack, st, ld = ptxas_stats(ptx, flag_sets=(flags,), tmp_dir=scratch)
                if not regs or stack or st or ld:
                    raise RuntimeError(f"transfer {mode} failed {regs, stack, st, ld}")
                rows.append(dict(student=student, teacher=teacher, mode=mode, registers=regs, stack=stack,
                                 spill_stores=st, spill_loads=ld, **counts))
    return rows


def _full_chunk_ic2(module, args, kwargs):
    # PR-2C added this keyword after G29 v9. G29 IC2 implements full clips.
    if kwargs.pop("query_only_last_n", None) is not None:
        raise ValueError("live KD requires full chunks, not suffix decoding")


def _adapt_teacher_qkv(module, stack):
    # PR-2D always passes packed_topk. G29's instance override predates
    # this keyword. Preserve the native path for packed KV and its metadata.
    legacy = vars(module).get("_forward_from_qkv")
    if legacy is None:
        return

    def forward(*args, packed_topk=False, **kwargs):
        if packed_topk:
            return type(module)._forward_from_qkv(module, *args, packed_topk=True, **kwargs)
        return legacy(*args, **kwargs)

    stack.callback(setattr, module, "_forward_from_qkv", legacy)
    module._forward_from_qkv = forward


def _validity_mask(mask, name, device):
    if mask.is_floating_point() and not torch.isfinite(mask).all():
        raise ValueError(f"{name} must contain only finite values")
    return mask.to(device=device, dtype=torch.bool)


def _prepare_chunk(frames, prompt, valid_frame_mask, valid_objects):
    """Validate before either forward and keep padding out of temporal mixing."""
    if frames.ndim != 5 or frames.shape[1] < 2 or frames.shape[2] != 3:
        raise ValueError("expected [B,T,3,H,W] with at least one query")
    b, t = frames.shape[:2]
    if prompt.ndim == 3:
        prompt = prompt[:, None]
    if prompt.ndim != 4 or prompt.shape[0] != b or prompt.shape[1] < 1 or prompt.shape[-2:] != frames.shape[-2:]:
        raise ValueError("prompt must be [B,K,H,W] or [B,H,W] on the frame grid")
    k = prompt.shape[1]
    if valid_frame_mask is None and valid_objects is None:
        return frames, prompt, None, None
    valid = torch.ones((b, t, k), device=frames.device, dtype=torch.bool)
    if valid_frame_mask is not None:
        if valid_frame_mask.shape != (b, t):
            raise ValueError("valid_frame_mask must be [B,T]")
        valid &= _validity_mask(valid_frame_mask, "valid_frame_mask", frames.device)[:, :, None]
    if valid_objects is not None:
        if valid_objects.shape != (b, k):
            raise ValueError("valid_objects must be [B,K]")
        valid_objects = _validity_mask(valid_objects, "valid_objects", frames.device)
        valid &= valid_objects[:, None, :]
    # Even a zero loss gradient can multiply a NaN saved by a convolution.
    # Keep the same autograd/DDP graph for batches with no valid rows.
    frames = frames.masked_fill(~valid.any(dim=2)[:, :, None, None, None], 0.)
    prompt = prompt.masked_fill(~valid.any(dim=1)[:, :, None, None], 0.)
    return frames, prompt, valid_objects, valid


def _purge_recovered_negatives(old, new):
    # PR-2C predates the U-FV3-59 purge. On PR-2D the native writer has
    # already invalidated these slots. Match its default max_anchor_sim_cap.
    if old is None or new.mode != ARMS["a1d"]:
        return
    recovered = torch.cat((new.prompt_valid & ~old.prompt_valid, new.part_valid & ~old.part_valid), dim=1)
    anchors = torch.cat((new.prompt_proto, new.immutable_part_protos), dim=1)
    for valid, protos, fields in (
        (new.drm_valid, new.drm_protos, (new.drm_strength, new.drm_age)),
        (new.prov_neg_valid, new.prov_neg_protos, (new.prov_neg_count, new.prov_neg_age, new.prov_neg_centroid)),
    ):
        collision = (protos @ anchors.transpose(1, 2)) > 0.80
        purge = valid & (collision & recovered[:, None, :]).any(dim=-1)
        valid &= ~purge
        for field in (protos, *fields):
            field.masked_fill_(purge if field.ndim == 2 else purge[..., None], 0)


def _write_bank(config, out, state, valid):
    from second_opt.vos.models import _update_objbank_output

    def write(writer, incoming, count):
        with torch.amp.autocast(device_type=writer["mask_logits"].device.type, enabled=False):
            _update_objbank_output(config, writer, incoming, count)
            new = writer["objbank_next_state"]
            _purge_recovered_negatives(incoming, new)
            return new

    occ = out["occ_logits"]
    t = occ.shape[1]
    # Match PR-2D eligibility without changing the teacher's KD targets or
    # treating a bad observation as padding that stops the track clock.
    eligible = torch.isfinite(out["mask_logits"]).all((-2, -1))
    if valid is None:
        return write(dict(out, occ_logits=occ.masked_fill(~eligible, torch.nan)), state, t - 1)

    # PR-2C skips admissions for NaN occupancy, but ages DRM and advances
    # timestamps before checking eligibility. Commit only active rows over
    # each run of constant validity, so gaps never affect later admissions.
    masked_occ = occ.masked_fill(~(valid & eligible), torch.nan)
    # A pinned prompt can seed missing anchors without advancing query time.
    # If the entire batch lacks queries, a single zero-query write also
    # gives fully padded rows a detached empty or cloned state.
    has_query = valid[:, 1:].any(dim=1)
    prompt_only = (valid[:, 0] & ~has_query).reshape(-1)
    changes = (valid[:, 2:] != valid[:, 1:-1]).any(dim=(0, 2))
    boundaries = torch.cat((prompt_only.any().view(1), changes, has_query.any().view(1)))
    stops = (boundaries.cpu().nonzero().flatten() + 1).tolist()
    start = 1
    for stop in stops or [1]:
        active = prompt_only if stop == 1 else valid[:, start].reshape(-1)
        mid = out["objbank_aux"]["mid"].copy()
        for key in ("writer_tok", "admit_prob", "s_pos_map"):
            mid[key] = mid[key][:, :stop]
        # Padded rows must also stay cold on the first chunk.
        for key in ("live_prompt_valid", "live_part_valid"):
            mid[key] = mid[key] & active[:, None]
        writer = dict(mask_logits=out["mask_logits"][:, :stop], occ_logits=masked_occ[:, :stop],
                      objbank_aux={"mid": mid})
        if out.get("pred_iou") is not None:
            writer["pred_iou"] = out["pred_iou"][:, :stop]
        new = write(writer, state, stop - start)
        if stop == 1:
            state = new
            continue
        if state is None:
            new.global_frame_step.masked_fill_(~active, 0)
        else:
            for name, value in vars(new).items():
                if isinstance(value, Tensor):
                    keep = active.view(-1, *([1] * (value.ndim - 1)))
                    torch.where(keep, value, getattr(state, name), out=value)
        state = new
        start = stop
    return state


def _extract(out, mode, state):
    from second_opt.vos.object_bank_v1 import ObjectBankState

    mask, occ = out["mask_logits"], out["occ_logits"]
    b, t, k = mask.shape[:3]
    aux = out["objbank_aux"]
    margin = aux["mid"]["reid_margin_map"]
    if margin.ndim != 4 or margin.shape[:2] != (b * k, t):
        raise ValueError("expected PR-2C margin [B*K,T,h,w]")
    margin = margin.reshape(b, k, t, *margin.shape[-2:]).transpose(1, 2)
    presence = occ
    if mode == ARMS["a1d"]:
        presence = aux["dec"]["aux_presence_logit"].reshape(b, k, t).transpose(1, 2)
    if not isinstance(state, ObjectBankState) or state.mode != mode or state.prompt_proto.size(0) != b * k:
        raise RuntimeError("PR-2C writer did not return the expected state")
    return Targets(mask.detach(), occ.detach(), presence.detach(), margin.detach()), state


class _TeacherCall:
    """Keep hook identities stable for G29's versioned MXFP8 weight cache.

    G29 returns a fixed set of logits. Collect PR-2C side outputs at the
    actual model root, without hiding it from the G29 trunk conversion.
    """

    def __init__(self, teacher, stack):
        self.active = ContextVar("g34_teacher_call", default=None)
        stack.enter_context(teacher.register_forward_pre_hook(self.supply, with_kwargs=True))
        stack.enter_context(teacher.register_forward_hook(self.receive))

    def supply(self, module, args, kwargs):
        call = self.active.get()
        if call is not None:
            kwargs.update(call[0])

    def receive(self, module, args, out):
        call = self.active.get()
        if call is not None:
            # The post-chunk writer needs the full midpoint features and IoU.
            call[1].update(objbank_aux=out["objbank_aux"], pred_iou=out.get("pred_iou"))

    def run(self, runner, frames, prompt, valid_objects, kwargs):
        captured = {}
        token = self.active.set((kwargs, captured))
        try:
            logits = runner(frames, prompt, valid_objects=valid_objects)
            return {**logits, **captured}
        finally:
            self.active.reset(token)


def _requires_single_object(model):
    return getattr(model, "anchor_tok", None) is not None and getattr(model, "id_bank", None) is None


def _validate_student(raw, *, fast):
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2
    from second_opt.vos.hier_rec_mem_triton import S8RecMemBlock
    from second_opt.vos.hyena_nd import HyenaND3D
    from second_opt.vos.models import (
        AdjacentFrameCostVolume, CutieDRMSlotModule, DecoderIterCorr2Pass,
        MidTrunkDualCorrBlockV3, S8WindowFusionV2, SelfBootstrappedMultiFrameBank,
    )

    cfg = raw.config
    if not cfg.causal_temporal or cfg.objbank_mode != "none":
        raise ValueError("student must be strict causal and have no object bank")
    if (cfg.use_sprint_vos or getattr(raw, "sprint_fusion", None) is not None) and (
        cfg.num_registers > 0 or cfg.delta_num_anchors > 0
        or getattr(raw, "registers", None) is not None or getattr(raw, "anchor_tok", None) is not None
    ):
        raise ValueError("causal student with use_sprint_vos requires zero prefix registers and anchors")
    for flag in ("corr_bidir_adj", "use_s8_win_fusion", "use_s8_recmem", "use_cutie_drm"):
        if getattr(cfg, flag):
            raise ValueError(f"causal student requires {flag}=False")
    if any(kind not in ("A", "G", "H") for kind in cfg.layer_pattern) or (
        tuple(cfg.layer_pattern) != tuple(block.kind for block in raw.blocks)
    ):
        raise ValueError("causal student layer_pattern must match the A/G/H blocks")
    if any(not block.causal_temporal for block in raw.blocks):
        raise ValueError("noncausal student block")
    if not fast:
        # G29 guards the fast path. Eager PR-2C can mistake a packed
        # residual for a full grid of equal length and gather future values.
        for block in raw.blocks:
            mixer = block.mixer
            if (block.kind == "A" and block.use_value_resid and mixer.asym_kv_pool
                    and mixer.asym_kv_topk_k > 0 and mixer.asym_kv_v0_resid_mode != "off"
                    and "v0_layout" not in inspect.signature(mixer.build_v0_asym_topk).parameters):
                raise ValueError(f"causal eager Top-K {mixer.asym_kv_v0_resid_mode} requires packed v0_layout support")
    if not cfg.mfbank_causal_best:
        raise ValueError("MFBank student requires mfbank_causal_best=True")

    # External models may have changed their config since construction.
    for mod in raw.modules():
        if isinstance(mod, AdjacentFrameCostVolume) and mod.bidir:
            raise ValueError("causal student requires corr_bidir_adj=False on all cost volumes")
        if isinstance(mod, S8WindowFusionV2):
            raise ValueError("causal student requires use_s8_win_fusion=False")
        if isinstance(mod, S8RecMemBlock):
            raise ValueError("causal student requires use_s8_recmem=False")
        if isinstance(mod, CutieDRMSlotModule):
            raise ValueError("causal student requires use_cutie_drm=False")
        if isinstance(mod, MidTrunkDualCorrBlockV3) and not mod.causal_temporal:
            raise ValueError("MFBank midpoint requires causal_temporal=True")
        if isinstance(mod, SelfBootstrappedMultiFrameBank) and not (mod.causal_temporal and mod.causal_best):
            raise ValueError("MFBank requires causal_temporal=True and causal_best=True")
        if isinstance(mod, FrameChunkGatedDeltaNet2) and mod.bidirectional:
            raise ValueError("GDN2 student requires bidirectional=False")
        if isinstance(mod, HyenaND3D) and (
            not mod.causal_temporal or mod.spatial_temporal_mode == "3d" or cfg.spatial_temporal_mode == "3d"
        ):
            raise ValueError("student requires separable causal Hyena (spatial_temporal_mode cannot be 3d)")
        if isinstance(mod, DecoderIterCorr2Pass) and not (cfg.ic2_causal_proto and mod.ic2_causal_proto):
            raise ValueError("IC2 student requires ic2_causal_proto=True on both config and decoder")


def _validate_disjoint(teacher, student):
    # A DLPack slice can start a new storage inside another allocation.
    # Sweep half-open byte intervals, allowing aliases within each model.
    intervals = {}
    teacher_ids = set()
    error = "teacher and student must have disjoint weights and buffers"
    for owner, model in enumerate((teacher, student)):
        for tensor in (*model.parameters(), *model.buffers()):
            if owner == 0:
                teacher_ids.add(id(tensor))
            elif id(tensor) in teacher_ids:
                raise ValueError(error)
            storage = tensor.untyped_storage()
            start, size = storage.data_ptr(), storage.nbytes()
            if start and size:
                intervals.setdefault(tensor.device, []).append((start, start + size, owner))
    for ranges in intervals.values():
        ends = [0, 0]
        for start, stop, owner in sorted(ranges):
            if start < ends[1 - owner]:
                raise ValueError(error)
            ends[owner] = max(ends[owner], stop)


class LiveKDBridge:
    """Own the G29 handles, never the optimizer or an implicit sequence cache.

    Supply a raw student or DDP(student, static_graph=True). Backpropagate
    result.loss inside the context. The caller controls accumulation and steps.
    """

    def __init__(self, teacher: nn.Module, student: nn.Module, *, fast: bool = True):
        from second_opt.vos.models import DecoderIterCorr2Pass
        from second_opt.vos.object_bank_v1 import normalize_objbank_mode
        from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29

        raw = student.module if isinstance(student, nn.parallel.DistributedDataParallel) else student
        self.mode = normalize_objbank_mode(teacher.config.objbank_mode)
        if self.mode not in ARMS.values():
            raise ValueError("expected A1b or A1d teacher")
        _validate_student(raw, fast=fast)
        _validate_disjoint(teacher, raw)
        self._single_object = _requires_single_object(raw)
        self._teacher_single_object = _requires_single_object(teacher)
        self.student, self.teacher = student, teacher
        self.fast = fast
        self._lock = threading.RLock()
        self._closed = False
        self.guard = None
        with contextlib.ExitStack() as stack:
            if fast:
                from second_opt.vos.attention_3d import FlashAttention3D

                # Each teacher forward must read that call's incoming snapshot.
                self.runner = stack.enter_context(g29.build_g29_fast_fv3_teacher_v2(
                    teacher, use_compile=False, use_cudagraph=False, use_inference_mode=False,
                    fp8_sdpa_eval=True))
                self._call = _TeacherCall(teacher, stack)
                for mod in teacher.modules():
                    if isinstance(mod, FlashAttention3D):
                        _adapt_teacher_qkv(mod, stack)
                self.guard = stack.enter_context(g29.install_g29_student(
                    raw, use_fp8_staircase=True, enable_strict_causal_guard=True,
                    enable_hyena_tc_fft_btchw=next(raw.parameters()).is_cuda))
                for net in (teacher, raw):
                    for mod in net.modules():
                        if isinstance(mod, DecoderIterCorr2Pass):
                            stack.enter_context(mod.register_forward_pre_hook(_full_chunk_ic2, with_kwargs=True))
            else:
                self.runner = teacher
                for module in teacher.modules():
                    stack.callback(setattr, module, "training", module.training)
                for param in teacher.parameters():
                    stack.callback(param.requires_grad_, param.requires_grad)
                teacher.eval().requires_grad_(False)
            self._stack = stack.pop_all()

    def close(self):
        with self._lock:
            self._closed = True
            self._stack.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def teacher_chunk(self, frames, prompt, state=None, *, valid_objects=None, valid_frame_mask=None):
        """Read once, then seed missing anchors and advance time only for valid queries."""
        with self._lock, torch.no_grad():
            inputs = _prepare_chunk(frames, prompt, valid_frame_mask, valid_objects)
            return self._teacher_chunk(*inputs, state)

    @torch.no_grad()
    def _teacher_chunk(self, frames, prompt, valid_objects, valid, state):
        if self._closed:
            raise RuntimeError("closed bridge")
        if self._teacher_single_object and prompt.shape[1] != 1:
            raise ValueError("teacher prompt anchors without a multi-object ID bank require K=1")
        kwargs = dict(objbank_state=state, update_objbank_state=False)
        if self.fast:
            raw = self._call.run(self.runner, frames, prompt, valid_objects, kwargs)
        else:
            raw = self.teacher(frames, prompt, valid_objects=valid_objects, return_aux=False, **kwargs)
        next_state = _write_bank(self.teacher.config, raw, state, valid)
        return _extract(raw, self.mode, next_state)

    def __call__(self, frames, prompt, state=None, *, valid_objects=None, valid_frame_mask=None):
        with self._lock:
            frames, prompt, valid_objects, valid = _prepare_chunk(frames, prompt, valid_frame_mask, valid_objects)
            if self._single_object and prompt.shape[1] > 1:
                raise ValueError("student prompt anchors without a multi-object ID bank require K=1")
            targets, next_state = self._teacher_chunk(frames, prompt, valid_objects, valid, state)
            out = self.student(frames, prompt, valid_objects=valid_objects, return_aux=False)
            mask, occ = out["mask_logits"], out["occ_logits"]
            loss = live_kd_loss(mask, occ, targets, valid, fused=self.fast)
            if isinstance(self.student, nn.parallel.DistributedDataParallel):
                # DDP's first static-graph sink sees all returned tensors.
                # IC2 detaches both auxiliary predictions before pass two.
                # Keep their reducer hooks live on later iterations as well.
                # Empty slices have zero gradient even for nonfinite logits.
                for key in ("pass1_mask_logits_s4", "unc_logits"):
                    aux = out.get(key)
                    if aux is not None:
                        loss = loss + aux[:0].sum(dtype=torch.float32)
            return ChunkResult(loss, mask, occ, next_state)


def build_student(device, *, size=512, t_len=16):
    """128M SlimB+IC2 with online QM-K2 and no unstreamable prefix tokens."""
    from gb300_speedup_lab.walnut_h4k4_lab.phase7_128m_online_distill import build_phase7_student_128m

    return build_phase7_student_128m(
        device, img_size=size, t_len=t_len, with_qm=True,
        extra_model_kwargs=dict(hyena_backend="triton" if torch.device(device).type == "cuda" else "pytorch",
                                mfbank_causal_best=True, ic2_causal_proto=True,
                                num_registers=0, delta_num_anchors=0))


def online_student(student, *, capacity=16):
    """After training and bridge teardown, call reset(frame0, prompt), then step(frame_t)."""
    from gb300_speedup_lab.walnut_h4k4_lab.g28_128m_o1_stream_sm103 import (
        G28B2SlimB128MStreamEngine, G28B2StreamConfig)

    cuda = next(student.parameters()).is_cuda
    return G28B2SlimB128MStreamEngine(student, G28B2StreamConfig(
        k_mem=capacity, prefix_mode="reject", cuda_graph=cuda, compile_regions=cuda))


def build_teacher(arm, device):
    """Use the checked-out v270 screen's 400M-active HHAAHHAA preset and graft geometry."""
    from second_opt.vos import object_bank_v1
    from second_opt.vos.models import build_vos_model, VOSModelConfig

    mode = object_bank_v1.normalize_objbank_mode(arm)
    if mode not in ARMS.values():
        raise ValueError("expected A1b or A1d teacher")
    key = next(k for k, v in ARMS.items() if v == mode)
    specs = Path(object_bank_v1.__file__).resolve().parents[3] / "results_vos" / "specs"
    spec = json.loads((specs / f"pr2_screen_v270_{key}_{mode}.json").read_text())
    defaults = spec["defaults"]
    flags = defaults["extra_args"]
    opts = {k: v for k, v in defaults.items() if k in VOSModelConfig.__dataclass_fields__}
    opts.update(defaults["model_kwargs"])
    for k in ("layer_pattern", "gmoe_layer_indices"):
        opts[k] = tuple(opts[k])
    for k in ("use_v_rmsnorm", "vis_pre_into_mfbank", "scale_norm_dustbin", "s4_occ_scale_norm"):
        opts[k] = "--" + k.replace("_", "-") in flags
    opts["use_s4_occ_iou_head"] = "--s4-occ-iou-head" in flags
    opts.update(img_size=int(flags[flags.index("--model-ref-img-size") + 1]), t_len=16,
                hyena_backend="triton", use_fp8_sdpa=defaults["fp8_sdpa"])
    if opts["objbank_mode"] != mode:
        raise ValueError("unexpected PR-2C screen mode")
    return build_vos_model(spec["runs"][0]["model_preset"], **opts).to(device)


@torch.no_grad()
def _future_leak(student, frames, prompt):
    """Replay identical RNG with a changed suffix, outside the timing window."""
    cut = frames.shape[1] // 2
    perturbed = frames.clone()
    perturbed[:, cut:].neg_()
    prefix = []
    devices = [frames.device] if frames.is_cuda else []
    for x in (frames, perturbed):
        with torch.random.fork_rng(devices=devices):
            out = student(x, prompt, return_aux=False)
            prefix.append([out[k][:, :cut].float() for k in ("mask_logits", "occ_logits")])
    delta = torch.stack([(a - b).abs().amax() for a, b in zip(*prefix, strict=True)]).amax().item()
    if delta != 0.:
        raise RuntimeError(f"student future-frame leak {delta}")
    return delta


def _measure(arm, size, mbs, ga, fast, iterations):
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29

    torch.manual_seed(1414)
    teacher = build_teacher(arm, "cuda")
    student = build_student("cuda", size=size).train()
    optimizer = torch.optim.SGD(student.parameters(), lr=1e-4, foreach=True)
    generator = torch.Generator(device="cuda").manual_seed(3461)
    frames = torch.empty(ga, mbs, 16, 3, size, size, device="cuda")
    frames[:, :, 0].uniform_(-1, 1, generator=generator)
    prompt = (frames[:, :, 0, :1] > 0).float()
    states = [None] * ga
    times, losses = [], []
    with LiveKDBridge(teacher, student, fast=fast) as bridge:
        g29.reset_g29_stats()
        for step in range(iterations + 2):
            # Each lane is a distinct video batch. Keep RGB0 and prompt fixed.
            frames[:, :, 1:].uniform_(-1, 1, generator=generator)
            torch.cuda.synchronize()
            if step == 2:
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            total = 0.
            for lane in range(ga):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = bridge(frames[lane], prompt[lane], states[lane])
                    loss = result.loss / ga
                states[lane] = result.next_state
                loss.backward()
                total = total + loss.detach()
                del result, loss
            if fast:
                g29.finalize_g29_qm_grads(student)
            optimizer.step()
            torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - start)
            if step >= 2:
                times.append(elapsed)
                losses.append(total.item())
        if not all((s.global_frame_step == 15 * (iterations + 2)).all().item() for s in states):
            raise RuntimeError("lost sequential carry")
        peak, stats = torch.cuda.max_memory_allocated(), g29.get_g29_stats()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            leak = _future_leak(student, frames[0], prompt[0])
        return dict(median_ms=statistics.median(times), step_ms=times, losses=losses,
                    peak_bytes=peak, g29=stats, future_frame_max_abs=leak,
                    teacher_parameters=sum(p.numel() for p in teacher.parameters()),
                    student_parameters=sum(p.numel() for p in student.parameters()))


def benchmark(path=BENCH_JSON, *, iterations=5):
    if iterations < 1:
        raise ValueError("iterations must be positive")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        raise RuntimeError("--bench requires a GB300 (sm_103)")
    report = dict(version="v7", stale_sections=[], gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, triton=triton.__version__, audit=audit_sm103a(),
                  workload="seeded synthetic weights and videos, BF16 AMP, teacher + student + KD + backward + SGD",
                  warmup_steps=2, iterations=iterations, comparisons={})
    for arm, mode in ARMS.items():
        rows = report["comparisons"][arm] = {}
        for size, mbs, ga in CASES:
            row = rows[f"{size}:16"] = dict(mode=mode, mbs=mbs, ga=ga)
            for key, fast in (("eager", False), ("g34", True)):
                row[key] = _measure(arm, size, mbs, ga, fast, iterations)
            row["speedup"] = row["eager"]["median_ms"] / row["g34"]["median_ms"]
    # Serialize only a complete, finite comparison. Never merge stale results.
    Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--bench", action="store_true")
    action.add_argument("--audit", action="store_true")
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(benchmark(iterations=args.iterations) if args.bench else audit_sm103a(), indent=2))
