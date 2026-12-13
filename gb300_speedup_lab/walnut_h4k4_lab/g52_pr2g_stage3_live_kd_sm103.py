"""G52-PR2G-Stage3-Soup5-And-V11-LiveKD-SM103 v4.

Pass the loaded 400M teacher and a raw or static-graph DDP student to
Stage3LiveKDBridge. Compile ddp.module in place inside the context, and
keep backward inside it. Only the teacher bank carries between windows.
A missing frame is padding. A real frame without a label is still context
for both networks and an observation for the bank.

--bench uses the B5 and v302 A1b model specs with seeded weights unless
--soup5 is supplied. Online parity is checked in FP32 after bridge teardown.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, closing, contextmanager, nullcontext
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import statistics
import sys
import threading
import time
from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

_ROOT = Path("/home/catid/gb300_runs/alf_128m")
_SRC = _ROOT / "cache/walnut_pr2g_src/src"
_COMMIT = "b79454a4af5d32d8a9e78f698e3ef5d7fd179474"
_WAVE = "G52-PR2G-Stage3-Soup5-And-V11-LiveKD-SM103"
_VERSION = "v4"
BENCH_JSON = _ROOT / "walnut_h4k4_runs/g52_pr2g_stage3_live_kd_gb300_bench.json"
ARMS = {"soup5_bank_free": "none", "a1b_v11_gates": "pos_bank"}
_SPECS = {"soup5_bank_free": "flagship_v3_p2e_b5_1024_clean_v269.json",
          "a1b_v11_gates": "pr2g_screen4k_v302_a1b_pos_bank.json"}
if __name__ == "__main__":
    sys.path[:0] = [str(_SRC), str(Path(__file__).resolve().parents[2])]

from gb300_speedup_lab.walnut_h4k4_lab import g39_pr2e_sliding_window_live_kd_sm103 as g39

g34, g32 = g39.g34, g39.g36.g32
bank = g39.g36.bank
_NATIVE_WRITER = g39._NATIVE_WRITER
_V11 = hasattr(bank, "purge_anchor_colliding_negatives") and (
    "objbank_v11_gates" in inspect.signature(_NATIVE_WRITER).parameters)
_G51 = "gb300_speedup_lab.walnut_h4k4_lab.g51_pr2g_v11_bank_writer_and_master_stack_sm103"
g51 = None
if _V11 and importlib.util.find_spec(_G51) is not None:
    g51 = importlib.import_module(_G51)
_DRM = ("pos_provisional_drm", "pos_drm_presence")
FRONTIERS, sliding_windows = g39.FRONTIERS, g39.sliding_windows
build_student = g39.build_student
ChunkResult = g34.ChunkResult


def online_student(student, *, capacity=16, fp32=True):
    """Bounded reset/step inference on the trained student alone.

    Reset on the prompt and replay the whole window for batch equivalence.
    G28 automatically selects BF16 on CUDA. Use Phase 7 for FP32 parity.
    """
    if not fp32:
        return g39.online_student(student, capacity=capacity)
    from gb300_speedup_lab.walnut_h4k4_lab.phase7_128m_online_distill import (
        Phase7OnlineStreamer, Phase7StreamConfig,
    )

    class Stream(Phase7OnlineStreamer):
        close = Phase7OnlineStreamer.clear

    return Stream(student, Phase7StreamConfig(k_mem=capacity, dtype="float32"))


class Targets(NamedTuple):
    mask: Tensor
    occ: Tensor
    presence: Tensor
    reid_margin: Tensor | None = None

    @property
    def margin(self):
        return self.reid_margin


def _labels(mask, targets):
    # G34's extra term is u(m) * KL(z || s). With z = stopgrad(s)
    # its value and slope are exactly zero, including at s == 0. A zero
    # logit in its place would spuriously teach a probability of 1/2.
    m, p, a, z = targets
    return g34.Targets(m, p, a, mask.detach() if z is None else z)


def live_kd_loss(mask, occ, targets, *, valid_frame_mask=None, supervise_frame_mask=None,
                 valid_objects=None, fused=True):
    return g39.live_kd_loss(mask, occ, _labels(mask, targets), valid_frame_mask=valid_frame_mask,
                            supervise_frame_mask=supervise_frame_mask,
                            valid_objects=valid_objects, fused=fused)


# Share G49's ownership check across simultaneous G52 contexts. Its adapter
# also maintains the attention ledger when G46 or G49 is already installed.
_scope = None
_users = 0


def _protect_decoder(g49, stack):
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29,
    )

    def borrow(master_stack):
        # A master installed inside a bridge shares the same G49 adapter.
        master_stack.enter_context(_decoder_scope())

    master = g49._MASTER
    if master is None:
        g49._scope_ic2(stack)
        g49._swap(stack, g49, "_scope_ic2", borrow)
        return

    # The master already scopes IC2. Only install our own adapter if the
    # master leaves first, after it has restored the underlying G29 hooks.
    original = master["stack"]
    teardown = ExitStack()
    adapter = stack.enter_context(ExitStack())

    @teardown.callback
    def close_master():
        with g29._LOCK:
            try:
                original.close()
            finally:
                _protect_decoder(g49, adapter)

    @stack.callback
    def restore():
        if master["stack"] is teardown:
            master["stack"] = original

    master["stack"] = teardown


@contextmanager
def _decoder_scope():
    global _scope, _users
    from gb300_speedup_lab.walnut_h4k4_lab import g49_pr2f_decoder_and_master_stack_sm103 as g49

    with g49._LOCK:
        if not _users:
            with ExitStack() as stack:
                _protect_decoder(g49, stack)
                _scope = stack.pop_all()
        _users += 1
    try:
        yield
    finally:
        with g49._LOCK:
            _users -= 1
            if not _users:
                _scope.close()
                _scope = None


def _protect_qkv(cls, stack, g29):
    from gb300_speedup_lab.walnut_h4k4_lab import g29_400m_sub900_hyena_conv_attn_sm103 as trunk

    name = "_forward_from_qkv"
    teacher = g29._g28a1
    # Overlapping bridges share G28's first snapshot, regardless of close order.
    with teacher._LOCK:
        original = next((e.prev_val for e in teacher._GLOBAL_SHIMS["entries"]
                         if e.target_obj is cls and e.attr_name == name), cls._forward_from_qkv)

    @stack.callback
    def restore():
        # A banked master installed after the bridge can bury both the
        # student and teacher hooks. Keep its guard, but drop the retired
        # hooks before another student reactivates G29's shared refcount.
        state = g29._MIXER_CLS_STATE
        with g29._LOCK, teacher._LOCK, trunk._LOCK:
            if state["cls_refs"].get(cls, [0])[0] or teacher._GLOBAL_SHIMS["refs"]:
                return
            guard = state["fqkv_buried"].get(cls)
            shim = state["fqkv_shims"].get(cls)
            if guard is not cls._forward_from_qkv or shim is None:
                return
            if getattr(shim._g29_orig, "_g28a_orig", None) is not original:
                return
            for i, (owner, attr, previous, installed) in enumerate(trunk._slots):
                if owner is cls and attr == name and previous is shim and installed is guard:
                    cls._forward_from_qkv = trunk._guard_qkv(original)
                    trunk._slots[i] = (cls, name, original, cls._forward_from_qkv)
                    state["fqkv_buried"].pop(cls)
                    break


def _adapt_teacher_qkv(module, stack):
    legacy = vars(module).get("_forward_from_qkv")
    if legacy is None:
        return

    def forward(*args, **kwargs):
        # PR-2G tags residual geometry and validates packed producer layouts.
        # Only strip the default metadata on G29's plain projection path.
        if (kwargs.get("packed_topk") or kwargs.get("v0_layout") is not None
                or kwargs.get("_v0_validated_by_forward")):
            return type(module)._forward_from_qkv(module, *args, **kwargs)
        for key in ("packed_topk", "v0_layout", "_v0_validated_by_forward"):
            kwargs.pop(key, None)
        return legacy(*args, **kwargs)

    stack.callback(setattr, module, "_forward_from_qkv", legacy)
    module._forward_from_qkv = forward


def _adapt_student_attention(module, stack, g29):
    if not hasattr(module, "_inspect_causal_attn_mask"):
        return
    inspect_mask = module._inspect_causal_attn_mask
    validate = module._validate_v0_resid_layout

    def inspect_mask_layout(mask, **kwargs):
        # G29 synthesizes and verifies this physical staircase at both
        # projection entry points. PR-2G's tensor slicing and dense mask
        # intersection apply only to ordinary masks.
        if isinstance(mask, g29.G29StaircaseMask):
            return False, None
        return inspect_mask(mask, **kwargs)

    def validate_layout(*args, **kwargs):
        kwargs["causal_flag"] = True
        return validate(*args, **kwargs)

    for key, fn in (("_inspect_causal_attn_mask", inspect_mask_layout),
                    ("_validate_v0_resid_layout", validate_layout)):
        if key in vars(module):
            stack.callback(setattr, module, key, vars(module)[key])
        else:
            stack.callback(delattr, module, key)
        setattr(module, key, fn)


class Stage3LiveKDBridge(g39.LiveKDBridge):
    """Frozen G29 teacher, causal G29 student and query-normalized G34 KL.

    Use boolean masks for compiled calls. For DDP, wrap the student first,
    enter the bridge, then call ddp.module.compile(fullgraph=True).
    The bridge reduces counts over the student's process group, including
    when a rank has no labels. Carry result.next_state explicitly.
    """

    def __init__(self, teacher, student, *, fast=True, fused_writer=None):
        from second_opt.vos.models import DecoderIterCorr2Pass
        from second_opt.vos.attention_3d import FlashAttention3D
        from gb300_speedup_lab.walnut_h4k4_lab import (
            g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29,
        )

        raw = student.module if isinstance(student, nn.parallel.DistributedDataParallel) else student
        if bank is None:
            raise ValueError("Stage 3 requires a PR-2 causal student with IC2 and MFBank guards")
        self.mode = bank.normalize_objbank_mode(teacher.config.objbank_mode)
        if self.mode not in ("none", "pos_bank", *_DRM):
            raise ValueError("expected a bank-free or positive-bank teacher")
        if getattr(teacher.config, "objbank_v11_gates", False) and not _V11:
            raise ValueError("objbank_v11_gates requires PR-2G")
        g34._validate_student(raw, fast=fast)
        g34._validate_disjoint(teacher, raw)
        self._single_object = g34._requires_single_object(raw)
        self._teacher_single_object = g34._requires_single_object(teacher)
        self.teacher, self.student = teacher, student
        self.fast = fast
        self.fused_writer = fast if fused_writer is None else fused_writer
        self._lock = threading.RLock()
        self._closed = False
        self.guard = None
        with ExitStack() as stack:
            if fast:
                stack.enter_context(_decoder_scope())
                _protect_qkv(FlashAttention3D, stack, g29)
                self.runner = stack.enter_context(g29.build_g29_fast_fv3_teacher_v2(
                    teacher, use_compile=False, use_cudagraph=False, use_inference_mode=False,
                    fp8_sdpa_eval=True))
                if self.mode != "none":
                    self._call = g34._TeacherCall(teacher, stack)
                for module in teacher.modules():
                    if isinstance(module, FlashAttention3D):
                        _adapt_teacher_qkv(module, stack)
                self.guard = stack.enter_context(g29.install_g29_student(
                    raw, use_fp8_staircase=True, enable_strict_causal_guard=True,
                    enable_hyena_tc_fft_btchw=next(raw.parameters()).is_cuda))
                for block in raw.blocks:
                    if isinstance(block.mixer, FlashAttention3D):
                        _adapt_student_attention(block.mixer, stack, g29)
                for net in (teacher, raw):
                    for module in net.modules():
                        if isinstance(module, DecoderIterCorr2Pass):
                            stack.enter_context(module.register_forward_pre_hook(
                                g34._full_chunk_ic2, with_kwargs=True))
            else:
                self.runner = teacher
                for module in teacher.modules():
                    stack.callback(setattr, module, "training", module.training)
                for param in teacher.parameters():
                    stack.callback(param.requires_grad_, param.requires_grad)
                teacher.eval().requires_grad_(False)
            self._stack = stack.pop_all()

    @torch.no_grad()
    def _read_write(self, frames, prompt, objects, context, state, n):
        if self._closed:
            raise RuntimeError("closed bridge")
        if self._teacher_single_object and prompt.size(1) != 1:
            raise ValueError("teacher requires K=1")
        free = self.mode == "none"
        if torch.compiler.is_compiling() and not free and not self.fused_writer:
            raise RuntimeError("compiled calls require fused_writer=True")
        if free and state is not None:
            raise ValueError("bank-free teacher cannot consume a bank")
        kwargs = {} if free else dict(objbank_state=state, update_objbank_state=False)
        if self.fast and not torch.compiler.is_compiling():
            if free:
                out = self.runner(frames, prompt, valid_objects=objects)
            else:
                out = self._call.run(self.runner, frames, prompt, objects, kwargs)
        else:
            out = self.teacher(frames, prompt, valid_objects=objects, return_aux=False, **kwargs)
        mask, occ = out["mask_logits"].detach(), out["occ_logits"].detach()
        if free:
            return Targets(mask, occ, occ), None
        new = _write_bank(self.teacher.config, out, state, n, fused=self.fused_writer,
                          valid=context, valid_objects=objects)
        b, t, k = occ.shape
        aux = out["objbank_aux"]
        margin = aux["mid"]["reid_margin_map"].detach().unflatten(0, (b, k)).transpose(1, 2)
        presence = occ
        if self.mode == "pos_drm_presence":
            presence = aux["dec"]["aux_presence_logit"].detach().reshape(b, k, t).transpose(1, 2)
        return Targets(mask, occ, presence, margin), new

    def __call__(self, frames, prompt, state=None, *, valid_objects=None, valid_frame_mask=None,
                 supervise_frame_mask=None, objbank_update_last_n=None):
        with nullcontext() if torch.compiler.is_compiling() else self._lock:
            g39._check_masks(valid_frame_mask, valid_objects, supervise_frame_mask)
            frames, prompt, objects, context = g39._prepare_chunk(
                frames, prompt, valid_frame_mask, valid_objects)
            if self._single_object and prompt.size(1) != 1:
                raise ValueError("student requires K=1")
            b, t = frames.shape[:2]
            n = g39._count(t, objbank_update_last_n)
            rows = g39._supervision(context, supervise_frame_mask, (b, t, prompt.size(1)), frames.device)
            targets, new = self._read_write(frames, prompt, objects, context, state, n)
            out = self.student(frames, prompt, valid_objects=objects, return_aux=False)
            mask, occ = out["mask_logits"], out["occ_logits"]
            labels = _labels(mask, targets)
            if isinstance(self.student, nn.parallel.DistributedDataParallel):
                loss = g39._ddp_kd_loss(mask, occ, labels, rows, fused=self.fast,
                                       group=self.student.process_group)
                # Static DDP also needs reducer hooks on IC2's detached heads.
                for key in ("pass1_mask_logits_s4", "unc_logits"):
                    if out.get(key) is not None:
                        loss = loss + out[key][:0].sum(dtype=torch.float32)
            else:
                loss = g34.live_kd_loss(mask, occ, labels, rows, fused=self.fast)
            return ChunkResult(loss, mask, occ, new)


LiveKDBridge = Stage3LiveKDBridge


@torch.no_grad()
def restore_bank(state, *, objbank_v11_gates=True):
    """Sanitize a deserialized snapshot once, before the first read."""
    if not _V11:
        return g39.restore_bank(state)
    from second_opt.vos.graft_harness import clone_detached_tree

    state = clone_detached_tree(state)
    if state is not None and state.mode in ("pos_bank", *_DRM):
        with torch.autocast(state.prompt_proto.device.type, enabled=False):
            bank.purge_anchor_colliding_negatives(
                state, 0.78 if objbank_v11_gates else 0.80,
                include_live_positives=True, live_pos_sim_cap=0.72)
    return state


def _clear_pending(s, clear):
    g32.base._clear_pending(s, clear)
    s.prov_neg_age.masked_fill_(clear, 0)
    s.prov_neg_centroid.masked_fill_(clear[..., None], 0.)


def _selected(x, idx):
    return x.gather(1, idx[:, None, None].expand(-1, 1, x.size(-1)))[:, 0]


def _negative_step(s, active, pos, accept, recognizable, neg, center, mine, cap, decay, min_obs):
    """Serial over observations, parallel over tracks. All slot indices stay on device."""
    pending, live = s.prov_neg_valid, s.drm_valid
    if live.size(1):
        age = live & active[:, None]
        s.drm_age += age.int()
        s.drm_strength = torch.where(age.any(1, keepdim=True), s.drm_strength * decay, s.drm_strength)
        collision = accept[:, None] & (g32.base._similarity(s.drm_protos, pos) >= .72)
        clear = age & ((s.drm_strength < .15) | collision)
        s.drm_valid = live = live & ~clear
        s.drm_age.masked_fill_(clear, 0)
        s.drm_strength.masked_fill_(clear, 0.)
        s.drm_protos.masked_fill_(clear[..., None], 0.)
    if not pending.size(1):
        return
    age = pending & active[:, None]
    s.prov_neg_age += age.int()
    collision = accept[:, None] & (g32.base._similarity(s.prov_neg_protos, pos) >= .72)
    _clear_pending(s, age & ((s.prov_neg_age > 12) | collision))
    pending = s.prov_neg_valid

    anchors = torch.cat((s.prompt_proto, s.immutable_part_protos), 1)
    valid = torch.cat((s.prompt_valid, s.part_valid), 1)
    positives = torch.cat((s.recent_protos, s.long_protos), 1)
    visible = torch.cat((s.recent_valid, s.long_valid), 1)

    def safe(vec):
        # Compare even a normalized blend again. It can be closer to a
        # positive than either operand. The live cap is strictly exclusive.
        ok = valid.any(1) & (g32._valid_max(anchors, valid, vec[:, None])[:, 0] <= cap)
        if visible.size(1):
            ok &= g32._valid_max(positives, visible, vec[:, None])[:, 0] < .72
        return ok & ~((accept | recognizable) & (g32._dots(vec, pos).double() >= .72))

    mine = mine & safe(neg)
    if live.size(1):
        scores = g32.base._similarity(s.drm_protos, neg).masked_fill(~live, -2.)
        best, idx = scores.max(1)
        matched = best.double() >= .84
        blend = g32._unit(.8 * _selected(s.drm_protos, idx) + .2 * neg)
        hit = g32._slots(live, idx, mine & matched & safe(blend))
        s.drm_protos = g32._put(s.drm_protos, hit, blend)
        s.drm_strength = torch.where(hit, (s.drm_strength + .25).clamp_max(1.), s.drm_strength)
        s.drm_age.masked_fill_(hit, 0)
        mine &= ~matched

    score = g32.base._similarity(s.prov_neg_protos, neg)
    match = pending & (score >= .76) & ((s.prov_neg_centroid - center[:, None]).norm(dim=-1) <= .60)
    found = match.any(1)
    idx = torch.where(found, score.masked_fill(~match, -2.).argmax(1),
                      g32._choose(pending, -s.prov_neg_age.float()))
    blend = g32._unit(.65 * _selected(s.prov_neg_protos, idx) + .35 * neg)
    hit = g32._slots(pending, idx, mine & (~found | safe(blend)))
    s.prov_neg_protos = g32._put(s.prov_neg_protos, hit, torch.where(found[:, None], blend, neg))
    loc = .5 * _selected(s.prov_neg_centroid, idx) + .5 * center
    s.prov_neg_centroid = g32._put(s.prov_neg_centroid, hit, torch.where(found[:, None], loc, center))
    s.prov_neg_valid = pending | hit
    s.prov_neg_age.masked_fill_(hit, 0)
    count = torch.where(found[:, None], s.prov_neg_count + 1, 1)
    s.prov_neg_count = torch.where(hit, count, s.prov_neg_count)
    if live.size(1):
        promote = hit & found[:, None] & (count >= min_obs)
        dst = g32._slots(live, g32._choose(live, s.drm_strength), promote.any(1))
        s.drm_protos = g32._put(s.drm_protos, dst, blend)
        s.drm_strength.masked_fill_(dst, 1.)
        s.drm_age.masked_fill_(dst, 0)
        s.drm_valid = live | dst
        _clear_pending(s, promote)


def _advance(s, mid, mask, occ, iou, n, valid, v11, decay, min_obs):
    b, t, k, height, width = mask.shape
    bk = b * k
    z = mid["writer_tok"][:, -n:].float()
    h, w = z.shape[2:4]
    z = z.flatten(2, 3)

    def frontier(x):
        if x.shape[:3] == (b, t, k):
            return x[:, -n:].transpose(1, 2).reshape(bk, n, *x.shape[3:])
        return x.reshape(bk, t)[:, -n:]

    def pool(x):
        return F.interpolate(x.reshape(bk * n, 1, height, width), size=(h, w),
                             mode="area").reshape(bk, n, -1)

    logits = frontier(mask).float()
    occ = frontier(occ).float()
    admit = mid["admit_prob"].reshape(bk, t)[:, -n:].float()
    active = torch.ones_like(occ, dtype=torch.bool) if valid is None else frontier(valid)
    eligible = active & torch.isfinite(logits).all((-2, -1)) & torch.isfinite(occ)
    occ = occ.clamp(-20., 20.).sigmoid()
    iou = occ if iou is None else frontier(iou).float()
    eligible &= torch.isfinite(iou) & torch.isfinite(admit)
    # Native scalar comparisons use Python doubles after the FP32 sigmoid.
    occ, iou, admit = occ.double(), iou.clamp(0., 1.).double(), admit.double()
    quality = .40 * occ + .35 * iou + .25 * admit
    fg = pool(logits.sigmoid())
    mass = g32._object_mass(fg).double()
    if v11:
        hard = pool((logits > 0.).float())
        support = (mass >= .25) & (g32._object_mass(hard).double() >= .25)
        weights = fg * (hard > 0.)
    else:
        support, weights = mass > .001, fg
    raw = g32._pool(weights, z)
    enough = support & (g32._object_mass(weights).double() > .001)
    eligible &= ~enough | g32._valid_descriptor(raw)
    pos = g32._unit(raw).masked_fill(~enough[..., None], 0.)
    anchor = g32._anchors(s, pos)
    accept = eligible & enough & (quality >= .42) & (anchor >= .30)
    accept &= (occ >= .55) & (iou >= .40) & (admit >= .35) if v11 else occ >= .48
    long_ok = accept & (quality >= .50) & (anchor >= .42)
    long_ok &= (occ >= .70) & (iou >= .55) & (admit >= .50) if v11 else occ >= .58

    if s.mode in _DRM:
        score = mid["s_pos_map"][:, -n:].float().flatten(2)
        bg = (1. - fg) * (score > .30) * score.relu()
        mine = eligible.clone()
        if v11:
            halo = F.max_pool2d((hard > 0.).float().reshape(bk, n, h, w), 5, 1, 2)
            bg.masked_fill_(halo.flatten(2) > 0., 0.)
            mine &= support & (occ >= .60)
        mass = g32._object_mass(bg)
        raw = g32._pool(bg, z)
        mine &= (mass.double() > .01) & g32._valid_descriptor(raw)
        neg = g32._unit(raw)
        axes = [torch.linspace(-1., 1., size, device=z.device, dtype=torch.float32) for size in (h, w)]
        coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)
        center = g32._pool(bg, coords) / mass[..., None].clamp_min(.001)
        recognizable = support & (occ >= .55) & (anchor >= .45)

    diag = torch.eye(s.long_valid.size(1), device=z.device, dtype=torch.bool)
    for i in range(n):
        # Padding stops the clock. Nonfinite observations still age memory.
        s.global_frame_step += active[:, i].long()
        hit, c = accept[:, i], pos[:, i]
        s.occ_streak = torch.where(hit, 0, s.occ_streak + eligible[:, i].int())
        if s.recent_valid.size(1):
            for name, value in (("recent_protos", c), ("recent_qual", quality[:, i].float()),
                                ("recent_step", s.global_frame_step), ("recent_valid", hit)):
                old = getattr(s, name)
                shifted = torch.cat((old[:, 1:], value[:, None]), 1)
                setattr(s, name, torch.where(hit.view(bk, *([1] * (old.ndim - 1))), shifted, old))
        if s.long_valid.size(1):
            g32._long_write(s, c, quality[:, i], long_ok[:, i], 4, diag)
        if s.mode in _DRM:
            _negative_step(s, active[:, i], c, hit, recognizable[:, i], neg[:, i], center[:, i],
                           mine[:, i], .78 if v11 else .80, decay, min_obs)


def _seed_without_g51(*, objbank_v11_gates, **kwargs):
    # G32 seeds prompts and parts but predates the PR-2G resume purge.
    new = g32._update_object_bank_post_chunk(replay=False, objbank_update_last_n=0, **kwargs)
    old = kwargs["incoming_state"]
    if old is not None and new.mode in _DRM:
        recovered = torch.cat((new.prompt_valid, new.part_valid), 1)
        if old.initialized:
            recovered &= ~torch.cat((old.prompt_valid, old.part_valid), 1)
        bank.purge_anchor_colliding_negatives(
            new, .78 if objbank_v11_gates else .80, anchor_mask=recovered,
            include_live_positives=True, live_pos_sim_cap=.72)
    return new


@torch.no_grad()
def _write_bank(config, out, state, n, *, fused=True, valid=None, valid_objects=None):
    """PR-2G v6 midpoint writer with per-track padding and replay guards."""
    if not _V11:
        return g39._write_bank(config, out, state, n, fused=fused, valid=valid, valid_objects=valid_objects)
    from second_opt.vos import graft_harness

    replay = (g39._guarded_replay() if torch.compiler.is_compiling()
              else graft_harness.is_checkpoint_or_aux_replay_active())
    if replay:
        return graft_harness.clone_detached_tree(state)
    mask, occ = out["mask_logits"], out["occ_logits"]
    n = g39._count(mask.size(1), n)
    aux = out["objbank_aux"]
    mid = aux["mid"]
    if valid is not None:
        prompt = valid[:, 0].reshape(-1, 1)
        mid = dict(mid, live_prompt_valid=mid["live_prompt_valid"] & prompt,
                   live_part_valid=mid["live_part_valid"] & prompt)
    v11 = config.objbank_v11_gates
    decay, min_obs = config.objbank_drm_decay, config.objbank_min_confirm_obs
    # The unmasked eager baseline delegates the entire write to the oracle.
    # In padded batches both paths must freeze each missing track independently.
    dense = valid is None and valid_objects is None
    with torch.autocast(mask.device.type, enabled=False):
        kwargs = dict(
            mode=config.objbank_mode, incoming_state=state, mid_out=mid, dec_out=aux.get("dec"),
            mask_logits=mask, occ_logits=occ, pred_iou=out.get("pred_iou"),
            d_bank=config.objbank_dim, num_parts=config.objbank_num_parts,
            recent_slots=config.objbank_recent_slots, long_slots=config.objbank_long_slots,
            prov_neg_slots=config.objbank_prov_neg_slots, drm_slots=config.objbank_drm_slots,
            part_ema_rate=config.objbank_part_ema_rate, objbank_v11_gates=v11,
            min_confirm_obs=min_obs, drm_decay=decay)
        if dense and not fused:
            return _NATIVE_WRITER(objbank_update_last_n=n, **kwargs)
        if dense and g51 is not None:
            return g51.update_object_bank_post_chunk(objbank_update_last_n=n, **kwargs)
        # Replay was guarded above. The native writer repeats a graph-task
        # query that Dynamo cannot trace, even on a prompt-only write.
        if not torch.compiler.is_compiling():
            new = _NATIVE_WRITER(objbank_update_last_n=0, **kwargs)
        elif g51 is not None:
            new = g51._update_object_bank_post_chunk(replay=False, objbank_update_last_n=0, **kwargs)
        else:
            new = _seed_without_g51(**kwargs)
        if n:
            if decay is None:
                decay = .90 if v11 else .96
            if min_obs is None:
                min_obs = 3 if v11 else 2
            _advance(new, mid, mask, occ, out.get("pred_iou"), n, valid, v11, decay, min_obs)
        if state is not None and valid_objects is not None:
            # Even the prompt-only purge cannot mutate an absent track.
            for name, value in vars(new).items():
                if isinstance(value, Tensor):
                    keep = valid_objects.reshape(-1, *([1] * (value.ndim - 1)))
                    setattr(new, name, torch.where(keep, value, getattr(state, name)))
        return new


def _spec_path(arm):
    return Path(bank.__file__).resolve().parents[3] / "results_vos" / "specs" / _SPECS[arm]


def build_teacher(arm, device, *, checkpoint=None):
    """Build the Soup5 architecture or PR-2G v302 challenger and load a strict state dict."""
    from second_opt.vos.models import VOSModelConfig, build_vos_model

    spec = json.loads(_spec_path(arm).read_text())
    defaults = spec["defaults"]
    flags = defaults["extra_args"]
    opts = {k: v for k, v in defaults.items() if k in VOSModelConfig.__dataclass_fields__}
    opts.update(defaults["model_kwargs"])
    for name in ("layer_pattern", "gmoe_layer_indices"):
        opts[name] = tuple(opts[name])
    for name in ("use_v_rmsnorm", "vis_pre_into_mfbank", "scale_norm_dustbin", "s4_occ_scale_norm"):
        opts[name] = "--" + name.replace("_", "-") in flags
    cuda = torch.device(device).type == "cuda"
    opts.update(img_size=int(flags[flags.index("--model-ref-img-size") + 1]), t_len=16,
                use_s4_occ_iou_head="--s4-occ-iou-head" in flags,
                hyena_backend="triton" if cuda else "pytorch", use_fp8_sdpa=cuda and defaults["fp8_sdpa"])
    if (opts.get("objbank_mode", "none") != ARMS[arm]
            or opts.get("objbank_v11_gates", False) != (arm == "a1b_v11_gates")
            or ("--objbank-v11-gates" in flags) != (arm == "a1b_v11_gates")):
        raise ValueError(f"unexpected bank settings in {_spec_path(arm)}")
    teacher = build_vos_model(spec["runs"][0]["model_preset"], **opts)
    if checkpoint is not None:
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        teacher.load_state_dict(weights.get("model", weights.get("state_dict", weights)), strict=True)
    return teacher.to(device).eval()


@torch.no_grad()
def _online_error(student, frames, prompt):
    """Compare both heads on the actual trained weights in evaluation mode."""
    student.eval()
    ref = student(frames, prompt, return_aux=False)
    errors = []
    with closing(online_student(student, capacity=frames.size(1))) as engine:
        for i, frame in enumerate(frames.unbind(1)):
            out = engine.reset(frame, prompt) if i == 0 else engine.step(frame)
            for name in ("mask_logits", "occ_logits"):
                expected = ref[name][:, i:i+1]
                if out[name].shape != expected.shape:
                    raise RuntimeError(f"unexpected online shape for {name}")
                errors.append((out[name].float() - expected.float()).abs().amax())
    error = torch.stack(errors).amax().item()
    tol = 1e-3 if frames.is_cuda else 1e-5
    if not error < tol:
        raise RuntimeError(f"online_student maximum absolute error {error}")
    return error


@torch.no_grad()
def _audit_writer(teacher, windows, prompt):
    """Feed identical observations to independent native and device carries."""
    ref = state = None
    reads, differences = 0, []
    for (x, _, n), clock in zip(windows, (15, 19, 23), strict=True):
        out = teacher(x, prompt, objbank_state=ref, update_objbank_state=False, return_aux=False)
        ref = _write_bank(teacher.config, out, ref, n, fused=False)
        with g39._BankReadbacks() as counter:
            state = _write_bank(teacher.config, out, state, n)
        reads += counter.count
        if reads or not (state.global_frame_step == clock).all():
            raise RuntimeError(f"writer failed at clock {clock} with {reads} scalar reads")
        if vars(state).keys() != vars(ref).keys():
            raise AssertionError("bank fields differ")
        for name, expected in vars(ref).items():
            value = getattr(state, name)
            if isinstance(expected, Tensor):
                floating = expected.is_floating_point()
                torch.testing.assert_close(value, expected, atol=1e-6 if floating else 0, rtol=0,
                                           msg=lambda s: f"{name} {s}")
                if floating and value.numel():
                    differences.append((value - expected).abs().amax())
            elif value != expected:
                raise AssertionError(f"bank mismatch for {name}")
        del out
    return dict(bank_item_syncs=reads, native_state_max_abs=torch.stack(differences).amax().item())


def _measure(arm, fast, iterations, *, soup5=None):
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29

    torch.manual_seed(5200)
    free = ARMS[arm] == "none"
    teacher = build_teacher(arm, "cuda", checkpoint=soup5 if free else None)
    student = build_student("cuda", size=1024).train()
    optimizer = torch.optim.SGD(student.parameters(), lr=1e-4, foreach=True)
    video = torch.empty(2, 16 if free else 24, 3, 1024, 1024, device="cuda").uniform_(-1., 1.)
    prompt = (video[:, 0, :1] > 0).float()
    windows = [(video, None, 15)] if free else list(sliding_windows(video))
    times, losses, audit = [], [], {}
    if fast and not free:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            audit = _audit_writer(teacher, windows, prompt)
    with Stage3LiveKDBridge(teacher, student, fast=fast) as bridge:
        for step in range(iterations + 1):
            state, clocks, values = None, [], []
            torch.cuda.synchronize()
            if step == 1:
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for frames, sup, n in windows:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    result = bridge(frames, prompt, state, supervise_frame_mask=sup,
                                    objbank_update_last_n=n)
                state = result.next_state
                if not free:
                    clocks.append(state.global_frame_step)
                values.append(result.loss.detach())
                result.loss.backward()
                if fast:
                    g29.finalize_g29_qm_grads(student)
                optimizer.step()
                del result
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            if clocks:
                observed = torch.stack(clocks, dim=1).tolist()
                if any(row != [15, 19, 23] for row in observed):
                    raise RuntimeError(f"unexpected bank clocks {observed}")
                audit["bank_clocks"] = observed[0]
            if step:
                times.append(elapsed)
                losses.append(torch.stack(values).tolist())
        peak = torch.cuda.max_memory_allocated()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            leak = max(g34._future_leak(student, x, prompt) for x, _, _ in windows)
    if free:
        audit["online_student_max_abs"] = _online_error(student, video, prompt)
    return dict(median_ms=statistics.median(times), episode_ms=times, peak_bytes=peak,
                losses=losses, future_frame_max_abs=leak, **audit)


def files_sha256(*, soup5=None):
    from second_opt.vos import attention_3d, graft_harness, models
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g28_128m_o1_stream_sm103 as stream,
        g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29,
        g49_pr2f_decoder_and_master_stack_sm103 as g49,
        phase7_128m_online_distill as phase7,
    )

    module = Path(__file__).resolve()
    files = dict(module=module, tests=module.parent / "tests" / ("test_" + module.name),
                 student=phase7.__file__, stream=stream.__file__, g29=g29.__file__,
                 g31=g32.base.__file__, g32=g32.__file__, g34=g34.__file__,
                 g36=g39.g36.__file__, g39=g39.__file__, g49=g49.__file__,
                 bank=bank.__file__, models=models.__file__, attention_3d=attention_3d.__file__,
                 graft_harness=graft_harness.__file__)
    if g51 is not None:
        files.update(g51=g51.__file__, g46=g51.g46.__file__)
    files.update({arm: _spec_path(arm) for arm in ARMS})
    hashes = {k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in files.items()}
    if soup5 is not None:
        with Path(soup5).open("rb") as weights:
            hashes["soup5_checkpoint"] = hashlib.file_digest(weights, "sha256").hexdigest()
    return hashes


def benchmark(path=BENCH_JSON, *, iterations=3, soup5=None):
    if iterations < 1:
        raise ValueError("iterations must be positive")
    if (not _V11 or Path(bank.__file__).resolve().parents[2] != _SRC
            or (_SRC.parent / ".mirrored_commit").read_text().strip() != _COMMIT):
        raise RuntimeError("--bench requires PR-2G v6 b79454a")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        raise RuntimeError("--bench requires a GB300 (sm_103)")
    hashes = files_sha256(soup5=soup5)
    report = dict(wave=_WAVE, version=_VERSION, stale_sections=[], files_sha256=hashes,
                  source=str(_SRC), commit=_COMMIT, gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, iterations=iterations, warmup_episodes=1,
                  workload="BF16 AMP teacher, student, KD, backward and SGD per window",
                  soup5_checkpoint=str(soup5) if soup5 is not None else None,
                  writer="g51" if g51 is not None else "g52",
                  comparisons={})
    for arm, mode in ARMS.items():
        row = dict(mode=mode, mbs=2, objbank_v11_gates=mode != "none",
                   objbank_update_last_n=list(FRONTIERS) if mode != "none" else [])
        report["comparisons"][arm] = {"1024:16": row}
        row["eager"] = _measure(arm, False, iterations, soup5=soup5)
        row["g52"] = _measure(arm, True, iterations, soup5=soup5)
        row["speedup"] = row["eager"]["median_ms"] / row["g52"]["median_ms"]
    if files_sha256(soup5=soup5) != hashes:
        raise RuntimeError("sources changed during benchmark")
    Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true", required=True)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--soup5", type=Path, help="Soup5 model state dict for the bank-free arm")
    args = parser.parse_args()
    print(json.dumps(benchmark(iterations=args.iterations, soup5=args.soup5), indent=2))
