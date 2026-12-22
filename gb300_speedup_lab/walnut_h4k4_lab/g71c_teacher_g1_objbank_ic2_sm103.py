"""G71-C runtime extensions for the pinned PR-2K teacher.

All installs return closeable context managers. Model patches are local to
the given instance. Shared Walnut entry points are reference counted.
"""
from __future__ import annotations

from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache, wraps
import hashlib
import inspect
from pathlib import Path
from textwrap import dedent
import threading
from types import MethodType

import torch
import triton
import triton.language as tl

from second_opt.vos import models, object_bank_v1 as bank


def _spatial_tap(x, prefix, thw):
    # Taps are read-only in evaluation. A contiguous single-video slice
    # needs no copy and has no SliceBackward node in inference mode.
    return x[:, prefix:].view(x.shape[0], *thw, x.shape[-1]).contiguous()


@cache
def _streaming_trunk(objbank_suffix: bool = False):
    """Compose the pinned G1 loop with V3's full streaming prologue and epilogue.

    Keep both sides of the decoder contract together (including PointRend,
    visibility hooks, diagnostics and bank writes before output trimming).
    Only compile verified bytes, in a private namespace, once at install time.
    """
    from second_opt.vos.sm103_speedups import hyena_a_to_h_and_seam_fusions as seams

    def pinned(module, digest):
        data = Path(module.__file__).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"expected PR-2K at {module.__file__}")
        return data.decode()

    native = pinned(models, "2b6c6e1c5b0dcc1c9b0b5d8ff082158a0c1e78cef88904b4db8ec1036bb485e9")
    g1 = pinned(seams, "ab0abbd22327ccd46541d32f1c2542692a50de9d7f794cd56efea83be73a1d1a")
    start = native.index("    def forward(\n", native.index("class CorrHyena4DV3("))
    native = dedent(native[start:native.index("    def estimate_fwd_flops(", start)])
    # The G1 loop directly invokes the H pending-residual helper. No H
    # methods or global model functions have to be rebound for this route.
    start = g1.index("    corr_aux_list:", g1.index("def _g1_corrgdn2_forward("))
    body = g1[start:g1.index("    out = self.decoder(", start)]
    # The flat H helper only runs the MLP on spatial tokens. Route H
    # blocks that update the prefix through the loop's forward_5d_pending
    # path, which runs a single joint MLP on registers and spatial tokens.
    body = body.replace('and ((blk_kind != "H") or (x_cat is not None))',
                        'and (blk_kind != "H" or (x_cat is not None and not orig_blk.hyena_registers_in_mlp))')
    source = (native[:native.index("    corr_aux_list:")] + body
              + native[native.index("    out = self.decoder("):])
    scope = {**vars(seams), "_update_objbank_output": models._update_objbank_output,
             "fused_drop_prefix_5d": _spatial_tap}
    if objbank_suffix:
        # Keep the pinned stateless path intact. Banked queries use the
        # same predicate as the accelerator's S2 cache and graph dispatch.
        source = source.replace(
            "    eff_query_last_n: int | None =",
            """    use_suffix = use_suffix or _suffix_eligible(
        self, t_frames=T, n_query=query_only_last_n, k_obj=K_obj, return_aux=return_aux,
        update_objbank_state=update_objbank_state, objbank_update_last_n=objbank_update_last_n)
    eff_query_last_n: int | None =""")
        # The CPU singleton workaround would widen the bank frontier and
        # invalidate an already cached one-frame S2 feature.
        source = source.replace('if frames_rgb.device.type == "cpu" and B == 1',
                                'if self.config.objbank_mode == "none" and frames_rgb.device.type == "cpu" and B == 1')
        scope.update(_suffix_eligible=_suffix_eligible, _update_objbank_output=_suffix_update)
    exec(compile(source, "<PR-2K G71-C streaming G1>", "exec"), scope)
    return scope["forward"]


def _g1_available(model):
    return (getattr(model, "_g1_a_to_h_enabled", True) and model.sprint_fusion is None
            and model.attn_res is None and not model.training)


@wraps(models.CorrHyena4DV3.forward)
def _g1_corrgdn2_forward(self, frames_rgb, prompt_mask, *, _objbank_suffix=False, _counts=None, **kw):
    if not _g1_available(self):
        return models.CorrHyena4DV3.forward(self, frames_rgb, prompt_mask, **kw)
    if not _objbank_suffix:
        return _streaming_trunk(objbank_suffix=False)(self, frames_rgb, prompt_mask, **kw)
    call = _SuffixCall(self.decoder, frames_rgb.size(1))
    token = _SUFFIX_CALL.set(call)
    try:
        out = _streaming_trunk(objbank_suffix=True)(self, frames_rgb, prompt_mask, **kw)
        if call.decoded_suffix and _counts is not None:
            _counts["objbank_suffix_calls"] += 1
        return out
    finally:
        call.f4_t0 = None
        _SUFFIX_CALL.reset(token)


def _restore_attr(obj, key, previous, installed):
    if vars(obj).get(key) is installed:
        if previous is None:
            delattr(obj, key)
        else:
            setattr(obj, key, previous)


@dataclass
class _SuffixCall:
    decoder: torch.nn.Module
    window: int
    f4_t0: torch.Tensor | None = None
    decoded_suffix: bool = False


_SUFFIX_CALL = ContextVar("g71c_suffix_call", default=None)
_SUFFIX_WRITER_ACTIVE = ContextVar("g71c_suffix_writer_mask", default=None)
_VISIBILITY_STACK = ContextVar("g71c_visibility_stack", default=())


def _query_suffix_eligible(model, *, t_frames, n_query, k_obj=1, return_aux=False):
    """PR-2K CorrHyena4DV3 query slicing constraints shared by both paths."""
    mid = getattr(model.mid_corr_block, "_orig_mod", model.mid_corr_block)
    decoder = getattr(model.decoder, "_orig_mod", model.decoder)
    return (not model.training and not return_aux and n_query is not None
            and 0 < int(n_query) < t_frames and k_obj == 1
            and model.id_bank is None and model.roi_refiner is None
            and model.cutie_drm is None and model.recycle_conv is None
            and getattr(mid, "obj_dist_q8", None) is None
            and getattr(decoder, "s8_win_fusion", None) is None
            and getattr(decoder, "s8_recmem", None) is None)


def _suffix_eligible(model, *, t_frames, n_query, update_objbank_state, objbank_update_last_n,
                     k_obj=1, return_aux=False):
    mode = model.config.objbank_mode
    if mode not in ("pos_drm_presence", "decoder_compic2") or not _query_suffix_eligible(
            model, t_frames=t_frames, n_query=n_query, k_obj=k_obj, return_aux=return_aux):
        return False
    if update_objbank_state and objbank_update_last_n is not None and int(objbank_update_last_n) != int(n_query):
        return False
    ic = model.decoder.iter_corr
    return mode != "decoder_compic2" or ic is None or bool(getattr(ic, "ic2_causal_proto", False))


def _suffix_update(config, out, state, n):
    call = _SUFFIX_CALL.get()
    mask = out["mask_logits"]
    if (call is None or mask.size(1) == call.window or mask.size(1) != n
            or bank.is_checkpoint_or_aux_replay_active()):
        return models._update_objbank_output(config, out, state, n)
    token = _SUFFIX_WRITER_ACTIVE.set(mask)
    try:
        if bank.update_object_bank_post_chunk in (update_object_bank_post_chunk, _fast_writer):
            return models._update_objbank_output(config, out, state, n)
        # Standalone G1 can also be installed without the Triton writer.
        aux = out["objbank_aux"]
        padded = _pad_native_writer(dict(mask_logits=mask, occ_logits=out["occ_logits"],
                                         pred_iou=out.get("pred_iou"), mid_out=aux["mid"], dec_out=aux["dec"]))
        full = dict(padded, objbank_aux=dict(mid=padded["mid_out"], dec=padded["dec_out"]))
        models._update_objbank_output(config, full, state, n)
        out["objbank_next_state"] = full["objbank_next_state"]
    finally:
        _SUFFIX_WRITER_ACTIVE.reset(token)


def _pad_native_writer(kw):
    # Native CPU / unsupported-device fallback indexes the whole window.
    t = kw["mask_logits"].size(1)
    mid = kw["mid_out"]
    length = mid["writer_tok"].size(1) if mid is not None and "writer_tok" in mid else t + 1

    def pad(x):
        prefix = x[:, :1].expand(-1, length - t, *x.shape[2:])
        return torch.cat((prefix, x), dim=1)

    kw = kw.copy()
    for name in ("mask_logits", "occ_logits", "pred_iou"):
        if kw.get(name) is not None:
            kw[name] = pad(kw[name])
    dec = kw["dec_out"]
    if dec is not None and "writer_tok" in dec and dec["writer_tok"].size(1) == t:
        kw["dec_out"] = dict(dec, **{k: pad(dec[k]) for k in ("writer_tok", "s_pos_map", "admit_prob")})
    return kw


def _presence_suffix(native, kw, n):
    mid = kw["objbank_mid_out"]
    if mid is not None:
        mid = dict(mid)
        for key in ("reid_margin_map", "s_pos_map", "s_neg_map", "r_trig", "admit_prob"):
            if torch.is_tensor(mid.get(key)):
                mid[key] = mid[key][:, -n:].contiguous()
    kw.update(taps=[kw["taps"][-1][:, -n:].contiguous()], T=n, objbank_mid_out=mid)
    return native(**kw)


def _compic2_suffix(native, kw, n, f4_t0):
    bk = kw["B"] * kw["K"]
    f8 = kw["f8"].unflatten(0, (bk, kw["T"]))
    f4 = kw["f4"].unflatten(0, (bk, n))
    logits = kw["logits_full"].unflatten(0, (bk, n))
    occ = kw["occ_logits"]
    # Only F4 and F8 supply the live anchor. Logits for slot zero are
    # row-local and discarded. Join along time before flattening BK*T.
    kw.update(T=n + 1, f4=torch.cat((f4_t0[:, None], f4), 1).flatten(0, 1),
              f8=torch.cat((f8[:, :1], f8[:, -n:]), 1).flatten(0, 1),
              logits_full=torch.cat((logits[:, :1], logits), 1).flatten(0, 1),
              occ_logits=torch.cat((occ[:, :1], occ), 1))
    result = native(**kw)
    for key in ("logits_full", "comp_hidden"):
        result[key] = result[key].unflatten(0, (bk, n + 1))[:, 1:].flatten(0, 1)
    for key in ("occ_logits", "writer_tok", "writer_fg_frame", "admit_logit", "admit_prob",
                "s_pos_map", "s_neg_map", "reid_margin_map"):
        result[key] = result[key][:, 1:]
    return result


def _install_suffix_visibility(stack, model):
    # _call_impl encloses all pre/post hooks, including ones added after
    # installation. Let PR-2K publish normally before restoring the parent.
    mid = getattr(model.mid_corr_block, "_orig_mod", model.mid_corr_block)
    if mid is None:
        return
    native = model._call_impl
    missing = object()
    owner = id(mid)

    @wraps(native)
    def call(*args, **kwargs):
        if torch.compiler.is_compiling():
            return native(*args, **kwargs)
        parents = _VISIBILITY_STACK.get()
        previous = getattr(mid, "_pre_occ_last", missing)
        token = _VISIBILITY_STACK.set(parents + (owner,))
        completed = False
        try:
            out = native(*args, **kwargs)
            completed = True
            return out
        finally:
            _VISIBILITY_STACK.reset(token)
            if not completed or owner in parents:
                if previous is not missing:
                    mid._pre_occ_last = previous
                elif hasattr(mid, "_pre_occ_last"):
                    del mid._pre_occ_last

    stack.callback(_restore_attr, model, "_call_impl", vars(model).get("_call_impl"), call)
    model._call_impl = call


def _install_suffix_decoder(stack, model):
    decoder = model.decoder
    head = decoder.objbank_dec
    comp = isinstance(head, bank.DecoderCompIC2Branch)
    if not comp and not isinstance(head, bank.DecoupledPresenceHead):
        return

    _install_suffix_visibility(stack, model)

    def patch(module, wrapper):
        stack.callback(_restore_attr, module, "forward", vars(module).get("forward"), wrapper)
        module.forward = wrapper

    def active():
        call = _SUFFIX_CALL.get()
        return call if call is not None and call.decoder is decoder else None

    if comp and decoder.iter_corr is not None:
        ic = decoder.iter_corr
        corr = ic.forward

        @wraps(corr)
        def iter_corr(f4_1, prompt_mask, occ_logits, *, B, T, ring_proto_fn=None, query_only_last_n=None):
            result = corr(f4_1, prompt_mask, occ_logits, B=B, T=T, ring_proto_fn=ring_proto_fn,
                          query_only_last_n=query_only_last_n)
            call = active()
            if call is not None and query_only_last_n is not None and 0 < int(query_only_last_n) < T:
                f4_0 = f4_1.unflatten(0, (B, T))[:, 0].contiguous()
                call.f4_t0, _, _ = corr(f4_0, prompt_mask, occ_logits[:, :1].contiguous(), B=B, T=1,
                                        ring_proto_fn=ring_proto_fn, query_only_last_n=None)
            return result

        patch(ic, iter_corr)
    elif comp:
        # Without IC2 the decoder slices immediately after the final S4 block.
        block = decoder.fuse_s4[-1]
        fuse = block.forward

        @wraps(fuse)
        def capture_prompt(x):
            f4 = fuse(x)
            call = active()
            if call is not None:
                call.f4_t0 = f4[::call.window]
            return f4

        patch(block, capture_prompt)

    native = head.forward

    @wraps(native)
    def objbank_dec(**kw):
        call = active()
        n = kw["occ_logits"].size(1)
        if call is None or n >= kw["T"]:
            return native(**kw)
        call.decoded_suffix = True
        if not comp:
            return _presence_suffix(native, kw, n)
        prompt = call.f4_t0
        if decoder.iter_corr is None and decoder.ring_proto_s4 is not None:
            _, delta = decoder.ring_proto_s4(prompt, None)
            prompt = prompt + delta.to(prompt.dtype)
        return _compic2_suffix(native, kw, n, prompt)

    patch(head, objbank_dec)


def install_g71c_g1_streaming(model, *, objbank_suffix: bool = False):
    """Enable streaming G1 on one CorrHyena4DV3, preserving preinstalled G1.

    objbank_suffix opts into query-only decoding for presence and causal
    CompIC2 teachers. Incoming carry still covers the full window.
    """
    from second_opt.vos.sm103_speedups import hyena_a_to_h_and_seam_fusions as seams

    if not isinstance(model, models.CorrHyena4DV3):
        raise TypeError("expected CorrHyena4DV3")
    if type(objbank_suffix) is not bool:
        raise TypeError("objbank_suffix must be bool")
    _streaming_trunk(objbank_suffix=objbank_suffix)
    previous = vars(model).get("forward")
    if previous is not None and not isinstance(previous, seams._G1BoundMethod):
        raise RuntimeError("model.forward already overridden")

    @wraps(models.CorrHyena4DV3.forward)
    def forward(mod, frames_rgb, prompt_mask, **kw):
        return _g1_corrgdn2_forward(mod, frames_rgb, prompt_mask, _objbank_suffix=objbank_suffix, **kw)

    with ExitStack() as stack:
        if objbank_suffix:
            _install_suffix_decoder(stack, model)
        installed = MethodType(forward, model)
        model.forward = installed
        stack.callback(_restore_attr, model, "forward", previous, installed)
        return stack.pop_all()


_PATCH_LOCK = threading.RLock()
_shared = {}


def _acquire(name, create, **options):
    """Share one patch across overlapping leases (including out-of-order close)."""
    with _PATCH_LOCK:
        if name not in _shared:
            stack = ExitStack()
            try:
                create(stack, **options)
            except BaseException:
                stack.close()
                raise
            _shared[name] = [stack, 0, options]
        entry = _shared[name]
        if entry[2] != options:
            raise RuntimeError(f"active {name} lease uses {entry[2]}, requested {options}")
        entry[1] += 1

    def release():
        with _PATCH_LOCK:
            entry[1] -= 1
            if not entry[1]:
                del _shared[name]
                entry[0].close()

    lease = ExitStack()
    lease.callback(release)
    return lease


def _guard_ic2(stack):
    # The pinned fused forward reads this flag on every call and delegates
    # to _orig_ic2pm_forward when disabled. A data descriptor covers even
    # previously bound methods and cached installer aliases without walking
    # the heap or changing the identities used by upstream unpatch.
    cls = models.DecoderIterCorr2Pass
    key = "_ic2pm_disabled"
    previous = vars(cls).get(key)

    def disabled(mod):
        return mod.ic2_causal_proto or vars(mod).get(key, False)

    def set_disabled(mod, value):
        # Reinstalling IC2 tries to clear the flag even when the guard alone
        # disabled fusion. Avoid leaving a new instance attribute in that case.
        if value or key in vars(mod):
            vars(mod)[key] = value

    guard = property(disabled, set_disabled)
    stack.callback(_restore_attr, cls, key, previous, guard)
    setattr(cls, key, guard)


def install_g71c_ic2_causal_guard(model=None):
    """Guard all existing and future IC2 patches. The optional model is kept for compatibility."""
    return _acquire("ic2", _guard_ic2)


@triton.jit
def _halves(x, N: tl.constexpr):
    return tl.split(tl.trans(tl.reshape(x, (2, N // 2))))


@triton.jit
def _sum_four(x, N: tl.constexpr):
    even, odd = tl.split(tl.reshape(x, (N // 4, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return ((a + b) + c) + d


@triton.jit
def _butterfly(x, GROUPS: tl.constexpr, LANES: tl.constexpr, C: tl.constexpr):
    # Always pair opposite halves first, regardless of the CTA layout.
    for step in tl.static_range(LANES.bit_length() - 1):
        x = tl.sum(tl.reshape(x, (GROUPS, 2, (LANES >> (step + 1)) * C)), 1)
    return x


@triton.jit
def _row_mass(x, N: tl.constexpr, BLOCK: tl.constexpr):
    # Match ATen's scalar CUDA sum. Each of 512 threads accumulates
    # float4 vectors at stride 2048, then adds its components in order.
    if 128 <= N and N <= 8192 and N % 4 == 0:
        if BLOCK == 8192:
            lo, hi = _halves(x, BLOCK)
            a, b = _halves(lo, 4096)
            c, d = _halves(hi, 4096)
            sums = _sum_four(((a + b) + c) + d, 2048)
        elif BLOCK == 4096:
            a, b = _halves(x, BLOCK)
            sums = _sum_four(a + b, 2048)
        else:
            sums = _sum_four(x, BLOCK)
        return tl.reshape(_butterfly(sums, 1, min(BLOCK // 4, 512), 1), ())
    if N == 64:
        return tl.reshape(_butterfly(x, 1, 64, 1), ())
    return tl.sum(x, 0)


@triton.jit
def _coordinate(i, size: tl.constexpr):
    # ATen forms the second half from the opposite endpoint.
    if size == 1:
        return tl.full(i.shape, -1., tl.float32)
    left = i < size // 2
    delta = tl.where(left, i, i - (size - 1)).to(tl.float32)
    return tl.fma(delta, tl.full(i.shape, 2. / (size - 1), tl.float32), tl.where(left, -1., 1.))


@triton.jit
def _centroid_dot(bg, coord, N: tl.constexpr, BLOCK: tl.constexpr):
    if N == 64:
        a, c = tl.split(tl.reshape(bg, (16, 2, 2)))
        b, d = tl.split(tl.reshape(coord, (16, 2, 2)))
        w0, w2 = tl.split(a)
        w1, w3 = tl.split(c)
        x0, x2 = tl.split(b)
        x1, x3 = tl.split(d)
        dots = tl.fma(w3, x3, tl.fma(w2, x2, tl.fma(w1, x1, w0 * x0)))
        return tl.reshape(_butterfly(dots, 1, 16, 1), ())
    if N == 2304 or N == 4096 or N == 5184:
        # Pinned two-column GEMV reduces 128-cell blocks, then adds
        # every fourth partial in ascending order. At 5184 cells its
        # 37 blocks wrap the last 448 products back onto the first.
        if N == 5184:
            w, wh = _halves(bg, BLOCK)
            x, xh = _halves(coord, BLOCK)
            wt, _ = _halves(wh, 4096)
            xt, _ = _halves(xh, 4096)
            j = tl.arange(0, 4096)
            src = tl.where(j < 448, j + 640, 2047)
            low = tl.fma(tl.gather(wt, src, 0), tl.gather(xt, src, 0), w * x)
            high = tl.where(j < 640, wh * xh, 0.)
            parts = _butterfly(low, 32, 128, 1) + _butterfly(high, 32, 128, 1)
        else:
            parts = _butterfly(bg * coord, 32, 128, 1)
        acc = tl.full((4,), 0., tl.float32)
        for i in tl.static_range(8):
            acc += tl.sum(tl.where(tl.arange(0, 8)[:, None] == i, tl.reshape(parts, (8, 4)), 0.), 0)
        return tl.sum(_sum_four(acc, 4), 0)
    return tl.sum(bg * coord, 0)


# Stage A. Pool the whole frontier in parallel, including the v1.1 binary
# halo. Keep raw nonfinite flags separate from probabilities (sigmoid maps
# infinities to finite values). Each row belongs to just one object/frame.
@triton.jit
def _pool_kernel(Soft, Hard, Halo, Spatial, FG, BG, Center, Flags, Valid, Occ, IoU, Admit, Quality,
                 AreaOK, RECENT_Q: tl.constexpr, LONG_Q: tl.constexpr,
                 HP: tl.constexpr, WP: tl.constexpr, BLOCK: tl.constexpr, V11: tl.constexpr, DRM: tl.constexpr,
                 CUDA: tl.constexpr):
    N: tl.constexpr = HP * WP
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    off = row * N + j
    s = tl.load(Soft + off, j < N, 0.)
    # Reduce in FP32, then widen exactly as float(tensor.sum().item()).
    mass = tl.sum(s, 0).to(tl.float64)
    min_mass = tl.full((), 0.001, tl.float64)
    if V11:
        h = tl.load(Hard + off, j < N, 0.)
        min_support = tl.full((), 0.25, tl.float64)
        support = (mass >= min_support) & (tl.sum(h, 0).to(tl.float64) >= min_support)
        fg = tl.where(h > 0., s, 0.)
    else:
        support = mass > min_mass
        fg = s
    area_ok = tl.load(AreaOK + row)
    support &= area_ok
    tl.store(FG + off, fg, j < N)
    valid = tl.load(Valid + row)
    occ = tl.load(Occ + row).to(tl.float64)
    iou = tl.load(IoU + row).to(tl.float64)
    admit = tl.load(Admit + row).to(tl.float64)
    # Flag bits 0..6 encode eligible, usable mass, recent, long,
    # recognizable foreground, permission to mine a negative and visibility.
    # The original scalar gates compare exact FP32 inputs to Python doubles.
    q = (occ * tl.full((), 0.40, tl.float64) + iou * tl.full((), 0.35, tl.float64)
         + admit * 0.25)
    tl.store(Quality + row, q)
    if V11:
        recent = (occ >= tl.full((), 0.55, tl.float64)) & (iou >= tl.full((), 0.40, tl.float64))
        recent &= admit >= tl.full((), 0.35, tl.float64)
        long_ok = (occ >= tl.full((), 0.70, tl.float64)) & (iou >= tl.full((), 0.55, tl.float64))
        long_ok &= admit >= tl.full((), 0.50, tl.float64)
    else:
        recent = occ >= tl.full((), 0.48, tl.float64)
        long_ok = occ >= tl.full((), 0.58, tl.float64)
    recent &= support & (q >= tl.full((), RECENT_Q, tl.float64))
    long_ok &= q >= tl.full((), LONG_Q, tl.float64)
    has_desc = support & (tl.sum(fg, 0).to(tl.float64) > min_mass)
    recognizable = support & (occ >= tl.full((), 0.55, tl.float64))
    flags = (valid.to(tl.int32) | (has_desc.to(tl.int32) << 1) | (recent.to(tl.int32) << 2)
             | (long_ok.to(tl.int32) << 3) | (recognizable.to(tl.int32) << 4))
    if DRM:
        score = tl.load(Spatial + off, j < N, 0.)
        # Upstream compares the spatial tensor directly in FP32.
        bg = (1. - s) * (score > 0.30).to(tl.float32) * tl.maximum(score, 0., propagate_nan=tl.PropagateNan.ALL)
        if V11:
            bg = tl.where(tl.load(Halo + off, j < N, 0.) > 0., 0., bg)
            mine = support & (occ >= tl.full((), 0.60, tl.float64))
        else:
            mine = valid
        tl.store(BG + off, bg, j < N)
        bg_mass = _row_mass(bg, N, BLOCK)
        finite = tl.abs(bg_mass) < float("inf")
        mine &= finite & (bg_mass.to(tl.float64) > tl.full((), 0.01, tl.float64))
        flags |= mine.to(tl.int32) << 5
        # ATen divides by a Python scalar via a rounded FP32 reciprocal
        # on CUDA. The CPU interpreter reference uses direct division.
        mass = tl.maximum(bg_mass, 0.01)
        y_coord = _coordinate(j // WP, HP)
        x_coord = _coordinate(j % WP, WP)
        y = _centroid_dot(bg, y_coord, N, BLOCK)
        x = _centroid_dot(bg, x_coord, N, BLOCK)
        if CUDA:
            inv = tl.div_rn(tl.full((), 1., tl.float32), mass)
            cy, cx = y * inv, x * inv
        else:
            cy, cx = tl.div_rn(y, mass), tl.div_rn(x, mass)
        tl.store(Center + 2 * row, cy)
        tl.store(Center + 2 * row + 1, cx)
    flags |= (area_ok & (occ >= 0.5)).to(tl.int32) << 6
    tl.store(Flags + row, flags)


@triton.jit
def _butterfly32(x, C: tl.constexpr):
    return tl.reshape(_butterfly(x, 1, 32, C), (C,))


@triton.jit
def _descriptor_kernel(FG, BG, Z, Pos, Neg, N: tl.constexpr, D: tl.constexpr,
                       TILE: tl.constexpr, CHUNK: tl.constexpr, DRM: tl.constexpr, PARTS: tl.constexpr):
    # Reproduce the FP32 reduction order of the pinned GB300 GEMV:
    # contiguous per-lane FMA runs, butterfly, then ascending split sums.
    # Pool both descriptors from the same token load.
    row = tl.program_id(1)
    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
    lane = tl.arange(0, 32)
    p = tl.full((TILE,), 0., tl.float32)
    q = tl.full((TILE,), 0., tl.float32)
    for split in tl.range(0, tl.cdiv(N, CHUNK), num_stages=1):
        f = tl.full((32, TILE), 0., tl.float32)
        g = tl.full((32, TILE), 0., tl.float32)
        for j in tl.static_range(tl.cdiv(CHUNK, 32)):
            offset = lane * tl.cdiv(CHUNK, 32) + j
            idx = split * CHUNK + offset
            mask = (offset < CHUNK) & (idx < N)
            loc = row * N + idx
            tok = (row // PARTS) * N + idx
            x = tl.load(Z + tok[:, None] * D + col[None, :], mask[:, None], 0.)
            f = tl.fma(x, tl.load(FG + loc, mask, 0.)[:, None], f)
            if DRM:
                g = tl.fma(x, tl.load(BG + loc, mask, 0.)[:, None], g)
        p += _butterfly32(f, TILE)
        if DRM:
            q += _butterfly32(g, TILE)
    tl.store(Pos + row * D + col, p)
    if DRM:
        tl.store(Neg + row * D + col, q)


@triton.jit
def _read_slots(X, b, idx, d, S: tl.constexpr, D: tl.constexpr):
    return tl.load(X + (b * S + idx[:, None]) * D + d[None, :],
                   (idx[:, None] < S) & (d[None, :] < D), 0.)


@triton.jit
def _write_slots(X, b, idx, d, val, S: tl.constexpr, D: tl.constexpr):
    tl.store(X + (b * S + idx[:, None]) * D + d[None, :], val,
             (idx[:, None] < S) & (d[None, :] < D))


@triton.jit
def _valid_max(dots, valid):
    values = tl.where(valid, dots, -float("inf"))
    return tl.where(tl.sum((values != values).to(tl.int32), 0) > 0, float("nan"), tl.max(values, 0))


@triton.jit
def _select(slots, mask):
    return tl.sum(tl.where(mask[:, None], slots, 0.), 0)


@triton.jit
def _columns(x, ROWS: tl.constexpr, COLS: tl.constexpr):
    # Split low bits first, retaining column order for serial FP32 operations.
    cols = (x,)
    for level in tl.static_range(COLS.bit_length() - 1):
        even = ()
        odd = ()
        for i in tl.static_range(1 << level):
            a, b = tl.split(tl.reshape(cols[i], (ROWS, COLS >> (level + 1), 2)))
            even += (a,)
            odd += (b,)
        cols = even + odd
    return cols


@triton.jit
def _ordered_sum(x, ROWS: tl.constexpr, COLS: tl.constexpr):
    # Keep the CUDA GEMV partials distributed. Splitting all 16 or 32
    # lanes at once replicates them across threads and spills the scan.
    if COLS >= 16:
        acc = tl.full((ROWS, 1), 0., tl.float32)
        for i in tl.range(COLS, num_stages=1, loop_unroll_factor=1):
            acc += tl.gather(x, tl.full((ROWS, 1), i, tl.int32), axis=1)
        return tl.reshape(acc, (ROWS,))
    cols = _columns(x, ROWS, COLS)
    acc = cols[0]
    for i in tl.static_range(1, COLS):
        acc += cols[i]
    return tl.reshape(acc, (ROWS,))


@triton.jit
def _gemv_lanes(anchor, vec, S: tl.constexpr, LANES: tl.constexpr, STRIDED: tl.constexpr):
    K: tl.constexpr = 128 // LANES
    if STRIDED:
        anchor = tl.permute(tl.reshape(anchor, (S, K, LANES)), (0, 2, 1))
        vec = tl.trans(tl.reshape(vec, (K, LANES)))
    a = _columns(anchor, S * LANES, K)
    v = _columns(vec, LANES, K)
    dots = tl.full((S, LANES), 0., tl.float32)
    for i in tl.static_range(K):
        dots = tl.fma(tl.reshape(a[i], (S, LANES)), tl.reshape(v[i], (1, LANES)), dots)
    return dots


@triton.jit
def _sim(slots, vec, CUDA: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr,
         DOT: tl.constexpr = False, GRAM: tl.constexpr = False):
    # ROWS is the native matrix height, which can differ from the padded
    # slot count. A one-row GEMV and a vector dot use different reductions.
    S: tl.constexpr = slots.shape[0]
    if D != 128:
        return tl.sum(slots * vec[None, :], 1)
    elif CUDA:
        if DOT:
            # GB300 torch.dot folds adjacent products before the butterfly.
            pairs = tl.sum(tl.reshape(slots * vec[None, :], (S, 64, 2)), 2)
            return tl.reshape(_butterfly(pairs, S, 64, 1), (S,))
        elif ROWS == 1:
            return _ordered_sum(_gemv_lanes(slots, vec, S, 32, False), S, 32)
        else:
            return _ordered_sum(_gemv_lanes(slots, vec, S, 16, True), S, 16)
    else:
        if GRAM:
            return tl.reshape(_gemv_lanes(slots, vec, S, 1, True), (S,))
        # Grace CPU GEMV and dot use four strided accumulators and pairwise adds.
        lanes = _gemv_lanes(slots, vec, S, 4, True)
        return tl.sum(tl.sum(tl.reshape(lanes, (S, 2, 2)), 2), 1)


@triton.jit
def _single(row, vec, CUDA: tl.constexpr, D: tl.constexpr, DOT: tl.constexpr = False):
    return tl.reshape(_sim(row[None, :], vec, CUDA, D, 1, DOT), ())


@triton.jit
def _best(slots, valid, vec, CUDA: tl.constexpr, D: tl.constexpr):
    many = _valid_max(_sim(slots, vec, CUDA, D, slots.shape[0]), valid)
    if CUDA and D == 128:
        one = _single(_select(slots, valid), vec, CUDA, D)
        return tl.where(tl.sum(valid.to(tl.int32), 0) == 1, one, many)
    return many


@triton.jit
def _unit(v, CUDA: tl.constexpr = True):
    # CUDA sum uses four adjacent FP32 elements per lane at D=128.
    # Preserve its within-lane order before the butterfly reduction.
    sq = v * v
    if v.shape[0] == 128 and not CUDA:
        # ATen CPU sum folds stride 32, then stride 8, then consecutive lanes.
        groups = tl.permute(tl.reshape(sq, (4, 4, 8)), (2, 1, 0))
        lanes = _sum_four(_sum_four(groups, 128), 32)
        from_sq = tl.reshape(_ordered_sum(lanes, 1, 8), ())
    elif v.shape[0] == 128:
        from_sq = tl.sum(_sum_four(sq, 128), 0)
    elif v.shape[0] == 64:
        from_sq = tl.sum(_butterfly32(tl.sum(tl.reshape(sq, (2, 32, 1)), 0), 1), 0)
    elif v.shape[0] == 32:
        from_sq = tl.sum(_butterfly32(tl.reshape(sq, (32, 1)), 1), 0)
    else:
        from_sq = tl.sum(sq, 0)
    ok = (from_sq > 1.e-12) & (from_sq < float("inf"))
    return tl.where(ok, tl.div_rn(v, tl.sqrt_rn(from_sq)), 0.)


@triton.jit
def _separate(v, a, recent, rv, long_mem, lv, pos, veto,
              anchor_cap: tl.constexpr, pos_cap: tl.constexpr, CUDA: tl.constexpr, D: tl.constexpr):
    # PR-2K compacts the two banks together. Only a single valid row in
    # their union uses the contiguous float4 GEMV on GB300.
    r = _valid_max(_sim(recent, v, CUDA, D, 2), rv)
    l = _valid_max(_sim(long_mem, v, CUDA, D, 2), lv)
    clear = (r < pos_cap) & (l < pos_cap)
    if CUDA and D == 128:
        count = tl.sum(rv.to(tl.int32) + lv.to(tl.int32), 0)
        row = _select(recent, rv) + _select(long_mem, lv)
        clear = tl.where(count == 1, _single(row, v, CUDA, D) < pos_cap, clear)
    dot = _single(v, pos, CUDA, D, True)
    return ((a > -float("inf")) & (a <= anchor_cap) & clear
            & (~veto | (dot.to(tl.float64) < tl.full((), pos_cap, tl.float64))))


@triton.jit
def _long_write(mem, qual, stamp, valid, idx, pos, score, step, admit,
                L: tl.constexpr, GAP: tl.constexpr, CUDA: tl.constexpr, D: tl.constexpr):
    sim = _best(mem, valid, pos, CUDA, D)
    latest = tl.max(tl.where(valid, stamp, -9223372036854775807), 0)
    free = tl.min(tl.where((idx < L) & ~valid, idx, L), 0)
    nonempty = tl.sum(valid.to(tl.int32), 0) > 0
    novelty = tl.where(nonempty, 1. - sim.to(tl.float64), 1.)
    insert = admit & (~nonempty | (step - latest >= GAP)) & (novelty >= tl.full((), 0.06, tl.float64))
    # Stream Gram rows instead of materializing L x L x D. Uniform
    # control flow keeps all CTA barriers outside data-dependent branches.
    closest = tl.full(idx.shape, -1., tl.float32)
    # The interpreter can skip the serial CPU Gram calculation until
    # replacement is possible. Keep the CUDA loop bound static.
    rows = L
    if not CUDA:
        rows = tl.where(insert & (free == L), L, 0)
    for i in range(rows):
        dots = _sim(mem, _select(mem, idx == i), CUDA, D, L, GRAM=True)
        closest = tl.maximum(closest, tl.where(idx == i, -1., dots))
    utility = tl.where(idx < L, qual * tl.maximum(0.05, 1. - closest), float("inf"))
    weakest = tl.argmin(utility, 0)
    replace = tl.where(score * novelty > tl.min(utility, 0), weakest, L)
    slot = tl.where(free < L, free, replace)
    wr = insert & (idx == slot) & (idx < L)
    return (tl.where(wr[:, None], pos[None, :], mem), tl.where(wr, score.to(tl.float32), qual),
            tl.where(wr, step, stamp), valid | wr)


@triton.jit
def _scan_kernel(Pos, Neg, Center, Flags, Quality, Anchor, AnchorValid, AnchorScores, NegAnchorSim,
                 Recent, RecentQual, RecentStep, RecentValid, Long, LongQual, LongStep, LongValid,
                 Prov, Count, Age, XY, ProvValid, Drm, Strength, DrmAge, DrmValid, Step, Absence, SinceWrite, PartKeep,
                 n, D: tl.constexpr, WIDTH: tl.constexpr, A: tl.constexpr, R: tl.constexpr,
                 L: tl.constexpr, P: tl.constexpr, M: tl.constexpr, S: tl.constexpr,
                 DRM: tl.constexpr, GAP: tl.constexpr, TTL: tl.constexpr, DECAY: tl.constexpr,
                 OBS: tl.constexpr, ACAP: tl.constexpr, PCAP: tl.constexpr, CUDA: tl.constexpr):
    # One program owns all mutable slots for a BK row. No cross-CTA
    # coordination, atomics, or data-dependent host work between frames.
    b = tl.program_id(0)
    j = tl.arange(0, S)
    d = tl.arange(0, WIDTH)
    anchor = _read_slots(Anchor, b, j, d, A, D)
    av = tl.load(AnchorValid + b * A + j, j < A, False)
    # Each row stores the prompt dot followed by GEMVs of lengths 1..A-1.
    part_count = tl.sum((av & (j != 0)).to(tl.int32), 0)
    part_start = 1 + part_count * (part_count - 1) // 2
    prompt_valid = tl.load(AnchorValid + b * A)
    recent = _read_slots(Recent, b, j, d, R, D)
    ri = b * R + j
    rq = tl.load(RecentQual + ri, j < R, 0.)
    rt = tl.load(RecentStep + ri, j < R, -1)
    rv = tl.load(RecentValid + ri, j < R, False)
    long_mem = _read_slots(Long, b, j, d, L, D)
    li = b * L + j
    lq = tl.load(LongQual + li, j < L, 0.)
    lt = tl.load(LongStep + li, j < L, -1)
    lv = tl.load(LongValid + li, j < L, False)
    if DRM:
        prov = _read_slots(Prov, b, j, d, P, D)
        pi = b * P + j
        pv = tl.load(ProvValid + pi, j < P, False)
        count = tl.load(Count + pi, j < P, 0)
        age = tl.load(Age + pi, j < P, 0)
        cy = tl.load(XY + 2 * pi, j < P, 0.)
        cx = tl.load(XY + 2 * pi + 1, j < P, 0.)
        drm = _read_slots(Drm, b, j, d, M, D)
        mi = b * M + j
        dv = tl.load(DrmValid + mi, j < M, False)
        strength = tl.load(Strength + mi, j < M, 0.)
        da = tl.load(DrmAge + mi, j < M, 0)
    step = tl.load(Step + b)
    absence = tl.load(Absence + b)
    since_write = tl.load(SinceWrite + b)
    # Represent the FIFO as a circular buffer until the final store.
    head = tl.full((), 0, tl.int32)
    for i in tl.range(0, n, num_stages=1):
        row = b * n + i
        step += 1
        flag = tl.load(Flags + row)
        eligible = (flag & 1) != 0
        pos = tl.load(Pos + row * D + d, d < D, 0.)
        score = tl.load(Quality + row)
        scores = AnchorScores + row * (1 + A * (A - 1) // 2)
        prompt_sim = tl.where(prompt_valid, tl.load(scores), -float("inf"))
        part_sim = tl.max(tl.load(scores + part_start + j, j < part_count, -float("inf")), 0)
        sim = tl.where(part_sim > prompt_sim, part_sim, prompt_sim)
        sim = tl.where(prompt_valid | (part_count > 0), sim, -1.).to(tl.float64)
        accepted = eligible & ((flag & 6) == 6) & (sim >= tl.full((), 0.30, tl.float64))
        visible = accepted | (eligible & ((flag & 64) != 0))
        absence = tl.where(visible, 0, absence + eligible.to(tl.int32))
        since_write = tl.where(accepted, 0, since_write + eligible.to(tl.int32))
        admit = accepted & ((flag & 8) != 0) & (sim >= tl.full((), 0.42, tl.float64))
        if PartKeep is not None:
            tl.store(PartKeep + row, admit)
        if R > 0:
            put = accepted & (j == head)
            recent = tl.where(put[:, None], pos[None, :], recent)
            rq = tl.where(put, score.to(tl.float32), rq)
            rt = tl.where(put, step, rt)
            rv = rv | put
            head = (head + accepted.to(tl.int32)) % R
        if L > 0:
            long_mem, lq, lt, lv = _long_write(long_mem, lq, lt, lv, j, pos, score, step, admit, L, GAP, CUDA, D)
        if DRM:
            # Expiry and cancellation precede mining even on a frame
            # whose foreground write replaces the last matching positive.
            age += pv.to(tl.int32)
            discard = pv & ((age > TTL) | (accepted & (_sim(prov, pos, CUDA, D, P) >= PCAP)))
            pv = pv & ~discard
            prov = tl.where(discard[:, None], 0., prov)
            count = tl.where(discard, 0, count)
            age = tl.where(discard, 0, age)
            cy = tl.where(discard, 0., cy)
            cx = tl.where(discard, 0., cx)
            da += dv.to(tl.int32)
            strength = tl.where(tl.sum(dv.to(tl.int32), 0) > 0, strength * DECAY, strength)
            evict = dv & ((strength < 0.15) | (accepted & (_sim(drm, pos, CUDA, D, M) >= PCAP)))
            dv = dv & ~evict
            drm = tl.where(evict[:, None], 0., drm)
            strength = tl.where(evict, 0., strength)
            da = tl.where(evict, 0, da)
            if P > 0:
                neg = tl.load(Neg + row * D + d, d < D, 0.)
                y = tl.load(Center + 2 * row)
                x = tl.load(Center + 2 * row + 1)
                veto = accepted | (((flag & 16) != 0) & (sim >= tl.full((), 0.45, tl.float64)))
                mine = eligible & ((flag & 32) != 0)
                mine &= _separate(neg, tl.load(NegAnchorSim + row), recent, rv, long_mem, lv,
                                  pos, veto, ACAP, PCAP, CUDA, D)
                ds = tl.where(dv, _sim(drm, neg, CUDA, D, M), -2.)
                hit_d = tl.max(ds, 0).to(tl.float64) >= tl.full((), 0.84, tl.float64)
                best_d = tl.argmax(ds, 0)
                near = tl.sqrt_rn((cy - y) * (cy - y) + (cx - x) * (cx - x)) <= 0.60
                ps = tl.where(pv & near, _sim(prov, neg, CUDA, D, P), -2.)
                hit_p = tl.max(ps, 0) >= 0.76
                best_p = tl.argmax(ps, 0)
                # Exactly one blend needs a second collision check.
                old_d = _select(drm, j == best_d)
                old_p = _select(prov, j == best_p)
                blend = _unit(tl.where(hit_d, 0.8 * old_d + 0.2 * neg, 0.65 * old_p + 0.35 * neg), CUDA)
                blend_sim = _best(anchor, av, blend, CUDA, D)
                safe = _separate(blend, blend_sim, recent, rv, long_mem, lv,
                                 pos, veto, ACAP, PCAP, CUDA, D)
                match = hit_d | hit_p
                write = mine & (~match | safe)
                next_count = tl.max(tl.where(j == best_p, count, 0), 0) + 1
                promote = write & ~hit_d & hit_p & (next_count >= OBS) & (M > 0)
                free_d = tl.min(tl.where(~dv & (j < M), j, M), 0)
                weak = tl.argmin(tl.where(j < M, strength, float("inf")), 0)
                new_d = promote & (j == tl.where(free_d < M, free_d, weak))
                boost = write & hit_d & (j == best_d)
                drm = tl.where((new_d | boost)[:, None], blend[None, :], drm)
                strength = tl.where(new_d, 1., tl.where(boost, tl.minimum(1., strength + 0.25), strength))
                da = tl.where(new_d | boost, 0, da)
                dv = dv | new_d
                free_p = tl.min(tl.where(~pv & (j < P), j, P), 0)
                oldest = tl.argmax(tl.where(j < P, age, -1), 0)
                slot = tl.where(hit_p, best_p, tl.where(free_p < P, free_p, oldest))
                put_p = write & ~hit_d & (j == slot)
                remove = promote & put_p
                pv = (pv | put_p) & ~remove
                age = tl.where(put_p, 0, age)
                count = tl.where(put_p, tl.where(promote, 0, tl.where(hit_p, next_count, 1)), count)
                cy = tl.where(put_p, tl.where(promote, 0., tl.where(hit_p, 0.5 * (cy + y), y)), cy)
                cx = tl.where(put_p, tl.where(promote, 0., tl.where(hit_p, 0.5 * (cx + x), x)), cx)
                new_p = tl.where(promote, 0., tl.where(hit_p, blend, neg))
                prov = tl.where(put_p[:, None], new_p[None, :], prov)
    tl.store(Step + b, step)
    tl.store(Absence + b, absence)
    tl.store(SinceWrite + b, since_write)
    if R > 0:
        dest = (j + R - head) % R
        _write_slots(Recent, b, tl.where(j < R, dest, R), d, recent, R, D)
        tl.store(RecentQual + b * R + dest, rq, j < R)
        tl.store(RecentStep + b * R + dest, rt, j < R)
        tl.store(RecentValid + b * R + dest, rv, j < R)
    _write_slots(Long, b, j, d, long_mem, L, D)
    tl.store(LongQual + li, lq, j < L)
    tl.store(LongStep + li, lt, j < L)
    tl.store(LongValid + li, lv, j < L)
    if DRM:
        _write_slots(Prov, b, j, d, prov, P, D)
        tl.store(Count + pi, count, j < P)
        tl.store(Age + pi, age, j < P)
        tl.store(XY + 2 * pi, cy, j < P)
        tl.store(XY + 2 * pi + 1, cx, j < P)
        tl.store(ProvValid + pi, pv, j < P)
        _write_slots(Drm, b, j, d, drm, M, D)
        tl.store(Strength + mi, strength, j < M)
        tl.store(DrmAge + mi, da, j < M)
        tl.store(DrmValid + mi, dv, j < M)


_NATIVE_WRITER = bank.update_object_bank_post_chunk
_WRITER_SIGNATURE = inspect.signature(_NATIVE_WRITER)
WRITER_MODES = ("prompt_parts", "pos_bank", "pos_provisional_drm", "pos_drm_presence", "decoder_compic2")


def _descriptors(weights, tokens):
    if weights.ndim == 3:
        return torch.bmm(weights, tokens)
    return torch.bmm(weights[:, None, :], tokens).squeeze(1)


def _pool_descriptors(weights, tokens, kernels, bg=None):
    """Match PR-2K's CUDA GEMV before normalization and the 0.30 admission gate.

    The 8x8 path uses the same four consecutive FMAs per lane even for
    identical tokens. CPU GEMV has a different order, so CPU dispatch
    stays with the native writer.
    """
    rows, cells, d = tokens.shape
    drm = bg is not None
    # Direct CPU interpreter runs need ATen's CPU pooling order.
    if tokens.is_cuda and ((d == 128 and cells in (2304, 4096, 5184)) or (cells == 64 and d % 8 == 0)):
        # GB300 uses nine vector-aligned splits at teacher resolutions
        # and a single four-products-per-lane reduction for small maps.
        chunk = 128 if cells == 64 else triton.cdiv(cells, 9 * 8) * 8
        parts = weights.size(1) if weights.ndim == 3 else 1
        raw = tokens.new_empty((*weights.shape[:-1], d))
        neg = torch.empty_like(raw) if drm else None
        kernels.append(_descriptor_kernel[(d // 8, rows * parts)](
            weights.contiguous(), bg, tokens.contiguous(), raw, neg, cells, d, 8, chunk, drm, parts,
            num_warps=2, enable_fp_fusion=False))
        return raw, neg
    return _descriptors(weights, tokens), _descriptors(bg, tokens) if drm else None


@triton.jit
def _competitor_descriptor_kernel(W, Z, Raw, Mass, N: tl.constexpr, BLOCK: tl.constexpr):
    # The decoder's 48-channel GEMV uses 16 blocks of 128 lanes.
    row = tl.program_id(1)
    col = tl.program_id(0) * 4 + tl.arange(0, 4)
    lane = tl.arange(0, 128)
    raw = tl.full((4,), 0., tl.float32)
    for i in tl.static_range(4):
        acc = tl.full((4,), 0., tl.float32)
        for j in tl.range(4, num_stages=1):
            v = tl.full((128, 4), 0., tl.float32)
            for k in tl.static_range(tl.cdiv(N, 2048)):
                idx = k * 2048 + j * 512 + i * 128 + lane
                loc = row * N + idx
                z = tl.load(Z + loc[:, None] * 48 + col[None, :], idx[:, None] < N, 0.)
                v = tl.fma(z, tl.load(W + loc, idx < N, 0.)[:, None], v)
            acc += tl.reshape(_butterfly(v, 1, 128, 4), (4,))
        raw += acc
    tl.store(Raw + row * 48 + col, raw)
    if tl.program_id(0) == 0:
        cell = tl.arange(0, BLOCK)
        w = tl.load(W + row * N + cell, cell < N, 0.)
        tl.store(Mass + row, _row_mass(w, N, BLOCK))


@triton.jit
def _competitor_scan(Candidates, Keep, Protos, Valid, Strength, n,
                     D: tl.constexpr, WIDTH: tl.constexpr, S: tl.constexpr,
                     BLOCK: tl.constexpr, DECAY: tl.constexpr):
    b = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    d = tl.arange(0, WIDTH)
    idx = b * S + j
    slots = _read_slots(Protos, b, j, d, S, D)
    valid = tl.load(Valid + idx, j < S, False)
    strength = tl.load(Strength + idx, j < S, 0.)
    for i in range(n):
        strength *= DECAY
        valid = valid & (strength >= 0.15)
        free = tl.min(tl.where((j < S) & ~valid, j, S), 0)
        weak = tl.argmin(tl.where(j < S, strength, float("inf")), 0)
        row = b * n + i
        write = tl.load(Keep + row) & (j == tl.where(free < S, free, weak))
        v = tl.load(Candidates + row * D + d, d < D, 0.)
        slots = tl.where(write[:, None], v[None, :], slots)
        strength = tl.where(write, 1., strength)
        valid = valid | write
    _write_slots(Protos, b, j, d, slots, S, D)
    tl.store(Valid + idx, valid, j < S)
    tl.store(Strength + idx, strength, j < S)


@triton.jit
def _parts_scan(Candidates, Keep, Rates, Slow, n,
                P: tl.constexpr, D: tl.constexpr, WIDTH: tl.constexpr):
    b = tl.program_id(0)
    j = tl.arange(0, WIDTH)
    for part in range(P):
        dest = (b * P + part) * D + j
        v = tl.load(Slow + dest, j < D, 0.)
        for i in range(n):
            row = b * n + i
            idx = row * P + part
            c = tl.load(Candidates + idx * D + j, j < D, 0.)
            rate = tl.load(Rates + row)
            blend = (1. - rate).to(tl.float32) * v + rate.to(tl.float32) * c
            v = tl.where(tl.load(Keep + idx), _unit(blend), v)
        tl.store(Slow + dest, v, j < D)


@triton.jit
def _paired_dot_kernel(Candidates, Protos, Scores, n, P: tl.constexpr, D: tl.constexpr, WIDTH: tl.constexpr):
    # One candidate per frame and part. Decoder foreground has P=1.
    idx = tl.program_id(0)
    proto = (idx // P // n) * P + idx % P
    d = tl.arange(0, WIDTH)
    x = tl.load(Candidates + idx * D + d, d < D, 0.).to(tl.float32)
    y = tl.load(Protos + proto * D + d, d < D, 0.).to(tl.float32)
    tl.store(Scores + idx, tl.sum(x * y, 0))


def _paired_dots(candidates, protos, n, kernels):
    if protos.ndim == 2:
        bk, d = protos.shape
        parts = 1
        shape = (bk, n)
    else:
        bk, parts, d = protos.shape
        shape = (bk, n, parts)
    if candidates.shape != (bk * n * parts, d):
        raise ValueError("incompatible candidate and prototype geometry")
    scores = candidates.new_empty(shape, dtype=torch.float32)
    if not scores.numel():
        return scores
    kernels.append(_paired_dot_kernel[(scores.numel(),)](
        candidates.contiguous(), protos.contiguous(), scores, n, parts, d, triton.next_power_of_2(d),
        num_warps=2, enable_fp_fusion=False))
    return scores


def _write_competitors(kw, state, n, acap, decay, kernels, *, fast_scores=False):
    dec = kw["dec_out"]
    if dec is None or "writer_tok" not in dec:
        return state
    if state.dec_fg_valid is not None and state.dec_fg_proto is not None:
        live = dec["live_prompt_proto"].float()
        seed = ~state.dec_fg_valid & dec["live_prompt_valid"].bool() & bank._valid_descriptor(live)
        state.dec_fg_valid |= seed
        state.dec_fg_proto = torch.where(seed[..., None], live, state.dec_fg_proto)
    state.global_frame_step += n
    if not n or state.dec_comp_valid is None or state.dec_comp_strength is None:
        return state
    bk, slots = state.dec_comp_valid.shape
    if not bk or not slots:
        return state
    if state.dec_fg_valid is None or state.dec_comp_protos is None:
        for _ in range(n):
            state.dec_comp_strength.mul_(decay)
            state.dec_comp_valid &= state.dec_comp_strength >= 0.15
        return state
    tokens, _, soft, valid, _, _, _ = _frontier(kw, n, dec, "writer_tok")
    rows, cells, d = tokens.shape
    if d != state.dec_comp_protos.size(-1):
        raise ValueError("incompatible competitor width")
    spatial = dec["s_pos_map"][:, -n:].float().reshape(rows, cells)
    weights = (1. - soft.reshape(rows, cells)) * (spatial > 0.35)
    if tokens.is_cuda and d == 48 and cells in (2304, 4096, 5184):
        mass = weights.new_empty(rows)
        raw = tokens.new_empty((rows, d))
        kernels.append(_competitor_descriptor_kernel[(d // 4, rows)](
            weights.contiguous(), tokens.contiguous(), raw, mass, cells, triton.next_power_of_2(cells),
            num_warps=4, enable_fp_fusion=False))
    else:
        mass = weights.sum(1)
        raw, _ = _pool_descriptors(weights, tokens, kernels)
    raw = (raw * mass.clamp_min(0.01).reciprocal()[:, None] if tokens.is_cuda
           else raw / mass.clamp_min(0.01)[:, None])
    candidate = bank._safe_l2_norm_fp32(raw)
    valid &= (mass.double() > 0.01) & bank._valid_descriptor(raw)
    valid &= state.dec_fg_valid.expand(bk, n).reshape(rows)
    if state.dec_fg_proto is not None:
        if fast_scores:
            sim = _paired_dots(candidate, state.dec_fg_proto, n, kernels)
        else:
            sim = torch.stack([torch.dot(candidate[i * n + j], state.dec_fg_proto[i, 0])
                               for i in range(bk) for j in range(n)]).view(bk, n)
        valid &= ~(sim.flatten().double() > acap)
    kernels.append(_competitor_scan[(bk,)](
        candidate, valid, state.dec_comp_protos, state.dec_comp_valid, state.dec_comp_strength,
        n, d, triton.next_power_of_2(d), slots, triton.next_power_of_2(slots), decay,
        num_warps=1, enable_fp_fusion=False))
    return state


def _write_parts(kw, state, n, kernels, *, fast_scores=False):
    state.global_frame_step += n
    rate = kw["part_ema_rate"]
    if rate <= 0 or not state.part_valid.size(1):
        return state
    z, _, soft, valid, occ, iou, _ = _frontier(kw, n, kw["mid_out"], "z_enc")
    quality = 0.5 * (occ.double() + iou.double())
    return _update_parts(state, n, kernels, rate, z, soft, soft, quality, valid, fast_scores=fast_scores)


def _update_parts(state, n, kernels, rate, z, soft, pool, quality, valid, *, fast_scores=False):
    rows, cells, d = z.shape
    bk, parts, _ = state.immutable_part_protos.shape
    valid &= (quality >= 0.70) & (soft.flatten(1).sum(1).double() > 0.25)
    imm = state.immutable_part_protos
    scores = torch.bmm(z.reshape(bk, n * cells, d), imm.transpose(1, 2)).view(rows, cells, parts)
    weights = pool.view(rows, cells, 1) * torch.softmax(6. * scores, -1)
    raw, _ = _pool_descriptors(weights.transpose(1, 2), z, kernels)
    cand = bank._safe_l2_norm_fp32(raw).view(rows * parts, d)
    if fast_scores:
        sim = _paired_dots(cand, imm, n, kernels)
    else:
        sim = torch.stack([torch.dot(cand[(i * n + j) * parts + p], imm[i, p])
                           for i in range(bk) for j in range(n) for p in range(parts)]).view(bk, n, parts)
    keep = valid[:, None] & (weights.sum(1).double() > 0.05)
    keep &= (state.part_valid[:, None] & (sim.double() >= 0.70)).view(rows, parts)
    kernels.append(_parts_scan[(bk,)](
        cand, keep, quality * rate, state.slow_part_protos, n, parts, d,
        triton.next_power_of_2(d), num_warps=1, enable_fp_fusion=False))
    return state


def _frontier(kw, n, mid, token_key):
    mask = kw["mask_logits"]
    b, t, k, h, w = mask.shape
    rows = b * k * n
    tokens = mid[token_key][:, -n:].float()
    hp, wp, d = tokens.shape[-3:]
    cells = hp * wp
    tokens = tokens.reshape(rows, cells, d)
    logits = mask[:, -n:].transpose(1, 2).reshape(rows, 1, h, w).float()

    def frontier(x):
        if x.shape == (b, t, k):
            x = x.transpose(1, 2)
        return x.reshape(b * k, t)[:, -n:].reshape(rows).float().contiguous()

    occ = frontier(kw["occ_logits"])
    valid = torch.isfinite(logits).flatten(1).all(1) & torch.isfinite(occ)
    admit = None
    if "admit_prob" in mid:
        # The midpoint retains full-window indices even for suffix logits.
        feature_t = mid[token_key].size(1)
        admit = mid["admit_prob"].reshape(b * k, feature_t)[:, -n:].reshape(rows).float().contiguous()
        valid &= torch.isfinite(admit)
    occ = torch.sigmoid(occ.clamp(-20., 20.))
    iou = occ
    if kw["pred_iou"] is not None:
        raw = frontier(kw["pred_iou"])
        valid &= torch.isfinite(raw)
        iou = raw.clamp(0., 1.)

    # Use ATen's adaptive-area convention even for nonintegral strides.
    soft = torch.nn.functional.adaptive_avg_pool2d(torch.sigmoid(logits), (hp, wp))
    return tokens, logits, soft, valid, occ, iou, admit


def _pool(kw, n, drm, kernels):
    mid = kw["mid_out"]
    tokens, logits, soft, valid, occ, iou, admit = _frontier(kw, n, mid, "writer_tok")
    rows, cells, d = tokens.shape
    hp, wp = soft.shape[-2:]
    if admit is None:
        raise KeyError("admit_prob")
    v11 = bool(kw["objbank_v11_gates"])
    binary = logits > 0.
    area_ok = binary.sum((-2, -1)).flatten() >= max(1, int(kw["min_fg_area_px"]))
    recent_q, long_q = kw["recent_q_thresh"], kw["long_q_thresh"]
    hard = torch.nn.functional.adaptive_avg_pool2d(binary.float(), (hp, wp)) if v11 else None
    halo = torch.nn.functional.max_pool2d((hard > 0).float(), 5, 1, 2) if v11 and drm else None
    sp = mid["s_pos_map"][:, -n:].float().reshape(rows, cells).contiguous() if drm else None
    fg = soft.new_empty((rows, cells))
    bg = torch.empty_like(fg) if drm else None
    center = soft.new_empty((rows, 2)) if drm else None
    flags = soft.new_empty(rows, dtype=torch.int32)
    quality = soft.new_empty(rows, dtype=torch.float64)
    kernels.append(_pool_kernel[(rows,)](
        soft, hard, halo, sp, fg, bg, center, flags, valid, occ, iou, admit, quality,
        area_ok, 0.42 if recent_q is None else float(recent_q), 0.50 if long_q is None else float(long_q),
        hp, wp, triton.next_power_of_2(cells), v11, drm, soft.is_cuda, num_warps=4, enable_fp_fusion=False))

    raw, raw_neg = _pool_descriptors(fg, tokens, kernels, bg)
    # Batch the independent descriptor rows so DRM pays for one set of
    # ATen norm/validity launches. Keep the native FP32 reduction over D.
    descriptors = torch.stack((raw, raw_neg)) if drm else raw[None]
    normalized = bank._safe_l2_norm_fp32(descriptors)
    usable = bank._valid_descriptor(descriptors)
    pos = normalized[0]
    # Cancellation rejects support, but preserves visibility, aging and legacy mining.
    bad = ((flags & 2) != 0) & ~usable[0]
    flags &= ~(bad.int() * (2 | 4 | 16 | (32 if v11 else 0)))
    neg = None
    if drm:
        neg = normalized[1]
        flags &= ~((~usable[1]).int() << 5)
    return (pos, neg, center, flags, quality), soft, fg


def _check_carry(state, bk, device):
    """Reject malformed carry before handing any raw slot pointers to Triton."""
    d = state.prompt_proto.size(-1)
    parts = state.part_valid.size(1)
    if (state.prompt_proto.shape != (bk, 1, d) or state.prompt_valid.shape != (bk, 1)
            or state.part_valid.shape != (bk, parts)
            or state.immutable_part_protos.shape != (bk, parts, d)
            or state.slow_part_protos.shape != (bk, parts, d)
            or state.global_frame_step.shape != (bk,) or state.occ_streak.shape != (bk,)):
        raise ValueError("inconsistent object-bank anchor or counter geometry")
    for counter in (state.absence_streak, state.steps_since_trusted_write):
        if counter is not None and counter.shape != (bk,):
            raise ValueError("inconsistent object-bank counter geometry")
    for prefix, extra in (("recent", ("qual", "step")), ("long", ("qual", "step")),
                          ("prov_neg", ("age", "count")), ("drm", ("strength", "age"))):
        valid = getattr(state, prefix + "_valid")
        shape = (bk, valid.size(1))
        if (valid.shape != shape or getattr(state, prefix + "_protos").shape != (*shape, d)
                or any(getattr(state, prefix + "_" + key).shape != shape for key in extra)):
            raise ValueError(f"inconsistent object-bank {prefix} geometry")
    if state.prov_neg_centroid.shape != (*state.prov_neg_valid.shape, 2):
        raise ValueError("inconsistent provisional centroid geometry")
    if state.dec_comp_valid is not None:
        shape = (bk, state.dec_comp_valid.size(1))
        if (state.dec_comp_valid.shape != shape
                or (state.dec_comp_protos is not None and state.dec_comp_protos.shape[:-1] != shape)
                or (state.dec_comp_strength is not None and state.dec_comp_strength.shape != shape)):
            raise ValueError("inconsistent decoder competitor geometry")
    if any(x.device != device for x in vars(state).values() if isinstance(x, torch.Tensor)):
        raise ValueError("object-bank carry and logits must share a device")


@triton.jit
def _anchor_scores_kernel(Pos, Prompt, Parts, Valid, Scores, n,
                          D: tl.constexpr, WIDTH: tl.constexpr, P: tl.constexpr, P_BLOCK: tl.constexpr):
    row = tl.program_id(0)
    b = row // n
    d = tl.arange(0, WIDTH)
    x = tl.load(Pos + row * D + d, d < D, 0.).to(tl.float32)
    prompt = tl.load(Prompt + b * D + d, d < D, 0.).to(tl.float32)
    out = Scores + row * (1 + P * (P + 1) // 2)
    tl.store(out, tl.sum(x * prompt, 0))
    if P > 0:
        p = tl.arange(0, P_BLOCK)
        valid = tl.load(Valid + b * P + p, p < P, False)
        parts = _read_slots(Parts, b, p, d, P, D).to(tl.float32)
        dots = tl.sum(parts * x[None, :], 1)
        # Stable compaction into the only triangular slice _scan_kernel reads.
        count = tl.sum(valid.to(tl.int32), 0)
        rank = tl.cumsum(valid.to(tl.int32), 0) - 1
        tl.store(out + 1 + count * (count - 1) // 2 + rank, dots, valid)


@triton.jit
def _neg_anchor_sim_kernel(Neg, Anchor, Valid, Scores, n,
                           D: tl.constexpr, WIDTH: tl.constexpr, S: tl.constexpr, S_BLOCK: tl.constexpr):
    row = tl.program_id(0)
    b = row // n
    d = tl.arange(0, WIDTH)
    s = tl.arange(0, S_BLOCK)
    x = tl.load(Neg + row * D + d, d < D, 0.).to(tl.float32)
    slots = _read_slots(Anchor, b, s, d, S, D).to(tl.float32)
    valid = tl.load(Valid + b * S + s, s < S, False)
    tl.store(Scores + row, _valid_max(tl.sum(slots * x[None, :], 1), valid))


def _anchor_scores(pos, state, n, *, fast_scores=False, kernels=None):
    """PR-2K evaluates the prompt dot and valid-part GEMV separately.

    A one-row GEMV rounds differently from both torch.dot and a multi-row
    GEMV on GB300. Compact valid slots first, then select the matching GEMV
    size on device. Boolean indexing on CUDA would synchronize the host and
    prevent graph capture. The scan reads only the prefix result for the
    current valid count (at most four parts in the teacher).
    """
    valid = state.part_valid
    bk, parts = valid.shape
    imm = state.immutable_part_protos
    if fast_scores:
        d = pos.size(-1)
        scores = pos.new_empty(bk * n * (1 + parts * (parts + 1) // 2), dtype=torch.float32)
        kernel = _anchor_scores_kernel[(bk * n,)](
            pos.contiguous(), state.prompt_proto.contiguous(), imm.contiguous(), valid.contiguous(), scores,
            n, d, triton.next_power_of_2(d), parts, triton.next_power_of_2(max(1, parts)),
            num_warps=4, enable_fp_fusion=False)
        if kernels is not None:
            kernels.append(kernel)
        return scores
    if parts:
        order = valid.argsort(dim=1, descending=True, stable=True)
        imm = imm.gather(1, order[..., None].expand_as(imm))
    scores = []
    for i in range(bk):
        for j in range(n):
            vec = pos[i * n + j]
            scores.append(torch.dot(vec, state.prompt_proto[i, 0]).view(1))
            for count in range(1, parts + 1):
                scores.append(imm[i, :count] @ vec)
    return torch.cat(scores)


def _neg_anchor_sim(neg, anchor, valid, n, *, fast_scores=False, kernels=None):
    """Select PR-2K's exact compact GEMV size without CUDA boolean indexing."""
    bk, slots = valid.shape
    if not slots or not bk or not n:
        return torch.full((bk, n), -torch.inf, device=neg.device, dtype=neg.dtype)
    if fast_scores:
        d = neg.size(-1)
        scores = neg.new_empty((bk, n), dtype=torch.float32)
        kernel = _neg_anchor_sim_kernel[(bk * n,)](
            neg.contiguous(), anchor.contiguous(), valid.contiguous(), scores,
            n, d, triton.next_power_of_2(d), slots, triton.next_power_of_2(max(1, slots)),
            num_warps=4, enable_fp_fusion=False)
        if kernels is not None:
            kernels.append(kernel)
        return scores
    order = valid.argsort(dim=1, descending=True, stable=True)
    compact = anchor.gather(1, order[..., None].expand_as(anchor))
    scores = torch.cat([compact[b, :count] @ neg[b * n + i]
                        for b in range(bk) for i in range(n) for count in range(1, slots + 1)])
    count = valid.sum(1, keepdim=True)
    j = torch.arange(slots, device=neg.device)
    index = count * (count - 1) // 2 + j
    selected = scores.view(bk, n, -1).gather(2, index[:, None].expand(-1, n, -1))
    return selected.masked_fill((j >= count)[:, None], -torch.inf).amax(2)


def _write(kw, kernels, *, fast_scores=False):
    mode = bank.normalize_objbank_mode(kw["mode"])
    mask = kw["mask_logits"]
    if mask.ndim != 5:
        raise ValueError(f"Expected 5D mask_logits, got shape={tuple(mask.shape)}")
    b, t, k, _, _ = mask.shape
    bk = b * k
    n = kw["objbank_update_last_n"]
    if n is None:
        n = t - 1
    if _SUFFIX_WRITER_ACTIVE.get() is mask and n == t and t >= 1:
        # Logical left padding only. _frontier reads the last n rows of
        # each tensor independently. Materializing the unused prefix would
        # launch copies for the entire high-resolution mask on every step.
        mid = kw["mid_out"]
        t = mid["writer_tok"].size(1) if mid is not None and "writer_tok" in mid else t + 1
    if not isinstance(n, int) or not 0 <= n < t:
        raise ValueError(f"objbank_update_last_n={n} must exclude prompt slot zero (T={t})")
    incoming = kw["incoming_state"]
    if incoming is not None and (incoming.mode != mode or incoming.prompt_proto.size(0) != bk):
        raise ValueError("Object-bank mode or batch geometry changed within episode")
    if incoming is not None and incoming.initialized:
        _check_carry(incoming, bk, mask.device)
        state = bank.clone_detached_tree(incoming)
        for key, value in vars(state).items():
            if isinstance(value, torch.Tensor) and not value.is_contiguous():
                setattr(state, key, value.contiguous())
    else:
        state = bank.make_empty_object_bank_state(
            bk, mode=mode, device=mask.device, **{key: kw[key] for key in (
                "d_bank", "num_parts", "recent_slots", "long_slots", "prov_neg_slots", "drm_slots")})
    if state.absence_streak is None:
        state.absence_streak = state.occ_streak.clone()
    if state.steps_since_trusted_write is None:
        state.steps_since_trusted_write = torch.zeros_like(state.occ_streak)
    v11 = bool(kw["objbank_v11_gates"])
    drm = mode in ("pos_provisional_drm", "pos_drm_presence")
    acap, pcap = bank.resolve_drm_similarity_caps(**{key: kw[key] for key in (
        "objbank_v11_gates", "max_anchor_sim_cap", "max_pos_sim_cap", "cancel_reacq_sim")})
    decay = (0.90 if v11 else 0.96) if kw["drm_decay"] is None else float(kw["drm_decay"])
    if mode == "decoder_compic2":
        return _write_competitors(kw, state, n, acap, decay, kernels, fast_scores=fast_scores)
    mid = kw["mid_out"]
    if mid is None:
        return state
    prompt, parts = mid["live_prompt_proto"].float(), mid["live_part_protos"].float()
    valid_live = bank._valid_descriptor(torch.cat((prompt, parts), 1))
    seed = ~state.prompt_valid & mid["live_prompt_valid"].bool() & valid_live[:, :1]
    state.prompt_proto = torch.where(seed[..., None], prompt, state.prompt_proto)
    state.prompt_valid |= seed
    add = ~state.part_valid & state.prompt_valid & mid["live_part_valid"].bool() & valid_live[:, 1:]
    state.immutable_part_protos = torch.where(add[..., None], parts, state.immutable_part_protos)
    state.slow_part_protos = torch.where(add[..., None], parts, state.slow_part_protos)
    state.part_valid |= add
    if incoming is not None and drm:
        bank.purge_anchor_colliding_negatives(
            state, acap, anchor_mask=torch.cat((seed, add), 1),
            include_live_positives=True, live_pos_sim_cap=pcap)
    if not bk or not n:
        return state

    if mode == "prompt_parts":
        return _write_parts(kw, state, n, kernels, fast_scores=fast_scores)
    d = state.prompt_proto.size(-1)
    if mid["writer_tok"].shape[:2] != (bk, t) or mid["writer_tok"].size(-1) != d:
        raise ValueError("incompatible object-bank writer geometry")
    anchor = torch.cat((state.prompt_proto, state.immutable_part_protos), 1)
    av = torch.cat((state.prompt_valid, state.part_valid), 1)
    if av.shape != anchor.shape[:2] or anchor.size(-1) != d:
        raise ValueError("incompatible object-bank anchors")
    dims = [x.size(1) for x in (av, state.recent_valid, state.long_valid, state.prov_neg_valid, state.drm_valid)]
    obs = kw["min_confirm_obs"]
    pooled, soft, fg = _pool(kw, n, drm, kernels)
    flags, quality = pooled[-2:]
    z = mid.get("z_enc")
    ema = (kw["enable_pos_bank_part_ema"] and kw["part_ema_rate"] > 0
           and state.part_valid.size(1) and isinstance(z, torch.Tensor))
    keep = torch.empty_like(flags, dtype=torch.bool) if ema else None
    anchor_scores = _anchor_scores(pooled[0], state, n, fast_scores=fast_scores, kernels=kernels)
    neg_anchor_sim = _neg_anchor_sim(pooled[1], anchor, av, n, fast_scores=fast_scores, kernels=kernels) if drm else None
    kernels.append(_scan_kernel[(bk,)](
        *pooled, anchor, av, anchor_scores, neg_anchor_sim,
        state.recent_protos, state.recent_qual, state.recent_step, state.recent_valid,
        state.long_protos, state.long_qual, state.long_step, state.long_valid,
        state.prov_neg_protos, state.prov_neg_count, state.prov_neg_age, state.prov_neg_centroid,
        state.prov_neg_valid, state.drm_protos, state.drm_strength, state.drm_age, state.drm_valid,
        state.global_frame_step, state.absence_streak, state.steps_since_trusted_write, keep,
        n, d, triton.next_power_of_2(d),
        *dims, triton.next_power_of_2(max(dims)), drm, int(kw["min_long_gap"]), int(kw["prov_neg_ttl"]),
        decay, (3 if v11 else 2) if obs is None else int(obs), acap, pcap, mask.is_cuda,
        num_warps=8 if drm else 4, enable_fp_fusion=False))
    # Legacy carry may differ from absence until the first eligible frame.
    eligible = (flags.view(bk, n) & 1).any(1)
    state.occ_streak = torch.where(eligible, state.absence_streak, state.occ_streak)
    if ema:
        tokens = z[:, -n:].float().reshape(bk * n, fg.size(1), d)
        _update_parts(state, n, kernels, kw["part_ema_rate"], tokens, soft, fg, quality, keep,
                      fast_scores=fast_scores)
    return state


@torch.no_grad()
def _dispatch(kwargs, kernels, *, fast_scores=False):
    mask = kwargs["mask_logits"]
    if (not mask.is_cuda or bank.normalize_objbank_mode(kwargs["mode"]) not in WRITER_MODES
            or bank.is_checkpoint_or_aux_replay_active()
            or torch.cuda.get_device_capability(mask.device) != (10, 3)):
        if _SUFFIX_WRITER_ACTIVE.get() is mask:
            kwargs = _pad_native_writer(kwargs)
        return _NATIVE_WRITER(**kwargs)
    bound = _WRITER_SIGNATURE.bind(**kwargs)
    bound.apply_defaults()
    with torch.cuda.device(mask.device), torch.autocast("cuda", enabled=False):
        return _write(bound.arguments, kernels, fast_scores=fast_scores)


@wraps(_NATIVE_WRITER)
def update_object_bank_post_chunk(**kwargs):
    return _dispatch(kwargs, [])


@wraps(_NATIVE_WRITER)
def _fast_writer(**kwargs):
    return _dispatch(kwargs, [], fast_scores=True)


def _install_writer(stack, *, fast_scores):
    key = "update_object_bank_post_chunk"
    if getattr(bank, key) is not _NATIVE_WRITER:
        raise RuntimeError("ObjectBank writer already overridden")
    writer = _fast_writer if fast_scores else update_object_bank_post_chunk
    stack.callback(_restore_attr, bank, key, _NATIVE_WRITER, writer)
    setattr(bank, key, writer)


def install_g71c_objbank_triton(*, fast_scores: bool = False):
    """Install the SM103 writer. Overlapping leases must agree on fast_scores.

    Fused FP32 reductions can round differently at admission thresholds.
    Keep the native dot and GEMV order by default for exact evaluation.
    """
    if type(fast_scores) is not bool:
        raise TypeError("fast_scores must be bool")

    from gb300_speedup_lab.walnut_h4k4_lab import g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g63a

    # Verify the whole tree and loaded origins even on nested acquisitions.
    hashes = g63a.verify_pr2i_hashes()
    if hashes["second_opt.vos.object_bank_v1"] != "7e9990943c0f488e36f5698ab2e8fb24542607c640f0021e4dcbf4d8a6e02b91":
        raise RuntimeError("PR-2K ObjectBank writer SHA-256 mismatch")
    return _acquire("writer", _install_writer, fast_scores=fast_scores)
