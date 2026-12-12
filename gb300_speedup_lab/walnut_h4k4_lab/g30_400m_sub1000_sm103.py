"""Wave G30 for Flagship v3 400M, 1024:16, mbs=2, ga=2.

Install after G29, before compile/DDP, and release in reverse order. The
hooks are process-wide. The profile's 226.4652 ms is eight cuDNN
sm100_flash_bprop_f8 kernel0 launches. The accompanying Triton sources
identify second_opt.vos.attention_3d as the provider for this run.
The two providers use different delayed dS rules. Preserve native rotation,
seeding, scale floor, unpadded forward and the entire prep backward.

Backward padding is opt-in (enable_padding=True). In task-28572, 32
replays in 40 calls raised the median from 1062.00 to 1235.85 ms/step.
Only backward can extend K,V with zeros. Given the real forward LSE and O,
the extra dQ terms multiply zero and the extra dK,dV rows are discarded.
The one observable exception is cuDNN uid 40 (amax before dS quantization).
Check the padded result against a bound and replay the original call if
ambiguous. This costs one scalar synchronization per attention backward.
Stream capture takes the original path. On the first accepted batch per
device/layout, verify the actual cuDNN plans against one another. Require
exact dS amax, dK and dV. Allow only sparse BF16 dQ rounding within the
G11 cuDNN replay limits. A failed check disables padding for that layout
until uninstall.

Hyena trades 1040 MiB per live 2x2048x16x64x64 activation for eliminating
the redundant X transform in dK. Spectra are autograd saves, never cached
by pointer. The shifted dY transform and W10 reduction order are unchanged.
"""
from __future__ import annotations

import contextlib
import functools
import importlib
import math
import threading
from typing import Any

import torch
from torch import Tensor
import triton
import triton.language as tl

_A3D = "second_opt.vos.attention_3d"
_HYENA = "second_opt.vos.hyena_nd"
_G29 = "gb300_speedup_lab.walnut_h4k4_lab.g29_400m_sub900_hyena_conv_attn_sm103"
_FP8 = torch.float8_e4m3fn
_BF = torch.bfloat16
_Q = (2, 16, 65544, 128)
_Q_NUMEL = math.prod(_Q)
_KV = (2, 16, 19464, 128)


def _sm103(t):
    return t.is_cuda and torch.cuda.get_device_capability(t.device) == (10, 3)


@contextlib.contextmanager
def _no_amp():
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
        yield


@triton.jit
def _g30_kv_kernel(K, V, KP, VP, INNER: tl.constexpr, WIDTH: tl.constexpr):
    # Copy bytes, including signed zero and NaN payloads. A row here is
    # one head in BHLD and one batch in physical BLHD.
    j = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    i = tl.program_id(1)
    k = tl.load(K + i * INNER + j, j < INNER, 0)
    v = tl.load(V + i * INNER + j, j < INNER, 0)
    tl.store(KP + i * WIDTH + j, k, j < WIDTH)
    tl.store(VP + i * WIDTH + j, v, j < WIDTH)


@triton.jit
def _g30_bound_kernel(O, DO, Stats, Scales, Part, sm,
                      H: tl.constexpr, L: tl.constexpr, BLHD: tl.constexpr):
    # One warp per eight contiguous physical rows. Only LSE is always BHLD.
    i = tl.program_id(0) * 8 + tl.arange(0, 8)
    if BLHD:
        z = (i // (L * H)) * (L * H) + i % H * L + (i // H) % L
    else:
        z = i
    lse = tl.load(Stats + z)
    j = i[:, None] * 128 + tl.arange(0, 128)[None, :]
    prod = tl.load(O + j).to(tl.float32) * tl.load(DO + j).to(tl.float32)
    mag = tl.sum(tl.abs(prod), 1)
    dot = tl.abs(tl.sum(prod, 1))
    s = tl.load(Scales)
    # Bound the error of both 128-term FP32 reductions even under
    # cancellation (2*gamma_128 < 1.6e-5). Leave margin for exp2 and
    # scaling. Fail closed on extreme inputs, including a bad LSE.
    bound = (dot + mag * 0.0009765625) * s * tl.abs(sm) * tl.exp(-lse) * 1.01
    ok = (lse >= 1.) & (lse <= 80.) & (mag < 1.e25) & (bound < 1.e30)
    peak = tl.max(tl.where(ok, bound, float("inf")), 0)
    tl.store(Part + tl.program_id(0), tl.where((s > 0.) & (s < 1.e10), peak, float("inf")))


@triton.jit
def _g30_max_kernel(Part, Out, N: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    tl.store(Out + tl.program_id(0), tl.max(tl.load(Part + i, i < N, 0.), 0))


@triton.jit
def _g30_decide_kernel(Part, Peak, Accept, N: tl.constexpr):
    i = tl.arange(0, 512)
    bound = tl.max(tl.load(Part + i, i < N, 0.), 0)
    peak = tl.load(Peak)
    tl.store(Accept, (peak > tl.maximum(bound, 1.e-30)) & (peak < float("inf")))


def _physical(t, blhd):
    return t.transpose(1, 2) if blhd else t


def _pad_pair(k, v):
    blhd = not k.is_contiguous()
    b, h, n, d = k.shape
    padded = triton.cdiv(n, 128) * 128
    shape = (b, padded, h, d) if blhd else (b, h, padded, d)
    kp, vp = k.new_empty(shape), v.new_empty(shape)
    src = [_physical(t, blhd).view(torch.uint8) for t in (k, v)]
    dst = [t.view(torch.uint8) for t in (kp, vp)]
    if _sm103(k):
        outer = b if blhd else b * h
        inner, width = k.numel() // outer, kp.numel() // outer
        _g30_kv_kernel[(triton.cdiv(width, 2048), outer)](*src, *dst, inner, width, num_warps=4)
    else:
        for x, y in zip(src, dst):
            _physical(y, blhd)[:, :, :n].copy_(_physical(x, blhd))
            _physical(y, blhd)[:, :, n:].zero_()
    return _physical(kp, blhd), _physical(vp, blhd)


def _pad_bound(o, do, stats, scales, sm):
    b, h, l, d = o.shape
    if _sm103(o):
        partial = stats.new_empty(b * h * l // 8)
        _g30_bound_kernel[(partial.numel(),)](
            o, do, stats, scales, partial, float(sm), h, l, not o.is_contiguous(), num_warps=1)
        blocks = stats.new_empty(triton.cdiv(partial.numel(), 1024))
        _g30_max_kernel[(blocks.numel(),)](partial, blocks, partial.numel(), num_warps=4)
        return blocks
    prod = o.float() * do.float()
    mag = prod.abs().sum(-1)
    z = stats.squeeze(-1)
    s = scales[0]
    bound = (prod.sum(-1).abs() + mag / 1024) * s * abs(sm) * (-z).exp() * 1.01
    ok = (z >= 1) & (z <= 80) & (mag < 1.e25) & (s > 0) & (s < 1.e10) & (bound < 1.e30)
    return torch.where(ok, bound, torch.inf).amax()


def _valid_storage(t):
    if t.data_ptr() == 0:
        return False
    if t.numel() == 0:
        return True
    end = t.storage_offset() + 1 + sum(
        (s - 1) * abs(st) for s, st in zip(t.shape, t.stride()) if s > 1)
    return end * t.element_size() <= t.untyped_storage().nbytes()


def _valid_raw_tensor(t):
    return not t._is_zerotensor() and not t.is_neg() and not t.is_conj() and _valid_storage(t)


def _eligible(q, k, v, o, do, stats, qs, bs, sm, dtype):
    if (q.shape != _Q or k.shape != _KV or v.shape != k.shape or o.shape != q.shape
            or do.shape != q.shape or stats.shape != (*q.shape[:3], 1)
            or qs.shape != (4,) or bs.shape != (3,) or dtype != _BF or o.dtype != _BF
            or not 0 < abs(sm) <= 1 or not _sm103(q)):
        return False
    blhd = not q.is_contiguous()
    return (all(t.dtype == _FP8 for t in (q, k, v, do))
            and all(t.dtype == torch.float32 and t.is_contiguous() for t in (stats, qs, bs))
            and all(_physical(t, blhd).is_contiguous() for t in (q, k, v, o, do))
            and all(t.device == q.device and _valid_raw_tensor(t) and t.data_ptr() % 16 == 0
                    for t in (q, k, v, o, do, stats, qs, bs)))


def _dq_parity(dq, ref):
    """Bound FP32 atomic accumulation noise using test_g11_sdpa_bprop_sm103."""
    if dq.shape != ref.shape or dq.dtype != ref.dtype:
        return dict(dq_ok=False)
    if torch.equal(dq, ref):
        return dict(dq_ok=bool(torch.isfinite(ref).all()), dq_changed=0)
    if dq.dtype != _BF:
        return dict(dq_ok=False)

    # A full FP32 copy is 1 GiB. Reduce in sequence chunks and transfer
    # only the scalar summaries, once on the first call for this layout.
    parts = []
    for x, y in zip(dq.split(4096, dim=2), ref.split(4096, dim=2)):
        y = y.float()
        diff = x.float() - y
        parts.append(torch.stack((torch.linalg.vector_norm(diff), torch.linalg.vector_norm(y),
                                  diff.abs().amax(), y.abs().amax(), diff.count_nonzero())))
    norms, refs, errors, peaks, counts = torch.stack(parts).T.tolist()
    scale = math.hypot(*refs)
    error = math.hypot(*norms)
    if not (math.isfinite(error) and math.isfinite(scale) and scale > 0):
        return dict(dq_ok=False, dq_changed=int(sum(counts)))
    rel = error / scale
    # Two BF16 ulps at the reference peak, plus independent bounds on
    # total error and sparsity so a systematic one-ulp shift cannot pass.
    ulp = 2.0 ** (math.frexp(max(peaks))[1] - 8)
    changed = int(sum(counts))
    ok = rel < 5e-5 and max(errors) <= 2 * ulp and changed <= ref.numel() // 1000
    return dict(dq_ok=ok, dq_changed=changed, dq_rel_l2=rel, dq_max_abs=max(errors))


def _padded_backward(original, args, slot, state):
    q, k, v, o, do, stats, qs, bs, sm, dtype = args
    key = (q.device, q.stride(), k.stride())
    ptr = 0 if slot is None else slot.data_ptr()
    check = state.checked.get(key)
    if check is not None and not check["passed"]:
        return original(*args, ds_amax_ptr=ptr)
    kp, vp = _pad_pair(k, v)
    bound = _pad_bound(o, do, stats, bs, sm)
    # Do not expose a speculative amax to the next microbatch. The native
    # ABI takes an integer address, but only accept a known live ring slot.
    peak = stats.new_empty(())
    dq, dk, dv = original(q, kp, vp, o, do, stats, qs, bs, sm, dtype, ds_amax_ptr=peak.data_ptr())
    if peak.is_cuda:
        accept = peak.new_empty((), dtype=torch.int32)
        _g30_decide_kernel[(1,)](bound, peak, accept, bound.numel(), num_warps=4)
    else:
        accept = (peak > bound.clamp_min(1.e-30)) & peak.isfinite()
    if not accept.item():
        state.counts["replayed"] += 1
        return original(*args, ds_amax_ptr=ptr)
    result = dq, dk[:, :, :k.shape[2]], dv[:, :, :k.shape[2]]
    if check is None:
        ref_peak = stats.new_empty(())
        ref = original(*args, ds_amax_ptr=ref_peak.data_ptr())
        check = dict(device=str(q.device), layout="BHLD" if q.is_contiguous() else "BLHD",
                     amax_equal=torch.equal(peak, ref_peak),
                     dk_equal=torch.equal(result[1], ref[1]), dv_equal=torch.equal(result[2], ref[2]),
                     **_dq_parity(dq, ref[0]))
        check["passed"] = check["amax_equal"] and check["dk_equal"] and check["dv_equal"] and check["dq_ok"]
        state.checked[key] = check
        if not check["passed"]:
            if slot is not None:
                slot.copy_(ref_peak)
            state.counts["parity_failures"] += 1
            return ref
    if slot is not None:
        slot.copy_(peak)
    state.counts["padded"] += 1
    return result


def _attention(provider, original, state):
    @functools.wraps(original)
    def run(q_fp8, k_fp8, v_fp8, o_c, do_fp8, stats, qkv_scales, bwd_scales, sm_scale,
            out_dtype, ds_amax_ptr=0):
        args = (q_fp8, k_fp8, v_fp8, o_c, do_fp8, stats, qkv_scales, bwd_scales, sm_scale, out_dtype)
        if state.active and _eligible(*args):
            with torch.cuda.device(q_fp8.device), _no_amp():
                if not torch.cuda.is_current_stream_capturing():
                    slot = None
                    if ds_amax_ptr:
                        slot = next((r.view(torch.float32)[5] for r in tuple(provider._S15_DS_RINGS.values())
                                     if r.device == q_fp8.device and r.dtype == torch.int32
                                     and r.shape == (6,) and r.is_contiguous() and _valid_raw_tensor(r)
                                     and r.data_ptr() + 20 == ds_amax_ptr), None)
                    if not ds_amax_ptr or slot is not None:
                        return _padded_backward(original, args, slot, state)
        return original(*args, ds_amax_ptr=ds_amax_ptr)
    return run


@triton.jit
def _g30_do_kernel(X, Ring, Out, Part, hr, TILES: tl.constexpr):
    # 268468224 values = 2048 * 131088. Keep the maximum in registers
    # across iterations, reducing once per CTA instead of once per tile.
    pid = tl.program_id(0)
    raw = tl.load(Ring + 22)
    a = tl.maximum(tl.where((raw > 0) & (raw < 0x7f800000),
                            tl.minimum(raw.to(tl.float32, bitcast=True) * hr, 3.e38), 0.5), 1.e-12)
    inv = 448. / a
    mx = tl.zeros((2048,), tl.float32)
    for tile in tl.range(pid, TILES, tl.num_programs(0), num_stages=1):
        i = tile * 2048 + tl.arange(0, 2048)
        x = tl.load(X + i).to(tl.float32)
        mx = tl.maximum(mx, tl.where(tl.abs(x) <= 3.4e38, tl.abs(x), 0.))
        tl.store(Out + i, tl.clamp(x * inv, -448., 448.).to(tl.float8e4nv))
    tl.store(Part + pid, tl.max(mx, 0).to(tl.int32, bitcast=True))


@triton.jit
def _g30_finish_kernel(Ring, Scales, Bwd, DS, Part, hr, coef, mult):
    raw = tl.load(Ring + 22)
    a = tl.maximum(tl.where((raw > 0) & (raw < 0x7f800000),
                            tl.minimum(raw.to(tl.float32, bitcast=True) * hr, 3.e38), 0.5), 1.e-12)
    est = tl.clamp(a * tl.load(Scales + 3) * coef, 1.e-20, 1.e20)
    obs = tl.load(DS + 4)
    floor = tl.where((obs > 0) & (obs < 0x7f800000),
                     tl.minimum(obs.to(tl.float32, bitcast=True) * mult, 3.e38), 0.)
    est = tl.clamp(tl.maximum(est, floor), 1.e-20, 1.e20)
    tl.store(Bwd, a * (1. / 448.))
    tl.store(Bwd + 1, 448. / est)
    tl.store(Bwd + 2, est * (1. / 448.))
    peak = tl.max(tl.load(Part + tl.arange(0, 1024)), 0)
    tl.store(Ring + 23, tl.maximum(tl.load(Ring + 23), peak))


def _quant(provider, original, state):
    @functools.wraps(original)
    def launch(jit_fn, cache_key, grid, runtime_args, constexpr_kwargs, device):
        if (state.active and jit_fn is provider._s15_fp8_do_delayed_quant_kernel
                and len(runtime_args) == 10 and constexpr_kwargs.get("UPDATE_NEXT")
                and constexpr_kwargs.get("HAS_DS_HIST") and runtime_args[5] == _Q_NUMEL):
            x, ring, qs, out, bs, n, hr, coef, ds, mult = runtime_args
            if (x.dtype == _BF and out.dtype == _FP8 and x.numel() == out.numel() == n
                    and ring.dtype == ds.dtype == torch.int32 and ring.numel() >= 24 and ds.numel() == 6
                    and qs.dtype == bs.dtype == torch.float32 and qs.numel() == 4 and bs.numel() == 3
                    and _sm103(x) and all(t.is_contiguous() and t.device == x.device
                                          and _valid_raw_tensor(t) and t.data_ptr() % 16 == 0
                                          for t in (x, ring, qs, out, bs, ds))):
                with torch.cuda.device(x.device), _no_amp():
                    part = ring.new_empty(1024)
                    _g30_do_kernel[(1024,)](x, ring, out, part, hr, TILES=n // 2048, num_warps=4)
                    _g30_finish_kernel[(1,)](ring, qs, bs, ds, part, hr, coef, mult, num_warps=4)
                    state.counts["quantized"] += 1
                    return
        return original(jit_fn, cache_key, grid, runtime_args, constexpr_kwargs, device)
    return launch


@triton.jit
def _g30_rfft_pack_kernel(X, Wr, Wi, Re, Im, k0, C: tl.constexpr, GT: tl.constexpr, P: tl.constexpr):
    # Keep G29's 32-plane tile for m16n8k8 TF32 MMA. The full BCTHW
    # activation fits in 28 bits, so spatial indices can stay int32.
    kh = tl.program_id(1)
    p = tl.program_id(0) * 32 + tl.arange(0, 32)
    plane = (p // GT) * (C * 16) + (k0 + kh // 64) * GT + p % GT
    src = plane * 4096 + (kh % 64) * 64
    dst = ((kh // 64) * (65 * 64) + kh % 64) * P + p
    w = tl.arange(0, 64)
    x = tl.load(X + src[:, None] + w[None, :]).to(tl.float32)
    lut = w[:, None] * 128 + w[None, :]
    out = dst[None, :] + w[:, None] * (64 * P)
    re = tl.dot(x, tl.load(Wr + lut), input_precision="tf32")
    tl.store(Re + out, tl.trans(re))
    im = tl.dot(x, tl.load(Wi + lut), input_precision="tf32")
    tl.store(Im + out, tl.trans(im))

    # Keep both Nyquist coefficients (including shifted dY's small
    # imaginary part) in one TF32 dot with the same 64-term K order.
    last = w * 128 + 64
    pair = tl.join(tl.load(Wr + last), tl.load(Wi + last))
    real, imag = tl.split(tl.dot(x, pair, input_precision="tf32"))
    tl.store(Re + dst + 64 * 64 * P, real)
    tl.store(Im + dst + 64 * 64 * P, imag)


# Match W10 sizePerThread=1. Vectorizing these loads changes tl.sum association.
@triton.jit(do_not_specialize_on_alignment=["X", "DY"])
def _g30_ds_kernel(X, DY, Part):
    # W10 splits each channel into four consecutive 32768-element
    # intervals. Each lies wholly within a batch, so no div64 in the loop.
    c = tl.program_id(0)
    p = tl.program_id(1)
    first = ((p // 2) * 2048 + c) * 65536 + (p % 2) * 32768
    acc = tl.zeros((1024,), tl.float32)
    for j in tl.range(32, num_stages=2):
        i = first + j * 1024 + tl.arange(0, 1024)
        acc += tl.load(X + i).to(tl.float32) * tl.load(DY + i).to(tl.float32)
    tl.store(Part + 4 * c + p, tl.sum(acc, 0))


_X = (2, 2048, 16, 64, 64)
_FILTER = (1, 256, 127, 127)
_SPEC = (256, 65, 64, 256)


def _fft(x, k, sc, *, dy=None, saved=None):
    """Save X spectra for backward and pack shifted dY with the same TF32 dots."""
    w = importlib.import_module(_HYENA)
    g = importlib.import_module(_G29)
    backward = dy is not None
    src = dy.to(_BF).contiguous() if backward else x.contiguous()
    out = torch.empty_like(src)
    sc = sc.contiguous()
    tab = w._w10_get_1d_dft_tables(64, 127, 128, 63, x.device)
    kr, ki = w._w10_launch_rfft1d_k(k.contiguous(), 128, tab, "tf32")
    block = 32
    tmp = (block, *_SPEC[1:])
    yr, yi = src.new_empty(tmp), src.new_empty(tmp)
    if backward:
        xr, xi = saved
        gr, gi = src.new_empty(tmp), src.new_empty(tmp)
        tr, ti = (k.new_empty((block, 65, 64, 64), dtype=torch.float32) for _ in range(2))
        dkr, dki = (k.new_empty((256, 127, 65), dtype=torch.float32) for _ in range(2))
    else:
        xr, xi = src.new_empty(_SPEC), src.new_empty(_SPEC)
    wr, iw = ("Wrg", "IWr0") if backward else ("Wr", "IWr")
    config = dict(num_warps=4, num_stages=1)
    for start in range(0, 256, block):
        r, i = xr[start:start+block], xi[start:start+block]
        a, b = (gr, gi) if backward else (r, i)
        _g30_rfft_pack_kernel[(8, block * 64)](
            src, tab[wr + "_re"], tab[wr + "_im"], a, b, start, C=2048, GT=128, P=256, **config)
        if backward:
            w._w10_toeplitz_dk_gemm_kernel[(block * 65,)](
                a, b, r, i, tr, ti, 256, H=64, H_PAD=64, BLOCK_P=64, PREC="tf32", **config)
            w._w10_toeplitz_diag_reduce_kernel[(4, block * 65)](
                tr, ti, dkr, dki, start, H=64, KH=127, CROP_H=63, H_PAD=64, FW_HALF=65,
                BLOCK_M=32, num_warps=4)
        w._w10_toeplitz_bmm_complex_kernel[(4, block * 65)](
            kr, ki, a, b, yr, yi, 256, start, H=64, KH=127, CROP_H=63, H_PAD=64, FW_HALF=65,
            BLOCK_P=64, CONJ_T=backward, PREC="tf32", **config)
        g._g29_irfft_unpack_kernel[(8, block * 64)](
            yr, yi, src, sc, tab[iw + "_re"], tab[iw + "_im"], out, start, C=2048, GT=128, P=256, **config)
    if not backward:
        return out, xr, xi
    _state.counts["spectra_reused"] += 1
    dk = k.new_empty(_FILTER)
    w._w10_irfft1d_dk_kernel[(4, 2, 256)](
        dkr, dki, tab["KIWr_re"], tab["KIWr_im"], dk, KH=127, KW=127, KW_BLK=64, KW_CHUNKS=2,
        FW_HALF=65, N_FW_CHUNKS=2, BLOCK_KH=32, PREC="tf32", **config)
    part = sc.new_empty((2048, 4), dtype=torch.float32)
    _g30_ds_kernel[(2048, 4)](x.contiguous(), src, part, num_warps=4)
    return out, dk, part.sum(1).to(sc.dtype)


def _geometry(x, k, sc, ch, cw):
    return (x.shape == _X and k.shape == _FILTER and sc.shape == (2048,)
            and ch == cw == 63 and x.dtype == _BF and k.dtype == sc.dtype == torch.float32
            and x.device == k.device == sc.device and x.is_cuda)


def _fft_input(t):
    # Cloning a lazy view reads its backing storage. Check the extent first.
    zero = t._is_zerotensor()
    if not zero and not _valid_storage(t):
        raise ValueError("Invalid Hyena tensor storage")
    if zero or t.is_neg() or t.is_conj():
        return t.clone(memory_format=torch.contiguous_format)
    return t


def _hyena_fallback(x, k, sc, ch, cw):
    y = torch.ops.second_opt.hyena640_fftconv2d_fwd(x, k, sc, ch, cw)
    return y, x.new_empty(0), x.new_empty(0)


@torch.library.custom_op("g30_400m::hyena", mutates_args=())
def _hyena(x: Tensor, k: Tensor, sc: Tensor, ch: int, cw: int) -> tuple[Tensor, Tensor, Tensor]:
    with _no_amp():
        if _geometry(x, k, sc, ch, cw) and _sm103(x):
            x, k, sc = map(_fft_input, (x, k, sc))
            with torch.cuda.device(x.device):
                return _fft(x, k, sc)
        return _hyena_fallback(x, k, sc, ch, cw)


@_hyena.register_fake
def _hyena_fake(x, k, sc, ch, cw):
    if _geometry(x, k, sc, ch, cw) and _sm103(x):
        return x.new_empty(x.shape), x.new_empty(_SPEC), x.new_empty(_SPEC)
    with _no_amp():
        return _hyena_fallback(x, k, sc, ch, cw)


def _use_saved_spectra(x, k, sc, dy, xr, xi, ch, cw):
    if not (_geometry(x, k, sc, ch, cw) and _sm103(x) and xr.numel()):
        return False
    if (dy.shape != x.shape or dy.device != x.device or
            any(t.shape != _SPEC or t.device != x.device or t.dtype != _BF
                or not t.is_contiguous() for t in (xr, xi))):
        raise ValueError("Invalid Hyena gradient or spectrum")
    return True


@torch.library.custom_op("g30_400m::hyena_bwd", mutates_args=())
def _hyena_bwd(x: Tensor, k: Tensor, sc: Tensor, dy: Tensor, xr: Tensor, xi: Tensor,
               ch: int, cw: int) -> tuple[Tensor, Tensor, Tensor]:
    with _no_amp():
        if _use_saved_spectra(x, k, sc, dy, xr, xi, ch, cw):
            x, k, sc, dy, xr, xi = map(_fft_input, (x, k, sc, dy, xr, xi))
            with torch.cuda.device(x.device):
                return _fft(x, k, sc, dy=dy, saved=(xr, xi))
        # The provider multiplies by lazy conj(K) and conj(X) views. AOT can
        # exclude Conjugate on the first backward, so restore it for this call.
        with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.Conjugate, False):
            return torch.ops.second_opt.hyena640_fftconv2d_bwd(x, k, sc, dy, ch, cw)


@_hyena_bwd.register_fake
def _hyena_bwd_fake(x, k, sc, dy, xr, xi, ch, cw):
    if _use_saved_spectra(x, k, sc, dy, xr, xi, ch, cw):
        return x.new_empty(x.shape), k.new_empty(k.shape), sc.new_empty(sc.shape)
    with _no_amp():
        return torch.ops.second_opt.hyena640_fftconv2d_bwd(x, k, sc, dy, ch, cw)


def _setup(ctx, inputs, output):
    x, k, sc, ctx.ch, ctx.cw = inputs
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, k, sc, *output[1:])


def _backward(ctx, dy, *_):
    if dy is None:
        return (None,) * 5
    x, k, sc, xr, xi = ctx.saved_tensors
    grads = _hyena_bwd(x, k, sc, dy, xr, xi, ctx.ch, ctx.cw)
    return (*(g if need else None for g, need in zip(grads, ctx.needs_input_grad)), None, None)


_hyena.register_autograd(_backward, setup_context=_setup)
_AMP = torch.library.Library("g30_400m", "IMPL")


def _forward_amp(x, *rest):
    # W10 autocasts the activation only. Filter and shortcut stay FP32.
    if x.dtype in (torch.float32, torch.float16, torch.bfloat16):
        x = x.to(torch.get_autocast_dtype(x.device.type))
    with _no_amp():
        return _hyena(x, *rest)


def _backward_amp(*args):
    with _no_amp():
        return _hyena_bwd(*args)


for _key in ("AutocastCPU", "AutocastCUDA"):
    _AMP.impl("hyena", _forward_amp, _key)
    _AMP.impl("hyena_bwd", _backward_amp, _key)


def _hyena_entry(provider, original, state):
    if not isinstance(original, torch.library.CustomOpDef) or original._qualname != "second_opt::hyena640_fftconv2d_fwd":
        raise RuntimeError("Unexpected Hyena forward operator")

    def run(x, k, shortcut, crop_h, crop_w):
        if (state.active and torch.is_grad_enabled() and k.requires_grad
                and x.shape == _X and k.shape == _FILTER and crop_h == crop_w == 63):
            return _hyena(x, k, shortcut, crop_h, crop_w)[0]
        return original(x, k, shortcut, crop_h, crop_w)
    return run


_LOCK = threading.RLock()


class _Installation:
    def __init__(self, enable_padding=False):
        self.active = False
        self.enable_padding = enable_padding
        self.checked = {}
        self.counts = dict(padded=0, replayed=0, quantized=0, spectra_reused=0, parity_failures=0)
        self.slots = []

    def patch(self, module, name, factory):
        old = getattr(module, name)
        if not callable(old):
            raise RuntimeError(f"Unexpected provider at {module.__name__}.{name}")
        new = factory(module, old, self)
        setattr(module, name, new)
        self.slots.append((module, name, old, new))

    def restore(self):
        self.active = False
        while self.slots:
            module, name, old, new = self.slots.pop()
            if getattr(module, name, None) is new:
                setattr(module, name, old)


_state = _Installation()
_handles = []


def g30_status() -> dict[str, Any]:
    with _LOCK:
        return dict(installed=_state.active, refs=len(_handles),
                    patched=tuple(name for m, name, _, new in _state.slots if getattr(m, name, None) is new),
                    parity_checks=tuple(check.copy() for check in _state.checked.values()),
                    **_state.counts)


class G30Handle:
    def uninstall(self):
        return uninstall_g30_400m_sub1000(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.uninstall()


def install_g30_400m_sub1000(model: torch.nn.Module | None = None, *, optimizer=None,
                              enable_padding: bool = False) -> G30Handle:
    """Acquire a process-wide lease. Nested leases must agree on experimental padding."""
    global _state
    if model is not None and not isinstance(model, torch.nn.Module):
        raise TypeError("model must be an nn.Module or None")
    with _LOCK:
        if _handles:
            if enable_padding != _state.enable_padding:
                raise RuntimeError("G30 already installed with a different enable_padding setting")
            if len(g30_status()["patched"]) != len(_state.slots):
                raise RuntimeError("G30 provider changed while installed")
        else:
            a = importlib.import_module(_A3D)
            w = importlib.import_module(_HYENA)
            new = _Installation(enable_padding)
            try:
                if enable_padding:
                    new.patch(a, "_s15_cudnn_fp8_exec_bwd", _attention)
                new.patch(a, "_s15_fast_triton_launch", _quant)
                new.patch(w, "_hyena640_fftconv2d_fwd_op", _hyena_entry)
            except BaseException:
                new.restore()
                raise
            new.active = True
            _state = new
        handle = G30Handle()
        _handles.append(handle)
        handle.report = g30_status()
        return handle


def uninstall_g30_400m_sub1000(handle: G30Handle | None = None) -> dict[str, Any]:
    """Release a specific lease or the most recent one. Repeated release is harmless."""
    with _LOCK:
        if handle is None and _handles:
            handle = _handles[-1]
        if handle in _handles:
            _handles.remove(handle)
            if not _handles:
                _state.restore()
        return g30_status()


def _check_bench_paths(after, counts):
    if after["parity_failures"] or not counts["quantized"] or not counts["spectra_reused"]:
        raise RuntimeError("G30 fast paths inactive. Check the provider versions and guard counters.")


def _bench(enable, warmup, iters):
    """Run one arm per fresh process with Flagship v3 on PYTHONPATH."""
    import json
    import os
    import statistics
    import time

    if not (os.getenv("CUDA_VISIBLE_DEVICES") == "1" and torch.cuda.is_available()
            and torch.cuda.get_device_capability(0) == (10, 3)):
        raise SystemExit("The benchmark requires GPU1 (CUDA_VISIBLE_DEVICES=1) on sm_103")
    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile, patch_channels_last_1x1
    from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import patch_fa3d_fused_fp8_sdpa
    from gb300_speedup_lab.fp8_trunk.gluon_mxfp8_s15c_sm103 import patch_trunk_wave13_mxfp8_sm103
    from gb300_speedup_lab.walnut_h4k4_lab import stack_435353a_on_h4k4 as stack
    from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as ALF
    from gb300_speedup_lab.walnut_h4k4_lab.g25_1024_anchorcv_mfbank_sm103 import install_g25b2
    from gb300_speedup_lab.walnut_h4k4_lab.g25_1024_decoder_stem_fusions_sm103 import install_g25b1
    from gb300_speedup_lab.walnut_h4k4_lab.g26_1024_fp8sdpa_bwd_pad128_sm103 import install_g26a
    from gb300_speedup_lab.walnut_h4k4_lab.g26_1024_hyena_prefft_bwd_sm103 import install_g26b
    from gb300_speedup_lab.walnut_h4k4_lab.g26_1024_gmoe_dau_swiglu_router_sm103 import install_g26c
    from gb300_speedup_lab.walnut_h4k4_lab.g27_1024_mxfp8_dualquant_dswiglu_sm103 import install_g27a
    from gb300_speedup_lab.walnut_h4k4_lab.g27_1024_conv_okls_sm103 import install_g27c
    from gb300_speedup_lab.walnut_h4k4_lab.g28_flagship_v3_compat_fast_teacher_sm103 import install_g28a_flagship_v3_compat
    from gb300_speedup_lab.walnut_h4k4_lab.g28c_flagship_v3_orthogonal_sm103 import install_g28c1

    from gb300_speedup_lab.walnut_h4k4_lab import g29_400m_sub900_hyena_conv_attn_sm103 as g29
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.vos import fp8_linear as fp8
    from second_opt.vos import attention_3d as a3d

    if 65544 not in a3d.STATIC_FP8_SDPA_TRAIN_LS or not hasattr(a3d.FlashAttention3D, "_can_use_s15"):
        raise RuntimeError("Use walnut_fv3_src first on PYTHONPATH")
    dev = torch.device("cuda", 0)
    torch.manual_seed(7001)
    frames = [torch.randn(2, 16, 3, 1024, 1024, device=dev, dtype=torch.bfloat16) for _ in range(2)]
    prompts = [(torch.rand(2, 1, 1024, 1024, device=dev) > 0.6).bfloat16() for _ in range(2)]
    masks = [(torch.rand(2, 16, 1, 1024, 1024, device=dev) > 0.65).float() for _ in range(2)]
    torch.manual_seed(1234)
    model = stack.build_walnut_h4k4_model(stack.WalnutH4K4Config(img_size=1024, t_len=16), device=dev,
        extra_kwargs=dict(use_fp8_sdpa=True, use_ptr_dist_bank=True, ptr_dist_k_fg=4, ptr_dist_k_neg=4,
                          scale_norm_dustbin=True, s4_occ_scale_norm=True, use_s4_occ_iou_head=True,
                          use_v_rmsnorm=True, vis_pre_head=True, vis_pre_into_mfbank=True, mfbank_causal_best=True,
                          mfbank_inward_logit_scale=True, gmoe_per_group_norm=True, gmoe_router_logit_scale=1.15,
                          gmoe_router_logit_softcap=3.5, gmoe_stabilize_v2=True, gmoe_yg_softcap_c=12.,
                          mem_corrupt_prob=0., mem_corrupt_noise_std=1., mem_corrupt_fp_blob_prob=0.25)).train()
    cfg = fp8.FP8Config(recipe="mxfp8", min_dim=256, grad_dtype="e4m3fn", fp8_eval=False)
    fp8.convert_vos_trunk_to_fp8(model, cfg)
    stack._convert_gmoe_shared_to_mxfp8(model, cfg)
    if hasattr(model, "enable_channels_last_conv"):
        model.enable_channels_last_conv()
    patch_channels_last_1x1(model)
    rng = torch.Generator().manual_seed(1311)
    experts, other = [], []
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ("s4_occ_iou_head.fc2.weight" in name or "vis_pre_head" in name) and not p.abs().max().item():
                p.copy_(torch.randn(p.shape, generator=rng).to(p) * 0.03)
            if p.requires_grad:
                if p.ndim == 3 and ("experts.w1" in name or "experts.w2" in name):
                    p._gmoe_packed_3d = True
                    experts.append(p)
                else:
                    other.append(p)
        for name, buf in model.named_buffers():
            if name.endswith("route_bias"):
                buf.copy_(torch.randn(buf.shape, generator=rng).to(buf) * 0.08)
    groups = [{"params": p, "name": n, "cautious": True, "cautious_wd": True}
              for p, n in ((other, "matrix_and_aux"), (experts, "aux_experts"))]
    opt = CautiousAdamW(
        groups, lr=1e-4, weight_decay=0.05, cautious=True, cautious_wd=True, use_cudagraph=True)
    patch_fa3d_fused_fp8_sdpa(model)
    patch_trunk_wave13_mxfp8_sm103(model)
    with contextlib.ExitStack() as cleanup:
        for install in (install_g25b1, install_g25b2, install_g26a, install_g26b, install_g26c, install_g27a):
            cleanup.callback(install(model).uninstall)
        cleanup.callback(install_g27c(model=model, optimizer=opt, enable_okls_opt_overhaul=False).uninstall)
        cleanup.callback(install_g28a_flagship_v3_compat(model=model, optimizer=opt).uninstall)
        c1 = install_g28c1(model, optimizer=opt)
        cleanup.callback(c1.uninstall)
        if not c1.report["installed"]:
            raise RuntimeError(c1.report)
        cleanup.enter_context(g29.install_g29_400m_sub900(model, optimizer=opt))
        if enable:
            cleanup.enter_context(install_g30_400m_sub1000(model, optimizer=opt))
        # G28A replaces this builder with the Flagship v3 implementation at install time.
        criterion = ALF.build_walnut_h4k4_gen20d_criterion(dev)
        apply_regional_compile(model, criterion=criterion, mode="default", dynamic=False, fullgraph=True)

        def step():
            opt.zero_grad(set_to_none=True)
            for frame, prompt, mask in zip(frames, prompts, masks):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o = model(frame, prompt, return_aux=True)
                    loss, _ = criterion(o["mask_logits"], mask, occ_logits=o.get("occ_logits"),
                                        aux_mask_logits=o.get("aux_mask_logits"),
                                        pass1_mask_logits_s4=o.get("pass1_mask_logits_s4"), return_metrics=False)
                    loss = loss.float() / 2
                loss.backward()
            opt.step()
            return loss.detach()

        for _ in range(warmup):
            step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = g30_status()
        times = []
        for _ in range(iters):
            start = time.perf_counter()
            last = step()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
        after = g30_status()
        counts = {k: after[k] - before[k] for k in _state.counts}
        median = statistics.median(times)
        print(json.dumps(dict(arm="g29_g30" if enable else "g29", config="FV3 400M 1024:16 mbs=2 ga=2",
                              step_ms=times, step_ms_median=median, sub1000=median < 1000,
                              last_micro_loss=float(last), peak_alloc_GiB=torch.cuda.max_memory_allocated() / 2**30,
                              g28c1=c1.report, g29=g29.g29_status(), g30=after, measured_calls=counts)))
        if enable:
            _check_bench_paths(after, counts)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Time a fresh GPU1 FV3 training process with walnut_fv3_src on PYTHONPATH")
    arms = parser.add_mutually_exclusive_group(required=True)
    arms.add_argument("--bench", action="store_true", help="G27 + G28-A1 + G28-C1 v3 + G29 + G30")
    arms.add_argument("--bench-g29", action="store_true", help="Same training run through G29 only")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args()
    if args.iters < 1 or args.warmup < 0:
        parser.error("Require positive iters and nonnegative warmup")
    _bench(args.bench, args.warmup, args.iters)


if __name__ == "__main__":
    main()
