"""Wave G29, Flagship v3 400M (GB300).

Install after G28-C1 and before compile/DDP. As with C1 the launch hooks are
process-wide. Keep the handle alive through backward and uninstall in reverse
order. Targets the loaded stack, including its optional lazy depthwise
provider. No model, optimizer, ring, state_dict or parameter changes.

The profiled 64x64 convolution uses W10, including for the kernel gradient.
Keep its TF32 dots, shifted dY tables, BF16 spectral rounding and Toeplitz
reductions. The paired FP16 FFT pilots have a different dK. Likewise, keep
cuDNN's logical sequence lengths and G26's padding guards unchanged.

For causal attention with unequal lengths, supply a causal attn_mask
covering the projected [L_q, L_kv] geometry. Both native and stacked
providers otherwise disable causality for rectangular attention.
"""
from __future__ import annotations

import contextlib
import functools
import sys
import threading
from typing import Any

import torch
from torch import Tensor
import triton
import triton.language as tl

AUDITED_CC = (10, 3)
_HYENA = "second_opt.vos.hyena_nd"
_DW = "second_opt.vos.fused_gn_gelu"
_S15 = "gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa"
_G25 = "gb300_speedup_lab.walnut_h4k4_lab.g25_1024_decoder_stem_fusions_sm103"
_G26 = "gb300_speedup_lab.walnut_h4k4_lab.g26_1024_fp8sdpa_bwd_pad128_sm103"
_G28 = "gb300_speedup_lab.walnut_h4k4_lab.g28_flagship_v3_compat_fast_teacher_sm103"
_FA3D = "second_opt.vos.attention_3d"


def _sm103(x: Tensor) -> bool:
    return x.is_cuda and torch.cuda.get_device_capability(x.device) == AUDITED_CC


@contextlib.contextmanager
def _no_amp():
    with torch.amp.autocast("cuda", enabled=False), torch.amp.autocast("cpu", enabled=False):
        yield


# P flattens batch, channel within group and time. Each contiguous group
# occupies GT planes in BCTHW. The same map applies to X, dY, Y and dX.
@triton.jit
def _plane_offsets(k0, C: tl.constexpr, GT: tl.constexpr, P: tl.constexpr):
    kh = tl.program_id(1)
    p = tl.program_id(0) * 32 + tl.arange(0, 32)
    plane = (p // GT) * (C * 16) + (k0 + kh // 64) * GT + p % GT
    spatial = plane.to(tl.int64) * 4096 + (kh % 64) * 64
    spec = ((kh // 64) * (65 * 64) + kh % 64) * P + p
    return spatial, spec, (plane // 16) % C


@triton.jit
def _g29_rfft_pack_kernel(X, Wr, Wi, Re, Im, k0, C: tl.constexpr, GT: tl.constexpr, P: tl.constexpr):
    # One load of [32,64] serves all 65 bins. Keep the last bin on MMA
    # (including its small imaginary coefficient for the shifted transform).
    src, dst, _ = _plane_offsets(k0, C, GT, P)
    w = tl.arange(0, 64)
    x = tl.load(X + src[:, None] + w[None, :]).to(tl.float32)
    for tail in tl.static_range(2):
        f = tail * 64 + tl.arange(0, 64 if tail == 0 else 16)
        lut = w[:, None] * 128 + f[None, :]
        out = dst[None, :] + f[:, None] * (64 * P)
        re = tl.dot(x, tl.load(Wr + lut), input_precision="tf32")
        im = tl.dot(x, tl.load(Wi + lut), input_precision="tf32")
        tl.store(Re + out, tl.trans(re), mask=f[:, None] < 65)
        tl.store(Im + out, tl.trans(im), mask=f[:, None] < 65)


@triton.jit
def _g29_irfft_unpack_kernel(Re, Im, X, S, Wr, Wi, Y, k0, C: tl.constexpr, GT: tl.constexpr, P: tl.constexpr):
    dst, src, channel = _plane_offsets(k0, C, GT, P)
    w = tl.arange(0, 64)
    acc = tl.zeros((32, 64), tl.float32)
    # Only the Nyquist row contributes to chunk two. Keep the two
    # subtractions separate, exactly as in the W10 complex product.
    for tail in tl.static_range(2):
        f = tail * 64 + tl.arange(0, 64 if tail == 0 else 16)
        lut = f[:, None] * 64 + w[None, :]
        idx = src[None, :] + f[:, None] * (64 * P)
        re = tl.load(Re + idx, mask=f[:, None] < 65, other=0.).to(tl.float32)
        im = tl.load(Im + idx, mask=f[:, None] < 65, other=0.).to(tl.float32)
        acc += (tl.dot(tl.trans(re), tl.load(Wr + lut), input_precision="tf32")
                - tl.dot(tl.trans(im), tl.load(Wi + lut), input_precision="tf32"))
    off = dst[:, None] + w[None, :]
    x = tl.load(X + off).to(tl.float32)
    sc = tl.load(S + channel).to(tl.float32)
    tl.store(Y + off, acc + sc[:, None] * x)


def _hyena_launch(provider, original):
    @functools.wraps(original)
    def launch(kernel, spec_tag, cache_key, grid, args, kwargs, device, *, allow_fast):
        pack = spec_tag == "rfft1d_pack"
        if ((pack or spec_tag == "irfft1d_unpack")
                and kernel is getattr(provider, "_w10_rfft1d_pack_kernel" if pack
                                      else "_w10_irfft1d_unpack_shortcut_kernel", None)
                and len(args) == (11 if pack else 13)
                and kwargs.get("H") == kwargs.get("W") == kwargs.get("W_PAD") == 64
                and kwargs.get("FW_HALF") == 65 and kwargs.get("PREC") == "tf32"
                and not kwargs.get("FILM_BATCHED") and kwargs.get("BLOCK_P") == 32
                and (not pack or kwargs.get("FW_CHUNK_PAD") == 128)
                and args[0].dtype == torch.bfloat16 and _sm103(args[0])):
            b, c, ck, t, k0, p = args[-6:]
            if (b > 0 and t == 16 and c == 2048 and ck > 0 and c % ck == 0 and
                    p == b * (c // ck) * t and p % 32 == 0 and grid[0] == p // 32
                    and grid[1] * 65 * p < 2**31):
                # Do not put the new grid or shortened ABI in W10's raw launch cache.
                fn = _g29_rfft_pack_kernel if pack else _g29_irfft_unpack_kernel
                with torch.cuda.device(device), _no_amp():
                    return fn[grid[:2]](*args[:-6], k0, C=c, GT=p // b, P=p, num_warps=4, num_stages=1)
        return original(kernel, spec_tag, cache_key, grid, args, kwargs, device, allow_fast=allow_fast)
    return launch


@triton.jit
def _g29_gelu_recompute_kernel(Da, Z, A, N, MODE: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * 1024 + tl.arange(0, 1024)
    da = tl.load(Da + i, i < N, 0.).to(tl.float32)
    z = tl.load(Z + i, i < N, 0.).to(tl.float32)
    if MODE == 1:
        e = tl.exp2((-0.5 * 1.4426950408889634) * (z * z))
        t = 1. / (1. + 0.3275911 * (tl.abs(z) * 0.7071067811865476))
        poly = ((((1.061405429*t - 1.453152027)*t + 1.421413741)*t - 0.284496736)*t + 0.254829592)*t
        pe = 0.5 * poly * e
        cdf = tl.where(z >= 0., 1. - pe, pe)
        a = z * cdf
        gp = cdf + z * (0.3989422804014327 * e)
    else:
        k = 0.7978845608028654
        z2 = z * z
        u = k * (z + 0.044715 * z * z2)
        e = tl.exp2(-2. * 1.4426950408889634 * tl.abs(u))
        th = tl.where(u >= 0., (1. - e) / (1. + e), (e - 1.) / (1. + e))
        a = 0.5 * z * (1. + th)
        gp = 0.5 * (1. + th) + 0.5 * z * (1. - th * th) * k * (1. + 3. * 0.044715 * z2)
    tl.store(A + i, a, i < N)
    # Da is a fresh GEMM result owned by this backward.
    tl.store(Da + i, da * gp, i < N)


@torch.library.custom_op("g29_400m::cnx_wide_bwd", mutates_args=())
def _cnx_bwd(dy: Tensor, h: Tensor, z2: Tensor, w1: Tensor, w2: Tensor, gelu_mode: int,
             need_dh: bool, need_dw1: bool, need_dw2: bool) -> tuple[Tensor, Tensor, Tensor]:
    with _no_amp():
        if not (need_dw2 and (need_dh or need_dw1) and z2.numel() and _sm103(h)
                and all(t.dtype == torch.bfloat16 for t in (h, dy, w1, w2, z2))):
            return torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_bwd(
                dy, h, z2, w1, w2, gelu_mode, need_dh, need_dw1, need_dw2)
        g = sys.modules[_G25]
        gm = g._validate_gelu_mode(gelu_mode)
        n, c, height, width, mid = g._validate_cnx_pw_inputs(h, w1, w2, dy=dy, z2=z2)
        cl = g._is_cl_4d(h)
        with torch.cuda.device(h.device):
            dy2 = g._nhwc_2d(g._mat_triton(dy))
            z = g._mat_triton(z2).contiguous()
            da = torch.mm(dy2, g._mat_triton(w2).reshape(c, mid).contiguous())
            a = torch.empty_like(z)
            _g29_gelu_recompute_kernel[(triton.cdiv(z.numel(), 1024),)](
                da, z, a, z.numel(), MODE=gm, num_warps=4, maxnreg=128)
            dw2 = g._match_1x1_weight_grad(torch.mm(dy2.t(), a), w2)
            del a
            dh, dw1 = h.new_empty(0), w1.new_empty(0)
            if need_dh:
                dh2 = torch.mm(da, g._mat_triton(w1).reshape(mid, c).contiguous())
                dh = g._2d_to_4d(dh2, n, c, height, width, cl)
            if need_dw1:
                dw1 = g._match_1x1_weight_grad(torch.mm(da.t(), g._nhwc_2d(g._mat_triton(h))), w1)
            return dh, dw1, dw2


@_cnx_bwd.register_fake
def _cnx_fake(*args):
    # Reuse G25's exact fake layout, including singleton weight strides.
    return torch.ops.g25_sm103.cnx_wide_pw_mlp_resid_bwd(*args)


@triton.jit
def _g29_asymkv_kernel(X, Res, Weight, Sum, Rstd, Q, KV,
                       L, Cut, Lkv, H, W, C: tl.constexpr, EPS: tl.constexpr, HAS_RES: tl.constexpr):
    # One CTA per output token. Prefix + first frame are dense. Each
    # remaining CTA owns all four input rows, so Q never needs rereading.
    b = tl.program_id(1)
    i = tl.program_id(0)
    pooled = i >= Cut
    p = tl.maximum(i - Cut, 0)
    y = (p // (W // 2)) % (H // 2)
    x = p % (W // 2)
    frame = p // ((H // 2) * (W // 2))
    start = tl.where(pooled, Cut + (frame * H + 2*y) * W + 2*x, i)
    col = tl.arange(0, C)
    w = tl.load(Weight + col).to(tl.float32)
    acc = tl.zeros((C,), dtype=tl.float32)
    count = tl.where(pooled, 4, 1)
    for j in tl.range(0, count, num_stages=1):
        row = b * L + start + (j // 2) * W + j % 2
        off = row * C + col
        v = tl.load(X + off).to(tl.float32)
        if HAS_RES:
            s = (v + tl.load(Res + off).to(tl.float32)).to(tl.bfloat16)
            tl.store(Sum + off, s)
            v = s.to(tl.float32)
            rstd = tl.rsqrt(tl.sum(v * v, axis=0) * (1.0 / float(C)) + EPS)
        else:
            rstd = tl.math.rsqrt(tl.sum(v * v, axis=0) / float(C) + EPS)
        tl.store(Rstd + row, rstd)
        q = (v * rstd * w).to(tl.bfloat16)
        tl.store(Q + off, q)
        acc += q.to(tl.float32)
    tl.store(KV + (b * Lkv + i) * C + col, tl.where(pooled, acc * 0.25, acc))


@torch.library.custom_op("g29_400m::asymkv_qkv", mutates_args=())
def _asymkv_qkv(
    x_2d: Tensor, res_2d: Tensor, norm_w: Tensor, wq: Tensor, wk: Tensor, wv: Tensor,
    B: int, L_q: int, n_prefix: int, T: int, H: int, W: int, stride: int, eps: float,
    has_res: bool, lin_code: int = 0,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    g = sys.modules[_G26]
    with _no_amp():
        if not (_sm103(x_2d) and x_2d.dtype == torch.bfloat16 and lin_code in (0, 1)
                and (not has_res or res_2d.dtype == x_2d.dtype)
                and norm_w.dtype == torch.float32 and x_2d.ndim == 2 and x_2d.shape[1] == 2048
                and all(w.dtype in (torch.float32, torch.bfloat16) for w in (wq, wk, wv))
                and 0 < B <= 65535 and T > 1 and stride == 2 and H % 2 == W % 2 == 0
                and x_2d.numel() <= g._MAX_TRITON_ELEMS):
            return torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd(
                x_2d, res_2d, norm_w, wq, wk, wv, B, L_q, n_prefix, T, H, W, stride, eps, has_res, lin_code)
        lkv, cut, _, _ = g._validate_asymkv_geom(B, L_q, n_prefix, T, H, W, stride)
        if x_2d.shape[0] != B * L_q:
            raise ValueError("Inconsistent batch and sequence length")
        g._validate_norm1_asymkv_fwd_tensors(x_2d, res_2d, norm_w, wq, wk, wv, B * L_q, 2048, has_res)
        x = g._contig_mat(x_2d)
        res = g._contig_mat(res_2d) if has_res else x
        xs = torch.empty_like(x) if has_res else x.new_empty(0)
        rs = x.new_empty(B * L_q, dtype=torch.float32)
        hq = torch.empty_like(x)
        hkv = x.new_empty((B * lkv, 2048))
        with torch.cuda.device(x.device):
            _g29_asymkv_kernel[(lkv, B)](
                x, res, g._contig_mat(norm_w), xs if has_res else hq, rs, hq, hkv,
                L_q, cut, lkv, H, W, C=2048, EPS=eps, HAS_RES=has_res, num_warps=4, maxnreg=128)
            q = torch.nn.functional.linear(hq, g._contig_mat(wq, x.dtype))
            k = torch.nn.functional.linear(hkv, g._contig_mat(wk, x.dtype))
            v = torch.nn.functional.linear(hkv, g._contig_mat(wv, x.dtype))
        return xs, rs, hq, hkv, q, k, v


@_asymkv_qkv.register_fake
def _asymkv_fake(*args):
    return torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd(*args)


def _setup_asymkv(ctx, inputs, output):
    sys.modules[_G26]._bf16_norm1_asymkv_setup_ctx(ctx, inputs, output)


def _backward_asymkv(ctx, *grads):
    return sys.modules[_G26]._bf16_norm1_asymkv_bwd_bridge(ctx, *grads)


_asymkv_qkv.register_autograd(_backward_asymkv, setup_context=_setup_asymkv)
_AMP = torch.library.Library("g29_400m", "IMPL")


def _cnx_autocast(*args):
    with _no_amp():
        return _cnx_bwd(*args)


def _asymkv_autocast(device, *args):
    code = args[15] if len(args) > 15 else 0
    code = code or sys.modules[_G26]._CODE_FROM_DT.get(torch.get_autocast_dtype(device), 0)
    with _no_amp():
        return _asymkv_qkv(*args[:15], code)


for _key, _device in (("AutocastCPU", "cpu"), ("AutocastCUDA", "cuda")):
    _AMP.impl("cnx_wide_bwd", _cnx_autocast, _key)
    _AMP.impl("asymkv_qkv", functools.partial(_asymkv_autocast, _device), _key)


@triton.jit
def _g29_do_quant_kernel(DO, Ring, DS, Part, Scales, Out, Bwd, N, hr, coef, hr_ds, low, high,
                         UPDATE_NEXT: tl.constexpr, HAS_DS: tl.constexpr):
    # Preserve S15 delayed scaling and its finite-only amax policy. Reduce
    # once per persistent CTA. The side-table can be absent during warmup.
    pid = tl.program_id(0)
    raw = tl.load(Ring + 22)
    a = tl.maximum(tl.where((raw > 0) & (raw < 0x7f800000),
                            tl.minimum(raw.to(tl.float32, bitcast=True) * hr, 3.e38), 0.5), 1.e-12)
    if pid == 0:
        factor = coef
        if HAS_DS:
            obs = tl.load(DS + 4)
            val = tl.minimum(obs.to(tl.float32, bitcast=True) * hr_ds, 3.e38)
            factor = tl.where((obs > 0) & (obs < 0x7f800000), tl.minimum(tl.maximum(val, low), high), coef)
        est = tl.clamp(a * tl.load(Scales + 3) * factor, 1.e-20, 1.e20)
        tl.store(Bwd, a * (1. / 448.))
        tl.store(Bwd + 1, 448. / est)
        tl.store(Bwd + 2, est * (1. / 448.))
    inv = 448. / a
    mx = tl.zeros((2048,), tl.float32)
    for block in tl.range(pid, tl.cdiv(N, 2048), tl.num_programs(0), num_stages=2):
        idx = block * 2048 + tl.arange(0, 2048)
        x = tl.load(DO + idx, mask=idx < N, other=0.).to(tl.float32)
        if UPDATE_NEXT:
            mx = tl.maximum(mx, tl.where(tl.abs(x) <= 3.4e38, tl.abs(x), 0.))
        tl.store(Out + idx, tl.clamp(x * inv, -448., 448.).to(tl.float8e4nv), mask=idx < N)
    if UPDATE_NEXT:
        tl.store(Part + pid, tl.max(mx, axis=0).to(tl.int32, bitcast=True))


@triton.jit
def _g29_do_amax_kernel(Part, Next, Count):
    # One CTA on the same stream merges the nonnegative FP32 bit patterns
    # with any observations already accumulated in the live dO slot.
    i = tl.arange(0, 1024)
    peak = tl.max(tl.load(Part + i, i < Count, 0), axis=0)
    tl.store(Next + 23, tl.maximum(tl.load(Next + 23), peak))


def _attention_launch(provider, original):
    @functools.wraps(original)
    def launch(jit_fn, cache_key, grid, runtime_args, constexpr_kwargs, device):
        if (jit_fn is getattr(provider, "_s15_fp8_do_delayed_quant_ds_ptr_kernel", None)
                and len(runtime_args) == 13 and runtime_args[0].dtype == torch.bfloat16
                and 0 < runtime_args[7] <= 2**31 - 2048 and _sm103(runtime_args[0])):
            with torch.cuda.device(device), _no_amp():
                count = min(1024, triton.cdiv(runtime_args[7], 2048))
                update = constexpr_kwargs["UPDATE_NEXT"]
                next_ring = runtime_args[3]
                part = next_ring.new_empty((count,)) if update else next_ring
                _g29_do_quant_kernel[(count,)](
                    *runtime_args[:3], part, *runtime_args[4:], UPDATE_NEXT=update,
                    HAS_DS=constexpr_kwargs["HAS_DS"], num_warps=4)
                if update:
                    _g29_do_amax_kernel[(1,)](part, next_ring, count, num_warps=4)
                return
        return original(jit_fn, cache_key, grid, runtime_args, constexpr_kwargs, device)
    return launch


def _require_causal_mask(module, lq, lkv, kwargs):
    # A triangular mask in pooled token indices has the wrong time axis.
    # The caller knows the prefix, pooling and any extra top-k positions.
    causal = kwargs.get("is_causal")
    if lq != lkv and (module.is_causal if causal is None else causal):
        mask = kwargs.get("attn_mask")
        if mask is None or mask.shape[-2:] != (lq, lkv):
            raise ValueError(
                "Asymmetric is_causal=True requires an explicit causal attn_mask "
                f"with trailing shape ({lq}, {lkv})"
            )


def _guard_qkv(original, *, bound=False):
    @functools.wraps(original)
    def guarded(self, *args, **kwargs):
        # G26/G28 bind several methods on the same descriptor class. S15's
        # generic QKV entry is its only bound method taking keyword-only L.
        if "L" in kwargs and (not bound or not hasattr(self, "_slot_key")
                              or self._slot_key[1] == "_forward_from_qkv"):
            k = args[1] if len(args) > 1 else kwargs.get("k_flat", kwargs.get("k_in", kwargs.get("k")))
            _require_causal_mask(self.__self__ if bound else self, kwargs["L"], k.shape[1], kwargs)
        return original(self, *args, **kwargs)
    return guarded


def _guard_external_kv(original):
    @functools.wraps(original)
    def guarded(self, x, **kwargs):
        # External K/V bypasses _forward_from_qkv entirely.
        external = kwargs.get("external_kv")
        if external is not None and x.ndim in (3, 5):
            lq = x.shape[1] if x.ndim == 3 else x.shape[1] * x.shape[2] * x.shape[3]
            _require_causal_mask(self, lq, external[0].shape[1], kwargs)
        return original(self, x, **kwargs)
    return guarded


@triton.jit
def _g29_dw_wgrad_kernel(G, X, Part, H: tl.constexpr, W: tl.constexpr,
                         C: tl.constexpr, BW: tl.constexpr):
    # Keep the original four row partitions, output-centred width lanes
    # and nine independent f32 accumulators. An input-centred stencil
    # moves edge contributions between partials and changes rounded dW.
    tile = tl.program_id(0)
    split = tl.program_id(1)
    n = tl.program_id(2).to(tl.int64)
    c = tl.arange(0, C)
    w = tile * BW + tl.arange(0, BW)
    col = w[:, None] * C + c[None, :]
    base = n * (H * W * C)
    start = split * (H // 4)
    end = start + H // 4
    a0 = tl.zeros((BW, C), tl.float32)
    a1 = tl.zeros((BW, C), tl.float32)
    a2 = tl.zeros((BW, C), tl.float32)
    a3 = tl.zeros((BW, C), tl.float32)
    a4 = tl.zeros((BW, C), tl.float32)
    a5 = tl.zeros((BW, C), tl.float32)
    a6 = tl.zeros((BW, C), tl.float32)
    a7 = tl.zeros((BW, C), tl.float32)
    a8 = tl.zeros((BW, C), tl.float32)
    prev = tl.zeros((BW, C), tl.float32)
    older = tl.zeros((BW, C), tl.float32)
    for step in tl.range(0, H // 4 + 2, num_stages=2):
        r = start + step
        off = base + r * (W * C) + col
        row = tl.full((BW, 1), r, tl.int32)
        grad = tl.load(G + off, mask=row < end, other=0.).to(tl.float32)
        mid = X + off - (W * C)
        valid = (row > 0) & (row <= H)
        left = tl.load(mid - C, mask=valid & (w[:, None] > 0), other=0.).to(tl.float32)
        center = tl.load(mid, mask=valid, other=0.).to(tl.float32)
        right = tl.load(mid + C, mask=valid & (w[:, None] < W-1), other=0.).to(tl.float32)
        a0 += grad * left
        a1 += grad * center
        a2 += grad * right
        a3 += prev * left
        a4 += prev * center
        a5 += prev * right
        a6 += older * left
        a7 += older * center
        a8 += older * right
        older, prev = prev, grad
    idx = (((n * 4 + split) * (W // BW) + tile) * C + c) * 9
    acc = (a0, a1, a2, a3, a4, a5, a6, a7, a8)
    for tap in tl.static_range(9):
        tl.store(Part + idx + tap, tl.sum(acc[tap], axis=0))


class _DepthwiseLaunch:
    def __init__(self, original):
        self.original = original

    def __getitem__(self, grid):
        def launch(grad, x, part, h, w, c, **kw):
            bw = 8 if c <= 64 else 4
            if ((h, w, c) in ((1024, 1024, 32), (512, 512, 64), (256, 256, 128))
                    and grid == (w // bw, 4, grad.shape[0]) and kw.get("BLOCK_C") == c
                    and kw.get("BLOCK_W") == bw and kw.get("SPLIT_H") == 4
                    and kw.get("N_W_TILES") == w // bw and kw.get("num_warps") == 4
                    and grad.dtype == x.dtype == torch.bfloat16 and _sm103(grad)):
                with torch.cuda.device(x.device), _no_amp():
                    return _g29_dw_wgrad_kernel[grid](
                        grad, x, part, H=h, W=w, C=c, BW=bw, num_warps=4, num_stages=1)
            return self.original[grid](grad, x, part, h, w, c, **kw)
        return launch


_LOCK = threading.RLock()
_slots: list[tuple[Any, str, Any, Any]] = []
_refs = 0


def _targets():
    # Check projected lengths before any installed fast path can discard
    # causality. Instance-bound providers can bypass the base class entirely.
    fa = getattr(sys.modules.get(_FA3D), "FlashAttention3D", None)
    if fa is not None:
        yield fa, "forward", fa.forward, _guard_external_kv(fa.forward)
        yield fa, "_forward_from_qkv", fa._forward_from_qkv, _guard_qkv(fa._forward_from_qkv)
    for name, cls in ((_S15, "_S15Bound"), (_G26, "_G26Bound"), (_G28, "_G28Bound")):
        wrapper = getattr(sys.modules.get(name), cls, None)
        if wrapper is not None:
            yield wrapper, "__call__", wrapper.__call__, _guard_qkv(wrapper.__call__, bound=True)

    # Dispatch below the existing autograd/custom-op boundaries, except
    # for the two registered replacements with the same operator ABI.
    for name, attr, factory in (
        (_HYENA, "_w10_fast_triton_launch", _hyena_launch),
        (_DW, "_nhwc_dw3x3_bwd_ddw_kernel", lambda mod, old: _DepthwiseLaunch(old)),
        (_S15, "_s15_fast_triton_launch", _attention_launch),
        (_G25, "_cnx_wide_bwd_op", lambda mod, old: _cnx_bwd),
        (_G26, "_g26_bf16_norm1_asymkv_qkv_fwd", lambda mod, old: _asymkv_qkv),
    ):
        provider = sys.modules.get(name)
        if name == _DW and provider is None:
            # FV3 resolves the optional convolution provider lazily on first forward.
            models = sys.modules.get("second_opt.vos.models")
            resolver = getattr(models, "_get_fused_gn", None)
            if resolver is not None:
                provider = resolver()
        original = getattr(provider, attr, None)
        if original is None:
            continue
        if name in (_G25, _G26):
            expected = ("g25_sm103::cnx_wide_pw_mlp_resid_bwd" if name == _G25
                        else "g26_sm103::bf16_norm1_asymkv_qkv_fwd")
            if not isinstance(original, torch.library.CustomOpDef) or original._qualname != expected:
                raise RuntimeError(f"Unexpected operator at {name}.{attr}")
        yield provider, attr, original, factory(provider, original)


def _restore():
    while _slots:
        provider, attr, original, installed = _slots.pop()
        if getattr(provider, attr, None) is installed:
            setattr(provider, attr, original)


def g29_status() -> dict[str, Any]:
    with _LOCK:
        return {"refs": _refs, "patched": tuple(attr for mod, attr, _, installed in _slots
                                                if getattr(mod, attr, None) is installed)}


class G29Handle:
    def __init__(self):
        self.report = g29_status()
        self._closed = False

    def uninstall(self):
        global _refs
        with _LOCK:
            if not self._closed:
                self._closed = True
                _refs -= 1
                if not _refs:
                    _restore()
            return g29_status()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.uninstall()


def install_g29_400m_sub900(model: torch.nn.Module | None = None, *, optimizer=None) -> G29Handle:
    """Stack over the loaded FV3 providers. Inspect handle.report for the active hooks."""
    global _refs
    if model is not None and not isinstance(model, torch.nn.Module):
        raise TypeError("model must be an nn.Module or None")
    with _LOCK:
        if _refs:
            if len(g29_status()["patched"]) != len(_slots):
                raise RuntimeError("G29 provider changed while installed")
        else:
            try:
                for mod, attr, old, new in _targets():
                    setattr(mod, attr, new)
                    _slots.append((mod, attr, old, new))
            except BaseException:
                _restore()
                raise
        _refs += 1
        return G29Handle()


install_g29 = install_g29_400m_sub900
