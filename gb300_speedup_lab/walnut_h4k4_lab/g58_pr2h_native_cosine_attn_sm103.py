"""G58-PR2H-Native-CosineAttn-SM103 v2.

Acquire install_pr2h_native_cosine_attn(model, allow_live_repo=True) before
regional compile and DDP. Keep the handle until backward completes. PR-2H
calls its cross-attend-bank operation _safe_sink_cross_attention. The
installation owns only that instance method, including under a master stack.
install_pr2h_g51 delegates to G57's bank-enabled T16 production stack so
the native PR-2H branches remain available after the G58 lease closes.

Run --cpu with CUDA hidden, then --bench --warmup 6 --iters 6 under the single
outer guarded GPU1 lock. --verify checks the published results offline.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import MethodType

_WAVE = "G58-PR2H-Native-CosineAttn-SM103"
_VERSION = "v2"
_COMMIT = "444dc2b1e6fb213b14a73fd4139e9c562efaa4da"
_MODULE = Path(__file__).resolve()
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_REPO = _MODULE.parents[2]
_ROOT = Path("/home/catid/gb300_runs/alf_128m")
_SRC = _ROOT / "cache/walnut_pr2h_src/src"
_WORK = _ROOT / "cache/tmp_g58"
_OUTPUT = _ROOT / "walnut_h4k4_runs/g58_pr2h_native_cosine_attn_gb300_bench.json"
_HARNESS = _ROOT / "cache/tmp_g31_tbank1/profile_pr2b.py"
_ARM = "a1b_pos_bank"
_SPEC = _SRC.parent / "results_vos/specs/pr2g_screen4k_v302_a1b_pos_bank.json"

if __name__ == "__main__":
    _WORK.mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", TRITON_DEFAULT_FP_FUSION="1")
    for key, sub in dict(TMPDIR="", TEMP="", TMP="", TRITON_HOME="", TRITON_CACHE_DIR="triton",
                         XDG_CACHE_HOME="cache", CUDA_CACHE_PATH="cuda", CCACHE_DIR="ccache",
                         TORCH_EXTENSIONS_DIR="extensions", TORCHINDUCTOR_CACHE_DIR="inductor").items():
        os.environ[key] = str(_WORK / sub)
    sys.path[:0] = [str(_SRC), str(_REPO)]

import torch
import triton
import triton.language as tl
from torch import Tensor, nn
from triton.language.extra.cuda import libdevice


@triton.jit
def _normalize(x):
    # NaN/Inf elements and overflowed sums both invalidate the whole row.
    # Select before division. Never multiply a nonfinite input by a zero mask.
    square = tl.sum(x * x, 1)
    good = (square > 1.0e-12) & (square < float("inf"))
    radius = tl.sqrt_rn(tl.where(good, square, 1.0))
    unit = tl.div_rn(tl.where(good[:, None], x, 0.), radius[:, None])
    return unit, tl.where(good, radius, 0.)


@triton.jit
def _unit_grad(g, unit, radius):
    ok = radius > 0.
    tangent = g - unit * tl.sum(unit * g, 1)[:, None]
    return tl.div_rn(tl.where(ok[:, None], tangent, 0.), tl.where(ok, radius, 1.)[:, None])


@triton.jit
def _read_bank(Q, K, V, Log, Valid, H, L, M, D, BQ: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
    # Use projection order [B, tokens, H, D] throughout, including the output.
    b = tl.program_id(1) // H
    h = tl.program_id(1) % H
    i = tl.program_id(0) * BQ + tl.arange(0, BQ)
    j = tl.arange(0, BM)
    d = tl.arange(0, BD)
    live = tl.load(Valid + b * M + j, j < M, False).to(tl.int1)
    any_real = tl.max(live.to(tl.int32), 0) != 0
    iq = ((b * L + i) * H + h)[:, None] * D + d[None, :]
    ik = ((b * M + j) * H + h)[:, None] * D + d[None, :]
    inside = (i[:, None] < L) & (d[None, :] < D)
    select = live[:, None] & (d[None, :] < D)
    q, rq = _normalize(tl.load(Q + iq, inside, 0.).to(tl.float32))
    k, rk = _normalize(tl.load(K + ik, select, 0.).to(tl.float32))
    v = tl.load(V + ik, select, 0.).to(tl.float32)
    raw = tl.load(Log + h).to(tl.float32)
    scale = libdevice.exp(tl.where(raw < -2., -2., tl.where(raw > 4., 4., raw)))
    cos = tl.dot(q, tl.trans(k), input_precision="ieee")
    logits = tl.where(live[None, :], cos * scale, -1.e4)
    # The valid sink has score zero and contributes only to the denominator.
    peak = tl.maximum(tl.max(logits, 1), 0.)
    e = libdevice.exp(logits - peak[:, None])
    p = tl.div_rn(e, (tl.sum(e, 1) + libdevice.exp(-peak))[:, None])
    return iq, inside, q, rq, k, rk, v, raw, scale, cos, p, any_real


@triton.jit
def _native_fwd(Q, K, V, Log, Valid, Y, H, L, M, D, BQ: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
    addr, ok, _, _, _, _, v, _, _, _, p, any_real = _read_bank(
        Q, K, V, Log, Valid, H, L, M, D, BQ, BM, BD)
    y = tl.dot(p, v, input_precision="ieee")
    tl.store(Y + addr, tl.where(any_real, y, 0.), ok)


@triton.jit
def _native_bwd(Q, K, V, Log, Valid, DY, DQ, DK, DV, DS, H, L, M, D,
                BQ: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
    addr, ok, q, rq, k, rk, v, raw, scale, cos, p, any_real = _read_bank(
        Q, K, V, Log, Valid, H, L, M, D, BQ, BM, BD)
    dy = tl.load(DY + addr, ok & any_real, 0.).to(tl.float32)
    dp = tl.dot(dy, tl.trans(v), input_precision="ieee")
    ds = p * (dp - tl.sum(p * dp, 1)[:, None])
    dc = ds * scale
    dq = tl.dot(dc, k, input_precision="ieee")
    tl.store(DQ + addr, _unit_grad(dq, q, rq), ok)
    # One exclusive FP32 slice per query tile, reduced before narrowing.
    t = tl.program_id(1) * tl.num_programs(0) + tl.program_id(0)
    j = tl.arange(0, BM)
    d = tl.arange(0, BD)
    dst = (t * M + j[:, None]) * D + d[None, :]
    mask = (j[:, None] < M) & (d[None, :] < D)
    dk = tl.dot(tl.trans(dc), q, input_precision="ieee")
    tl.store(DK + dst, _unit_grad(dk, k, rk), mask)
    tl.store(DV + dst, tl.dot(tl.trans(p), dy, input_precision="ieee"), mask)
    dscale = tl.sum(tl.sum(ds * cos, 1), 0)
    # torch 2.15 clamp has strict endpoint derivatives.
    tl.store(DS + t, tl.where((raw > -2.) & (raw < 4.), dscale * scale, 0.))


def _layout(q, k, v, log_scale, valid):
    b, length, h, d = q.shape
    m = k.size(1)
    if (min(b, length, h, d) <= 0 or k.shape != (b, m, h, d) or v.shape != k.shape
            or valid.shape != (b, m) or valid.dtype != torch.bool or log_scale.shape != (h,)
            or q.dtype not in (torch.bfloat16, torch.float32) or k.dtype != q.dtype or v.dtype != q.dtype
            or log_scale.dtype != torch.float32 or any(x.device != q.device for x in (k, v, log_scale, valid))):
        raise ValueError("expected Q [B,L,H,D], K/V [B,M,H,D], FP32 log_scale [H], bool valid [B,M]")
    return b, length, h, m, d


def _tile(m, d):
    bm, bd = (max(16, triton.next_power_of_2(x)) for x in (m, d))
    warps = 4 if max(bm, bd) <= 32 else 8
    # With two 64-wide axes, an unaligned head (e.g. D=63) makes
    # ptxas scalarize the loads. Limit live query rows on this path.
    bq = (8 if d % 16 else 16) if bm == bd == 64 else 32
    return (bq, bm, bd), warps


def _config(*args):
    b, length, h, m, d = _layout(*args)
    if m < 1 or max(m, d) > 64 or b*h > 65535:
        raise ValueError("unsupported fused bank dimensions")
    tile, warps = _tile(m, d)
    n = triton.cdiv(length, tile[0])
    if b*h*d*max(length, n*m) >= 2**31:
        raise ValueError("bank offsets exceed signed int32")
    return (n, b*h), (h, length, m, d, *tile), warps


def _reference(q, k, v, log_scale, valid):
    def unit(x):
        x = x.float().transpose(1, 2)
        x = torch.where(x.isfinite().all(-1, keepdim=True), x, 0.)
        ss = (x * x).sum(-1, keepdim=True)
        ok = ss.isfinite() & (ss > 1.e-12)
        r = torch.where(ok, ss, 1.).sqrt()
        return torch.where(ok, x / r, 0.), torch.where(ok, r, 0.)

    qn, rq = unit(q)
    kn, rk = unit(k)
    live = valid[:, None, :, None]
    values = torch.where(live, v.float().transpose(1, 2), 0.)
    scale = log_scale.clamp(-2., 4.).exp()[None, :, None, None]
    cos = qn @ kn.transpose(-2, -1)
    z = (cos * scale).masked_fill(~valid[:, None, None, :], -1.e4)
    p = nn.functional.pad(z, (0, 1)).softmax(-1)[..., :-1]
    return qn, rq, kn, rk, values, scale, cos, p


def _eager(q, k, v, log_scale, valid):
    with torch.autocast(q.device.type, enabled=False):
        _, _, _, _, values, _, _, p = _reference(q, k, v, log_scale, valid)
        y = (p @ values).transpose(1, 2)
        return torch.where(valid.any(1)[:, None, None, None], y, 0.).contiguous()


def _cpu_vjp(q, k, v, log_scale, valid, dy):
    def project(g, u, r):
        tangent = g - u * (g * u).sum(-1, keepdim=True)
        return torch.where(r > 0., tangent / torch.where(r > 0., r, 1.), 0.)

    with torch.autocast("cpu", enabled=False):
        a, ra, b, rb, values, scale, cos, p = _reference(q, k, v, log_scale, valid)
        grad = torch.where(valid.any(1)[:, None, None, None], dy.transpose(1, 2), 0.)
        dp = grad @ values.transpose(-1, -2)
        ds = p * (dp - (dp * p).sum(-1, keepdim=True))
        dc = ds * scale
        dq = project(dc @ b, a, ra)
        dk = project(dc.transpose(-1, -2) @ a, b, rb)
        dv = p.transpose(-1, -2) @ grad
        dl = (ds * cos).sum((0, 2, 3)) * scale.flatten()
        return (*(x.transpose(1, 2).to(q.dtype).contiguous() for x in (dq, dk, dv)),
                torch.where((log_scale > -2.) & (log_scale < 4.), dl, 0.))


@torch.library.custom_op("g58_pr2h::native_cosine", mutates_args=())
def _cosine(q: Tensor, k: Tensor, v: Tensor, log_scale: Tensor, valid: Tensor) -> Tensor:
    args = q, k, v, log_scale, valid
    if not q.is_cuda:
        _layout(*args)
        return _eager(*args)
    grid, dims, warps = _config(*args)
    y = q.new_empty(q.shape, dtype=torch.float32)
    with torch.cuda.device(q.device):
        _native_fwd[grid](*(x.contiguous() for x in args), y, *dims, num_warps=warps)
    return y


@_cosine.register_fake
def _fake(q, k, v, log_scale, valid):
    _layout(q, k, v, log_scale, valid)
    return q.new_empty(q.shape, dtype=torch.float32)


@torch.library.custom_op("g58_pr2h::native_cosine_backward", mutates_args=())
def _backward(q: Tensor, k: Tensor, v: Tensor, log_scale: Tensor, valid: Tensor,
              dy: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    args = q, k, v, log_scale, valid
    if dy.dtype != torch.float32 or dy.device != q.device or dy.shape != q.shape:
        raise ValueError("expected FP32 dy with Q shape and device")
    if not q.is_cuda:
        _layout(*args)
        return _cpu_vjp(*args, dy)
    grid, dims, warps = _config(*args)
    h, _, m, d = dims[:4]
    dq = q.new_empty(q.shape)
    dk = log_scale.new_empty(q.size(0), h, grid[0], m, d)
    dv = torch.empty_like(dk)
    dl = log_scale.new_empty(q.size(0), h, grid[0])
    with torch.cuda.device(q.device):
        _native_bwd[grid](*(x.contiguous() for x in args), dy.contiguous(), dq, dk, dv, dl,
                          *dims, num_warps=warps)
    return (dq, *(x.sum(2).transpose(1, 2).to(q.dtype).contiguous() for x in (dk, dv)), dl.sum((0, 2)))


@_backward.register_fake
def _fake_backward(q, k, v, log_scale, valid, dy):
    return tuple(x.new_empty(x.shape) for x in (q, k, v, log_scale))


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _grad(ctx, dy):
    return (*_backward(*ctx.saved_tensors, dy), None)


_cosine.register_autograd(_grad, setup_context=_setup)


def native_cosine_attention(q, k, v, log_scale, valid):
    """Read projected [B,H,L,D] queries against [B,H,M,D] keys and values."""
    args = (*(x.transpose(1, 2) for x in (q, k, v)), log_scale.float(), valid)
    if k.size(2) == 0 or max(k.size(2), q.size(-1)) > 64:
        _layout(*args)
        return _eager(*args).transpose(1, 2)
    return _cosine(*args).transpose(1, 2)


_SOURCE_SHA = "eb7a83f1d8930936a88f153aeff353634ef2b07bcc173b985070c96772518991"
_BANK_SHA = "847979b603d2d74b7750325119aa7585cd0be7fa91ce30c157fbe4999b79a7b7"
_SLOT = "_safe_sink_cross_attention"
_LOCK = threading.RLock()


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source():
    spec = importlib.util.find_spec("second_opt")
    if not spec or not spec.origin:
        raise RuntimeError("place the PR-2H src directory on PYTHONPATH")
    return Path(spec.origin).resolve().parents[1]


def verify_pr2h_native_cosine_attn(*, allow_live_repo=True):
    """Authenticate the import tree by content, independent of checkout metadata."""
    if type(allow_live_repo) is not bool:
        raise TypeError("allow_live_repo must be bool")
    root = _source()
    if not allow_live_repo and root != _SRC:
        raise RuntimeError(f"live Walnut source disabled for {root}")
    bank = root / "second_opt/vos/object_bank_v1.py"
    if not bank.is_file() or _sha(bank) != _BANK_SHA:
        raise RuntimeError(f"expected PR-2H 444dc2b SHA-256 for {bank}")
    digest = hashlib.sha256()
    for path in sorted((root / "second_opt").rglob("*")):
        if path.suffix in (".py", ".cu"):
            digest.update(path.relative_to(root).as_posix().encode() + b"\0" + bytes.fromhex(_sha(path)))
    if digest.hexdigest() != _SOURCE_SHA:
        raise RuntimeError(f"unexpected PR-2H 444dc2b source SHA-256 at {root}")
    importlib.import_module("second_opt.vos.object_bank_v1")
    for name, module in tuple(sys.modules.items()):
        if name != "second_opt" and not name.startswith("second_opt."):
            continue
        path = root.joinpath(*name.split("."))
        expected = path / "__init__.py" if hasattr(module, "__path__") else path.with_suffix(".py")
        origin = getattr(getattr(module, "__spec__", None), "origin", None)
        if (not origin or Path(origin).resolve() != expected or not getattr(module, "__file__", None)
                or Path(module.__file__).resolve() != expected):
            raise RuntimeError(f"mixed PR-2H sources for {name}, expected {expected}")
    return dict(bank=_BANK_SHA, second_opt=digest.hexdigest())


def _cross_attend_bank(self, q_tok, bank_tokens, bank_roles, bank_valid):
    b, length, width = q_tok.shape
    m = bank_tokens.shape[1]
    h, d = self.num_heads, self.head_dim
    q = self.read_q_proj(q_tok).reshape(b, length, h, d)
    if not m:
        return q_tok.new_zeros((b, length, width), dtype=torch.float32)
    valid = bank_valid.to(device=q_tok.device, dtype=torch.bool)
    kv = torch.where(valid.unsqueeze(-1), bank_tokens + bank_roles, torch.zeros_like(bank_tokens))
    k = self.read_k_proj(kv).reshape(b, m, h, d)
    v = self.read_v_proj(kv).reshape(b, m, h, d)
    with torch.autocast(q_tok.device.type, enabled=False):
        fn = _cosine if max(d, m) <= 64 and q.dtype in (torch.float32, torch.bfloat16) else _eager
        log_scale = self.read_attn_log_scale.float()
        # The initial prompt-only window omits role_pos / role_neg. Keep the
        # reducer's used-parameter set stable across the first carry transition.
        # An empty sum is zero even if an unused role contains nonfinite data.
        if m == 1 + self.num_parts and torch.distributed.is_initialized():
            if self.enable_pos_bank:
                log_scale = log_scale + self.role_pos[..., :0].sum()
            if self.enable_drm_bank:
                log_scale = log_scale + self.role_neg[..., :0].sum()
        return fn(q, k, v, log_scale, valid).reshape(b, length, width)


class _Lease(ExitStack):
    restore = uninstall = ExitStack.close

    def __init__(self, mid, method):
        super().__init__()
        self.mid = mid
        self._method = method
        self.callback(self._release)

    @property
    def active(self):
        return self._method is not None and vars(self.mid).get(_SLOT) is self._method

    def _release(self):
        with _LOCK:
            if self.active:
                delattr(self.mid, _SLOT)
            self._method = None


def install_pr2h_native_cosine_attn(model, *, allow_live_repo=True):
    """Immediately install on a single native cosine branch. Close or use as a context."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be an nn.Module")
    verify_pr2h_native_cosine_attn(allow_live_repo=allow_live_repo)
    from second_opt.vos.object_bank_v1 import RevisedTBank1MidBranch

    mids = [m for m in model.modules() if isinstance(m, RevisedTBank1MidBranch) and m.objbank_cosine_attn]
    if len(mids) != 1:
        raise ValueError("expected one PR-2H branch with objbank_cosine_attn=True")
    mid = mids[0]
    with _LOCK:
        if (mid.zero_residual or not isinstance(mid.read_attn_log_scale, nn.Parameter)
                or mid.read_attn_log_scale.shape != (mid.num_heads,)):
            raise ValueError("requires a native read_attn_log_scale and enabled readout")
        if _SLOT in vars(mid):
            raise RuntimeError("refusing to overwrite an installed instance readout")
        method = MethodType(_cross_attend_bank, mid)
        setattr(mid, _SLOT, method)
        return _Lease(mid, method)


def install_pr2h_g51(model, optimizer=None, *, enable_g46=True, allow_live_repo=True):
    """Acquire G51 through G57's PR-2H writer and native branch adapters."""
    from gb300_speedup_lab.walnut_h4k4_lab import g57_pr2h_walnut_native_master_stack_sm103 as g57

    return g57.install_pr2h_production_stack(
        model, optimizer, mode="train_t16", enable_bank=True,
        enable_g46=enable_g46, allow_live_repo=allow_live_repo)


_MODES = {"O3": ("-O3",), "RA2": ("-O3", "-lineinfo", "--regAllocOptLevel=2"),
          "RUL2": ("-O3", "--register-usage-level=2")}
_KERNELS = (_native_fwd, _native_bwd)


def _audit_ptx(fn, ptx):
    from gb300_speedup_lab.walnut_h4k4_lab import ptx_barrier_scan as scan
    patterns = dict(atomics=r"\b(?:atom|red)\.", div64=r"\b(?:div|rem)\.(?:\w+\.)*[usf]64\b",
                    pred_barriers=r"@!?%p\d+\s+(?:bar|barrier)\.")
    counts = {key: len(re.findall(p, ptx)) for key, p in patterns.items()}
    if any(counts.values()) or not re.search(r"\.target\s+sm_103a\b", ptx) or scan.scan(ptx):
        raise RuntimeError(f"unsafe PTX in {fn.__name__} {counts}")
    stats = {}
    for mode, flags in _MODES.items():
        regs, stack, st, ld = scan.ptxas_stats(ptx, (flags,), arch="sm_103a", tmp_dir=str(_WORK))
        if not regs or stack or st or ld:
            raise RuntimeError(f"{fn.__name__} {mode} registers, stack, spill stores/loads {regs, stack, st, ld}")
        stats[mode] = dict(registers=regs, stack=stack, spill_stores=st, spill_loads=ld)
    return dict(kernel=fn.__name__, target="sm_103a", ptx_sha256=hashlib.sha256(ptx.encode()).hexdigest(),
                by_mode=stats, spill_bytes_by_mode={m: s["spill_stores"] + s["spill_loads"] for m, s in stats.items()},
                **counts)


def _device_ptx():
    rows = []
    for fn in _KERNELS:
        for obj in fn.device_caches[torch.cuda.current_device()][0].values():
            if obj.n_spills:
                raise RuntimeError(f"device spills in {fn.__name__}")
            rows.append(_audit_ptx(fn, obj.asm["ptx"]))
    return rows


_AUDIT_CASES = ((5, 8), (5, 32), (19, 32), (32, 32), (33, 32), (19, 64), (32, 64),
                (33, 63), (33, 64), (64, 63), (64, 64))


def audit_sm103a():
    """Compile both projected dtypes and fully occupied 32- and 64-wide tiles offline."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    rows = []
    for dtype in ("fp32", "bf16"):
        for m, d in _AUDIT_CASES:
            tile, warps = _tile(m, d)
            for fn in _KERNELS:
                ptr = "*" + dtype
                args = [ptr]*3 + ["*fp32", "*i1", "*fp32"]
                if fn is _native_bwd:
                    args += [ptr] + ["*fp32"]*3
                sig = dict(zip(fn.arg_names, args + ["i32"]*4 + ["constexpr"]*3, strict=True))
                length = 65536 if m in (5, 19) else 67
                dims = (4, length, m, d)
                aligned = [*range(len(args)), *(len(args) + i for i, x in enumerate(dims) if x % 16 == 0)]
                attrs = {(i,): [["tt.divisibility", 16]] for i in aligned}
                constants = dict(zip(("BQ", "BM", "BD"), tile, strict=True))
                source = ASTSource(fn, signature=sig, constexprs=constants, attrs=attrs)
                compiled = triton.compile(source, target=GPUTarget("cuda", 103, 32),
                                          options=dict(num_warps=warps, enable_fp_fusion=True))
                rows.append(dict(_audit_ptx(fn, compiled.asm["ptx"]), dtype=dtype, L=length, M=m, D=d,
                                 dense=m == tile[1] and d == tile[2], num_warps=warps, **constants))
    return rows


def _gpu():
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != "1" or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
            or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (10, 3)
            or "GB300" not in torch.cuda.get_device_name() or torch.__version__ != "2.15.0+cu132"):
        raise RuntimeError("requires guarded GB300 GPU1 and PyTorch 2.15.0+cu132")
    return torch.cuda.get_device_name()


def _spec(arm):
    data = json.loads(_SPEC.read_text())
    run, = data["runs"]
    cfg = {**data["defaults"], **run}
    args = cfg["extra_args"]
    for i, opt in enumerate(args):
        if opt.startswith("--"):
            value = args[i+1] if i+1 < len(args) and not args[i+1].startswith("--") else True
            cfg[opt[2:].replace("-", "_")] = value
    if (arm != _ARM or cfg["model_kwargs"]["objbank_mode"] != "pos_bank"
            or not cfg["model_kwargs"]["objbank_v11_gates"] or not cfg["compile_conv_heads"]
            or (cfg["micro_batch_size"], cfg["grad_accum"], cfg["seed"]) != (2, 2, 1414)
            or not cfg["walnut_fast_stack_v1"] or "1024:16:" not in cfg["prog_res_stages"]):
        raise RuntimeError("unexpected v302 A1b spec")
    cfg["objbank_cosine_attn"] = cfg["model_kwargs"]["objbank_cosine_attn"] = True
    return cfg


def _harness(warmup, iters):
    if (_sha(_HARNESS) != "723c3b1932fd849d4b36fe48043794bc88cb8a729581c3ee39494e63c43b9004"
            or _sha(_SPEC) != "30bc95e75138af4e4041ac80ec7da6aff34aa49d792b0190b80a0f83e2d6fbbb"):
        raise RuntimeError("unexpected replay or spec")
    spec = importlib.util.spec_from_file_location("g58_replay", _HARNESS)
    replay = importlib.util.module_from_spec(spec)
    paths = sys.path.copy()
    try:
        spec.loader.exec_module(replay)
    finally:
        sys.path[:] = paths
    replay.ROOT, replay.SRC, replay.BANK = _SRC.parent, _SRC, _SRC / "second_opt/vos/object_bank_v1.py"
    replay.WORK, replay.PROFILE_ARM, replay.spec = _WORK, None, _spec
    replay.WARMUP, replay.ITERS = warmup, iters
    if (replay.HW, replay.T, replay.MBS, replay.GA) != (1024, 16, 2, 2):
        raise RuntimeError("unexpected replay dimensions")
    return replay


def _causality(mid, size=64, frames=16):
    """Probe the live trained residual with a populated pre-window bank."""
    from second_opt.vos.object_bank_v1 import make_empty_object_bank_state
    dev = mid.w_out.weight.device
    state = make_empty_object_bank_state(2, device=dev, mode=mid.mode, d_bank=mid.d_bank)
    state.recent_valid[:, :2] = True
    state.recent_protos.normal_()
    mask = torch.rand(2, 1, size*16, size*16, device=dev)
    x = torch.randn(2, frames, size, size, mid.d_in, device=dev, requires_grad=True)
    cut = frames // 2
    future = x.detach().clone()
    future[:, cut:].normal_()
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        prefix = mid(x, mask, bank_state=state)["delta_x_bk"][:, :cut]
        with torch.no_grad():
            other = mid(future, mask, bank_state=state)["delta_x_bk"][:, :cut]
    dx, ds = torch.autograd.grad(prefix.sum(), (x, mid.read_attn_log_scale))
    delta = (prefix - other).abs().max().item()
    leak = dx[:, cut:].abs().max().item()
    if delta != 0. or leak != 0. or not (dx[:, :cut].norm() > 0 and ds.norm() > 0):
        raise RuntimeError("causal leak or inactive bank read")
    return dict(cutoff=cut, prefix_delta_max_abs=delta, future_grad_max_abs=leak,
                d_log_scale_norm=ds.norm().item(), shape=list(x.shape))


def _worker(variant, warmup, iters):
    from torch._dynamo.utils import counters, graph_break_reasons
    from torch._functorch import config

    gpu = _gpu()
    verify_pr2h_native_cosine_attn(allow_live_repo=False)
    replay = _harness(warmup, iters)
    build = replay.build
    counters.clear()
    graph_break_reasons.clear()
    with ExitStack() as scope:
        def prepare(cfg, device):
            model, partition = build(cfg, device)
            mid = model.mid_corr_block.objbank_mid
            if not (mid.objbank_v11_gates and mid.objbank_cosine_attn
                    and any(p is mid.read_attn_log_scale for p in partition.graft_tensors)):
                raise RuntimeError("missing v302 native cosine graft")
            if variant == "g58":
                scope.enter_context(install_pr2h_native_cosine_attn(model))
            readout.append(mid)
            return model, partition

        readout = []
        replay.build = prepare
        with config.patch(backward_pass_autocast="off"):
            result = replay.run_arm(_ARM, False)
        mid, = readout
        active = getattr(mid, _SLOT).__func__ is _cross_attend_bank
        grad = mid.read_attn_log_scale.grad
        if active != (variant == "g58") or grad is None or not grad.norm() > 0:
            raise RuntimeError("unexpected native cosine path")
        result.update(variant=variant, arm=_ARM, gpu=gpu, objbank_cosine_attn=mid.objbank_cosine_attn,
                      objbank_v11_gates=mid.objbank_v11_gates, read_attn_log_scale=mid.read_attn_log_scale.tolist(),
                      d_log_scale_norm=grad.norm().item(), unique_graphs=counters["stats"]["unique_graphs"],
                      graph_breaks=max(len(graph_break_reasons), sum(counters["graph_break"].values())),
                      device_ptx=_device_ptx(), causal=_causality(mid))
        return result


def _microbench(warmup, iters):
    from second_opt.vos.object_bank_v1 import RevisedTBank1MidBranch
    _gpu()
    torch.manual_seed(5802)
    cases = {}
    b, length, width = 2, 16*64*64, 128
    for m in (5, 19):
        mid = RevisedTBank1MidBranch(600, mode="pos_bank", objbank_cosine_attn=True,
                                      objbank_v11_gates=True).cuda()
        q, tokens, roles = (torch.randn(b, n, width, device="cuda").mul_(factor).requires_grad_()
                            for n, factor in ((length, width**-.5), (m, width**-.5), (m, .02)))
        live = torch.rand(b, m, device="cuda") > .25
        live[:, 0] = True
        dy = torch.randn_like(q)
        dy /= dy.norm()
        projections = mid.read_q_proj, mid.read_k_proj, mid.read_v_proj
        inputs = q, tokens, roles, mid.read_attn_log_scale, *(p.weight for p in projections)
        names = ("out", "q_tok", "tokens", "roles", "d_log_scale", "wq", "wk", "wv", "dq", "dk", "dv")
        order = ("native", "g58")

        def read():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return mid._safe_sink_cross_attention(q, tokens, roles, live)

        def acquire(name):
            return install_pr2h_native_cosine_attn(mid) if name == "g58" else nullcontext()

        def parity(name):
            projected = []
            with ExitStack() as scope:
                scope.enter_context(acquire(name))
                for proj in projections:
                    scope.enter_context(proj.register_forward_hook(lambda mod, args, y: projected.append(y)))
                y = read()
                return y.detach(), *torch.autograd.grad(y, (*inputs, *projected), dy)

        errors = {name: (x.float()-y.float()).abs().max().item()
                  for name, x, y in zip(names, *map(parity, order), strict=True)}
        samples = {name: [] for name in order}
        for direction in (order, order[::-1]):
            for name in direction:
                with acquire(name):
                    events = []
                    torch.cuda.synchronize()
                    for i in range(warmup + iters):
                        start, split, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                        start.record()
                        y = read()
                        split.record()
                        torch.autograd.grad(y, inputs, dy)
                        end.record()
                        if i >= warmup:
                            events.append((start, split, end))
                    torch.cuda.synchronize()
                    samples[name].extend([[a.elapsed_time(b_)*1000, b_.elapsed_time(c)*1000]
                                          for a, b_, c in events])
        medians = {name: dict(fwd_us=statistics.median(a for a, _ in rows),
                              bwd_us=statistics.median(z for _, z in rows),
                              fwd_bwd_us=statistics.median(sum(pair) for pair in rows))
                   for name, rows in samples.items()}
        speedup = {key.removesuffix("_us"): us / medians["g58"][key] for key, us in medians["native"].items()}
        cases[str(m)] = dict(shape_BHLMD=[b, 4, length, m, 32], dtype="bfloat16", max_abs=errors,
                             samples_fwd_bwd_us=samples, speedup=speedup, **medians)
        print("micro", m, medians, speedup, errors, flush=True)
    return dict(cases=cases, device_ptx=_device_ptx())


_TREES = dict(pr2h=_SRC, sim_live_walnut_pr2h=_WORK / "sim_live_walnut_pr2h/src",
              **{f"pr2{c}": _ROOT / f"cache/walnut_pr2{c}_src/src" for c in "gfedcb"})
_TREES.update(fv3=_ROOT / "cache/walnut_fv3_src", b300=_REPO / "b300_400m_scratch/src")
_ORDERS = {"forward": ("native", "g58"), "reverse": ("g58", "native")}
_LOSSES = "warmup_and_measured_losses"


def _paths():
    vos = _SRC / "second_opt/vos"
    paths = dict(module=_MODULE, tests=_TESTS, bank=vos / "object_bank_v1.py", models=vos / "models.py",
                 train_vos=vos / "train_vos.py", attention_3d=vos / "attention_3d.py",
                 graft_harness=vos / "graft_harness.py", regional_compile=vos / "regional_compile.py",
                 walnut=vos / "sm103_speedups/g13_walnut_fast_stack_v1.py",
                 harness=_HARNESS, a1b_pos_bank=_SPEC, launcher=_SRC.parent / "scripts/run_vos_study.py",
                 ptx_barrier_scan=_MODULE.with_name("ptx_barrier_scan.py"))
    for name in ("g51", "g55"):
        paths[name], = _MODULE.parent.glob(name + "_*.py")
    paths["g51_tests"], = _TESTS.parent.glob("test_g51_*.py")
    for pattern in ("pr2_objbank_*", "pr2_screen_v269_*", "pr2g_screen4k_v294_*"):
        paths.update({x.stem: x for x in _SPEC.parent.glob(pattern + ".json")})
    paths.update({x.stem: x for x in (_SRC.parent / "tests").glob("test_pr2[bcdefgh]_*.py")})
    return paths


def files_sha256():
    return {key: _sha(path) for key, path in _paths().items()}


def _sources():
    verify_pr2h_native_cosine_attn(allow_live_repo=False)
    if _MODULE.stat().st_mtime_ns >= _TESTS.stat().st_mtime_ns:
        raise RuntimeError("tests must postdate module")
    if subprocess.check_output(["git", "diff", "--name-only", "HEAD"], cwd=_REPO):
        raise RuntimeError("tracked files changed")
    for directory in (_REPO, _WORK, _SRC.parent):
        if next(directory.rglob("*.pyc"), None):
            raise RuntimeError(f"unexpected bytecode in {directory}")
    return files_sha256()


def _save(path, data):
    stage = _WORK / (path.name + ".stage")
    stage.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def _run(label, args, tree=_SRC, *, gpu=False):
    paths = tree, tree.parent, _REPO, _TESTS.parent
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), OMP_NUM_THREADS="2",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("G58_GPU_REPORT", None)
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    if label == "gpu1":
        env["G58_GPU_REPORT"] = str(_WORK / "gpu.json")
    log = _WORK / (label + ".log")
    with log.open("w") as stream:
        code = subprocess.call([sys.executable, "-B", *args], cwd=_WORK, env=env,
                               stdout=stream, stderr=subprocess.STDOUT)
    out = log.read_text()
    if code:
        if code == 1 and label in ("upstream_raw", "upstream_v294"):
            missing = {"test_v269_specs": "/home/catid/second/scripts/run_vos_study.py",
                       "test_pr2g_matched_4k_v294_screen_specs_parity": "fork_step179817"}
            if label == "upstream_v294":
                missing.pop("test_pr2g_matched_4k_v294_screen_specs_parity")
            failures = set(re.findall(r"^FAILED .*?::(\w+)", out, re.M))
            if (failures == set(missing) and all(s in out for s in missing.values())
                    and out.count("FileNotFoundError:") >= len(failures)):
                return out
        raise RuntimeError(f"{label} failed ({code}), see {log}\n{out[:1200]}\n{out[-2400:]}")
    return out


def _tests(label, tree=_SRC, fixtures=None):
    if fixtures:
        args = ["-c", f"import {_TESTS.stem} as t; raise SystemExit(t._regression({fixtures!r}))"]
    else:
        args = ["-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", str(_TESTS)]
    out = _run(label, args, tree, gpu=label == "gpu1")
    summary = re.search(r"^((?:(\d+) failed, )?(\d+) passed(?:, (\d+) skipped)?)", out, re.M)
    if not summary or (tree in (_SRC, _TREES["sim_live_walnut_pr2h"]) and summary[4]):
        raise RuntimeError(f"incomplete tests in {label}")
    if fixtures and (int(summary[2] or 0) + int(summary[3]) != 350 or "deselected" in out):
        raise RuntimeError(f"incomplete PR-2H suite in {label}")
    print(label, summary[1], flush=True)
    return summary[1]


def _cpu():
    from concurrent.futures import ThreadPoolExecutor
    files = _sources()
    if torch.cuda.is_available():
        raise RuntimeError("hide all GPUs for CPU validation")
    # Exercise both installers against a standalone checkout without mirror metadata.
    live = _TREES["sim_live_walnut_pr2h"]
    shutil.copytree(_SRC, live, dirs_exist_ok=True)
    shutil.copytree(_SRC.parent / "tests", live.parent / "tests", dirs_exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        suite = {mode: pool.submit(_tests, "upstream_" + mode, fixtures=mode) for mode in ("raw", "v294", "both")}
        runs = {key: pool.submit(_tests, "cpu_" + key, path) for key, path in _TREES.items()}
        result = dict(files_sha256=files, audit_sm103a=audit_sm103a(),
                      cpu={key: job.result() for key, job in runs.items()},
                      regression={key: job.result() for key, job in suite.items()})
    if _sources() != files:
        raise RuntimeError("source changed during CPU validation")
    _save(_WORK / "cpu.json", result)


def _child(label, variant, warmup, iters, files):
    print("Running", label, flush=True)
    path = _WORK / (label + ".json")
    _run(label, [str(_MODULE), "--worker", variant, "--label", label,
                 "--warmup", str(warmup), "--iters", str(iters)], gpu=True)
    result = json.loads(path.read_text())
    if result["files_sha256"] != files:
        raise RuntimeError(f"source changed in {label}")
    return result["row"]


def _summary(report):
    pairs = {}
    all_times = {k: [] for k in _ORDERS["forward"]}
    for direction in _ORDERS:
        pair = report[direction]
        native, fast = pair["native"], pair["g58"]
        for key in all_times:
            all_times[key].extend(pair[key]["step_ms"])
        errors = [abs(x-y) for x, y in zip(native[_LOSSES], fast[_LOSSES], strict=True)]
        pairs[direction] = dict(step0=errors[0], step1=errors[1], loss_max_abs=max(errors), loss_abs=errors,
                                speedup=native["median_ms_per_step"]/fast["median_ms_per_step"])
    medians = {key: statistics.median(values) for key, values in all_times.items()}
    return dict(pairs=pairs, median_ms_per_step=medians, speedup=medians["native"]/medians["g58"])


def _check_ptx(rows):
    assert {row["kernel"] for row in rows} == {fn.__name__ for fn in _KERNELS}
    for row in rows:
        assert row["target"] == "sm_103a" and row["atomics"] == row["div64"] == row["pred_barriers"] == 0
        assert row["spill_bytes_by_mode"] == dict.fromkeys(_MODES, 0) and row["by_mode"].keys() == _MODES.keys()
        for stat in row["by_mode"].values():
            assert stat["registers"] > 0 and stat["stack"] == stat["spill_stores"] == stat["spill_loads"] == 0


def _validate(report):
    if not __debug__:
        raise RuntimeError("validation requires Python assertions")
    assert report["files_sha256"] == report["gpu_tests"]["files_sha256"] == _sources()
    assert (report["wave"], report["version"], report["source_revision"]) == (_WAVE, _VERSION, _COMMIT)
    assert report["source"] == str(_SRC) and report["stale_sections"] == []
    assert (report["hw"], report["frames"], report["mbs"], report["ga"], report["warmup"],
            report["iters"], report["gpu_index"]) == (1024, 16, 2, 2, 6, 6, 1)
    assert "GB300" in report["gpu"] and report["torch"] == "2.15.0+cu132"
    assert report["cpu"].keys() == _TREES.keys()
    assert all(re.fullmatch(r"[1-9]\d* passed(, \d+ skipped)?", s) for s in report["cpu"].values())
    assert report["cpu"]["pr2h"] == report["cpu"]["sim_live_walnut_pr2h"] == report["gpu1"]
    assert re.fullmatch(r"\d+ passed", report["gpu1"])
    assert report["regression"]["raw"] in ("2 failed, 348 passed", "1 failed, 349 passed", "350 passed")
    assert report["regression"]["v294"] in ("1 failed, 349 passed", "350 passed")
    assert report["regression"]["both"] == "350 passed"
    _check_ptx(report["audit_sm103a"])
    assert {(r["kernel"], r["dtype"], r["M"], r["D"]) for r in report["audit_sm103a"]} == {
        (f.__name__, dtype, m, d) for f in _KERNELS for dtype in ("fp32", "bf16") for m, d in _AUDIT_CASES}
    tests = report["gpu_tests"]
    assert len(tests["composition"]) == 4 and all(tests["composition"].values())
    assert len(tests["opcheck"]) == 4 and all(set(x.values()) == {"SUCCESS"} for x in tests["opcheck"].values())
    assert tests["ddp"] == dict(static_graph=True, backend="nccl", world_size=1, steps=3)
    assert tests["fullgraph"]["fullgraph"] and tests["fullgraph"]["graphs"] == 2
    assert tests["causal"]["future_grad_max_abs"] == tests["causal"]["prefix_delta_max_abs"] == 0
    assert len(tests["parity"]) == 2 * (len(_AUDIT_CASES) + 1)
    assert set(tests["boundaries"]) == {"q", "k", "-2.0", "4.0"}
    for label, errors in tests["parity"].items():
        assert max(errors.values()) <= (1.e-3 if "bfloat16" in label or label == "native_amp_True" else 1.e-5)
    for label, row in tests["boundaries"].items():
        assert max(row.get("errors", row).values()) <= 1.e-5
        if label in ("-2.0", "4.0"):
            assert row["d_log_scale"][0] == 0.
    _check_ptx(tests["device_ptx"])
    _check_ptx(report["microbench"]["device_ptx"])
    for m in (5, 19):
        case = report["microbench"]["cases"][str(m)]
        assert case["shape_BHLMD"] == [2, 4, 65536, m, 32] and max(case["max_abs"].values()) <= 1.e-3
        assert all(len(rows) == 12 for rows in case["samples_fwd_bwd_us"].values())
        assert case["speedup"]["fwd_bwd"] == case["native"]["fwd_bwd_us"]/case["g58"]["fwd_bwd_us"] > 1.
    assert _summary(report) == report["summary"]
    for direction, order in _ORDERS.items():
        assert tuple(report[direction]) == order
        pair = report["summary"]["pairs"][direction]
        assert pair["step0"] == 0. and pair["step1"] <= 1.e-4
        for key in ("parameters", "graft_tensors", "fast_stack", "preset", "optimizer"):
            assert report[direction]["g58"][key] == report[direction]["native"][key]
        for variant in order:
            row = report[direction][variant]
            assert row["variant"] == variant and row["arm"] == _ARM and row["seed"] == 1414
            assert row["mode"] == "pos_bank" and row["objbank_cosine_attn"] and row["objbank_v11_gates"]
            assert row["chunk_carry_len"] == 3 and row["writer_aux_weight"] == .1 and row["d_log_scale_norm"] > 0
            assert row["unique_graphs"] > 0 and row["graph_breaks"] == 0
            assert row["causal"]["future_grad_max_abs"] == row["causal"]["prefix_delta_max_abs"] == 0.
            assert len(row["step_ms"]) == 6 and len(row[_LOSSES]) == 12 and min(row["step_ms"]) > 0
            assert statistics.median(row["step_ms"]) == row["median_ms_per_step"]
            assert all(math.isfinite(x) for x in row[_LOSSES])
            if variant == "g58":
                _check_ptx(row["device_ptx"])
            else:
                assert not row["device_ptx"]


def _bench(warmup, iters):
    if (warmup, iters) != (6, 6):
        raise ValueError("the paired v2 report requires --warmup 6 --iters 6")
    gpu = _gpu()
    files = _sources()
    report = json.loads((_WORK / "cpu.json").read_text())
    if report["files_sha256"] != files:
        raise RuntimeError("run --cpu on current sources before benchmarking")
    report.update(wave=_WAVE, version=_VERSION, source=str(_SRC), source_commit=_COMMIT[:7],
                  source_revision=_COMMIT, second_opt_sha256=_SOURCE_SHA, allow_live_repo=True,
                  torch=torch.__version__, triton=triton.__version__, gpu=gpu, capability=[10, 3], gpu_index=1,
                  hw=1024, frames=16, mbs=2, ga=2, warmup=warmup, iters=iters, spec=_SPEC.name, stale_sections=[],
                  workload="v302 A1b 400M preset with native cosine enabled. Fresh weights and synthetic resident "
                           "clips, fixed LR, K=1, carry length 3. Both arms use Walnut's spec fast stack, "
                           "BF16 autocast, FP8 SDPA and fullgraph regional compile. No lab master stack.",
                  measurement="Fresh processes per arm. Wall ms per synchronized optimizer step. Microbench "
                              "uses CUDA events, includes native projections and VJPs with unit-norm upstream "
                              "gradients. Paired orders are pooled by median.",
                  causal_probe="Perturb the final eight frames of the trained midpoint branch with carry. "
                               "Compare the residual prefix and differentiate its sum into the future frames.",
                  regression_notes="All seven test files run unchanged. Raw has no input fixtures. v294 provides "
                                   "the local eight-rank fork. Both also supplies the v269 launcher from PR-2H, "
                                   "two local fork generations and synthetic v269 manifest metadata. "
                                   "No external donor weights or datasets are verified.")
    report["gpu1"] = _tests("gpu1")
    report["gpu_tests"] = json.loads((_WORK / "gpu.json").read_text())
    report["microbench"] = _child("micro", "micro", warmup, iters, files)
    for m, row in report["microbench"]["cases"].items():
        print("micro", m, row["speedup"], row["max_abs"], flush=True)
    for direction, order in _ORDERS.items():
        pair = report[direction] = {}
        for name in order:
            row = pair[name] = _child(direction + "_" + name, name, warmup, iters, files)
            print(direction, name, row["median_ms_per_step"], row["graph_breaks"], flush=True)
            _save(_WORK / "progress.json", report)
    report["summary"] = _summary(report)
    _validate(report)
    _save(_OUTPUT, report)
    _verify_report()


def _verify_report():
    report = json.loads(_OUTPUT.read_text())
    _validate(report)
    if _OUTPUT.stat().st_mtime_ns <= _TESTS.stat().st_mtime_ns:
        raise RuntimeError("report is older than tests")
    print(_WAVE, _VERSION, report["summary"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--cpu", action="store_true")
    modes.add_argument("--bench", action="store_true")
    modes.add_argument("--verify", "--validate", action="store_true")
    modes.add_argument("--worker", choices=("native", "g58", "micro"), help=argparse.SUPPRESS)
    parser.add_argument("--label", choices=("micro", *(k + "_" + a for k in _ORDERS for a in _ORDERS[k])),
                        help=argparse.SUPPRESS)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--iters", type=int, default=6)
    args = parser.parse_args()
    if args.worker:
        hashes = _sources()
        row = (_microbench(args.warmup, args.iters) if args.worker == "micro"
               else _worker(args.worker, args.warmup, args.iters))
        if _sources() != hashes:
            raise RuntimeError("source changed during measurement")
        _save(_WORK / (args.label + ".json"), dict(files_sha256=hashes, row=row))
    elif args.cpu:
        _cpu()
    elif args.bench:
        _bench(args.warmup, args.iters)
    else:
        _verify_report()


if __name__ == "__main__":
    main()
