"""G37-PR2D-MulAdd-And-DecoderVRAM v1.

Apply after Walnut and before regional compile / DDP. Pass the model for
decoder and midpoint checkpoint selection. A preinstalled G35 v2 is borrowed.
Use --audit without a GPU, or --bench for the paired GPU1 carry benchmark.

The G36 allocation trace attributes a live GiB per late block to the FP32
copy in VideoGroupedMoE's soft cap. Keep the original BF16 combine output,
reconstruct FP32 values in registers and preserve both BF16 rounding points
in the fan-in gradient. The two reductions stay in ATen for exact parity.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from types import MethodType

_ROOT = Path("/home/catid/gb300_runs/alf_128m")
_SRC = _ROOT / "cache/walnut_pr2d_src/src"
_OUTPUT = _ROOT / "walnut_h4k4_runs/g37_pr2d_muladd_decoder_vram_gb300_bench.json"
_WAVE = "G37-PR2D-MulAdd-And-DecoderVRAM"
_VERSION = "v1"
_LOCK = Path("/tmp/gb300_gpu1.lock")

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if __name__ == "__main__":
    sys.path.insert(0, str(_SRC))
    if "--bench" in sys.argv or "--worker" in sys.argv:
        os.environ.update(
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES="1",
            PYTHONDONTWRITEBYTECODE="1",
        )

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from gb300_speedup_lab.walnut_h4k4_lab import (
    g35_pr2c_a1d_speed_and_midbranch_vram_sm103 as g35,
)

triton = g35.triton
_BF = torch.bfloat16
_ARMS = g35._ARMS

if triton is not None:
    import triton.language as tl

    @triton.jit
    def _batch_scale_kernel(X, Scale, Y, Width):
        # One broadcast per CTA, even with a prefix on the token axis.
        b = tl.program_id(1)
        lane = tl.program_id(0) * 1024 + tl.arange(0, 1024)
        pos = b * Width + lane
        x = tl.load(X + pos, lane < Width, 0.0).to(tl.float32)
        scale = tl.load(Scale + b).to(tl.float32)
        tl.store(Y + pos, x * scale, lane < Width)

    @triton.jit
    def _square_kernel(X, Squares, N):
        i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
        x = tl.load(X + i, i < N, 0.0).to(tl.float32)
        tl.store(Squares + i, x * x, i < N)

    @triton.jit
    def _cap_scale_kernel(X, Mean, S, Y, InvC2):
        row = tl.program_id(0)
        i = row * 512 + tl.arange(0, 512)
        # Keep the FP32 multiply and add separate, as in eager mode.
        s = tl.rsqrt(1.0 + tl.load(Mean + row) * InvC2)
        tl.store(S + row, s)
        x = tl.load(X + i).to(tl.float32)
        tl.store(Y + i, x * s.to(tl.bfloat16).to(tl.float32))

    @triton.jit
    def _cap_muladd_kernel(X, S, DY, DMean, DX):
        row = tl.program_id(0)
        i = row * 512 + tl.arange(0, 512)
        x = tl.load(X + i).to(tl.float32)
        dy = tl.load(DY + i).to(tl.float32)
        s = tl.load(S + row).to(tl.bfloat16).to(tl.float32)
        dmean = tl.load(DMean + row)
        # Each edge of the autograd fork rounds before accumulation.
        direct = (dy * s).to(tl.bfloat16)
        indirect = ((dmean * (1.0 / 512.0)) * (2.0 * x)).to(tl.bfloat16)
        tl.store(DX + i, direct.to(tl.float32) + indirect.to(tl.float32))


def _fast(x):
    return (
        triton is not None
        and x.is_cuda
        and x.is_contiguous()
        and 0 < x.numel() < 2**31
        and torch.cuda.get_device_capability(x.device) == (10, 3)
    )


def _launch_scale(x, scale):
    out = torch.empty_like(x)
    width = x.numel() // x.size(0)
    _batch_scale_kernel[(triton.cdiv(width, 1024), x.size(0))](
        x, scale, out, width, num_warps=4, enable_fp_fusion=False
    )
    return out


def _check_scale(x, scale):
    if x.ndim < 1 or scale.shape != (x.size(0),) + (1,) * (x.ndim - 1):
        raise ValueError("expected one scale per sample")
    if x.dtype != _BF or scale.dtype != _BF or x.device != scale.device:
        raise ValueError("expected BF16 on one device")


@torch.library.custom_op("g37_pr2d::batch_scale", mutates_args=())
def _batch_scale(x: Tensor, scale: Tensor) -> Tensor:
    _check_scale(x, scale)
    if _fast(x) and x.size(0) <= 65535:
        with torch.cuda.device(x.device):
            return _launch_scale(x, scale.contiguous())
    return (x * scale).contiguous()


@_batch_scale.register_fake
def _scale_meta(x, scale):
    _check_scale(x, scale)
    return g35._empty(x)


def _save_scale(ctx, inputs, output):
    x, scale = inputs
    # Stochastic depth masks are constants. Never pin the full activation.
    ctx.save_for_backward(x if ctx.needs_input_grad[1] else None, scale)


@torch.library.custom_op("g37_pr2d::scale_grad", mutates_args=())
def _scale_grad(x: Tensor, dy: Tensor) -> Tensor:
    # Inductor otherwise contracts the product into a widened reduction.
    # Only trainable scales need this edge, not stochastic depth masks.
    return (dy * x).sum_to_size((x.size(0),) + (1,) * (x.ndim - 1))


@_scale_grad.register_fake
def _scale_grad_meta(x, dy):
    return x.new_empty((x.size(0),) + (1,) * (x.ndim - 1))


def _scale_backward(ctx, dy):
    x, scale = ctx.saved_tensors
    ds = _scale_grad(x, dy) if x is not None else None
    return _batch_scale(dy, scale), ds


_batch_scale.register_autograd(_scale_backward, setup_context=_save_scale)


def _check_cap(x):
    if x.ndim < 1 or x.dtype != _BF or x.size(-1) != 512:
        raise ValueError("expected BF16 expert groups of width 512")


def _cap_meta(x, inv_c2):
    _check_cap(x)
    return g35._empty(x), x.new_empty((*x.shape[:-1], 1), dtype=torch.float32)


def _launch_cap(x, inv_c2):
    squares = torch.empty_like(x, dtype=torch.float32)
    _square_kernel[(triton.cdiv(x.numel(), 1024),)](x, squares, x.numel(), num_warps=4, enable_fp_fusion=False)
    mean = squares.mean(-1, keepdim=True)
    del squares
    y, s = _cap_meta(x, inv_c2)
    _cap_scale_kernel[(s.numel(),)](x, mean, s, y, inv_c2, num_warps=4, enable_fp_fusion=False)
    return y, s


@torch.library.custom_op("g37_pr2d::cap", mutates_args=())
def _cap(x: Tensor, inv_c2: float) -> tuple[Tensor, Tensor]:
    _check_cap(x)
    if _fast(x):
        with torch.cuda.device(x.device):
            return _launch_cap(x, inv_c2)
    s = torch.rsqrt(1.0 + x.float().square().mean(-1, keepdim=True) * inv_c2)
    return (x * s.bfloat16()).contiguous(), s


_cap.register_fake(_cap_meta)


def _check_grad(x, s, dy):
    _check_cap(x)
    if (
        s.shape != (*x.shape[:-1], 1)
        or s.dtype != torch.float32
        or dy.shape != x.shape
        or dy.dtype != _BF
        or x.device != dy.device
        or x.device != s.device
    ):
        raise ValueError("invalid soft cap gradient")


def _mean_grad(x, s, dy, inv_c2):
    ds = (dy * x).sum(-1, keepdim=True).float()
    return ((-0.5 * ds) * s.pow(3)) * inv_c2


def _launch_cap_grad(x, s, dy, inv_c2):
    dm = _mean_grad(x, s, dy, inv_c2)
    out = g35._empty(x)
    _cap_muladd_kernel[(s.numel(),)](x, s, dy, dm, out, num_warps=4, enable_fp_fusion=False)
    return out


@torch.library.custom_op("g37_pr2d::cap_grad", mutates_args=())
def _cap_grad(x: Tensor, s: Tensor, dy: Tensor, inv_c2: float) -> Tensor:
    _check_grad(x, s, dy)
    if _fast(x):
        with torch.cuda.device(x.device):
            return _launch_cap_grad(x, s.contiguous(), dy.contiguous(), inv_c2)
    dm = _mean_grad(x, s, dy, inv_c2)
    return (dy * s.bfloat16() + ((dm / 512) * (2 * x.float())).bfloat16()).contiguous()


@_cap_grad.register_fake
def _cap_grad_meta(x, s, dy, inv_c2):
    _check_grad(x, s, dy)
    return g35._empty(x)


def _save_cap(ctx, inputs, output):
    x, ctx.inv_c2 = inputs
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(x, output[1])


def _cap_backward(ctx, dy, _ds):
    x, s = ctx.saved_tensors
    return _cap_grad(x, s, dy, ctx.inv_c2), None


_cap.register_autograd(_cap_backward, setup_context=_save_cap)
_amp = torch.library.Library("g37_pr2d", "FRAGMENT")
for _name in ("cap", "cap_grad", "batch_scale", "scale_grad"):
    for _device in ("cuda", "cpu"):
        _amp.impl(
            _name,
            g35.g32._autocast(getattr(torch.ops.g37_pr2d, _name).default, _device),
            "Autocast" + _device.upper(),
        )


class _CappedRoute:
    """Per-call view of the native eager router. No changes to module state or hooks.

    Apply the cap at the exit of the existing routed expert call. Suppress
    only the second application in the enclosing VideoGroupedMoE.forward.
    Telemetry and aux assignments still land on the actual module.
    """

    yg_softcap_c = 0.0

    def __init__(self, module):
        object.__setattr__(self, "module", module)

    def __getattr__(self, name):
        return getattr(self.module, name)

    def __setattr__(self, name, value):
        setattr(self.module, name, value)

    def experts(self, *args, **kwargs):
        m = self.module
        y = m.experts(*args, **kwargs)
        groups = y.view(-1, m.groups, m.d_g)
        inv = 1.0 / (m.yg_softcap_c * m.yg_softcap_c)
        if y.dtype == _BF:
            return _cap(groups, inv)[0].view_as(y)
        wide = groups if y.dtype == torch.float64 else groups.float()
        return (groups * torch.rsqrt(1.0 + wide.square().mean(-1, keepdim=True) * inv).to(y.dtype)).view_as(y)


def _moe_forward(original):
    @wraps(original)
    def forward(self, x, **kwargs):
        if (
            self.training
            and self.stabilize_v2
            and self.yg_softcap_c > 0
            and self.d_g == 512
            and x.dtype == _BF
            and x.numel()
            and not torch.compiler.is_compiling()
        ):
            return original(_CappedRoute(self), x, **kwargs)
        return original(self, x, **kwargs)

    return forward


def _drop_path(original):
    @wraps(original)
    def drop(x, drop_prob, training):
        if not (training and 0 < drop_prob < 1 and x.dtype == _BF and x.is_contiguous() and x.ndim):
            return original(x, drop_prob, training)
        keep = 1.0 - float(drop_prob)
        mask = x.new_empty((x.size(0),) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return _batch_scale(x, mask / keep)

    return drop


def _checkpoint_method(fn):
    @wraps(fn)
    def run(self, *args, **kwargs):
        if self.training and torch.is_grad_enabled():
            return checkpoint(fn, self, *args, use_reentrant=False, **kwargs)
        return fn(self, *args, **kwargs)

    return run


def _regions(model, checkpoint_s2):
    from second_opt.vos import models, pre_mem_vis

    # These leaves are deterministic. Keep IC2 corruption, the detached
    # suffix writer and the public mid residual dictionary outside replay.
    targets = {
        "mid_corr_block.vis_pre_head": pre_mem_vis.PreMemVisHead,
        "decoder.fuse_s4.1": models.ConvNeXtBlock2D,
        "decoder.iter_corr.iter_fb_s4.1": models.ConvNeXtBlock2D,
    }
    if checkpoint_s2:
        targets["decoder.fuse_s2.0"] = models.FastUpsampleFuse2x
    for path, kind in targets.items():
        try:
            child = model.get_submodule(path)
        except AttributeError:
            continue
        if isinstance(child, kind) and isinstance(child.forward, MethodType):
            yield path, child


_stack = None
_patches = []
_model = None
_missing = object()


def _patch(stack, name, owner, key, value):
    old = vars(owner).get(key, _missing)
    setattr(owner, key, value)
    _patches.append((name, owner, key, value))

    @stack.callback
    def restore():
        _patches.pop()
        if vars(owner).get(key) is value:
            if old is _missing:
                delattr(owner, key)
            else:
                setattr(owner, key, old)


def g37_status():
    with g35.g32._lock:
        parent = g35.g35_status()
        active = bool(_patches) and parent["active"] and all(vars(o).get(k) is v for _, o, k, v in _patches)
        return {
            "installed": _stack is not None,
            "active": active,
            "triton": triton is not None,
            "stack": (*parent["stack"], _WAVE) if active else (),
            "patches": [name for name, *_ in _patches],
        }


def install_g37_pr2d_muladd_and_decoder_vram(model=None, *, checkpoint_s2=True):
    """Install process-wide ops and optional per-model activation checkpoints."""
    global _stack, _model
    if model is not None and not isinstance(model, torch.nn.Module):
        raise TypeError("expected an nn.Module or None")
    with g35.g32._lock, g35.g32.base._lock:
        if _stack is not None:
            if not g37_status()["active"]:
                raise RuntimeError("G37 provider changed while installed")
            if model is not None and model is not _model:
                raise RuntimeError("uninstall G37 before switching models")
            return g37_status()
        if not g35.g32._PR2C:
            return dict(g37_status(), reason="PR-2C or PR-2D required")
        from second_opt.vos import models
        from second_opt.vos.gmoe.layers import VideoGroupedMoE

        with ExitStack() as stack:
            if not g35.g35_status()["installed"]:
                g35.install_g35_pr2c_full_stack(model)
                stack.callback(g35.uninstall_g35_pr2c_a1d_speed_and_midbranch_vram)
            if not g35.g35_status()["active"]:
                raise RuntimeError("inactive G35 provider")
            _patch(
                stack,
                "models._drop_path",
                models,
                "_drop_path",
                _drop_path(models._drop_path),
            )
            _patch(
                stack,
                "VideoGroupedMoE.forward",
                VideoGroupedMoE,
                "forward",
                _moe_forward(VideoGroupedMoE.forward),
            )
            if model is not None:
                for path, leaf in _regions(model, checkpoint_s2):
                    method = MethodType(_checkpoint_method(leaf.forward.__func__), leaf)
                    _patch(stack, path, leaf, "forward", method)
            _model = model
            _stack = stack.pop_all()
        return g37_status()


install_g37_pr2d_full_stack = install_g37_pr2d_muladd_and_decoder_vram


def uninstall_g37_pr2d_muladd_and_decoder_vram():
    global _stack, _model
    with g35.g32._lock, g35.g32.base._lock:
        if _stack is not None:
            stack, _stack, _model = _stack, None, None
            stack.close()
        return g37_status()


def audit_sm103a():
    """Offline compilation and independent ptxas runs for each register policy."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    cases = (
        (_batch_scale_kernel, "*bf16 *bf16 *bf16 i32"),
        (_square_kernel, "*bf16 *fp32 i32"),
        (_cap_scale_kernel, "*bf16 *fp32 *fp32 *bf16 fp32"),
        (_cap_muladd_kernel, "*bf16 *fp32 *bf16 *fp32 *bf16"),
    )
    flags = {
        "O3": ("-O3",),
        "RA2": ("-O3", "-lineinfo", "--regAllocOptLevel=2"),
        "RUL2": ("-O3", "--register-usage-level=2"),
    }
    checks = {
        "atomics": r"\b(?:atom|red)\.",
        "div64": r"\b(?:div|rem)\.(?:\w+\.)*[us]64\b",
        "pred_barriers": r"@!?%p\d+\s+(?:bar|barrier)\.",
    }
    rows = []
    for kernel, sig in cases:
        types = dict(zip(kernel.arg_names, sig.split(), strict=True))
        for aligned in (False, True):
            attrs = {
                (i,): [["tt.divisibility", 16]] for i, ty in enumerate(types.values()) if aligned and ty != "fp32"
            }
            src = ASTSource(kernel, signature=types, constexprs={}, attrs=attrs)
            ptx = triton.compile(
                src,
                target=GPUTarget("cuda", 103, 32),
                options={"num_warps": 4, "enable_fp_fusion": False},
            ).asm["ptx"]
            counts = {k: len(re.findall(v, ptx)) for k, v in checks.items()}
            if ".target sm_103a" not in ptx or scan(ptx) or any(counts.values()):
                raise RuntimeError(f"PTX gate failed for {kernel.__name__} {counts}")
            regs, spills = {}, {}
            for mode, options in flags.items():
                reg, stack, stores, loads = ptxas_stats(ptx, flag_sets=(options,))
                if not reg or stack or stores or loads:
                    raise RuntimeError(f"{kernel.__name__} {mode} failed: {reg, stack, stores, loads}")
                regs[mode] = reg
                spills[mode] = stores + loads
            rows.append(
                dict(
                    kernel=kernel.__name__,
                    aligned=aligned,
                    registers=max(regs.values()),
                    registers_by_mode=regs,
                    spill_bytes_by_mode=spills,
                    stack=stack,
                    spill_stores=stores,
                    spill_loads=loads,
                    **counts,
                )
            )
    return rows


def _verify():
    g35._verify_source()
    if not g35._PR2D or g35._SRC != _SRC or g35._VERSION != "v2":
        raise RuntimeError("expected PR-2D and G35 v2")
    for path, expected in (
        (
            g35.__file__,
            "3f8d651468f011a421f1e07d10112523f4e41c263f3138712c353f5b02cb4247",
        ),
        (
            g35._HARNESS,
            "723c3b1932fd849d4b36fe48043794bc88cb8a729581c3ee39494e63c43b9004",
        ),
        (
            _SRC / "second_opt/vos/gmoe/layers.py",
            "60549c9aec1b3c9d596f2e39e07408e0fca6788d64cd8d8825cde66419ad9236",
        ),
    ):
        if g35._sha(path) != expected:
            raise RuntimeError(f"unexpected benchmark source {path}")


def _gpu():
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != "1"
        or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
        or not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability() != (10, 3)
        or "GB300" not in torch.cuda.get_device_name()
    ):
        raise RuntimeError("paired training requires visible GB300 GPU1 (sm_103)")
    return torch.cuda.get_device_name()


def _worker(args):
    from unittest.mock import patch

    from second_opt.vos.sm103_speedups import g13_walnut_fast_stack_v1 as walnut
    from torch._functorch import config

    _verify()
    _gpu()
    h = g35._load_harness(g35._HARNESS)
    h.PROFILE_ARM, h.WARMUP, h.ITERS = None, args.warmup, args.iters
    apply = walnut.apply_walnut_fast_stack_v1
    with ExitStack() as stack:

        def install(model, *a, **kw):
            handle = apply(model, *a, **kw)
            g35.install_g35_pr2c_full_stack(model)
            stack.callback(g35.uninstall_g35_pr2c_a1d_speed_and_midbranch_vram)
            if args.variant == "g37":
                info = install_g37_pr2d_full_stack(model)
                stack.callback(uninstall_g37_pr2d_muladd_and_decoder_vram)
                if len(info["patches"]) != 6:
                    raise RuntimeError(f"incomplete G37 installation {info}")
            return handle

        with (
            patch.object(walnut, "apply_walnut_fast_stack_v1", install),
            config.patch(backward_pass_autocast="off"),
        ):
            result = h.run_arm(args.worker, False)
        status = g37_status() if args.variant == "g37" else g35.g35_status()
        if not status["active"] or "G28-C1" not in status["stack"]:
            raise RuntimeError(f"incomplete benchmark stack {status}")
        _verify()
        print(
            "G37_RESULT "
            + json.dumps(
                dict(result, waves=status["stack"], patches=status["patches"]),
                allow_nan=False,
            ),
            flush=True,
        )


def _run(arm, variant, args):
    cmd = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "--worker",
        arm,
        "--variant",
        variant,
        "--warmup",
        str(args.warmup),
        "--iters",
        str(args.iters),
    ]
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="1",
    )
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True) as proc:
        rows = []
        for line in proc.stdout:
            if line.startswith("G37_RESULT "):
                rows.append(json.loads(line.split(" ", 1)[1]))
            else:
                print(line, file=sys.stderr, end="", flush=True)
        if proc.wait() or len(rows) != 1:
            raise RuntimeError(f"{arm} {variant} worker failed")
        return rows[0]


def _compare(arm, base, fast):
    # Reuse G35's checks for matching v270 model, seed, graft and carry.
    comparison = g35._compare(arm, base, fast)
    for key in (
        "preset",
        "fast_stack",
        "optimizer",
        "model_ref_img_size",
        "writer_aux_weight",
    ):
        if fast[key] != base[key]:
            raise RuntimeError(f"{arm} mismatched {key}")
    if base["waves"][-1] != g35._WAVE or fast["waves"] != [*base["waves"], _WAVE]:
        raise RuntimeError(f"{arm} unexpected providers")
    diff = [
        abs(a - b)
        for a, b in zip(
            base["warmup_and_measured_losses"],
            fast["warmup_and_measured_losses"],
            strict=True,
        )
    ]
    return {
        "g35": base,
        "g37": fast,
        "saved_GiB": comparison["saved_GiB"],
        "delta_ms_median": comparison["delta_ms_median"],
        "speedup": comparison["speedup"],
        "max_abs_loss_delta": max(diff),
    }


def _bench(args):
    _verify()
    gpu = _gpu()
    module = Path(__file__).resolve()
    files = {
        "module": module,
        "tests": module.parent / "tests" / ("test_" + module.name),
        "g35": g35.__file__,
        "harness": g35._HARNESS,
        "g32": g35.g32.__file__,
        "bank": g35.bank.__file__,
        "models": _SRC / "second_opt/vos/models.py",
        "gmoe": _SRC / "second_opt/vos/gmoe/layers.py",
    }
    digests = {key: g35._sha(path) for key, path in files.items()}
    arms = {}
    report = {
        "version": _VERSION,
        "wave": _WAVE,
        "source": str(_SRC),
        "source_commit": g35._REVISION,
        "stale_sections": [],
        "gpu": gpu,
        "gpu_index": 1,
        "baseline": "G35 v2",
        "warmup": args.warmup,
        "iters": args.iters,
        "resolution": 1024,
        "frames": 16,
        "mbs": 2,
        "ga": 2,
        "files_sha256": digests,
        "audit_sm103a": audit_sm103a(),
        "arms": arms,
    }
    for arm in _ARMS:
        base = _run(arm, "g35", args)
        fast = _run(arm, "g37", args)
        arms[arm] = _compare(arm, base, fast)
    for pair in arms.values():
        for v in ("g35", "g37"):
            pair[v]["gap_vs_a2_GiB"] = pair[v]["peak_alloc_GiB"] - arms[_ARMS[-1]][v]["peak_alloc_GiB"]
    if digests != {key: g35._sha(path) for key, path in files.items()}:
        raise RuntimeError("benchmark sources changed during run")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--audit", action="store_true")
    modes.add_argument("--bench", action="store_true")
    modes.add_argument("--worker", choices=_ARMS, help=argparse.SUPPRESS)
    parser.add_argument("--variant", choices=("g35", "g37"), help=argparse.SUPPRESS)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--iters", type=int, default=3)
    args = parser.parse_args()
    if args.audit:
        print(json.dumps(audit_sm103a(), indent=2))
        return
    if args.warmup < 2 or args.iters < 3 or (args.worker and not args.variant):
        parser.error("need two warmups, a full three-step carry cycle and a variant for workers")
    if args.worker:
        return _worker(args)
    data = json.dumps(_bench(args), indent=2, allow_nan=False)
    _OUTPUT.write_text(data + "\n")
    print(data)


if __name__ == "__main__":
    main()
