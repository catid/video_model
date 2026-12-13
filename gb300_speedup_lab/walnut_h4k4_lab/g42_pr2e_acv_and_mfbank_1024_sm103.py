"""G42-PR2E-ACV-And-MFBank-1024-SM103 v1.

Install after the model's speedup packs and before regional compile or DDP.
Only MFBank backward passed the isolated pilot. PR-2E's default loss/corr
pack still owns ACV. The pilot's chunked GEMMs changed rounding in
the online softmax, feature warp and gradient reductions at N=4096.

Keep the upstream custom ops, saved tensors, 32x32 reductions, FP32 row replay
and ordered key scatter. Two warps cover the two 16-row MMA groups in drow.
Four cover the four 8-column groups in dq. Changing the key tile or reducing
dq to two warps changes the FP32 scale partials. Keep the extents dynamic in
Triton because specializing them can also change floating point contraction.

Run --audit on CPU. Run --bench inside the single guarded GPU1 lock.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
from contextlib import ExitStack
from functools import wraps
from pathlib import Path

import torch

_ROOT = Path("/home/catid/gb300_runs/alf_128m")
_SRC = _ROOT / "cache/walnut_pr2e_src/src"
_WORK = _ROOT / "cache/tmp_g42_acv"
_OUTPUT = _ROOT / "walnut_h4k4_runs/g42_pr2e_acv_mfbank_1024_gb300_bench.json"
_MODULE = Path(__file__).resolve()
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_WAVE = "G42-PR2E-ACV-And-MFBank-1024-SM103"
_VERSION = "v1"
_ARMS = ("a1b_pos_bank", "a1d_pos_drm_presence", "a2_decoder_compic2")
if not __package__:
    sys.path.insert(0, str(_MODULE.parents[2]))
if __name__ == "__main__":
    sys.path.insert(0, str(_SRC))

from second_opt.vos import corr_kernels as ck

_SHAPE = (2, 16, 4096, 128)
_ROW = (2, 16, 4096)
_PAIR = (*_ROW, 2)
_ONE = (*_ROW, 1)
_F, _I, _B = torch.float32, torch.int32, torch.bfloat16
_LAYOUT = (
    (_SHAPE, _B), (_PAIR, _F), ((2, 16), _I), ((2, 16), _I), ((1,), _F),
    (_PAIR, _F), (_PAIR, _F), (_SHAPE, _B), (_ONE, _F), (_ROW, _F),
    (_ROW, _I), (_ROW, _I), (_PAIR, _F), (_PAIR, _F), (_SHAPE, _B),
    (_ONE, _F), (_ONE, _F), (_ONE, _F),
)
_TILE = dict(BLOCK_Q=32, BLOCK_K=32, C0=128, C1=0, USE_TMA=True, PREC="tf32")
_DROW = dict(num_warps=2, num_stages=3)
_DQ = dict(num_warps=4, num_stages=2)
_SLOT = "_mf_bank_q2_bwd_impl"
_lock = threading.RLock()
_dispatch = None


def _eligible(args):
    if len(args) != len(_LAYOUT) or not isinstance(args[0], torch.Tensor):
        return False
    dev = args[0].device
    if dev.type != "cuda" or torch.cuda.get_device_capability(dev) != (10, 3):
        return False
    for t, (shape, dtype) in zip(args, _LAYOUT):
        if (not isinstance(t, torch.Tensor) or t.device != dev or t.dtype != dtype
                or t.layout != torch.strided or t.shape != shape or t.is_neg()
                or t.is_conj() or t._is_zerotensor()):
            return False
        # Inductor supplies dF with a 134-element row pitch. Its contiguous
        # copy is aligned. Reject offset contiguous views outside the PTX audit.
        if t.is_contiguous() and (not t.data_ptr() or t.data_ptr() % 16):
            return False
    return True


def _backward(phi, mem, tp, tb, scale, pw_prev, pw_best, fw, dust, lse, fg, bg,
              dp, db, df, dsf, dsb, dd):
    """Exactly the PR-2E reduction and scatter sequence, with two launch changes."""
    ck._ensure_tma_allocator()
    phi, mem, tp, tb, scale, dust, lse, fg, bg, dp, db, df, dsf, dsb, dd = (
        x.contiguous() for x in
        (phi, mem, tp, tb, scale, dust, lse, fg, bg, dp, db, df, dsf, dsb, dd)
    )
    row = phi.new_empty(_ROW, dtype=_F)
    dq = phi.new_empty(_SHAPE, dtype=_F)
    dscale = row.new_empty(32 * 128)
    dz = torch.empty_like(dscale)
    common = (phi, mem, tp, tb, scale)
    dims = (32, 16, 4096, 128)
    ck._mf_bank_q2_bwd_drow_kernel[(128, 32)](
        *common, dust, lse, dp, db, df, dd, row, dz, *dims, 128, **_TILE, **_DROW,
    )
    replay = (*common, lse, row, fg, bg, dp, db, df, dsf, dsb)
    ck._mf_bank_q2_bwd_dq_kernel[(128, 32)](
        *replay, dq, dscale, *dims, 128, **_TILE, **_DQ,
    )
    dk_prev, dk_best = torch.empty_like(dq), torch.empty_like(dq)
    ck._mf_bank_q2_bwd_dk_kernel[(64, 2, 32)](
        *replay, dk_prev, dk_best, *dims, **dict(_TILE, BLOCK_K=64),
        num_warps=4, num_stages=3,
    )
    grad = torch.empty_like(phi)
    ck._mf_bank_scatter_reduce_kernel[(512, 32)](
        dq, dk_prev, dk_best, tp, tb, grad, 16, 4096 * 128, BLOCK_E=1024, num_warps=4,
    )
    return grad, dscale.sum().reshape(1), dz.sum().reshape(1)


def g42_status():
    with _lock:
        return dict(installed=_dispatch is not None,
                    active=_dispatch is not None and getattr(ck, _SLOT, None) is _dispatch,
                    hits=_dispatch.hits if _dispatch else 0,
                    acv=False, wave=_WAVE, version=_VERSION)


def install_g42_pr2e_acv_and_mfbank_1024_sm103(model=None):
    """Install one process-wide dispatcher. A second install is idempotent."""
    global _dispatch
    if model is not None and not isinstance(model, torch.nn.Module):
        raise TypeError("expected nn.Module or None")
    with _lock:
        if _dispatch is not None:
            if not g42_status()["active"]:
                raise RuntimeError("MFBank provider changed during G42 installation")
            return g42_status()
        original = getattr(ck, _SLOT, None)
        if original is None or not hasattr(ck, "_mf_bank_q2_bwd_drow_kernel"):
            return dict(g42_status(), reason="MFBank Q2 Triton unavailable")
        if (getattr(original, "__module__", None) != ck.__name__
                or getattr(original, "__name__", None) != _SLOT or hasattr(original, "__wrapped__")):
            raise RuntimeError("unexpected MFBank provider")

        @wraps(original)
        def run(*args, **kwargs):
            if _dispatch is not run or kwargs or not _eligible(args):
                return original(*args, **kwargs)
            with torch.cuda.device(args[0].device):
                result = _backward(*args)
            run.hits += 1
            return result

        run.hits = 0
        _dispatch = run
        setattr(ck, _SLOT, run)
        return g42_status()


def uninstall_g42_pr2e_acv_and_mfbank_1024_sm103():
    global _dispatch
    with _lock:
        if _dispatch is not None and getattr(ck, _SLOT, None) is _dispatch:
            setattr(ck, _SLOT, _dispatch.__wrapped__)
        _dispatch = None
        return g42_status()


install_g42 = install_g42_pr2e_acv_and_mfbank_1024_sm103
uninstall_g42 = uninstall_g42_pr2e_acv_and_mfbank_1024_sm103

_MODES = {
    "O3": ("-O3",),
    "RA2": ("-O3", "-lineinfo", "--regAllocOptLevel=2"),
    "RUL2": ("-O3", "--register-usage-level=2"),
}


def _audit_cases():
    # Shape, scalar strides and every pointer reaching the two variants are
    # 16-divisible. Include the unchanged dK and deterministic scatter.
    heads = "*bf16 *fp32 *i32 *i32 *fp32 "
    replay = heads + "*fp32 *fp32 *i32 *i32 *fp32 *fp32 *bf16 *fp32 *fp32 *fp32 *fp32 "
    dims = "i32 i32 i32 i32"
    yield ck._mf_bank_q2_bwd_drow_kernel, (
        heads + "*fp32 *fp32 *fp32 *fp32 *bf16 *fp32 *fp32 *fp32 " + dims + " i32"
    ), _TILE, _DROW
    yield ck._mf_bank_q2_bwd_dq_kernel, replay + dims + " i32", _TILE, _DQ
    yield ck._mf_bank_q2_bwd_dk_kernel, replay + dims, dict(_TILE, BLOCK_K=64), dict(num_warps=4, num_stages=3)
    yield ck._mf_bank_scatter_reduce_kernel, "*fp32 *fp32 *fp32 *i32 *i32 *bf16 i32 i32", dict(BLOCK_E=1024), dict(num_warps=4, num_stages=3)


def _audit_ptx(ptx, name):
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    checks = {
        "atomics": r"\b(?:atom|red)\.",
        "div64": r"\b(?:div|rem)\.(?:\w+\.)*[us]64\b",
        "pred_barriers": r"@!?%p\d+\s+(?:bar|barrier)\.",
    }
    counts = {k: len(re.findall(pattern, ptx)) for k, pattern in checks.items()}
    if ".target sm_103a" not in ptx or any(counts.values()) or scan(ptx):
        raise RuntimeError(f"unsafe PTX for {name} {counts}")
    regs, spills = {}, {}
    for mode, flags in _MODES.items():
        reg, stack, st, ld = ptxas_stats(ptx, (flags,), arch="sm_103a")
        if not reg or stack or st or ld:
            raise RuntimeError(f"{name} {mode} failed {reg, stack, st, ld}")
        regs[mode], spills[mode] = reg, st + ld
    return dict(kernel=name, target="sm_103a", registers_by_mode=regs,
                spill_bytes_by_mode=spills, stack=stack, spill_stores=st, spill_loads=ld,
                mma_sync=ptx.count("mma.sync"), tcgen05_mma=ptx.count("tcgen05.mma"),
                ptx_sha256=hashlib.sha256(ptx.encode()).hexdigest(), **counts)


def audit_sm103a():
    """Compile the actual aligned, FP-fused production specializations offline."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    rows = []
    for fn, sig, constants, launch in _audit_cases():
        args = sig.split()
        signature = dict(zip(fn.arg_names, args + ["constexpr"] * len(constants), strict=True))
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(len(args))}
        src = ASTSource(fn, signature=signature, constexprs=constants, attrs=attrs)
        k = triton.compile(src, target=GPUTarget("cuda", 103, 32),
                           options=dict(launch, enable_fp_fusion=True))
        rows.append(dict(_audit_ptx(k.asm["ptx"], fn.__name__), signature=sig,
                         shared_bytes=k.metadata.shared, **launch, **constants))
    return rows


def _providers():
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g36_pr2d_fused_writer_and_aux_loss_sm103 as g36,
        g37_pr2d_muladd_and_decoder_vram_sm103 as g37,
    )
    return g36.g35, g37, g36


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def files_sha256():
    g35, g37, g36 = _providers()
    vos = _SRC / "second_opt/vos"
    paths = dict(
        module=_MODULE, tests=_TESTS, g35=g35.__file__, g37=g37.__file__,
        g36=g36.__file__, harness=g36._HARNESS, corr_kernels=ck.__file__,
        acv_q2_sm103=vos / "sm103_speedups/acv_q2_sm103.py",
        bank=vos / "object_bank_v1.py", models=vos / "models.py",
        attention_3d=vos / "attention_3d.py", ptx_barrier_scan=_MODULE.with_name("ptx_barrier_scan.py"),
    )
    paths.update({a: _SRC.parent / "results_vos/specs" / f"pr2_screen_v270_{a}.json" for a in _ARMS})
    return {k: _sha(p) for k, p in paths.items()}


def _verify():
    g35, g37, g36 = _providers()
    g36._verify_source()
    if Path(ck.__file__).resolve() != _SRC / "second_opt/vos/corr_kernels.py" or g37.g35 is not g35:
        raise RuntimeError("mixed source trees")
    # G36 v6 at cf8e5b4 still declares _VERSION='v4'. Pin its actual bytes.
    expected = {
        "g37": "e35febbcba6d997e33f70337788ecc96a61b2409f77006045cdcf41d476a3a60",
        "g36": "67f090936ed4726c04ff88518de4a419cb71d252b85ed3b091705595e3fd9bec",
        "harness": "723c3b1932fd849d4b36fe48043794bc88cb8a729581c3ee39494e63c43b9004",
        "corr_kernels": "9f4e383e29e54b2f1250b22f4c1c089fff1acbcc71380ae1447bcc44e28ad590",
        "acv_q2_sm103": "445d37a701f416f8c5b1da0779a04eda464305b38927c9bef52829396332efd8",
    }
    hashes = files_sha256()
    for key, value in expected.items():
        if hashes[key] != value:
            raise RuntimeError(f"unexpected {key} source")
    return hashes


def _stack(stack, model, enabled):
    g35, g37, g36 = _providers()
    providers = [
        (g35.install_g35_pr2c_full_stack, g35.uninstall_g35_pr2c_a1d_speed_and_midbranch_vram, g35.g35_status),
        (g37.install_g37_pr2d_full_stack, g37.uninstall_g37_pr2d_muladd_and_decoder_vram, g37.g37_status),
        (g36.install_g36_pr2e_master_stack, g36.uninstall_g36_pr2e_master_stack, g36.g36_status),
    ]
    if enabled:
        providers.append((install_g42, uninstall_g42, g42_status))
    for install, uninstall, status in providers:
        borrowed = status()["installed"]
        info = install(model)
        if not borrowed:
            stack.callback(uninstall)
        if not info["active"]:
            raise RuntimeError(f"inactive provider {install.__name__}")


def _gpu():
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != "1"
            or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
            or os.environ.get("TRITON_DEFAULT_FP_FUSION") != "1"
            or torch.cuda.device_count() != 1
            or torch.cuda.get_device_capability() != (10, 3)
            or "GB300" not in torch.cuda.get_device_name()):
        raise RuntimeError("requires guarded GB300 GPU1 with FP fusion")
    return torch.cuda.get_device_name()


def _worker(args):
    from unittest.mock import patch
    from second_opt.vos.sm103_speedups import acv_q2_sm103 as acv
    from second_opt.vos.sm103_speedups import g13_walnut_fast_stack_v1 as walnut
    from torch._functorch import config

    _gpu()
    hashes = _verify()
    g35, g37, g36 = _providers()
    h = g36._load_harness(g36._HARNESS)
    h.WORK, h.PROFILE_ARM, h.WARMUP, h.ITERS = _WORK, None, args.warmup, args.iters
    apply = walnut.apply_walnut_fast_stack_v1
    enabled = args.variant == "g42"
    with ExitStack() as stack:
        def install(model, *a, **kw):
            handle = apply(model, *a, **kw)
            _stack(stack, model, enabled)
            if len(g37.g37_status()["patches"]) != 6:
                raise RuntimeError("missing G37 model patches")
            return handle

        with patch.object(walnut, "apply_walnut_fast_stack_v1", install), config.patch(
            backward_pass_autocast="off"
        ):
            result = h.run_arm(args.worker, False)
        if not all(s()["active"] for s in (g35.g35_status, g37.g37_status, g36.g36_status)):
            raise RuntimeError("incomplete baseline stack")
        waves = [*g37.g37_status()["stack"], g36._WAVE]
        status = g42_status()
        if status["active"] != enabled or (enabled and status["hits"] == 0):
            raise RuntimeError(f"incorrect MFBank dispatch {status}")
        if enabled:
            waves.append(_WAVE)
        patched = all(acv.is_patched_acv_q2_sm103(fn)
                      for fn in (ck._acv_q2_fwd_impl, ck._acv_q2_bwd_impl))
        if not patched or hashes != _verify():
            raise RuntimeError("ACV pack missing or sources changed")
        result.update(waves=waves, hits=status["hits"], upstream_acv_installed=patched)
        print("G42_RESULT " + json.dumps(result, allow_nan=False), flush=True)


def _compare(arm, base, fast, warmup, iters):
    if arm not in _ARMS:
        raise ValueError(arm)
    g35, g37, g36 = _providers()
    stats = g35._compare(arm, base, fast)
    for key in ("preset", "fast_stack", "optimizer", "model_ref_img_size", "writer_aux_weight"):
        if base[key] != fast[key]:
            raise RuntimeError(f"mismatched {key}")
    if (base["waves"][-3:] != [g35._WAVE, g37._WAVE, g36._WAVE]
            or fast["waves"] != [*base["waves"], _WAVE]
            or base["hits"] or not fast["hits"]):
        raise RuntimeError("incorrect providers")
    key = "warmup_and_measured_losses"
    for row in (base, fast):
        if (not row["upstream_acv_installed"] or len(row[key]) != warmup + iters
                or len(row["step_ms"]) != iters
                or not all(math.isfinite(v) for v in row[key])
                or not all(math.isfinite(v) and v > 0 for v in row["step_ms"])
                or statistics.median(row["step_ms"]) != row["median_ms_per_step"]):
            raise RuntimeError("incomplete trace")
    delta = max(abs(a - b) for a, b in zip(base[key], fast[key], strict=True))
    if delta > 1e-4:
        raise RuntimeError(f"{arm} loss delta {delta} exceeds 1e-4")
    return dict(baseline=base, g42=fast, max_abs_loss_delta=delta,
                **{k: stats[k] for k in ("delta_ms_median", "speedup", "saved_GiB")})


def _run(arm, variant, args):
    cmd = [sys.executable, "-B", str(_MODULE), "--worker", arm, "--variant", variant,
           "--warmup", str(args.warmup), "--iters", str(args.iters)]
    print(f"Running {arm} {variant}", flush=True)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        rows = []
        for line in proc.stdout:
            if line.startswith("G42_RESULT "):
                rows.append(json.loads(line.split(" ", 1)[1]))
            else:
                print(line, end="", flush=True)
        if proc.wait() or len(rows) != 1:
            raise RuntimeError(f"worker failed for {arm} {variant}")
    return rows[0]


def _bench(args):
    hashes = _verify()
    report = dict(wave=_WAVE, version=_VERSION, source=str(_SRC), source_commit="81d66ac",
                  baseline="G35 v2 + G37 v1 + G36 v6", baseline_commit="cf8e5b4",
                  g36_module_version=_providers()[2]._VERSION, gpu=_gpu(), gpu_index=1,
                  hw=1024, frames=16, mbs=2, ga=2, chunk_carry_len=3,
                  warmup=args.warmup, iters=args.iters, files_sha256=hashes,
                  audit_sm103a=audit_sm103a(), arms={}, stale_sections=[])
    for arm in _ARMS:
        base = _run(arm, "baseline", args)
        fast = _run(arm, "g42", args)
        row = _compare(arm, base, fast, args.warmup, args.iters)
        report["arms"][arm] = row
        print(arm, row["delta_ms_median"], row["max_abs_loss_delta"], flush=True)
    report["max_abs_loss_delta"] = max(row["max_abs_loss_delta"] for row in report["arms"].values())
    if hashes != _verify():
        raise RuntimeError("sources changed during benchmark")
    path = _WORK / "paired.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    path.replace(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--audit", action="store_true")
    modes.add_argument("--bench", action="store_true")
    modes.add_argument("--worker", choices=_ARMS, help=argparse.SUPPRESS)
    parser.add_argument("--variant", choices=("baseline", "g42"))
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument("--output", type=Path, default=_OUTPUT)
    args = parser.parse_args()
    if args.iters <= 0 or args.warmup < 0 or (args.worker and not args.variant):
        parser.error("invalid timing or worker arguments")
    _WORK.mkdir(parents=True, exist_ok=True)
    for name, sub in (("TMPDIR", ""), ("TRITON_CACHE_DIR", "triton"),
                      ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TORCH_EXTENSIONS_DIR", "extensions"),
                      ("XDG_CACHE_HOME", "xdg"), ("CUDA_CACHE_PATH", "cuda")):
        os.environ[name] = str(_WORK / sub)
    if args.audit:
        print(json.dumps(audit_sm103a(), indent=2))
    elif args.worker:
        _worker(args)
    else:
        _bench(args)


if __name__ == "__main__":
    main()
